"""Run real-provider evaluation or validate the scenario contracts offline."""

import argparse
import asyncio
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter

from langsmith import tracing_context
from pydantic import ValidationError

from src.fareaudit.agent.errors import InvestigationError
from src.fareaudit.agent.schemas import InvestigationResponse

from .agent_exports import QUALITATIVE_METRICS, apply_human_scores, export_results
from .agent_metrics import Scenario, evaluate, load_scenarios

DATA_DIR = Path(__file__).resolve().parent
SPLITS = {split: DATA_DIR / f"agent_{split}.jsonl" for split in ("dev", "test")}
FATAL_PROVIDER_ERRORS = {"llm_authentication", "llm_not_configured", "llm_request_rejected"}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", choices=SPLITS, default="test")
    parser.add_argument("--mode", choices=("agent", "compare"), default="agent")
    parser.add_argument("--case-id", action="append", help="Select specific cases for a provider smoke test.")
    parser.add_argument("--output", type=Path, help="New directory for CSV, JSON, and Markdown.")
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--validate-only", action="store_true", help="Check both datasets without a provider.")
    modes.add_argument("--grade-run", type=Path, help="Add offline scores to an existing results.json.")
    parser.add_argument("--manual-scores", type=Path, help="Completed human review CSV for --grade-run.")
    args = parser.parse_args()
    if bool(args.grade_run) != bool(args.manual_scores):
        parser.error("--grade-run and --manual-scores must be used together")
    return args


def load_splits() -> dict[str, list[Scenario]]:
    splits = {name: load_scenarios(path) for name, path in SPLITS.items()}
    dev_ids, test_ids = ({case.id for case in split} for split in splits.values())
    if dev_ids & test_ids or sum(map(len, splits.values())) < 40:
        raise ValueError("The benchmark needs at least 40 distinct scenarios across both splits.")
    if {case.input.question for case in splits["dev"]} & {
        case.input.question for case in splits["test"]
    }:
        raise ValueError("The benchmark splits share question text.")
    return splits


def select_cases(args: argparse.Namespace, scenarios: list[Scenario]) -> list[Scenario]:
    if args.mode == "compare":
        scenarios = [scenario for scenario in scenarios if scenario.paired]
    if args.case_id:
        invalid_ids = set(args.case_id) - {scenario.id for scenario in scenarios}
        if invalid_ids:
            raise ValueError(f"Unknown or ineligible scenario IDs: {sorted(invalid_ids)}")
        scenarios = [scenario for scenario in scenarios if scenario.id in args.case_id]
    if not scenarios:
        raise ValueError("The requested selection is empty.")
    return scenarios


async def run_system(system: str, scenario: Scenario, service, *, timeout_seconds: float) -> dict:
    from .classic_rag import classic_rag

    start = perf_counter()
    if system == "agent":
        response = await service.investigate(scenario.input)
    else:
        with tracing_context(enabled=False):
            response = await classic_rag(
                scenario.input.question, service.llm, timeout_seconds=timeout_seconds
            )
    elapsed = (perf_counter() - start) * 1000

    try:
        response = InvestigationResponse.model_validate_json(response.model_dump_json())
    except (AttributeError, ValidationError):
        response = None
    status = response.status if response else "error"
    error_code = response.error_code if response else "invalid_structured_output"
    if status != "error":
        valid_structure = True
    elif error_code in {"invalid_structured_output", "invalid_citation"}:
        valid_structure = False
    else:
        valid_structure = None
    telemetry = response.telemetry if response else None
    events = telemetry.tool_events if telemetry else []
    tools = [event.name for event in events]
    if response and not events:
        tools = response.tools_used
    successful_tools = [event.name for event in events if event.outcome == "success"]
    if response and not events and response.status != "error":
        successful_tools = response.tools_used
    retrieval_calls = sum(
        event.name == "retrieve_knowledge" and event.outcome != "rejected" for event in events
    ) if events else tools.count("retrieve_knowledge")
    return {
        "scenario_id": scenario.id,
        "category": scenario.category,
        "system": system,
        "status": status,
        "error_code": error_code,
        "latency_ms": elapsed,
        "total_tokens": telemetry.total_tokens if telemetry else None,
        "llm_calls": telemetry.llm_calls if telemetry else 0,
        "tool_calls": telemetry.tool_calls if telemetry else len(tools),
        "retrieval_calls": retrieval_calls,
        "tools": tools,
        "successful_tools": successful_tools,
        "metrics": {
            **evaluate(
                scenario, response, tools, successful_tools,
                structured_output_valid=valid_structure,
            ),
            **dict.fromkeys(QUALITATIVE_METRICS),
        },
        "response": response.model_dump(mode="json") if response else None,
    }


async def warm_resources(scenarios: list[Scenario]) -> None:
    from src.fareaudit.agent.tools import retrieve_passages
    from src.fareaudit.inference import load_model

    needed = {tool for scenario in scenarios for tool in scenario.required_tools + scenario.optional_tools}
    if "retrieve_knowledge" in needed:
        try:
            if not await asyncio.to_thread(retrieve_passages, "NYC TLC Yellow Taxi data dictionary"):
                raise ValueError("No passages retrieved.")
        except Exception as exc:
            raise ValueError(f"Cannot warm the Chroma index and embedding model ({type(exc).__name__}).") from None
    if "score_transaction" in needed:
        try:
            await asyncio.to_thread(load_model)
        except Exception as exc:
            raise ValueError(f"Cannot load the saved Isolation Forest ({type(exc).__name__}).") from None


async def run_benchmark(args: argparse.Namespace, scenarios: list[Scenario]) -> dict:
    from src.fareaudit.agent.prompts import PROMPT_VERSION
    from src.fareaudit.agent.service import get_investigation_service
    from src.fareaudit.agent.settings import AgentSettings
    from src.fareaudit.retriever import REFERENCE_RETRIEVAL

    settings = AgentSettings.from_env()
    # Resolve provider configuration before warming assets or issuing any network requests.
    service = get_investigation_service()
    await warm_resources(scenarios)
    results = {
        "split": args.split,
        "mode": args.mode,
        "provider": settings.provider,
        "model": settings.model,
        "temperature": settings.temperature,
        "prompt_version": PROMPT_VERSION,
        "retrieval": {"search_type": "mmr", **REFERENCE_RETRIEVAL.model_dump()},
        "agent_limits": {
            "max_iterations": settings.max_iterations,
            "max_tool_calls": settings.max_tool_calls,
            "timeout_seconds": settings.timeout_seconds,
        },
        "dataset_sha256": hashlib.sha256(SPLITS[args.split].read_bytes()).hexdigest(),
        "planned_cases": len(scenarios),
        "aborted": False,
        "cases": [],
    }

    for index, scenario in enumerate(scenarios):
        systems = ["agent"] if args.mode == "agent" else ["classic_rag", "agent"]
        if index % 2:
            systems.reverse()
        rows = [
            await run_system(system, scenario, service, timeout_seconds=settings.timeout_seconds)
            for system in systems
        ]
        results["cases"].extend(rows)
        print(f"{scenario.id}: " + ", ".join(
            f"{row['system']}={row['status']}" for row in rows
        ), flush=True)
        if any(row["error_code"] in FATAL_PROVIDER_ERRORS for row in rows):
            results["aborted"] = True
            break
    return results


def main() -> None:
    args = parse_args()
    try:
        if args.grade_run:
            results = json.loads(args.grade_run.read_text(encoding="utf-8"))
            apply_human_scores(results, args.manual_scores)
        else:
            splits = load_splits()
            if args.validate_only:
                print("Validated the evaluation scenario contracts. " + ", ".join(
                    f"{split}={len(scenarios)}" for split, scenarios in splits.items()
                ))
                return
            results = asyncio.run(run_benchmark(args, select_cases(args, splits[args.split])))
        timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
        output = args.output or DATA_DIR.parent / "data" / "processed" / "agent_eval" / timestamp
        export_results(results, output)
        print(f"Results written to {output}")
        if results["aborted"]:
            raise SystemExit("The run stopped early after a provider configuration or authentication error.")
    except InvestigationError as exc:
        raise SystemExit(f"Benchmark could not start: {exc.code}.") from None
    except (OSError, ValueError) as exc:
        raise SystemExit(str(exc)) from None


if __name__ == "__main__":
    main()
