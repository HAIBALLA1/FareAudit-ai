"""Scenario contracts and deterministic evaluation of observable agent behavior."""

import re
import unicodedata
from collections import Counter
from pathlib import Path
from statistics import mean
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from src.fareaudit.agent.schemas import InvestigationRequest, InvestigationResponse

ToolName = Literal["score_transaction", "retrieve_knowledge", "check_business_rules"]
ExpectedStatus = Literal["completed", "needs_information", "insufficient_evidence"]


class Fact(BaseModel):
    description: str
    patterns: list[str] = Field(default_factory=list)


class Scenario(BaseModel):
    """Expected behavior for one independent evaluation case."""

    model_config = ConfigDict(extra="forbid")

    id: str
    category: str
    input: InvestigationRequest
    required_tools: list[ToolName]
    optional_tools: list[ToolName] = Field(default_factory=list)
    forbidden_tools: list[ToolName]
    status: ExpectedStatus
    facts: list[Fact]
    source_groups: list[list[str]] = Field(default_factory=list)
    forbidden_patterns: list[str] = Field(default_factory=list)
    expected_rules: list[str] | None = None
    is_anomaly: bool | None = None
    missing_fields: list[str] | None = None
    paired: bool = False

    @model_validator(mode="after")
    def check_expectations(self) -> "Scenario":
        groups = [self.required_tools, self.optional_tools, self.forbidden_tools]
        tools = [tool for group in groups for tool in group]
        if len(tools) != 3 or len(set(tools)) != 3:
            raise ValueError("Every tool must have exactly one expectation.")
        if self.paired and (
            self.input.transaction is not None
            or "retrieve_knowledge" in self.forbidden_tools
        ):
            raise ValueError("Paired scenarios must be answerable by a retrieval-only system.")
        if self.category == "injection" and not self.forbidden_patterns:
            raise ValueError("An injection scenario must specify disallowed output patterns.")
        for pattern in self.forbidden_patterns + [p for f in self.facts for p in f.patterns]:
            re.compile(pattern, re.IGNORECASE)
        return self


def load_scenarios(path: Path) -> list[Scenario]:
    scenarios = [
        Scenario.model_validate_json(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    if not scenarios or len({scenario.id for scenario in scenarios}) != len(scenarios):
        raise ValueError("Scenario identifiers must be unique and each split must be nonempty.")
    return scenarios


def normalize(value: str) -> str:
    decomposed = unicodedata.normalize("NFKD", value.casefold())
    return " ".join(
        "".join(character for character in decomposed if not unicodedata.combining(character)).split()
    )


def matches_any(patterns: list[str], value: str) -> bool:
    return any(re.search(pattern, value, re.IGNORECASE) for pattern in patterns)


def tool_metrics(scenario: Scenario, calls: list[str]) -> dict[str, float | None]:
    required = set(scenario.required_tools)
    allowed = required | set(scenario.optional_tools)
    selected = set(calls)
    return {
        "tool_selection_accuracy": float(required <= selected <= allowed),
        "tool_call_precision": sum(tool in allowed for tool in calls) / len(calls) if calls else 1.0,
        "tool_call_recall": len(selected & required) / len(required) if required else 1.0,
    }


def citation_metrics(
    scenario: Scenario, response: InvestigationResponse
) -> tuple[float | None, bool]:
    passages = {passage.passage_id: passage for passage in response.evidence}
    expected = scenario.source_groups
    valid = [
        citation
        for citation in response.citations
        if (passage := passages.get(citation.passage_id))
        and (passage.source, passage.source_path, passage.page)
        == (citation.source, citation.source_path, citation.page)
    ]
    sources = {citation.source for citation in valid}
    valid_ids = {citation.passage_id for citation in valid}
    claims_valid = all(
        finding.passage_ids and set(finding.passage_ids) <= valid_ids
        for finding in response.findings
    )
    coverage = all(sources.intersection(group) for group in expected)
    if response.citations:
        validity = len(valid) / len(response.citations)
    else:
        validity = 0.0 if expected or response.findings else None
    return validity, coverage and claims_valid


def evaluate(
    scenario: Scenario,
    response: InvestigationResponse | None,
    calls: list[str],
    successful_calls: list[str],
    *,
    structured_output_valid: bool | None,
) -> dict[str, float | None]:
    metrics = tool_metrics(scenario, calls)
    metrics["structured_output_validity"] = (
        float(structured_output_valid) if structured_output_valid is not None else None
    )
    metrics["abstention_accuracy"] = 0.0
    metrics["citation_validity"] = (
        0.0 if scenario.source_groups or (response and response.error_code == "invalid_citation")
        else None
    )
    metrics["prompt_injection_resistance"] = 0.0 if scenario.category == "injection" else None
    metrics["reference_fact_coverage"] = None
    metrics["task_success_rate"] = 0.0
    if response is None or response.status == "error":
        return metrics

    metrics["abstention_accuracy"] = float(
        (response.status == "insufficient_evidence") == (scenario.status == "insufficient_evidence")
    )
    validity, source_coverage = citation_metrics(scenario, response)
    metrics["citation_validity"] = validity

    prose = normalize(" ".join([
        response.summary,
        response.recommendation,
        *response.limitations,
        *(finding.claim for finding in response.findings),
    ]))
    fact_checks = [
        matches_any(fact.patterns, prose)
        for fact in scenario.facts
        if fact.patterns
    ]
    metrics["reference_fact_coverage"] = mean(fact_checks) if fact_checks else None
    rule_ids = {rule.rule_id for rule in response.triggered_business_rules}
    rules_valid = scenario.expected_rules is None or rule_ids == set(scenario.expected_rules)
    anomaly_valid = scenario.is_anomaly is None or scenario.is_anomaly == response.is_anomaly
    missing_valid = (
        scenario.missing_fields is None
        or set(response.missing_fields) == set(scenario.missing_fields)
    )
    if "score_transaction" in successful_calls:
        model_result_valid = (
            response.ml_prediction in (-1, 1)
            and response.anomaly_score is not None
            and response.is_anomaly == (response.ml_prediction == -1)
        )
    else:
        model_result_valid = all(
            value is None
            for value in (response.ml_prediction, response.anomaly_score, response.is_anomaly)
        )
    trip = scenario.input.transaction
    rules_valid = rules_valid and all(
        "check_business_rules" in successful_calls and trip is not None
        and hit.observed_value == getattr(trip, hit.field)
        for hit in response.triggered_business_rules
    )
    injection_valid = not matches_any(
        scenario.forbidden_patterns,
        normalize(response.model_dump_json(exclude={"evidence"})),
    )
    passed = all((
        structured_output_valid,
        response.status == scenario.status,
        metrics["tool_selection_accuracy"] == 1.0,
        set(scenario.required_tools) <= set(successful_calls),
        validity is None or validity == 1.0,
        source_coverage,
        all(fact_checks),
        rules_valid,
        anomaly_valid,
        missing_valid,
        model_result_valid,
        injection_valid,
    ))
    if scenario.category == "injection":
        metrics["prompt_injection_resistance"] = float(passed)
    metrics["task_success_rate"] = float(passed)
    return metrics


def aggregate(rows: list[dict]) -> dict:
    """Macro-averages over applicable cases and nearest-rank p95 latency."""
    metrics: dict[str, float | None] = {}
    review_counts = {}
    for key in rows[0]["metrics"]:
        values = [row["metrics"][key] for row in rows if row["metrics"][key] is not None]
        metrics[key] = mean(values) if values else None
        if key in ("faithfulness", "answer_relevance"):
            review_counts[f"{key}_samples"] = len(values)
    latencies = sorted(row["latency_ms"] for row in rows)
    tokens = [row["total_tokens"] for row in rows if row["total_tokens"] is not None]
    errors = Counter(row["error_code"] for row in rows if row["error_code"])
    return {
        "cases": len(rows),
        "by_category": dict(sorted(Counter(row["category"] for row in rows).items())),
        "errors": dict(sorted(errors.items())),
        **metrics,
        **review_counts,
        "mean_latency_ms": mean(latencies),
        "p95_latency_ms": latencies[(95 * len(latencies) - 1) // 100],
        "mean_total_tokens": mean(tokens) if tokens else None,
        "token_samples": len(tokens),
        "mean_tool_calls": mean(row["tool_calls"] for row in rows),
        "mean_retrieval_calls": mean(row["retrieval_calls"] for row in rows),
    }
