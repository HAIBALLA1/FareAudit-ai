"""Local structured events and optional metadata-only LangSmith traces."""

import logging
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from time import perf_counter

from langsmith import Client, RunTree

from .llm import Usage
from .prompts import PROMPT_VERSION
from .schemas import InvestigationResponse, Telemetry, ToolEvent
from .settings import AgentSettings

logger = logging.getLogger("fareaudit.agent")


@dataclass(frozen=True)
class CallEvent:
    name: str
    kind: str
    started: float
    elapsed_ms: float
    outcome: str
    code: str | None = None
    usage: Usage | None = None


@dataclass
class RunMetrics:
    started: float = field(default_factory=perf_counter)
    started_at: datetime = field(default_factory=lambda: datetime.now(timezone.utc))
    iterations: int = 0
    events: list[CallEvent] = field(default_factory=list)

    def record(
        self, name: str, kind: str, started: float, outcome: str,
        *, code: str | None = None, usage: Usage | None = None,
    ) -> None:
        self.events.append(CallEvent(
            name, kind, started, (perf_counter() - started) * 1000, outcome, code, usage
        ))

    @property
    def tools(self) -> list[CallEvent]:
        return [event for event in self.events if event.kind == "tool"]

    def snapshot(self, settings: AgentSettings) -> Telemetry:
        llm = [event for event in self.events if event.kind == "llm"]
        usages = [event.usage for event in llm]
        input_tokens = aggregate_usage(usages, "input_tokens")
        output_tokens = aggregate_usage(usages, "output_tokens")
        cost = None
        if (
            input_tokens is not None and output_tokens is not None
            and settings.input_usd_per_million is not None
            and settings.output_usd_per_million is not None
        ):
            cost = (
                input_tokens * settings.input_usd_per_million
                + output_tokens * settings.output_usd_per_million
            ) / 1_000_000
        return Telemetry(
            elapsed_ms=(perf_counter() - self.started) * 1000,
            iterations=self.iterations,
            tool_calls=len(self.tools),
            llm_calls=len(llm),
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            total_tokens=aggregate_usage(usages, "total_tokens"),
            llm_retries=aggregate_usage(usages, "retries"),
            estimated_cost_usd=cost,
            tool_events=[
                ToolEvent(name=event.name, elapsed_ms=event.elapsed_ms, outcome=event.outcome)
                for event in self.tools
            ],
        )


def aggregate_usage(usages: list[Usage | None], field_name: str) -> int | None:
    values = [getattr(usage, field_name, None) for usage in usages]
    return sum(values) if values and all(value is not None for value in values) else None


class Observer:
    def __init__(self, settings: AgentSettings):
        self.settings = settings
        self.client = None
        if settings.trace_enabled:
            if settings.trace_api_key:
                self.client = Client(api_key=settings.trace_api_key.get_secret_value())
            else:
                logger.warning("agent_trace_key_missing")

    def publish(self, response: InvestigationResponse, metrics: RunMetrics) -> None:
        metadata = {
            "investigation_id": str(response.investigation_id),
            "status": response.status,
            "error_code": response.error_code,
            "errors": response.errors,
            "prompt_version": PROMPT_VERSION,
            **response.telemetry.model_dump(),
        }
        logger.info("investigation_finished", extra={"investigation": metadata})
        if self.client is None:
            return

        try:
            trace = RunTree(
                id=response.investigation_id, name="investigation", run_type="chain",
                start_time=metrics.started_at, inputs={}, client=self.client,
                project_name=self.settings.trace_project, extra={"metadata": {
                    "prompt_version": PROMPT_VERSION, "model": self.settings.model,
                }},
            )
            for event in metrics.events:
                start = metrics.started_at + timedelta(seconds=event.started - metrics.started)
                child = trace.create_child(
                    event.name, run_type=event.kind, inputs={}, start_time=start,
                )
                child.end(
                    end_time=start + timedelta(milliseconds=event.elapsed_ms),
                    outputs={"outcome": event.outcome, "elapsed_ms": event.elapsed_ms,
                             "usage": vars(event.usage) if event.usage else None},
                    error=event.code,
                )
            trace.end(
                end_time=metrics.started_at + timedelta(milliseconds=response.telemetry.elapsed_ms),
                outputs=metadata, error=response.error_code,
            )
            trace.post(exclude_child_runs=False)
        except Exception as exc:
            logger.warning("agent_trace_publish_failed", extra={"error_type": type(exc).__name__})
