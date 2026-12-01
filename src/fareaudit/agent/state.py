"""Request-scoped graph state and operational counters."""

from dataclasses import dataclass, field
from typing import Annotated, TypedDict

from langchain_core.messages import AnyMessage
from langgraph.graph.message import add_messages

from ..schemas import PredictionOutput
from .reporting import ReportDraft
from .schemas import Passage, RuleHit, ToolContext
from .telemetry import RunMetrics


class InvestigationState(TypedDict, total=False):
    messages: Annotated[list[AnyMessage], add_messages]
    question: str
    used_inputs: list[str]
    evidence: list[Passage]
    prediction: PredictionOutput
    rules: list[RuleHit]
    errors: list[str]
    error_code: str
    limit: str
    draft: ReportDraft


@dataclass(frozen=True)
class InvestigationContext(ToolContext):
    metrics: RunMetrics = field(default_factory=RunMetrics)


