"""Request, evidence, and response contracts for the investigation API."""

from dataclasses import dataclass
from typing import Annotated, Literal
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field, FiniteFloat, StringConstraints

from ..schemas import TripInput
from ..services.business_rules import RuleHit as RuleHit

InvestigationStatus = Literal["completed", "needs_information", "insufficient_evidence", "error"]
Question = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=4000)]
StrictFiniteFloat = Annotated[FiniteFloat, Field(strict=True)]
PickupHour = Annotated[int, Field(strict=True, ge=0, le=23)]
PaymentType = Annotated[int, Field(strict=True, ge=0, le=6)]


class PartialTrip(BaseModel):
    """Submitted transaction fields. Missing fields are available to the graph."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    trip_distance: StrictFiniteFloat | None = None
    fare_amount: StrictFiniteFloat | None = None
    tip_amount: StrictFiniteFloat | None = None
    total_amount: StrictFiniteFloat | None = None
    pickup_hour: PickupHour | None = None
    payment_type: PaymentType | None = None

    def missing_fields(self) -> list[str]:
        return [name for name in TripInput.model_fields if getattr(self, name) is None]

    def missing_rule_fields(self) -> list[str]:
        return [name for name in ("trip_distance", "total_amount") if getattr(self, name) is None]

    def to_trip(self) -> TripInput:
        return TripInput.model_validate(self.model_dump(exclude_none=True))


class InvestigationRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    question: Question
    transaction: PartialTrip | None = None


@dataclass(frozen=True)
class ToolContext:
    transaction: PartialTrip | None


class Citation(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    passage_id: str
    source: str
    source_path: str | None = None
    page: int | None = Field(default=None, gt=0, description="One-based page when available")


class Passage(Citation):
    content: str


class DocumentFinding(BaseModel):
    model_config = ConfigDict(extra="forbid")

    claim: str
    passage_ids: list[str]


class ToolEvent(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: str
    elapsed_ms: float = Field(ge=0)
    outcome: Literal["success", "error", "rejected"]


class Telemetry(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    iterations: int = Field(default=0, ge=0)
    tool_calls: int = Field(default=0, ge=0)
    llm_calls: int = Field(default=0, ge=0)
    elapsed_ms: float = Field(default=0, ge=0)
    total_tokens: int | None = Field(default=None, ge=0)
    input_tokens: int | None = Field(default=None, ge=0)
    output_tokens: int | None = Field(default=None, ge=0)
    estimated_cost_usd: float | None = Field(default=None, ge=0)
    llm_retries: int | None = Field(default=None, ge=0)
    tool_events: list[ToolEvent] = Field(default_factory=list)


class InvestigationResponse(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    investigation_id: UUID
    status: InvestigationStatus
    summary: str
    ml_prediction: Literal[-1, 1] | None = None
    is_anomaly: bool | None = None
    anomaly_score: float | None = None
    triggered_business_rules: list[RuleHit] = Field(default_factory=list)
    evidence: list[Passage] = Field(default_factory=list)
    citations: list[Citation] = Field(default_factory=list)
    findings: list[DocumentFinding] = Field(default_factory=list)
    recommendation: str = ""
    limitations: list[str] = Field(default_factory=list)
    missing_fields: list[str] = Field(default_factory=list)
    tools_used: list[str] = Field(default_factory=list)
    error_code: str | None = None
    errors: list[str] = Field(default_factory=list)
    telemetry: Telemetry = Field(default_factory=Telemetry)
