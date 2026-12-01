"""Validate the report draft and attach source metadata from tool evidence."""

from typing import Literal

from pydantic import BaseModel, ConfigDict

from .errors import InvestigationError
from .schemas import Citation, DocumentFinding, InvestigationResponse, Passage


class ReportDraft(BaseModel):
    """Provider-facing schema. All fields are required for strict structured output."""

    model_config = ConfigDict(extra="forbid")

    status: Literal["completed", "needs_information", "insufficient_evidence"]
    summary: str
    findings: list[DocumentFinding]
    recommendation: str
    limitations: list[str]


def resolve_citations(draft: ReportDraft, evidence: list[Passage]) -> list[Citation]:
    passages = {passage.passage_id: passage for passage in evidence}
    cited: dict[str, Citation] = {}
    if not draft.summary.strip() or not draft.recommendation.strip():
        raise InvestigationError("invalid_structured_output")
    for finding in draft.findings:
        if not finding.claim.strip() or not finding.passage_ids:
            raise InvestigationError("invalid_citation")
        for passage_id in finding.passage_ids:
            if passage_id not in passages:
                raise InvestigationError("invalid_citation")
            passage = passages[passage_id]
            cited[passage_id] = Citation(
                passage_id=passage_id,
                source=passage.source,
                source_path=passage.source_path,
                page=passage.page,
            )
    return list(cited.values())


def assemble_report(
    draft: ReportDraft, *, evidence: list[Passage], **deterministic_fields
) -> InvestigationResponse:
    return InvestigationResponse(
        **draft.model_dump(),
        evidence=evidence,
        citations=resolve_citations(draft, evidence),
        **deterministic_fields,
    )
