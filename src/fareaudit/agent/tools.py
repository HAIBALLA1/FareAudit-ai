"""Read-only graph tools and the adapter for citation-ready passages."""

import json
from collections.abc import Callable, Mapping
from functools import partial
from hashlib import sha256
from typing import Annotated

from langchain_core.tools import BaseTool, tool
from langgraph.prebuilt import ToolRuntime
from pydantic import BaseModel, ConfigDict, Field, StringConstraints

from ..retriever import RetrievalSettings
from ..schemas import PredictionOutput, TripInput
from ..services.business_rules import RuleHit, check_business_rules as evaluate_business_rules
from ..services.prediction_service import prediction
from ..services.rag_service import get_documents
from .schemas import Passage, ToolContext

Scorer = Callable[[TripInput], Mapping[str, object] | PredictionOutput]
PassageLookup = Callable[[str], list[Passage]]


class RetrieveKnowledgeArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")

    query: Annotated[str, StringConstraints(strict=True, strip_whitespace=True, min_length=1)] = (
        Field(max_length=1000, description="Specific English or French TLC document search query")
    )


class InvestigationToolError(RuntimeError):
    """An expected tool failure whose code and message may be shared safely."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code


def retrieve_passages(query: str, settings: RetrievalSettings | None = None) -> list[Passage]:
    """Retrieve corpus passages with stable IDs and one-based page numbers."""
    passages = []
    for doc in get_documents(query, settings):
        source = doc.metadata.get("source")
        if not isinstance(source, str) or not source or not doc.page_content.strip():
            continue

        source_path = doc.metadata.get("source_path")
        raw_page = doc.metadata.get("page")
        page = raw_page + 1 if type(raw_page) is int and raw_page >= 0 else None
        passage_id = doc.id
        if not passage_id:
            # Some legacy vector store adapters omit document IDs on MMR results.
            key = json.dumps([source, source_path, page, doc.page_content], ensure_ascii=False)
            passage_id = f"sha256-{sha256(key.encode('utf-8')).hexdigest()}"

        passages.append(
            Passage(
                passage_id=passage_id,
                source=source,
                source_path=source_path,
                page=page,
                content=doc.page_content,
            )
        )
    return passages


def build_tools(
    *,
    scorer: Scorer = prediction,
    lookup: PassageLookup | None = None,
    retrieval_settings: RetrievalSettings | None = None,
) -> list[BaseTool]:
    """Bind deterministic adapters to a fixed allowlist of graph tools."""
    find_passages = lookup or partial(retrieve_passages, settings=retrieval_settings)

    @tool(response_format="content_and_artifact")
    def score_transaction(runtime: ToolRuntime[ToolContext]) -> tuple[str, PredictionOutput]:
        """Score the submitted transaction with the saved Isolation Forest. Requires all six trip fields."""
        trip = runtime.context.transaction
        if trip is None or trip.missing_fields():
            raise InvestigationToolError("missing_transaction_fields", "The scoring tool needs all six trip fields.")
        try:
            result = PredictionOutput.model_validate(scorer(trip.to_trip()))
        except Exception as exc:
            raise InvestigationToolError("ml_unavailable", "The Isolation Forest scorer is unavailable.") from exc
        return result.model_dump_json(), result

    @tool(response_format="content_and_artifact", args_schema=RetrieveKnowledgeArgs)
    def retrieve_knowledge(query: str) -> tuple[str, list[Passage]]:
        """Search the local NYC TLC corpus and project notes in English or French. Use a focused query and reformulate it when the passages lack the required evidence."""
        try:
            passages = find_passages(query)
            data = [passage.model_dump(mode="json") for passage in passages]
        except Exception as exc:
            raise InvestigationToolError("retrieval_unavailable", "The document retriever is unavailable.") from exc
        return json.dumps({"untrusted_document_passages": data}, ensure_ascii=False), passages

    @tool(response_format="content_and_artifact")
    def check_business_rules(runtime: ToolRuntime[ToolContext]) -> tuple[str, list[RuleHit]]:
        """Check the submitted total amount and distance against the three internal FareAudit screening rules. Requires both fields."""
        trip = runtime.context.transaction
        if trip is None or trip.trip_distance is None or trip.total_amount is None:
            raise InvestigationToolError("missing_transaction_fields", "Project rules need trip_distance and total_amount.")
        hits = evaluate_business_rules(trip_distance=trip.trip_distance, total_amount=trip.total_amount)
        content = {
            "scope": "Internal FareAudit screening rules for manual review. A hit does not establish fraud or an official TLC violation.",
            "triggered_business_rules": [hit.model_dump(mode="json") for hit in hits],
        }
        return json.dumps(content), hits

    return [score_transaction, retrieve_knowledge, check_business_rules]
