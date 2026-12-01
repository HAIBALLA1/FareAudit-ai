"""Compose the agent and translate graph results into the public report."""

import asyncio
import re
from functools import lru_cache
from threading import Lock
from uuid import UUID, uuid4

from langchain_core.messages import HumanMessage, SystemMessage
from langchain_core.tools import BaseTool
from langsmith import tracing_context
from pydantic import ValidationError

from .errors import InvestigationError
from .graph import build_graph
from .llm import InvestigationLLM, create_llm
from .prompts import SYSTEM_PROMPT
from .reporting import assemble_report
from .schemas import InvestigationRequest, InvestigationResponse, PartialTrip
from .settings import AgentSettings
from .state import InvestigationContext, InvestigationState
from .telemetry import Observer, logger
from .tools import build_tools

_BACKEND_ERRORS = {"ml_unavailable": "score_transaction", "retrieval_unavailable": "retrieve_knowledge"}
_SERVICE_LOCK = Lock()


def _is_french(question: str) -> bool:
    return bool(re.search(
        r"\b(je|vous|peux|pouvez|quel(?:le)?s?|est|sont|pourquoi|comment|que|"
        r"cette|analysez|expliquez|vérifie[rz]?|donnez|merci)\b",
        question.lower(),
    ))


def error_report(
    request: InvestigationRequest, code: str, *, investigation_id: UUID | None = None, **fields
) -> InvestigationResponse:
    french = _is_french(request.question)
    return InvestigationResponse(
        investigation_id=investigation_id or uuid4(), status="error", error_code=code,
        summary=("Une erreur technique a interrompu l’investigation."
                 if french else "A technical error interrupted the investigation."),
        recommendation=("Consultez le code d’erreur et relancez l’investigation après résolution."
                        if french else "Check the error code and retry after resolving the issue."),
        limitations=[("Les observations disponibles sont partielles."
                      if french else "The available observations are incomplete.")],
        **fields,
    )


class InvestigationService:
    def __init__(
        self, settings: AgentSettings, *, llm: InvestigationLLM | None = None,
        tools: list[BaseTool] | None = None,
    ):
        self.settings = settings
        available_tools = build_tools() if tools is None else tools
        self.llm = create_llm(settings, available_tools) if llm is None else llm
        self.graph = build_graph(self.llm, available_tools, settings)
        self.observer = Observer(settings)

    async def investigate(self, request: InvestigationRequest) -> InvestigationResponse:
        investigation_id = uuid4()
        context = InvestigationContext(transaction=request.transaction)
        trip = request.transaction or PartialTrip()
        missing = trip.missing_fields()
        instructions = (
            f"Missing scoring fields: {', '.join(missing) or 'none'}. "
            f"Missing screening fields: {', '.join(trip.missing_rule_fields()) or 'none'}. "
            "These are request metadata. Missing fields are only necessary if the request "
            "calls for scoring or screening. A documentation-only answer can proceed."
        )
        state: InvestigationState = {}
        code = None
        try:
            # Automatic instrumentation would capture raw model messages and tool data.
            with tracing_context(enabled=False):
                async with asyncio.timeout(self.settings.timeout_seconds):
                    state = await self.graph.ainvoke(
                        {"question": request.question, "messages": [
                            SystemMessage(content=f"{SYSTEM_PROMPT}\n\n{instructions}"),
                            HumanMessage(content=request.question),
                        ]},
                        context=context,
                        config={"recursion_limit": 3 * self.settings.max_iterations + 4},
                    )
            code = state.get("error_code")
        except TimeoutError:
            code = "agent_timeout"
        except InvestigationError as exc:
            code = exc.code
        except Exception as exc:
            code = "internal_error"
            logger.error("agent_execution_failed", extra={
                "investigation_id": str(investigation_id), "error_type": type(exc).__name__,
            })

        prediction = state.get("prediction")
        telemetry = context.metrics.snapshot(self.settings)
        tools_used = [event.name for event in context.metrics.tools if event.outcome != "rejected"]
        evidence = state.get("evidence", [])
        errors = list(dict.fromkeys(state.get("errors", [])))
        available_tools = {
            event.name for event in context.metrics.tools if event.outcome == "success"
        }
        backend_code = next(
            (error for error in errors if error in _BACKEND_ERRORS
             and _BACKEND_ERRORS[error] not in available_tools), None,
        )
        fields = {
            "investigation_id": investigation_id,
            "ml_prediction": prediction.prediction if prediction else None,
            "is_anomaly": prediction.is_anomaly if prediction else None,
            "anomaly_score": prediction.anomaly_score if prediction else None,
            "triggered_business_rules": state.get("rules", []),
            "tools_used": tools_used,
            "errors": errors,
            "telemetry": telemetry,
        }
        try:
            if code or backend_code:
                raise InvestigationError(code or backend_code)
            draft = state["draft"]
            if draft.status == "needs_information":
                missing = (
                    trip.missing_rule_fields()
                    if "score_transaction" not in {event.name for event in context.metrics.tools}
                    and "check_business_rules" in {event.name for event in context.metrics.tools}
                    else missing
                )
                if not missing:
                    draft = draft.model_copy(update={"status": "insufficient_evidence"})
            if draft.status == "completed" and not (
                draft.findings or {"score_transaction", "check_business_rules"} & available_tools
            ):
                french = _is_french(request.question)
                draft = draft.model_copy(update={
                    "status": "insufficient_evidence",
                    "summary": ("Aucune preuve suffisante ne permet de répondre."
                                if french else "The available evidence does not support an answer."),
                    "recommendation": ("Précisez la demande ou fournissez d’autres éléments."
                                       if french else "Clarify the request or provide more evidence."),
                })
            if limit := state.get("limit"):
                errors.append(limit)
                message = (
                    "La limite d’appels de l’investigation a été atteinte."
                    if _is_french(request.question) else "The investigation call budget was reached."
                )
                draft = draft.model_copy(update={"limitations": [*draft.limitations, message]})
            response = assemble_report(
                draft, evidence=evidence,
                missing_fields=missing if draft.status == "needs_information" else [],
                **fields,
            )
        except (InvestigationError, ValidationError) as exc:
            code = exc.code if isinstance(exc, InvestigationError) else "invalid_structured_output"
            response = error_report(request, code, evidence=evidence, **fields)
        self.observer.publish(response, context.metrics)
        return response


@lru_cache(maxsize=1)
def _load_service() -> InvestigationService:
    try:
        return InvestigationService(AgentSettings.from_env())
    except (ValidationError, ValueError):
        raise InvestigationError("agent_configuration") from None


def get_investigation_service() -> InvestigationService:
    """Load and reuse agent components independently of the legacy routes."""
    with _SERVICE_LOCK:
        return _load_service()
