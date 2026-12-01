import asyncio
from collections.abc import Callable

import httpx
import openai
import pytest
from fastapi.testclient import TestClient
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from pydantic import SecretStr

from main import app
from src.fareaudit.agent.errors import InvestigationError
from src.fareaudit.agent.llm import OpenAIInvestigationLLM, Usage
from src.fareaudit.agent.reporting import ReportDraft
from src.fareaudit.agent.schemas import InvestigationRequest, Passage
from src.fareaudit.agent.service import InvestigationService
from src.fareaudit.agent.settings import AgentSettings
from src.fareaudit.agent.tools import build_tools
from src.fareaudit.routers import agent, predictions, rag

TRIP = dict(trip_distance=0, fare_amount=-10, tip_amount=0, total_amount=-10,
            pickup_hour=9, payment_type=4)
PASSAGE = Passage(passage_id="chunk-5", source="dictionary.pdf", source_path="official/dictionary.pdf",
                  page=2, content="Trip distance is measured in miles.")
USAGE = Usage(input_tokens=10, output_tokens=5, total_tokens=15)


def action(name, args=None, *, turn=0):
    return AIMessage(content="This planner prose is discarded.", tool_calls=[
        {"name": name, "args": args or {}, "id": f"call_{turn}"},
    ])


def draft(status="completed", ids=()):
    return ReportDraft(
        status=status, summary="Observations are available for review.",
        recommendation="Review the original trip record.", limitations=["Manual review is required."],
        findings=[{"claim": "Distance is measured in miles.", "passage_ids": list(ids)}] if ids else [],
    )


class FakeLLM:
    def __init__(self, policy: Callable, report=None):
        self.policy = policy
        self.report = report or draft()

    async def decide(self, messages):
        question = next(m.content for m in messages if isinstance(m, HumanMessage))
        observations = [m for m in messages if isinstance(m, ToolMessage)]
        return self.policy(question, observations), USAGE

    async def finalize(self, messages):
        assert all(m.content == "" for m in messages if isinstance(m, AIMessage))
        return self.report, USAGE


def service(policy, *, report=None, lookup=None, scorer=None, **settings):
    return InvestigationService(
        AgentSettings(**settings), llm=FakeLLM(policy, report),
        tools=build_tools(
            scorer=scorer or (lambda trip: {
                "prediction": -1, "is_anomaly": True, "anomaly_score": -0.083,
            }),
            lookup=lookup or (lambda query: [PASSAGE]),
        ),
    )


def run(investigator, question="Inspect this trip.", transaction=None):
    return asyncio.run(investigator.investigate(
        InvestigationRequest(question=question, transaction=transaction)
    ))


def test_dynamic_selection_reformulation_and_combination():
    lookups = []

    def lookup(query):
        lookups.append(query)
        return [] if query == "first query" else [PASSAGE]

    def policy(question, observations):
        turn = len(observations)
        if question == "What is distance?":
            if turn == 0:
                return action("retrieve_knowledge", {"query": "first query"})
            if observations[-1].artifact == []:
                return action("retrieve_knowledge", {"query": "TLC trip_distance units"}, turn=turn)
        else:
            actions = [
                ("check_business_rules", {}),
                ("score_transaction", {}),
                ("retrieve_knowledge", {"query": "TLC trip_distance units"}),
            ]
            if turn < len(actions):
                name, args = actions[turn]
                return action(name, args, turn=turn)
        return AIMessage(content="Ready")

    investigator = service(policy, report=draft(ids=["chunk-5"]), lookup=lookup)
    document = run(investigator, "What is distance?", transaction=TRIP)
    trip = run(investigator, transaction=TRIP)

    assert lookups == ["first query", "TLC trip_distance units", "TLC trip_distance units"]
    assert document.tools_used == ["retrieve_knowledge", "retrieve_knowledge"]
    assert document.ml_prediction is None
    assert document.citations[0].page == 2
    assert trip.tools_used == ["check_business_rules", "score_transaction", "retrieve_knowledge"]
    assert (trip.ml_prediction, trip.is_anomaly, trip.anomaly_score) == (-1, True, -0.083)
    assert [rule.rule_id for rule in trip.triggered_business_rules] == ["negative_total", "zero_distance"]
    assert trip.telemetry.iterations == 4
    assert trip.telemetry.total_tokens == 75
    assert trip.investigation_id != document.investigation_id


def test_rules_on_partial_trip_and_missing_for_score():
    partial = {"trip_distance": 0, "total_amount": 200}
    rules = run(service(lambda _, o: AIMessage(content="") if o else action("check_business_rules")),
                transaction=partial)
    assert rules.status == "completed"
    assert [hit.rule_id for hit in rules.triggered_business_rules] == ["zero_distance"]
    scoring = run(service(
        lambda _, o: AIMessage(content="") if o else action("score_transaction"), report=draft("needs_information"),
    ), transaction=partial)
    assert scoring.status == "needs_information"
    assert scoring.missing_fields == ["fare_amount", "tip_amount", "pickup_hour", "payment_type"]
    assert scoring.tools_used == []
    assert scoring.errors == ["missing_transaction_fields"]


@pytest.mark.parametrize(("limits", "expected"), [
    ({"max_iterations": 2}, "iteration_limit"),
    ({"max_tool_calls": 2}, "tool_call_limit"),
])
def test_budgets_and_duplicate_tool_calls(limits, expected):
    calls = []

    def lookup(query):
        calls.append(query)
        return []

    result = run(service(
        lambda _, o: action("retrieve_knowledge", {"query": "same query" if not o else " SAME   QUERY "},
                            turn=len(o)),
        lookup=lookup, **limits,
    ))
    assert len(calls) == 1
    assert result.telemetry.iterations == 2
    assert result.telemetry.tool_calls == 2
    assert [event.outcome for event in result.telemetry.tool_events] == ["success", "rejected"]
    assert result.errors == ["duplicate_tool_call", expected]
    assert result.status == "insufficient_evidence"


@pytest.mark.parametrize(("name", "args", "expected"), [
    ("score_transaction", {"total_amount": 0}, "invalid_tool_arguments"),
    ("retrieve_knowledge", {"query": "../", "path": "/etc"}, "invalid_tool_arguments"),
    ("private-command-tool", {}, "unknown_tool"),
])
def test_tools_cannot_receive_invented_values_or_use_unregistered_capabilities(name, args, expected):
    result = run(service(lambda _, o: AIMessage(content="") if o else action(name, args)), transaction=TRIP)
    assert result.errors == [expected]
    assert result.tools_used == []
    assert result.status == "insufficient_evidence"


def test_invalid_citation_and_structured_output():
    policy = lambda _, o: AIMessage(content="") if o else action("retrieve_knowledge", {"query": "TLC"})
    forged = run(service(policy, report=draft(ids=["forged"])))
    assert (forged.status, forged.error_code, forged.citations) == ("error", "invalid_citation", [])
    assert forged.evidence == [PASSAGE]
    malformed = run(service(policy, report={"status": "invalid"}))
    assert malformed.error_code == "invalid_structured_output"


@pytest.mark.parametrize(("name", "code"), [
    ("retrieve_knowledge", "retrieval_unavailable"), ("score_transaction", "ml_unavailable"),
])
def test_backend_unavailable(name, code):
    def unavailable(_):
        raise FileNotFoundError("never expose this local path")

    result = run(service(
        lambda _, o: AIMessage(content="") if o else action(name, {"query": "TLC"} if
                                                            name == "retrieve_knowledge" else {}),
        scorer=unavailable, lookup=unavailable,
    ), transaction=TRIP)
    assert result.status == "error"
    assert result.error_code == code
    assert "never expose" not in result.model_dump_json()


def test_timeout_and_isolation():
    class SlowLLM(FakeLLM):
        async def decide(self, messages):
            await asyncio.sleep(10)
            return await super().decide(messages)

    investigator = InvestigationService(AgentSettings(timeout_seconds=0.02), llm=SlowLLM(None))
    assert run(investigator).error_code == "agent_timeout"

    same_service = service(
        lambda q, o: action("score_transaction") if q == "score" and not o else AIMessage(content="")
    )

    async def concurrent():
        return await asyncio.gather(
            same_service.investigate(InvestigationRequest(question="score", transaction=TRIP)),
            same_service.investigate(InvestigationRequest(question="out of scope")),
        )

    scored, other = asyncio.run(concurrent())
    assert scored.ml_prediction == -1
    assert other.ml_prediction is None
    assert other.tools_used == []
    assert other.status == "insufficient_evidence"
    assert scored.investigation_id != other.investigation_id


@pytest.mark.parametrize(("exception", "code"), [
    (openai.APITimeoutError(httpx.Request("POST", "https://example.invalid")), "llm_timeout"),
    (openai.APIConnectionError(request=httpx.Request("POST", "https://example.invalid")), "llm_network_error"),
    (openai.RateLimitError("private", response=httpx.Response(
        429, request=httpx.Request("POST", "https://example.invalid")), body=None), "llm_rate_limit"),
    (openai.AuthenticationError("private", response=httpx.Response(
        401, request=httpx.Request("POST", "https://example.invalid")), body=None), "llm_authentication"),
])
def test_provider_errors(exception, code):
    model = OpenAIInvestigationLLM.__new__(OpenAIInvestigationLLM)
    model.max_retries = 0

    async def fail():
        raise exception

    with pytest.raises(InvestigationError, match=code):
        asyncio.run(model._invoke(fail))


def test_openai_can_bind_strict_schema_offline():
    model = OpenAIInvestigationLLM(AgentSettings(api_key=SecretStr("placeholder")), build_tools())
    assert model.planner and model.writer


def test_api_and_legacy_routes(monkeypatch):
    investigator = service(lambda _, o: AIMessage(content="") if o else action("score_transaction"))
    app.dependency_overrides[agent.service_factory] = lambda: lambda: investigator
    monkeypatch.setattr(predictions, "prediction", lambda trip: {
        "prediction": 1, "is_anomaly": False, "anomaly_score": 0.1,
    })
    monkeypatch.setattr(rag, "get_retriever", lambda query: [{"content": query, "source": "official.pdf"}])
    try:
        with TestClient(app) as client:
            response = client.post("/agent/investigate", json={"question": "Score", "transaction": TRIP})
            assert response.status_code == 200
            assert response.json()["ml_prediction"] == -1
            assert client.post("/agent/investigate", json={"question": "  "}).status_code == 422
            assert client.post("/predictions/", json=TRIP).json()["prediction"] == 1
            assert client.post("/rag/retriever", json={"query": "distance"}).json() == [
                {"content": "distance", "source": "official.pdf"},
            ]
            assert "/agent/investigate" in client.get("/openapi.json").json()["paths"]
    finally:
        app.dependency_overrides.pop(agent.service_factory)


def test_api_provider_missing(monkeypatch):
    def unconfigured():
        raise InvestigationError("llm_not_configured")

    monkeypatch.setattr(agent, "get_investigation_service", unconfigured)
    with TestClient(app) as client:
        response = client.post("/agent/investigate", json={"question": "Que signifie cet écart ?"})
    assert response.status_code == 503
    assert response.json()["error_code"] == "llm_not_configured"
    assert response.json()["summary"].startswith("Une erreur")
