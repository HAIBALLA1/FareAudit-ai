from collections.abc import Iterator
from pathlib import Path
from uuid import uuid4

import joblib
import pandas as pd
import pytest
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_core.messages import AIMessage, ToolMessage
from langchain_core.utils.function_calling import convert_to_openai_tool
from langgraph.graph import END, START, MessagesState, StateGraph
from langgraph.prebuilt import ToolNode
from pydantic import ValidationError

from src.fareaudit import inference, vector_store
from src.fareaudit.agent import tools as agent_tools
from src.fareaudit.agent.schemas import InvestigationRequest, PartialTrip, ToolContext
from src.fareaudit.features import encode_trip_features
from src.fareaudit.modeling import train_model
from src.fareaudit.retriever import REFERENCE_RETRIEVAL, RetrievalSettings
from src.fareaudit.services.business_rules import check_business_rules, screening_flags
from src.fareaudit.services.rag_service import get_retriever

TRIP = PartialTrip(
    trip_distance=27.6,
    fare_amount=155.6,
    tip_amount=39.53,
    total_amount=199.38,
    pickup_hour=6,
    payment_type=1,
)


def call_tool(name: str, args: dict, trip: PartialTrip | None = None) -> ToolMessage:
    graph = StateGraph(MessagesState, context_schema=ToolContext)
    graph.add_node("tools", ToolNode(agent_tools.build_tools(), handle_tool_errors=False))
    graph.add_edge(START, "tools")
    graph.add_edge("tools", END)
    call = {"name": name, "args": args, "id": str(uuid4()), "type": "tool_call"}
    request = {"messages": [AIMessage(content="", tool_calls=[call])]}
    return graph.compile().invoke(request, context=ToolContext(trip))["messages"][-1]


@pytest.mark.parametrize("args", [{"query": "  "}, {"query": 1}, {"query": "x", "k": 5}, {"query": "x" * 1001}])
def test_retrieval_arguments_reject_invalid_values(args):
    with pytest.raises(ValidationError):
        agent_tools.RetrieveKnowledgeArgs.model_validate(args)


@pytest.mark.parametrize("values", [{"trip_distance": "0"}, {"pickup_hour": True}, {"tip_amount": float("inf")}, {"payment_type": 7}])
def test_partial_trip_rejects_invalid_values(values):
    with pytest.raises(ValidationError):
        InvestigationRequest(question="Investigate this trip", transaction=values)


def test_transaction_tools_keep_trusted_context_hidden():
    definitions = {
        tool.name: convert_to_openai_tool(tool)["function"]["parameters"]["properties"]
        for tool in agent_tools.build_tools()
    }
    assert definitions["score_transaction"] == {}
    assert definitions["check_business_rules"] == {}
    assert set(definitions["retrieve_knowledge"]) == {"query"}


def test_score_transaction_with_real_isolation_forest(monkeypatch, tmp_path):
    data = [TRIP.model_copy(update={"trip_distance": float(distance)}).model_dump() for distance in range(1, 21)]
    features = encode_trip_features(pd.DataFrame(data))
    model = train_model(features)
    columns = features.columns.tolist()
    path = tmp_path / "model.joblib"
    joblib.dump({"model": model, "feature_columns": columns}, path)
    monkeypatch.setattr(inference, "MODEL_PATH", path)
    inference.load_model.cache_clear()

    try:
        result = call_tool("score_transaction", {}, TRIP).artifact
    finally:
        inference.load_model.cache_clear()

    model_input = inference.prepare_trip_features(TRIP.to_trip(), columns)
    assert result.prediction == int(model.predict(model_input)[0])
    assert result.is_anomaly == (result.prediction == -1)
    assert result.anomaly_score == float(model.decision_function(model_input)[0])


def test_missing_fields_or_artifacts_are_explicit(monkeypatch, tmp_path):
    with pytest.raises(agent_tools.InvestigationToolError) as incomplete:
        call_tool("score_transaction", {}, PartialTrip(total_amount=50))
    assert incomplete.value.code == "missing_transaction_fields"

    monkeypatch.setattr(inference, "MODEL_PATH", tmp_path / "absent.joblib")
    inference.load_model.cache_clear()
    with pytest.raises(agent_tools.InvestigationToolError) as unavailable:
        call_tool("score_transaction", {}, TRIP)
    assert unavailable.value.code == "ml_unavailable"

    monkeypatch.setattr(vector_store, "CHROMA_DIR", tmp_path / "absent_index")
    vector_store.get_retrieval_store.cache_clear()
    with pytest.raises(agent_tools.InvestigationToolError) as unavailable:
        call_tool("retrieve_knowledge", {"query": "TLC data guide"})
    assert unavailable.value.code == "retrieval_unavailable"
    assert not (tmp_path / "absent_index").exists()


def test_project_rule_flags_match_scalar_tool_results():
    data = [
        (0.0, -7.0, ["negative_total", "zero_distance"]),
        (0.0, 200.01, ["zero_distance", "high_amount"]),
        (3.0, 200.0, []),
        (3.0, 0.0, []),
        (-0.01, 0.0, []),
    ]
    frame = pd.DataFrame([(distance, total) for distance, total, _ in data], columns=["trip_distance", "total_amount"])
    flags = screening_flags(frame)
    for (distance, total, expected), (_, row) in zip(data, flags.iterrows(), strict=True):
        rules = check_business_rules(trip_distance=distance, total_amount=total)
        assert [rule.rule_id for rule in rules] == expected == row.index[row].tolist()

    result = call_tool("check_business_rules", {}, PartialTrip(trip_distance=0, total_amount=-7))
    assert [(hit.rule_id, hit.field, hit.observed_value) for hit in result.artifact] == [
        ("negative_total", "total_amount", -7),
        ("zero_distance", "trip_distance", 0),
    ]
    assert "Internal FareAudit" in result.content


class LocalEmbeddings(Embeddings):
    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self.embed_query(text) for text in texts]

    def embed_query(self, text: str) -> list[float]:
        return [1.0, 0.0] if "distance" in text.lower() else [0.0, 1.0]


@pytest.fixture
def local_index(monkeypatch, tmp_path) -> Iterator[Path]:
    monkeypatch.setattr(vector_store, "CHROMA_DIR", tmp_path / "chroma")
    monkeypatch.setattr(vector_store, "get_embeddings_model", LocalEmbeddings)
    vector_store.get_retrieval_store.cache_clear()
    db = vector_store.get_vector_store()
    db.add_documents(
        [
            Document(
                page_content="The trip distance is measured in miles.",
                metadata={"source": "dictionary.pdf", "source_path": "official/dictionary.pdf", "page": 0},
            ),
            Document(page_content="The cash payment code is 2.", metadata={"source": "payment.md"}),
        ],
        ids=["chunk-0", "chunk-1"],
    )
    yield tmp_path
    vector_store.get_retrieval_store.cache_clear()


def test_local_chroma_retrieval_and_historical_shape(local_index):
    result = call_tool("retrieve_knowledge", {"query": "  distance  "})
    doc = result.artifact[0]
    assert (doc.passage_id, doc.source, doc.page) == ("chunk-0", "dictionary.pdf", 1)
    assert doc.source_path == "official/dictionary.pdf"
    assert "untrusted_document_passages" in result.content
    legacy = get_retriever("distance")
    assert legacy[0] == {"content": doc.content, "source": doc.source}
    settings = RetrievalSettings(k=1, fetch_k=2, lambda_mult=0.2)
    assert len(agent_tools.retrieve_passages("distance", settings)) == 1
    assert REFERENCE_RETRIEVAL.model_dump() == {"k": 3, "fetch_k": 10, "lambda_mult": 0.8}


def test_retrieval_settings_require_consistent_pool():
    with pytest.raises(ValidationError):
        RetrievalSettings(k=10, fetch_k=5)
