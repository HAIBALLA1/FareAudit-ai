#!/usr/bin/env bash
set -euo pipefail

image=${1:-fareaudit:ci}
container=$(docker run --detach --network none \
    --env OPENAI_API_KEY= --env HF_HUB_OFFLINE=1 "$image")

cleanup() {
    status=$?
    if (( status != 0 )); then
        docker logs "$container" >&2
    fi
    docker rm --force "$container" >/dev/null
}
trap cleanup EXIT

docker exec --interactive "$container" python - <<'PY'
"""Smoke test the running image with a disposable synthetic ML artifact."""

from json import dumps, load
from math import isfinite
from time import sleep
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

import joblib
import pandas as pd
from chromadb import PersistentClient
from sklearn.ensemble import IsolationForest

from src.fareaudit.config import MODEL_FEATURES, MODEL_PATH, PROJECT_ROOT
from src.fareaudit.document_loader import load_data
from src.fareaudit.features import encode_trip_features

trips = pd.DataFrame(
    [(2 + i / 10, 10 + i, 2, 15 + i, i % 24, 1 + i % 2) for i in range(32)],
    columns=MODEL_FEATURES,
)
features = encode_trip_features(trips)
model = IsolationForest(n_estimators=8, random_state=42).fit(features)
joblib.dump({"model": model, "feature_columns": features.columns.tolist()}, MODEL_PATH)

assert any(document.metadata.get("file_type") == "pdf" for document in load_data())
collection = PersistentClient(path=str(PROJECT_ROOT / "chroma_db")).get_collection(
    "fareaudit_knowledge", embedding_function=None,
)
assert collection.count() > 0

def request(endpoint, body=None):
    data = dumps(body).encode() if body is not None else None
    headers = {"Content-Type": "application/json"} if data is not None else {}
    return urlopen(Request(f"http://127.0.0.1:8000{endpoint}", data, headers), timeout=5)

for attempt in range(30):
    try:
        with request("/openapi.json") as response:
            paths = load(response)["paths"]
        break
    except URLError:
        if attempt == 29:
            raise
        sleep(1)

for path in ("/predictions/", "/rag/retriever", "/agent/investigate"):
    assert "post" in paths[path], f"Missing API endpoint {path}"

with request("/predictions/", trips.iloc[0].to_dict()) as response:
    result = load(response)
    assert response.status == 200 and result["prediction"] in (-1, 1)
    assert result["is_anomaly"] == (result["prediction"] == -1)
    assert isfinite(result["anomaly_score"])

try:
    with request("/agent/investigate", {"question": "What does payment_type mean?"}):
        raise AssertionError("Expected a provider configuration error")
except HTTPError as exc:
    assert exc.code == 503
    result = load(exc)
    assert result["status"] == "error"
    assert result["error_code"] == "llm_not_configured"

print("Smoke test passed (prediction, provisioned corpus, OpenAPI, provider configuration).")
PY
