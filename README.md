# FareAudit AI

FareAudit AI helps human reviewers investigate New York City Yellow Taxi trip
records. Ask a question in English or French, optionally attach a trip, and
receive a structured investigation with model results, screening flags and
traceable documentary findings. A statistical outlier or screening flag
warrants review and cannot establish fraud.

The historical Isolation Forest experiment flagged **358 of 20,000 trips**,
including **207** outside the project's three screening rules. The historical
MMR retrieval experiment reached **91.67% Hit@3** at the API configuration.
Agent quality and cost are measured separately. See [evaluation](#evaluation)
and the [historical results](#anomaly-detection-results).

## Run locally

Use Python 3.11. The first retrieval call needs the multilingual MiniLM weights
from Hugging Face or an existing local cache.

```bash
git clone https://github.com/HAIBALLA1/farebreak-ai.git FareAudit-ai
cd FareAudit-ai
python3.11 -m venv .venv
source .venv/bin/activate
# Linux CPU installation, also used in Docker and CI.
python -m pip install --index-url https://download.pytorch.org/whl/cpu 'torch==2.15.0'
python -m pip install -r requirements-dev.txt
cp .env.example .env
```

Set `OPENAI_API_KEY` in the ignored `.env` file for the agent. The default is
`LLM_PROVIDER=openai` and `LLM_MODEL=gpt-4o-mini`. Choose a model supporting tool
calling and native strict JSON-schema output. The scoring and retrieval API
routes work without an OpenAI key. See [runtime configuration](docs/LLMOPS.md).

### Provision the model and index

Download the January 2025 Yellow Taxi Parquet from [NYC TLC](https://www.nyc.gov/site/tlc/about/tlc-trip-record-data.page).
Train locally or supply the trusted `models/isolation_forest.joblib` artifact
from the same pipeline and scikit-learn version.

```bash
mkdir -p data/raw
curl --fail --location \
  --output data/raw/yellow_tripdata_2025-01.parquet \
  https://d37ci6vzurychx.cloudfront.net/trip-data/yellow_tripdata_2025-01.parquet
python -m scripts.train_model
uvicorn main:app --host 127.0.0.1 --port 8000 --log-level info
```

The repository includes a Chroma snapshot. Run `python -m scripts.index_knowledge`
before serving a changed or missing index. This rebuilds the collection from
`knowledge/`. Training writes the model, `metrics.json` and `cases_to_review.csv`.
Rebuilding or retraining replaces the corresponding local outputs.

### Use the API

[Swagger UI](http://127.0.0.1:8000/docs) exposes the request and response models.

```bash
curl -sS http://127.0.0.1:8000/agent/investigate \
  -H 'Content-Type: application/json' \
  -d '{
    "question": "Évalue cette course avec le modèle et les règles du projet. Que mesure trip_distance selon le dictionnaire TLC ?",
    "transaction": {
      "trip_distance": 27.6, "fare_amount": 155.6, "tip_amount": 39.53,
      "total_amount": 199.38, "pickup_hour": 6, "payment_type": 1
    }
  }'

curl -sS http://127.0.0.1:8000/agent/investigate \
  -H 'Content-Type: application/json' \
  -d '{"question":"Score this trip with Isolation Forest.","transaction":{"total_amount":18}}'
```

These requests illustrate a combined investigation and a request that needs
additional fields. The supplied trip is a historical model-only outlier.
The commands are examples for a configured agent.

| Endpoint | Contract |
|---|---|
| `POST /agent/investigate` | Accepts a question and optional complete or partial structured trip. Returns a report with ID, status, model prediction/score if computed, screening hits, findings, evidence, citations, next action, limitations, missing fields and tool telemetry. |
| `POST /predictions/` | Accepts a complete trip. Returns `prediction`, `is_anomaly` and `anomaly_score`. |
| `POST /rag/retriever` | Accepts `{"query":"What does trip_distance measure?"}`. Returns the reference retrieval results as `content` and `source`. |

`completed`, `needs_information` and `insufficient_evidence` are HTTP 200.
Input validation returns 422. Technical errors use a structured report with
`status: "error"` and an `error_code`. See [the error mapping](docs/LLMOPS.md).

## Agent architecture

```mermaid
flowchart TD
    API[FastAPI request validation] --> P[LangGraph planner]
    P -->|Tool chosen| T[ToolNode and call guard]
    T --> ML[Isolation Forest inference]
    T --> R[Deterministic screening rules]
    T --> K[Chroma MMR retrieval]
    ML --> O[Record observations]
    R --> O
    K --> O
    O -->|Budget available| P
    O -->|Budget reached| W[Structured report writer]
    P -->|No tool requested| W
    P -->|Provider or protocol error| E[Structured technical error]
    W --> V[Resolve passage IDs and attach deterministic outputs]
    V --> F[Investigation response]
    V -->|Invalid draft or citation| E
```

| Tool | Purpose |
|---|---|
| `score_transaction` | Scores the six validated trip fields through the same feature alignment and Isolation Forest inference as the prediction route. The decision function score is lower for more unusual trips. |
| `check_business_rules` | Checks negative total, zero distance and total above $200. The same predicates drive the training comparison. Hits record the field and value. These are FareAudit screening rules. |
| `retrieve_knowledge` | Searches indexed TLC PDFs and project notes in English or French. Returns passage text and ID, filename, and a one-based PDF page where available. |

The provider can choose a different tool at each turn, reformulate a search
after inspecting evidence, or stop. Scoring and screening tools receive the
validated transaction through graph context. The writer returns only a
restricted draft. Server code attaches numeric results and resolves citations
against retrieved passages. The graph records actions and observations for
the current request. See [design and trade-offs](docs/AGENT_ARCHITECTURE.md).

## Evaluation

```bash
python -m pytest tests/ -q
python -m Eval.run_agent_eval --help
```

The standard tests run with a deterministic fake LLM. They verify graph
transitions, tool contracts, the API and failure handling. They do not measure
the accuracy of a live provider.

The [evaluation protocol](Eval/rag_evaluation.md) documents the scenario
splits, metrics, export format and paired classical RAG comparison. The
classical baseline retrieves once and uses the same model, corpus and
reference retrieval settings. It is a useful candidate for direct lookup
questions. The agent can help when a lookup needs reformulation or an
investigation needs transaction evidence, at the potential cost of additional
calls. No live agent-vs-baseline scores were measured during this change.

## Anomaly detection results

The January 2025 experiment sampled **100,000** trips with seed `42`. After cleaning, **79,999** went into training and the **20,000** most recent went into the test set, covering January 26–31. The model used 12 features and 100 trees. The Isolation Forest setting `contamination=0.02` sets the decision threshold from the training scores.

The three comparison rules flag a negative total, a distance of zero, or a total above $200. The table counts each trip once.

| Result | Trips | Share of test set |
|---|---:|---:|
| Model only | 207 | 1.04% |
| Rules only | 774 | 3.87% |
| Both | 151 | 0.76% |
| Neither | 18,868 | 94.34% |

The model flagged **358 trips (1.79%)** and the rules flagged **925 (4.63%)**. Combining the signals produces **1,132 trips to review (5.66%)**, about **22% more** than the rule-based queue alone.

- **Model-only alerts** had a median distance of **17.69 miles** and a median total of **$88.44**. Among trips without any alert, those medians were **1.70 miles** and **$20.22**. The highest-ranked model-only case was **27.6 miles for $199.38**, just below the $200 rule threshold.
- **Rule coverage** differed by condition. The model flagged **28 of 620** trips with zero distance, **123 of 318** with a negative total, and **10 of 12** above $200. A trip can meet multiple rule conditions.

`metrics.json` records the test size, alert counts, and overlap. `cases_to_review.csv` includes up to 20 model-only cases with the lowest scores and up to 20 rules-only cases sampled with a fixed seed. The CSV supports investigation of individual examples. Estimating the share of useful alerts across the full queue calls for a representative sample and a consistent review rubric. Fraud precision and recall require verified labels.

## Retrieval results

Documents are split into 800-character chunks with 100-character overlap and embedded with `sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2`. The API uses **Maximal Marginal Relevance (MMR)** to select up to **3 passages** from **10 candidates**, with `lambda_mult=0.8` to favor relevance while allowing some diversity.

The benchmark contains **24 English and French questions**. A hit requires both the expected filename and the expected text fragment after normalization. Hit@K measures whether one of the first K passages matches. MRR averages the reciprocal rank of the first match, with zero for a miss.

| Configuration | Hit@1 | Hit@3 | Hit@5 | Hit@7 | MRR |
|---|---:|---:|---:|---:|---:|
| Similarity, k=3 | 75.00% | 87.50% | — | — | 0.8056 |
| Similarity, k=5 | 75.00% | 87.50% | 95.83% | — | 0.8243 |
| Similarity, k=7 | 75.00% | 87.50% | 95.83% | 100.00% | 0.8313 |
| MMR, k=3, fetch_k=10, λ=0.8 (historical run matching the API settings) | 75.00% | 91.67% | — | — | 0.8194 |
| MMR, k=5, fetch_k=15, λ=0.8 (experiment) | 75.00% | 91.67% | 100.00% | — | 0.8403 |

In the recorded experiments, MMR recovered **24 of 24 expected fragments within five results**. Similarity recovered **23 of 24** at the same depth. An earlier three-result MMR run with `lambda_mult=0.5` reached 79.17% Hit@3, compared with 91.67% for `0.8` at the same retrieval depth and candidate-pool size.

Parameter selection reused the benchmark questions, and the fragment matcher can reject a relevant passage that uses different wording. An independent question set with passage-level relevance labels is the next test of generalization.

Run the similarity and five-result MMR comparisons after indexing:

```bash
python evaluate_retriever.py
```

## Docker and CI

```bash
docker build -t fareaudit:local .
bash scripts/smoke_container.sh fareaudit:local
docker run --rm -p 127.0.0.1:8000:8000 --env-file .env \
  --mount "type=bind,src=$PWD/models/isolation_forest.joblib,dst=/app/models/isolation_forest.joblib,readonly" \
  --mount type=volume,src=fareaudit-hf-cache,dst=/app/.cache/huggingface \
  fareaudit:local
```

The image includes the corpus and Chroma snapshot and runs as UID/GID 10001.
Mount an alternate index directory at `/app/chroma_db` with that user's read and
write permissions if needed. Chroma's persistence layer needs write access.
The model is mounted separately. The smoke test uses a synthetic fitted
artifact and does not need a provider key. CI runs lint and tests, then builds
and smoke-tests the image. Pushes to `main` publish the tested image to GHCR
with the commit SHA and `latest` tags. [CI workflow](.github/workflows/ci.yml)

## Limits and next experiments

- The Isolation Forest represents a January 2025 population. Measure drift
  on later months and use reviewed labels before reporting fraud precision
  or recall. The decision score does not identify a causal feature.
- Passage ID validation proves provenance to the retrieved corpus. Claim
  entailment, relevance and resistance to adversarial text require evaluation.
- The corpus is a snapshot of reference documents. Reviewers should verify
  current rules before applying a regulatory interpretation.
- Production deployment would need API access control, ingress rate limits,
  capacity testing and a policy for sending authorized data to the LLM.

## Repository map

| Path | Purpose |
|---|---|
| `main.py`, `src/fareaudit/routers/` | FastAPI entry point and routes |
| `src/fareaudit/agent/` | Graph, provider adapter, prompt, report assembly and observability |
| `src/fareaudit/services/` | Shared scoring, screening and document retrieval |
| `scripts/train_model.py`, `scripts/index_knowledge.py` | Artifact generation |
| `evaluate_retriever.py`, `Eval/` | Historical retrieval benchmark and new investigation evaluator |
| `docs/LLMOPS.md`, `docs/AGENT_ARCHITECTURE.md` | Runtime controls and design rationale |
