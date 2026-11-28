# FareAudit AI

FareAudit AI helps prioritize New York City Yellow Taxi trips for manual review. A FastAPI service scores trips with Isolation Forest and retrieves relevant excerpts from NYC Taxi & Limousine Commission (TLC) documentation for questions in English or French.

On a chronological holdout of **20,000 trips**, the model flagged **358 trips**, including **207** outside the project's three screening rules. The retrieval benchmark is reported separately. [Anomaly detection results](#anomaly-detection-results) · [Retrieval results](#retrieval-results)

## Quickstart

Use Python 3.11, a shell, and `curl`. The first retrieval run needs network access to download the embedding model unless it is already cached.

### 1. Install dependencies

```bash
git clone https://github.com/HAIBALLA1/farebreak-ai.git FareAudit-ai
cd FareAudit-ai
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt langchain-community pypdf sentence-transformers
```

The install command includes the three dependencies that the document loader and embedding pipeline require in addition to `requirements.txt`.

### 2. Train and generate the evaluation reports

Download the January 2025 Yellow Taxi dataset from the [NYC TLC trip record data page](https://www.nyc.gov/site/tlc/about/tlc-trip-record-data.page), or use the direct download below.

```bash
mkdir -p data/raw
curl --fail --location \
  --output data/raw/yellow_tripdata_2025-01.parquet \
  https://d37ci6vzurychx.cloudfront.net/trip-data/yellow_tripdata_2025-01.parquet
python -m scripts.train_model
```

The command saves the trained model and feature metadata to `models/isolation_forest.joblib`. It also writes `metrics.json` and `cases_to_review.csv` in `data/processed/evaluation/`. Rerunning training replaces those files.

### 3. Index the documents and start the API

```bash
python -m scripts.index_knowledge
uvicorn main:app --host 127.0.0.1 --port 8000
```

Indexing rebuilds the existing FareAudit collection under `chroma_db/`. Run it before starting the API and repeat it after changing the corpus, chunking settings, or embedding model.

### 4. Try a trip from the evaluation

Submit a trip flagged by the model alone in the recorded run. Ask what the distance field measures to bring the relevant documentation into the review.

```bash
curl --fail --silent --show-error http://127.0.0.1:8000/predictions/ \
  -H 'Content-Type: application/json' \
  -d '{"trip_distance":27.6,"fare_amount":155.6,"tip_amount":39.53,"total_amount":199.38,"pickup_hour":6,"payment_type":1}'

curl --fail --silent --show-error http://127.0.0.1:8000/rag/retriever \
  -H 'Content-Type: application/json' \
  -d '{"query":"Que représente trip_distance ?"}'
```

| Endpoint | Response |
|---|---|
| `POST /predictions/` | `prediction` (`-1` for an outlier, `1` for an inlier), `is_anomaly`, and `anomaly_score`. Lower scores indicate more unusual trips. |
| `POST /rag/retriever` | Up to three ranked passages, each with `content` and the `source` filename. |

In the recorded run, this trip scored approximately `-0.0832` and was flagged for review. The French question retrieved three passages, with `yellow_taxi_data_dictionary.pdf` as the first source.

Try both endpoints in the [interactive API docs](http://127.0.0.1:8000/docs).

## Architecture

```mermaid
flowchart LR
    A[NYC TLC Parquet] --> B[Clean, split by date, and encode trips]
    B --> C[Train and evaluate Isolation Forest]
    C --> D[(Model and feature metadata)]
    C --> E[Metrics and review cases]
    F[TLC PDFs and project notes] --> G[Chunk documents and embed with multilingual MiniLM]
    G --> H[(ChromaDB collection)]
    D --> I[FastAPI prediction endpoint]
    H --> J[FastAPI passage retrieval endpoint]
```

The training pipeline uses PyArrow, Pandas, NumPy, and scikit-learn. Training and inference share a one-hot encoder for payment codes 0 through 6 and align columns to the saved model schema. The retrieval pipeline uses LangChain, Sentence Transformers, and ChromaDB. The knowledge base contains the TLC data dictionary and user guide, along with project notes on payment codes, fare fields, and exploratory screening rules. [Knowledge corpus](knowledge/)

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

## Testing and delivery

```bash
python -m pytest tests/ -q
```

The tests cover request and prediction schemas, shared payment encoding, and compatibility with older feature lists. GitHub Actions runs pytest on pushes and pull requests. Successful pushes to `main` also build and publish a Docker image to GHCR, tagged with `latest` and the commit SHA. [CI workflow](.github/workflows/ci.yml)

For a runnable container, the image needs the document dependencies from the quickstart and the trained artifact at `/app/models/isolation_forest.joblib`. The current Dockerfile installs from `requirements.txt`, and a clean CI checkout relies on an externally supplied model. The local quickstart covers the full pipeline. [Dockerfile](Dockerfile)

## Repository map

| Path | Purpose |
|---|---|
| `scripts/train_model.py` | Train the model and write the evaluation reports |
| `src/fareaudit/` | Data preparation, feature encoding, inference, retrieval, and API routes |
| `main.py` | FastAPI application entry point |
| `scripts/index_knowledge.py` and `knowledge/` | Indexing entry point and reference corpus |
| `evaluate_retriever.py` | Run and compare the retrieval configurations |
| `tests/` | Automated schema and inference tests |

## Next steps

1. Review alert samples and check how the model and rule coverage behave on a later month.
2. Evaluate retrieval on held-out questions and measure query latency.
3. Explore generating answers with citations and abstaining when the retrieved passages provide insufficient evidence.
