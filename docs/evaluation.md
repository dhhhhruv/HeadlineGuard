# Evaluation guide

## What is being evaluated

The sentiment runner evaluates **headline sentiment** against the
`expected_sentiment` labels in a CSV file. The evaluation runner also measures a
small deterministic keyword baseline, and applies the configured sentiment voters to the same examples in live mode.

This sentiment evaluation does not measure company identification, relationship
verification, exchange listing checks, reviewer quality, or whether a simulated
signal is safe. Those require separate evaluation criteria.

## Datasets

- `data/golden_set.csv` is the labeled reference set used for evaluation. Its
  sentiment target is `headline_tone`, based on the headline and summary.
- `data/dev_set.csv` is a smaller development set for checking behavior while
  changes are being made. Do not treat its small sample as proof of general
  performance.
- Synthetic rows describe hypothetical events. Their labels are examples for
  testing and must not be presented as real historical events.

Keep evaluation examples independent of the implementation being measured.
When revising a label, record the reason in the dataset notes and review the
change independently; do not change labels just to improve a score.

## Metrics

The evaluator reports accuracy, precision, recall, F1, and a confusion matrix.

- **Accuracy** is the fraction of examples whose predicted label matches the
  reference label.
- **Precision** for a label is the fraction of predictions for that label that
  were correct.
- **Recall** is the fraction of reference examples for a label that were found.
- **F1** combines precision and recall. Macro F1 is the unweighted mean of the
  per-label F1 scores, so each sentiment class contributes equally.
- **Support** is the number of reference examples for a label.
- A prediction error is counted separately from the genuine `unclear` label
  and remains in the accuracy denominator.

Small datasets can produce large score changes from one example. Always report
the number of examples and per-label support with aggregate metrics.

### Retrieval metrics

The evaluation package also provides offline Precision@K and Recall@K for a
ranked list of retrieved document IDs and independently labeled relevant
document IDs. It reports per-query scores and their macro averages. Precision
uses `K` as its denominator, so a query that returns fewer than `K` documents
counts missing ranks as misses. Each query must have at least one labeled
relevant document.

These metrics do not run a vector database, embedding model, or reranker. A
retrieval benchmark still needs human relevance judgments for each query. The
current golden and development sets label sentiment and company outcomes; they
do not yet provide passage-level relevance labels, so no retrieval scores are
published for them. The same relevance judgments can be used to measure the
initial retrieval ranking and the reranked output separately.

### Run a retrieval benchmark

`headlineguard.evaluation.retrieval_benchmark` compares ranked document IDs
from the vector search and reranker against independently prepared relevance
labels. The judgment CSV requires `query_id`, `query`, `relevant_doc_id`,
`source_url`, and `rationale`. Add one row for each relevant passage, keep the
query text identical across a query's rows, and label all relevant passages in
the fixed benchmark corpus. Review labels independently of the rankings.

The rankings JSON maps each query ID to `vector` and `reranked` arrays of
document IDs, in rank order. The runner does not call the retriever or any
external service; rankings must be saved separately. For example:

```bash
PYTHONPATH=src .venv/bin/python -m headlineguard.evaluation.retrieval_benchmark \
  data/retrieval_relevance.csv results/retrieval_rankings.json \
  --k 5 --output results/retrieval_benchmark.json
```

The report includes Precision@K and Recall@K for both stages and the metric
difference after reranking. `data/retrieval_relevance.csv` is an initial
three-query pilot set. Its source URLs point to reports checked for the query
claims, and its document IDs follow the `index_articles()` URL-hash convention.
It is too small to support general performance claims. The repository does not
yet contain real retrieval rankings, so do not report retrieval scores until
rankings have been generated and the relevance labels have been reviewed
independently.

## Local evidence retrieval prototype

The verification package includes an optional local evidence index. It embeds
source-linked text chunks, retrieves a larger candidate set from persistent
Chroma storage, and reranks those candidates with a local CrossEncoder. Both
models load from local paths only; they do not call OpenRouter. Download model
files separately before using the concrete local-model factory:

```bash
python -m pip install -r requirements-retrieval.txt
```

Each indexed record must have a unique ID, nonblank text, and metadata with a
valid `source_url` and nonblank `source_type`. Other scalar metadata such as
company name, ticker, publication date, and verification status is retained
for filtering and traceability. Similarity and reranker scores only order
candidate evidence. They do not verify company identity, listing status, or
the truth of a news event. Retrieval scores should not be reported until a
separate relevance-labeled query set is prepared.

Use `index_documents()` for source-linked text passages such as independently
verified company profile material; keep the existing SQLite `EntityFact`
memory as the source of truth for verified facts. `index_articles()` accepts
`ArticleResult` records, skips failed or empty fetches, and marks indexed news
claims as unverified.

Example after downloading compatible embedding and reranker models to local
directories:

```python
from headlineguard.verification.retrieval import EvidenceRetriever

retriever = EvidenceRetriever.from_local_models(
    persist_directory="data/evidence_vectors",
    embedding_model_path="models/evidence-embedding",
    reranker_model_path="models/evidence-reranker",
)
retriever.index_documents([
    {
        "id": "article-123-chunk-0",
        "text": "A source passage to investigate...",
        "metadata": {
            "source_url": "https://example.com/article",
            "source_type": "article",
            "published_at": "2026-12-01",
        },
    }
])
candidates = retriever.search(
    "Headline about a company and its business relationship",
    retrieve_k=20,
    top_k=5,
)
```

The resulting candidates are not wired into the agent pipeline yet. They must
still pass the project's existing independent verification and decision rules.

## Initial keyword baseline results

These are measured keyword-baseline results from the current datasets. They are
not results for the integrated AI agent.

| Dataset | Correct | Accuracy | Macro F1 |
| --- | ---: | ---: | ---: |
| `data/golden_set.csv` | 16 / 30 | 53.3% | 53.3% |
| `data/dev_set.csv` | 5 / 10 | 50.0% | 44.8% |

The baseline uses a fixed list of positive, negative, and neutral words. It
often misses cases that require combining positive and negative facts, and it
can label sentiment as unclear when the text expresses a view without using one
of its listed terms. The development set is small, so these observations are
diagnostic rather than conclusive.

## Reproduce baseline results

From the repository root, using Python 3.11+ and the project virtual
environment, run:

```bash
PYTHONPATH=src .venv/bin/python - <<'PY'
from headlineguard.evaluation.baseline import keyword_baseline
from headlineguard.evaluation.metrics import classification_metrics
from headlineguard.evaluation.runner import SENTIMENT_LABELS, load_evaluation_rows

for dataset in ("data/golden_set.csv", "data/dev_set.csv"):
    rows = load_evaluation_rows(dataset)
    expected = [row["expected_sentiment"] for row in rows]
    predicted = [
        keyword_baseline(row["headline"], row["summary"] or None)
        for row in rows
    ]
    metrics = classification_metrics(
        expected, predicted, labels=SENTIMENT_LABELS
    )
    macro_f1 = sum(
        scores["f1"] for scores in metrics["per_label"].values()
    ) / len(SENTIMENT_LABELS)
    correct = sum(
        actual == guess for actual, guess in zip(expected, predicted)
    )
    print(dataset, f"{correct}/{len(rows)}", metrics["accuracy"], macro_f1)
PY
```

Expected output:

```text
data/golden_set.csv 16/30 0.5333333333333333 0.5330952380952382
data/dev_set.csv 5/10 0.5 0.44761904761904764
```

## Run a sentiment comparison

```bash
python -m headlineguard.evaluation sentiment data/golden_set.csv --live --output results/golden_sentiment.json
```

Configure the OpenRouter key and three voter models first. This command
classifies every headline and summary, including rows the full decision
pipeline would hold before voting. A missing majority or provider failure
counts as a prediction error. A majority of unclear votes counts as unclear.

## Evaluate entity resolution

```bash
python -m headlineguard.evaluation entities data/dev_set.csv
python -m headlineguard.evaluation entities data/golden_set.csv --live --output results/golden_entities.json
```

The offline baseline searches the headline and summary for whole company
names (with corporate suffixes removed) or ticker symbols from the listing
CSV. It assigns a ticker when exactly one symbol matches. On the supplied
golden set it assigns 16 tickers across 30 rows, including two incorrect
assignments. On the development set it assigns three across ten rows, all correct.

Live mode also runs the full pipeline with a fresh SQLite memory per row.
It records proposed tickers, verdict outcomes, final decisions and reason
codes. Both predictors report how many tickers they assigned, how often
they abstained, incorrect assignments, and listed tickers missed by
abstaining. A held decision can still identify a ticker. Use the reason codes
to distinguish operational failures from deliberate holds. Pipeline errors
count in the held total and earn no credit for a matching status. Each live run
uses your configured model provider and investigation tools.

## Reporting checklist

For each published run, record the dataset path and revision, date, example
count, sentiment target, predictor/model version, aggregate metrics, per-label
metrics and support, and prediction-error count. Keep raw reports under
`results/`. Explain limitations and unexpected errors. Never imply that
sentiment accuracy proves entity verification or trading performance; the
application only produces simulated academic outputs and does not place trades.
