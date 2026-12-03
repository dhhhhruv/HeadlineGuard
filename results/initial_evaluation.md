# Initial evaluation: keyword baseline

## Scope

This is an initial measurement of the deterministic keyword baseline on the
current sentiment datasets. It does not measure the full HeadlineGuard agent.
The offline evaluation runner accepts an injected agent predictor, but the
integrated agent is not yet available here as a stable, network-free predictor.
No agent result is inferred from or substituted with the keyword baseline.

The measured target is `headline_tone`, using each row's headline and summary.
The golden set has 30 examples and the development set has 10. The development
set should be treated as a small diagnostic set, not as strong evidence of
general performance.

## Results

| Dataset | Correct | Accuracy | Macro F1 |
| --- | ---: | ---: | ---: |
| `data/golden_set.csv` | 16 / 30 | 53.3% | 53.3% |
| `data/dev_set.csv` | 5 / 10 | 50.0% | 44.8% |

Per-label results (precision / recall / F1; support is the number of reference
examples):

| Label | Golden set | Development set |
| --- | --- | --- |
| Positive | 33.3% / 33.3% / 33.3%; n=6 | 0.0% / 0.0% / 0.0%; n=2 |
| Negative | 100.0% / 75.0% / 85.7%; n=4 | 100.0% / 100.0% / 100.0%; n=1 |
| Neutral | 100.0% / 25.0% / 40.0%; n=4 | 0.0% / 0.0% / 0.0%; n=1 |
| Mixed | 87.5% / 58.3% / 70.0%; n=12 | 100.0% / 50.0% / 66.7%; n=4 |
| Unclear | 25.0% / 75.0% / 37.5%; n=4 | 40.0% / 100.0% / 57.1%; n=2 |

## Initial interpretation

- The baseline is a useful comparison point, but its accuracy is only 53.3% on
  the golden set and 50.0% on the development set.
- It detects some direct negative language well in these examples, but this
  should not be generalized from just four golden-set and one development-set
  negative examples.
- It struggles with meaning that depends on combining favorable and unfavorable
  facts. On the golden set it predicted positive for three mixed examples and
  unclear for two; on the development set it predicted positive for two of the
  four mixed examples.
- It also misses neutral language when the wording does not use one of its
  small set of neutral keywords. The one neutral development example was
  classified as unclear.
- These results describe sentiment classification only. They do not measure
  company identification, relationship verification, listing checks, reviewer
  quality, or simulated signal safety.

## Reproduction

Run from the repository root with Python 3.11+ and the project environment:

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
        score["f1"] for score in metrics["per_label"].values()
    ) / len(SENTIMENT_LABELS)
    correct = sum(
        actual == guess for actual, guess in zip(expected, predicted)
    )
    print(dataset, f"{correct}/{len(rows)}", metrics["accuracy"], macro_f1)
PY
```

The results are deterministic: the baseline uses fixed word lists and makes no
network or API calls. The evaluation guide describes how to run a separate live comparison.
