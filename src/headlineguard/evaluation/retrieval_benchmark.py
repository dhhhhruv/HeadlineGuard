"""Offline evaluation of first-pass and reranked evidence retrieval."""

from __future__ import annotations

import argparse
import csv
import json
from collections.abc import Mapping, Sequence
from pathlib import Path
from urllib.parse import urlparse

from headlineguard.evaluation.retrieval_metrics import retrieval_metrics

_JUDGMENT_COLUMNS = {
    "query_id",
    "query",
    "relevant_doc_id",
    "source_url",
    "rationale",
}
_RANKING_STAGES = ("vector", "reranked")


def load_retrieval_judgments(path: str | Path) -> tuple[dict[str, str], dict[str, set[str]]]:
    """Load human relevance labels with traceable source URLs and rationale.

    Each CSV row marks one document relevant to one query. Include every
    relevant document in the fixed benchmark corpus for each query; otherwise
    recall and precision may be misleading. These labels must be prepared
    independently of the retrieval results being measured.
    """

    dataset_path = Path(path)
    try:
        with dataset_path.open("r", newline="", encoding="utf-8-sig") as stream:
            reader = csv.DictReader(stream)
            if reader.fieldnames is None:
                raise ValueError("judgments CSV is missing a header")
            missing = _JUDGMENT_COLUMNS - set(reader.fieldnames)
            if missing:
                raise ValueError(
                    "judgments CSV is missing required columns: "
                    + ", ".join(sorted(missing))
                )
            rows = list(reader)
    except OSError as error:
        raise ValueError(f"could not read retrieval judgments: {dataset_path}") from error

    if not rows:
        raise ValueError("judgments CSV contains no relevance labels")

    queries: dict[str, str] = {}
    relevant: dict[str, set[str]] = {}
    seen_pairs: set[tuple[str, str]] = set()
    for row_number, row in enumerate(rows, start=2):
        query_id = (row.get("query_id") or "").strip()
        query = (row.get("query") or "").strip()
        doc_id = (row.get("relevant_doc_id") or "").strip()
        source_url = (row.get("source_url") or "").strip()
        rationale = (row.get("rationale") or "").strip()

        if not query_id or not query or not doc_id:
            raise ValueError(f"row {row_number} needs query_id, query, and relevant_doc_id")
        parsed_url = urlparse(source_url)
        if parsed_url.scheme not in {"http", "https"} or not parsed_url.netloc:
            raise ValueError(f"row {row_number} needs a valid http(s) source_url")
        if not rationale:
            raise ValueError(f"row {row_number} needs a relevance rationale")

        previous_query = queries.setdefault(query_id, query)
        if previous_query != query:
            raise ValueError(f"query text is inconsistent for {query_id!r}")
        pair = (query_id, doc_id)
        if pair in seen_pairs:
            raise ValueError(f"duplicate relevance label for {query_id!r}/{doc_id!r}")
        seen_pairs.add(pair)
        relevant.setdefault(query_id, set()).add(doc_id)

    return queries, relevant


def run_retrieval_benchmark(
    judgments_path: str | Path,
    rankings_path: str | Path,
    *,
    k: int = 5,
    output_path: str | Path | None = None,
) -> dict:
    """Score vector and reranked document-ID rankings against human labels.

    Rankings JSON must map every query ID to exactly two arrays: ``vector``
    and ``reranked``. This runner scores supplied outputs; it does not invoke
    embeddings, Chroma, a reranker, network services, or LLM providers.
    """

    queries, relevant = load_retrieval_judgments(judgments_path)
    rankings = _load_rankings(rankings_path)
    if set(rankings) != set(queries):
        raise ValueError("ranking and judgment query IDs must match exactly")

    stage_metrics = {
        stage: retrieval_metrics(
            {query_id: rankings[query_id][stage] for query_id in queries},
            relevant,
            k=k,
        )
        for stage in _RANKING_STAGES
    }
    result = {
        "schema_version": 1,
        "judgments_dataset": str(judgments_path),
        "rankings_file": str(rankings_path),
        "query_count": len(queries),
        "k": k,
        "metrics": stage_metrics,
        "reranked_minus_vector": {
            metric: stage_metrics["reranked"][metric]
            - stage_metrics["vector"][metric]
            for metric in ("precision_at_k", "recall_at_k")
        },
        "queries": queries,
    }
    if output_path is not None:
        destination = Path(output_path)
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_text(
            json.dumps(result, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
    return result


def _load_rankings(path: str | Path) -> dict[str, dict[str, list[str]]]:
    rankings_path = Path(path)
    try:
        raw = json.loads(rankings_path.read_text(encoding="utf-8"))
    except OSError as error:
        raise ValueError(f"could not read rankings file: {rankings_path}") from error
    except json.JSONDecodeError as error:
        raise ValueError(f"rankings file is not valid JSON: {rankings_path}") from error

    if not isinstance(raw, Mapping) or not raw:
        raise ValueError("rankings JSON must be a nonempty object")

    cleaned: dict[str, dict[str, list[str]]] = {}
    for query_id, stages in raw.items():
        if not isinstance(query_id, str) or not query_id.strip():
            raise ValueError("ranking query IDs must be nonblank strings")
        if not isinstance(stages, Mapping) or set(stages) != set(_RANKING_STAGES):
            raise ValueError(
                f"rankings for {query_id!r} must contain exactly vector and reranked"
            )
        cleaned[query_id] = {
            stage: _validate_ranked_ids(stages[stage], query_id, stage)
            for stage in _RANKING_STAGES
        }
    return cleaned


def _validate_ranked_ids(value: object, query_id: str, stage: str) -> list[str]:
    if not isinstance(value, Sequence) or isinstance(value, (str, bytes)):
        raise ValueError(f"{stage} ranking for {query_id!r} must be an array of IDs")
    ids = list(value)
    if any(not isinstance(item, str) or not item.strip() for item in ids):
        raise ValueError(f"{stage} ranking for {query_id!r} has a blank or invalid ID")
    if len(ids) != len(set(ids)):
        raise ValueError(f"{stage} ranking for {query_id!r} has duplicate IDs")
    return ids


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("judgments", type=Path, help="CSV with independent relevance labels")
    parser.add_argument("rankings", type=Path, help="JSON with vector and reranked IDs")
    parser.add_argument("--k", type=int, default=5, help="cutoff rank (default: 5)")
    parser.add_argument("--output", type=Path, help="optional JSON report path")
    args = parser.parse_args()

    try:
        report = run_retrieval_benchmark(
            args.judgments,
            args.rankings,
            k=args.k,
            output_path=args.output,
        )
    except ValueError as error:
        parser.error(str(error))
    if args.output is None:
        print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
