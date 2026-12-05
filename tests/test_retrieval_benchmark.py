"""Offline tests for the labeled retrieval benchmark runner."""

import csv
import json
from hashlib import sha256

import pytest

from headlineguard.evaluation.retrieval_benchmark import (
    load_retrieval_judgments,
    run_retrieval_benchmark,
)


def _write_inputs(tmp_path):
    judgments = tmp_path / "judgments.csv"
    judgments.write_text(
        "query_id,query,relevant_doc_id,source_url,rationale\n"
        "q1,Alpha expansion,doc-a,https://example.com/a,Confirms the named event\n"
        "q1,Alpha expansion,doc-b,https://example.com/b,Independent confirmation\n"
        "q2,Beta results,doc-c,https://example.com/c,Reports the results\n",
        encoding="utf-8",
    )
    rankings = tmp_path / "rankings.json"
    rankings.write_text(
        json.dumps(
            {
                "q1": {
                    "vector": ["doc-a", "noise", "doc-b"],
                    "reranked": ["doc-a", "doc-b", "noise"],
                },
                "q2": {
                    "vector": ["noise"],
                    "reranked": ["doc-c"],
                },
            }
        ),
        encoding="utf-8",
    )
    return judgments, rankings


def test_benchmark_compares_vector_and_reranked_metrics_and_writes_report(tmp_path):
    judgments, rankings = _write_inputs(tmp_path)
    output = tmp_path / "results" / "retrieval.json"

    result = run_retrieval_benchmark(judgments, rankings, k=2, output_path=output)

    assert result["query_count"] == 2
    assert result["metrics"]["vector"]["precision_at_k"] == pytest.approx(0.25)
    assert result["metrics"]["vector"]["recall_at_k"] == pytest.approx(0.25)
    assert result["metrics"]["reranked"]["precision_at_k"] == pytest.approx(0.75)
    assert result["metrics"]["reranked"]["recall_at_k"] == pytest.approx(1.0)
    assert result["reranked_minus_vector"] == {
        "precision_at_k": 0.5,
        "recall_at_k": 0.75,
    }
    assert json.loads(output.read_text(encoding="utf-8")) == result


@pytest.mark.parametrize(
    "csv_row, message",
    [
        (
            "q1,Alpha,doc-a,not-a-url,Valid rationale\n",
            r"valid http\(s\) source_url",
        ),
        (
            "q1,Alpha,doc-a,https://example.com/a,\n",
            "relevance rationale",
        ),
        (
            "q1,Alpha,doc-a,https://example.com/a,Valid\n"
            "q1,Alpha,doc-a,https://example.com/a,Duplicate\n",
            "duplicate relevance label",
        ),
        (
            "q1,Alpha,doc-a,https://example.com/a,Valid\n"
            "q1,Beta,doc-b,https://example.com/b,Valid\n",
            "query text is inconsistent",
        ),
    ],
)
def test_judgments_require_traceable_consistent_nonduplicate_labels(
    tmp_path, csv_row, message
):
    path = tmp_path / "judgments.csv"
    path.write_text(
        "query_id,query,relevant_doc_id,source_url,rationale\n" + csv_row,
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match=message):
        load_retrieval_judgments(path)


def test_benchmark_rejects_query_mismatch(tmp_path):
    judgments, rankings = _write_inputs(tmp_path)
    rankings.write_text('{"q1":{"vector":[],"reranked":[]}}', encoding="utf-8")

    with pytest.raises(ValueError, match="query IDs must match exactly"):
        run_retrieval_benchmark(judgments, rankings)


def test_benchmark_rejects_duplicate_ranked_ids(tmp_path):
    judgments, rankings = _write_inputs(tmp_path)
    rankings.write_text(
        json.dumps(
            {
                "q1": {"vector": ["doc-a", "doc-a"], "reranked": ["doc-a"]},
                "q2": {"vector": ["doc-c"], "reranked": ["doc-c"]},
            }
        ),
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="duplicate IDs"):
        run_retrieval_benchmark(judgments, rankings)


def test_project_pilot_judgments_are_valid_and_source_traceable():
    from pathlib import Path

    dataset = Path(__file__).parents[1] / "data" / "retrieval_relevance.csv"

    queries, relevant = load_retrieval_judgments(dataset)

    assert set(queries) == {"RQ001", "RQ002", "RQ003"}
    assert all(len(document_ids) == 1 for document_ids in relevant.values())
    with dataset.open(newline="", encoding="utf-8-sig") as stream:
        rows = list(csv.DictReader(stream))
    for row in rows:
        expected_id = "news-article:" + sha256(
            row["source_url"].encode("utf-8")
        ).hexdigest()
        assert row["relevant_doc_id"] == expected_id
