"""Tests for offline evidence-retrieval metrics."""

import pytest

from headlineguard.evaluation.retrieval_metrics import retrieval_metrics


def test_calculates_per_query_and_macro_precision_recall_at_k():
    result = retrieval_metrics(
        {
            "headline-1": ["doc-a", "doc-x", "doc-b"],
            "headline-2": ["doc-y"],
        },
        {
            "headline-1": {"doc-a", "doc-b"},
            "headline-2": {"doc-z"},
        },
        k=2,
    )

    assert result["k"] == 2
    assert result["query_count"] == 2
    assert result["precision_at_k"] == pytest.approx(0.25)
    assert result["recall_at_k"] == pytest.approx(0.25)
    assert result["per_query"]["headline-1"] == {
        "precision_at_k": 0.5,
        "recall_at_k": 0.5,
        "relevant_retrieved": 1,
        "retrieved_count": 2,
        "relevant_count": 2,
    }


def test_missing_rank_positions_count_as_precision_misses():
    result = retrieval_metrics(
        {"headline-1": ["doc-a"]},
        {"headline-1": {"doc-a", "doc-b"}},
        k=3,
    )

    assert result["precision_at_k"] == pytest.approx(1 / 3)
    assert result["recall_at_k"] == pytest.approx(1 / 2)
    assert result["per_query"]["headline-1"]["retrieved_count"] == 1


@pytest.mark.parametrize("k", [0, -1, 1.5, True])
def test_k_must_be_a_positive_integer(k):
    with pytest.raises(ValueError, match="positive integer"):
        retrieval_metrics({"q": ["d1"]}, {"q": {"d1"}}, k=k)


def test_query_ids_must_match():
    with pytest.raises(ValueError, match="query IDs must match"):
        retrieval_metrics({"q1": ["d1"]}, {"q2": {"d1"}}, k=1)


def test_requires_relevant_documents_for_each_query():
    with pytest.raises(ValueError, match="must have relevant documents"):
        retrieval_metrics({"q": ["d1"]}, {"q": set()}, k=1)


def test_rejects_duplicate_retrieved_document_ids():
    with pytest.raises(ValueError, match="duplicate IDs"):
        retrieval_metrics(
            {"q": ["d1", "d1"]}, {"q": {"d1"}}, k=2
        )


def test_rejects_blank_document_ids():
    with pytest.raises(ValueError, match="nonblank string IDs"):
        retrieval_metrics({"q": [" "]}, {"q": {"d1"}}, k=1)
