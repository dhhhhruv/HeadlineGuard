"""Offline tests for the evidence retrieval and reranking component."""

from datetime import datetime, timezone

import pytest

from headlineguard.models import ArticleResult, EntityFact
from headlineguard.verification.retrieval import EvidenceRetriever


SOURCE = {
    "source_url": "https://example.com/evidence",
    "source_type": "article",
    "published_at": "2026-12-01",
}


class _FakeEmbedder:
    def __init__(self):
        self.calls = []

    def encode(self, texts):
        self.calls.append(list(texts))
        return [[float(index + 1), 0.0] for index, _ in enumerate(texts)]


class _FakeReranker:
    def __init__(self, scores):
        self.scores = scores
        self.calls = []

    def score(self, query, documents):
        self.calls.append((query, list(documents)))
        return self.scores[: len(documents)]


class _FakeCollection:
    def __init__(self, response=None):
        self.upsert_args = None
        self.query_args = None
        self.response = response or {
            "ids": [["doc-a", "doc-b"]],
            "documents": [["Company profile text", "News article text"]],
            "metadatas": [[
                {**SOURCE, "company": "Example Industries"},
                {**SOURCE, "company": "Example Industrial"},
            ]],
            "distances": [[0.1, 0.2]],
        }

    def upsert(self, **kwargs):
        self.upsert_args = kwargs

    def query(self, **kwargs):
        self.query_args = kwargs
        return self.response


def _retriever(*, response=None, scores=None):
    collection = _FakeCollection(response)
    embedder = _FakeEmbedder()
    reranker = _FakeReranker(scores or [0.2, 0.9])
    return EvidenceRetriever(collection, embedder, reranker), collection, embedder, reranker


def test_index_documents_embeds_and_persists_provenance():
    retriever, collection, embedder, _ = _retriever()

    count = retriever.index_documents([
        {"id": "doc-a", "text": " Company profile ", "metadata": SOURCE},
        {"id": "doc-b", "text": "News article", "metadata": SOURCE},
    ])

    assert count == 2
    assert embedder.calls == [["Company profile", "News article"]]
    assert collection.upsert_args["ids"] == ["doc-a", "doc-b"]
    assert collection.upsert_args["documents"] == ["Company profile", "News article"]
    assert collection.upsert_args["metadatas"] == [SOURCE, SOURCE]
    assert collection.upsert_args["embeddings"] == [[1.0, 0.0], [2.0, 0.0]]


def test_index_company_facts_keeps_provenance_and_verification_time():
    retriever, collection, _, _ = _retriever()
    fact = EntityFact(
        company_name="Example Industries Limited",
        listed=True,
        ticker="EXAMPLE",
        exchange="NSE",
        business_summary="Makes industrial products.",
        evidence_urls=["https://example.com/profile", "https://nse.example.com/EXAMPLE"],
        verified_at=datetime(2026, 12, 1, tzinfo=timezone.utc),
    )

    assert retriever.index_company_facts([fact]) == 1
    indexed = collection.upsert_args["metadatas"][0]
    assert indexed["source_url"] == "https://example.com/profile"
    assert indexed["source_type"] == "verified_company_profile"
    assert indexed["ticker"] == "EXAMPLE"
    assert indexed["verified_at"] == "2026-12-01T00:00:00+00:00"
    assert "https://nse.example.com/EXAMPLE" in indexed["evidence_urls"]


def test_index_company_facts_skips_records_without_evidence_urls():
    retriever, collection, _, _ = _retriever()
    fact = EntityFact(
        company_name="Example Industries Limited",
        listed=False,
        business_summary="Makes industrial products.",
        evidence_urls=[],
        verified_at=datetime(2026, 12, 1, tzinfo=timezone.utc),
    )

    assert retriever.index_company_facts([fact]) == 0
    assert collection.upsert_args is None


def test_index_articles_skips_failed_fetches_and_marks_news_unverified():
    retriever, collection, _, _ = _retriever()
    articles = [
        ArticleResult(
            url="https://example.com/good",
            ok=True,
            title="Example expands operations",
            text="The company announced an expansion.",
        ),
        ArticleResult(
            url="https://example.com/failed",
            ok=False,
            error="fetch failed",
        ),
    ]

    assert retriever.index_articles(articles) == 1
    assert collection.upsert_args["ids"][0].startswith("news-article:")
    assert collection.upsert_args["metadatas"][0]["source_type"] == "financial_news_article"
    assert (
        collection.upsert_args["metadatas"][0]["verification_status"]
        == "unverified_news_claims"
    )
    assert "Example expands operations" in collection.upsert_args["documents"][0]


def test_search_uses_vector_candidates_then_reranks_and_keeps_sources():
    retriever, collection, embedder, reranker = _retriever(scores=[0.1, 0.9])

    results = retriever.search(
        "news about Example",
        top_k=1,
        retrieve_k=2,
        where={"source_type": "article"},
    )

    assert embedder.calls == [["news about Example"]]
    assert collection.query_args["n_results"] == 2
    assert collection.query_args["where"] == {"source_type": "article"}
    assert reranker.calls == [
        ("news about Example", ["Company profile text", "News article text"])
    ]
    assert results == [{
        "id": "doc-b",
        "text": "News article text",
        "metadata": {**SOURCE, "company": "Example Industrial"},
        "vector_distance": 0.2,
        "rerank_score": 0.9,
        "rank": 1,
    }]


def test_empty_candidate_set_returns_empty_results_without_reranking():
    response = {"ids": [[]], "documents": [[]], "metadatas": [[]], "distances": [[]]}
    retriever, _, _, reranker = _retriever(response=response)

    assert retriever.search("Example", top_k=2, retrieve_k=3) == []
    assert reranker.calls == []


@pytest.mark.parametrize(
    "document, message",
    [
        ({"id": "", "text": "text", "metadata": SOURCE}, "invalid id"),
        ({"id": "doc", "text": "  ", "metadata": SOURCE}, "invalid text"),
        ({"id": "doc", "text": "text", "metadata": {}}, "source_url"),
        (
            {"id": "doc", "text": "text", "metadata": {"source_url": SOURCE["source_url"]}},
            "source_type",
        ),
    ],
)
def test_index_rejects_incomplete_or_ambiguous_source_records(document, message):
    retriever, collection, _, _ = _retriever()

    with pytest.raises(ValueError, match=message):
        retriever.index_documents([document])

    assert collection.upsert_args is None


def test_index_rejects_duplicate_ids_before_writing():
    retriever, collection, _, _ = _retriever()
    duplicate = {"id": "doc", "text": "text", "metadata": SOURCE}

    with pytest.raises(ValueError, match="duplicate document id"):
        retriever.index_documents([duplicate, duplicate])

    assert collection.upsert_args is None


@pytest.mark.parametrize(
    "kwargs, message",
    [
        ({"top_k": 0, "retrieve_k": 2}, "top_k must be a positive integer"),
        ({"top_k": 3, "retrieve_k": 2}, "retrieve_k must be an integer"),
    ],
)
def test_search_validates_candidate_counts(kwargs, message):
    retriever, collection, _, _ = _retriever()

    with pytest.raises(ValueError, match=message):
        retriever.search("Example", **kwargs)

    assert collection.query_args is None


def test_search_returns_empty_if_store_has_no_ids():
    response = {"ids": [[]]}
    retriever, _, _, reranker = _retriever(response=response)

    assert retriever.search("Example") == []
    assert reranker.calls == []


def test_rejects_reranker_score_count_mismatch():
    retriever, _, _, _ = _retriever(scores=[0.5])

    with pytest.raises(ValueError, match="one score per candidate"):
        retriever.search("Example", top_k=2, retrieve_k=2)
