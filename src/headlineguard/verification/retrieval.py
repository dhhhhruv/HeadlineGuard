"""Local vector retrieval and reranking for candidate evidence.

Retrieved passages are investigation candidates only. Their similarity or
reranker score does not verify a company identity, listing, or news claim.
"""

from collections.abc import Mapping, Sequence
from hashlib import sha256
from math import isfinite
from pathlib import Path
from typing import Any, Protocol
from urllib.parse import urlparse

from headlineguard.models import ArticleResult, EntityFact


class Embedder(Protocol):
    """Interface for converting text batches to numeric vectors."""

    def encode(self, texts: Sequence[str]) -> Sequence[Sequence[float]]:
        """Return one vector for each input text."""


class Reranker(Protocol):
    """Interface for assigning relevance scores to query/document pairs."""

    def score(self, query: str, documents: Sequence[str]) -> Sequence[float]:
        """Return one relevance score for each document, in input order."""


class EvidenceRetriever:
    """Index source-linked evidence in Chroma and rerank semantic candidates.

    ``collection``, ``embedder``, and ``reranker`` are injectable so tests can
    run without Chroma, model downloads, credentials, or network access. Use
    :meth:`from_local_models` for the optional local-model implementation.
    """

    def __init__(
        self,
        collection: Any,
        embedder: Embedder,
        reranker: Reranker,
        *,
        client: Any | None = None,
    ) -> None:
        self.collection = collection
        self.embedder = embedder
        self.reranker = reranker
        self._client = client

    @classmethod
    def from_local_models(
        cls,
        *,
        persist_directory: str | Path,
        embedding_model_path: str | Path,
        reranker_model_path: str | Path,
        collection_name: str = "headlineguard_evidence",
    ) -> "EvidenceRetriever":
        """Create a persistent Chroma index using already-downloaded local models.

        Model loading is local-only: missing model files cause an error instead
        of an implicit network download. Install ``requirements-retrieval.txt``
        and download model files separately before using this factory.
        """

        if not collection_name or len(collection_name) < 3:
            raise ValueError("collection_name must contain at least 3 characters")

        try:
            import chromadb
            from sentence_transformers import CrossEncoder, SentenceTransformer
        except ImportError as error:
            raise RuntimeError(
                "Local retrieval dependencies are missing; install "
                "requirements-retrieval.txt"
            ) from error

        client = chromadb.PersistentClient(path=str(persist_directory))
        collection = client.get_or_create_collection(
            name=collection_name,
            metadata={"hnsw:space": "cosine"},
        )

        embedding_model = SentenceTransformer(
            str(embedding_model_path),
            local_files_only=True,
        )
        reranker_model = CrossEncoder(
            str(reranker_model_path),
            local_files_only=True,
        )

        class _LocalEmbedder:
            def encode(self, texts: Sequence[str]) -> Sequence[Sequence[float]]:
                vectors = embedding_model.encode(
                    list(texts),
                    convert_to_numpy=True,
                    normalize_embeddings=True,
                    show_progress_bar=False,
                )
                return vectors.tolist()

        class _LocalReranker:
            def score(
                self, query: str, documents: Sequence[str]
            ) -> Sequence[float]:
                pairs = [(query, document) for document in documents]
                scores = reranker_model.predict(
                    pairs,
                    convert_to_numpy=True,
                    show_progress_bar=False,
                )
                return scores.tolist()

        return cls(
            collection,
            _LocalEmbedder(),
            _LocalReranker(),
            client=client,
        )

    def index_documents(
        self,
        documents: Sequence[Mapping[str, Any]],
    ) -> int:
        """Upsert source-linked text chunks and return the number indexed.

        Each input mapping must contain a unique nonblank ``id``, nonblank
        ``text``, and scalar ``metadata`` with ``source_url`` and
        ``source_type``. Additional metadata, such as company, ticker,
        published date, and verification status, is retained for auditing and
        optional filtering; it is not treated as proof by this component.
        """

        if not documents:
            return 0

        ids: list[str] = []
        texts: list[str] = []
        metadatas: list[dict[str, str | int | float | bool]] = []
        seen_ids: set[str] = set()

        for position, document in enumerate(documents):
            if not isinstance(document, Mapping):
                raise ValueError(f"document {position} must be a mapping")
            doc_id = document.get("id")
            text = document.get("text")
            metadata = document.get("metadata")

            if not isinstance(doc_id, str) or not doc_id.strip():
                raise ValueError(f"document {position} has a blank or invalid id")
            if doc_id in seen_ids:
                raise ValueError(f"duplicate document id: {doc_id}")
            if not isinstance(text, str) or not text.strip():
                raise ValueError(f"document {doc_id!r} has blank or invalid text")
            clean_metadata = _validate_metadata(doc_id, metadata)

            ids.append(doc_id)
            texts.append(text.strip())
            metadatas.append(clean_metadata)
            seen_ids.add(doc_id)

        vectors = _validate_vectors(self.embedder.encode(texts), len(texts))
        self.collection.upsert(
            ids=ids,
            documents=texts,
            metadatas=metadatas,
            embeddings=vectors,
        )
        return len(ids)

    def index_company_facts(self, facts: Sequence[EntityFact]) -> int:
        """Index source-backed verified company facts as historical candidates.

        Facts without evidence URLs are skipped. Their ``verified_at`` value
        is retained so callers can apply the project's freshness rules; a
        retrieved historical fact does not replace current verification.
        """

        documents: list[dict[str, Any]] = []
        for fact in facts:
            source_urls = [url.strip() for url in fact.evidence_urls if url.strip()]
            if not source_urls:
                continue

            identity = "|".join(
                (
                    fact.company_name.casefold(),
                    fact.ticker or "",
                    fact.verified_at.isoformat(),
                )
            )
            text = (
                f"Company: {fact.company_name}. "
                f"Listed: {fact.listed}. "
                f"Ticker: {fact.ticker or 'unknown'}. "
                f"Exchange: {fact.exchange or 'unknown'}. "
                f"Business summary: {fact.business_summary}"
            )
            documents.append(
                {
                    "id": f"company-fact:{sha256(identity.encode('utf-8')).hexdigest()}",
                    "text": text,
                    "metadata": {
                        "source_url": source_urls[0],
                        "source_type": "verified_company_profile",
                        "company_name": fact.company_name,
                        "listed": fact.listed,
                        "ticker": fact.ticker or "",
                        "exchange": fact.exchange or "",
                        "verified_at": fact.verified_at.isoformat(),
                        "evidence_urls": " ".join(source_urls),
                    },
                }
            )
        return self.index_documents(documents)

    def index_articles(self, articles: Sequence[ArticleResult]) -> int:
        """Index successfully extracted article text as unverified evidence.

        Failed article fetches and blank extracted content are skipped. Article
        text is evidence to investigate, not an assertion that its claims are
        true; this is recorded in metadata and left for the verifier to judge.
        """

        documents: list[dict[str, Any]] = []
        for article in articles:
            if not article.ok or not article.text.strip():
                continue

            article_identity = article.url.strip()
            documents.append(
                {
                    "id": f"news-article:{sha256(article_identity.encode('utf-8')).hexdigest()}",
                    "text": " ".join(
                        part for part in (article.title.strip(), article.text.strip()) if part
                    ),
                    "metadata": {
                        "source_url": article_identity,
                        "source_type": "financial_news_article",
                        "title": article.title.strip(),
                        "verification_status": "unverified_news_claims",
                    },
                }
            )
        return self.index_documents(documents)

    def search(
        self,
        query: str,
        *,
        top_k: int = 5,
        retrieve_k: int = 20,
        where: Mapping[str, Any] | None = None,
    ) -> list[dict[str, Any]]:
        """Retrieve a wider vector candidate set, rerank it, and return top K.

        Results retain their source metadata and both vector distance and
        reranker score. Neither score represents verification confidence.
        ``where`` is an optional Chroma metadata filter.
        """

        if not isinstance(query, str) or not query.strip():
            raise ValueError("query must be a nonblank string")
        if isinstance(top_k, bool) or not isinstance(top_k, int) or top_k < 1:
            raise ValueError("top_k must be a positive integer")
        if (
            isinstance(retrieve_k, bool)
            or not isinstance(retrieve_k, int)
            or retrieve_k < top_k
        ):
            raise ValueError("retrieve_k must be an integer greater than or equal to top_k")
        if where is not None and not isinstance(where, Mapping):
            raise ValueError("where must be a metadata filter mapping")

        query_vectors = _validate_vectors(self.embedder.encode([query.strip()]), 1)
        query_args: dict[str, Any] = {
            "query_embeddings": [query_vectors[0]],
            "n_results": retrieve_k,
            "include": ["documents", "metadatas", "distances"],
        }
        if where:
            query_args["where"] = dict(where)

        response = self.collection.query(**query_args)
        candidates = _unpack_candidates(response)
        if not candidates:
            return []

        scores = self.reranker.score(
            query.strip(), [candidate["text"] for candidate in candidates]
        )
        numeric_scores = _validate_scores(scores, len(candidates))
        ranked = sorted(
            zip(candidates, numeric_scores),
            key=lambda item: item[1],
            reverse=True,
        )

        results: list[dict[str, Any]] = []
        for rank, (candidate, score) in enumerate(ranked[:top_k], start=1):
            results.append(
                {
                    **candidate,
                    "rerank_score": score,
                    "rank": rank,
                }
            )
        return results


def _validate_metadata(
    doc_id: str,
    metadata: Any,
) -> dict[str, str | int | float | bool]:
    if not isinstance(metadata, Mapping):
        raise ValueError(f"document {doc_id!r} metadata must be a mapping")

    source_url = metadata.get("source_url")
    parsed_url = urlparse(source_url) if isinstance(source_url, str) else None
    if (
        parsed_url is None
        or parsed_url.scheme not in {"http", "https"}
        or not parsed_url.netloc
    ):
        raise ValueError(f"document {doc_id!r} needs a valid source_url")

    source_type = metadata.get("source_type")
    if not isinstance(source_type, str) or not source_type.strip():
        raise ValueError(f"document {doc_id!r} needs a nonblank source_type")

    clean: dict[str, str | int | float | bool] = {}
    for key, value in metadata.items():
        if not isinstance(key, str) or not key.strip():
            raise ValueError(f"document {doc_id!r} metadata keys must be nonblank strings")
        if isinstance(value, bool):
            clean[key] = value
        elif isinstance(value, (str, int, float)) and (
            not isinstance(value, float) or isfinite(value)
        ):
            clean[key] = value
        else:
            raise ValueError(
                f"document {doc_id!r} metadata values must be finite scalar values"
            )
    return clean


def _validate_vectors(vectors: Any, expected_count: int) -> list[list[float]]:
    if not isinstance(vectors, Sequence) or len(vectors) != expected_count:
        raise ValueError("embedder must return one vector per input text")

    clean: list[list[float]] = []
    dimension: int | None = None
    for vector in vectors:
        if isinstance(vector, (str, bytes)) or not isinstance(vector, Sequence):
            raise ValueError("embedding vectors must be numeric sequences")
        if not vector:
            raise ValueError("embedding vectors must not be empty")
        values = [float(value) for value in vector]
        if not all(isfinite(value) for value in values):
            raise ValueError("embedding vectors must contain finite values")
        if dimension is None:
            dimension = len(values)
        elif len(values) != dimension:
            raise ValueError("embedding vectors must have a consistent dimension")
        clean.append(values)
    return clean


def _validate_scores(scores: Any, expected_count: int) -> list[float]:
    if not isinstance(scores, Sequence) or len(scores) != expected_count:
        raise ValueError("reranker must return one score per candidate")
    clean = [float(score) for score in scores]
    if not all(isfinite(score) for score in clean):
        raise ValueError("reranker scores must be finite numbers")
    return clean


def _unpack_candidates(response: Mapping[str, Any]) -> list[dict[str, Any]]:
    if not isinstance(response, Mapping):
        raise ValueError("vector store returned an invalid response")

    ids = _first_result_list(response, "ids")
    texts = _first_result_list(response, "documents")
    metadatas = _first_result_list(response, "metadatas")
    distances = _first_result_list(response, "distances")

    if not ids:
        return []
    if not (len(ids) == len(texts) == len(metadatas) == len(distances)):
        raise ValueError("vector store returned mismatched candidate fields")

    candidates = []
    for doc_id, text, metadata, distance in zip(ids, texts, metadatas, distances):
        if not isinstance(doc_id, str) or not isinstance(text, str):
            raise ValueError("vector store returned an invalid document")
        if not isinstance(metadata, Mapping):
            raise ValueError("vector store returned invalid source metadata")
        if not isinstance(metadata.get("source_url"), str) or not isinstance(
            metadata.get("source_type"), str
        ):
            raise ValueError("retrieved evidence is missing source provenance")
        numeric_distance = float(distance)
        if not isfinite(numeric_distance):
            raise ValueError("vector store returned a non-finite distance")
        candidates.append(
            {
                "id": doc_id,
                "text": text,
                "metadata": dict(metadata),
                "vector_distance": numeric_distance,
            }
        )
    return candidates


def _first_result_list(response: Mapping[str, Any], field: str) -> list[Any]:
    value = response.get(field)
    if value is None:
        return []
    if not isinstance(value, Sequence) or isinstance(value, (str, bytes)):
        raise ValueError(f"vector store returned invalid {field}")
    if not value:
        return []
    first = value[0]
    if not isinstance(first, Sequence) or isinstance(first, (str, bytes)):
        raise ValueError(f"vector store returned invalid {field}")
    return list(first)
