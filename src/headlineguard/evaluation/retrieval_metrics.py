"""Offline metrics for ranked evidence retrieval."""

from collections.abc import Collection, Mapping, Sequence


def retrieval_metrics(
    retrieved_by_query: Mapping[str, Sequence[str]],
    relevant_by_query: Mapping[str, Collection[str]],
    *,
    k: int,
) -> dict:
    """Calculate macro Precision@K and Recall@K for ranked document IDs.

    ``retrieved_by_query`` maps each query ID to document IDs in rank order.
    ``relevant_by_query`` maps the same query IDs to the independently labeled
    set of all relevant document IDs. Precision divides by ``k`` even when
    fewer than ``k`` documents are returned; unfilled ranks count as misses.

    The function is deterministic and does not access a database, model, or
    network. It is intended to score retrieval results against human-labeled
    relevance judgments, not to create those judgments.
    """

    if isinstance(k, bool) or not isinstance(k, int) or k < 1:
        raise ValueError("k must be a positive integer")

    if not retrieved_by_query:
        raise ValueError("at least one query is required")

    retrieved_queries = set(retrieved_by_query)
    relevant_queries = set(relevant_by_query)
    if retrieved_queries != relevant_queries:
        raise ValueError("retrieved and relevant query IDs must match")

    per_query: dict[str, dict[str, int | float]] = {}
    precision_total = 0.0
    recall_total = 0.0

    for query_id, ranked_ids in retrieved_by_query.items():
        if not isinstance(query_id, str) or not query_id.strip():
            raise ValueError("query IDs must be nonblank strings")
        if isinstance(ranked_ids, (str, bytes)) or not isinstance(
            ranked_ids, Sequence
        ):
            raise ValueError(f"retrieved IDs for {query_id!r} must be a sequence")

        relevant_ids = relevant_by_query[query_id]
        if isinstance(relevant_ids, (str, bytes)) or not isinstance(
            relevant_ids, Collection
        ):
            raise ValueError(f"relevant IDs for {query_id!r} must be a collection")

        _validate_document_ids(ranked_ids, f"retrieved IDs for {query_id!r}")
        _validate_document_ids(relevant_ids, f"relevant IDs for {query_id!r}")

        relevant_set = set(relevant_ids)
        if not relevant_set:
            raise ValueError(f"query {query_id!r} must have relevant documents")

        top_k = list(ranked_ids[:k])
        hits = sum(document_id in relevant_set for document_id in top_k)
        precision = hits / k
        recall = hits / len(relevant_set)

        per_query[query_id] = {
            "precision_at_k": precision,
            "recall_at_k": recall,
            "relevant_retrieved": hits,
            "retrieved_count": len(top_k),
            "relevant_count": len(relevant_set),
        }
        precision_total += precision
        recall_total += recall

    query_count = len(per_query)
    return {
        "k": k,
        "query_count": query_count,
        "precision_at_k": precision_total / query_count,
        "recall_at_k": recall_total / query_count,
        "per_query": per_query,
    }


def _validate_document_ids(document_ids: Collection[str], field: str) -> None:
    seen: set[str] = set()
    for document_id in document_ids:
        if not isinstance(document_id, str) or not document_id.strip():
            raise ValueError(f"{field} must contain nonblank string IDs")
        if document_id in seen:
            raise ValueError(f"{field} must not contain duplicate IDs")
        seen.add(document_id)
