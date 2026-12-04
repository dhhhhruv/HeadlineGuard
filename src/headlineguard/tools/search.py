"""Web search tool backed by DuckDuckGo (ddgs)."""

from __future__ import annotations

from typing import Any

from ddgs import DDGS

from headlineguard.models import SearchResult


def search_web(
    query: str,
    *,
    region: str = "in-en",
    max_results: int = 5,
    client: Any | None = None,
) -> list[SearchResult]:
    """Search the web for ``query`` and return normalized ``SearchResult`` items."""
    cleaned = query.strip()
    if not cleaned or max_results <= 0:
        return []

    search_client = client if client is not None else DDGS()
    raw_results = search_client.text(
        cleaned,
        region=region,
        max_results=max_results,
        backend="auto",
    )

    results: list[SearchResult] = []
    seen_urls: set[str] = set()
    for item in raw_results or []:
        if not isinstance(item, dict):
            continue
        url = str(item.get("href") or item.get("url") or "").strip()
        if not url or url in seen_urls:
            continue
        seen_urls.add(url)
        title = str(item.get("title") or "").strip()
        snippet = str(item.get("body") or item.get("snippet") or "").strip()
        results.append(SearchResult(title=title, url=url, snippet=snippet))
        if len(results) >= max_results:
            break

    return results
