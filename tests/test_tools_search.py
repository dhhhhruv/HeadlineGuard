"""Tests for headlineguard.tools.search."""

import pytest

from headlineguard.models import SearchResult
from headlineguard.tools.search import search_web


class _FakeDDGS:
    def __init__(self, responses=None, error=None):
        self.responses = responses or []
        self.error = error
        self.calls = []

    def text(self, query, *, region="in-en", max_results=5, backend=None):
        self.calls.append((query, region, max_results, backend))
        if self.error is not None:
            raise self.error
        return self.responses


def test_search_web_maps_deduplicates_and_respects_limit():
    client = _FakeDDGS(
        responses=[
            {
                "title": "  Parle Agro About  ",
                "href": "https://www.parleagro.com/about-us",
                "body": "  Beverage maker behind Frooti.  ",
            },
            {
                "title": "Duplicate URL",
                "href": "https://www.parleagro.com/about-us",
                "body": "Should be skipped.",
            },
            {
                "title": "Missing URL",
                "href": "",
                "body": "Should be skipped.",
            },
            {
                "title": "Parle Industries BSE",
                "url": "https://www.bseindia.com/parle",
                "snippet": "Listed company.",
            },
            {
                "title": "Extra result",
                "href": "https://example.com/3",
                "body": "Over max_results.",
            },
        ]
    )

    results = search_web("  Parle Agro  ", region="in-en", max_results=2, client=client)

    assert client.calls == [("Parle Agro", "in-en", 2, "auto")]
    assert results == [
        SearchResult(
            title="Parle Agro About",
            url="https://www.parleagro.com/about-us",
            snippet="Beverage maker behind Frooti.",
        ),
        SearchResult(
            title="Parle Industries BSE",
            url="https://www.bseindia.com/parle",
            snippet="Listed company.",
        ),
    ]


def test_search_web_skips_client_for_blank_query_or_non_positive_limit():
    client = _FakeDDGS(responses=[{"title": "A", "href": "https://a.test", "body": "B"}])
    assert search_web("   ", client=client) == []
    assert search_web("Infosys", max_results=0, client=client) == []
    assert client.calls == []


def test_search_web_propagates_client_errors():
    client = _FakeDDGS(error=RuntimeError("rate limited"))
    with pytest.raises(RuntimeError, match="rate limited"):
        search_web("Infosys", client=client)
