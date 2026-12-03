"""Testable helper functions backing the HeadlineGuard Streamlit app."""

from __future__ import annotations

import json
from collections import Counter
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any, Literal

from headlineguard.agent.pipeline import process_headline
from headlineguard.config import Settings, get_settings
from headlineguard.models import Decision, Event, Headline, Outcome
from headlineguard.storage.db import init_db
from headlineguard.storage.decisions import (
    StoredDecision,
    list_decisions,
    save_decision,
    update_human_review,
)
from headlineguard.tools.feeds import fetch_feeds


def load_samples(samples_path: str | Path = "data/samples.json") -> list[dict[str, str]]:
    """Load curated sample headlines from JSON."""
    path = Path(samples_path)
    if not path.is_file():
        raise FileNotFoundError(f"Samples file not found: {path}")

    raw = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(raw, list):
        raise ValueError(f"Samples file {path} must contain a JSON array")

    samples: list[dict[str, str]] = []
    for item in raw:
        if not isinstance(item, dict) or not str(item.get("title") or "").strip():
            continue
        samples.append(
            {
                "label": str(item.get("label") or item["title"]).strip(),
                "title": str(item["title"]).strip(),
                "summary": str(item.get("summary") or "").strip(),
                "source": str(item.get("source") or "sample").strip(),
                "link": str(item.get("link") or "").strip(),
            }
        )
    return samples


def format_event_line(event: Event) -> str:
    """Format a pipeline ``Event`` into a single readable status line."""
    data = event.data or {}
    if event.type == "extraction":
        mention = data.get("primary_company_mention") or "none"
        return f"Extracted entity: {mention} (topic: {data.get('topic', 'n/a')})"
    if event.type == "tool_call":
        return f"Tool `{data.get('tool', 'unknown')}`: {data.get('result_summary', 'done')}"
    if event.type == "verdict":
        verdict = data.get("verdict") or {}
        outcome = verdict.get("outcome", "unknown")
        company = verdict.get("company_name") or "n/a"
        ticker = verdict.get("ticker") or "-"
        return f"Verdict (rev {data.get('revision', 0)}): {outcome} -> {company} ({ticker})"
    if event.type == "review":
        review = data.get("review") or {}
        return f"Reviewer verdict: {review.get('verdict', 'unknown')}"
    if event.type == "vote":
        return f"Sentiment vote: {data.get('label') or 'no majority'}"
    if event.type == "decision":
        return f"Final status: {data.get('status', 'unknown')} ({data.get('reason_code', '')})"
    return f"{event.type}: {json.dumps(data, default=str)}"


def analyze_headline(
    headline: Headline,
    *,
    settings: Settings | None = None,
    on_event: Callable[[Event], None] | None = None,
    save: bool = True,
) -> tuple[Decision, int | None]:
    """Run the HeadlineGuard agent pipeline and optionally persist the Decision."""
    cfg = settings if settings is not None else get_settings()
    init_db(cfg.db_path)

    decision = process_headline(
        headline=headline,
        settings=cfg,
        on_event=on_event,
    )

    row_id: int | None = None
    if save:
        row_id = save_decision(cfg.db_path, decision)
    return decision, row_id


def ingest_rss_headlines(
    feeds_path: str | Path | None = None,
    *,
    limit_per_feed: int = 5,
    settings: Settings | None = None,
) -> list[Headline]:
    """Fetch headlines from configured RSS feeds."""
    cfg = settings if settings is not None else get_settings()
    return fetch_feeds(
        feeds_path or cfg.feeds_path,
        limit_per_feed=limit_per_feed,
    )


def load_decision_history(
    db_path: str | Path,
    *,
    outcome: Outcome | None = None,
    unreviewed_only: bool = False,
    limit: int | None = 200,
) -> list[StoredDecision]:
    """Initialize DB if needed and return stored decisions newest-first."""
    init_db(db_path)
    return list_decisions(
        db_path,
        outcome=outcome,
        unreviewed_only=unreviewed_only,
        limit=limit,
    )


def submit_human_review(
    db_path: str | Path,
    row_id: int,
    action: Literal["approve", "reject"],
    note: str = "",
) -> Decision:
    """Persist a human review decision for ``row_id``."""
    return update_human_review(db_path, row_id, action=action, note=note.strip())


def decision_to_row(item: StoredDecision) -> dict[str, Any]:
    """Convert a ``StoredDecision`` into a flat table row for the dashboard."""
    d = item.decision
    verdict = d.verdict
    return {
        "row_id": item.row_id,
        "created_at": d.created_at.strftime("%Y-%m-%d %H:%M UTC"),
        "headline": d.headline.title,
        "entity": (
            verdict.company_name
            if verdict and verdict.company_name
            else (d.extraction.primary_company_mention if d.extraction else "-")
        ),
        "ticker": (
            f"{verdict.exchange}:{verdict.ticker}"
            if verdict and verdict.ticker and verdict.exchange
            else "-"
        ),
        "outcome": verdict.outcome if verdict else "unresolved",
        "status": d.status,
        "simulated_action": d.paper_action or "-",
        "confidence": round(verdict.confidence, 2) if verdict else None,
        "human_review": d.human_review.action if d.human_review else "pending",
        "reason": d.reason_code,
    }


def compute_dashboard_stats(items: Sequence[StoredDecision]) -> dict[str, Any]:
    """Compute summary metrics and breakdowns across stored decisions."""
    total = len(items)
    signals = sum(1 for item in items if item.decision.status == "signal")
    held = total - signals
    pending_reviews = sum(
        1
        for item in items
        if item.decision.status == "held" and item.decision.human_review is None
    )
    total_tool_calls = sum(len(item.decision.tool_calls) for item in items)
    cache_hits = sum(
        1
        for item in items
        for tc in item.decision.tool_calls
        if tc.cache_hit
    )
    avg_latency_ms = (
        round(sum(item.decision.latency_ms for item in items) / total)
        if total
        else 0
    )

    outcome_counts = Counter(
        item.decision.verdict.outcome if item.decision.verdict else "unresolved"
        for item in items
    )
    action_counts = Counter(
        item.decision.paper_action
        for item in items
        if item.decision.paper_action is not None
    )

    return {
        "total": total,
        "signals": signals,
        "held": held,
        "automation_rate": (signals / total) if total else 0.0,
        "escalation_rate": (held / total) if total else 0.0,
        "pending_reviews": pending_reviews,
        "total_tool_calls": total_tool_calls,
        "cache_hits": cache_hits,
        "avg_latency_ms": avg_latency_ms,
        "outcome_counts": dict(outcome_counts),
        "action_counts": dict(action_counts),
    }
