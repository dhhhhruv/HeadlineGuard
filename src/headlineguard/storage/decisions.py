"""Decision persistence, retrieval, and human review storage."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Literal

from headlineguard.models import Decision, HumanReview, Outcome
from headlineguard.storage.db import get_connection


@dataclass(frozen=True)
class StoredDecision:
    """A stored ``Decision`` paired with its SQLite row id."""

    row_id: int
    decision: Decision


def _format_utc(dt: datetime) -> str:
    """Format a datetime as a UTC ISO-8601 string with microseconds and trailing Z."""
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")


def _extract_columns(decision: Decision) -> tuple[object, ...]:
    """Extract indexed SQLite column values and JSON payload from a Decision."""
    entity_name: str | None = None
    if decision.verdict and decision.verdict.company_name:
        entity_name = decision.verdict.company_name
    elif decision.extraction:
        entity_name = decision.extraction.primary_company_mention

    ticker = decision.verdict.ticker if decision.verdict else None
    exchange = decision.verdict.exchange if decision.verdict else None
    # decisions.outcome is NOT NULL; fall back to "unresolved" when verdict is None.
    outcome: Outcome = decision.verdict.outcome if decision.verdict else "unresolved"

    review = decision.human_review
    review_status = review.action if review else None
    review_note = review.note if review else None
    reviewed_at = _format_utc(review.at) if review else None

    return (
        _format_utc(decision.created_at),
        decision.headline.title,
        entity_name,
        ticker,
        exchange,
        outcome,
        decision.paper_action,
        decision.reason_text,
        decision.model_dump_json(),
        review_status,
        review_note,
        reviewed_at,
    )


def save_decision(db_path: str | Path, decision: Decision) -> int:
    """Persist a ``Decision`` record and return its SQLite row id."""
    with get_connection(db_path) as conn:
        cur = conn.execute(
            """
            INSERT INTO decisions (
                created_at,
                headline,
                entity_name,
                ticker,
                exchange,
                outcome,
                signal,
                reason,
                record_json,
                human_review_status,
                human_review_note,
                human_reviewed_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            _extract_columns(decision),
        )
        return int(cur.lastrowid)


def get_decision(db_path: str | Path, decision_id: int) -> Decision | None:
    """Retrieve a ``Decision`` by its SQLite row id, or ``None`` if missing."""
    with get_connection(db_path) as conn:
        row = conn.execute(
            "SELECT record_json FROM decisions WHERE id = ?",
            (decision_id,),
        ).fetchone()
    if row is None:
        return None
    return Decision.model_validate_json(row["record_json"])


def list_decisions(
    db_path: str | Path,
    *,
    outcome: Outcome | None = None,
    entity_name: str | None = None,
    unreviewed_only: bool = False,
    limit: int | None = 100,
    offset: int = 0,
) -> list[StoredDecision]:
    """List stored decisions ordered newest-first with optional filters."""
    if limit is not None and limit < 0:
        raise ValueError("limit must be non-negative")
    if offset < 0:
        raise ValueError("offset must be non-negative")

    clauses: list[str] = []
    params: list[object] = []

    if outcome is not None:
        clauses.append("outcome = ?")
        params.append(outcome)
    if entity_name is not None:
        clauses.append("entity_name = ?")
        params.append(entity_name)
    if unreviewed_only:
        clauses.append("human_review_status IS NULL")

    where = f"WHERE {' AND '.join(clauses)}" if clauses else ""

    # Normalize legacy 20-char whole-second timestamps ("...SSZ") to "...SS.000000Z"
    # so they sort accurately alongside microsecond timestamps.
    sort_key = (
        "CASE WHEN length(created_at) = 20 "
        "THEN substr(created_at, 1, 19) || '.000000Z' "
        "ELSE created_at END"
    )

    limit_clause = ""
    if limit is not None:
        limit_clause = " LIMIT ? OFFSET ?"
        params.extend([limit, offset])

    with get_connection(db_path) as conn:
        rows = conn.execute(
            f"SELECT id, record_json FROM decisions {where} "
            f"ORDER BY {sort_key} DESC, id DESC{limit_clause}",
            params,
        ).fetchall()

    return [
        StoredDecision(
            row_id=int(row["id"]),
            decision=Decision.model_validate_json(row["record_json"]),
        )
        for row in rows
    ]


def update_human_review(
    db_path: str | Path,
    decision_id: int,
    action: Literal["approve", "reject"],
    note: str = "",
    reviewed_at: datetime | None = None,
) -> Decision:
    """Record a human review on a stored decision and return the updated model."""
    timestamp = reviewed_at or datetime.now(timezone.utc)
    review = HumanReview(action=action, note=note, at=timestamp)

    with get_connection(db_path) as conn:
        row = conn.execute(
            "SELECT record_json FROM decisions WHERE id = ?",
            (decision_id,),
        ).fetchone()
        if row is None:
            raise KeyError(f"Decision {decision_id} not found")

        decision = Decision.model_validate_json(row["record_json"])
        updated = decision.model_copy(update={"human_review": review})

        conn.execute(
            """
            UPDATE decisions
               SET human_review_status = ?,
                   human_review_note   = ?,
                   human_reviewed_at   = ?,
                   record_json         = ?
             WHERE id = ?
            """,
            (
                review.action,
                review.note,
                _format_utc(review.at),
                updated.model_dump_json(),
                decision_id,
            ),
        )
    return updated
