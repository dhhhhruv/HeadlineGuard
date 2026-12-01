"""SQLite storage foundation for HeadlineGuard.

This module owns the database file layout: it creates the tables and indexes
and hands out correctly configured connections. It deliberately knows nothing
about the shared Pydantic models. Full decision records are stored as JSON text
and will be serialised by a later commit.

The database path is always passed in by the caller, so this module has no
dependency on project configuration.
"""

from __future__ import annotations

import sqlite3
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

# Bump this when the schema changes in a way that needs a migration.
SCHEMA_VERSION = 1

SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS decisions (
    id                   INTEGER PRIMARY KEY AUTOINCREMENT,
    created_at           TEXT    NOT NULL
                         DEFAULT (strftime('%Y-%m-%dT%H:%M:%SZ', 'now')),
    headline             TEXT    NOT NULL,
    entity_name          TEXT,
    ticker               TEXT,
    exchange             TEXT,
    outcome              TEXT    NOT NULL,
    signal               TEXT,
    reason               TEXT,
    record_json          TEXT    NOT NULL,
    human_review_status  TEXT,
    human_review_note    TEXT,
    human_reviewed_at    TEXT
);

CREATE TABLE IF NOT EXISTS entity_facts (
    id                  INTEGER PRIMARY KEY AUTOINCREMENT,
    entity_name         TEXT    NOT NULL,
    normalized_name     TEXT    NOT NULL,
    company_name        TEXT    NOT NULL,
    ticker              TEXT,
    exchange            TEXT,
    relationship        TEXT,
    evidence_url        TEXT,
    verified_at         TEXT    NOT NULL
                        DEFAULT (strftime('%Y-%m-%dT%H:%M:%SZ', 'now')),
    source_decision_id  INTEGER
                        REFERENCES decisions(id) ON DELETE SET NULL
);

CREATE INDEX IF NOT EXISTS idx_decisions_created_at
    ON decisions(created_at);
CREATE INDEX IF NOT EXISTS idx_decisions_outcome
    ON decisions(outcome);
CREATE INDEX IF NOT EXISTS idx_decisions_entity_name
    ON decisions(entity_name);

CREATE INDEX IF NOT EXISTS idx_entity_facts_normalized_name
    ON entity_facts(normalized_name);
CREATE INDEX IF NOT EXISTS idx_entity_facts_ticker
    ON entity_facts(ticker);
"""


@contextmanager
def get_connection(db_path: str | Path) -> Iterator[sqlite3.Connection]:
    """Open a configured connection to the database at ``db_path``.

    Use it as a context manager::

        with get_connection(path) as conn:
            conn.execute("INSERT ...", (value,))

    The transaction is committed if the block finishes normally and rolled
    back if an exception is raised. The connection is always closed.
    """
    conn = sqlite3.connect(Path(db_path), timeout=10)
    try:
        conn.row_factory = sqlite3.Row
        # SQLite ignores foreign keys unless this is set on every connection.
        conn.execute("PRAGMA foreign_keys = ON")
        with conn:  # commit on success, rollback on exception
            yield conn
    finally:
        conn.close()  # "with conn" does not close, so we do it explicitly


def init_db(db_path: str | Path) -> None:
    """Create the database file, tables and indexes if they do not exist.

    Safe to call every time the application starts: existing tables and data
    are left untouched.
    """
    path = Path(db_path)
    path.parent.mkdir(parents=True, exist_ok=True)

    with get_connection(path) as conn:
        # WAL lets readers (the dashboard) work while a writer (the agent) writes.
        conn.execute("PRAGMA journal_mode = WAL")
        conn.executescript(SCHEMA_SQL)
        # SCHEMA_VERSION is a constant integer, so formatting it in is safe.
        conn.execute(f"PRAGMA user_version = {SCHEMA_VERSION}")