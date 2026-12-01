"""Tests for headlineguard.storage.db using temporary databases."""

import sqlite3

import pytest

from headlineguard.storage.db import SCHEMA_VERSION, get_connection, init_db


@pytest.fixture
def db_path(tmp_path):
    return tmp_path / "test.db"


def _names(db_path, kind):
    with get_connection(db_path) as conn:
        rows = conn.execute(
            "SELECT name FROM sqlite_master "
            "WHERE type = ? AND name NOT LIKE 'sqlite_%'",
            (kind,),
        ).fetchall()
    return {row["name"] for row in rows}


def _insert_decision(conn, headline="Reliance posts record profit"):
    cur = conn.execute(
        "INSERT INTO decisions (headline, outcome, record_json) VALUES (?, ?, ?)",
        (headline, "hold", "{}"),
    )
    return cur.lastrowid


# ---------- init_db ----------

def test_init_db_creates_database_file(db_path):
    init_db(db_path)
    assert db_path.exists()


def test_init_db_creates_parent_directories(tmp_path):
    nested = tmp_path / "a" / "b" / "hg.db"
    init_db(nested)
    assert nested.exists()


def test_init_db_creates_expected_tables(db_path):
    init_db(db_path)
    assert _names(db_path, "table") >= {"decisions", "entity_facts"}


def test_init_db_creates_expected_indexes(db_path):
    init_db(db_path)
    assert _names(db_path, "index") >= {
        "idx_decisions_created_at",
        "idx_decisions_outcome",
        "idx_decisions_entity_name",
        "idx_entity_facts_normalized_name",
        "idx_entity_facts_ticker",
    }


def test_init_db_is_idempotent_and_keeps_data(db_path):
    init_db(db_path)
    with get_connection(db_path) as conn:
        _insert_decision(conn)

    init_db(db_path)  # second call must not wipe or fail

    with get_connection(db_path) as conn:
        count = conn.execute("SELECT COUNT(*) AS n FROM decisions").fetchone()["n"]
    assert count == 1


def test_init_db_sets_schema_version(db_path):
    init_db(db_path)
    with get_connection(db_path) as conn:
        version = conn.execute("PRAGMA user_version").fetchone()[0]
    assert version == SCHEMA_VERSION


def test_init_db_accepts_string_path(tmp_path):
    path = str(tmp_path / "string_path.db")
    init_db(path)
    assert "decisions" in _names(path, "table")


# ---------- get_connection ----------

def test_get_connection_enables_foreign_keys(db_path):
    init_db(db_path)
    with get_connection(db_path) as conn:
        assert conn.execute("PRAGMA foreign_keys").fetchone()[0] == 1


def test_get_connection_returns_named_rows(db_path):
    init_db(db_path)
    with get_connection(db_path) as conn:
        _insert_decision(conn, headline="TCS wins deal")
        row = conn.execute("SELECT headline FROM decisions").fetchone()
    assert row["headline"] == "TCS wins deal"


def test_get_connection_commits_on_success(db_path):
    init_db(db_path)
    with get_connection(db_path) as conn:
        _insert_decision(conn)
    with get_connection(db_path) as conn:
        assert conn.execute("SELECT COUNT(*) FROM decisions").fetchone()[0] == 1


def test_get_connection_rolls_back_on_error(db_path):
    init_db(db_path)
    with pytest.raises(RuntimeError):
        with get_connection(db_path) as conn:
            _insert_decision(conn)
            raise RuntimeError("boom")
    with get_connection(db_path) as conn:
        assert conn.execute("SELECT COUNT(*) FROM decisions").fetchone()[0] == 0


def test_get_connection_closes_connection(db_path):
    init_db(db_path)
    with get_connection(db_path) as conn:
        pass
    with pytest.raises(sqlite3.ProgrammingError):
        conn.execute("SELECT 1")


# ---------- schema constraints ----------

def test_decisions_requires_headline_outcome_and_record(db_path):
    init_db(db_path)
    with pytest.raises(sqlite3.IntegrityError):
        with get_connection(db_path) as conn:
            conn.execute("INSERT INTO decisions (entity_name) VALUES ('X')")


def test_decisions_created_at_default_is_filled(db_path):
    init_db(db_path)
    with get_connection(db_path) as conn:
        _insert_decision(conn)
        value = conn.execute("SELECT created_at FROM decisions").fetchone()[0]
    assert value.endswith("Z") and "T" in value


def test_entity_facts_rejects_unknown_decision(db_path):
    init_db(db_path)
    with pytest.raises(sqlite3.IntegrityError):
        with get_connection(db_path) as conn:
            conn.execute(
                "INSERT INTO entity_facts "
                "(entity_name, normalized_name, company_name, source_decision_id) "
                "VALUES (?, ?, ?, ?)",
                ("Jio", "jio", "Jio Platforms", 999),
            )


def test_deleting_decision_keeps_fact_and_nulls_link(db_path):
    init_db(db_path)
    with get_connection(db_path) as conn:
        decision_id = _insert_decision(conn)
        conn.execute(
            "INSERT INTO entity_facts "
            "(entity_name, normalized_name, company_name, source_decision_id) "
            "VALUES (?, ?, ?, ?)",
            ("Jio", "jio", "Jio Platforms", decision_id),
        )
        conn.execute("DELETE FROM decisions WHERE id = ?", (decision_id,))
        row = conn.execute("SELECT source_decision_id FROM entity_facts").fetchone()
    assert row["source_decision_id"] is None