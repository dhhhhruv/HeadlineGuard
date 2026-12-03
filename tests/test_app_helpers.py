"""Tests for app/helpers.py, data/samples.json, and app/streamlit_app.py."""

import importlib.util
from datetime import datetime, timezone
from pathlib import Path

import pytest

from app.helpers import (
    analyze_headline,
    compute_dashboard_stats,
    decision_to_row,
    format_event_line,
    ingest_rss_headlines,
    load_decision_history,
    load_samples,
    submit_human_review,
)
from headlineguard.config import Settings
from headlineguard.models import (
    Decision,
    Event,
    ToolCallRecord,
    Verdict,
    make_headline,
)
from headlineguard.storage.decisions import get_decision, save_decision

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_load_repo_samples_json():
    samples = load_samples(REPO_ROOT / "data" / "samples.json")
    assert len(samples) >= 5
    assert all(s["label"] and s["title"] for s in samples)


def test_load_samples_validates_missing_and_invalid_json(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_samples(tmp_path / "missing.json")

    bad = tmp_path / "bad.json"
    bad.write_text('{"not": "a list"}', encoding="utf-8")
    with pytest.raises(ValueError, match="JSON array"):
        load_samples(bad)


def test_format_event_line_formats_known_and_custom_events():
    assert "Infosys" in format_event_line(
        Event(type="extraction", data={"primary_company_mention": "Infosys", "topic": "deal"})
    )
    assert "lookup_listing" in format_event_line(
        Event(type="tool_call", data={"tool": "lookup_listing", "result_summary": "1 match(es)"})
    )
    assert "INFY" in format_event_line(
        Event(
            type="verdict",
            data={
                "revision": 0,
                "verdict": {
                    "outcome": "resolved",
                    "company_name": "Infosys Limited",
                    "ticker": "INFY",
                },
            },
        )
    )
    assert "pass" in format_event_line(
        Event(type="review", data={"review": {"verdict": "pass"}})
    )
    assert "positive" in format_event_line(
        Event(type="vote", data={"label": "positive"})
    )
    assert "signal" in format_event_line(
        Event(type="decision", data={"status": "signal", "reason_code": "SIGNAL_OK"})
    )
    assert "custom" in format_event_line(Event(type="custom", data={"k": 1}))


def test_analyze_headline_runs_pipeline_and_saves_decision(tmp_path, monkeypatch):
    settings = Settings(
        db_path=str(tmp_path / "app.db"),
        listings_path=str(REPO_ROOT / "data" / "listings.csv"),
        cache_dir=str(tmp_path / "cache"),
    )
    headline = make_headline("Infosys wins deal")
    fake_decision = Decision(
        id="dec-app-1",
        run_id="run-app-1",
        headline=headline,
        verdict=Verdict(
            outcome="resolved",
            company_name="Infosys Limited",
            ticker="INFY",
            exchange="NSE",
            link_verified=True,
            confidence=0.95,
            rationale="Verified.",
            evidence_urls=["https://example.com/infy"],
        ),
        status="signal",
        reason_code="SIGNAL_OK",
        reason_text="Verified signal.",
        paper_action="BUY",
        created_at=datetime(2026, 12, 3, 12, 0, tzinfo=timezone.utc),
    )

    def fake_process(headline, settings, on_event=None, **_kwargs):
        if on_event is not None:
            on_event(Event(type="decision", data={"status": "signal", "reason_code": "SIGNAL_OK"}))
        return fake_decision

    monkeypatch.setattr("app.helpers.process_headline", fake_process)

    seen_events = []
    decision, row_id = analyze_headline(
        headline,
        settings=settings,
        on_event=seen_events.append,
        save=True,
    )

    assert decision == fake_decision
    assert isinstance(row_id, int)
    assert get_decision(settings.db_path, row_id) == fake_decision
    assert len(seen_events) == 1


def test_ingest_rss_headlines_delegates_to_fetch_feeds(tmp_path, monkeypatch):
    captured = {}

    def fake_fetch_feeds(feeds_path, *, limit_per_feed=10, **_kw):
        captured["feeds_path"] = feeds_path
        captured["limit_per_feed"] = limit_per_feed
        return [make_headline("Sample RSS headline")]

    monkeypatch.setattr("app.helpers.fetch_feeds", fake_fetch_feeds)
    settings = Settings(feeds_path="config/feeds.yaml", db_path=str(tmp_path / "d.db"))
    items = ingest_rss_headlines(limit_per_feed=3, settings=settings)

    assert len(items) == 1
    assert captured == {"feeds_path": "config/feeds.yaml", "limit_per_feed": 3}


def test_streamlit_app_imports_cleanly():
    spec = importlib.util.spec_from_file_location(
        "streamlit_app", REPO_ROOT / "app" / "streamlit_app.py"
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    assert callable(module.main)


def test_streamlit_ui_launches_and_completes_investigation(tmp_path, monkeypatch):
    from streamlit.testing.v1 import AppTest

    settings = Settings(
        openrouter_api_key="offline-test",
        agent_model="agent",
        reviewer_model="reviewer",
        voter_models=["one", "two", "three"],
        db_path=str(tmp_path / "ui.db"),
        listings_path=str(REPO_ROOT / "data" / "listings.csv"),
        cache_dir=str(tmp_path / "cache"),
    )

    def fake_process(headline, settings, on_event=None, **_kwargs):
        if on_event is not None:
            on_event(Event(type="extraction", data={"primary_company_mention": "Infosys", "topic": "deal"}))
            on_event(Event(type="decision", data={"status": "signal", "reason_code": "SIGNAL_OK"}))
        return Decision(
            id="dec-ui-1",
            run_id="run-ui-1",
            headline=headline,
            verdict=Verdict(
                outcome="resolved",
                company_name="Infosys Limited",
                ticker="INFY",
                exchange="NSE",
                link_verified=True,
                confidence=0.94,
                rationale="Verified Infosys cloud contract.",
                evidence_urls=["https://example.com/infy"],
            ),
            status="signal",
            reason_code="SIGNAL_OK",
            reason_text="Verified signal.",
            paper_action="BUY",
            created_at=datetime(2026, 12, 3, 12, 0, tzinfo=timezone.utc),
        )

    monkeypatch.setattr("headlineguard.config.get_settings", lambda: settings)
    monkeypatch.setattr("app.helpers.process_headline", fake_process)

    at = AppTest.from_file(str(REPO_ROOT / "app" / "streamlit_app.py"), default_timeout=15)
    at.run()
    assert not at.exception
    assert any("Academic Simulation Notice" in el.value for el in at.info)

    at.text_input(key="input_title").input("Infosys wins cloud deal")
    submit_btn = next(b for b in at.button if b.label == "Run HeadlineGuard")
    submit_btn.click().run()

    assert not at.exception
    assert any("SIMULATED PAPER-TRADE SIGNAL (BUY)" in el.value for el in at.success)
    assert any(m.value == "NSE:INFY" for m in at.metric)


def test_streamlit_ui_sanitizes_investigation_errors(tmp_path, monkeypatch):
    from streamlit.testing.v1 import AppTest

    settings = Settings(
        openrouter_api_key="offline-test",
        agent_model="agent",
        reviewer_model="reviewer",
        voter_models=["one", "two", "three"],
        db_path=str(tmp_path / "ui_err.db"),
        listings_path=str(REPO_ROOT / "data" / "listings.csv"),
        cache_dir=str(tmp_path / "cache"),
    )

    def boom(*_args, **_kwargs):
        raise RuntimeError("Upstream 401 sk-secret-provider-key-xyz")

    monkeypatch.setattr("headlineguard.config.get_settings", lambda: settings)
    monkeypatch.setattr("app.helpers.process_headline", boom)

    at = AppTest.from_file(str(REPO_ROOT / "app" / "streamlit_app.py"), default_timeout=15)
    at.run()
    at.text_input(key="input_title").input("Infosys wins cloud deal")
    submit_btn = next(b for b in at.button if b.label == "Run HeadlineGuard")
    submit_btn.click().run()

    assert not at.exception
    assert len(at.error) == 1
    assert "internal error" in at.error[0].value
    assert "sk-secret-provider-key-xyz" not in at.error[0].value


def test_dashboard_stats_and_history_helpers(tmp_path):
    db_path = tmp_path / "stats.db"
    assert load_decision_history(db_path) == []
    assert compute_dashboard_stats([]) == {
        "total": 0,
        "signals": 0,
        "held": 0,
        "automation_rate": 0.0,
        "escalation_rate": 0.0,
        "pending_reviews": 0,
        "total_tool_calls": 0,
        "cache_hits": 0,
        "avg_latency_ms": 0,
        "outcome_counts": {},
        "action_counts": {},
    }

    d1 = Decision(
        id="d1",
        run_id="r1",
        headline=make_headline("Infosys wins deal"),
        verdict=Verdict(
            outcome="resolved",
            company_name="Infosys Limited",
            ticker="INFY",
            exchange="NSE",
            link_verified=True,
            confidence=0.9,
            rationale="Verified.",
            evidence_urls=["https://example.com/1"],
        ),
        status="signal",
        reason_code="SIGNAL_OK",
        reason_text="Verified.",
        paper_action="BUY",
        tool_calls=[
            ToolCallRecord(
                step=1,
                tool="lookup_listing",
                args={"query": "Infosys"},
                ok=True,
                result_summary="1 match(es)",
                duration_ms=5,
                cache_hit=True,
            )
        ],
        latency_ms=100,
        created_at=datetime(2026, 12, 3, 10, 0, tzinfo=timezone.utc),
    )
    d2 = Decision(
        id="d2",
        run_id="r2",
        headline=make_headline("Parle Agro campaign"),
        status="held",
        reason_code="UNLISTED_COMPANY",
        reason_text="Unlisted.",
        latency_ms=200,
        created_at=datetime(2026, 12, 3, 11, 0, tzinfo=timezone.utc),
    )
    save_decision(db_path, d1)
    row_id_2 = save_decision(db_path, d2)

    history = load_decision_history(db_path)
    assert len(history) == 2

    stats = compute_dashboard_stats(history)
    assert stats["total"] == 2
    assert stats["signals"] == 1
    assert stats["held"] == 1
    assert stats["automation_rate"] == 0.5
    assert stats["escalation_rate"] == 0.5
    assert stats["pending_reviews"] == 1
    assert stats["cache_hits"] == 1
    assert stats["total_tool_calls"] == 1
    assert stats["avg_latency_ms"] == 150
    assert stats["outcome_counts"] == {"unresolved": 1, "resolved": 1}
    assert stats["action_counts"] == {"BUY": 1}

    row = decision_to_row(history[0])
    assert row["row_id"] == row_id_2
    assert row["human_review"] == "pending"

    updated = submit_human_review(db_path, row_id_2, "approve", " Confirmed unlisted ")
    assert updated.human_review is not None
    assert updated.human_review.note == "Confirmed unlisted"


def test_streamlit_ui_renders_history_review_and_statistics(tmp_path, monkeypatch):
    from streamlit.testing.v1 import AppTest

    db_path = tmp_path / "ui_dash.db"
    settings = Settings(
        db_path=str(db_path),
        listings_path=str(REPO_ROOT / "data" / "listings.csv"),
        cache_dir=str(tmp_path / "cache"),
    )
    load_decision_history(db_path)
    row_id = save_decision(
        db_path,
        Decision(
            id="dec-dash-1",
            run_id="run-dash-1",
            headline=make_headline("Parle Agro launches beverage campaign"),
            verdict=Verdict(
                outcome="unlisted",
                company_name="Parle Agro Private Limited",
                link_verified=True,
                confidence=0.91,
                rationale="Unlisted private company.",
                evidence_urls=["https://example.com/parle"],
            ),
            status="held",
            reason_code="UNLISTED_COMPANY",
            reason_text="Company is not listed.",
            latency_ms=120,
            created_at=datetime(2026, 12, 3, 12, 0, tzinfo=timezone.utc),
        ),
    )

    monkeypatch.setattr("headlineguard.config.get_settings", lambda: settings)

    at = AppTest.from_file(str(REPO_ROOT / "app" / "streamlit_app.py"), default_timeout=15)
    at.run()
    assert not at.exception
    assert any(m.label == "Total Decisions" and m.value == "1" for m in at.metric)
    assert any(m.label == "Pending Reviews" and m.value == "1" for m in at.metric)

    at.text_input(key="review_note").input("Verified private entity")
    save_review_btn = next(b for b in at.button if b.label == "Save Review")
    save_review_btn.click().run()

    assert not at.exception
    reloaded = get_decision(db_path, row_id)
    assert reloaded is not None and reloaded.human_review is not None
    assert reloaded.human_review.action == "approve"
    assert reloaded.human_review.note == "Verified private entity"
    assert at.dataframe[0].value["human_review"].tolist() == ["approve"]


def test_streamlit_ui_refreshes_unreviewed_filter_immediately(tmp_path, monkeypatch):
    from streamlit.testing.v1 import AppTest

    db_path = tmp_path / "ui_unrev.db"
    settings = Settings(
        db_path=str(db_path),
        listings_path=str(REPO_ROOT / "data" / "listings.csv"),
        cache_dir=str(tmp_path / "cache"),
    )
    load_decision_history(db_path)
    save_decision(
        db_path,
        Decision(
            id="dec-unrev-1",
            run_id="run-unrev-1",
            headline=make_headline("Hathaway Industries signs deal"),
            verdict=Verdict(
                outcome="ambiguous",
                confidence=0.6,
                rationale="Ambiguous entity.",
                evidence_urls=[],
            ),
            status="held",
            reason_code="AMBIGUOUS_ENTITY",
            reason_text="Needs human review.",
            created_at=datetime(2026, 12, 3, 12, 0, tzinfo=timezone.utc),
        ),
    )

    monkeypatch.setattr("headlineguard.config.get_settings", lambda: settings)

    at = AppTest.from_file(str(REPO_ROOT / "app" / "streamlit_app.py"), default_timeout=15)
    at.run()
    at.checkbox(key="history_unreviewed_only").check().run()
    assert len(at.dataframe) == 1

    save_review_btn = next(b for b in at.button if b.label == "Save Review")
    save_review_btn.click().run()

    assert not at.exception
    assert len(at.dataframe) == 0
    assert any("No matching decisions recorded yet." in el.value for el in at.info)


def test_statistics_cover_more_than_1000_decisions(tmp_path, monkeypatch):
    from streamlit.testing.v1 import AppTest

    db_path = tmp_path / "ui_1005.db"
    settings = Settings(
        db_path=str(db_path),
        listings_path=str(REPO_ROOT / "data" / "listings.csv"),
        cache_dir=str(tmp_path / "cache"),
    )
    load_decision_history(db_path)

    sample_decision = Decision(
        id="dec-bulk",
        run_id="run-bulk",
        headline=make_headline("Infosys wins deal"),
        verdict=Verdict(
            outcome="resolved",
            company_name="Infosys Limited",
            ticker="INFY",
            exchange="NSE",
            link_verified=True,
            confidence=0.9,
            rationale="Verified.",
            evidence_urls=["https://example.com/1"],
        ),
        status="signal",
        reason_code="SIGNAL_OK",
        reason_text="Verified.",
        paper_action="BUY",
        created_at=datetime(2026, 12, 3, 12, 0, tzinfo=timezone.utc),
    )
    record_json = sample_decision.model_dump_json()

    from headlineguard.storage.db import get_connection

    with get_connection(db_path) as conn:
        conn.executemany(
            "INSERT INTO decisions (created_at, headline, outcome, record_json) "
            "VALUES (?, ?, ?, ?)",
            [
                ("2026-12-03T12:00:00.000000Z", "Infosys wins deal", "resolved", record_json)
                for _ in range(1005)
            ],
        )

    assert len(load_decision_history(db_path, limit=None)) == 1005

    monkeypatch.setattr("headlineguard.config.get_settings", lambda: settings)
    at = AppTest.from_file(str(REPO_ROOT / "app" / "streamlit_app.py"), default_timeout=15)
    at.run()

    assert not at.exception
    assert any(m.label == "Total Decisions" and m.value == "1005" for m in at.metric)
