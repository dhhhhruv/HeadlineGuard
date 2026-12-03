import json
import sys

from headlineguard.config import Settings
from headlineguard.evaluation import __main__ as cli
from headlineguard.models import VoteItem, VoteResult


def test_entity_baseline_counts_abstentions_and_wrong_assignments(
    tmp_path, monkeypatch
):
    listings = tmp_path / "listings.csv"
    listings.write_text("symbol,company_name,exchange\nAA,Alpha Limited,BSE\n")
    csv_path = tmp_path / "set.csv"
    csv_path.write_text(
        "id,headline,summary,expected_sentiment,expected_outcome,expected_status,expected_ticker\n"
        "1,Alpha expands,,positive,resolved,signal,AA\n"
        "2,Alphabet expands,,positive,resolved,held,AA\n"
        "3,Alpha is a person's name,,neutral,not_a_company,held,\n"
    )
    monkeypatch.setattr(
        cli, "get_settings", lambda: Settings(listings_path=str(listings))
    )
    output = tmp_path / "report.json"
    monkeypatch.setattr(
        sys, "argv", ["eval", "entities", str(csv_path), "--output", str(output)]
    )
    cli.main()
    assert json.loads(output.read_text())["baseline"] == {
        "assigned": 2,
        "abstained": 1,
        "wrong_assignments": 1,
        "missed_listed": 1,
    }


def test_sentiment_cli_counts_failed_votes_as_errors(tmp_path, monkeypatch):
    csv_path = tmp_path / "set.csv"
    csv_path.write_text("id,headline,summary,expected_sentiment\n1,Storm,,unclear\n")
    monkeypatch.setattr(
        cli,
        "get_settings",
        lambda: Settings(openrouter_api_key="test-only", voter_models=["a", "b", "c"]),
    )
    monkeypatch.setattr(
        cli,
        "vote_sentiment",
        lambda *args, **kwargs: VoteResult(
            label="unclear",
            agree=2,
            total=3,
            needs_review=True,
            votes=[
                VoteItem(model="a", label="unclear"),
                VoteItem(model="b", label="unclear"),
                VoteItem(model="c", error="failed"),
            ],
        ),
    )
    output = tmp_path / "report.json"
    monkeypatch.setattr(
        sys,
        "argv",
        ["eval", "sentiment", str(csv_path), "--live", "--output", str(output)],
    )
    cli.main()
    assert json.loads(output.read_text())["agent_prediction_errors"] == 1


def test_entity_evaluation_counts_pipeline_errors_without_credit_for_holding(tmp_path):
    csv_path = tmp_path / "set.csv"
    csv_path.write_text(
        "id,headline,summary,expected_sentiment,expected_outcome,expected_status,expected_ticker\n"
        "1,Storm,,unclear,unresolved,held,\n"
    )
    settings = Settings(_env_file=None, openrouter_api_key="")
    report = cli.evaluate_entities(csv_path, settings, live=True)
    assert report["agent"]["held"] == 1
    assert report["agent"]["pipeline_errors"] == 1
    assert report["agent"]["status_correct"] == 0
    assert report["predictions"][0]["reason"] == "EXTRACTION_ERROR"
