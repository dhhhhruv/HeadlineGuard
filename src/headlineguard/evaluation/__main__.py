"""Run the repository's entity and sentiment benchmarks."""

import argparse
import csv
import json
import re
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import get_args

from headlineguard.agent.pipeline import process_headline
from headlineguard.config import Settings, get_settings
from headlineguard.evaluation.runner import load_evaluation_rows, run_evaluation
from headlineguard.models import Outcome, Status, make_headline
from headlineguard.tools.listings import normalize_company_name
from headlineguard.verification.voting import vote_sentiment


def _token_phrase(text: str) -> str:
    return (
        " " + " ".join(re.findall(r"\w+", text.casefold().replace("&", " and "))) + " "
    )


def evaluate_entities(dataset: Path, settings: Settings, live: bool) -> dict:
    rows = load_evaluation_rows(dataset)
    for row in rows:
        outcome = row.get("expected_outcome")
        if (
            outcome not in get_args(Outcome)
            or row.get("expected_status") not in get_args(Status)
            or "expected_ticker" not in row
            or (outcome == "resolved") != bool(row["expected_ticker"])
        ):
            raise ValueError(f"Invalid entity labels for {row['id']}")

    # Only use the listing snapshot and the text available to the investigator.
    with open(settings.listings_path, newline="", encoding="utf-8-sig") as source:
        aliases = [
            (item["symbol"], _token_phrase(alias))
            for item in csv.DictReader(source)
            for alias in (item["symbol"], normalize_company_name(item["company_name"]))
            if alias.strip()
        ]

    predictions = []
    with TemporaryDirectory() as scratch:
        for index, row in enumerate(rows):
            text = _token_phrase(row["headline"] + " " + row["summary"])
            symbols = {symbol for symbol, alias in aliases if alias in text}
            baseline = symbols.pop() if len(symbols) == 1 else None
            entry = dict(
                id=row["id"],
                expected_ticker=row["expected_ticker"] or None,
                expected_outcome=row["expected_outcome"],
                expected_status=row["expected_status"],
                baseline_ticker=baseline,
            )
            if live:
                # Cold memory per example prevents earlier rows from teaching later rows.
                cfg = settings.model_copy(
                    update={"db_path": str(Path(scratch) / f"{index}.db")}
                )
                decision = process_headline(
                    make_headline(
                        row["headline"],
                        summary=row["summary"] or None,
                        link=row.get("link") or None,
                    ),
                    settings=cfg,
                )
                verdict = decision.verdict
                entry.update(
                    agent_ticker=verdict.ticker if verdict else None,
                    outcome=verdict.outcome if verdict else None,
                    status=decision.status,
                    reason=decision.reason_code,
                )
            predictions.append(entry)

    def ticker_counts(field: str) -> dict:
        assigned = [p for p in predictions if p[field]]
        return {
            "assigned": len(assigned),
            "abstained": len(rows) - len(assigned),
            "wrong_assignments": sum(
                p[field] != p["expected_ticker"] for p in assigned
            ),
            "missed_listed": sum(
                bool(p["expected_ticker"]) and not p[field] for p in predictions
            ),
        }

    report = {
        "dataset": str(dataset),
        "example_count": len(rows),
        "baseline": ticker_counts("baseline_ticker"),
        "predictions": predictions,
    }
    if live:
        errors = {"EXTRACTION_ERROR", "AGENT_ERROR", "REVIEWER_ERROR"}
        report["agent"] = dict(
            ticker_counts("agent_ticker"),
            pipeline_errors=sum(p["reason"] in errors for p in predictions),
            held=sum(p["status"] == "held" for p in predictions),
            outcome_correct=sum(
                p["outcome"] == p["expected_outcome"] for p in predictions
            ),
            status_correct=sum(
                p["reason"] not in errors and p["status"] == p["expected_status"]
                for p in predictions
            ),
        )
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("target", choices=("entities", "sentiment"))
    parser.add_argument("dataset", type=Path)
    parser.add_argument(
        "--live", action="store_true", help="Call configured model providers"
    )
    parser.add_argument("--output", type=Path, help="Save JSON report")
    args = parser.parse_args()
    settings = get_settings()
    if args.live and args.target == "entities":
        try:
            settings.validate_for_live()
        except ValueError as exc:
            parser.error(str(exc))
    if args.target == "entities":
        report = evaluate_entities(args.dataset, settings, args.live)
    else:
        if (
            not args.live
            or not settings.openrouter_api_key.strip()
            or not settings.voter_models
        ):
            parser.error(
                "sentiment comparison requires --live, OPENROUTER_API_KEY and VOTER_MODELS"
            )

        def predict(title, summary):
            vote = vote_sentiment(
                make_headline(title, summary=summary), settings=settings
            )
            if any(item.error for item in vote.votes):
                return None
            return vote.label

        report = run_evaluation(args.dataset, predict)

    if args.live:
        report["voter_models"] = settings.voter_models
        if args.target == "entities":
            report.update(
                agent_model=settings.agent_model,
                reviewer_model=settings.reviewer_model,
                tool_mode=settings.tool_mode,
            )
    output = json.dumps(report, indent=2, ensure_ascii=False)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(output + "\n", encoding="utf-8")
    else:
        print(output)


if __name__ == "__main__":
    main()
