
from unittest.mock import Mock

import pytest

from headlineguard.agent.policy import decide
from headlineguard.config import Settings
from headlineguard.models import (
    Extraction,
    Verdict,
    Review,
    VoteItem,
    VoteResult,
    ListingMatch,
)


@pytest.fixture
def context():
    """Create an otherwise successful decision context."""

    listings = Mock()

    listings.exists.return_value = True
    listings.name_matches.return_value = True

    listings.get.return_value = ListingMatch(
        symbol="EXAMPLE",
        company_name="Example Technologies",
        exchange="NSE",
        score=100,
    )

    return {
        "extraction": Extraction(
            primary_company_mention="Example Technologies",
            mention_kind="company",
            topic="Quarterly earnings",
            sentiment_hint="positive",
            extraction_confidence=0.95,
        ),
        "verdict": Verdict(
            outcome="resolved",
            company_name="Example Technologies",
            ticker="EXAMPLE",
            exchange="NSE",
            link_verified=True,
            confidence=0.92,
            rationale="Verified test fixture.",
            evidence_urls=["https://example.com/article"],
        ),
        "review": Review(verdict="pass"),
        "vote": VoteResult(
            label="positive",
            agree=2,
            total=3,
            votes=[
                VoteItem(
                    model="model-a",
                    label="positive",
                ),
                VoteItem(
                    model="model-b",
                    label="positive",
                ),
                VoteItem(
                    model="model-c",
                    label="negative",
                ),
            ],
            needs_review=False,
        ),
        "listings": listings,
        "settings": Settings(
            _env_file=None,
            min_confidence=0.75,
        ),
        "budget_exhausted": False,
        "use_reviewer": True,
    }


def assert_held(result, expected_code):
    """Verify that held decisions never have paper actions."""

    status, code, reason, action = result

    assert status == "held"
    assert code == expected_code
    assert reason
    assert action is None


def test_successful_positive_decision(context):
    status, code, reason, action = decide(**context)

    assert status == "signal"
    assert code == "SIGNAL_OK"
    assert "Example Technologies" in reason
    assert action == "BUY"


def test_successful_negative_decision(context):
    context["vote"] = VoteResult(
        label="negative",
        agree=2,
        total=3,
        votes=[
            VoteItem(model="model-a", label="negative"),
            VoteItem(model="model-b", label="negative"),
            VoteItem(model="model-c", label="positive"),
        ],
        needs_review=False,
    )

    status, code, _, action = decide(**context)

    assert status == "signal"
    assert code == "SIGNAL_OK"
    assert action == "SELL"


@pytest.mark.parametrize(
    "outcome, expected_code",
    [
        ("not_a_company", "NOT_A_COMPANY"),
        ("unlisted", "UNLISTED_COMPANY"),
        ("ambiguous", "AMBIGUOUS_ENTITY"),
        ("unresolved", "UNRESOLVED"),
    ],
)
def test_non_resolved_outcomes(
    context,
    outcome,
    expected_code,
):
    context["verdict"] = context["verdict"].model_copy(
        update={"outcome": outcome}
    )

    assert_held(
        decide(**context),
        expected_code,
    )


def test_tool_budget_exhausted(context):
    context["verdict"] = context["verdict"].model_copy(
        update={"outcome": "unresolved"}
    )

    context["budget_exhausted"] = True

    assert_held(
        decide(**context),
        "TOOL_BUDGET_EXHAUSTED",
    )


def test_unverified_relationship(context):
    context["verdict"] = context["verdict"].model_copy(
        update={"link_verified": False}
    )

    assert_held(
        decide(**context),
        "NOT_VERIFIED",
    )


def test_missing_ticker(context):
    context["verdict"] = context["verdict"].model_copy(
        update={"ticker": None}
    )

    assert_held(
        decide(**context),
        "TICKER_NOT_IN_LISTINGS",
    )


def test_ticker_not_in_listings(context):
    context["listings"].exists.return_value = False

    assert_held(
        decide(**context),
        "TICKER_NOT_IN_LISTINGS",
    )


def test_ticker_mismatch(context):
    context["listings"].name_matches.return_value = False

    assert_held(
        decide(**context),
        "TICKER_MISMATCH",
    )


def test_missing_company_name(context):
    context["verdict"] = context["verdict"].model_copy(
        update={"company_name": None}
    )

    assert_held(
        decide(**context),
        "TICKER_MISMATCH",
    )


def test_low_confidence(context):
    context["verdict"] = context["verdict"].model_copy(
        update={"confidence": 0.5}
    )

    assert_held(
        decide(**context),
        "LOW_CONFIDENCE",
    )


def test_exact_confidence_threshold(context):
    context["verdict"] = context["verdict"].model_copy(
        update={"confidence": 0.75}
    )

    status, code, _, _ = decide(**context)

    assert status == "signal"
    assert code == "SIGNAL_OK"


def test_custom_confidence_threshold(context):
    context["settings"] = Settings(
        _env_file=None,
        min_confidence=0.95,
    )

    assert_held(
        decide(**context),
        "LOW_CONFIDENCE",
    )


def test_reviewer_failure(context):
    context["review"] = Review(
        verdict="fail",
        issues=["Insufficient evidence"],
    )

    assert_held(
        decide(**context),
        "REVIEW_FAILED",
    )


def test_missing_reviewer_result(context):
    context["review"] = None

    assert_held(
        decide(**context),
        "REVIEWER_ERROR",
    )


def test_reviewer_disabled(context):
    context["use_reviewer"] = False
    context["review"] = None

    assert_held(
        decide(**context),
        "REVIEWER_DISABLED",
    )


def test_missing_vote(context):
    context["vote"] = None

    assert_held(
        decide(**context),
        "NO_VOTE_MAJORITY",
    )


def test_no_vote_majority(context):
    context["vote"] = VoteResult(
        label=None,
        agree=1,
        total=3,
        votes=[
            VoteItem(model="model-a", label="positive"),
            VoteItem(model="model-b", label="negative"),
            VoteItem(model="model-c", label="neutral"),
        ],
        needs_review=True,
    )

    assert_held(
        decide(**context),
        "NO_VOTE_MAJORITY",
    )


def test_missing_vote_label(context):
    context["vote"] = context["vote"].model_copy(
        update={
            "label": None,
            "needs_review": False,
        }
    )

    assert_held(
        decide(**context),
        "NO_VOTE_MAJORITY",
    )


@pytest.mark.parametrize(
    "label",
    ["neutral", "mixed", "unclear"],
)
def test_non_directional_sentiment(context, label):
    context["vote"] = VoteResult(
        label=label,
        agree=3,
        total=3,
        votes=[
            VoteItem(model="model-a", label=label),
            VoteItem(model="model-b", label=label),
            VoteItem(model="model-c", label=label),
        ],
        needs_review=False,
    )

    assert_held(
        decide(**context),
        "NON_DIRECTIONAL",
    )


def test_first_failure_takes_priority(context):
    context["verdict"] = context["verdict"].model_copy(
        update={
            "outcome": "unlisted",
            "confidence": 0.1,
            "link_verified": False,
        }
    )

    context["review"] = None
    context["vote"] = None

    assert_held(
        decide(**context),
        "UNLISTED_COMPANY",
    )


def test_non_resolved_skips_listing_lookup(context):
    context["verdict"] = context["verdict"].model_copy(
        update={"outcome": "ambiguous"}
    )

    decide(**context)

    context["listings"].exists.assert_not_called()
    context["listings"].name_matches.assert_not_called()


def test_correct_listing_arguments(context):
    decide(**context)

    context["listings"].exists.assert_called_once_with(
        "EXAMPLE"
    )

    context["listings"].name_matches.assert_called_once_with(
        "EXAMPLE", "Example Technologies", "NSE"
    )
    context["listings"].get.assert_called_once_with("EXAMPLE", "NSE")


def test_dual_listed_symbol_uses_proposed_exchange(context, tmp_path):
    from headlineguard.tools.listings import ListingIndex

    path = tmp_path / "listings.csv"
    path.write_text(
        "symbol,company_name,exchange\n"
        "EXAMPLE,Other Business,NSE\n"
        "EXAMPLE,Example Technologies,BSE\n"
    )
    context["listings"] = ListingIndex(path)
    context["verdict"].exchange = "BSE"
    assert decide(**context)[0] == "signal"
    context["verdict"].exchange = "NSE"
    assert_held(decide(**context), "TICKER_MISMATCH")


def test_held_reason_identifies_entity(context):
    context["verdict"] = context["verdict"].model_copy(
        update={"link_verified": False}
    )

    _, _, reason, _ = decide(**context)

    assert "Example Technologies" in reason

def test_missing_exchange_is_held(context):
    context["verdict"] = (
        context["verdict"].model_copy(
            update={"exchange": None}
        )
    )

    assert_held(
        decide(**context),
        "TICKER_MISMATCH",
    )


def test_incorrect_exchange_is_held(context):
    context["verdict"] = (
        context["verdict"].model_copy(
            update={"exchange": "BSE"}
        )
    )

    assert_held(
        decide(**context),
        "TICKER_MISMATCH",
    )


def test_missing_listing_record_is_held(context):
    context["listings"].get.return_value = None

    assert_held(
        decide(**context),
        "TICKER_MISMATCH",
    )


def test_listing_symbol_mismatch_is_held(context):
    context["listings"].get.return_value = ListingMatch(
        symbol="OTHER",
        company_name="Example Technologies",
        exchange="NSE",
        score=100,
    )

    assert_held(
        decide(**context),
        "TICKER_MISMATCH",
    )


def test_valid_bse_listing_passes(context):
    context["verdict"] = (
        context["verdict"].model_copy(
            update={"exchange": "BSE"}
        )
    )

    context["listings"].get.return_value = ListingMatch(
        symbol="EXAMPLE",
        company_name="Example Technologies",
        exchange="BSE",
        score=100,
    )

    status, code, _, _ = decide(**context)

    assert status == "signal"
    assert code == "SIGNAL_OK"

def test_positive_label_without_supporting_votes(context):
    context["vote"] = VoteResult(
        label="positive",
        agree=3,
        total=3,
        votes=[],
        needs_review=False,
    )

    assert_held(
        decide(**context),
        "NO_VOTE_MAJORITY",
    )


def test_reported_agreement_contradicts_votes(context):
    context["vote"] = (
        context["vote"].model_copy(
            update={"agree": 3}
        )
    )

    assert_held(
        decide(**context),
        "NO_VOTE_MAJORITY",
    )


def test_claimed_label_has_no_majority(context):
    context["vote"] = VoteResult(
        label="positive",
        agree=1,
        total=3,
        votes=[
            VoteItem(
                model="model-a",
                label="positive",
            ),
            VoteItem(
                model="model-b",
                label="negative",
            ),
            VoteItem(
                model="model-c",
                label="neutral",
            ),
        ],
        needs_review=False,
    )

    assert_held(
        decide(**context),
        "NO_VOTE_MAJORITY",
    )


@pytest.mark.parametrize(
    "total",
    [0, -1, 2, 4],
)
def test_invalid_voter_total_is_held(context, total):
    context["vote"] = (
        context["vote"].model_copy(
            update={"total": total}
        )
    )

    assert_held(
        decide(**context),
        "NO_VOTE_MAJORITY",
    )


def test_duplicate_voter_identity_is_held(context):
    context["vote"] = VoteResult(
        label="positive",
        agree=2,
        total=3,
        votes=[
            VoteItem(
                model="model-a",
                label="positive",
            ),
            VoteItem(
                model="model-a",
                label="positive",
            ),
            VoteItem(
                model="model-c",
                label="negative",
            ),
        ],
        needs_review=False,
    )

    assert_held(
        decide(**context),
        "NO_VOTE_MAJORITY",
    )


def test_failed_voter_cannot_support_majority(context):
    context["vote"] = VoteResult(
        label="positive",
        agree=2,
        total=3,
        votes=[
            VoteItem(
                model="model-a",
                label="positive",
            ),
            VoteItem(
                model="model-b",
                label="positive",
                error="Model request failed",
            ),
            VoteItem(
                model="model-c",
                label="negative",
            ),
        ],
        needs_review=False,
    )

    assert_held(
        decide(**context),
        "NO_VOTE_MAJORITY",
    )


def test_majority_with_one_failed_voter(context):
    context["vote"] = VoteResult(
        label="positive",
        agree=2,
        total=3,
        votes=[
            VoteItem(
                model="model-a",
                label="positive",
            ),
            VoteItem(
                model="model-b",
                label="positive",
            ),
            VoteItem(
                model="model-c",
                label=None,
                error="Model request failed",
            ),
        ],
        needs_review=False,
    )

    assert_held(decide(**context), "NO_VOTE_MAJORITY")


def test_valid_single_voter_configuration(context):
    context["vote"] = VoteResult(
        label="positive",
        agree=1,
        total=1,
        votes=[
            VoteItem(
                model="model-a",
                label="positive",
            ),
        ],
        needs_review=False,
    )

    status, code, _, _ = decide(**context)

    assert status == "signal"
    assert code == "SIGNAL_OK"

@pytest.mark.parametrize(
    "exhaustion_reason, budget_exhausted, expected_code",
    [
        (
            "turn_limit",
            True,
            "TURN_LIMIT_EXHAUSTED",
        ),
        (
            "tool_budget",
            True,
            "TOOL_BUDGET_EXHAUSTED",
        ),
        (
            "both",
            True,
            "TOOL_BUDGET_EXHAUSTED",
        ),
        (
            None,
            False,
            "UNRESOLVED",
        ),
    ],
)
def test_execution_exhaustion_reason_mapping(
    context,
    exhaustion_reason,
    budget_exhausted,
    expected_code,
):
    context["verdict"] = (
        context["verdict"].model_copy(
            update={"outcome": "unresolved"}
        )
    )

    context["budget_exhausted"] = budget_exhausted
    context["exhaustion_reason"] = exhaustion_reason

    assert_held(
        decide(**context),
        expected_code,
    )


def test_valid_verdict_at_turn_limit_is_preserved(
    context,
):
    context["budget_exhausted"] = True
    context["exhaustion_reason"] = "turn_limit"

    status, code, _, _ = decide(**context)

    assert status == "signal"
    assert code == "SIGNAL_OK"
