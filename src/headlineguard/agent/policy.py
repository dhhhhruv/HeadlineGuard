
from typing import Literal, Protocol

from headlineguard.config import Settings
from headlineguard.models import (
    Extraction,
    Verdict,
    Review,
    VoteResult,
    Status,
    ListingMatch,
)


class ListingLookup(Protocol):
    """Listing operations required by the decision policy."""

    def exists(self, ticker: str) -> bool:
        ...

    def get(self, ticker: str, exchange: str | None = None) -> ListingMatch | None:
        ...

    def name_matches(
        self,
        ticker: str,
        company_name: str,
        exchange: str | None = None,
    ) -> bool:
        ...

def listing_identity_matches(verdict: Verdict, listings: ListingLookup) -> bool:
    """Match ticker and company against the row for the proposed exchange."""
    if not (verdict.ticker and verdict.company_name and verdict.exchange):
        return False
    row = listings.get(verdict.ticker, verdict.exchange)
    return (
        row is not None
        and row.exchange == verdict.exchange
        and row.symbol.strip().upper() == verdict.ticker.strip().upper()
        and listings.name_matches(verdict.ticker, verdict.company_name, verdict.exchange)
    )


def _has_valid_majority(
    vote: VoteResult | None,
) -> bool:
    """Validate aggregate sentiment against individual votes."""

    if (
        vote is None
        or vote.needs_review
        or vote.label is None
    ):
        return False

    # Supported configurations:
    # one voter for evaluation or three for full voting.
    if vote.total not in (1, 3):
        return False

    # Every attempted voter must have a record.
    if len(vote.votes) != vote.total:
        return False

    # Reject missing or repeated model identities.
    model_names = [
        item.model.strip().casefold()
        for item in vote.votes
    ]

    if (
        not all(model_names)
        or len(set(model_names)) != vote.total
    ):
        return False

    if any(item.error is not None or item.label is None for item in vote.votes):
        return False
    if vote.label != "unclear" and any(item.label == "unclear" for item in vote.votes):
        return False

    # Count actual successful votes for the claimed label.
    actual_agreement = sum(
        1
        for item in vote.votes
        if item.error is None
        and item.label == vote.label
    )

    # The reported agreement must match the actual votes.
    if vote.agree != actual_agreement:
        return False

    # A strict majority must support the claimed label.
    return actual_agreement > vote.total // 2

def decide(
    extraction: Extraction,
    verdict: Verdict,
    review: Review | None,
    vote: VoteResult | None,
    listings: ListingLookup,
    settings: Settings,
    budget_exhausted: bool,
    use_reviewer: bool,
    exhaustion_reason: Literal[
        "tool_budget",
        "turn_limit",
        "both",
    ] | None = None,
) -> tuple[Status, str, str, str | None]:

    entity = (
        verdict.company_name
        or extraction.primary_company_mention
        or "Unknown entity"
    )
    
    def hold(
        code: str,
        reason: str,
    ) -> tuple[Status, str, str, None]:
        return (
            "held",
            code,
            f"{entity}: {reason}",
            None,
        )

    # 1. Entity resolution checks

    if verdict.outcome == "not_a_company":
        return hold(
            "NOT_A_COMPANY",
            "No relevant listed business was identified.",
        )

    if verdict.outcome == "unlisted":
        return hold(
            "UNLISTED_COMPANY",
            "The identified company is not listed.",
        )

    if verdict.outcome == "ambiguous":
        return hold(
            "AMBIGUOUS_ENTITY",
            "Available evidence cannot distinguish "
            "between possible entities.",
        )


    if verdict.outcome == "unresolved":
        if exhaustion_reason == "turn_limit":
            return hold(
                "TURN_LIMIT_EXHAUSTED",
                "The resolver turn limit expired before "
                "the entity could be resolved.",
            )

        if exhaustion_reason == "both":
            return hold(
                "TOOL_BUDGET_EXHAUSTED",
                "Both the investigation tool budget and "
                "resolver turn limit were exhausted.",
            )

        if (
            exhaustion_reason == "tool_budget"
            or budget_exhausted
        ):
            return hold(
                "TOOL_BUDGET_EXHAUSTED",
                "The investigation tool budget expired "
                "before the entity could be resolved.",
            )

        return hold(
            "UNRESOLVED",
            "The entity could not be resolved.",
        )

    # 2. Business relationship verification

    if not verdict.link_verified:
        return hold(
            "NOT_VERIFIED",
            "The relationship between the headline "
            "and the company was not verified.",
        )

    # 3. Listing verification

    if (
        not verdict.ticker
        or not listings.exists(verdict.ticker)
    ):
        return hold(
            "TICKER_NOT_IN_LISTINGS",
            "The ticker is missing from the listing snapshot.",
        )

    if not listing_identity_matches(verdict, listings):
        return hold(
            "TICKER_MISMATCH",
            "The ticker or exchange does not match "
            "the listing record.",
        )

    # 4. Confidence threshold

    if verdict.confidence < settings.min_confidence:
        return hold(
            "LOW_CONFIDENCE",
            f"Confidence {verdict.confidence:.2f} is below "
            f"the required threshold "
            f"{settings.min_confidence:.2f}.",
        )

    # 5. Independent reviewer

    if not use_reviewer:
        return hold(
            "REVIEWER_DISABLED",
            "Independent review is disabled for evaluation. "
            "A simulated signal requires reviewer approval.",
        )

    if review is None:
        return hold(
            "REVIEWER_ERROR",
            "The required reviewer result is unavailable.",
        )

    if review.verdict != "pass":
        return hold(
            "REVIEW_FAILED",
            "The independent reviewer rejected "
            "the agent verdict.",
        )

    # 6. Sentiment voting

    if not _has_valid_majority(vote):
        return hold(
            "NO_VOTE_MAJORITY",
            "No valid sentiment majority was established.",
        )

    if vote.label not in ("positive", "negative"):
        return hold(
            "NON_DIRECTIONAL",
            f"The sentiment classification is "
            f"{vote.label}.",
        )

    # 7. All checks passed
    # These are simulated academic output labels only.

    paper_action = (
        "BUY"
        if vote.label == "positive"
        else "SELL"
    )

    return (
        "signal",
        "SIGNAL_OK",
        f"{entity}: all required decision checks passed.",
        paper_action,
    )
