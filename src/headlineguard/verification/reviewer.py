"""Independent evidence review for a proposed company verdict."""

import json
import logging

from headlineguard.config import Settings, get_settings
from headlineguard.llm import LLMClient
from headlineguard.models import Headline, Review, ToolCallRecord, Verdict


logger = logging.getLogger(__name__)

_REVIEW_SYSTEM_PROMPT = _REVIEW_SYSTEM_PROMPT = """You are an independent reviewer of a proposed
company entity-resolution verdict.

Your task is to verify the identity of the company associated with the
headline, its listing status, and its relationship to the mentioned entity.

You are not a fact-checker of the underlying news event. Verification of
company identity does not establish that the news claim itself is true.

Do not reject a verdict solely because the specific news event, contract
value, announcement, or business outcome cannot be independently confirmed.

Do not use name similarity alone to identify a company.
Do not accept an asserted business relationship unless the evidence supports it.
Do not treat absence from a possibly incomplete listing source as proof
that a company is unlisted.

For a resolved verdict, verify that the evidence supports:
- The identified company's identity.
- Its relationship to the entity mentioned in the headline.
- Its ticker symbol and exchange.
- The relevance of the supporting evidence URLs.

For an unlisted verdict, require affirmative evidence that the company
is unlisted; missing listing results alone are insufficient.

Fail when material entity-resolution claims are unsupported,
contradictory, or ambiguous.

Do not assume that a verified company identity means the underlying
news claim has been verified.

Pass only when the entity-resolution verdict is adequately supported.
Return concrete issues and a concise fix when failing.

Return only a JSON object matching the requested schema."""


def review_verdict(
    headline: Headline,
    verdict: Verdict,
    tool_calls: list[ToolCallRecord] | None = None,
    settings: Settings | None = None,
    llm: LLMClient | None = None,
) -> Review:
    """Ask the configured independent reviewer to assess the proposed verdict.

    Resolved and unlisted proposals require successful tool evidence and at
    least one source URL before an LLM reviewer is allowed to pass them.
    Provider and schema failures return a fail review so callers can hold the
    headline safely.
    """

    settings = settings or get_settings()
    tool_calls = tool_calls or []

    successful_evidence = [
        call
        for call in tool_calls
        if call.ok and call.result_summary.strip()
    ]

    nonblank_source_urls = [
        url for url in verdict.evidence_urls if url.strip()
    ]
    missing_resolved_fields = verdict.outcome == "resolved" and (
        not verdict.company_name
        or not verdict.company_name.strip()
        or not verdict.ticker
        or not verdict.ticker.strip()
        or verdict.exchange not in {"NSE", "BSE"}
        or not nonblank_source_urls
    )
    missing_evidence = verdict.outcome in {"resolved", "unlisted"} and (
        not successful_evidence or not nonblank_source_urls
    )

    if missing_resolved_fields or missing_evidence:
        return Review(
            verdict="fail",
            issues=[
                "The proposed company verdict lacks successful tool evidence or source URLs."
            ],
            fix="Collect successful, relevant evidence and include its source URLs before proposing this outcome.",
        )

    input_data = {
        "headline": {
            "title": headline.title,
            "summary": headline.summary,
            "link": headline.link,
        },
        "proposed_verdict": verdict.model_dump(mode="json"),
        "tool_evidence": [
            call.model_dump(mode="json") for call in successful_evidence
        ],
    }

    try:
        client = llm or LLMClient(settings=settings)
        result = client.json_call(
            model=settings.reviewer_model,
            system=_REVIEW_SYSTEM_PROMPT,
            user=(
                "Review this proposed verdict against the supplied headline "
                "and evidence:\n"
                + json.dumps(input_data, ensure_ascii=False)
            ),
            schema=Review,
        )
    except Exception as error:
        logger.warning(
            "Independent review failed: %s",
            type(error).__name__,
        )
        return Review(
            verdict="fail",
            issues=["The independent review could not be completed."],
            fix="Retry the review when the configured reviewer service is available.",
        )

    return result
