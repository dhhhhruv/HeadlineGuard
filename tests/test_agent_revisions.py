
import pytest

from headlineguard.agent.resolver import resolve, revise
from headlineguard.config import Settings
from headlineguard.llm import LLMResponse
from headlineguard.models import Review
from tests.fakes import FakeLLMClient

from tests.test_agent_resolver import (
    lookup_response,
    make_context,
    make_response,
    make_tool_call,
    make_unresolved_verdict,
    verdict_response,
)


@pytest.fixture
def context():
    """Create an isolated investigation context."""

    return make_context()


def failed_review():
    return Review(
        verdict="fail",
        issues=[
            "The company relationship needs "
            "additional supporting evidence."
        ],
        fix="Investigate the company using web search.",
    )


def search_response(call_id="search-1"):
    return make_response(
        make_tool_call(
            "search_web",
            {
                "query": (
                    "Example Technologies "
                    "supporting evidence"
                )
            },
            call_id,
        )
    )


def unresolved_response(call_id="unresolved-1"):
    return make_response(
        make_tool_call(
            "submit_verdict",
            make_unresolved_verdict(),
            call_id,
        )
    )


def initial_result(context):
    fake = FakeLLMClient([
        lookup_response(),
        verdict_response(),
    ])

    return resolve(
        **context,
        llm=fake,
    )
    
def test_forced_verdict_after_tool_budget(context):
    context["settings"] = Settings(
        _env_file=None,
        agent_model="test/agent",
        max_tool_calls=1,
        max_agent_turns=4,
    )

    fake = FakeLLMClient([
        lookup_response(),
        verdict_response(),
    ])

    result = resolve(**context, llm=fake)

    assert result.verdict.outcome == "resolved"

    assert result.state.tools_used == 1

    assert fake.calls[0]["tool_choice"] == "auto"

    assert fake.calls[1]["tool_choice"] == {
        "type": "function",
        "function": {
            "name": "submit_verdict",
        },
    }

    assert [
        schema["function"]["name"]
        for schema in fake.calls[1]["tools"]
    ] == ["submit_verdict"]


def test_forced_submission_rejects_extra_tools(context):
    context["settings"] = Settings(
        _env_file=None,
        agent_model="test/agent",
        max_tool_calls=1,
        max_agent_turns=4,
    )

    fake = FakeLLMClient([
        lookup_response(),
        search_response(call_id="blocked-1"),
        search_response(call_id="blocked-2"),
        search_response(call_id="blocked-3"),
    ])

    result = resolve(**context, llm=fake)

    assert result.verdict.outcome == "unresolved"
    assert result.budget_exhausted is True
    assert result.exhaustion_reason == "both"
    assert result.state.tools_used == 1
    assert result.llm_turns == 4

    assert context["toolbox"].call.call_count == 1

    for call in fake.calls[1:]:
        assert [
            schema["function"]["name"]
            for schema in call["tools"]
        ] == ["submit_verdict"]


def test_forced_submission_text_response(context):
    context["settings"] = Settings(
        _env_file=None,
        agent_model="test/agent",
        max_tool_calls=1,
        max_agent_turns=4,
    )

    fake = FakeLLMClient([
        lookup_response(),
        LLMResponse(
            content="I need more information."
        ),
        unresolved_response(),
    ])

    result = resolve(**context, llm=fake)

    assert result.verdict.outcome == "unresolved"
    assert result.llm_turns == 3
    assert result.state.tools_used == 1
    assert len(fake.calls) == 3

    assert context["toolbox"].call.call_count == 1

    assert fake.calls[2]["tool_choice"] == {
        "type": "function",
        "function": {
            "name": "submit_verdict",
        },
    }


def test_invalid_forced_verdict_falls_back(context):
    context["settings"] = Settings(
        _env_file=None,
        agent_model="test/agent",
        max_tool_calls=1,
        max_agent_turns=4,
    )

    fake = FakeLLMClient([
        lookup_response(),
        *[
            make_response(
                make_tool_call(
                    "submit_verdict",
                    {"outcome": "invalid"},
                    f"invalid-verdict-{i}",
                )
            )
            for i in range(3)
        ],
    ])

    result = resolve(**context, llm=fake)

    assert result.verdict.outcome == "unresolved"
    assert result.budget_exhausted is True
    assert result.exhaustion_reason == "both"
    assert result.llm_turns == 4
    assert result.state.tools_used == 1
    assert result.verdict.confidence == 0.0

    assert context["toolbox"].call.call_count == 1


def test_successful_revision(context):
    first = initial_result(context)

    fake = FakeLLMClient([
        search_response(),
        verdict_response(
            call_id="revised-verdict",
            evidence_urls=[
                "https://example.com/news"
            ],
        ),
    ])

    second = revise(
        first.state,
        failed_review(),
        remaining=2,
        **context,
        llm=fake,
    )

    assert second.verdict.outcome == "resolved"

    assert second.verdict.evidence_urls == [
        "https://example.com/news"
    ]

    assert second.state.revisions == 1
    assert second.llm_turns == 4
    assert len(second.tool_calls) == 2

    assert first.verdict.evidence_urls == []
    assert first.llm_turns == 2
    assert len(first.tool_calls) == 1


def test_revision_preserves_conversation(context):
    first = initial_result(context)

    original_messages = list(
        first.state.messages
    )

    fake = FakeLLMClient([
        verdict_response(
            call_id="revised-verdict"
        ),
    ])

    revise(
        first.state,
        failed_review(),
        remaining=2,
        **context,
        llm=fake,
    )

    messages = fake.calls[0]["messages"]

    assert messages[
        :len(original_messages)
    ] == original_messages

    assert "reviewer rejected" in (
        messages[-1]["content"]
    )

    assert "supporting evidence" in (
        messages[-1]["content"]
    )


def test_revision_extends_tool_budget(context):
    first = initial_result(context)

    original_limit = first.state.tool_limit
    original_used = first.state.tools_used

    fake = FakeLLMClient([
        verdict_response(
            call_id="revised-verdict"
        ),
    ])

    second = revise(
        first.state,
        failed_review(),
        remaining=2,
        **context,
        llm=fake,
    )

    assert second.state.tool_limit == (
        original_limit + 2
    )

    assert second.state.tools_used == original_used

    assert context["settings"].max_tool_calls == 4


def test_revision_grants_additional_turns(context):
    context["settings"] = Settings(
        _env_file=None,
        agent_model="test/agent",
        max_tool_calls=4,
        max_agent_turns=2,
        max_revisions=2,
    )

    first = initial_result(context)

    assert first.llm_turns == 2

    fake = FakeLLMClient([
        search_response(),
        verdict_response(
            call_id="revised-verdict"
        ),
    ])

    second = revise(
        first.state,
        failed_review(),
        remaining=2,
        **context,
        llm=fake,
    )

    assert second.verdict.outcome == "resolved"
    assert second.llm_turns == 4
    assert second.state.turn_limit == 4


def test_revision_preserves_duplicate_guard(context):
    first = initial_result(context)

    fake = FakeLLMClient([
        lookup_response("duplicate-lookup"),
        verdict_response(
            call_id="revised-verdict"
        ),
    ])

    second = revise(
        first.state,
        failed_review(),
        remaining=2,
        **context,
        llm=fake,
    )

    assert second.state.tools_used == 1
    assert context["toolbox"].call.call_count == 1

    assert "Duplicate call" in (
        fake.calls[1]["messages"][-1]["content"]
    )


def test_revision_limit_is_enforced(context):
    first = initial_result(context)

    fake = FakeLLMClient([
        verdict_response("revision-1"),
        verdict_response("revision-2"),
    ])

    second = revise(
        first.state,
        failed_review(),
        remaining=2,
        **context,
        llm=fake,
    )

    third = revise(
        second.state,
        failed_review(),
        remaining=1,
        **context,
        llm=fake,
    )

    assert third.state.revisions == 2
    assert third.state.tool_limit == 8

    with pytest.raises(
        ValueError,
        match="Revision budget exhausted",
    ):
        revise(
            third.state,
            failed_review(),
            remaining=1,
            **context,
            llm=fake,
        )

    assert len(fake.calls) == 2
    assert third.state.revisions == 2


def test_no_remaining_revisions(context):
    first = initial_result(context)

    fake = FakeLLMClient([])

    with pytest.raises(
        ValueError,
        match="Revision budget exhausted",
    ):
        revise(
            first.state,
            failed_review(),
            remaining=0,
            **context,
            llm=fake,
        )

    assert len(fake.calls) == 0
    assert first.state.revisions == 0


def test_approved_review_cannot_trigger_revision(context):
    first = initial_result(context)

    fake = FakeLLMClient([])

    with pytest.raises(
        ValueError,
        match="Only a failed review",
    ):
        revise(
            first.state,
            Review(verdict="pass"),
            remaining=2,
            **context,
            llm=fake,
        )

    assert len(fake.calls) == 0


def test_revision_can_return_unresolved(context):
    first = initial_result(context)

    fake = FakeLLMClient([
        unresolved_response(),
    ])

    second = revise(
        first.state,
        failed_review(),
        remaining=2,
        **context,
        llm=fake,
    )

    assert second.verdict.outcome == "unresolved"
    assert second.state.revisions == 1


def test_revision_preserves_observed_tickers(context):
    first = initial_result(context)

    fake = FakeLLMClient([
        verdict_response(
            call_id="revised-verdict"
        ),
    ])

    second = revise(
        first.state,
        failed_review(),
        remaining=2,
        **context,
        llm=fake,
    )

    assert second.verdict.ticker == "EXAMPLE"
    assert "EXAMPLE" in second.state.observed_tickers
    assert second.state.tools_used == 1


def test_revision_can_use_extended_tool_budget(context):
    context["settings"] = Settings(
        _env_file=None,
        agent_model="test/agent",
        max_tool_calls=1,
        max_agent_turns=4,
        max_revisions=2,
    )

    first = initial_result(context)

    assert first.state.tools_used == 1
    assert first.budget_exhausted is True

    fake = FakeLLMClient([
        search_response(),
        verdict_response(
            call_id="revised-verdict",
            evidence_urls=[
                "https://example.com/news"
            ],
        ),
    ])

    second = revise(
        first.state,
        failed_review(),
        remaining=2,
        **context,
        llm=fake,
    )

    assert second.verdict.outcome == "resolved"
    assert second.state.tool_limit == 3
    assert second.state.tools_used == 2

    assert fake.calls[0]["tool_choice"] == "auto"
    assert second.budget_exhausted is False

def test_turn_limit_exhausted_with_tools_remaining(
    context,
):
    context["settings"] = Settings(
        _env_file=None,
        agent_model="test/agent",
        max_tool_calls=4,
        max_agent_turns=2,
    )

    fake = FakeLLMClient([
        lookup_response(),
        LLMResponse(
            content="I need further investigation."
        ),
    ])

    result = resolve(**context, llm=fake)

    assert result.verdict.outcome == "unresolved"
    assert result.budget_exhausted is True
    assert result.exhaustion_reason == "turn_limit"

    assert result.llm_turns == 2
    assert result.state.tools_used == 1

    assert (
        result.state.tools_used
        < result.state.tool_limit
    )

    assert "turn limit exhausted" in (
        result.verdict.rationale.lower()
    )

def test_tool_budget_exhausted_uses_remaining_turns(
    context,
):
    context["settings"] = Settings(
        _env_file=None,
        agent_model="test/agent",
        max_tool_calls=1,
        max_agent_turns=5,
    )

    fake = FakeLLMClient([
        lookup_response(),
        *[
            LLMResponse(
                content="I need further evidence."
            )
            for _ in range(4)
        ],
    ])

    result = resolve(**context, llm=fake)

    assert result.verdict.outcome == "unresolved"
    assert result.budget_exhausted is True
    assert result.exhaustion_reason == "both"

    assert result.state.tools_used == 1
    assert result.llm_turns == 5

    assert (
        result.state.turns
        == result.state.turn_limit
    )

    assert context["toolbox"].call.call_count == 1

    assert "exhausted" in (
        result.verdict.rationale.lower()
    )

def test_both_execution_limits_exhausted(context):
    context["settings"] = Settings(
        _env_file=None,
        agent_model="test/agent",
        max_tool_calls=1,
        max_agent_turns=2,
    )

    fake = FakeLLMClient([
        lookup_response(),
        LLMResponse(
            content="More evidence is required."
        ),
    ])

    result = resolve(**context, llm=fake)

    assert result.verdict.outcome == "unresolved"
    assert result.budget_exhausted is True
    assert result.exhaustion_reason == "both"

    assert result.state.tools_used == 1
    assert result.llm_turns == 2

    assert "tool budget and resolver turn limit" in (
        result.verdict.rationale.lower()
    )

def test_successful_resolution_without_exhaustion(
    context,
):
    result = initial_result(context)

    assert result.verdict.outcome == "resolved"
    assert result.budget_exhausted is False
    assert result.exhaustion_reason is None

def test_valid_verdict_on_final_turn_is_preserved(
    context,
):
    context["settings"] = Settings(
        _env_file=None,
        agent_model="test/agent",
        max_tool_calls=4,
        max_agent_turns=2,
    )

    result = initial_result(context)

    assert result.verdict.outcome == "resolved"
    assert result.budget_exhausted is True
    assert result.exhaustion_reason == "turn_limit"

    assert result.llm_turns == 2
    assert result.state.tools_used == 1

def test_revision_recalculates_exhaustion_reason(
    context,
):
    context["settings"] = Settings(
        _env_file=None,
        agent_model="test/agent",
        max_tool_calls=1,
        max_agent_turns=4,
        max_revisions=2,
    )

    first = initial_result(context)

    assert first.budget_exhausted is True
    assert first.exhaustion_reason == "tool_budget"

    fake = FakeLLMClient([
        search_response(),
        verdict_response(
            call_id="revised-verdict",
            evidence_urls=[
                "https://example.com/news"
            ],
        ),
    ])

    second = revise(
        first.state,
        failed_review(),
        remaining=2,
        **context,
        llm=fake,
    )

    assert second.verdict.outcome == "resolved"

    assert second.state.tool_limit == 3
    assert second.state.tools_used == 2

    assert second.budget_exhausted is False
    assert second.exhaustion_reason is None

    # The earlier result retains its recorded status.
    assert first.exhaustion_reason == "tool_budget"

def test_invalid_forced_verdict_can_be_corrected(context):
    context["settings"] = Settings(
        _env_file=None,
        agent_model="test/agent",
        max_tool_calls=1,
        max_agent_turns=4,
    )

    fake = FakeLLMClient([
        lookup_response(),
        make_response(
            make_tool_call(
                "submit_verdict",
                {"outcome": "invalid"},
                "invalid-verdict",
            )
        ),
        unresolved_response(),
    ])

    result = resolve(**context, llm=fake)

    assert result.verdict.outcome == "unresolved"
    assert result.llm_turns == 3
    assert result.state.tools_used == 1

    assert "Invalid verdict" in str(
        fake.calls[2]["messages"]
    )

    assert context["toolbox"].call.call_count == 1

def test_final_turn_forces_verdict_submission(context):
    context["settings"] = Settings(
        _env_file=None,
        agent_model="test/agent",
        max_tool_calls=6,
        max_agent_turns=2,
    )

    fake = FakeLLMClient([
        lookup_response(),
        unresolved_response(),
    ])

    result = resolve(**context, llm=fake)

    assert result.llm_turns == 2
    assert result.state.tools_used == 1

    assert fake.calls[1]["tool_choice"] == {
        "type": "function",
        "function": {
            "name": "submit_verdict",
        },
    }

    assert [
        schema["function"]["name"]
        for schema in fake.calls[1]["tools"]
    ] == ["submit_verdict"]

    assert context["toolbox"].call.call_count == 1