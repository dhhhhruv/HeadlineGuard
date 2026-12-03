
# HeadlineGuard — Agent Architecture

## 1. Overview

HeadlineGuard is an agentic AI system designed to verify
the relationship between financial news headlines and
companies listed on Indian stock exchanges.

The system addresses the problem of entity ambiguity:
similar company names, brand names, products and unrelated
individuals can cause incorrect associations between news
and listed companies.

Instead of relying exclusively on keyword matching, the
agent investigates the entity, gathers supporting evidence,
requests independent verification and applies deterministic
decision rules.

The system is strictly an academic simulation. It does not
predict stock prices, connect to brokerage accounts or
execute real financial transactions.

### Scope

- English-language headlines.
- One primary company per headline.
- NSE and BSE listing verification.
- Evidence-based entity resolution.
- Independent verdict review.
- Sentiment classification and voting.
- Simulated decisions and held items.

## 2. Technology Stack

| Technology | Purpose |
|---|---|
| Python | Core implementation |
| Pydantic | Typed data models and validation |
| Pydantic Settings | Environment-based configuration |
| OpenAI Python SDK | OpenAI-compatible model requests |
| OpenRouter | Planned model-provider gateway |
| Tenacity | Bounded transient-error retries |
| SQLite | Persistent storage and entity memory |
| Streamlit | Intended application interface |
| Pytest | Automated testing |
| Mermaid | Architecture documentation |

The agent loop is implemented directly in Python rather
than using an external agent orchestration framework.

## 3. System Architecture

The CLI and Streamlit application share this investigation pipeline.
Offline integration tests use scripted model replies and controlled external sources.

```mermaid
flowchart TD
    A[Headline Input] --> B[Pipeline]
    B --> C[Extraction]
    C --> D{Primary entity found?}

    D -->|No| H[Held Decision]
    D -->|Yes| E[Resolver Agent]

    E --> F[LLM Client]
    F --> E

    E --> T[ToolBox]
    T --> T1[Listing Lookup]
    T --> T2[Web Search]
    T --> T3[Article Retrieval]
    T --> T4[Entity Memory]

    T1 --> T
    T2 --> T
    T3 --> T
    T4 --> T
    T --> E

    E --> V[Structured Verdict]
    V --> R{Review applicable?}

    R -->|Yes| Q[Independent Reviewer]
    Q --> P{Review passed?}

    P -->|No| L{Revisions remaining?}
    L -->|Yes| E
    L -->|No| J[Decision Policy]

    P -->|Yes| I[Listing Identity Check]
    R -->|No| I

    I --> K{Eligible for voting?}
    K -->|Yes| S[Sentiment Voting]
    K -->|No| J
    S --> J

    J --> O[Structured Decision]
    H --> O

    O --> M[Caller: CLI or UI]
    M -. Optional persistence .-> DB[(Decision Storage)]

    J -. Verified facts only .-> T4
```

## 4. Module Responsibilities

### Shared Infrastructure

| Module | Responsibility |
|---|---|
| models.py | Shared typed data contracts |
| config.py | Environment configuration and execution limits |
| llm.py | Model communication, retries and JSON validation |

### Agent Core

| Module | Responsibility |
|---|---|
| agent/prompts.py | Extraction and resolver instructions |
| agent/extraction.py | Primary entity extraction |
| agent/resolver.py | Dynamic tool selection and execution |
| agent/policy.py | Deterministic decision rules |
| agent/pipeline.py | Workflow orchestration and CLI |

### External Integration

| Module | Responsibility |
|---|---|
| tools/registry.py | Tool registration and execution |
| tools/listings.py | Company listing index |
| tools/search.py | Web search |
| tools/article.py | Article retrieval |
| tools/memory.py | Persistent entity facts |
| tools/feeds.py | RSS headline retrieval |
| verification/reviewer.py | Independent verdict auditing |
| verification/voting.py | Sentiment classification and voting |
| storage/db.py | Decision persistence |
| evaluation/ | Dataset-based evaluation |
| app/streamlit_app.py | User interface |

The production tool registry connects listing lookup, web search, article retrieval and SQLite entity memory to the resolver.

## 5. Agentic Execution Model

HeadlineGuard follows a perception, planning, action,
observation and reflection cycle.

### 5.1 Perception

The extraction module receives a headline and optional
summary.

It identifies:

- Primary company or entity mention.
- Entity category.
- Additional mentions.
- News topic.
- Preliminary sentiment.
- Extraction confidence.

The extraction is validated against the Extraction model.

Malformed JSON receives one repair attempt. If validation
still fails, the pipeline returns a held decision.

### 5.2 Planning

The resolver receives the extraction, headline, available
tool schemas and previous memory context.

The model determines which tool to request based on the
information already available.

There is no hardcoded sequence requiring every tool to
execute for every headline.

A straightforward case may require a single lookup,
whereas an ambiguous entity may require several searches.

### 5.3 Action

The model can request the following investigation tools:

| Tool | Purpose |
|---|---|
| memory_lookup | Retrieve previously verified company facts |
| lookup_listing | Search the exchange listing index |
| search_web | Gather supporting information |
| fetch_article | Retrieve more detailed article content |

A fifth function, submit_verdict, allows the model to
terminate the investigation with a structured result.

Investigation tools are executed by the ToolBox rather
than directly by the language model.

### 5.4 Observation

Tool responses are added to the conversation history and
made available to the model during subsequent turns.

Successful observations also contribute to the resolver's
evidence provenance records.

Tool execution records contain information such as:

- Step number.
- Tool name and arguments.
- Success or failure.
- Result summary.
- Execution duration.
- Cache-hit status.

The next model response is informed by previous
observations.

### 5.5 Reflection

An independent reviewer audits resolved and unlisted
verdicts when the reviewer is enabled.

The reviewer returns:

- Pass or fail verdict.
- Identified issues.
- Suggested correction.

A failed review may trigger another investigation round.

The resolver preserves its existing state, appends the
reviewer's feedback and receives a limited additional
execution allowance.

The revised verdict is independently reviewed again when
its outcome is eligible for review.

## 6. Resolver Loop

```mermaid
flowchart TD
    A[Initialize or resume state] --> B{Turn budget available?}

    B -->|No| Z[Unresolved fallback]
    B -->|Yes| C{Tool budget available?}

    C -->|Yes| D[Offer investigation and submission tools]
    C -->|No| E[Force submit_verdict]

    D --> F[Request LLM response]
    E --> F

    F --> G{Response contains tool calls?}

    G -->|No| N{Forced submission?}
    N -->|Yes| Z
    N -->|No| B

    G -->|Yes| H{Requested function}

    H -->|Investigation tool| I{Allowed and within budget?}
    I -->|No| J[Return tool error]
    I -->|Yes| K[Execute tool and record observation]

    J --> L[Continue processing response]
    K --> L

    H -->|submit_verdict| M{Valid and supported?}
    M -->|Yes| O[Return structured verdict]
    M -->|No| L

    L --> P{Response completed without valid verdict?}
    P -->|Forced submission failed| Z
    P -->|Normal investigation| B
```

The resolver processes requested functions in order.

Duplicate requests and requests exceeding the tool
allowance are rejected without executing the tool.

The final verdict is validated against the Verdict model
and the evidence references observed during investigation.

A structurally valid verdict is not necessarily factually
correct. Independent review and deterministic listing
checks provide additional verification.

## 7. Investigation State

ResolverState preserves the mutable state of an ongoing
investigation.

| Attribute | Purpose |
|---|---|
| messages | Conversation history |
| tool_calls | Completed tool execution records |
| seen_calls | Duplicate-request detection |
| observed_tickers | Tickers returned by eligible tools |
| observed_urls | Evidence URLs found in tool results |
| observations | Successful investigation observations |
| turns | Completed resolver LLM turns |
| tools_used | Counted investigation tool executions |
| tool_limit | Current cumulative tool allowance |
| turn_limit | Current cumulative turn allowance |
| revisions | Started revision rounds |

The pipeline creates the state and passes it into the
resolver.

This allows completed investigation records to remain
available even if an unexpected exception occurs before
the resolver returns.

Revisions operate on the same state rather than
restarting the investigation.

## 8. Execution Budgets

Default configuration:

| Setting | Default |
|---|---:|
| MAX_TOOL_CALLS | 6 |
| MAX_AGENT_TURNS | 10 |
| MAX_REVISIONS | 2 |
| MIN_CONFIDENCE | 0.75 |
| LLM_TIMEOUT_S | 40 |
| LLM_MAX_RETRIES | 2 |

Each revision grants two additional investigation tool
calls.

Unused investigation calls carry forward.

Each revision also receives a new bounded allowance of
resolver turns. Turn counts remain cumulative.

With the default settings:

| Investigation round | Cumulative tool allowance | Maximum cumulative resolver turns |
|---|---:|---:|
| Initial investigation | 6 | 10 |
| First revision | 8 | 20 |
| Second revision | 10 | 30 |

These limits do not include extraction, independent review,
sentiment classification or underlying request retries.

The maximum number of independent review invocations is
three when both permitted revisions remain eligible for
review.

An invocation does not necessarily produce a model
request because preliminary evidence validation can
reject a verdict before contacting the model.

When the investigation tool allowance is exhausted, the
resolver removes investigation tools from the offered
schemas and requests submit_verdict explicitly.

If the model cannot submit an acceptable verdict, the
resolver returns an unresolved fallback.

The Python-side execution checks remain authoritative even
when a model does not honour the requested tool selection.

### Exhaustion Classification

ResolverResult records whether execution limits have
been reached and identifies the corresponding
exhaustion reason.

| exhaustion_reason | Meaning |
|---|---|
| tool_budget | Investigation tool allowance reached |
| turn_limit | Resolver turn allowance reached |
| both | Both execution limits reached |
| None | Neither execution limit reached |

The pipeline forwards exhaustion_reason to the
deterministic decision policy.

Unresolved verdicts are mapped to reason codes based
on the limit reached. When both limits are exhausted,
TOOL_BUDGET_EXHAUSTED takes precedence and the
explanation identifies both limits.

Reaching an execution limit does not invalidate an
otherwise acceptable final verdict.

Revision rounds extend the applicable limits and
recompute exhaustion status using the updated state.

## 9. Structured Model Outputs

Pydantic models define the contracts shared across the
application.

The principal models include:

- Headline
- Extraction
- Verdict
- Review
- VoteResult
- ToolCallRecord
- EntityFact
- Decision
- Event

Validation checks structural correctness, required fields
and constrained values.

For example, the confidence field is bounded between zero
and one.

Schema validation cannot establish whether a model's
statements are factually correct.

## 10. Verdict Outcomes

| Outcome | Meaning |
|---|---|
| resolved | A listed company has been identified |
| unlisted | The identified company is considered unlisted |
| ambiguous | Multiple plausible entities remain |
| not_a_company | No relevant company relationship established |
| unresolved | Evidence is insufficient for a conclusion |

Resolved verdicts require company identity, ticker,
exchange and a verified relationship.

The company name, ticker and exchange must correspond
to the same observed listing record. Finding an
unrelated record containing the proposed ticker is
insufficient.

Direct company references are checked against the
headline and extracted entity mention.

Indirect references, including brands and products,
require cited external evidence supporting their
relationship with the proposed company.

Unlisted verdicts require affirmative evidence of
unlisted status. Absence from the listing index alone
is insufficient because the listing snapshot may be
incomplete.

Evidence URLs must originate from observed investigation
results.

Previously verified memory can provide useful context
but does not replace the current listing identity and
relationship checks.

These deterministic checks strengthen evidence
validation but rely partly on normalized text matching
and phrase-based heuristics. Independent review remains
necessary for assessing semantic relationships and
potentially contradictory evidence.
 must originate from eligible
observed tool results.

## 11. Independent Review and Revision

```mermaid
flowchart TD
    A[Initial Verdict] --> B[Independent Review]
    B --> C{Approved?}

    C -->|Yes| D[Continue Verification]
    C -->|No| E{Revision allowance remains?}

    E -->|Yes| F[Append reviewer feedback]
    F --> G[Extend execution budgets]
    G --> H[Resume existing investigation]
    H --> I[Revised Verdict]
    I --> J{Reviewable outcome?}

    J -->|Yes| B
    J -->|No| K[Apply held-decision policy]

    E -->|No| K
```

Independent review is intended to identify unsupported
relationships, ticker mismatches and insufficient evidence.

Reviewer feedback does not replace the agent's system
instructions.

The reviewer can also make mistakes. Its approval is an
additional check, not a guarantee of factual correctness.

## 12. Sentiment Classification

Sentiment classification is performed only when the
pipeline's applicable identity, confidence and review
checks pass.

The classification target is headline tone rather than
predicted business performance or future price movement.

### Three-Model Configuration

The normal execution configuration uses three distinct
sentiment models.

The verification interface is:

```python
vote_sentiment(
    headline,
    settings=None,
    llm=None,
)
```

Each configured model independently classifies the
headline and optional summary.

Supported labels are:

- positive
- negative
- neutral
- mixed
- unclear

A majority requires at least two models to agree.

The voting implementation sets needs_review when no
majority exists, the winning label is unclear, or any
individual voter fails or returns unclear.

### Single-Model Evaluation

For controlled evaluation, the pipeline provides a
single-model adapter selected through use_voting=False
or the CLI's --single-voter argument.

The adapter uses the first configured sentiment model
and returns the same VoteResult structure as the normal
three-model implementation.

The adapter maintains a separate classification prompt.
A shared classification function would improve
experimental consistency in future implementations.

### Deterministic Vote Validation

The decision policy does not blindly trust the
aggregated VoteResult.

It independently validates:

- Supported voter totals of one or three.
- Consistency between the total and individual records.
- Unique, nonblank voter identities.
- Consistency between the reported agreement count and
  individual labels.
- Exclusion of failed voters from agreement counts.
- Existence of a strict majority.
- The needs_review flag.

Inconsistent or uncertain voting results produce
NO_VOTE_MAJORITY.

A valid majority with a non-directional label is held
under NON_DIRECTIONAL.

Model diversity may reduce independent classification
errors, but correlated errors and shared biases remain
possible.

## 13. Deterministic Decision Policy

The final decision is governed by explicit Python rules
rather than being left entirely to the language model.

The policy applies ordered checks covering:


The policy applies ordered checks covering:

1. Verdict outcome and applicable execution exhaustion.
2. Verified company relationship.
3. Ticker existence.
4. Company-name consistency.
5. Ticker and exchange consistency with the listing record.
6. Minimum confidence.
7. Required reviewer approval.
8. Individual vote and majority consistency.
9. Directional sentiment.

The pipeline additionally checks listing identity
before requesting sentiment classification.

Any applicable failed verification check produces a
held decision.


The pipeline additionally checks exchange identity before
allowing a simulated signal.

Any applicable failed verification check produces a held
decision.

### Reason Codes

| Code | Meaning |
|---|---|
| SIGNAL_OK | Required checks passed |
| NO_COMPANY | No primary entity identified |
| NOT_A_COMPANY | No relevant company relationship |
| UNLISTED_COMPANY | Identified company is unlisted |
| AMBIGUOUS_ENTITY | Multiple plausible entities |
| UNRESOLVED | Insufficient evidence |
| TOOL_BUDGET_EXHAUSTED | Investigation tool allowance exhausted; may also indicate both limits were reached |
| TURN_LIMIT_EXHAUSTED | Resolver turn allowance exhausted while tool allowance remained |
| NOT_VERIFIED | Company relationship not verified |
| TICKER_NOT_IN_LISTINGS | Ticker absent from listing index |
| TICKER_MISMATCH | Company or exchange identity inconsistent |
| LOW_CONFIDENCE | Confidence below threshold |
| REVIEW_FAILED | Required reviewer returned a failed review |
| REVIEWER_ERROR | Required review result unavailable or unexpected reviewer-stage exception |
| NO_VOTE_MAJORITY | No valid sentiment majority |
| NON_DIRECTIONAL | Valid sentiment majority with a non-directional label |
| EXTRACTION_ERROR | Extraction failed |
| AGENT_ERROR | Unexpected operational failure |
| REVIEWER_DISABLED | Independent review disabled for evaluation; simulated   signal prohibited |
Held decisions never include a simulated paper action.

All outputs are educational simulation records.

## 14. Persistent Entity Memory

The SQLite memory system stores company facts rather
than previous trading decisions.

Before resolving a headline, the pipeline requests memory
associated with the extracted mention.

Stored information is treated as potentially stale context.

An EntityFact contains:

- Company name.
- Listed status.
- Ticker and exchange, when applicable.
- Business summary.
- Evidence URLs.
- Verification timestamp.

The agent-core implementation requires independent reviewer
approval, supporting evidence, sufficient confidence and a
verified relationship before storing facts.

Resolved company identities must also match the listing
index.

This is intentionally stricter than the original design,
which allowed memory writes when review was disabled.

Memory never directly substitutes a previous mention-to-
verdict association for a new investigation.

The current business summary is derived from the verdict
rationale. It can contain headline-specific information
and should be interpreted cautiously.

Actual SQLite persistence and expiry behaviour require
verification against the production memory implementation.

## 15. Pipeline and Public Interface

The public entry point is:

```python
process_headline(
    headline,
    *,
    settings=None,
    toolbox=None,
    memory=None,
    use_reviewer=True,
    use_voting=True,
    on_event=None,
)
```

It returns a Decision object.

The pipeline coordinates extraction, resolution, review,
revision, sentiment classification, policy evaluation
and verified memory writes.

Decision persistence is the caller's responsibility.

Dependency injection permits tests to supply controlled
tools and memory implementations.

Lazy imports permit agent-core testing before external
production modules are available.

The use_reviewer parameter controls independent
verification for experimental comparisons.

The use_voting parameter selects between normal
three-model sentiment voting and the pipeline's
single-model evaluation adapter.

The resolver's execution-exhaustion reason is
forwarded through the pipeline to the policy so
that held decisions accurately identify the limit
that prevented resolution.

Neither evaluation option removes the deterministic
listing, confidence or vote-consistency checks.

Reviewer-disabled investigations may perform sentiment
classification for controlled evaluation but cannot
produce simulated signals or paper actions.
Independent reviewer approval is mandatory for signals.

## 16. Events and Observability

The pipeline and resolver emit structured events.

| Event | Purpose |
|---|---|
| extraction | Display the extracted entity |
| agent_message | Display model-provided investigation text |
| tool_call | Identify a requested tool execution |
| tool_result | Display execution result summary |
| verdict | Display the current verdict |
| review | Display independent review result |
| vote | Display sentiment aggregation |
| decision | Display final decision status |
| error | Identify an operational failure |

The final Decision also records:

- Unique investigation ID.
- Execution duration.
- Completed resolver turns.
- Tool execution records.
- Review-call count.
- Non-secret configuration snapshot.
- UTC creation timestamp.

The review_rounds field counts reviewer invocations
rather than resolver revisions or actual reviewer
model requests.

The llm_turns field counts completed resolver turns.
It does not include extraction, reviewer requests,
sentiment classification or underlying provider retries.

These metrics therefore describe investigation activity
rather than total model requests or complete API cost.

UI callback failures are isolated from the investigation.

## 17. Error Handling and Safety

The system uses several layers of defensive validation:

- Typed input and output contracts.
- Bounded transient-error retries.
- One malformed-JSON repair attempt.
- Duplicate investigation-request detection.
- Tool and turn budgets.
- Limited reviewer-driven revisions.
- Evidence-reference validation.
- Deterministic decision rules.
- Operational exception handling.

External text is treated as untrusted data.

Tool results supplied to the model are marked as untrusted,
and system instructions tell the model not to follow
instructions embedded within them.

These are partial prompt-injection mitigations, not a
guarantee of resistance.

Production URL restrictions, network security and tool
argument validation must also be verified in the ToolBox
implementation.

Unexpected operational failures are converted into held
decisions where possible, retaining available partial
investigation records.

Credentials are loaded from environment variables and
excluded from the explicit configuration snapshot.

## 18. Testing Strategy

### Unit Tests

Individual components are tested independently:

- Shared models.
- Configuration validation.
- Model response parsing.
- Retry handling.
- JSON repair.
- Extraction.
- Decision policy.
- Resolver execution.
- Revision limits.

### Integration Tests

The pipeline is exercised with controlled dependencies
to verify interactions between the agent-core
components.

Additional integration tests execute the actual
independent reviewer and sentiment voting
implementations.

FakeLLMClient supplies scripted model responses while
the real verification functions execute their
validation and aggregation logic.

Coverage includes:

- Actual reviewer interface compatibility.
- Actual three-model voting interface compatibility.
- Single-model sentiment evaluation.
- Combined reviewer and voting execution.
- Reviewer-triggered evidence collection.
- Tool-budget exhaustion reporting.
- Turn-limit exhaustion reporting.
- Preservation of valid final-turn verdicts.

These tests address interface mismatches that could
remain undetected when entire verification functions
are replaced with permissive mocks.

### Scenario Tests

The scenario suite includes:

- Straightforward entity resolution.
- Similar company names.
- Multi-tool investigations.
- Tool failure recovery.
- Malformed extraction repair.
- Exhausted execution budgets.
- Reviewer rejection and revision.
- Persistent reviewer failure.
- Incorrect listing identity.
- Sentiment disagreement.
- Invalid aggregate voting counts.
- Inconsistent individual sentiment votes.
- Persistent memory safeguards.
- Partial investigation traces after failures.
- Decision serialization.

### Offline Execution

FakeLLMClient provides scripted model responses.

Mocked tools and memory eliminate external dependencies
from the agent-core test suite.

These tests verify software behaviour under controlled
conditions. They do not establish real-world model accuracy.

Live integration and independently labelled evaluation
remain separate validation requirements.

## 19. Design Decision Register

| Decision | Rationale | Trade-off |
|---|---|---|
| Custom Python agent loop | Transparent and explainable execution | More orchestration code to maintain |
| One primary company | Keeps resolution scope manageable | Limited multi-company coverage |
| Typed Pydantic contracts | Shared interfaces and structured validation | Validation errors require handling |
| One JSON repair attempt | Recover common formatting errors | Persistent errors terminate the operation |
| Default temperature zero | Reduce model-output variability | Does not guarantee determinism |
| Bounded execution | Prevent unrestricted model and tool usage | Difficult cases may remain unresolved |
| Structured submit_verdict | Explicit and validated termination | Requires compatible tool-calling models |
| Deterministic policy | Auditable final verification checks | Rules require maintenance |
| Held by default | Avoid unsupported simulated signals | May reject otherwise valid cases |
| Listing identity checks | Reduce incorrect ticker associations | Listing data may be incomplete or stale |
| Confidence threshold | Explicit minimum evidence-confidence gate | Model confidence is not calibrated probability |
| Entity-fact memory | Reuse previously verified information | Stored information can become outdated |
| No mention-to-verdict cache | Avoid repeating entity-collision errors | Less reuse of complete investigations |
| Selective review | Avoid unnecessary reviews of safe held outcomes | Incorrect held outcomes may go undetected |
| Limited revisions | Permit self-correction without infinite loops | Some failures remain unresolved |
| Majority validation | Reject unsupported sentiment aggregates | Cannot eliminate correlated model errors |
| Separate decision persistence | Keep investigation independent of storage | Caller must handle persistence |
| Offline fake clients | Reproducible tests without API access | Cannot measure real model performance |
| OpenRouter-compatible client | Centralized configurable model access | Gateway availability is an external dependency |
| Evidence-backed identity validation | Require matching company, ticker and exchange observations | Text matching cannot guarantee semantic
correctness |
| Affirmative unlisted evidence | Avoid treating missing listings as proof of unlisted status | Additional investigation may be required |
| Separate exhaustion reasons | Improve transparency of unresolved investigations | Additional policy and integration handling |
| Individual vote validation | Prevent contradictory aggregates from passing policy checks | Additional validation logic |
| Single-model evaluation adapter | Enable controlled voting comparisons | Separately maintained classification prompt |
| Real-interface integration tests | Detect mismatches concealed by permissive mocks | Additional test setup and maintenance |

## 20. Limitations and Future Work

- Only one primary entity is investigated per headline.
- Company-name matching may produce incorrect associations.
- Listing snapshots can become stale or incomplete.
- Evidence provenance establishes observed references,
  not the factual correctness of their content.
- Reviewer and voting models may share blind spots.
- Confidence thresholds require empirical evaluation.
- Repeated tool arguments are blocked even when an earlier
  identical request failed temporarily.
- Untrusted-text markers do not eliminate prompt injection.
- The actual model providers must support the required
  structured output and tool-calling behaviour.
- Offline tests do not establish real-world effectiveness.

HeadlineGuard is an academic investigation and verification
prototype, not a financial advisory or trading system.

- Evidence relationship checks use text-based heuristics
  and may misinterpret negation, ambiguity or context.
- Independent review can reject otherwise plausible
  verdicts when source URLs are unavailable.
- Strict voting uncertainty handling may hold cases
  despite agreement between two available models.
- Single-model and three-model evaluation prompts
  should eventually share a common classifier.
- Resolver turn counts do not represent the complete
  number of model requests or total investigation cost.

## 21. Agent-Core Implementation Status

The agent-core work package includes:

1. Project skeleton.
2. Shared data models.
3. Environment configuration.
4. LLM client and retry handling.
5. JSON validation and fake model client.
6. Headline extraction.
7. Deterministic decision policy.
8. Dynamic agent resolver.
9. Execution budgets and reviewer-driven revisions.
10. Pipeline orchestration and CLI.
11. Offline integration and scenario tests.
12. Architecture and design documentation.

### Peer Review and Corrective Integration

Subsequent peer review identified opportunities to
strengthen the implementation.

The resulting corrections include:

- Company, ticker and exchange consistency validation.
- Individual sentiment vote validation.
- Evidence-backed entity relationship checks.
- Affirmative evidence requirements for unlisted
  verdicts.
- Separate tool-budget and turn-limit exhaustion
  tracking.
- Compatibility with the actual reviewer and voting
  interfaces.
- Single-model sentiment evaluation.
- Integration tests for the actual verification
  implementations.
- Regression tests for contradictory sentiment votes.
- End-to-end execution-exhaustion reporting.

The corrected components are synchronized through
development branches and remain subject to the
repository's peer-review and merge workflow.

The status of individual pull requests and production
dependencies must be checked against the repository before
claiming that the complete application is integrated.

No real-world accuracy or evaluation result is claimed
without an actual evaluation run.

The actual reviewer interface is:

```python
review_verdict(
    headline,
    verdict,
    tool_calls=None,
    settings=None,
    llm=None,
)
```

The pipeline provides the reviewer with successful
investigation observations rather than relying only
on abbreviated tool-result summaries.

Resolved and unlisted verdicts require successful tool
evidence and at least one nonblank evidence URL before
the reviewer can approve them.

A verdict without sufficient evidence can be rejected
before a reviewer model request is made.

Provider and structured-output failures inside the
reviewer are converted into failed Review objects.
