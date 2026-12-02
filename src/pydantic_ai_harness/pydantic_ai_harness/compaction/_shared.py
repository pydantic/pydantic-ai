"""Shared utilities for the compaction capabilities.

Token estimation, the `CompactionStrategy` protocol, tool-pair-safe cutoff logic, first-user
preservation, and in-place tool-result clearing -- anything used by more than one capability.
"""

from __future__ import annotations

import re
import string
from collections import deque
from collections.abc import Awaitable, Callable, Mapping, Sequence
from contextvars import ContextVar
from dataclasses import dataclass, replace
from json import dumps
from typing import (
    TYPE_CHECKING,
    Any,
    Literal,
    NamedTuple,
    Protocol,
    Self,
    TypeAlias,
    TypeGuard,
    assert_never,
    runtime_checkable,
)

from pydantic_ai._context_size import context_input_tokens, context_tokens
from pydantic_ai._instructions import instruction_window_start, is_loaded_block, window_boundary_index
from pydantic_ai._utils import is_str_dict
from pydantic_ai.exceptions import UserError
from pydantic_ai.messages import (
    CapabilityLoadDeltaPart,
    CapabilityPart,
    CompactionEndEvent,
    CompactionPart,
    CompactionReason,
    CompactionRecord,
    CompactionStartEvent,
    DataCapabilityPart,
    InstructionBaselinePart,
    InstructionDeltaPart,
    LoadCapabilityCallPart,
    ModelMessage,
    ModelRequest,
    ModelRequestPart,
    ModelResponse,
    ModelResponsePart,
    ModelSettingsDeltaPart,
    NativeToolCallPart,
    NativeToolReturnPart,
    RetryFeedbackPart,
    RetryPromptPart,  # pyright: ignore[reportDeprecated]  # TODO(v3): remove RetryPromptPart
    SpeechPart,
    SystemPromptPart,
    TextContent,
    TextPart,
    ThinkingPart,
    ToolAvailabilityDeltaPart,
    ToolCallPart,
    ToolReturnPart,
    UserContent,
    UserPromptPart,
    _post_compaction_window_start,  # pyright: ignore[reportPrivateUsage]
)
from pydantic_ai.models import AbstractModel, Model
from pydantic_ai.tools import AgentDepsT, RunContext
from pydantic_ai_harness._message_text import CHARS_PER_TOKEN, capability_part_text, tool_return_text, user_prompt_texts
from pydantic_ai_harness._provenance import harness_origin
from pydantic_ai_harness.compaction._context_window import DEFAULT_CONTEXT_WINDOW, resolve_context_window
from pydantic_ai_harness.compaction._pinning import is_pinned
from pydantic_ai_harness.compaction._receipts import (
    RECEIPT_EVENT_NAME,
    drain_receipts,
    is_receipt_part,
    open_receipt_scope,
    record_receipt,
    reset_receipt_scope,
)
from pydantic_ai_harness.file_system import READ_FILE_KIND

if TYPE_CHECKING:
    from opentelemetry.util.types import AttributeValue

    from pydantic_ai.models import ModelRequestContext, ModelRequestParameters
    from pydantic_ai.tools import ToolDefinition

# ---------------------------------------------------------------------------
# Token estimation
# ---------------------------------------------------------------------------

_COMPACTION_RECLAIM: ContextVar[tuple[str | None, int, int] | None] = ContextVar(
    'pydantic_ai_harness.compaction.reclaim', default=None
)
"""`(run_id, run_step, reclaimed)`: heuristic reclaim from compaction earlier in this request's hook chain.

Keyed by the request (`run_step` advances once per model request) rather than by request-context
identity: strategies return `replace()` copies of the context, so an identity key would have to be
re-attached at every hop, and a strategy that forgot would silently drop the correction.
"""


def _collect_message_text(messages: Sequence[ModelMessage]) -> list[str]:
    """Collect all text segments from a sequence of messages, excluding instructions."""
    return [segment for segments in _message_segments(messages) for segment in segments]


def _message_segments(messages: Sequence[ModelMessage]) -> list[list[str]]:
    """The text segments of each message, excluding instructions.

    Every part that carries text the provider is sent counts, including the ones a run only
    grows under load: a retry prompt, an extended-thinking block, the result of a
    provider-side tool. Leaving those out was tolerable while the budget was an absolute
    `max_tokens` the caller had calibrated against this same estimator; a fraction of the
    real window is only meaningful if the numerator measures the same request the
    denominator describes.

    `FilePart` is deliberately absent: its payload is binary, and counting its length as
    characters would be a number with no relation to what the provider bills.
    """
    # Core omits the changes from before the current instruction window, down to the part that opened it,
    # except a loaded capability's statements, which it keeps sending until a compaction ends the load.
    baseline_index = instruction_window_start(messages)
    loads_start = _post_compaction_window_start(messages)
    per_message: list[list[str]] = []
    for index, message in enumerate(messages):
        if isinstance(message, ModelRequest):
            per_message.append(_request_segments(message, index, baseline_index, loads_start))
        else:
            segments: list[str] = []
            for response_part in message.parts:
                segments.extend(_response_part_text(response_part))
            per_message.append(segments)
    return per_message


def _request_segments(
    message: ModelRequest, index: int, baseline_index: int, loads_start: tuple[int, int]
) -> list[str]:
    """The text segments of the request at *index*, without the instruction changes core omits."""
    opened_at = window_boundary_index(message) if index == baseline_index else -1
    segments: list[str] = []
    for part_index, request_part in enumerate(message.parts):
        if (
            isinstance(request_part, InstructionDeltaPart)
            and (index < baseline_index or part_index <= opened_at)
            and not (is_loaded_block(request_part.id) and (index, part_index) >= loads_start)
        ):
            continue
        segments.extend(_request_part_text(request_part))
    return segments


def _collect_text(messages: Sequence[ModelMessage]) -> list[str]:
    """Collect all text segments from a sequence of messages, instructions included."""
    segments = _collect_message_text(messages)
    segments.extend(_instructions_text(messages))
    return segments


def _request_part_text(part: ModelRequestPart) -> list[str]:
    """Text segments a single request part contributes to the token estimate."""
    match part:
        case UserPromptPart():
            return [''.join(user_prompt_texts(part))]
        case SystemPromptPart():
            return [part.content]
        case InstructionDeltaPart():
            return [part.render()]
        # Records what the request's instructions were made of, which are counted with the request.
        case InstructionBaselinePart():
            return []
        case ToolReturnPart():
            # Sent in full, a retried call's feedback included: a retry that answers a call travels as
            # that call's return. The tool-search and capability-load returns subclass `ToolReturnPart`,
            # so they arrive here too.
            return [tool_return_text(part)]
        case RetryFeedbackPart():
            # Retry feedback that answers no tool call. It is stored model-neutral and translated at
            # request time into a system prompt or a `<pyai:validation_errors>`-fenced user prompt, so it
            # occupies the window like the parts above. `model_response()` rather than
            # `str(part.content)`: the content is a list of `ErrorDetails` for a validation failure,
            # and this renders it the way the model sees it.
            return [part.model_response()]
        # TODO(v3): remove RetryPromptPart
        case RetryPromptPart():  # pyright: ignore[reportDeprecated]
            # The part the two above replaced. A stored history loads as one of them, but code that
            # builds one by hand and passes it as `message_history` still puts an instance here, and
            # this reads the history before the model translates it.
            return [str(part.content)]
        # Control bookkeeping rather than message text: it records which tools became available or capabilities were
        # loaded, and the schemas themselves travel in the request's tool definitions. Those schemas are not free -- this
        # estimator counts no tool definitions at all, so revealing tools mid-run costs context it does not see (tracked
        # separately); skipping the part is not a claim that the reveal was free.
        case ToolAvailabilityDeltaPart() | CapabilityLoadDeltaPart() | ModelSettingsDeltaPart():
            return []
        case CompactionPart():
            # A summary the application wrote, sent as text.
            return [part.content or '']
        case CapabilityPart():
            # A capability's record, rendered on the way to the model: its content fills the window. The frame's tags
            # and a kind's note aren't counted.
            return [capability_part_text(part)]
        case SpeechPart():
            # Count the transcript the provider bills against the window, not the binary audio.
            # Its own case keeps `case _` a real runtime branch.
            return [part.transcript or '']
        case _:  # pragma: no cover - reachable only on a pydantic-ai release newer than this one
            # A part type newer than this code: skip it, since this runs on every request.
            # `assert_never` under `TYPE_CHECKING` keeps the match exhaustive for pyright
            # without crashing at runtime on a newer pydantic-ai.
            if TYPE_CHECKING:
                assert_never(part)
            return []


def _response_part_text(part: ModelResponsePart) -> list[str]:
    """Text segments a single response part contributes to the token estimate."""
    if isinstance(part, TextPart):
        return [part.content]
    elif isinstance(part, ToolCallPart):
        return [part.tool_name, str(part.args)]
    elif isinstance(part, (ThinkingPart, CompactionPart)):
        # A redacted thinking block carries a signature and no text.
        return [part.content or '']
    elif isinstance(part, NativeToolCallPart):
        return [part.tool_name, str(part.args)]
    elif isinstance(part, NativeToolReturnPart):
        return [part.tool_name, part.model_response_str()]
    elif isinstance(part, SpeechPart):
        # `SpeechPart` is in both unions; a realtime assistant turn lands here. Count its
        # transcript for the same reason as on the request side.
        return [part.transcript or '']
    # Any other response part (e.g. `FilePart`) contributes no counted text, as before.
    return []


def _instructions_text(messages: Sequence[ModelMessage]) -> list[str]:
    """The instructions this history would be sent with, counted once.

    Every `ModelRequest` in a history carries the instructions in force when it was made, but
    a request sends one set. Summing them would multiply a system prompt by the number of
    turns, which is the opposite error from ignoring it. The most recent non-empty set is the
    one that goes, mirroring how a model synthesizes instructions from history.
    """
    for message in reversed(messages):
        if isinstance(message, ModelRequest) and message.instructions:
            return [message.instructions]
    return []


_LATIN_OR_CYRILLIC = re.compile(r'[\u00c0-\u024f\u0400-\u04ff]')
"""Accented Latin and Cyrillic letters, which tokenize denser than other non-ASCII text."""

_ASTRAL = re.compile(r'[\U00010000-\U0010ffff]')
"""Code points outside the BMP (emoji, CJK Extension B and later): about three tokens each."""

_ENCODED_RUN = re.compile(r'[A-Za-z0-9+/_-]{24,}={0,2}')
"""A base64 or base64url-like run, counted only when it mixes digits and both cases.

That rules out paths and identifiers, and leaves lowercase hex (hashes, UUIDs) at the prose rate.
"""


def _dense_surcharge(text: str) -> float:
    """Tokens *text* costs beyond `CHARS_PER_TOKEN`, for content that tokenizes denser than English prose.

    Rates are set at or above cl100k_base counts for Latin, Cyrillic, Greek, Arabic, CJK, base64 and
    JSON: an overcount compacts a little early, an undercount sends a request the provider rejects.
    cl100k_base spends more than the one-token rate on Hebrew and Thai (up to ~1.15 tokens per
    character), Indic scripts (1.3 to 1.5), Georgian, Armenian and Myanmar (~2) and Ethiopic (~2.3,
    on o200k_base too). o200k_base spends under 0.5 on most of these, so charging cl100k_base's rate
    would overcount newer tokenizers several times over; a `tokenizer` measures them exactly.

    - Accented Latin and Cyrillic cost 1.5 characters per token (Cyrillic measures ~2), code points
      outside the BMP three tokens each, and other non-ASCII characters a token each.
    - Encoded runs cost 1.25 characters per token (random base64 measures ~1.4).
    - Of the rest, the baseline covers a 12% share of JSON punctuation and an 8% share of digits, which
      prose and code stay under; each one beyond that costs ~1.25 and 0.5 tokens. Charging the surplus
      rather than switching on a density threshold means appended prose never lowers the estimate: the
      surplus shrinks by at most 0.14 tokens per added character, against the baseline's 0.25. Text
      under 32 characters skips this, so a reference like `See file 1a2b3c.` stays at the baseline.
    """
    baseline = 1 / CHARS_PER_TOKEN
    ascii_chars = len(text) if text.isascii() else len(text.encode('ascii', 'ignore'))
    non_ascii = len(text) - ascii_chars
    latin_or_cyrillic = len(text) - len(_LATIN_OR_CYRILLIC.sub('', text)) if non_ascii else 0
    astral = len(text) - len(_ASTRAL.sub('', text)) if non_ascii else 0
    runs = [
        run
        for run in _ENCODED_RUN.findall(text)
        if any(c.isdigit() for c in run) and any(c.isupper() for c in run) and any(c.islower() for c in run)
    ]
    encoded = sum(map(len, runs))
    surcharge = (
        latin_or_cyrillic * (1 / 1.5 - baseline)
        + astral * (3 - baseline)
        + (non_ascii - latin_or_cyrillic - astral) * (1 - baseline)
        + encoded * (1 / 1.25 - baseline)
    )
    if len(text) < 32:
        return surcharge
    plain = len(text) - encoded
    punctuation = sum(text.count(c) for c in '{}[],:"')
    digits = sum(text.count(c) - sum(run.count(c) for run in runs) for c in string.digits)
    return (
        surcharge
        + max(0, punctuation - 0.12 * plain) * (1.25 - baseline)
        + max(0, digits - 0.08 * plain) * (0.5 - baseline)
    )


def estimate_text_tokens(text: str, tokenizer: Callable[[str], int] | None = None) -> int:
    """Approximate the token count of a single string.

    Uses *tokenizer* when given, otherwise ~4 characters per token, priced up for non-ASCII
    scripts, base64-like runs and compact JSON (see the compaction docs' Triggers section).
    """
    return _count_segments([text], tokenizer)


def _count_segments(segments: Sequence[str], tokenizer: Callable[[str], int] | None) -> int:
    """Token count of text segments: per segment with *tokenizer* or the text estimate, truncated once over the sum."""
    if tokenizer is not None:
        return sum(tokenizer(s) for s in segments)
    return int(sum(len(s) / CHARS_PER_TOKEN + _dense_surcharge(s) for s in segments))


def estimate_token_count(
    messages: Sequence[ModelMessage],
    tokenizer: Callable[[str], int] | None = None,
) -> int:
    """Approximate token count for a sequence of messages.

    Args:
        messages: Messages to count tokens for.
        tokenizer: Optional callable that returns the token count for a string.
            When `None`, uses ~4 characters per token, priced up for non-ASCII scripts,
            base64-like runs and compact JSON (see the compaction docs' Triggers section).
    """
    return _count_segments(_collect_text(messages), tokenizer)


def estimate_context_tokens(
    messages: Sequence[ModelMessage],
    tokenizer: Callable[[str], int] | None = None,
    *,
    model_request_parameters: ModelRequestParameters | None = None,
) -> int:
    """Best-available token count for the request this history would produce.

    Anchors on the most recent `ModelResponse` carrying provider-reported usage: its
    `input_tokens` measured everything the provider was actually sent for that request --
    instructions, tool definitions, and every prior message -- and its `output_tokens` measured
    the response's own parts, so their sum is ground truth for the history up to and including
    that response. A response whose usage sums several model requests re-counts the context of each,
    so it anchors on the input tokens of the one that measures the context instead: the first
    request of a Google long decode, the last sampling pass of an Anthropic response that reported
    its passes. Only the messages after the anchor are estimated with *tokenizer* or ~4
    characters per token, priced up for non-ASCII scripts, base64-like runs and compact JSON,
    without re-counting instructions, which the anchor already covers; when the instructions
    changed since the anchor, the estimate swaps the old set for the new one rather than adding
    the new set on top. Tool schemas named by availability deltas after the anchor are estimated
    from the pending request parameters. The tool definitions the heuristic cannot see, and the
    exact count of token-dense content before the anchor, are both inside the provider's number.

    Without provider usage, the history's message text falls back to `estimate_token_count`,
    while schemas named by availability deltas are still estimated from the pending request
    parameters.

    A history rewritten *after* the anchor's request went out (a compaction strategy editing
    older messages mid-cycle) is overestimated, because the anchor still describes the
    pre-rewrite request; the next real response re-anchors it. `TieredCompaction` compensates
    inside its escalation loop by subtracting each tier's estimated reclaim from its anchored
    baseline. Compacting slightly early is the cheap failure mode; the heuristic's multi-x
    underestimate on dense content, which lets the history blow the context window, is the
    expensive one.
    """
    if anchor := _latest_usage_anchor(messages):
        index, message = anchor
        anchored = context_tokens(message)
        segments = [
            *_collect_message_text(messages[index + 1 :]),
            *_revealed_tool_schema_text(messages[index + 1 :], model_request_parameters),
        ]
        # The anchor paid for the instructions in force when its request was made. When the
        # latest instructions differ (dynamic instructions such as a clock, or a persisted
        # history resumed under a new prompt), the next request sends the new set *instead of*
        # the old one: swap one estimate for the other. Adding the new set on top would count
        # the instructions twice, and when unchanged neither needs counting.
        current_instructions = _instructions_text(messages)
        anchored_instructions = _instructions_text(messages[: index + 1])
        if current_instructions != anchored_instructions:
            anchored += _count_segments(current_instructions, tokenizer)
            anchored -= _count_segments(anchored_instructions, tokenizer)
        return max(anchored + _count_segments(segments, tokenizer), 0)
    return _count_segments(
        [*_collect_text(messages), *_revealed_tool_schema_text(messages, model_request_parameters)], tokenizer
    )


def estimate_message_tokens(
    messages: Sequence[ModelMessage],
    tokenizer: Callable[[str], int] | None = None,
) -> list[int]:
    """Tokens each message adds to a request, measured with provider-reported usage where the history has it.

    The text estimate (`tokenizer`, or ~4 characters per token priced up for dense text) misses
    what a provider counts but does not return as text, such as thinking kept as an empty part
    with a signature, and only approximates token-dense content. Usage measures both. A response
    counts at least its `output_tokens`. Between two responses that carry usage, the later
    `input_tokens` minus the earlier one is exactly what the earlier response and the requests
    after it added, so those messages share that difference in proportion to their estimates.
    Where the history did not grow between two such responses, as across a compaction, the
    difference measures nothing and the estimates stand; so do messages before the first such
    response and after the last. A response
    whose usage sums several model requests enters the difference with its input tokens as
    `context_input_tokens` reads them, since its summed `input_tokens` re-count each request's context.
    An Anthropic last pass also read that response's own earlier passes, so the difference credits
    them to the messages before it, which the response then counts again: the tail measures high.

    Instructions are left out: they are sent with every request, not carried by any one message.
    """
    counts = [
        max(
            _count_segments(segments, tokenizer),
            message.usage.output_tokens if isinstance(message, ModelResponse) else 0,
        )
        for message, segments in zip(messages, _message_segments(messages))
    ]
    anchors = [index for index, message in enumerate(messages) if _reported_input_tokens(message)]
    for start, end in zip(anchors, anchors[1:]):
        span = _reported_input_tokens(messages[end]) - _reported_input_tokens(messages[start])
        if span <= 0:
            continue
        estimated = max(sum(counts[start:end]), 1)
        shares = [count * span // estimated for count in counts[start:end]]
        shares[0] += span - sum(shares)
        counts[start:end] = shares
    return counts


def _reported_input_tokens(message: ModelMessage) -> int:
    """The provider-reported input tokens of a response, or 0 for a request or a response without usage.

    For a response whose usage sums several model requests, as `context_input_tokens` reads it.
    """
    return context_input_tokens(message) if isinstance(message, ModelResponse) else 0


def _has_reported_usage(messages: Sequence[ModelMessage]) -> bool:
    """Whether any response carries provider-reported input or output tokens."""
    return any(
        isinstance(message, ModelResponse) and (message.usage.input_tokens or message.usage.output_tokens)
        for message in messages
    )


def has_context_usage_anchor(messages: Sequence[ModelMessage]) -> bool:
    """Return whether `estimate_context_tokens` uses provider-reported usage for *messages*."""
    return _latest_usage_anchor(messages) is not None


def _latest_usage_anchor(messages: Sequence[ModelMessage]) -> tuple[int, ModelResponse] | None:
    """Return the most recent response with provider-reported input usage."""
    for index in range(len(messages) - 1, -1, -1):
        message = messages[index]
        if isinstance(message, ModelResponse) and message.usage.input_tokens:
            return index, message
    return None


def _revealed_tool_names(messages: Sequence[ModelMessage]) -> set[str]:
    """Return tool names recorded as newly available in *messages*."""
    return {
        tool_name
        for message in messages
        if isinstance(message, ModelRequest)
        for part in message.parts
        if isinstance(part, ToolAvailabilityDeltaPart)
        for tool_name in part.tools_added
    }


def _revealed_tool_schema_text(
    messages: Sequence[ModelMessage], model_request_parameters: ModelRequestParameters | None
) -> list[str]:
    """Return schemas added to the request by availability deltas in *messages*."""
    if model_request_parameters is None:
        return []
    return [
        _tool_schema_text(tool)
        for tool_name in _revealed_tool_names(messages)
        if (tool := model_request_parameters.tool_defs.get(tool_name)) is not None
    ]


def _tool_schema_text(tool: ToolDefinition) -> str:
    """Return the model-visible text fields of a tool definition for local estimation."""
    return ''.join((tool.name, tool.description or '', dumps(tool.parameters_json_schema, sort_keys=True)))


def reset_compaction_reclaim() -> None:
    """Start a run without corrections inherited from a previous invocation."""
    _COMPACTION_RECLAIM.set(None)


def record_compaction_reclaim(ctx: RunContext[AgentDepsT], before: int, after: int) -> None:
    """Record a conservative correction for a later usage reporter in this hook chain."""
    previous = _COMPACTION_RECLAIM.get()
    reclaimed = max(before - after, 0)
    if previous is not None and previous[:2] == (ctx.run_id, ctx.run_step):
        reclaimed += previous[2]
    _COMPACTION_RECLAIM.set((ctx.run_id, ctx.run_step, reclaimed))


def get_compaction_reclaim(ctx: RunContext[AgentDepsT]) -> int:
    """Return the reclaim recorded for this request, or 0 for one left over from another."""
    previous = _COMPACTION_RECLAIM.get()
    if previous is None or previous[:2] != (ctx.run_id, ctx.run_step):
        return 0
    return previous[2]


def exceeds(
    messages: Sequence[ModelMessage],
    max_messages: int | None,
    max_tokens: int | None,
    tokenizer: Callable[[str], int] | None,
    *,
    model_request_parameters: ModelRequestParameters | None = None,
) -> bool:
    """Return True if *messages* exceeds either configured size threshold."""
    if max_messages is not None and len(messages) > max_messages:
        return True
    if (
        max_tokens is not None
        and estimate_context_tokens(messages, tokenizer, model_request_parameters=model_request_parameters) > max_tokens
    ):
        return True
    return False


# ---------------------------------------------------------------------------
# Token triggers
# ---------------------------------------------------------------------------


def require_trigger(
    strategy: str, max_messages: int | None, max_tokens: int | None, max_fraction: float | None
) -> None:
    """Reject *strategy* registered on an agent without a trigger, where its request hook would never compact."""
    if max_messages is None and max_tokens is None and max_fraction is None:
        raise UserError(
            f'`{strategy}` registered as a capability needs one of max_messages, max_tokens, or max_fraction. '
            'Without a trigger it only runs when its `compact` is called, as a `TieredCompaction` tier does.'
        )


def validate_token_trigger(
    max_tokens: int | None,
    max_fraction: float | None,
    fallback_context_window: int = DEFAULT_CONTEXT_WINDOW,
    context_window: int | None = None,
    *,
    tokens_name: str = 'max_tokens',
    fraction_name: str = 'max_fraction',
) -> None:
    """Validate the absolute/relative token trigger a strategy was configured with.

    The two triggers are mutually exclusive: a strategy that took both would have to pick one
    and discard the other, and the caller could not tell which budget was in force. The names
    are parameterized so `TieredCompaction`'s `target_*` pair reports its own field names.
    """
    if max_tokens is not None and max_fraction is not None:
        raise ValueError(f'Set at most one of {tokens_name} or {fraction_name}.')
    if max_tokens is not None and max_tokens < 1:
        raise ValueError(f'{tokens_name} must be positive.')
    if max_fraction is not None and not 0 < max_fraction <= 1:
        raise ValueError(f'{fraction_name} must be greater than 0 and at most 1.')
    if fallback_context_window < 1:
        raise ValueError('fallback_context_window must be positive.')
    if context_window is not None and context_window < 1:
        raise ValueError('context_window must be positive.')


def context_for_request(
    ctx: RunContext[AgentDepsT],
    request_context: ModelRequestContext,
) -> RunContext[AgentDepsT]:
    """The run context as it applies to *this* request.

    A capability may replace `ModelRequestContext.model` before the request leaves, so a
    strategy driven from `before_model_request` has to see the model the request is going to
    rather than the one the run started with. Everything a strategy reads off the context
    follows: the window a fraction resolves against, the model a summarizing tier calls, and
    the same for a `TieredCompaction` nested inside another one.

    Returns `ctx` itself when no capability replaced the model, which is the common case.
    """
    if request_context.model is ctx.model:
        return ctx
    return replace(ctx, model=request_context.model)


def is_realtime_model(model: AbstractModel | str) -> bool:
    """Whether *model* is a realtime model: an `AbstractModel` that is not a request-response `Model`.

    A realtime model has no request-response context-window/token semantics, so the token
    triggers skip it. Written as a boolean check (rather than an inline `isinstance`) so callers
    keep the `AbstractModel | str` type -- narrowing against the un-parameterized generic `Model`
    would otherwise widen the value to `Model[Unknown]`. #585
    """
    return isinstance(model, AbstractModel) and not isinstance(model, Model)


def resolve_token_trigger(
    max_tokens: int | None,
    max_fraction: float | None,
    model: AbstractModel | str,
    fallback_context_window: int = DEFAULT_CONTEXT_WINDOW,
    context_window: int | None = None,
) -> int | None:
    """Absolute token trigger for this request, or `None` when no token trigger is configured.

    `max_fraction` is resolved against the model's real context window, so one configuration
    behaves correctly on a 128K model and on a 1M one. When the window cannot be resolved
    `fallback_context_window` stands in; it defaults to the conservative
    `DEFAULT_CONTEXT_WINDOW`, because compacting earlier than necessary costs a summary while
    overestimating costs the whole request.

    `context_window` overrides resolution entirely. The registry can be confidently wrong --
    it records the maximum a model can be made to accept, which for a beta-gated or
    tier-gated window is not what an ordinary request gets, and a self-hosted endpoint
    reports an id whose registry entry describes someone else's deployment. `fallback_*`
    cannot cover those: it only applies when resolution *fails*, and here it succeeds.

    Pass the model the request will actually be sent to. A capability may replace
    `ModelRequestContext.model` before the request leaves, so the run's model and the request's
    model are not always the same one.

    `RunContext.model` is typed as the wider `AbstractModel`, but a realtime session never
    compacts: its message history can't be modified mid-run, so the compaction hooks that call
    this never fire, and `model` is a request-response `Model` at runtime. The realtime guard
    below only keeps that wider type sound -- it returns `None`. #585
    """
    if is_realtime_model(model):
        # Unreachable at runtime (a realtime session doesn't compact, see above); the guard exists
        # only because `RunContext.model` is now the wider `AbstractModel`. #585
        return None
    if max_tokens is not None:
        return max_tokens
    if max_fraction is None:
        return None
    if context_window is None:
        context_window = resolve_context_window(model)
    return max(1, int((context_window if context_window is not None else fallback_context_window) * max_fraction))


# ---------------------------------------------------------------------------
# Tracing
# ---------------------------------------------------------------------------

BackgroundOutcome: TypeAlias = Literal['used', 'stale', 'failed']
"""What became of a background compaction when the chain was due: recorded on the `compact_messages` span."""

_SPAN_NAME = 'compact_messages'
"""Static, low-cardinality span name emitted whenever a strategy compacts. The strategy name
goes in the `compaction.strategy` attribute rather than the span name to keep cardinality low."""


_pending_span_attributes: ContextVar[dict[str, AttributeValue] | None] = ContextVar(
    'pydantic_ai_harness.compaction.pending_span_attributes', default=None
)
"""Attributes a strategy records during `compact_with_span`'s compaction, set on the span it emits."""


def record_span_attributes(attributes: Mapping[str, AttributeValue]) -> None:
    """Record *attributes* for the enclosing `compact_with_span`'s span; a no-op outside one."""
    pending = _pending_span_attributes.get()
    if pending is not None:
        pending.update(attributes)


def _history_changed(before: list[ModelMessage], after: list[ModelMessage]) -> bool:
    """Return True if *after* differs from *before*.

    The same list object, or an equal-length list that compares equal element-wise, counts as
    unchanged; anything else is a change.
    """
    # `!=` short-circuits on identity element-wise, so this also covers `before is after`; an
    # unequal length already implies an unequal list, so a separate length check is redundant.
    return before != after


async def compact_with_span(
    ctx: RunContext[AgentDepsT],
    *,
    strategy: str,
    messages: list[ModelMessage],
    compact: Callable[[], Awaitable[list[ModelMessage]]],
    tokenizer: Callable[[str], int] | None = None,
    reason: CompactionReason | None = 'threshold',
    focus: str | None = None,
    on_cancel: Callable[[str | None], None] | None = None,
    background: BackgroundOutcome | None = None,
) -> list[ModelMessage]:
    """Run *compact* between core's compaction events, and emit a `compact_messages` span when it changes the history.

    *compact* runs before the span so a no-op compaction (a trigger fired but the history is
    returned unchanged) emits nothing. The span is started on `ctx.tracer`, which is a no-op
    tracer unless core's instrumentation is active, so this adds no overhead to a
    non-instrumented run; the before/after attributes are only computed when the span records.

    This is the one place a strategy's compaction emits `CompactionStartEvent` and
    `CompactionEndEvent` (see `_CompactionEvents`). A composing strategy runs its tiers or
    candidates through their `compact`, not through this, so a composed compaction emits one pair.

    Args:
        ctx: Run context whose `tracer` the span is started on and whose run the events go to.
        strategy: Strategy identifier recorded in the `compaction.strategy` attribute and as the
            handler of the end event's record.
        messages: The pre-compaction messages, measured for the `*_before` attributes.
        compact: Zero-argument async callable returning the compacted message list.
        tokenizer: Optional tokenizer for the `compaction.tokens_*` estimates. When `None`,
            uses the same text estimate as `estimate_token_count`.
        reason: Why the history is compacted, reported on the events; `'model_requested'` is also
            recorded as `compaction.model_requested`. `None` emits no events, for a compaction
            outside an agent run, which has no event stream to dispatch them on.
        focus: What the compaction should keep, reported on the start event.
        on_cancel: Called with the listener's `cancel_reason` when a listener cancelled the attempt,
            which then neither compacts nor records a span.
        background: What became of a background compaction, recorded as `compaction.background`
            when there was one.
    """
    # Snapshotted so a strategy that edits `messages` in place is still measured against what it was given.
    before = list(messages)
    events = _CompactionEvents(ctx=ctx, strategy=strategy, reason=reason, focus=focus, messages=before)
    if (cancelled := await events.start()) is not None:
        if on_cancel is not None:
            on_cancel(cancelled.cancel_reason)
        return messages
    token = open_receipt_scope()
    recorded_attributes: dict[str, AttributeValue] = {}
    attributes_token = _pending_span_attributes.set(recorded_attributes)
    try:
        compacted = await compact()
        receipts = drain_receipts()
    finally:
        _pending_span_attributes.reset(attributes_token)
        reset_receipt_scope(token)
    if not _history_changed(before, compacted):
        return messages
    await events.end(compacted)
    with ctx.tracer.start_as_current_span(_SPAN_NAME) as span:
        if span.is_recording():
            span.set_attributes(
                {
                    # GenAI semconv flag; the convention says set `true` only, never `false`.
                    'gen_ai.conversation.compacted': True,
                    'compaction.strategy': strategy,
                    'compaction.messages_before': len(before),
                    'compaction.messages_after': len(compacted),
                    'compaction.tokens_before': estimate_token_count(before, tokenizer),
                    'compaction.tokens_after': estimate_token_count(compacted, tokenizer),
                }
            )
            if reason == 'model_requested':
                span.set_attribute('compaction.model_requested', True)
            if background is not None:
                span.set_attribute('compaction.background', background)
            span.set_attributes(recorded_attributes)
            for receipt in receipts:
                attributes = {
                    'compaction.receipt.strategy': receipt.strategy,
                    'compaction.receipt.messages_dropped': receipt.dropped_messages,
                    'compaction.receipt.tokens_dropped': receipt.dropped_tokens,
                    'compaction.receipt.by': receipt.by,
                }
                if receipt.handle is not None:
                    attributes['compaction.receipt.handle'] = receipt.handle
                span.add_event(RECEIPT_EVENT_NAME, attributes)
    return compacted


@dataclass(kw_only=True)
class _CompactionEvents:
    """Core's `CompactionStartEvent` and `CompactionEndEvent` for one strategy compaction.

    Core emits these from its own compaction step, for the `compact_history` hooks. Harness strategies
    compact in `before_model_request` instead, so they emit the same events here, with the fields core
    sets, through the private `RunContext._publish_event` core uses: the public `RunContext.emit`
    takes only `CustomEvent`s and `CapabilityEvent`s. Ruling 203 (A2) moves the strategies onto
    `compact_history`, where core emits these by construction; this goes away then.
    """

    ctx: RunContext[Any]
    strategy: str
    reason: CompactionReason | None
    focus: str | None
    messages: list[ModelMessage]

    @property
    def _emits(self) -> bool:
        # `None` is a compaction outside an agent run (`compact_now`), and a context without an event
        # buffer is one a strategy is driven with directly: neither has a stream to dispatch on.
        return self.reason is not None and self.ctx._event_stream_buffer is not None  # pyright: ignore[reportPrivateUsage]

    async def start(self) -> CompactionStartEvent | None:
        """Emit the start event, dispatched immediately; the event when a listener cancelled it."""
        if not self._emits:
            return None
        assert self.reason is not None
        model = self.ctx.model
        event = CompactionStartEvent(
            reason=self.reason,
            focus=self.focus,
            model_name=model.model_name,
            provider_name=model.system,
            messages_before=len(self.messages),
            tokens_before=_latest_context_tokens(self.messages),
        )
        await self.ctx._publish_event(event)  # pyright: ignore[reportPrivateUsage]
        return event if event.cancelled else None

    async def end(self, compacted: list[ModelMessage]) -> None:
        """Emit the end event, when *compacted* holds a new `CompactionPart` for its record.

        A `CompactionRecord` is located by its part, so a strategy that only drops or blanks
        messages has none to report: it emits a start event and no end event, until ruling 203 (A2)
        gives it a part.
        """
        if not self._emits:
            return
        assert self.reason is not None
        position = _new_compaction_part(self.messages, compacted)
        if position is None:
            return
        message_index, part_index, part = position
        model = self.ctx.model
        record = CompactionRecord(
            part=part,
            handler=self.strategy,
            reason=self.reason,
            model_name=model.model_name,
            provider_name=model.system,
            messages_before=len(self.messages),
            messages_after=len(compacted),
            kept_from=_kept_from(compacted, message_index, self.messages),
            part_message_index=message_index,
            part_index=part_index,
            replaced=self.messages,
        )
        event = CompactionEndEvent(record=record, tokens_before=_latest_context_tokens(self.messages))
        await self.ctx._publish_event(event)  # pyright: ignore[reportPrivateUsage]


def _latest_context_tokens(messages: Sequence[ModelMessage]) -> int | None:
    """The context size the latest response in *messages* reported, or `None` without one, as core reports it."""
    latest = next((message for message in reversed(messages) if isinstance(message, ModelResponse)), None)
    return (context_tokens(latest) or None) if latest is not None else None


def _new_compaction_part(
    before: Sequence[ModelMessage], compacted: Sequence[ModelMessage]
) -> tuple[int, int, CompactionPart] | None:
    """The position of the last `CompactionPart` in *compacted* that *before* doesn't hold, if any."""
    existing = [part for message in before for part in message.parts if isinstance(part, CompactionPart)]
    for message_index in range(len(compacted) - 1, -1, -1):
        parts = compacted[message_index].parts
        for part_index in range(len(parts) - 1, -1, -1):
            part = parts[part_index]
            if isinstance(part, CompactionPart) and part not in existing:
                return message_index, part_index, part
    return None


def _kept_from(compacted: Sequence[ModelMessage], holder: int, before: Sequence[ModelMessage]) -> int:
    """Where the longest tail of *compacted* after the summary's message that *before* ends with starts, as core computes it."""
    kept_from = len(compacted)
    while (
        kept_from > holder + 1
        and (kept := len(compacted) - kept_from) < len(before)
        and compacted[kept_from - 1] == before[len(before) - kept - 1]
    ):
        kept_from -= 1
    return kept_from


def record_failed_compaction(
    ctx: RunContext[AgentDepsT],
    *,
    strategy: str,
    skipped: str,
    error: Exception,
    messages: list[ModelMessage],
    tokenizer: Callable[[str], int] | None = None,
) -> None:
    """Emit a `compact_messages` span recording a compaction attempt that raised *error* and was skipped."""
    with ctx.tracer.start_as_current_span(_SPAN_NAME) as span:
        span.set_attributes(
            {
                'compaction.strategy': strategy,
                'compaction.skipped': skipped,
                'error.type': f'{type(error).__module__}.{type(error).__qualname__}',
                'compaction.messages_before': len(messages),
                'compaction.tokens_before': estimate_token_count(messages, tokenizer),
            }
        )


async def compact_if_smaller(
    ctx: RunContext[AgentDepsT],
    *,
    strategy: str,
    messages: list[ModelMessage],
    compact: Callable[[], Awaitable[list[ModelMessage]]],
    tokenizer: Callable[[str], int] | None = None,
    skip_on: tuple[type[Exception], ...] = (),
) -> list[ModelMessage] | None:
    """Run *compact*, and return `None` when its result is not estimated smaller than *messages*.

    Automatic compaction runs to make the request smaller, so a result that isn't is rejected: the
    receipts the attempt recorded are discarded with it, and a `compact_messages` span with
    `compaction.skipped='not_smaller'` records the attempt's estimated size. A result that is smaller,
    or the unchanged history, is returned, and its receipts reach the enclosing `compact_with_span`.

    An exception in *skip_on* rejects the attempt the same way, recorded as
    `compaction.skipped='summary_failed'` with its `error.type`.
    """
    token = open_receipt_scope()
    try:
        compacted = await compact()
        receipts = drain_receipts()
    except skip_on as error:
        with ctx.tracer.start_as_current_span(_SPAN_NAME) as span:
            span.set_attributes(
                {
                    'compaction.strategy': strategy,
                    'compaction.skipped': 'summary_failed',
                    'error.type': f'{type(error).__module__}.{type(error).__qualname__}',
                    'compaction.messages_before': len(messages),
                    'compaction.tokens_before': estimate_token_count(messages, tokenizer),
                }
            )
        return None
    finally:
        reset_receipt_scope(token)
    if _history_changed(messages, compacted):
        tokens_before = estimate_token_count(messages, tokenizer)
        tokens_after = estimate_token_count(compacted, tokenizer)
        if tokens_after >= tokens_before:
            with ctx.tracer.start_as_current_span(_SPAN_NAME) as span:
                span.set_attributes(
                    {
                        'compaction.strategy': strategy,
                        'compaction.skipped': 'not_smaller',
                        'compaction.messages_before': len(messages),
                        'compaction.messages_after': len(compacted),
                        'compaction.tokens_before': tokens_before,
                        'compaction.tokens_after': tokens_after,
                    }
                )
            return None
    for receipt in receipts:
        record_receipt(receipt)
    return compacted


# ---------------------------------------------------------------------------
# Compaction strategy protocol
# ---------------------------------------------------------------------------


@runtime_checkable
class SupportsFocus(Protocol):
    """A strategy whose output can be steered toward a topic.

    Only a strategy that *writes* something -- a summary -- can be focused. One that drops or
    blanks content by rule has nothing to steer, so `compact_now` passes a focus it cannot
    honour over rather than rejecting it. A composing strategy is focusable when any strategy
    it wraps is, so the hint reaches the tier that writes the prose.
    """

    def with_focus(self, focus: str) -> Self:
        """Return a copy of this strategy that prioritizes `focus`."""
        ...  # pragma: no cover


class CompactionStrategy(Protocol[AgentDepsT]):
    """A history transform that can be used standalone or as a `TieredCompaction` tier.

    `compact` applies the transform *unconditionally* (the trigger check lives in the
    capability's `before_model_request`).  A strategy that composes others may define its own
    stop condition instead -- `TieredCompaction` escalates only until the history fits its
    target.  Implementations must preserve tool-call / tool-return pairing.

    A strategy may declare a `strategy_id` class attribute: the stable identifier the
    `compaction.strategy` span attribute, receipts and the `CompactionEndEvent` record's `handler`
    carry. Without one, the snake-cased class name (minus a `Compaction` suffix) is used, which
    changes if the class is renamed -- declare an explicit id for anything consumers persist
    or branch on.
    """

    async def compact(
        self,
        messages: list[ModelMessage],
        ctx: RunContext[AgentDepsT],
    ) -> list[ModelMessage]: ...  # pragma: no cover


def strategy_id(strategy: object) -> str:
    """The stable identifier *strategy*'s span attributes, receipts and compaction records carry."""
    declared = getattr(strategy, 'strategy_id', None)
    if isinstance(declared, str) and declared:
        return declared
    name = type(strategy).__name__.removesuffix('Compaction') or type(strategy).__name__
    return ''.join(f'_{c.lower()}' if c.isupper() else c for c in name).lstrip('_')


# ---------------------------------------------------------------------------
# Safe cutoff logic -- preserves tool-call / tool-return pairs
# ---------------------------------------------------------------------------

_TOOL_PAIR_SEARCH_RANGE = 5
"""Number of messages to search around a cutoff point for tool-call pairs."""


def _is_tool_reply(
    part: ModelRequestPart,
) -> TypeGuard[ToolReturnPart | RetryPromptPart]:  # pyright: ignore[reportDeprecated]
    """Whether *part* answers a tool call, so it is sent paired with that call."""
    # TODO(v3): remove RetryPromptPart; a caller-passed history can still hold one
    return isinstance(part, ToolReturnPart) or (
        isinstance(part, RetryPromptPart)  # pyright: ignore[reportDeprecated]
        and part.tool_name is not None
    )


def _is_safe_cutoff(
    messages: list[ModelMessage],
    cutoff: int,
    search_range: int = _TOOL_PAIR_SEARCH_RANGE,
) -> bool:
    """Return True if cutting at *cutoff* does not orphan any tool-call pair.

    A tool-call pair is a `ToolCallPart` in a `ModelResponse` together with
    the corresponding `ToolReturnPart` (a retried call's included), or a legacy
    `RetryPromptPart` that rejected it, in a subsequent `ModelRequest`.  Both
    sides must end up on the same side of the cut.
    """
    if cutoff >= len(messages):
        return True

    start = max(0, cutoff - search_range)
    end = min(len(messages), cutoff + search_range)

    for i in range(start, end):
        # Empty for a request, whose parts are never calls.
        call_ids = {
            part.tool_call_id for part in messages[i].parts if isinstance(part, ToolCallPart) and part.tool_call_id
        }
        if not call_ids:
            continue

        for j in range(i + 1, len(messages)):
            if _replies_to(messages[j], call_ids) and (i < cutoff) != (j < cutoff):
                return False

    return True


def _replies_to(message: ModelMessage, call_ids: set[str]) -> bool:
    """Whether *message* is a request holding a reply to one of *call_ids*."""
    return isinstance(message, ModelRequest) and any(
        _is_tool_reply(part) and part.tool_call_id in call_ids for part in message.parts
    )


def find_safe_cutoff(messages: list[ModelMessage], keep: int) -> int:
    """Find a cutoff index that keeps *keep* tail messages without splitting tool pairs.

    The newest message is always kept, since in a run it is the request being answered, so a
    *keep* of 0 keeps one. Returns 0 if trimming is unnecessary (no more messages than *keep*).
    The tail also reaches back to the latest response when it names a workspace, as the next run
    finds its workspace there.
    """
    keep = max(keep, 1)
    if len(messages) <= keep:
        return 0

    target = _keeping_workspace(messages, len(messages) - keep)
    for index in range(target, -1, -1):
        if _is_safe_cutoff(messages, index):
            return index
    return 0  # pragma: no cover


def _keeping_workspace(messages: list[ModelMessage], cutoff: int) -> int:
    """*cutoff*, moved back so the kept tail holds the latest response when it names a workspace.

    The next run finds its workspace from that response's `workspace_ref`, so a tail of requests alone, such as
    a large user turn after it, would move the conversation out of its workspace. The response is kept whatever
    its size, and for a local workspace too: running in the wrong workspace is worse than a larger history.
    """
    for index in range(len(messages) - 1, -1, -1):
        message = messages[index]
        if isinstance(message, ModelResponse):
            return index if index < cutoff and message.workspace_ref is not None else cutoff
    return cutoff


def _include_tool_dependencies(messages: list[ModelMessage], cutoff: int) -> int:
    """Expand a suffix to include all original tool calls required by its results."""
    dependencies = _tool_dependencies(messages)
    # Dependencies only point backward, so one reverse pass also covers transitive pairs.
    for index in range(len(messages) - 1, -1, -1):
        if index < cutoff:
            break
        cutoff = min(cutoff, dependencies[index])
    return cutoff


def tool_pair_boundaries(messages: Sequence[ModelMessage]) -> list[int]:
    """The indices, ascending and ending with `len(messages)`, at which *messages* can be split in two.

    A split at one of them leaves every tool call on the same side as its replies.
    """
    dependencies = _tool_dependencies(messages)
    boundaries = [len(messages)]
    earliest = len(messages)
    for index in range(len(messages) - 1, 0, -1):
        earliest = min(earliest, dependencies[index])
        if earliest >= index:
            boundaries.append(index)
    return boundaries[::-1]


def _tool_dependencies(messages: Sequence[ModelMessage]) -> list[int]:
    """For each message, the index of the earliest message it must stay with: the call a reply in it answers."""
    calls: dict[str, int] = {}
    dependencies: list[int] = []
    for index, message in enumerate(messages):
        if isinstance(message, ModelResponse):
            # Providers can reuse an ID in later turns; match the nearest prior call.
            calls.update(
                {
                    part.tool_call_id: index
                    for part in message.parts
                    if isinstance(part, ToolCallPart) and part.tool_call_id
                }
            )
            dependencies.append(index)
        else:
            dependencies.append(
                min([index, *(calls.get(part.tool_call_id, index) for part in message.parts if _is_tool_reply(part))])
            )
    return dependencies


def find_token_cutoff(
    messages: list[ModelMessage],
    target_tokens: int,
    tokenizer: Callable[[str], int] | None = None,
) -> int:
    """Find the shortest original suffix meeting *target_tokens*, including tool dependencies.

    A history with provider-reported usage is measured with `estimate_message_tokens`, so the
    suffix holds *target_tokens* as the provider counts them; one without falls back to the text
    estimate. Attached instructions do not count toward this message-content floor. A zero
    target retains the legacy behavior below. Either way the suffix also reaches back to the latest
    response when it names a workspace, as the next run finds its workspace there.
    """
    if _has_reported_usage(messages):
        counts = estimate_message_tokens(messages, tokenizer)

        def tail_tokens(start: int) -> int:
            return sum(counts[start:])
    elif target_tokens > 0:

        def tail_tokens(start: int) -> int:
            return _count_segments(_collect_message_text(messages[start:]), tokenizer)
    else:

        def tail_tokens(start: int) -> int:
            return estimate_token_count(messages[start:], tokenizer)

    if target_tokens > 0:
        lo, hi = 0, len(messages)
        while lo < hi:
            mid = (lo + hi) // 2
            if tail_tokens(mid) >= target_tokens:
                lo = mid + 1
            else:
                hi = mid
        return _include_tool_dependencies(messages, _keeping_workspace(messages, max(0, lo - 1)))
    return _legacy_token_cutoff(messages, target_tokens, tail_tokens)


def _legacy_token_cutoff(messages: list[ModelMessage], target_tokens: int, tail_tokens: Callable[[int], int]) -> int:
    """The cutoff `find_token_cutoff` returns for a target of 0 or less, walked back to a safe point."""
    if not messages or tail_tokens(0) <= target_tokens:
        return 0

    lo, hi = 0, len(messages)
    candidate = len(messages)

    while lo < hi:
        mid = (lo + hi) // 2
        if tail_tokens(mid) <= target_tokens:
            candidate = mid
            hi = mid
        else:
            lo = mid + 1

    if candidate >= len(messages):
        candidate = max(0, len(messages) - 1)

    # Walk backward to a safe point.
    for index in range(_keeping_workspace(messages, candidate), -1, -1):
        if _is_safe_cutoff(messages, index):
            return index
    return 0  # pragma: no cover


# ---------------------------------------------------------------------------
# First user message preservation
# ---------------------------------------------------------------------------


_LEGACY_MEMORY_MARKER = 'pydantic-ai-harness.memory.v1'
"""The plain-string metadata older `Memory` releases put on a snapshot, alone or followed by `:<scope hash>`."""


def harness_data_origin(part: UserPromptPart) -> str | None:
    """The `origin` of user-channel content a harness capability added, or `None` for anything else.

    A part counts when its first item is a `TextContent` whose metadata names a harness origin: that tag
    marks the whole part, as a `BackgroundTools` result marks the files and text that follow it. A part
    that only mentions such content later, after what the user wrote, is never relabeled.
    """
    # TODO: switch to the core provenance field once it exists.
    match part.content:
        case [TextContent(metadata=metadata), *_] if (origin := harness_origin(metadata)) is not None:
            return origin
        case [item, *_] if _is_legacy_memory(item):
            return _LEGACY_MEMORY_MARKER
        case _:
            return None


def _is_legacy_memory(item: UserContent) -> bool:
    return isinstance(item, TextContent) and (
        item.metadata == _LEGACY_MEMORY_MARKER
        or (isinstance(item.metadata, str) and item.metadata.startswith(f'{_LEGACY_MEMORY_MARKER}:'))
    )


def split_legacy_memory(messages: list[ModelMessage]) -> list[ModelMessage]:
    """Give each legacy `Memory` snapshot that shares a user prompt part with other content a part of its own.

    Older `Memory` releases could add their snapshot to the user's own prompt part, so it sits next to what the
    user wrote, in either order. Split apart, the snapshot is summarized as harness data and the user's text
    stays a user turn. The message count is unchanged: only parts inside a message are split.
    """
    out: list[ModelMessage] = []
    for message in messages:
        if not isinstance(message, ModelRequest) or not any(
            isinstance(part, UserPromptPart)
            and not isinstance(part.content, str)
            and len(part.content) > 1
            and any(_is_legacy_memory(item) for item in part.content)
            for part in message.parts
        ):
            out.append(message)
            continue
        out.append(replace(message, parts=[split for part in message.parts for split in _split_legacy_part(part)]))
    return out


def _split_legacy_part(part: ModelRequestPart) -> list[ModelRequestPart]:
    """The parts `split_legacy_memory` turns *part* into: itself, unless it is a user prompt part of several items."""
    if not isinstance(part, UserPromptPart) or isinstance(part.content, str) or len(part.content) < 2:
        return [part]
    # In order: each snapshot its own part, and the user's items between them kept together.
    parts: list[ModelRequestPart] = []
    group: list[UserContent] = []
    for item in part.content:
        if not _is_legacy_memory(item):
            group.append(item)
            continue
        if group:
            parts.append(replace(part, content=group))
            group = []
        parts.append(replace(part, content=[item]))
    if group:
        parts.append(replace(part, content=group))
    return parts


def is_harness_data(part: ModelRequestPart) -> bool:
    """Whether *part* is user-channel content a capability added, such as a `SubAgents` task report.

    That's a `DataCapabilityPart`, recognized by its type, or user text an earlier version marked with its `origin`.
    """
    return isinstance(part, DataCapabilityPart) or (
        isinstance(part, UserPromptPart) and harness_data_origin(part) is not None
    )


def _is_harness_marker_part(part: ModelRequestPart) -> bool:
    """Return whether a user-role part is harness bookkeeping or data rather than a user turn."""
    return is_pinned(part) or is_receipt_part(part) or is_harness_data(part)


def is_user_part(part: ModelRequestPart) -> TypeGuard[UserPromptPart]:
    """Whether *part* is a user prompt the user wrote, not a pin, receipt or harness capability's content."""
    return isinstance(part, UserPromptPart) and not _is_harness_marker_part(part)


def starts_user_turn(message: ModelMessage) -> TypeGuard[ModelRequest]:
    """Whether *message* is a `ModelRequest` carrying a user prompt, not only harness bookkeeping or data."""
    return isinstance(message, ModelRequest) and any(is_user_part(part) for part in message.parts)


def user_turn_starts(messages: Sequence[ModelMessage]) -> list[int]:
    """Indices of the requests in *messages* that start a user turn.

    A request carrying a user prompt starts one, unless it also answers a tool call within a run: core
    sends a `ToolReturn`'s `content` as a user prompt next to the tool's result. A run that ends on an
    output tool leaves that tool's return as a trailing request, and core merges the next run's prompt
    into it, so a request that answers a tool call still starts a turn when the responses around it
    belong to different runs. Without run ids to compare, it continues the turn, which keeps more
    rather than less; so does a prompt sent along with deferred tool results in the run they resume.
    """
    starts: list[int] = []
    previous_run_id: str | None = None
    for index, message in enumerate(messages):
        if isinstance(message, ModelResponse):
            previous_run_id = message.run_id
        elif starts_user_turn(message) and (
            not any(_is_tool_reply(part) for part in message.parts)
            or _starts_new_run(previous_run_id, messages[index + 1 :])
        ):
            starts.append(index)
    return starts


def _starts_new_run(previous_run_id: str | None, later: Sequence[ModelMessage]) -> bool:
    """Whether the first response in *later* belongs to a different run than *previous_run_id*."""
    following_run_id = next((message.run_id for message in later if isinstance(message, ModelResponse)), None)
    return previous_run_id is not None and following_run_id is not None and previous_run_id != following_run_id


def find_first_user_message(messages: list[ModelMessage]) -> ModelRequest | None:
    """Return the first `ModelRequest` that contains a `UserPromptPart`, or `None`."""
    for message in messages:
        if starts_user_turn(message):
            return message
    return None


def prepend_first_user_message(
    original: list[ModelMessage],
    cutoff: int,
    trimmed: list[ModelMessage],
) -> list[ModelMessage]:
    """Ensure the first user message from *original* appears in *trimmed*.

    If the first `ModelRequest` containing a `UserPromptPart` in *original*
    was discarded (its index is before *cutoff*) and is not already in *trimmed*,
    prepend it. Harness data merged into that request, such as a `SubAgents` task
    report delivered with the user's prompt, is left out: it isn't the user's turn,
    and keeping it would hold it outside the window on every run.
    """
    first = find_first_user_message(original)
    if first is None:
        return trimmed
    index = original.index(first)
    if index < cutoff and first not in trimmed:
        genuine = [part for part in first.parts if not is_harness_data(part)]
        return [first if len(genuine) == len(first.parts) else replace(first, parts=genuine), *trimmed]
    return trimmed


# ---------------------------------------------------------------------------
# Tool-pair inspection and in-place clearing
# ---------------------------------------------------------------------------

_CLEARED_TOOL_ARGS = '{}'
"""Replacement for cleared tool-call arguments.

Kept JSON-valid: `ToolCallPart.args_as_json_str()` returns a `str` arg verbatim, so a
non-JSON placeholder would reach the provider as malformed function arguments.
"""


PartPosition: TypeAlias = tuple[int, int]
"""A part's `(message index, part index)` in a message history."""


class _OpenCall(NamedTuple):
    """A tool call waiting for its return, and where it sits in the history."""

    position: PartPosition
    call: ToolCallPart


_OpenCalls: TypeAlias = dict[str, deque[_OpenCall]]
"""The calls waiting for a return, by tool call ID, oldest first."""


@dataclass(frozen=True)
class ToolPair:
    """A matched tool call and its return, with the order the return appeared.

    The part positions -- `(message index, part index)` -- identify the exact parts that were paired.
    A `tool_call_id` can't: providers are only required to make an id unique within one response, so a
    later turn reusing an id (a local OpenAI-compatible server numbering calls `call_0` per request,
    say) would otherwise select the new turn's part too.
    """

    tool_call_id: str
    tool_name: str
    call_part: ToolCallPart
    order: int
    call_position: PartPosition
    return_position: PartPosition


def iter_tool_pairs(messages: Sequence[ModelMessage]) -> list[ToolPair]:
    """Return matched tool-call / tool-return pairs in return-appearance order.

    Matching is an ordered walk: a return answers the oldest call it can, so the calls of one response
    pair with its returns in order, and a call is never answered by a return that precedes it. A return
    is dropped when no call precedes it, and a call when no return answers it before a later response
    reuses its id.

    A retried return (`outcome='retried'`) isn't a result: it tells the model to make the call again. It
    still answers its call -- the retry re-issues it -- so its call is consumed without emitting a pair.
    The retried return is never cleared before the model sees the correction, doesn't count toward
    `ClearToolResults.keep_pairs`, and doesn't supersede an earlier successful read. Leaving the call
    queued instead would mis-pair a later turn's return -- one reusing the id -- with the stale call.
    A legacy `RetryPromptPart` that names a tool settles its call the same way, for the same reason.
    """
    open_calls: _OpenCalls = {}
    pairs: list[ToolPair] = []
    for message_index, message in enumerate(messages):
        if isinstance(message, ModelResponse):
            _queue_calls(message, message_index, open_calls)
        else:
            _settle_returns(message, message_index, open_calls, pairs)
    return pairs


def _queue_calls(
    response: ModelResponse,
    message_index: int,
    open_calls: _OpenCalls,
) -> None:
    """Queue *response*'s calls by ID, oldest first, so a later return answers them in order.

    A call is answered before the next response, so one still queued when *response* reuses its ID was
    never answered (a run interrupted before its tools ran, say) and is dropped rather than left to pair
    with this response's return.
    """
    for part_index, part in enumerate(response.parts):
        if isinstance(part, ToolCallPart) and part.tool_call_id:
            pending = open_calls.setdefault(part.tool_call_id, deque())
            if pending and pending[0].position[0] != message_index:
                pending.clear()
            pending.append(_OpenCall((message_index, part_index), part))


def _settle_returns(
    request: ModelRequest,
    message_index: int,
    open_calls: _OpenCalls,
    pairs: list[ToolPair],
) -> None:
    """Answer the oldest open call of each reply in *request*, pairing it unless it was a retry."""
    for part_index, part in enumerate(request.parts):
        if not _is_tool_reply(part):
            continue
        pending = open_calls.get(part.tool_call_id)
        if not pending:
            continue
        call_position, call = pending.popleft()
        # A legacy `RetryPromptPart` settles its call the way a retried return does: it re-issues the
        # call rather than answering it, so the call is consumed instead of waiting for a later turn
        # that reuses the id to pair with it.
        if isinstance(part, RetryPromptPart) or part.outcome == 'retried':  # pyright: ignore[reportDeprecated]
            continue
        pairs.append(
            ToolPair(
                part.tool_call_id,
                call.tool_name,
                call,
                len(pairs),
                call_position,
                (message_index, part_index),
            )
        )


CLEARED_TOOL_RESULT_METADATA = 'pydantic-ai-harness.compaction.cleared-tool-result.v1'
"""Model-invisible `ToolReturnPart.metadata` key marking a result compaction has cleared."""


def _has_clearable_type(part: ToolReturnPart) -> bool:
    """Whether *part* is a plain `ToolReturnPart` or a `read_file` return, the types `cleared_return` clears."""
    return type(part) is ToolReturnPart or part.tool_kind == READ_FILE_KIND.id


def cleared_return(part: ToolReturnPart, placeholder: str) -> ToolReturnPart | None:
    """*part* with its content replaced by *placeholder*, or `None` if it can't be cleared.

    A plain `ToolReturnPart` can always be cleared. Of the typed subclasses, only `FileSystem`'s
    `read_file` returns are: their kind declares no content shape, so a `ReadFileReturnPart` keeps its
    type with the placeholder as content. Other typed returns, like `ToolSearchReturnPart`, carry
    structured content that core re-parses (and trusts) on every request -- see `parse_discovered_tools`
    -- so they are left alone, even when the placeholder happens to fit their shape.

    The cleared part is marked in its `metadata` when that is `None` or a `dict`, so
    `is_cleared_return` recognizes it without trusting its model-visible content. A typed part with
    other metadata can't be marked, so it isn't cleared.
    """
    if not _has_clearable_type(part):
        return None
    is_plain = type(part) is ToolReturnPart
    metadata = part.metadata
    if metadata is None:
        metadata = {CLEARED_TOOL_RESULT_METADATA: True}
    elif is_str_dict(metadata):
        metadata = {**metadata, CLEARED_TOOL_RESULT_METADATA: True}
    elif not is_plain:
        # `is_cleared_return` only falls back to the content for plain parts, so a cleared typed part
        # without the mark would go unrecognized, and `ClearToolResults` would count from the start of
        # history again on every request.
        return None
    return replace(part, content=placeholder, metadata=metadata)


def has_cleared_mark(part: ToolReturnPart) -> bool:
    """Whether *part* carries the mark `cleared_return` leaves in its metadata, whichever strategy cleared it."""
    return is_str_dict(part.metadata) and part.metadata.get(CLEARED_TOOL_RESULT_METADATA) is True


def is_cleared_return(part: ToolReturnPart, placeholder: str) -> bool:
    """Whether a compaction using *placeholder* cleared *part*.

    The content must be *placeholder*, so another strategy's clears, which use their own placeholder,
    don't count. A typed result must also carry the mark `cleared_return` leaves in its metadata, as
    its content is the tool's output and may equal the placeholder by coincidence. A plain
    `ToolReturnPart` counts without the mark: histories cleared before the mark existed only ever
    cleared plain parts.
    """
    if str(part.content) != placeholder:
        return False
    return type(part) is ToolReturnPart or has_cleared_mark(part)


PLACEHOLDER_FUNCTION_METADATA = 'pydantic-ai-harness.compaction.cleared-by-placeholder-function.v1'
"""Model-invisible `ToolReturnPart.metadata` key marking a result cleared with a placeholder function.

Set next to `CLEARED_TOOL_RESULT_METADATA`, which other strategies set too: a function's output differs
per result, so this key is what tells `ClearToolResults` which cleared results are its own.
"""


def is_cleared_by_placeholder_function(part: ToolReturnPart) -> bool:
    """Whether a compaction with a placeholder function cleared *part*."""
    return is_str_dict(part.metadata) and part.metadata.get(PLACEHOLDER_FUNCTION_METADATA) is True


def _clear_once(part: ToolReturnPart, placeholder: str | Callable[[ToolReturnPart], str]) -> ToolReturnPart | None:
    """*part* cleared with *placeholder*, or `None` if it is already cleared or can't be cleared.

    A string placeholder recognizes its own clears by their content, as it always has. A function's
    output differs per part, so its clears are recognized by their metadata marks instead, and a part
    whose metadata can't hold them is left alone: clearing it again would call the placeholder on its
    own output.
    """
    if isinstance(placeholder, str):
        return cleared_return(part, placeholder) if str(part.content) != placeholder else None
    metadata: object = {} if part.metadata is None else part.metadata
    if not is_str_dict(metadata) or has_cleared_mark(part) or not _has_clearable_type(part):
        return None
    marks = {CLEARED_TOOL_RESULT_METADATA: True, PLACEHOLDER_FUNCTION_METADATA: True}
    return replace(part, content=placeholder(part), metadata={**metadata, **marks})


def rebuild_with_cleared(
    messages: Sequence[ModelMessage],
    clear_return_positions: set[PartPosition],
    clear_input_positions: set[PartPosition],
    placeholder: str | Callable[[ToolReturnPart], str],
) -> list[ModelMessage]:
    """Return *messages* with the selected tool results (and optionally inputs) blanked.

    The parts to blank are `(message index, part index)` positions, as produced by `iter_tool_pairs`,
    not `tool_call_id`s: an id can be reused by a later turn, and clearing every part carrying a
    selected id would blank the newer turn's result too.

    The `ToolReturnPart` / `ToolCallPart` are kept in place with placeholder content,
    so tool-call pairing is never broken.  Already-blanked parts are left untouched. A
    callable *placeholder* is called once per part it clears, with the original part. A
    `load_capability` call keeps its input: core reads which capability is loaded from it.
    """
    contents = dict.fromkeys(clear_return_positions, placeholder)
    return [
        _clear_returns(message, lambda part_index, _: contents.get((message_index, part_index)))
        if isinstance(message, ModelRequest)
        else _clear_inputs(message, message_index, clear_input_positions)
        for message_index, message in enumerate(messages)
    ]


def _clear_returns(
    message: ModelRequest,
    placeholder_for: Callable[[int, ToolReturnPart], str | Callable[[ToolReturnPart], str] | None],
) -> ModelRequest:
    """*message* with each return that `placeholder_for(part_index, part)` names a placeholder for cleared once.

    Returns *message* itself when no part changes.
    """
    request_parts: list[ModelRequestPart] = []
    changed = False
    for part_index, part in enumerate(message.parts):
        placeholder = placeholder_for(part_index, part) if isinstance(part, ToolReturnPart) else None
        cleared = (
            _clear_once(part, placeholder) if isinstance(part, ToolReturnPart) and placeholder is not None else None
        )
        if cleared is not None:
            request_parts.append(cleared)
            changed = True
        else:
            request_parts.append(part)
    return replace(message, parts=request_parts) if changed else message


def replace_returns(messages: Sequence[ModelMessage], contents: Mapping[str, str]) -> list[ModelMessage]:
    """Return *messages* with each tool result in *contents*, keyed by tool call ID, replaced by its content.

    Like `rebuild_with_cleared`, but with a replacement per result, and the tool calls left as they are.
    """
    return [
        _clear_returns(message, lambda _, part: contents.get(part.tool_call_id))
        if isinstance(message, ModelRequest)
        else message
        for message in messages
    ]


def _clear_inputs(
    message: ModelResponse,
    message_index: int,
    clear_positions: set[PartPosition],
) -> ModelResponse:
    """*message* with the call arguments at the selected positions blanked, or *message* itself when none changes."""
    response_parts: list[ModelResponsePart] = []
    changed = False
    for part_index, part in enumerate(message.parts):
        if (
            isinstance(part, ToolCallPart)
            and not isinstance(part, LoadCapabilityCallPart)
            and (message_index, part_index) in clear_positions
            and part.args != _CLEARED_TOOL_ARGS
        ):
            # The OpenAI Responses API resolves an item ID to its stored copy and ignores the
            # args sent with it, so a cleared call can't keep its ID.
            response_parts.append(replace(part, args=_CLEARED_TOOL_ARGS, id=None))
            changed = True
        else:
            response_parts.append(part)
    return replace(message, parts=response_parts) if changed else message
