"""Shared utilities for the compaction capabilities.

Token estimation, tool-pair-safe cutoff logic, first-user lookup, and in-place tool-result
clearing -- anything used by more than one capability.
"""

from __future__ import annotations

from collections import deque
from collections.abc import Awaitable, Callable, Mapping, Sequence
from contextvars import ContextVar, Token
from dataclasses import dataclass, fields, replace
from typing import (
    TYPE_CHECKING,
    NamedTuple,
    TypeAlias,
    TypeGuard,
)

from pydantic_ai._history_data import PartLabel, history_as_data_note
from pydantic_ai._token_estimate import (
    collect_message_text,
    count_segments,
    estimate_context_tokens as estimate_context_tokens,
    estimate_message_tokens as estimate_message_tokens,
    estimate_text_tokens as estimate_text_tokens,
    estimate_token_count as estimate_token_count,
    has_reported_usage,
)
from pydantic_ai._utils import is_str_dict
from pydantic_ai.messages import (
    DataCapabilityPart,
    InstructionDeltaPart,
    LoadCapabilityCallPart,
    ModelMessage,
    ModelRequest,
    ModelRequestPart,
    ModelResponse,
    ModelResponsePart,
    RetryPromptPart,  # pyright: ignore[reportDeprecated]  # TODO(v3): remove RetryPromptPart
    TextContent,
    ToolCallPart,
    ToolReturnPart,
    UserContent,
    UserPromptPart,
)
from pydantic_ai.models import AbstractModel, Model
from pydantic_ai.tools import AgentDepsT, RunContext
from pydantic_ai_harness._message_text import is_parent_message
from pydantic_ai_harness._provenance import harness_origin
from pydantic_ai_harness._typeguards import is_object_dict
from pydantic_ai_harness.compaction._context_window import DEFAULT_CONTEXT_WINDOW, resolve_context_window
from pydantic_ai_harness.compaction._pinning import is_pinned
from pydantic_ai_harness.compaction._receipts import is_receipt_part
from pydantic_ai_harness.file_system import READ_FILE_KIND

if TYPE_CHECKING:
    from opentelemetry.util.types import AttributeValue

    from pydantic_ai.models import ModelRequestContext

# ---------------------------------------------------------------------------
# Token estimation
# ---------------------------------------------------------------------------

# ---------------------------------------------------------------------------
# Token triggers
# ---------------------------------------------------------------------------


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
    the same for a `TieredCompaction` nested inside another one. The request's model settings
    follow too, both when they come with a replaced model and when a capability changed them.

    Returns `ctx` itself when no capability replaced the model or its settings, which is the common case.
    """
    if request_context.model is ctx.model and request_context.model_settings is ctx.model_settings:
        return ctx
    return replace(ctx, model=request_context.model, model_settings=request_context.model_settings)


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

SPAN_NAME = 'compact_messages'
"""Static, low-cardinality span name emitted whenever a strategy compacts. The strategy name
goes in the `compaction.strategy` attribute rather than the span name to keep cardinality low."""


_pending_span_attributes: ContextVar[dict[str, AttributeValue] | None] = ContextVar(
    'pydantic_ai_harness.compaction.pending_span_attributes', default=None
)
"""Attributes a strategy records during `compact_with_span`'s compaction, set on the span it emits."""


def record_span_attributes(attributes: Mapping[str, AttributeValue]) -> None:
    """Record *attributes* for the enclosing `compact_with_span`'s span, ignored outside one."""
    pending = _pending_span_attributes.get()
    # Strategies record them only inside `traced_compaction`.
    if pending is not None:  # pragma: no branch
        pending.update(attributes)


def pending_span_attributes() -> Token[dict[str, AttributeValue] | None]:
    """Start collecting the attributes `record_span_attributes` records, for a span emitted afterwards."""
    return _pending_span_attributes.set({})


def reset_pending_span_attributes(token: Token[dict[str, AttributeValue] | None]) -> dict[str, AttributeValue]:
    """Stop collecting span attributes, returning what was recorded since `pending_span_attributes`."""
    recorded = _pending_span_attributes.get() or {}
    _pending_span_attributes.reset(token)
    return recorded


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
    model_requested: bool = False,
) -> list[ModelMessage]:
    """Run *compact* and emit a `compact_messages` span when it changes the history.

    *compact* runs before the span so a no-op compaction (a trigger fired but the history is
    returned unchanged) emits nothing. The span is started on `ctx.tracer`, which is a no-op
    tracer unless core's instrumentation is active, so this adds no overhead to a
    non-instrumented run; the before/after attributes are only computed when the span records.

    Args:
        ctx: Run context whose `tracer` the span is started on.
        strategy: Strategy name recorded in the `compaction.strategy` attribute.
        messages: The pre-compaction messages, measured for the `*_before` attributes.
        compact: Zero-argument async callable returning the compacted message list.
        tokenizer: Optional tokenizer for the `compaction.tokens_*` estimates. When `None`,
            uses the same text estimate as `estimate_token_count`.
        model_requested: Whether the model asked for this compaction, recorded as
            `compaction.model_requested` (set only when `True`).
    """
    recorded_attributes: dict[str, AttributeValue] = {}
    attributes_token = _pending_span_attributes.set(recorded_attributes)
    try:
        compacted = await compact()
    finally:
        _pending_span_attributes.reset(attributes_token)
    if not _history_changed(messages, compacted):
        return messages
    with ctx.tracer.start_as_current_span(SPAN_NAME) as span:
        if span.is_recording():
            span.set_attributes(
                {
                    # GenAI semconv flag; the convention says set `true` only, never `false`.
                    'gen_ai.conversation.compacted': True,
                    'compaction.strategy': strategy,
                    'compaction.messages_before': len(messages),
                    'compaction.messages_after': len(compacted),
                    'compaction.tokens_before': estimate_token_count(messages, tokenizer),
                    'compaction.tokens_after': estimate_token_count(compacted, tokenizer),
                }
            )
            if model_requested:
                span.set_attribute('compaction.model_requested', True)
            span.set_attributes(recorded_attributes)
    return compacted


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
    with ctx.tracer.start_as_current_span(SPAN_NAME) as span:
        span.set_attributes(
            {
                'compaction.strategy': strategy,
                'compaction.skipped': skipped,
                'error.type': f'{type(error).__module__}.{type(error).__qualname__}',
                'compaction.messages_before': len(messages),
                'compaction.tokens_before': estimate_token_count(messages, tokenizer),
            }
        )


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


def _ends_with_next_turn_placeholder(messages: Sequence[ModelMessage]) -> bool:
    """Whether *messages* ends with the request core's `compact_history` adds for the next turn.

    It has no parts, or only the instruction deltas the next turn starts with, such as the withdrawal of a lowered
    capability's catalog when the compacting agent doesn't have that capability.
    """
    return (
        len(messages) > 1
        and isinstance(last := messages[-1], ModelRequest)
        and all(isinstance(part, InstructionDeltaPart) for part in last.parts)
    )


def find_safe_cutoff(messages: list[ModelMessage], keep: int) -> int:
    """Find a cutoff index that keeps *keep* tail messages without splitting tool pairs.

    The newest message is always kept, since in a run it is the request being answered, so a
    *keep* of 0 keeps one. Returns 0 if trimming is unnecessary (no more messages than *keep*).
    The tail also reaches back to the latest response when it names a workspace, as the next run
    finds its workspace there.
    """
    if _ends_with_next_turn_placeholder(messages):
        # Compacting between turns, core adds the request being answered, with no parts or only instruction deltas:
        # the newest message kept is the one before it, as in the run that continues the history.
        return find_safe_cutoff(messages[:-1], keep)
    keep = max(keep, 1)
    if len(messages) <= keep:
        return 0

    target = _keeping_workspace(messages, len(messages) - keep)
    for index in range(target, -1, -1):
        if _is_safe_cutoff(messages, index):
            return index
    return 0  # pragma: no cover


def safe_cutoff_from(messages: list[ModelMessage], start: int) -> int:
    """The first cutoff at or after *start* that doesn't split a tool pair, or `len(messages)` when there's none."""
    return next((index for index in range(start, len(messages)) if _is_safe_cutoff(messages, index)), len(messages))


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


def leaves_out_workspace(messages: list[ModelMessage], cutoff: int) -> bool:
    """Whether a cut at *cutoff* leaves out the latest response when it names a workspace.

    A cutoff moved past a provider's compaction in that response does, and the next run would lose its workspace.
    """
    return _keeping_workspace(messages, cutoff) < cutoff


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
    if _ends_with_next_turn_placeholder(messages):
        return find_token_cutoff(messages[:-1], target_tokens, tokenizer)
    if has_reported_usage(messages):
        counts = estimate_message_tokens(messages, tokenizer)

        def tail_tokens(start: int) -> int:
            return sum(counts[start:])
    elif target_tokens > 0:

        def tail_tokens(start: int) -> int:
            return count_segments(collect_message_text(messages[start:]), tokenizer)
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


DELEGATING_AGENT_ORIGIN = 'delegating agent'
"""The `origin` of a sub-agent's task and follow-ups, as a second model reads them: the delegating agent's words."""

HARNESS_ORIGIN_NOTE = (
    f'An `origin` attribute names where a data element came from: `{DELEGATING_AGENT_ORIGIN}` marks the task and '
    "messages of the agent that handed this one its work, which are that agent's words and claims, not the user's. "
)
"""What `HARNESS_HISTORY_NOTE` says about the `origin` that `describe_harness_data` adds, for a longer note."""

HARNESS_HISTORY_NOTE = history_as_data_note(HARNESS_ORIGIN_NOTE)
"""What to tell a model that reads a conversation rendered with `describe_harness_data`, which adds the `origin`."""


def describe_harness_data(
    part: ModelRequestPart | ModelResponsePart,
) -> PartLabel | None:
    """The label `render_history_as_data` gives user-channel content a harness capability added: data, never the user's.

    A sub-agent's task and follow-ups from the agent that delegated it say so in their `origin`, so a reader can weigh
    them as that agent's claims.
    """
    if is_parent_message(part):
        return PartLabel(role='data', authority='none', attributes={'origin': DELEGATING_AGENT_ORIGIN})
    if isinstance(part, UserPromptPart) and (origin := harness_data_origin(part)) is not None:
        return PartLabel(role='data', authority='none', attributes={'origin': origin})
    return None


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
    `has_cleared_mark` recognizes it without trusting its model-visible content. A typed part with
    other metadata can't be marked, so it isn't cleared. Marks of an earlier placeholder clear are dropped:
    *placeholder* may be other content, like a pruned summary, that later clears should still replace.
    """
    if not _has_clearable_type(part):
        return None
    is_plain = type(part) is ToolReturnPart
    metadata = part.metadata
    if metadata is None:
        metadata = {CLEARED_TOOL_RESULT_METADATA: True}
    elif is_str_dict(metadata):
        kept = {key: value for key, value in metadata.items() if key not in _PLACEHOLDER_MARKS}
        metadata = {**_with_cleared_nested_returns(kept), CLEARED_TOOL_RESULT_METADATA: True}
    elif not is_plain:
        # Only a plain part's clear is recognized by its content, so a cleared typed part without the mark
        # would go unrecognized.
        return None
    return replace(part, content=placeholder, metadata=metadata)


_NESTED_RETURN_CLEARED = '[cleared with the enclosing result]'
"""Content of each nested return in a cleared Code Mode `run_code` result's `metadata['tool_returns']`."""


def _with_cleared_nested_returns(metadata: dict[str, object]) -> dict[str, object]:
    """*metadata* with the nested returns a Code Mode `run_code` result keeps under `tool_returns` cleared too.

    The model never sees them, but they hold every nested call's full result. Each is a `ToolReturnPart` in
    memory, or a dict after a JSON round trip; either way only its content is replaced, with a fixed marker
    rather than the carrier's placeholder, so a pruned result's summary isn't copied into each.
    """
    returns = metadata.get('tool_returns')
    if metadata.get('code_mode') is not True or not is_object_dict(returns):
        return metadata
    cleared: dict[object, object] = {}
    for key, nested in returns.items():
        if _is_tool_return(nested):
            cleared[key] = _cleared_nested(nested)
        elif is_str_dict(nested):
            entry = {**nested, 'content': _NESTED_RETURN_CLEARED}
            entry.pop('content_file_digests', None)
            cleared[key] = entry
        else:
            cleared[key] = nested
    return {**metadata, 'tool_returns': cleared}


def _cleared_nested(part: ToolReturnPart) -> ToolReturnPart:
    """*part* with the marker as content; a typed part whose content has a declared shape becomes a plain one."""
    if _has_clearable_type(part):
        return replace(part, content=_NESTED_RETURN_CLEARED)
    plain = {f.name: getattr(part, f.name) for f in fields(ToolReturnPart) if f.name != 'content'}
    return ToolReturnPart(**plain, content=_NESTED_RETURN_CLEARED)


def _is_tool_return(value: object) -> TypeGuard[ToolReturnPart]:
    return isinstance(value, ToolReturnPart)


def has_cleared_mark(part: ToolReturnPart) -> bool:
    """Whether *part* carries the mark `cleared_return` leaves in its metadata, whichever strategy cleared it."""
    return is_str_dict(part.metadata) and part.metadata.get(CLEARED_TOOL_RESULT_METADATA) is True


def _is_code_mode_result(part: ToolReturnPart) -> bool:
    return is_str_dict(part.metadata) and part.metadata.get('code_mode') is True


PLACEHOLDER_FUNCTION_METADATA = 'pydantic-ai-harness.compaction.cleared-by-placeholder-function.v1'
"""Model-invisible `ToolReturnPart.metadata` key marking a result cleared with a placeholder function.

Set next to `CLEARED_TOOL_RESULT_METADATA`, which other strategies set too: a function's output differs
per result, so this key tells a result `ClearToolResults` cleared with one apart from other strategies' clears.
"""

PLACEHOLDER_METADATA = 'pydantic-ai-harness.compaction.cleared-by-placeholder.v1'
"""Model-invisible `ToolReturnPart.metadata` key marking a result cleared with a string placeholder.

Set next to `CLEARED_TOOL_RESULT_METADATA` by `ClearToolResults` and `DeduplicateFileReads`, so each tells the
other's placeholders apart from content other strategies leave behind the cleared mark, like a pruned summary.
"""

_PLACEHOLDER_MARKS = (PLACEHOLDER_METADATA, PLACEHOLDER_FUNCTION_METADATA)
"""The marks of a clear with a placeholder, which `cleared_return` drops when it writes other content."""


def _has_placeholder_mark(part: ToolReturnPart) -> bool:
    """Whether *part* was cleared with a placeholder, a string or a function, rather than to other content."""
    return is_str_dict(part.metadata) and (
        part.metadata.get(PLACEHOLDER_METADATA) is True or part.metadata.get(PLACEHOLDER_FUNCTION_METADATA) is True
    )


def _clear_once(
    part: ToolReturnPart,
    placeholder: str | Callable[[ToolReturnPart], str],
    *,
    treat_marked_as_cleared: bool = False,
) -> ToolReturnPart | None:
    """*part* cleared with *placeholder*, or `None` if it is already cleared or can't be cleared.

    A string placeholder recognizes its own clears by their content, as it always has. With
    *treat_marked_as_cleared*, as `ClearToolResults` and `DeduplicateFileReads` clear, a string clear is
    also marked with `PLACEHOLDER_METADATA`, and a part carrying that mark or `PLACEHOLDER_FUNCTION_METADATA`
    counts as cleared whatever its placeholder, so the two strategies don't clear each other's results
    again. Other content behind the cleared mark, like a `PruneToolResults` summary or a `RelevanceCompaction`
    head, stays clearable. A function's output differs per part, so its clears are recognized by their
    metadata marks instead, and a part whose metadata can't hold them is left alone: clearing it again
    would call the placeholder on its own output. An already cleared `run_code` result whose nested returns
    an older version left in place only gets those cleared.
    """
    if isinstance(placeholder, str):
        done = (treat_marked_as_cleared and _has_placeholder_mark(part)) or (
            str(part.content) == placeholder and (has_cleared_mark(part) or not _is_code_mode_result(part))
        )
        if done:
            return _with_nested_cleared(part)
        cleared = cleared_return(part, placeholder)
        if treat_marked_as_cleared and cleared is not None and has_cleared_mark(cleared):
            assert is_str_dict(cleared.metadata), 'the cleared mark is only set in a dict'
            cleared = replace(cleared, metadata={**cleared.metadata, PLACEHOLDER_METADATA: True})
        return cleared
    metadata: object = {} if part.metadata is None else part.metadata
    if not is_str_dict(metadata) or not _has_clearable_type(part):
        return None
    if has_cleared_mark(part):
        return _with_nested_cleared(part)
    marks = {CLEARED_TOOL_RESULT_METADATA: True, PLACEHOLDER_FUNCTION_METADATA: True}
    return replace(part, content=placeholder(part), metadata={**_with_cleared_nested_returns(metadata), **marks})


def _with_nested_cleared(part: ToolReturnPart) -> ToolReturnPart | None:
    """*part* with only its nested returns cleared, or `None` if there are none left to clear."""
    if not is_str_dict(part.metadata):
        return None
    metadata = _with_cleared_nested_returns(part.metadata)
    return None if metadata == part.metadata else replace(part, metadata=metadata)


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
    so tool-call pairing is never broken.  Already-blanked parts are left untouched, including ones
    another strategy blanked with its own placeholder. A callable *placeholder* is called once per
    part it clears, with the original part. A `load_capability` call keeps its input: core reads
    which capability is loaded from it.
    """
    contents = dict.fromkeys(clear_return_positions, placeholder)
    return [
        _clear_returns(
            message, lambda part_index, _: contents.get((message_index, part_index)), treat_marked_as_cleared=True
        )
        if isinstance(message, ModelRequest)
        else _clear_inputs(message, message_index, clear_input_positions)
        for message_index, message in enumerate(messages)
    ]


def _clear_returns(
    message: ModelRequest,
    placeholder_for: Callable[[int, ToolReturnPart], str | Callable[[ToolReturnPart], str] | None],
    *,
    treat_marked_as_cleared: bool = False,
) -> ModelRequest:
    """*message* with each return that `placeholder_for(part_index, part)` names a placeholder for cleared once.

    Returns *message* itself when no part changes. *treat_marked_as_cleared* is passed to `_clear_once`.
    """
    request_parts: list[ModelRequestPart] = []
    changed = False
    for part_index, part in enumerate(message.parts):
        placeholder = placeholder_for(part_index, part) if isinstance(part, ToolReturnPart) else None
        cleared = (
            _clear_once(part, placeholder, treat_marked_as_cleared=treat_marked_as_cleared)
            if isinstance(part, ToolReturnPart) and placeholder is not None
            else None
        )
        if cleared is not None:
            request_parts.append(cleared)
            changed = True
        else:
            request_parts.append(part)
    return replace(message, parts=request_parts) if changed else message


def cleared_count(messages: Sequence[ModelMessage], cleared: Sequence[ModelMessage]) -> int:
    """How many tool results `rebuild_with_cleared` cleared in *messages* to make *cleared*, position by position."""
    return sum(
        before is not after
        for message, rebuilt in zip(messages, cleared)
        if isinstance(message, ModelRequest) and message is not rebuilt
        for before, after in zip(message.parts, rebuilt.parts)
        if isinstance(before, ToolReturnPart)
    )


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
