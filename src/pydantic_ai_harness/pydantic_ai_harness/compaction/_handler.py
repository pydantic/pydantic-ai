"""What the compaction handlers share: the result they return, their span, the usage of their own model calls.

Each strategy is a [`compact_history`][pydantic_ai.capabilities.AbstractCapability.compact_history] handler: core
decides when to compact (a `CompactionThreshold`, a `compact=` run argument, `ctx.request_compaction()`, or a context
overflow), emits the compaction events and records the result. A handler only compacts.
"""

from __future__ import annotations

import copy
import functools
from collections.abc import Awaitable, Callable, Generator, Mapping, Sequence
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, replace
from typing import Any, TypeVar

from pydantic_ai.capabilities import CompactionRequest, CompactionResult
from pydantic_ai.exceptions import UsageLimitExceeded
from pydantic_ai.messages import (
    CompactionPart,
    CompactionReason,
    ModelMessage,
    ModelRequest,
    ModelRequestPart,
    SystemPromptPart,
)
from pydantic_ai.tools import AgentDepsT, RunContext
from pydantic_ai.usage import RequestUsage, RunUsage
from pydantic_ai_harness._usage import leaves_a_turn_after_nested_request
from pydantic_ai_harness.compaction._receipts import (
    RECEIPT_EVENT_NAME,
    ReceiptInfo,
    drain_receipts,
    open_receipt_scope,
    reset_receipt_scope,
)
from pydantic_ai_harness.compaction._shared import (
    estimate_token_count,
    pending_span_attributes,
    reset_pending_span_attributes,
)

_ClassT = TypeVar('_ClassT', bound=type)

TRIGGER_FIELDS = ('max_messages', 'max_tokens', 'max_fraction', 'context_window', 'fallback_context_window')
"""The fields that made a strategy compact by itself, which `CompactionThreshold` replaced."""

_traced: ContextVar[bool] = ContextVar('pydantic_ai_harness.compaction.traced', default=False)
"""Whether a `traced_compaction` is running, so a handler it runs doesn't emit a span of its own."""

_spent_earlier: ContextVar[RequestUsage | None] = ContextVar(
    'pydantic_ai_harness.compaction.spent_earlier', default=None
)
"""What earlier steps of the running compaction spent that the run's usage doesn't count yet, such as earlier tiers'."""


@contextmanager
def spent_earlier(usages: Sequence[RequestUsage]) -> Generator[None]:
    """Check the nested runs of the handlers run within it against the run's limits with *usages* counted too.

    For a compaction that runs handlers one after another, such as `TieredCompaction`: what the earlier ones spent
    only counts in the run's usage once the whole compaction returns its `CompactionResult.usage`, so a later one
    would otherwise be checked, and its tokens pre-counted, as if it hadn't been spent.
    """
    if not usages:
        yield
        return
    earlier = _spent_earlier.get()
    token = _spent_earlier.set(sum_usage([*([] if earlier is None else [earlier]), *usages]))
    try:
        yield
    finally:
        _spent_earlier.reset(token)


SPAN_NAME = 'compact_messages'
"""Static, low-cardinality span name emitted whenever a strategy compacts. The strategy name
goes in the `compaction.strategy` attribute rather than the span name to keep cardinality low."""


def trigger_fields_removed(owner: str, fields: Sequence[str]) -> TypeError:
    """The error for a strategy constructed with *fields*, triggers it no longer has."""
    given = ', '.join(f'`{name}`' for name in fields)
    return TypeError(
        f'`{owner}` no longer takes {given}: compaction strategies no longer decide when to compact. Add '
        '`CompactionThreshold(fraction=...)` or `CompactionThreshold(tokens=...)` from `pydantic_ai.capabilities` '
        'to the agent next to the strategy, or request compaction with `compact=` or `ctx.request_compaction()`.'
    )


def loads_option_removed(owner: str) -> TypeError:
    """The error for a strategy constructed with `preserve_loaded_capabilities`, which no strategy takes any more."""
    return TypeError(
        f'`{owner}` no longer takes `preserve_loaded_capabilities`: core now records every deferred capability '
        'load a compaction removes again after it, whichever strategy compacted, so the capability stays loaded. '
        'Remove the argument.'
    )


def reject_trigger_fields(
    *fields: str, removed: Mapping[str, str] | None = None, unset: Mapping[str, object] | None = None
) -> Callable[[_ClassT], _ClassT]:
    """Make a strategy's constructor raise `trigger_fields_removed` for *fields*, its removed trigger fields.

    It raises `loads_option_removed` for `preserve_loaded_capabilities` too.

    *removed* maps other removed fields to the message of the `TypeError` they raise, checked first. *unset* maps a
    field to the value that counts as not passing it, as the field's old default did.
    """
    others = dict(removed or {})
    defaults = dict(unset or {})

    def decorate(cls: _ClassT) -> _ClassT:
        init = cls.__init__

        def __init__(self: object, *args: Any, **kwargs: Any) -> None:
            _reject_removed(type(self).__name__, kwargs, fields, others, defaults)
            init(self, *args, **{name: value for name, value in kwargs.items() if name not in defaults})

        functools.update_wrapper(__init__, init)
        setattr(cls, '__init__', __init__)
        return cls

    return decorate


def _reject_removed(
    owner: str,
    kwargs: Mapping[str, Any],
    fields: Sequence[str],
    others: Mapping[str, str],
    defaults: Mapping[str, object],
) -> None:
    passed = {name for name, value in kwargs.items() if name not in defaults or value != defaults[name]}
    for name, message in others.items():
        if name in passed:
            raise TypeError(message)
    if given := [name for name in fields if name in passed]:
        raise trigger_fields_removed(owner, given)
    if 'preserve_loaded_capabilities' in kwargs:
        raise loads_option_removed(owner)


def is_manual(reason: CompactionReason) -> bool:
    """Whether the user or the application asked for this compaction, so a failure is theirs to see.

    A manual compaction raises a summary's or a judge's failure, and applies a result that isn't smaller. Any other
    reason records the failure on a `compact_messages` span and leaves the request to the next handler.
    """
    return reason == 'manual'


def context_for_compaction(ctx: RunContext[AgentDepsT], request: CompactionRequest) -> RunContext[AgentDepsT]:
    """The run context as it applies to the request being compacted for.

    Under `ModelFallback`, or another capability that replaced the request's model, the compacted history is for
    another model than the run's: a summary written with the request's model uses that one, and its settings.
    """
    conversation = request.conversation_request
    if conversation.model is ctx.model and conversation.settings is ctx.model_settings:
        return ctx
    return replace(ctx, model=conversation.model, model_settings=conversation.settings)


def split_standing_prompt(messages: Sequence[ModelMessage]) -> tuple[list[SystemPromptPart], list[ModelMessage]]:
    """The standing system prompt *messages* open with, and the messages after it.

    The standing system prompt is the `SystemPromptPart`s the leading requests open with, which core keeps ahead of
    a compaction's part. A request-scoped part ends it, as it does for core: it applied to its own request only, so
    it isn't standing context to put back. A request it ends inside is split: the rest of its parts start the
    messages after it.
    """
    standing: list[SystemPromptPart] = []
    for index, message in enumerate(messages):
        if not isinstance(message, ModelRequest):
            return standing, list(messages[index:])
        count = 0
        for part in message.parts:
            if not isinstance(part, SystemPromptPart) or part.scope == 'request':
                break
            standing.append(part)
            count += 1
        if count < len(message.parts):
            rest = [replace(message, parts=message.parts[count:])] if count else [message]
            return standing, [*rest, *messages[index + 1 :]]
    return standing, []


def current_standing(
    standing: Sequence[SystemPromptPart], messages: Sequence[ModelMessage], kept: Sequence[ModelMessage]
) -> list[SystemPromptPart]:
    """*standing*, the standing system prompt of *messages*, as it reads now, for a compaction that keeps *kept*.

    A dynamic prompt appended to as it changes (with a `context_id`) is restated in a later request, which the
    compaction can leave out, so its opening statement takes the text of its latest one: the model isn't sent
    superseded or withdrawn text. When that latest statement is *kept* as it was, or the prompt opened with more than
    one statement, the opening is an empty statement, which sends nothing but keeps the prompt's function running.
    Core keeps every part of the standing system prompt ahead of a compaction's part, so there are as many parts.
    """
    latest = _latest_statements(standing, messages)
    kept_parts = {id(part) for message in kept for part in message.parts}
    restated: set[str] = set()
    current: list[SystemPromptPart] = []
    for part in standing:
        if not _is_appended(part):
            current.append(part)
            continue
        assert part.context_id is not None
        statement = latest[part.context_id]
        repeated = part.context_id in restated or (statement is not part and id(statement) in kept_parts)
        current.append(replace(statement, content='') if repeated else statement)
        restated.add(part.context_id)
    return current


def _is_appended(part: ModelRequestPart) -> bool:
    """Whether *part* states a standing prompt appended to as it changes."""
    return isinstance(part, SystemPromptPart) and part.context_id is not None and part.scope != 'request'


def _latest_statements(
    standing: Sequence[SystemPromptPart], messages: Sequence[ModelMessage]
) -> dict[str, SystemPromptPart]:
    """The latest statement of each appended prompt in *messages*, by its `context_id`."""
    opening = {id(part) for part in standing}
    latest: dict[str, SystemPromptPart] = {}
    for part in standing:
        # An empty statement after another in the opening is the one an earlier compaction left in its place.
        if _is_appended(part) and part.context_id is not None and (part.content or part.context_id not in latest):
            latest[part.context_id] = part
    later = (
        part
        for message in messages
        if isinstance(message, ModelRequest)
        for part in message.parts
        if id(part) not in opening
    )
    for part in later:
        if isinstance(part, SystemPromptPart) and _is_appended(part) and part.context_id is not None:
            latest[part.context_id] = part
    return latest


def with_part(standing: Sequence[SystemPromptPart], part: CompactionPart) -> ModelRequest:
    """The request opening a compacted history: the standing system prompt, then the compaction's part.

    A request-side `CompactionPart` is where every model's history starts, so what a handler keeps goes after it.
    """
    return ModelRequest(parts=[*standing, part])


CLEARED_NOTE_METADATA = 'pydantic-ai-harness.compaction.cleared-results.v1'
"""`CompactionPart.metadata` key holding how many tool results the in-place handlers cleared behind the part."""

NOTE_METADATA = 'pydantic-ai-harness.compaction.note.v1'
"""`CompactionPart.metadata` key holding the notes a handler put after the part's earlier text, such as a summary.

A note says what a handler left out or cleared, so it is taken off before that text is carried into a new part or
updated as the previous summary.
"""


def latest_compaction(messages: Sequence[ModelMessage]) -> tuple[int, CompactionPart] | None:
    """The index of the message holding the latest `CompactionPart` in *messages*, and the part, or `None`."""
    for index in reversed(range(len(messages))):
        for part in reversed(messages[index].parts):
            if isinstance(part, CompactionPart):
                return index, part
    return None


def left_out_note(count: int, tokens: int) -> str:
    """The note in place of *count* earlier messages, holding about *tokens* tokens, that a strategy left out."""
    messages = 'message' if count == 1 else 'messages'
    return f'{count} earlier {messages} (~{tokens} tokens) {"was" if count == 1 else "were"} left out.'


def cleared_note(count: int) -> str:
    """The note in place of *count* cleared tool results."""
    cleared = f'{count} earlier tool result was' if count == 1 else f'{count} earlier tool results were'
    return f'{cleared} cleared to save context. Call the tool again if you need its result.'


def split_note(part: CompactionPart) -> tuple[str, str]:
    """*part*'s text before the notes a handler put after it, such as a summary, and the notes."""
    text = part.content or ''
    metadata = part.metadata or {}
    note = metadata.get(NOTE_METADATA)
    if not isinstance(note, str):
        # A part written before its notes were recorded: a cleared note is the one that can be found, by its count.
        cleared = metadata.get(CLEARED_NOTE_METADATA)
        note = cleared_note(cleared) if isinstance(cleared, int) else ''
    if not note or not text.endswith(note):
        return text, ''
    return text.removesuffix(note).removesuffix('\n\n'), note


def with_cleared_note(messages: list[ModelMessage], cleared: int) -> tuple[list[ModelMessage], CompactionPart]:
    """*messages*, whose tool results were cleared in place, with a note saying *cleared* of them were.

    Every model is sent the history from the latest request-side `CompactionPart` on, so the note can't go after
    one, or what it marks would be left out: it takes the latest one's place, carrying its text, such as an earlier
    summary, ahead of the note and adding up the counts of earlier notes. Without one, it goes right after the
    standing system prompt. The notes are recorded, so the earlier text can be told apart from them. With
    *cleared* at `0`, as when only call arguments were blanked, the latest one is copied as it is; there has to be
    one.
    """
    latest = latest_compaction(messages)
    if latest is None:
        note = cleared_note(cleared)
        part = CompactionPart(
            content=note, kind='truncation', metadata={CLEARED_NOTE_METADATA: cleared, NOTE_METADATA: note}
        )
        standing, rest = split_standing_prompt(messages)
        return [with_part(standing, part), *rest], part
    index, previous = latest
    if cleared:
        metadata = dict(previous.metadata or {})
        earlier = metadata.get(CLEARED_NOTE_METADATA)
        text, notes = split_note(previous)
        if isinstance(earlier, int):
            notes = notes.removesuffix(cleared_note(earlier)).removesuffix('\n\n')
            cleared += earlier
        note = cleared_note(cleared)
        notes = f'{notes}\n\n{note}' if notes else note
        metadata[CLEARED_NOTE_METADATA] = cleared
        metadata[NOTE_METADATA] = notes
        part = CompactionPart(
            content=f'{text}\n\n{notes}' if text else notes,
            kind=previous.kind,
            metadata=metadata,
            own_model=previous.own_model,
        )
    else:
        part = replace(previous)
    holder = messages[index]
    assert isinstance(holder, ModelRequest), 'the caller declines after a provider compaction'
    rebuilt = replace(holder, parts=[part if p is previous else p for p in holder.parts])
    return [*messages[:index], rebuilt, *messages[index + 1 :]], part


def kept_tail_start(compacted: Sequence[ModelMessage], given: Sequence[ModelMessage], part: CompactionPart) -> int:
    """Where the messages *compacted* kept as they were start: the longest tail after *part* that ends *given*."""
    holder = next(index for index, message in enumerate(compacted) if any(p is part for p in message.parts))
    kept_from = len(compacted)
    while (
        kept_from > holder + 1
        and (kept := len(compacted) - kept_from) < len(given)
        and _same(compacted[kept_from - 1], given[len(given) - kept - 1])
    ):
        kept_from -= 1
    return kept_from


def _same(a: ModelMessage, b: ModelMessage) -> bool:
    return a is b or a == b


def handler_result(
    handler: str,
    request: CompactionRequest,
    compacted: list[ModelMessage],
    part: CompactionPart,
    *,
    usage: RequestUsage | None = None,
    metadata: dict[str, Any] | None = None,
) -> CompactionResult:
    """The `CompactionResult` of a handler that replaced `request.messages` with *compacted*, whose part is *part*."""
    return CompactionResult(
        messages=compacted,
        part=part,
        handler=handler,
        kept_from=kept_tail_start(compacted, request.messages, part),
        usage=usage if usage is not None else RequestUsage(),
        metadata=metadata,
    )


async def traced_compaction(
    ctx: RunContext[Any],
    *,
    strategy: str,
    request: CompactionRequest,
    compact: Callable[[], Awaitable[CompactionResult | None]],
    tokenizer: Callable[[str], int] | None = None,
) -> CompactionResult | None:
    """Run *compact* and emit a `compact_messages` span when it compacted.

    *compact* runs before the span, so a handler that declines emits nothing. The span is started on `ctx.tracer`,
    a no-op tracer unless instrumentation is active, and its before/after attributes are only computed when it records.
    A handler run by another one, like a `TieredCompaction` tier, emits no span of its own: its receipts and
    attributes go on the span of the handler that ran it.
    """
    if _traced.get():
        return await compact()
    traced_token = _traced.set(True)
    try:
        return await _traced_compaction(ctx, strategy=strategy, request=request, compact=compact, tokenizer=tokenizer)
    finally:
        _traced.reset(traced_token)


async def _traced_compaction(
    ctx: RunContext[Any],
    *,
    strategy: str,
    request: CompactionRequest,
    compact: Callable[[], Awaitable[CompactionResult | None]],
    tokenizer: Callable[[str], int] | None,
) -> CompactionResult | None:
    receipts_token = open_receipt_scope()
    attributes_token = pending_span_attributes()
    try:
        result = await compact()
        receipts = drain_receipts()
    finally:
        recorded = reset_pending_span_attributes(attributes_token)
        reset_receipt_scope(receipts_token)
    if result is None:
        return None
    messages = request.messages
    with ctx.tracer.start_as_current_span(SPAN_NAME) as span:
        if span.is_recording():
            span.set_attributes(
                {
                    # GenAI semconv flag; the convention says set `true` only, never `false`.
                    'gen_ai.conversation.compacted': True,
                    'compaction.strategy': strategy,
                    'compaction.handler': result.handler,
                    'compaction.reason': request.reason,
                    'compaction.messages_before': len(messages),
                    'compaction.messages_after': len(result.messages),
                    'compaction.tokens_before': estimate_token_count(messages, tokenizer),
                    'compaction.tokens_after': estimate_token_count(result.messages, tokenizer),
                }
            )
            span.set_attributes(recorded)
            for receipt in receipts:
                attributes = {
                    'compaction.receipt.strategy': receipt.strategy,
                    'compaction.receipt.messages_dropped': receipt.dropped_messages,
                    'compaction.receipt.tokens_dropped': receipt.dropped_tokens,
                    'compaction.receipt.by': receipt.by,
                }
                # The handle can be derived from an application's run id, so it's content the setting withholds.
                if receipt.handle is not None and ctx.trace_include_content:
                    attributes['compaction.receipt.handle'] = receipt.handle
                span.add_event(RECEIPT_EVENT_NAME, attributes)
    return result


async def with_receipts(
    compact: Callable[[], Awaitable[CompactionResult | None]],
) -> tuple[CompactionResult | None, list[ReceiptInfo]]:
    """Run *compact*, holding back the receipts it records, for the caller to record only if it keeps the result."""
    token = open_receipt_scope()
    try:
        result = await compact()
        return result, drain_receipts()
    finally:
        reset_receipt_scope(token)


@dataclass
class NestedUsage:
    """The usage a nested run, such as a summary, counts in, and the run's usage when it started."""

    usage: RunUsage
    """A copy of the run's usage the nested run counts in, so it's checked against the run's usage limits."""
    baseline: RunUsage
    """The run's usage when the nested run started: what it counted is `usage` beyond this."""

    @property
    def spent(self) -> RunUsage:
        """What the nested run counted."""
        return self.usage - self.baseline

    def following(
        self, ctx: RunContext[Any], *, uncounted: RequestUsage | None = None, already_counted_requests: int = 0
    ) -> NestedUsage:
        """What the nested run counted, on top of the run's usage, for its next request, such as a summary's next chunk.

        Each further request is checked against the run's limits with what the earlier ones spent.
        *already_counted_requests* is what earlier requests already counted in the run's usage as they completed,
        such as a chunked summary's finished chunks: the run's usage the next request starts from already has them,
        so they're taken out of both what it carries over and the baseline its spent is measured from.
        """
        current = nested_usage(ctx, uncounted=uncounted)
        spent = self.spent
        if already_counted_requests:
            spent.requests -= already_counted_requests
            current.baseline.requests -= already_counted_requests
        current.usage.incr(spent)
        return current


def nested_usage(ctx: RunContext[Any], *, uncounted: RequestUsage | None = None) -> NestedUsage:
    """Usage for a nested run, such as a summary, to count in, checked against the run's usage limits.

    *uncounted* is what the same compaction already spent that the run's usage doesn't count yet, such as a judge's
    tokens: the nested run is checked against the limits with it, but doesn't count it as its own.
    Settle it with `settle_nested_usage` once the nested run is done, or `count_failed_nested_usage` when it failed.
    """
    usage = copy.deepcopy(ctx.usage)
    for spent in (_spent_earlier.get(), uncounted):
        if spent is not None:
            usage.incr(spent)
    return NestedUsage(usage, copy.deepcopy(usage))


def check_uncounted_usage(ctx: RunContext[Any], uncounted: RequestUsage) -> None:
    """Raise `UsageLimitExceeded` when the run's usage with *uncounted* is over its token or cost limits.

    *uncounted* is what a compaction spent that only its `CompactionResult.usage` will count, such as a judge's
    tokens: checked as soon as it's spent, so the compaction stops before it spends more, or the run makes its
    request. When it's over, it's counted in the run's usage here, as no result will carry it.
    """
    if (limits := ctx.usage_limits) is None:
        return
    projected = copy.deepcopy(ctx.usage)
    projected.incr(_spent_earlier.get() or RequestUsage())
    projected.incr(uncounted)
    try:
        limits.check_tokens(projected)
        limits.check_cost(projected, warn_if_cost_unavailable=False)
    except UsageLimitExceeded:
        ctx.usage.incr(uncounted)
        raise


def settle_nested_usage(
    ctx: RunContext[Any], nested: NestedUsage, *, already_counted_requests: int = 0
) -> RequestUsage:
    """What the nested run counted in *nested*: its requests count in the run's `usage.requests` now.

    So `request_limit` keeps bounding summaries and judges. Its tokens and cost are returned, for the handler's
    `CompactionResult.usage`: core adds those to the run's usage. *already_counted_requests* is what the caller
    already counted in the run's usage as it went, such as a chunked summary's finished chunks, which this
    settle must not count again.
    """
    spent = nested.spent
    ctx.usage.requests += spent.requests - already_counted_requests
    return RequestUsage(
        input_tokens=spent.input_tokens,
        cache_write_tokens=spent.cache_write_tokens,
        cache_write_1h_tokens=spent.cache_write_1h_tokens,
        cache_read_tokens=spent.cache_read_tokens,
        output_tokens=spent.output_tokens,
        unmeasured_requests=spent.unmeasured_requests,
        output_reasoning_tokens=spent.output_reasoning_tokens,
        input_audio_tokens=spent.input_audio_tokens,
        cache_audio_read_tokens=spent.cache_audio_read_tokens,
        output_audio_tokens=spent.output_audio_tokens,
        audio_seconds=spent.audio_seconds,
        details=dict(spent.details),
        cost=spent.cost,
    )


def count_failed_nested_usage(ctx: RunContext[Any], nested: NestedUsage, *, already_counted_requests: int = 0) -> None:
    """Count everything a nested run that failed counted in *nested* in the run's usage, requests included.

    A failed nested run leaves no `CompactionResult` to carry its tokens, so they're counted here.
    *already_counted_requests* is what the caller already counted as it went, which must not count again.
    """
    ctx.usage.incr(nested.spent)
    ctx.usage.requests -= already_counted_requests


def is_smaller(
    ctx: RunContext[Any],
    strategy: str,
    messages: list[ModelMessage],
    result: CompactionResult,
    tokenizer: Callable[[str], int] | None,
) -> bool:
    """Whether *result* is estimated smaller than *messages*; when not, that's recorded on a `compact_messages` span.

    Compaction that wasn't asked for by hand runs to make the request smaller, so a handler leaves one that isn't to
    the next handler.
    """
    tokens_before = estimate_token_count(messages, tokenizer)
    tokens_after = estimate_token_count(result.messages, tokenizer)
    if tokens_after < tokens_before:
        return True
    with ctx.tracer.start_as_current_span(SPAN_NAME) as span:
        span.set_attributes(
            {
                'compaction.strategy': strategy,
                'compaction.skipped': 'not_smaller',
                'compaction.messages_before': len(messages),
                'compaction.messages_after': len(result.messages),
                'compaction.tokens_before': tokens_before,
                'compaction.tokens_after': tokens_after,
            }
        )
    return False


def declines_for_request_limit(
    ctx: RunContext[Any],
    strategy: str,
    request: CompactionRequest,
    tokenizer: Callable[[str], int] | None,
) -> bool:
    """Whether a compaction that spends model requests should leave the request to the next handler.

    It does, for one asked for automatically (any reason but `'manual'` and `'context_overflow'`), when the run's
    `request_limit` leaves no turn after the request being compacted once the compaction's own request is counted:
    running out of room means wrapping up, not summarizing. That's recorded on a `compact_messages` span. A compaction
    asked for by hand, or one that recovers from an overflow, goes ahead, and fails on the limit as any nested request
    would.
    """
    if request.reason in ('manual', 'context_overflow') or leaves_a_turn_after_nested_request(ctx):
        return False
    with ctx.tracer.start_as_current_span(SPAN_NAME) as span:
        span.set_attributes(
            {
                'compaction.strategy': strategy,
                'compaction.skipped': 'request_limit',
                'compaction.messages_before': len(request.messages),
                'compaction.tokens_before': estimate_token_count(request.messages, tokenizer),
            }
        )
    return True


def sum_usage(usages: Sequence[RequestUsage]) -> RequestUsage:
    """The usage of several handlers' model calls, as one `CompactionResult.usage`."""
    total = RequestUsage()
    for usage in usages:
        total.incr(usage)
    return total
