"""`FallbackCompaction` -- try compaction strategies until one succeeds."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING, Any

from opentelemetry.trace import NoOpTracer

from pydantic_ai.capabilities import AbstractCapability, CompactionModelRequest, CompactionRequest, CompactionResult
from pydantic_ai.exceptions import FallbackExceptionGroup, ModelAPIError, UnexpectedModelBehavior, UserError
from pydantic_ai.messages import ModelMessage
from pydantic_ai.models import AbstractModel, KnownModelName, Model, ModelRequestParameters
from pydantic_ai.tools import AgentDepsT, RunContext
from pydantic_ai.usage import RunUsage
from pydantic_ai_harness._durable import in_durable_context
from pydantic_ai_harness.compaction._background import BackgroundCompaction
from pydantic_ai_harness.compaction._context_window import DEFAULT_CONTEXT_WINDOW
from pydantic_ai_harness.compaction._handler import kept_tail_start, traced_compaction, trigger_fields_removed
from pydantic_ai_harness.compaction._nested import ComposingCompaction
from pydantic_ai_harness.compaction._shared import (
    BackgroundOutcome,
    compact_with_span,
    context_for_request,
    estimate_context_tokens,
    estimate_message_tokens,
    record_span_attributes,
    resolve_token_trigger,
    validate_token_trigger,
)

if TYPE_CHECKING:
    from opentelemetry.trace import Tracer

    from pydantic_ai.capabilities import WrapRunHandler
    from pydantic_ai.models import ModelRequestContext
    from pydantic_ai.run import AgentRunResult

MAX_BACKGROUND_COMPACTIONS = 8
"""How many conversations one `FallbackCompaction` holds a background compaction for; starting another cancels the oldest.

An application that never calls `discard_background_compaction` for a conversation that ended, such as a
long-lived agent serving one-shot runs, then holds a bounded number of history copies.
"""


@dataclass
class FallbackCompaction(ComposingCompaction[AgentDepsT]):
    """Try compaction strategies in order: the first one that compacts wins, and one that raises falls back.

    When compaction is requested, each strategy's `compact_history` is asked in turn. One that returns
    `None` leaves the request to the next. `fallback_on` defaults to model API errors, including an
    exhausted `FallbackModel`, and `UnexpectedModelBehavior`, such as a summary that failed its retries,
    which a strategy raises on a `'manual'` compaction; programming errors and usage limits pass through.
    The last matching exception is re-raised if every strategy fails. Entries must derive from
    `Exception`, so cancellation and other `BaseException` subclasses are never caught. It decides how
    to compact, not when: add `CompactionThreshold` to compact as the conversation grows.

    Under durable execution, a nested `SummarizingCompaction` computes its cutoff and bounded prompt
    chunks in workflow code and records each summary call as this capability's `summarize_strategy`
    operation; any other strategy with durable operations (`RelevanceCompaction`, `ResetCompaction`)
    runs as `compact_strategy`. Both require an explicit `id`. Every other strategy runs in workflow
    code.
    """

    strategy_id = 'fallback'

    fallback_chain: Sequence[AbstractCapability[AgentDepsT]]
    fallback_on: tuple[type[Exception], ...] = (ModelAPIError, FallbackExceptionGroup, UnexpectedModelBehavior)

    max_tokens: int | None = field(default=None, kw_only=True)
    """With `background_start`, the trigger it's a fraction of, in tokens. It doesn't trigger compaction itself.

    Without `background_start`, setting it raises `TypeError`: add `CompactionThreshold` to compact past a size.
    """

    max_fraction: float | None = field(default=None, kw_only=True)
    """With `background_start`, the trigger it's a fraction of, as a fraction of the model's window.

    Like `max_tokens`, it only sizes the background compaction, and needs `background_start`."""

    context_window: int | None = field(default=None, kw_only=True)
    """Window override in tokens, consulted only alongside `max_fraction`, with `background_start`."""

    fallback_context_window: int = field(default=DEFAULT_CONTEXT_WINDOW, kw_only=True)
    """Window assumed when the request model cannot be resolved, alongside `max_fraction`, with `background_start`."""

    tokenizer: Callable[[str], int] | None = field(default=None, kw_only=True)
    """Optional token counter; defaults to the built-in text estimate."""

    background_start: float | None = field(default=None, kw_only=True)
    """Experimental: start the first strategy in the background above this fraction of the trigger.

    `None` (the default) disables it. With `0.85`, the first strategy starts compacting a copy of the
    history once the context passes 85% of the `max_tokens` or `max_fraction` trigger, checked before each
    model request and at the end of each run, without blocking either; a run that ends already over the
    trigger starts none, and its next request compacts as usual. Its result is held, not applied,
    until the trigger fires (or `take_background_compaction()` is called); it then replaces the history it
    was made from, keeping every message added since verbatim. A result that no longer applies is dropped,
    and the chain runs as it would without this option. The work can outlive the run that started it, so
    call `discard_background_compaction()` when a conversation ends and `aclose()` when the agent is done
    with this instance. Not supported under durable execution.
    """

    _background: dict[str | None, BackgroundCompaction] = field(
        default_factory=dict[str | None, BackgroundCompaction], init=False, repr=False, compare=False
    )
    """The background compaction of each conversation, by `RunContext.conversation_id`."""

    _requested_with: dict[str | None, CompactionModelRequest] = field(
        default_factory=dict[str | None, CompactionModelRequest],
        init=False,
        repr=False,
        compare=False,
    )
    """The model and settings of each running run's latest request, by `RunContext.run_id`, which an earlier hook may
    have changed.

    `after_run` starts a background compaction with them, as the run's requests would have; a run that made no
    request starts none. By run, not conversation: concurrent runs on one conversation can be routed to different
    models, and each run's history goes to its own. `wrap_run` drops the run's entry however the run ends.
    """

    def __post_init__(self) -> None:
        self._reject_trigger_fields()
        validate_token_trigger(self.max_tokens, self.max_fraction, self.fallback_context_window, self.context_window)
        if self.background_start is not None:
            if not 0 < self.background_start < 1:
                raise ValueError('background_start must be greater than 0 and less than 1.')
            if self.max_tokens is None and self.max_fraction is None:
                raise ValueError('background_start needs a max_tokens or max_fraction trigger.')
        if not self.fallback_chain:
            raise ValueError('fallback_chain must not be empty.')
        if not self.fallback_on:
            raise ValueError('fallback_on must not be empty.')
        if not all(_is_exception_type(exception) for exception in self.fallback_on):
            raise ValueError('fallback_on must contain only Exception subclasses.')

    def _reject_trigger_fields(self) -> None:
        """Without `background_start`, the trigger fields have nothing to size, and `CompactionThreshold` triggers."""
        if self.background_start is not None:
            return
        given = [
            name
            for name, value in (
                ('max_tokens', self.max_tokens),
                ('max_fraction', self.max_fraction),
                ('context_window', self.context_window),
            )
            if value is not None
        ]
        if self.fallback_context_window != DEFAULT_CONTEXT_WINDOW:
            given.append('fallback_context_window')
        if given:
            raise trigger_fields_removed('FallbackCompaction', given)

    @property
    def background_conversations(self) -> frozenset[str | None]:
        """The conversations a background compaction is running or held for, by `RunContext.conversation_id`."""
        return frozenset(self._background)

    async def take_background_compaction(
        self,
        messages: list[ModelMessage],
        *,
        model: Model | KnownModelName | str,
        conversation_id: str | None,
        tracer: Tracer | None = None,
    ) -> list[ModelMessage] | None:
        """Outside a run, *messages* with the conversation's background compaction applied, or `None`.

        Waits for a compaction still running. Returns `None` when there is none, or when it no longer
        applies to *messages* and *model*, in which case it is dropped; the caller then compacts as it
        would have. A compaction that applies emits a `compact_messages` span on
        *tracer*. The conversation holds no background compaction afterwards.
        """
        from pydantic_ai.models import infer_model

        resolved = infer_model(model) if isinstance(model, str) else model
        taken, outcome = await self._take_background(messages, resolved, conversation_id)
        if taken is None:
            return None
        held, result = taken
        ctx = RunContext[None](
            deps=None,
            model=resolved,
            usage=RunUsage(),
            conversation_id=conversation_id,
            tracer=tracer if tracer is not None else NoOpTracer(),
        )

        async def applied() -> list[ModelMessage]:
            record_span_attributes({'compaction.handler': result.handler})
            return held

        return await compact_with_span(
            ctx,
            strategy=self.strategy_id,
            messages=messages,
            compact=applied,
            tokenizer=self.tokenizer,
            background=outcome,
        )

    async def discard_background_compaction(self, conversation_id: str | None) -> None:
        """Cancel the conversation's background compaction, if any, and drop its result."""
        job = self._background.pop(conversation_id, None)
        if job is not None:
            await job.cancel()

    async def aclose(self) -> None:
        """Cancel every background compaction this instance is running, and drop the held results."""
        jobs = list(self._background.values())
        self._background.clear()
        for job in jobs:
            await job.cancel()

    def _nested_strategies(self) -> Sequence[AbstractCapability[AgentDepsT]]:
        return self.fallback_chain

    def _handled_errors(self) -> tuple[type[Exception], ...]:
        return self.fallback_on

    async def compact_history(self, ctx: RunContext[AgentDepsT], request: CompactionRequest) -> CompactionResult | None:
        """The first strategy's compaction that doesn't decline or raise `fallback_on`; a `focus` reaches each one.

        With `background_start`, a held background compaction that still applies is used instead.
        """
        return await traced_compaction(
            ctx,
            strategy=self.strategy_id,
            request=request,
            compact=lambda: self._compact(ctx, request),
            tokenizer=self.tokenizer,
        )

    async def _compact(self, ctx: RunContext[AgentDepsT], request: CompactionRequest) -> CompactionResult | None:
        if self.background_start is not None:
            taken, outcome = await self._take_background(
                request.messages,
                request.conversation_request.model,
                ctx.conversation_id,
                request.conversation_request.parameters,
            )
            if outcome is not None:
                record_span_attributes({'compaction.background': outcome})
            if taken is not None:
                held, result = taken
                return CompactionResult(
                    messages=held,
                    part=result.part,
                    handler=result.handler,
                    kept_from=kept_tail_start(held, request.messages, result.part),
                    usage=result.usage,
                    metadata=result.metadata,
                )
        last_error: Exception | None = None
        for index in range(len(self.fallback_chain)):
            try:
                result = await self._compact_nested(index, ctx, request)
            except self.fallback_on as error:
                last_error = error
                continue
            if result is not None:
                return result
        if last_error is not None:
            raise last_error
        return None

    async def before_model_request(
        self,
        ctx: RunContext[AgentDepsT],
        request_context: ModelRequestContext,
    ) -> ModelRequestContext:
        """With `background_start`, start a background compaction once the context passes it."""
        if self.background_start is None:
            return request_context
        trigger = resolve_token_trigger(
            self.max_tokens, self.max_fraction, request_context.model, self.fallback_context_window, self.context_window
        )
        assert trigger is not None, 'a background compaction needs a trigger'
        messages: list[ModelMessage] = list(ctx.messages)
        parameters = request_context.model_request_parameters
        tokens = estimate_context_tokens(messages, self.tokenizer, model_request_parameters=parameters)
        # The request's model and settings, which an earlier hook may have changed: a background summary is written
        # with them, as a blocking one would be.
        request_ctx = context_for_request(ctx, request_context)
        conversation = CompactionModelRequest(
            model=request_context.model, settings=request_context.model_settings, parameters=ModelRequestParameters()
        )
        self._requested_with[ctx.run_id] = conversation
        if tokens <= trigger:
            await self._check_background(messages, tokens, trigger, request_ctx, conversation)
        return request_context

    async def before_run(self, ctx: RunContext[AgentDepsT]) -> None:
        """Reject background compaction, and a nested durable strategy without an `id`, in a durable run."""
        if self.background_start is not None and in_durable_context(ctx):
            raise UserError(
                '`FallbackCompaction(background_start=...)` cannot be used inside a durable workflow or flow: '
                'the background compaction outlives the step that starts it, so it is not recorded and would '
                'repeat on replay. Leave `background_start` unset under durable execution.'
            )
        self._check_durable_id(ctx)

    async def wrap_run(self, ctx: RunContext[AgentDepsT], *, handler: WrapRunHandler) -> AgentRunResult[Any]:
        """Drop the run's latest request route when the run ends, including on an error or cancellation."""
        try:
            return await handler()
        finally:
            self._requested_with.pop(ctx.run_id, None)

    async def after_run(self, ctx: RunContext[AgentDepsT], *, result: AgentRunResult[Any]) -> AgentRunResult[Any]:
        """Start a background compaction for the finished history, so it can finish before the next run."""
        conversation = self._requested_with.get(ctx.run_id)
        if self.background_start is not None and conversation is not None:
            ctx = replace(ctx, model=conversation.model, model_settings=conversation.settings)
            trigger = resolve_token_trigger(
                self.max_tokens, self.max_fraction, ctx.model, self.fallback_context_window, self.context_window
            )
            messages = result.all_messages()
            tokens = estimate_context_tokens(messages, self.tokenizer)
            if trigger is not None and tokens <= trigger:
                await self._check_background(messages, tokens, trigger, ctx, conversation)
        return result

    async def _check_background(
        self,
        messages: list[ModelMessage],
        tokens: int,
        trigger: int,
        ctx: RunContext[AgentDepsT],
        conversation: CompactionModelRequest,
    ) -> None:
        """Below the trigger: start a background compaction above `background_start`, and drop a stale one.

        A held compaction whose conversation was rewritten (same first message, different history) or
        moved to another model is dropped at once. One for a history that starts elsewhere is left for
        its owner: a side run, such as one started with an empty `message_history`, can share the
        conversation ID. Above `background_start` any mismatch is replaced by a fresh start.
        """
        assert self.background_start is not None, 'only called with `background_start`'
        job = self._background.get(ctx.conversation_id)
        if job is not None and job.matches(messages, ctx.model):
            return
        if tokens <= trigger * self.background_start:
            if job is not None and job.same_start(messages):
                await self.discard_background_compaction(ctx.conversation_id)
            return
        # The job this one replaces frees its own slot.
        while len(self._background) - (ctx.conversation_id in self._background) >= MAX_BACKGROUND_COMPACTIONS:
            await self.discard_background_compaction(next(iter(self._background)))
        # Replace and register without awaiting in between, so a concurrent run on the same conversation
        # replaces this one in turn instead of being overwritten untracked.
        replaced = self._background.pop(ctx.conversation_id, None)
        self._background[ctx.conversation_id] = BackgroundCompaction.start(
            self.fallback_chain[0], messages, ctx, conversation
        )
        if replaced is not None:
            await replaced.cancel()

    async def _take_background(
        self,
        messages: list[ModelMessage],
        model: AbstractModel,
        conversation_id: str | None,
        parameters: ModelRequestParameters | None = None,
    ) -> tuple[tuple[list[ModelMessage], CompactionResult] | None, BackgroundOutcome | None]:
        """Take the conversation's background compaction, waiting for it, and apply it when it still holds.

        Returns the history with it applied, and the strategy's result it was made from. What writing it cost
        already counts in the run that started it, so the result carries no usage, used or not.

        It holds when the history only grew since it started, on the same model, and the compacted
        history, the messages added since included, fits under the trigger.
        """
        job = self._background.get(conversation_id)
        if job is None:
            return None, None
        if not job.matches(messages, model):
            await self.discard_background_compaction(conversation_id)
            return None, 'stale'
        # Still tracked while it runs, so `aclose()` can cancel it; a cancelled caller leaves it for a later request.
        compacted = await job.result()
        if self._background.get(conversation_id) is job:
            del self._background[conversation_id]
        if compacted is None:
            return None, 'failed'
        held = job.applied_to(compacted.messages, messages)
        trigger = resolve_token_trigger(
            self.max_tokens, self.max_fraction, model, self.fallback_context_window, self.context_window
        )
        assert trigger is not None, 'a background compaction needs a trigger'
        reclaimed = _reclaimed_tokens(messages, held, self.tokenizer)
        tokens = estimate_context_tokens(messages, self.tokenizer, model_request_parameters=parameters) - reclaimed
        if reclaimed <= 0 or tokens > trigger:
            return None, 'stale'
        return (held, compacted), 'used'


def _reclaimed_tokens(
    messages: Sequence[ModelMessage], held: Sequence[ModelMessage], tokenizer: Callable[[str], int] | None
) -> int:
    """How many tokens swapping *held* in for *messages* takes off the anchored estimate of *messages*.

    The tail the two share is left out, and what each has before it is measured with
    `estimate_message_tokens`, so the region the compaction replaced is counted from the usage
    reported within it, as the anchored estimate counted it, rather than from its text alone: the
    text estimate prices content the provider bills heavily, such as an image, far below the anchor.
    Usage spanning into the shared tail measures part of it, so it isn't credited, and neither is a
    region's share of the request overhead the first usage measured. Those stay counted, as the text
    estimate counted them.
    """
    shared = 0
    while shared < min(len(messages), len(held)) and messages[-1 - shared] == held[-1 - shared]:
        shared += 1
    replaced = estimate_message_tokens(messages[: len(messages) - shared], tokenizer)
    replacement = estimate_message_tokens(held[: len(held) - shared], tokenizer)
    return sum(replaced) - sum(replacement)


def _is_exception_type(value: object) -> bool:
    return isinstance(value, type) and issubclass(value, Exception)
