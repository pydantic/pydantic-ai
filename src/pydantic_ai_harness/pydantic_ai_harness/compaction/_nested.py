"""Run the strategies a composing compaction capability nests, recording the ones with durable operations.

A strategy nested in `TieredCompaction` or `FallbackCompaction` is not registered on the agent, so its own
`@durable_operation` methods (such as `SummarizingCompaction._summarize`) don't bind. The composite runs in
workflow code: a nested `SummarizingCompaction` computes its cutoff and bounded prompt chunks in workflow code
and checkpoints only each summary request via `summarize_strategy`; any other nested strategy with durable
operations runs via `compact_strategy`. Every other strategy, receipts and all, stays in workflow code.
"""

from __future__ import annotations

from collections.abc import Sequence
from contextvars import ContextVar
from dataclasses import dataclass, replace
from functools import cache
from typing import Any, ClassVar

from typing_extensions import TypeIs

from pydantic_ai.capabilities import (
    AbstractCapability,
    CompactionModelRequest,
    CompactionRequest,
    CompactionResult,
    durable_operation,
)
from pydantic_ai.durable_exec import DurableRunContext
from pydantic_ai.durable_exec._capability_operation import get_durable_operation_marker
from pydantic_ai.exceptions import (
    AgentRunError,
    FallbackExceptionGroup,
    ModelAPIError,
    UnexpectedModelBehavior,
    UserError,
)
from pydantic_ai.messages import CompactionReason, ModelMessage
from pydantic_ai.models import Model, ModelRequestParameters
from pydantic_ai.settings import ModelSettings
from pydantic_ai.tools import AgentDepsT, RunContext
from pydantic_ai.usage import RequestUsage
from pydantic_ai_harness._durable import in_durable_context
from pydantic_ai_harness._inherited_settings import inherit_run_model_settings, inherited_settings_adapter
from pydantic_ai_harness.compaction._handler import (
    context_for_compaction,
    current_spent_earlier,
    is_manual,
    latest_compaction,
    spent_earlier,
    sum_usage,
    untraced,
)
from pydantic_ai_harness.compaction._summarizing_compaction import SummarizingCompaction, run_summary_prompt
from pydantic_ai_harness.compaction._summary import WrittenSummary

_DOCS_URL = 'https://pydantic.dev/docs/ai/harness/compaction/#nested-strategies-under-durable-execution'

_route: ContextVar[tuple[ComposingCompaction[Any], tuple[int, ...]] | None] = ContextVar(
    'pydantic_ai_harness.compaction.nested_route', default=None
)
"""The outermost composite and the path to the composite running now, while a nested composite runs."""


_RECORDED_ATTRIBUTES = ('status_code', 'model_name')
"""The only exception attributes a failure keeps: provider bodies and messages stay out of workflow history."""


@dataclass
class StrategyFailure:
    """An exception a nested strategy raised that its composite handles, returned from the operation as data.

    Raised inside a durable unit, the exception would reach workflow code as the engine's own error type
    (an `ActivityError` under Temporal) and be retried, so the composite could no longer match it against
    `fallback_on`. `restore` turns it back into an instance of the original class.
    """

    error_types: list[str]
    """The `module:qualname` of the exception's class and its bases, most specific first."""

    attributes: dict[str, Any]
    """The exception's instance attributes, `None` except `_RECORDED_ATTRIBUTES` like `ModelHTTPError.status_code`."""

    exceptions: list[StrategyFailure]
    """The exceptions of an exception group, like `FallbackExceptionGroup`."""

    @classmethod
    def record(cls, error: BaseException) -> StrategyFailure:
        return cls(
            error_types=[_name(base) for base in type(error).__mro__[:-2]],
            attributes={
                key: value if key in _RECORDED_ATTRIBUTES and isinstance(value, int | str) else None
                for key, value in vars(error).items()
            },
            exceptions=[cls.record(inner) for inner in _group_exceptions(error)],
        )

    def restore(self, handled: tuple[type[Exception], ...] = ()) -> Exception:
        """An instance of the recorded class, or of its nearest base that can be rebuilt.

        Classes resolve only against *handled*, the composite's `fallback_on`, the framework's
        `AgentRunError`s and their subclasses, never by import, so one defined in a function still matches.
        """
        known = {_name(cls): cls for cls in _subclasses((*handled, AgentRunError))}
        message = f'`{self.error_types[0]}` raised in a durable compaction operation'
        for name in self.error_types:
            cls = known.get(name)
            if cls is None:
                continue
            if issubclass(cls, BaseExceptionGroup):
                return cls(message, [failure.restore(handled) for failure in self.exceptions])
            try:
                error = cls.__new__(cls)
            except TypeError:
                # A class whose `__new__` needs arguments of its own can't be rebuilt from the record: try a base.
                continue
            Exception.__init__(error, message)
            vars(error).update(self.attributes, message=message)
            return error
        return Exception(message)


def _name(cls: type) -> str:
    return f'{cls.__module__}:{cls.__qualname__}'


def _subclasses(roots: Sequence[type[Exception]]) -> set[type[Exception]]:
    found: set[type[Exception]] = set()
    pending = list(roots)
    while pending:
        cls = pending.pop()
        if cls not in found:
            found.add(cls)
            pending.extend(cls.__subclasses__())
    return found


def _group_exceptions(error: BaseException) -> list[BaseException]:
    if not isinstance(error, BaseExceptionGroup):
        return []
    group: BaseExceptionGroup[BaseException] = error  # pyright: ignore[reportUnknownVariableType]
    return list(group.exceptions)


def _has_durable_operations(strategy: object) -> bool:
    """Whether *strategy* is a capability with `@durable_operation` methods of its own."""
    return _declares_durable_operations(type(strategy))


@cache
def _declares_durable_operations(cls: type) -> bool:
    # Base hooks carry a marker on `AbstractCapability` itself; only methods a class marks count.
    return issubclass(cls, AbstractCapability) and any(
        (marker := get_durable_operation_marker(member)) is not None and not marker.base_hook
        for klass in cls.__mro__
        for member in vars(klass).values()
    )


def _dispatches(ctx: RunContext[Any], capability_id: str | None, operation: str) -> bool:
    """Whether the run installed a durable dispatcher for *capability_id*'s *operation*."""
    # Read like `durable_operation_dispatch` does, tolerating a stand-in context that has no dispatchers.
    operations: dict[tuple[str, str], object] | None = getattr(ctx, '_durable_operations', None)
    return operations is not None and capability_id is not None and (capability_id, operation) in operations


def _is_composite(strategy: AbstractCapability[AgentDepsT]) -> TypeIs[ComposingCompaction[AgentDepsT]]:
    # The typed input lets the guard keep the type parameter, which a plain `isinstance` loses to `Unknown`.
    return isinstance(strategy, ComposingCompaction)


def _is_summarizer(strategy: AbstractCapability[AgentDepsT]) -> TypeIs[SummarizingCompaction[AgentDepsT]]:
    return isinstance(strategy, SummarizingCompaction)


def _is_model(model: object) -> TypeIs[Model[Any]]:
    return isinstance(model, Model)


def _restore_result(result: CompactionResult, given: Sequence[ModelMessage]) -> CompactionResult:
    """Re-attach live kept messages from *given* and point `result.part` at its object in `result.messages`."""
    messages = list(result.messages)
    if result.kept_from is not None:  # pragma: no branch
        kept = len(messages) - result.kept_from
        if 0 < kept <= len(given):  # pragma: no branch
            messages[result.kept_from :] = given[-kept:]
    latest = latest_compaction(messages)
    part = latest[1] if latest is not None and latest[1] == result.part else result.part  # pragma: no branch
    return replace(result, messages=messages, part=part)


def _with_model_settings(ctx: RunContext[AgentDepsT], settings: ModelSettings | None) -> RunContext[AgentDepsT]:
    """Expose *settings* on a `DurableRunContext` rebuilt without `model_settings`, for `context_for_compaction`."""
    if isinstance(ctx, DurableRunContext):
        ctx.__dict__['__dataclass_fields__'] = dict(object.__getattribute__(ctx, '__dataclass_fields__'))
        ctx.__dict__['model_settings'] = settings
        ctx._expose_field('model_settings')  # pyright: ignore[reportPrivateUsage]
    return ctx


class ComposingCompaction(AbstractCapability[AgentDepsT]):
    """Base of the compaction capabilities that run nested strategies, recording those with durable operations."""

    # Anonymous composites still build under durable execution; `before_run` asks for an `id` only when one
    # holds a strategy whose operations need recording.
    _durable_operations_need_id: ClassVar[bool] = False

    def _nested_strategies(self) -> Sequence[AbstractCapability[AgentDepsT]]:
        raise NotImplementedError  # pragma: no cover

    def _handled_errors(self) -> tuple[type[Exception], ...]:
        """The exceptions this composite handles when a nested strategy raises them."""
        raise NotImplementedError  # pragma: no cover

    def _holds_durable_strategy(self) -> bool:
        return any(
            strategy._holds_durable_strategy() if _is_composite(strategy) else _has_durable_operations(strategy)
            for strategy in self._nested_strategies()
        )

    def _check_durable_id(self, ctx: RunContext[AgentDepsT]) -> None:
        """Ask for an `id` when a durable run would record a nested strategy under it and there is none."""
        if self.id is None and self._holds_durable_strategy() and in_durable_context(ctx):
            name = type(self).__name__
            raise UserError(
                f'`{name}` holds a strategy with durable operations, such as `SummarizingCompaction`, so under '
                f'durable execution it records that strategy under its own `id`, and it has none. Pass a stable '
                f'`{name}(..., id=...)` and keep it fixed while workflows are live. See {_DOCS_URL}'
            )

    def _strategy_at(self, path: Sequence[int]) -> AbstractCapability[AgentDepsT]:
        parent: ComposingCompaction[AgentDepsT] = self
        for index in path[:-1]:
            child = parent._nested_strategies()[index]
            assert _is_composite(child), 'a nested path only passes through composites'
            parent = child
        return parent._nested_strategies()[path[-1]]

    async def _compact_nested(
        self, index: int, ctx: RunContext[AgentDepsT], request: CompactionRequest
    ) -> CompactionResult | None:
        """Compact with the nested strategy at *index*, through a durable operation when it has its own.

        A nested `SummarizingCompaction` prepares its cutoff and bounded prompt chunks in workflow code and
        records only each prompt call via `summarize_strategy`. Any other strategy with durable operations runs
        via `compact_strategy`. Without a durable dispatcher the strategy runs inline.
        """
        strategy = self._nested_strategies()[index]
        route = _route.get()
        root, path = (self, (index,)) if route is None else (route[0], (*route[1], index))
        if _is_composite(strategy):
            token = _route.set((root, path))
            try:
                return await strategy.compact_history(ctx, request)
            finally:
                _route.reset(token)
        if _is_summarizer(strategy) and _dispatches(ctx, root.id, 'summarize_strategy'):
            return await root._compact_nested_summarizer(ctx, strategy, path, request)
        if not _has_durable_operations(strategy) or not _dispatches(ctx, root.id, 'compact_strategy'):
            return await strategy.compact_history(ctx, request)
        conversation = request.conversation_request
        result = await root._compact_strategy(
            context_for_compaction(ctx, request),
            list(path),
            request.reason,
            request.messages,
            focus=request.focus,
            model_settings=inherit_run_model_settings(conversation.settings),
            spent=current_spent_earlier(),
        )
        if isinstance(result, StrategyFailure):
            raise result.restore(root._handled_errors_along(path))
        return None if result is None else _restore_result(result, request.messages)

    async def _compact_nested_summarizer(
        self,
        ctx: RunContext[AgentDepsT],
        strategy: SummarizingCompaction[AgentDepsT],
        path: Sequence[int],
        request: CompactionRequest,
    ) -> CompactionResult | None:
        """Run *strategy*'s cutoff, chunking, and assembly in workflow code, checkpointing only prompt calls."""
        compaction_ctx = context_for_compaction(ctx, request)
        handled = self._summary_handled_errors(path, request.reason)

        async def run_prompt(
            prompt: str, inherited_settings: dict[str, object] | None, spent: RequestUsage | None
        ) -> WrittenSummary:
            prior = [usage for usage in (current_spent_earlier(), spent) if usage is not None]
            outcome = await self._summarize_strategy(
                compaction_ctx,
                list(path),
                prompt,
                request.reason,
                inherited_settings=inherited_settings,
                spent=sum_usage(prior) if prior else None,
            )
            if isinstance(outcome, StrategyFailure):
                raise outcome.restore(handled)
            return outcome

        return await strategy._compact(compaction_ctx, request, run_prompt=run_prompt)  # pyright: ignore[reportPrivateUsage]

    def _handled_errors_along(self, path: Sequence[int]) -> tuple[type[Exception], ...]:
        """The errors this composite and every composite on *path* below it handle.

        A nested strategy's error can be handled by any composite it sits in, like a `FallbackCompaction` around
        the `TieredCompaction` whose tier raised, so the operation captures any of them.
        """
        handled = list(self._handled_errors())
        composite: ComposingCompaction[AgentDepsT] = self
        for index in path[:-1]:
            child = composite._nested_strategies()[index]
            assert _is_composite(child), 'a nested path only passes through composites'
            composite = child
            handled.extend(composite._handled_errors())
        return tuple(dict.fromkeys(handled))

    def _summary_handled_errors(self, path: Sequence[int], reason: CompactionReason) -> tuple[type[Exception], ...]:
        """Errors captured as `StrategyFailure` for a nested summarizer: composites' plus its auto-skip errors."""
        handled = self._handled_errors_along(path)
        if is_manual(reason):
            return handled
        return tuple(dict.fromkeys((*handled, UnexpectedModelBehavior, ModelAPIError, FallbackExceptionGroup)))

    @durable_operation('summarize_strategy')
    async def _summarize_strategy(
        self,
        ctx: RunContext[AgentDepsT],
        path: list[int],
        prompt: str,
        reason: CompactionReason,
        *,
        inherited_settings: dict[str, object] | None = None,
        spent: RequestUsage | None = None,
    ) -> WrittenSummary | StrategyFailure:
        """Run one bounded summary *prompt* for the nested `SummarizingCompaction` at *path*."""
        strategy = self._strategy_at(path)
        assert _is_summarizer(strategy), '`summarize_strategy` only runs a `SummarizingCompaction`'
        handled = self._summary_handled_errors(path, reason)
        try:
            return await run_summary_prompt(
                strategy,
                ctx,
                prompt,
                inherited_settings=inherited_settings,
                uncounted_usage=spent,
            )
        except handled as error:
            return StrategyFailure.record(error)

    @durable_operation('compact_strategy')
    async def _compact_strategy(
        self,
        ctx: RunContext[AgentDepsT],
        path: list[int],
        reason: CompactionReason,
        messages: list[ModelMessage],
        *,
        focus: str | None = None,
        model_settings: dict[str, object] | None = None,
        spent: RequestUsage | None = None,
    ) -> CompactionResult | StrategyFailure | None:
        """The nested strategy at *path*'s compaction of *messages*, as a durable operation of this capability.

        *path* holds the strategy's index in each composite from this one down, so it names the same strategy
        on every replay of the same configuration.
        """
        strategy = self._strategy_at(path)
        model = ctx.model
        assert _is_model(model), 'a compaction is for a request-response model'
        settings = inherited_settings_adapter().validate_python(model_settings) if model_settings else None
        ctx = _with_model_settings(ctx, settings)
        request = CompactionRequest(
            reason=reason,
            messages=messages,
            conversation_request=CompactionModelRequest(
                model=model,
                settings=settings,
                parameters=ModelRequestParameters(),
            ),
            focus=focus,
        )
        handled = self._handled_errors_along(path)
        try:
            with untraced(), spent_earlier([spent] if spent is not None else ()):
                return await strategy.compact_history(ctx, request)
        except handled as error:
            return StrategyFailure.record(error)
