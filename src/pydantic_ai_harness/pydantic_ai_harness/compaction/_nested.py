"""Run the strategies a composing compaction capability nests, recording the ones with durable operations.

A strategy nested in `TieredCompaction` or `FallbackCompaction` is not registered on the agent, so its own
`@durable_operation` methods (the summary call of `SummarizingCompaction`) don't bind. The composite runs in
workflow code, and calls each nested strategy that has durable operations through its own `compact_strategy`
operation instead, naming the strategy by its path of indices from the outermost composite registered on the
agent. Every other strategy, receipts and all, still runs in workflow code.
"""

from __future__ import annotations

from collections.abc import Sequence
from contextvars import ContextVar
from dataclasses import dataclass
from typing import Any, ClassVar

from typing_extensions import TypeIs

from pydantic_ai.capabilities import AbstractCapability, durable_operation
from pydantic_ai.exceptions import UserError
from pydantic_ai.messages import ModelMessage
from pydantic_ai.tools import AgentDepsT, RunContext
from pydantic_ai_harness._durable import in_durable_context
from pydantic_ai_harness.compaction._shared import CompactionStrategy, has_durable_operations

_DOCS_URL = 'https://pydantic.dev/docs/ai/harness/compaction/#nested-strategies-under-durable-execution'

_route: ContextVar[tuple[ComposingCompaction[Any], tuple[int, ...]] | None] = ContextVar(
    'pydantic_ai_harness.compaction.nested_route', default=None
)
"""The outermost composite and the path to the composite running now, while a nested composite runs."""


@dataclass
class StrategyFailure:
    """An exception a nested strategy raised that its composite handles, returned from the operation as data.

    Raised inside a durable unit, the exception would reach workflow code as the engine's own error type
    (an `ActivityError` under Temporal) and be retried, so the composite could no longer match it against
    `skip_on` or `fallback_on`.
    """

    error_types: list[str]
    """The qualified names of the exception's class and its bases, most specific first."""

    message: str


class RecordedStrategyError(Exception):
    """A nested strategy's exception, raised again in workflow code from its recorded `StrategyFailure`."""

    def __init__(self, failure: StrategyFailure) -> None:
        super().__init__(f'{failure.error_types[0]}: {failure.message}')
        self.failure = failure


def _is_composite(
    strategy: CompactionStrategy[AgentDepsT] | ComposingCompaction[AgentDepsT],
) -> TypeIs[ComposingCompaction[AgentDepsT]]:
    # The union input lets the guard keep the type parameter, which a plain `isinstance` loses to `Unknown`.
    return isinstance(strategy, ComposingCompaction)


def _qualified_name(cls: type) -> str:
    return f'{cls.__module__}.{cls.__qualname__}'


def error_type_name(error: Exception) -> str:
    """The qualified name of the exception *error* stands for, a recorded one's original included."""
    if isinstance(error, RecordedStrategyError):
        return error.failure.error_types[0]
    return _qualified_name(type(error))


def matches(error: Exception, types: tuple[type[Exception], ...]) -> bool:
    """Whether *error* is one of *types*, or a recorded exception that was."""
    if isinstance(error, types):
        return True
    return isinstance(error, RecordedStrategyError) and any(
        _qualified_name(cls) in error.failure.error_types for cls in types
    )


class ComposingCompaction(AbstractCapability[AgentDepsT]):
    """Base of the compaction capabilities that run nested strategies, recording those with durable operations."""

    # Anonymous composites still build under durable execution; `before_run` asks for an `id` only when one
    # holds a strategy whose operations need recording.
    _durable_operations_need_id: ClassVar[bool] = False

    def _nested_strategies(self) -> Sequence[CompactionStrategy[AgentDepsT]]:
        raise NotImplementedError

    def _handled_errors(self) -> tuple[type[Exception], ...]:
        """The exceptions this composite handles when a nested strategy raises them."""
        raise NotImplementedError

    def _holds_durable_strategy(self) -> bool:
        return any(
            strategy._holds_durable_strategy() if _is_composite(strategy) else has_durable_operations(strategy)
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

    async def _compact_nested(
        self, index: int, messages: list[ModelMessage], ctx: RunContext[AgentDepsT], *, handle_errors: bool
    ) -> list[ModelMessage]:
        """Compact with the nested strategy at *index*, through a durable operation when it has its own.

        With *handle_errors*, an exception from `_handled_errors` raised in the operation comes back as a
        `RecordedStrategyError`, which `matches` the same types.
        """
        strategy = self._nested_strategies()[index]
        route = _route.get()
        root, path = (self, (index,)) if route is None else (route[0], (*route[1], index))
        if _is_composite(strategy):
            token = _route.set((root, path))
            try:
                return await strategy.compact(messages, ctx)
            finally:
                _route.reset(token)
        if not has_durable_operations(strategy):
            return await strategy.compact(messages, ctx)
        result = await root._compact_strategy(ctx, list(path), messages, handle_errors)
        if isinstance(result, StrategyFailure):
            raise RecordedStrategyError(result)
        return result

    @durable_operation('compact_strategy')
    async def _compact_strategy(
        self, ctx: RunContext[AgentDepsT], path: list[int], messages: list[ModelMessage], handle_errors: bool
    ) -> list[ModelMessage] | StrategyFailure:
        """The nested strategy at *path*'s compaction of *messages*, as a durable operation of this capability.

        *path* holds the strategy's index in each composite from this one down, so it names the same strategy
        on every replay of the same configuration.
        """
        parent: ComposingCompaction[AgentDepsT] = self
        for index in path[:-1]:
            child = parent._nested_strategies()[index]
            assert _is_composite(child), 'a nested path only passes through composites'
            parent = child
        strategy = parent._nested_strategies()[path[-1]]
        handled = parent._handled_errors() if handle_errors else ()
        try:
            return await strategy.compact(messages, ctx)
        except handled as error:
            return StrategyFailure([_qualified_name(cls) for cls in type(error).__mro__[:-2]], str(error))
