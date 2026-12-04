"""Run the strategies a composing compaction capability nests, recording the ones with durable operations.

A strategy nested in `TieredCompaction` or `FallbackCompaction` is not registered on the agent, so its own
`@durable_operation` methods (the summary call of `SummarizingCompaction`) don't bind. The composite runs in
workflow code, and calls each nested strategy that has durable operations through its own `compact_strategy`
operation instead, naming the strategy by its path of indices from the outermost composite registered on the
agent. Every other strategy, receipts and all, still runs in workflow code.
"""

from __future__ import annotations

import importlib
import json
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
    `skip_on` or `fallback_on`. `restore` turns it back into an instance of the original class.
    """

    error_types: list[str]
    """The `module:qualname` of the exception's class and its bases, most specific first."""

    args: list[Any]
    """The exception's JSON-serializable `args`."""

    attributes: dict[str, Any]
    """The exception's JSON-serializable instance attributes, like `ModelHTTPError.status_code`."""

    exceptions: list[StrategyFailure]
    """The exceptions of an exception group, like `FallbackExceptionGroup`."""

    message: str
    """An exception group's message."""

    @classmethod
    def record(cls, error: BaseException) -> StrategyFailure:
        return cls(
            error_types=[f'{base.__module__}:{base.__qualname__}' for base in type(error).__mro__[:-2]],
            args=[arg for arg in error.args if _is_json(arg)],
            attributes={key: value for key, value in vars(error).items() if _is_json(value)},
            exceptions=[cls.record(inner) for inner in _group_exceptions(error)],
            message=error.message if isinstance(error, BaseExceptionGroup) else '',
        )

    def restore(self, handled: tuple[type[Exception], ...] = ()) -> Exception:
        """An instance of the recorded class, or of its nearest base that can be rebuilt.

        A class in *handled*, the composite's `skip_on` or `fallback_on`, is found by name even when it
        can't be imported, like one defined in a function, so the composite still matches the exception.
        Walking the recorded bases finds it for a subclass that can't be rebuilt either.
        """
        by_name = {f'{cls.__module__}:{cls.__qualname__}': cls for cls in handled}
        for name in self.error_types:
            cls = by_name.get(name) or _exception_class(name)
            if cls is None:
                continue
            if issubclass(cls, BaseExceptionGroup):
                return cls(self.message, [failure.restore() for failure in self.exceptions])
            try:
                error = cls.__new__(cls)
            except TypeError:
                # A class whose `__new__` needs arguments of its own can't be rebuilt from the record: try a base.
                continue
            Exception.__init__(error, *self.args)
            vars(error).update(self.attributes)
            return error
        return Exception(*self.args)  # pragma: no cover


def _group_exceptions(error: BaseException) -> list[BaseException]:
    if not isinstance(error, BaseExceptionGroup):
        return []
    group: BaseExceptionGroup[BaseException] = error  # pyright: ignore[reportUnknownVariableType]
    return list(group.exceptions)


def _dispatches(ctx: RunContext[Any], capability_id: str | None) -> bool:
    """Whether the run installed a durable dispatcher for *capability_id*'s `compact_strategy` operation."""
    # Read like `durable_operation_dispatch` does, tolerating a stand-in context that has no dispatchers.
    operations: dict[tuple[str, str], object] | None = getattr(ctx, '_durable_operations', None)
    return operations is not None and capability_id is not None and (capability_id, 'compact_strategy') in operations


def _is_json(value: object) -> bool:
    try:
        json.dumps(value)
    except (TypeError, ValueError):
        return False
    return True


def _exception_class(name: str) -> type[Exception] | None:
    module_name, _, qualname = name.partition(':')
    try:
        value: object = importlib.import_module(module_name)
        for attribute in qualname.split('.'):
            value = getattr(value, attribute)
    except (ImportError, AttributeError):
        return None
    return value if isinstance(value, type) and issubclass(value, Exception) else None


def _is_composite(
    strategy: CompactionStrategy[AgentDepsT] | ComposingCompaction[AgentDepsT],
) -> TypeIs[ComposingCompaction[AgentDepsT]]:
    # The union input lets the guard keep the type parameter, which a plain `isinstance` loses to `Unknown`.
    return isinstance(strategy, ComposingCompaction)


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

        With *handle_errors*, an exception from `_handled_errors` raised in the operation comes back as data
        and is raised again here as its original class. Without a durable dispatcher for the operation the
        strategy runs inline, as it would outside durable execution.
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
        if not has_durable_operations(strategy) or not _dispatches(ctx, root.id):
            return await strategy.compact(messages, ctx)
        # Capture an error any composite on the path handles, not only this one: an outer `FallbackCompaction`
        # moves on from a `TieredCompaction` whose tier raised, even when the tiers don't skip errors themselves.
        handle_errors = handle_errors or bool(root._handled_errors_along(path))
        result = await root._compact_strategy(ctx, list(path), messages, handle_errors)
        if isinstance(result, StrategyFailure):
            raise result.restore(root._handled_errors_along(path))
        return result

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
        handled = self._handled_errors_along(path) if handle_errors else ()
        try:
            return await strategy.compact(messages, ctx)
        except handled as error:
            return StrategyFailure.record(error)
