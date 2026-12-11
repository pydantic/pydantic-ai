from __future__ import annotations

import asyncio
import contextvars
import uuid
from collections.abc import Awaitable, Callable, Mapping
from dataclasses import replace
from typing import Literal, TypeAlias

from pydantic_ai.durable_exec import (
    JSON_CODEC,
    BaseDurabilityCapability,
    CallableOperationBackend,
    DurabilityEngineSpec,
    DurableOperationId,
    DurableRunContext,
    JournalOperationNamer,
    OperationConfigRole,
)
from pydantic_ai.exceptions import UserError
from pydantic_ai.models import Model
from pydantic_ai.tools import RunContext


class RestrictedRunContext(RunContext[None]):
    """Run context stand-in that rejects fields excluded from a worker payload."""

    unavailable_fields: frozenset[str] = frozenset()

    def __getattribute__(self, name: str) -> object:
        if name in object.__getattribute__(self, 'unavailable_fields'):
            raise UserError(f'{name!r} is not available in this durable operation')
        return super().__getattribute__(name)


class _RecordingConfig:
    def base(self, role: OperationConfigRole, *, operation_id: DurableOperationId) -> None:
        return None

    def for_tool(
        self,
        role: OperationConfigRole,
        *,
        operation_id: DurableOperationId,
        tool: object | None,
        tool_name: str,
    ) -> None | Literal[False]:
        return None  # pragma: no cover - protocol stub; these tests do not wrap tools


class _RecordingBackend(CallableOperationBackend[None]):
    def __init__(
        self,
        agent_name: str,
        calls: list[tuple[str, tuple[object, ...]]],
        fail_operations: frozenset[str],
        results: list[tuple[str, object]],
        isolated: bool,
        journal: Mapping[str, object],
        failure: type[Exception] = RuntimeError,
    ) -> None:
        super().__init__(namer=JournalOperationNamer(agent_name), config=_RecordingConfig())
        self.isolated = isolated
        self.calls = calls
        self.fail_operations = fail_operations
        self.failure = failure
        self.results = results
        self.journal = journal

    async def execute(
        self,
        *,
        operation_id: DurableOperationId,
        name: str,
        body: Callable[[], Awaitable[object]],
        cache_key: tuple[object, ...],
        config: None,
    ) -> object:
        self.calls.append((name, cache_key))
        if name in self.journal:
            # As on replay, the journaled result comes back at once, without running the operation.
            return self.journal[name]
        if name in self.fail_operations:
            raise self.failure(f'{name} failed')
        if self.isolated:
            # As on a worker, the operation doesn't see the caller's context variables.
            async def run() -> object:
                return await body()

            result = await asyncio.create_task(run(), context=contextvars.Context())
        else:
            result = await body()
        self.results.append((name, result))
        return result


class RecordingDurability(BaseDurabilityCapability[object]):
    engine_spec = DurabilityEngineSpec(
        engine_name='recording',
        durable_unit_noun='unit',
        durable_container_noun='journal',
        codec=JSON_CODEC,
        wrapped_toolset_kinds=frozenset(),
    )

    def __init__(
        self,
        *,
        fail_operations: frozenset[str] = frozenset(),
        isolated: bool = False,
        journal: Mapping[str, object] | None = None,
        failure: type[Exception] = RuntimeError,
        models: Mapping[str, Model] | None = None,
        name: str | None = None,
    ) -> None:
        super().__init__(models=models, name=name)
        self.calls: list[tuple[str, tuple[object, ...]]] = []
        self.results: list[tuple[str, object]] = []
        """Each completed operation's result, as an engine would journal it."""
        self.fail_operations = fail_operations
        self.isolated = isolated
        self.journal: Mapping[str, object] = journal or {}
        """Results by operation name, replayed instead of running the operation."""
        self.failure = failure
        """What the engine raises for an operation in `fail_operations`."""

    @property
    def in_durable_context(self) -> bool:
        return True

    def get_durable_operation_backend(self) -> _RecordingBackend:
        return _RecordingBackend(
            self.name,
            self.calls,
            self.fail_operations,
            self.results,
            self.isolated,
            self.journal,
            self.failure,
        )


class FunctionToolsetRejectingDurability(RecordingDurability):
    """Rejects executing function toolsets added per-run, as Temporal and Prefect do."""

    engine_spec = replace(RecordingDurability.engine_spec, unsupported_runtime_toolset_kinds=frozenset({'function'}))


_SerializedRunContext: TypeAlias = dict[str, object]


class SerializedContextDurability(RecordingDurability):
    """Rebuilds `RunContext` through `DurableRunContext`, as Temporal and Hatchet do."""

    def _durable_run_context(self, ctx: RunContext[object]) -> RunContext[object]:
        serialized = JSON_CODEC.load(
            _SerializedRunContext, JSON_CODEC.dump(_SerializedRunContext, DurableRunContext.serialize_run_context(ctx))
        )
        return DurableRunContext.restore(serialized, deps=ctx.deps, agent=ctx.agent, engine_spec=self.engine_spec)


class TokenDrawingDurability(SerializedContextDurability):
    """Draws a replay-stable workspace create token, as Temporal, DBOS and Prefect do.

    The token is journaled for one execution: every run of the agent replays it, the way a retried or
    recovered workflow does. `new_execution()` starts another one, such as another workflow given the same
    `run_id`, which draws its own. The journal is shared with the copy the agent binds.
    """

    def __init__(self) -> None:
        super().__init__()
        self.tokens: list[str] = []
        """The tokens drawn, one per execution."""
        self._journal: dict[str, str] = {}

    def new_execution(self) -> None:
        self._journal.clear()

    async def _replay_stable_token(self, ctx: RunContext[object]) -> str | None:
        if 'token' not in self._journal:
            self._journal['token'] = uuid.uuid4().hex
            self.tokens.append(self._journal['token'])
        return self._journal['token']
