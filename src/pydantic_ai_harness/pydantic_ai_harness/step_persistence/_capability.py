"""StepPersistence capability: append-only event log + continuable snapshots."""

from __future__ import annotations

import base64
from collections.abc import Mapping, Sequence
from copy import deepcopy
from dataclasses import KW_ONLY, dataclass, field, fields, is_dataclass, replace
from datetime import UTC, date, datetime, time, timedelta
from decimal import Decimal
from pathlib import Path
from typing import Any, ClassVar, Literal, cast
from uuid import UUID, uuid4

import anyio
from pydantic import BaseModel, ValidationError

from pydantic_ai import CallToolsNode, ModelRequestNode
from pydantic_ai.capabilities import AbstractCapability, CapabilityState, durable_operation
from pydantic_ai.capabilities.abstract import AgentNode, NodeResult, WrapRunHandler, WrapToolExecuteHandler
from pydantic_ai.exceptions import ModelRetry, ToolFailed, ToolFailedError, ToolRetryError
from pydantic_ai.messages import ModelMessage, ModelRequest, ModelResponse, ToolCallPart
from pydantic_ai.models import ModelRequestContext
from pydantic_ai.run import AgentRunResult
from pydantic_ai.tools import AgentDepsT, RunContext, ToolDefinition
from pydantic_ai.toolsets._definition_gate import gate_group_of  # pyright: ignore[reportPrivateUsage]
from pydantic_ai_harness._from_spec import use_default_from_spec
from pydantic_ai_harness._workspace import METADATA_DIR
from pydantic_ai_harness.step_persistence._context import (
    IncrementalSaveHint,
    current_run_id,
    incremental_save_hint,
)
from pydantic_ai_harness.step_persistence._events import SnapshotSavedEvent
from pydantic_ai_harness.step_persistence._helpers import is_provider_valid
from pydantic_ai_harness.step_persistence._store import InMemoryStepStore, SqliteStepStore, StepStore
from pydantic_ai_harness.step_persistence._types import (
    ContinuableSnapshot,
    EventKind,
    RunRecord,
    SnapshotState,
    StepEvent,
    ToolEffectRecord,
)
from pydantic_ai_harness.tool_bridge import TOOL_CALL_KIND


def _is_dispatcher_call(ctx: RunContext[Any], call: ToolCallPart, tool_def: ToolDefinition) -> bool:
    """Whether `call` invokes a gate tool or `ToolBridge`'s `tool_call`.

    Both run the real tool through a nested `ToolManager` with the same `tool_call_id`,
    so recording the outer call would clobber the real tool's effect record and `tool_call_started` event.
    """
    if tool_def.tool_kind == TOOL_CALL_KIND.id:
        return True
    manager = ctx.tool_manager
    if manager is None or manager.tools is None:
        return False
    tool = manager.tools.get(call.tool_name)
    return tool is not None and gate_group_of(tool) is not None


def _empty_metadata() -> dict[str, str]:
    return {}


def _snapshot_state(messages: list[ModelMessage]) -> SnapshotState:
    return 'complete' if is_provider_valid(messages) else 'interrupted'


def _has_model_response(messages: list[ModelMessage]) -> bool:
    """A history worth rescuing as a resume point on error.

    A history without a model response is equivalent to restarting the run,
    so it is not worth persisting.
    """
    return any(isinstance(message, ModelResponse) for message in messages)


_EXACT_VALUE_TYPES = (str, bytes, int, float, bool, datetime, timedelta, date, time, Decimal, UUID)
_MISSING = object()


def _event_key(event_index: int, step_index: int, kind: EventKind, tool_call_id: str | None) -> str:
    """The idempotency key of a step event, which a store applies once per run.

    A tool call's event is keyed on its step, kind and call ID, which identify it on their own. The order its hook
    runs in doesn't: parallel calls start and finish in whatever order they take, so a recovery that runs them again,
    such as a retried Prefect flow taking cached results, could number them differently and append them a second time.
    Any other event keeps the run's event sequence, which tells repeated events of one kind in a step apart and comes
    out the same on replay, as those hooks run one at a time.

    A call that runs its tool again within one step, such as a capability whose `wrap_tool_execute` calls its handler a
    second time, records each kind of event once: the repeat has the same key.
    """
    if tool_call_id is not None:
        return f'{step_index}:{kind}:{tool_call_id}'
    return f'{event_index}:{step_index}:{kind}:'


def _snapshot_key(snapshot_index: int, step_index: int, state: SnapshotState) -> str:
    return f'{snapshot_index}:{step_index}:{state}'


def _identical(a: object, b: object) -> bool:
    """Whether `a` and `b` have the same serialized state, including fields equality skips."""
    if a is b:
        return True
    if type(a) is not type(b):
        return False
    if type(a) in _EXACT_VALUE_TYPES:
        return a == b
    if is_dataclass(a) and not isinstance(a, type):
        return all(_identical(getattr(a, f.name, _MISSING), getattr(b, f.name, _MISSING)) for f in fields(a))
    match a:
        case BaseModel():
            other = cast(BaseModel, b)
            return (
                _identical(a.__dict__, other.__dict__)
                and _identical(a.__pydantic_extra__, other.__pydantic_extra__)
                and _identical(a.__pydantic_private__, other.__pydantic_private__)
            )
        case list() | tuple():
            a_items, b_items = cast(Sequence[object], a), cast(Sequence[object], b)
            return len(a_items) == len(b_items) and all(map(_identical, a_items, b_items))
        case dict():
            a_dict, b_dict = cast(Mapping[object, object], a), cast(Mapping[object, object], b)
            return (
                len(a_dict) == len(b_dict)
                and all(map(_identical, a_dict, b_dict))
                and all(map(_identical, a_dict.values(), b_dict.values()))
            )
        case _:
            return False


@dataclass
class _LiveHistory:
    """The run's live message list, held by reference, and the step of the boundary that last stashed it."""

    messages: list[ModelMessage] | None = None
    run_step: int = 0


def _default_store_path(name: str) -> str:
    """`.pydantic-ai-harness/<name>`, or the old `.<name>` default while only that exists."""
    path, legacy = f'{METADATA_DIR}/{name}', f'.{name}'
    return legacy if Path(legacy).exists() and not Path(path).exists() else path


def _freeze(previous: list[ModelMessage] | None, messages: list[ModelMessage]) -> tuple[list[ModelMessage], int]:
    """Copy `messages` so later changes to the live history can't reach the saved one.

    Messages identical to the previous snapshot's copy reuse that copy, so a step copies only
    what changed or was added, and a store can recognize the unchanged prefix by identity. A message
    the run changed in place (such as one marked interrupted) is copied again from there on.
    """
    previous = previous or []
    shared = 0
    for old, new in zip(previous, messages):
        if not _identical(old, new):
            break
        shared += 1
    return [*previous[:shared], *deepcopy(messages[shared:])], shared


@dataclass
class _RunLog:
    """The sequences that key a run's writes, its last saved snapshot, and its open tool calls."""

    events: int = 0
    """How many events the run has recorded, which keys the next one."""
    snapshots: int = 0
    """How many snapshots the run has saved, which keys the next one."""
    last_snapshot_messages: list[ModelMessage] | None = None
    last_snapshot_key: str | None = None
    last_snapshot_step: int | None = None
    last_snapshot_state: SnapshotState | None = None
    open_tool_calls: set[int] = field(default_factory=set[int])
    """`id()` of each call whose `started` effect this run wrote and no terminal hook has finished yet."""


@dataclass
class StepPersistence(AbstractCapability[AgentDepsT]):
    """Append-only step log + continuable snapshots + tool-effect ledger.

    The capability emits a `StepEvent` at every interesting boundary
    (run/model-request/tool-call start, completion, failure), records a
    `ToolEffectRecord` per tool call so the orchestrator can decide whether
    replay is safe, and saves a `ContinuableSnapshot` at every settled
    `CallToolsNode` boundary -- folding in the pending tool-return request, so
    the point is durable the moment the tool completes -- plus a fallback save
    at `after_run` when the run ends past that boundary. With
    `capture_frontier=True`, it also checkpoints accepted request histories
    before the first model request (and before any later request whose history
    changed after the preceding `CallToolsNode` save) and the model response
    before tool execution. A run that *fails* saves the live at-failure history
    (see `on_run_error`), classified by its tool-work state: `complete` when
    every tool call is resolved, `interrupted` otherwise. Snapshots whose state
    and messages match the last saved snapshot are skipped.

    A run that crashes between `before_tool_execute` and `after_tool_execute`
    leaves a visible event trail, a `started` tool-effect record (the
    `unknown_after_crash` signal), and an `interrupted` snapshot carrying
    every completed cycle. The default `latest_snapshot` / `continue_run`
    read path only returns `complete` snapshots; pass
    `include_interrupted=True` to resume from the interrupted frontier after
    consulting `list_unresolved_tool_effects`.

    ```python
    from pydantic_ai import Agent
    from pydantic_ai_harness.step_persistence import StepPersistence, InMemoryStepStore

    store = InMemoryStepStore()
    librarian = Agent(
        'openai:gpt-5',
        capabilities=[StepPersistence(store=store, agent_name='code_librarian')],
    )
    await librarian.run('Find ThinkingPartDelta and confirm the callable allowance')
    ```

    Use `continue_run(store, run_id=...)` / `fork_run(store, run_id=...)`
    to load a prior snapshot, then pass the result to
    `Agent.run(..., message_history=...)`.
    """

    # Override the inherited default ID because durable-operation recovery needs a stable identity.
    id: str | None = field(default='step_persistence', kw_only=True)

    store: StepStore = field(default_factory=InMemoryStepStore)
    """Backend that records events, snapshots, and tool effects."""

    _: KW_ONLY
    agent_name: str | None = None
    """Logical agent name (e.g. `code_librarian`, `reproducer`).

    Recorded on the run, its events, and its snapshots. When set, it is also
    encoded into the context-derived `run_id` so store inspection identifies both
    the agent and the durable run.

    When unset, the running agent's `name` is recorded instead, but the `run_id`
    stays `ctx.run_id`: deriving the store key from `Agent.name` would change the
    key of runs that callers look up by their context run id.
    """

    run_id: str | None = None
    """Identifier for this one `Agent.run` call.

    `run_id` is per-call, matching `pydantic_ai.RunContext.run_id`. For
    multi-turn grouping use `conversation_id` on `Agent.run(...)`.

    Resolution order (materialised in `for_run`):

    1. Explicit value -> used as-is, for a deterministic id in testing,
       replay, or debugging. Reusing the capability across multiple `.run()`
       calls with the same explicit `run_id` raises `ValueError` in
       `before_run`: the tool-effect ledger keys on `(run_id, tool_call_id)`
       and providers reuse deterministic tool-call ids, so a collision would
       erase the `unknown_after_crash` signal.
    2. `agent_name` set, `run_id` unset -> path-safe encoding of both values.
       Reusing the capability instance yields distinct ids because the agent
       graph assigns each run its own id.
    3. Neither set -> `ctx.run_id` per `.run()`.
    """

    parent_run_id: str | None = None
    """Run that spawned this one.

    Auto-inferred from the enclosing `StepPersistence` `wrap_run` scope --
    when an orchestrator's tool synchronously calls a delegate's
    `Agent.run(...)`, the delegate picks up the orchestrator's `run_id`
    here without manual threading. Set explicitly to override (e.g. for
    cross-process delegation where `ContextVar`s do not propagate).
    """

    metadata: Mapping[str, str] = field(default_factory=_empty_metadata)
    """Free-form metadata stored on the `RunRecord` and on each event."""

    capture_frontier: bool = False
    """Also checkpoint accepted request histories and model response frontiers before execution.

    Saves before the first model request, before any later request whose history changed
    after the preceding `CallToolsNode` save (such as redaction or compaction), and after
    each model response before tools run. Snapshots matching the last saved state and
    messages are skipped. These writes make first-request failures and process kills before
    a settled tool cycle inspectable; they do not make side effects safe to replay.
    """

    # Only hooks read and change it, in the run's own code, which a durable engine replays; the durable operations
    # take the sequences as arguments. So the default `tool_access='refuse'` keeps it out of every durable unit's
    # payload.
    _log: ClassVar[CapabilityState[_RunLog]] = CapabilityState(_RunLog)

    # Only hooks read and change it (`after_node_run` and `before_model_request` stash, `on_run_error` reads), in the
    # run's own code, which a durable engine replays, so the default `tool_access='refuse'` keeps it out of every
    # durable unit's payload. It holds the live message list by reference, which a serialized copy couldn't.
    _live_history: ClassVar[CapabilityState[_LiveHistory]] = CapabilityState(_LiveHistory)
    """The live message list `on_run_error` saves the at-failure history from, held by the run."""

    @classmethod
    def from_spec(
        cls,
        *,
        backend: Literal['memory', 'file', 'sqlite'] = 'memory',
        directory: str | Path | None = None,
        database: str | None = None,
        max_snapshots_per_run: int | None = None,
        agent_name: str | None = None,
        run_id: str | None = None,
        parent_run_id: str | None = None,
        metadata: dict[str, str] | None = None,
        capture_frontier: bool = False,
        id: str | None = 'step_persistence',
        description: str | None = None,
        defer_loading: bool = False,
        **kwargs: Any,
    ) -> StepPersistence[Any]:
        """Construct from a serialised spec.

        Supports `backend='memory'` (default), `backend='file'` (with
        `directory`), or `backend='sqlite'` (with `database`). Raises `ValueError` for any
        other `backend` value, or a `directory`/`database` the backend doesn't
        use -- silently falling back would turn a typo into accidental
        non-durability or data written somewhere unexpected.

        `directory` and `database` default to `.pydantic-ai-harness/step-persistence`
        and `.pydantic-ai-harness/step-persistence.db`, relative to the agent process's
        current directory on the machine running the agent, not in the workspace. When a
        local workspace shares that directory, `FileSystem`'s default read-only patterns
        cover it (`Shell` can still write there). A store at the old
        `.step-persistence` or `.step-persistence.db` default is still used while the
        new one does not exist.

        `max_snapshots_per_run` (default `None`, unbounded) is forwarded to
        the constructed store to bound per-run snapshot growth.
        """
        return cls._from_store_spec(
            backend=backend,
            directory=directory,
            database=database,
            max_snapshots_per_run=max_snapshots_per_run,
            agent_name=agent_name,
            run_id=run_id,
            parent_run_id=parent_run_id,
            metadata=dict(metadata or {}),
            capture_frontier=capture_frontier,
            id=id,
            description=description,
            defer_loading=defer_loading,
            **kwargs,
        )

    @classmethod
    def _from_store_spec(
        cls,
        *,
        backend: str = 'memory',
        directory: str | Path | None = None,
        database: str | None = None,
        max_snapshots_per_run: int | None = None,
        **kwargs: Any,
    ) -> StepPersistence[Any]:
        """Build the store a spec names, and pass the other arguments on, so a subclass keeps its fields and defaults."""
        for option, value, owner in (('directory', directory, 'file'), ('database', database, 'sqlite')):
            if value is not None and backend != owner:
                raise ValueError(f'`{option}` is only used by `backend: {owner}`, not `backend: {backend!r}`.')
        store: StepStore
        if backend == 'memory':
            store = InMemoryStepStore(max_snapshots_per_run=max_snapshots_per_run)
        elif backend == 'file':
            from pydantic_ai_harness.step_persistence._store import FileStepStore

            store = FileStepStore(
                _default_store_path('step-persistence') if directory is None else directory,
                max_snapshots_per_run=max_snapshots_per_run,
            )
        elif backend == 'sqlite':
            from pydantic_ai_harness.step_persistence._store import SqliteStepStore

            store = SqliteStepStore(
                database=_default_store_path('step-persistence.db') if database is None else database,
                max_snapshots_per_run=max_snapshots_per_run,
            )
        else:
            raise ValueError(f'unknown backend {backend!r}; expected `memory`, `file`, or `sqlite`')
        return cls(store=store, **kwargs)

    def __init_subclass__(cls, **kwargs: Any) -> None:
        super().__init_subclass__(**kwargs)
        use_default_from_spec(cls, StepPersistence, fallback='_from_store_spec')

    def compaction_transcript_handle(self) -> str | None:
        """Retrieval handle to this run's transcript, for compaction receipts.

        Satisfies the compaction `TranscriptHandleProvider` protocol structurally (no import
        coupling). A compaction strategy discovers this capability via `RunContext.capabilities`
        and records its run id. Returns `None` before `for_run` has materialised the id.
        """
        return self.run_id

    async def for_run(self, ctx: RunContext[AgentDepsT]) -> AbstractCapability[AgentDepsT]:
        """Materialise `run_id` and `parent_run_id` for this `Agent.run` call.

        Reads the contextvar set by any enclosing `StepPersistence.wrap_run`
        before the local run overwrites it, so a delegate's `parent_run_id`
        ends up pointing at its orchestrator's `run_id`.

        The sequences that key the run's writes are per-run capability state, kept for each `for_run` copy apart
        from the others.

        A separate `ContextVar` is needed because pydantic_ai's own
        cross-run signals (`RUN_ID_BAGGAGE_KEY` via OTel baggage,
        `RunContext.run_id`, and `_CURRENT_RUN_CONTEXT`) are single-slot:
        the inner `Instrumentation.wrap_run` overwrites them before any
        nested capability sees the parent. The harness-local contextvar
        lets us snapshot the parent here, *before* the local `wrap_run`
        rebinds it.
        """
        inferred_parent = self.parent_run_id if self.parent_run_id is not None else current_run_id.get()
        resolved_run_id = self.run_id or self._derive_run_id(ctx)
        agent_name = self.agent_name
        if agent_name is None and ctx.agent is not None:
            agent_name = ctx.agent.name
        return replace(self, run_id=resolved_run_id, parent_run_id=inferred_parent, agent_name=agent_name)

    def _derive_run_id(self, ctx: RunContext[AgentDepsT]) -> str:
        if ctx.run_id is None:
            raise RuntimeError('StepPersistence needs the agent graph to assign `RunContext.run_id`.')
        if self.agent_name is not None:
            agent_name_bytes = self.agent_name.encode()
            payload = f'{len(agent_name_bytes)}:{self.agent_name}{ctx.run_id}'.encode()
            encoded = base64.urlsafe_b64encode(payload).decode().rstrip('=')
            derived = f'sp-{encoded}'
            if len(derived) > 200:
                raise ValueError("derived StepPersistence run_id exceeds FileStepStore's 200-character limit")
            return derived
        return ctx.run_id

    def _effective_run_id(self, ctx: RunContext[AgentDepsT]) -> str:
        if self.run_id is not None:
            return self.run_id
        if ctx.run_id is not None:
            return ctx.run_id
        raise RuntimeError('StepPersistence run id was not materialized by `for_run`.')

    @durable_operation('register_run')
    async def _register_run(
        self,
        *,
        run_id: str,
        conversation_id: str | None,
        parent_run_id: str | None,
        agent_name: str | None,
        metadata: dict[str, str],
        registration_id: str,
    ) -> None:
        existing = await self.store.get_run(run_id=run_id)
        if existing is not None and existing.registration_id == registration_id:
            return
        if existing is not None:
            raise ValueError(
                f'StepPersistence: run_id {run_id!r} is already in the store. '
                '`run_id` is single-shot; pass `conversation_id=` to '
                '`Agent.run` for multi-turn grouping instead.'
            )
        await self.store.register_run(
            RunRecord(
                run_id=run_id,
                conversation_id=conversation_id,
                parent_run_id=parent_run_id,
                agent_name=agent_name,
                metadata=metadata,
                registration_id=registration_id,
            )
        )

    @durable_operation('registration_id')
    async def _registration_id(self) -> str:
        return str(uuid4())

    @durable_operation('append_event')
    async def _append_event(
        self,
        *,
        run_id: str,
        kind: EventKind,
        step_index: int,
        conversation_id: str | None,
        parent_run_id: str | None,
        agent_name: str | None,
        tool_call_id: str | None = None,
        tool_name: str | None = None,
        error: str | None = None,
        metadata: dict[str, str],
        event_index: int,
    ) -> None:
        await self.store.append_event(
            StepEvent(
                run_id=run_id,
                kind=kind,
                step_index=step_index,
                timestamp=datetime.now(UTC),
                conversation_id=conversation_id,
                parent_run_id=parent_run_id,
                agent_name=agent_name,
                tool_call_id=tool_call_id,
                tool_name=tool_name,
                error=error,
                metadata=metadata,
                idempotency_key=_event_key(event_index, step_index, kind, tool_call_id),
            )
        )

    async def _record_event(
        self,
        ctx: RunContext[AgentDepsT],
        *,
        kind: EventKind,
        tool_call_id: str | None = None,
        tool_name: str | None = None,
        error: str | None = None,
    ) -> None:
        log = self._log(ctx)
        event_index = log.events
        log.events += 1
        await self._append_event(
            run_id=self._effective_run_id(ctx),
            kind=kind,
            step_index=ctx.run_step,
            conversation_id=ctx.conversation_id,
            parent_run_id=self.parent_run_id,
            agent_name=self.agent_name,
            tool_call_id=tool_call_id,
            tool_name=tool_name,
            error=error,
            metadata=dict(self.metadata),
            event_index=event_index,
        )

    @durable_operation('save_snapshot')
    async def _persist_snapshot(
        self,
        *,
        run_id: str,
        step_index: int,
        messages: list[ModelMessage],
        conversation_id: str | None,
        parent_run_id: str | None,
        agent_name: str | None,
        state: SnapshotState = 'complete',
        snapshot_index: int,
        unchanged_prefix: int = 0,
        parent_idempotency_key: str | None = None,
    ) -> None:
        store = self.store
        is_sqlite = isinstance(store, SqliteStepStore)
        snapshot = ContinuableSnapshot(
            run_id=run_id,
            step_index=step_index,
            # `messages` share their unchanged part with earlier snapshots. `SqliteStepStore` serializes at once,
            # so it can take them as they are; any other store may keep what it is given and needs its own copy.
            messages=list(messages) if is_sqlite else deepcopy(messages),
            conversation_id=conversation_id,
            parent_run_id=parent_run_id,
            agent_name=agent_name,
            timestamp=datetime.now(UTC),
            state=state,
            # The store scopes keys by run id. Within that scope the sequence distinguishes
            # separate save calls, step_index identifies the graph position, and state keeps
            # settled and interrupted histories distinct. The zero-based counter is per-run
            # capability state, so each run starts at zero. Replay
            # executes the same saves in order and regenerates the claimed key; a new save
            # advances to a key no earlier write has used.
            idempotency_key=_snapshot_key(snapshot_index, step_index, state),
        )
        if not is_sqlite:
            await store.save_snapshot(snapshot)
            return
        token = incremental_save_hint.set(
            IncrementalSaveHint(
                store=store,
                snapshot=snapshot,
                messages=tuple(snapshot.messages),
                unchanged_prefix=unchanged_prefix,
                parent_idempotency_key=parent_idempotency_key,
            )
        )
        try:
            await store.save_snapshot(snapshot)
        finally:
            incremental_save_hint.reset(token)

    @durable_operation('record_tool_effect')
    async def _record_tool_effect(self, run_id: str, tool_call_id: str, tool_name: str) -> None:
        await self.store.record_tool_effect(
            ToolEffectRecord(tool_call_id=tool_call_id, tool_name=tool_name, run_id=run_id, status='started')
        )

    @durable_operation('finish_tool_effect')
    async def _finish_tool_effect(
        self,
        run_id: str,
        tool_call_id: str,
        tool_name: str,
        status: Literal['completed', 'failed'],
        error: str | None = None,
    ) -> None:
        prior = await self.store.get_tool_effect(run_id=run_id, tool_call_id=tool_call_id)
        now = datetime.now(UTC)
        await self.store.record_tool_effect(
            ToolEffectRecord(
                tool_call_id=tool_call_id,
                tool_name=tool_name,
                run_id=run_id,
                status=status,
                started_at=prior.started_at if prior is not None else now,
                ended_at=now,
                idempotency_key=prior.idempotency_key if prior is not None else None,
                effect_summary=prior.effect_summary
                if prior is not None and prior.effect_summary is not None
                else error,
            )
        )

    async def wrap_run(
        self,
        ctx: RunContext[AgentDepsT],
        *,
        handler: WrapRunHandler,
    ) -> AgentRunResult[Any]:
        """Push this run's id onto the contextvar so nested delegates can read it."""
        token = current_run_id.set(self._effective_run_id(ctx))
        try:
            return await handler()
        finally:
            current_run_id.reset(token)

    async def before_run(self, ctx: RunContext[AgentDepsT]) -> None:
        """Register run lineage and emit `run_started`.

        Reject reuse by a distinct registration -- the
        tool-effect ledger keys on `(run_id, tool_call_id)` and providers
        reuse deterministic tool-call ids, so a second `Agent.run` with
        the same `run_id` would silently collide. A journaled registration id
        distinguishes a retry of this durable operation from a new run.
        """
        run_id = self._effective_run_id(ctx)
        registration_id = await self._registration_id()
        await self._register_run(
            run_id=run_id,
            conversation_id=ctx.conversation_id,
            parent_run_id=self.parent_run_id,
            agent_name=self.agent_name,
            metadata=dict(self.metadata),
            registration_id=registration_id,
        )
        await self._record_event(ctx, kind='run_started')

    async def after_run(
        self,
        ctx: RunContext[AgentDepsT],
        *,
        result: AgentRunResult[Any],
    ) -> AgentRunResult[Any]:
        """Emit `run_completed`, saving a final snapshot only as a fallback.

        When a terminal `CallToolsNode` already saved the final history via
        `after_node_run` it carries the correct `step_index`, whereas by
        `after_run` `ctx.run_step` is reset to 0 -- so re-saving would both
        duplicate the tail and stamp a misleading `step_index`. We save only
        when the final content differs from the newest boundary snapshot,
        including same-length rewrites. The comparison uses per-run capability
        state, not an external store read which could change under durable replay.

        That covers a run which reached no provider-valid boundary at all, and
        `Agent.run_stream`, which ends through `SetFinalResult` rather than a
        terminal `CallToolsNode` and appends its closing response after the last
        boundary -- leaving `after_run` the only hook that sees the full run.
        """
        messages = result.all_messages()
        if is_provider_valid(messages):
            last_step = self._log(ctx).last_snapshot_step
            step = last_step if last_step is not None else ctx.run_step
            await self._save_continuable_snapshot(ctx, list(messages), step)
        await self._record_event(ctx, kind='run_completed')
        return result

    def _stash_live_history(self, ctx: RunContext[AgentDepsT]) -> None:
        """Hold the live message list by reference so `on_run_error` can read the at-failure history.

        `on_run_error` cannot read the live history itself: its `RunContext`
        holds the start-of-run list, which `UserPromptNode.run` replaces with
        the run's working list. This leans on a pydantic-ai core invariant:
        that rebind happens exactly once, and every later change to
        `ctx.state.message_history` is an in-place mutation (`append` /
        `[:]=` -- the discipline `capture_run_messages` requires, stated in
        `pydantic_ai._agent_graph`). If core rebinds the list mid-run again,
        this stash goes stale and the error-path snapshot persists a
        pre-failure history as the at-failure one; `tests/harness/step_persistence`
        pins the invariant so that surfaces as a test failure.

        Re-stashed at every boundary because the first `after_node_run`
        (the `UserPromptNode` boundary) still sees the pre-rebind list; from
        the next boundary on, the stashed reference is the live list. The
        stashed `run_step` is the last completed boundary's, so an error
        snapshot's `step_index` can lag the failing request by one.

        The stash is per-run capability state, so a run starts without one and never sees a prior or nested run's.
        """
        live = self._live_history(ctx)
        live.messages = ctx.messages
        live.run_step = ctx.run_step

    async def _save_continuable_snapshot(
        self,
        ctx: RunContext[AgentDepsT],
        messages: list[ModelMessage],
        step_index: int,
        state: SnapshotState = 'complete',
    ) -> None:
        """Save and announce a snapshot, unless it repeats the last one saved."""
        log = self._log(ctx)
        previous = log.last_snapshot_messages
        frozen, unchanged_prefix = _freeze(previous, messages)
        if (
            previous is not None
            and state == log.last_snapshot_state
            and unchanged_prefix == len(messages) == len(previous)
        ):
            return
        run_id = self._effective_run_id(ctx)
        snapshot_index = log.snapshots
        log.snapshots += 1
        await self._persist_snapshot(
            run_id=run_id,
            step_index=step_index,
            messages=frozen,
            conversation_id=ctx.conversation_id,
            parent_run_id=self.parent_run_id,
            agent_name=self.agent_name,
            state=state,
            snapshot_index=snapshot_index,
            unchanged_prefix=unchanged_prefix,
            parent_idempotency_key=log.last_snapshot_key,
        )
        # Rebuilt on durable replay even when the operation body is journaled. Reading
        # the external store here would make replay take different save branches.
        log.last_snapshot_messages = frozen
        log.last_snapshot_key = _snapshot_key(snapshot_index, step_index, state)
        log.last_snapshot_step = step_index
        log.last_snapshot_state = state
        await ctx.emit(
            SnapshotSavedEvent(
                persistence_run_id=run_id,
                conversation_id=ctx.conversation_id,
                step_index=step_index,
                state=state,
            )
        )

    async def on_run_error(
        self,
        ctx: RunContext[AgentDepsT],
        *,
        error: BaseException,
    ) -> AgentRunResult[Any]:
        """Persist the live at-failure history as the run's last resume point, then emit `run_failed`.

        The single error-path save site: reads the list reference stashed by
        `after_node_run` or `before_model_request` (see `_stash_live_history`),
        whose content at this point is the full history the run had built when
        it failed -- including a failing model request's payload and any
        partial tool returns captured by the graph during unwind. Nothing is
        read back from the store, and a snapshot whose history and state match
        the last save is not written or emitted again; any changed history
        (including one a sticky processor trimmed) supersedes the previous
        snapshot.

        The history is saved whenever it contains a model response (a bare
        prompt equals restarting the run), classified `complete` when every
        tool call is resolved and `interrupted` otherwise. Interrupted
        snapshots stay off the default `latest_snapshot` read path.
        """
        # Shielded so an `anyio` scope cancelling the run cannot cut these writes. No deadline: under
        # Temporal, `anyio`'s deadline becomes a durable timer, which breaks replay of earlier histories.
        with anyio.CancelScope(shield=True):
            live = self._live_history(ctx)
            if live.messages is not None:
                captured = list(live.messages)
                if _has_model_response(captured) or (self.capture_frontier and captured):
                    await self._save_continuable_snapshot(ctx, captured, live.run_step, _snapshot_state(captured))
            await self._record_event(ctx, kind='run_failed', error=repr(error))
        raise error

    async def before_model_request(
        self,
        ctx: RunContext[AgentDepsT],
        request_context: ModelRequestContext,
    ) -> ModelRequestContext:
        if self.capture_frontier:
            self._stash_live_history(ctx)
            messages = list(ctx.messages)
            state = _snapshot_state(messages)
            log = self._log(ctx)
            saved = log.last_snapshot_messages
            # The preceding `CallToolsNode` saved the pending request before `_prepare_request` stamped
            # per-request metadata (`timestamp`, `run_id`, `conversation_id`, `instructions`); skip the
            # frontier write unless content changed (for example via `ProcessHistory` redaction or compaction).
            matches_pending = (
                state == log.last_snapshot_state
                and saved is not None
                and len(messages) == len(saved)
                and bool(messages)
                and isinstance(messages[-1], ModelRequest)
                and isinstance(saved[-1], ModelRequest)
                and _identical(messages[:-1], saved[:-1])
                and _identical(messages[-1].parts, saved[-1].parts)
                and _identical(messages[-1].metadata, saved[-1].metadata)
                and messages[-1].state == saved[-1].state
            )
            if not matches_pending:
                await self._save_continuable_snapshot(ctx, messages, ctx.run_step, state)
        await self._record_event(ctx, kind='model_request_started')
        return request_context

    async def after_model_request(
        self,
        ctx: RunContext[AgentDepsT],
        *,
        request_context: ModelRequestContext,
        response: ModelResponse,
    ) -> ModelResponse:
        await self._record_event(ctx, kind='model_request_completed')
        return response

    async def on_model_request_error(
        self,
        ctx: RunContext[AgentDepsT],
        *,
        request_context: ModelRequestContext,
        error: Exception,
    ) -> ModelResponse:
        """Emit `model_request_failed` and re-raise.

        No snapshot is saved here: the failing request's payload already sits
        in the live history (the graph appends the request before sending), so
        `on_run_error`'s save covers it. A failure the model layer recovers
        from (retry, fallback) needs no rescue at all.
        """
        await self._record_event(ctx, kind='model_request_failed', error=repr(error))
        raise error

    async def before_tool_execute(
        self,
        ctx: RunContext[AgentDepsT],
        *,
        call: ToolCallPart,
        tool_def: ToolDefinition,
        args: dict[str, Any],
    ) -> dict[str, Any]:
        if _is_dispatcher_call(ctx, call, tool_def):
            return args
        run_id = self._effective_run_id(ctx)
        await self._record_tool_effect(run_id, call.tool_call_id, tool_def.name)
        self._log(ctx).open_tool_calls.add(id(call))
        await self._record_event(
            ctx,
            kind='tool_call_started',
            tool_call_id=call.tool_call_id,
            tool_name=tool_def.name,
        )
        return args

    async def after_tool_execute(
        self,
        ctx: RunContext[AgentDepsT],
        *,
        call: ToolCallPart,
        tool_def: ToolDefinition,
        args: dict[str, Any],
        result: Any,
    ) -> Any:
        if _is_dispatcher_call(ctx, call, tool_def):
            return result
        self._log(ctx).open_tool_calls.discard(id(call))
        run_id = self._effective_run_id(ctx)
        await self._finish_tool_effect(run_id, call.tool_call_id, tool_def.name, 'completed')
        await self._record_event(
            ctx,
            kind='tool_call_completed',
            tool_call_id=call.tool_call_id,
            tool_name=tool_def.name,
        )
        return result

    async def on_tool_execute_error(
        self,
        ctx: RunContext[AgentDepsT],
        *,
        call: ToolCallPart,
        tool_def: ToolDefinition,
        args: dict[str, Any],
        error: Exception,
    ) -> Any:
        if _is_dispatcher_call(ctx, call, tool_def):
            raise error
        self._log(ctx).open_tool_calls.discard(id(call))
        await self._record_tool_failure(ctx, call, tool_def, error)
        raise error

    async def wrap_tool_execute(
        self,
        ctx: RunContext[AgentDepsT],
        *,
        call: ToolCallPart,
        tool_def: ToolDefinition,
        args: dict[str, Any],
        handler: WrapToolExecuteHandler,
    ) -> Any:
        """Record a call that ends in a retry or a failure as `failed`.

        Core re-raises a retry or failure past `on_tool_execute_error` and `after_tool_execute`:
        the tool's own `ModelRetry` / `ToolFailed`, wrapped as `ToolRetryError` / `ToolFailedError`
        or raw for a caller that asks for raw errors (`CodeMode`'s sandbox calls), and a
        `ModelRetry`, `ToolFailed` or `ValidationError` from another capability's hook. The effect
        is finished only while the call is open, between this capability's `before_tool_execute`
        and its terminal hook, so a retry raised after `after_tool_execute` recorded `completed`, or
        before `started` was written, leaves the ledger as it is.
        """
        open_tool_calls = self._log(ctx).open_tool_calls
        try:
            return await handler(args)
        except (ToolRetryError, ToolFailedError, ModelRetry, ToolFailed, ValidationError) as error:
            if id(call) in open_tool_calls:
                await self._record_tool_failure(ctx, call, tool_def, error)
            raise
        finally:
            open_tool_calls.discard(id(call))

    async def _record_tool_failure(
        self,
        ctx: RunContext[AgentDepsT],
        call: ToolCallPart,
        tool_def: ToolDefinition,
        error: Exception,
    ) -> None:
        run_id = self._effective_run_id(ctx)
        await self._finish_tool_effect(run_id, call.tool_call_id, tool_def.name, 'failed', repr(error))
        await self._record_event(
            ctx,
            kind='tool_call_failed',
            tool_call_id=call.tool_call_id,
            tool_name=tool_def.name,
            error=repr(error),
        )

    async def after_node_run(
        self,
        ctx: RunContext[AgentDepsT],
        *,
        node: AgentNode[AgentDepsT],
        result: NodeResult[AgentDepsT],
    ) -> NodeResult[AgentDepsT]:
        """Save a continuable snapshot after a settled `CallToolsNode`, and refresh the live-history stash.

        At that boundary every tool call from the preceding `ModelRequestNode`
        has a matching tool return, so the history is provider-valid. The
        returned `ModelRequestNode` carries those returns and is not yet in
        `ctx.messages`, so its request is folded in before validation --
        without it a worker killed right after a completed tool call would
        leave no resume point at all (#373). `is_provider_valid` doubles as a
        defense in case a custom node reshapes history. `after_run` compares the
        saved content with the final history, including same-length rewrites
        by other capabilities. With `capture_frontier`, the next request's frontier
        save is skipped unless history is rewritten before the request is sent.

        This save is the durable one: it lands in the store while the run is
        still healthy, so it survives a hard kill that fires no hook. The
        error path (`on_run_error`) only rescues histories that a raise unwinds
        through.

        Every node boundary also re-stashes the live message list so that
        `on_run_error` can persist the at-failure history when a later node
        raises before its own `after_node_run` fires. The stash holds that list
        by reference, so the snapshot candidate rebinds to a new list rather
        than appending to it -- an append would leak `result.request` into the
        history the error path later reads, duplicating it once the graph
        appends the request itself.
        """
        self._stash_live_history(ctx)
        messages = list(ctx.messages)
        if self.capture_frontier and isinstance(node, ModelRequestNode):
            await self._save_continuable_snapshot(ctx, messages, ctx.run_step, _snapshot_state(messages))
        if isinstance(node, CallToolsNode):
            if isinstance(result, ModelRequestNode):
                messages = [*messages, result.request]
            if is_provider_valid(messages):
                await self._save_continuable_snapshot(ctx, messages, ctx.run_step)
        return result
