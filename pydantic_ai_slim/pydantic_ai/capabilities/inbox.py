"""Fold externally arriving messages into a running agent at deterministic turn checkpoints."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import KW_ONLY, dataclass, field, replace
from typing import Any, ClassVar, Protocol, Self, runtime_checkable

from pydantic_ai._capability_state import CapabilityState
from pydantic_ai._enqueue import PendingMessageQueue, run_queue
from pydantic_ai._inbox import InboxMessage, InboxTransport
from pydantic_ai._run_context import AgentDepsT, RunContext
from pydantic_ai.capabilities.abstract import AbstractCapability
from pydantic_ai.capabilities.durable_operation import durable_operation
from pydantic_ai.exceptions import UserError

__all__ = (
    'Inbox',
    'InboxMessage',
    'InboxSource',
)


@runtime_checkable
class InboxSource(Protocol[AgentDepsT]):
    """Application-owned source of external messages for [`Inbox`][pydantic_ai.capabilities.Inbox].

    Use a custom source when your application owns the queue or mailbox table (for example, Postgres)
    so message insertion, consumption, authorization, and end-of-run handoff share your application's
    transactions and work identically across every durable execution engine.

    `Inbox` invokes `read` inside a `@durable_operation`, so under durable execution each checkpoint
    records its batch in the engine's journal.
    """

    async def read(
        self,
        ctx: RunContext[AgentDepsT],
        *,
        address: str,
        read_key: str,
        at_end: bool,
    ) -> Sequence[InboxMessage]:
        """Return messages waiting for `address` at this checkpoint, oldest first.

        Implementations must be idempotent per `(address, read_key)`: retrying the same `read_key`
        after a crash between committing the read and recording the durable step must return the
        exact same ordered batch (including an empty batch). `read_key` includes the run ID so
        sequential runs sharing an `address` never collide. When mounting multiple sources or
        accepting sender-supplied IDs from untrusted channels, prefix `InboxMessage.id` per
        channel (for example `f'{channel}:{row_id}'`) so channels cannot collide in the run's
        `enqueue_id` deduplication set.

        Args:
            ctx: The current run context.
            address: Resolved run address (from `Inbox.address` or `ctx.run_id`).
            read_key: Deterministic per-run key identifying this checkpoint.
            at_end: `True` during the final check right before the run would otherwise exit,
                `False` before a model request. Sources may skip low-priority notifications when
                `at_end=True` rather than extending a finished run.
        """
        ...


@dataclass
class _InboxState:
    read_seq: int = 0
    unregister: Callable[[], None] | None = field(default=None, repr=False, compare=False)
    transport: InboxTransport | None = field(default=None, repr=False, compare=False)
    run_id: str | None = None
    address: str | None = None


@dataclass
class Inbox(AbstractCapability[AgentDepsT]):
    """Fold external messages into an active agent run at deterministic checkpoints.

    Checked automatically at two points:
    1. Right before each model request's pending-message drain (so already-queued local `'asap'`
       content comes first, and history processors and input guards see inbox messages).
    2. Right before a run would otherwise terminate (looping until a read returns no messages, and
       skipping custom-source reads on `DeferredToolRequests` pauses, `PendingModelResponse` pauses,
       and finalized `run_stream()` runs), so messages that arrived while the model wrote its final
       response trigger one more turn instead of being dropped.

    Pass `source=` to read from an application-owned store (works with or without durable execution,
    and across every durable engine via `@durable_operation`). Omit `source` to use the active
    durable engine's native transport (e.g. `pydantic_ai.durable_exec.temporal.send_to_run` or
    `pydantic_ai.durable_exec.dbos.send_to_run`).
    """

    source: InboxSource[AgentDepsT] | None = None
    """Optional custom message source. When `None`, uses the active durable engine's native transport."""
    _: KW_ONLY
    address: Callable[[RunContext[AgentDepsT]], str] | None = None
    """Optional resolver returning the run's address string in workflow code. Defaults to `ctx.run_id`."""
    max_per_read: int = 20
    """Maximum number of messages read per checkpoint when using a native engine transport."""
    id: str | None = 'inbox'

    _state: ClassVar[CapabilityState[_InboxState]] = CapabilityState(_InboxState)

    def __post_init__(self) -> None:
        if self.max_per_read < 1:
            raise UserError('`max_per_read` must be at least 1.')

    @classmethod
    def combine(cls, capabilities: Sequence[AbstractCapability[AgentDepsT]]) -> AbstractCapability[AgentDepsT]:
        """One `Inbox` per `id`; pass distinct `id=` values to mount multiple sources."""
        first = capabilities[0]
        for other in capabilities[1:]:
            if other != first:
                raise UserError(
                    f'Multiple `Inbox` capabilities with id {first.id!r} disagree on configuration; '
                    'pass distinct `id=` values to attach more than one.'
                )
        return first

    @classmethod
    def get_serialization_name(cls) -> str | None:
        return None  # Holds a live source/resolver or engine transport.

    async def for_run(self, ctx: RunContext[AgentDepsT]) -> Self:
        return self

    def _resolve_address(self, ctx: RunContext[AgentDepsT], *, default_to_run_id: bool) -> str | None:
        if self.address is not None:
            resolved = self.address(ctx)
            if not resolved:
                raise UserError('`Inbox(address=...)` resolver returned an empty address.')
            return resolved
        if default_to_run_id:
            assert ctx.run_id is not None
            return ctx.run_id
        return None

    @durable_operation(name='read')
    async def _read_source(
        self,
        ctx: RunContext[AgentDepsT],
        address: str,
        read_key: str,
        at_end: bool,
    ) -> list[InboxMessage]:
        assert self.source is not None
        return list(await self.source.read(ctx, address=address, read_key=read_key, at_end=at_end))

    def _enqueue_batch(self, ctx: RunContext[Any], batch: Sequence[InboxMessage]) -> None:
        # Preserve lowered authority ceilings (e.g. `.with_authority('none')`); at full operator
        # authority, enqueue as application content so incoming user/app messages aren't warned as
        # hand-built capability speech.
        enqueue_ctx = (
            replace(ctx, _capability=None)
            if self._effective_authority == 'operator'
            else replace(ctx, _capability=self)
        )
        for message in batch:
            if isinstance(message.content, str):
                enqueue_ctx.enqueue(message.content, priority='asap', enqueue_id=message.id)
            else:
                enqueue_ctx.enqueue(*message.content, priority='asap', enqueue_id=message.id)

    def _activate_source(
        self, ctx: RunContext[AgentDepsT], state: _InboxState, queue: PendingMessageQueue, run_id: str
    ) -> None:
        resolved_address = self._resolve_address(ctx, default_to_run_id=True)
        assert resolved_address is not None

        async def collect_source(run_ctx: RunContext[Any], at_end: bool) -> int:
            state.read_seq += 1
            phase = 'end' if at_end else 'before'
            read_key = f'{run_id}:{state.read_seq}:{phase}:{run_ctx.run_step}'
            read_ctx = (
                replace(run_ctx, _capability=None)
                if self._effective_authority == 'operator'
                else replace(run_ctx, _capability=self)
            )
            batch = await self._read_source(read_ctx, resolved_address, read_key, at_end)
            self._enqueue_batch(run_ctx, batch)
            return len(batch)

        state.run_id = run_id
        state.address = resolved_address
        state.unregister = queue.register_incoming_collector(collect_source)

    async def _activate_transport(
        self,
        ctx: RunContext[AgentDepsT],
        state: _InboxState,
        queue: PendingMessageQueue,
        run_id: str,
        transport: InboxTransport,
    ) -> None:
        resolved_address = self._resolve_address(ctx, default_to_run_id=False)
        await transport.open_run(run_id, address=resolved_address)

        async def collect_native(run_ctx: RunContext[Any], at_end: bool) -> int:
            batch = await transport.read(
                run_id,
                address=resolved_address,
                max_messages=self.max_per_read,
                at_end=at_end,
            )
            self._enqueue_batch(run_ctx, batch)
            return len(batch)

        async def on_pause(run_ctx: RunContext[Any]) -> None:
            leftovers = await transport.drain_on_pause(run_id, address=resolved_address)
            if leftovers:
                self._enqueue_batch(run_ctx, leftovers)

        def close_if_empty_sync(run_ctx: RunContext[Any]) -> int:
            leftovers = transport.close_if_empty_sync(run_id, address=resolved_address)
            if leftovers:
                self._enqueue_batch(run_ctx, leftovers)
                return len(leftovers)
            return 0

        async def close_if_empty_async(run_ctx: RunContext[Any]) -> int:
            leftovers = await transport.close_if_empty(run_id, address=resolved_address)
            if leftovers:
                self._enqueue_batch(run_ctx, leftovers)
                return len(leftovers)
            return 0

        async def reopen_async(run_ctx: RunContext[Any]) -> None:
            await transport.reopen_run(run_id, address=resolved_address)

        state.transport = transport
        state.run_id = run_id
        state.address = resolved_address
        state.unregister = queue.register_incoming_collector(
            collect_native,
            on_close_if_empty=close_if_empty_sync,
            on_close_if_empty_async=close_if_empty_async,
            on_pause=on_pause,
            on_reopen_async=reopen_async,
        )

    async def on_activate(self, ctx: RunContext[AgentDepsT]) -> None:
        """Register the inbox collector when active at run start or loaded mid-run."""
        state = self._state(ctx)
        if state.unregister is not None:  # pragma: no cover
            return
        assert ctx.run_id is not None
        queue = run_queue(ctx)
        if self.source is not None:
            self._activate_source(ctx, state, queue, ctx.run_id)
            return

        transport = ctx.durability._inbox_transport()  # pyright: ignore[reportPrivateUsage]
        if transport is None:
            if ctx.durability.active:
                engine = ctx.durability.name or 'this durable engine'
                raise UserError(
                    f'`Inbox()` without a `source` is not supported under {engine}. '
                    'Pass a custom `InboxSource` via `Inbox(source=...)` instead.'
                )
            raise UserError(
                '`Inbox()` without a `source` requires a supported durable execution engine '
                '(such as Temporal or DBOS). Outside durable execution, use `AgentRun.enqueue()` or '
                'pass a custom `source=`.'
            )
        await self._activate_transport(ctx, state, queue, ctx.run_id, transport)

    async def on_deactivate(self, ctx: RunContext[AgentDepsT]) -> None:
        """Unregister the collector and drain/close any active native transport on unload or run exit."""
        state = self._state(ctx)
        if state.unregister is not None:
            state.unregister()
            state.unregister = None
        if state.transport is not None and state.run_id is not None:
            transport = state.transport
            state.transport = None
            if ctx.run_error is not None and not isinstance(ctx.run_error, Exception):
                # Do not record durable engine I/O when a BaseException (e.g. crash/cancellation) unwinds the run,
                # so crash recovery replays the step log cleanly.
                transport.abort_run(state.run_id, address=state.address)
                return
            leftovers = await transport.drain_on_pause(state.run_id, address=state.address)
            if leftovers and not run_queue(ctx).is_closed:
                self._enqueue_batch(ctx, leftovers)
