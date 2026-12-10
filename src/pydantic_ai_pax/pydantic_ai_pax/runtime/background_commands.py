"""Conversation-owned background shell command observation, outside terminal rendering."""

from __future__ import annotations

import time
from collections.abc import AsyncGenerator, Callable
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from typing import Literal

import anyio

from pydantic_ai import AgentStreamEvent
from pydantic_ai.workspaces import Workspace, WorkspaceRef
from pydantic_ai_harness.shell import CommandFinishedEvent, CommandHandle, CommandStatus
from pydantic_ai_harness.sub_agents import TaskProgressEvent
from pydantic_ai_pax.ui.rendering.status import BackgroundCommandCounts

DEFAULT_POLL_INTERVAL = 2.0
"""Seconds between liveness refreshes while a conversation has active or unknown background commands."""

DEFAULT_PROBE_TIMEOUT = 5.0
"""Deadline in seconds for one background liveness probe."""

DEFAULT_MAX_CONCURRENT_PROBES = 8
"""Maximum concurrent liveness probes per observer refresh pass."""

DEFAULT_MAX_UNKNOWN_BACKOFF = 60.0
"""Upper bound in seconds on exponential backoff between retries for repeatedly-`unknown` entries."""

CommandKey = tuple[WorkspaceRef, str]


def shell_finished_event(event: AgentStreamEvent | None) -> CommandFinishedEvent | None:
    """Return `event` when it is a `CommandFinishedEvent`, unwrapping forwarded `TaskProgressEvent`s."""
    while isinstance(event, TaskProgressEvent):
        event = event.event
    return event if isinstance(event, CommandFinishedEvent) else None


@dataclass(kw_only=True)
class _TrackedCommand:
    handle: CommandHandle
    state: Literal['running', 'unknown'] = 'unknown'
    generation: int = 0
    unknown_streak: int = 0
    next_probe_at: float = 0.0


class BackgroundCommandStore:
    """In-memory, process-scoped registry of conversation-owned detached shell jobs.

    Jobs are keyed per conversation by `(workspace.ref, handle.directory)`, isolating unrelated sessions sharing
    a working directory and deduplicating replays and reattachments without scanning the workspace.
    State does not persist across Pax restarts. Finished or lost jobs are dropped immediately, releasing their
    workspace handles, and conversations are cleared on deletion.
    """

    def __init__(self) -> None:
        self._by_conversation: dict[str, dict[CommandKey, _TrackedCommand]] = {}
        self._observers: list[BackgroundCommandObserver] = []

    def join(self, observer: BackgroundCommandObserver) -> None:
        """Subscribe `observer` to updates for whichever conversation it currently shows."""
        if observer not in self._observers:
            self._observers.append(observer)

    def leave(self, observer: BackgroundCommandObserver) -> None:
        """Unsubscribe `observer` when its session closes."""
        if observer in self._observers:
            self._observers.remove(observer)

    def drop(self, conversation_id: str) -> None:
        """Drop all tracked jobs for `conversation_id`, releasing their workspace handles."""
        if self._by_conversation.pop(conversation_id, None) is not None:
            self._notify(conversation_id, wake=True, changed=True)

    def record(self, conversation_id: str, workspace: Workspace | None, event: CommandFinishedEvent) -> bool:
        """Record a shell tool's `CommandFinishedEvent` under `conversation_id`.

        Returns whether observation was scheduled (only when the command survived the tool's wait and its
        workspace carries a stable `WorkspaceRef`). `exit_code=None` never assumes liveness: new entries
        start in `'unknown'` until probed.
        """
        if workspace is None or (ref := workspace.ref) is None:
            return False
        handle = CommandHandle.from_event(workspace, event)
        if handle is None:
            return False

        key: CommandKey = (ref, handle.directory)
        if event.exit_code is not None:
            return self._record_finished(conversation_id, key)

        jobs = self._by_conversation.setdefault(conversation_id, {})
        if (existing := jobs.get(key)) is not None:
            if existing.handle.workspace is not workspace:
                existing.handle = handle
            existing.generation += 1
            existing.unknown_streak = 0
            existing.next_probe_at = 0.0
            changed = False
        else:
            jobs[key] = _TrackedCommand(handle=handle)
            changed = True

        self._notify(conversation_id, wake=True, changed=changed)
        return True

    def _record_finished(self, conversation_id: str, key: CommandKey) -> bool:
        jobs = self._by_conversation.get(conversation_id)
        if jobs is None or key not in jobs:
            return False
        del jobs[key]
        if not jobs:
            del self._by_conversation[conversation_id]
        self._notify(conversation_id, wake=False, changed=True)
        return False

    def counts(self, conversation_id: str) -> BackgroundCommandCounts:
        """Cached live and unknown counts for `conversation_id`; does no I/O."""
        jobs = self._by_conversation.get(conversation_id)
        if not jobs:
            return BackgroundCommandCounts()
        running = sum(entry.state == 'running' for entry in jobs.values())
        unknown = sum(entry.state == 'unknown' for entry in jobs.values())
        return BackgroundCommandCounts(running=running, unknown=unknown)

    def statuses(self, conversation_id: str) -> dict[CommandKey, CommandStatus]:
        """Current observed status of every active tracked job in `conversation_id`."""
        jobs = self._by_conversation.get(conversation_id)
        if not jobs:
            return {}
        return {key: CommandStatus(state=entry.state) for key, entry in jobs.items()}

    def has_active(self, conversation_id: str) -> bool:
        """Whether `conversation_id` has any job needing initial or periodic liveness checks."""
        return bool(self._by_conversation.get(conversation_id))

    def active(
        self, conversation_id: str, *, now: float | None = None
    ) -> list[tuple[CommandKey, _TrackedCommand, int]]:
        """Entries needing a probe in `conversation_id`, paired with their key and current generation."""
        jobs = self._by_conversation.get(conversation_id)
        if not jobs:
            return []
        return [
            (key, entry, entry.generation) for key, entry in jobs.items() if now is None or entry.next_probe_at <= now
        ]

    def next_wait(self, conversation_id: str, *, now: float, poll_interval: float) -> float | None:
        """Seconds until the next due probe for `conversation_id`, or `None` when no jobs remain."""
        jobs = self._by_conversation.get(conversation_id)
        if not jobs:
            return None
        if any(entry.state == 'running' or entry.next_probe_at <= now for entry in jobs.values()):
            return poll_interval
        return min(entry.next_probe_at for entry in jobs.values()) - now

    def apply(
        self,
        conversation_id: str,
        key: CommandKey,
        entry: _TrackedCommand,
        generation: int,
        result: CommandStatus,
        *,
        now: float,
        backoff_base: float = DEFAULT_POLL_INTERVAL,
        max_backoff: float = DEFAULT_MAX_UNKNOWN_BACKOFF,
    ) -> bool:
        """Apply `result` if no newer event superseded `generation`; returns whether counts changed."""
        jobs = self._by_conversation.get(conversation_id)
        if jobs is None or jobs.get(key) is not entry or entry.generation != generation:
            return False
        if result.state in ('finished', 'lost'):
            del jobs[key]
            if not jobs:
                del self._by_conversation[conversation_id]
            return True
        if result.state == 'running':
            entry.unknown_streak = 0
            entry.next_probe_at = 0.0
        else:
            entry.unknown_streak += 1
            delay = min(backoff_base * (1 << min(entry.unknown_streak, 30)), max_backoff)
            entry.next_probe_at = now + delay
        changed = entry.state != result.state
        entry.state = result.state
        return changed

    def _notify(self, conversation_id: str, *, wake: bool, changed: bool) -> None:
        for observer in list(self._observers):
            if observer.conversation_id() != conversation_id:
                continue
            if wake:
                observer.wake()
            if changed:
                observer.notify_changed()


@dataclass(kw_only=True)
class BackgroundCommandObserver:
    """One session's background observer for its active conversation's detached shell jobs.

    Refreshes outside rendering; stopping `opened()` cancels only the observation loop and never
    signals or kills persistent commands.
    """

    store: BackgroundCommandStore
    conversation_id: Callable[[], str]
    enabled: Callable[[], bool] = lambda: True
    on_change: Callable[[], None] = lambda: None
    poll_interval: float = DEFAULT_POLL_INTERVAL
    probe_timeout: float = DEFAULT_PROBE_TIMEOUT
    max_concurrent_probes: int = DEFAULT_MAX_CONCURRENT_PROBES
    max_unknown_backoff: float = DEFAULT_MAX_UNKNOWN_BACKOFF
    clock: Callable[[], float] = time.monotonic
    _wake: anyio.Event = field(default_factory=anyio.Event, init=False, repr=False)
    _probe_lock: anyio.Lock | None = field(default=None, init=False, repr=False)
    _limiter: anyio.CapacityLimiter = field(init=False, repr=False)
    _running: bool = field(default=False, init=False, repr=False)

    def __post_init__(self) -> None:
        self._limiter = anyio.CapacityLimiter(self.max_concurrent_probes)
        self.join()

    def join(self) -> None:
        """Subscribe to `store` updates."""
        self.store.join(self)

    def close(self) -> None:
        """Unsubscribe from `store` so closed sessions are not retained."""
        self.store.leave(self)

    @property
    def running(self) -> bool:
        """Whether the background watch loop is active inside `opened()`."""
        return self._running

    def counts(self) -> BackgroundCommandCounts:
        """Cached counts for the active conversation; safe to call during footer rendering."""
        return self.store.counts(self.conversation_id())

    def has_active(self) -> bool:
        """Whether the active conversation has jobs that need probing."""
        return self.store.has_active(self.conversation_id())

    def wake(self) -> None:
        """Wake the background observer after an event, conversation switch, or layout change."""
        self._wake.set()

    def notify_changed(self) -> None:
        """Tell the UI the displayed counts changed."""
        self.on_change()

    def _lock(self) -> anyio.Lock:
        if self._probe_lock is None:
            self._probe_lock = anyio.Lock()
        return self._probe_lock

    async def _probe_into(self, results: list[CommandStatus], index: int, entry: _TrackedCommand) -> None:
        async with self._limiter:
            try:
                results[index] = await entry.handle.status(timeout=self.probe_timeout)
            except Exception:  # noqa: BLE001 -- backend-specific probe errors must not cancel the session loop
                results[index] = CommandStatus(state='unknown')

    async def refresh(self) -> BackgroundCommandCounts:
        """Run one probe pass over all active jobs of the current conversation."""
        return await self._refresh(due_only=False)

    async def _refresh(self, *, due_only: bool) -> BackgroundCommandCounts:
        async with self._lock():
            cid = self.conversation_id()
            now = self.clock()
            targets = self.store.active(cid, now=now if due_only else None)
            if not targets:
                return self.store.counts(cid)
            results: list[CommandStatus] = [CommandStatus(state='unknown')] * len(targets)
            async with anyio.create_task_group() as group:
                for index, (_, entry, _) in enumerate(targets):
                    group.start_soon(self._probe_into, results, index, entry)
            finished_at = self.clock()
            changed = False
            for (key, entry, generation), result in zip(targets, results):
                if self.store.apply(
                    cid,
                    key,
                    entry,
                    generation,
                    result,
                    now=finished_at,
                    backoff_base=self.poll_interval,
                    max_backoff=self.max_unknown_backoff,
                ):
                    changed = True
            if changed:
                self.notify_changed()
            return self.store.counts(cid)

    @asynccontextmanager
    async def opened(self) -> AsyncGenerator[None]:
        """Run background liveness refreshes for this session, stopping cleanly on exit."""
        self._running = True
        try:
            async with anyio.create_task_group() as group:
                group.start_soon(self._watch)
                try:
                    yield
                finally:
                    group.cancel_scope.cancel()
        except BaseExceptionGroup as errors:
            if len(errors.exceptions) == 1:
                raise errors.exceptions[0] from None
            # Only the caller's body raises: `_watch` catches probe errors.
            raise  # pragma: no cover
        finally:
            self._running = False

    async def _watch(self) -> None:
        while True:
            if not self.enabled() or not self.has_active():
                wake = self._wake = anyio.Event()
                await wake.wait()
                continue
            wake = self._wake = anyio.Event()
            await self._refresh(due_only=True)
            if (
                self.enabled()
                and not wake.is_set()
                and (
                    wait := self.store.next_wait(
                        self.conversation_id(), now=self.clock(), poll_interval=self.poll_interval
                    )
                )
                is not None
            ):
                with anyio.move_on_after(wait):
                    await wake.wait()
