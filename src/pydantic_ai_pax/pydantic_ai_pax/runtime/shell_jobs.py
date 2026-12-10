"""Per-session watcher and run-delivery capability for background shell jobs."""

from __future__ import annotations

import logging
from collections.abc import AsyncGenerator, Awaitable, Callable
from contextlib import asynccontextmanager
from dataclasses import dataclass
from typing import Literal

import anyio
from anyio import CancelScope, create_task_group
from anyio.abc import TaskGroup

from pydantic_ai.capabilities import (
    AbstractCapability,
    CombinedCapability,
    WrapperCapability,
    WrapRunHandler,
    on_event,
)
from pydantic_ai.exceptions import ModelRetry, UserError
from pydantic_ai.messages import EnqueuedMessagesEvent, ToolCallPart, ToolResultSource, ToolReturn
from pydantic_ai.run import AgentRunResult
from pydantic_ai.tools import RunContext, ToolDefinition
from pydantic_ai.workspaces import WorkspaceError
from pydantic_ai_harness.guardrails import GuardrailError, ToolGuardrail
from pydantic_ai_harness.shell import BackgroundShellJob, ShellJobResultPart, ShellLaunchTool

_LOGGER = logging.getLogger(__name__)

POLL_MIN = 0.05
POLL_MAX = 1.0
"""Bounds of the backoff between `Job.status()` polls for a watched background shell job."""

_Priority = Literal['asap', 'when_idle']
_DeliverCompletion = Callable[['_CompletedJob', _Priority], Awaitable[str | None]]


@dataclass(kw_only=True)
class _WatchedJob:
    job: BackgroundShellJob
    scope: CancelScope


@dataclass(frozen=True, kw_only=True)
class _CompletedJob:
    """Raw finished job payload held until an active run screens and enqueues it."""

    job_id: str
    command: str
    tool_name: ShellLaunchTool
    tool_call_id: str | None
    exit_code: int | None
    output: str


@dataclass(frozen=True, kw_only=True)
class _RunReceiver:
    deliver: _DeliverCompletion
    dequeue: Callable[[str], bool]


@dataclass(frozen=True, kw_only=True)
class _InFlightResult:
    conversation_id: str
    completion: _CompletedJob
    receiver: _RunReceiver


def _enqueue_while_open(
    ctx: RunContext[object],
    part: ShellJobResultPart,
    *,
    priority: _Priority,
) -> str | None:
    """Enqueue `part` on `ctx`, or return `None` once the run takes no more queued messages."""
    try:
        return ctx.enqueue(part, priority=priority)
    except UserError:
        return None


def _unwrap_guardrails(capability: AbstractCapability[object]) -> list[ToolGuardrail[object]]:
    """Collect `ToolGuardrail` instances with a `result_guard` inside `capability`, innermost first."""
    found: list[ToolGuardrail[object]] = []
    stack: list[AbstractCapability[object]] = [capability]
    while stack:
        current = stack.pop()
        while isinstance(current, WrapperCapability):
            current = current.wrapped
        if isinstance(current, CombinedCapability):
            stack.extend(current.capabilities)
        elif isinstance(current, ToolGuardrail) and current.result_guard is not None:
            found.append(current)
    return found


def _active_tool_guardrails(ctx: RunContext[object]) -> list[ToolGuardrail[object]]:
    """Active `ToolGuardrail` capabilities with a `result_guard`, in `after_tool_execute` order."""
    active = ctx.active_capability_ids
    guards: list[ToolGuardrail[object]] = []
    seen: set[int] = set()
    for cap_id, capability in reversed(ctx.capabilities.items()):
        if cap_id not in active:
            continue
        for guard in _unwrap_guardrails(capability):
            if id(guard) not in seen:
                seen.add(id(guard))
                guards.append(guard)
    return guards


def _guard_call_args(
    guard: ToolGuardrail[object],
    completion: _CompletedJob,
) -> tuple[str | None, dict[str, object]]:
    """Tool name and arguments for screening `completion` with `guard`, or `(None, {})` when unguarded."""
    if guard.tools is None or completion.tool_name in guard.tools:
        return completion.tool_name, {'command': completion.command}
    if completion.tool_name == 'start_command' and 'check_command' in guard.tools:
        return 'check_command', {'command_id': completion.job_id}
    return None, {}


def _result_text(value: object) -> str:
    if isinstance(value, ToolReturn):
        value = value.return_value
    return value if isinstance(value, str) else str(value)


async def _screen_completion(
    ctx: RunContext[object],
    completion: _CompletedJob,
) -> ShellJobResultPart:
    """Run active `ToolGuardrail` result guards on `completion` before building its `ShellJobResultPart`."""
    screened: object = completion.output
    outcome: str | None = 'failed' if completion.exit_code not in (None, 0) else None
    for guard in _active_tool_guardrails(ctx):
        call_name, args = _guard_call_args(guard, completion)
        if call_name is None:
            continue
        call = ToolCallPart(tool_name=call_name, args=args, tool_call_id=completion.tool_call_id or '')
        tool_def = ToolDefinition(name=call_name)
        try:
            screened = await guard.after_tool_execute(
                ctx,
                call=call,
                tool_def=tool_def,
                args=args,
                result=screened,
            )
        except ModelRetry as exc:
            screened = exc.message
            outcome = 'failed'
    return ShellJobResultPart(
        content=_result_text(screened),
        source=ToolResultSource(tool_name=completion.tool_name, tool_call_id=completion.tool_call_id),
        tool_name=completion.tool_name,
        tool_call_id=completion.tool_call_id,
        outcome=outcome,
    )


class ShellJobWatcher:
    """Per-session watcher over background shell jobs launched by this conversation's agent runs.

    Watches each job via `BackgroundShellJob.status()` inside `opened()`. When a job exits while a run
    is active, its completion is screened by active tool result guards and enqueued as a
    `ShellJobResultPart` with `'when_idle'` priority; when idle between turns, it is queued and
    `wake()` triggers an automated turn that screens and drains it as `'asap'`.
    """

    def __init__(
        self,
        *,
        conversation_id: Callable[[], str],
        can_wake: Callable[[], bool],
        wake: Callable[[], bool],
        poll_min: float = POLL_MIN,
        poll_max: float = POLL_MAX,
        sleep: Callable[[float], Awaitable[None]] = anyio.sleep,
    ) -> None:
        self._conversation_id = conversation_id
        self._can_wake = can_wake
        self._wake = wake
        self.poll_min = poll_min
        self.poll_max = poll_max
        self.sleep = sleep
        self._group: TaskGroup | None = None
        self._watched: dict[str, _WatchedJob] = {}
        self._pending: dict[str, list[_CompletedJob]] = {}
        self._in_flight: dict[str, _InFlightResult] = {}
        self._receivers: dict[str, list[_RunReceiver]] = {}

    @property
    def is_open(self) -> bool:
        """Whether the watcher task group is currently open."""
        return self._group is not None

    @asynccontextmanager
    async def opened(self) -> AsyncGenerator[ShellJobWatcher]:
        """Run background shell job watchers for the lifetime of this session loop.

        Unwraps a single-exception group so an exception raised by the session loop propagates unchanged.
        """
        if self._group is not None:
            raise RuntimeError('`ShellJobWatcher` is already opened.')
        try:
            async with create_task_group() as group:
                self._group = group
                try:
                    yield self
                finally:
                    self._group = None
                    group.cancel_scope.cancel()
        except BaseExceptionGroup as errors:
            if len(errors.exceptions) == 1:
                raise errors.exceptions[0] from None
            raise  # pragma: no cover -- watcher tasks catch expected errors and never raise beside the body.
        finally:
            self._watched.clear()

    def on_job_started(self, job: BackgroundShellJob) -> None:
        """Start watching `job` when it belongs to the active conversation and this session can wake."""
        if self._group is None or not self._can_wake():
            return
        if job.conversation_id != self._conversation_id():
            return
        if job.job_id in self._watched:
            return
        watched = _WatchedJob(job=job, scope=CancelScope())
        self._watched[job.job_id] = watched
        self._group.start_soon(self._watch, watched, name=f'pax-shell-job-{job.job_id[:8]}')

    def on_job_stopped(self, job_id: str, *, conversation_id: str | None) -> None:
        """Stop watching `job_id` and drop any undelivered result already collected by a tool call."""
        watched = self._watched.get(job_id)
        if watched is not None and (conversation_id is None or watched.job.conversation_id == conversation_id):
            watched.scope.cancel()
        self._drop_pending(job_id=job_id, conversation_id=conversation_id)
        self._drop_in_flight(job_id=job_id, conversation_id=conversation_id)

    def clear(self, *, conversation_id: str | None = None) -> None:
        """Cancel active watches and drop queued results, for one conversation or all."""
        for watched in list(self._watched.values()):
            if conversation_id is None or watched.job.conversation_id == conversation_id:
                watched.scope.cancel()
        if conversation_id is None:
            self._pending.clear()
        else:
            self._pending.pop(conversation_id, None)
        self._drop_in_flight(job_id=None, conversation_id=conversation_id)

    def waiting(self, conversation_id: str) -> bool:
        """Whether at least one finished shell job result awaits delivery for `conversation_id`."""
        return bool(self._pending.get(conversation_id))

    @asynccontextmanager
    async def receiving(
        self,
        *,
        conversation_id: str,
        deliver: _DeliverCompletion,
        dequeue: Callable[[str], bool],
    ) -> AsyncGenerator[None]:
        """Attach an active run to drain pending job results as `'asap'` and live finishes as `'when_idle'`."""
        receiver = _RunReceiver(deliver=deliver, dequeue=dequeue)
        self._receivers.setdefault(conversation_id, []).append(receiver)
        failed = False
        try:
            await self._drain_pending(conversation_id, receiver)
            yield
        except BaseException:
            failed = True
            raise
        finally:
            self._unregister_receiver(conversation_id, receiver)
            remaining = [
                (enqueue_id, entry) for enqueue_id, entry in self._in_flight.items() if entry.receiver is receiver
            ]
            for enqueue_id, entry in remaining:
                self._in_flight.pop(enqueue_id, None)
                self._pending.setdefault(entry.conversation_id, []).append(entry.completion)
            if remaining and not failed:
                self._wake_if_active(conversation_id)

    async def _drain_pending(self, conversation_id: str, receiver: _RunReceiver) -> None:
        queued = self._pending.pop(conversation_id, [])
        for index, completion in enumerate(queued):
            try:
                delivered = await self._deliver_to_receiver(conversation_id, completion, receiver, priority='asap')
            except BaseException:
                if remaining := queued[index + 1 :]:
                    self._pending.setdefault(conversation_id, []).extend(remaining)
                raise
            if not delivered:
                if remaining := queued[index + 1 :]:
                    self._pending.setdefault(conversation_id, []).extend(remaining)
                return

    def acknowledge(self, enqueue_id: str) -> None:
        """Mark an enqueued `ShellJobResultPart` as delivered into message history."""
        self._in_flight.pop(enqueue_id, None)

    async def _watch(self, watched: _WatchedJob) -> None:
        job = watched.job
        delay = self.poll_min
        try:
            with watched.scope:
                while True:
                    try:
                        running, _ = await job.status()
                    except (WorkspaceError, OSError):
                        _LOGGER.debug(
                            'Stopping watch for shell job %s after workspace error', job.job_id, exc_info=True
                        )
                        return
                    if not running:
                        break
                    await self.sleep(delay)
                    delay = min(delay * 2, self.poll_max)
                try:
                    exit_code, output = await job.read_result()
                except (WorkspaceError, OSError):
                    _LOGGER.debug('Could not read finished shell job %s', job.job_id, exc_info=True)
                    return
                conversation_id = job.conversation_id
                if conversation_id is None or conversation_id != self._conversation_id():
                    return
                completion = _CompletedJob(
                    job_id=job.job_id,
                    command=job.command,
                    tool_name=job.tool_name,
                    tool_call_id=job.tool_call_id,
                    exit_code=exit_code,
                    output=output,
                )
                await self._deliver(conversation_id, completion)
        finally:
            if self._watched.get(job.job_id) is watched:
                del self._watched[job.job_id]

    async def _deliver(self, conversation_id: str, completion: _CompletedJob) -> None:
        receivers = self._receivers.get(conversation_id)
        if receivers:
            try:
                if await self._deliver_to_receiver(conversation_id, completion, receivers[-1], priority='when_idle'):
                    return
            except GuardrailError:
                _LOGGER.warning('Blocked async shell job result %s via guardrail', completion.job_id)
                return
        else:
            self._pending.setdefault(conversation_id, []).append(completion)
        self._wake_if_active(conversation_id)

    async def _deliver_to_receiver(
        self,
        conversation_id: str,
        completion: _CompletedJob,
        receiver: _RunReceiver,
        *,
        priority: _Priority,
    ) -> bool:
        enqueue_id = await receiver.deliver(completion, priority)
        if enqueue_id is not None:
            self._in_flight[enqueue_id] = _InFlightResult(
                conversation_id=conversation_id,
                completion=completion,
                receiver=receiver,
            )
            return True
        self._pending.setdefault(conversation_id, []).append(completion)
        return False

    def _wake_if_active(self, conversation_id: str) -> None:
        if conversation_id == self._conversation_id() and self._can_wake():
            self._wake()

    def _unregister_receiver(self, conversation_id: str, receiver: _RunReceiver) -> None:
        receivers = self._receivers.get(conversation_id)
        if receivers is None:  # pragma: no cover
            return
        receivers.remove(receiver)
        if not receivers:
            del self._receivers[conversation_id]

    def _drop_pending(self, *, job_id: str, conversation_id: str | None) -> None:
        keys = list(self._pending) if conversation_id is None else [conversation_id]
        for cid in keys:
            pending = self._pending.get(cid)
            if not pending:
                continue
            kept = [item for item in pending if item.job_id != job_id]
            if kept:
                self._pending[cid] = kept
            else:
                del self._pending[cid]

    def _drop_in_flight(self, *, job_id: str | None, conversation_id: str | None) -> None:
        matching = [
            (enqueue_id, entry)
            for enqueue_id, entry in self._in_flight.items()
            if (job_id is None or entry.completion.job_id == job_id)
            and (conversation_id is None or entry.conversation_id == conversation_id)
        ]
        for enqueue_id, entry in matching:
            self._in_flight.pop(enqueue_id, None)
            entry.receiver.dequeue(enqueue_id)


class ShellJobReports(AbstractCapability[object]):
    """Deliver finished background shell job results into a run via core's queued-message seam."""

    def __init__(self, watcher: ShellJobWatcher, *, conversation_id: str) -> None:
        self.watcher = watcher
        self.conversation_id = conversation_id
        self.id = 'shell_job_reports'

    async def wrap_run(self, ctx: RunContext[object], *, handler: WrapRunHandler) -> AgentRunResult[object]:
        async def deliver(completion: _CompletedJob, priority: _Priority) -> str | None:
            part = await _screen_completion(ctx, completion)
            return _enqueue_while_open(ctx, part, priority=priority)

        async with self.watcher.receiving(
            conversation_id=self.conversation_id,
            deliver=deliver,
            dequeue=ctx.dequeue,
        ):
            return await handler()

    @on_event(EnqueuedMessagesEvent)
    async def delivered(self, ctx: RunContext[object], event: EnqueuedMessagesEvent) -> None:
        self.watcher.acknowledge(event.enqueue_id)
