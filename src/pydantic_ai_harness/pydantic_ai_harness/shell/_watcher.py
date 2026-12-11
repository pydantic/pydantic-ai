"""Host-owned watcher and run-delivery capability for background shell jobs."""

from __future__ import annotations

import logging
from collections.abc import AsyncGenerator, Awaitable, Callable, Generator
from contextlib import asynccontextmanager, contextmanager
from dataclasses import dataclass

import anyio
from anyio import CancelScope, create_task_group
from anyio.abc import TaskGroup

from pydantic_ai.capabilities import (
    AbstractCapability,
    AgentNode,
    NodeResult,
    ValidatedToolArgs,
    WrapRunHandler,
    on_event,
)
from pydantic_ai.messages import (
    EnqueuedMessagesEvent,
    InstructionCapabilityPart,
    InstructionPart,
    OperatorSource,
    OperatorText,
    ToolCallPart,
)
from pydantic_ai.output import PendingModelResponse
from pydantic_ai.run import AgentRunResult
from pydantic_ai.tools import DeferredToolRequests, RunContext, ToolDefinition
from pydantic_ai.workspaces import WorkspaceError
from pydantic_ai_harness._report_delivery import DeliveryTracker, EnqueuePriority, enqueue_while_open
from pydantic_ai_harness._typeguards import is_tool_return
from pydantic_ai_harness.shell._capability import Shell
from pydantic_ai_harness.shell._events import (
    BackgroundShellJob,
    CommandBackgroundedEvent,
    CommandCollectedEvent,
    ShellLaunchTool,
)
from pydantic_graph import End

_LOGGER = logging.getLogger(__name__)

POLL_MIN = 0.05
POLL_MAX = 1.0
"""Bounds of the backoff between `BackgroundShellJob.status()` polls for a watched background shell job."""

LIVENESS_CHECK_INTERVAL = 30.0
"""Seconds between `BackgroundShellJob.is_alive()` checks while a watched job's `status.json` still reports running.

Reading `status.json` is cheap, whereas `is_alive()` spawns a process in the workspace (PowerShell on Windows, a
network round trip on remote workspaces). Throttling liveness checks bounds steady-state cost for long-running
jobs while still dropping a watch whose supervisor was SIGKILLed without publishing a status.
"""

_AUTOMATIC_NOTIFICATION_HINT = (
    'You are notified automatically when a background shell job finishes; do not poll in a loop waiting for it.'
)

_DeliverCompletion = Callable[['_CompletedJob', EnqueuePriority], str | None]


@dataclass(kw_only=True)
class ShellJobFinishedPart(InstructionCapabilityPart, namespace='shell', name='job_finished'):
    """Application-voice notice telling the model a background shell job finished and how to read it."""

    job_id: str
    """The finished background job's ID."""

    tool_name: ShellLaunchTool
    """The `Shell` tool that launched the job (`'shell'` or `'start_command'`)."""

    output_path: str
    """Path to the job's output log inside the workspace."""

    exit_code: int
    """The job's published exit code."""

    tool_call_id: str | None = None
    """The call id of the tool call that launched the job, if any."""


@dataclass(kw_only=True)
class _WatchedJob:
    job: BackgroundShellJob
    conversation_id: str
    scope: CancelScope


@dataclass(frozen=True, kw_only=True)
class _CompletedJob:
    """Finished job metadata held until an active run enqueues its completion notice."""

    job_id: str
    pid: int
    tool_name: ShellLaunchTool
    tool_call_id: str | None
    output_path: str
    exit_code: int


@dataclass(frozen=True, kw_only=True)
class _RunReceiver:
    deliver: _DeliverCompletion
    dequeue: Callable[[str], bool]


def _completion_part(completion: _CompletedJob) -> ShellJobFinishedPart:
    if completion.tool_name == 'start_command':
        text = (
            f'Background shell job {completion.job_id} finished (exit code {completion.exit_code}); '
            'read its output with `check_command`.'
        )
    else:
        text = (
            f'Background shell job {completion.job_id} (PID {completion.pid}) '
            f'finished (exit code {completion.exit_code}); its output log is `{completion.output_path}`.'
        )
    return ShellJobFinishedPart(
        content=OperatorText(text),
        source=OperatorSource(),
        job_id=completion.job_id,
        tool_name=completion.tool_name,
        tool_call_id=completion.tool_call_id,
        output_path=completion.output_path,
        exit_code=completion.exit_code,
    )


def _call_text(args: ValidatedToolArgs, result: object) -> str:
    """The string values of a tool call's args and result: what the call could have referenced."""
    parts: list[str] = []
    if isinstance(result, str):
        parts.append(result)
    elif is_tool_return(result) and isinstance(result.return_value, str):
        parts.append(result.return_value)
    stack: list[object] = [args]
    while stack:
        current = stack.pop()
        if isinstance(current, str):
            parts.append(current)
        elif isinstance(current, dict):
            stack.extend(current.values())  # pyright: ignore[reportUnknownArgumentType]
        elif isinstance(current, (list, tuple, set, frozenset)):
            stack.extend(current)  # pyright: ignore[reportUnknownArgumentType]
    return chr(10).join(parts)


def _references_job(job: BackgroundShellJob | _CompletedJob, text: str) -> bool:
    """Whether `text` names `job` by its id, output/status file, or supervisor `PID` with exit code."""
    if job.job_id in text:
        return True
    if isinstance(job, _CompletedJob):
        return job.output_path in text
    return job.status_path in text or f'"pid": {job.pid}, "exit_code": ' in text


def _has_background_shell(ctx: RunContext[object]) -> bool:
    """Whether an active `Shell` capability on `ctx` offers background jobs (`shell` or `start_command`)."""
    active = ctx.active_capability_ids
    return any(
        isinstance(cap, Shell) and ('shell' in cap.tools or 'start_command' in cap.tools) and cap_id in active
        for cap_id, cap in ctx.capabilities.items()
    )


class ShellJobWatcher:
    """Host-owned watcher over background shell jobs launched by a session's conversations.

    Watches each job via `BackgroundShellJob.status()` (and throttled `is_alive()` checks) inside `opened()`
    without reading or injecting command output out-of-band. Jobs collected by `check_command`, stopped by
    `stop_command`, or whose `status()` already reports finished when a later tool call in the same run
    completes are settled via `on_job_collected()`. A job whose supervisor exits without publishing a status
    drops its watch. Uncollected completions finishing during a run are enqueued as `'when_idle'`
    `ShellJobFinishedPart` notices right before the run ends; jobs finishing while idle trigger `wake()` for
    one automated turn that delivers the notices as `'asap'` so the model collects output through normal tools
    and hooks. Watches and pending notices stay keyed by conversation across switches in the same process.
    """

    def __init__(
        self,
        *,
        conversation_id: Callable[[], str],
        can_wake: Callable[[], bool],
        wake: Callable[[], bool],
        poll_min: float = POLL_MIN,
        poll_max: float = POLL_MAX,
        liveness_check_interval: float = LIVENESS_CHECK_INTERVAL,
        sleep: Callable[[float], Awaitable[None]] = anyio.sleep,
        clock: Callable[[], float] = anyio.current_time,
    ) -> None:
        self._conversation_id = conversation_id
        self._can_wake = can_wake
        self._wake = wake
        self.poll_min = poll_min
        self.poll_max = poll_max
        self.liveness_check_interval = liveness_check_interval
        self.sleep = sleep
        self.clock = clock
        self._group: TaskGroup | None = None
        self._watched: dict[str, _WatchedJob] = {}
        self._pending: dict[str, list[_CompletedJob]] = {}
        self._delivery: DeliveryTracker[str, _CompletedJob, _RunReceiver] = DeliveryTracker()
        self._settled_jobs: dict[str, set[str]] = {}

    @property
    def is_open(self) -> bool:
        """Whether the watcher task group is currently open."""
        return self._group is not None

    @property
    def active(self) -> bool:
        """Whether this watcher is open and able to wake the session."""
        return self._group is not None and self._can_wake()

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
            # Watcher tasks catch expected workspace/OS errors and never raise beside the body.
            raise  # pragma: no cover
        finally:
            self._watched.clear()

    def on_job_started(self, job: BackgroundShellJob) -> None:
        """Start watching `job` when it belongs to the active conversation and this session can wake."""
        if self._group is None or not self._can_wake():
            return
        conversation_id = job.conversation_id
        if conversation_id is None or conversation_id != self._conversation_id():
            return
        if job.job_id in self._watched or self._is_settled(conversation_id, job.job_id):
            return
        watched = _WatchedJob(job=job, conversation_id=conversation_id, scope=CancelScope())
        self._watched[job.job_id] = watched
        self._group.start_soon(self._watch, watched, name=f'shell-job-{job.job_id[:8]}')

    def on_job_collected(self, job_id: str, *, conversation_id: str | None) -> None:
        """Stop watching `job_id`, mark it collected by a tool call, and drop any undelivered notice."""
        watched = self._watched.get(job_id)
        target_cid = conversation_id
        if watched is not None and (conversation_id is None or watched.conversation_id == conversation_id):
            target_cid = watched.conversation_id
            watched.scope.cancel()
        if target_cid is not None:
            self._mark_settled(target_cid, job_id)
        self._drop_pending(job_id=job_id, conversation_id=conversation_id)
        self._drop_in_flight(job_id=job_id, conversation_id=conversation_id, mark_settled=True)

    async def settle_finished_shell_jobs(
        self,
        *,
        conversation_id: str,
        exclude_call_id: str,
        referenced: Callable[[BackgroundShellJob | _CompletedJob], bool],
    ) -> None:
        """Settle a referenced `shell`-launched job in `conversation_id` whose `status()` already reports finished."""
        for job_id, watched_job in self._shell_jobs_for(conversation_id, exclude_call_id=exclude_call_id):
            if not referenced(watched_job):
                continue
            if await self._confirm_stopped(watched_job):
                self.on_job_collected(job_id, conversation_id=conversation_id)

    async def _confirm_stopped(self, watched_job: BackgroundShellJob | _CompletedJob) -> bool:
        """Confirm `watched_job` has stopped via `status()` (already finished when a `_CompletedJob`)."""
        if isinstance(watched_job, _CompletedJob):
            return True
        try:
            running, _ = await watched_job.status()
        except (WorkspaceError, OSError):
            return False
        return not running

    def _shell_jobs_for(
        self,
        conversation_id: str,
        *,
        exclude_call_id: str,
    ) -> list[tuple[str, BackgroundShellJob | _CompletedJob]]:
        jobs: dict[str, BackgroundShellJob | _CompletedJob] = {}
        for watched in self._watched.values():
            job = watched.job
            if (
                watched.conversation_id == conversation_id
                and job.tool_name == 'shell'
                and job.tool_call_id != exclude_call_id
            ):
                jobs[job.job_id] = job
        completed = [
            *self._pending.get(conversation_id, ()),
            *self._delivery.in_flight_items(conversation_id),
        ]
        for completion in completed:
            if completion.tool_name == 'shell' and completion.tool_call_id != exclude_call_id:
                jobs.setdefault(completion.job_id, completion)
        return list(jobs.items())

    def wake_if_waiting(self) -> None:
        """Wake the active conversation when it already has pending completion notices (e.g. after resume)."""
        conversation_id = self._conversation_id()
        if self._pending.get(conversation_id):
            self._wake_if_active(conversation_id)

    def clear(self, *, conversation_id: str | None = None) -> None:
        """Cancel active watches and drop queued notices, for one conversation or all."""
        for watched in list(self._watched.values()):
            if conversation_id is None or watched.conversation_id == conversation_id:
                watched.scope.cancel()
        if conversation_id is None:
            self._pending.clear()
            self._settled_jobs.clear()
        else:
            self._pending.pop(conversation_id, None)
            self._settled_jobs.pop(conversation_id, None)
        self._drop_in_flight(job_id=None, conversation_id=conversation_id)

    def waiting(self, conversation_id: str) -> bool:
        """Whether at least one finished shell job notice awaits delivery for `conversation_id`."""
        return bool(self._pending.get(conversation_id))

    @contextmanager
    def receiving(
        self,
        *,
        conversation_id: str,
        deliver: _DeliverCompletion,
        dequeue: Callable[[str], bool],
    ) -> Generator[None]:
        """Attach an active run to drain pending job notices as `'asap'` at start and `'when_idle'` at run end."""
        receiver = _RunReceiver(deliver=deliver, dequeue=dequeue)
        self._delivery.register(conversation_id, receiver)
        failed = False
        queue_closed_at_start = False
        try:
            queue_closed_at_start = not self._drain_pending(conversation_id, receiver, priority='asap')
            yield
        except BaseException:
            failed = True
            raise
        finally:
            for cid, completion in self._delivery.unregister(conversation_id, receiver):
                self._pending.setdefault(cid, []).append(completion)
            if (
                not failed
                and not queue_closed_at_start
                and not self._delivery.has_receivers(conversation_id)
                and self._pending.get(conversation_id)
            ):
                self._wake_if_active(conversation_id)

    def drain_when_idle(self, conversation_id: str) -> None:
        """Enqueue uncollected completion notices for `conversation_id` as `'when_idle'` before a run ends."""
        receiver = self._delivery.active(conversation_id)
        if receiver is None or not self._pending.get(conversation_id):
            return
        self._drain_pending(conversation_id, receiver, priority='when_idle')

    def _drain_pending(
        self,
        conversation_id: str,
        receiver: _RunReceiver,
        *,
        priority: EnqueuePriority,
    ) -> bool:
        queued = self._pending.pop(conversation_id, [])
        for index, completion in enumerate(queued):
            if not self._deliver_to_receiver(conversation_id, completion, receiver, priority=priority):
                self._pending[conversation_id] = [*queued[index:], *self._pending.get(conversation_id, [])]
                return False
        return True

    def acknowledge(self, enqueue_id: str) -> None:
        """Mark an enqueued `ShellJobFinishedPart` as delivered into message history."""
        acked = self._delivery.acknowledge(enqueue_id)
        if acked is not None:
            conversation_id, completion = acked
            self._mark_settled(conversation_id, completion.job_id)

    async def _watch(self, watched: _WatchedJob) -> None:
        job = watched.job
        delay = self.poll_min
        last_liveness_check = self.clock()
        try:
            with watched.scope:
                while True:
                    exit_code, done, last_liveness_check = await self._poll_once(job, last_liveness_check)
                    if done:
                        if exit_code is None:
                            return
                        break
                    await self.sleep(delay)
                    delay = min(delay * 2, self.poll_max)
                if self._is_settled(watched.conversation_id, job.job_id):
                    return
                completion = _CompletedJob(
                    job_id=job.job_id,
                    pid=job.pid,
                    tool_name=job.tool_name,
                    tool_call_id=job.tool_call_id,
                    output_path=job.output_path,
                    exit_code=exit_code,
                )
                self._record_completion(watched.conversation_id, completion)
        finally:
            self._watched.pop(job.job_id, None)

    async def _poll_once(self, job: BackgroundShellJob, last_liveness_check: float) -> tuple[int | None, bool, float]:
        """Poll `job.status()` once, checking `is_alive()` when `liveness_check_interval` has elapsed."""
        try:
            running, exit_code = await job.status()
        except (WorkspaceError, OSError):
            _LOGGER.debug('Stopping watch for shell job %s after workspace error', job.job_id, exc_info=True)
            return None, True, last_liveness_check
        if not running:
            if exit_code is None:
                _LOGGER.debug('Stopping watch for shell job %s after process exited without status', job.job_id)
            return exit_code, True, last_liveness_check
        now = self.clock()
        if now - last_liveness_check < self.liveness_check_interval:
            return None, False, last_liveness_check
        last_liveness_check = now
        try:
            if await job.is_alive():
                return None, False, last_liveness_check
            # Re-read once in case the supervisor published `status.json` and exited before `is_alive()` ran.
            _, exit_code = await job.status()
        except (WorkspaceError, OSError):
            _LOGGER.debug('Stopping watch for shell job %s after liveness error', job.job_id, exc_info=True)
            return None, True, last_liveness_check
        if exit_code is None:
            _LOGGER.debug('Stopping watch for shell job %s after process exited without status', job.job_id)
        return exit_code, True, last_liveness_check

    def _record_completion(self, conversation_id: str, completion: _CompletedJob) -> None:
        self._pending.setdefault(conversation_id, []).append(completion)
        if not self._delivery.has_receivers(conversation_id):
            self._wake_if_active(conversation_id)

    def _deliver_to_receiver(
        self,
        conversation_id: str,
        completion: _CompletedJob,
        receiver: _RunReceiver,
        *,
        priority: EnqueuePriority,
    ) -> bool:
        enqueue_id = receiver.deliver(completion, priority)
        if enqueue_id is not None:
            self._delivery.record(enqueue_id, key=conversation_id, item=completion, receiver=receiver)
            return True
        return False

    def _mark_settled(self, conversation_id: str, job_id: str) -> None:
        self._settled_jobs.setdefault(conversation_id, set()).add(job_id)

    def _is_settled(self, conversation_id: str, job_id: str) -> bool:
        return job_id in self._settled_jobs.get(conversation_id, ())

    def _wake_if_active(self, conversation_id: str) -> None:
        if conversation_id == self._conversation_id() and self._can_wake():
            self._wake()

    def _drop_pending(self, *, job_id: str, conversation_id: str | None) -> None:
        keys = list(self._pending) if conversation_id is None else [conversation_id]
        for cid in keys:
            pending = self._pending.get(cid)
            if not pending:
                continue
            kept = [item for item in pending if item.job_id != job_id]
            if len(kept) != len(pending):
                self._mark_settled(cid, job_id)
            if kept:
                self._pending[cid] = kept
            else:
                del self._pending[cid]

    def _drop_in_flight(
        self,
        *,
        job_id: str | None,
        conversation_id: str | None,
        mark_settled: bool = False,
    ) -> None:
        matching = self._delivery.drop(
            lambda cid, item: (
                (job_id is None or item.job_id == job_id) and (conversation_id is None or cid == conversation_id)
            )
        )
        for enqueue_id, cid, completion, receiver in matching:
            if mark_settled:
                self._mark_settled(cid, completion.job_id)
            receiver.dequeue(enqueue_id)


@dataclass(kw_only=True)
class ShellJobReports(AbstractCapability[object]):
    """Deliver finished background shell job notices into a run via core's queued-message seam."""

    watcher: ShellJobWatcher
    conversation_id: str
    id: str | None = 'shell_job_reports'

    def get_instructions(self) -> Callable[[RunContext[object]], InstructionPart]:
        """Tell the model about automatic background-job notifications when active, cache-safely."""

        def _instructions(ctx: RunContext[object]) -> InstructionPart:
            text = _AUTOMATIC_NOTIFICATION_HINT if (self.watcher.active and _has_background_shell(ctx)) else ''
            return InstructionPart(text, dynamic=True, name='notifications', on_change='append')

        return _instructions

    async def wrap_run(self, ctx: RunContext[object], *, handler: WrapRunHandler) -> AgentRunResult[object]:
        def deliver(completion: _CompletedJob, priority: EnqueuePriority) -> str | None:
            return enqueue_while_open(ctx, _completion_part(completion), priority=priority)

        with self.watcher.receiving(
            conversation_id=self.conversation_id,
            deliver=deliver,
            dequeue=ctx.dequeue,
        ):
            return await handler()

    async def after_tool_execute(
        self,
        ctx: RunContext[object],
        *,
        call: ToolCallPart,
        tool_def: ToolDefinition,
        args: ValidatedToolArgs,
        result: object,
    ) -> object:
        """Settle a job this call referenced once its `status()` already reports finished."""
        text = _call_text(args, result)
        await self.watcher.settle_finished_shell_jobs(
            conversation_id=self.conversation_id,
            exclude_call_id=call.tool_call_id,
            referenced=lambda job: _references_job(job, text),
        )
        return result

    async def after_node_run(
        self,
        ctx: RunContext[object],
        *,
        node: AgentNode[object],
        result: NodeResult[object],
    ) -> NodeResult[object]:
        """Enqueue uncollected mid-turn completion notices as `'when_idle'` right before the run ends."""
        if isinstance(result, End) and not isinstance(result.data.output, (DeferredToolRequests, PendingModelResponse)):
            self.watcher.drain_when_idle(self.conversation_id)
        return result

    @on_event(CommandBackgroundedEvent)
    async def job_backgrounded(self, ctx: RunContext[object], event: CommandBackgroundedEvent) -> None:
        if event.job is not None:
            self.watcher.on_job_started(event.job)

    @on_event(CommandCollectedEvent)
    async def job_collected(self, ctx: RunContext[object], event: CommandCollectedEvent) -> None:
        self.watcher.on_job_collected(event.job_id, conversation_id=ctx.conversation_id)

    @on_event(EnqueuedMessagesEvent)
    async def delivered(self, ctx: RunContext[object], event: EnqueuedMessagesEvent) -> None:
        self.watcher.acknowledge(event.enqueue_id)
