"""Host-owned watcher and run-delivery capability for background shell jobs."""

from __future__ import annotations

import logging
from collections.abc import AsyncGenerator, Callable, Generator, Sequence
from contextlib import AbstractContextManager, asynccontextmanager, contextmanager
from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING, ClassVar

import anyio
from anyio import CancelScope, create_task_group
from anyio.abc import TaskGroup

from pydantic_ai._enqueue import PendingMessagePriority
from pydantic_ai.capabilities import (
    AbstractCapability,
    AgentNode,
    CapabilityState,
    NodeResult,
    WrapRunHandler,
    on_event,
)
from pydantic_ai.messages import (
    EnqueuedMessagesEvent,
    InstructionCapabilityPart,
    InstructionPart,
    OperatorSource,
    OperatorText,
)
from pydantic_ai.output import PendingModelResponse
from pydantic_ai.run import AgentRunResult
from pydantic_ai.tools import DeferredToolRequests, RunContext, ToolDefinition
from pydantic_ai.workspaces import WorkspaceError
from pydantic_ai_harness._combine import one_per_id
from pydantic_ai_harness._report_delivery import answers_request, enqueue_while_open, unregister_from_stack
from pydantic_ai_harness.shell._capability import Shell
from pydantic_ai_harness.shell._events import (
    BackgroundShellJob,
    CommandBackgroundedEvent,
    CommandCollectedEvent,
    ShellLaunchTool,
    StoppableShellJob,
)
from pydantic_ai_harness.shell._jobs import POLL_MIN
from pydantic_ai_harness.shell._toolset import NO_JOB_NOTIFICATION_HINT
from pydantic_graph import End

if TYPE_CHECKING:
    from pydantic_ai.durable_exec import DurabilityEngineSpec

_LOGGER = logging.getLogger(__name__)


_JOB_NOTIFICATION_POINTER = 'Background jobs started this session notify automatically; see instructions.'

_JOB_NOTIFICATION_HINT = (
    'Background shell jobs you start in this session notify you automatically when they finish; do not poll '
    'in a loop waiting for one. Jobs started before a restart, or whose supervisor was killed, give no notice. '
    'Check those yourself.'
)

_DeliverCompletion = Callable[['_CompletedJob', PendingMessagePriority], str | None]


@dataclass(kw_only=True)
class ShellJobFinishedPart(InstructionCapabilityPart, namespace='shell', name='job_finished'):
    """Application-voice notice telling the model a background shell job finished and how to read it."""

    job_id: str
    """The finished background job's ID."""

    launch_tool: ShellLaunchTool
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
    launch_tool: ShellLaunchTool
    tool_call_id: str | None
    output_path: str
    exit_code: int


@dataclass(frozen=True, kw_only=True)
class _RunReceiver:
    deliver: _DeliverCompletion
    dequeue: Callable[[str], bool]


def _completion_part(completion: _CompletedJob) -> ShellJobFinishedPart:
    if completion.launch_tool == 'start_command':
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
        launch_tool=completion.launch_tool,
        tool_call_id=completion.tool_call_id,
        output_path=completion.output_path,
        exit_code=completion.exit_code,
    )


def _launch_tool_kinds(ctx: RunContext[object]) -> tuple[bool, bool]:
    """Which background launch tools an active `Shell` capability on `ctx` offers: (`shell`, `start_command`)."""
    active = ctx.active_capability_ids
    has_shell = has_start = False
    for cap_id, cap in ctx.capabilities.items():
        if isinstance(cap, Shell) and cap_id in active:
            has_shell = has_shell or 'shell' in cap.tools
            has_start = has_start or 'start_command' in cap.tools
    return has_shell, has_start


@dataclass(frozen=True, kw_only=True)
class _WatcherLink:
    """The private seam a `ShellJobWatcher` hands its `ShellJobReports`; links compare by `watcher`."""

    watcher: ShellJobWatcher
    matches_run: Callable[[RunContext[object]], bool] = field(compare=False)
    conversation_id: Callable[[], str] = field(compare=False)
    receiving: Callable[..., AbstractContextManager[None]] = field(compare=False)
    drain_when_idle: Callable[[str | None], None] = field(compare=False)
    acknowledge: Callable[[str], None] = field(compare=False)

    def notifies(self, ctx: RunContext[object]) -> bool:
        """Whether the watcher is active and run `ctx` is for its conversation."""
        return self.watcher.active and self.matches_run(ctx)


class ShellJobWatcher:
    """Host-owned watcher over background shell jobs launched by a session's conversations.

    Watches each job via `BackgroundShellJob.status()` (and throttled `is_alive()` checks) inside `opened()`
    without reading or injecting command output out-of-band. Jobs collected by `check_command` or stopped by
    `stop_command` are settled via `on_job_collected()`. A job whose supervisor exits without publishing a status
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
        wake: Callable[[], None],
        poll_min: float = POLL_MIN,
        poll_max: float = 60.0,
        liveness_check_interval: float = 10.0,
    ) -> None:
        self._conversation_id = conversation_id
        self._can_wake = can_wake
        self._wake = wake
        self._poll_min = poll_min
        self._poll_max = poll_max
        self._liveness_check_interval = liveness_check_interval
        self._group: TaskGroup | None = None
        self._watched: dict[str, _WatchedJob] = {}
        self._settled_jobs: dict[str, set[str]] = {}
        self._pending: dict[str, list[_CompletedJob]] = {}
        self._receivers: dict[str, list[_RunReceiver]] = {}
        self._in_flight: dict[str, tuple[str, _CompletedJob, _RunReceiver]] = {}
        self._link = _WatcherLink(
            watcher=self,
            matches_run=self._matches_run,
            conversation_id=conversation_id,
            receiving=self._receiving,
            drain_when_idle=self._drain_when_idle,
            acknowledge=self._acknowledge,
        )

    @property
    def active(self) -> bool:
        """Whether this watcher is open and able to wake the session."""
        return self._group is not None and self._can_wake()

    def _matches_run(self, ctx: RunContext[object]) -> bool:
        """Whether run `ctx` is for this watcher's bound conversation, so its jobs get watched."""
        return ctx.conversation_id is None or ctx.conversation_id == self._conversation_id()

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
        if job.job_id in self._watched or job.job_id in self._settled_jobs.get(conversation_id, set()):
            return
        watched = _WatchedJob(job=job, conversation_id=conversation_id, scope=CancelScope())
        self._watched[job.job_id] = watched
        self._group.start_soon(self._watch, watched, name=f'shell-job-{job.job_id[:8]}')

    def on_job_collected(self, job_id: str, *, conversation_id: str | None) -> None:
        """Stop watching `job_id`, mark it collected by a tool call, and drop any undelivered notice."""
        self._settled_jobs.setdefault(conversation_id or self._conversation_id(), set()).add(job_id)
        watched = self._watched.get(job_id)
        if watched is not None and (conversation_id is None or watched.conversation_id == conversation_id):
            watched.scope.cancel()
        self._drop_pending(job_id=job_id, conversation_id=conversation_id)
        self._drop_in_flight(job_id=job_id, conversation_id=conversation_id)

    def running(self, conversation_id: str) -> list[BackgroundShellJob]:
        """The jobs of `conversation_id` still watched, oldest first."""
        return [watched.job for watched in self._watched.values() if watched.conversation_id == conversation_id]

    async def stop(self, job_id: str) -> None:
        """Kill a watched job and queue its finish notice, for a host whose user stops it.

        A job no longer watched is left alone. One killed before it published an exit code gives no notice.
        Raises `TypeError` for a job that isn't a `StoppableShellJob`.
        """
        watched = self._watched.get(job_id)
        if watched is None:
            return
        if not isinstance(watched.job, StoppableShellJob):
            raise TypeError(f'Shell job {job_id} has no `kill()`, so it cannot be stopped.')
        await watched.job.kill()
        _, exit_code = await watched.job.status()
        watched.scope.cancel()
        self._finish(watched, exit_code)

    def reports(self) -> ShellJobReports:
        """The run capability that delivers this watcher's completion notices into a run."""
        return ShellJobReports(link=self._link)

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

    def busy(self, conversation_id: str) -> bool:
        """Whether a job of `conversation_id` is still watched, or its finish notice still awaits delivery."""
        return self.waiting(conversation_id) or any(
            watched.conversation_id == conversation_id for watched in self._watched.values()
        )

    @contextmanager
    def _receiving(
        self,
        *,
        conversation_id: str,
        deliver: _DeliverCompletion,
        dequeue: Callable[[str], bool],
    ) -> Generator[None]:
        """Attach an active run to drain pending job notices as `'asap'` at start and `'when_idle'` at run end."""
        receiver = _RunReceiver(deliver=deliver, dequeue=dequeue)
        self._receivers.setdefault(conversation_id, []).append(receiver)
        failed = False
        queue_closed_at_start = False
        try:
            queue_closed_at_start = not self._drain_pending(conversation_id, receiver, priority='asap')
            yield
        except BaseException:
            failed = True
            raise
        finally:
            unregister_from_stack(self._receivers, conversation_id, receiver)
            for cid, completion in [
                (entry[0], entry[1])
                for enqueue_id, entry in list(self._in_flight.items())
                if entry[2] is receiver and self._in_flight.pop(enqueue_id, None) is not None
            ]:
                self._pending.setdefault(cid, []).append(completion)
            if (
                not failed
                and not queue_closed_at_start
                and not self._receivers.get(conversation_id)
                and self._pending.get(conversation_id)
            ):
                self._wake_if_active(conversation_id)

    def _drain_when_idle(self, conversation_id: str | None) -> None:
        """Enqueue uncollected completion notices as `'when_idle'` before a run ends.

        A model that already saw the finished line in its own result during this run still gets the notice,
        which it can acknowledge in one sentence; only `CommandCollectedEvent` settles a job undelivered.
        """
        cid = conversation_id or self._conversation_id()
        receiver = (self._receivers.get(cid) or [None])[-1]
        if receiver is None or not self._pending.get(cid):
            return
        self._drain_pending(cid, receiver, priority='when_idle')

    def _drain_pending(
        self,
        conversation_id: str,
        receiver: _RunReceiver,
        *,
        priority: PendingMessagePriority,
    ) -> bool:
        queued = self._pending.pop(conversation_id, [])
        for index, completion in enumerate(queued):
            delivered = self._deliver_to_receiver(conversation_id, completion, receiver, priority=priority)
            if not delivered:
                self._pending[conversation_id] = [*queued[index:], *self._pending.get(conversation_id, [])]
                return False
        return True

    def _acknowledge(self, enqueue_id: str) -> None:
        """Mark an enqueued `ShellJobFinishedPart` as delivered into message history."""
        acked_entry = self._in_flight.pop(enqueue_id, None)
        acked = acked_entry[:2] if acked_entry else None
        if acked is not None:
            conversation_id, completion = acked
            self._settled_jobs.setdefault(conversation_id, set()).add(completion.job_id)

    async def _watch(self, watched: _WatchedJob) -> None:
        job = watched.job
        delay = self._poll_min
        last_liveness_check = anyio.current_time()
        try:
            with watched.scope:
                while True:
                    exit_code, done, last_liveness_check = await self._poll_once(job, last_liveness_check)
                    if done:
                        break
                    await anyio.sleep(delay)
                    delay = min(delay * 2, self._poll_max)
                self._finish(watched, exit_code)
        finally:
            self._watched.pop(job.job_id, None)

    def _finish(self, watched: _WatchedJob, exit_code: int | None) -> None:
        """End the watch, which `_watch` and `stop` can both reach, and queue one notice if the job has an exit code."""
        job = watched.job
        if self._watched.pop(job.job_id, None) is None or exit_code is None:
            return
        completion = _CompletedJob(
            job_id=job.job_id,
            pid=job.pid,
            launch_tool=job.launch_tool,
            tool_call_id=job.tool_call_id,
            output_path=job.output_path,
            exit_code=exit_code,
        )
        self._record_completion(watched.conversation_id, completion)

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
        now = anyio.current_time()
        if now - last_liveness_check < self._liveness_check_interval:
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
        if completion.job_id in self._settled_jobs.get(conversation_id, set()):
            return
        self._pending.setdefault(conversation_id, []).append(completion)
        if not self._receivers.get(conversation_id):
            self._wake_if_active(conversation_id)

    def _deliver_to_receiver(
        self,
        conversation_id: str,
        completion: _CompletedJob,
        receiver: _RunReceiver,
        *,
        priority: PendingMessagePriority,
    ) -> bool:
        enqueue_id = receiver.deliver(completion, priority)
        if enqueue_id is not None:
            self._in_flight[enqueue_id] = (conversation_id, completion, receiver)
            return True
        return False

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
            if kept:
                self._pending[cid] = kept
            else:
                del self._pending[cid]

    def _drop_in_flight(
        self,
        *,
        job_id: str | None,
        conversation_id: str | None,
    ) -> None:
        for enqueue_id, (cid, item, receiver) in list(self._in_flight.items()):
            if (job_id is None or item.job_id == job_id) and (conversation_id is None or cid == conversation_id):
                del self._in_flight[enqueue_id]
                receiver.dequeue(enqueue_id)


@dataclass(kw_only=True)
class ShellJobReports(AbstractCapability[object]):
    """Deliver finished background shell job notices into a run via core's queued-message seam."""

    link: _WatcherLink
    """The watcher's private seam; built only by `ShellJobWatcher.reports()`."""

    id: str | None = 'shell_job_reports'
    """Stable capability id: two reports for one conversation are one delivery surface stated twice."""

    _unconfirmed: ClassVar[CapabilityState[list[str]]] = CapabilityState(list[str])
    """Notices delivered into a request the model hasn't answered yet, by enqueue ID (see `answers_request`)."""

    @classmethod
    def combine(cls, capabilities: Sequence[AbstractCapability[object]]) -> AbstractCapability[object]:
        """Two reports under one `id` are one delivery surface stated twice; two watchers disagree."""
        return one_per_id(capabilities, remedy='Give each its own `id`; a conversation has one watcher')

    @classmethod
    def get_serialization_name(cls) -> str | None:
        """Not spec-serializable: it delivers for a live in-process watcher."""
        return None

    def durable_unsupported_reason(self, spec: DurabilityEngineSpec) -> str | None:
        """Refuse every durable engine: launches run in a unit whose events never reach the watcher."""
        return f'shell job notices cannot reach an in-process watcher from a {spec.durable_unit_noun}'

    async def after_node_run(
        self,
        ctx: RunContext[object],
        *,
        node: AgentNode[object],
        result: NodeResult[object],
    ) -> NodeResult[object]:
        """Acknowledge notices once the model answers their request, and queue uncollected ones as the run ends.

        Uncollected mid-turn completion notices are enqueued as `'when_idle'` right before the run ends.
        """
        if answers_request(node):
            self._acknowledge(ctx)
        if isinstance(result, End) and not isinstance(result.data.output, (DeferredToolRequests, PendingModelResponse)):
            self.link.drain_when_idle(ctx.conversation_id)
        return result

    @on_event(EnqueuedMessagesEvent)
    async def delivered(self, ctx: RunContext[object], event: EnqueuedMessagesEvent) -> None:
        if event.already_in_history:
            self.link.acknowledge(event.enqueue_id)
        else:
            self._unconfirmed(ctx).append(event.enqueue_id)

    def _acknowledge(self, ctx: RunContext[object]) -> None:
        """Acknowledge the notices delivered into a request the model hasn't answered yet."""
        unconfirmed = self._unconfirmed(ctx)
        for enqueue_id in unconfirmed:
            self.link.acknowledge(enqueue_id)
        unconfirmed.clear()

    @on_event(CommandCollectedEvent)
    async def job_collected(self, ctx: RunContext[object], event: CommandCollectedEvent) -> None:
        self.link.watcher.on_job_collected(event.job_id, conversation_id=ctx.conversation_id)

    @on_event(CommandBackgroundedEvent)
    async def job_backgrounded(self, ctx: RunContext[object], event: CommandBackgroundedEvent) -> None:
        """Watch a job once its launch emitted `CommandBackgroundedEvent`."""
        job = event.job
        if job is not None:
            self.link.watcher.on_job_started(job)

    def get_instructions(self) -> Callable[[RunContext[object]], InstructionPart]:
        """Tell the model about automatic background-job notifications when active, cache-safely."""

        def _instructions(ctx: RunContext[object]) -> InstructionPart:
            has_shell, has_start = _launch_tool_kinds(ctx) if self.link.notifies(ctx) else (False, False)
            text = _JOB_NOTIFICATION_HINT if (has_shell or has_start) else ''
            return InstructionPart(text, dynamic=True, name='notifications', on_change='append')

        return _instructions

    async def prepare_tools(self, ctx: RunContext[object], tool_defs: list[ToolDefinition]) -> list[ToolDefinition]:
        """Replace the `shell` description's no-notification sentence while this watcher notifies."""
        if not self.link.notifies(ctx):
            return tool_defs
        has_shell, _has_start = _launch_tool_kinds(ctx)
        if not has_shell:
            return tool_defs
        prepared: list[ToolDefinition] = []
        for tool_def in tool_defs:
            if tool_def.name == 'shell' and tool_def.description is not None:
                description = tool_def.description.replace(NO_JOB_NOTIFICATION_HINT, _JOB_NOTIFICATION_POINTER)
                tool_def = replace(tool_def, description=description)
            prepared.append(tool_def)
        return prepared

    async def wrap_run(self, ctx: RunContext[object], *, handler: WrapRunHandler) -> AgentRunResult[object]:
        def deliver(completion: _CompletedJob, priority: PendingMessagePriority) -> str | None:
            return enqueue_while_open(ctx, _completion_part(completion), priority=priority)

        with self.link.receiving(
            conversation_id=ctx.conversation_id or self.link.conversation_id(),
            deliver=deliver,
            dequeue=ctx.dequeue,
        ):
            result = await handler()
            # A run that didn't fail returns the history holding what it delivered, also into a request no model
            # answered, such as one recorded at a pause.
            self._acknowledge(ctx)
            return result
