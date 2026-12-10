"""Per-session watcher and run-delivery capability for background shell jobs."""

from __future__ import annotations

import logging
import re
import shlex
from collections.abc import AsyncGenerator, Awaitable, Callable, Generator, Mapping
from contextlib import asynccontextmanager, contextmanager
from dataclasses import dataclass
from typing import Literal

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
from pydantic_ai.exceptions import UserError
from pydantic_ai.messages import (
    EnqueuedMessagesEvent,
    InstructionCapabilityPart,
    OperatorSource,
    OperatorText,
    ToolCallPart,
)
from pydantic_ai.output import PendingModelResponse
from pydantic_ai.run import AgentRunResult
from pydantic_ai.tools import DeferredToolRequests, RunContext, ToolDefinition
from pydantic_ai.workspaces import WorkspaceError
from pydantic_ai_harness._typeguards import is_tool_return
from pydantic_ai_harness.shell import BackgroundShellJob, ShellLaunchTool
from pydantic_graph import End

_LOGGER = logging.getLogger(__name__)
_SHELL_CMD_SEP = re.compile(
    r"""'[^']*(?:'|$)|"(?:\\.|[^"\\])*(?:"|$)|\\.|(?<![^\s;&|\n])#[^\n]*|([;&|\n]+)""",
    re.DOTALL,
)

POLL_MIN = 0.05
POLL_MAX = 1.0
"""Bounds of the backoff between `Job.status()` polls for a watched background shell job."""

_KILL_SETTLE_RETRIES = 4
"""Brief `poll_min` re-checks after a `kill`/`stop.ps1` shell call so an async signal can publish `status.json`."""

_Priority = Literal['asap', 'when_idle']
_DeliverCompletion = Callable[['_CompletedJob', _Priority], str | None]


@dataclass(kw_only=True)
class ShellJobFinishedPart(InstructionCapabilityPart, namespace='pax', name='shell_job_finished'):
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


@dataclass(frozen=True, kw_only=True)
class _InFlightNotice:
    conversation_id: str
    completion: _CompletedJob
    receiver: _RunReceiver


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


def _split_shell_commands(command: str) -> list[str]:
    """Split `command` on unquoted, uncommented shell separators (`;`, `&`, `|`, newlines)."""
    segments: list[str] = []
    start = 0
    for match in _SHELL_CMD_SEP.finditer(command):
        if match.group(1) is not None:
            segments.append(command[start : match.start()])
            start = match.end()
    segments.append(command[start:])
    return segments


def _killed_pids(command: str) -> set[int]:
    """PIDs or PGIDs targeted by a non-probe `kill` invocation in `command`."""
    pids: set[int] = set()
    for segment in _split_shell_commands(command):
        try:
            tokens = shlex.split(segment, comments=True)
        except ValueError:
            continue
        if tokens and tokens[0].rsplit('/', 1)[-1] == 'kill':
            pids.update(_kill_targets(tokens[1:]))
    return pids


def _kill_targets(args: list[str]) -> set[int]:
    """Extract positive integer PID/PGID targets from `kill` arguments, ignoring signal-0 probes."""
    cut = args.index('--') if '--' in args else len(args)
    head, tail = args[:cut], args[cut + 1 :]
    if any(tok in ('-0', '-s0', '-n0') for tok in head):
        return set()
    if any(flag in ('-s', '-n') and val == '0' for flag, val in zip(head, head[1:])):
        return set()
    it = iter(head)
    raw_targets = list(tail)
    seen_signal = False
    for token in it:
        if token in ('-s', '-n'):
            next(it, None)
            seen_signal = True
        elif not seen_signal and token.startswith('-'):
            seen_signal = True
        else:
            raw_targets.append(token)
    return {int(raw) for token in raw_targets if (raw := token.removeprefix('-')).isdigit()}


def _observed_shell_exit(pid: int, result_text: str) -> bool:
    """Whether `result_text` contains a finished `status.json` snapshot for `pid`."""
    return f'"pid": {pid}, "exit_code": null' not in result_text and f'"pid": {pid}, "exit_code": ' in result_text


def _enqueue_while_open(
    ctx: RunContext[object],
    part: ShellJobFinishedPart,
    *,
    priority: _Priority,
) -> str | None:
    """Enqueue `part` on `ctx`, or return `None` once the run takes no more queued messages."""
    try:
        return ctx.enqueue(part, priority=priority)
    except UserError:
        return None


class ShellJobWatcher:
    """Per-session watcher over background shell jobs launched by this session's conversations.

    Watches each job via `BackgroundShellJob.status()` inside `opened()` without reading or injecting
    command output out-of-band. Jobs collected by `check_command`, stopped by `stop_command`, or stopped
    or observed finished via `shell` / file tools are marked settled via `on_job_collected()`. A job whose
    supervisor exits without publishing a status drops its watch. Uncollected completions finishing during
    a run are enqueued as `'when_idle'` `ShellJobFinishedPart` notices right before the run ends; jobs
    finishing while idle trigger `wake()` for one automated turn that delivers the notices as `'asap'` so
    the model collects output through normal tools and hooks. Watches and pending notices stay keyed by
    conversation across `/new` and `/resume` in the same process.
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
        self._in_flight: dict[str, _InFlightNotice] = {}
        self._receivers: dict[str, list[_RunReceiver]] = {}
        self._settled_jobs: dict[str, set[str]] = {}

    @property
    def is_open(self) -> bool:
        """Whether the watcher task group is currently open."""
        return self._group is not None

    @property
    def active(self) -> bool:
        """Whether this watcher is open and able to wake the session."""
        return self._group is not None and self._can_wake()

    @property
    def observer(self) -> ShellJobWatcher | None:
        """`self` while active, or `None` when closed or unable to wake."""
        return self if self.active else None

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
        conversation_id = job.conversation_id
        if conversation_id is None or conversation_id != self._conversation_id():
            return
        if job.job_id in self._watched or self._is_settled(conversation_id, job.job_id):
            return
        watched = _WatchedJob(job=job, conversation_id=conversation_id, scope=CancelScope())
        self._watched[job.job_id] = watched
        self._group.start_soon(self._watch, watched, name=f'pax-shell-job-{job.job_id[:8]}')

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

    async def settle_from_tool_call(
        self,
        *,
        conversation_id: str,
        tool_name: str,
        tool_call_id: str,
        args: Mapping[str, object],
        result: object,
    ) -> None:
        """Settle any `shell`-launched job in `conversation_id` stopped or observed finished by this tool call."""
        candidates = self._shell_jobs_for(conversation_id, exclude_call_id=tool_call_id)
        if not candidates:
            return
        command = args.get('command') if tool_name == 'shell' else None
        killed = _killed_pids(command) if isinstance(command, str) else set[int]()
        raw_result = result.return_value if is_tool_return(result) else result
        result_text = raw_result if isinstance(raw_result, str) else ''
        for job_id, pid, watched_job in candidates:
            if isinstance(command, str) and (pid in killed or (job_id in command and 'stop.ps1' in command)):
                retries = _KILL_SETTLE_RETRIES
            elif _observed_shell_exit(pid, result_text):
                retries = 0
            else:
                continue
            if await self._confirm_stopped(watched_job, retries=retries):
                self.on_job_collected(job_id, conversation_id=conversation_id)

    async def _confirm_stopped(self, watched_job: BackgroundShellJob | None, *, retries: int = 0) -> bool:
        """Confirm `watched_job` has stopped via `status()` (already finished when `None`)."""
        if watched_job is None:
            return True
        for attempt in range(retries + 1):
            if attempt:
                await self.sleep(self.poll_min)
            try:
                running, _ = await watched_job.status()
            except (WorkspaceError, OSError):
                return False
            if not running:
                return True
        return False

    def _shell_jobs_for(
        self,
        conversation_id: str,
        *,
        exclude_call_id: str,
    ) -> list[tuple[str, int, BackgroundShellJob | None]]:
        jobs: dict[str, tuple[int, BackgroundShellJob | None]] = {}
        for watched in self._watched.values():
            job = watched.job
            if (
                watched.conversation_id == conversation_id
                and job.tool_name == 'shell'
                and job.tool_call_id != exclude_call_id
            ):
                jobs[job.job_id] = (job.pid, job)
        completed = [
            *self._pending.get(conversation_id, ()),
            *(entry.completion for entry in self._in_flight.values() if entry.conversation_id == conversation_id),
        ]
        for completion in completed:
            if completion.tool_name == 'shell' and completion.tool_call_id != exclude_call_id:
                jobs.setdefault(completion.job_id, (completion.pid, None))
        return [(job_id, pid, watched_job) for job_id, (pid, watched_job) in jobs.items()]

    def wake_if_waiting(self) -> None:
        """Wake the active conversation when it already has pending completion notices (e.g. after `/resume`)."""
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
            self._unregister_receiver(conversation_id, receiver)
            self._repend_in_flight(receiver)
            if (
                not failed
                and not queue_closed_at_start
                and not self._receivers.get(conversation_id)
                and self._pending.get(conversation_id)
            ):
                self._wake_if_active(conversation_id)

    def drain_when_idle(self, conversation_id: str) -> None:
        """Enqueue uncollected completion notices for `conversation_id` as `'when_idle'` before a run ends."""
        receivers = self._receivers.get(conversation_id)
        if not receivers or not self._pending.get(conversation_id):
            return
        self._drain_pending(conversation_id, receivers[-1], priority='when_idle')

    def _drain_pending(
        self,
        conversation_id: str,
        receiver: _RunReceiver,
        *,
        priority: _Priority,
    ) -> bool:
        queued = self._pending.pop(conversation_id, [])
        for index, completion in enumerate(queued):
            if not self._deliver_to_receiver(conversation_id, completion, receiver, priority=priority):
                self._pending[conversation_id] = [*queued[index:], *self._pending.get(conversation_id, [])]
                return False
        return True

    def acknowledge(self, enqueue_id: str) -> None:
        """Mark an enqueued `ShellJobFinishedPart` as delivered into message history."""
        entry = self._in_flight.pop(enqueue_id, None)
        if entry is not None:
            self._mark_settled(entry.conversation_id, entry.completion.job_id)

    async def _watch(self, watched: _WatchedJob) -> None:
        job = watched.job
        delay = self.poll_min
        try:
            with watched.scope:
                while True:
                    try:
                        running, exit_code = await job.status()
                    except (WorkspaceError, OSError):
                        _LOGGER.debug(
                            'Stopping watch for shell job %s after workspace error', job.job_id, exc_info=True
                        )
                        return
                    if not running:
                        if exit_code is None:
                            _LOGGER.debug(
                                'Stopping watch for shell job %s after process exited without status', job.job_id
                            )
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

    def _record_completion(self, conversation_id: str, completion: _CompletedJob) -> None:
        self._pending.setdefault(conversation_id, []).append(completion)
        if not self._receivers.get(conversation_id):
            self._wake_if_active(conversation_id)

    def _deliver_to_receiver(
        self,
        conversation_id: str,
        completion: _CompletedJob,
        receiver: _RunReceiver,
        *,
        priority: _Priority,
    ) -> bool:
        enqueue_id = receiver.deliver(completion, priority)
        if enqueue_id is not None:
            self._in_flight[enqueue_id] = _InFlightNotice(
                conversation_id=conversation_id,
                completion=completion,
                receiver=receiver,
            )
            return True
        return False

    def _repend_in_flight(self, receiver: _RunReceiver) -> None:
        remaining = [(enqueue_id, entry) for enqueue_id, entry in self._in_flight.items() if entry.receiver is receiver]
        for enqueue_id, entry in remaining:
            self._in_flight.pop(enqueue_id, None)
            self._pending.setdefault(entry.conversation_id, []).append(entry.completion)

    def _mark_settled(self, conversation_id: str, job_id: str) -> None:
        self._settled_jobs.setdefault(conversation_id, set()).add(job_id)

    def _is_settled(self, conversation_id: str, job_id: str) -> bool:
        return job_id in self._settled_jobs.get(conversation_id, ())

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
        matching = [
            (enqueue_id, entry)
            for enqueue_id, entry in self._in_flight.items()
            if (job_id is None or entry.completion.job_id == job_id)
            and (conversation_id is None or entry.conversation_id == conversation_id)
        ]
        for enqueue_id, entry in matching:
            self._in_flight.pop(enqueue_id, None)
            if mark_settled:
                self._mark_settled(entry.conversation_id, entry.completion.job_id)
            entry.receiver.dequeue(enqueue_id)


class ShellJobReports(AbstractCapability[object]):
    """Deliver finished background shell job notices into a run via core's queued-message seam."""

    def __init__(self, watcher: ShellJobWatcher, *, conversation_id: str) -> None:
        self.watcher = watcher
        self.conversation_id = conversation_id
        self.id = 'shell_job_reports'

    async def wrap_run(self, ctx: RunContext[object], *, handler: WrapRunHandler) -> AgentRunResult[object]:
        def deliver(completion: _CompletedJob, priority: _Priority) -> str | None:
            return _enqueue_while_open(ctx, _completion_part(completion), priority=priority)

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
        """Settle `shell`-launched jobs that this tool call stopped or observed finished."""
        await self.watcher.settle_from_tool_call(
            conversation_id=self.conversation_id,
            tool_name=call.tool_name,
            tool_call_id=call.tool_call_id,
            args=args,
            result=result,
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

    @on_event(EnqueuedMessagesEvent)
    async def delivered(self, ctx: RunContext[object], event: EnqueuedMessagesEvent) -> None:
        self.watcher.acknowledge(event.enqueue_id)
