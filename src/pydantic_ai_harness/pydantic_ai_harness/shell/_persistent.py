"""Commands that outlive the agent run, with a bounded foreground wait.

A command runs as a detached job inside the run's workspace (see `_jobs.py`): a wrapper shell in
its own session appends the command's combined stdout and stderr to an output log and publishes
the exit status as JSON. The tool call returns the PID and the log and status paths, which name
files inside the same workspace the model's other tools act on; the process is not tied to the
the run or the event loop. `Shell` does not push completion notifications to the model on its own;
a host can watch `CommandBackgroundedEvent` (or use `ShellJobWatcher.reports()`) to wake
a session when a command exits, while the agent inspects the status and output files itself.
"""

from __future__ import annotations

import codecs
import math
import uuid
from collections.abc import Awaitable, Callable, Mapping, Sequence
from functools import partial
from typing import Generic, Literal, NoReturn

import anyio

from pydantic_ai import ModelRetry, RunContext
from pydantic_ai.messages import ToolReturn
from pydantic_ai.tools import AgentDepsT
from pydantic_ai.workspaces import WorkspaceError
from pydantic_ai_harness._events import event_ctx
from pydantic_ai_harness.shell._events import (
    CommandBackgroundedEvent,
    CommandFinishedEvent,
    CommandOutputEvent,
    CommandProgressEvent,
    CommandStartedEvent,
    ShellJobHandle,
    ShellLaunchTool,
)
from pydantic_ai_harness.shell._jobs import (
    CONTROL_TIMEOUT,
    EXIT_CODE_METADATA_KEY,
    POLL_MAX,
    POLL_MIN,
    Job,
    past_secrets,
    secret_spans,
    settle_job,
    track_job,
)
from pydantic_ai_harness.shell._temporal import unit_abandoned, unit_time_left

MAX_FOREGROUND_WAIT: float = 270.0
"""Longest a foreground `shell` call waits before returning handles to the still-running command.

Bounded so a tool call returns before typical provider request timeouts, and so
the conversation keeps its request/response cadence instead of stalling on one
long command.
"""

_OUTPUT_TAIL_BYTES = 16_000
"""Bytes of the output log returned by a foreground call, and emitted as events per call."""

_UNIT_RESERVE_MIN = 1.0
_UNIT_RESERVE_POLLS = 4
"""Time a wait bounded by its durable unit's timeout leaves for the reads after it: this many of its slowest polls,
and at least `_UNIT_RESERVE_MIN` seconds."""

_EVENT_CHUNK_BYTES = 4096
_PROGRESS_INTERVAL = 5.0
"""Seconds between a call's log-size checks for `CommandProgressEvent` once its output events are spent."""
_WAIT_GRACE = 0.5
"""Seconds a wait for output gets to notice that the command has exited before it is stopped."""
_LINE_COUNT_LIMIT = 1_048_576

CommandMode = Literal['foreground', 'background']


async def _count_lines(job: Job) -> int | None:
    """Logical lines in the log, or `None` when it is over `_LINE_COUNT_LIMIT` and not scanned."""
    size = await job.size(job.output_path)
    if size > _LINE_COUNT_LIMIT:
        return None
    data = await job.read(job.output_path, 0, size)
    return data.count(b'\n') + int(bool(data) and not data.endswith(b'\n'))


async def _output_tail(job: Job, secrets: Sequence[bytes]) -> str:
    """The last `_OUTPUT_TAIL_BYTES` of the log, from a line start and marked when earlier output is left out."""
    start, data = await job.read_tail(job.output_path, _OUTPUT_TAIL_BYTES, secrets=secrets)
    if not start:
        return data.decode('utf-8', errors='replace')
    # Drop the cut first line, unless it is the only one.
    if 0 <= (newline := data.find(b'\n')) < len(data) - 1:
        # The newline can be inside a multi-line secret, so the moved cut is checked again.
        cut = past_secrets(data, newline + 1, secrets)
        start += cut
        data = data[cut:]
    return f'[... output truncated, {start} earlier bytes omitted]\n' + data.decode('utf-8', errors='replace')


def _handles_start(pid: int) -> str:
    return f'PID: {pid} ('


def command_output(result: str, *, pid: int) -> str:
    """The command output in a `shell` tool result for job `pid`, without the handles that follow it."""
    output, handles, _ = result.rpartition(_handles_start(pid))
    return output if handles else result


def _started(text: str, secret: str) -> int:
    """The length of the longest end of `text` that `secret` starts with, short of the whole secret."""
    return next((n for n in range(min(len(secret) - 1, len(text)), 0, -1) if text.endswith(secret[:n])), 0)


async def _finish_or_stop(wait: Callable[[], Awaitable[None]]) -> None:
    """Run `wait`; once cancelled, give it `_WAIT_GRACE` seconds to end by itself before it is stopped.

    A wait for a job's output ends by itself when the job exits, which is also when it is cancelled. Stopping a command
    takes a remote workspace further requests, so that is kept for a wait that does not end.
    """
    async with anyio.create_task_group() as group:

        async def run() -> None:
            with waiting:
                await wait()
            group.cancel_scope.cancel()

        waiting = anyio.CancelScope(shield=True)
        group.start_soon(run)
        try:
            await anyio.sleep_forever()
        finally:
            waiting.deadline = anyio.current_time() + _WAIT_GRACE


class _CommandOutput(Generic[AgentDepsT]):
    """Emit at most `_OUTPUT_TAIL_BYTES` of the log as events, decoded incrementally."""

    def __init__(
        self,
        job: Job,
        ctx: RunContext[AgentDepsT] | None,
        *,
        log_limited: bool,
        secrets: Sequence[bytes] = (),
        redact: Callable[[str], str] = str,
    ) -> None:
        self.job = job
        # `None` where events cannot reach the run's event stream: then nothing is read or emitted.
        self.ctx = ctx
        self.log_limited = log_limited
        """Whether `max_log_bytes` can empty the log, so its clears are checked."""
        self.offset = 0
        """Position in the log, which goes back to 0 when `max_log_bytes` empties it."""
        self.emitted = 0
        self.clears = 0
        """The `log_clears` count the last emitted chunk was read under: two per clear."""
        self.decoder = codecs.getincrementaldecoder('utf-8')(errors='replace')
        self.secrets = [secret.decode() for secret in secrets]
        self.redact = redact
        self.waits = True
        """Whether to wait in the workspace for output, which stops once a wait fails."""
        self.held = ''
        """Decoded text not yet emitted: its end may be the start of a secret the next chunk completes."""
        self.reported = (0, 0)
        """The `(clears, size)` of the log the last `CommandProgressEvent` reported."""
        self.checked = -math.inf
        """When the log's size was last checked for progress."""

    def _masked(self, text: str, *, final: bool) -> str:
        """The part of `held + text` safe to emit, masked; the rest is held for the next chunk."""
        text = self.held + text
        # Hold back only the longest end of the text that a secret starts with.
        cut = len(text) if final else len(text) - max(map(partial(_started, text), self.secrets), default=0)
        # Back to the start of any secret the cut would split, never past its end: a secret still arriving can
        # overlap the end of a complete one, and its seen part is in the held text only if the cut stays before it.
        while (span := next(secret_spans(text, self.secrets, cut), None)) and span[0] < cut:
            cut = span[0]
        self.held = text[cut:]
        return self.redact(text[:cut])

    async def _clears(self) -> int:
        return await self.job.size(self.job.clears_path) if self.log_limited else 0

    async def _read(self) -> bytes:
        return await self.job.read(
            self.job.output_path, self.offset, min(_EVENT_CHUNK_BYTES, _OUTPUT_TAIL_BYTES - self.emitted)
        )

    async def emit(self) -> bool:
        """Emit the next chunk of the log, returning whether there was one; past the budget, report its growth."""
        if self.ctx is None:
            return False
        if self.emitted >= _OUTPUT_TAIL_BYTES:
            if (now := anyio.current_time()) - self.checked < _PROGRESS_INTERVAL:
                return False
            self.checked = now
            # Only output the events did not cover counts, and a clear that leaves the same size still counts.
            log = (await self._clears(), await self.job.size(self.job.output_path))
            if log not in (self.reported, (self.clears, self.offset)):
                self.reported = log
                await self.ctx.emit(CommandProgressEvent(log_bytes=log[1]))
            return False
        chunk = await self._read()
        # Checked after the read: a chunk read since a clear began may come from the emptied log, at the
        # wrong position, so it is dropped. The watcher counts each clear before and after it, so an odd count
        # means it is under way: the log is read again at the next poll. Once it is done, the log is read again
        # from its start, in this call so that every chunk emitted counts against `_OUTPUT_TAIL_BYTES`.
        if (clears := await self._clears()) != self.clears:
            if clears % 2:
                return False
            self.clears = clears
            self.offset = 0
            self.decoder = codecs.getincrementaldecoder('utf-8')(errors='replace')
            self.held = ''
            chunk = await self._read()
            if await self._clears() != clears:
                # Another clear began during that read too: start again at the next poll.
                return False
        self.offset += len(chunk)
        self.emitted += len(chunk)
        if chunk and (text := self._masked(self.decoder.decode(chunk), final=False)):
            await self.ctx.emit(CommandOutputEvent(text=text))
        return bool(chunk)

    async def wait(self) -> None:
        """Wait inside the workspace for output to emit, unless the events' budget is spent and only growth is reported."""
        if not self.waits or self.emitted >= _OUTPUT_TAIL_BYTES:
            return
        try:
            await _finish_or_stop(partial(self.job.wait_for_change, self.job.output_path, self.offset, self.clears))
        except Exception:
            # A provider's own errors (as a rate limit) included: no wait is worth ending a healthy command for. The log
            # is read each second instead, which reports a workspace that keeps failing.
            self.waits = False

    async def start(self, *, tool_call_id: str | None, command: str) -> None:
        if self.ctx is not None:
            await self.ctx.emit(CommandStartedEvent(tool_call_id=tool_call_id, command=command, pid=self.job.pid))

    async def drain(self) -> None:
        while await self.emit():
            pass

    async def finish(self, *, exit_code: int | None) -> None:
        if self.ctx is None:
            return
        running = exit_code is None
        clears = await self._clears()
        size = await self.job.size(self.job.output_path)
        line_count = None if clears else await _count_lines(self.job)
        # Counted again afterwards: a clear that began meanwhile leaves a size and count from two different logs.
        cleared = clears > 0 or await self._clears() != clears
        truncated = cleared or size > self.offset
        # The held text is flushed only when the whole log was read: otherwise it may be the start of a secret
        # whose rest is unread, so it is dropped, which `truncated` tells consumers.
        tail = self._masked(self.decoder.decode(b'', final=True), final=not running and not truncated)
        if tail:
            await self.ctx.emit(CommandOutputEvent(text=tail))
        await self.ctx.emit(
            CommandFinishedEvent(
                pid=self.job.pid,
                output_path=self.job.output_path,
                status_path=self.job.status_path,
                exit_code=exit_code,
                truncated=truncated,
                # An emptied log no longer holds the earlier lines, so their count is unknown.
                line_count=None if cleared else line_count,
            )
        )


async def _stop_launched(ctx: RunContext[AgentDepsT], directory: str, error: BaseException) -> None:
    """Stop the job launched into `directory`, if the launcher recorded its handle, for a call that is raising `error`."""
    # The output task may have listed the job already.
    settle_job(ctx, ctx.workspace.paths.basename(directory))
    with anyio.move_on_after(CONTROL_TIMEOUT, shield=True):
        try:
            job = await Job.attach(ctx.workspace, directory, combined=True)
        except (WorkspaceError, OSError) as attach_error:
            error.add_note(f'Cleaning up the command also failed: {attach_error}')
            return
        if job is not None:
            await stop_failed_call(job, error)


async def _emit_while_launching(
    ctx: RunContext[AgentDepsT],
    directory: str,
    command: str,
    output_for: Callable[[Job], _CommandOutput[AgentDepsT]],
    streamed: list[_CommandOutput[AgentDepsT]],
) -> NoReturn:
    """Emit the output of the job launched into `directory`, from the moment its `handle` file names it."""
    delay = POLL_MIN
    while (attached := await Job.attach(ctx.workspace, directory, combined=True)) is None:
        await anyio.sleep(delay)
        delay = min(delay * 2, POLL_MAX)
    # Listed from the moment the job starts, as a call that does not wait lists it: the launch call returns only
    # once the command ends.
    track_job(ctx, ctx.workspace.paths.basename(directory), command)
    output = output_for(attached)
    # Shielded: the launch ending cancels this task, and a chunk read but not emitted, or a started event not noted,
    # would be lost or sent twice.
    with anyio.CancelScope(shield=True):
        await output.start(tool_call_id=ctx.tool_call_id, command=command)
        streamed.append(output)
    delay = POLL_MIN
    long_running = False
    while True:
        emitted = False
        with anyio.CancelScope(shield=True):
            emitted = await output.emit()
        delay = POLL_MIN if emitted else min(delay * 2, POLL_MAX)
        await anyio.sleep(delay)
        long_running = long_running or delay == POLL_MAX
        if long_running and not emitted:
            # Rather than ask again each second, wait in the workspace for the next output. A short command never gets
            # here, so its result does not wait for a wait to end.
            await output.wait()


async def _stream_task(
    ctx: RunContext[AgentDepsT],
    directory: str,
    command: str,
    output_for: Callable[[Job], _CommandOutput[AgentDepsT]],
    streamed: list[_CommandOutput[AgentDepsT]],
    failures: list[Exception],
    scope: anyio.CancelScope,
) -> None:
    """Emit the job's output until `scope` is cancelled, ending the launch with the failure if emitting fails."""
    try:
        await _emit_while_launching(ctx, directory, command, output_for, streamed)
    except Exception as exc:
        failures.append(exc)
        scope.cancel()


async def _launch_task(
    start: Callable[[], Awaitable[Job]], launched: list[Job], failures: list[Exception], scope: anyio.CancelScope
) -> None:
    """Run the launch, then cancel `scope` so the output task ends with it."""
    try:
        launched.append(await start())
    except Exception as exc:
        failures.append(exc)
    scope.cancel()


async def _launch_streaming(
    ctx: RunContext[AgentDepsT],
    directory: str,
    start: Callable[[], Awaitable[Job]],
    *,
    command: str,
    output_for: Callable[[Job], _CommandOutput[AgentDepsT]],
) -> tuple[Job, _CommandOutput[AgentDepsT]]:
    """Run `start`, an attached launch, while emitting the job's output as it is written.

    The launcher returns only once the command ends or the wait does, so the output is read from the log
    named by the job's `handle` file, as a retry attaches to a job.
    """
    streamed: list[_CommandOutput[AgentDepsT]] = []
    launched: list[Job] = []
    launch_failures: list[Exception] = []
    stream_failures: list[Exception] = []
    async with anyio.create_task_group() as group:
        group.start_soon(
            _stream_task, ctx, directory, command, output_for, streamed, stream_failures, group.cancel_scope
        )
        group.start_soon(_launch_task, start, launched, launch_failures, group.cancel_scope)
    if stream_failures:
        raise stream_failures[0]
    if launch_failures:
        raise launch_failures[0]
    if not launched:
        # The group ended with neither a launch nor a failure: a cancellation from outside ended it.
        raise anyio.get_cancelled_exc_class()
    [job] = launched
    if streamed:
        return job, streamed[0]
    output = output_for(job)
    await output.start(tool_call_id=ctx.tool_call_id, command=command)
    return job, output


async def _launch(
    ctx: RunContext[AgentDepsT],
    directory: str,
    start: Callable[[], Awaitable[Job]],
    *,
    command: str,
    output_for: Callable[[Job], _CommandOutput[AgentDepsT]],
    streaming: bool,
) -> tuple[Job, _CommandOutput[AgentDepsT]]:
    """Launch the job, streaming its output while an attached launch waits when `streaming`."""
    try:
        if streaming:
            return await _launch_streaming(ctx, directory, start, command=command, output_for=output_for)
        job = await start()
        output = output_for(job)
        await output.start(tool_call_id=ctx.tool_call_id, command=command)
        return job, output
    except BaseException as error:
        # A cancelled or failed call cannot hand back its handles, and a launcher that fails names no job: stop the
        # one its handle file records, if any.
        if not unit_abandoned(ctx):
            await _stop_launched(ctx, directory, error)
        raise


async def _result_text(job: Job, status: str | None, secrets: Sequence[bytes], *, foreground: bool) -> str:
    """The `shell` tool's result: a foreground call's output tail, then the handles and the status line."""
    # Handles last: `ShellToolset.call_tool` keeps the tail of an over-long
    # result, and the PID and paths are what the model must not lose.
    result = ''
    if foreground:
        result = await _output_tail(job, secrets)
        if result and not result.endswith('\n'):
            result += '\n'
    result += (
        f'{_handles_start(job.pid)}supervisor; use `{job.stop_command}` to stop the whole process tree)\n'
        f'Output: {job.output_path}\nStatus: {job.status_path}'
    )
    if status is not None:
        result += f'\n{status}'
    return result


async def run_persistent_command(
    ctx: RunContext[AgentDepsT],
    command: str,
    *,
    base: str,
    job_id: str | None,
    cwd: str,
    env: Mapping[str, str] | None,
    mode: CommandMode,
    timeout: float,
    log_limit: int | None = None,
    secrets: Sequence[bytes] = (),
    redact: Callable[[str], str] = str,
) -> ToolReturn[str]:
    """Start `command` as a detached job and return its PID, output log, and status file.

    Foreground keeps the launcher attached for up to `timeout` seconds and reports the exit code from the
    launcher's own exit status, which the command cannot write, then returns the handles either way;
    background returns them immediately, and reports the exit code from `status.json`, a workspace file the job
    can write.

    The wait is the launcher's: one workspace call that returns when the command exits or the wait ends. In a
    durable unit with a timeout of its own (a Temporal activity) the wait is cut to end in time for the call to
    return before the unit times out. Where the call emits no events (see `event_ctx`), or runs in durable workflow
    code that records each workspace call as an operation of its own (a DBOS workflow, which runs function tools
    inline), it stays that one workspace call, so the engine replays the same ones, and the output is emitted once the
    wait ends. Elsewhere, the output is emitted as it is written, from a task beside it: how many times that task reads
    the log depends on timing, so recorded reads would not replay.

    A call that fails or is cancelled stops and removes its job, as it cannot return the handles,
    except when the engine abandoned the unit to run it again: the next attempt attaches to the job. A retry did
    not launch the job it attaches to, so it waits on the job's status file for the output, and reports no exit code.
    """
    if not 0 < timeout <= MAX_FOREGROUND_WAIT:
        raise ModelRetry(f'timeout must be greater than zero and at most {MAX_FOREGROUND_WAIT:g} seconds.')
    # Before launching: a toolset used outside its capability fails here, and must not leave a job running.
    events = event_ctx(ctx, 'Shell')
    foreground = mode == 'foreground'
    wait = 0.0
    if foreground:
        wait = timeout
        if (time_left := unit_time_left(ctx)) is not None:
            # Cut to end in time for a durable unit's own timeout, leaving the slowest polls a retry's clock wait budgets for.
            reserve = _UNIT_RESERVE_MIN + _UNIT_RESERVE_POLLS * POLL_MAX
            wait = max(POLL_MIN, min(timeout, time_left - reserve))
    name = uuid.uuid4().hex
    directory = ctx.workspace.paths.join(base, job_id or name)

    start = partial(
        Job.launch,
        ctx.workspace,
        command,
        base=base,
        cwd=cwd,
        env=env,
        combined=True,
        log_limit=log_limit,
        job_id=job_id,
        name=name,
        wait=wait,
    )
    output_for = partial(
        _CommandOutput[AgentDepsT], ctx=events, log_limited=log_limit is not None, secrets=secrets, redact=redact
    )

    job, output = await _launch(
        ctx,
        directory,
        start,
        command=command,
        output_for=output_for,
        streaming=foreground and events is not None and not ctx.durability.runs_function_tools_inline,
    )
    command_id = ctx.workspace.paths.basename(job.directory)

    try:
        track_job(ctx, command_id, command)
        retry_exited = False
        if foreground:
            if job.claimed:
                retry_exited = await _wait_for_claimed(ctx, job, output, timeout)
            await output.drain()
        # The exit status, then the output tail: once the job has exited, reads after it are final,
        # and the event, result text, and return metadata all report the same snapshot. A foreground call reports
        # the launcher's own status, which the command cannot write, in a line of its own making; a job attached by
        # a retry has none. A background job has only `status.json`, a workspace file the job can write.
        if foreground:
            exit_code = job.process_exit_code
            status = f'{{"pid": {job.pid}, "exit_code": {"null" if exit_code is None else exit_code}}}'
        else:
            status, exit_code = await job.read_status()
        await output.finish(exit_code=exit_code)

        result = await _result_text(job, status, secrets, foreground=foreground)
        # Settled from the exit code above rather than from a poll of its own, so a call makes the same workspace
        # calls whether or not it settles: a durable engine records each one. A retry's wait read the status that
        # ended it, though it reports no code.
        settled = exit_code is not None or retry_exited
        if settled:
            settle_job(ctx, command_id)
        # Emit while still covered: a failure or cancellation here cannot return the handles either.
        await _announce_backgrounded(ctx, output, job, command_id, command, left_running=not settled)
    except BaseException as error:
        # A cancelled or failed call cannot hand back its handles, so it stops the job it started, unless the engine
        # gave up on this attempt to run it again: the next attempt names the same job and attaches to it.
        if not unit_abandoned(ctx):
            await stop_failed_call(job, error)
            settle_job(ctx, command_id)
        raise
    return ToolReturn(result, metadata={EXIT_CODE_METADATA_KEY: exit_code})


def backgrounded_event(
    ctx: RunContext[AgentDepsT], job: Job, command_id: str, command: str, launch_tool: ShellLaunchTool
) -> CommandBackgroundedEvent:
    """The event announcing `job` as left running, with a handle a watcher can poll."""
    return CommandBackgroundedEvent(
        tool_call_id=ctx.tool_call_id,
        job_id=command_id,
        command=command,
        pid=job.pid,
        launch_tool=launch_tool,
        output_path=job.output_path,
        status_path=job.status_path,
        job=ShellJobHandle(
            job_id=command_id,
            command=command,
            pid=job.pid,
            launch_tool=launch_tool,
            tool_call_id=ctx.tool_call_id,
            conversation_id=ctx.conversation_id,
            output_path=job.output_path,
            status_path=job.status_path,
            _status=job.watched_status,
            _is_alive=job.is_alive,
            _kill=job.kill,
        ),
    )


async def _announce_backgrounded(
    ctx: RunContext[AgentDepsT],
    output: _CommandOutput[AgentDepsT],
    job: Job,
    command_id: str,
    command: str,
    *,
    left_running: bool,
) -> None:
    """Announce a job left running after the call, so a watcher can report its exit."""
    if left_running and output.ctx is not None:
        await output.ctx.emit(backgrounded_event(ctx, job, command_id, command, 'shell'))


async def _wait_for_claimed(
    ctx: RunContext[AgentDepsT], job: Job, output: _CommandOutput[AgentDepsT], timeout: float
) -> bool:
    """Wait on a job a retry attached to, which no launcher of this call is waiting on; whether it has exited."""
    if (time_left := unit_time_left(ctx)) is None:
        await _wait_counted(job, output, timeout)
    else:
        await _wait_on_clock(job, output, timeout, time_left)
    return not (await job.status())[0]


async def _wait_counted(job: Job, output: _CommandOutput[AgentDepsT], timeout: float) -> None:
    """Wait for the job to exit for up to `timeout` seconds slept between polls."""
    interval = POLL_MIN
    waited = 0.0
    while waited < timeout and (await job.status())[0]:
        emitted = await output.emit()
        pause = min(interval, timeout - waited)
        await anyio.sleep(pause)
        waited += pause
        interval = POLL_MIN if emitted else min(interval * 2, POLL_MAX)


async def _wait_on_clock(job: Job, output: _CommandOutput[AgentDepsT], timeout: float, time_left: float) -> None:
    """Wait for the job to exit for up to `timeout` seconds on the clock, ending in time for a unit with `time_left`.

    The reads that build the result come after the wait, so it ends early by the time they are expected to take: the
    output tail and the exit status.
    """
    start = anyio.current_time()
    interval = POLL_MIN
    slowest = 0.0
    while True:
        polled = anyio.current_time()
        running = (await job.status())[0]
        emitted = await output.emit()
        now = anyio.current_time()
        slowest = max(slowest, now - polled)
        reserve = max(_UNIT_RESERVE_MIN, _UNIT_RESERVE_POLLS * slowest)
        left = min(start + timeout, start + time_left - reserve) - now
        if not running or left <= 0:
            return
        await anyio.sleep(min(interval, left))
        interval = POLL_MIN if emitted else min(interval * 2, POLL_MAX)


async def stop_failed_call(job: Job, error: BaseException) -> None:
    """Stop and remove the job of a call that is raising `error`.

    A stop or removal that fails too is noted on `error` rather than replacing it; a failed stop leaves the job's
    directory.
    """
    with anyio.move_on_after(CONTROL_TIMEOUT, shield=True):
        try:
            await job.kill()
            await job.cleanup()
        except (WorkspaceError, OSError) as cleanup_error:
            error.add_note(f'Cleaning up the command also failed: {cleanup_error}')
