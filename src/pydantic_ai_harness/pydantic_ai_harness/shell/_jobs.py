"""Detached jobs: commands started inside the run's workspace that outlive the call that started them.

`Job.launch` runs a short POSIX `sh` launcher through `workspace.run`. The launcher starts a
wrapper shell in its own session (`setsid` when the workspace has it, else `nohup` in the
launcher's process group) and returns once the wrapper is running. The wrapper publishes `status.json` --
`{"pid": <wrapper pid>, "exit_code": null}` -- before running the command, appends the
command's output to log files next to it, and publishes the exit code when the command ends.
Each job's files live in one owner-only directory below `.pydantic-ai-harness/shell` in the
workspace's working directory, never on the host unless the workspace is the host. Status and output are read, and the process group
is signalled, through the same workspace. A `'windows'` workspace has none of these tools: `_powershell.py` does the same in
PowerShell there.
"""

from __future__ import annotations

import base64
import heapq
import json
import math
import shlex
import uuid
from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import suppress
from dataclasses import dataclass, field, replace
from typing import Any, AnyStr

import anyio

from pydantic_ai import RunContext
from pydantic_ai.exceptions import ModelRetry, UserError
from pydantic_ai.workspaces import CommandResult, Workspace, WorkspaceCommand, WorkspaceError, WorkspaceTimeoutError
from pydantic_ai_harness._typeguards import is_mapping
from pydantic_ai_harness.shell import _powershell
from pydantic_ai_harness.shell._limits import LIMIT_FUNCTION
from pydantic_ai_harness.shell._policy import run_model_command

JOB_KIND = 'shell_job'
"""The `kind` a job's work has on `ctx.in_flight`."""

_WORK_NAME_CHARS = 100


def track_job(ctx: RunContext[Any], command_id: str, command: str) -> None:
    """List the job `command_id` on the run's `ctx.in_flight` as detached work.

    A job outlives its run by design, so the run only lists it and never waits for or cancels it. Without a registry
    (a context not backed by a running agent, or a durable unit, where work would be lost on replay) nothing is
    tracked. A retried tool call names the job it launched before, which may still be listed.
    """
    try:
        registry = ctx.in_flight
    except UserError:
        return
    if any(work.id == command_id for work in registry.live(kind=JOB_KIND)):
        return
    registry.register(kind=JOB_KIND, name=command[:_WORK_NAME_CHARS], id=command_id, on_end='detach')


def settle_job(ctx: RunContext[Any], command_id: str) -> None:
    """Settle the job `command_id` on the run's `ctx.in_flight`, as it exited or was stopped.

    Only a job this run listed is found: a later run that checks or stops a job an earlier run started has no entry
    for it, and the earlier run's registry is gone.
    """
    try:
        registry = ctx.in_flight
    except UserError:
        return
    for work in registry.live(kind=JOB_KIND):
        if work.id == command_id:
            registry.settle(work)


CONTROL_TIMEOUT = 30.0
"""Deadline in seconds for one control command (launch, read, signal).

These return at once in a healthy workspace; the deadline keeps a wedged one from hanging the tool call.
"""

_KILL_GRACE_PERIOD = 2.0
"""Seconds a job gets to exit after `SIGTERM` before its process group is sent `SIGKILL`."""

_LOG_CHECK_INTERVAL = 1.0
"""Seconds between a job's log size checks against `max_log_bytes`.

`sleep 1` stands in where `sleep` takes only whole seconds.
"""

POLL_MIN = 0.05
POLL_MAX = 1.0
"""Bounds of the backoff between polls of a job's status, so a remote workspace is not asked every 50 ms."""

_STATUS_READ_ATTEMPTS = 100
_STATUS_READ_DELAY = 0.02
"""Reads of `status.json` a `'windows'` workspace refuses before the refusal is raised, and the seconds between them.

`Move-Item -Force` replaces the file by deleting it and renaming `status.tmp`, holding it open for `DELETE` at each
step. Windows refuses an open that does not share delete while it does, and `os.open` does not share delete. It
reports that refusal and an access denial alike, so a refusal that outlasts these attempts is raised. They match the
retry `_powershell`'s `Publish` gives its replace. Counted rather than timed, so a durable engine replays the reads.
"""


_WRAPPER = f"""{LIMIT_FUNCTION}
dir=$1
publish() {{
  printf '{{"pid": %s, "exit_code": %s}}' "$$" "$1" > "$dir/status.tmp" && mv -f "$dir/status.tmp" "$dir/status.json"
}}
clear_logs() {{
  for log in "$out" "$err"; do
    __harness_size=$(( $(wc -c < "$log" 2> /dev/null) + 0 ))
    if [ "$__harness_size" -gt "$1" ] && [ "$__harness_size" -gt $(( ${{#__harness_notice}} + 1 )) ]; then
      printf x >> "$dir/log_clears"
      : > "$log"
      printf '%s\\n' "$__harness_notice" >> "$log"
      printf x >> "$dir/log_clears"
    fi
  done
}}
watch_logs() {{
  trap '__harness_watch_stopped=1; kill "$__harness_sleeper" 2> /dev/null' TERM
  true 2> /dev/null > "$dir/watch.trapped"
  __harness_notice="[Log exceeded max_log_bytes=$1; earlier output was cleared.]"
  __harness_interval=$2
  while [ -z "$__harness_watch_stopped" ] && [ ! -e "$dir/watch.stop" ] && kill -0 "$$" 2> /dev/null; do
    sleep "$__harness_interval" 2> /dev/null & __harness_sleeper=$!
    [ -z "$__harness_watch_stopped" ] || kill "$__harness_sleeper" 2> /dev/null
    wait "$__harness_sleeper" || [ $? -gt 128 ] || __harness_interval=1
    [ -z "$__harness_watch_stopped" ] && [ ! -e "$dir/watch.stop" ] || break
    clear_logs "$1"
  done
  wait "$__harness_sleeper" 2> /dev/null
  # Once more for the output since the last round, so a finished job's logs end within the limit.
  clear_logs "$1"
}}
stop_watcher() {{
  [ -z "$watcher" ] || {{
    if true 2> /dev/null > "$dir/watch.stop"; then
      [ ! -e "$dir/watch.trapped" ] || kill "$watcher" 2> /dev/null
      wait "$watcher" 2> /dev/null
    else
      kill "$watcher" 2> /dev/null
    fi
  }}
}}
unset __harness_stopped
trap __harness_stopped=1 TERM
publish null
while [ -z "$__harness_stopped" ] && [ ! -e "$dir/handle" ]; do
  kill -0 "$5" 2> /dev/null || [ -e "$dir/handle" ] || __harness_stopped=1
  sleep 0.1 2> /dev/null || [ -n "$__harness_stopped" ] || sleep 1
done
if [ "$2" = combined ]; then out="$dir/output.log"; err="$dir/output.log"; else out="$dir/stdout.log"; err="$dir/stderr.log"; fi
watcher=
if [ -n "$6" ]; then watch_logs "$6" "$7" & watcher=$!; fi
if [ -n "$4" ]; then
  __harness_limit_files "$4" || {{
    stop_watcher
    echo 'Unable to apply max_file_bytes.' >> "$err"; publish 1; exit 1
  }}
fi
(
  [ -z "$__harness_stopped" ] && [ ! -e "$dir/stop" ] || exit 143
  exec sh -c "$3"
) < /dev/null >> "$out" 2>> "$err"
code=$?
[ -w "$dir" ] || chmod u+w "$dir" 2> /dev/null
stop_watcher
publish $code
exit $code
"""
"""The job's supervisor: arguments are the job directory, the log mode, the command, the file limit, the launcher's PID,
the log limit, and the seconds between log checks.

With a log limit, a watcher checks each log every `_LOG_CHECK_INTERVAL` seconds, and once more when it stops, and
empties one that has grown past it, leaving a notice. It appends a byte to `log_clears` before and after each clear, so
a reader can tell a clear is under way (an odd size) or done, even once the log has grown back. The command keeps
running, and a command that reads its own log (a glob over job logs) reaches the end of it and stops, instead of copying
the log into itself until the disk is full. A log holding no more than the notice is left alone, so a limit below its
size doesn't clear it at every check. The watcher starts before `max_file_bytes` applies, since `log_clears` keeps
growing, finishes a clear it has started when the wrapper stops it, and exits once the wrapper is gone (killed on its
own and reaped). The wrapper stops it by creating `watch.stop`, then sending `TERM` to cut its sleep short, but only
once the watcher has created `watch.trapped` after setting its trap: a `TERM` before the trap would end it before its
last check. When `watch.stop` cannot be created, as when the command removed the job directory or left it read-only
(below), the wrapper sends `TERM` regardless and exits without waiting for the watcher; publishing the exit status needs
the same write, so none is published. That `TERM` is then the watcher's only stop, and it can be lost: `dash` drops a
`TERM` that arrives before the watcher's subshell has reset the trap it inherits from the wrapper, and a shell that
started with `TERM` ignored never gets it. Such a watcher exits at its next check, once the wrapper is gone. A watcher
that gets no `TERM` sees `watch.stop` before its first sleep, or, in a shell that started with `TERM` ignored, at its
next check. It sleeps in a child it stops and reaps itself, so a stopped job leaves no orphan behind; a `sleep` without
fractional seconds gets 1.

The `TERM` trap lets the wrapper outlive a `SIGTERM` sent to the whole group long enough to
publish the command's exit status; the command itself runs with default signal handling, since
a trap with an action is reset in a child. Stopping the group therefore still records how the
command ended (`143` for `SIGTERM`); only a `SIGKILL` escalation, or a job directory the wrapper cannot write to
(below), leaves `exit_code` null.
The trap also records the signal, so a job stopped before its command starts (the wrapper waits
for the launcher to publish `handle` first) never starts it and publishes `143` instead. A launcher that dies
before publishing `handle` (a cancelled or timed-out launch) counts as a stop too, so the wrapper
never waits for it forever. The handle is the start signal so that a command never runs without one: a retry of
the call finds the job by it, and a launch killed between a separate start signal and the handle would leave a running
command that no retry can attach to.

A command can take write permission away from its job directory, as `chmod -R a-w .` in the workspace does. Stopping the
watcher and publishing both create files there, so once the command exits, the wrapper gives the directory's owner write
permission back; a directory that is still writable costs only the `-w` test, a shell builtin. Nothing else the command
changed is restored, so a jobs directory it made read-only keeps `Job.cleanup` from removing the job directory. A stop
signal that lands while `chmod` runs ends it, as `chmod` runs with default signal handling, and the directory stays
read-only: no exit status is published.

A `SIGTERM` that lands while the command's subshell is being forked, before its default signal
handling is in place, is lost. `Job.kill` therefore creates the job's `stop` file before
signalling, and the subshell checks for it once a signal would end it.
"""

_SIGNAL_SCRIPT = 'true 2> /dev/null > "$3"; kill -s "$1" -- "$2"'
"""Send signal `$1` to `$2`, first creating the stop file `$3` the wrapper checks before starting the command.

`true` rather than `:`, as a failed redirection on a special builtin exits the shell (the job
directory may be gone).
"""

_ZOMBIE_GROUP_SCRIPT = """[ "$(uname -s 2> /dev/null)" = Darwin ] || exit 1
members=$(ps -A -o pgid= -o stat=) || exit 1
echo "$members" | while read -r group state; do [ "$group" != "$1" ] || case $state in Z*) ;; *) exit 1 ;; esac; done
"""
"""Exit 0 on macOS when `ps` lists no live member of process group `$1`: macOS refuses any signal to a group of zombies.

Without `setsid` the wrapper is left to `launchd` once the launcher exits, so between the wrapper's exit and its reap
the job's group holds only zombies. A group `ps` no longer lists was reaped after the signal. Linux signals a group of
zombies, so elsewhere this exits 1 and the refusal stands.
"""

_ALIVE_SCRIPT = """kill -0 -- "$1" 2> /dev/null || exit 1
if [ -r "/proc/$1/stat" ]; then
  IFS= read -r stat < "/proc/$1/stat" 2> /dev/null || exit 1
  case ${stat##*') '} in Z*) exit 1 ;; esac
elif command -v ps > /dev/null 2>&1; then
  state=$(ps -o stat= -p "$1" 2> /dev/null) || exit 1
  case ${state#"${state%%[! ]*}"} in ""|Z*) exit 1 ;; esac
fi
"""
"""Exit 0 while process `$1` is alive and not a zombie (containers without an orphan reaper leave killed wrappers as Z)."""

_REQUIRED_TOOLS = ('mv', 'base64')
"""Executables the job files need: the wrapper publishes its status with `mv`, and logs are read back through `base64`."""

_MISSING_TOOLS = 122
"""The launcher's exit status when a tool in `_REQUIRED_TOOLS` is not on the workspace's `PATH`."""

_CLAIM_READS = 6
"""Reads of a claimed job directory's `handle` before the claim counts as one no launch will complete."""


class JobClaimedError(RuntimeError):
    """A tool call's job directory is claimed, but no launch recorded the handle to attach to.

    Not a `WorkspaceError` or `ModelRetry`, which reach the model and lead it to make a new call, which launches the
    command again. It fails the call as any other tool error does: Temporal retries the activity under its retry
    policy, and a retry attaches once the handle is there; elsewhere, or once the policy gives up, the run fails.
    """


_CLAIMED = 'claimed'
"""What the launcher prints when an exclusive job directory exists already: a launch in flight, or one whose reply
was lost. A word rather than an exit status, as a shell that cannot start the launcher exits 126 itself, such as
for a command longer than the operating system takes as one argument.
"""

_DETACHED = 'detached'
_DETACHED_STATUS = 124
"""What an attached launcher prints, and the status it exits with, when the wrapper outlives its wait.

A job can write into the launcher's stdout. The exact word `_DETACHED` after the handle makes the call report no exit
code; any other extra output makes it fail as a launcher that printed something unexpected does. Neither reports a
passing code: the exit code is read from the launcher's own status, which no job can set to `0` for a command that
failed.
"""

_LAUNCHER = f"""missing=
for tool in {' '.join(_REQUIRED_TOOLS)}; do command -v "$tool" > /dev/null 2>&1 || missing="$missing $tool"; done
if [ -n "$missing" ]; then echo $missing; exit {_MISSING_TOOLS}; fi
if [ "$exclusive" = 1 ]; then
  (umask 077 && mkdir -p "${{dir%/*}}" && mkdir "$dir") || {{ [ -e "$dir" ] && echo {_CLAIMED}; exit 125; }}
else
  (umask 077 && mkdir -p "$dir") || exit 125
fi
if [ "$mode" = combined ]; then : > "$dir/output.log"; else : > "$dir/stdout.log"; : > "$dir/stderr.log"; fi
if command -v setsid > /dev/null 2>&1; then
  setsid sh -c "$wrapper" sh "$dir" "$mode" "$cmd" "$limit" $$ "$log_limit" "$log_interval" < /dev/null > /dev/null 2>&1 &
  pid=$!; group=$pid
else
  nohup sh -c "$wrapper" sh "$dir" "$mode" "$cmd" "$limit" $$ "$log_limit" "$log_interval" < /dev/null > /dev/null 2>&1 &
  pid=$!; group=-
  if [ "$(ps -o pgid= -p $$ 2> /dev/null | tr -d ' ')" = "$$" ]; then group=$$; fi
fi
while [ ! -e "$dir/status.json" ]; do sleep 0.1 2> /dev/null || sleep 1; done
echo "$pid $group"
echo "$pid $group" > "$dir/handle.tmp" && mv "$dir/handle.tmp" "$dir/handle" || {{ echo unpublished; exit 125; }}
[ -n "$wait" ] || exit 0
sleep 0.01 2> /dev/null && span=$wait || span=$wait_whole
timed_out=
trap 'timed_out=1' USR1
(
  trap 'kill "$sleeper" 2> /dev/null; exit 0' TERM
  sleep "$span" & sleeper=$!
  wait "$sleeper" && kill -USR1 "$$"
) < /dev/null > /dev/null 2>&1 &
timer=$!
[ -n "$timed_out" ] || wait "$pid"
code=$?
kill "$timer" 2> /dev/null
if [ -n "$timed_out" ]; then echo {_DETACHED}; exit {_DETACHED_STATUS}; fi
exit $code
"""
"""Start the wrapper detached and print `<pid> <process group or ->`, also kept in the job's `handle` file.

The command is the launcher's argument `$1` rather than quoted into the script, so it reaches the
wrapper as itself: quoting turns each `'` into `'"'"'`, and a command full of them could pass the
operating system's limit on the size of one argument (128 KiB on Linux).

It first checks for `_REQUIRED_TOOLS` with the shell's `command -v` builtin, which costs no extra
process, and prints the missing ones and exits `_MISSING_TOOLS` instead of launching.

An exclusive launch exits 125 when it cannot create the job directory, after printing `_CLAIMED` when the
directory exists already. Any launch exits 125 when it cannot publish `handle`, which leaves the wrapper to stop
without starting the command; it prints `unpublished` after the handle then, so the launch fails as one with unexpected
output does rather than reading as a command that exited 125. The handle is printed before it is published, and the
command starts only once it is, so output the command writes into the launcher's (as `_DETACHED` can be) comes after it.

Before returning, the launcher waits for the wrapper to publish its status after `setsid`
has detached it: some workspaces kill the launching process group as soon as it exits.
The workspace run is bounded by `CONTROL_TIMEOUT`. `sleep 1` stands in where `sleep`
takes only whole seconds.

With a `wait` (a foreground `shell` call), the launcher stays attached after printing the handle and waits for the
wrapper, which ends with the command's exit status, for up to `wait` seconds. It exits with that status. When the
wrapper is still running then, it prints `_DETACHED` and exits `_DETACHED_STATUS`, leaving the job running. A timer
subshell sends the launcher `USR1` at the bound, as `watch_logs` stops its sleeper; `wait_whole` stands in for `wait`
where `sleep` takes only whole seconds.

Without `setsid`, the job stays in the launcher's process group, which is only the job's to
signal when the workspace started the launcher as a group leader (the local workspace starts
every command in a new session). Otherwise it is reported as `-` and only the wrapper's PID is
signalled, which does not stop the command.
"""


_WAIT_SCRIPT = """size() { echo $(( $(wc -c 2> /dev/null < "$1") + 0 )); }
steps=0
while [ "$steps" -lt 100 ] && [ -f "$1" ]; do
  state=
  read -r state 2> /dev/null < "$2"
  case $state in *'"exit_code": null'*) ;; *) exit 0 ;; esac
  [ "$(size "$1")" -eq "$3" ] && [ "$(size "$4")" -eq "$5" ] || exit 0
  if sleep 0.2 2> /dev/null; then steps=$((steps + 1)); else sleep 1; steps=$((steps + 5)); fi
done
"""
"""Wait until the log `$1` no longer holds `$3` bytes or the status file `$2` holds an exit code, for about 20 seconds.

A log that was emptied may have grown back to the same size, so the wait also ends once its `log_clears` file `$4` no
longer holds `$5` bytes. That file is missing until the first clear, which counts as empty.

It waits inside the workspace, so a quiet command costs one request per wait rather than one per check. The waits are
counted, with room for a slow machine before `CONTROL_TIMEOUT`. `sleep 1` stands in where `sleep` takes only whole
seconds.
"""


@dataclass(kw_only=True)
class Job:
    """One detached command and the files that describe it inside the workspace."""

    workspace: Workspace
    directory: str
    pid: int
    """The wrapper's PID, which is also the PID in `status.json`."""
    pgid: int | None
    """The process group to signal, or `None` when only the wrapper's PID is safe to signal."""
    combined: bool
    """Whether stdout and stderr share `output.log`, rather than `stdout.log` and `stderr.log`."""
    process_exit_code: int | None = None
    """The command's exit status as the launcher's own wait saw it, or `None` when the launch did not wait, the
    command was still running when the wait ended, or the job was attached rather than launched.

    Unlike `status.json`, a command cannot write it.
    """
    claimed: bool = False
    """Whether an earlier launch of this tool call started the job, so this call only attached to it."""
    _final_status: str | None = field(default=None, init=False, repr=False)

    @classmethod
    async def launch(
        cls,
        workspace: Workspace,
        command: str,
        *,
        base: str,
        cwd: str,
        env: Mapping[str, str] | None,
        combined: bool,
        file_limit: int | None = None,
        log_limit: int | None = None,
        job_id: str | None = None,
        name: str | None = None,
        wait: float = 0,
    ) -> Job:
        """Start `command` as a job, returning once it is running, or, with `wait`, once it exits or `wait` seconds pass.

        `name` is the job directory's name when `job_id`, which makes the launch exclusive, is `None`.
        """
        directory = workspace.paths.join(base, job_id or name or uuid.uuid4().hex)
        launcher = cls._launcher(
            workspace,
            directory,
            cwd,
            exclusive=job_id is not None,
            combined=combined,
            file_limit=file_limit,
            log_limit=log_limit,
            wait=wait,
        )
        try:
            result = await run_model_command(workspace, launcher, command, env=env, timeout=CONTROL_TIMEOUT + wait)
        except WorkspaceTimeoutError:
            # The attached launch ran past its bound, with `CONTROL_TIMEOUT` to spare, so the workspace gave up on it.
            # The job is running, and no verdict was seen for it.
            if wait and (job := await cls.attach(workspace, directory, combined=combined)):
                return job
            raise
        if result.exit_code == _MISSING_TOOLS and not result.stdout.strip()[:1].isdigit():
            # Without these the launcher would wait out `CONTROL_TIMEOUT` for a status that is never
            # published, or a log read would fail looking like the command's own output. It prints tool names, where
            # an attached launch that exits `_MISSING_TOOLS` as its command did prints the handle, a PID, first.
            needed = ' and '.join(f'`{tool}`' for tool in _REQUIRED_TOOLS)
            lacking = ' and '.join(f'`{tool}`' for tool in result.stdout.split())
            raise WorkspaceError(f'Shell needs {needed} on PATH in the workspace; this image lacks {lacking}.')
        if job_id is not None and result.stdout.split() == [_CLAIMED]:
            # An existing claim can be an in-flight launch, a lost reply, or a cleanup that failed partway. Never
            # spawn a second process in any case.
            return await cls._attach_claimed(workspace, directory, combined=combined)
        return cls._launched(result, workspace, directory, combined=combined, wait=wait)

    @classmethod
    def _launched(
        cls, result: CommandResult, workspace: Workspace, directory: str, *, combined: bool, wait: float
    ) -> Job:
        """The job a launcher's `result` names: its handle, and with a `wait` the exit status it saw, if it saw one."""
        tokens = result.stdout.split()
        detached = tokens[2:] == [_DETACHED]
        fields = tokens[: 2 + detached]
        if (
            (not wait and result.exit_code != 0)
            or len(tokens) != len(fields)
            or len(fields) < 2
            or not fields[0].isdigit()
        ):
            detail = result.stderr.strip() or f'launcher output {result.stdout.strip()!r}'
            raise ModelRetry(f'Shell supervisor exited with {result.exit_code}: {detail}')
        pgid = int(fields[1]) if fields[1].isdigit() else None
        return cls(
            workspace=workspace,
            directory=directory,
            pid=int(fields[0]),
            pgid=pgid,
            combined=combined,
            process_exit_code=result.exit_code if wait and not detached else None,
        )

    @classmethod
    def _launcher(
        cls,
        workspace: Workspace,
        directory: str,
        cwd: str,
        *,
        exclusive: bool,
        combined: bool,
        file_limit: int | None,
        log_limit: int | None,
        wait: float,
    ) -> Callable[[str], WorkspaceCommand]:
        """The launcher invocation for a command: `sh` running `_LAUNCHER`, or on Windows, `_powershell.launch_script`."""
        if workspace.platform == 'windows':
            if file_limit is not None:
                raise WorkspaceError('`max_file_bytes` needs a POSIX workspace.')
            return lambda cmd: _powershell.launch_script(
                directory,
                cwd,
                cmd,
                exclusive=exclusive,
                combined=combined,
                log_limit=log_limit,
                interval=_LOG_CHECK_INTERVAL,
                wait=wait,
            )
        script = cls._launch_script(
            directory,
            cwd,
            exclusive=exclusive,
            combined=combined,
            file_limit=file_limit,
            log_limit=log_limit,
            wait=wait,
        )
        return lambda cmd: ['sh', '-c', script, 'sh', cmd]

    @staticmethod
    def _launch_script(
        directory: str,
        cwd: str,
        *,
        exclusive: bool,
        combined: bool,
        file_limit: int | None,
        log_limit: int | None,
        wait: float,
    ) -> str:
        """The `sh` script that runs `_LAUNCHER` in `cwd`, its variables set for a job in `directory`."""
        mode = 'combined' if combined else 'separate'
        assignments = ' '.join(
            f'{name}={shlex.quote(value)}'
            for name, value in (
                ('dir', directory),
                ('exclusive', '1' if exclusive else '0'),
                ('mode', mode),
                ('limit', '' if file_limit is None else str(file_limit)),
                ('log_limit', '' if log_limit is None else str(log_limit)),
                ('log_interval', f'{_LOG_CHECK_INTERVAL:g}'),
                ('wait', f'{wait:g}' if wait else ''),
                ('wait_whole', str(math.ceil(wait))),
                ('wrapper', _WRAPPER),
            )
        )
        return f'cd {shlex.quote(cwd)} || exit\n{assignments} cmd=$1\n{_LAUNCHER}'

    @classmethod
    async def _attach_claimed(cls, workspace: Workspace, directory: str, *, combined: bool) -> Job:
        """The job an earlier launch of this call claimed `directory` for, once that launch has recorded its handle.

        A launch still in flight records it within moments, so the handle is read `_CLAIM_READS` times with a backoff,
        counted rather than timed so a durable engine replays the reads. Without one, the call fails with
        `JobClaimedError`: a model can't make the same tool call again, and a new call would start a second process.
        """
        delay = POLL_MIN
        for read in range(_CLAIM_READS):
            if read:
                await anyio.sleep(delay)
                delay = min(delay * 2, POLL_MAX)
            if existing := await cls.attach(workspace, directory, combined=combined):
                return replace(existing, claimed=True)
        raise JobClaimedError(
            f'Shell job directory {directory!r} is claimed by an earlier launch of this tool call that recorded no '
            'handle, so the command is not started again. Once that launch has stopped, remove the directory.'
        )

    @classmethod
    async def attach(cls, workspace: Workspace, directory: str, *, combined: bool) -> Job | None:
        """The job launched into `directory`, from its `handle` file, or `None` when there is none."""
        try:
            handle = workspace.paths.join(directory, 'handle')
            fields = (await workspace.read_bytes(handle)).decode(errors='replace').split()
        except WorkspaceError:
            raise
        except OSError:  # missing, a directory, or unreadable: no job to attach to
            return None
        if len(fields) != 2 or not fields[0].isdigit():
            return None
        pgid = int(fields[1]) if fields[1].isdigit() else None
        return cls(workspace=workspace, directory=directory, pid=int(fields[0]), pgid=pgid, combined=combined)

    @property
    def output_path(self) -> str:
        """The combined log, or stdout's log when the streams are kept apart."""
        return self.workspace.paths.join(self.directory, 'output.log' if self.combined else 'stdout.log')

    @property
    def stderr_path(self) -> str:
        return self.workspace.paths.join(self.directory, 'output.log' if self.combined else 'stderr.log')

    @property
    def status_path(self) -> str:
        return self.workspace.paths.join(self.directory, 'status.json')

    @property
    def clears_path(self) -> str:
        """A file one byte longer before and again after each time `max_log_bytes` empties one of the job's logs."""
        return self.workspace.paths.join(self.directory, 'log_clears')

    @property
    def stop_command(self) -> str:
        """The command a model runs to stop the whole job."""
        if self.workspace.platform == 'windows':
            return f'& {_powershell.literal(self.workspace.paths.join(self.directory, "stop.ps1"))}'
        return f'kill -- -{self.pgid}' if self.pgid is not None else f'kill {self.pid}'

    async def status_text(self, *, bounded: bool = False) -> str | None:
        """`status.json` as the wrapper published it, or `None` before the first publication.

        `bounded` stats it first and skips an oversized one, for a watcher polling on its own schedule.
        """
        if self._final_status is not None:
            return self._final_status
        attempts = 1
        while True:
            try:
                data = await (self._read_small if bounded else self.workspace.read_bytes)(self.status_path)
                text = '' if data is None else data.decode('utf-8', errors='replace')
                break
            except FileNotFoundError:
                return None
            # Before `PermissionError`: a `WorkspaceError` subclassing it is a backend failure, not a sharing violation.
            except WorkspaceError:
                raise
            except PermissionError:
                if self.workspace.platform != 'windows' or attempts == _STATUS_READ_ATTEMPTS:
                    raise
            attempts += 1
            await anyio.sleep(_STATUS_READ_DELAY)
        # A published exit code never changes; reuse it during drain and final rendering.
        if _parse_exit_code(text) is not None:
            self._final_status = text
        return text

    async def read_status(self) -> tuple[str | None, int | None]:
        """`(status_text, exit_code)` from one read of `status.json`, so callers report the same snapshot."""
        text = await self.status_text()
        return text, _parse_exit_code(text)

    async def status(self) -> tuple[bool, int | None]:
        """`(running, exit_code)`; a job whose status is not yet published counts as running."""
        _, exit_code = await self.read_status()
        return exit_code is None, exit_code

    async def watched_status(self) -> tuple[bool, int | None]:
        """`status()` for a watcher: an oversized `status.json`, which the command can write, is never read."""
        exit_code = _parse_exit_code(await self.status_text(bounded=True))
        return exit_code is None, exit_code

    async def is_alive(self) -> bool:
        """Whether the job's supervisor process is still alive in the workspace."""
        if self.workspace.platform == 'windows':
            # Windows reuses PIDs soon, so identity is the start time the launcher recorded in
            # `wrapper.started` (as `Job.kill`'s stop script compares): a reused PID is not the supervisor.
            try:
                data = await self._read_small(self.workspace.paths.join(self.directory, 'wrapper.started'))
                started: int | None = int((data or b'').decode().strip())
            except (FileNotFoundError, UnicodeDecodeError, ValueError):
                # Unparsable `wrapper.started` (a command rewrote it): fall back to bare PID existence.
                started = None
            script = _powershell.liveness_script(self.pid, started)
            result = await self.workspace.run(script, shell=True, timeout=CONTROL_TIMEOUT)
            return result.exit_code == 0
        result = await self.workspace.run(
            ['sh', '-c', _ALIVE_SCRIPT, 'sh', str(self.pid)],
            timeout=CONTROL_TIMEOUT,
        )
        return result.exit_code == 0

    async def _read_small(self, path: str) -> bytes | None:
        """`path`, a job file the command can rewrite, or `None` when it grew past what the wrappers publish."""
        size = (await self.workspace.stat(path)).size
        if size is None or size > _STATUS_MAX_BYTES:
            return None
        data = await self.workspace.read_bytes(path)
        return data if len(data) <= _STATUS_MAX_BYTES else None

    async def size(self, path: str) -> int:
        try:
            size = (await self.workspace.stat(path)).size
        except FileNotFoundError:
            return 0
        if size is not None:
            return size
        # The backend's `stat` reports no size; count the bytes in the workspace instead.
        result = await self.workspace.run(f'wc -c < {shlex.quote(path)}', shell=True, timeout=CONTROL_TIMEOUT)
        if result.exit_code != 0 or not result.stdout.strip().isdigit():
            raise WorkspaceError(result.stderr.strip() or f'Unable to size job log {path!r}.')
        return int(result.stdout)

    async def read(self, path: str, offset: int, length: int) -> bytes:
        """Up to `length` bytes of `path` from `offset`, read inside the workspace so only they cross the wire."""
        if length <= 0:
            return b''
        if self.workspace.platform == 'windows':
            script = _powershell.read_script(path, offset, length)
        else:
            quoted = shlex.quote(path)
            # A pipeline reports only `base64`'s status, so check the log is readable before it.
            # A log removed between the two checks is missing, not unreadable.
            script = (
                f'test -f {quoted} || exit 66; test -r {quoted} || {{ test -f {quoted} || exit 66; exit 67; }}; '
                f'tail -c +{offset + 1} {quoted} | head -c {length} | base64'
            )
        result = await self.workspace.run(script, shell=True, timeout=CONTROL_TIMEOUT)
        if result.exit_code == 66:
            return b''
        if result.exit_code != 0:
            raise WorkspaceError(result.stderr.strip() or f'Unable to read job log {path!r}.')
        return base64.b64decode(result.stdout)

    async def wait_for_change(self, path: str, size: int, clears: int) -> None:
        """Return once `path` is not `size` bytes long after `clears` clears, the job has exited, or a bounded wait is over."""
        if self.workspace.platform == 'windows':
            return
        # A provider's own errors (as a rate limit) included: the caller reads the log next, which reports a workspace
        # that keeps failing, and no wait is worth ending a healthy command for.
        with suppress(Exception):
            await self.workspace.run(
                ['sh', '-c', _WAIT_SCRIPT, 'sh', path, self.status_path, str(size), self.clears_path, str(clears)],
                timeout=CONTROL_TIMEOUT,
            )

    async def tail(self, path: str, max_bytes: int, *, secrets: Sequence[bytes] = ()) -> bytes:
        """The last `max_bytes` bytes of `path`, starting after any of `secrets` the cut would split."""
        return (await self.read_tail(path, max_bytes, secrets=secrets))[1]

    async def read_tail(self, path: str, max_bytes: int, *, secrets: Sequence[bytes] = ()) -> tuple[int, bytes]:
        """The offset and bytes of `tail`, so a split secret leaves no fragment for masking to miss."""
        size = await self.size(path)
        start = max(0, size - max_bytes)
        pad = min(start, max(map(len, secrets), default=0))
        data = await self.read(path, start - pad, size - start + pad)
        cut = past_secrets(data, pad, secrets)
        return start - pad + cut, data[cut:]

    async def kill(self) -> None:
        """Stop the job's process group: `SIGTERM`, then `SIGKILL` if it is still running after the grace period."""
        if self.workspace.platform == 'windows':
            await self._kill_tree()
            return
        if not await self._signal('TERM'):
            return
        if self.pgid is None:
            return
        # The wrapper's status says nothing about children left in its process group.
        # When it is already finished, avoid waiting a grace period for zombie members.
        if not (await self.status())[0]:
            if await self._signal('0'):
                await self._signal('KILL')
            return
        # The grace period is counted in the time slept, not read from a clock, so a durable engine that
        # records each signal replays the same ones (as `run_persistent_command`'s foreground wait).
        interval = POLL_MIN
        waited = 0.0
        while waited < _KILL_GRACE_PERIOD:
            if not await self._signal('0'):
                return
            await anyio.sleep(interval)
            waited += interval
            interval = min(interval * 2, POLL_MAX)
        await self._signal('KILL')

    async def _kill_tree(self) -> None:
        """End the wrapper's process tree with `taskkill`, publishing the exit code the wrapper no longer can."""
        result = await self.workspace.run(_powershell.stop_script(self.directory), shell=True, timeout=CONTROL_TIMEOUT)
        if result.exit_code != 0:  # pragma: no cover - `taskkill` was refused
            raise WorkspaceError(result.stderr.strip() or f'Unable to stop job {self.pid}.')

    async def _signal(self, name: str) -> bool:
        """Whether the signal reached a process; a job that already exited is not an error.

        The shell's `kill` builtin sends it, so no `kill` executable is needed: slim images
        such as Debian's ship none. A failure other than "no such process" raises, rather than
        reporting a job stopped that may still be running, unless `_ZOMBIE_GROUP_SCRIPT` finds
        the group holds only zombies.
        """
        target = f'-{self.pgid}' if self.pgid is not None else str(self.pid)
        result = await self.workspace.run(
            ['sh', '-c', _SIGNAL_SCRIPT, 'kill', name, target, self.workspace.paths.join(self.directory, 'stop')],
            timeout=CONTROL_TIMEOUT,
        )
        if result.exit_code == 0:
            return True
        if 'no such process' in result.stderr.lower():
            return False
        if self.pgid is not None:
            check = await self.workspace.run(
                ['sh', '-c', _ZOMBIE_GROUP_SCRIPT, 'sh', str(self.pgid)], timeout=CONTROL_TIMEOUT
            )
            if check.exit_code == 0:
                return False
        raise WorkspaceError(result.stderr.strip() or f'Unable to send SIG{name} to job {self.pid}.')

    async def cleanup(self) -> None:
        """Remove the job's directory from the workspace."""
        try:
            await self.workspace.remove(self.directory)
        except FileNotFoundError:
            pass


EXIT_CODE_METADATA_KEY = 'exit_code'


def metadata_exit_code(metadata: object) -> int | None:
    """The integer `exit_code` in `metadata`, or `None` when absent, running, or malformed."""
    if not is_mapping(metadata):
        return None
    exit_code = metadata.get(EXIT_CODE_METADATA_KEY)
    return exit_code if isinstance(exit_code, int) and not isinstance(exit_code, bool) else None


_STATUS_MAX_BYTES = 4096
"""Larger than any `status.json` or `wrapper.started` the wrappers write; a command that rewrites one bigger is not read."""


def _parse_exit_code(text: str | None) -> int | None:
    """The integer `exit_code` in a published `status.json`, or `None` while running or malformed."""
    if text is None:
        return None
    try:
        payload: object = json.loads(text)
    except (ValueError, RecursionError):  # a command can rewrite it, nested past the parser's depth on some Pythons
        return None
    return metadata_exit_code(payload)


def secret_spans(data: AnyStr, secrets: Sequence[AnyStr], start: int = 0) -> Iterator[tuple[int, int, int]]:
    """Every occurrence of a secret in `data` that ends after `start`, overlapping ones included.

    Each is `(start, -length, index in secrets)`, by start and, at a shared start, longest first. The occurrences of
    each secret are merged as they are found, so memory grows with the number of secrets, not of occurrences.
    """
    return heapq.merge(*(_occurrences(data, secret, number, start) for number, secret in enumerate(secrets)))


def _occurrences(data: AnyStr, secret: AnyStr, number: int, start: int) -> Iterator[tuple[int, int, int]]:
    index = data.find(secret, max(0, start - len(secret) + 1))
    while index != -1:
        yield index, -len(secret), number
        index = data.find(secret, index + 1)


def past_secrets(data: AnyStr, cut: int, secrets: Sequence[AnyStr]) -> int:
    """`cut`, moved past the end of every occurrence of a secret in `data` that spans it, or that a move makes span."""
    # By start, so a span the cut moves into is still ahead of it, and none after one that starts at the cut is.
    for start, negative_length, _ in secret_spans(data, secrets, cut):
        if start >= cut:
            break
        cut = max(cut, start - negative_length)
    return cut
