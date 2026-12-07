"""Detached jobs: commands started inside the run's workspace that outlive the call that started them.

`Job.launch` runs a short POSIX `sh` launcher through `workspace.run`. The launcher starts a
wrapper shell in its own session (`setsid` when the workspace has it, else `nohup` in the
launcher's process group) and returns once the wrapper is running. The wrapper publishes `status.json` --
`{"pid": <wrapper pid>, "exit_code": null}` -- before running the command, appends the
command's output to log files next to it, and publishes the exit code when the command ends.
Each job's files live in one owner-only directory below `.pydantic-ai-harness/shell` in the
workspace's working directory, never on the host unless the workspace is the host. Status and output are read, and the process group
is signalled, through the same workspace. The wrapper's start time is recorded too, so that once its status stops
changing, a PID or process group ID taken over by an unrelated process is not mistaken for the job's.
A `'windows'` workspace has none of these tools: `_powershell.py` does the same in PowerShell there.
"""

from __future__ import annotations

import base64
import heapq
import json
import shlex
import uuid
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from typing import AnyStr, Literal

import anyio

from pydantic_ai.exceptions import ModelRetry
from pydantic_ai.workspaces import Workspace, WorkspaceCommand, WorkspaceError, WorkspaceRef
from pydantic_ai_harness.shell import _powershell
from pydantic_ai_harness.shell._events import CommandFinishedEvent
from pydantic_ai_harness.shell._limits import LIMIT_FUNCTION
from pydantic_ai_harness.shell._policy import run_model_command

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

LOST = 'its process is gone without leaving an exit code (killed, or the workspace restarted)'
"""How a job is described once `Job.alive` finds none of its processes left while its status says it is running."""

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
while [ -z "$__harness_stopped" ] && [ ! -e "$dir/launch.ready" ]; do
  kill -0 "$5" 2> /dev/null || [ -e "$dir/launch.ready" ] || __harness_stopped=1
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
for `launch.ready` first) never starts it and publishes `143` instead. A launcher that dies
before `launch.ready` (a cancelled or timed-out launch) counts as a stop too, so the wrapper
never waits for it forever.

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

_IDENTITY_FUNCTION = """identity() {
  if { read -r boot < /proc/sys/kernel/random/boot_id && read -r stat < "/proc/$1/stat"; } 2> /dev/null; then
    stat=${stat##*) }
    set -- "$1" $stat
    echo "$1 $boot ${21}"
  elif start=$(LC_ALL=C TZ=UTC0 ps -o lstart= -p "$1" 2> /dev/null) && [ -n "$start" ]; then
    echo "$1 $start"
  fi
}"""
"""Print what tells process `$1` apart from any later process given the same PID, or nothing when it is gone.

That is its start time: from `/proc` with the boot ID, in clock ticks since boot (field 22 of `stat`, read after
the command name, which can hold spaces), else from `ps`, to the second, in a fixed locale and time zone so a
command's `env` can't change how it is written. A workspace with neither prints nothing at launch, and its jobs
are then only checked for having any process left.
"""

_ALIVE_SCRIPT = f"""{_IDENTITY_FUNCTION}
IFS= read -r recorded 2> /dev/null < "$3"
if [ -z "$recorded" ]; then
  kill -s 0 -- "$2" 2> /dev/null
elif [ "$(identity "$1")" = "$recorded" ]; then
  true
else
  case $2 in -*) [ -z "$(identity "${{2#-}}")" ] && kill -s 0 -- "$2" 2> /dev/null ;; *) false ;; esac
fi && echo alive || echo gone
"""
"""Print whether the job with wrapper `$1`, signal target `$2` and identity file `$3` still has a process of its own.

It does while its wrapper is the process the launcher recorded, or, once the wrapper is gone, while its process
group has members and no leader: a group ID is not given to a new group while a member of the old one is left, so a
group that outlived its leader is still the job's. A group whose ID now names a leader that is not the wrapper
belongs to someone else. Without a recorded identity, any process answering signal `0` counts.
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
_LAUNCHER = f"""{_IDENTITY_FUNCTION}
missing=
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
identity "$pid" > "$dir/identity"
: > "$dir/launch.ready"
echo "$pid $group" > "$dir/handle"
echo "$pid $group"
"""
"""Start the wrapper detached and print `<pid> <process group or ->`, also kept in the job's `handle` file.

The command is the launcher's argument `$1` rather than quoted into the script, so it reaches the
wrapper as itself: quoting turns each `'` into `'"'"'`, and a command full of them could pass the
operating system's limit on the size of one argument (128 KiB on Linux).

It first checks for `_REQUIRED_TOOLS` with the shell's `command -v` builtin, which costs no extra
process, and prints the missing ones and exits `_MISSING_TOOLS` instead of launching.

An exclusive launch exits 125 when it cannot create the job directory, after printing `_CLAIMED` when the
directory exists already.

Before returning, the launcher waits for the wrapper to publish its status after `setsid`
has detached it: some workspaces kill the launching process group as soon as it exits.
While the wrapper waits for `launch.ready`, so is certainly running, the launcher records
its identity (see `_IDENTITY_FUNCTION`), which `Job.alive` checks before trusting the PID.
The workspace run is bounded by `CONTROL_TIMEOUT`. `sleep 1` stands in where `sleep`
takes only whole seconds.

Without `setsid`, the job stays in the launcher's process group, which is only the job's to
signal when the workspace started the launcher as a group leader (the local workspace starts
every command in a new session). Otherwise it is reported as `-` and only the wrapper's PID is
signalled, which does not stop the command.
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
    ) -> Job:
        directory = workspace.paths.join(base, job_id or uuid.uuid4().hex)
        launcher = cls._launcher(
            workspace,
            directory,
            cwd,
            exclusive=job_id is not None,
            combined=combined,
            file_limit=file_limit,
            log_limit=log_limit,
        )
        result = await run_model_command(workspace, launcher, command, env=env, timeout=CONTROL_TIMEOUT)
        if result.exit_code == _MISSING_TOOLS:
            # Without these the launcher would wait out `CONTROL_TIMEOUT` for a status that is never
            # published, or a log read would fail looking like the command's own output.
            needed = ' and '.join(f'`{tool}`' for tool in _REQUIRED_TOOLS)
            lacking = ' and '.join(f'`{tool}`' for tool in result.stdout.split())
            raise WorkspaceError(f'Shell needs {needed} on PATH in the workspace; this image lacks {lacking}.')
        if job_id is not None and result.stdout.split() == [_CLAIMED]:
            # An existing claim can be an in-flight launch, a lost reply, or a cleanup that failed partway. Never
            # spawn a second process in any case.
            return await cls._attach_claimed(workspace, directory, combined=combined)
        fields = result.stdout.split()
        if result.exit_code != 0 or len(fields) != 2 or not fields[0].isdigit():
            detail = result.stderr.strip() or f'launcher output {result.stdout.strip()!r}'
            raise ModelRetry(f'Shell supervisor exited with {result.exit_code}: {detail}')
        pgid = int(fields[1]) if fields[1].isdigit() else None
        return cls(workspace=workspace, directory=directory, pid=int(fields[0]), pgid=pgid, combined=combined)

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
            )
        script = cls._launch_script(
            directory, cwd, exclusive=exclusive, combined=combined, file_limit=file_limit, log_limit=log_limit
        )
        return lambda cmd: ['sh', '-c', script, 'sh', cmd]

    @staticmethod
    def _launch_script(
        directory: str, cwd: str, *, exclusive: bool, combined: bool, file_limit: int | None, log_limit: int | None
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
                return existing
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

    async def status_text(self) -> str | None:
        """`status.json` as the wrapper published it, or `None` before the first publication."""
        if self._final_status is not None:
            return self._final_status
        text = await _read_status_text(self.workspace, self.status_path)
        if text is None:
            return None
        # A published exit code never changes; reuse it during drain and final rendering.
        if _parse_exit_code(text) is not None:
            self._final_status = text
        return text

    async def status(self) -> tuple[bool, int | None]:
        """`(running, exit_code)`; a job whose status is not yet published counts as running."""
        exit_code = _parse_exit_code(await self.status_text())
        if exit_code is None:
            return True, None
        return False, exit_code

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

    async def alive(self) -> bool:
        """Whether a process the job launched is left, so its PID and process group are still its own to signal.

        `status.json` alone can't tell: a wrapper killed with its group, or by a workspace restart, never
        publishes an exit code, and after a restart its PID and group ID can belong to an unrelated process.
        See `_ALIVE_SCRIPT`. Not checked on a `'windows'` workspace, whose jobs always count as alive.
        """
        if self.workspace.platform == 'windows':
            return True
        result = await self.workspace.run(
            [
                'sh',
                '-c',
                _ALIVE_SCRIPT,
                'alive',
                str(self.pid),
                self._target,
                self.workspace.paths.join(self.directory, 'identity'),
            ],
            timeout=CONTROL_TIMEOUT,
        )
        answer = result.stdout.strip()
        if result.exit_code != 0 or answer not in ('alive', 'gone'):
            raise WorkspaceError(result.stderr.strip() or f'Unable to check whether job {self.pid} is running.')
        return answer == 'alive'

    async def lost(self) -> bool:
        """Whether the job's processes are gone without publishing an exit code."""
        if not (await self.status())[0]:
            return False
        # The wrapper publishes its exit code before it exits, so only a status read after finding it gone is final.
        return not await self.alive() and (await self.status())[0]

    async def kill(self) -> bool:
        """Stop the job's process group: `SIGTERM`, then `SIGKILL` if it is still running after the grace period.

        Returns `False`, signalling nothing, when no process of the job is left (see `alive`).
        """
        if self.workspace.platform == 'windows':
            await self._kill_tree()
            return True
        if not await self.alive():
            return False
        await self._signal('TERM')
        if self.pgid is None:
            return True
        # The wrapper's status says nothing about children left in its process group.
        # When it is already finished, avoid waiting a grace period for zombie members.
        if not (await self.status())[0]:
            if await self._signal('0'):
                await self._signal('KILL')
            return True
        # The grace period is counted in the time slept, not read from a clock, so a durable engine that
        # records each signal replays the same ones (as `run_persistent_command`'s foreground wait).
        interval = POLL_MIN
        waited = 0.0
        while waited < _KILL_GRACE_PERIOD:
            if not await self._signal('0'):
                return True
            await anyio.sleep(interval)
            waited += interval
            interval = min(interval * 2, POLL_MAX)
        await self._signal('KILL')
        return True

    @property
    def _target(self) -> str:
        """What `kill` is given: the process group, or the wrapper's PID when the group isn't the job's."""
        return f'-{self.pgid}' if self.pgid is not None else str(self.pid)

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
        result = await self.workspace.run(
            ['sh', '-c', _SIGNAL_SCRIPT, 'kill', name, self._target, self.workspace.paths.join(self.directory, 'stop')],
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


CommandState = Literal['running', 'finished', 'lost', 'unknown']
"""Observed lifecycle state of a detached shell job."""

_StatusRead = Literal['finished', 'pending', 'missing', 'error']


@dataclass(frozen=True, kw_only=True)
class CommandStatus:
    """Structured observation of one detached shell job."""

    state: CommandState
    exit_code: int | None = None


@dataclass(kw_only=True)
class CommandHandle:
    """Observe one detached shell job's status without scanning the workspace or parsing tool prose."""

    workspace: Workspace
    status_path: str
    _directory: str = field(init=False, repr=False, compare=False)
    _pid: int | None = field(default=None, init=False, repr=False, compare=False)
    _pgid: int | None = field(default=None, init=False, repr=False, compare=False)
    _identity: str | None = field(default=None, init=False, repr=False, compare=False)
    _identity_loaded: bool = field(default=False, init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        self.status_path = self.workspace.paths.normpath(self.status_path)
        self._directory = self.workspace.paths.dirname(self.status_path)

    @classmethod
    def from_event(cls, workspace: Workspace, event: CommandFinishedEvent) -> CommandHandle:
        """Build an observation handle for the detached job named by `event` in `workspace`."""
        return cls(workspace=workspace, status_path=event.status_path)

    @property
    def directory(self) -> str:
        """The job's directory inside `workspace`."""
        return self._directory

    @property
    def job_id(self) -> str:
        """The job's directory identifier inside `workspace`."""
        return self.workspace.paths.basename(self._directory)

    @property
    def key(self) -> tuple[WorkspaceRef, str] | None:
        """Stable deduplication key `(workspace.ref, directory)`, or `None` when the workspace has no ref."""
        if (ref := self.workspace.ref) is None:
            return None
        return ref, self._directory

    async def status(self, *, timeout: float = CONTROL_TIMEOUT) -> CommandStatus:
        """Probe the job and return `running`, `finished`, `lost`, or `unknown`.

        A failed or timed-out probe returns `state='unknown'` rather than reporting a finished or lost job.
        """
        result = CommandStatus(state='unknown')
        with anyio.move_on_after(timeout):
            result = await self._probe(timeout=timeout)
        return result

    async def _probe(self, *, timeout: float) -> CommandStatus:
        exit_code, read_state = await self._read_exit_code()
        if read_state == 'finished':
            return CommandStatus(state='finished', exit_code=exit_code)
        if read_state == 'error':
            return CommandStatus(state='unknown')

        attached = await self._ensure_handle()
        if attached == 'error':
            return CommandStatus(state='unknown')
        if attached == 'missing':
            if read_state == 'missing':
                return CommandStatus(state='lost')
            exit_code, recheck = await self._read_exit_code()
            if recheck == 'finished':
                return CommandStatus(state='finished', exit_code=exit_code)
            return CommandStatus(state='unknown')

        assert self._pid is not None
        try:
            if await _probe_alive(
                self.workspace,
                self._directory,
                pid=self._pid,
                pgid=self._pgid,
                identity=self._identity,
                timeout=timeout,
            ):
                return CommandStatus(state='running')
        except (WorkspaceError, OSError):
            return CommandStatus(state='unknown')

        # The wrapper publishes its exit code before exiting, so re-read `status.json` to resolve completion races.
        exit_code, recheck = await self._read_exit_code()
        if recheck == 'finished':
            return CommandStatus(state='finished', exit_code=exit_code)
        if recheck == 'error':
            return CommandStatus(state='unknown')
        return CommandStatus(state='lost')

    async def _read_exit_code(self) -> tuple[int | None, _StatusRead]:
        try:
            text = await _read_status_text(self.workspace, self.status_path)
        except (WorkspaceError, OSError):
            return None, 'error'
        if text is None:
            return None, 'missing'
        if (exit_code := _parse_exit_code(text)) is not None:
            return exit_code, 'finished'
        return None, 'pending'

    async def _ensure_handle(self) -> Literal['ready', 'missing', 'error']:
        if self._pid is None:
            attached = await self._attach_handle()
            if attached != 'ready':
                return attached
        if not self._identity_loaded:
            return await self._load_identity()
        return 'ready'

    async def _attach_handle(self) -> Literal['ready', 'missing', 'error']:
        try:
            handle_path = self.workspace.paths.join(self._directory, 'handle')
            fields = (await self.workspace.read_bytes(handle_path)).decode(errors='replace').split()
        except FileNotFoundError:
            return 'missing'
        except (WorkspaceError, OSError):
            return 'error'
        if len(fields) != 2 or not (fields[0].isascii() and fields[0].isdigit()):
            return 'error'
        self._pid = int(fields[0])
        self._pgid = int(fields[1]) if (fields[1].isascii() and fields[1].isdigit()) else None
        return 'ready'

    async def _load_identity(self) -> Literal['ready', 'error']:
        name = 'wrapper.started' if self.workspace.platform == 'windows' else 'identity'
        try:
            raw = (await self.workspace.read_bytes(self.workspace.paths.join(self._directory, name))).decode(
                'utf-8', errors='replace'
            )
        except FileNotFoundError:
            self._identity_loaded = True
            return 'ready'
        except (WorkspaceError, OSError):
            return 'error'
        if self.workspace.platform == 'windows':
            value = raw.strip()
            if not value or not (value.isascii() and value.isdigit()):
                return 'error'
            self._identity = value
        else:
            self._identity = raw.rstrip('\r\n') or None
        self._identity_loaded = True
        return 'ready'


async def _probe_alive(
    workspace: Workspace,
    directory: str,
    *,
    pid: int,
    pgid: int | None,
    identity: str | None,
    timeout: float,
) -> bool:
    """Whether a process launched by the job in `directory` is still present."""
    if workspace.platform == 'windows':
        result = await workspace.run(
            _powershell.alive_script(directory, pid=pid, started=identity or ''),
            shell=True,
            timeout=timeout,
        )
    else:
        target = f'-{pgid}' if pgid is not None else str(pid)
        result = await workspace.run(
            [
                'sh',
                '-c',
                _ALIVE_SCRIPT,
                'alive',
                str(pid),
                target,
                workspace.paths.join(directory, 'identity'),
                identity or '',
            ],
            timeout=timeout,
        )
    answer = result.stdout.strip()
    if result.exit_code != 0 or answer not in ('alive', 'gone'):
        raise WorkspaceError(result.stderr.strip() or f'Unable to check whether job {pid} is running.')
    return answer == 'alive'


async def _read_status_text(workspace: Workspace, status_path: str) -> str | None:
    """Read `status_path`, returning `None` when absent and retrying Windows sharing violations."""
    attempts = 1
    while True:
        try:
            return (await workspace.read_bytes(status_path)).decode('utf-8', errors='replace')
        except FileNotFoundError:
            return None
        # Before `PermissionError`: a `WorkspaceError` subclassing it is a backend failure, not a sharing violation.
        except WorkspaceError:
            raise
        except PermissionError:
            if workspace.platform != 'windows' or attempts == _STATUS_READ_ATTEMPTS:
                raise
        attempts += 1
        await anyio.sleep(_STATUS_READ_DELAY)


def _parse_exit_code(text: str | None) -> int | None:
    """The integer `exit_code` published in `text`, or `None` while pending or malformed."""
    if text is None:
        return None
    try:
        exit_code = json.loads(text)['exit_code']
    except (ValueError, KeyError, TypeError):
        return None
    if isinstance(exit_code, bool) or not isinstance(exit_code, int):
        return None
    return exit_code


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
