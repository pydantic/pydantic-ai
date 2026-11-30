"""Shell toolset -- gives agents the ability to run commands inside the run's workspace."""

from __future__ import annotations

import fnmatch
import hashlib
import os
import posixpath
import re
import shlex
import uuid
import weakref
from collections.abc import Awaitable, Callable, Mapping, Sequence
from dataclasses import replace
from datetime import timedelta
from pathlib import Path
from typing import Any, NoReturn

import anyio

from pydantic_ai import RunContext
from pydantic_ai.exceptions import ModelRetry, ToolFailed
from pydantic_ai.tools import AgentDepsT
from pydantic_ai.toolsets import AbstractToolset, FunctionToolset, ToolsetTool
from pydantic_ai.workspaces import CommandResult, Workspace, WorkspaceError, WorkspaceTimeoutError
from pydantic_ai_harness._output import truncate_tail
from pydantic_ai_harness._warn import SET_WORKING_DIR_ON_THE_WORKSPACE, warn_argument_ignored
from pydantic_ai_harness._workspace import metadata_dir, require_workspace, supports_commands
from pydantic_ai_harness.shell._jobs import CONTROL_TIMEOUT, Job, past_secrets, secret_spans
from pydantic_ai_harness.shell._limits import (
    file_limit_status,
    limited_script,
    validate_byte_limit,
    validate_file_limit,
)
from pydantic_ai_harness.shell._persistent import MAX_FOREGROUND_WAIT, CommandMode, run_persistent_command
from pydantic_ai_harness.shell._policy import is_interactive_command, recoverable, run_model_command

RUN_SCOPED_TOOL_NAMES: tuple[str, ...] = ('run_command', 'start_command', 'check_command', 'stop_command')
"""The default tools. Background commands keep running until they exit, `stop_command` stops them, or the workspace ends."""

PERSISTENT_TOOL_NAME = 'shell'
"""The opt-in tool whose commands return handles to their log and status files."""

SHELL_TOOL_NAMES: tuple[str, ...] = (*RUN_SCOPED_TOOL_NAMES, PERSISTENT_TOOL_NAME)
"""Every tool `Shell` can register, in registration order."""

_OUTPUT_BYTES_PER_CHAR = 4
"""UTF-8 bytes per character at most: reading `4 * max_output_chars` bytes of a log keeps every character the cap keeps."""


_COMMAND_ID = re.compile(r'[0-9a-f]{32}')
"""A background command's ID: the name of its job directory."""

# The `persist_cwd` wrapper around a `run_command` command. `_command_script` sets `__harness_state` (the saved
# directory's file), `__harness_staged` (a name unique to this call, for files the wrapper writes),
# `__harness_wd` (the working directory), `__harness_marker`, `__harness_lost` and `__harness_cmd` (the command) first.
# The command runs in its own `/bin/sh` process, as it would without `persist_cwd`: it parses on its own, has its own
# `$$`, and can't reach the wrapper's variables or functions. A call starts no other process unless the directory
# changed, so on a local workspace the wrapper costs about one `sh` start. The command can still write any file the
# wrapper does, so these files are kept straight for ordinary commands, but the wrapper never writes outside them.
_PERSIST_CWD_RUN = ' '.join(
    (
        # The child's stderr arrives on fd 3, so the parent shell's own report of a child killed by a signal can be
        # dropped. `cd` keeps the parent's logical path, `OLDPWD` is restored for `cd -` (bash clears it), and the
        # names the save uses are readonly, so the command can't point the write elsewhere. The leading space keeps a
        # command starting with `-` from being read as an `eval` option. `$PWD` is written to `$2` only when the
        # command moved, so an ordinary call writes no file.
        'exec 2>&3 3>&-; cd -- "$4" 2>/dev/null; __harness_cmd=$1 __harness_out=$2 OLDPWD=$3 __harness_start=${PWD-};',
        'shift 4; readonly __harness_out __harness_start; eval " $__harness_cmd";',
        '__harness_ec=$?; [ "${PWD-}" = "$__harness_start" ] || { command printf %s "$PWD" >"$__harness_out" ||',
        '{ command -p mkdir -p -- "${__harness_out%/*}" && command printf %s "$PWD" >"$__harness_out"; }; } 2>/dev/null;',
        'exit $__harness_ec',
    )
)
"""The script the command's own `sh` runs: the command, then its final directory if it moved."""

_PERSIST_CWD = '\n'.join(
    (
        # Reads a saved path with the `read` builtin. The file has no trailing newline, so `read` succeeds only for a
        # path with a newline in it, which needs `cat`.
        '__harness_read() { __harness_cwd=; if IFS= read -r __harness_cwd <"$1" 2>/dev/null',
        'then __harness_cwd=$(command -p cat -- "$1" 2>/dev/null; printf x); __harness_cwd=${__harness_cwd%x}; fi; }',
        # Saves `$__harness_cwd` as the run's directory with `ln`, which never replaces a file a parallel call saved.
        '__harness_put() { { printf %s "$__harness_cwd" >"$__harness_staged" ||',
        '{ command -p mkdir -p -- "${__harness_state%/*}" && printf %s "$__harness_cwd" >"$__harness_staged"; }; } 2>/dev/null &&',
        'command -p ln -- "$__harness_staged" "$__harness_state" 2>/dev/null; __harness_ok=$?',
        'command -p rm -f -- "$__harness_staged" 2>/dev/null; return $__harness_ok; }',
        # A saved directory that is gone, or a state entry that isn't a file holding an absolute path, is removed
        # and reported as `removed` instead of running the command.
        'if test -e "$__harness_state"; then',
        '__harness_cwd=; test -f "$__harness_state" && __harness_read "$__harness_state"',
        'case $__harness_cwd in /*) test -d "$__harness_cwd" ;; *) false ;; esac ||',
        '{ command -p rm -f -- "$__harness_state" 2>/dev/null; printf %s "${__harness_marker}removed"; exit 1; }',
        # No saved directory yet: save the working directory. If this toolset saved one before, the file was
        # lost; that is reported only when saving works, so a workspace that can't save runs on.
        'else __harness_cwd=$__harness_wd',
        '__harness_put && $__harness_lost && { printf %s "${__harness_marker}lost"; exit 1; }',
        'fi; cd "$__harness_cwd" || exit',
        f'exec 3>&2; {{ /bin/sh -c \'{_PERSIST_CWD_RUN}\' sh "$__harness_cmd" "$__harness_staged" "${{OLDPWD-}}" "$PWD"; }} 2>/dev/null',
        '__harness_ec=$?; exec 3>&-',
        # Save the new directory only on a final status of `0`, after any `EXIT` trap ran, and only if it is still a
        # directory. A state entry that is a directory is left alone, so `mv` never writes into it.
        'if test -f "$__harness_staged"; then',
        'if [ "$__harness_ec" -eq 0 ]; then __harness_read "$__harness_staged"',
        'case $__harness_cwd in /*) test -d "$__harness_cwd" && ! test -d "$__harness_state" &&',
        'command -p mv -f -- "$__harness_staged" "$__harness_state" 2>/dev/null ;; esac; fi',
        'test -e "$__harness_staged" && command -p rm -f -- "$__harness_staged" 2>/dev/null',
        # The command stayed put but removed the state folder (`git clean -fdx`): save the directory again.
        'elif ! test -e "$__harness_state" && test -d "$__harness_cwd"; then __harness_put; fi',
        'exit $__harness_ec',
    )
)
"""The `persist_cwd` script: start in the saved directory, run the command, save its final directory on exit `0`."""

_POSIX_JOB_HINT = '(e.g.\n`tail` in a later shell call) and stop the process with `kill` and the\nreturned PID.'
"""How the `shell` description says to read a job's log and stop it; on a `'windows'` workspace it is replaced."""

_WINDOWS_JOB_HINT = (
    '(e.g.\n`Get-Content -Tail` in a later shell call) and stop the process tree with the\n'
    'stop command the result names. Commands run in PowerShell, not `sh`.'
)
"""`_POSIX_JOB_HINT` for a `'windows'` workspace."""


class ShellToolset(FunctionToolset[AgentDepsT]):
    """Gives an agent the ability to execute shell commands in the run's workspace.

    Supports synchronous execution (run_command) and background processes
    (start_command / check_command / stop_command). Output is truncated to fit
    model context and labelled with stdout/stderr/exit code. The opt-in `shell`
    tool instead returns handles to its commands' output and exit status. Every
    command, file, and signal goes through `ctx.workspace`.

    Background commands are not tied to the run: a later run on the same
    workspace can check or stop them by ID.

    Optionally tracks the working directory across calls so `cd` persists.
    """

    def __init__(
        self,
        *,
        allowed_commands: Sequence[str],
        denied_commands: Sequence[str],
        denied_operators: Sequence[str],
        default_timeout: float,
        max_output_chars: int,
        persist_cwd: bool,
        allow_interactive: bool,
        max_file_bytes: int | None = None,
        max_log_bytes: int | None = None,
        env: Mapping[str, str] | None = None,
        denied_env_patterns: Sequence[str] = (),
        secret_env: Mapping[str, str] | None = None,
        tools: Sequence[str] = RUN_SCOPED_TOOL_NAMES,
        cwd: Path | None = None,
        id: str | None = None,
    ) -> None:
        super().__init__(id=id)
        if cwd is not None:
            warn_argument_ignored('ShellToolset', 'cwd', SET_WORKING_DIR_ON_THE_WORKSPACE, stacklevel=3)
        # Names this instance's saved directory when the run context has no run ID.
        self._instance_key = uuid.uuid4().hex
        # The run whose directory this instance last saved, to tell a lost state file from a fresh run.
        self._saved_cwd_run: str | None = None
        self._allowed_commands = list(allowed_commands)
        self._denied_commands = list(denied_commands)
        self._denied_operators = list(denied_operators)
        self._default_timeout = default_timeout
        self._max_output_chars = max_output_chars
        validate_file_limit(max_file_bytes, persistent=PERSISTENT_TOOL_NAME in tools)
        if max_file_bytes is not None and persist_cwd:
            raise ValueError(
                'max_file_bytes is not supported with persist_cwd; cwd capture writes a file in the child.'
            )
        self._max_file_bytes = max_file_bytes
        validate_byte_limit('max_log_bytes', max_log_bytes)
        self._max_log_bytes = max_log_bytes
        self._persist_cwd = persist_cwd
        self._allow_interactive = allow_interactive
        self._env = dict(env) if env is not None else None
        self._denied_env_patterns = list(denied_env_patterns)
        self._secret_env = dict(secret_env) if secret_env is not None else None
        secrets = {name: value for name, value in (secret_env or {}).items() if value}
        self._secret_values = list(secrets.values())
        self._secret_masks = [f'[REDACTED:{name}]' for name in secrets]
        self._secret_bytes = [value.encode() for value in self._secret_values]
        self._tools = tuple(tools)
        # Each workspace's job directory, looked up on its first command; weak, so no finished run's workspace is kept.
        self._jobs_dirs: weakref.WeakKeyDictionary[Workspace, str] = weakref.WeakKeyDictionary()

        self._check_tool_options()
        self._register_tools()

    def _register_tools(self) -> None:
        command_metadata = {'code_arg_name': 'command', 'code_arg_language': 'shell'}
        registrations: dict[str, Callable[..., Awaitable[str]]] = {
            'run_command': self.run_command,
            'start_command': self.start_command,
            'check_command': self.check_command,
            'stop_command': self.stop_command,
            PERSISTENT_TOOL_NAME: self.shell,
        }
        for name in SHELL_TOOL_NAMES:
            if name in self._tools:
                metadata: dict[str, Any] = (
                    command_metadata.copy() if name in ('run_command', 'start_command', PERSISTENT_TOOL_NAME) else {}
                )
                if name in ('run_command', PERSISTENT_TOOL_NAME):
                    metadata['temporal'] = {'start_to_close_timeout': timedelta(seconds=MAX_FOREGROUND_WAIT + 30)}
                self.add_function(registrations[name], name=name, metadata=metadata or None)

    def _check_tool_options(self) -> None:
        if self._allowed_commands and self._denied_commands:
            raise ValueError('Specify allowed_commands or denied_commands, not both.')
        if self._max_output_chars <= 0:
            raise ValueError('max_output_chars must be a positive integer.')
        if unknown := sorted(set(self._tools) - set(SHELL_TOOL_NAMES)):
            raise ValueError(f'Unknown shell tools: {", ".join(unknown)}. Available: {", ".join(SHELL_TOOL_NAMES)}.')
        if PERSISTENT_TOOL_NAME in self._tools and not 0 < self._default_timeout <= MAX_FOREGROUND_WAIT:
            raise ValueError(
                f'default_timeout must be greater than zero and at most {MAX_FOREGROUND_WAIT:g} seconds '
                'for the shell tool.'
            )

    async def for_run(self, ctx: RunContext[AgentDepsT]) -> AbstractToolset[AgentDepsT]:
        """Return a fresh instance per run when `persist_cwd` tracks a cwd, so each run has its own.

        `get_toolset` builds one shared instance at agent construction (see
        `AbstractToolset.for_run`, which defaults to returning `self`). Which run last
        saved a directory is per-run state, so without a copy two concurrent runs would
        mistake each other's saves. Without `persist_cwd` there is no per-run state and every run
        shares this instance, which durable execution requires of the toolset it registered.
        """
        if not self._persist_cwd:
            return self
        return ShellToolset(
            allowed_commands=self._allowed_commands,
            denied_commands=self._denied_commands,
            denied_operators=self._denied_operators,
            default_timeout=self._default_timeout,
            max_output_chars=self._max_output_chars,
            max_file_bytes=self._max_file_bytes,
            max_log_bytes=self._max_log_bytes,
            persist_cwd=self._persist_cwd,
            allow_interactive=self._allow_interactive,
            env=self._env,
            denied_env_patterns=self._denied_env_patterns,
            secret_env=self._secret_env,
            tools=self._tools,
            id=self.id,
        )

    async def get_tools(self, ctx: RunContext[AgentDepsT]) -> dict[str, ToolsetTool[AgentDepsT]]:
        """Offer no tools when the workspace cannot execute commands; fail a run with no workspace."""
        if not ctx.workspace.attached:
            require_workspace(ctx.workspace, 'ShellToolset', ctx.messages)
        if not supports_commands(ctx.workspace):
            return {}
        tools = await super().get_tools(ctx)
        if ctx.workspace.platform == 'windows':
            # `run_command` and `persist_cwd` wrap a command in `sh` (`cd ... || exit`, `pwd`).
            tools.pop('run_command', None)
            if (shell := tools.get('shell')) is not None and shell.tool_def.description is not None:
                description = shell.tool_def.description.replace(_POSIX_JOB_HINT, _WINDOWS_JOB_HINT)
                tools['shell'] = replace(shell, tool_def=replace(shell.tool_def, description=description))
        return tools

    async def call_tool(
        self,
        name: str,
        tool_args: dict[str, Any],
        ctx: RunContext[AgentDepsT],
        tool: ToolsetTool[AgentDepsT],
    ) -> Any:
        """Mask `secret_env` values and enforce the model-visible output cap at the tool dispatch seam.

        Tools place control metadata (status, exit code, `start_command`'s ID
        line) at the end of their responses, so keeping the tail preserves it
        without any per-tool cases here. Only `str` results, `ModelRetry` and
        `ToolFailed` messages are masked and capped; a future tool returning rich
        content (e.g. `ToolReturn`) needs this seam extended.
        """
        try:
            result = await super().call_tool(name, tool_args, ctx, tool)
        except (ModelRetry, ToolFailed) as exc:
            if (masked := self._redact(exc.message)) == exc.message:
                raise
            raise type(exc)(masked) from None
        if not isinstance(result, str):
            return result
        if self._secret_values:
            result = self._redact_tail(result)
        return truncate_tail(result, self._max_output_chars)

    def _redact_tail(self, text: str) -> str:
        """`text` masked, or as much of its end as the output cap needs, so masking a large output costs little.

        The end starts after any secret it would split. It grows while masking leaves it no longer than the cap,
        as a run of overlapping secrets masks to one span, so the cap still sees all it would keep.
        """
        window = (self._max_output_chars + 1) * max(map(len, self._secret_values))
        while True:
            start = past_secrets(text, max(0, len(text) - window), self._secret_values)
            masked = self._redact(text[start:])
            if not start or len(masked) > self._max_output_chars:
                return masked
            window *= 2

    def _redact(self, text: str) -> str:
        """`text` with every occurrence of a secret masked; overlapping occurrences form one masked span.

        Spans are found in the original text, so masking one secret cannot leave part of another that overlaps it.
        At a shared start, the longest span names the mask.
        """
        parts: list[str] = []
        end = 0
        for start, negative_length, number in secret_spans(text, self._secret_values):
            if start >= end:
                parts += [text[end:start], self._secret_masks[number]]
            end = max(end, start - negative_length)
        return ''.join(parts) + text[end:]

    def _resolve_env(self) -> dict[str, str] | None:
        """The variables handed to the workspace for each command, on top of its own environment.

        The workspace decides the base environment.
        `None` adds nothing. An explicit `env` is added, minus names that match
        `denied_env_patterns` (glob, via `fnmatch`), then `secret_env`, which the patterns do not filter.
        """
        if self._env is None and self._secret_env is None:
            return None
        return {
            name: value
            for name, value in (self._env or {}).items()
            if not any(fnmatch.fnmatchcase(name, pattern) for pattern in self._denied_env_patterns)
        } | (self._secret_env or {})

    async def _cwd_for(self, ctx: RunContext[AgentDepsT]) -> str:
        """The absolute workspace directory the next `start_command` command starts in."""
        if not self._persist_cwd:
            return await ctx.workspace.working_dir()
        state = await self._cwd_state_path(ctx)
        try:
            recorded = (await ctx.workspace.read_bytes(state)).decode('utf-8')
        except FileNotFoundError:
            if self._saved_cwd_run == self._run_key(ctx):
                self._lost_cwd()
            return await ctx.workspace.working_dir()
        except UnicodeDecodeError:
            # `run_command` can `cd` into a non-UTF-8 path, which a background command can't be given.
            recorded = ''
        try:
            entry = await ctx.workspace.stat(recorded) if posixpath.isabs(recorded) else None
        except (FileNotFoundError, NotADirectoryError):
            entry = None
        if entry is None or not entry.is_dir:
            await ctx.workspace.remove(state)
            await self._removed_cwd(ctx)
        return recorded

    def _lost_cwd(self) -> NoReturn:
        self._saved_cwd_run = None
        raise ModelRetry('The saved working directory was lost; now in the workspace working directory.')

    async def _removed_cwd(self, ctx: RunContext[AgentDepsT]) -> NoReturn:
        # Remote shells may report a missing cwd as an exit code; tell the model to retry elsewhere.
        self._saved_cwd_run = None
        raise ModelRetry(f'The previous directory was removed; now in {await ctx.workspace.working_dir()}.')

    def _run_key(self, ctx: RunContext[AgentDepsT]) -> str:
        return self._instance_key if ctx.run_id is None else ctx.run_id

    async def _cwd_state_path(self, ctx: RunContext[AgentDepsT]) -> str:
        # A run ID can contain path separators; hash it rather than letting it choose a filename.
        run_key = hashlib.sha256(self._run_key(ctx).encode('utf-8')).hexdigest()
        return ctx.workspace.paths.join(await self._jobs_base(ctx), 'run-state', run_key)

    async def _staged_cwd_path(self, ctx: RunContext[AgentDepsT], marker: str) -> str:
        return f'{await self._cwd_state_path(ctx)}.{marker}'

    async def _remove_staged_cwd(self, ctx: RunContext[AgentDepsT], marker: str) -> None:
        """Remove the directory a stopped `run_command` staged: a timeout or cancellation can stop the wrapper first."""
        if not self._persist_cwd:
            return
        with anyio.move_on_after(CONTROL_TIMEOUT, shield=True):
            try:
                await ctx.workspace.remove(await self._staged_cwd_path(ctx, marker))
            except FileNotFoundError:
                pass

    async def _apply_persist_cwd_result(self, ctx: RunContext[AgentDepsT], result: CommandResult, marker: str) -> None:
        """Turn the wrapper's `removed` or `lost` report into a retry, or note that this run saved a directory."""
        if not self._persist_cwd:
            return
        # The marker is random per call and the command never ran, so stray output (an SSH banner, a profile) is fine.
        reported = result.exit_code == 1
        if reported and result.stdout.endswith(f'{marker}removed'):
            await self._removed_cwd(ctx)
        if reported and result.stdout.endswith(f'{marker}lost'):
            self._lost_cwd()
        if result.exit_code == 0:
            self._saved_cwd_run = self._run_key(ctx)

    async def clear_run_cwd(self, ctx: RunContext[AgentDepsT]) -> None:
        """Remove the run's saved directory once its agent run ends."""
        self._saved_cwd_run = None
        try:
            await ctx.workspace.remove(await self._cwd_state_path(ctx))
        except FileNotFoundError:
            pass

    async def _jobs_base(self, ctx: RunContext[AgentDepsT]) -> str:
        """The workspace directory holding job and capture files, looked up once per workspace."""
        if (jobs_dir := self._jobs_dirs.get(ctx.workspace)) is None:
            jobs_dir = self._jobs_dirs[ctx.workspace] = await metadata_dir(ctx.workspace, 'shell', temp_fallback=True)
        return jobs_dir

    async def _job(self, ctx: RunContext[AgentDepsT], command_id: str) -> Job | None:
        """The background command `command_id` names in the workspace, started by this run or an earlier one."""
        if not _COMMAND_ID.fullmatch(command_id):
            return None
        directory = ctx.workspace.paths.join(await self._jobs_base(ctx), command_id)
        return await Job.attach(ctx.workspace, directory, combined=False)

    def _first_denied_operator(self, command: str) -> str | None:
        """Return the first denied operator found in command, or None."""
        return next((op for op in self._denied_operators if op in command), None)

    def _check_command(self, command: str) -> None:
        """Validate command against allow/deny lists.

        These checks are best-effort and are not a security boundary -- a
        sufficiently motivated agent can bypass them. Use OS-level isolation
        (containers, sandboxes) for hard enforcement.

        Rejecting a command the OS could not accept belongs here rather than in
        `recoverable`: a spawn reports a NUL byte or an unencodable character as
        the same `ValueError` whether it came from `command`, the working
        directory, or a configured `env`, and only the first of those is the
        model's to fix.
        """
        if '\x00' in command:
            raise ModelRetry('The command contains a NUL byte, which cannot be passed to a process.')
        try:
            # `os.fsencode`, not `str.encode`: the spawn encodes with the
            # filesystem encoding and `surrogateescape`, which accepts the
            # \udc80-\udcff range as the raw bytes it round-trips from. Encoding
            # as plain UTF-8 here would reject commands the OS runs happily.
            os.fsencode(command)
        except UnicodeEncodeError as exc:
            raise ModelRetry(
                'The command contains characters that cannot be encoded for the operating system.'
            ) from exc

        if not self._allow_interactive and is_interactive_command(command):
            raise PermissionError(f'Interactive commands are not allowed. Command: {command!r}')

        matched_op = self._first_denied_operator(command)
        if matched_op:
            raise PermissionError(f'Shell operator {matched_op!r} is not allowed.')

        try:
            tokens = shlex.split(command)
        except ValueError:
            return
        if not tokens:
            return
        executable = tokens[0]

        if self._denied_commands and executable in self._denied_commands:
            raise PermissionError(f'Command {executable!r} is denied.')
        if self._allowed_commands and executable not in self._allowed_commands:
            raise PermissionError(f'Command {executable!r} is not in the allowed list.')

    async def _command_script(self, ctx: RunContext[AgentDepsT], marker: str) -> Callable[[str], str]:
        """Wrap a `run_command` command to start in the working directory, or with `persist_cwd` in the run's saved one.

        With `persist_cwd` one workspace command reads the saved directory, runs the command there in its own
        `sh`, and saves its final directory when it moved and exits `0` in a directory that still exists. The
        wrapper writes the file itself, so command output cannot spoof it, and replaces it with `mv`, so a parallel
        call never reads it half-written; of parallel calls that moved, the last to finish wins. A saved directory
        that is gone, or a saved file that is lost, prints `marker` (random per call) instead of running the command.
        """
        working_dir = shlex.quote(await ctx.workspace.working_dir())
        if not self._persist_cwd:
            return lambda command: f'cd {working_dir} || exit\n{limited_script(command, self._max_file_bytes)}'
        state = shlex.quote(await self._cwd_state_path(ctx))
        lost = 'true' if self._saved_cwd_run == self._run_key(ctx) else 'false'
        start = (
            f'__harness_state={state} __harness_staged={shlex.quote(await self._staged_cwd_path(ctx, marker))} '
            f'__harness_wd={working_dir} __harness_marker={marker} __harness_lost={lost}; '
        )
        return lambda command: f'{start}__harness_cmd={shlex.quote(command)}\n{_PERSIST_CWD}'

    @recoverable
    async def run_command(
        self, ctx: RunContext[AgentDepsT], command: str, *, timeout_seconds: float | None = None
    ) -> str:
        """Execute a shell command and return its output.

        Args:
            ctx: The current agent run context.
            command: The shell command to run.
            timeout_seconds: Maximum seconds to wait (default: 30).

        Returns:
            Labeled stdout/stderr output with exit code on non-zero exit.
        """
        self._check_command(command)
        timeout = timeout_seconds if timeout_seconds is not None else self._default_timeout

        marker = f'__harness_cwd_{uuid.uuid4().hex}_'
        interrupted = False
        try:
            script = await self._command_script(ctx, marker)
            interrupted = True
            result = await run_model_command(
                ctx.workspace,
                script,
                command,
                env=self._resolve_env(),
                timeout=timeout,
            )
            interrupted = False
        except WorkspaceTimeoutError as exc:
            return _labelled(exc.stdout, exc.stderr, empty=None, trailer=f'[Command timed out after {timeout}s]')
        finally:
            if interrupted:
                await self._remove_staged_cwd(ctx, marker)

        exit_code = result.exit_code
        await self._apply_persist_cwd_result(ctx, result, marker)
        output = _labelled(result.stdout, result.stderr, empty='(no output)')
        if exit_code != 0:
            output = f'{output}\n[exit code: {exit_code}]'
            output += file_limit_status(exit_code, self._max_file_bytes)
        return output

    @recoverable
    async def shell(
        self,
        ctx: RunContext[AgentDepsT],
        command: str,
        *,
        mode: CommandMode = 'foreground',
        timeout: float | None = None,
    ) -> str:
        """Run a shell command and return its output.

        Foreground (the default) waits up to `timeout` seconds (at most 270) and
        returns the command's combined stdout/stderr inline (the last ~16 KB; any
        earlier output is marked as truncated), then the PID, log path, status file
        and exit status. A command that finished in the foreground needs no further
        reads: do not open its log or status file. Chain related commands in one
        call (e.g. `cmd1; cmd2`); read files with `read_file`, not `cat`, since long
        output is truncated. Background mode returns the handles
        immediately; only for background jobs, a foreground command still running
        at its timeout, or truncated long output, read the log or status file (e.g.
        `tail` in a later shell call) and stop the process with `kill` and the
        returned PID. No notification arrives when a background job finishes.

        Args:
            ctx: The current agent run context.
            command: The shell command to run.
            mode: `foreground` to wait, `background` to return at once.
            timeout: Seconds to wait in foreground mode (default: the configured timeout).
        """
        self._check_command(command)
        return await run_persistent_command(
            ctx,
            command,
            base=await self._jobs_base(ctx),
            job_id=_job_id(ctx),
            cwd=await ctx.workspace.working_dir(),
            env=self._resolve_env(),
            mode=mode,
            timeout=self._default_timeout if timeout is None else timeout,
            log_limit=self._max_log_bytes,
            secrets=self._secret_bytes,
            redact=self._redact,
        )

    @recoverable
    async def start_command(self, ctx: RunContext[AgentDepsT], command: str) -> str:
        """Start a long-running command in the background (e.g. a server or watcher).

        The command keeps running, after this run too, until it exits or
        `stop_command(command_id)` stops it; call `stop_command` when done to
        also remove its output files.

        Args:
            ctx: The current agent run context.
            command: The shell command to run in the background.

        Returns:
            A message containing the unique command ID for later check/stop calls.
        """
        self._check_command(command)
        job = await Job.launch(
            ctx.workspace,
            command,
            base=await self._jobs_base(ctx),
            cwd=await self._cwd_for(ctx),
            env=self._resolve_env(),
            combined=False,
            file_limit=self._max_file_bytes,
            log_limit=self._max_log_bytes,
            job_id=_job_id(ctx),
        )
        return f'Started background command: {command!r}\nID: {ctx.workspace.paths.basename(job.directory)}'

    async def _read_bg_output(self, job: Job) -> tuple[str, str]:
        """The retained tail of a background command's stdout and stderr logs."""
        limit = self._max_output_chars * _OUTPUT_BYTES_PER_CHAR
        stdout = await job.tail(job.output_path, limit, secrets=self._secret_bytes)
        stderr = await job.tail(job.stderr_path, limit, secrets=self._secret_bytes)
        return stdout.decode('utf-8', errors='replace'), stderr.decode('utf-8', errors='replace')

    @recoverable
    async def check_command(self, ctx: RunContext[AgentDepsT], command_id: str) -> str:
        """Check the status and recent output of a background command.

        Args:
            ctx: The current agent run context.
            command_id: The ID returned by start_command.

        Returns:
            Status and recent output of the background command.
        """
        job = await self._job(ctx, command_id)
        if job is None:
            return f'[Error: unknown command ID {command_id!r}]'

        running, exit_code = await job.status()
        stdout, stderr = await self._read_bg_output(job)

        parts = [
            _labelled(stdout, stderr, empty='(no output yet)'),
            f'[status: {"running" if running else "finished"}]',
        ]
        if exit_code is not None:
            parts.append(f'[exit code: {exit_code}]' + file_limit_status(exit_code, self._max_file_bytes))
        return '\n'.join(parts)

    @recoverable
    async def stop_command(self, ctx: RunContext[AgentDepsT], command_id: str) -> str:
        """Stop a background command and return its final output.

        Args:
            ctx: The current agent run context.
            command_id: The ID returned by start_command.

        Returns:
            Final output and exit status of the stopped command.
        """
        job = await self._job(ctx, command_id)
        if job is None:
            return f'[Error: unknown command ID {command_id!r}]'

        running, exit_code = await job.status()
        if running or job.pgid is not None:
            # The wrapper can publish a finished status while children still occupy its group.
            with anyio.CancelScope(shield=True):
                await job.kill()
                # A group that ignored SIGTERM is killed with SIGKILL, which its wrapper cannot
                # outlive to publish a status: the command is stopped, with no exit code to report.
                _, exit_code = await job.status()

        stdout, stderr = await self._read_bg_output(job)
        parts = [_labelled(stdout, stderr, empty='(no output)'), '[stopped]']
        if exit_code is not None:
            parts.append(f'[exit code: {exit_code}]' + file_limit_status(exit_code, self._max_file_bytes))
        try:
            await job.cleanup()
        # Before `PermissionError`: a read-only workspace's `WorkspaceReadOnlyError` is one too.
        except WorkspaceError:
            raise
        except PermissionError:
            # The wrapper makes only the job directory writable again, not a jobs directory the command made read-only.
            parts.append('[job directory not removed: permission denied]')
        return '\n'.join(parts)


def _job_id(ctx: RunContext[AgentDepsT]) -> str | None:
    """The job directory name for this tool call, or `None` to have `Job.launch` pick a random one.

    Derived from the run and tool call, not the run alone, so separate launches in one run get distinct
    directories while a retried activity or a replayed workflow (where `Job.launch` is called again but its
    workspace call returns the recorded result) names the job it launched the first time.
    """
    if ctx.run_id is None or ctx.tool_call_id is None:
        return None
    return hashlib.sha256(f'{ctx.run_id}:{ctx.tool_call_id}'.encode()).hexdigest()[:32]


def _labelled(stdout: str, stderr: str, *, empty: str | None, trailer: str | None = None) -> str:
    """`[stdout]`/`[stderr]` sections, `empty` when both are blank, and an optional last line."""
    sections: list[str] = []
    if stdout:
        sections.append(f'[stdout]\n{stdout}')
    if stderr:
        sections.append(f'[stderr]\n{stderr}')
    if not sections and empty is not None:
        sections.append(empty)
    if trailer is not None:
        sections.append(trailer)
    return '\n'.join(sections)
