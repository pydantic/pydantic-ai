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
from contextvars import ContextVar
from dataclasses import replace
from datetime import timedelta
from pathlib import Path
from typing import Annotated, Any, NoReturn, TypeAlias

import anyio
from pydantic import AliasChoices, Field

from pydantic_ai import RunContext
from pydantic_ai.exceptions import ModelRetry, ToolFailed, UserError
from pydantic_ai.messages import ToolReturn
from pydantic_ai.tools import AgentDepsT
from pydantic_ai.toolsets import AbstractToolset, FunctionToolset, ToolsetTool
from pydantic_ai.workspaces import CommandResult, Workspace, WorkspaceCommand, WorkspaceError, WorkspaceTimeoutError
from pydantic_ai_harness._code_tools import NATIVE_IN_CODE_MODE
from pydantic_ai_harness._events import event_ctx
from pydantic_ai_harness._output import TRUNCATED_METADATA_KEY, TRUNCATION_MARKER_START, truncate_tail
from pydantic_ai_harness._typeguards import is_tool_return
from pydantic_ai_harness._warn import SET_WORKING_DIR_ON_THE_WORKSPACE, warn_argument_ignored
from pydantic_ai_harness._workspace import metadata_dir, require_workspace, supports_commands
from pydantic_ai_harness.shell._events import (
    CommandBackgroundedEvent,
    CommandCollectedEvent,
)
from pydantic_ai_harness.shell._jobs import CONTROL_TIMEOUT, Job, past_secrets, secret_spans, settle_job, track_job
from pydantic_ai_harness.shell._limits import (
    JOB_DIR_CLEANUP_DENIED,
    format_exit_code,
    format_timeout,
    limited_script,
    validate_byte_limit,
    validate_file_limit,
)
from pydantic_ai_harness.shell._persistent import (
    MAX_FOREGROUND_WAIT,
    CommandMode,
    backgrounded_event,
    run_persistent_command,
    stop_failed_call,
)
from pydantic_ai_harness.shell._policy import is_interactive_command, recoverable, run_model_command
from pydantic_ai_harness.shell._temporal import unit_abandoned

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

# The `persist_cwd` wrapper around a `run_command` command, run as `/bin/sh -c _PERSIST_CWD sh STATE STAGED START MARKER
# LOST COMMAND`. The command runs through `eval` in this shell, as it would run on its own: `$$`, traps, `cd -` and
# `exit` behave as without `persist_cwd`, and `eval` keeps an unterminated heredoc inside the command. The save runs in
# a function defined before the command, so aliases the command defines can't change it. The two paths it writes are
# readonly, so the command can't point it elsewhere, and it only runs `ln` or `mv`, so calling it runs nothing new.
# The command can still redefine that function or write the state file itself, which only affects its own run's
# directory, as it could with `cd`.
_PERSIST_CWD = r"""__harness_state=$1 __harness_staged=$2 __harness_cwd=$3 __harness_marker=$4 __harness_lost=$5
__harness_cmd=$6
set --
readonly __harness_state __harness_staged
__harness_save() {
  [ ! -d "$__harness_state" ] && {
    command printf %s "$2" >"$__harness_staged" ||
      { command -p mkdir -p -- "${__harness_state%/*}" && command printf %s "$2" >"$__harness_staged"; }
  } 2>/dev/null && if [ "$1" = mv ]; then
    command -p mv -- "$__harness_staged" "$__harness_state"
  else
    command -p ln -- "$__harness_staged" "$__harness_state"
  fi 2>/dev/null
  __harness_ok=$?
  [ ! -e "$__harness_staged" ] || command -p rm -f -- "$__harness_staged"
  return $__harness_ok
}
__harness_finish() {
  { __harness_ec=$?; set +eux; } 2>/dev/null
  if [ "$__harness_ec" -eq 0 ] && [ -d "${PWD-}" ]; then
    case $PWD in
    "$__harness_cwd") [ -e "$__harness_state" ] || __harness_save ln "$PWD" ;;
    *'
'*) ;;
    /*) __harness_save mv "$PWD" ;;
    esac
  fi
  exit $__harness_ec
}
if [ -e "$__harness_state" ]; then
  __harness_cwd=
  [ -f "$__harness_state" ] && { IFS= read -r __harness_cwd <"$__harness_state" || :; }
  case $__harness_cwd in /*) [ -d "$__harness_cwd" ] ;; *) false ;; esac || {
    command -p rm -f -- "$__harness_state" 2>/dev/null
    printf %s "${__harness_marker}removed"
    exit 1
  }
elif __harness_save ln "$__harness_cwd" && $__harness_lost; then
  printf %s "${__harness_marker}lost"
  exit 1
fi
cd -- "$__harness_cwd" || exit
__harness_cwd=$PWD
readonly __harness_cwd
eval " $__harness_cmd"
__harness_finish"""
"""The `persist_cwd` script: start in the run's saved directory, run the command, save its final directory on exit `0`.

A missing state file is created with `ln`, which never replaces a directory a parallel call saved. A saved
directory that is gone, or a state entry that isn't a file holding an absolute path, is removed and reported as
`removed`; a missing file this toolset saved before is reported as `lost`, but only when saving works, so a
workspace that can't save runs on. The command's new directory replaces the saved one with `mv` when it finishes
with status `0` (before any `EXIT` trap it set) somewhere else that still exists; a path with a newline in it
isn't saved, and neither is the directory of a command that ends with `exit`. A command that stays put but removes
the state folder (`git clean -fdx`) has its directory saved again.
"""

_POSIX_JOB_HINT = '(e.g.\n`tail` in a later shell call) and stop the process with `kill` and the\nreturned PID.'
"""How the `shell` description says to read a job's log and stop it; on a `'windows'` workspace it is replaced."""

_WINDOWS_JOB_HINT = (
    '(e.g.\n`Get-Content -Tail` in a later shell call) and stop the process tree with the\n'
    'stop command the result names. Commands run in PowerShell, not `sh`.'
)
"""`_POSIX_JOB_HINT` for a `'windows'` workspace."""

NO_JOB_NOTIFICATION_HINT = 'No notification arrives when a background job finishes.'
"""What the `shell` description says about finished jobs; a watcher replaces it when it notifies automatically."""

SecretEnvFunc: TypeAlias = Callable[[RunContext[AgentDepsT]], Mapping[str, str] | Awaitable[Mapping[str, str]]]
"""A function of the run context, sync or async, that returns the `secret_env` mapping for a tool call."""


class _Secrets:
    """One tool call's `secret_env`: the variables it adds to the command environment and the values it masks."""

    def __init__(self, secret_env: Mapping[str, str] | None) -> None:
        self.env = dict(secret_env) if secret_env is not None else None
        masked = {name: value for name, value in (secret_env or {}).items() if value}
        self.values = list(masked.values())
        self.masks = [f'[REDACTED:{name}]' for name in masked]
        self.encoded = [value.encode() for value in self.values]

    def redact(self, text: str) -> str:
        """`text` with every occurrence of a secret masked; overlapping occurrences form one masked span.

        Spans are found in the original text, so masking one secret cannot leave part of another that overlaps it.
        At a shared start, the longest span names the mask.
        """
        parts: list[str] = []
        end = 0
        for start, negative_length, number in secret_spans(text, self.values):
            if start >= end:
                parts += [text[end:start], self.masks[number]]
            end = max(end, start - negative_length)
        return ''.join(parts) + text[end:]

    def redact_tail(self, text: str, max_chars: int) -> str:
        """`text` masked, or as much of its end as a `max_chars` cap needs, so masking a large output costs little.

        The end starts after any secret it would split. It grows while masking leaves it no longer than the cap,
        as a run of overlapping secrets masks to one span, so the cap still sees all it would keep.
        """
        window = (max_chars + 1) * max(map(len, self.values))
        while True:
            start = past_secrets(text, max(0, len(text) - window), self.values)
            masked = self.redact(text[start:])
            if not start or len(masked) > max_chars:
                return masked
            window *= 2


_CALL_SECRETS: ContextVar[_Secrets | None] = ContextVar('_CALL_SECRETS', default=None)
"""The secrets `ShellToolset.call_tool` resolved for the tool call running in this task.

Set per call, not on the toolset, because one toolset serves every concurrent run of an agent.
"""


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
        secret_env: Mapping[str, str] | SecretEnvFunc[AgentDepsT] | None = None,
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
        # An empty entry is in every command, so it would be found first and mask the other operators.
        self._denied_operators = [op for op in denied_operators if op]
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
        self._secret_env_func = secret_env if callable(secret_env) else None
        # The secrets of every call when `secret_env` is a mapping, and of none when it is a function.
        self._secrets = _Secrets(None if callable(secret_env) else secret_env)
        self._tools = tuple(tools)
        # Each workspace's job directory, looked up on its first command; weak, so no finished run's workspace is kept.
        self._jobs_dirs: weakref.WeakKeyDictionary[Workspace, str] = weakref.WeakKeyDictionary()

        self._check_tool_options()
        self._register_tools()

    def _register_tools(self) -> None:
        command_metadata = {'code_arg_name': 'command', 'code_arg_language': 'shell', NATIVE_IN_CODE_MODE: True}
        registrations: dict[str, Callable[..., Awaitable[str | ToolReturn[str]]]] = {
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
                if name == 'start_command':
                    metadata['starts_background_command'] = True
                if name in ('check_command', 'stop_command'):
                    # Native beside `start_command`, so a command's id never crosses into `run_code`.
                    metadata[NATIVE_IN_CODE_MODE] = True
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
            secret_env=self._secrets.env if self._secret_env_func is None else self._secret_env_func,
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
            # `run_command` and `persist_cwd` wrap a command in `sh` (`cd ... || exit`, the saved-directory script).
            tools.pop('run_command', None)
            if (shell := tools.get(PERSISTENT_TOOL_NAME)) is not None and shell.tool_def.description is not None:
                description = shell.tool_def.description.replace(_POSIX_JOB_HINT, _WINDOWS_JOB_HINT)
                tools[PERSISTENT_TOOL_NAME] = replace(shell, tool_def=replace(shell.tool_def, description=description))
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
        without any per-tool cases here. `str` results, `ToolReturn` string
        `return_value`s, and `ModelRetry`/`ToolFailed` messages are masked and
        capped; a future tool returning rich `ToolReturn.content` needs this
        seam extended.
        """
        secrets = self._secrets
        if self._secret_env_func is not None:
            # Called on each tool call, so a toolset shared by concurrent runs never holds one run's secrets.
            resolved = self._secret_env_func(ctx)
            secrets = _Secrets(await resolved if isinstance(resolved, Awaitable) else resolved)
        token = _CALL_SECRETS.set(secrets)
        try:
            result: object = await super().call_tool(name, tool_args, ctx, tool)
        except (ModelRetry, ToolFailed) as exc:
            if (masked := secrets.redact(exc.message)) == exc.message:
                raise
            raise type(exc)(masked) from None
        finally:
            _CALL_SECRETS.reset(token)
        text = result.return_value if is_tool_return(result) else result
        if not isinstance(text, str):
            return result
        if secrets.values:
            text = secrets.redact_tail(text, self._max_output_chars)
        capped = truncate_tail(text, self._max_output_chars)
        # A cap too small for the marker leaves a bare tail, which reads as a command's own output.
        bare_tail = capped != text and not capped.startswith(TRUNCATION_MARKER_START)
        if is_tool_return(result):
            if bare_tail:
                kept: dict[str, object] = {**(result.metadata or {}), TRUNCATED_METADATA_KEY: True}
                return replace(result, return_value=capped, metadata=kept)
            return replace(result, return_value=capped)
        if bare_tail:
            return ToolReturn(capped, metadata={TRUNCATED_METADATA_KEY: True})
        return capped

    def _call_secrets(self) -> _Secrets:
        """The secrets of the tool call running now; a tool method called outside `call_tool` gets a mapping's."""
        secrets = _CALL_SECRETS.get()
        if secrets is None:
            # Without the call's secrets, a command would run without its token and its output would go unmasked.
            assert self._secret_env_func is None, 'A `secret_env` function is resolved only inside `call_tool`.'
            return self._secrets
        return secrets

    def _resolve_env(self) -> dict[str, str] | None:
        """The variables handed to the workspace for each command, on top of its own environment.

        The workspace decides the base environment.
        `None` adds nothing. An explicit `env` is added, minus names that match
        `denied_env_patterns` (glob, via `fnmatch`), then `secret_env`, which the patterns do not filter.
        """
        secrets = self._call_secrets()
        if self._env is None and secrets.env is None:
            return None
        return {
            name: value
            for name, value in (self._env or {}).items()
            if not any(fnmatch.fnmatchcase(name, pattern) for pattern in self._denied_env_patterns)
        } | (secrets.env or {})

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
        # Only a run that left a state file saved a directory: the wrapper carries on when it can't write one. Once
        # a save landed, the wrapper only replaces the file, so the check costs one round trip per run, not per call.
        run_key = self._run_key(ctx)
        if (
            result.exit_code == 0
            and self._saved_cwd_run != run_key
            and await ctx.workspace.exists(await self._cwd_state_path(ctx))
        ):
            self._saved_cwd_run = run_key

    async def clear_run_cwd(self, ctx: RunContext[AgentDepsT]) -> None:
        """Remove the run's saved directory once its agent run ends."""
        self._saved_cwd_run = None
        try:
            await ctx.workspace.remove(await self._cwd_state_path(ctx))
        except FileNotFoundError:
            pass

    async def _jobs_base(self, ctx: RunContext[AgentDepsT]) -> str:
        """The workspace directory holding job directories and `run-state/`, looked up once per workspace."""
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

    async def _command_script(self, ctx: RunContext[AgentDepsT], marker: str) -> Callable[[str], WorkspaceCommand]:
        """Wrap a `run_command` command to start in the working directory, or with `persist_cwd` in the run's saved one.

        With `persist_cwd` one workspace command reads the saved directory, runs the command there, and saves its
        final directory when it exits `0` somewhere else that still exists (see `_PERSIST_CWD`). The wrapper writes
        the file itself, so command output cannot spoof it, and replaces it with `mv`, so a parallel call never reads
        it half-written; of parallel calls that moved, the last to finish wins. A saved directory that is gone, or a
        saved file that is lost, prints `marker` (random per call) instead of running the command.
        """
        working_dir = await ctx.workspace.working_dir()
        if not self._persist_cwd:
            return lambda command: (
                f'cd {shlex.quote(working_dir)} || exit\n{limited_script(command, self._max_file_bytes)}'
            )
        args = [
            await self._cwd_state_path(ctx),
            await self._staged_cwd_path(ctx, marker),
            working_dir,
            marker,
            'true' if self._saved_cwd_run == self._run_key(ctx) else 'false',
        ]
        return lambda command: ['/bin/sh', '-c', _PERSIST_CWD, 'sh', *args, command]

    @recoverable
    async def run_command(
        self,
        ctx: RunContext[AgentDepsT],
        command: str,
        *,
        # `timeout_seconds`, the former name, still validates so calls recorded before the rename do too.
        timeout: Annotated[float | None, Field(validation_alias=AliasChoices('timeout', 'timeout_seconds'))] = None,
    ) -> str:
        """Execute a shell command and return its output.

        Args:
            ctx: The current agent run context.
            command: The shell command to run.
            timeout: Maximum seconds to wait (default: 30).

        Returns:
            Labeled stdout/stderr output with exit code on non-zero exit.
        """
        self._check_command(command)
        timeout = timeout if timeout is not None else self._default_timeout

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
            return _labelled(exc.stdout, exc.stderr, empty=None, trailer=format_timeout(timeout))
        finally:
            if interrupted:
                await self._remove_staged_cwd(ctx, marker)

        exit_code = result.exit_code
        await self._apply_persist_cwd_result(ctx, result, marker)
        output = _labelled(result.stdout, result.stderr, empty='(no output)')
        if exit_code != 0:
            output = f'{output}\n{format_exit_code(exit_code, self._max_file_bytes)}'
        return output

    @recoverable
    async def shell(
        self,
        ctx: RunContext[AgentDepsT],
        command: str,
        *,
        mode: CommandMode = 'foreground',
        timeout: float | None = None,
    ) -> ToolReturn[str]:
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
        secrets = self._call_secrets()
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
            secrets=secrets.encoded,
            redact=secrets.redact,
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
        command_id = ctx.workspace.paths.basename(job.directory)
        track_job(ctx, command_id, command)
        try:
            await _emit_best_effort(
                ctx,
                backgrounded_event(ctx, job, command_id, command, 'start_command'),
            )
        except BaseException as error:
            # No ID can be returned, so the launch must not outlive the call (mirrors `run_persistent_command`).
            if not unit_abandoned(ctx):  # pragma: no branch
                await stop_failed_call(job, error)
                settle_job(ctx, command_id)
            raise
        return f'Started background command: {command!r}\nID: {command_id}'

    async def _read_bg_output(self, job: Job) -> tuple[str, str]:
        """The retained tail of a background command's stdout and stderr logs."""
        limit = self._max_output_chars * _OUTPUT_BYTES_PER_CHAR
        secrets = self._call_secrets().encoded
        stdout = await job.tail(job.output_path, limit, secrets=secrets)
        stderr = await job.tail(job.stderr_path, limit, secrets=secrets)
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
        if not running:
            settle_job(ctx, command_id)
        stdout, stderr = await self._read_bg_output(job)

        parts = [
            _labelled(stdout, stderr, empty='(no output yet)'),
            f'[status: {"running" if running else "finished"}]',
        ]
        if exit_code is not None:
            parts.append(format_exit_code(exit_code, self._max_file_bytes))
        if not running:
            await _emit_best_effort(ctx, CommandCollectedEvent(tool_call_id=ctx.tool_call_id, job_id=command_id))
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
        settle_job(ctx, command_id)

        stdout, stderr = await self._read_bg_output(job)
        parts = [_labelled(stdout, stderr, empty='(no output)'), '[stopped]']
        if exit_code is not None:
            parts.append(format_exit_code(exit_code, self._max_file_bytes))
        try:
            await job.cleanup()
        # Before `PermissionError`: a read-only workspace's `WorkspaceReadOnlyError` is one too.
        except WorkspaceError:
            raise
        except PermissionError:
            # The wrapper makes only the job directory writable again, not a jobs directory the command made read-only.
            parts.append(JOB_DIR_CLEANUP_DENIED)
        await _emit_best_effort(ctx, CommandCollectedEvent(tool_call_id=ctx.tool_call_id, job_id=command_id))
        return '\n'.join(parts)


async def _emit_best_effort(
    ctx: RunContext[AgentDepsT], event: CommandBackgroundedEvent | CommandCollectedEvent
) -> None:
    """Emit a shell lifecycle event when it can reach the run's event stream.

    Best-effort: a bare `ShellToolset`, a durable unit whose events can't reach the stream now, or a
    hand-built `RunContext` with no stream skips silently instead of failing the tool call. Core's
    `emit` raises `UserError` when there's no stream to emit into, so catch that rather than probing
    core's private buffer.
    """
    try:
        gated = event_ctx(ctx, 'Shell')
        if gated is not None:
            await gated.emit(event)
    except UserError:
        return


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
