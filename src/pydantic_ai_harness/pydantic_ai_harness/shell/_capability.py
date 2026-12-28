"""Shell capability that provides command execution for agents."""

from __future__ import annotations

from collections.abc import Awaitable, Callable, Mapping, Sequence
from dataclasses import KW_ONLY, dataclass, field
from pathlib import Path
from typing import Any, ClassVar

import anyio

from pydantic_ai.agent import AbstractAgent
from pydantic_ai.capabilities import (
    AbstractCapability,
    CapabilityState,
    CombinedCapability,
    DurableTraits,
    WrapRunHandler,
)
from pydantic_ai.durable_exec._patches import replay_patched
from pydantic_ai.run import AgentRunResult
from pydantic_ai.tools import AgentDepsT, RunContext
from pydantic_ai_harness._workspace import WorkingDirWorkspace, require_workspace, working_dir_workspace
from pydantic_ai_harness.announce_working_directory import AnnounceWorkingDirectory
from pydantic_ai_harness.announce_working_directory._capability import LoadedWorkingDirectory
from pydantic_ai_harness.shell._jobs import CONTROL_TIMEOUT
from pydantic_ai_harness.shell._persistent import SINGLE_LOG_READ_PATCH
from pydantic_ai_harness.shell._toolset import PERSISTENT_TOOL_NAME, RUN_SCOPED_TOOL_NAMES, ShellToolset

_CLEAR_CWD_ON_DEACTIVATE_PATCH = 'pydantic_ai_harness:shell_clear_cwd_on_deactivate'
"""The durable replay patch for removing a copy loaded mid-run's saved directory in `on_deactivate`, a new durable
step at its deactivation: a run a durable engine recorded before it replays without the removal, as it ran then."""


@dataclass
class _RunWrap:
    """A `Shell`'s state for one run: whether its `wrap_run` runs."""

    wrapped: bool = False


_DEFAULT_DENIED_COMMANDS: tuple[str, ...] = (
    'rm',
    'rmdir',
    'mkfs',
    'dd',
    'format',
    'shutdown',
    'reboot',
    'halt',
    'poweroff',
    'init',
)


LLM_API_KEY_ENV_PATTERNS: tuple[str, ...] = (
    'ANTHROPIC_*',
    'GATEWAY_*',
    'GEMINI_*',
    'GOOGLE_*',
    'OPENAI_*',
    'OPENROUTER_*',
    'PYDANTIC_AI_GATEWAY_API_KEY',
)
"""Glob patterns for common LLM provider credentials, for `denied_env_patterns`.

Pass these to keep provider credentials in an explicit `env` from reaching commands.
The patterns filter only `env`: the workspace decides the rest of a command's
environment, and a local workspace passes on only the host's `PATH`, `HOME`,
`LANG`, `LC_ALL` and `LC_CTYPE` plus its own `env`. Covers provider prefixes only --
not other secrets, and the prefixes are coarse (`GOOGLE_*` also strips `GOOGLE_APPLICATION_CREDENTIALS`), so
treat it as a starting point. Not a default: opt in explicitly.
"""


@dataclass
class Shell(AbstractCapability[AgentDepsT]):
    """Shell command execution for agents.

    Commands run in the run's workspace (`ctx.workspace`), starting in its working directory.
    Pass `working_dir` for a local directory, or attach a workspace to the run, such as a
    sandbox provider's capability; a run without one fails at its start. Use
    `allowed_commands` or `denied_commands` to control what the agent can invoke.

    `Shell` is not a security boundary: a command reaches whatever the workspace lets it,
    whatever `FileSystem`'s `root_dir` says. Isolate untrusted work with a sandbox workspace.
    """

    _: KW_ONLY
    working_dir: str | Path | None = None
    """A directory on this machine to run commands in, through a `LocalWorkspace` (`WindowsWorkspace` on Windows) of its own.

    For when the agent has no other workspace: a run that also has one fails at its start.
    """

    allowed_commands: Sequence[str] = field(default_factory=list[str])
    """If non-empty, only these command names may be executed (allowlist)."""

    denied_commands: Sequence[str] = _DEFAULT_DENIED_COMMANDS
    """These command names are always rejected (denylist).

    Defaults to blocking destructive commands (rm, dd, shutdown, etc.).
    Set to an empty list to disable.
    """

    denied_operators: Sequence[str] = field(default_factory=list[str])
    """Shell operators that are blocked (e.g. '>', '>>', '|' for restrictive mode). Empty entries are ignored."""

    default_timeout: float = 30.0
    """Default timeout in seconds for command execution."""

    max_output_chars: int = 50_000
    """Maximum characters of output returned to the model. Must be positive."""

    max_file_bytes: int | None = field(default=None, kw_only=True)
    """Optional per-file size limit for `run_command` and `start_command` commands, not total disk usage.

    Must be positive. Applied with the workspace shell's `ulimit -f`, rounded up to whole
    blocks (512 bytes in POSIX `sh`, 1 KiB in bash). `persist_cwd` and the persistent
    `shell` tool are rejected.
    """

    max_log_bytes: int | None = field(default=100_000_000, kw_only=True)
    """Size past which a background or `shell` command's log is emptied, leaving a notice. Must be positive.

    Checked once a second while the command runs, which keeps running, and once more when it ends. Bounds the disk a
    chatty or runaway command (such as one reading its own log) can fill. `None` disables it.
    """

    persist_cwd: bool = False
    """If True, track cd commands and adjust the working directory for subsequent calls."""

    allow_interactive: bool = False
    """If True, allow interactive commands (vi, nano, ssh, etc.). Blocked by default."""

    env: Mapping[str, str] | None = None
    """Variables added to every command's environment, on top of the workspace's own.

    Commands get exactly the workspace's environment plus these, minus names matching
    `denied_env_patterns`. A local workspace's environment is the host's `PATH`, `HOME`,
    `LANG`, `LC_ALL` and `LC_CTYPE` plus its own `env`.
    """

    denied_env_patterns: Sequence[str] = field(default_factory=list[str])
    """Glob patterns for names to drop from `env` before it reaches the workspace.

    Follows the `denied_*` naming convention but matches by glob (`fnmatch`,
    e.g. `OPENAI_*`), since env secrets cluster by prefix -- unlike
    `denied_commands`, which matches executable names exactly. The patterns
    filter `env` only; the workspace's own environment is its provider's to
    configure. See `LLM_API_KEY_ENV_PATTERNS` for a ready-made
    provider-credential denylist.
    """

    secret_env: Mapping[str, str] | None = field(default=None, kw_only=True, repr=False)
    """Secrets added to every command's environment, like `env`, and masked in what the tools return.

    Exact occurrences of each value are replaced with `[REDACTED:<name>]` in tool results and retry or failure
    messages before the model sees them. This guards against a secret printed by accident, not against a command
    that transforms or splits it, and a short or common value is masked everywhere it appears.
    `denied_env_patterns` does not filter these. Log files, which the model can read with other tools, and the
    persistent `shell` tool's events hold the raw output.
    """

    tools: Sequence[str] = RUN_SCOPED_TOOL_NAMES
    """Which tools to register, from `SHELL_TOOL_NAMES`.

    The default is `run_command`, `start_command`, `check_command`, and
    `stop_command`; a background command keeps running across runs until it
    exits, is stopped, or the workspace ends. Name `shell` to register the
    persistent tool instead: a foreground call waits at most `default_timeout` seconds
    (capped at 270) before returning handles to the still-running process, and
    the model reads the returned log and status files with its other tools.
    `persist_cwd` does not apply to `shell`; each command starts in the working directory.
    """

    _toolset: ShellToolset[AgentDepsT] | None = field(default=None, init=False, repr=False, compare=False)
    """The one toolset `get_toolset` returns, so durable execution sees the leaf it registered."""

    _workspace: WorkingDirWorkspace[AgentDepsT] | None = field(default=None, init=False, repr=False, compare=False)

    # Whether `wrap_run` runs for this capability in the run, which then removes the saved directory itself. A copy
    # loaded mid-run gets no `wrap_run`, so `on_deactivate` removes it instead. Only those two hooks read and change
    # it, in the run's own code, so the default `tool_access='refuse'` keeps it out of every durable unit's payload.
    _run_wrap: ClassVar[CapabilityState[_RunWrap]] = CapabilityState(_RunWrap)

    # A deferred one's working-directory line, worked out once per run. Only its instructions read and change it, in
    # the run's own code, which a durable engine replays, so the default `tool_access='refuse'` keeps it out of every
    # durable unit's payload.
    _loaded_working_directory: ClassVar[CapabilityState[LoadedWorkingDirectory]] = CapabilityState(
        LoadedWorkingDirectory
    )

    def __post_init__(self) -> None:
        """Resolve the built-in denylist according to the selected policy."""
        self._workspace, self.working_dir = working_dir_workspace('Shell', self.working_dir)
        if self.denied_commands is _DEFAULT_DENIED_COMMANDS:
            self.denied_commands = [] if self.allowed_commands else list(_DEFAULT_DENIED_COMMANDS)

    def durable_traits(self) -> DurableTraits:
        # The run asks both as it starts: `shell` calls that run side by side would otherwise race to ask the first,
        # and a copy loaded mid-run would first ask the second in `on_deactivate`. Any engine can run the tool in
        # workflow code, when it's set to `durable=False`.
        return DurableTraits(
            replay_patches=(SINGLE_LOG_READ_PATCH,) if PERSISTENT_TOOL_NAME in self.tools else (),
            deferred_replay_patches=(_CLEAR_CWD_ON_DEACTIVATE_PATCH,) if self.persist_cwd else (),
        )

    async def wrap_run(self, ctx: RunContext[AgentDepsT], *, handler: WrapRunHandler) -> AgentRunResult[Any]:
        self._run_wrap(ctx).wrapped = True
        result = await handler()
        if self.persist_cwd and ctx.run_id is not None:
            # A cancelled worker may be replaced while the workflow is still active;
            # only a completed run can safely discard the cwd needed by its successor.
            with anyio.move_on_after(CONTROL_TIMEOUT, shield=True):
                await self.get_toolset().clear_run_cwd(ctx)
        return result

    async def on_deactivate(self, ctx: RunContext[AgentDepsT]) -> None:
        """Remove the saved directory of a copy loaded mid-run, which gets no `wrap_run`, once the run completes.

        Like `wrap_run`, it keeps the directory when the run is ending with an error, which a replacement worker may
        still need. It also keeps it when it's deactivated while the run goes on, so loading it again later in the run
        carries on in the same directory: when the model unloads it, it's no longer active (`ctx.capability_active`),
        and when a step's `DynamicCapability(per_run_step=True)` drops it, it's no longer one of the run's
        `ctx.capabilities`. At the run's end it's both. A run a durable engine recorded before this removes nothing
        here (see `_CLEAR_CWD_ON_DEACTIVATE_PATCH`), as it didn't then.
        """
        if not self.persist_cwd or ctx.run_id is None or ctx.run_error is not None or not ctx.capability_active:
            return
        if not any(capability is self for capability in ctx.capabilities.values()) or self._run_wrap(ctx).wrapped:
            return
        if not await replay_patched(ctx, _CLEAR_CWD_ON_DEACTIVATE_PATCH):
            return
        with anyio.move_on_after(CONTROL_TIMEOUT, shield=True):
            await self.get_toolset().clear_run_cwd(ctx)

    def for_agent(self, agent: AbstractAgent[AgentDepsT, Any]) -> AbstractCapability[AgentDepsT]:
        """Bring the `working_dir` workspace along, if one was given."""
        return self if self._workspace is None else CombinedCapability([self._workspace, self])

    async def before_run(self, ctx: RunContext[AgentDepsT]) -> None:
        """Fail the run at its start when it has no workspace to run commands in."""
        require_workspace(ctx.workspace, 'Shell', ctx.messages)

    async def for_run(self, ctx: RunContext[AgentDepsT]) -> AbstractCapability[AgentDepsT]:
        """Bring `AnnounceWorkingDirectory` along; copies from other capabilities merge into one line.

        A deferred one doesn't: naming the directory starts a sandbox the model may never load this capability for.
        It names the directory in its own instructions instead, which are resolved when it loads.
        """
        if self.defer_loading:
            # Its working-directory line is per-run capability state, so the run needs no copy of its own.
            return self
        return CombinedCapability([self, await AnnounceWorkingDirectory[AgentDepsT]().for_run(ctx)])

    def get_instructions(self) -> Callable[[RunContext[AgentDepsT]], Awaitable[str | None]] | None:
        """Name the working directory in the loaded block, unless an always-on announcer already does.

        Only a deferred capability does: an eager one brings `AnnounceWorkingDirectory` instead.
        """
        return self._loaded_working_directory_line if self.defer_loading else None

    async def _loaded_working_directory_line(self, ctx: RunContext[AgentDepsT]) -> str | None:
        return await self._loaded_working_directory(ctx)(ctx)

    def get_toolset(self) -> ShellToolset[AgentDepsT]:
        """The shell toolset, built once; its `for_run` gives each run a fresh copy."""
        if self._toolset is None:
            self._toolset = self._make_toolset()
        return self._toolset

    def _make_toolset(self) -> ShellToolset[AgentDepsT]:
        return ShellToolset[AgentDepsT](
            allowed_commands=self.allowed_commands,
            denied_commands=self.denied_commands,
            denied_operators=self.denied_operators,
            default_timeout=self.default_timeout,
            max_output_chars=self.max_output_chars,
            max_file_bytes=self.max_file_bytes,
            max_log_bytes=self.max_log_bytes,
            persist_cwd=self.persist_cwd,
            allow_interactive=self.allow_interactive,
            env=self.env,
            denied_env_patterns=self.denied_env_patterns,
            secret_env=self.secret_env,
            tools=self.tools,
            id=self.id or 'shell',
        )
