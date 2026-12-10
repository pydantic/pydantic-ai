"""Optional IPython kernel backend for pax code mode (`run.code_mode_backend = 'ipython'`).

Folds pax's tools into harness `IPythonCodeMode` using the same fold rules as Monty code mode
(`write_file` and `edit_file` stay native, `shell` folds in via `FOLD_INTO_CODE_MODE`, and the
delegate tool stays native in task-prompt runs). Imported lazily so pax startup and the default
Monty path never require `jupyter-client` or `ipykernel`.

The kernel runs full CPython on this machine, so remote/sandbox workspaces are refused.
"""

from collections.abc import Callable
from dataclasses import dataclass, field, replace

from pydantic_ai import RunContext
from pydantic_ai.capabilities import AbstractCapability
from pydantic_ai.exceptions import UserError
from pydantic_ai.tools import AgentDepsT, ToolDefinition
from pydantic_ai.toolsets import AbstractToolset, WrapperToolset
from pydantic_ai.workspaces import UnavailableWorkspace, Workspace
from pydantic_ai_harness.code_mode import FOLD_INTO_CODE_MODE
from pydantic_ai_harness.ipython_code_mode import IPythonCodeMode, IPythonCodeModeToolset, IPythonKernel
from pydantic_ai_pax.runtime.speculative_mode import FOLDED_CODE_TOOLS, ShowSandboxCalls, sandboxed_tool

IPYTHON_GUIDANCE = """\
Code mode is on with the IPython backend. Use `write_file` and `edit_file` as
native tools, outside `run_code`; they are not available as functions inside the
kernel. Every other tool, including `shell`, is a synchronous function inside
`run_code`, a persistent local IPython kernel. Call `run_code` with a Python
snippet to use them; do not attempt to call those functions as native tools.
Call folded tool functions directly without `await` (all parameters are
keyword-only).

The kernel runs full CPython on this machine with your local permissions
(filesystem, network, and installed packages); it is not a sandbox. {state}

Use raw Python strings for regex patterns so backslashes are not invalid escapes.
For a multiline shell command, pass it as a raw triple-quoted string with the
keyword form, e.g. `shell(command=r'''...''')`."""
"""Guidance for the IPython code-mode backend: sync tool calls, local CPython, and kernel state lifetime."""

_SESSION_KERNEL_STATE = (
    'Kernel state (variables, imports, and functions) persists across `run_code` calls and prompts '
    'for this live session; `restart: true` clears it.'
)
_RUN_KERNEL_STATE = (
    'Kernel state (variables, imports, and functions) persists across `run_code` calls '
    'within this run; `restart: true` clears it.'
)


def ipython_guidance(*, keeps_state: bool = False) -> str:
    """Guidance for the IPython backend, reflecting whether kernel state persists across prompts."""
    return IPYTHON_GUIDANCE.format(state=_SESSION_KERNEL_STATE if keeps_state else _RUN_KERNEL_STATE)


def _is_local_or_unconfigured(workspace: Workspace) -> bool:
    """Whether `workspace` is on this machine (or unconfigured), rather than a remote or VM sandbox."""
    if isinstance(workspace.backend, UnavailableWorkspace):
        return True
    ref = workspace.ref
    return ref is not None and ref.provider in ('local', 'windows')


@dataclass(kw_only=True)
class SessionIPythonKernel:
    """Owns one `IPythonKernel` for a live session's active conversation, shutting it down on switch or close.

    Only the session's own runs (`ctx.conversation_id == session_id()`) share this kernel; delegated
    sub-agents and forks run under another conversation ID and get their own per-run kernels instead.
    """

    session_id: Callable[[], str | None]
    _kernel: IPythonKernel | None = field(default=None, init=False, repr=False)
    _conversation_id: str | None = field(default=None, init=False, repr=False)
    _cwd: str | None = field(default=None, init=False, repr=False)

    def keeps(self, ctx: RunContext[object]) -> bool:
        """Whether `ctx` is the session's own run, which shares this kernel across prompts."""
        active = self.session_id()
        return active is not None and ctx.conversation_id == active

    async def kernel_for(self, ctx: RunContext[object], *, cwd: str | None) -> IPythonKernel | None:
        """The shared session kernel for the session's own run, or `None` for sub-agents and forks."""
        if not self.keeps(ctx):
            return None
        conversation_id = ctx.conversation_id
        if self._kernel is not None and (self._conversation_id != conversation_id or self._cwd != cwd):
            await self.close()
        if self._kernel is None:
            self._kernel = IPythonKernel(cwd=cwd)
            self._conversation_id = conversation_id
            self._cwd = cwd
        return self._kernel

    async def close(self) -> None:
        """Shut down the session kernel if one was created."""
        kernel, self._kernel = self._kernel, None
        self._conversation_id = None
        self._cwd = None
        if kernel is not None:
            await kernel.shutdown()


@dataclass
class _SessionIPythonToolset(WrapperToolset[AgentDepsT]):
    """Enforce a local workspace and bind the session's `IPythonKernel` once core resolves `ctx.workspace`."""

    session_kernel: SessionIPythonKernel | None = None

    async def for_run(self, ctx: RunContext[AgentDepsT]) -> AbstractToolset[AgentDepsT]:
        toolset = self.wrapped
        assert isinstance(toolset, IPythonCodeModeToolset)
        if not _is_local_or_unconfigured(ctx.workspace):
            raise UserError(
                'IPython code mode (`run.code_mode_backend = "ipython"`) runs full CPython on this machine and '
                'requires a local workspace. Switch back with `/set run.code_mode_backend monty` or turn off '
                'code mode with `/set run.code_mode false`.'
            )
        cwd = None if isinstance(ctx.workspace.backend, UnavailableWorkspace) else await ctx.workspace.working_dir()
        kernel = (
            await self.session_kernel.kernel_for(ctx, cwd=cwd) if self.session_kernel is not None else toolset.kernel
        )
        return await replace(toolset, kernel=kernel).for_run(ctx)


@dataclass
class WorkspaceIPythonCodeMode(IPythonCodeMode[AgentDepsT]):
    """`IPythonCodeMode` bound to the session's local workspace and optional shared `SessionIPythonKernel`."""

    session_kernel: SessionIPythonKernel | None = None

    def get_wrapper_toolset(self, toolset: AbstractToolset[AgentDepsT]) -> AbstractToolset[AgentDepsT] | None:
        ipython = super().get_wrapper_toolset(toolset)
        assert ipython is not None
        return _SessionIPythonToolset(ipython, session_kernel=self.session_kernel)


@dataclass
class IPythonExecution(AbstractCapability[AgentDepsT]):
    """Fold `FOLDED_CODE_TOOLS` into `IPythonCodeMode` and provide IPython code-mode instructions."""

    session_kernel: SessionIPythonKernel | None = None

    def get_instructions(self) -> Callable[[RunContext[AgentDepsT]], str]:
        def describe(ctx: RunContext[AgentDepsT]) -> str:
            keeps_state = self.session_kernel is not None and self.session_kernel.keeps(ctx)
            return ipython_guidance(keeps_state=keeps_state)

        return describe

    async def prepare_tools(self, ctx: RunContext[AgentDepsT], tool_defs: list[ToolDefinition]) -> list[ToolDefinition]:
        """Fold `FOLDED_CODE_TOOLS` (such as `shell`) into `run_code`."""
        return [
            replace(tool_def, metadata={**(tool_def.metadata or {}), FOLD_INTO_CODE_MODE: True})
            if tool_def.name in FOLDED_CODE_TOOLS
            else tool_def
            for tool_def in tool_defs
        ]


def ipython_capabilities(
    *,
    session_kernel: SessionIPythonKernel | None = None,
) -> list[AbstractCapability[AgentDepsT]]:
    """Fold pax tools into `IPythonCodeMode`'s `run_code` with nested call display."""
    return [
        WorkspaceIPythonCodeMode(tools=sandboxed_tool, session_kernel=session_kernel),
        IPythonExecution(session_kernel=session_kernel),
        ShowSandboxCalls(),
    ]
