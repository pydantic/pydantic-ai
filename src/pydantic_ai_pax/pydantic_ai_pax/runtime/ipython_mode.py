"""Optional IPython kernel backend for pax code mode (`run.code_mode_backend = 'ipython'`).

Folds pax's tools into harness `IPythonCodeMode` using the same fold rules as Monty code mode
(`write_file` and `edit_file` stay native, `shell` folds in via `FOLD_INTO_CODE_MODE`, and the
delegate tool stays native in task-prompt runs). Imported lazily so pax startup and the default
Monty path never require `jupyter-client` or `ipykernel`.

The kernel runs full CPython on this machine without tool permission checks, so it requires
`/permissions full` and refuses remote/VM or bubblewrapped workspaces.
"""

from collections.abc import Callable, Sequence
from dataclasses import dataclass, field, replace
from typing import Any

from pydantic_ai import RunContext
from pydantic_ai.capabilities import AbstractCapability, AgentCapability, DynamicCapability
from pydantic_ai.exceptions import UserError
from pydantic_ai.messages import InstructionPart, ModelMessage, ModelResponse, ToolCallPart
from pydantic_ai.tools import AgentDepsT, ToolDefinition
from pydantic_ai.toolsets import AbstractToolset, ToolsetTool, WrapperToolset
from pydantic_ai.workspaces import UnavailableWorkspace, Workspace
from pydantic_ai.workspaces.workspace import workspace_layers
from pydantic_ai_harness.bubblewrap_sandbox import BubblewrapWorkspace
from pydantic_ai_harness.code_mode import FOLD_INTO_CODE_MODE
from pydantic_ai_harness.ipython_code_mode import IPythonCodeMode, IPythonCodeModeToolset, IPythonKernel
from pydantic_ai_harness.permissions import PermissionMode, Permissions
from pydantic_ai_pax.runtime.session import command_env
from pydantic_ai_pax.runtime.speculative_mode import (
    FOLDED_CODE_TOOLS,
    HOST_GUARDED_TOOLS,
    ShowSandboxCalls,
    capability_leaves,
    guarded_tools,
    is_local,
    permissions_in,
    sandboxed_tool,
)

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
_RESTARTED_KERNEL_NOTE = (
    ' The kernel was restarted; names defined by earlier `run_code` calls in this '
    'conversation are gone, so re-run what you need.'
)


def ipython_guidance(*, keeps_state: bool = False, restarted: bool = False) -> str:
    """Guidance for the IPython backend, reflecting kernel state lifetime and restarts."""
    state = _SESSION_KERNEL_STATE if keeps_state else _RUN_KERNEL_STATE
    if restarted:
        state = f'{state}{_RESTARTED_KERNEL_NOTE}'
    return IPYTHON_GUIDANCE.format(state=state)


def _run_code_call_ids(messages: Sequence[ModelMessage]) -> frozenset[str]:
    """Every `run_code` tool call ID present in `messages`."""
    return frozenset(
        part.tool_call_id
        for message in messages
        if isinstance(message, ModelResponse)
        for part in message.parts
        if isinstance(part, ToolCallPart) and part.tool_name == 'run_code'
    )


def _has_prior_code(messages: Sequence[ModelMessage], prior_call_ids: frozenset[str]) -> bool:
    """Whether `messages` still contains a `run_code` call from `prior_call_ids`."""
    return bool(prior_call_ids) and not prior_call_ids.isdisjoint(_run_code_call_ids(messages))


def _is_local_or_unconfigured(workspace: Workspace) -> bool:
    """Whether `workspace` is on this machine (or unconfigured), rather than a remote or VM sandbox."""
    return isinstance(workspace.backend, UnavailableWorkspace) or is_local(workspace)


def _is_bubblewrapped(workspace: Workspace) -> bool:
    """Whether `workspace` has a `BubblewrapWorkspace` wrapper layer."""
    return any(issubclass(layer, BubblewrapWorkspace) for layer in workspace_layers(workspace))


def _inspect_capabilities(
    granted: Sequence[AgentCapability[AgentDepsT]] | None,
) -> tuple[tuple[Permissions[AgentDepsT], ...], str | None]:
    """Static `Permissions` in `granted`, plus a refusal reason when `granted` cannot be audited safely."""
    leaves = capability_leaves(granted)
    if leaves is None or any(isinstance(leaf, DynamicCapability) for leaf in leaves):
        return (
            (),
            'IPython code mode (`run.code_mode_backend = "ipython"`) runs full CPython on this machine '
            'and cannot be used when the agent has hidden or dynamic capabilities that may enforce permissions '
            'or tool guards at run time. Switch back with `/set run.code_mode_backend monty` or turn off '
            'code mode with `/set run.code_mode false`.',
        )
    if guarded_tools(leaves, HOST_GUARDED_TOOLS):
        return (
            (),
            'IPython code mode (`run.code_mode_backend = "ipython"`) runs full CPython on this machine and '
            'cannot be used alongside tool guardrails, judges, or hooks on file or shell tools that kernel '
            'code could bypass. Switch back with `/set run.code_mode_backend monty` or turn off code mode '
            'with `/set run.code_mode false`.',
        )
    return permissions_in(leaves), None


def _refuse_permissions(mode: PermissionMode) -> None:
    raise UserError(
        'IPython code mode (`run.code_mode_backend = "ipython"`) runs full CPython on this machine '
        f'without tool permission checks and requires `/permissions full` (current mode: `{mode}`). '
        'Run `/permissions full`, or switch back with `/set run.code_mode_backend monty`.'
    )


def _require_full_permissions(
    ctx: RunContext[AgentDepsT],
    *,
    permissions: Sequence[Permissions[AgentDepsT]],
    permission_mode: Callable[[], PermissionMode] | None,
) -> None:
    """Refuse IPython execution unless every active permission check allows `full` access with no managed rules.

    A cell's code runs on the host unchecked, so it could do what a managed rule denies or asks about. The run's own
    `Permissions` count too, such as the managed layer a `SubAgents` delegate inherits for its run.
    """
    if permission_mode is not None and (mode := permission_mode()) != 'full':
        _refuse_permissions(mode)
    leaves = capability_leaves(list(ctx.capabilities.values()))
    if leaves is None:  # pragma: no cover -- a run's registry holds capabilities, so this fails closed only defensively
        raise UserError('IPython code mode cannot audit the capabilities of this run.')
    on_run = permissions_in(leaves)
    for permission in [*permissions, *on_run]:
        if (mode := permission.mode_for(ctx)) != 'full':
            _refuse_permissions(mode)
        if permission.managed_rules:
            raise UserError(
                'IPython code mode (`run.code_mode_backend = "ipython"`) runs full CPython on this machine without '
                "tool permission checks, so it's refused while your organization's managed permission rules apply. "
                'Switch back with `/set run.code_mode_backend monty`.'
            )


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
    _prior_call_ids: frozenset[str] = field(default=frozenset(), init=False, repr=False)

    def keeps(self, ctx: RunContext[object]) -> bool:
        """Whether `ctx` is the session's own run, which shares this kernel across prompts."""
        active = self.session_id()
        return active is not None and ctx.conversation_id == active

    def restarted(self, ctx: RunContext[object]) -> bool:
        """Whether `ctx.messages` still contains `run_code` calls from before this kernel was created."""
        return _has_prior_code(ctx.messages, self._prior_call_ids)

    async def kernel_for(self, ctx: RunContext[object], *, cwd: str | None) -> IPythonKernel | None:
        """The shared session kernel for the session's own run, or `None` for sub-agents and forks."""
        if not self.keeps(ctx):
            return None
        conversation_id = ctx.conversation_id
        if self._kernel is not None and (self._conversation_id != conversation_id or self._cwd != cwd):
            await self.close()
        if self._kernel is None:
            self._kernel = IPythonKernel(cwd=cwd, env=command_env())
            self._conversation_id = conversation_id
            self._cwd = cwd
            self._prior_call_ids = _run_code_call_ids(ctx.messages)
        return self._kernel

    async def close(self) -> None:
        """Shut down the session kernel if one was created."""
        kernel, self._kernel = self._kernel, None
        self._conversation_id = None
        self._cwd = None
        self._prior_call_ids = frozenset()
        if kernel is not None:
            await kernel.shutdown()


@dataclass
class _RunIPythonToolset(WrapperToolset[AgentDepsT]):
    """Enforce live `full` permissions on every `run_code` call and shut down any run-owned kernel on exit."""

    permissions: Sequence[Permissions[AgentDepsT]] = ()
    permission_mode: Callable[[], PermissionMode] | None = None
    owned_kernel: IPythonKernel | None = None

    async def call_tool(
        self, name: str, tool_args: dict[str, Any], ctx: RunContext[AgentDepsT], tool: ToolsetTool[AgentDepsT]
    ) -> Any:
        if name == 'run_code':
            _require_full_permissions(ctx, permissions=self.permissions, permission_mode=self.permission_mode)
        return await super().call_tool(name, tool_args, ctx, tool)

    async def __aexit__(self, *args: object) -> bool | None:
        try:
            return await self.wrapped.__aexit__(*args)
        finally:
            if self.owned_kernel is not None:
                await self.owned_kernel.shutdown()


@dataclass
class _SessionIPythonToolset(WrapperToolset[AgentDepsT]):
    """Enforce workspace and permission rules and bind the session or per-run `IPythonKernel`."""

    session_kernel: SessionIPythonKernel | None = None
    permissions: Sequence[Permissions[AgentDepsT]] = ()
    permission_mode: Callable[[], PermissionMode] | None = None
    refusal: str | None = None

    async def for_run(self, ctx: RunContext[AgentDepsT]) -> AbstractToolset[AgentDepsT]:
        toolset = self.wrapped
        assert isinstance(toolset, IPythonCodeModeToolset)
        if self.refusal is not None:
            raise UserError(self.refusal)
        # The workspaces refused here are the ones `IPythonCodeModeToolset.for_run` refuses below, checked in the
        # same order. Pax checks them first only to name the Pax setting or command that fixes each one.
        if ctx.workspace.read_only:
            raise UserError(
                'IPython code mode (`run.code_mode_backend = "ipython"`) cannot be used with a read-only '
                'workspace. Switch back with `/set run.code_mode_backend monty` or turn off code mode with '
                '`/set run.code_mode false`.'
            )
        if _is_bubblewrapped(ctx.workspace):
            raise UserError(
                'IPython code mode (`run.code_mode_backend = "ipython"`) runs full CPython on the host '
                'outside bubblewrap and cannot be used with a bubblewrapped workspace. Turn off bubblewrap '
                'with `/workspace bubblewrap off`, or switch back with `/set run.code_mode_backend monty`.'
            )
        if not _is_local_or_unconfigured(ctx.workspace):
            raise UserError(
                'IPython code mode (`run.code_mode_backend = "ipython"`) runs full CPython on this machine and '
                'requires a local workspace. Switch back with `/set run.code_mode_backend monty` or turn off '
                'code mode with `/set run.code_mode false`.'
            )
        _require_full_permissions(ctx, permissions=self.permissions, permission_mode=self.permission_mode)
        # The harness's own checks run before a kernel is picked, so a workspace it refuses, such as an explicit
        # `UnavailableWorkspace`, never replaces the session's kernel.
        prepared = await toolset.for_run(ctx)
        assert isinstance(prepared, IPythonCodeModeToolset)
        cwd = None if isinstance(ctx.workspace.backend, UnavailableWorkspace) else await ctx.workspace.working_dir()
        shared = (
            await self.session_kernel.kernel_for(ctx, cwd=cwd) if self.session_kernel is not None else toolset.kernel
        )
        owned = IPythonKernel(cwd=cwd, env=command_env()) if shared is None else None
        prepared = replace(prepared, kernel=owned or shared)
        return _RunIPythonToolset(
            prepared,
            permissions=self.permissions,
            permission_mode=self.permission_mode,
            owned_kernel=owned,
        )


@dataclass
class WorkspaceIPythonCodeMode(IPythonCodeMode[AgentDepsT]):
    """`IPythonCodeMode` bound to the session's local workspace and optional shared `SessionIPythonKernel`."""

    session_kernel: SessionIPythonKernel | None = None
    permissions: Sequence[Permissions[AgentDepsT]] = ()
    permission_mode: Callable[[], PermissionMode] | None = None
    refusal: str | None = None

    def get_wrapper_toolset(self, toolset: AbstractToolset[AgentDepsT]) -> AbstractToolset[AgentDepsT] | None:
        ipython = super().get_wrapper_toolset(toolset)
        assert ipython is not None
        return _SessionIPythonToolset(
            ipython,
            session_kernel=self.session_kernel,
            permissions=self.permissions,
            permission_mode=self.permission_mode,
            refusal=self.refusal,
        )


@dataclass
class IPythonExecution(AbstractCapability[AgentDepsT]):
    """Fold `FOLDED_CODE_TOOLS` into `IPythonCodeMode` and provide IPython code-mode instructions."""

    session_kernel: SessionIPythonKernel | None = None
    id: str | None = field(default='ipython_execution', kw_only=True)
    _prior_call_ids: frozenset[str] = field(default=frozenset(), init=False, repr=False, compare=False)

    async def for_run(self, ctx: RunContext[AgentDepsT]) -> AbstractCapability[AgentDepsT]:
        run_copy = replace(self)
        run_copy._prior_call_ids = _run_code_call_ids(ctx.messages)
        return run_copy

    def get_instructions(self) -> Callable[[RunContext[AgentDepsT]], InstructionPart]:
        """The kernel's guidance; a restart notice is appended rather than rewriting the prompt."""

        def describe(ctx: RunContext[AgentDepsT]) -> InstructionPart:
            if self.session_kernel is not None and self.session_kernel.keeps(ctx):
                text = ipython_guidance(keeps_state=True, restarted=self.session_kernel.restarted(ctx))
            else:
                text = ipython_guidance(
                    keeps_state=False, restarted=_has_prior_code(ctx.messages, self._prior_call_ids)
                )
            return InstructionPart(text, dynamic=True, name='guidance', on_change='append')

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
    granted: Sequence[AgentCapability[AgentDepsT]] | None = (),
    *,
    session_kernel: SessionIPythonKernel | None = None,
    permission_mode: Callable[[], PermissionMode] | None = None,
) -> list[AbstractCapability[AgentDepsT]]:
    """Fold pax tools into `IPythonCodeMode`'s `run_code` with nested call display."""
    permissions, refusal = _inspect_capabilities(granted)
    return [
        WorkspaceIPythonCodeMode(
            tools=sandboxed_tool,
            session_kernel=session_kernel,
            permissions=permissions,
            permission_mode=permission_mode,
            refusal=refusal,
        ),
        IPythonExecution(session_kernel=session_kernel),
        ShowSandboxCalls(),
    ]
