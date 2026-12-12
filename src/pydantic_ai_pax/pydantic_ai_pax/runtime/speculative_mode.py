"""CodeMode wiring, ported from Code Puppy's `enable_speculative_code_mode`.

`run.code_mode` binds it with eager execution alone; `run.speculative_code_mode` adds speculative
launches of `SPECULATIVE_TOOLS` and the guidance that teaches the snippet shape they reward.

Every tool the run has, plugin and MCP tools included, becomes a function inside harness
`CodeMode`'s `run_code` except `write_file` and `edit_file`, which stay native so their diffs
render as usual, and, in a run that prompts a task for the user (`task_prompts`), the delegate tool its
scripted model calls. `shell` folds in too, as Code Puppy's shell tool does: harness `CodeMode` keeps
tools marked with `code_arg_name` metadata native by default, so `SpeculativeExecution` sets
`FOLD_INTO_CODE_MODE` on `shell` only (`FOLDED_CODE_TOOLS`), which keeps `code_arg_name` for
`/permissions` and instrumentation. Without it, a coding turn is all native `shell` calls
and eager execution never starts a build or test while the model is still writing.

Only the read-only tools in `SPECULATIVE_TOOLS`, provided by the capability listed there, may
launch speculatively. That allowlist is the safety contract: an early launch may run for a branch the snippet never takes, so it is reserved for
calls that are harmless to re-run or discard. Everything else waits for eager or normal
execution.

The sandbox gets Monty's `OSAccess` (isolated environment, host clock, in-memory scratch files)
and, when the run's `FileSystem` allows it (`_mount_mode`) and the run's workspace is this machine,
a mount of the workspace's working directory at its real path (`_workspace_mount`). A sandbox
plugin's workspace is not mounted: the host directory is not the filesystem its tools act on.
There is no network in the sandbox; anything remote goes through a wrapped tool such as `shell`.

With `ReplStates`, the session's REPL outlives the run: `CodeMode` restores it on the next prompt, and
the guidance says so only to runs whose state is kept.
"""

from collections import deque
from collections.abc import AsyncIterable, Callable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING, Literal, TypeAlias, TypeGuard

from pydantic_monty import MountDir, OSAccess

from pydantic_ai import RunContext, ToolReturn, _utils
from pydantic_ai.capabilities import (
    AbstractCapability,
    AgentCapability,
    DynamicCapability,
    Hooks,
    ValidatedToolArgs,
    WrapToolExecuteHandler,
)
from pydantic_ai.exceptions import ApprovalRequired, CallDeferred
from pydantic_ai.messages import AgentStreamEvent, ToolCallPart, ToolReturnPart
from pydantic_ai.tools import AgentDepsT, ToolDefinition, ToolSelector
from pydantic_ai.toolsets import (
    AbstractToolset,
    ApprovalRequiredToolset,
    CombinedToolset,
    FunctionToolset,
    WrapperToolset,
)
from pydantic_ai.workspaces import Workspace
from pydantic_ai_harness._typeguards import is_tool_return
from pydantic_ai_harness.code_mode import (
    FOLD_INTO_CODE_MODE,
    CodeMode,
    CodeModeToolset,
    SpeculativeCallClaimedEvent,
    SpeculativeCallEvictedEvent,
    SpeculativeCallMissedEvent,
)
from pydantic_ai_harness.file_system import FileSystem
from pydantic_ai_harness.guardrails import ToolGuardrail
from pydantic_ai_harness.permissions import Permissions
from pydantic_ai_harness.sub_agents import DelegationTasks
from pydantic_ai_harness.tool_call_judge import ToolCallJudge
from pydantic_ai_pax.clai_docs import ClaiDocs
from pydantic_ai_pax.pax_docs import PaxDocs
from pydantic_ai_pax.runtime.eager_timing import NESTED_CALL, EagerExecutionCompletedEvent, EagerTiming
from pydantic_ai_pax.runtime.repl_state import ReplStates
from pydantic_ai_pax.runtime.sandbox_calls import (
    DelegationCallStartedEvent,
    SandboxCallFinishedEvent,
    SandboxCallStartedEvent,
)
from pydantic_ai_pax.runtime.speculation import SpeculationCounters
from pydantic_ai_pax.runtime.task_prompts import is_delegate_tool, is_task_prompt

if TYPE_CHECKING:
    # Typing only: `pydantic_ai.models.anthropic` loads the Anthropic SDK.
    from pydantic_ai.models.anthropic import AnthropicModelSettings

SPECULATIVE_TOOLS: Mapping[str, type[object]] = {
    'list_files': FileSystem,
    'read_file': FileSystem,
    'grep': FileSystem,
    'search_clai_docs': ClaiDocs,
    'read_clai_docs': ClaiDocs,
    'search_pax_docs': PaxDocs,
    'read_pax_docs': PaxDocs,
}
"""Tools that are pure with respect to the workspace, so safe to start early, re-run, or discard,
keyed to the capability that must provide them.

A plugin or MCP tool can share one of these names when `Coder` is off, so the name alone does not
vouch for it. Pax's docs tools only read files shipped inside the installed packages.
"""

NATIVE_TOOLS = frozenset({'write_file', 'edit_file'})
"""Pax's equivalents of Code Puppy's native `create_file` and `replace_in_file`."""

FOLDED_CODE_TOOLS = frozenset({'shell'})
"""Tools marked `code_arg_name` that fold in anyway, as Code Puppy's shell tool does.

Other code-running tools, such as a workflow or capability-authoring plugin, keep harness
`CodeMode`'s default and stay native, so the model never passes a program as a string literal.
"""

GUIDANCE = """\
{mode} is on. Use `write_file` and `edit_file` as native tools,
outside `run_code`; they are not available as functions inside the sandbox.
Every other tool, including `shell`, is a function inside `run_code`, a
persistent sandboxed Python REPL. Call `run_code` with a Python snippet to use them; do
not attempt to call those functions as native tools. `await` the functions that
`run_code` lists as `async def`; call the ones listed as plain `def` without `await`.

The sandbox also has direct capabilities, no function call needed:

{workspace}
- Environment variables (isolated) and in-memory scratch files work. For the
  real clock use `datetime.datetime.now()` or `datetime.date.today()`.
  `time.sleep` and `asyncio.sleep` really wait.
- There is NO network in the sandbox: anything remote goes through a
  function like `shell` (e.g. `curl`).

Use raw Python strings for regex patterns so backslashes are not invalid escapes.
For a multiline shell command, always pass it as a raw triple-quoted string
with the keyword form, e.g. shell(command=r'''...'''), so its newlines and
quotes cannot make the snippet fail with a Python syntax or quote-mismatch
error before the command runs.

{how}"""
"""Guidance for the sandbox: `{mode}` names the switch, `{how}` the snippet shape that suits it."""

_SPECULATIVE_HOW = """\
How to work. The runtime watches your code AS YOU WRITE IT and starts
eligible calls before the snippet is finished, so the SHAPE of your code
determines how fast it runs:

1. Emit small, flat statements, one per line. A read call (`list_files`,
   `read_file`, `grep`) starts executing the moment its line is complete,
   when its call has all-literal keyword arguments:

       hits = await grep(pattern="SpeculationCounters")
       src = await read_file(path="src/pydantic_ai_pax/speculation.py")

   Each such line runs while you are still writing the lines below it.
   Computing arguments forfeits that speculative head start. Literal
   calls can also be detected inside expressions or across multiple lines.
2. Go BIG in one `run_code` call. Do not split work across many small
   snippets: every extra round trip to the model wastes the runway that
   makes early execution pay. 60-100 lines with ten, twenty, thirty tool
   calls in a single snippet is the fast path: every additional literal
   read line is another call already running while you write the rest.
3. Front-load the reads: open every snippet with the literal read lines,
   one per line, then process the results with plain Python below them.
   Read the files you MIGHT need, not just the one you are sure of; an
   unused result costs nothing you were not already spending on generation.
4. Never introduce a variable just to pass it: `q = "x"` followed by
   `grep(pattern=q)` runs cold; `grep(pattern="x")` runs early. Repeat the
   literal even if it feels less DRY; here, DRY loses to speed.
5. Writes and shell commands never speculate, but eager execution can
   execute them as soon as their statements close, before generation ends.
   Put a slow build or test command on its own early line so it runs while
   you write the rest of the snippet.
   Obtain required approval BEFORE emitting a side-effectful statement;
   later code cannot undo it. Run independent calls concurrently with
   `await asyncio.gather(...)` (positional awaitables only; no other
   task-creation APIs exist in the sandbox).
6. Keep mutable state small and local: assign results to short fresh
   names, keep processing blocks brief, and never rebind a name a pending
   call's line already used. `print(...)` what matters and make the
   snippet's final expression the value you want returned.
7. {state} Do not re-fetch what you already hold. Prefer the read
   functions over `pathlib` for discovery (they start early); use
   `pathlib` for surgical follow-ups on paths you already hold.
8. Read before you write, and verify after you change: re-read the file
   or run the tests in a follow-up snippet.
"""
"""Code Puppy's snippet shape: literal read calls launch before the snippet reaches them."""

_EAGER_HOW = """\
How to work. The runtime runs each statement of your code AS SOON AS IT
CLOSES, while you are still writing the rest of the snippet, so the SHAPE of
your code determines how fast it runs:

1. Emit small, flat statements, one per line. A tool call starts the
   moment its statement is complete, while you write the lines below it.
2. Go BIG in one `run_code` call. Do not split work across many small
   snippets: every extra round trip to the model wastes the runway that
   makes early execution pay.
3. Put a slow build or test command on its own early line so it runs while
   you write the rest of the snippet.
   Obtain required approval BEFORE emitting a side-effectful statement;
   later code cannot undo it. Run independent calls concurrently with
   `await asyncio.gather(...)` (positional awaitables only; no other
   task-creation APIs exist in the sandbox).
4. Keep mutable state small and local. `print(...)` what matters and make
   the snippet's final expression the value you want returned.
5. {state} Do not re-fetch what you already hold.
6. Read before you write, and verify after you change: re-read the file
   or run the tests in a follow-up snippet.
"""
"""The snippet shape for eager execution alone: each statement runs as it closes, nothing earlier."""

_RUN_STATE = """\
State persists between snippets within a run: variables and functions
   carry over."""
_SESSION_STATE = """\
State persists between snippets and is saved with the session:
   variables, functions, and imports carry over to later prompts, also
   after the session is resumed. `restart: true` clears it."""
"""The `{state}` line of each snippet shape: a sub-agent's or unsaved run's REPL ends with the run."""


_MountMode = Literal['read-write', 'read-only']
"""How much of the working directory the run's `FileSystem` lets the sandbox mount."""

_RunPermissions: TypeAlias = Permissions[AgentDepsT] | Sequence[Permissions[AgentDepsT]] | None
"""The run's `Permissions`, one or several; `speculative_capabilities` passes every one it binds."""

_WORKSPACE_GUIDANCE: Mapping[str | None, str] = {
    'read-write': """\
- The workspace is mounted read-write at its real absolute path: use
  `pathlib.Path` to read, write, glob, and stat project files directly.""",
    'read-only': """\
- The workspace is mounted read-only at its real absolute path: use
  `pathlib.Path` to read, glob, and stat project files directly; `pathlib`
  writes to it fail.""",
    None: """\
- No host directory is mounted: `pathlib.Path` only reaches in-memory scratch
  files. Use the file functions to read project files.""",
    'remote': """\
- The workspace is not on this machine, so it is not mounted: `pathlib.Path`
  only reaches in-memory scratch files. Use the file functions to read and
  write project files.""",
}
"""The `GUIDANCE` line for each `_MountMode`, `None` when the file system allows no mount, and
`'remote'` when it would but the workspace is a sandbox rather than this machine."""


def guidance(mount: _MountMode | Literal['remote'] | None, *, speculate: bool = True, keeps_state: bool = False) -> str:
    """Code Puppy's guidance, describing the workspace the sandbox has, whether it speculates, and whether the REPL is saved."""
    mode, how = ('Speculative execution', _SPECULATIVE_HOW) if speculate else ('Code mode', _EAGER_HOW)
    how = how.format(state=_SESSION_STATE if keeps_state else _RUN_STATE)
    return GUIDANCE.format(mode=mode, how=how, workspace=_WORKSPACE_GUIDANCE[mount])


def _is_local(workspace: Workspace) -> bool:
    """Whether the run's workspace is a directory on this machine, which a host mount can reach."""
    ref = workspace.ref
    return ref is not None and ref.provider == 'local'


def _is_capability(capability: AgentCapability[AgentDepsT]) -> TypeGuard[AbstractCapability[AgentDepsT]]:
    return isinstance(capability, AbstractCapability)


def capability_leaves(
    granted: Sequence[AgentCapability[AgentDepsT]] | None,
) -> list[AbstractCapability[AgentDepsT]] | None:
    """Every capability `granted` binds, groups such as an agent's root capability flattened.

    `None` when `granted` is unknown or holds a capability function, which only resolves at run time.
    """
    if granted is None:
        return None
    leaves: list[AbstractCapability[AgentDepsT]] = []
    for capability in granted:
        if not _is_capability(capability):
            return None
        capability.apply(leaves.append)
    return leaves


def _mount_mode(leaves: Sequence[AbstractCapability[AgentDepsT]] | None) -> _MountMode | None:
    """Mount only what the run's `FileSystem` already lets its tools reach, or nothing.

    `pathlib` calls on a mount never pass through `FileSystem`'s checks, so an unconditional
    read-write mount of the working directory let sandboxed code read or overwrite files the
    caller had restricted (Veria, #1078). The mount is the workspace's working directory, which
    `root_dir` always contains, and only when the file system registers `read_file`, since
    `pathlib` reads any file's content. It is writable only when it may also write every file there: `write_file` registered, not `read_only`, and no
    `read_only_patterns`. A mount cannot express `allowed_patterns` or `denied_patterns`, so either one
    leaves the sandbox unmounted, as do zero or several file systems and any capability function
    or `DynamicCapability`, which may only resolve to a file system at run time. A `ToolGuardrail`,
    `ToolCallJudge` or `Hooks` is a restriction `pathlib` would bypass too (`_guarded`): one that may
    check `read_file` leaves nothing mounted, and one that may check a tool that writes, `run_code`
    included, keeps the mount read-only. `Permissions` mode/rules (`_permitted`) narrow the mount
    in `_MountWorkspace.for_run`, and `ApprovalRequiredToolset` wrappers (`_toolset_mode`) narrow
    it in `WorkspaceCodeMode.get_wrapper_toolset`; an `.approval_required()` wrapper on or inside
    a `DynamicToolset` (`@agent.toolset` or `Toolset(func)`), on an opaque toolset, or applied by
    a capability ordered outside `CodeMode` (`CapabilityOrdering(position='outermost', wraps=[CodeMode])`)
    isn't inspected, so the mount follows the other rules. `leaves` is `None` when the agent does
    not expose its capabilities, which may guard tools too: nothing is mounted.
    """
    if leaves is None:
        return None
    file_systems = [leaf for leaf in leaves if isinstance(leaf, FileSystem)]
    if len(file_systems) != 1 or any(isinstance(leaf, DynamicCapability) for leaf in leaves):
        return None
    [file_system] = file_systems
    tools = set(file_system.tools)
    if file_system.allowed_patterns or file_system.denied_patterns or 'read_file' not in tools:
        return None
    if guarded_tools(leaves, _READ_TOOLS):
        return None
    writable = (
        'write_file' in tools
        and not file_system.read_only
        and not file_system.read_only_patterns
        and not guarded_tools(leaves, _WRITING_TOOLS)
    )
    return 'read-write' if writable else 'read-only'


_READ_TOOLS = frozenset({'read_file'})
"""File read tool whose guard or approval wrapper leaves nothing mounted."""

_WRITING_TOOLS = frozenset({'write_file', 'edit_file', 'create_directory', 'shell', 'run_code'})
"""Tools whose guard a writable mount would bypass; eager `pathlib` writes run before `run_code`'s."""

HOST_GUARDED_TOOLS = _READ_TOOLS | _WRITING_TOOLS
"""File, shell, and `run_code` tools whose guards host-level Python execution could bypass."""


def guarded_tools(leaves: Sequence[AbstractCapability[AgentDepsT]], names: frozenset[str]) -> bool:
    """Whether a `ToolGuardrail`, `ToolCallJudge` or `Hooks` may check or hide any tool in `names`."""
    return any(_checks(leaf, names) for leaf in leaves)


def _selector_matches(tools: ToolSelector[AgentDepsT], names: frozenset[str]) -> bool:
    """Whether `tools` may select a tool in `names`; strings, metadata dicts, and predicates may select any."""
    if isinstance(tools, str | dict) or callable(tools):
        return True
    return not names.isdisjoint(tools)


def _checks(leaf: AbstractCapability[AgentDepsT], names: frozenset[str]) -> bool:
    """Whether `leaf` may check or hide a call to a tool in `names`.

    A judge's metadata or function selector, like a `Hooks`' registered functions, can't be read
    before the run, so either one may check any tool.
    """
    if isinstance(leaf, ToolGuardrail):
        checks = leaf.guard is not None or leaf.result_guard is not None
        return not names.isdisjoint(leaf.hidden) or (
            checks and (leaf.tools is None or not names.isdisjoint(leaf.tools))
        )
    if isinstance(leaf, Hooks):
        return True
    return isinstance(leaf, ToolCallJudge) and _selector_matches(leaf.tools, names)


def _rule_matches(permission: Permissions[AgentDepsT], names: frozenset[str]) -> bool:
    """Whether any non-command ask/deny rule on `permission` may match a tool in `names`.

    Rules with a `command` filter only match shell commands, not file tools.
    """
    return any(
        rule.verdict != 'allow' and rule.command is None and _selector_matches(rule.tools, names)
        for rule in permission.rules
    )


def _toolset_requires_approval(
    toolset: AbstractToolset[AgentDepsT],
    names: frozenset[str],
    *,
    under_approval: bool = False,
) -> bool:
    """Whether `toolset` wraps a `FunctionToolset` containing any tool in `names` in `ApprovalRequiredToolset`."""
    match toolset:
        case ApprovalRequiredToolset():
            return _toolset_requires_approval(toolset.wrapped, names, under_approval=True)
        case CombinedToolset():
            return any(
                _toolset_requires_approval(member, names, under_approval=under_approval) for member in toolset.toolsets
            )
        case WrapperToolset():
            return _toolset_requires_approval(toolset.wrapped, names, under_approval=under_approval)
        case FunctionToolset():
            return under_approval and not names.isdisjoint(toolset.tools)
        case _:
            return False


def _toolset_mode(mode: _MountMode | None, toolset: AbstractToolset[AgentDepsT]) -> _MountMode | None:
    """`mode`, narrowed when `toolset` wraps `read_file` or a writing tool in `ApprovalRequiredToolset`.

    Opaque toolsets such as `MCPToolset` or `DynamicToolset` (`@agent.toolset`, `Toolset(func)`)
    aren't inspected: `FileSystem`'s own tools are always a `FunctionToolset`, so an approval wrapper
    around an unrelated MCP server keeps the workspace mounted. An `.approval_required()` wrapper
    applied by a capability ordered outside `CodeMode` (`CapabilityOrdering(position='outermost', wraps=[CodeMode])`)
    runs after `WorkspaceCodeMode.get_wrapper_toolset` and isn't visible here either.
    """
    if mode is None or _toolset_requires_approval(toolset, _READ_TOOLS):
        return None
    if mode == 'read-write' and _toolset_requires_approval(toolset, _WRITING_TOOLS):
        return 'read-only'
    return mode


async def _workspace_mount(workspace: Workspace, mode: _MountMode | None) -> MountDir | None:
    """The run's working directory at its real path, when `mode` allows a mount and the workspace is local.

    A sandbox plugin's workspace lives elsewhere, so a host mount would hand `pathlib` a different
    filesystem than the one the file tools act on. A read-only workspace is mounted read-only.
    """
    if mode is None or not _is_local(workspace):
        return None
    directory = await workspace.working_dir()
    return MountDir(virtual_path=directory, host_path=directory, mode='read-only' if workspace.read_only else mode)


def _permitted(
    mode: _MountMode | None,
    permissions: _RunPermissions[AgentDepsT],
    ctx: RunContext[AgentDepsT],
) -> _MountMode | None:
    """`mode`, narrowed when any of `permissions` asks before file writes or has ask/deny rules on file tools.

    Writes ask in `read-only` mode, and outside `full` with `protected_paths`, which `pathlib` could change unasked.
    """
    if mode is None:
        return None
    bound = (permissions,) if isinstance(permissions, Permissions) else permissions or ()
    if any(_rule_matches(permission, _READ_TOOLS) for permission in bound):
        return None
    if mode == 'read-write' and any(
        (held := permission.mode_for(ctx)) == 'read-only'
        or (held != 'full' and bool(permission.protected_paths))
        or _rule_matches(permission, _WRITING_TOOLS)
        for permission in bound
    ):
        return 'read-only'
    return mode


@dataclass
class _MountWorkspace(WrapperToolset[AgentDepsT]):
    """Give `CodeMode`'s toolset this run's `_workspace_mount`, once the run's workspace is known."""

    mode: _MountMode | None = None
    permissions: _RunPermissions[AgentDepsT] = None
    """The run's `Permissions`: `read-only` mode and ask/deny rules limit the mount for the run."""

    async def for_run(self, ctx: RunContext[AgentDepsT]) -> AbstractToolset[AgentDepsT]:
        code_mode = self.wrapped
        assert isinstance(code_mode, CodeModeToolset)
        mount = await _workspace_mount(ctx.workspace, _permitted(self.mode, self.permissions, ctx))
        return await replace(code_mode, mount=mount).for_run(ctx)


@dataclass
class WorkspaceCodeMode(CodeMode[AgentDepsT]):
    """`CodeMode` whose mount is the run's local working directory, limited to `mount_mode`.

    Core selects the run's workspace after capabilities' `for_run`, so the mount is resolved in the
    toolset's `for_run`, which runs after the selection.
    """

    mount_mode: _MountMode | None = None
    permissions: _RunPermissions[AgentDepsT] = None
    """The run's `Permissions`, one or several; `read-only` mode and ask/deny rules restrict the mount for that run."""

    async def for_run(self, ctx: RunContext[AgentDepsT]) -> 'WorkspaceCodeMode[AgentDepsT]':
        """Return a fresh per-run instance so concurrent runs do not share `mount_mode`."""
        clone = await super().for_run(ctx)
        assert isinstance(clone, WorkspaceCodeMode)
        if clone is self:
            clone = replace(self)
            clone.speculation_stats = self.speculation_stats
        return clone

    def get_wrapper_toolset(self, toolset: AbstractToolset[AgentDepsT]) -> AbstractToolset[AgentDepsT] | None:
        """`CodeMode`'s toolset, mounted per run by `_MountWorkspace`."""
        # Safe to update in place because `for_run` always returns a fresh per-run clone.
        self.mount_mode = _toolset_mode(self.mount_mode, toolset)
        code_mode = super().get_wrapper_toolset(toolset)
        assert code_mode is not None
        return _MountWorkspace(code_mode, mode=self.mount_mode, permissions=self.permissions)


def sandboxed_tool(ctx: RunContext[AgentDepsT], tool_def: ToolDefinition) -> bool:
    """Every tool except `NATIVE_TOOLS` and, in a run that prompts a task, the delegate tool its script calls."""
    if tool_def.name in NATIVE_TOOLS:
        return False
    return not (is_task_prompt(ctx) and is_delegate_tool(ctx, tool_def))


def _declarations(ctx: RunContext[AgentDepsT], tool_def: ToolDefinition) -> dict[str, object]:
    """The tool's metadata as `CodeMode(speculate='declared')` should read it.

    Only a `SPECULATIVE_TOOLS` entry from its expected capability is declared read-only; every
    other tool's own `read_only` or MCP `readOnlyHint` claim is overridden, so the allowlist stays
    Code Puppy's rather than whatever a plugin or MCP server says about itself.
    """
    metadata: dict[str, object] = dict(tool_def.metadata or {})
    if tool_def.name in FOLDED_CODE_TOOLS:
        metadata[FOLD_INTO_CODE_MODE] = True
    owner = SPECULATIVE_TOOLS.get(tool_def.name)
    trusted = owner is not None and isinstance(ctx.capabilities.get(tool_def.capability_id or ''), owner)
    metadata['read_only'] = trusted
    annotations: Mapping[str, object] | None = tool_def.metadata and tool_def.metadata.get('annotations')
    if annotations and not trusted:
        metadata['annotations'] = {**annotations, 'readOnlyHint': False}
    return metadata


@dataclass
class SpeculativeExecution(AbstractCapability[AgentDepsT]):
    """Fold code tools in, teach the snippet shape, stream tool arguments, and count outcomes."""

    counters: SpeculationCounters
    mount: _MountMode | None = None
    """The sandbox's `_mount_mode`, so the guidance describes it."""
    speculate: bool = True
    """Whether read-only calls launch early, so the guidance teaches the snippet shape that suits it."""
    repl_states: ReplStates | None = None
    """Where `WorkspaceCodeMode` keeps the session's REPL, so the guidance says whether state outlives the run."""
    permissions: _RunPermissions[AgentDepsT] = None
    """The run's `Permissions`, one or several; `read-only` mode and ask/deny rules restrict the mount for that run, as the guidance then says."""

    def get_instructions(self) -> Callable[[RunContext[AgentDepsT]], str]:
        """Code Puppy's guidance, with Pax's tool and argument names, the run's actual mount, and its REPL's lifetime."""

        def describe(ctx: RunContext[AgentDepsT]) -> str:
            code_mode = next((cap for cap in ctx.capabilities.values() if isinstance(cap, WorkspaceCodeMode)), None)
            effective = _permitted(self.mount if code_mode is None else code_mode.mount_mode, self.permissions, ctx)
            keeps_state = self.repl_states is not None and self.repl_states.keeps(ctx)
            mount = effective if effective is None or _is_local(ctx.workspace) else 'remote'
            return guidance(mount, speculate=self.speculate, keeps_state=keeps_state)

        return describe

    def get_model_settings(self) -> 'AnthropicModelSettings':
        """Anthropic buffers a tool call's input by default, which leaves eager execution no runway.

        Other providers stream tool arguments already and ignore the setting.
        """
        return {'anthropic_eager_input_streaming': True}

    async def prepare_tools(self, ctx: RunContext[AgentDepsT], tool_defs: list[ToolDefinition]) -> list[ToolDefinition]:
        """Fold `FOLDED_CODE_TOOLS` in and declare which tools may launch speculatively.

        Core runs this inside every capability's wrapper toolset, so `CodeMode` sees the result.
        """
        return [replace(tool_def, metadata=_declarations(ctx, tool_def)) for tool_def in tool_defs]

    async def on_event(self, ctx: RunContext[AgentDepsT], *, event: AgentStreamEvent) -> None:
        """Consume telemetry without retaining generated code or rendering anything."""
        counters = self.counters
        if isinstance(event, EagerExecutionCompletedEvent):
            counters.eager_ms += max(0.0, event.saved_ms)
        elif isinstance(event, SpeculativeCallClaimedEvent):
            counters.hits += 1
            if event.ready_at_claim:
                counters.speculative_ms += max(0.0, event.elapsed_ms)
        elif isinstance(event, SpeculativeCallMissedEvent):
            counters.misses += 1
        elif isinstance(event, SpeculativeCallEvictedEvent):
            counters.wasted += 1


@dataclass
class _Slot:
    """The place in the stream a reported claim's reports move up to."""

    call_id: str
    expected: int
    """How many reports `on_event` emitted for the claim."""
    reports: list[AgentStreamEvent] = field(default_factory=list[AgentStreamEvent])


def _releasable(item: AgentStreamEvent | _Slot) -> bool:
    """An event, or a claim's slot once all of its reports are in."""
    return not isinstance(item, _Slot) or len(item.reports) == item.expected


def _released(item: AgentStreamEvent | _Slot, slots: dict[str, _Slot]) -> list[AgentStreamEvent]:
    """What `item` holds; a released slot closes, so a later report with its id, such as the result, passes through."""
    if not isinstance(item, _Slot):
        return [item]
    slots.pop(item.call_id, None)
    return item.reports


@dataclass
class ShowSandboxCalls(AbstractCapability[AgentDepsT]):
    """Report tools called from inside `run_code` so they render like direct calls.

    A cold call reports its start and result as it runs. A speculative launch may never be used,
    so its call and result are held and reported under the claiming call's id only when the
    snippet claims it; an evicted launch is dropped unseen. The result is always held by then:
    harness `SpeculationCoordinator.adopt` awaits the launch, which runs this hook to completion,
    before it emits `SpeculativeCallClaimedEvent`, even when the launch was not ready at the claim.

    A call that raises `CallDeferred` or `ApprovalRequired` is paused, not failed: a
    `HandleDeferredToolCalls` handler resolves it inline. An answered question passes
    `after_tool_execute` and an approved call runs again through `wrap_tool_execute`, so either
    reports its result then. Any other resolution, such as a denial, reaches no hook, so the call
    stays open until its `run_code` settles and is closed from the nested results `run_code` returns.
    A paused launch claimed only after its `run_code` settled is shown and closed at the claim.

    `on_event` emits the claimed reports when the stream reaches the claim, which can be after the
    snippet started later calls whose reports are already queued. Listeners receive them there;
    the stream wrapper moves them up to the claim, so stream consumers see calls in code order.
    """

    _launched: dict[str, tuple[ToolCallPart, ToolReturnPart]] = field(
        default_factory=dict[str, tuple[ToolCallPart, ToolReturnPart]], init=False, repr=False
    )
    _evicted: set[str] = field(default_factory=set[str], init=False, repr=False)
    """Launches evicted while still running, whose late result must not be held."""
    _deferred: dict[str, ToolCallPart] = field(default_factory=dict[str, ToolCallPart], init=False, repr=False)
    """Calls paused by a deferral whose result is not reported yet, by nested or launch id."""
    _settled: dict[str, tuple[object, str]] = field(
        default_factory=dict[str, tuple[object, str]], init=False, repr=False
    )
    """Each settled `run_code`'s value and fallback error, for paused launches claimed after it settled."""
    _reported: dict[str, int] = field(default_factory=dict[str, int], init=False, repr=False)
    """Claiming call ids `on_event` reported, with how many reports the stream moves up to their claim."""

    async def for_run(self, ctx: RunContext[AgentDepsT]) -> 'ShowSandboxCalls[AgentDepsT]':
        """Keep held launches per run."""
        return ShowSandboxCalls()

    async def wrap_tool_execute(
        self,
        ctx: RunContext[AgentDepsT],
        *,
        call: ToolCallPart,
        tool_def: ToolDefinition,
        args: ValidatedToolArgs,
        handler: WrapToolExecuteHandler,
    ) -> object:
        """Report cold sandbox calls as they run; hold speculative results for the claim."""
        nested = NESTED_CALL.fullmatch(call.tool_call_id)
        if nested is None:
            # Only a `run_code` call can have paused launches to settle, so other direct calls keep no value.
            if tool_def.tool_kind != 'code_mode.run_code':
                return await handler(args)
            return await self._settle(ctx, call, args, handler)
        speculative = nested['speculative'] is not None
        # An approved call runs again under the same id, and its start was already reported.
        resumed = self._deferred.pop(call.tool_call_id, None) is not None
        if not speculative and not resumed:
            event_type = (
                DelegationCallStartedEvent
                if DelegationTasks.current() is not None and is_delegate_tool(ctx, tool_def)
                else SandboxCallStartedEvent
            )
            await ctx.emit(event_type(tool_call_id=call.tool_call_id, call=call))
        try:
            value: object = await handler(args)
        except (CallDeferred, ApprovalRequired):
            self._deferred[call.tool_call_id] = call
            raise
        except Exception as exc:
            failure = ToolReturnPart(
                tool_name=call.tool_name, content=str(exc), tool_call_id=call.tool_call_id, outcome='retried'
            )
            await self._finish(ctx, call, failure, speculative=speculative)
            raise
        if is_tool_return(value):
            returned = ToolReturnPart(
                tool_name=call.tool_name,
                content=value.return_value,
                tool_call_id=call.tool_call_id,
                metadata=value.metadata,
            )
        else:
            returned = ToolReturnPart(tool_name=call.tool_name, content=value, tool_call_id=call.tool_call_id)
        await self._finish(ctx, call, returned, speculative=speculative)
        return value

    async def after_tool_execute(
        self,
        ctx: RunContext[AgentDepsT],
        *,
        call: ToolCallPart,
        tool_def: ToolDefinition,
        args: ValidatedToolArgs,
        result: object,
    ) -> object:
        """Report the answer to a question a paused call asked, which core passes through this hook."""
        if (paused := self._deferred.pop(call.tool_call_id, None)) is not None:
            answered = ToolReturnPart(tool_name=call.tool_name, content=result, tool_call_id=call.tool_call_id)
            await self._finish(ctx, paused, answered, speculative=_speculative(call.tool_call_id))
        return result

    async def _settle(
        self,
        ctx: RunContext[AgentDepsT],
        call: ToolCallPart,
        args: ValidatedToolArgs,
        handler: WrapToolExecuteHandler,
    ) -> object:
        """Run a `run_code` call, then close the paused calls it made whose result no hook reported."""
        try:
            value = await handler(args)
        except Exception as exc:
            await self._close_paused(ctx, call.tool_call_id, None, str(exc))
            raise
        await self._close_paused(ctx, call.tool_call_id, value, 'The call did not return a result.')
        return value

    async def _close_paused(self, ctx: RunContext[AgentDepsT], parent: str, value: object, error: str) -> None:
        self._settled[parent] = (value, error)
        for call_id in list(self._deferred):
            # A paused launch is shown only once claimed, under a nested id.
            nested = NESTED_CALL.fullmatch(call_id)
            if nested is None or nested['parent'] != parent or nested['speculative'] is not None:
                continue
            await self._close(ctx, self._deferred.pop(call_id), value, error)

    async def _close(self, ctx: RunContext[AgentDepsT], call: ToolCallPart, value: object, error: str) -> None:
        """Report a paused call's result from its settled `run_code`'s `value`, or as failed with `error`."""
        call_id = call.tool_call_id
        result = _nested_return(value, call_id)
        if result is None:
            result = ToolReturnPart(tool_name=call.tool_name, content=error, tool_call_id=call_id, outcome='retried')
        await ctx.emit(SandboxCallFinishedEvent(tool_call_id=call_id, result=result))

    async def _finish(
        self,
        ctx: RunContext[AgentDepsT],
        call: ToolCallPart,
        result: ToolReturnPart,
        *,
        speculative: bool,
    ) -> None:
        if speculative and call.tool_call_id in self._evicted:
            self._evicted.discard(call.tool_call_id)
        elif speculative:
            self._launched[call.tool_call_id] = (call, result)
        else:
            await ctx.emit(SandboxCallFinishedEvent(tool_call_id=call.tool_call_id, result=result))

    async def on_event(self, ctx: RunContext[AgentDepsT], *, event: AgentStreamEvent) -> None:
        """Report a claimed launch as the claiming call; forget an evicted one."""
        if isinstance(event, SpeculativeCallEvictedEvent):
            self._deferred.pop(event.launch_id, None)
            if event.state == 'pending':
                self._evicted.add(event.launch_id)
            else:
                self._launched.pop(event.launch_id, None)
        elif isinstance(event, SpeculativeCallClaimedEvent):
            call_id = event.nested_tool_call_id
            if event.launch_id in self._launched:
                call, result = self._launched.pop(event.launch_id)
                self._reported[call_id] = 2
                await ctx.emit(SandboxCallStartedEvent(tool_call_id=call_id, call=replace(call, tool_call_id=call_id)))
                await ctx.emit(
                    SandboxCallFinishedEvent(tool_call_id=call_id, result=replace(result, tool_call_id=call_id))
                )
            elif (paused := self._deferred.pop(event.launch_id, None)) is not None:
                # Resolved in a way no hook saw: shown now, and closed when its `run_code` settles,
                # or right away when it already has.
                claimed = replace(paused, tool_call_id=call_id)
                nested = NESTED_CALL.fullmatch(call_id)
                settled = self._settled.get(nested['parent']) if nested is not None else None
                if settled is None:
                    # Its result comes when `run_code` settles, so only the start moves up to the claim.
                    self._reported[call_id] = 1
                    await ctx.emit(SandboxCallStartedEvent(tool_call_id=call_id, call=claimed))
                    self._deferred[call_id] = claimed
                else:
                    self._reported[call_id] = 2
                    await ctx.emit(SandboxCallStartedEvent(tool_call_id=call_id, call=claimed))
                    await self._close(ctx, claimed, *settled)

    async def wrap_run_event_stream(
        self, ctx: RunContext[AgentDepsT], *, stream: AsyncIterable[AgentStreamEvent]
    ) -> AsyncIterable[AgentStreamEvent]:
        """Hold the sandbox call reports after a reported claim until its reports arrive, then yield those first.

        Listeners run before this wrapper sees an event, so a reported claim's reports are already
        queued behind it. Other events pass straight through.
        """
        held: deque[AgentStreamEvent | _Slot] = deque()
        slots: dict[str, _Slot] = {}
        async for event in stream:
            if not isinstance(event, SandboxCallStartedEvent | SandboxCallFinishedEvent):
                yield event
                self._open_slot(event, held, slots)
                continue
            if event.tool_call_id in slots:
                slots[event.tool_call_id].reports.append(event)
            else:
                held.append(event)
            while held and _releasable(held[0]):
                for released in _released(held.popleft(), slots):
                    yield released
        # A stream that ends before a claim's reports arrive still delivers what it held.
        while held:
            for released in _released(held.popleft(), slots):
                yield released

    def _open_slot(
        self,
        event: AgentStreamEvent,
        held: deque[AgentStreamEvent | _Slot],
        slots: dict[str, _Slot],
    ) -> None:
        """Queue a slot for a reported claim's reports, ahead of the reports that follow it."""
        if isinstance(event, SpeculativeCallClaimedEvent) and event.nested_tool_call_id in self._reported:
            call_id = event.nested_tool_call_id
            held.append(slots.setdefault(call_id, _Slot(call_id, self._reported.pop(call_id))))


def speculative_capabilities(
    counters: SpeculationCounters,
    granted: Sequence[AgentCapability[AgentDepsT]] | None,
    *,
    speculate: bool = True,
    repl_states: ReplStates | None = None,
) -> 'list[AbstractCapability[AgentDepsT]]':
    """Fold tools into `run_code` with eager execution, and read-only speculation when `speculate`.

    `granted` is every other capability the run binds, or `None` when they are not all known; the
    sandbox mount follows their `FileSystem` and guardrails. `repl_states` keeps each session's REPL
    between prompts; without it the REPL ends with the run.
    """
    leaves = capability_leaves(granted)
    mode = _mount_mode(leaves)
    permissions = tuple(leaf for leaf in leaves or () if isinstance(leaf, Permissions)) or None
    return [
        WorkspaceCodeMode(
            tools=sandboxed_tool,
            # `SpeculativeExecution.prepare_tools` writes the declarations from `SPECULATIVE_TOOLS`.
            speculate='declared' if speculate else None,
            # Eager runs each streamed statement as it closes; speculation launches the
            # read-only calls beyond that frontier, and the eager feed claims them.
            eager=True,
            mount_mode=mode,
            permissions=permissions,
            os_access=OSAccess(),
            repl_store=repl_states,
        ),
        EagerTiming(),
        SpeculativeExecution(counters, mode, speculate, repl_states, permissions),
        ShowSandboxCalls(),
    ]


def _speculative(call_id: str) -> bool:
    nested = NESTED_CALL.fullmatch(call_id)
    return nested is not None and nested['speculative'] is not None


def _nested_return(value: object, call_id: str) -> ToolReturnPart | None:
    """The result of the call `call_id` a `run_code` made, from the `ToolReturn` it returned."""
    if not isinstance(value, ToolReturn):
        return None
    # Harness `CodeMode` returns its metadata as a dict, with `tool_returns` mapping nested ids to `ToolReturnPart`s.
    metadata: object = value.metadata
    returns = metadata.get('tool_returns') if _utils.is_str_dict(metadata) else None
    part: object = returns.get(call_id) if _utils.is_str_dict(returns) else None
    return part if _is_tool_return_part(part) else None


def _is_tool_return_part(value: object) -> TypeGuard[ToolReturnPart]:
    return isinstance(value, ToolReturnPart)
