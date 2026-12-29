"""Runtime capability creation for agent-authored Pydantic AI capabilities."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import KW_ONLY, dataclass
from pathlib import Path
from typing import TYPE_CHECKING

import anyio.to_thread

from pydantic_ai.capabilities import AbstractCapability, DurableTraits, durable_operation
from pydantic_ai.capabilities.abstract import (
    _EXECUTED_ARGS_HOOKS,  # pyright: ignore[reportPrivateUsage]
    _overrides_any,  # pyright: ignore[reportPrivateUsage]
)
from pydantic_ai.durable_exec._patches import replay_patched
from pydantic_ai.exceptions import UserError
from pydantic_ai.tools import AgentDepsT, RunContext
from pydantic_ai.toolsets import AgentToolset
from pydantic_ai.workspaces import Workspace, WorkspaceBackend
from pydantic_ai_harness._combine import one_per_id
from pydantic_ai_harness._durable import RetryRequest
from pydantic_ai_harness._workspace import confines_commands
from pydantic_ai_harness.capability_creation._store import AuthoredCapability, CapabilityStore
from pydantic_ai_harness.capability_creation._toolset import (
    AUTHORING_TOOL_METADATA_KEY,
    CapabilityCreationOperations,
    CapabilityCreationToolset,
)

if TYPE_CHECKING:
    from pydantic_ai._instructions import AgentInstructions
    from pydantic_ai.capabilities.abstract import ValidatedToolArgs
    from pydantic_ai.messages import ToolCallPart
    from pydantic_ai.tools import ToolDefinition

_CHECK_ON_ACTIVATE_PATCH = 'pydantic_ai_harness:capability_creation_check_on_activate'
"""The durable replay patch for checking a deferred copy's workspace when it activates, which added workspace calls at
the load: a run a durable engine recorded before it replays without them, checked before each authoring tool call."""

_DEFAULT_GUIDANCE = (
    'You can author new pydantic-ai capabilities at runtime with `author_capability(name, code)`. '
    'A capability is a subclass of `pydantic_ai.capabilities.AbstractCapability` that constructs with '
    'no arguments and overrides one or more lifecycle hooks (a single overridden hook is a valid '
    'capability). Authored capabilities are validated and saved immediately, but they do not take effect '
    'in this run; whether a later run loads them depends on how this agent is set up. Use '
    '`list_authored_capabilities` and `disable_authored_capability` to manage them.'
)

_DIRECTORY_FIX = (
    "Point `directory` at a location that holds only operator-written code and give it `'operator'` in the "
    "workspace's `authority` mapping, which a directory outside the workspace's working directory needs too."
)
_MODULE_FIX = (
    "Give the file, and any path it links to, `'operator'` authority, or replace the link with the file itself."
)


@dataclass
class CapabilityCreation(AbstractCapability[AgentDepsT]):
    """Create Pydantic AI capabilities during one run for activation on the next.

    Exposes `author_capability(name, code)`, `list_authored_capabilities`, and
    `disable_authored_capability`. Authoring validates the Python source (exactly
    one `AbstractCapability` subclass that constructs with no arguments and whose
    static getters run) before it replaces `<name>.py` in `directory`; code that
    fails is kept for inspection and, while a working version exists, does not
    replace it. Authored capabilities hold live code, so they are persisted as source
    rather than as a spec.

    Pydantic AI resolves the capability set once at the start of each run, so an
    authored capability becomes usable on the next run: pass the result of
    `load_active(workspace)` as `capabilities=`.

    ```python
    from pathlib import Path

    from pydantic_ai import Agent
    from pydantic_ai.workspaces import LocalWorkspaceBackend
    from pydantic_ai_harness.capability_creation import CapabilityCreation

    workspace = LocalWorkspaceBackend('.')
    creation = CapabilityCreation(directory=Path('.authored'))
    agent = Agent('anthropic:claude-sonnet-4-6', capabilities=[creation])

    # Inject whatever the agent has authored so far.
    extra = await creation.load_active(workspace)
    result = await agent.run('build a logging capability', capabilities=extra, workspace=workspace)
    ```

    Authoring imports model-written Python into the agent's own process, on this
    machine. So a run refuses to start unless its workspace is this machine
    (`LocalWorkspace`) and writable: next to a sandbox, the model's code would
    escape the sandbox, and a read-only workspace promises the model changes
    nothing. The run is also refused unless `directory` has `'operator'`
    [authority][pydantic_ai.messages.Authority] in that workspace, because the
    code there runs as the operator's. The checks run in `before_run`, or with
    `defer_loading`, which skips it, in `on_activate` when the capability
    loads. They run again before each authoring tool call, in case the
    directory was replaced since. A refusal fails the run. `load_active` makes
    them against the workspace it is given before it loads anything.

    Each store read and write runs as a durable operation, so under durable
    execution a recovered run reuses the recorded result instead of writing
    the authored module and manifest again.
    """

    directory: Path
    """Directory holding the authored `<name>.py` files and the `manifest.json` index.

    A path on the machine running the agent, relative to the process's current directory, not a workspace path.
    It must hold only code the operator wrote or this capability authored; a run is refused unless the workspace's
    [`authority_of`][pydantic_ai.workspaces.Workspace.authority_of] gives it `'operator'`, which a directory outside
    the workspace's working directory only gets when the workspace's `authority` mapping names it.
    """

    guidance: str | None = None
    """Static system-prompt guidance on authoring. Cache-stable. Leave `None` for the
    default, or set `''` to omit guidance entirely."""

    _: KW_ONLY
    id: str | None = 'capability_creation'
    """Stable identity for durable execution, which records each store read and write under it."""

    @classmethod
    def combine(cls, capabilities: Sequence[AbstractCapability[AgentDepsT]]) -> AbstractCapability[AgentDepsT]:
        """Two under one `id` are one configuration stated twice; two that disagree raise rather than merge."""
        return one_per_id(capabilities)

    @property
    def store(self) -> CapabilityStore:
        """The disk-backed store. Its `load_active()` runs the authored code without checking `directory`'s authority."""
        return CapabilityStore(self.directory)

    async def load_active(self, workspace: WorkspaceBackend) -> list[AbstractCapability[object]]:
        """Construct every active authored capability for the next run in `workspace`, as `store.load_active()` does.

        Raises `UserError`, before running any authored code, when `workspace` would refuse a run, or gives an active
        module file, or where it links, less than `'operator'` authority. Only `workspace` is checked, so pass the one
        the run uses, as `agent.run(..., workspace=...)`.
        """
        ws = workspace if isinstance(workspace, Workspace) else Workspace(workspace)
        await self._check_workspace(ws)
        for module in await anyio.to_thread.run_sync(self._active_module_files, abandon_on_cancel=True):
            await self._check_operator_path(ws, module, label='module file', fix=_MODULE_FIX)
        return await anyio.to_thread.run_sync(self.store.load_active, abandon_on_cancel=True)

    def durable_traits(self) -> DurableTraits:
        return DurableTraits(replay_patches=(_CHECK_ON_ACTIVATE_PATCH,))

    def _needs_replay_patch(self, ctx: RunContext[AgentDepsT], patch_id: str) -> bool:
        # `_CHECK_ON_ACTIVATE_PATCH` is the only patch this declares. It's asked as the run starts for a deferred copy
        # only, so on pgtask a load after the run suspended finds the answer the first attempt recorded, rather than
        # asking it first in a later attempt.
        return self.defer_loading

    async def before_run(self, ctx: RunContext[AgentDepsT]) -> None:
        """Refuse the run up front, rather than on the first tool call, when the workspace doesn't allow authoring."""
        await self._check_workspace(ctx.workspace)

    async def on_activate(self, ctx: RunContext[AgentDepsT]) -> None:
        """Refuse to load with `defer_loading`, which skips `before_run`, when the workspace doesn't allow authoring.

        That's when the model or code loads it, or as the run starts for one loaded in the history the run resumes
        from. The `UserError` fails the run. A copy that's always on is checked by `before_run` instead, before the
        run's toolsets are entered, and in the order a durable engine recorded it. A deferred copy in a run a durable
        engine recorded before this replays without the check (see `_CHECK_ON_ACTIVATE_PATCH`, which a deferred copy
        declares, so the run asks it as it starts): the check before each authoring tool call still refuses.

        Only a copy with its own `defer_loading` (or a wrapper's) is checked here. A copy inside a deferred group has
        `defer_loading=False` itself, so it's checked at its first authoring call instead.
        """
        if self.defer_loading and await replay_patched(ctx, _CHECK_ON_ACTIVATE_PATCH):
            await self._check_workspace(ctx.workspace)

    @property
    def _can_change_executed_args(self) -> bool:
        # These execute hooks hand the arguments on unchanged.
        return _overrides_any(self, CapabilityCreation, _EXECUTED_ARGS_HOOKS)

    async def before_tool_execute(
        self, ctx: RunContext[AgentDepsT], *, call: ToolCallPart, tool_def: ToolDefinition, args: ValidatedToolArgs
    ) -> ValidatedToolArgs:
        """Check again before an authoring tool runs, in case `directory` or a parent was replaced since activation."""
        if tool_def.metadata and tool_def.metadata.get(AUTHORING_TOOL_METADATA_KEY):
            await self._check_workspace(ctx.workspace)
        return args

    async def _check_workspace(self, workspace: Workspace) -> None:
        """Raise unless the workspace is this machine, unsandboxed, writable, and holds `directory` at `'operator'`."""
        if (
            workspace.ref is None
            or workspace.ref.provider != 'local'
            or workspace.read_only
            or confines_commands(workspace)
        ):
            raise UserError(
                '`CapabilityCreation` imports model-written Python into the agent process, so it only runs when '
                "the workspace is this machine and writable. Use a writable `LocalWorkspaceBackend('.')` as the run's "
                "`workspace=` and in `load_active`, or a `LocalWorkspace('.')` capability, not a sandbox or a "
                'read-only workspace.'
            )
        await self._check_operator_path(
            workspace, await self._absolute_directory(), label='`directory`', fix=_DIRECTORY_FIX
        )

    def _active_module_files(self) -> list[str]:
        # Absolute like `_absolute_directory`: `directory` is relative to the process's current directory.
        return [str(path.absolute()) for path in self.store.active_module_files()]

    async def _check_operator_path(self, workspace: Workspace, written: str, *, label: str, fix: str) -> None:
        """Raise unless `written`, and where it leads, has `'operator'` authority in `workspace`."""
        # `authority_of` collapses `..` as text, while the store's file operations climb from a link's target.
        for path in dict.fromkeys((written, await workspace.realpath(written))):
            authority = await workspace.authority_of(path)
            if authority != 'operator':
                raise UserError(
                    f"`CapabilityCreation` runs the code in its {label} as the operator's, but {path!r} has "
                    f"`'{authority}'` authority in the workspace. {fix}"
                )

    def get_instructions(self) -> AgentInstructions[AgentDepsT] | None:
        """Static, cache-stable guidance on the authoring tools."""
        guidance = _DEFAULT_GUIDANCE if self.guidance is None else self.guidance
        return guidance or None

    def get_toolset(self) -> AgentToolset[AgentDepsT] | None:
        """Toolset providing the authoring tools over this capability's store."""
        return CapabilityCreationToolset[AgentDepsT](
            self.store,
            id=self.id,
            operations=CapabilityCreationOperations(write=self._write, list_all=self._list_all, disable=self._disable),
        )

    @durable_operation('absolute_directory')
    async def _absolute_directory(self) -> str:
        # `directory` is relative to the process's current directory, not the workspace's working directory.
        return str(await anyio.to_thread.run_sync(self.directory.absolute))

    @durable_operation('write')
    async def _write(self, name: str, code: str) -> AuthoredCapability | RetryRequest:
        try:
            return await anyio.to_thread.run_sync(self.store.write, name, code, abandon_on_cancel=True)
        except ValueError as exc:
            return RetryRequest(str(exc))

    @durable_operation('list_all')
    async def _list_all(self) -> list[AuthoredCapability]:
        return await anyio.to_thread.run_sync(self.store.list_all, abandon_on_cancel=True)

    @durable_operation('disable')
    async def _disable(self, name: str) -> bool:
        return await anyio.to_thread.run_sync(self.store.disable, name, abandon_on_cancel=True)

    @classmethod
    def get_serialization_name(cls) -> str | None:
        """Not spec-serializable: the capability holds a live, disk-backed store."""
        return None
