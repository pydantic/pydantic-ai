"""Let the model load a drop-in plugin it just wrote, and call its tools in the same run.

`LoadAuthoredPlugin` gives the model `load_plugin(name)`. It loads (or reloads) a plugin file in Pax's drop-in
folder through `SessionPlugins.reload_here`, the path `/plugins reload NAME` takes in this session only, so a
failure leaves the session as it was and other live sessions are untouched. Then:

- The run that loaded it can call its tools from the next model request: a per-step dynamic toolset serves the
  toolsets of the plugins this run loaded, except a capability that hooks the run, lowers its authority or loads on
  demand, whose tools wait for the next prompt, bound as its own.
  Core binds capabilities once per run, so the plugin's instructions and hooks wait for the next prompt.
- From the next prompt the plugin is bound like any other, with its instructions wrapped in `AppendedInstructions`,
  so they reach the model as a change appended to the conversation and the instructions earlier requests were sent
  with stay the cached prefix.

Agent-written code runs as the user, so unless every bound `Permissions` is in `full` mode and plan mode is off, the
call is held for approval (`require_tool_approval`): the TUI asks, and a headless run, which nobody can ask, denies it.
"""

from dataclasses import dataclass, field
from pathlib import Path
from typing import cast

from anyio import to_thread
from typing_extensions import TypeIs

from pydantic_ai import AgentRunResult, RunContext
from pydantic_ai.capabilities import AbstractCapability, AgentCapability, CombinedCapability, WrapperCapability
from pydantic_ai.capabilities.abstract import WrapRunHandler
from pydantic_ai.messages import InstructionPart
from pydantic_ai.toolsets import AbstractToolset, CombinedToolset, DynamicToolset, FunctionToolset
from pydantic_ai_harness.permissions import Permissions
from pydantic_ai_harness.plan_mode import PlanModeGuard
from pydantic_ai_pax.plugins import DepsT
from pydantic_ai_pax.plugins.compatibility import parts
from pydantic_ai_pax.plugins.loader import PluginError, PluginSettingsError, SessionPlugins
from pydantic_ai_pax.runtime.permissions import require_tool_approval

LOAD_TOOL = 'load_plugin'

HOOKS = frozenset(
    name
    for name in dir(AbstractCapability)
    if name.startswith(('before_', 'after_', 'wrap_', 'on_', 'prepare_', 'handle_', 'get_wrapper_'))
    or name in ('for_agent', 'for_run', 'get_workspace', 'process_history', 'compact_history')
)
"""The `AbstractCapability` methods that see or change a run, or build what it binds (`for_agent`, `for_run`, `get_workspace`)."""


def is_plain(capability: AgentCapability[DepsT]) -> TypeIs[AbstractCapability[DepsT]]:
    """Whether `capability` only contributes tools and instructions: no `HOOKS` override in any part.

    A capability function builds its real capability per run, so it isn't plain. A core container counts only for
    what a subclass changes.
    """
    if not isinstance(capability, AbstractCapability):
        return False
    for part in parts(cast('AbstractCapability[DepsT]', capability)):
        base = next(
            (kind for kind in (WrapperCapability, CombinedCapability) if isinstance(part, kind)), AbstractCapability
        )
        if any(getattr(type(part), hook) is not getattr(base, hook) for hook in HOOKS):
            return False
    return True


@dataclass
class LoadAuthoredPlugin(AbstractCapability[DepsT]):
    """`load_plugin(name)` over `plugins`' drop-in folder, with the loaded plugin's tools callable in the same run."""

    plugins: SessionPlugins[DepsT]

    _loaded_in_run: dict[str, dict[str, list[AbstractToolset[DepsT]]]] = field(
        default_factory=dict[str, dict[str, list[AbstractToolset[DepsT]]]], init=False, repr=False
    )
    _bound_at_start: dict[str, frozenset[str]] = field(
        default_factory=dict[str, frozenset[str]], init=False, repr=False
    )
    # Built once per load, so a toolset keeps its state across the run's steps.
    _served: dict[str, AbstractToolset[DepsT]] = field(
        default_factory=dict[str, AbstractToolset[DepsT]], init=False, repr=False
    )

    def __post_init__(self) -> None:
        # An id addresses the append-mode block below, which anchors the instruction window from the first request:
        # without one in the window, a block that first appears later can only rewrite the prefix.
        self.id = self.id or 'load_authored_plugin'
        self._toolset = CombinedToolset[DepsT](
            [
                FunctionToolset[DepsT]([self.load_plugin]),
                DynamicToolset[DepsT](self._loaded_this_run, per_run_step=True, id='authored_plugin_tools'),
            ]
        )

    def get_instructions(self) -> InstructionPart:
        return InstructionPart(
            f'When the user asks for a new tool, you can write a Pax plugin file into {self.plugins.plugins_dir} '
            f'and call {LOAD_TOOL} with its name; loading asks the user first unless permissions are full, '
            'and its tools are callable from your next step.',
            name='guide',
            on_change='append',
        )

    def get_toolset(self) -> AbstractToolset[DepsT]:
        return self._toolset

    async def wrap_run(self, ctx: RunContext[DepsT], *, handler: WrapRunHandler) -> AgentRunResult[object]:
        run = ctx.run_id or ''
        # What the run binds as it starts: its tools stay in the run, so a new version's would clash.
        self._bound_at_start[run] = self.plugins.loaded_names()
        try:
            return await handler()
        finally:
            # The next run binds what this one loaded as a plugin capability.
            for runs in (self._loaded_in_run, self._served, self._bound_at_start):
                runs.pop(run, None)

    async def load_plugin(self, ctx: RunContext[DepsT], name: str) -> str:
        """Load, or load again, the Pax plugin in the drop-in plugins folder named `name` (its file name without `.py`).

        Its tools are callable from your next step; its instructions and hooks apply from the next prompt.
        """
        entry = next((entry for entry in self.plugins.entries() if entry.name == name), None)
        path = None if entry is None else entry.path
        if path is None or not await to_thread.run_sync(_drop_in, path, self.plugins.plugins_dir):
            return f'No drop-in plugin named {name!r} in {self.plugins.plugins_dir}.'
        if not all(is_plain(capability) for capability in self.plugins.loaded_capabilities(name)):
            # Reloading unloads it first, so a broken replacement would drop the policy it enforces.
            return f'{name} hooks every run, so only the user reloads it, with /plugins reload {name}.'
        if not (_full_access(ctx) or ctx.tool_call_approved):
            raise require_tool_approval(
                f'Loads the plugin file {path.name}: its Python runs inside Pax, as you, with your environment.'
            )
        # Reloading unloads it first, so the tools this run served for it go now, whether or not the new file loads.
        run = ctx.run_id or ''
        loaded = self._loaded_in_run.setdefault(run, {})
        loaded.pop(name, None)
        self._serve(run)
        try:
            await self.plugins.reload_here(name)
        except PluginSettingsError:
            # Its message can quote a pasted secret.
            return f'{name} rejected its settings; nothing was loaded. /plugins shows why.'
        except PluginError as exc:
            return f'{exc}\nNothing was loaded; fix the file and call {LOAD_TOOL} again.'
        except ValueError as exc:
            # Refused as it stands (off, shared): the file isn't the problem.
            return f'{exc} Nothing was loaded.'
        self.plugins.append_instructions(name)
        if name in self._bound_at_start.get(run, ()):
            return f'Reloaded {name}. Its new version applies from the next prompt; this one keeps the old.'
        loaded[name] = toolsets = self._toolsets(name)
        self._serve(run)
        if not toolsets:
            return f'Loaded {name}. Its tools, instructions and hooks apply from the next prompt.'
        return f'Loaded {name}. Its tools are callable from your next step; its instructions and hooks from the next prompt.'

    def _serve(self, run: str) -> None:
        toolsets = [toolset for toolsets in self._loaded_in_run[run].values() for toolset in toolsets]
        self._served[run] = CombinedToolset[DepsT](toolsets)

    def _toolsets(self, name: str) -> list[AbstractToolset[DepsT]]:
        return [
            toolset if isinstance(toolset, AbstractToolset) else DynamicToolset[DepsT](toolset)
            for capability in self.plugins.loaded_capabilities(name)
            # One that hooks the run, limits its authority, has an id, loads on demand or requires another waits.
            if is_plain(capability)
            and capability.authority == 'operator'
            # Served by this loader, its tools would lose an `id` that owner-scoped rules match.
            and capability.id is None
            and not any(
                part.defer_loading or ((ordering := part.get_ordering()) is not None and ordering.requires)
                for part in parts(capability)
            )
            and (toolset := capability.get_toolset()) is not None
        ]

    async def _loaded_this_run(self, ctx: RunContext[DepsT]) -> AbstractToolset[DepsT] | None:
        return self._served.get(ctx.run_id or '')


def _full_access(ctx: RunContext[DepsT]) -> bool:
    """Whether the run binds `Permissions`, every one in `full` mode, and no active plan mode."""
    bound = [] if ctx.root_capability is None else list(parts(ctx.root_capability))
    modes = [part.mode_for(ctx) for part in bound if isinstance(part, Permissions)]
    planning = any(isinstance(part, PlanModeGuard) and part.is_active(ctx) for part in bound)
    return bool(modes) and all(mode == 'full' for mode in modes) and not planning


def _drop_in(path: Path, folder: Path) -> bool:
    """Whether `path` is a file of its own in `folder`, not a link to code elsewhere."""
    return not path.is_symlink() and path.resolve().parent == folder.resolve()
