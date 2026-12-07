"""Let the model load a drop-in plugin it just wrote, and call its tools in the same run.

`LoadAuthoredPlugin` gives the model `load_plugin(name)`. It loads (or reloads) a plugin file in Pax's drop-in
folder through `SessionPlugins.reload`, the path `/plugins reload NAME` takes, so a failure leaves the session as
it was and every other live session follows. Then:

- The run that loaded it can call its tools from the next model request: a per-step dynamic toolset serves the
  toolsets of the plugins this run loaded, except a capability that hooks tool calls, whose tools wait for its hooks.
  Core binds capabilities once per run, so the plugin's instructions and hooks wait for the next prompt.
- From the next prompt the plugin is bound like any other, with its instructions wrapped in `AppendedInstructions`,
  so they reach the model as a change appended to the conversation and the instructions earlier requests were sent
  with stay the cached prefix.

Agent-written code runs as the user, so unless every bound `Permissions` is in `full` mode and plan mode is off, the
call is held for approval (`ApprovalRequired`): the TUI asks, and a headless run, which nobody can ask, denies it.
"""

from dataclasses import dataclass, field

from pydantic_ai import AgentRunResult, RunContext
from pydantic_ai.capabilities import AbstractCapability
from pydantic_ai.capabilities.abstract import WrapRunHandler
from pydantic_ai.exceptions import ApprovalRequired
from pydantic_ai.messages import InstructionPart
from pydantic_ai.toolsets import AbstractToolset, CombinedToolset, FunctionToolset
from pydantic_ai.toolsets._dynamic import DynamicToolset
from pydantic_ai_harness.permissions import Permissions
from pydantic_ai_harness.plan_mode import PlanModeGuard
from pydantic_ai_pax.plugins import DepsT
from pydantic_ai_pax.plugins.compatibility import hooks_tools, parts
from pydantic_ai_pax.plugins.loader import PluginError, PluginSettingsError, SessionPlugins

LOAD_TOOL = 'load_plugin'


@dataclass
class LoadAuthoredPlugin(AbstractCapability[DepsT]):
    """`load_plugin(name)` over `plugins`' drop-in folder, with the loaded plugin's tools callable in the same run."""

    plugins: SessionPlugins[DepsT]

    _loaded_in_run: dict[str, list[str]] = field(default_factory=dict[str, list[str]], init=False, repr=False)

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
            f'You can extend yourself: write a Pax plugin file into {self.plugins.plugins_dir}, '
            f'then call {LOAD_TOOL} with its name to use its tools right away.',
            name='guide',
            on_change='append',
        )

    def get_toolset(self) -> AbstractToolset[DepsT]:
        return self._toolset

    async def wrap_run(self, ctx: RunContext[DepsT], *, handler: WrapRunHandler) -> AgentRunResult[object]:
        try:
            return await handler()
        finally:
            # The next run binds what this one loaded as a plugin capability.
            self._loaded_in_run.pop(ctx.run_id or '', None)

    async def load_plugin(self, ctx: RunContext[DepsT], name: str) -> str:
        """Load, or load again, the Pax plugin in the drop-in plugins folder named `name` (its file name without `.py`).

        Its tools are callable from your next step; its instructions and hooks apply from the next prompt.
        """
        entry = next((entry for entry in self.plugins.entries() if entry.name == name), None)
        if entry is None or entry.path is None or entry.path.parent != self.plugins.plugins_dir:
            return f'No drop-in plugin named {name!r} in {self.plugins.plugins_dir}.'
        if not (_full_access(ctx) or ctx.tool_call_approved):
            raise ApprovalRequired()
        try:
            await self.plugins.reload(name)
        except PluginSettingsError:
            # Its message can quote a pasted secret.
            return f'{name} rejected its settings; nothing was loaded. /plugins shows why.'
        except (PluginError, ValueError) as exc:
            return f'{exc}\nNothing was loaded; fix the file and call {LOAD_TOOL} again.'
        self.plugins.append_instructions(name)
        self._loaded_in_run.setdefault(ctx.run_id or '', []).append(name)
        return f'Loaded {name}. Its tools are callable from your next step; its instructions and hooks from the next prompt.'

    def _toolsets(self, name: str) -> list[AbstractToolset[DepsT]]:
        return [
            toolset
            for capability in self.plugins.loaded_capabilities(name)
            if not hooks_tools(capability)
            and (toolset := capability.get_toolset()) is not None
            and isinstance(toolset, AbstractToolset)
        ]

    async def _loaded_this_run(self, ctx: RunContext[DepsT]) -> AbstractToolset[DepsT] | None:
        names = self._loaded_in_run.get(ctx.run_id or '', [])
        toolsets = [toolset for name in dict.fromkeys(names) for toolset in self._toolsets(name)]
        return CombinedToolset[DepsT](toolsets) if toolsets else None


def _full_access(ctx: RunContext[DepsT]) -> bool:
    """Whether the run binds `Permissions`, every one in `full` mode, and no active plan mode."""
    bound = [] if ctx.root_capability is None else list(parts(ctx.root_capability))
    modes = [part.mode_for(ctx) for part in bound if isinstance(part, Permissions)]
    planning = any(
        isinstance(part, PlanModeGuard) and (part.active(ctx) if callable(part.active) else part.active)
        for part in bound
    )
    return bool(modes) and all(mode == 'full' for mode in modes) and not planning
