"""Let the model load a drop-in plugin it just wrote, and call its tools in the same run.

`LoadAuthoredPlugin` gives the model `load_plugin(name)`. It loads (or reloads) a plugin file in Pax's drop-in
folder through `SessionPlugins.reload_here`, the path `/plugins reload NAME` takes in this session only, so a
failure leaves the session as it was and other live sessions are untouched. Then:

- The run that loaded it can call its tools from the next model request: a per-step dynamic toolset serves the
  toolsets of the plugins this run loaded, except a capability that hooks the run (not `is_plain`), lowers its
  authority, has an `id`, loads on demand or `requires` another, whose tools wait for the next prompt, bound as its own.
  Core binds capabilities once per run, so the plugin's instructions and hooks wait for the next prompt.
- From the next prompt, plain instruction-only capabilities join the deferred plugin group. Other eligible plain
  capabilities keep `AppendedInstructions`; one that hooks the run binds as itself.

Agent-written code runs as the user, so unless every bound `Permissions` is in `full` mode and plan mode is off, the
call is held for approval (`require_tool_approval`), ahead of any `Permissions` rule: the TUI asks, and a headless run, which nobody can ask, denies it.
"""

import asyncio
from collections.abc import Callable
from contextlib import AsyncExitStack, suppress
from dataclasses import dataclass, field
from functools import partial
from pathlib import Path
from typing import TYPE_CHECKING, Any, Generic, TypeAlias

from anyio import CancelScope, to_thread

from pydantic_ai import AgentRunResult, ModelRetry, RunContext
from pydantic_ai.capabilities import AbstractCapability, CapabilityOrdering
from pydantic_ai.capabilities.abstract import (
    _EXECUTED_ARGS_HOOKS,  # pyright: ignore[reportPrivateUsage]
    WrapRunHandler,
    _overrides_any,  # pyright: ignore[reportPrivateUsage]
)
from pydantic_ai.messages import InstructionPart, ToolCallPart
from pydantic_ai.tools import ToolDefinition
from pydantic_ai.toolsets import AbstractToolset, CombinedToolset, DynamicToolset, FunctionToolset, WrapperToolset
from pydantic_ai.toolsets.abstract import ToolsetTool
from pydantic_ai_harness.permissions import Permissions
from pydantic_ai_harness.plan_mode import PlanModeGuard
from pydantic_ai_pax.plugins import DepsT, LoadedPlugin, PluginError, PluginSettingsError, TurnStart
from pydantic_ai_pax.plugins.appended_instructions import is_plain
from pydantic_ai_pax.plugins.compatibility import parts
from pydantic_ai_pax.plugins.loader import SessionPlugins, plugin_handles
from pydantic_ai_pax.runtime.permissions import require_tool_approval

if TYPE_CHECKING:
    from pydantic_ai.durable_exec import DurabilityEngineSpec

LOAD_TOOL = 'load_plugin'


_StepRequest: TypeAlias = tuple[RunContext[DepsT], asyncio.Future[AbstractToolset[DepsT]]]


@dataclass
class _Owned(Generic[DepsT]):
    """A toolset entered, stepped, and exited in a task of its own, so one owning a task group closes from any step."""

    step: AbstractToolset[DepsT]
    _requests: asyncio.Queue[_StepRequest[DepsT] | None] = field(
        default_factory=asyncio.Queue[_StepRequest[DepsT] | None], init=False, repr=False
    )
    _task: asyncio.Task[None] = field(init=False, repr=False)
    _active: asyncio.Future[AbstractToolset[DepsT]] | None = field(default=None, init=False, repr=False)
    _cancelling_step: bool = field(default=False, init=False, repr=False)

    @classmethod
    async def enter(cls, toolset: AbstractToolset[DepsT], ctx: RunContext[DepsT]) -> '_Owned[DepsT]':
        owned = cls(toolset)
        ready: asyncio.Future[None] = asyncio.get_running_loop().create_future()
        owned._task = asyncio.create_task(owned._hold(toolset, ctx, ready), name='pax-plugin-toolset')
        error: asyncio.CancelledError | None = None
        try:
            await asyncio.wait([ready, owned._task], return_when=asyncio.FIRST_COMPLETED)
        except asyncio.CancelledError as exc:
            error = exc
        if error is not None:
            # Cancelled: close what started, or stop the start, before giving up.
            try:
                owned._requests.put_nowait(None)
                if not ready.done():
                    owned._task.cancel()
                await cls._settled(owned._task)
                raise error
            finally:
                del error
        if not ready.done():
            owned._task.result()  # Raises what failed the start.
        return owned

    async def _hold(self, toolset: AbstractToolset[DepsT], ctx: RunContext[DepsT], ready: asyncio.Future[None]) -> None:
        entered = await toolset.for_run(ctx)
        async with entered:
            self.step = entered
            ready.set_result(None)
            while (pending := await self._requests.get()) is not None:
                step_ctx, reply = pending
                if reply.cancelled():
                    continue
                self._active = reply
                try:
                    # Runs in the owner task's context from `enter()` (as `for_run` already did), not the step task's;
                    # ship `copy_context()` with the request if step-time contextvars or OTel spans ever need to follow.
                    self.step = await self.step.for_run_step(step_ctx)
                except Exception as exc:  # noqa: BLE001 -- forward any step error to the caller.
                    reply.set_exception(exc)
                except asyncio.CancelledError as exc:
                    if not self._cancelling_step or self._task.cancelling() > 1:
                        raise
                    reply.set_exception(exc)
                else:
                    reply.set_result(self.step)
                finally:
                    self._active = None
                    if self._cancelling_step:
                        self._cancelling_step = False
                        self._task.uncancel()

    async def for_run_step(self, ctx: RunContext[DepsT]) -> AbstractToolset[DepsT]:
        reply: asyncio.Future[AbstractToolset[DepsT]] = asyncio.get_running_loop().create_future()
        self._requests.put_nowait((ctx, reply))
        error: asyncio.CancelledError | None = None
        try:
            await asyncio.wait([reply, self._task], return_when=asyncio.FIRST_COMPLETED)
        except asyncio.CancelledError as exc:
            error = exc
        if error is not None:
            try:
                if not reply.done() and self._active is not reply:
                    reply.cancel()
                elif not reply.done():
                    self._cancelling_step = True
                    self._task.cancel()
                    await self._wait_shielded(reply, self._task)
                with suppress(asyncio.InvalidStateError, asyncio.CancelledError):
                    reply.exception()
                raise error
            finally:
                del error
        if not reply.done():
            try:
                self._task.result()
            except asyncio.CancelledError as exc:
                raise RuntimeError('plugin toolset owner ended') from exc
            raise RuntimeError('plugin toolset owner ended')
        return reply.result()

    async def close(self) -> None:
        if self._task.done():
            with suppress(asyncio.CancelledError):
                self._task.exception()
            return
        self._requests.put_nowait(None)
        await self._settled(self._task)
        self._task.result()

    @staticmethod
    async def _wait_shielded(*futures: asyncio.Future[Any]) -> asyncio.CancelledError | None:
        """Wait until one of `futures` finishes without cancelling them; return any cancellation that arrived."""
        cancelled: asyncio.CancelledError | None = None
        while not any(future.done() for future in futures):
            try:
                # Shielded so a cancelled `anyio` scope doesn't re-cancel each wait; a task cancel still lands here.
                with CancelScope(shield=True):
                    await asyncio.wait(futures, return_when=asyncio.FIRST_COMPLETED)
            except asyncio.CancelledError as exc:
                cancelled = exc
        return cancelled

    @classmethod
    async def _settled(cls, task: asyncio.Task[None]) -> None:
        """Wait for `task` to finish without cancelling it, then re-raise a cancellation that arrived meanwhile."""
        cancelled = await cls._wait_shielded(task)
        try:
            # Read the outcome so asyncio logs nothing and the task drops its traceback; `close` re-raises it.
            with suppress(asyncio.CancelledError):
                task.exception()
            if cancelled is not None:
                raise cancelled
        finally:
            del cancelled  # Breaks the frame <-> traceback cycle.


@dataclass
class _Served(AbstractToolset[DepsT]):
    """A run's served toolsets: each prepared and entered as its plugin loads, and exited once withdrawn."""

    serving: Callable[[], list[AbstractToolset[DepsT]]]
    # Each served toolset and the owner task managing its run/step lifecycle.
    _active: list[tuple[AbstractToolset[DepsT], _Owned[DepsT]]] = field(
        default_factory=list[tuple[AbstractToolset[DepsT], _Owned[DepsT]]],
        init=False,
        repr=False,
    )

    @property
    def id(self) -> str | None:
        return None

    async def for_run(self, ctx: RunContext[DepsT]) -> AbstractToolset[DepsT]:
        return self

    async def enter(self, toolset: AbstractToolset[DepsT], ctx: RunContext[DepsT]) -> None:
        owned = await _Owned[DepsT].enter(toolset, ctx)
        self._active.append((toolset, owned))

    async def for_run_step(self, ctx: RunContext[DepsT]) -> AbstractToolset[DepsT]:
        serving = self.serving()
        withdrawn = [kept for kept in self._active if not any(kept[0] is toolset for toolset in serving)]
        self._active = [kept for kept in self._active if kept not in withdrawn]
        await self._exit_all(withdrawn)
        for _, owned in self._active:
            await owned.for_run_step(ctx)
        return self

    async def __aexit__(self, *args: Any) -> bool | None:
        active, self._active = self._active, []
        await self._exit_all(active)
        return None

    @staticmethod
    async def _exit_all(
        active: list[tuple[AbstractToolset[DepsT], _Owned[DepsT]]],
    ) -> None:
        """Exit each entered toolset, latest first, even if an earlier exit raises."""
        async with AsyncExitStack() as stack:
            for _, owned in active:
                stack.push_async_callback(owned.close)

    def _combined(self) -> CombinedToolset[DepsT]:
        return CombinedToolset[DepsT]([owned.step for _, owned in self._active])

    async def get_tools(self, ctx: RunContext[DepsT]) -> dict[str, ToolsetTool[DepsT]]:
        return await self._combined().get_tools(ctx)

    async def call_tool(
        self, name: str, tool_args: dict[str, Any], ctx: RunContext[DepsT], tool: ToolsetTool[DepsT]
    ) -> Any:
        return await self._combined().call_tool(name, tool_args, ctx, tool)


@dataclass
class _ToolsOnly(WrapperToolset[DepsT]):
    """The tools alone, while their plugin stays loaded: instructions arrive with its binding on the next prompt.

    `_Served` never asks it for instructions; anyone exposing a `_ToolsOnly` elsewhere must keep that, or the
    plugin's instructions would be sent twice.
    """

    loaded: Callable[[], bool]

    async def get_tools(self, ctx: RunContext[DepsT]) -> dict[str, ToolsetTool[DepsT]]:
        return await super().get_tools(ctx) if self.loaded() else {}

    async def call_tool(
        self, name: str, tool_args: dict[str, Any], ctx: RunContext[DepsT], tool: ToolsetTool[DepsT]
    ) -> Any:
        if not self.loaded():
            raise ModelRetry(f'{name} is no longer available: its plugin was unloaded.')
        return await super().call_tool(name, tool_args, ctx, tool)


@dataclass
class LoadAuthoredPlugin(AbstractCapability[DepsT]):
    """`load_plugin(name)` over `plugins`' drop-in folder, with the loaded plugin's tools callable in the same run."""

    plugins: SessionPlugins[DepsT]

    # Per run, each plugin it loaded: the `LoadedPlugin` its toolsets came from, and the tools served for it.
    _loaded_in_run: dict[str, dict[str, tuple[LoadedPlugin[DepsT] | None, _ToolsOnly[DepsT]]]] = field(
        default_factory=dict[str, dict[str, tuple[LoadedPlugin[DepsT] | None, _ToolsOnly[DepsT]]]],
        init=False,
        repr=False,
    )
    _bound_at_start: dict[str, frozenset[str]] = field(
        default_factory=dict[str, frozenset[str]], init=False, repr=False
    )
    # Per run, the `load_plugin` calls held for the host-code question, by call id, with the file each was held for.
    _held: dict[str, dict[str, Path]] = field(default_factory=dict[str, dict[str, Path]], init=False, repr=False)
    _served: dict[str, _Served[DepsT]] = field(default_factory=dict[str, _Served[DepsT]], init=False, repr=False)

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
            f'and call {LOAD_TOOL} with its name; loading asks the user first unless permissions are full '
            'and plan mode is off, '
            'and its tools are callable from your next step.',
            name='guide',
            on_change='append',
        )

    def get_toolset(self) -> AbstractToolset[DepsT]:
        return self._toolset

    def get_ordering(self) -> CapabilityOrdering:
        # Outside `Permissions`, so its hold comes first.
        return CapabilityOrdering(wraps=[Permissions])

    def durable_unsupported_reason(self, spec: 'DurabilityEngineSpec') -> str | None:
        """Refuse every durable engine: `load_plugin` reads the plugins this run loaded and the tasks serving them.

        Both are live per-run handles, kept by run id, that a durable unit can neither record nor rebuild.
        """
        return (
            'plugins loaded into the live session, and the tasks serving their tools, cannot survive '
            f'{spec.durable_unit_noun} replay or worker restart'
        )

    @property
    def _can_change_executed_args(self) -> bool:
        # These execute hooks hand the arguments on unchanged.
        return _overrides_any(self, LoadAuthoredPlugin, _EXECUTED_ARGS_HOOKS)

    async def before_tool_execute(
        self, ctx: RunContext[DepsT], *, call: ToolCallPart, tool_def: ToolDefinition, args: dict[str, Any]
    ) -> dict[str, Any]:
        if tool_def.capability_id != self.id or call.tool_name != LOAD_TOOL:
            return args
        if not ctx.tool_call_approved:
            # A new call: a hold left by an earlier call with a reused id doesn't carry over.
            self._held.get(ctx.run_id or '', {}).pop(call.tool_call_id, None)
        if (
            isinstance(name := args.get('name'), str)
            and not isinstance(path := await self._found(name), str)
            and self._held_policy(name, self._mine(ctx.run_id or '', name)) is None
        ):
            self._approve(ctx, path)
        return args

    def _approve(self, ctx: RunContext[DepsT], path: Path) -> None:
        """Hold the call for the host-code question unless the user approved this hold of `path`.

        Full access skips it: every bound `Permissions` in `full` mode, and no active plan mode.

        Only a hold of ours counts, so an approval another rule asked for can't stand in for it.
        """
        held = self._held.setdefault(ctx.run_id or '', {})
        call_id = ctx.tool_call_id or ''
        if ctx.tool_call_approved and held.get(call_id) == path:
            return
        bound = [] if ctx.root_capability is None else list(parts(ctx.root_capability))
        modes = [part.mode_for(ctx) for part in bound if isinstance(part, Permissions)]
        planning = any(isinstance(part, PlanModeGuard) and part.is_active(ctx) for part in bound)
        if modes and all(mode == 'full' for mode in modes) and not planning:
            return
        held[call_id] = path
        raise require_tool_approval(
            # The warning first, so a long name can't push it out of view; escaped, so invisible marks show.
            'Runs Python inside Pax, as you, with your environment, from the plugin file '
            f'{path.name.encode("unicode_escape").decode()}.'
        )

    async def wrap_run(self, ctx: RunContext[DepsT], *, handler: WrapRunHandler) -> AgentRunResult[object]:
        run = ctx.run_id or ''
        # What the run binds as it starts: its tools stay in the run, so a new version's would clash.
        self._bound_at_start[run] = self.plugins.loaded_names()
        try:
            return await handler()
        finally:
            # The next run binds what this one loaded as a plugin capability.
            for runs in (self._loaded_in_run, self._bound_at_start, self._held):
                runs.pop(run, None)
            # Exits what a load started even if the run ended before its next step served it.
            if (served := self._served.pop(run, None)) is not None:
                await served.__aexit__(None, None, None)

    async def load_plugin(self, ctx: RunContext[DepsT], name: str) -> str:
        """Load, or load again, the Pax plugin in the drop-in plugins folder named `name` (its file name without `.py`).

        Its tools are callable from your next step; its instructions and hooks apply from the next prompt.
        """
        if isinstance(path := await self._found(name), str):
            return path
        run = ctx.run_id or ''
        mine = self._mine(run, name)
        # Before the host-code question: the user isn't asked about a load that can't happen.
        if (why := self._held_policy(name, mine)) is not None:
            return f'{why} Nothing was loaded.'
        # Again here: a file written after `before_tool_execute` found none still loads only with approval.
        self._approve(ctx, path)
        self._held.get(run, {}).pop(ctx.tool_call_id or '', None)
        # Checked again under the reload lock, against what this run loaded before the pop below.
        refuse = partial(self._held_policy, name, mine)
        # Reloading unloads it first, so the tools this run served for it go now, whether or not the new file loads.
        loaded = self._loaded_in_run.setdefault(run, {})
        loaded.pop(name, None)
        try:
            await self.plugins.reload_here(name, by=self, refuse=refuse, path=path)
        except PluginSettingsError:
            # Its message can quote a pasted secret.
            return f'{name} rejected its settings; nothing was loaded. /plugins shows why.'
        except PluginError as exc:
            return f'{exc}\nNothing was loaded; fix the file and call {LOAD_TOOL} again.'
        except ValueError as exc:
            # Refused as it stands (off, shared): the file isn't the problem.
            return f'{exc} Nothing was loaded.'
        if name in self._bound_at_start.get(run, ()):
            return f'Reloaded {name}. Its new version applies from the next prompt; this one keeps the old.'
        self.plugins.append_instructions(name)
        toolsets = self._toolsets(name)
        plugin = self.plugins.loaded(name)
        loaded[name] = (
            plugin,
            _ToolsOnly[DepsT](CombinedToolset[DepsT](toolsets), partial(self._still_loaded, name, plugin)),
        )
        if not toolsets:
            return f'Loaded {name}. Its tools, instructions and hooks apply from the next prompt.'
        # One per run, so the factory result stays the same and each served toolset is prepared only once.
        served = self._served.setdefault(run, _Served[DepsT](partial(self._serving, run)))
        try:
            await served.enter(loaded[name][1], ctx)
        except Exception as exc:  # noqa: BLE001 -- a plugin's toolset can raise anything as it starts.
            # Not served: the run goes on, and the model can fix the file.
            del loaded[name]
            # Only the type: the message can quote a secret from the plugin's settings.
            return f'Loaded {name}, but its tools failed to start ({type(exc).__name__}).\nFix the file and call {LOAD_TOOL} again.'
        return f'Loaded {name}. Its tools are callable from your next step; its instructions and hooks from the next prompt.'

    async def _found(self, name: str) -> str | Path:
        """The drop-in file of its own named `name`, or why there is none."""
        entry = next((entry for entry in self.plugins.entries() if entry.name == name), None)
        path = None if entry is None else entry.path
        if path is None or not await to_thread.run_sync(_drop_in, path, self.plugins.plugins_dir):
            return f'No drop-in plugin named {name!r} in {self.plugins.plugins_dir}.'
        return path

    def _mine(self, run: str, name: str) -> LoadedPlugin[DepsT] | None:
        """The `LoadedPlugin` run `run` loaded as `name`: it enforces nothing yet, so the run may load it again."""
        return self._loaded_in_run.get(run, {}).get(name, (None,))[0]

    def _held_policy(self, name: str, mine: LoadedPlugin[DepsT] | None) -> str | None:
        """Why `name` is left to the user, if loaded (not as `mine`) with a policy: run hooks or a `turn_start` handler.

        A `turn_start` handler can refuse a prompt. Reloading unloads it first and puts it last, so a broken or reordered
        one would drop the policy it enforces.
        """
        loaded = self.plugins.loaded(name)
        if loaded is None or loaded is mine:
            return None
        if plugin_handles(loaded, TurnStart) or not all(is_plain(capability) for capability in loaded.capabilities):
            return f'{name} may enforce a policy, so only the user reloads it, with /plugins reload {name}.'
        return None

    def _still_loaded(self, name: str, loaded: LoadedPlugin[DepsT] | None) -> bool:
        return self.plugins.loaded(name) is loaded

    def _toolsets(self, name: str) -> list[AbstractToolset[DepsT]]:
        loaded = self.plugins.loaded(name)
        return [
            toolset if isinstance(toolset, AbstractToolset) else DynamicToolset[DepsT](toolset)
            for capability in (() if loaded is None else loaded.capabilities)
            # One that hooks the run, or has a part that limits its authority, has an id (served by this loader, its
            # tools would lose the owner rules match), loads on demand or requires another, waits.
            if is_plain(capability)
            and not any(
                # Lowered by the class or by `with_authority`; #16600 tracks a public accessor.
                part._effective_authority != 'operator'
                or part.id is not None
                or part.defer_loading
                or ((ordering := part.get_ordering()) is not None and ordering.requires)
                for part in parts(capability)
            )
            and (toolset := capability.get_toolset()) is not None
        ]

    async def _loaded_this_run(self, ctx: RunContext[DepsT]) -> AbstractToolset[DepsT] | None:
        run = ctx.run_id or ''
        return self._served.get(run)

    def _serving(self, run: str) -> list[AbstractToolset[DepsT]]:
        return [tools for _, tools in self._loaded_in_run.get(run, {}).values() if tools.loaded()]


def _drop_in(path: Path, folder: Path) -> bool:
    """Whether `path` is a regular file of its own in `folder`, not a link to code elsewhere or a pipe."""
    return not path.is_symlink() and path.is_file() and path.resolve().parent == folder.resolve()
