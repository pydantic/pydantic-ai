from __future__ import annotations

import inspect
from collections.abc import Awaitable, Callable, Generator, Iterable, Sequence
from contextlib import AbstractContextManager, contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, TypeAlias

from pydantic_ai._capability_state import outside_for_run
from pydantic_ai._deferred_capabilities import registered_beneath, without_client_loads_of_host_only
from pydantic_ai._run_context import AgentDepsT, RunContext
from pydantic_ai.durable_exec._capability_operation import collect_capability_operations
from pydantic_ai.exceptions import UserError
from pydantic_ai.settings import ModelSettings
from pydantic_ai.toolsets import AbstractToolset, AgentToolset, CombinedToolset
from pydantic_ai.toolsets._dynamic import DynamicToolset

from .abstract import (
    AbstractCapability,
    CapabilityOrdering,
    _combination_roots,  # pyright: ignore[reportPrivateUsage]
    _repeated_id_message,  # pyright: ignore[reportPrivateUsage]
)
from .combined import CombinedCapability, deactivate_departed
from .wrapper import WrapperCapability

if TYPE_CHECKING:
    from pydantic import ValidationError

    from pydantic_ai.exceptions import ModelRetry
    from pydantic_ai.messages import ToolCallPart
    from pydantic_ai.tools import ToolDefinition

    from .abstract import RawToolArgs, ValidatedToolArgs, WrapToolExecuteHandler, WrapToolValidateHandler

CapabilityFunc: TypeAlias = Callable[
    [RunContext[AgentDepsT]],
    AbstractCapability[AgentDepsT] | None | Awaitable[AbstractCapability[AgentDepsT] | None],
]
"""A sync/async function which takes a run context and returns a capability."""


@dataclass
class DynamicCapability(AbstractCapability[AgentDepsT]):
    """A capability that builds another capability dynamically using a function that takes the run context.

    By default, the factory is called once per agent run, and the returned capability's
    [`for_run`][pydantic_ai.capabilities.AbstractCapability.for_run] is called from this one's.
    When nothing else supplies the run's workspace, the run calls the factory before any
    `for_run`, so a workspace capability it returns is attached in time for `for_run`. The returned
    capability's instructions, model settings, native tools, and hooks flow through
    normally; its toolset is exposed through a stable dynamic toolset contributed at
    agent construction time, which reuses the run's resolved capability instance.

    With `per_run_step=True`, the factory is also called again ahead of each run step,
    and may only return [on-demand capabilities](../capabilities/on-demand.md)
    (`defer_loading=True`, or a `CombinedCapability` of them). A capability that first
    appears at a later step joins the catalog as an appended change, and one that stops
    being returned leaves it the same way, unloaded if it was loaded; see
    [Capabilities that change during a run](../capabilities/on-demand.md#per-step).

    Under durable execution, a stable `id` is required on `DynamicCapability`: it
    names the durable units (activities/steps/tasks) that list and call the
    contributed tools. The factory itself runs in workflow/flow code, which durable
    engines re-execute on replay, recovery, or flow retry, so it must be
    deterministic given the run's dependencies; leave I/O to the toolset it
    returns, whose use is checkpointed inside the durable units. In-process
    engines (DBOS, Prefect) reuse the run's resolved capability inside those
    units; Temporal re-runs the factory inside its activities (the activity
    boundary can't carry the resolved instance).

    Pass a [`CapabilityFunc`][pydantic_ai.capabilities.CapabilityFunc] directly
    to `Agent(capabilities=[...])` or `agent.run(capabilities=[...])` and it
    will be wrapped in a `DynamicCapability` automatically.

    `defer_loading` on the wrapper itself is rejected because `for_run` replaces
    the wrapper with the factory's return value. Set it on the returned
    capability instead.
    For history replay, set a stable `id` on the capability the factory returns
    rather than on the wrapper.
    """

    capability_func: CapabilityFunc[AgentDepsT]
    """The function that takes the run context and returns a capability or `None`."""

    per_run_step: bool = field(default=False, kw_only=True)
    """Whether to call the function again ahead of each run step, like [`DynamicToolset(per_run_step=True)`][pydantic_ai.toolsets.DynamicToolset].

    The function may then only return on-demand capabilities (`defer_loading=True`), which join and
    leave the deferred capability catalog as the run goes. Returning the same instance as on the
    previous step keeps it, and the state and connections it holds.
    """

    def __post_init__(self) -> None:
        # Forwarding this to the returned capability would be ambiguous: the factory
        # may return None, or a capability that deliberately chose its own loading state/id.
        if self.defer_loading is True:
            raise UserError(
                '`defer_loading` is not supported on `DynamicCapability` — '
                'set it on the capability the factory returns instead.'
            )
        # Built eagerly: this single instance's identity is what durability engines register
        # against at agent construction and match at run time, so it must never fork.
        self._toolset = DynamicToolset(toolset_func=self._resolve_toolset, per_run_step=self.per_run_step, id=self.id)

    def get_toolset(self) -> DynamicToolset[AgentDepsT]:
        return self._toolset

    async def _resolve_toolset(self, ctx: RunContext[AgentDepsT]) -> AbstractToolset[AgentDepsT] | None:
        # Inside a run, `for_run` has already resolved this capability once: reuse that
        # instance so hooks, instructions, and tools all observe the same per-run state,
        # and so the factory keeps its once-per-run contract.
        resolved = self._resolved_in_run(ctx)
        if resolved is self:
            # `for_run` kept this capability as-is because the factory returned `None`.
            return None
        if isinstance(resolved, PerStepDynamicCapability):
            return await resolved.step_toolset(ctx)
        if isinstance(resolved, ResolvedDynamicCapability):
            return await _evaluate_agent_toolset(resolved.wrapped.get_toolset(), ctx)
        # No resolved instance to reuse: the toolset is being used standalone, or inside a
        # durable unit (activity) whose deserialized context carries no capability registry —
        # re-resolve the factory there, where its I/O is allowed.
        capability = await self._call(ctx)
        if capability is None:
            return None
        capability = await capability._for_run_keeping_authority(ctx)
        if self.per_run_step:
            # Checked as in the run, which a deterministic factory has already passed. Owned by the capabilities it
            # returned, as in the run, so their tools stay hidden until they're loaded.
            _check_per_step_capability(capability)
            capability = CombinedCapability[AgentDepsT]([capability])
        return await _evaluate_agent_toolset(capability.get_toolset(), ctx)

    def _resolved_in_run(self, ctx: RunContext[AgentDepsT]) -> AbstractCapability[AgentDepsT] | None:
        """What `for_run` resolved this capability to in the run's registry: its replacement, or itself, if found."""
        # Read via `__dict__` because contexts rehydrated across a durable boundary (e.g. `TemporalRunContext` inside
        # an activity) deliberately don't carry the registry and raise on regular attribute access.
        registry: dict[str, AbstractCapability[AgentDepsT]] = ctx.__dict__.get('capabilities') or {}
        for registered in registry.values():
            # A wrapper over a leaf is registered in its place, so the resolved instance can sit beneath wrappers.
            for capability in _wrapper_chain(registered):
                if capability is self or (
                    isinstance(capability, ResolvedDynamicCapability) and capability.dynamic_toolset is self._toolset
                ):
                    return capability
        return None

    async def _call_factory(self, ctx: RunContext[AgentDepsT]) -> AbstractCapability[AgentDepsT] | None:
        """Call the factory, without binding what it returns to the agent."""
        # The factory is this capability's code, so what it enqueues is held to this capability's authority. A context
        # already attributed stays as it is: under a `WrapperCapability` the run registers instead of this one, it's
        # the wrapper's, as in the rest of this capability's code.
        if ctx._own_capability() is None:  # pyright: ignore[reportPrivateUsage]
            ctx = ctx._attributed_to(self)  # pyright: ignore[reportPrivateUsage]
        # The factory isn't this capability's `for_run`, so it may use state on every step, the first one included.
        with outside_for_run():
            capability = self.capability_func(ctx)
            if inspect.isawaitable(capability):
                capability = await capability
        return capability

    async def _call(self, ctx: RunContext[AgentDepsT]) -> AbstractCapability[AgentDepsT] | None:
        """Call the factory and bind what it returns to the agent, without calling its `for_run`."""
        return _bind_returned(await self._call_factory(ctx), ctx)

    async def for_run(self, ctx: RunContext[AgentDepsT]) -> AbstractCapability[AgentDepsT]:
        if self.per_run_step:
            # Never called ahead of `for_run` (see `called_factories`): it's called once per step from here on.
            capability = PerStepDynamicCapability(
                wrapped=CombinedCapability[AgentDepsT]([]), dynamic_toolset=self.get_toolset(), source=self
            )
            await capability.for_run_step(ctx)
            return capability
        called = _called_factories.get()
        if called is not None and id(self) in called:
            # The run called the factory before selecting its workspace; see `called_factories`.
            capability = called.pop(id(self))
        else:
            capability = await self._call(ctx)
        if capability is None:
            return self
        return ResolvedDynamicCapability(
            wrapped=await capability._for_run_keeping_authority(ctx),
            dynamic_toolset=self.get_toolset(),
        )


@dataclass
class ResolvedDynamicCapability(WrapperCapability[AgentDepsT]):
    """The per-run replacement for a [`DynamicCapability`][pydantic_ai.capabilities.DynamicCapability].

    Delegates to the factory's resolved capability, except that the resolved capability's own
    toolset contribution is replaced by the `DynamicCapability`'s stable dynamic toolset — the
    one registered with any durable execution engine at agent construction time.
    """

    dynamic_toolset: DynamicToolset[AgentDepsT]

    def get_toolset(self) -> DynamicToolset[AgentDepsT]:
        return self.dynamic_toolset

    def get_ordering(self) -> CapabilityOrdering | None:
        # `CombinedCapability.for_run` re-sorts its (replaced) capabilities, so the resolved
        # capability's ordering constraints must survive the wrapper.
        return self.wrapped.get_ordering()


@dataclass
class PerStepDynamicCapability(ResolvedDynamicCapability[AgentDepsT]):
    """The per-run replacement for a [`DynamicCapability`][pydantic_ai.capabilities.DynamicCapability] with `per_run_step=True`.

    Wraps what the factory returned for the current step in a `CombinedCapability`, so hooks, model settings and
    tools reach the on-demand capabilities of the current step, each gated on whether it's loaded. `for_run_step`
    swaps them for the next step's and updates the run's capability registry in place, where the catalog, the
    `load_capability` tool and `RunContext.load_capability` look them up.
    """

    source: DynamicCapability[AgentDepsT] = field(kw_only=True, repr=False)
    _step: tuple[str | None, int] | None = field(default=None, init=False, repr=False)
    _returned: AbstractCapability[AgentDepsT] | None = field(default=None, init=False, repr=False)
    _toolset_of: AbstractCapability[AgentDepsT] | None = field(default=None, init=False, repr=False)
    _step_toolset: AbstractToolset[AgentDepsT] | None = field(default=None, init=False, repr=False)
    _owner: AbstractCapability[AgentDepsT] | None = field(default=None, init=False, repr=False)
    """The capability the first step's factory call was attributed to, which the later steps' calls are attributed to."""

    async def for_run_step(self, ctx: RunContext[AgentDepsT]) -> bool:
        """Call the factory for the step `ctx` is on, once per step, and return whether what it returned changed.

        The first call comes from `DynamicCapability.for_run`, before the run builds its registry from the tree.
        Later ones come from `refresh_per_step_capabilities`, which updates the registry for all of them at once.
        """
        step = (ctx.run_id, ctx.run_step)
        if step == self._step:
            return False
        first_step = self._step is None
        if first_step:
            # The first call runs as whatever the run knows the source by: an id'd `WrapperCapability` around it, say.
            self._owner = ctx._own_capability()  # pyright: ignore[reportPrivateUsage]
        else:
            # The refresh's context isn't attributed to anyone, so each later step keeps the first step's identity and
            # authority ceiling rather than switching to the source's own.
            ctx = ctx._attributed_to(self._owner)  # pyright: ignore[reportPrivateUsage]
        # Marked only once the factory has answered, so one that raises is called again by the next call on the step,
        # rather than leaving it to run on the previous step's capabilities.
        returned = await self.source._call_factory(ctx)  # pyright: ignore[reportPrivateUsage]
        if not first_step and returned is self._returned:
            # The same instance as on the previous step: keep it as resolved, with its state and connections.
            self._step = step
            return False
        resolved = await _resolve_returned(returned, ctx)
        if resolved is not None:
            _check_per_step_capability(resolved)
        # Registered on their own, so they carry the source's authority themselves, as the factory's one capability
        # does through the wrapper that stands in for it once per run.
        if (run_state := ctx._run_state) is not None:  # pyright: ignore[reportPrivateUsage]
            # The previous step's copies are gone, so an instance both steps resolved has one live copy again.
            run_state.retire(self.wrapped)
        self.wrapped = self.source._keep_authority(
            CombinedCapability[AgentDepsT]([resolved] if resolved is not None else [])
        )
        self._returned = returned
        self._step = step
        return True

    def _snapshot(
        self,
    ) -> tuple[AbstractCapability[AgentDepsT], tuple[str | None, int] | None, AbstractCapability[AgentDepsT] | None]:
        return self.wrapped, self._step, self._returned

    def _restore(
        self,
        state: tuple[
            AbstractCapability[AgentDepsT], tuple[str | None, int] | None, AbstractCapability[AgentDepsT] | None
        ],
    ) -> None:
        self.wrapped, self._step, self._returned = state

    async def step_toolset(self, ctx: RunContext[AgentDepsT]) -> AbstractToolset[AgentDepsT] | None:
        """The toolset of the current step's capabilities, the same instance until they change."""
        if self._toolset_of is not self.wrapped:
            wrapped = self.wrapped
            # Marked only once built, so a build that raises is retried rather than answered with the previous toolset.
            self._step_toolset = await _evaluate_agent_toolset(wrapped.get_toolset(), ctx)
            self._toolset_of = wrapped
        return self._step_toolset

    def get_model_settings(self) -> Callable[[RunContext[AgentDepsT]], ModelSettings]:
        # Collected once per run, so it reads the current step's capabilities when called rather than now.
        def model_settings(ctx: RunContext[AgentDepsT]) -> ModelSettings:
            settings = self.wrapped.get_model_settings()
            if callable(settings):
                return settings(ctx)
            return settings or ModelSettings()

        return model_settings

    def _call_wrapped(self) -> AbstractCapability[AgentDepsT]:
        """The capabilities the tool call being handled runs against: the ones pinned for it, if any, else this step's."""
        pinned = _pinned_per_step_capabilities.get()
        return pinned.get(id(self), self.wrapped) if pinned is not None else self.wrapped

    # The tool hooks go to the capabilities pinned for the call (see `pinned_per_step_capabilities`), so a call still
    # running when a later step swaps them keeps the hooks of the step it started on.

    async def before_tool_validate(
        self, ctx: RunContext[AgentDepsT], *, call: ToolCallPart, tool_def: ToolDefinition, args: RawToolArgs
    ) -> RawToolArgs:
        return await self._call_wrapped().before_tool_validate(ctx, call=call, tool_def=tool_def, args=args)

    async def after_tool_validate(
        self, ctx: RunContext[AgentDepsT], *, call: ToolCallPart, tool_def: ToolDefinition, args: ValidatedToolArgs
    ) -> ValidatedToolArgs:
        return await self._call_wrapped().after_tool_validate(ctx, call=call, tool_def=tool_def, args=args)

    async def wrap_tool_validate(
        self,
        ctx: RunContext[AgentDepsT],
        *,
        call: ToolCallPart,
        tool_def: ToolDefinition,
        args: RawToolArgs,
        handler: WrapToolValidateHandler,
    ) -> ValidatedToolArgs:
        return await self._call_wrapped().wrap_tool_validate(
            ctx, call=call, tool_def=tool_def, args=args, handler=handler
        )

    async def on_tool_validate_error(
        self,
        ctx: RunContext[AgentDepsT],
        *,
        call: ToolCallPart,
        tool_def: ToolDefinition,
        args: RawToolArgs,
        error: ValidationError | ModelRetry,
    ) -> ValidatedToolArgs:
        return await self._call_wrapped().on_tool_validate_error(
            ctx, call=call, tool_def=tool_def, args=args, error=error
        )

    async def before_tool_execute(
        self, ctx: RunContext[AgentDepsT], *, call: ToolCallPart, tool_def: ToolDefinition, args: ValidatedToolArgs
    ) -> ValidatedToolArgs:
        return await self._call_wrapped().before_tool_execute(ctx, call=call, tool_def=tool_def, args=args)

    async def after_tool_execute(
        self,
        ctx: RunContext[AgentDepsT],
        *,
        call: ToolCallPart,
        tool_def: ToolDefinition,
        args: ValidatedToolArgs,
        result: Any,
    ) -> Any:
        return await self._call_wrapped().after_tool_execute(
            ctx, call=call, tool_def=tool_def, args=args, result=result
        )

    async def wrap_tool_execute(
        self,
        ctx: RunContext[AgentDepsT],
        *,
        call: ToolCallPart,
        tool_def: ToolDefinition,
        args: ValidatedToolArgs,
        handler: WrapToolExecuteHandler,
    ) -> Any:
        return await self._call_wrapped().wrap_tool_execute(
            ctx, call=call, tool_def=tool_def, args=args, handler=handler
        )

    async def on_tool_execute_error(
        self,
        ctx: RunContext[AgentDepsT],
        *,
        call: ToolCallPart,
        tool_def: ToolDefinition,
        args: ValidatedToolArgs,
        error: Exception,
    ) -> Any:
        return await self._call_wrapped().on_tool_execute_error(
            ctx, call=call, tool_def=tool_def, args=args, error=error
        )


_pinned_per_step_capabilities: ContextVar[dict[int, AbstractCapability[Any]] | None] = ContextVar(
    '_pinned_per_step_capabilities', default=None
)


def pinned_per_step_capabilities(capabilities: Iterable[AbstractCapability[Any]]) -> AbstractContextManager[None]:
    """Pin what each `DynamicCapability(per_run_step=True)` among `capabilities` returned for the current step.

    Taken when a realtime session's tool call starts and entered around its handling, so the call's tool hooks are
    those of the step it started on, as in a run, whose steps never overlap, even if a later step's refresh swaps
    the capabilities while it runs.
    """
    pinned = {id(cap): cap.wrapped for cap in capabilities if isinstance(cap, PerStepDynamicCapability)}
    return _pinning(pinned)


@contextmanager
def _pinning(pinned: dict[int, AbstractCapability[Any]]) -> Generator[None]:
    token = _pinned_per_step_capabilities.set(pinned)
    try:
        yield
    finally:
        _pinned_per_step_capabilities.reset(token)


def _check_per_step_capability(capability: AbstractCapability[Any]) -> None:
    """Reject what a per-step factory can't return.

    An always-on capability, and contributions the run only collects when it starts: native tools, toolset wrappers
    (an approval or filtering policy would silently not apply to tools that appear later), and durable operations,
    which a durable engine registers when the agent is built.
    """
    for branch in _combination_roots(capability):
        name = f'{type(branch).__name__}(id={branch.id!r})'
        if branch.defer_loading is not True:
            raise UserError(
                f'A `DynamicCapability` with `per_run_step=True` can only return on-demand capabilities, '
                f'but it returned {name} without `defer_loading=True`.'
            )
        if branch.get_native_tools():
            unsupported = 'native tools'
        elif branch.get_wrapper_toolset(CombinedToolset[Any]([])) is not None:
            unsupported = 'a toolset wrapper (`get_wrapper_toolset`)'
        elif any(collect_capability_operations(leaf) for leaf in [branch, *registered_beneath(branch)]):
            unsupported = 'durable operations'
        else:
            continue
        raise UserError(
            f'A `DynamicCapability` with `per_run_step=True` does not support {unsupported} yet, '
            f'but it returned {name} with them.'
        )


def _register_beneath(
    registry: dict[str, AbstractCapability[Any]],
    refreshed: list[tuple[PerStepDynamicCapability[Any], list[AbstractCapability[Any]]]],
) -> None:
    """Replace what each refreshed capability registered beneath itself before with what it registers now, in place.

    All of them at once, so the ids are checked against what every capability registers on this step, not against
    what another factory returned on the previous one. The new entries take the place of the old ones, right after
    the capability that registers them, so the catalog keeps its order when nothing changed.
    """
    # Imported here: the agent module imports this one.
    from pydantic_ai.agent import _synthetic_capability_id  # pyright: ignore[reportPrivateUsage]

    stale = [old for _, previous in refreshed for old in previous]
    others = {key: cap for key, cap in registry.items() if not any(cap is old for old in stale)}
    current = [(capability, registered_beneath(capability)) for capability, _ in refreshed]
    taken = _check_ids(others, current)
    entries: list[tuple[PerStepDynamicCapability[Any], dict[str, AbstractCapability[Any]]]] = []
    for capability, caps in current:
        beneath: dict[str, AbstractCapability[Any]] = {}
        for cap in caps:
            key = cap.id or _synthetic_capability_id(type(cap), taken=taken)
            taken.add(key)
            beneath[key] = cap
        entries.append((capability, beneath))
    registry.clear()
    for key, cap in others.items():
        registry[key] = cap
        for capability, beneath in entries:
            if cap is capability:
                registry.update(beneath)


def _check_ids(
    registered: dict[str, AbstractCapability[Any]],
    current: Sequence[tuple[PerStepDynamicCapability[Any], list[AbstractCapability[Any]]]],
) -> set[str]:
    """Check the ids of the capabilities the factories returned, and return every key and explicit id now taken.

    Unlike when the run starts, a class's default `id` can't repeat: the run combines such repeats into one when it
    starts, but nothing combines them mid-run, so a repeat would leave both capabilities in the run under one
    registry entry.
    """
    # Imported here: the agent module imports this one.
    from pydantic_ai.agent import _validate_capability_ids  # pyright: ignore[reportPrivateUsage]

    returned = [cap for _, caps in current for cap in caps]
    taken = registered.keys() | _validate_capability_ids([*registered.values(), *returned])
    owners = dict(registered)
    for capability_id, cap in [(cap.id, cap) for cap in returned if cap.id is not None]:
        if (owner := owners.get(capability_id)) is not None:
            raise UserError(_repeated_id_message(capability_id, [owner, cap]))
        owners[capability_id] = cap
    return taken


async def refresh_per_step_capabilities(ctx: RunContext[AgentDepsT]) -> None:
    """Call the factory of each `DynamicCapability(per_run_step=True)` in the run for the step `ctx` is on."""
    per_step = [cap for cap in ctx.capabilities.values() if isinstance(cap, PerStepDynamicCapability)]
    if not per_step:
        return
    previous = [registered_beneath(capability) for capability in per_step]
    saved = [capability._snapshot() for capability in per_step]  # pyright: ignore[reportPrivateUsage]
    refreshed: list[tuple[PerStepDynamicCapability[AgentDepsT], list[AbstractCapability[Any]]]] = []
    try:
        for capability, registered in zip(per_step, previous):
            if await capability.for_run_step(ctx):
                refreshed.append((capability, registered))
        if refreshed:
            _register_beneath(ctx.capabilities, refreshed)
    except BaseException:
        # Not left installed and marked as refreshed with the registry still on the previous step's capabilities:
        # a later call on this step would skip the check and run what was refused.
        for capability, state in zip(per_step, saved):
            capability._restore(state)  # pyright: ignore[reportPrivateUsage]
        raise
    if refreshed:
        # The step no longer has a capability a factory stopped returning: one that was active stops being active here,
        # before the step's toolsets are prepared without it.
        await deactivate_departed(ctx)
    # A capability only application code can load can join the registry on any step, so a client's load of it is
    # dropped from the history here, as the run drops those of the ones registered when it starts, before what's
    # loaded is read from it. On every step, not only one that changed the registry: a realtime session reads its
    # history afresh before each. In place: every copy of the context shares the history. Keeping every message in
    # its place: the run has noted positions in it, like where its new messages start.
    filtered = without_client_loads_of_host_only(ctx.messages, ctx.capabilities, keep_positions=True)
    if filtered is not ctx.messages:
        ctx.messages[:] = filtered


def has_per_step_capabilities(capabilities: Iterable[AbstractCapability[Any]]) -> bool:
    """Whether any of `capabilities` is a `DynamicCapability(per_run_step=True)` resolved for a run."""
    return any(isinstance(cap, PerStepDynamicCapability) for cap in capabilities)


def _wrapper_chain(capability: AbstractCapability[AgentDepsT]) -> Generator[AbstractCapability[AgentDepsT]]:
    """`capability`, then each capability held by the chain of wrappers it starts."""
    while True:
        yield capability
        if not isinstance(capability, WrapperCapability):
            return
        capability = capability.wrapped


def _bind_returned(
    capability: AbstractCapability[AgentDepsT] | None, ctx: RunContext[AgentDepsT]
) -> AbstractCapability[AgentDepsT] | None:
    """Bind what a capability function returned to the run's agent, without calling its `for_run`."""
    if capability is None:
        return None
    assert ctx.agent is not None, 'CapabilityFunc requires an agent run context'
    # The factory's capability keeps its own authority through its lifecycle hooks, as any other does.
    return capability._keep_authority(capability.for_agent(ctx.agent))  # pyright: ignore[reportPrivateUsage]


async def _resolve_returned(
    capability: AbstractCapability[AgentDepsT] | None, ctx: RunContext[AgentDepsT]
) -> AbstractCapability[AgentDepsT] | None:
    """Bind what a capability function returned to the run's agent, and resolve it for the run."""
    capability = _bind_returned(capability, ctx)
    if capability is None:
        return None
    return await capability._for_run_keeping_authority(ctx)  # pyright: ignore[reportPrivateUsage]


async def _evaluate_agent_toolset(
    toolset: AgentToolset[AgentDepsT] | None, ctx: RunContext[AgentDepsT]
) -> AbstractToolset[AgentDepsT] | None:
    """Normalize a capability's toolset contribution: evaluate the toolset-*function* arm with the run context."""
    if toolset is None or isinstance(toolset, AbstractToolset):
        # Pyright can't narrow Callable type aliases out of unions after an isinstance check
        return toolset  # pyright: ignore[reportUnknownVariableType]
    resolved: AbstractToolset[AgentDepsT] | None | Awaitable[AbstractToolset[AgentDepsT] | None] = toolset(ctx)
    if inspect.isawaitable(resolved):
        resolved = await resolved
    return resolved


_called_factories: ContextVar[dict[int, AbstractCapability[Any] | None] | None] = ContextVar(
    '_called_factories', default=None
)


@contextmanager
def called_factories(called: dict[int, AbstractCapability[Any] | None]) -> Generator[None]:
    """Have each `DynamicCapability` keyed (by `id`) in `called` take its factory's result from it, once.

    The run calls the factories before selecting its workspace, so a workspace one returns is attached
    before any `for_run`; the `for_run` calls inside this block then reuse those results, keeping
    the factory's once-per-run contract.
    """
    token = _called_factories.set(called)
    try:
        yield
    finally:
        _called_factories.reset(token)


def wrap_capability_funcs(
    capabilities: Sequence[AbstractCapability[AgentDepsT] | CapabilityFunc[AgentDepsT]] | None,
) -> list[AbstractCapability[AgentDepsT]]:
    """Wrap any [`CapabilityFunc`][pydantic_ai.capabilities.CapabilityFunc] entries in a `DynamicCapability`."""
    if not capabilities:
        return []
    return [cap if isinstance(cap, AbstractCapability) else DynamicCapability(cap) for cap in capabilities]
