from __future__ import annotations as _annotations

from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from .durable_exec import BaseDurabilityCapability, DurabilityEngineSpec

__all__ = ('RunDurability',)


class RunDurability:
    """How the durable engine running this code runs it, through [`RunContext.durability`][pydantic_ai.tools.RunContext.durability].

    For capabilities that adapt to durable execution without knowing which engine runs them: each property answers a
    question about the code being run, not about the engine's name. Outside a durable workflow or flow, and inside the
    Temporal activities and DBOS steps where tools and model requests run, `active` is `False` and every property has
    its neutral value, as for a run that isn't durable. A Prefect task inherits its flow's context, so `active` is
    `True` inside one too, as is [`RunContext.in_durable_context`][pydantic_ai.tools.RunContext.in_durable_context].

    The engine is the run's durability capability, found in the agent's capabilities or those passed to
    `run(capabilities=...)`. Unlike [`RunContext.in_durable_context`][pydantic_ai.tools.RunContext.in_durable_context],
    which only considers the agent's own, `active` also counts one passed for the run.

    The framework builds it for each run: read it from `ctx.durability` rather than constructing one.
    """

    __slots__ = ('_capability',)

    def __init__(self, capability: BaseDurabilityCapability[Any] | None, /) -> None:
        self._capability = capability

    @property
    def _spec(self) -> DurabilityEngineSpec | None:
        """The engine's spec when this code runs in its durable workflow or flow, else `None`."""
        capability = self._capability
        return capability.engine_spec if capability is not None and capability.in_durable_context else None

    @property
    def active(self) -> bool:
        """Whether this code runs inside a durable workflow or flow, where it must be deterministic.

        On an engine that runs that code once, like Prefect, it's still `True`: see `replays_code`.
        """
        return self._spec is not None

    @property
    def replays_code(self) -> bool:
        """Whether the engine runs this code again on recovery, so anything that depends on elapsed time could diverge."""
        return (spec := self._spec) is not None and spec.replays_orchestrator_code

    @property
    def thread_wakeable_loop(self) -> bool:
        """Whether another thread can wake this code's event loop, as with `asyncio.run_coroutine_threadsafe`.

        `False` where the engine drives the loop itself, like a Temporal workflow's: code there must not wait on work
        that completes from another thread.
        """
        return (spec := self._spec) is None or spec.thread_wakeable_loop

    @property
    def suspends_by_ending_run(self) -> bool:
        """Whether the engine suspends a run by ending it, which cancels any task the run still has running."""
        return (spec := self._spec) is not None and bool(spec.control_flow_error_types)

    @property
    def waits_for_external_events(self) -> bool:
        """Whether a run can wait here for an external event, such as an approval or an answer, without ending.

        Such a wait is [`wait_for_external_event`][pydantic_ai.external_events.wait_for_external_event], which
        [`HandleDeferredToolCalls`][pydantic_ai.capabilities.HandleDeferredToolCalls] uses for a handler that takes a
        resume token. In a durable workflow or flow, it's `True` when the engine records the wait, because its
        durability capability's
        [`external_event_waiter()`][pydantic_ai.durable_exec.BaseDurabilityCapability.external_event_waiter] returns
        a waiter, and `False` when the engine refuses the wait with a [`UserError`][pydantic_ai.exceptions.UserError].
        An engine that installs its waiter around the run itself instead, with
        [`external_event_scope`][pydantic_ai.external_events.external_event_scope], still waits through it, but reads
        `False` here.

        Outside a durable workflow or flow it's `True`: a run that isn't durable waits in process, until code in the
        same process resolves the token. Inside a durable unit, such as a tool call in a Temporal activity, it's `True`
        as well, though `wait_for_external_event` refuses a wait started there: the run itself has to record it.
        """
        capability = self._capability
        if capability is None or not capability.in_durable_context:
            return True
        return capability.external_event_waiter() is not None

    @property
    def keeps_tasks_across_waits(self) -> bool:
        """Whether a task the run has running, such as [`ctx.in_flight`][pydantic_ai.tools.RunContext.in_flight] work, keeps running while the run waits.

        `False` where the engine parks a run by ending it, for a durable sleep or a wait for an external event, as AWS
        Lambda, Absurd, pgtask and Hatchet do: ending the run cancels its tasks. Outside a durable workflow or flow it's `True`:
        a run that isn't durable waits in process, and its tasks run on meanwhile. It doesn't say whether
        `ctx.in_flight` is available, which some engines refuse.
        """
        spec = self._spec
        return spec is None or not spec._suspends_by_ending_run  # pyright: ignore[reportPrivateUsage]

    @property
    def runs_function_tools_inline(self) -> bool:
        """Whether the engine runs function tools in this code rather than in durable units of their own.

        Durable work such a tool does then shares this code's recorded sequence, so tools doing it must not run
        concurrently.
        """
        return (spec := self._spec) is not None and 'function' not in spec.wrapped_toolset_kinds

    def is_suspension_error(self, error: BaseException, /) -> bool:
        """Whether `error` is a control-flow signal the durable engine raises to suspend this run for later resumption."""
        return (spec := self._spec) is not None and isinstance(error, spec.control_flow_error_types)

    @property
    def nondeterminism_error_types(self) -> tuple[type[BaseException], ...]:
        """The errors the engine raises when this code diverges from what it recorded, to let through untouched."""
        return spec.nondeterminism_error_types if (spec := self._spec) is not None else ()

    @property
    def name(self) -> str | None:
        """The engine's name, like `'Temporal'`, for messages only: branch on the other properties instead."""
        return spec.engine_name if (spec := self._spec) is not None else None

    @property
    def container_noun(self) -> str | None:
        """What the engine calls the code it records, like `'workflow'` or `'flow'`, for messages only."""
        return spec.durable_container_noun if (spec := self._spec) is not None else None

    async def replay_patched(self, patch_id: str, /) -> bool:
        """Whether this run takes the code path that the change identified by `patch_id` introduced.

        For a change to what a durable run records, such as a durable unit added or removed. `False` when the engine
        replays a run it recorded before the change, which must keep its old path so its replay finds its recorded
        results. Outside a durable workflow or flow, inside a durable unit, and on engines that can't tell such a run
        apart, it's `True`.

        An engine may record its answer, so the first call for a `patch_id` must come at the same point of the run
        every time, and not race other durable units. Make it before the run can first suspend: pgtask answers `False`
        to a patch first asked after a wait, even in a new run. Declare a patch that `for_run` asks about in
        [`DurableTraits.replay_patches`][pydantic_ai.capabilities.DurableTraits.replay_patches]. Once released, never
        reuse a `patch_id` for another change.
        """
        capability = self._capability
        if capability is None or not capability.in_durable_context or capability.in_durable_unit:
            return True
        return await capability._patched(patch_id)  # pyright: ignore[reportPrivateUsage]
