from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass, field

from pydantic_ai.exceptions import UserError

from ._codec import IDENTITY_CODEC, DurabilityCodec
from ._operation import ToolsetKind
from ._runtime_toolsets import RuntimeToolsetKind
from ._toolset import Lifecycle


@dataclass(frozen=True, kw_only=True)
class DurabilityEngineSpec:
    """Declarative configuration for a durable execution engine."""

    engine_name: str
    """Human-readable engine name used in error messages (e.g. `'Temporal'`)."""

    durable_unit_noun: str
    """Name for one durable unit of work, such as `'activity'`, `'step'`, or `'task'`."""

    durable_container_noun: str
    """Name for the durable container, such as `'workflow'` or `'flow'`."""

    durable_unit_plural: str | None = None
    """Plural name for durable units of work; defaults to `durable_unit_noun + 's'`."""

    codec: DurabilityCodec = IDENTITY_CODEC
    """How the base serializes at every durable boundary. Identity for object-passing engines
    (Temporal/DBOS/Prefect), JSON for journal engines (Restate/Lambda/Absurd)."""

    serialization_failure: Callable[[Exception], BaseException] | None = None
    """Convert deterministic codec failures into an engine's terminal error type.

    JSON-journal engines set this to map `PydanticSerializationError` and `TypeError` failures so
    the engine does not retry values that can never be encoded.
    """

    wrapped_toolset_kinds: frozenset[ToolsetKind] = frozenset({'function', 'mcp', 'dynamic'})
    """Which leaf-toolset kinds this engine wraps in a durable unit. DBOS omits `'function'`
    (function tools run inline via `@DBOS.step`)."""

    toolset_lifecycles: Mapping[ToolsetKind, Lifecycle] = field(
        default_factory=lambda: {
            'function': 'enter-always',
            'mcp': 'enter-always',
            'dynamic': 'enter-never',
        }
    )
    """Per-kind lifecycle profile: who enters a wrapped toolset, and where.

    - `enter-always`: the durable container enters it around the run.
    - `enter-outside-durable`: only outside the durable container, where there are no durable units
      to enter it; Temporal needs this because an activity may run in another process.
    - `enter-never`: nothing enters it; Restate opts function tools out of entry this way.
    - `enter-in-durable-unit`: the run holds one entered toolset and the first durable unit that
      needs it enters it, so connecting is covered by the unit's retries and an `MCPToolset` keeps
      one session (and its `cache_tools`) for the run. Only for engines whose units run in the
      container's own process; a unit that can't reach what the run holds enters its own.

    Forced explicit because two real bugs came from defaulted gates (#5477 requirement 3)."""

    tool_call_result_upgrade_lenient: bool = False
    """Decode tool results recorded before control-flow exceptions were wrapped as values.

    Enable this only for stores containing recordings from released DBOS or Prefect integrations,
    or from a sibling integration package that used the earlier payload format. New engines must
    leave this `False`: lenient decoding cannot distinguish a raw earlier recording from a corrupt
    or mis-decoded payload, so strict decoding keeps corruption visible instead of passing garbage
    to the model.
    """

    journal_discovery: bool = True
    """Whether toolset discovery (`get_tools`/`get_instructions`) runs in its own durable unit.
    Durable engines normally journal discovery; integrations may disable it when discovery must
    run in the durable container itself."""

    sequential_tools_in_durable_context: bool = False
    """Whether tool calls must run sequentially inside the durable container."""

    unsupported_runtime_toolset_kinds: frozenset[RuntimeToolsetKind] = frozenset()
    """Runtime toolset kinds rejected inside the durable container because they bypass registration."""

    tool_config_key: str | None = None
    """Tool metadata key containing engine-specific durable configuration, if supported."""

    cancellation_error_types: tuple[type[BaseException], ...] = ()
    """Exceptions the engine aborts a run with when the durable container is cancelled, if not `asyncio.CancelledError`.

    The run attaches its state to them as it does to an external `CancelledError`, so
    [`RunCancelled.from_cancellation()`][pydantic_ai.exceptions.RunCancelled.from_cancellation] can recover it.
    """

    control_flow_error_types: tuple[type[BaseException], ...] = ()
    """Exceptions an engine raises for control flow, such as suspending, that core must let through rather than treat as a failure.

    For example, the error the capability's `durable_sleep` raises to suspend the durable container until its timer
    fires, for an engine that waits by ending the container's current attempt and running it again once the wait is over,
    replaying its journal up to the wait. When one of them ends a wait between polls of a model's server-side job, the
    job is left running for the replayed run to continue, rather than cancelled as on another error.
    """

    nondeterminism_error_types: tuple[type[BaseException], ...] = ()
    """Exceptions the engine raises in the durable container to fail a replay that diverged from its history.

    Code that turns a tool's error into something the model sees, such as Code Mode's sandbox,
    re-raises these instead, so they fail the run as they do for a direct tool call.
    """

    accepts_cancellation_token: bool = False
    """Whether a run inside the durable container may take a [`CancellationToken`][pydantic_ai.CancellationToken].

    A token is a same-process handle, and firing it out of band would cancel the run at a point the
    engine didn't record, breaking replay. Opt in only when the container's code runs on a
    deterministic event loop that the engine's own message handlers (e.g. a Temporal signal) also run
    on, so a token created in the container and fired from such a handler cancels the run at the same
    point on replay. That loop must also reject delivery from any other thread or loop: its
    `call_soon_threadsafe()` must raise `NotImplementedError`, as Temporal's workflow loop does, so a
    token fired out of band raises a [`UserError`][pydantic_ai.exceptions.UserError] instead of
    cancelling the run at an unrecorded point. An ordinary asyncio loop doesn't qualify. Such a loop can't be
    woken from another thread, so an engine that sets this also sets
    [`thread_wakeable_loop`][pydantic_ai.durable_exec.DurabilityEngineSpec.thread_wakeable_loop] to `False`.
    """

    replays_orchestrator_code: bool = True
    """Whether the engine replays durable-container code and needs each replay to take the recorded path.

    This tells a capability that runs its own code in the durable container whether that code must not
    branch on elapsed wall-clock time: a wall-clock limit that fires on one execution but not on its
    replay would make them diverge. Temporal, Azure Durable Task, DBOS, Hatchet, AWS Lambda, Absurd,
    and pgtask replay: each re-runs the container's code on recovery and matches its durable units to
    the recorded ones by position, or for Absurd by name and occurrence count. Prefect sets it to
    `False` because it caches task results by input rather than by position, and Render because a
    retried run starts over with no recorded progress.

    `True` by default, the safe assumption for an engine that doesn't declare it: such code then
    behaves as it does under every durable engine that replays. Set it to `False` only for an engine
    that runs container code once.
    """

    thread_wakeable_loop: bool = True
    """Whether the event loop running durable-container code can be woken from another thread.

    Set this to `False` when the container's loop doesn't run callbacks scheduled from other threads
    with `call_soon_threadsafe()`, as with Temporal's workflow loop and the loop Azure Durable Task
    orchestrators run on. This tells a capability whose async work completes on a thread of its own
    whether to call that work through a blocking portal instead: a helper thread with an ordinary loop,
    while the container's thread waits for each call. An engine that sets
    [`accepts_cancellation_token`][pydantic_ai.durable_exec.DurabilityEngineSpec.accepts_cancellation_token]
    has such a loop, so it sets this to `False`. This isn't checked: an engine spec written before this
    field existed keeps its default of `True`.
    """

    steps_identified_by_start_order: bool = False
    """Whether the engine identifies each recorded unit by the order units start in, rather than by a name the caller
    gives it, and a replay returns recorded units without reproducing when they completed.

    Set it on such an engine: concurrent work could otherwise start its units in another order on recovery and read
    another unit's recorded result (#14500). Features then give that work units of their own where the engine can
    scope them (see [`dispatch_concurrent_unit`][pydantic_ai.durable_exec.BaseDurabilityCapability.dispatch_concurrent_unit]),
    run it one at a time where it can't, and [`ctx.in_flight`][pydantic_ai.tools.RunContext.in_flight] refuses (#16537).
    Set on DBOS, Hatchet, AWS Lambda, Absurd and pgtask. The last three also suspend a run by ending it, which would
    stop in-flight work too (#14493).
    """

    _records_unit_failures: bool = False
    """Private: whether a durable unit that fails, once the engine has stopped retrying it, is recorded, so a replay
    raises the recorded failure instead of running the unit again.

    Code in the durable container that turns a unit's failure into something the model sees, such as a deferred
    capability's failed load, relies on it: without it, a replay could run the unit again, have it succeed, and take
    the other branch against the model responses recorded for the failure. Set on Temporal, DBOS, Hatchet, Azure
    Durable Task and AWS Lambda. Absurd and pgtask don't record a failure that a retry of the task could fix.
    """

    _suspends_by_ending_run: bool = False
    """Private: whether the engine parks a run, for a durable sleep or a wait for an external event, by ending it.

    The run is then started again once the wait is over and replays its recorded units up to the wait, so a task it
    still had running, such as [`ctx.in_flight`][pydantic_ai.tools.RunContext.in_flight] work, is cancelled rather
    than kept running across the wait, which
    [`RunDurability.keeps_tasks_across_waits`][pydantic_ai.tools.RunDurability.keeps_tasks_across_waits] reports.
    Set on AWS Lambda, Absurd, pgtask and Hatchet.
    """

    _records_concurrent_units: bool = False
    """Private: whether a unit from `BaseDurabilityCapability.dispatch_concurrent_unit` is itself recorded, on top of
    the steps the work in it makes.

    Work that takes about as long one call at a time, such as file lookups on this machine, isn't worth the extra
    records. Set on DBOS, which runs each unit in a workflow of its own. The units of Absurd and pgtask only scope the
    names of the steps in them, and the other engines have no units.
    """

    def __post_init__(self) -> None:
        errors: list[str] = []
        if not self.durable_unit_noun:
            errors.append('`durable_unit_noun` must not be empty')
        if self.durable_unit_plural == '':
            errors.append('`durable_unit_plural` must not be empty')
        if not self.durable_container_noun:
            errors.append('`durable_container_noun` must not be empty')
        missing_lifecycles = self.wrapped_toolset_kinds - self.toolset_lifecycles.keys()
        if missing_lifecycles:
            errors.append(f'missing toolset lifecycles for: {sorted(missing_lifecycles)!r}')
        if errors:
            raise UserError(f'Invalid {self.engine_name} durability engine spec: {"; ".join(errors)}.')
