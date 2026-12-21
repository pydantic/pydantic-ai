"""Shared Monty execution loop for code-execution capabilities.

Drives a Monty REPL via the snapshot API (`feed_start`/`resume`), dispatching external
function calls back to a host-supplied async callback.

Two capabilities build on this:

- `code_mode`: the dispatch callback runs the agent's own tools.
- `dynamic_workflow`: the dispatch callback runs sub-agents.

The snapshot API (rather than `feed_run`) is used deliberately: it exposes each suspension
to this host-controlled loop, which owns sequential barriers, dispatch cancellation, and
trace context. Workers come from Monty's async bindings (`MontyRunState`); inside a Temporal
workflow each call into them goes through a blocking portal (see `call_monty`).
"""

from __future__ import annotations

import asyncio
import inspect
import sys
from collections.abc import Awaitable, Callable, Collection, Container, Coroutine, Iterator, Mapping
from contextlib import AbstractAsyncContextManager, AsyncExitStack, nullcontext
from dataclasses import dataclass, field
from functools import partial
from typing import Any, Literal, TypeAlias, TypeVar, assert_never
from urllib.parse import urlsplit

import anyio
from anyio.from_thread import BlockingPortal, start_blocking_portal
from opentelemetry import context as otel_context
from typing_extensions import TypeIs, TypeVarTuple, Unpack

from pydantic_ai._utils import is_async_callable, run_in_executor
from pydantic_ai.durable_exec import DurabilityEngineSpec
from pydantic_ai.exceptions import UserError
from pydantic_ai_harness._typeguards import is_object_tuple, is_str_keyed_dict

try:
    from pydantic_monty import (
        NOT_HANDLED,
        AsyncFunctionSnapshot,
        AsyncFutureSnapshot,
        AsyncMonty,
        AsyncMontyRemote,
        AsyncMontySession,
        AsyncNameLookupSnapshot,
        AsyncSnapshot,
        CollectString,
        ExternalException,
        ExternalFuture,
        ExternalModule as ExternalModule,  # re-exported for `code_mode._capability`, behind this guard
        ExternalResult,
        ExternalReturnValue,
        ExternalSettledResult,
        MontyComplete,
        MontyRefusedError,
        OsFunction,
        OsHandler,
        OSPolicy,
        ResourceLimits,
    )

    from pydantic_ai_harness._monty_turns import (
        SLEEP_FUNCTIONS,
        MontyFailure,
        MontyTurn,
        TurnCall,
        TurnRequest,
        TurnResume,
        bound_tool_value,
        from_wire,
        oversized,
        settled_data,
    )
except ImportError as _import_error:  # pragma: no cover
    raise ImportError(
        'pydantic-monty is required for code-execution capabilities. Install it with: '
        'pip install "pydantic-ai-harness[code-mode]" or "pydantic-ai-harness[dynamic-workflow]"'
    ) from _import_error

MontySandbox = str | Callable[[], AsyncMontyRemote | Awaitable[AsyncMontyRemote]]
"""Where sandboxed code runs: a Monty server URL, or a sync or async function that returns the remote pool."""

DispatchFn = Callable[[str, dict[str, Any]], Coroutine[Any, Any, Any]]
"""Given a sandbox function name and its keyword arguments, do the host-side work (a tool call or sub-agent run)."""

_T = TypeVar('_T')
_Args = TypeVarTuple('_Args')


def in_temporal_workflow() -> bool:
    """Whether this code runs in a Temporal workflow, where Monty must be called through the portal.

    Reads `sys.modules` so the optional extra is never imported.
    """
    workflow = sys.modules.get('temporalio.workflow')
    return workflow is not None and workflow.in_workflow()


def in_durable_task_orchestration() -> bool:
    """Whether this code runs in an Azure Durable Task orchestration, where Code Mode turns run as activities.

    Reads `sys.modules` so the optional extra is never imported.
    """
    bridge = sys.modules.get('pydantic_ai_harness.azure_durable_task._bridge')
    return bridge is not None and bridge.current_loop() is not None


def unbounded_replay_engine() -> DurabilityEngineSpec | None:
    """The engine running this code, when it's Azure Durable Task, which replays code on a loop that can't be stopped.

    The Azure Durable Task SDK replays the orchestrator on a loop of its own, and nothing stops orchestrator
    code that blocks without yielding. Sandboxed code there can't have an elapsed-time limit, since every
    replay must take the recorded path, so a snippet that computes forever must not run there.

    Only Azure Durable Task is gated for now. Every other engine keeps its current behavior until Monty has
    a deterministic step budget (https://github.com/pydantic/monty/issues/1457), which every engine will then apply.
    """
    if not in_durable_task_orchestration():
        return None
    # In an orchestration the bridge is loaded, so the optional extra is imported.
    azure = sys.modules['pydantic_ai_harness.azure_durable_task']
    azure_spec: DurabilityEngineSpec = azure.AzureDurableTaskDurability.engine_spec
    return azure_spec


def replay_safe_limits(configured: ResourceLimits, *, replayed: bool) -> ResourceLimits:
    """`configured` without the elapsed-time limit when sandboxed code runs in code a durable engine replays.

    An elapsed timer may fire on the original run but not on its replay, and engines match recorded
    units by position and type, not input, so the replay would silently take another branch.
    """
    return configured | {'max_feed_duration_secs': None} if replayed else configured


# Running Monty on a loop that can't be woken from another thread
# ---------------------------------------------------------------
# Monty's bindings are async and complete each awaited call from Monty's own I/O thread by waking
# the event loop the `await` started on (`loop.call_soon_threadsafe`). A Temporal workflow's event
# loop cannot be woken that way, so the call would never complete. On such a loop, the
# helpers below therefore route every Monty call through an `anyio` blocking portal: a helper
# thread running a normal asyncio loop. The workflow thread blocks until the sandbox suspends or
# completes, exactly as it did with Monty's former sync bindings, and control is back in the
# workflow between calls, where nested tools run as activities. On any other loop the portal is
# `None` and every helper is a plain `await`.


async def call_monty(
    portal: BlockingPortal | None, func: Callable[[Unpack[_Args]], Awaitable[_T]], *args: *_Args
) -> _T:
    """Await one call into Monty's async bindings, `func(*args)`, through `portal` when there is one."""
    if portal is None:
        return await func(*args)
    return portal.call(func, *args)


async def _enter_monty(
    stack: AsyncExitStack, resource: AbstractAsyncContextManager[_T], portal: BlockingPortal | None
) -> _T:
    """Enter a Monty pool or session on `stack`, through `portal` when there is one."""
    if portal is None:
        return await stack.enter_async_context(resource)
    return stack.enter_context(portal.wrap_async_context_manager(resource))


async def _release_monty(stack: AsyncExitStack) -> None:
    """Exit the Monty resources on `stack`, even while the run is being cancelled.

    Cancellation is delivered again at every suspension point while an enclosing cancel scope
    stays cancelled, which would abandon the session or pool exit half way and leak the worker.
    The exit waits for a snippet that is still running, so it is bounded by
    `max_feed_duration_secs` (and, for a remote worker, the transport's per-turn deadline); Monty
    offers no way to interrupt a running feed.
    """
    with anyio.CancelScope(shield=True):
        await stack.aclose()


# Extra time the remote transport allows on top of `max_feed_duration_secs`, so the sandbox's own
# limit fires first and the model sees a time-limit error rather than a dropped connection.
_REMOTE_TURN_SLACK_SECONDS = 10.0

# Route the clock and unseeded randomness to the `os=` handler, as before Monty 1.0: without one they are
# unavailable, which keeps sandbox code deterministic when a Temporal workflow replays it. Sleeps come back to
# `MontyExecutor`, which waits on the run's own event loop (a durable timer inside a Temporal workflow).
# `MontyRunState.os_policy` overrides these key by key.
_OS_POLICY: OSPolicy = {'datetime': 'call_host', 'sleep': 'call_host', 'random_start': 'call_host'}


def _remote_turn_timeout(limits: ResourceLimits) -> float | None:
    """The WebSocket transport's per-turn deadline: no deadline when the feed duration is unlimited."""
    max_feed_duration_seconds = limits.get('max_feed_duration_secs')
    return None if max_feed_duration_seconds is None else max_feed_duration_seconds + _REMOTE_TURN_SLACK_SECONDS


# Monty stores each limit as an unsigned 64-bit integer, or seconds for the duration; anything else fails
# every snippet. `bool` is an `int` subclass, so the exact type is checked.
def _is_positive_u64(value: object) -> TypeIs[int]:
    return type(value) is int and 0 < value < 2**64


def _is_positive_seconds(value: object) -> TypeIs[float]:
    return (type(value) is int or isinstance(value, float)) and 0 < value < 2.0**64


def _required_count(key: str, value: object) -> int:
    """`value` as a limit Monty can't disable, so `None` is rejected rather than passed through."""
    if not _is_positive_u64(value):
        raise UserError(f'`{key}` must be an integer of at least 1 and below 2**64')
    return value


def resolve_limits(
    limits: Mapping[str, object] | Literal['unlimited'] | None,
    *,
    keys: frozenset[str],
    defaults: Mapping[str, object],
) -> ResourceLimits:
    """A capability's `resource_limits` merged onto its `defaults`, as the limits Monty takes.

    `keys` are the public names the capability accepts. A `total=False` TypedDict checks no keys or
    values at runtime, so an unknown key or a value Monty can't store raises `UserError` here rather
    than disabling a limit or failing every snippet. `'unlimited'` sets no limits.
    """
    if limits == 'unlimited':
        return {}
    overrides: Mapping[str, object] = {} if limits is None else limits
    unknown = set(overrides) - keys
    if unknown:
        raise UserError(f'Unknown `resource_limits` key(s): {sorted(unknown)}. Valid keys are {sorted(keys)}.')
    merged = {**defaults, **overrides}
    resolved: ResourceLimits = {}
    # An explicit `None` for memory or duration keeps reaching Monty, which reads it as no limit.
    for key in ('max_suspensions', 'max_recursion_depth'):
        if key in merged:
            resolved[key] = _required_count(key, merged[key])
    if 'max_duration_seconds' in merged:
        max_duration_seconds = merged['max_duration_seconds']
        if not (max_duration_seconds is None or _is_positive_seconds(max_duration_seconds)):
            raise UserError('`max_duration_seconds` must be a positive number of seconds below 2**64')
        resolved['max_feed_duration_secs'] = max_duration_seconds
    # Both capabilities default `max_memory`, so only `'unlimited'`, returned above, leaves it unset.
    if 'max_memory' in merged:  # pragma: no branch
        max_memory = merged['max_memory']
        if not (max_memory is None or _is_positive_u64(max_memory)):
            raise UserError('`max_memory` must be a positive integer number of bytes below 2**64')
        resolved['max_memory'] = max_memory
    return resolved


def session_os_policy(os_policy: OSPolicy | None) -> OSPolicy:
    """The policies a session is checked out with: `os_policy` merged over `_OS_POLICY`, key by key."""
    return _OS_POLICY | (os_policy or {})


def module_attrs(modules: Mapping[str, ExternalModule]) -> Iterator[tuple[str, ExternalModule, dict[str, object]]]:
    """Each module in `modules` and each of its submodules, by dotted name, with its public attributes.

    The one walk behind both what the model is told (stubs) and what a call can reach (functions), so
    the two can't disagree. Attributes starting with `_` are left out: the sandbox can't reach them,
    and a remote worker, whose reported names Monty treats as untrusted, must not be able to call them
    by naming them.
    """
    for name, module in modules.items():
        public = {attr: value for attr, value in module.attrs.items() if not attr.startswith('_')}
        yield name, module, public
        yield from module_attrs(
            {f'{name}.{attr}': value for attr, value in public.items() if isinstance(value, ExternalModule)}
        )


def module_functions(modules: Mapping[str, ExternalModule]) -> dict[str, Callable[..., object]]:
    """The host functions in `modules` and their submodules, keyed by the dotted name a sandbox call reports.

    Monty names a call after the module it was imported from, however the sandbox bound it, so
    `from duckdb import sql; sql(...)` arrives as `duckdb.sql`.
    """
    return {
        f'{name}.{attr}': value
        for name, _, public in module_attrs(modules)
        for attr, value in public.items()
        if callable(value) and not isinstance(value, ExternalModule)
    }


def check_monty_sandbox(sandbox: MontySandbox | None) -> None:
    """Reject a `monty_sandbox` Monty's remote client cannot use, before the first script fails on it.

    The errors leave the URL out, because it may carry credentials.
    """
    if isinstance(sandbox, str):
        parts = urlsplit(sandbox)
        # Monty reads `ws://` and `wss://`, its schemes before 1.5, as `http://` and `https://`.
        if parts.scheme not in ('http', 'https', 'ws', 'wss'):
            raise UserError('`monty_sandbox` must be an `http://`, `https://`, `ws://`, or `wss://` URL.')
        # The client calls one fixed gRPC method at the server root, so it rejects anything after the host.
        if parts.path not in ('', '/') or '?' in sandbox or '#' in sandbox:
            raise UserError(
                '`monty_sandbox` must be the server root, such as `https://sandbox.example.com`, '
                'without a path, query, or fragment.'
            )
    elif sandbox is not None and not callable(sandbox):
        raise UserError('`monty_sandbox` takes a URL or a function that returns the pool, not the pool itself.')


async def build_remote_pool(sandbox: MontySandbox, limits: ResourceLimits) -> AsyncMontyRemote:
    """The remote pool `sandbox` names: dialed from a URL, or built by a sync or async factory."""
    if isinstance(sandbox, str):
        return AsyncMontyRemote(sandbox, request_timeout=_remote_turn_timeout(limits))
    pool = sandbox()
    return await pool if inspect.isawaitable(pool) else pool


@dataclass
class MontyRunState:
    """A Monty worker pool and its checked-out REPL session, opened lazily and closed together.

    Workers are local subprocesses from `AsyncMonty`, or remote ones from `sandbox` when it is set
    (see `build_remote_pool`). Inside a Temporal workflow every Monty call goes through `portal`,
    opened with the pool and closed after it.
    """

    sandbox: MontySandbox | None = field(default=None, repr=False)
    """The remote pool's URL or factory, checked by `check_monty_sandbox`. A URL may carry credentials, so it stays out of `repr`."""
    os_policy: OSPolicy | None = None
    """Session policies merged over `_OS_POLICY` at checkout, key by key."""
    external_modules: Mapping[str, ExternalModule] | None = None
    """Host modules the session may import; `MontyExecutor.module_functions` answers calls into them."""
    pool: AsyncMonty | AsyncMontyRemote | None = None
    session: AsyncMontySession | None = None
    portal: BlockingPortal | None = None
    has_executed_feed: bool = False
    async_sequential: bool | None = None
    """Whether `sequential` tools are `async def` for this run, decided at its first step (see `CodeModeToolset`)."""
    binds_tool_values: bool | None = None
    """Whether a tool name used as a value binds for this run, decided at its first feed (see `CodeModeToolset`)."""
    stored_state: str | None = None
    """The server's record of the session when each turn runs as a durable operation (see `TurnFeed`)."""
    stores_sessions: bool = True
    """False once a turn found that the server stores no sessions; the run's turns then stay in the workflow."""
    suspensions: int = 0
    """The pauses the session's turns made, which count toward its `max_suspensions` (see `TurnFeed`)."""
    file_digests: set[str] = field(default_factory=set[str])
    """The digests of the typed file items tool results handed the session, which Code Mode rebuilds from a result."""
    _pool_stack: AsyncExitStack = field(default_factory=AsyncExitStack, repr=False)
    _session_stack: AsyncExitStack = field(default_factory=AsyncExitStack, repr=False)

    async def get_session(
        self,
        *,
        type_check: bool,
        type_check_stubs: str | None,
        limits: ResourceLimits,
        use_portal: bool = False,
    ) -> AsyncMontySession:
        """Return the live REPL session, spawning or dialing the pool on first use.

        Retry a capacity refusal once after a short backoff. Other setup errors propagate unchanged.
        """
        if self.pool is None:
            try:
                if use_portal:
                    self.portal = self._pool_stack.enter_context(start_blocking_portal())
                pool = AsyncMonty() if self.sandbox is None else await build_remote_pool(self.sandbox, limits)
                self.pool = await _enter_monty(self._pool_stack, pool, self.portal)
            except BaseException:
                await self._release_pool()  # a failed spawn or dial must not leave the portal thread behind
                raise
        if self.session is None:
            checkout = partial(
                self.pool.checkout,
                limits=limits,
                type_check=type_check,
                type_check_stubs=type_check_stubs,
                os_policy=session_os_policy(self.os_policy),
                external_modules=self.external_modules,
            )
            self.session = await self._checkout_with_retry(checkout)
        return self.session

    async def _checkout_with_retry(
        self, checkout: Callable[[], AbstractAsyncContextManager[AsyncMontySession]]
    ) -> AsyncMontySession:
        try:
            return await _enter_monty(self._session_stack, checkout(), self.portal)
        except MontyRefusedError as error:
            if error.cause not in ('caller_cap', 'capacity', 'worker_unavailable'):
                raise
            await call_monty(self.portal, anyio.sleep, 0.1)
            return await _enter_monty(self._session_stack, checkout(), self.portal)

    async def reset(self) -> None:
        """Return the current worker and make the next call start a fresh REPL."""
        # Detach before awaiting the exit, so a session checked out meanwhile is not dropped.
        stack, self._session_stack = self._session_stack, AsyncExitStack()
        self.session = None
        self.stored_state = None
        self.suspensions = 0
        self.has_executed_feed = False
        self.file_digests = set()
        await _release_monty(stack)

    async def aclose(self) -> None:
        """Return the checked-out worker, then close the owning pool (and portal) even if that fails."""
        try:
            await self.reset()
        finally:
            await self._release_pool()

    async def _release_pool(self) -> None:
        stack, self._pool_stack = self._pool_stack, AsyncExitStack()
        self.pool = None
        self.portal = None
        await _release_monty(stack)


@dataclass
class PendingCall:
    """A dispatched call and the suspension context under which it executes."""

    call: asyncio.Task[Any] | Coroutine[Any, Any, Any]
    context: otel_context.Context


_PRINT_LIMIT_BYTES = 10 * 1024 * 1024
"""The most a feed may print, `CollectString`'s default cap; Monty raises `MemoryError` past it."""


class PrintCapture:
    """Collects bounded print output from a Monty REPL."""

    def __init__(self) -> None:
        self.callback = CollectString(max_bytes=_PRINT_LIMIT_BYTES)
        self._relayed = ''
        self._relayed_bytes = 0

    @property
    def joined(self) -> str:
        return self.callback.output + self._relayed

    def relay(self, printed: str, printed_bytes: int) -> None:
        """Add output a turn printed in another process (see `TurnFeed`), of which `printed` may be a cut."""
        self._relayed += printed
        self._relayed_bytes += printed_bytes

    @property
    def unused_bytes(self) -> int:
        """How much more the next turn may print, so the whole feed stays under the cap."""
        return _PRINT_LIMIT_BYTES - self._relayed_bytes

    def prepend_to(self, error_message: str) -> str:
        """Prefix captured stdout to an error message, so the model sees what printed before the error."""
        printed = self.joined.rstrip('\n')
        if not printed:
            return error_message
        return f'[stdout before error]\n{printed}\n[/stdout before error]\n{error_message}'


WorkerFailure: TypeAlias = Literal['time_limit', 'crashed', 'session_ended', 'connection_lost', 'other', 'aborted']
"""What failed when the sandbox worker, its connection, or the host failed rather than the code."""


def worker_failure(failure: MontyFailure) -> WorkerFailure:
    """Classify a `crashed`, `disconnected`, `other`, or `panic` failure; each capability words its own advice."""
    match failure.kind:
        case 'crashed':
            return 'time_limit' if failure.timed_out else 'crashed'
        case 'disconnected':
            if failure.cause == 'turn_timeout':
                return 'time_limit'
            return 'session_ended' if failure.cause in ('session_timeout', 'idle_timeout') else 'connection_lost'
        case 'other':
            return 'other'
        case _:
            return 'aborted'


class MontyTurnFailed(Exception):
    """A turn ended in a sandbox error, described by `failure`."""

    def __init__(self, failure: MontyFailure) -> None:
        super().__init__(failure.kind)
        self.failure = failure


class MontyStoresNoSessions(Exception):
    """The first turn of a run found that the server stores no sessions, before it ran any code.

    The snippet then runs on a live session in the workflow, as it did before turns ran elsewhere.
    """


class MontyTurnUnavailable(Exception):
    """The durable operation that runs a turn failed, so the turn's outcome is unknown.

    CodeMode resets the session and re-raises `error`, so the run fails as it does when any other
    activity fails.
    """

    def __init__(self, error: Exception) -> None:
        super().__init__('The durable operation running a Monty turn failed.')
        self.error = error


_MONTY_DEFAULT_MAX_SUSPENSIONS = 1000
"""The `max_suspensions` Monty applies when none is set; it cannot be turned off (see `ResourceLimits`)."""


def _unsendable_turn(type_name: str, message: str, *, resuming: bool) -> MontyTurnFailed:
    """A turn the host could not send, failing the snippet with `type_name` as a live session would.

    When `resuming`, the stored record is the paused snippet, which cannot continue, so the session is
    reset. A snippet that could not start ran nothing, so the session keeps its state.
    """
    failure = MontyFailure(
        'runtime',
        display=f'{type_name}: {message}',
        message=message,
        type_name=type_name,
        exception_types=(type_name, 'Exception', 'BaseException'),
        session_lost=resuming,
    )
    return MontyTurnFailed(failure)


@dataclass
class TurnFeed:
    """One feed of a remote session, run one turn at a time through `run_turn`, a durable operation.

    `MontyExecutor` drives it exactly as it drives a live session, through the `Turn*` snapshots
    below, so the host handles calls, sleeps, and deferred results in the workflow as before. Each
    turn starts from `run_state.stored_state` and replaces it with the record the turn stored.
    """

    run_turn: Callable[[TurnRequest], Awaitable[MontyTurn]]
    run_state: MontyRunState
    capture: PrintCapture
    limits: ResourceLimits
    read_only_mounts: bool = False
    escaped: bool = False
    """Size turns with non-ASCII text escaped, as the engine sends them; see `wire_bytes`."""
    valid_names: Collection[str] = field(default_factory=frozenset[str])
    """The session's tool names, carried on each request so a turn binds one used as a value."""

    async def start(self, code: str, type_check_stubs: str | None) -> TurnSnapshot:
        state = self.run_state.stored_state
        limits = self._limits(restored_pauses=0)
        request = TurnRequest(
            state,
            limits,
            self.capture.unused_bytes,
            code=code,
            type_check_stubs=type_check_stubs,
            read_only_mounts=self.read_only_mounts,
            escaped=self.escaped,
            # Sorted: a set's order varies per process, and a replay rebuilds this request.
            tool_names=tuple(sorted(self.valid_names)),
        )
        return await self._turn(request)

    async def resume(self, encode: Callable[[], TurnResume]) -> TurnSnapshot:
        """Resume with what `encode` returns: the results, as data a turn can carry."""
        try:
            resume = encode()
        # A value the wire cannot carry, such as a `bytearray`. This runs in workflow code, whose lines coverage
        # does not record; `test_remote_turns_carry_values_as_a_live_session_does[bytearray_tool_result]` runs it.
        except TypeError as error:  # pragma: lax no cover
            raise _unsendable_turn('TypeError', str(error), resuming=True) from None
        limits = self._limits(restored_pauses=1)
        request = TurnRequest(
            self.run_state.stored_state,
            limits,
            self.capture.unused_bytes,
            resume=resume,
            read_only_mounts=self.read_only_mounts,
            escaped=self.escaped,
            tool_names=tuple(sorted(self.valid_names)),
        )
        return await self._turn(request)

    def _limits(self, *, restored_pauses: int) -> ResourceLimits:
        """`limits`, with `max_suspensions` lowered by the pauses the session made before this turn.

        Monty counts `max_suspensions` across a session's feeds, but a loaded record restarts the
        count: at 0 for a session, and at 1 for a snapshot, counting the pause it resumes.
        """
        # Monty keeps its default cap when the key is missing or `None`, as under `'unlimited'`.
        max_suspensions = self.limits.get('max_suspensions')
        if max_suspensions is None:
            max_suspensions = _MONTY_DEFAULT_MAX_SUSPENSIONS
        return {**self.limits, 'max_suspensions': max_suspensions - self.run_state.suspensions + restored_pauses}

    async def _turn(self, request: TurnRequest) -> TurnSnapshot:
        if (message := oversized(request)) is not None:
            raise _unsendable_turn('ValueError', message, resuming=request.resume is not None)
        try:
            turn = await self.run_turn(request)
        except Exception as error:
            raise MontyTurnUnavailable(error) from error
        self.capture.relay(turn.prints, turn.printed_bytes)
        self.run_state.suspensions += turn.suspensions
        # A turn that stored nothing failed in a way that resets the session, which clears this again.
        self.run_state.stored_state = turn.state
        match turn.kind:
            case 'call':
                assert turn.call is not None
                return TurnFunctionSnapshot.from_call(self, turn.call)
            case 'waiting':
                return TurnFutureSnapshot(self, turn.pending_call_ids)
            case 'complete':
                assert turn.output is not None
                return TurnComplete(from_wire(turn.output))
            case 'no_storage':
                raise MontyStoresNoSessions
            case 'failed':
                assert turn.failure is not None
                raise MontyTurnFailed(turn.failure)
            case _:
                assert_never(turn.kind)


@dataclass
class TurnFunctionSnapshot:
    """An `AsyncFunctionSnapshot` stand-in for a turn that paused at an external call."""

    feed: TurnFeed
    function_name: str
    args: tuple[object, ...]
    kwargs: dict[str, object]
    call_id: int
    is_os_function: bool

    @classmethod
    def from_call(cls, feed: TurnFeed, call: TurnCall) -> TurnFunctionSnapshot:
        args, kwargs = from_wire(call.args), from_wire(call.kwargs)
        assert is_object_tuple(args) and is_str_keyed_dict(kwargs), 'a turn call carries a tuple and a dict'
        return cls(feed, call.function_name, args, kwargs, call.call_id, call.is_os_function)

    def trace_context(self) -> otel_context.Context:
        return otel_context.get_current()

    async def resume(self, result: ExternalResult) -> TurnSnapshot:
        return await self.feed.resume(partial(TurnResume.from_result, result))


@dataclass
class TurnFutureSnapshot:
    """An `AsyncFutureSnapshot` stand-in for a turn that paused awaiting deferred calls."""

    feed: TurnFeed
    pending_call_ids: list[int]

    async def resume(self, results: dict[int, ExternalSettledResult]) -> TurnSnapshot:
        return await self.feed.resume(
            lambda: TurnResume(
                'settled', settled={call_id: settled_data(result) for call_id, result in results.items()}
            )
        )


@dataclass
class TurnComplete:
    """A `MontyComplete` stand-in for a turn that finished the snippet."""

    output: object


TurnSnapshot = TurnFunctionSnapshot | TurnFutureSnapshot | TurnComplete
FunctionSnapshot = AsyncFunctionSnapshot | TurnFunctionSnapshot
"""A sandbox paused at an external call, live or from a durable turn."""
Snapshot = AsyncSnapshot | TurnSnapshot


@dataclass
class MontyExecutor:
    """Drives a Monty REPL to completion, dispatching external calls to a host callback.

    Single-use: it accumulates per-run state in `_pending`/`_pre_resolved`, so construct a
    fresh executor for each `run` rather than reusing or sharing one across concurrent runs.

    External calls are handled by execution mode:

    - **Parallel** (`async def`): deferred via `resume({'future': ...})` and eagerly
      scheduled as `asyncio.Task`s. Resolved at `FutureSnapshot` via `asyncio.gather`.
    - **Inline** (`def`, a sync module function or name in `inline_names`): resolved at `FunctionSnapshot`
      after the pending parallel tasks finish (barrier).
    - **Per-call sequential** (`async def`, name in `sequential_names`): run to completion at
      `FunctionSnapshot`, after the pending parallel tasks finish (barrier) and before any later call
      starts. The sandbox gets a future whose result is already settled, so `await` works like for
      any other tool.
    - **Global sequential** (selected by the caller): all calls deferred but
      stored as bare coroutines and awaited one-at-a-time to prevent interleaving.
    """

    dispatch: DispatchFn
    valid_names: Container[str]
    # Whether a name in `valid_names` used as a value binds as that callable; off keeps it undefined.
    # CodeMode passes its replay-gated answer; every other caller keeps the undefined behaviour.
    bind_tool_values: bool = False
    sequential_names: set[str] = field(default_factory=set[str])
    global_sequential: bool = False
    # Functions resolved inline like sync module functions: a call returns at once instead of a future.
    inline_names: set[str] = field(default_factory=set[str])
    # Set inside a Temporal workflow; see `call_monty`.
    portal: BlockingPortal | None = None
    # Total seconds the code may sleep, or `None` for no cap. Sleep time does not count toward
    # Monty's execution-time limit, so it gets the same allowance separately.
    max_sleep_seconds: float | None = None
    # Replaced in tests, to observe sleeps without waiting.
    sleep: Callable[[float], Coroutine[Any, Any, None]] = anyio.sleep
    # CodeMode's `os_access`. Only needed here to answer host-state calls inside a Temporal workflow.
    os_handler: OsHandler | None = None
    # Functions of the session's `external_modules`, by dotted name (see `module_functions`). Called
    # here rather than by Monty, so their async calls are deferred and settled like parallel tool calls.
    module_functions: Mapping[str, Callable[..., object]] = field(default_factory=dict[str, Callable[..., object]])
    # Entered around each module function call, by dotted name. Raising on entry refuses the call: the error is
    # raised at the sandbox call site, as a refused tool call's is.
    module_call_guard: Callable[[str], AbstractAsyncContextManager[None]] = lambda _name: nullcontext()
    # Awaited before deferred calls are resolved. Every call dispatched so far has started by then, so
    # a host can run the calls it collected from them as one batch, in dispatch order. That holds for
    # parallel dispatch only: under `global_sequential`, calls start after this.
    flush: Callable[[], Awaitable[None]] | None = None
    # Errors from dispatched calls that end the feed instead of being raised at the sandbox call site.
    reraise: tuple[type[BaseException], ...] = ()

    _slept_seconds: float = field(default=0.0, init=False)
    # Parallel calls deferred but not yet resolved, keyed by Monty call id.
    _pending: dict[int, PendingCall] = field(default_factory=dict[int, PendingCall], init=False)
    # Outcomes settled before their FutureSnapshot is reached: parallel calls awaited at a sequential
    # barrier, and the sequential calls themselves.
    _pre_resolved: dict[int, ExternalSettledResult] = field(
        default_factory=dict[int, ExternalSettledResult], init=False
    )
    # The coroutine each dispatched call started from, by Monty call id, until the sandbox receives its outcome.
    _undelivered: dict[int, Coroutine[Any, Any, object]] = field(
        default_factory=dict[int, Coroutine[Any, Any, object]], init=False
    )

    @property
    def undelivered(self) -> list[Coroutine[Any, Any, object]]:
        """The dispatched calls whose outcome the sandbox never received, in dispatch order.

        Each is the coroutine `dispatch` or a module function call returned. After a clean `run`, these are calls
        the code never awaited: `run` stopped each one still running, and the others had finished. A call left
        unawaited before an `await` of another call is not among them: Monty asks for every pending future at
        each `await`, so the sandbox received its outcome, whether or not the code used it.
        """
        return list(self._undelivered.values())

    async def run(self, feed_start: Callable[[], Awaitable[Snapshot]]) -> MontyComplete | TurnComplete:
        """Drive the REPL from `feed_start` (a bound `AsyncMontySession.feed_start` or `TurnFeed.start`) until it completes."""
        failure: BaseException | None = None
        try:
            state = await call_monty(self.portal, feed_start)
            while not isinstance(state, MontyComplete | TurnComplete):
                if isinstance(state, AsyncNameLookupSnapshot):
                    if (
                        self.bind_tool_values
                        and (value := bound_tool_value(state.variable_name, state.object_id, self.valid_names))
                        is not None
                    ):
                        # Bind a tool name used as a value, so a call through it suspends as a direct call.
                        state = await call_monty(self.portal, partial(state.resume, value=value))
                    else:
                        # Leave the name undefined so the sandbox raises `NameError`.
                        state = await call_monty(self.portal, state.resume)
                elif isinstance(state, AsyncFunctionSnapshot | TurnFunctionSnapshot):
                    state = await self._handle_function(state)
                else:
                    state = await self._resolve_futures(state)
        except BaseException as exc:
            failure = exc
            raise
        finally:
            await self._close_pending(failure)
        return state

    async def _close_pending(self, failure: BaseException | None) -> None:
        """Cancel and drain the calls the snippet left unresolved, as the feed ends with `failure` or cleanly."""
        cancelled: list[asyncio.Task[Any]] = []
        for pending in self._pending.values():
            call = pending.call
            if isinstance(call, asyncio.Task):
                call.cancel()
                cancelled.append(call)
            else:
                call.close()
        if not cancelled:
            return
        # `cancel()` only schedules a `CancelledError` at each task's next suspension
        # point; await them so dispatched work (e.g. sub-agent runs mutating shared
        # usage) has fully unwound before this returns. `return_exceptions=True` keeps
        # one task's teardown error from masking the original exception, and the
        # results are discarded except a `reraise` error. Shielded: run cancellation can land here
        # with an enclosing anyio scope already cancelled, and that scope re-cancels
        # its tasks on every event-loop cycle -- each delivery either aborts this await
        # outright (abandoning the tasks mid-unwind) or is forwarded through the
        # `gather` into every task, breaking any await their cleanup performs. The
        # shield holds for anyio-scope cancellation; a raw second `Task.cancel()` can
        # still pierce it.
        with anyio.CancelScope(shield=True):
            outcomes = await asyncio.gather(*cancelled, return_exceptions=True)
            # A call the snippet never awaited must still end the feed with a `reraise` error,
            # but not in place of a cancellation or another exit that is not an `Exception`.
            fatal = next((outcome for outcome in outcomes if isinstance(outcome, self.reraise)), None)
            if fatal is not None and (failure is None or isinstance(failure, Exception)):
                raise fatal

    async def _handle_function(self, snapshot: FunctionSnapshot) -> Snapshot:
        """Dispatch (or defer) a single external function call."""
        if snapshot.is_os_function:
            match snapshot.function_name:
                case name if name in SLEEP_FUNCTIONS:
                    return await self._sleep(snapshot)
                case (
                    'os.getenv' | 'os.environ' | 'date.today' | 'datetime.now' | 'os.urandom' | 'time.time' as name
                ) if (
                    isinstance(snapshot, AsyncFunctionSnapshot)
                    and self.portal is not None
                    and self.os_handler is not None
                ):
                    return await self._answer_os_call(snapshot, self.os_handler, name)
                case _:  # file calls: Monty answers them from the mounts first
                    # OS calls (env, clock, filesystem) are answered from the feed's mounts and the
                    # `os=` handler captured at `feed_start`, falling back to monty's unhandled default.
                    assert isinstance(snapshot, AsyncFunctionSnapshot), 'a turn answers these calls itself'
                    return await call_monty(self.portal, snapshot.resume_auto)

        name = snapshot.function_name
        start: Callable[[], Coroutine[Any, Any, object]]
        if (function := self.module_functions.get(name)) is not None:
            start = partial(self._call_module_function, name, function, snapshot.args, snapshot.kwargs)
            inline = not is_async_callable(function)
        else:
            if name not in self.valid_names:
                return await self._raise_in_sandbox(snapshot, NameError(f'Unknown function: {name}'))
            if snapshot.args:
                return await self._raise_in_sandbox(
                    snapshot, TypeError(f'{name}() does not accept positional arguments; use keyword arguments')
                )
            start = partial(self.dispatch, name, snapshot.kwargs)
            inline = name in self.inline_names

        if inline or name in self.sequential_names:
            return await self._settle_now(snapshot, start, inline=inline)

        # Deferred execution -- resolved later at FutureSnapshot.
        try:
            call = self._dispatch(snapshot, start, parallel=not self.global_sequential)
        except Exception as exc:
            # `dispatch` refused the call before building its coroutine (e.g. an exhausted
            # per-snippet budget). Deliver the error at the sandbox call site, the same way a
            # failure raised inside the coroutine is delivered, rather than letting it abort the
            # feed: calls that already completed keep the results the host recorded for them, and
            # the snippet can still return them. Nothing was scheduled, so there is no task to
            # clean up and no further work is admitted.
            return await self._raise_in_sandbox(snapshot, exc)
        self._pending[snapshot.call_id] = call
        return await call_monty(self.portal, snapshot.resume, ExternalFuture(future=...))

    async def _settle_now(
        self, snapshot: FunctionSnapshot, start: Callable[[], Coroutine[Any, Any, object]], *, inline: bool
    ) -> Snapshot:
        """Run a call to completion at its snapshot: an inline call or a sequential tool.

        An inline call (a sync module function, or a name in `inline_names`) resumes the sandbox with its result. A sequential tool resumes it with a
        future that is already settled, so the sandbox awaits it like any other tool. Pending parallel
        tasks are awaited first (barrier) for ordering. The dispatch coroutine is created only after the
        barrier: it is not in `_pending`, so if it existed while the barrier awaits and we were cancelled
        there, `run`'s cleanup would never close it.
        """
        for cid in list(self._pending):
            self._pre_resolved[cid] = await _await_external(self._pending.pop(cid), self.reraise)
        try:
            call = self._dispatch(snapshot, start, parallel=False)
        except Exception as exc:
            return await self._raise_in_sandbox(snapshot, exc)
        # The wrapped outcome (`{'return_value': ...}` / `{'exception': ...}`) is already
        # exactly the payload `resume` expects.
        outcome = await _await_external(call, self.reraise)
        if inline:
            del self._undelivered[snapshot.call_id]
            return await call_monty(self.portal, snapshot.resume, outcome)
        self._pre_resolved[snapshot.call_id] = outcome
        return await call_monty(self.portal, snapshot.resume, ExternalFuture(future=...))

    async def _call_module_function(
        self, name: str, function: Callable[..., Any], args: tuple[object, ...], kwargs: dict[str, object]
    ) -> object:
        """Call a host module function inside `module_call_guard`: a sync one in a worker thread.

        Like a tool call, it is called only once this coroutine runs, so one refused, or closed or
        cancelled while still queued, leaves no unawaited coroutine behind.
        """
        async with self.module_call_guard(name):
            if is_async_callable(function):
                return await function(*args, **kwargs)
            # Bound first, so a host keyword such as `func` can't collide with `run_in_executor`'s own.
            return await run_in_executor(partial(function, *args, **kwargs))

    async def _sleep(self, snapshot: FunctionSnapshot) -> Snapshot:
        """Wait for a sandbox sleep here rather than in Monty, charging it to `max_sleep_seconds`.

        Monty has already validated the duration: `args` is one non-negative number.
        """
        seconds = snapshot.args[0]
        assert isinstance(seconds, int | float), 'Monty validates the sleep duration'
        if self.max_sleep_seconds is not None and self._slept_seconds + seconds > self.max_sleep_seconds:
            remaining = self.max_sleep_seconds - self._slept_seconds
            return await self._raise_in_sandbox(
                snapshot,
                TimeoutError(
                    f'sleeping {seconds:g}s would exceed the {self.max_sleep_seconds:g}s this code may sleep '
                    f'(max_duration_seconds); {remaining:g}s left'
                ),
            )
        self._slept_seconds += seconds
        if snapshot.function_name in ('time.sleep', 'system.sleep'):
            await self.sleep(seconds)
            return await call_monty(self.portal, snapshot.resume, ExternalReturnValue(return_value=None))
        # `asyncio.sleep` is awaitable, so defer it like a parallel call and gathered sleeps overlap.
        sleep = self.sleep(seconds)
        parallel = not self.global_sequential
        task = asyncio.ensure_future(sleep) if parallel else sleep
        self._pending[snapshot.call_id] = PendingCall(task, otel_context.get_current())
        return await call_monty(self.portal, snapshot.resume, ExternalFuture(future=...))

    async def _answer_os_call(self, snapshot: AsyncFunctionSnapshot, handler: OsHandler, name: OsFunction) -> Snapshot:
        """Call `os_access` on the workflow's own thread, so it can use `temporalio.workflow` APIs.

        Through the portal Monty would call it from another thread. File calls are not routed here:
        they go to Monty, which answers them from the mounts first.
        """
        token = otel_context.attach(snapshot.trace_context())
        try:
            value = handler(name=name, args=snapshot.args, kwargs=snapshot.kwargs, is_async=True)
            if inspect.isawaitable(value):
                value = await value
        except Exception as exc:
            return await self._raise_in_sandbox(snapshot, exc)
        finally:
            otel_context.detach(token)
        if value is NOT_HANDLED:
            return await call_monty(self.portal, snapshot.resume_not_handled)
        return await call_monty(self.portal, snapshot.resume, ExternalReturnValue(return_value=value))

    async def _raise_in_sandbox(self, snapshot: FunctionSnapshot, exc: Exception) -> Snapshot:
        """Resume the suspended call by raising `exc` at its sandbox call site."""
        return await call_monty(self.portal, snapshot.resume, ExternalException(exception=exc))

    def _dispatch(
        self, snapshot: FunctionSnapshot, start: Callable[[], Coroutine[Any, Any, object]], *, parallel: bool
    ) -> PendingCall:
        context = snapshot.trace_context()
        token = otel_context.attach(context)
        try:
            call = start()
            self._undelivered[snapshot.call_id] = call
            # Tasks inherit the active context; bare coroutines need it restored when awaited.
            return PendingCall(asyncio.ensure_future(call) if parallel else call, context)
        finally:
            otel_context.detach(token)

    async def _resolve_futures(self, snapshot: AsyncFutureSnapshot | TurnFutureSnapshot) -> Snapshot:
        """Resolve the deferred calls a `FutureSnapshot` is waiting on."""
        if self.flush is not None:
            await self.flush()
        pending_ids = snapshot.pending_call_ids
        results: dict[int, ExternalSettledResult] = {}
        for cid in pending_ids:
            if cid in self._pre_resolved:
                results[cid] = self._pre_resolved.pop(cid)

        # Sequential modes resume the deferred calls in dispatch order: `_pending` is
        # insertion-ordered, but `pending_call_ids` may list the ids in any order.
        if self.global_sequential:
            for cid in [cid for cid in self._pending if cid in pending_ids]:
                results[cid] = await _await_external(self._pending.pop(cid), self.reraise)

        # Gather any remaining parallel tasks concurrently. They stay in `_pending` until
        # gather returns, so the cleanup in `run` can still cancel them if this is cancelled.
        gather_ids = [cid for cid in pending_ids if cid not in results]
        if gather_ids:
            settled = await asyncio.gather(*(self._pending[cid].call for cid in gather_ids), return_exceptions=True)
            for cid, outcome in zip(gather_ids, settled):
                del self._pending[cid]
                results[cid] = _wrap_gathered(outcome, self.reraise)

        return await self._deliver(snapshot, results)

    async def _deliver(
        self, snapshot: AsyncFutureSnapshot | TurnFutureSnapshot, results: dict[int, ExternalSettledResult]
    ) -> Snapshot:
        """Resume the sandbox with the outcomes of the deferred calls in `results`."""
        for cid in results:
            self._undelivered.pop(cid, None)
        return await call_monty(self.portal, snapshot.resume, results)


async def _await_external(
    call: PendingCall, reraise: tuple[type[BaseException], ...]
) -> ExternalReturnValue | ExternalException:
    """Await a single deferred call and wrap its outcome for Monty."""
    token = otel_context.attach(call.context)
    try:
        result = await call.call
    except reraise:
        raise
    except Exception as exc:
        return ExternalException(exception=exc)
    finally:
        otel_context.detach(token)
    return ExternalReturnValue(return_value=result)


def _wrap_gathered(outcome: Any, reraise: tuple[type[BaseException], ...]) -> ExternalReturnValue | ExternalException:
    """Wrap an `asyncio.gather(return_exceptions=True)` outcome for Monty."""
    if isinstance(outcome, BaseException) and (isinstance(outcome, reraise) or not isinstance(outcome, Exception)):
        raise outcome
    if isinstance(outcome, Exception):
        return ExternalException(exception=outcome)
    return ExternalReturnValue(return_value=outcome)
