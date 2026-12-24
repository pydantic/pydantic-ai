"""Background tools capability that runs selected tools concurrently."""

from __future__ import annotations

import asyncio
import warnings
from collections.abc import Awaitable, Callable, Coroutine, Generator, Sequence
from contextlib import ExitStack, contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field, replace
from functools import partial
from typing import TYPE_CHECKING, Any, Literal, NoReturn

import anyio
import anyio.lowlevel
import pydantic_core
from pydantic import ValidationError

from pydantic_ai._enqueue import run_queue
from pydantic_ai._instrumentation import exception_type_name, record_exception, set_error_status
from pydantic_ai._usage_attribution import record_tool_call
from pydantic_ai._utils import ScopedTask, cancel_and_drain, in_cancelled_anyio_scope
from pydantic_ai.capabilities import (
    AbstractCapability,
    AgentNode,
    CapabilityOrdering,
    NodeResult,
    RawToolArgs,
    SetToolMetadata,
)
from pydantic_ai.exceptions import (
    ApprovalRequired,
    CallDeferred,
    ModelRetry,
    SkipToolExecution,
    ToolFailed,
    ToolFailedError,
    ToolRetryError,
    UnexpectedModelBehavior,
    UserError,
)
from pydantic_ai.in_flight import InFlightWork
from pydantic_ai.messages import ToolCallPart, ToolReturn, ToolReturnPart, UserContent
from pydantic_ai.output import PendingModelResponse
from pydantic_ai.tools import (
    AgentDepsT,
    DeferredToolRequests,
    RunContext,
    ToolDefinition,
    ToolDenied,
    ToolSelector,
    matches_tool_selector,
)
from pydantic_ai.toolsets import AbstractToolset, PreparedToolset, ToolsetTool, WrapperToolset
from pydantic_ai_harness._background_completion import BackgroundToolResultPart, make_background_result
from pydantic_ai_harness._report_delivery import position_in_response

if TYPE_CHECKING:
    from pydantic_ai.capabilities import WrapRunHandler, WrapToolExecuteHandler
    from pydantic_ai.run import AgentRunResult
    from pydantic_ai.tool_manager import ToolManager


_INSTRUCTIONS = """\
Some tools reply that a call is running in the background. This means that exact call is pending. \
Do not repeat or poll it. Its result will arrive automatically in a later message. Continue only \
with independent work. If none remains, end your response; the run will resume when the result arrives.\
"""

_RUN_IN_BACKGROUND = 'run_in_background'

_KIND = 'background_tool'
"""The `kind` of the in-flight work a background call is tracked as."""

_RUN_IN_BACKGROUND_SCHEMA = {
    'type': 'boolean',
    'description': 'Set to true to keep working and get the result later as a follow-up message.',
}

_backgrounded_call: ContextVar[ToolCallPart | None] = ContextVar(
    'pydantic_ai_harness.background_tools.backgrounded_call', default=None
)
"""The tool call a background task is running, so another `BackgroundTools` instance does not schedule it again."""


def _runs_tools_sequentially(ctx: RunContext[Any]) -> bool:
    """Whether the run executes its tool calls one at a time, so no tool can run in the background."""
    return ctx.tool_manager is not None and ctx.tool_manager.get_parallel_execution_mode() == 'sequential'


def _in_flight_unavailable(ctx: RunContext[Any]) -> UserError | None:
    """Why `ctx.in_flight` can't track this run's work, such as in a durable run on an engine that can't replay it."""
    try:
        _ = ctx.in_flight
    except UserError as error:
        return error
    return None


def _foreground_reason(ctx: RunContext[Any]) -> str | None:
    """Why the run's tools can't run in the background, if they can't, as the end of the warning that says so."""
    if _runs_tools_sequentially(ctx):
        return (
            ' because this run executes tools sequentially (parallel execution mode `sequential`, which a durable '
            'engine such as AWS Lambda, Absurd or pgtask sets), and does not tell the model about background calls.'
        )
    # A context with no run, like `agent.system_prompt_parts()`'s, has no registry but keeps the instructions: only
    # the durable engines that refuse `ctx.in_flight` mean calls can't run in the background.
    if ctx.in_durable_context and (error := _in_flight_unavailable(ctx)) is not None:
        # The error says why, such as on DBOS (see https://github.com/pydantic/pydantic-ai/issues/16537).
        return (
            ', and does not tell the model about background calls, because `ctx.in_flight` is unavailable in this '
            f'run. {error}'
        )
    return None


def _engine_suspending_by_ending_run(ctx: RunContext[Any]) -> str | None:
    """The name of the durable engine running this code, if it suspends a run by ending it, which cancels its tasks."""
    durability = ctx.durability
    return durability.name if durability.suspends_by_ending_run else None


def _refuse_if_suspending_by_ending_run(ctx: RunContext[Any], background: list[str]) -> None:
    """Raise if the run's engine suspends by ending the run, which would cancel the `background` tools' tasks."""
    if background and (engine := _engine_suspending_by_ending_run(ctx)):
        raise UserError(
            f'`BackgroundTools` cannot run {", ".join(map(repr, background))} in the background under {engine} '
            'with tools running concurrently: suspending the run ends it, which would cancel background tasks '
            "and lose their results. Use the engine's default `parallel_execution_mode='sequential'`, where "
            'background tools run in the foreground.'
        )


def _instructions(ctx: RunContext[Any]) -> str | None:
    # No call runs in the background in a realtime session or a run that can't track it; see `_background_mode`.
    return None if ctx.realtime or _foreground_reason(ctx) else _INSTRUCTIONS


def _dispatched_by_tool(ctx: RunContext[Any]) -> bool:
    """Whether another tool, such as code mode's `run_code`, dispatched this call and awaits its value."""
    # A nested `ToolManager` carries the context of the call that dispatched it.
    dispatcher = ctx.tool_manager.ctx if ctx.tool_manager is not None else None
    return dispatcher is not None and dispatcher.tool_call_id is not None


def _marked_or_long_running(ctx: RunContext[Any], tool_def: ToolDefinition) -> bool:
    """The default selector: `metadata={'background': True}`, or `long_running=True` when the metadata is unset.

    A `background` metadata value of any kind is an explicit choice, so it wins over the annotation: `False` keeps a
    long-running tool in the foreground, and `'optional'` leaves the choice to the model.
    """
    metadata = tool_def.metadata or {}
    if 'background' in metadata:
        return metadata['background'] is True
    return tool_def.annotations is not None and tool_def.annotations.long_running is True


def _with_run_in_background(tool_def: ToolDefinition) -> ToolDefinition:
    """Add the optional `run_in_background` argument to a tool's schema."""
    properties = tool_def.parameters_json_schema.get('properties', {})
    if _RUN_IN_BACKGROUND in properties:
        if properties[_RUN_IN_BACKGROUND] == _RUN_IN_BACKGROUND_SCHEMA:
            return tool_def  # Another `BackgroundTools` instance already added it.
        raise UserError(
            f"Tool '{tool_def.name}' already has a '{_RUN_IN_BACKGROUND}' parameter, "
            'so it cannot be an optional background tool.'
        )
    schema = {
        **tool_def.parameters_json_schema,
        'properties': {**properties, _RUN_IN_BACKGROUND: _RUN_IN_BACKGROUND_SCHEMA},
    }
    return replace(tool_def, parameters_json_schema=schema)


@dataclass
class _Completion:
    """A finished background call: the follow-up to deliver, and how it settles the tool's retry count."""

    tool_name: str
    max_retries: int
    result: BackgroundToolResultPart
    dispatched: tuple[int, int]
    """Where the model made the call: the run step, and the call's position in that step's response.

    Both are part of the recorded history, so a replay sorts the results the same way, however the calls' hooks
    were scheduled.
    """
    retry: Exception | None = None
    """The failure that counts toward the tool's `max_retries`, when the call is to be retried."""
    succeeded: bool = False
    """Whether the call returned a result, which resets the tool's retry count as for a sequential call."""


def _raise_if_retries_exhausted(tool_manager: ToolManager[Any], completion: _Completion) -> None:
    """Raise if a retry would take the tool past its `max_retries`, which ends the run as for a sequential call."""
    assert tool_manager.ctx is not None  # Set once the run has started.
    if tool_manager.ctx.retries.get(completion.tool_name, 0) >= completion.max_retries:
        raise UnexpectedModelBehavior(
            f'Tool {completion.tool_name!r} exceeded max retries count of {completion.max_retries}. '
            'Consider raising the retry limit, or see the docs on tool retries: '
            'https://pydantic.dev/docs/ai/tools-toolsets/tools-advanced/#tool-retries'
        ) from completion.retry


_SignalledError = (
    ApprovalRequired | CallDeferred | ToolRetryError | ToolFailedError | ModelRetry | ToolFailed | ValidationError
)
"""Errors a background task reports to the model as a failed result instead of ending the run."""


_RETRIED_ERRORS = (ToolRetryError, ModelRetry, ValidationError)
"""Errors a background task reports to the model as a failed result that counts toward the tool's `max_retries`."""

_FAILED_ERRORS = (ApprovalRequired, CallDeferred, ToolFailedError, ToolFailed)
"""Errors a background task reports to the model as a failed result that is not retried."""

_OutcomeLabel = Literal['success', 'retried', 'failed', 'denied', 'interrupted', 'error']
"""How a background call ended, recorded as `pydantic_ai.background_tools.outcome`."""

_OUTCOME_ATTR = 'pydantic_ai.background_tools.outcome'


def _outcome_of_error(error: BaseException) -> _OutcomeLabel:
    """Classify an error raised by a background call for its execution span.

    The names are `ToolReturnPart.outcome`'s, plus `error` for an exception that ends the run.
    """
    if isinstance(error, SkipToolExecution):
        # The skip's result is delivered like a successful call's, so it does not end the run.
        return 'denied' if isinstance(error.result, ToolDenied) else 'success'
    if isinstance(error, _RETRIED_ERRORS):
        return 'retried'
    if isinstance(error, _FAILED_ERRORS):
        return 'failed'
    if isinstance(error, anyio.get_cancelled_exc_class()):
        # Also when the tool raised it itself with no cancellation pending, which `_call` treats as ending
        # the run: telling the two apart needs a checkpoint, which would change how the task unwinds.
        return 'interrupted'
    return 'error'


async def _execute_traced(ctx: RunContext[Any], call: ToolCallPart, action: Callable[[], Awaitable[Any]]) -> Any:
    """Run a background call under its own span, since its `execute_tool` span ended with the placeholder reply.

    The span goes under the run's span, as the call's span ends before the work does, and links to the call's
    `execute_tool` span. `retried`, `failed` and `error` mark the span as failed: in the background,
    `ApprovalRequired` and `CallDeferred` can't defer the call, so they fail it.
    """
    attributes = {'gen_ai.tool.name': call.tool_name, 'gen_ai.tool.call.id': call.tool_call_id}
    with ctx.instrumentation.open_span(
        f'background_tools execute {call.tool_name}', attributes=attributes, parent='run', link_tool_call=True
    ) as span:
        try:
            result = await action()
        except BaseException as error:
            span.set_attribute(_OUTCOME_ATTR, _outcome_of_error(error))
            if isinstance(error, (ApprovalRequired, CallDeferred)):
                # `open_span` records a deferral as control flow, not an error, but here it fails the call. Its
                # message quotes nothing.
                span.set_attribute('error.type', exception_type_name(error))
                record_exception(span, error, include_content=False, escaped=False)
                set_error_status(span, error, include_content=False)
            raise
        span.set_attribute(_OUTCOME_ATTR, 'success')
        return result


def _format_background_failure(tool_name: str, task_id: str, error: _SignalledError) -> BackgroundToolResultPart:
    """Describe a tool-signalled failure to the model, as the call's failed result."""
    if isinstance(error, (ApprovalRequired, CallDeferred)):
        message = f'{type(error).__name__} was raised; background tools cannot defer a running task.'
    else:
        if isinstance(error, (ModelRetry, ToolFailed)):
            content: object = error.message
        elif isinstance(error, ValidationError):
            content = pydantic_core.to_json(
                error.errors(include_url=False, include_context=False), fallback=str
            ).decode()
        elif isinstance(error, ToolRetryError):
            content = error.tool_retry.content
        else:
            content = error.tool_failed.content
        message = content if isinstance(content, str) and content else type(error).__name__
    return make_background_result(tool_name, task_id, message, outcome='failed')


def _format_background_cancelled(tool_name: str, task_id: str, reason: str | None = None) -> BackgroundToolResultPart:
    """Describe a cancelled detached background call to the model as a failed result."""
    message = reason or f"Tool '{tool_name}' was cancelled before it finished."
    return make_background_result(tool_name, task_id, message, outcome='failed')


def _skipped_delivery(result: Any) -> tuple[Any, Literal['failed', 'denied'] | None]:
    """A skip's result and frame outcome as core delivers them: a `ToolDenied`'s message with `'denied'`."""
    if isinstance(result, ToolDenied):
        return result.message, 'denied'
    return result, None


def _format_background_result(
    tool_name: str, task_id: str, result: Any, *, outcome: Literal['failed', 'denied'] | None = None
) -> BackgroundToolResultPart:
    """The call's result as model-visible content: the return value, its files, then any `ToolReturn.content`."""
    if isinstance(result, ToolReturn):
        return_value: object = result.return_value
        extra_content = result.content
        metadata = result.metadata
    else:
        return_value = result
        extra_content = None
        metadata = None

    return_part = ToolReturnPart(tool_name=tool_name, tool_call_id=task_id, content=return_value)
    # The frame's attributes name the call the "running in background" reply announced, so the result needs no
    # preamble. `ToolReturn.content` is the tool's too, so it goes in the same frame, after what the tool returned.
    content: list[UserContent] = [return_part.model_response_str(), *return_part.files]
    if isinstance(extra_content, str):
        content.append(extra_content)
    elif extra_content is not None:
        content.extend(extra_content)
    # Adjacent text goes on separate lines, as one item.
    merged: list[UserContent] = []
    for item in content:
        if isinstance(item, str) and merged and isinstance(merged[-1], str):
            merged[-1] = f'{merged[-1]}\n{item}'
        else:
            merged.append(item)
    body = merged[0] if len(merged) == 1 and isinstance(merged[0], str) else merged
    return make_background_result(tool_name, task_id, body, metadata=metadata, outcome=outcome)


async def _propagate_requested_cancellation() -> None:
    """Raise the `CancelledError` being handled if the task was cancelled from outside.

    That's by an enclosing scope, or by the registry cancelling the task, which `Task.cancelling()` counts.
    """
    task = asyncio.current_task()
    assert task is not None  # A background call runs in a task.
    if task.cancelling():
        raise
    await anyio.lowlevel.checkpoint_if_cancelled()


async def _collect_failure(call: Callable[[], Awaitable[None]], errors: list[BaseException]) -> None:
    """Run `call`, adding an error it fails with to `errors` instead of raising it. Cancellation propagates."""
    try:
        await call()
    except anyio.get_cancelled_exc_class():
        raise
    except BaseException as exc:
        errors.append(exc)


def _runs_on_unthreaded_loop(ctx: RunContext[Any]) -> bool:
    """Whether this runs in a durable container whose event loop no other thread can wake, as Temporal's can't.

    Code there runs no worker threads: its tools run in the engine's durable units.
    """
    return not ctx.durability.thread_wakeable_loop


async def _run_call(ctx: RunContext[Any], call: Callable[[], Coroutine[Any, Any, None]]) -> None:
    """Run a background call in the registry's task."""
    if _runs_on_unthreaded_loop(ctx):
        # A group has no worker thread to wait for here. Its extra event-loop step would schedule the call's durable
        # unit later than earlier versions did, and a unit of the same type as a sibling's, such as a Temporal
        # activity, would then replay with the sibling's recorded result.
        await call()
        return
    # The registry cancels the task natively, which the group turns into an `anyio` cancellation. That is what makes
    # a synchronous tool's worker thread, which `anyio` shields, finish before the run ends.
    async with anyio.create_task_group() as group:
        group.start_soon(call)


class _SettledCount:
    """How many of a wait's calls have settled, counted as each settles, so a wait for many calls stays linear."""

    def __init__(self, total: int) -> None:
        self._total = total
        self._settled = 0
        self._event = anyio.Event()

    def add(self, _: asyncio.Task[None]) -> None:
        self._settled += 1
        self._event.set()

    @property
    def all(self) -> bool:
        return self._settled >= self._total

    async def changed(self) -> None:
        """Wait until another call has settled since the last time this returned."""
        await self._event.wait()
        # Nothing runs between the wake-up and this, so a call that settles later sets the new event.
        self._event = anyio.Event()


_DetachedOutcome = tuple[
    Literal['ok', 'failed', 'cancelled', 'error'],
    BackgroundToolResultPart,
    BaseException | None,
]


async def _run_detached_call(
    ctx: RunContext[Any],
    call: ToolCallPart,
    adopted: _TrackedCall,
) -> _DetachedOutcome:
    """Run an adopted foreground call detached from its originating run and return its outcome."""
    task_id = call.tool_call_id
    tool_name = call.tool_name
    execute = partial(_execute_traced, ctx, call, adopted.scoped.result)
    outcome: _DetachedOutcome | None = None

    async def _call() -> None:
        nonlocal outcome
        _backgrounded_call.set(call)
        try:
            result = await execute()
        except (*_RETRIED_ERRORS, *_FAILED_ERRORS) as exc:
            if isinstance(exc, ToolRetryError) and ctx.tool_manager is not None:  # pragma: no branch
                ctx.tool_manager.failed_tools.discard(tool_name)
            outcome = ('failed', _format_background_failure(tool_name, task_id, exc), None)
        except anyio.get_cancelled_exc_class():
            outcome = ('cancelled', _format_background_cancelled(tool_name, task_id, adopted.cancel_reason), None)
        except SkipToolExecution as exc:
            # As in `_background_run._call`: a hook skipped the call, so deliver its result as core does for a
            # skip, recording the call in the skip catch whatever stage raised it.
            record_tool_call(ctx.usage)
            skipped, frame_outcome = _skipped_delivery(exc.result)
            outcome = ('ok', _format_background_result(tool_name, task_id, skipped, outcome=frame_outcome), None)
        except Exception as exc:
            part = make_background_result(
                tool_name, task_id, f'Tool failed with {type(exc).__name__}.', outcome='failed'
            )
            outcome = ('error', part, exc)
        else:
            outcome = ('ok', _format_background_result(tool_name, task_id, result), None)

    try:
        await _run_call(ctx, _call)
    finally:
        if not adopted.scoped.task.done():  # pragma: no cover -- only if cancelled before `_call` awaits
            await cancel_and_drain(adopted.scoped.task)
    assert outcome is not None
    return outcome


def _finish_detached_task(
    calls: RunningCalls,
    ctx: RunContext[Any],
    call: ToolCallPart,
    adopted: _TrackedCall,
    work: InFlightWork[None],
    work_ids: set[str],
    on_complete: Callable[[BackgroundCallCompletion], None],
    done_task: asyncio.Task[_DetachedOutcome],
) -> None:
    _detached_tasks(calls).pop(done_task, None)
    if not adopted.scoped.task.done():  # pragma: no cover -- safety net if task cancelled before first await
        adopted.scoped.task.cancel()
    _untrack_call(calls, adopted)
    if done_task.cancelled():
        outcome: Literal['ok', 'failed', 'cancelled', 'error'] = 'cancelled'
        part = _format_background_cancelled(call.tool_name, call.tool_call_id, adopted.cancel_reason)
        error: BaseException | None = None
    else:
        outcome, part, error = done_task.result()
    work_ids.discard(work.id)
    ctx.in_flight.settle(work, error=error)
    on_complete(
        BackgroundCallCompletion(
            call_id=call.tool_call_id,
            tool_name=call.tool_name,
            run_id=ctx.run_id,
            conversation_id=ctx.conversation_id,
            outcome=outcome,
            part=part,
            _invocation=adopted.invocation,
        )
    )


def _background_receipt(tool_name: str, task_id: str) -> str:
    return (
        f"Tool '{tool_name}' is running in background (task {task_id}). This call is pending. "
        'Do not repeat or poll it; its result will arrive automatically. '
        'Continue independent work, or end your response.'
    )


def _raise_failure(tool_name: str, error: BaseException) -> NoReturn:
    """Raise a background call's failure from the registry's task, which the registry raises in the run."""
    if isinstance(error, SystemExit):
        # Raised from the registry's task, `asyncio` would re-raise it out of the event loop, stopping the process
        # instead of failing the run through its error hooks.
        raise RuntimeError(f'Background tool {tool_name!r} raised `SystemExit`.') from error
    raise error


@dataclass(frozen=True)
class RunningCall:
    """Snapshot of one running tool call returned by `RunningCalls.live()`."""

    call_id: str
    tool_name: str
    backgrounded: bool
    run_id: str | None = None
    _invocation: object = field(default_factory=object, kw_only=True, repr=False, compare=False)

    @property
    def invocation(self) -> object:
        """Opaque per-invocation identity distinguishing calls that reuse the same `call_id`."""
        return self._invocation


@dataclass(frozen=True, kw_only=True)
class BackgroundCallCompletion:
    """Outcome of a tool call detached through `RunningCalls(on_complete=...)`.

    `outcome` is `'ok'` on a normal return or on a hook skip delivered as the call's result; for a
    `ToolDenied` skip, `part` carries the denial message with `part.outcome == 'denied'`. It is `'failed'`
    on a tool-signalled failure (such as `ModelRetry` or `ToolFailed`), `'cancelled'` when cancelled, and
    `'error'` on an unhandled exception (including failures raised after the originating run ends when a
    run-scoped toolset or `wrap_run` cleanup closes its resources). In all failure modes, `part` is a
    failed `BackgroundToolResultPart`; for `'error'`, its text names only the exception type.
    """

    call_id: str
    tool_name: str
    run_id: str | None
    conversation_id: str | None
    outcome: Literal['ok', 'failed', 'cancelled', 'error']
    part: BackgroundToolResultPart
    _invocation: object = field(default_factory=object, repr=False, compare=False)

    @property
    def invocation(self) -> object:
        """Opaque per-invocation identity matching `RunningCall.invocation`."""
        return self._invocation


@dataclass
class _TrackedCall:
    """One foreground call tracked by `RunningCalls`, raced against a request to move it to the background."""

    run_id: str | None
    call_id: str
    tool_name: str
    scoped: ScopedTask[Any]
    conversation_id: str | None = None
    invocation: object = field(default_factory=object)
    request: anyio.Event = field(default_factory=anyio.Event)
    ready: bool = False
    backgrounded: bool = False
    host_cancelled: bool = False
    cancel_work: Callable[[], None] | None = None
    cancel_reason: str | None = None
    move_when_ready: bool = False
    """Whether `BackgroundTools` moves the call on its own as soon as the tool body starts."""
    moved_automatically: bool = False
    """Whether `BackgroundTools` moved the call on its own, rather than `RunningCalls.background`."""

    def snapshot(self) -> RunningCall:
        return RunningCall(
            call_id=self.call_id,
            tool_name=self.tool_name,
            backgrounded=self.backgrounded,
            run_id=self.run_id,
            _invocation=self.invocation,
        )


class _CallRegistry:
    """Internal per-handle registry backing `RunningCalls`."""

    def __init__(self) -> None:
        self.entries: dict[object, _TrackedCall] = {}
        # Not-yet-ready entries by (run_id, call_id), so `mark_ready` is O(1) per call. Core rejects duplicate
        # call IDs within a response, and a later response's calls start after earlier ones were tracked as ready.
        self.unready: dict[tuple[str | None, str | None], _TrackedCall] = {}

    def track(
        self,
        run_id: str | None,
        conversation_id: str | None,
        call: ToolCallPart,
        handler: WrapToolExecuteHandler,
        args: dict[str, Any],
    ) -> _TrackedCall:
        scoped = ScopedTask(handler(args))
        entry = _TrackedCall(
            run_id=run_id,
            call_id=call.tool_call_id,
            tool_name=call.tool_name,
            scoped=scoped,
            conversation_id=conversation_id,
        )
        self.entries[entry.invocation] = entry
        self.unready[(run_id, entry.call_id)] = entry
        scoped.task.add_done_callback(lambda _: self.discard(entry))
        return entry

    def mark_ready(self, run_id: str | None, call_id: str | None) -> None:
        if (entry := self.unready.pop((run_id, call_id), None)) is not None:
            entry.ready = True
            if entry.move_when_ready:
                _move_automatically(entry)

    def discard(self, entry: _TrackedCall) -> None:
        self.entries.pop(entry.invocation, None)
        if self.unready.get(key := (entry.run_id, entry.call_id)) is entry:
            del self.unready[key]


def _move_automatically(entry: _TrackedCall) -> None:
    """Move a running call to the background on `BackgroundTools`' own decision, as `RunningCalls.background` does."""
    if not entry.backgrounded and not entry.scoped.task.done():
        entry.backgrounded = entry.moved_automatically = True
        entry.request.set()


def _move_when_ready(entry: _TrackedCall) -> None:
    """Move `entry` now if the tool body has started, or as soon as it does.

    Core runs approval checks and `before_tool_execute` hooks inside the tracked call, so one that isn't ready yet can
    still be deferred for approval, which must happen in the foreground.
    """
    if entry.ready:
        _move_automatically(entry)
    else:
        entry.move_when_ready = True


def _registry(calls: RunningCalls) -> _CallRegistry:
    return calls._registry  # pyright: ignore[reportPrivateUsage]


def _on_complete(calls: RunningCalls) -> Callable[[BackgroundCallCompletion], None] | None:
    return calls._on_complete  # pyright: ignore[reportPrivateUsage]


def _detached_tasks(calls: RunningCalls) -> dict[asyncio.Task[_DetachedOutcome], _TrackedCall]:
    return calls._detached  # pyright: ignore[reportPrivateUsage]


def _track_call(
    calls: RunningCalls,
    run_id: str | None,
    conversation_id: str | None,
    call: ToolCallPart,
    handler: WrapToolExecuteHandler,
    args: dict[str, Any],
) -> _TrackedCall:
    return _registry(calls).track(run_id, conversation_id, call, handler, args)


def _untrack_call(calls: RunningCalls, entry: _TrackedCall) -> None:
    _registry(calls).discard(entry)


def _mark_call_ready(calls: RunningCalls, run_id: str | None, call_id: str | None) -> None:
    _registry(calls).mark_ready(run_id, call_id)


@dataclass
class _ReadyMarkingToolset(WrapperToolset[AgentDepsT]):
    """Mark a tracked foreground call ready just before the wrapped toolset runs its body."""

    calls: RunningCalls

    async def call_tool(
        self, name: str, tool_args: dict[str, Any], ctx: RunContext[AgentDepsT], tool: ToolsetTool[AgentDepsT]
    ) -> Any:
        _mark_call_ready(self.calls, ctx.run_id, ctx.tool_call_id)
        return await super().call_tool(name, tool_args, ctx, tool)


class RunningCalls:
    """Handle for inspecting eligible foreground tool calls and moving one to the background.

    Pass an instance to `BackgroundTools(calls=...)` so external code, such as a terminal shortcut,
    can promote a running call to a background task without cancelling or restarting it. Each tracked
    call gets a distinct `invocation` identity so concurrent runs and repeated call IDs within one
    run stay isolated.

    By default, backgrounded calls stay owned by the run (`on_end='drain'`) and keep the run open
    until they finish and deliver their result. Pass `on_complete=...` to detach backgrounded calls
    from the originating run instead (`on_end='detach'`): the run can finish while the call keeps
    running, and `on_complete` receives a `BackgroundCallCompletion` once the call settles
    (including a failed `BackgroundToolResultPart` when cancelled). Call `await calls.aclose()` when
    the owning session closes to cancel and drain any detached calls still running.

    A detached call's handler chain still executes inside the originating run's scopes, so a toolset
    the run entered (for example an `MCPToolset` session), a toolset `for_run` copy's `__aexit__`,
    or a capability's `wrap_run` cleanup (such as `Shell(persist_cwd=True)` clearing the run cwd)
    can end or fail the call once the run finishes. Such a failure is delivered through `on_complete`
    with a failed `BackgroundToolResultPart` (`outcome='failed'` for tool-signalled failures, or
    `outcome='error'` with `Tool failed with <ExceptionType>.` for unhandled exceptions), and the
    detached call's `background_tools execute` span remains parented to the originating run's span
    even after that span has ended. Detach mode is meant for tools that do not depend on run-scoped
    resources; omit `on_complete` (drain mode) when backgrounded calls need the run to stay open.

    Not thread-safe: `live()`, `background()`, `cancel()`, and `aclose()` must be called from the
    event loop thread running the agent.
    """

    def __init__(
        self,
        *,
        on_complete: Callable[[BackgroundCallCompletion], None] | None = None,
    ) -> None:
        self._registry = _CallRegistry()
        self._on_complete = on_complete
        self._detached: dict[asyncio.Task[_DetachedOutcome], _TrackedCall] = {}

    def live(self, *, conversation_id: str | None = None) -> tuple[RunningCall, ...]:
        """Return a snapshot of each currently running eligible call, optionally filtered by `conversation_id`.

        A call is listed once its approval checks and `before_tool_execute` hooks have passed and the
        tool is about to run.
        """
        return tuple(
            entry.snapshot()
            for entry in self._registry.entries.values()
            if (entry.ready or entry.backgrounded)
            and not entry.scoped.task.done()
            and (conversation_id is None or entry.conversation_id is None or entry.conversation_id == conversation_id)
        )

    def background(self, call: RunningCall) -> bool:
        """Request that `call` move to the background; return `True` only on the first accepted request.

        Must be called from the event loop thread running the agent (not thread-safe). Returns `False` if
        `call` is unknown, from another `RunningCalls` handle, not yet ready, already backgrounded,
        finished, or from a superseded invocation.
        """
        entry = self._registry.entries.get(call.invocation)
        if entry is None or not entry.ready or entry.backgrounded or entry.scoped.task.done():
            return False
        entry.backgrounded = True
        entry.request.set()
        return True

    def cancel(self, call: RunningCall) -> bool:
        """Cancel a backgrounded `call` while it is still running; return `True` if cancellation was requested.

        Must be called from the event loop thread running the agent (not thread-safe). Returns `False` if
        `call` is not ready, still running in the foreground, unknown, from another `RunningCalls` handle,
        already finished, or from a superseded invocation. In both drain and detach modes, cancelling a
        backgrounded call delivers a failed cancellation `BackgroundToolResultPart` for the model.
        """
        entry = self._registry.entries.get(call.invocation)
        if entry is None or not entry.ready or not entry.backgrounded or entry.scoped.task.done():
            return False
        self._registry.discard(entry)
        entry.host_cancelled = True
        if entry.cancel_work is not None:
            entry.cancel_work()
        if not entry.scoped.task.done():  # pragma: no branch
            entry.scoped.task.cancel()
        return True

    async def aclose(self, *, conversation_id: str | None = None, reason: str | None = None) -> None:
        """Cancel detached background calls started through this handle and wait for them to stop.

        When `conversation_id` is given, only detached calls belonging to that conversation are cancelled.
        `reason`, when provided, is used as the cancelled `BackgroundToolResultPart`'s message.
        """
        tasks: list[asyncio.Task[Any]] = []
        for task, entry in list(self._detached.items()):
            if conversation_id is not None and entry.conversation_id != conversation_id:
                continue
            if reason is not None:
                entry.cancel_reason = reason
            tasks.extend((task, entry.scoped.task))
        if tasks:
            await cancel_and_drain(*tasks)
            if any(task in self._detached for task in tasks):  # pragma: no cover -- already-done task callback tick
                await anyio.lowlevel.checkpoint()


@dataclass
class BackgroundTools(AbstractCapability[AgentDepsT]):
    """Run selected tools in the background while the agent continues.

    The model receives a "started" message right away and the result when the tool finishes.

    ```python
    import asyncio

    from pydantic_ai import Agent
    from pydantic_ai_harness import BackgroundTools

    # Default: any tool with `metadata={'background': True}` or `long_running=True` runs in the background.
    agent = Agent('openai:gpt-5.6-sol', capabilities=[BackgroundTools()])

    @agent.tool_plain(metadata={'background': True})
    async def slow_research(query: str) -> str:
        await asyncio.sleep(60)  # stand-in for a long-running job
        return f'Research findings for {query!r}'
    ```

    A tool annotated with `ToolAnnotations(long_running=True)` also runs in the background by default, unless
    its `background` metadata says otherwise. Pass `tools=...` to select tools by name, metadata, or a function
    instead. Use `metadata={'background': 'optional'}` to let the model decide for each call.

    Warning:
        Cancelling a run also cancels its background tools. Async tools must allow cancellation.
        Python cannot stop a synchronous tool before it returns.

    See the Background Tools guide for streaming, realtime, and durable execution.
    """

    telemetry_namespace = 'background_tools'

    tools: ToolSelector[AgentDepsT] = _marked_or_long_running
    """Which tools always run in the background, unless the run executes tools sequentially.

    Use `'all'`, a list of names, matching metadata, or a function that chooses each tool. The
    default selects tools with `metadata={'background': True}`, or `long_running=True` in their
    [`annotations`][pydantic_ai.tools.ToolDefinition.annotations]. Explicit `background` metadata
    wins over the annotation, so `metadata={'background': False}` keeps a long-running tool in the
    foreground. A selector you pass replaces the default, and only consults the annotation if it
    does so itself.

    A tool marked with `metadata={'background': 'optional'}` lets the model decide for each call
    unless this selector chooses it. Sequential tools, realtime sessions, and calls that code mode's
    `run_code` makes from its sandbox run normally.
    """

    model_facing: bool = field(default=True, kw_only=True)
    """Whether to expose backgrounding to the model.

    When `False`, `BackgroundTools` injects no background-execution instructions and does not add
    the `run_in_background` argument for `metadata={'background': 'optional'}` tools. `tools`
    still governs which tools always run in the background; combine `tools=[]`, `model_facing=False`,
    and `calls=RunningCalls(...)` for strictly host- or user-driven backgrounding.

    When instances sharing an `id` are combined, backgrounding stays model-facing if any of them is,
    the same way their `tools` selectors are unioned: an explicit `False` does not override another
    instance's default `True`.
    """

    calls: RunningCalls | None = field(default=None, kw_only=True)
    """Optional handle for inspecting foreground calls and moving one to the background mid-execution."""

    auto_background_after: float | None = field(default=None, kw_only=True)
    """Move a foreground call still running after this many seconds to the background, without restarting it.

    The model gets the same started message as for a call that ran in the background from the start, and the
    result when the call finishes. Applies to every call that can move to the background mid-execution (not
    output tools, sequential tools or runs, realtime sessions, durable runs, or calls code mode's `run_code` makes),
    except tools with `metadata={'background': False}`, and only once its approval checks and `before_tool_execute`
    hooks have passed. Off by default.

    When instances sharing an `id` are combined, the smallest threshold applies.
    """

    background_on_queued_work: bool = field(default=False, kw_only=True)
    """Move a running foreground call to the background as soon as content is queued for the run.

    Queued content, such as a user message sent while the call runs or what `ctx.enqueue()` added, is only
    delivered at the next model request, which waits for the call. Moving the call to the background lets the
    model address that content while the call keeps running. Content queued with `priority='when_idle'` doesn't
    count, since it waits until the agent would otherwise stop, and neither does a capability load. Content a call
    enqueues itself does, so such a call moves itself. Applies to the same calls as `auto_background_after`. Off by
    default.

    When instances sharing an `id` are combined, it's on if any of them turns it on.
    """

    id: str | None = 'background_tools'

    @classmethod
    def from_spec(
        cls,
        tools: ToolSelector[AgentDepsT] = _marked_or_long_running,
        *,
        model_facing: bool = True,
        auto_background_after: float | None = None,
        background_on_queued_work: bool = False,
        id: str | None = 'background_tools',
        description: str | None = None,
        defer_loading: bool = False,
    ) -> BackgroundTools[AgentDepsT]:
        """Build from an agent spec, where `calls` stays unset."""
        return cls(
            tools=tools,
            model_facing=model_facing,
            auto_background_after=auto_background_after,
            background_on_queued_work=background_on_queued_work,
            id=id,
            description=description,
            defer_loading=defer_loading,
        )

    @classmethod
    def combine(cls, capabilities: Sequence[AbstractCapability[AgentDepsT]]) -> AbstractCapability[AgentDepsT]:
        """Combine selectors so each matching tool is scheduled exactly once."""
        merged = super().combine(capabilities)
        # Core only groups instances of the same capability class under one id.
        assert isinstance(merged, cls)
        typed: list[BackgroundTools[AgentDepsT]] = []
        for capability in capabilities:
            assert isinstance(capability, cls)
            typed.append(capability)
        model_facing = any(capability.model_facing for capability in typed)
        # The earliest threshold wins, so no instance's calls wait longer than it asked for.
        auto_background_after = min(
            (c.auto_background_after for c in typed if c.auto_background_after is not None), default=None
        )
        background_on_queued_work = any(capability.background_on_queued_work for capability in typed)

        async def matches_any(ctx: RunContext[AgentDepsT], tool_def: ToolDefinition) -> bool:
            for capability in typed:
                if await matches_tool_selector(capability.tools, ctx, tool_def):
                    return True
            return False

        return replace(
            merged,
            tools=matches_any,
            model_facing=model_facing,
            auto_background_after=auto_background_after,
            background_on_queued_work=background_on_queued_work,
        )

    _receipts: set[str] = field(default_factory=set[str], init=False, repr=False, compare=False)
    """Tools whose started message core counted as a success since the last node boundary."""
    _unsettled: list[_Completion] = field(default_factory=list[_Completion], init=False, repr=False, compare=False)
    """Delivered calls whose outcome has not been charged to the tool's retry count yet."""
    _queued: dict[str, _Completion] = field(
        default_factory=dict[str, _Completion], init=False, repr=False, compare=False
    )
    """Delivered calls by the ID `enqueue` returned, so a pause can take back the ones still queued."""
    _prepared_modes: dict[str, Literal['always', 'optional'] | None] = field(
        default_factory=dict[str, Literal['always', 'optional'] | None], init=False, repr=False, compare=False
    )
    _started: bool = field(default=False, init=False, repr=False, compare=False)
    """Whether this run has started a background call, so it has live work to wait for."""
    _works: dict[str, InFlightWork[None]] = field(
        default_factory=dict[str, InFlightWork[None]], init=False, repr=False, compare=False
    )
    """This run's calls that are still running, by the ID of their in-flight work.

    Their `tool_calls` reservations are not released yet. Other work in the registry can share their kind, so a pause
    or pending model response waits for or cancels only these.
    """
    _dispatched: dict[str, tuple[int, int]] = field(
        default_factory=dict[str, tuple[int, int]], init=False, repr=False, compare=False
    )
    """Where the model made each call in `_works`, by the ID of its in-flight work."""
    _work_ids: set[str] = field(default_factory=set[str], init=False, repr=False, compare=False)
    """Live work IDs allocated by this capability (attached and detached), for O(1) collision checks."""
    _work_id_next: dict[str, int] = field(default_factory=dict[str, int], init=False, repr=False, compare=False)
    """Next suffix index per work-ID base, keeping repeated-ID allocation O(1) amortized."""
    _adopted: dict[str, _TrackedCall] = field(
        default_factory=dict[str, _TrackedCall], init=False, repr=False, compare=False
    )
    """Adopted foreground calls by their work ID, so teardown cancels any whose registry task never started."""
    _cancelled_adopted: list[asyncio.Task[Any]] = field(
        default_factory=list[asyncio.Task[Any]], init=False, repr=False, compare=False
    )
    """Adopted tasks cancelled in `_release` whose async cleanup still needs to be drained."""
    _completed: list[_Completion] = field(default_factory=list[_Completion], init=False, repr=False, compare=False)
    """Finished calls in completion order, not delivered yet: `after_node_run` takes them at the node boundary."""
    _failed: bool = field(default=False, init=False, repr=False, compare=False)
    """Whether a call has failed with an error that ends the run, which the registry raises after the step."""
    _warned_foreground: bool = field(default=False, init=False, repr=False, compare=False)
    """Whether this run has warned that its tools run in the foreground, because it can't run them in the background."""
    _auto_calls: RunningCalls = field(default_factory=RunningCalls, init=False, repr=False, compare=False)
    """Tracks foreground calls for `auto_background_after` and `background_on_queued_work` when `calls` is unset."""

    def get_instructions(self) -> Callable[[RunContext[AgentDepsT]], str | None] | None:
        return _instructions if self.model_facing else None

    def _realtime_uncalled_hooks(self) -> tuple[str, ...]:
        # `before_node_run` and `after_node_run` only settle and deliver background outcomes, and no
        # tool runs in the background in a realtime session (`_background_mode` returns `None` when
        # `ctx.realtime`), so the session needs nothing from them. A private core contract until #7190
        # maps hooks onto sessions.
        # Measured against this class, so a subclass that adds its own hooks still warns.
        return self._realtime_uncalled_hooks_overriding(BackgroundTools)

    async def for_run(self, ctx: RunContext[AgentDepsT]) -> BackgroundTools[AgentDepsT]:
        per_run = replace(self)
        # Shared with the instance whose wrapper toolset marks calls ready.
        per_run._auto_calls = self._auto_calls
        return per_run

    async def _background_mode(
        self, ctx: RunContext[AgentDepsT], tool_def: ToolDefinition
    ) -> Literal['always', 'optional'] | None:
        """Whether `tool_def` always runs in the background, may on request, or cannot in this run."""
        return None if _foreground_reason(ctx) else await self._selected_mode(ctx, tool_def)

    async def _selected_mode(
        self, ctx: RunContext[AgentDepsT], tool_def: ToolDefinition
    ) -> Literal['always', 'optional'] | None:
        """How `tool_def` is configured to run, whatever the run's parallel execution mode."""
        if ctx.realtime or tool_def.sequential:
            return None
        if await matches_tool_selector(self.tools, ctx, tool_def):
            return 'always'
        if self.model_facing and (tool_def.metadata or {}).get('background') == 'optional':
            return 'optional'
        return None

    def get_ordering(self) -> CapabilityOrdering:
        # Outside `SetToolMetadata`, so the tools reach `_prepare_tools` with its metadata.
        return CapabilityOrdering(wraps=[SetToolMetadata])

    def get_wrapper_toolset(self, toolset: AbstractToolset[AgentDepsT]) -> AbstractToolset[AgentDepsT]:
        wrapped: AbstractToolset[AgentDepsT] = PreparedToolset(toolset, self._prepare_tools)
        if self.calls is not None:
            return _ReadyMarkingToolset(wrapped, calls=self.calls)
        if self.auto_background_after is not None or self.background_on_queued_work:
            return _ReadyMarkingToolset(wrapped, calls=self._auto_calls)
        return wrapped

    async def _prepare_tools(
        self, ctx: RunContext[AgentDepsT], tool_defs: list[ToolDefinition]
    ) -> list[ToolDefinition]:
        self._prepared_modes.clear()
        # Core skips a deferred capability's hooks until it is loaded, but not its wrapper toolset.
        if self.defer_loading is True and self.id not in ctx.active_capability_ids:
            return tool_defs
        sequential = _runs_tools_sequentially(ctx)
        foreground: list[str] = []
        for tool_def in tool_defs:
            mode = await self._selected_mode(ctx, tool_def)
            if sequential and mode is not None:
                foreground.append(tool_def.name)
                mode = None
            self._prepared_modes[tool_def.name] = mode
        background = [name for name, mode in self._prepared_modes.items() if mode is not None]
        _refuse_if_suspending_by_ending_run(ctx, background)
        foreground_reason = _foreground_reason(ctx)
        if background and foreground_reason:
            # A run that can't track work that outlives a step, such as a DBOS run, keeps them in the foreground.
            foreground.extend(background)
            self._prepared_modes.update(dict.fromkeys(background))
        prepared = [
            _with_run_in_background(tool_def) if self._prepared_modes[tool_def.name] == 'optional' else tool_def
            for tool_def in tool_defs
        ]
        if foreground and not self._warned_foreground:
            self._warned_foreground = True
            warnings.warn(
                f'`BackgroundTools` runs {", ".join(map(repr, foreground))} in the foreground{foreground_reason}',
                UserWarning,
            )
        return prepared

    async def _prepared_mode(
        self, ctx: RunContext[AgentDepsT], tool_def: ToolDefinition
    ) -> Literal['always', 'optional'] | None:
        if tool_def.name in self._prepared_modes:
            return self._prepared_modes[tool_def.name]
        return await self._background_mode(ctx, tool_def)

    async def before_tool_validate(
        self,
        ctx: RunContext[AgentDepsT],
        *,
        call: ToolCallPart,
        tool_def: ToolDefinition,
        args: RawToolArgs,
    ) -> RawToolArgs:
        if await self._prepared_mode(ctx, tool_def) != 'optional':
            return args
        parsed: Any = args
        if isinstance(args, str):
            # The parser `ToolCallPart.args_as_dict` uses, so `wrap_tool_execute` reads the same flag back.
            try:
                parsed = pydantic_core.from_json(args)
            except ValueError:
                return args  # Core turns malformed or too deeply nested JSON into a retry.
        if not isinstance(parsed, dict):
            return args
        # The tool's validator rejects unknown arguments, so the flag is removed and checked here.
        stripped: dict[str, Any] = {**parsed}
        flag = stripped.pop(_RUN_IN_BACKGROUND, False)
        if flag is not None and not isinstance(flag, bool):
            raise ModelRetry(f'`{_RUN_IN_BACKGROUND}` must be true or false.')
        return stripped

    def _can_background_live(self, ctx: RunContext[AgentDepsT], tool_def: ToolDefinition) -> bool:
        """Whether a foreground call can move to the background mid-execution through `self.calls`."""
        return (
            not ctx.realtime
            and not ctx.in_durable_context
            and not tool_def.sequential
            and not _runs_tools_sequentially(ctx)
            and _in_flight_unavailable(ctx) is None
        )

    async def wrap_tool_execute(
        self,
        ctx: RunContext[AgentDepsT],
        *,
        call: ToolCallPart,
        tool_def: ToolDefinition,
        args: dict[str, Any],
        handler: WrapToolExecuteHandler,
    ) -> Any:
        if _dispatched_by_tool(ctx) or _backgrounded_call.get() is call:
            return await handler(args)
        mode = await self._prepared_mode(ctx, tool_def)
        # The flag was removed before validation, so it is read from the call as the model sent it.
        if mode is None or (mode == 'optional' and call.args_as_dict().get(_RUN_IN_BACKGROUND) is not True):
            auto = self._auto_backgrounds(tool_def)
            handle = self.calls if self.calls is not None else self._auto_calls if auto else None
            if handle is not None and self._can_background_live(ctx, tool_def):
                entry = _track_call(handle, ctx.run_id, ctx.conversation_id, call, handler, args)
                return await self._run_with_background_handle(ctx, call, args, handler, entry, handle, auto=auto)
            return await handler(args)

        return self._start_background(ctx, call, args, handler)

    async def _run_with_background_handle(
        self,
        ctx: RunContext[AgentDepsT],
        call: ToolCallPart,
        args: dict[str, Any],
        handler: WrapToolExecuteHandler,
        entry: _TrackedCall,
        calls: RunningCalls,
        *,
        auto: bool,
    ) -> Any:
        scoped = entry.scoped
        request_task = asyncio.create_task(entry.request.wait())
        adopted = False
        try:
            with self._moving_automatically(ctx, entry, enabled=auto):
                await asyncio.wait((scoped.task, request_task), return_when=asyncio.FIRST_COMPLETED)
            # A call moved on its own can finish in the same step it became ready, such as by raising
            # `ApprovalRequired` from a toolset below the marker: core handles that in the foreground.
            if entry.backgrounded and not (entry.moved_automatically and scoped.task.done()):
                receipt = self._start_background(ctx, call, args, handler, adopted=entry)
                adopted = True
                return receipt
            return scoped.task.result()
        finally:
            if not request_task.done():
                await cancel_and_drain(request_task)
            if not adopted:
                _untrack_call(calls, entry)
                if not scoped.task.done():
                    if in_cancelled_anyio_scope():
                        await scoped.wait()
                    else:
                        await cancel_and_drain(scoped.task)

    def _auto_backgrounds(self, tool_def: ToolDefinition) -> bool:
        """Whether a foreground call of `tool_def` moves to the background on its own, by time or queued content."""
        enabled = self.auto_background_after is not None or self.background_on_queued_work
        return enabled and (tool_def.metadata or {}).get('background') is not False

    @contextmanager
    def _moving_automatically(
        self, ctx: RunContext[AgentDepsT], entry: _TrackedCall, *, enabled: bool
    ) -> Generator[None]:
        """Request that `entry` move to the background once it has run too long or content is queued, while open."""
        if not enabled:
            yield
            return
        loop = asyncio.get_running_loop()
        after = self.auto_background_after
        timer = None if after is None else loop.call_later(after, _move_when_ready, entry)
        try:
            with ExitStack() as stack:
                if self.background_on_queued_work:
                    queue = run_queue(ctx)

                    check_scheduled = False

                    def move_if_queued() -> None:
                        nonlocal check_scheduled
                        check_scheduled = False
                        if entry.backgrounded or entry.move_when_ready:
                            return
                        # Only content for the next request: `when_idle` content waits until the agent would stop.
                        if any(pending.priority == 'asap' for pending in list(queue)):
                            _move_when_ready(entry)

                    # `enqueue` may be called from another thread. Watched before checking, so content queued in
                    # between isn't missed. A burst of appends schedules one check, not one each.
                    def schedule_check() -> None:
                        nonlocal check_scheduled
                        if not check_scheduled:
                            check_scheduled = True
                            loop.call_soon_threadsafe(move_if_queued)

                    stack.enter_context(queue.watch_append(schedule_check))
                    move_if_queued()
                yield
        finally:
            if timer is not None:
                timer.cancel()

    def _start_background(
        self,
        ctx: RunContext[AgentDepsT],
        call: ToolCallPart,
        args: dict[str, Any],
        handler: WrapToolExecuteHandler,
        *,
        adopted: _TrackedCall | None = None,
    ) -> str:
        if adopted is not None and self.calls is not None and (on_complete := _on_complete(self.calls)) is not None:
            return self._start_detached(ctx, call, adopted, on_complete)
        task_id = call.tool_call_id
        tool_name = call.tool_name
        dispatched = (ctx.run_step, position_in_response(ctx, call.tool_call_id))

        # The model-visible task ID stays the call's. Ordinary calls keep plain `task_id` (with `#n` on live
        # collisions); only adopted/detached calls take a deterministic prefix so a second `calls=` instance does
        # not collide with the agent's own `BackgroundTools`.
        work_id = self._next_work_id(task_id, adopted=adopted is not None)
        action: Callable[[], Awaitable[Any]] = adopted.scoped.result if adopted is not None else partial(handler, args)
        execute = partial(_execute_traced, ctx, call, action)
        run = self._background_run(ctx, call, execute, dispatched, work_id, adopted=adopted)
        work = ctx.in_flight.start(run, kind=_KIND, name=tool_name, id=work_id, on_end='drain')
        self._work_ids.add(work_id)
        if adopted is not None:
            self._adopted[work_id] = adopted
        ctx.usage.tool_calls += 1
        self._works[work_id] = work
        self._dispatched[work_id] = dispatched
        self._receipts.add(tool_name)
        self._started = True
        return _background_receipt(tool_name, task_id)

    def _next_work_id(self, task_id: str, *, adopted: bool = False) -> str:
        """Pick an unused work ID in O(1); prefix only adopted/detached calls deterministically."""
        base = f'{self.id or "background_tools"}:{task_id}' if adopted else task_id
        if base not in self._work_ids:
            return base
        repeats = self._work_id_next.get(base, 1)
        while (work_id := f'{base}#{repeats}') in self._work_ids:
            repeats += 1
        self._work_id_next[base] = repeats + 1
        return work_id

    def _start_detached(
        self,
        ctx: RunContext[AgentDepsT],
        call: ToolCallPart,
        adopted: _TrackedCall,
        on_complete: Callable[[BackgroundCallCompletion], None],
    ) -> str:
        """Detach an adopted foreground call from this run so the turn can end while it keeps running."""
        calls = self.calls
        assert calls is not None
        task_id = call.tool_call_id
        tool_name = call.tool_name
        detached_task: asyncio.Task[_DetachedOutcome] | None = None

        def cancel_detached() -> None:
            if not adopted.scoped.task.done():  # pragma: no branch
                adopted.scoped.task.cancel()
            if detached_task is not None and not detached_task.done():  # pragma: no branch
                detached_task.cancel()

        work_id = self._next_work_id(task_id, adopted=True)
        work = ctx.in_flight.register(kind=_KIND, name=tool_name, id=work_id, on_end='detach', cancel=cancel_detached)
        self._work_ids.add(work_id)
        adopted.cancel_work = cancel_detached
        detached_task = asyncio.create_task(
            _run_detached_call(ctx, call, adopted), name=f'background_tool_detached {work_id}'
        )
        _detached_tasks(calls)[detached_task] = adopted
        detached_task.add_done_callback(
            partial(_finish_detached_task, calls, ctx, call, adopted, work, self._work_ids, on_complete)
        )
        self._receipts.add(tool_name)
        return _background_receipt(tool_name, task_id)

    def _release(self, ctx: RunContext[AgentDepsT], work_id: str) -> None:
        """Release the `tool_calls` reservation of a call, once."""
        self._work_ids.discard(work_id)
        # Only an eager task factory runs the work's `finally` after `_release_settled` has released it.
        if self._works.pop(work_id, None) is not None:  # pragma: no branch
            ctx.usage.tool_calls -= 1
            del self._dispatched[work_id]
        if (adopted := self._adopted.pop(work_id, None)) is not None and not adopted.scoped.task.done():
            _untrack_call(self.calls if self.calls is not None else self._auto_calls, adopted)
            adopted.scoped.task.cancel()
            self._cancelled_adopted.append(adopted.scoped.task)

    async def _release_settled(self, ctx: RunContext[AgentDepsT], *, all_adopted: bool = False) -> None:
        """Release reservations of settled work and await cleanup of any cancelled adopted tasks."""
        for work_id, work in [*self._works.items()]:
            if work.state != 'running' or (all_adopted and work_id in self._adopted):
                self._release(ctx, work_id)
        if self._cancelled_adopted:
            tasks, self._cancelled_adopted = self._cancelled_adopted, []
            # `_release` already requested one cancellation per task; await completion shielded without re-cancelling
            # so an adopted task already unwinding in an async `finally` block finishes cleanly.
            with anyio.CancelScope(shield=True):
                await asyncio.gather(*tasks, return_exceptions=True)

    def _background_run(
        self,
        ctx: RunContext[AgentDepsT],
        call: ToolCallPart,
        execute: Callable[[], Awaitable[Any]],
        dispatched: tuple[int, int],
        work_id: str,
        *,
        adopted: _TrackedCall | None = None,
    ) -> Callable[[], Awaitable[None]]:
        """The coroutine function that runs `call` in the background and hands its outcome to `after_node_run`."""
        task_id = call.tool_call_id
        tool_name = call.tool_name

        def failure(error: _SignalledError, *, retry: Exception | None = None) -> _Completion:
            result = _format_background_failure(tool_name, task_id, error)
            return _Completion(tool_name, ctx.max_retries, result, dispatched, retry=retry)

        async def _call() -> None:
            # Set inside the task, so only this call's own handler chain sees it.
            _backgrounded_call.set(call)
            try:
                result = await execute()
            except SkipToolExecution as exc:
                # A hook skipped the call, so its body never ran for core to count it. Count it here, as core
                # does for a skip; the run's finally still releases the reservation, leaving one count.
                record_tool_call(ctx.usage)
                skipped, outcome = _skipped_delivery(exc.result)
                completion = _Completion(
                    tool_name,
                    ctx.max_retries,
                    _format_background_result(tool_name, task_id, skipped, outcome=outcome),
                    dispatched,
                    succeeded=True,
                )
            except ToolRetryError as exc:
                # Core charged the tool body's `ModelRetry` to the issuing step, whose count the next step may
                # already have carried over. `_settle` charges it on delivery instead, so it counts exactly once.
                assert ctx.tool_manager is not None  # Set for every tool call.
                ctx.tool_manager.failed_tools.discard(tool_name)
                completion = failure(exc, retry=exc)
            except (ModelRetry, ValidationError) as exc:
                # Raised by an execute hook such as `before_tool_execute`. Core counts it outside
                # `wrap_tool_execute`, so `_settle` does.
                completion = failure(exc, retry=exc)
            except _FAILED_ERRORS as exc:
                completion = failure(exc)
            except anyio.get_cancelled_exc_class():
                if adopted is not None and adopted.host_cancelled:
                    completion = _Completion(
                        tool_name,
                        ctx.max_retries,
                        _format_background_cancelled(tool_name, task_id, adopted.cancel_reason),
                        dispatched,
                    )
                else:
                    # If no cancellation was requested from outside, the tool raised this itself, which a task can't
                    # report as a failure: it cancels the run, like `ctx.cancel()`.
                    await _propagate_requested_cancellation()
                    ctx.cancel()
                    return
            else:
                completion = _Completion(
                    tool_name,
                    ctx.max_retries,
                    _format_background_result(tool_name, task_id, result),
                    dispatched,
                    succeeded=True,
                )
            self._completed.append(completion)

        return partial(self._run_background_call, ctx, _call, work_id, tool_name)

    async def _run_background_call(
        self,
        ctx: RunContext[AgentDepsT],
        call: Callable[[], Awaitable[None]],
        work_id: str,
        tool_name: str,
    ) -> None:
        """Run one background call, releasing its reservation and re-raising a run-ending failure after it."""
        # Any other error is the work's own failure, which ends the run as it would for a sequential tool: the
        # registry raises it. It's raised from outside the group, which would wrap it in an `ExceptionGroup`.
        errors: list[BaseException] = []

        try:
            await _run_call(ctx, partial(_collect_failure, call, errors))
        finally:
            # Core counts a successful call when the tool body returns, replacing this reservation.
            self._release(ctx, work_id)
            # Checked here, so a failure the call raised still ends the run if the task is cancelled before the
            # group exits, as a pending model response cancels the calls still live.
            if errors:
                self._failed = True
                _raise_failure(tool_name, errors[0])

    async def after_node_run(
        self,
        ctx: RunContext[AgentDepsT],
        *,
        node: AgentNode[AgentDepsT],
        result: NodeResult[AgentDepsT],
    ) -> NodeResult[AgentDepsT]:
        from pydantic_graph import End

        # A finished call is delivered at the node boundary, so that its retry is charged before the next step
        # carries the counts over, and its result is queued where a replay queues it.
        if self._started and isinstance(result, End) and isinstance(result.data.output, DeferredToolRequests):
            # A pause ends the run without another model request, so no later step would take a result that arrives
            # after it: wait for every live call, so the request recorded at the pause carries all their results, in
            # the order the calls were dispatched. A failure ends the run first: the registry raises it once this
            # hook returns.
            if await self._wait(ctx, until='all'):
                self._deliver_completed(ctx)
                self._requeue_in_dispatch_order(ctx)
                # No later node will settle them, so a retry that exhausts its budget ends the run here.
                self._settle(ctx)
            await self._release_settled(ctx)
            return result
        self._deliver_completed(ctx)
        if self._started and isinstance(result, End):
            if isinstance(result.data.output, PendingModelResponse):
                # The run ends once its request is submitted, and no request would carry a later result: cancel the
                # calls still live, so the run doesn't wait for them, and queue the results they held back.
                for work in [*self._works.values()]:
                    work.cancel()
                self._deliver_completed(ctx, held=True)
            elif not ctx.pending_messages:
                # The model is ending the run while calls are still live: wait for the next result, so that the run's
                # end-of-run drain turns its follow-up into another model request.
                await self._wait(ctx, until='first')
                self._deliver_completed(ctx)
        await self._release_settled(ctx)
        return result

    async def after_run(self, ctx: RunContext[AgentDepsT], *, result: AgentRunResult[Any]) -> AgentRunResult[Any]:
        await self._release_settled(ctx)
        return result

    async def on_run_error(self, ctx: RunContext[AgentDepsT], *, error: BaseException) -> AgentRunResult[Any]:
        await self._release_settled(ctx)
        raise error

    async def wrap_run(self, ctx: RunContext[AgentDepsT], *, handler: WrapRunHandler) -> AgentRunResult[Any]:
        try:
            return await handler()
        finally:
            await self._release_settled(ctx, all_adopted=True)

    async def _wait(self, ctx: RunContext[AgentDepsT], *, until: Literal['first', 'all']) -> bool:
        """Wait until a result is due (`'first'`) or every call has finished (`'all'`), or one has failed.

        A failure ends the run, and so does a retry past its tool's budget, as soon as it arrives, without waiting for
        the other calls. Returns whether no call failed.
        """
        # Only the calls this capability started: other work can share their kind.
        works = [*self._works.values()]
        settled = _SettledCount(len(works))
        # Loose tasks drained in the `finally`, not a task group: a retry past its budget raises from this loop, and a
        # group would wrap that error in an `ExceptionGroup`.
        waiters = [asyncio.create_task(work.wait()) for work in works]
        for waiter in waiters:
            waiter.add_done_callback(settled.add)
        checked = 0
        try:
            while True:
                # Only the completions that arrived since the last check, so each one is checked once. A retry
                # held behind an earlier call that never finishes would otherwise never end the run.
                self._raise_if_retries_exhausted(ctx, self._completed[checked:])
                checked = len(self._completed)
                # A call that failed before the wait began isn't live any more, so the flag, not `works`, says one has.
                if self._failed or (until == 'first' and self._deliverable()) or settled.all:
                    break
                await settled.changed()
        finally:
            # The waiters don't outlive this wait, however it ends.
            await cancel_and_drain(*waiters)
        return not self._failed

    def _raise_if_retries_exhausted(self, ctx: RunContext[AgentDepsT], completions: Sequence[_Completion]) -> None:
        assert ctx.tool_manager is not None  # Set once the run has started.
        for completion in completions:
            if completion.retry is not None:
                _raise_if_retries_exhausted(ctx.tool_manager, completion)

    async def before_node_run(
        self, ctx: RunContext[AgentDepsT], *, node: AgentNode[AgentDepsT]
    ) -> AgentNode[AgentDepsT]:
        await self._release_settled(ctx)
        self._settle(ctx)
        # Keep only the results a pause could still take back, so a long run doesn't hold every delivered one.
        still_queued = {message.enqueue_id for message in ctx.pending_messages or ()}
        self._queued = {enqueue_id: c for enqueue_id, c in self._queued.items() if enqueue_id in still_queued}
        return node

    def _deliverable(self) -> list[_Completion]:
        """The finished calls to deliver now, in the order they were dispatched.

        A call waits for every call the model made before it in the same step, so the results reach the history in
        the same order however the calls' timing goes, as a durable replay and the prompt cache need.
        """
        finished = {completion.dispatched for completion in self._completed}
        # The first position still running in each step. A call whose completion is in but whose task hasn't
        # returned yet holds nothing back.
        held_from: dict[int, int] = {}
        for work_id, work in self._works.items():
            step, position = self._dispatched[work_id]
            if work.state == 'running' and (step, position) not in finished:
                held_from[step] = min(position, held_from.get(step, position))
        return sorted(
            (c for c in self._completed if c.dispatched[1] < held_from.get(c.dispatched[0], c.dispatched[1] + 1)),
            key=lambda completion: completion.dispatched,
        )

    def _deliver_completed(self, ctx: RunContext[AgentDepsT], *, held: bool = False) -> None:
        """Queue the finished calls that are due, or with `held`, every finished call, in dispatch order."""
        if held:
            deliverable = sorted(self._completed, key=lambda completion: completion.dispatched)
        else:
            deliverable = self._deliverable()
        delivered = {id(completion) for completion in deliverable}
        self._completed = [completion for completion in self._completed if id(completion) not in delivered]
        for completion in deliverable:
            self._enqueue(ctx, completion)
        self._unsettled.extend(deliverable)

    def _enqueue(self, ctx: RunContext[AgentDepsT], completion: _Completion) -> None:
        enqueue_id = ctx.enqueue(completion.result)
        assert enqueue_id is not None  # Only an empty call queues nothing.
        self._queued[enqueue_id] = completion

    def _requeue_in_dispatch_order(self, ctx: RunContext[AgentDepsT]) -> None:
        """Queue the results no request has carried yet in the order their calls were dispatched.

        They arrive in whatever order the tasks finish, but the request recorded at a pause must come out the same
        when a durable engine replays the run.
        """
        taken_back = [completion for enqueue_id, completion in self._queued.items() if ctx.dequeue(enqueue_id)]
        self._queued.clear()
        for completion in sorted(taken_back, key=lambda completion: completion.dispatched):
            self._enqueue(ctx, completion)

    def _settle(self, ctx: RunContext[AgentDepsT]) -> None:
        """Charge delivered calls to the tool manager whose retry counts the next step carries over.

        A background call finishes after the step that issued it, so this settles it as core settles a
        sequential call at the end of its step: a retry counts toward `max_retries`, a result resets the count,
        and the started message counts as neither.
        """
        if not self._receipts and not self._unsettled:
            return
        # Before a node runs, the context holds the run's current tool manager.
        tool_manager = ctx.tool_manager
        assert tool_manager is not None and tool_manager.ctx is not None
        tool_manager.succeeded_tools.difference_update(self._receipts)
        self._receipts.clear()
        unsettled, self._unsettled = self._unsettled, []
        for completion in unsettled:
            if completion.retry is not None:
                _raise_if_retries_exhausted(tool_manager, completion)
                tool_manager.failed_tools.add(completion.tool_name)
            elif completion.succeeded:
                tool_manager.succeeded_tools.add(completion.tool_name)
