"""Background tools capability that runs selected tools concurrently."""

from __future__ import annotations

import math
import warnings
from collections.abc import Iterator, Sequence
from contextlib import suppress
from contextvars import ContextVar
from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING, Any, Literal

import anyio
import anyio.abc
import anyio.lowlevel
import pydantic_core
from anyio.streams.memory import MemoryObjectReceiveStream, MemoryObjectSendStream
from pydantic import ValidationError

from pydantic_ai._instrumentation import exception_type_name, record_exception, set_error_status
from pydantic_ai.capabilities import (
    AbstractCapability,
    AgentNode,
    CapabilityOrdering,
    NodeResult,
    RawToolArgs,
    SetToolMetadata,
    open_span,
)
from pydantic_ai.durable_exec import BaseDurabilityCapability
from pydantic_ai.exceptions import (
    ApprovalRequired,
    CallDeferred,
    ModelRetry,
    ToolFailed,
    ToolFailedError,
    ToolRetryError,
    UnexpectedModelBehavior,
    UserError,
)
from pydantic_ai.messages import ModelResponse, ToolCallPart, ToolReturn, ToolReturnPart, UserContent
from pydantic_ai.output import PendingModelResponse
from pydantic_ai.tools import (
    AgentDepsT,
    DeferredToolRequests,
    RunContext,
    ToolDefinition,
    ToolSelector,
    matches_tool_selector,
)
from pydantic_ai.toolsets import AbstractToolset, PreparedToolset
from pydantic_ai_harness._background_completion import BackgroundToolResultPart, make_background_result

if TYPE_CHECKING:
    from pydantic_ai._instructions import AgentInstructions
    from pydantic_ai.capabilities import WrapRunHandler, WrapToolExecuteHandler
    from pydantic_ai.run import AgentRunResult
    from pydantic_ai.tool_manager import ToolManager


_INSTRUCTIONS = """\
Some tools reply that a call is running in the background. This means that exact call is pending. \
Do not repeat or poll it. Its result will arrive automatically in a later message. Continue only \
with independent work. If none remains, end your response; the run will resume when the result arrives.\
"""

_RUN_IN_BACKGROUND = 'run_in_background'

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


def _engine_suspending_by_ending_run(ctx: RunContext[Any]) -> str | None:
    """The name of the durable engine running this code, if it suspends a run by ending it, which cancels its tasks."""
    return next(
        (
            capability.engine_name
            for capability in ctx.capabilities.values()
            if isinstance(capability, BaseDurabilityCapability)
            and capability.in_durable_context
            and capability.engine_spec.control_flow_error_types
        ),
        None,
    )


def _instructions(ctx: RunContext[Any]) -> str | None:
    # No call runs in the background in a realtime session or a sequential run; see `_background_mode`.
    return None if ctx.realtime or _runs_tools_sequentially(ctx) else _INSTRUCTIONS


def _position_in_response(ctx: RunContext[Any], call: ToolCallPart) -> int:
    """The call's position among the tool calls of the response being executed, the last one in the history."""
    response = next((message for message in reversed(ctx.messages) if isinstance(message, ModelResponse)), None)
    call_ids = [part.tool_call_id for part in response.tool_calls] if response else []
    # A call the model didn't make, such as one a capability builds and runs itself, sorts after the step's own.
    return call_ids.index(call.tool_call_id) if call.tool_call_id in call_ids else len(call_ids)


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


_Outcome = _Completion | BaseException
"""What a finished background task hands to the run: the completed call, or the error that ends the run."""


_RETRIED_ERRORS = (ToolRetryError, ModelRetry, ValidationError)
"""Errors a background task reports to the model as a failed result that counts toward the tool's `max_retries`."""

_FAILED_ERRORS = (ApprovalRequired, CallDeferred, ToolFailedError, ToolFailed)
"""Errors a background task reports to the model as a failed result that is not retried."""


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


_OutcomeLabel = Literal['success', 'retried', 'failed', 'interrupted', 'error']
"""How a background call ended, recorded as `background_tools.outcome`."""


def _outcome_of_error(error: BaseException) -> _OutcomeLabel:
    """Classify an error raised by a background call for its execution span.

    The names are `ToolReturnPart.outcome`'s, plus `error` for an exception that ends the run.
    """
    if isinstance(error, _RETRIED_ERRORS):
        return 'retried'
    if isinstance(error, _FAILED_ERRORS):
        return 'failed'
    if isinstance(error, anyio.get_cancelled_exc_class()):
        # Also when the tool raised it itself with no cancellation pending, which `_run` treats as ending
        # the run: telling the two apart needs a checkpoint, which would change how the task unwinds.
        return 'interrupted'
    return 'error'


async def _execute_traced(
    ctx: RunContext[Any], call: ToolCallPart, handler: WrapToolExecuteHandler, args: dict[str, Any]
) -> Any:
    """Run a background call under its own span, since its `execute_tool` span ended with the placeholder reply.

    The task starts in whatever span is active at handoff, usually that `execute_tool` span, so this
    span is normally its child; `gen_ai.tool.call.id` links the two either way. `retried`, `failed`
    and `error` mark the span as failed: in the background, `ApprovalRequired` and `CallDeferred`
    cannot defer the call, so they fail it.
    """
    attributes = {'gen_ai.tool.name': call.tool_name, 'gen_ai.tool.call.id': call.tool_call_id}
    with open_span(ctx, f'background_tools execute {call.tool_name}', attributes=attributes) as span:
        try:
            result = await handler(args)
        except BaseException as error:
            outcome = _outcome_of_error(error)
            span.set_attribute('background_tools.outcome', outcome)
            if isinstance(error, (ApprovalRequired, CallDeferred)):
                # `open_span` leaves a deferral unmarked, but here it fails the call. Its message quotes nothing.
                span.set_attribute('error.type', exception_type_name(error))
                record_exception(span, error, include_content=False, escaped=False)
                set_error_status(span, error, include_content=False)
            raise
        span.set_attribute('background_tools.outcome', 'success')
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
    return make_background_result(tool_name, task_id, message, failed=True)


def _format_background_result(tool_name: str, task_id: str, result: Any) -> BackgroundToolResultPart:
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
    return make_background_result(tool_name, task_id, body, metadata=metadata)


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

    id: str | None = 'background_tools'

    @classmethod
    def combine(cls, capabilities: Sequence[AbstractCapability[AgentDepsT]]) -> AbstractCapability[AgentDepsT]:
        """Combine selectors so each matching tool is scheduled exactly once."""
        merged = super().combine(capabilities)
        # Core only groups instances of the same capability class under one id.
        assert isinstance(merged, cls)

        async def matches_any(ctx: RunContext[AgentDepsT], tool_def: ToolDefinition) -> bool:
            for capability in capabilities:
                assert isinstance(capability, cls)
                if await matches_tool_selector(capability.tools, ctx, tool_def):
                    return True
            return False

        return replace(merged, tools=matches_any)

    _task_group: anyio.abc.TaskGroup = field(init=False, repr=False, compare=False)
    """Owns the run's background tasks. `wrap_run` opens it around the run, so no task outlives the run."""
    _live: int = field(default=0, init=False, repr=False)
    """Background tasks that have not handed over their outcome yet."""
    _send: MemoryObjectSendStream[_Outcome] = field(init=False, repr=False, compare=False)
    _outcomes: MemoryObjectReceiveStream[_Outcome] = field(init=False, repr=False, compare=False)
    """Outcomes in completion order; `after_node_run` takes them as they arrive."""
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
    _warned_foreground: bool = field(default=False, init=False, repr=False, compare=False)
    """Whether this run has warned that its tools run in the foreground because it executes them sequentially."""

    def get_instructions(self) -> AgentInstructions[AgentDepsT] | None:
        return _instructions

    def _realtime_uncalled_hooks(self) -> tuple[str, ...]:
        # `before_node_run` and `after_node_run` only settle and deliver background outcomes, and no
        # tool runs in the background in a realtime session (`_background_mode` returns `None` when
        # `ctx.realtime`), so the session needs nothing from them. A private core contract until #7190
        # maps hooks onto sessions.
        # Measured against this class, so a subclass that adds its own hooks still warns.
        return self._realtime_uncalled_hooks_overriding(BackgroundTools)

    async def for_run(self, ctx: RunContext[AgentDepsT]) -> BackgroundTools[AgentDepsT]:
        return replace(self)

    async def _background_mode(
        self, ctx: RunContext[AgentDepsT], tool_def: ToolDefinition
    ) -> Literal['always', 'optional'] | None:
        """Whether `tool_def` always runs in the background, may on request, or cannot in this run."""
        return None if _runs_tools_sequentially(ctx) else await self._selected_mode(ctx, tool_def)

    async def _selected_mode(
        self, ctx: RunContext[AgentDepsT], tool_def: ToolDefinition
    ) -> Literal['always', 'optional'] | None:
        """How `tool_def` is configured to run, whatever the run's parallel execution mode."""
        if ctx.realtime or tool_def.sequential:
            return None
        if await matches_tool_selector(self.tools, ctx, tool_def):
            return 'always'
        if (tool_def.metadata or {}).get('background') == 'optional':
            return 'optional'
        return None

    def get_ordering(self) -> CapabilityOrdering:
        # Outside `SetToolMetadata`, so the tools reach `_prepare_tools` with its metadata.
        return CapabilityOrdering(wraps=[SetToolMetadata])

    def get_wrapper_toolset(self, toolset: AbstractToolset[AgentDepsT]) -> AbstractToolset[AgentDepsT]:
        return PreparedToolset(toolset, self._prepare_tools)

    async def _prepare_tools(
        self, ctx: RunContext[AgentDepsT], tool_defs: list[ToolDefinition]
    ) -> list[ToolDefinition]:
        self._prepared_modes.clear()
        # Core skips a deferred capability's hooks until it is loaded, but not its wrapper toolset.
        if self.defer_loading is True and self.id not in ctx.active_capability_ids:
            return tool_defs
        sequential = _runs_tools_sequentially(ctx)
        prepared: list[ToolDefinition] = []
        foreground: list[str] = []
        for tool_def in tool_defs:
            mode = await self._selected_mode(ctx, tool_def)
            if sequential and mode is not None:
                foreground.append(tool_def.name)
                mode = None
            self._prepared_modes[tool_def.name] = mode
            prepared.append(_with_run_in_background(tool_def) if mode == 'optional' else tool_def)
        background = [name for name, mode in self._prepared_modes.items() if mode is not None]
        if background and (engine := _engine_suspending_by_ending_run(ctx)):
            raise UserError(
                f'`BackgroundTools` cannot run {", ".join(map(repr, background))} in the background under {engine} '
                'with tools running concurrently: suspending the run ends it, which would cancel background tasks '
                "and lose their results. Use the engine's default `parallel_execution_mode='sequential'`, where "
                'background tools run in the foreground.'
            )
        if foreground and not self._warned_foreground:
            self._warned_foreground = True
            warnings.warn(
                f'`BackgroundTools` runs {", ".join(map(repr, foreground))} in the foreground because this run '
                'executes tools sequentially (parallel execution mode `sequential`, which a durable engine such as '
                'AWS Lambda, Absurd or pgtask sets), and does not tell the model about background calls.',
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

    async def wrap_tool_execute(
        self,
        ctx: RunContext[AgentDepsT],
        *,
        call: ToolCallPart,
        tool_def: ToolDefinition,
        args: dict[str, Any],
        handler: WrapToolExecuteHandler,
    ) -> Any:
        mode = await self._prepared_mode(ctx, tool_def)
        # The flag was removed before validation, so it is read from the call as the model sent it.
        if (
            mode is None
            or _dispatched_by_tool(ctx)
            or _backgrounded_call.get() is call
            or (mode == 'optional' and call.args_as_dict().get(_RUN_IN_BACKGROUND) is not True)
        ):
            return await handler(args)

        task_id = call.tool_call_id
        tool_name = call.tool_name
        dispatched = (ctx.run_step, _position_in_response(ctx, call))

        def failure(error: _SignalledError, *, retry: Exception | None = None) -> _Completion:
            result = _format_background_failure(tool_name, task_id, error)
            return _Completion(tool_name, ctx.max_retries, result, dispatched, retry=retry)

        async def _run() -> None:
            outcome: _Outcome
            try:
                # A task the run cancelled before it got to start must not run the tool.
                await anyio.lowlevel.checkpoint_if_cancelled()
                # Set inside the task, so only this call's own handler chain sees it.
                _backgrounded_call.set(call)
                try:
                    result = await _execute_traced(ctx, call, handler, args)
                except ToolRetryError as exc:
                    # Core charged the tool body's `ModelRetry` to the issuing step, whose count the next step may
                    # already have carried over. `_settle` charges it on delivery instead, so it counts exactly once.
                    assert ctx.tool_manager is not None  # Set for every tool call.
                    ctx.tool_manager.failed_tools.discard(tool_name)
                    outcome = failure(exc, retry=exc)
                except (ModelRetry, ValidationError) as exc:
                    # Raised by an execute hook such as `before_tool_execute`. Core counts it outside
                    # `wrap_tool_execute`, so `_settle` does.
                    outcome = failure(exc, retry=exc)
                except _FAILED_ERRORS as exc:
                    outcome = failure(exc)
                except anyio.get_cancelled_exc_class() as exc:
                    # Propagate cancellation delivered by any enclosing scope. If none is pending,
                    # the tool raised this itself and it ends the run like a sequential tool.
                    await anyio.lowlevel.checkpoint_if_cancelled()
                    outcome = exc
                except BaseException as exc:
                    # Unexpected failures, including an exhausted retry budget, end the run as they
                    # would for a sequential tool.
                    outcome = exc
                else:
                    outcome = _Completion(
                        tool_name,
                        ctx.max_retries,
                        _format_background_result(tool_name, task_id, result),
                        dispatched,
                        succeeded=True,
                    )
                self._send.send_nowait(outcome)
            finally:
                self._live -= 1
                # Core counts a successful call when the tool body returns, replacing this reservation.
                ctx.usage.tool_calls -= 1

        ctx.usage.tool_calls += 1
        self._live += 1
        self._receipts.add(tool_name)
        self._task_group.start_soon(_run, name=f'background tool {tool_name} ({task_id})')
        return (
            f"Tool '{tool_name}' is running in background (task {task_id}). This call is pending. "
            'Do not repeat or poll it; its result will arrive automatically. '
            'Continue independent work, or end your response.'
        )

    async def after_node_run(
        self,
        ctx: RunContext[AgentDepsT],
        *,
        node: AgentNode[AgentDepsT],
        result: NodeResult[AgentDepsT],
    ) -> NodeResult[AgentDepsT]:
        from pydantic_graph import End

        if isinstance(result, End) and isinstance(result.data.output, DeferredToolRequests):
            # A pause ends the run without another model request, so no later step would take a result that
            # arrives after it: wait for every live task here, and the end-of-run drain records their results.
            # An error, or a retry past the tool's budget, ends the run at once, so the run's task group cancels
            # the tasks still live.
            arrived = [self._completed_at_pause(ctx, outcome) for outcome in self._arrived()]
            while self._live:
                arrived.append(self._completed_at_pause(ctx, await self._outcomes.receive()))
            # A task sends its outcome before it stops counting as live, so several can still be buffered here.
            arrived.extend(self._completed_at_pause(ctx, outcome) for outcome in self._arrived())
            self._requeue_in_dispatch_order(ctx, arrived)
            # No later node will settle them, so a retry that exhausts its budget ends the run here.
            self._settle(ctx)
            return result

        for outcome in self._arrived():
            self._deliver(ctx, outcome)
        if (
            isinstance(result, End)
            and self._live
            and not ctx.pending_messages
            and not isinstance(result.data.output, PendingModelResponse)
        ):
            # The model is ending the run while tasks are still live: wait for the next outcome, so
            # that the end-of-run drain turns its follow-up into another model request. A run that ends with a
            # `PendingModelResponse` ends once its request is submitted, so `wrap_run` cancels its live tasks.
            self._deliver(ctx, await self._outcomes.receive())
        return result

    async def before_node_run(
        self, ctx: RunContext[AgentDepsT], *, node: AgentNode[AgentDepsT]
    ) -> AgentNode[AgentDepsT]:
        self._settle(ctx)
        # Keep only the results a pause could still take back, so a long run doesn't hold every delivered one.
        still_queued = {message.enqueue_id for message in ctx.pending_messages or ()}
        self._queued = {enqueue_id: c for enqueue_id, c in self._queued.items() if enqueue_id in still_queued}
        return node

    def _deliver(self, ctx: RunContext[AgentDepsT], outcome: _Outcome) -> None:
        if isinstance(outcome, BaseException):
            raise outcome
        self._enqueue(ctx, outcome)
        self._unsettled.append(outcome)

    def _enqueue(self, ctx: RunContext[AgentDepsT], completion: _Completion) -> None:
        enqueue_id = ctx.enqueue(completion.result)
        assert enqueue_id is not None  # Only an empty call queues nothing.
        self._queued[enqueue_id] = completion

    def _completed_at_pause(self, ctx: RunContext[AgentDepsT], outcome: _Outcome) -> _Completion:
        if isinstance(outcome, BaseException):
            raise outcome
        if outcome.retry is not None:
            assert ctx.tool_manager is not None  # Set once the run has started.
            _raise_if_retries_exhausted(ctx.tool_manager, outcome)
        return outcome

    def _requeue_in_dispatch_order(self, ctx: RunContext[AgentDepsT], arrived: list[_Completion]) -> None:
        """Queue the results no request has carried yet in the order their calls were dispatched.

        They arrive in whatever order the tasks finish, but the request recorded at a pause must come out the same
        when a durable engine replays the run.
        """
        taken_back = [completion for enqueue_id, completion in self._queued.items() if ctx.dequeue(enqueue_id)]
        self._queued.clear()
        self._unsettled.extend(arrived)
        for completion in sorted([*taken_back, *arrived], key=lambda completion: completion.dispatched):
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

    def _arrived(self) -> Iterator[_Outcome]:
        """Outcomes that have arrived so far, in completion order."""
        with suppress(anyio.WouldBlock):
            while True:
                yield self._outcomes.receive_nowait()

    async def wrap_run(
        self,
        ctx: RunContext[AgentDepsT],
        *,
        handler: WrapRunHandler,
    ) -> AgentRunResult[Any]:
        self._send, self._outcomes = anyio.create_memory_object_stream[_Outcome](math.inf)
        result: AgentRunResult[Any] | None = None
        with self._send, self._outcomes:
            async with anyio.create_task_group() as self._task_group:
                result = await handler()
                # Tasks still live after `run_stream()`, a `PendingModelResponse` end or an early stop are dropped.
                self._task_group.cancel_scope.cancel()
            # An error from a task that finished after the last node boundary still ends the run.
            errors = [outcome for outcome in self._arrived() if isinstance(outcome, BaseException)]
            if errors:
                raise errors[0]
        # `result` is bound: the group re-raises the run's own exception, and no task cancels the group.
        assert result is not None
        return result
