from __future__ import annotations as _annotations

import asyncio
import dataclasses
import hashlib
import json
from abc import ABC, abstractmethod
from collections import defaultdict, deque
from collections.abc import (
    AsyncGenerator,
    AsyncIterator,
    Callable,
    Iterable,
    Iterator,
    Mapping,
    Sequence,
)
from contextlib import aclosing, nullcontext
from copy import deepcopy
from functools import partial
from itertools import chain
from typing import TYPE_CHECKING, Any, Generic, Literal, assert_never, cast

from typing_extensions import TypeVar

from pydantic_ai._instrumentation import record_denied_tool_call
from pydantic_ai._run_context import EventStreamBuffer
from pydantic_ai._utils import cancel_and_drain
from pydantic_ai.tool_manager import ParallelExecutionMode, ToolManager, ValidatedToolCall
from pydantic_graph import GraphRunContext
from pydantic_graph.basenode import NodeRunEndT

from . import _output, exceptions, messages as _messages, result
from ._cancel import claim_run_work_task
from ._deferred import GATE_NAMESPACE_KEY, GATE_TOOL_KEY, GATED_INVOCATION_KEY, jsonable_validated_args
from ._deferred_capabilities import LoadCapabilityCallPart
from ._enqueue import run_queue, within_ceiling
from ._tool_status import (
    DEFERRED_CALL_FINAL_ALREADY_PROCESSED,
    FINAL_RESULT_PROCESSED,
    OUTPUT_EXECUTION_FAILED,
    OUTPUT_NOT_FINAL_RESULT,
    OUTPUT_SKIPPED_FINAL_ALREADY_PROCESSED,
    OUTPUT_VALIDATION_FAILED,
    RETRY_WINS,
    TOOL_SKIPPED_FINAL_ALREADY_PROCESSED,
    pending_output_refusal,
)
from ._usage_reservations import ToolCallReservation, reserved_tool_calls, reserves
from .exceptions import ToolFailedError, ToolRetryError
from .tools import (
    DeferredToolRequests,
    DeferredToolResult,
    DeferredToolResults,
    ToolApproved,
    ToolDefinitionKind,
    ToolDenied,
)
from .toolsets._definition_gate import gate_group_of, project_gated_call

if TYPE_CHECKING:
    from ._agent_graph import GraphAgentDeps, GraphAgentState
    from ._run_context import RunContext
    from .toolsets.abstract import ToolsetTool

DepsT = TypeVar('DepsT')
TaskResultT = TypeVar('TaskResultT')


async def _iter_completed_or_buffered(
    tasks: Sequence[asyncio.Task[TaskResultT]],
    event_stream_buffer: list[_messages.AgentStreamEvent],
) -> AsyncGenerator[_messages.AgentStreamEvent | asyncio.Task[TaskResultT], None]:
    """Yield tasks as they complete, interleaving run events buffered while waiting.

    Tasks that complete in the same wakeup are yielded in their order in `tasks`, not in the
    iteration order of `asyncio.wait`'s `done` set, which follows task identity and differs between
    runs. A durable runtime replaying the run then sees the same order the recording run saw.

    Buffered events (e.g. `ctx.emit` from a running tool) are yielded as soon as they land,
    so stream consumers see a progress event while the emitting tool is still running instead of
    at the tool's completion. Events buffered before a task completion is yielded come first, so
    an event emitted inside a tool body always precedes that tool's result event.

    A buffer that can't signal appends (a plain list revived from graph-state persistence) degrades
    to plain completion-order waiting, with buffered events surfacing at stream position instead.
    """
    pending = set(tasks)
    if not isinstance(event_stream_buffer, EventStreamBuffer):
        while pending:
            done, pending = await asyncio.wait(pending, return_when=asyncio.FIRST_COMPLETED)
            for task in sorted(done, key=tasks.index):
                yield task
        return

    waiters = event_stream_buffer.waiters
    signal = asyncio.Event()  # noqa: TID251  (raced with asyncio tasks in `asyncio.wait`)
    waiters.append(signal)
    try:
        while pending:
            while event_stream_buffer:
                yield event_stream_buffer.pop(0)
            # Clearing after the drain rather than before it can't lose a wake-up: `emit` is async,
            # so appends land on this event loop, and no `await` separates the empty-buffer check
            # from the clear. An event appended while an earlier one is being yielded above is seen
            # by the next iteration of that same loop.
            signal.clear()
            # Typed `Task[Any]` so the mixed `asyncio.wait` set unifies with the task set; the
            # sentinel is discarded from both result sets before tasks are yielded.
            signal_wait: asyncio.Task[Any] = asyncio.ensure_future(signal.wait())
            try:
                done, pending = await asyncio.wait({*pending, signal_wait}, return_when=asyncio.FIRST_COMPLETED)
            finally:
                signal_wait.cancel()
            done.discard(signal_wait)
            pending.discard(signal_wait)
            while event_stream_buffer:
                yield event_stream_buffer.pop(0)
            for task in sorted(done, key=tasks.index):
                yield task
    finally:
        waiters.remove(signal)


async def _iter_buffered_once_waiting(
    task: asyncio.Task[TaskResultT],
    event_stream_buffer: list[_messages.AgentStreamEvent],
) -> AsyncGenerator[_messages.AgentStreamEvent, None]:
    """Yield nothing until `task` announces a wait, then yield the run's buffered events as they land.

    Used for the deferred tool call handler chain. A chain that finishes without a wait leaves the buffer
    for the caller to drain after it, as when the chain was simply awaited, so the order of events is
    unchanged for runs that never wait. Once a `DeferredToolCallsWaitStartEvent` lands in the buffer, what
    was buffered before it is yielded first and the rest follows live, so stream consumers see the wait
    while the run is suspended in it.

    A buffer that can't signal appends degrades to not yielding anything until `task` finishes.
    """
    if not isinstance(event_stream_buffer, EventStreamBuffer):
        await asyncio.wait({task})  # workflow-nondeterminism-ok: waits on one task, so no completion order exists
        return
    waiters = event_stream_buffer.waiters
    signal = asyncio.Event()  # noqa: TID251  (raced with an asyncio task in `asyncio.wait`)
    waiters.append(signal)
    try:
        while not task.done() and not any(
            isinstance(event, _messages.DeferredToolCallsWaitStartEvent) for event in event_stream_buffer
        ):
            signal.clear()
            signal_wait: asyncio.Task[Any] = asyncio.ensure_future(signal.wait())
            try:
                await asyncio.wait(  # workflow-nondeterminism-ok: discards `done` and checks task and buffer state
                    {task, signal_wait},
                    return_when=asyncio.FIRST_COMPLETED,
                )
            finally:
                signal_wait.cancel()
    finally:
        waiters.remove(signal)
    if task.done():
        return
    async with aclosing(_iter_completed_or_buffered([task], event_stream_buffer)) as items:
        async for item in items:
            if not isinstance(item, asyncio.Task):
                yield item


def cancelled_sub_agent_return(
    call: _messages.ToolCallPart, error: exceptions.RunCancelled
) -> _messages.ToolReturnPart:
    """The failed return that isolates a sub-agent's self-cancellation from the calling run.

    A sub-agent run awaited inside a tool cancelled *itself* (`cancel()` on its own context).
    `cancel()` cancels the run it belongs to, not the caller — and a `RunCancelled` seen inside a
    tool body is always a nested run's, since the calling run's own cancellation arrives as
    `CancelledError` and only becomes `RunCancelled` at the run's outer edge. So the caller isolates
    it: a failed tool return its model can react to, rather than tearing the whole run (or realtime
    session) down. A delegate tool that *wants* the caller cancelled too can catch `RunCancelled`
    and call `ctx.cancel()` itself; whole-tree cancellation is spelled with a shared
    `CancellationToken`. Shared by the graph path (`_call_tool`) and
    `realtime._session._unsettled_call_return` so the two can't drift. See
    https://github.com/pydantic/pydantic-ai/issues/7199.
    """
    return _messages.ToolReturnPart(
        tool_name=call.tool_name,
        content=f'The sub-agent run was cancelled: {error}',
        tool_call_id=call.tool_call_id,
        tool_kind=call.tool_kind,
        ui_visibility=call.ui_visibility,
        outcome='failed',
    )


def _user_content_items(content: str | Sequence[_messages.UserContent]) -> list[_messages.UserContent]:
    return [content] if isinstance(content, str) else list(content)


@dataclasses.dataclass(frozen=True, kw_only=True)
class NestedCallSegment:
    """One nested call's extra content, before any hook edits or model-facing grouping."""

    capability_id: str | None
    content: str | Sequence[_messages.UserContent]
    """The called tool's `ToolReturn.content`."""

    outer_capability_ids: tuple[str | None, ...] = ()
    """The run ids of the capabilities the content passed through after `capability_id`'s, innermost first.

    Such as the called tool's, when the content is what a deferred-call handler supplied for the tool's call.
    """


class NestedCallContent(list[_messages.UserContent]):
    """The `ToolReturn.content` of the tools a tool called, keeping the capability each of those tools came from.

    A tool that runs other tools, such as a sandbox's `run_code`, returns this as its own `ToolReturn.content`. Each
    tool's content then reaches the model held to its own capability's authority, as it would if the model had called
    that tool, and then to the calling tool's.

    The capabilities travel on this object only. Content that replaces it, such as `list(content)` or a hook's
    `replace(result, content=[...])`, is held to the calling tool's capability alone. Content edited in place is held to
    every capability that contributed to it. Equality compares the items, not their capabilities.
    """

    segments: tuple[NestedCallSegment, ...]
    """Each called tool's content in dispatch order, as it was before any in-place edit of the items."""

    def __init__(self, segments: Sequence[NestedCallSegment]) -> None:
        self.segments = tuple(segments)
        super().__init__(chain.from_iterable(_user_content_items(segment.content) for segment in self.segments))

    def matches_segments(self) -> bool:
        """Whether the items are still the segments' content, rather than edited in place, such as by a hook."""
        return self == NestedCallContent(self.segments)

    def owned_segments(self) -> Iterator[tuple[tuple[str | None, ...], str | Sequence[_messages.UserContent]]]:
        """Each called tool's content, after the run id of the capability that contributed the tool, if any.

        Content edited in place is one segment, after the run id of every capability that contributed to it, in the
        order the content came, so the edit is held to each of them. Only a capability at `'none'` frames the content
        as data, so the note on the result names the first of them at `'none'`.
        """
        if not self.matches_segments():
            contributors = dict.fromkeys(
                capability_id
                for segment in self.segments
                for capability_id in (segment.capability_id, *segment.outer_capability_ids)
                if capability_id is not None
            )
            yield tuple(contributors), list(self)
            return
        for segment in self.segments:
            yield (segment.capability_id, *segment.outer_capability_ids), segment.content


def tool_user_parts(
    tool_manager: ToolManager[Any], call: _messages.ToolCallPart, content: str | Sequence[_messages.UserContent]
) -> list[_messages.ModelRequestPart]:
    """The user-channel parts for a tool's `ToolReturn.content`, held to its owning capability's authority.

    A tool a capability contributes speaks with no more authority than the capability, as what it enqueues does: at
    `'none'`, its content is data naming the capability. Content a tool gathered from the tools it called keeps
    each one's capability, so it's held to that capability's authority first, and then to this tool's.
    """
    tool_def = tool_manager.get_tool_def(call.tool_name)
    capability_id = None if tool_def is None else tool_def.capability_id
    if not isinstance(content, NestedCallContent):
        return [_within_capability_ceiling(tool_manager, _messages.UserPromptPart(content=content), capability_id)]
    parts: list[_messages.ModelRequestPart] = []
    for run in _nested_content_runs(tool_manager, content):
        if isinstance(run, list):
            joined = list(chain.from_iterable(_user_content_items(each) for each in run))
            run = _messages.UserPromptPart(content=joined)
        parts.append(_within_capability_ceiling(tool_manager, run, capability_id))
    return parts


def _nested_content_runs(
    tool_manager: ToolManager[Any], content: NestedCallContent
) -> list[_messages.ModelRequestPart | list[str | Sequence[_messages.UserContent]]]:
    """Each called tool's content held to the capabilities it passed through, with neighbouring user text grouped."""
    runs: list[_messages.ModelRequestPart | list[str | Sequence[_messages.UserContent]]] = []
    for capability_ids, nested_content in content.owned_segments():
        part = _messages.UserPromptPart(content=nested_content)
        lowered: _messages.ModelRequestPart = part
        for nested_capability_id in capability_ids:
            lowered = _within_capability_ceiling(tool_manager, lowered, nested_capability_id)
        if lowered is not part:
            runs.append(lowered)
        elif runs and isinstance(unchanged := runs[-1], list):
            unchanged.append(nested_content)
        else:
            runs.append([nested_content])
    return runs


def _within_capability_ceiling(
    tool_manager: ToolManager[Any], part: _messages.ModelRequestPart, capability_id: str | None
) -> _messages.ModelRequestPart:
    """`part` as the run's capability `capability_id` may send it, or as it is when no capability owns it."""
    run_ctx = tool_manager.ctx
    owner = None if capability_id is None or run_ctx is None else run_ctx.capabilities.get(capability_id)
    if owner is None or capability_id is None:
        return part
    return within_ceiling(part, capability_id, owner._effective_authority)  # pyright: ignore[reportPrivateUsage]


def build_tool_return_part(
    tool_result: Any,
    *,
    call: _messages.ToolCallPart,
    tool_kind: _messages.ToolPartKind | None,
) -> tuple[_messages.ToolReturnPart, str | Sequence[_messages.UserContent] | None, Sequence[str] | None, Sequence[str]]:
    """Translate a settled function-tool result into normalized history, optional user content, and tool reveals.

    The third element is the validated [`ToolReturn.tools`][pydantic_ai.messages.ToolReturn.tools] request;
    the caller decides how (or whether) those tools can be revealed on its surface. The fourth is the subset of
    those names the return already marked `'private'` (`ToolReturn._private_tools`), for the caller's stamp.
    """
    if isinstance(tool_result, ToolDenied):
        return (
            _messages.ToolReturnPart(
                tool_name=call.tool_name,
                content=tool_result.message,
                tool_call_id=call.tool_call_id,
                tool_kind=tool_kind,
                ui_visibility=call.ui_visibility,
                outcome='denied',
            ),
            None,
            None,
            [],
        )

    if isinstance(tool_result, _messages.ToolReturn):
        tool_return = cast(_messages.ToolReturn[Any], tool_result)
    elif isinstance(tool_result, list) and any(
        isinstance(item, _messages.ToolReturn) for item in cast(list[Any], tool_result)
    ):
        raise exceptions.UserError(
            f'The return value of tool {call.tool_name!r} contains invalid nested `ToolReturn` objects. '
            f'`ToolReturn` should be used directly.'
        )
    else:
        tool_return = _messages.ToolReturn[Any](return_value=cast(Any, tool_result))

    tools = tool_return.tools
    if tools is not None and (
        isinstance(tools, str) or not isinstance(tools, Sequence) or any(not isinstance(name, str) for name in tools)
    ):
        raise exceptions.UserError(
            '`ToolReturn.tools` must be a list of tool names; pass a list of strings instead of a bare '
            'string, non-sequence value, or non-string elements.'
        )

    return_part = _messages.ToolReturnPart(
        tool_name=call.tool_name,
        tool_call_id=call.tool_call_id,
        content=tool_return.return_value,
        metadata=tool_return.metadata,
        tool_kind=tool_kind,
        ui_visibility=call.ui_visibility,
    )
    return (
        _messages.ToolReturnPart.narrow_type(return_part),
        tool_return.content or None,
        tools,
        tool_return._private_tools,  # pyright: ignore[reportPrivateUsage]
    )


_DeferredBucket = Literal['external', 'question', 'unapproved']
"""Where a deferred call is collected: `'unapproved'` for approvals, and for calls, by their kind."""

_DEFERRED_BUCKETS: tuple[_DeferredBucket, ...] = ('unapproved', 'external', 'question')


def _deferred_tool_requests(
    deferred_calls: dict[_DeferredBucket, list[_messages.ToolCallPart]],
    deferred_metadata: dict[str, dict[str, Any]],
    deferred_validated_args: dict[str, dict[str, Any]],
    *,
    order: Sequence[_messages.ToolCallPart],
) -> DeferredToolRequests:
    """Build the `DeferredToolRequests` for collected deferred calls, recording which calls are questions.

    Questions are collected apart from external calls, so they are put back in `order`, the order the model made them.
    """
    calls = deferred_calls['external']
    if questions := deferred_calls['question']:
        positions = {call.tool_call_id: index for index, call in enumerate(order)}
        calls = sorted([*calls, *questions], key=lambda call: positions[call.tool_call_id])
    return DeferredToolRequests(
        calls=calls,
        approvals=deferred_calls['unapproved'],
        metadata=deferred_metadata,
        validated_args=deferred_validated_args,
        _kinds={call.tool_call_id: 'question' for call in questions},
    )


def _with_deferred_tool_requests(
    pending: DeferredToolRequests | None,
    new: DeferredToolRequests,
    *,
    order: Sequence[_messages.ToolCallPart] | None = None,
) -> DeferredToolRequests:
    """`pending` with the calls in `new` added to it, or `new` when nothing else is pending.

    With `order`, the merged calls and approvals are put in that order, the order the model made them.
    """
    if pending is None:
        return new
    pending.calls.extend(new.calls)
    pending.approvals.extend(new.approvals)
    if order is not None:
        positions = {call.tool_call_id: index for index, call in enumerate(order)}
        pending.calls.sort(key=lambda call: positions[call.tool_call_id])
        pending.approvals.sort(key=lambda call: positions[call.tool_call_id])
    pending.metadata.update(new.metadata)
    pending.validated_args.update(new.validated_args)
    pending._kinds.update(new._kinds)  # pyright: ignore[reportPrivateUsage]
    return pending


def _duplicate_tool_call_ids(calls: Sequence[_messages.ToolCallPart]) -> list[str]:
    """Return duplicate `tool_call_id` values, in the order each ID is first encountered as a duplicate."""
    seen: set[str] = set()
    duplicates: list[str] = []
    for call in calls:
        if call.tool_call_id in seen and call.tool_call_id not in duplicates:
            duplicates.append(call.tool_call_id)
        seen.add(call.tool_call_id)
    return duplicates


def _emit_output_tool_events(
    call: _messages.ToolCallPart,
    part: _messages.ToolReturnPart,
    *,
    args_valid: bool | None = None,
) -> Iterator[_messages.HandleResponseEvent]:
    """Yield `OutputToolCallEvent` and `OutputToolResultEvent` for an output tool call."""
    yield _messages.OutputToolCallEvent(call, args_valid=args_valid)
    yield _messages.OutputToolResultEvent(part)


def tool_bound_retry_part(error: ToolRetryError) -> _messages.ToolReturnPart:
    """The part carried by a `ToolRetryError` raised against a tool call.

    Every retry raised while handling a call is built from that call, so it is never the tool-less
    `RetryFeedbackPart` that `ToolRetryError` also carries for output that had no call to answer.
    """
    part = error.tool_retry
    assert isinstance(part, _messages.ToolReturnPart)
    return part


def output_tool_retries_exceeded(
    error: exceptions.UnexpectedModelBehavior, tool_name: str, max_retries: int
) -> exceptions.UnexpectedModelBehavior:
    """The error an output tool call ends the run with once the tool manager refuses to retry it.

    The tool manager counts an output tool's retries like any other tool's, so it reports them as
    `ToolRetriesExceeded`; to the caller they are output retries, so it becomes `OutputRetriesExceeded`.
    Any other `UnexpectedModelBehavior` isn't a retry limit and stays a plain one. Both keep the message
    output-tool exhaustion has always had.
    """
    if isinstance(error, exceptions.ToolRetriesExceeded):
        # The message and the field take the count from the same place.
        wrapped = exceptions.OutputRetriesExceeded(
            f'Exceeded maximum output retries ({error.max_retries})',
            tool_name=tool_name,
            max_retries=error.max_retries,
            last_cause=error.last_cause,
        )
    else:
        wrapped = exceptions.UnexpectedModelBehavior(f'Exceeded maximum output retries ({max_retries})')
    wrapped.__cause__ = error.__cause__ or error
    return wrapped


@dataclasses.dataclass(frozen=True)
class PendingOutput:
    """What an output can't be used without: `'drain'` work still running, or content queued for the model."""

    work: int
    queued: bool
    refused_for: frozenset[str] | None
    """The pending work's IDs when nothing was queued, for the registry's hold (`InFlightRegistry._record_refusal`)."""

    def refusal(self, tool_name: str | None) -> str:
        return pending_output_refusal(self.work, queued=self.queued, tool_name=tool_name)


async def pending_output(deps: GraphAgentDeps[Any, Any], run_context: RunContext[Any]) -> PendingOutput | None:
    """What an output made now would be made without, if anything, so it isn't used, under every `end_strategy`.

    `None` when nothing is pending, or when a durable engine that recorded this run accepting the output replays it
    that way. Otherwise the queued content is released to reach the model with the next request, `'when_idle'`
    content too, since the run would otherwise have ended here.
    """
    draining = deps.in_flight._draining()  # pyright: ignore[reportPrivateUsage]
    queue = run_queue(run_context)
    if not draining and not queue:
        return None
    if not await deps.root_capability._refuses_output_while_pending(run_context):  # pyright: ignore[reportPrivateUsage]
        return None
    queued = bool(queue)
    queue.release_when_idle()
    return PendingOutput(len(draining), queued, None if queued else frozenset(work.id for work in draining))


@dataclasses.dataclass
class _OutputCallResult(Generic[NodeRunEndT]):
    """Result of validating and executing one output tool call.

    Exactly one of `final_result` (success), `retry_part` (validation/execution retry),
    or `raise_exc` (max retries exceeded — re-raised by the caller only if no other output
    produced a valid result) is set. `args_valid` carries the validation outcome for event
    emission and to distinguish validation failures from execution failures.
    """

    call: _messages.ToolCallPart
    args_valid: bool | None = None
    final_result: result.FinalResult[NodeRunEndT] | None = None
    retry_part: _messages.ToolReturnPart | None = None
    raise_exc: BaseException | None = None


_FunctionCallParts = list[_messages.ToolReturnPart | _messages.ToolAvailabilityDeltaPart]

_FunctionCallResult = tuple[_FunctionCallParts, str | Sequence[_messages.UserContent] | None]
"""A settled function call: its history parts, the return part first, and its optional user content."""

# The payload `_ExhaustiveProcessor._run_call` returns for each tool index: an output result, a settled
# function-tool return (parts + optional user content), or a deferral signal.
_ToolCallPayload = (
    _OutputCallResult[NodeRunEndT] | _FunctionCallResult | exceptions.CallDeferred | exceptions.ApprovalRequired
)


@dataclasses.dataclass
class _CallResults:
    """What a batch of tool calls has produced so far, by each call's index in the batch.

    It holds no task, so a failed call's traceback, which keeps the frames that hold this, keeps no task through it.
    """

    function_parts: dict[int, _FunctionCallParts] = dataclasses.field(default_factory=dict[int, _FunctionCallParts])
    user_parts: dict[int, list[_messages.ModelRequestPart]] = dataclasses.field(
        default_factory=dict[int, list[_messages.ModelRequestPart]]
    )
    deferrals: dict[int, tuple[_DeferredBucket, dict[str, object] | None]] = dataclasses.field(
        default_factory=dict[int, tuple[_DeferredBucket, dict[str, object] | None]]
    )
    """Where each deferred call is collected, and the metadata it was deferred with."""
    reveals_pruned: bool = False
    """Whether `_prune_duplicate_tool_reveals`, which must run once, has run on `function_parts`."""

    def unsettled(self, indices: Sequence[int]) -> list[int]:
        """The calls in `indices` that have neither a return nor a deferral yet."""
        return [index for index in indices if index not in self.function_parts and index not in self.deferrals]


@dataclasses.dataclass
class _ExhaustiveResults(_CallResults, Generic[NodeRunEndT]):
    """The results of a step under `'exhaustive'`, where output and function calls run together."""

    output_results: dict[int, _OutputCallResult[NodeRunEndT]] = dataclasses.field(
        default_factory=dict[int, _OutputCallResult[NodeRunEndT]]
    )
    function_events: dict[int, _messages.FunctionToolResultEvent] = dataclasses.field(
        default_factory=dict[int, _messages.FunctionToolResultEvent]
    )
    """Under `parallel_ordered_events`, the function-tool result events held back to yield in emission order."""


def _reject_unloaded_capability_reveals(
    tools: Sequence[str], tool_manager: ToolManager[Any], *, activating_capability_id: str | None = None
) -> None:
    """Reject `ToolReturn.tools` names owned by a capability that hasn't been loaded.

    A capability-owned tool must be revealed by loading its capability: `load_capability`
    activates the whole bundle — instructions, hooks, model settings — while a bare name
    reveal would surface the tool with its capability's hooks skipped. `load_capability` passes for
    the capability it is *activating* — named by `activating_capability_id`, so it stays subject to
    the same rule for every other capability's tools and cannot smuggle one through. That is what
    lets the loader stop marking the capability loaded mid-step to get past a guard aimed at user
    tools.

    Gated on *availability*, not loadedness: an always-on capability is never
    `load_capability`-ed, so testing `loaded_capability_ids` rejected its own search-gated tool
    with an error naming a load the developer cannot perform.
    """
    run_ctx = tool_manager.ctx
    for name in tools:
        toolset_tool = (tool_manager.tools or {}).get(name)
        if (
            toolset_tool is not None
            and (capability_id := toolset_tool.tool_def.capability_id) is not None
            and run_ctx is not None
            and capability_id != activating_capability_id
            and capability_id not in run_ctx.active_capability_ids
        ):
            raise exceptions.UserError(
                f'`ToolReturn.tools` cannot reveal {name!r}: it belongs to capability '
                f'{capability_id!r}, which must be loaded with `load_capability` so its '
                'instructions and hooks activate with it.'
            )


def _prune_duplicate_tool_reveals(
    parts_by_index: dict[int, _FunctionCallParts], discovered_tool_names: set[str], removed_tool_names: set[str]
) -> None:
    """Keep only the first emitted-history reveal of each tool name across a step's tool calls.

    Tool calls execute concurrently and author their availability deltas at completion time, so
    deduplicating there would tie the emitted history to task scheduling: parallel siblings that
    reveal the same name would race for the delta. Prune at assembly instead, in model call
    (index) order — the first call to name a tool in history owns its reveal, later duplicates
    are dropped, and already-discovered names from earlier steps are removed the same way.
    `discovered_tool_names` is updated here so the durable set always matches the emitted deltas
    deterministically. A tool a capability's unload recorded as removed isn't already discovered: a reveal of it, from
    the capability's reload, is recorded again, and `removed_tool_names` (which this updates) forgets it. Must run
    exactly once per executor pass: it is not idempotent (a second pass would see every name as already discovered
    and drop the deltas it just kept).
    """
    for index in sorted(parts_by_index):
        parts = parts_by_index[index]
        for i, part in enumerate(parts):
            if not isinstance(part, _messages.ToolAvailabilityDeltaPart):
                continue
            newly_discovered = [
                name for name in part.tools_added if name not in discovered_tool_names or name in removed_tool_names
            ]
            discovered_tool_names.update(newly_discovered)
            removed_tool_names.difference_update(newly_discovered)
            if not newly_discovered:
                del parts[i]
            elif newly_discovered != part.tools_added:
                parts[i] = dataclasses.replace(
                    part,
                    tools_added=newly_discovered,
                    _private_tools=[name for name in part._private_tools if name in newly_discovered],  # pyright: ignore[reportPrivateUsage]
                )
            break


def _segment_by_barriers(indices: list[int], *, is_barrier: Callable[[int], bool]) -> list[list[int]]:
    """Split `indices` into execution segments around barrier tools.

    Each barrier index becomes a single-element segment; consecutive non-barrier indices form a
    parallel segment. Segments run in order, so a barrier completes before later tools start and
    starts only after earlier tools finish.
    """
    segments: list[list[int]] = []
    current: list[int] = []
    for i in indices:
        if is_barrier(i):
            if current:
                segments.append(current)
                current = []
            segments.append([i])
        else:
            current.append(i)
    if current:
        segments.append(current)
    return segments


def _cancel_message(error: BaseException) -> object:
    """The message of a cancellation, to pass on to the tasks it tears down; `None` for any other error."""
    return error.args[0] if isinstance(error, asyncio.CancelledError) and len(error.args) != 0 else None


def _tool_availability_events(parts: _FunctionCallParts) -> list[_messages.AgentStreamEvent]:
    """The event for each tool reveal among a settled call's parts."""
    return [
        _messages.ToolAvailabilityDeltaEvent(part=part)
        for part in parts
        if isinstance(part, _messages.ToolAvailabilityDeltaPart)
    ]


def _function_result_event(result: _FunctionCallResult) -> _messages.FunctionToolResultEvent:
    """The result event of a settled function call."""
    tool_parts, tool_user_content = result
    tool_part = tool_parts[0]
    assert isinstance(tool_part, _messages.ToolReturnPart)
    return _messages.FunctionToolResultEvent(tool_part, content=tool_user_content)


def last_response_index(history: Sequence[_messages.ModelMessage]) -> int | None:
    """The index of the last `ModelResponse` in `history`, or `None` if it has none."""
    return next((i for i in range(len(history) - 1, -1, -1) if isinstance(history[i], _messages.ModelResponse)), None)


async def process_tool_calls(
    tool_manager: ToolManager[DepsT],
    *,
    tool_calls: list[_messages.ToolCallPart],
    tool_call_results: dict[str, DeferredToolResult | Literal['skip']] | None,
    tool_call_metadata: dict[str, dict[str, Any]] | None,
    tool_call_answered_by: dict[str, str] | None,
    final_result: result.FinalResult[NodeRunEndT] | None,
    ctx: GraphRunContext[GraphAgentState, GraphAgentDeps[DepsT, NodeRunEndT]],
    output_parts: list[_messages.ModelRequestPart],
    output_final_result: deque[result.FinalResult[NodeRunEndT]] | None = None,
) -> AsyncGenerator[_messages.AgentStreamEvent, None]:
    """Process a model response's tool calls, honoring the `end_strategy`.

    Output and function tools are classified by kind and executed per strategy:

    - `'early'`: output tools run sequentially in emission order and stop at the first
      success; function tools run **only if every output tool failed** (so the model can
      correct on the next round). Once an output succeeds, all function tools are stubbed
      as not executed.
    - `'graceful'` (default): tools run in the order the model emitted them — function
      tools that precede an output tool complete before it runs. Output tools run
      sequentially and stop at the first success; subsequent output tools are skipped
      (their side effects don't run). Function tools run in parallel within each segment.
    - `'exhaustive'`: every tool runs in parallel; the first valid output by emission order
      becomes the final result while the rest still execute. Only `sequential=True` tools
      (function or, via `ToolOutput(sequential=True)`, output) act as barriers.

    A `sequential=True` tool is a barrier: tools emitted before it complete first, it runs
    alone, and tools emitted after it start only once it finishes. The run-scoped
    `parallel_execution_mode('sequential')` turns every tool into its own barrier.

    Under `'graceful'`/`'exhaustive'`, the **retry-wins** invariant applies: if any
    function/unknown tool asks for a retry, `final_result` is suppressed so the
    model addresses the retries on the next round. Output-tool retries don't trigger this
    ("first valid output wins"). Retry-wins doesn't apply when `final_result` was passed in
    by `Agent.run_stream` (the streamed output is already committed) or under `'early'`
    (function tools never run alongside a successful output).

    Under every strategy, a final output tool result is then refused while `'drain'` work runs or content is
    queued for the model (`_refuse_output_while_pending`).

    Deferred tools (`external`, `unapproved`) without supplied results are collected during
    the walk and resolved as a single batch at the end of the step.

    Because async iterators can't have return values, we use `output_parts` and
    `output_final_result` as output arguments.
    """
    if output_final_result is None:
        output_final_result = deque(maxlen=1)
    end_strategy = ctx.deps.end_strategy
    if end_strategy == 'exhaustive':
        processor_class: type[_ToolCallProcessor[DepsT, NodeRunEndT]] = _ExhaustiveProcessor
    elif end_strategy == 'early':
        processor_class = _EarlyProcessor
    elif end_strategy == 'graceful':
        processor_class = _GracefulProcessor
    else:
        assert_never(end_strategy)
    processor = processor_class(
        tool_manager=tool_manager,
        tool_calls=tool_calls,
        tool_call_results=tool_call_results,
        tool_call_metadata=tool_call_metadata,
        tool_call_answered_by=dict(tool_call_answered_by or {}),
        ctx=ctx,
        output_parts=output_parts,
        final_result=final_result,
    )
    async with aclosing(processor.run()) as events:
        async for event in events:
            yield event
    if processor.final_result:
        output_final_result.append(processor.final_result)


def _record_supplied_denials(
    tool_manager: ToolManager[DepsT],
    tool_calls: list[_messages.ToolCallPart],
    tool_call_results: dict[str, DeferredToolResult],
) -> None:
    """Record the denial of every call in a batch that its supplied result denies.

    The results supplied with the batch — on resume, or from an inline
    `HandleDeferredToolCalls` handler — are the decisions for these calls, and they
    are applied before any call in the batch runs. Record each denial now: a denied
    call never executes, so nothing later would record it, and recording after the
    batch would let a sibling's failure drop the event and would timestamp it only
    once the other calls had finished.
    """
    run_ctx = tool_manager.ctx
    assert run_ctx is not None  # A step's tool manager is always bound to the run.
    for call in tool_calls:
        if isinstance(tool_call_results.get(call.tool_call_id), ToolDenied):
            record_denied_tool_call(run_ctx, call)


@dataclasses.dataclass
class _ToolCallProcessor(Generic[DepsT, NodeRunEndT], ABC):
    """Executes one model response's tool calls for a single step, honoring the `end_strategy`.

    Holds the step's inputs plus the mutable result state (`final_result`, `retry_wins_triggered`)
    that the per-strategy methods build up. `output_parts` is appended to in place so partially
    completed work survives an exception (partial capture in `CallToolsNode._handle_tool_calls`).

    Each `end_strategy` is a concrete subclass (`_EarlyProcessor`, `_GracefulProcessor`,
    `_ExhaustiveProcessor`) that implements `_run_strategy`; everything else (classification,
    output/function-tool execution, retry-wins, deferred resolution) is shared here.
    """

    tool_manager: ToolManager[DepsT]
    tool_calls: list[_messages.ToolCallPart]
    tool_call_results: dict[str, DeferredToolResult | Literal['skip']] | None
    tool_call_metadata: dict[str, dict[str, Any]] | None
    ctx: GraphRunContext[GraphAgentState, GraphAgentDeps[DepsT, NodeRunEndT]]
    output_parts: list[_messages.ModelRequestPart]
    final_result: result.FinalResult[NodeRunEndT] | None
    tool_call_answered_by: dict[str, str] = dataclasses.field(default_factory=dict[str, str])
    """Who answered each deferred call, keyed by `tool_call_id`, recorded on its `ToolReturnPart.answered_by`."""

    # Derived from the inputs in `__post_init__`.
    call_kinds: list[ToolDefinitionKind | Literal['unknown']] = dataclasses.field(init=False)
    tool_calls_by_kind: dict[ToolDefinitionKind | Literal['unknown'], list[_messages.ToolCallPart]] = dataclasses.field(
        init=False
    )
    calls_to_run_results: dict[str, DeferredToolResult] = dataclasses.field(init=False)
    executable_function_kinds: tuple[ToolDefinitionKind | Literal['unknown'], ...] = dataclasses.field(init=False)
    function_indices: list[int] = dataclasses.field(init=False)
    output_indices: list[int] = dataclasses.field(init=False)
    schema: _output.OutputSchema[NodeRunEndT] = dataclasses.field(init=False)

    # Mutable state built up during execution.
    #
    # `final_result_was_set_externally`: when `final_result` is passed in pre-set (e.g. from
    # `Agent.run_stream`), the streamed output is already committed and retry-wins can't revoke it.
    # `retry_wins_triggered`: set when a function/unknown tool asks for a retry.
    # `output_retries_increment`: accumulates output-retry-budget increments to apply once execution
    # settles, so parallel output tasks don't race the counter.
    # `winning_output_part`: a direct reference to the winning output's 'Final result processed.'
    # status part, so retry-wins can replace it in `output_parts` by index without scanning/string-matching.
    final_result_was_set_externally: bool = dataclasses.field(init=False)
    retry_wins_triggered: bool = dataclasses.field(default=False, init=False)
    output_retries_increment: int = dataclasses.field(default=0, init=False)
    # `last_counted_output_retry`: the tool name and cause of the most recent counted output
    # failure, for the `OutputRetriesExceeded` the shared budget raises on commit.
    last_counted_output_retry: tuple[str, _messages.ToolRetryCause] | None = dataclasses.field(default=None, init=False)
    # `counted_output_retry_checked`: a counted output failure since the last commit is subject to the
    # shared budget. An explicit `ToolOutput(max_retries=N)` above the budget overrides it for that tool,
    # so its failures count (`ctx.retry` still sees them) without this flag.
    counted_output_retry_checked: bool = dataclasses.field(default=False, init=False)
    winning_output_part: _messages.ToolReturnPart | None = dataclasses.field(default=None, init=False)
    # `submission_exhausted`: the first `RunContext.submit_output` (by emission order) that ran out of
    # output retries, raised once the strategy has run if no output became the final result.
    submission_exhausted: exceptions.UnexpectedModelBehavior | None = dataclasses.field(default=None, init=False)
    # `submission_took_valid_output`: a `submit_output` in this step was accepted and its call returned
    # successfully, so an exhausted sibling submission does not end the run.
    submission_took_valid_output: bool = dataclasses.field(default=False, init=False)
    # `refused_for`: the work an output was refused for in this step with nothing queued, for the registry's hold
    # (`InFlightRegistry._record_refusal`); `None` if no output was refused, or one was for queued content.
    refused_for: frozenset[str] | None = dataclasses.field(default=None, init=False)
    # `refused_submissions`: the returns of tool calls whose `RunContext.submit_output` was refused, with the refusal
    # that replaces their content.
    refused_submissions: list[tuple[_messages.ToolReturnPart, str]] = dataclasses.field(
        default_factory=list[tuple[_messages.ToolReturnPart, str]], init=False
    )
    deferred_calls: dict[_DeferredBucket, list[_messages.ToolCallPart]] = dataclasses.field(init=False)
    deferred_metadata: dict[str, dict[str, Any]] = dataclasses.field(init=False)
    deferred_validated_args: dict[str, dict[str, Any]] = dataclasses.field(init=False)
    # The validated calls whose tool deferred them as questions, so an answer given during the run
    # passes the tool's result hooks, as it did when the tool waited for the answer itself.
    question_calls: dict[str, ValidatedToolCall[DepsT]] = dataclasses.field(init=False)
    # The function calls approved against `tool_calls_limit` that are still running or yet to run.
    tool_call_reservation: ToolCallReservation | None = dataclasses.field(default=None, init=False)

    def __post_init__(self) -> None:
        self.final_result_was_set_externally = self.final_result is not None
        self.deferred_calls = defaultdict(list)
        self.deferred_metadata = {}
        self.deferred_validated_args = {}
        self.question_calls = {}

        # Classify each call once, preserving emission order for the per-index views below.
        tool_calls_by_kind: dict[ToolDefinitionKind | Literal['unknown'], list[_messages.ToolCallPart]] = defaultdict(
            list
        )
        call_kinds: list[ToolDefinitionKind | Literal['unknown']] = []
        for call in self.tool_calls:
            tool_def = self.tool_manager.get_tool_def(call.tool_name)
            kind = tool_def.kind if tool_def else 'unknown'
            call_kinds.append(kind)
            tool_calls_by_kind[kind].append(call)
        self.call_kinds = call_kinds
        self.tool_calls_by_kind = tool_calls_by_kind

        # When resuming with `tool_call_results`, deferred kinds execute via the regular pipeline
        # (their results are supplied) rather than being batched at the end of the step.
        if self.tool_call_results is not None:
            self.executable_function_kinds = ('function', 'unknown', 'external', 'unapproved')
            self.calls_to_run_results = self._resumed_results_to_run(self.tool_call_results)
        else:
            self.executable_function_kinds = ('function', 'unknown')
            self.calls_to_run_results = {}

        self.function_indices = [i for i in range(len(self.tool_calls)) if self.is_executable_function(i)]
        self.output_indices = [i for i in range(len(self.tool_calls)) if self.is_executable_output(i)]
        self.schema = self.ctx.deps.output_schema

    def _resumed_results_to_run(
        self, tool_call_results: dict[str, DeferredToolResult | Literal['skip']]
    ) -> dict[str, DeferredToolResult]:
        """Check the results supplied on resume against the response's calls, and return those that still run.

        The resume path must supply a result for every eligible call from the original response,
        including `'unknown'` (hallucinated) ones, using the `'skip'` sentinel for any call that
        was already handled in a prior step. Non-eligible `'output'` calls settled in the original
        step also arrive as `'skip'` entries (from their retry/status parts in the trailing
        request), so results may cover more than the eligible calls but never more than the
        response's calls. The check below relies on that convention.
        """
        eligible_calls = [
            call
            for call, kind in zip(self.tool_calls, self.call_kinds, strict=True)
            if kind in self.executable_function_kinds
        ]
        # Results are matched back to calls by `tool_call_id`, so duplicate ids make the binding
        # ambiguous: one supplied result would bind to more than one call. Fail closed here rather
        # than silently mis-binding (the set comparison below would otherwise collapse duplicates).
        if duplicate_ids := _duplicate_tool_call_ids(eligible_calls):
            raise exceptions.UserError(
                'Tool call results cannot be matched unambiguously because the message history contains '
                f'duplicate tool_call_id values: {duplicate_ids}'
            )
        result_tool_call_ids = set(tool_call_results.keys())
        eligible_call_ids = {call.tool_call_id for call in eligible_calls}
        response_tool_call_ids = {call.tool_call_id for call in self.tool_calls}
        if not (eligible_call_ids <= result_tool_call_ids <= response_tool_call_ids):
            raise exceptions.UserError(
                'Tool call results need to be provided for all deferred tool calls. '
                f'Expected: {eligible_call_ids}, got: {result_tool_call_ids}'
            )
        return {call_id: value for call_id, value in tool_call_results.items() if value != 'skip'}

    def _is_resume_eligible(self, index: int) -> bool:
        # On resume, calls without a supplied result were executed in a previous step; skip.
        return self.tool_call_results is None or self.tool_calls[index].tool_call_id in self.calls_to_run_results

    def is_executable_output(self, index: int) -> bool:
        return self.call_kinds[index] == 'output' and self._is_resume_eligible(index)

    def is_executable_function(self, index: int) -> bool:
        return self.call_kinds[index] in self.executable_function_kinds and self._is_resume_eligible(index)

    def _reserve_tool_calls(self, calls: Sequence[_messages.ToolCallPart]) -> None:
        """Raise if running `calls` would exceed `tool_calls_limit`, before any of them runs, else reserve them.

        The check also counts the calls other runs sharing this usage (delegates, or the run that delegated to
        this one) have reserved but not finished. A gate call counts as two, as it does once it has run.
        """
        if not calls or not reserves(self.ctx.deps.usage_limits.tool_calls_limit):
            return
        usage = self.ctx.state.usage
        if self.tool_call_reservation is None:
            self.tool_call_reservation = ToolCallReservation(usage)
        self.tool_call_reservation.release_calls(calls)
        projected_usage = deepcopy(usage)
        # usage-attribution: a deepcopy, projected forward to check a limit before the calls run
        projected_usage.tool_calls += reserved_tool_calls(usage) + sum(self._limit_weight(call) for call in calls)
        self.ctx.deps.usage_limits.check_before_tool_call(projected_usage)
        # Only the calls themselves are held: a gate call's gated call is reserved once it starts.
        self.tool_call_reservation.hold(calls)

    def _limit_weight(self, call: _messages.ToolCallPart) -> int:
        """How many calls `call` counts as against `tool_calls_limit`: a gate call also runs the call it names."""
        tool = (self.tool_manager.tools or {}).get(call.tool_name)
        return 2 if tool is not None and gate_group_of(tool) is not None else 1

    async def run(self) -> AsyncGenerator[_messages.AgentStreamEvent, None]:
        """Run the configured strategy, then apply retry-wins and resolve deferred calls."""
        # Check tool-call usage limits up front for the full count of function-kind calls.
        self._reserve_tool_calls([self.tool_calls[i] for i in self.function_indices])

        try:
            async with aclosing(self._run_strategy()) as events:
                async for event in events:
                    yield event
            self._raise_if_submission_exhausted()

            self._apply_retry_wins()
            # Before the deferred calls are closed for the final result, so a refused output leaves them pending.
            await self._refuse_output_while_pending()
            async with aclosing(self._finalize_deferred()) as events:
                async for event in events:
                    yield event
            # A tool a deferred-call handler approved inline runs here, so it can submit too: a sibling's
            # retry still wins over its submission, though not over the calls left deferred.
            if self.final_result is not None and not isinstance(self.final_result.output, DeferredToolRequests):
                self._apply_retry_wins()
            # Deferred-call handlers may have counted output retries by submitting output.
            self._commit_output_retry_increments()
            if (
                self.submission_exhausted is not None
                and not self.submission_took_valid_output
                and self.final_result is not None
                and isinstance(self.final_result.output, DeferredToolRequests)
            ):
                # A pause for the calls still deferred is not a winning output: an exhausted
                # submission from a handler-approved call ends the run instead of pausing, unless
                # a sibling submission was valid, which wins over the exhaustion and keeps the pause.
                raise self.submission_exhausted
            self._raise_if_submission_exhausted()
            # After the deferred calls are resolved, so a tool a handler approved inline that submitted is covered.
            for part, refusal in self.refused_submissions:
                self.output_parts[self.output_parts.index(part)] = dataclasses.replace(part, content=refusal)
            await self._refuse_output_while_pending()
            self.ctx.deps.in_flight._record_refusal(self.refused_for)  # pyright: ignore[reportPrivateUsage]
        finally:
            if self.tool_call_reservation is not None:
                self.tool_call_reservation.release_all()
            # Each submission is taken by the call that made it. Drop any a call made without settling
            # (it raised, or a sibling did), so a later step can't mistake them for its own. Not done
            # up front: Code Mode's eager execution submits while the response is still streaming.
            self.ctx.deps.output_submissions.clear()

    def _raise_if_submission_exhausted(self) -> None:
        if self.final_result is None and self.submission_exhausted is not None:
            raise self.submission_exhausted

    def _output_tool_max_retries(self, tool: ToolsetTool[DepsT] | None) -> int | None:
        return tool.max_retries if tool is not None else None

    def _output_tool_by_name(self, tool_name: str) -> ToolsetTool[DepsT] | None:
        tools = self.tool_manager.tools
        return tools.get(tool_name) if tools else None

    def _note_counted_output_retry(
        self, tool_name: str, cause: _messages.ToolRetryCause, tool_max_retries: int | None
    ) -> None:
        """Record a counted output failure for the shared-budget check on commit.

        A tool whose effective limit is above the run's output budget — an explicit
        `ToolOutput(max_retries=N)` with `N` over the budget — skips that check for that tool only.
        """
        self.last_counted_output_retry = (tool_name, cause)
        if tool_max_retries is None or tool_max_retries <= self.ctx.deps.max_output_retries:
            self.counted_output_retry_checked = True

    def _commit_output_retry_increments(self) -> None:
        """Commit this response's output retries and defer budget exhaustion until outputs are settled."""
        self.ctx.state.output_retries_used += self.output_retries_increment
        self.output_retries_increment = 0
        tool_name, last_cause = self.last_counted_output_retry or (None, 'validation_error')
        self.last_counted_output_retry = None
        budget_checked = self.counted_output_retry_checked
        self.counted_output_retry_checked = False
        max_output_retries = self.ctx.deps.max_output_retries
        if (
            budget_checked
            and self.ctx.state.output_retries_used > max_output_retries
            and self.submission_exhausted is None
        ):
            self.submission_exhausted = exceptions.OutputRetriesExceeded(
                f'Exceeded maximum output retries ({max_output_retries})',
                tool_name=tool_name,
                max_retries=max_output_retries,
                last_cause=last_cause,
            )

    @abstractmethod
    def _run_strategy(self) -> AsyncGenerator[_messages.AgentStreamEvent, None]:
        """Execute this strategy's tool calls, building up `final_result` and `output_parts`."""
        raise NotImplementedError

    # --- Output tool helpers ------------------------------------------------

    def _status_part(
        self, call: _messages.ToolCallPart, content: str, *, outcome: Literal['success', 'skipped'] = 'success'
    ) -> _messages.ToolReturnPart:
        """Build a status `ToolReturnPart` for an output tool call (success or skip). No side effects."""
        return _messages.ToolReturnPart(
            tool_name=call.tool_name,
            content=content,
            tool_call_id=call.tool_call_id,
            tool_kind=call.tool_kind,
            ui_visibility=call.ui_visibility,
            outcome=outcome,
        )

    def _record_output_part(
        self,
        call: _messages.ToolCallPart,
        part: _messages.ToolReturnPart,
        *,
        args_valid: bool | None,
    ) -> Iterator[_messages.HandleResponseEvent]:
        """Append an output tool's return/retry `part` to `output_parts` and emit its call/result events."""
        self.output_parts.append(part)
        yield from _emit_output_tool_events(call, part, args_valid=args_valid)

    async def _run_output_tool_call(self, call: _messages.ToolCallPart) -> _OutputCallResult[NodeRunEndT]:
        """Validate and execute an output tool call, returning a structured result.

        The caller interprets the result against the winner (first valid output by emission
        order) and emits events. `output_retries_increment` accumulates retry-budget increments
        so the caller can apply them after a parallel batch settles, avoiding interleaved race
        writes. `UnexpectedModelBehavior` (max retries exceeded) is captured into `raise_exc`
        rather than raised inline so the caller can decide whether to re-raise (no other output
        produced a valid result) or absorb it as a skip.
        """
        if (pending := await self._pending(call)) is not None:
            # Refused before it runs, so an output function with side effects doesn't run for an output not used.
            refusal = _output.build_retried_tool_return(
                exceptions.ModelRetry(pending.refusal(call.tool_name)),
                tool_name=call.tool_name,
                tool_call_id=call.tool_call_id,
                tool_kind=call.tool_kind,
                ui_visibility=call.ui_visibility,
                cause='unavailable_tool',
            )
            return _OutputCallResult(call=call, retry_part=refusal)
        max_output_retries = self.ctx.deps.max_output_retries
        try:
            validated = await self.tool_manager.validate_output_tool_call(call, schema=self.schema)
        except exceptions.UnexpectedModelBehavior as e:
            tool = self.tool_manager.tools.get(call.tool_name) if self.tool_manager.tools else None
            # Defensive: an output tool is always present in the toolset, so the `None` fallback to
            # the agent-level budget isn't expected in normal operation.
            max_retries = tool.max_retries if tool is not None else max_output_retries
            wrapped = output_tool_retries_exceeded(e, call.tool_name, max_retries)
            return _OutputCallResult(call=call, args_valid=False, raise_exc=wrapped)

        if not validated.args_valid:
            assert validated.validation_error is not None
            # Output-tool validation (`validate_output_tool_call`) only ever raises
            # `ToolRetryError`/`ValidationError`/`ModelRetry`, never `ToolFailed`, so
            # `validation_error` is always a `ToolRetryError` here — unlike the function-tool
            # path, which also handles `ToolFailedError`.
            assert isinstance(validated.validation_error, ToolRetryError)
            # Re-prompting the model with the same token limit would only cut the arguments off again.
            try:
                self.ctx.state.check_incomplete_tool_call(call)
            except exceptions.IncompleteToolCall as e:
                return _OutputCallResult(call=call, args_valid=False, raise_exc=e)
            retry_part = tool_bound_retry_part(validated.validation_error)
            self.output_retries_increment += 1
            assert retry_part.retry is not None
            self._note_counted_output_retry(
                call.tool_name, retry_part.retry.cause, self._output_tool_max_retries(validated.tool)
            )
            return _OutputCallResult(call=call, args_valid=False, retry_part=retry_part)

        try:
            result_data: Any = await self.tool_manager.execute_output_tool_call(validated, schema=self.schema)
        except exceptions.UnexpectedModelBehavior as e:
            max_retries = validated.tool.max_retries if validated.tool else max_output_retries
            wrapped = output_tool_retries_exceeded(e, call.tool_name, max_retries)
            return _OutputCallResult(call=call, args_valid=True, raise_exc=wrapped)
        except ToolRetryError as e:
            retry_part = tool_bound_retry_part(e)
            self.output_retries_increment += 1
            assert retry_part.retry is not None
            self._note_counted_output_retry(
                call.tool_name, retry_part.retry.cause, self._output_tool_max_retries(validated.tool)
            )
            return _OutputCallResult(call=call, args_valid=True, retry_part=retry_part)

        final_result = result.FinalResult(result_data, call.tool_name, call.tool_call_id)
        return _OutputCallResult(call=call, args_valid=True, final_result=final_result)

    def _emit_winning_output(self, call: _messages.ToolCallPart) -> Iterator[_messages.HandleResponseEvent]:
        """Record the winning output's 'processed' status part and emit its events.

        Tracks the part directly (`winning_output_part`) so `_apply_retry_wins` can replace it
        in `output_parts` without scanning the list.
        """
        self.winning_output_part = self._status_part(call, FINAL_RESULT_PROCESSED)
        yield from self._record_output_part(call, self.winning_output_part, args_valid=True)

    async def _run_output(self, call: _messages.ToolCallPart) -> AsyncIterator[_messages.AgentStreamEvent]:
        """Run a single output tool call (or stub it if a final result was already chosen)."""
        if self.final_result is not None and self.final_result.tool_call_id == call.tool_call_id:
            for event in self._emit_winning_output(call):
                yield event
        elif self.final_result is not None:
            part = self._status_part(call, OUTPUT_SKIPPED_FINAL_ALREADY_PROCESSED, outcome='skipped')
            for event in self._record_output_part(call, part, args_valid=None):
                yield event
        else:
            async with self.tool_manager.acquire_tool_call_capacity(call.tool_name):
                r = await self._run_output_tool_call(call)
            if r.raise_exc is not None:
                self._commit_output_retry_increments()
                self.ctx.state.check_incomplete_tool_call()  # pragma: lax no cover
                raise r.raise_exc
            if r.final_result is not None:
                self.final_result = r.final_result
            for event in self._emit_settled_output(r, is_winner=r.final_result is not None):
                yield event

    def _emit_settled_output(
        self, r: _OutputCallResult[NodeRunEndT], *, is_winner: bool
    ) -> Iterator[_messages.HandleResponseEvent]:
        """Append the message-history part and emit events for a settled output result."""
        if r.final_result is not None:
            if is_winner:
                yield from self._emit_winning_output(r.call)
            else:
                # A successful-but-not-winning output only happens under `'exhaustive'`; `'early'`
                # and `'graceful'` stop running output tools at the first success.
                part = self._status_part(r.call, OUTPUT_NOT_FINAL_RESULT)
                yield from self._record_output_part(r.call, part, args_valid=True)
        elif r.retry_part is not None:
            # An output tool's retry is built without the call's kind, so it takes it here.
            part = dataclasses.replace(r.retry_part, tool_kind=r.call.tool_kind)
            yield from self._record_output_part(r.call, part, args_valid=r.args_valid)
        else:
            # Absorbed failure: another output won, so this one's max-retries error is recorded
            # as a skip rather than raised. (When no output won, the caller raises `raise_exc`.)
            assert r.raise_exc is not None
            message = OUTPUT_EXECUTION_FAILED if r.args_valid else OUTPUT_VALIDATION_FAILED
            part = self._status_part(r.call, message)
            yield from self._record_output_part(r.call, part, args_valid=r.args_valid)

    # --- Function tool helpers ----------------------------------------------

    def _take_submission(
        self, call: _messages.ToolCallPart, part: _messages.ToolReturnPart | _messages.ToolAvailabilityDeltaPart
    ) -> None:
        """Make the output `call` submitted with `RunContext.submit_output`, if any, the final result.

        A call that submitted counts as an output tool call at its position: it wins when no earlier
        output did, and only if it went on to return successfully. A submission that ran out of output
        retries is kept, to be raised if no output wins (see `run`).
        """
        submission = self.ctx.deps.output_submissions.get(call.tool_call_id)
        if submission is None:
            return
        if submission.counted_retry is not None:
            counted_tool_name, counted_cause = submission.counted_retry
            self._note_counted_output_retry(
                counted_tool_name,
                counted_cause,
                self._output_tool_max_retries(self._output_tool_by_name(counted_tool_name)),
            )
        if submission.exhausted is not None and self.submission_exhausted is None:
            self.submission_exhausted = submission.exhausted
        if submission.status == 'refused':
            if isinstance(part, _messages.ToolReturnPart) and part.outcome == 'success':
                assert submission.refusal is not None
                self.refused_submissions.append((part, submission.refusal))
                if submission.refused_for is not None:
                    self.refused_for = submission.refused_for
            return
        if submission.status != 'accepted':
            return
        self._settle_accepted_submission(call, part, submission)

    def _settle_accepted_submission(
        self,
        call: _messages.ToolCallPart,
        part: _messages.ToolReturnPart | _messages.ToolAvailabilityDeltaPart,
        submission: _output.OutputSubmission,
    ) -> None:
        """Make an accepted submission the final result when its call returned successfully and no output won yet."""
        if not (isinstance(part, _messages.ToolReturnPart) and part.outcome == 'success'):
            # The call didn't return successfully, so its submission is void. Dropped, so a call in a later batch of
            # a `'graceful'` response that reuses its `tool_call_id` can't take it.
            del self.ctx.deps.output_submissions[call.tool_call_id]
        else:
            self.submission_took_valid_output = True
            if self.final_result is None:
                self.final_result = result.FinalResult(submission.output, call.tool_name, call.tool_call_id)
                # Tracked like an output tool's status part, so retry-wins can replace it.
                self.winning_output_part = part

    def _raise_if_cut_off(self, validated: ValidatedToolCall[DepsT]) -> None:
        """Raise `IncompleteToolCall` for a function tool call whose arguments the token limit cut off.

        Re-prompting the model with the same token limit would only cut the arguments off again, so the call isn't
        retried, as an output tool call isn't. When the response also has a final result, or an output tool call whose
        arguments are valid, the call is retried as before instead, so a response with a valid output doesn't fail the
        run. (`'exhaustive'` validates function tool calls before it runs any output tool, so the final result isn't
        known yet then.) The output tool calls are only validated once the call is known to be cut off, so a response
        that isn't doesn't run the output type's validators an extra time. Their validity is an approximation: the
        capabilities' output validate hooks don't run, so an output tool call a hook would have repaired counts as
        invalid here, and the run raises instead of retrying the cut-off call.
        """
        if (
            not validated.args_valid
            and self.final_result is None
            and self.ctx.state.is_incomplete_tool_call(validated.call)
            and not any(
                self.tool_manager._output_tool_call_args_valid(self.tool_calls[i])  # pyright: ignore[reportPrivateUsage]
                for i in self.output_indices
            )
        ):
            raise exceptions.IncompleteToolCall(_output.incomplete_tool_call_message(self.ctx.state.last_max_tokens))

    def _release_unrun_call(self, call: _messages.ToolCallPart) -> None:
        """Release `call`'s reservation once it's settled without running, so other runs sharing the usage stop counting it."""
        if self.tool_call_reservation is not None:
            self.tool_call_reservation.release(call.tool_call_id)

    def _skip_function_call(self, call: _messages.ToolCallPart) -> Iterator[_messages.HandleResponseEvent]:
        """Record a 'not executed' stub for a call skipped because a final result was already processed.

        Emits an unvalidated `FunctionToolCallEvent` and the stub's `FunctionToolResultEvent`, like
        `_record_output_part` does for a skipped output tool, so event-stream consumers (e.g. UI adapters)
        see the same result the message history records.
        """
        self._release_unrun_call(call)
        part = _messages.ToolReturnPart(
            tool_name=call.tool_name,
            content=TOOL_SKIPPED_FINAL_ALREADY_PROCESSED,
            tool_call_id=call.tool_call_id,
            ui_visibility=call.ui_visibility,
            outcome='skipped',
        )
        self.output_parts.append(part)
        yield _messages.FunctionToolCallEvent(call)
        yield _messages.FunctionToolResultEvent(part)

    async def _validate_function_calls(
        self, calls: list[_messages.ToolCallPart], *, validated_calls: dict[str, ValidatedToolCall[DepsT]]
    ) -> AsyncIterator[_messages.AgentStreamEvent]:
        """Validate a batch of function/unknown calls, emitting their `FunctionToolCallEvent`s.

        Populates `validated_calls`. On resume, a supplied result that isn't a `ToolApproved`
        (e.g. `ToolDenied`, `ModelRetry`) short-circuits inside `_call_tool`, so no validation is
        needed — the event is emitted without args-validity.
        """
        # Function calls and their results/executions are matched back by `tool_call_id`, so duplicate
        # ids would make the binding ambiguous (last write wins). Fail closed before any call in this batch executes.
        # Batches bind independently (each has its own `validated_calls`), so an id repeated across the batches
        # `'graceful'` splits at an output call still binds each call to its own tool.
        if duplicate_ids := _duplicate_tool_call_ids(calls):
            raise exceptions.UnexpectedModelBehavior(
                f'Function tool calls must have unique `tool_call_id` values; duplicate `tool_call_id`s: {duplicate_ids}'
            )
        for call in calls:
            deferred_result = self.calls_to_run_results.get(call.tool_call_id)
            if deferred_result is not None and not isinstance(deferred_result, ToolApproved):
                yield _messages.FunctionToolCallEvent(call)
                continue
            try:
                if isinstance(deferred_result, ToolApproved):
                    metadata = self.tool_call_metadata.get(call.tool_call_id) if self.tool_call_metadata else None
                    validated = await self._validate_approved_call(
                        call,
                        approved=deferred_result,
                        metadata=metadata,
                        answered_by=self.tool_call_answered_by.get(call.tool_call_id),
                    )
                else:
                    validated = await self.tool_manager.validate_tool_call(call)
            except exceptions.UnexpectedModelBehavior:
                self.ctx.state.check_incomplete_tool_call()
                yield _messages.FunctionToolCallEvent(call, args_valid=False)
                raise
            self._raise_if_cut_off(validated)
            validated_calls[call.tool_call_id] = validated
            yield _messages.FunctionToolCallEvent(call, args_valid=validated.args_valid)

    def _gate_binding(self, call: _messages.ToolCallPart) -> str | None:
        tool = (self.tool_manager.tools or {}).get(call.tool_name)
        if tool is None or (group := gate_group_of(tool)) is None:
            return None
        history = self.ctx.state.message_history
        index = last_response_index(history)
        assert index is not None
        response = history[index]
        assert isinstance(response, _messages.ModelResponse)
        # Distinct capabilities or toolsets can be offered through gate tools of the same name.
        invocation = (
            group.namespace,
            response.run_id,
            response.timestamp.isoformat(),
            call.tool_call_id,
            call.tool_name,
            call.args_as_dict(),
        )
        return hashlib.sha256(json.dumps(invocation, sort_keys=True).encode()).hexdigest()

    async def _present_requests(self, requests: DeferredToolRequests) -> DeferredToolRequests:
        # Keep the original gate calls in the execution queue and history. Only project the request sent to the app.
        metadata = requests.metadata.copy()
        validated = requests.validated_args.copy()

        async def present(call: _messages.ToolCallPart, *, approval: bool) -> _messages.ToolCallPart:
            binding = self._gate_binding(call)
            if binding is None:
                return call
            assert self.tool_manager.tools is not None and self.tool_manager.ctx is not None
            tool = self.tool_manager.tools[call.tool_name]
            group = gate_group_of(tool)
            assert group is not None
            if approval:
                metadata[call.tool_call_id] = {
                    **metadata.get(call.tool_call_id, {}),
                    GATED_INVOCATION_KEY: binding,
                    GATE_TOOL_KEY: call.tool_name,
                    GATE_NAMESPACE_KEY: group.namespace,
                }
            projected, server_args = project_gated_call(
                call,
                tool,
                self.tool_manager._deferred_inner_args.get(call.tool_call_id),  # pyright: ignore[reportPrivateUsage]
            )
            validated[call.tool_call_id] = deepcopy(server_args)
            return projected

        return dataclasses.replace(
            requests,
            approvals=[await present(c, approval=True) for c in requests.approvals],
            calls=[await present(c, approval=False) for c in requests.calls],
            metadata=metadata,
            validated_args=validated,
        )

    async def _validate_approved_call(
        self,
        call: _messages.ToolCallPart,
        *,
        approved: ToolApproved,
        metadata: dict[str, Any] | None,
        answered_by: str | None,
    ) -> ValidatedToolCall[DepsT]:
        """Validate an approved tool call, applying any handler-supplied `override_args`.

        Shared by the upfront function-call validation and the inline deferred-resolution path.
        """
        binding = self._gate_binding(call)
        supplied = (metadata or {}).get(GATED_INVOCATION_KEY)
        # An approval built from the request carries its binding, which must match: it can't move to a changed call
        # or another capability or toolset. One built by ID alone is the application's, as it is for any tool.
        if supplied is not None and supplied != binding:
            raise exceptions.UserError(
                'The approval was built for a different gated call: the call in the history, or the capability or '
                'toolset it reaches, changed since the request was built.'
            )
        if binding is not None and approved.override_args is not None:
            raise exceptions.UserError(
                "`override_args` isn't supported for a call through a gate tool: approve or deny the call as the "
                'model made it.'
            )
        validate_call = call
        if approved.override_args is not None:
            validate_call = dataclasses.replace(call, args=approved.override_args)
        validated = await self.tool_manager.validate_tool_call(validate_call, approved=True, metadata=metadata)
        if answered_by is None:
            return validated
        # Carried on the call's context for the `execute_tool` span, which a denied call never opens.
        return dataclasses.replace(validated, ctx=dataclasses.replace(validated.ctx, _answered_by=answered_by))

    async def _run_function_calls(
        self, calls: list[_messages.ToolCallPart]
    ) -> AsyncGenerator[_messages.AgentStreamEvent, None]:
        """Validate a batch of function/unknown calls upfront, then execute via `_call_tools`."""
        if not calls:
            return
        validated_calls: dict[str, ValidatedToolCall[DepsT]] = {}
        async for event in self._validate_function_calls(calls, validated_calls=validated_calls):
            yield event

        before = len(self.output_parts)
        async with aclosing(
            self._call_tools(
                calls,
                tool_call_results=self.calls_to_run_results,
                validated_calls=validated_calls,
                deferred_calls=self.deferred_calls,
                deferred_metadata=self.deferred_metadata,
                deferred_validated_args=self.deferred_validated_args,
            )
        ) as events:
            async for event in events:
                yield event
        # Check the parts this batch just appended for retry-wins triggers, deriving each part's
        # tool kind from its `tool_name` (the parallel exhaustive path keys off `call_kinds` instead,
        # but both funnel through `_is_retry_wins_trigger`).
        for part in self.output_parts[before:]:
            # The outcome is checked here as well as inside the predicate so a batch of successful
            # returns doesn't pay a tool-def lookup each to be discarded.
            if isinstance(part, _messages.ToolReturnPart) and part.outcome == 'retried':
                tool_def = self.tool_manager.get_tool_def(part.tool_name)
                kind = tool_def.kind if tool_def is not None else 'unknown'
                if self._is_retry_wins_trigger(part, kind=kind):
                    self.retry_wins_triggered = True

    async def _call_tool_stamped(
        self,
        tool_call: ValidatedToolCall[DepsT] | _messages.ToolCallPart,
        *,
        tool_call_result: DeferredToolResult | None,
    ) -> _FunctionCallResult:
        """Run the call, and stamp who answered it, if anyone, on its return so the history and the result event agree."""
        tool_parts, user_content = await self._call_tool(tool_call, tool_call_result=tool_call_result)
        call = tool_call.call if isinstance(tool_call, ValidatedToolCall) else tool_call
        if (answerer := self.tool_call_answered_by.get(call.tool_call_id)) is not None:
            tool_parts = [
                dataclasses.replace(part, answered_by=answerer) if isinstance(part, _messages.ToolReturnPart) else part
                for part in tool_parts
            ]
        return tool_parts, user_content

    def _private_of_revealed(self, revealed: list[str], carried: list[str]) -> list[str]:
        """Which of `revealed` tools are `'private'`, for the reveal's stamp.

        From this step's prepared definitions, plus any the returning tool already named, as a load does for tools
        the next step has not prepared yet.
        """
        carried_private = set(carried)
        return [
            name
            for name in revealed
            if name in carried_private
            or (tool_def := self.tool_manager.get_tool_def(name)) is not None
            and tool_def.ui_visibility == 'private'
        ]

    async def _call_tool(
        self,
        tool_call: ValidatedToolCall[DepsT] | _messages.ToolCallPart,
        *,
        tool_call_result: DeferredToolResult | None,
    ) -> _FunctionCallResult:
        claim_run_work_task()
        if isinstance(tool_call, ValidatedToolCall):
            validated = tool_call
            call = tool_call.call
        else:
            validated = None
            call = tool_call
        if not isinstance(tool_call_result, ToolApproved | None):
            self._release_unrun_call(call)

        tool_result: Any
        try:
            match tool_call_result:
                case None | ToolApproved():
                    if validated is None:
                        raise RuntimeError('Expected validated tool call')  # pragma: no cover
                    tool_result = await self._execute_tool_call(validated)
                case ToolDenied():
                    tool_result = tool_call_result
                case exceptions.ToolFailed():
                    m = _messages.ToolReturnPart(
                        tool_name=call.tool_name,
                        content=tool_call_result.message,
                        tool_call_id=call.tool_call_id,
                        tool_kind=call.tool_kind,
                        ui_visibility=call.ui_visibility,
                        outcome='failed',
                    )
                    raise ToolFailedError(m)
                case exceptions.ModelRetry():
                    raise ToolRetryError(
                        _output.build_retried_tool_return(
                            tool_call_result,
                            tool_name=call.tool_name,
                            tool_call_id=call.tool_call_id,
                            tool_kind=call.tool_kind,
                            ui_visibility=call.ui_visibility,
                        )
                    )
                # TODO(v3): remove `RetryPromptPart`
                case _messages.RetryPromptPart():  # pyright: ignore[reportDeprecated]
                    raise ToolRetryError(
                        _output.retried_return_from_legacy(
                            tool_call_result,
                            tool_name=call.tool_name,
                            tool_call_id=call.tool_call_id,
                            tool_kind=call.tool_kind,
                            ui_visibility=call.ui_visibility,
                        )
                    )
                case _:
                    tool_result = await self._answer_result(validated, tool_call_result)
        except ToolRetryError as e:
            return [tool_bound_retry_part(e)], None
        except ToolFailedError as e:
            return [e.tool_failed], None
        except exceptions.RunCancelled as e:
            return [cancelled_sub_agent_return(call, e)], None

        # If the called tool's `ToolDefinition.tool_kind` declares a registered typed subclass
        # (e.g. `'tool-search'`), promote the return part to that subclass. This keeps the
        # typed identity intact across multi-turn history: the next turn's discovery parser /
        # cross-provider replay sees a typed `ToolSearchReturnPart` instead of a base part.
        tool_def = self.tool_manager.get_tool_def(call.tool_name)
        return_part, tool_user_content, tools, carried_private = build_tool_return_part(
            tool_result,
            call=call,
            tool_kind=tool_def.tool_kind if tool_def else None,
        )

        parts: _FunctionCallParts = [return_part]
        if tools:
            narrowed_call = _messages.ToolCallPart.narrow_type(call)
            activating_capability_id = (
                narrowed_call.capability_id if isinstance(narrowed_call, LoadCapabilityCallPart) else None
            )
            _reject_unloaded_capability_reveals(
                tools,
                self.tool_manager,
                activating_capability_id=activating_capability_id,
            )
            # Only call-level dedupe here: cross-call dedupe and `discovered_tool_names`
            # bookkeeping happen at assembly time in emitted history order, via
            # `_prune_duplicate_tool_reveals` — parallel siblings complete in scheduler order,
            # and the first call to name a tool in *history* must own its reveal.
            revealed = list(dict.fromkeys(tools))
            private = self._private_of_revealed(revealed, list(carried_private))
            parts.append(
                _messages.ToolAvailabilityDeltaPart(
                    tools_added=revealed, _private_tools=private, tool_call_id=call.tool_call_id
                )
            )
        return parts, tool_user_content

    def _segment_calls(
        self, indices: list[int], tool_calls: list[_messages.ToolCallPart], *, mode: ParallelExecutionMode
    ) -> list[list[int]]:
        """Segment `indices` by barriers: a `sequential=True` tool (or the run-scoped 'sequential' mode) runs alone.

        Tools emitted before a barrier complete first, and tools after it start only once it finishes.
        Non-barrier tools parallelize within their segment.
        """
        return _segment_by_barriers(
            indices, is_barrier=lambda i: mode == 'sequential' or self.tool_manager.is_sequential(tool_calls[i])
        )

    def _record_function_result(
        self, result: _FunctionCallResult, index: int, *, call: _messages.ToolCallPart, results: _CallResults
    ) -> None:
        """Record a settled function call's parts in `results`."""
        tool_parts, tool_user_content = result
        results.function_parts[index] = tool_parts
        if tool_user_content:
            results.user_parts[index] = tool_user_parts(self.tool_manager, call, tool_user_content)

    def _append_remaining_parts(self, results: _CallResults) -> None:
        """Append every call's parts still in `results` to `output_parts` in emission order, then their user content."""
        self._prune_reveals(results)
        for index in sorted(results.function_parts):
            self.output_parts.extend(results.function_parts[index])
        self.output_parts.extend(chain.from_iterable(results.user_parts[index] for index in sorted(results.user_parts)))

    def _prune_reveals(self, results: _CallResults) -> None:
        """Drop the duplicate reveals in `results`, unless that was already done."""
        if not results.reveals_pruned:
            # Imported here: the toolsets package imports this module's dependencies.
            from .toolsets._tool_search import removed_tool_names

            revealing = any(
                isinstance(part, _messages.ToolAvailabilityDeltaPart)
                for parts in results.function_parts.values()
                for part in parts
            )
            _prune_duplicate_tool_reveals(
                results.function_parts,
                self.ctx.deps.discovered_tool_names,
                removed_tool_names(self.ctx.state.message_history) if revealing else set(),
            )
            results.reveals_pruned = True

    async def _call_tools(
        self,
        tool_calls: list[_messages.ToolCallPart],
        *,
        tool_call_results: dict[str, DeferredToolResult],
        validated_calls: dict[str, ValidatedToolCall[DepsT]],
        deferred_calls: dict[_DeferredBucket, list[_messages.ToolCallPart]],
        deferred_metadata: dict[str, dict[str, Any]],
        deferred_validated_args: dict[str, dict[str, Any]],
    ) -> AsyncGenerator[_messages.AgentStreamEvent, None]:
        _record_supplied_denials(self.tool_manager, tool_calls, tool_call_results)
        results = _CallResults()
        mode = self.tool_manager.get_parallel_execution_mode()
        ordered_events = mode == 'parallel_ordered_events'
        segments = self._segment_calls(list(range(len(tool_calls))), tool_calls, mode=mode)

        try:
            for segment in segments:
                tasks_by_index = self._start_calls(
                    segment, tool_calls, tool_call_results=tool_call_results, validated_calls=validated_calls
                )
                index_by_task = dict(zip(tasks_by_index.values(), tasks_by_index, strict=True))
                try:
                    # Even a barrier (or sole) call runs as a task, so events it emits
                    # surface to stream consumers while it is still executing.
                    # Closed on the way out, also when the body raises or is cancelled, so its waiter is removed
                    # now rather than whenever the generator is garbage collected.
                    async with aclosing(
                        _iter_completed_or_buffered(list(tasks_by_index.values()), self.ctx.state.event_stream_buffer)
                    ) as items:
                        async for item in items:
                            if not isinstance(item, asyncio.Task):
                                # A buffered run event; `parallel_ordered_events` only defers
                                # function-tool result events, so this streams live in both modes
                                # (same split as the exhaustive path).
                                yield item
                            elif not ordered_events and (
                                event := self._settle_call(item, index_by_task[item], tool_calls, results)
                            ):
                                yield event
                    # Under `parallel_ordered_events`, settle the segment in emission order once every task is
                    # done; in the other modes nothing is left unsettled here. Ordering the results here rather
                    # than as tasks complete is the whole point of the mode: it also pins which sibling's
                    # exception propagates, which a durable runtime (DBOS defaults to this mode) has to replay
                    # identically.
                    unsettled = (
                        self._settle_call(tasks_by_index[index], index, tool_calls, results)
                        for index in results.unsettled(segment)
                    )
                    for event in filter(None, unsettled):
                        yield event
                except BaseException as e:
                    # Cancel any still-running sibling tasks so they don't become orphaned asyncio tasks
                    # when cancellation or an exception (e.g. RuntimeError) propagates out of `_settle_call`.
                    await cancel_and_drain(
                        *tasks_by_index.values(),
                        msg=_cancel_message(e),
                        already_cancelled=self.ctx.deps.cancellation.issued_tasks(),
                    )
                    self._record_completed_calls(tasks_by_index, tool_calls, results)
                    # Drop task owners from the escaping traceback after preserving partial results.
                    tasks_by_index.clear()
                    index_by_task.clear()
                    item = None
                    raise
        finally:
            # Populate output_parts even on exception so partial tool returns surface
            # to the outer capture in `CallToolsNode._handle_tool_calls`. We append the
            # results at the end, rather than as they are received, to retain a
            # consistent ordering.
            self._append_remaining_parts(results)

        # Lazy, so each call's submission is taken once the consumer is done with the earlier calls' events.
        settled = map(partial(self._take_settled_submission, tool_calls, results), sorted(results.function_parts))
        for event in chain.from_iterable(settled):
            yield event

        self._populate_deferred_calls(
            tool_calls,
            validated_calls=validated_calls,
            results=results,
            deferred_calls=deferred_calls,
            deferred_metadata=deferred_metadata,
            deferred_validated_args=deferred_validated_args,
        )

    def _start_calls(
        self,
        segment: list[int],
        tool_calls: list[_messages.ToolCallPart],
        *,
        tool_call_results: dict[str, DeferredToolResult],
        validated_calls: dict[str, ValidatedToolCall[DepsT]],
    ) -> dict[int, asyncio.Task[_FunctionCallResult]]:
        """Start one task per call in `segment`, named after its tool."""
        tasks_by_index: dict[int, asyncio.Task[_FunctionCallResult]] = {}
        for index in segment:
            call = tool_calls[index]
            tasks_by_index[index] = asyncio.create_task(
                self._call_tool_with_capacity(
                    call.tool_name,
                    validated_calls.get(call.tool_call_id, call),
                    tool_call_result=tool_call_results.get(call.tool_call_id),
                ),
                name=call.tool_name,
            )
        return tasks_by_index

    async def _call_tool_with_capacity(
        self,
        tool_name: str,
        call: ValidatedToolCall[DepsT] | _messages.ToolCallPart,
        *,
        tool_call_result: DeferredToolResult | None,
    ) -> _FunctionCallResult:
        """Call a tool once the run's tool-concurrency limit has room for it."""
        async with self.tool_manager.acquire_tool_call_capacity(tool_name):
            return await self._call_tool_stamped(call, tool_call_result=tool_call_result)

    def _settle_call(
        self,
        task: asyncio.Task[_FunctionCallResult],
        index: int,
        tool_calls: list[_messages.ToolCallPart],
        results: _CallResults,
    ) -> _messages.FunctionToolResultEvent | None:
        """Record a finished call's return in `results` and return its result event, or record its deferral."""
        try:
            # Read the deferral rather than catch it: its traceback would keep this frame, and through it the
            # caller's, which holds the task that holds the deferral.
            match None if task.cancelled() else task.exception():
                case exceptions.CallDeferred() as deferral:
                    results.deferrals[index] = deferral.kind, deferral.metadata
                case exceptions.ApprovalRequired() as deferral:
                    results.deferrals[index] = 'unapproved', deferral.metadata
                case _:
                    self._record_function_result(task.result(), index, call=tool_calls[index], results=results)
                    return _function_result_event(task.result())
        finally:
            # A failed task's traceback includes this frame, so retaining the task would form a cycle.
            del task

    def _record_completed_calls(
        self,
        tasks_by_index: dict[int, asyncio.Task[_FunctionCallResult]],
        tool_calls: list[_messages.ToolCallPart],
        results: _CallResults,
    ) -> None:
        """Record the calls that finished before a sibling raised or the run was cancelled."""
        for index, task in tasks_by_index.items():
            if (
                task.done()
                and not task.cancelled()
                and task.exception() is None
                and index not in results.function_parts
            ):
                # A tool that finished before a sibling raised or the run was cancelled keeps
                # its return in the interrupted request, so resuming from that history doesn't
                # re-run it. Under `parallel_ordered_events` such results haven't been settled
                # yet; no result event is emitted for them, so event order is unchanged.
                self._record_function_result(task.result(), index, call=tool_calls[index], results=results)

    def _take_settled_submission(
        self, tool_calls: list[_messages.ToolCallPart], results: _CallResults, index: int
    ) -> list[_messages.AgentStreamEvent]:
        """Take a settled call's submission, and return the events for its reveals."""
        parts = results.function_parts[index]
        self._take_submission(tool_calls[index], parts[0])
        return _tool_availability_events(parts)

    def _populate_deferred_calls(
        self,
        tool_calls: list[_messages.ToolCallPart],
        *,
        validated_calls: dict[str, ValidatedToolCall[DepsT]],
        results: _CallResults,
        deferred_calls: dict[_DeferredBucket, list[_messages.ToolCallPart]],
        deferred_metadata: dict[str, dict[str, Any]],
        deferred_validated_args: dict[str, dict[str, Any]],
    ) -> None:
        """Populate deferred calls, metadata and validated arguments from the deferrals in `results`."""
        for index in sorted(results.deferrals):
            bucket, metadata = results.deferrals[index]
            call = tool_calls[index]
            deferred_calls[bucket].append(call)
            # A call can only defer once it runs, and only a validated call runs.
            deferred_validated_args[call.tool_call_id] = jsonable_validated_args(
                validated_calls[call.tool_call_id].validated_args
            )
            if metadata is not None:
                deferred_metadata[call.tool_call_id] = metadata

    # --- Retry-wins and deferred resolution ---------------------------------

    def _is_retry_wins_trigger(
        self, part: _messages.ModelRequestPart, *, kind: ToolDefinitionKind | Literal['unknown']
    ) -> bool:
        """Whether a settled tool part triggers retry-wins.

        A retry (a `ModelRetry` or arg-validation failure) from an actual function tool suppresses an
        otherwise-valid output, so the model addresses the retry next round. Retries from
        unknown/hallucinated tools don't — they aren't work that needs to complete before the output
        is valid. This single predicate backs both the emission-order paths (graceful/early) and the
        parallel exhaustive path so the rule lives in one place. The emission-order caller pre-filters
        on `outcome == 'retried'` to skip a tool-def lookup per settled return, so widening the set of
        outcomes that trigger retry-wins means widening that check too.
        """
        if not (kind == 'function' and isinstance(part, _messages.ToolReturnPart) and part.outcome == 'retried'):
            return False
        # A rejected `RunContext.submit_output` is a failed output, not a failed function call: like a
        # model's failed output tool call, it doesn't keep another output from being the final result.
        submission = self.ctx.deps.output_submissions.get(part.tool_call_id)
        return submission is None or submission.status != 'rejected'

    def _apply_retry_wins(self) -> None:
        """Suppress the output result if a function tool retried (graceful + exhaustive).

        The suppressed output's `ToolReturnPart` is replaced in `output_parts` so the model
        addresses the retry next round. Doesn't apply when the final result was committed
        externally (`run_stream`).
        """
        if not (
            self.retry_wins_triggered and self.final_result is not None and not self.final_result_was_set_externally
        ):
            return
        # The winning output's status part was tracked directly when it was created, so we can
        # locate it by identity and replace it in `output_parts` without scanning for a content match.
        assert self.winning_output_part is not None
        idx = self.output_parts.index(self.winning_output_part)
        self.output_parts[idx] = dataclasses.replace(self.winning_output_part, content=RETRY_WINS)
        self.final_result = None

    async def _pending(self, call: _messages.ToolCallPart | None = None) -> PendingOutput | None:
        """What an output can't be used without right now; `None` for an output `run_stream()` already committed.

        With `call`, checked for that output tool call as it runs, so alongside its siblings: the context carries its
        `tool_call_id`, which tells a durable engine that its tool steps may still be starting.
        """
        if self.final_result_was_set_externally:
            return None
        run_context = self.tool_manager.ctx
        assert run_context is not None  # A step's tool manager is always bound to the run.
        if call is not None:
            run_context = dataclasses.replace(run_context, tool_call_id=call.tool_call_id)
        pending = await pending_output(self.ctx.deps, run_context)
        if pending is not None and pending.refused_for is not None:
            self.refused_for = pending.refused_for
        return pending

    async def _refuse_output_while_pending(self) -> None:
        """Refuse the winning output if work the run waits for was started, or content queued, after it was made.

        An output tool call is refused before it runs when that's already the case (`_run_output_tool_call`). This
        catches the rest: work a sibling call in the same response started, and an output a function tool submitted
        with `RunContext.submit_output`. The model gets a free `'unavailable_tool'` retry, as a sibling's retry wins
        over the output (retry-wins). A submitting function's return is kept, with its content replaced as
        retry-wins does, so it isn't presented as a call to make again.

        The first refusal goes back at once, so the model can do something else meanwhile. The registry holds the
        request after a second refusal in a row for work still pending (`InFlightRegistry._record_refusal`), as
        refusals are free and repeating them would be an unbounded retry loop.
        Doesn't apply to an output `run_stream()` already committed, which checks before committing.
        """
        if self.final_result is None or isinstance(self.final_result.output, DeferredToolRequests):
            return
        if (pending := await self._pending()) is None:
            return
        part = self.winning_output_part
        assert part is not None
        submitted = all(self.tool_calls[i].tool_call_id != part.tool_call_id for i in self.output_indices)
        message = pending.refusal(None if submitted else part.tool_name)
        refusal = (
            dataclasses.replace(part, content=message)
            if submitted
            else _output.build_retried_tool_return(
                exceptions.ModelRetry(message),
                tool_name=part.tool_name,
                tool_call_id=part.tool_call_id,
                tool_kind=part.tool_kind,
                ui_visibility=part.ui_visibility,
                cause='unavailable_tool',
            )
        )
        self.output_parts[self.output_parts.index(part)] = refusal
        self.winning_output_part = refusal
        self.final_result = None

    async def _finalize_deferred(self) -> AsyncGenerator[_messages.AgentStreamEvent, None]:
        """Stub, collect, or inline-resolve deferred (`external`/`unapproved`) tool calls."""
        # Collect deferred calls (unless they were already included in the run because results were provided).
        if self.tool_call_results is None:
            async for event in self._collect_deferred_calls():
                yield event

        if not self.final_result:
            if self.deferred_calls:
                async with aclosing(self._resolve_deferred_calls()) as events:
                    async for event in events:
                        yield event
        elif isinstance(self.final_result.output, DeferredToolRequests):
            if any(self.deferred_calls.values()):
                # `run_stream()` ends on the calls deferred by their tool's kind before any tool runs. Calls a tool
                # deferred while running (`CallDeferred`, `ApprovalRequired`) are still pending, so add them too, in
                # tool-call order as `run()` reports them.
                _with_deferred_tool_requests(
                    self.final_result.output,
                    await self._present_requests(
                        _deferred_tool_requests(
                            self.deferred_calls,
                            self.deferred_metadata,
                            self.deferred_validated_args,
                            order=self.tool_calls,
                        )
                    ),
                    order=self.tool_calls,
                )
        else:
            for event in self._close_deferred_calls():
                yield event

    def _close_deferred_calls(self) -> Iterator[_messages.FunctionToolResultEvent]:
        """Give a result to each call its tool deferred while running, since the run ended on a final result instead.

        Every tool call needs a result in the history. Unlike a call skipped for the final result, these ran
        and emitted their `FunctionToolCallEvent` then, so only the result event is emitted here.
        """
        deferred = [call for bucket in _DEFERRED_BUCKETS for call in self.deferred_calls[bucket]]
        positions = {call.tool_call_id: index for index, call in enumerate(self.tool_calls)}
        for call in sorted(deferred, key=lambda call: positions[call.tool_call_id]):
            part = _messages.ToolReturnPart(
                tool_name=call.tool_name,
                content=DEFERRED_CALL_FINAL_ALREADY_PROCESSED,
                tool_call_id=call.tool_call_id,
                ui_visibility=call.ui_visibility,
                outcome='skipped',
            )
            self.output_parts.append(part)
            yield _messages.FunctionToolResultEvent(part)

    async def _collect_deferred_calls(self) -> AsyncIterator[_messages.AgentStreamEvent]:
        """Stub deferred calls (a final result was reached) or validate-and-collect them for resolution."""
        # Grouping by kind (all `external`, then all `unapproved`) is intentional and distinct from the
        # emission-order execution used elsewhere: deferred tools are resolved externally, so the order in
        # which we emit/collect them here doesn't affect behavior.
        calls = [*self.tool_calls_by_kind['external'], *self.tool_calls_by_kind['unapproved']]
        if self.final_result:
            # If the run was already determined to end on deferred tool calls,
            # we shouldn't insert return parts as the deferred tools will still get a real result.
            if not isinstance(self.final_result.output, DeferredToolRequests):
                for event in chain.from_iterable(map(self._skip_function_call, calls)):
                    yield event
            return
        for call in calls:
            try:
                validated = await self.tool_manager.validate_tool_call(call)
            except exceptions.UnexpectedModelBehavior:
                self.ctx.state.check_incomplete_tool_call()
                yield _messages.FunctionToolCallEvent(call, args_valid=False)
                raise
            self._raise_if_cut_off(validated)

            yield _messages.FunctionToolCallEvent(call, args_valid=validated.args_valid)

            if validated.args_valid:
                self._route_deferred_call(validated)
                continue
            # Call execute_tool_call to raise the validation error inside a trace span;
            # retry failures are already tracked by validate_tool_call() via failed_tools.
            try:
                await self.tool_manager.execute_tool_call(validated)
            except (ToolRetryError, ToolFailedError) as e:
                yield _messages.FunctionToolResultEvent(self._record_invalid_deferred_call(e))

    def _record_invalid_deferred_call(self, error: ToolRetryError | ToolFailedError) -> _messages.ToolReturnPart:
        """Record the retry or failure part of a deferred call whose arguments failed validation, and return it."""
        part = tool_bound_retry_part(error) if isinstance(error, ToolRetryError) else error.tool_failed
        self.output_parts.append(part)
        return part

    def _route_deferred_call(self, validated: ValidatedToolCall[DepsT]) -> None:
        """Collect a validated call of a deferred kind, routed by the deferral its validation raised, if any.

        A deferral raised during validation routes the call by its type, as one raised by the tool
        function would; only a call that validation didn't defer goes by its tool's kind.
        """
        call, deferral = validated.call, validated.deferral
        self.deferred_validated_args[call.tool_call_id] = jsonable_validated_args(validated.validated_args)
        bucket: _DeferredBucket
        if deferral is None:
            bucket = 'external' if call in self.tool_calls_by_kind['external'] else 'unapproved'
        else:
            bucket = deferral.kind if isinstance(deferral, exceptions.CallDeferred) else 'unapproved'
            if deferral.metadata is not None:
                self.deferred_metadata[call.tool_call_id] = deferral.metadata
        self.deferred_calls[bucket].append(call)

    async def _execute_tool_call(self, validated: ValidatedToolCall[DepsT]) -> Any:
        """Execute a validated call, remembering it when its tool defers it as a question."""
        reservation = self.tool_call_reservation
        try:
            with reservation.running(validated.call) if reservation is not None else nullcontext():
                return await self.tool_manager.execute_tool_call(validated)
        except exceptions.CallDeferred as e:
            if e.kind == 'question':
                self.question_calls[validated.call.tool_call_id] = validated
            raise

    async def _answer_result(self, validated: ValidatedToolCall[DepsT] | None, result: Any) -> Any:
        """The result for a call answered with `result`, passed through the tool's result hooks when it is a question's answer.

        `validated` is only given for a question answered during the run (see `_answered_question_calls`).
        A plain value the answer wrapped is unwrapped, so the hooks see what the tool would have returned.
        """
        if validated is None or not isinstance(result, _messages.ToolReturn):
            return result
        answer = cast(_messages.ToolReturn[Any], result)
        bare = answer.content is None and answer.metadata is None and answer.tools is None
        return await self.tool_manager.after_tool_execute(validated, answer.return_value if bare else answer)

    def _answered_question_calls(
        self, results: Mapping[str, DeferredToolResult]
    ) -> dict[str, ValidatedToolCall[DepsT]]:
        """The questions the tool raised itself that `results` answers, so their answers pass the tool's result hooks."""
        return {
            tool_call_id: validated
            for tool_call_id, validated in self.question_calls.items()
            if isinstance(results.get(tool_call_id), _messages.ToolReturn)
        }

    def _show_private_deferred_calls_redacted(self) -> None:
        """Show each `'private'` deferred call as `'redacted'`: a UI client has to see the call it's asked to answer.

        The calls are replaced with copies, in the deferred buckets, the questions and the response in history, so the
        `DeferredToolRequests`, the event streams and the returns that later answer the calls all carry the new stamp.
        A part already in history is never changed in place.
        """
        redacted: dict[str, _messages.ToolCallPart] = {}
        for bucket in _DEFERRED_BUCKETS:
            calls = self.deferred_calls[bucket]
            for index, call in enumerate(calls):
                if call.ui_visibility == 'private':
                    calls[index] = redacted[call.tool_call_id] = dataclasses.replace(call, ui_visibility='redacted')
        if not redacted:
            return
        for tool_call_id in redacted.keys() & self.question_calls.keys():
            self.question_calls[tool_call_id] = dataclasses.replace(
                self.question_calls[tool_call_id], call=redacted[tool_call_id]
            )
        history = self.ctx.state.message_history
        index = last_response_index(history)
        assert index is not None, 'deferred calls come from a response in the history'
        response = history[index]
        assert isinstance(response, _messages.ModelResponse)
        # A response can repeat a `tool_call_id` across `'graceful'` batches, so only the deferred call itself, the
        # `'private'` call to the same tool, is swapped, for a copy of itself.
        shown = dataclasses.replace(
            response,
            parts=[
                dataclasses.replace(part, ui_visibility='redacted')
                if isinstance(part, _messages.ToolCallPart)
                and part.ui_visibility == 'private'
                and (call := redacted.get(part.tool_call_id)) is not None
                and part.tool_name == call.tool_name
                else part
                for part in response.parts
            ],
        )
        history[index] = shown
        # The run's `conversation` is built from its own record of the messages it appended, so it gets the copy too.
        self.ctx.state.appended_messages.replace(response, shown)

    async def _run_handler_results(
        self,
        handler_results: DeferredToolResults,
        new_deferred_calls: dict[_DeferredBucket, list[_messages.ToolCallPart]],
        new_deferred_metadata: dict[str, dict[str, Any]],
        new_deferred_validated_args: dict[str, dict[str, Any]],
    ) -> AsyncGenerator[_messages.AgentStreamEvent, None]:
        """Execute the calls a handler resolved, filling the `new_deferred_*` mappings with the ones that defer again."""
        handler_tool_call_results = handler_results.to_tool_call_results()
        # A call this handler resolves is attributed only by this resolution: an earlier answerer of the same call
        # (say, the approver of a tool that then asked a question) mustn't carry over to an answer that names none.
        for tool_call_id in handler_tool_call_results:
            self.tool_call_answered_by.pop(tool_call_id, None)
        self.tool_call_answered_by.update(handler_results.answered_by)
        resolved_calls = [
            call
            for call in [
                *self.deferred_calls['unapproved'],
                *self.deferred_calls['external'],
                *self.deferred_calls['question'],
            ]
            if call.tool_call_id in handler_tool_call_results
        ]

        handler_validated_calls = self._answered_question_calls(handler_tool_call_results)
        for call in resolved_calls:
            handler_result = handler_tool_call_results[call.tool_call_id]
            if not isinstance(handler_result, ToolApproved):
                continue
            call_metadata = handler_results.metadata.get(call.tool_call_id)
            try:
                handler_validated_calls[call.tool_call_id] = await self._validate_approved_call(
                    call,
                    approved=handler_result,
                    metadata=call_metadata,
                    answered_by=handler_results.answered_by.get(call.tool_call_id),
                )
            except exceptions.UnexpectedModelBehavior:  # pragma: no cover
                # Defensive: only reached if the handler's override_args fail validation after
                # retries were already exhausted in this run step. Mirrors the non-deferred
                # validation path above; naturally triggered there, not here.
                yield _messages.FunctionToolCallEvent(call, args_valid=False)
                raise

        # The calls the handler approved run now, so they count against `tool_calls_limit` up front, as they do
        # when approved on resume.
        self._reserve_tool_calls(
            [call for call in resolved_calls if isinstance(handler_tool_call_results[call.tool_call_id], ToolApproved)]
        )

        async with aclosing(
            self._call_tools(
                resolved_calls,
                tool_call_results=handler_tool_call_results,
                validated_calls=handler_validated_calls,
                deferred_calls=new_deferred_calls,
                deferred_metadata=new_deferred_metadata,
                deferred_validated_args=new_deferred_validated_args,
            )
        ) as events:
            async for event in events:
                yield event

    async def _resolve_deferred_calls(self) -> AsyncGenerator[_messages.AgentStreamEvent, None]:
        """Resolve collected deferred calls via capability handlers, else set the `DeferredToolRequests` result."""
        self._show_private_deferred_calls_redacted()
        # Deferred calls are returned to the caller and later matched back to results by `tool_call_id`.
        # Duplicate ids would make that matching ambiguous, so reject them before handing the requests out.
        if duplicate_ids := _duplicate_tool_call_ids(
            [call for bucket in _DEFERRED_BUCKETS for call in self.deferred_calls[bucket]]
        ):
            raise exceptions.UnexpectedModelBehavior(
                f'Deferred tool calls must have unique tool_call_id values; duplicate ids: {duplicate_ids}'
            )

        deferred_tool_requests: DeferredToolRequests | None = await self._present_requests(
            _deferred_tool_requests(
                self.deferred_calls, self.deferred_metadata, self.deferred_validated_args, order=self.tool_calls
            )
        )

        # Emit the batch of deferred requests so stream consumers can observe the pending
        # interactions without coupling to the resolution handler. (Each deferred call already
        # emitted its own `FunctionToolCallEvent`.)
        yield _messages.DeferredToolRequestsEvent(deferred_tool_requests)

        # Let capability handlers resolve deferred calls inline (one shot).
        # Results are fed back through the existing tool-execution pipeline so that
        # approvals, denials, retries, and ToolReturn unwrapping all behave identically
        # to the UserPromptNode resume path.
        # The chain runs as a task so that, once a handler's wait is announced, events reach stream
        # consumers while the run is suspended in it. Without a wait they are drained after the chain, as always.
        resolve = asyncio.create_task(
            self.tool_manager.resolve_deferred_tool_calls(
                deferred_tool_requests,
                bridged_calls=[call for bucket in _DEFERRED_BUCKETS for call in self.deferred_calls[bucket]],
            ),
            name='resolve_deferred_tool_calls',
        )
        try:
            async with aclosing(_iter_buffered_once_waiting(resolve, self.ctx.state.event_stream_buffer)) as items:
                async for item in items:
                    yield item
            handler_results = await resolve
        finally:
            await cancel_and_drain(resolve)
        if handler_results is None:
            self._end_on_deferred_tool_requests(deferred_tool_requests)
            return
        yield _messages.DeferredToolResultsEvent(handler_results)
        new_deferred_calls: dict[_DeferredBucket, list[_messages.ToolCallPart]] = defaultdict(list)
        new_deferred_metadata: dict[str, dict[str, Any]] = {}
        new_deferred_validated_args: dict[str, dict[str, Any]] = {}
        async with aclosing(
            self._run_handler_results(
                handler_results, new_deferred_calls, new_deferred_metadata, new_deferred_validated_args
            )
        ) as events:
            async for event in events:
                yield event

        deferred_tool_requests = deferred_tool_requests.remaining(handler_results)
        if any(new_deferred_calls[bucket] for bucket in _DEFERRED_BUCKETS):
            # A resolved call can defer again when it re-executes (e.g. an approved tool raises
            # `CallDeferred`). No second `DeferredToolRequestsEvent` is emitted for these: the
            # batch was already announced above, and re-announcing the same tool call IDs
            # (possibly under a different kind) would be ambiguous for consumers. The final
            # pending batch still surfaces as the run's `DeferredToolRequests` output below.
            deferred_tool_requests = _with_deferred_tool_requests(
                deferred_tool_requests,
                await self._present_requests(
                    _deferred_tool_requests(
                        new_deferred_calls, new_deferred_metadata, new_deferred_validated_args, order=self.tool_calls
                    )
                ),
            )

        self._end_on_deferred_tool_requests(deferred_tool_requests)

    def _end_on_deferred_tool_requests(self, deferred_tool_requests: DeferredToolRequests | None) -> None:
        """Make the deferred calls still pending, if any, the final result."""
        if deferred_tool_requests is None:
            return
        if not self.ctx.deps.output_schema.allows_deferred_tools:
            raise exceptions.UserError(
                'A deferred tool call was present, but `DeferredToolRequests` is not among output types. '
                'To resolve this, add `DeferredToolRequests` to the list of output types for this agent, '
                'or use a `HandleDeferredToolCalls` capability to handle deferred tool calls inline.'
            )
        self.final_result = result.FinalResult(cast(NodeRunEndT, deferred_tool_requests), None, None)


@dataclasses.dataclass
class _EarlyProcessor(_ToolCallProcessor[DepsT, NodeRunEndT]):
    """`'early'`: run all output tools first; run function tools only if every output failed."""

    async def _run_strategy(self) -> AsyncGenerator[_messages.AgentStreamEvent, None]:
        for i in self.output_indices:
            # `_run_output` always yields ≥1 event, so the empty-iterator branch can't happen.
            async for event in self._run_output(self.tool_calls[i]):  # pragma: no branch
                yield event
        self._commit_output_retry_increments()

        function_calls = [self.tool_calls[i] for i in self.function_indices]
        if self.final_result is not None:
            # An output succeeded: function tools are not executed.
            for call in function_calls:
                for event in self._skip_function_call(call):
                    yield event
        else:
            # Every output failed; run function tools so the model can correct next round.
            async with aclosing(self._run_function_calls(function_calls)) as events:
                async for event in events:  # pragma: no branch
                    yield event
            # Function tools may have counted output retries by submitting output; check the shared budget again.
            self._commit_output_retry_increments()


@dataclasses.dataclass
class _GracefulProcessor(_ToolCallProcessor[DepsT, NodeRunEndT]):
    """`'graceful'`: walk in emission order, running pending function-tool batches before each output tool."""

    async def _run_strategy(self) -> AsyncGenerator[_messages.AgentStreamEvent, None]:
        pending_functions: list[_messages.ToolCallPart] = []
        for i, call in enumerate(self.tool_calls):
            if self.is_executable_output(i):
                batch, pending_functions = pending_functions, []
                async with aclosing(self._run_function_calls(batch)) as events:
                    async for event in events:
                        yield event
                # `_run_output` always yields ≥1 event, so the empty-iterator branch can't happen.
                async for event in self._run_output(call):  # pragma: no branch
                    yield event
            elif self.is_executable_function(i):
                pending_functions.append(call)
        async with aclosing(self._run_function_calls(pending_functions)) as events:
            async for event in events:
                yield event
        self._commit_output_retry_increments()


@dataclasses.dataclass
class _ExhaustiveProcessor(_ToolCallProcessor[DepsT, NodeRunEndT]):
    """`'exhaustive'`: run every tool in parallel, segmented only by `sequential=True` barriers.

    Output and function tools launch together, segmented only by `sequential=True` barriers
    (which may be output tools via `ToolOutput(sequential=True)`). The first valid output by
    emission order becomes the final result; the rest still execute. Function-tool returns
    and the message-history parts are assembled in emission order; `FunctionToolResultEvent`s
    stream as each task completes.
    """

    def _pick_winner(
        self,
        executable_indices: list[int],
        output_results: dict[int, _OutputCallResult[NodeRunEndT]],
        function_parts: dict[int, _FunctionCallParts],
    ) -> None:
        """Make the first valid output by emission order the final result.

        A function call that submitted an output with `RunContext.submit_output` counts as an output.
        """
        for i in executable_indices:
            if self.call_kinds[i] == 'output':
                r = output_results.get(i)
                if r is not None and r.final_result is not None:
                    self.final_result = r.final_result
            elif i in function_parts:
                self._take_submission(self.tool_calls[i], function_parts[i][0])
            if self.final_result is not None:
                return

    async def _run_strategy(self) -> AsyncGenerator[_messages.AgentStreamEvent, None]:
        # Upfront-validate function calls in emission order, emitting their call events.
        validated_calls: dict[str, ValidatedToolCall[DepsT]] = {}
        async for event in self._validate_function_calls(
            [self.tool_calls[i] for i in self.function_indices], validated_calls=validated_calls
        ):
            yield event

        executable_indices = sorted([*self.output_indices, *self.function_indices])
        results = _ExhaustiveResults(output_results=self._committed_output_results())

        # Pre-committed streamed outputs have no task to launch, so they're excluded from segmentation.
        mode = self.tool_manager.get_parallel_execution_mode()
        ordered_events = mode == 'parallel_ordered_events'
        task_indices = sorted(set(executable_indices) - results.output_results.keys())
        segments = self._segment_calls(task_indices, self.tool_calls, mode=mode)
        _record_supplied_denials(self.tool_manager, self.tool_calls, self.calls_to_run_results)

        try:
            for segment in segments:
                tasks = [
                    asyncio.create_task(self._run_call(i, validated_calls), name=self.tool_calls[i].tool_name)
                    for i in segment
                ]
                try:
                    # Closed on the way out, as in the graceful path.
                    async with aclosing(
                        _iter_completed_or_buffered(tasks, self.ctx.state.event_stream_buffer)
                    ) as items:
                        async for item in items:
                            if not isinstance(item, asyncio.Task):
                                # A buffered run event; `parallel_ordered_events` only defers
                                # function-tool result events, so this streams live in both modes.
                                yield item
                            elif event := self._settle_payload(*item.result(), results, ordered_events=ordered_events):
                                yield event
                except BaseException as e:
                    await cancel_and_drain(
                        *tasks,
                        msg=_cancel_message(e),
                        already_cancelled=self.ctx.deps.cancellation.issued_tasks(),
                    )
                    self._record_completed_results(tasks, results)
                    # Drop task owners from the escaping traceback after preserving partial results.
                    tasks.clear()
                    item = None
                    raise

            self._settle_final_result(executable_indices, results)

            self._prune_reveals(results)
            # Lazy, so each call's parts are appended once the consumer is done with the earlier calls' events.
            for event in chain.from_iterable(map(partial(self._append_call, results), executable_indices)):
                yield event
        finally:
            # Append the user content, which follows every call's parts. On exception or mid-stream close,
            # also surface completed function-tool returns so `CallToolsNode._handle_tool_calls` can
            # record them in the interrupted request — but only those `_append_call` didn't already
            # append, since the yields of its events are suspension points and an interruption delivered
            # there would otherwise make this cleanup duplicate everything it got through.
            self._append_remaining_parts(results)

        self._populate_deferred_calls(
            self.tool_calls,
            validated_calls=validated_calls,
            results=results,
            deferred_calls=self.deferred_calls,
            deferred_metadata=self.deferred_metadata,
            deferred_validated_args=self.deferred_validated_args,
        )
        self._commit_output_retry_increments()

    def _committed_output_results(self) -> dict[int, _OutputCallResult[NodeRunEndT]]:
        """The result of the output tool matching a streamed-in `final_result`: it's committed, so it isn't re-executed."""
        if self.final_result is None or self.final_result.tool_call_id is None:
            return {}
        return {
            i: _OutputCallResult(call=self.tool_calls[i], args_valid=True, final_result=self.final_result)
            for i in self.output_indices
            if self.tool_calls[i].tool_call_id == self.final_result.tool_call_id
        }

    async def _run_call(
        self, index: int, validated_calls: dict[str, ValidatedToolCall[DepsT]]
    ) -> tuple[int, _ToolCallPayload[NodeRunEndT]]:
        """Run one output or function call, returning its deferral instead of raising it."""
        call = self.tool_calls[index]
        async with self.tool_manager.acquire_tool_call_capacity(call.tool_name):
            if self.call_kinds[index] == 'output':
                return index, await self._run_output_tool_call(call)
            try:
                return index, await self._call_tool_stamped(
                    validated_calls.get(call.tool_call_id, call),
                    tool_call_result=self.calls_to_run_results.get(call.tool_call_id),
                )
            except (exceptions.CallDeferred, exceptions.ApprovalRequired) as e:
                return index, e

    def _settle_payload(
        self,
        index: int,
        payload: _ToolCallPayload[NodeRunEndT],
        results: _ExhaustiveResults[NodeRunEndT],
        *,
        ordered_events: bool,
    ) -> _messages.FunctionToolResultEvent | None:
        """Record what a finished call produced in `results`, and return the event to yield now, if any."""
        match payload:
            case _OutputCallResult():
                results.output_results[index] = payload
            case exceptions.CallDeferred():
                results.deferrals[index] = payload.kind, payload.metadata
            case exceptions.ApprovalRequired():
                results.deferrals[index] = 'unapproved', payload.metadata
            case tuple():
                return self._settle_function_result(payload, index, results, ordered_events=ordered_events)
            case _:
                assert_never(payload)

    def _settle_function_result(
        self,
        result: _FunctionCallResult,
        index: int,
        results: _ExhaustiveResults[NodeRunEndT],
        *,
        ordered_events: bool,
    ) -> _messages.FunctionToolResultEvent | None:
        """Record a settled function call, and return its result event unless `ordered_events` holds it back."""
        self._record_function_result(result, index, call=self.tool_calls[index], results=results)
        event = _function_result_event(result)
        if self._is_retry_wins_trigger(event.part, kind=self.call_kinds[index]):
            self.retry_wins_triggered = True
        if not ordered_events:
            return event
        results.function_events[index] = event

    def _settle_final_result(self, executable_indices: list[int], results: _ExhaustiveResults[NodeRunEndT]) -> None:
        """Pick the winning output, or raise the error of the first output that hit max retries if none won."""
        if self.final_result is None:
            self._pick_winner(executable_indices, results.output_results, results.function_parts)
        if self.final_result is not None:
            return
        for i in self.output_indices:
            r = results.output_results.get(i)
            if r is not None and r.raise_exc is not None:
                self._commit_output_retry_increments()
                self.ctx.state.check_incomplete_tool_call()  # pragma: lax no cover
                raise r.raise_exc

    def _append_call(
        self, results: _ExhaustiveResults[NodeRunEndT], index: int
    ) -> Iterable[_messages.AgentStreamEvent]:
        """Append a call's parts to `output_parts`, and return its events.

        A function call's parts leave `results` as they're appended, so `_append_remaining_parts` appends only the rest.
        """
        if self.call_kinds[index] == 'output':
            r = results.output_results[index]
            is_winner = self.final_result is not None and r.call.tool_call_id == self.final_result.tool_call_id
            if is_winner and self.final_result_was_set_externally:
                # Streamed-in winner: record "processed" without claiming it was selected here.
                return self._emit_winning_output(r.call)
            return self._emit_settled_output(r, is_winner=is_winner)
        if index not in results.function_parts:
            return ()
        parts = results.function_parts.pop(index)
        self.output_parts.extend(parts)
        # Under `parallel_ordered_events`, yield the held-back result event here so events
        # stream in emission order; otherwise it was already yielded as the task completed.
        held_back = [results.function_events[index]] if index in results.function_events else []
        return [*held_back, *_tool_availability_events(parts)]

    def _record_completed_results(
        self,
        tasks: list[asyncio.Task[tuple[int, _ToolCallPayload[NodeRunEndT]]]],
        results: _ExhaustiveResults[NodeRunEndT],
    ) -> None:
        """Record payloads of tasks that finished before a sibling failed or the run was cancelled."""
        for task in tasks:
            if task.done() and not task.cancelled() and task.exception() is None:
                index, payload = task.result()
                if index not in results.function_parts and isinstance(payload, tuple):
                    self._record_function_result(payload, index, call=self.tool_calls[index], results=results)
