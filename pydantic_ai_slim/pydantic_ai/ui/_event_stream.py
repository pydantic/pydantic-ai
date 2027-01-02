from __future__ import annotations

import asyncio
import inspect
from abc import ABC, abstractmethod
from collections.abc import AsyncGenerator, AsyncIterator, Awaitable, Callable, Mapping
from contextlib import aclosing
from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING, Any, Generic, Literal, NamedTuple, TypeAlias, TypeVar, cast
from uuid import uuid4

import anyio
from opentelemetry.trace import get_current_span

from pydantic_ai import _utils

from .._instrumentation import record_exception
from ..exceptions import RunCancelled, UserError
from ..messages import (
    _OUTPUT_TOOL_PART_KIND,  # pyright: ignore[reportPrivateUsage]
    INTERRUPTED_TOOL_RETURN_CONTENT,
    AgentStreamEvent,
    CapabilityEvent,
    CapabilityLoadDeltaEvent,
    CompactionPart,
    CustomEvent,
    DeferredToolCallsWaitEndEvent,
    DeferredToolCallsWaitStartEvent,
    DeferredToolRequestsEvent,
    DeferredToolResultsEvent,
    EnqueuedMessagesEvent,
    FilePart,
    FinalResultEvent,
    FunctionToolCallEvent,
    FunctionToolResultEvent,
    ModelResponse,
    ModelResponseEndEvent,
    ModelResponseOrigin,
    ModelResponseRejectedEvent,
    ModelResponseStartEvent,
    ModelSettingsDeltaEvent,
    NativeToolCallPart,
    NativeToolReturnPart,
    OutputToolCallEvent,
    OutputToolResultEvent,
    PartDeltaEvent,
    PartEndEvent,
    PartStartEvent,
    RealtimeInputSpeechEndEvent,
    RealtimeInputSpeechStartEvent,
    RealtimeInputTranscriptionErrorEvent,
    RealtimeOutputSpeechEndEvent,
    RealtimeOutputSpeechStartEvent,
    RealtimeResponseInterruptedEvent,
    RealtimeSessionErrorEvent,
    RealtimeSessionReconnectEvent,
    RealtimeTurnCompleteEvent,
    SpeechPart,
    SpeechPartDelta,
    TextPart,
    TextPartDelta,
    ThinkingPart,
    ThinkingPartDelta,
    ToolAvailabilityDeltaEvent,
    ToolCallEvent,
    ToolCallPart,
    ToolCallPartDelta,
    ToolResultEvent,
    ToolReturnPart,
    ToolUIVisibility,
    UnknownCustomEvent,
)
from ..output import OutputDataT
from ..run import AgentRunResult, AgentRunResultEvent
from ..tools import AgentDepsT
from ._utils import (
    TOOL_INTERRUPTED_BY_ERROR,
    client_response_part,
    client_tool_availability_delta,
    client_tool_return,
    message_with_parts,
    record_tool_ui_visibility,
    record_unloaded_tool_ui_visibilities,
    return_ui_visibility,
    ui_visibility_of,
    warn_client_held_history_with_hidden_tools,
)

if TYPE_CHECKING:
    from starlette.responses import StreamingResponse


SSE_CONTENT_TYPE = 'text/event-stream'
"""Content type header value for Server-Sent Events (SSE)."""

_REJECTED_TOOL_RETURN_CONTENT = 'The response was rejected, so the tool call was not executed.'
"""The content of the synthetic result that answers a tool call of a rejected response."""

DEFAULT_KEEPALIVE_INTERVAL = 15
"""Default seconds of silence before a UI event stream sends a `: keepalive` SSE comment."""


class _PendingToolCall(NamedTuple):
    """A tool call that's been dispatched but not yet completed."""

    kind: Literal['function', 'output']
    tool_name: str


EventT = TypeVar('EventT')
"""Type variable for protocol-specific event types."""

_CallbackArgT = TypeVar('_CallbackArgT')

RunInputT = TypeVar('RunInputT')
"""Type variable for protocol-specific run input types."""

NativeEvent: TypeAlias = AgentStreamEvent | AgentRunResultEvent[Any]
"""Type alias for the native event type, which is either an `AgentStreamEvent` or an `AgentRunResultEvent`."""

_CallbackFunc: TypeAlias = (
    Callable[[_CallbackArgT], None]
    | Callable[[_CallbackArgT], Awaitable[None]]
    | Callable[[_CallbackArgT], AsyncIterator[EventT]]
)

OnCompleteFunc: TypeAlias = _CallbackFunc[AgentRunResult[Any], EventT]
"""Callback function type that receives the `AgentRunResult` of the completed run. Can be sync, async, or an async generator of protocol-specific events."""

OnCancelFunc: TypeAlias = _CallbackFunc[RunCancelled, EventT]
"""Callback function type that receives the `RunCancelled` of the cancelled run. Can be sync, async, or an async generator of protocol-specific events."""


async def dispatch_callback(
    callback: _CallbackFunc[_CallbackArgT, EventT], arg: _CallbackArgT
) -> AsyncGenerator[EventT, None]:
    """Call an `on_complete` or `on_cancel` callback, in whichever form it takes, and yield the events it produces.

    The async iterator the callback returns is closed here, so a consumer that closes this generator finalizes the
    callback's own generator too, rather than leaving it to the event loop's async generator finalizer.
    """
    events: AsyncIterator[EventT]
    if inspect.isasyncgenfunction(callback):
        # Fast path for the common `async def ... yield` form.
        events = callback(arg)
    elif _utils.is_async_callable(callback):
        # `async def ... return None`, or a callable object with a coroutine `__call__`.
        await callback(arg)
        return
    else:
        # A plain callable can still return an async iterator or awaitable that neither
        # `isasyncgenfunction` nor `is_async_callable` detects (a `def` that returns an async
        # generator, or a callable instance whose `__call__` is an async generator). Run it
        # off-thread in case it's blocking-sync, then honour whatever it returned so those
        # `Callable[..., AsyncIterator]` / `Callable[..., Awaitable]` forms aren't silently dropped.
        result = await _utils.run_in_executor(callback, arg)
        if not isinstance(result, AsyncIterator):
            if inspect.isawaitable(result):
                await result
            return
        events = result
    try:
        async for event in events:
            yield event
    finally:
        # Shielded: a cancelled `anyio` scope is level-triggered, so it would cut the callback's cleanup at its first
        # checkpoint when the stream is closed inside one.
        with anyio.CancelScope(shield=True):
            await _utils.aclose_if_supported(events)


@dataclass
class UIEventStream(ABC, Generic[RunInputT, EventT, AgentDepsT, OutputDataT]):
    """Base class for UI event stream transformers.

    This class is responsible for transforming Pydantic AI events into protocol-specific events.
    """

    run_input: RunInputT | None = None
    """The protocol-specific run input object the stream was built from, if any.

    `None` when the stream is used as a standalone encoder, transforming events that reached it
    over a transport of their own — a durable execution workflow, a queue, a websocket fan-out —
    rather than over the HTTP request a [`UIAdapter`][pydantic_ai.ui.UIAdapter] serves. A subclass
    that needs a value the run input carries takes it as a field of its own, overwritten by the run
    input's value when one is given.
    """

    accept: str | None = None
    """The `Accept` header value of the request, used to determine how to encode the protocol-specific events for the streaming response."""

    keepalive_interval: float | None = field(default=DEFAULT_KEEPALIVE_INTERVAL, kw_only=True)
    """Seconds without an event after which the SSE stream sends a `: keepalive` comment, so proxies and load balancers
    don't close a quiet connection. `None` sends none. Only applies when
    [`content_type`][pydantic_ai.ui.UIEventStream.content_type] is SSE."""

    message_id: str = field(default_factory=lambda: str(uuid4()))
    """The message ID to use for the next event."""

    default_ui_visibility: ToolUIVisibility = field(default='public', kw_only=True)
    """What the client is sent for a tool call or return with no `ui_visibility` stamp: see [Tool visibility](../../ui/overview.md#tool-visibility).

    Only unstamped parts take it. A [`UIAdapter`][pydantic_ai.ui.UIAdapter] run sets it to the adapter's
    [`default_ui_visibility`][pydantic_ai.ui.UIAdapter.default_ui_visibility], which it also writes onto the tools
    without a setting, and stamps external and output tools `'public'`. A stream used on its own, with no adapter,
    stamps nothing, so a non-public default here applies to external (frontend) and output tools too: under `'private'`,
    an output tool's call isn't sent, and a frontend tool's call is sent only once the run defers it.
    """

    _call_ui_visibilities: dict[str, ToolUIVisibility] = field(default_factory=dict[str, ToolUIVisibility], init=False)
    """What the client is sent for each tool call seen so far, by `tool_call_id`, for a return without a stamp of its own."""
    _tool_ui_visibilities: dict[str, ToolUIVisibility] = field(default_factory=dict[str, ToolUIVisibility], init=False)
    """The `ui_visibility` stamps seen so far for each function tool, by name, for the names in tool availability records.

    A [`UIAdapter`][pydantic_ai.ui.UIAdapter] run seeds it with the stamps in the run's message history.
    """
    _hidden_part_indices: set[int] = field(default_factory=set[int], init=False)
    """Indices of the streamed parts of the current response the client is sent nothing for."""
    _hidden_calls: dict[str, ToolCallPart] = field(default_factory=dict[str, ToolCallPart], init=False)
    """`'private'` tool calls the client was sent nothing for, by `tool_call_id`, in case one defers."""
    _warns_on_hidden_tools: bool = field(default=False, init=False)
    """Whether to warn the first time a non-public tool part is hidden or redacted; set by an adapter run with client-held history."""

    _closeout_hid_tools: bool = field(default=False, init=False)
    """Whether the error path's closeout hid or redacted a tool result, so the warning goes out after the error."""

    _on_cancel_failed: bool = field(default=False, init=False)
    """Whether the `on_cancel` callback raised, so `on_error` is closing a cancelled run rather than a failed one."""

    _turn: Literal['request', 'response'] | None = None

    _result: AgentRunResult[OutputDataT] | None = None
    _cancelled: RunCancelled | None = None
    _final_result_event: FinalResultEvent | None = None
    _pending_tool_calls: dict[str, _PendingToolCall] = field(default_factory=dict[str, '_PendingToolCall'])
    """Tool calls dispatched but not yet completed, indexed by `tool_call_id`."""
    _open_part: TextPart | ThinkingPart | ToolCallPart | NativeToolCallPart | None = None
    """The message part currently being streamed, if any.

    Assigned once the part's start event has been emitted and cleared on its `PartEndEvent`. Only one
    part is open at a time — a part's end is emitted before the next part's start begins — so a single
    slot covers text, thinking, function/output tool-call, and native tool-call parts alike.

    When the native stream leaves it open, `_end_open_part` closes it, emitting its `*-end` event via
    `handle_part_end`, so the client never sees the part stuck in a streaming state:
    - on error, before `on_error`, mirroring how `_pending_tool_calls` closes dangling dispatched tool
      calls, as a client that aborts at the error chunk (like the AI SDK) otherwise keeps it streaming;
    - on a republished `PartStartEvent` (e.g. from a retried durable activity) that arrives before the
      open part's end, before the new part's start is emitted.
    """
    _open_part_index: int = 0
    """The index of the part tracked by `_open_part`, used to reconstruct its synthetic `PartEndEvent`."""
    _open_part_deltas: list[TextPartDelta | ThinkingPartDelta | ToolCallPartDelta] = field(
        default_factory=list[TextPartDelta | ThinkingPartDelta | ToolCallPartDelta]
    )
    """Deltas used to bring `_open_part` up to date only if a synthetic end event is needed."""
    _open_response_origin: ModelResponseOrigin | None = field(default=None, init=False)
    """The origin of the model response whose start was handled and whose end wasn't yet.

    An end for any other origin is stale, like a superseded durable execution's that arrives after its successor
    started, or one already applied: it must not close what the current response has open.
    """
    _response_tool_calls: dict[str, str] = field(default_factory=dict[str, str], init=False)
    """The tool calls the current model response streamed, by `tool_call_id`, with their tool names.

    Answered by `_end_response` when a `ModelResponseEndEvent` says the response failed or was interrupted, and by
    `_end_rejected_response` when the response is rejected, as the run never executes them. A call the run executes
    is dropped from here when its `ToolCallEvent` arrives.
    """
    _canonical_systems: dict[str, str | None] = field(default_factory=dict[str, str | None], init=False)
    """The `canonical_system` that applies to each provider's parts, from the last part event from that provider.

    Kept after the part's end event, so the metadata a subclass emits for a part after it, such as a tool call's,
    carries it too, as `dump_messages` writes it.
    """

    def new_message_id(self) -> str:
        """Generate and store a new message ID."""
        self.message_id = str(uuid4())
        return self.message_id

    def _record_canonical_system(self, event: PartStartEvent | PartEndEvent) -> None:
        # An unstamped event is recorded too, so a later response without a stamp doesn't inherit an earlier one's.
        if (provider_name := event.part.provider_name) is not None:
            self._canonical_systems[provider_name] = event.canonical_system

    def _canonical_system_for(self, provider_name: str | None) -> str | None:
        """The `canonical_system` to emit beside a part from `provider_name`, if the part's response has one."""
        return self._canonical_systems.get(provider_name) if provider_name is not None else None

    def _record_part_delta(self, event: PartDeltaEvent) -> None:
        if event.index != self._open_part_index:
            return

        match event.delta, self._open_part:
            case TextPartDelta() as delta, TextPart():
                self._open_part_deltas.append(delta)
            case ThinkingPartDelta() as delta, ThinkingPart():
                self._open_part_deltas.append(delta)
            case ToolCallPartDelta() as delta, ToolCallPart() | NativeToolCallPart():
                self._open_part_deltas.append(delta)
            case _:
                pass

    @property
    def response_headers(self) -> Mapping[str, str] | None:
        """Response headers to return to the frontend."""
        return None

    @property
    def cancelled(self) -> RunCancelled | None:
        """The cancellation carrying the run's resumable state, once the stream has ended with a first-party cancellation."""
        return self._cancelled

    @property
    def content_type(self) -> str:
        """Get the content type for the event stream, compatible with the `Accept` header value.

        By default, this returns the Server-Sent Events content type (`text/event-stream`).
        If a subclass supports other types as well, it should consider `self.accept` in [`encode_event()`][pydantic_ai.ui.UIEventStream.encode_event] and return the resulting content type.
        """
        return SSE_CONTENT_TYPE

    @abstractmethod
    def encode_event(self, event: EventT) -> str:
        """Encode a protocol-specific event as a string."""
        raise NotImplementedError

    def encode_stream(self, stream: AsyncIterator[EventT]) -> AsyncGenerator[str, None]:
        """Encode a stream of protocol-specific events as strings according to the `Accept` header value.

        While the stream is quiet, an SSE stream also yields a `: keepalive` comment every
        [`keepalive_interval`][pydantic_ai.ui.UIEventStream.keepalive_interval] seconds.

        With keepalives on:

        - If you stop iterating early, `aclose()` the returned stream, so `stream` and the keepalive task shut down.
        - `stream` is iterated in the keepalive task. If you've already started iterating it and it holds a cancel
          scope across its `yield`s, set `keepalive_interval=None`.
        """
        keepalive_interval = self.keepalive_interval
        if keepalive_interval is not None and keepalive_interval <= 0:
            raise UserError(f'`keepalive_interval` must be positive or `None`, got {keepalive_interval!r}.')
        if keepalive_interval is None or self.content_type != SSE_CONTENT_TYPE:
            return (self.encode_event(event) async for event in stream)
        return self._encode_with_keepalive(stream, keepalive_interval)

    async def _encode_with_keepalive(self, stream: AsyncIterator[EventT], interval: float) -> AsyncGenerator[str, None]:
        try:
            asyncio.get_running_loop()
        except RuntimeError:
            # Not on asyncio (e.g. Trio): the pump below needs an asyncio task, so encode without keepalives.
            async for event in stream:
                yield self.encode_event(event)
            return
        # One task pulls `stream` for its whole life, so the idle timeout never cancels a pull halfway, and the
        # source's cancel scopes are always entered and exited by the same task. This assumes the source wasn't
        # started before it was passed here. A cancelled `Queue.get()` leaves its item queued, so a timeout racing a
        # new event doesn't lose it.
        queue: asyncio.Queue[EventT | _utils.Unset] = asyncio.Queue()  # noqa: TID251  (asyncio-only path; needs `join()`)

        async def pump() -> None:
            try:
                async for event in stream:
                    queue.put_nowait(event)
                    await queue.join()  # pull the next event only when the consumer asks, as a plain `async for` does
            finally:
                try:
                    # A cancel can land in `join()`, outside `stream`, so close it here to run its cleanup.
                    await _utils.aclose_if_supported(stream)
                finally:
                    queue.put_nowait(_utils.UNSET)  # end of stream; `None` can be an event

        pump_task = _utils.ScopedTask(pump())
        pump_task.task.set_name('pydantic-ai-ui-keepalive-pump')
        try:
            while True:
                event: EventT | _utils.Unset = _utils.UNSET
                with anyio.move_on_after(interval) as idle:
                    event = await queue.get()
                # Yield outside the cancel scope, which must not span a `yield`.
                if idle.cancelled_caught:
                    yield ': keepalive\n\n'
                    continue
                if isinstance(event, _utils.Unset):
                    break
                yield self.encode_event(event)
                queue.task_done()
        finally:
            # In a cancelled `anyio` scope (a client disconnect), `wait()` passes that cancellation on as a cancel of the
            # pump's own scope, so shielded cleanup in the run finishes as it did when the run was iterated in this
            # task. Every other exit cancels the pump natively, once.
            if not _utils.in_cancelled_anyio_scope():
                pump_task.task.cancel()
            await pump_task.wait()
        pump_task.task.result()  # re-raise an error from `stream`

    def streaming_response(self, stream: AsyncIterator[EventT]) -> StreamingResponse:
        """Generate a streaming response from a stream of protocol-specific events."""
        try:
            from starlette.responses import StreamingResponse
        except ImportError as e:  # pragma: no cover
            raise ImportError(
                'Please install the `starlette` package to use the `streaming_response()` method, '
                'you can use the `ui` optional group — `pip install "pydantic-ai-slim[ui]"`'
            ) from e

        return StreamingResponse(
            self.encode_stream(stream),
            headers=self.response_headers,
            media_type=self.content_type,
        )

    async def transform_stream(
        self,
        stream: AsyncIterator[NativeEvent],
        on_complete: OnCompleteFunc[EventT] | None = None,
        on_cancel: OnCancelFunc[EventT] | None = None,
    ) -> AsyncIterator[EventT]:
        """Transform a stream of Pydantic AI events into protocol-specific events.

        This method dispatches to specific hooks and `handle_*` methods that subclasses can override:
        - [`before_stream()`][pydantic_ai.ui.UIEventStream.before_stream]
        - [`after_stream()`][pydantic_ai.ui.UIEventStream.after_stream]
        - [`on_cancelled()`][pydantic_ai.ui.UIEventStream.on_cancelled]
        - [`on_error()`][pydantic_ai.ui.UIEventStream.on_error]
        - [`before_request()`][pydantic_ai.ui.UIEventStream.before_request]
        - [`after_request()`][pydantic_ai.ui.UIEventStream.after_request]
        - [`before_response()`][pydantic_ai.ui.UIEventStream.before_response]
        - [`after_response()`][pydantic_ai.ui.UIEventStream.after_response]
        - [`handle_event()`][pydantic_ai.ui.UIEventStream.handle_event]

        Args:
            stream: The stream of Pydantic AI events to transform.
            on_complete: Optional callback function called when the agent run completes successfully.
                The callback receives the completed [`AgentRunResult`][pydantic_ai.agent.AgentRunResult] and can optionally yield additional protocol-specific events.
            on_cancel: Optional callback function called when the agent run ends in first-party cancellation.
                The callback receives the [`RunCancelled`][pydantic_ai.exceptions.RunCancelled], making this the place to persist `cancelled.all_messages()`, and can optionally yield additional protocol-specific events.
        """
        async for e in self.before_stream():
            yield e

        # Each generator this method forwards from is closed here, so a consumer that abandons the stream unwinds
        # them before the source stream is closed, rather than leaving them to the event loop's async generator
        # finalizer. `events` is closed in `finally`, outside the `except`: an error an `on_complete` generator's
        # cleanup raises when the consumer closes the stream can't be sent to the consumer, so it propagates.
        events = self._transform_events(stream, on_complete)
        try:
            async for e in events:
                yield e
        except Exception as exc:  # `exc` to avoid shadowing by `async for e in` below
            # Classify on the exception itself, not `from_cancellation()`: external cancellation is a
            # `CancelledError` (a `BaseException`) that never reaches this `except Exception` block, so
            # the only cancellation seen here is a first-party `RunCancelled`. Chain-walking would
            # misread an ordinary error raised while handling a nested `RunCancelled` (Python sets
            # `__context__` implicitly) as a cancellation, hiding the failure from the client.
            cancelled = exc if isinstance(exc, RunCancelled) else None
            async with aclosing(self._close_interrupted(cancelled=cancelled is not None)) as closeout:
                async for e in closeout:
                    yield e

            async with aclosing(self._closing_events(exc, cancelled, on_cancel)) as closing_events:
                async for e in closing_events:
                    yield e
            if self._closeout_hid_tools:
                # Warned only now, so a warning raised as an error can't take the place of the run's own error.
                self._warn_once_on_hidden_tools()
        finally:
            await _utils.aclose_all((events, stream))

        async for e in self._turn_to(None):
            yield e

        async for e in self.after_stream():
            yield e

    async def _transform_events(
        self, stream: AsyncIterator[NativeEvent], on_complete: OnCompleteFunc[EventT] | None
    ) -> AsyncGenerator[EventT, None]:
        """Forward each event to `handle_event`, keeping the state the error path in `transform_stream` closes."""
        async for event in stream:
            async with aclosing(self._before_handle_event(event, on_complete)) as before_events:
                async for e in before_events:
                    yield e

            delta_recorded = False
            async for e in self.handle_event(event):
                if isinstance(event, PartDeltaEvent) and not delta_recorded:
                    self._record_part_delta(event)
                    delta_recorded = True
                yield e
            if isinstance(event, PartDeltaEvent) and not delta_recorded:
                self._record_part_delta(event)

            async with aclosing(self._after_handle_event(event)) as after_events:
                async for e in after_events:
                    yield e

    async def _after_handle_event(self, event: NativeEvent) -> AsyncGenerator[EventT, None]:
        """Fire the turn hooks `event` implies, and record what the error path needs, after `handle_event` saw it."""
        match event:
            case ModelResponseRejectedEvent():
                # The response that takes the rejected one's place starts a turn of its own.
                async for e in self._turn_to(None):
                    yield e
            case PartStartEvent():
                self._record_part_start(event)
            case _:
                pass

    async def _before_handle_event(
        self, event: NativeEvent, on_complete: OnCompleteFunc[EventT] | None
    ) -> AsyncGenerator[EventT, None]:
        """Fire the turn hooks `event` implies, and record what the error path needs, before `handle_event` sees it."""
        match event:
            case ModelResponseStartEvent() | ModelResponseEndEvent() | ModelResponseRejectedEvent():
                async for e in self._before_response_event(event):
                    yield e
            case PartStartEvent():
                # A republished start (e.g. a retried durable activity) can arrive while the previous part is still open.
                async for e in self._end_open_part():
                    yield e
                async for e in self._turn_to('response'):
                    yield e
                self._record_canonical_system(event)
            case PartEndEvent():
                self._record_canonical_system(event)
                # Only one part is open at a time, so this end is for `_open_part` (or it's already
                # `None` for a part kind that isn't tracked); clearing unconditionally is safe either way.
                self._open_part = None
                self._open_part_deltas.clear()
            case ToolCallEvent():
                self._record_tool_call(event)
                async for e in self._turn_to('request'):
                    yield e
            case AgentRunResultEvent():
                async with aclosing(self._finish_run(event, on_complete)) as finish_events:
                    async for e in finish_events:
                        yield e
            case FinalResultEvent():
                self._final_result_event = event
            case ToolResultEvent():
                tool_call_id = event.part.tool_call_id
                self._pending_tool_calls.pop(tool_call_id, None)
            case _:
                pass

    async def _before_response_event(
        self, event: ModelResponseStartEvent | ModelResponseEndEvent | ModelResponseRejectedEvent
    ) -> AsyncGenerator[EventT, None]:
        """Fire the turn hooks of a response boundary or rejection, before `handle_event` sees it."""
        match event:
            case ModelResponseStartEvent():
                async for e in self._start_response():
                    yield e
                self._open_response_origin = event.origin
            case ModelResponseEndEvent():
                if event.origin != self._open_response_origin:
                    return
                self._open_response_origin = None
                async for e in self._end_response(event):
                    yield e
            # The cases cover the event union, so the match never falls through.
            case ModelResponseRejectedEvent():  # pragma: no branch
                async for e in self._end_rejected_response(event):
                    yield e

    async def _finish_run(
        self, event: AgentRunResultEvent[Any], on_complete: OnCompleteFunc[EventT] | None
    ) -> AsyncGenerator[EventT, None]:
        result = cast(AgentRunResult[OutputDataT], event.result)
        self._result = result

        async for e in self._turn_to(None):
            yield e

        async with aclosing(self._dispatch_on_complete(on_complete, result)) as complete_events:
            async for e in complete_events:
                yield e

    def _record_tool_call(self, event: ToolCallEvent) -> None:
        tool_call_id = event.part.tool_call_id
        # The run executes the call, so it gets a real result: a later rejected response mustn't answer it again, as
        # it would in a stream without response boundaries, which never clears `_response_tool_calls`.
        self._response_tool_calls.pop(tool_call_id, None)
        if ui_visibility_of(event.part, call_visibility=None, default=self.default_ui_visibility) == 'private':
            # The client was sent nothing for the call, so the error path has nothing to close.
            return
        kind: Literal['function', 'output'] = 'output' if isinstance(event, OutputToolCallEvent) else 'function'
        self._pending_tool_calls[tool_call_id] = _PendingToolCall(kind, event.part.tool_name)
        if kind == 'output':
            # The output tool call is now tracked in `_pending_tool_calls`,
            # so the `FinalResultEvent` backup used by the error path is no longer needed.
            self._final_result_event = None

    def _record_part_start(self, event: PartStartEvent) -> None:
        # Mark the part open only after its start event has been emitted, so a start hook that
        # raises mid-emit doesn't leave the error path closing a part the client never saw.
        if (
            isinstance(event.part, (TextPart, ThinkingPart, ToolCallPart, NativeToolCallPart))
            and event.index not in self._hidden_part_indices
        ):
            self._open_part = event.part
            self._open_part_index = event.index
            self._open_part_deltas.clear()
        if isinstance(event.part, ToolCallPart):
            self._response_tool_calls[event.part.tool_call_id] = event.part.tool_name

    async def _start_response(self) -> AsyncGenerator[EventT, None]:
        """Open a response turn for the model response a `ModelResponseStartEvent` starts.

        Unlike `_turn_to`, this opens a new turn even when a response turn is already open, as each model
        response is a turn of its own, like a response that replaces another one at the same request step.
        """
        async for e in self._end_open_part():
            yield e
        self._response_tool_calls.clear()
        if self._turn == 'response':
            async for e in self.after_response():
                yield e
            self._turn = None
        async for e in self._turn_to('response'):
            yield e

    async def _end_response(self, event: ModelResponseEndEvent) -> AsyncGenerator[EventT, None]:
        """Close what a model response that didn't complete left open, when its `ModelResponseEndEvent` arrives.

        The open part is ended. A failed or interrupted response's tool calls are answered too, as the run won't
        execute them: an `'interrupted'` result for an interrupted response, and a `'failed'` one for a failed
        response, like the results the error path closes dispatched tool calls with. A superseded response's tool
        calls are left alone: its successor streams the same attempt again.
        """
        if event.status == 'complete':
            return
        if event.response is not None:
            self._restamp_response_tool_calls(event.response)
        # Through `handle_event`, as the ends the model streams are, so what a protocol adds to those applies.
        if (end := self._pop_open_part_end()) is not None:
            async for e in self.handle_event(end):
                yield e
        if event.status == 'superseded':
            return
        async for e in self._answer_response_tool_calls(cancelled=event.status == 'interrupted'):
            yield e

    def _restamp_response_tool_calls(self, response: ModelResponse) -> None:
        """Take each of the response's tool calls by its final name and `ui_visibility`, not the ones it started with.

        A name streamed in pieces can first match another tool, and the parts manager stamps a call again from the
        tool its grown name names, which the response's parts carry. A call that turns out `'private'` is sent
        nothing more: its open part's end and its closing result are withheld.
        """
        for part in response.parts:
            if not isinstance(part, ToolCallPart) or part.tool_call_id not in self._response_tool_calls:
                continue
            self._response_tool_calls[part.tool_call_id] = part.tool_name
            if ui_visibility_of(part, call_visibility=None, default=self.default_ui_visibility) != 'private':
                continue
            self._call_ui_visibilities[part.tool_call_id] = 'private'
            open_part = self._open_part
            if isinstance(open_part, ToolCallPart) and open_part.tool_call_id == part.tool_call_id:
                self._hidden_part_indices.add(self._open_part_index)

    async def _answer_response_tool_calls(
        self, *, cancelled: bool, content: str | None = None
    ) -> AsyncGenerator[EventT, None]:
        """Answer the tool calls of a response the run won't execute them from, with a synthetic result each."""
        tool_calls, self._response_tool_calls = self._response_tool_calls, {}
        for tool_call_id, tool_name in tool_calls.items():
            kind: Literal['function', 'output'] = 'function'
            if self._final_result_event is not None and self._final_result_event.tool_call_id == tool_call_id:
                kind = 'output'
                self._final_result_event = None
            self._pending_tool_calls.pop(tool_call_id, None)
            async for e in self._turn_to('request'):
                yield e
            async for e in self._interrupted_tool_result(
                tool_call_id, kind, tool_name, cancelled=cancelled, content=content
            ):
                yield e

    async def _end_open_part(self) -> AsyncGenerator[EventT, None]:
        """End the message part tracked as open, if any, with a synthetic `PartEndEvent`.

        Used when the native stream left the part open: the stream errored mid-part, or a part's
        start was republished (e.g. by a retried durable activity) before the open part's end.
        """
        if (end := self._pop_open_part_end()) is not None:
            async for e in self.handle_part_end(end):
                yield e

    async def _close_interrupted(self, *, cancelled: bool) -> AsyncGenerator[EventT, None]:
        """Close the open part and the pending tool calls that the stream's error interrupted."""
        # Close the open message part before emitting the error, so a client that aborts at the
        # error chunk (like the AI SDK) doesn't leave it stuck in a streaming state. This comes
        # first: it's a response-side event, whereas the tool-call cleanup below turns to the
        # request side, and everything after the error chunk is dropped.
        async for e in self._end_open_part():
            yield e

        # Close any pending tool calls before emitting the error,
        # so the UI doesn't show them as still running.

        # Pending output-tool call (stored via FinalResultEvent if the call event hasn't fired yet)
        if (
            self._final_result_event
            and (tool_call_id := self._final_result_event.tool_call_id)
            and (tool_name := self._final_result_event.tool_name)
        ):
            self._final_result_event = None
            # A call the client was sent nothing for has nothing to close.
            if self._call_ui_visibilities.get(tool_call_id, self.default_ui_visibility) != 'private':
                self._pending_tool_calls[tool_call_id] = _PendingToolCall('output', tool_name)

        # Pending tool calls
        for tool_call_id, (kind, tool_name) in self._pending_tool_calls.items():
            async for e in self._turn_to('request'):
                yield e
            async for e in self._interrupted_tool_result(tool_call_id, kind, tool_name, cancelled=cancelled):
                yield e
        self._pending_tool_calls.clear()

    def _apply_open_part_deltas(
        self, part: TextPart | ThinkingPart | ToolCallPart | NativeToolCallPart
    ) -> TextPart | ThinkingPart | ToolCallPart | NativeToolCallPart:
        """`part` brought up to date with the recorded deltas, for the synthetic end event `_pop_open_part_end` builds."""
        for delta in self._open_part_deltas:
            # Synthetic cleanup must not replace the original stream error.
            try:
                match delta, part:
                    case TextPartDelta() as text_delta, TextPart():
                        part = text_delta.apply(part)
                    case ThinkingPartDelta() as thinking_delta, ThinkingPart():
                        part = thinking_delta.apply(part)
                    case ToolCallPartDelta() as tool_delta, ToolCallPart() | NativeToolCallPart():
                        part = tool_delta.apply(part)
                    case _:
                        pass
            except Exception:
                pass
        return part

    async def _interrupted_tool_result(
        self,
        tool_call_id: str,
        kind: Literal['function', 'output'],
        tool_name: str,
        *,
        cancelled: bool,
        content: str | None = None,
    ) -> AsyncIterator[EventT]:
        """Handle the synthetic result that closes a pending tool call the run won't execute, with `content` if given."""
        # A cancelled run's pending calls were interrupted, not failed: `'interrupted'` keeps
        # the closeout honest on reload (a `'failed'` closeout would tell the model the tool
        # errored) and matches how cancellation records tool calls in message history.
        if content is None:
            content = INTERRUPTED_TOOL_RETURN_CONTENT if cancelled else TOOL_INTERRUPTED_BY_ERROR
        error_part = ToolReturnPart(
            tool_call_id=tool_call_id,
            tool_name=tool_name,
            content=content,
            tool_kind=_OUTPUT_TOOL_PART_KIND if kind == 'output' else None,
            outcome='interrupted' if cancelled else 'failed',
        )
        client_part = client_tool_return(
            error_part, return_ui_visibility(error_part, self._call_ui_visibilities, self.default_ui_visibility)
        )
        if client_part is None:
            # Only calls the client was sent are pending, but a `'private'` call that reuses a pending call's
            # `tool_call_id` takes over that id's visibility, so its closing result is hidden too.
            return
        if client_part is not error_part:
            self._closeout_hid_tools = True
        handler = (
            self.handle_output_tool_result(OutputToolResultEvent(client_part))
            if kind == 'output'
            else self.handle_function_tool_result(FunctionToolResultEvent(client_part))
        )
        async for e in handler:
            yield e

    async def _closing_events(
        self, exc: Exception, cancelled: RunCancelled | None, on_cancel: OnCancelFunc[EventT] | None
    ) -> AsyncGenerator[EventT, None]:
        """The events that end a stream `exc` interrupted: `on_error`'s, or for a cancellation, `on_cancel`'s then `on_cancelled`'s.

        An exception `on_cancel` raises goes to `on_error` in place of `on_cancelled`, as one `on_complete` raises does.
        """
        if cancelled is None:
            closing = self.on_error(exc)
        else:
            self._cancelled = cancelled
            callback_error: Exception | None = None
            if on_cancel is not None:
                cancel_events = dispatch_callback(on_cancel, cancelled)
                try:
                    async for e in cancel_events:
                        yield e
                except Exception as error:
                    self._record_callback_error(error)
                    self._on_cancel_failed = True
                    callback_error = error
                finally:
                    # Closed outside the `except`: an error its cleanup raises when the consumer closes the stream
                    # can't be sent to the consumer as `on_error`'s events, so it propagates from `aclose()`.
                    await cancel_events.aclose()
            closing = self.on_cancelled(cancelled) if callback_error is None else self.on_error(callback_error)
        # `on_error` and `on_cancelled` are typed as async iterators, so `aclosing` can't take them, but an override's
        # generator still has to be closed here when the consumer closes the stream, not by the event loop's finalizer.
        try:
            async for e in closing:
                yield e
        finally:
            await _utils.aclose_if_supported(closing)

    async def _dispatch_on_complete(
        self, on_complete: OnCompleteFunc[EventT] | None, result: AgentRunResult[Any]
    ) -> AsyncGenerator[EventT, None]:
        if on_complete is None:
            return
        try:
            async with aclosing(dispatch_callback(on_complete, result)) as events:
                async for event in events:
                    yield event
        except Exception as complete_error:
            self._record_callback_error(complete_error)
            raise

    @staticmethod
    def _record_callback_error(error: Exception) -> None:
        """Record an exception `on_complete` or `on_cancel` raised on the span that's current now, as its type only.

        The agent run's span has already ended, so that's the HTTP request's span on an instrumented server; `on_error`
        only tells the client. The stream doesn't know the run's `include_content` setting, and the message can quote
        the run's output or messages, so only the exception's type is recorded.
        """
        record_exception(get_current_span(), error, include_content=False, escaped=False)

    async def _end_rejected_response(self, event: ModelResponseRejectedEvent) -> AsyncIterator[EventT]:
        """End the part a rejected response left open, answer its tool calls, and forget its final result.

        The end goes through `handle_event`, as the ends the model streams do, so what a protocol adds to those applies.
        The run won't execute the tool calls of a rejected response, so each gets a `'failed'` result, or a client
        that runs its frontend tools would run them. A response cut short answered its calls at its end already. As
        at a response's end, the calls are taken by their final name and stamp first, so one whose name grew into a
        `'private'` tool's gets neither its end nor a result.
        """
        self._restamp_response_tool_calls(event.response)
        if (end := self._pop_open_part_end()) is not None:
            async for e in self.handle_event(end):
                yield e
        async for e in self._answer_response_tool_calls(cancelled=False, content=_REJECTED_TOOL_RETURN_CONTENT):
            yield e
        self._final_result_event = None

    def _pop_open_part_end(self) -> PartEndEvent | None:
        """The end of the part the stream left open, if any, with the deltas it received so far; it's no longer open."""
        if (part := self._open_part) is None:
            return None
        part = self._apply_open_part_deltas(part)
        self._open_part = None
        self._open_part_deltas.clear()
        return PartEndEvent(index=self._open_part_index, part=part)

    async def _turn_to(self, to_turn: Literal['request', 'response'] | None) -> AsyncIterator[EventT]:
        """Fire hooks when turning from request to response or vice versa."""
        if to_turn == self._turn:
            return

        if self._turn == 'request':
            async for e in self.after_request():
                yield e
        elif self._turn == 'response':
            async for e in self.after_response():
                yield e

        self._turn = to_turn

        if to_turn == 'request':
            async for e in self.before_request():
                yield e
        elif to_turn == 'response':
            async for e in self.before_response():
                yield e

    async def handle_event(self, event: NativeEvent) -> AsyncIterator[EventT]:
        """Transform a Pydantic AI event into one or more protocol-specific events.

        This method dispatches to specific `handle_*` methods based on event type:

        - [`PartStartEvent`][pydantic_ai.messages.PartStartEvent] -> [`handle_part_start()`][pydantic_ai.ui.UIEventStream.handle_part_start]
        - [`PartDeltaEvent`][pydantic_ai.messages.PartDeltaEvent] -> `handle_part_delta`
        - [`PartEndEvent`][pydantic_ai.messages.PartEndEvent] -> `handle_part_end`
        - [`FinalResultEvent`][pydantic_ai.messages.FinalResultEvent] -> `handle_final_result`
        - [`EnqueuedMessagesEvent`][pydantic_ai.messages.EnqueuedMessagesEvent] -> `handle_enqueued_messages`
        - [`FunctionToolCallEvent`][pydantic_ai.messages.FunctionToolCallEvent] -> `handle_function_tool_call`
        - [`FunctionToolResultEvent`][pydantic_ai.messages.FunctionToolResultEvent] -> `handle_function_tool_result`
        - [`ToolAvailabilityDeltaEvent`][pydantic_ai.messages.ToolAvailabilityDeltaEvent] -> `handle_tool_availability_delta`
        - [`CapabilityLoadDeltaEvent`][pydantic_ai.messages.CapabilityLoadDeltaEvent] -> `handle_capability_load_delta`
        - [`ModelSettingsDeltaEvent`][pydantic_ai.messages.ModelSettingsDeltaEvent] -> `handle_model_settings_delta`
        - [`OutputToolCallEvent`][pydantic_ai.messages.OutputToolCallEvent] -> `handle_output_tool_call`
        - [`OutputToolResultEvent`][pydantic_ai.messages.OutputToolResultEvent] -> `handle_output_tool_result`
        - [`DeferredToolRequestsEvent`][pydantic_ai.messages.DeferredToolRequestsEvent] -> `handle_deferred_tool_requests`
        - [`DeferredToolResultsEvent`][pydantic_ai.messages.DeferredToolResultsEvent] -> `handle_deferred_tool_results`
        - [`DeferredToolCallsWaitStartEvent`][pydantic_ai.messages.DeferredToolCallsWaitStartEvent] -> `handle_deferred_tool_calls_wait_start`
        - [`DeferredToolCallsWaitEndEvent`][pydantic_ai.messages.DeferredToolCallsWaitEndEvent] -> `handle_deferred_tool_calls_wait_end`
        - [`ModelResponseStartEvent`][pydantic_ai.messages.ModelResponseStartEvent] -> `handle_model_response_start`
        - [`ModelResponseEndEvent`][pydantic_ai.messages.ModelResponseEndEvent] -> `handle_model_response_end`
        - [`ModelResponseRejectedEvent`][pydantic_ai.messages.ModelResponseRejectedEvent] -> `handle_model_response_rejected`
        - [`CustomEvent`][pydantic_ai.messages.CustomEvent] -> `handle_custom_event`
        - [`CapabilityEvent`][pydantic_ai.messages.CapabilityEvent] -> `handle_capability_event`
        - [`AgentRunResultEvent`][pydantic_ai.run.AgentRunResultEvent] -> `handle_run_result`

        Tool calls and returns reach those methods as the client is to be sent them, by their `ui_visibility`
        stamp: nothing for a `'private'` tool, and a placeholder instead of a `'redacted'` tool's result. A result
        event's `content`, from [`ToolReturn.content`][pydantic_ai.messages.ToolReturn], is user-channel content
        that `ui_visibility` doesn't cover, so a result event that is sent carries it as the tool sent it; a
        `'private'` tool's result event isn't sent at all. The built-in adapters never send a result event's
        `content`. See [Tool visibility](../../ui/overview.md#tool-visibility).

        Subclasses are encouraged to override the individual `handle_*` methods rather than this one.
        If you need specific behavior for all events, make sure you call the super method.
        """
        if isinstance(event, DeferredToolRequestsEvent):
            async for e in self._show_deferred_hidden_calls(event):
                yield e
        client_event = self._client_event(event)
        if client_event is not event and not isinstance(event, ToolAvailabilityDeltaEvent):
            # The event changed, so a non-public tool part was hidden or redacted.
            self._warn_once_on_hidden_tools()
        if client_event is None:
            return
        if (handler := self._dispatch_event(client_event)) is None:
            return
        async for e in handler:
            yield e

    def _warn_once_on_hidden_tools(self) -> None:
        """Warn, the first time the stream hides or redacts a tool part, that the client holds the history."""
        if self._warns_on_hidden_tools:
            self._warns_on_hidden_tools = False
            warn_client_held_history_with_hidden_tools(stacklevel=3)

    def _client_event(self, event: NativeEvent) -> NativeEvent | None:
        """`event` as the client is to be sent it, by the `ui_visibility` of the tool part it carries; `None` for nothing."""
        match event:
            case PartStartEvent():
                return self._client_part_start(event)
            case PartDeltaEvent() | PartEndEvent():
                return None if event.index in self._hidden_part_indices else event
            case FunctionToolCallEvent() | OutputToolCallEvent():
                record_tool_ui_visibility(self._tool_ui_visibilities, event.part.tool_name, event.part.ui_visibility)
                if client_response_part(event.part, self._call_ui_visibilities, self.default_ui_visibility) is None:
                    self._hidden_calls[event.part.tool_call_id] = event.part
                    return None
                return event
            case FunctionToolResultEvent() | OutputToolResultEvent():
                record_tool_ui_visibility(self._tool_ui_visibilities, event.part.tool_name, event.part.ui_visibility)
                part = client_tool_return(
                    event.part, return_ui_visibility(event.part, self._call_ui_visibilities, self.default_ui_visibility)
                )
                if part is None:
                    return None
                return event if part is event.part else replace(event, part=part)
            case ModelResponseEndEvent(response=ModelResponse() as response):
                return self._client_response_end(event, response)
            case CapabilityLoadDeltaEvent():
                record_unloaded_tool_ui_visibilities(self._tool_ui_visibilities, event.part)
                return event
            case ToolAvailabilityDeltaEvent():
                # A removal stays on the server; a reveal goes out without a `'private'` tool's name, which is no more
                # the client's than its calls.
                delta = client_tool_availability_delta(
                    event.part, self._tool_ui_visibilities, self.default_ui_visibility
                )
                if delta is None:
                    return None
                return event if delta is event.part else replace(event, part=delta)
            case _:
                return event

    def _client_response_end(self, event: ModelResponseEndEvent, response: ModelResponse) -> ModelResponseEndEvent:
        """A `ModelResponseEndEvent` as the client is to be sent it, its response without the tool parts it isn't shown."""
        parts = [
            shown
            for part in response.parts
            if (shown := client_response_part(part, self._call_ui_visibilities, self.default_ui_visibility)) is not None
        ]
        shown_response = message_with_parts(response, parts) or replace(response, parts=[])
        return event if shown_response is response else replace(event, response=shown_response)

    def _client_part_start(self, event: PartStartEvent) -> PartStartEvent | None:
        """A `PartStartEvent` as the client is to be sent it, recording whether the part's later events are hidden."""
        shown = client_response_part(event.part, self._call_ui_visibilities, self.default_ui_visibility)
        if shown is None:
            self._hidden_part_indices.add(event.index)
            return None
        self._hidden_part_indices.discard(event.index)
        return event if shown is event.part else replace(event, part=shown)

    async def _show_deferred_hidden_calls(self, event: DeferredToolRequestsEvent) -> AsyncIterator[EventT]:
        """Send the client the `'private'` calls that deferred, which the agent run now stamps `'redacted'`.

        The client was sent nothing for them while they streamed, but now it has to see the calls it is asked to
        approve or answer.
        """
        for call in [*event.requests.calls, *event.requests.approvals]:
            if self._hidden_calls.pop(call.tool_call_id, None) is None:
                continue
            self._call_ui_visibilities[call.tool_call_id] = 'redacted'
            # Now that the client was sent the call, the error path has to close it.
            self._pending_tool_calls[call.tool_call_id] = _PendingToolCall('function', call.tool_name)
            async for e in self.handle_part_start(PartStartEvent(index=0, part=call)):
                yield e
            async for e in self.handle_part_end(PartEndEvent(index=0, part=call)):
                yield e
            async for e in self.handle_function_tool_call(FunctionToolCallEvent(call, args_valid=True)):
                yield e

    def _dispatch_event(self, event: NativeEvent) -> AsyncIterator[EventT] | None:  # noqa: C901
        """Call the `handle_*` method for `event`, or return `None` when `handle_event` forwards nothing for it."""
        match event:
            case PartStartEvent():
                return self.handle_part_start(event)
            case PartDeltaEvent():
                return self.handle_part_delta(event)
            case PartEndEvent():
                return self.handle_part_end(event)
            case FinalResultEvent():
                return self.handle_final_result(event)
            case EnqueuedMessagesEvent():
                return self.handle_enqueued_messages(event)
            case FunctionToolCallEvent():
                return self.handle_function_tool_call(event)
            case FunctionToolResultEvent():
                return self.handle_function_tool_result(event)
            case ToolAvailabilityDeltaEvent():
                return self.handle_tool_availability_delta(event)
            case CapabilityLoadDeltaEvent():
                return self.handle_capability_load_delta(event)
            case ModelSettingsDeltaEvent():
                return self.handle_model_settings_delta(event)
            case OutputToolCallEvent():
                return self.handle_output_tool_call(event)
            case OutputToolResultEvent():
                return self.handle_output_tool_result(event)
            case DeferredToolRequestsEvent():
                return self.handle_deferred_tool_requests(event)
            case DeferredToolResultsEvent():
                return self.handle_deferred_tool_results(event)
            case DeferredToolCallsWaitStartEvent():
                return self.handle_deferred_tool_calls_wait_start(event)
            case DeferredToolCallsWaitEndEvent():
                return self.handle_deferred_tool_calls_wait_end(event)
            case ModelResponseRejectedEvent():
                return self.handle_model_response_rejected(event)
            case CustomEvent():
                # Checked here rather than in each protocol's handler so that `ui=False` holds for
                # third-party adapters too, and so an adapter overriding `handle_custom_event` can't
                # forward an event the application declared server-side only.
                #
                # An unknown event is one whose class this process never imported, so its `ui` says
                # nothing about what the application declared: the flag lives on the class, not on
                # the wire. Forwarding it would leak the payload of an event that may well have been
                # declared `ui=False` where it was emitted, so the unresolved case fails closed.
                # Import the modules defining your events in the process that serves the frontend.
                if event.ui and not isinstance(event, UnknownCustomEvent):
                    return self.handle_custom_event(event)
            case CapabilityEvent():
                return self.handle_capability_event(event)
            case AgentRunResultEvent():
                return self.handle_run_result(event)
            case ModelResponseStartEvent():
                # After the turn hooks it implies: see `_before_handle_event`.
                return self.handle_model_response_start(event)
            case ModelResponseEndEvent():
                # After the closing of a response that didn't complete: see `_before_handle_event`.
                return self.handle_model_response_end(event)
            case (
                RealtimeTurnCompleteEvent()
                | RealtimeInputSpeechStartEvent()
                | RealtimeInputSpeechEndEvent()
                | RealtimeOutputSpeechStartEvent()
                | RealtimeOutputSpeechEndEvent()
                | RealtimeResponseInterruptedEvent()
                | RealtimeInputTranscriptionErrorEvent()
                | RealtimeSessionReconnectEvent()
                | RealtimeSessionErrorEvent()
            ):  # pragma: no cover
                # This spells out `RealtimeSessionEvent`: class patterns cannot reference a union alias,
                # and a guarded `isinstance` arm prevents pyright from proving this match exhaustive.
                # Realtime session events don't flow through UI event streams.
                pass
            case _:
                pass
        return None

    async def handle_part_start(self, event: PartStartEvent) -> AsyncIterator[EventT]:  # noqa: C901
        """Handle a `PartStartEvent`.

        This method dispatches to specific `handle_*` methods based on part type:

        - [`TextPart`][pydantic_ai.messages.TextPart] -> [`handle_text_start()`][pydantic_ai.ui.UIEventStream.handle_text_start]
        - [`ThinkingPart`][pydantic_ai.messages.ThinkingPart] -> [`handle_thinking_start()`][pydantic_ai.ui.UIEventStream.handle_thinking_start]
        - [`ToolCallPart`][pydantic_ai.messages.ToolCallPart] -> [`handle_tool_call_start()`][pydantic_ai.ui.UIEventStream.handle_tool_call_start]
        - [`NativeToolCallPart`][pydantic_ai.messages.NativeToolCallPart] -> [`handle_builtin_tool_call_start()`][pydantic_ai.ui.UIEventStream.handle_builtin_tool_call_start]
        - [`NativeToolReturnPart`][pydantic_ai.messages.NativeToolReturnPart] -> [`handle_builtin_tool_return()`][pydantic_ai.ui.UIEventStream.handle_builtin_tool_return]
        - [`FilePart`][pydantic_ai.messages.FilePart] -> [`handle_file()`][pydantic_ai.ui.UIEventStream.handle_file]
        - [`CompactionPart`][pydantic_ai.messages.CompactionPart] -> [`handle_compaction()`][pydantic_ai.ui.UIEventStream.handle_compaction]

        Subclasses are encouraged to override the individual `handle_*` methods rather than this one.
        If you need specific behavior for all part start events, make sure you call the super method.

        Args:
            event: The part start event.
        """
        part = event.part
        previous_part_kind = event.previous_part_kind
        match part:
            case TextPart():
                async for e in self.handle_text_start(part, follows_text=previous_part_kind == 'text'):
                    yield e
            case ThinkingPart():
                async for e in self.handle_thinking_start(part, follows_thinking=previous_part_kind == 'thinking'):
                    yield e
            case ToolCallPart():
                async for e in self.handle_tool_call_start(part):
                    yield e
            case NativeToolCallPart():
                async for e in self.handle_builtin_tool_call_start(part):
                    yield e
            case NativeToolReturnPart():
                async for e in self.handle_builtin_tool_return(part):
                    yield e
            case FilePart():
                async for e in self.handle_file(part):
                    yield e
            case CompactionPart():  # pragma: no branch
                async for e in self.handle_compaction(part):
                    yield e
            case SpeechPart():  # pragma: no cover
                # Realtime audio parts don't flow through UI event streams.
                pass

    async def handle_part_delta(self, event: PartDeltaEvent) -> AsyncIterator[EventT]:
        """Handle a PartDeltaEvent.

        This method dispatches to specific `handle_*_delta` methods based on part delta type:

        - [`TextPartDelta`][pydantic_ai.messages.TextPartDelta] -> [`handle_text_delta()`][pydantic_ai.ui.UIEventStream.handle_text_delta]
        - [`ThinkingPartDelta`][pydantic_ai.messages.ThinkingPartDelta] -> [`handle_thinking_delta()`][pydantic_ai.ui.UIEventStream.handle_thinking_delta]
        - [`ToolCallPartDelta`][pydantic_ai.messages.ToolCallPartDelta] -> [`handle_tool_call_delta()`][pydantic_ai.ui.UIEventStream.handle_tool_call_delta]

        Subclasses are encouraged to override the individual `handle_*_delta` methods rather than this one.
        If you need specific behavior for all part delta events, make sure you call the super method.

        Args:
            event: The PartDeltaEvent.
        """
        delta = event.delta
        match delta:
            case TextPartDelta():
                async for e in self.handle_text_delta(delta):
                    yield e
            case ThinkingPartDelta():
                async for e in self.handle_thinking_delta(delta):
                    yield e
            case ToolCallPartDelta():
                async for e in self.handle_tool_call_delta(delta):
                    yield e
            case SpeechPartDelta():  # pragma: no cover
                # Realtime audio deltas don't flow through UI event streams.
                pass

    async def handle_part_end(self, event: PartEndEvent) -> AsyncIterator[EventT]:
        """Handle a `PartEndEvent`.

        This method dispatches to specific `handle_*_end` methods based on part type:

        - [`TextPart`][pydantic_ai.messages.TextPart] -> [`handle_text_end()`][pydantic_ai.ui.UIEventStream.handle_text_end]
        - [`ThinkingPart`][pydantic_ai.messages.ThinkingPart] -> [`handle_thinking_end()`][pydantic_ai.ui.UIEventStream.handle_thinking_end]
        - [`ToolCallPart`][pydantic_ai.messages.ToolCallPart] -> [`handle_tool_call_end()`][pydantic_ai.ui.UIEventStream.handle_tool_call_end]
        - [`NativeToolCallPart`][pydantic_ai.messages.NativeToolCallPart] -> [`handle_builtin_tool_call_end()`][pydantic_ai.ui.UIEventStream.handle_builtin_tool_call_end]

        Subclasses are encouraged to override the individual `handle_*_end` methods rather than this one.
        If you need specific behavior for all part end events, make sure you call the super method.

        Args:
            event: The part end event.
        """
        part = event.part
        next_part_kind = event.next_part_kind
        match part:
            case TextPart():
                async for e in self.handle_text_end(part, followed_by_text=next_part_kind == 'text'):
                    yield e
            case ThinkingPart():
                async for e in self.handle_thinking_end(part, followed_by_thinking=next_part_kind == 'thinking'):
                    yield e
            case ToolCallPart():
                async for e in self.handle_tool_call_end(part):
                    yield e
            case NativeToolCallPart():
                async for e in self.handle_builtin_tool_call_end(part):
                    yield e
            case NativeToolReturnPart() | FilePart() | CompactionPart():
                # These don't have deltas, so they don't need to be ended.
                pass
            case SpeechPart():  # pragma: no cover
                # Realtime audio parts don't flow through UI event streams.
                pass

    async def before_stream(self) -> AsyncIterator[EventT]:
        """Yield events before agent streaming starts.

        This hook is called before any agent events are processed.
        Override this to inject custom events at the start of the stream.
        """
        return  # pragma: no cover
        yield  # Make this an async generator

    async def after_stream(self) -> AsyncIterator[EventT]:
        """Yield events after agent streaming completes.

        This hook is called after all agent events have been processed.
        Override this to inject custom events at the end of the stream.
        """
        return  # pragma: no cover
        yield  # Make this an async generator

    async def on_error(self, error: Exception) -> AsyncIterator[EventT]:
        """Handle errors that occur during streaming.

        Args:
            error: The error that occurred during streaming.
        """
        return  # pragma: no cover
        yield  # Make this an async generator

    async def on_cancelled(self, cancelled: RunCancelled) -> AsyncIterator[EventT]:
        """Handle a first-party cancellation raised during streaming."""
        async for event in self.on_error(cancelled):
            yield event

    async def before_request(self) -> AsyncIterator[EventT]:
        """Yield events before a model request is processed.

        Override this to inject custom events at the start of the request.
        """
        return  # pragma: lax no cover
        yield  # Make this an async generator

    async def after_request(self) -> AsyncIterator[EventT]:
        """Yield events after a model request is processed.

        Override this to inject custom events at the end of the request.
        """
        return  # pragma: lax no cover
        yield  # Make this an async generator

    async def before_response(self) -> AsyncIterator[EventT]:
        """Yield events before a model response is processed.

        Override this to inject custom events at the start of the response.
        """
        return  # pragma: no cover
        yield  # Make this an async generator

    async def after_response(self) -> AsyncIterator[EventT]:
        """Yield events after a model response is processed.

        Override this to inject custom events at the end of the response.
        """
        return  # pragma: lax no cover
        yield  # Make this an async generator

    async def handle_text_start(self, part: TextPart, follows_text: bool = False) -> AsyncIterator[EventT]:
        """Handle the start of a `TextPart`.

        Args:
            part: The text part.
            follows_text: Whether the part is directly preceded by another text part. In this case, you may want to yield a "text-delta" event instead of a "text-start" event.
        """
        return  # pragma: no cover
        yield  # Make this an async generator

    async def handle_text_delta(self, delta: TextPartDelta) -> AsyncIterator[EventT]:
        """Handle a `TextPartDelta`.

        Args:
            delta: The text part delta.
        """
        return  # pragma: no cover
        yield  # Make this an async generator

    async def handle_text_end(self, part: TextPart, followed_by_text: bool = False) -> AsyncIterator[EventT]:
        """Handle the end of a `TextPart`.

        Args:
            part: The text part.
            followed_by_text: Whether the part is directly followed by another text part. In this case, you may not want to yield a "text-end" event yet.
        """
        return  # pragma: no cover
        yield  # Make this an async generator

    async def handle_thinking_start(self, part: ThinkingPart, follows_thinking: bool = False) -> AsyncIterator[EventT]:
        """Handle the start of a `ThinkingPart`.

        Args:
            part: The thinking part.
            follows_thinking: Whether the part is directly preceded by another thinking part. In this case, you may want to yield a "thinking-delta" event instead of a "thinking-start" event.
        """
        return  # pragma: no cover
        yield  # Make this an async generator

    async def handle_thinking_delta(self, delta: ThinkingPartDelta) -> AsyncIterator[EventT]:
        """Handle a `ThinkingPartDelta`.

        Args:
            delta: The thinking part delta.
        """
        return  # pragma: no cover
        yield  # Make this an async generator

    async def handle_thinking_end(
        self, part: ThinkingPart, followed_by_thinking: bool = False
    ) -> AsyncIterator[EventT]:
        """Handle the end of a `ThinkingPart`.

        Args:
            part: The thinking part.
            followed_by_thinking: Whether the part is directly followed by another thinking part. In this case, you may not want to yield a "thinking-end" event yet.
        """
        return  # pragma: no cover
        yield  # Make this an async generator

    async def handle_tool_call_start(self, part: ToolCallPart) -> AsyncIterator[EventT]:
        """Handle the start of a `ToolCallPart`.

        Args:
            part: The tool call part.
        """
        return  # pragma: no cover
        yield  # Make this an async generator

    async def handle_tool_call_delta(self, delta: ToolCallPartDelta) -> AsyncIterator[EventT]:
        """Handle a `ToolCallPartDelta`.

        Args:
            delta: The tool call part delta.
        """
        return  # pragma: no cover
        yield  # Make this an async generator

    async def handle_tool_call_end(self, part: ToolCallPart) -> AsyncIterator[EventT]:
        """Handle the end of a `ToolCallPart`.

        Args:
            part: The tool call part.
        """
        return  # pragma: no cover
        yield  # Make this an async generator

    async def handle_builtin_tool_call_start(self, part: NativeToolCallPart) -> AsyncIterator[EventT]:
        """Handle a `NativeToolCallPart` at start.

        Args:
            part: The builtin tool call part.
        """
        return  # pragma: no cover
        yield  # Make this an async generator

    async def handle_builtin_tool_call_end(self, part: NativeToolCallPart) -> AsyncIterator[EventT]:
        """Handle the end of a `NativeToolCallPart`.

        Args:
            part: The builtin tool call part.
        """
        return  # pragma: no cover
        yield  # Make this an async generator

    async def handle_builtin_tool_return(self, part: NativeToolReturnPart) -> AsyncIterator[EventT]:
        """Handle a `NativeToolReturnPart`.

        Args:
            part: The builtin tool return part.
        """
        return  # pragma: no cover
        yield  # Make this an async generator

    async def handle_file(self, part: FilePart) -> AsyncIterator[EventT]:
        """Handle a `FilePart`.

        Args:
            part: The file part.
        """
        return  # pragma: no cover
        yield  # Make this an async generator

    async def handle_compaction(self, part: CompactionPart) -> AsyncIterator[EventT]:
        """Handle a `CompactionPart`.

        Args:
            part: The compaction part.
        """
        return  # pragma: no cover
        yield  # Make this an async generator

    async def handle_final_result(self, event: FinalResultEvent) -> AsyncIterator[EventT]:
        """Handle a `FinalResultEvent`.

        Args:
            event: The final result event.
        """
        return
        yield  # Make this an async generator

    async def handle_enqueued_messages(self, event: EnqueuedMessagesEvent) -> AsyncIterator[EventT]:
        """Handle an `EnqueuedMessagesEvent` (messages enqueued via [`RunContext.enqueue`][pydantic_ai.tools.RunContext.enqueue] delivered into the run).

        By default no protocol events are emitted. Override this to surface the delivered
        messages to the frontend.

        Args:
            event: The enqueued messages event.
        """
        return
        yield  # Make this an async generator

    async def handle_function_tool_call(self, event: FunctionToolCallEvent) -> AsyncIterator[EventT]:
        """Handle a `FunctionToolCallEvent`.

        Args:
            event: The function tool call event.
        """
        return
        yield  # Make this an async generator

    async def handle_function_tool_result(self, event: FunctionToolResultEvent) -> AsyncIterator[EventT]:
        """Handle a `FunctionToolResultEvent`.

        Args:
            event: The function tool result event.
        """
        return  # pragma: no cover
        yield  # Make this an async generator

    async def handle_capability_load_delta(self, event: CapabilityLoadDeltaEvent) -> AsyncIterator[EventT]:
        """Handle a `CapabilityLoadDeltaEvent`.

        By default no protocol events are emitted. Override this to carry the recorded load to a frontend that
        rebuilds history from the event stream, so a capability loaded from code stays loaded on the next request.

        Args:
            event: The capability load delta event.
        """
        return  # pragma: no cover
        yield  # Make this an async generator

    async def handle_model_settings_delta(self, event: ModelSettingsDeltaEvent) -> AsyncIterator[EventT]:
        """Handle a `ModelSettingsDeltaEvent`.

        By default no protocol events are emitted. Override this to carry the recorded change to a frontend
        that rebuilds history from the event stream, so the next request keeps the prompt cache.

        Args:
            event: The model settings delta event.
        """
        return  # pragma: no cover
        yield  # Make this an async generator

    async def handle_tool_availability_delta(self, event: ToolAvailabilityDeltaEvent) -> AsyncIterator[EventT]:
        """Handle a `ToolAvailabilityDeltaEvent`.

        By default no protocol events are emitted. Override this to surface newly available tools
        to the frontend.

        Args:
            event: The tool availability delta event.
        """
        return  # pragma: no cover
        yield  # Make this an async generator

    async def handle_output_tool_call(self, event: OutputToolCallEvent) -> AsyncIterator[EventT]:
        """Handle an `OutputToolCallEvent` (the model's "submit final answer" call).

        Args:
            event: The output tool call event.
        """
        return
        yield  # Make this an async generator

    async def handle_output_tool_result(self, event: OutputToolResultEvent) -> AsyncIterator[EventT]:
        """Handle an `OutputToolResultEvent` (the result of an output tool call).

        Args:
            event: The output tool result event.
        """
        return  # pragma: no cover
        yield  # Make this an async generator

    async def handle_custom_event(self, event: CustomEvent) -> AsyncIterator[EventT]:
        """Handle a `CustomEvent` emitted during the run via `emit`.

        The default implementation drops the event. Protocol adapters override this to map custom events
        onto their own event/chunk types.

        Args:
            event: The custom event.
        """
        return  # pragma: no cover
        yield  # Make this an async generator

    async def handle_capability_event(self, event: CapabilityEvent) -> AsyncIterator[EventT]:
        """Handle a `CapabilityEvent` emitted during the run.

        Capability events are internal coordination signals and are not forwarded to frontends by
        default. Applications can subscribe and re-emit one as a `CustomEvent`; protocol adapter
        subclasses can override this method when the protocol has a suitable representation.

        Args:
            event: The capability event.
        """
        return
        yield  # Make this an async generator

    async def handle_deferred_tool_requests(self, event: DeferredToolRequestsEvent) -> AsyncIterator[EventT]:
        """Handle a `DeferredToolRequestsEvent` (a batch of tool calls awaiting approval or external execution).

        By default no protocol events are emitted: a run that ends on deferred calls surfaces them
        via its [`DeferredToolRequests`][pydantic_ai.tools.DeferredToolRequests] output instead.
        Override this to notify the frontend mid-stream, e.g. when a
        [`HandleDeferredToolCalls`][pydantic_ai.capabilities.HandleDeferredToolCalls] handler
        resolves the calls without ending the run. This event fires before any handler runs, so it doesn't
        say the calls are actually waiting: override
        [`handle_deferred_tool_calls_wait_start`][pydantic_ai.ui.UIEventStream.handle_deferred_tool_calls_wait_start]
        to show the calls that are.

        Args:
            event: The deferred tool requests event.
        """
        return
        yield  # Make this an async generator

    async def handle_deferred_tool_results(self, event: DeferredToolResultsEvent) -> AsyncIterator[EventT]:
        """Handle a `DeferredToolResultsEvent` (deferred tool calls resolved by a handler during the run).

        By default no protocol events are emitted; the resolved calls execute and emit their own
        [`FunctionToolResultEvent`][pydantic_ai.messages.FunctionToolResultEvent]s.

        Args:
            event: The deferred tool results event.
        """
        return
        yield  # Make this an async generator

    async def handle_deferred_tool_calls_wait_start(
        self, event: DeferredToolCallsWaitStartEvent
    ) -> AsyncIterator[EventT]:
        """Handle a `DeferredToolCallsWaitStartEvent` (deferred tool calls are waiting inside the run for an answer).

        By default no protocol events are emitted. Override this to show the waiting calls to the frontend.
        The event carries no resume token: the handler receives it, so keep it on the server under an ID of your
        own for the pending request (tool call IDs can repeat across runs), and have the client answer by that ID.

        Args:
            event: The wait start event.
        """
        return
        yield  # Make this an async generator

    async def handle_deferred_tool_calls_wait_end(self, event: DeferredToolCallsWaitEndEvent) -> AsyncIterator[EventT]:
        """Handle a `DeferredToolCallsWaitEndEvent` (a wait that was announced has ended).

        By default no protocol events are emitted. Override this to clear the calls
        [`handle_deferred_tool_calls_wait_start`][pydantic_ai.ui.UIEventStream.handle_deferred_tool_calls_wait_start]
        showed, by `event.name` and `event.tool_call_ids`.

        Args:
            event: The wait end event.
        """
        return
        yield  # Make this an async generator

    async def handle_model_response_start(self, event: ModelResponseStartEvent) -> AsyncIterator[EventT]:
        """Handle a `ModelResponseStartEvent`, sent before the first event of each streamed model response.

        It comes once the stream has opened the response's turn. By default no protocol events are emitted.
        Override this to tell the frontend a new response starts, like one whose start
        [`replaces`][pydantic_ai.messages.ModelResponseStartEvent.replaces] an earlier attempt.

        Args:
            event: The model response start event.
        """
        return
        yield  # Make this an async generator

    async def handle_model_response_end(self, event: ModelResponseEndEvent) -> AsyncIterator[EventT]:
        """Handle a `ModelResponseEndEvent`, sent after the last event of each streamed model response.

        It comes once the stream has closed what a response that didn't complete left open: its open part, and the
        tool calls the run won't execute. By default no protocol events are emitted. Override this to tell the
        frontend how the response ended, like a `'superseded'` one that a durable re-execution streams again.

        Args:
            event: The model response end event.
        """
        return
        yield  # Make this an async generator

    async def handle_model_response_rejected(self, event: ModelResponseRejectedEvent) -> AsyncIterator[EventT]:
        """Handle a `ModelResponseRejectedEvent`, sent when a streamed response was rejected and another takes its place.

        It comes after the rejected response's events, while that response's turn is still open; the turn ends
        right after, so the next response starts one of its own. By default no protocol events are emitted.
        Override this to tell the frontend the output it just showed isn't the answer.

        Args:
            event: The model response rejected event.
        """
        return  # pragma: no cover
        yield  # Make this an async generator

    async def handle_run_result(self, event: AgentRunResultEvent) -> AsyncIterator[EventT]:
        """Handle an `AgentRunResultEvent`.

        Args:
            event: The agent run result event.
        """
        return
        yield  # Make this an async generator
