"""Step-indexed Google Interactions streams."""

from __future__ import annotations

import base64
import json
from collections.abc import AsyncIterator, Awaitable, Callable, Iterable
from dataclasses import dataclass, field
from datetime import datetime

import anyio
from google.auth.exceptions import RefreshError, TransportError
from google.genai import interactions as gi
from google.genai.errors import ContinuationInterruptedError
from pydantic import JsonValue, TypeAdapter

from ... import _model_errors, _utils
from ..._context_size import mark_context_input_tokens
from ...exceptions import UnexpectedModelBehavior
from ...messages import ModelResponseStreamEvent, TextPart
from .. import StreamedResponse, _google_common
from ._response import JSON_OBJECT, build_response, map_step, mark_step, mcp_server_names

_STEP = TypeAdapter(gi.Step)
_OBJECT_LIST = TypeAdapter(list[dict[str, JsonValue]])
_JSON_LIST = TypeAdapter(list[JsonValue])


@dataclass
class _ContentBuffer:
    raw: dict[str, JsonValue]
    text: list[str] = field(default_factory=list[str])
    data: bytearray = field(default_factory=bytearray)
    annotations: list[JsonValue] = field(default_factory=list[JsonValue])


@dataclass
class GoogleInteractionsStreamedResponse(StreamedResponse):
    """A streamed Interactions response retaining complete steps for stateless replay."""

    _response: AsyncIterator[gi.InteractionSSEEvent]
    _model_name: str
    _provider_name: str
    _provider_url: str
    _close_response: Callable[[], Awaitable[None]] | None = None
    _web_search_billed_per_prompt: bool = False
    _mcp_server_names: frozenset[str] = frozenset()
    """The remote MCP servers the request names, from `MCPServerTool` or `google_interactions_native_tools`."""
    _stream: _utils.PeekableAsyncStream[gi.InteractionSSEEvent, AsyncIterator[gi.InteractionSSEEvent]] = field(
        init=False
    )
    _timestamp: datetime = field(default_factory=_utils.now_utc)
    _steps: dict[int, dict[str, JsonValue]] = field(default_factory=dict[int, dict[str, JsonValue]])
    _arguments: dict[int, list[str]] = field(init=False, default_factory=dict[int, list[str]])
    _completed: bool = False
    _step_offset: int = 0
    """How many steps earlier requests of this stream produced, when google-genai continues a long decode in it."""
    _next_step_index: int = 0
    """One past the highest step index seen so far, counting steps still held back for MCP classification."""
    _first_request_input_tokens: int | None = None
    """The first request's input tokens, which measure the context when google-genai continues a long decode."""
    _server_calls: dict[str, str] = field(default_factory=dict[str, str])
    _content_buffers: dict[int, list[_ContentBuffer]] = field(
        init=False, default_factory=dict[int, list[_ContentBuffer]]
    )
    _media_steps: set[int] = field(init=False, default_factory=set[int])
    _deferred_events: list[gi.InteractionSSEEvent] = field(init=False, default_factory=list[gi.InteractionSSEEvent])
    _pending_mcp_calls: set[str] = field(init=False, default_factory=set[str])

    def __post_init__(self) -> None:
        self._stream = _utils.PeekableAsyncStream(self._response)

    async def close_stream(self) -> None:
        with anyio.CancelScope(shield=True):
            try:
                await self._stream.aclose()
            finally:
                if self._close_response is not None:
                    await self._close_response()

    async def _get_event_iterator(self) -> AsyncIterator[ModelResponseStreamEvent]:
        events = self._iter_events()
        try:
            async for event in events:
                yield event
        except ContinuationInterruptedError as exc:
            # The credentials are refreshed again for each request that continues a long decode.
            if isinstance(exc.__cause__, TransportError | RefreshError):
                raise _google_common.map_google_credential_error(self.model_name, exc.__cause__) from exc
            raise
        finally:
            await _utils.aclose_if_supported(events)

    async def _iter_events(self) -> AsyncIterator[ModelResponseStreamEvent]:
        async for event in self._stream:
            # From 2.34, google-genai continues a long decode in further requests on the same stream, after a
            # `requires_continuation` completion or from a mid-stream checkpoint when the connection drops. Each
            # request starts with `interaction.created` and numbers its steps from 0 again, so they follow the
            # earlier requests' steps here.
            if isinstance(event, gi.InteractionCreatedEvent):
                self._completed = False
                self._step_offset = self._next_step_index
            elif isinstance(event, gi.StepStart | gi.StepDelta | gi.StepStop):
                if self._step_offset:
                    event = event.model_copy(update={'index': event.index + self._step_offset})
                self._next_step_index = max(self._next_step_index, event.index + 1)
            for value in self._ready_events(event):
                for result in self._map_event(value):
                    yield result
        if not self._completed:
            raise UnexpectedModelBehavior('Google Interactions stream ended before `interaction.completed`.')

    def _ready_events(self, event: gi.InteractionSSEEvent) -> Iterable[gi.InteractionSSEEvent]:
        candidate = self._is_mcp_candidate(event)
        if isinstance(event, gi.ErrorEvent) or not (self._deferred_events or candidate):
            return (event,)
        # A namespace alone does not prove execution. Retain event order until results establish it.
        if candidate:
            assert isinstance(event, gi.StepStart) and isinstance(event.step, gi.FunctionCallStep)
            self._pending_mcp_calls.add(event.step.id)
        elif isinstance(event, gi.StepStart) and isinstance(event.step, gi.FunctionResultStep):
            self._pending_mcp_calls.discard(event.step.call_id)
        self._deferred_events.append(event)
        if self._pending_mcp_calls and not isinstance(event, gi.InteractionCompletedEvent):
            return ()
        self._server_calls.update(
            mcp_server_names(value.step for value in self._deferred_events if isinstance(value, gi.StepStart))
        )
        events = self._deferred_events
        self._deferred_events = []
        self._pending_mcp_calls.clear()
        return events

    def _is_mcp_candidate(self, event: gi.InteractionSSEEvent) -> bool:
        return (
            isinstance(event, gi.StepStart)
            and isinstance(event.step, gi.FunctionCallStep)
            and event.step.name not in self.model_request_parameters.declared_tool_defs
            and event.step.name.partition(':')[0] in self._mcp_server_names
        )

    def _map_event(self, event: gi.InteractionSSEEvent) -> Iterable[ModelResponseStreamEvent]:
        if isinstance(event, gi.StepStart):
            return self._map_start(event)
        elif isinstance(event, gi.StepDelta):
            return self._map_delta(event)
        elif isinstance(event, gi.StepStop):
            return self._map_stop(event)
        elif isinstance(event, gi.InteractionCompletedEvent):
            return self._map_completed(event)
        elif isinstance(event, gi.InteractionCreatedEvent):
            # A request resumed from a checkpoint follows steps the dropped request never stopped. A file part is
            # only emitted when its step stops, so stop them now to keep their parts before the resumed request's.
            return self._stop_open_steps()
        elif isinstance(event, gi.InteractionStatusUpdate):
            return ()
        elif isinstance(event, gi.ErrorEvent):
            body = JSON_OBJECT.validate_python(event.error.model_dump(exclude_none=True) if event.error else {})
            message = (event.error.message if event.error else None) or 'Google Interactions stream failed.'
            raise _model_errors.stream_error(self.model_name, message, body)
        else:
            raise UnexpectedModelBehavior(f'Unexpected Google Interactions stream event: {event}')

    def _map_start(self, event: gi.StepStart) -> list[ModelResponseStreamEvent]:
        step = event.step
        self._steps[event.index] = JSON_OBJECT.validate_python(
            step.model_dump(mode='json', by_alias=True, exclude_none=True)
        )
        if isinstance(step, gi.MCPServerToolCallStep):
            self._server_calls[step.id] = step.server_name
        if isinstance(step, gi.FunctionCallStep):
            if step.id in self._server_calls:
                return []
            return [
                self._parts_manager.handle_tool_call_part(
                    vendor_part_id=event.index,
                    tool_name=step.name,
                    args=json.dumps(step.arguments) if step.arguments else '',
                    tool_call_id=step.id,
                    provider_name=self.provider_name,
                )
            ]
        elif isinstance(step, gi.ThoughtStep):
            return list(
                self._parts_manager.handle_thinking_delta(
                    vendor_part_id=event.index,
                    content=''.join(item.text for item in step.summary or [] if isinstance(item, gi.TextContent)),
                    signature=step.signature,
                    provider_name=self.provider_name,
                )
            )
        elif isinstance(step, gi.ModelOutputStep):
            return [
                self._parts_manager.handle_part(vendor_part_id=(event.index, index), part=part)
                for index, part in enumerate(
                    mark_step(
                        map_step(step, self.provider_name, server_calls=self._server_calls),
                        event.index,
                    )
                )
            ]
        return []

    def _map_stop(self, event: gi.StepStop) -> list[ModelResponseStreamEvent]:
        self._flush_content(event.index)
        if event.index in self._arguments:
            self._steps[event.index]['arguments'] = JSON_OBJECT.validate_json(''.join(self._arguments.pop(event.index)))
        step = _STEP.validate_python(self._steps[event.index])
        details = {'google_interactions_step_index': event.index, 'google_interactions_content_index': 0}
        if isinstance(step, gi.ThoughtStep):
            return list(
                self._parts_manager.handle_thinking_delta(
                    vendor_part_id=event.index, provider_name=self.provider_name, provider_details=details
                )
            )
        elif isinstance(step, gi.FunctionCallStep) and step.id not in self._server_calls:
            return list(
                self._parts_manager.handle_tool_call_delta_events(
                    vendor_part_id=event.index, provider_name=self.provider_name, provider_details=details
                )
            )
        events: list[ModelResponseStreamEvent] = []
        for index, part in enumerate(
            mark_step(map_step(step, self.provider_name, server_calls=self._server_calls), event.index)
        ):
            if (
                isinstance(step, gi.ModelOutputStep)
                and isinstance(part, TextPart)
                and self._parts_manager.get_part_by_vendor_id((event.index, index)) is not None
            ):
                events.extend(
                    self._parts_manager.handle_text_delta(
                        vendor_part_id=(event.index, index),
                        content='',
                        citations=part.citations,
                        provider_name=self.provider_name,
                        provider_details=part.provider_details,
                    )
                )
            else:
                events.append(self._parts_manager.handle_part(vendor_part_id=(event.index, index), part=part))
        return events

    def _stop_open_steps(self) -> list[ModelResponseStreamEvent]:
        events: list[ModelResponseStreamEvent] = []
        for index in list(self._content_buffers):
            events.extend(self._map_stop(gi.StepStop(index=index)))
        return events

    def _map_completed(self, event: gi.InteractionCompletedEvent) -> Iterable[ModelResponseStreamEvent]:
        events = self._stop_open_steps()
        raw = JSON_OBJECT.validate_python(event.interaction.model_dump(mode='json', by_alias=True, exclude_none=True))
        raw['steps'] = [self._steps[index] for index in sorted(self._steps)]
        response = build_response(
            gi.Interaction.model_validate(raw),
            [],
            self.model_name,
            self.provider_name,
            self.provider_url,
            self.canonical_system,
            web_search_billed_per_prompt=self._web_search_billed_per_prompt,
        )
        self.provider_details = response.provider_details
        self.provider_response_id = response.provider_response_id
        self.finish_reason = response.finish_reason
        # Each continued request reports only its own usage, and bills its input again.
        self._usage.incr(response.usage)  # usage-attribution: this response's own request usage, not a run's
        if self._first_request_input_tokens is None:
            self._first_request_input_tokens = response.usage.input_tokens
        else:
            # A continued request's input re-counts the earlier output, so the first request's measures the context,
            # as on `GoogleModel`.
            mark_context_input_tokens(self, self._first_request_input_tokens)
        self._timestamp = response.timestamp
        self._completed = True
        return events

    def _map_delta(self, event: gi.StepDelta) -> Iterable[ModelResponseStreamEvent]:
        delta = event.delta
        if isinstance(delta, gi.TextDelta):
            return self._map_text(event.index, delta)
        elif isinstance(delta, gi.ThoughtSignatureDelta):
            return self._map_signature(event.index, delta)
        elif isinstance(delta, gi.ThoughtSummaryDelta):
            return self._map_summary(event.index, delta)
        elif isinstance(delta, gi.ArgumentsDelta):
            return self._map_arguments(event.index, delta)
        elif isinstance(delta, (gi.ImageDelta, gi.AudioDelta, gi.VideoDelta, gi.DocumentDelta)):
            self._map_media(event.index, delta)
        elif isinstance(delta, gi.TextAnnotationDelta):
            self._map_annotations(event.index, delta)
        else:
            values = JSON_OBJECT.validate_python(delta.model_dump(mode='json', by_alias=True, exclude_none=True))
            values.pop('type', None)
            self._steps[event.index].update(values)
        return ()

    def _content_for_step(self, index: int) -> list[_ContentBuffer]:
        if index not in self._content_buffers:
            buffers: list[_ContentBuffer] = []
            for value in _OBJECT_LIST.validate_python(self._steps[index].get('content', [])):
                buffer = _ContentBuffer(value)
                if isinstance(text := value.get('text'), str):
                    buffer.text.append(text)
                if isinstance(data := value.get('data'), str):
                    buffer.data.extend(base64.b64decode(data))
                buffer.annotations.extend(_JSON_LIST.validate_python(value.get('annotations', [])))
                buffers.append(buffer)
            self._content_buffers[index] = buffers
        return self._content_buffers[index]

    def _flush_content(self, index: int) -> None:
        buffers = self._content_buffers.pop(index, None)
        if buffers is None:
            return
        content: list[JsonValue] = []
        for buffer in buffers:
            value = buffer.raw
            if value.get('type') == 'text':
                value['text'] = ''.join(buffer.text)
            if 'data' in value:
                value['data'] = base64.b64encode(buffer.data).decode()
            if buffer.annotations:
                value['annotations'] = buffer.annotations
            content.append(value)
        self._steps[index]['content'] = content

    def _map_text(self, index: int, delta: gi.TextDelta) -> Iterable[ModelResponseStreamEvent]:
        content = self._content_for_step(index)
        if not content or content[-1].raw.get('type') != 'text':
            content.append(_ContentBuffer({'type': 'text'}))
        content[-1].text.append(delta.text)
        if index in self._media_steps:
            return ()
        return self._parts_manager.handle_text_delta(
            vendor_part_id=(index, len(content) - 1), content=delta.text, provider_name=self.provider_name
        )

    def _map_signature(self, index: int, delta: gi.ThoughtSignatureDelta) -> Iterable[ModelResponseStreamEvent]:
        signature = str(self._steps[index].get('signature', '')) + (delta.signature or '')
        self._steps[index]['signature'] = signature
        return self._parts_manager.handle_thinking_delta(
            vendor_part_id=index, signature=signature, provider_name=self.provider_name
        )

    def _map_summary(self, index: int, delta: gi.ThoughtSummaryDelta) -> Iterable[ModelResponseStreamEvent]:
        if not isinstance(delta.content, gi.TextContent):
            raise UnexpectedModelBehavior('Expected text in a Google thought summary.')
        return self._parts_manager.handle_thinking_delta(
            vendor_part_id=index, content=delta.content.text, provider_name=self.provider_name
        )

    def _map_arguments(self, index: int, delta: gi.ArgumentsDelta) -> Iterable[ModelResponseStreamEvent]:
        step = self._steps[index]
        server_call = step.get('id') in self._server_calls
        # A client call's arguments stay as streamed, so core can validate them, retry, or report a cut-off call.
        if server_call or step.get('type') != 'function_call':
            self._arguments.setdefault(index, []).append(delta.arguments or '')
        if server_call:
            return ()
        return self._parts_manager.handle_tool_call_delta_events(
            vendor_part_id=index, args=delta.arguments, provider_name=self.provider_name
        )

    def _map_media(self, index: int, delta: gi.ImageDelta | gi.AudioDelta | gi.VideoDelta | gi.DocumentDelta) -> None:
        # Media deltas carry no content index, and a live stream splits one file across many of them (31 for one
        # audio file in `test_audio_output[True]`), so adjacent deltas of one type in a step are chunks of one file.
        # A file part has no deltas, so later content waits until the complete file can be emitted in order.
        self._media_steps.add(index)
        content = self._content_for_step(index)
        if not content or content[-1].raw.get('type') != delta.type:
            content.append(_ContentBuffer({'type': delta.type}))
        buffer = content[-1]
        value = JSON_OBJECT.validate_python(delta.model_dump(mode='json', by_alias=True, exclude_none=True))
        if delta.data is not None:
            buffer.data.extend(base64.b64decode(delta.data))
            value['data'] = ''
        buffer.raw.update(value)

    def _map_annotations(self, index: int, delta: gi.TextAnnotationDelta) -> None:
        content = self._content_for_step(index)
        if not content or content[-1].raw.get('type') != 'text':
            raise UnexpectedModelBehavior('Google emitted citations without a text content block.')
        content[-1].annotations.extend(
            JSON_OBJECT.validate_python(annotation.model_dump(mode='json', by_alias=True, exclude_none=True))
            for annotation in delta.annotations or []
        )

    @property
    def model_name(self) -> str:
        return self._model_name

    @property
    def provider_name(self) -> str:
        return self._provider_name

    @property
    def provider_url(self) -> str:
        return self._provider_url

    @property
    def timestamp(self) -> datetime:
        return self._timestamp
