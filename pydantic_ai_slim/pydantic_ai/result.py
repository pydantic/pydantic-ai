from __future__ import annotations as _annotations

from collections.abc import AsyncGenerator, AsyncIterator, Awaitable, Callable, Iterable, Iterator
from contextlib import AbstractAsyncContextManager, aclosing
from copy import deepcopy
from dataclasses import dataclass, field, replace
from datetime import datetime
from decimal import Decimal
from types import TracebackType
from typing import TYPE_CHECKING, Any, Generic, Self, TypeAlias, cast, overload

import anyio
from pydantic import ValidationError

from . import _run_user, _utils, exceptions, messages as _messages, models
from ._context_size import context_input_tokens
from ._deferred_capabilities import context_code_unloaded_capability_ids
from ._genai_prices import best_effort_price
from ._model_request_attempts import response_end_event, response_start_event
from ._output import (
    BaseObjectOutputProcessor,
    BaseOutputProcessor,
    OutputDataT_inv,
    OutputSchema,
    OutputValidator,
    OutputValidatorFunc,
    TextFunctionOutputProcessor,
    TextOutputSchema,
    are_tool_call_args_cut_off,
    incomplete_tool_call_message,
    is_incomplete_json,
    output_pipeline_scope,
    run_image_process_hooks,
    run_output_with_hooks,
    truncated_output_message,
)
from ._run_context import (
    AgentDepsT,
    ContextValues,
    RunContext,
    dispatch_event_stream,
    recorded_workspace_ref,
    run_step_scope,
)
from ._sync_stream import SyncStreamBridge
from .messages import AgentStreamEvent, ModelResponseStreamEvent
from .output import (
    OutputDataT,
    PendingModelResponse,
    ToolOutput,
)
from .tool_manager import ToolManager
from .tools import DeferredToolRequests
from .usage import RunUsage, UsageLimits
from .workspaces import Workspace, WorkspaceRef

if TYPE_CHECKING:
    from ._agent_graph import GraphAgentState, NextOpenedStream, OpenedStream, ResponseRejection
    from ._appended_messages import AppendedMessages
    from .capabilities.abstract import AbstractCapability
    from .run import AgentRunResult

__all__ = (
    'OutputDataT',
    'OutputDataT_inv',
    'ToolOutput',
    'OutputValidatorFunc',
    'StreamedRunResultSync',
)

_ModelOrRejectionEvent: TypeAlias = ModelResponseStreamEvent | _messages.ModelResponseRejectedEvent
"""An event of a request step's model stream, or the one reporting that its response was rejected."""


@dataclass(kw_only=True)
class AgentStream(Generic[AgentDepsT, OutputDataT]):
    _raw_stream_response: models.StreamedResponse
    _output_schema: OutputSchema[OutputDataT]
    _model_request_parameters: models.ModelRequestParameters
    _output_validators: list[OutputValidator[AgentDepsT, OutputDataT]]
    _run_ctx: RunContext[AgentDepsT]
    _carried_workspace_ref: WorkspaceRef | None = field(default=None, repr=False)
    _model_id: str | None = field(default=None, repr=False)
    """The identifier of the model the stream came from, which its response records as `model_id`."""
    _usage_limits: UsageLimits | None
    _tool_manager: ToolManager[AgentDepsT]
    _root_capability: AbstractCapability[AgentDepsT]
    _metadata_getter: Callable[[], dict[str, Any] | None] | None = field(default=None, repr=False)
    _event_stream_buffer_getter: Callable[[], list[AgentStreamEvent]] = field(default=list, repr=False)
    _max_tokens_getter: Callable[[], int | None] = field(default=lambda: None, repr=False)
    """The `max_tokens` the request was made with, for the error raised when the token limit cut off the output."""
    _attempt: int = field(default=1, repr=False)
    """The attempt at the request step that the stream came from, which its events' `origin` records."""
    _step_context_values: ContextValues = field(default=(), repr=False)
    """What the run's `wrap_run` and `before_run` set, current while the consumer drives the stream."""
    _origin: _messages.ModelResponseOrigin | None = field(default=None, init=False, repr=False)
    """The origin the events of the current attempt are stamped with, built on its first event."""
    _response_started: bool = field(default=False, init=False, repr=False)
    """Whether a `ModelResponseStartEvent` was yielded whose `ModelResponseEndEvent` wasn't yet."""

    _events_iterator: AsyncIterator[AgentStreamEvent] | None = field(default=None, init=False)
    _initial_run_ctx_usage: RunUsage = field(init=False)
    _cached_output: OutputDataT | None = field(default=None, init=False)
    _output_validated: bool = field(default=False, init=False)
    """Whether `_cached_output` holds the validated final output, which can itself be `None`."""

    _anext_lock: anyio.Lock = field(default_factory=anyio.Lock, init=False)
    _pull_scopes: set[anyio.CancelScope] = field(default_factory=lambda: set[anyio.CancelScope](), init=False)

    _rejection: ResponseRejection | None = field(default=None, repr=False)
    """Awaited once the model stream has finished or been abandoned, with what it streamed and whether it was cut
    short, for the event reporting that its response was rejected, if it was."""
    _reattempts: bool = field(default=True, repr=False)
    """Whether the consumer takes another attempt's stream after a rejected response. `run_stream()` doesn't: it hands
    out its result at the first attempt's final result."""
    _next_stream: NextOpenedStream | None = field(default=None, repr=False)
    """Awaited once a rejection of the finished model stream's response was reported, for the stream of the attempt
    the request step makes instead, which this stream then reads."""

    # Set by `_abandon_model_stream()`: awaited for the response that replaces the abandoned model stream.
    _replacement_response: Callable[[], Awaitable[_messages.ModelResponse | None]] | None = field(
        default=None, init=False, repr=False
    )
    _model_pull_lock: anyio.Lock = field(default_factory=anyio.Lock, init=False)
    _model_pull_scope: anyio.CancelScope | None = field(default=None, init=False)
    _model_stream_finished: bool = field(default=False, init=False)
    _response_usage_recorded: bool = field(default=False, init=False)
    """Set once the request step has added this response's usage to the run's, as it does when the hooks have
    passed their verdict on the finished stream."""
    _initial_includes_response: bool = field(default=False, init=False)
    """Whether `_initial_run_ctx_usage` was snapshotted after this response's usage was added to the run's."""

    def __post_init__(self):
        self._refresh_initial_run_ctx_usage()

    def _refresh_initial_run_ctx_usage(self) -> None:
        """Snapshot the run's usage so far, which `usage` adds this response's usage on top of, unless it has it."""
        self._initial_run_ctx_usage = deepcopy(self._run_ctx.usage)
        self._initial_includes_response = self._response_usage_recorded
        # The step being streamed is counted in the run's usage once its response is committed, after
        # the stream; count it here already so the stream's usage includes it.
        self._initial_run_ctx_usage.requests += 1  # usage-attribution: a deepcopy, for the live usage view

    async def stream_output(self, *, debounce_by: float | None = 0.1) -> AsyncIterator[OutputDataT]:
        """Asynchronously stream the (validated) agent outputs."""
        if self._output_validated:
            yield deepcopy(cast(OutputDataT, self._cached_output))
            return

        last_response: _messages.ModelResponse | None = None
        responses = self.stream_response(debounce_by=debounce_by)
        # Closed on the way out, also when the consumer stops early, raises or is cancelled, rather than whenever it's
        # garbage collected.
        try:
            async for response in responses:
                if self._raw_stream_response.final_result_event is None or (
                    last_response and response.parts == last_response.parts
                ):
                    continue
                last_response = response
                self._raise_if_interrupted()

                try:
                    yield await self.validate_response_output(response, allow_partial=True)
                except (ValidationError, exceptions.ModelRetry):
                    pass
        finally:
            await _utils.aclose_if_supported(responses)

        if self._raw_stream_response.final_result_event is not None:  # pragma: no branch
            self._raise_if_interrupted()
            response = self.response
            # Final validation with allow_partial=False (the default).
            # We always yield the final result even if the content matches the last partial yield, because:
            # 1. Output validators/functions receive partial_output=False only on this final call,
            #    and may behave differently based on that flag
            # 2. Users can rely on the last yielded item being the fully validated output
            self._cached_output = await self.validate_response_output(response)
            self._output_validated = True
            yield deepcopy(self._cached_output)

    async def stream_response(self, *, debounce_by: float | None = 0.1) -> AsyncIterator[_messages.ModelResponse]:
        """Asynchronously stream the (unvalidated) model responses for the agent.

        Yields `ModelResponse` snapshots — `state='incomplete'` while streaming is in flight,
        followed by one final `state='complete'` snapshot (or `'interrupted'` if `cancel()` was
        called, or `'incomplete'` if the model detected that the stream ended before the provider's
        terminal event). If the underlying response already has accumulated content when this is
        called, a pre-stream yield surfaces it before iteration begins.
        """
        msg = self.response
        # A stream that ended before the provider's terminal event stays `'incomplete'`, and the final yield has it.
        if msg.state == 'incomplete' and not self._model_stream_finished:
            for part in msg.parts:
                if part.has_content():
                    yield msg
                    break

        async with _utils.group_by_temporal(self._model_response_events(), debounce_by) as group_iter:
            async for _items in group_iter:
                yield self.response  # state='incomplete' during streaming

        yield self.response  # final state='complete' (or 'interrupted', or 'incomplete' if cut off)

    async def stream_text(self, *, delta: bool = False, debounce_by: float | None = 0.1) -> AsyncIterator[str]:
        """Stream the text result as an async iterable.

        !!! note
            [`TextOutput`][pydantic_ai.output.TextOutput] functions are not applied — use
            [`stream_output()`][pydantic_ai.result.AgentStream.stream_output] instead.
            Result validators will NOT be called on the text result if `delta=True`.

        Args:
            delta: if `True`, yield each chunk of text as it is received, if `False` (default), yield the full text
                up to the current point.
            debounce_by: by how much (if at all) to debounce/group the response chunks by. `None` means no debouncing.
                Debouncing is particularly important for long structured responses to reduce the overhead of
                performing validation as each token is received.
        """
        if not isinstance(self._output_schema, TextOutputSchema):
            raise exceptions.UserError('stream_text() can only be used with text responses')

        # Yield cached output for both delta and non-delta modes
        # This is expected that the subsequent calls to `stream_text()`
        # yield full not delta output even for `delta=True`
        if isinstance(self._cached_output, str):
            yield self._cached_output
            return

        # Closed on the way out, also when the consumer stops early, raises or is cancelled, rather than whenever it's
        # garbage collected.
        async with aclosing(self._stream_response_text(delta=delta, debounce_by=debounce_by)) as texts:
            async for text in texts:
                if not delta:
                    # Validation is a step of the run the consumer drives, as in `validate_response_output`.
                    with output_pipeline_scope(), run_step_scope(self._run_ctx, self._step_context_values):
                        for validator in self._output_validators:
                            text = await validator.validate(text, replace(self._run_ctx, partial_output=True))
                yield text

    async def cancel(self) -> None:
        """Cancel local stream consumption and request provider shutdown.

        Whether this stops remote generation or closes the underlying transport depends on the provider SDK.

        This stops only the current model response; the run continues. To end the whole run,
        use [`AgentRun.cancel()`][pydantic_ai.run.AgentRun.cancel] or
        [`RunContext.cancel()`][pydantic_ai.tools.RunContext.cancel].
        """
        await self._raw_stream_response.cancel()

    async def drain(self) -> None:
        """Consume all remaining events from the stream, discarding them."""
        async for _ in self:
            pass

    @property
    def cancelled(self) -> bool:
        """Whether the stream has been cancelled via `cancel()`."""
        return self._raw_stream_response.cancelled

    @property
    def run_id(self) -> str:
        """The unique identifier for the agent run."""
        assert self._run_ctx.run_id is not None
        return self._run_ctx.run_id

    @property
    def conversation_id(self) -> str:
        """The unique identifier for the conversation this run belongs to."""
        assert self._run_ctx.conversation_id is not None
        return self._run_ctx.conversation_id

    @property
    def metadata(self) -> dict[str, Any] | None:
        """Metadata associated with this agent run, if configured."""
        if self._metadata_getter is not None:
            return self._metadata_getter()
        return self._run_ctx.metadata

    @property
    def response(self) -> _messages.ModelResponse:
        """Get the current state of the response."""
        response = self._raw_stream_response.get()
        response.model_id = response.model_id or self._model_id
        response.workspace_ref = recorded_workspace_ref(self._run_ctx.workspace, self._carried_workspace_ref)
        return response

    @property
    def usage(self) -> RunUsage:
        """Return the usage of the whole run.

        !!! note
            This won't return the full usage until the stream is finished.
        """
        # Mid-stream, `_raw_stream_response.usage` carries no cost yet (it's filled in when the response is
        # appended to history), so add a live best-effort estimate of this request's cost on top of the
        # earlier requests' cost. Once the cost has been filled in, `+` already accounts for it.
        if self._initial_includes_response:
            return deepcopy(self._initial_run_ctx_usage)
        usage = self._initial_run_ctx_usage + self._raw_stream_response.usage
        if self._raw_stream_response.usage.cost is None:
            price = best_effort_price(
                self._raw_stream_response.usage,
                model_name=self.response.model_name,
                provider_api_url=self.response.provider_url,
                provider_name=self.response.provider_name,
                pricing_provider=self.response.pricing_provider,
                genai_request_timestamp=self.response.timestamp,
                price_context=self.response.provider_details,
            )
            if price is not None:
                usage.cost = (usage.cost or Decimal(0)) + price.total_price
        return usage

    @property
    def timestamp(self) -> datetime:
        """Get the timestamp of the response."""
        return self._raw_stream_response.timestamp

    async def get_output(self) -> OutputDataT:
        """Stream the whole response, validate the output and return it."""
        if self._output_validated:
            return deepcopy(cast(OutputDataT, self._cached_output))

        self._raise_if_interrupted()

        # Iterate through any stream events
        async for _ in self:
            pass

        # `cancel()` may have landed while draining
        self._raise_if_interrupted()

        # Final validation with `allow_partial=False` (default)
        self._cached_output = await self.validate_response_output(self.response)
        self._output_validated = True
        return deepcopy(self._cached_output)

    def _raise_if_interrupted(self) -> None:
        """Refuse to validate an output once `cancel()` interrupted the response.

        A response the provider had already finished when `cancel()` arrived stays `'complete'`, so it still has an output.
        """
        if self.cancelled and self.response.state != 'complete':
            raise _cancelled_stream_error()

    def _settled_output(self) -> tuple[OutputDataT, str | None]:
        """The validated output and the name of the output tool that produced it, if any.

        Every path that consumes a stream to the end validates the response and caches the result,
        so by then `_cached_output` holds it. Cancelling an unfinished response does not: it marks the
        stream complete without a final output, and there is no output to settle on. A response the provider had
        already finished isn't affected.
        """
        if self._cached_output is None and self.cancelled:
            raise _cancelled_stream_error()
        final_result_event = self._raw_stream_response.final_result_event
        return (
            cast(OutputDataT, self._cached_output),
            final_result_event.tool_name if final_result_event is not None else None,
        )

    async def validate_response_output(
        self, message: _messages.ModelResponse, *, allow_partial: bool = False
    ) -> OutputDataT:
        """Validate a structured result message."""
        # The consumer drives validation, so bind the run's user, and make the run's context current, for the output
        # validators and functions it runs.
        with _run_user.bind_user_id(self._run_ctx.user_id), run_step_scope(self._run_ctx, self._step_context_values):
            return await self._validate_response_output(message, allow_partial=allow_partial)

    async def _validate_response_output(self, message: _messages.ModelResponse, *, allow_partial: bool) -> OutputDataT:
        if not allow_partial and message.state == 'suspended' and self._output_schema.allows_pending_model_response:
            # The stream ended while the provider is still working on the response, as the run was asked to.
            return cast(OutputDataT, PendingModelResponse(response=message))
        final_result_event = self._raw_stream_response.final_result_event
        if final_result_event is None:
            raise exceptions.UnexpectedModelBehavior('Invalid response, unable to find output')  # pragma: no cover

        if not allow_partial and message.finish_reason == 'error' and not message.parts:
            # The adapter discarded the streamed output (e.g. Anthropic's `schema_enforcement_failed`); the
            # events already yielded it, and run_stream() can't retry, so say so instead of failing opaquely.
            raw_finish_reason = (message.provider_details or {}).get('finish_reason', 'error')
            raise exceptions.UnexpectedModelBehavior(
                f'The model ended the response with provider finish reason `{raw_finish_reason}`, so its '
                'streamed output was discarded and there is no output to validate. '
                '`run_stream()` cannot retry a discarded response; use `run()` instead.'
            )

        output_tool_name = final_result_event.tool_name

        try:
            return await self._validate_output(message, output_tool_name, allow_partial=allow_partial)
        except (ValidationError, exceptions.ModelRetry) as e:
            if not allow_partial:
                raise exceptions.UnexpectedModelBehavior(
                    'Output validation failed during streaming, and retries are not supported in `run_stream()`'
                ) from e
            raise

    async def _validate_output(
        self, message: _messages.ModelResponse, output_tool_name: str | None, *, allow_partial: bool
    ) -> OutputDataT:
        """Validate `message` as the output kind it holds: an output tool call, deferred tool calls, an image or text."""
        if self._output_schema.toolset and output_tool_name is not None:
            tool_call = next(
                (part for part in message.tool_calls if part.tool_name == output_tool_name),
                None,
            )
            if tool_call is None:
                raise exceptions.UnexpectedModelBehavior(  # pragma: no cover
                    f'Invalid response, unable to find tool call for {output_tool_name!r}'
                )
            return await self._validate_tool_output(
                tool_call,
                # As in `CallToolsNode`, only the tool call the response ended on can have been cut off.
                cut_off=message.finish_reason == 'length' and message.parts[-1] is tool_call,
                allow_partial=allow_partial,
            )
        elif deferred_tool_requests := _get_deferred_tool_requests(message.tool_calls, self._tool_manager):
            if not self._output_schema.allows_deferred_tools:
                raise exceptions.UserError(
                    'A deferred tool call was present, but `DeferredToolRequests` is not among output types. To resolve this, add `DeferredToolRequests` to the list of output types for this agent.'
                )
            return cast(OutputDataT, deferred_tool_requests)
        elif self._output_schema.allows_image and message.images:
            return await self._validate_image_output(message.images[0], allow_partial=allow_partial)
        elif text_processor := self._output_schema.text_processor:
            return await self._validate_text_output(
                text_processor,
                # `run_stream()` can't retry, so a transcript joins only text that is itself the output, not text that a
                # schema or a `TextOutput` function parses.
                _output_text(
                    message,
                    include_speech=not isinstance(
                        text_processor, BaseObjectOutputProcessor | TextFunctionOutputProcessor
                    ),
                ),
                # Only text parsed against a schema, as for `NativeOutput` and `PromptedOutput`, names the limit.
                cut_off=message.finish_reason == 'length' and isinstance(text_processor, BaseObjectOutputProcessor),
                allow_partial=allow_partial,
            )
        else:
            raise exceptions.UnexpectedModelBehavior(  # pragma: no cover
                'Invalid response, unable to process text output'
            )

    async def _validate_tool_output(
        self, tool_call: _messages.ToolCallPart, *, cut_off: bool, allow_partial: bool
    ) -> OutputDataT:
        """Validate an output tool call, whose arguments the token limit may have `cut_off`."""
        try:
            return await self._tool_manager.handle_output_tool_call(
                tool_call,
                schema=self._output_schema,
                allow_partial=allow_partial,
                wrap_validation_errors=False,
            )
        except ValidationError as e:
            # Say that the token limit cut the arguments off, as `CallToolsNode` does, rather than only that they're invalid.
            if cut_off and not allow_partial and are_tool_call_args_cut_off(tool_call):
                raise exceptions.IncompleteToolCall(incomplete_tool_call_message(self._max_tokens_getter())) from e
            raise

    async def _validate_text_output(
        self, text_processor: BaseOutputProcessor[OutputDataT], text: str, *, cut_off: bool, allow_partial: bool
    ) -> OutputDataT:
        """Run process hooks (including output validators) for text output, which the token limit may have `cut_off`."""
        run_ctx = replace(self._run_ctx, partial_output=allow_partial)
        try:
            return await run_output_with_hooks(
                text_processor,
                text=text,
                run_context=run_ctx,
                capability=self._root_capability,
                schema=self._output_schema,
                allow_partial=allow_partial,
                wrap_validation_errors=False,
                output_validators=self._output_validators,
            )
        except ValidationError as e:
            # Say that the token limit cut the output off, as `CallToolsNode` does, rather than only that it's invalid.
            if cut_off and not allow_partial and is_incomplete_json(e):
                raise exceptions.OutputTokenLimitExceeded(truncated_output_message(self._max_tokens_getter())) from e
            raise

    async def _validate_image_output(self, image: _messages.BinaryImage, *, allow_partial: bool) -> OutputDataT:
        """Run process hooks (including output validators) for image output."""
        run_ctx = replace(self._run_ctx, partial_output=allow_partial)
        return cast(
            OutputDataT,
            await run_image_process_hooks(
                image,
                capability=self._root_capability,
                run_context=run_ctx,
                schema=self._output_schema,
                wrap_validation_errors=False,
                output_validators=self._output_validators,
            ),
        )

    async def _stream_response_text(
        self, *, delta: bool = False, debounce_by: float | None = 0.1
    ) -> AsyncGenerator[str, None]:
        """Stream the response as an async iterable of text."""

        async def _stream_text_deltas() -> AsyncGenerator[str, None]:
            async with _utils.group_by_temporal(self._stream_text_deltas_ungrouped(), debounce_by) as group_iter:
                async for items in group_iter:
                    # Note: we are currently just dropping the part index on the group here
                    yield ''.join([content for content, _ in items])

        async with aclosing(_stream_text_deltas()) as deltas_iter:
            if delta:
                async for text in deltas_iter:
                    yield text
            else:
                # a quick benchmark shows it's faster to build up a string with concat when we're
                # yielding at each step
                deltas: list[str] = []
                live_stream = self._raw_stream_response
                async for text in deltas_iter:
                    if self._raw_stream_response is live_stream:
                        deltas.append(text)
                        yield ''.join(deltas)
                    else:
                        # The model stream was replaced mid-stream (see `_abandon_model_stream`), voiding its text.
                        parts = self.response.parts
                        yield ''.join(part.content for part in parts if isinstance(part, _messages.TextPart))

    async def _stream_text_deltas_ungrouped(self) -> AsyncIterator[tuple[str, int]]:
        """A "merged" iterator of the text already retrieved and the text received while streaming.

        `_stream_response_text` passes it to `_utils.group_by_temporal`.
        """
        # yields tuples of (text_content, part_index)
        # we don't currently make use of the part_index, but in principle this may be useful
        # so we retain it here for now to make possible future refactors simpler
        msg = self.response
        for i, part in enumerate(msg.parts):
            if isinstance(part, _messages.TextPart) and part.content:
                yield part.content, i

        last_text_index: int | None = None
        # Through `__aiter__`, which a subclass can override, and closed on the way out.
        events = aiter(self)
        try:
            async for event in events:
                if (
                    isinstance(event, _messages.PartStartEvent)
                    and isinstance(event.part, _messages.TextPart)
                    and event.part.content
                ):
                    last_text_index = event.index
                    yield event.part.content, event.index
                elif (
                    isinstance(event, _messages.PartDeltaEvent)
                    and isinstance(event.delta, _messages.TextPartDelta)
                    and event.delta.content_delta
                ):
                    last_text_index = event.index
                    yield event.delta.content_delta, event.index
                elif (
                    isinstance(event, _messages.PartStartEvent)
                    and isinstance(event.part, _messages.NativeToolCallPart)
                    and last_text_index is not None
                ):
                    # Text parts that are interrupted by a built-in tool call should not be joined together directly
                    yield '\n\n', event.index
                    last_text_index = None
                elif isinstance(event, _messages.ModelResponseRejectedEvent):
                    # The next attempt's response is another one: its tool call doesn't interrupt the rejected
                    # response's text.
                    last_text_index = None
        finally:
            await _utils.aclose_if_supported(events)

    def __aiter__(self) -> AsyncIterator[AgentStreamEvent]:
        """Stream [`AgentStreamEvent`][pydantic_ai.messages.AgentStreamEvent]s, interleaving events emitted into the run's event buffer."""
        if self._events_iterator is None:
            # Token-limit checks run after every event and only look at token counts, so skip the per-event
            # cost calculation that the `usage` property does and pass the cheaper token-only usage.
            base_iter = _get_usage_checking_stream_response(
                self._model_events(),
                self._usage_limits,
                lambda: self._initial_run_ctx_usage + self._raw_stream_response.usage,
                lambda: context_input_tokens(self._raw_stream_response._response_without_parts()),  # pyright: ignore[reportPrivateUsage]
            )
            # Wrap once, so a capability's `wrap_run_event_stream` sees each event exactly once no
            # matter how many times this stream is iterated (e.g. `stream_text()` then a drain).
            self._events_iterator = aiter(
                self._root_capability.wrap_run_event_stream(
                    self._run_ctx, stream=dispatch_event_stream(self._run_ctx, self._events_iter(base_iter))
                )
            )

        return self._pull_shared(self._events_iterator)

    async def aclose_events(self) -> None:
        """Close the event stream when a consumer walks away before exhausting it.

        The event iterator owns the capability chain, which can otherwise stay suspended with
        resources held, like a `ProcessEventStream` handler task parked on its receive stream.

        Any in-flight shared pull is cancelled and drained before the iterator is closed. The
        close is shielded because graph teardown can run inside an already-cancelled scope.

        The closed iterator is kept in place rather than discarded, so a later `__aiter__()` ends
        immediately instead of building a second chain (and a second handler) over a spent stream.
        """
        events_iterator = self._events_iterator
        if events_iterator is not None:
            for scope in self._pull_scopes:
                scope.cancel()
            with anyio.CancelScope(shield=True), run_step_scope(self._run_ctx, self._step_context_values):
                async with self._anext_lock:
                    await _utils.aclose_if_supported(events_iterator)

    async def _abandon_model_stream(
        self, replacement_response: Callable[[], Awaitable[_messages.ModelResponse | None]]
    ) -> bool:
        """Stop pulling the model stream, because its request is being torn down mid-stream.

        A capability's `wrap_model_request` can stop its handler while the stream is being consumed, for
        example a parallel input guardrail that blocks the prompt. Any in-flight pull is cancelled and drained,
        so the model stream can be closed without racing it. The consumer's iteration then continues with the
        events of the response `replacement_response` returns, ends if it returns `None`, or raises what it raises.

        Returns whether the stream was cut short: `False` if the consumer had already received all of it.
        """
        if self._model_stream_finished:
            return False
        self._replacement_response = replacement_response
        if self._model_pull_scope is not None:
            self._model_pull_scope.cancel()
        with anyio.CancelScope(shield=True):
            async with self._model_pull_lock:
                pass
        return True

    async def _rejected(
        self, streamed: _messages.ModelResponse, *, cut_short: bool
    ) -> _messages.ModelResponseRejectedEvent | None:
        """The event reporting that `streamed` was rejected, if it was."""
        if self._rejection is None:
            return None
        return await self._rejection(streamed, cut_short, self._attempt, self._reattempts)

    def _current_origin(self) -> _messages.ModelResponseOrigin:
        """The origin of the response the stream is streaming now, built on first use for each attempt."""
        if (origin := self._origin) is None:
            run_id = self._run_ctx.run_id
            assert run_id is not None, 'An agent run always has a `run_id`.'
            origin = self._origin = _messages.ModelResponseOrigin(
                run_id=run_id, run_step=self._run_ctx.run_step, attempt=self._attempt
            )
        return origin

    def _with_origin(self, event: ModelResponseStreamEvent) -> ModelResponseStreamEvent:
        """The event, stamped with the origin of the response it came from."""
        return replace(event, origin=self._current_origin())

    def _response_start_event(self) -> _messages.ModelResponseStartEvent:
        return response_start_event(self._current_origin(), self._raw_stream_response.get())

    def _response_end_event(
        self, status: _messages.ModelResponseEndStatus, *, error: Exception | None = None
    ) -> _messages.ModelResponseEndEvent:
        return response_end_event(self._current_origin(), status, self.response, self._run_ctx, error=error)

    async def _read_attempt(self, opened: OpenedStream) -> None:
        """Read `opened`, the stream of the attempt made after a rejected response, as the step's response from now on."""
        # A `cancel()` that landed between the rejection and this attempt's stream was meant for the response being
        # read, which is this one now.
        cancel_requested = self._raw_stream_response.cancelled
        # The rejected response's usage is already in the run's, so the usage snapshot is taken again.
        self._raw_stream_response = opened.stream
        self._model_request_parameters = opened.model_request_parameters
        self._model_id = opened.model_id
        self._attempt = opened.attempt
        self._origin = None
        self._model_stream_finished = False
        self._response_usage_recorded = False
        self._refresh_initial_run_ctx_usage()
        if cancel_requested:
            await self._raw_stream_response.cancel()

    async def _model_events(self) -> AsyncIterator[_ModelOrRejectionEvent]:
        """The model stream's events, followed by its replacement's if the stream was abandoned, stamped with their origin.

        Each response is opened and closed by `_with_boundaries`. A rejection of the streamed response is reported
        after its end event: before the next attempt's or the replacement's events, or last when nothing follows.
        When the request step makes another attempt instead of a rejected response, that attempt's stream is read
        next, the same way.
        """
        while self._replacement_response is None:
            async with aclosing(self._with_boundaries(self._live_model_events(), live=True)) as live_events:
                async for event in live_events:
                    yield event
            if self._replacement_response is not None:
                break
            streamed = self.response
            if not (rejected := await self._rejected(streamed, cut_short=False)):
                return
            yield rejected
            # Set along with `_rejection`, which reported the rejection this follows.
            assert self._next_stream is not None
            if (opened := await self._next_stream()) is None:
                return
            await self._read_attempt(opened)

        streamed = self.response
        response = await self._replacement_response()
        if rejected := await self._rejected(streamed, cut_short=True):
            yield rejected
        if response is not None:
            # The replacement is another response at the request step, streamed as its next attempt.
            self._attempt += 1
            self._origin = None
            self._raw_stream_response = models.CompletedStreamedResponse(
                response, model_request_parameters=self._model_request_parameters, replay_events=True
            )
            async with aclosing(self._with_boundaries(self._replacement_events(), live=False)) as replacement_events:
                async for event in replacement_events:
                    yield event

    async def _live_model_events(self) -> AsyncGenerator[ModelResponseStreamEvent, None]:
        """The model stream's events, until it ends or is abandoned for a replacement, stamped with their origin."""
        events = aiter(self._raw_stream_response)
        while self._replacement_response is None:
            event: ModelResponseStreamEvent | None = None
            with anyio.CancelScope() as self._model_pull_scope:
                async with self._model_pull_lock:
                    try:
                        event = await anext(events)
                    except StopAsyncIteration:
                        pass
            if self._replacement_response is not None:
                break
            if event is None:
                self._model_stream_finished = True
                return
            yield self._with_origin(event)

    async def _replacement_events(self) -> AsyncGenerator[ModelResponseStreamEvent, None]:
        """The events of the response that replaced an abandoned model stream, stamped with their origin."""
        async for event in self._raw_stream_response:
            yield self._with_origin(event)

    async def _with_boundaries(
        self, events: AsyncIterator[ModelResponseStreamEvent], *, live: bool
    ) -> AsyncGenerator[ModelResponseStreamEvent, None]:
        """`events`, opened by a `ModelResponseStartEvent` and closed by a `ModelResponseEndEvent`.

        `live` is whether `events` is the model stream itself, which is `'interrupted'` when it was abandoned.

        The start comes right before the first event, so it carries the model and provider names the stream knows by
        then. A stream with no events gets neither: it's a stand-in for a step that got no response, like a stream
        that failed to open, or its events were streamed elsewhere, like in a durable unit whose own stream sent them.
        """
        started = False
        try:
            async for event in events:
                if not started:
                    started = True
                    yield self._response_start_event()
                yield event
        except Exception as error:
            if started:
                yield self._response_end_event('failed', error=error)
            raise
        finally:
            await _utils.aclose_if_supported(events)
        if started:
            cut_short = live and self._replacement_response is not None and not self._model_stream_finished
            interrupted = cut_short or self._raw_stream_response.get().state == 'interrupted'
            yield self._response_end_event('interrupted' if interrupted else 'complete')

    async def _pull_shared(self, events_iterator: AsyncIterator[AgentStreamEvent]) -> AsyncIterator[AgentStreamEvent]:
        # Serialize access to the shared iterator. An early break from stream_text() can leave a
        # pending `anext()` task in group_by_temporal while cleanup/drain starts iterating the same
        # stream.
        while True:
            async with self._anext_lock:
                event: AgentStreamEvent | None = None
                # The consumer drives the stream, so each pull is a step of the run (see `run_step_scope`) for the
                # capability chain it advances, and nothing stays bound across the yield to the consumer.
                with anyio.CancelScope() as scope, run_step_scope(self._run_ctx, self._step_context_values):
                    self._pull_scopes.add(scope)
                    try:
                        try:
                            event = await anext(events_iterator)
                        except StopAsyncIteration:
                            return
                    finally:
                        self._pull_scopes.discard(scope)
                if scope.cancel_called:
                    return
                assert event is not None
            yield event

    async def _model_response_events(self) -> AsyncIterator[ModelResponseStreamEvent]:
        """Iterate only the model response stream events, dropping events emitted into the run's event buffer."""
        # Through `__aiter__`, which a subclass can override, and closed on the way out.
        events = aiter(self)
        try:
            async for event in events:
                if isinstance(
                    event,
                    _messages.PartStartEvent
                    | _messages.PartDeltaEvent
                    | _messages.PartEndEvent
                    | _messages.FinalResultEvent,
                ):
                    yield event
        finally:
            await _utils.aclose_if_supported(events)

    async def _events_iter(self, base_iter: AsyncIterator[_ModelOrRejectionEvent]) -> AsyncIterator[AgentStreamEvent]:
        try:
            while True:
                # Drain events emitted into the run's event buffer before each pull, so they interleave with the
                # model's own events. Events emitted while a pull is in flight surface on the next pull,
                # or through the response-handling node's stream once this stream is exhausted.
                while buffer := self._event_stream_buffer_getter():
                    yield buffer.pop(0)

                try:
                    event = await anext(base_iter)
                except StopAsyncIteration:
                    return
                except Exception as error:
                    # Raised around the model stream, like an exceeded usage limit, after the response started and
                    # before its own end: close the response it cut short.
                    if self._response_started:
                        self._response_started = False
                        yield self._response_end_event('failed', error=error)
                    raise

                self._track_open_response(event)
                yield event
        finally:
            await _utils.aclose_if_supported(base_iter)

    def _track_open_response(self, event: _ModelOrRejectionEvent) -> None:
        if isinstance(event, _messages.ModelResponseStartEvent):
            self._response_started = True
        elif isinstance(event, _messages.ModelResponseEndEvent):
            self._response_started = False


@dataclass(init=False)
class StreamedRunResult(Generic[AgentDepsT, OutputDataT]):
    """Result of a streamed run that returns structured data via a tool call."""

    _all_messages: list[_messages.ModelMessage]
    _new_message_index: int

    _stream_response: AgentStream[AgentDepsT, OutputDataT] | None = None
    _on_complete: Callable[[], Awaitable[None]] | None = None

    _run_result: AgentRunResult[OutputDataT] | None = None

    _settled_from: tuple[GraphAgentState, int] | None = None
    """The run's state, and where the messages this result adds to its copy of the history start.

    Set when the stream's own response ends the run, so the settled result keeps what the run's would: what saving the
    conversation it was given needs, and the full history when a capability dropped or rewrote messages.
    """

    _settled: AgentRunResult[OutputDataT] | None = field(default=None, init=False)
    """The settled result `result` built, so saving it to a store updates the one every later `result` returns."""

    is_complete: bool = field(default=False, init=False)
    """Whether the stream has all been received.

    This is set to `True` when one of
    [`stream_output`][pydantic_ai.result.StreamedRunResult.stream_output],
    [`stream_text`][pydantic_ai.result.StreamedRunResult.stream_text],
    [`stream_response`][pydantic_ai.result.StreamedRunResult.stream_response] or
    [`get_output`][pydantic_ai.result.StreamedRunResult.get_output] completes.
    """

    @overload
    def __init__(
        self,
        all_messages: list[_messages.ModelMessage],
        new_message_index: int,
        stream_response: AgentStream[AgentDepsT, OutputDataT] | None,
        on_complete: Callable[[], Awaitable[None]] | None,
        *,
        compactions: list[_messages.CompactionRecord] | None = None,
    ) -> None: ...

    @overload
    def __init__(
        self,
        all_messages: list[_messages.ModelMessage],
        new_message_index: int,
        *,
        run_result: AgentRunResult[OutputDataT],
    ) -> None: ...

    def __init__(
        self,
        all_messages: list[_messages.ModelMessage],
        new_message_index: int,
        stream_response: AgentStream[AgentDepsT, OutputDataT] | None = None,
        on_complete: Callable[[], Awaitable[None]] | None = None,
        run_result: AgentRunResult[OutputDataT] | None = None,
        *,
        compactions: list[_messages.CompactionRecord] | None = None,
    ) -> None:
        self._all_messages = all_messages
        self._new_message_index = new_message_index
        self._compactions = compactions if compactions is not None else []

        self._stream_response = stream_response
        self._on_complete = on_complete
        self._run_result = run_result
        self._traceparent_value: str | None = None
        """Captured when the stream finishes, while the agent run span is still open.

        A settled result is for handing the run to code that outlives the stream, which is exactly
        when the span has closed and the ambient trace context is gone, so it cannot be read lazily.
        """
        self._completion_raised = False
        """Whether finishing the run raised or was cancelled after the stream was received in full.

        `is_complete` is already `True` by then, and the output can't tell either: a validated output
        can be `None`, and a tool call can fail after the output was validated.
        """

    @property
    def result(self) -> AgentRunResult[OutputDataT]:
        """This run as an [`AgentRunResult`][pydantic_ai.run.AgentRunResult], once the stream has finished.

        A `StreamedRunResult` reads its values off the stream that is producing them, so it lives only as
        long as that stream does. `AgentRunResult` is the settled form of the same run — the same output,
        messages, usage and IDs — and it has a
        [serialized shape](../message-history.md#storing-complete-run-results) you can store and load. Reach
        for this to hand the run to code that outlives the stream.

        Raises:
            UserError: If the stream hasn't finished, was cancelled before producing an output, or the run
                stopped before it finished, so the run has no settled output to settle on.
        """
        from ._agent_graph import GraphAgentState
        from .run import AgentRunResult

        if (run_result := self._run_result or self._settled) is not None:
            return run_result
        elif self._stream_response is not None:
            if not self.is_complete:
                raise exceptions.UserError(
                    'The run is still streaming, so it has no settled result yet. Await `stream_output()`, '
                    '`stream_text()`, `stream_response()` or `get_output()` first.'
                )
            elif self._completion_raised:
                raise exceptions.UserError(
                    'The run stopped before it finished, so this run has no settled result. The messages recorded '
                    'until it stopped are still available from `all_messages()`.'
                )
            output, output_tool_name = self._stream_response._settled_output()  # pyright: ignore[reportPrivateUsage]
            state, start = self._settled_from or (GraphAgentState(), 0)
            result = AgentRunResult(
                output=output,
                _output_tool_name=output_tool_name,
                _state=replace(
                    state,
                    message_history=self._all_messages,
                    usage=self.usage,
                    run_id=self.run_id,
                    conversation_id=self.conversation_id,
                    metadata=self.metadata,
                    compactions=self._compactions,
                    appended_messages=self._settled_full_history(state.appended_messages, start),
                ),
                _new_message_index=self._new_message_index,
                _traceparent_value=self._traceparent_value,
            )
            # As in AgentRun.result, this isn't a dataclass field because a live workspace can't be serialized.
            result.__dict__['_workspace'] = self.workspace
            self._settled = result
            return result
        else:
            raise ValueError('No stream response or run result provided')  # pragma: no cover

    def _settled_full_history(self, record: AppendedMessages, start: int) -> AppendedMessages:
        """The full history for the settled result of a run whose history a capability rewrote, or an empty record."""
        from ._appended_messages import AppendedMessages

        if not record.full or record.messages is None:
            return AppendedMessages()
        # The run kept its full history when it ended, with the streamed response, which the run commits itself, but
        # not the request with the tool returns the stream added to its copy after it. Content queued at a deferred
        # pause is in both, recorded before the run committed the response, so the copy's order is kept for it.
        added = [message for message in self._all_messages[start:] if isinstance(message, _messages.ModelRequest)]
        in_copy = {id(message) for message in added}
        kept = [message for message in record.messages if id(message) not in in_copy]
        return AppendedMessages([*kept, *added], record.new_message_index, full=True)

    def all_messages(self, *, output_tool_return_content: str | None = None) -> list[_messages.ModelMessage]:
        """Return the history of _messages.

        Args:
            output_tool_return_content: The return content of the tool call to set in the last message.
                This provides a convenient way to modify the content of the output tool call if you want to continue
                the conversation and want to set the response to the output tool call. If `None`, the last message will
                not be modified.

        Returns:
            List of messages.
        """
        # this is a method to be consistent with the other methods
        if output_tool_return_content is not None:
            raise NotImplementedError('Setting output tool return content is not supported for this result type.')
        return self._all_messages

    def all_messages_json(self, *, output_tool_return_content: str | None = None) -> bytes:
        """Return all messages from [`all_messages`][pydantic_ai.result.StreamedRunResult.all_messages] as JSON bytes.

        Args:
            output_tool_return_content: The return content of the tool call to set in the last message.
                This provides a convenient way to modify the content of the output tool call if you want to continue
                the conversation and want to set the response to the output tool call. If `None`, the last message will
                not be modified.

        Returns:
            JSON bytes representing the messages.
        """
        return _messages.ModelMessagesTypeAdapter.dump_json(
            self.all_messages(output_tool_return_content=output_tool_return_content)
        )

    def new_messages(self, *, output_tool_return_content: str | None = None) -> list[_messages.ModelMessage]:
        """Return the messages produced during this run.

        Messages provided via `message_history` and messages from older runs are excluded.

        Args:
            output_tool_return_content: The return content of the tool call to set in the last message.
                This provides a convenient way to modify the content of the output tool call if you want to continue
                the conversation and want to set the response to the output tool call. If `None`, the last message will
                not be modified.

        Returns:
            List of new messages.
        """
        return self.all_messages(output_tool_return_content=output_tool_return_content)[self._new_message_index :]

    def new_messages_json(self, *, output_tool_return_content: str | None = None) -> bytes:  # pragma: no cover
        """Return new messages from [`new_messages`][pydantic_ai.result.StreamedRunResult.new_messages] as JSON bytes.

        Args:
            output_tool_return_content: The return content of the tool call to set in the last message.
                This provides a convenient way to modify the content of the output tool call if you want to continue
                the conversation and want to set the response to the output tool call. If `None`, the last message will
                not be modified.

        Returns:
            JSON bytes representing the new messages.
        """
        return _messages.ModelMessagesTypeAdapter.dump_json(
            self.new_messages(output_tool_return_content=output_tool_return_content)
        )

    async def stream_output(self, *, debounce_by: float | None = 0.1) -> AsyncIterator[OutputDataT]:
        """Stream the output as an async iterable.

        The pydantic validator for structured data will be called in
        [partial mode](https://docs.pydantic.dev/dev/concepts/experimental/#partial-validation)
        on each iteration.

        Args:
            debounce_by: by how much (if at all) to debounce/group the output chunks by. `None` means no debouncing.
                Debouncing is particularly important for long structured outputs to reduce the overhead of
                performing validation as each token is received.

        Returns:
            An async iterable of the response data.
        """
        if self._run_result is not None:
            yield self._run_result.output
            await self._marked_completed()
        elif self._stream_response is not None:
            output: OutputDataT | None = None
            outputs = self._stream_response.stream_output(debounce_by=debounce_by)
            # Closed on the way out, as `stream_text` closes what it reads.
            try:
                async for output in outputs:
                    yield output
            finally:
                await _utils.aclose_if_supported(outputs)
            await self._marked_completed(self.response)
            if isinstance(output, DeferredToolRequests):
                # Calls a tool deferred while running join a `DeferredToolRequests` output only once the run has
                # completed, so the final output is yielded again if they changed it.
                processed = await self._stream_response.get_output()
                if processed != output:
                    yield processed
        else:
            raise ValueError('No stream response or run result provided')  # pragma: no cover

    async def stream_text(self, *, delta: bool = False, debounce_by: float | None = 0.1) -> AsyncIterator[str]:
        """Stream the text result as an async iterable.

        !!! note
            [`TextOutput`][pydantic_ai.output.TextOutput] functions are not applied — use
            [`stream_output()`][pydantic_ai.result.StreamedRunResult.stream_output] instead.
            Result validators will NOT be called on the text result if `delta=True`.

        Args:
            delta: if `True`, yield each chunk of text as it is received, if `False` (default), yield the full text
                up to the current point.
            debounce_by: by how much (if at all) to debounce/group the response chunks by. `None` means no debouncing.
                Debouncing is particularly important for long structured responses to reduce the overhead of
                performing validation as each token is received.
        """
        if self._run_result is not None:  # pragma: no cover
            # We can't really get here, as `_run_result` is only set in `run_stream` when `CallToolsNode` produces `DeferredToolRequests` output
            # as a result of a tool function raising `CallDeferred` or `ApprovalRequired`.
            # That'll change if we ever support something like `raise EndRun(output: OutputT)` where `OutputT` could be `str`.
            if not isinstance(self._run_result.output, str):
                raise exceptions.UserError('stream_text() can only be used with text responses')
            yield self._run_result.output
            await self._marked_completed()
        elif self._stream_response is not None:
            texts = self._stream_response.stream_text(delta=delta, debounce_by=debounce_by)
            # Closed on the way out, also when the consumer stops early, raises or is cancelled, rather than whenever
            # it's garbage collected.
            try:
                async for text in texts:
                    yield text
            finally:
                await _utils.aclose_if_supported(texts)
            await self._marked_completed(self.response)
        else:
            raise ValueError('No stream response or run result provided')  # pragma: no cover

    async def stream_response(self, *, debounce_by: float | None = 0.1) -> AsyncIterator[_messages.ModelResponse]:
        """Stream the response as an async iterable of `ModelResponse` snapshots.

        Each yielded `ModelResponse` is the current state of the response: `response.state` is
        `'incomplete'` while streaming is in flight and `'complete'` (or `'interrupted'` if
        [`cancel()`][pydantic_ai.result.StreamedRunResult.cancel] was called) on the final yield.
        It stays `'incomplete'` on the final yield if the model detected that the stream ended before the
        provider's terminal event.

        Args:
            debounce_by: by how much (if at all) to debounce/group the response chunks by. `None` means no debouncing.
                Debouncing is particularly important for long structured responses to reduce the overhead of
                performing validation as each token is received.

        Returns:
            An async iterable of `ModelResponse` snapshots.
        """
        if self._run_result is not None:
            yield self.response
            await self._marked_completed()
        elif self._stream_response is not None:
            last_msg: _messages.ModelResponse | None = None
            responses = self._stream_response.stream_response(debounce_by=debounce_by)
            # Closed on the way out, as `stream_text` closes what it reads.
            try:
                async for msg in responses:
                    yield msg
                    last_msg = msg
            finally:
                await _utils.aclose_if_supported(responses)
            # `AgentStream.stream_response` always yields the final response, so `last_msg` is set.
            # Pass it to `_marked_completed` so `run_id` and `conversation_id` are stamped onto the
            # same instance the caller still holds a reference to in their iteration.
            assert last_msg is not None
            await self._marked_completed(last_msg)
        else:
            raise ValueError('No stream response or run result provided')  # pragma: no cover

    async def get_output(self) -> OutputDataT:
        """Stream the whole response, validate and return it."""
        if self._run_result is not None:
            output = self._run_result.output
            await self._marked_completed()
            return output
        elif self._stream_response is not None:
            output = await self._stream_response.get_output()
            await self._marked_completed(self.response)
            if isinstance(output, DeferredToolRequests):
                # Calls a tool deferred while running join a `DeferredToolRequests` output only once the run has
                # completed, so read it again.
                output = await self._stream_response.get_output()
            return output
        else:
            raise ValueError('No stream response or run result provided')  # pragma: no cover

    @property
    def response(self) -> _messages.ModelResponse:
        """Return the current state of the response."""
        if self._run_result is not None:
            return self._run_result.response
        elif self._stream_response is not None:
            return self._stream_response.response
        else:
            raise ValueError('No stream response or run result provided')  # pragma: no cover

    @property
    def compactions(self) -> list[_messages.CompactionRecord]:
        """The compactions this run kept so far, in the order it kept them.

        The message history only shows the compacted history:
        [`new_messages()`][pydantic_ai.result.StreamedRunResult.new_messages] are this run's messages still in it. Each
        [`CompactionRecord`][pydantic_ai.messages.CompactionRecord] says what it replaced, so you can tell which
        messages were summarized, for example to store the conversation's full log. A compaction made for an attempt
        that then failed isn't included.
        """
        if self._run_result is not None:
            return self._run_result.compactions
        return self._compactions

    @property
    def metadata(self) -> dict[str, Any] | None:
        """Metadata associated with this agent run, if configured."""
        if self._run_result is not None:
            return self._run_result.metadata
        elif self._stream_response is not None:
            return self._stream_response.metadata
        else:
            return None

    @property
    def workspace(self) -> Workspace:
        """The workspace used by this run."""
        if self._run_result is not None:
            return self._run_result.workspace
        elif self._stream_response is not None:
            return self._stream_response._run_ctx.workspace  # pyright: ignore[reportPrivateUsage]
        else:
            raise ValueError('No stream response or run result provided')  # pragma: no cover

    @property
    def usage(self) -> RunUsage:
        """Return the usage of the whole run.

        !!! note
            This won't return the full usage until the stream is finished.
        """
        if self._run_result is not None:
            return self._run_result.usage
        elif self._stream_response is not None:
            return self._stream_response.usage
        else:
            raise ValueError('No stream response or run result provided')  # pragma: no cover

    @property
    def timestamp(self) -> datetime:
        """Get the timestamp of the response."""
        if self._run_result is not None:
            return self._run_result.timestamp
        elif self._stream_response is not None:
            return self._stream_response.timestamp
        else:
            raise ValueError('No stream response or run result provided')  # pragma: no cover

    @property
    def run_id(self) -> str:
        """The unique identifier for the agent run."""
        if self._run_result is not None:
            return self._run_result.run_id
        elif self._stream_response is not None:
            return self._stream_response.run_id
        else:
            raise ValueError('No stream response or run result provided')  # pragma: no cover

    @property
    def conversation_id(self) -> str:
        """The unique identifier for the conversation this run belongs to."""
        if self._run_result is not None:
            return self._run_result.conversation_id
        elif self._stream_response is not None:
            return self._stream_response.conversation_id
        else:
            raise ValueError('No stream response or run result provided')  # pragma: no cover

    async def validate_response_output(
        self, message: _messages.ModelResponse, *, allow_partial: bool = False
    ) -> OutputDataT:
        """Validate a structured result message."""
        if self._run_result is not None:
            return self._run_result.output
        elif self._stream_response is not None:
            return await self._stream_response.validate_response_output(message, allow_partial=allow_partial)
        else:
            raise ValueError('No stream response or run result provided')  # pragma: no cover

    def _record_response(self, message: _messages.ModelResponse) -> None:
        """Append a model response to the message history with the correct run and conversation IDs."""
        if self._stream_response:  # pragma: no branch
            message.run_id = self._stream_response.run_id
            message.conversation_id = self._stream_response.conversation_id
        self._all_messages.append(message)

    async def _marked_completed(self, message: _messages.ModelResponse | None = None) -> None:
        from ._instrumentation import current_otel_traceparent

        if self.is_complete:
            return
        self.is_complete = True
        self._traceparent_value = current_otel_traceparent()
        if message is not None:
            self._record_response(message)
        if self._on_complete is not None:
            try:
                await self._on_complete()
            # `BaseException`, as a run cancelled while it finishes didn't finish either.
            except BaseException:
                self._completion_raised = True
                raise

    async def cancel(self) -> None:
        """Cancel local stream consumption and request provider shutdown.

        Whether this stops remote generation or closes the underlying transport depends on the provider SDK.

        The interrupted response state is recorded in the message history so that
        `all_messages()` includes it. If the provider had already finished the response when `cancel()` arrived,
        there is nothing to interrupt: `cancel()` doesn't mark the run complete or record the response. It is
        recorded, and `result` becomes available, once the stream is consumed (e.g. with `get_output()`).

        This stops only the current model response; the run continues. To end the whole run,
        use [`AgentRun.cancel()`][pydantic_ai.run.AgentRun.cancel] or
        [`RunContext.cancel()`][pydantic_ai.tools.RunContext.cancel].
        """
        if self._stream_response is not None:  # pragma: no branch
            await self._stream_response.cancel()
            # Record the interrupted response in _all_messages so all_messages()
            # includes it. is_complete guard prevents double-append if the stream
            # was already fully consumed before cancel was called. A response the provider
            # had already finished isn't interrupted, so the run still finishes normally.
            if not self.is_complete and self.response.state != 'complete':
                self.is_complete = True
                self._record_response(self.response)

    @property
    def cancelled(self) -> bool:
        """Whether the stream has been cancelled via `cancel()`."""
        if self._stream_response is not None:
            return self._stream_response.cancelled
        # Only reachable via a `wrap_run` short-circuit, where there is no stream.
        return False  # pragma: no cover


class StreamedRunResultSync(Generic[AgentDepsT, OutputDataT]):
    """Synchronous wrapper for [`StreamedRunResult`][pydantic_ai.result.StreamedRunResult] that only exposes sync methods.

    All of the run's async work happens on the caller's event loop. Context-manager and iterator
    lifecycles remain in stable tasks, so cancel scopes entered and exited by the agent graph never
    straddle tasks and OpenTelemetry spans stay correctly nested. The wrapper must be used and closed
    on the thread where it was created.

    This is a synchronous context manager; the underlying stream is cleaned up on exit:

    ```python
    from pydantic_ai import Agent

    agent = Agent('openai:gpt-5.2')

    def main():
        with agent.run_stream_sync('What is the capital of the UK?') as response:
            print(response.get_output())
            #> The capital of the UK is London.
    ```

    Using it without a `with` block also works for backwards compatibility. Garbage collection requests
    best-effort cleanup on the owner loop, but it cannot drive a stopped owner loop from another thread
    or while another loop is running. A `with` block should be used whenever deterministic cleanup matters.
    """

    _streamed_run_result: StreamedRunResult[AgentDepsT, OutputDataT]

    def __init__(self, run_stream_cm: AbstractAsyncContextManager[StreamedRunResult[AgentDepsT, OutputDataT]]) -> None:
        if isinstance(run_stream_cm, StreamedRunResult):
            # This wrapper used to take an already-entered `StreamedRunResult`, but it now needs the
            # `run_stream()` context manager so it can enter it in a stable task. Construct it via
            # `agent.run_stream_sync(...)` instead. TODO (v3): remove this check.
            raise TypeError(
                '`StreamedRunResultSync` now takes the `run_stream()` context manager rather than an '
                'already-entered `StreamedRunResult`; use `agent.run_stream_sync(...)` to construct it.'
            )
        self._bridge = SyncStreamBridge(run_stream_cm, async_alternative='`run_stream`')
        self._streamed_run_result = self._bridge.stream

    def __enter__(self) -> Self:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_val: BaseException | None,
        exc_tb: TracebackType | None,
    ) -> None:
        self._bridge.shutdown((exc_type, exc_val, exc_tb))

    def all_messages(self, *, output_tool_return_content: str | None = None) -> list[_messages.ModelMessage]:
        """Return the history of messages.

        Args:
            output_tool_return_content: The return content of the tool call to set in the last message.
                This provides a convenient way to modify the content of the output tool call if you want to continue
                the conversation and want to set the response to the output tool call. If `None`, the last message will
                not be modified.

        Returns:
            List of messages.
        """
        return self._streamed_run_result.all_messages(output_tool_return_content=output_tool_return_content)

    def all_messages_json(self, *, output_tool_return_content: str | None = None) -> bytes:  # pragma: no cover
        """Return all messages from [`all_messages`][pydantic_ai.result.StreamedRunResultSync.all_messages] as JSON bytes.

        Args:
            output_tool_return_content: The return content of the tool call to set in the last message.
                This provides a convenient way to modify the content of the output tool call if you want to continue
                the conversation and want to set the response to the output tool call. If `None`, the last message will
                not be modified.

        Returns:
            JSON bytes representing the messages.
        """
        return self._streamed_run_result.all_messages_json(output_tool_return_content=output_tool_return_content)

    def new_messages(self, *, output_tool_return_content: str | None = None) -> list[_messages.ModelMessage]:
        """Return the messages produced during this run.

        Messages provided via `message_history` and messages from older runs are excluded.

        Args:
            output_tool_return_content: The return content of the tool call to set in the last message.
                This provides a convenient way to modify the content of the output tool call if you want to continue
                the conversation and want to set the response to the output tool call. If `None`, the last message will
                not be modified.

        Returns:
            List of new messages.
        """
        return self._streamed_run_result.new_messages(output_tool_return_content=output_tool_return_content)

    def new_messages_json(self, *, output_tool_return_content: str | None = None) -> bytes:  # pragma: no cover
        """Return new messages from [`new_messages`][pydantic_ai.result.StreamedRunResultSync.new_messages] as JSON bytes.

        Args:
            output_tool_return_content: The return content of the tool call to set in the last message.
                This provides a convenient way to modify the content of the output tool call if you want to continue
                the conversation and want to set the response to the output tool call. If `None`, the last message will
                not be modified.

        Returns:
            JSON bytes representing the new messages.
        """
        return self._streamed_run_result.new_messages_json(output_tool_return_content=output_tool_return_content)

    def stream_output(self, *, debounce_by: float | None = 0.1) -> Iterator[OutputDataT]:
        """Stream the output as an iterable.

        The pydantic validator for structured data will be called in
        [partial mode](https://docs.pydantic.dev/dev/concepts/experimental/#partial-validation)
        on each iteration.

        Args:
            debounce_by: by how much (if at all) to debounce/group the output chunks by. `None` means no debouncing.
                Debouncing is particularly important for long structured outputs to reduce the overhead of
                performing validation as each token is received.

        Returns:
            An iterable of the response data.
        """
        result = self._streamed_run_result
        return self._bridge.stream_sync(lambda: result.stream_output(debounce_by=debounce_by))

    def stream_text(self, *, delta: bool = False, debounce_by: float | None = 0.1) -> Iterator[str]:
        """Stream the text result as an iterable.

        !!! note
            [`TextOutput`][pydantic_ai.output.TextOutput] functions are not applied — use
            [`stream_output()`][pydantic_ai.result.StreamedRunResultSync.stream_output] instead.
            Result validators will NOT be called on the text result if `delta=True`.

        Args:
            delta: if `True`, yield each chunk of text as it is received, if `False` (default), yield the full text
                up to the current point.
            debounce_by: by how much (if at all) to debounce/group the response chunks by. `None` means no debouncing.
                Debouncing is particularly important for long structured responses to reduce the overhead of
                performing validation as each token is received.
        """
        result = self._streamed_run_result
        return self._bridge.stream_sync(lambda: result.stream_text(delta=delta, debounce_by=debounce_by))

    def stream_response(self, *, debounce_by: float | None = 0.1) -> Iterator[_messages.ModelResponse]:
        """Stream the response as an iterable of `ModelResponse` snapshots.

        Each yielded `ModelResponse` is the current state of the response: `response.state` is
        `'incomplete'` while streaming is in flight and `'complete'` on the final yield.
        It stays `'incomplete'` on the final yield if the model detected that the stream ended before the
        provider's terminal event.

        Args:
            debounce_by: by how much (if at all) to debounce/group the response chunks by. `None` means no debouncing.
                Debouncing is particularly important for long structured responses to reduce the overhead of
                performing validation as each token is received.

        Returns:
            An iterable of `ModelResponse` snapshots.
        """
        result = self._streamed_run_result
        return self._bridge.stream_sync(lambda: result.stream_response(debounce_by=debounce_by))

    def get_output(self) -> OutputDataT:
        """Stream the whole response, validate and return it."""
        return self._bridge.call(self._streamed_run_result.get_output)

    @property
    def response(self) -> _messages.ModelResponse:
        """Return the current state of the response."""
        return self._streamed_run_result.response

    @property
    def usage(self) -> RunUsage:
        """Return the usage of the whole run.

        !!! note
            This won't return the full usage until the stream is finished.
        """
        return self._streamed_run_result.usage

    @property
    def timestamp(self) -> datetime:
        """Get the timestamp of the response."""
        return self._streamed_run_result.timestamp

    @property
    def run_id(self) -> str:
        """The unique identifier for the agent run."""
        return self._streamed_run_result.run_id

    @property
    def conversation_id(self) -> str:
        """The unique identifier for the conversation this run belongs to."""
        return self._streamed_run_result.conversation_id

    @property
    def metadata(self) -> dict[str, Any] | None:
        """Metadata associated with this agent run, if configured."""
        return self._streamed_run_result.metadata

    @property
    def compactions(self) -> list[_messages.CompactionRecord]:
        """The compactions this run kept so far.

        See [`StreamedRunResult.compactions`][pydantic_ai.result.StreamedRunResult.compactions].
        """
        return self._streamed_run_result.compactions

    @property
    def workspace(self) -> Workspace:
        """The workspace used by this run."""
        return self._streamed_run_result.workspace

    def validate_response_output(self, message: _messages.ModelResponse, *, allow_partial: bool = False) -> OutputDataT:
        """Validate a structured result message."""
        return self._bridge.call(
            lambda: self._streamed_run_result.validate_response_output(message, allow_partial=allow_partial),
        )

    @property
    def is_complete(self) -> bool:
        """Whether the stream has all been received.

        This is set to `True` when one of
        [`stream_output`][pydantic_ai.result.StreamedRunResultSync.stream_output],
        [`stream_text`][pydantic_ai.result.StreamedRunResultSync.stream_text],
        [`stream_response`][pydantic_ai.result.StreamedRunResultSync.stream_response] or
        [`get_output`][pydantic_ai.result.StreamedRunResultSync.get_output] completes.
        """
        return self._streamed_run_result.is_complete


@dataclass(repr=False)
class FinalResult(Generic[OutputDataT]):
    """Marker class storing the final output of an agent run and associated metadata."""

    output: OutputDataT
    """The final result data."""

    tool_name: str | None = None
    """Name of the final output tool; `None` if the output came from unstructured text content."""

    tool_call_id: str | None = None
    """ID of the tool call that produced the final output; `None` if the output came from unstructured text content."""

    __repr__ = _utils.dataclasses_no_defaults_repr


def _cancelled_stream_error() -> exceptions.UserError:
    return exceptions.UserError(
        'The stream was cancelled before it produced an output, so this run has no settled '
        'result. The messages recorded up to the interruption are still available from '
        '`all_messages()`.'
    )


def _get_usage_checking_stream_response(
    events: AsyncIterator[_ModelOrRejectionEvent],
    limits: UsageLimits | None,
    get_usage: Callable[[], RunUsage],
    get_request_input_tokens: Callable[[], int],
) -> AsyncIterator[_ModelOrRejectionEvent]:
    if limits is not None and limits.has_token_limits():

        async def _usage_checking_iterator():
            try:
                async for item in events:
                    if isinstance(item, _messages.ModelResponseStartEvent | _messages.ModelResponseEndEvent):
                        # A response's boundaries aren't model output: a limit its last usage report exceeds is
                        # enforced once the response completes, as before they were streamed.
                        yield item
                        continue
                    # Omitted usage is warned about once the response completes, not on every event.
                    limits._check_token_limits(get_usage())  # pyright: ignore[reportPrivateUsage]
                    # A resumed response's input tokens take a merge to read, so only pay for it when the limit is set.
                    if limits.per_request_input_tokens_limit is not None:
                        limits.check_per_request_input_tokens(get_request_input_tokens())
                    yield item
            finally:
                await _utils.aclose_if_supported(events)

        return _usage_checking_iterator()
    else:
        return events


def _get_deferred_tool_requests(
    tool_calls: Iterable[_messages.ToolCallPart], tool_manager: ToolManager[AgentDepsT]
) -> DeferredToolRequests | None:
    """Get the deferred tool requests from the model response tool calls."""
    approvals: list[_messages.ToolCallPart] = []
    calls: list[_messages.ToolCallPart] = []
    # A call to a tool of a capability the application unloaded, and nothing has loaded again, is refused when tool
    # calls are processed, as `ToolManager` does, so it isn't a request for the application to carry out.
    ctx = tool_manager.ctx
    unloaded = (
        context_code_unloaded_capability_ids(ctx).keys() - ctx.active_capability_ids if ctx is not None else set[str]()
    )

    for tool_call in tool_calls:
        tool_def = tool_manager.get_tool_def(tool_call.tool_name)
        if tool_def is not None and tool_def.capability_id not in unloaded:
            if tool_def.kind == 'unapproved':
                approvals.append(tool_call)
            elif tool_def.kind == 'external':
                calls.append(tool_call)

    if not calls and not approvals:
        return None

    return DeferredToolRequests(calls=calls, approvals=approvals)


def _output_text(message: _messages.ModelResponse, *, include_speech: bool) -> str:
    """The text of a streamed response that `AgentStream.validate_response_output` validates as output."""
    text = ''
    text_before_native_tool_call = ''
    for part in message.parts:
        if isinstance(part, _messages.TextPart) or (include_speech and isinstance(part, _messages.SpeechPart)):
            text += part.content
        elif isinstance(part, _messages.NativeToolCallPart):
            # Text parts before a built-in tool call are essentially thoughts,
            # not part of the final result output, so we reset the accumulated text
            text_before_native_tool_call = text or text_before_native_tool_call
            text = ''
    # Unless no text or function tool call follows the last native tool call (see `CallToolsNode`).
    if not message.tool_calls:
        text = text or text_before_native_tool_call
    return text
