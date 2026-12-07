"""Internal building blocks shared by the bundled `durable_exec` integrations.

Not public API. The surface third-party durable-execution integrations should
build on is the wrapper hierarchy ([`WrapperAgent`][pydantic_ai.agent.WrapperAgent]
/ [`WrapperModel`][pydantic_ai.models.wrapper.WrapperModel] /
[`WrapperToolset`][pydantic_ai.toolsets.WrapperToolset]) plus the
[`AbstractCapability`][pydantic_ai.capabilities.AbstractCapability] hooks.
A first-class integration surface for runtimes is tracked as
[#5477](https://github.com/pydantic/pydantic-ai/issues/5477); until then these
helpers are reserved for the bundled `temporal`, `dbos`, and `prefect`
integrations.
"""

import sys
from collections.abc import AsyncGenerator, AsyncIterable, AsyncIterator, Awaitable, Callable
from contextlib import asynccontextmanager
from dataclasses import dataclass, field, replace
from typing import Any, Literal, TypeAlias, TypeVar

from pydantic_ai._model_request_attempts import AttemptTiming, mark_attempt_timing
from pydantic_ai._run_context import get_current_request_attempt
from pydantic_ai._unsupported_settings import suppress_warnings as suppress_unsupported_setting_warnings
from pydantic_ai._utils import disable_threads
from pydantic_ai.agent import Agent, EventStreamHandler
from pydantic_ai.agent.abstract import AbstractAgent
from pydantic_ai.capabilities import Instrumentation
from pydantic_ai.capabilities.abstract import AbstractCapability, leaf_capabilities
from pydantic_ai.capabilities.retry_on_model_errors import RetryOnModelErrors
from pydantic_ai.capabilities.wrapper import WrapperCapability
from pydantic_ai.exceptions import UserError
from pydantic_ai.messages import ModelMessage, ModelResponse, ModelResponseStreamEvent
from pydantic_ai.models import CompletedStreamedResponse, Model, ModelRequestContext, ModelRequestParameters
from pydantic_ai.models._request_timeout import RequestDeadline
from pydantic_ai.models._streamed_before_failing import mark_streamed_before_failing, streamed_before_failing
from pydantic_ai.models._unwrap import unwrap_model
from pydantic_ai.models.instrumented import InstrumentationSettings
from pydantic_ai.models.wrapper import WrapperModel
from pydantic_ai.output import StructuredOutputMode
from pydantic_ai.settings import ModelSettings
from pydantic_ai.tools import RunContext
from pydantic_ai.usage import RequestUsage

__all__ = [
    'CountTokensResult',
    'DurableModel',
    'ResolvedOutputModeResult',
    'SegmentExecutor',
    'StreamedActivityResult',
    'StreamedModelRequestResult',
    'TimedStreamResult',
    'agent_instrumentation_settings',
    'disable_threads',
    'consume_event_stream',
    'managed_model_scope',
    'mark_resolved_output_mode',
    'mark_streamed_before_failing',
    'reject_serving_wrapper',
    'resolved_output_mode',
    'streamed_before_failing',
    'unwrap_model',
]


def agent_instrumentation_settings(
    agent: AbstractAgent[Any, Any], *, model_instrumentation: InstrumentationSettings | None = None
) -> InstrumentationSettings | None:
    """The instrumentation the agent's runs resolve, for a durable unit that has the agent but not the run.

    In the run's order: an `Instrumentation` capability on the agent wins, then `model_instrumentation` (those of the
    `InstrumentedModel` the unit runs, when it knows it), then `Agent.instrument_all()` and `agent.instrument`.
    What a single run adds, such as an `Instrumentation` passed to `run()`, isn't visible here.
    """
    explicit = [leaf for leaf in leaf_capabilities(agent.root_capability) if isinstance(leaf, Instrumentation)]
    if explicit:
        return explicit[-1].settings
    if model_instrumentation is not None:
        return model_instrumentation
    return agent._resolve_instrumentation_settings() if isinstance(agent, Agent) else None  # pyright: ignore[reportPrivateUsage]


@asynccontextmanager
async def managed_model_scope(model: Model, *, owned: bool) -> AsyncGenerator[Model]:
    """Context-manage a model when the current durable unit owns it.

    The model's `__aexit__` return value is deliberately discarded, so it cannot
    suppress an error raised by the durable unit's body.
    """
    if not owned:
        yield model
        return

    active_model = await model.__aenter__()
    try:
        yield active_model
    except BaseException:
        await model.__aexit__(*sys.exc_info())
        raise
    else:
        await model.__aexit__(None, None, None)


def reject_serving_wrapper(
    model: WrapperModel, wrap: Callable[[Model], Model], agent_class: str, durability_class: str
) -> Model:
    """Refuse a capability's model wrapper on a deprecated durable agent, which sends requests without applying it."""
    if wrap(model.wrapped) is model.wrapped:
        return model
    raise UserError(
        f'`{agent_class}` does not support capabilities that wrap the model, such as `BatchModelRequests`. '
        f'Use `{durability_class}` instead.'
    )


@dataclass(kw_only=True)
class StreamedActivityResult:
    """The streamed model request result recorded by durability capabilities before 2.60.

    Carries both the final `ModelResponse` and the raw events captured from the live
    model stream inside the boundary. New results are the bare `ModelResponse`, or a
    `ResolvedOutputModeResult`; this shape is only decoded from histories, steps, and task
    results recorded earlier, whose events are replayed exactly as recorded.
    """

    response: ModelResponse
    events: list[ModelResponseStreamEvent]


@dataclass(kw_only=True)
class ResolvedOutputModeResult:
    """A streamed model request's final response, with the output mode the model that answered resolved `'auto'` to.

    The run replays the response against the parameters it prepares again, in which the model resolves `'auto'`. A
    model that answers through others, like a [`FallbackModel`][pydantic_ai.models.fallback.FallbackModel], leaves
    `'auto'` to the one that answers, so for such a model a durable unit returns this instead of the bare
    `ModelResponse`, and the run prepares the replay's parameters with that mode.
    """

    response: ModelResponse
    output_mode: StructuredOutputMode


@dataclass(kw_only=True)
class TimedStreamResult:
    """A streamed model request's final response, with when its durable unit started the request and how long it ran.

    Returned by the unit of an engine that checks what the run hands its durable units on a replay, like Hatchet,
    whose run times an attempt a hook cut short by the stream the unit ran (see
    `_ContinuationStreamedResponse.durable_timing`). Measured in workflow code instead, the timing would differ on a
    replay, and with it the `ModelResponseRejectedEvent` handed to the event stream handler's unit.

    Attributes:
        response: The final response.
        timing: When the unit started the request, and how long it ran until the stream ended.
        output_mode: The output mode the model that answered resolved `'auto'` to, as on a `ResolvedOutputModeResult`.
    """

    response: ModelResponse
    timing: AttemptTiming
    output_mode: StructuredOutputMode | None = None


StreamedModelRequestResult: TypeAlias = (
    ModelResponse | ResolvedOutputModeResult | TimedStreamResult | StreamedActivityResult
)
"""What a streamed model request's durable unit returns: the final response, alone or with the output mode it resolved
`'auto'` to and the unit's timing, or a recorded `StreamedActivityResult`."""


@dataclass(kw_only=True)
class CountTokensResult:
    """What a token-counting durable unit returns, recorded so that a replay sees what the count did.

    Attributes:
        usage: The counted usage, or `None` when counting raised `error`.
        framework_metadata: The `__pydantic_ai__` metadata keys the count added to or changed on the request it
            counted. The run copies them onto its own request: the unit counted a deserialized copy, or the
            journal served its recorded result without counting.
        error: The class name and message of the `NotImplementedError` (a model that can't count) or `UserError`
            (a request it can't count) that counting raised. It crosses as data, so an engine records it instead
            of retrying the unit, and the run raises it as its original class.
    """

    usage: RequestUsage | None = None
    framework_metadata: dict[str, Any] = field(default_factory=dict[str, Any])
    error: tuple[Literal['NotImplementedError', 'UserError'], str] | None = None


_RESOLVED_OUTPUT_MODE = '_pydantic_ai_resolved_output_mode'


def mark_resolved_output_mode(error: BaseException, output_mode: StructuredOutputMode) -> None:
    """Mark `error`, which ended a model stream partway through, with the output mode its answering model resolved.

    Like a completed stream's `ResolvedOutputModeResult`, this is only set when the unit's model answers through
    others, like a `FallbackModel`, alongside what the stream produced (see `mark_streamed_before_failing`). The
    run replays that output against the parameters prepared with this mode, as it can't resolve `'auto'` itself.
    """
    setattr(error, _RESOLVED_OUTPUT_MODE, output_mode)


def resolved_output_mode(error: BaseException) -> StructuredOutputMode | None:
    """The output mode `mark_resolved_output_mode` put on `error`, if any."""
    output_mode = getattr(error, _RESOLVED_OUTPUT_MODE, None)
    return output_mode if output_mode in ('tool', 'native', 'prompted') else None


def _completed_stream(
    result: StreamedModelRequestResult,
    replay_request_parameters: Callable[[StructuredOutputMode | None], ModelRequestParameters],
) -> CompletedStreamedResponse:
    """The stream the run consumes for what a durable unit's streamed model request returned."""
    output_mode: StructuredOutputMode | None = None
    timing: AttemptTiming | None = None
    replay_events: bool | list[ModelResponseStreamEvent] = True
    if isinstance(result, StreamedActivityResult):
        response, replay_events = result.response, result.events
    elif isinstance(result, ResolvedOutputModeResult):
        response, output_mode = result.response, result.output_mode
    elif isinstance(result, TimedStreamResult):
        response, output_mode, timing = result.response, result.output_mode, result.timing
    else:
        # The durable unit consumed the live stream, delivering it to any in-boundary handler;
        # workflow-side, each part replays as one event carrying its full content.
        response = result
    stream = CompletedStreamedResponse(
        response,
        model_request_parameters=replay_request_parameters(output_mode),
        replay_events=replay_events,
    )
    if timing is not None:
        mark_attempt_timing(stream, timing)
    return stream


class _StreamedThenFailed(CompletedStreamedResponse):
    """Replays what a stream produced in its durable unit, then raises the error that ended it there."""

    def __init__(
        self, response: ModelResponse, *, model_request_parameters: ModelRequestParameters, error: Exception
    ) -> None:
        super().__init__(response, model_request_parameters=model_request_parameters, replay_events=True)
        self._error = error

    async def _get_event_iterator(self) -> AsyncIterator[ModelResponseStreamEvent]:
        async for event in super()._get_event_iterator():
            yield event
        raise self._error


_ResultT = TypeVar('_ResultT')

SegmentExecutor: TypeAlias = Callable[[ModelRequestContext], Awaitable[_ResultT]]
"""Executes one model-request segment inside an engine's durable unit (activity/step/task).

Receives a fresh `ModelRequestContext` carrying the segment's messages/settings/parameters
(each continuation segment of a suspended response differs from the original request).
"""


def without_compacted_history(model: Model | str, messages: list[ModelMessage]) -> list[ModelMessage]:
    """The messages a durable unit is given for a request: from the latest compaction part the model sends on.

    The model drops the history before a provider's compaction part it sends when it makes the request, so cutting
    there first changes nothing it's sent. It changes what the engine records as the unit's input, which would
    otherwise carry the whole conversation on every request after a compaction: the history keeps every message. A
    model that doesn't send compaction parts, like one choosing between others, or one only known by name until the
    unit resolves it, is given the history as it is.
    """
    if isinstance(model, str) or not (concrete := unwrap_model(model))._honors_compaction_boundaries:  # pyright: ignore[reportPrivateUsage]
        return messages
    return concrete._trim_before_compaction(messages)  # pyright: ignore[reportPrivateUsage]


class DurableModel(WrapperModel):
    """Dispatches each model-request segment through its own durable unit.

    The bundled durability capabilities install this before the wrapped request lifecycle,
    then repair it in their innermost `before_model_request` hook if an outer hook swaps the model, so the
    continuation loop (Anthropic `pause_turn`, OpenAI background mode) checkpoints every
    suspended segment durably and a failed segment retries alone, while everything else
    (`profile`, `settings`, `continuation_delay`, ...) is answered by the wrapped
    workflow-side model. Everything engine-specific lives in the executors, each running one
    request / streamed request / compaction / cancellation / token count inside the engine's
    activity, step, or task. Installing it before the before-hook chain also routes model-side
    compaction through the durable operation.
    """

    def __init__(
        self,
        wrapped: Model,
        *,
        request_segment: SegmentExecutor[ModelResponse],
        request_stream_segment: SegmentExecutor[StreamedModelRequestResult],
        compact_messages_segment: Callable[[ModelRequestContext, str | None], Awaitable[ModelResponse]],
        cancel_suspended_response_segment: Callable[[ModelResponse], Awaitable[None]],
        count_tokens_segment: SegmentExecutor[RequestUsage],
    ):
        super().__init__(wrapped)
        self._request_segment = request_segment
        self._request_stream_segment = request_stream_segment
        self._compact_messages_segment = compact_messages_segment
        self._cancel_suspended_response_segment = cancel_suspended_response_segment
        self._count_tokens_segment = count_tokens_segment

    async def request(
        self,
        messages: list[ModelMessage],
        model_settings: ModelSettings | None,
        model_request_parameters: ModelRequestParameters,
    ) -> ModelResponse:
        segment_context = ModelRequestContext(
            model=self.wrapped,
            messages=without_compacted_history(self.wrapped, messages),
            model_settings=model_settings,
            model_request_parameters=model_request_parameters,
            attempt=get_current_request_attempt(),
        )
        return await self._request_segment(segment_context)

    @asynccontextmanager
    async def request_stream(
        self,
        messages: list[ModelMessage],
        model_settings: ModelSettings | None,
        model_request_parameters: ModelRequestParameters,
        run_context: RunContext[Any] | None = None,
    ) -> AsyncGenerator[CompletedStreamedResponse]:
        segment_context = ModelRequestContext(
            model=self.wrapped,
            messages=without_compacted_history(self.wrapped, messages),
            model_settings=model_settings,
            model_request_parameters=model_request_parameters,
            attempt=get_current_request_attempt(),
        )

        def replay_request_parameters(output_mode: StructuredOutputMode | None = None) -> ModelRequestParameters:
            # The replay classifies each part against the parameters the unit's model sent, such as the output mode
            # `'auto'` resolves to. They're prepared once the unit returns, so a request the model rejects still fails
            # inside the unit; the unit's model already warned about the settings it ignores. A stream from a model
            # that answers through others, like a `FallbackModel`, comes with the mode the answering model resolved
            # `'auto'` to, whether it completed or failed partway through, as preparing the request again here
            # wouldn't resolve it.
            parameters = model_request_parameters
            if output_mode is not None:
                parameters = parameters.with_default_output_mode(output_mode)
                if output_mode != 'tool':
                    # As the answering model sent them: Native and Prompted Output don't offer the output tools.
                    parameters = replace(parameters, output_tools=[])
            with suppress_unsupported_setting_warnings():
                return self.wrapped.prepare_request(model_settings, parameters)[1]

        try:
            result = await self._request_stream_segment(segment_context)
        except Exception as error:
            if (partial := streamed_before_failing(error)) is None:
                raise
            # The stream failed after it produced output, so it's handed over as a stream that fails partway
            # through rather than one that failed to open.
            stream: CompletedStreamedResponse = _StreamedThenFailed(
                partial, model_request_parameters=replay_request_parameters(resolved_output_mode(error)), error=error
            )
        else:
            stream = _completed_stream(result, replay_request_parameters)
        yield stream

    async def cancel_suspended_response(self, response: ModelResponse) -> None:
        await self._cancel_suspended_response_segment(response)

    async def count_tokens(
        self,
        messages: list[ModelMessage],
        model_settings: ModelSettings | None,
        model_request_parameters: ModelRequestParameters,
    ) -> RequestUsage:
        segment_context = ModelRequestContext(
            model=self.wrapped,
            messages=messages,
            model_settings=model_settings,
            model_request_parameters=model_request_parameters,
        )
        return await self._count_tokens_segment(segment_context)

    def _start_request_deadline(self, model_settings: ModelSettings | None, *, stream: bool) -> RequestDeadline | None:
        # This side only gets a streamed segment once the durable unit has consumed it, so the unit enforces the
        # `first_event_timeout` deadline, and this side just `request_timeout`'s.
        return super()._start_request_deadline(model_settings, stream=False)

    def _with_serving_wrapper(self, wrap: Callable[[Model], Model]) -> Model:
        # The requests are sent from the durable unit, which wraps the model it rebuilds there, so this side only
        # wraps the model that answers `continuation_delay` and the like.
        if (wrapped := wrap(self.wrapped)) is self.wrapped:
            return self
        return DurableModel(
            wrapped,
            request_segment=self._request_segment,
            request_stream_segment=self._request_stream_segment,
            compact_messages_segment=self._compact_messages_segment,
            cancel_suspended_response_segment=self._cancel_suspended_response_segment,
            count_tokens_segment=self._count_tokens_segment,
        )

    async def compact_messages(
        self, request_context: ModelRequestContext, *, instructions: str | None = None
    ) -> ModelResponse:
        return await self._compact_messages_segment(request_context, instructions)


async def consume_event_stream(
    *,
    run_context: RunContext[Any],
    stream: AsyncIterable[ModelResponseStreamEvent],
    handler: EventStreamHandler[Any] | None,
) -> None:
    """Consume a live model stream inside a durable-execution boundary.

    If a handler is provided, it consumes the live stream inside the boundary. Any
    events it leaves unconsumed are drained, so the stream's final response is complete.
    The events aren't shipped back to the workflow, which replays the final response instead.

    Args:
        run_context: The current agent run context.
        stream: The live model stream.
        handler: Optional handler to run inside the durable boundary.
    """

    async def passthrough() -> AsyncIterator[ModelResponseStreamEvent]:
        async for event in stream:
            yield event

    # One iterator, so draining resumes where the handler stopped.
    events = passthrough()
    if handler is not None:
        await handler(run_context, events)

    async for _ in events:
        pass


def has_retry_on_model_errors(capability: AbstractCapability[Any]) -> bool:
    """Whether the agent's capabilities include `RetryOnModelErrors`, including one a wrapper capability wraps.

    `apply` doesn't visit what a wrapper wraps, like the capability a `DynamicCapability` returned for the run, whose
    hooks still run, so wrappers are unwrapped here.
    """
    found = False

    def visit(cap: AbstractCapability[Any]) -> None:
        nonlocal found
        if isinstance(cap, WrapperCapability):
            found = found or has_retry_on_model_errors(cap.wrapped)
        found = found or isinstance(cap, RetryOnModelErrors)

    capability.apply(visit)
    return found
