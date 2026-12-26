from __future__ import annotations as _annotations

from collections.abc import AsyncGenerator, AsyncIterator, Awaitable, Callable, Iterable, Iterator, Sequence
from contextlib import asynccontextmanager
from dataclasses import KW_ONLY, dataclass, field
from datetime import datetime
from itertools import chain
from typing import Any, TypeAlias, assert_never, overload

import anyio

from .. import _utils, usage
from .._instrumentation import get_instructions
from .._run_context import RunContext
from .._utils import PeekableAsyncStream
from ..messages import (
    BinaryContent,
    CompactionPart,
    FilePart,
    InstructionBaselinePart,
    InstructionDeltaPart,
    ModelMessage,
    ModelRequest,
    ModelRequestPart,
    ModelResponse,
    ModelResponsePart,
    ModelResponseStreamEvent,
    NativeToolCallPart,
    NativeToolReturnPart,
    SpeechPart,
    SystemPromptPart,
    TextContent,
    TextPart,
    ThinkingPart,
    ToolAvailabilityDeltaPart,
    ToolCallPart,
    ToolReturnPart,
    UserContent,
    UserPromptPart,
)
from ..native_tools import AbstractNativeTool
from ..profiles import ModelProfile, ModelProfileSpec
from ..settings import ModelSettings
from ..tools import ToolDefinition
from . import (
    ModelRequestParameters,
    StreamedResponse,
    _has_instruction_state,  # pyright: ignore[reportPrivateUsage]
    _sendable_request_parts,  # pyright: ignore[reportPrivateUsage]
    _unprepared_part_error,  # pyright: ignore[reportPrivateUsage]
    _UnpreparedPart,  # pyright: ignore[reportPrivateUsage]
    _unprojected_instruction_delta_error,  # pyright: ignore[reportPrivateUsage]
)
from ._in_memory_batch import InMemoryBatchModel


@dataclass(init=False)
class FunctionModel(InMemoryBatchModel):
    """A model controlled by a local function.

    Apart from `__init__`, all methods are private or match those of the base class.
    """

    # A test double has no wire, so its "renderer" is whatever the test simulates: declaring every
    # mode makes the `profile=` handed to it the whole simulation (no claim still means no channel),
    # instead of requiring a subclass to restate what the profile already says.
    supported_tool_deferral_modes = frozenset({'standalone', 'with_tool_search'})
    supported_tool_addition_modes = frozenset({'by_reference', 'with_definitions'})
    # Nor is there a model to tell what the `<system>` tag means, and the announcement would show up in every
    # history a test inspects.
    _announces_lookalike_notes = False
    # A test function receives a summary as the part it is, like a model request it inspects.
    _renders_compaction_summary = True

    function: FunctionDef | None
    stream_function: StreamFunctionDef | None

    _model_name: str = field(repr=False)
    _system: str = field(default='function', repr=False)

    @overload
    def __init__(
        self,
        function: FunctionDef,
        *,
        model_name: str | None = None,
        profile: ModelProfileSpec | None = None,
        settings: ModelSettings | None = None,
    ) -> None: ...

    @overload
    def __init__(
        self,
        *,
        stream_function: StreamFunctionDef,
        model_name: str | None = None,
        profile: ModelProfileSpec | None = None,
        settings: ModelSettings | None = None,
    ) -> None: ...

    @overload
    def __init__(
        self,
        function: FunctionDef,
        *,
        stream_function: StreamFunctionDef,
        model_name: str | None = None,
        profile: ModelProfileSpec | None = None,
        settings: ModelSettings | None = None,
    ) -> None: ...

    def __init__(
        self,
        function: FunctionDef | None = None,
        *,
        stream_function: StreamFunctionDef | None = None,
        model_name: str | None = None,
        profile: ModelProfileSpec | None = None,
        settings: ModelSettings | None = None,
    ):
        """Initialize a `FunctionModel`.

        Either `function` or `stream_function` must be provided, providing both is allowed.

        Args:
            function: The function to call for non-streamed requests.
            stream_function: The function to call for streamed requests.
            model_name: The name of the model. If not provided, a name is generated from the function names,
                falling back to the class name for a callable that has no `__name__`.
            profile: The model profile to use.
            settings: Model-specific settings that will be used as defaults for this model.
        """
        if function is None and stream_function is None:
            raise TypeError('Either `function` or `stream_function` must be provided')

        self.function = function
        self.stream_function = stream_function

        function_name = (
            getattr(self.function, '__name__', type(self.function).__name__) if self.function is not None else ''
        )
        stream_function_name = (
            getattr(self.stream_function, '__name__', type(self.stream_function).__name__)
            if self.stream_function is not None
            else ''
        )
        self._model_name = model_name or f'function:{function_name}:{stream_function_name}'

        # Use a default profile that supports JSON schema and object output if none provided
        if profile is None:
            profile = ModelProfile(
                supports_json_schema_output=True,
                supports_json_object_output=True,
            )
        super().__init__(settings=settings, profile=profile)

    async def request(
        self,
        messages: list[ModelMessage],
        model_settings: ModelSettings | None,
        model_request_parameters: ModelRequestParameters,
    ) -> ModelResponse:
        _check_instruction_deltas_projected(messages)
        model_settings, model_request_parameters = self.prepare_request(
            model_settings,
            model_request_parameters,
        )
        agent_info = AgentInfo(
            function_tools=model_request_parameters.declared_function_tools,
            allow_text_output=model_request_parameters.allow_text_output,
            output_tools=model_request_parameters.output_tools,
            model_settings=model_settings,
            model_request_parameters=model_request_parameters,
            instructions=get_instructions(messages, model_request_parameters),
        )

        assert self.function is not None, 'FunctionModel must receive a `function` to support non-streamed requests'

        result: ModelResponse | Awaitable[ModelResponse]
        if _utils.is_async_callable(self.function):
            result = self.function(messages, agent_info)
        else:
            result = await _utils.run_in_executor(self.function, messages, agent_info)
        # A plain `def` may also return an awaitable, which `run_in_executor` would leave un-awaited.
        response = await _utils.await_maybe(result)
        assert isinstance(response, ModelResponse), response
        response.model_name = self._model_name
        # Add usage data if not already present
        if not response.usage.has_values() and not response.usage.unmeasured_requests:
            response.usage = _estimate_usage(
                chain(messages, [response]),
                allow_tool_availability_deltas=self.tool_addition_mode is not None,
            )
        return response

    @asynccontextmanager
    async def request_stream(
        self,
        messages: list[ModelMessage],
        model_settings: ModelSettings | None,
        model_request_parameters: ModelRequestParameters,
        run_context: RunContext[Any] | None = None,
    ) -> AsyncGenerator[StreamedResponse]:
        _check_instruction_deltas_projected(messages)
        model_settings, model_request_parameters = self.prepare_request(
            model_settings,
            model_request_parameters,
        )
        agent_info = AgentInfo(
            function_tools=model_request_parameters.declared_function_tools,
            allow_text_output=model_request_parameters.allow_text_output,
            output_tools=model_request_parameters.output_tools,
            model_settings=model_settings,
            model_request_parameters=model_request_parameters,
            instructions=get_instructions(messages, model_request_parameters),
        )

        assert self.stream_function is not None, (
            'FunctionModel must receive a `stream_function` to support streamed requests'
        )

        response_stream: PeekableAsyncStream[
            str | DeltaToolCalls | DeltaThinkingCalls | BuiltinToolCallsReturns,
            AsyncIterator[str | DeltaToolCalls | DeltaThinkingCalls | BuiltinToolCallsReturns],
        ] = PeekableAsyncStream(self.stream_function(messages, agent_info))

        try:
            first = await response_stream.peek()
            if isinstance(first, _utils.Unset):
                raise ValueError('Stream function must return at least one item')

            yield FunctionStreamedResponse(
                model_request_parameters=model_request_parameters,
                _model_name=self._model_name,
                _iter=response_stream,
            )
        finally:
            # Closing can wait for a pending pull's lock before reaching the user's
            # generator, so protect the entire close from an already-cancelled scope.
            with anyio.CancelScope(shield=True):
                await response_stream.aclose()

    @property
    def provider(self) -> None:
        return None

    @property
    def model_name(self) -> str:
        """The model name."""
        return self._model_name

    @property
    def system(self) -> str:
        """The system / model provider."""
        return self._system

    @classmethod
    def supported_native_tools(cls) -> frozenset[type[AbstractNativeTool]]:
        """FunctionModel supports all builtin tools for testing flexibility."""
        from ..native_tools import SUPPORTED_NATIVE_TOOLS

        return SUPPORTED_NATIVE_TOOLS


@dataclass(frozen=True, kw_only=True)
class AgentInfo:
    """Information about an agent.

    This is passed as the second to functions used within [`FunctionModel`][pydantic_ai.models.function.FunctionModel].
    """

    function_tools: list[ToolDefinition]
    """The function tools available on this agent.

    These are the tools registered via the [`tool`][pydantic_ai.agent.Agent.tool] and
    [`tool_plain`][pydantic_ai.agent.Agent.tool_plain] decorators.
    """
    allow_text_output: bool
    """Whether a plain text output is allowed."""
    output_tools: list[ToolDefinition]
    """The tools that can called to produce the final output of the run."""
    model_settings: ModelSettings | None
    """The model settings passed to the run call."""
    model_request_parameters: ModelRequestParameters
    """The model request parameters passed to the run call."""
    instructions: str | None
    """The instructions passed to model."""


@dataclass
class DeltaToolCall:
    """Incremental change to a tool call.

    Used to describe a chunk when streaming structured responses.
    """

    name: str | None = None
    """Incremental change to the name of the tool."""

    json_args: str | None = None
    """Incremental change to the arguments as JSON"""

    _: KW_ONLY

    tool_call_id: str | None = None
    """Incremental change to the tool call ID."""


@dataclass(kw_only=True)
class DeltaThinkingPart:
    """Incremental change to a thinking part.

    Used to describe a chunk when streaming thinking responses.
    """

    content: str | None = None
    """Incremental change to the thinking content."""
    signature: str | None = None
    """Incremental change to the thinking signature."""


DeltaToolCalls: TypeAlias = dict[int, DeltaToolCall]
"""A mapping of tool call IDs to incremental changes."""

DeltaThinkingCalls: TypeAlias = dict[int, DeltaThinkingPart]
"""A mapping of thinking call IDs to incremental changes."""

BuiltinToolCallsReturns: TypeAlias = dict[int, NativeToolCallPart | NativeToolReturnPart]

FunctionDef: TypeAlias = Callable[[list[ModelMessage], AgentInfo], ModelResponse | Awaitable[ModelResponse]]
"""A function used to generate a non-streamed response.

Any callable with this signature works: a plain `def`, an `async def`, or an instance with a `__call__`
method of either kind. An async callable is awaited directly; a sync one is run in a worker thread.
"""

StreamFunctionDef: TypeAlias = Callable[
    [list[ModelMessage], AgentInfo], AsyncIterator[str | DeltaToolCalls | DeltaThinkingCalls | BuiltinToolCallsReturns]
]
"""A function used to generate a streamed response.

Any callable with this signature works: an async generator function, a plain `def` returning an async
iterator, or an instance with a `__call__` of either kind. What matters is the value returned, not the
callable — an `async def __call__` that *returns* an async iterator instead of yielding does not match,
and its coroutine is never awaited.

While this is defined as having return type of `AsyncIterator[str | DeltaToolCalls | DeltaThinkingCalls | BuiltinTools]`, it should
really be considered as `AsyncIterator[str] | AsyncIterator[DeltaToolCalls] | AsyncIterator[DeltaThinkingCalls]`,

E.g. you need to yield all text, all `DeltaToolCalls`, all `DeltaThinkingCalls`, or all `BuiltinToolCallsReturns`, not mix them.
"""


@dataclass
class FunctionStreamedResponse(StreamedResponse):
    """Implementation of `StreamedResponse` for [FunctionModel][pydantic_ai.models.function.FunctionModel]."""

    _model_name: str
    _iter: AsyncIterator[str | DeltaToolCalls | DeltaThinkingCalls | BuiltinToolCallsReturns]
    _timestamp: datetime = field(default_factory=_utils.now_utc)

    def __post_init__(self):
        self._usage += _estimate_usage([])

    async def _get_event_iterator(self) -> AsyncIterator[ModelResponseStreamEvent]:
        async for item in self._iter:
            for event in self._map_item(item):
                yield event

    def _map_item(
        self, item: str | DeltaToolCalls | DeltaThinkingCalls | BuiltinToolCallsReturns
    ) -> Iterator[ModelResponseStreamEvent]:
        if isinstance(item, str):
            response_tokens = _estimate_string_tokens(item)
            self._usage += usage.RequestUsage(output_tokens=response_tokens)
            yield from self._parts_manager.handle_text_delta(vendor_part_id='content', content=item)
        elif isinstance(item, dict) and item:
            for dtc_index, delta in item.items():
                yield from self._map_delta(dtc_index, delta)

    def _map_delta(
        self, index: int, delta: DeltaThinkingPart | DeltaToolCall | NativeToolCallPart | NativeToolReturnPart
    ) -> Iterator[ModelResponseStreamEvent]:
        match delta:
            case DeltaThinkingPart():
                yield from self._map_thinking_delta(index, delta)
            case DeltaToolCall():
                yield from self._map_tool_call_delta(index, delta)
            case NativeToolCallPart():
                yield from self._map_native_tool_call(index, delta)
            case NativeToolReturnPart():
                yield from self._map_native_tool_return(index, delta)
            case _:
                assert_never(delta)

    def _map_thinking_delta(self, index: int, delta: DeltaThinkingPart) -> Iterator[ModelResponseStreamEvent]:
        if delta.content:  # pragma: no branch
            response_tokens = _estimate_string_tokens(delta.content)
            self._usage += usage.RequestUsage(output_tokens=response_tokens)
        yield from self._parts_manager.handle_thinking_delta(
            vendor_part_id=index,
            content=delta.content,
            signature=delta.signature,
            provider_name='function' if delta.signature else None,
        )

    def _map_tool_call_delta(self, index: int, delta: DeltaToolCall) -> Iterator[ModelResponseStreamEvent]:
        if delta.json_args:
            response_tokens = _estimate_string_tokens(delta.json_args)
            self._usage += usage.RequestUsage(output_tokens=response_tokens)
        yield from self._parts_manager.handle_tool_call_delta_events(
            vendor_part_id=index,
            tool_name=delta.name,
            args=delta.json_args,
            tool_call_id=delta.tool_call_id,
        )

    def _map_native_tool_call(self, index: int, part: NativeToolCallPart) -> Iterator[ModelResponseStreamEvent]:
        if content := part.args_as_json_str():  # pragma: no branch
            response_tokens = _estimate_string_tokens(content)
            self._usage += usage.RequestUsage(output_tokens=response_tokens)
        yield self._parts_manager.handle_part(vendor_part_id=index, part=part)

    def _map_native_tool_return(self, index: int, part: NativeToolReturnPart) -> Iterator[ModelResponseStreamEvent]:
        if content := part.model_response_str():  # pragma: no branch
            response_tokens = _estimate_string_tokens(content)
            self._usage += usage.RequestUsage(output_tokens=response_tokens)
        yield self._parts_manager.handle_part(vendor_part_id=index, part=part)

    async def close_stream(self) -> None:
        # FunctionModel has no underlying connection to close.
        pass

    @property
    def model_name(self) -> str:
        """Get the model name of the response."""
        return self._model_name

    @property
    def provider_name(self) -> None:
        """Get the provider name."""
        return None

    @property
    def provider_url(self) -> None:
        """Get the provider base URL."""
        return None

    @property
    def timestamp(self) -> datetime:
        """Get the timestamp of the response."""
        return self._timestamp


def _check_instruction_deltas_projected(messages: Iterable[ModelMessage]) -> None:
    """Reject canonical instruction changes before they reach the user's callback, like any adapter would."""
    if _has_instruction_state(messages):
        raise _unprojected_instruction_delta_error()


def _estimate_usage(
    messages: Iterable[ModelMessage], *, allow_tool_availability_deltas: bool = False
) -> usage.RequestUsage:
    """Very rough guesstimate of the token usage associated with a series of messages.

    This is designed to be used solely to give plausible numbers for testing!

    `allow_tool_availability_deltas` mirrors the calling model's profile: a delta part is
    legitimately present when the profile advertises a native tool-addition channel, and a
    contract violation (`prepare_messages` was skipped) otherwise.
    """
    # there seem to be about 50 tokens of overhead for both Gemini and OpenAI calls, so add that here ¯\_(ツ)_/¯
    request_tokens = 50
    response_tokens = 0
    for message in messages:
        if isinstance(message, ModelRequest):
            for part in _sendable_request_parts(message.parts):
                request_tokens += _estimate_request_part_tokens(part, allow_tool_availability_deltas)
        elif isinstance(message, ModelResponse):
            for part in message.parts:
                response_tokens += _estimate_response_part_tokens(part)
        else:
            assert_never(message)
    return usage.RequestUsage(
        input_tokens=request_tokens,
        output_tokens=response_tokens,
    )


def _estimate_request_part_tokens(part: ModelRequestPart, allow_tool_availability_deltas: bool) -> int:
    if isinstance(part, SystemPromptPart | UserPromptPart):
        return _estimate_string_tokens(part.content)
    elif isinstance(part, ToolReturnPart):
        return _estimate_string_tokens(part.model_response_str())
    elif isinstance(part, (InstructionBaselinePart, InstructionDeltaPart)):
        raise _unprojected_instruction_delta_error()
    elif isinstance(part, ToolAvailabilityDeltaPart) and allow_tool_availability_deltas:
        return _estimate_string_tokens(' '.join(part.tools_added))
    elif isinstance(part, _UnpreparedPart):
        raise _unprepared_part_error(part)
    elif isinstance(part, SpeechPart):
        # A direct `FunctionModel.request()` doesn't run `Model.prepare_messages`, so
        # user speech can arrive unconverted; estimate from the transcript like the
        # response side below rather than undercounting the turn to zero.
        return _estimate_string_tokens(part.content)
    else:
        assert_never(part)


def _estimate_response_part_tokens(part: ModelResponsePart) -> int:
    match part:
        case TextPart():
            return _estimate_string_tokens(part.content)
        case ThinkingPart():
            return _estimate_string_tokens(part.content)
        case ToolCallPart() | NativeToolCallPart():
            return 1 + _estimate_string_tokens(part.args_as_json_str())
        case NativeToolReturnPart():
            return _estimate_string_tokens(part.model_response_str())
        case FilePart():
            return _estimate_string_tokens([part.content])
        case CompactionPart():
            # A provider's own compaction item is opaque state, not text the model reads.
            return 0
        case SpeechPart():
            return _estimate_string_tokens(part.content)
        case _:
            assert_never(part)


def _estimate_string_tokens(content: str | Sequence[UserContent]) -> int:
    if not content:
        return 0

    if isinstance(content, str):
        return _utils.estimate_string_tokens(content)

    tokens = 0
    for part in content:
        if isinstance(part, str | TextContent):
            text = part if isinstance(part, str) else part.content
            tokens += _utils.estimate_string_tokens(text)
        elif isinstance(part, BinaryContent):
            tokens += len(part.data)
        # TODO(Marcelo): We need to study how we can estimate the tokens for AudioUrl or ImageUrl.

    return tokens
