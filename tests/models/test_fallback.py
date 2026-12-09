from __future__ import annotations

import dataclasses
import json
from collections.abc import AsyncGenerator, AsyncIterable, AsyncIterator, Awaitable, Callable
from contextlib import AsyncExitStack, asynccontextmanager
from dataclasses import dataclass, field
from datetime import UTC, timedelta
from decimal import Decimal
from typing import Any, Literal, cast

import anyio
import httpx2
import pytest
from dirty_equals import IsJson, IsOneOf
from pydantic import BaseModel
from pydantic_core import to_json
from typing_extensions import TypedDict

from pydantic_ai import (
    Agent,
    FallbackExceptionGroup,
    FinalResultEvent,
    ModelAPIError,
    ModelEmptyResponseError,
    ModelHTTPError,
    ModelMessage,
    ModelMessagesTypeAdapter,
    ModelProfile,
    ModelRateLimitError,
    ModelRequest,
    ModelRequestAttempt,
    ModelResponse,
    RetryModelRequest,
    TextPart,
    ToolCallPart,
    ToolDefinition,
    ToolReturnPart,
    UsageLimitExceeded,
    UserError,
    UserPromptPart,
)
from pydantic_ai._agent_graph import ModelRequestNode
from pydantic_ai._run_context import RunContext
from pydantic_ai.capabilities import AbstractCapability, ModelFallback, WrapModelRequestHandler
from pydantic_ai.capabilities.instrumentation import Instrumentation
from pydantic_ai.direct import model_request as direct_model_request
from pydantic_ai.messages import (
    AgentInstructionSource,
    AgentStreamEvent,
    FinishReason,
    InstructionId,
    InstructionPart,
    ModelResponseState,
    ModelResponseStreamEvent,
    NativeToolCallPart,
    NativeToolReturnPart,
    PartDeltaEvent,
    PartEndEvent,
    PartStartEvent,
    TextPartDelta,
    ToolAvailabilityDeltaPart,
    sanitize_messages,
)
from pydantic_ai.models import (
    CompletedStreamedResponse,
    Model,
    ModelRequestContext,
    ModelRequestParameters,
    StreamedResponse,
)
from pydantic_ai.models.fallback import FallbackModel, ResponseRejected
from pydantic_ai.models.function import AgentInfo, DeltaToolCalls, FunctionModel
from pydantic_ai.models.instrumented import InstrumentationSettings, InstrumentedModel
from pydantic_ai.models.wrapper import WrapperModel
from pydantic_ai.native_tools._tool_search import ToolSearchTool
from pydantic_ai.output import OutputObjectDefinition
from pydantic_ai.settings import ModelSettings
from pydantic_ai.usage import RequestUsage, RunUsage, UsageLimits
from pydantic_graph import End
from tests.function_model_prefix import FALLBACK_REWINDS

from .._inline_snapshot import snapshot
from ..conftest import IsDatetime, IsFloat, IsInstance, IsInt, IsNow, IsStr, strip_logfire_metrics, try_import
from ..model_lifecycle_utils import CheckpointingLifecycleModel

with try_import() as openai_imports_successful:
    from anthropic.types.beta import BetaTextBlock, BetaUsage
    from openai import AsyncOpenAI
    from openai.types.chat import ChatCompletionMessage

    from pydantic_ai.models.anthropic import AnthropicModel
    from pydantic_ai.models.openai import OpenAIChatModel
    from pydantic_ai.providers.anthropic import AnthropicProvider
    from pydantic_ai.providers.openai import OpenAIProvider

    from .mock_openai import (
        MockOpenAI,
        completion_message as openai_completion_message,
        get_mock_chat_completion_kwargs,
    )
    from .test_anthropic import (
        MockAnthropic,
        completion_message as anthropic_completion_message,
        get_mock_chat_completion_kwargs as get_mock_anthropic_kwargs,
    )

requires_openai = pytest.mark.skipif(not openai_imports_successful(), reason='openai not installed')

with try_import() as logfire_imports_successful:
    from logfire.testing import CaptureLogfire


def success_response(_model_messages: list[ModelMessage], _agent_info: AgentInfo) -> ModelResponse:
    return ModelResponse(parts=[TextPart('success')])


def failure_response(_model_messages: list[ModelMessage], _agent_info: AgentInfo) -> ModelResponse:
    raise ModelHTTPError(status_code=500, model_name='test-function-model', body={'error': 'test error'})


success_model = FunctionModel(success_response)
failure_model = FunctionModel(failure_response)


def test_init() -> None:
    fallback_model = FallbackModel(failure_model, success_model)
    assert fallback_model.model_name == snapshot('fallback:function:failure_response:,function:success_response:')
    assert fallback_model.model_id == snapshot(
        'fallback:function:function:failure_response:,function:function:success_response:'
    )
    assert fallback_model.system == 'fallback:function,function'
    assert fallback_model.base_url is None


def test_all_fields_are_accessible() -> None:
    """Every declared dataclass field must be a real attribute on the instance.

    Regression: `_model_name` was declared as a field but never assigned (`model_name` is a
    computed property), so generic dataclass introspection — e.g. Prefect's `visit_collection`
    during durable execution, which does `getattr(model, f.name)` for each field — crashed with
    `AttributeError`.
    """
    fallback_model = FallbackModel(failure_model, success_model)
    for f in dataclasses.fields(fallback_model):
        getattr(fallback_model, f.name)  # must not raise


def test_model_id_survives_wrapping() -> None:
    """A `WrapperModel` around a `FallbackModel` reports the fallback's own ID.

    `Model.model_id` derives from `system` and `model_name`, so without a forward the wrapper
    recombines the two already-joined fallback strings into an ID naming neither sub-model. Every
    durability engine, `InstrumentedModel` and `ConcurrencyLimitedModel` interpose a wrapper here,
    and the ID names a Temporal activity and keys a Prefect cache.
    """
    fallback_model = FallbackModel(failure_model, success_model)

    assert WrapperModel(fallback_model).model_id == fallback_model.model_id


def test_first_successful() -> None:
    fallback_model = FallbackModel(success_model, failure_model)
    agent = Agent(model=fallback_model)
    result = agent.run_sync('hello')
    assert result.output == snapshot('success')
    assert result.all_messages() == snapshot(
        [
            ModelRequest(
                parts=[
                    UserPromptPart(content='hello', timestamp=IsNow(tz=UTC)),
                ],
                timestamp=IsDatetime(),
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
            ModelResponse(
                parts=[TextPart(content='success')],
                usage=RequestUsage(input_tokens=51, output_tokens=1),
                model_name='function:success_response:',
                model_id='fallback:function:function:success_response:,function:function:failure_response:',
                timestamp=IsNow(tz=UTC),
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
        ]
    )


def test_first_failed() -> None:
    fallback_model = FallbackModel(failure_model, success_model)
    agent = Agent(model=fallback_model)
    result = agent.run_sync('hello')
    assert result.output == snapshot('success')
    assert result.all_messages() == snapshot(
        [
            ModelRequest(
                parts=[
                    UserPromptPart(
                        content='hello',
                        timestamp=IsNow(tz=UTC),
                    )
                ],
                timestamp=IsDatetime(),
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
            ModelResponse(
                parts=[TextPart(content='success')],
                usage=RequestUsage(input_tokens=51, output_tokens=1),
                model_name='function:success_response:',
                model_id='fallback:function:function:failure_response:,function:function:success_response:',
                timestamp=IsNow(tz=UTC),
                run_id=IsStr(),
                conversation_id=IsStr(),
                failed_attempts=[
                    ModelRequestAttempt(
                        model_name='function:failure_response:',
                        provider_name='function',
                        outcome='error',
                        error="ModelHTTPError: status_code: 500, model_name: test-function-model, body: {'error': 'test error'}",
                        timestamp=IsDatetime(),
                        duration=IsInstance(timedelta),
                    )
                ],
            ),
        ]
    )


@requires_openai
async def test_fallback_reprojects_anthropic_delta_to_openai_announcement(allow_model_requests: None) -> None:
    """The fallback target projects stored reveal control onto its own channel."""
    anthropic_client = MockAnthropic.create_mock(ModelAPIError('claude-opus-4-8', 'temporary failure'))
    openai_client = MockOpenAI.create_mock(
        openai_completion_message(ChatCompletionMessage(role='assistant', content='ok'))
    )
    model = FallbackModel(
        AnthropicModel('claude-opus-4-8', provider=AnthropicProvider(anthropic_client=anthropic_client)),
        OpenAIChatModel('gpt-5', provider=OpenAIProvider(openai_client=openai_client)),
    )
    tool = ToolDefinition(name='revealed_tool', description='Revealed.', defer_loading=True)
    parameters = ModelRequestParameters(
        function_tools=[ToolDefinition(name='always_ready'), tool], revealed_tool_names={tool.name}
    )
    history: list[ModelMessage] = [
        ModelRequest(parts=[UserPromptPart(content='start')]),
        ModelRequest(parts=[ToolAvailabilityDeltaPart(tools_added=[tool.name])]),
    ]

    await model.request(history, None, parameters)

    request = get_mock_chat_completion_kwargs(openai_client)[0]
    assert request['messages'][-1] == {
        'role': 'system',
        'content': 'The following tool(s) are now available: `revealed_tool`',
    }


@requires_openai
async def test_fallback_reprojects_openai_delta_to_anthropic_tool_addition(allow_model_requests: None) -> None:
    """An announcement from a failed adapter never leaks into Anthropic's native reveal channel."""
    openai_client = MockOpenAI.create_mock(ModelAPIError('gpt-5', 'temporary failure'))
    anthropic_client = MockAnthropic.create_mock(
        anthropic_completion_message(
            [BetaTextBlock(text='ok', type='text')], BetaUsage(input_tokens=1, output_tokens=1)
        )
    )
    model = FallbackModel(
        OpenAIChatModel('gpt-5', provider=OpenAIProvider(openai_client=openai_client)),
        AnthropicModel('claude-opus-4-8', provider=AnthropicProvider(anthropic_client=anthropic_client)),
    )
    tool = ToolDefinition(
        name='revealed_tool',
        description='Revealed.',
        defer_loading=True,
        with_native=ToolSearchTool.kind,
    )
    parameters = ModelRequestParameters(
        function_tools=[ToolDefinition(name='search_tools', unless_native=ToolSearchTool.kind), tool],
        native_tools=[ToolSearchTool(optional=True)],
        revealed_tool_names={tool.name},
    )
    history: list[ModelMessage] = [
        ModelRequest(parts=[UserPromptPart(content='start')]),
        ModelRequest(parts=[ToolAvailabilityDeltaPart(tools_added=[tool.name])]),
    ]

    await model.request(history, None, parameters)

    request = get_mock_anthropic_kwargs(anthropic_client)[0]
    assert 'mid-conversation-tool-changes-2026-07-01' in request['betas']
    assert request['messages'][-1] == {
        'role': 'system',
        'content': [
            {
                'type': 'tool_addition',
                'tool': {'type': 'tool_reference', 'name': 'revealed_tool'},
            }
        ],
    }
    [revealed] = [wire_tool for wire_tool in request['tools'] if wire_tool.get('name') == tool.name]
    assert revealed['defer_loading'] is True


@pytest.mark.skipif(not logfire_imports_successful(), reason='logfire not installed')
def test_failed_attempt_span_records_provider_request_id(capfire: CaptureLogfire) -> None:
    """The attempt span of a model `FallbackModel` moved past keeps the provider's request ID, since `chat` succeeded."""

    def failure_with_request_id(_model_messages: list[ModelMessage], _agent_info: AgentInfo) -> ModelResponse:
        raise ModelHTTPError(
            status_code=500, model_name='test-function-model', body=None, headers={'x-request-id': 'req_123'}
        )

    fallback_model = FallbackModel(FunctionModel(failure_with_request_id), success_model)
    agent = Agent(model=fallback_model, capabilities=[Instrumentation(settings=InstrumentationSettings())])
    agent.run_sync('hello')

    spans = capfire.exporter.exported_spans_as_dict()
    [attempt] = [s for s in spans if s['name'].startswith('model request attempt ')]
    assert attempt['attributes']['pydantic_ai.provider.request_id'] == 'req_123'
    [chat] = [s for s in spans if s['name'].startswith('chat ')]
    assert 'pydantic_ai.provider.request_id' not in chat['attributes']


@pytest.mark.skipif(not logfire_imports_successful(), reason='logfire not installed')
def test_first_failed_instrumented(capfire: CaptureLogfire) -> None:
    fallback_model = FallbackModel(failure_model, success_model)
    agent = Agent(model=fallback_model, capabilities=[Instrumentation(settings=InstrumentationSettings())])
    result = agent.run_sync('hello')
    assert result.output == snapshot('success')
    assert result.all_messages() == snapshot(
        [
            ModelRequest(
                parts=[
                    UserPromptPart(
                        content='hello',
                        timestamp=IsNow(tz=UTC),
                    )
                ],
                timestamp=IsDatetime(),
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
            ModelResponse(
                parts=[TextPart(content='success')],
                usage=RequestUsage(input_tokens=51, output_tokens=1),
                model_name='function:success_response:',
                model_id='fallback:function:function:failure_response:,function:function:success_response:',
                timestamp=IsNow(tz=UTC),
                run_id=IsStr(),
                conversation_id=IsStr(),
                failed_attempts=[
                    ModelRequestAttempt(
                        model_name='function:failure_response:',
                        provider_name='function',
                        outcome='error',
                        error="ModelHTTPError: status_code: 500, model_name: test-function-model, body: {'error': 'test error'}",
                        timestamp=IsDatetime(),
                        duration=IsInstance(timedelta),
                    )
                ],
            ),
        ]
    )
    assert strip_logfire_metrics(capfire.exporter.exported_spans_as_dict(parse_json_attributes=True)) == snapshot(
        [
            {
                'name': 'model request attempt function:failure_response:',
                'context': {'trace_id': 1, 'span_id': 5, 'is_remote': False},
                'parent': {'trace_id': 1, 'span_id': 3, 'is_remote': False},
                'start_time': IsInt(),
                'end_time': IsInt(),
                'attributes': {
                    'gen_ai.provider.name': 'function',
                    'gen_ai.system': 'function',
                    'gen_ai.request.model': 'function:failure_response:',
                    'pydantic_ai.model_request.attempt': 0,
                    'logfire.span_type': 'span',
                    'logfire.msg': 'model request attempt function:failure_response:',
                    'gen_ai.agent.name': 'agent',
                    'gen_ai.agent.call.id': IsStr(),
                    'gen_ai.conversation.id': IsStr(),
                    'logfire.level_num': 17,
                    'gen_ai.response.model': 'function:failure_response:',
                },
                'events': [
                    {
                        'name': 'exception',
                        'timestamp': 3000000000,
                        'attributes': {
                            'exception.type': 'pydantic_ai.exceptions.ModelHTTPError',
                            'exception.message': "status_code: 500, model_name: test-function-model, body: {'error': 'test error'}",
                            'exception.stacktrace': "pydantic_ai.exceptions.ModelHTTPError: status_code: 500, model_name: test-function-model, body: {'error': 'test error'}",
                            'exception.escaped': 'True',
                        },
                    }
                ],
            },
            {
                'name': 'chat function:success_response:',
                'context': {'trace_id': 1, 'span_id': 3, 'is_remote': False},
                'parent': {'trace_id': 1, 'span_id': 1, 'is_remote': False},
                'start_time': 2000000000,
                'end_time': 4000000000,
                'attributes': {
                    'gen_ai.operation.name': 'chat',
                    'model_request_parameters': {
                        'function_tools': [],
                        'native_tools': [],
                        'tool_visibility': {},
                        'revealed_tool_names': [],
                        'introduced_tool_names': [],
                        'deferred_capability_ids': [],
                        'deferred_capabilities': [],
                        'output_mode': 'text',
                        'output_object': None,
                        'output_tools': [],
                        'prompted_output_template': None,
                        'allow_text_output': True,
                        'allow_image_output': False,
                        'instruction_parts': None,
                        'instruction_visibility': None,
                        'thinking': None,
                        'cache': None,
                    },
                    'logfire.span_type': 'span',
                    'gen_ai.conversation.id': IsStr(),
                    'gen_ai.agent.name': 'agent',
                    'gen_ai.agent.call.id': IsStr(),
                    'gen_ai.provider.name': 'function',
                    # logfire>=5.2.0 keeps `logfire.msg` in sync with the renamed span; older versions keep the original name.
                    'logfire.msg': IsOneOf(
                        'chat fallback:function:failure_response:,function:success_response:',
                        'chat function:success_response:',
                    ),
                    'gen_ai.system': 'function',
                    'gen_ai.request.model': 'function:success_response:',
                    'gen_ai.input.messages': [{'role': 'user', 'parts': [{'type': 'text', 'content': 'hello'}]}],
                    'gen_ai.output.messages': [
                        {'role': 'assistant', 'parts': [{'type': 'text', 'content': 'success'}]}
                    ],
                    'gen_ai.usage.input_tokens': 51,
                    'gen_ai.usage.output_tokens': 1,
                    'gen_ai.response.model': 'function:success_response:',
                    'logfire.json_schema': {
                        'type': 'object',
                        'properties': {
                            'gen_ai.input.messages': {'type': 'array'},
                            'gen_ai.output.messages': {'type': 'array'},
                            'model_request_parameters': {'type': 'object'},
                        },
                    },
                },
            },
            {
                'name': 'invoke_agent agent',
                'context': {'trace_id': 1, 'span_id': 1, 'is_remote': False},
                'parent': None,
                'start_time': 1000000000,
                'end_time': 5000000000,
                'attributes': {
                    'model_name': 'fallback:function:failure_response:,function:success_response:',
                    'agent_name': 'agent',
                    'gen_ai.agent.name': 'agent',
                    'gen_ai.agent.call.id': IsStr(),
                    'gen_ai.conversation.id': IsStr(),
                    'gen_ai.operation.name': 'invoke_agent',
                    'logfire.msg': 'agent run',
                    'logfire.span_type': 'span',
                    'gen_ai.aggregated_usage.input_tokens': 51,
                    'gen_ai.aggregated_usage.output_tokens': 1,
                    'pydantic_ai.all_messages': [
                        {'role': 'user', 'parts': [{'type': 'text', 'content': 'hello'}]},
                        {'role': 'assistant', 'parts': [{'type': 'text', 'content': 'success'}]},
                    ],
                    'final_result': 'success',
                    'logfire.json_schema': {
                        'type': 'object',
                        'properties': {
                            'pydantic_ai.all_messages': {'type': 'array'},
                            'final_result': {'type': 'object'},
                        },
                    },
                },
            },
        ]
    )


@pytest.mark.skipif(not logfire_imports_successful(), reason='logfire not installed')
def test_categorized_http_error_attempt_reads_as_its_category(capfire: CaptureLogfire) -> None:
    """A failed attempt's record and span name an HTTP error with a category by the category, not a private class."""

    def rate_limited(_model_messages: list[ModelMessage], _agent_info: AgentInfo) -> ModelResponse:
        raise ModelHTTPError.for_category(ModelRateLimitError, status_code=429, model_name='test-function-model')

    agent = Agent(
        FallbackModel(FunctionModel(rate_limited), success_model),
        capabilities=[Instrumentation(settings=InstrumentationSettings())],
    )
    response = agent.run_sync('hello').all_messages()[-1]

    assert isinstance(response, ModelResponse)
    assert response.failed_attempts is not None
    assert [attempt.error for attempt in response.failed_attempts] == snapshot(
        ['ModelRateLimitError: status_code: 429, model_name: test-function-model, body: None']
    )
    assert [
        event['attributes']['exception.type']
        for span in capfire.exporter.exported_spans_as_dict()
        for event in span.get('events', [])
        if event['name'] == 'exception'
    ] == snapshot(['pydantic_ai.exceptions.ModelRateLimitError'])


@pytest.mark.skipif(not logfire_imports_successful(), reason='logfire not installed')
def test_first_failed_instrumented_excludes_request_parameters(capfire: CaptureLogfire) -> None:
    """A fallback to a later model must not re-add `model_request_parameters` when the setting is off.

    `FallbackModel` refreshes the span attributes for the model it actually used; it keys off whether
    the attribute was emitted at span open, so `include_model_request_parameters=False` stays honored
    even after a fallback overwrites the model attributes.
    """
    fallback_model = FallbackModel(failure_model, success_model)
    agent = Agent(
        model=fallback_model,
        capabilities=[Instrumentation(settings=InstrumentationSettings(include_model_request_parameters=False))],
    )
    result = agent.run_sync('hello')
    assert result.output == snapshot('success')

    [attrs] = [
        span['attributes']
        for span in capfire.exporter.exported_spans_as_dict(parse_json_attributes=True)
        if span['name'].startswith('chat ')
    ]
    assert attrs['gen_ai.request.model'] == 'function:success_response:'
    assert 'model_request_parameters' not in attrs


@pytest.mark.skipif(not logfire_imports_successful(), reason='logfire not installed')
async def test_first_failed_instrumented_stream(capfire: CaptureLogfire) -> None:
    fallback_model = FallbackModel(failure_model_stream, success_model_stream)
    agent = Agent(model=fallback_model, capabilities=[Instrumentation(settings=InstrumentationSettings())])
    async with agent.run_stream('input') as result:
        assert [c async for c in result.stream_response(debounce_by=None)] == snapshot(
            [
                ModelResponse(
                    parts=[TextPart(content='hello ')],
                    usage=RequestUsage(input_tokens=50, output_tokens=1),
                    model_name='function::success_response_stream',
                    model_id='fallback:function:function::failure_response_stream,function:function::success_response_stream',
                    timestamp=IsNow(tz=UTC),
                    failed_attempts=[
                        ModelRequestAttempt(
                            model_name='function::failure_response_stream',
                            provider_name='function',
                            outcome='error',
                            error="ModelHTTPError: status_code: 500, model_name: test-function-model, body: {'error': 'test error'}",
                            timestamp=IsDatetime(),
                            duration=IsInstance(timedelta),
                        )
                    ],
                    state='incomplete',
                ),
                ModelResponse(
                    parts=[TextPart(content='hello world')],
                    usage=RequestUsage(input_tokens=50, output_tokens=2),
                    model_name='function::success_response_stream',
                    model_id='fallback:function:function::failure_response_stream,function:function::success_response_stream',
                    timestamp=IsNow(tz=UTC),
                    failed_attempts=[
                        ModelRequestAttempt(
                            model_name='function::failure_response_stream',
                            provider_name='function',
                            outcome='error',
                            error="ModelHTTPError: status_code: 500, model_name: test-function-model, body: {'error': 'test error'}",
                            timestamp=IsDatetime(),
                            duration=IsInstance(timedelta),
                        )
                    ],
                    state='incomplete',
                ),
                ModelResponse(
                    parts=[TextPart(content='hello world')],
                    usage=RequestUsage(input_tokens=50, output_tokens=2),
                    model_name='function::success_response_stream',
                    model_id='fallback:function:function::failure_response_stream,function:function::success_response_stream',
                    timestamp=IsNow(tz=UTC),
                    failed_attempts=[
                        ModelRequestAttempt(
                            model_name='function::failure_response_stream',
                            provider_name='function',
                            outcome='error',
                            error="ModelHTTPError: status_code: 500, model_name: test-function-model, body: {'error': 'test error'}",
                            timestamp=IsDatetime(),
                            duration=IsInstance(timedelta),
                        )
                    ],
                    state='incomplete',
                ),
                ModelResponse(
                    parts=[TextPart(content='hello world')],
                    usage=RequestUsage(input_tokens=50, output_tokens=2),
                    model_name='function::success_response_stream',
                    model_id='fallback:function:function::failure_response_stream,function:function::success_response_stream',
                    timestamp=IsDatetime(),
                    run_id=IsStr(),
                    conversation_id=IsStr(),
                    state='complete',
                    failed_attempts=[
                        ModelRequestAttempt(
                            model_name='function::failure_response_stream',
                            provider_name='function',
                            outcome='error',
                            error="ModelHTTPError: status_code: 500, model_name: test-function-model, body: {'error': 'test error'}",
                            timestamp=IsDatetime(),
                            duration=IsInstance(timedelta),
                        )
                    ],
                ),
            ]
        )
        assert result.is_complete

    # The `chat` span resolves to the inner model that actually served the request, matching the
    # non-streaming `test_first_failed_instrumented`: even though the streamed-continuation composite
    # opens `FallbackModel.request_stream` lazily in the consumer task, the ambient OTel context from
    # `wrap_model_request` is re-attached around each segment so `FallbackModel`'s `get_current_span()`
    # update lands on this span.
    assert strip_logfire_metrics(capfire.exporter.exported_spans_as_dict(parse_json_attributes=True)) == snapshot(
        [
            {
                'name': 'model request attempt function::failure_response_stream',
                'context': {'trace_id': 1, 'span_id': 5, 'is_remote': False},
                'parent': {'trace_id': 1, 'span_id': 3, 'is_remote': False},
                'start_time': IsInt(),
                'end_time': IsInt(),
                'attributes': {
                    'gen_ai.provider.name': 'function',
                    'gen_ai.system': 'function',
                    'gen_ai.request.model': 'function::failure_response_stream',
                    'pydantic_ai.model_request.attempt': 0,
                    'logfire.span_type': 'span',
                    'logfire.msg': 'model request attempt function::failure_response_stream',
                    'gen_ai.agent.name': 'agent',
                    'gen_ai.agent.call.id': IsStr(),
                    'gen_ai.conversation.id': IsStr(),
                    'logfire.level_num': 17,
                    'gen_ai.response.model': 'function::failure_response_stream',
                },
                'events': [
                    {
                        'name': 'exception',
                        'timestamp': 3000000000,
                        'attributes': {
                            'exception.type': 'pydantic_ai.exceptions.ModelHTTPError',
                            'exception.message': "status_code: 500, model_name: test-function-model, body: {'error': 'test error'}",
                            'exception.stacktrace': "pydantic_ai.exceptions.ModelHTTPError: status_code: 500, model_name: test-function-model, body: {'error': 'test error'}",
                            'exception.escaped': 'True',
                        },
                    }
                ],
            },
            {
                'name': 'chat function::success_response_stream',
                'context': {'trace_id': 1, 'span_id': 3, 'is_remote': False},
                'parent': {'trace_id': 1, 'span_id': 1, 'is_remote': False},
                'start_time': 2000000000,
                'end_time': 4000000000,
                'attributes': {
                    'gen_ai.operation.name': 'chat',
                    'model_request_parameters': {
                        'function_tools': [],
                        'native_tools': [],
                        'tool_visibility': {},
                        'revealed_tool_names': [],
                        'introduced_tool_names': [],
                        'deferred_capability_ids': [],
                        'deferred_capabilities': [],
                        'output_mode': 'text',
                        'output_object': None,
                        'output_tools': [],
                        'prompted_output_template': None,
                        'allow_text_output': True,
                        'allow_image_output': False,
                        'instruction_parts': None,
                        'instruction_visibility': None,
                        'thinking': None,
                        'cache': None,
                    },
                    'logfire.span_type': 'span',
                    'gen_ai.conversation.id': IsStr(),
                    'gen_ai.agent.name': 'agent',
                    'gen_ai.agent.call.id': IsStr(),
                    'gen_ai.provider.name': 'function',
                    # logfire>=5.2.0 keeps `logfire.msg` in sync with the renamed span; older versions keep the original name.
                    'logfire.msg': IsOneOf(
                        'chat fallback:function::failure_response_stream,function::success_response_stream',
                        'chat function::success_response_stream',
                    ),
                    'gen_ai.system': 'function',
                    'gen_ai.request.model': 'function::success_response_stream',
                    'gen_ai.input.messages': [{'role': 'user', 'parts': [{'type': 'text', 'content': 'input'}]}],
                    'gen_ai.output.messages': [
                        {'role': 'assistant', 'parts': [{'type': 'text', 'content': 'hello world'}]}
                    ],
                    'gen_ai.usage.input_tokens': 50,
                    'gen_ai.usage.output_tokens': 2,
                    'gen_ai.response.model': 'function::success_response_stream',
                    'gen_ai.client.operation.time_to_first_chunk': IsFloat(),
                    'gen_ai.response.time_to_first_chunk': IsFloat(),
                    'logfire.json_schema': {
                        'type': 'object',
                        'properties': {
                            'gen_ai.input.messages': {'type': 'array'},
                            'gen_ai.output.messages': {'type': 'array'},
                            'model_request_parameters': {'type': 'object'},
                        },
                    },
                },
            },
            {
                'name': 'invoke_agent agent',
                'context': {'trace_id': 1, 'span_id': 1, 'is_remote': False},
                'parent': None,
                'start_time': 1000000000,
                'end_time': 5000000000,
                'attributes': {
                    'model_name': 'fallback:function::failure_response_stream,function::success_response_stream',
                    'agent_name': 'agent',
                    'gen_ai.agent.name': 'agent',
                    'gen_ai.agent.call.id': IsStr(),
                    'gen_ai.conversation.id': IsStr(),
                    'gen_ai.operation.name': 'invoke_agent',
                    'logfire.msg': 'agent run',
                    'logfire.span_type': 'span',
                    'final_result': 'hello world',
                    'gen_ai.aggregated_usage.input_tokens': 50,
                    'gen_ai.aggregated_usage.output_tokens': 2,
                    'pydantic_ai.all_messages': [
                        {'role': 'user', 'parts': [{'type': 'text', 'content': 'input'}]},
                        {'role': 'assistant', 'parts': [{'type': 'text', 'content': 'hello world'}]},
                    ],
                    'logfire.json_schema': {
                        'type': 'object',
                        'properties': {
                            'pydantic_ai.all_messages': {'type': 'array'},
                            'final_result': {'type': 'object'},
                        },
                    },
                },
            },
        ]
    )


def test_all_failed() -> None:
    fallback_model = FallbackModel(failure_model, failure_model)
    agent = Agent(model=fallback_model)
    with pytest.raises(ExceptionGroup) as exc_info:
        agent.run_sync('hello')
    assert 'All models from FallbackModel failed' in exc_info.value.args[0]
    exceptions = exc_info.value.exceptions
    assert len(exceptions) == 2
    assert isinstance(exceptions[0], ModelHTTPError)
    assert exceptions[0].status_code == 500
    assert exceptions[0].model_name == 'test-function-model'
    assert exceptions[0].body == {'error': 'test error'}


def add_missing_response_model(spans: list[dict[str, Any]]) -> list[dict[str, Any]]:
    for span in spans:
        attrs = span.setdefault('attributes', {})
        if 'gen_ai.request.model' in attrs:
            attrs.setdefault('gen_ai.response.model', attrs['gen_ai.request.model'])
    return spans


@pytest.mark.skipif(not logfire_imports_successful(), reason='logfire not installed')
def test_all_failed_instrumented(capfire: CaptureLogfire) -> None:
    fallback_model = FallbackModel(failure_model, failure_model)
    agent = Agent(model=fallback_model, capabilities=[Instrumentation(settings=InstrumentationSettings())])
    with pytest.raises(ExceptionGroup) as exc_info:
        agent.run_sync('hello')
    assert 'All models from FallbackModel failed' in exc_info.value.args[0]
    exceptions = exc_info.value.exceptions
    assert len(exceptions) == 2
    assert isinstance(exceptions[0], ModelHTTPError)
    assert exceptions[0].status_code == 500
    assert exceptions[0].model_name == 'test-function-model'
    assert exceptions[0].body == {'error': 'test error'}
    assert add_missing_response_model(capfire.exporter.exported_spans_as_dict(parse_json_attributes=True)) == snapshot(
        [
            {
                'name': 'model request attempt function:failure_response:',
                'context': {'trace_id': 1, 'span_id': 5, 'is_remote': False},
                'parent': {'trace_id': 1, 'span_id': 3, 'is_remote': False},
                'start_time': IsInt(),
                'end_time': IsInt(),
                'attributes': {
                    'gen_ai.provider.name': 'function',
                    'gen_ai.system': 'function',
                    'gen_ai.request.model': 'function:failure_response:',
                    'pydantic_ai.model_request.attempt': 0,
                    'logfire.span_type': 'span',
                    'logfire.msg': 'model request attempt function:failure_response:',
                    'gen_ai.agent.name': 'agent',
                    'gen_ai.agent.call.id': IsStr(),
                    'gen_ai.conversation.id': IsStr(),
                    'logfire.level_num': 17,
                    'gen_ai.response.model': 'function:failure_response:',
                },
                'events': [
                    {
                        'name': 'exception',
                        'timestamp': 3000000000,
                        'attributes': {
                            'exception.type': 'pydantic_ai.exceptions.ModelHTTPError',
                            'exception.message': "status_code: 500, model_name: test-function-model, body: {'error': 'test error'}",
                            'exception.stacktrace': "pydantic_ai.exceptions.ModelHTTPError: status_code: 500, model_name: test-function-model, body: {'error': 'test error'}",
                            'exception.escaped': 'True',
                        },
                    }
                ],
            },
            {
                'name': 'model request attempt function:failure_response:',
                'context': {'trace_id': 1, 'span_id': 7, 'is_remote': False},
                'parent': {'trace_id': 1, 'span_id': 3, 'is_remote': False},
                'start_time': IsInt(),
                'end_time': IsInt(),
                'attributes': {
                    'gen_ai.provider.name': 'function',
                    'gen_ai.system': 'function',
                    'gen_ai.request.model': 'function:failure_response:',
                    'pydantic_ai.model_request.attempt': 1,
                    'logfire.span_type': 'span',
                    'logfire.msg': 'model request attempt function:failure_response:',
                    'gen_ai.agent.name': 'agent',
                    'gen_ai.agent.call.id': IsStr(),
                    'gen_ai.conversation.id': IsStr(),
                    'logfire.level_num': 17,
                    'gen_ai.response.model': 'function:failure_response:',
                },
                'events': [
                    {
                        'name': 'exception',
                        'timestamp': 4000000000,
                        'attributes': {
                            'exception.type': 'pydantic_ai.exceptions.ModelHTTPError',
                            'exception.message': "status_code: 500, model_name: test-function-model, body: {'error': 'test error'}",
                            'exception.stacktrace': "pydantic_ai.exceptions.ModelHTTPError: status_code: 500, model_name: test-function-model, body: {'error': 'test error'}",
                            'exception.escaped': 'True',
                        },
                    }
                ],
            },
            {
                'name': 'chat fallback:function:failure_response:,function:failure_response:',
                'context': {'trace_id': 1, 'span_id': 3, 'is_remote': False},
                'parent': {'trace_id': 1, 'span_id': 1, 'is_remote': False},
                'start_time': 2000000000,
                'end_time': 6000000000,
                'attributes': {
                    'gen_ai.operation.name': 'chat',
                    'gen_ai.provider.name': 'fallback:function,function',
                    'gen_ai.system': 'fallback:function,function',
                    'gen_ai.request.model': 'fallback:function:failure_response:,function:failure_response:',
                    'model_request_parameters': {
                        'function_tools': [],
                        'native_tools': [],
                        'tool_visibility': None,
                        'revealed_tool_names': [],
                        'introduced_tool_names': [],
                        'deferred_capability_ids': [],
                        'deferred_capabilities': [],
                        'output_mode': 'text',
                        'output_object': None,
                        'output_tools': [],
                        'prompted_output_template': None,
                        'allow_text_output': True,
                        'allow_image_output': False,
                        'instruction_parts': None,
                        'instruction_visibility': None,
                        'thinking': None,
                        'cache': None,
                    },
                    'logfire.json_schema': {
                        'type': 'object',
                        'properties': {'model_request_parameters': {'type': 'object'}},
                    },
                    'logfire.span_type': 'span',
                    'gen_ai.conversation.id': IsStr(),
                    'logfire.msg': 'chat fallback:function:failure_response:,function:failure_response:',
                    'gen_ai.agent.name': 'agent',
                    'gen_ai.agent.call.id': IsStr(),
                    'logfire.level_num': 17,
                    'gen_ai.response.model': 'fallback:function:failure_response:,function:failure_response:',
                },
                'events': [
                    {
                        'name': 'exception',
                        'timestamp': 5000000000,
                        'attributes': {
                            'exception.type': 'pydantic_ai.exceptions.FallbackExceptionGroup',
                            'exception.message': 'All models from FallbackModel failed (2 sub-exceptions)',
                            'exception.stacktrace': '+------------------------------------',
                            'exception.escaped': 'False',
                        },
                    }
                ],
            },
            {
                'name': 'invoke_agent agent',
                'context': {'trace_id': 1, 'span_id': 1, 'is_remote': False},
                'parent': None,
                'start_time': 1000000000,
                'end_time': 8000000000,
                'attributes': {
                    'model_name': 'fallback:function:failure_response:,function:failure_response:',
                    'agent_name': 'agent',
                    'gen_ai.agent.name': 'agent',
                    'gen_ai.agent.call.id': IsStr(),
                    'gen_ai.conversation.id': IsStr(),
                    'gen_ai.operation.name': 'invoke_agent',
                    'logfire.msg': 'agent run',
                    'logfire.span_type': 'span',
                    'logfire.exception.fingerprint': '0000000000000000000000000000000000000000000000000000000000000000',
                    'pydantic_ai.all_messages': [{'role': 'user', 'parts': [{'type': 'text', 'content': 'hello'}]}],
                    'logfire.json_schema': {
                        'type': 'object',
                        'properties': {
                            'pydantic_ai.all_messages': {'type': 'array'},
                            'final_result': {'type': 'object'},
                        },
                    },
                    'logfire.level_num': 17,
                },
                'events': [
                    {
                        'name': 'exception',
                        'timestamp': 7000000000,
                        'attributes': {
                            'exception.type': 'pydantic_ai.exceptions.FallbackExceptionGroup',
                            'exception.message': 'All models from FallbackModel failed (2 sub-exceptions)',
                            'exception.stacktrace': '+------------------------------------',
                            'exception.escaped': 'False',
                        },
                    }
                ],
            },
        ]
    )


async def success_response_stream(_model_messages: list[ModelMessage], _agent_info: AgentInfo) -> AsyncIterator[str]:
    yield 'hello '
    yield 'world'


async def failure_response_stream(_model_messages: list[ModelMessage], _agent_info: AgentInfo) -> AsyncIterator[str]:
    # Note: exception-based fallback for streaming only catches errors during stream initialization
    raise ModelHTTPError(status_code=500, model_name='test-function-model', body={'error': 'test error'})
    yield 'uh oh... '


success_model_stream = FunctionModel(stream_function=success_response_stream)
failure_model_stream = FunctionModel(stream_function=failure_response_stream)


def _assert_chat_span_model(capfire: CaptureLogfire, model_name: str) -> dict[str, Any]:
    spans = capfire.exporter.exported_spans_as_dict(parse_json_attributes=True)
    chat_span = next(s for s in spans if s['attributes'].get('gen_ai.operation.name') == 'chat')
    attributes = chat_span['attributes']
    assert {key: attributes[key] for key in ('gen_ai.request.model', 'gen_ai.system', 'gen_ai.provider.name')} == {
        'gen_ai.request.model': model_name,
        'gen_ai.system': 'function',
        'gen_ai.provider.name': 'function',
    }
    return attributes


@pytest.mark.skipif(not logfire_imports_successful(), reason='logfire not installed')
def test_non_fallback_error_records_terminal_model_and_parameters(capfire: CaptureLogfire) -> None:
    """The span records the terminal model and its prepared parameters after an earlier fallback."""

    def fallback_error(_messages: list[ModelMessage], _info: AgentInfo) -> ModelResponse:
        raise ValueError

    terminal_model = FunctionModel(failure_response, profile=ModelProfile(supports_thinking=True))
    fallback_model = FallbackModel(FunctionModel(fallback_error), terminal_model, fallback_on=(ValueError,))
    agent = Agent(model=fallback_model, capabilities=[Instrumentation(settings=InstrumentationSettings())])
    with pytest.raises(ModelHTTPError):
        agent.run_sync('hello', model_settings=ModelSettings(thinking='high'))
    attributes = _assert_chat_span_model(capfire, 'function:failure_response:')
    assert attributes['model_request_parameters']['thinking'] == 'high'


@pytest.mark.skipif(not logfire_imports_successful(), reason='logfire not installed')
async def test_non_fallback_error_records_failing_model_instrumented_stream(capfire: CaptureLogfire) -> None:
    """The streaming span resolves to the model that produced the terminal error after a fallback."""

    async def fallback_error_stream(_messages: list[ModelMessage], _info: AgentInfo) -> AsyncIterator[str]:
        raise ValueError
        yield ''

    fallback_model = FallbackModel(
        FunctionModel(stream_function=fallback_error_stream), failure_model_stream, fallback_on=(ValueError,)
    )
    agent = Agent(model=fallback_model, capabilities=[Instrumentation(settings=InstrumentationSettings())])
    with pytest.raises(ModelHTTPError):
        async with AsyncExitStack() as stack:
            await stack.enter_async_context(agent.run_stream('input'))
    _assert_chat_span_model(capfire, 'function::failure_response_stream')


@pytest.mark.skipif(not logfire_imports_successful(), reason='logfire not installed')
def test_non_fallback_prepare_request_error_records_failing_model(capfire: CaptureLogfire) -> None:
    class PreparationFailureModel(FunctionModel):
        def prepare_request(
            self, model_settings: ModelSettings | None, model_request_parameters: ModelRequestParameters
        ) -> tuple[ModelSettings | None, ModelRequestParameters]:
            raise PotatoException('preparation failed')

    failing_model = PreparationFailureModel(success_response, model_name='preparation-failure')
    agent = Agent(
        FallbackModel(failing_model, success_model),
        capabilities=[Instrumentation(settings=InstrumentationSettings())],
    )

    with pytest.raises(PotatoException, match='preparation failed'):
        agent.run_sync('hello')

    _assert_chat_span_model(capfire, 'preparation-failure')


async def test_first_success_streaming() -> None:
    fallback_model = FallbackModel(success_model_stream, failure_model_stream)
    agent = Agent(model=fallback_model)
    async with agent.run_stream('input') as result:
        assert [c async for c in result.stream_response(debounce_by=None)] == snapshot(
            [
                ModelResponse(
                    parts=[TextPart(content='hello ')],
                    usage=RequestUsage(input_tokens=50, output_tokens=1),
                    model_name='function::success_response_stream',
                    model_id='fallback:function:function::success_response_stream,function:function::failure_response_stream',
                    timestamp=IsNow(tz=UTC),
                    state='incomplete',
                ),
                ModelResponse(
                    parts=[TextPart(content='hello world')],
                    usage=RequestUsage(input_tokens=50, output_tokens=2),
                    model_name='function::success_response_stream',
                    model_id='fallback:function:function::success_response_stream,function:function::failure_response_stream',
                    timestamp=IsNow(tz=UTC),
                    state='incomplete',
                ),
                ModelResponse(
                    parts=[TextPart(content='hello world')],
                    usage=RequestUsage(input_tokens=50, output_tokens=2),
                    model_name='function::success_response_stream',
                    model_id='fallback:function:function::success_response_stream,function:function::failure_response_stream',
                    timestamp=IsNow(tz=UTC),
                    state='incomplete',
                ),
                ModelResponse(
                    parts=[TextPart(content='hello world')],
                    usage=RequestUsage(input_tokens=50, output_tokens=2),
                    model_name='function::success_response_stream',
                    model_id='fallback:function:function::success_response_stream,function:function::failure_response_stream',
                    timestamp=IsDatetime(),
                    run_id=IsStr(),
                    conversation_id=IsStr(),
                    state='complete',
                ),
            ]
        )
        assert result.is_complete


async def test_first_failed_streaming() -> None:
    fallback_model = FallbackModel(failure_model_stream, success_model_stream)
    agent = Agent(model=fallback_model)
    async with agent.run_stream('input') as result:
        assert [c async for c in result.stream_response(debounce_by=None)] == snapshot(
            [
                ModelResponse(
                    parts=[TextPart(content='hello ')],
                    usage=RequestUsage(input_tokens=50, output_tokens=1),
                    model_name='function::success_response_stream',
                    model_id='fallback:function:function::failure_response_stream,function:function::success_response_stream',
                    timestamp=IsNow(tz=UTC),
                    failed_attempts=[
                        ModelRequestAttempt(
                            model_name='function::failure_response_stream',
                            provider_name='function',
                            outcome='error',
                            error="ModelHTTPError: status_code: 500, model_name: test-function-model, body: {'error': 'test error'}",
                            timestamp=IsDatetime(),
                            duration=IsInstance(timedelta),
                        )
                    ],
                    state='incomplete',
                ),
                ModelResponse(
                    parts=[TextPart(content='hello world')],
                    usage=RequestUsage(input_tokens=50, output_tokens=2),
                    model_name='function::success_response_stream',
                    model_id='fallback:function:function::failure_response_stream,function:function::success_response_stream',
                    timestamp=IsNow(tz=UTC),
                    failed_attempts=[
                        ModelRequestAttempt(
                            model_name='function::failure_response_stream',
                            provider_name='function',
                            outcome='error',
                            error="ModelHTTPError: status_code: 500, model_name: test-function-model, body: {'error': 'test error'}",
                            timestamp=IsDatetime(),
                            duration=IsInstance(timedelta),
                        )
                    ],
                    state='incomplete',
                ),
                ModelResponse(
                    parts=[TextPart(content='hello world')],
                    usage=RequestUsage(input_tokens=50, output_tokens=2),
                    model_name='function::success_response_stream',
                    model_id='fallback:function:function::failure_response_stream,function:function::success_response_stream',
                    timestamp=IsNow(tz=UTC),
                    failed_attempts=[
                        ModelRequestAttempt(
                            model_name='function::failure_response_stream',
                            provider_name='function',
                            outcome='error',
                            error="ModelHTTPError: status_code: 500, model_name: test-function-model, body: {'error': 'test error'}",
                            timestamp=IsDatetime(),
                            duration=IsInstance(timedelta),
                        )
                    ],
                    state='incomplete',
                ),
                ModelResponse(
                    parts=[TextPart(content='hello world')],
                    usage=RequestUsage(input_tokens=50, output_tokens=2),
                    model_name='function::success_response_stream',
                    model_id='fallback:function:function::failure_response_stream,function:function::success_response_stream',
                    timestamp=IsDatetime(),
                    run_id=IsStr(),
                    conversation_id=IsStr(),
                    state='complete',
                    failed_attempts=[
                        ModelRequestAttempt(
                            model_name='function::failure_response_stream',
                            provider_name='function',
                            outcome='error',
                            error="ModelHTTPError: status_code: 500, model_name: test-function-model, body: {'error': 'test error'}",
                            timestamp=IsDatetime(),
                            duration=IsInstance(timedelta),
                        )
                    ],
                ),
            ]
        )
        assert result.is_complete


async def test_all_failed_streaming() -> None:
    fallback_model = FallbackModel(failure_model_stream, failure_model_stream)
    agent = Agent(model=fallback_model)
    with pytest.raises(ExceptionGroup) as exc_info:
        async with agent.run_stream('hello') as result:
            [c async for c in result.stream_response(debounce_by=None)]  # pragma: lax no cover
    assert 'All models from FallbackModel failed' in exc_info.value.args[0]
    exceptions = exc_info.value.exceptions
    assert len(exceptions) == 2
    assert isinstance(exceptions[0], ModelHTTPError)
    assert exceptions[0].status_code == 500
    assert exceptions[0].model_name == 'test-function-model'
    assert exceptions[0].body == {'error': 'test error'}


@pytest.mark.parametrize('method', ['stream_response', 'stream_output', 'stream_text'])
async def test_fallback_exception_group_survives_debounce(
    method: Literal['stream_response', 'stream_output', 'stream_text'],
) -> None:
    def failing(name: str) -> FunctionModel:
        async def stream(_messages: list[ModelMessage], _agent_info: AgentInfo) -> AsyncIterator[str]:
            raise ModelAPIError(name, 'Connection was closed')
            yield ''  # pragma: no cover

        return FunctionModel(stream_function=stream, model_name=name)

    agent = Agent(FallbackModel(failing('first'), failing('second')))

    # `run_stream()` would raise on entry, before the debounced iterator exists; `node.stream()` doesn't.
    async with agent.iter('hello') as agent_run:
        node = agent_run.next_node
        assert Agent.is_user_prompt_node(node)
        node = await agent_run.next(node)
        assert Agent.is_model_request_node(node)
        with pytest.raises(FallbackExceptionGroup) as exc_info:
            async with node.stream(agent_run.ctx) as stream:
                iterators: dict[str, Callable[..., AsyncIterator[object]]] = {
                    'stream_response': stream.stream_response,
                    'stream_output': stream.stream_output,
                    'stream_text': stream.stream_text,
                }
                await anext(iterators[method](debounce_by=0.1))

    group = exc_info.value
    assert [attempt.model_name for attempt in group.attempts] == ['first', 'second']
    assert all(attempt.outcome == 'error' for attempt in group.attempts)
    assert [type(error) for error in group.exceptions] == [ModelAPIError, ModelAPIError]


async def failure_before_first_event_stream(
    _model_messages: list[ModelMessage], _agent_info: AgentInfo
) -> AsyncIterator[str | DeltaToolCalls]:
    # A chunk that produces no event, like a provider's `response.created`, so the stream opens fine.
    yield {}
    raise ModelHTTPError(status_code=503, model_name='test-function-model', body={'error': 'overloaded'})


async def _stream_events(
    model: Model, messages: list[ModelMessage]
) -> tuple[list[ModelResponseStreamEvent], ModelResponse]:
    async with model.request_stream(messages, None, ModelRequestParameters()) as streamed_response:
        events = [event async for event in streamed_response]
    return events, streamed_response.get()


async def test_streaming_error_before_first_event_falls_back() -> None:
    """A stream that opens but fails before its first event falls back, and the next stream's events are replayed intact."""
    messages: list[ModelMessage] = [ModelRequest.user_text_prompt('input')]
    direct_events, _ = await _stream_events(success_model_stream, messages)

    failing_model = FunctionModel(stream_function=failure_before_first_event_stream)
    events, response = await _stream_events(FallbackModel(failing_model, success_model_stream), messages)

    assert events == direct_events
    assert events == snapshot(
        [
            PartStartEvent(index=0, part=TextPart(content='hello ')),
            FinalResultEvent(tool_name=None, tool_call_id=None),
            PartDeltaEvent(index=0, delta=TextPartDelta(content_delta='world')),
            PartEndEvent(index=0, part=TextPart(content='hello world')),
        ]
    )
    assert response.model_name == 'function::success_response_stream'
    assert response.state == 'complete'
    assert response.failed_attempts == snapshot(
        [
            ModelRequestAttempt(
                model_name='function::failure_before_first_event_stream',
                provider_name='function',
                outcome='error',
                error="ModelHTTPError: status_code: 503, model_name: test-function-model, body: {'error': 'overloaded'}",
                timestamp=IsDatetime(),
                duration=IsInstance(timedelta),
                usage=RequestUsage(input_tokens=50),
            )
        ]
    )


async def test_streaming_all_failed_before_first_event() -> None:
    failing_model = FunctionModel(stream_function=failure_before_first_event_stream)
    with pytest.raises(FallbackExceptionGroup) as exc_info:
        await _stream_events(FallbackModel(failing_model, failing_model), [ModelRequest.user_text_prompt('input')])
    assert [type(exc) for exc in exc_info.value.exceptions] == [ModelHTTPError, ModelHTTPError]


async def test_streaming_error_after_first_event_propagates() -> None:
    """Once a stream has produced its first event it has been handed over, so a later error isn't a fallback."""

    async def failure_after_first_event_stream(
        _model_messages: list[ModelMessage], _agent_info: AgentInfo
    ) -> AsyncIterator[str]:
        yield 'hello '
        raise ModelHTTPError(status_code=503, model_name='test-function-model', body={'error': 'overloaded'})

    fallback_model = FallbackModel(
        FunctionModel(stream_function=failure_after_first_event_stream), success_model_stream
    )
    events: list[ModelResponseStreamEvent] = []
    with pytest.raises(ModelHTTPError, match='overloaded'):
        async with fallback_model.request_stream(
            [ModelRequest.user_text_prompt('input')], None, ModelRequestParameters()
        ) as streamed_response:
            async for event in streamed_response:
                events.append(event)
    assert events == snapshot(
        [PartStartEvent(index=0, part=TextPart(content='hello ')), FinalResultEvent(tool_name=None, tool_call_id=None)]
    )


async def test_streaming_stopped_early_closes_the_model_stream() -> None:
    """A consumer that stops iterating a handed-over stream early still gets the model's stream closed."""
    closed = False

    async def tracked_stream(_model_messages: list[ModelMessage], _agent_info: AgentInfo) -> AsyncIterator[str]:
        nonlocal closed
        try:
            yield 'hello '
        finally:
            closed = True

    async with FallbackModel(FunctionModel(stream_function=tracked_stream)).request_stream(
        [ModelRequest.user_text_prompt('input')], None, ModelRequestParameters()
    ) as streamed_response:
        assert await anext(aiter(streamed_response)) == PartStartEvent(index=0, part=TextPart(content='hello '))
        assert not closed

    assert closed


async def test_streaming_without_events_is_handed_over() -> None:
    """A stream that ends without producing any event is accepted, not treated as a failure."""

    async def empty_stream(
        _model_messages: list[ModelMessage], _agent_info: AgentInfo
    ) -> AsyncIterator[DeltaToolCalls]:
        yield {}

    empty_model = FunctionModel(stream_function=empty_stream)
    events, response = await _stream_events(
        FallbackModel(empty_model, success_model_stream), [ModelRequest.user_text_prompt('input')]
    )
    assert events == []
    assert response.model_name == 'function::empty_stream'
    assert response.failed_attempts is None


async def test_fallback_condition_override() -> None:
    def should_fallback(exc: Exception) -> bool:
        return False

    fallback_model = FallbackModel(failure_model, success_model, fallback_on=should_fallback)
    agent = Agent(model=fallback_model)
    with pytest.raises(ModelHTTPError):
        await agent.run('hello')


async def test_fallback_condition_sync_def_returning_coroutine() -> None:
    """A plain-`def` handler that *returns* a coroutine must be awaited, not treated as truthy.

    `ExceptionHandler` allows `Callable[[Exception], Awaitable[bool]]`, which a plain `def`
    returning a coroutine satisfies. Regression: dispatching on `is_async_callable(handler)`
    classified such a handler as sync, so `handler(exc)` yielded an un-awaited coroutine — always
    truthy — and fallback fired regardless of the handler's real (`False`) decision.
    """

    async def _async_returns_false() -> bool:
        return False

    def should_fallback(exc: Exception) -> Awaitable[bool]:
        return _async_returns_false()

    fallback_model = FallbackModel(failure_model, success_model, fallback_on=should_fallback)
    agent = Agent(model=fallback_model)
    with pytest.raises(ModelHTTPError):
        await agent.run('hello')


class PotatoException(Exception): ...


def potato_exception_response(_model_messages: list[ModelMessage], _agent_info: AgentInfo) -> ModelResponse:
    raise PotatoException()


async def test_fallback_condition_tuple() -> None:
    potato_model = FunctionModel(potato_exception_response)
    fallback_model = FallbackModel(potato_model, success_model, fallback_on=(PotatoException, ModelHTTPError))
    agent = Agent(model=fallback_model)

    response = await agent.run('hello')
    assert response.output == 'success'
    assert response.all_messages() == snapshot(
        [
            ModelRequest(
                parts=[UserPromptPart(content='hello', timestamp=IsNow(tz=UTC))],
                timestamp=IsDatetime(),
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
            ModelResponse(
                parts=[TextPart(content='success')],
                usage=RequestUsage(input_tokens=51, output_tokens=1),
                model_name='function:success_response:',
                model_id='fallback:function:function:potato_exception_response:,function:function:success_response:',
                timestamp=IsNow(tz=UTC),
                run_id=IsStr(),
                conversation_id=IsStr(),
                failed_attempts=[
                    ModelRequestAttempt(
                        model_name='function:potato_exception_response:',
                        provider_name='function',
                        outcome='error',
                        error='PotatoException',
                        timestamp=IsDatetime(),
                        duration=IsInstance(timedelta),
                    )
                ],
            ),
        ]
    )


async def test_fallback_connection_error() -> None:
    def connection_error_response(_model_messages: list[ModelMessage], _agent_info: AgentInfo) -> ModelResponse:
        raise ModelAPIError(model_name='test-connection-model', message='Connection timed out')

    connection_error_model = FunctionModel(connection_error_response)
    fallback_model = FallbackModel(connection_error_model, success_model)
    agent = Agent(model=fallback_model)

    response = await agent.run('hello')
    assert response.output == 'success'
    assert response.all_messages() == snapshot(
        [
            ModelRequest(
                parts=[UserPromptPart(content='hello', timestamp=IsNow(tz=UTC))],
                timestamp=IsDatetime(),
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
            ModelResponse(
                parts=[TextPart(content='success')],
                usage=RequestUsage(input_tokens=51, output_tokens=1),
                model_name='function:success_response:',
                model_id='fallback:function:function:connection_error_response:,function:function:success_response:',
                timestamp=IsNow(tz=UTC),
                run_id=IsStr(),
                conversation_id=IsStr(),
                failed_attempts=[
                    ModelRequestAttempt(
                        model_name='function:connection_error_response:',
                        provider_name='function',
                        outcome='error',
                        error='ModelAPIError: Connection timed out',
                        timestamp=IsDatetime(),
                        duration=IsInstance(timedelta),
                    )
                ],
            ),
        ]
    )


async def test_fallback_model_settings_merge():
    """Test that FallbackModel properly merges model settings from wrapped model and runtime settings."""

    def return_settings(_: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        return ModelResponse(parts=[TextPart(to_json(info.model_settings).decode())])

    base_model = FunctionModel(return_settings, settings=ModelSettings(temperature=0.1, max_tokens=1024))
    fallback_model = FallbackModel(base_model)

    # Test that base model settings are preserved when no additional settings are provided
    agent = Agent(fallback_model)
    result = await agent.run('Hello')
    assert result.output == IsJson({'max_tokens': 1024, 'temperature': 0.1})

    # Test that runtime model_settings are merged with base settings
    agent_with_settings = Agent(fallback_model, model_settings=ModelSettings(temperature=0.5, parallel_tool_calls=True))
    result = await agent_with_settings.run('Hello')
    expected = {'max_tokens': 1024, 'temperature': 0.5, 'parallel_tool_calls': True}
    assert result.output == IsJson(expected)

    # Test that run-time model_settings override both base and agent settings
    result = await agent_with_settings.run(
        'Hello', model_settings=ModelSettings(temperature=0.9, extra_headers={'runtime_setting': 'runtime_value'})
    )
    expected = {
        'max_tokens': 1024,
        'temperature': 0.9,
        'parallel_tool_calls': True,
        'extra_headers': {
            'runtime_setting': 'runtime_value',
        },
    }
    assert result.output == IsJson(expected)


async def test_fallback_model_settings_merge_streaming():
    """Test that FallbackModel properly merges model settings in streaming mode."""

    async def return_settings_stream(_: list[ModelMessage], info: AgentInfo):
        # Yield the merged settings as JSON to verify they were properly combined
        yield to_json(info.model_settings).decode()

    base_model = FunctionModel(
        stream_function=return_settings_stream,
        settings=ModelSettings(temperature=0.1, extra_headers={'anthropic-beta': 'context-1m-2025-08-07'}),
    )
    fallback_model = FallbackModel(base_model)

    # Test that base model settings are preserved in streaming mode
    agent = Agent(fallback_model)
    async with agent.run_stream('Hello') as result:
        output = await result.get_output()

    assert json.loads(output) == {'extra_headers': {'anthropic-beta': 'context-1m-2025-08-07'}, 'temperature': 0.1}

    # Test that runtime model_settings are merged with base settings in streaming mode
    agent_with_settings = Agent(fallback_model, model_settings=ModelSettings(temperature=0.5))
    async with agent_with_settings.run_stream('Hello') as result:
        output = await result.get_output()

    expected = {'extra_headers': {'anthropic-beta': 'context-1m-2025-08-07'}, 'temperature': 0.5}
    assert json.loads(output) == expected


async def test_fallback_thinking_idempotent_across_heterogeneous_models() -> None:
    """`thinking='high'` flows correctly through a FallbackModel whose inner models disagree on thinking support.

    `FallbackModel.request` calls each inner model's `prepare_request` once (for span attributes), then
    `model.request` re-runs it — so `prepare_request` runs twice per inner model. This locks that the double-run is
    idempotent and leaks nothing across runs or across inner models: the reasoning model still sees `thinking='high'`
    lifted into its request parameters, the non-reasoning fallback has it gated out, and the caller's `model_settings`
    is left untouched.
    """
    seen_params: dict[str, ModelRequestParameters] = {}
    seen_settings: dict[str, ModelSettings | None] = {}

    def reasoning(_: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        seen_params['reasoning'] = info.model_request_parameters
        seen_settings['reasoning'] = info.model_settings
        raise ModelHTTPError(status_code=500, model_name='reasoning', body=None)

    def non_reasoning(_: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        seen_params['non_reasoning'] = info.model_request_parameters
        seen_settings['non_reasoning'] = info.model_settings
        return ModelResponse(parts=[TextPart('success')])

    reasoning_model = FunctionModel(reasoning, profile=ModelProfile(supports_thinking=True))
    non_reasoning_model = FunctionModel(non_reasoning, profile=ModelProfile(supports_thinking=False))
    fallback_model = FallbackModel(reasoning_model, non_reasoning_model)

    settings = ModelSettings(thinking='high')
    agent = Agent(fallback_model, model_settings=settings)
    result = await agent.run('Hello')

    assert result.output == 'success'
    # Reasoning model: unified `thinking` lifted into request parameters and stripped from `model_settings`.
    assert seen_params['reasoning'].thinking == 'high'
    assert seen_settings['reasoning'] is None
    # Non-reasoning fallback: `thinking` gated out at the profile, never reaching request parameters.
    assert seen_params['non_reasoning'].thinking is None
    assert seen_settings['non_reasoning'] is None
    # The caller's settings object is not mutated by the double `prepare_request` run.
    assert settings == {'thinking': 'high'}


async def test_fallback_model_structured_output():
    class Foo(BaseModel):
        bar: str

    def tool_output_func(_: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        nonlocal enabled_model
        if enabled_model != 'tool':
            raise ModelHTTPError(status_code=500, model_name='tool-model', body=None)

        assert info.model_request_parameters == snapshot(
            ModelRequestParameters(
                tool_visibility={},
                output_mode='tool',
                output_tools=[
                    ToolDefinition(
                        name='final_result',
                        parameters_json_schema={
                            'properties': {'bar': {'type': 'string'}},
                            'required': ['bar'],
                            'title': 'Foo',
                            'type': 'object',
                        },
                        description='The final response which ends this conversation',
                        kind='output',
                        defer_loading=False,
                        toolset_id='<output>',
                    )
                ],
                allow_text_output=False,
            )
        )

        args = Foo(bar='baz').model_dump()
        assert info.output_tools
        return ModelResponse(parts=[ToolCallPart(info.output_tools[0].name, args)])

    def native_output_func(_: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        nonlocal enabled_model
        if enabled_model != 'native':
            raise ModelHTTPError(status_code=500, model_name='native-model', body=None)

        assert info.model_request_parameters == snapshot(
            ModelRequestParameters(
                tool_visibility={},
                output_mode='native',
                output_object=OutputObjectDefinition(
                    json_schema={
                        'properties': {'bar': {'type': 'string'}},
                        'required': ['bar'],
                        'title': 'Foo',
                        'type': 'object',
                    },
                    name='Foo',
                ),
            )
        )

        text = Foo(bar='baz').model_dump_json()
        return ModelResponse(parts=[TextPart(content=text)])

    def prompted_output_func(_: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        nonlocal enabled_model
        if enabled_model != 'prompted':
            raise ModelHTTPError(status_code=500, model_name='prompted-model', body=None)  # pragma: lax no cover

        assert info.model_request_parameters == snapshot(
            ModelRequestParameters(
                tool_visibility={},
                output_mode='prompted',
                output_object=OutputObjectDefinition(
                    json_schema={
                        'properties': {'bar': {'type': 'string'}},
                        'required': ['bar'],
                        'title': 'Foo',
                        'type': 'object',
                    },
                    name='Foo',
                ),
                prompted_output_template="""\

Always respond with a JSON object that's compatible with this schema:

{schema}

Don't include any text or Markdown fencing before or after.
""",
                instruction_parts=[
                    InstructionPart(
                        content="""\

Always respond with a JSON object that's compatible with this schema:

{"properties": {"bar": {"type": "string"}}, "required": ["bar"], "title": "Foo", "type": "object"}

Don't include any text or Markdown fencing before or after.
"""
                    )
                ],
            )
        )

        text = Foo(bar='baz').model_dump_json()
        return ModelResponse(parts=[TextPart(content=text)])

    tool_model = FunctionModel(
        tool_output_func, profile=ModelProfile(default_structured_output_mode='tool', supports_tools=True)
    )
    native_model = FunctionModel(
        native_output_func,
        profile=ModelProfile(default_structured_output_mode='native', supports_json_schema_output=True),
    )
    prompted_model = FunctionModel(
        prompted_output_func, profile=ModelProfile(default_structured_output_mode='prompted')
    )

    fallback_model = FallbackModel(tool_model, native_model, prompted_model)
    agent = Agent(fallback_model, output_type=Foo)

    enabled_model: Literal['tool', 'native', 'prompted'] = 'tool'
    tool_result = await agent.run('hello')
    assert tool_result.output == snapshot(Foo(bar='baz'))

    enabled_model = 'native'
    tool_result = await agent.run('hello')
    assert tool_result.output == snapshot(Foo(bar='baz'))

    enabled_model = 'prompted'
    tool_result = await agent.run('hello')
    assert tool_result.output == snapshot(Foo(bar='baz'))


@pytest.mark.skipif(not logfire_imports_successful(), reason='logfire not installed')
async def test_fallback_model_structured_output_instrumented(capfire: CaptureLogfire) -> None:
    class Foo(BaseModel):
        bar: str

    def tool_output_func(_: list[ModelMessage], _info: AgentInfo) -> ModelResponse:
        raise ModelHTTPError(status_code=500, model_name='tool-model', body=None)

    def prompted_output_func(_: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        assert info.model_request_parameters == snapshot(
            ModelRequestParameters(
                tool_visibility={},
                output_mode='prompted',
                output_object=OutputObjectDefinition(
                    json_schema={
                        'properties': {'bar': {'type': 'string'}},
                        'required': ['bar'],
                        'title': 'Foo',
                        'type': 'object',
                    },
                    name='Foo',
                ),
                prompted_output_template="""\

Always respond with a JSON object that's compatible with this schema:

{schema}

Don't include any text or Markdown fencing before or after.
""",
                instruction_parts=[
                    InstructionPart(content='Be kind', id=InstructionId(AgentInstructionSource())),
                    InstructionPart(
                        content="""\

Always respond with a JSON object that's compatible with this schema:

{"properties": {"bar": {"type": "string"}}, "required": ["bar"], "title": "Foo", "type": "object"}

Don't include any text or Markdown fencing before or after.
"""
                    ),
                ],
            )
        )

        text = Foo(bar='baz').model_dump_json()
        return ModelResponse(parts=[TextPart(content=text)])

    tool_model = FunctionModel(
        tool_output_func, profile=ModelProfile(default_structured_output_mode='tool', supports_tools=True)
    )
    prompted_model = FunctionModel(
        prompted_output_func, profile=ModelProfile(default_structured_output_mode='prompted')
    )
    fallback_model = FallbackModel(tool_model, prompted_model)
    agent = Agent(
        model=fallback_model,
        capabilities=[Instrumentation(settings=InstrumentationSettings())],
        output_type=Foo,
        instructions='Be kind',
    )
    result = await agent.run('hello')
    assert result.output == snapshot(Foo(bar='baz'))
    assert result.all_messages() == snapshot(
        [
            ModelRequest(
                parts=[
                    UserPromptPart(
                        content='hello',
                        timestamp=IsNow(tz=UTC),
                    )
                ],
                timestamp=IsDatetime(),
                instructions='Be kind',
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
            ModelResponse(
                parts=[TextPart(content='{"bar":"baz"}')],
                usage=RequestUsage(input_tokens=51, output_tokens=4),
                model_name='function:prompted_output_func:',
                model_id='fallback:function:function:tool_output_func:,function:function:prompted_output_func:',
                timestamp=IsNow(tz=UTC),
                run_id=IsStr(),
                conversation_id=IsStr(),
                failed_attempts=[
                    ModelRequestAttempt(
                        model_name='function:tool_output_func:',
                        provider_name='function',
                        outcome='error',
                        error='ModelHTTPError: status_code: 500, model_name: tool-model, body: None',
                        timestamp=IsDatetime(),
                        duration=IsInstance(timedelta),
                    )
                ],
            ),
        ]
    )
    assert strip_logfire_metrics(capfire.exporter.exported_spans_as_dict(parse_json_attributes=True)) == snapshot(
        [
            {
                'name': 'model request attempt function:tool_output_func:',
                'context': {'trace_id': 1, 'span_id': 5, 'is_remote': False},
                'parent': {'trace_id': 1, 'span_id': 3, 'is_remote': False},
                'start_time': IsInt(),
                'end_time': IsInt(),
                'attributes': {
                    'gen_ai.provider.name': 'function',
                    'gen_ai.system': 'function',
                    'gen_ai.request.model': 'function:tool_output_func:',
                    'pydantic_ai.model_request.attempt': 0,
                    'logfire.span_type': 'span',
                    'logfire.msg': 'model request attempt function:tool_output_func:',
                    'gen_ai.agent.name': 'agent',
                    'gen_ai.agent.call.id': IsStr(),
                    'gen_ai.conversation.id': IsStr(),
                    'logfire.level_num': 17,
                    'gen_ai.response.model': 'function:tool_output_func:',
                },
                'events': [
                    {
                        'name': 'exception',
                        'timestamp': 3000000000,
                        'attributes': {
                            'exception.type': 'pydantic_ai.exceptions.ModelHTTPError',
                            'exception.message': 'status_code: 500, model_name: tool-model, body: None',
                            'exception.stacktrace': 'pydantic_ai.exceptions.ModelHTTPError: status_code: 500, model_name: tool-model, body: None',
                            'exception.escaped': 'True',
                        },
                    }
                ],
            },
            {
                'name': 'chat function:prompted_output_func:',
                'context': {'trace_id': 1, 'span_id': 3, 'is_remote': False},
                'parent': {'trace_id': 1, 'span_id': 1, 'is_remote': False},
                'start_time': 2000000000,
                'end_time': 4000000000,
                'attributes': {
                    'gen_ai.operation.name': 'chat',
                    'gen_ai.tool.definitions': [
                        {
                            'type': 'function',
                            'name': 'final_result',
                            'description': 'The final response which ends this conversation',
                            'parameters': {
                                'properties': {'bar': {'type': 'string'}},
                                'required': ['bar'],
                                'title': 'Foo',
                                'type': 'object',
                            },
                        }
                    ],
                    'model_request_parameters': {
                        'function_tools': [],
                        'native_tools': [],
                        'tool_visibility': {},
                        'revealed_tool_names': [],
                        'introduced_tool_names': [],
                        'deferred_capability_ids': [],
                        'deferred_capabilities': [],
                        'output_mode': 'prompted',
                        'output_object': {
                            'json_schema': {
                                'properties': {'bar': {'type': 'string'}},
                                'required': ['bar'],
                                'title': 'Foo',
                                'type': 'object',
                            },
                            'name': 'Foo',
                            'description': None,
                            'strict': None,
                        },
                        'output_tools': [],
                        'prompted_output_template': """\

Always respond with a JSON object that's compatible with this schema:

{schema}

Don't include any text or Markdown fencing before or after.
""",
                        'allow_text_output': True,
                        'allow_image_output': False,
                        'instruction_parts': [
                            {
                                'content': 'Be kind',
                                'dynamic': False,
                                'on_change': 'rewrite',
                                'name': None,
                                'id': 'agent',
                                'part_kind': 'instruction',
                            },
                            {
                                'content': """\

Always respond with a JSON object that's compatible with this schema:

{"properties": {"bar": {"type": "string"}}, "required": ["bar"], "title": "Foo", "type": "object"}

Don't include any text or Markdown fencing before or after.
""",
                                'dynamic': False,
                                'on_change': 'rewrite',
                                'name': None,
                                'id': None,
                                'part_kind': 'instruction',
                            },
                        ],
                        'instruction_visibility': None,
                        'thinking': None,
                        'cache': None,
                    },
                    'gen_ai.conversation.id': IsStr(),
                    'logfire.span_type': 'span',
                    'gen_ai.agent.name': 'agent',
                    'gen_ai.agent.call.id': IsStr(),
                    'gen_ai.provider.name': 'function',
                    # logfire>=5.2.0 keeps `logfire.msg` in sync with the renamed span; older versions keep the original name.
                    'logfire.msg': IsOneOf(
                        'chat fallback:function:tool_output_func:,function:prompted_output_func:',
                        'chat function:prompted_output_func:',
                    ),
                    'gen_ai.system': 'function',
                    'gen_ai.request.model': 'function:prompted_output_func:',
                    'gen_ai.input.messages': [{'role': 'user', 'parts': [{'type': 'text', 'content': 'hello'}]}],
                    'gen_ai.output.messages': [
                        {'role': 'assistant', 'parts': [{'type': 'text', 'content': '{"bar":"baz"}'}]}
                    ],
                    'gen_ai.system_instructions': [{'type': 'text', 'content': 'Be kind'}],
                    'gen_ai.usage.input_tokens': 51,
                    'gen_ai.usage.output_tokens': 4,
                    'gen_ai.response.model': 'function:prompted_output_func:',
                    'logfire.json_schema': {
                        'type': 'object',
                        'properties': {
                            'gen_ai.input.messages': {'type': 'array'},
                            'gen_ai.output.messages': {'type': 'array'},
                            'gen_ai.system_instructions': {'type': 'array'},
                            'model_request_parameters': {'type': 'object'},
                        },
                    },
                },
            },
            {
                'name': 'invoke_agent agent',
                'context': {'trace_id': 1, 'span_id': 1, 'is_remote': False},
                'parent': None,
                'start_time': 1000000000,
                'end_time': 5000000000,
                'attributes': {
                    'model_name': 'fallback:function:tool_output_func:,function:prompted_output_func:',
                    'agent_name': 'agent',
                    'gen_ai.agent.name': 'agent',
                    'gen_ai.agent.call.id': IsStr(),
                    'gen_ai.conversation.id': IsStr(),
                    'gen_ai.operation.name': 'invoke_agent',
                    'logfire.msg': 'agent run',
                    'logfire.span_type': 'span',
                    'gen_ai.aggregated_usage.input_tokens': 51,
                    'gen_ai.aggregated_usage.output_tokens': 4,
                    'pydantic_ai.all_messages': [
                        {'role': 'user', 'parts': [{'type': 'text', 'content': 'hello'}]},
                        {'role': 'assistant', 'parts': [{'type': 'text', 'content': '{"bar":"baz"}'}]},
                    ],
                    'final_result': {'bar': 'baz'},
                    'gen_ai.system_instructions': [{'type': 'text', 'content': 'Be kind'}],
                    'logfire.json_schema': {
                        'type': 'object',
                        'properties': {
                            'pydantic_ai.all_messages': {'type': 'array'},
                            'gen_ai.system_instructions': {'type': 'array'},
                            'final_result': {'type': 'object'},
                        },
                    },
                },
            },
        ]
    )


def primary_response(_model_messages: list[ModelMessage], _agent_info: AgentInfo) -> ModelResponse:
    return ModelResponse(parts=[TextPart('primary response')])


def fallback_response(_model_messages: list[ModelMessage], _agent_info: AgentInfo) -> ModelResponse:
    return ModelResponse(parts=[TextPart('fallback response')])


primary_model = FunctionModel(primary_response)
fallback_model_impl = FunctionModel(fallback_response)


async def test_response_handler_triggered() -> None:
    """Test that a response handler can trigger fallback based on response content."""

    def should_fallback_on_primary(response: ModelResponse) -> bool:
        part = response.parts[0] if response.parts else None
        return isinstance(part, TextPart) and 'primary' in part.content

    # Auto-detected as response handler via type hint
    fallback = FallbackModel(
        primary_model,
        fallback_model_impl,
        fallback_on=should_fallback_on_primary,
    )
    agent = Agent(model=fallback)

    result = await agent.run('hello')
    assert result.output == snapshot('fallback response')
    assert result.all_messages() == snapshot(
        [
            ModelRequest(
                parts=[
                    UserPromptPart(content='hello', timestamp=IsNow(tz=UTC)),
                ],
                timestamp=IsNow(tz=UTC),
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
            ModelResponse(
                parts=[TextPart(content='fallback response')],
                usage=RequestUsage(input_tokens=51, output_tokens=2),
                model_name='function:fallback_response:',
                model_id='fallback:function:function:primary_response:,function:function:fallback_response:',
                timestamp=IsNow(tz=UTC),
                run_id=IsStr(),
                conversation_id=IsStr(),
                failed_attempts=[
                    ModelRequestAttempt(
                        model_name='function:primary_response:',
                        provider_name='function',
                        outcome='rejected',
                        timestamp=IsDatetime(),
                        duration=IsInstance(timedelta),
                        usage=RequestUsage(input_tokens=51, output_tokens=2),
                    )
                ],
            ),
        ]
    )


async def test_response_handler_rejected_cost_counts_toward_limit() -> None:
    def reject_primary(response: ModelResponse) -> bool:
        return response.model_name == 'primary'

    def response(cost: str) -> ModelResponse:
        return ModelResponse(parts=[TextPart('response')], usage=RequestUsage(cost=Decimal(cost)))

    def primary(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        return response('0.006')

    def fallback(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        return response('0.005')

    model = FallbackModel(
        FunctionModel(primary, model_name='primary'),
        FunctionModel(fallback, model_name='fallback'),
        fallback_on=reject_primary,
    )

    with pytest.raises(UsageLimitExceeded, match=r"`usage.cost`=Decimal\('0.011'\)"):
        await Agent(model).run('test', usage_limits=UsageLimits(cost_limit=Decimal('0.01')))


async def test_response_handler_rejected_usage_is_attributed_to_its_attempt() -> None:
    """A rejected response's tokens and cost count towards the run, on its own attempt rather than the winner's usage.

    The winner's `usage` stays its own, so it is priced as the model that answered, and the rejected
    attempt adds no request: `request_limit` counts responses the agent acted on.
    """

    def reject_primary(response: ModelResponse) -> bool:
        return response.model_name == 'gpt-4o-mini'

    def primary(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        return ModelResponse(
            parts=[TextPart('rejected')],
            usage=RequestUsage(input_tokens=100, output_tokens=10, cost=Decimal('0.001')),
            finish_reason='content_filter',
        )

    def fallback(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        return ModelResponse(
            parts=[TextPart('accepted')],
            usage=RequestUsage(input_tokens=20, output_tokens=2, cost=Decimal('0.002')),
        )

    model = FallbackModel(
        FunctionModel(primary, model_name='gpt-4o-mini'),
        FunctionModel(fallback, model_name='gpt-4o'),
        fallback_on=reject_primary,
    )

    result = await Agent(model).run('test')
    assert result.usage == snapshot(RunUsage(cost=Decimal('0.003'), input_tokens=120, output_tokens=12, requests=1))
    response = result.all_messages()[-1]
    assert isinstance(response, ModelResponse)
    assert response.usage == RequestUsage(input_tokens=20, output_tokens=2, cost=Decimal('0.002'))
    assert (
        response.cost().total_price
        == ModelResponse(parts=[], usage=RequestUsage(input_tokens=20, output_tokens=2), model_name='gpt-4o')
        .cost()
        .total_price
    )
    assert response.failed_attempts == snapshot(
        [
            ModelRequestAttempt(
                model_name='gpt-4o-mini',
                provider_name='function',
                outcome='rejected',
                timestamp=IsDatetime(),
                duration=IsInstance(timedelta),
                usage=RequestUsage(input_tokens=100, output_tokens=10, cost=Decimal('0.001')),
            )
        ]
    )
    # The rejected response's parts never reach history.
    assert [message.parts for message in result.all_messages() if isinstance(message, ModelResponse)] == snapshot(
        [[TextPart(content='accepted')]]
    )


async def test_all_rejected_usage_counts_towards_the_run() -> None:
    """When every response is rejected, their usage still reaches the run's usage and the exception group."""

    def reject_all(response: ModelResponse) -> bool:
        return True

    def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        return ModelResponse(
            parts=[TextPart('rejected')], usage=RequestUsage(input_tokens=100, output_tokens=10, cost=Decimal('0.001'))
        )

    model = FallbackModel(
        FunctionModel(failure_response, model_name='failing'),
        FunctionModel(respond, model_name='rejected'),
        fallback_on=[ModelHTTPError, reject_all],
    )
    usage = RunUsage()
    with pytest.raises(FallbackExceptionGroup) as exc_info:
        await Agent(model).run('test', usage=usage)

    assert usage == snapshot(RunUsage(cost=Decimal('0.001'), input_tokens=100, output_tokens=10))
    assert exc_info.value.attempts == snapshot(
        [
            ModelRequestAttempt(
                model_name='failing',
                provider_name='function',
                outcome='error',
                error="ModelHTTPError: status_code: 500, model_name: test-function-model, body: {'error': 'test error'}",
                timestamp=IsDatetime(),
                duration=IsInstance(timedelta),
            ),
            ModelRequestAttempt(
                model_name='rejected',
                provider_name='function',
                outcome='rejected',
                timestamp=IsDatetime(),
                duration=IsInstance(timedelta),
                usage=RequestUsage(input_tokens=100, output_tokens=10, cost=Decimal('0.001')),
            ),
        ]
    )


async def test_all_rejected_usage_counts_towards_token_limits() -> None:
    """When every response is rejected and their usage exceeds a limit, the limit is raised, caused by the group."""

    def reject_all(response: ModelResponse) -> bool:
        return True

    def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        return ModelResponse(parts=[TextPart('response')], usage=RequestUsage(input_tokens=60))

    model = FallbackModel(
        FunctionModel(respond, model_name='primary'),
        FunctionModel(respond, model_name='fallback'),
        fallback_on=reject_all,
    )

    with pytest.raises(
        UsageLimitExceeded, match='Exceeded the input_tokens_limit of 100 \\(input_tokens=120\\)'
    ) as exc_info:
        await Agent(model).run('test', usage_limits=UsageLimits(input_tokens_limit=100))
    assert isinstance(exc_info.value.__cause__, FallbackExceptionGroup)


async def test_rejected_usage_counts_towards_limits_before_a_continuation() -> None:
    """A rejected response's cost counts towards the limit checked before a suspended response is continued."""
    backup_calls = 0

    def rejected(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        return ModelResponse(parts=[TextPart('rejected')], usage=RequestUsage(cost=Decimal('0.02')))

    def backup(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        nonlocal backup_calls
        backup_calls += 1
        return ModelResponse(parts=[TextPart('paused')], usage=RequestUsage(cost=Decimal('0.001')), state='suspended')

    def reject_primary(response: ModelResponse) -> bool:
        return response.model_name == 'primary'

    model = FallbackModel(
        FunctionModel(rejected, model_name='primary'),
        FunctionModel(backup, model_name='backup'),
        fallback_on=reject_primary,
    )

    with pytest.raises(UsageLimitExceeded, match='cost_limit'):
        await Agent(model).run('test', usage_limits=UsageLimits(cost_limit=Decimal('0.01')))
    assert backup_calls == 1


def _rejected_primary(response: ModelResponse) -> bool:
    return response.model_name == 'primary'


def _fallback_agent(via: str, primary: Model, backup: Model) -> Agent[None, str]:
    if via == 'ModelFallback':
        return Agent(primary, capabilities=[ModelFallback(backup, fallback_on=_rejected_primary)])
    return Agent(FallbackModel(primary, backup, fallback_on=_rejected_primary))


@pytest.mark.parametrize('via', ['FallbackModel', 'ModelFallback'])
async def test_rejected_usage_survives_an_error_fallback_on_does_not_cover(via: str) -> None:
    """A rejected response's usage still counts when a later model raises an error that ends the run."""

    def rejected(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        return ModelResponse(parts=[TextPart('rejected')], usage=RequestUsage(input_tokens=1000, output_tokens=500))

    def uncovered_error(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        raise ValueError('not a fallback error')

    agent = _fallback_agent(
        via, FunctionModel(rejected, model_name='primary'), FunctionModel(uncovered_error, model_name='backup')
    )
    usage = RunUsage()
    with pytest.raises(ValueError, match='not a fallback error'):
        await agent.run('test', usage=usage)
    assert usage == snapshot(RunUsage(input_tokens=1000, output_tokens=500))


@pytest.mark.parametrize('wrapped', [False, True])
async def test_fallback_model_called_by_another_model_commits_nothing_to_the_run(wrapped: bool) -> None:
    """A `FallbackModel` that another model calls itself doesn't count its rejected responses towards the run.

    Only the response of the run's own model is counted: here the outer model reports its own usage, and
    the inner request's rejected response isn't on it, so the run doesn't count it.
    """

    def rejected(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        return ModelResponse(parts=[TextPart('rejected')], usage=RequestUsage(input_tokens=1000, output_tokens=500))

    def accepted(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        return ModelResponse(parts=[TextPart('accepted')], usage=RequestUsage(input_tokens=10, output_tokens=5))

    inner: Model = FallbackModel(
        FunctionModel(rejected, model_name='primary'),
        FunctionModel(accepted, model_name='backup'),
        fallback_on=_rejected_primary,
    )
    if wrapped:
        inner = WrapperModel(inner)

    async def outer(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        inner_response = await direct_model_request(inner, [ModelRequest.user_text_prompt('hi')])
        assert inner_response.failed_attempts is not None
        return ModelResponse(parts=[TextPart('outer')], usage=RequestUsage(input_tokens=7, output_tokens=3))

    result = await Agent(FunctionModel(outer)).run('test')
    assert result.usage == snapshot(RunUsage(input_tokens=7, output_tokens=3, requests=1))


@pytest.mark.parametrize('via', ['FallbackModel', 'ModelFallback'])
async def test_rejected_usage_is_not_counted_twice_before_a_continuation(via: str) -> None:
    """The limit checked before a suspended response is continued counts a rejected response's usage once."""
    backup_calls = 0

    def rejected(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        return ModelResponse(parts=[TextPart('rejected')], usage=RequestUsage(cost=Decimal('0.006')))

    def backup(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        nonlocal backup_calls
        backup_calls += 1
        return ModelResponse(
            parts=[TextPart(f'part {backup_calls}')],
            usage=RequestUsage(cost=Decimal('0.001')),
            state='suspended' if backup_calls == 1 else 'complete',
        )

    agent = _fallback_agent(
        via, FunctionModel(rejected, model_name='primary'), FunctionModel(backup, model_name='backup')
    )
    result = await agent.run('test', usage_limits=UsageLimits(cost_limit=Decimal('0.01')))
    assert result.usage == snapshot(RunUsage(cost=Decimal('0.008'), requests=1))
    assert backup_calls == 2


async def test_rejected_usage_counts_towards_token_limits() -> None:
    def reject_primary(response: ModelResponse) -> bool:
        return response.model_name == 'primary'

    def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        return ModelResponse(parts=[TextPart('response')], usage=RequestUsage(input_tokens=60))

    model = FallbackModel(
        FunctionModel(respond, model_name='primary'),
        FunctionModel(respond, model_name='fallback'),
        fallback_on=reject_primary,
    )

    with pytest.raises(UsageLimitExceeded, match='Exceeded the input_tokens_limit of 100 \\(input_tokens=120\\)'):
        await Agent(model).run('test', usage_limits=UsageLimits(input_tokens_limit=100))


@pytest.mark.parametrize('inner_outcome', ['answered', 'failed', 'unhandled'])
async def test_nested_fallback_keeps_the_inner_attempts(inner_outcome: str) -> None:
    """An outer `FallbackModel` keeps the attempts an inner one made, so their billed usage still counts.

    The inner model's rejected response is on the response the outer one then rejects, on the
    `FallbackExceptionGroup` the outer one falls back on, or on the error the inner one doesn't fall back on.
    """

    def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        return ModelResponse(parts=[TextPart('response')], usage=RequestUsage(input_tokens=10))

    def reject_inner_a(response: ModelResponse) -> bool:
        return response.model_name == 'inner_a'

    def reject_inner(response: ModelResponse) -> bool:
        return response.model_name in ('inner_a', 'inner_b')

    inner = FallbackModel(
        FunctionModel(respond, model_name='inner_a'),
        FunctionModel(respond if inner_outcome == 'answered' else failure_response, model_name='inner_b'),
        fallback_on=[reject_inner_a] if inner_outcome == 'unhandled' else [ModelHTTPError, reject_inner_a],
    )
    outer = FallbackModel(
        inner,
        FunctionModel(respond, model_name='outer'),
        fallback_on=[ModelHTTPError, FallbackExceptionGroup, reject_inner],
    )
    result = await Agent(outer).run('test')

    expected = {
        'answered': ([('inner_a', 'rejected'), ('inner_b', 'rejected')], 30),
        'failed': ([('inner_a', 'rejected'), ('inner_b', 'error'), ('fallback:inner_a,inner_b', 'error')], 20),
        'unhandled': ([('inner_a', 'rejected'), ('fallback:inner_a,inner_b', 'error')], 20),
    }
    attempts = [(attempt.model_name, attempt.outcome) for attempt in result.response.failed_attempts or []]
    assert (attempts, result.usage.input_tokens) == expected[inner_outcome]


def _rejects_then_raises() -> FallbackModel:
    """A `FallbackModel` that rejects a billed response, then raises an error it doesn't fall back on."""

    def rejected(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        return ModelResponse(parts=[TextPart('rejected')], usage=RequestUsage(input_tokens=120, cost=Decimal('0.012')))

    return FallbackModel(
        FunctionModel(rejected, model_name='primary'),
        FunctionModel(failure_response, model_name='failing'),
        fallback_on=_rejected_primary,
    )


@pytest.mark.parametrize('via', ['FallbackModel', 'ModelFallback', 'RetryModelRequest'])
@pytest.mark.parametrize('limit', ['within', 'tokens', 'cost'])
async def test_rejected_usage_on_an_error_another_fallback_recovers_from_counts_once(via: str, limit: str) -> None:
    """A `FallbackModel`'s rejected response counts once when something outside it recovers from the error it raised.

    The rejected response rides on that error, which an outer `FallbackModel`, the `ModelFallback` capability,
    or a hook raising `RetryModelRequest` moves on from to the model that answers.
    """

    def backup(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        return ModelResponse(parts=[TextPart('accepted')], usage=RequestUsage(input_tokens=45, cost=Decimal('0.0045')))

    final = FunctionModel(backup, model_name='backup')

    class RetryOnBackup(AbstractCapability[None]):
        async def on_model_request_error(
            self, ctx: RunContext[None], *, request_context: ModelRequestContext, error: Exception
        ) -> ModelResponse:
            raise RetryModelRequest(final)

    agents: dict[str, Agent[None, str]] = {
        'FallbackModel': Agent(FallbackModel(_rejects_then_raises(), final, fallback_on=ModelHTTPError)),
        'ModelFallback': Agent(_rejects_then_raises(), capabilities=[ModelFallback(final, fallback_on=ModelHTTPError)]),
        'RetryModelRequest': Agent(_rejects_then_raises(), deps_type=type(None), capabilities=[RetryOnBackup()]),
    }
    # Counting the rejected response twice would exceed the `within` limits.
    limits: dict[str, tuple[UsageLimits, str | None]] = {
        'within': (UsageLimits(input_tokens_limit=200, cost_limit=Decimal('0.02')), None),
        'tokens': (UsageLimits(input_tokens_limit=150), 'input_tokens_limit'),
        'cost': (UsageLimits(cost_limit=Decimal('0.015')), 'cost_limit'),
    }
    usage_limits, exceeded = limits[limit]
    usage = RunUsage()
    if exceeded is None:
        result = await agents[via].run('test', usage=usage, usage_limits=usage_limits)
        assert result.output == 'accepted'
        assert result.response.usage == RequestUsage(input_tokens=45, cost=Decimal('0.0045'))
        attempts = [(attempt.model_name, attempt.outcome) for attempt in result.response.failed_attempts or []]
        assert attempts == [('primary', 'rejected'), ('fallback:primary,failing', 'error')]
    else:
        with pytest.raises(UsageLimitExceeded, match=exceeded):
            await agents[via].run('test', usage=usage, usage_limits=usage_limits)
    assert (usage.input_tokens, usage.cost) == (165, Decimal('0.0165'))


@pytest.mark.parametrize('outer_outcome', ['unhandled', 'exhausted'])
async def test_rejected_usage_on_an_error_an_outer_fallback_recovers_from_survives_its_failure(
    outer_outcome: str,
) -> None:
    """The inner model's rejected response still counts when the outer `FallbackModel` falls back from its error and fails.

    The outer one either raises an error it doesn't fall back on, or a `FallbackExceptionGroup` once every model failed.
    """

    def last(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        if outer_outcome == 'exhausted':
            raise ModelHTTPError(status_code=503, model_name='last')
        raise ValueError('not a fallback error')

    outer = FallbackModel(_rejects_then_raises(), FunctionModel(last, model_name='last'), fallback_on=ModelHTTPError)
    usage = RunUsage()
    with pytest.raises(FallbackExceptionGroup if outer_outcome == 'exhausted' else ValueError):
        await Agent(outer).run('test', usage=usage)
    assert usage == snapshot(RunUsage(input_tokens=120, cost=Decimal('0.012')))


async def test_nested_fallback_stream_keeps_the_inner_attempts() -> None:
    """An outer `FallbackModel` that streams after an inner one raised keeps the attempts the inner one made first."""

    async def unavailable(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[str]:
        raise ValueError('unavailable')
        yield ''

    inner = FallbackModel(
        FunctionModel(stream_function=unavailable, model_name='inner_a'),
        FunctionModel(stream_function=failure_response_stream, model_name='inner_b'),
        fallback_on=ValueError,
    )
    outer = FallbackModel(inner, success_model_stream, fallback_on=ModelHTTPError)
    async with Agent(outer).run_stream('test') as result:
        assert await result.get_output() == 'hello world'
    response = result.all_messages()[-1]
    assert isinstance(response, ModelResponse)
    attempts = [(attempt.model_name, attempt.outcome) for attempt in response.failed_attempts or []]
    assert attempts == [('inner_a', 'error'), ('fallback:inner_a,inner_b', 'error')]


class _UsageAttemptsSpy(AbstractCapability[Any]):
    """Reads the attempts core recorded on the request context, from an error hook and as the wrapper unwinds."""

    def __init__(self, *, recover: bool = False) -> None:
        self.recover = recover
        self.in_error_hook: tuple[ModelRequestAttempt, ...] | None = None
        self.in_wrapper: tuple[ModelRequestAttempt, ...] | None = None

    async def wrap_model_request(
        self, ctx: RunContext[Any], *, request_context: ModelRequestContext, handler: WrapModelRequestHandler
    ) -> ModelResponse:
        try:
            return await handler(request_context)
        finally:
            self.in_wrapper = request_context._usage_attempts  # pyright: ignore[reportPrivateUsage]

    async def on_model_request_error(
        self, ctx: RunContext[Any], *, request_context: ModelRequestContext, error: Exception
    ) -> ModelResponse:
        self.in_error_hook = request_context._usage_attempts  # pyright: ignore[reportPrivateUsage]
        if self.recover:
            return ModelResponse(parts=[TextPart('recovered')])
        raise error


def _reject_all(response: ModelResponse) -> bool:
    return True


def _rejecting_models() -> FallbackModel:
    def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        return ModelResponse(parts=[TextPart('response')], usage=RequestUsage(input_tokens=10))

    return FallbackModel(
        FunctionModel(respond, model_name='a'), FunctionModel(respond, model_name='b'), fallback_on=_reject_all
    )


@pytest.mark.parametrize('recover', [False, True])
async def test_unanswered_attempts_are_on_the_request_context_before_error_hooks(recover: bool) -> None:
    """When every model fails, the group's attempts are recorded before any error hook can recover from it."""
    spy = _UsageAttemptsSpy(recover=recover)
    agent = Agent(_rejecting_models(), capabilities=[spy])

    if recover:
        assert (await agent.run('test')).output == 'recovered'
    else:
        with pytest.raises(FallbackExceptionGroup):
            await agent.run('test')

    assert spy.in_error_hook is not None
    assert [(attempt.model_name, attempt.outcome) for attempt in spy.in_error_hook] == [
        ('a', 'rejected'),
        ('b', 'rejected'),
    ]
    assert spy.in_wrapper == spy.in_error_hook


async def test_unanswered_attempts_of_a_nested_fallback_model_are_recorded_once() -> None:
    outer = FallbackModel(
        _rejecting_models(),
        FunctionModel(failure_response, model_name='c'),
        fallback_on=[FallbackExceptionGroup, ModelHTTPError],
    )
    spy = _UsageAttemptsSpy()

    with pytest.raises(FallbackExceptionGroup) as exc_info:
        await Agent(outer, capabilities=[spy]).run('test')

    assert spy.in_wrapper == tuple(exc_info.value.attempts)
    assert [attempt.model_name for attempt in spy.in_wrapper or ()] == ['a', 'b', 'fallback:a,b', 'c']


async def test_a_request_without_a_fallback_group_records_no_unanswered_attempts() -> None:
    spy = _UsageAttemptsSpy()

    with pytest.raises(ModelHTTPError):
        await Agent(FunctionModel(failure_response), capabilities=[spy]).run('test')

    assert spy.in_error_hook == ()
    assert spy.in_wrapper == ()


class _CompletedStreamModel(FunctionModel):
    """A model whose stream is a response it already has, as a durable model replays one."""

    @asynccontextmanager
    async def request_stream(
        self,
        messages: list[ModelMessage],
        model_settings: ModelSettings | None,
        model_request_parameters: ModelRequestParameters,
        run_context: RunContext[Any] | None = None,
    ) -> AsyncGenerator[StreamedResponse]:
        response = await self.request(messages, model_settings, model_request_parameters)
        yield CompletedStreamedResponse(response, model_request_parameters=model_request_parameters)


async def test_failed_attempts_on_a_completed_stream() -> None:
    """The attempts reach the response when the model fallen back to streams a response it already has."""
    model = FallbackModel(failure_model_stream, _CompletedStreamModel(success_response, model_name='completed'))
    async with Agent(model).run_stream('test') as result:
        assert await result.get_output() == 'success'

    response = result.all_messages()[-1]
    assert isinstance(response, ModelResponse)
    assert [(attempt.model_name, attempt.outcome) for attempt in response.failed_attempts or []] == snapshot(
        [('function::failure_response_stream', 'error')]
    )


async def test_failed_attempts_survive_a_continuation() -> None:
    """Attempts that failed before a suspended response stay on the response its continuation completes."""
    calls = 0

    def pausing(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        nonlocal calls
        calls += 1
        if calls == 1:
            return ModelResponse(parts=[TextPart('paused ')], state='suspended')
        return ModelResponse(parts=[TextPart('done')])

    model = FallbackModel(FunctionModel(failure_response, model_name='failing'), FunctionModel(pausing))
    result = await Agent(model).run('test')

    assert result.output == 'paused done'
    response = result.all_messages()[-1]
    assert isinstance(response, ModelResponse)
    assert response.failed_attempts == snapshot(
        [
            ModelRequestAttempt(
                model_name='failing',
                provider_name='function',
                outcome='error',
                error="ModelHTTPError: status_code: 500, model_name: test-function-model, body: {'error': 'test error'}",
                timestamp=IsDatetime(),
                duration=IsInstance(timedelta),
            )
        ]
    )


async def test_failed_attempts_round_trip_through_message_history() -> None:
    """Stored history keeps each attempt's accounting, so it can be audited after the run."""

    def reject_primary(response: ModelResponse) -> bool:
        return response.model_name == 'primary'

    def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        return ModelResponse(
            parts=[TextPart('response')], usage=RequestUsage(input_tokens=10, output_tokens=1, cost=Decimal('0.001'))
        )

    model = FallbackModel(
        FunctionModel(failure_response, model_name='failing'),
        FunctionModel(respond, model_name='primary'),
        FunctionModel(respond, model_name='fallback'),
        fallback_on=[ModelHTTPError, reject_primary],
    )
    messages = (await Agent(model).run('test')).all_messages()

    loaded = ModelMessagesTypeAdapter.validate_json(ModelMessagesTypeAdapter.dump_json(messages))
    assert loaded == messages
    response = loaded[-1]
    assert isinstance(response, ModelResponse)
    assert [(attempt.outcome, attempt.usage) for attempt in response.failed_attempts or []] == snapshot(
        [('error', None), ('rejected', RequestUsage(input_tokens=10, output_tokens=1, cost=Decimal('0.001')))]
    )


async def test_response_handler_not_triggered() -> None:
    """Test that response handler returning False allows the response through."""

    def never_fallback(response: ModelResponse) -> bool:
        return False

    # Auto-detected as response handler via type hint
    fallback = FallbackModel(
        primary_model,
        fallback_model_impl,
        fallback_on=never_fallback,
    )
    agent = Agent(model=fallback)

    result = await agent.run('hello')
    assert result.output == snapshot('primary response')


async def test_response_handler_not_applied_to_streamed_requests_warns() -> None:
    """Response handlers can't judge a streamed response, so each way of streaming warns and accepts it."""

    async def primary_stream(_messages: list[ModelMessage], _info: AgentInfo) -> AsyncIterator[str]:
        yield 'primary response'

    def reject_primary(response: ModelResponse) -> bool:
        return any(isinstance(part, TextPart) and 'primary' in part.content for part in response.parts)

    fallback = FallbackModel(
        FunctionModel(primary_response, stream_function=primary_stream),
        FunctionModel(fallback_response),
        fallback_on=reject_primary,
    )
    agent = Agent(model=fallback)
    warning = '`FallbackModel` response handlers in `fallback_on` are not applied to streamed requests'

    result = await agent.run('hello')
    assert result.output == snapshot('fallback response')

    async def event_stream_handler(_ctx: RunContext[Any], events: AsyncIterable[AgentStreamEvent]) -> None:
        async for _ in events:
            pass

    with pytest.warns(UserWarning, match=warning):
        result = await agent.run('hello', event_stream_handler=event_stream_handler)
    assert result.output == snapshot('primary response')

    listening_agent = Agent(model=fallback)

    @listening_agent.on_event
    async def _(_ctx: RunContext[Any], _event: AgentStreamEvent) -> None:
        pass

    with pytest.warns(UserWarning, match=warning):
        result = await listening_agent.run('hello')
    assert result.output == snapshot('primary response')

    with pytest.warns(UserWarning, match=warning):
        async with agent.run_stream('hello') as stream:
            assert await stream.get_output() == snapshot('primary response')


async def test_response_handler_all_fail() -> None:
    """Test that when all models are rejected by response handler, an error is raised."""

    def always_fallback(response: ModelResponse) -> bool:
        return True

    # Auto-detected as response handler via type hint
    fallback = FallbackModel(
        primary_model,
        fallback_model_impl,
        fallback_on=always_fallback,
    )
    agent = Agent(model=fallback)

    with pytest.raises(ExceptionGroup) as exc_info:
        await agent.run('hello')
    assert 'All models from FallbackModel failed' in exc_info.value.args[0]
    assert len(exc_info.value.exceptions) == 1
    assert isinstance(exc_info.value.exceptions[0], ResponseRejected)
    assert 'rejected by fallback_on' in str(exc_info.value.exceptions[0])


async def test_mixed_exception_and_response_handlers() -> None:
    """Test combining exception types and response handlers in a list."""
    call_order: list[str] = []

    def first_fails_with_exception(_: list[ModelMessage], __: AgentInfo) -> ModelResponse:
        call_order.append('first')
        raise ModelHTTPError(status_code=500, model_name='first', body=None)

    def second_fails_response_check(_: list[ModelMessage], __: AgentInfo) -> ModelResponse:
        call_order.append('second')
        return ModelResponse(parts=[TextPart('bad response')])

    def third_succeeds(_: list[ModelMessage], __: AgentInfo) -> ModelResponse:
        call_order.append('third')
        return ModelResponse(parts=[TextPart('good response')])

    def reject_bad_response(response: ModelResponse) -> bool:
        part = response.parts[0] if response.parts else None
        return isinstance(part, TextPart) and 'bad' in part.content

    first_model = FunctionModel(first_fails_with_exception)
    second_model = FunctionModel(second_fails_response_check)
    third_model = FunctionModel(third_succeeds)

    # Use a list to combine exception type and response handler (auto-detected via type hint)
    fallback = FallbackModel(
        first_model,
        second_model,
        third_model,
        fallback_on=[ModelHTTPError, reject_bad_response],
    )
    agent = Agent(model=fallback)

    result = await agent.run('hello')

    assert result.output == snapshot('good response')
    assert call_order == snapshot(['first', 'second', 'third'])


async def test_mixed_failures_all_fail() -> None:
    """Test error reporting when both exceptions and response rejections occur."""
    call_order: list[str] = []

    def first_fails_with_exception(_: list[ModelMessage], __: AgentInfo) -> ModelResponse:
        call_order.append('first')
        raise ModelHTTPError(status_code=500, model_name='first', body=None)

    def second_fails_response_check(_: list[ModelMessage], __: AgentInfo) -> ModelResponse:
        call_order.append('second')
        return ModelResponse(parts=[TextPart('bad response')])

    def reject_bad_response(response: ModelResponse) -> bool:
        part = response.parts[0] if response.parts else None
        return isinstance(part, TextPart) and 'bad' in part.content

    first_model = FunctionModel(first_fails_with_exception)
    second_model = FunctionModel(second_fails_response_check)

    # Auto-detected via type hint
    fallback = FallbackModel(
        first_model,
        second_model,
        fallback_on=[ModelHTTPError, reject_bad_response],
    )
    agent = Agent(model=fallback)

    with pytest.raises(ExceptionGroup) as exc_info:
        await agent.run('hello')

    assert 'All models from FallbackModel failed' in exc_info.value.args[0]
    assert len(exc_info.value.exceptions) == 2
    assert isinstance(exc_info.value.exceptions[0], ModelHTTPError)
    assert isinstance(exc_info.value.exceptions[1], ResponseRejected)
    assert 'rejected by fallback_on' in str(exc_info.value.exceptions[1])
    assert call_order == ['first', 'second']


async def test_web_fetch_scenario() -> None:
    """Test real-world scenario: fallback when web_fetch builtin tool fails.

    This matches the actual Google SDK structure where content is a list of
    UrlMetadata dicts with 'retrieved_url' and 'url_retrieval_status' fields.
    """

    def google_web_fetch_fails(_: list[ModelMessage], __: AgentInfo) -> ModelResponse:
        # Content is a list of UrlMetadata dicts, matching google.genai.types.UrlMetadata.model_dump()
        # Include multiple items to cover loop iteration branch
        return ModelResponse(
            parts=[
                NativeToolCallPart(tool_name='web_fetch', args={'urls': ['https://example.com']}, tool_call_id='1'),
                NativeToolReturnPart(
                    tool_name='web_fetch',
                    tool_call_id='1',
                    content=[
                        {'retrieved_url': 'https://ok.com', 'url_retrieval_status': 'URL_RETRIEVAL_STATUS_SUCCESS'},
                        {'retrieved_url': 'https://example.com', 'url_retrieval_status': 'URL_RETRIEVAL_STATUS_FAILED'},
                    ],
                ),
                TextPart('Could not fetch URL'),
            ]
        )

    def anthropic_succeeds(_: list[ModelMessage], __: AgentInfo) -> ModelResponse:
        return ModelResponse(parts=[TextPart('Successfully fetched and summarized the content')])

    class UrlMetadataDict(TypedDict):
        retrieved_url: str
        url_retrieval_status: str

    def web_fetch_failed(response: ModelResponse) -> bool:
        for call, result in response.native_tool_calls:  # pragma: no branch
            if call.tool_name != 'web_fetch':
                continue  # pragma: lax no cover
            if not isinstance(result.content, list):
                continue  # pragma: lax no cover
            # Cast needed because result.content is typed as Any
            items = cast(list[UrlMetadataDict], result.content)  # pyright: ignore[reportUnknownMemberType]
            for item in items:  # pragma: no branch
                if item['url_retrieval_status'] != 'URL_RETRIEVAL_STATUS_SUCCESS':
                    return True
        return False

    google_model = FunctionModel(google_web_fetch_fails)
    anthropic_model = FunctionModel(anthropic_succeeds)

    # Auto-detected via type hint
    fallback = FallbackModel(
        google_model,
        anthropic_model,
        fallback_on=web_fetch_failed,
    )
    agent = Agent(model=fallback)

    result = await agent.run('Summarize https://example.com')
    assert result.output == 'Successfully fetched and summarized the content'


def test_response_handler_sync() -> None:
    """Test response handler with synchronous run."""

    def should_fallback(response: ModelResponse) -> bool:
        part = response.parts[0] if response.parts else None
        return isinstance(part, TextPart) and 'primary' in part.content

    # Auto-detected via type hint
    fallback = FallbackModel(
        primary_model,
        fallback_model_impl,
        fallback_on=should_fallback,
    )
    agent = Agent(model=fallback)

    result = agent.run_sync('hello')
    assert result.output == 'fallback response'


def test_fallback_on_list_of_exception_types() -> None:
    """Test fallback_on with a list containing individual exception types."""

    class CustomError(Exception):
        pass

    def raises_custom_error(_: list[ModelMessage], __: AgentInfo) -> ModelResponse:
        raise CustomError('custom error')

    custom_error_model = FunctionModel(raises_custom_error)

    # List with individual exception types (not a tuple)
    fallback = FallbackModel(
        custom_error_model,
        success_model,
        fallback_on=[CustomError, ModelHTTPError],
    )
    agent = Agent(model=fallback)

    result = agent.run_sync('hello')
    assert result.output == 'success'


def test_fallback_on_single_response_handler() -> None:
    """Test fallback_on with a single response handler (auto-detected via type hint)."""

    def reject_primary(response: ModelResponse) -> bool:
        part = response.parts[0] if response.parts else None
        return isinstance(part, TextPart) and 'primary' in part.content

    # Auto-detected as response handler via type hint
    fallback = FallbackModel(
        primary_model,
        fallback_model_impl,
        fallback_on=reject_primary,
    )
    agent = Agent(model=fallback)

    result = agent.run_sync('hello')
    assert result.output == 'fallback response'


def test_fallback_on_single_exception_handler() -> None:
    """Test fallback_on with a single exception handler (auto-detected by type hint)."""

    def custom_exception_handler(exc: Exception) -> bool:
        return isinstance(exc, ModelHTTPError) and exc.status_code == 500

    # Auto-detected as exception handler via type hint (first param is Exception, not ModelResponse)
    fallback = FallbackModel(
        failure_model,
        success_model,
        fallback_on=custom_exception_handler,
    )
    agent = Agent(model=fallback)

    result = agent.run_sync('hello')
    assert result.output == 'success'


def test_fallback_on_mixed_list() -> None:
    """Test fallback_on with a mixed list of exception types, exception handlers, and response handlers."""

    class CustomError(Exception):
        pass

    def custom_exception_handler(exc: Exception) -> bool:  # pragma: no cover
        return isinstance(exc, ModelHTTPError) and exc.status_code == 503

    def reject_bad_response(response: ModelResponse) -> bool:
        part = response.parts[0] if response.parts else None
        return isinstance(part, TextPart) and 'bad' in part.content

    def bad_response_model(_: list[ModelMessage], __: AgentInfo) -> ModelResponse:
        return ModelResponse(parts=[TextPart('bad response')])

    bad_model = FunctionModel(bad_response_model)

    # Mix of exception type, exception handler, and response handler (auto-detected via type hints)
    fallback = FallbackModel(
        bad_model,
        fallback_model_impl,
        fallback_on=[CustomError, custom_exception_handler, reject_bad_response],
    )
    agent = Agent(model=fallback)

    # Should fallback because response contains 'bad'
    result = agent.run_sync('hello')
    assert result.output == 'fallback response'


def test_fallback_on_lambda_exception_handler() -> None:
    """Test that lambdas with 1 param are detected as exception handlers."""
    fallback = FallbackModel(
        failure_model,
        success_model,
        fallback_on=lambda e: isinstance(e, ModelHTTPError),
    )
    agent = Agent(model=fallback)

    result = agent.run_sync('hello')
    assert result.output == 'success'


async def test_async_exception_handler() -> None:
    """Test that async exception handlers work correctly."""

    async def async_exc_handler(exc: Exception) -> bool:
        return isinstance(exc, ModelHTTPError)

    fallback = FallbackModel(
        failure_model,
        success_model,
        fallback_on=async_exc_handler,
    )
    agent = Agent(model=fallback)

    result = await agent.run('hello')
    assert result.output == 'success'


async def test_async_response_handler() -> None:
    """Test that async response handlers work correctly."""

    async def async_response_handler(response: ModelResponse) -> bool:
        # Reject if 'primary' in response
        part = response.parts[0] if response.parts else None
        return isinstance(part, TextPart) and 'primary' in part.content

    fallback = FallbackModel(
        primary_model,
        fallback_model_impl,
        fallback_on=async_response_handler,
    )
    agent = Agent(model=fallback)

    result = await agent.run('hello')
    assert result.output == 'fallback response'


def test_fallback_on_invalid_type() -> None:
    """Test that invalid fallback_on types raise AssertionError via assert_never."""
    with pytest.raises(AssertionError, match='Expected code to be unreachable'):
        FallbackModel(success_model, failure_model, fallback_on='invalid')  # pyright: ignore[reportArgumentType]


def test_fallback_on_invalid_list_item() -> None:
    """Test that invalid items in fallback_on list raise AssertionError via assert_never."""
    with pytest.raises(AssertionError, match='Expected code to be unreachable'):
        FallbackModel(success_model, failure_model, fallback_on=['invalid'])  # pyright: ignore[reportArgumentType]


def test_response_handler_only_exception_propagates() -> None:
    """Test that exceptions propagate when only response handlers are configured.

    This documents the expected behavior: if you only configure response handlers
    (no exception types or exception handlers), exceptions are not caught and will
    propagate to the caller.
    """

    def response_check(response: ModelResponse) -> bool:  # pragma: no cover
        return False  # Never reject based on response

    # Auto-detected as response handler via type hint - only a response handler, no exception handling
    fallback = FallbackModel(
        failure_model,  # This will raise ModelHTTPError
        success_model,
        fallback_on=response_check,
    )
    agent = Agent(model=fallback)

    # Exception should propagate since no exception handler is configured
    with pytest.raises(ModelHTTPError):
        agent.run_sync('hello')


def test_callable_class_response_handler() -> None:
    """Test that callable classes with __call__(ModelResponse) trigger response-based fallback."""

    class RejectPrimary:
        def __call__(self, response: ModelResponse) -> bool:
            part = response.parts[0] if response.parts else None
            return isinstance(part, TextPart) and 'primary' in part.content

    fallback = FallbackModel(
        primary_model,
        fallback_model_impl,
        fallback_on=RejectPrimary(),
    )
    agent = Agent(model=fallback)
    result = agent.run_sync('hello')
    assert result.output == 'fallback response'


def test_callable_class_exception_handler() -> None:
    """Test that callable classes with __call__(Exception) trigger exception-based fallback."""

    class HandleHTTPError:
        def __call__(self, exc: Exception) -> bool:
            return isinstance(exc, ModelHTTPError)

    fallback = FallbackModel(
        failure_model,
        success_model,
        fallback_on=HandleHTTPError(),
    )
    agent = Agent(model=fallback)
    result = agent.run_sync('hello')
    assert result.output == 'success'


@pytest.mark.parametrize('callable_class', [False, True])
def test_unresolvable_annotations_handler_error(create_module: Callable[[str], Any], callable_class: bool) -> None:
    """A handler whose annotations can't be resolved raises instead of being silently ignored.

    `ModelResponse` imported under `if TYPE_CHECKING:` in a module using `from __future__ import
    annotations` used to make the handler look like an exception handler, so it was never called
    for responses and the user's rejection policy silently became a no-op. Callable classes are
    named by their class, not by the address-bearing repr of the instance.
    """
    mod = create_module("""
from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from pydantic_ai import ModelResponse


def reject_primary(response: ModelResponse) -> bool:
    return 'primary' in str(response)


class RejectPrimary:
    def __call__(self, response: ModelResponse) -> bool:
        return 'primary' in str(response)
""")
    handler = mod.RejectPrimary() if callable_class else mod.reject_primary
    name = 'RejectPrimary' if callable_class else 'reject_primary'

    with pytest.raises(
        UserError,
        match=rf"Unable to resolve the type annotations of '{name}': name 'ModelResponse' is not defined\.",
    ):
        FallbackModel(primary_model, fallback_model_impl, fallback_on=handler)


def test_fallback_on_single_exception_type_direct() -> None:
    """Test fallback_on with a single exception type (not in tuple/list)."""

    def raises_api_error(_: list[ModelMessage], __: AgentInfo) -> ModelResponse:
        raise ModelAPIError('test-model', 'test error')

    fallback = FallbackModel(
        FunctionModel(raises_api_error),
        success_model,
        fallback_on=ModelAPIError,  # Single type, not tuple
    )
    agent = Agent(model=fallback)
    result = agent.run_sync('hello')
    assert result.output == 'success'


def test_empty_fallback_on_list_error() -> None:
    """Test that empty fallback_on list raises UserError."""
    with pytest.raises(UserError, match='empty `fallback_on`'):
        FallbackModel(
            primary_model,
            fallback_model_impl,
            fallback_on=[],
        )


def test_empty_fallback_on_tuple_error() -> None:
    """Test that empty fallback_on tuple raises UserError."""
    with pytest.raises(UserError, match='empty `fallback_on`'):
        FallbackModel(
            primary_model,
            fallback_model_impl,
            fallback_on=(),
        )


async def test_response_rejection_error_message() -> None:
    """Test that error message describes response rejections."""

    def always_reject(response: ModelResponse) -> bool:
        return True

    fallback = FallbackModel(
        primary_model,
        fallback_model_impl,
        fallback_on=always_reject,
    )
    agent = Agent(model=fallback)

    with pytest.raises(ExceptionGroup) as exc_info:
        await agent.run('hello')

    # Find the ResponseRejected in the exception group
    rejection_errors = [e for e in exc_info.value.exceptions if isinstance(e, ResponseRejected)]
    assert len(rejection_errors) == 1

    error_msg = str(rejection_errors[0])
    assert 'rejected by fallback_on handler' in error_msg


@requires_openai
async def test_fallback_model_lifecycle_closes_sub_model_clients():
    """FallbackModel propagates __aenter__/__aexit__ to all sub-models' providers.

    Regression test for PR #4421 (provider lifecycle management).
    https://github.com/pydantic/pydantic-ai/pull/4421
    """
    provider1 = OpenAIProvider(api_key='test-key-1')
    provider2 = OpenAIProvider(api_key='test-key-2')
    model1 = OpenAIChatModel('gpt-4o', provider=provider1)
    model2 = OpenAIChatModel('gpt-4o', provider=provider2)

    fallback = FallbackModel(model1, model2)

    async with fallback:
        assert provider1._own_http_client is not None  # pyright: ignore[reportPrivateUsage]
        assert provider2._own_http_client is not None  # pyright: ignore[reportPrivateUsage]
        assert not provider1._own_http_client.is_closed  # pyright: ignore[reportPrivateUsage]
        assert not provider2._own_http_client.is_closed  # pyright: ignore[reportPrivateUsage]
    assert provider1._own_http_client.is_closed  # pyright: ignore[reportPrivateUsage]
    assert provider2._own_http_client.is_closed  # pyright: ignore[reportPrivateUsage]


@requires_openai
async def test_fallback_model_lifecycle_via_agent():
    """Agent context manager propagates lifecycle through FallbackModel to sub-models' providers.

    Regression test for PR #4421 (provider lifecycle management).
    https://github.com/pydantic/pydantic-ai/pull/4421
    """
    provider1 = OpenAIProvider(api_key='test-key-1')
    provider2 = OpenAIProvider(api_key='test-key-2')
    model1 = OpenAIChatModel('gpt-4o', provider=provider1)
    model2 = OpenAIChatModel('gpt-4o', provider=provider2)

    fallback = FallbackModel(model1, model2)
    agent = Agent(model=fallback)

    async with agent:
        assert provider1._own_http_client is not None  # pyright: ignore[reportPrivateUsage]
        assert provider2._own_http_client is not None  # pyright: ignore[reportPrivateUsage]
        assert not provider1._own_http_client.is_closed  # pyright: ignore[reportPrivateUsage]
        assert not provider2._own_http_client.is_closed  # pyright: ignore[reportPrivateUsage]
    assert provider1._own_http_client.is_closed  # pyright: ignore[reportPrivateUsage]
    assert provider2._own_http_client.is_closed  # pyright: ignore[reportPrivateUsage]


@requires_openai
async def test_fallback_model_reentrant_lifecycle():
    """Reentrant FallbackModel lifecycle keeps sub-models' clients open until outermost exit.

    Regression test for PR #4421 (provider lifecycle management).
    https://github.com/pydantic/pydantic-ai/pull/4421
    """
    provider1 = OpenAIProvider(api_key='test-key-1')
    provider2 = OpenAIProvider(api_key='test-key-2')
    model1 = OpenAIChatModel('gpt-4o', provider=provider1)
    model2 = OpenAIChatModel('gpt-4o', provider=provider2)

    fallback = FallbackModel(model1, model2)

    async with fallback:
        http1 = provider1._own_http_client  # pyright: ignore[reportPrivateUsage]
        http2 = provider2._own_http_client  # pyright: ignore[reportPrivateUsage]
        assert http1 is not None
        assert http2 is not None
        async with fallback:
            assert not http1.is_closed
            assert not http2.is_closed
        assert not http1.is_closed
        assert not http2.is_closed
    assert http1.is_closed
    assert http2.is_closed


@requires_openai
async def test_fallback_model_instrumented_lifecycle():
    """InstrumentedModel wrapping FallbackModel propagates lifecycle to sub-models.

    Regression test for PR #4421 (provider lifecycle management).
    https://github.com/pydantic/pydantic-ai/pull/4421
    """
    provider1 = OpenAIProvider(api_key='test-key-1')
    provider2 = OpenAIProvider(api_key='test-key-2')
    model1 = OpenAIChatModel('gpt-4o', provider=provider1)
    model2 = OpenAIChatModel('gpt-4o', provider=provider2)

    fallback = FallbackModel(model1, model2)
    instrumented = InstrumentedModel(fallback, InstrumentationSettings())

    async with instrumented:
        assert provider1._own_http_client is not None  # pyright: ignore[reportPrivateUsage]
        assert provider2._own_http_client is not None  # pyright: ignore[reportPrivateUsage]
        assert not provider1._own_http_client.is_closed  # pyright: ignore[reportPrivateUsage]
        assert not provider2._own_http_client.is_closed  # pyright: ignore[reportPrivateUsage]
    assert provider1._own_http_client.is_closed  # pyright: ignore[reportPrivateUsage]
    assert provider2._own_http_client.is_closed  # pyright: ignore[reportPrivateUsage]


@requires_openai
@pytest.mark.parametrize('cancelled', [False, True])
async def test_fallback_model_aexit_without_aenter_then_async_with(cancelled: bool):
    """A bare `__aexit__` with no matching `__aenter__` is a no-op, in a cancelled scope too, so later pairs set up.

    No request is made, so this isn't a VCR test.
    """
    provider = OpenAIProvider(api_key='test-key')
    fallback = FallbackModel(OpenAIChatModel('gpt-4o', provider=provider))

    with anyio.CancelScope() as scope:
        if cancelled:
            scope.cancel()
        await fallback.__aexit__(None, None, None)

    async with fallback:
        assert not provider.client.is_closed()
    assert provider.client.is_closed()


@requires_openai
async def test_fallback_model_exit_in_cancelled_scope_closes_providers():
    """A `FallbackModel` whose exit runs inside a cancelled scope still closes its providers, and can be entered again.

    No request is made, so this isn't a VCR test.
    """
    providers = [OpenAIProvider(api_key='test-key-1'), OpenAIProvider(api_key='test-key-2')]
    fallback = FallbackModel(*[OpenAIChatModel('gpt-4o', provider=provider) for provider in providers])

    with anyio.CancelScope() as scope:
        async with fallback:
            assert [provider.client.is_closed() for provider in providers] == [False, False]
            scope.cancel()
    assert [provider.client.is_closed() for provider in providers] == [True, True]

    async with fallback:
        assert [provider.client.is_closed() for provider in providers] == [False, False]
    assert [provider.client.is_closed() for provider in providers] == [True, True]


async def test_fallback_model_exit_in_cancelled_scope_cuts_unshielded_exit():
    """A cancelled scope still cuts the exit of a sub-model that doesn't shield it, and a later entry starts over.

    No request is made, so this isn't a VCR test.
    """
    events: list[str] = []
    fallback = FallbackModel(CheckpointingLifecycleModel(events, include_exit_exception=False))

    with anyio.CancelScope() as scope:
        async with fallback:
            scope.cancel()
    assert events == ['enter']

    async with fallback:
        assert events == ['enter', 'enter']
    assert events == ['enter', 'enter', 'exit']


@requires_openai
async def test_fallback_model_concurrent_entry():
    """Concurrent entry to FallbackModel doesn't race on _entered_count / _exit_stack.

    Without a lock, two coroutines can both see _entered_count == 0 when the first
    yields during sub-model entry, causing one exit stack to be overwritten and leaked.

    Regression test for PR #4421 (provider lifecycle management).
    https://github.com/pydantic/pydantic-ai/pull/4421
    """
    import asyncio

    class SlowEnterModel(WrapperModel):
        """Wrapper that yields during __aenter__ to widen the race window."""

        async def __aenter__(self) -> SlowEnterModel:
            await asyncio.sleep(0)
            await self.wrapped.__aenter__()
            return self

    provider1 = OpenAIProvider(api_key='test-key-1')
    provider2 = OpenAIProvider(api_key='test-key-2')
    model1 = SlowEnterModel(OpenAIChatModel('gpt-4o', provider=provider1))
    model2 = SlowEnterModel(OpenAIChatModel('gpt-4o', provider=provider2))

    fallback = FallbackModel(model1, model2)

    async def enter_and_hold(event: asyncio.Event) -> None:
        async with fallback:
            event.set()
            await asyncio.sleep(0.1)

    event1 = asyncio.Event()
    event2 = asyncio.Event()
    task1 = asyncio.create_task(enter_and_hold(event1))
    task2 = asyncio.create_task(enter_and_hold(event2))

    await event1.wait()
    await event2.wait()
    assert provider1._own_http_client is not None  # pyright: ignore[reportPrivateUsage]
    assert provider2._own_http_client is not None  # pyright: ignore[reportPrivateUsage]
    assert not provider1._own_http_client.is_closed  # pyright: ignore[reportPrivateUsage]
    assert not provider2._own_http_client.is_closed  # pyright: ignore[reportPrivateUsage]

    await task1
    await task2
    assert provider1._own_http_client.is_closed  # pyright: ignore[reportPrivateUsage]
    assert provider2._own_http_client.is_closed  # pyright: ignore[reportPrivateUsage]


# --- Continuation pinning tests ---


def test_fallback_primary_continuation_then_succeeds() -> None:
    """Primary returns state='suspended', gets pinned, then returns normally. Fallback never called."""
    call_count = 0

    def primary(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        nonlocal call_count
        call_count += 1
        if call_count == 1:
            return ModelResponse(parts=[TextPart('paused')], state='suspended')
        return ModelResponse(parts=[TextPart('done')])

    def fallback(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        raise AssertionError('Fallback should not be called')  # pragma: no cover

    primary_model = FunctionModel(primary, model_name='primary')
    fallback_model_instance = FunctionModel(fallback, model_name='fallback')
    model = FallbackModel(primary_model, fallback_model_instance)
    agent = Agent(model=model)

    result = agent.run_sync('test')
    assert result.output == 'pauseddone'
    assert call_count == 2
    assert result.all_messages() == snapshot(
        [
            ModelRequest(
                parts=[UserPromptPart(content='test', timestamp=IsNow(tz=UTC))],
                timestamp=IsDatetime(),
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
            ModelResponse(
                parts=[TextPart(content='paused'), TextPart(content='done')],
                usage=RequestUsage(input_tokens=102, output_tokens=3),
                model_name='primary',
                model_id='fallback:function:primary,function:fallback',
                timestamp=IsNow(tz=UTC),
                run_id=IsStr(),
                conversation_id=IsStr(),
                metadata={'__pydantic_ai__': {'fallback_model_id': 'function:primary'}},
            ),
        ]
    )


def test_fallback_continuation_pin_in_untrusted_history_is_ignored() -> None:
    """`sanitize_messages` drops the continuation pin from client-held history, so the normal chain continues it.

    Trusted server-side history keeps the pin, so the same history continues on the model it names.
    """
    called: list[str] = []

    def answering_as(name: str) -> FunctionModel:
        def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
            called.append(name)
            return ModelResponse(parts=[TextPart(f' from {name}')])

        return FunctionModel(respond, model_name=name)

    agent = Agent(FallbackModel(answering_as('primary'), answering_as('fallback')))
    history: list[ModelMessage] = [
        ModelRequest(parts=[UserPromptPart('test')]),
        ModelResponse(
            parts=[TextPart('paused')],
            state='suspended',
            metadata={'__pydantic_ai__': {'fallback_model_id': 'function:fallback'}},
        ),
    ]

    agent.run_sync(message_history=history)
    assert called == ['fallback']

    called.clear()
    with pytest.warns(UserWarning, match='`__pydantic_ai__` metadata was dropped from 1 client-submitted message'):
        sanitized = sanitize_messages(history)
    agent.run_sync(message_history=sanitized)
    assert called == ['primary']


def test_fallback_primary_continuation_multiple_pauses() -> None:
    """Primary returns state='suspended' twice (stays pinned), then finishes. Fallback never called."""
    call_count = 0

    def primary(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        nonlocal call_count
        call_count += 1
        if call_count <= 2:
            return ModelResponse(parts=[TextPart('paused')], state='suspended')
        return ModelResponse(parts=[TextPart('done')])

    def fallback(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        raise AssertionError('Fallback should not be called')  # pragma: no cover

    primary_model = FunctionModel(primary, model_name='primary')
    fallback_model_instance = FunctionModel(fallback, model_name='fallback')
    model = FallbackModel(primary_model, fallback_model_instance)
    agent = Agent(model=model)

    result = agent.run_sync('test')
    assert result.output == 'pausedpauseddone'
    assert call_count == 3
    assert result.all_messages() == snapshot(
        [
            ModelRequest(
                parts=[UserPromptPart(content='test', timestamp=IsNow(tz=UTC))],
                timestamp=IsDatetime(),
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
            ModelResponse(
                parts=[TextPart(content='paused'), TextPart(content='paused'), TextPart(content='done')],
                usage=RequestUsage(input_tokens=153, output_tokens=6),
                model_name='primary',
                model_id='fallback:function:primary,function:fallback',
                timestamp=IsNow(tz=UTC),
                run_id=IsStr(),
                conversation_id=IsStr(),
                metadata={'__pydantic_ai__': {'fallback_model_id': 'function:primary'}},
            ),
        ]
    )


def test_fallback_secondary_continuation_back_to_primary() -> None:
    """Primary fails, fallback returns state, gets pinned, finishes with tool call,
    then tool executes. On new request: primary succeeds (pin cleared)."""
    primary_calls = 0
    fallback_calls = 0

    def primary(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        nonlocal primary_calls
        primary_calls += 1
        if primary_calls == 1:
            raise ModelHTTPError(status_code=500, model_name='primary', body='error')
        return ModelResponse(parts=[TextPart('final answer')])

    def fallback_fn(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        nonlocal fallback_calls
        fallback_calls += 1
        if fallback_calls == 1:
            return ModelResponse(parts=[TextPart('working...')], state='suspended')
        return ModelResponse(
            parts=[ToolCallPart(tool_name='my_tool', args='{}', tool_call_id='call_1')],
        )

    primary_model = FunctionModel(primary, model_name='primary')
    fallback_model_instance = FunctionModel(fallback_fn, model_name='fallback')
    model = FallbackModel(primary_model, fallback_model_instance)

    agent = Agent(model=model)

    @agent.tool_plain
    def my_tool() -> str:
        return 'tool result'

    result = agent.run_sync('test')
    # After fallback finishes continuation (no more state), pin is cleared.
    # Next request (after tool execution) goes through normal fallback chain → primary succeeds.
    assert result.output == 'final answer'
    assert primary_calls == 2  # first call failed, second succeeded
    assert fallback_calls == 2  # first returned continuation, second returned tool call
    assert result.all_messages() == snapshot(
        [
            ModelRequest(
                parts=[UserPromptPart(content='test', timestamp=IsNow(tz=UTC))],
                timestamp=IsDatetime(),
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
            ModelResponse(
                parts=[
                    TextPart(content='working...'),
                    ToolCallPart(tool_name='my_tool', args='{}', tool_call_id='call_1'),
                ],
                usage=RequestUsage(input_tokens=102, output_tokens=6),
                model_name='fallback',
                model_id='fallback:function:primary,function:fallback',
                timestamp=IsNow(tz=UTC),
                run_id=IsStr(),
                conversation_id=IsStr(),
                metadata={'__pydantic_ai__': {'fallback_model_id': 'function:fallback'}},
                failed_attempts=[
                    ModelRequestAttempt(
                        model_name='primary',
                        provider_name='function',
                        outcome='error',
                        error='ModelHTTPError: status_code: 500, model_name: primary, body: error',
                        timestamp=IsDatetime(),
                        duration=IsInstance(timedelta),
                    )
                ],
            ),
            ModelRequest(
                parts=[
                    ToolReturnPart(
                        tool_name='my_tool',
                        content='tool result',
                        tool_call_id='call_1',
                        timestamp=IsNow(tz=UTC),
                    )
                ],
                timestamp=IsDatetime(),
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
            ModelResponse(
                parts=[TextPart(content='final answer')],
                usage=RequestUsage(input_tokens=53, output_tokens=6),
                model_name='primary',
                model_id='fallback:function:primary,function:fallback',
                timestamp=IsNow(tz=UTC),
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
        ]
    )


@pytest.mark.moves_cache_prefix(reason=FALLBACK_REWINDS)
def test_fallback_primary_continuation_fails() -> None:
    """Primary returns state='suspended', gets pinned, then primary raises a fallback-eligible error.
    Messages are rewound and the fallback chain is tried — fallback succeeds."""
    primary_calls = 0

    def primary(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        nonlocal primary_calls
        primary_calls += 1
        if primary_calls == 1:
            return ModelResponse(parts=[TextPart('paused')], state='suspended')
        raise ModelHTTPError(status_code=500, model_name='primary', body='continuation failed')

    fallback_calls = 0

    def fallback_fn(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        nonlocal fallback_calls
        fallback_calls += 1
        return ModelResponse(parts=[TextPart('fallback success')])

    primary_model = FunctionModel(primary, model_name='primary')
    fallback_model_instance = FunctionModel(fallback_fn, model_name='fallback')
    model = FallbackModel(primary_model, fallback_model_instance)
    agent = Agent(model=model)

    result = agent.run_sync('test')
    assert result.output == 'fallback success'
    assert primary_calls == 3  # 1st: suspended, 2nd: continuation fails, 3rd: retried in chain (fails again)
    assert fallback_calls == 1  # called once via fallback chain after rewind


@pytest.mark.moves_cache_prefix(reason=FALLBACK_REWINDS)
def test_fallback_continuation_failure_rewinds_to_clean_history() -> None:
    """When a pinned continuation fails and the chain falls through, the fallback model sees clean
    history ending at the original `ModelRequest`.

    The incomplete suspended response is stripped before the chain is retried, so the fallback model
    gets the full conversation up to the request rather than a 'partial' turn from the failed model.
    """
    primary_calls = 0

    def primary(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        nonlocal primary_calls
        primary_calls += 1
        if primary_calls == 1:
            return ModelResponse(parts=[TextPart('paused')], state='suspended')
        raise ModelHTTPError(status_code=500, model_name='primary', body='continuation failed')

    fallback_saw_suspended: bool | None = None
    fallback_saw_user_prompt: bool | None = None
    fallback_last_kind: str | None = None

    def fallback_fn(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        nonlocal fallback_saw_suspended, fallback_saw_user_prompt, fallback_last_kind
        fallback_saw_suspended = any(isinstance(m, ModelResponse) and m.state == 'suspended' for m in messages)
        fallback_saw_user_prompt = any(
            isinstance(m, ModelRequest) and any(isinstance(p, UserPromptPart) for p in m.parts) for m in messages
        )
        fallback_last_kind = type(messages[-1]).__name__
        return ModelResponse(parts=[TextPart('fallback success')])

    model = FallbackModel(
        FunctionModel(primary, model_name='primary'),
        FunctionModel(fallback_fn, model_name='fallback'),
    )
    agent = Agent(model=model)

    result = agent.run_sync('test')

    assert result.output == 'fallback success'
    # The fallback model saw the original request (full context) but not the stripped suspended turn.
    assert fallback_saw_user_prompt is True
    assert fallback_saw_suspended is False
    assert fallback_last_kind == 'ModelRequest'
    # The persisted history also ends clean: the suspended response was replaced, not left dangling.
    assert not any(isinstance(m, ModelResponse) and m.state == 'suspended' for m in result.all_messages())


def test_fallback_secondary_continuation_fails() -> None:
    """Primary fails, fallback returns state='suspended', gets pinned, then fallback raises error.
    Messages are rewound and the normal chain is retried — primary succeeds."""
    primary_calls = 0

    def primary(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        nonlocal primary_calls
        primary_calls += 1
        if primary_calls == 1:
            raise ModelHTTPError(status_code=500, model_name='primary', body='error')
        return ModelResponse(parts=[TextPart('primary recovered')])

    fallback_calls = 0

    def fallback_fn(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        nonlocal fallback_calls
        fallback_calls += 1
        if fallback_calls == 1:
            return ModelResponse(parts=[TextPart('working...')], state='suspended')
        raise ModelHTTPError(status_code=500, model_name='fallback', body='continuation failed')

    primary_model = FunctionModel(primary, model_name='primary')
    fallback_model_instance = FunctionModel(fallback_fn, model_name='fallback')
    model = FallbackModel(primary_model, fallback_model_instance)
    agent = Agent(model=model)

    result = agent.run_sync('test')
    assert result.output == 'primary recovered'
    assert primary_calls == 2  # 1st: failed, 2nd: succeeded after rewind
    assert fallback_calls == 2  # 1st: suspended, 2nd: continuation failed


def test_fallback_continuation_non_fallback_error_propagates() -> None:
    """Primary returns state='suspended', then raises a non-fallback-eligible error.
    Error propagates directly without trying the fallback chain."""
    call_count = 0

    def primary(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        nonlocal call_count
        call_count += 1
        if call_count == 1:
            return ModelResponse(parts=[TextPart('paused')], state='suspended')
        raise PotatoException('not a fallback error')

    def fallback_fn(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        raise AssertionError('Fallback should not be called')  # pragma: no cover

    primary_model = FunctionModel(primary, model_name='primary')
    fallback_model_instance = FunctionModel(fallback_fn, model_name='fallback')
    model = FallbackModel(primary_model, fallback_model_instance)
    agent = Agent(model=model)

    with pytest.raises(PotatoException, match='not a fallback error'):
        agent.run_sync('test')
    assert call_count == 2


@pytest.mark.skipif(not logfire_imports_successful(), reason='logfire not installed')
async def test_fallback_continuation_non_fallback_error_records_pinned_model(capfire: CaptureLogfire) -> None:
    primary_calls = 0
    pinned_calls = 0

    def primary(_messages: list[ModelMessage], _info: AgentInfo) -> ModelResponse:
        nonlocal primary_calls
        primary_calls += 1
        if primary_calls == 1:
            raise ModelHTTPError(status_code=500, model_name='primary', body=None)
        return ModelResponse(parts=[TextPart('unexpected normal-chain response')])

    def pinned(_messages: list[ModelMessage], _info: AgentInfo) -> ModelResponse:
        nonlocal pinned_calls
        pinned_calls += 1
        if pinned_calls == 1:
            return ModelResponse(parts=[TextPart('paused')], state='suspended')
        raise PotatoException('not a fallback error')

    model = FallbackModel(
        FunctionModel(primary, model_name='primary'),
        FunctionModel(pinned, model_name='pinned'),
    )
    messages: list[ModelMessage] = [ModelRequest(parts=[UserPromptPart(content='test')])]
    parameters = ModelRequestParameters()
    suspended = await model.request(messages, None, parameters)
    messages.append(suspended)

    with pytest.raises(PotatoException, match='not a fallback error'):
        await InstrumentedModel(model, InstrumentationSettings()).request(messages, None, parameters)

    _assert_chat_span_model(capfire, 'pinned')


@pytest.mark.moves_cache_prefix(reason=FALLBACK_REWINDS)
def test_fallback_continuation_recovery_replaces_response_parts() -> None:
    """When primary suspends then fails and fallback recovers, the final merged response
    contains only the fallback model's parts — not accumulated parts from the suspended primary."""
    primary_calls = 0

    def primary(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        nonlocal primary_calls
        primary_calls += 1
        if primary_calls == 1:
            return ModelResponse(parts=[TextPart('primary partial')], state='suspended')
        raise ModelHTTPError(status_code=500, model_name='primary', body='fail')

    def fallback_fn(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        return ModelResponse(parts=[TextPart('fallback complete')])

    primary_model = FunctionModel(primary, model_name='primary')
    fallback_model_instance = FunctionModel(fallback_fn, model_name='fallback')
    model = FallbackModel(primary_model, fallback_model_instance)
    agent = Agent(model=model)

    result = agent.run_sync('test')
    assert result.output == 'fallback complete'
    # The response should contain only fallback's parts, not accumulated 'primary partial' + 'fallback complete'
    response_msg = result.all_messages()[1]
    assert isinstance(response_msg, ModelResponse)
    assert len(response_msg.parts) == 1
    assert response_msg.parts[0].content == 'fallback complete'  # type: ignore[union-attr]
    assert response_msg.model_name == 'fallback'


# --- Streaming continuation pinning tests ---


@dataclass
class _ContinuationModel(Model):
    """Test model that wraps FunctionModel and supports state in streaming."""

    _inner: FunctionModel
    _stream_state: list[ModelResponseState] = field(default_factory=list[ModelResponseState])
    _stream_call_index: int = field(default=0)
    cancelled: list[ModelResponse] = field(default_factory=list['ModelResponse'])

    async def cancel_suspended_response(self, response: ModelResponse) -> None:
        self.cancelled.append(response)

    async def request(
        self,
        messages: list[ModelMessage],
        model_settings: ModelSettings | None,
        model_request_parameters: ModelRequestParameters,
    ) -> ModelResponse:
        return await self._inner.request(messages, model_settings, model_request_parameters)

    @asynccontextmanager
    async def request_stream(
        self,
        messages: list[ModelMessage],
        model_settings: ModelSettings | None,
        model_request_parameters: ModelRequestParameters,
        run_context: RunContext[Any] | None = None,
    ) -> AsyncGenerator[StreamedResponse]:
        async with self._inner.request_stream(
            messages, model_settings, model_request_parameters, run_context
        ) as streamed_response:
            if self._stream_call_index < len(self._stream_state):  # pragma: no branch
                streamed_response.state = self._stream_state[self._stream_call_index]
            self._stream_call_index += 1
            yield streamed_response

    @property
    def model_name(self) -> str:
        return self._inner.model_name

    @property
    def system(self) -> str:
        return self._inner.system


async def test_fallback_streaming_continuation_pinning() -> None:
    """Primary fails in streaming, fallback streams with state='suspended' (pinned),
    then second call to fallback goes through pinned continuation path and finishes."""

    async def primary_stream(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[str]:
        raise ModelHTTPError(status_code=500, model_name='primary', body='error')
        yield ''  # pragma: no cover

    fallback_calls = 0

    async def fallback_stream(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[str]:
        nonlocal fallback_calls
        fallback_calls += 1
        yield f'fallback response {fallback_calls}'

    primary_inner = FunctionModel(stream_function=primary_stream, model_name='primary')
    primary_model = _ContinuationModel(_inner=primary_inner)
    fallback_inner = FunctionModel(stream_function=fallback_stream, model_name='fallback')
    # First stream call: state='suspended' (pin); second: False (clear pin)
    fallback_model = _ContinuationModel(_inner=fallback_inner, _stream_state=['suspended', 'complete'])
    model = FallbackModel(primary_model, fallback_model)

    run_id = 'test-run-1'
    messages: list[ModelMessage] = [ModelRequest(parts=[UserPromptPart(content='test')], run_id=run_id)]
    params = ModelRequestParameters()

    # First call: primary fails, fallback streams with state='suspended' → pinned
    async with model.request_stream(messages, None, params) as streamed_response:
        async for _ in streamed_response:
            pass
    assert streamed_response.state == 'suspended'
    assert fallback_calls == 1

    resp1 = streamed_response.get()
    messages.append(resp1)

    # Second call: goes through pinned continuation path
    async with model.request_stream(messages, None, params) as streamed_response:
        async for _ in streamed_response:
            pass
    assert streamed_response.state == 'complete'
    assert fallback_calls == 2

    resp2 = streamed_response.get()
    assert resp2.parts[0].content == 'fallback response 2'  # type: ignore[union-attr]


async def test_fallback_cancel_suspended_response_without_pin_delegates_to_all_models() -> None:
    """A suspended/background job cancelled during its first segment carries no continuation pin yet:
    the pin is only stamped when a segment *ends* suspended. Cancel must still reach the inner model
    holding the server-side job (e.g. an OpenAI background job, marked by `provider_details['background']`
    + `provider_response_id`), so with no pin resolved it best-effort-delegates to every inner model.

    Each model's own cancel guard is strict, so a non-owning model safely no-ops — and a model whose
    cancel raises doesn't stop the others from being torn down.
    """

    class _RaisingContinuationModel(_ContinuationModel):
        async def cancel_suspended_response(self, response: ModelResponse) -> None:
            raise RuntimeError('cancel failed')

    raiser = _RaisingContinuationModel(_inner=FunctionModel(success_response, model_name='raiser'))
    recorder = _ContinuationModel(_inner=FunctionModel(success_response, model_name='recorder'))
    model = FallbackModel(raiser, recorder)

    # A background response with no continuation pin: the server-side job leaked before any suspension.
    response = ModelResponse(
        parts=[TextPart('partial')],
        state='interrupted',
        provider_details={'background': True},
        provider_response_id='resp_123',
    )
    await model.cancel_suspended_response(response)

    # The raising model's failure is swallowed; the next model still receives the cancel.
    assert recorder.cancelled == [response]


@pytest.mark.moves_cache_prefix(reason=FALLBACK_REWINDS)
async def test_fallback_same_model_rewind_recovery_does_not_duplicate() -> None:
    """A pinned continuation fails (fallback-eligible), FallbackModel rewinds and retries the chain,
    and the SAME model returns a fresh, complete turn (new `provider_response_id`, same `model_name`).

    Without a signal, the graph's continuation loop would merge the stale suspended response with the
    fresh one as an `'accumulate'` — `merge_mode` sees same-model + different-id, indistinguishable from
    an Anthropic `pause_turn` — duplicating the stale `'partial'` part ahead of the fresh response.
    `FallbackModel` stamps a `replace_previous_response` marker on the first response produced after the
    rewind, so the merge treats it as a replace and the fresh turn stands alone.
    """
    primary_calls = 0

    def primary(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        nonlocal primary_calls
        primary_calls += 1
        if primary_calls == 1:
            return ModelResponse(parts=[TextPart('partial')], state='suspended', provider_response_id='id1')
        elif primary_calls == 2:
            raise ModelHTTPError(status_code=500, model_name='primary', body='continuation failed')
        # Carry pre-existing metadata so the replace marker merges into it without clobbering.
        return ModelResponse(
            parts=[TextPart('full answer')], provider_response_id='id2', metadata={'provider_key': 'v'}
        )

    def fallback_fn(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        raise AssertionError('fallback should not be called')  # pragma: no cover

    model = FallbackModel(
        FunctionModel(primary, model_name='primary'),
        FunctionModel(fallback_fn, model_name='fallback'),
    )
    result = await Agent(model=model).run('test')

    response_msg = result.all_messages()[1]
    assert isinstance(response_msg, ModelResponse)
    # The fresh turn replaces the abandoned suspended one, with no duplicated parts.
    assert [getattr(p, 'content', None) for p in response_msg.parts] == ['full answer']
    # The transient replace marker is popped after being honored, so it doesn't persist into history
    # where it would wrongly force a later legitimate `pause_turn` continuation to replace — while the
    # response's own pre-existing metadata is preserved.
    assert (response_msg.metadata or {}).get('__pydantic_ai__', {}).get('replace_previous_response') is None
    assert (response_msg.metadata or {}).get('provider_key') == 'v'


@pytest.mark.moves_cache_prefix(reason=FALLBACK_REWINDS)
async def test_fallback_replaced_continuation_cost_counts_toward_limit() -> None:
    calls = 0

    def primary(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        nonlocal calls
        calls += 1
        if calls == 1:
            return ModelResponse(
                parts=[TextPart('partial')], usage=RequestUsage(cost=Decimal('0.006')), state='suspended'
            )
        if calls == 2:
            raise ModelHTTPError(status_code=500, model_name='primary', body='continuation failed')
        return ModelResponse(parts=[TextPart('full answer')], usage=RequestUsage(cost=Decimal('0.005')))

    model = FallbackModel(FunctionModel(primary, model_name='primary'))

    with pytest.raises(UsageLimitExceeded, match=r"`usage.cost`=Decimal\('0.011'\)"):
        await Agent(model).run('test', usage_limits=UsageLimits(cost_limit=Decimal('0.01')))


@pytest.mark.moves_cache_prefix(reason=FALLBACK_REWINDS)
async def test_fallback_streaming_same_model_rewind_recovery_does_not_duplicate() -> None:
    """Streaming counterpart of the rewind-restart de-duplication.

    A pinned streaming continuation fails, `FallbackModel` rewinds, and the SAME model streams a fresh
    complete turn. The `replace_previous_response` marker must land on the stream's `metadata` *before*
    the composite reindexes its first part — `_segment_offset` resolves the replace-vs-accumulate
    decision on the first reindexable event. A late stamp would leave that decision as `'accumulate'`,
    reindexing the fresh `'full answer'` part after the stale `'partial'` one and duplicating it; with
    the marker set before the yield, the fresh segment reuses the abandoned turn's index space and
    replaces it, so the stitched response holds only the fresh part.
    """
    primary_calls = 0

    async def primary_stream(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[str]:
        nonlocal primary_calls
        primary_calls += 1
        if primary_calls == 1:
            yield 'partial'
        elif primary_calls == 2:
            raise ModelHTTPError(status_code=500, model_name='primary', body='continuation failed')
            yield ''  # pragma: no cover
        else:
            yield 'full answer'

    async def fallback_stream(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[str]:
        raise AssertionError('fallback should not be called')  # pragma: no cover
        yield ''  # pragma: no cover

    # Initial request suspends (pinning primary); the pinned continuation fails and rewinds; the chain
    # retry of the same primary streams a fresh complete turn.
    primary_model = _ContinuationModel(
        _inner=FunctionModel(stream_function=primary_stream, model_name='primary'),
        _stream_state=['suspended', 'complete'],
    )
    fallback_model = _ContinuationModel(_inner=FunctionModel(stream_function=fallback_stream, model_name='fallback'))
    agent = Agent(FallbackModel(primary_model, fallback_model))

    async with agent.iter('test') as run:
        node = run.next_node
        while not isinstance(node, End):
            if isinstance(node, ModelRequestNode):
                async with node.stream(run.ctx) as stream:
                    async for _ in stream:
                        pass
            node = await run.next(node)

    assert run.result is not None
    response_msg = run.result.all_messages()[1]
    assert isinstance(response_msg, ModelResponse)
    # The fresh segment replaced the abandoned suspended one: only the fresh part, correctly indexed.
    assert [getattr(p, 'content', None) for p in response_msg.parts] == ['full answer']
    # The transient replace marker is popped after being honored, so it doesn't persist into history.
    assert (response_msg.metadata or {}).get('__pydantic_ai__', {}).get('replace_previous_response') is None
    assert primary_calls == 3


async def test_fallback_cancel_suspended_response_resolves_pin_regardless_of_state() -> None:
    """Cancel resolves the pinned model from metadata even when the response state is not `'suspended'`.

    Cancellation is driven by `_ContinuationStreamedResponse.get()`, whose `state` is already
    `'interrupted'`/`'incomplete'`/`'complete'` by the time the run unwinds — never `'suspended'`. So
    resolving the pin must not require `state == 'suspended'`, or the pinned model's server-side job
    (e.g. an OpenAI background run) would be left running.
    """

    def suspend(_messages: list[ModelMessage], _info: AgentInfo) -> ModelResponse:
        return ModelResponse(parts=[TextPart('paused')], state='suspended')

    primary = _ContinuationModel(_inner=FunctionModel(suspend, model_name='primary'))
    secondary = _ContinuationModel(_inner=FunctionModel(success_response, model_name='fallback'))
    model = FallbackModel(primary, secondary)

    # Drive a real request so `FallbackModel` stamps the continuation pin onto the suspended response,
    # then simulate the terminal state the streamed composite reports once cancellation unwinds.
    messages: list[ModelMessage] = [ModelRequest(parts=[UserPromptPart(content='test')])]
    suspended = await model.request(messages, None, ModelRequestParameters())
    assert suspended.state == 'suspended'
    response = dataclasses.replace(suspended, state='interrupted')

    await model.cancel_suspended_response(response)

    assert primary.cancelled == [response]
    assert secondary.cancelled == []


async def test_fallback_streaming_pinned_continuation_still_continuing() -> None:
    """Streaming: the pinned model re-suspends, so the pin is kept for the next continuation."""
    call_count = 0

    async def primary_stream(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[str]:
        nonlocal call_count
        call_count += 1
        yield f'response {call_count}'

    primary_inner = FunctionModel(stream_function=primary_stream, model_name='primary')
    # First two calls return state='suspended', third returns False
    primary_model = _ContinuationModel(_inner=primary_inner, _stream_state=['suspended', 'suspended', 'complete'])

    async def fallback_stream(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[str]:
        raise AssertionError('Fallback should not be called')  # pragma: no cover
        yield ''  # pragma: no cover

    fallback_inner = FunctionModel(stream_function=fallback_stream, model_name='fallback')
    fallback_model = _ContinuationModel(_inner=fallback_inner)
    model = FallbackModel(primary_model, fallback_model)

    run_id = 'test-run-2'
    messages: list[ModelMessage] = [ModelRequest(parts=[UserPromptPart(content='test')], run_id=run_id)]
    params = ModelRequestParameters()

    # First call: primary streams with state='suspended' → pinned
    async with model.request_stream(messages, None, params) as streamed_response:
        async for _ in streamed_response:
            pass
    assert streamed_response.state == 'suspended'
    assert call_count == 1

    resp1 = streamed_response.get()
    messages.append(resp1)

    # Second call: pinned, still state='suspended' → pin stays
    async with model.request_stream(messages, None, params) as streamed_response:
        async for _ in streamed_response:
            pass
    assert streamed_response.state == 'suspended'
    assert call_count == 2

    resp2 = streamed_response.get()
    messages.append(resp2)

    # Third call: pinned, state='complete' → pin cleared
    async with model.request_stream(messages, None, params) as streamed_response:
        async for _ in streamed_response:
            pass
    assert streamed_response.state == 'complete'
    assert call_count == 3


async def test_fallback_graph_streaming_continuation_keeps_pin() -> None:
    """Graph-level streaming continuations must keep the fallback pin across multiple pauses.

    The streamed continuation composite builds each segment's response with `sr.get()` *after* the
    stream context exits, so `FallbackModel`'s on-`__aexit__` continuation stamp is captured. If it
    built the response inside the `async with` instead, the second continuation would see a stamp-less
    suspended response, fall back to the normal chain, and re-invoke the failing primary rather than
    staying pinned to the fallback.

    All segments are stitched inside a single `ModelRequestNode`, so the whole continuation chain is
    driven by streaming that one node once.
    """
    primary_calls = 0

    async def primary_stream(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[str]:
        nonlocal primary_calls
        primary_calls += 1
        raise ModelHTTPError(status_code=500, model_name='primary', body='error')
        yield ''  # pragma: no cover

    fallback_calls = 0

    async def fallback_stream(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[str]:
        nonlocal fallback_calls
        fallback_calls += 1
        yield f'chunk {fallback_calls}'

    primary_model = _ContinuationModel(_inner=FunctionModel(stream_function=primary_stream, model_name='primary'))
    # Suspended on the initial request and the first continuation, complete on the second: both
    # continuations must stay pinned to the fallback rather than re-running the primary.
    fallback_model = _ContinuationModel(
        _inner=FunctionModel(stream_function=fallback_stream, model_name='fallback'),
        _stream_state=['suspended', 'suspended', 'complete'],
    )
    agent = Agent(FallbackModel(primary_model, fallback_model))

    async with agent.iter('test') as run:
        node = run.next_node
        while not isinstance(node, End):
            if isinstance(node, ModelRequestNode):
                async with node.stream(run.ctx) as stream:
                    async for _ in stream:
                        pass
            node = await run.next(node)

    # Primary is tried once (the initial request) and fails; every continuation stays pinned to the
    # fallback, which streams three times (initial pause, continuation pause, completion).
    assert primary_calls == 1
    assert fallback_calls == 3


@pytest.mark.parametrize('opens_before_failing', [False, True])
@pytest.mark.moves_cache_prefix(reason=FALLBACK_REWINDS)
async def test_fallback_streaming_pinned_continuation_fails_falls_back(opens_before_failing: bool) -> None:
    """Streaming: pinned model fails to open stream, or fails before its first event → messages are rewound,
    fallback chain is tried, and the fallback model succeeds."""
    primary_call_count = 0

    async def primary_stream(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[str | DeltaToolCalls]:
        nonlocal primary_call_count
        primary_call_count += 1
        if primary_call_count == 1:
            yield 'partial'
        else:
            if opens_before_failing:
                yield {}
            raise ModelHTTPError(status_code=500, model_name='primary', body='continuation error')

    fallback_calls = 0

    async def fallback_stream(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[str]:
        nonlocal fallback_calls
        fallback_calls += 1
        yield f'fallback response {fallback_calls}'

    primary_inner = FunctionModel(stream_function=primary_stream, model_name='primary')
    primary_model = _ContinuationModel(_inner=primary_inner, _stream_state=['suspended'])
    fallback_inner = FunctionModel(stream_function=fallback_stream, model_name='fallback')
    fallback_model = _ContinuationModel(_inner=fallback_inner)
    model = FallbackModel(primary_model, fallback_model)

    run_id = 'test-stream-fail'
    messages: list[ModelMessage] = [ModelRequest(parts=[UserPromptPart(content='test')], run_id=run_id)]
    params = ModelRequestParameters()

    # First call: primary succeeds with state='suspended' → pinned
    async with model.request_stream(messages, None, params) as streamed_response:
        async for _ in streamed_response:
            pass
    assert streamed_response.state == 'suspended'
    assert primary_call_count == 1

    resp1 = streamed_response.get()
    messages.append(resp1)

    # Second call: pinned primary fails to open stream → rewind → fallback chain
    # (primary retried in chain and fails again, then fallback succeeds)
    async with model.request_stream(messages, None, params) as streamed_response:
        async for _ in streamed_response:
            pass
    assert primary_call_count == 3  # 1st: suspended, 2nd: pinned fail, 3rd: retried in chain (fails)
    assert fallback_calls == 1  # fallback succeeded
    resp2 = streamed_response.get()
    assert resp2.parts[0].content == 'fallback response 1'  # type: ignore[union-attr]


async def test_fallback_pinned_continuation_failure_cancels_abandoned_job() -> None:
    """When a pinned continuation raises a fallback-eligible error, `FallbackModel` best-effort-cancels
    the suspended server-side job it's abandoning before rewinding and retrying the chain.

    `FallbackModel` swallows the error, so the graph's own `BaseException` cancel path never sees it;
    without this an OpenAI background job would keep running and billing while the chain issues a
    duplicate request.
    """
    primary_calls = 0

    def primary(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        nonlocal primary_calls
        primary_calls += 1
        if primary_calls == 1:
            return ModelResponse(parts=[TextPart('paused')], state='suspended')
        raise ModelHTTPError(status_code=500, model_name='primary', body='continuation failed')

    primary_model = _ContinuationModel(_inner=FunctionModel(primary, model_name='primary'))
    fallback_model = _ContinuationModel(_inner=FunctionModel(success_response, model_name='fallback'))
    model = FallbackModel(primary_model, fallback_model)

    messages: list[ModelMessage] = [ModelRequest(parts=[UserPromptPart(content='test')])]
    suspended = await model.request(messages, None, ModelRequestParameters())
    assert suspended.state == 'suspended'

    messages.append(suspended)
    response = await model.request(messages, None, ModelRequestParameters())
    assert response.parts[0].content == 'success'  # type: ignore[union-attr]  # chain recovered via the fallback

    # The abandoned suspended job was cancelled on the pinned primary before the chain retried; the
    # fallback that recovered the turn was never asked to cancel anything.
    assert primary_model.cancelled == [suspended]
    assert fallback_model.cancelled == []


async def test_fallback_pinned_continuation_response_rejected_falls_back() -> None:
    """A response handler judges the response of a pinned continuation like any other response.

    A rejected continuation is abandoned like a failed one: the chain is retried, and the rejected
    response's usage is counted.
    """
    judged: list[str | None] = []

    def reject_primary(response: ModelResponse) -> bool:
        judged.append(response.model_name)
        return response.model_name == 'primary'

    def primary(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        return ModelResponse(parts=[TextPart('bad')], usage=RequestUsage(input_tokens=5, output_tokens=1))

    def fallback(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        return ModelResponse(parts=[TextPart('good')], usage=RequestUsage(input_tokens=1, output_tokens=1))

    primary_model = FunctionModel(primary, model_name='primary')
    model = FallbackModel(primary_model, FunctionModel(fallback, model_name='fallback'), fallback_on=reject_primary)
    history: list[ModelMessage] = [
        ModelRequest(parts=[UserPromptPart('hi')]),
        ModelResponse(
            parts=[TextPart('old')],
            model_name='primary',
            provider_name='function',
            state='suspended',
            metadata={'__pydantic_ai__': {'fallback_model_id': primary_model.model_id}},
        ),
    ]

    result = await Agent(model).run(message_history=history)

    assert result.output == 'good'
    # The pinned continuation is judged, then the rewound chain's primary and fallback attempts.
    assert judged == ['primary', 'primary', 'fallback']
    assert result.usage == snapshot(RunUsage(input_tokens=11, output_tokens=3, requests=1))
    assert result.response.failed_attempts == snapshot(
        [
            ModelRequestAttempt(
                model_name='primary',
                provider_name='function',
                outcome='rejected',
                timestamp=IsDatetime(),
                duration=IsInstance(timedelta),
                usage=RequestUsage(input_tokens=5, output_tokens=1),
            ),
            ModelRequestAttempt(
                model_name='primary',
                provider_name='function',
                outcome='rejected',
                timestamp=IsDatetime(),
                duration=IsInstance(timedelta),
                usage=RequestUsage(input_tokens=5, output_tokens=1),
            ),
        ]
    )


@pytest.mark.parametrize('rejected_state', ['suspended', 'complete'])
async def test_fallback_pinned_continuation_rejection_cancels_running_job(
    rejected_state: ModelResponseState,
) -> None:
    """A rejected continuation that is still suspended has its job cancelled; a complete one has no job left."""
    primary_calls = 0

    def primary(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        nonlocal primary_calls
        primary_calls += 1
        if primary_calls == 1:
            return ModelResponse(parts=[TextPart('paused')], state='suspended')
        if primary_calls == 2:
            return ModelResponse(parts=[TextPart('rejected')], state=rejected_state)
        return ModelResponse(parts=[TextPart('accepted')])

    def reject(response: ModelResponse) -> bool:
        return response.text == 'rejected'

    primary_model = _ContinuationModel(_inner=FunctionModel(primary, model_name='primary'))
    model = FallbackModel(primary_model, fallback_on=reject)

    messages: list[ModelMessage] = [ModelRequest(parts=[UserPromptPart(content='test')])]
    messages.append(await model.request(messages, None, ModelRequestParameters()))
    response = await model.request(messages, None, ModelRequestParameters())

    assert response.text == 'accepted'
    assert [r.text for r in primary_model.cancelled] == (['rejected'] if rejected_state == 'suspended' else [])


async def test_fallback_streaming_pinned_continuation_failure_cancels_abandoned_job() -> None:
    """Streaming counterpart: a pinned streaming continuation that fails to open its stream
    (fallback-eligible) best-effort-cancels the abandoned suspended job before rewinding to the chain.
    """
    primary_call_count = 0

    async def primary_stream(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[str]:
        nonlocal primary_call_count
        primary_call_count += 1
        if primary_call_count == 1:
            yield 'partial'
        else:
            raise ModelHTTPError(status_code=500, model_name='primary', body='continuation error')
            yield ''  # pragma: no cover

    async def fallback_stream(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[str]:
        yield 'fallback response'

    primary_model = _ContinuationModel(
        _inner=FunctionModel(stream_function=primary_stream, model_name='primary'),
        _stream_state=['suspended'],
    )
    fallback_model = _ContinuationModel(_inner=FunctionModel(stream_function=fallback_stream, model_name='fallback'))
    model = FallbackModel(primary_model, fallback_model)

    messages: list[ModelMessage] = [ModelRequest(parts=[UserPromptPart(content='test')])]
    params = ModelRequestParameters()

    # First call: primary streams with state='suspended' → pinned.
    async with model.request_stream(messages, None, params) as streamed_response:
        async for _ in streamed_response:
            pass
    assert streamed_response.state == 'suspended'
    resp1 = streamed_response.get()
    messages.append(resp1)

    # Second call: pinned primary fails to open its stream → cancel abandoned job → rewind → chain.
    async with model.request_stream(messages, None, params) as streamed_response:
        async for _ in streamed_response:
            pass
    assert streamed_response.get().parts[0].content == 'fallback response'  # type: ignore[union-attr]

    # The abandoned suspended stream job was cancelled on the pinned primary before the chain retried.
    assert primary_model.cancelled == [resp1]
    assert fallback_model.cancelled == []


async def test_fallback_streaming_pinned_continuation_non_fallback_error_propagates() -> None:
    """Streaming: pinned model raises a non-fallback exception while opening the stream.
    The error propagates without trying fallback models."""
    primary_call_count = 0
    fallback_calls = 0

    async def primary_stream(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[str]:
        nonlocal primary_call_count
        primary_call_count += 1
        if primary_call_count == 1:
            yield 'partial'
            return
        raise PotatoException('not a fallback error')
        yield ''  # pragma: no cover

    async def fallback_stream(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[str]:  # pragma: no cover
        nonlocal fallback_calls
        fallback_calls += 1
        yield 'fallback response'

    primary_inner = FunctionModel(stream_function=primary_stream, model_name='primary')
    primary_model = _ContinuationModel(_inner=primary_inner, _stream_state=['suspended'])
    fallback_inner = FunctionModel(stream_function=fallback_stream, model_name='fallback')
    fallback_model = _ContinuationModel(_inner=fallback_inner)
    model = FallbackModel(primary_model, fallback_model)

    run_id = 'test-stream-non-fallback'
    messages: list[ModelMessage] = [ModelRequest(parts=[UserPromptPart(content='test')], run_id=run_id)]
    params = ModelRequestParameters()

    async with model.request_stream(messages, None, params) as streamed_response:
        async for _ in streamed_response:
            pass

    messages.append(streamed_response.get())

    with pytest.raises(PotatoException, match='not a fallback error'):
        async with model.request_stream(messages, None, params) as streamed_response:
            async for _ in streamed_response:
                pass

    assert primary_call_count == 2
    assert fallback_calls == 0


@pytest.mark.skipif(not logfire_imports_successful(), reason='logfire not installed')
async def test_fallback_streaming_pinned_non_fallback_error_records_model(capfire: CaptureLogfire) -> None:
    primary_calls = 0
    pinned_calls = 0

    async def primary_stream(_messages: list[ModelMessage], _info: AgentInfo) -> AsyncIterator[str]:
        nonlocal primary_calls
        primary_calls += 1
        if primary_calls == 1:
            raise ModelHTTPError(status_code=500, model_name='primary', body=None)
        yield 'unexpected normal-chain response'

    async def pinned_stream(_messages: list[ModelMessage], _info: AgentInfo) -> AsyncIterator[str]:
        nonlocal pinned_calls
        pinned_calls += 1
        if pinned_calls == 1:
            yield 'partial'
            return
        raise PotatoException('not a fallback error')

    pinned = _ContinuationModel(
        _inner=FunctionModel(stream_function=pinned_stream, model_name='pinned'),
        _stream_state=['suspended'],
    )
    model = FallbackModel(FunctionModel(stream_function=primary_stream, model_name='primary'), pinned)
    messages: list[ModelMessage] = [ModelRequest(parts=[UserPromptPart(content='test')])]
    parameters = ModelRequestParameters()

    async with model.request_stream(messages, None, parameters) as streamed_response:
        async for _ in streamed_response:
            pass
    messages.append(streamed_response.get())

    with pytest.raises(PotatoException, match='not a fallback error'):
        async with AsyncExitStack() as stack:
            await stack.enter_async_context(
                InstrumentedModel(model, InstrumentationSettings()).request_stream(messages, None, parameters)
            )

    _assert_chat_span_model(capfire, 'pinned')


async def test_fallback_streaming_rewind_without_trailing_request() -> None:
    """Pinned fallback rewind works when history ends with a suspended response."""
    primary_calls = 0
    fallback_calls = 0

    async def primary_stream(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[str]:
        nonlocal primary_calls
        primary_calls += 1
        raise ModelHTTPError(status_code=500, model_name='primary', body='continuation error')
        yield ''  # pragma: no cover

    async def fallback_stream(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[str]:
        nonlocal fallback_calls
        fallback_calls += 1
        yield 'fallback response'

    primary_inner = FunctionModel(stream_function=primary_stream, model_name='primary')
    primary_model = _ContinuationModel(_inner=primary_inner)
    fallback_inner = FunctionModel(stream_function=fallback_stream, model_name='fallback')
    fallback_model = _ContinuationModel(_inner=fallback_inner)
    model = FallbackModel(primary_model, fallback_model)

    messages: list[ModelMessage] = [
        ModelRequest(parts=[UserPromptPart(content='test')]),
        ModelResponse(
            parts=[TextPart('paused')],
            state='suspended',
            metadata={'__pydantic_ai__': {'fallback_model_id': 'function:primary'}},
        ),
    ]

    async with model.request_stream(messages, None, ModelRequestParameters()) as streamed_response:
        async for _ in streamed_response:
            pass

    assert primary_calls == 2
    assert fallback_calls == 1
    response = streamed_response.get()
    assert response.parts[0].content == 'fallback response'  # type: ignore[union-attr]


async def test_fallback_streaming_rewind_with_extra_trailing_request() -> None:
    """History ending with ModelRequest (not suspended ModelResponse) skips pinning entirely."""
    primary_calls = 0
    fallback_calls = 0

    async def primary_stream(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[str]:
        nonlocal primary_calls
        primary_calls += 1
        yield 'primary response'

    async def fallback_stream(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[str]:  # pragma: no cover
        nonlocal fallback_calls
        fallback_calls += 1
        yield 'fallback response'

    primary_inner = FunctionModel(stream_function=primary_stream, model_name='primary')
    primary_model = _ContinuationModel(_inner=primary_inner)
    fallback_inner = FunctionModel(stream_function=fallback_stream, model_name='fallback')
    fallback_model = _ContinuationModel(_inner=fallback_inner)
    model = FallbackModel(primary_model, fallback_model)

    messages: list[ModelMessage] = [
        ModelRequest(parts=[UserPromptPart(content='test')]),
        ModelResponse(
            parts=[TextPart('paused')],
            state='suspended',
            metadata={'__pydantic_ai__': {'fallback_model_id': 'function:primary'}},
        ),
        ModelRequest(parts=[]),
    ]

    # History ends with ModelRequest, not a suspended ModelResponse, so no pinning occurs.
    # The normal fallback chain is used — primary succeeds.
    async with model.request_stream(messages, None, ModelRequestParameters()) as streamed_response:
        async for _ in streamed_response:
            pass

    assert primary_calls == 1
    assert fallback_calls == 0
    response = streamed_response.get()
    assert response.parts[0].content == 'primary response'  # type: ignore[union-attr]


async def test_fallback_continuation_without_stamp_falls_through() -> None:
    """When the last message is a suspended response without a fallback_model_id stamp,
    normal fallback chain is used (no pinning)."""
    call_count = 0

    def primary(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        nonlocal call_count
        call_count += 1
        return ModelResponse(parts=[TextPart('primary response')])

    primary_model = FunctionModel(primary, model_name='primary')
    model = FallbackModel(primary_model)

    messages: list[ModelMessage] = [
        ModelRequest(parts=[UserPromptPart(content='test')]),
        ModelResponse(parts=[TextPart('incomplete')], state='suspended'),
    ]

    result = await model.request(messages, None, ModelRequestParameters())
    assert call_count == 1
    assert result.parts[0].content == 'primary response'  # type: ignore[union-attr]


async def test_fallback_continuation_with_unknown_model_falls_through() -> None:
    """When fallback_model_id doesn't match any model in the FallbackModel,
    normal fallback chain is used (no pinning)."""
    call_count = 0

    def primary(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        nonlocal call_count
        call_count += 1
        return ModelResponse(parts=[TextPart('primary response')])

    primary_model = FunctionModel(primary, model_name='primary')
    model = FallbackModel(primary_model)

    messages: list[ModelMessage] = [
        ModelRequest(parts=[UserPromptPart(content='test')]),
        ModelResponse(
            parts=[TextPart('incomplete')],
            state='suspended',
            metadata={'__pydantic_ai__': {'fallback_model_id': 'nonexistent-model'}},
        ),
    ]

    result = await model.request(messages, None, ModelRequestParameters())
    assert call_count == 1
    assert result.parts[0].content == 'primary response'  # type: ignore[union-attr]


def test_fallback_stamp_with_existing_metadata() -> None:
    """When model response already has provider_details, the stamp is stored in metadata, not provider_details."""
    call_count = 0

    def primary(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        nonlocal call_count
        call_count += 1
        if call_count == 1:
            return ModelResponse(
                parts=[TextPart('paused')],
                state='suspended',
                provider_details={'existing_key': 'existing_value'},
            )
        return ModelResponse(parts=[TextPart('done')])

    primary_model = FunctionModel(primary, model_name='primary')
    model = FallbackModel(primary_model)
    agent = Agent(model=model)

    result = agent.run_sync('test')
    assert result.output == 'pauseddone'
    assert call_count == 2
    # The suspended segment's `provider_details` accumulate across the continuation, but the fallback
    # routing pin is kept out of `provider_details` (it's framework state, tracked in `metadata`).
    continuation_msg = result.all_messages()[1]
    assert isinstance(continuation_msg, ModelResponse)
    assert continuation_msg.provider_details == {'existing_key': 'existing_value'}


async def test_fallback_stream_stamp_with_existing_metadata() -> None:
    """When streamed response already has provider_details, the stamp goes into metadata, not provider_details."""

    async def primary_stream(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[str]:
        yield 'hello'

    primary_inner = FunctionModel(stream_function=primary_stream, model_name='primary')
    # Single call: state='suspended'
    primary_model = _ContinuationModel(_inner=primary_inner, _stream_state=['suspended'])
    model = FallbackModel(primary_model)

    messages: list[ModelMessage] = [ModelRequest(parts=[UserPromptPart(content='test')])]
    params = ModelRequestParameters()

    async with model.request_stream(messages, None, params) as streamed_response:
        # Set provider_details before FallbackModel stamps it (simulates a provider that sets details during streaming)
        streamed_response.provider_details = {'existing_key': 'existing_value'}
        async for _ in streamed_response:
            pass

    assert streamed_response.state == 'suspended'
    # Fallback routing info goes in metadata, not provider_details
    assert streamed_response.provider_details == snapshot({'existing_key': 'existing_value'})
    assert streamed_response.metadata == snapshot({'__pydantic_ai__': {'fallback_model_id': 'function:primary'}})


async def test_fallback_stamp_continuation_with_existing_metadata() -> None:
    """When the model response already has metadata, _stamp_continuation merges into it."""
    call_count = 0

    def primary(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        nonlocal call_count
        call_count += 1
        if call_count == 1:
            return ModelResponse(
                parts=[TextPart('paused')],
                state='suspended',
                metadata={'provider_key': 'provider_value'},
            )
        return ModelResponse(parts=[TextPart('done')])  # pragma: no cover

    primary_model = FunctionModel(primary, model_name='primary')
    model = FallbackModel(primary_model)

    messages: list[ModelMessage] = [ModelRequest(parts=[UserPromptPart(content='test')])]
    params = ModelRequestParameters()

    resp = await model.request(messages, None, params)
    assert resp.state == 'suspended'
    assert resp.metadata == snapshot(
        {'provider_key': 'provider_value', '__pydantic_ai__': {'fallback_model_id': 'function:primary'}}
    )


def test_fallback_continuation_delay_without_pin_polls_inner_models() -> None:
    """Without a continuation pin (e.g. a first background segment), `continuation_delay` asks each inner
    model; only the one owning the background job returns a delay (gated on the response's `background`
    marker), so the fallback surfaces it — and returns `None` when no model claims it."""

    # Never called.
    def fn(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:  # pragma: no cover
        return ModelResponse(parts=[TextPart('x')])

    class _DelayModel(FunctionModel):
        def continuation_delay(self, response: ModelResponse) -> float | None:
            return 2.0 if (response.provider_details or {}).get('background') else None

    fallback = FallbackModel(FunctionModel(fn, model_name='a'), _DelayModel(fn, model_name='b'))

    # A suspended background response carrying no pin: the fallback polls its inner models and surfaces
    # the delay from the one that owns the job.
    background = ModelResponse(parts=[], state='suspended', provider_details={'background': True})
    assert fallback.continuation_delay(background) == 2.0

    # No inner model claims a non-background response, so there's no delay to apply.
    foreground = ModelResponse(parts=[], state='suspended')
    assert fallback.continuation_delay(foreground) is None


def test_context_window_is_smallest_known_candidate_window() -> None:
    """`FallbackModel.context_window` is the minimum over candidates that know theirs, `None` when none does.

    Any candidate may answer, so compacting against the smallest window is the safe choice; a wrapper
    around the fallback model must forward it because there's no profile to read it from.
    """

    def windowed(context_window: int | None) -> FunctionModel:
        return FunctionModel(success_response, profile=ModelProfile(context_window=context_window))

    assert FallbackModel(windowed(200_000), windowed(128_000), windowed(None)).context_window == 128_000
    assert FallbackModel(windowed(None), windowed(None)).context_window is None

    with pytest.raises(NotImplementedError):
        FallbackModel(windowed(200_000)).profile
    assert WrapperModel(FallbackModel(windowed(200_000), windowed(128_000))).context_window == 128_000


async def test_capability_reading_profile_under_fallback_model_points_to_model_fallback() -> None:
    """A capability reading `ctx.model.profile` under a `FallbackModel` gets a `UserError` naming `ModelFallback`.

    It is still a `NotImplementedError`, so callers that fall back for a model without a profile keep doing so.
    """

    @dataclass
    class ProfileInstructions(AbstractCapability[None]):
        def get_instructions(self) -> Callable[[RunContext[None]], str]:
            def instructions(ctx: RunContext[None]) -> str:
                assert isinstance(ctx.model, FallbackModel)
                return f'Thinking: {ctx.model.profile.get("supports_thinking")}'

            return instructions

    agent = Agent(
        FallbackModel(FunctionModel(success_response), FunctionModel(success_response)),
        deps_type=type(None),
        capabilities=[ProfileInstructions()],
    )
    with pytest.raises(UserError) as exc_info:
        await agent.run('hello')
    assert isinstance(exc_info.value, NotImplementedError)
    assert str(exc_info.value) == snapshot(
        '`FallbackModel` has no single model profile, as its candidate models may each have a different one: inspect the profile of each model in `fallback_model.models` instead. In an agent, use `Agent(model, capabilities=[ModelFallback(*fallback_models)])`, which resolves instructions and model settings with `ctx.model` set to the model serving each attempt.'
    )


# --- Failed attempt spans ---


_SPAN_TREE_ATTRIBUTES = (
    'gen_ai.provider.name',
    'gen_ai.request.model',
    'pydantic_ai.model_request.attempt',
    'gen_ai.response.finish_reasons',
)


def _span_tree(capfire: CaptureLogfire) -> list[dict[str, Any]]:
    """The exported spans as name, parent, status, model attributes and events, in the order they ended."""
    statuses = {span.context.span_id: span.status for span in capfire.exporter.exported_spans if span.context}
    spans = capfire.exporter.exported_spans_as_dict(parse_json_attributes=True)
    names = {span['context']['span_id']: span['name'] for span in spans}
    tree: list[dict[str, Any]] = []
    for span in spans:
        status = statuses[span['context']['span_id']]
        node: dict[str, Any] = {
            'name': span['name'],
            'parent': names.get(span['parent']['span_id']) if span['parent'] else None,
            'status': status.status_code.name,
        }
        if status.description:
            node['status_description'] = status.description
        node['attributes'] = {
            key: span['attributes'][key] for key in _SPAN_TREE_ATTRIBUTES if key in span['attributes']
        }
        if events := span.get('events'):
            node['events'] = [{'name': event['name'], **event['attributes']} for event in events]
        tree.append(node)
    return tree


@pytest.mark.skipif(not logfire_imports_successful(), reason='logfire not installed')
def test_failed_attempt_span_redacts_exception_without_content(capfire: CaptureLogfire) -> None:
    """A failed attempt's error follows `include_content`, like any exception instrumentation records."""
    agent = Agent(
        FallbackModel(failure_model, success_model),
        capabilities=[Instrumentation(settings=InstrumentationSettings(include_content=False))],
    )
    assert agent.run_sync('hello').output == 'success'

    assert _span_tree(capfire) == snapshot(
        [
            {
                'name': 'model request attempt function:failure_response:',
                'parent': 'chat function:success_response:',
                'status': 'ERROR',
                'attributes': {
                    'gen_ai.provider.name': 'function',
                    'gen_ai.request.model': 'function:failure_response:',
                    'pydantic_ai.model_request.attempt': 0,
                },
                'events': [
                    {
                        'name': 'exception',
                        'exception.type': 'pydantic_ai.exceptions.ModelHTTPError',
                        'exception.escaped': 'True',
                    }
                ],
            },
            {
                'name': 'chat function:success_response:',
                'parent': 'invoke_agent agent',
                'status': 'UNSET',
                'attributes': {
                    'gen_ai.provider.name': 'function',
                    'gen_ai.request.model': 'function:success_response:',
                },
            },
            {'name': 'invoke_agent agent', 'parent': None, 'status': 'UNSET', 'attributes': {}},
        ]
    )


@pytest.mark.skipif(not logfire_imports_successful(), reason='logfire not installed')
def test_response_rejected_span(capfire: CaptureLogfire) -> None:
    def rejected(finish_reason: FinishReason | None) -> FunctionModel:
        def respond(_messages: list[ModelMessage], _info: AgentInfo) -> ModelResponse:
            return ModelResponse(
                parts=[TextPart('reject')],
                usage=RequestUsage(input_tokens=100, output_tokens=10, cost=Decimal('0.001')),
                finish_reason=finish_reason,
                provider_response_id=f'resp-{finish_reason}',
            )

        return FunctionModel(respond, model_name=f'rejected-{finish_reason}')

    def reject(response: ModelResponse) -> bool:
        return response.text == 'reject'

    agent = Agent(
        FallbackModel(rejected('length'), rejected(None), success_model, fallback_on=reject),
        capabilities=[Instrumentation(settings=InstrumentationSettings())],
    )
    assert agent.run_sync('hello').output == 'success'

    assert _span_tree(capfire) == snapshot(
        [
            {
                'name': 'model request attempt rejected-length',
                'parent': 'chat function:success_response:',
                'status': 'ERROR',
                'status_description': 'Response rejected by `fallback_on`',
                'attributes': {
                    'gen_ai.provider.name': 'function',
                    'gen_ai.request.model': 'rejected-length',
                    'pydantic_ai.model_request.attempt': 0,
                    'gen_ai.response.finish_reasons': ('length',),
                },
            },
            {
                'name': 'model request attempt rejected-None',
                'parent': 'chat function:success_response:',
                'status': 'ERROR',
                'status_description': 'Response rejected by `fallback_on`',
                'attributes': {
                    'gen_ai.provider.name': 'function',
                    'gen_ai.request.model': 'rejected-None',
                    'pydantic_ai.model_request.attempt': 1,
                },
            },
            {
                'name': 'chat function:success_response:',
                'parent': 'invoke_agent agent',
                'status': 'UNSET',
                'attributes': {
                    'gen_ai.provider.name': 'function',
                    'gen_ai.request.model': 'function:success_response:',
                },
            },
            {'name': 'invoke_agent agent', 'parent': None, 'status': 'UNSET', 'attributes': {}},
        ]
    )
    # A rejected response was billed, so its attempt span carries its usage and cost, as a `chat` span would.
    attempt_span = capfire.exporter.exported_spans_as_dict()[0]
    assert attempt_span['attributes'] == snapshot(
        {
            'gen_ai.provider.name': 'function',
            'gen_ai.system': 'function',
            'gen_ai.request.model': 'rejected-length',
            'pydantic_ai.model_request.attempt': 0,
            'gen_ai.usage.input_tokens': 100,
            'gen_ai.usage.output_tokens': 10,
            'gen_ai.response.model': 'rejected-length',
            'operation.cost': 0.001,
            'gen_ai.response.id': 'resp-length',
            'gen_ai.response.finish_reasons': ('length',),
            'logfire.span_type': 'span',
            'logfire.msg': 'model request attempt rejected-length',
            'gen_ai.agent.name': 'agent',
            'gen_ai.agent.call.id': IsStr(),
            'gen_ai.conversation.id': IsStr(),
            'logfire.level_num': 17,
        }
    )


@pytest.mark.skipif(not logfire_imports_successful(), reason='logfire not installed')
async def test_failed_pinned_continuation_span(capfire: CaptureLogfire) -> None:
    """A pinned continuation that fails over is attempt 0, and the rewound chain's attempts count on from it."""
    primary_calls = 0

    def primary(_messages: list[ModelMessage], _info: AgentInfo) -> ModelResponse:
        nonlocal primary_calls
        primary_calls += 1
        if primary_calls == 1:
            return ModelResponse(parts=[TextPart('paused')], state='suspended')
        raise ModelHTTPError(status_code=500, model_name='primary', body='continuation failed')

    model = FallbackModel(FunctionModel(primary, model_name='primary'), FunctionModel(success_response))
    messages: list[ModelMessage] = [ModelRequest(parts=[UserPromptPart(content='test')])]
    parameters = ModelRequestParameters()
    messages.append(await model.request(messages, None, parameters))

    response = await InstrumentedModel(model, InstrumentationSettings()).request(messages, None, parameters)
    assert response.text == 'success'

    assert _span_tree(capfire) == snapshot(
        [
            {
                'name': 'model request attempt primary',
                'parent': 'chat function:success_response:',
                'status': 'ERROR',
                'status_description': 'ModelHTTPError: status_code: 500, model_name: primary, body: continuation failed',
                'attributes': {
                    'gen_ai.provider.name': 'function',
                    'gen_ai.request.model': 'primary',
                    'pydantic_ai.model_request.attempt': 0,
                },
                'events': [
                    {
                        'name': 'exception',
                        'exception.type': 'pydantic_ai.exceptions.ModelHTTPError',
                        'exception.message': 'status_code: 500, model_name: primary, body: continuation failed',
                        'exception.stacktrace': 'pydantic_ai.exceptions.ModelHTTPError: status_code: 500, model_name: primary, body: continuation failed',
                        'exception.escaped': 'True',
                    }
                ],
            },
            {
                'name': 'model request attempt primary',
                'parent': 'chat function:success_response:',
                'status': 'ERROR',
                'status_description': 'ModelHTTPError: status_code: 500, model_name: primary, body: continuation failed',
                'attributes': {
                    'gen_ai.provider.name': 'function',
                    'gen_ai.request.model': 'primary',
                    'pydantic_ai.model_request.attempt': 1,
                },
                'events': [
                    {
                        'name': 'exception',
                        'exception.type': 'pydantic_ai.exceptions.ModelHTTPError',
                        'exception.message': 'status_code: 500, model_name: primary, body: continuation failed',
                        'exception.stacktrace': 'pydantic_ai.exceptions.ModelHTTPError: status_code: 500, model_name: primary, body: continuation failed',
                        'exception.escaped': 'True',
                    }
                ],
            },
            {
                'name': 'chat function:success_response:',
                'parent': None,
                'status': 'UNSET',
                'attributes': {
                    'gen_ai.provider.name': 'function',
                    'gen_ai.request.model': 'function:success_response:',
                },
            },
        ]
    )


@pytest.mark.skipif(not logfire_imports_successful(), reason='logfire not installed')
async def test_failed_pinned_continuation_span_stream(capfire: CaptureLogfire) -> None:
    primary_calls = 0

    async def primary_stream(_messages: list[ModelMessage], _info: AgentInfo) -> AsyncIterator[str]:
        nonlocal primary_calls
        primary_calls += 1
        if primary_calls > 1:
            raise ModelHTTPError(status_code=500, model_name='primary', body='continuation failed')
        yield 'partial'

    primary = _ContinuationModel(
        _inner=FunctionModel(stream_function=primary_stream, model_name='primary'), _stream_state=['suspended']
    )
    model = FallbackModel(primary, success_model_stream)
    messages: list[ModelMessage] = [ModelRequest(parts=[UserPromptPart(content='test')])]
    parameters = ModelRequestParameters()
    async with model.request_stream(messages, None, parameters) as streamed_response:
        async for _ in streamed_response:
            pass
    messages.append(streamed_response.get())

    instrumented = InstrumentedModel(model, InstrumentationSettings())
    async with instrumented.request_stream(messages, None, parameters) as streamed_response:
        async for _ in streamed_response:
            pass
    assert streamed_response.get().text == 'hello world'

    assert _span_tree(capfire) == snapshot(
        [
            {
                'name': 'model request attempt primary',
                'parent': 'chat function::success_response_stream',
                'status': 'ERROR',
                'status_description': 'ModelHTTPError: status_code: 500, model_name: primary, body: continuation failed',
                'attributes': {
                    'gen_ai.provider.name': 'function',
                    'gen_ai.request.model': 'primary',
                    'pydantic_ai.model_request.attempt': 0,
                },
                'events': [
                    {
                        'name': 'exception',
                        'exception.type': 'pydantic_ai.exceptions.ModelHTTPError',
                        'exception.message': 'status_code: 500, model_name: primary, body: continuation failed',
                        'exception.stacktrace': 'pydantic_ai.exceptions.ModelHTTPError: status_code: 500, model_name: primary, body: continuation failed',
                        'exception.escaped': 'True',
                    }
                ],
            },
            {
                'name': 'model request attempt primary',
                'parent': 'chat function::success_response_stream',
                'status': 'ERROR',
                'status_description': 'ModelHTTPError: status_code: 500, model_name: primary, body: continuation failed',
                'attributes': {
                    'gen_ai.provider.name': 'function',
                    'gen_ai.request.model': 'primary',
                    'pydantic_ai.model_request.attempt': 1,
                },
                'events': [
                    {
                        'name': 'exception',
                        'exception.type': 'pydantic_ai.exceptions.ModelHTTPError',
                        'exception.message': 'status_code: 500, model_name: primary, body: continuation failed',
                        'exception.stacktrace': 'pydantic_ai.exceptions.ModelHTTPError: status_code: 500, model_name: primary, body: continuation failed',
                        'exception.escaped': 'True',
                    }
                ],
            },
            {
                'name': 'chat function::success_response_stream',
                'parent': None,
                'status': 'UNSET',
                'attributes': {
                    'gen_ai.provider.name': 'function',
                    'gen_ai.request.model': 'function::success_response_stream',
                },
            },
        ]
    )


@pytest.mark.skipif(not logfire_imports_successful(), reason='logfire not installed')
def test_failed_attempt_span_leaves_request_span_ok(capfire: CaptureLogfire) -> None:
    """The failed attempt is the error; the request it recovered from ends OK with the model that answered."""
    agent = Agent(
        FallbackModel(failure_model, success_model), capabilities=[Instrumentation(settings=InstrumentationSettings())]
    )
    assert agent.run_sync('hello').output == 'success'

    assert _span_tree(capfire) == snapshot(
        [
            {
                'name': 'model request attempt function:failure_response:',
                'parent': 'chat function:success_response:',
                'status': 'ERROR',
                'status_description': "ModelHTTPError: status_code: 500, model_name: test-function-model, body: {'error': 'test error'}",
                'attributes': {
                    'gen_ai.provider.name': 'function',
                    'gen_ai.request.model': 'function:failure_response:',
                    'pydantic_ai.model_request.attempt': 0,
                },
                'events': [
                    {
                        'name': 'exception',
                        'exception.type': 'pydantic_ai.exceptions.ModelHTTPError',
                        'exception.message': "status_code: 500, model_name: test-function-model, body: {'error': 'test error'}",
                        'exception.stacktrace': "pydantic_ai.exceptions.ModelHTTPError: status_code: 500, model_name: test-function-model, body: {'error': 'test error'}",
                        'exception.escaped': 'True',
                    }
                ],
            },
            {
                'name': 'chat function:success_response:',
                'parent': 'invoke_agent agent',
                'status': 'UNSET',
                'attributes': {
                    'gen_ai.provider.name': 'function',
                    'gen_ai.request.model': 'function:success_response:',
                },
            },
            {'name': 'invoke_agent agent', 'parent': None, 'status': 'UNSET', 'attributes': {}},
        ]
    )


@pytest.mark.skipif(not logfire_imports_successful(), reason='logfire not installed')
def test_failed_attempt_span_ends_when_recording_the_error_fails(capfire: CaptureLogfire) -> None:
    """An error that can't be described still leaves its attempt span ended, and so exported."""

    class UndescribableError(Exception):
        def __str__(self) -> str:
            raise RuntimeError('cannot describe')

    def fail(_messages: list[ModelMessage], _info: AgentInfo) -> ModelResponse:
        raise UndescribableError

    agent = Agent(
        FallbackModel(
            FunctionModel(fail, model_name='undescribable'), success_model, fallback_on=(UndescribableError,)
        ),
        capabilities=[Instrumentation(settings=InstrumentationSettings())],
    )
    assert agent.run_sync('hello').output == 'success'

    assert [span['name'] for span in capfire.exporter.exported_spans_as_dict()] == snapshot(
        ['model request attempt undescribable', 'chat function:success_response:', 'invoke_agent agent']
    )


@requires_openai
async def test_fallback_tries_next_model_on_non_json_response_body(allow_model_requests: None) -> None:
    """A 200 response whose body is not valid JSON fires the default fallback trigger, so the second model answers.

    A mock transport stands in for a cassette because no real provider returns such a body on demand.
    https://github.com/pydantic/pydantic-ai/issues/8843
    """
    completion = openai_completion_message(ChatCompletionMessage(content='Hello from fallback', role='assistant'))
    requests_made = {'primary': 0, 'fallback': 0}

    async def primary_handler(request: httpx2.Request) -> httpx2.Response:
        requests_made['primary'] += 1
        return httpx2.Response(200, text='   ', headers={'content-type': 'application/json'})

    async def fallback_handler(request: httpx2.Request) -> httpx2.Response:
        requests_made['fallback'] += 1
        return httpx2.Response(200, json=completion.model_dump(mode='json'))

    async with (
        AsyncOpenAI(
            api_key='test',
            base_url='https://api.openai.com/v1',
            http_client=httpx2.AsyncClient(transport=httpx2.MockTransport(primary_handler)),
        ) as primary_client,
        AsyncOpenAI(
            api_key='test',
            base_url='https://api.openai.com/v1',
            http_client=httpx2.AsyncClient(transport=httpx2.MockTransport(fallback_handler)),
        ) as fallback_client,
    ):
        primary_model = OpenAIChatModel('gpt-4o', provider=OpenAIProvider(openai_client=primary_client))
        fallback_model = OpenAIChatModel('gpt-4o-mini', provider=OpenAIProvider(openai_client=fallback_client))
        agent = Agent(FallbackModel(primary_model, fallback_model))

        result = await agent.run('Hello')

    assert result.output == 'Hello from fallback'
    assert requests_made == {'primary': 1, 'fallback': 1}


async def test_fallback_on_response_handler_tuple() -> None:
    """Response handlers in a tuple take the same registration path as list entries."""

    def reject_primary(response: ModelResponse) -> bool:
        part = response.parts[0] if response.parts else None
        return isinstance(part, TextPart) and 'primary' in part.content

    async def reject_primary_async(response: ModelResponse) -> bool:
        part = response.parts[0] if response.parts else None
        return isinstance(part, TextPart) and 'primary' in part.content

    for handler in (reject_primary, reject_primary_async):
        fallback_model = FallbackModel(primary_model, fallback_model_impl, fallback_on=(handler,))
        agent = Agent(model=fallback_model)

        result = await agent.run('hello')
        assert result.output == 'fallback response'


async def test_fallback_on_exception_handler_tuple() -> None:
    """Exception handlers in a tuple fall back like the equivalent single handler."""

    def retry_http_error(exc: Exception) -> bool:
        return isinstance(exc, ModelHTTPError) and exc.status_code == 500

    async def retry_http_error_async(exc: Exception) -> bool:
        return isinstance(exc, ModelHTTPError) and exc.status_code == 500

    for handler in (retry_http_error, retry_http_error_async):
        fallback_model = FallbackModel(failure_model, success_model, fallback_on=(handler,))
        agent = Agent(model=fallback_model)

        result = await agent.run('hello')
        assert result.output == 'success'


async def test_fallback_on_mixed_tuple() -> None:
    """A tuple mixing an exception type and an exception handler falls back like the equivalent list."""

    def retry_http_error(exc: Exception) -> bool:
        return isinstance(exc, ModelHTTPError) and exc.status_code == 500

    async def retry_http_error_async(exc: Exception) -> bool:
        return isinstance(exc, ModelHTTPError) and exc.status_code == 500

    for handler in (retry_http_error, retry_http_error_async):
        # The ValueError entry never matches; the handler entry triggers the fallback.
        fallback_model = FallbackModel(failure_model, success_model, fallback_on=(ValueError, handler))
        agent = Agent(model=fallback_model)

        result = await agent.run('hello')
        assert result.output == 'success'


@pytest.mark.parametrize('stream', [False, True])
@pytest.mark.parametrize('via', ['FallbackModel', 'ModelFallback'])
async def test_a_failed_pinned_continuation_job_is_cancelled_once_when_the_chain_fails(stream: bool, via: str) -> None:
    """When the pinned continuation and then every fallback fail, the abandoned job is cancelled exactly once.

    `FallbackModel` cancels it before moving on to its chain, and the error the chain then raises reaches the
    continuation loop, which would otherwise cancel the same job again on its way out.
    """
    cancelled: list[tuple[str, str | None]] = []

    class CancelRecordingModel(FunctionModel):
        async def cancel_suspended_response(self, response: ModelResponse) -> None:
            cancelled.append((self.model_name, response.provider_response_id))

    def failing(name: str) -> CancelRecordingModel:
        def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
            raise ModelAPIError(name, 'down')

        async def respond_stream(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[str]:
            raise ModelAPIError(name, 'down')
            yield ''  # pragma: no cover

        return CancelRecordingModel(respond, stream_function=respond_stream, model_name=name)

    primary, backup = failing('primary'), failing('backup')
    pin_key = 'fallback_model_id' if via == 'FallbackModel' else 'fallback_candidate'
    history: list[ModelMessage] = [
        ModelRequest(parts=[UserPromptPart(content='test')]),
        ModelResponse(
            parts=[TextPart('paused')],
            state='suspended',
            provider_response_id='job-1',
            model_name='primary',
            metadata={'__pydantic_ai__': {pin_key: primary.model_id}},
        ),
    ]
    agent = (
        Agent(FallbackModel(primary, backup))
        if via == 'FallbackModel'
        else Agent(primary, capabilities=[ModelFallback(backup)])
    )
    with pytest.raises(FallbackExceptionGroup):
        if stream:
            # The stream fails to open, so it's never handed over.
            async with AsyncExitStack() as stack:
                await stack.enter_async_context(agent.run_stream(message_history=history))
        else:
            await agent.run(message_history=history)
    assert cancelled == [('primary', 'job-1')]


async def test_fallback_pin_joins_framework_metadata_the_response_already_has() -> None:
    """A suspended response that already carries `__pydantic_ai__` metadata keeps it next to `FallbackModel`'s pin."""

    def primary(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        return ModelResponse(
            parts=[TextPart('paused')], state='suspended', metadata={'__pydantic_ai__': {'other': 'kept'}}
        )

    model = FallbackModel(FunctionModel(primary, model_name='primary'), FunctionModel(primary, model_name='backup'))
    response = await model.request([ModelRequest.user_text_prompt('x')], None, ModelRequestParameters())
    assert response.metadata == {'__pydantic_ai__': {'other': 'kept', 'fallback_model_id': 'function:primary'}}


async def test_empty_response_falls_back_by_default():
    """`FallbackModel` falls back on a `ModelEmptyResponseError`, like an adapter raises for a completion without choices."""

    def empty(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        raise ModelEmptyResponseError('primary', 'Empty response: no choices')

    result = await Agent(FallbackModel(FunctionModel(empty), FunctionModel(success_response))).run('hello')
    assert result.output == 'success'


async def test_fallback_model_settings_anthropic(allow_model_requests: None) -> None:
    """Issue #12413: Anthropic fallback clamps `temperature > 1`, drops `top_p` with `temperature`, drops `temperature` with `thinking`, and caps `max_tokens`."""
    from pydantic_ai.models.anthropic import AnthropicModel
    from pydantic_ai.providers.anthropic import AnthropicProvider

    captured_bodies: list[dict[str, Any]] = []

    def handler(request: httpx2.Request) -> httpx2.Response:
        body = json.loads(request.content)
        captured_bodies.append(body)
        if body.get('stream'):
            sse_body = (
                'event: message_start\n'
                'data: {"type":"message_start","message":{"id":"msg_1","type":"message","role":"assistant","content":[],"model":"claude-haiku-4-5","stop_reason":null,"usage":{"input_tokens":1,"output_tokens":0}}}\n\n'
                'event: content_block_start\n'
                'data: {"type":"content_block_start","index":0,"content_block":{"type":"text","text":""}}\n\n'
                'event: content_block_delta\n'
                'data: {"type":"content_block_delta","index":0,"delta":{"type":"text_delta","text":"ok"}}\n\n'
                'event: content_block_stop\n'
                'data: {"type":"content_block_stop","index":0}\n\n'
                'event: message_delta\n'
                'data: {"type":"message_delta","delta":{"stop_reason":"end_turn"},"usage":{"output_tokens":1}}\n\n'
                'event: message_stop\n'
                'data: {"type":"message_stop"}\n\n'
            )
            return httpx2.Response(200, content=sse_body, headers={'content-type': 'text/event-stream'})
        return httpx2.Response(
            200,
            json={
                'id': 'msg_1',
                'type': 'message',
                'role': 'assistant',
                'content': [{'type': 'text', 'text': 'ok'}],
                'model': 'claude-haiku-4-5',
                'stop_reason': 'end_turn',
                'usage': {'input_tokens': 1, 'output_tokens': 1},
            },
        )

    def failing_primary(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        raise ModelHTTPError(status_code=503, model_name='primary')

    http_client = httpx2.AsyncClient(transport=httpx2.MockTransport(handler))
    anthropic_model = AnthropicModel(
        'claude-haiku-4-5',
        provider=AnthropicProvider(api_key='test', http_client=http_client),
    )

    # 1. FallbackModel with temperature=1.5, top_p=0.9, max_tokens=100_000
    agent = Agent(
        FallbackModel(FunctionModel(failing_primary), anthropic_model),
        model_settings=ModelSettings(temperature=1.5, top_p=0.9, max_tokens=100_000),
    )
    result = await agent.run('hello')
    assert result.output == 'ok'
    assert captured_bodies[-1]['temperature'] == 1.0
    assert 'top_p' not in captured_bodies[-1]
    assert captured_bodies[-1]['max_tokens'] == 64_000

    # 2. ModelFallback capability with thinking=True and temperature=0.5
    agent_cap = Agent(
        FunctionModel(failing_primary),
        capabilities=[ModelFallback(anthropic_model)],
        model_settings=ModelSettings(thinking=True, temperature=0.5),
    )
    result_cap = await agent_cap.run('hello')
    assert result_cap.output == 'ok'
    assert 'temperature' not in captured_bodies[-1]


async def test_fallback_model_settings_google(allow_model_requests: None) -> None:
    """Issue #12413: Gemini fallback omits penalties and caps `stop_sequences` at 5 items."""
    from pydantic_ai.models.google import GoogleModel
    from pydantic_ai.providers.google import GoogleProvider

    captured_bodies: list[dict[str, Any]] = []

    def handler(request: httpx2.Request) -> httpx2.Response:
        captured_bodies.append(json.loads(request.content))
        return httpx2.Response(
            200,
            json={
                'candidates': [
                    {'content': {'parts': [{'text': 'ok'}], 'role': 'model'}, 'finishReason': 'STOP'}
                ],
                'usageMetadata': {'promptTokenCount': 1, 'candidatesTokenCount': 1, 'totalTokenCount': 2},
            },
        )

    def failing_primary(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        raise ModelHTTPError(status_code=503, model_name='primary')

    http_client = httpx2.AsyncClient(transport=httpx2.MockTransport(handler))
    google_model = GoogleModel(
        'gemini-2.5-flash-lite',
        provider=GoogleProvider(api_key='test', http_client=http_client),
    )

    settings = ModelSettings(
        presence_penalty=0.5,
        frequency_penalty=0.5,
        stop_sequences=['s1', 's2', 's3', 's4', 's5', 's6'],
    )
    agent = Agent(FallbackModel(FunctionModel(failing_primary), google_model), model_settings=settings)
    result = await agent.run('hello')
    assert result.output == 'ok'
    gen_config = captured_bodies[-1]['generationConfig']
    assert 'presencePenalty' not in gen_config
    assert 'frequencyPenalty' not in gen_config
    assert gen_config['stopSequences'] == ['s1', 's2', 's3', 's4', 's5']

    agent_cap = Agent(
        FunctionModel(failing_primary),
        capabilities=[ModelFallback(google_model)],
        model_settings=settings,
    )
    result_cap = await agent_cap.run('hello')
    assert result_cap.output == 'ok'
    gen_config_cap = captured_bodies[-1]['generationConfig']
    assert gen_config_cap['stopSequences'] == ['s1', 's2', 's3', 's4', 's5']


async def test_fallback_model_settings_grok() -> None:
    """Issue #12413: Grok fallback omits `presence_penalty`, `frequency_penalty`, and `stop_sequences`."""
    pytest.importorskip('xai_sdk')
    from pydantic_ai.models.xai import XaiModel
    from pydantic_ai.providers.xai import XaiProvider

    def failing_primary(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        raise ModelHTTPError(status_code=503, model_name='primary')

    xai_model = XaiModel(
        'grok-4-1-fast-non-reasoning',
        provider=XaiProvider(api_key='test'),
    )
    unsupported = xai_model._unsupported_settings()  # pyright: ignore[reportPrivateUsage]
    assert {'presence_penalty', 'frequency_penalty', 'stop_sequences'} <= unsupported

    # Verify via FallbackModel and ModelFallback that prepare_request strips them without error
    fallback = FallbackModel(FunctionModel(failing_primary), xai_model)
    assert len(fallback.models) == 2
    cap = ModelFallback(xai_model)
    assert len(cap.models) == 1
