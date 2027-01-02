from __future__ import annotations as _annotations

import io
import json
import os
from collections.abc import Callable, Generator, Iterator, Mapping
from contextlib import contextmanager
from dataclasses import dataclass, replace
from datetime import UTC, date, datetime, timedelta
from decimal import Decimal
from itertools import count
from threading import Barrier, Lock
from time import sleep
from types import SimpleNamespace
from typing import Any, Literal, cast

import anyio
import anyio.from_thread
import anyio.to_thread
import pytest
from _pytest.mark import ParameterSet
from pydantic import BaseModel, ConfigDict, Field, JsonValue, field_validator
from pytest_mock import MockerFixture
from typing_extensions import TypedDict

from pydantic_ai import (
    BinaryContent,
    CachePoint,
    Citation,
    ContentCitationAnchor,
    DocumentCitationSource,
    DocumentUrl,
    FinalResultEvent,
    FunctionToolCallEvent,
    FunctionToolResultEvent,
    ImageUrl,
    ModelMessage,
    ModelRequest,
    ModelRequestAttempt,
    ModelResponse,
    ModelSettingsDeltaPart,
    NativeToolCallPart,
    NativeToolReturnPart,
    OutputToolCallEvent,
    OutputToolResultEvent,
    PartDeltaEvent,
    PartEndEvent,
    PartStartEvent,
    RequestUsage,
    RetryFeedbackPart,
    RetryInfo,
    RunContext,
    SpeechPart,
    SystemPromptPart,
    TextContent,
    TextPart,
    TextPartDelta,
    ThinkingPart,
    ThinkingPartDelta,
    ToolCallPart,
    ToolCallPartDelta,
    ToolReturnPart,
    UnsupportedSettingWarning,
    UserPromptPart,
    VideoUrl,
    WebCitationSource,
)
from pydantic_ai._framing import lookalike_note_announcement
from pydantic_ai._json_schema import InlinedSchemaTooLargeError, InlinedValues
from pydantic_ai.agent import Agent
from pydantic_ai.capabilities import AbstractCapability, NativeTool
from pydantic_ai.direct import model_request
from pydantic_ai.exceptions import (
    ModelAPIError,
    ModelConnectionError,
    ModelFeatureUnsupportedError,
    ModelHTTPError,
    ModelRequestRejectedError,
    ModelRetry,
    ModelTimeoutError,
    UsageLimitExceeded,
    UserError,
)
from pydantic_ai.messages import (
    AgentStreamEvent,
    ToolAvailabilityDeltaPart,
    UploadedFile,
    UserContent,
)
from pydantic_ai.models import Model, ModelRequestParameters
from pydantic_ai.models.fallback import FallbackModel
from pydantic_ai.models.test import TestModel
from pydantic_ai.native_tools import CodeExecutionTool
from pydantic_ai.output import NativeOutput, OutputObjectDefinition, ToolOutput
from pydantic_ai.profiles import DEFAULT_PROFILE
from pydantic_ai.providers import Provider
from pydantic_ai.providers.gateway import gateway_provider
from pydantic_ai.run import AgentRunResult, AgentRunResultEvent
from pydantic_ai.settings import ModelSettings, ThinkingLevel
from pydantic_ai.tools import Tool, ToolDefinition
from pydantic_ai.usage import RunUsage, UsageLimits

from .._inline_snapshot import snapshot
from ..cassette_utils import request_json, single_request_body
from ..conftest import IsDatetime, IsInstance, IsNow, IsStr, TestEnv, legacy_retry_prompt_part, try_import
from .conftest import capture_bedrock_request_bodies, stream_bedrock_converse_mock

with try_import() as imports_successful:
    from botocore.awsrequest import AWSPreparedRequest, AWSResponse, HTTPHeaders
    from botocore.client import BaseClient
    from botocore.credentials import RefreshableCredentials
    from botocore.eventstream import ParserError as EventStreamParserError
    from botocore.exceptions import (
        BotoCoreError,
        ClientError,
        CredentialRetrievalError,
        EndpointConnectionError,
        EventStreamError,
        MetadataRetrievalError,
        NoCredentialsError,
        ParamValidationError,
        PartialCredentialsError,
        ReadTimeoutError,
        SSOTokenLoadError,
        TokenRetrievalError,
        UnauthorizedSSOTokenError,
    )
    from botocore.hooks import HierarchicalEmitter
    from botocore.session import Session as BotocoreSession
    from cassetter import Cassette
    from mypy_boto3_bedrock_runtime import BedrockRuntimeClient
    from mypy_boto3_bedrock_runtime.type_defs import MessageUnionTypeDef, SystemContentBlockTypeDef, ToolTypeDef
    from openai import OpenAIError
    from urllib3 import HTTPConnectionPool, HTTPResponse
    from urllib3.exceptions import ProtocolError as Urllib3ProtocolError, ReadTimeoutError as Urllib3ReadTimeoutError

    from pydantic_ai.models.bedrock import (
        BedrockConverseModel,
        BedrockModelName,
        BedrockModelSettings,
        _support_tool_forcing,  # pyright: ignore[reportPrivateUsage]
    )
    from pydantic_ai.models.bedrock_mantle import BedrockMantleChatModel, BedrockMantleResponsesModel
    from pydantic_ai.models.openai import OpenAIResponsesModel, OpenAIResponsesModelSettings
    from pydantic_ai.providers.bedrock import BedrockModelProfile, BedrockProvider
    from pydantic_ai.providers.bedrock_mantle import BedrockMantleProvider
    from pydantic_ai.providers.openai import OpenAIProvider

with try_import() as anthropic_imports_successful:
    from anthropic import AsyncAnthropicBedrock, AsyncAnthropicBedrockMantle

    from pydantic_ai.models.anthropic import AnthropicModel
    from pydantic_ai.providers.anthropic import AnthropicProvider

pytestmark = [
    pytest.mark.skipif(not imports_successful(), reason='bedrock not installed'),
    pytest.mark.vcr,
]


class _StubBedrockClient:
    """Minimal Bedrock client that always raises the provided error."""

    def __init__(self, error: ClientError | BotoCoreError):
        self._error = error
        self.meta = SimpleNamespace(endpoint_url='https://bedrock.stub', events=HierarchicalEmitter())

    def converse(self, **_: Any) -> None:
        raise self._error

    def converse_stream(self, **_: Any) -> None:
        raise self._error

    def count_tokens(self, **_: Any) -> None:
        raise self._error


class _StubBedrockProvider(Provider[Any]):
    """Provider implementation backed by the stub client."""

    def __init__(self, client: _StubBedrockClient):
        self._client = client

    @property
    def name(self) -> str:
        return 'bedrock-stub'

    @property
    def base_url(self) -> str:
        return 'https://bedrock.stub'

    @property
    def client(self) -> _StubBedrockClient:
        return self._client

    @staticmethod
    def model_profile(model_name: str):
        return DEFAULT_PROFILE


async def test_bedrock_client_property_delegates_to_provider(bedrock_provider: BedrockProvider):
    model = BedrockConverseModel('us.amazon.nova-micro-v1:0', provider=bedrock_provider)
    assert model.client is bedrock_provider.client


async def test_bedrock_client_property_can_be_reassigned(bedrock_provider: BedrockProvider):
    model = BedrockConverseModel('us.amazon.nova-micro-v1:0', provider=bedrock_provider)
    assert model.client is bedrock_provider.client

    new_client = cast(Any, SimpleNamespace(meta=SimpleNamespace(endpoint_url='https://bedrock-runtime.example.com')))
    model.client = new_client
    assert model.client is new_client
    assert model.base_url == 'https://bedrock-runtime.example.com'


async def test_bedrock_model_blocks_requests_when_disabled():
    model = _bedrock_model_with_error(ClientError({'Error': {'Code': 'TestError'}}, 'Converse'))
    messages: list[ModelMessage] = [ModelRequest.user_text_prompt('hello')]
    model_request_parameters = ModelRequestParameters()

    with pytest.raises(RuntimeError, match='Model requests are not allowed'):
        await model.request(messages, None, model_request_parameters)

    with pytest.raises(RuntimeError, match='Model requests are not allowed'):
        async with model.request_stream(messages, None, model_request_parameters):
            pass

    with pytest.raises(RuntimeError, match='Model requests are not allowed'):
        await model.count_tokens(messages, None, model_request_parameters)


def _bedrock_model_with_error(error: ClientError | BotoCoreError) -> BedrockConverseModel:
    """Instantiate a BedrockConverseModel wired to always raise the given error."""
    return BedrockConverseModel(
        'us.amazon.nova-micro-v1:0',
        provider=_StubBedrockProvider(_StubBedrockClient(error)),
    )


async def test_bedrock_model(allow_model_requests: None, bedrock_provider: BedrockProvider):
    model = BedrockConverseModel('us.amazon.nova-micro-v1:0', provider=bedrock_provider)
    assert model.base_url == 'https://bedrock-runtime.us-east-1.amazonaws.com'
    agent = Agent(model=model, system_prompt='You are a chatbot.')

    result = await agent.run('Hello!')
    assert result.output == snapshot(
        "Hello! How can I assist you today? Whether you have questions, need information, or just want to chat, I'm here to help."
    )
    assert result.usage == snapshot(RunUsage(requests=1, input_tokens=7, output_tokens=30, cost=Decimal('0.000004445')))
    assert result.all_messages() == snapshot(
        [
            ModelRequest(
                parts=[
                    SystemPromptPart(
                        content='You are a chatbot.',
                        timestamp=IsDatetime(),
                    ),
                    UserPromptPart(
                        content='Hello!',
                        timestamp=IsDatetime(),
                    ),
                ],
                timestamp=IsDatetime(),
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
            ModelResponse(
                parts=[
                    TextPart(
                        content="Hello! How can I assist you today? Whether you have questions, need information, or just want to chat, I'm here to help."
                    )
                ],
                usage=RequestUsage(input_tokens=7, output_tokens=30, cost=Decimal('0.000004445')),
                model_name='us.amazon.nova-micro-v1:0',
                model_id='bedrock:us.amazon.nova-micro-v1:0',
                timestamp=IsDatetime(),
                provider_name='bedrock',
                provider_url='https://bedrock-runtime.us-east-1.amazonaws.com',
                provider_details={'finish_reason': 'end_turn'},
                finish_reason='stop',
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
        ]
    )


@pytest.mark.parametrize(
    'model_name',
    [
        'us.openai.gpt-5.6-sol',
        'us.openai.gpt-5.6-luna',
        'us.openai.gpt-5.6-terra',
        'global.openai.gpt-6-sol',
        'global.openai.gpt-6-luna',
        'global.openai.gpt-6-astra',
        'global.openai.gpt-6.3-astra',
    ],
)
@pytest.mark.vcr(additional_matchers=['body'])
async def test_bedrock_openai_converse(
    allow_model_requests: None,
    bedrock_provider: BedrockProvider,
    model_name: str,
):
    model = BedrockConverseModel(model_name, provider=bedrock_provider)
    result = await Agent(model).run('Reply with exactly the word: OK')

    assert result.output == snapshot('OK')
    response = result.all_messages()[-1]
    assert isinstance(response, ModelResponse)
    assert response.model_name == model_name
    assert response.finish_reason == 'stop'


@pytest.mark.parametrize(
    'model_name',
    [
        'global.openai.gpt-5.6-sol',
        'global.openai.gpt-5.6-luna',
        'global.openai.gpt-5.6-terra',
        'global.openai.gpt-6.2-sol',
        'global.openai.gpt-6.2-astra',
    ],
)
@pytest.mark.vcr(additional_matchers=['body'])
async def test_gateway_bedrock_openai_converse(
    allow_model_requests: None, gateway_api_key: str | None, model_name: str
):
    provider = gateway_provider(
        'bedrock',
        api_key=gateway_api_key or 'test-api-key',
        base_url=os.getenv('PYDANTIC_AI_GATEWAY_BASE_URL', 'https://gateway.pydantic.info/proxy'),
    )
    model = BedrockConverseModel(model_name, provider=provider)
    result = await Agent(model).run('Reply with exactly the word: OK', model_settings={'max_tokens': 32})

    assert result.output == snapshot('OK')
    response = result.all_messages()[-1]
    assert isinstance(response, ModelResponse)
    assert response.model_name == model_name
    assert response.finish_reason == 'stop'


@pytest.mark.vcr(additional_matchers=['body'])
async def test_bedrock_tool_name_outside_charset_hint(
    allow_model_requests: None,
    bedrock_provider: BedrockProvider,
):
    """Converse rejects a dotted tool name with a 400; the error hints at the tool and how to rename it."""
    model = BedrockConverseModel('us.anthropic.claude-haiku-4-5-20251001-v1:0', provider=bedrock_provider)
    agent = Agent(model, tools=[Tool(lambda: 'ok', name='admin.tools.list')])
    with pytest.raises(ModelHTTPError) as exc_info:
        await agent.run('Call the tool.')

    assert isinstance(exc_info.value, ModelRequestRejectedError)
    assert exc_info.value.status_code == 400
    assert exc_info.value.hint == (
        'This API only accepts letters, digits, `_` and `-` in a tool name, which rules out '
        "'admin.tools.list'. Rename a tool with `name=` where it is defined or with `.renamed()` on its toolset, "
        'or change the prefix that adds the characters'
    )


@pytest.mark.vcr()
async def test_bedrock_model_usage_limit_exceeded(
    allow_model_requests: None,
    bedrock_provider: BedrockProvider,
):
    model = BedrockConverseModel('us.anthropic.claude-sonnet-4-6', provider=bedrock_provider)
    agent = Agent(model=model)

    with pytest.raises(
        UsageLimitExceeded,
        match='The next request would exceed the input_tokens_limit of 18 \\(input_tokens=40\\)',
    ):
        await agent.run(
            ['The quick brown fox jumps over the lazydog.', CachePoint(), 'What was next?'],
            usage_limits=UsageLimits(input_tokens_limit=18, count_tokens_before_request=True),
        )


@pytest.mark.vcr()
async def test_bedrock_model_usage_limit_not_exceeded(
    allow_model_requests: None,
    bedrock_provider: BedrockProvider,
):
    model = BedrockConverseModel('us.anthropic.claude-sonnet-4-6', provider=bedrock_provider)
    agent = Agent(model=model)

    result = await agent.run(
        'The quick brown fox jumps over the lazydog.',
        usage_limits=UsageLimits(input_tokens_limit=40, count_tokens_before_request=True),
    )

    assert result.output == snapshot(
        """\
Here's a fun fact about your sentence:

**"The quick brown fox jumps over the lazy dog"** is a famous **pangram** — a sentence that contains **every letter of the alphabet** at least once! (A-Z)

It's widely used for:
- 📝 **Typing practice**
- 🖨️ **Testing fonts and printers**
- ⌨️ **Keyboard testing**

I noticed you wrote "lazydog" as one word — it's typically written as two words: **"lazy dog."** 😊\
"""
    )


@contextmanager
def _capture_bedrock_request_headers(
    model: BedrockConverseModel,
    operation: Literal['Converse', 'ConverseStream'],
) -> Generator[dict[str, str | bytes]]:
    """Record the final signed request's headers, unregistering after so the session-scoped client stays clean."""
    captured: dict[str, str | bytes] = {}

    def capture(request: Any, **_: Any) -> None:
        captured.update(request.headers.items())

    event = f'before-send.bedrock-runtime.{operation}'
    model.client.meta.events.register_last(event, capture)
    try:
        yield captured
    finally:
        model.client.meta.events.unregister(event, capture)


def _decode_header(value: str | bytes) -> str:
    return value.decode() if isinstance(value, bytes) else value


@pytest.mark.vcr()
async def test_bedrock_model_with_extra_headers(allow_model_requests: None, bedrock_provider: BedrockProvider):
    """`extra_headers` reach the signed Bedrock request.

    VCR's matchers ignore request headers, so playback alone can't prove the header was sent. We capture the final
    request at `before-send`, after the injector and SigV4 signer have run.
    """
    model = BedrockConverseModel('us.amazon.nova-micro-v1:0', provider=bedrock_provider)
    agent = Agent(model=model)

    with _capture_bedrock_request_headers(model, 'Converse') as captured:
        result = await agent.run(
            'Hello!', model_settings=BedrockModelSettings(extra_headers={'Custom-Header': 'value'})
        )

    assert _decode_header(captured['Custom-Header']) == 'value'
    assert result.output == snapshot(
        "Hello! How can I assist you today? Whether you have a question, need information, or just want to chat, I'm here to help."
    )


@pytest.mark.vcr()
async def test_bedrock_model_stream_with_extra_headers(allow_model_requests: None, bedrock_provider: BedrockProvider):
    """`extra_headers` reach the streaming `ConverseStream` request too. See the non-streaming test for why we tap the event."""
    model = BedrockConverseModel('us.amazon.nova-micro-v1:0', provider=bedrock_provider)
    agent = Agent(model=model)

    with _capture_bedrock_request_headers(model, 'ConverseStream') as captured:
        async with agent.run_stream(
            'Hello!', model_settings=BedrockModelSettings(extra_headers={'Custom-Header': 'value'})
        ) as result:
            output = await result.get_output()

    assert _decode_header(captured['Custom-Header']) == 'value'
    assert output == snapshot(
        "Hello! How can I assist you today? Whether you have a question, need information, or just want to chat, I'm here to help."
    )


async def test_bedrock_extra_headers_are_signed_for_all_operations(
    allow_model_requests: None, env: TestEnv, mocker: MockerFixture
):
    """The real botocore pipeline signs extra headers for every Bedrock operation we use.

    Not a VCR test: requests are aborted at `before-send` to inspect real SigV4 signing across three operations
    without recording three cassettes, and header-blind cassette matchers could not pin the signature anyway.
    """
    env.remove('AWS_BEARER_TOKEN_BEDROCK')
    provider = BedrockProvider(
        region_name='us-east-1',
        aws_access_key_id='AKIA6666666666666666',
        aws_secret_access_key='6666666666666666666666666666666666666666',
    )
    client = cast(BedrockRuntimeClient, provider.client)
    model = BedrockConverseModel('us.anthropic.claude-sonnet-4-20250514-v1:0', provider=provider)
    captured: dict[str, dict[str, str | bytes]] = {}
    recorded_api_params: list[dict[str, Any]] = []

    def record_history(event_type: str, payload: dict[str, Any], source: str = 'BOTOCORE') -> None:
        if event_type == 'API_CALL':
            recorded_api_params.append(payload['params'].copy())

    mocker.patch('botocore.client.history_recorder.record', side_effect=record_history)

    class RequestCaptured(Exception):
        pass

    def capture(request: Any, event_name: str, **_: Any) -> None:
        captured[event_name.rsplit('.', 1)[-1]] = dict(request.headers.items())
        raise RequestCaptured

    for operation in ('Converse', 'ConverseStream', 'CountTokens'):
        client.meta.events.register_last(f'before-send.bedrock-runtime.{operation}', capture)

    messages: list[ModelMessage] = [ModelRequest.user_text_prompt('Hello!')]
    settings = BedrockModelSettings(extra_headers={'Custom-Header': 'secret-header-value'})
    request_parameters = ModelRequestParameters()
    try:
        with pytest.raises(RequestCaptured):
            await model.request(messages, settings, request_parameters)
        with pytest.raises(RequestCaptured):
            async with model.request_stream(messages, settings, request_parameters):
                pass
        with pytest.raises(RequestCaptured):
            await model.count_tokens(messages, settings, request_parameters)
    finally:
        client.close()

    assert set(captured) == {'Converse', 'ConverseStream', 'CountTokens'}
    for headers in captured.values():
        assert _decode_header(headers['Custom-Header']) == 'secret-header-value'
        assert 'custom-header' in _decode_header(headers['Authorization'])
    assert len(recorded_api_params) == 3
    # Header values are carried in a context variable and never enter botocore's `api_params`.
    assert all('secret-header-value' not in repr(params) for params in recorded_api_params)


def _emit_bedrock_events(
    events: HierarchicalEmitter, params: dict[str, Any], headers: dict[str, str] | None = None
) -> tuple[dict[str, str], list[tuple[Any, Any]]]:
    context: dict[str, Any] = {}
    events.emit('provide-client-params.bedrock-runtime.CountTokens', params=params, model=None, context=context)
    headers = headers or {}
    responses = cast(
        list[tuple[Any, Any]],
        events.emit(
            'before-call.bedrock-runtime.CountTokens',
            model=None,
            params={'headers': headers},
            request_signer=None,
            context=context,
        ),
    )
    return headers, responses


class _RecordingBedrockClient:
    def __init__(
        self,
        *,
        events: HierarchicalEmitter | None = None,
        initial_headers: dict[str, str] | None = None,
    ) -> None:
        self.meta = SimpleNamespace(endpoint_url='https://bedrock.stub', events=events or HierarchicalEmitter())
        self.initial_headers = initial_headers or {}
        self.calls: list[tuple[str, dict[str, str]]] = []

    def count_tokens(self, **params: Any) -> dict[str, int]:
        prompt = cast(str, params['input']['converse']['messages'][0]['content'][0]['text'])
        headers = _emit_bedrock_events(self.meta.events, params, self.initial_headers.copy())[0]
        self.calls.append((prompt, headers))
        return {'inputTokens': 1}


def _model_with_recording_client(client: _RecordingBedrockClient) -> BedrockConverseModel:
    provider = BedrockProvider(bedrock_client=cast(BaseClient, client))
    return BedrockConverseModel('us.anthropic.claude-sonnet-4-20250514-v1:0', provider=provider)


async def _count_tokens_with_headers(
    model: BedrockConverseModel,
    prompt: str = 'Hello!',
    extra_headers: dict[str, str] | None = None,
) -> None:
    settings = BedrockModelSettings(extra_headers=extra_headers) if extra_headers else BedrockModelSettings()
    await model.count_tokens([ModelRequest.user_text_prompt(prompt)], settings, ModelRequestParameters())


async def test_bedrock_extra_headers_isolated_across_concurrent_requests(allow_model_requests: None):
    """`extra_headers` never leak between requests sharing one client, even when run concurrently.

    This is a unit test because VCR can't reliably drive concurrent playbacks. Public `count_tokens()` calls exercise
    the production event handler inside separate `anyio.to_thread` workers.
    """
    barrier = Barrier(3, timeout=5)
    client = _RecordingBedrockClient(initial_headers={'Content-Type': 'application/json'})
    model = _model_with_recording_client(client)

    def wait_for_other_requests(**_: Any) -> None:
        barrier.wait()

    client.meta.events.register_last('provide-client-params.bedrock-runtime.CountTokens', wait_for_other_requests)

    async with anyio.create_task_group() as tg:
        tg.start_soon(_count_tokens_with_headers, model, 'a', {'Tenant': 'a'})
        tg.start_soon(_count_tokens_with_headers, model, 'b', {'Tenant': 'b', 'content-type': 'application/custom'})
        tg.start_soon(_count_tokens_with_headers, model, 'c', None)

    assert dict(client.calls) == {
        'a': {'Content-Type': 'application/json', 'Tenant': 'a'},
        'b': {'Tenant': 'b', 'content-type': 'application/custom'},
        'c': {'Content-Type': 'application/json'},
    }


async def test_bedrock_extra_headers_are_bound_to_request_client(allow_model_requests: None):
    """A direct nested call on another registered client must not inherit the outer request's headers.

    This uses stub clients because a cassette cannot deterministically trigger a nested call across two client event
    pipelines.
    """
    client_a = _RecordingBedrockClient()
    client_b = _RecordingBedrockClient()
    model_a = _model_with_recording_client(client_a)
    model_b = _model_with_recording_client(client_b)

    # Register the injector on client B before it is called directly from client A's event pipeline.
    await _count_tokens_with_headers(model_b)
    client_b.calls.clear()

    def call_client_b(params: dict[str, Any], **_: Any) -> None:
        client_b.count_tokens(**params)

    client_a.meta.events.register_first('provide-client-params.bedrock-runtime.CountTokens', call_client_b)
    await _count_tokens_with_headers(model_a, extra_headers={'Tenant': 'a'})

    assert client_a.calls == [('Hello!', {'Tenant': 'a'})]
    assert client_b.calls == [('Hello!', {})]


async def test_bedrock_extra_headers_are_bound_to_one_request(allow_model_requests: None):
    """A direct nested call on the same client must not inherit the outer request's headers.

    This uses a stub client because a cassette cannot make a botocore callback issue a nested request.
    """
    nested = False
    client = _RecordingBedrockClient()
    model = _model_with_recording_client(client)

    def make_nested_call(params: dict[str, Any], **_: Any) -> None:
        nonlocal nested
        if not nested:
            nested = True
            client.count_tokens(**params)

    client.meta.events.register_last('provide-client-params.bedrock-runtime.CountTokens', make_nested_call)
    await _count_tokens_with_headers(model, extra_headers={'Tenant': 'outer'})

    assert client.calls == [('Hello!', {}), ('Hello!', {'Tenant': 'outer'})]


async def test_bedrock_extra_headers_registration_is_serialized_across_threads(allow_model_requests: None):
    """Concurrent synchronous callers must not overlap botocore event registration.

    Not a VCR test: it exercises the thread safety of local botocore handler registration, which no recorded request
    can observe.
    """
    start_barrier = Barrier(2, timeout=5)

    class ObservedEmitter(HierarchicalEmitter):
        def __init__(self) -> None:
            super().__init__()
            self._state_lock = Lock()
            self._active_registrations = 0
            self.overlapped = False

        def register_first(self, *args: Any, **kwargs: Any) -> None:
            with self._state_lock:
                self._active_registrations += 1
                self.overlapped |= self._active_registrations > 1
            try:
                sleep(0.1)
                super().register_first(*args, **kwargs)
            finally:
                with self._state_lock:
                    self._active_registrations -= 1

    client = _RecordingBedrockClient(events=ObservedEmitter())
    model = _model_with_recording_client(client)

    async def make_request(name: str) -> None:
        await _count_tokens_with_headers(model, name, {'Tenant': name})

    def run_request(name: str) -> None:
        start_barrier.wait()
        anyio.run(make_request, name)

    async with anyio.create_task_group() as tg:
        tg.start_soon(anyio.to_thread.run_sync, run_request, 'a')
        tg.start_soon(anyio.to_thread.run_sync, run_request, 'b')

    assert client.meta.events.overlapped is False
    assert dict(client.calls) == {'a': {'Tenant': 'a'}, 'b': {'Tenant': 'b'}}


async def test_bedrock_nested_request_without_extra_headers_masks_outer_headers(allow_model_requests: None):
    """A nested request on the same client must not inherit the outer request's headers.

    Not a VCR test: a stub client deterministically re-enters the public `count_tokens()` path from its worker thread,
    which a recorded response cannot reproduce.
    """
    nested = False

    async def make_nested_request() -> None:
        await _count_tokens_with_headers(model)

    def run_nested_request(**_: Any) -> None:
        nonlocal nested
        if not nested:
            nested = True
            anyio.from_thread.run(make_nested_request)

    client = _RecordingBedrockClient()
    model = _model_with_recording_client(client)
    client.meta.events.register_last('before-call.bedrock-runtime.CountTokens', run_nested_request)

    await _count_tokens_with_headers(model, extra_headers={'Tenant': 'outer'})

    assert client.calls == [('Hello!', {}), ('Hello!', {'Tenant': 'outer'})]


async def test_bedrock_extra_headers_do_not_leak_into_later_requests(allow_model_requests: None):
    """Sequential requests on one client neither inherit earlier headers nor re-register the injector.

    Not a VCR test: per-request context isolation and single-registration bookkeeping between sequential requests
    have no observable effect on a single recorded exchange, so a cassette could not pin either behavior.
    """
    client = _RecordingBedrockClient()
    model = _model_with_recording_client(client)

    await _count_tokens_with_headers(model, extra_headers={'Tenant': 'a'})
    await _count_tokens_with_headers(model)

    assert client.calls == [('Hello!', {'Tenant': 'a'}), ('Hello!', {})]
    _, responses = _emit_bedrock_events(client.meta.events, {})
    assert len(responses) == 1


@pytest.mark.vcr()
async def test_bedrock_count_tokens_error(allow_model_requests: None, bedrock_provider: BedrockProvider):
    """Test that errors convert to ModelHTTPError."""
    model_id = 'us.does-not-exist-model-v1:0'
    model = BedrockConverseModel(model_id, provider=bedrock_provider)
    agent = Agent(model)

    with pytest.raises(ModelHTTPError) as exc_info:
        await agent.run('hello', usage_limits=UsageLimits(input_tokens_limit=20, count_tokens_before_request=True))

    assert exc_info.value.status_code == 400
    assert exc_info.value.model_name == model_id
    assert exc_info.value.body.get('Error', {}).get('Message') == 'The provided model identifier is invalid.'  # type: ignore[union-attr]
    assert exc_info.value.hint is None


@pytest.mark.parametrize('stream', [False, True])
async def test_bedrock_data_retention_error_hint(allow_model_requests: None, stream: bool):
    """A mock is required because reproducing this error requires an account without the required retention mode."""
    error = ClientError(
        {
            'Error': {
                'Code': 'ValidationException',
                'Message': "data retention mode 'default' is not available for this model",
            },
            'ResponseMetadata': {
                'RequestId': 'test-request-id',
                'HostId': '',
                'HTTPStatusCode': 400,
                'HTTPHeaders': {},
                'RetryAttempts': 0,
            },
        },
        'converse_stream' if stream else 'converse',
    )
    model = _bedrock_model_with_error(error)
    agent = Agent(model)

    with pytest.raises(ModelHTTPError) as exc_info:
        if stream:
            async with agent.run_stream('hello'):
                pass
        else:
            await agent.run('hello')

    exc = exc_info.value
    assert exc.status_code == 400
    assert exc.body == error.response
    assert str(exc) == snapshot(
        "status_code: 400, model_name: us.amazon.nova-micro-v1:0, body: {'Error': {'Code': 'ValidationException', 'Message': \"data retention mode 'default' is not available for this model\"}, 'ResponseMetadata': {'RequestId': 'test-request-id', 'HostId': '', 'HTTPStatusCode': 400, 'HTTPHeaders': {}, 'RetryAttempts': 0}}. Bedrock rejected this model under the account's data retention mode for this Region. Models that require human review, such as Claude Fable 5 and 5.1, need the account's data retention mode set to `aws_review` (or the legacy `provider_data_share`) with the Bedrock control plane's `PutAccountDataRetention` API, as it can't be set per request. See https://docs.aws.amazon.com/bedrock/latest/userguide/data-retention.html"
    )
    assert exc.hint is not None and str(exc).endswith(f'. {exc.hint}')


async def test_bedrock_request_non_http_error(allow_model_requests: None):
    error = ClientError({'Error': {'Code': 'TestException', 'Message': 'broken connection'}}, 'converse')
    model = _bedrock_model_with_error(error)
    params = ModelRequestParameters()

    with pytest.raises(ModelAPIError) as exc_info:
        await model.request([ModelRequest.user_text_prompt('hi')], None, params)

    assert exc_info.value.message == snapshot(
        'An error occurred (TestException) when calling the converse operation: broken connection'
    )


async def test_bedrock_count_tokens_non_http_error(allow_model_requests: None):
    error = ClientError({'Error': {'Code': 'TestException', 'Message': 'broken connection'}}, 'count_tokens')
    model = _bedrock_model_with_error(error)
    params = ModelRequestParameters()

    with pytest.raises(ModelAPIError) as exc_info:
        await model.count_tokens([ModelRequest.user_text_prompt('hi')], None, params)

    assert exc_info.value.message == snapshot(
        'An error occurred (TestException) when calling the count_tokens operation: broken connection'
    )


async def test_bedrock_request_transport_error(allow_model_requests: None):
    """Not a VCR test: a cassette replays a recorded response, it cannot make botocore time out or fail to connect."""
    error = ReadTimeoutError(endpoint_url='https://bedrock.stub')
    model = _bedrock_model_with_error(error)
    params = ModelRequestParameters()

    with pytest.raises(ModelAPIError) as exc_info:
        await model.request([ModelRequest.user_text_prompt('hi')], None, params)

    assert exc_info.value.message == snapshot('Read timeout on endpoint URL: "https://bedrock.stub"')
    assert exc_info.value.model_name == 'us.amazon.nova-micro-v1:0'
    assert exc_info.value.__cause__ is error


async def test_bedrock_count_tokens_transport_error(allow_model_requests: None):
    """Not a VCR test: a cassette replays a recorded response, it cannot make botocore time out or fail to connect."""
    error = ReadTimeoutError(endpoint_url='https://bedrock.stub')
    model = _bedrock_model_with_error(error)
    params = ModelRequestParameters()

    with pytest.raises(ModelAPIError) as exc_info:
        await model.count_tokens([ModelRequest.user_text_prompt('hi')], None, params)

    assert exc_info.value.message == snapshot('Read timeout on endpoint URL: "https://bedrock.stub"')


@pytest.mark.parametrize(
    'make_error',
    [
        pytest.param(lambda: ParamValidationError(report='bad params'), id='param-validation'),
        pytest.param(lambda: NoCredentialsError(), id='no-credentials'),
        pytest.param(
            lambda: PartialCredentialsError(provider='env', cred_var='AWS_SECRET_ACCESS_KEY'), id='partial-credentials'
        ),
        pytest.param(lambda: SSOTokenLoadError(error_msg='Token for s does not exist'), id='no-sso-login'),
        # An expired SSO login raises `TokenRetrievalError` with an `sso_session` profile, and
        # `UnauthorizedSSOTokenError` with a legacy profile.
        pytest.param(
            lambda: TokenRetrievalError(provider='sso', error_msg='Token has expired and refresh failed'),
            id='expired-sso-session-login',
        ),
        pytest.param(lambda: UnauthorizedSSOTokenError(), id='expired-legacy-sso-login'),
    ],
)
async def test_bedrock_request_client_side_error_not_wrapped(
    allow_model_requests: None, make_error: Callable[[], BotoCoreError]
):
    """Invalid parameters, missing credentials and interactive SSO logins surface as the botocore error.

    Not a VCR test: a real request never raises a client-side botocore error on demand.
    """
    error = make_error()
    model = _bedrock_model_with_error(error)

    with pytest.raises(type(error)) as exc_info:
        await model.request([ModelRequest.user_text_prompt('hi')], None, ModelRequestParameters())

    assert exc_info.value is error


_needs_anthropic = pytest.mark.skipif(not anthropic_imports_successful(), reason='anthropic not installed')


@dataclass(frozen=True)
class SigV4Route:
    """A way to reach Bedrock that signs requests with botocore."""

    make_model: Callable[[], Model]
    sdk_wraps_botocore_errors: bool = False
    """Whether the SDK raises botocore's error as an `OpenAIError` from it, as the OpenAI SDK's Bedrock client does."""


SIGV4_ROUTES: list[ParameterSet] = [
    pytest.param(
        SigV4Route(
            lambda: BedrockConverseModel('us.amazon.nova-micro-v1:0', provider=BedrockProvider(region_name='us-east-1'))
        ),
        id='converse',
    ),
    pytest.param(
        SigV4Route(
            lambda: AnthropicModel(
                'us.anthropic.claude-sonnet-4-5-20250929-v1:0',
                provider=AnthropicProvider(anthropic_client=AsyncAnthropicBedrock(aws_region='us-east-1')),
            )
        ),
        id='anthropic-bedrock',
        marks=_needs_anthropic,
    ),
    pytest.param(
        SigV4Route(
            lambda: AnthropicModel(
                'anthropic.claude-sonnet-4-5',
                provider=AnthropicProvider(anthropic_client=AsyncAnthropicBedrockMantle(aws_region='us-east-1')),
            )
        ),
        id='anthropic-bedrock-mantle',
        marks=_needs_anthropic,
    ),
    pytest.param(
        SigV4Route(
            lambda: BedrockMantleResponsesModel(
                'openai.gpt-5.4', provider=BedrockMantleProvider(region_name='us-east-1')
            ),
            sdk_wraps_botocore_errors=True,
        ),
        id='mantle-responses',
    ),
]
"""Every way to reach Bedrock that signs requests with botocore and counts tokens ahead of a request."""

MANTLE_CHAT_ROUTE = pytest.param(
    SigV4Route(
        lambda: BedrockMantleChatModel(
            'openai.gpt-oss-safeguard-120b', provider=BedrockMantleProvider(region_name='us-east-1')
        ),
        sdk_wraps_botocore_errors=True,
    ),
    id='mantle-chat',
)


def _expire_aws_credentials(env: TestEnv, mocker: MockerFixture, error: Exception) -> None:
    """Make botocore's credential chain return expired credentials whose refresh raises `error`."""
    env.remove('AWS_BEARER_TOKEN_BEDROCK')
    env.remove('ANTHROPIC_AWS_API_KEY')

    def refresh() -> dict[str, str]:
        raise error

    credentials = RefreshableCredentials(
        access_key='test-access-key',
        secret_key='test-secret-key',
        token='test-token',
        expiry_time=datetime.now(UTC) - timedelta(minutes=1),
        refresh_using=refresh,
        method='custom-process',
    )
    mocker.patch.object(BotocoreSession, 'get_credentials', return_value=credentials)


def _assert_raised_by_sdk(route: SigV4Route, raised: BaseException | None, error: Exception) -> None:
    """Assert `raised` is what the route's SDK raises when botocore raises `error` as it signs a request."""
    if route.sdk_wraps_botocore_errors:
        assert type(raised) is OpenAIError and raised.__cause__ is error
    else:
        assert raised is error


@pytest.mark.parametrize('stream', [False, True])
@pytest.mark.parametrize('route', [*SIGV4_ROUTES, MANTLE_CHAT_ROUTE])
async def test_bedrock_credential_refresh_error_falls_back(
    allow_model_requests: None, env: TestEnv, mocker: MockerFixture, route: SigV4Route, stream: bool
):
    """botocore refreshes expired credentials while it signs the request, so a failed refresh surfaces from the call.

    The Anthropic SDK's Bedrock clients raise botocore's error as it is, and the OpenAI SDK's Bedrock client raises an
    `OpenAIError` from it. botocore's message, which can hold a credential command's stderr, stays out of the failed
    attempt in the history.

    Not a VCR test: the refresh fails before a request is sent.
    """
    _expire_aws_credentials(
        env, mocker, CredentialRetrievalError(provider='custom-process', error_msg='stderr of the credential command')
    )
    agent = Agent(FallbackModel(route.make_model(), TestModel(custom_output_text='from fallback')))

    if stream:
        async with agent.run_stream('hi') as result:
            output = await result.get_output()
    else:
        result = await agent.run('hi')
        output = result.output

    assert output == 'from fallback'
    assert [attempt.error for attempt in result.response.failed_attempts or []] == snapshot(
        ['ModelConnectionError: Failed to retrieve AWS credentials (`CredentialRetrievalError`)']
    )


@pytest.mark.parametrize('route', SIGV4_ROUTES)
async def test_bedrock_credential_refresh_error_on_count_tokens(
    allow_model_requests: None, env: TestEnv, mocker: MockerFixture, route: SigV4Route
):
    """Counting tokens signs its request too, so it raises the same `ModelConnectionError`.

    Not a VCR test: the refresh fails before a request is sent.
    """
    error = MetadataRetrievalError(error_msg='response body of the metadata endpoint')
    _expire_aws_credentials(env, mocker, error)

    with pytest.raises(ModelConnectionError) as exc_info:
        await route.make_model().count_tokens([ModelRequest.user_text_prompt('hi')], None, ModelRequestParameters())

    assert exc_info.value.message == snapshot('Failed to retrieve AWS credentials (`MetadataRetrievalError`)')
    _assert_raised_by_sdk(route, exc_info.value.__cause__, error)


@pytest.mark.parametrize('route', [*SIGV4_ROUTES, MANTLE_CHAT_ROUTE])
async def test_bedrock_sso_token_refresh_error_not_wrapped(
    allow_model_requests: None, env: TestEnv, mocker: MockerFixture, route: SigV4Route
):
    """An expired SSO login surfaces as the SDK raises it, as on Converse.

    botocore does not tell an expired SSO login from a transient failure.

    Not a VCR test: the refresh fails before a request is sent.
    """
    error = TokenRetrievalError(provider='sso', error_msg='Token has expired and refresh failed')
    _expire_aws_credentials(env, mocker, error)

    with pytest.raises((TokenRetrievalError, OpenAIError)) as exc_info:
        await route.make_model().request([ModelRequest.user_text_prompt('hi')], None, ModelRequestParameters())

    _assert_raised_by_sdk(route, exc_info.value, error)


def _bedrock_arn(resource: str) -> str:
    """Build a Bedrock ARN, using AWS_ACCOUNT_ID env var or a placeholder.

    The placeholder works for VCR replay (the path matcher scrubs account IDs).
    When re-recording, set AWS_ACCOUNT_ID to your real account ID:

        AWS_ACCOUNT_ID=... uv run pytest ... --record-mode=new_episodes
    """
    account_id = os.getenv('AWS_ACCOUNT_ID', '123456789012')
    region = os.getenv('AWS_REGION', 'us-east-1')
    return f'arn:aws:bedrock:{region}:{account_id}:{resource}'


async def test_bedrock_inference_profile_converse(
    allow_model_requests: None,
    bedrock_provider: BedrockProvider,
):
    inference_profile_arn = _bedrock_arn('application-inference-profile/mi1dadi0g15f')
    settings: BedrockModelSettings = {'bedrock_inference_profile': inference_profile_arn}
    model = BedrockConverseModel('amazon.nova-micro-v1:0', provider=bedrock_provider, settings=settings)
    agent = Agent(model)

    result = await agent.run('Say "hello" and nothing else.')
    assert result.output == snapshot('Hello')
    assert result.all_messages() == snapshot(
        [
            ModelRequest(
                parts=[UserPromptPart(content='Say "hello" and nothing else.', timestamp=IsDatetime())],
                timestamp=IsDatetime(),
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
            ModelResponse(
                parts=[TextPart(content='Hello')],
                usage=RequestUsage(input_tokens=8, output_tokens=2, cost=Decimal('5.6E-7')),
                model_name='amazon.nova-micro-v1:0',
                model_id='bedrock:amazon.nova-micro-v1:0',
                timestamp=IsDatetime(),
                provider_name='bedrock',
                provider_url='https://bedrock-runtime.us-east-1.amazonaws.com',
                provider_details={'finish_reason': 'end_turn'},
                finish_reason='stop',
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
        ]
    )


async def test_bedrock_inference_profile_count_tokens(
    allow_model_requests: None, bedrock_provider: BedrockProvider, vcr: Cassette
):
    """`count_tokens` sends the base model id, not the `bedrock_inference_profile` ARN.

    Claude Sonnet 4.6 is used because Bedrock CountTokens rejects every Claude 5-family id.
    """
    inference_profile_arn = _bedrock_arn('application-inference-profile/mi1dadi0g15f')
    settings: BedrockModelSettings = {'bedrock_inference_profile': inference_profile_arn}
    model = BedrockConverseModel('us.anthropic.claude-sonnet-4-6', provider=bedrock_provider, settings=settings)
    params = ModelRequestParameters()

    result = await model.count_tokens([ModelRequest.user_text_prompt('Hello, world!')], settings, params)
    assert result.input_tokens > 0
    assert vcr.requests[0].path == snapshot('/model/anthropic.claude-sonnet-4-6/count-tokens')


async def test_bedrock_count_tokens_additional_model_requests_fields(
    allow_model_requests: None, bedrock_provider: BedrockProvider, vcr: Cassette
):
    """`count_tokens` forwards `bedrock_additional_model_requests_fields` to `input.converse` and Bedrock accepts it.

    Here it carries `anthropic_beta: ['context-1m-2025-08-07']`, the header used to opt into Claude's 1M context window.
    """
    settings: BedrockModelSettings = {
        'bedrock_additional_model_requests_fields': {'anthropic_beta': ['context-1m-2025-08-07']}
    }
    model = BedrockConverseModel('us.anthropic.claude-sonnet-4-6', provider=bedrock_provider, settings=settings)
    params = ModelRequestParameters()

    result = await model.count_tokens([ModelRequest.user_text_prompt('Hello, world!')], settings, params)
    assert result.input_tokens > 0

    sent = single_request_body(vcr)
    assert sent['input']['converse']['additionalModelRequestFields'] == {'anthropic_beta': ['context-1m-2025-08-07']}


async def test_bedrock_count_tokens_tool_config(
    allow_model_requests: None, bedrock_provider: BedrockProvider, vcr: Cassette
):
    """`count_tokens` forwards `toolConfig` to `input.converse`, mirroring the real request so tool schemas are counted."""
    model = BedrockConverseModel('us.anthropic.claude-sonnet-4-6', provider=bedrock_provider)
    tool_def = ToolDefinition(
        name='get_weather',
        description='Get the weather for a location',
        parameters_json_schema={'type': 'object', 'properties': {'location': {'type': 'string'}}},
    )
    params = ModelRequestParameters(function_tools=[tool_def], allow_text_output=True)

    result = await model.count_tokens([ModelRequest.user_text_prompt('What is the weather in Paris?')], None, params)
    assert result.input_tokens > 0

    sent = single_request_body(vcr)
    assert sent['input']['converse']['toolConfig'] == snapshot(
        {
            'tools': [
                {
                    'toolSpec': {
                        'name': 'get_weather',
                        'inputSchema': {'json': {'type': 'object', 'properties': {'location': {'type': 'string'}}}},
                        'description': 'Get the weather for a location',
                    }
                }
            ],
            'toolChoice': {'auto': {}},
        }
    )


async def test_bedrock_stream_non_http_error(allow_model_requests: None):
    error = ClientError({'Error': {'Code': 'TestException', 'Message': 'broken connection'}}, 'converse_stream')
    model = _bedrock_model_with_error(error)
    params = ModelRequestParameters()

    with pytest.raises(ModelAPIError) as exc_info:
        async with model.request_stream([ModelRequest.user_text_prompt('hi')], None, params) as stream:
            async for _ in stream:
                pass

    assert 'broken connection' in exc_info.value.message


async def test_bedrock_stream_transport_error(allow_model_requests: None):
    """Not a VCR test: a cassette replays a recorded response, it cannot make botocore time out or fail to connect."""
    error = EndpointConnectionError(endpoint_url='https://bedrock.stub')
    model = _bedrock_model_with_error(error)
    params = ModelRequestParameters()

    with pytest.raises(ModelAPIError) as exc_info:
        async with model.request_stream([ModelRequest.user_text_prompt('hi')], None, params) as stream:
            async for _ in stream:
                pass

    assert exc_info.value.message == snapshot('Could not connect to the endpoint URL: "https://bedrock.stub"')


async def test_stub_provider_properties():
    # tests the test utility itself...
    error = ClientError({'Error': {'Code': 'TestException', 'Message': 'test'}}, 'converse')
    model = _bedrock_model_with_error(error)
    provider = model._provider  # pyright: ignore[reportPrivateUsage]

    assert provider.name == 'bedrock-stub'
    assert provider.base_url == 'https://bedrock.stub'


async def test_bedrock_model_structured_output(allow_model_requests: None, bedrock_provider: BedrockProvider):
    model = BedrockConverseModel('us.amazon.nova-micro-v1:0', provider=bedrock_provider)
    agent = Agent(model=model, instructions='You are a helpful chatbot.', retries={'tools': 5, 'output': 5})

    class Response(TypedDict):
        temperature: str
        date: date
        city: str

    @agent.tool_plain
    async def temperature(city: str, date: date) -> str:
        """Get the temperature in a city on a specific date.

        Args:
            city: The city name.
            date: The date.

        Returns:
            The temperature in degrees Celsius.
        """
        return '30°C'

    result = await agent.run('What was the temperature in London 1st January 2022?', output_type=Response)
    assert result.output == snapshot({'temperature': '30°C', 'date': date(2022, 1, 1), 'city': 'London'})
    assert result.usage == snapshot(
        RunUsage(requests=3, input_tokens=2019, output_tokens=120, tool_calls=1, cost=Decimal('0.000087465'))
    )
    assert result.all_messages() == snapshot(
        [
            ModelRequest(
                parts=[
                    UserPromptPart(
                        content='What was the temperature in London 1st January 2022?',
                        timestamp=IsNow(tz=UTC),
                    )
                ],
                timestamp=IsNow(tz=UTC),
                instructions='You are a helpful chatbot.',
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
            ModelResponse(
                parts=[
                    ToolCallPart(
                        tool_name='temperature',
                        args={'date': '2022-01-01', 'city': 'London'},
                        tool_call_id=IsStr(),
                    )
                ],
                usage=RequestUsage(input_tokens=571, output_tokens=22, cost=Decimal('0.000023065')),
                model_name='us.amazon.nova-micro-v1:0',
                model_id='bedrock:us.amazon.nova-micro-v1:0',
                timestamp=IsNow(tz=UTC),
                provider_name='bedrock',
                provider_url='https://bedrock-runtime.us-east-1.amazonaws.com',
                provider_details={'finish_reason': 'tool_use'},
                finish_reason='tool_call',
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
            ModelRequest(
                parts=[
                    ToolReturnPart(
                        tool_name='temperature',
                        content='30°C',
                        tool_call_id=IsStr(),
                        timestamp=IsNow(tz=UTC),
                    )
                ],
                timestamp=IsNow(tz=UTC),
                instructions='You are a helpful chatbot.',
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
            ModelResponse(
                parts=[
                    TextPart(
                        content="""\

<thinking> The tool has provided the temperature for London on 1st January 2022, which was 30°C. I will now provide this information to the user.</thinking>
The temperature in London on 1st January 2022 was 30°C.\
"""
                    )
                ],
                usage=RequestUsage(input_tokens=627, output_tokens=67, cost=Decimal('0.000031325')),
                model_name='us.amazon.nova-micro-v1:0',
                model_id='bedrock:us.amazon.nova-micro-v1:0',
                timestamp=IsDatetime(),
                provider_name='bedrock',
                provider_url='https://bedrock-runtime.us-east-1.amazonaws.com',
                provider_details={'finish_reason': 'end_turn'},
                finish_reason='stop',
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
            ModelRequest(
                parts=[
                    RetryFeedbackPart(
                        content=[
                            {
                                'type': 'json_invalid',
                                'loc': (),
                                'msg': 'Invalid JSON: expected value at line 2 column 1',
                                'input': """\

<thinking> The tool has provided the temperature for London on 1st January 2022, which was 30°C. I will now provide this information to the user.</thinking>
The temperature in London on 1st January 2022 was 30°C.\
""",
                            }
                        ],
                        retry=RetryInfo(cause='validation_error', attempt=1, max_retries=5),
                        timestamp=IsDatetime(),
                    )
                ],
                timestamp=IsDatetime(),
                instructions='You are a helpful chatbot.',
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
            ModelResponse(
                parts=[
                    ToolCallPart(
                        tool_name='final_result',
                        args={'date': '2022-01-01', 'city': 'London', 'temperature': '30°C'},
                        tool_call_id='tooluse_qVHAm8Q9QMGoJRkk06_TVA',
                        tool_kind='output',
                    )
                ],
                usage=RequestUsage(input_tokens=821, output_tokens=31, cost=Decimal('0.000033075')),
                model_name='us.amazon.nova-micro-v1:0',
                model_id='bedrock:us.amazon.nova-micro-v1:0',
                timestamp=IsDatetime(),
                provider_name='bedrock',
                provider_url='https://bedrock-runtime.us-east-1.amazonaws.com',
                provider_details={'finish_reason': 'tool_use'},
                finish_reason='tool_call',
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
            ModelRequest(
                parts=[
                    ToolReturnPart(
                        tool_name='final_result',
                        content='Final result processed.',
                        tool_call_id=IsStr(),
                        tool_kind='output',
                        timestamp=IsNow(tz=UTC),
                    )
                ],
                timestamp=IsNow(tz=UTC),
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
        ]
    )


async def test_stream_cancel(allow_model_requests: None, bedrock_provider: BedrockProvider):
    model = BedrockConverseModel('us.amazon.nova-micro-v1:0', provider=bedrock_provider)
    agent = Agent(model=model, instructions='You are a helpful chatbot.', model_settings={'temperature': 0.0})
    async with agent.run_stream('What is the capital of France?') as result:
        async for _ in result.stream_text(delta=True, debounce_by=None):  # pragma: no branch
            break
        await result.cancel()
        await result.cancel()  # double cancel is a no-op
        assert result.cancelled

    assert result.all_messages() == snapshot(
        [
            ModelRequest(
                parts=[UserPromptPart(content='What is the capital of France?', timestamp=IsDatetime())],
                timestamp=IsDatetime(),
                instructions='You are a helpful chatbot.',
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
            ModelResponse(
                parts=[TextPart(content='The')],
                usage=RequestUsage(cost=Decimal('0.00000')),
                model_name='us.amazon.nova-micro-v1:0',
                model_id='bedrock:us.amazon.nova-micro-v1:0',
                timestamp=IsDatetime(),
                provider_name='bedrock',
                provider_url='https://bedrock-runtime.us-east-1.amazonaws.com',
                run_id=IsStr(),
                conversation_id=IsStr(),
                state='interrupted',
            ),
        ]
    )


async def test_bedrock_model_stream(allow_model_requests: None, bedrock_provider: BedrockProvider):
    model = BedrockConverseModel('us.amazon.nova-micro-v1:0', provider=bedrock_provider)
    agent = Agent(model=model, instructions='You are a helpful chatbot.', model_settings={'temperature': 0.0})
    async with agent.run_stream('What is the capital of France?') as result:
        data = await result.get_output()
    assert data == snapshot(
        'The capital of France is Paris. Paris is not only the capital city but also the most populous city in France, and it is a major center for culture, commerce, fashion, and international diplomacy. Known for its historical landmarks, such as the Eiffel Tower, the Louvre Museum, and Notre-Dame Cathedral, Paris is often referred to as "The City of Light" or "The City of Love."'
    )
    assert result.usage == snapshot(
        RunUsage(requests=1, input_tokens=13, output_tokens=82, cost=Decimal('0.000011935'))
    )


async def test_bedrock_model_anthropic_model_with_tools(allow_model_requests: None, bedrock_provider: BedrockProvider):
    model = BedrockConverseModel('anthropic.claude-v2', provider=bedrock_provider)
    agent = Agent(model=model, instructions='You are a helpful chatbot.', model_settings={'temperature': 0.0})

    @agent.tool_plain
    async def get_current_temperature(city: str) -> str:
        """Get the current temperature in a city.

        Args:
            city: The city name.

        Returns:
            The current temperature in degrees Celsius.
        """
        return '30°C'  # pragma: no cover

    # dated March 2025, update when no longer the case
    # TODO(Marcelo): Anthropic models don't support tools on the Bedrock Converse Interface.
    # I'm unsure what to do, so for the time being I'm just documenting the test. Let's see if someone complains.
    with pytest.raises(Exception):
        await agent.run('What is the current temperature in London?')


async def test_bedrock_model_anthropic_model_without_tools(
    allow_model_requests: None, bedrock_provider: BedrockProvider
):
    model = BedrockConverseModel('us.anthropic.claude-sonnet-4-5-20250929-v1:0', provider=bedrock_provider)
    agent = Agent(model=model, instructions='You are a helpful chatbot.', model_settings={'temperature': 0.0})
    result = await agent.run('What is the capital of France?')
    assert result.output == snapshot(
        """\
The capital of France is **Paris**.

Paris is not only the capital but also the largest city in France. It's known for its iconic landmarks like the Eiffel Tower, the Louvre Museum, Notre-Dame Cathedral, and its rich history, art, culture, and cuisine.\
"""
    )


async def test_bedrock_model_retry(allow_model_requests: None, bedrock_provider: BedrockProvider):
    model = BedrockConverseModel('us.amazon.nova-micro-v1:0', provider=bedrock_provider)
    agent = Agent(
        model=model,
        instructions='You are a helpful chatbot.',
        model_settings={'temperature': 0.0},
        retries={'tools': 2, 'output': 2},
    )

    @agent.tool_plain
    async def get_capital(country: str) -> str:
        """Get the capital of a country.

        Args:
            country: The country name.
        """
        raise ModelRetry('The country is not supported.')

    result = await agent.run('What is the capital of France?')
    assert result.all_messages() == snapshot(
        [
            ModelRequest(
                parts=[
                    UserPromptPart(
                        content='What is the capital of France?',
                        timestamp=IsDatetime(),
                    ),
                ],
                instructions='You are a helpful chatbot.',
                timestamp=IsDatetime(),
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
            ModelResponse(
                parts=[
                    TextPart(
                        content='<thinking> To determine the capital of France, I can use the provided tool that returns the capital of a given country. Since the country in question is France, I will use the tool with the country parameter set to "France". </thinking>\n'
                    ),
                    ToolCallPart(
                        tool_name='get_capital',
                        args={'country': 'France'},
                        tool_call_id=IsStr(),
                    ),
                ],
                usage=RequestUsage(input_tokens=426, output_tokens=66, cost=Decimal('0.00002415')),
                model_name='us.amazon.nova-micro-v1:0',
                model_id='bedrock:us.amazon.nova-micro-v1:0',
                timestamp=IsDatetime(),
                provider_name='bedrock',
                provider_url='https://bedrock-runtime.us-east-1.amazonaws.com',
                provider_details={'finish_reason': 'tool_use'},
                finish_reason='tool_call',
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
            ModelRequest(
                parts=[
                    ToolReturnPart(
                        content='The country is not supported.',
                        tool_name='get_capital',
                        tool_call_id=IsStr(),
                        timestamp=IsDatetime(),
                        outcome='retried',
                        retry=RetryInfo(cause='model_retry', attempt=1, max_retries=2),
                    )
                ],
                instructions='You are a helpful chatbot.',
                timestamp=IsDatetime(),
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
            ModelResponse(
                parts=[
                    TextPart(
                        content="""\
<thinking> It appears that there was an error in retrieving the capital of France as the tool indicated that the country is not supported. Since the tool is not able to provide the requested information, I will respond to the User with the information I have access to. </thinking> \n\

The capital of France is Paris. If you need any further information, feel free to ask!\
"""
                    )
                ],
                usage=RequestUsage(input_tokens=531, output_tokens=76, cost=Decimal('0.000029225')),
                model_name='us.amazon.nova-micro-v1:0',
                model_id='bedrock:us.amazon.nova-micro-v1:0',
                timestamp=IsDatetime(),
                provider_name='bedrock',
                provider_url='https://bedrock-runtime.us-east-1.amazonaws.com',
                provider_details={'finish_reason': 'end_turn'},
                finish_reason='stop',
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
        ]
    )


async def test_bedrock_model_max_tokens(allow_model_requests: None, bedrock_provider: BedrockProvider):
    model = BedrockConverseModel('us.amazon.nova-micro-v1:0', provider=bedrock_provider)
    agent = Agent(model=model, instructions='You are a helpful chatbot.', model_settings={'max_tokens': 5})
    result = await agent.run('What is the capital of France?')
    assert result.output == snapshot('The capital of France is')


async def test_bedrock_model_top_p(allow_model_requests: None, bedrock_provider: BedrockProvider):
    model = BedrockConverseModel('us.amazon.nova-micro-v1:0', provider=bedrock_provider)
    agent = Agent(model=model, instructions='You are a helpful chatbot.', model_settings={'top_p': 0.5})
    result = await agent.run('What is the capital of France?')
    assert result.output == snapshot(
        'The capital of France is Paris. Paris is not only the capital city but also the most populous city in France, and it is a major center for culture, fashion, gastronomy, and international diplomacy.'
    )


async def test_bedrock_model_performance_config(allow_model_requests: None, bedrock_provider: BedrockProvider):
    model = BedrockConverseModel('us.amazon.nova-pro-v1:0', provider=bedrock_provider)
    model_settings = BedrockModelSettings(bedrock_performance_configuration={'latency': 'optimized'})
    agent = Agent(model=model, instructions='You are a helpful chatbot.', model_settings=model_settings)
    result = await agent.run('What is the capital of France?')
    assert result.output == snapshot(
        'The capital of France is Paris. It is one of the most visited cities in the world and is known for its rich history, culture, and iconic landmarks such as the Eiffel Tower, the Louvre Museum, and Notre-Dame Cathedral. Paris is also a major center for finance, diplomacy, commerce, fashion, science, and arts.'
    )


async def test_bedrock_model_guardrail_config(allow_model_requests: None, bedrock_provider: BedrockProvider):
    model = BedrockConverseModel('us.amazon.nova-micro-v1:0', provider=bedrock_provider)
    model_settings = BedrockModelSettings(
        bedrock_guardrail_config={
            'guardrailIdentifier': 'xbgw7g293v7o',
            'guardrailVersion': 'DRAFT',
            'trace': 'enabled',
        }
    )
    agent = Agent(model=model, instructions='You are a helpful chatbot.', model_settings=model_settings)
    result = await agent.run('What is the capital of France?')
    assert result.output == snapshot(
        "The capital of France is Paris. Paris is not only the capital city but also the most populous city in France, serving as the center of French government, culture, and commerce. It's known for its historical and cultural landmarks such as the Eiffel Tower, the Louvre Museum, Notre-Dame Cathedral, and many charming neighborhoods like Montmartre."
    )


async def test_bedrock_model_other_parameters(allow_model_requests: None, bedrock_provider: BedrockProvider):
    model = BedrockConverseModel('us.amazon.nova-micro-v1:0', provider=bedrock_provider)
    model_settings = BedrockModelSettings(
        bedrock_prompt_variables={'leo': {'text': 'aaaa'}},
        bedrock_additional_model_requests_fields={'test': 'test'},
        bedrock_request_metadata={'test': 'test'},
        bedrock_additional_model_response_fields_paths=['test'],
    )
    agent = Agent(model=model, instructions='You are a helpful chatbot.', model_settings=model_settings)
    result = await agent.run('What is the capital of France?')
    assert result.output == snapshot(
        'The capital of France is Paris. Paris is not only the capital city but also the most populous city in France, known for its significant cultural, political, and economic influence both within the country and globally. It is famous for landmarks such as the Eiffel Tower, the Louvre Museum, and the Notre-Dame Cathedral, among many other historical and architectural treasures.'
    )
    assert result.response.provider_details == {
        'finish_reason': 'max_tokens',
        'additional_model_response_fields': 'test',
    }


async def test_bedrock_unified_service_tier(
    allow_model_requests: None, bedrock_provider: BedrockProvider, mocker: MockerFixture
):
    model = BedrockConverseModel('us.amazon.nova-micro-v1:0', provider=bedrock_provider)
    model_settings = ModelSettings(service_tier='priority')
    agent = Agent(model=model, system_prompt='You are a helpful chatbot.', model_settings=model_settings)

    mock_converse = mocker.patch.object(model.client, 'converse')
    mock_converse.return_value = {
        'output': {'message': {'role': 'assistant', 'content': [{'text': 'hello'}]}},
        'stopReason': 'end_turn',
        'usage': {'inputTokens': 1, 'outputTokens': 1},
        'ResponseMetadata': {'HTTPStatusCode': 200},
    }

    await agent.run('What is the capital of France?')

    _, kwargs = mock_converse.call_args
    assert kwargs['serviceTier'] == {'type': 'priority'}


async def test_bedrock_unified_service_tier_auto_omits(
    allow_model_requests: None, bedrock_provider: BedrockProvider, mocker: MockerFixture
):
    """Top-level `service_tier='auto'` is omitted from the Bedrock request so the server default applies."""
    model = BedrockConverseModel('us.amazon.nova-micro-v1:0', provider=bedrock_provider)
    model_settings = ModelSettings(service_tier='auto')
    agent = Agent(model=model, system_prompt='You are a helpful chatbot.', model_settings=model_settings)

    mock_converse = mocker.patch.object(model.client, 'converse')
    mock_converse.return_value = {
        'output': {'message': {'role': 'assistant', 'content': [{'text': 'hello'}]}},
        'stopReason': 'end_turn',
        'usage': {'inputTokens': 1, 'outputTokens': 1},
        'ResponseMetadata': {'HTTPStatusCode': 200},
    }

    await agent.run('What is the capital of France?')

    _, kwargs = mock_converse.call_args
    assert 'serviceTier' not in kwargs


@pytest.mark.parametrize(
    ('model_name', 'citations', 'expected'),
    [
        pytest.param(
            'us.anthropic.claude-sonnet-4-5-20250929-v1:0',
            False,
            {'name': 'Document 1', 'format': 'txt', 'source': {'bytes': b'Dummy TXT file\n'}},
            id='claude-not-asked',
        ),
        pytest.param(
            'us.anthropic.claude-sonnet-4-5-20250929-v1:0',
            True,
            {
                'name': 'Document 1',
                'format': 'txt',
                'source': {'text': 'Dummy TXT file\n'},
                'citations': {'enabled': True},
            },
            id='claude-asked',
        ),
        # Models without citation support reject a request that enables citations, so the setting is ignored.
        pytest.param(
            'us.amazon.nova-pro-v1:0',
            True,
            {'name': 'Document 1', 'format': 'txt', 'source': {'bytes': b'Dummy TXT file\n'}},
            id='nova-asked',
        ),
    ],
)
async def test_bedrock_citations_request_setting(
    allow_model_requests: None,
    bedrock_provider: BedrockProvider,
    mocker: MockerFixture,
    text_document_content: BinaryContent,
    model_name: str,
    citations: bool,
    expected: dict[str, Any],
) -> None:
    """The shared setting is forwarded on Bedrock document blocks only when enabled and the model supports it.

    Unit test: pins the document block sent, including the not-asked and unsupported-model cases no recording has.
    """
    model = BedrockConverseModel(model_name, provider=bedrock_provider)
    mock_converse = mocker.patch.object(model.client, 'converse')
    mock_converse.return_value = {
        'output': {'message': {'role': 'assistant', 'content': [{'text': 'The document is a test.'}]}},
        'stopReason': 'end_turn',
        'usage': {'inputTokens': 5, 'outputTokens': 6},
        'ResponseMetadata': {'HTTPStatusCode': 200},
    }

    # An explicit `max_tokens` keeps the plain `Converse` call the mock patches.
    await Agent(model, model_settings=ModelSettings(citations=citations, max_tokens=1024)).run(
        ['What is in this document?', text_document_content]
    )

    assert mock_converse.call_args.kwargs['messages'][0]['content'][1]['document'] == expected


async def test_bedrock_citations_off_for_structured_output(
    allow_model_requests: None, bedrock_provider: BedrockProvider, text_document_content: BinaryContent
) -> None:
    """The shared setting doesn't turn on citations when the output isn't text.

    Anthropic models write their `<cite>` markup into tool output, as checked live. Unit test: it pins the request.
    """
    model = BedrockConverseModel('us.anthropic.claude-sonnet-4-5-20250929-v1:0', provider=bedrock_provider)
    _, bedrock_messages = await model._map_messages(  # pyright: ignore[reportPrivateUsage]
        [ModelRequest(parts=[UserPromptPart(content=['What is in this document?', text_document_content])])],
        ModelRequestParameters(output_mode='tool', allow_text_output=False),
        BedrockModelSettings(citations=True),
    )
    assert bedrock_messages[0]['content'][1] == {
        'document': {'name': 'Document 1', 'format': 'txt', 'source': {'bytes': b'Dummy TXT file\n'}}
    }


@pytest.mark.parametrize(
    'tool_choice',
    [pytest.param('required', id='required'), pytest.param(['save_summary'], id='named-tool')],
)
async def test_bedrock_citations_with_forced_tool_raises(
    allow_model_requests: None,
    bedrock_provider: BedrockProvider,
    text_document_content: BinaryContent,
    tool_choice: Literal['required'] | list[str],
) -> None:
    """With a forced tool call, Anthropic models write their `<cite>` markup into the tool's arguments, so it's an error.

    A request with no document is unchanged by the setting, so it's allowed.
    Checked live: 3 of 3 forced calls got the markup with citations on, none without. Unit test: no request is sent.
    """
    model = BedrockConverseModel('us.anthropic.claude-sonnet-4-5-20250929-v1:0', provider=bedrock_provider)
    parameters = ModelRequestParameters(function_tools=[ToolDefinition(name='save_summary')], allow_text_output=True)
    settings = BedrockModelSettings(citations=True, tool_choice=tool_choice)

    with pytest.raises(UserError, match="`Citations\\(\\)` can't be used with a `tool_choice` that forces a tool call"):
        await model._map_messages(  # pyright: ignore[reportPrivateUsage]
            [ModelRequest(parts=[UserPromptPart(content=['Summarise the policy.', text_document_content])])],
            parameters,
            settings,
        )

    _, messages = await model._map_messages(  # pyright: ignore[reportPrivateUsage]
        [ModelRequest(parts=[UserPromptPart(content='Summarise the policy.')])], parameters, settings
    )
    assert messages == [{'role': 'user', 'content': [{'text': 'Summarise the policy.'}]}]


async def test_bedrock_citations_for_uploaded_document(
    allow_model_requests: None, bedrock_provider: BedrockProvider, mocker: MockerFixture
) -> None:
    """Bedrock rejects citations on a document read from S3, so the shared setting leaves them off.

    Unit test: replaying a recording would need a real S3 object in the bucket. The rejection was checked live:
    'S3 as a document source is not allowed when citations are enabled'.
    """
    model = BedrockConverseModel('us.anthropic.claude-sonnet-4-5-20250929-v1:0', provider=bedrock_provider)
    mock_converse = mocker.patch.object(model.client, 'converse')
    mock_converse.return_value = {
        'output': {'message': {'role': 'assistant', 'content': [{'text': 'The document is a test.'}]}},
        'stopReason': 'end_turn',
        'usage': {'inputTokens': 5, 'outputTokens': 6},
        'ResponseMetadata': {'HTTPStatusCode': 200},
    }

    # An explicit `max_tokens` keeps the plain `Converse` call the mock patches.
    await Agent(model, model_settings=ModelSettings(citations=True, max_tokens=1024)).run(
        [
            'What is in this document?',
            UploadedFile(file_id='s3://bucket/report.pdf', provider_name='bedrock', media_type='application/pdf'),
        ]
    )

    assert mock_converse.call_args.kwargs['messages'][0]['content'][1]['document'] == {
        'name': 'Document 1',
        'format': 'pdf',
        'source': {'s3Location': {'uri': 's3://bucket/report.pdf'}},
    }


async def test_bedrock_citations_rejects_non_utf8_text_document(
    allow_model_requests: None, bedrock_provider: BedrockProvider, mocker: MockerFixture
) -> None:
    """Citations require text documents to be sent as UTF-8 text, rather than opaque bytes.

    Unit test: the error is raised before any request is sent.
    """
    model = BedrockConverseModel('us.anthropic.claude-sonnet-4-5-20250929-v1:0', provider=bedrock_provider)
    mock_converse = mocker.patch.object(model.client, 'converse')

    with pytest.raises(UserError, match='Bedrock citations require UTF-8 text documents'):
        await Agent(model, model_settings=ModelSettings(citations=True)).run(
            ['What is in this document?', BinaryContent(data=b'\xff', media_type='text/plain')]
        )

    mock_converse.assert_not_called()


async def test_bedrock_citations_ignores_unsupported_document_format(
    allow_model_requests: None, bedrock_provider: BedrockProvider, mocker: MockerFixture
) -> None:
    """Bedrock document citations support TXT and PDF only; other formats remain ordinary documents.

    Unit test: no recording sends a document other than TXT or PDF with citations on.
    """
    model = BedrockConverseModel('us.anthropic.claude-sonnet-4-5-20250929-v1:0', provider=bedrock_provider)
    mock_converse = mocker.patch.object(model.client, 'converse')
    mock_converse.return_value = {
        'output': {'message': {'role': 'assistant', 'content': [{'text': 'Done.'}]}},
        'stopReason': 'end_turn',
        'usage': {'inputTokens': 1, 'outputTokens': 1, 'totalTokens': 2},
        'ResponseMetadata': {'HTTPStatusCode': 200},
    }

    # An explicit `max_tokens` keeps the plain `Converse` call the mock patches.
    await Agent(model, model_settings=ModelSettings(citations=True, max_tokens=1024)).run(
        ['What is in this document?', BinaryContent(data=b'column\nvalue\n', media_type='text/csv')]
    )

    assert mock_converse.call_args.kwargs['messages'][0]['content'][1]['document'] == {
        'name': 'Document 1',
        'format': 'csv',
        'source': {'bytes': b'column\nvalue\n'},
    }


def _tool_return_documents_history() -> list[ModelMessage]:
    return [
        ModelRequest(parts=[UserPromptPart(content='Show me the reports.')]),
        ModelResponse(parts=[ToolCallPart(tool_name='get_reports', args={}, tool_call_id='tool-1')]),
        ModelRequest(
            parts=[
                ToolReturnPart(
                    tool_name='get_reports',
                    tool_call_id='tool-1',
                    content=[
                        BinaryContent(data=b'inline report', media_type='text/plain', identifier='inline-report'),
                        UploadedFile(
                            file_id='s3://bucket/uploaded.txt',
                            provider_name='bedrock',
                            identifier='uploaded-report',
                        ),
                    ],
                )
            ]
        ),
    ]


async def test_bedrock_tool_return_documents_without_citation_support(bedrock_provider: BedrockProvider) -> None:
    """Tool-return documents stay ordinary tool output on models that don't support citations.

    Unit test: pins the request body for a model no citation recording uses.
    """
    model = BedrockConverseModel('us.amazon.nova-pro-v1:0', provider=bedrock_provider)

    _, bedrock_messages = await model._map_messages(  # pyright: ignore[reportPrivateUsage]
        model.prepare_messages(_tool_return_documents_history()),
        ModelRequestParameters(),
        BedrockModelSettings(citations=True),
    )

    # Documents sit inside the tool result or follow it in the same turn.
    tool_result, *after_tool_result = bedrock_messages[2]['content']
    assert 'toolResult' in tool_result
    blocks = [*tool_result['toolResult']['content'], *after_tool_result]
    documents = [block['document'] for block in blocks if 'document' in block]
    assert len(documents) == 2
    assert not any('citations' in document for document in documents)


async def test_bedrock_tool_return_document_citations_request(bedrock_provider: BedrockProvider) -> None:
    """Tool-return documents get citations like user-prompt documents on models that support them.

    Unit test: the recorded `test_bedrock_tool_return_document_citations` can't match on the body, so this pins it.
    """
    model = BedrockConverseModel('us.anthropic.claude-sonnet-4-5-20250929-v1:0', provider=bedrock_provider)

    _, bedrock_messages = await model._map_messages(  # pyright: ignore[reportPrivateUsage]
        model.prepare_messages(_tool_return_documents_history()),
        ModelRequestParameters(),
        BedrockModelSettings(citations=True),
    )

    assert bedrock_messages[2] == snapshot(
        {
            'role': 'user',
            'content': [
                {
                    'toolResult': {
                        'toolUseId': 'tool-1',
                        'content': [
                            {
                                'document': {
                                    'name': 'Document 1',
                                    'format': 'txt',
                                    'source': {'text': 'inline report'},
                                    'citations': {'enabled': True},
                                }
                            },
                            {
                                'document': {
                                    'name': 'Document 2',
                                    'format': 'txt',
                                    'source': {'s3Location': {'uri': 's3://bucket/uploaded.txt'}},
                                }
                            },
                        ],
                        'status': 'success',
                    }
                }
            ],
        }
    )


async def test_bedrock_usage_with_cached_tokens(
    allow_model_requests: None, bedrock_provider: BedrockProvider, mocker: MockerFixture
):
    """Mocked because synthetic fields are needed to isolate the internal usage mapping."""
    model = BedrockConverseModel('us.anthropic.claude-sonnet-4-5-20250929-v1:0', provider=bedrock_provider)
    agent = Agent(model=model)

    stream_bedrock_converse_mock(mocker, model.client)
    mock_converse = mocker.patch.object(model.client, 'converse')
    mock_converse.return_value = {
        'output': {'message': {'role': 'assistant', 'content': [{'text': 'hello'}]}},
        'stopReason': 'end_turn',
        'usage': {
            'inputTokens': 13,
            'outputTokens': 5,
            'totalTokens': 1529,
            'cacheReadInputTokens': 1504,
            'cacheWriteInputTokens': 7,
            'cacheDetails': [],
            'futureBillableTokens': 11,
        },
        'ResponseMetadata': {'HTTPStatusCode': 200},
    }

    result = await agent.run('hello')

    assert result.output == 'hello'
    assert result.usage == snapshot(
        RunUsage(
            input_tokens=1524,
            cache_write_tokens=7,
            cache_read_tokens=1504,
            output_tokens=5,
            requests=1,
            details={'futureBillableTokens': 11},
            cost=Decimal('0.000650595'),
        )
    )


async def test_bedrock_stream_usage_with_cached_tokens(
    allow_model_requests: None, bedrock_provider: BedrockProvider, mocker: MockerFixture
):
    """Mocked because synthetic stream metadata is needed to isolate the internal usage mapping."""
    model = BedrockConverseModel('us.anthropic.claude-sonnet-4-5-20250929-v1:0', provider=bedrock_provider)
    agent = Agent(model=model)

    def _stream() -> Iterator[dict[str, Any]]:
        yield {'messageStart': {'role': 'assistant'}}
        yield {'contentBlockDelta': {'contentBlockIndex': 0, 'delta': {'text': 'hello'}}}
        yield {'contentBlockStop': {'contentBlockIndex': 0}}
        yield {'messageStop': {'stopReason': 'end_turn'}}
        yield {
            'metadata': {
                'usage': {
                    'inputTokens': 13,
                    'outputTokens': 5,
                    'totalTokens': 1529,
                    'cacheReadInputTokens': 1504,
                    'cacheWriteInputTokens': 7,
                    'cacheDetails': [],
                    'futureBillableTokens': 11,
                }
            }
        }

    mock_converse_stream = mocker.patch.object(model.client, 'converse_stream')
    mock_converse_stream.return_value = {
        'stream': _stream(),
        'ResponseMetadata': {'RequestId': 'stub'},
    }

    async with agent.run_stream('hello') as result:
        assert await result.get_output() == 'hello'

    assert result.usage == snapshot(
        RunUsage(
            input_tokens=1524,
            cache_write_tokens=7,
            cache_read_tokens=1504,
            output_tokens=5,
            requests=1,
            details={'futureBillableTokens': 11},
            cost=Decimal('0.000650595'),
        )
    )


_BEDROCK_GUARDRAIL_TRACE: dict[str, Any] = {'guardrail': {'modelOutput': ['blocked']}}
_BEDROCK_EMPTY_TRACE: dict[str, Any] = {}


@pytest.mark.parametrize('trace', [_BEDROCK_GUARDRAIL_TRACE, _BEDROCK_EMPTY_TRACE])
async def test_bedrock_trace(
    allow_model_requests: None,
    bedrock_provider: BedrockProvider,
    mocker: MockerFixture,
    trace: dict[str, Any],
):
    """Mocked because a guardrail trace requires a guardrail-configured Bedrock account."""
    model = BedrockConverseModel('us.amazon.nova-micro-v1:0', provider=bedrock_provider)
    agent = Agent(model=model)

    mock_converse = mocker.patch.object(model.client, 'converse')
    mock_converse.return_value = {
        'output': {'message': {'role': 'assistant', 'content': [{'text': 'hello'}]}},
        'stopReason': 'guardrail_intervened',
        'usage': {'inputTokens': 1, 'outputTokens': 1},
        'trace': trace,
        'ResponseMetadata': {'HTTPStatusCode': 200},
    }

    result = await agent.run('hello')

    message = cast(ModelResponse, result.all_messages()[-1])
    assert message.provider_details == {
        'finish_reason': 'guardrail_intervened',
        'trace': trace,
    }
    assert message.finish_reason == 'content_filter'


@pytest.mark.parametrize('trace', [_BEDROCK_GUARDRAIL_TRACE, _BEDROCK_EMPTY_TRACE])
async def test_bedrock_trace_streamed(
    allow_model_requests: None,
    bedrock_provider: BedrockProvider,
    mocker: MockerFixture,
    trace: dict[str, Any],
):
    """Mocked because a guardrail trace requires a guardrail-configured Bedrock account."""
    model = BedrockConverseModel('us.amazon.nova-micro-v1:0', provider=bedrock_provider)
    agent = Agent(model=model)

    def _stream() -> Iterator[dict[str, Any]]:
        yield {'messageStart': {'role': 'assistant'}}
        yield {'contentBlockDelta': {'contentBlockIndex': 0, 'delta': {'text': 'hello'}}}
        yield {'contentBlockStop': {'contentBlockIndex': 0}}
        yield {'messageStop': {'stopReason': 'guardrail_intervened'}}
        yield {
            'metadata': {
                'usage': {'inputTokens': 1, 'outputTokens': 1},
                'trace': trace,
            }
        }

    mock_converse_stream = mocker.patch.object(model.client, 'converse_stream')
    mock_converse_stream.return_value = {
        'stream': _stream(),
        'ResponseMetadata': {'RequestId': 'stub'},
    }

    async with agent.run_stream('hello') as result:
        assert await result.get_output() == 'hello'

    message = cast(ModelResponse, result.all_messages()[-1])
    assert message.provider_details == {
        'finish_reason': 'guardrail_intervened',
        'trace': trace,
    }
    assert message.finish_reason == 'content_filter'


async def test_bedrock_trace_streamed_metadata_before_stop(
    allow_model_requests: None, bedrock_provider: BedrockProvider, mocker: MockerFixture
):
    """Mocked because a guardrail trace requires a guardrail-configured Bedrock account."""
    model = BedrockConverseModel('us.amazon.nova-micro-v1:0', provider=bedrock_provider)
    agent = Agent(model=model)

    def _stream() -> Iterator[dict[str, Any]]:
        yield {'messageStart': {'role': 'assistant'}}
        yield {'contentBlockDelta': {'contentBlockIndex': 0, 'delta': {'text': 'hello'}}}
        yield {'contentBlockStop': {'contentBlockIndex': 0}}
        yield {
            'metadata': {
                'usage': {'inputTokens': 1, 'outputTokens': 1},
                'trace': _BEDROCK_GUARDRAIL_TRACE,
            }
        }
        yield {'messageStop': {'stopReason': 'guardrail_intervened'}}

    mock_converse_stream = mocker.patch.object(model.client, 'converse_stream')
    mock_converse_stream.return_value = {
        'stream': _stream(),
        'ResponseMetadata': {'RequestId': 'stub'},
    }

    async with agent.run_stream('hello') as result:
        assert await result.get_output() == 'hello'

    message = cast(ModelResponse, result.all_messages()[-1])
    assert message.provider_details == {
        'finish_reason': 'guardrail_intervened',
        'trace': _BEDROCK_GUARDRAIL_TRACE,
    }
    assert message.finish_reason == 'content_filter'


async def test_bedrock_citation_response_mapping(bedrock_provider: BedrockProvider) -> None:
    """Bedrock maps list-valued `sourceContent` to public source excerpts.

    Unit test: no recorded Bedrock answer has several `sourceContent` items or a web location.
    """
    text = 'The policy allows thirty days for returns.'
    citations = [
        {
            'title': 'Returns policy',
            'source': 'Document 1',
            'sourceContent': [
                {'text': 'Returns are accepted within thirty days.'},
                {'text': 'Proof of purchase is required.'},
            ],
            'location': {'documentChar': {'documentIndex': 0, 'start': 0, 'end': 39}},
        },
        {'title': 'Pydantic AI', 'location': {'web': {'url': 'https://ai.pydantic.dev'}}},
    ]
    model = BedrockConverseModel('us.anthropic.claude-sonnet-4-5-20250929-v1:0', provider=bedrock_provider)
    response = await model._process_response(  # pyright: ignore[reportPrivateUsage]
        cast(
            Any,
            {
                'output': {
                    'message': {
                        'role': 'assistant',
                        'content': [{'citationsContent': {'content': [{'text': text}], 'citations': citations}}],
                    }
                },
                'stopReason': 'end_turn',
                'usage': {'inputTokens': 10, 'outputTokens': 9, 'totalTokens': 19},
                'ResponseMetadata': {'HTTPStatusCode': 200},
            },
        )
    )

    assert response.parts == [
        TextPart(
            text,
            provider_name='bedrock',
            provider_details={'citations': citations},
            citations=[
                Citation(
                    sources=[
                        DocumentCitationSource(
                            title='Returns policy',
                            excerpts=[
                                'Returns are accepted within thirty days.',
                                'Proof of purchase is required.',
                            ],
                        ),
                        WebCitationSource(
                            url='https://ai.pydantic.dev',
                            title='Pydantic AI',
                        ),
                    ],
                    anchor=ContentCitationAnchor(start=0, end=len(text)),
                )
            ],
        )
    ]


_RETURNS_POLICY_CITATION = {
    'title': 'Returns policy',
    'location': {'documentChar': {'documentIndex': 0, 'start': 0, 'end': 39}},
}


@pytest.mark.parametrize(
    'citations_content,expected',
    [
        # Sent back, the empty text would be rejected.
        pytest.param({'content': [], 'citations': [_RETURNS_POLICY_CITATION]}, None, id='citation-without-text'),
        pytest.param(
            {'content': [{'text': 'No citation.'}], 'citations': []},
            TextPart('No citation.'),
            id='text-without-citation',
        ),
        pytest.param(
            {'content': [{'text': 'Empty citation.'}], 'citations': [cast(dict[str, Any], {})]},
            TextPart('Empty citation.'),
            id='citation-without-source-fields',
        ),
        pytest.param({'content': [], 'citations': []}, None, id='empty'),
    ],
)
async def test_bedrock_partial_citation_block(
    bedrock_provider: BedrockProvider, citations_content: dict[str, Any], expected: TextPart | None
) -> None:
    """A citations block without citations keeps its text, and one without text makes no part.

    Unit test: these degenerate blocks are synthetic, as no recorded Bedrock answer has one.
    """
    model = BedrockConverseModel('us.anthropic.claude-sonnet-4-5-20250929-v1:0', provider=bedrock_provider)
    response = await model._process_response(  # pyright: ignore[reportPrivateUsage]
        cast(
            Any,
            {
                'output': {'message': {'role': 'assistant', 'content': [{'citationsContent': citations_content}]}},
                'stopReason': 'end_turn',
                'usage': {'inputTokens': 10, 'outputTokens': 9, 'totalTokens': 19},
                'ResponseMetadata': {'HTTPStatusCode': 200},
            },
        )
    )

    assert response.parts == ([expected] if expected else [])


async def test_bedrock_stream_empty_citation_mapping(
    allow_model_requests: None, bedrock_provider: BedrockProvider, mocker: MockerFixture
) -> None:
    """A streamed citation block without text makes no part, like a non-streamed one.

    Unit test: no recorded Bedrock stream has a citation block without text.
    """
    model = BedrockConverseModel('us.anthropic.claude-sonnet-4-5-20250929-v1:0', provider=bedrock_provider)

    def _stream() -> Iterator[dict[str, Any]]:
        yield {'messageStart': {'role': 'assistant'}}
        yield {'contentBlockDelta': {'contentBlockIndex': 0, 'delta': {'citation': _RETURNS_POLICY_CITATION}}}
        yield {'contentBlockStop': {'contentBlockIndex': 0}}
        yield {'messageStop': {'stopReason': 'end_turn'}}

    mock_converse_stream = mocker.patch.object(model.client, 'converse_stream')
    mock_converse_stream.return_value = {'stream': _stream(), 'ResponseMetadata': {'RequestId': 'stub'}}

    async with model.request_stream(
        [ModelRequest.user_text_prompt('What is the return window?')], None, ModelRequestParameters()
    ) as stream:
        async for _ in stream:
            pass

    assert stream.get().parts == []


async def test_bedrock_model_service_tier(allow_model_requests: None, bedrock_provider: BedrockProvider):
    model = BedrockConverseModel('us.amazon.nova-micro-v1:0', provider=bedrock_provider)
    model_settings = BedrockModelSettings(bedrock_service_tier={'type': 'flex'})
    agent = Agent(model=model, system_prompt='You are a helpful chatbot.', model_settings=model_settings)
    result = await agent.run('What is the capital of France?')
    assert result.output == snapshot(
        'The capital of France is Paris. Paris is not only the capital city but also the most populous city in France, known for its significant cultural, political, and economic influence both within the country and globally. It is famous for landmarks such as the Eiffel Tower, the Louvre Museum, and the Notre-Dame Cathedral, among many other historical and architectural treasures.'
    )


async def test_bedrock_model_iter_stream(allow_model_requests: None, bedrock_provider: BedrockProvider):
    model = BedrockConverseModel('us.amazon.nova-micro-v1:0', provider=bedrock_provider)
    agent = Agent(model=model, instructions='You are a helpful chatbot.', model_settings={'top_p': 0.5})

    @agent.tool_plain
    async def get_capital(country: str) -> str:
        """Get the capital of a country.

        Args:
            country: The country name.
        """
        return 'Paris'  # pragma: no cover

    @agent.tool_plain
    async def get_temperature(city: str) -> str:
        """Get the temperature in a city.

        Args:
            city: The city name.
        """
        return '30°C'

    event_parts: list[Any] = []
    async with agent.iter(user_prompt='What is the temperature of the capital of France?') as agent_run:
        async for node in agent_run:
            if Agent.is_model_request_node(node) or Agent.is_call_tools_node(node):
                async with node.stream(agent_run.ctx) as request_stream:
                    async for event in request_stream:
                        event_parts.append(event)

    assert event_parts == snapshot(
        [
            PartStartEvent(index=0, part=TextPart(content='<thinking')),
            FinalResultEvent(tool_name=None, tool_call_id=None),
            PartDeltaEvent(index=0, delta=TextPartDelta(content_delta='> To find')),
            PartDeltaEvent(index=0, delta=TextPartDelta(content_delta=' the temperature')),
            PartDeltaEvent(index=0, delta=TextPartDelta(content_delta=' of the capital of France,')),
            PartDeltaEvent(index=0, delta=TextPartDelta(content_delta=' I need to first')),
            PartDeltaEvent(index=0, delta=TextPartDelta(content_delta=' determine the capital')),
            PartDeltaEvent(index=0, delta=TextPartDelta(content_delta=' of France and')),
            PartDeltaEvent(index=0, delta=TextPartDelta(content_delta=' then get')),
            PartDeltaEvent(index=0, delta=TextPartDelta(content_delta=' the current')),
            PartDeltaEvent(index=0, delta=TextPartDelta(content_delta=' temperature in')),
            PartDeltaEvent(index=0, delta=TextPartDelta(content_delta=' that city. The')),
            PartDeltaEvent(index=0, delta=TextPartDelta(content_delta=' capital of France is Paris')),
            PartDeltaEvent(index=0, delta=TextPartDelta(content_delta='. I')),
            PartDeltaEvent(index=0, delta=TextPartDelta(content_delta=' will use')),
            PartDeltaEvent(index=0, delta=TextPartDelta(content_delta=' the "get_temperature"')),
            PartDeltaEvent(index=0, delta=TextPartDelta(content_delta=' tool to find the current temperature')),
            PartDeltaEvent(index=0, delta=TextPartDelta(content_delta=' in Paris.</')),
            PartDeltaEvent(index=0, delta=TextPartDelta(content_delta='thinking')),
            PartDeltaEvent(index=0, delta=TextPartDelta(content_delta='>\n')),
            PartEndEvent(
                index=0,
                part=TextPart(
                    content='<thinking> To find the temperature of the capital of France, I need to first determine the capital of France and then get the current temperature in that city. The capital of France is Paris. I will use the "get_temperature" tool to find the current temperature in Paris.</thinking>\n'
                ),
                next_part_kind='tool-call',
            ),
            PartStartEvent(
                index=1,
                part=ToolCallPart(tool_name='get_temperature', tool_call_id=IsStr()),
                previous_part_kind='text',
            ),
            PartDeltaEvent(
                index=1,
                delta=ToolCallPartDelta(args_delta='{"city":"Paris"}', tool_call_id=IsStr()),
            ),
            PartEndEvent(
                index=1,
                part=ToolCallPart(tool_name='get_temperature', args='{"city":"Paris"}', tool_call_id=IsStr()),
            ),
            IsInstance(FunctionToolCallEvent),
            FunctionToolResultEvent(
                part=ToolReturnPart(
                    tool_name='get_temperature',
                    content='30°C',
                    tool_call_id=IsStr(),
                    timestamp=IsDatetime(),
                )
            ),
            PartStartEvent(index=0, part=TextPart(content='The')),
            FinalResultEvent(tool_name=None, tool_call_id=None),
            PartDeltaEvent(index=0, delta=TextPartDelta(content_delta=' current temperature in Paris, the')),
            PartDeltaEvent(index=0, delta=TextPartDelta(content_delta=' capital of France,')),
            PartDeltaEvent(index=0, delta=TextPartDelta(content_delta=' is 30°C')),
            PartDeltaEvent(index=0, delta=TextPartDelta(content_delta='.')),
            PartEndEvent(
                index=0, part=TextPart(content='The current temperature in Paris, the capital of France, is 30°C.')
            ),
        ]
    )


@pytest.mark.vcr()
async def test_image_as_binary_content_input(
    allow_model_requests: None, image_content: BinaryContent, bedrock_provider: BedrockProvider
):
    m = BedrockConverseModel('us.amazon.nova-pro-v1:0', provider=bedrock_provider)
    agent = Agent(m, instructions='You are a helpful chatbot.')

    result = await agent.run(['What fruit is in the image?', image_content])
    assert result.output == snapshot(
        'The image features a fruit that is round and has a green skin with brown dots. The fruit is cut in half, revealing its interior, which is also green. Based on the appearance and characteristics, the fruit in the image is a kiwi.'
    )


@pytest.mark.vcr()
async def test_video_as_binary_content_input(
    allow_model_requests: None, video_content: BinaryContent, bedrock_provider: BedrockProvider
):
    m = BedrockConverseModel('us.amazon.nova-pro-v1:0', provider=bedrock_provider)
    agent = Agent(m, instructions='You are a helpful chatbot.')

    result = await agent.run(['Explain me this video', video_content])
    assert result.output == snapshot(
        'The video shows a camera set up on a tripod, pointed at a scenic view of a rocky landscape under a clear sky. The camera remains stationary throughout the video, capturing the same view without any changes.'
    )


@pytest.mark.vcr()
async def test_image_url_input(
    allow_model_requests: None, bedrock_provider: BedrockProvider, disable_ssrf_protection_for_vcr: None
):
    m = BedrockConverseModel('us.amazon.nova-pro-v1:0', provider=bedrock_provider)
    agent = Agent(m, instructions='You are a helpful chatbot.')

    result = await agent.run(
        [
            'What is this vegetable?',
            ImageUrl(url='https://t3.ftcdn.net/jpg/00/85/79/92/360_F_85799278_0BBGV9OAdQDTLnKwAPBCcg1J7QtiieJY.jpg'),
        ]
    )
    assert result.output == snapshot(
        'The image shows a potato. It is oval in shape and has a yellow skin with numerous dark brown patches. These patches are known as lenticels, which are pores that allow the potato to breathe. The potato is a root vegetable that is widely cultivated and consumed around the world. It is a versatile ingredient that can be used in a variety of dishes, including mashed potatoes, fries, and potato salad.'
    )


@pytest.mark.vcr()
async def test_video_url_input(
    allow_model_requests: None, bedrock_provider: BedrockProvider, disable_ssrf_protection_for_vcr: None
):
    m = BedrockConverseModel('us.amazon.nova-pro-v1:0', provider=bedrock_provider)
    agent = Agent(m, instructions='You are a helpful chatbot.')

    result = await agent.run(
        [
            'Explain me this video',
            VideoUrl(url='https://t3.ftcdn.net/jpg/00/85/79/92/small_video.mp4'),
        ]
    )
    assert result.output == snapshot(
        'The video shows a camera set up on a tripod, pointed at a scenic view of a rocky landscape under a clear sky. The camera remains stationary throughout the video, capturing the same view without any changes.'
    )


@pytest.mark.vcr()
async def test_document_url_input(
    allow_model_requests: None, bedrock_provider: BedrockProvider, disable_ssrf_protection_for_vcr: None
):
    m = BedrockConverseModel('anthropic.claude-v2', provider=bedrock_provider)
    agent = Agent(m, instructions='You are a helpful chatbot.')

    document_url = DocumentUrl(url='https://www.w3.org/WAI/ER/tests/xhtml/testfiles/resources/pdf/dummy.pdf')

    result = await agent.run(['What is the main content on this document?', document_url])
    assert result.output == snapshot(
        'Based on the provided XML data, the main content of the document is "Dummy PDF file". This is contained in the <document_content> tag for the document with index="1".'
    )


@pytest.mark.vcr()
async def test_text_document_url_input(
    allow_model_requests: None, bedrock_provider: BedrockProvider, disable_ssrf_protection_for_vcr: None
):
    m = BedrockConverseModel('anthropic.claude-v2', provider=bedrock_provider)
    agent = Agent(m, instructions='You are a helpful chatbot.')

    text_document_url = DocumentUrl(url='https://example-files.online-convert.com/document/txt/example.txt')

    result = await agent.run(['What is the main content on this document?', text_document_url])
    assert result.output == snapshot(
        """\
Based on the text in the <document_content> tag, the main content of this document appears to be:

An example text describing the use of "John Doe" as a placeholder name in legal cases, hospitals, and other contexts where a party's real identity is unknown or needs to be withheld. It provides background on how "John Doe" and "Jane Doe" are commonly used in the United States and Canada for this purpose, in contrast to other English speaking countries that use names like "Joe Bloggs". The text gives examples of using John/Jane Doe for legal cases, unidentified corpses, and as generic names on forms. It also mentions how "Baby Doe" and "Precious Doe" are used for unidentified children.\
"""
    )


async def test_s3_image_url_input(bedrock_provider: BedrockProvider):
    """Test that s3:// image URLs are passed directly to Bedrock API without downloading."""
    model = BedrockConverseModel('us.amazon.nova-pro-v1:0', provider=bedrock_provider)
    image_url = ImageUrl(url='s3://my-bucket/images/test-image.jpg', media_type='image/jpeg')

    req = [
        ModelRequest(parts=[UserPromptPart(content=['What is in this image?', image_url])]),
    ]

    _, bedrock_messages = await model._map_messages(req, ModelRequestParameters(), None)  # type: ignore[reportPrivateUsage]

    assert bedrock_messages == snapshot(
        [
            {
                'role': 'user',
                'content': [
                    {'text': 'What is in this image?'},
                    {
                        'image': {
                            'format': 'jpeg',
                            'source': {'s3Location': {'uri': 's3://my-bucket/images/test-image.jpg'}},
                        }
                    },
                ],
            }
        ]
    )


async def test_s3_video_url_input(bedrock_provider: BedrockProvider):
    """Test that s3:// video URLs are passed directly to Bedrock API."""
    model = BedrockConverseModel('us.amazon.nova-pro-v1:0', provider=bedrock_provider)
    video_url = VideoUrl(url='s3://my-bucket/videos/test-video.mp4', media_type='video/mp4')

    req = [
        ModelRequest(parts=[UserPromptPart(content=['Describe this video', video_url])]),
    ]

    _, bedrock_messages = await model._map_messages(req, ModelRequestParameters(), None)  # type: ignore[reportPrivateUsage]

    assert bedrock_messages == snapshot(
        [
            {
                'role': 'user',
                'content': [
                    {'text': 'Describe this video'},
                    {
                        'video': {
                            'format': 'mp4',
                            'source': {'s3Location': {'uri': 's3://my-bucket/videos/test-video.mp4'}},
                        }
                    },
                ],
            }
        ]
    )


async def test_s3_document_url_input(bedrock_provider: BedrockProvider):
    """Test that s3:// document URLs are passed directly to Bedrock API."""
    model = BedrockConverseModel('anthropic.claude-v2', provider=bedrock_provider)
    document_url = DocumentUrl(url='s3://my-bucket/documents/test-doc.pdf', media_type='application/pdf')

    req = [
        ModelRequest(parts=[UserPromptPart(content=['What is the main content on this document?', document_url])]),
    ]

    _, bedrock_messages = await model._map_messages(req, ModelRequestParameters(), None)  # type: ignore[reportPrivateUsage]

    assert bedrock_messages == snapshot(
        [
            {
                'role': 'user',
                'content': [
                    {'text': 'What is the main content on this document?'},
                    {
                        'document': {
                            'format': 'pdf',
                            'name': 'Document 1',
                            'source': {'s3Location': {'uri': 's3://my-bucket/documents/test-doc.pdf'}},
                        }
                    },
                ],
            }
        ]
    )


async def test_s3_url_with_bucket_owner(bedrock_provider: BedrockProvider):
    """Test that s3:// URLs with bucketOwner parameter are parsed correctly."""
    model = BedrockConverseModel('us.amazon.nova-pro-v1:0', provider=bedrock_provider)
    image_url = ImageUrl(url='s3://my-bucket/images/test-image.jpg?bucketOwner=123456789012', media_type='image/jpeg')

    req = [
        ModelRequest(parts=[UserPromptPart(content=['What is in this image?', image_url])]),
    ]

    _, bedrock_messages = await model._map_messages(req, ModelRequestParameters(), None)  # type: ignore[reportPrivateUsage]

    assert bedrock_messages == snapshot(
        [
            {
                'role': 'user',
                'content': [
                    {'text': 'What is in this image?'},
                    {
                        'image': {
                            'format': 'jpeg',
                            'source': {
                                's3Location': {
                                    'uri': 's3://my-bucket/images/test-image.jpg',
                                    'bucketOwner': '123456789012',
                                }
                            },
                        }
                    },
                ],
            }
        ]
    )


@pytest.mark.vcr()
async def test_text_as_binary_content_input(allow_model_requests: None, bedrock_provider: BedrockProvider):
    m = BedrockConverseModel('us.amazon.nova-pro-v1:0', provider=bedrock_provider)
    agent = Agent(m, instructions='You are a helpful chatbot.')

    text_content = BinaryContent(data=b'This is a test document.', media_type='text/plain')

    result = await agent.run(['What is the main content on this document?', text_content])
    assert result.output == snapshot(
        """\
The document you're referring to appears to be a test document, which means its primary purpose is likely to serve as an example or a placeholder rather than containing substantive content. Test documents are commonly used for various purposes such as:

1. **Software Testing**: To verify that a system can correctly handle, display, or process documents.
2. **Design Mockups**: To illustrate how a document might look in a particular format or style.
3. **Training Materials**: To provide examples for instructional purposes.
4. **Placeholders**: To fill space in a system or application where real content will eventually be placed.

Since this is a test document, it probably doesn't contain any meaningful or specific information beyond what is necessary to serve its testing purpose. If you have specific questions about the format, structure, or any particular element within the document, feel free to ask!\
"""
    )


async def test_map_user_prompt_with_text_content_input(allow_model_requests: None, bedrock_provider: BedrockProvider):
    model = BedrockConverseModel('us.amazon.nova-pro-v1:0', provider=bedrock_provider)
    m = await model._map_user_prompt(  # pyright: ignore[reportPrivateUsage]
        part=UserPromptPart(
            content=[
                'What is the main content on this document?',
                TextContent(content='This is a test document.', metadata={'format': 'plain_text'}),
            ]
        ),
        document_count=count(1),
        supports_prompt_caching=False,
        prior_messages=[],
    )
    assert m == snapshot(
        [
            {
                'role': 'user',
                'content': [
                    {'text': 'What is the main content on this document?'},
                    {'text': 'This is a test document.'},
                ],
            }
        ]
    )


@pytest.mark.vcr()
async def test_bedrock_model_instructions(allow_model_requests: None, bedrock_provider: BedrockProvider):
    m = BedrockConverseModel('us.amazon.nova-pro-v1:0', provider=bedrock_provider)

    def instructions() -> str:
        return 'You are a helpful assistant.'

    agent = Agent(m, instructions=instructions)

    result = await agent.run('What is the capital of France?')
    assert result.all_messages() == snapshot(
        [
            ModelRequest(
                parts=[UserPromptPart(content='What is the capital of France?', timestamp=IsDatetime())],
                timestamp=IsDatetime(),
                instructions='You are a helpful assistant.',
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
            ModelResponse(
                parts=[
                    TextPart(
                        content='The capital of France is Paris. Paris is not only the political and economic hub of the country but also a major center for culture, fashion, art, and tourism. It is renowned for its rich history, iconic landmarks such as the Eiffel Tower, Notre-Dame Cathedral, and the Louvre Museum, as well as its influence on global culture and cuisine.'
                    )
                ],
                usage=RequestUsage(input_tokens=13, output_tokens=71, cost=Decimal('0.0002376')),
                model_name='us.amazon.nova-pro-v1:0',
                model_id='bedrock:us.amazon.nova-pro-v1:0',
                timestamp=IsDatetime(),
                provider_name='bedrock',
                provider_url='https://bedrock-runtime.us-east-1.amazonaws.com',
                provider_details={'finish_reason': 'end_turn'},
                finish_reason='stop',
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
        ]
    )


@pytest.mark.vcr()
async def test_bedrock_empty_system_prompt(allow_model_requests: None, bedrock_provider: BedrockProvider):
    m = BedrockConverseModel('us.amazon.nova-micro-v1:0', provider=bedrock_provider)
    agent = Agent(m)
    result = await agent.run('What is the capital of France?')
    assert result.output == snapshot(
        'The capital of France is Paris. Paris, officially known as "Ville de Paris," is not only the capital city but also the most populous city in France. It is located in the northern central part of the country along the Seine River. Paris is a major global city, renowned for its cultural, political, economic, and social influence. It is famous for its landmarks such as the Eiffel Tower, the Louvre Museum, Notre-Dame Cathedral, and the Champs-Élysées, among many other historic and modern attractions. The city has played a significant role in the history of art, fashion, gastronomy, and science.'
    )


@pytest.mark.vcr()
async def test_bedrock_multiple_documents_in_history(
    allow_model_requests: None, bedrock_provider: BedrockProvider, document_content: BinaryContent
):
    m = BedrockConverseModel(model_name='us.anthropic.claude-3-7-sonnet-20250219-v1:0', provider=bedrock_provider)
    agent = Agent(model=m)

    result = await agent.run(
        'What is in the documents?',
        message_history=[
            ModelRequest(
                parts=[UserPromptPart(content=['Here is a PDF document: ', document_content])], timestamp=IsDatetime()
            ),
            ModelResponse(parts=[TextPart(content='foo bar')]),
            ModelRequest(
                parts=[UserPromptPart(content=['Here is another PDF document: ', document_content])],
                timestamp=IsDatetime(),
            ),
            ModelResponse(parts=[TextPart(content='foo bar 2')]),
        ],
    )

    assert result.output == snapshot(
        'Based on the documents you\'ve shared, both Document 1.pdf and Document 2.pdf contain the text "Dummy PDF file". These appear to be placeholder or sample PDF documents rather than files with substantial content.'
    )


def _bedrock_tool_result_media_kinds(cassette: Cassette) -> set[str]:
    """Collect the media-block kinds (`image`, `document`, `video`) that rode *inside* a `toolResult`'s
    content across every recorded request in `cassette`.

    A kind present here means the adapter delivered the file inside the `toolResult` rather than
    sibling-splitting it (a placeholder `text` in the `toolResult` plus a separate file block).
    """
    kinds: set[str] = set()
    for request in cassette.requests:
        data: dict[str, Any] = request_json(request)
        messages: list[dict[str, Any]] = data.get('messages', [])
        for message in messages:
            content: list[dict[str, Any]] = message.get('content', [])
            for block in content:
                tool_result: dict[str, Any] | None = block.get('toolResult')
                if not tool_result:
                    continue
                inner_blocks: list[dict[str, Any]] = tool_result.get('content', [])
                for inner in inner_blocks:
                    kinds.update(k for k in ('image', 'document', 'video') if k in inner)
    return kinds


@pytest.mark.vcr()
@pytest.mark.parametrize(
    ('model_name', 'file_kind'),
    [
        pytest.param('us.meta.llama4-maverick-17b-instruct-v1:0', 'document', id='meta_document'),
        pytest.param('us.meta.llama4-maverick-17b-instruct-v1:0', 'image', id='meta_image'),
        pytest.param('us.mistral.pixtral-large-2502-v1:0', 'document', id='mistral_document'),
    ],
)
async def test_bedrock_media_kind_delivered_in_tool_result(
    allow_model_requests: None,
    bedrock_provider: BedrockProvider,
    document_content: BinaryContent,
    image_content: BinaryContent,
    model_name: str,
    file_kind: str,
    vcr: Cassette,
):
    """A supported media kind returned from a tool is delivered *inside* the `toolResult`, not sibling-split.

    Pins the corrected `bedrock_supported_media_kinds_in_tool_returns` values verified live against Bedrock:
    Meta Llama accepts both images and documents inside a `toolResult`, and Mistral (pixtral) accepts
    documents there. When a kind is in the family's supported set the adapter must place the file block
    inside `toolResult.content` rather than emitting a `See file` placeholder plus a sibling block.
    """
    m = BedrockConverseModel(model_name, provider=bedrock_provider)
    agent = Agent(m)

    file = image_content if file_kind == 'image' else document_content

    @agent.tool_plain
    def get_file() -> BinaryContent:
        return file

    result = await agent.run('Call the `get_file` tool, then briefly describe what you received.')
    assert result.output

    # The file rode inside the `toolResult`, and no sibling-split placeholder was emitted.
    assert file_kind in _bedrock_tool_result_media_kinds(vcr)
    for request in vcr.requests:
        assert 'See file' not in json.dumps(request_json(request))


async def test_bedrock_model_thinking_part_deepseek(allow_model_requests: None, bedrock_provider: BedrockProvider):
    m = BedrockConverseModel('us.deepseek.r1-v1:0', provider=bedrock_provider)
    agent = Agent(m)

    result = await agent.run('How do I cross the street?')
    assert result.all_messages() == snapshot(
        [
            ModelRequest(
                parts=[UserPromptPart(content='How do I cross the street?', timestamp=IsDatetime())],
                timestamp=IsDatetime(),
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
            ModelResponse(
                parts=[TextPart(content=IsStr()), ThinkingPart(content=IsStr())],
                usage=RequestUsage(input_tokens=12, output_tokens=693, cost=Decimal('0.0037584')),
                model_name='us.deepseek.r1-v1:0',
                model_id='bedrock:us.deepseek.r1-v1:0',
                timestamp=IsDatetime(),
                provider_name='bedrock',
                provider_url='https://bedrock-runtime.us-east-1.amazonaws.com',
                provider_details={'finish_reason': 'end_turn'},
                finish_reason='stop',
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
        ]
    )

    result = await agent.run(
        'Considering the way to cross the street, analogously, how do I cross the river?',
        message_history=result.all_messages(),
    )
    assert result.new_messages() == snapshot(
        [
            ModelRequest(
                parts=[
                    UserPromptPart(
                        content='Considering the way to cross the street, analogously, how do I cross the river?',
                        timestamp=IsDatetime(),
                    )
                ],
                timestamp=IsDatetime(),
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
            ModelResponse(
                parts=[TextPart(content=IsStr()), ThinkingPart(content=IsStr())],
                usage=RequestUsage(input_tokens=33, output_tokens=907, cost=Decimal('0.00494235')),
                model_name='us.deepseek.r1-v1:0',
                model_id='bedrock:us.deepseek.r1-v1:0',
                timestamp=IsDatetime(),
                provider_name='bedrock',
                provider_url='https://bedrock-runtime.us-east-1.amazonaws.com',
                provider_details={'finish_reason': 'end_turn'},
                finish_reason='stop',
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
        ]
    )


async def test_bedrock_model_thinking_part_anthropic(allow_model_requests: None, bedrock_provider: BedrockProvider):
    m = BedrockConverseModel(
        'us.anthropic.claude-sonnet-4-20250514-v1:0',
        provider=bedrock_provider,
        settings=BedrockModelSettings(
            bedrock_additional_model_requests_fields={
                'thinking': {'type': 'enabled', 'budget_tokens': 1024},
            }
        ),
    )
    agent = Agent(m)

    result = await agent.run('How do I cross the street?')
    assert result.all_messages() == snapshot(
        [
            ModelRequest(
                parts=[UserPromptPart(content='How do I cross the street?', timestamp=IsDatetime())],
                timestamp=IsDatetime(),
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
            ModelResponse(
                parts=[
                    ThinkingPart(
                        content=IsStr(),
                        signature=IsStr(),
                        provider_name='bedrock',
                    ),
                    TextPart(content=IsStr()),
                ],
                usage=RequestUsage(input_tokens=42, output_tokens=313, cost=Decimal('0.004821')),
                model_name='us.anthropic.claude-sonnet-4-20250514-v1:0',
                model_id='bedrock:us.anthropic.claude-sonnet-4-20250514-v1:0',
                timestamp=IsDatetime(),
                provider_name='bedrock',
                provider_url='https://bedrock-runtime.us-east-1.amazonaws.com',
                canonical_system='anthropic',
                provider_details={'finish_reason': 'end_turn'},
                finish_reason='stop',
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
        ]
    )

    result = await agent.run(
        'Considering the way to cross the street, analogously, how do I cross the river?',
        message_history=result.all_messages(),
    )
    assert result.new_messages() == snapshot(
        [
            ModelRequest(
                parts=[
                    UserPromptPart(
                        content='Considering the way to cross the street, analogously, how do I cross the river?',
                        timestamp=IsDatetime(),
                    )
                ],
                timestamp=IsDatetime(),
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
            ModelResponse(
                parts=[
                    ThinkingPart(
                        content=IsStr(),
                        signature=IsStr(),
                        provider_name='bedrock',
                    ),
                    IsInstance(TextPart),
                ],
                usage=RequestUsage(input_tokens=334, output_tokens=432, cost=Decimal('0.007482')),
                model_name='us.anthropic.claude-sonnet-4-20250514-v1:0',
                model_id='bedrock:us.anthropic.claude-sonnet-4-20250514-v1:0',
                timestamp=IsDatetime(),
                provider_name='bedrock',
                provider_url='https://bedrock-runtime.us-east-1.amazonaws.com',
                canonical_system='anthropic',
                provider_details={'finish_reason': 'end_turn'},
                finish_reason='stop',
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
        ]
    )


async def test_bedrock_model_thinking_part_anthropic_legacy(
    allow_model_requests: None, bedrock_provider: BedrockProvider
):
    """Multi-turn thinking on pre-4.6 Claude via the unified `thinking` setting.

    Sibling to `test_bedrock_model_thinking_part_anthropic_adaptive`. Proves the
    legacy `{'type': 'enabled', 'budget_tokens': N}` translation path works
    end-to-end on a non-adaptive model (Sonnet 4.5) when the user passes the
    unified `thinking=True` setting (rather than the manual
    `bedrock_additional_model_requests_fields` workaround the existing
    `test_bedrock_model_thinking_part_anthropic` covers).
    """
    m = BedrockConverseModel(
        'us.anthropic.claude-sonnet-4-5-20250929-v1:0',
        provider=bedrock_provider,
        settings=BedrockModelSettings(thinking=True),
    )
    agent = Agent(m)

    result = await agent.run('How do I cross the street?')
    assert result.all_messages() == snapshot(
        [
            ModelRequest(
                parts=[UserPromptPart(content='How do I cross the street?', timestamp=IsDatetime())],
                timestamp=IsDatetime(),
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
            ModelResponse(
                parts=[
                    ThinkingPart(
                        content='This is a straightforward safety question about crossing the street. I should provide practical, helpful advice for pedestrian safety.',
                        signature=IsStr(),
                        provider_name='bedrock',
                    ),
                    TextPart(
                        content="""\
Here's how to cross the street safely:

## Basic Steps

1. **Find a safe crossing spot**
   - Use crosswalks, intersections, or pedestrian signals when available
   - Avoid crossing between parked cars or on curves

2. **Stop at the curb/edge**
   - Don't step into the street yet

3. **Look left, right, then left again**
   - Keep looking while you cross

4. **Listen for traffic**
   - Watch for turning vehicles and cyclists

5. **Make eye contact with drivers** (if possible)
   - Don't assume they see you

6. **Walk, don't run**
   - Cross steadily and predictably

7. **Stay alert**
   - Avoid phone/headphones or stay aware of surroundings

## At Traffic Signals
- Wait for the "WALK" signal
- Keep watching for turning cars even with the right of way
- Don't start if the signal is flashing "DON'T WALK"

## Additional Tips
- Be extra careful at night (wear reflective/bright clothing)
- Watch for vehicles backing out of driveways
- Hold children's hands

Is there a specific crossing situation you need help with?\
"""
                    ),
                ],
                usage=RequestUsage(input_tokens=43, output_tokens=309, cost=Decimal('0.0052404')),
                model_name='us.anthropic.claude-sonnet-4-5-20250929-v1:0',
                model_id='bedrock:us.anthropic.claude-sonnet-4-5-20250929-v1:0',
                timestamp=IsDatetime(),
                provider_name='bedrock',
                provider_url='https://bedrock-runtime.us-east-1.amazonaws.com',
                canonical_system='anthropic',
                provider_details={'finish_reason': 'end_turn'},
                finish_reason='stop',
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
        ]
    )

    result = await agent.run(
        'Considering the way to cross the street, analogously, how do I cross the river?',
        message_history=result.all_messages(),
    )
    assert result.new_messages() == snapshot(
        [
            ModelRequest(
                parts=[
                    UserPromptPart(
                        content='Considering the way to cross the street, analogously, how do I cross the river?',
                        timestamp=IsDatetime(),
                    )
                ],
                timestamp=IsDatetime(),
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
            ModelResponse(
                parts=[
                    ThinkingPart(
                        content="""\
The user is asking me to think about crossing a river by analogy to crossing a street. This is an interesting question that requires me to think about what principles carry over and what's different.

Let me think about the analogy:

**Crossing a street:**
- Find a safe crossing spot (crosswalk, intersection)
- Stop and assess
- Look for traffic/obstacles
- Wait for the right moment/signal
- Cross efficiently
- Stay alert

**Crossing a river:**
- Find a safe crossing spot (bridge, ford, ferry, shallow area)
- Stop and assess conditions
- Look for hazards (current, depth, obstacles)
- Choose appropriate method
- Cross safely using that method
- Stay alert

The analogy works in terms of general safety principles, but the methods are quite different. Let me provide a helpful response that acknowledges the analogy while giving practical information.\
""",
                        signature=IsStr(),
                        provider_name='bedrock',
                    ),
                    TextPart(
                        content="""\
# How to Cross a River (by analogy)

Great analogy! Many safety principles apply, but the methods differ:

## Find a Safe Crossing Point
- **Bridge** (like a crosswalk) - safest option
- **Ferry or boat** (like public transit)
- **Shallow ford** (like a quiet side street)
- Avoid dangerous spots (rapids, deep water, strong currents)

## Stop and Assess
- Check water depth, current speed, and width
- Look for hazards: slippery rocks, debris, drop-offs
- Consider weather and water temperature

## Look for "Traffic" (Hazards)
- Current strength and direction
- Obstacles in the water
- Changing conditions

## Choose Your Method
- **Walk across** (bridge, stepping stones, shallow ford)
- **Wade** (if shallow enough, use a stick for balance)
- **Swim** (only if skilled and conditions allow)
- **Boat/raft** (for wider/deeper rivers)

## Cross Carefully
- Face upstream if wading
- Take your time, test footing
- Don't cross if unsafe - find another way

## Key Difference
Streets have predictable "traffic" patterns; rivers have natural forces. **When in doubt, find a bridge or don't cross!**

What type of river crossing are you considering?\
"""
                    ),
                ],
                usage=RequestUsage(input_tokens=342, output_tokens=509, cost=Decimal('0.0095271')),
                model_name='us.anthropic.claude-sonnet-4-5-20250929-v1:0',
                model_id='bedrock:us.anthropic.claude-sonnet-4-5-20250929-v1:0',
                timestamp=IsDatetime(),
                provider_name='bedrock',
                provider_url='https://bedrock-runtime.us-east-1.amazonaws.com',
                canonical_system='anthropic',
                provider_details={'finish_reason': 'end_turn'},
                finish_reason='stop',
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
        ]
    )


async def test_bedrock_model_thinking_part_anthropic_adaptive(
    allow_model_requests: None, bedrock_provider: BedrockProvider
):
    """Multi-turn thinking on Sonnet 4.6 via the unified `thinking` setting.

    Reproduces the regression from https://github.com/pydantic/pydantic-ai/issues/5304:
    pre-fix the legacy `{'type': 'enabled', 'budget_tokens': N}` shape silently disabled
    thinking on turn 2. With adaptive support wired in, both turns must emit a
    `ThinkingPart`.
    """
    m = BedrockConverseModel(
        'us.anthropic.claude-sonnet-4-6',
        provider=bedrock_provider,
        settings=BedrockModelSettings(thinking=True),
    )
    agent = Agent(m)

    result = await agent.run('How do I cross the street?')
    assert result.all_messages() == snapshot(
        [
            ModelRequest(
                parts=[UserPromptPart(content='How do I cross the street?', timestamp=IsDatetime())],
                timestamp=IsDatetime(),
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
            ModelResponse(
                parts=[
                    ThinkingPart(
                        content='The user is asking a simple, everyday question about how to cross the street safely.',
                        signature=IsStr(),
                        provider_name='bedrock',
                    ),
                    TextPart(
                        content="""\
Here are some basic steps for crossing the street safely:

1. **Find a safe place to cross** - Use a crosswalk, intersection, or pedestrian signal when available.

2. **Stop at the curb** - Don't step into the road right away.

3. **Look both ways** - Look left, right, then left again (in countries where traffic drives on the right). Repeat as needed.

4. **Wait for a safe gap in traffic** - Make sure cars are far enough away or have stopped.

5. **Make eye contact with drivers** if possible, to confirm they see you.

6. **Walk, don't run** - Cross at a steady, controlled pace.

7. **Stay alert** - Avoid looking at your phone while crossing. Keep watching for traffic.

8. **Follow signals** - At traffic lights, wait for the walk signal before crossing.

9. **Watch for turning vehicles** - Even when you have the right of way, cars may be turning.

10. **Finish crossing** - Don't stop in the middle of the road.

Would you like more specific advice for a particular situation?\
"""
                    ),
                ],
                usage=RequestUsage(input_tokens=14, output_tokens=284, cost=Decimal('0.0047322')),
                model_name='us.anthropic.claude-sonnet-4-6',
                model_id='bedrock:us.anthropic.claude-sonnet-4-6',
                timestamp=IsDatetime(),
                provider_name='bedrock',
                provider_url='https://bedrock-runtime.us-east-1.amazonaws.com',
                canonical_system='anthropic',
                provider_details={'finish_reason': 'end_turn'},
                finish_reason='stop',
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
        ]
    )

    result = await agent.run(
        'Considering the way to cross the street, analogously, how do I cross the river?',
        message_history=result.all_messages(),
    )
    assert result.new_messages() == snapshot(
        [
            ModelRequest(
                parts=[
                    UserPromptPart(
                        content='Considering the way to cross the street, analogously, how do I cross the river?',
                        timestamp=IsDatetime(),
                    )
                ],
                timestamp=IsDatetime(),
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
            ModelResponse(
                parts=[
                    ThinkingPart(
                        content="""\
The user is asking me to use the street-crossing advice as an analogy for crossing a river. Let me think about how each step maps over to crossing a river safely.

Let me map the steps:

1. Find a safe place to cross - find a ford, bridge, or shallow/narrow section
2. Stop at the edge - assess before entering
3. Look both ways - check upstream and downstream for hazards (logs, currents, boats)
4. Wait for safe conditions - check water levels, current speed
5. Make eye contact with... hmm, this one doesn't map as well - maybe signal to others/helpers
6. Walk, don't run - move carefully and deliberately
7. Stay alert for changes in current or footing, and heed weather or flood warnings as the river's equivalent of traffic signals, watching for debris or sudden depth changes instead of turning vehicles, and committing to finish the crossing without stopping midway. I want to make sure this analogy feels genuinely useful rather than forced.

""",
                        signature=IsStr(),
                        provider_name='bedrock',
                    ),
                    TextPart(
                        content="""\
Great analogy! Here's how crossing a river maps to crossing a street:

1. **Find a safe place to cross** - Look for a bridge, stepping stones, or a shallow/narrow section (like a crosswalk).

2. **Stop at the edge** - Assess before entering the water, just as you'd stop at the curb.

3. **Look both ways** - Check **upstream and downstream** for hazards like logs, fast currents, or boats.

4. **Wait for safe conditions** - Let high water or strong currents pass, just as you'd wait for traffic to clear.

5. **Signal to others** - Let companions or rescuers know your plan, like making eye contact with drivers.

6. **Move steadily, don't rush** - Careful footing beats speed in water.

7. **Stay alert** - Watch for slippery rocks, sudden depth changes, and shifting currents. No distractions.

8. **Check warnings** - Look up flood advisories or water levels, like checking traffic signals.

9. **Watch for hidden dangers** - Unexpected drop-offs or debris, like turning vehicles.

10. **Commit to finishing** - Don't stop in the middle; the current is most dangerous there.

**Key differences from street crossing:**
- A river can be **unpredictable** in ways traffic isn't
- Using a **walking stick** for stability helps
- **Never cross alone** if possible

Would you like more detail on any specific scenario?\
"""
                    ),
                ],
                usage=RequestUsage(input_tokens=320, output_tokens=574, cost=Decimal('0.010527')),
                model_name='us.anthropic.claude-sonnet-4-6',
                model_id='bedrock:us.anthropic.claude-sonnet-4-6',
                timestamp=IsDatetime(),
                provider_name='bedrock',
                provider_url='https://bedrock-runtime.us-east-1.amazonaws.com',
                canonical_system='anthropic',
                provider_details={'finish_reason': 'end_turn'},
                finish_reason='stop',
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
        ]
    )


@pytest.mark.parametrize(
    'model_name,stream',
    [
        pytest.param('us.anthropic.claude-sonnet-5', False, id='sonnet-5'),
        pytest.param('us.anthropic.claude-sonnet-5', True, id='sonnet-5-stream'),
        pytest.param('us.anthropic.claude-sonnet-4-6', False, id='sonnet-4-6'),
    ],
)
async def test_bedrock_adaptive_thinking_keeps_tool_output_unforced(
    allow_model_requests: None, bedrock_provider: BedrockProvider, model_name: str, stream: bool
) -> None:
    """An explicit `ToolOutput` with adaptive thinking offers the output tool without forcing it.

    Claude accepts a forced `toolChoice` alongside adaptive thinking but answers it without thinking.
    """
    model = BedrockConverseModel(model_name, provider=bedrock_provider)
    agent = Agent(model, output_type=ToolOutput(int), model_settings={'thinking': True})

    with capture_bedrock_request_bodies(model) as sent_requests:
        if stream:
            async with agent.run_stream('Return the number 42.') as result:
                output = await result.get_output()
        else:
            output = (await agent.run('Return the number 42.')).output

    assert len(sent_requests) == 1
    sent = sent_requests[0]
    assert sent['additionalModelRequestFields']['thinking'] == {'type': 'adaptive', 'display': 'summarized'}
    assert sent['toolConfig']['toolChoice'] == {'auto': {}}
    assert output == 42


@pytest.mark.parametrize('model_settings', [{'thinking': True}, {}], ids=['explicit', 'implicit'])
async def test_bedrock_opus_5_thinking_uses_native_output(
    allow_model_requests: None, bedrock_provider: BedrockProvider, model_settings: ModelSettings
) -> None:
    """Claude Opus 5 thinks whether adaptive thinking is explicit or the model's default, so the output tool isn't
    forced. Bedrock offers native structured output for it, so a bare `output_type` uses Native Output."""
    model = BedrockConverseModel('us.anthropic.claude-opus-5', provider=bedrock_provider)
    agent = Agent(model, output_type=int)

    with capture_bedrock_request_bodies(model) as sent_requests:
        result = await agent.run('Return the number 42.', model_settings=model_settings)

    assert len(sent_requests) == 1
    sent = sent_requests[0]
    assert sent.get('additionalModelRequestFields', {}) == (
        {'thinking': {'type': 'adaptive', 'display': 'summarized'}} if model_settings else {}
    )
    assert 'toolConfig' not in sent
    assert sent['outputConfig']['textFormat']['type'] == 'json_schema'
    assert result.output == 42


async def test_bedrock_native_output_unsupported_regex_pattern(
    allow_model_requests: None, bedrock_provider: BedrockProvider
) -> None:
    """A thinking request uses Native Output, where Bedrock rejects a lookaround `pattern`, so it moves to the description."""

    class Code(BaseModel):
        # `python-re`, since Pydantic's default Rust regex engine rejects lookaround.
        model_config = ConfigDict(regex_engine='python-re')

        code: str = Field(pattern=r'^(?!000)\d{3}$')

    model = BedrockConverseModel('us.anthropic.claude-opus-4-7', provider=bedrock_provider)
    agent = Agent(model, output_type=Code, model_settings={'thinking': True})

    with capture_bedrock_request_bodies(model) as sent_requests:
        result = await agent.run('Return the code 123.')

    [sent] = sent_requests
    schema = json.loads(sent['outputConfig']['textFormat']['structure']['jsonSchema']['schema'])
    assert schema['properties'] == snapshot({'code': {'type': 'string', 'description': 'pattern=^(?!000)\\d{3}$'}})
    assert result.output == Code(code='123')


async def test_bedrock_anthropic_unified_max_effort(allow_model_requests: None, bedrock_provider: BedrockProvider):
    """Sonnet 4.6 accepts `max` but not `xhigh`, so unified `thinking='max'` reaches Converse as `effort='max'`."""
    model = BedrockConverseModel('us.anthropic.claude-sonnet-4-6', provider=bedrock_provider)
    agent = Agent(model, model_settings=ModelSettings(thinking='max'))

    with capture_bedrock_request_bodies(model) as sent_requests:
        result = await agent.run('What is 2+2? Reply with just the number.')

    assert result.output
    assert [sent['additionalModelRequestFields'] for sent in sent_requests] == snapshot(
        [{'thinking': {'type': 'adaptive', 'display': 'summarized'}, 'output_config': {'effort': 'max'}}]
    )


async def test_bedrock_fable_5_thinking_offers_output_tool_unforced(
    allow_model_requests: None, bedrock_provider: BedrockProvider, mocker: MockerFixture
) -> None:
    """Claude Fable 5 thinks by default, so the output tool isn't forced. Bedrock doesn't offer native structured
    output for it, so a bare `output_type` keeps Tool Output. Mocked because the recording account can't call it."""
    model = BedrockConverseModel('us.anthropic.claude-fable-5', provider=bedrock_provider)
    stream_bedrock_converse_mock(mocker, model.client)
    converse = mocker.patch.object(
        model.client,
        'converse',
        return_value={
            'output': {
                'message': {
                    'role': 'assistant',
                    'content': [
                        {'toolUse': {'toolUseId': 'tool_1', 'name': 'final_result', 'input': {'response': 42}}}
                    ],
                }
            },
            'stopReason': 'tool_use',
            'usage': {'inputTokens': 12, 'outputTokens': 8, 'totalTokens': 20},
        },
    )

    result = await Agent(model, output_type=int).run('Return the number 42.')

    assert result.output == 42
    assert 'outputConfig' not in converse.call_args.kwargs
    assert converse.call_args.kwargs['toolConfig']['toolChoice'] == {'auto': {}}


async def test_bedrock_model_thinking_part_anthropic_adaptive_effort(
    allow_model_requests: None, bedrock_provider: BedrockProvider
):
    """Sonnet 4.6 with `thinking='high'` — verifies output_config.effort lands on the wire.

    Sibling to `test_bedrock_model_thinking_part_anthropic_adaptive` (which covers bare
    `thinking=True` and omits effort). Per AWS docs, `effort` must live in the sibling
    `output_config` field inside `additionalModelRequestFields`, not inside `thinking`.
    """
    m = BedrockConverseModel(
        'us.anthropic.claude-sonnet-4-6',
        provider=bedrock_provider,
        settings=BedrockModelSettings(thinking='high'),
    )
    agent = Agent(m)

    result = await agent.run('How do I cross the street?')
    assert result.all_messages() == snapshot(
        [
            ModelRequest(
                parts=[
                    UserPromptPart(content='How do I cross the street?', timestamp=IsDatetime()),
                    ModelSettingsDeltaPart(settings={'thinking': 'high'}, top_level=True),
                ],
                timestamp=IsDatetime(),
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
            ModelResponse(
                parts=[
                    ThinkingPart(
                        content='The user is asking a simple, straightforward question about how to cross the street safely.',
                        signature=IsStr(),
                        provider_name='bedrock',
                    ),
                    TextPart(
                        content="""\
Here are the basic steps for crossing a street safely:

1. **Find a safe place to cross** - Use a crosswalk, intersection, or pedestrian signal when available
2. **Stop at the curb or edge** - Don't step into the street right away
3. **Look left, then right, then left again** - Check for oncoming traffic from all directions
4. **Listen** - Turn off or remove headphones so you can hear approaching vehicles
5. **Make eye contact with drivers** if possible, to be sure they see you
6. **Wait for a safe gap in traffic** - Don't rush if cars are coming
7. **Walk, don't run** - Cross at a steady pace
8. **Stay alert the whole time** - Keep watching for traffic as you cross
9. **Avoid distractions** - Put your phone away while crossing

**At a crosswalk with signals:**
- Wait for the "Walk" signal
- Still look both ways before stepping out
- Watch for turning vehicles

Would you like more specific advice for a particular situation?\
"""
                    ),
                ],
                usage=RequestUsage(input_tokens=14, output_tokens=272, cost=Decimal('0.0045342')),
                model_name='us.anthropic.claude-sonnet-4-6',
                model_id='bedrock:us.anthropic.claude-sonnet-4-6',
                timestamp=IsDatetime(),
                provider_name='bedrock',
                provider_url='https://bedrock-runtime.us-east-1.amazonaws.com',
                canonical_system='anthropic',
                provider_details={'finish_reason': 'end_turn'},
                finish_reason='stop',
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
        ]
    )

    result = await agent.run(
        'Considering the way to cross the street, analogously, how do I cross the river?',
        message_history=result.all_messages(),
    )
    assert result.new_messages() == snapshot(
        [
            ModelRequest(
                parts=[
                    UserPromptPart(
                        content='Considering the way to cross the street, analogously, how do I cross the river?',
                        timestamp=IsDatetime(),
                    )
                ],
                timestamp=IsDatetime(),
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
            ModelResponse(
                parts=[
                    ThinkingPart(
                        content="""\
The user is asking me to use the street-crossing advice as an analogy for crossing a river. This is a fun and interesting question. Let me think about how each step of crossing a street maps to crossing a river.

Let me think about this analogously:

1. **Find a safe place to cross** - Look for a bridge, ford, or shallow area
2. **Stop at the edge** - Don't just jump in
3. **Look left, then right** - Check the current, upstream and downstream
4. **Listen** - Listen for rapids, waterfalls, or fast water
5. **Make eye contact with drivers** - Maybe signal to others/a guide that you're crossing
6. **Wait for a safe gap** - Wait for calmer water
7. **Walk, don't run** - Move steadily rather than rushing
8. **Stay alert** - Watch for shifting currents, and avoid distractions so I stay focused the whole way across

I'm also thinking of practical river-specific tips: using a trekking pole for balance, unbuckling the pack straps in case I need to shed it, facing upstream while wading, picking the widest and shallowest point to cross, and never attempting it during flood conditions. This crosswalk-to-river analogy is working out nicely.

""",
                        signature=IsStr(),
                        provider_name='bedrock',
                    ),
                    TextPart(
                        content="""\
Great analogy! Here's how the steps map over:

1. **Find a safe place to cross** → Look for a **bridge, shallow ford, or calm/narrow section**
2. **Stop at the edge** → Assess the bank before entering the water
3. **Look left, right, left** → Check **upstream and downstream** for current speed, debris, or boats
4. **Listen** → Listen for **rapids or waterfalls** downstream
5. **Make eye contact with drivers** → **Signal to a spotter or companion** that you're crossing
6. **Wait for a safe gap** → Wait for **calmer water conditions** or lower water levels
7. **Walk, don't run** → Move **slowly and deliberately**, testing each step
8. **Stay alert the whole time** → Watch for **changing currents or slippery rocks**
9. **Avoid distractions** → Stay fully focused on your **footing and the current**

**Additional river-specific tips:**
- Use a **walking stick or trekking pole** for stability
- **Face upstream** when wading
- **Unbuckle your backpack** straps so you can shed it if you fall
- Cross at the **widest point**, which is usually the shallowest
- **Never cross in flood conditions**

The core principle is the same - **stop, assess, and move carefully** rather than rushing in!

Would you like more detail on any specific crossing method?\
"""
                    ),
                ],
                usage=RequestUsage(input_tokens=308, output_tokens=800, cost=Decimal('0.0142164')),
                model_name='us.anthropic.claude-sonnet-4-6',
                model_id='bedrock:us.anthropic.claude-sonnet-4-6',
                timestamp=IsDatetime(),
                provider_name='bedrock',
                provider_url='https://bedrock-runtime.us-east-1.amazonaws.com',
                canonical_system='anthropic',
                provider_details={'finish_reason': 'end_turn'},
                finish_reason='stop',
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
        ]
    )


async def test_bedrock_model_thinking_part_redacted(allow_model_requests: None, bedrock_provider: BedrockProvider):
    m = BedrockConverseModel(
        'us.anthropic.claude-3-7-sonnet-20250219-v1:0',
        provider=bedrock_provider,
        settings=BedrockModelSettings(
            bedrock_additional_model_requests_fields={
                'thinking': {'type': 'enabled', 'budget_tokens': 1024},
            }
        ),
    )
    agent = Agent(m)

    result = await agent.run(
        'ANTHROPIC_MAGIC_STRING_TRIGGER_REDACTED_THINKING_46C9A13E193C177646C7398A98432ECCCE4C1253D5E2D82641AC0E52CC2876CB'
    )
    assert result.all_messages() == snapshot(
        [
            ModelRequest(
                parts=[
                    UserPromptPart(
                        content='ANTHROPIC_MAGIC_STRING_TRIGGER_REDACTED_THINKING_46C9A13E193C177646C7398A98432ECCCE4C1253D5E2D82641AC0E52CC2876CB',
                        timestamp=IsDatetime(),
                    )
                ],
                timestamp=IsDatetime(),
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
            ModelResponse(
                parts=[
                    ThinkingPart(
                        content='',
                        id='redacted_content',
                        signature=IsStr(),
                        provider_name='bedrock',
                    ),
                    TextPart(content=IsStr()),
                ],
                usage=RequestUsage(input_tokens=92, output_tokens=176, cost=Decimal('0.002916')),
                model_name='us.anthropic.claude-3-7-sonnet-20250219-v1:0',
                model_id='bedrock:us.anthropic.claude-3-7-sonnet-20250219-v1:0',
                timestamp=IsDatetime(),
                provider_name='bedrock',
                provider_url='https://bedrock-runtime.us-east-1.amazonaws.com',
                canonical_system='anthropic',
                provider_details={'finish_reason': 'end_turn'},
                finish_reason='stop',
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
        ]
    )

    result = await agent.run(
        'What was that?',
        message_history=result.all_messages(),
    )
    assert result.new_messages() == snapshot(
        [
            ModelRequest(
                parts=[
                    UserPromptPart(
                        content='What was that?',
                        timestamp=IsDatetime(),
                    )
                ],
                timestamp=IsDatetime(),
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
            ModelResponse(
                parts=[
                    ThinkingPart(
                        content='',
                        id='redacted_content',
                        signature=IsStr(),
                        provider_name='bedrock',
                    ),
                    TextPart(content=IsStr()),
                ],
                usage=RequestUsage(input_tokens=182, output_tokens=258, cost=Decimal('0.004416')),
                model_name='us.anthropic.claude-3-7-sonnet-20250219-v1:0',
                model_id='bedrock:us.anthropic.claude-3-7-sonnet-20250219-v1:0',
                timestamp=IsDatetime(),
                provider_name='bedrock',
                provider_url='https://bedrock-runtime.us-east-1.amazonaws.com',
                canonical_system='anthropic',
                provider_details={'finish_reason': 'end_turn'},
                finish_reason='stop',
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
        ]
    )


async def test_bedrock_model_thinking_part_redacted_stream(
    allow_model_requests: None, bedrock_provider: BedrockProvider
):
    m = BedrockConverseModel(
        'us.anthropic.claude-3-7-sonnet-20250219-v1:0',
        provider=bedrock_provider,
        settings=BedrockModelSettings(
            bedrock_additional_model_requests_fields={
                'thinking': {'type': 'enabled', 'budget_tokens': 1024},
            }
        ),
    )
    agent = Agent(m)

    event_parts: list[Any] = []
    async with agent.iter(
        user_prompt='ANTHROPIC_MAGIC_STRING_TRIGGER_REDACTED_THINKING_46C9A13E193C177646C7398A98432ECCCE4C1253D5E2D82641AC0E52CC2876CB'
    ) as agent_run:
        async for node in agent_run:
            if Agent.is_model_request_node(node) or Agent.is_call_tools_node(node):
                async with node.stream(agent_run.ctx) as request_stream:
                    async for event in request_stream:
                        event_parts.append(event)

    assert agent_run.result is not None
    assert agent_run.result.all_messages() == snapshot(
        [
            ModelRequest(
                parts=[
                    UserPromptPart(
                        content='ANTHROPIC_MAGIC_STRING_TRIGGER_REDACTED_THINKING_46C9A13E193C177646C7398A98432ECCCE4C1253D5E2D82641AC0E52CC2876CB',
                        timestamp=IsDatetime(),
                    )
                ],
                timestamp=IsDatetime(),
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
            ModelResponse(
                parts=[
                    ThinkingPart(
                        content='',
                        id='redacted_content',
                        signature=IsStr(),
                        provider_name='bedrock',
                    ),
                    ThinkingPart(
                        content='',
                        id='redacted_content',
                        signature=IsStr(),
                        provider_name='bedrock',
                    ),
                    TextPart(content=IsStr()),
                ],
                usage=RequestUsage(input_tokens=92, output_tokens=253, cost=Decimal('0.004071')),
                model_name='us.anthropic.claude-3-7-sonnet-20250219-v1:0',
                model_id='bedrock:us.anthropic.claude-3-7-sonnet-20250219-v1:0',
                timestamp=IsDatetime(),
                provider_name='bedrock',
                provider_url='https://bedrock-runtime.us-east-1.amazonaws.com',
                canonical_system='anthropic',
                provider_details={'finish_reason': 'end_turn'},
                finish_reason='stop',
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
        ]
    )

    assert event_parts == snapshot(
        [
            PartStartEvent(
                index=0,
                part=ThinkingPart(
                    content='',
                    id='redacted_content',
                    signature=IsStr(),
                    provider_name='bedrock',
                ),
                canonical_system='anthropic',
            ),
            PartEndEvent(
                index=0,
                part=ThinkingPart(
                    content='',
                    id='redacted_content',
                    signature='EtkECkgIBxABGAIqQJTfqS/PYuAFZeOls6R8uGN014YNT7YDIFuhNyywoX1Cjf9oIYThX1ucUFJ1cfckdN55jozmXi1PEgMfufPmD44SDHBw8Yp6gJ8Ys/Gt3BoMYdLaNUOqr7k/MAeYIjBhPIc9z85HrJAbeS8Hz/69R+vKHpRanI0n/B69dnv2nebRe7LKZgHs2AlVPEtNyyoqvgP463qJ7/KvDrAPSnhHQqZ8TH8JBC4eYb4Qow5eX7dI3UXY/DrQ2IOWLADJqshcXBg7zbN78H4l6fTP97Ztzz0qw4fadTzTb36dRR7p8rs2zA/pHWhK+75xvUGh8IdLPvMikKccHssHKdceru4JLG1cMVtq1Ci7ZPAbHRU8/XsjFtLWPHeYLfKGJN33C1MpWX5nQU2BjYICs5Hn+8Z9Smxhp06rZXTjZARiExrd1dgLn5/5PbEzMLJv/Q3c6XJH7kx7iUO4NAonTT1Q3WY1cGa38UNGYuTUae3CNFEZWjS21tWRmjX4t5w8L0BtQ5DSaW/ZzGf0yzUKUaS/fkVjr2xztQBvysFFbb7UrX+/lNw26CHXKUIXFcZzV9l0HrA6z3oQrqSpnwem/pt/Cxdh5YQlXq6DSdzstqwJA53n9Hj3osjT/viH4Y6N5dWLLBTQBvhUEy24FhlytD3scYrvAqCdxW9aDSW+e+Foj5vsjVA9VFrXqZeNSO77Qp5dLw5XcA8CH6YFTE6EWeFTki5vfTfSIw+m4inZGVzIRi8Qk90IzW2EnrxGtx3wsEn5XImQr1vg1Npq2jN6uiOPOp8nsBgB',
                    provider_name='bedrock',
                ),
                next_part_kind='thinking',
                canonical_system='anthropic',
            ),
            PartStartEvent(
                index=1,
                part=ThinkingPart(
                    content='',
                    id='redacted_content',
                    signature='EqADCkgIBxABGAIqQB3h5GyHJD4hocRchUq2I40ChRLdpxjVl0xZkyVZrrk6JIJWeInuRQfJG5nJymmQBjH9VDeV53H/D3W9xjIJvPUSDLv7jRCF9b6Tx1Z5EBoMSv3CBw4zUjjSDaqlIjDBpH7V3YQB5twUmulAycDyZRvP3loupy6o2eqrfKAZZjq3rwkApWD9qOqJD3OEfd4qhQJZfOcHs9bt5zCqzYjoaIkxE3raXnhUHOlwq1Jq60bTQt2SQiHqoZTEht/DeDEEgpFy9Z32Zz3/Az0ORgTi3QE56K15OXo6GWMPYq/CTJ/xzPXfH0/yoQ4EP103VfVqvymEpXUru6RQGkou41LKRI92fRsqCK+jPOpxeED4kz7CFhQYMHttk7cOAF85SE3nCcpliARrLDvsApjgMFAYnineZQMLwawmnIm6EB61C20dB1Ft7vLG1TS6fn27EB8JZjr/jeC8O4ZysKv5iUxpMlDZib8jFszfzxCXdFX7NVKO9+dH8cW3RsJ80kzBp6xyoQhXSFx72jFllwDy8e+QlI3OIhweJ8IYAQ==',
                    provider_name='bedrock',
                ),
                previous_part_kind='thinking',
                canonical_system='anthropic',
            ),
            PartEndEvent(
                index=1,
                part=ThinkingPart(
                    content='',
                    id='redacted_content',
                    signature='EqADCkgIBxABGAIqQB3h5GyHJD4hocRchUq2I40ChRLdpxjVl0xZkyVZrrk6JIJWeInuRQfJG5nJymmQBjH9VDeV53H/D3W9xjIJvPUSDLv7jRCF9b6Tx1Z5EBoMSv3CBw4zUjjSDaqlIjDBpH7V3YQB5twUmulAycDyZRvP3loupy6o2eqrfKAZZjq3rwkApWD9qOqJD3OEfd4qhQJZfOcHs9bt5zCqzYjoaIkxE3raXnhUHOlwq1Jq60bTQt2SQiHqoZTEht/DeDEEgpFy9Z32Zz3/Az0ORgTi3QE56K15OXo6GWMPYq/CTJ/xzPXfH0/yoQ4EP103VfVqvymEpXUru6RQGkou41LKRI92fRsqCK+jPOpxeED4kz7CFhQYMHttk7cOAF85SE3nCcpliARrLDvsApjgMFAYnineZQMLwawmnIm6EB61C20dB1Ft7vLG1TS6fn27EB8JZjr/jeC8O4ZysKv5iUxpMlDZib8jFszfzxCXdFX7NVKO9+dH8cW3RsJ80kzBp6xyoQhXSFx72jFllwDy8e+QlI3OIhweJ8IYAQ==',
                    provider_name='bedrock',
                ),
                next_part_kind='text',
                canonical_system='anthropic',
            ),
            PartStartEvent(
                index=2,
                part=TextPart(content="I notice you've sent what appears to be some"),
                previous_part_kind='thinking',
            ),
            FinalResultEvent(tool_name=None, tool_call_id=None),
            PartDeltaEvent(index=2, delta=TextPartDelta(content_delta=' kind of command or trigger string, but I don')),
            PartDeltaEvent(index=2, delta=TextPartDelta(content_delta="'t respond to special codes or")),
            PartDeltaEvent(index=2, delta=TextPartDelta(content_delta=" triggers. That string doesn't have")),
            PartDeltaEvent(index=2, delta=TextPartDelta(content_delta=' any special meaning to me.')),
            PartDeltaEvent(
                index=2,
                delta=TextPartDelta(
                    content_delta="""\


If you have a question you\
"""
                ),
            ),
            PartDeltaEvent(
                index=2, delta=TextPartDelta(content_delta="'d like to discuss or need assistance with something")
            ),
            PartDeltaEvent(index=2, delta=TextPartDelta(content_delta=", I'd be happy to help in")),
            PartDeltaEvent(
                index=2, delta=TextPartDelta(content_delta=' a straightforward conversation. What would you like to')
            ),
            PartDeltaEvent(index=2, delta=TextPartDelta(content_delta=' talk about today?')),
            PartEndEvent(
                index=2,
                part=TextPart(
                    content="""\
I notice you've sent what appears to be some kind of command or trigger string, but I don't respond to special codes or triggers. That string doesn't have any special meaning to me.

If you have a question you'd like to discuss or need assistance with something, I'd be happy to help in a straightforward conversation. What would you like to talk about today?\
"""
                ),
            ),
        ]
    )


async def test_bedrock_model_thinking_part_from_other_model(
    allow_model_requests: None, bedrock_provider: BedrockProvider, openai_api_key: str
):
    provider = OpenAIProvider(api_key=openai_api_key)
    m = OpenAIResponsesModel('gpt-5', provider=provider)
    settings = OpenAIResponsesModelSettings(openai_reasoning_effort='high', openai_reasoning_summary='detailed')
    agent = Agent(m, instructions='You are a helpful assistant.', model_settings=settings)

    result = await agent.run('How do I cross the street?')
    assert result.all_messages() == snapshot(
        [
            ModelRequest(
                parts=[
                    UserPromptPart(
                        content='How do I cross the street?',
                        timestamp=IsDatetime(),
                    ),
                ],
                instructions='You are a helpful assistant.',
                timestamp=IsDatetime(),
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
            ModelResponse(
                parts=[
                    ThinkingPart(
                        content=IsStr(),
                        id='rs_68c1ffe148588191812b659c6dc35ce60003919771fccd27',
                        signature=IsStr(),
                        provider_name='openai',
                    ),
                    ThinkingPart(
                        content=IsStr(),
                        id='rs_68c1ffe148588191812b659c6dc35ce60003919771fccd27',
                        provider_name='openai',
                    ),
                    ThinkingPart(
                        content=IsStr(),
                        id='rs_68c1ffe148588191812b659c6dc35ce60003919771fccd27',
                        provider_name='openai',
                    ),
                    ThinkingPart(
                        content=IsStr(),
                        id='rs_68c1ffe148588191812b659c6dc35ce60003919771fccd27',
                        provider_name='openai',
                    ),
                    ThinkingPart(
                        content=IsStr(),
                        id='rs_68c1ffe148588191812b659c6dc35ce60003919771fccd27',
                        provider_name='openai',
                    ),
                    TextPart(
                        content=IsStr(),
                        id='msg_68c200091ccc8191b38e07ea231e862d0003919771fccd27',
                        provider_name='openai',
                    ),
                ],
                usage=RequestUsage(
                    input_tokens=23,
                    output_tokens=2030,
                    output_reasoning_tokens=1728,
                    details={'reasoning_tokens': 1728},
                    cost=Decimal('0.02032875'),
                ),
                model_name='gpt-5-2025-08-07',
                model_id='openai:gpt-5',
                timestamp=IsDatetime(),
                provider_name='openai',
                provider_url='https://api.openai.com/v1/',
                canonical_system='openai',
                provider_details={
                    'finish_reason': 'completed',
                    'timestamp': datetime(2025, 9, 10, 22, 46, 57, tzinfo=UTC),
                    'service_tier': 'default',
                },
                provider_response_id=IsStr(),
                finish_reason='stop',
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
        ]
    )

    result = await agent.run(
        'Considering the way to cross the street, analogously, how do I cross the river?',
        model=BedrockConverseModel(
            'us.anthropic.claude-sonnet-4-20250514-v1:0',
            provider=bedrock_provider,
            settings=BedrockModelSettings(
                bedrock_additional_model_requests_fields={'thinking': {'type': 'enabled', 'budget_tokens': 1024}}
            ),
        ),
        message_history=result.all_messages(),
    )
    assert result.new_messages() == snapshot(
        [
            ModelRequest(
                parts=[
                    UserPromptPart(
                        content='Considering the way to cross the street, analogously, how do I cross the river?',
                        timestamp=IsDatetime(),
                    )
                ],
                instructions='You are a helpful assistant.',
                timestamp=IsDatetime(),
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
            ModelResponse(
                parts=[
                    ThinkingPart(
                        content=IsStr(),
                        signature=IsStr(),
                        provider_name='bedrock',
                    ),
                    TextPart(content=IsStr()),
                ],
                usage=RequestUsage(input_tokens=1241, output_tokens=495, cost=Decimal('0.011148')),
                model_name='us.anthropic.claude-sonnet-4-20250514-v1:0',
                model_id='bedrock:us.anthropic.claude-sonnet-4-20250514-v1:0',
                timestamp=IsDatetime(),
                provider_name='bedrock',
                provider_url='https://bedrock-runtime.us-east-1.amazonaws.com',
                canonical_system='anthropic',
                provider_details={'finish_reason': 'end_turn'},
                finish_reason='stop',
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
        ]
    )


async def test_bedrock_anthropic_tool_with_thinking(allow_model_requests: None, bedrock_provider: BedrockProvider):
    """When using thinking with tool calls in Anthropic, we need to send the thinking part back to the provider.

    This tests the issue raised in https://github.com/pydantic/pydantic-ai/issues/2453.
    """
    m = BedrockConverseModel('us.anthropic.claude-3-7-sonnet-20250219-v1:0', provider=bedrock_provider)
    settings = BedrockModelSettings(
        bedrock_additional_model_requests_fields={'thinking': {'type': 'enabled', 'budget_tokens': 1024}},
    )
    agent = Agent(m, model_settings=settings)

    @agent.tool_plain
    async def get_user_country() -> str:
        return 'Mexico'

    result = await agent.run('What is the largest city in the user country?')
    assert result.output == snapshot(
        """\
Based on your location in Mexico, the largest city is Mexico City (Ciudad de México). It's not only the capital but also the most populous city in Mexico with a metropolitan area population of over 21 million people, making it one of the largest urban agglomerations in the world.

Mexico City is an important cultural, financial, and political center for the country and has a rich history dating back to the Aztec empire when it was known as Tenochtitlán.\
"""
    )


async def test_bedrock_output_tool_with_extended_thinking_is_unforced(
    allow_model_requests: None,
    bedrock_provider: BedrockProvider,
):
    """Extended thinking rejects a forced `toolChoice`, so an explicit `ToolOutput` offers the tool unforced.

    Uses the legacy `bedrock_additional_model_requests_fields` form. See
    `test_bedrock_output_tool_with_unified_extended_thinking_is_unforced` for the unified `thinking` field.
    Covers https://github.com/pydantic/pydantic-ai/issues/3092.
    """
    m = BedrockConverseModel(
        'us.anthropic.claude-sonnet-4-5-20250929-v1:0',
        provider=bedrock_provider,
        settings=BedrockModelSettings(
            bedrock_additional_model_requests_fields={'thinking': {'type': 'enabled', 'budget_tokens': 1024}}
        ),
    )

    agent = Agent(m, output_type=ToolOutput(int))

    with capture_bedrock_request_bodies(m) as sent_requests:
        result = await agent.run('What is 3 + 3?')
    assert sent_requests[0]['toolConfig']['toolChoice'] == {'auto': {}}
    assert result.output == 6


async def test_bedrock_output_tool_with_unified_extended_thinking_is_unforced(
    allow_model_requests: None, bedrock_provider: BedrockProvider
):
    """Sibling of `test_bedrock_output_tool_with_extended_thinking_is_unforced` for the unified `thinking` field.

    `Model.prepare_request` strips unified `thinking` into `ModelRequestParameters.thinking`, so
    the effective-thinking check must inspect both pre-strip (settings) and post-strip (params) state to
    catch the conflict regardless of which form the user picked.
    """
    m = BedrockConverseModel(
        'us.anthropic.claude-sonnet-4-5-20250929-v1:0',
        provider=bedrock_provider,
        settings=BedrockModelSettings(thinking=True),
    )

    agent = Agent(m, output_type=ToolOutput(int))

    with capture_bedrock_request_bodies(m) as sent_requests:
        result = await agent.run('What is 3 + 3?')
    assert sent_requests[0]['toolConfig']['toolChoice'] == {'auto': {}}
    assert result.output == 6


async def test_bedrock_tool_choice_required_with_thinking(
    allow_model_requests: None, bedrock_provider: BedrockProvider
):
    """Agent.run() blocks tool_choice='required' since it prevents final response.

    When explicitly setting tool_choice='required', agent.run() raises UserError
    before it reaches Bedrock's thinking mode validation.
    """
    m = BedrockConverseModel(
        'us.anthropic.claude-sonnet-4-20250514-v1:0',
        provider=bedrock_provider,
        settings=BedrockModelSettings(
            bedrock_additional_model_requests_fields={'thinking': {'type': 'enabled', 'budget_tokens': 1024}},
            tool_choice='required',
        ),
    )

    agent = Agent(m)

    @agent.tool_plain
    async def get_weather(city: str) -> str:
        return f'Weather in {city}: sunny'  # pragma: no cover

    with pytest.raises(
        UserError,
        match='prevents the agent from producing a final response',
    ):
        await agent.run('What is the weather in Paris?')


async def test_bedrock_unified_thinking_with_tool_forcing_raises(
    allow_model_requests: None, bedrock_provider: BedrockProvider
):
    """Unified `thinking=True` (not the legacy `bedrock_additional_model_requests_fields` form) must
    still trigger Bedrock's `tool_choice` + thinking incompatibility guard.

    Goes via `model.request` so the agent baseline validator is bypassed and `_support_tool_forcing`
    is the only thing that can catch the conflict. Before the A3 fix this silently passed because
    `_is_thinking_enabled` only inspected the legacy field, but `Model.prepare_request` strips unified
    `thinking` from `model_settings` into `model_request_parameters.thinking` before this check runs.
    """
    model = BedrockConverseModel('us.anthropic.claude-sonnet-4-20250514-v1:0', provider=bedrock_provider)
    tool_def = ToolDefinition(name='get_weather', parameters_json_schema={'type': 'object', 'properties': {}})
    mrp = ModelRequestParameters(function_tools=[tool_def], allow_text_output=True)

    settings: BedrockModelSettings = {'thinking': True, 'tool_choice': 'required'}

    with pytest.raises(UserError, match="Extended thinking doesn't support forcing tool use"):
        await model.request([ModelRequest.user_text_prompt('hi')], settings, mrp)


async def test_bedrock_extended_thinking_with_tool_forcing_suggests_adaptive(
    allow_model_requests: None, bedrock_provider: BedrockProvider
):
    """On a model that supports adaptive thinking, the extended-thinking forcing error names the alternative."""
    model = BedrockConverseModel('us.anthropic.claude-sonnet-4-6', provider=bedrock_provider)
    tool_def = ToolDefinition(name='get_weather', parameters_json_schema={'type': 'object', 'properties': {}})
    mrp = ModelRequestParameters(function_tools=[tool_def], allow_text_output=True)

    settings: BedrockModelSettings = {
        'bedrock_additional_model_requests_fields': {'thinking': {'type': 'enabled', 'budget_tokens': 1024}},
        'tool_choice': ['get_weather'],
    }

    with pytest.raises(
        UserError,
        match=r"Extended thinking doesn't support forcing tool use\. Disable thinking or use `tool_choice='auto'`\. "
        r"Alternatively, `bedrock_additional_model_requests_fields=\{'thinking': \{'type': 'adaptive'\}\}` supports forcing\.$",
    ):
        await model.request([ModelRequest.user_text_prompt('hi')], settings, mrp)


async def test_bedrock_group_consecutive_tool_return_parts(bedrock_provider: BedrockProvider):
    """
    Test that consecutive ToolReturnPart objects are grouped into a single user message for Bedrock.
    """
    model = BedrockConverseModel('us.amazon.nova-micro-v1:0', provider=bedrock_provider)
    now = datetime.now()
    # Create a ModelRequest with 3 consecutive ToolReturnParts
    req = [
        ModelRequest(parts=[UserPromptPart(content=['Hello'])], timestamp=IsDatetime()),
        ModelResponse(parts=[TextPart(content='Hi')]),
        ModelRequest(parts=[UserPromptPart(content=['How are you?'])], timestamp=IsDatetime()),
        ModelResponse(parts=[TextPart(content='Cloudy')]),
        ModelRequest(
            parts=[
                ToolReturnPart(tool_name='tool1', content='result1', tool_call_id='id1', timestamp=now),
                ToolReturnPart(tool_name='tool2', content='result2', tool_call_id='id2', timestamp=now),
                ToolReturnPart(tool_name='tool3', content='result3', tool_call_id='id3', timestamp=now),
            ],
            timestamp=IsDatetime(),
        ),
    ]

    # Call the mapping function directly
    _, bedrock_messages = await model._map_messages(req, ModelRequestParameters(), BedrockModelSettings())  # type: ignore[reportPrivateUsage]

    assert bedrock_messages == snapshot(
        [
            {'role': 'user', 'content': [{'text': 'Hello'}]},
            {'role': 'assistant', 'content': [{'text': 'Hi'}]},
            {'role': 'user', 'content': [{'text': 'How are you?'}]},
            {'role': 'assistant', 'content': [{'text': 'Cloudy'}]},
            {
                'role': 'user',
                'content': [
                    {'toolResult': {'toolUseId': 'id1', 'content': [{'text': 'result1'}], 'status': 'success'}},
                    {'toolResult': {'toolUseId': 'id2', 'content': [{'text': 'result2'}], 'status': 'success'}},
                    {'toolResult': {'toolUseId': 'id3', 'content': [{'text': 'result3'}], 'status': 'success'}},
                ],
            },
        ]
    )


async def test_bedrock_failed_tool_return_uses_error_status(bedrock_provider: BedrockProvider):
    """A `ToolReturnPart` with `outcome='failed'` maps to Bedrock's `toolResult.status='error'`."""
    model = BedrockConverseModel('us.amazon.nova-micro-v1:0', provider=bedrock_provider)
    req = [
        ModelRequest(
            parts=[
                ToolReturnPart(
                    tool_name='get_weather',
                    content='Weather service is unavailable.',
                    tool_call_id='id1',
                    outcome='failed',
                    timestamp=datetime.now(),
                ),
            ],
            timestamp=IsDatetime(),
        ),
    ]

    _, bedrock_messages = await model._map_messages(req, ModelRequestParameters(), BedrockModelSettings())  # pyright: ignore[reportPrivateUsage]

    assert bedrock_messages == snapshot(
        [
            {
                'role': 'user',
                'content': [
                    {
                        'toolResult': {
                            'toolUseId': 'id1',
                            'content': [{'text': 'Weather service is unavailable.'}],
                            'status': 'error',
                        }
                    },
                ],
            },
        ]
    )


async def test_bedrock_model_thinking_part_stream(allow_model_requests: None, bedrock_provider: BedrockProvider):
    m = BedrockConverseModel(
        'us.anthropic.claude-sonnet-4-20250514-v1:0',
        provider=bedrock_provider,
        settings=BedrockModelSettings(
            bedrock_additional_model_requests_fields={
                'thinking': {'type': 'enabled', 'budget_tokens': 1024},
            }
        ),
    )
    agent = Agent(m)

    event_parts: list[Any] = []
    async with agent.iter(user_prompt='Hello') as agent_run:
        async for node in agent_run:
            if Agent.is_model_request_node(node) or Agent.is_call_tools_node(node):
                async with node.stream(agent_run.ctx) as request_stream:
                    async for event in request_stream:
                        event_parts.append(event)

    assert event_parts == snapshot(
        [
            PartStartEvent(index=0, part=ThinkingPart(content='The')),
            PartDeltaEvent(index=0, delta=ThinkingPartDelta(content_delta=' user has')),
            PartDeltaEvent(index=0, delta=ThinkingPartDelta(content_delta=' greeted me with')),
            PartDeltaEvent(index=0, delta=ThinkingPartDelta(content_delta=' a simple "Hello".')),
            PartDeltaEvent(index=0, delta=ThinkingPartDelta(content_delta=' I should respond in')),
            PartDeltaEvent(index=0, delta=ThinkingPartDelta(content_delta=' a friendly and wel')),
            PartDeltaEvent(index=0, delta=ThinkingPartDelta(content_delta='coming manner.')),
            PartDeltaEvent(index=0, delta=ThinkingPartDelta(content_delta=' This is a')),
            PartDeltaEvent(index=0, delta=ThinkingPartDelta(content_delta=' straightforward greeting')),
            PartDeltaEvent(index=0, delta=ThinkingPartDelta(content_delta=',')),
            PartDeltaEvent(index=0, delta=ThinkingPartDelta(content_delta=" so I'll respond warm")),
            PartDeltaEvent(index=0, delta=ThinkingPartDelta(content_delta='ly and ask')),
            PartDeltaEvent(index=0, delta=ThinkingPartDelta(content_delta=' how I can help')),
            PartDeltaEvent(index=0, delta=ThinkingPartDelta(content_delta=' them today.')),
            PartDeltaEvent(index=0, delta=ThinkingPartDelta(signature_delta=IsStr(), provider_name='bedrock')),
            PartEndEvent(
                index=0,
                part=ThinkingPart(
                    content='The user has greeted me with a simple "Hello". I should respond in a friendly and welcoming manner. This is a straightforward greeting, so I\'ll respond warmly and ask how I can help them today.',
                    signature='Eu0CCkgIBxABGAIqQJDccbDQkr81n7QjZ0Fi43umSvw0YvnGkMPEpaGAa2btYHyWw06KhwckvsnKzpKcxiRJT35meoG4/pdrTUiy2UISDPDaEWfOl3+HlRVsCxoMzfiqBp252RMvpmEyIjCbQ97Ac9Epkr5mgxeu1vGtJg+fDWIg0UnpMM8NYknhhvJmsXpYrfquwGL1ZnlBslUq0gHtbAAPwlWPmiQXU7gDQCDW9IdMVyw42b4f5MrAlpWkPWOJc9H+yYv0TpP/jY72SD1opqwkWnBgkzbi7A2jPmEFzIMQSO1KDXha5ADqQ3cLYMmVdNTSH9wlM7G7/JJ2/cqowqkwD6/q1AnYzcPte9iC67fY1LYN0NMCOSABFojP1rmkv9YBEulx5Y6eQpeVXBQiIqcGoCmWSumpGBskS1KxGerUmzUB0JmJnTENv4x3fSGSUSEPqMiz6Ebao8sVkb1wCWuZEXWJGtiQLMIm1o471iEYAQ==',
                    provider_name='bedrock',
                ),
                next_part_kind='text',
                canonical_system='anthropic',
            ),
            PartStartEvent(index=1, part=TextPart(content='Hello! It'), previous_part_kind='thinking'),
            FinalResultEvent(tool_name=None, tool_call_id=None),
            PartDeltaEvent(index=1, delta=TextPartDelta(content_delta="'s nice")),
            PartDeltaEvent(index=1, delta=TextPartDelta(content_delta=' to meet you.')),
            PartDeltaEvent(index=1, delta=TextPartDelta(content_delta=' How can I help')),
            PartDeltaEvent(index=1, delta=TextPartDelta(content_delta=' you today?')),
            PartEndEvent(index=1, part=TextPart(content="Hello! It's nice to meet you. How can I help you today?")),
        ]
    )
    assert agent_run.result is not None
    assert agent_run.result.all_messages() == snapshot(
        [
            ModelRequest(
                parts=[
                    UserPromptPart(
                        content='Hello',
                        timestamp=IsDatetime(),
                    )
                ],
                timestamp=IsDatetime(),
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
            ModelResponse(
                parts=[
                    ThinkingPart(
                        content='The user has greeted me with a simple "Hello". I should respond in a friendly and welcoming manner. This is a straightforward greeting, so I\'ll respond warmly and ask how I can help them today.',
                        signature=IsStr(),
                        provider_name='bedrock',
                    ),
                    TextPart(content="Hello! It's nice to meet you. How can I help you today?"),
                ],
                usage=RequestUsage(input_tokens=36, output_tokens=73, cost=Decimal('0.001203')),
                model_name='us.anthropic.claude-sonnet-4-20250514-v1:0',
                model_id='bedrock:us.anthropic.claude-sonnet-4-20250514-v1:0',
                timestamp=IsDatetime(),
                provider_name='bedrock',
                provider_url='https://bedrock-runtime.us-east-1.amazonaws.com',
                canonical_system='anthropic',
                provider_details={'finish_reason': 'end_turn'},
                finish_reason='stop',
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
        ]
    )


async def test_bedrock_mistral_tool_result_format(bedrock_provider: BedrockProvider):
    now = datetime.now()
    req = [
        ModelRequest(
            parts=[
                ToolReturnPart(tool_name='tool1', content={'foo': 'bar'}, tool_call_id='id1', timestamp=now),
            ],
            timestamp=IsDatetime(),
        ),
    ]

    # Models other than Mistral support toolResult.content with text, not json
    model = BedrockConverseModel('us.amazon.nova-micro-v1:0', provider=bedrock_provider)
    # Call the mapping function directly
    _, bedrock_messages = await model._map_messages(req, ModelRequestParameters(), BedrockModelSettings())  # type: ignore[reportPrivateUsage]

    assert bedrock_messages == snapshot(
        [
            {
                'role': 'user',
                'content': [
                    {'toolResult': {'toolUseId': 'id1', 'content': [{'text': '{"foo":"bar"}'}], 'status': 'success'}},
                ],
            },
        ]
    )

    # Mistral requires toolResult.content to hold json, not text
    model = BedrockConverseModel('mistral.mistral-7b-instruct-v0:2', provider=bedrock_provider)
    # Call the mapping function directly
    _, bedrock_messages = await model._map_messages(req, ModelRequestParameters(), BedrockModelSettings())  # type: ignore[reportPrivateUsage]

    assert bedrock_messages == snapshot(
        [
            {
                'role': 'user',
                'content': [
                    {'toolResult': {'toolUseId': 'id1', 'content': [{'json': {'foo': 'bar'}}], 'status': 'success'}},
                ],
            },
        ]
    )


async def test_bedrock_empty_list_tool_result_uses_non_empty_content_block(bedrock_provider: BedrockProvider):
    now = datetime.now()
    req = [
        ModelRequest(
            parts=[
                ToolReturnPart(tool_name='lookup', content=[], tool_call_id='id1', timestamp=now),
            ],
            timestamp=IsDatetime(),
        ),
    ]

    model = BedrockConverseModel('us.amazon.nova-micro-v1:0', provider=bedrock_provider)
    _, bedrock_messages = await model._map_messages(req, ModelRequestParameters(), BedrockModelSettings())  # type: ignore[reportPrivateUsage]

    assert bedrock_messages == snapshot(
        [
            {
                'role': 'user',
                'content': [
                    {'toolResult': {'toolUseId': 'id1', 'content': [{'text': '[]'}], 'status': 'success'}},
                ],
            },
        ]
    )

    model = BedrockConverseModel('mistral.mistral-7b-instruct-v0:2', provider=bedrock_provider)
    _, bedrock_messages = await model._map_messages(req, ModelRequestParameters(), BedrockModelSettings())  # type: ignore[reportPrivateUsage]

    assert bedrock_messages == snapshot(
        [
            {
                'role': 'user',
                'content': [
                    {
                        'toolResult': {
                            'toolUseId': 'id1',
                            'content': [{'json': {'return_value': []}}],
                            'status': 'success',
                        }
                    },
                ],
            },
        ]
    )


@pytest.mark.parametrize(
    ('content', 'outcome', 'expected'),
    [
        pytest.param([21, 23], 'success', [{'json': {'return_value': 21}}, {'json': {'return_value': 23}}], id='list'),
        pytest.param(7, 'success', [{'json': {'return_value': 7}}], id='number'),
        pytest.param(True, 'success', [{'json': {'return_value': True}}], id='bool'),
        pytest.param({'foo': 'bar'}, 'success', [{'json': {'foo': 'bar'}}], id='object-unchanged'),
        pytest.param(None, 'success', [{'json': None}], id='null-unchanged'),
        pytest.param(
            [{'type': 'missing', 'loc': ['country']}],
            'retried',
            [{'json': {'return_value': [{'type': 'missing', 'loc': ['country']}]}}],
            id='retried',
        ),
    ],
)
async def test_bedrock_mistral_tool_result_json_block_is_an_object_or_null(
    bedrock_provider: BedrockProvider, content: Any, outcome: Literal['success', 'retried'], expected: list[Any]
):
    """Converse takes only an object, or `null`, in a `toolResult` `json` block, so other values are wrapped.

    A unit test so each kind of value is pinned without a recording per case.
    """
    req = [
        ModelRequest(
            parts=[ToolReturnPart(tool_name='lookup', content=content, tool_call_id='id1', outcome=outcome)],
            timestamp=IsDatetime(),
        ),
    ]
    model = BedrockConverseModel('mistral.mistral-large-3-675b-instruct', provider=bedrock_provider)
    _, bedrock_messages = await model._map_messages(req, ModelRequestParameters(), BedrockModelSettings())  # type: ignore[reportPrivateUsage]

    assert bedrock_messages[0]['content'][0]['toolResult']['content'] == expected  # pyright: ignore[reportTypedDictNotRequiredAccess]


@pytest.mark.vcr(additional_matchers=['body'])
async def test_bedrock_mistral_tool_returning_list(allow_model_requests: None, bedrock_provider: BedrockProvider):
    """A tool returning a list reaches Mistral as a `toolResult` `json` object, which Converse accepts.

    The body is part of the match, so the replay fails when the request stops carrying the recorded object.
    """
    model = BedrockConverseModel('mistral.mistral-large-3-675b-instruct', provider=bedrock_provider)
    agent = Agent(model, model_settings={'temperature': 0.0})

    @agent.tool_plain
    def get_temperatures() -> list[int]:
        """Get the temperatures."""
        return [21, 23]

    result = await agent.run('Get the temperatures and report them.')
    assert result.output == snapshot(
        "The current temperatures are **21°C** and **23°C**. Is there anything else you'd like to know or do?"
    )


@pytest.mark.vcr(additional_matchers=['body'])
async def test_bedrock_mistral_output_validation_retry(allow_model_requests: None, bedrock_provider: BedrockProvider):
    """The validation errors of a retried output tool call reach Mistral as a `toolResult` `json` object.

    The body is part of the match, so the replay fails when the request stops carrying the recorded object.
    """
    model = BedrockConverseModel('mistral.mistral-large-3-675b-instruct', provider=bedrock_provider)
    attempts = 0

    class City(BaseModel):
        name: str

        @field_validator('name')
        @classmethod
        def reject_first_attempt(cls, value: str) -> str:
            nonlocal attempts
            attempts += 1
            if attempts == 1:
                raise ValueError('try again')
            return value

    agent = Agent(model, output_type=City, model_settings={'temperature': 0.0})
    result = await agent.run('What is the capital of France?')
    assert attempts == 2
    assert result.output == snapshot(City(name='The capital of France is Paris.'))


async def test_bedrock_no_tool_choice(bedrock_provider: BedrockProvider):
    my_tool = ToolDefinition(
        name='my_tool',
        description='This is my tool',
        parameters_json_schema={'type': 'object', 'title': 'Result', 'properties': {'spam': {'type': 'number'}}},
    )
    mrp = ModelRequestParameters(output_mode='tool', function_tools=[my_tool], allow_text_output=False, output_tools=[])

    # Amazon Nova supports tool_choice
    model = BedrockConverseModel('us.amazon.nova-micro-v1:0', provider=bedrock_provider)
    tool_config = model._map_tool_config(mrp, BedrockModelSettings(), [])  # type: ignore[reportPrivateUsage]

    assert tool_config == snapshot(
        {
            'tools': [
                {
                    'toolSpec': {
                        'name': 'my_tool',
                        'description': 'This is my tool',
                        'inputSchema': {
                            'json': {'type': 'object', 'title': 'Result', 'properties': {'spam': {'type': 'number'}}}
                        },
                    }
                }
            ],
            'toolChoice': {'any': {}},
        }
    )

    # Anthropic supports tool_choice
    model = BedrockConverseModel('us.anthropic.claude-3-7-sonnet-20250219-v1:0', provider=bedrock_provider)
    tool_config = model._map_tool_config(mrp, BedrockModelSettings(), [])  # type: ignore[reportPrivateUsage]

    assert tool_config == snapshot(
        {
            'tools': [
                {
                    'toolSpec': {
                        'name': 'my_tool',
                        'description': 'This is my tool',
                        'inputSchema': {
                            'json': {'type': 'object', 'title': 'Result', 'properties': {'spam': {'type': 'number'}}}
                        },
                    }
                }
            ],
            'toolChoice': {'any': {}},
        }
    )

    # Other models don't support tool_choice
    model = BedrockConverseModel('us.meta.llama4-maverick-17b-instruct-v1:0', provider=bedrock_provider)
    tool_config = model._map_tool_config(mrp, BedrockModelSettings(), [])  # type: ignore[reportPrivateUsage]

    assert tool_config == snapshot(
        {
            'tools': [
                {
                    'toolSpec': {
                        'name': 'my_tool',
                        'description': 'This is my tool',
                        'inputSchema': {
                            'json': {'type': 'object', 'title': 'Result', 'properties': {'spam': {'type': 'number'}}}
                        },
                    }
                }
            ]
        }
    )


class _NoToolsAfterFirstStep(AbstractCapability[Any]):
    """Force a final answer after the first step, the docs' `tool_choice='none'` pattern."""

    def get_model_settings(self) -> Callable[[RunContext[Any]], ModelSettings]:
        return lambda ctx: ModelSettings(tool_choice='none') if ctx.run_step >= 2 else ModelSettings()


@pytest.mark.vcr()
async def test_bedrock_tool_choice_none_after_tool_call_claude(
    allow_model_requests: None, bedrock_provider: BedrockProvider
):
    """`tool_choice='none'` after a tool call must keep `toolConfig`, which Converse requires alongside `toolUse` blocks.

    Converse has no `toolChoice.none`, so Claude gets its native `tool_choice` via `additionalModelRequestFields`, which
    stops it from calling the tool again.
    """
    model = BedrockConverseModel('us.anthropic.claude-haiku-4-5-20251001-v1:0', provider=bedrock_provider)
    agent = Agent(model, capabilities=[_NoToolsAfterFirstStep()])

    @agent.tool_plain
    def lookup(q: str) -> str:
        """Look something up. Must be called twice."""
        return 'partial; call lookup again with q="y" to get the answer'

    with capture_bedrock_request_bodies(model) as sent_requests:
        result = await agent.run('Use lookup with q="x" and follow its instructions, then answer.')

    assert [
        part.tool_name for message in result.all_messages() for part in message.parts if isinstance(part, ToolCallPart)
    ] == ['lookup']
    first, second = sent_requests
    assert second['toolConfig']['tools'] == first['toolConfig']['tools']
    assert {k: second.get(k) for k in ('toolConfig', 'additionalModelRequestFields')} == snapshot(
        {
            'toolConfig': {
                'tools': [
                    {
                        'toolSpec': {
                            'name': 'lookup',
                            'description': 'Look something up. Must be called twice.',
                            'inputSchema': {
                                'json': {
                                    'additionalProperties': False,
                                    'properties': {'q': {'type': 'string'}},
                                    'required': ['q'],
                                    'type': 'object',
                                }
                            },
                        }
                    }
                ]
            },
            'additionalModelRequestFields': {'tool_choice': {'type': 'none'}},
        }
    )


@pytest.mark.vcr()
async def test_bedrock_tool_choice_none_after_tool_call_nova(
    allow_model_requests: None, bedrock_provider: BedrockProvider
):
    """Without a native `none`, the tools are kept once history has a tool call, so Converse accepts it.

    `'none'` isn't enforced then: the model isn't prevented from calling the tools.
    """
    model = BedrockConverseModel('us.amazon.nova-pro-v1:0', provider=bedrock_provider)
    agent = Agent(model, capabilities=[_NoToolsAfterFirstStep()])

    @agent.tool_plain
    def lookup(q: str) -> str:
        """Look something up."""
        return 'the answer is 42'

    with capture_bedrock_request_bodies(model) as sent_requests:
        result = await agent.run('Use lookup with q="x", then tell me the answer.')

    assert '42' in result.output
    first, second = sent_requests
    assert second['toolConfig']['tools'] == first['toolConfig']['tools']
    assert {k: second.get(k) for k in ('toolConfig', 'additionalModelRequestFields')} == snapshot(
        {
            'toolConfig': {
                'tools': [
                    {
                        'toolSpec': {
                            'name': 'lookup',
                            'inputSchema': {
                                'json': {
                                    'additionalProperties': False,
                                    'properties': {'q': {'type': 'string'}},
                                    'required': ['q'],
                                    'type': 'object',
                                }
                            },
                            'description': 'Look something up.',
                        }
                    }
                ]
            },
            'additionalModelRequestFields': None,
        }
    )


async def test_bedrock_tool_choice_none_drops_tools_without_tool_history(bedrock_provider: BedrockProvider):
    """While history has no tool blocks, `'none'` still drops the tools, which Converse then accepts.

    Calls the mapping helpers directly because Bedrock cassettes don't match on the body, so a recording couldn't pin
    the payload. Claude's no-history case is recorded in `test_tool_choice_matrix[none-bedrock]`.
    """
    tool_def = ToolDefinition(name='my_tool', parameters_json_schema={'type': 'object', 'properties': {}})
    params = ModelRequestParameters(function_tools=[tool_def], allow_text_output=True)
    settings = BedrockModelSettings(tool_choice='none')
    model = BedrockConverseModel('us.amazon.nova-pro-v1:0', provider=bedrock_provider)
    user_turn: MessageUnionTypeDef = {'role': 'user', 'content': [{'text': 'hi'}]}

    assert model._map_tool_config(params, settings, [user_turn]) is None  # pyright: ignore[reportPrivateUsage]
    assert model._build_additional_model_request_fields(settings, params, [user_turn]) is None  # pyright: ignore[reportPrivateUsage]


async def test_bedrock_tool_choice_none_claude_respects_user_tool_choice_field(bedrock_provider: BedrockProvider):
    """A `tool_choice` the user put in `bedrock_additional_model_requests_fields` wins over the native `none`.

    Calls the helper directly: it's a pure precedence rule over settings, so a recording would add nothing.
    """
    tool_def = ToolDefinition(name='my_tool', parameters_json_schema={'type': 'object', 'properties': {}})
    params = ModelRequestParameters(function_tools=[tool_def], allow_text_output=True)
    settings = BedrockModelSettings(
        tool_choice='none', bedrock_additional_model_requests_fields={'tool_choice': {'type': 'auto'}}
    )
    model = BedrockConverseModel('us.anthropic.claude-haiku-4-5-20251001-v1:0', provider=bedrock_provider)
    tool_turn: MessageUnionTypeDef = {
        'role': 'assistant',
        'content': [{'toolUse': {'toolUseId': 't1', 'name': 'my_tool', 'input': {}}}],
    }

    assert model._build_additional_model_request_fields(settings, params, [tool_turn]) == {  # pyright: ignore[reportPrivateUsage]
        'tool_choice': {'type': 'auto'}
    }


async def test_bedrock_capability_tools_stay_off_the_wire(bedrock_provider: BedrockProvider):
    """Anthropic-on-Bedrock inherits `tool_deferral_mode` from the shared vendor profile, but the Converse
    API has no wire representation for deferred schemas — an inherited claim would render hidden
    capability-owned tools as ordinary callable `toolSpec`s before their capability loads.
    """
    model = BedrockConverseModel('us.anthropic.claude-sonnet-4-5-20250929-v1:0', provider=bedrock_provider)

    provider_profile = bedrock_provider.model_profile(model.model_name)
    assert provider_profile is not None and provider_profile.get('tool_deferral_mode') == 'standalone'
    assert model.profile.get('tool_deferral_mode') == 'standalone'
    assert model.tool_deferral_mode is None
    assert model.tool_addition_mode is None

    hidden = ToolDefinition(
        name='process_refund',
        description='Process a refund for an order.',
        parameters_json_schema={'type': 'object', 'properties': {'order_id': {'type': 'string'}}},
        defer_loading=True,
        capability_id='refunds',
    )
    visible = ToolDefinition(
        name='get_weather',
        description='Get the weather.',
        parameters_json_schema={'type': 'object', 'properties': {}},
    )
    _, prepared = model.prepare_request(None, ModelRequestParameters(function_tools=[hidden, visible]))

    tool_config = model._map_tool_config(prepared, BedrockModelSettings(), [])  # type: ignore[reportPrivateUsage]
    assert tool_config == snapshot(
        {
            'tools': [
                {
                    'toolSpec': {
                        'name': 'get_weather',
                        'inputSchema': {'json': {'type': 'object', 'properties': {}}},
                        'description': 'Get the weather.',
                    }
                }
            ],
            'toolChoice': {'auto': {}},
        }
    )


async def test_bedrock_delta_renders_announcement_and_plain_tool_spec(
    allow_model_requests: None, bedrock_provider: BedrockProvider, mocker: MockerFixture
) -> None:
    """Converse receives the fallback announcement and a callable schema without reveal metadata."""
    model = BedrockConverseModel('us.anthropic.claude-sonnet-4-5-20250929-v1:0', provider=bedrock_provider)
    tool = ToolDefinition(
        name='revealed_tool',
        description='A newly available tool.',
        parameters_json_schema={'type': 'object', 'properties': {'value': {'type': 'string'}}},
        defer_loading=True,
    )
    parameters = ModelRequestParameters(function_tools=[tool], revealed_tool_names={tool.name})
    settings, parameters = model.prepare_request(None, parameters)
    history: list[ModelMessage] = [
        ModelRequest(parts=[UserPromptPart(content='start')]),
        ModelRequest(parts=[ToolAvailabilityDeltaPart(tools_added=[tool.name])]),
    ]
    stream_bedrock_converse_mock(mocker, model.client)
    mock_converse = mocker.patch.object(model.client, 'converse')
    mock_converse.return_value = {
        'output': {'message': {'role': 'assistant', 'content': [{'text': 'ok'}]}},
        'stopReason': 'end_turn',
        'usage': {'inputTokens': 1, 'outputTokens': 1},
        'ResponseMetadata': {'HTTPStatusCode': 200},
    }

    await model.request(model.prepare_messages(history, parameters), settings, parameters)

    request = mock_converse.call_args.kwargs
    announcement = 'The following tool(s) are now available: `revealed_tool`'
    assert json.dumps(request['messages'], sort_keys=True).count(announcement) == 1
    assert request['toolConfig'] == {
        'tools': [
            {
                'toolSpec': {
                    'name': 'revealed_tool',
                    'description': 'A newly available tool.',
                    'inputSchema': {
                        'json': {
                            'type': 'object',
                            'properties': {'value': {'type': 'string'}},
                        }
                    },
                }
            }
        ],
        'toolChoice': {'auto': {}},
    }
    assert 'defer_loading' not in json.dumps(request['toolConfig'])


async def test_bedrock_tool_results_lead_multi_reveal_turn(
    allow_model_requests: None, bedrock_provider: BedrockProvider, mocker: MockerFixture
) -> None:
    """Two tools revealed in one turn keep every `toolResult` block ahead of the announcement text."""
    model = BedrockConverseModel('us.anthropic.claude-sonnet-4-5-20250929-v1:0', provider=bedrock_provider)
    tools = [
        ToolDefinition(name='first_tool', defer_loading=True),
        ToolDefinition(name='second_tool', defer_loading=True),
    ]
    parameters = ModelRequestParameters(function_tools=tools, revealed_tool_names={tool.name for tool in tools})
    settings, parameters = model.prepare_request(None, parameters)
    history: list[ModelMessage] = [
        ModelRequest(parts=[UserPromptPart(content='start')]),
        ModelResponse(
            parts=[
                ToolCallPart(tool_name='load_capability', args={'id': 'first'}, tool_call_id='tooluse_1'),
                ToolCallPart(tool_name='load_capability', args={'id': 'second'}, tool_call_id='tooluse_2'),
            ]
        ),
        ModelRequest(
            parts=[
                ToolReturnPart(tool_name='load_capability', content='loaded', tool_call_id='tooluse_1'),
                ToolAvailabilityDeltaPart(tools_added=['first_tool']),
                ToolReturnPart(tool_name='load_capability', content='loaded', tool_call_id='tooluse_2'),
                ToolAvailabilityDeltaPart(tools_added=['second_tool']),
            ]
        ),
    ]
    stream_bedrock_converse_mock(mocker, model.client)
    mock_converse = mocker.patch.object(model.client, 'converse')
    mock_converse.return_value = {
        'output': {'message': {'role': 'assistant', 'content': [{'text': 'ok'}]}},
        'stopReason': 'end_turn',
        'usage': {'inputTokens': 1, 'outputTokens': 1},
        'ResponseMetadata': {'HTTPStatusCode': 200},
    }

    await model.request(model.prepare_messages(history, parameters), settings, parameters)

    *_, last_message = mock_converse.call_args.kwargs['messages']
    assert [next(iter(block)) for block in last_message['content']] == ['toolResult', 'toolResult', 'text', 'text']
    assert [block['toolResult']['toolUseId'] for block in last_message['content'][:2]] == ['tooluse_1', 'tooluse_2']


async def test_bedrock_sanitize_tool_name_in_history(bedrock_provider: BedrockProvider):
    """Hallucinated tool names with invalid chars (e.g. dots) are sanitized when replayed to Bedrock."""
    model = BedrockConverseModel('us.amazon.nova-micro-v1:0', provider=bedrock_provider)
    messages: list[ModelMessage] = [
        ModelRequest(parts=[UserPromptPart(content='Hello')], timestamp=IsDatetime()),
        ModelResponse(
            parts=[ToolCallPart(tool_name='search.evidence invalid', args={'q': 'x'}, tool_call_id='tooluse_123')]
        ),
        ModelRequest(
            parts=[
                ToolReturnPart(
                    tool_name='search.evidence invalid',
                    content='not found',
                    tool_call_id='tooluse_123',
                    timestamp=datetime.now(),
                ),
            ],
            timestamp=IsDatetime(),
        ),
    ]

    _, bedrock_messages = await model._map_messages(messages, ModelRequestParameters(), BedrockModelSettings())  # type: ignore[reportPrivateUsage]

    assert bedrock_messages == snapshot(
        [
            {'role': 'user', 'content': [{'text': 'Hello'}]},
            {
                'role': 'assistant',
                'content': [
                    {
                        'toolUse': {
                            'toolUseId': 'tooluse_123',
                            'name': 'search_evidence_invalid',
                            'input': {'q': 'x'},
                        }
                    }
                ],
            },
            {
                'role': 'user',
                'content': [
                    {
                        'toolResult': {
                            'toolUseId': 'tooluse_123',
                            'content': [{'text': 'not found'}],
                            'status': 'success',
                        }
                    }
                ],
            },
        ]
    )


async def test_bedrock_thinking_high_openai_variant(
    allow_model_requests: None, bedrock_provider: BedrockProvider, vcr: Cassette
) -> None:
    """`thinking='high'` flows through to `additionalModelRequestFields.reasoning_effort`."""
    model = BedrockConverseModel('openai.gpt-oss-120b-1:0', provider=bedrock_provider)
    agent = Agent(model, model_settings=ModelSettings(thinking='high'))
    result = await agent.run('Reply with the single word: ok')

    sent = single_request_body(vcr)
    assert sent['additionalModelRequestFields'] == {'reasoning_effort': 'high'}
    assert result.all_messages() == snapshot(
        [
            ModelRequest(
                parts=[
                    UserPromptPart(content='Reply with the single word: ok', timestamp=IsDatetime()),
                    ModelSettingsDeltaPart(settings={'thinking': 'high'}, top_level=True),
                ],
                timestamp=IsDatetime(),
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
            ModelResponse(
                parts=[ThinkingPart(content=IsStr()), TextPart(content=IsStr())],
                usage=RequestUsage(
                    input_tokens=IsInstance(int), output_tokens=IsInstance(int), cost=Decimal('0.0000771')
                ),
                model_name='openai.gpt-oss-120b-1:0',
                model_id='bedrock:openai.gpt-oss-120b-1:0',
                timestamp=IsDatetime(),
                provider_name='bedrock',
                provider_url='https://bedrock-runtime.us-east-1.amazonaws.com',
                provider_details={'finish_reason': 'end_turn'},
                provider_response_id=IsStr(),
                finish_reason='stop',
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
        ]
    )


async def test_bedrock_thinking_true_openai_variant(
    allow_model_requests: None, bedrock_provider: BedrockProvider, vcr: Cassette
) -> None:
    """`thinking=True` maps to the default effort `'medium'` on the wire, exercising
    the `OPENAI_REASONING_EFFORT_MAP[True]` branch in isolation from `'high'`."""
    model = BedrockConverseModel('openai.gpt-oss-120b-1:0', provider=bedrock_provider)
    agent = Agent(model, model_settings=ModelSettings(thinking=True))
    await agent.run('Reply with the single word: ok')

    sent = single_request_body(vcr)
    assert sent['additionalModelRequestFields'] == {'reasoning_effort': 'medium'}


@pytest.mark.parametrize('thinking', [False, 'minimal'])
async def test_bedrock_thinking_openai_variant_lowest_effort(
    allow_model_requests: None, bedrock_provider: BedrockProvider, vcr: Cassette, thinking: ThinkingLevel
) -> None:
    """`thinking=False` and `'minimal'` on gpt-oss send `reasoning_effort='low'`: Converse rejects `'none'` as
    unsupported and `'minimal'` as invalid, so `low` is the least reasoning gpt-oss accepts."""
    model = BedrockConverseModel('openai.gpt-oss-120b-1:0', provider=bedrock_provider)
    agent = Agent(model, model_settings=ModelSettings(thinking=thinking))
    await agent.run('Reply with the single word: ok')

    sent = single_request_body(vcr)
    assert sent['additionalModelRequestFields'] == {'reasoning_effort': 'low'}


@pytest.mark.parametrize(
    ('thinking', 'reasoning'),
    [
        (False, {'effort': 'none'}),
        ('minimal', {'effort': 'low'}),
        ('xhigh', {'effort': 'xhigh'}),
    ],
)
async def test_bedrock_thinking_openai_responses_variant(
    allow_model_requests: None,
    bedrock_provider: BedrockProvider,
    vcr: Cassette,
    thinking: ThinkingLevel,
    reasoning: dict[str, str],
) -> None:
    """GPT-5.6 on Converse takes unified `thinking` as the Responses API `reasoning` object.

    `thinking=False` sends `effort='none'` and the model answers without reasoning; `'minimal'`, which
    GPT-5.6 rejects, maps to `'low'`.
    """
    model = BedrockConverseModel('us.openai.gpt-5.6-luna', provider=bedrock_provider)
    agent = Agent(model, model_settings=ModelSettings(thinking=thinking))
    with capture_bedrock_request_bodies(model) as sent_requests:
        result = await agent.run(
            'How many positive integers below 10000 have a digit sum of exactly 20? Reply with only the number.'
        )

    assert [sent['additionalModelRequestFields'] for sent in sent_requests] == [{'reasoning': reasoning}]
    response = result.all_messages()[-1]
    assert isinstance(response, ModelResponse)
    assert any(isinstance(part, ThinkingPart) for part in response.parts) is (thinking is not False)


async def test_bedrock_thinking_openai_responses_variant_keeps_tool_output(
    allow_model_requests: None, bedrock_provider: BedrockProvider, vcr: Cassette
) -> None:
    """GPT-5.6 and GPT-6 accept output tools while they reason, so `thinking` leaves Tool Output in place.

    The guards for the other non-Anthropic variants would raise a `UserError` here or switch to prompted output.
    GPT-5.6 Luna's profile doesn't enable forced tool choice, so the output tool is offered without forcing it.
    """

    class DigitCount(BaseModel):
        count: int

    model = BedrockConverseModel('us.openai.gpt-5.6-luna', provider=bedrock_provider)
    agent = Agent(model, output_type=ToolOutput(DigitCount), model_settings=ModelSettings(thinking='low'))
    with capture_bedrock_request_bodies(model) as sent_requests:
        result = await agent.run('How many positive integers below 10000 have a digit sum of exactly 20?')

    assert result.output == snapshot(DigitCount(count=633))
    assert [
        (
            sent['additionalModelRequestFields'],
            [tool['toolSpec']['name'] for tool in sent['toolConfig']['tools']],
            sent['toolConfig'].get('toolChoice'),
        )
        for sent in sent_requests
    ] == snapshot(
        [
            ({'reasoning': {'effort': 'low'}}, ['final_result'], None),
            ({'reasoning': {'effort': 'low'}}, ['final_result'], None),
        ]
    )


async def test_bedrock_thinking_false_openai_responses_variant_always_on(
    allow_model_requests: None, bedrock_provider: BedrockProvider, vcr: Cassette
) -> None:
    """GPT-6 Astra rejects `effort='none'`, so `thinking=False` sends its lowest effort instead."""
    model = BedrockConverseModel('global.openai.gpt-6-astra', provider=bedrock_provider)
    agent = Agent(model, model_settings=ModelSettings(thinking=False))
    with capture_bedrock_request_bodies(model) as sent_requests:
        await agent.run('Reply with the single word: ok')

    assert [sent['additionalModelRequestFields'] for sent in sent_requests] == [{'reasoning': {'effort': 'low'}}]


async def test_bedrock_thinking_high_qwen_variant(
    allow_model_requests: None, bedrock_provider: BedrockProvider, vcr: Cassette
) -> None:
    """`thinking='high'` flows through to `additionalModelRequestFields.reasoning_config`."""
    model = BedrockConverseModel('qwen.qwen3-32b-v1:0', provider=bedrock_provider)
    agent = Agent(model, model_settings=ModelSettings(thinking='high'))
    result = await agent.run('Reply with the single word: ok')

    # `single_request_body` not used here because qwen3-32b wraps its initial reply in
    # `<think>` tags, leaving empty visible text and triggering pydantic-ai's
    # output-validation retry — the cassette captures two recorded interactions. We
    # only need to assert on the wire shape of the first one.
    sent = request_json(vcr.requests[0])
    assert sent['additionalModelRequestFields'] == {'reasoning_config': 'high'}
    # Loose response-shape pin: at least one ThinkingPart survives the
    # validation-retry roundtrip and reaches the final response.
    assert any(isinstance(p, ThinkingPart) for p in result.response.parts)


async def test_bedrock_thinking_false_qwen_variant(
    allow_model_requests: None, bedrock_provider: BedrockProvider, vcr: Cassette
) -> None:
    """`thinking=False` on qwen3 sends `reasoning_config='none'`, and the response carries no reasoning."""
    model = BedrockConverseModel('qwen.qwen3-32b-v1:0', provider=bedrock_provider)
    agent = Agent(model, model_settings=ModelSettings(thinking=False))
    result = await agent.run('Reply with the single word: ok')

    sent = single_request_body(vcr)
    assert sent['additionalModelRequestFields'] == {'reasoning_config': 'none'}
    assert not any(isinstance(p, ThinkingPart) for p in result.response.parts)


async def test_bedrock_thinking_true_qwen_variant(
    allow_model_requests: None, bedrock_provider: BedrockProvider, vcr: Cassette
) -> None:
    """`thinking=True` → `reasoning_config='high'` on the wire (Qwen accepts only `{low, high}`)."""
    model = BedrockConverseModel('qwen.qwen3-32b-v1:0', provider=bedrock_provider)
    agent = Agent(model, model_settings=ModelSettings(thinking=True))
    await agent.run('Reply with the single word: ok')

    sent = single_request_body(vcr)
    assert sent['additionalModelRequestFields'] == {'reasoning_config': 'high'}


async def test_bedrock_qwen_stream_whitespace_text_blocks(
    allow_model_requests: None, bedrock_provider: BedrockProvider
) -> None:
    """A Qwen stream's whitespace-only text blocks, which `Converse` leaves out, build no parts.

    Ahead of a tool call, `ConverseStream` sends a text block of `''` before the reasoning and one of `'\\n\\n'` after
    it, while `Converse` returns only the reasoning and the tool call. The profile's
    `ignore_streamed_leading_whitespace` drops the two blocks, so both build the same parts.
    """
    model = BedrockConverseModel('qwen.qwen3-32b-v1:0', provider=bedrock_provider)
    params = ModelRequestParameters(
        function_tools=[
            ToolDefinition(
                name='get_weather',
                description='Get the weather for a city',
                parameters_json_schema={
                    'type': 'object',
                    'properties': {'city': {'type': 'string'}},
                    'required': ['city'],
                },
            )
        ]
    )
    messages: list[ModelMessage] = [ModelRequest.user_text_prompt('What is the weather in Paris?')]
    settings = ModelSettings(thinking='high')

    response = await model.request(messages, settings, params)
    async with model.request_stream(messages, settings, params) as stream:
        async for _ in stream:
            pass

    assert [type(part).__name__ for part in response.parts] == snapshot(['ThinkingPart', 'ToolCallPart'])
    assert [type(part).__name__ for part in stream.get().parts] == snapshot(['ThinkingPart', 'ToolCallPart'])


async def test_bedrock_top_k_anthropic_variant(
    allow_model_requests: None, bedrock_provider: BedrockProvider, vcr: Cassette
) -> None:
    """Unified `top_k` rides in `additionalModelRequestFields` as a flat `top_k` for Anthropic models.

    Bedrock's `inferenceConfig` has no `topK` field, so the setting can only reach Claude here.
    """
    model = BedrockConverseModel('us.anthropic.claude-sonnet-4-5-20250929-v1:0', provider=bedrock_provider)
    agent = Agent(model, model_settings=ModelSettings(top_k=20))
    result = await agent.run('Reply with the single word: ok')

    sent = single_request_body(vcr)
    assert sent['additionalModelRequestFields'] == {'top_k': 20}
    assert 'topK' not in sent['inferenceConfig']
    assert result.output == IsStr()


async def test_bedrock_top_k_nova_variant(
    allow_model_requests: None, bedrock_provider: BedrockProvider, vcr: Cassette
) -> None:
    """Unified `top_k` rides in `additionalModelRequestFields` nested under `inferenceConfig.topK` for Nova models."""
    model = BedrockConverseModel('us.amazon.nova-micro-v1:0', provider=bedrock_provider)
    agent = Agent(model, model_settings=ModelSettings(top_k=20))
    result = await agent.run('Reply with the single word: ok')

    sent = single_request_body(vcr)
    assert sent['additionalModelRequestFields'] == {'inferenceConfig': {'topK': 20}}
    assert result.output == IsStr()


@pytest.mark.parametrize(
    ('model_name', 'model_settings', 'expected_operation', 'expected_inference_config'),
    [
        # Bedrock's own default for Claude Opus 5.5 is 4096, which thinking counts toward.
        pytest.param('us.anthropic.claude-opus-5-5', {}, 'ConverseStream', {'maxTokens': 128000}, id='claude-default'),
        pytest.param(
            'us.anthropic.claude-opus-5-5', {'max_tokens': 1000}, 'Converse', {'maxTokens': 1000}, id='claude-explicit'
        ),
        # Bedrock rejects a `max_tokens` above Claude Haiku 4.5's 64,000-token maximum output, so it's lowered to it.
        pytest.param(
            'us.anthropic.claude-haiku-4-5-20251001-v1:0',
            {'max_tokens': 100_000},
            'Converse',
            {'maxTokens': 64000},
            id='claude-explicit-above-maximum',
        ),
        pytest.param('us.amazon.nova-micro-v1:0', {}, 'Converse', {}, id='non-claude-default'),
    ],
)
async def test_bedrock_default_max_tokens(
    allow_model_requests: None,
    bedrock_provider: BedrockProvider,
    model_name: str,
    model_settings: ModelSettings,
    expected_operation: Literal['Converse', 'ConverseStream'],
    expected_inference_config: dict[str, Any],
) -> None:
    """Without `max_tokens`, Claude gets its maximum output, and the request is streamed behind the scenes, since a
    response that long can outlast the read timeout. An explicit `max_tokens` and other models keep `Converse`, and an
    explicit `max_tokens` above Claude's maximum output is lowered to it."""
    model = BedrockConverseModel(model_name, provider=bedrock_provider)
    with capture_bedrock_request_bodies(model, expected_operation) as bodies:
        result = await Agent(model).run('Reply with the single word: ok', model_settings=model_settings)

    assert [body['inferenceConfig'] for body in bodies] == [expected_inference_config]
    assert result.output == IsStr()
    assert result.response.finish_reason == 'stop'


@pytest.mark.parametrize('cancel', [False, True], ids=['error', 'cancel'])
async def test_bedrock_default_max_tokens_stream_closed_on_failure(
    allow_model_requests: None, bedrock_provider: BedrockProvider, mocker: MockerFixture, cancel: bool
) -> None:
    """The stream `request()` opens behind the scenes is closed when it fails or the request is cancelled.

    Mocked: a cassette can't break a stream off mid-response or cancel the request while it's read.
    """
    model = BedrockConverseModel('us.anthropic.claude-opus-5-5', provider=bedrock_provider)
    closed: list[bool] = []

    with anyio.CancelScope() as scope:

        class Stream:
            """Like botocore's `EventStream`, a failing stream stays open until it's closed."""

            def __iter__(self) -> Iterator[dict[str, Any]]:
                yield {'messageStart': {'role': 'assistant'}}
                if cancel:
                    anyio.from_thread.run_sync(scope.cancel)
                    yield {'contentBlockDelta': {'contentBlockIndex': 0, 'delta': {'text': 'Hel'}}}
                raise ClientError(
                    {'Error': {'Code': 'ServiceUnavailableException', 'Message': 'broken'}}, 'ConverseStream'
                )

            def close(self) -> None:
                closed.append(True)

        mocker.patch.object(model.client, 'converse_stream', return_value={'stream': Stream(), 'ResponseMetadata': {}})
        if cancel:
            await model.request([ModelRequest.user_text_prompt('hi')], None, ModelRequestParameters())
        else:
            with pytest.raises(ModelHTTPError) as exc_info:
                await model.request([ModelRequest.user_text_prompt('hi')], None, ModelRequestParameters())
            assert exc_info.value.status_code == 503

    assert scope.cancelled_caught == cancel
    assert closed == [True]


async def test_bedrock_top_k_user_field_takes_precedence(
    allow_model_requests: None, bedrock_provider: BedrockProvider, mocker: MockerFixture
) -> None:
    """A user-supplied `bedrock_additional_model_requests_fields['top_k']` is never clobbered by unified `top_k`.

    No-network: the assertion is on the outgoing request shape, which a cassette matcher wouldn't pin.
    """
    model = BedrockConverseModel('us.anthropic.claude-sonnet-4-5-20250929-v1:0', provider=bedrock_provider)
    model_settings = BedrockModelSettings(top_k=20, bedrock_additional_model_requests_fields={'top_k': 5})
    agent = Agent(model, model_settings=model_settings)

    stream_bedrock_converse_mock(mocker, model.client)
    mock_converse = mocker.patch.object(model.client, 'converse')
    mock_converse.return_value = {
        'output': {'message': {'role': 'assistant', 'content': [{'text': 'hello'}]}},
        'stopReason': 'end_turn',
        'usage': {'inputTokens': 1, 'outputTokens': 1},
        'ResponseMetadata': {'HTTPStatusCode': 200},
    }

    await agent.run('What is the capital of France?')

    _, kwargs = mock_converse.call_args
    assert kwargs['additionalModelRequestFields'] == {'top_k': 5}


async def test_bedrock_top_k_nova_merges_with_user_inference_config(
    allow_model_requests: None, bedrock_provider: BedrockProvider, mocker: MockerFixture
) -> None:
    """For Nova, unified `top_k` merges into a user-supplied `inferenceConfig` without dropping its other fields.

    No-network: the assertion is on the outgoing request shape, which a cassette matcher wouldn't pin. The Nova
    branch checks the nested `topK` key (not the parent `inferenceConfig`), so an unrelated field doesn't suppress it.
    A user-supplied `topK` still wins.
    """
    model = BedrockConverseModel('us.amazon.nova-micro-v1:0', provider=bedrock_provider)
    user_inference_config = {'maxTokens': 100}
    model_settings = BedrockModelSettings(
        top_k=20, bedrock_additional_model_requests_fields={'inferenceConfig': user_inference_config}
    )
    agent = Agent(model, model_settings=model_settings)

    mock_converse = mocker.patch.object(model.client, 'converse')
    mock_converse.return_value = {
        'output': {'message': {'role': 'assistant', 'content': [{'text': 'hello'}]}},
        'stopReason': 'end_turn',
        'usage': {'inputTokens': 1, 'outputTokens': 1},
        'ResponseMetadata': {'HTTPStatusCode': 200},
    }

    await agent.run('What is the capital of France?')

    _, kwargs = mock_converse.call_args
    assert kwargs['additionalModelRequestFields'] == {'inferenceConfig': {'maxTokens': 100, 'topK': 20}}
    # The user's settings dict is not mutated in place.
    assert user_inference_config == {'maxTokens': 100}


async def test_bedrock_top_k_nova_user_top_k_takes_precedence(
    allow_model_requests: None, bedrock_provider: BedrockProvider, mocker: MockerFixture
) -> None:
    """A user-supplied `inferenceConfig['topK']` is never clobbered by unified `top_k` for Nova.

    No-network: the assertion is on the outgoing request shape, which a cassette matcher wouldn't pin.
    """
    model = BedrockConverseModel('us.amazon.nova-micro-v1:0', provider=bedrock_provider)
    model_settings = BedrockModelSettings(
        top_k=20, bedrock_additional_model_requests_fields={'inferenceConfig': {'topK': 5}}
    )
    agent = Agent(model, model_settings=model_settings)

    mock_converse = mocker.patch.object(model.client, 'converse')
    mock_converse.return_value = {
        'output': {'message': {'role': 'assistant', 'content': [{'text': 'hello'}]}},
        'stopReason': 'end_turn',
        'usage': {'inputTokens': 1, 'outputTokens': 1},
        'ResponseMetadata': {'HTTPStatusCode': 200},
    }

    await agent.run('What is the capital of France?')

    _, kwargs = mock_converse.call_args
    assert kwargs['additionalModelRequestFields'] == {'inferenceConfig': {'topK': 5}}


async def test_bedrock_top_k_unsupported_family_dropped(
    allow_model_requests: None, bedrock_provider: BedrockProvider, mocker: MockerFixture
) -> None:
    """Models without a `bedrock_top_k_variant` (e.g. Mistral) silently drop `top_k`.

    No-network: Bedrock 400s on an unrecognized `additionalModelRequestFields` key, so forwarding `top_k`
    to a family that doesn't accept it would be a regression — the field must be absent here.
    """
    model = BedrockConverseModel('mistral.mistral-large-2402-v1:0', provider=bedrock_provider)
    agent = Agent(model, model_settings=ModelSettings(top_k=20))

    mock_converse = mocker.patch.object(model.client, 'converse')
    mock_converse.return_value = {
        'output': {'message': {'role': 'assistant', 'content': [{'text': 'hello'}]}},
        'stopReason': 'end_turn',
        'usage': {'inputTokens': 1, 'outputTokens': 1},
        'ResponseMetadata': {'HTTPStatusCode': 200},
    }

    await agent.run('What is the capital of France?')

    _, kwargs = mock_converse.call_args
    assert 'additionalModelRequestFields' not in kwargs


async def test_bedrock_top_p_zero_reaches_inference_config(
    allow_model_requests: None, bedrock_provider: BedrockProvider, mocker: MockerFixture
) -> None:
    model = BedrockConverseModel('us.amazon.nova-micro-v1:0', provider=bedrock_provider)
    agent = Agent(model, model_settings=ModelSettings(top_p=0.0))

    mock_converse = mocker.patch.object(model.client, 'converse')
    mock_converse.return_value = {
        'output': {'message': {'role': 'assistant', 'content': [{'text': 'hello'}]}},
        'stopReason': 'end_turn',
        'usage': {'inputTokens': 1, 'outputTokens': 1},
        'ResponseMetadata': {'HTTPStatusCode': 200},
    }

    await agent.run('What is the capital of France?')

    _, kwargs = mock_converse.call_args
    assert kwargs['inferenceConfig']['topP'] == 0.0


async def test_bedrock_model_stream_empty_text_delta(allow_model_requests: None, bedrock_provider: BedrockProvider):
    model = BedrockConverseModel(model_name='openai.gpt-oss-120b-1:0', provider=bedrock_provider)
    agent = Agent(model)

    result: AgentRunResult | None = None
    events: list[AgentStreamEvent] = []
    async with agent.run_stream_events('Hi') as event_stream:
        async for event in event_stream:
            if isinstance(event, AgentRunResultEvent):
                result = event.result
            else:
                events.append(event)

    assert result is not None
    # The response stream contains `{'contentBlockDelta': {'delta': {'text': ''}, 'contentBlockIndex': 0}}`, but our response should not have any empty text parts.
    assert not any(part.content == '' for part in result.response.parts if isinstance(part, TextPart))
    assert events == snapshot(
        [
            PartStartEvent(
                index=0,
                part=ThinkingPart(
                    content='The user just says "Hi". We need to respond appropriately, friendly greeting. No special instructions. Should be short.'
                ),
            ),
            PartEndEvent(
                index=0,
                part=ThinkingPart(
                    content='The user just says "Hi". We need to respond appropriately, friendly greeting. No special instructions. Should be short.'
                ),
                next_part_kind='text',
            ),
            PartStartEvent(index=1, part=TextPart(content='Hello! How can I help'), previous_part_kind='thinking'),
            FinalResultEvent(tool_name=None, tool_call_id=None),
            PartDeltaEvent(index=1, delta=TextPartDelta(content_delta=' you today?')),
            PartEndEvent(index=1, part=TextPart(content='Hello! How can I help you today?')),
        ]
    )


@pytest.mark.parametrize(
    ('model_id', 'expected_output'),
    [
        ('qwen.qwen3-coder-next', 'Paris'),
        ('moonshot.kimi-k2-thinking', 'Paris'),
        ('us.amazon.nova-micro-v1:0', '\n\nParis'),
    ],
)
async def test_bedrock_stream_whitespace_only_leading_delta(
    allow_model_requests: None,
    bedrock_provider: BedrockProvider,
    mocker: MockerFixture,
    model_id: str,
    expected_output: str,
):
    model = BedrockConverseModel(model_id, provider=bedrock_provider)
    agent = Agent(model=model)

    def _stream() -> Iterator[dict[str, Any]]:
        yield {'messageStart': {'role': 'assistant'}}
        yield {'contentBlockDelta': {'contentBlockIndex': 0, 'delta': {'text': '\n\n'}}}
        yield {'contentBlockDelta': {'contentBlockIndex': 0, 'delta': {'text': 'Paris'}}}
        yield {'contentBlockStop': {'contentBlockIndex': 0}}
        yield {'messageStop': {'stopReason': 'end_turn'}}

    mock_converse_stream = mocker.patch.object(model.client, 'converse_stream')
    mock_converse_stream.return_value = {'stream': _stream(), 'ResponseMetadata': {'RequestId': 'stub'}}

    async with agent.run_stream('What is the capital of France?') as result:
        output = await result.get_output()

    assert output == expected_output


@pytest.mark.parametrize('error_kind', ['read-timeout', 'connection-reset'])
async def test_bedrock_stream_transport_error_mid_stream(
    allow_model_requests: None, bedrock_provider: BedrockProvider, mocker: MockerFixture, error_kind: str
):
    """botocore reads an event stream straight from the urllib3 response, so a connection that breaks off mid-stream
    raises the raw urllib3 error; it surfaces as `ModelAPIError`.

    Not a VCR test: a cassette can't replay a broken-off connection.
    """
    error = (
        Urllib3ReadTimeoutError(HTTPConnectionPool('localhost'), '', 'Read timed out.')
        if error_kind == 'read-timeout'
        else Urllib3ProtocolError('Connection broken: reset')
    )
    model = BedrockConverseModel('us.amazon.nova-micro-v1:0', provider=bedrock_provider)

    def _stream() -> Iterator[dict[str, Any]]:
        yield {'messageStart': {'role': 'assistant'}}
        yield {'contentBlockDelta': {'contentBlockIndex': 0, 'delta': {'text': 'Hello'}}}
        raise error

    mock_converse_stream = mocker.patch.object(model.client, 'converse_stream')
    mock_converse_stream.return_value = {'stream': _stream(), 'ResponseMetadata': {'RequestId': 'stub'}}

    with pytest.raises(ModelAPIError) as exc_info:
        async with Agent(model).run_stream('hello') as result:
            await result.get_output()

    assert type(exc_info.value) is (ModelTimeoutError if error_kind == 'read-timeout' else ModelConnectionError)
    assert exc_info.value.phase == 'read'
    assert exc_info.value.__cause__ is error


async def test_bedrock_stream_first_event_error_falls_back(
    allow_model_requests: None, bedrock_provider: BedrockProvider, mocker: MockerFixture
):
    """A throttling error as the first ConverseStream event fires `FallbackModel`'s default `fallback_on`.

    Not a VCR test: Bedrock doesn't throttle on demand. https://github.com/pydantic/pydantic-ai/issues/10364
    """

    def _stream() -> Iterator[dict[str, Any]]:
        raise EventStreamError({'Error': {'Code': 'throttlingException', 'Message': 'slow down'}}, 'ConverseStream')
        yield {}  # pragma: no cover

    model = BedrockConverseModel('us.amazon.nova-micro-v1:0', provider=bedrock_provider)
    mock_converse_stream = mocker.patch.object(model.client, 'converse_stream')
    mock_converse_stream.return_value = {'stream': _stream(), 'ResponseMetadata': {'RequestId': 'stub'}}
    agent = Agent(FallbackModel(model, TestModel(custom_output_text='from fallback')))

    async with agent.run_stream('hello') as result:
        output = await result.get_output()

    assert output == 'from fallback'
    response = result.all_messages()[-1]
    assert isinstance(response, ModelResponse)
    assert response.failed_attempts == snapshot(
        [
            ModelRequestAttempt(
                model_name='us.amazon.nova-micro-v1:0',
                provider_name='bedrock',
                outcome='error',
                error="ModelRateLimitError: status_code: 429, model_name: us.amazon.nova-micro-v1:0, body: {'Error': {'Code': 'throttlingException', 'Message': 'slow down'}}",
                timestamp=IsDatetime(),
                duration=IsInstance(timedelta),
            )
        ]
    )


async def test_bedrock_stream_cancel_suppresses_urllib3_error(
    allow_model_requests: None, bedrock_provider: BedrockProvider, mocker: MockerFixture
):
    """`cancel()` closing the event stream mid-read can make the next read raise a raw urllib3 error; it cancels cleanly.

    Not a VCR test: a cassette can't replay a connection torn down mid-read.
    """

    class _EventStream:
        def __init__(self) -> None:
            self.closed = False
            self._events = iter(
                [
                    {'messageStart': {'role': 'assistant'}},
                    {'contentBlockDelta': {'contentBlockIndex': 0, 'delta': {'text': 'Hello'}}},
                ]
            )

        def __iter__(self) -> _EventStream:
            return self

        def __next__(self) -> dict[str, Any]:
            if self.closed:
                raise Urllib3ProtocolError('Connection broken: closed')
            return next(self._events)

        def close(self) -> None:
            self.closed = True

    model = BedrockConverseModel('us.amazon.nova-micro-v1:0', provider=bedrock_provider)
    mock_converse_stream = mocker.patch.object(model.client, 'converse_stream')
    mock_converse_stream.return_value = {'stream': _EventStream(), 'ResponseMetadata': {'RequestId': 'stub'}}

    async with model.request_stream([ModelRequest.user_text_prompt('hi')], None, ModelRequestParameters()) as stream:
        iterator = stream.__aiter__()
        await iterator.__anext__()
        await stream.cancel()
        async for _ in iterator:
            pass

    assert stream.get().state == 'interrupted'


@pytest.mark.vcr()
async def test_bedrock_error(allow_model_requests: None, bedrock_provider: BedrockProvider):
    """Test that errors convert to ModelHTTPError."""
    model_id = 'us.does-not-exist-model-v1:0'
    model = BedrockConverseModel(model_id, provider=bedrock_provider)
    agent = Agent(model)

    with pytest.raises(ModelHTTPError) as exc_info:
        await agent.run('hello')

    assert exc_info.value.status_code == 400
    assert exc_info.value.model_name == model_id
    assert exc_info.value.body.get('Error', {}).get('Message') == 'The provided model identifier is invalid.'  # type: ignore[union-attr]


@pytest.mark.vcr()
async def test_bedrock_streaming_error(allow_model_requests: None, bedrock_provider: BedrockProvider):
    """Test that errors during streaming convert to ModelHTTPError."""
    model_id = 'us.does-not-exist-model-v1:0'
    model = BedrockConverseModel(model_id, provider=bedrock_provider)
    agent = Agent(model)

    with pytest.raises(ModelHTTPError) as exc_info:
        async with agent.run_stream('hello'):
            pass

    assert exc_info.value.status_code == 400
    assert exc_info.value.model_name == model_id
    assert exc_info.value.body.get('Error', {}).get('Message') == 'The provided model identifier is invalid.'  # type: ignore[union-attr]


@pytest.mark.vcr()
@pytest.mark.parametrize(
    'model_name',
    [
        pytest.param('us.anthropic.claude-sonnet-4-5-20250929-v1:0', id='claude-sonnet-4-5'),
        pytest.param('us.amazon.nova-lite-v1:0', id='nova-lite'),
    ],
)
async def test_bedrock_cache_point_adds_cache_control(
    allow_model_requests: None, bedrock_provider: BedrockProvider, model_name: BedrockModelName
):
    """Record a real Bedrock call to confirm cache points reach AWS (requires ~1k tokens)."""
    model = BedrockConverseModel(model_name, provider=bedrock_provider)
    agent = Agent(
        model,
        system_prompt='YOU MUST RESPONSE ONLY WITH SINGLE NUMBER\n' * 50,  # More tokens to activate a cache
        model_settings=BedrockModelSettings(bedrock_cache_instructions=True),
    )
    long_context = 'ONLY SINGLE NUMBER IN RESPONSE\n' * 100  # More tokens to activate a cache

    result = await agent.run([long_context, CachePoint(), 'Response only number What is 2 + 3'])
    assert result.output == snapshot('5')
    # Different tokens usage depending on a model - could be written or read depending on the cassette read/write
    usage = result.usage
    assert usage.cache_write_tokens >= 1000 or usage.cache_read_tokens >= 1000
    assert usage.input_tokens >= usage.cache_write_tokens + usage.cache_read_tokens


async def test_bedrock_cache_usage_includes_cache_tokens(allow_model_requests: None, bedrock_provider: BedrockProvider):
    model = BedrockConverseModel('us.anthropic.claude-sonnet-4-5-20250929-v1:0', provider=bedrock_provider)
    agent = Agent(
        model,
        system_prompt='YOU MUST RESPONSE ONLY WITH SINGLE NUMBER\n' * 50,  # More tokens to activate a cache
        model_settings=BedrockModelSettings(bedrock_cache_instructions=True),
    )
    long_context = 'ONLY SINGLE NUMBER IN RESPONSE\n' * 100  # More tokens to activate a cache

    result = await agent.run([long_context, CachePoint(), 'Response only number What is 2 + 3'])
    assert result.output == snapshot('5')
    assert result.usage == snapshot(
        RunUsage(input_tokens=1517, cache_read_tokens=1503, output_tokens=5, requests=1, cost=Decimal('0.00062469'))
    )


@pytest.mark.vcr()
async def test_bedrock_cache_write_and_read(allow_model_requests: None, bedrock_provider: BedrockProvider):
    """Integration test covering all cache settings using a recorded cassette.

    This test enables all 3 cache settings plus 2 manual CachePoints (5 total),
    which triggers the _limit_cache_points logic to strip the oldest one (limit is 4).
    """
    model = BedrockConverseModel('us.anthropic.claude-sonnet-4-5-20250929-v1:0', provider=bedrock_provider)
    agent = Agent(
        model,
        system_prompt='YOU MUST RESPONSE ONLY WITH SINGLE NUMBER\n' * 50,  # More tokens to activate a cache
        model_settings=BedrockModelSettings(
            bedrock_cache_instructions=True,  # 1 cache point
            bedrock_cache_tool_definitions=True,  # 1 cache point
            bedrock_cache_messages=True,  # 1 cache point (on last user message)
        ),
    )

    # Both tool bodies below are exercised via the agent call, not directly.
    @agent.tool_plain
    def catalog_lookup() -> str:  # pragma: no cover
        return 'catalog-ok'

    @agent.tool_plain
    def diagnostics() -> str:  # pragma: no cover
        return 'diagnostics-ok'

    long_context = 'Newer response with something except single number\n' * 10
    document = BinaryContent(data=b'You are a great mathematician', media_type='text/plain')
    # 2 CachePoints, more that maximum allowed, so will be stripped.
    run_args = [long_context, CachePoint(), document, CachePoint(), 'What is 10 + 11?']

    first = await agent.run(run_args)
    assert first.output == snapshot("""\
The answer to 10 + 11 is **21**.

This is a simple addition problem where we combine ten and eleven to get twenty-one.\
""")
    first_usage = first.usage
    assert first_usage == snapshot(
        RunUsage(
            input_tokens=1324,
            cache_write_5m_tokens=1321,
            cache_write_tokens=1321,
            output_tokens=36,
            requests=1,
            cost=Decimal('0.006053025'),
        )
    )

    second = await agent.run(run_args)
    assert second.output == snapshot('21')
    second_usage = second.usage
    assert second_usage == snapshot(
        RunUsage(input_tokens=1324, output_tokens=5, cache_read_tokens=1321, requests=1, cost=Decimal('0.00052833'))
    )


@pytest.mark.vcr()
@pytest.mark.parametrize(
    'model_name,cache,expected_cache_point,expected_usage',
    [
        pytest.param(
            'us.anthropic.claude-sonnet-5',
            True,
            # No `ttl`, matching what `bedrock_cache_instructions=True` sends.
            {'cachePoint': {'type': 'default'}},
            snapshot(
                (
                    RunUsage(
                        cache_write_tokens=8442,
                        output_tokens=4,
                        cache_write_5m_tokens=8442,
                        input_tokens=8444,
                        cost=Decimal('0.0232639'),
                        requests=1,
                    ),
                    RunUsage(
                        output_tokens=5,
                        input_tokens=8444,
                        cache_read_tokens=8442,
                        cost=Decimal('0.00191664'),
                        requests=1,
                    ),
                )
            ),
            id='default',
        ),
        pytest.param(
            'us.anthropic.claude-sonnet-5',
            '1h',
            {'cachePoint': {'type': 'default', 'ttl': '1h'}},
            snapshot(
                (
                    RunUsage(
                        cache_write_tokens=8445,
                        cache_write_1h_tokens=8445,
                        output_tokens=5,
                        input_tokens=8447,
                        cost=Decimal('0.0372174'),
                        requests=1,
                    ),
                    RunUsage(
                        output_tokens=5,
                        input_tokens=8447,
                        cache_read_tokens=8445,
                        cost=Decimal('0.0019173'),
                        requests=1,
                    ),
                )
            ),
            id='1h',
        ),
        pytest.param(
            'us.anthropic.claude-haiku-5-5',
            '1h',
            {'cachePoint': {'type': 'default', 'ttl': '1h'}},
            snapshot(
                (
                    RunUsage(
                        cache_write_1h_tokens=8502,
                        input_tokens=8506,
                        cache_write_tokens=8502,
                        output_tokens=5,
                        cost=Decimal('0.00187363'),
                        requests=1,
                    ),
                    RunUsage(
                        cache_read_tokens=8502,
                        input_tokens=8506,
                        output_tokens=5,
                        cost=Decimal('0.000096712'),
                        requests=1,
                    ),
                )
            ),
            id='haiku-5-5-1h',
        ),
    ],
)
async def test_unified_cache_writes_then_reads_real_api(
    allow_model_requests: None,
    bedrock_provider: BedrockProvider,
    model_name: str,
    cache: Literal[True, '1h'],
    expected_cache_point: dict[str, Any],
    expected_usage: tuple[RunUsage, RunUsage],
):
    """The unified `cache` setting places cache points after the tool definitions and the instructions,
    with the requested TTL, and Bedrock accepts them.

    The same prompt is sent twice: the first run writes the prefix to the cache and the second reads it back.
    """
    model = BedrockConverseModel(model_name, provider=bedrock_provider)
    agent = Agent(
        model,
        # Distinct per case, so that recording one case doesn't read the cache the other wrote.
        instructions=f'You are a concise Python assistant (cache setting: {cache!r}). '
        + 'Answer questions about Python concisely. ' * 650,
        model_settings=ModelSettings(cache=cache),
    )

    @agent.tool_plain
    def get_weather(city: str) -> str:  # pragma: no cover
        return f'Sunny in {city}'

    prompt = 'Name one Python web framework, in one word.'
    with capture_bedrock_request_bodies(model) as sent_requests:
        first = await agent.run(prompt)
        second = await agent.run(prompt)

    assert [
        {
            'system': [block for block in body['system'] if 'cachePoint' in block],
            'tools': [tool for tool in body['toolConfig']['tools'] if 'cachePoint' in tool],
        }
        for body in sent_requests
    ] == [{'system': [expected_cache_point], 'tools': [expected_cache_point]}] * 2
    assert (first.usage, second.usage) == expected_usage


@pytest.mark.vcr()
async def test_unified_cache_reads_history_after_wide_turn_real_api(
    allow_model_requests: None, bedrock_provider: BedrockProvider
):
    """With `cache=True`, a direct `model.request()` caches the conversation, and the next request reads it
    back even after a turn with 12 parallel tool calls.

    Bedrock looks back only about 20 content blocks from a cache breakpoint for an earlier cache entry, and the
    wide turn adds 25, so the end of the previous request gets its own breakpoint
    (https://github.com/pydantic/pydantic-ai/issues/9404).
    """
    # Claude Sonnet 4.5 on Bedrock reads nothing back after this turn without the extra breakpoint.
    model = BedrockConverseModel('us.anthropic.claude-sonnet-4-5-20250929-v1:0', provider=bedrock_provider)
    params = ModelRequestParameters(
        function_tools=[ToolDefinition(name='get_weather', parameters_json_schema={'type': 'object'})]
    )
    first_request = ModelRequest(
        parts=[
            UserPromptPart('Here are some notes about Python, for a wide turn. ' + 'Python favors readability. ' * 1200)
        ],
        instructions='You are a concise Python assistant.',
    )
    tool_calls = [ToolCallPart('get_weather', {}, tool_call_id=f'call_{i}') for i in range(12)]
    history: list[ModelMessage] = [
        first_request,
        ModelResponse(parts=[TextPart('Checking the weather.'), *tool_calls]),
        ModelRequest(
            parts=[ToolReturnPart('get_weather', 'Sunny', tool_call_id=call.tool_call_id) for call in tool_calls]
        ),
    ]

    with capture_bedrock_request_bodies(model) as sent_requests:
        first = await model.request([first_request], ModelSettings(cache=True), params)
        second = await model.request(history, ModelSettings(cache=True), params)

    def cache_point_positions(body: dict[str, Any]) -> list[tuple[int, int]]:
        return [
            (message_index, block_index)
            for message_index, message in enumerate(body['messages'])
            for block_index, block in enumerate(message['content'])
            if 'cachePoint' in block
        ]

    # Instructions, tools, and the end of the conversation; after the wide turn, also the end of the first request.
    assert [cache_point_positions(body) for body in sent_requests] == snapshot([[(0, 1)], [(0, 1), (2, 12)]])
    assert [
        ('cachePoint' in body['system'][-1], 'cachePoint' in body['toolConfig']['tools'][-1]) for body in sent_requests
    ] == [(True, True)] * 2
    assert (first.usage, second.usage) == snapshot(
        (
            RequestUsage(input_tokens=7895, cache_write_tokens=7892, cache_write_5m_tokens=7892, output_tokens=274),
            RequestUsage(
                input_tokens=8483,
                cache_read_tokens=7892,
                cache_write_tokens=584,
                cache_write_5m_tokens=584,
                output_tokens=133,
            ),
        )
    )
    assert second.usage.cache_read_tokens >= first.usage.cache_write_tokens


@pytest.mark.vcr()
async def test_bedrock_cache_messages_with_document_as_last_content(
    allow_model_requests: None, bedrock_provider: BedrockProvider
):
    """A message ending in txt documents gets a cache point that the next request reads back.

    Bedrock rejects a cache point right after a txt document on Claude, so the documents move ahead of the text
    before them and the cache point goes last; see `test_bedrock_cache_messages_trailing_text_document`.
    """
    model = BedrockConverseModel('us.anthropic.claude-sonnet-4-5-20250929-v1:0', provider=bedrock_provider)
    agent = Agent(
        model,
        system_prompt='YOU ARE A HELPFUL ASSISTANT THAT ANALYZES DOCUMENTS.\n' * 50,  # More tokens to activate a cache
        model_settings=BedrockModelSettings(
            bedrock_cache_messages=True,  # This should add a cache point to the last user message
        ),
    )

    # Create a document as the last piece of content in the user message
    document = BinaryContent(data=b'This is a test document with important analysis data.', media_type='text/plain')
    document2 = BinaryContent(data=b'This is a test document with unimportant data.', media_type='text/plain')
    run_args = [
        'YOU ARE A HELPFUL ASSISTANT THAT ANALYZES DOCUMENTS.\n' * 50,  # More tokens to activate a cache
        'Please analyze this document:',
        document,
        'And this document:',
        document2,
    ]

    with capture_bedrock_request_bodies(model) as sent_requests:
        result = await agent.run(run_args)
    assert result.output == snapshot("""\
I'd be happy to analyze the documents you've provided.

## Analysis of Documents

### Document 1 (Document 1.txt)
**Content:** "This is a test document with important analysis data."

**Analysis:**
- This document indicates it contains important analysis data
- It's labeled as a test document, suggesting it may be used for demonstration or validation purposes
- The content is minimal but explicitly notes the significance of the data it represents

### Document 2 (Document 2.txt)
**Content:** "This is a test document with unimportant data."

**Analysis:**
- This document self-identifies as containing unimportant data
- Similar to Document 1, it's also a test document
- The content is deliberately minimal and serves as a contrast to Document 1

### Comparative Analysis
Both documents appear to be simple test files with contrasting purposes - one emphasizing important data and the other unimportant data. They may be used for testing document processing systems, filtering mechanisms, or prioritization algorithms.

Is there a specific aspect of these documents you'd like me to focus on, or any particular type of analysis you need?\
""")

    usage = result.usage
    assert usage.input_tokens > 0
    assert usage.output_tokens > 0
    assert usage.cache_write_tokens > 0
    assert usage.cache_read_tokens == 0
    first_write = usage.cache_write_tokens

    messages = result.all_messages()

    with capture_bedrock_request_bodies(model) as sent_requests_2:
        result = await agent.run('How long is the doc?', message_history=messages)
    assert result.output == snapshot("""\
Based on the documents provided:

**Document 1:** 10 words
- "This is a test document with important analysis data."

**Document 2:** 8 words
- "This is a test document with unimportant data."

**Total combined:** 18 words

Both documents are very short, consisting of single sentences. If you meant character count or another metric, let me know and I can provide that instead!\
""")

    # The documents move ahead of the text before them, so the cache point can go last.
    assert [_block_kinds(body) for body in [*sent_requests, *sent_requests_2]] == snapshot(
        [
            [['text', 'text', 'document', 'document', 'text', 'cachePoint']],
            [['text', 'text', 'document', 'text', 'document'], ['text'], ['text', 'cachePoint']],
        ]
    )
    usage = result.usage
    assert usage.input_tokens > 0
    assert usage.output_tokens > 0
    assert (first_write, usage.cache_read_tokens) == snapshot((1712, 1712))


def _block_kinds(body: dict[str, Any]) -> list[list[str]]:
    return [[next(iter(block)) for block in message['content']] for message in body['messages']]


# Long enough to be cached by Claude Opus 5.5.
_DOCUMENT_ANALYST_PROMPT = 'You analyze documents. Keep every answer to one short sentence.\n' * 400


@pytest.mark.vcr()
async def test_bedrock_cache_messages_trailing_text_document(
    allow_model_requests: None, bedrock_provider: BedrockProvider
):
    """The next request reads back the cache written for a message ending in a txt document.

    Bedrock renders a txt document as text at the front of the message unless a cache point precedes it, and rejects a
    cache point right after it on Claude. The next request doesn't send this request's cache point, so one placed
    before the document would render the document inline in this request and at the front in the next, and the next
    request would read nothing back. Instead, the document moves ahead of the text before it, where Bedrock renders it
    anyway, and the cache point goes last.
    """
    model = BedrockConverseModel('us.anthropic.claude-opus-5-5', provider=bedrock_provider)
    agent = Agent(model, model_settings=BedrockModelSettings(bedrock_cache_messages=True, max_tokens=4000))
    document = BinaryContent(data=b'The quarterly report shows revenue grew by 12 percent.', media_type='text/plain')

    with capture_bedrock_request_bodies(model) as sent_requests:
        first = await agent.run([f'Session: trailing txt.\n{_DOCUMENT_ANALYST_PROMPT}', 'Summarize this:', document])
        second = await agent.run('How much did revenue grow?', message_history=first.all_messages())

    assert [_block_kinds(body) for body in sent_requests] == snapshot(
        [
            [['text', 'document', 'text', 'cachePoint']],
            [['text', 'text', 'document'], ['reasoningContent', 'text'], ['text', 'cachePoint']],
        ]
    )
    assert (first.usage.cache_write_tokens, second.usage.cache_read_tokens) == snapshot((8493, 8493))
    assert second.usage.cache_read_tokens >= first.usage.cache_write_tokens


@pytest.mark.vcr()
async def test_bedrock_cache_messages_trailing_pdf_document(
    allow_model_requests: None, bedrock_provider: BedrockProvider, document_content: BinaryContent
):
    """Claude on Bedrock accepts a cache point right after a PDF, so the cache point covers the PDF too."""
    model = BedrockConverseModel('us.anthropic.claude-opus-5-5', provider=bedrock_provider)
    agent = Agent(model, model_settings=BedrockModelSettings(bedrock_cache_messages=True, max_tokens=4000))

    with capture_bedrock_request_bodies(model) as sent_requests:
        first = await agent.run(
            [f'Session: trailing PDF.\n{_DOCUMENT_ANALYST_PROMPT}', 'Summarize this:', document_content]
        )
        second = await agent.run('What is its title?', message_history=first.all_messages())

    assert [_block_kinds(body) for body in sent_requests] == snapshot(
        [[['text', 'text', 'document', 'cachePoint']], [['text', 'text', 'document'], ['text'], ['text', 'cachePoint']]]
    )
    assert (first.usage.cache_write_tokens, second.usage.cache_read_tokens) == snapshot((10043, 10043))
    assert second.usage.cache_read_tokens >= first.usage.cache_write_tokens


@pytest.mark.vcr()
@pytest.mark.parametrize(
    ('content', 'expected'),
    [
        pytest.param(
            ['Summarize this:', BinaryContent(data=b'Report text.', media_type='text/plain')],
            [['text', 'document', 'cachePoint']],
            id='automatic',
        ),
        pytest.param(
            ['Summarize this:', BinaryContent(data=b'Report text.', media_type='text/plain'), CachePoint()],
            [['text', 'document', 'cachePoint']],
            id='explicit',
        ),
    ],
)
async def test_bedrock_cache_point_after_document_with_citations(
    bedrock_provider: BedrockProvider, content: list[UserContent], expected: list[list[str]]
):
    """A cache point goes right after a document with citations on, which Bedrock keeps in place, like a PDF.

    Moving the document ahead of the text, as for other documents, would make the next request, which no longer has
    this cache point, miss the cache. Unit test: checked live, a moved citations document missed on the second turn.
    """
    model = BedrockConverseModel('us.anthropic.claude-sonnet-4-5-20250929-v1:0', provider=bedrock_provider)
    _, bedrock_messages = await model._map_messages(  # pyright: ignore[reportPrivateUsage]
        [ModelRequest(parts=[UserPromptPart(content=content)])],
        ModelRequestParameters(),
        BedrockModelSettings(citations=True, bedrock_cache_messages=True),
    )
    assert _block_kinds({'messages': bedrock_messages}) == expected


async def test_bedrock_cache_point_after_trailing_pdf_document(
    allow_model_requests: None, bedrock_provider: BedrockProvider, document_content: BinaryContent
):
    """A `CachePoint` after a PDF stays after it on Claude, so the cache covers the PDF and the next request reads it.

    Bedrock accepts a cache point right after a PDF on Claude, unlike after other documents.
    """
    model = BedrockConverseModel('us.anthropic.claude-opus-5-5', provider=bedrock_provider)
    agent = Agent(model, model_settings=BedrockModelSettings(max_tokens=4000))

    with capture_bedrock_request_bodies(model) as sent_requests:
        first = await agent.run(
            [
                f'Session: explicit cache point after PDF.\n{_DOCUMENT_ANALYST_PROMPT}',
                'Summarize this:',
                document_content,
                CachePoint(),
            ]
        )
        second = await agent.run('What is its title?', message_history=first.all_messages())

    assert [_block_kinds(body) for body in sent_requests] == snapshot(
        [[['text', 'text', 'document', 'cachePoint']], [['text', 'text', 'document', 'cachePoint'], ['text'], ['text']]]
    )
    assert (first.usage.cache_write_tokens, second.usage.cache_read_tokens) == snapshot((10047, 10047))
    assert second.usage.cache_read_tokens >= first.usage.cache_write_tokens


@pytest.mark.vcr()
async def test_bedrock_cache_messages_trailing_text_document_after_cache_point(
    allow_model_requests: None, bedrock_provider: BedrockProvider
):
    """A txt document after an explicit `CachePoint` stays where it is, and the cache point goes before it.

    Bedrock renders a txt document after a cache point inline, so moving it would change the prompt.
    """
    model = BedrockConverseModel('us.anthropic.claude-opus-5-5', provider=bedrock_provider)
    agent = Agent(model, model_settings=BedrockModelSettings(bedrock_cache_messages=True, max_tokens=4000))
    document = BinaryContent(data=b'The quarterly report shows revenue grew by 12 percent.', media_type='text/plain')

    with capture_bedrock_request_bodies(model) as sent_requests:
        result = await agent.run(
            [f'Session: explicit cache point.\n{_DOCUMENT_ANALYST_PROMPT}', CachePoint(), 'Summarize this:', document]
        )

    assert [_block_kinds(body) for body in sent_requests] == snapshot(
        [[['text', 'cachePoint', 'text', 'cachePoint', 'document']]]
    )
    assert result.usage.cache_write_tokens > 0


@pytest.mark.vcr()
async def test_bedrock_cache_messages_with_image_as_last_content(
    allow_model_requests: None, bedrock_provider: BedrockProvider, image_content: BinaryContent
):
    """Test that cache points can be added after images without the workaround necessary for documents."""
    model = BedrockConverseModel('us.anthropic.claude-sonnet-4-5-20250929-v1:0', provider=bedrock_provider)
    agent = Agent(
        model,
        system_prompt='YOU ARE A HELPFUL ASSISTANT THAT ANALYZES IMAGES.\n' * 50,  # More tokens to activate a cache
        model_settings=BedrockModelSettings(
            bedrock_cache_messages=True,  # This should add a cache point to the last user message
        ),
    )

    # Create a document as the last piece of content in the user message
    run_args = [
        'YOU ARE A HELPFUL ASSISTANT THAT ANALYZES IMAGES.\n' * 50,  # More tokens to activate a cache
        'Please analyze the following image:',
        image_content,
    ]

    result = await agent.run(run_args)
    assert result.output == snapshot("""\
I'd be happy to analyze this image for you!

This is a cross-sectional view of a **kiwi fruit** that has been cut in half horizontally. The image shows the distinctive internal structure of the kiwi with several notable features:

**Visual Characteristics:**
- **Bright green flesh** making up the majority of the fruit's interior
- **Pale, creamy-white center** (the core)
- **Small black seeds** arranged in a radial pattern around the white center, creating a sunburst or starburst effect
- **Brown fuzzy skin** visible around the edges
- **Fine hairs** on the outer skin that are characteristic of kiwi fruit

**Texture and Detail:**
- The flesh appears juicy and translucent
- The seeds are evenly distributed in a circular pattern
- There's a gradient of color from the pale center through lighter green to the darker green outer flesh

This is a classic presentation shot often used in food photography to showcase the kiwi's beautiful natural geometry and vibrant colors. The fruit appears fresh and ripe, with its characteristic sweet-tart flavor profile typically associated with kiwis.\
""")

    usage = result.usage
    assert usage.input_tokens > 0
    assert usage.output_tokens > 0
    assert usage.cache_write_tokens > 0
    assert usage.cache_read_tokens == 0

    messages = result.all_messages()

    result = await agent.run('How large is the image?', message_history=messages)
    assert result.output == snapshot(
        'The image dimensions are **597 × 598 pixels** (essentially square, with a width of 597 pixels and a height of 598 pixels).'
    )

    usage = result.usage
    assert usage.input_tokens > 0
    assert usage.output_tokens > 0
    assert usage.cache_write_tokens > 0
    assert usage.cache_read_tokens > 0


@pytest.mark.vcr()
async def test_bedrock_cache_messages_with_video_as_last_content(
    allow_model_requests: None, bedrock_provider: BedrockProvider, video_content: BinaryContent
):
    """Test that cache points can be added after videos without the workaround necessary for documents."""
    model = BedrockConverseModel('us.amazon.nova-pro-v1:0', provider=bedrock_provider)
    agent = Agent(
        model,
        system_prompt='YOU ARE A HELPFUL ASSISTANT THAT ANALYZES VIDEOS.\n' * 50,  # More tokens to activate a cache
        model_settings=BedrockModelSettings(
            bedrock_cache_messages=True,  # This should add a cache point to the last user message
        ),
    )

    # Create a document as the last piece of content in the user message
    run_args = [
        'YOU ARE A HELPFUL ASSISTANT THAT ANALYZES VIDEOS.\n' * 50,  # More tokens to activate a cache
        'Please analyze this video:',
        video_content,
    ]

    result = await agent.run(run_args)
    assert result.output == snapshot(
        'The video depicts a camera mounted on a tripod, capturing a scenic view of a landscape featuring mountains and a road. The camera remains stationary throughout the video, focusing on the picturesque scenery.'
    )

    usage = result.usage
    assert usage.input_tokens > 0
    assert usage.output_tokens > 0
    assert usage.cache_write_tokens > 0
    assert usage.cache_read_tokens == 0


async def test_bedrock_cache_point_with_no_prior_user_content_raises_error(
    allow_model_requests: None, bedrock_provider: BedrockProvider
):
    """A CachePoint with no prior user content anywhere in the conversation raises a UserError."""
    model = BedrockConverseModel('anthropic.claude-3-7-sonnet-20250219-v1:0', provider=bedrock_provider)
    messages: list[ModelMessage] = [ModelRequest(parts=[UserPromptPart(content=[CachePoint(), 'This should fail'])])]
    with pytest.raises(UserError, match='CachePoint cannot be the first content in a user message'):
        await model._map_messages(messages, ModelRequestParameters(), BedrockModelSettings())  # pyright: ignore[reportPrivateUsage]


async def test_bedrock_leading_cache_point_attaches_to_previous_user_message(
    allow_model_requests: None, bedrock_provider: BedrockProvider
):
    """A CachePoint that is first in its part puts its cache marker at the end of the previous user message."""
    model = BedrockConverseModel('anthropic.claude-3-7-sonnet-20250219-v1:0', provider=bedrock_provider)
    messages: list[ModelMessage] = [
        ModelRequest(parts=[UserPromptPart(content='First question')]),
        ModelResponse(parts=[TextPart(content='First answer')]),
        ModelRequest(parts=[UserPromptPart(content=[CachePoint(), 'Ephemeral reminder'])]),
    ]
    _, bedrock_messages = await model._map_messages(  # pyright: ignore[reportPrivateUsage]
        messages, ModelRequestParameters(), BedrockModelSettings()
    )
    assert bedrock_messages == snapshot(
        [
            {'role': 'user', 'content': [{'text': 'First question'}, {'cachePoint': {'type': 'default', 'ttl': '5m'}}]},
            {'role': 'assistant', 'content': [{'text': 'First answer'}]},
            {'role': 'user', 'content': [{'text': 'Ephemeral reminder'}]},
        ]
    )


async def test_bedrock_leading_cache_point_after_tool_return_shares_the_turn(
    allow_model_requests: None, bedrock_provider: BedrockProvider
):
    """A tool return followed by a `[CachePoint, text]` part maps to one user message with the cache marker between them.

    This is the shape reported in https://github.com/pydantic/pydantic-ai/issues/7004
    (a reminder part injected behind a cache boundary after a tool call).
    """
    model = BedrockConverseModel('anthropic.claude-3-7-sonnet-20250219-v1:0', provider=bedrock_provider)
    messages: list[ModelMessage] = [
        ModelRequest(parts=[UserPromptPart(content='Make a plan')]),
        ModelResponse(parts=[ToolCallPart(tool_name='write_plan', args={'plan': 'the plan'}, tool_call_id='tc1')]),
        ModelRequest(
            parts=[
                ToolReturnPart(tool_name='write_plan', content='Plan saved', tool_call_id='tc1'),
                UserPromptPart(content=[CachePoint(), 'Current plan: the plan']),
            ]
        ),
    ]
    _, bedrock_messages = await model._map_messages(  # pyright: ignore[reportPrivateUsage]
        messages, ModelRequestParameters(), BedrockModelSettings()
    )
    assert bedrock_messages == snapshot(
        [
            {'role': 'user', 'content': [{'text': 'Make a plan'}]},
            {
                'role': 'assistant',
                'content': [{'toolUse': {'toolUseId': 'tc1', 'name': 'write_plan', 'input': {'plan': 'the plan'}}}],
            },
            {
                'role': 'user',
                'content': [
                    {'toolResult': {'toolUseId': 'tc1', 'content': [{'text': 'Plan saved'}], 'status': 'success'}},
                    {'cachePoint': {'type': 'default', 'ttl': '5m'}},
                    {'text': 'Current plan: the plan'},
                ],
            },
        ]
    )


async def test_bedrock_leading_cache_point_replaces_existing_boundary_marker(
    allow_model_requests: None, bedrock_provider: BedrockProvider
):
    """When the previous user message already ends with a cache point, a leading CachePoint replaces it: the latest one wins."""
    model = BedrockConverseModel('anthropic.claude-3-7-sonnet-20250219-v1:0', provider=bedrock_provider)
    messages: list[ModelMessage] = [
        ModelRequest(
            parts=[
                UserPromptPart(content=['Some context', CachePoint()]),
                UserPromptPart(content=[CachePoint(ttl='1h'), 'A reminder']),
            ]
        ),
    ]
    _, bedrock_messages = await model._map_messages(  # pyright: ignore[reportPrivateUsage]
        messages, ModelRequestParameters(), BedrockModelSettings()
    )
    assert bedrock_messages == snapshot(
        [
            {
                'role': 'user',
                'content': [
                    {'text': 'Some context'},
                    {'cachePoint': {'type': 'default', 'ttl': '1h'}},
                    {'text': 'A reminder'},
                ],
            }
        ]
    )


async def test_bedrock_leading_cache_point_replaces_existing_marker_before_trailing_documents(
    allow_model_requests: None, bedrock_provider: BedrockProvider
):
    """A cache point sitting before trailing documents in the previous user message is also replaced: the latest one wins."""
    model = BedrockConverseModel('anthropic.claude-3-7-sonnet-20250219-v1:0', provider=bedrock_provider)
    messages: list[ModelMessage] = [
        ModelRequest(
            parts=[
                UserPromptPart(
                    content=[
                        'Read this',
                        CachePoint(),
                        BinaryContent(data=b'Document content', media_type='text/plain'),
                    ]
                ),
                UserPromptPart(content=[CachePoint(ttl='1h'), 'A reminder']),
            ]
        ),
    ]
    _, bedrock_messages = await model._map_messages(  # pyright: ignore[reportPrivateUsage]
        messages, ModelRequestParameters(), BedrockModelSettings()
    )
    assert bedrock_messages == snapshot(
        [
            {
                'role': 'user',
                'content': [
                    {'text': 'Read this'},
                    {'cachePoint': {'type': 'default', 'ttl': '1h'}},
                    {'document': {'name': 'Document 1', 'format': 'txt', 'source': {'bytes': b'Document content'}}},
                    {'text': 'A reminder'},
                ],
            }
        ]
    )


async def test_bedrock_leading_cache_point_with_video_only_preceding_content_is_skipped(
    allow_model_requests: None, bedrock_provider: BedrockProvider
):
    """When the previous user message is only a video, the cache point is dropped (AWS rejects a cache point directly after a video)."""
    model = BedrockConverseModel('anthropic.claude-3-7-sonnet-20250219-v1:0', provider=bedrock_provider)
    messages: list[ModelMessage] = [
        ModelRequest(
            parts=[
                UserPromptPart(content=[BinaryContent(data=b'video data', media_type='video/mp4')]),
                UserPromptPart(content=[CachePoint(), 'A reminder']),
            ]
        ),
    ]
    _, bedrock_messages = await model._map_messages(  # pyright: ignore[reportPrivateUsage]
        messages, ModelRequestParameters(), BedrockModelSettings()
    )
    assert bedrock_messages == snapshot(
        [
            {
                'role': 'user',
                'content': [{'video': {'format': 'mp4', 'source': {'bytes': b'video data'}}}, {'text': 'A reminder'}],
            }
        ]
    )


async def test_bedrock_cache_point_only_part_attaches_and_emits_no_message(
    allow_model_requests: None, bedrock_provider: BedrockProvider
):
    """A part containing only a CachePoint adds its marker to the previous user message and emits no message of its own."""
    model = BedrockConverseModel('anthropic.claude-3-7-sonnet-20250219-v1:0', provider=bedrock_provider)
    messages: list[ModelMessage] = [
        ModelRequest(
            parts=[
                UserPromptPart(content='Some context'),
                UserPromptPart(content=[CachePoint()]),
            ]
        ),
    ]
    _, bedrock_messages = await model._map_messages(  # pyright: ignore[reportPrivateUsage]
        messages, ModelRequestParameters(), BedrockModelSettings()
    )
    assert bedrock_messages == snapshot(
        [{'role': 'user', 'content': [{'text': 'Some context'}, {'cachePoint': {'type': 'default', 'ttl': '5m'}}]}]
    )


async def test_bedrock_consecutive_cache_points_raise_error(
    allow_model_requests: None, bedrock_provider: BedrockProvider
):
    """Two cache points with no content between them raise a UserError."""
    model = BedrockConverseModel('anthropic.claude-3-7-sonnet-20250219-v1:0', provider=bedrock_provider)
    messages: list[ModelMessage] = [
        ModelRequest(parts=[UserPromptPart(content=['some text', CachePoint(), CachePoint()])])
    ]
    with pytest.raises(UserError, match='CachePoint cannot be preceded by another CachePoint'):
        await model._map_messages(messages, ModelRequestParameters(), BedrockModelSettings())  # pyright: ignore[reportPrivateUsage]


async def test_bedrock_cache_point_with_only_document_raises_error(
    allow_model_requests: None, bedrock_provider: BedrockProvider
):
    """CachePoint should raise a UserError if the message contains only a document/video with no text."""
    model = BedrockConverseModel('anthropic.claude-3-7-sonnet-20250219-v1:0', provider=bedrock_provider)
    messages: list[ModelMessage] = [
        ModelRequest(
            parts=[
                UserPromptPart(
                    content=[
                        BinaryContent(data=b'Document content', media_type='text/plain'),
                        CachePoint(),
                    ]
                )
            ]
        )
    ]
    with pytest.raises(
        UserError, match='CachePoint cannot be placed when the user message contains only a document or video'
    ):
        await model._map_messages(messages, ModelRequestParameters(), BedrockModelSettings())  # pyright: ignore[reportPrivateUsage]


async def test_bedrock_cache_messages_no_duplicate_with_explicit_cache_point(
    allow_model_requests: None, bedrock_provider: BedrockProvider
):
    """bedrock_cache_messages should not add a duplicate cache point when one already exists before multi-modal content."""
    model = BedrockConverseModel('us.anthropic.claude-haiku-4-5-20251001-v1:0', provider=bedrock_provider)
    messages: list[ModelMessage] = [
        ModelRequest(
            parts=[
                UserPromptPart(
                    content=[
                        'Process this document:',
                        CachePoint(),
                        BinaryContent(data=b'Document content', media_type='text/plain'),
                    ]
                )
            ]
        )
    ]
    # With bedrock_cache_messages=True, the explicit CachePoint is moved before the document.
    # The auto-caching logic should not add another cache point (which would be back-to-back).
    _, bedrock_messages = await model._map_messages(  # pyright: ignore[reportPrivateUsage]
        messages, ModelRequestParameters(), BedrockModelSettings(bedrock_cache_messages=True)
    )
    assert bedrock_messages[0]['content'] == snapshot(
        [
            {'text': 'Process this document:'},
            {'cachePoint': {'type': 'default', 'ttl': '5m'}},
            {
                'document': {
                    'name': 'Document 1',
                    'format': 'txt',
                    'source': {'bytes': b'Document content'},
                }
            },
        ]
    )


async def test_bedrock_cache_messages_no_duplicate_when_text_ends_with_cache_point(
    allow_model_requests: None, bedrock_provider: BedrockProvider
):
    """bedrock_cache_messages should not add a duplicate cache point when text content already ends with one."""
    model = BedrockConverseModel('us.anthropic.claude-haiku-4-5-20251001-v1:0', provider=bedrock_provider)
    messages: list[ModelMessage] = [
        ModelRequest(
            parts=[
                UserPromptPart(
                    content=[
                        'Some text content',
                        CachePoint(),
                    ]
                )
            ]
        )
    ]
    # With bedrock_cache_messages=True, the explicit CachePoint is already at the end.
    # The auto-caching logic should not add another cache point.
    _, bedrock_messages = await model._map_messages(  # pyright: ignore[reportPrivateUsage]
        messages, ModelRequestParameters(), BedrockModelSettings(bedrock_cache_messages=True)
    )
    assert bedrock_messages[0]['content'] == snapshot(
        [
            {'text': 'Some text content'},
            {'cachePoint': {'type': 'default', 'ttl': '5m'}},
        ]
    )


# Bedrock currently errors if a cache point immediately follows documents/videos, so we insert it before them.
async def test_bedrock_cache_point_before_binary_content(allow_model_requests: None, bedrock_provider: BedrockProvider):
    model = BedrockConverseModel('us.anthropic.claude-haiku-4-5-20251001-v1:0', provider=bedrock_provider)
    messages: list[ModelMessage] = [
        ModelRequest(
            parts=[
                UserPromptPart(
                    content=[
                        'Process the attached text file. Return the answer only.',
                        BinaryContent(data=b'What is 2+2? Provide the answer only.', media_type='text/plain'),
                        CachePoint(),
                    ]
                )
            ]
        )
    ]
    _, bedrock_messages = await model._map_messages(messages, ModelRequestParameters(), BedrockModelSettings())  # pyright: ignore[reportPrivateUsage]
    assert bedrock_messages[0]['content'] == snapshot(
        [
            {'text': 'Process the attached text file. Return the answer only.'},
            {'cachePoint': {'type': 'default', 'ttl': '5m'}},
            {
                'document': {
                    'name': 'Document 1',
                    'format': 'txt',
                    'source': {'bytes': b'What is 2+2? Provide the answer only.'},
                }
            },
        ]
    )


async def test_bedrock_cache_point_with_multiple_trailing_documents(
    allow_model_requests: None, bedrock_provider: BedrockProvider
):
    """CachePoint should be placed before the entire trailing group of documents/videos, not just the last one."""
    model = BedrockConverseModel('us.anthropic.claude-haiku-4-5-20251001-v1:0', provider=bedrock_provider)
    messages: list[ModelMessage] = [
        ModelRequest(
            parts=[
                UserPromptPart(
                    content=[
                        'Process these documents.',
                        BinaryContent(data=b'Document 1 content', media_type='text/plain'),
                        BinaryContent(data=b'Document 2 content', media_type='text/plain'),
                        CachePoint(),
                    ]
                )
            ]
        )
    ]
    _, bedrock_messages = await model._map_messages(messages, ModelRequestParameters(), BedrockModelSettings())  # pyright: ignore[reportPrivateUsage]
    # CachePoint should be inserted BEFORE both documents, not between them
    assert bedrock_messages[0]['content'] == snapshot(
        [
            {'text': 'Process these documents.'},
            {'cachePoint': {'type': 'default', 'ttl': '5m'}},
            {
                'document': {
                    'name': 'Document 1',
                    'format': 'txt',
                    'source': {'bytes': b'Document 1 content'},
                }
            },
            {
                'document': {
                    'name': 'Document 2',
                    'format': 'txt',
                    'source': {'bytes': b'Document 2 content'},
                }
            },
        ]
    )


async def test_bedrock_cache_point_with_mixed_content_and_trailing_documents(
    allow_model_requests: None, bedrock_provider: BedrockProvider
):
    """CachePoint should only move before the trailing contiguous group, not all documents."""
    model = BedrockConverseModel('us.anthropic.claude-haiku-4-5-20251001-v1:0', provider=bedrock_provider)
    messages: list[ModelMessage] = [
        ModelRequest(
            parts=[
                UserPromptPart(
                    content=[
                        'First instruction.',
                        BinaryContent(data=b'Doc 1', media_type='text/plain'),
                        # Image breaks the trailing document group (images don't have the cache restriction)
                        BinaryContent(data=b'\x89PNG\r\n\x1a\n', media_type='image/png'),
                        BinaryContent(data=b'Doc 2', media_type='text/plain'),
                        BinaryContent(data=b'Doc 3', media_type='text/plain'),
                        CachePoint(),
                    ]
                )
            ]
        )
    ]
    _, bedrock_messages = await model._map_messages(messages, ModelRequestParameters(), BedrockModelSettings())  # pyright: ignore[reportPrivateUsage]
    # CachePoint should be inserted after the image (non-document/video) and before Doc 2 and Doc 3
    assert bedrock_messages[0]['content'] == snapshot(
        [
            {'text': 'First instruction.'},
            {
                'document': {
                    'name': 'Document 1',
                    'format': 'txt',
                    'source': {'bytes': b'Doc 1'},
                }
            },
            {
                'image': {
                    'format': 'png',
                    'source': {'bytes': b'\x89PNG\r\n\x1a\n'},
                }
            },
            {'cachePoint': {'type': 'default', 'ttl': '5m'}},
            {
                'document': {
                    'name': 'Document 2',
                    'format': 'txt',
                    'source': {'bytes': b'Doc 2'},
                }
            },
            {
                'document': {
                    'name': 'Document 3',
                    'format': 'txt',
                    'source': {'bytes': b'Doc 3'},
                }
            },
        ]
    )


@pytest.mark.parametrize(
    'model_name,expected',
    [
        pytest.param(
            'us.anthropic.claude-haiku-4-5-20251001-v1:0',
            [['document', 'document', 'text', 'cachePoint']],
            id='claude-moves-documents',
        ),
        pytest.param(
            'us.amazon.nova-pro-v1:0',
            [['text', 'cachePoint', 'document', 'document']],
            id='nova-cache-point-before-documents',
        ),
    ],
)
async def test_bedrock_cache_messages_with_multiple_trailing_documents(
    allow_model_requests: None, bedrock_provider: BedrockProvider, model_name: str, expected: list[list[str]]
):
    """`bedrock_cache_messages` moves the whole trailing group of non-PDF documents on Claude, and puts the cache
    point before it on other models.

    A unit test, since `test_bedrock_cache_messages_trailing_text_document` covers Claude live with one txt document.
    """
    model = BedrockConverseModel(model_name, provider=bedrock_provider)
    messages: list[ModelMessage] = [
        ModelRequest(
            parts=[
                UserPromptPart(
                    content=[
                        'Analyze these files.',
                        BinaryContent(data=b'File 1', media_type='text/plain'),
                        BinaryContent(
                            data=b'File 2',
                            media_type='application/vnd.openxmlformats-officedocument.wordprocessingml.document',
                        ),
                    ]
                )
            ]
        )
    ]
    _, bedrock_messages = await model._map_messages(  # pyright: ignore[reportPrivateUsage]
        messages, ModelRequestParameters(), BedrockModelSettings(bedrock_cache_messages=True)
    )
    assert _block_kinds({'messages': bedrock_messages}) == expected
    documents = [block['document']['name'] for block in bedrock_messages[0]['content'] if 'document' in block]
    assert documents == ['Document 1', 'Document 2']


async def test_bedrock_cache_messages_trailing_document_after_pdf_not_moved(
    allow_model_requests: None, bedrock_provider: BedrockProvider
):
    """On Claude, trailing non-PDF documents don't move past a PDF, which would change their document index; the
    cache point goes before them instead.

    A unit test, since the live tests cover only the cases where the documents move.
    """
    model = BedrockConverseModel('us.anthropic.claude-haiku-4-5-20251001-v1:0', provider=bedrock_provider)
    content = [
        'Analyze these.',
        BinaryContent(data=b'%PDF-1.4', media_type='application/pdf'),
        BinaryContent(data=b'Notes', media_type='text/plain'),
    ]
    _, bedrock_messages = await model._map_messages(  # pyright: ignore[reportPrivateUsage]
        [ModelRequest(parts=[UserPromptPart(content=content)])],
        ModelRequestParameters(),
        BedrockModelSettings(bedrock_cache_messages=True),
    )
    assert _block_kinds({'messages': bedrock_messages}) == [['text', 'cachePoint', 'document', 'document']]


@pytest.mark.parametrize(
    'model_name,expected',
    [
        pytest.param('us.anthropic.claude-haiku-4-5-20251001-v1:0', [['text', 'document', 'cachePoint']], id='claude'),
        pytest.param('us.amazon.nova-pro-v1:0', [['text', 'cachePoint', 'document']], id='nova'),
    ],
)
async def test_bedrock_cache_point_after_pdf(
    allow_model_requests: None, bedrock_provider: BedrockProvider, model_name: str, expected: list[list[str]]
):
    """A `CachePoint` after a PDF stays after it on Claude, and goes before it on Nova, which rejects it there.

    A unit test for Nova; `test_bedrock_cache_point_after_trailing_pdf_document` covers Claude live.
    """
    model = BedrockConverseModel(model_name, provider=bedrock_provider)
    content = ['Analyze this.', BinaryContent(data=b'%PDF-1.4', media_type='application/pdf'), CachePoint()]
    _, bedrock_messages = await model._map_messages(  # pyright: ignore[reportPrivateUsage]
        [ModelRequest(parts=[UserPromptPart(content=content)])], ModelRequestParameters(), BedrockModelSettings()
    )
    assert _block_kinds({'messages': bedrock_messages}) == expected


async def test_bedrock_cache_point_multiple_markers_with_documents_no_back_to_back(
    allow_model_requests: None, bedrock_provider: BedrockProvider
):
    """Multiple CachePoints with trailing documents should not create back-to-back cache points.

    When processing ['text', doc1, CachePoint(), doc2, CachePoint()], both documents form
    a single trailing group. The first CachePoint is placed before the group, and the second
    CachePoint is skipped to avoid back-to-back cachePoints.
    """
    model = BedrockConverseModel('us.anthropic.claude-haiku-4-5-20251001-v1:0', provider=bedrock_provider)
    messages: list[ModelMessage] = [
        ModelRequest(
            parts=[
                UserPromptPart(
                    content=[
                        'Analyze these:',
                        BinaryContent(data=b'Doc 1', media_type='text/plain'),
                        CachePoint(),
                        BinaryContent(data=b'Doc 2', media_type='text/plain'),
                        CachePoint(),
                    ]
                )
            ]
        )
    ]
    _, bedrock_messages = await model._map_messages(messages, ModelRequestParameters(), BedrockModelSettings())  # pyright: ignore[reportPrivateUsage]
    # Both docs are trailing, so first CachePoint goes before both.
    # Second CachePoint is skipped to avoid back-to-back cachePoints.
    assert bedrock_messages[0]['content'] == snapshot(
        [
            {'text': 'Analyze these:'},
            {'cachePoint': {'type': 'default', 'ttl': '5m'}},
            {'document': {'name': 'Document 1', 'format': 'txt', 'source': {'bytes': b'Doc 1'}}},
            {'document': {'name': 'Document 2', 'format': 'txt', 'source': {'bytes': b'Doc 2'}}},
        ]
    )


async def test_bedrock_cache_point_multiple_markers(allow_model_requests: None, bedrock_provider: BedrockProvider):
    model = BedrockConverseModel('us.anthropic.claude-3-5-haiku-20241022-v1:0', provider=bedrock_provider)
    messages: list[ModelMessage] = [
        ModelRequest(
            parts=[UserPromptPart(content=['First chunk', CachePoint(), 'Second chunk', CachePoint(), 'Question'])]
        )
    ]
    _, bedrock_messages = await model._map_messages(messages, ModelRequestParameters(), BedrockModelSettings())  # pyright: ignore[reportPrivateUsage]
    assert bedrock_messages[0]['content'] == snapshot(
        [
            {'text': 'First chunk'},
            {'cachePoint': {'type': 'default', 'ttl': '5m'}},
            {'text': 'Second chunk'},
            {'cachePoint': {'type': 'default', 'ttl': '5m'}},
            {'text': 'Question'},
        ]
    )


async def test_bedrock_cache_skipped_for_unsupported_models(
    allow_model_requests: None, bedrock_provider: BedrockProvider
):
    """All cache settings should be silently skipped for models that don't support prompt caching."""
    # Meta models don't support prompt caching
    model = BedrockConverseModel('meta.llama3-70b-instruct-v1:0', provider=bedrock_provider)

    # Test CachePoint markers are skipped
    messages_with_cache_points: list[ModelMessage] = [
        ModelRequest(
            parts=[UserPromptPart(content=['First chunk', CachePoint(), 'Second chunk', CachePoint(), 'Question'])]
        )
    ]
    _, bedrock_messages = await model._map_messages(  # pyright: ignore[reportPrivateUsage]
        messages_with_cache_points, ModelRequestParameters(), BedrockModelSettings()
    )
    assert bedrock_messages[0]['content'] == snapshot(
        [{'text': 'First chunk'}, {'text': 'Second chunk'}, {'text': 'Question'}]
    )

    # Test bedrock_cache_instructions is skipped
    messages_with_system: list[ModelMessage] = [
        ModelRequest(parts=[SystemPromptPart(content='System instructions.'), UserPromptPart(content='Hi!')])
    ]
    system_prompt, _ = await model._map_messages(  # pyright: ignore[reportPrivateUsage]
        messages_with_system, ModelRequestParameters(), BedrockModelSettings(bedrock_cache_instructions=True)
    )
    assert system_prompt == snapshot([{'text': 'System instructions.'}])

    # Test bedrock_cache_messages is skipped
    messages_user: list[ModelMessage] = [ModelRequest(parts=[UserPromptPart(content='User message.')])]
    _, bedrock_messages = await model._map_messages(  # pyright: ignore[reportPrivateUsage]
        messages_user, ModelRequestParameters(), BedrockModelSettings(bedrock_cache_messages=True)
    )
    assert bedrock_messages[0]['content'] == snapshot([{'text': 'User message.'}])


async def test_unified_cache_places_stable_boundary_points(
    allow_model_requests: None, bedrock_provider: BedrockProvider
):
    """The unified `cache` setting flows through `prepare_request` into cache points at the stable
    prompt boundaries; `cache=True` emits no explicit `ttl`, matching `bedrock_cache_*=True`."""
    model = BedrockConverseModel('anthropic.claude-sonnet-4-5-20250929-v1:0', provider=bedrock_provider)
    params = ModelRequestParameters(function_tools=[ToolDefinition(name='tool_one')])
    settings, params = model.prepare_request(ModelSettings(cache=True), params)
    bedrock_settings = cast(BedrockModelSettings, settings or {})

    messages: list[ModelMessage] = [
        ModelRequest(parts=[SystemPromptPart(content='System instructions.'), UserPromptPart(content='Hi!')])
    ]
    system_prompt, _ = await model._map_messages(messages, params, bedrock_settings)  # pyright: ignore[reportPrivateUsage]
    assert system_prompt == snapshot(
        [
            {'text': 'System instructions.'},
            {'cachePoint': {'type': 'default'}},
        ]
    )

    tool_config = model._map_tool_config(params, bedrock_settings, [])  # pyright: ignore[reportPrivateUsage]
    assert tool_config and tool_config['tools'][-1] == snapshot({'cachePoint': {'type': 'default'}})


async def test_bedrock_cache_messages_keeps_existing_previous_request_cache_point(
    allow_model_requests: None, bedrock_provider: BedrockProvider
):
    """After a wide turn, a previous request that already ends in a `CachePoint` doesn't get a second one."""
    model = BedrockConverseModel('us.anthropic.claude-sonnet-4-5-20250929-v1:0', provider=bedrock_provider)
    calls = [ToolCallPart('get_weather', {}, tool_call_id=f'call_{i}') for i in range(12)]
    messages: list[ModelMessage] = [
        ModelRequest(parts=[UserPromptPart(content=['Check the weather everywhere.', CachePoint()])]),
        ModelResponse(parts=[TextPart('Checking.'), *calls]),
        ModelRequest(parts=[ToolReturnPart('get_weather', 'Sunny', tool_call_id=call.tool_call_id) for call in calls]),
    ]

    _, bedrock_messages = await model._map_messages(  # pyright: ignore[reportPrivateUsage]
        messages, ModelRequestParameters(), BedrockModelSettings(bedrock_cache_messages=True)
    )

    assert [[next(iter(block)) for block in message['content']][-2:] for message in bedrock_messages] == [
        ['text', 'cachePoint'],
        ['toolUse', 'toolUse'],
        ['toolResult', 'cachePoint'],
    ]


async def test_unified_cache_tool_points_skipped_for_nova(
    allow_model_requests: None, bedrock_provider: BedrockProvider
):
    """On Nova (prompt caching without tool caching), the unified setting caches instructions while
    the injected tool-definitions setting is dropped by the profile gate."""
    model = BedrockConverseModel('us.amazon.nova-pro-v1:0', provider=bedrock_provider)
    params = ModelRequestParameters(function_tools=[ToolDefinition(name='tool_one')])
    settings, params = model.prepare_request(ModelSettings(cache=True), params)
    bedrock_settings = cast(BedrockModelSettings, settings or {})

    messages: list[ModelMessage] = [
        ModelRequest(parts=[SystemPromptPart(content='System instructions.'), UserPromptPart(content='Hi!')])
    ]
    system_prompt, _ = await model._map_messages(messages, params, bedrock_settings)  # pyright: ignore[reportPrivateUsage]
    assert system_prompt[-2:] == [{'text': 'System instructions.'}, {'cachePoint': {'type': 'default'}}]

    tool_config = model._map_tool_config(params, bedrock_settings, [])  # pyright: ignore[reportPrivateUsage]
    assert tool_config and all('cachePoint' not in tool for tool in tool_config['tools'])


async def test_bedrock_cache_tool_definitions_skipped_for_nova(
    allow_model_requests: None, bedrock_provider: BedrockProvider
):
    """Tool caching should be skipped for Nova models (they only support system/messages caching, not tools)."""
    model = BedrockConverseModel('us.amazon.nova-pro-v1:0', provider=bedrock_provider)
    params = ModelRequestParameters(
        function_tools=[
            ToolDefinition(name='tool_one'),
            ToolDefinition(name='tool_two'),
        ]
    )
    params = model.customize_request_parameters(params)
    tool_config = model._map_tool_config(  # pyright: ignore[reportPrivateUsage]
        params,
        BedrockModelSettings(bedrock_cache_tool_definitions=True),
        [],
    )
    # Nova doesn't support tool caching, so no cachePoint should be added
    assert tool_config and len(tool_config['tools']) == 2
    assert all('cachePoint' not in tool for tool in tool_config['tools'])


async def test_bedrock_cache_tool_definitions(allow_model_requests: None, bedrock_provider: BedrockProvider):
    model = BedrockConverseModel('anthropic.claude-sonnet-4-20250514-v1:0', provider=bedrock_provider)
    params = ModelRequestParameters(
        function_tools=[
            ToolDefinition(name='tool_one'),
            ToolDefinition(name='tool_two'),
        ]
    )
    params = model.customize_request_parameters(params)
    tool_config = model._map_tool_config(  # pyright: ignore[reportPrivateUsage]
        params,
        BedrockModelSettings(bedrock_cache_tool_definitions=True),
        [],
    )
    assert tool_config and len(tool_config['tools']) == 3
    assert tool_config['tools'][-1] == {'cachePoint': {'type': 'default'}}


async def test_bedrock_cache_instructions(allow_model_requests: None, bedrock_provider: BedrockProvider):
    model = BedrockConverseModel('us.anthropic.claude-3-5-sonnet-20240620-v1:0', provider=bedrock_provider)
    messages: list[ModelMessage] = [
        ModelRequest(parts=[SystemPromptPart(content='System instructions to cache.'), UserPromptPart(content='Hi!')])
    ]
    system_prompt, _ = await model._map_messages(  # pyright: ignore[reportPrivateUsage]
        messages,
        ModelRequestParameters(),
        BedrockModelSettings(bedrock_cache_instructions=True),
    )
    assert system_prompt == snapshot(
        [
            {'text': 'System instructions to cache.'},
            {'cachePoint': {'type': 'default'}},
        ]
    )


async def test_bedrock_cache_instructions_mixed_static_dynamic(
    allow_model_requests: None, bedrock_provider: BedrockProvider
):
    """Test that cache point is placed after last static instruction when mixed with dynamic."""
    from pydantic_ai.messages import InstructionPart

    model = BedrockConverseModel('us.anthropic.claude-3-5-sonnet-20240620-v1:0', provider=bedrock_provider)
    messages: list[ModelMessage] = [
        ModelRequest(
            parts=[UserPromptPart(content='Hi!')],
        )
    ]
    model_request_parameters = ModelRequestParameters(
        instruction_parts=[
            InstructionPart(content='Static instructions.', dynamic=False),
            InstructionPart(content='Dynamic context.', dynamic=True),
        ],
    )
    system_prompt, _ = await model._map_messages(  # pyright: ignore[reportPrivateUsage]
        messages,
        model_request_parameters,
        BedrockModelSettings(bedrock_cache_instructions=True),
    )
    # Cache point should be after the static instruction, before the dynamic one
    assert system_prompt == snapshot(
        [
            {'text': 'Static instructions.'},
            {'cachePoint': {'type': 'default'}},
            {'text': 'Dynamic context.'},
        ]
    )


async def test_bedrock_cache_instructions_add_a_point_after_appending_blocks(
    allow_model_requests: None, bedrock_provider: BedrockProvider
):
    """The append blocks between the static and dynamic instructions get a second cache point, which goes first.

    Over the budget of four, `_limit_cache_points` drops the point after the append blocks before any message point,
    and keeps the one after the static instructions that every conversation shares.
    """
    from pydantic_ai.messages import AgentInstructionSource, InstructionId, InstructionPart

    model = BedrockConverseModel('us.anthropic.claude-3-5-sonnet-20240620-v1:0', provider=bedrock_provider)
    messages: list[ModelMessage] = [
        ModelRequest(parts=[UserPromptPart(content=['Context 1', CachePoint(), 'Context 2', CachePoint(), 'Question'])])
    ]
    model_request_parameters = ModelRequestParameters(
        instruction_parts=[
            InstructionPart(content='Static instructions.', dynamic=False),
            InstructionPart(
                content='Catalog.',
                dynamic=True,
                on_change='append',
                id=InstructionId(AgentInstructionSource(), name='catalog'),
            ),
            InstructionPart(content='Dynamic context.', dynamic=True),
        ],
    )
    system_prompt, bedrock_messages = await model._map_messages(  # pyright: ignore[reportPrivateUsage]
        messages,
        model_request_parameters,
        BedrockModelSettings(bedrock_cache_instructions=True, bedrock_cache_messages=True),
    )
    assert system_prompt == snapshot(
        [
            {'text': 'Static instructions.'},
            {'cachePoint': {'type': 'default'}},
            {'text': 'Catalog.'},
            {'cachePoint': {'type': 'default'}},
            {'text': 'Dynamic context.'},
        ]
    )

    model._limit_cache_points(system_prompt, bedrock_messages, [])  # pyright: ignore[reportPrivateUsage]

    assert system_prompt == snapshot(
        [
            {'text': 'Static instructions.'},
            {'cachePoint': {'type': 'default'}},
            {'text': 'Catalog.'},
            {'text': 'Dynamic context.'},
        ]
    )
    assert bedrock_messages == snapshot(
        [
            {
                'role': 'user',
                'content': [
                    {'text': 'Context 1'},
                    {'cachePoint': {'type': 'default', 'ttl': '5m'}},
                    {'text': 'Context 2'},
                    {'cachePoint': {'type': 'default', 'ttl': '5m'}},
                    {'text': 'Question'},
                    {'cachePoint': {'type': 'default'}},
                ],
            }
        ]
    )


@pytest.mark.parametrize('inline_system_prompts', [False, True])
async def test_bedrock_cache_instructions_all_dynamic_no_system_prompt(
    allow_model_requests: None, bedrock_provider: BedrockProvider, inline_system_prompts: bool
):
    """With all instructions dynamic and no system prompt, the only static block is the announcement, if any.

    With `framing_announcement='always'`, a model without mid-conversation system messages opens its instructions with
    the announcement, which never changes, so the cache point goes after it. One with them gets no announcement there,
    so there's nothing static to cache and no cache point.
    """
    from pydantic_ai.messages import InstructionPart

    model = BedrockConverseModel(
        'us.anthropic.claude-3-5-sonnet-20240620-v1:0',
        provider=bedrock_provider,
        settings={'framing_announcement': 'always'},
        profile=BedrockModelProfile(supports_inline_system_prompts=True, bedrock_supports_prompt_caching=True)
        if inline_system_prompts
        else None,
    )
    messages: list[ModelMessage] = [
        ModelRequest(
            parts=[UserPromptPart(content='Hi!')],
        )
    ]
    model_request_parameters = ModelRequestParameters(
        instruction_parts=[
            InstructionPart(content='Dynamic only.', dynamic=True),
        ],
    )
    system_prompt, _ = await model._map_messages(  # pyright: ignore[reportPrivateUsage]
        messages,
        model_request_parameters,
        BedrockModelSettings(bedrock_cache_instructions=True),
    )
    if inline_system_prompts:
        assert system_prompt == [{'text': 'Dynamic only.'}]
    else:
        assert system_prompt == [
            {'text': lookalike_note_announcement(system_role=False)},
            {'cachePoint': {'type': 'default'}},
            {'text': 'Dynamic only.'},
        ]


async def test_bedrock_cache_messages(allow_model_requests: None, bedrock_provider: BedrockProvider):
    """Test that bedrock_cache_messages adds cache point to the last user message."""
    model = BedrockConverseModel('us.anthropic.claude-3-5-sonnet-20240620-v1:0', provider=bedrock_provider)
    messages: list[ModelMessage] = [ModelRequest(parts=[UserPromptPart(content='User message to cache.')])]
    _, bedrock_messages = await model._map_messages(  # pyright: ignore[reportPrivateUsage]
        messages,
        ModelRequestParameters(),
        BedrockModelSettings(bedrock_cache_messages=True),
    )
    assert bedrock_messages == snapshot(
        [
            {
                'role': 'user',
                'content': [
                    {'text': 'User message to cache.'},
                    {'cachePoint': {'type': 'default'}},
                ],
            }
        ]
    )


async def test_bedrock_cache_instructions_and_messages_with_explicit_ttl(
    allow_model_requests: None, bedrock_provider: BedrockProvider
):
    model = BedrockConverseModel('us.anthropic.claude-sonnet-4-5-20250929-v1:0', provider=bedrock_provider)
    messages: list[ModelMessage] = [
        ModelRequest(parts=[SystemPromptPart(content='System instructions to cache.'), UserPromptPart(content='Hi!')])
    ]
    system_prompt, bedrock_messages = await model._map_messages(  # pyright: ignore[reportPrivateUsage]
        messages,
        ModelRequestParameters(),
        BedrockModelSettings(bedrock_cache_instructions='1h', bedrock_cache_messages='1h'),
    )
    assert system_prompt == snapshot(
        [
            {'text': 'System instructions to cache.'},
            {'cachePoint': {'type': 'default', 'ttl': '1h'}},
        ]
    )
    assert bedrock_messages == snapshot(
        [
            {
                'role': 'user',
                'content': [
                    {'text': 'Hi!'},
                    {'cachePoint': {'type': 'default', 'ttl': '1h'}},
                ],
            }
        ]
    )


async def test_bedrock_cache_tool_definitions_with_explicit_ttl(
    allow_model_requests: None, bedrock_provider: BedrockProvider
):
    model = BedrockConverseModel('anthropic.claude-sonnet-4-5-20250929-v1:0', provider=bedrock_provider)
    params = ModelRequestParameters(
        function_tools=[
            ToolDefinition(name='tool_one'),
            ToolDefinition(name='tool_two'),
        ]
    )
    params = model.customize_request_parameters(params)
    tool_config = model._map_tool_config(  # pyright: ignore[reportPrivateUsage]
        params,
        BedrockModelSettings(bedrock_cache_tool_definitions='1h'),
        [],
    )
    assert tool_config and len(tool_config['tools']) == 3
    assert tool_config['tools'][-1] == {'cachePoint': {'type': 'default', 'ttl': '1h'}}


async def test_bedrock_manual_cache_point_with_explicit_ttl(
    allow_model_requests: None, bedrock_provider: BedrockProvider
):
    model = BedrockConverseModel('us.anthropic.claude-sonnet-4-5-20250929-v1:0', provider=bedrock_provider)
    messages: list[ModelMessage] = [
        ModelRequest(parts=[UserPromptPart(content=['Context to cache', CachePoint(ttl='1h'), 'Question'])])
    ]
    _, bedrock_messages = await model._map_messages(  # pyright: ignore[reportPrivateUsage]
        messages,
        ModelRequestParameters(),
        BedrockModelSettings(),
    )
    assert bedrock_messages == snapshot(
        [
            {
                'role': 'user',
                'content': [
                    {'text': 'Context to cache'},
                    {'cachePoint': {'type': 'default', 'ttl': '1h'}},
                    {'text': 'Question'},
                ],
            }
        ]
    )


def _cache_point_ttls(converse: Mapping[str, Any]) -> list[str]:
    """The TTL of every cache point in a Converse request, in the order Bedrock processes them: tools, system, messages."""
    blocks = [*converse.get('toolConfig', {}).get('tools', []), *converse['system']]
    for wire_message in converse['messages']:
        blocks.extend(wire_message['content'])
    return [block['cachePoint'].get('ttl', '5m') for block in blocks if 'cachePoint' in block]


@pytest.mark.parametrize(
    ('settings', 'cache_point_ttl', 'expected_ttls'),
    [
        # Plain dicts: parameters are built at collection time, also on installs without `bedrock`.
        pytest.param(
            {'bedrock_cache_tool_definitions': '5m', 'bedrock_cache_instructions': True},
            '1h',
            ['1h', '1h', '1h'],
            id='5m-before-1h',
        ),
        pytest.param(
            {'bedrock_cache_tool_definitions': '1h', 'bedrock_cache_instructions': '5m'},
            '1h',
            ['1h', '1h', '1h'],
            id='5m-between-1h',
        ),
        pytest.param(
            {'bedrock_cache_tool_definitions': '1h', 'bedrock_cache_messages': True},
            '5m',
            ['1h', '5m', '5m'],
            id='shorter-after-longer-unchanged',
        ),
    ],
)
async def test_bedrock_earlier_cache_points_raised_to_later_longer_ttl(
    allow_model_requests: None,
    bedrock_provider: BedrockProvider,
    mocker: MockerFixture,
    settings: BedrockModelSettings,
    cache_point_ttl: Literal['5m', '1h'],
    expected_ttls: list[str],
):
    """A five-minute cache point before a one-hour one is raised to an hour, in both the request and the
    `count_tokens` request built like it: "Cache entries with longer TTL must appear before shorter TTLs"
    (https://docs.aws.amazon.com/bedrock/latest/userguide/prompt-caching.html). A later five-minute cache point stays
    as it is."""
    model = BedrockConverseModel('us.anthropic.claude-sonnet-4-5-20250929-v1:0', provider=bedrock_provider)
    mock_count_tokens = mocker.patch.object(model.client, 'count_tokens', return_value={'inputTokens': 10})
    stream_bedrock_converse_mock(mocker, model.client)
    mock_converse = mocker.patch.object(model.client, 'converse')
    mock_converse.return_value = {
        'output': {'message': {'role': 'assistant', 'content': [{'text': 'hello'}]}},
        'stopReason': 'end_turn',
        'usage': {'inputTokens': 10, 'outputTokens': 5, 'totalTokens': 15},
        'ResponseMetadata': {'HTTPStatusCode': 200},
    }
    agent = Agent(model, instructions='System instructions.', model_settings=settings)

    @agent.tool_plain
    def my_tool() -> str:  # pragma: no cover
        return 'result'

    await agent.run(
        ['Some context', CachePoint(ttl=cache_point_ttl), 'Question'],
        usage_limits=UsageLimits(input_tokens_limit=100, count_tokens_before_request=True),
    )

    assert _cache_point_ttls(mock_converse.call_args.kwargs) == expected_ttls
    assert _cache_point_ttls(mock_count_tokens.call_args.kwargs['input']['converse']) == expected_ttls


async def test_bedrock_cache_messages_with_binary_content(
    allow_model_requests: None, bedrock_provider: BedrockProvider
):
    """Test that bedrock_cache_messages does add cache point for document content."""
    model = BedrockConverseModel('us.anthropic.claude-haiku-4-5-20251001-v1:0', provider=bedrock_provider)
    messages: list[ModelMessage] = [
        ModelRequest(
            parts=[
                UserPromptPart(
                    content=[
                        BinaryContent(data=b'Test document content', media_type='text/plain'),
                    ]
                )
            ]
        )
    ]
    _, bedrock_messages = await model._map_messages(  # pyright: ignore[reportPrivateUsage]
        messages,
        ModelRequestParameters(),
        BedrockModelSettings(bedrock_cache_messages=True),
    )
    # The document moves ahead of the text Bedrock requires alongside it, so the cache point can go last.
    assert bedrock_messages[0]['content'] == snapshot(
        [
            {'document': {'name': 'Document 1', 'format': 'txt', 'source': {'bytes': b'Test document content'}}},
            {'text': 'See attached document(s).'},
            {'cachePoint': {'type': 'default'}},
        ]
    )


async def test_bedrock_cache_messages_with_tool_result(allow_model_requests: None, bedrock_provider: BedrockProvider):
    """Test that bedrock_cache_messages does add cache point for tool call content."""
    model = BedrockConverseModel('us.anthropic.claude-haiku-4-5-20251001-v1:0', provider=bedrock_provider)
    messages: list[ModelMessage] = [
        ModelRequest(
            parts=[
                ToolReturnPart(
                    tool_name='final_result',
                    content='Final result processed.',
                    tool_call_id='tooluse_DaRsVjwcShCI_3pOsIsWqg',
                    timestamp=IsDatetime(),
                )
            ],
        )
    ]
    _, bedrock_messages = await model._map_messages(  # pyright: ignore[reportPrivateUsage]
        messages,
        ModelRequestParameters(),
        BedrockModelSettings(bedrock_cache_messages=True),
    )
    # Should add cache point for tool call content
    assert bedrock_messages[0]['content'] == snapshot(
        [
            {
                'toolResult': {
                    'toolUseId': 'tooluse_DaRsVjwcShCI_3pOsIsWqg',
                    'content': [{'text': 'Final result processed.'}],
                    'status': 'success',
                }
            },
            {'cachePoint': {'type': 'default'}},
        ]
    )


async def test_bedrock_cache_messages_does_not_duplicate(allow_model_requests: None, bedrock_provider: BedrockProvider):
    """Test that bedrock_cache_messages does not add duplicate cache point if already present."""
    model = BedrockConverseModel('us.anthropic.claude-3-5-sonnet-20240620-v1:0', provider=bedrock_provider)
    messages: list[ModelMessage] = [ModelRequest(parts=[UserPromptPart(content=['User message', CachePoint()])])]
    _, bedrock_messages = await model._map_messages(  # pyright: ignore[reportPrivateUsage]
        messages,
        ModelRequestParameters(),
        BedrockModelSettings(bedrock_cache_messages=True),
    )
    # Should not add another cache point since one already exists
    cache_point_count = sum(1 for block in bedrock_messages[0]['content'] if 'cachePoint' in block)
    assert cache_point_count == 1


async def test_bedrock_cache_messages_no_user_messages(allow_model_requests: None, bedrock_provider: BedrockProvider):
    """Test that bedrock_cache_messages handles case with no user messages."""
    model = BedrockConverseModel('us.anthropic.claude-3-5-sonnet-20240620-v1:0', provider=bedrock_provider)
    # Only assistant message, no user message
    messages: list[ModelMessage] = [ModelResponse(parts=[TextPart(content='Assistant response')])]
    _, bedrock_messages = await model._map_messages(  # pyright: ignore[reportPrivateUsage]
        messages,
        ModelRequestParameters(),
        BedrockModelSettings(bedrock_cache_messages=True),
    )
    # Should not crash, no cache point added since no real user message.
    # No synthetic user message is prepended: Anthropic models accept a leading assistant turn.
    assert bedrock_messages == snapshot(
        [
            {'role': 'assistant', 'content': [{'text': 'Assistant response'}]},
        ]
    )


async def test_get_last_user_message_content_non_dict_block(
    allow_model_requests: None, bedrock_provider: BedrockProvider
):
    """Test _get_last_user_message_content returns None when last block is not a dict."""
    model = BedrockConverseModel('us.anthropic.claude-3-5-sonnet-20240620-v1:0', provider=bedrock_provider)
    # Directly test the helper with a message that has non-dict content
    messages: list[MessageUnionTypeDef] = [{'role': 'user', 'content': ['string content']}]  # type: ignore[list-item]
    result = model._get_last_user_message_content(messages)  # pyright: ignore[reportPrivateUsage]
    assert result is None


async def test_get_last_user_message_content_empty_content(
    allow_model_requests: None, bedrock_provider: BedrockProvider
):
    """Test _get_last_user_message_content returns None when content is empty or not a list."""
    model = BedrockConverseModel('us.anthropic.claude-3-5-sonnet-20240620-v1:0', provider=bedrock_provider)
    # Test with empty content list
    messages: list[MessageUnionTypeDef] = [{'role': 'user', 'content': []}]
    result = model._get_last_user_message_content(messages)  # pyright: ignore[reportPrivateUsage]
    assert result is None


def test_limit_cache_points_filters_excess_cache_points(bedrock_provider: BedrockProvider):
    """Test that _limit_cache_points filters out excess cache points beyond the limit of 4."""
    model = BedrockConverseModel('us.anthropic.claude-3-5-sonnet-20240620-v1:0', provider=bedrock_provider)

    # Create system prompt (no cache points)
    system_prompt: list[SystemContentBlockTypeDef] = [{'text': 'System prompt'}]

    # Create messages with 5 standalone cachePoint blocks (limit is 4)
    bedrock_messages: list[MessageUnionTypeDef] = [
        {
            'role': 'user',
            'content': [
                {'text': 'Context 1'},
                {'cachePoint': {'type': 'default'}},  # Will be filtered (oldest, over limit)
                {'text': 'Context 2'},
                {'cachePoint': {'type': 'default'}},  # Will be kept (4th newest)
                {'text': 'Context 3'},
                {'cachePoint': {'type': 'default'}},  # Will be kept (3rd newest)
                {'text': 'Context 4'},
                {'cachePoint': {'type': 'default'}},  # Will be kept (2nd newest)
                {'text': 'Question'},
                {'cachePoint': {'type': 'default'}},  # Will be kept (newest)
            ],
        },
    ]

    # Apply limit with no tools (max 4 cache points, we have 5)
    model._limit_cache_points(system_prompt, bedrock_messages, [])  # pyright: ignore[reportPrivateUsage]

    # Verify only 4 cache points remain (the newest ones)
    content = bedrock_messages[0]['content']
    assert isinstance(content, list)

    # Count remaining cache points
    cache_points = [b for b in content if isinstance(b, dict) and 'cachePoint' in b]
    assert len(cache_points) == 4  # Only 4 kept (the limit)

    # Verify no empty blocks exist
    empty_blocks = [b for b in content if isinstance(b, dict) and not b]
    assert len(empty_blocks) == 0


async def test_limit_cache_points_with_cache_messages(allow_model_requests: None, bedrock_provider: BedrockProvider):
    """Test that cache points are limited when using bedrock_cache_messages + CachePoint markers."""
    model = BedrockConverseModel('us.anthropic.claude-3-5-sonnet-20240620-v1:0', provider=bedrock_provider)
    # Create messages with 4 CachePoint markers + 1 from bedrock_cache_messages = 5 total
    # Only 4 should be kept (limit)
    messages: list[ModelMessage] = [
        ModelRequest(
            parts=[
                UserPromptPart(
                    content=[
                        'Context 1',
                        CachePoint(),  # Oldest, should be removed
                        'Context 2',
                        CachePoint(),  # Should be kept
                        'Context 3',
                        CachePoint(),  # Should be kept
                        'Context 4',
                        CachePoint(),  # Should be kept
                        'Question',
                    ]
                )
            ]
        )
    ]
    system_prompt, bedrock_messages = await model._map_messages(  # pyright: ignore[reportPrivateUsage]
        messages,
        ModelRequestParameters(),
        BedrockModelSettings(bedrock_cache_messages=True),
    )
    # Apply limit (this is normally called in _messages_create)
    model._limit_cache_points(system_prompt, bedrock_messages, [])  # pyright: ignore[reportPrivateUsage]

    # Count cache points in messages
    cache_count = 0
    for msg in bedrock_messages:
        for block in msg['content']:
            if 'cachePoint' in block:
                cache_count += 1

    # Should have exactly 4 cache points (the limit)
    assert cache_count == 4


async def test_limit_cache_points_all_settings(allow_model_requests: None, bedrock_provider: BedrockProvider):
    """Test cache point limiting with all cache settings enabled."""
    model = BedrockConverseModel('us.anthropic.claude-sonnet-4-20250514-v1:0', provider=bedrock_provider)

    # Create messages with 3 CachePoint markers
    messages: list[ModelMessage] = [
        ModelRequest(
            parts=[
                SystemPromptPart(content='System instructions.'),
                UserPromptPart(
                    content=[
                        'Context 1',
                        CachePoint(),  # Oldest, should be removed
                        'Context 2',
                        CachePoint(),  # Should be kept
                        'Context 3',
                        CachePoint(),  # Should be kept
                        'Question',
                    ]
                ),
            ]
        )
    ]

    # Map messages with cache_instructions enabled (uses 1 cache point)
    system_prompt, bedrock_messages = await model._map_messages(  # pyright: ignore[reportPrivateUsage]
        messages,
        ModelRequestParameters(),
        BedrockModelSettings(bedrock_cache_instructions=True),
    )

    # Create tools with cache point (uses 1 cache point)
    tools: list[ToolTypeDef] = [
        {'toolSpec': {'name': 'tool_one', 'inputSchema': {'json': {}}}},
        {'cachePoint': {'type': 'default'}},
    ]

    # Apply limit: 1 (system) + 1 (tools) = 2 used, 2 remaining for messages
    model._limit_cache_points(system_prompt, bedrock_messages, tools)  # pyright: ignore[reportPrivateUsage]

    # Count cache points in messages only
    cache_count = 0
    for msg in bedrock_messages:
        for block in msg['content']:
            if 'cachePoint' in block:
                cache_count += 1

    # Should have exactly 2 cache points in messages (4 total - 1 system - 1 tool = 2)
    assert cache_count == 2


async def test_bedrock_empty_model_response_skipped(bedrock_provider: BedrockProvider):
    """Test that ModelResponse with empty parts (e.g. content_filtered) is skipped in message mapping."""
    model = BedrockConverseModel('us.amazon.nova-micro-v1:0', provider=bedrock_provider)

    # Create a message history that includes a ModelResponse with empty parts
    req = [
        ModelRequest(parts=[UserPromptPart(content='Hello')]),
        ModelResponse(
            parts=[],
            usage=RequestUsage(input_tokens=100, output_tokens=1),
            model_name='us.amazon.nova-micro-v1:0',
            provider_name='bedrock',
            provider_details={'finish_reason': 'content_filtered'},
            finish_reason='content_filter',
        ),
        ModelRequest(parts=[UserPromptPart(content='Follow up question')]),
    ]

    # Call the mapping function directly
    _, bedrock_messages = await model._map_messages(req, ModelRequestParameters(), BedrockModelSettings())  # type: ignore[reportPrivateUsage]

    # The empty ModelResponse should be skipped, so we should only have 2 user messages
    # that get merged into one since they're consecutive after the empty response is skipped
    assert bedrock_messages == snapshot(
        [
            {'role': 'user', 'content': [{'text': 'Hello'}, {'text': 'Follow up question'}]},
        ]
    )


async def test_uploaded_file_wrong_provider(allow_model_requests: None, bedrock_provider: BedrockProvider):
    """Test that UploadedFile with wrong provider raises an error."""
    model = BedrockConverseModel('us.amazon.nova-pro-v1:0', provider=bedrock_provider)
    agent = Agent(model)

    with pytest.raises(UserError, match=r"provider_name='openai'.*cannot be used with BedrockConverseModel"):
        await agent.run(['Analyze this file', UploadedFile(file_id='s3://bucket/file.pdf', provider_name='openai')])


async def test_uploaded_file_non_s3_url(allow_model_requests: None, bedrock_provider: BedrockProvider):
    """Test that UploadedFile with non-S3 URL raises an error."""
    model = BedrockConverseModel('us.amazon.nova-pro-v1:0', provider=bedrock_provider)
    agent = Agent(model)

    with pytest.raises(UserError, match='UploadedFile for Bedrock must use an S3 URL'):
        await agent.run(
            [
                'Analyze this file',
                UploadedFile(
                    file_id='https://example.com/file.pdf', provider_name='bedrock', media_type='application/pdf'
                ),
            ]
        )


async def test_uploaded_file_no_extension_defaults_to_octet_stream(
    allow_model_requests: None, bedrock_provider: BedrockProvider
):
    """Test that UploadedFile without extension defaults to application/octet-stream which is unsupported."""
    model = BedrockConverseModel('us.amazon.nova-pro-v1:0', provider=bedrock_provider)
    agent = Agent(model)

    with pytest.raises(
        ModelFeatureUnsupportedError, match='Unsupported media type for Bedrock UploadedFile: application/octet-stream'
    ) as exc_info:
        await agent.run(
            [
                'Analyze this file',
                UploadedFile(
                    file_id='s3://bucket/file', provider_name='bedrock'
                ),  # No extension, defaults to octet-stream
            ]
        )
    assert exc_info.value.feature == 'uploaded_file_input'
    assert exc_info.value.model_name == 'us.amazon.nova-pro-v1:0'


async def test_uploaded_file_unsupported_media_type(allow_model_requests: None, bedrock_provider: BedrockProvider):
    """Test that UploadedFile with unsupported media type raises an error."""
    model = BedrockConverseModel('us.amazon.nova-pro-v1:0', provider=bedrock_provider)
    agent = Agent(model)

    with pytest.raises(
        ModelFeatureUnsupportedError, match='Unsupported media type for Bedrock UploadedFile'
    ) as exc_info:
        await agent.run(
            [
                'Analyze this file',
                UploadedFile(
                    file_id='s3://bucket/file.bin', provider_name='bedrock', media_type='application/octet-stream'
                ),
            ]
        )
    assert exc_info.value.feature == 'uploaded_file_input'
    assert exc_info.value.model_name == 'us.amazon.nova-pro-v1:0'


async def test_uploaded_file_image(bedrock_provider: BedrockProvider):
    """Test that UploadedFile with image media type is correctly mapped."""
    model = BedrockConverseModel('us.amazon.nova-pro-v1:0', provider=bedrock_provider)
    uploaded_file = UploadedFile(file_id='s3://my-bucket/image.png', provider_name='bedrock', media_type='image/png')

    req = [
        ModelRequest(parts=[UserPromptPart(content=['What is in this image?', uploaded_file])]),
    ]

    _, bedrock_messages = await model._map_messages(req, ModelRequestParameters(), None)  # type: ignore[reportPrivateUsage]

    assert bedrock_messages == snapshot(
        [
            {
                'role': 'user',
                'content': [
                    {'text': 'What is in this image?'},
                    {
                        'image': {
                            'format': 'png',
                            'source': {'s3Location': {'uri': 's3://my-bucket/image.png'}},
                        }
                    },
                ],
            }
        ]
    )


async def test_uploaded_file_video(bedrock_provider: BedrockProvider):
    """Test that UploadedFile with video media type is correctly mapped."""
    model = BedrockConverseModel('us.amazon.nova-pro-v1:0', provider=bedrock_provider)
    uploaded_file = UploadedFile(file_id='s3://my-bucket/video.mp4', provider_name='bedrock', media_type='video/mp4')

    req = [
        ModelRequest(parts=[UserPromptPart(content=['Describe this video', uploaded_file])]),
    ]

    _, bedrock_messages = await model._map_messages(req, ModelRequestParameters(), None)  # type: ignore[reportPrivateUsage]

    assert bedrock_messages == snapshot(
        [
            {
                'role': 'user',
                'content': [
                    {'text': 'Describe this video'},
                    {
                        'video': {
                            'format': 'mp4',
                            'source': {'s3Location': {'uri': 's3://my-bucket/video.mp4'}},
                        }
                    },
                ],
            }
        ]
    )


async def test_uploaded_file_document(bedrock_provider: BedrockProvider):
    """Test that UploadedFile with document media type is correctly mapped."""
    model = BedrockConverseModel('us.amazon.nova-pro-v1:0', provider=bedrock_provider)
    uploaded_file = UploadedFile(
        file_id='s3://my-bucket/report.pdf', provider_name='bedrock', media_type='application/pdf'
    )

    req = [
        ModelRequest(parts=[UserPromptPart(content=['What is in this document?', uploaded_file])]),
    ]

    _, bedrock_messages = await model._map_messages(req, ModelRequestParameters(), None)  # type: ignore[reportPrivateUsage]

    assert bedrock_messages == snapshot(
        [
            {
                'role': 'user',
                'content': [
                    {'text': 'What is in this document?'},
                    {
                        'document': {
                            'format': 'pdf',
                            'name': IsStr(),
                            'source': {'s3Location': {'uri': 's3://my-bucket/report.pdf'}},
                        }
                    },
                ],
            }
        ]
    )


async def test_uploaded_file_s3_with_bucket_owner(bedrock_provider: BedrockProvider):
    """Test that UploadedFile S3 URLs with bucketOwner parameter are parsed correctly."""
    model = BedrockConverseModel('us.amazon.nova-pro-v1:0', provider=bedrock_provider)
    uploaded_file = UploadedFile(
        file_id='s3://my-bucket/image.png?bucketOwner=123456789012', provider_name='bedrock', media_type='image/png'
    )

    req = [
        ModelRequest(parts=[UserPromptPart(content=['What is in this image?', uploaded_file])]),
    ]

    _, bedrock_messages = await model._map_messages(req, ModelRequestParameters(), None)  # type: ignore[reportPrivateUsage]

    assert bedrock_messages == snapshot(
        [
            {
                'role': 'user',
                'content': [
                    {'text': 'What is in this image?'},
                    {
                        'image': {
                            'format': 'png',
                            'source': {
                                's3Location': {
                                    'uri': 's3://my-bucket/image.png',
                                    'bucketOwner': '123456789012',
                                }
                            },
                        }
                    },
                ],
            }
        ]
    )


async def test_uploaded_file_media_type_inference(bedrock_provider: BedrockProvider):
    """Test that UploadedFile infers media type from file extension."""
    model = BedrockConverseModel('us.amazon.nova-pro-v1:0', provider=bedrock_provider)
    # No media_type provided, should infer from .pdf extension
    uploaded_file = UploadedFile(file_id='s3://my-bucket/report.pdf', provider_name='bedrock')

    req = [
        ModelRequest(parts=[UserPromptPart(content=['What is in this document?', uploaded_file])]),
    ]

    _, bedrock_messages = await model._map_messages(req, ModelRequestParameters(), None)  # type: ignore[reportPrivateUsage]

    assert bedrock_messages == snapshot(
        [
            {
                'role': 'user',
                'content': [
                    {'text': 'What is in this document?'},
                    {
                        'document': {
                            'format': 'pdf',
                            'name': IsStr(),
                            'source': {'s3Location': {'uri': 's3://my-bucket/report.pdf'}},
                        }
                    },
                ],
            }
        ]
    )


async def test_bedrock_map_messages_builtin_tool_provider_filtering(
    allow_model_requests: None, bedrock_provider: BedrockProvider
):
    model = BedrockConverseModel('us.amazon.nova-2-lite-v1:0', provider=bedrock_provider)

    messages: list[ModelMessage] = [
        ModelResponse(
            parts=[
                # NativeToolCallPart (w/dict) for bedrock (should be included)
                NativeToolCallPart(
                    provider_name='bedrock',
                    tool_name=CodeExecutionTool.kind,
                    args={'snippet': 'print("hello")'},
                    tool_call_id='call_1',
                ),
                # NativeToolReturnPart for bedrock with empty provider_details (should be included)
                NativeToolReturnPart(
                    provider_name='bedrock',
                    tool_name=CodeExecutionTool.kind,
                    content={'stdOut': 'hello', 'stdErr': '', 'exitCode': 0, 'isError': False},
                    tool_call_id='call_1',
                    provider_details={},
                ),
                # NativeToolCallPart for the other provider (should NOT be included)
                NativeToolCallPart(
                    provider_name='anthropic',
                    tool_name=CodeExecutionTool.kind,
                    args={'code': 'print("other")'},
                    tool_call_id='call_2',
                ),
                # NativeToolReturnPart for the other provider (should NOT be included)
                NativeToolReturnPart(
                    provider_name='anthropic',
                    tool_name=CodeExecutionTool.kind,
                    content={'stdOut': 'other', 'stdErr': '', 'exitCode': 0, 'isError': False},
                    tool_call_id='call_2',
                ),
                # NativeToolCallPart (w/str) for bedrock (should be included)
                NativeToolCallPart(
                    provider_name='bedrock',
                    tool_name=CodeExecutionTool.kind,
                    args='{"snippet": "10*5"}',
                    tool_call_id='call_3',
                ),
                # NativeToolReturnPart for the bedrock provider with status (should be included)
                NativeToolReturnPart(
                    provider_name='bedrock',
                    tool_name=CodeExecutionTool.kind,
                    content={'stdOut': '50', 'stdErr': '', 'exitCode': 0, 'isError': False},
                    tool_call_id='call_3',
                    provider_details={'status': 'success'},
                ),
                # NativeToolCallPart for the bedrock provider but unmapped tool (should NOT be included)
                NativeToolCallPart(
                    provider_name='bedrock',
                    tool_name='foo',
                    args={'snippet': 'print("unknown")'},
                    tool_call_id='call_4',
                ),
                # NativeToolReturnPart for the bedrock provider but unmapped tool (should NOT be included)
                NativeToolReturnPart(
                    provider_name='bedrock',
                    tool_name='foo',
                    content={'other': 'content'},
                    tool_call_id='call_4',
                    provider_details={'status': 'success'},
                ),
            ]
        )
    ]

    _, bedrock_messages = await model._map_messages(  # type: ignore[reportPrivateUsage]
        messages,
        ModelRequestParameters(
            function_tools=[],
            allow_text_output=True,
            native_tools=[CodeExecutionTool()],
        ),
        None,
    )
    assert bedrock_messages == snapshot(
        [
            {'role': 'user', 'content': [{'text': '.'}]},
            {
                'role': 'assistant',
                'content': [
                    {
                        'toolUse': {
                            'toolUseId': 'call_1',
                            'name': 'nova_code_interpreter',
                            'input': {'snippet': 'print("hello")'},
                            'type': 'server_tool_use',
                        }
                    },
                    {
                        'toolResult': {
                            'toolUseId': 'call_1',
                            'content': [{'json': {'stdOut': 'hello', 'stdErr': '', 'exitCode': 0, 'isError': False}}],
                            'type': 'nova_code_interpreter_result',
                        }
                    },
                    {
                        'toolUse': {
                            'toolUseId': 'call_3',
                            'name': 'nova_code_interpreter',
                            'input': {'snippet': '10*5'},
                            'type': 'server_tool_use',
                        }
                    },
                    {
                        'toolResult': {
                            'toolUseId': 'call_3',
                            'content': [{'json': {'stdOut': '50', 'stdErr': '', 'exitCode': 0, 'isError': False}}],
                            'type': 'nova_code_interpreter_result',
                            'status': 'success',
                        }
                    },
                ],
            },
        ]
    )


async def test_bedrock_model_with_code_execution_tool(allow_model_requests: None, bedrock_provider: BedrockProvider):
    model = BedrockConverseModel('us.amazon.nova-2-lite-v1:0', provider=bedrock_provider)
    agent = Agent(
        model=model, system_prompt='You are a helpful chatbot.', capabilities=[NativeTool(CodeExecutionTool())]
    )

    class Response(TypedDict):
        result: float

    # First turn
    result1 = await agent.run('What is 1234 * 5678?', output_type=Response)
    assert result1.output == snapshot({'result': 7006652.0})
    assert result1.all_messages() == snapshot(
        [
            ModelRequest(
                parts=[
                    SystemPromptPart(content='You are a helpful chatbot.', timestamp=IsDatetime()),
                    UserPromptPart(content='What is 1234 * 5678?', timestamp=IsDatetime()),
                ],
                timestamp=IsDatetime(),
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
            ModelResponse(
                parts=[
                    NativeToolCallPart(
                        tool_name='code_execution',
                        args={'snippet': '1234 * 5678'},
                        tool_call_id='tooluse_dV5ehBNfl1hUE-UTM9cIww',
                        provider_name='bedrock',
                    ),
                    NativeToolReturnPart(
                        tool_name='code_execution',
                        content={'stdOut': '7006652', 'stdErr': '', 'exitCode': 0, 'isError': False},
                        tool_call_id='tooluse_dV5ehBNfl1hUE-UTM9cIww',
                        timestamp=IsDatetime(),
                        provider_name='bedrock',
                        provider_details={'status': 'success'},
                    ),
                    ToolCallPart(
                        tool_name='final_result',
                        args={'result': 7006652.0},
                        tool_call_id='tooluse_DaRsVjwcShCI_3pOsIsWqg',
                        tool_kind='output',
                    ),
                ],
                usage=RequestUsage(input_tokens=1002, output_tokens=59, cost=Decimal('0.00049291')),
                model_name='us.amazon.nova-2-lite-v1:0',
                model_id='bedrock:us.amazon.nova-2-lite-v1:0',
                timestamp=IsDatetime(),
                provider_name='bedrock',
                provider_url='https://bedrock-runtime.us-east-1.amazonaws.com',
                provider_details={'finish_reason': 'tool_use'},
                finish_reason='tool_call',
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
            ModelRequest(
                parts=[
                    ToolReturnPart(
                        tool_name='final_result',
                        content='Final result processed.',
                        tool_call_id='tooluse_DaRsVjwcShCI_3pOsIsWqg',
                        tool_kind='output',
                        timestamp=IsDatetime(),
                    )
                ],
                timestamp=IsDatetime(),
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
        ]
    )

    # Second turn
    result2 = await agent.run('Now multiply that by 2', message_history=result1.new_messages(), output_type=Response)
    assert result2.output == snapshot({'result': 14013304.0})
    assert result2.new_messages() == snapshot(
        [
            ModelRequest(
                parts=[UserPromptPart(content='Now multiply that by 2', timestamp=IsDatetime())],
                timestamp=IsDatetime(),
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
            ModelResponse(
                parts=[
                    NativeToolCallPart(
                        tool_name='code_execution',
                        args={'snippet': '7006652 * 2'},
                        tool_call_id='tooluse_VYEuMWAFChlHdy6-56IQ4g',
                        provider_name='bedrock',
                    ),
                    NativeToolReturnPart(
                        tool_name='code_execution',
                        content={'stdOut': '14013304', 'stdErr': '', 'exitCode': 0, 'isError': False},
                        tool_call_id='tooluse_VYEuMWAFChlHdy6-56IQ4g',
                        timestamp=IsDatetime(),
                        provider_name='bedrock',
                        provider_details={'status': 'success'},
                    ),
                    ToolCallPart(
                        tool_name='final_result',
                        args={'result': 14013304.0},
                        tool_call_id='tooluse_RyG7SphVTsuS_8GFmX9hIA',
                        tool_kind='output',
                    ),
                ],
                usage=RequestUsage(input_tokens=1148, output_tokens=59, cost=Decimal('0.00054109')),
                model_name='us.amazon.nova-2-lite-v1:0',
                model_id='bedrock:us.amazon.nova-2-lite-v1:0',
                timestamp=IsDatetime(),
                provider_name='bedrock',
                provider_url='https://bedrock-runtime.us-east-1.amazonaws.com',
                provider_details={'finish_reason': 'tool_use'},
                finish_reason='tool_call',
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
            ModelRequest(
                parts=[
                    ToolReturnPart(
                        tool_name='final_result',
                        content='Final result processed.',
                        tool_call_id='tooluse_RyG7SphVTsuS_8GFmX9hIA',
                        tool_kind='output',
                        timestamp=IsDatetime(),
                    )
                ],
                timestamp=IsDatetime(),
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
        ]
    )


async def test_bedrock_model_code_execution_tool_sandbox_timeout(
    allow_model_requests: None, bedrock_provider: BedrockProvider
):
    """A Nova code-interpreter sandbox timeout round-trips as `content=None`.

    Nova's interpreter returns one `json` block whenever the code runs, code errors included. The only other shape
    seen live is a sandbox timeout: `status: 'error'` with empty `content`. Bedrock rejects that empty list when it's
    sent back, so the `None` it parses to goes back as `[{'json': None}]`, which Bedrock accepts. Pinned so the
    single-block normalization isn't reworked for content shapes Bedrock doesn't send:
    https://github.com/pydantic/pydantic-ai/issues/8582
    """
    model = BedrockConverseModel('us.amazon.nova-2-lite-v1:0', provider=bedrock_provider)
    agent = Agent(model=model, capabilities=[NativeTool(CodeExecutionTool())])

    result1 = await agent.run(
        'Use your code interpreter tool to execute exactly the following Python code, verbatim, once. '
        'Do not modify it and do not retry it. Then report what happened.\n\n'
        '```python\nimport time\nwhile True:\n    time.sleep(1)\n```',
        model_settings={'temperature': 0.0},
    )
    assert result1.all_messages() == snapshot(
        [
            ModelRequest(
                parts=[
                    UserPromptPart(
                        content="""\
Use your code interpreter tool to execute exactly the following Python code, verbatim, once. Do not modify it and do not retry it. Then report what happened.

```python
import time
while True:
    time.sleep(1)
```\
""",
                        timestamp=IsDatetime(),
                    )
                ],
                timestamp=IsDatetime(),
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
            ModelResponse(
                parts=[
                    NativeToolCallPart(
                        tool_name='code_execution',
                        args={
                            'snippet': """\
import time
while True:
    time.sleep(1)\
"""
                        },
                        tool_call_id='tooluse_pzqySiiYaDhuZz9jPLvwcQ',
                        provider_name='bedrock',
                    ),
                    NativeToolReturnPart(
                        tool_name='code_execution',
                        content=None,
                        tool_call_id='tooluse_pzqySiiYaDhuZz9jPLvwcQ',
                        timestamp=IsDatetime(),
                        provider_name='bedrock',
                        provider_details={'status': 'error'},
                    ),
                    TextPart(content=IsStr()),
                ],
                usage=RequestUsage(input_tokens=996, output_tokens=326, cost=Decimal('0.00122518')),
                model_name='us.amazon.nova-2-lite-v1:0',
                model_id='bedrock:us.amazon.nova-2-lite-v1:0',
                timestamp=IsDatetime(),
                provider_name='bedrock',
                provider_url='https://bedrock-runtime.us-east-1.amazonaws.com',
                provider_details={'finish_reason': 'end_turn'},
                finish_reason='stop',
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
        ]
    )

    with capture_bedrock_request_bodies(model) as sent_requests:
        result2 = await agent.run(
            'In one sentence: what did the code interpreter return?', message_history=result1.all_messages()
        )
    assert [
        block['toolResult']
        for message in sent_requests[0]['messages']
        for block in message['content']
        if 'toolResult' in block
    ] == snapshot(
        [
            {
                'toolUseId': 'tooluse_pzqySiiYaDhuZz9jPLvwcQ',
                'content': [{'json': None}],
                'type': 'nova_code_interpreter_result',
                'status': 'error',
            }
        ]
    )
    assert result2.output == snapshot(
        'The code interpreter returned an error because the provided code contains an infinite loop that never terminates, preventing execution.'
    )


async def test_bedrock_model_code_execution_tool_stream(allow_model_requests: None, bedrock_provider: BedrockProvider):
    model = BedrockConverseModel('us.amazon.nova-2-lite-v1:0', provider=bedrock_provider)
    agent = Agent(
        model=model, system_prompt='You are a helpful chatbot.', capabilities=[NativeTool(CodeExecutionTool())]
    )

    class Response(TypedDict):
        result: float

    event_parts: list[Any] = []
    async with agent.iter('What is 1234 * 5678?', output_type=Response) as agent_run:
        async for node in agent_run:
            if Agent.is_model_request_node(node) or Agent.is_call_tools_node(node):
                async with node.stream(agent_run.ctx) as request_stream:
                    async for event in request_stream:
                        event_parts.append(event)

    assert agent_run.result is not None
    assert agent_run.result.output == snapshot({'result': 7006652.0})
    assert agent_run.result.all_messages() == snapshot(
        [
            ModelRequest(
                parts=[
                    SystemPromptPart(content='You are a helpful chatbot.', timestamp=IsDatetime()),
                    UserPromptPart(content='What is 1234 * 5678?', timestamp=IsDatetime()),
                ],
                timestamp=IsDatetime(),
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
            ModelResponse(
                parts=[
                    NativeToolCallPart(
                        tool_name='code_execution',
                        args='{"snippet":"1234 * 5678"}',
                        tool_call_id='tooluse_VQNZJRUFMoqZzszVsRd4og',
                        provider_name='bedrock',
                    ),
                    NativeToolReturnPart(
                        tool_name='code_execution',
                        content={'stdOut': '7006652', 'stdErr': '', 'exitCode': 0, 'isError': False},
                        tool_call_id='tooluse_VQNZJRUFMoqZzszVsRd4og',
                        timestamp=IsDatetime(),
                        provider_name='bedrock',
                        provider_details={'status': 'success'},
                    ),
                    ToolCallPart(
                        tool_name='final_result',
                        args='{"result":7006652.0}',
                        tool_call_id='tooluse_ptgCcZ0uQu-UUMz0abqoWw',
                        tool_kind='output',
                    ),
                ],
                usage=RequestUsage(input_tokens=1002, output_tokens=59, cost=Decimal('0.00049291')),
                model_name='us.amazon.nova-2-lite-v1:0',
                model_id='bedrock:us.amazon.nova-2-lite-v1:0',
                timestamp=IsDatetime(),
                provider_name='bedrock',
                provider_url='https://bedrock-runtime.us-east-1.amazonaws.com',
                provider_details={'finish_reason': 'tool_use'},
                finish_reason='tool_call',
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
            ModelRequest(
                parts=[
                    ToolReturnPart(
                        tool_name='final_result',
                        content='Final result processed.',
                        tool_call_id='tooluse_ptgCcZ0uQu-UUMz0abqoWw',
                        tool_kind='output',
                        timestamp=IsDatetime(),
                    )
                ],
                timestamp=IsDatetime(),
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
        ]
    )
    assert event_parts == snapshot(
        [
            PartStartEvent(
                index=0,
                part=NativeToolCallPart(
                    tool_name='code_execution',
                    tool_call_id='tooluse_VQNZJRUFMoqZzszVsRd4og',
                    provider_name='bedrock',
                ),
            ),
            PartDeltaEvent(
                index=0,
                delta=ToolCallPartDelta(
                    args_delta='{"snippet":"1234 * 5678"}', tool_call_id='tooluse_VQNZJRUFMoqZzszVsRd4og'
                ),
            ),
            PartEndEvent(
                index=0,
                part=NativeToolCallPart(
                    tool_name='code_execution',
                    args='{"snippet":"1234 * 5678"}',
                    tool_call_id='tooluse_VQNZJRUFMoqZzszVsRd4og',
                    provider_name='bedrock',
                ),
                next_part_kind='builtin-tool-return',
            ),
            PartStartEvent(
                index=1,
                part=NativeToolReturnPart(
                    tool_name='code_execution',
                    content={'stdOut': '7006652', 'stdErr': '', 'exitCode': 0, 'isError': False},
                    tool_call_id='tooluse_VQNZJRUFMoqZzszVsRd4og',
                    timestamp=IsDatetime(),
                    provider_name='bedrock',
                    provider_details={'status': 'success'},
                ),
                previous_part_kind='builtin-tool-call',
            ),
            PartStartEvent(
                index=2,
                part=ToolCallPart(
                    tool_name='final_result', tool_call_id='tooluse_ptgCcZ0uQu-UUMz0abqoWw', tool_kind='output'
                ),
                previous_part_kind='builtin-tool-return',
            ),
            FinalResultEvent(tool_name='final_result', tool_call_id='tooluse_ptgCcZ0uQu-UUMz0abqoWw'),
            PartDeltaEvent(
                index=2,
                delta=ToolCallPartDelta(
                    args_delta='{"result":7006652.0}', tool_call_id='tooluse_ptgCcZ0uQu-UUMz0abqoWw'
                ),
            ),
            PartEndEvent(
                index=2,
                part=ToolCallPart(
                    tool_name='final_result',
                    args='{"result":7006652.0}',
                    tool_call_id='tooluse_ptgCcZ0uQu-UUMz0abqoWw',
                    tool_kind='output',
                ),
            ),
            OutputToolCallEvent(
                part=ToolCallPart(
                    tool_name='final_result',
                    args='{"result":7006652.0}',
                    tool_call_id='tooluse_ptgCcZ0uQu-UUMz0abqoWw',
                    tool_kind='output',
                ),
                args_valid=True,
            ),
            OutputToolResultEvent(
                part=ToolReturnPart(
                    tool_name='final_result',
                    content='Final result processed.',
                    tool_call_id='tooluse_ptgCcZ0uQu-UUMz0abqoWw',
                    tool_kind='output',
                    timestamp=IsDatetime(),
                )
            ),
        ]
    )


async def test_image_url_unsupported_format(bedrock_provider: BedrockProvider):
    """Test that ImageUrl with unsupported image format raises an error."""
    model = BedrockConverseModel('us.amazon.nova-pro-v1:0', provider=bedrock_provider)

    image_url = ImageUrl(url='s3://bucket/image.bmp', media_type='image/bmp')

    req = [
        ModelRequest(parts=[UserPromptPart(content=['What is in this image?', image_url])]),
    ]

    with pytest.raises(UserError, match='Unsupported image format: bmp'):
        await model._map_messages(req, ModelRequestParameters(), None)  # type: ignore[reportPrivateUsage]


async def test_video_url_unsupported_format(bedrock_provider: BedrockProvider):
    """Test that VideoUrl with unsupported video format raises an error."""
    model = BedrockConverseModel('us.amazon.nova-pro-v1:0', provider=bedrock_provider)

    video_url = VideoUrl(url='s3://bucket/video.avi', media_type='video/avi')

    req = [
        ModelRequest(parts=[UserPromptPart(content=['Describe this video', video_url])]),
    ]

    with pytest.raises(UserError, match='Unsupported video format: avi'):
        await model._map_messages(req, ModelRequestParameters(), None)  # type: ignore[reportPrivateUsage]


async def test_document_url_unsupported_format(bedrock_provider: BedrockProvider):
    """Test that DocumentUrl with unsupported document format raises an error."""
    model = BedrockConverseModel('us.amazon.nova-pro-v1:0', provider=bedrock_provider)

    doc_url = DocumentUrl(url='s3://bucket/file.rtf', media_type='application/rtf')

    req = [
        ModelRequest(parts=[UserPromptPart(content=['Summarize this document', doc_url])]),
    ]

    with pytest.raises(ModelFeatureUnsupportedError, match='Unsupported document format: rtf') as exc_info:
        await model._map_messages(req, ModelRequestParameters(), None)  # type: ignore[reportPrivateUsage]
    assert exc_info.value.feature == 'document_input'
    assert exc_info.value.model_name == 'us.amazon.nova-pro-v1:0'


async def test_binary_content_unsupported_document_format(
    allow_model_requests: None, bedrock_provider: BedrockProvider
):
    """Binary document content with an unsupported format raises the feature error naming this model.

    Not a VCR test: the model refuses the document while mapping, before any request is sent.
    """
    model = BedrockConverseModel('us.amazon.nova-pro-v1:0', provider=bedrock_provider)

    with pytest.raises(ModelFeatureUnsupportedError, match='Unsupported document format: rtf') as exc_info:
        await Agent(model).run(['Summarize this document', BinaryContent(b'{\\rtf1 hi}', media_type='application/rtf')])
    assert exc_info.value.feature == 'document_input'
    assert exc_info.value.model_name == 'us.amazon.nova-pro-v1:0'


async def test_response_speech_part_raises_user_error(bedrock_provider: BedrockProvider):
    """An unconverted `SpeechPart` in a response raises the `UserError` that names `prepare_messages`.

    `Agent` runs `prepare_messages`, which converts it, so only a direct `Model.request()` reaches this mapping.
    """
    model = BedrockConverseModel('us.amazon.nova-pro-v1:0', provider=bedrock_provider)

    messages: list[ModelMessage] = [
        ModelRequest(parts=[UserPromptPart(content='Hello')]),
        ModelResponse(parts=[SpeechPart(speaker='assistant', transcript='Hi there')]),
    ]

    with pytest.raises(UserError, match='`SpeechPart` cannot be sent to this model as-is'):
        await model._map_messages(messages, ModelRequestParameters(), None)  # type: ignore[reportPrivateUsage]


async def test_uploaded_file_unsupported_video_media_type(
    allow_model_requests: None, bedrock_provider: BedrockProvider
):
    """Test that UploadedFile with unsupported video media type raises an error."""
    model = BedrockConverseModel('us.amazon.nova-pro-v1:0', provider=bedrock_provider)
    agent = Agent(model)

    with pytest.raises(
        ModelFeatureUnsupportedError, match='Unsupported media type for Bedrock UploadedFile: video/avi'
    ) as exc_info:
        await agent.run(
            [
                'Describe this video',
                UploadedFile(file_id='s3://bucket/video.avi', provider_name='bedrock', media_type='video/avi'),
            ]
        )
    assert exc_info.value.feature == 'uploaded_file_input'
    assert exc_info.value.model_name == 'us.amazon.nova-pro-v1:0'


async def test_uploaded_file_audio_not_supported(allow_model_requests: None, bedrock_provider: BedrockProvider):
    """Test that UploadedFile with audio media type raises an error."""
    model = BedrockConverseModel('us.amazon.nova-pro-v1:0', provider=bedrock_provider)
    agent = Agent(model)

    with pytest.raises(
        ModelFeatureUnsupportedError, match='Audio files are not supported for Bedrock UploadedFile'
    ) as exc_info:
        await agent.run(
            [
                'Transcribe this audio',
                UploadedFile(file_id='s3://bucket/audio.wav', provider_name='bedrock', media_type='audio/wav'),
            ]
        )
    assert exc_info.value.feature == 'uploaded_file_input'
    assert exc_info.value.model_name == 'us.amazon.nova-pro-v1:0'

    # Audio types with no Bedrock format take the unsupported-media-type branch.
    with pytest.raises(
        ModelFeatureUnsupportedError, match='Unsupported media type for Bedrock UploadedFile: audio/mp4'
    ) as exc_info:
        await agent.run(
            [
                'Transcribe this audio',
                UploadedFile(file_id='s3://bucket/audio.m4a', provider_name='bedrock', media_type='audio/mp4'),
            ]
        )
    assert exc_info.value.feature == 'uploaded_file_input'
    assert exc_info.value.model_name == 'us.amazon.nova-pro-v1:0'


@pytest.mark.vcr()
@pytest.mark.parametrize(
    'model_name',
    [
        pytest.param('us.anthropic.claude-sonnet-4-5-20250929-v1:0', id='claude-sonnet-4-5'),
        pytest.param('us.amazon.nova-micro-v1:0', id='nova-micro'),
    ],
)
async def test_bedrock_model_with_instructions_only(
    allow_model_requests: None, bedrock_provider: BedrockProvider, model_name: BedrockModelName
):
    """Test that agent.run() works without a user prompt, using only a system prompt.

    Bedrock requires conversations to start with a user message. When called with only a
    system prompt, the model layer synthesizes a placeholder user message automatically.
    See: https://github.com/pydantic/pydantic-ai/issues/4495
    """
    model = BedrockConverseModel(model_name, provider=bedrock_provider)
    # Claude's thinking is verified by the Anthropic API too, so its responses record that.
    canonical_system = 'anthropic' if 'anthropic' in model_name else None
    agent = Agent(model=model, system_prompt='Generate a short greeting.')

    result = await agent.run()
    assert result.output
    assert result.response.model_name == model_name
    assert result.all_messages() == snapshot(
        [
            ModelRequest(
                parts=[SystemPromptPart(content='Generate a short greeting.', timestamp=IsDatetime())],
                timestamp=IsDatetime(),
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
            ModelResponse(
                parts=[TextPart(content=IsStr())],
                usage=IsInstance(RequestUsage),
                model_name=IsStr(),
                model_id=f'bedrock:{model_name}',
                timestamp=IsDatetime(),
                provider_name='bedrock',
                provider_url='https://bedrock-runtime.us-east-1.amazonaws.com',
                canonical_system=canonical_system,
                provider_details={'finish_reason': 'end_turn'},
                finish_reason='stop',
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
        ]
    )


@pytest.mark.vcr()
@pytest.mark.parametrize(
    'model_name',
    [
        pytest.param('us.anthropic.claude-sonnet-4-5-20250929-v1:0', id='claude-sonnet-4-5'),
        pytest.param('us.amazon.nova-micro-v1:0', id='nova-micro'),
    ],
)
async def test_bedrock_model_instructions_only_then_message_history(
    allow_model_requests: None, bedrock_provider: BedrockProvider, model_name: BedrockModelName
):
    """Test that message_history from a system-prompt-only run works in a follow-up run.

    Verifies the scenario where a first run with only instructions produces a history
    starting with an assistant message (after system parts are extracted), and a second
    run using that history doesn't fail.
    See: https://github.com/pydantic/pydantic-ai/issues/4495
    """
    model = BedrockConverseModel(model_name, provider=bedrock_provider)
    # Claude's thinking is verified by the Anthropic API too, so its responses record that.
    canonical_system = 'anthropic' if 'anthropic' in model_name else None
    agent = Agent(model=model, system_prompt='Generate a short greeting.')

    first_result = await agent.run()
    second_result = await agent.run('Now say goodbye.', message_history=first_result.all_messages())
    assert second_result.output
    assert second_result.response.model_name == model_name
    assert second_result.all_messages() == snapshot(
        [
            ModelRequest(
                parts=[SystemPromptPart(content='Generate a short greeting.', timestamp=IsDatetime())],
                timestamp=IsDatetime(),
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
            ModelResponse(
                parts=[TextPart(content=IsStr())],
                usage=IsInstance(RequestUsage),
                model_name=IsStr(),
                model_id=f'bedrock:{model_name}',
                timestamp=IsDatetime(),
                provider_name='bedrock',
                provider_url='https://bedrock-runtime.us-east-1.amazonaws.com',
                canonical_system=canonical_system,
                provider_details={'finish_reason': 'end_turn'},
                finish_reason='stop',
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
            ModelRequest(
                parts=[UserPromptPart(content='Now say goodbye.', timestamp=IsDatetime())],
                timestamp=IsDatetime(),
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
            ModelResponse(
                parts=[TextPart(content=IsStr())],
                usage=IsInstance(RequestUsage),
                model_name=model_name,
                model_id=f'bedrock:{model_name}',
                timestamp=IsDatetime(),
                provider_name='bedrock',
                provider_url='https://bedrock-runtime.us-east-1.amazonaws.com',
                canonical_system=canonical_system,
                provider_details={'finish_reason': 'end_turn'},
                finish_reason='stop',
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
        ]
    )


async def test_bedrock_non_leading_system_prompt_wraps_as_user_message(bedrock_provider: BedrockProvider):
    model = BedrockConverseModel('us.amazon.nova-pro-v1:0', provider=bedrock_provider)

    messages: list[ModelMessage] = [
        ModelRequest(parts=[SystemPromptPart(content='You are helpful.'), UserPromptPart(content='hi')]),
        ModelResponse(parts=[TextPart(content='hello')]),
        ModelRequest(parts=[SystemPromptPart(content='Now be terse.'), UserPromptPart(content='what next?')]),
    ]
    prepared = model.prepare_messages(messages)
    system_prompt, bedrock_messages = await model._map_messages(  # pyright: ignore[reportPrivateUsage]
        prepared, ModelRequestParameters(), BedrockModelSettings()
    )

    assert system_prompt == [
        {'text': lookalike_note_announcement(system_role=False)},
        {'text': 'You are helpful.'},
    ]
    text_blocks = [
        block['text']
        for msg in cast(list[Any], bedrock_messages)
        if msg['role'] == 'user'
        for block in msg['content']
        if 'text' in block
    ]
    assert '<system>Now be terse.</system>' in text_blocks
    assert 'You are helpful.' not in text_blocks


async def test_bedrock_system_prompt_after_user_part_stays_in_messages(bedrock_provider: BedrockProvider):
    """An instruction merged into the first request after user content must not rewrite the cache prefix."""
    model = BedrockConverseModel('us.anthropic.claude-opus-4-8', provider=bedrock_provider)
    messages: list[ModelMessage] = [ModelRequest(parts=[UserPromptPart(content='x'), SystemPromptPart(content='mid')])]

    prepared = model.prepare_messages(messages)
    system_prompt, bedrock_messages = await model._map_messages(  # pyright: ignore[reportPrivateUsage]
        prepared, ModelRequestParameters(), BedrockModelSettings()
    )

    assert system_prompt == []
    assert bedrock_messages == [
        {'role': 'user', 'content': [{'text': 'x'}, {'text': '<system>mid</system>'}]},
    ]


def _tool_result_then_document_history() -> list[ModelMessage]:
    """A completed tool call whose result is the last message, then a user turn with a document.

    Merged naively this yields one user message co-locating a `toolResult` with a `document` block,
    which several models reject. See #6081.
    """
    return [
        ModelRequest(parts=[UserPromptPart(content='show me my expenses')]),
        ModelResponse(parts=[ToolCallPart(tool_name='get', args={}, tool_call_id='t1')]),
        ModelRequest(parts=[ToolReturnPart(tool_name='get', content='ok', tool_call_id='t1')]),
        ModelRequest(
            parts=[
                UserPromptPart(
                    content=[
                        'what accounts are in this?',
                        DocumentUrl(url='s3://bucket/file.csv', media_type='text/csv'),
                    ]
                )
            ]
        ),
    ]


async def test_bedrock_anthropic_tool_result_and_document_alternate(bedrock_provider: BedrockProvider):
    """Anthropic rejects a document co-located with a `toolResult`, so the turns are split (#6081).

    Unit test (not VCR): our cassette matcher isn't sensitive to the request body, so a regression in
    this message shaping could still match a recording and pass green. Asserting the mapped sequence
    directly is what catches that.
    """
    model = BedrockConverseModel('us.anthropic.claude-sonnet-4-5-20250929-v1:0', provider=bedrock_provider)
    prepared = model.prepare_messages(_tool_result_then_document_history())
    _, bedrock_messages = await model._map_messages(  # pyright: ignore[reportPrivateUsage]
        prepared, ModelRequestParameters(), BedrockModelSettings()
    )

    # The `toolResult` and `document` turns are separated by a synthetic assistant turn rather than merged.
    assert bedrock_messages == snapshot(
        [
            {'role': 'user', 'content': [{'text': 'show me my expenses'}]},
            {'role': 'assistant', 'content': [{'toolUse': {'toolUseId': 't1', 'name': 'get', 'input': {}}}]},
            {
                'role': 'user',
                'content': [{'toolResult': {'toolUseId': 't1', 'content': [{'text': 'ok'}], 'status': 'success'}}],
            },
            {'role': 'assistant', 'content': [{'text': '.'}]},
            {
                'role': 'user',
                'content': [
                    {'text': 'what accounts are in this?'},
                    {
                        'document': {
                            'name': 'Document 1',
                            'format': 'csv',
                            'source': {'s3Location': {'uri': 's3://bucket/file.csv'}},
                        }
                    },
                ],
            },
        ]
    )


async def test_bedrock_nova_tool_result_and_document_merge(bedrock_provider: BedrockProvider):
    """Nova has no co-location constraint, so the turns are merged (no synthetic assistant turn).

    Guards against over-applying the #6081 split to models that accept a `toolResult` alongside a document.
    Unit test (not VCR): it pins the mapped request-payload shape, which our cassette matcher isn't
    sensitive to, so a regression could still match a recording and pass green.
    """
    model = BedrockConverseModel('us.amazon.nova-pro-v1:0', provider=bedrock_provider)
    prepared = model.prepare_messages(_tool_result_then_document_history())
    _, bedrock_messages = await model._map_messages(  # pyright: ignore[reportPrivateUsage]
        prepared, ModelRequestParameters(), BedrockModelSettings()
    )

    assert bedrock_messages == snapshot(
        [
            {'role': 'user', 'content': [{'text': 'show me my expenses'}]},
            {'role': 'assistant', 'content': [{'toolUse': {'toolUseId': 't1', 'name': 'get', 'input': {}}}]},
            {
                'role': 'user',
                'content': [
                    {'toolResult': {'toolUseId': 't1', 'content': [{'text': 'ok'}], 'status': 'success'}},
                    {'text': 'what accounts are in this?'},
                    {
                        'document': {
                            'name': 'Document 1',
                            'format': 'csv',
                            'source': {'s3Location': {'uri': 's3://bucket/file.csv'}},
                        }
                    },
                ],
            },
        ]
    )


async def test_bedrock_llama_tool_result_isolated_from_text(bedrock_provider: BedrockProvider):
    """Llama requires a `toolResult` to be alone in its turn, so even a following text turn is split off.

    Unit test (not VCR): it pins the mapped request-payload shape, which our cassette matcher isn't
    sensitive to, so a regression could still match a recording and pass green.
    """
    model = BedrockConverseModel('us.meta.llama4-maverick-17b-instruct-v1:0', provider=bedrock_provider)
    messages: list[ModelMessage] = [
        ModelRequest(parts=[UserPromptPart(content='show me my expenses')]),
        ModelResponse(parts=[ToolCallPart(tool_name='get', args={}, tool_call_id='t1')]),
        ModelRequest(parts=[ToolReturnPart(tool_name='get', content='ok', tool_call_id='t1')]),
        ModelRequest(parts=[UserPromptPart(content='what accounts are in this?')]),
    ]
    prepared = model.prepare_messages(messages)
    _, bedrock_messages = await model._map_messages(  # pyright: ignore[reportPrivateUsage]
        prepared, ModelRequestParameters(), BedrockModelSettings()
    )

    assert bedrock_messages == snapshot(
        [
            {'role': 'user', 'content': [{'text': 'show me my expenses'}]},
            {'role': 'assistant', 'content': [{'toolUse': {'toolUseId': 't1', 'name': 'get', 'input': {}}}]},
            {
                'role': 'user',
                'content': [{'toolResult': {'toolUseId': 't1', 'content': [{'text': 'ok'}], 'status': 'success'}}],
            },
            {'role': 'assistant', 'content': [{'text': '.'}]},
            {'role': 'user', 'content': [{'text': 'what accounts are in this?'}]},
        ]
    )


@pytest.mark.vcr()
async def test_bedrock_anthropic_tool_result_followed_by_document_accepted(
    allow_model_requests: None, bedrock_provider: BedrockProvider, text_document_content: BinaryContent
):
    """Anthropic must accept a tool-result turn followed by a document turn once reshaped (#6081).

    VCR (not unit) because only a real Converse request proves the reshaped history is accepted. Uses a
    `text/plain` document, not a PDF: Anthropic accepts a PDF co-located with a `toolResult` even without
    the fix, so a PDF here would pass green whether or not the split happened. A text document reproduces
    the original `ValidationException`, so this recording genuinely exercises the fix.
    """
    model = BedrockConverseModel('us.anthropic.claude-sonnet-4-5-20250929-v1:0', provider=bedrock_provider)
    agent = Agent(model)

    @agent.tool_plain
    def get_expenses() -> str:
        return 'ok'  # pragma: no cover

    result = await agent.run(
        ['What is in this document?', text_document_content],
        message_history=[
            ModelRequest(parts=[UserPromptPart(content='show me my expenses')]),
            ModelResponse(parts=[ToolCallPart(tool_name='get_expenses', args={}, tool_call_id='t1')]),
            ModelRequest(parts=[ToolReturnPart(tool_name='get_expenses', content='ok', tool_call_id='t1')]),
        ],
    )

    assert result.output == snapshot("""\
The document is titled "Document 1.txt" and contains only the text:

**"Dummy TXT file"**

It appears to be a placeholder or test document with minimal content.\
""")


@pytest.mark.vcr()
async def test_bedrock_nova_tool_result_followed_by_document_accepted(
    allow_model_requests: None, bedrock_provider: BedrockProvider, text_document_content: BinaryContent
):
    """Nova accepts the merged `toolResult` + document turn without any split (permissive co-location)."""
    model = BedrockConverseModel('us.amazon.nova-pro-v1:0', provider=bedrock_provider)
    agent = Agent(model)

    @agent.tool_plain
    def get_expenses() -> str:
        return 'ok'  # pragma: no cover

    result = await agent.run(
        ['What is in this document?', text_document_content],
        message_history=[
            ModelRequest(parts=[UserPromptPart(content='show me my expenses')]),
            ModelResponse(parts=[ToolCallPart(tool_name='get_expenses', args={}, tool_call_id='t1')]),
            ModelRequest(parts=[ToolReturnPart(tool_name='get_expenses', content='ok', tool_call_id='t1')]),
        ],
    )

    assert result.output == snapshot("""\
<thinking> The tool 'get_expenses' has returned a success status, but the actual expenses data is not provided. The response mentions a "Dummy TXT file", which suggests that the expenses data might be in a text file. However, I do not have direct access to file contents or the ability to read files. I need to inform the user that I cannot retrieve the expenses data without further information or tools. </thinking>

I'm sorry, but I can't directly access or read the contents of files. The tool 'get_expenses' has indicated a success status, but it did not provide the actual expenses data. If the expenses are stored in a "Dummy TXT file", I would need a tool that can read file contents to retrieve the data. Unfortunately, I do not have such a tool available. Please provide the expenses data directly or let me know if there's another way I can assist you.\
""")


@pytest.mark.vcr()
async def test_bedrock_llama_tool_result_followed_by_text_accepted(
    allow_model_requests: None, bedrock_provider: BedrockProvider
):
    """Llama rejects any content sharing a `toolResult` turn; the reshaped history must be accepted (#6081)."""
    model = BedrockConverseModel('us.meta.llama4-maverick-17b-instruct-v1:0', provider=bedrock_provider)
    agent = Agent(model)

    @agent.tool_plain
    def get_expenses() -> str:
        return 'ok'  # pragma: no cover

    result = await agent.run(
        'Thanks. Now just say the word DONE.',
        message_history=[
            ModelRequest(parts=[UserPromptPart(content='show me my expenses')]),
            ModelResponse(parts=[ToolCallPart(tool_name='get_expenses', args={}, tool_call_id='t1')]),
            ModelRequest(parts=[ToolReturnPart(tool_name='get_expenses', content='ok', tool_call_id='t1')]),
        ],
    )

    assert result.output == snapshot('DONE')


@pytest.mark.vcr()
async def test_bedrock_writer_tool_result_followed_by_text_accepted(
    allow_model_requests: None, bedrock_provider: BedrockProvider
):
    """Writer Palmyra rejects any content sharing a `toolResult` turn; the reshaped history must be accepted (#6081).

    VCR (not unit) because only a real Converse request proves the reshaped history is accepted: Writer
    returns a `ValidationException` ("Conversation blocks and tool result blocks cannot be provided in the
    same turn") if the `toolResult` isn't isolated into its own turn.
    """
    model = BedrockConverseModel('us.writer.palmyra-x4-v1:0', provider=bedrock_provider)
    agent = Agent(model)

    @agent.tool_plain
    def get_expenses() -> str:
        return 'ok'  # pragma: no cover

    result = await agent.run(
        'Thanks. Now just say the word DONE.',
        message_history=[
            ModelRequest(parts=[UserPromptPart(content='show me my expenses')]),
            ModelResponse(parts=[ToolCallPart(tool_name='get_expenses', args={}, tool_call_id='t1')]),
            ModelRequest(parts=[ToolReturnPart(tool_name='get_expenses', content='ok', tool_call_id='t1')]),
        ],
    )

    assert result.output == snapshot('DONE')


async def test_bedrock_writer_omits_tool_result_status(bedrock_provider: BedrockProvider):
    """Writer Palmyra rejects the `status` field on a `toolResult`, so it's omitted from both success and error results.

    Unit test (not VCR): our Bedrock cassette matcher isn't sensitive to the request body, so a `status` field
    slipping back in could still match a recording and pass green. Asserting the mapped shape pins it.
    """
    model = BedrockConverseModel('us.writer.palmyra-x4-v1:0', provider=bedrock_provider)
    history: list[ModelMessage] = [
        ModelRequest(parts=[UserPromptPart(content='call the tools')]),
        ModelResponse(
            parts=[
                ToolCallPart(tool_name='ok_tool', args={}, tool_call_id='okcall1'),
                ToolCallPart(tool_name='bad_tool', args={}, tool_call_id='badcall1'),
            ]
        ),
        ModelRequest(
            parts=[
                ToolReturnPart(tool_name='ok_tool', content='done', tool_call_id='okcall1'),
                legacy_retry_prompt_part(content='boom', tool_name='bad_tool', tool_call_id='badcall1'),
            ]
        ),
    ]
    _, bedrock_messages = await model._map_messages(  # pyright: ignore[reportPrivateUsage]
        model.prepare_messages(history), ModelRequestParameters(), BedrockModelSettings()
    )

    tool_results = [
        block['toolResult'] for message in bedrock_messages for block in message['content'] if 'toolResult' in block
    ]
    assert tool_results == snapshot(
        [
            {'toolUseId': 'okcall1', 'content': [{'text': 'done'}]},
            {
                'toolUseId': 'badcall1',
                'content': [{'text': '{"error":"boom"}'}],
            },
        ]
    )
    assert all('status' not in result for result in tool_results)


@pytest.mark.vcr()
async def test_bedrock_zai_native_output(allow_model_requests: None, bedrock_provider: BedrockProvider):
    """Z.AI GLM via Bedrock supports native structured output (`supports_json_schema_output=True`).

    `NativeOutput` exercises Bedrock's `outputConfig` path rather than the default tool-output mode, so
    the response arrives as structured output with no `final_result` output-tool call in the history.
    """
    model = BedrockConverseModel('zai.glm-4.7-flash', provider=bedrock_provider)
    agent = Agent(model=model, instructions='You are a helpful chatbot.', retries={'output': 5})

    class City(TypedDict):
        city: str
        country: str

    result = await agent.run('Where is the Eiffel Tower?', output_type=NativeOutput(City))
    assert result.output == snapshot({'city': 'Paris', 'country': 'France'})
    # Native output travels via `outputConfig`, so there is no output-tool call in the message history.
    assert not any(isinstance(part, ToolCallPart) for message in result.all_messages() for part in message.parts)


async def test_bedrock_ergo_native_output(allow_model_requests: None, bedrock_provider: BedrockProvider) -> None:
    class Answer(BaseModel):
        code: str
        count: int = Field(ge=0, le=8, multiple_of=2)
        codes: list[str] = Field(max_length=2)

    model = BedrockConverseModel('global.amazon.ergo-1.0', provider=bedrock_provider)
    agent = Agent(model, output_type=NativeOutput(Answer))
    with capture_bedrock_request_bodies(model, 'Converse') as sent_requests:
        result = await agent.run('Return code ERGO-842, count 4, and a list of codes containing only ERGO.')

    assert result.output == Answer(code='ERGO-842', count=4, codes=['ERGO'])
    [sent] = sent_requests
    text_format = sent['outputConfig']['textFormat']
    assert text_format['type'] == 'json_schema'
    assert json.loads(text_format['structure']['jsonSchema']['schema']) == snapshot(
        {
            'properties': {
                'code': {'type': 'string'},
                'count': {'maximum': 8, 'minimum': 0, 'multipleOf': 2, 'type': 'integer'},
                'codes': {'items': {'type': 'string'}, 'maxItems': 2, 'type': 'array'},
            },
            'required': ['code', 'count', 'codes'],
            'title': 'Answer',
            'type': 'object',
        }
    )


class _NestedInner(BaseModel):
    tags: list[str] = Field(json_schema_extra={'contains': {'type': 'string'}})


class _NestedOuter(BaseModel):
    inner: _NestedInner


async def test_bedrock_zai_glm_5_3_inlines_defs(allow_model_requests: None, env: TestEnv):
    """GLM-5.3 stringifies nested `$ref` arguments, so its tool and output schemas go out with `$defs` inlined.

    Strict native output still moves `contains`, which GLM rejects, into the description; the non-strict tool keeps it.
    Not a VCR test: the request is aborted at `before-send` to pin the schemas the real botocore pipeline sends, which
    cassette matching does not check. See https://github.com/pydantic/pydantic-ai/issues/12103.
    """
    env.remove('AWS_BEARER_TOKEN_BEDROCK')
    provider = BedrockProvider(
        region_name='us-east-1',
        aws_access_key_id='AKIA6666666666666666',
        aws_secret_access_key='6666666666666666666666666666666666666666',
    )
    client = cast(BedrockRuntimeClient, provider.client)
    sent: list[dict[str, Any]] = []

    class RequestCaptured(Exception):
        pass

    def capture(request: Any, **_: Any) -> None:
        sent.append(json.loads(request.body))
        raise RequestCaptured

    client.meta.events.register_last('before-send.bedrock-runtime.Converse', capture)

    agent = Agent(BedrockConverseModel('us.zai.glm-5.3', provider=provider), output_type=NativeOutput(_NestedOuter))

    @agent.tool_plain
    def save(outer: _NestedOuter) -> str:
        return 'saved'  # pragma: no cover

    try:
        with pytest.raises(RequestCaptured):
            await agent.run('Save the tags.')
    finally:
        client.close()

    [body] = sent
    assert body['toolConfig']['tools'][0]['toolSpec']['inputSchema']['json'] == snapshot(
        {
            'properties': {
                'inner': {
                    'properties': {
                        'tags': {'contains': {'type': 'string'}, 'items': {'type': 'string'}, 'type': 'array'}
                    },
                    'required': ['tags'],
                    'type': 'object',
                }
            },
            'required': ['inner'],
            'type': 'object',
        }
    )
    assert json.loads(body['outputConfig']['textFormat']['structure']['jsonSchema']['schema']) == snapshot(
        {
            'properties': {
                'inner': {
                    'properties': {
                        'tags': {
                            'items': {'type': 'string'},
                            'type': 'array',
                            'description': "contains={'type': 'string'}",
                        }
                    },
                    'required': ['tags'],
                    'type': 'object',
                    'additionalProperties': False,
                }
            },
            'required': ['inner'],
            'type': 'object',
            'additionalProperties': False,
        }
    )


async def test_bedrock_minimax_inlines_defs(allow_model_requests: None, env: TestEnv):
    """MiniMax stringifies nested `$ref` arguments, so its tool schemas go out with `$defs` inlined.

    Not a VCR test: the request is aborted at `before-send` to pin the schema the real botocore pipeline sends, which
    cassette matching does not check. See https://github.com/pydantic/pydantic-ai/issues/12077.
    """
    env.remove('AWS_BEARER_TOKEN_BEDROCK')
    provider = BedrockProvider(
        region_name='us-east-1',
        aws_access_key_id='AKIA6666666666666666',
        aws_secret_access_key='6666666666666666666666666666666666666666',
    )
    model = BedrockConverseModel('us.minimax.minimax-m2.5', provider=provider)
    bodies: list[str | bytes] = []

    class RequestCaptured(Exception):
        pass

    def capture(request: AWSPreparedRequest, **_: object) -> None:
        assert isinstance(request.body, str | bytes)
        bodies.append(request.body)
        raise RequestCaptured

    model.client.meta.events.register_last('before-send.bedrock-runtime.Converse', capture)
    agent = Agent(model)

    @agent.tool_plain
    def save(outer: _NestedOuter) -> str:
        return 'saved'  # pragma: no cover

    try:
        with pytest.raises(RequestCaptured):
            await agent.run('Save the tags.')
    finally:
        model.client.close()

    [body] = bodies
    assert json.loads(body)['toolConfig']['tools'][0]['toolSpec']['inputSchema']['json'] == snapshot(
        {
            'properties': {
                'inner': {
                    'properties': {
                        'tags': {'contains': {'type': 'string'}, 'items': {'type': 'string'}, 'type': 'array'}
                    },
                    'required': ['tags'],
                    'type': 'object',
                }
            },
            'required': ['inner'],
            'type': 'object',
        }
    )


class _RecursiveNode(BaseModel):
    n: int
    next: _RecursiveNode | None = None


# The tool never runs: each test stops at the model's request or its tool call.
def _save_tree(root: _RecursiveNode) -> str:
    return 'saved'  # pragma: no cover


# The tool never runs, like `_save_tree`.
def _save_labelled_tree(root: _RecursiveNode, label: str) -> str:
    return 'saved'  # pragma: no cover


# The tool never runs, like `_save_tree`.
def _save_two_trees(a: _RecursiveNode, b: _RecursiveNode) -> str:
    return 'saved'  # pragma: no cover


@pytest.mark.parametrize('strict', [True, False])
@pytest.mark.parametrize(
    'tool_function',
    [
        pytest.param(_save_two_trees, id='definition-reused'),
        pytest.param(_save_tree, id='root-referred-to'),
        pytest.param(_save_labelled_tree, id='root-not-referred-to'),
    ],
)
async def test_bedrock_minimax_recursive_tool_schema_has_root_type(
    allow_model_requests: None, env: TestEnv, tool_function: Callable[..., str], strict: bool
):
    """A recursive parameter model leaves `$defs` in the inlined schema, whose top level must still be the object.

    No top-level property may be a `$ref`, which MiniMax fills with a JSON string.

    Not a VCR test: the request is aborted at `before-send` to pin the schema the real botocore pipeline sends, which
    cassette matching does not check. See https://github.com/pydantic/pydantic-ai/issues/21043 and
    https://github.com/pydantic/pydantic-ai/issues/21070.
    """
    env.remove('AWS_BEARER_TOKEN_BEDROCK')
    provider = BedrockProvider(
        region_name='us-east-1',
        aws_access_key_id='AKIA6666666666666666',
        aws_secret_access_key='6666666666666666666666666666666666666666',
    )
    model = BedrockConverseModel('minimax.minimax-m2', provider=provider)
    bodies: list[str | bytes] = []

    class RequestCaptured(Exception):
        pass

    def capture(request: AWSPreparedRequest, **_: object) -> None:
        assert isinstance(request.body, str | bytes)
        bodies.append(request.body)
        raise RequestCaptured

    model.client.meta.events.register_last('before-send.bedrock-runtime.Converse', capture)
    agent = Agent(model, tools=[Tool(tool_function, strict=strict)])

    try:
        with pytest.raises(RequestCaptured):
            await agent.run('Save the tree.')
    finally:
        model.client.close()

    [body] = bodies
    schema = json.loads(body)['toolConfig']['tools'][0]['toolSpec']['inputSchema']['json']

    closed = {'additionalProperties': False} if strict else {}
    ref = {'anyOf': [{'$ref': '#/$defs/_RecursiveNode'}, {'type': 'null'}], 'default': None}
    node = {'properties': {'n': {'type': 'integer'}, 'next': ref}, 'required': ['n'], 'type': 'object', **closed}
    if tool_function is _save_tree:
        expanded = {'anyOf': [node, {'type': 'null'}], 'default': None}
        expected = {
            **node,
            'properties': {'n': {'type': 'integer'}, 'next': expanded},
            '$defs': {'_RecursiveNode': node},
        }
    elif tool_function is _save_two_trees:
        expected = {
            'properties': {'a': node, 'b': node},
            'required': ['a', 'b'],
            'type': 'object',
            'additionalProperties': False,
            '$defs': {'_RecursiveNode': node},
        }
    else:
        expected = {
            'properties': {'root': node, 'label': {'type': 'string'}},
            'required': ['root', 'label'],
            'type': 'object',
            # Pydantic AI closes a tool's parameters object whether or not the tool is strict.
            'additionalProperties': False,
            '$defs': {'_RecursiveNode': node},
        }
    assert schema == expected


def _minimax_tool_schema(json_schema: dict[str, object]) -> dict[str, object]:
    profile = BedrockProvider.model_profile('minimax.minimax-m2')
    assert profile is not None
    transformer = profile.get('json_schema_transformer')
    assert transformer is not None
    return transformer(json_schema).walk()


def test_bedrock_minimax_writes_out_top_level_refs():
    """A top-level `$ref` is written out with its sibling keywords, unless its definition isn't an object.

    A `$ref` that isn't into `$defs`, even an empty one beside a definition with an empty name, stays as written.
    A `null` where `properties` or a union would be stays too.
    The first use of `Text` is inlined by the shared walk itself, before the top-level refs are looked at.

    Not a VCR test: these are schema shapes, which cassette matching would not check.
    """
    node = {'type': 'object', 'properties': {'next': {'$ref': '#/$defs/Node'}}}
    text = {'anyOf': [{'type': 'string'}, {'type': 'array', 'items': {'$ref': '#/$defs/Text'}}]}
    unnamed = {'type': 'object', 'properties': {'next': {'$ref': '#/$defs/'}}}
    schema = _minimax_tool_schema(
        {
            'type': 'object',
            'properties': {
                'first': {'$ref': '#/$defs/Node'},
                'described': {'$ref': '#/$defs/Node', 'description': 'Another node'},
                'choice': {'oneOf': [{'$ref': '#/$defs/Node'}, False, {'type': 'null'}]},
                'first_text': {'$ref': '#/$defs/Text'},
                'second_text': {'$ref': '#/$defs/Text'},
                'anything': True,
                'empty': {'$ref': ''},
                'unnamed': {'$ref': '#/$defs/'},
                'null_one_of': {'type': 'string', 'oneOf': None},
                'null_any_of': {'type': 'string', 'anyOf': None},
            },
            '$defs': {'Node': node, 'Text': text, '': unnamed},
        }
    )

    assert schema['properties'] == snapshot(
        {
            'first': {'type': 'object', 'properties': {'next': {'$ref': '#/$defs/Node'}}},
            'described': {
                'type': 'object',
                'properties': {'next': {'$ref': '#/$defs/Node'}},
                'description': 'Another node',
            },
            'choice': {
                'oneOf': [{'type': 'object', 'properties': {'next': {'$ref': '#/$defs/Node'}}}, False, {'type': 'null'}]
            },
            'first_text': {'anyOf': [{'type': 'string'}, {'type': 'array', 'items': {'$ref': '#/$defs/Text'}}]},
            'second_text': {'$ref': '#/$defs/Text'},
            'anything': True,
            'empty': {'$ref': ''},
            'unnamed': {'type': 'object', 'properties': {'next': {'$ref': '#/$defs/'}}},
            'null_one_of': {'type': 'string', 'oneOf': None},
            'null_any_of': {'type': 'string', 'anyOf': None},
        }
    )
    assert _minimax_tool_schema({'type': 'object', 'properties': None}) == snapshot(
        {'type': 'object', 'properties': None}
    )


def test_bedrock_minimax_keeps_top_level_ref_past_inlining_limit(monkeypatch: pytest.MonkeyPatch):
    """A copy that would pass the inlining size limit is not made or tried again, and nothing is raised.

    Not a VCR test: the limit is lowered so that a small schema reaches it.
    """
    monkeypatch.setattr('pydantic_ai._json_schema.MAX_INLINED_SCHEMA_VALUES', 40)

    too_large = 0
    add_copy = InlinedValues.add_copy

    def count_too_large(inlined: InlinedValues, definition: JsonValue) -> None:
        nonlocal too_large
        try:
            add_copy(inlined, definition)
        except InlinedSchemaTooLargeError:
            too_large += 1
            raise

    monkeypatch.setattr(InlinedValues, 'add_copy', count_too_large)
    json_schema = Tool(_save_two_trees).function_schema.json_schema
    ref = json_schema['properties']['b']
    json_schema['properties'] |= {'c': ref, 'd': {'anyOf': [ref, {'type': 'null'}]}}

    schema = _minimax_tool_schema(json_schema)

    assert too_large == 1
    assert schema['$defs'] == snapshot(
        {
            '_RecursiveNode': {
                'properties': {
                    'n': {'type': 'integer'},
                    'next': {'default': None, 'anyOf': [{'$ref': '#/$defs/_RecursiveNode'}, {'type': 'null'}]},
                },
                'required': ['n'],
                'type': 'object',
            }
        }
    )
    assert schema['properties'] == snapshot(
        {
            'a': {
                'properties': {
                    'n': {'type': 'integer'},
                    'next': {'default': None, 'anyOf': [{'$ref': '#/$defs/_RecursiveNode'}, {'type': 'null'}]},
                },
                'required': ['n'],
                'type': 'object',
            },
            'b': {'$ref': '#/$defs/_RecursiveNode'},
            'c': {'$ref': '#/$defs/_RecursiveNode'},
            'd': {'anyOf': [{'$ref': '#/$defs/_RecursiveNode'}, {'type': 'null'}]},
        }
    )


def test_bedrock_minimax_recursive_output_schema_keeps_root_ref():
    """Bedrock accepts a recursive output schema with a root `$ref`, so only tool schemas are rewritten.

    Not a VCR test: cassette matching would not catch a change to the schema sent.
    """
    provider = BedrockProvider(
        region_name='us-east-1',
        aws_access_key_id='AKIA6666666666666666',
        aws_secret_access_key='6666666666666666666666666666666666666666',
    )
    model = BedrockConverseModel('minimax.minimax-m2', provider=provider)

    try:
        params = model.customize_request_parameters(
            ModelRequestParameters(
                output_mode='native',
                output_object=OutputObjectDefinition(json_schema=_RecursiveNode.model_json_schema()),
            )
        )

        assert params.output_object is not None
        assert params.output_object.json_schema.keys() == {'$defs', '$ref'}
    finally:
        provider.client.close()


@pytest.fixture
def single_attempt_bedrock_provider(env: TestEnv) -> Iterator[BedrockProvider]:
    """A provider with its own client and botocore's retries off, so recording a test sends one request.

    The session-scoped `bedrock_provider` can't be used: an earlier test may already have built its client.
    """
    env.set('AWS_MAX_ATTEMPTS', '1')
    env.remove('AWS_BEARER_TOKEN_BEDROCK')
    # The dummy keys are for playback; recording reads the real ones from the environment.
    provider = BedrockProvider(
        region_name='us-east-1',
        aws_access_key_id=os.getenv('AWS_ACCESS_KEY_ID', 'AKIA6666666666666666'),
        aws_secret_access_key=os.getenv('AWS_SECRET_ACCESS_KEY', '6666666666666666666666666666666666666666'),
        aws_session_token=os.getenv('AWS_SESSION_TOKEN'),
    )
    yield provider
    provider.client.close()


@pytest.mark.vcr()
@pytest.mark.parametrize(
    'tool_function,prompt,expected_args',
    [
        pytest.param(
            _save_tree,
            "Call the tool to save a tree: root n is 1, its next node has n 2, and that node's next node has n 3.",
            snapshot({'n': 1, 'next': {'n': 2, 'next': {'n': 3}}}),
            id='root-referred-to',
        ),
        pytest.param(
            _save_labelled_tree,
            'Call the tool to save a tree labelled "a": root n is 1, its next node has n 2, '
            "and that node's next node has n 3.",
            snapshot({'root': {'n': 1, 'next': {'n': 2, 'next': {'n': 3, 'next': None}}}, 'label': 'a'}),
            id='root-not-referred-to',
        ),
    ],
)
async def test_bedrock_minimax_recursive_tool_call(
    allow_model_requests: None,
    single_attempt_bedrock_provider: BedrockProvider,
    tool_function: Callable[..., str],
    prompt: str,
    expected_args: dict[str, object],
):
    """Records Bedrock's answer to a strict recursive tool and the arguments MiniMax fills the nested nodes with.

    See https://github.com/pydantic/pydantic-ai/issues/21043 and https://github.com/pydantic/pydantic-ai/issues/21070.
    """
    model = BedrockConverseModel('minimax.minimax-m2', provider=single_attempt_bedrock_provider)

    response = await model_request(
        model,
        [ModelRequest.user_text_prompt(prompt)],
        model_request_parameters=ModelRequestParameters(function_tools=[Tool(tool_function, strict=True).tool_def]),
    )

    [tool_call] = [part for part in response.parts if isinstance(part, ToolCallPart)]
    assert tool_call.args_as_dict() == expected_args


@pytest.mark.vcr()
async def test_bedrock_minimax_recursive_tool_call_non_strict(
    allow_model_requests: None, single_attempt_bedrock_provider: BedrockProvider
):
    """Without `strict` too, MiniMax fills a node written out at a top-level property with an object.

    See https://github.com/pydantic/pydantic-ai/issues/21070.
    """
    model = BedrockConverseModel('minimax.minimax-m2', provider=single_attempt_bedrock_provider)
    prompt = "Call the tool to save a tree: root n is 1, its next node has n 2, and that node's next node has n 3."

    response = await model_request(
        model,
        [ModelRequest.user_text_prompt(prompt)],
        model_request_parameters=ModelRequestParameters(function_tools=[Tool(_save_tree).tool_def]),
    )

    [tool_call] = [part for part in response.parts if isinstance(part, ToolCallPart)]
    assert tool_call.args_as_dict() == snapshot({'n': 1, 'next': {'n': 2, 'next': {'n': 3, 'next': None}}})


@pytest.mark.vcr()
async def test_bedrock_moonshotai_tool_call(allow_model_requests: None, bedrock_provider: BedrockProvider):
    """Moonshot AI Kimi via Bedrock supports tool calls (registered under the `moonshot.` prefix here)."""
    model = BedrockConverseModel('moonshot.kimi-k2-thinking', provider=bedrock_provider)
    agent = Agent(model=model, instructions='You are a helpful chatbot. Use tools when helpful.')

    @agent.tool_plain
    async def get_temperature(city: str) -> str:
        """Get the current temperature in a city."""
        return '30°C'

    result = await agent.run('What is the temperature in London? Use the tool.')
    assert '30' in result.output
    assert any(isinstance(part, ToolCallPart) for message in result.all_messages() for part in message.parts)


def _tool_return_image_history(count: int = 1) -> list[ModelMessage]:
    """A completed tool-use turn whose result(s) carry an image the model can't place in a `toolResult`.

    Mistral (pixtral) rejects an image inside a `toolResult` and also rejects anything sharing the
    `toolResult`'s turn, so the image ends up as sibling media that must be deferred to a later turn.
    """
    image = ImageUrl(url='s3://bucket/photo.jpg', media_type='image/jpeg')
    calls = [ToolCallPart(tool_name='get_photo', args={}, tool_call_id=f'getphoto{i}') for i in range(1, count + 1)]
    returns = [
        ToolReturnPart(tool_name='get_photo', content=['Here it is:', image], tool_call_id=f'getphoto{i}')
        for i in range(1, count + 1)
    ]
    return [
        ModelRequest(parts=[UserPromptPart(content='show me the photo')]),
        ModelResponse(parts=calls),
        ModelRequest(parts=returns),
    ]


async def test_bedrock_mistral_tool_return_image_deferred_to_separate_turn(bedrock_provider: BedrockProvider):
    """Mistral can't place tool-return image media in or beside its `toolResult`, so it's deferred to its own turn.

    Unit test (not VCR): our Bedrock cassette matcher isn't sensitive to the request body, so a regression
    in this reshaping could still match a recording and pass green. Asserting the mapped sequence pins it.
    """
    model = BedrockConverseModel('us.mistral.pixtral-large-2502-v1:0', provider=bedrock_provider)
    _, bedrock_messages = await model._map_messages(  # pyright: ignore[reportPrivateUsage]
        model.prepare_messages(_tool_return_image_history()), ModelRequestParameters(), BedrockModelSettings()
    )

    # The `toolResult` stays alone in its turn; the image is deferred behind a synthetic assistant turn.
    assert bedrock_messages == snapshot(
        [
            {'role': 'user', 'content': [{'text': 'show me the photo'}]},
            {
                'role': 'assistant',
                'content': [{'toolUse': {'toolUseId': 'getphoto1', 'name': 'get_photo', 'input': {}}}],
            },
            {
                'role': 'user',
                'content': [
                    {
                        'toolResult': {
                            'toolUseId': 'getphoto1',
                            'content': [{'text': 'Here it is:'}, {'text': 'See file d003ad.'}],
                            'status': 'success',
                        }
                    }
                ],
            },
            {'role': 'assistant', 'content': [{'text': '.'}]},
            {
                'role': 'user',
                'content': [
                    {'text': '<pyai:tool_result tool_name="get_photo" tool_call_id="getphoto1" file_id="d003ad">'},
                    {'image': {'format': 'jpeg', 'source': {'s3Location': {'uri': 's3://bucket/photo.jpg'}}}},
                    {'text': '</pyai:tool_result>'},
                ],
            },
        ]
    )


async def test_bedrock_mistral_two_tool_returns_images_grouped_then_deferred(bedrock_provider: BedrockProvider):
    """With two image-carrying tool returns, Mistral needs both `toolResult`s grouped and the media deferred after.

    Mistral requires every `toolResult` for a tool-use turn to sit together in the message immediately
    following it; splitting them (e.g. interleaving each result with its media) is rejected. So the two
    results stay grouped and both images are deferred to a single following user turn.

    Unit test (not VCR): our Bedrock cassette matcher isn't sensitive to the request body, so a regression
    in this reshaping could still match a recording and pass green. Asserting the mapped sequence pins it.
    """
    model = BedrockConverseModel('us.mistral.pixtral-large-2502-v1:0', provider=bedrock_provider)
    _, bedrock_messages = await model._map_messages(  # pyright: ignore[reportPrivateUsage]
        model.prepare_messages(_tool_return_image_history(count=2)), ModelRequestParameters(), BedrockModelSettings()
    )

    assert bedrock_messages == snapshot(
        [
            {'role': 'user', 'content': [{'text': 'show me the photo'}]},
            {
                'role': 'assistant',
                'content': [
                    {'toolUse': {'toolUseId': 'getphoto1', 'name': 'get_photo', 'input': {}}},
                    {'toolUse': {'toolUseId': 'getphoto2', 'name': 'get_photo', 'input': {}}},
                ],
            },
            {
                'role': 'user',
                'content': [
                    {
                        'toolResult': {
                            'toolUseId': 'getphoto1',
                            'content': [{'text': 'Here it is:'}, {'text': 'See file d003ad.'}],
                            'status': 'success',
                        }
                    },
                    {
                        'toolResult': {
                            'toolUseId': 'getphoto2',
                            'content': [{'text': 'Here it is:'}, {'text': 'See file d003ad.'}],
                            'status': 'success',
                        }
                    },
                ],
            },
            {'role': 'assistant', 'content': [{'text': '.'}]},
            {
                'role': 'user',
                'content': [
                    {'text': '<pyai:tool_result tool_name="get_photo" tool_call_id="getphoto1" file_id="d003ad">'},
                    {'image': {'format': 'jpeg', 'source': {'s3Location': {'uri': 's3://bucket/photo.jpg'}}}},
                    {'text': '</pyai:tool_result>'},
                    {'text': '<pyai:tool_result tool_name="get_photo" tool_call_id="getphoto2" file_id="d003ad">'},
                    {'image': {'format': 'jpeg', 'source': {'s3Location': {'uri': 's3://bucket/photo.jpg'}}}},
                    {'text': '</pyai:tool_result>'},
                ],
            },
        ]
    )


async def test_bedrock_nova_tool_return_media_stays_colocated(bedrock_provider: BedrockProvider):
    """Nova allows media beside a `toolResult`, so tool-return media stays co-located in the same turn (unchanged).

    Guards against over-applying the deferral to permissive models: Nova doesn't accept a document inside
    a `toolResult`, so it becomes sibling media, but since Nova has no co-location constraint the media
    must remain in the `toolResult`'s own turn exactly as before.

    Unit test (not VCR): our Bedrock cassette matcher isn't sensitive to the request body, so a regression
    could still match a recording and pass green. Asserting the mapped sequence pins it.
    """
    model = BedrockConverseModel('us.amazon.nova-pro-v1:0', provider=bedrock_provider)
    document = DocumentUrl(url='s3://bucket/report.csv', media_type='text/csv')
    history: list[ModelMessage] = [
        ModelRequest(parts=[UserPromptPart(content='show me the report')]),
        ModelResponse(parts=[ToolCallPart(tool_name='get_report', args={}, tool_call_id='t1')]),
        ModelRequest(
            parts=[ToolReturnPart(tool_name='get_report', content=['Here it is:', document], tool_call_id='t1')]
        ),
    ]
    _, bedrock_messages = await model._map_messages(  # pyright: ignore[reportPrivateUsage]
        model.prepare_messages(history), ModelRequestParameters(), BedrockModelSettings()
    )

    # The document sibling stays in the same user turn as the `toolResult`; no deferral, no synthetic turn.
    assert bedrock_messages == snapshot(
        [
            {'role': 'user', 'content': [{'text': 'show me the report'}]},
            {'role': 'assistant', 'content': [{'toolUse': {'toolUseId': 't1', 'name': 'get_report', 'input': {}}}]},
            {
                'role': 'user',
                'content': [
                    {
                        'toolResult': {
                            'toolUseId': 't1',
                            'content': [{'text': 'Here it is:'}, {'text': 'See file 49d492.'}],
                            'status': 'success',
                        }
                    },
                    {'text': '<pyai:tool_result tool_name="get_report" tool_call_id="t1" file_id="49d492">'},
                    {
                        'document': {
                            'name': 'Document 1',
                            'format': 'csv',
                            'source': {'s3Location': {'uri': 's3://bucket/report.csv'}},
                        }
                    },
                    {'text': '</pyai:tool_result>'},
                ],
            },
        ]
    )


@pytest.mark.vcr()
async def test_bedrock_mistral_tool_return_image_accepted(
    allow_model_requests: None, bedrock_provider: BedrockProvider, image_content: BinaryContent
):
    """Mistral must accept a tool-return image once it's deferred to its own turn behind a synthetic assistant turn.

    VCR (not unit) because only a real Converse request proves the reshaped history is accepted end-to-end.
    """
    model = BedrockConverseModel('us.mistral.pixtral-large-2502-v1:0', provider=bedrock_provider)
    agent = Agent(model)

    @agent.tool_plain
    def get_photo() -> BinaryContent:
        return image_content  # pragma: no cover

    result = await agent.run(
        'What fruit is in the photo? Answer with one word.',
        message_history=[
            ModelRequest(parts=[UserPromptPart(content='show me the photo')]),
            ModelResponse(parts=[ToolCallPart(tool_name='get_photo', args={}, tool_call_id='getphoto1')]),
            ModelRequest(
                parts=[
                    ToolReturnPart(
                        tool_name='get_photo', content=['Here it is:', image_content], tool_call_id='getphoto1'
                    )
                ]
            ),
        ],
    )

    assert result.output == snapshot('Kiwi')


@pytest.mark.vcr()
async def test_bedrock_mistral_two_tool_returns_images_accepted(
    allow_model_requests: None, bedrock_provider: BedrockProvider, image_content: BinaryContent
):
    """Mistral must accept two grouped image-carrying tool returns with both images deferred to one following turn.

    VCR (not unit) because only a real Converse request proves the reshaped multi-result history is accepted.
    """
    model = BedrockConverseModel('us.mistral.pixtral-large-2502-v1:0', provider=bedrock_provider)
    agent = Agent(model)

    @agent.tool_plain
    def get_photo() -> BinaryContent:
        return image_content  # pragma: no cover

    result = await agent.run(
        'What fruit is in the photos? Answer with one word.',
        message_history=[
            ModelRequest(parts=[UserPromptPart(content='show me the photos')]),
            ModelResponse(
                parts=[
                    ToolCallPart(tool_name='get_photo', args={}, tool_call_id='getphoto1'),
                    ToolCallPart(tool_name='get_photo', args={}, tool_call_id='getphoto2'),
                ]
            ),
            ModelRequest(
                parts=[
                    ToolReturnPart(
                        tool_name='get_photo', content=['Here it is:', image_content], tool_call_id='getphoto1'
                    ),
                    ToolReturnPart(
                        tool_name='get_photo', content=['Here it is:', image_content], tool_call_id='getphoto2'
                    ),
                ]
            ),
        ],
    )

    assert result.output == snapshot('Kiwi')


async def test_bedrock_leading_assistant_message_not_prepended_for_anthropic(bedrock_provider: BedrockProvider):
    """Anthropic on Bedrock accepts a leading assistant turn, so history starting with a `ModelResponse` is left untouched.

    This is a unit test because it asserts the shape of the mapped Converse payload: our Bedrock
    cassette matcher isn't sensitive to the request body, so a VCR test would stay green whether or
    not the synthetic user turn is prepended. Asserting the mapped messages directly is what pins it.
    """
    model = BedrockConverseModel('us.anthropic.claude-sonnet-4-5-20250929-v1:0', provider=bedrock_provider)

    messages: list[ModelMessage] = [
        ModelResponse(parts=[TextPart(content='hello')]),
        ModelRequest(parts=[UserPromptPart(content='say goodbye')]),
    ]
    _, bedrock_messages = await model._map_messages(  # pyright: ignore[reportPrivateUsage]
        model.prepare_messages(messages), ModelRequestParameters(), BedrockModelSettings()
    )
    assert bedrock_messages == snapshot(
        [
            {'role': 'assistant', 'content': [{'text': 'hello'}]},
            {'role': 'user', 'content': [{'text': 'say goodbye'}]},
        ]
    )


async def test_bedrock_leading_assistant_message_prepended_for_nova(bedrock_provider: BedrockProvider):
    """Nova on Bedrock rejects a leading assistant turn, so a synthetic user turn is prepended.

    This is a unit test for the same reason as `test_bedrock_leading_assistant_message_not_prepended_for_anthropic`:
    the mapped payload shape is what distinguishes the two families, and the cassette matcher wouldn't catch it.
    """
    model = BedrockConverseModel('us.amazon.nova-micro-v1:0', provider=bedrock_provider)

    messages: list[ModelMessage] = [
        ModelResponse(parts=[TextPart(content='hello')]),
        ModelRequest(parts=[UserPromptPart(content='say goodbye')]),
    ]
    _, bedrock_messages = await model._map_messages(  # pyright: ignore[reportPrivateUsage]
        model.prepare_messages(messages), ModelRequestParameters(), BedrockModelSettings()
    )
    assert bedrock_messages == snapshot(
        [
            {'role': 'user', 'content': [{'text': '.'}]},
            {'role': 'assistant', 'content': [{'text': 'hello'}]},
            {'role': 'user', 'content': [{'text': 'say goodbye'}]},
        ]
    )


@pytest.mark.parametrize('model_name', ['mistral.mistral-large-3-675b-instruct', 'mistral.ministral-3-8b-instruct'])
@pytest.mark.vcr(additional_matchers=['body'])
async def test_bedrock_mistral_3_leading_assistant_and_tool_result_with_text_and_image(
    allow_model_requests: None,
    bedrock_provider: BedrockProvider,
    vcr: Cassette,
    image_content: BinaryContent,
    model_name: str,
):
    """Mistral Large 3 and Ministral 3 accept a leading assistant turn, and text and an image next to a `toolResult`.

    So the history is sent without a synthetic leading user turn, and the tool result and the next prompt share one
    user turn instead of being split by a synthetic assistant turn. Pixtral Large still needs both.
    """
    agent = Agent(BedrockConverseModel(model_name, provider=bedrock_provider))

    @agent.tool_plain
    def get_weather(city: str) -> str:
        return '18C and sunny'  # pragma: no cover

    result = await agent.run(
        ['Should I bring a jacket, and what fruit is in this image? Answer in one sentence.', image_content],
        message_history=[
            ModelResponse(parts=[TextPart(content='Hi! I can look up the weather for you.')]),
            ModelRequest(parts=[UserPromptPart(content='What is the weather in Paris?')]),
            ModelResponse(
                parts=[ToolCallPart(tool_name='get_weather', args={'city': 'Paris'}, tool_call_id='weather01')]
            ),
            ModelRequest(
                parts=[ToolReturnPart(tool_name='get_weather', content='18C and sunny', tool_call_id='weather01')]
            ),
        ],
    )

    assert single_request_body(vcr)['messages'] == snapshot(
        [
            {'role': 'assistant', 'content': [{'text': 'Hi! I can look up the weather for you.'}]},
            {'role': 'user', 'content': [{'text': 'What is the weather in Paris?'}]},
            {
                'role': 'assistant',
                'content': [{'toolUse': {'toolUseId': 'weather01', 'name': 'get_weather', 'input': {'city': 'Paris'}}}],
            },
            {
                'role': 'user',
                'content': [
                    {
                        'toolResult': {
                            'toolUseId': 'weather01',
                            'content': [{'text': '18C and sunny'}],
                            'status': 'success',
                        }
                    },
                    {'text': 'Should I bring a jacket, and what fruit is in this image? Answer in one sentence.'},
                    {'image': {'format': 'jpeg', 'source': {'bytes': IsStr()}}},
                ],
            },
        ]
    )
    expected_outputs = {
        'mistral.mistral-large-3-675b-instruct': snapshot(
            "You don't necessarily need a jacket in Paris right now as it's **18°C and sunny**, and the fruit in the image is a kiwi."
        ),
        'mistral.ministral-3-8b-instruct': snapshot(
            "No, you don't need a jacket since it's sunny at **18°C in Paris**, and the fruit in the image is a **kiwi**."
        ),
    }
    assert result.output == expected_outputs[model_name]


async def test_bedrock_empty_history_prepended_for_anthropic(bedrock_provider: BedrockProvider):
    """Even Anthropic needs a synthetic user turn when there are no messages, since Converse requires at least one.

    This is a unit test because the empty-conversation case (system prompt/instructions only) can't be
    distinguished from a normal run through the cassette matcher; asserting the mapped payload pins that
    the synthetic turn is still inserted regardless of `bedrock_supports_leading_assistant_message`.
    """
    model = BedrockConverseModel('us.anthropic.claude-sonnet-4-5-20250929-v1:0', provider=bedrock_provider)

    messages: list[ModelMessage] = [ModelRequest(parts=[SystemPromptPart(content='Generate a short greeting.')])]
    system_prompt, bedrock_messages = await model._map_messages(  # pyright: ignore[reportPrivateUsage]
        model.prepare_messages(messages), ModelRequestParameters(), BedrockModelSettings()
    )
    assert system_prompt == [{'text': 'Generate a short greeting.'}]
    assert bedrock_messages == snapshot([{'role': 'user', 'content': [{'text': '.'}]}])


async def test_bedrock_specific_tool_choice_with_adaptive_thinking_runs(
    allow_model_requests: None, bedrock_provider: BedrockProvider
) -> None:
    """A supported model sends a specific tool choice with an explicit adaptive-thinking field."""
    model = BedrockConverseModel('us.anthropic.claude-sonnet-4-6', provider=bedrock_provider)
    settings = BedrockModelSettings(
        tool_choice=['get_weather'],
        bedrock_additional_model_requests_fields={'thinking': {'type': 'adaptive'}},
    )
    params = ModelRequestParameters(
        function_tools=[
            ToolDefinition(
                name='get_weather',
                parameters_json_schema={
                    'type': 'object',
                    'properties': {'city': {'type': 'string'}},
                    'required': ['city'],
                },
            ),
            ToolDefinition(name='get_time', parameters_json_schema={'type': 'object'}),
        ],
        allow_text_output=True,
    )

    with capture_bedrock_request_bodies(model) as sent_requests:
        response = await model.request(
            [ModelRequest.user_text_prompt('What is the weather in Paris?')], settings, params
        )

    assert len(sent_requests) == 1
    assert sent_requests[0]['additionalModelRequestFields']['thinking'] == {'type': 'adaptive'}
    assert sent_requests[0]['toolConfig']['toolChoice'] == {'tool': {'name': 'get_weather'}}
    [part] = response.parts
    assert isinstance(part, ToolCallPart)
    assert (part.tool_name, part.args_as_dict()) == ('get_weather', {'city': 'Paris'})


@pytest.mark.parametrize('model_name', ['anthropic.claude-fable-5-1', 'anthropic.claude-mythos-5-1'])
async def test_bedrock_anthropic_model_without_tool_forcing_uses_auto(
    allow_model_requests: None, bedrock_provider: BedrockProvider, mocker: MockerFixture, model_name: str
) -> None:
    """Pin the fallback payload locally: these restricted-access models cannot be recorded here."""
    model = BedrockConverseModel(model_name, provider=bedrock_provider)
    stream_bedrock_converse_mock(mocker, model.client)
    converse = mocker.patch.object(
        model.client,
        'converse',
        return_value={
            'output': {
                'message': {
                    'role': 'assistant',
                    'content': [
                        {'toolUse': {'toolUseId': 'tool_1', 'name': 'final_result', 'input': {'response': 42}}}
                    ],
                }
            },
            'stopReason': 'tool_use',
            'usage': {'inputTokens': 12, 'outputTokens': 8, 'totalTokens': 20},
        },
    )
    agent = Agent(model, output_type=ToolOutput(int))

    result = await agent.run('What is 6 * 7?')

    assert result.output == 42
    assert converse.call_args.kwargs['toolConfig']['toolChoice'] == {'auto': {}}


@pytest.mark.parametrize(
    'model_name,model_settings',
    [
        pytest.param(
            'anthropic.claude-sonnet-4-6',
            {'bedrock_additional_model_requests_fields': {'thinking': {'type': 'enabled', 'budget_tokens': 1024}}},
            id='manual-extended-thinking',
        ),
        pytest.param(
            'anthropic.claude-sonnet-4-6',
            {
                'thinking': True,
                'bedrock_additional_model_requests_fields': {'thinking': {'type': 'enabled', 'budget_tokens': 1024}},
            },
            id='explicit-enabled-overrides-unified-adaptive',
        ),
        pytest.param('anthropic.claude-fable-5-1', {'thinking': True}, id='adaptive-model-without-tool-forcing'),
        pytest.param('anthropic.claude-sonnet-4-6', {'thinking': True}, id='adaptive-thinking'),
    ],
)
async def test_bedrock_agent_output_tool_with_thinking_is_unforced(
    allow_model_requests: None,
    bedrock_provider: BedrockProvider,
    mocker: MockerFixture,
    model_name: str,
    model_settings: ModelSettings,
) -> None:
    """An explicit `ToolOutput` offers the output tool without forcing it when the request thinks.

    Extended thinking and models that can't force reject a forced `toolChoice`; adaptive thinking accepts it
    but answers without thinking. Mocked because extended thinking on these models and restricted-access models
    can't all be recorded here.
    """
    model = BedrockConverseModel(model_name, provider=bedrock_provider)
    stream_bedrock_converse_mock(mocker, model.client)
    converse = mocker.patch.object(
        model.client,
        'converse',
        return_value={
            'output': {
                'message': {
                    'role': 'assistant',
                    'content': [
                        {'toolUse': {'toolUseId': 'tool_1', 'name': 'final_result', 'input': {'response': 42}}}
                    ],
                }
            },
            'stopReason': 'tool_use',
            'usage': {'inputTokens': 12, 'outputTokens': 8, 'totalTokens': 20},
        },
    )
    agent = Agent(model, output_type=ToolOutput(int))

    result = await agent.run('What is 6 * 7?', model_settings=model_settings)

    assert result.output == 42
    assert converse.call_args.kwargs['toolConfig']['toolChoice'] == {'auto': {}}


@pytest.mark.parametrize(
    ('model_name', 'expected_fields', 'expected_tool_choice'),
    [
        # Opus 5 thinks by default but can turn it off, and then the output tool is forced as usual.
        pytest.param('us.anthropic.claude-opus-5', {'thinking': {'type': 'disabled'}}, {'any': {}}, id='opus-5'),
        # Sonnet 5.5 turns thinking off with `between_tools`, but rejects a forced choice.
        pytest.param(
            'global.anthropic.claude-sonnet-5-5', {'thinking': {'type': 'between_tools'}}, {'auto': {}}, id='sonnet-5-5'
        ),
        # Fable 5 and Opus 5.5 can't turn thinking off, so `thinking=False` thinks at the lowest effort and forcing
        # gives way.
        pytest.param(
            'us.anthropic.claude-fable-5',
            {'thinking': {'type': 'adaptive'}, 'output_config': {'effort': 'low'}},
            {'auto': {}},
            id='fable-5',
        ),
        pytest.param(
            'us.anthropic.claude-opus-5-5',
            {'thinking': {'type': 'adaptive'}, 'output_config': {'effort': 'low'}},
            {'auto': {}},
            id='opus-5-5',
        ),
    ],
)
async def test_bedrock_thinking_false_on_models_that_think_by_default(
    allow_model_requests: None,
    bedrock_provider: BedrockProvider,
    mocker: MockerFixture,
    model_name: str,
    expected_fields: dict[str, Any] | None,
    expected_tool_choice: dict[str, Any],
) -> None:
    """`thinking=False` turns thinking off where omitting `thinking` would leave it on, or asks for the least thinking
    where it can't be turned off. Mocked because the payload is the claim, and restricted-access models can't all be
    recorded here; `test_bedrock_claude_thinking_false` records Opus 5.5 and Sonnet 5.5."""
    model = BedrockConverseModel(model_name, provider=bedrock_provider)
    stream_bedrock_converse_mock(mocker, model.client)
    converse = mocker.patch.object(
        model.client,
        'converse',
        return_value={
            'output': {
                'message': {
                    'role': 'assistant',
                    'content': [
                        {'toolUse': {'toolUseId': 'tool_1', 'name': 'final_result', 'input': {'response': 42}}}
                    ],
                }
            },
            'stopReason': 'tool_use',
            'usage': {'inputTokens': 12, 'outputTokens': 8, 'totalTokens': 20},
        },
    )

    result = await Agent(model, output_type=ToolOutput(int)).run('What is 6 * 7?', model_settings={'thinking': False})

    assert result.output == 42
    assert converse.call_args.kwargs.get('additionalModelRequestFields') == expected_fields
    assert converse.call_args.kwargs['toolConfig']['toolChoice'] == expected_tool_choice


@pytest.mark.parametrize(
    ('model_name', 'expected_fields'),
    [
        pytest.param(
            'us.anthropic.claude-opus-5-5',
            {'thinking': {'type': 'adaptive'}, 'output_config': {'effort': 'low'}},
            id='opus-5-5',
        ),
        pytest.param('global.anthropic.claude-sonnet-5-5', {'thinking': {'type': 'between_tools'}}, id='sonnet-5-5'),
    ],
)
async def test_bedrock_claude_thinking_false(
    allow_model_requests: None,
    bedrock_provider: BedrockProvider,
    vcr: Cassette,
    model_name: str,
    expected_fields: dict[str, Any],
) -> None:
    """Bedrock accepts what `thinking=False` sends on Claude models that reject `{'type': 'disabled'}`: the lowest
    effort on Opus 5.5, which can't turn thinking off, and `between_tools` on Sonnet 5.5."""
    model = BedrockConverseModel(model_name, provider=bedrock_provider)
    result = await Agent(model).run('What is 2+2?', model_settings={'thinking': False})

    assert '4' in result.output
    assert single_request_body(vcr)['additionalModelRequestFields'] == expected_fields


class _CityInfo(BaseModel):
    city: str
    population: int


def _converse_responses(final: dict[str, Any]) -> list[dict[str, Any]]:
    """A `get_population` tool call, then `final` as the last message's content."""
    usage = {'inputTokens': 12, 'outputTokens': 8, 'totalTokens': 20}
    return [
        {
            'output': {
                'message': {
                    'role': 'assistant',
                    'content': [
                        {'toolUse': {'toolUseId': 't1', 'name': 'get_population', 'input': {'city': 'Zurich'}}}
                    ],
                }
            },
            'stopReason': 'tool_use',
            'usage': usage,
        },
        {
            'output': {'message': {'role': 'assistant', 'content': [final]}},
            'stopReason': 'tool_use' if 'toolUse' in final else 'end_turn',
            'usage': usage,
        },
    ]


def _thinking_from_second_step(ctx: RunContext) -> ModelSettings:
    return {'thinking': True} if ctx.run_step > 1 else {}


async def test_bedrock_default_output_mode_stays_put_when_thinking_toggles_per_step(
    allow_model_requests: None, bedrock_provider: BedrockProvider, mocker: MockerFixture
) -> None:
    """Claude keeps the output tool when a later step turns extended thinking on, offering it without forcing,
    so the tools sent stay the same and the prompt cache holds."""
    model = BedrockConverseModel('us.anthropic.claude-sonnet-4-5-20250929-v1:0', provider=bedrock_provider)
    stream_bedrock_converse_mock(mocker, model.client)
    converse = mocker.patch.object(
        model.client,
        'converse',
        side_effect=_converse_responses(
            {'toolUse': {'toolUseId': 't2', 'name': 'final_result', 'input': {'city': 'Zurich', 'population': 421878}}}
        ),
    )
    agent = Agent(model, output_type=_CityInfo, model_settings=_thinking_from_second_step)

    @agent.tool_plain
    def get_population(city: str) -> int:
        return 421878

    result = await agent.run('What is the population of Zurich?')

    assert result.output == _CityInfo(city='Zurich', population=421878)
    first, second = (call.kwargs for call in converse.call_args_list)
    assert second['toolConfig']['tools'] == first['toolConfig']['tools']
    assert [tool['toolSpec']['name'] for tool in first['toolConfig']['tools']] == ['get_population', 'final_result']
    assert [
        (kwargs['toolConfig']['toolChoice'], kwargs.get('additionalModelRequestFields')) for kwargs in (first, second)
    ] == snapshot(
        [
            ({'any': {}}, None),
            ({'auto': {}}, {'thinking': {'type': 'enabled', 'budget_tokens': 10000, 'display': 'summarized'}}),
        ]
    )


async def test_bedrock_default_output_mode_resolves_again_where_the_kept_one_is_invalid(
    allow_model_requests: None, bedrock_provider: BedrockProvider, mocker: MockerFixture
) -> None:
    """Qwen rejects output tools alongside thinking, so a step that turns thinking on resolves its own mode
    rather than failing."""
    model = BedrockConverseModel('qwen.qwen3-32b-v1:0', provider=bedrock_provider)
    converse = mocker.patch.object(
        model.client,
        'converse',
        side_effect=_converse_responses({'text': '{"city": "Zurich", "population": 421878}'}),
    )
    agent = Agent(model, output_type=_CityInfo, model_settings=_thinking_from_second_step)

    @agent.tool_plain
    def get_population(city: str) -> int:
        return 421878

    result = await agent.run('What is the population of Zurich?')

    assert result.output == _CityInfo(city='Zurich', population=421878)
    first, second = (call.kwargs for call in converse.call_args_list)
    assert [tool['toolSpec']['name'] for tool in first['toolConfig']['tools']] == ['get_population', 'final_result']
    assert [tool['toolSpec']['name'] for tool in second['toolConfig']['tools']] == ['get_population']


def test_bedrock_disabled_unified_thinking_takes_precedence_over_params(bedrock_provider: BedrockProvider) -> None:
    """The unified `thinking=False` in settings wins over `params.thinking`, as in the base request preparation,
    so the output tool can still be forced."""
    model = BedrockConverseModel('anthropic.claude-sonnet-4-5', provider=bedrock_provider)
    params = ModelRequestParameters(
        output_tools=[ToolDefinition(name='final_result', parameters_json_schema={'type': 'object'})],
        output_mode='tool',
        allow_text_output=False,
        thinking=True,
    )

    profile = cast(BedrockModelProfile, model.profile)
    assert _support_tool_forcing(model.model_name, profile, BedrockModelSettings(thinking=False), params)


def test_bedrock_non_anthropic_raw_thinking_does_not_override_unified_thinking(
    bedrock_provider: BedrockProvider,
) -> None:
    """An Anthropic-shaped raw field does not hide Qwen's unified thinking setting from the guard."""
    model = BedrockConverseModel('qwen.qwen3-32b-v1:0', provider=bedrock_provider)
    params = ModelRequestParameters(
        output_tools=[ToolDefinition(name='final_result', parameters_json_schema={'type': 'object'})],
        output_mode='tool',
        allow_text_output=False,
    )
    settings = BedrockModelSettings(
        thinking=True,
        bedrock_additional_model_requests_fields={'thinking': {'type': 'disabled'}},
    )

    with pytest.raises(UserError, match='does not support thinking and output tools'):
        model.prepare_request(settings, params)


def test_bedrock_deepseek_default_output_mode_falls_back_while_thinking_on(bedrock_provider: BedrockProvider) -> None:
    """A default output type falls back from Tool Output with thinking on, and an explicit output tool is refused.

    Not a VCR test: this is the pre-request output-mode decision, which a recording doesn't capture.
    """
    model = BedrockConverseModel('deepseek.v3.2', provider=bedrock_provider)
    params = ModelRequestParameters(
        output_tools=[ToolDefinition(name='final_result', parameters_json_schema={'type': 'object'})],
        output_mode='auto',
        allow_text_output=False,
    )

    _, prepared_params = model.prepare_request(BedrockModelSettings(thinking=True), params)
    assert prepared_params.output_mode == 'prompted'

    with pytest.raises(UserError, match='does not support thinking and output tools'):
        model.prepare_request(BedrockModelSettings(thinking=True), replace(params, output_mode='tool'))


class _PickupAddress(BaseModel):
    street: str
    city: str


async def test_bedrock_deepseek_v3_2_sends_object_tool_arguments_as_objects(
    allow_model_requests: None, bedrock_provider: BedrockProvider
) -> None:
    """DeepSeek V3.2 gets inline tool schemas, so it sends an object argument as an object, not a JSON string (#12273)."""
    model = BedrockConverseModel('deepseek.v3.2', provider=bedrock_provider)
    agent = Agent(model, instructions='Complete the request with the tools. All the details are given.', retries=0)
    pickups: list[_PickupAddress] = []

    @agent.tool_plain
    def schedule_pickup(order_id: str, pickup: _PickupAddress) -> str:
        """Schedule a return pickup for an order."""
        pickups.append(pickup)
        return 'scheduled'

    with capture_bedrock_request_bodies(model) as sent_requests:
        result = await agent.run(
            'Schedule a return pickup for order A-1001. Pickup address: street 12 Main St, city Springfield.'
        )

    [tool] = sent_requests[0]['toolConfig']['tools']
    assert tool['toolSpec']['inputSchema']['json'] == snapshot(
        {
            'additionalProperties': False,
            'properties': {
                'order_id': {'type': 'string'},
                'pickup': {
                    'properties': {'street': {'type': 'string'}, 'city': {'type': 'string'}},
                    'required': ['street', 'city'],
                    'title': '_PickupAddress',
                    'type': 'object',
                },
            },
            'required': ['order_id', 'pickup'],
            'type': 'object',
        }
    )
    [call] = [p for m in result.all_messages() for p in m.parts if isinstance(p, ToolCallPart)]
    assert isinstance(call.args_as_dict()['pickup'], dict)
    assert pickups == snapshot([_PickupAddress(street='12 Main St', city='Springfield')])


def test_bedrock_zai_default_output_mode_falls_back_while_thinking_on(bedrock_provider: BedrockProvider) -> None:
    """A default output type falls back from Tool Output to Native Output while Z.AI GLM thinks.

    Not a VCR test: this is the pre-request output-mode decision, which a recording doesn't capture.
    """
    model = BedrockConverseModel('zai.glm-5', provider=bedrock_provider)
    params = ModelRequestParameters(
        output_tools=[ToolDefinition(name='final_result', parameters_json_schema={'type': 'object'})],
        output_mode='auto',
        allow_text_output=False,
    )

    _, prepared_params = model.prepare_request(BedrockModelSettings(thinking=True), params)
    assert prepared_params.output_mode == 'native'


async def test_bedrock_zai_explicit_tool_output_while_thinking_on(
    allow_model_requests: None, bedrock_provider: BedrockProvider
) -> None:
    """An explicit `ToolOutput` reaches Z.AI GLM while it thinks, offered with `toolChoice: auto`."""

    class City(BaseModel):
        city: str
        country: str

    model = BedrockConverseModel('zai.glm-5', provider=bedrock_provider)
    agent = Agent(model, output_type=ToolOutput(City))
    with capture_bedrock_request_bodies(model, 'Converse') as sent:
        result = await agent.run('What is the capital of France?', model_settings={'thinking': True})

    assert result.output == City(city='Paris', country='France')
    assert sent[0]['toolConfig']['toolChoice'] == {'auto': {}}
    assert sent[0]['additionalModelRequestFields'] == {'reasoning_effort': 'high'}


@pytest.mark.parametrize(
    ('model_name', 'thinking', 'expected_effort', 'reasons'),
    [
        pytest.param('zai.glm-4.7', True, 'high', True, id='glm-4.7-on'),
        pytest.param('zai.glm-4.7-flash', True, 'high', True, id='glm-4.7-flash-on'),
        pytest.param('zai.glm-5', True, 'high', True, id='glm-5-on'),
        pytest.param('zai.glm-5', False, 'none', False, id='glm-5-off'),
        pytest.param('deepseek.v3.2', True, 'high', True, id='deepseek-v3.2-on'),
        pytest.param('deepseek.v3.2', False, 'none', False, id='deepseek-v3.2-off'),
    ],
)
async def test_bedrock_reasoning_effort_thinking(
    allow_model_requests: None,
    bedrock_provider: BedrockProvider,
    model_name: str,
    thinking: bool,
    expected_effort: str,
    reasons: bool,
) -> None:
    """Unified `thinking` reaches Z.AI GLM and DeepSeek V3.2 as `reasoning_effort`, which Converse accepts.

    These models only reason with `'high'`, so `thinking=True` sends it and the response carries reasoning, while
    `thinking=False` sends `'none'` and gets none back.
    """
    model = BedrockConverseModel(model_name, provider=bedrock_provider)
    with capture_bedrock_request_bodies(model, 'Converse') as sent:
        result = await Agent(model).run('What is 17 * 23?', model_settings={'thinking': thinking})

    assert '391' in result.output
    assert sent[0]['additionalModelRequestFields'] == {'reasoning_effort': expected_effort}
    response = result.all_messages()[-1]
    assert isinstance(response, ModelResponse)
    assert any(isinstance(part, ThinkingPart) for part in response.parts) is reasons


@pytest.mark.parametrize('thinking_config', [{'type': 'disabled'}, 'invalid'])
def test_bedrock_inactive_thinking_config_does_not_block_output_tools(
    bedrock_provider: BedrockProvider, thinking_config: dict[str, str] | str
) -> None:
    """Disabled or malformed raw configs are not mistaken for active thinking."""
    model = BedrockConverseModel('anthropic.claude-sonnet-4-5', provider=bedrock_provider)
    params = ModelRequestParameters(
        output_tools=[ToolDefinition(name='final_result', parameters_json_schema={'type': 'object'})],
        output_mode='tool',
        allow_text_output=False,
    )
    settings = BedrockModelSettings(
        thinking=True, bedrock_additional_model_requests_fields={'thinking': thinking_config}
    )

    _, prepared_params = model.prepare_request(settings, params)

    assert prepared_params.output_mode == 'tool'


async def test_bedrock_anthropic_message_history_starting_with_response(
    allow_model_requests: None, bedrock_provider: BedrockProvider
):
    """An Anthropic run whose `message_history` starts with a `ModelResponse` is accepted end-to-end.

    Bedrock accepts a leading assistant turn for Anthropic, so no synthetic user message is
    synthesized and the real API takes the history as-is.
    """
    model = BedrockConverseModel('us.anthropic.claude-sonnet-4-5-20250929-v1:0', provider=bedrock_provider)
    agent = Agent(model=model)

    message_history: list[ModelMessage] = [ModelResponse(parts=[TextPart(content='Hello there!')])]
    result = await agent.run('Now say goodbye.', message_history=message_history)
    assert result.output == snapshot('Goodbye! Take care!')
    assert result.all_messages() == snapshot(
        [
            ModelResponse(
                parts=[TextPart(content='Hello there!')],
                timestamp=IsDatetime(),
            ),
            ModelRequest(
                parts=[UserPromptPart(content='Now say goodbye.', timestamp=IsDatetime())],
                timestamp=IsDatetime(),
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
            ModelResponse(
                parts=[TextPart(content=IsStr())],
                usage=IsInstance(RequestUsage),
                model_name='us.anthropic.claude-sonnet-4-5-20250929-v1:0',
                model_id='bedrock:us.anthropic.claude-sonnet-4-5-20250929-v1:0',
                timestamp=IsDatetime(),
                provider_name='bedrock',
                provider_url='https://bedrock-runtime.us-east-1.amazonaws.com',
                canonical_system='anthropic',
                provider_details={'finish_reason': 'end_turn'},
                finish_reason='stop',
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
        ]
    )


def test_bedrock_anthropic_5_api_rejects_sampling_settings(
    allow_model_requests: None, bedrock_provider: BedrockProvider
):
    """Bedrock itself rejects the sampling settings on a Claude 5 model, which is why they are dropped.

    Sent through the raw client rather than the model, so this records the API's own behavior and
    cannot drift with our filtering: cassettes are matched on the URL, not the body, so a recording
    made through the model would keep replaying if the settings ever started riding along again.
    `test_bedrock_anthropic_5_drops_sampling_settings` is what catches that by matching the newly
    generated request body against its recording during playback.
    """
    model = BedrockConverseModel('eu.anthropic.claude-opus-5', provider=bedrock_provider)

    with pytest.raises(ClientError) as exc_info:
        model.client.converse(
            modelId='eu.anthropic.claude-opus-5',
            messages=[{'role': 'user', 'content': [{'text': 'What is 2+2?'}]}],
            inferenceConfig={'maxTokens': 16, 'temperature': 0.2},
        )

    # Asserted on the status and message rather than `Error.Code`: botocore derives the code from
    # the `x-amzn-errortype` response header, which the cassette's header filtering does not keep,
    # so on replay it falls back to the HTTP status. `response` is a `TypedDict` whose keys are all
    # optional, so it is read as a plain mapping.
    response = cast(dict[str, Any], exc_info.value.response)
    assert response['ResponseMetadata']['HTTPStatusCode'] == 400
    assert response['Error']['Message'] == snapshot(
        'The model returned the following errors: `temperature` is deprecated for this model.'
    )


@pytest.mark.vcr(additional_matchers=['body'])
async def test_bedrock_anthropic_5_drops_sampling_settings(
    allow_model_requests: None, bedrock_provider: BedrockProvider, vcr: Cassette
):
    """A Claude 5 model on Bedrock warns and drops the sampling settings instead of failing with a 400.

    Mirrors `AnthropicModel`, which honors the same `anthropic_disallows_sampling_settings` profile
    flag. The body matcher makes playback fail if the newly generated request differs from the
    recording; the snapshots keep the expected wire shape visible in the test. `temperature` and
    `top_p` must not reach `inferenceConfig`, and unified `top_k` must not reach
    `additionalModelRequestFields`.
    """
    settings = BedrockModelSettings(max_tokens=16, temperature=0.2, top_p=0.3, top_k=5)
    model = BedrockConverseModel('eu.anthropic.claude-opus-5', provider=bedrock_provider)
    agent = Agent(model, model_settings=settings)

    with pytest.warns(UserWarning, match='Sampling parameters') as recorded:
        result = await agent.run('What is 2+2? Answer with the number only.')

    assert result.output.strip() == snapshot('4')
    sampling_warnings = [str(w.message) for w in recorded if 'Sampling parameters' in str(w.message)]
    assert sampling_warnings == snapshot(
        [
            "Sampling parameters ['temperature', 'top_p', 'top_k'] are not supported by "
            "'eu.anthropic.claude-opus-5'. These settings will be ignored."
        ]
    )

    sent = single_request_body(vcr)
    assert sent['inferenceConfig'] == snapshot({'maxTokens': 16})
    assert 'additionalModelRequestFields' not in sent
    # Filtering happens on a copy, so the caller's own settings dict is left intact.
    assert settings == snapshot({'max_tokens': 16, 'temperature': 0.2, 'top_p': 0.3, 'top_k': 5})


@pytest.mark.vcr(additional_matchers=['body'])
async def test_bedrock_non_flagged_model_keeps_sampling_settings(
    allow_model_requests: None, bedrock_provider: BedrockProvider, vcr: Cassette
):
    """The drop is gated on the profile flag: a model without it still receives the settings.

    Without this, a filter that over-reached would look identical to a working one. `top_p` is left
    out because the model rejects it alongside `temperature` with "`temperature` and `top_p` cannot
    both be specified for this model"; all three settings travel the same path, so one of the pair is
    enough to pin it (the same reason `test_anthropic_sampling_settings_reach_the_wire` omits it).
    The body matcher proves the newly generated request still matches this expected wire shape.
    """
    settings = BedrockModelSettings(max_tokens=16, temperature=0.2, top_k=5)
    model = BedrockConverseModel('eu.anthropic.claude-haiku-4-5-20251001-v1:0', provider=bedrock_provider)
    agent = Agent(model, model_settings=settings)

    await agent.run('What is 2+2? Answer with the number only.')

    sent = single_request_body(vcr)
    assert sent['inferenceConfig'] == snapshot({'maxTokens': 16, 'temperature': 0.2})
    assert sent['additionalModelRequestFields'] == snapshot({'top_k': 5})


@pytest.mark.vcr(additional_matchers=['body'])
async def test_bedrock_claude_thinking_drops_the_sampling_settings_it_rejects(
    allow_model_requests: None, bedrock_provider: BedrockProvider, vcr: Cassette
):
    """With thinking, Claude on Bedrock rejects `temperature` other than `1`, `top_p` below `0.95` and any `top_k`.

    They're dropped silently, as on the Anthropic API, instead of failing the request with a 400.
    """
    settings = BedrockModelSettings(thinking=True, temperature=0.5, top_p=0.9, top_k=5)
    model = BedrockConverseModel('us.anthropic.claude-haiku-4-5-20251001-v1:0', provider=bedrock_provider)
    agent = Agent(model, model_settings=settings)

    result = await agent.run('What is 2+2? Answer with the number only.')

    assert result.output.strip() == snapshot('4')
    sent = single_request_body(vcr)
    assert sent.get('inferenceConfig') == snapshot({'maxTokens': 64000})
    assert sent['additionalModelRequestFields'] == snapshot(
        {'thinking': {'type': 'enabled', 'budget_tokens': 10000, 'display': 'summarized'}}
    )


@pytest.mark.vcr(additional_matchers=['body'])
async def test_bedrock_claude_drops_top_p_set_together_with_temperature(
    allow_model_requests: None, bedrock_provider: BedrockProvider, vcr: Cassette
):
    """Claude Haiku 4.5 on Bedrock takes `temperature` or `top_p`, not both, so `top_p` is dropped silently."""
    settings = BedrockModelSettings(max_tokens=16, temperature=0.2, top_p=0.3)
    model = BedrockConverseModel('us.anthropic.claude-haiku-4-5-20251001-v1:0', provider=bedrock_provider)
    agent = Agent(model, model_settings=settings)

    await agent.run('What is 2+2? Answer with the number only.')

    sent = single_request_body(vcr)
    assert sent['inferenceConfig'] == snapshot({'maxTokens': 16, 'temperature': 0.2})


BEDROCK_OPENAI_CONVERSE_MODELS_WITHOUT_SAMPLING_SETTINGS = [
    'us.openai.gpt-5.6-sol',
    'us.openai.gpt-5.6-luna',
    'us.openai.gpt-5.6-terra',
    'global.openai.gpt-6-sol',
    'global.openai.gpt-6-luna',
    'global.openai.gpt-6-astra',
]


@pytest.mark.parametrize('model_name', BEDROCK_OPENAI_CONVERSE_MODELS_WITHOUT_SAMPLING_SETTINGS)
def test_bedrock_openai_api_rejects_sampling_settings(
    allow_model_requests: None, bedrock_provider: BedrockProvider, model_name: str
):
    """Bedrock rejects `temperature` on the OpenAI GPT-5.6 and GPT-6 models it serves on Converse.

    Sent through the raw client for the same reason as `test_bedrock_anthropic_5_api_rejects_sampling_settings`:
    it records the API's own behavior, which a recording made through the model could not.
    """
    model = BedrockConverseModel(model_name, provider=bedrock_provider)

    with pytest.raises(ClientError) as exc_info:
        model.client.converse(
            modelId=model_name,
            messages=[{'role': 'user', 'content': [{'text': 'What is 2+2?'}]}],
            inferenceConfig={'maxTokens': 64, 'temperature': 0.2},
        )

    response = cast(dict[str, Any], exc_info.value.response)
    assert response['ResponseMetadata']['HTTPStatusCode'] == 400
    assert response['Error']['Message'] == snapshot(
        "This model doesn't support the temperature field. Remove temperature and try again."
    )


@pytest.mark.parametrize('model_name', BEDROCK_OPENAI_CONVERSE_MODELS_WITHOUT_SAMPLING_SETTINGS)
@pytest.mark.vcr(additional_matchers=['body'])
async def test_bedrock_openai_drops_sampling_settings(
    allow_model_requests: None, bedrock_provider: BedrockProvider, vcr: Cassette, model_name: str
):
    """An OpenAI GPT-5.6 or GPT-6 model on Converse warns and drops the sampling settings instead of failing with a 400.

    Same drop as `test_bedrock_anthropic_5_drops_sampling_settings`, gated on
    `bedrock_disallows_sampling_settings` instead of the Anthropic flag.
    """
    settings = BedrockModelSettings(max_tokens=64, temperature=0.2, top_p=0.3, top_k=5)
    model = BedrockConverseModel(model_name, provider=bedrock_provider)
    agent = Agent(model, model_settings=settings)

    with pytest.warns(UserWarning, match='Sampling parameters') as recorded:
        result = await agent.run('What is 2+2? Answer with the number only.')

    assert result.output.strip() == snapshot('4')
    sampling_warnings = [str(w.message) for w in recorded if 'Sampling parameters' in str(w.message)]
    assert sampling_warnings == [
        f"Sampling parameters ['temperature', 'top_p', 'top_k'] are not supported by "
        f"'{model_name}'. These settings will be ignored."
    ]

    sent = single_request_body(vcr)
    assert sent['inferenceConfig'] == snapshot({'maxTokens': 64})
    assert 'additionalModelRequestFields' not in sent


@pytest.mark.vcr(additional_matchers=['body'])
async def test_bedrock_openai_gpt_oss_keeps_sampling_settings(
    allow_model_requests: None, bedrock_provider: BedrockProvider, vcr: Cassette
):
    """`gpt-oss` accepts `temperature` and `top_p` on Converse, so it is left out of `bedrock_disallows_sampling_settings`.

    Guards against the flag over-reaching to the other OpenAI models served on Converse, where dropping a
    supported setting would silently change the model's behavior.
    """
    settings = BedrockModelSettings(max_tokens=256, temperature=0.2, top_p=0.3)
    model = BedrockConverseModel('openai.gpt-oss-120b-1:0', provider=bedrock_provider)
    agent = Agent(model, model_settings=settings)

    result = await agent.run('What is 2+2? Answer with the number only.')

    assert result.output.strip() == snapshot('4')
    sent = single_request_body(vcr)
    assert sent['inferenceConfig'] == snapshot({'maxTokens': 256, 'temperature': 0.2, 'topP': 0.3})


@pytest.mark.parametrize('model_name', ['us.xai.grok-4.6', 'global.xai.grok-4.7'])
def test_bedrock_xai_grok_drops_sampling_settings(bedrock_provider: BedrockProvider, model_name: str):
    """Converse rejects `temperature`, `topP` and `top_k` on Grok 4.6 with a `ValidationException`, and Grok 4.7 is
    assumed to match, so they're dropped for both.

    Not a VCR test: the recording account has no Grok access on Converse.
    """
    model = BedrockConverseModel(model_name, provider=bedrock_provider)
    settings = BedrockModelSettings(max_tokens=64, temperature=0.2, top_p=0.3, top_k=5)

    with pytest.warns(UserWarning, match='Sampling parameters') as recorded:
        prepared, _ = model.prepare_request(settings, ModelRequestParameters())

    assert prepared == snapshot({'max_tokens': 64})
    assert [str(w.message) for w in recorded] == [
        f"Sampling parameters ['temperature', 'top_p', 'top_k'] are not supported by "
        f"'{model_name}'. These settings will be ignored."
    ]


@pytest.mark.parametrize(
    ('model_name', 'sends_stop_sequences'),
    [
        ('us.anthropic.claude-sonnet-5-5', True),
        ('us.amazon.nova-micro-v1:0', True),
        ('us.meta.llama3-3-70b-instruct-v1:0', True),
        ('us.deepseek.r1-v1:0', True),
        ('mistral.mistral-large-2402-v1:0', True),
        ('us.writer.palmyra-x5-v1:0', True),
        ('us.openai.gpt-6.1-sol', False),
        ('openai.gpt-oss-120b-1:0', False),
        ('us.xai.grok-4.7', False),
        ('qwen.qwen3-32b-v1:0', False),
        ('google.gemma-3-27b-it', False),
        ('zai.glm-5', False),
        ('moonshotai.kimi-k2.5', False),
        ('minimax.minimax-m2.5', False),
        ('nvidia.nemotron-super-3-120b', False),
        ('deepseek.v3.2', False),
        ('mistral.mistral-large-3-675b-instruct', False),
        ('writer.palmyra-vision-7b', False),
    ],
)
def test_bedrock_drops_stop_sequences_where_converse_rejects_them(
    bedrock_provider: BedrockProvider, model_name: str, sends_stop_sequences: bool, recwarn: pytest.WarningsRecorder
):
    """Converse answers `stopSequences` with a 400 on the models with `bedrock_supports_stop_sequences=False`.

    "This model doesn't support the stopSequences field. Remove stopSequences and try again." Those models drop it
    with an `UnsupportedSettingWarning`, like `OpenAIResponsesModel`, and the others still send it.
    Not a VCR test: the setting is dropped before any request, and the two tests below send one each way.
    """
    model = BedrockConverseModel(model_name, provider=bedrock_provider)
    settings = BedrockModelSettings(max_tokens=64, stop_sequences=['5'])

    prepared, _ = model.prepare_request(settings, ModelRequestParameters())

    warned = [str(w.message) for w in recwarn if issubclass(w.category, UnsupportedSettingWarning)]
    if sends_stop_sequences:
        assert (prepared, warned) == (settings, [])
    else:
        assert (prepared, warned) == (
            {'max_tokens': 64},
            [f'The `stop_sequences` setting is not supported by model {model.model_id!r} and will be ignored.'],
        )


@pytest.mark.parametrize(
    ('model_name', 'cites'),
    [
        ('us.anthropic.claude-haiku-5-5', True),
        ('amazon.nova-pro-v1:0', False),
        ('meta.llama3-70b-instruct-v1:0', False),
    ],
)
def test_bedrock_declares_citations_on_models_that_never_cite(
    bedrock_provider: BedrockProvider, model_name: str, cites: bool
):
    """Only the models with `bedrock_supports_citations` cite, so the others declare `citations` unsupported.

    Not a VCR test: the declaration is computed from the model profile and changes no request and emits no warning, so
    no recorded exchange can show it.
    """
    model = BedrockConverseModel(model_name, provider=bedrock_provider)

    assert ('citations' in model._unsupported_settings()) is not cites  # pyright: ignore[reportPrivateUsage]


async def test_bedrock_stop_sequences_dropped_where_converse_rejects_them(
    allow_model_requests: None, bedrock_provider: BedrockProvider, vcr: Cassette
):
    """gpt-oss rejects `stopSequences` with a 400, so the run succeeds without them, after a warning."""
    model = BedrockConverseModel('openai.gpt-oss-20b-1:0', provider=bedrock_provider)
    agent = Agent(model, model_settings=ModelSettings(stop_sequences=['5']))

    with pytest.warns(UnsupportedSettingWarning, match='`stop_sequences`'):
        result = await agent.run('Count from 1 to 10, separated by spaces. Reply with just the numbers.')

    assert 'stopSequences' not in single_request_body(vcr).get('inferenceConfig', {})
    assert result.output == snapshot('1 2 3 4 5 6 7 8 9 10')


async def test_bedrock_stop_sequences_sent_where_converse_accepts_them(
    allow_model_requests: None, bedrock_provider: BedrockProvider, vcr: Cassette
):
    """Claude takes `stopSequences`, so the response stops before `5`."""
    model = BedrockConverseModel('us.anthropic.claude-haiku-5-5', provider=bedrock_provider)
    agent = Agent(model, model_settings=ModelSettings(stop_sequences=['5']))

    result = await agent.run('Count from 1 to 10, separated by spaces. Reply with just the numbers.')

    assert single_request_body(vcr)['inferenceConfig']['stopSequences'] == ['5']
    assert result.output == snapshot('1 2 3 4 ')


class _CountTokensCapturingClient:
    """Records the `count_tokens` params instead of calling Bedrock."""

    def __init__(self):
        self.calls: list[dict[str, Any]] = []
        self.meta = SimpleNamespace(endpoint_url='https://bedrock.stub', events=HierarchicalEmitter())

    def count_tokens(self, **kwargs: Any) -> dict[str, int]:
        self.calls.append(kwargs)
        return {'inputTokens': 3}


async def test_bedrock_anthropic_5_count_tokens_drops_sampling_settings(
    allow_model_requests: None, bedrock_provider: BedrockProvider
):
    """`count_tokens` drops them too, because it routes through the same `prepare_request`.

    Captured from a stub client rather than recorded: no model that sets the flag supports Bedrock's
    CountTokens operation today (it answers "The provided model doesn't support counting tokens."),
    so there is no live exchange to record. The profile still comes from the real provider.
    """
    client = _CountTokensCapturingClient()
    settings = BedrockModelSettings(max_tokens=16, temperature=0.2, top_p=0.3, top_k=5)
    model = BedrockConverseModel('eu.anthropic.claude-opus-5', provider=bedrock_provider)
    model.client = cast(Any, client)

    with pytest.warns(UserWarning, match='Sampling parameters'):
        result = await model.count_tokens(
            [ModelRequest.user_text_prompt('Hello, world!')], settings, ModelRequestParameters()
        )

    assert result.input_tokens == 3
    assert 'additionalModelRequestFields' not in client.calls[0]['input']['converse']


def test_bedrock_anthropic_5_no_sampling_settings_pass_through_silently(
    bedrock_provider: BedrockProvider, recwarn: pytest.WarningsRecorder
):
    """A flagged model whose settings carry no sampling parameters is left alone, with no warning."""
    model = BedrockConverseModel('eu.anthropic.claude-opus-5', provider=bedrock_provider)

    prepared, _ = model.prepare_request(BedrockModelSettings(max_tokens=16), ModelRequestParameters())

    assert prepared == snapshot({'max_tokens': 16})
    assert not [w for w in recwarn if 'Sampling parameters' in str(w.message)]


@pytest.mark.parametrize(
    ('call', 'body', 'message'),
    [
        pytest.param('request', b'', "Response has no 'output' field", id='request'),
        pytest.param('request', b'not json', "Response has no 'output' field", id='request-not-json'),
        # At least botocore's 12-byte event stream prelude, since a shorter body parses to no events instead of failing.
        pytest.param('stream', b' ' * 32, 'Failed to decode response as an event stream: ', id='stream'),
        pytest.param('count_tokens', b'', "Response has no 'inputTokens' field", id='count_tokens'),
    ],
)
async def test_non_json_response_body_raises_model_api_error(
    allow_model_requests: None, call: str, body: bytes, message: str
):
    """An empty or non-JSON 200 response body surfaces as `ModelAPIError`, not a `KeyError` or a botocore error.

    The response is injected at `before-send` so botocore's own parser handles it, because no real endpoint returns such
    a body on demand. https://github.com/pydantic/pydantic-ai/issues/9340
    """
    provider = BedrockProvider(
        region_name='us-east-1',
        aws_access_key_id='AKIA6666666666666666',
        aws_secret_access_key='6666666666666666666666666666666666666666',
    )
    model = BedrockConverseModel('us.amazon.nova-micro-v1:0', provider=provider)

    def respond(request: AWSPreparedRequest, **_: object) -> AWSResponse:
        return AWSResponse(request.url, 200, HTTPHeaders(), HTTPResponse(body=io.BytesIO(body), preload_content=False))

    # botocore sends the response a `before-send` handler returns instead of the request, though the stubs type every
    # handler as returning `None`.
    model.client.meta.events.register_last('before-send.bedrock-runtime', respond)  # pyright: ignore[reportArgumentType]
    messages: list[ModelMessage] = [ModelRequest.user_text_prompt('Hello')]
    with pytest.raises(ModelAPIError) as exc_info:
        if call == 'count_tokens':
            await model.count_tokens(messages, None, ModelRequestParameters())
        elif call == 'stream':
            async with Agent(model).run_stream('Hello'):
                pass
        else:
            await model.request(messages, None, ModelRequestParameters())

    assert exc_info.value.message.startswith(message)
    if call == 'stream':
        assert isinstance(exc_info.value.__cause__, EventStreamParserError)
