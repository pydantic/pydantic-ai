from __future__ import annotations as _annotations

import json
import re
from collections.abc import AsyncIterator, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from decimal import Decimal
from typing import Any, cast, get_args

import anyio
import httpx
import pytest
from cassetter import Cassette
from pydantic import BaseModel

from pydantic_ai import (
    Agent,
    CachePoint,
    DocumentUrl,
    FinishReason,
    ImageUrl,
    ModelAPIError,
    ModelHTTPError,
    ModelMessage,
    ModelMessagesTypeAdapter,
    ModelRequest,
    ModelResponse,
    ModelRetry,
    ModelTimeoutError,
    NativeOutput,
    PromptedOutput,
    RetryFeedbackPart,
    RetryInfo,
    SystemPromptPart,
    TextContent,
    TextPart,
    ThinkingPart,
    ToolCallPart,
    ToolReturnPart,
    UploadedFile,
    UserPromptPart,
)
from pydantic_ai.capabilities import NativeTool
from pydantic_ai.exceptions import (
    ModelContextWindowExceededError,
    ModelEmptyResponseError,
    UserError,
)
from pydantic_ai.messages import MultiModalContent
from pydantic_ai.models import ModelRequestParameters, StreamedResponse, ToolDefinition
from pydantic_ai.native_tools import WebSearchTool
from pydantic_ai.settings import ModelSettings, ThinkingLevel
from pydantic_ai.tools import RunContext
from pydantic_ai.usage import RequestUsage, RunUsage

from .._inline_snapshot import snapshot
from ..cassette_utils import single_request_body
from ..conftest import IsDatetime, IsInstance, IsNow, IsStr, raise_if_exception, try_import

with try_import() as imports_successful:
    import cohere
    from cohere import (
        AssistantMessageResponse,
        AsyncClientV2,
        ChatContentDeltaEventDelta,
        ChatContentDeltaEventDeltaMessage,
        ChatContentDeltaEventDeltaMessageContent,
        ChatContentStartEventDelta,
        ChatContentStartEventDeltaMessage,
        ChatContentStartEventDeltaMessageContent,
        ChatMessageEndEventDelta,
        ChatResponse,
        ChatToolCallDeltaEventDelta,
        ChatToolCallDeltaEventDeltaMessage,
        ChatToolCallDeltaEventDeltaMessageToolCalls,
        ChatToolCallStartEventDelta,
        ChatToolCallStartEventDeltaMessage,
        ChatToolPlanDeltaEventDelta,
        ChatToolPlanDeltaEventDeltaMessage,
        ContentDeltaV2ChatStreamResponse,
        ContentStartV2ChatStreamResponse,
        MessageEndV2ChatStreamResponse,
        TextAssistantMessageResponseContentItem,
        TextContent as CohereTextContent,
        ToolCallDeltaV2ChatStreamResponse,
        ToolCallStartV2ChatStreamResponse,
        ToolCallV2,
        ToolCallV2Function,
        ToolPlanDeltaV2ChatStreamResponse,
        Usage,
        UsageTokens,
        UserChatMessageV2,
        V2ChatStreamResponse,
    )
    from cohere.core.api_error import ApiError

    from pydantic_ai.models.cohere import (
        CohereModel,
        _CohereJsonSchemaTransformer,  # pyright: ignore[reportPrivateUsage]
    )
    from pydantic_ai.providers.cohere import CohereProvider

    MockChatResponse = ChatResponse | Exception
    MockStreamEvent = V2ChatStreamResponse | Exception

pytestmark = [
    pytest.mark.skipif(not imports_successful(), reason='cohere not installed'),
]


def test_init():
    provider = CohereProvider(api_key='foobar')
    m = CohereModel('command-r7b-12-2024', provider=provider)
    assert m.client is provider.client
    assert m.model_name == 'command-r7b-12-2024'
    assert m.system == 'cohere'
    assert m.base_url == 'https://api.cohere.com'


def test_cohere_hidden_tools_stay_off_the_wire():
    """Guard Cohere's single-line switch from `tool_defs` to `declared_tool_defs`."""
    model = CohereModel('command-r7b-12-2024', provider=CohereProvider(api_key='foobar'))
    hidden = ToolDefinition(
        name='process_refund',
        description='Process a refund.',
        parameters_json_schema={'type': 'object', 'properties': {}},
        defer_loading=True,
        capability_id='refunds',
    )
    visible = ToolDefinition(name='visible')

    _, prepared = model.prepare_request(None, ModelRequestParameters(function_tools=[hidden, visible]))
    assert prepared.tool_visibility == {'process_refund': 'withheld', 'visible': 'visible'}

    tools, _ = model._get_tool_choice(prepared, {})  # pyright: ignore[reportPrivateUsage]
    assert len(tools) == 1
    assert tools[0].function is not None
    assert tools[0].function.name == 'visible'


@dataclass
class MockClientWrapper:
    def get_base_url(self) -> str:
        return 'https://api.cohere.com'


@dataclass
class MockAsyncClientV2:
    completions: MockChatResponse | Sequence[MockChatResponse] | None = None
    stream: Exception | Sequence[MockStreamEvent] | None = None
    index: int = 0
    chat_kwargs: list[dict[str, Any]] = field(default_factory=list[dict[str, Any]])
    _client_wrapper: MockClientWrapper = None  # pyright: ignore[reportAssignmentType]

    def __post_init__(self):
        self._client_wrapper = MockClientWrapper()

    @classmethod
    def create_mock(cls, completions: MockChatResponse | Sequence[MockChatResponse]) -> AsyncClientV2:
        return cast(AsyncClientV2, cls(completions=completions))

    @classmethod
    def create_stream_mock(cls, stream: Exception | Sequence[MockStreamEvent]) -> AsyncClientV2:
        client = AsyncClientV2(api_key='test')
        setattr(client, 'chat_stream', cls(stream=stream).chat_stream)
        return client

    async def chat(self, *_args: Any, **kwargs: Any) -> ChatResponse:
        self.chat_kwargs.append(kwargs)
        assert self.completions is not None
        if isinstance(self.completions, Sequence):
            raise_if_exception(self.completions[self.index])
            response = cast(ChatResponse, self.completions[self.index])
        else:
            raise_if_exception(self.completions)
            response = cast(ChatResponse, self.completions)
        self.index += 1
        return response

    async def chat_stream(self, **kwargs: object) -> AsyncIterator[V2ChatStreamResponse]:
        self.chat_kwargs.append(kwargs)
        assert self.stream is not None
        if isinstance(self.stream, Exception):
            raise self.stream
        for event in self.stream:
            if isinstance(event, Exception):
                raise event
            yield event


def completion_message(message: AssistantMessageResponse, *, usage: cohere.Usage | None = None) -> ChatResponse:
    return ChatResponse(
        id='123',
        finish_reason='COMPLETE',
        message=message,
        usage=usage,
    )


async def test_request_simple_success(allow_model_requests: None):
    c = completion_message(
        AssistantMessageResponse(
            content=[
                TextAssistantMessageResponseContentItem(text='world'),
            ],
        )
    )
    mock_client = MockAsyncClientV2.create_mock(c)
    m = CohereModel('command-r7b-12-2024', provider=CohereProvider(cohere_client=mock_client))
    agent = Agent(m)

    result = await agent.run('hello')
    assert result.output == 'world'
    assert result.usage == snapshot(RunUsage(unmeasured_requests=1, requests=1))

    # reset the index so we get the same response again
    mock_client.index = 0  # pyright: ignore[reportAttributeAccessIssue]

    result = await agent.run('hello', message_history=result.new_messages())
    assert result.output == 'world'
    assert result.usage == snapshot(RunUsage(unmeasured_requests=1, requests=1))
    assert result.all_messages() == snapshot(
        [
            ModelRequest(
                parts=[UserPromptPart(content='hello', timestamp=IsNow(tz=UTC))],
                timestamp=IsNow(tz=UTC),
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
            ModelResponse(
                parts=[TextPart(content='world')],
                usage=RequestUsage(unmeasured_requests=1),
                model_name='command-r7b-12-2024',
                model_id='cohere:command-r7b-12-2024',
                timestamp=IsNow(tz=UTC),
                provider_name='cohere',
                provider_url='https://api.cohere.com',
                provider_details={'finish_reason': 'COMPLETE'},
                provider_response_id='123',
                finish_reason='stop',
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
            ModelRequest(
                parts=[UserPromptPart(content='hello', timestamp=IsNow(tz=UTC))],
                timestamp=IsNow(tz=UTC),
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
            ModelResponse(
                parts=[TextPart(content='world')],
                usage=RequestUsage(unmeasured_requests=1),
                model_name='command-r7b-12-2024',
                model_id='cohere:command-r7b-12-2024',
                timestamp=IsNow(tz=UTC),
                provider_name='cohere',
                provider_url='https://api.cohere.com',
                provider_details={'finish_reason': 'COMPLETE'},
                provider_response_id='123',
                finish_reason='stop',
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
        ]
    )


async def test_request_simple_usage(allow_model_requests: None):
    c = completion_message(
        AssistantMessageResponse(
            content=[TextAssistantMessageResponseContentItem(text='world')],
            role='assistant',
        ),
        usage=cohere.Usage(
            tokens=cohere.UsageTokens(input_tokens=1, output_tokens=1),
            billed_units=cohere.UsageBilledUnits(input_tokens=1, output_tokens=1),
        ),
    )
    mock_client = MockAsyncClientV2.create_mock(c)
    m = CohereModel('command-r7b-12-2024', provider=CohereProvider(cohere_client=mock_client))
    agent = Agent(m)

    result = await agent.run('Hello')
    assert result.output == 'world'
    assert result.usage == snapshot(
        RunUsage(
            requests=1,
            input_tokens=1,
            output_tokens=1,
            details={
                'input_tokens': 1,
                'output_tokens': 1,
            },
            cost=Decimal('1.875E-7'),
        )
    )


async def test_request_usage_without_tokens(allow_model_requests: None):
    """The mock pins billed-unit mapping when Cohere omits `tokens`, a response shape VCR cannot reliably trigger."""
    c = completion_message(
        AssistantMessageResponse(
            content=[TextAssistantMessageResponseContentItem(text='world')],
            role='assistant',
        ),
        usage=cohere.Usage(
            billed_units=cohere.UsageBilledUnits(input_tokens=4, output_tokens=2),
        ),
    )
    mock_client = MockAsyncClientV2.create_mock(c)
    m = CohereModel('command-r7b-12-2024', provider=CohereProvider(cohere_client=mock_client))
    agent = Agent(m)

    result = await agent.run('Hello')
    assert result.output == 'world'
    assert result.usage == snapshot(
        RunUsage(
            requests=1,
            details={
                'input_tokens': 4,
                'output_tokens': 2,
            },
            cost=Decimal('0.0000'),
        )
    )


async def test_request_usage_with_partial_tokens(allow_model_requests: None):
    """The mock pins optional token fields, which a VCR response cannot reliably trigger."""
    c = completion_message(
        AssistantMessageResponse(
            content=[TextAssistantMessageResponseContentItem(text='world')],
            role='assistant',
        ),
        usage=cohere.Usage(
            tokens=cohere.UsageTokens(input_tokens=4),
            billed_units=cohere.UsageBilledUnits(input_tokens=3),
        ),
    )
    mock_client = MockAsyncClientV2.create_mock(c)
    m = CohereModel('command-r7b-12-2024', provider=CohereProvider(cohere_client=mock_client))
    agent = Agent(m)

    result = await agent.run('Hello')
    assert result.output == 'world'
    assert result.usage == snapshot(
        RunUsage(requests=1, input_tokens=4, details={'input_tokens': 3}, cost=Decimal('1.5E-7'))
    )


async def test_request_usage_with_cached_tokens_mock(allow_model_requests: None):
    """Top-level `usage.cached_tokens` surfaces as first-class `cache_read_tokens` via the genai-prices tokens flavor.

    Unit-style mock rather than VCR: the SDK types these counts as floats, and this pins the
    float-to-int normalization plus nonzero token extraction, so a silently-broken extraction
    path (which yields all-zero tokens with details preserved) cannot pass. The VCR variant
    `test_request_usage_with_cached_tokens` covers the recorded-API path.
    """
    c = completion_message(
        AssistantMessageResponse(
            content=[TextAssistantMessageResponseContentItem(text='world')],
            role='assistant',
        ),
        usage=cohere.Usage(
            billed_units=cohere.UsageBilledUnits(input_tokens=13, output_tokens=8),
            tokens=cohere.UsageTokens(input_tokens=542, output_tokens=8),
            cached_tokens=37,
        ),
    )
    mock_client = MockAsyncClientV2.create_mock(c)
    m = CohereModel('command-r7b-12-2024', provider=CohereProvider(cohere_client=mock_client))
    agent = Agent(m)

    result = await agent.run('Hello')
    assert result.output == 'world'
    assert result.usage == snapshot(
        RunUsage(
            requests=1,
            input_tokens=542,
            cache_read_tokens=37,
            output_tokens=8,
            details={
                'input_tokens': 13,
                'output_tokens': 8,
            },
            cost=Decimal('0.000021525'),
        )
    )


async def test_request_structured_response(allow_model_requests: None):
    c = completion_message(
        AssistantMessageResponse(
            content=None,
            role='assistant',
            tool_calls=[
                ToolCallV2(
                    id='123',
                    function=ToolCallV2Function(arguments='{"response": [1, 2, 123]}', name='final_result'),
                    type='function',
                )
            ],
        )
    )
    mock_client = MockAsyncClientV2.create_mock(c)
    m = CohereModel('command-r7b-12-2024', provider=CohereProvider(cohere_client=mock_client))
    agent = Agent(m, output_type=list[int])

    result = await agent.run('Hello')
    assert result.output == [1, 2, 123]
    assert result.all_messages() == snapshot(
        [
            ModelRequest(
                parts=[UserPromptPart(content='Hello', timestamp=IsNow(tz=UTC))],
                timestamp=IsNow(tz=UTC),
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
            ModelResponse(
                parts=[
                    ToolCallPart(
                        tool_name='final_result',
                        args='{"response": [1, 2, 123]}',
                        tool_call_id='123',
                        tool_kind='output',
                    )
                ],
                usage=RequestUsage(unmeasured_requests=1),
                model_name='command-r7b-12-2024',
                model_id='cohere:command-r7b-12-2024',
                timestamp=IsNow(tz=UTC),
                provider_name='cohere',
                provider_url='https://api.cohere.com',
                provider_details={'finish_reason': 'COMPLETE'},
                provider_response_id='123',
                finish_reason='stop',
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
            ModelRequest(
                parts=[
                    ToolReturnPart(
                        tool_name='final_result',
                        content='Final result processed.',
                        tool_call_id='123',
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


async def test_request_tool_call(allow_model_requests: None):
    responses = [
        completion_message(
            AssistantMessageResponse(
                content=None,
                role='assistant',
                tool_calls=[
                    ToolCallV2(
                        id='1',
                        function=ToolCallV2Function(arguments='{"loc_name": "San Fransisco"}', name='get_location'),
                        type='function',
                    )
                ],
            ),
            usage=cohere.Usage(),
        ),
        completion_message(
            AssistantMessageResponse(
                content=None,
                role='assistant',
                tool_calls=[
                    ToolCallV2(
                        id='2',
                        function=ToolCallV2Function(arguments='{"loc_name": "London"}', name='get_location'),
                        type='function',
                    )
                ],
            ),
            usage=cohere.Usage(
                tokens=cohere.UsageTokens(input_tokens=5, output_tokens=3),
                billed_units=cohere.UsageBilledUnits(input_tokens=4, output_tokens=2),
            ),
        ),
        completion_message(
            AssistantMessageResponse(
                content=[TextAssistantMessageResponseContentItem(text='final response')],
                role='assistant',
            )
        ),
    ]
    mock_client = MockAsyncClientV2.create_mock(responses)
    m = CohereModel('command-r7b-12-2024', provider=CohereProvider(cohere_client=mock_client))
    agent = Agent(m, system_prompt='this is the system prompt')

    @agent.tool_plain
    async def get_location(loc_name: str) -> str:
        if loc_name == 'London':
            return json.dumps({'lat': 51, 'lng': 0})
        else:
            raise ModelRetry('Wrong location, please try again')

    result = await agent.run('Hello')
    assert result.output == 'final response'
    assert result.all_messages() == snapshot(
        [
            ModelRequest(
                parts=[
                    SystemPromptPart(content='this is the system prompt', timestamp=IsNow(tz=UTC)),
                    UserPromptPart(content='Hello', timestamp=IsNow(tz=UTC)),
                ],
                timestamp=IsNow(tz=UTC),
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
            ModelResponse(
                parts=[
                    ToolCallPart(
                        tool_name='get_location',
                        args='{"loc_name": "San Fransisco"}',
                        tool_call_id='1',
                    )
                ],
                usage=RequestUsage(cost=Decimal('0.0000')),
                model_name='command-r7b-12-2024',
                model_id='cohere:command-r7b-12-2024',
                timestamp=IsNow(tz=UTC),
                provider_name='cohere',
                provider_url='https://api.cohere.com',
                provider_details={'finish_reason': 'COMPLETE'},
                provider_response_id='123',
                finish_reason='stop',
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
            ModelRequest(
                parts=[
                    ToolReturnPart(
                        content='Wrong location, please try again',
                        tool_name='get_location',
                        tool_call_id='1',
                        timestamp=IsNow(tz=UTC),
                        outcome='retried',
                        retry=RetryInfo(cause='model_retry', attempt=1, max_retries=1),
                    )
                ],
                timestamp=IsNow(tz=UTC),
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
            ModelResponse(
                parts=[
                    ToolCallPart(
                        tool_name='get_location',
                        args='{"loc_name": "London"}',
                        tool_call_id='2',
                    )
                ],
                usage=RequestUsage(
                    input_tokens=5,
                    output_tokens=3,
                    details={'input_tokens': 4, 'output_tokens': 2},
                    cost=Decimal('6.375E-7'),
                ),
                model_name='command-r7b-12-2024',
                model_id='cohere:command-r7b-12-2024',
                timestamp=IsNow(tz=UTC),
                provider_name='cohere',
                provider_url='https://api.cohere.com',
                provider_details={'finish_reason': 'COMPLETE'},
                provider_response_id='123',
                finish_reason='stop',
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
            ModelRequest(
                parts=[
                    ToolReturnPart(
                        tool_name='get_location',
                        content='{"lat": 51, "lng": 0}',
                        tool_call_id='2',
                        timestamp=IsNow(tz=UTC),
                    )
                ],
                timestamp=IsNow(tz=UTC),
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
            ModelResponse(
                parts=[TextPart(content='final response')],
                usage=RequestUsage(unmeasured_requests=1),
                model_name='command-r7b-12-2024',
                model_id='cohere:command-r7b-12-2024',
                timestamp=IsNow(tz=UTC),
                provider_name='cohere',
                provider_url='https://api.cohere.com',
                provider_details={'finish_reason': 'COMPLETE'},
                provider_response_id='123',
                finish_reason='stop',
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
        ]
    )
    assert result.usage == snapshot(
        RunUsage(
            requests=3,
            input_tokens=5,
            output_tokens=3,
            details={'input_tokens': 4, 'output_tokens': 2},
            tool_calls=1,
            cost=Decimal('6.375E-7'),
            unmeasured_requests=1,
        )
    )

    # Cohere stores billed units under `details['input_tokens']`/`details['output_tokens']`. Those names
    # collide with the first-class `gen_ai.usage.{input,output}_tokens` attributes, so emitting them under
    # `gen_ai.usage.details.*` too would let consumers like Langfuse sum billed + actual and double-count.
    # They must be dropped from the OTel attributes (only the first-class counts remain) while staying
    # accessible on `usage.details`.
    tool_call_usage = next(m.usage for m in result.all_messages() if isinstance(m, ModelResponse) and m.usage.details)
    assert tool_call_usage.details == {'input_tokens': 4, 'output_tokens': 2}
    assert tool_call_usage.opentelemetry_attributes() == snapshot(
        {
            'gen_ai.usage.input_tokens': 5,
            'gen_ai.usage.output_tokens': 3,
        }
    )


def test_text_content_in_request(allow_model_requests: None):
    req = ModelRequest(
        parts=[
            UserPromptPart(
                content=[
                    'Hello there!',
                    TextContent(
                        content='This is some additional text content that should be included in the request.',
                        metadata={'format': 'markdown'},
                    ),
                ]
            )
        ]
    )
    assert list(CohereModel._map_user_message(req)) == snapshot(  # pyright: ignore[reportPrivateUsage]
        [
            UserChatMessageV2(
                content=[
                    CohereTextContent(text='Hello there!'),
                    CohereTextContent(
                        text='This is some additional text content that should be included in the request.'
                    ),
                ]
            )
        ]
    )


def test_cache_point_silently_skipped_user_prompt_part(allow_model_requests: None):
    req = ModelRequest(parts=[UserPromptPart(content=['Hello there!', CachePoint()])])
    assert list(CohereModel._map_user_message(req)) == snapshot(  # pyright: ignore[reportPrivateUsage]
        [
            UserChatMessageV2(
                content=[
                    CohereTextContent(text='Hello there!'),
                ]
            )
        ]
    )


async def test_multimodal(allow_model_requests: None):
    c = completion_message(AssistantMessageResponse(content=[TextAssistantMessageResponseContentItem(text='world')]))
    mock_client = MockAsyncClientV2.create_mock(c)
    m = CohereModel('command-r7b-12-2024', provider=CohereProvider(cohere_client=mock_client))
    agent = Agent(m)

    with pytest.raises(RuntimeError, match=re.escape('Cohere does not yet support multi-modal inputs.')):
        await agent.run(
            [
                'hello',
                ImageUrl(
                    url='https://t3.ftcdn.net/jpg/00/85/79/92/360_F_85799278_0BBGV9OAdQDTLnKwAPBCcg1J7QtiieJY.jpg'
                ),
            ]
        )


@pytest.mark.parametrize(
    'file',
    [
        ImageUrl(url='https://example.com/image.png'),
        DocumentUrl(url='https://example.com/document.pdf'),
        UploadedFile(file_id='file-abc', provider_name='openai'),
    ],
)
def test_multimodal_tool_return(file: MultiModalContent):
    """A file in a tool return raises instead of being dropped from the tool message.

    An agent run replaces an image, document, audio or video file with a note before mapping, but a direct
    `Model.request` doesn't, and an `UploadedFile` reaches the mapping either way. The error is raised before
    any request is made, so there is nothing to record.
    """
    req = ModelRequest(parts=[ToolReturnPart(tool_name='get_file', content=['Here it is.', file], tool_call_id='1')])
    with pytest.raises(NotImplementedError, match='Files are not supported in Cohere tool returns'):
        list(CohereModel._map_user_message(req))  # pyright: ignore[reportPrivateUsage]


def test_model_status_error(allow_model_requests: None) -> None:
    mock_client = MockAsyncClientV2.create_mock(
        ApiError(
            status_code=500,
            body={'error': 'test error'},
            headers={'retry-after': '60', 'x-request-id': 'rid-1'},
        )
    )
    m = CohereModel('command-r', provider=CohereProvider(cohere_client=mock_client))
    agent = Agent(m)
    with pytest.raises(ModelHTTPError) as exc_info:
        agent.run_sync('hello')
    exc = exc_info.value
    assert str(exc) == snapshot("status_code: 500, model_name: command-r, body: {'error': 'test error'}")
    # ApiError.headers is a plain dict — verify it reaches ModelHTTPError.headers unchanged.
    assert exc.headers is not None
    assert exc.headers.get('retry-after') == '60'
    assert exc.headers.get('x-request-id') == 'rid-1'


def test_model_non_http_error(allow_model_requests: None) -> None:
    mock_client = MockAsyncClientV2.create_mock(
        ApiError(
            status_code=None,
            body={'error': 'connection error'},
        )
    )
    m = CohereModel('command-r', provider=CohereProvider(cohere_client=mock_client))
    agent = Agent(m)
    with pytest.raises(ModelAPIError) as exc_info:
        agent.run_sync('hello')
    assert exc_info.value.model_name == 'command-r'


@pytest.mark.parametrize('stream', [False, True])
async def test_model_transport_error(allow_model_requests: None, stream: bool) -> None:
    """`cohere` doesn't wrap transport failures; a cassette can't replay one, so a mock transport raises it."""

    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ReadTimeout('timed out', request=request)

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as http_client:
        cohere_client = AsyncClientV2(api_key='test-key', base_url='http://localhost', httpx_client=http_client)
        agent = Agent(
            CohereModel('command-r', provider=CohereProvider(cohere_client=cohere_client)),
            model_settings=ModelSettings(max_retries=0),
        )
        with pytest.raises(ModelAPIError) as exc_info:
            if stream:
                async with agent.run_stream('hello'):
                    pass  # pragma: no cover
            else:
                await agent.run('hello')

    assert type(exc_info.value) is ModelTimeoutError
    assert exc_info.value.phase == 'read'
    assert exc_info.value.message == 'timed out'
    assert isinstance(exc_info.value.__cause__, httpx.ReadTimeout)


@pytest.mark.vcr()
async def test_request_simple_success_with_vcr(allow_model_requests: None, co_api_key: str):
    m = CohereModel('command-r7b-12-2024', provider=CohereProvider(api_key=co_api_key))
    agent = Agent(m)
    result = await agent.run('hello')
    assert result.output == snapshot('Hello! How can I assist you today?')


@pytest.mark.vcr()
async def test_request_usage_with_cached_tokens(allow_model_requests: None, co_api_key: str):
    m = CohereModel('command-r7b-12-2024', provider=CohereProvider(api_key=co_api_key))
    # Long instructions so the prompt crosses Cohere's prompt-cache threshold and the API reports a hit.
    long_instructions = 'You are a helpful assistant. ' * 400
    agent = Agent(m, instructions=long_instructions)
    result = await agent.run('Say hi in one word.')
    assert result.usage.cache_read_tokens == snapshot(2928)


@pytest.mark.vcr()
async def test_cohere_model_instructions(allow_model_requests: None, co_api_key: str):
    m = CohereModel('command-r7b-12-2024', provider=CohereProvider(api_key=co_api_key))

    def simple_instructions(ctx: RunContext):
        return 'You are a helpful assistant.'

    agent = Agent(m, instructions=simple_instructions)

    result = await agent.run('What is the capital of France?')
    assert result.all_messages() == snapshot(
        [
            ModelRequest(
                parts=[UserPromptPart(content='What is the capital of France?', timestamp=IsDatetime())],
                timestamp=IsNow(tz=UTC),
                instructions='You are a helpful assistant.',
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
            ModelResponse(
                parts=[
                    TextPart(
                        content="The capital of France is Paris. It is the country's largest city and serves as the economic, cultural, and political center of France. Paris is known for its rich history, iconic landmarks such as the Eiffel Tower and the Louvre Museum, and its significant influence on fashion, cuisine, and the arts."
                    )
                ],
                usage=RequestUsage(
                    input_tokens=542,
                    output_tokens=63,
                    details={'input_tokens': 13, 'output_tokens': 61},
                    cost=Decimal('0.000029775'),
                ),
                model_name='command-r7b-12-2024',
                model_id='cohere:command-r7b-12-2024',
                timestamp=IsDatetime(),
                provider_name='cohere',
                provider_url='https://api.cohere.com',
                provider_details={'finish_reason': 'COMPLETE'},
                provider_response_id='cf7be73f-dcee-4589-9eea-2dca902b27ec',
                finish_reason='stop',
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
        ]
    )


@pytest.mark.vcr(additional_matchers=['body'])
@pytest.mark.parametrize(
    ('thinking', 'expected_thinking', 'expect_thinking_part'),
    [
        pytest.param(False, {'type': 'disabled'}, False, id='false'),
        pytest.param(True, {'type': 'enabled'}, True, id='true'),
        pytest.param('minimal', {'type': 'enabled', 'token_budget': 512}, True, id='minimal'),
        pytest.param('xhigh', {'type': 'enabled', 'token_budget': 31000}, True, id='xhigh'),
    ],
)
async def test_cohere_unified_thinking(
    allow_model_requests: None,
    co_api_key: str,
    vcr: Cassette,
    thinking: ThinkingLevel,
    expected_thinking: dict[str, Any],
    expect_thinking_part: bool,
):
    """The unified `thinking` setting maps to Cohere's `thinking` parameter: `False` turns reasoning off, and an
    effort level caps it at a `token_budget`."""
    model = CohereModel('command-a-reasoning-08-2025', provider=CohereProvider(api_key=co_api_key))
    agent = Agent(model, model_settings=ModelSettings(thinking=thinking))

    result = await agent.run('What is 2+2? Reply with just the number.')

    assert '4' in result.output
    assert single_request_body(vcr)['thinking'] == expected_thinking
    assert any(isinstance(part, ThinkingPart) for part in result.response.parts) is expect_thinking_part


@pytest.mark.vcr()
async def test_cohere_model_thinking_part(allow_model_requests: None, co_api_key: str, openai_api_key: str):
    with try_import() as imports_successful:
        from pydantic_ai.models.openai import OpenAIResponsesModel, OpenAIResponsesModelSettings
        from pydantic_ai.providers.openai import OpenAIProvider

    if not imports_successful():  # pragma: no cover
        pytest.skip('OpenAI is not installed')

    openai_model = OpenAIResponsesModel('o3-mini', provider=OpenAIProvider(api_key=openai_api_key))
    co_model = CohereModel('command-a-reasoning-08-2025', provider=CohereProvider(api_key=co_api_key))
    agent = Agent(openai_model)

    # We call OpenAI to get the thinking parts, because Google disabled the thoughts in the API.
    # See https://github.com/pydantic/pydantic-ai/issues/793 for more details.
    result = await agent.run(
        'How do I cross the street?',
        model_settings=OpenAIResponsesModelSettings(
            openai_reasoning_effort='high', openai_reasoning_summary='detailed'
        ),
    )
    assert result.all_messages() == snapshot(
        [
            ModelRequest(
                parts=[UserPromptPart(content='How do I cross the street?', timestamp=IsDatetime())],
                timestamp=IsNow(tz=UTC),
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
            ModelResponse(
                parts=[
                    IsInstance(ThinkingPart),
                    IsInstance(ThinkingPart),
                    IsInstance(ThinkingPart),
                    IsInstance(TextPart),
                ],
                usage=RequestUsage(
                    input_tokens=13,
                    output_tokens=2241,
                    output_reasoning_tokens=1856,
                    details={'reasoning_tokens': 1856},
                    cost=Decimal('0.0098747'),
                ),
                model_name='o3-mini-2025-01-31',
                model_id='openai:o3-mini',
                timestamp=IsDatetime(),
                provider_name='openai',
                provider_url='https://api.openai.com/v1/',
                canonical_system='openai',
                provider_details={
                    'finish_reason': 'completed',
                    'timestamp': datetime(2025, 9, 5, 22, 7, 17, tzinfo=UTC),
                    'service_tier': 'default',
                },
                provider_response_id='resp_68bb5f153efc81a2b3958ddb1f257ff30886f4f20524f3b9',
                finish_reason='stop',
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
        ]
    )

    result = await agent.run(
        'Considering the way to cross the street, analogously, how do I cross the river?',
        model=co_model,
        message_history=result.all_messages(),
    )
    # Cohere does not charge per-token API rates for Command A Reasoning, so no cost is calculated.
    assert result.new_messages() == snapshot(
        [
            ModelRequest(
                parts=[
                    UserPromptPart(
                        content='Considering the way to cross the street, analogously, how do I cross the river?',
                        timestamp=IsDatetime(),
                    )
                ],
                timestamp=IsNow(tz=UTC),
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
            ModelResponse(
                parts=[
                    IsInstance(ThinkingPart),
                    IsInstance(TextPart),
                ],
                usage=RequestUsage(
                    input_tokens=2190,
                    output_tokens=1257,
                    details={'input_tokens': 431, 'output_tokens': 661},
                ),
                model_name='command-a-reasoning-08-2025',
                model_id='cohere:command-a-reasoning-08-2025',
                timestamp=IsDatetime(),
                provider_name='cohere',
                provider_url='https://api.cohere.com',
                provider_details={'finish_reason': 'COMPLETE'},
                provider_response_id='a7a1995c-1980-4683-8382-e8dda3598388',
                finish_reason='stop',
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
        ]
    )


async def test_cohere_model_top_k(allow_model_requests: None):
    """Verify that top_k from ModelSettings is forwarded as k= to the Cohere API."""
    c = completion_message(
        AssistantMessageResponse(
            content=[TextAssistantMessageResponseContentItem(text='world')],
        )
    )
    mock_client = MockAsyncClientV2.create_mock(c)
    m = CohereModel('command-r7b-12-2024', provider=CohereProvider(cohere_client=mock_client))
    agent = Agent(m)

    await agent.run('hello', model_settings={'top_k': 50})

    chat_kwargs = cast(MockAsyncClientV2, mock_client).chat_kwargs[0]
    assert chat_kwargs['k'] == 50


async def test_cohere_model_builtin_tools(allow_model_requests: None, co_api_key: str):
    m = CohereModel('command-r7b-12-2024', provider=CohereProvider(api_key=co_api_key))
    agent = Agent(m, capabilities=[NativeTool(WebSearchTool())])
    with pytest.raises(UserError, match=r"Native tool\(s\) \['WebSearchTool'\] not supported by this model"):
        await agent.run('Hello')


async def test_cohere_empty_response_skipped_in_history(allow_model_requests: None):
    """An empty `ModelResponse(parts=[])` must not be sent back as an assistant message with
    neither content nor tool calls, which Cohere rejects with a 400. The agent graph retries
    empty responses by emitting a `RetryFeedbackPart`, relying on the model adapter to omit the
    empty response from the API payload.
    """
    completions = [
        completion_message(AssistantMessageResponse(content=None)),
        completion_message(
            AssistantMessageResponse(content=[TextAssistantMessageResponseContentItem(text='hello back')])
        ),
    ]
    mock_client = MockAsyncClientV2.create_mock(completions)
    m = CohereModel('command-r7b-12-2024', provider=CohereProvider(cohere_client=mock_client))
    agent = Agent(m)

    result = await agent.run('hello')
    assert result.output == 'hello back'

    # The empty response is omitted from the payload (no assistant message with neither content nor
    # tool calls, which would trigger a 400); a retry prompt is appended instead so the model can
    # self-correct.
    second_call_messages = cast(MockAsyncClientV2, mock_client).chat_kwargs[1]['messages']
    assert not any(message.role == 'assistant' for message in second_call_messages)
    assert [message.role for message in second_call_messages] == snapshot(['user', 'system'])


@pytest.mark.parametrize(
    'arguments, expected_args',
    [(None, None), ('', '')],
    ids=['none', 'empty-string'],
)
async def test_zero_argument_tool_call(arguments: str | None, expected_args: str | None, allow_model_requests: None):
    """A zero-argument tool call arrives with falsy `arguments` (`None` or `''`).

    The call must be kept, with the falsy value preserved verbatim on the `ToolCallPart`
    rather than the call being dropped, so the tool runs without a 'Please return text or
    call a tool.' retry.
    """
    completions = [
        completion_message(
            AssistantMessageResponse(
                content=None,
                role='assistant',
                tool_calls=[
                    ToolCallV2(
                        id='tc-1',
                        function=ToolCallV2Function(arguments=arguments, name='get_current_time'),
                        type='function',
                    )
                ],
            )
        ),
        completion_message(
            AssistantMessageResponse(
                content=[TextAssistantMessageResponseContentItem(text='it is noon')],
                role='assistant',
            )
        ),
    ]
    mock_client = MockAsyncClientV2.create_mock(completions)
    m = CohereModel('command-r7b-12-2024', provider=CohereProvider(cohere_client=mock_client))
    agent = Agent(m)

    @agent.tool_plain
    def get_current_time() -> str:
        return '12:00'

    result = await agent.run('what time is it?')

    parts = [part for message in result.all_messages() for part in message.parts]
    assert ToolCallPart(tool_name='get_current_time', args=expected_args, tool_call_id='tc-1') in parts
    # `outcome == 'success'` is what says the tool actually ran: an args-validation failure answers
    # the same call with a retried return carrying the same name.
    assert any(
        isinstance(part, ToolReturnPart) and part.tool_name == 'get_current_time' and part.outcome == 'success'
        for part in parts
    )
    assert not any(isinstance(part, RetryFeedbackPart) for part in parts)
    assert result.output == 'it is noon'


async def test_zero_argument_tool_call_round_trip(allow_model_requests: None):
    """A falsy-args `ToolCallPart` must survive the request round trip.

    The follow-up request keeps the assistant tool call, with `args_as_json_str()` degrading
    `None`/`''` to `'{}'` instead of dropping the assistant message (Cohere rejects an assistant
    message with neither content nor tool calls).
    """
    completions = [
        completion_message(
            AssistantMessageResponse(
                content=None,
                role='assistant',
                tool_calls=[
                    ToolCallV2(
                        id='tc-1',
                        function=ToolCallV2Function(arguments=None, name='get_current_time'),
                        type='function',
                    )
                ],
            )
        ),
        completion_message(
            AssistantMessageResponse(
                content=[TextAssistantMessageResponseContentItem(text='it is noon')],
                role='assistant',
            )
        ),
    ]
    mock_client = MockAsyncClientV2.create_mock(completions)
    m = CohereModel('command-r7b-12-2024', provider=CohereProvider(cohere_client=mock_client))
    agent = Agent(m)

    @agent.tool_plain
    def get_current_time() -> str:
        return '12:00'

    result = await agent.run('what time is it?')
    assert result.output == 'it is noon'

    second_call_messages = cast(MockAsyncClientV2, mock_client).chat_kwargs[1]['messages']
    assert [message.role for message in second_call_messages] == ['user', 'assistant', 'tool']
    assistant_message = next(message for message in second_call_messages if message.role == 'assistant')
    tool_calls = cast(list[ToolCallV2], assistant_message.tool_calls)
    assert len(tool_calls) == 1
    assert tool_calls[0].function is not None
    assert tool_calls[0].function.name == 'get_current_time'
    assert tool_calls[0].function.arguments == '{}'


async def test_tool_call_without_function_skipped(allow_model_requests: None):
    """A malformed tool call with no `function` at all is still skipped without raising."""
    completions = [
        completion_message(
            AssistantMessageResponse(
                content=None,
                role='assistant',
                tool_calls=[ToolCallV2(id='tc-1', function=None, type='function')],
            )
        ),
        completion_message(
            AssistantMessageResponse(
                content=[TextAssistantMessageResponseContentItem(text='hello back')],
                role='assistant',
            )
        ),
    ]
    mock_client = MockAsyncClientV2.create_mock(completions)
    m = CohereModel('command-r7b-12-2024', provider=CohereProvider(cohere_client=mock_client))
    agent = Agent(m)

    result = await agent.run('hello')

    assert result.output == 'hello back'
    parts = [part for message in result.all_messages() for part in message.parts]
    assert not any(isinstance(part, ToolCallPart) for part in parts)


def _text_stream_events(chunks: list[str]) -> list[MockStreamEvent]:
    events: list[MockStreamEvent] = [
        ContentStartV2ChatStreamResponse(
            index=0,
            delta=ChatContentStartEventDelta(
                message=ChatContentStartEventDeltaMessage(content=ChatContentStartEventDeltaMessageContent(type='text'))
            ),
        )
    ]
    for chunk in chunks:
        events.append(
            ContentDeltaV2ChatStreamResponse(
                index=0,
                delta=ChatContentDeltaEventDelta(
                    message=ChatContentDeltaEventDeltaMessage(
                        content=ChatContentDeltaEventDeltaMessageContent(text=chunk)
                    )
                ),
            )
        )
    events.append(
        MessageEndV2ChatStreamResponse(
            delta=ChatMessageEndEventDelta(
                finish_reason='COMPLETE',
                usage=Usage(tokens=UsageTokens(input_tokens=10, output_tokens=len(chunks))),
            )
        )
    )
    return events


async def test_request_stream_error_on_entry(allow_model_requests: None) -> None:
    error = ApiError(status_code=500, body={'message': 'request failed'})
    client = MockAsyncClientV2.create_stream_mock(error)
    model = CohereModel('command-r', provider=CohereProvider(cohere_client=client))
    with pytest.raises(ModelHTTPError) as exc_info:
        async with model.request_stream([], None, ModelRequestParameters()):
            pass  # pragma: no cover
    assert exc_info.value.__cause__ is error


async def test_request_stream_empty(allow_model_requests: None) -> None:
    client = MockAsyncClientV2.create_stream_mock([])
    model = CohereModel('command-r', provider=CohereProvider(cohere_client=client))
    with pytest.raises(
        ModelEmptyResponseError, match='Streamed response ended without content or tool calls'
    ) as exc_info:
        async with model.request_stream([], None, ModelRequestParameters()):
            pass  # pragma: no cover
    assert exc_info.value.model_name == 'command-r'


async def test_stream_error_during_iteration(allow_model_requests: None):
    """Provider failures during iteration cannot be reliably triggered with a live request."""
    error = ApiError(status_code=400, body={'message': 'too many tokens: size limit exceeded'})
    events: list[MockStreamEvent] = [*_text_stream_events(['hello'])[:-1], error]
    client = MockAsyncClientV2.create_stream_mock(events)
    model = CohereModel('command-r', provider=CohereProvider(cohere_client=client))
    with pytest.raises(ModelContextWindowExceededError) as exc_info:
        async with Agent(model).run_stream('hello') as result:
            await result.get_output()
    assert exc_info.value.__cause__ is error


async def test_stream_event_edge_cases(allow_model_requests: None):
    """Regression: boundary conditions in `_get_event_iterator` that must yield no part event."""
    events: list[V2ChatStreamResponse] = [
        # Metadata-only events and empty deltas produce no parts.
        cohere.MessageStartV2ChatStreamResponse(type='message-start'),
        ContentDeltaV2ChatStreamResponse(delta=None),
        ContentDeltaV2ChatStreamResponse(delta=ChatContentDeltaEventDelta(message=None)),
        ContentDeltaV2ChatStreamResponse(
            delta=ChatContentDeltaEventDelta(message=ChatContentDeltaEventDeltaMessage(content=None))
        ),
        ContentDeltaV2ChatStreamResponse(
            index=0,
            delta=ChatContentDeltaEventDelta(
                message=ChatContentDeltaEventDeltaMessage(content=ChatContentDeltaEventDeltaMessageContent(thinking=''))
            ),
        ),
        # A real (non-thinking) index, then a delta with empty text content (falsy).
        ContentDeltaV2ChatStreamResponse(
            index=1,
            delta=ChatContentDeltaEventDelta(
                message=ChatContentDeltaEventDeltaMessage(content=ChatContentDeltaEventDeltaMessageContent(text=''))
            ),
        ),
        # ToolCallStart with no tool_calls on the message: guard clause skips.
        ToolCallStartV2ChatStreamResponse(index=None),
        ToolCallDeltaV2ChatStreamResponse(index=None),
        ToolCallStartV2ChatStreamResponse(
            index=2,
            delta=ChatToolCallStartEventDelta(message=ChatToolCallStartEventDeltaMessage(tool_calls=None)),
        ),
        # ToolCallStart that produces no part-start event (no name yet).
        ToolCallStartV2ChatStreamResponse(
            index=3,
            delta=ChatToolCallStartEventDelta(
                message=ChatToolCallStartEventDeltaMessage(
                    tool_calls=ToolCallV2(id='tc-noname', type='function', function=None)
                )
            ),
        ),
        # ToolCallDelta with no tool_calls on the message: guard clause skips.
        ToolCallDeltaV2ChatStreamResponse(
            index=3,
            delta=ChatToolCallDeltaEventDelta(message=ChatToolCallDeltaEventDeltaMessage(tool_calls=None)),
        ),
        # ToolCallDelta that passes the guard but carries no new args: still incomplete, no event.
        ToolCallDeltaV2ChatStreamResponse(
            index=3,
            delta=ChatToolCallDeltaEventDelta(
                message=ChatToolCallDeltaEventDeltaMessage(
                    tool_calls=ChatToolCallDeltaEventDeltaMessageToolCalls(function=None)
                )
            ),
        ),
        # ToolPlanDelta with an empty delta: guard clause skips entirely.
        ToolPlanDeltaV2ChatStreamResponse(delta=None),
        ToolPlanDeltaV2ChatStreamResponse(delta=ChatToolPlanDeltaEventDelta(message=None)),
        ToolPlanDeltaV2ChatStreamResponse(
            delta=ChatToolPlanDeltaEventDelta(message=ChatToolPlanDeltaEventDeltaMessage(tool_plan=None))
        ),
        # MessageEnd with no delta: guard clause skips entirely.
        MessageEndV2ChatStreamResponse(delta=None),
        # MessageEnd with a delta but no finish_reason and no usage.
        MessageEndV2ChatStreamResponse(delta=ChatMessageEndEventDelta(finish_reason=None, usage=None)),
    ]
    client = MockAsyncClientV2.create_stream_mock(events)
    model = CohereModel('command-r7b-12-2024', provider=CohereProvider(cohere_client=client))
    async with model.request_stream([], None, ModelRequestParameters()) as response:
        part_events = [e async for e in response]

    assert part_events == []
    assert response.finish_reason is None
    assert response.provider_details is None


@pytest.mark.parametrize('active_pull', [False, True])
async def test_request_stream_closes_source_on_early_exit(
    allow_model_requests: None, monkeypatch: pytest.MonkeyPatch, active_pull: bool
):
    """Abandoning the stream without consuming it must still tear down the connection.

    `chat_stream` wraps the SDK's `async with` on the HTTP response, so leaving
    `request_stream`'s context early has to close it or the connection leaks.
    """
    closed = anyio.Event()
    pulling = anyio.Event()

    async def source() -> AsyncIterator[V2ChatStreamResponse]:
        try:
            yield ContentStartV2ChatStreamResponse(
                index=0,
                delta=ChatContentStartEventDelta(
                    message=ChatContentStartEventDeltaMessage(content=ChatContentStartEventDeltaMessageContent(text=''))
                ),
            )
            yield ContentDeltaV2ChatStreamResponse(
                index=0,
                delta=ChatContentDeltaEventDelta(
                    message=ChatContentDeltaEventDeltaMessage(
                        content=ChatContentDeltaEventDeltaMessageContent(text='hello')
                    )
                ),
            )
            pulling.set()
            await anyio.sleep_forever()
        finally:
            closed.set()

    stream = source()

    def chat_stream(**_kwargs: object) -> AsyncIterator[V2ChatStreamResponse]:
        return stream

    client = AsyncClientV2(api_key='test')
    monkeypatch.setattr(client, 'chat_stream', chat_stream)
    m = CohereModel('command-r7b-12-2024', provider=CohereProvider(cohere_client=client))

    async def consume(response: StreamedResponse):
        async for _ in response:
            pass

    async with anyio.create_task_group() as group:
        async with m.request_stream(
            [ModelRequest(parts=[UserPromptPart('hello')])], None, ModelRequestParameters()
        ) as response:
            # Keep the source open so context exit exercises cleanup.
            async for _ in response:  # pragma: no branch
                break
            if active_pull:
                group.start_soon(consume, response)
                with anyio.fail_after(10):
                    await pulling.wait()

    assert closed.is_set()


@pytest.mark.parametrize('index', [None, 0])
async def test_stream_content_index(allow_model_requests: None, index: int | None):
    """The SDK allows an absent index; consecutive deltas must still share a part."""
    events = _text_stream_events(['hello', ' world'])
    for event in events:
        if isinstance(event, ContentDeltaV2ChatStreamResponse):
            event.index = index
    client = MockAsyncClientV2.create_stream_mock(events)
    model = CohereModel('command-r7b-12-2024', provider=CohereProvider(cohere_client=client))
    async with Agent(model).run_stream('hello') as result:
        assert await result.get_output() == 'hello world'
    assert result.response.parts == [TextPart('hello world')]


@pytest.mark.parametrize(
    'reported, has_tokens, expected',
    [
        (False, False, RequestUsage(unmeasured_requests=1)),
        (True, False, RequestUsage()),
        (True, True, RequestUsage(input_tokens=2, output_tokens=3)),
    ],
)
async def test_stream_usage(allow_model_requests: None, reported: bool, has_tokens: bool, expected: RequestUsage):
    """Missing usage cannot be reliably requested from the real API."""
    if not reported:
        reported_usage = None
    elif has_tokens:
        reported_usage = Usage(tokens=UsageTokens(input_tokens=2, output_tokens=3))
    else:
        reported_usage = Usage()
    events = _text_stream_events(['hello'])
    events[-1] = MessageEndV2ChatStreamResponse(
        delta=ChatMessageEndEventDelta(finish_reason='MAX_TOKENS', usage=reported_usage)
    )
    client = MockAsyncClientV2.create_stream_mock(events)
    model = CohereModel('command-r7b-12-2024', provider=CohereProvider(cohere_client=client))
    async with model.request_stream([], None, ModelRequestParameters()) as response:
        async for _ in response:
            pass
    assert response.get().usage == expected
    assert response.finish_reason == 'length'
    assert response.provider_details == {'finish_reason': 'MAX_TOKENS'}
    assert response.get().state == 'complete'


@pytest.mark.vcr(additional_matchers=['body'])
async def test_stream_text_with_vcr(allow_model_requests: None, co_api_key: str):
    model = CohereModel('command-r7b-12-2024', provider=CohereProvider(api_key=co_api_key))
    async with Agent(model).run_stream('Say hello in one short sentence.') as result:
        chunks = [text async for text in result.stream_text(delta=True, debounce_by=None)]
        assert ''.join(chunks) == await result.get_output()
    assert result.response == snapshot(
        ModelResponse(
            parts=[TextPart(content='Hello!')],
            usage=RequestUsage(
                details={'input_tokens': 7, 'output_tokens': 2},
                input_tokens=502,
                output_tokens=5,
                cache_read_tokens=480,
                cost=Decimal('0.000019575'),
            ),
            model_name='command-r7b-12-2024',
            model_id='cohere:command-r7b-12-2024',
            timestamp=IsDatetime(),
            provider_name='cohere',
            provider_url='https://api.cohere.com',
            provider_details={'finish_reason': 'COMPLETE'},
            provider_response_id='34f67179-e015-4e1f-ab0a-7dff75044872',
            finish_reason='stop',
        )
    )


@pytest.mark.vcr(additional_matchers=['body'])
async def test_stream_tool_with_vcr(allow_model_requests: None, co_api_key: str):
    """The streamed `tool_plan` lands in history and goes back as `tool_plan` beside its tool call.

    The follow-up body is read off the wire with a request hook, which fires on replay too. `CohereProvider` takes a
    legacy `httpx.AsyncClient`, so the shared `request_capture` fixture, an `httpx2` client, can't be injected.
    """
    sent: list[httpx.Request] = []

    async def record(request: httpx.Request) -> None:
        sent.append(request)

    http_client = httpx.AsyncClient(event_hooks={'request': [record]})
    model = CohereModel('command-r7b-12-2024', provider=CohereProvider(api_key=co_api_key, http_client=http_client))
    agent = Agent(model)
    calls: list[str] = []

    @agent.tool_plain
    async def get_temperature(city: str) -> str:
        """Get the current temperature in a city."""
        calls.append(city)
        return '24 degrees Celsius'

    async with agent.run_stream(
        'Use get_temperature to find the temperature in Paris, then report the result.'
    ) as result:
        assert await result.get_output() == 'The temperature in Paris is 24 degrees Celsius.'
    assert calls == ['Paris']
    assert result.all_messages() == snapshot(
        [
            ModelRequest(
                parts=[
                    UserPromptPart(
                        content='Use get_temperature to find the temperature in Paris, then report the result.',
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
                        content='I will use the get_temperature tool to find the temperature in Paris.',
                        provider_name='cohere',
                        provider_details={'tool_plan': True},
                    ),
                    ToolCallPart(
                        tool_name='get_temperature',
                        args='{"city": "Paris"}',
                        tool_call_id=IsStr(),
                    ),
                ],
                usage=RequestUsage(
                    details={'input_tokens': 50, 'output_tokens': 23},
                    input_tokens=1450,
                    output_tokens=53,
                    cache_read_tokens=1024,
                    cost=Decimal('0.000062325'),
                ),
                model_name='command-r7b-12-2024',
                model_id='cohere:command-r7b-12-2024',
                timestamp=IsDatetime(),
                provider_name='cohere',
                provider_url='https://api.cohere.com',
                provider_details={'finish_reason': 'TOOL_CALL'},
                provider_response_id='9c122db1-c91a-4802-b8e3-f3ae2738db8f',
                finish_reason='tool_call',
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
            ModelRequest(
                parts=[
                    ToolReturnPart(
                        tool_name='get_temperature',
                        content='24 degrees Celsius',
                        tool_call_id=IsStr(),
                        timestamp=IsDatetime(),
                    )
                ],
                timestamp=IsDatetime(),
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
            ModelResponse(
                parts=[TextPart(content='The temperature in Paris is 24 degrees Celsius.')],
                usage=RequestUsage(
                    details={'input_tokens': 72, 'output_tokens': 11},
                    input_tokens=1555,
                    output_tokens=23,
                    cache_read_tokens=1488,
                    cost=Decimal('0.0000617625'),
                ),
                model_name='command-r7b-12-2024',
                model_id='cohere:command-r7b-12-2024',
                timestamp=IsDatetime(),
                provider_name='cohere',
                provider_url='https://api.cohere.com',
                provider_details={'finish_reason': 'COMPLETE'},
                provider_response_id='cbdf0fda-9519-4780-801d-16eed5b1a671',
                finish_reason='stop',
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
        ]
    )
    assert result.usage == snapshot(
        RunUsage(
            details={'input_tokens': 122, 'output_tokens': 34},
            output_tokens=76,
            cache_read_tokens=2512,
            input_tokens=3005,
            cost=Decimal('0.0001240875'),
            requests=2,
            tool_calls=1,
        )
    )
    assert json.loads(sent[1].content)['messages'][1] == snapshot(
        {
            'role': 'assistant',
            'tool_calls': [
                {
                    'id': IsStr(),
                    'type': 'function',
                    'function': {'name': 'get_temperature', 'arguments': '{"city":"Paris"}'},
                }
            ],
            'tool_plan': 'I will use the get_temperature tool to find the temperature in Paris.',
        }
    )


@pytest.mark.vcr(additional_matchers=['body'])
async def test_tool_plan_captured_and_replayed_non_streamed(allow_model_requests: None, co_api_key: str):
    """A non-streamed `tool_plan` lands in history and goes back as `tool_plan` beside its tool call.

    The follow-up body is read off the wire with a request hook, which fires on replay too. `CohereProvider` takes a
    legacy `httpx.AsyncClient`, so the shared `request_capture` fixture, an `httpx2` client, can't be injected.
    """
    sent: list[httpx.Request] = []

    async def record(request: httpx.Request) -> None:
        sent.append(request)

    http_client = httpx.AsyncClient(event_hooks={'request': [record]})
    model = CohereModel('command-r7b-12-2024', provider=CohereProvider(api_key=co_api_key, http_client=http_client))
    agent = Agent(model)

    @agent.tool_plain
    def get_temperature(city: str) -> str:
        """Get the current temperature in a city."""
        return '24 degrees Celsius'

    result = await agent.run('Use get_temperature to find the temperature in Paris, then report the result.')

    assert result.all_messages()[1].parts == snapshot(
        [
            ThinkingPart(
                content='I will use the get_temperature tool to find the temperature in Paris.',
                provider_name='cohere',
                provider_details={'tool_plan': True},
            ),
            ToolCallPart(
                tool_name='get_temperature', args='{"city":"Paris"}', tool_call_id='get_temperature_k7d4nf42pe3e'
            ),
        ]
    )
    assert json.loads(sent[1].content)['messages'][1] == snapshot(
        {
            'role': 'assistant',
            'tool_calls': [
                {
                    'id': 'get_temperature_k7d4nf42pe3e',
                    'type': 'function',
                    'function': {'name': 'get_temperature', 'arguments': '{"city":"Paris"}'},
                }
            ],
            'tool_plan': 'I will use the get_temperature tool to find the temperature in Paris.',
        }
    )


ROLL_DIE_CALL = ToolCallPart(tool_name='roll_die', args='{}', tool_call_id='roll_die_1')
ROLL_DIE_CALL_JSON: dict[str, object] = {
    'id': 'roll_die_1',
    'type': 'function',
    'function': {'name': 'roll_die', 'arguments': '{}'},
}
ROLL_DIE_RETURN = ModelRequest(parts=[ToolReturnPart(tool_name='roll_die', content='4', tool_call_id='roll_die_1')])


@pytest.mark.parametrize(
    'response_parts,follow_up,expected',
    [
        pytest.param(
            [
                ThinkingPart(
                    content='I will roll the die.', provider_name='cohere', provider_details={'tool_plan': True}
                ),
                ROLL_DIE_CALL,
            ],
            ROLL_DIE_RETURN,
            snapshot(
                {
                    'role': 'assistant',
                    'tool_calls': [ROLL_DIE_CALL_JSON],
                    'tool_plan': 'I will roll the die.',
                }
            ),
            id='own-tool-plan',
        ),
        pytest.param(
            [ThinkingPart(content='Let me reason.', signature='sig', provider_name='anthropic'), ROLL_DIE_CALL],
            ROLL_DIE_RETURN,
            snapshot(
                {
                    'role': 'assistant',
                    'content': [{'type': 'thinking', 'thinking': 'Let me reason.'}],
                    'tool_calls': [ROLL_DIE_CALL_JSON],
                }
            ),
            id='foreign-thinking',
        ),
        pytest.param(
            [ThinkingPart(content='Reasoning trace.'), ROLL_DIE_CALL],
            ROLL_DIE_RETURN,
            snapshot(
                {
                    'role': 'assistant',
                    'content': [{'type': 'thinking', 'thinking': 'Reasoning trace.'}],
                    'tool_calls': [ROLL_DIE_CALL_JSON],
                }
            ),
            id='cohere-reasoning',
        ),
        pytest.param(
            [ThinkingPart(content='first'), ThinkingPart(content='second'), ROLL_DIE_CALL],
            ROLL_DIE_RETURN,
            snapshot(
                {
                    'role': 'assistant',
                    'content': [{'type': 'thinking', 'thinking': 'first\n\nsecond'}],
                    'tool_calls': [ROLL_DIE_CALL_JSON],
                }
            ),
            id='two-thinking-parts',
        ),
        pytest.param(
            [
                ThinkingPart(
                    content='I will roll the die.', provider_name='openai', provider_details={'tool_plan': True}
                ),
                ROLL_DIE_CALL,
            ],
            ROLL_DIE_RETURN,
            snapshot(
                {
                    'role': 'assistant',
                    'content': [{'type': 'thinking', 'thinking': 'I will roll the die.'}],
                    'tool_calls': [ROLL_DIE_CALL_JSON],
                }
            ),
            id='foreign-tool-plan-marker',
        ),
        pytest.param(
            [
                ThinkingPart(
                    content='I will roll the die.', provider_name='cohere', provider_details={'tool_plan': 'yes'}
                ),
                ROLL_DIE_CALL,
            ],
            ROLL_DIE_RETURN,
            snapshot(
                {
                    'role': 'assistant',
                    'content': [{'type': 'thinking', 'thinking': 'I will roll the die.'}],
                    'tool_calls': [ROLL_DIE_CALL_JSON],
                }
            ),
            id='malformed-tool-plan-marker',
        ),
        pytest.param(
            [
                ThinkingPart(
                    content='I will roll the die.', provider_name='cohere', provider_details={'tool_plan': True}
                ),
                TextPart('No die.'),
            ],
            ModelRequest.user_text_prompt('Try again.'),
            snapshot(
                {
                    'role': 'assistant',
                    'content': [
                        {'type': 'thinking', 'thinking': 'I will roll the die.'},
                        {'type': 'text', 'text': 'No die.'},
                    ],
                }
            ),
            id='tool-plan-without-tool-call',
        ),
    ],
)
async def test_thinking_replayed_as_tool_plan_only_for_own_plan_with_tool_calls(
    allow_model_requests: None,
    response_parts: list[ThinkingPart | TextPart | ToolCallPart],
    follow_up: ModelRequest,
    expected: dict[str, object],
):
    """Only Cohere's own tagged plan, beside tool calls, goes back as `tool_plan`; other thinking keeps its mapping.

    Not a VCR test: each case hand-builds a history to reach one mapping branch, which no recording holds, so a mock
    transport answers and reads the outgoing JSON.
    The history is dumped and loaded first, pinning the stored `provider_name` and `provider_details` the replay reads.
    """
    sent: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        sent.append(request)
        return httpx.Response(
            200,
            json={
                'id': 'resp-1',
                'finish_reason': 'COMPLETE',
                'message': {'role': 'assistant', 'content': [{'type': 'text', 'text': 'Done.'}]},
                'usage': {'tokens': {'input_tokens': 10, 'output_tokens': 5}},
            },
        )

    http_client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    agent = Agent(CohereModel('command-a-03-2025', provider=CohereProvider(api_key='test', http_client=http_client)))

    history: list[ModelMessage] = [
        ModelRequest.user_text_prompt('Roll a die.'),
        ModelResponse(parts=response_parts),
        follow_up,
    ]
    stored = ModelMessagesTypeAdapter.validate_json(ModelMessagesTypeAdapter.dump_json(history))
    await agent.run(message_history=stored)

    assert json.loads(sent[0].content)['messages'][1] == expected


@pytest.mark.vcr(additional_matchers=['body'])
async def test_stream_thinking_with_vcr(allow_model_requests: None, co_api_key: str):
    model = CohereModel('command-a-reasoning-08-2025', provider=CohereProvider(api_key=co_api_key))
    async with Agent(model, model_settings=ModelSettings(thinking=True)).run_stream(
        'What is 17 times 19? Give just the answer.'
    ) as result:
        async for _ in result.stream_response(debounce_by=None):
            pass
        assert await result.get_output() == '323'
    assert result.response == snapshot(
        ModelResponse(
            parts=[
                ThinkingPart(
                    content="""\
Okay, so I need to figure out what 17 times 19 is. Let me think. Hmm, multiplying two numbers that are both close to 20. Wait, 17 is 3 less than 20, and 19 is 1 less than 20. Maybe there's a trick here.

Alternatively, I can just do the multiplication the standard way. Let's try that first. 17 times 19. Break it down: 17 times 10 is 170, and 17 times 9 is 153. Then add them together. 170 + 153. Let me add those. 170 + 150 is 320, and then +3 more is 323. So is that right? Wait, 17*19=323? Let me check another way to be sure.

Another method: using the difference of squares. Since 17 and 19 are both around 18. Wait, 17 is 18-1 and 19 is 18+1. So (18-1)(18+1) = 18² -1². That would be 324 -1 = 323. Oh, same answer. So that confirms it. So 17*19 is 323. Hmm, that seems correct. Let me verify once more with another approach.

Alternatively, 17*20 is 340, right? Because 17*20 is 340. But since 19 is one less than 20, subtract 17 from 340. So 340 -17 = 323. Yep, same result. Okay, so all three methods give me 323. I think that's the right answer. So the answer is 323.\
"""
                ),
                TextPart(content='323'),
            ],
            usage=RequestUsage(
                details={'input_tokens': 15, 'output_tokens': 431},
                input_tokens=1401,
                output_tokens=447,
                cache_read_tokens=1344,
            ),
            model_name='command-a-reasoning-08-2025',
            model_id='cohere:command-a-reasoning-08-2025',
            timestamp=IsDatetime(),
            provider_name='cohere',
            provider_url='https://api.cohere.com',
            provider_details={'finish_reason': 'COMPLETE'},
            provider_response_id='f2cbfb06-b80d-4de1-9207-45bfafacdb51',
            finish_reason='stop',
        )
    )


class SimpleOutput(BaseModel):
    name: str


async def test_native_output_sends_response_format(allow_model_requests: None):
    c = completion_message(
        AssistantMessageResponse(
            content=[TextAssistantMessageResponseContentItem(text='{"name": "Sam"}')],
            role='assistant',
        )
    )
    mock_client = MockAsyncClientV2.create_mock(c)
    m = CohereModel('command-a-03-2025', provider=CohereProvider(cohere_client=mock_client))
    agent = Agent(m, output_type=NativeOutput(SimpleOutput))
    result = await agent.run('Hello')
    assert result.output == SimpleOutput(name='Sam')
    chat_kwargs = cast(MockAsyncClientV2, mock_client).chat_kwargs[0]
    assert chat_kwargs['response_format']['type'] == 'json_object'
    assert chat_kwargs['response_format']['json_schema']['type'] == 'object'


async def test_native_output_with_tools_sends_response_format(allow_model_requests: None):
    c = completion_message(
        AssistantMessageResponse(
            content=[TextAssistantMessageResponseContentItem(text='{"name": "Sam"}')],
            role='assistant',
        )
    )
    mock_client = MockAsyncClientV2.create_mock(c)
    m = CohereModel('command-a-03-2025', provider=CohereProvider(cohere_client=mock_client))
    agent = Agent(m, output_type=NativeOutput(SimpleOutput))

    @agent.tool_plain
    async def get_location(loc_name: str) -> str:
        return json.dumps({'lat': 51, 'lng': 0})  # pragma: no cover

    await agent.run('Hello')
    chat_kwargs = cast(MockAsyncClientV2, mock_client).chat_kwargs[0]
    assert chat_kwargs['response_format']['type'] == 'json_object'
    assert len(chat_kwargs['tools']) == 1


def test_native_output_transformer_rewrites_rejected_keywords():
    schema = {
        'type': 'object',
        'properties': {
            'value': {'oneOf': [{'type': 'string'}, {'type': 'integer', 'minimum': 0}]},
            'nested': {'allOf': [{'type': 'object', 'properties': {'x': {'type': 'string'}}}]},
        },
        'required': ['value', 'nested'],
    }
    result = _CohereJsonSchemaTransformer(schema, prefer_inlined_defs=True).walk()
    assert result == snapshot(
        {
            'type': 'object',
            'properties': {
                'value': {
                    'anyOf': [
                        {'type': 'string'},
                        {'type': 'integer', 'description': 'Enforced client-side, not by the API: `minimum`: 0'},
                    ]
                },
                'nested': {'type': 'object', 'properties': {'x': {'type': 'string'}}},
            },
            'required': ['value', 'nested'],
        }
    )


async def test_prompted_output_sends_json_object_response_format(allow_model_requests: None):
    c = completion_message(
        AssistantMessageResponse(
            content=[TextAssistantMessageResponseContentItem(text='{"name": "Sam"}')],
            role='assistant',
        )
    )
    mock_client = MockAsyncClientV2.create_mock(c)
    m = CohereModel('command-a-03-2025', provider=CohereProvider(cohere_client=mock_client))
    agent = Agent(m, output_type=PromptedOutput(SimpleOutput))
    result = await agent.run('Hello')
    assert result.output == SimpleOutput(name='Sam')
    assert cast(MockAsyncClientV2, mock_client).chat_kwargs[0]['response_format'] == {'type': 'json_object'}


async def test_tool_output_omits_response_format(allow_model_requests: None):
    c = completion_message(
        AssistantMessageResponse(
            content=[TextAssistantMessageResponseContentItem(text='hi')],
            role='assistant',
        )
    )
    mock_client = MockAsyncClientV2.create_mock(c)
    m = CohereModel('command-a-03-2025', provider=CohereProvider(cohere_client=mock_client))
    await Agent(m).run('Hello')
    assert 'response_format' not in cast(MockAsyncClientV2, mock_client).chat_kwargs[0]


def test_native_output_transformer_merges_descriptions():
    schema = {
        'type': 'object',
        'properties': {
            'a': {'type': 'string', 'description': 'Outer.', 'allOf': [{'description': 'Inner.', 'minLength': 2}]},
            'b': {'type': 'string', 'allOf': [{'description': 'Only inner.'}]},
            'c': {'type': 'integer', 'description': 'Count.', 'minimum': 1},
            'd': {'type': 'string', 'allOf': [{'enum': ['x', 'y']}]},
        },
    }
    result = _CohereJsonSchemaTransformer(schema, prefer_inlined_defs=True).walk()
    assert result == snapshot(
        {
            'type': 'object',
            'properties': {
                'a': {
                    'description': 'Outer. Inner. (enforced client-side, not by the API: `minLength`: 2)',
                    'type': 'string',
                },
                'b': {'description': 'Only inner.', 'type': 'string'},
                'c': {
                    'type': 'integer',
                    'description': 'Count. (enforced client-side, not by the API: `minimum`: 1)',
                },
                'd': {'type': 'string', 'enum': ['x', 'y']},
            },
        }
    )


def test_native_output_transformer_keeps_unsafe_all_of():
    """`allOf` is kept when inlining would drop or overwrite constraints."""
    schema = {
        'type': 'object',
        'properties': {
            'never': {'allOf': [False]},
            'conflict': {'type': 'object', 'properties': {'a': {'type': 'string'}}, 'allOf': [{'type': 'object'}]},
        },
    }
    result = _CohereJsonSchemaTransformer(schema, prefer_inlined_defs=True).walk()
    assert result['properties']['never'] == {'allOf': [False]}
    assert result['properties']['conflict']['allOf'] == [{'type': 'object'}]


async def test_native_output_unsupported_model_id_raises_user_error(allow_model_requests: None):
    m = CohereModel('command-r-08-2024', provider=CohereProvider(api_key='foobar'))
    agent = Agent(m, output_type=NativeOutput(SimpleOutput))
    with pytest.raises(UserError, match='Native structured output is not supported'):
        await agent.run('Hello')


FINISH_REASON_CASES: list[tuple[cohere.ChatFinishReason, FinishReason]] = [
    ('COMPLETE', 'stop'),
    ('STOP_SEQUENCE', 'stop'),
    ('MAX_TOKENS', 'length'),
    ('TOOL_CALL', 'tool_call'),
    ('ERROR', 'error'),
    ('TIMEOUT', 'error'),
]


def test_finish_reason_cases_cover_sdk_literal():
    """Fails when the SDK adds a `ChatFinishReason` value that `FINISH_REASON_CASES` doesn't pin.

    The SDK types it as `Literal[...] | Any`, so pyright can't flag a value missing from the model's mapping.
    """
    sdk_literal, _ = get_args(cohere.ChatFinishReason)
    assert set(get_args(sdk_literal)) <= {finish_reason for finish_reason, _ in FINISH_REASON_CASES}


@pytest.mark.parametrize(('finish_reason', 'expected'), FINISH_REASON_CASES)
def test_finish_reason_map_covers_all_sdk_values(
    finish_reason: cohere.ChatFinishReason, expected: FinishReason, allow_model_requests: None
):
    """Every `ChatFinishReason` value the SDK defines normalizes without dropping the raw value.

    The mock reaches finish reasons such as `TIMEOUT` and `ERROR`, which a VCR response cannot reliably trigger.
    """
    c = ChatResponse(
        id='123',
        finish_reason=finish_reason,
        message=AssistantMessageResponse(
            content=[TextAssistantMessageResponseContentItem(text='world')],
            role='assistant',
        ),
    )
    mock_client = MockAsyncClientV2.create_mock(c)
    m = CohereModel('command-r7b-12-2024', provider=CohereProvider(cohere_client=mock_client))
    agent = Agent(m)

    result = agent.run_sync('hello')

    response = result.all_messages()[-1]
    assert isinstance(response, ModelResponse)
    assert response.finish_reason == expected
    assert response.provider_details == {'finish_reason': finish_reason}
