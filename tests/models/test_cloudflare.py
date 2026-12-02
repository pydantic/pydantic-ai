"""Recorded Workers AI chat contracts through the public Agent interface."""

import os
from dataclasses import dataclass
from decimal import Decimal

import pytest

from pydantic_ai import (
    Agent,
    BinaryContent,
    ModelRequest,
    ModelResponse,
    NativeOutput,
    RequestUsage,
    RunUsage,
    TextPart,
    ToolCallPart,
    ToolReturnPart,
    UserPromptPart,
)
from pydantic_ai.exceptions import ModelFeatureUnsupportedError, UserError
from pydantic_ai.models import infer_model
from pydantic_ai.providers.cloudflare import CloudflareProvider

from .._inline_snapshot import snapshot
from ..conftest import IsDatetime, IsStr, RequestCapture, try_import

with try_import() as imports_successful:
    from pydantic_ai.models.cloudflare import CloudflareChatModel

pytestmark = [
    pytest.mark.usefixtures('allow_model_requests'),
    pytest.mark.skipif(not imports_successful(), reason='OpenAI SDK not installed'),
    pytest.mark.vcr,
]


@pytest.fixture
def cloudflare_provider(request_capture: RequestCapture) -> CloudflareProvider:
    return CloudflareProvider(
        api_key=os.getenv('CLOUDFLARE_API_TOKEN', 'test-token'),
        account_id=os.getenv('CLOUDFLARE_ACCOUNT_ID', 'test-account'),
        http_client=request_capture.client,
    )


@dataclass
class ExpectedChat:
    output: str
    input_tokens: int
    output_tokens: int


EXPECTED_CHATS: dict[tuple[str, bool], ExpectedChat] = {
    ('@cf/meta/llama-4-scout-17b-16e-instruct', False): ExpectedChat('Hi', 22, 2),
    ('@cf/meta/llama-4-scout-17b-16e-instruct', True): ExpectedChat('Hi', 22, 2),
    ('@cf/openai/gpt-oss-20b', False): ExpectedChat('Hi!', 80, 56),
    ('@cf/openai/gpt-oss-20b', True): ExpectedChat('Hello!', 80, 82),
}


@pytest.mark.parametrize('stream', [False, True])
@pytest.mark.parametrize(
    'model_name',
    [
        '@cf/meta/llama-4-scout-17b-16e-instruct',
        '@cf/openai/gpt-oss-20b',
    ],
)
async def test_chat(
    model_name: str, stream: bool, cloudflare_provider: CloudflareProvider, request_capture: RequestCapture
):
    model = infer_model(f'cloudflare:{model_name}', provider_factory=lambda _: cloudflare_provider)
    assert isinstance(model, CloudflareChatModel)
    agent = Agent(model, instructions='Reply with one short greeting.')
    if stream:
        async with agent.run_stream('Hello') as run:
            output = await run.get_output()
            usage = run.usage
    else:
        result = await agent.run('Hello')
        output = result.output
        usage = result.usage
    assert ExpectedChat(output, usage.input_tokens, usage.output_tokens) == EXPECTED_CHATS[model_name, stream]
    assert request_capture.body('/chat/completions')['model'] == model_name
    assert request_capture.body('/chat/completions')['stream'] is stream


async def test_tool_roundtrip(cloudflare_provider: CloudflareProvider, request_capture: RequestCapture):
    agent = Agent(CloudflareChatModel('@cf/meta/llama-4-scout-17b-16e-instruct', provider=cloudflare_provider))

    @agent.tool_plain
    def lookup_order(order_id: str) -> str:
        """Look up an order's shipping status."""
        assert order_id == 'A123'
        return 'dispatched'

    result = await agent.run('Use lookup_order to find the shipping status of order A123. Report the result.')

    assert request_capture.bodies('/chat/completions') == snapshot(
        [
            {
                'model': '@cf/meta/llama-4-scout-17b-16e-instruct',
                'stream': False,
                'messages': [
                    {
                        'role': 'user',
                        'content': 'Use lookup_order to find the shipping status of order A123. Report the result.',
                    }
                ],
                'tool_choice': 'auto',
                'tools': [
                    {
                        'type': 'function',
                        'function': {
                            'name': 'lookup_order',
                            'description': "Look up an order's shipping status.",
                            'parameters': {
                                'additionalProperties': False,
                                'properties': {'order_id': {'type': 'string'}},
                                'required': ['order_id'],
                                'type': 'object',
                            },
                        },
                    }
                ],
            },
            {
                'model': '@cf/meta/llama-4-scout-17b-16e-instruct',
                'stream': False,
                'messages': [
                    {
                        'role': 'user',
                        'content': 'Use lookup_order to find the shipping status of order A123. Report the result.',
                    },
                    {
                        'role': 'assistant',
                        'content': None,
                        'tool_calls': [
                            {
                                'id': 'call_1792685139625',
                                'type': 'function',
                                'function': {'name': 'lookup_order', 'arguments': '{"order_id":"A123"}'},
                            }
                        ],
                    },
                    {'role': 'tool', 'tool_call_id': 'call_1792685139625', 'content': 'dispatched'},
                ],
                'tool_choice': 'auto',
                'tools': [
                    {
                        'type': 'function',
                        'function': {
                            'name': 'lookup_order',
                            'description': "Look up an order's shipping status.",
                            'parameters': {
                                'additionalProperties': False,
                                'properties': {'order_id': {'type': 'string'}},
                                'required': ['order_id'],
                                'type': 'object',
                            },
                        },
                    }
                ],
            },
        ]
    )
    assert result.all_messages() == snapshot(
        [
            ModelRequest(
                parts=[
                    UserPromptPart(
                        content='Use lookup_order to find the shipping status of order A123. Report the result.',
                        timestamp=IsDatetime(),
                    )
                ],
                timestamp=IsDatetime(),
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
            ModelResponse(
                parts=[
                    ToolCallPart(
                        tool_name='lookup_order', args='{"order_id":"A123"}', tool_call_id='call_1792685139625'
                    )
                ],
                usage=RequestUsage(input_tokens=637, output_tokens=10, cost=Decimal('0.00018049')),
                model_name='@cf/meta/llama-4-scout-17b-16e-instruct',
                model_id='cloudflare:@cf/meta/llama-4-scout-17b-16e-instruct',
                timestamp=IsDatetime(),
                provider_name='cloudflare',
                provider_url='https://api.cloudflare.com/client/v4/accounts/test-account/ai/v1',
                provider_details={'finish_reason': 'tool_calls', 'timestamp': IsDatetime()},
                provider_response_id='id-1792685139625',
                finish_reason='tool_call',
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
            ModelRequest(
                parts=[
                    ToolReturnPart(
                        tool_name='lookup_order',
                        content='dispatched',
                        tool_call_id='call_1792685139625',
                        timestamp=IsDatetime(),
                    )
                ],
                timestamp=IsDatetime(),
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
            ModelResponse(
                parts=[TextPart(content='The order A123 has been dispatched.')],
                usage=RequestUsage(input_tokens=661, output_tokens=9, cost=Decimal('0.00018612')),
                model_name='@cf/meta/llama-4-scout-17b-16e-instruct',
                model_id='cloudflare:@cf/meta/llama-4-scout-17b-16e-instruct',
                timestamp=IsDatetime(),
                provider_name='cloudflare',
                provider_url='https://api.cloudflare.com/client/v4/accounts/test-account/ai/v1',
                provider_details={'finish_reason': 'stop', 'timestamp': IsDatetime()},
                provider_response_id='id-1792685140429',
                finish_reason='stop',
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
        ]
    )


async def test_unlisted_model_rejects_tool_output(
    cloudflare_provider: CloudflareProvider, request_capture: RequestCapture
):
    """An unlisted model is accepted, but not assumed to support tool output."""
    model = infer_model('cloudflare:@cf/example/new-model', provider_factory=lambda _: cloudflare_provider)
    agent = Agent(model, output_type=bool)

    with pytest.raises(ModelFeatureUnsupportedError, match='Tool output is not supported by this model'):
        await agent.run('Production is down; all API calls return 503.')
    assert request_capture.paths == []


async def test_document_input_rejected(cloudflare_provider: CloudflareProvider, request_capture: RequestCapture):
    """A PDF prompt raises before anything is sent, as the profile says documents are unsupported."""
    model = CloudflareChatModel('@cf/meta/llama-4-scout-17b-16e-instruct', provider=cloudflare_provider)
    agent = Agent(model)
    pdf = BinaryContent(data=b'%PDF-1.4 test', media_type='application/pdf')

    with pytest.raises(UserError, match="'cloudflare' provider does not support document input"):
        await agent.run(['Summarize this document.', pdf])
    assert request_capture.paths == []


async def test_structured_output(cloudflare_provider: CloudflareProvider, request_capture: RequestCapture):
    agent = Agent(
        CloudflareChatModel('@cf/meta/llama-4-scout-17b-16e-instruct', provider=cloudflare_provider),
        output_type=bool,
        instructions='Return true if the message reports an outage, otherwise false.',
    )
    result = await agent.run('Production is down; all API calls return 503.')

    body = request_capture.body('/chat/completions')
    assert {key: body[key] for key in ('tools', 'tool_choice')} == snapshot(
        {
            'tools': [
                {
                    'type': 'function',
                    'function': {
                        'name': 'final_result',
                        'description': 'The final response which ends this conversation',
                        'parameters': {
                            'properties': {'response': {'type': 'boolean'}},
                            'required': ['response'],
                            'type': 'object',
                        },
                    },
                }
            ],
            'tool_choice': 'required',
        }
    )
    assert result.output is True
    assert result.all_messages() == snapshot(
        [
            ModelRequest(
                parts=[UserPromptPart(content='Production is down; all API calls return 503.', timestamp=IsDatetime())],
                timestamp=IsDatetime(),
                instructions='Return true if the message reports an outage, otherwise false.',
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
            ModelResponse(
                parts=[
                    ToolCallPart(
                        tool_name='final_result',
                        args='{"response":true}',
                        tool_call_id='call_1792685141283',
                        tool_kind='output',
                    )
                ],
                usage=RequestUsage(input_tokens=162, output_tokens=29, cost=Decimal('0.00006839')),
                model_name='@cf/meta/llama-4-scout-17b-16e-instruct',
                model_id='cloudflare:@cf/meta/llama-4-scout-17b-16e-instruct',
                timestamp=IsDatetime(),
                provider_name='cloudflare',
                provider_url='https://api.cloudflare.com/client/v4/accounts/test-account/ai/v1',
                provider_details={'finish_reason': 'tool_calls', 'timestamp': IsDatetime()},
                provider_response_id='id-1792685141283',
                finish_reason='tool_call',
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
            ModelRequest(
                parts=[
                    ToolReturnPart(
                        tool_name='final_result',
                        content='Final result processed.',
                        tool_call_id='call_1792685141283',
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


async def test_vision(
    cloudflare_provider: CloudflareProvider, request_capture: RequestCapture, image_content: BinaryContent
):
    agent = Agent(CloudflareChatModel('@cf/meta/llama-4-scout-17b-16e-instruct', provider=cloudflare_provider))
    result = await agent.run(['Describe this image in one sentence.', image_content])

    assert request_capture.body('/chat/completions')['messages'] == [
        {
            'role': 'user',
            'content': [
                {'type': 'text', 'text': 'Describe this image in one sentence.'},
                {'type': 'image_url', 'image_url': {'url': image_content.data_uri}},
            ],
        }
    ]
    assert result.output == snapshot(
        'The image shows a close-up of a green kiwi that has been cut in half, revealing its vibrant green flesh, tiny black seeds, and fuzzy brown skin.'
    )
    assert result.usage == snapshot(
        RunUsage(input_tokens=744, output_tokens=34, cost=Decimal('0.00022978'), requests=1)
    )


async def test_json_mode(cloudflare_provider: CloudflareProvider, request_capture: RequestCapture):
    model = CloudflareChatModel(
        '@cf/meta/llama-4-scout-17b-16e-instruct',
        provider=cloudflare_provider,
    )
    agent = Agent(model, output_type=NativeOutput(bool))
    result = await agent.run('Return true.')

    assert request_capture.body('/chat/completions') == snapshot(
        {
            'model': '@cf/meta/llama-4-scout-17b-16e-instruct',
            'stream': False,
            'messages': [{'role': 'user', 'content': 'Return true.'}],
            'response_format': {
                'type': 'json_schema',
                'json_schema': {
                    'name': 'bool',
                    'schema': {
                        'properties': {'response': {'type': 'boolean'}},
                        'required': ['response'],
                        'type': 'object',
                    },
                },
            },
        }
    )
    assert result.output is True
    assert result.response.parts == snapshot([TextPart(content='{ "response": true }')])
