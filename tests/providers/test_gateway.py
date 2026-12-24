import json
import os
import re
from dataclasses import dataclass
from decimal import Decimal
from types import SimpleNamespace
from typing import Any, Literal, cast
from unittest.mock import patch
from urllib.parse import urlparse

import httpx
import httpx2
import pytest
from genai_prices import calc_price
from pydantic import JsonValue

from pydantic_ai import (
    Agent,
    CompactionPart,
    ModelMessagesTypeAdapter,
    ModelRequest,
    ModelResponse,
    RequestUsage,
    RunContext,
    UsageLimitExceeded,
    UserError,
)
from pydantic_ai._warnings import PydanticAIDeprecationWarning
from pydantic_ai.capabilities import AbstractCapability, CompactionRequest, CompactionResult, Instrumentation
from pydantic_ai.models import ModelRequestContext, infer_model, infer_model_profile
from pydantic_ai.providers import infer_provider_class
from pydantic_ai.settings import ModelSettings, ThinkingLevel
from pydantic_ai.usage import UsageLimits

from .._inline_snapshot import raises, snapshot
from ..conftest import RequestCapture, TestEnv, try_import

with try_import() as imports_successful:
    from google.genai import Client
    from logfire.testing import CaptureLogfire
    from opentelemetry.sdk.trace import TracerProvider

    from pydantic_ai.models.anthropic import AnthropicModel
    from pydantic_ai.models.bedrock import BedrockConverseModel
    from pydantic_ai.models.google import GoogleModel
    from pydantic_ai.models.groq import GroqModel
    from pydantic_ai.models.openai import OpenAIChatModel, OpenAIResponsesModel
    from pydantic_ai.providers import Provider
    from pydantic_ai.providers._gateway_doubleword import DoublewordGatewayProvider
    from pydantic_ai.providers.anthropic import AnthropicProvider
    from pydantic_ai.providers.bedrock import BedrockProvider
    from pydantic_ai.providers.gateway import (
        _set_google_ws_gateway_auth,  # pyright: ignore[reportPrivateUsage]
        gateway_provider,
        is_gateway_provider,
    )
    from pydantic_ai.providers.google_cloud import GoogleCloudProvider
    from pydantic_ai.providers.groq import GroqProvider
    from pydantic_ai.providers.openai import OpenAIProvider


if not imports_successful():
    pytest.skip('Providers not installed', allow_module_level=True)  # pragma: lax no cover

pytestmark = [pytest.mark.vcr]

# Any URL works here — these tests exercise the explicit `PYDANTIC_AI_GATEWAY_BASE_URL` override path.
GATEWAY_BASE_URL = 'https://gateway.pydantic.dev/proxy'


@pytest.mark.parametrize(
    'provider_name, provider_cls, route',
    [
        # PAIG exposes a single canonical `openai` route; Chat vs Responses is selected by the
        # OpenAI SDK's sub-path (/chat/completions vs /responses), not by the URL prefix.
        ('openai', OpenAIProvider, 'openai'),
        ('openai-chat', OpenAIProvider, 'openai'),
        ('openai-responses', OpenAIProvider, 'openai'),
    ],
)
def test_init_with_base_url(
    provider_name: Literal['openai', 'openai-chat', 'openai-responses'], provider_cls: type[Provider[Any]], route: str
):
    provider = gateway_provider(provider_name, base_url='https://example.com/', api_key='foobar')
    assert isinstance(provider, provider_cls)
    assert provider.base_url == f'https://example.com/{route}/'
    assert provider.client.api_key == 'foobar'
    assert isinstance(provider.client._client, httpx2.AsyncClient)  # pyright: ignore[reportPrivateUsage]


def test_is_gateway_provider():
    assert is_gateway_provider(gateway_provider('openai', api_key='gw-key', base_url=GATEWAY_BASE_URL))
    assert not is_gateway_provider(OpenAIProvider(api_key='k'))


def test_is_gateway_provider_accepts_an_unhashable_provider():
    # A `Provider` is free to be a plain `@dataclass`, which sets `__hash__ = None`. Asking whether one
    # is a gateway provider must answer, not raise out of the set lookup.
    class UnhashableProvider(OpenAIProvider):
        __hash__ = None  # type: ignore[assignment]

    assert not is_gateway_provider(UnhashableProvider(api_key='k'))


def test_gateway_google_sets_static_ws_bearer_auth():
    # Unit (not VCR): the gateway's httpx request hook adds `Authorization: Bearer <key>` to REST calls,
    # but it can't reach the Gemini Live handshake — `google-genai` dials that WebSocket with the
    # `websockets` library, bypassing httpx. So `gateway_provider` sets the bearer as a *static* header on
    # the client's http options at build time (the SDK forwards those to both REST and the WS handshake).
    # This pins that the header lands on the client, since a cassette wouldn't exercise the WS dial.
    provider = gateway_provider('google', api_key='gw-key', base_url=GATEWAY_BASE_URL)
    headers = provider.client._api_client._http_options.headers  # pyright: ignore[reportPrivateUsage]
    assert headers is not None and headers['Authorization'] == 'Bearer gw-key'
    assert isinstance(provider.client._api_client._async_httpx_client, httpx2.AsyncClient)  # pyright: ignore[reportPrivateUsage]


async def test_gateway_google_preserves_caller_owned_httpx2_client():
    async with httpx2.AsyncClient() as http_client:
        provider = gateway_provider('google', http_client=http_client, api_key='gw-key', base_url=GATEWAY_BASE_URL)

        assert provider.client._api_client._async_httpx_client is http_client  # pyright: ignore[reportPrivateUsage]
        async with provider:
            pass
        assert not http_client.is_closed


async def test_gateway_google_recreates_owned_httpx2_client():
    provider = gateway_provider('google', api_key='gw-key', base_url=GATEWAY_BASE_URL)
    first_client = provider.client._api_client._async_httpx_client  # pyright: ignore[reportPrivateUsage]
    assert isinstance(first_client, httpx2.AsyncClient)

    async with provider:
        pass
    assert first_client.is_closed

    async with provider:
        second_client = provider.client._api_client._async_httpx_client  # pyright: ignore[reportPrivateUsage]
        assert isinstance(second_client, httpx2.AsyncClient)
        assert second_client is not first_client
        request = httpx2.Request('GET', provider.base_url)
        for hook in second_client.event_hooks['request']:
            await hook(request)
        assert request.headers['Authorization'] == 'Bearer gw-key'


def test_gateway_google_ws_bearer_auth_skips_unusable_clients():
    # The bearer is set by reaching into the SDK's private http options, so the helper has to tolerate a
    # client that doesn't have them (a fake or a future SDK layout) and must not clobber an
    # `Authorization` header the caller set deliberately. Both cases leave the client untouched.
    class _NoHttpOptions:
        pass

    _set_google_ws_gateway_auth(cast('Client', _NoHttpOptions()), 'gw-key')  # no attribute chain: no-op

    class _Client:
        def __init__(self, headers: dict[str, str]) -> None:
            self._api_client = SimpleNamespace(_http_options=SimpleNamespace(headers=headers))

    preset = {'Authorization': 'Bearer caller-supplied'}
    _set_google_ws_gateway_auth(cast('Client', _Client(preset)), 'gw-key')
    assert preset == {'Authorization': 'Bearer caller-supplied'}

    empty: dict[str, str] = {}
    _set_google_ws_gateway_auth(cast('Client', _Client(empty)), 'gw-key')
    assert empty == {'Authorization': 'Bearer gw-key'}


def test_init_gateway_without_api_key_raises_error(env: TestEnv):
    env.remove('PYDANTIC_AI_GATEWAY_API_KEY')
    env.remove('PAIG_API_KEY')
    env.remove('LOGFIRE_API_KEY')
    with pytest.raises(
        UserError,
        match=re.escape(
            'Set the `PYDANTIC_AI_GATEWAY_API_KEY` environment variable (or `LOGFIRE_API_KEY`, for a Logfire API key'
            ' that names a region and has Gateway access, with `LOGFIRE_BASE_URL` not set) or pass it via'
            ' `gateway_provider(..., api_key=...)` to use the Pydantic AI Gateway provider.'
        ),
    ):
        gateway_provider('openai')


_GATEWAY_ENV = (
    'PYDANTIC_AI_GATEWAY_API_KEY',
    'PAIG_API_KEY',
    'LOGFIRE_API_KEY',
    'PYDANTIC_AI_GATEWAY_BASE_URL',
    'PAIG_BASE_URL',
    'LOGFIRE_BASE_URL',
)


@pytest.mark.parametrize(
    ('variables', 'expected_key'),
    [
        pytest.param({'LOGFIRE_API_KEY': 'pylf_v1_us_logfire'}, 'pylf_v1_us_logfire', id='logfire-only'),
        pytest.param(
            {'PYDANTIC_AI_GATEWAY_API_KEY': 'pylf_v1_eu_gateway', 'LOGFIRE_API_KEY': 'pylf_v1_us_logfire'},
            'pylf_v1_eu_gateway',
            id='gateway-wins',
        ),
        pytest.param(
            {'PAIG_API_KEY': 'pylf_v1_eu_paig', 'LOGFIRE_API_KEY': 'pylf_v1_us_logfire'},
            'pylf_v1_eu_paig',
            id='paig-wins',
        ),
    ],
)
async def test_gateway_api_key_from_environment(
    monkeypatch: pytest.MonkeyPatch, variables: dict[str, str], expected_key: str
):
    """The Gateway key comes from `PYDANTIC_AI_GATEWAY_API_KEY` or `PAIG_API_KEY`, else `LOGFIRE_API_KEY`.

    The key's region still picks the base URL, so a Logfire key reaches its own region's Gateway.
    Unit (not VCR): the claim is which key the request hook puts on the wire and which regional host it
    targets, and a recording of the Gateway's auth wouldn't show the header the hook adds.
    """
    for name in _GATEWAY_ENV:
        monkeypatch.delenv(name, raising=False)
    for name, value in variables.items():
        monkeypatch.setenv(name, value)

    async with httpx2.AsyncClient() as http_client:
        provider = gateway_provider('openai', http_client=http_client)
        request = httpx2.Request('GET', f'{provider.base_url}models')
        for hook in http_client.event_hooks['request']:
            await hook(request)

    assert request.headers['Authorization'] == f'Bearer {expected_key}'
    region = expected_key.split('_')[2]
    assert request.url.host == f'gateway-{region}.pydantic.dev'


async def test_init_with_http_client():
    async with httpx2.AsyncClient() as http_client:
        provider = gateway_provider('openai', http_client=http_client, api_key='foobar', base_url=GATEWAY_BASE_URL)
        assert provider.client._client == http_client  # pyright: ignore[reportPrivateUsage]


async def test_init_with_http_client_preserves_existing_event_hooks():
    # Unit (not VCR): this checks local HTTPX hook merging by inspecting and invoking event hooks directly;
    # cassette playback would not exercise hook ordering or preservation.
    async def existing_request_hook(request: httpx2.Request) -> None:
        request.headers['X-Existing-Request-Hook'] = 'kept'

    async def existing_response_hook(response: httpx2.Response) -> None:
        response.headers['X-Existing-Response-Hook'] = 'kept'

    async with httpx2.AsyncClient(
        event_hooks={'request': [existing_request_hook], 'response': [existing_response_hook]}
    ) as http_client:
        provider = gateway_provider('openai', http_client=http_client, api_key='foobar', base_url=GATEWAY_BASE_URL)
        assert provider.client._client == http_client  # pyright: ignore[reportPrivateUsage]
        assert existing_request_hook in http_client.event_hooks['request']
        assert existing_response_hook in http_client.event_hooks['response']

        request = httpx2.Request('GET', provider.base_url)
        for hook in http_client.event_hooks['request']:
            await hook(request)

        assert request.headers['X-Existing-Request-Hook'] == 'kept'
        assert request.headers['Authorization'] == 'Bearer foobar'

        response = httpx2.Response(200, request=request)
        for hook in http_client.event_hooks['response']:
            await hook(response)

        assert response.headers['X-Existing-Response-Hook'] == 'kept'


async def test_init_with_http_client_replaces_existing_gateway_hook():
    # Unit (not VCR): this checks local HTTPX hook replacement by inspecting and invoking event hooks directly;
    # cassette playback would not exercise Gateway hook deduplication.
    async def existing_request_hook(request: httpx2.Request) -> None:
        request.headers['X-Existing-Request-Hook'] = 'kept'

    async with httpx2.AsyncClient(event_hooks={'request': [existing_request_hook]}) as http_client:
        first_provider = gateway_provider('openai', http_client=http_client, api_key='first', base_url=GATEWAY_BASE_URL)
        second_provider = gateway_provider(
            'openai', http_client=http_client, api_key='second', base_url=GATEWAY_BASE_URL
        )

        assert first_provider.client._client == http_client  # pyright: ignore[reportPrivateUsage]
        assert second_provider.client._client == http_client  # pyright: ignore[reportPrivateUsage]
        assert http_client.event_hooks['request'][0] == existing_request_hook
        assert len(http_client.event_hooks['request']) == 2

        request = httpx2.Request('GET', second_provider.base_url)
        for hook in http_client.event_hooks['request']:
            await hook(request)

        assert request.headers['X-Existing-Request-Hook'] == 'kept'
        assert request.headers['Authorization'] == 'Bearer second'


def _sse(events: list[dict[str, Any]], *, done: bool = False) -> httpx2.Response:
    body = ''.join(f'data: {json.dumps(event)}\n\n' for event in events) + ('data: [DONE]\n\n' if done else '')
    return httpx2.Response(200, headers={'content-type': 'text/event-stream'}, content=body)


def _chat_completion(request: httpx2.Request) -> httpx2.Response:
    """A Chat Completions or Responses reply with usage and no Gateway-reported cost, so the cost is estimated locally."""
    if request.url.path.endswith('/responses/input_tokens'):
        return httpx2.Response(200, json={'object': 'response.input_tokens', 'input_tokens': 100})
    body = json.loads(request.content)
    if request.url.path.endswith('/responses'):
        message: dict[str, Any] = {
            'type': 'message',
            'id': 'msg_1',
            'role': 'assistant',
            'status': 'completed',
            'content': [{'type': 'output_text', 'text': 'Paris.', 'annotations': []}],
        }
        response: dict[str, Any] = {
            'id': 'resp_1',
            'object': 'response',
            'created_at': 0,
            'model': body['model'],
            'status': 'completed',
            'output': [message],
            'parallel_tool_calls': True,
            'tool_choice': 'auto',
            'tools': [],
            'usage': {
                'input_tokens': 100,
                'input_tokens_details': {'cached_tokens': 0},
                'output_tokens': 50,
                'output_tokens_details': {'reasoning_tokens': 0},
                'total_tokens': 150,
            },
        }
        if not body.get('stream'):
            return httpx2.Response(200, json=response)
        created: dict[str, Any] = {**response, 'status': 'in_progress', 'output': [], 'usage': None}
        return _sse(
            [
                {'type': 'response.created', 'sequence_number': 0, 'response': created},
                {
                    'type': 'response.output_item.added',
                    'sequence_number': 1,
                    'output_index': 0,
                    'item': {**message, 'status': 'in_progress', 'content': []},
                },
                {
                    'type': 'response.output_text.delta',
                    'sequence_number': 2,
                    'item_id': 'msg_1',
                    'output_index': 0,
                    'content_index': 0,
                    'delta': 'Paris.',
                    'logprobs': [],
                },
                {'type': 'response.output_item.done', 'sequence_number': 3, 'output_index': 0, 'item': message},
                {'type': 'response.completed', 'sequence_number': 4, 'response': response},
            ]
        )
    message = {'role': 'assistant', 'content': 'Paris.'}
    usage = {'prompt_tokens': 100, 'completion_tokens': 50, 'total_tokens': 150}
    if not body.get('stream'):
        return httpx2.Response(
            200,
            json={
                'id': 'chatcmpl-1',
                'object': 'chat.completion',
                'created': 0,
                'model': body['model'],
                'choices': [{'index': 0, 'message': message, 'finish_reason': 'stop'}],
                'usage': usage,
            },
        )
    chunk = {'id': 'chatcmpl-1', 'object': 'chat.completion.chunk', 'created': 0, 'model': body['model']}
    return _sse(
        [
            {**chunk, 'choices': [{'index': 0, 'delta': message, 'finish_reason': None}]},
            {**chunk, 'choices': [{'index': 0, 'delta': {}, 'finish_reason': 'stop'}], 'usage': usage},
        ],
        done=True,
    )


async def _last_response(
    provider: Provider[Any],
    model_name: str,
    *,
    stream: bool = False,
    model_class: type[OpenAIChatModel] | type[OpenAIResponsesModel] = OpenAIChatModel,
) -> tuple[ModelResponse, Decimal | None]:
    """The run's last response, and for a streamed run the cost `result.usage()` estimated before the run ended."""
    agent = Agent(model_class(model_name, provider=provider), capabilities=[Instrumentation()])
    streamed_cost: Decimal | None = None
    if stream:
        async with agent.run_stream('What is the capital of France?') as result:
            async for _ in result.stream_output(debounce_by=None):
                pass
            streamed_cost = result.usage.cost
        messages = result.all_messages()
    else:
        messages = (await agent.run('What is the capital of France?')).all_messages()
    response = messages[-1]
    assert isinstance(response, ModelResponse)
    return response, streamed_cost


def _request_span_cost(capfire: CaptureLogfire) -> float:
    [span] = [span for span in capfire.exporter.exported_spans_as_dict() if span['name'].startswith('chat ')]
    return span['attributes']['operation.cost']


@pytest.mark.vcr(ignore_hosts=['*'])
@pytest.mark.parametrize(
    'model_class, stream',
    [
        pytest.param(OpenAIChatModel, False, id='chat'),
        pytest.param(OpenAIChatModel, True, id='chat-stream'),
        pytest.param(OpenAIResponsesModel, False, id='responses'),
        pytest.param(OpenAIResponsesModel, True, id='responses-stream'),
    ],
)
async def test_gateway_route_for_another_providers_models_is_priced_as_that_provider(
    allow_model_requests: None,
    capfire: CaptureLogfire,
    model_class: type[OpenAIChatModel] | type[OpenAIResponsesModel],
    stream: bool,
):
    """A response from the OpenAI-compatible `doubleword` route keeps `openai` as its provider, and is priced as Doubleword.

    Not a cassette test: pricing is local, and what matters is what the response records, which any Chat Completions
    or Responses reply shows. `ignore_hosts` lets the request reach the mock transport.
    """
    async with httpx2.AsyncClient(transport=httpx2.MockTransport(_chat_completion)) as http_client:
        provider = gateway_provider('doubleword', http_client=http_client, api_key='gw-key', base_url=GATEWAY_BASE_URL)
        response, streamed_cost = await _last_response(
            provider, 'deepseek-ai/DeepSeek-V4.1-Flash', stream=stream, model_class=model_class
        )

    assert (response.provider_name, response.pricing_provider) == ('openai', 'doubleword')
    price = response.cost()
    assert price.provider.id == 'doubleword'
    assert response.usage.cost == price.total_price > 0
    assert _request_span_cost(capfire) == float(price.total_price)
    # A streamed run's usage is priced the same way before the response reaches history.
    assert streamed_cost == (price.total_price if stream else None)
    # It survives a round-trip through stored history.
    [stored] = ModelMessagesTypeAdapter.validate_python(ModelMessagesTypeAdapter.dump_python([response]))
    assert isinstance(stored, ModelResponse) and stored.pricing_provider == 'doubleword'


@dataclass
class _CompactsOnce(AbstractCapability[Any]):
    """Compacts the history before the first request, reporting the compaction's usage without a cost."""

    usage: RequestUsage

    async def before_model_request(
        self, ctx: RunContext[Any], request_context: ModelRequestContext
    ) -> ModelRequestContext:
        # The run has a single step, so the compaction runs once.
        ctx.request_compaction(reason='threshold')
        return request_context

    async def compact_history(self, ctx: RunContext[Any], request: CompactionRequest) -> CompactionResult:
        part = CompactionPart(content='summary')
        return CompactionResult(
            messages=[ModelRequest(parts=[part]), request.messages[-1]], part=part, handler='h', usage=self.usage
        )


@pytest.mark.vcr(ignore_hosts=['*'])
async def test_gateway_route_prices_counted_input_tokens_as_that_provider(allow_model_requests: None):
    """Tokens counted before a request are priced as Doubleword too, so a `cost_limit` stops the request in time.

    Priced as OpenAI, the counted tokens would have no price, and the request would be sent. Not a cassette test, for
    the same reason as the tests above.
    """
    paths: list[str] = []

    def respond(request: httpx2.Request) -> httpx2.Response:
        paths.append(request.url.path)
        return _chat_completion(request)

    async with httpx2.AsyncClient(transport=httpx2.MockTransport(respond)) as http_client:
        provider = gateway_provider('doubleword', http_client=http_client, api_key='gw-key', base_url=GATEWAY_BASE_URL)
        agent = Agent(OpenAIResponsesModel('deepseek-ai/DeepSeek-V4.1-Flash', provider=provider))
        with pytest.raises(UsageLimitExceeded):
            await agent.run(
                'Hi', usage_limits=UsageLimits(cost_limit=Decimal('0.000000001'), count_tokens_before_request=True)
            )

    assert [path.rsplit('/', 2)[-2:] for path in paths] == [['responses', 'input_tokens']]


@pytest.mark.vcr(ignore_hosts=['*'])
async def test_gateway_route_prices_a_compaction_as_that_provider(allow_model_requests: None):
    """A compaction's usage is priced like a request to the same model, so as Doubleword on the `doubleword` route.

    Not a cassette test, for the same reason as the test above.
    """
    compaction_usage = RequestUsage(input_tokens=1000, output_tokens=100)
    async with httpx2.AsyncClient(transport=httpx2.MockTransport(_chat_completion)) as http_client:
        provider = gateway_provider('doubleword', http_client=http_client, api_key='gw-key', base_url=GATEWAY_BASE_URL)
        model = OpenAIChatModel('deepseek-ai/DeepSeek-V4.1-Flash', provider=provider)
        result = await Agent(model, capabilities=[_CompactsOnce(compaction_usage)]).run('Hi')

    response = result.all_messages()[-1]
    assert isinstance(response, ModelResponse)
    compaction_price = calc_price(compaction_usage, response.model_name or '', provider_id='doubleword').total_price
    assert result.usage.cost == response.cost().total_price + compaction_price


@pytest.mark.vcr(ignore_hosts=['*'])
@pytest.mark.parametrize(
    'upstream, route, model_name, pricing_provider',
    [
        pytest.param('openai', None, 'gpt-5', None, id='openai'),
        pytest.param('openai', 'my-endpoint', 'gpt-5', None, id='openai-custom-route'),
        pytest.param(
            'doubleword', 'my-endpoint', 'deepseek-ai/DeepSeek-V4.1-Flash', 'doubleword', id='doubleword-custom-route'
        ),
    ],
)
async def test_gateway_route_pricing_provider_follows_the_upstream(
    allow_model_requests: None,
    upstream: Literal['openai', 'doubleword'],
    route: str | None,
    model_name: str,
    pricing_provider: str | None,
):
    """Only a route for another provider's models over the OpenAI API names a pricing provider, custom route or not.

    Not a cassette test, for the same reason as the test above.
    """
    async with httpx2.AsyncClient(transport=httpx2.MockTransport(_chat_completion)) as http_client:
        provider = gateway_provider(
            upstream, route=route, http_client=http_client, api_key='gw-key', base_url=GATEWAY_BASE_URL
        )
        response, _ = await _last_response(provider, model_name)

    assert (response.provider_name, response.pricing_provider) == ('openai', pricing_provider)


@pytest.mark.vcr(ignore_hosts=['*'])
@pytest.mark.parametrize('provider_name', ['openai', 'google-cloud', 'anthropic'])
async def test_gateway_hook_only_changes_requests_to_the_gateway(
    provider_name: Literal['openai', 'google-cloud', 'anthropic'],
):
    # Not a cassette test: a caller's client can also send requests to other hosts, and follow a Gateway redirect
    # to one, which cassette playback of Gateway traffic would never exercise. `ignore_hosts` lets the requests
    # reach the mock transport instead of the module's cassette.
    requests: list[httpx2.Request] = []

    def handler(request: httpx2.Request) -> httpx2.Response:
        requests.append(request)
        if request.url.path == '/proxy/redirect':
            return httpx2.Response(307, headers={'Location': 'https://elsewhere.example.com/landing'})
        return httpx2.Response(200)

    async with httpx2.AsyncClient(transport=httpx2.MockTransport(handler), follow_redirects=True) as http_client:
        gateway_provider(provider_name, http_client=http_client, api_key='gw-key', base_url=GATEWAY_BASE_URL)
        with TracerProvider().get_tracer(__name__).start_as_current_span('caller'):
            await http_client.get('https://example.com/data')
            await http_client.get('http://gateway.pydantic.dev/proxy')
            await http_client.get('https://gateway.pydantic.dev:8443/proxy')
            await http_client.get('https://GATEWAY.pydantic.dev:443/proxy/openai/models')
            await http_client.get(f'{GATEWAY_BASE_URL}/redirect')

    # The redirect keeps the Gateway request's `traceparent` because HTTPX copies every header onto a
    # redirect except `Authorization`, which it drops when the scheme, host or port changes.
    assert [(str(r.url), r.headers.get('Authorization'), 'traceparent' in r.headers) for r in requests] == snapshot(
        [
            ('https://example.com/data', None, False),
            ('http://gateway.pydantic.dev/proxy', None, False),
            ('https://gateway.pydantic.dev:8443/proxy', None, False),
            ('https://gateway.pydantic.dev/proxy/openai/models', 'Bearer gw-key', True),
            ('https://gateway.pydantic.dev/proxy/redirect', 'Bearer gw-key', True),
            ('https://elsewhere.example.com/landing', None, True),
        ]
    )


@pytest.mark.parametrize('provider_name', ['openai', 'google-cloud'])
async def test_gateway_provider_hooks_a_caller_owned_legacy_http_client(
    provider_name: Literal['openai', 'google-cloud'],
):
    # Unit (not VCR): the OpenAI and Google routes default to HTTPX2 but still accept the deprecated
    # `httpx.AsyncClient` through v2, and a missing auth hook on it would fail silently (every gateway
    # request 401s) rather than at construction. Invoking the hooks directly pins that they were installed;
    # cassette playback wouldn't exercise hook installation.
    async with httpx.AsyncClient() as http_client:
        with pytest.warns(PydanticAIDeprecationWarning, match=r'`httpx\.AsyncClient` support .* is deprecated'):
            provider = gateway_provider(
                provider_name, http_client=http_client, api_key='gw-key', base_url=GATEWAY_BASE_URL
            )

        request = httpx.Request('GET', provider.base_url)
        for hook in http_client.event_hooks['request']:
            await hook(request)
        assert request.headers['Authorization'] == 'Bearer gw-key'

        async with provider:
            pass
        assert not http_client.is_closed


async def test_non_openai_gateway_provider_recreates_owned_http_client():
    provider = gateway_provider('groq', api_key='foobar', base_url=GATEWAY_BASE_URL)

    async with provider:
        pass
    original_http_client = provider._own_http_client  # pyright: ignore[reportPrivateUsage]

    async with provider:
        pass

    assert provider._own_http_client is not original_http_client  # pyright: ignore[reportPrivateUsage]


async def test_non_openai_gateway_provider_preserves_custom_http_client():
    async with httpx.AsyncClient() as http_client:
        provider = gateway_provider('groq', http_client=http_client, api_key='foobar', base_url=GATEWAY_BASE_URL)

        async with provider:
            pass

        assert not http_client.is_closed


async def test_non_openai_gateway_provider_rejects_httpx2_client():
    async with httpx2.AsyncClient() as http_client:
        with pytest.raises(
            UserError,
            match=re.escape('`httpx2.AsyncClient` is only supported for OpenAI, Google and Anthropic Gateway routes.'),
        ):
            gateway_provider(  # pyright: ignore[reportCallIssue]
                'groq',
                http_client=http_client,  # pyright: ignore[reportArgumentType]
                api_key='foobar',
                base_url=GATEWAY_BASE_URL,
            )


async def test_anthropic_gateway_provider_rejects_legacy_httpx_client():
    async with httpx.AsyncClient() as http_client:
        with pytest.raises(UserError, match=re.escape('The Anthropic Gateway route requires an `httpx2.AsyncClient`.')):
            gateway_provider(  # pyright: ignore[reportCallIssue]
                'anthropic',
                http_client=http_client,  # pyright: ignore[reportArgumentType]
                api_key='foobar',
                base_url=GATEWAY_BASE_URL,
            )


@pytest.fixture
def gateway_api_key():
    return os.getenv('PYDANTIC_AI_GATEWAY_API_KEY', 'test-api-key')


@pytest.fixture(scope='module')
def vcr_config(vcr_config: dict[str, Any]) -> dict[str, Any]:
    """The gateway cassettes were recorded against a local gateway, so localhost traffic must replay."""
    return {**vcr_config, 'ignore_localhost': False}


@patch.dict(
    os.environ, {'PYDANTIC_AI_GATEWAY_API_KEY': 'test-api-key', 'PYDANTIC_AI_GATEWAY_BASE_URL': GATEWAY_BASE_URL}
)
@pytest.mark.parametrize(
    'provider_name, provider_cls, route',
    [
        ('openai', OpenAIProvider, 'openai'),
        ('openai-chat', OpenAIProvider, 'openai'),
        ('openai-responses', OpenAIProvider, 'openai'),
        ('groq', GroqProvider, 'groq'),
        ('google', GoogleCloudProvider, 'google-vertex'),
        ('google-cloud', GoogleCloudProvider, 'google-vertex'),
        ('anthropic', AnthropicProvider, 'anthropic'),
        ('bedrock', BedrockProvider, 'bedrock'),
        ('doubleword', OpenAIProvider, 'doubleword'),
    ],
)
def test_gateway_provider(provider_name: str, provider_cls: type[Provider[Any]], route: str):
    provider = gateway_provider(provider_name)
    assert isinstance(provider, provider_cls)

    # Some providers add a trailing slash, others don't
    assert provider.base_url in (f'{GATEWAY_BASE_URL}/{route}/', f'{GATEWAY_BASE_URL}/{route}')


@patch.dict(
    os.environ, {'PYDANTIC_AI_GATEWAY_API_KEY': 'test-api-key', 'PYDANTIC_AI_GATEWAY_BASE_URL': GATEWAY_BASE_URL}
)
@pytest.mark.parametrize('removed_alias', ['foo', 'google-vertex', 'gemini'])
def test_gateway_provider_unknown(removed_alias: str):
    # `google-vertex` and `gemini` were removed in v2 alongside their bare-prefix counterparts —
    # `gateway/google-vertex:` and `gateway/gemini:` raise the same `UserError` as any other unknown alias.
    with pytest.raises(UserError, match=f'Unknown upstream provider: {removed_alias}'):
        gateway_provider(removed_alias)


async def test_gateway_provider_with_openai(allow_model_requests: None, gateway_api_key: str):
    provider = gateway_provider('openai-chat', api_key=gateway_api_key, base_url='http://localhost:8787')
    model = OpenAIChatModel('gpt-5', provider=provider)
    agent = Agent(model)

    result = await agent.run('What is the capital of France?')
    assert result.output == snapshot('Paris.')
    assert result.usage.cost == snapshot(Decimal('0.00012625'))


async def test_gateway_provider_with_openai_responses(allow_model_requests: None, gateway_api_key: str):
    provider = gateway_provider('openai-responses', api_key=gateway_api_key, base_url='http://localhost:8787')
    model = OpenAIResponsesModel('gpt-5', provider=provider)
    agent = Agent(model)

    result = await agent.run('What is the capital of France?')
    assert result.output == snapshot('Paris.')
    assert result.usage.cost == snapshot(Decimal('9.625000000000001E-5'))


async def test_gateway_provider_with_groq(allow_model_requests: None, gateway_api_key: str):
    provider = gateway_provider('groq', api_key=gateway_api_key, base_url='http://localhost:8787')
    model = GroqModel('llama-3.3-70b-versatile', provider=provider)
    agent = Agent(model)

    result = await agent.run('What is the capital of France?')
    assert result.output == snapshot('The capital of France is Paris.')
    assert result.usage.cost == snapshot(Decimal('0.0000311'))


async def test_gateway_provider_with_google_cloud(allow_model_requests: None, gateway_api_key: str):
    """The recording only has the deprecated `pydantic-ai-gateway-price-estimate` header, which isn't read, so the
    cost is the genai-prices estimate."""
    provider = gateway_provider('google-cloud', api_key=gateway_api_key, base_url='http://localhost:8787')
    model = GoogleModel('gemini-2.5-flash', provider=provider)
    agent = Agent(model)

    result = await agent.run('What is the capital of France?')
    assert result.output == snapshot('The capital of France is **Paris**.')
    assert result.usage.cost == snapshot(Decimal('0.0001546'))


async def test_gateway_provider_with_anthropic(allow_model_requests: None, gateway_api_key: str):
    """The asserted cost carries the gateway's float artifacts (`...199999999999998`), which a clean
    client-side genai-prices estimate can't produce, proving the reported cost took precedence."""
    provider = gateway_provider('anthropic', api_key=gateway_api_key, base_url='http://localhost:8787')
    model = AnthropicModel('claude-sonnet-4-5', provider=provider)
    # Pinned below the SDK's non-streaming limit so the request matches the local-gateway recording.
    agent = Agent(model, model_settings={'max_tokens': 4096})

    result = await agent.run('What is the capital of France?')
    assert result.output == snapshot('The capital of France is Paris.')
    assert result.usage.cost == snapshot(Decimal('0.00019199999999999998'))


async def test_gateway_provider_with_bedrock(allow_model_requests: None, gateway_api_key: str):
    """The recording only has the deprecated `pydantic-ai-gateway-price-estimate` header, which isn't read, so the
    cost is the genai-prices estimate."""
    # HTTPS because botocore 1.44+ refuses to send a Bearer token to a plain-HTTP endpoint.
    provider = gateway_provider('bedrock', api_key=gateway_api_key, base_url='https://localhost:8787')
    model = BedrockConverseModel('amazon.nova-micro-v1:0', provider=provider)
    agent = Agent(model)

    result = await agent.run('What is the capital of France?')
    assert result.output == snapshot(
        'The capital of France is Paris. Paris is not only the capital city but also the most populous city in France, and it is a major center for culture, commerce, fashion, and international diplomacy. The city is known for its historical landmarks, such as the Eiffel Tower, the Louvre Museum, Notre-Dame Cathedral, and the Champs-Élysées, among many other attractions.'
    )
    assert result.usage.cost == snapshot(Decimal('0.000011165'))


@patch.dict(
    os.environ, {'PYDANTIC_AI_GATEWAY_API_KEY': 'test-api-key', 'PYDANTIC_AI_GATEWAY_BASE_URL': GATEWAY_BASE_URL}
)
def test_infer_model_gateway_route_without_own_provider():
    """A Gateway route with no provider class of its own builds the client for the API it speaks, on its own route.

    No request is sent: the claim is which model class and URL the string builds.
    """
    model = infer_model('gateway/doubleword:deepseek-ai/DeepSeek-V4.1-Flash-1017')
    assert isinstance(model, OpenAIChatModel)
    assert model.model_name == 'deepseek-ai/DeepSeek-V4.1-Flash-1017'
    assert model.base_url == f'{GATEWAY_BASE_URL}/doubleword/'


_DOUBLEWORD_BODY_KEYS = ('reasoning_effort', 'thinking', 'thinking_token_budget', 'chat_template_kwargs', 'extra_body')


@pytest.mark.vcr(ignore_hosts=['*'])
@pytest.mark.parametrize(
    'model_name, thinking, expected',
    [
        ('deepseek-ai/DeepSeek-V4.1-Flash', None, {}),
        ('deepseek-ai/DeepSeek-V4.1-Flash', False, {'reasoning_effort': 'none'}),
        ('deepseek-ai/DeepSeek-V4.1-Flash', True, {'reasoning_effort': 'medium'}),
        ('deepseek-ai/DeepSeek-V4.1-Flash', 'minimal', {'reasoning_effort': 'minimal'}),
        ('deepseek-ai/DeepSeek-V4.1-Flash', 'low', {'reasoning_effort': 'low'}),
        ('deepseek-ai/DeepSeek-V4.1-Flash', 'high', {'reasoning_effort': 'high'}),
        ('deepseek-ai/DeepSeek-V4.1-Flash', 'xhigh', {'reasoning_effort': 'xhigh'}),
        ('deepseek-ai/DeepSeek-V4.1-Flash', 'max', {'reasoning_effort': 'max'}),
        # The family profile marks R1 as always reasoning, so `thinking=False` sends the lowest effort, not `'none'`.
        # Doubleword doesn't list or serve R1: the row pins the profile's always-on flag, which no served model sets.
        ('deepseek-ai/DeepSeek-R1', False, {'reasoning_effort': 'minimal'}),
        # Qwen and GLM have no thinking control in the family profiles, so nothing is sent.
        ('Qwen/Qwen3-30B-A3B', False, {}),
        ('zai-org/GLM-5.3', 'high', {}),
        ('some-model-without-a-vendor', False, {}),
    ],
)
async def test_gateway_doubleword_thinking(
    allow_model_requests: None,
    request_capture: RequestCapture,
    model_name: str,
    thinking: ThinkingLevel | None,
    expected: dict[str, JsonValue],
):
    """Unit (not VCR): the claim is the request body built for every model family, including ones that are not served.

    `test_gateway_doubleword_thinking_live` records the served DeepSeek V4.1 Flash cases against the Gateway.

    A thinking model gets a top-level `reasoning_effort` (`'none'` for `thinking=False`, or `'minimal'` on
    always-on models) and none of the provider-specific fields Doubleword rejects; a model the family profile
    doesn't mark as thinking gets nothing.
    """
    http_client = request_capture.http_client(transport=httpx2.MockTransport(_chat_completion))
    provider = gateway_provider('doubleword', http_client=http_client, api_key='gw-key', base_url=GATEWAY_BASE_URL)
    settings: ModelSettings = {} if thinking is None else {'thinking': thinking}
    await Agent(OpenAIChatModel(model_name, provider=provider), model_settings=settings).run('hi')
    body = request_capture.body()
    assert {key: body[key] for key in _DOUBLEWORD_BODY_KEYS if key in body} == expected


@pytest.mark.parametrize(
    'thinking, expected_effort',
    [pytest.param(False, 'none', id='disabled'), pytest.param('high', 'high', id='high')],
)
async def test_gateway_doubleword_thinking_live(
    allow_model_requests: None,
    request_capture: RequestCapture,
    gateway_api_key: str,
    thinking: ThinkingLevel,
    expected_effort: str,
):
    """Doubleword accepts the `reasoning_effort` the route sends, and `thinking=False` turns its reasoning off.

    The request is recorded against the Gateway's `doubleword` route; the body is read off the wire, since the
    cassette's default matchers ignore it.
    """
    provider = gateway_provider(
        'doubleword',
        api_key=gateway_api_key,
        base_url=os.getenv('PYDANTIC_AI_GATEWAY_BASE_URL', 'https://gateway.pydantic.info/proxy'),
        http_client=request_capture.client,
    )
    agent = Agent(OpenAIChatModel('deepseek-ai/DeepSeek-V4.1-Flash', provider=provider))
    result = await agent.run('Say hi.', model_settings={'thinking': thinking})

    body = request_capture.body()
    assert {key: body[key] for key in _DOUBLEWORD_BODY_KEYS if key in body} == {'reasoning_effort': expected_effort}
    if thinking is False:
        assert result.usage.details['reasoning_tokens'] == 0


def test_gateway_doubleword_profile_with_gateway_prefix():
    """`gateway_provider` also takes the route as `gateway/doubleword`, and it gets the same profiles.

    Unit (not VCR): no request is sent, the claim is the profile the route builds, and there is no Doubleword cassette.
    """
    model_name = 'deepseek-ai/DeepSeek-V4.1-Flash'
    prefixed = gateway_provider('gateway/doubleword', api_key='gw-key', base_url=GATEWAY_BASE_URL)
    plain = gateway_provider('doubleword', api_key='gw-key', base_url=GATEWAY_BASE_URL)
    assert prefixed.model_profile(model_name) == plain.model_profile(model_name)


def test_gateway_doubleword_infer_paths():
    """The class and profile inference paths resolve `gateway/doubleword` to its own provider, like the instance path.

    Unit (not VCR): no request is sent, the claim is the profile the route builds, and there is no Doubleword cassette.
    """
    assert infer_provider_class('gateway/doubleword') is DoublewordGatewayProvider
    with pytest.raises(ValueError, match='Unknown provider: doubleword'):
        infer_provider_class('doubleword')
    profile = infer_model_profile('gateway/doubleword:deepseek-ai/DeepSeek-V4.1-Flash')
    assert profile.get('supports_thinking') is True
    efforts = profile.get('openai_reasoning_efforts')
    assert efforts is not None and 'none' in efforts


@pytest.mark.parametrize(
    'model_name', ['deepseek-ai/DeepSeek-V4.1-Flash', 'Qwen/Qwen3-30B-A3B', 'meta-llama/Llama-4-Scout']
)
def test_gateway_doubleword_keeps_the_routes_output_and_system_prompt_flags(model_name: str):
    """A family profile layers on top of the profile `OpenAIProvider` gives the route, so a family that only says
    whether the model thinks doesn't turn off the structured output and system prompt flags the route had.

    Unit (not VCR): no request is sent, the claim is the profile the route builds, and there is no Doubleword cassette.
    """
    keys = ('supports_json_schema_output', 'supports_json_object_output', 'supports_inline_system_prompts')
    provider = gateway_provider('doubleword', api_key='gw-key', base_url=GATEWAY_BASE_URL)
    profile = provider.model_profile(model_name)
    assert profile is not None
    route_profile = OpenAIProvider.model_profile(model_name)
    assert route_profile is not None
    assert {key: profile.get(key) for key in keys} == {key: route_profile.get(key) for key in keys}
    assert {key: profile.get(key) for key in keys} == dict.fromkeys(keys, True)


def test_gateway_doubleword_gpt_oss_cannot_force_tool_choice():
    """The Harmony family profile layers over the route's, so `openai/gpt-oss-*` loses forced tool choice there (the matrix pins its schema transformer).

    Unit (not VCR): no request is sent, the claim is the profile the route builds, and there is no Doubleword cassette.
    """
    provider = gateway_provider('doubleword', api_key='gw-key', base_url=GATEWAY_BASE_URL)
    profile = provider.model_profile('openai/gpt-oss-120b')
    assert profile is not None
    assert profile.get('supports_forced_tool_choice') is False


@pytest.mark.parametrize(
    'model_name, may_tokenize',
    [('deepseek-ai/DeepSeek-V4.1-Flash', True), ('Qwen/Qwen3-30B-A3B', True), ('gpt-5', False)],
)
def test_gateway_doubleword_keeps_special_token_escaping(model_name: str, may_tokenize: bool):
    """The `doubleword` route escapes chat-template tokens in content for open-weight models, as `OpenAIProvider` does.

    Unit (not VCR): no request is sent, the claim is the profile the route builds, and there is no Doubleword cassette.
    """
    provider = gateway_provider('doubleword', api_key='gw-key', base_url=GATEWAY_BASE_URL)
    profile = provider.model_profile(model_name)
    assert profile is not None
    assert profile.get('may_tokenize_special_tokens_in_content') is may_tokenize


@patch.dict(
    os.environ, {'PYDANTIC_AI_GATEWAY_API_KEY': 'test-api-key', 'PYDANTIC_AI_GATEWAY_BASE_URL': GATEWAY_BASE_URL}
)
async def test_model_provider_argument():
    model = OpenAIChatModel('gpt-5', provider='gateway')
    assert urlparse(model._provider.base_url).hostname == urlparse(GATEWAY_BASE_URL).hostname  # pyright: ignore[reportPrivateUsage]

    model = OpenAIResponsesModel('gpt-5', provider='gateway')
    assert urlparse(model._provider.base_url).hostname == urlparse(GATEWAY_BASE_URL).hostname  # pyright: ignore[reportPrivateUsage]

    model = GroqModel('llama-3.3-70b-versatile', provider='gateway')
    assert urlparse(model._provider.base_url).hostname == urlparse(GATEWAY_BASE_URL).hostname  # pyright: ignore[reportPrivateUsage]

    model = GoogleModel('gemini-1.5-flash', provider='gateway')
    assert urlparse(model._provider.base_url).hostname == urlparse(GATEWAY_BASE_URL).hostname  # pyright: ignore[reportPrivateUsage]

    model = AnthropicModel('claude-sonnet-4-5', provider='gateway')
    assert urlparse(model._provider.base_url).hostname == urlparse(GATEWAY_BASE_URL).hostname  # pyright: ignore[reportPrivateUsage]

    model = BedrockConverseModel('amazon.nova-micro-v1:0', provider='gateway')
    assert urlparse(model._provider.base_url).hostname == urlparse(GATEWAY_BASE_URL).hostname  # pyright: ignore[reportPrivateUsage]


async def test_gateway_provider_endpoint(gateway_api_key: str):
    provider = gateway_provider('openai', route='potato', api_key=gateway_api_key, base_url=GATEWAY_BASE_URL)
    assert provider.client.base_url.path.endswith('/potato/')


@pytest.mark.parametrize(
    'api_key, expected_base_url',
    [
        pytest.param('pylf_v1_us_abc123', 'gateway-us.pydantic.dev', id='us-region'),
        pytest.param('pylf_v1_eu_abc123', 'gateway-eu.pydantic.dev', id='eu-region'),
        pytest.param('pylf_v1_stagingus_abc123', 'gateway.pydantic.info', id='staging'),
        pytest.param('pylf_v1_ap_abc123', 'gateway-ap.pydantic.dev', id='any-region'),
    ],
)
def test_infer_base_url(api_key: str, expected_base_url: str):
    provider = gateway_provider('openai', api_key=api_key)
    assert urlparse(provider.base_url).netloc == expected_base_url


def test_infer_base_url_no_region():
    """An API key that doesn't encode a region used to fall back to a shared Gateway URL; that URL
    is dead, so it now raises instead of silently routing to a dead host."""
    with raises(
        snapshot(
            'UserError: Could not infer the Pydantic AI Gateway base URL: the API key does not encode a region. '
            'Generate a new key from the Pydantic AI Gateway, or set the `PYDANTIC_AI_GATEWAY_BASE_URL` '
            'environment variable explicitly.'
        )
    ):
        gateway_provider('openai', api_key='not-a-pylf-token')


@pytest.mark.parametrize(
    ('logfire_key', 'variables', 'base_url'),
    [
        pytest.param(
            'pylf_v1_us_logfire', {'PYDANTIC_AI_GATEWAY_BASE_URL': 'https://proxy.example.com'}, None, id='base-url-env'
        ),
        pytest.param('pylf_v1_us_logfire', {}, 'https://proxy.example.com', id='base-url-argument'),
        pytest.param(
            'pylf_v1_us_logfire', {'PAIG_BASE_URL': 'https://proxy.example.com'}, None, id='paig-base-url-env'
        ),
        pytest.param('pylf_v1_us_logfire', {}, 'https://gateway-eu.pydantic.dev/proxy', id='other-region'),
        pytest.param('logfire-key', {}, 'https://proxy.example.com', id='key-without-region'),
    ],
)
def test_gateway_logfire_api_key_not_sent_to_custom_base_url(
    monkeypatch: pytest.MonkeyPatch, logfire_key: str, variables: dict[str, str], base_url: str | None
):
    """A key from `LOGFIRE_API_KEY` only goes to the Gateway of its own region, never to a custom base URL.

    Unit (not VCR): the provider refuses while it's being built, so no request is sent and there's nothing to record.
    """
    for name in _GATEWAY_ENV:
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv('LOGFIRE_API_KEY', logfire_key)
    for name, value in variables.items():
        monkeypatch.setenv(name, value)
    with pytest.raises(UserError, match=re.escape('A custom Pydantic AI Gateway base URL needs')):
        gateway_provider('openai', base_url=base_url)


def test_gateway_empty_gateway_variable_decides_over_logfire_key(monkeypatch: pytest.MonkeyPatch):
    """An empty `PYDANTIC_AI_GATEWAY_API_KEY` decides, as `api_key_from_env()` reads it: `LOGFIRE_API_KEY` is not used.

    Unit (not VCR): the provider refuses while it's being built, so no request is sent and there's nothing to record.
    """
    for name in _GATEWAY_ENV:
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv('PYDANTIC_AI_GATEWAY_API_KEY', '')
    monkeypatch.setenv('LOGFIRE_API_KEY', 'pylf_v1_us_logfire')
    with pytest.raises(UserError, match=re.escape('Set the `PYDANTIC_AI_GATEWAY_API_KEY` environment variable')):
        gateway_provider('openai')


def test_gateway_logfire_api_key_without_region_is_not_a_gateway_key(monkeypatch: pytest.MonkeyPatch):
    """A `LOGFIRE_API_KEY` without a region can't name a Gateway, so it gives the missing-key error.

    Unit (not VCR): the provider refuses while it's being built, so no request is sent and there's nothing to record.
    """
    for name in _GATEWAY_ENV:
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv('LOGFIRE_API_KEY', 'logfire_without_region')
    with pytest.raises(UserError, match=re.escape('Set the `PYDANTIC_AI_GATEWAY_API_KEY` environment variable')):
        gateway_provider('openai')


def test_gateway_self_hosted_logfire_api_key_is_not_a_gateway_key(monkeypatch: pytest.MonkeyPatch):
    """A key for a self-hosted Logfire isn't sent to the public Gateway, even when it names a region.

    Unit (not VCR): the provider refuses while it's being built, so no request is sent and there's nothing to record.
    """
    for name in _GATEWAY_ENV:
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv('LOGFIRE_API_KEY', 'pylf_v1_us_selfhosted')
    monkeypatch.setenv('LOGFIRE_BASE_URL', 'https://logfire.internal.example.com')
    with pytest.raises(UserError, match=re.escape('Set the `PYDANTIC_AI_GATEWAY_API_KEY` environment variable')):
        gateway_provider('openai')


@pytest.mark.parametrize(
    ('variables', 'base_url'),
    [
        pytest.param({}, 'https://gateway-us.pydantic.dev/proxy/', id='own-region-argument'),
        pytest.param({'PYDANTIC_AI_GATEWAY_BASE_URL': ''}, None, id='empty-base-url-env'),
        pytest.param({'PAIG_BASE_URL': 'https://gateway-us.pydantic.dev/proxy'}, None, id='own-region-paig-env'),
    ],
)
def test_gateway_logfire_api_key_with_its_own_region_base_url(
    monkeypatch: pytest.MonkeyPatch, variables: dict[str, str], base_url: str | None
):
    """Setting the base URL to the key's own regional Gateway still uses `LOGFIRE_API_KEY`.

    An empty base URL counts as unset, so the Gateway is inferred from the key's region as usual.

    Unit (not VCR): the claim is the base URL the provider is built with, which needs no request.
    """
    for name in _GATEWAY_ENV:
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv('LOGFIRE_API_KEY', 'pylf_v1_us_logfire')
    for name, value in variables.items():
        monkeypatch.setenv(name, value)
    provider = gateway_provider('openai', base_url=base_url)
    assert provider.base_url == 'https://gateway-us.pydantic.dev/proxy/openai/'


@pytest.mark.parametrize('key_from', ['env', 'api_key'])
async def test_gateway_custom_base_url_uses_gateway_key_over_logfire_key(
    monkeypatch: pytest.MonkeyPatch, key_from: Literal['env', 'api_key']
):
    """With a Gateway key set, a custom base URL is fine: the Gateway key is sent there, never `LOGFIRE_API_KEY`.

    The key can come from `PYDANTIC_AI_GATEWAY_API_KEY` or from an explicit `api_key=`.

    Unit (not VCR): the claim is the `Authorization` header the request hook adds, which the hooks show without a
    request, and a recording of a custom proxy wouldn't show it.
    """
    for name in _GATEWAY_ENV:
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv('LOGFIRE_API_KEY', 'pylf_v1_us_logfire')
    api_key: str | None = None
    if key_from == 'env':
        monkeypatch.setenv('PYDANTIC_AI_GATEWAY_API_KEY', 'gateway-key')
    else:
        api_key = 'gateway-key'

    async with httpx2.AsyncClient() as http_client:
        provider = gateway_provider(
            'openai', api_key=api_key, http_client=http_client, base_url='https://proxy.example.com'
        )
        request = httpx2.Request('GET', f'{provider.base_url}models')
        for hook in http_client.event_hooks['request']:
            await hook(request)

    assert provider.base_url == 'https://proxy.example.com/openai/'
    assert request.headers['Authorization'] == 'Bearer gateway-key'
