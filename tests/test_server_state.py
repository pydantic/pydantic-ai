"""Which server-side state each model sends back, by the endpoint that created it.

Unit tests of `Model.accepts_server_state` and `Provider.shares_server_state_with`: one `provider_name` can cover
several endpoints (`OpenAIProvider` with any `base_url`), and a stored response, item, conversation or container ID
from one can't be looked up at another. The request each adapter renders is tested next to its other request tests,
in `tests/models/test_openai_responses.py`, `tests/models/test_anthropic.py` and
`tests/models/anthropic/test_cache_diagnostics.py`. One end-to-end run over a mock transport covers a credential in a
configured `base_url`. https://github.com/pydantic/pydantic-ai/issues/11508
"""

from __future__ import annotations as _annotations

from typing import Any, cast

import httpx2
import pytest

from pydantic_ai import Agent
from pydantic_ai.capabilities import ModelFallback
from pydantic_ai.messages import ModelMessage, ModelMessagesTypeAdapter, ModelResponse, TextPart
from pydantic_ai.models.fallback import FallbackModel
from pydantic_ai.models.instrumented import InstrumentedModel
from pydantic_ai.models.test import TestModel

from .conftest import try_import

with try_import() as imports_successful:
    from openai import APIStatusError
    from openai.types.responses import ResponseOutputMessage, ResponseOutputText

    from pydantic_ai.models.openai import OpenAIChatModel, OpenAIResponsesModel, OpenAIResponsesModelSettings
    from pydantic_ai.providers.openai import OpenAIProvider

    from .models.mock_openai import MockOpenAIResponses, get_mock_responses_kwargs, response_message

    class AliasedOpenAIProvider(OpenAIProvider):
        """A provider that knows another URL reaches the same stored state, like a proxy alias."""

        def shares_server_state_with(self, provider_url: str) -> bool:
            return provider_url == 'https://alias.example/v1' or super().shares_server_state_with(provider_url)


pytestmark = pytest.mark.skipif(not imports_successful(), reason='openai not installed')

GATEWAY_URL = 'https://gateway-a.example/v1'


def response(provider_name: str | None = 'openai', provider_url: str | None = GATEWAY_URL) -> ModelResponse:
    return ModelResponse(parts=[TextPart('hi')], provider_name=provider_name, provider_url=provider_url)


def gateway_model(provider_cls: type[OpenAIProvider] | None = None) -> OpenAIResponsesModel:
    return OpenAIResponsesModel('gpt-5', provider=(provider_cls or OpenAIProvider)(api_key='k', base_url=GATEWAY_URL))


@pytest.mark.parametrize(
    ('stored', 'accepted'),
    [
        pytest.param(response(), True, id='same-endpoint'),
        pytest.param(response(provider_url='HTTPS://Gateway-A.example:443/v1/'), True, id='same-endpoint-spelling'),
        pytest.param(response(provider_url='https://gateway-b.example/v1'), False, id='other-host'),
        pytest.param(response(provider_url='https://gateway-a.example/v2'), False, id='other-path'),
        pytest.param(response(provider_url='https://gateway-a.example:8443/v1'), False, id='other-port'),
        pytest.param(response(provider_url='https://gateway-a.example:99999/v1'), False, id='invalid-port'),
        pytest.param(response(provider_url='https://[broken/v1'), False, id='malformed'),
        pytest.param(response(provider_url='gateway-a.example/v1'), False, id='no-scheme'),
        pytest.param(response(provider_url='https://gateway-a.example/v1?tenant=b'), False, id='other-query'),
        pytest.param(response(provider_url=None), True, id='no-url-legacy'),
        pytest.param(response(provider_name='anthropic'), False, id='other-provider'),
        pytest.param(response(provider_name=None, provider_url=None), False, id='no-provider'),
    ],
)
def test_accepts_server_state(stored: ModelResponse, accepted: bool):
    assert gateway_model().accepts_server_state(stored) is accepted


@pytest.mark.parametrize(
    ('base_url', 'stored_url', 'accepted'),
    [
        pytest.param('https://proxy.example/v1?tenant=a', 'https://proxy.example/v1/?tenant=a', True, id='same-tenant'),
        pytest.param(
            'https://proxy.example/v1?tenant=a', 'https://proxy.example/v1/?tenant=b', False, id='other-tenant'
        ),
        pytest.param(
            'https://proxy.example/v1?tenant=a',
            'https://proxy.example/v1/?tenant=REDACTED-7d601bc4',
            True,
            id='recorded-digest',
        ),
        pytest.param(
            'https://proxy.example/v1?key=tok%fe', 'https://proxy.example/v1/?key=tok%ff', False, id='invalid-utf8'
        ),
        pytest.param(
            'https://proxy.example/v1?key=REDACTED-0123abcd',
            'https://proxy.example/v1/?key=REDACTED-0123abcd',
            True,
            id='configured-digest-shaped-value',
        ),
        pytest.param(
            'https://proxy.example/v1?key=REDACTED-0123abcd',
            'https://proxy.example/v1/?key=REDACTED-4567cdef',
            False,
            id='other-digest-shaped-value',
        ),
    ],
)
def test_accepts_server_state_compares_query_values_by_digest(base_url: str, stored_url: str, accepted: bool):
    model = OpenAIChatModel('gpt-5', provider=OpenAIProvider(base_url=base_url, api_key='k'))
    assert model.accepts_server_state(response(provider_url=stored_url)) is accepted


def test_configured_digest_shaped_value_is_shown_and_recorded_as_is():
    """Unit test: the subject is how a configured URL is recorded and printed, which no provider response varies."""
    provider = OpenAIProvider(base_url='https://proxy.example/v1?key=REDACTED-0123abcd', api_key='k')
    recorded = response(provider_url=provider.base_url).provider_url
    assert recorded == provider.base_url == 'https://proxy.example/v1/?key=REDACTED-0123abcd'
    assert 'REDACTED-0123abcd' in repr(provider)


async def test_run_with_credential_in_base_url(allow_model_requests: None):
    """Not a VCR test: no recording has a credential in its URL, so a mock transport stands in for one."""
    credential_url = 'https://user:s3cret@proxy.example/v1/?key=abc'
    redacted_url = 'https://proxy.example/v1/?key=REDACTED-839e15dc'
    requested_urls: list[str] = []

    def handler(request: httpx2.Request) -> httpx2.Response:
        requested_urls.append(str(request.url))
        return httpx2.Response(
            200,
            json={
                'id': 'r1',
                'object': 'chat.completion',
                'created': 1,
                'model': 'gpt-5',
                'choices': [{'index': 0, 'finish_reason': 'stop', 'message': {'role': 'assistant', 'content': 'hi'}}],
            },
        )

    async with httpx2.AsyncClient(transport=httpx2.MockTransport(handler)) as http_client:
        provider = OpenAIProvider(base_url=credential_url, api_key='k', http_client=http_client)
        model = OpenAIChatModel('gpt-5', provider=provider)
        result = await Agent(model).run('hello')

    # The request itself still carries the query the user configured.
    assert 'key=abc' in requested_urls[0]
    assert result.response.provider_url == redacted_url
    history = result.all_messages_json()
    assert b's3cret' not in history and b'key=abc' not in history
    assert repr(provider) == f'OpenAIProvider(name=openai, base_url={redacted_url})'
    stored = ModelMessagesTypeAdapter.validate_json(history)[-1]
    assert isinstance(stored, ModelResponse)
    assert model.accepts_server_state(stored)
    # History stored before URLs were redacted still matches the provider that created it.
    assert provider.shares_server_state_with(credential_url)
    assert not provider.shares_server_state_with('https://other.example/v1/?key=abc')


def test_shares_server_state_with_can_be_overridden():
    model = gateway_model(AliasedOpenAIProvider)
    assert model.accepts_server_state(response(provider_url='https://alias.example/v1'))
    assert model.accepts_server_state(response())
    assert not model.accepts_server_state(response(provider_url='https://gateway-b.example/v1'))


def test_model_without_provider_judges_by_name():
    model = TestModel()
    assert model.accepts_server_state(response(provider_name='test'))
    assert not model.accepts_server_state(response())


def test_wrapper_and_fallback_models_delegate():
    gateway = gateway_model()
    other_endpoint = response(provider_url='https://gateway-b.example/v1')
    assert InstrumentedModel(gateway).accepts_server_state(response())
    assert not InstrumentedModel(gateway).accepts_server_state(other_endpoint)
    assert FallbackModel(gateway, TestModel()).accepts_server_state(response())
    assert not FallbackModel(TestModel(), gateway).accepts_server_state(response())


def mock_endpoint_model(base_url: str, response: Any) -> tuple[OpenAIResponsesModel, MockOpenAIResponses]:
    mock = cast(MockOpenAIResponses, MockOpenAIResponses.create_mock(response))
    mock.base_url = base_url
    return OpenAIResponsesModel('gpt-5', provider=OpenAIProvider(openai_client=cast(Any, mock))), mock


def text_response(text: str) -> Any:
    return response_message(
        [
            ResponseOutputMessage(
                id=f'msg_{text}',
                content=[ResponseOutputText(text=text, type='output_text', annotations=[])],
                role='assistant',
                status='completed',
                type='message',
            )
        ]
    )


@pytest.mark.parametrize('route', ['fallback-model', 'model-fallback-capability'])
async def test_fallback_to_another_endpoint_drops_server_state(allow_model_requests: None, route: str):
    """A fallback attempt at another endpoint with the same `provider_name` gets none of the first endpoint's IDs."""
    producer, _ = mock_endpoint_model(GATEWAY_URL, text_response('first'))
    settings = OpenAIResponsesModelSettings(openai_previous_response_id='auto', openai_send_reasoning_ids=True)
    history: list[ModelMessage] = (await Agent(producer).run('q', model_settings=settings)).all_messages()

    unavailable = APIStatusError(
        'unavailable',
        response=httpx2.Response(503, request=httpx2.Request('POST', f'{GATEWAY_URL}/responses')),
        body=None,
    )
    primary, primary_mock = mock_endpoint_model(GATEWAY_URL, unavailable)
    fallback, fallback_mock = mock_endpoint_model('https://gateway-b.example/v1', text_response('second'))
    agent = (
        Agent(FallbackModel(primary, fallback))
        if route == 'fallback-model'
        else Agent(primary, capabilities=[ModelFallback(fallback)])
    )
    result = await agent.run('again', message_history=history, model_settings=settings)

    assert result.output == 'second'
    [primary_kwargs] = get_mock_responses_kwargs(cast(Any, primary_mock))
    assert primary_kwargs['previous_response_id'] == '123'
    [fallback_kwargs] = get_mock_responses_kwargs(cast(Any, fallback_mock))
    assert 'previous_response_id' not in fallback_kwargs
    assert fallback_kwargs['input'] == [
        {'role': 'user', 'content': 'q'},
        {'role': 'assistant', 'content': 'first'},
        {'role': 'user', 'content': 'again'},
    ]
