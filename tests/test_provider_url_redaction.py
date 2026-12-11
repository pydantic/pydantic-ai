"""Credentials in a provider `base_url` stay out of recorded `provider_url` values and `Provider.__repr__`.

Not VCR tests: what's under test is how a configured URL is recorded, whatever the provider answers, and there is no
live endpoint to record that takes these made-up credentials or malformed URLs.
"""

from __future__ import annotations as _annotations

import httpx2
import pytest

from pydantic_ai import Agent
from pydantic_ai.messages import ModelMessagesTypeAdapter, ModelResponse, TextPart

from .conftest import try_import

with try_import() as imports_successful:
    from pydantic_ai.images import GeneratedImage, ImageGenerationResult
    from pydantic_ai.messages import BinaryImage
    from pydantic_ai.models.openai import OpenAIChatModel
    from pydantic_ai.providers.openai import OpenAIProvider


pytestmark = pytest.mark.skipif(not imports_successful(), reason='openai not installed')

CREDENTIAL_URL = 'https://user:s3cret@proxy.example/v1/?key=abc'
REDACTED_URL = 'https://proxy.example/v1/?key=REDACTED'


@pytest.mark.parametrize(
    ('url', 'recorded'),
    [
        pytest.param(CREDENTIAL_URL, REDACTED_URL, id='user-info-and-query'),
        pytest.param('https://token@proxy.example:8443/v1', 'https://proxy.example:8443/v1', id='user-info'),
        pytest.param(
            'https://proxy.example/v1?api-version=1&&abc',
            'https://proxy.example/v1?api-version=REDACTED&&REDACTED',
            id='query',
        ),
        pytest.param('HTTPS://Proxy.Example:443/v1/', 'HTTPS://Proxy.Example:443/v1/', id='no-credential'),
        pytest.param(REDACTED_URL, REDACTED_URL, id='already-redacted'),
        pytest.param('https://user:s3cret@[broken/v1', 'REDACTED', id='malformed'),
        pytest.param('https://proxy.example/@scope/v1', 'https://proxy.example/@scope/v1', id='at-sign-in-path'),
    ],
)
def test_recorded_provider_url(url: str, recorded: str):
    response = ModelResponse(parts=[TextPart('hi')], provider_url=url)
    assert response.provider_url == recorded
    image = GeneratedImage(content=BinaryImage(data=b'image', media_type='image/png'))
    result = ImageGenerationResult([image], prompt='a', model_name='m', provider_name='p', provider_url=url)
    assert result.provider_url == recorded


async def test_run_with_credential_in_base_url(allow_model_requests: None):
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
        provider = OpenAIProvider(base_url=CREDENTIAL_URL, api_key='k', http_client=http_client)
        model = OpenAIChatModel('gpt-5', provider=provider)
        result = await Agent(model).run('hello')

    # The request itself still carries the query the user configured.
    assert 'key=abc' in requested_urls[0]
    assert result.response.provider_url == REDACTED_URL
    history = result.all_messages_json()
    assert b's3cret' not in history and b'key=abc' not in history
    assert repr(provider) == f'OpenAIProvider(name=openai, base_url={REDACTED_URL})'

    stored = ModelMessagesTypeAdapter.validate_json(history)[-1]
    assert isinstance(stored, ModelResponse)
    assert model.accepts_server_state(stored)
    # History stored before URLs were redacted loads redacted, and still matches the provider that created it.
    raw_history = history.replace(REDACTED_URL.encode(), CREDENTIAL_URL.encode())
    assert CREDENTIAL_URL.encode() in raw_history
    loaded = ModelMessagesTypeAdapter.validate_json(raw_history)
    dumped = ModelMessagesTypeAdapter.dump_json(loaded)
    assert b's3cret' not in dumped and b'key=abc' not in dumped
    assert isinstance(loaded[-1], ModelResponse)
    assert loaded[-1].provider_url == REDACTED_URL
    assert model.accepts_server_state(loaded[-1])
    assert provider.shares_server_state_with(CREDENTIAL_URL)
    assert not provider.shares_server_state_with('https://other.example/v1/?key=abc')
