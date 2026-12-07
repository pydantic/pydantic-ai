"""Unit tests, not VCR tests.

Provider configuration makes no request, so there is nothing for VCR to record, and synthetic transport failures
and shared client ownership are not reproducible with VCR.
"""

import httpx2
import pytest

from pydantic_ai import Agent
from pydantic_ai.embeddings import infer_embedding_model
from pydantic_ai.exceptions import UserError
from pydantic_ai.images import infer_image_generation_model
from pydantic_ai.messages import BinaryContent
from pydantic_ai.models import infer_model
from pydantic_ai.models.cloudflare_decisions import CloudflareDecisionsModel
from pydantic_ai.providers import infer_provider_class
from pydantic_ai.providers.cloudflare import CloudflareProvider
from pydantic_ai.providers.system_one import SystemOneProvider

from ..conftest import try_import

with try_import() as imports_successful:
    from pydantic_ai.embeddings.cloudflare import CloudflareEmbeddingModel
    from pydantic_ai.models.cloudflare import CloudflareChatModel


def test_environment(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv('CLOUDFLARE_API_TOKEN', 'env-token')
    monkeypatch.setenv('CLOUDFLARE_ACCOUNT_ID', 'env-account')
    provider = CloudflareProvider()
    assert provider.name == 'cloudflare'
    assert provider.api_key == 'env-token'
    assert provider.base_url == 'https://api.cloudflare.com/client/v4/accounts/env-account'
    assert infer_provider_class('cloudflare') is CloudflareProvider


def test_explicit_configuration(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv('CLOUDFLARE_API_TOKEN', 'env-token')
    monkeypatch.setenv('CLOUDFLARE_ACCOUNT_ID', 'env-account')
    provider = CloudflareProvider(api_key='explicit-token', account_id='explicit-account')
    assert provider.api_key == 'explicit-token'
    assert provider.base_url == 'https://api.cloudflare.com/client/v4/accounts/explicit-account'


def test_account_url_takes_precedence(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.delenv('CLOUDFLARE_ACCOUNT_ID', raising=False)
    provider = CloudflareProvider(
        api_key='explicit-token', account_id='ignored-account', base_url='https://example.com/accounts/url-account/'
    )
    assert provider.base_url == 'https://example.com/accounts/url-account'


def test_missing_token(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.delenv('CLOUDFLARE_API_TOKEN', raising=False)
    with pytest.raises(UserError, match='CLOUDFLARE_API_TOKEN'):
        CloudflareProvider(account_id='account')


def test_missing_account(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.delenv('CLOUDFLARE_ACCOUNT_ID', raising=False)
    with pytest.raises(UserError, match='CLOUDFLARE_ACCOUNT_ID'):
        CloudflareProvider(api_key='token')


def test_default_model_provider(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv('CLOUDFLARE_API_TOKEN', 'env-token')
    monkeypatch.setenv('CLOUDFLARE_ACCOUNT_ID', 'env-account')
    model = CloudflareDecisionsModel('@cf/cloudflare/clef')
    assert model.system == 'cloudflare-decisions'
    assert model.model_name == '@cf/cloudflare/clef'
    assert model.base_url == 'https://api.cloudflare.com/client/v4/accounts/env-account'


async def test_provider_recreates_owned_client():
    provider = CloudflareProvider(api_key='token', account_id='account')
    async with provider:
        original = provider.client
        assert not original.is_closed
    assert original.is_closed
    async with provider:
        replacement = provider.client
        assert replacement is not original
        assert not replacement.is_closed
    assert replacement.is_closed


async def test_custom_client_is_not_owned():
    async with httpx2.AsyncClient() as client:
        provider = CloudflareProvider(api_key='token', account_id='account', http_client=client)
        model = CloudflareDecisionsModel('@cf/cloudflare/clef-flash', provider=provider)
        async with model:
            assert provider.client is client
            assert model.client is client
        assert not client.is_closed


@pytest.mark.skipif(not imports_successful(), reason='OpenAI SDK not installed')
async def test_inference_rejects_other_provider():
    async with SystemOneProvider(api_key='token', base_url='https://example.com') as provider:
        with pytest.raises(UserError, match='Cloudflare embeddings require a `CloudflareProvider`'):
            infer_embedding_model('cloudflare:@cf/baai/bge-m3', provider_factory=lambda _: provider)
        with pytest.raises(UserError, match='Cloudflare images require a `CloudflareProvider`'):
            infer_image_generation_model(
                'cloudflare:@cf/black-forest-labs/flux-2-klein-4b', provider_factory=lambda _: provider
            )
        with pytest.raises(UserError, match='Cloudflare models require a `CloudflareProvider`'):
            infer_model('cloudflare:@cf/meta/llama-4-scout-17b-16e-instruct', provider_factory=lambda _: provider)


@pytest.mark.skipif(not imports_successful(), reason='OpenAI SDK not installed')
async def test_shared_client_lifecycle():
    provider = CloudflareProvider(api_key='test-token', account_id='test-account')
    chat = CloudflareChatModel('@cf/meta/llama-4-scout-17b-16e-instruct', provider=provider)
    assert chat.system == 'cloudflare'
    assert chat.base_url == 'https://api.cloudflare.com/client/v4/accounts/test-account/ai/v1/'
    clef = CloudflareDecisionsModel('@cf/cloudflare/clef', provider=provider)
    async with clef:
        original_http = provider.client
        original_sdk = chat.client
        async with chat:
            assert clef.client is original_http
            assert not original_sdk.is_closed()
        assert not original_http.is_closed
    assert original_http.is_closed
    assert original_sdk.is_closed()
    async with chat:
        assert provider.client is not original_http
        assert chat.client is not original_sdk
        assert not chat.client.is_closed()
    assert provider.client.is_closed


@pytest.mark.skipif(not imports_successful(), reason='OpenAI SDK not installed')
def test_default_protocol_providers(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv('CLOUDFLARE_API_TOKEN', 'token')
    monkeypatch.setenv('CLOUDFLARE_ACCOUNT_ID', 'account')
    chat = CloudflareChatModel('@cf/meta/llama-4-scout-17b-16e-instruct')
    embedding = CloudflareEmbeddingModel('@cf/baai/bge-m3')
    assert chat.system == 'cloudflare'
    assert embedding.system == 'cloudflare'
    assert chat.model_name == '@cf/meta/llama-4-scout-17b-16e-instruct'
    assert embedding.model_name == '@cf/baai/bge-m3'
    assert chat.base_url == embedding.base_url


@pytest.mark.skipif(not imports_successful(), reason='OpenAI SDK not installed')
@pytest.mark.usefixtures('allow_model_requests')
async def test_embeddings_refresh_closed_owned_client(monkeypatch: pytest.MonkeyPatch):
    def handler(_: httpx2.Request) -> httpx2.Response:
        return httpx2.Response(
            200,
            json={
                'data': [{'index': 0, 'embedding': [0.1, 0.2], 'object': 'embedding'}],
                'model': '@cf/baai/bge-m3',
                'object': 'list',
                'usage': {'prompt_tokens': 1, 'total_tokens': 1},
            },
        )

    monkeypatch.setattr(
        'pydantic_ai.providers.cloudflare.create_async_httpx2_client',
        lambda: httpx2.AsyncClient(transport=httpx2.MockTransport(handler)),
    )
    provider = CloudflareProvider(api_key='token', account_id='account')
    model = CloudflareEmbeddingModel('@cf/baai/bge-m3', provider=provider)
    original = provider.client
    await original.aclose()
    result = await model.embed('hello', input_type='query')
    assert result.embeddings == [[0.1, 0.2]]
    assert provider.client is not original
    await provider.client.aclose()


@pytest.mark.skipif(not imports_successful(), reason='OpenAI SDK not installed')
@pytest.mark.usefixtures('allow_model_requests')
async def test_document_input_not_supported():
    provider = CloudflareProvider(api_key='token', account_id='account')
    model = CloudflareChatModel('@cf/openai/gpt-oss-20b', provider=provider)
    agent = Agent(model)

    with pytest.raises(UserError, match=r"'cloudflare' provider does not support document input"):
        await agent.run(
            [
                'Summarize this document',
                BinaryContent(data=b'%PDF-1.4 test', media_type='application/pdf'),
            ]
        )
