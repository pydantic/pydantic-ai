"""Saved provider connections resolve references instead of persisting key copies."""

import json

import httpx
import pytest
from pydantic import SecretStr

from pydantic_ai.exceptions import UserError
from pydantic_ai.models.openai import OpenAIChatModel
from pydantic_ai_pax.config import api_keys
from pydantic_ai_pax.config.credential_store import load_credentials
from pydantic_ai_pax.models import compatible, openrouter
from pydantic_ai_pax.models.connections import save_token_connection


@pytest.mark.parametrize('provider', ['openai-compatible', 'openrouter'])
async def test_reference_lifecycle(provider: str) -> None:
    reference = api_keys.KeyReference(name='SHARED')
    api_keys.save_key(name='SHARED', value='old-secret')
    if provider == 'openai-compatible':
        save_token_connection(
            compatible.Connection(url='http://localhost:8000', token=reference), account='openai-compatible'
        )
    else:
        save_token_connection(openrouter.Connection(token=reference), account='openrouter')
    raw = load_credentials(account=provider)
    assert raw is not None
    assert json.loads(raw)['token'] == {'name': 'SHARED'}
    assert 'old-secret' not in raw

    for secret in ('old-secret', 'rotated-secret'):
        api_keys.save_key(name='SHARED', value=secret)

        def respond(request: httpx.Request, *, expected: str = secret) -> httpx.Response:
            assert request.headers['authorization'] == f'Bearer {expected}'
            return httpx.Response(200, json={'data': [{'id': 'test'}]})

        transport = httpx.MockTransport(respond)
        if provider == 'openai-compatible':
            connection = compatible.Connection.model_validate_json(raw)
            served = await compatible.discover(connection, transport=transport)
            assert served == {'test': compatible.ServedModel(id='test')}
            built = compatible.model('openai-compatible:test')
            assert isinstance(built, OpenAIChatModel)
            assert built.client.api_key == secret
        else:
            router_connection = openrouter.Connection.model_validate_json(raw)
            assert await openrouter.discover(router_connection, transport=transport) == ['test']
            assert openrouter.model('openrouter:my/test').client.api_key == secret

    api_keys.delete_key(name='SHARED')
    with pytest.raises(UserError, match='SHARED is missing'):
        if provider == 'openai-compatible':
            compatible.model('openai-compatible:test')
        else:
            openrouter.model('openrouter:my/test')
    with pytest.raises(UserError, match='SHARED is missing'):
        if provider == 'openai-compatible':
            await compatible.discover(compatible.Connection.model_validate_json(raw))
        else:
            await openrouter.discover(openrouter.Connection.model_validate_json(raw))

    api_keys.save_key(name='SHARED', value='restored')
    assert api_keys.resolve_key(token=reference) == 'restored'
    assert api_keys.resolve_key(token=SecretStr('legacy-inline')) == 'legacy-inline'
