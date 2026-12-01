from __future__ import annotations

import json

import httpx2
import pytest

from pydantic_ai.providers.openai_codex import (
    CredentialsRefreshError,
    OpenAICodexCredentials,
    OpenAICodexDeviceCode,
    OpenAICodexDeviceFlow,
)


async def test_request_user_code_success() -> None:
    def handler(request: httpx2.Request) -> httpx2.Response:
        assert request.method == 'POST'
        assert json.loads(request.content.decode())['client_id']
        return httpx2.Response(
            200,
            json={
                'device_auth_id': 'dev-123',
                'user_code': 'ABCD-1234',
                'interval': 1,
                'expires_at': '2026-12-01T15:00:00Z',
            },
        )

    client = httpx2.AsyncClient(transport=httpx2.MockTransport(handler))
    async with client:
        flow = OpenAICodexDeviceFlow(usercode_url='https://example.test/usercode', http_client=client)
        code = await flow.request_user_code()

    assert isinstance(code, OpenAICodexDeviceCode)
    assert code.device_auth_id == 'dev-123'
    assert code.user_code == 'ABCD-1234'


async def test_poll_for_credentials_handles_pending_and_succeeds() -> None:
    calls = 0

    def handler(request: httpx2.Request) -> httpx2.Response:
        nonlocal calls
        calls += 1
        if calls == 1:
            return httpx2.Response(400, json={'error': 'authorization_pending'})
        return httpx2.Response(
            200,
            json={
                'access_token': 'acc-token',
                'refresh_token': 'ref-token',
                'account_id': 'acct-1',
            },
        )

    client = httpx2.AsyncClient(transport=httpx2.MockTransport(handler))
    async with client:
        flow = OpenAICodexDeviceFlow(token_url='https://example.test/token', http_client=client)
        device_code = OpenAICodexDeviceCode(device_auth_id='dev-123', user_code='ABCD-1234', interval=0.05)
        creds = await flow.poll_for_credentials(device_code, timeout=5)

    assert creds == OpenAICodexCredentials(
        access_token='acc-token',
        refresh_token='ref-token',
        account_id='acct-1',
    )
    assert calls == 2


async def test_poll_for_credentials_raises_on_error() -> None:
    def handler(request: httpx2.Request) -> httpx2.Response:
        return httpx2.Response(400, json={'error': 'access_denied', 'error_description': 'User denied access'})

    client = httpx2.AsyncClient(transport=httpx2.MockTransport(handler))
    async with client:
        flow = OpenAICodexDeviceFlow(token_url='https://example.test/token', http_client=client)
        device_code = OpenAICodexDeviceCode(device_auth_id='dev-123', user_code='ABCD-1234', interval=0.05)
        with pytest.raises(CredentialsRefreshError, match='User denied access'):
            await flow.poll_for_credentials(device_code, timeout=5)
