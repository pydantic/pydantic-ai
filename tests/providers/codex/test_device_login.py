"""The OpenAI Codex device-code login.

Starting a login and polling a pending one are recorded against the real auth service, with the one-time codes
scrubbed. Approval needs a person to enter the code in a browser, so it and the failures that follow from it use
synthetic transports.
"""

from __future__ import annotations

import json
from collections.abc import Callable
from datetime import UTC, datetime, timedelta
from typing import Any

import anyio
import httpx2
import pytest
from cassetter import RawRequest, RawResponse
from inline_snapshot import snapshot

from pydantic_ai.exceptions import UserError

from ... import cassette_hooks
from ..._timeouts import READINESS_WAIT_TIMEOUT
from ...conftest import try_import
from .conftest import TOKEN_RESPONSE

with try_import() as imports_successful:
    from pydantic_ai.providers.openai_codex import (
        CredentialsRefreshError,
        OpenAICodexCredentials,
        OpenAICodexDeviceAuthorization,
        OpenAICodexDeviceOAuthFlow,
    )

pytestmark = [pytest.mark.skipif(not imports_successful(), reason='openai not installed')]

USER_CODE_URL = 'https://auth.openai.com/api/accounts/deviceauth/usercode'
DEVICE_TOKEN_URL = 'https://auth.openai.com/api/accounts/deviceauth/token'
TOKEN_URL = 'https://auth.openai.com/oauth/token'
USER_CODE = {'device_auth_id': 'secret-device-auth-id', 'user_code': 'ABCD-EFGH', 'interval': '5'}
APPROVED = {'authorization_code': 'secret-code', 'code_challenge': 'challenge', 'code_verifier': 'secret-verifier'}
_SCRUBBED_KEYS = ('device_auth_id', 'user_code', 'authorization_code', 'code_verifier', 'code_challenge')
_REPLAYABLE_EXPIRY = '2099-01-01T00:00:00+00:00'


def scrub_device_request(request: RawRequest) -> RawRequest:
    """Keep the device challenge's one-time codes out of recorded requests."""
    request = cassette_hooks.before_record_request(request)
    if request.body:
        data: dict[str, object] = json.loads(request.body)
        request.body = json.dumps({k: 'scrubbed' if k in _SCRUBBED_KEYS else v for k, v in data.items()}).encode()
    return request


def scrub_device_response(response: RawResponse) -> RawResponse:
    """Keep the device challenge's one-time codes out of recorded responses.

    The code's expiry is moved far ahead, since `start()` compares it with the live clock and a recorded one
    would expire the code on replay.
    """
    response = cassette_hooks.before_record_response(response)
    if response.body:
        data: dict[str, object] = json.loads(response.body)
        data = {k: 'scrubbed' if k in _SCRUBBED_KEYS else v for k, v in data.items()}
        if 'expires_at' in data:
            data['expires_at'] = _REPLAYABLE_EXPIRY
        response.body = json.dumps(data).encode()
    return response


@pytest.fixture(scope='module')
def vcr_config(vcr_config: dict[str, Any]) -> dict[str, Any]:
    return {
        **vcr_config,
        'before_record_request': scrub_device_request,
        'before_record_response': scrub_device_response,
    }


@pytest.fixture
def delays(monkeypatch: pytest.MonkeyPatch) -> list[float]:
    """Advance polling without wall-clock sleeps, while keeping cancellation checkpoints."""
    delays: list[float] = []
    sleep = anyio.sleep

    async def record_sleep(delay: float) -> None:
        delays.append(delay)
        await sleep(0)

    monkeypatch.setattr(anyio, 'sleep', record_sleep)
    return delays


def client(handler: Callable[[httpx2.Request], httpx2.Response]) -> httpx2.AsyncClient:
    return httpx2.AsyncClient(transport=httpx2.MockTransport(handler))


def test_device_hooks_scrub_codes():
    request = scrub_device_request(
        RawRequest(
            method='POST',
            uri=DEVICE_TOKEN_URL,
            headers={'content-type': ['application/json']},
            body=json.dumps({'device_auth_id': 'a', 'user_code': 'b'}).encode(),
        )
    )
    assert json.loads(request.body or b'') == {'device_auth_id': 'scrubbed', 'user_code': 'scrubbed'}
    response = scrub_device_response(
        RawResponse(status=200, headers={'content-type': ['application/json']}, body=json.dumps(APPROVED).encode())
    )
    assert json.loads(response.body or b'') == {key: 'scrubbed' for key in APPROVED}
    response = scrub_device_response(
        RawResponse(
            status=200,
            headers={'content-type': ['application/json']},
            body=json.dumps({'interval': '5', 'expires_at': '2026-12-01T01:00:00+00:00'}).encode(),
        )
    )
    assert json.loads(response.body or b'') == {'interval': '5', 'expires_at': '2099-01-01T00:00:00+00:00'}
    assert scrub_device_request(RawRequest(method='GET', uri=USER_CODE_URL, headers={}, body=None)).body is None
    assert scrub_device_response(RawResponse(status=204, headers={}, body=None)).body is None


@pytest.mark.vcr
async def test_start_against_openai() -> None:
    """Record only the start, with the public Codex client; nobody approves this code."""
    authorization = await OpenAICodexDeviceOAuthFlow().start()
    assert authorization.verification_uri == 'https://auth.openai.com/codex/device'
    assert authorization.interval == 5
    assert authorization.user_code
    assert authorization.device_auth_id
    assert authorization.expires_at is not None
    assert 'device_auth_id' not in repr(authorization)


@pytest.mark.vcr
async def test_pending_login_keeps_polling_until_cancelled(delays: list[float]) -> None:
    """Record polling a code nobody approves: the service answers `403` with `deviceauth_authorization_pending`."""
    polls: list[int] = []
    polled_twice = anyio.Event()

    async def receive(response: httpx2.Response) -> None:
        if response.request.url.path.endswith('/deviceauth/token'):
            polls.append(response.status_code)
            await response.aread()
            assert response.json()['error']['code'] == 'deviceauth_authorization_pending'
            if len(polls) == 2:
                polled_twice.set()

    async with httpx2.AsyncClient(event_hooks={'response': [receive]}) as http_client:
        flow = OpenAICodexDeviceOAuthFlow(http_client=http_client)
        await flow.start()
        with anyio.fail_after(READINESS_WAIT_TIMEOUT):
            async with anyio.create_task_group() as tg:

                async def wait() -> None:
                    await flow.wait_for_authorization()

                tg.start_soon(wait)
                await polled_twice.wait()
                tg.cancel_scope.cancel()

    assert polls == [403, 403]
    assert set(delays) == {5}


async def test_approved_login_exchanges_the_code(delays: list[float]) -> None:
    requests: list[httpx2.Request] = []
    pending = iter([httpx2.Response(403), httpx2.Response(404)])

    def handler(request: httpx2.Request) -> httpx2.Response:
        requests.append(request)
        if str(request.url) == USER_CODE_URL:
            return httpx2.Response(200, json={**USER_CODE, 'interval': '2'})
        if str(request.url) == DEVICE_TOKEN_URL:
            return next(pending, httpx2.Response(200, json=APPROVED))
        assert str(request.url) == TOKEN_URL
        return httpx2.Response(200, json=TOKEN_RESPONSE)

    async with client(handler) as http_client:
        flow = OpenAICodexDeviceOAuthFlow(http_client=http_client)
        authorization = await flow.start()
        credentials = await flow.wait_for_authorization()

    assert authorization == OpenAICodexDeviceAuthorization(
        user_code='ABCD-EFGH', interval=2, device_auth_id='secret-device-auth-id'
    )
    assert credentials == OpenAICodexCredentials(
        access_token='access-new', refresh_token='refresh-2', account_id='acc-9'
    )
    assert delays == [2, 2, 2]
    assert json.loads(requests[0].content) == {'client_id': 'app_EMoamEEZ73f0CkXaXp7hrann'}
    assert json.loads(requests[1].content) == {'device_auth_id': 'secret-device-auth-id', 'user_code': 'ABCD-EFGH'}
    assert dict(httpx2.QueryParams(requests[-1].content.decode())) == snapshot(
        {
            'grant_type': 'authorization_code',
            'code': 'secret-code',
            'code_verifier': 'secret-verifier',
            'redirect_uri': 'https://auth.openai.com/deviceauth/callback',
            'client_id': 'app_EMoamEEZ73f0CkXaXp7hrann',
        }
    )


async def test_usercode_alias_and_naive_expiry_are_accepted() -> None:
    """The service has spelled the code `usercode`, and a timestamp without a zone is read as UTC."""

    def handler(request: httpx2.Request) -> httpx2.Response:
        return httpx2.Response(
            200,
            json={'device_auth_id': 'id', 'usercode': 'WXYZ', 'interval': 3, 'expires_at': '2099-01-01T00:00:00'},
        )

    async with client(handler) as http_client:
        authorization = await OpenAICodexDeviceOAuthFlow(http_client=http_client).start()

    assert authorization.user_code == 'WXYZ'
    assert authorization.interval == 3
    assert authorization.expires_at == datetime(2099, 1, 1, tzinfo=UTC)


async def test_expired_code_raises(delays: list[float]) -> None:
    def handler(request: httpx2.Request) -> httpx2.Response:
        if str(request.url) == USER_CODE_URL:
            return httpx2.Response(200, json={**USER_CODE, 'expires_at': '2000-01-01T00:00:00+00:00'})
        return httpx2.Response(403)  # pragma: no cover

    async with client(handler) as http_client:
        flow = OpenAICodexDeviceOAuthFlow(http_client=http_client)
        await flow.start()
        with pytest.raises(UserError, match='expired before it was approved'):
            await flow.wait_for_authorization()


async def test_code_lifetime_is_capped_at_15_minutes(monkeypatch: pytest.MonkeyPatch, delays: list[float]) -> None:
    """An expiry the service sets further out than 15 minutes doesn't make the login wait longer than that."""
    now = 0.0
    monkeypatch.setattr('pydantic_ai.providers.openai_codex.monotonic', lambda: now)
    polls: list[httpx2.Request] = []

    def handler(request: httpx2.Request) -> httpx2.Response:
        if str(request.url) == USER_CODE_URL:
            expires_at = datetime.now(UTC) + timedelta(hours=1)
            return httpx2.Response(200, json={**USER_CODE, 'expires_at': expires_at.isoformat()})
        polls.append(request)  # pragma: no cover
        return httpx2.Response(200, json=APPROVED)  # pragma: no cover

    async with client(handler) as http_client:
        flow = OpenAICodexDeviceOAuthFlow(http_client=http_client)
        authorization = await flow.start()
        assert authorization.expires_at is not None
        assert authorization.expires_at - datetime.now(UTC) > timedelta(minutes=55)
        now += 15 * 60 + 1
        with pytest.raises(UserError, match='expired before it was approved'):
            await flow.wait_for_authorization()
    assert polls == []


@pytest.mark.parametrize('during_poll', [False, True])
async def test_http_failure_does_not_follow_redirects(delays: list[float], during_poll: bool) -> None:
    """A redirect isn't followed, even by a client that follows redirects: it would send the one-time code on."""
    hosts: list[str] = []

    def handler(request: httpx2.Request) -> httpx2.Response:
        hosts.append(request.url.host)
        if during_poll and str(request.url) == USER_CODE_URL:
            return httpx2.Response(200, json=USER_CODE)
        return httpx2.Response(302, text='secret-body', headers={'location': 'https://other.example/'})

    async with httpx2.AsyncClient(transport=httpx2.MockTransport(handler), follow_redirects=True) as http_client:
        flow = OpenAICodexDeviceOAuthFlow(http_client=http_client)
        if during_poll:
            await flow.start()
        with pytest.raises(UserError, match='HTTP 302') as exc:
            await (flow.wait_for_authorization() if during_poll else flow.start())
    assert 'secret-body' not in str(exc.value)
    assert set(hosts) == {'auth.openai.com'}


@pytest.mark.parametrize(
    'user_code_response, error',
    [
        (httpx2.Response(500), r'request failed \(HTTP 500\)'),
        (httpx2.Response(200, json={'unexpected': True}), 'invalid device-code response'),
    ],
)
async def test_start_failures_raise(user_code_response: httpx2.Response, error: str) -> None:
    async with client(lambda request: user_code_response) as http_client:
        with pytest.raises(UserError, match=error):
            await OpenAICodexDeviceOAuthFlow(http_client=http_client).start()


@pytest.mark.parametrize(
    'poll_response, error',
    [
        (httpx2.Response(429), r'login failed \(HTTP 429\)'),
        (httpx2.Response(200, json={'authorization_code': 'x'}), 'invalid device-code token response'),
    ],
)
async def test_poll_failures_raise(delays: list[float], poll_response: httpx2.Response, error: str) -> None:
    def handler(request: httpx2.Request) -> httpx2.Response:
        return httpx2.Response(200, json=USER_CODE) if str(request.url) == USER_CODE_URL else poll_response

    async with client(handler) as http_client:
        flow = OpenAICodexDeviceOAuthFlow(http_client=http_client)
        await flow.start()
        with pytest.raises(UserError, match=error):
            await flow.wait_for_authorization()
        with pytest.raises(UserError, match='Call `start\\(\\)` before'):
            await flow.wait_for_authorization()


async def test_rejected_code_exchange_raises(delays: list[float]) -> None:
    def handler(request: httpx2.Request) -> httpx2.Response:
        if str(request.url) == USER_CODE_URL:
            return httpx2.Response(200, json=USER_CODE)
        if str(request.url) == DEVICE_TOKEN_URL:
            return httpx2.Response(200, json=APPROVED)
        return httpx2.Response(400, json={'error': 'invalid_grant'})

    async with client(handler) as http_client:
        flow = OpenAICodexDeviceOAuthFlow(http_client=http_client)
        await flow.start()
        with pytest.raises(CredentialsRefreshError, match='rerun the authorization flow'):
            await flow.wait_for_authorization()
