"""A realtime model's WebSocket dial follows a redirect within the same host and refuses one to another host.

Each model dials, through the `websockets` client, a local server that answers `/start` with a redirect to `/landed`.
"""

from __future__ import annotations as _annotations

from collections.abc import AsyncIterator, Callable
from dataclasses import dataclass, field
from typing import Any, Literal
from unittest import mock

import pytest

from pydantic_ai.models import ModelRequestParameters

from ..conftest import try_import

with try_import() as imports_successful:
    from websockets.asyncio.server import ServerConnection, serve
    from websockets.datastructures import Headers
    from websockets.exceptions import InvalidStatus
    from websockets.http11 import Request, Response

    from pydantic_ai.providers.openai import OpenAIProvider
    from pydantic_ai.realtime import WebRTCSession, _websocket
    from pydantic_ai.realtime.openai import OpenAIRealtimeModel
    from pydantic_ai.realtime.openai_live import OpenAILiveModel

    from .test_connect_errors import MESSAGES, MODELS, imports_successful as models_importable

pytestmark = pytest.mark.skipif(
    not (imports_successful() and models_importable()), reason='realtime provider dependencies not installed'
)

Target = Literal['same host', 'another host', 'none']


@dataclass
class RedirectServer:
    port: int
    landed: list[str] = field(default_factory=list[str])
    target: Target = 'same host'

    def process_request(self, connection: ServerConnection, request: Request) -> Response | None:
        if request.path.startswith('/landed'):
            self.landed.append(request.path)
            return None
        if self.target == 'none':
            return Response(403, 'Forbidden', Headers(), b'')
        host = '127.0.0.1' if self.target == 'same host' else 'localhost'
        return Response(307, 'Redirect', Headers([('Location', f'ws://{host}:{self.port}/landed')]), b'')


async def _close(connection: ServerConnection) -> None:
    await connection.close()


@pytest.fixture
async def server() -> AsyncIterator[RedirectServer]:
    redirects = RedirectServer(port=0)
    async with serve(_close, '127.0.0.1', 0, process_request=redirects.process_request, server_header=None) as running:
        redirects.port = next(iter(running.sockets)).getsockname()[1]
        yield redirects


def _pinned(server: RedirectServer) -> Callable[..., _websocket.RealtimeConnect]:
    """The real `RealtimeConnect`, aimed at the local server whatever URL the model builds."""
    dial = _websocket.RealtimeConnect

    def pinned(uri: str, **kwargs: Any) -> _websocket.RealtimeConnect:
        return dial(f'ws://127.0.0.1:{server.port}/start', **kwargs)

    return pinned


@pytest.mark.parametrize('target', ['same host', 'another host'])
@pytest.mark.parametrize('model_name', ['openai', 'azure', 'elevenlabs', 'xai', 'openai_live', 'elevenlabs_agents'])
async def test_dial_follows_a_redirect_only_within_the_same_host(
    model_name: str, target: Target, server: RedirectServer
) -> None:
    """Each realtime dial this module covers, as the `rejector` tests in `test_connect_errors.py` reach each one."""
    server.target = target
    with mock.patch.object(_websocket, 'RealtimeConnect', _pinned(server)):
        with pytest.raises(Exception) as exc_info:
            async with MODELS[model_name]().connect(
                messages=MESSAGES, model_settings=None, model_request_parameters=ModelRequestParameters()
            ):
                pass  # pragma: no cover
    assert server.landed == (['/landed'] if target == 'same host' else [])
    assert ('redirects to another host' in str(exc_info.value)) == (target == 'another host')


@pytest.mark.parametrize('target', ['same host', 'another host'])
@pytest.mark.parametrize('model_name', ['openai', 'openai_live'])
async def test_sideband_follows_a_redirect_only_within_the_same_host(
    model_name: str, target: Target, server: RedirectServer
) -> None:
    server.target = target
    model = (
        OpenAIRealtimeModel('gpt-realtime', provider=OpenAIProvider(api_key='sk-test'))
        if model_name == 'openai'
        else OpenAILiveModel('gpt-live-1', provider=OpenAIProvider(api_key='sk-test'))
    )
    with mock.patch.object(_websocket, 'RealtimeConnect', _pinned(server)):
        with pytest.raises(Exception) as exc_info:
            async with model.connect_webrtc(
                WebRTCSession(provider_name='openai', session_id='call_1'),
                messages=MESSAGES,
                model_settings=None,
                model_request_parameters=ModelRequestParameters(),
            ):
                pass  # pragma: no cover
    assert server.landed == (['/landed'] if target == 'same host' else [])
    assert ('redirects to another host' in str(exc_info.value)) == (target == 'another host')


async def test_a_rejected_upgrade_is_raised_as_it_is(server: RedirectServer) -> None:
    server.target = 'none'
    with pytest.raises(InvalidStatus) as exc_info:
        async with _websocket.RealtimeConnect(f'ws://127.0.0.1:{server.port}/start'):
            pass  # pragma: no cover
    assert exc_info.value.response.status_code == 403
