"""Cassette-backed HTTP tests for Fish Audio Agents REST preflight, tool sync, and session setup.

These complement the network-free `test_fishaudio_agents.py` unit tests and LiveKit simulator:
every REST call against `api.fish.audio` (`GET /v1/agent/agents/{id}`, versions, config, tools,
`POST`/`PATCH /v1/agent/tools`, atomic `POST .../publish` with `expected_config_hash`,
`POST /v1/agent/sessions`, and `POST /v1/agent/sessions/{id}/end`) is recorded against the real
Fish Audio API through `cassetter` and replayed offline in CI. LiveKit room joins are stubbed
at `_open_transport` so cassettes stay self-contained without a WebRTC signaling server.

To re-record from a clean agent with no attached tools (`overrides_allowed` including
`system_prompt`, published at v1+):

```bash
FISHAUDIO_TEST_AGENT_ID=<agent_id> uv run pytest --record-mode=rewrite \
    tests/realtime/test_fishaudio_agents_http.py::test_fishaudio_agents_sync_create_and_publish \
    tests/realtime/test_fishaudio_agents_http.py::test_fishaudio_agents_error_preflight_and_session \
    tests/realtime/test_fishaudio_agents_http.py::test_fishaudio_agents_sync_update_in_place_and_end_on_join_failure
```
"""

from __future__ import annotations as _annotations

import asyncio
import json
import os
from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from typing import Any

import httpx2
import pytest
from inline_snapshot import snapshot

from pydantic_ai import Agent
from pydantic_ai.messages import BinaryContent
from pydantic_ai.realtime import RealtimeError

from ..conftest import RequestCapture, try_import

with try_import() as imports_successful:
    from pydantic_ai.providers.fishaudio import FishAudioProvider
    from pydantic_ai.realtime.fishaudio_agents import (
        FishAudioAgentsRealtimeConnection,
        FishAudioAgentsRealtimeModel,
        FishAudioAgentsRealtimeModelSettings,
        _LiveKitTransport,  # pyright: ignore[reportPrivateUsage]
        _LiveKitTransportError,  # pyright: ignore[reportPrivateUsage]
        _TransportEvent,  # pyright: ignore[reportPrivateUsage]
    )

pytestmark = [
    pytest.mark.vcr,
    pytest.mark.skipif(not imports_successful(), reason='livekit not installed'),
]

# Purpose-built test agent id used when recording the HTTP cassettes; not a secret, and pins
# the recorded REST paths for offline replay.
AGENT_ID = os.environ.get('FISHAUDIO_TEST_AGENT_ID', 'ebeb52dd22d34ea3b046ced8017a2975')


@dataclass
class _StubLiveKitTransport:
    """Minimal `_LiveKitTransport` stub used while recording/replaying real REST cassettes."""

    local_identity: str = 'user_local'
    is_connected: bool = True
    is_reconnecting: bool = False
    published: list[tuple[str, dict[str, Any]]] = field(default_factory=list[tuple[str, dict[str, Any]]])
    sent_audio: list[bytes] = field(default_factory=list[bytes])
    closed: bool = False
    _never: asyncio.Event = field(default_factory=asyncio.Event)

    async def publish_data(self, payload: bytes, *, topic: str) -> None:
        self.published.append((topic, json.loads(payload.decode('utf-8'))))

    async def send_audio(self, pcm: bytes) -> None:
        self.sent_audio.append(pcm)

    async def next_event(self) -> _TransportEvent:
        await self._never.wait()
        raise AssertionError('unreachable')  # pragma: no cover

    async def close(self) -> None:
        self.closed = True


def _attach_stub_transport(
    model: FishAudioAgentsRealtimeModel,
) -> tuple[_StubLiveKitTransport, list[tuple[str, str]]]:
    transport = _StubLiveKitTransport()
    connect_calls: list[tuple[str, str]] = []

    @asynccontextmanager
    async def _stub_open(
        url: str,
        token: str,
        *,
        input_sample_rate: int,
        output_sample_rate: int,
        connect_timeout: float,
        publish_audio: bool,
    ) -> AsyncGenerator[_LiveKitTransport]:
        connect_calls.append((url, token))
        try:
            yield transport
        finally:
            await transport.close()

    model._open_transport = _stub_open  # pyright: ignore[reportPrivateUsage]
    return transport, connect_calls


def _capture_methods(request_capture: RequestCapture) -> list[tuple[str, str]]:
    """Record `(method, path)` alongside `request_capture` bodies so tests assert the exact wire sequence."""
    calls: list[tuple[str, str]] = []

    async def _record(request: httpx2.Request) -> None:
        calls.append((request.method, request.url.path))

    request_capture.client.event_hooks['request'].append(_record)
    return calls


def _request_json(request_capture: RequestCapture, calls: list[tuple[str, str]], method: str, path: str) -> Any:
    """Return the single JSON body captured for `(method, path)` (distinguishing `POST`/`PATCH` from `GET`)."""
    [raw] = [raw for call, raw in zip(calls, request_capture.raw_bodies) if call == (method, path)]
    return json.loads(raw)


async def test_fishaudio_agents_sync_create_and_publish(
    fishaudio_api_key: str, request_capture: RequestCapture
) -> None:
    """`fishaudio_agents_tool_sync='sync'` creates a client tool, publishes with `expected_config_hash`, and starts a session."""
    calls = _capture_methods(request_capture)
    provider = FishAudioProvider(api_key=fishaudio_api_key, http_client=request_capture.client)
    model = FishAudioAgentsRealtimeModel(
        AGENT_ID,
        provider=provider,
        settings=FishAudioAgentsRealtimeModelSettings(
            fishaudio_agents_tool_sync='sync',
            fishaudio_agents_record_audio=False,
        ),
    )
    transport, connect_calls = _attach_stub_transport(model)
    agent = Agent(instructions='Answer in one short sentence.')

    @agent.tool_plain
    def get_weather(city: str) -> str:
        """Look up the current weather for a city."""
        return f'Sunny and 22C in {city}.'  # pragma: no cover

    async with agent.realtime(model).session() as session:
        await session.send(BinaryContent(data=b'\x00\x00', media_type='audio/pcm'))
        connection = session._connection  # pyright: ignore[reportPrivateUsage]
        assert isinstance(connection, FishAudioAgentsRealtimeConnection)
        assert connection.session_id.startswith('sess_')

    assert calls == snapshot(
        [
            ('GET', f'/v1/agent/agents/{AGENT_ID}'),
            ('GET', f'/v1/agent/agents/{AGENT_ID}/versions'),
            ('GET', f'/v1/agent/agents/{AGENT_ID}/versions/3'),
            ('GET', f'/v1/agent/agents/{AGENT_ID}/config'),
            ('GET', '/v1/agent/tools'),
            ('POST', '/v1/agent/tools'),
            ('POST', f'/v1/agent/agents/{AGENT_ID}/publish'),
            ('POST', '/v1/agent/sessions'),
        ]
    )
    assert _request_json(request_capture, calls, 'POST', '/v1/agent/tools') == snapshot(
        {
            'tool_type': 'client',
            'name': 'get_weather',
            'description': 'Look up the current weather for a city.',
            'parameters': {
                'additionalProperties': False,
                'properties': {'city': {'type': 'string'}},
                'required': ['city'],
                'type': 'object',
            },
            'parameter_mode': 'strict',
            'expects_response': True,
        }
    )
    assert request_capture.body(f'/v1/agent/agents/{AGENT_ID}/publish') == snapshot(
        {
            'expected_config_hash': 'sha256:9ac9d8fcb882d90ecde5c6f4a7b42b180198cd507ee2c42be961139b92680fa7',
            'version_title': 'Sync client tools from Pydantic AI',
            'config': {'tools': {'tool_ids': ['6be6a78c8dba42d0aef3f45047534ce1']}},
        }
    )
    assert request_capture.body('/v1/agent/sessions') == snapshot(
        {
            'agent_id': AGENT_ID,
            'overrides': {'system_prompt': 'Answer in one short sentence.'},
            'record_audio': False,
        }
    )
    assert len(connect_calls) == 1
    assert connect_calls[0][0].startswith('wss://')
    assert connect_calls[0][1]
    assert transport.sent_audio == [b'\x00\x00']
    assert ('client-event', {'type': 'user.hangup'}) in transport.published
    assert transport.closed is True


async def test_fishaudio_agents_error_preflight_and_session(
    fishaudio_api_key: str, request_capture: RequestCapture
) -> None:
    """Default `fishaudio_agents_tool_sync='error'` matches the real server-normalized stored tool schema and creates a session."""
    calls = _capture_methods(request_capture)
    provider = FishAudioProvider(api_key=fishaudio_api_key, http_client=request_capture.client)
    model = FishAudioAgentsRealtimeModel(
        AGENT_ID,
        provider=provider,
        settings=FishAudioAgentsRealtimeModelSettings(
            fishaudio_agents_record_audio=False,
        ),
    )
    transport, connect_calls = _attach_stub_transport(model)
    agent = Agent(instructions='Answer in one short sentence.')

    @agent.tool_plain
    def get_weather(city: str) -> str:
        """Look up the current weather for a city."""
        return f'Sunny and 22C in {city}.'  # pragma: no cover

    async with agent.realtime(model).session() as session:
        connection = session._connection  # pyright: ignore[reportPrivateUsage]
        assert isinstance(connection, FishAudioAgentsRealtimeConnection)
        assert connection.session_id.startswith('sess_')

    assert calls == snapshot(
        [
            ('GET', f'/v1/agent/agents/{AGENT_ID}'),
            ('GET', f'/v1/agent/agents/{AGENT_ID}/versions'),
            ('GET', f'/v1/agent/agents/{AGENT_ID}/versions/4'),
            ('GET', '/v1/agent/tools/6be6a78c8dba42d0aef3f45047534ce1'),
            ('POST', '/v1/agent/sessions'),
        ]
    )
    assert request_capture.body('/v1/agent/sessions') == snapshot(
        {
            'agent_id': AGENT_ID,
            'overrides': {'system_prompt': 'Answer in one short sentence.'},
            'record_audio': False,
        }
    )
    assert len(connect_calls) == 1
    assert connect_calls[0][0].startswith('wss://')
    assert transport.closed is True


async def test_fishaudio_agents_sync_update_in_place_and_end_on_join_failure(
    fishaudio_api_key: str, request_capture: RequestCapture
) -> None:
    """`fishaudio_agents_tool_sync='sync'` patches a changed tool in place, publishes, and ends the pending session on LiveKit join failure."""
    calls = _capture_methods(request_capture)
    provider = FishAudioProvider(api_key=fishaudio_api_key, http_client=request_capture.client)
    model = FishAudioAgentsRealtimeModel(
        AGENT_ID,
        provider=provider,
        settings=FishAudioAgentsRealtimeModelSettings(
            fishaudio_agents_tool_sync='sync',
            fishaudio_agents_record_audio=False,
        ),
    )

    @asynccontextmanager
    async def _fail_open(
        url: str,
        token: str,
        *,
        input_sample_rate: int,
        output_sample_rate: int,
        connect_timeout: float,
        publish_audio: bool,
    ) -> AsyncGenerator[_LiveKitTransport]:
        raise _LiveKitTransportError('simulated LiveKit join failure')
        yield  # pragma: no cover

    model._open_transport = _fail_open  # pyright: ignore[reportPrivateUsage]
    agent = Agent(instructions='Answer in one short sentence.')

    @agent.tool_plain
    def get_weather(city: str, unit: str = 'celsius') -> str:
        """Look up the current weather forecast for a city."""
        return f'Sunny and 22 {unit} in {city}.'  # pragma: no cover

    with pytest.raises(RealtimeError, match='simulated LiveKit join failure'):
        async with agent.realtime(model).session():
            pass  # pragma: no cover

    assert calls == snapshot(
        [
            ('GET', f'/v1/agent/agents/{AGENT_ID}'),
            ('GET', f'/v1/agent/agents/{AGENT_ID}/versions'),
            ('GET', f'/v1/agent/agents/{AGENT_ID}/versions/4'),
            ('GET', '/v1/agent/tools/6be6a78c8dba42d0aef3f45047534ce1'),
            ('GET', f'/v1/agent/agents/{AGENT_ID}/config'),
            ('GET', '/v1/agent/tools'),
            ('GET', '/v1/agent/tools/6be6a78c8dba42d0aef3f45047534ce1/agents'),
            ('PATCH', '/v1/agent/tools/6be6a78c8dba42d0aef3f45047534ce1'),
            ('GET', f'/v1/agent/agents/{AGENT_ID}/config'),
            ('POST', f'/v1/agent/agents/{AGENT_ID}/publish'),
            ('POST', '/v1/agent/sessions'),
            ('POST', '/v1/agent/sessions/sess_0d93575e-63bc-4a73-bd94-2d5a43bd1373/end'),
        ]
    )
    assert _request_json(
        request_capture, calls, 'PATCH', '/v1/agent/tools/6be6a78c8dba42d0aef3f45047534ce1'
    ) == snapshot(
        {
            'name': 'get_weather',
            'description': 'Look up the current weather forecast for a city.',
            'parameters': {
                'additionalProperties': False,
                'properties': {
                    'city': {'type': 'string'},
                    'unit': {'default': 'celsius', 'type': 'string'},
                },
                'required': ['city'],
                'type': 'object',
            },
            'parameter_mode': 'strict',
            'expects_response': True,
        }
    )
    assert request_capture.body(f'/v1/agent/agents/{AGENT_ID}/publish') == snapshot(
        {
            'expected_config_hash': 'sha256:786ed94a85d7c20f4291e09badb48a39cefc2c6fd34f55eb65e4e6a4682c64fa',
            'version_title': 'Sync client tools from Pydantic AI',
        }
    )
    assert request_capture.body('/v1/agent/sessions') == snapshot(
        {
            'agent_id': AGENT_ID,
            'overrides': {'system_prompt': 'Answer in one short sentence.'},
            'record_audio': False,
        }
    )
