"""Cassette-backed HTTP and LiveKit WebRTC tests for Fish Audio Agents.

These complement the network-free `test_fishaudio_agents.py` unit tests and LiveKit simulator:
every REST call against `api.fish.audio` (`GET /v1/agent/agents/{id}`, versions, config, tools,
`POST`/`PATCH /v1/agent/tools`, atomic `POST .../publish` with `expected_config_hash`,
`POST /v1/agent/sessions`, and `POST /v1/agent/sessions/{id}/end`) is recorded against the real
Fish Audio API through `cassetter` and replayed offline in CI. The three REST-focused tests stub
LiveKit room joins at `_open_transport`; `test_fishaudio_agents_live_webrtc_session` records both
the REST calls and the real LiveKit WebRTC transport stream (via `tests/realtime/livekit_cassettes.py`)
into `cassettes/test_fishaudio_agents_http_and_http/` and replays both offline.

To re-record the three REST tests sequentially against a clean, published agent (`FISHAUDIO_TEST_AGENT_ID`)
with no attached tools and `overrides_allowed` including `system_prompt` (the three tests chain through
remote version bumps and an in-place tool `PATCH`, so start from a fresh toolless agent):

```bash
FISHAUDIO_TEST_AGENT_ID=<rest_agent_id> uv run pytest --record-mode=rewrite -p no:randomly \
    tests/realtime/test_fishaudio_agents_http.py::test_fishaudio_agents_sync_create_and_publish \
    tests/realtime/test_fishaudio_agents_http.py::test_fishaudio_agents_error_preflight_and_session \
    tests/realtime/test_fishaudio_agents_http.py::test_fishaudio_agents_sync_update_in_place_and_end_on_join_failure
```

To re-record the end-to-end LiveKit WebRTC session against a dedicated agent
(`FISHAUDIO_TEST_LIVE_WEBRTC_AGENT_ID`) with `overrides_allowed` including `system_prompt` and
`first_message`, and the `get_weather` client tool attached and published:

```bash
FISHAUDIO_TEST_LIVE_WEBRTC_AGENT_ID=<webrtc_agent_id> uv run pytest --record-mode=rewrite \
    tests/realtime/test_fishaudio_agents_http.py::test_fishaudio_agents_live_webrtc_session
```
"""

from __future__ import annotations as _annotations

import asyncio
import json
import os
from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import anyio
import httpx2
import pytest
from inline_snapshot import snapshot

from pydantic_ai import Agent
from pydantic_ai.messages import (
    BinaryContent,
    ModelMessagesTypeAdapter,
    ModelResponse,
    PartDeltaEvent,
    SpeechPart,
    SpeechPartDelta,
    ToolCallPart,
    ToolReturnPart,
)
from pydantic_ai.realtime import RealtimeError, RealtimeTurnCompleteEvent
from pydantic_ai.realtime.lifecycle import StaleEvent
from tests._timeouts import READINESS_WAIT_TIMEOUT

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

    from .livekit_cassettes import _LiveKitReplayTransport, attach_livekit_cassette  # pyright: ignore[reportPrivateUsage]
    from .simulation._conformance import LifecycleChecker

pytestmark = [
    pytest.mark.vcr,
    pytest.mark.skipif(not imports_successful(), reason='livekit not installed'),
]

# Purpose-built test agent ids used when recording the HTTP and LiveKit cassettes; not secrets,
# and pin the recorded REST paths for offline replay.
AGENT_ID = os.environ.get('FISHAUDIO_TEST_AGENT_ID', 'ebeb52dd22d34ea3b046ced8017a2975')
LIVE_WEBRTC_AGENT_ID = os.environ.get('FISHAUDIO_TEST_LIVE_WEBRTC_AGENT_ID', '0dd63d1f7383433a968b124307ba858a')
LIVEKIT_CASSETTES_DIR = Path(__file__).parent / 'cassettes' / 'test_fishaudio_agents_http_and_http'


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
    tool_responses: dict[str, dict[str, Any]] = {}

    async def _capture_tool_response(response: httpx2.Response) -> None:
        if response.request.url.path.startswith('/v1/agent/tools/'):
            await response.aread()
            tool_responses[response.request.url.path] = response.json()

    request_capture.client.event_hooks['response'].append(_capture_tool_response)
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
    stored_tool = tool_responses['/v1/agent/tools/6be6a78c8dba42d0aef3f45047534ce1']
    assert {
        key: stored_tool[key]
        for key in ('name', 'description', 'tool_type', 'parameters', 'parameter_mode', 'expects_response')
    } == snapshot(
        {
            'name': 'get_weather',
            'description': 'Look up the current weather for a city.',
            'tool_type': 'client',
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


async def test_fishaudio_agents_live_webrtc_session(
    fishaudio_api_key: str,
    assets_path: Path,
    request_capture: RequestCapture,
    request: pytest.FixtureRequest,
) -> None:
    """Record and replay an end-to-end Fish Audio LiveKit WebRTC session (fixed opener, spoken user audio, tool call, interrupt, follow-up)."""
    record_mode = request.config.getoption('record_mode')
    cassette_path = LIVEKIT_CASSETTES_DIR / 'test_fishaudio_agents_live_webrtc_session.yaml'

    model = FishAudioAgentsRealtimeModel(
        LIVE_WEBRTC_AGENT_ID,
        provider=FishAudioProvider(api_key=fishaudio_api_key, http_client=request_capture.client),
        settings=FishAudioAgentsRealtimeModelSettings(
            fishaudio_agents_tool_sync='error',
            fishaudio_agents_record_audio=False,
            fishaudio_agents_first_message='Hello! Ready to help.',
            fishaudio_agents_session_name='pydantic-ai-live-webrtc',
            fishaudio_agents_timezone='UTC',
            fishaudio_agents_metadata={'suite': 'pydantic-ai'},
            fishaudio_agents_context={'current_time': True},
        ),
    )
    attach_livekit_cassette(model, cassette_path, record_mode=record_mode)
    agent = Agent(
        instructions=(
            'You are a helpful voice assistant. Always call get_weather when asked about weather. Keep answers concise.'
        )
    )

    @agent.tool_plain
    def get_weather(city: str) -> str:
        """Look up the current weather for a city."""
        return f'Sunny and 22C in {city}.'

    turns = 0
    counting_sent = False
    interrupted_sent = False

    async with agent.realtime(model).session(audio_retention='output_audio') as session:
        connection = session._connection  # pyright: ignore[reportPrivateUsage]
        assert isinstance(connection, FishAudioAgentsRealtimeConnection)
        session_id = connection.session_id
        assert session_id.startswith('sess_')

        with anyio.fail_after(READINESS_WAIT_TIMEOUT):
            async for event in session:  # pragma: no branch
                if (
                    isinstance(event, PartDeltaEvent)
                    and isinstance(event.delta, SpeechPartDelta)
                    and counting_sent
                    and not interrupted_sent
                    and event.delta.transcript_delta
                ):
                    interrupted_sent = True
                    await session.interrupt()
                    await session.send('Stop counting and just say done.')
                elif isinstance(event, RealtimeTurnCompleteEvent):
                    turns += 1
                    if turns == 1:
                        # Opener completed; send a spoken user turn (24 kHz mono PCM16 + 1s trailing silence).
                        pcm = assets_path.joinpath('marcelo_24khz.pcm').read_bytes() + bytes(48_000)
                        for start in range(0, len(pcm), 4800):
                            await session.send_audio(pcm[start : start + 4800])
                    elif turns == 2:
                        # Spoken turn completed; now ask a tool-calling question.
                        await session.send('What is the weather in Tokyo?')
                    elif turns == 3:
                        counting_sent = True
                        await session.send('Count slowly out loud from 1 to 20, saying each number as a full word.')
                    else:
                        break

        messages = session.all_messages()
        usage = session.usage

    # Parity-matrix history invariants: opener response first, spoken user request/response, tool pair, JSON round-trip.
    assert turns == 4
    assert interrupted_sent is True
    assert messages[0].kind == 'response'
    opener_speech = [p for p in messages[0].parts if isinstance(p, SpeechPart)]
    assert len(opener_speech) == 1
    assert 'hello' in (opener_speech[0].transcript or '').lower()
    assert opener_speech[0].audio is not None
    after_opener = messages[1:]
    assert [m.kind for m in after_opener] == ['request', 'response'] * (len(after_opener) // 2)
    spoken_user = [p for p in messages[1].parts if isinstance(p, SpeechPart) and p.speaker == 'user']
    assert len(spoken_user) == 1
    assert 'marcelo' in (spoken_user[0].transcript or '').lower()
    tool_call_indices = [idx for idx, msg in enumerate(messages) if any(isinstance(p, ToolCallPart) for p in msg.parts)]
    assert len(tool_call_indices) == 1
    tool_idx = tool_call_indices[0]
    assert [p.tool_name for p in messages[tool_idx].parts if isinstance(p, ToolCallPart)] == ['get_weather']
    assert sorted(p.tool_call_id for p in messages[tool_idx].parts if isinstance(p, ToolCallPart)) == sorted(
        p.tool_call_id for p in messages[tool_idx + 1].parts if isinstance(p, ToolReturnPart)
    )
    weather_answer = ' '.join(
        p.transcript or '' for p in messages[tool_idx + 2].parts if isinstance(p, SpeechPart)
    ).lower()
    assert 'sunny' in weather_answer and 'tokyo' in weather_answer
    assert ModelMessagesTypeAdapter.validate_json(ModelMessagesTypeAdapter.dump_json(messages)) == messages

    responses = [m for m in messages if isinstance(m, ModelResponse)]
    assert usage.requests == len(responses)
    assert usage.unmeasured_requests == len(responses)
    assert all(r.usage.unmeasured_requests == 1 for r in responses)
    assert all(r.provider_details == {'session_id': session_id} for r in responses)
    assert any(r.state == 'interrupted' for r in responses)
    assistant_speech = [p for r in responses for p in r.parts if isinstance(p, SpeechPart)]
    assert assistant_speech
    assert any(p.audio is not None for p in assistant_speech)
    final_transcript = ' '.join(p.transcript or '' for p in responses[-1].parts if isinstance(p, SpeechPart)).lower()
    assert 'done' in final_transcript

    # Replay the recording's inbound frames directly through `FishAudioAgentsRealtimeConnection` and
    # verify the codec lifecycle contract with `LifecycleChecker`.
    replay = await _LiveKitReplayTransport.from_path(cassette_path)
    assert replay.agent_kind == 'PARTICIPANT_KIND_AGENT'
    inbound = [entry for entry in replay._interactions if entry['direction'] == 'received']  # pyright: ignore[reportPrivateUsage]
    sent_data = [
        entry
        for entry in replay._interactions  # pyright: ignore[reportPrivateUsage]
        if entry['direction'] == 'sent' and entry['kind'] == 'data'
    ]
    assert sent_data and all(entry.get('destination_identities') == ['agent_remote'] for entry in sent_data)
    inputs_sent = sum(
        1 for entry in sent_data if entry['payload'].get('type') in ('user.message', 'client_tool.result')
    )
    await replay.close()

    inbound_only = _LiveKitReplayTransport(local_identity=replay.local_identity, interactions=inbound)
    conformance_conn = FishAudioAgentsRealtimeConnection(inbound_only, session_id='sess_conformance')
    checker = LifecycleChecker(lifecycle=True, inputs_sent=lambda: inputs_sent)
    async for frame in conformance_conn.frames():
        for event in frame:
            assert not isinstance(event, StaleEvent)
            checker.feed(event)
    checker.finish()
    await inbound_only.close()
    assert checker.issues == []
    assert request_capture.body('/v1/agent/sessions') == snapshot(
        {
            'agent_id': LIVE_WEBRTC_AGENT_ID,
            'overrides': {
                'system_prompt': (
                    'You are a helpful voice assistant. Always call get_weather when asked about weather. '
                    'Keep answers concise.'
                ),
                'first_message': 'Hello! Ready to help.',
            },
            'name': 'pydantic-ai-live-webrtc',
            'timezone': 'UTC',
            'context': {'current_time': True},
            'metadata': {'suite': 'pydantic-ai'},
            'record_audio': False,
        }
    )
