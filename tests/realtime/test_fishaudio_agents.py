"""Offline unit, mock-room, and transport cassette tests for `FishAudioAgentsRealtimeModel`.

Real Fish Audio REST preflight, tool sync, publish, session-creation, session-end, and live
LiveKit WebRTC interactions are recorded with `cassetter` and `livekit_cassettes.py` in
`test_fishaudio_agents_http.py` and replayed offline in CI. This module covers REST edge cases,
LiveKit room transport lifecycle, wire codec behavior, and the LiveKit cassette recorder/replayer
deterministically offline via `FakeFishRest`, `FakeLiveKitTransport`, and `_FakeRoom`.
"""

from __future__ import annotations as _annotations

import asyncio
import json
from collections.abc import AsyncGenerator, Callable
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from pathlib import Path
from types import MappingProxyType
from typing import Any, Literal

import anyio
import httpx
import httpx2
import pytest
from inline_snapshot import snapshot
from pydantic import BaseModel

from pydantic_ai import Agent, StructuredDict, Tool
from pydantic_ai._http import AsyncHTTPClient
from pydantic_ai.exceptions import PydanticAIDeprecationWarning, UnsupportedSettingWarning, UserError
from pydantic_ai.messages import (
    AudioUrl,
    BinaryAudio,
    CachePoint,
    FunctionToolResultEvent,
    ModelRequest,
    ModelResponse,
    NativeToolCallPart,
    NativeToolReturnPart,
    PartDeltaEvent,
    PartStartEvent,
    RealtimeResponseInterruptedEvent,
    RealtimeSessionErrorEvent,
    RealtimeSessionReconnectEvent,
    RealtimeTurnCompleteEvent,
    SpeechPart,
    SpeechPartDelta,
    SystemPromptPart,
    TextContent,
    TextPart,
    ToolCallPart,
    ToolReturnPart,
)
from pydantic_ai.providers import Provider
from pydantic_ai.providers.fishaudio import FishAudioProvider
from pydantic_ai.realtime import RealtimeError, RealtimeEvent, RealtimeModelProfileSpec
from pydantic_ai.realtime.codec import (
    CommitAudio,
    TextContext,
    ToolResult,
)
from pydantic_ai.realtime.lifecycle import RealtimeFrame
from pydantic_ai.settings import ToolOrOutput
from pydantic_ai.tools import ToolDefinition

from .._timeouts import READINESS_WAIT_TIMEOUT
from ..conftest import no_leaked_tasks, try_import
from .ws_helpers import parameters_with_hidden_tools

with try_import() as imports_successful:
    from livekit import rtc
    from livekit.rtc.participant import PublishDataError, PublishTrackError
    from opentelemetry.sdk.trace import TracerProvider
    from opentelemetry.sdk.trace.export import SimpleSpanProcessor
    from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

    from pydantic_ai.models.instrumented import InstrumentationSettings
    from pydantic_ai.realtime import fishaudio_agents as rt_fish
    from pydantic_ai.realtime.fishaudio_agents import (
        FishAudioAgentsContextSettings,
        FishAudioAgentsRealtimeConnection,
        FishAudioAgentsRealtimeModel,
        FishAudioAgentsRealtimeModelSettings,
        _AgentStateEvent,  # pyright: ignore[reportPrivateUsage]
        _AudioChunkEvent,  # pyright: ignore[reportPrivateUsage]
        _DataEvent,  # pyright: ignore[reportPrivateUsage]
        _DisconnectEvent,  # pyright: ignore[reportPrivateUsage]
        _LiveKitRoomTransport,  # pyright: ignore[reportPrivateUsage]
        _LiveKitTransport,  # pyright: ignore[reportPrivateUsage]
        _LiveKitTransportError,  # pyright: ignore[reportPrivateUsage]
        _ReconnectEvent,  # pyright: ignore[reportPrivateUsage]
        _TranscriptionEvent,  # pyright: ignore[reportPrivateUsage]
        _TransportEvent,  # pyright: ignore[reportPrivateUsage]
    )

pytestmark = pytest.mark.skipif(not imports_successful(), reason='livekit not installed')

AGENT_ID = 'agent_fish_test'
PCM_CHUNK = b'\x01\x02' * 480  # 20ms at 24kHz mono PCM16


class _SearchFilter(BaseModel):
    tag: str


# --- Test doubles ---------------------------------------------------------------------------------


@dataclass
class FakeLiveKitTransport:
    """In-memory `_LiveKitTransport` for deterministic offline protocol tests."""

    local_identity: str = 'user_local'
    connected: bool = True
    reconnecting: bool = False
    published_data: list[tuple[str, dict[str, Any]]] = field(default_factory=list[tuple[str, dict[str, Any]]])
    sent_audio: list[bytes] = field(default_factory=list[bytes])
    closed: bool = False
    _queue: asyncio.Queue[_TransportEvent | Exception] = field(init=False)
    _published_event: asyncio.Event = field(default_factory=asyncio.Event)

    def __post_init__(self) -> None:
        self._queue = asyncio.Queue()

    @property
    def is_connected(self) -> bool:
        return self.connected and not self.closed

    @property
    def is_reconnecting(self) -> bool:
        return self.reconnecting

    def push(self, event: _TransportEvent | Exception) -> None:
        self._queue.put_nowait(event)

    def push_agent_event(self, payload: dict[str, Any], *, topic: str | None = 'agent-event') -> None:
        self.push(_DataEvent(topic=topic, payload=json.dumps(payload).encode('utf-8')))

    async def publish_data(self, payload: bytes, *, topic: str) -> None:
        if not self.is_connected or self.reconnecting:
            raise _LiveKitTransportError('transport disconnected or reconnecting')
        self.published_data.append((topic, json.loads(payload.decode('utf-8'))))
        self._published_event.set()

    async def send_audio(self, pcm: bytes) -> None:
        self.sent_audio.append(pcm)

    async def next_event(self) -> _TransportEvent:
        item = await self._queue.get()
        if isinstance(item, Exception):
            raise item
        return item

    async def close(self) -> None:
        self.closed = True
        self.connected = False


@dataclass
class FakeFishRest:
    """In-memory Fish Audio `/v1/agent/*` REST service."""

    publication_state: str = 'live'
    overrides_allowed: list[str] = field(
        default_factory=lambda: ['system_prompt', 'first_message', 'voice_id', 'language', 'asr.model', 'llm.fallback']
    )
    live_version_number: int = 2
    live_config_hash: str = 'sha256:live_v2'
    draft_config_hash: str = 'sha256:live_v2'
    live_tool_ids: list[str] = field(default_factory=list[str])
    draft_tool_ids: list[str] = field(default_factory=list[str])
    tools: dict[str, dict[str, Any]] = field(default_factory=dict[str, dict[str, Any]])
    tool_dependents: dict[str, list[dict[str, str]]] = field(default_factory=dict[str, list[dict[str, str]]])
    session_response: dict[str, Any] = field(
        default_factory=lambda: {
            'session_id': 'sess_123',
            'expires_at': '2026-12-06T22:00:00Z',
            'max_duration_seconds': 1800,
            'transport': 'livekit',
            'livekit_url': 'wss://livekit.fish.test',
            'token': 'jwt_single_use',
        }
    )
    requests: list[tuple[str, str, dict[str, Any] | None, dict[str, str]]] = field(
        default_factory=list[tuple[str, str, dict[str, Any] | None, dict[str, str]]]
    )
    _next_tool_id: int = 1
    custom_handler: Callable[[httpx2.Request], httpx2.Response | None] | None = None

    def make_client(self) -> httpx2.AsyncClient:
        return httpx2.AsyncClient(transport=httpx2.MockTransport(self._handle))

    def _handle(self, request: httpx2.Request) -> httpx2.Response:
        body = json.loads(request.content.decode('utf-8')) if request.content else None
        self.requests.append((request.method, request.url.path, body, dict(request.headers)))
        if self.custom_handler is not None and (override := self.custom_handler(request)) is not None:
            return override
        path = request.url.path
        if path.startswith('/v1/agent/agents/'):
            return self._handle_agent_request(request.method, path, body)
        if path.startswith('/v1/agent/tools'):
            return self._handle_tool_request(request.method, path, body)
        if request.method == 'POST' and path == '/v1/agent/sessions':
            return httpx2.Response(201, json=self.session_response)
        if request.method == 'POST' and path.startswith('/v1/agent/sessions/') and path.endswith('/end'):
            return httpx2.Response(204)
        raise AssertionError(f'unhandled {request.method} {path}')  # pragma: no cover

    def _handle_agent_request(self, method: str, path: str, body: dict[str, Any] | None) -> httpx2.Response:
        if method == 'GET' and path == f'/v1/agent/agents/{AGENT_ID}':
            return httpx2.Response(
                200,
                json={
                    'agent_id': AGENT_ID,
                    'workspace_id': 'ws_1',
                    'name': 'Test Agent',
                    'status': 'active',
                    'publication_state': self.publication_state,
                    'overrides_allowed': self.overrides_allowed,
                },
            )
        if method == 'GET' and path == f'/v1/agent/agents/{AGENT_ID}/versions':
            versions = (
                [{'version_number': self.live_version_number, 'config_hash': self.live_config_hash, 'is_live': True}]
                if self.publication_state == 'live'
                else []
            )
            return httpx2.Response(200, json={'versions': versions, 'has_more': False})
        if method == 'GET' and path == f'/v1/agent/agents/{AGENT_ID}/versions/{self.live_version_number}':
            return httpx2.Response(
                200,
                json={
                    'version_number': self.live_version_number,
                    'config_hash': self.live_config_hash,
                    'is_live': True,
                    'config': {'tools': {'enabled': True, 'tool_ids': list(self.live_tool_ids)}},
                },
            )
        if method == 'GET' and path == f'/v1/agent/agents/{AGENT_ID}/config':
            return httpx2.Response(
                200,
                json={
                    'agent_id': AGENT_ID,
                    'config_hash': self.draft_config_hash,
                    'tools': {'enabled': True, 'tool_ids': list(self.draft_tool_ids)},
                },
            )
        if method == 'POST' and path == f'/v1/agent/agents/{AGENT_ID}/publish':
            return self._handle_publish(body)
        raise AssertionError(f'unhandled {method} {path}')  # pragma: no cover

    def _handle_publish(self, body: dict[str, Any] | None) -> httpx2.Response:
        assert body is not None
        if body.get('expected_config_hash') != self.draft_config_hash:
            return httpx2.Response(409, json={'error': 'draft_changed'})
        cfg = body['config']
        self.draft_tool_ids = list(cfg['tools']['tool_ids'])
        self.draft_config_hash = f'{self.draft_config_hash}_published'
        self.live_tool_ids = list(self.draft_tool_ids)
        self.live_config_hash = self.draft_config_hash
        self.live_version_number += 1
        return httpx2.Response(
            200,
            json={
                'version_number': self.live_version_number,
                'config_hash': self.live_config_hash,
                'published_at': '2026-12-06T21:00:00Z',
                'is_live': True,
                'created': True,
                'config': {'tools': {'enabled': True, 'tool_ids': list(self.live_tool_ids)}},
            },
        )

    def _handle_tool_request(self, method: str, path: str, body: dict[str, Any] | None) -> httpx2.Response:
        if method == 'GET' and path == '/v1/agent/tools':
            summaries = [
                {
                    'tool_id': tid,
                    'workspace_id': 'ws_1',
                    'name': tool['name'],
                    'description': tool.get('description', ''),
                    'tool_type': tool.get('tool_type', 'client'),
                }
                for tid, tool in self.tools.items()
            ]
            return httpx2.Response(200, json={'tools': summaries, 'has_more': False})
        if method == 'POST' and path == '/v1/agent/tools':
            assert body is not None
            tid = f'tool_created_{self._next_tool_id}'
            self._next_tool_id += 1
            stored = {'tool_id': tid, 'workspace_id': 'ws_1', 'timeout_seconds': 30, **body}
            self.tools[tid] = stored
            return httpx2.Response(201, json=stored)
        if path.startswith('/v1/agent/tools/') and path.endswith('/agents') and method == 'GET':
            tid = path.removeprefix('/v1/agent/tools/').removesuffix('/agents')
            deps = self.tool_dependents.get(tid, [{'agent_id': AGENT_ID, 'name': 'Test Agent'}])
            return httpx2.Response(200, json={'agents': deps, 'total': len(deps)})
        if path.startswith('/v1/agent/tools/'):
            tid = path.removeprefix('/v1/agent/tools/')
            if tid not in self.tools:
                return httpx2.Response(404, json={'detail': 'not found'})
            if method == 'GET':
                return httpx2.Response(200, json=self.tools[tid])
        raise AssertionError(f'unhandled {method} {path}')  # pragma: no cover


def _make_model(
    rest: FakeFishRest,
    transport: FakeLiveKitTransport,
    *,
    settings: FishAudioAgentsRealtimeModelSettings | None = None,
    profile: RealtimeModelProfileSpec | None = None,
    connect_error: Exception | None = None,
) -> FishAudioAgentsRealtimeModel:
    provider = FishAudioProvider(api_key='fish-test-key', http_client=rest.make_client())
    model = FishAudioAgentsRealtimeModel(
        AGENT_ID,
        provider=provider,
        settings=settings,
        profile=profile,
    )

    @asynccontextmanager
    async def _fake_open(
        url: str,
        token: str,
        *,
        input_sample_rate: int,
        output_sample_rate: int,
        connect_timeout: float,
        publish_audio: bool,
    ) -> AsyncGenerator[_LiveKitTransport]:
        if connect_error is not None:
            raise connect_error
        try:
            yield transport
        finally:
            await transport.close()

    model._open_transport = _fake_open  # pyright: ignore[reportPrivateUsage]
    return model


# --- Profile & constructor tests ------------------------------------------------------------------
# Not VCR: pure local profile defaults, constructor validation, and pre-request guards that never
# reach the network (or pin internal sample-rate/override wiring a cassette matcher cannot check).


async def test_profile_flags_are_honest() -> None:
    model = FishAudioAgentsRealtimeModel(AGENT_ID, provider=FishAudioProvider(api_key='k'))
    assert model.model_name == AGENT_ID
    assert model.system == 'fishaudio'
    assert model.profile == snapshot(
        {
            'async_tool_call_mode': 'never',
            'audio_input_sample_rate': 24000,
            'audio_output_sample_rate': 24000,
            'context_window': None,
            'emits_input_speech_events': False,
            'image_input_requires_response': False,
            'output_speech_timestamp_granularity': None,
            'response_usage_covers_context': False,
            'responses_are_requests': True,
            'supported_native_tools': frozenset(),
            'supports_appending_voice_instructions': False,
            'supports_async_tool_calls': False,
            'supports_context_input': False,
            'supports_image_input': False,
            'supports_interruption': True,
            'supports_manual_turn_control': False,
            'supports_output_truncation': False,
            'supports_seeding_audio': False,
            'supports_seeding_images': False,
            'supports_session_seeding': False,
            'supports_system_messages': False,
            'supports_text_output': True,
            'supports_thinking': False,
            'supports_tool_return_schema': False,
            'supports_tool_updates': False,
            'supports_webrtc': False,
            'synthesizes_turn_boundary': True,
        }
    )

    rest = FakeFishRest()
    transport = FakeLiveKitTransport()
    seen_rates: list[tuple[int, int]] = []
    custom = FishAudioAgentsRealtimeModel(
        AGENT_ID,
        provider=FishAudioProvider(api_key='fish-test-key', http_client=rest.make_client()),
        settings=FishAudioAgentsRealtimeModelSettings(fishaudio_agents_tool_sync='off'),
        profile={'audio_input_sample_rate': 16000, 'audio_output_sample_rate': 48000},
    )
    assert custom.audio_input_sample_rate == 16000
    assert custom.audio_output_sample_rate == 48000

    @asynccontextmanager
    async def _recording_open(
        url: str,
        token: str,
        *,
        input_sample_rate: int,
        output_sample_rate: int,
        connect_timeout: float,
        publish_audio: bool,
    ) -> AsyncGenerator[_LiveKitTransport]:
        seen_rates.append((input_sample_rate, output_sample_rate))
        yield transport

    custom._open_transport = _recording_open  # pyright: ignore[reportPrivateUsage]
    async with Agent().realtime(custom).session() as session:
        transport.push_agent_event({'type': 'session.ended', 'reason': 'user_hangup'})
        _ = [e async for e in session]
    assert seen_rates == [(16000, 48000)]


def test_model_rejects_foreign_provider() -> None:
    class _ForeignProvider(Provider[AsyncHTTPClient]):
        @property
        def name(self) -> str:
            return 'foreign'

        @property
        def base_url(self) -> str:
            raise NotImplementedError

        @property
        def client(self) -> AsyncHTTPClient:
            raise NotImplementedError

    with pytest.raises(UserError, match='requires a `FishAudioProvider`'):
        FishAudioAgentsRealtimeModel(AGENT_ID, provider=_ForeignProvider())


# --- Preflight, settings, overrides, transport validation ----------------------------------------
# Not VCR: pins pre-request override/setting guards, exact outbound REST payload shapes (which VCR
# matchers do not assert on), and malformed/non-TLS server responses no live Fish Audio session emits.


@pytest.mark.parametrize(
    ('settings', 'register_tools', 'expected_match'),
    [
        pytest.param({'turn_detection': False}, ['lookup'], 'turn_detection', id='turn_detection_false'),
        pytest.param(
            {'fishaudio_agents_first_message': 'Hi', 'fishaudio_agents_first_message_prompt': 'Greet'},
            ['lookup'],
            'mutually exclusive',
            id='first_message_mutually_exclusive',
        ),
        pytest.param({'tool_choice': 'required'}, ['lookup'], "can't force a tool call", id='forced_tool_choice'),
        pytest.param(
            {'tool_choice': 'none'},
            ['lookup'],
            'per-session `tool_choice` restrictions',
            id='tool_choice_none_with_tools',
        ),
        pytest.param(
            {'tool_choice': 'none'},
            [],
            'per-session `tool_choice` restrictions',
            id='tool_choice_none_without_tools',
        ),
        pytest.param(
            {'tool_choice': ToolOrOutput(function_tools=['lookup'])},
            ['lookup', 'other'],
            'per-session `tool_choice` restrictions',
            id='tool_choice_subset_allowlist',
        ),
    ],
)
async def test_settings_and_tool_choice_validation_guards(
    settings: FishAudioAgentsRealtimeModelSettings,
    register_tools: list[str],
    expected_match: str,
) -> None:
    rest = FakeFishRest()
    transport = FakeLiveKitTransport()
    agent = Agent()
    for name in register_tools:

        async def _tool(arg: str) -> str:
            """Tool description."""
            raise NotImplementedError  # pragma: no cover

        _tool.__name__ = name
        agent.tool_plain(_tool)

    model = _make_model(rest, transport, settings=settings)
    with pytest.raises(UserError, match=expected_match):
        async with agent.realtime(model).session():
            pass  # pragma: no cover


async def test_override_permissions_checked_and_payload_built_with_traceparent() -> None:
    rest = FakeFishRest(overrides_allowed=['voice_id'])
    transport = FakeLiveKitTransport()
    agent = Agent(instructions='Be terse.')
    model = _make_model(
        rest,
        transport,
        settings={
            'fishaudio_agents_voice_id': 'v1',
            'fishaudio_agents_language': 'ja',
            'fishaudio_agents_first_message': 'Hello!',
        },
    )
    with pytest.raises(UserError) as exc_info:
        async with agent.realtime(model).session():
            pass  # pragma: no cover
    assert '`system_prompt`' in str(exc_info.value)
    assert '`language`' in str(exc_info.value)
    assert '`first_message`' in str(exc_info.value)
    assert '`voice_id`' not in str(exc_info.value)

    # Now permit all overrides and verify session creation payload + W3C traceparent header.
    rest.overrides_allowed = [
        'system_prompt',
        'first_message',
        'voice_id',
        'language',
        'asr.model',
        'llm.fallback',
    ]
    rest.requests.clear()
    settings = FishAudioAgentsRealtimeModelSettings(
        fishaudio_agents_voice_id='v1',
        fishaudio_agents_language='ja',
        fishaudio_agents_first_message_prompt='Greet warmly',
        fishaudio_agents_first_message_start='wait_for_caller',
        fishaudio_agents_first_message_max_wait_ms=2500,
        fishaudio_agents_first_message_interruptible=False,
        fishaudio_agents_asr_model='deepgram:nova-3',
        fishaudio_agents_llm_fallback={'mode': 'manual', 'models': [{'model': 'google/gemini-3.8-flash'}]},
        fishaudio_agents_dynamic_variables={'name': 'Ada'},
        fishaudio_agents_llm_extra_body={'thread_id': 't1'},
        fishaudio_agents_end_user_id='user_42',
        fishaudio_agents_session_name='Support call',
        fishaudio_agents_timezone='Asia/Tokyo',
        fishaudio_agents_client_timezone='UTC',
        fishaudio_agents_context=FishAudioAgentsContextSettings(current_time=False),
        fishaudio_agents_metadata={'plan': 'pro'},
        fishaudio_agents_tool_events=False,
        fishaudio_agents_record_audio=False,
        fishaudio_agents_overrides={'voice_id': 'v_override', 'extra': {'nested': 1}},
        fishaudio_agents_tool_sync='off',
    )
    model = _make_model(rest, transport, settings=settings)

    tracer_provider = TracerProvider()
    tracer = tracer_provider.get_tracer(__name__)
    with tracer.start_as_current_span('outer'):
        async with agent.realtime(model).session() as session:
            transport.push_agent_event({'type': 'session.ended', 'reason': 'user_hangup'})
            _ = [e async for e in session]

    session_reqs = [req for req in rest.requests if req[0] == 'POST' and req[1] == '/v1/agent/sessions']
    assert len(session_reqs) == 1
    _, _, body, headers = session_reqs[0]
    assert headers.get('authorization') == 'Bearer fish-test-key'
    assert 'traceparent' in {k.lower() for k in headers}
    assert body == snapshot(
        {
            'agent_id': 'agent_fish_test',
            'overrides': {
                'system_prompt': 'Be terse.',
                'first_message_prompt': 'Greet warmly',
                'first_message_start': 'wait_for_caller',
                'first_message_max_wait_ms': 2500,
                'first_message_interruptible': False,
                'voice_id': 'v_override',
                'language': 'ja',
                'asr': {'model': 'deepgram:nova-3'},
                'llm': {'fallback': {'mode': 'manual', 'models': [{'model': 'google/gemini-3.8-flash'}]}},
                'extra': {'nested': 1},
            },
            'name': 'Support call',
            'timezone': 'Asia/Tokyo',
            'client_timezone': 'UTC',
            'context': {'current_time': False},
            'dynamic_variables': {'name': 'Ada'},
            'end_user_id': 'user_42',
            'metadata': {'plan': 'pro'},
            'llm_extra_body': {'thread_id': 't1'},
            'tool_events': False,
            'record_audio': False,
        }
    )


async def test_unrecognized_session_transport_raises_realtime_error() -> None:
    """An unrecognized `transport` value from `POST /v1/agent/sessions` raises `RealtimeError`."""
    rest = FakeFishRest(
        session_response={
            'session_id': 's1',
            'transport': 'future_quic',
            'livekit_url': 'wss://x',
            'token': 't',
        }
    )
    model = _make_model(rest, FakeLiveKitTransport(), settings={'fishaudio_agents_tool_sync': 'off'})
    with pytest.raises(RealtimeError, match="Unsupported Fish Audio Agents session transport 'future_quic'"):
        async with Agent().realtime(model).session():
            pass  # pragma: no cover


async def test_missing_livekit_credentials_raises_realtime_error() -> None:
    """Missing `livekit_url` or `token` in the session response raises `RealtimeError`."""
    rest = FakeFishRest(session_response={'session_id': 's1', 'transport': 'livekit', 'livekit_url': None, 'token': ''})
    model = _make_model(rest, FakeLiveKitTransport(), settings={'fishaudio_agents_tool_sync': 'off'})
    with pytest.raises(RealtimeError, match='missing `livekit_url` or `token`'):
        async with Agent().realtime(model).session():
            pass  # pragma: no cover


async def test_livekit_connect_failure_maps_to_realtime_error() -> None:
    """A `_LiveKitTransportError` during connect is surfaced as `RealtimeError`."""
    model = _make_model(
        FakeFishRest(),
        FakeLiveKitTransport(),
        connect_error=_LiveKitTransportError('handshake failed'),
        settings=FishAudioAgentsRealtimeModelSettings(fishaudio_agents_tool_sync='off'),
    )
    with pytest.raises(RealtimeError, match='handshake failed'):
        async with Agent().realtime(model).session():
            pass  # pragma: no cover


async def test_rest_transport_error_maps_to_realtime_error() -> None:
    """Network errors from the Fish Audio REST client are surfaced as `RealtimeError`."""

    def _boom(req: httpx2.Request) -> httpx2.Response:
        raise httpx2.ConnectError('network down')

    model = _make_model(
        FakeFishRest(custom_handler=_boom), FakeLiveKitTransport(), settings={'fishaudio_agents_tool_sync': 'off'}
    )
    with pytest.raises(RealtimeError, match='Could not reach the Fish Audio API'):
        async with Agent().realtime(model).session():
            pass  # pragma: no cover


@pytest.mark.parametrize('mode', ['off', 'error'])
async def test_unpublished_agent_rejected(mode: Literal['off', 'error']) -> None:
    """Connecting to a draft-only agent fails with `UserError` in both `'off'` and `'error'` tool-sync modes."""
    rest = FakeFishRest(publication_state='draft')
    model = _make_model(rest, FakeLiveKitTransport(), settings={'fishaudio_agents_tool_sync': mode})
    with pytest.raises(UserError, match='no published version yet'):
        async with Agent().realtime(model).session():
            pass  # pragma: no cover


async def test_unsupported_settings_warnings() -> None:
    rest = FakeFishRest()
    transport = FakeLiveKitTransport()
    agent = Agent()

    @agent.tool_plain
    async def ping() -> str:
        """Ping."""
        raise NotImplementedError

    model = _make_model(
        rest,
        transport,
        settings={
            'fishaudio_agents_tool_sync': 'off',
            'parallel_tool_calls': False,
            'reconnect': {'max_attempts': 2},
        },
    )
    with pytest.warns(UnsupportedSettingWarning) as record:
        async with agent.realtime(model).session() as session:
            transport.push_agent_event({'type': 'session.ended', 'reason': 'user_hangup'})
            _ = [e async for e in session]
    warning_messages = [str(w.message) for w in record]
    assert any('parallel_tool_calls' in msg for msg in warning_messages)
    assert any('reconnect' in msg for msg in warning_messages)


# --- Tool sync & draft/publish safety -------------------------------------------------------------
# Not VCR: exercises multi-agent shared-tool cloning, orphan adoption, draft config_hash drift,
# 409 publish conflicts, and pagination/cursor-loop guards that require synthetic workspace states.


async def test_tool_sync_error_mode_reports_all_mismatches() -> None:
    agent = Agent()

    @agent.tool_plain
    async def search(query: str, filt: _SearchFilter | None = None) -> str:
        """Search items."""
        raise NotImplementedError

    @agent.tool_plain
    async def missing_remote(x: str) -> str:
        """Not on server."""
        raise NotImplementedError

    rest = FakeFishRest(
        live_tool_ids=['t_search', 't_extra', 't_webhook', 't_dangling'],
        draft_tool_ids=['t_search', 't_extra', 't_webhook', 't_dangling'],
        tools={
            't_search': {
                'tool_id': 't_search',
                'name': 'search',
                'description': 'Old description',
                'tool_type': 'client',
                'parameters': {'type': 'object', 'properties': {'query': {'type': 'integer'}}, 'required': ['query']},
                'expects_response': False,
            },
            't_extra': {
                'tool_id': 't_extra',
                'name': 'extra_remote',
                'description': 'Extra',
                'tool_type': 'client',
                'parameters': {'type': 'object', 'properties': {}},
                'expects_response': True,
            },
            # Server-side webhook tool is ignored by client tool comparison.
            't_webhook': {
                'tool_id': 't_webhook',
                'name': 'server_lookup',
                'description': 'Webhook',
                'tool_type': 'webhook',
                'parameters': {'type': 'object', 'properties': {}},
            },
        },
    )
    model = _make_model(rest, FakeLiveKitTransport(), settings={'fishaudio_agents_tool_sync': 'error'})
    with pytest.raises(UserError) as exc_info:
        async with agent.realtime(model).session():
            pass  # pragma: no cover
    msg = str(exc_info.value)
    assert "tool 'missing_remote' is not configured on the agent" in msg
    assert "agent client tool 'extra_remote' is not defined by this agent run" in msg
    assert "tool 'search' differs in description" in msg
    assert "tool 'search' differs in parameters schema" in msg
    assert "agent client tool 'search' has `expects_response` disabled" in msg
    assert 'server_lookup' not in msg


async def test_hidden_tools_are_left_out_of_error_and_sync_modes() -> None:
    """Tools hidden from the model aren't preflighted in `'error'` mode or created/published in `'sync'` mode."""
    visible = ToolDefinition(
        name='lookup',
        description='Look up an item.',
        parameters_json_schema={'type': 'object', 'properties': {'query': {'type': 'string'}}, 'required': ['query']},
    )
    params = parameters_with_hidden_tools(visible)

    error_rest = FakeFishRest(
        live_tool_ids=['t_lookup'],
        draft_tool_ids=['t_lookup'],
        tools={
            't_lookup': {
                'tool_id': 't_lookup',
                'name': 'lookup',
                'description': 'Look up an item.',
                'tool_type': 'client',
                'parameters': {'type': 'object', 'properties': {'query': {'type': 'string'}}, 'required': ['query']},
                'expects_response': True,
            }
        },
    )
    error_model = _make_model(error_rest, FakeLiveKitTransport(), settings={'fishaudio_agents_tool_sync': 'error'})
    async with error_model.connect(
        messages=[ModelRequest(parts=[])],
        model_settings=None,
        model_request_parameters=params,
    ):
        pass
    assert not any(req[0] == 'POST' and req[1] == '/v1/agent/tools' for req in error_rest.requests)

    sync_rest = FakeFishRest(live_tool_ids=[], draft_tool_ids=[], tools={})
    sync_model = _make_model(sync_rest, FakeLiveKitTransport(), settings={'fishaudio_agents_tool_sync': 'sync'})
    async with sync_model.connect(
        messages=[ModelRequest(parts=[])],
        model_settings=None,
        model_request_parameters=params,
    ):
        pass
    created = [
        body['name']
        for method, path, body, _ in sync_rest.requests
        if method == 'POST' and path == '/v1/agent/tools' and body is not None
    ]
    assert created == ['lookup']
    assert [sync_rest.tools[tid]['name'] for tid in sync_rest.live_tool_ids] == ['lookup']


async def test_tool_sync_refuses_dirty_draft_before_any_mutation() -> None:
    agent = Agent()

    @agent.tool_plain
    async def lookup(order_id: str) -> str:
        """Look up order."""
        raise NotImplementedError

    rest = FakeFishRest(
        live_config_hash='sha256:live_v2',
        draft_config_hash='sha256:dirty_draft',
        live_tool_ids=[],
        draft_tool_ids=[],
    )
    model = _make_model(rest, FakeLiveKitTransport(), settings={'fishaudio_agents_tool_sync': 'sync'})
    with pytest.raises(UserError, match='already has unpublished changes'):
        async with agent.realtime(model).session():
            pass  # pragma: no cover

    # Zero write requests were made.
    assert not any(method in ('POST', 'PATCH', 'DELETE') for method, _, _, _ in rest.requests)


async def test_tool_sync_rejects_invalid_tool_name_before_any_mutation() -> None:
    agent = Agent()

    @agent.tool_plain(name='_reserved_name')
    async def bad_tool() -> str:
        """Starts with underscore."""
        raise NotImplementedError

    rest = FakeFishRest()
    model = _make_model(rest, FakeLiveKitTransport(), settings={'fishaudio_agents_tool_sync': 'sync'})
    with pytest.raises(UserError, match='does not match Fish Audio client tool naming rules'):
        async with agent.realtime(model).session():
            pass  # pragma: no cover
    assert not any(method in ('POST', 'PATCH', 'DELETE') for method, _, _, _ in rest.requests)


async def test_tool_sync_replaces_differing_tool_via_repoint_and_is_idempotent() -> None:
    """`tool_sync='sync'` leaves differing attached tools untouched, creates a new tool, swaps `tool_ids` at publish, and is idempotent."""
    agent = Agent()

    @agent.tool_plain
    async def owned_tool(city: str) -> str:
        """Updated weather lookup."""
        raise NotImplementedError  # pragma: no cover

    rest = FakeFishRest(
        live_tool_ids=['t_owned'],
        draft_tool_ids=['t_owned'],
        tools={
            't_owned': {
                'tool_id': 't_owned',
                'name': 'owned_tool',
                'description': 'Old weather',
                'tool_type': 'client',
                'parameters': {'type': 'object', 'properties': {'city': {'type': 'string'}}, 'required': ['city']},
                'expects_response': True,
                'timeout_seconds': 90,
                'mock_responses': [{'name': 'sunny', 'status_code': 200, 'body': '{}'}],
            },
        },
        tool_dependents={'t_owned': [{'agent_id': AGENT_ID, 'name': 'Test Agent'}]},
    )
    transport = FakeLiveKitTransport()
    model = _make_model(rest, transport, settings={'fishaudio_agents_tool_sync': 'sync'})
    async with agent.realtime(model).session() as session:
        transport.push_agent_event({'type': 'session.ended', 'reason': 'user_hangup'})
        _ = [e async for e in session]

    assert not any(req[0] == 'PATCH' for req in rest.requests)
    create_reqs = [req for req in rest.requests if req[0] == 'POST' and req[1] == '/v1/agent/tools']
    assert len(create_reqs) == 1
    create_body = create_reqs[0][2]
    assert create_body is not None
    assert set(create_body.keys()) == {
        'tool_type',
        'name',
        'description',
        'parameters',
        'parameter_mode',
        'expects_response',
    }
    assert rest.tools['t_owned']['description'] == 'Old weather'
    assert rest.tools['t_owned']['timeout_seconds'] == 90
    assert rest.tools['t_owned']['mock_responses'] == [{'name': 'sunny', 'status_code': 200, 'body': '{}'}]
    assert rest.live_tool_ids == ['tool_created_1']
    assert rest.draft_tool_ids == ['tool_created_1']
    publish_reqs = [
        req for req in rest.requests if req[0] == 'POST' and req[1] == f'/v1/agent/agents/{AGENT_ID}/publish'
    ]
    assert len(publish_reqs) == 1
    assert publish_reqs[0][2] == {
        'expected_config_hash': 'sha256:live_v2',
        'version_title': 'Sync client tools from Pydantic AI',
        'config': {'tools': {'tool_ids': ['tool_created_1']}},
    }

    # Second connect with identical tools makes zero write calls.
    rest.requests.clear()
    transport2 = FakeLiveKitTransport()
    model2 = _make_model(rest, transport2, settings={'fishaudio_agents_tool_sync': 'sync'})
    async with agent.realtime(model2).session() as session:
        transport2.push_agent_event({'type': 'session.ended', 'reason': 'user_hangup'})
        _ = [e async for e in session]
    assert not any(method in ('POST', 'PATCH') and path != '/v1/agent/sessions' for method, path, _, _ in rest.requests)


async def test_tool_sync_creates_dedicated_copy_for_shared_tool() -> None:
    """When a differing attached tool is shared with another agent, `tool_sync='sync'` leaves it untouched and publishes a new tool."""
    agent = Agent()

    @agent.tool_plain
    async def shared_tool(code: str) -> str:
        """Updated shared tool."""
        raise NotImplementedError  # pragma: no cover

    rest = FakeFishRest(
        live_tool_ids=['t_shared'],
        draft_tool_ids=['t_shared'],
        tools={
            't_shared': {
                'tool_id': 't_shared',
                'name': 'shared_tool',
                'description': 'Old shared',
                'tool_type': 'client',
                'parameters': {'type': 'object', 'properties': {'code': {'type': 'string'}}, 'required': ['code']},
                'expects_response': True,
            },
        },
        tool_dependents={
            't_shared': [{'agent_id': AGENT_ID, 'name': 'Test Agent'}, {'agent_id': 'other_agent', 'name': 'Other'}],
        },
    )
    transport = FakeLiveKitTransport()
    model = _make_model(rest, transport, settings={'fishaudio_agents_tool_sync': 'sync'})
    async with agent.realtime(model).session() as session:
        transport.push_agent_event({'type': 'session.ended', 'reason': 'user_hangup'})
        _ = [e async for e in session]

    assert not any(req[0] == 'PATCH' and req[1] == '/v1/agent/tools/t_shared' for req in rest.requests)
    assert rest.live_tool_ids == ['tool_created_1']


async def test_tool_sync_adopts_free_orphan_and_skips_busy_orphan() -> None:
    """`tool_sync='sync'` skips matching orphans used by another agent and adopts a free matching orphan."""
    agent = Agent()

    @agent.tool_plain
    async def orphan_tool(query: str) -> str:
        """Matches unattached orphan."""
        raise NotImplementedError  # pragma: no cover

    orphan_schema = {
        'type': 'object',
        'properties': {'query': {'type': 'string'}},
        'required': ['query'],
        'additionalProperties': False,
    }
    rest = FakeFishRest(
        live_tool_ids=[],
        draft_tool_ids=[],
        tools={
            't_orphan_busy': {
                'tool_id': 't_orphan_busy',
                'name': 'orphan_tool',
                'description': 'Matches unattached orphan.',
                'tool_type': 'client',
                'parameters': orphan_schema,
                'expects_response': True,
            },
            't_orphan_free': {
                'tool_id': 't_orphan_free',
                'name': 'orphan_tool',
                'description': 'Matches unattached orphan.',
                'tool_type': 'client',
                'parameters': orphan_schema,
                'expects_response': True,
            },
        },
        tool_dependents={
            't_orphan_busy': [{'agent_id': 'other_agent', 'name': 'Other'}],
            't_orphan_free': [],
        },
    )
    transport = FakeLiveKitTransport()
    model = _make_model(rest, transport, settings={'fishaudio_agents_tool_sync': 'sync'})
    async with agent.realtime(model).session() as session:
        transport.push_agent_event({'type': 'session.ended', 'reason': 'user_hangup'})
        _ = [e async for e in session]

    assert rest.live_tool_ids == ['t_orphan_free']


async def test_tool_sync_preserves_server_tools_and_detaches_stale_client_tools() -> None:
    """`tool_sync='sync'` keeps server-side webhook tools, creates new local tools, and detaches stale client tools."""
    agent = Agent()

    @agent.tool_plain
    async def brand_new(items: list[str]) -> str:
        """Created fresh."""
        raise NotImplementedError  # pragma: no cover

    rest = FakeFishRest(
        live_tool_ids=['t_webhook', 't_detached', 't_nameless'],
        draft_tool_ids=['t_webhook', 't_detached', 't_nameless'],
        tools={
            't_webhook': {
                'tool_id': 't_webhook',
                'name': 'crm_sync',
                'description': 'Server webhook',
                'tool_type': 'webhook',
                'parameters': {'type': 'object', 'properties': {}},
            },
            't_detached': {
                'tool_id': 't_detached',
                'name': 'stale_client',
                'description': 'Should be detached',
                'tool_type': 'client',
                'parameters': {'type': 'object', 'properties': {}},
                'expects_response': True,
            },
            't_nameless': {
                'tool_id': 't_nameless',
                'name': '',
                'description': 'Nameless client tool',
                'tool_type': 'client',
                'parameters': {'type': 'object', 'properties': {}},
                'expects_response': True,
            },
        },
    )
    transport = FakeLiveKitTransport()
    model = _make_model(rest, transport, settings={'fishaudio_agents_tool_sync': 'sync'})
    async with agent.realtime(model).session() as session:
        transport.push_agent_event({'type': 'session.ended', 'reason': 'user_hangup'})
        _ = [e async for e in session]

    assert rest.live_tool_ids == ['t_webhook', 'tool_created_1']


async def test_tool_sync_is_idempotent_when_schemas_match() -> None:
    """`tool_sync='sync'` performs no writes or publish on a second session when schemas already match."""
    agent = Agent()

    @agent.tool_plain
    async def brand_new(items: list[str]) -> str:
        """Created fresh."""
        raise NotImplementedError  # pragma: no cover

    rest = FakeFishRest(live_tool_ids=[], draft_tool_ids=[], tools={})
    transport = FakeLiveKitTransport()
    model = _make_model(rest, transport, settings={'fishaudio_agents_tool_sync': 'sync'})
    async with agent.realtime(model).session() as session:
        transport.push_agent_event({'type': 'session.ended', 'reason': 'user_hangup'})
        _ = [e async for e in session]

    writes_before = len([req for req in rest.requests if req[0] in ('POST', 'PATCH', 'PUT')])
    transport2 = FakeLiveKitTransport()
    model2 = _make_model(rest, transport2, settings={'fishaudio_agents_tool_sync': 'sync'})
    async with agent.realtime(model2).session() as session:
        transport2.push_agent_event({'type': 'session.ended', 'reason': 'user_hangup'})
        _ = [e async for e in session]

    writes_after = len([req for req in rest.requests if req[0] in ('POST', 'PATCH', 'PUT')])
    assert writes_after == writes_before + 1  # only the new session creation POST


async def test_tool_sync_version_and_workspace_pagination() -> None:
    """Pagination loops follow `next_cursor` and guard against repeated cursors."""
    agent = Agent()
    version_calls = 0
    tool_list_calls = 0

    def _paginated(request: httpx2.Request) -> httpx2.Response | None:
        nonlocal version_calls, tool_list_calls
        if request.url.path == f'/v1/agent/agents/{AGENT_ID}/versions':
            version_calls += 1
            if request.url.params.get('cursor') is None:
                return httpx2.Response(
                    200,
                    json={
                        'versions': [{'version_number': 1, 'config_hash': 'h1', 'is_live': False}],
                        'has_more': True,
                        'next_cursor': 'c2',
                    },
                )
            return httpx2.Response(
                200,
                json={
                    'versions': [{'version_number': 2, 'config_hash': 'sha256:live_v2', 'is_live': True}],
                    'has_more': False,
                },
            )
        if request.url.path == '/v1/agent/tools' and request.method == 'GET':
            tool_list_calls += 1
            if request.url.params.get('cursor') is None:
                return httpx2.Response(200, json={'tools': [], 'has_more': True, 'next_cursor': 'tc2'})
            return httpx2.Response(200, json={'tools': [], 'has_more': True, 'next_cursor': 'tc2'})  # repeated cursor
        return None

    @agent.tool_plain
    async def hello() -> str:
        """Say hello."""
        raise NotImplementedError

    rest = FakeFishRest(custom_handler=_paginated)
    transport = FakeLiveKitTransport()
    model = _make_model(rest, transport, settings={'fishaudio_agents_tool_sync': 'sync'})
    async with agent.realtime(model).session() as session:
        transport.push_agent_event({'type': 'session.ended', 'reason': 'user_hangup'})
        _ = [e async for e in session]
    assert version_calls == 2
    assert tool_list_calls == 2


@pytest.mark.parametrize(
    ('runaway_endpoint', 'expected_match'),
    [
        ('versions', 'version listing exceeded 2 pages'),
        ('tools', 'workspace tool listing exceeded 2 pages'),
    ],
)
async def test_pagination_page_limit_raises_on_runaway_cursors(
    monkeypatch: pytest.MonkeyPatch, runaway_endpoint: str, expected_match: str
) -> None:
    """Paginated Fish Audio listings fail cleanly instead of looping forever when `has_more` never clears."""
    monkeypatch.setattr(rt_fish, '_MAX_PAGINATION_PAGES', 2)
    agent = Agent()
    page_counter = 0

    def _runaway(request: httpx2.Request) -> httpx2.Response | None:
        nonlocal page_counter
        if runaway_endpoint == 'versions' and request.url.path == f'/v1/agent/agents/{AGENT_ID}/versions':
            page_counter += 1
            return httpx2.Response(
                200,
                json={
                    'versions': [{'version_number': page_counter, 'config_hash': f'h{page_counter}', 'is_live': False}],
                    'has_more': True,
                    'next_cursor': f'v_cursor_{page_counter}',
                },
            )
        if runaway_endpoint == 'tools' and request.url.path == '/v1/agent/tools' and request.method == 'GET':
            page_counter += 1
            return httpx2.Response(
                200,
                json={'tools': [], 'has_more': True, 'next_cursor': f't_cursor_{page_counter}'},
            )
        return None

    @agent.tool_plain
    async def hello() -> str:
        """Say hello."""
        raise NotImplementedError  # pragma: no cover

    rest = FakeFishRest(custom_handler=_runaway)
    transport = FakeLiveKitTransport()
    model = _make_model(rest, transport, settings={'fishaudio_agents_tool_sync': 'sync'})
    with pytest.raises(RealtimeError, match=expected_match):
        async with agent.realtime(model).session():
            pass  # pragma: no cover
    assert page_counter == 2


async def test_pagination_stops_on_empty_cursor() -> None:
    """Empty-string `next_cursor` terminates pagination immediately instead of issuing a second request."""
    agent = Agent()
    version_calls = 0
    tool_list_calls = 0

    @agent.tool_plain
    async def hello() -> str:
        """Say hello."""
        raise NotImplementedError  # pragma: no cover

    def _empty_version_cursor(request: httpx2.Request) -> httpx2.Response | None:
        nonlocal version_calls
        if request.url.path == f'/v1/agent/agents/{AGENT_ID}/versions':
            version_calls += 1
            return httpx2.Response(
                200,
                json={
                    'versions': [{'version_number': 1, 'config_hash': 'h1', 'is_live': False}],
                    'has_more': True,
                    'next_cursor': '',
                },
            )
        return None

    rest_v = FakeFishRest(custom_handler=_empty_version_cursor)
    model_v = _make_model(rest_v, FakeLiveKitTransport(), settings={'fishaudio_agents_tool_sync': 'sync'})
    with pytest.raises(UserError, match='has no published version yet'):
        async with agent.realtime(model_v).session():
            pass  # pragma: no cover
    assert version_calls == 1

    def _empty_tool_cursor(request: httpx2.Request) -> httpx2.Response | None:
        nonlocal tool_list_calls
        if request.url.path == '/v1/agent/tools' and request.method == 'GET':
            tool_list_calls += 1
            return httpx2.Response(200, json={'tools': [], 'has_more': True, 'next_cursor': ''})
        return None

    rest_t = FakeFishRest(custom_handler=_empty_tool_cursor)
    transport_t = FakeLiveKitTransport()
    model_t = _make_model(rest_t, transport_t, settings={'fishaudio_agents_tool_sync': 'sync'})
    async with agent.realtime(model_t).session() as session:
        transport_t.push_agent_event({'type': 'session.ended', 'reason': 'user_hangup'})
        _ = [e async for e in session]
    assert tool_list_calls == 1


# --- Live session protocol tests ------------------------------------------------------------------
# Not VCR: deterministically pins wire-codec state transitions (barge-in, straggler/abandoned segments,
# tool-call batching, malformed frames, reconnects, and error/hangup races) that a live WebRTC call
# cannot trigger reliably on demand; end-to-end live WebRTC is recorded in `test_fishaudio_agents_http.py`.


async def test_spoken_conversation_audio_transcripts_and_state_orderings(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(rt_fish, '_TRANSCRIPT_TAIL_GRACE', 0.02)
    rest = FakeFishRest()
    transport = FakeLiveKitTransport()
    agent = Agent()
    model = _make_model(rest, transport, settings={'fishaudio_agents_tool_sync': 'off'})

    async with agent.realtime(model).session() as session:
        # Stream user audio in.
        await session.send(BinaryAudio(data=PCM_CHUNK, media_type='audio/pcm'))
        assert transport.sent_audio == [PCM_CHUNK]

        # User interim (cumulative replacement) + final transcript.
        transport.push(
            _TranscriptionEvent(
                participant_identity='user_local',
                segment_id='u1',
                text='Hi there',
                is_final=False,
                is_delta=False,
                stream_closed=True,
            )
        )
        transport.push(
            _TranscriptionEvent(
                participant_identity='user_local',
                segment_id='u1',
                text='Hello there',
                is_final=True,
                is_delta=False,
                stream_closed=True,
            )
        )
        # Order A: agent speaks audio + incremental transcript + final transcript, then state -> listening.
        transport.push(_AgentStateEvent(state='speaking'))
        transport.push(_AudioChunkEvent(data=PCM_CHUNK))
        transport.push(
            _TranscriptionEvent(
                participant_identity='agent_1',
                segment_id='a1',
                text='Hi ',
                is_final=False,
                is_delta=True,
                stream_started=True,
            )
        )
        transport.push(
            _TranscriptionEvent(
                participant_identity='agent_1',
                segment_id='a1',
                text='Hi friend!',
                is_final=True,
                is_delta=False,
                stream_closed=True,
            )
        )
        transport.push(_AgentStateEvent(state='listening'))

        # Order B: state leaves speaking BEFORE open agent transcript stream finishes.
        transport.push(_AgentStateEvent(state='speaking'))
        transport.push(_AudioChunkEvent(data=PCM_CHUNK))
        transport.push(
            _TranscriptionEvent(
                participant_identity='agent_1',
                segment_id='a2',
                text='Second ',
                is_final=False,
                is_delta=True,
                stream_started=True,
            )
        )
        transport.push(_AgentStateEvent(state='idle'))
        transport.push(
            _TranscriptionEvent(
                participant_identity='agent_1',
                segment_id='a2',
                text='Second reply.',
                is_final=True,
                is_delta=False,
                stream_closed=True,
            )
        )
        transport.push_agent_event({'type': 'session.ended', 'reason': 'agent_hangup'})

        events = [e async for e in session]

    turn_completes = [e for e in events if isinstance(e, RealtimeTurnCompleteEvent)]
    assert len(turn_completes) == 2

    # Verify user interim cumulative replacement produced a replacement SpeechPartDelta.
    user_deltas = [
        e.delta
        for e in events
        if isinstance(e, PartDeltaEvent) and isinstance(e.delta, SpeechPartDelta) and e.delta.speaker == 'user'
    ]
    assert any(d.transcript == 'Hello there' for d in user_deltas)

    # Verify history structure and session_id on ModelResponse.provider_details.
    responses = [m for m in session.all_messages() if isinstance(m, ModelResponse)]
    assert len(responses) == 2
    assert responses[0].provider_details == {'session_id': 'sess_123'}
    assert isinstance(responses[0].parts[0], SpeechPart)
    assert responses[0].parts[0].transcript == 'Hi friend!'
    assert isinstance(responses[1].parts[0], SpeechPart)
    assert responses[1].parts[0].transcript == 'Second reply.'


async def test_text_only_mode_and_mid_session_system_prompt() -> None:
    rest = FakeFishRest()
    transport = FakeLiveKitTransport()
    agent = Agent()
    model = _make_model(
        rest,
        transport,
        settings={'fishaudio_agents_tool_sync': 'off', 'output_modality': 'text'},
    )

    async with agent.realtime(model).session() as session:
        await session.send('What is 2+2?')
        await session.send(SystemPromptPart('Answer in French.'))
        with pytest.raises(UserError, match='non-responding context'):
            await session.send('silent context', respond=False)

        # In text-only mode, unexpected audio chunks are ignored and final transcript ends the turn.
        transport.push(_AgentStateEvent(state='thinking'))
        transport.push(_AudioChunkEvent(data=PCM_CHUNK))
        transport.push(
            _TranscriptionEvent(
                participant_identity='agent_1',
                segment_id='t1',
                text='Quatre.',
                is_final=True,
                is_delta=False,
                stream_started=True,
                stream_closed=True,
            )
        )
        transport.push(_AgentStateEvent(state='idle'))
        transport.push_agent_event({'type': 'session.ended', 'reason': 'user_hangup'})
        _ = [e async for e in session]

    assert transport.published_data == [
        ('client-event', {'type': 'user.message', 'text': 'What is 2+2?', 'audio': False}),
        ('client-event', {'type': 'user.message', 'text': '<system>Answer in French.</system>', 'audio': False}),
    ]
    responses = [m for m in session.all_messages() if isinstance(m, ModelResponse)]
    assert len(responses) == 1
    assert responses[0].parts == [TextPart(content='Quatre.')]


async def test_client_tools_parallel_fire_and_forget_failure_and_native_tools(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(rt_fish, '_TOOL_CALL_BATCH_WINDOW', 0.01)
    rest = FakeFishRest()
    transport = FakeLiveKitTransport()
    agent = Agent()
    called: list[str] = []

    @agent.tool_plain
    async def get_price(sku: str) -> dict[str, int]:
        """Return price."""
        called.append(f'price:{sku}')
        return {'price': 42}

    @agent.tool_plain
    async def log_metric(event: str) -> str:
        """Fire and forget."""
        called.append(f'metric:{event}')
        return 'logged'

    model = _make_model(rest, transport, settings={'fishaudio_agents_tool_sync': 'off'})
    async with agent.realtime(model).session() as session:
        # Native webhook tool started + completed, and MCP tool completed with missed start (no-replay contract).
        transport.push_agent_event(
            {
                'type': 'tool.started',
                'callId': 'wh_1',
                'toolName': 'crm_fetch',
                'toolSource': 'webhook',
                'input': '{"id": 1}',
            }
        )
        transport.push_agent_event(
            {
                'type': 'tool.completed',
                'callId': 'wh_1',
                'toolName': 'crm_fetch',
                'toolSource': 'webhook',
                'output': '{"tier": "gold"}',
            }
        )
        transport.push_agent_event(
            {
                'type': 'tool.started',
                'callId': 'mcp_ok',
                'toolName': 'docs_search',
                'toolSource': 'mcp',
                'input': '{"q": "rag"}',
            }
        )
        transport.push_agent_event(
            {
                'type': 'tool.completed',
                'callId': 'mcp_ok',
                'toolName': 'docs_search',
                'toolSource': 'mcp',
                'output': '{"hits": 2}',
            }
        )
        transport.push_agent_event(
            {
                'type': 'tool.failed',
                'callId': 'mcp_1',
                'toolName': 'calendar',
                'toolSource': 'mcp',
                'input': '{"day": "mon"}',
                'error': 'timeout',
            }
        )
        # Client tool lifecycle events on `tool.*` must be ignored so they don't duplicate client tool calls.
        transport.push_agent_event(
            {'type': 'tool.started', 'callId': 'c1', 'toolName': 'get_price', 'toolSource': 'client'}
        )
        transport.push_agent_event(
            {'type': 'tool.completed', 'callId': 'c1', 'toolName': 'get_price', 'toolSource': 'client'}
        )
        transport.push_agent_event(
            {'type': 'tool.failed', 'callId': 'c2', 'toolName': 'broken_tool', 'toolSource': 'client', 'error': 'x'}
        )

        # Two parallel client tool calls + one fire-and-forget call.
        transport.push_agent_event(
            {
                'type': 'client_tool.call',
                'callId': 'c1',
                'toolName': 'get_price',
                'params': {'sku': 'A1'},
                'expectsResponse': True,
            }
        )
        transport.push_agent_event(
            {
                'type': 'client_tool.call',
                'callId': 'c3',
                'toolName': 'log_metric',
                'params': '{"event": "opened"}',
                'expectsResponse': False,
            }
        )

        # Wait until client_tool.result for c1 is published, then send agent's spoken reply and end cleanly.
        async def _finish_after_tool() -> None:
            while not any(ev.get('type') == 'client_tool.result' for _, ev in transport.published_data):
                transport._published_event.clear()  # pyright: ignore[reportPrivateUsage]
                await transport._published_event.wait()  # pyright: ignore[reportPrivateUsage]
            transport.push(_AgentStateEvent(state='speaking'))
            transport.push(
                _TranscriptionEvent(
                    participant_identity='agent_1',
                    segment_id='a_after',
                    text='It costs 42.',
                    is_final=True,
                    is_delta=False,
                    stream_started=True,
                    stream_closed=True,
                )
            )
            transport.push(_AgentStateEvent(state='listening'))
            transport.push_agent_event({'type': 'session.ended', 'reason': 'escalated'})

        driver = asyncio.create_task(_finish_after_tool())
        _ = [e async for e in session]
        await driver

    assert 'price:A1' in called
    assert 'metric:opened' in called
    # Only `c1` sent a `client_tool.result`; fire-and-forget `c3` did NOT.
    tool_results = [ev for _, ev in transport.published_data if ev.get('type') == 'client_tool.result']
    assert tool_results == [{'type': 'client_tool.result', 'callId': 'c1', 'result': {'price': 42}}]

    # Verify native parts (webhook + synthesized mcp) and client ToolCallPart/ToolReturnPart are in history.
    all_parts = [p for m in session.all_messages() for p in m.parts]
    native_calls = [p for p in all_parts if isinstance(p, NativeToolCallPart)]
    native_returns = [p for p in all_parts if isinstance(p, NativeToolReturnPart)]
    assert {(p.tool_name, p.tool_call_id) for p in native_calls} == {
        ('webhook:crm_fetch', 'wh_1'),
        ('mcp_server', 'mcp_ok'),
        ('mcp_server', 'mcp_1'),
    }
    assert {p.tool_call_id: p.args for p in native_calls if p.tool_name == 'mcp_server'} == {
        'mcp_ok': {'action': 'call_tool', 'tool_name': 'docs_search', 'tool_args': {'q': 'rag'}},
        'mcp_1': {'action': 'call_tool', 'tool_name': 'calendar', 'tool_args': {'day': 'mon'}},
    }
    assert {(p.tool_name, p.tool_call_id, p.outcome) for p in native_returns} == {
        ('webhook:crm_fetch', 'wh_1', 'success'),
        ('mcp_server', 'mcp_ok', 'success'),
        ('mcp_server', 'mcp_1', 'failed'),
    }
    assert any(isinstance(p, ToolCallPart) and p.tool_call_id == 'c1' for p in all_parts)
    assert any(isinstance(p, ToolReturnPart) and p.tool_call_id == 'c1' for p in all_parts)


async def test_interruption_barge_in_and_graceful_hangup() -> None:
    rest = FakeFishRest()
    transport = FakeLiveKitTransport()
    agent = Agent()
    model = _make_model(rest, transport, settings={'fishaudio_agents_tool_sync': 'off'})

    async with agent.realtime(model).session() as session:
        transport.push(_AgentStateEvent(state='speaking'))
        transport.push(_AudioChunkEvent(data=PCM_CHUNK))
        transport.push(
            _TranscriptionEvent(
                participant_identity='agent_1',
                segment_id='a1',
                text='Long answer...',
                is_final=False,
                is_delta=True,
                stream_started=True,
            )
        )
        # Wait for the audio/transcript to arrive, then interrupt explicitly.
        async for event in session:  # pragma: no branch
            if isinstance(event, PartStartEvent):  # pragma: no branch
                await session.interrupt()
                transport.push(
                    _TranscriptionEvent(
                        participant_identity='agent_1',
                        segment_id='a1',
                        text='Long',
                        is_final=True,
                        is_delta=False,
                        stream_closed=True,
                    )
                )
                transport.push(_AgentStateEvent(state='listening'))
                break

    # Explicit interrupt sent `user.interrupt`, and graceful client exit sent `user.hangup`.
    sent_types = [ev['type'] for _, ev in transport.published_data]
    assert 'user.interrupt' in sent_types
    assert 'user.hangup' in sent_types


async def test_malformed_frames_do_not_mutate_turn_state_and_unknown_events_ignored() -> None:
    rest = FakeFishRest()
    transport = FakeLiveKitTransport()
    agent = Agent()
    model = _make_model(rest, transport, settings={'fishaudio_agents_tool_sync': 'off'})

    async with agent.realtime(model).session() as session:
        # Unrelated topic ignored.
        transport.push(_DataEvent(topic='other-topic', payload=b'not json'))
        # Unknown event type & unknown extra fields ignored per forward-compat contract.
        transport.push_agent_event({'type': 'future.event.v2', 'extraField': 123})
        # Malformed UTF-8, invalid JSON, non-object JSON, and invalid known-event payload emit recoverable errors
        # without opening or corrupting turn state.
        transport.push(_DataEvent(topic='agent-event', payload=b'\xff\xfe'))
        transport.push(_DataEvent(topic='agent-event', payload=b'{broken'))
        transport.push(_DataEvent(topic='agent-event', payload=b'[1, 2, 3]'))
        transport.push_agent_event({'type': 'client_tool.call', 'callId': 123})  # missing toolName / wrong type
        # Provider coarse error event -> recoverable error.
        transport.push_agent_event({'type': 'error', 'code': 'provider_error'})

        # Valid turn still completes cleanly afterward!
        transport.push(_AgentStateEvent(state='speaking'))
        transport.push(
            _TranscriptionEvent(
                participant_identity='agent_1',
                segment_id='ok1',
                text='All good.',
                is_final=True,
                is_delta=False,
                stream_started=True,
                stream_closed=True,
            )
        )
        transport.push(_AgentStateEvent(state='idle'))
        transport.push_agent_event({'type': 'session.ended', 'reason': 'user_hangup'})

        events = [e async for e in session]

    errors = [e for e in events if isinstance(e, RealtimeSessionErrorEvent)]
    assert len(errors) == 5
    assert all(e.recoverable for e in errors)
    responses = [m for m in session.all_messages() if isinstance(m, ModelResponse)]
    assert len(responses) == 1
    assert isinstance(responses[0].parts[0], SpeechPart)
    assert responses[0].parts[0].transcript == 'All good.'


async def test_session_ended_error_reasons_disconnect_and_no_replay_reconnect() -> None:
    agent = Agent()

    # 1. Documented error `session.ended` reasons (`conversation_timeout`, `internal_error`) and
    # `error` frames with `code='internal_error'` raise unrecoverable `RealtimeError`.
    rest = FakeFishRest()
    for reason in ('conversation_timeout', 'internal_error'):
        transport = FakeLiveKitTransport()
        model = _make_model(rest, transport, settings={'fishaudio_agents_tool_sync': 'off'})
        with pytest.raises(RealtimeError, match=reason):
            async with agent.realtime(model).session() as session:
                transport.push_agent_event({'type': 'session.ended', 'reason': reason})
                _ = [e async for e in session]

    transport = FakeLiveKitTransport()
    model = _make_model(rest, transport, settings={'fishaudio_agents_tool_sync': 'off'})
    with pytest.raises(RealtimeError, match='internal_error'):
        async with agent.realtime(model).session() as session:
            transport.push_agent_event({'type': 'error', 'code': 'internal_error'})
            _ = [e async for e in session]

    # Unrecognized `session.ended` reasons follow Fish Audio's open-set rule and end cleanly.
    transport = FakeLiveKitTransport()
    model = _make_model(rest, transport, settings={'fishaudio_agents_tool_sync': 'off'})
    async with agent.realtime(model).session() as session:
        transport.push(_AgentStateEvent(state='speaking'))
        transport.push(
            _TranscriptionEvent(
                participant_identity='agent_1',
                segment_id='seg_open_reason',
                text='Transferring you now.',
                is_final=True,
                is_delta=False,
                stream_started=True,
                stream_closed=True,
            )
        )
        transport.push_agent_event({'type': 'session.ended', 'reason': 'transferred'})
        events_open = [e async for e in session]
    assert not any(isinstance(e, RealtimeSessionErrorEvent) for e in events_open)
    responses_open = [m for m in session.all_messages() if isinstance(m, ModelResponse)]
    assert len(responses_open) == 1
    assert responses_open[0].provider_details is not None
    assert responses_open[0].provider_details['end_reason'] == 'transferred'

    # 2. Unexpected disconnect without `session.ended` raises RealtimeError.
    transport = FakeLiveKitTransport()
    model = _make_model(rest, transport, settings={'fishaudio_agents_tool_sync': 'off'})
    with pytest.raises(RealtimeError, match='LiveKit room disconnected'):
        async with agent.realtime(model).session() as session:
            transport.push(_DisconnectEvent(reason='SIGNAL_CLOSE'))
            _ = [e async for e in session]

    # 3. No-replay reconnect semantics: sending during `reconnecting` fails explicitly, and `reconnected`
    # yields `RealtimeSessionReconnectEvent(state_restored=False)`.
    transport = FakeLiveKitTransport()
    model = _make_model(rest, transport, settings={'fishaudio_agents_tool_sync': 'off'})
    async with agent.realtime(model).session() as session:
        transport.reconnecting = True
        transport.push(_ReconnectEvent(phase='reconnecting'))
        with pytest.raises(RealtimeError, match='failed while sending'):
            await session.send('lost during reconnect')
        transport.reconnecting = False
        transport.push(_ReconnectEvent(phase='reconnected'))
        transport.push_agent_event({'type': 'session.ended', 'reason': 'user_hangup'})
        events = [e async for e in session]

    reconnects = [e for e in events if isinstance(e, RealtimeSessionReconnectEvent)]
    assert reconnects == [RealtimeSessionReconnectEvent(state_restored=False)]


async def test_connection_direct_error_cases_and_tool_result_rendering() -> None:
    transport = FakeLiveKitTransport()
    conn = FishAudioAgentsRealtimeConnection(transport, session_id='s1')
    assert conn.model_name is None
    assert conn.session_id == 's1'
    assert conn.reconnect_restores_in_flight_state is False

    # Unsupported input raises UserError.
    with pytest.raises(UserError, match='does not support CommitAudio'):
        await conn.send(CommitAudio())
    with pytest.raises(UserError, match='does not support non-responding context'):
        await conn.send(TextContext('ctx'))

    # ToolResult with text attachments and CachePoint joins cleanly; media raises UserError; failed sets isError.
    await conn.send(
        ToolResult(
            tool_call_id='c_ok',
            output='base',
            content=['extra', TextContent(content='more'), CachePoint()],
            failed=True,
        )
    )
    assert transport.published_data[-1] == (
        'client-event',
        {'type': 'client_tool.result', 'callId': 'c_ok', 'result': 'base\n\nextra\n\nmore', 'isError': True},
    )

    with pytest.raises(UserError, match='tool results are text-only'):
        await conn.send(
            ToolResult(
                tool_call_id='c_media',
                output='ok',
                content=[AudioUrl(url='https://example.com/a.mp3')],
            )
        )

    # Non-PCM audio raises UserError.
    with pytest.raises(UserError, match='require raw PCM audio'):
        await conn.send(BinaryAudio(data=b'RIFF', media_type='audio/wav'))

    # Unanswered fire-and-forget call discards its tracked callId.
    transport.push_agent_event(
        {'type': 'client_tool.call', 'callId': 'c_ff_unans', 'toolName': 'ping', 'params': {}, 'expectsResponse': False}
    )
    transport.push_agent_event({'type': 'session.ended', 'reason': 'user_hangup'})
    _ = [frame async for frame in conn.frames()]
    assert 'c_ff_unans' in conn._fire_and_forget_tool_call_ids  # pyright: ignore[reportPrivateUsage]
    conn._tool_call_unanswered('c_ff_unans')  # pyright: ignore[reportPrivateUsage]
    assert 'c_ff_unans' not in conn._fire_and_forget_tool_call_ids  # pyright: ignore[reportPrivateUsage]


async def test_explicit_interrupt_and_transcript_tail_timeout(monkeypatch: pytest.MonkeyPatch) -> None:
    """Explicit `CancelResponse` marks the closed turn interrupted; a hung segment finishes after tail grace."""
    monkeypatch.setattr(rt_fish, '_TRANSCRIPT_TAIL_GRACE', 0.01)
    transport = FakeLiveKitTransport()
    conn = FishAudioAgentsRealtimeConnection(transport, session_id='s_barge')
    transport.push(_AgentStateEvent(state='speaking'))
    transport.push(_AudioChunkEvent(data=PCM_CHUNK))
    transport.push(
        _TranscriptionEvent(
            participant_identity='agent_1',
            segment_id='seg1',
            text='Speaking...',
            is_final=False,
            is_delta=True,
            stream_started=True,
        )
    )
    transport.push(
        _TranscriptionEvent(
            participant_identity='agent_1',
            segment_id='seg1',
            text='Speaking...',
            is_final=True,
            is_delta=False,
            stream_closed=True,
        )
    )
    transport.push(_AgentStateEvent(state='listening'))

    # Second turn where `seg2` never closes after state leaves speaking -> tail grace timeout finalizes it.
    transport.push(_AgentStateEvent(state='speaking'))
    transport.push(_AudioChunkEvent(data=PCM_CHUNK))
    transport.push(
        _TranscriptionEvent(
            participant_identity='agent_1',
            segment_id='seg2',
            text='Second',
            is_final=False,
            is_delta=True,
            stream_started=True,
        )
    )
    transport.push(_AgentStateEvent(state='listening'))

    frames: list[RealtimeFrame] = []
    done_count = 0
    sent_cancel = False
    async for frame in conn.frames():
        frames.append(frame)
        if not sent_cancel and any(isinstance(ev, rt_fish.AudioDelta) for ev in frame):
            sent_cancel = True
            await conn.send(rt_fish.CancelResponse())
        if any(isinstance(ev, rt_fish.ResponseDone) for ev in frame):
            done_count += 1
            if done_count == 2:
                transport.push_agent_event({'type': 'session.ended', 'reason': 'user_hangup'})

    flat = [ev for frame in frames for ev in frame]
    assert sent_cancel is True
    assert ('client-event', {'type': 'user.interrupt'}) in transport.published_data
    done_events = [ev for ev in flat if isinstance(ev, rt_fish.ResponseDone)]
    assert len(done_events) == 2
    assert done_events[0].interrupted is True
    assert done_events[1].interrupted is False
    assert conn._agent_state == 'listening'  # pyright: ignore[reportPrivateUsage]


# --- LiveKit SDK wrapper test doubles & tests -----------------------------------------------------
# Not VCR: directly exercises `_LiveKitRoomTransport` against a fake LiveKit SDK room to cover FFI
# errors, track subscribe/unsubscribe races, reconnect roster drops, readiness timeouts, and background
# pump crashes that cannot be reproduced deterministically against a live WebRTC server.


class _FakeAudioFrame:
    def __init__(self, data: bytes) -> None:
        self.data = memoryview(data)


class _FakeFrameEvent:
    def __init__(self, data: bytes) -> None:
        self.frame = _FakeAudioFrame(data)


class _FakeAudioStream:
    def __init__(self, chunks: list[bytes]) -> None:
        self._chunks = list(chunks)
        self.closed = False

    def __aiter__(self) -> _FakeAudioStream:
        return self

    async def __anext__(self) -> _FakeFrameEvent:
        if not self._chunks:
            raise StopAsyncIteration
        return _FakeFrameEvent(self._chunks.pop(0))

    async def aclose(self) -> None:
        await anyio.lowlevel.checkpoint()
        self.closed = True


class _FakeAudioSource:
    def __init__(self, sample_rate: int, num_channels: int) -> None:
        self.sample_rate = sample_rate
        self.num_channels = num_channels
        self.frames: list[rtc.AudioFrame] = []
        self.closed = False
        self.fail_capture = False

    async def capture_frame(self, frame: rtc.AudioFrame) -> None:
        if self.fail_capture:
            raise RuntimeError('capture error')
        self.frames.append(frame)

    async def aclose(self) -> None:
        await anyio.lowlevel.checkpoint()
        self.closed = True


class _FakeTrack:
    def __init__(self, kind: rtc.TrackKind.ValueType, *, sid: str | None = None) -> None:
        self.kind = kind
        self.sid = sid


class _FakePub:
    def __init__(self, track: _FakeTrack | None) -> None:
        self.track = track


class _FakeParticipant:
    def __init__(
        self,
        identity: str,
        attributes: dict[str, str] | None = None,
        tracks: list[_FakeTrack | None] | None = None,
        *,
        kind: rtc.ParticipantKind.ValueType | None = None,
    ) -> None:
        self.identity = identity
        self.kind = rtc.ParticipantKind.PARTICIPANT_KIND_AGENT if kind is None else kind
        self.attributes = attributes or {}
        self.track_publications = {f'pub_{i}': _FakePub(t) for i, t in enumerate(tracks or [])}
        self.published_data: list[tuple[bytes, bool, str]] = []
        self.published_destinations: list[list[str]] = []
        self.published_tracks: list[
            tuple[rtc.LocalAudioTrack | tuple[str, str, _FakeAudioSource], rtc.TrackPublishOptions | None]
        ] = []
        self.fail_data = False
        self.fail_publish = False

    async def publish_data(
        self,
        payload: bytes,
        *,
        reliable: bool = True,
        destination_identities: list[str] | None = None,
        topic: str = '',
    ) -> None:
        if self.fail_data:
            raise PublishDataError('data error')
        self.published_data.append((payload, reliable, topic))
        self.published_destinations.append(list(destination_identities or []))

    async def publish_track(
        self,
        track: rtc.LocalAudioTrack | tuple[str, str, _FakeAudioSource],
        options: rtc.TrackPublishOptions | None = None,
    ) -> None:
        if self.fail_publish:
            raise PublishTrackError('no mic')
        self.published_tracks.append((track, options))


class _FakeStreamInfo:
    def __init__(self, attributes: dict[str, str]) -> None:
        self.attributes = dict(attributes)


class _FakeReader:
    def __init__(
        self,
        chunks: list[str],
        attrs: dict[str, str],
        eos_attrs: dict[str, str] | None = None,
        *,
        fail_read_all: bool = False,
        fail_after_chunks: bool = False,
    ) -> None:
        self._chunks = list(chunks)
        self._eos_attrs = eos_attrs or {}
        self._fail_read_all = fail_read_all
        self._fail_after_chunks = fail_after_chunks
        self.info = _FakeStreamInfo(attrs)

    async def read_all(self) -> str:
        if self._fail_read_all:
            raise rtc.StreamError('user stream failed')
        self.info.attributes.update(self._eos_attrs)
        return ''.join(self._chunks)

    def __aiter__(self) -> _FakeReader:
        return self

    async def __anext__(self) -> str:
        if self._chunks:
            return self._chunks.pop(0)
        if self._fail_after_chunks:
            raise rtc.StreamError('agent stream failed')
        self.info.attributes.update(self._eos_attrs)
        raise StopAsyncIteration


class _FakeRoom:
    def __init__(
        self,
        *,
        remote_participants: dict[str, _FakeParticipant] | None = None,
        connect_exc: BaseException | None = None,
    ) -> None:
        self.handlers: dict[str, Callable[..., Any]] = {}
        self.text_handlers: dict[str, Callable[..., Any]] = {}
        self.local_participant = _FakeParticipant('user_1', kind=rtc.ParticipantKind.PARTICIPANT_KIND_STANDARD)
        self.remote_participants = (
            remote_participants
            if remote_participants is not None
            else {'agent_1': _FakeParticipant('agent_1', attributes={'fish.agent.ready': '1700000000000'})}
        )
        self.connect_exc = connect_exc
        self.disconnected = False

    def on(self, event: str, cb: Callable[..., Any]) -> None:
        self.handlers[event] = cb

    def register_text_stream_handler(self, topic: str, handler: Callable[..., Any]) -> None:
        self.text_handlers[topic] = handler

    def unregister_text_stream_handler(self, topic: str) -> None:
        self.text_handlers.pop(topic, None)

    async def connect(self, url: str, token: str, options: rtc.RoomOptions | None = None) -> None:
        if self.connect_exc is not None:
            raise self.connect_exc
        self.connected_args = (url, token, options)

    async def disconnect(self) -> None:
        self.disconnected = True


def _fake_create_audio_track(name: str, src: _FakeAudioSource) -> tuple[str, str, _FakeAudioSource]:
    return ('track', name, src)


def _patch_livekit_sdk(
    monkeypatch: pytest.MonkeyPatch,
    room: _FakeRoom,
    stream_factory: Callable[..., Any] | None = None,
) -> None:
    def _make_room() -> _FakeRoom:
        return room

    monkeypatch.setattr(rtc, 'Room', _make_room)
    monkeypatch.setattr(rtc, 'AudioSource', _FakeAudioSource)
    monkeypatch.setattr(rtc.LocalAudioTrack, 'create_audio_track', staticmethod(_fake_create_audio_track))
    if stream_factory is not None:
        monkeypatch.setattr(rtc.AudioStream, 'from_track', staticmethod(stream_factory))


async def test_livekit_room_transport_wrapper_unit(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify `_LiveKitRoomTransport` wires handlers, pumps streams/audio, and maps SDK errors offline."""
    fake_room = _FakeRoom(
        remote_participants={
            'agent_1': _FakeParticipant(
                'agent_1',
                attributes={'lk.agent.state': 'listening', 'fish.agent.ready': '1700000000000'},
                tracks=[_FakeTrack(rtc.TrackKind.KIND_AUDIO)],
            )
        }
    )

    def _from_track(**_kwargs: Any) -> _FakeAudioStream:
        return _FakeAudioStream([PCM_CHUNK])

    _patch_livekit_sdk(monkeypatch, fake_room, _from_track)

    transport = _LiveKitRoomTransport(input_sample_rate=24000, output_sample_rate=24000, publish_audio=True)
    await transport.connect('wss://lk.test', 'tok', connect_timeout=5.0)
    assert transport.is_connected is True
    assert transport.is_reconnecting is False
    assert transport.local_identity == 'user_1'

    # Sticky state & seeded audio track arrive.
    ev1 = await transport.next_event()
    ev2 = await transport.next_event()
    assert {type(ev1), type(ev2)} == {_AgentStateEvent, _AudioChunkEvent}

    # Publish data & send audio (targeted solely at the pinned agent identity).
    await transport.publish_data(b'{"type":"user.activity"}', topic='client-event')
    assert fake_room.local_participant.published_data == [(b'{"type":"user.activity"}', True, 'client-event')]
    assert fake_room.local_participant.published_destinations == [['agent_1']]
    await transport.send_audio(PCM_CHUNK)
    await transport.send_audio(b'')  # no-op
    with pytest.raises(UserError, match='even number of bytes'):
        await transport.send_audio(b'\x01')

    # Wire callbacks: data, attributes, text streams (user & agent), reconnecting/reconnected, disconnected.
    fake_room.handlers['data_received'](
        type(
            'Pkt',
            (),
            {
                'topic': 'agent-event',
                'data': b'{"type":"error","code":"x"}',
                'participant': fake_room.remote_participants['agent_1'],
            },
        )()
    )
    assert await transport.next_event() == _DataEvent(topic='agent-event', payload=b'{"type":"error","code":"x"}')

    fake_room.handlers['participant_attributes_changed'](
        {'lk.agent.state': 'speaking'}, fake_room.remote_participants['agent_1']
    )
    assert await transport.next_event() == _AgentStateEvent(state='speaking')

    fake_room.text_handlers['lk.transcription'](
        _FakeReader(['hello'], {'lk.segment_id': 'u1'}, {'lk.transcription_final': 'true'}), 'user_1'
    )
    assert await transport.next_event() == _TranscriptionEvent(
        participant_identity='user_1', segment_id='u1', text='hello', is_final=True, is_delta=False, stream_closed=True
    )

    fake_room.text_handlers['lk.transcription'](
        _FakeReader(['hi ', 'there'], {'lk.segment_id': 'a1'}, {'lk.transcription_final': 'true'}), 'agent_1'
    )
    d1 = await transport.next_event()
    d2 = await transport.next_event()
    final_ev = await transport.next_event()
    assert isinstance(d1, _TranscriptionEvent) and d1.text == 'hi '
    assert isinstance(d2, _TranscriptionEvent) and d2.text == 'there'
    assert isinstance(final_ev, _TranscriptionEvent) and final_ev.is_final is True and final_ev.text == 'hi there'

    # PublishDataError and capture error map to `_LiveKitTransportError`.
    fake_room.local_participant.fail_data = True
    with pytest.raises(_LiveKitTransportError, match='Failed to publish data'):
        await transport.publish_data(b'{}', topic='client-event')
    fake_room.local_participant.fail_data = False

    assert isinstance(transport._audio_source, _FakeAudioSource)  # pyright: ignore[reportPrivateUsage]
    transport._audio_source.fail_capture = True  # pyright: ignore[reportPrivateUsage]
    with pytest.raises(_LiveKitTransportError, match='Failed to capture audio frame'):
        await transport.send_audio(PCM_CHUNK)

    # Reconnect / disconnect events.
    fake_room.handlers['reconnecting']()
    assert transport.is_reconnecting is True
    assert await transport.next_event() == _ReconnectEvent(phase='reconnecting')
    with pytest.raises(_LiveKitTransportError, match='unavailable while disconnected or reconnecting'):
        await transport.publish_data(b'{}', topic='client-event')
    fake_room.handlers['reconnected']()
    assert transport.is_reconnecting is False
    assert await transport.next_event() == _ReconnectEvent(phase='reconnected')
    # Reconnect re-seeds existing remote participant attributes and tracks before disconnect.
    assert await transport.next_event() == _AgentStateEvent(state='listening')
    assert await transport.next_event() == _AudioChunkEvent(data=PCM_CHUNK)
    fake_room.handlers['disconnected']('CLIENT_INITIATED')
    assert await transport.next_event() == _DisconnectEvent(reason='CLIENT_INITIATED')
    fake_room.handlers['disconnected'](None)
    assert await transport.next_event() == _DisconnectEvent(reason=None)

    await transport.close()
    await transport.close()  # idempotent
    assert fake_room.disconnected is True
    assert 'lk.transcription' not in fake_room.text_handlers
    assert await transport.next_event() == _DisconnectEvent(reason='transport closed')


async def test_livekit_room_transport_connect_and_publish_errors(monkeypatch: pytest.MonkeyPatch) -> None:
    _patch_livekit_sdk(monkeypatch, _FakeRoom(connect_exc=rtc.ConnectError('bad token')))
    transport = _LiveKitRoomTransport(input_sample_rate=24000, output_sample_rate=24000, publish_audio=False)
    with pytest.raises(_LiveKitTransportError, match='LiveKit connect failed: bad token') as exc_info:
        await transport.connect('wss://lk.test', 'bad', connect_timeout=5.0)
    assert isinstance(exc_info.value.__cause__, rtc.ConnectError)

    # Outer cancellation arriving while `close()` runs after a typed connect error still disconnects cleanly.
    disconnect_started = anyio.Event()
    release_disconnect = anyio.Event()

    class _SlowDisconnectConnectFailRoom(_FakeRoom):
        async def disconnect(self) -> None:
            disconnect_started.set()
            await release_disconnect.wait()
            await super().disconnect()

    cancel_room = _SlowDisconnectConnectFailRoom(connect_exc=rtc.ConnectError('bad token'))
    _patch_livekit_sdk(monkeypatch, cancel_room)
    t_outer = _LiveKitRoomTransport(input_sample_rate=24000, output_sample_rate=24000, publish_audio=False)
    with anyio.CancelScope() as scope:

        async def _cancel_during_close() -> None:
            await disconnect_started.wait()
            scope.cancel()
            release_disconnect.set()

        async with anyio.create_task_group() as tg:
            tg.start_soon(_cancel_during_close)
            await t_outer.connect('wss://lk.test', 'bad', connect_timeout=5.0)
    assert scope.cancelled_caught is True
    assert cancel_room.disconnected is True

    pub_room = _FakeRoom()
    pub_room.local_participant.fail_publish = True
    _patch_livekit_sdk(monkeypatch, pub_room)
    transport_pub = _LiveKitRoomTransport(input_sample_rate=24000, output_sample_rate=24000, publish_audio=True)
    with pytest.raises(_LiveKitTransportError, match='LiveKit connect failed: no mic'):
        await transport_pub.connect('wss://lk.test', 'tok', connect_timeout=5.0)

    _patch_livekit_sdk(monkeypatch, _FakeRoom(connect_exc=asyncio.CancelledError()))
    t_cancel = _LiveKitRoomTransport(input_sample_rate=24000, output_sample_rate=24000, publish_audio=False)
    with pytest.raises(asyncio.CancelledError):
        await t_cancel.connect('wss://lk.test', 'tok', connect_timeout=5.0)


async def test_livekit_connect_publish_track_runtime_error_surfaces_as_realtime_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A `RuntimeError` from `publish_track` during connect wraps as `_LiveKitTransportError` / `RealtimeError`."""
    room = _FakeRoom()

    async def _fail_runtime(_track: Any, _options: Any = None) -> None:
        raise RuntimeError('audio engine unavailable')

    monkeypatch.setattr(room.local_participant, 'publish_track', _fail_runtime)
    _patch_livekit_sdk(monkeypatch, room)
    rest = FakeFishRest()
    model = FishAudioAgentsRealtimeModel(
        AGENT_ID,
        provider=FishAudioProvider(api_key='fish_test_key', http_client=rest.make_client()),
        settings=FishAudioAgentsRealtimeModelSettings(fishaudio_agents_tool_sync='off'),
    )
    with pytest.raises(RealtimeError, match='LiveKit connect failed: audio engine unavailable'):
        async with Agent().realtime(model).session():
            pass  # pragma: no cover
    assert room.disconnected is True


async def test_schema_and_override_helper_edge_cases() -> None:
    """Connecting without config tools, deep-merged overrides, empty `required`, and `None` tool payloads work."""

    def _no_config_version(request: httpx2.Request) -> httpx2.Response | None:
        if request.method == 'GET' and request.url.path == f'/v1/agent/agents/{AGENT_ID}/versions/2':
            return httpx2.Response(
                200,
                json={'version_number': 2, 'config_hash': 'sha256:live_v2', 'is_live': True},
            )
        return None

    rest_no_cfg = FakeFishRest(custom_handler=_no_config_version)
    transport_no_cfg = FakeLiveKitTransport()
    model_no_cfg = _make_model(
        rest_no_cfg,
        transport_no_cfg,
        settings=FishAudioAgentsRealtimeModelSettings(
            fishaudio_agents_asr_model='deepgram',
            fishaudio_agents_overrides={'asr': {'extra': True}},
        ),
    )
    async with Agent().realtime(model_no_cfg).session() as session:
        transport_no_cfg.push_agent_event(
            {'type': 'tool.started', 'callId': 'n_none', 'toolName': 'search', 'toolSource': 'webhook', 'input': None}
        )
        transport_no_cfg.push_agent_event(
            {
                'type': 'tool.completed',
                'callId': 'n_none',
                'toolName': 'search',
                'toolSource': 'webhook',
                'output': None,
            }
        )
        transport_no_cfg.push_agent_event({'type': 'session.ended', 'reason': 'user_hangup'})
        _ = [e async for e in session]

    session_reqs = [req for req in rest_no_cfg.requests if req[0] == 'POST' and req[1] == '/v1/agent/sessions']
    assert len(session_reqs) == 1
    session_body = session_reqs[0][2]
    assert session_body is not None
    assert session_body['overrides']['asr'] == {'model': 'deepgram', 'extra': True}
    all_parts = [part for msg in session.all_messages() for part in msg.parts]
    native_calls = [p for p in all_parts if isinstance(p, NativeToolCallPart) and p.tool_call_id == 'n_none']
    native_returns = [p for p in all_parts if isinstance(p, NativeToolReturnPart) and p.tool_call_id == 'n_none']
    assert [(p.tool_name, p.args, p.provider_name) for p in native_calls] == [('webhook:search', {}, 'fishaudio')]
    assert [(p.tool_name, p.content, p.provider_name, p.outcome) for p in native_returns] == [
        ('webhook:search', None, 'fishaudio', 'success')
    ]

    async def _noop() -> str:  # pragma: no cover
        return 'ok'

    ping_tool = Tool.from_schema(
        _noop,
        name='ping',
        description='Ping.',
        json_schema={'type': 'object', 'properties': {}, 'required': []},
    )
    rest_empty_req = FakeFishRest(
        live_tool_ids=['t_ping'],
        tools={
            't_ping': {
                'tool_id': 't_ping',
                'name': 'ping',
                'description': 'Ping.',
                'tool_type': 'client',
                'parameters': {'type': 'object', 'properties': {}},
                'expects_response': True,
            }
        },
    )
    transport_empty_req = FakeLiveKitTransport()
    async with (
        Agent(tools=[ping_tool]).realtime(_make_model(rest_empty_req, transport_empty_req)).session() as req_session
    ):
        transport_empty_req.push_agent_event({'type': 'session.ended', 'reason': 'user_hangup'})
        _ = [e async for e in req_session]


async def test_tool_sync_error_mode_passes_on_matching_schema() -> None:
    """Default `tool_sync='error'` connects cleanly when the live agent's client tool matches."""
    agent = Agent()

    @agent.tool_plain
    async def keep_me() -> str:
        """Already synced."""
        raise NotImplementedError

    base_tool: dict[str, Any] = {
        'tool_id': 't1',
        'name': 'keep_me',
        'description': 'Already synced.',
        'tool_type': 'client',
        'parameters': {'additionalProperties': False, 'type': 'object', 'properties': {}},
        'expects_response': True,
    }
    rest = FakeFishRest(live_tool_ids=['t1'], tools={'t1': base_tool})
    transport = FakeLiveKitTransport()
    async with agent.realtime(_make_model(rest, transport)).session() as session:
        transport.push_agent_event({'type': 'session.ended', 'reason': 'user_hangup'})
        _ = [e async for e in session]


async def test_tool_sync_skips_mismatched_orphan_and_creates_new_tool() -> None:
    """`tool_sync='sync'` leaves an unattached orphan with a differing schema untouched and creates a fresh tool."""
    agent = Agent()

    @agent.tool_plain
    async def keep_me() -> str:
        """Already synced."""
        raise NotImplementedError

    @agent.tool_plain
    async def needs_new(q: str) -> str:
        """Needs fresh tool."""
        raise NotImplementedError

    rest = FakeFishRest(
        live_tool_ids=['t1'],
        draft_tool_ids=['t1'],
        tools={
            't1': {
                'tool_id': 't1',
                'name': 'keep_me',
                'description': 'Already synced.',
                'tool_type': 'client',
                'parameters': {'additionalProperties': False, 'type': 'object', 'properties': {}},
                'expects_response': True,
            },
            't_bad_orphan': {
                'tool_id': 't_bad_orphan',
                'name': 'needs_new',
                'description': 'Wrong description.',
                'tool_type': 'client',
                'parameters': {'type': 'object', 'properties': {'q': {'type': 'string'}}, 'required': ['q']},
                'expects_response': True,
            },
        },
        tool_dependents={'t1': [{'agent_id': AGENT_ID}], 't_bad_orphan': []},
    )
    transport = FakeLiveKitTransport()
    model = _make_model(
        rest, transport, settings=FishAudioAgentsRealtimeModelSettings(fishaudio_agents_tool_sync='sync')
    )
    async with agent.realtime(model).session() as session:
        transport.push_agent_event({'type': 'session.ended', 'reason': 'user_hangup'})
        _ = [e async for e in session]
    created_ids = [tid for tid, t in rest.tools.items() if t['name'] == 'needs_new' and tid != 't_bad_orphan']
    assert len(created_ids) == 1
    assert rest.live_tool_ids == ['t1', created_ids[0]]
    assert 't_bad_orphan' not in rest.live_tool_ids


async def test_tool_sync_keeps_matching_tool_and_replaces_only_differing_tool() -> None:
    """When one attached tool matches and another differs, `sync` keeps the match and re-points only the differing one."""
    agent = Agent()

    @agent.tool_plain
    async def keep_me_only() -> str:
        """Up to date."""
        raise NotImplementedError

    @agent.tool_plain
    async def update_me() -> str:
        """Updated."""
        raise NotImplementedError

    rest = FakeFishRest(
        live_tool_ids=['t_keep', 't_update'],
        draft_tool_ids=['t_keep', 't_update'],
        tools={
            't_keep': {
                'tool_id': 't_keep',
                'name': 'keep_me_only',
                'description': 'Up to date.',
                'tool_type': 'client',
                'parameters': {'additionalProperties': False, 'type': 'object', 'properties': {}},
                'expects_response': True,
            },
            't_update': {
                'tool_id': 't_update',
                'name': 'update_me',
                'description': 'Outdated.',
                'tool_type': 'client',
                'parameters': {'additionalProperties': False, 'type': 'object', 'properties': {}},
                'expects_response': True,
            },
        },
        tool_dependents={'t_keep': [{'agent_id': AGENT_ID}], 't_update': [{'agent_id': AGENT_ID}]},
    )
    transport = FakeLiveKitTransport()
    model = _make_model(
        rest, transport, settings=FishAudioAgentsRealtimeModelSettings(fishaudio_agents_tool_sync='sync')
    )
    async with agent.realtime(model).session() as session:
        transport.push_agent_event({'type': 'session.ended', 'reason': 'user_hangup'})
        _ = [e async for e in session]
    assert rest.live_tool_ids == ['t_keep', 'tool_created_1']
    assert rest.tools['t_update']['description'] == 'Outdated.'
    assert not any(method == 'PATCH' for method, _, _, _ in rest.requests)


async def test_default_open_transport_publishes_microphone_only_in_audio_mode(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Default `_open_transport` skips microphone publishing in text mode and publishes one in audio mode."""
    agent = Agent()
    rest = FakeFishRest()
    model = FishAudioAgentsRealtimeModel(
        AGENT_ID,
        provider=FishAudioProvider(api_key='fish_test_key', http_client=rest.make_client()),
        settings=FishAudioAgentsRealtimeModelSettings(fishaudio_agents_tool_sync='off'),
    )
    text_room = _FakeRoom(
        remote_participants={
            'other': _FakeParticipant('other', attributes={'fish.agent.ready': '1700000000000'}, tracks=[None])
        }
    )
    _patch_livekit_sdk(monkeypatch, text_room)
    async with agent.realtime(
        model,
        model_settings=FishAudioAgentsRealtimeModelSettings(fishaudio_agents_tool_sync='off', output_modality='text'),
    ).session() as session:
        assert text_room.local_participant.published_tracks == []
        text_room.handlers['disconnected']('END')
        with pytest.raises(RealtimeError, match='LiveKit room disconnected'):
            _ = [e async for e in session]

    audio_room = _FakeRoom()
    _patch_livekit_sdk(monkeypatch, audio_room)
    async with agent.realtime(
        model,
        model_settings=FishAudioAgentsRealtimeModelSettings(fishaudio_agents_tool_sync='off', output_modality='audio'),
    ).session() as session:
        assert len(audio_room.local_participant.published_tracks) == 1
        audio_room.handlers['disconnected']('END')
        with pytest.raises(RealtimeError, match='LiveKit room disconnected'):
            _ = [e async for e in session]


async def test_open_transport_enter_failure_maps_to_realtime_error() -> None:
    """A `_LiveKitTransportError` raised when entering `_open_transport` maps to `RealtimeError`."""
    rest = FakeFishRest()
    model = FishAudioAgentsRealtimeModel(
        AGENT_ID,
        provider=FishAudioProvider(api_key='fish_test_key', http_client=rest.make_client()),
        settings=FishAudioAgentsRealtimeModelSettings(fishaudio_agents_tool_sync='off'),
    )

    @asynccontextmanager
    async def _fail_enter(*_args: Any, **_kwargs: Any) -> AsyncGenerator[_LiveKitTransport]:
        raise _LiveKitTransportError('handshake boom')
        yield  # pragma: no cover

    model._open_transport = _fail_enter  # pyright: ignore[reportPrivateUsage]
    with pytest.raises(RealtimeError, match='handshake boom'):
        async with Agent().realtime(model).session():
            pass  # pragma: no cover


class _ControllableAudioStream:
    def __init__(self, mode: str, started: asyncio.Event, release: asyncio.Event) -> None:
        self._mode = mode
        self._started = started
        self._release = release
        self._step = 0
        self.closed = False

    def __aiter__(self) -> _ControllableAudioStream:
        return self

    async def __anext__(self) -> _FakeFrameEvent:
        if self._mode == 'empty_then_closed':
            if self._step == 0:
                self._step += 1
                return _FakeFrameEvent(b'')
            if self._step == 1:
                self._step += 1
                self._started.set()
                await self._release.wait()
                return _FakeFrameEvent(PCM_CHUNK)
            raise StopAsyncIteration  # pragma: no cover
        if self._mode == 'fail_stream':
            raise RuntimeError('decoder failed')
        self._started.set()
        await asyncio.Event().wait()
        raise StopAsyncIteration  # pragma: no cover

    async def aclose(self) -> None:
        await anyio.lowlevel.checkpoint()
        self.closed = True


async def test_livekit_room_transport_stream_errors_and_lazy_audio(monkeypatch: pytest.MonkeyPatch) -> None:
    """Cover stream cancellation/errors, track_subscribed, lazy audio publish, and non-agent attribute updates."""
    stream_started = asyncio.Event()
    stream_release = asyncio.Event()
    room = _FakeRoom()
    streams = [
        _ControllableAudioStream('empty_then_closed', stream_started, stream_release),
        _ControllableAudioStream('fail_stream', stream_started, stream_release),
        _ControllableAudioStream('wait_for_cancel', stream_started, stream_release),
    ]

    def _from_track(**_kwargs: Any) -> _ControllableAudioStream:
        return streams.pop(0)

    _patch_livekit_sdk(monkeypatch, room, _from_track)

    transport = _LiveKitRoomTransport(input_sample_rate=24000, output_sample_rate=24000, publish_audio=False)
    await transport.connect('wss://lk.test', 'tok', connect_timeout=5.0)

    # Local attribute change ignored; video track ignored; audio track starts stream.
    agent_participant = room.remote_participants['agent_1']
    room.handlers['participant_attributes_changed']({'lk.agent.state': 'speaking'}, room.local_participant)
    room.handlers['track_subscribed'](_FakeTrack(rtc.TrackKind.KIND_VIDEO), None, agent_participant)
    audio_track = _FakeTrack(rtc.TrackKind.KIND_AUDIO)
    room.handlers['track_subscribed'](audio_track, None, agent_participant)
    await stream_started.wait()
    transport._closed = True  # pyright: ignore[reportPrivateUsage]
    stream_release.set()
    await asyncio.gather(*list(transport._tasks))  # pyright: ignore[reportPrivateUsage]
    transport._closed = False  # pyright: ignore[reportPrivateUsage]

    # User transcription StreamError & agent transcription empty chunk + StreamError (started=True and started=False).
    room.text_handlers['lk.transcription'](_FakeReader([], {'lk.segment_id': 's_u'}, fail_read_all=True), 'user_1')
    room.text_handlers['lk.transcription'](
        _FakeReader(['', 'part'], {'lk.segment_id': 's_a1'}, fail_after_chunks=True), 'agent_1'
    )
    room.text_handlers['lk.transcription'](
        _FakeReader([], {'lk.segment_id': 's_a2'}, fail_after_chunks=True), 'agent_1'
    )
    ev_part = await transport.next_event()
    assert isinstance(ev_part, _TranscriptionEvent) and ev_part.text == 'part'
    ev_close = await transport.next_event()
    assert isinstance(ev_close, _TranscriptionEvent) and ev_close.stream_closed and not ev_close.is_final

    # Audio stream runtime error surfaces as a terminal `_DisconnectEvent`.
    room.handlers['track_subscribed'](_FakeTrack(rtc.TrackKind.KIND_AUDIO, sid='TR_fail'), None, agent_participant)
    assert await transport.next_event() == _DisconnectEvent(reason='audio stream error: decoder failed')

    # Lazy microphone publish failure, then success, then close cancels active stream & blocks further sends.
    room.local_participant.fail_publish = True
    with pytest.raises(_LiveKitTransportError, match='Failed to publish audio track'):
        await transport.send_audio(PCM_CHUNK)
    room.local_participant.fail_publish = False
    await transport.send_audio(PCM_CHUNK)

    stream_started.clear()
    room.handlers['track_subscribed'](audio_track, None, agent_participant)
    await stream_started.wait()
    await transport.close()

    with pytest.raises(_LiveKitTransportError, match='unavailable while disconnected'):
        await transport.send_audio(PCM_CHUNK)


async def test_connection_empty_agent_segments_and_text_turn_close() -> None:
    """Empty agent transcription segments emit no output while non-empty text segments close cleanly on `stream_closed`."""
    transport = FakeLiveKitTransport()
    conn = FishAudioAgentsRealtimeConnection(transport, session_id='sess_text', text_output=True)

    await conn.send(rt_fish.CancelResponse())
    transport.push_agent_event(
        {'type': 'client_tool.call', 'callId': 'c1', 'toolName': 't', 'params': {}, 'expectsResponse': True}
    )
    transport.push(
        _TranscriptionEvent(
            participant_identity='user_local',
            segment_id='u1',
            text='hi',
            is_final=True,
            is_delta=False,
            stream_closed=True,
        )
    )
    transport.push(
        _TranscriptionEvent(
            participant_identity='agent_1',
            segment_id='a0',
            text='',
            is_final=False,
            is_delta=True,
            stream_started=True,
        )
    )
    transport.push(
        _TranscriptionEvent(
            participant_identity='agent_1',
            segment_id='a0',
            text='',
            is_final=False,
            is_delta=False,
            stream_closed=True,
        )
    )
    transport.push(
        _TranscriptionEvent(
            participant_identity='agent_1',
            segment_id='a_empty',
            text='',
            is_final=True,
            is_delta=False,
            stream_closed=True,
        )
    )
    transport.push(_AgentStateEvent(state='thinking'))
    transport.push(
        _TranscriptionEvent(
            participant_identity='agent_1',
            segment_id='a1',
            text='hi',
            is_final=False,
            is_delta=True,
            stream_started=True,
        )
    )
    transport.push(_AgentStateEvent(state='idle'))
    transport.push(
        _TranscriptionEvent(
            participant_identity='agent_1',
            segment_id='a1',
            text='',
            is_final=False,
            is_delta=False,
            stream_closed=True,
        )
    )
    transport.push_agent_event(
        {'type': 'client_tool.call', 'callId': 'c2', 'toolName': 't', 'params': {}, 'expectsResponse': True}
    )
    transport.push_agent_event({'type': 'session.ended', 'reason': 'user_hangup'})

    flat = [ev for frame in [f async for f in conn.frames()] for ev in frame]
    output_transcripts = [ev for ev in flat if isinstance(ev, rt_fish.OutputTranscript)]
    assert [(ev.item_id, ev.text, ev.is_final) for ev in output_transcripts] == [('a1', 'hi', False)]
    assert [ev.tool_call_id for ev in flat if isinstance(ev, rt_fish.ToolCall)] == ['c1', 'c2']
    done_events = [ev for ev in flat if isinstance(ev, rt_fish.ResponseDone)]
    assert len(done_events) == 1 and done_events[0].interrupted is False
    assert conn._handle_transport_event(_DisconnectEvent(reason='AFTER')) == ([], True)  # pyright: ignore[reportPrivateUsage]


async def test_connection_error_end_reason_interrupts_open_turn_with_unrecoverable_error() -> None:
    """`session.ended` with a documented error reason interrupts an open turn and emits an unrecoverable error."""
    transport = FakeLiveKitTransport()
    conn = FishAudioAgentsRealtimeConnection(transport, session_id='sess_open', text_output=False)
    transport.push(_AgentStateEvent(state='speaking'))
    transport.push(_AudioChunkEvent(data=PCM_CHUNK))
    transport.push_agent_event({'type': 'session.ended', 'reason': 'internal_error'})
    flat = [ev for frame in [f async for f in conn.frames()] for ev in frame]
    assert any(isinstance(ev, rt_fish.ResponseDone) and ev.interrupted for ev in flat)
    assert any(isinstance(ev, RealtimeSessionErrorEvent) and not ev.recoverable for ev in flat)


async def test_connection_transport_error_emits_session_error_event() -> None:
    """A `_LiveKitTransportError` from `next_event()` emits a `RealtimeSessionErrorEvent` and stops."""
    transport = FakeLiveKitTransport()
    conn = FishAudioAgentsRealtimeConnection(transport, session_id='sess_err')
    transport.push(_LiveKitTransportError('stream died'))
    flat = [ev for frame in [f async for f in conn.frames()] for ev in frame]
    assert any(isinstance(ev, RealtimeSessionErrorEvent) and 'stream died' in ev.message for ev in flat)


async def test_livekit_transport_empty_local_identity_before_connect(monkeypatch: pytest.MonkeyPatch) -> None:
    """`local_identity` returns `''` before the room connects (matching LiveKit's `local_participant` property error)."""

    class _PreConnectRoom:
        @property
        def local_participant(self) -> _FakeParticipant:
            raise Exception('cannot access local participant before connecting')

        def unregister_text_stream_handler(self, topic: str) -> None:
            pass

        async def disconnect(self) -> None:
            pass

    monkeypatch.setattr(rtc, 'Room', _PreConnectRoom)
    transport = _LiveKitRoomTransport(input_sample_rate=24000, output_sample_rate=24000, publish_audio=False)
    assert transport.local_identity == ''
    await transport.close()


async def test_livekit_transport_dedup_tracks_and_lazy_identity_during_connect(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Tracks subscribed during `connect()` are deduplicated and early user transcriptions resolve local identity lazily."""
    audio_track = _FakeTrack(rtc.TrackKind.KIND_AUDIO, sid='TR_audio_1')
    agent_participant = _FakeParticipant(
        'agent_1',
        attributes={'lk.agent.state': 'listening', 'fish.agent.ready': '1700000000000'},
        tracks=[audio_track],
    )
    from_track_calls = 0
    stream_started = asyncio.Event()
    transcription_read = asyncio.Event()

    class _SignalingReader(_FakeReader):
        async def read_all(self) -> str:
            text = await super().read_all()
            transcription_read.set()
            return text

    class _ConnectCallbackRoom(_FakeRoom):
        async def connect(self, url: str, token: str, options: Any = None) -> None:
            self.handlers['track_subscribed'](audio_track, None, agent_participant)
            self.text_handlers['lk.transcription'](
                _SignalingReader(['during connect'], {'lk.segment_id': 'u_conn'}, {'lk.transcription_final': 'true'}),
                'user_1',
            )
            await transcription_read.wait()
            self.handlers['participant_attributes_changed']({'lk.agent.state': 'speaking'}, self.local_participant)

    room = _ConnectCallbackRoom(remote_participants={'agent_1': agent_participant})

    def _from_track(**_kwargs: Any) -> _ControllableAudioStream:
        nonlocal from_track_calls
        from_track_calls += 1
        return _ControllableAudioStream('wait_for_cancel', stream_started, asyncio.Event())

    _patch_livekit_sdk(monkeypatch, room, _from_track)
    transport = _LiveKitRoomTransport(input_sample_rate=24000, output_sample_rate=24000, publish_audio=True)
    await transport.connect('wss://lk.test', 'tok', connect_timeout=5.0)
    await stream_started.wait()
    assert from_track_calls == 1

    ev1 = await transport.next_event()
    ev2 = await transport.next_event()
    assert {type(ev1), type(ev2)} == {_AgentStateEvent, _TranscriptionEvent}
    state_ev = ev1 if isinstance(ev1, _AgentStateEvent) else ev2
    tx = ev1 if isinstance(ev1, _TranscriptionEvent) else ev2
    assert isinstance(state_ev, _AgentStateEvent) and state_ev.state == 'listening'
    assert (
        isinstance(tx, _TranscriptionEvent)
        and tx.participant_identity == 'user_1'
        and tx.text == 'during connect'
        and tx.is_delta is False
        and tx.is_final is True
    )
    await transport.close()


async def test_livekit_transport_shielded_close_and_late_callbacks_ignored(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """`close()` completes async teardown inside a cancelled scope and ignores callbacks arriving afterward."""
    audio_track = _FakeTrack(rtc.TrackKind.KIND_AUDIO, sid='TR_audio_close')
    agent_participant = _FakeParticipant(
        'agent_1',
        attributes={'lk.agent.state': 'listening', 'fish.agent.ready': '1700000000000'},
        tracks=[audio_track],
    )
    from_track_calls = 0
    stream_started = asyncio.Event()

    class _AsyncDisconnectRoom(_FakeRoom):
        async def disconnect(self) -> None:
            await anyio.lowlevel.checkpoint()
            await super().disconnect()

    room = _AsyncDisconnectRoom(remote_participants={'agent_1': agent_participant})

    def _from_track(**_kwargs: Any) -> _ControllableAudioStream:
        nonlocal from_track_calls
        from_track_calls += 1
        return _ControllableAudioStream('wait_for_cancel', stream_started, asyncio.Event())

    _patch_livekit_sdk(monkeypatch, room, _from_track)
    transport = _LiveKitRoomTransport(input_sample_rate=24000, output_sample_rate=24000, publish_audio=True)
    await transport.connect('wss://lk.test', 'tok', connect_timeout=5.0)
    await stream_started.wait()

    audio_source = transport._audio_source  # pyright: ignore[reportPrivateUsage]
    assert isinstance(audio_source, _FakeAudioSource)
    with anyio.CancelScope() as scope:
        scope.cancel()
        await transport.close()

    assert room.disconnected is True
    assert audio_source.closed is True
    assert 'lk.transcription' not in room.text_handlers
    assert not transport._tasks  # pyright: ignore[reportPrivateUsage]
    assert not transport._audio_streams_by_key  # pyright: ignore[reportPrivateUsage]

    room.handlers['track_subscribed'](_FakeTrack(rtc.TrackKind.KIND_AUDIO, sid='TR_after'), None, agent_participant)
    assert from_track_calls == 1
    late_reader = _FakeReader(['late'], {'lk.segment_id': 'late'})
    transport._on_transcription_stream(late_reader, 'agent_1')  # pyright: ignore[reportPrivateUsage,reportArgumentType]
    assert not transport._tasks  # pyright: ignore[reportPrivateUsage]


# --- Focused schema, settings, tool-sync, turn-boundary, and transport regression tests -----------
# Not VCR: regression tests pinning exact internal schema normalization, span scrubbing, cassette
# recorder/replayer round-trips, and defensive bounds (60 KB tool cap, 300-deep nesting, runaway
# pagination, fixed-opener/unspoken-reply grace windows) that live sessions do not reliably trigger.


async def test_schema_comparison_normalizes_combinators_and_preserves_const_null() -> None:
    """Tool schema reconciliation normalizes nested combinators and never drops `const: null` as absent."""

    async def _noop(**_kwargs: Any) -> str:  # pragma: no cover
        return 'ok'

    local_schema: dict[str, Any] = {
        'type': 'object',
        'properties': {
            'filt': {
                'anyOf': [
                    {
                        'title': 'Filter',
                        'type': 'object',
                        'properties': {'a': {'type': 'string'}},
                        'required': ['b', 'a'],
                    },
                    {'type': 'null'},
                ]
            }
        },
        'required': [],
    }
    remote_schema: dict[str, Any] = {
        'type': 'object',
        'properties': {
            'filt': {
                'anyOf': [
                    {'type': 'object', 'properties': {'a': {'type': 'string'}}, 'required': ['a', 'b']},
                    {'type': 'null'},
                ]
            }
        },
    }
    combinator_tool = Tool.from_schema(_noop, name='search_items', description='Search.', json_schema=local_schema)
    rest_match = FakeFishRest(
        live_tool_ids=['t1'],
        tools={
            't1': {
                'tool_id': 't1',
                'name': 'search_items',
                'description': 'Search.',
                'tool_type': 'client',
                'parameters': remote_schema,
                'expects_response': True,
            }
        },
    )
    t_match = FakeLiveKitTransport()
    async with Agent(tools=[combinator_tool]).realtime(_make_model(rest_match, t_match)).session() as s1:
        t_match.push_agent_event({'type': 'session.ended', 'reason': 'user_hangup'})
        _ = [e async for e in s1]

    const_null_local = {'type': 'object', 'properties': {'x': {'const': None}}}
    const_null_tool = Tool.from_schema(_noop, name='null_arg', description='Check null.', json_schema=const_null_local)
    rest_mismatch = FakeFishRest(
        live_tool_ids=['t2'],
        tools={
            't2': {
                'tool_id': 't2',
                'name': 'null_arg',
                'description': 'Check null.',
                'tool_type': 'client',
                'parameters': {'type': 'object', 'properties': {'x': {}}},
                'expects_response': True,
            }
        },
    )
    with pytest.raises(UserError, match='do not match this agent run'):
        async with (
            Agent(tools=[const_null_tool]).realtime(_make_model(rest_mismatch, FakeLiveKitTransport())).session()
        ):
            pass  # pragma: no cover

    const_title_tool = Tool.from_schema(
        _noop,
        name='null_arg',
        description='Check null.',
        json_schema={'type': 'object', 'properties': {'x': {'const': None, 'title': 'NullOnly'}}},
    )
    rest_const_match = FakeFishRest(
        live_tool_ids=['t3'],
        tools={
            't3': {
                'tool_id': 't3',
                'name': 'null_arg',
                'description': 'Check null.',
                'tool_type': 'client',
                'parameters': {'type': 'object', 'properties': {'x': {'const': None}}},
                'expects_response': True,
            }
        },
    )
    t_const = FakeLiveKitTransport()
    async with Agent(tools=[const_title_tool]).realtime(_make_model(rest_const_match, t_const)).session() as s2:
        t_const.push_agent_event({'type': 'session.ended', 'reason': 'user_hangup'})
        _ = [e async for e in s2]


async def test_override_deep_merge_isolates_shared_model_settings() -> None:
    """Per-session raw overrides never mutate nested dicts on shared `model.settings`."""
    shared_fallback: dict[str, Any] = {'mode': 'manual', 'models': [{'provider': 'openai'}]}
    shared_settings = FishAudioAgentsRealtimeModelSettings(
        fishaudio_agents_tool_sync='off',
        fishaudio_agents_llm_fallback=shared_fallback,
    )
    rest = FakeFishRest()
    t1 = FakeLiveKitTransport()
    model1 = _make_model(rest, t1, settings=shared_settings)
    async with (
        Agent()
        .realtime(
            model1,
            model_settings=FishAudioAgentsRealtimeModelSettings(
                fishaudio_agents_overrides={'llm': {'fallback': {'api_key': 'tenant_1_secret'}}}
            ),
        )
        .session() as session
    ):
        t1.push_agent_event({'type': 'session.ended', 'reason': 'user_hangup'})
        _ = [e async for e in session]
    assert 'api_key' not in shared_fallback


async def test_tool_sync_concurrent_draft_change_leaves_attached_tool_intact_and_adopts_on_retry() -> None:
    """A concurrent draft edit fails publish with 409 without mutating attached tools, and retry adopts cleanly."""
    agent_sync = Agent()

    @agent_sync.tool_plain
    async def owned() -> str:
        """Updated description."""
        raise NotImplementedError

    rest_race = FakeFishRest(
        live_tool_ids=['t1'],
        draft_tool_ids=['t1'],
        tools={
            't1': {
                'tool_id': 't1',
                'name': 'owned',
                'description': 'Old description.',
                'tool_type': 'client',
                'parameters': {'additionalProperties': False, 'type': 'object', 'properties': {}},
                'expects_response': True,
            }
        },
        tool_dependents={'t1': [{'agent_id': AGENT_ID}]},
    )

    def _concurrent_draft_edit(request: httpx2.Request) -> httpx2.Response | None:
        if request.method == 'POST' and request.url.path == '/v1/agent/tools':
            # Simulate a concurrent console draft edit landing while the new client tool is created.
            rest_race.draft_config_hash = 'sha256:live_v2_concurrent'
        return None

    rest_race.custom_handler = _concurrent_draft_edit
    model_race = _make_model(
        rest_race,
        FakeLiveKitTransport(),
        settings=FishAudioAgentsRealtimeModelSettings(fishaudio_agents_tool_sync='sync'),
    )
    with pytest.raises(UserError, match=r'HTTP 409.*Retry connecting'):
        async with agent_sync.realtime(model_race).session():
            pass  # pragma: no cover

    # Attached tool and live/draft state must remain untouched; the created replacement stays unattached.
    assert not any(method == 'PATCH' for method, _, _, _ in rest_race.requests)
    assert rest_race.tools['t1']['description'] == 'Old description.'
    assert rest_race.live_tool_ids == ['t1']
    assert rest_race.draft_tool_ids == ['t1']
    assert rest_race.live_config_hash == 'sha256:live_v2'
    assert rest_race.tools['tool_created_1']['description'] == 'Updated description.'

    # Retrying while the unrelated draft edit is still open refuses before mutating anything further.
    rest_race.requests.clear()
    rest_race.custom_handler = None
    with pytest.raises(UserError, match='already has unpublished changes'):
        async with agent_sync.realtime(model_race).session():
            pass  # pragma: no cover
    assert not any(method in ('POST', 'PATCH', 'DELETE') for method, _, _, _ in rest_race.requests)

    # Once the unrelated draft edit is reverted, retrying still sees the live mismatch and adopts `tool_created_1`.
    rest_race.draft_config_hash = 'sha256:live_v2'
    rest_race.requests.clear()
    transport_retry = FakeLiveKitTransport()
    model_retry = _make_model(
        rest_race,
        transport_retry,
        settings=FishAudioAgentsRealtimeModelSettings(fishaudio_agents_tool_sync='sync'),
    )
    async with agent_sync.realtime(model_retry).session() as session:
        transport_retry.push_agent_event({'type': 'session.ended', 'reason': 'user_hangup'})
        _ = [e async for e in session]

    assert not any(method == 'POST' and path == '/v1/agent/tools' for method, path, _, _ in rest_race.requests)
    assert rest_race.live_tool_ids == ['tool_created_1']
    assert rest_race.draft_tool_ids == ['tool_created_1']
    assert rest_race.draft_config_hash == rest_race.live_config_hash
    assert rest_race.tools['t1']['description'] == 'Old description.'


@pytest.mark.parametrize('has_trailing_delta', [True, False])
async def test_user_transcription_during_speaking_keeps_audio_and_completes(has_trailing_delta: bool) -> None:
    """User speech while `speaking` (non-interruptible greeting, backchannel, or transcript-ahead window) never mutes or interrupts."""
    transport = FakeLiveKitTransport()
    conn = FishAudioAgentsRealtimeConnection(transport, session_id='sess_non_interruptible')
    transport.push(_AgentStateEvent(state='speaking'))
    transport.push(_AudioChunkEvent(data=PCM_CHUNK))
    transport.push(
        _TranscriptionEvent(
            participant_identity='agent_1',
            segment_id='seg_greet',
            text='Welcome to ' if has_trailing_delta else 'Welcome to Acme Support.',
            is_final=False,
            is_delta=True,
            stream_started=True,
        )
    )
    transport.push(
        _TranscriptionEvent(
            participant_identity='user_local',
            segment_id='u_backchannel',
            text='uh-huh',
            is_final=True,
            is_delta=False,
            stream_closed=True,
        )
    )
    # Server keeps voicing the greeting (with or without another text delta after the user speech).
    transport.push(_AudioChunkEvent(data=PCM_CHUNK))
    if has_trailing_delta:
        transport.push(
            _TranscriptionEvent(
                participant_identity='agent_1',
                segment_id='seg_greet',
                text='Acme Support.',
                is_final=False,
                is_delta=True,
            )
        )
    transport.push(
        _TranscriptionEvent(
            participant_identity='agent_1',
            segment_id='seg_greet',
            text='Welcome to Acme Support.',
            is_final=True,
            is_delta=False,
            stream_closed=True,
        )
    )
    transport.push(_AgentStateEvent(state='listening'))
    transport.push_agent_event({'type': 'session.ended', 'reason': 'user_hangup'})

    flat = [ev for frame in [f async for f in conn.frames()] for ev in frame]
    assert not any(isinstance(ev, RealtimeResponseInterruptedEvent) for ev in flat)
    audio_deltas = [ev for ev in flat if isinstance(ev, rt_fish.AudioDelta)]
    assert len(audio_deltas) == 2
    done_events = [ev for ev in flat if isinstance(ev, rt_fish.ResponseDone)]
    assert len(done_events) == 1 and done_events[0].interrupted is False
    final_transcripts = [ev.text for ev in flat if isinstance(ev, rt_fish.OutputTranscript) and ev.is_final]
    assert final_transcripts == ['Welcome to Acme Support.']


async def test_explicit_interrupt_followed_by_new_client_tool_calls(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Explicit `CancelResponse` interrupts the open reply without affecting subsequent client tool calls."""
    monkeypatch.setattr(rt_fish, '_TOOL_CALL_BATCH_WINDOW', 0.01)
    transport = FakeLiveKitTransport()
    conn = FishAudioAgentsRealtimeConnection(transport, session_id='sess_barge')
    transport.push(_AgentStateEvent(state='speaking'))
    transport.push(_AudioChunkEvent(data=PCM_CHUNK))
    transport.push(
        _TranscriptionEvent(
            participant_identity='agent_1',
            segment_id='seg_cut',
            text='Starting ',
            is_final=False,
            is_delta=True,
            stream_started=True,
        )
    )
    transport.push(
        _TranscriptionEvent(
            participant_identity='agent_1',
            segment_id='seg_cut',
            text='Starting',
            is_final=True,
            is_delta=False,
            stream_closed=True,
        )
    )
    transport.push(_AgentStateEvent(state='listening'))
    transport.push_agent_event(
        {'type': 'client_tool.call', 'callId': 'c1', 'toolName': 't1', 'params': {}, 'expectsResponse': True}
    )
    transport.push_agent_event(
        {'type': 'tool.started', 'callId': 'c1', 'toolName': 't1', 'toolSource': 'client', 'input': '{}'}
    )
    transport.push_agent_event(
        {'type': 'client_tool.call', 'callId': 'c2', 'toolName': 't2', 'params': {}, 'expectsResponse': True}
    )
    transport.push_agent_event({'type': 'session.ended', 'reason': 'user_hangup'})

    frames: list[RealtimeFrame] = []
    sent_cancel = False
    async for frame in conn.frames():
        frames.append(frame)
        if not sent_cancel and any(isinstance(ev, rt_fish.AudioDelta) for ev in frame):
            sent_cancel = True
            await conn.send(rt_fish.CancelResponse())
    flat = [ev for frame in frames for ev in frame]
    assert sent_cancel is True
    done_events = [ev for ev in flat if isinstance(ev, rt_fish.ResponseDone)]
    assert len(done_events) == 1 and done_events[0].interrupted is True
    usages = [ev for ev in flat if isinstance(ev, rt_fish.SessionUsage)]
    assert [ev.usage.unmeasured_requests for ev in usages] == [1, 1]
    assert [ev.finish_reason for ev in flat if isinstance(ev, rt_fish.ResponseEnded)] == [None, 'tool_call']
    assert [ev.tool_call_id for ev in flat if isinstance(ev, rt_fish.ToolCall)] == ['c1', 'c2']


async def test_explicit_interrupt_during_mid_filler_tool_call_cancels_response_and_counts_unmeasured() -> None:
    """Explicit `CancelResponse` while a mid-filler tool call is open cancels the turn instead of completing it as `tool_call`."""
    transport = FakeLiveKitTransport()
    conn = FishAudioAgentsRealtimeConnection(transport, session_id='sess_barge_tool')
    transport.push(_AgentStateEvent(state='speaking'))
    transport.push(_AudioChunkEvent(data=PCM_CHUNK))
    transport.push_agent_event(
        {'type': 'client_tool.call', 'callId': 'c_mid', 'toolName': 'lookup', 'params': {}, 'expectsResponse': True}
    )
    transport.push(_AgentStateEvent(state='listening'))
    transport.push_agent_event({'type': 'session.ended', 'reason': 'user_hangup'})

    frames: list[RealtimeFrame] = []
    sent_cancel = False
    async for frame in conn.frames():
        frames.append(frame)
        if not sent_cancel and any(isinstance(ev, rt_fish.ToolCall) for ev in frame):
            sent_cancel = True
            await conn.send(rt_fish.CancelResponse())
    flat = [ev for frame in frames for ev in frame]
    assert sent_cancel is True
    ended = [ev for ev in flat if isinstance(ev, rt_fish.ResponseEnded)]
    assert len(ended) == 1
    assert ended[0].status == 'cancelled'
    usages = [ev for ev in flat if isinstance(ev, rt_fish.SessionUsage)]
    assert usages == [rt_fish.SessionUsage(usage=rt_fish.RequestUsage(unmeasured_requests=1), response_scoped=False)]


async def test_transcript_tail_deadline_does_not_reset_on_unrelated_events(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A hung transcript segment's deadline fires on schedule even when unrelated events keep arriving."""
    now = 100.0
    loop = asyncio.get_running_loop()
    monkeypatch.setattr(loop, 'time', lambda: now)
    monkeypatch.setattr(rt_fish, '_TRANSCRIPT_TAIL_GRACE', 1.0)
    t_deadline = FakeLiveKitTransport()
    conn_deadline = FishAudioAgentsRealtimeConnection(t_deadline, session_id='sess_deadline')

    orig_next = t_deadline.next_event

    async def _clocked_next() -> _TransportEvent:
        nonlocal now
        ev = await orig_next()
        if isinstance(ev, _DataEvent) and b'future.ping' in ev.payload:
            now += 0.6
        return ev

    t_deadline.next_event = _clocked_next
    t_deadline.push(_AgentStateEvent(state='speaking'))
    t_deadline.push(_AudioChunkEvent(data=PCM_CHUNK))
    t_deadline.push(
        _TranscriptionEvent(
            participant_identity='agent_1',
            segment_id='seg_hung',
            text='Never closes',
            is_final=False,
            is_delta=True,
            stream_started=True,
        )
    )
    t_deadline.push(_AgentStateEvent(state='listening'))
    t_deadline.push_agent_event({'type': 'future.ping'})
    t_deadline.push_agent_event({'type': 'future.ping'})
    t_deadline.push_agent_event({'type': 'error', 'code': 'after_ping'})
    t_deadline.push_agent_event({'type': 'session.ended', 'reason': 'user_hangup'})

    flat = [ev for frame in [f async for f in conn_deadline.frames()] for ev in frame]
    done_events = [ev for ev in flat if isinstance(ev, rt_fish.ResponseDone)]
    ended_events = [ev for ev in flat if isinstance(ev, rt_fish.ResponseEnded)]
    assert len(done_events) == 1
    assert done_events[0].interrupted is False
    assert [ev.provider_details for ev in ended_events] == [{'session_id': 'sess_deadline'}]
    err_idx = next(i for i, ev in enumerate(flat) if isinstance(ev, RealtimeSessionErrorEvent))
    done_idx = next(i for i, ev in enumerate(flat) if isinstance(ev, rt_fish.ResponseDone))
    assert done_idx < err_idx


async def test_transcript_tail_deadline_closes_turn_on_new_reply_and_text_mode_reentry(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Starting a new reply while a previous hung segment is open finalizes Turn 1 without splitting Turn 2."""
    now = 100.0
    loop = asyncio.get_running_loop()
    monkeypatch.setattr(loop, 'time', lambda: now)
    monkeypatch.setattr(rt_fish, '_TRANSCRIPT_TAIL_GRACE', 1.0)

    # Audio mode: listening (armed deadline) -> speaking clears deadline before Turn 2 runs past grace.
    t_reenter = FakeLiveKitTransport()
    conn_reenter = FishAudioAgentsRealtimeConnection(t_reenter, session_id='sess_reenter')
    reenter_orig_next = t_reenter.next_event
    reenter_audio_count = 0

    async def _reenter_clocked_next() -> _TransportEvent:
        nonlocal now, reenter_audio_count
        ev = await reenter_orig_next()
        if isinstance(ev, _AudioChunkEvent):
            reenter_audio_count += 1
            if reenter_audio_count == 2:
                now += 1.5
        return ev

    t_reenter.next_event = _reenter_clocked_next
    t_reenter.push(_AgentStateEvent(state='speaking'))
    t_reenter.push(_AudioChunkEvent(data=PCM_CHUNK))
    t_reenter.push(
        _TranscriptionEvent(
            participant_identity='agent_1',
            segment_id='seg_t1_hung',
            text='Turn 1',
            is_final=False,
            is_delta=True,
            stream_started=True,
        )
    )
    t_reenter.push(_AgentStateEvent(state='listening'))
    t_reenter.push(_AgentStateEvent(state='speaking'))
    t_reenter.push(_AudioChunkEvent(data=PCM_CHUNK))
    t_reenter.push(
        _TranscriptionEvent(
            participant_identity='agent_1',
            segment_id='seg_t2',
            text='Turn 2',
            is_final=True,
            is_delta=False,
            stream_started=True,
            stream_closed=True,
        )
    )
    t_reenter.push(_AgentStateEvent(state='listening'))
    t_reenter.push_agent_event({'type': 'session.ended', 'reason': 'user_hangup'})
    flat_reenter = [ev for frame in [f async for f in conn_reenter.frames()] for ev in frame]
    reenter_done_indices = [i for i, ev in enumerate(flat_reenter) if isinstance(ev, rt_fish.ResponseDone)]
    reenter_dones = [flat_reenter[i] for i in reenter_done_indices]
    reenter_ended = [ev for ev in flat_reenter if isinstance(ev, rt_fish.ResponseEnded)]
    assert len(reenter_dones) == 2
    assert all(isinstance(d, rt_fish.ResponseDone) and not d.interrupted for d in reenter_dones)
    assert [ev.provider_details for ev in reenter_ended] == [{'session_id': 'sess_reenter'}] * 2
    audio_indices = [i for i, ev in enumerate(flat_reenter) if isinstance(ev, rt_fish.AudioDelta)]
    t2_transcript_idx = next(
        i for i, ev in enumerate(flat_reenter) if isinstance(ev, rt_fish.OutputTranscript) and ev.text == 'Turn 2'
    )
    assert len(audio_indices) == 2
    assert audio_indices[0] < reenter_done_indices[0] < audio_indices[1] < t2_transcript_idx < reenter_done_indices[1]

    # Text mode: direct speaking (open hung segment) -> thinking finalizes Turn 1 immediately instead of arming
    # into Turn 2, and Turn 2's final transcript closes Turn 2 in the same frame with no clock jump.
    t_text_direct = FakeLiveKitTransport()
    conn_text_direct = FishAudioAgentsRealtimeConnection(
        t_text_direct,
        session_id='sess_text_direct',
        text_output=True,
    )
    t_text_direct.push(_AgentStateEvent(state='speaking'))
    t_text_direct.push(
        _TranscriptionEvent(
            participant_identity='agent_1',
            segment_id='seg_greeting_hung',
            text='Greeting',
            is_final=False,
            is_delta=True,
            stream_started=True,
        )
    )
    t_text_direct.push(_AgentStateEvent(state='thinking'))
    t_text_direct.push(
        _TranscriptionEvent(
            participant_identity='agent_1',
            segment_id='seg_t2_text',
            text='Text reply',
            is_final=True,
            is_delta=False,
            stream_started=True,
            stream_closed=True,
        )
    )
    t_text_direct.push(_AgentStateEvent(state='listening'))
    t_text_direct.push_agent_event({'type': 'session.ended', 'reason': 'user_hangup'})
    td_frames = [f async for f in conn_text_direct.frames()]
    flat_td = [ev for frame in td_frames for ev in frame]
    td_done_indices = [i for i, ev in enumerate(flat_td) if isinstance(ev, rt_fish.ResponseDone)]
    assert len(td_done_indices) == 2
    td_t2_idx = next(
        i for i, ev in enumerate(flat_td) if isinstance(ev, rt_fish.OutputTranscript) and ev.text == 'Text reply'
    )
    assert td_done_indices[0] < td_t2_idx < td_done_indices[1]
    assert any(
        any(isinstance(ev, rt_fish.OutputTranscript) and ev.text == 'Text reply' for ev in frame)
        and any(isinstance(ev, rt_fish.ResponseDone) for ev in frame)
        for frame in td_frames
    )


async def test_client_tool_batch_window_timeout_closes_calls(monkeypatch: pytest.MonkeyPatch) -> None:
    """When no sibling client tool call arrives before `_TOOL_CALL_BATCH_WINDOW`, `_on_timeout` ends the batch."""
    monkeypatch.setattr(rt_fish, '_TOOL_CALL_BATCH_WINDOW', 0.0)
    t_batch = FakeLiveKitTransport()
    conn_batch = FishAudioAgentsRealtimeConnection(t_batch, session_id='sess_batch')
    t_batch.push_agent_event(
        {'type': 'client_tool.call', 'callId': 'c_batch', 'toolName': 'ping', 'params': {}, 'expectsResponse': True}
    )
    batch_events: RealtimeFrame = []
    async for frame in conn_batch.frames():
        batch_events.extend(frame)
        if any(isinstance(ev, rt_fish.SessionUsage) for ev in frame):
            t_batch.push_agent_event({'type': 'session.ended', 'reason': 'user_hangup'})
    assert any(isinstance(ev, rt_fish.ToolCall) and ev.tool_call_id == 'c_batch' for ev in batch_events)
    assert any(isinstance(ev, rt_fish.SessionUsage) for ev in batch_events)


def test_agent_id_rejects_path_traversal_and_special_chars() -> None:
    """Invalid `agent_id` values with path/query/fragment characters are rejected before any REST call."""
    for bad_id in ('', '.', '..', '../other', 'a/b', 'a\\b', 'a?b=1', 'a#frag', 'a%2fb', 'has space'):
        with pytest.raises(UserError, match='Invalid Fish Audio `agent_id`'):
            FishAudioAgentsRealtimeModel(bad_id, provider=FishAudioProvider(api_key='fish-test-key'))


async def test_malformed_session_response_sanitizes_join_token() -> None:
    """Malformed session responses carrying a LiveKit join token raise a sanitized `RealtimeError`."""

    def _malformed_session(request: httpx2.Request) -> httpx2.Response | None:
        if request.method == 'POST' and request.url.path == '/v1/agent/sessions':
            return httpx2.Response(
                200,
                json={'transport': 'livekit', 'livekit_url': 'wss://lk.test', 'token': 'eyJ_secret_jwt_token'},
            )
        return None

    model = _make_model(
        FakeFishRest(custom_handler=_malformed_session),
        FakeLiveKitTransport(),
        settings=FishAudioAgentsRealtimeModelSettings(fishaudio_agents_tool_sync='off'),
    )
    with pytest.raises(RealtimeError, match='did not match the expected schema') as exc_info:
        async with Agent().realtime(model).session():
            pass  # pragma: no cover
    assert 'eyJ_secret_jwt_token' not in str(exc_info.value)
    assert exc_info.value.__cause__ is None
    assert exc_info.value.__suppress_context__ is True


async def test_recorded_model_settings_scrubs_dataclass_llm_fallback() -> None:
    """Dataclass nested under `fishaudio_agents_overrides['llm']` still scrubs `fallback` in spans."""

    @dataclass
    class _LlmOverride:
        temperature: float
        fallback: dict[str, Any]

    exporter = InMemorySpanExporter()
    tracer_provider = TracerProvider()
    tracer_provider.add_span_processor(SimpleSpanProcessor(exporter))
    rest = FakeFishRest()
    transport = FakeLiveKitTransport()
    model = _make_model(rest, transport, settings={'fishaudio_agents_tool_sync': 'off'})
    agent: Agent[None, str] = Agent()
    agent.instrument = InstrumentationSettings(tracer_provider=tracer_provider)
    async with agent.realtime(
        model,
        model_settings=FishAudioAgentsRealtimeModelSettings(
            fishaudio_agents_overrides={'llm': _LlmOverride(temperature=0.3, fallback={'api_key': 'secret_dc_key'})}
        ),
    ).session() as session:
        transport.push_agent_event({'type': 'session.ended', 'reason': 'user_hangup'})
        _ = [e async for e in session]

    spans = exporter.get_finished_spans()
    for span in spans:
        assert 'secret_dc_key' not in json.dumps(dict(span.attributes or {}))
    session_attributes = {s.name: s for s in spans}['invoke_agent agent'].attributes
    assert session_attributes is not None
    assert json.loads(str(session_attributes['model_settings'])) == {
        'fishaudio_agents_tool_sync': 'off',
        'fishaudio_agents_overrides': {'llm': {'temperature': 0.3}},
    }


async def test_rest_transport_error_redacts_header_details() -> None:
    """REST transport and encoding failures omit raw exception text and chains so bearer keys never leak."""

    def _raise_connect_error(_request: httpx2.Request) -> httpx2.Response:
        raise httpx2.ConnectError('Illegal header value b"Bearer fish-secret-token\\n"')

    def _raise_protocol_error(_request: httpx2.Request) -> httpx2.Response:
        raise httpx2.LocalProtocolError('Illegal header value b"Bearer fish-secret-crlf\\r\\nX-Injected: 1"')

    ok_transport = httpx2.MockTransport(lambda _request: httpx2.Response(200, json={}))
    for client, api_key, exc_name in (
        (
            httpx2.AsyncClient(transport=httpx2.MockTransport(_raise_connect_error)),
            'fish-test-key',
            'ConnectError',
        ),
        (
            httpx2.AsyncClient(transport=httpx2.MockTransport(_raise_protocol_error)),
            'fish-secret-crlf\r\nX-Injected: 1',
            'LocalProtocolError',
        ),
        (
            httpx2.AsyncClient(transport=ok_transport),
            'fish-secret-nonascii-\u2014',
            'UnicodeEncodeError',
        ),
        (
            httpx.AsyncClient(transport=httpx.MockTransport(lambda _request: httpx.Response(200, json={}))),
            'fish-secret-nonascii-\u2014',
            'UnicodeEncodeError',
        ),
    ):
        async with client:
            if isinstance(client, httpx.AsyncClient):
                with pytest.warns(PydanticAIDeprecationWarning, match='httpx2.AsyncClient'):
                    provider = FishAudioProvider(api_key=api_key, http_client=client)
            else:
                provider = FishAudioProvider(api_key=api_key, http_client=client)
            model = FishAudioAgentsRealtimeModel(AGENT_ID, provider=provider)
            with pytest.raises(
                RealtimeError, match=rf'Could not reach the Fish Audio API \({exc_name}\)\.'
            ) as rest_exc:
                async with Agent().realtime(model).session():
                    pass  # pragma: no cover
            assert 'fish-secret' not in str(rest_exc.value)
            assert 'fish-secret' not in repr(rest_exc.value)
            assert rest_exc.value.__cause__ is None
            assert rest_exc.value.__context__ is None
            assert rest_exc.value.__suppress_context__ is True


async def test_plaintext_livekit_url_rejected() -> None:
    """Non-TLS `livekit_url` (`ws://`) is rejected before passing credentials to the LiveKit SDK."""

    def _plaintext_url(request: httpx2.Request) -> httpx2.Response | None:
        if request.method == 'POST' and request.url.path == '/v1/agent/sessions':
            return httpx2.Response(
                200,
                json={
                    'session_id': 'sess_plain',
                    'transport': 'livekit',
                    'livekit_url': 'ws://livekit.fish.test',
                    'token': 'tok',
                },
            )
        return None

    model_plain = _make_model(
        FakeFishRest(custom_handler=_plaintext_url),
        FakeLiveKitTransport(),
        settings=FishAudioAgentsRealtimeModelSettings(fishaudio_agents_tool_sync='off'),
    )
    with pytest.raises(RealtimeError, match='non-TLS `livekit_url`'):
        async with Agent().realtime(model_plain).session():
            pass  # pragma: no cover


async def test_livekit_connect_cancellation_settles_join_without_leaking_tasks(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Cancelling `connect()` mid-join settles the uncancelled SDK join inside a shielded scope and disconnects cleanly."""

    class _SlowJoinRoom(_FakeRoom):
        def __init__(self, started: asyncio.Event, release: asyncio.Event, *, fail_after_release: bool = False) -> None:
            super().__init__()
            self._started = started
            self._release = release
            self._fail_after_release = fail_after_release
            self.join_settled = False
            self.disconnect_saw_settled = False

        async def connect(self, url: str, token: str, options: Any = None) -> None:
            self._started.set()
            await self._release.wait()
            if self._fail_after_release:
                self.join_settled = True
                raise rtc.ConnectError('late failure')
            self.join_settled = True
            self.connected_args = (url, token, options)

        async def disconnect(self) -> None:
            await anyio.lowlevel.checkpoint()
            self.disconnected = True
            self.disconnect_saw_settled = self.join_settled

    # Case A: native task.cancel() while join succeeds after release -> disconnect runs AFTER join settles, 0 leaks.
    with no_leaked_tasks():
        started = asyncio.Event()
        release = asyncio.Event()
        room_ok = _SlowJoinRoom(started, release)
        _patch_livekit_sdk(monkeypatch, room_ok)
        transport_ok = _LiveKitRoomTransport(input_sample_rate=24000, output_sample_rate=24000, publish_audio=False)
        task = asyncio.create_task(transport_ok.connect('wss://lk.test', 'tok', connect_timeout=5.0))
        await started.wait()
        task.cancel()
        release.set()
        with pytest.raises(asyncio.CancelledError):
            await task
        assert room_ok.join_settled is True
        assert room_ok.disconnected is True
        assert room_ok.disconnect_saw_settled is True

    # Case B: outer level-triggered `anyio.CancelScope` cancel while late join fails -> settled, retrieved, 0 leaks.
    with no_leaked_tasks():
        started_err = asyncio.Event()
        release_err = asyncio.Event()
        room_err = _SlowJoinRoom(started_err, release_err, fail_after_release=True)
        _patch_livekit_sdk(monkeypatch, room_err)
        transport_err = _LiveKitRoomTransport(input_sample_rate=24000, output_sample_rate=24000, publish_audio=False)
        with anyio.CancelScope() as scope:

            async def _cancel_and_release() -> None:
                await started_err.wait()
                scope.cancel()
                release_err.set()

            async with anyio.create_task_group() as tg:
                tg.start_soon(_cancel_and_release)
                await transport_err.connect('wss://lk.test', 'tok', connect_timeout=5.0)
        assert scope.cancelled_caught is True
        assert room_err.join_settled is True
        assert room_err.disconnected is True
        assert room_err.disconnect_saw_settled is True


async def test_idle_audio_silence_dropped_when_not_speaking() -> None:
    """Continuous silent PCM frames from LiveKit while not in `speaking` state must not open a response."""
    transport = FakeLiveKitTransport()
    conn = FishAudioAgentsRealtimeConnection(transport, session_id='sess_silence')
    silence = b'\x00' * 480
    # Before any state, initializing, listening, and thinking: all audio chunks dropped.
    transport.push(_AudioChunkEvent(data=silence))
    for state in ('initializing', 'listening', 'thinking'):
        transport.push(_AgentStateEvent(state=state))
        transport.push(_AudioChunkEvent(data=silence))
    # Once speaking, audio flows normally; once back to listening, trailing silence is dropped again.
    transport.push(_AgentStateEvent(state='speaking'))
    transport.push(_AudioChunkEvent(data=PCM_CHUNK))
    transport.push(_AgentStateEvent(state='listening'))
    transport.push(_AudioChunkEvent(data=silence))
    transport.push_agent_event({'type': 'session.ended', 'reason': 'user_hangup'})

    flat = [ev for frame in [f async for f in conn.frames()] for ev in frame]
    audio_deltas = [ev for ev in flat if isinstance(ev, rt_fish.AudioDelta)]
    assert [ev.data for ev in audio_deltas] == [PCM_CHUNK]
    done_events = [ev for ev in flat if isinstance(ev, rt_fish.ResponseDone)]
    assert len(done_events) == 1 and done_events[0].interrupted is False


async def test_agent_transcription_eof_with_false_header_attr_is_final(monkeypatch: pytest.MonkeyPatch) -> None:
    """Agent `lk.transcription` streams with `lk.transcription_final='false'` in header finalize on clean EOF."""
    fake_room = _FakeRoom()
    _patch_livekit_sdk(monkeypatch, fake_room)
    transport = _LiveKitRoomTransport(input_sample_rate=24000, output_sample_rate=24000, publish_audio=False)
    await transport.connect('wss://lk.test', 'tok', connect_timeout=5.0)
    try:
        # Non-empty stream whose header keeps `lk.transcription_final='false'` (real Fish Audio behavior).
        fake_room.text_handlers['lk.transcription'](
            _FakeReader(['Hello', ' world.'], {'lk.segment_id': 'a_eof', 'lk.transcription_final': 'false'}),
            'agent_1',
        )
        ev1 = await transport.next_event()
        ev2 = await transport.next_event()
        ev3 = await transport.next_event()
        assert ev1 == _TranscriptionEvent(
            participant_identity='agent_1',
            segment_id='a_eof',
            text='Hello',
            is_final=False,
            is_delta=True,
            stream_started=True,
        )
        assert ev2 == _TranscriptionEvent(
            participant_identity='agent_1',
            segment_id='a_eof',
            text=' world.',
            is_final=False,
            is_delta=True,
        )
        assert ev3 == _TranscriptionEvent(
            participant_identity='agent_1',
            segment_id='a_eof',
            text='Hello world.',
            is_final=True,
            is_delta=False,
            stream_closed=True,
        )

        # Empty stream with `lk.transcription_final='false'` stays `is_final=False`.
        fake_room.text_handlers['lk.transcription'](
            _FakeReader([], {'lk.segment_id': 'a_empty', 'lk.transcription_final': 'false'}),
            'agent_1',
        )
        empty_ev = await transport.next_event()
        assert empty_ev == _TranscriptionEvent(
            participant_identity='agent_1',
            segment_id='a_empty',
            text='',
            is_final=False,
            is_delta=False,
            stream_started=True,
            stream_closed=True,
        )
    finally:
        await transport.close()


async def test_client_tool_call_mid_filler_keeps_speech_part_and_waits_for_post_tool_answer() -> None:
    """A `client_tool.call` arriving mid-filler keeps the filler `SpeechPart` intact and defers turn-complete."""
    rest = FakeFishRest()
    transport = FakeLiveKitTransport()
    agent = Agent()

    @agent.tool_plain
    def get_weather(city: str) -> str:
        """Look up the weather for a city."""
        return f'Sunny and 22C in {city}.'

    model = _make_model(rest, transport, settings={'fishaudio_agents_tool_sync': 'off'})
    turn_completes = 0
    async with agent.realtime(model).session(audio_retention='output_audio') as session:
        await session.send('What is the weather in Tokyo?')
        # Agent begins speaking filler and fires `client_tool.call` mid-sentence (real Fish Audio wire order).
        transport.push(_AgentStateEvent(state='thinking'))
        transport.push(_AgentStateEvent(state='speaking'))
        transport.push(_AudioChunkEvent(data=PCM_CHUNK))
        transport.push(
            _TranscriptionEvent(
                participant_identity='agent_1',
                segment_id='seg_filler',
                text='Let',
                is_final=False,
                is_delta=True,
                stream_started=True,
            )
        )
        transport.push_agent_event(
            {
                'type': 'client_tool.call',
                'callId': 'call_mid_filler',
                'toolName': 'get_weather',
                'params': {'city': 'Tokyo'},
                'expectsResponse': True,
            }
        )
        # Filler finishes speaking after `client_tool.call`, then agent enters `thinking` to process tool result.
        transport.push(_AudioChunkEvent(data=PCM_CHUNK))
        transport.push(
            _TranscriptionEvent(
                participant_identity='agent_1',
                segment_id='seg_filler',
                text=' me check.',
                is_final=False,
                is_delta=True,
            )
        )
        transport.push(
            _TranscriptionEvent(
                participant_identity='agent_1',
                segment_id='seg_filler',
                text='Let me check.',
                is_final=True,
                is_delta=False,
                stream_closed=True,
            )
        )
        transport.push(_AgentStateEvent(state='thinking'))

        async for event in session:
            if isinstance(event, FunctionToolResultEvent):
                # Agent speaks the actual weather answer only after receiving the tool result.
                transport.push(_AgentStateEvent(state='speaking'))
                transport.push(_AudioChunkEvent(data=PCM_CHUNK))
                transport.push(
                    _TranscriptionEvent(
                        participant_identity='agent_1',
                        segment_id='seg_answer',
                        text='Sunny and 22C in Tokyo.',
                        is_final=True,
                        is_delta=False,
                        stream_started=True,
                        stream_closed=True,
                    )
                )
                transport.push(_AgentStateEvent(state='listening'))
                transport.push_agent_event({'type': 'session.ended', 'reason': 'agent_hangup'})
            elif isinstance(event, RealtimeTurnCompleteEvent):
                turn_completes += 1

        messages = session.all_messages()

    assert turn_completes == 1
    assert len(messages) == 4
    tool_response = messages[1]
    assert isinstance(tool_response, ModelResponse)
    assert tool_response.finish_reason == 'tool_call'
    speech_parts = [p for p in tool_response.parts if isinstance(p, SpeechPart)]
    tool_calls = [p for p in tool_response.parts if isinstance(p, ToolCallPart)]
    assert len(speech_parts) == 1 and speech_parts[0].transcript == 'Let me check.'
    assert len(tool_calls) == 1 and tool_calls[0].tool_name == 'get_weather'
    final_response = messages[3]
    assert isinstance(final_response, ModelResponse)
    assert [p.transcript for p in final_response.parts if isinstance(p, SpeechPart)] == ['Sunny and 22C in Tokyo.']


async def test_client_tool_call_while_thinking_keeps_subsequent_pre_tool_filler() -> None:
    """Filler arriving after `client_tool.call` (before `ToolResult`) stays attached to the tool-call turn."""

    async def _run_case(mode: str) -> list[Any]:
        rest = FakeFishRest()
        transport = FakeLiveKitTransport()
        filler_delivered = anyio.Event()
        orig_next = transport.next_event

        async def _watched_next() -> _TransportEvent:
            ev = await orig_next()
            if isinstance(ev, _AudioChunkEvent):
                filler_delivered.set()
            return ev

        transport.next_event = _watched_next
        agent = Agent()

        @agent.tool_plain
        async def get_weather(city: str) -> str:
            with anyio.fail_after(READINESS_WAIT_TIMEOUT):
                await filler_delivered.wait()
            return f'Sunny and 22C in {city}.'

        model = _make_model(rest, transport, settings={'fishaudio_agents_tool_sync': 'off'})
        async with agent.realtime(model).session(audio_retention='output_audio') as session:
            await session.send('What is the weather in Tokyo?')
            transport.push(_AgentStateEvent(state='speaking' if mode == 'speaking_before_call' else 'thinking'))
            transport.push_agent_event(
                {
                    'type': 'client_tool.call',
                    'callId': 'call_after_think',
                    'toolName': 'get_weather',
                    'params': {'city': 'Tokyo'},
                    'expectsResponse': True,
                }
            )
            # Empty keepalive marker before real filler must not split the open tool-call batch.
            transport.push(
                _TranscriptionEvent(
                    participant_identity='agent_1',
                    segment_id='seg_filler',
                    text='',
                    is_final=False,
                    is_delta=True,
                    stream_started=True,
                )
            )
            if mode == 'speaking_before_call':
                transport.push(_AudioChunkEvent(data=PCM_CHUNK))
            elif mode == 'speaking_first':
                transport.push(_AgentStateEvent(state='speaking'))
                transport.push(_AudioChunkEvent(data=PCM_CHUNK))
            else:
                transport.push(
                    _TranscriptionEvent(
                        participant_identity='agent_1',
                        segment_id='seg_filler',
                        text='Let',
                        is_final=False,
                        is_delta=True,
                    )
                )
                transport.push(_AgentStateEvent(state='speaking'))
                transport.push(_AudioChunkEvent(data=PCM_CHUNK))

            async for event in session:
                if isinstance(event, FunctionToolResultEvent):
                    transport.push(
                        _TranscriptionEvent(
                            participant_identity='agent_1',
                            segment_id='seg_filler',
                            text=' me check.' if mode == 'transcript_first' else 'Let me check.',
                            is_final=True,
                            is_delta=False,
                            stream_closed=True,
                        )
                    )
                    transport.push(_AgentStateEvent(state='thinking'))
                    transport.push(_AgentStateEvent(state='speaking'))
                    transport.push(_AudioChunkEvent(data=PCM_CHUNK))
                    transport.push(
                        _TranscriptionEvent(
                            participant_identity='agent_1',
                            segment_id='seg_answer',
                            text='Sunny in Tokyo.',
                            is_final=True,
                            is_delta=False,
                            stream_started=True,
                            stream_closed=True,
                        )
                    )
                    transport.push(_AgentStateEvent(state='listening'))
                    transport.push_agent_event({'type': 'session.ended', 'reason': 'agent_hangup'})

            return list(session.all_messages())

    for mode in ('transcript_first', 'speaking_first', 'speaking_before_call'):
        messages = await _run_case(mode)
        assert [m.kind for m in messages] == ['request', 'response', 'request', 'response']
        tool_resp = messages[1]
        assert isinstance(tool_resp, ModelResponse)
        assert tool_resp.finish_reason == 'tool_call'
        assert [p.tool_name for p in tool_resp.parts if isinstance(p, ToolCallPart)] == ['get_weather']
        assert [p.transcript for p in tool_resp.parts if isinstance(p, SpeechPart)] == ['Let me check.']
        answer_resp = messages[3]
        assert isinstance(answer_resp, ModelResponse)
        assert [p.transcript for p in answer_resp.parts if isinstance(p, SpeechPart)] == ['Sunny in Tokyo.']


async def test_post_tool_filler_after_early_tool_result_and_unanswered_cleanup() -> None:
    """Early `ToolResult` before filler merges `speaking -> thinking -> speaking`, while `_tool_call_unanswered` releases pending hold."""
    # Case 1: fast tool sends `ToolResult` before filler starts (`speaking -> thinking` holds turn until final answer).
    rest = FakeFishRest()
    transport = FakeLiveKitTransport()
    agent = Agent()

    @agent.tool_plain
    def get_weather(city: str) -> str:
        return f'Sunny and 22C in {city}.'

    model = _make_model(rest, transport, settings={'fishaudio_agents_tool_sync': 'off'})
    turn_completes = 0
    async with agent.realtime(model).session(audio_retention='output_audio') as session:
        await session.send('What is the weather in Tokyo?')
        transport.push(_AgentStateEvent(state='thinking'))
        transport.push_agent_event(
            {
                'type': 'client_tool.call',
                'callId': 'call_fast',
                'toolName': 'get_weather',
                'params': {'city': 'Tokyo'},
                'expectsResponse': True,
            }
        )
        async for event in session:
            if isinstance(event, FunctionToolResultEvent):
                transport.push(
                    _TranscriptionEvent(
                        participant_identity='agent_1',
                        segment_id='seg_filler_late',
                        text='Let me check.',
                        is_final=True,
                        is_delta=False,
                        stream_started=True,
                        stream_closed=True,
                    )
                )
                transport.push(_AgentStateEvent(state='speaking'))
                transport.push(_AudioChunkEvent(data=PCM_CHUNK))
                transport.push(_AgentStateEvent(state='thinking'))
                transport.push(_AgentStateEvent(state='speaking'))
                transport.push(_AudioChunkEvent(data=PCM_CHUNK))
                transport.push(
                    _TranscriptionEvent(
                        participant_identity='agent_1',
                        segment_id='seg_answer_late',
                        text='Sunny in Tokyo.',
                        is_final=True,
                        is_delta=False,
                        stream_started=True,
                        stream_closed=True,
                    )
                )
                transport.push(_AgentStateEvent(state='listening'))
                transport.push_agent_event({'type': 'session.ended', 'reason': 'agent_hangup'})
            elif isinstance(event, RealtimeTurnCompleteEvent):
                turn_completes += 1
        messages = session.all_messages()

    assert turn_completes == 1
    assert [m.kind for m in messages] == ['request', 'response', 'request', 'response']
    final_resp = messages[3]
    assert isinstance(final_resp, ModelResponse)
    assert [p.transcript for p in final_resp.parts if isinstance(p, SpeechPart)] == [
        'Let me check.',
        'Sunny in Tokyo.',
    ]

    # Case 2: if a filler pauses `speaking -> thinking` and finishes `thinking -> listening` with no follow-up speech,
    # the held turn finalizes cleanly instead of hanging.
    t_silent = FakeLiveKitTransport()
    conn_silent = FishAudioAgentsRealtimeConnection(t_silent, session_id='sess_post_think_idle')
    t_silent.push(_AgentStateEvent(state='thinking'))
    t_silent.push_agent_event(
        {'type': 'client_tool.call', 'callId': 'c_idle', 'toolName': 't', 'params': {}, 'expectsResponse': True}
    )
    t_silent.push(_AgentStateEvent(state='speaking'))
    t_silent.push(_AudioChunkEvent(data=PCM_CHUNK))
    t_silent.push(
        _TranscriptionEvent(
            participant_identity='agent_1',
            segment_id='seg_hold',
            text='Hold on.',
            is_final=True,
            is_delta=False,
            stream_started=True,
            stream_closed=True,
        )
    )
    t_silent.push(_AgentStateEvent(state='thinking'))
    t_silent.push(_AgentStateEvent(state='listening'))
    t_silent.push_agent_event({'type': 'session.ended', 'reason': 'user_hangup'})
    silent_flat: list[Any] = []
    sent_result = False
    async for frame in conn_silent.frames():
        silent_flat.extend(frame)
        if not sent_result and any(isinstance(ev, rt_fish.ToolCall) for ev in frame):
            sent_result = True
            await conn_silent.send(ToolResult(tool_call_id='c_idle', output='ok'))
    assert any(isinstance(ev, rt_fish.ResponseDone) and not ev.interrupted for ev in silent_flat)

    # Case 3: user transcription while paused in `_post_filler_thinking` finalizes the filler before user speech.
    t_usr = FakeLiveKitTransport()
    conn_usr = FishAudioAgentsRealtimeConnection(t_usr, session_id='sess_usr_mid_think')
    t_usr.push(_AgentStateEvent(state='thinking'))
    t_usr.push_agent_event(
        {'type': 'client_tool.call', 'callId': 'c_usr', 'toolName': 't', 'params': {}, 'expectsResponse': True}
    )
    t_usr.push(_AgentStateEvent(state='speaking'))
    t_usr.push(_AudioChunkEvent(data=PCM_CHUNK))
    t_usr.push(
        _TranscriptionEvent(
            participant_identity='agent_1',
            segment_id='seg_hold_2',
            text='Hold on.',
            is_final=True,
            is_delta=False,
            stream_started=True,
            stream_closed=True,
        )
    )
    t_usr.push(_AgentStateEvent(state='thinking'))
    t_usr.push(
        _TranscriptionEvent(
            participant_identity='user_local',
            segment_id='u_cut',
            text='Never mind',
            is_final=True,
            is_delta=False,
            stream_closed=True,
        )
    )
    t_usr.push_agent_event({'type': 'session.ended', 'reason': 'user_hangup'})
    usr_flat: list[Any] = []
    did_send = False
    async for frame in conn_usr.frames():
        usr_flat.extend(frame)
        for ev in frame:
            if isinstance(ev, rt_fish.ToolCall) and ev.tool_call_id == 'c_usr' and not did_send:
                did_send = True
                await conn_usr.send(ToolResult(tool_call_id='c_usr', output='ok'))
    done_idx = next(i for i, ev in enumerate(usr_flat) if isinstance(ev, rt_fish.ResponseDone))
    usr_idx = next(i for i, ev in enumerate(usr_flat) if isinstance(ev, rt_fish.InputTranscript))
    assert done_idx < usr_idx

    # Case 4: through `Agent.realtime`, a failed tool whose error result cannot be sent invokes `_tool_call_unanswered`
    # and settles the exchange without keeping subsequent speech held as pre-tool filler.
    t_unans = FakeLiveKitTransport()
    orig_publish = t_unans.publish_data

    async def _fail_tool_result_publish(payload: bytes, *, topic: str) -> None:
        if topic == 'client-event' and b'"client_tool.result"' in payload:
            raise _LiveKitTransportError('data channel unavailable')
        await orig_publish(payload, topic=topic)

    t_unans.publish_data = _fail_tool_result_publish
    unans_agent = Agent()

    @unans_agent.tool_plain
    def fail_tool() -> str:
        raise RuntimeError('tool crashed')

    unans_model = _make_model(FakeFishRest(), t_unans, settings={'fishaudio_agents_tool_sync': 'off'})
    with pytest.raises(RuntimeError, match='tool crashed'):
        async with unans_agent.realtime(unans_model).session() as session:
            await session.send('Run tool')
            t_unans.push(_AgentStateEvent(state='thinking'))
            t_unans.push_agent_event(
                {
                    'type': 'client_tool.call',
                    'callId': 'c_unans',
                    'toolName': 'fail_tool',
                    'params': {},
                    'expectsResponse': True,
                }
            )
            async for _event in session:
                pass


async def test_failed_or_cancelled_livekit_join_ends_pending_session() -> None:
    """Failed or cancelled LiveKit joins call best-effort `POST /v1/agent/sessions/{id}/end`."""
    rest = FakeFishRest()
    model = FishAudioAgentsRealtimeModel(
        AGENT_ID,
        provider=FishAudioProvider(api_key='fish_test_key', http_client=rest.make_client()),
        settings=FishAudioAgentsRealtimeModelSettings(fishaudio_agents_tool_sync='off'),
    )
    agent = Agent()

    @asynccontextmanager
    async def _fail_transport(*_args: Any, **_kwargs: Any) -> AsyncGenerator[_LiveKitTransport]:
        raise _LiveKitTransportError('join boom')
        yield  # pragma: no cover

    model._open_transport = _fail_transport  # pyright: ignore[reportPrivateUsage]
    with pytest.raises(RealtimeError, match='join boom'):
        async with agent.realtime(model).session():
            pass  # pragma: no cover
    assert ('POST', '/v1/agent/sessions/sess_123/end') in [(m, p) for m, p, _, _ in rest.requests]

    @asynccontextmanager
    async def _cancel_transport(*_args: Any, **_kwargs: Any) -> AsyncGenerator[_LiveKitTransport]:
        raise asyncio.CancelledError()
        yield  # pragma: no cover

    rest.requests.clear()
    model._open_transport = _cancel_transport  # pyright: ignore[reportPrivateUsage]
    with pytest.raises(asyncio.CancelledError):
        async with agent.realtime(model).session():
            pass  # pragma: no cover
    assert ('POST', '/v1/agent/sessions/sess_123/end') in [(m, p) for m, p, _, _ in rest.requests]

    # Transport error during cleanup POST must be swallowed so the original join error propagates.
    def _fail_end(request: httpx2.Request) -> httpx2.Response | None:
        if request.method == 'POST' and request.url.path.endswith('/end'):
            raise httpx2.ConnectError('cleanup unreachable')
        return None

    rest_flaky = FakeFishRest(custom_handler=_fail_end)
    model_flaky = FishAudioAgentsRealtimeModel(
        AGENT_ID,
        provider=FishAudioProvider(api_key='fish_test_key', http_client=rest_flaky.make_client()),
        settings=FishAudioAgentsRealtimeModelSettings(fishaudio_agents_tool_sync='off'),
    )
    model_flaky._open_transport = _fail_transport  # pyright: ignore[reportPrivateUsage]
    with pytest.raises(RealtimeError, match='join boom'):
        async with agent.realtime(model_flaky).session():
            pass  # pragma: no cover


async def test_tool_call_batch_deadline_expires_despite_idle_silence_frames(monkeypatch: pytest.MonkeyPatch) -> None:
    """Continuous dropped silence audio frames while thinking must not indefinitely reset the tool batch window."""
    now = 200.0
    loop = asyncio.get_running_loop()
    monkeypatch.setattr(loop, 'time', lambda: now)
    monkeypatch.setattr(rt_fish, '_TOOL_CALL_BATCH_WINDOW', 0.05)

    transport = FakeLiveKitTransport()
    conn = FishAudioAgentsRealtimeConnection(transport, session_id='sess_batch_silence')
    orig_next = transport.next_event

    async def _clocked_next() -> _TransportEvent:
        nonlocal now
        ev = await orig_next()
        if isinstance(ev, _AudioChunkEvent):
            now += 0.03
        return ev

    transport.next_event = _clocked_next
    transport.push(_AgentStateEvent(state='thinking'))
    transport.push_agent_event(
        {'type': 'client_tool.call', 'callId': 'c_silent', 'toolName': 'ping', 'params': {}, 'expectsResponse': True}
    )
    # Two 30 ms ticks of idle silence push elapsed time past the 50 ms batch deadline.
    transport.push(_AudioChunkEvent(data=b'\x00' * 480))
    transport.push(_AudioChunkEvent(data=b'\x00' * 480))
    transport.push_agent_event({'type': 'session.ended', 'reason': 'user_hangup'})

    flat = [ev for frame in [f async for f in conn.frames()] for ev in frame]
    usage_idx = next(i for i, ev in enumerate(flat) if isinstance(ev, rt_fish.SessionUsage))
    call_idx = next(i for i, ev in enumerate(flat) if isinstance(ev, rt_fish.ToolCall))
    assert call_idx < usage_idx


async def test_deeply_nested_json_recursion_error_is_recoverable(monkeypatch: pytest.MonkeyPatch) -> None:
    """`RecursionError` from deeply nested JSON (e.g. CPython 3.11–3.14 `json.loads`) is handled cleanly."""
    real_loads = rt_fish.json.loads

    def _fail_nested(raw: str, *args: Any, **kwargs: Any) -> Any:
        if raw.startswith('[[['):
            raise RecursionError('maximum recursion depth exceeded')
        return real_loads(raw, *args, **kwargs)

    monkeypatch.setattr(rt_fish.json, 'loads', _fail_nested)

    transport = FakeLiveKitTransport()
    conn = FishAudioAgentsRealtimeConnection(transport, session_id='sess_deep')
    await conn.send(ToolResult(tool_call_id='c_deep', output='[[[1]]]'))
    assert ('client-event', {'type': 'client_tool.result', 'callId': 'c_deep', 'result': '[[[1]]]'}) in (
        transport.published_data
    )
    transport.push(_DataEvent(topic='agent-event', payload=b'[[[1]]]'))
    transport.push_agent_event({'type': 'session.ended', 'reason': 'user_hangup'})
    flat = [ev for frame in [f async for f in conn.frames()] for ev in frame]
    assert any(
        isinstance(ev, RealtimeSessionErrorEvent) and ev.recoverable and 'Failed to parse' in ev.message for ev in flat
    )


async def test_unsafe_session_id_in_response_rejected() -> None:
    """Session responses with path/query delimiters in `session_id` fail fast before any cleanup POST."""
    rest_bad_id = FakeFishRest(
        session_response={
            'session_id': '../evil?x=1',
            'transport': 'livekit',
            'livekit_url': 'wss://livekit.fish.test',
            'token': 'jwt_tok',
        }
    )
    model = FishAudioAgentsRealtimeModel(
        AGENT_ID,
        provider=FishAudioProvider(api_key='fish_test_key', http_client=rest_bad_id.make_client()),
        settings=FishAudioAgentsRealtimeModelSettings(fishaudio_agents_tool_sync='off'),
    )
    agent = Agent()
    with pytest.raises(RealtimeError, match='invalid `session_id`'):
        async with agent.realtime(model).session():
            pass  # pragma: no cover


def test_model_repr_excludes_settings() -> None:
    """`repr(model)` omits `settings` so fallback API keys and secrets are never logged via repr."""
    model = FishAudioAgentsRealtimeModel(
        AGENT_ID,
        provider=FishAudioProvider(api_key='fish_test_key'),
        settings=FishAudioAgentsRealtimeModelSettings(
            fishaudio_agents_llm_fallback={'primary': {'api_key': 'sk-secret-fallback-key'}},
        ),
    )
    assert 'sk-secret-fallback-key' not in repr(model)


async def test_tool_sync_publish_409_raises_retryable_user_error() -> None:
    """A concurrent publish returning HTTP 409 (`draft_changed`) leaves live/attached tools unchanged and retry adopts cleanly."""
    rest: FakeFishRest

    def _concurrent_publish(request: httpx2.Request) -> httpx2.Response | None:
        if request.method == 'POST' and request.url.path == f'/v1/agent/agents/{AGENT_ID}/publish':
            # Simulate a concurrent worker publishing an unrelated version right before our publish lands.
            rest.live_version_number = 3
            rest.live_config_hash = 'sha256:live_v3'
            rest.draft_config_hash = 'sha256:live_v3'
            rest.custom_handler = None
            return None
        return None

    rest = FakeFishRest(
        live_tool_ids=['t_old'],
        draft_tool_ids=['t_old'],
        tools={
            't_old': {
                'tool_id': 't_old',
                'name': 'get_weather',
                'description': 'Old weather.',
                'tool_type': 'client',
                'parameters': {
                    'additionalProperties': False,
                    'type': 'object',
                    'properties': {'city': {'type': 'string'}},
                },
                'expects_response': True,
            }
        },
        custom_handler=_concurrent_publish,
    )
    agent = Agent()

    @agent.tool_plain
    def get_weather(city: str) -> str:
        """Look up weather."""
        return city  # pragma: no cover

    model = _make_model(rest, FakeLiveKitTransport(), settings={'fishaudio_agents_tool_sync': 'sync'})
    with pytest.raises(UserError, match=r'HTTP 409.*Retry connecting'):
        async with agent.realtime(model).session():
            pass  # pragma: no cover

    # After 409: existing attached tool is untouched, live/draft stay consistent on v3, new tool is unattached.
    assert rest.tools['t_old']['description'] == 'Old weather.'
    assert rest.live_tool_ids == ['t_old']
    assert rest.draft_tool_ids == ['t_old']
    assert rest.live_config_hash == 'sha256:live_v3'
    assert rest.draft_config_hash == 'sha256:live_v3'
    assert rest.tools['tool_created_1']['description'] == 'Look up weather.'

    # Retry adopts `tool_created_1` without creating a second tool and publishes cleanly.
    transport_retry = FakeLiveKitTransport()
    model_retry = _make_model(rest, transport_retry, settings={'fishaudio_agents_tool_sync': 'sync'})
    async with agent.realtime(model_retry).session() as session:
        transport_retry.push_agent_event({'type': 'session.ended', 'reason': 'user_hangup'})
        _ = [e async for e in session]

    create_calls = [req for req in rest.requests if req[0] == 'POST' and req[1] == '/v1/agent/tools']
    assert len(create_calls) == 1
    assert rest.live_tool_ids == ['tool_created_1']
    assert rest.draft_tool_ids == ['tool_created_1']
    assert rest.draft_config_hash == rest.live_config_hash


async def test_session_exit_while_reconnecting_ends_session_over_rest() -> None:
    """Closing a session while LiveKit is reconnecting falls back to `POST /v1/agent/sessions/{id}/end`."""
    rest = FakeFishRest()
    transport = FakeLiveKitTransport()
    model = _make_model(rest, transport, settings={'fishaudio_agents_tool_sync': 'off'})
    agent = Agent()

    async with agent.realtime(model).session():
        transport.reconnecting = True

    assert ('client-event', {'type': 'user.hangup'}) not in transport.published_data
    assert ('POST', '/v1/agent/sessions/sess_123/end') in [(m, p) for m, p, _, _ in rest.requests]


async def test_session_exit_after_failed_hangup_ends_session_over_rest(monkeypatch: pytest.MonkeyPatch) -> None:
    """If `user.hangup` fails to publish on exit, `connect()` falls back to `POST /v1/agent/sessions/{id}/end`."""
    rest = FakeFishRest()
    transport = FakeLiveKitTransport()
    model = _make_model(rest, transport, settings={'fishaudio_agents_tool_sync': 'off'})
    agent = Agent()

    async def _fail_publish(_payload: bytes, *, topic: str) -> None:
        raise _LiveKitTransportError(f'failed on {topic}')

    async with agent.realtime(model).session():
        monkeypatch.setattr(transport, 'publish_data', _fail_publish)

    assert ('POST', '/v1/agent/sessions/sess_123/end') in [(m, p) for m, p, _, _ in rest.requests]


async def test_hanging_session_end_rest_bounded_on_cancelled_connect(monkeypatch: pytest.MonkeyPatch) -> None:
    """A hanging `POST /v1/agent/sessions/{id}/end` is bounded by `_SESSION_END_REST_TIMEOUT` on cancel."""
    monkeypatch.setattr(rt_fish, '_SESSION_END_REST_TIMEOUT', 0.02)
    rest = FakeFishRest()
    end_started = asyncio.Event()
    never = asyncio.Event()

    async def _async_handler(request: httpx2.Request) -> httpx2.Response:
        if request.method == 'POST' and request.url.path.endswith('/end'):
            end_started.set()
            await never.wait()
            raise AssertionError('unreachable')  # pragma: no cover
        return rest._handle(request)  # pyright: ignore[reportPrivateUsage]

    client = httpx2.AsyncClient(transport=httpx2.MockTransport(_async_handler))
    model = FishAudioAgentsRealtimeModel(
        AGENT_ID,
        provider=FishAudioProvider(api_key='fish_test_key', http_client=client),
        settings=FishAudioAgentsRealtimeModelSettings(fishaudio_agents_tool_sync='off'),
    )

    @asynccontextmanager
    async def _cancel_open(*_args: Any, **_kwargs: Any) -> AsyncGenerator[_LiveKitTransport]:
        raise asyncio.CancelledError()
        yield  # pragma: no cover

    model._open_transport = _cancel_open  # pyright: ignore[reportPrivateUsage]
    agent = Agent()
    with anyio.fail_after(READINESS_WAIT_TIMEOUT), pytest.raises(asyncio.CancelledError):
        async with agent.realtime(model).session():
            pass  # pragma: no cover
    assert end_started.is_set()


async def test_livekit_cassette_record_and_replay_roundtrip(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """`_LiveKitRecordingTransport`, `_LiveKitReplayTransport`, and `attach_livekit_cassette` round-trip all event kinds."""
    from .livekit_cassettes import (
        _LiveKitRecordingTransport,  # pyright: ignore[reportPrivateUsage]
        _LiveKitReplayTransport,  # pyright: ignore[reportPrivateUsage]
        attach_livekit_cassette,
    )

    secret_val = 'fish_secret_key_1234567890'
    monkeypatch.setenv('FISH_API_KEY', secret_val)
    cassette_path = tmp_path / 'nested' / 'roundtrip.yaml'

    # Missing cassette under default `record_mode='none'` raises a clear error.
    rest = FakeFishRest()
    missing_model = FishAudioAgentsRealtimeModel(
        AGENT_ID,
        provider=FishAudioProvider(api_key='fish_test_key', http_client=rest.make_client()),
    )
    with pytest.raises(RuntimeError, match='Missing LiveKit cassette'):
        attach_livekit_cassette(missing_model, cassette_path, record_mode=None)

    inner = FakeLiveKitTransport(local_identity='user_prod_real_id')
    for ev in (
        _AgentStateEvent('listening'),
        _AudioChunkEvent(b'\x01\x02' * 20),
        _AudioChunkEvent(b'\x03\x04' * 20),
        _TranscriptionEvent('user_prod_real_id', 'seg-u', f'key {secret_val}', True, False, True, True),
        _TranscriptionEvent('agent_prod_sess_secret', 'seg-a', 'Hello', True, False, True, True),
        _DataEvent('agent-event', json.dumps({'type': 'ping', 'items': ['Bearer tok_secret', 1]}).encode('utf-8')),
        _DataEvent('raw-topic', b'\xff\xfe' + secret_val.encode('utf-8')),
        _ReconnectEvent('reconnecting'),
        _ReconnectEvent('reconnected'),
        _AgentStateEvent('idle'),
        _DisconnectEvent('SERVER_SHUTDOWN'),
    ):
        inner.push(ev)

    recorder = _LiveKitRecordingTransport(inner, cassette_path)
    assert recorder.local_identity == 'user_prod_real_id'
    assert recorder.is_connected is True
    assert recorder.is_reconnecting is False

    # Drive recording with interleaved sends, coalesced audio sends, and session-ending hangup.
    assert isinstance(await recorder.next_event(), _AgentStateEvent)
    await recorder.publish_data(
        json.dumps({'type': 'user.message', 'text': 'hi'}).encode('utf-8'), topic='client-event'
    )
    await recorder.send_audio(b'\x00' * 40)
    await recorder.send_audio(b'\x00' * 40)
    await recorder.send_audio(b'\x11' * 40)
    for _ in range(9):
        await recorder.next_event()
    # Record a trailing unread received event ahead of `user.hangup`, plus a non-hangup send check on replay.
    await recorder.publish_data(json.dumps({'type': 'user.hangup'}).encode('utf-8'), topic='client-event')
    assert isinstance(await recorder.next_event(), _DisconnectEvent)
    await recorder.close()
    await recorder.save()  # idempotent second save

    raw_yaml = await anyio.Path(cassette_path).read_text(encoding='utf-8')
    assert secret_val not in raw_yaml
    assert 'user_prod_real_id' not in raw_yaml
    assert 'agent_prod_sess_secret' not in raw_yaml
    assert 'tok_secret' not in raw_yaml

    # Replay the recorded cassette and verify every event, state flag, and outbound send assertion.
    replay = await _LiveKitReplayTransport.from_path(cassette_path)
    assert replay.local_identity == 'user_local'
    assert replay.is_connected is True
    assert replay.is_reconnecting is False

    assert await replay.next_event() == _AgentStateEvent('listening')

    # Outbound publish_data + coalesced send_audio validate against the recorded sends.
    await replay.publish_data(json.dumps({'type': 'user.message', 'text': 'hi'}).encode('utf-8'), topic='client-event')
    await replay.send_audio(b'\x00' * 40)
    await replay.send_audio(b'\x00' * 40)
    await replay.send_audio(b'\x11' * 40)

    # Coalesced inbound audio yields exact recorded frame count (2 frames with first truncated 32-byte prefix).
    audio_1 = await replay.next_event()
    audio_2 = await replay.next_event()
    assert audio_1 == _AudioChunkEvent((b'\x01\x02' * 20)[:32])
    assert audio_2 == _AudioChunkEvent((b'\x01\x02' * 20)[:32])

    u_tx = await replay.next_event()
    assert u_tx == _TranscriptionEvent('user_local', 'seg-u', 'key <scrubbed>', True, False, True, True)
    assert await replay.next_event() == _TranscriptionEvent('agent_remote', 'seg-a', 'Hello', True, False, True, True)
    data_ev = await replay.next_event()
    assert isinstance(data_ev, _DataEvent) and data_ev.topic == 'agent-event'
    assert json.loads(data_ev.payload.decode('utf-8')) == {'type': 'ping', 'items': ['<scrubbed>', 1]}
    assert await replay.next_event() == _DataEvent('raw-topic', b'\xff\xfe')

    assert await replay.next_event() == _ReconnectEvent('reconnecting')
    assert replay.is_reconnecting is True
    assert await replay.next_event() == _ReconnectEvent('reconnected')
    assert replay.is_reconnecting is False

    # Sending `user.hangup` skips past the unread `_AgentStateEvent('idle')` sitting before it.
    await replay.publish_data(json.dumps({'type': 'user.hangup'}).encode('utf-8'), topic='client-event')
    assert await replay.next_event() == _DisconnectEvent('SERVER_SHUTDOWN')
    assert replay.is_connected is False
    # Past end of cassette returns a clean client-initiated disconnect.
    assert await replay.next_event() == _DisconnectEvent('CLIENT_INITIATED')
    await replay.close()
    assert await replay.next_event() == _DisconnectEvent('CLIENT_INITIATED')

    # Also cover concurrent `publish_data`/`send_audio` waiting while `next_event()` drains preceding received frames,
    # plus `attach_livekit_cassette` in record mode.
    cassette_path_2 = tmp_path / 'interleaved.yaml'
    inner_2 = FakeLiveKitTransport(local_identity='u2')
    inner_2.push(_AgentStateEvent('listening'))
    inner_2.push(_AgentStateEvent('thinking'))

    @asynccontextmanager
    async def _fake_open(*_args: Any, **_kwargs: Any) -> AsyncGenerator[_LiveKitTransport]:
        yield inner_2

    rec_model = FishAudioAgentsRealtimeModel(
        AGENT_ID,
        provider=FishAudioProvider(api_key='fish_test_key', http_client=rest.make_client()),
    )
    rec_model._open_transport = _fake_open  # pyright: ignore[reportPrivateUsage]
    attach_livekit_cassette(rec_model, cassette_path_2, record_mode='rewrite')
    async with rec_model._open_transport(  # pyright: ignore[reportPrivateUsage]
        'wss://livekit.example',
        'tok',
        input_sample_rate=24000,
        output_sample_rate=24000,
        connect_timeout=5.0,
        publish_audio=False,
    ) as rec_t:
        await rec_t.next_event()
        await rec_t.publish_data(
            json.dumps({'type': 'user.message', 'text': 'go'}).encode('utf-8'), topic='client-event'
        )
        await rec_t.next_event()
        await rec_t.send_audio(b'\x22' * 32)
    assert cassette_path_2.exists()

    replay_2 = await _LiveKitReplayTransport.from_path(cassette_path_2)
    received_2: list[_TransportEvent] = []

    async def _drain() -> None:
        received_2.append(await replay_2.next_event())
        received_2.append(await replay_2.next_event())

    async def _send() -> None:
        await replay_2.publish_data(
            json.dumps({'type': 'user.message', 'text': 'go'}).encode('utf-8'), topic='client-event'
        )
        await replay_2.send_audio(b'\x22' * 32)

    async with anyio.create_task_group() as tg:
        tg.start_soon(_send)
        tg.start_soon(_drain)
    assert received_2 == [_AgentStateEvent('listening'), _AgentStateEvent('thinking')]
    # Sending `user.hangup` with no remaining recorded send raises cleanly.
    with pytest.raises(AssertionError, match='no matching recorded send'):
        await replay_2.publish_data(json.dumps({'type': 'user.hangup'}).encode('utf-8'), topic='client-event')
    await replay_2.close()

    # Sending `user.hangup` when the next recorded send is a non-hangup frame does not skip past it.
    replay_3 = _LiveKitReplayTransport(
        local_identity='user_local',
        interactions=[
            {'direction': 'sent', 'kind': 'data', 'topic': 'client-event', 'payload': {'type': 'user.message'}}
        ],
    )
    with pytest.raises(AssertionError, match='data frame mismatch'):
        await replay_3.publish_data(json.dumps({'type': 'user.hangup'}).encode('utf-8'), topic='client-event')
    await replay_3.close()


async def test_livekit_transport_waits_for_delayed_agent_ready(monkeypatch: pytest.MonkeyPatch) -> None:
    """`connect()` waits until a remote agent joins and publishes `fish.agent.ready`."""
    room = _FakeRoom(remote_participants={})
    _patch_livekit_sdk(monkeypatch, room)
    transport = _LiveKitRoomTransport(input_sample_rate=24000, output_sample_rate=24000, publish_audio=False)
    agent_p = _FakeParticipant('agent_delayed', attributes={'lk.agent.state': 'initializing'})

    async def _signal_ready() -> None:
        await anyio.lowlevel.checkpoint()
        room.remote_participants['agent_delayed'] = agent_p
        room.handlers['participant_connected'](agent_p)
        await anyio.lowlevel.checkpoint()
        room.handlers['participant_attributes_changed']({'fish.agent.ready': '1700000000000'}, agent_p)

    async with anyio.create_task_group() as tg:
        tg.start_soon(_signal_ready)
        await transport.connect('wss://lk.test', 'tok', connect_timeout=5.0)
    assert transport.is_connected is True
    await transport.close()


async def test_livekit_transport_agent_ready_fallback_for_older_runtime(monkeypatch: pytest.MonkeyPatch) -> None:
    """Older runtimes that set `lk.agent.state` without `fish.agent.ready` succeed after `_AGENT_READY_FALLBACK`."""
    monkeypatch.setattr(rt_fish, '_AGENT_READY_FALLBACK', 0.0)
    room = _FakeRoom(
        remote_participants={'agent_old': _FakeParticipant('agent_old', attributes={'lk.agent.state': 'listening'})}
    )
    _patch_livekit_sdk(monkeypatch, room)
    transport = _LiveKitRoomTransport(input_sample_rate=24000, output_sample_rate=24000, publish_audio=False)
    await transport.connect('wss://lk.test', 'tok', connect_timeout=5.0)
    assert transport.is_connected is True
    await transport.close()


async def test_livekit_transport_agent_join_timeout(monkeypatch: pytest.MonkeyPatch) -> None:
    """`connect()` fails with `_LiveKitTransportError` if no remote agent participant joins in time."""
    monkeypatch.setattr(rt_fish, '_AGENT_JOIN_TIMEOUT', 0.0)
    room = _FakeRoom(remote_participants={})
    _patch_livekit_sdk(monkeypatch, room)
    transport = _LiveKitRoomTransport(input_sample_rate=24000, output_sample_rate=24000, publish_audio=False)
    with pytest.raises(_LiveKitTransportError, match='Timed out waiting for the Fish Audio agent participant'):
        await transport.connect('wss://lk.test', 'tok', connect_timeout=5.0)


async def test_livekit_transport_disconnect_before_agent_ready(monkeypatch: pytest.MonkeyPatch) -> None:
    """A room disconnect during `room.connect` aborts the readiness wait immediately."""

    class _DisconnectDuringConnectRoom(_FakeRoom):
        async def connect(self, url: str, token: str, options: Any = None) -> None:
            await super().connect(url, token, options)
            self.handlers['disconnected'](5)  # ROOM_DELETED

    _patch_livekit_sdk(monkeypatch, _DisconnectDuringConnectRoom(remote_participants={}))
    transport = _LiveKitRoomTransport(input_sample_rate=24000, output_sample_rate=24000, publish_audio=False)
    with pytest.raises(_LiveKitTransportError, match='disconnected before the Fish Audio agent became ready'):
        await transport.connect('wss://lk.test', 'tok', connect_timeout=5.0)


async def test_livekit_transport_disconnect_mid_ready_wait(monkeypatch: pytest.MonkeyPatch) -> None:
    """A room disconnect while awaiting agent join wakes `_wait_for_event_or_disconnect` and raises."""
    room = _FakeRoom(remote_participants={})
    _patch_livekit_sdk(monkeypatch, room)
    transport = _LiveKitRoomTransport(input_sample_rate=24000, output_sample_rate=24000, publish_audio=False)
    connect_task = asyncio.create_task(transport.connect('wss://lk.test', 'tok', connect_timeout=5.0))
    for _ in range(4):
        await anyio.lowlevel.checkpoint()
    room.handlers['disconnected'](999)
    with pytest.raises(_LiveKitTransportError, match='disconnected before the Fish Audio agent became ready'):
        await connect_task


async def test_livekit_transport_track_unsubscribed_allows_resubscribe(monkeypatch: pytest.MonkeyPatch) -> None:
    """Unsubscribing an agent audio track clears its stream so the same sid can be re-subscribed."""
    track = _FakeTrack(rtc.TrackKind.KIND_AUDIO, sid='TR_rejoin')
    agent_p = _FakeParticipant(
        'agent_1',
        attributes={'lk.agent.state': 'listening', 'fish.agent.ready': '1700000000000'},
        tracks=[track],
    )
    room = _FakeRoom(remote_participants={'agent_1': agent_p})
    streams_created = 0

    def _from_track(**_kwargs: Any) -> _FakeAudioStream:
        nonlocal streams_created
        streams_created += 1
        return _FakeAudioStream([PCM_CHUNK])

    _patch_livekit_sdk(monkeypatch, room, _from_track)
    transport = _LiveKitRoomTransport(input_sample_rate=24000, output_sample_rate=24000, publish_audio=False)
    await transport.connect('wss://lk.test', 'tok', connect_timeout=5.0)
    assert streams_created == 1

    room.handlers['track_unsubscribed'](track, None, agent_p)
    room.handlers['track_unsubscribed'](_FakeTrack(rtc.TrackKind.KIND_AUDIO, sid='TR_unknown'), None, agent_p)
    await anyio.lowlevel.checkpoint()
    room.handlers['track_subscribed'](track, None, agent_p)
    assert streams_created == 2
    await transport.close()


async def test_livekit_transport_capture_frame_exception_wraps_as_transport_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """`AudioSource.capture_frame` raising bare `Exception` maps to `_LiveKitTransportError`."""
    room = _FakeRoom()
    _patch_livekit_sdk(monkeypatch, room)
    transport = _LiveKitRoomTransport(input_sample_rate=24000, output_sample_rate=24000, publish_audio=True)
    await transport.connect('wss://lk.test', 'tok', connect_timeout=5.0)
    source = transport._audio_source  # pyright: ignore[reportPrivateUsage]
    assert source is not None

    async def _boom(_frame: rtc.AudioFrame) -> None:
        raise Exception('ffi capture failed')

    monkeypatch.setattr(source, 'capture_frame', _boom)
    with pytest.raises(_LiveKitTransportError, match='Failed to capture audio frame: ffi capture failed'):
        await transport.send_audio(PCM_CHUNK)
    await transport.close()


async def test_livekit_transport_reconnect_refreshes_identity_and_ends_empty_roster(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Full reconnect refreshes `local_identity` and re-seeds tracks; reconnecting into an empty room emits `agent_hangup`."""
    track = _FakeTrack(rtc.TrackKind.KIND_AUDIO, sid='TR_rejoin')
    agent_p = _FakeParticipant(
        'agent_1',
        attributes={'lk.agent.state': 'listening', 'fish.agent.ready': '1700000000000'},
        tracks=[track],
    )
    room = _FakeRoom(remote_participants={'agent_1': agent_p})
    streams_created = 0

    def _from_track(**_kwargs: Any) -> _FakeAudioStream:
        nonlocal streams_created
        streams_created += 1
        return _FakeAudioStream([PCM_CHUNK])

    _patch_livekit_sdk(monkeypatch, room, _from_track)
    transport = _LiveKitRoomTransport(input_sample_rate=24000, output_sample_rate=24000, publish_audio=False)
    await transport.connect('wss://lk.test', 'tok', connect_timeout=5.0)
    assert streams_created == 1

    room.local_participant = _FakeParticipant('user_reconnected', kind=rtc.ParticipantKind.PARTICIPANT_KIND_STANDARD)
    room.handlers['reconnecting']()
    room.handlers['reconnected']()
    assert transport.local_identity == 'user_reconnected'
    assert streams_created == 2

    # Departure while reconnecting does not emit hangup; reconnecting with an empty roster does.
    room.handlers['reconnecting']()
    room.remote_participants.clear()
    room.handlers['participant_disconnected'](agent_p)
    await anyio.lowlevel.checkpoint()
    assert transport.is_connected is True

    room.handlers['reconnected']()
    events: list[_TransportEvent] = []
    while True:
        ev = await transport.next_event()
        events.append(ev)
        if isinstance(ev, _DisconnectEvent):
            break
    assert events[-1] == _DisconnectEvent(reason='agent_hangup')
    await transport.close()


async def test_livekit_transport_agent_departure_emits_agent_hangup(monkeypatch: pytest.MonkeyPatch) -> None:
    """An agent participant leaving a connected room without `session.ended` emits `agent_hangup`."""
    room = _FakeRoom()
    _patch_livekit_sdk(monkeypatch, room)
    transport = _LiveKitRoomTransport(input_sample_rate=24000, output_sample_rate=24000, publish_audio=False)
    await transport.connect('wss://lk.test', 'tok', connect_timeout=5.0)
    departed = room.remote_participants.pop('agent_1')
    room.handlers['participant_disconnected'](departed)
    assert await transport.next_event() == _DisconnectEvent(reason='agent_hangup')
    await transport.close()


async def test_livekit_transport_pins_first_agent_kind_and_drops_others(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Only the first `PARTICIPANT_KIND_AGENT` is pinned; unattributed, non-agent, and second agents are dropped."""
    import yaml

    from .livekit_cassettes import _LiveKitRecordingTransport  # pyright: ignore[reportPrivateUsage]

    monkeypatch.setattr(rt_fish, '_AGENT_READY_FALLBACK', 0.05)
    streams_started = 0

    def _from_track(**_kwargs: Any) -> _FakeAudioStream:
        nonlocal streams_started
        streams_started += 1
        return _FakeAudioStream([PCM_CHUNK])

    observer = _FakeParticipant(
        'client_other',
        kind=rtc.ParticipantKind.PARTICIPANT_KIND_STANDARD,
        attributes={'fish.agent.ready': '1', 'lk.agent.state': 'speaking'},
        tracks=[_FakeTrack(rtc.TrackKind.KIND_AUDIO, sid='tr_observer')],
    )
    blank_agent = _FakeParticipant(
        '',
        kind=rtc.ParticipantKind.PARTICIPANT_KIND_AGENT,
        attributes={'fish.agent.ready': '1'},
    )
    primary_agent = _FakeParticipant(
        'agent_primary',
        kind=rtc.ParticipantKind.PARTICIPANT_KIND_AGENT,
        attributes={'fish.agent.ready': '1', 'lk.agent.state': 'listening'},
    )
    second_agent = _FakeParticipant(
        'agent_secondary',
        kind=rtc.ParticipantKind.PARTICIPANT_KIND_AGENT,
        attributes={'fish.agent.ready': '1', 'lk.agent.state': 'speaking'},
        tracks=[_FakeTrack(rtc.TrackKind.KIND_AUDIO, sid='tr_second_agent')],
    )

    room = _FakeRoom(remote_participants={'client_other': observer})
    _patch_livekit_sdk(monkeypatch, room, _from_track)
    transport = _LiveKitRoomTransport(input_sample_rate=24000, output_sample_rate=24000, publish_audio=False)
    try:
        # `publish_data` refuses to broadcast while no `PARTICIPANT_KIND_AGENT` is pinned.
        transport._connected = True  # pyright: ignore[reportPrivateUsage]
        with pytest.raises(_LiveKitTransportError, match='before a Fish Audio agent participant has been pinned'):
            await transport.publish_data(b'{}', topic='client-event')
        transport._connected = False  # pyright: ignore[reportPrivateUsage]

        async def _join_sequence() -> None:
            await anyio.lowlevel.checkpoint()
            # Non-agent attributes/data/tracks and empty-identity agents never satisfy readiness or pin.
            room.handlers['participant_connected'](blank_agent)
            room.handlers['participant_attributes_changed']({'lk.agent.state': 'speaking'}, observer)
            room.handlers['data_received'](
                type('Pkt', (), {'topic': 'agent-event', 'data': b'{"type":"client_tool.call"}', 'participant': None})()
            )
            room.handlers['data_received'](
                type(
                    'Pkt', (), {'topic': 'agent-event', 'data': b'{"type":"client_tool.call"}', 'participant': observer}
                )()
            )
            room.handlers['track_subscribed'](_FakeTrack(rtc.TrackKind.KIND_AUDIO, sid='tr_obs_sub'), None, observer)
            room.text_handlers['lk.transcription'](_FakeReader(['spoof'], {'lk.segment_id': 's_obs'}), 'client_other')
            assert transport.agent_identity is None
            assert streams_started == 0

            # Pin the first real `PARTICIPANT_KIND_AGENT`.
            room.remote_participants['agent_primary'] = primary_agent
            room.handlers['participant_connected'](primary_agent)

        async with anyio.create_task_group() as tg:
            tg.start_soon(_join_sequence)
            await transport.connect('wss://lk.test', 'tok', connect_timeout=5.0)

        assert transport.agent_identity == 'agent_primary'
        assert transport.agent_kind == rtc.ParticipantKind.PARTICIPANT_KIND_AGENT
        assert await transport.next_event() == _AgentStateEvent(state='listening')

        # Second `PARTICIPANT_KIND_AGENT` cannot hijack state, data, audio, or transcriptions.
        room.remote_participants['agent_secondary'] = second_agent
        room.handlers['participant_connected'](second_agent)
        room.handlers['participant_attributes_changed']({'lk.agent.state': 'speaking'}, second_agent)
        room.handlers['data_received'](
            type(
                'Pkt',
                (),
                {'topic': 'agent-event', 'data': b'{"type":"client_tool.call","id":"2"}', 'participant': second_agent},
            )()
        )
        room.handlers['track_subscribed'](_FakeTrack(rtc.TrackKind.KIND_AUDIO, sid='tr_sec_sub'), None, second_agent)
        room.text_handlers['lk.transcription'](_FakeReader(['spoof2'], {'lk.segment_id': 's_sec'}), 'agent_secondary')
        assert streams_started == 0

        # Pinned agent data and audio arrive, and outbound data targets only `['agent_primary']`.
        room.handlers['data_received'](
            type(
                'Pkt', (), {'topic': 'agent-event', 'data': b'{"type":"user.activity"}', 'participant': primary_agent}
            )()
        )
        assert await transport.next_event() == _DataEvent(topic='agent-event', payload=b'{"type":"user.activity"}')
        room.handlers['track_subscribed'](
            _FakeTrack(rtc.TrackKind.KIND_AUDIO, sid='tr_primary_sub'), None, primary_agent
        )
        assert streams_started == 1
        assert await transport.next_event() == _AudioChunkEvent(PCM_CHUNK)
        await transport.publish_data(b'{"type":"client_tool.result"}', topic='client-event')
        assert room.local_participant.published_destinations == [['agent_primary']]

        # Recording a live `_LiveKitRoomTransport` captures `agent_kind` and `destination_identities`.
        pinned_cassette = tmp_path / 'pinned_agent.yaml'
        recorder = _LiveKitRecordingTransport(transport, pinned_cassette)
        await recorder.publish_data(b'{"type":"client_tool.result"}', topic='client-event')
        await recorder.save()
        saved = yaml.safe_load(await anyio.Path(pinned_cassette).read_text(encoding='utf-8'))
        assert saved['agent_kind'] == 'PARTICIPANT_KIND_AGENT'
        assert saved['interactions'][-1]['destination_identities'] == ['agent_remote']

        # Observer leaving keeps the call alive; pinned agent leaving emits `agent_hangup` even while observer stays.
        room.remote_participants.pop('client_other')
        room.handlers['participant_disconnected'](observer)
        await anyio.lowlevel.checkpoint()
        assert transport.is_connected is True

        room.remote_participants['client_other'] = observer
        room.remote_participants.pop('agent_primary')
        room.handlers['participant_disconnected'](primary_agent)
        assert await transport.next_event() == _DisconnectEvent(reason='agent_hangup')
    finally:
        await transport.close()


async def test_livekit_transport_rejects_unattributed_and_non_agent_transcriptions(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Empty identities before local participant resolution and non-agent `lk.transcription` imposters are dropped."""
    primary_agent = _FakeParticipant(
        'agent_primary',
        kind=rtc.ParticipantKind.PARTICIPANT_KIND_AGENT,
        attributes={'fish.agent.ready': '1', 'lk.agent.state': 'listening'},
    )

    class _PreJoinRoom(_FakeRoom):
        def __init__(self, *, remote_participants: dict[str, _FakeParticipant]) -> None:
            self._joined = True
            super().__init__(remote_participants=remote_participants)
            self._joined = False

        @property
        def local_participant(self) -> _FakeParticipant:
            if not self._joined:
                raise Exception('cannot access local participant before connecting')
            return self._pre_join_local

        @local_participant.setter
        def local_participant(self, value: _FakeParticipant) -> None:
            self._pre_join_local = value

        async def connect(self, url: str, token: str, options: rtc.RoomOptions | None = None) -> None:
            # While `local_participant` is unavailable (`_resolve_local_identity() == ''`), neither an
            # unattributed stream nor an unpinned remote identity may slip through.
            self.text_handlers['lk.transcription'](
                _FakeReader(['SPOOF_EMPTY'], {'lk.segment_id': 's_empty'}, {'lk.transcription_final': 'true'}),
                '',
            )
            self.text_handlers['lk.transcription'](
                _FakeReader(['EARLY_REMOTE'], {'lk.segment_id': 's_early'}, {'lk.transcription_final': 'true'}),
                'user_1',
            )
            await anyio.lowlevel.checkpoint()
            await anyio.lowlevel.checkpoint()
            self.remote_participants['agent_primary'] = primary_agent
            self._joined = True
            self.connected_args = (url, token, options)

    room = _PreJoinRoom(remote_participants={})
    _patch_livekit_sdk(monkeypatch, room)
    transport = _LiveKitRoomTransport(input_sample_rate=24000, output_sample_rate=24000, publish_audio=False)
    try:
        await transport.connect('wss://lk.test', 'tok', connect_timeout=5.0)
        assert await transport.next_event() == _AgentStateEvent(state='listening')

        # During reconnect, a STANDARD participant reusing the pinned agent identity is rejected on `lk.transcription`.
        room.handlers['reconnecting']()
        assert await transport.next_event() == _ReconnectEvent(phase='reconnecting')
        imposter = _FakeParticipant('agent_primary', kind=rtc.ParticipantKind.PARTICIPANT_KIND_STANDARD)
        room.remote_participants['agent_primary'] = imposter
        room.text_handlers['lk.transcription'](
            _FakeReader(['SPOOF_IMP'], {'lk.segment_id': 's_imp'}, {'lk.transcription_final': 'true'}),
            'agent_primary',
        )
        await anyio.lowlevel.checkpoint()
        await anyio.lowlevel.checkpoint()

        # Restoring the genuine `PARTICIPANT_KIND_AGENT` delivers real transcripts cleanly.
        room.remote_participants['agent_primary'] = primary_agent
        room.handlers['reconnected']()
        assert await transport.next_event() == _ReconnectEvent(phase='reconnected')
        assert await transport.next_event() == _AgentStateEvent(state='listening')
        room.text_handlers['lk.transcription'](
            _FakeReader(['REAL'], {'lk.segment_id': 's_real'}, {'lk.transcription_final': 'true'}),
            'agent_primary',
        )
        ev = await transport.next_event()
        assert isinstance(ev, _TranscriptionEvent) and ev.participant_identity == 'agent_primary' and ev.text == 'REAL'
    finally:
        await transport.close()


@pytest.mark.parametrize(
    ('raw_reason', 'expected'),
    [
        pytest.param(5, 'ROOM_DELETED', id='known_enum_int'),
        pytest.param(9999, '9999', id='unknown_int'),
    ],
)
async def test_livekit_transport_formats_int_disconnect_reasons(
    monkeypatch: pytest.MonkeyPatch, raw_reason: int, expected: str
) -> None:
    """Integer LiveKit `DisconnectReason` values resolve to enum names when known and `str` otherwise."""
    room = _FakeRoom()
    _patch_livekit_sdk(monkeypatch, room)
    transport = _LiveKitRoomTransport(input_sample_rate=24000, output_sample_rate=24000, publish_audio=False)
    await transport.connect('wss://lk.test', 'tok', connect_timeout=5.0)
    room.handlers['disconnected'](raw_reason)
    assert await transport.next_event() == _DisconnectEvent(reason=expected)
    await transport.close()


async def test_livekit_transport_surfaces_unexpected_background_pump_exception(monkeypatch: pytest.MonkeyPatch) -> None:
    """An unexpected non-`StreamError` crash in a spawned pump is retrieved and surfaced as a disconnect event."""
    room = _FakeRoom()
    _patch_livekit_sdk(monkeypatch, room)
    transport = _LiveKitRoomTransport(input_sample_rate=24000, output_sample_rate=24000, publish_audio=False)
    await transport.connect('wss://lk.test', 'tok', connect_timeout=5.0)

    class _CrashingReader:
        info = type('Info', (), {'attributes': {'lk.segment_id': 'seg_crash'}})()

        async def read_all(self) -> str:
            raise ValueError('unexpected stream crash')

    room.text_handlers['lk.transcription'](_CrashingReader(), 'user_1')
    assert await transport.next_event() == _DisconnectEvent(reason='background task error: unexpected stream crash')
    await transport.close()


async def test_livekit_transport_close_drains_on_native_cancel(monkeypatch: pytest.MonkeyPatch) -> None:
    """A native `asyncio.Task.cancel()` during `stream.aclose()` still drains owned tasks and disconnects the room."""
    aclose_started = anyio.Event()
    release_aclose = anyio.Event()
    pump_started = anyio.Event()

    class _BlockingCloseStream:
        def __aiter__(self) -> _BlockingCloseStream:
            return self

        async def __anext__(self) -> _FakeFrameEvent:
            pump_started.set()
            await anyio.Event().wait()
            raise StopAsyncIteration  # pragma: no cover

        async def aclose(self) -> None:
            aclose_started.set()
            await release_aclose.wait()

    room = _FakeRoom()
    _patch_livekit_sdk(monkeypatch, room)
    stream = _BlockingCloseStream()

    def _from_track(**_kw: Any) -> _BlockingCloseStream:
        return stream

    monkeypatch.setattr(rt_fish.rtc.AudioStream, 'from_track', staticmethod(_from_track))

    with no_leaked_tasks():
        transport = _LiveKitRoomTransport(input_sample_rate=24000, output_sample_rate=24000, publish_audio=False)
        await transport.connect('wss://lk.test', 'tok', connect_timeout=5.0)
        room.handlers['track_subscribed'](
            _FakeTrack(rt_fish.rtc.TrackKind.KIND_AUDIO, sid='tr_native'),
            None,
            room.remote_participants['agent_1'],
        )
        with anyio.fail_after(READINESS_WAIT_TIMEOUT):
            await pump_started.wait()
        (owned_task,) = tuple(transport._tasks)  # pyright: ignore[reportPrivateUsage]

        close_caller = asyncio.create_task(transport.close())
        with anyio.fail_after(READINESS_WAIT_TIMEOUT):
            await aclose_started.wait()

        # Native asyncio cancellation arrives while `stream.aclose()` is suspended.
        close_caller.cancel()
        release_aclose.set()
        with anyio.fail_after(READINESS_WAIT_TIMEOUT), pytest.raises(asyncio.CancelledError):
            await close_caller

        assert owned_task.done()
        assert room.disconnected is True
        assert transport._close_task is not None  # pyright: ignore[reportPrivateUsage]
        assert transport._close_task.done()  # pyright: ignore[reportPrivateUsage]
        # Subsequent idempotent `close()` returns cleanly.
        await transport.close()

    # Outer `anyio.CancelScope` cancel retrieves `_close_task.exception()` inside the shield so an
    # unexpected teardown failure does not go unretrieved, while uncancelled `close()` raises it.
    class _UnexpectedDisconnectErrorRoom(_FakeRoom):
        async def disconnect(self) -> None:
            await anyio.lowlevel.checkpoint()
            raise ValueError('unexpected teardown failure')

    _patch_livekit_sdk(monkeypatch, _UnexpectedDisconnectErrorRoom())
    t_outer_err = _LiveKitRoomTransport(input_sample_rate=24000, output_sample_rate=24000, publish_audio=False)
    await t_outer_err.connect('wss://lk.test', 'tok', connect_timeout=5.0)
    with anyio.CancelScope() as scope:
        scope.cancel()
        await t_outer_err.close()
    assert scope.cancelled_caught is True
    assert t_outer_err._close_task is not None  # pyright: ignore[reportPrivateUsage]
    assert t_outer_err._close_task.done()  # pyright: ignore[reportPrivateUsage]
    with pytest.raises(ValueError, match='unexpected teardown failure'):
        await t_outer_err.close()

    # External cancellation of `_close_task` itself skips `.exception()` and leaves `close()` settled.
    disconnect_started = anyio.Event()

    class _BlockingDisconnectRoom(_FakeRoom):
        async def disconnect(self) -> None:
            disconnect_started.set()
            await anyio.Event().wait()

    _patch_livekit_sdk(monkeypatch, _BlockingDisconnectRoom())
    t_cancelled_close = _LiveKitRoomTransport(input_sample_rate=24000, output_sample_rate=24000, publish_audio=False)
    await t_cancelled_close.connect('wss://lk.test', 'tok', connect_timeout=5.0)
    close_waiter = asyncio.create_task(t_cancelled_close.close())
    with anyio.fail_after(READINESS_WAIT_TIMEOUT):
        await disconnect_started.wait()
    assert t_cancelled_close._close_task is not None  # pyright: ignore[reportPrivateUsage]
    t_cancelled_close._close_task.cancel()  # pyright: ignore[reportPrivateUsage]
    with anyio.fail_after(READINESS_WAIT_TIMEOUT):
        await close_waiter
    assert t_cancelled_close._close_task.cancelled()  # pyright: ignore[reportPrivateUsage]


async def test_fixed_opener_stays_single_response() -> None:
    """A fixed opener closing `lk.transcription` during `'listening'` stays one response with audio."""
    t_open = FakeLiveKitTransport()
    conn_open = FishAudioAgentsRealtimeConnection(t_open, session_id='sess_opener')
    t_open.push(_AgentStateEvent(state='listening'))
    t_open.push(
        _TranscriptionEvent(
            participant_identity='agent_1',
            segment_id='seg_opener',
            text='Welcome! How can I help?',
            is_final=False,
            is_delta=True,
            stream_started=True,
        )
    )
    t_open.push(
        _TranscriptionEvent(
            participant_identity='agent_1',
            segment_id='seg_opener',
            text='Welcome! How can I help?',
            is_final=True,
            is_delta=False,
            stream_closed=True,
        )
    )
    t_open.push(_AgentStateEvent(state='speaking'))
    t_open.push(_AudioChunkEvent(data=PCM_CHUNK))
    t_open.push(_AgentStateEvent(state='listening'))
    t_open.push_agent_event({'type': 'session.ended', 'reason': 'user_hangup'})

    flat_open = [ev for frame in [f async for f in conn_open.frames()] for ev in frame]
    assert len([ev for ev in flat_open if isinstance(ev, rt_fish.ResponseDone)]) == 1
    assert any(isinstance(ev, rt_fish.OutputTranscript) and ev.text == 'Welcome! How can I help?' for ev in flat_open)
    assert any(isinstance(ev, rt_fish.AudioDelta) for ev in flat_open)


async def test_unspoken_reply_finalizes_on_grace(monkeypatch: pytest.MonkeyPatch) -> None:
    """An audio-mode reply whose transcript closes during `'listening'` and never enters `'speaking'` finalizes after grace."""
    monkeypatch.setattr(rt_fish, '_UNSPOKEN_REPLY_GRACE', 0.0)
    t_silent = FakeLiveKitTransport()
    conn_silent = FishAudioAgentsRealtimeConnection(t_silent, session_id='sess_silent')
    t_silent.push(_AgentStateEvent(state='listening'))
    t_silent.push(
        _TranscriptionEvent(
            participant_identity='agent_1',
            segment_id='seg_silent',
            text='Silent reply',
            is_final=True,
            is_delta=False,
            stream_started=True,
            stream_closed=True,
        )
    )
    silent_events: RealtimeFrame = []
    async for frame in conn_silent.frames():
        silent_events.extend(frame)
        if any(isinstance(ev, rt_fish.ResponseDone) for ev in frame):
            t_silent.push_agent_event({'type': 'session.ended', 'reason': 'user_hangup'})
    assert len([ev for ev in silent_events if isinstance(ev, rt_fish.ResponseDone)]) == 1


async def test_abandoned_segment_late_close_does_not_duplicate_text(monkeypatch: pytest.MonkeyPatch) -> None:
    """Late events from a transcript segment abandoned on tail timeout are ignored instead of re-emitting text."""
    monkeypatch.setattr(rt_fish, '_TRANSCRIPT_TAIL_GRACE', 0.0)
    t = FakeLiveKitTransport()
    conn = FishAudioAgentsRealtimeConnection(t, session_id='sess_abandoned')
    t.push(_AgentStateEvent(state='speaking'))
    t.push(
        _TranscriptionEvent(
            participant_identity='agent_1',
            segment_id='seg_late',
            text='Hello world',
            is_final=False,
            is_delta=True,
            stream_started=True,
        )
    )
    t.push(_AgentStateEvent(state='listening'))

    all_events: RealtimeFrame = []
    sent_late = False
    async for frame in conn.frames():
        all_events.extend(frame)
        if not sent_late and any(isinstance(ev, rt_fish.ResponseDone) for ev in frame):
            sent_late = True
            t.push(
                _TranscriptionEvent(
                    participant_identity='agent_1',
                    segment_id='seg_late',
                    text=' straggler',
                    is_final=False,
                    is_delta=True,
                )
            )
            t.push(
                _TranscriptionEvent(
                    participant_identity='agent_1',
                    segment_id='seg_late',
                    text='Hello world',
                    is_final=True,
                    is_delta=False,
                    stream_closed=True,
                )
            )
            t.push_agent_event({'type': 'session.ended', 'reason': 'user_hangup'})

    assert len([ev for ev in all_events if isinstance(ev, rt_fish.ResponseDone)]) == 1
    assert [ev.text for ev in all_events if isinstance(ev, rt_fish.OutputTranscript)] == ['Hello world']


async def test_deeply_nested_tool_params_emit_recoverable_error() -> None:
    """300-deep nested `client_tool.call` params emit a recoverable session error instead of crashing `frames()`."""
    nested: dict[str, Any] = {}
    cursor = nested
    for _ in range(300):
        nxt: dict[str, Any] = {}
        cursor['a'] = nxt
        cursor = nxt

    t = FakeLiveKitTransport()
    conn = FishAudioAgentsRealtimeConnection(t, session_id='sess_nested')
    t.push_agent_event(
        {'type': 'client_tool.call', 'callId': 'c_deep', 'toolName': 'deep', 'params': nested, 'expectsResponse': True}
    )
    t.push_agent_event({'type': 'session.ended', 'reason': 'user_hangup'})
    flat = [ev for frame in [f async for f in conn.frames()] for ev in frame]
    assert any(
        isinstance(ev, RealtimeSessionErrorEvent) and ev.recoverable and 'Failed to parse' in ev.message for ev in flat
    )
    assert not any(isinstance(ev, rt_fish.ToolCall) for ev in flat)


async def test_oversized_tool_result_raises_and_keeps_history_in_sync() -> None:
    """Oversized tool results raise `UserError` so session history matches the failed wire result."""
    t_big = FakeLiveKitTransport()
    conn_big = FishAudioAgentsRealtimeConnection(t_big, session_id='sess_big')
    with pytest.raises(UserError, match='data-channel size limit'):
        await conn_big.send(ToolResult(tool_call_id='c_big', output='x' * (65 * 1024)))
    assert t_big.published_data == []

    rest = FakeFishRest()
    transport = FakeLiveKitTransport()
    agent: Agent[None, str] = Agent()

    @agent.tool_plain
    def big_tool() -> str:
        """Return a payload above the 60 KB cap."""
        return 'x' * (65 * 1024)

    model = _make_model(rest, transport, settings={'fishaudio_agents_tool_sync': 'off'})
    async with agent.realtime(model).session() as session:
        transport.push_agent_event(
            {
                'type': 'client_tool.call',
                'callId': 'c_sess_big',
                'toolName': 'big_tool',
                'params': {},
                'expectsResponse': True,
            }
        )
        with pytest.raises(UserError, match='data-channel size limit'):
            async for _ in session:
                pass

    tool_frames = [
        payload
        for topic, payload in transport.published_data
        if topic == 'client-event' and payload.get('type') == 'client_tool.result'
    ]
    assert tool_frames == [
        {
            'type': 'client_tool.result',
            'callId': 'c_sess_big',
            'result': {'error': 'The tool raised an unhandled error.'},
            'isError': True,
        }
    ]
    messages = session.all_messages()
    assert len(messages) == 2
    assert isinstance(messages[0], ModelResponse)
    assert [part.tool_call_id for part in messages[0].parts if isinstance(part, ToolCallPart)] == ['c_sess_big']
    assert isinstance(messages[1], ModelRequest)
    assert len(messages[1].parts) == 1
    returned = messages[1].parts[0]
    assert isinstance(returned, ToolReturnPart)
    assert returned.tool_name == 'big_tool'
    assert returned.tool_call_id == 'c_sess_big'
    assert returned.outcome == 'failed'
    assert returned.content == 'The tool raised an unhandled error.'


def test_mapping_proxy_overrides_scrub_llm_fallback() -> None:
    """Non-`dict` `Mapping` values in `fishaudio_agents_overrides` still scrub `llm.fallback` from OTel spans."""
    rest = FakeFishRest()
    model = FishAudioAgentsRealtimeModel(
        AGENT_ID,
        provider=FishAudioProvider(api_key='fish_test_key', http_client=rest.make_client()),
    )
    overrides = MappingProxyType({'llm': MappingProxyType({'fallback': {'api_key': 'secret'}, 'temperature': 0.2})})
    recorded = model._recorded_model_settings(  # pyright: ignore[reportPrivateUsage]
        {'fishaudio_agents_overrides': overrides}  # type: ignore[typeddict-item]
    )
    assert recorded.get('fishaudio_agents_overrides') == {'llm': {'temperature': 0.2}}


@pytest.mark.parametrize(
    ('session_override', 'expected_match'),
    [
        ({'transport': 'sip'}, "Unsupported Fish Audio Agents session transport 'sip'"),
        ({'livekit_url': None}, 'missing `livekit_url` or `token`'),
        ({'livekit_url': 'ws://insecure.example'}, 'non-TLS `livekit_url`'),
    ],
)
async def test_create_session_validation_errors_end_created_session(
    session_override: dict[str, Any], expected_match: str
) -> None:
    """When our own validation rejects a created session response, we still `/end` the session on Fish Audio."""
    base_session: dict[str, Any] = {
        'session_id': 'sess_rejected_1',
        'expires_at': '2026-12-06T23:00:00Z',
        'max_duration_seconds': 1800,
        'transport': 'livekit',
        'livekit_url': 'wss://livekit.example',
        'token': 'jwt_1',
    }
    base_session.update(session_override)
    rest = FakeFishRest(session_response=base_session)
    model = FishAudioAgentsRealtimeModel(
        AGENT_ID,
        provider=FishAudioProvider(api_key='fish_test_key', http_client=rest.make_client()),
        settings=FishAudioAgentsRealtimeModelSettings(fishaudio_agents_tool_sync='off'),
    )
    with pytest.raises(RealtimeError, match=expected_match):
        async with Agent().realtime(model).session():
            pass  # pragma: no cover
    assert ('POST', '/v1/agent/sessions/sess_rejected_1/end') in [(m, p) for m, p, *_ in rest.requests]


async def test_dynamic_instruction_change_mid_session_warns_once_and_keeps_call_alive() -> None:
    """Mid-session dynamic instruction changes warn once and keep the Fish Audio call alive, while `respond=False` still raises."""
    counter = 0
    agent = Agent()

    @agent.instructions(name='clock')
    def _dynamic_clock() -> str:
        return f'Step {counter}'

    rest = FakeFishRest(overrides_allowed=['system_prompt'])
    transport = FakeLiveKitTransport()
    model = _make_model(rest, transport, settings={'fishaudio_agents_tool_sync': 'off'})

    with pytest.warns(UserWarning, match='cannot accept mid-session context updates') as recorded_warnings:
        async with agent.realtime(model).session() as session:
            # First reply finishes while `counter` changes from 0 -> 1; the next send awaits the
            # background instruction refresh, which warns once and skips instead of failing the call.
            counter = 1
            transport.push(_AgentStateEvent('speaking'))
            transport.push(_TranscriptionEvent('agent_1', 'seg-1', 'First.', True, False, True, True))
            transport.push(_AgentStateEvent('listening'))
            await session.wait_for_reply()
            await session.send('next')

            # Second reply finishes while `counter` changes from 1 -> 2 (must not warn a second time).
            counter = 2
            transport.push(_AgentStateEvent('speaking'))
            transport.push(_TranscriptionEvent('agent_1', 'seg-2', 'Second.', True, False, True, True))
            transport.push(_AgentStateEvent('listening'))
            await session.wait_for_reply()
            await session.send('third')

            # Explicit `respond=False` from caller and `send([...], respond=True)` both raise `UserError`.
            with pytest.raises(UserError, match='does not support non-responding context'):
                await session.send('silent note', respond=False)
            with pytest.raises(
                UserError, match=r'does not support non-responding context.*`send\(\[\.\.\.\], respond=True\)`'
            ):
                await session.send(['first', 'second'], respond=True)

            transport.push_agent_event({'type': 'session.ended', 'reason': 'user_hangup'})
            _ = [ev async for ev in session]

            # History must not claim undelivered instruction changes were sent to Fish Audio.
            assert not any(
                part.part_kind == 'instruction-delta'
                for msg in session.all_messages()
                if msg.kind == 'request'
                for part in msg.parts
            )

    assert len(recorded_warnings) == 1


async def test_reconnect_cancels_running_client_tools_and_clears_fire_and_forget_ids(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Reconnect cancels running tools as interrupted (no `client_tool.result`) and clears fire-and-forget ids,
    while normal turn boundaries keep active fire-and-forget tracking intact and unanswered calls discard their ids.
    """
    monkeypatch.setattr(rt_fish, '_TOOL_CALL_BATCH_WINDOW', 0.01)
    rest = FakeFishRest()

    # 1. Slow fire-and-forget call finishes across a normal turn boundary without emitting `client_tool.result`.
    slow_release = anyio.Event()
    slow_started = anyio.Event()
    tool_result_seen = anyio.Event()
    agent_slow = Agent()

    @agent_slow.tool_plain
    async def slow_log() -> str:
        """Slow fire and forget."""
        slow_started.set()
        await slow_release.wait()
        return 'logged-later'

    t_slow = FakeLiveKitTransport()
    m_slow = _make_model(rest, t_slow, settings={'fishaudio_agents_tool_sync': 'off'})
    done_seen = anyio.Event()
    async with agent_slow.realtime(m_slow).session() as session_slow:
        conn_slow = session_slow._connection  # pyright: ignore[reportPrivateUsage]
        assert isinstance(conn_slow, FishAudioAgentsRealtimeConnection)
        t_slow.push_agent_event(
            {
                'type': 'client_tool.call',
                'callId': 'c_ff_slow',
                'toolName': 'slow_log',
                'params': {},
                'expectsResponse': False,
            }
        )

        async def _drive_slow() -> None:
            await slow_started.wait()
            # Close the tool-calling turn with a spoken turn while `slow_log` is still running.
            t_slow.push(_AgentStateEvent('speaking'))
            t_slow.push(_TranscriptionEvent('agent_1', 'seg-s', 'Done.', True, False, True, True))
            t_slow.push(_AgentStateEvent('listening'))
            await done_seen.wait()
            slow_release.set()
            await tool_result_seen.wait()
            t_slow.push_agent_event({'type': 'session.ended', 'reason': 'user_hangup'})

        async with anyio.create_task_group() as tg:
            tg.start_soon(_drive_slow)
            async for ev in session_slow:
                if isinstance(ev, PartStartEvent) and isinstance(ev.part, SpeechPart):
                    done_seen.set()
                elif isinstance(ev, FunctionToolResultEvent):
                    tool_result_seen.set()
        assert conn_slow._fire_and_forget_tool_call_ids == set()  # pyright: ignore[reportPrivateUsage]

    assert not any(ev.get('type') == 'client_tool.result' for _, ev in t_slow.published_data)

    # 2. LiveKit reconnect cancels running client tools (normal and fire-and-forget) and clears fire-and-forget tracking.
    tool_started = anyio.Event()
    ff_started = anyio.Event()
    tool_cancelled = False
    never = anyio.Event()
    agent_reconn = Agent()

    @agent_reconn.tool_plain
    async def lookup_slow() -> str:
        """Wait until cancelled by reconnect."""
        nonlocal tool_cancelled
        tool_started.set()
        try:
            await never.wait()
        except asyncio.CancelledError:
            tool_cancelled = True
            raise
        raise AssertionError('unreachable')  # pragma: no cover

    @agent_reconn.tool_plain
    async def ff_slow() -> str:
        """Fire and forget wait until reconnect."""
        ff_started.set()
        await never.wait()
        raise AssertionError('unreachable')  # pragma: no cover

    t_reconn = FakeLiveKitTransport()
    m_reconn = _make_model(rest, t_reconn, settings={'fishaudio_agents_tool_sync': 'off'})
    async with agent_reconn.realtime(m_reconn).session() as session_reconn:
        conn = session_reconn._connection  # pyright: ignore[reportPrivateUsage]
        assert isinstance(conn, FishAudioAgentsRealtimeConnection)
        t_reconn.push_agent_event(
            {
                'type': 'client_tool.call',
                'callId': 'c_normal_run',
                'toolName': 'lookup_slow',
                'params': {},
                'expectsResponse': True,
            }
        )
        t_reconn.push_agent_event(
            {
                'type': 'client_tool.call',
                'callId': 'c_ff_run',
                'toolName': 'ff_slow',
                'params': {},
                'expectsResponse': False,
            }
        )

        async def _trigger_reconnect() -> None:
            await tool_started.wait()
            await ff_started.wait()
            assert 'c_ff_run' in conn._fire_and_forget_tool_call_ids  # pyright: ignore[reportPrivateUsage]
            t_reconn.push(_ReconnectEvent(phase='reconnecting'))
            t_reconn.push(_ReconnectEvent(phase='reconnected'))
            t_reconn.push_agent_event({'type': 'session.ended', 'reason': 'user_hangup'})

        events: list[RealtimeEvent] = []
        async with anyio.create_task_group() as tg:
            tg.start_soon(_trigger_reconnect)
            events = [ev async for ev in session_reconn]
        assert conn._fire_and_forget_tool_call_ids == set()  # pyright: ignore[reportPrivateUsage]

    assert tool_cancelled is True
    assert any(isinstance(ev, RealtimeSessionReconnectEvent) and not ev.state_restored for ev in events)
    assert not any(ev.get('type') == 'client_tool.result' for _, ev in t_reconn.published_data)
    interrupted_returns = [
        part
        for msg in session_reconn.all_messages()
        for part in msg.parts
        if isinstance(part, ToolReturnPart) and part.outcome == 'interrupted'
    ]
    assert {part.tool_call_id for part in interrupted_returns} == {'c_normal_run', 'c_ff_run'}


def _tagged(ref: str) -> dict[str, object]:
    return {'oneOf': [{'$ref': ref}], 'discriminator': {'propertyName': 'kind', 'mapping': {'x': ref}}}


def _stored_tagged(ref: str) -> dict[str, object]:
    """What `_tagged` is stored as: the definition inlined, and the `mapping` still naming it."""
    return {**_LEAF_DEF, 'discriminator': {'propertyName': 'kind', 'mapping': {'x': ref}}}


_LEAF_DEF: dict[str, object] = {'type': 'object', 'properties': {'kind': {'type': 'string'}}}


def _node_def(ref: str) -> dict[str, object]:
    return {'type': 'object', 'properties': {'p0': {'$ref': ref}}}


_ChoiceDict = StructuredDict(
    {'type': 'object', 'properties': {'u': _tagged('#/$defs/Cat')}, '$defs': {'Cat': _LEAF_DEF}}
)


def _adopt_choice(choice: _ChoiceDict) -> None:  # pyright: ignore[reportInvalidTypeForm, reportUnknownParameterType]
    """Adopt a pet."""


def _tool_from_schema(schema: dict[str, object]) -> Tool[object]:
    return Tool.from_schema(
        _adopt_choice,  # pyright: ignore[reportUnknownArgumentType]
        name='adopt',
        description='Adopt a pet.',
        json_schema=schema,
    )


@pytest.mark.parametrize(
    'tool,stored',
    [
        pytest.param(
            _tool_from_schema(
                {'type': 'object', 'properties': {'u': _tagged('#/$defs/Cat')}, '$defs': {'Cat': _LEAF_DEF}}
            ),
            {'type': 'object', 'properties': {'u': _stored_tagged('#/$defs/Cat')}},
            id='inlined',
        ),
        pytest.param(
            _tool_from_schema(
                {
                    'title': 'Model',
                    'type': 'object',
                    'properties': {'u': _tagged('#/$defs/Model'), 'n': {'$ref': '#/$defs/Node'}},
                    '$defs': {'Model': _LEAF_DEF, 'Node': _node_def('#/$defs/Node')},
                }
            ),
            {
                '$defs': {
                    'Node': _node_def('#/$defs/Node'),
                    'Model': {
                        'title': 'Model',
                        'type': 'object',
                        'properties': {'u': _stored_tagged('#/$defs/Model'), 'n': _node_def('#/$defs/Node')},
                    },
                },
                '$ref': '#/$defs/Model',
                'type': 'object',
                'properties': {},
            },
            id='entry-named-as-the-recursive-root',
        ),
        pytest.param(
            _tool_from_schema(
                {
                    'type': 'object',
                    'properties': {'u': _tagged('#/$defs/X%20Y'), 'n': {'$ref': '#/$defs/X Y'}},
                    '$defs': {'X%20Y': _LEAF_DEF, 'X Y': _node_def('#/$defs/X Y')},
                }
            ),
            {
                '$defs': {
                    'X Y': _node_def('#/$defs/X Y'),
                    'root': {
                        'type': 'object',
                        'properties': {'u': _stored_tagged('#/$defs/X%20Y'), 'n': _node_def('#/$defs/X Y')},
                    },
                },
                '$ref': '#/$defs/root',
                'type': 'object',
                'properties': {},
            },
            id='percent-encoded-beside-a-kept-name',
        ),
        pytest.param(
            Tool(_adopt_choice, name='adopt'),  # pyright: ignore[reportUnknownArgumentType]
            {'type': 'object', 'properties': {'u': _stored_tagged('#/$defs/Cat')}},
            id='structured-dict-parameter',
        ),
    ],
)
async def test_tool_sync_error_mode_passes_on_a_tool_stored_with_discriminator_mapping(
    tool: Tool[object], stored: dict[str, object]
) -> None:
    """A tool stored with its `discriminator.mapping`, dead entries included, matches the unchanged local tool."""
    stored_tool = {
        'tool_id': 't1',
        'name': 'adopt',
        'description': 'Adopt a pet.',
        'tool_type': 'client',
        'parameters': stored,
        'expects_response': True,
    }
    rest = FakeFishRest(live_tool_ids=['t1'], tools={'t1': stored_tool})
    transport = FakeLiveKitTransport()
    async with Agent(tools=[tool]).realtime(_make_model(rest, transport)).session() as session:
        transport.push_agent_event({'type': 'session.ended', 'reason': 'user_hangup'})
        _ = [e async for e in session]
