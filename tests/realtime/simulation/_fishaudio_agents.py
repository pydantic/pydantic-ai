"""The simulated Fish Audio Agents server, and the simulation over it.

Fish Audio Agents runs a hosted voice agent over LiveKit WebRTC (`POST /v1/agent/sessions` returns
`transport: "livekit"` + URL + participant JWT). Its wire protocol uses:
- reliable data channel `client-event` (`user.message`, `user.interrupt`, `user.hangup`, `client_tool.result`);
- reliable data channel `agent-event` (`client_tool.call`, `tool.started`/`completed`/`failed`, `error`, `session.ended`);
- `lk.transcription` text streams (user interims cumulative, agent streaming incremental + final);
- sticky `lk.agent.state` participant attribute (`listening`, `thinking`, `speaking`, `idle`);
- PCM audio tracks.
"""

from __future__ import annotations as _annotations

import asyncio
import json
from collections.abc import AsyncGenerator, AsyncIterator, Generator
from contextlib import asynccontextmanager, contextmanager
from dataclasses import dataclass, field
from typing import Any

import httpx2
from hypothesis import strategies as st
from hypothesis.stateful import precondition, rule

from pydantic_ai.providers.fishaudio import FishAudioProvider
from pydantic_ai.realtime import RealtimeModel, fishaudio_agents as rt_fish
from pydantic_ai.realtime.fishaudio_agents import (
    FishAudioAgentsRealtimeConnection,
    FishAudioAgentsRealtimeModel,
    FishAudioAgentsRealtimeModelSettings,
    _AgentStateEvent,  # pyright: ignore[reportPrivateUsage]
    _AudioChunkEvent,  # pyright: ignore[reportPrivateUsage]
    _DataEvent,  # pyright: ignore[reportPrivateUsage]
    _DisconnectEvent,  # pyright: ignore[reportPrivateUsage]
    _LiveKitTransport,  # pyright: ignore[reportPrivateUsage]
    _LiveKitTransportError,  # pyright: ignore[reportPrivateUsage]
    _TranscriptionEvent,  # pyright: ignore[reportPrivateUsage]
    _TransportEvent,  # pyright: ignore[reportPrivateUsage]
)
from pydantic_ai.realtime.lifecycle import RealtimeFrame, StaleEvent
from pydantic_ai.realtime.settings import RealtimeModelSettings

from ._machine import TICKS, SessionMachine
from ._simulation import SessionOptions, Simulation, step
from ._truth import GroundTruth, ToolCallTruth, TruthResponse

AGENT_ID = 'agent_fish_simulated'
SPEECH_PCM = b'\x00\x10' * 2400  # 100 ms of 24 kHz mono PCM16


@dataclass
class FishAudioAgentsOptions:
    """How the simulated Fish Audio agent behaves."""

    text_only: bool = False


def _rest(request: httpx2.Request) -> httpx2.Response:
    if request.method == 'GET' and request.url.path == f'/v1/agent/agents/{AGENT_ID}':
        return httpx2.Response(
            200,
            json={
                'agent_id': AGENT_ID,
                'workspace_id': 'ws_sim',
                'name': 'Simulated Fish Agent',
                'status': 'active',
                'publication_state': 'live',
                'overrides_allowed': ['system_prompt'],
            },
        )
    if request.method == 'POST' and request.url.path == '/v1/agent/sessions':
        return httpx2.Response(
            201,
            json={
                'session_id': 'sess_fish_sim',
                'expires_at': '2026-12-06T23:00:00Z',
                'max_duration_seconds': 1800,
                'transport': 'livekit',
                'livekit_url': 'wss://livekit.fish.sim',
                'token': 'jwt_sim',
            },
        )
    if request.method == 'POST' and request.url.path == '/v1/agent/sessions/sess_fish_sim/end':  # pragma: lax no cover
        return httpx2.Response(204)
    raise AssertionError(f'Unexpected REST request: {request.method} {request.url}')  # pragma: no cover


@dataclass
class _TaggedEvent:
    event: _TransportEvent
    tags: dict[str, Any] = field(default_factory=dict[str, Any])


class _SimLiveKitTransport:
    """Deterministic in-memory `_LiveKitTransport` paired with `FishAudioAgentsServer`."""

    def __init__(self, server: FishAudioAgentsServer) -> None:
        self._server = server
        self.local_identity = 'user_sim'
        self.alive = True
        self.reconnecting = False
        self._in_flight: list[_TaggedEvent] = []
        self._ready: asyncio.Queue[_TaggedEvent] = asyncio.Queue()

    @property
    def is_connected(self) -> bool:
        return self.alive

    @property
    def is_reconnecting(self) -> bool:
        return self.reconnecting

    def emit(self, event: _TransportEvent, *, tags: dict[str, Any] | None = None, immediately: bool = False) -> None:
        tagged = _TaggedEvent(event=event, tags=tags or {})
        if immediately:
            self._ready.put_nowait(tagged)
        else:
            self._in_flight.append(tagged)

    def in_flight(self) -> bool:
        return bool(self._in_flight)

    def deliver(self, count: int | None = None) -> None:
        end = len(self._in_flight) if count is None else count
        batch, self._in_flight = self._in_flight[:end], self._in_flight[end:]
        for item in batch:
            self._ready.put_nowait(item)

    async def publish_data(self, payload: bytes, *, topic: str) -> None:
        if not self.alive:  # pragma: lax no cover
            raise _LiveKitTransportError('transport disconnected')
        self._server.on_client_data(topic, json.loads(payload.decode('utf-8')))

    async def send_audio(self, pcm: bytes) -> None:
        if not self.alive:  # pragma: lax no cover
            raise _LiveKitTransportError('transport disconnected')

    async def next_event(self) -> _TransportEvent:
        tagged = await self._ready.get()
        self._server._pending_tags.append(tagged.tags)  # pyright: ignore[reportPrivateUsage]
        return tagged.event

    async def close(self) -> None:
        self.alive = False


class FishAudioAgentsServer:
    """The simulated Fish Audio Agents LiveKit service."""

    def __init__(self, options: FishAudioAgentsOptions) -> None:
        self.options = options
        self.truth = GroundTruth()
        self.transport: _SimLiveKitTransport | None = None
        self.speaking: TruthResponse | None = None
        self.calling: TruthResponse | None = None
        self.triggers: list[str] = []
        self.pending_calls: dict[str, TruthResponse] = {}
        self.answered_calls: list[str] = []
        self._next_segment = 1
        self._open_segment: str | None = None
        self._pending_tags: list[dict[str, Any]] = []

    def on_connect(self, transport: _SimLiveKitTransport) -> None:
        self.transport = transport
        self.truth.connections += 1

    def on_disconnect(self) -> None:
        assert self.transport is not None
        self.transport.alive = False
        self.truth.connection_losses.append(self.truth.tick())
        self.speaking = None
        self._open_segment = None
        if (called := self.calling) is not None:  # pragma: lax no cover
            self.calling = None
            called.terminal_read = self.truth.tick()
        for response in self.truth.responses.values():
            if response.terminal_read is None:
                self.truth.lose(response)
        self.transport.emit(_DisconnectEvent(reason='SIGNAL_CLOSE'), immediately=True)

    def _emit(self, event: _TransportEvent, *, tags: dict[str, Any] | None = None, immediately: bool = False) -> None:
        assert self.transport is not None
        merged = dict(tags or {})
        is_client_call = isinstance(event, _DataEvent) and b'"client_tool.call"' in event.payload
        if (called := self.calling) is not None and not is_client_call:
            self.calling = None
            merged['called'] = called.key
        self.transport.emit(event, tags=merged, immediately=immediately)

    def on_client_data(self, topic: str, frame: dict[str, Any]) -> None:
        assert topic == 'client-event'
        kind = frame.get('type')
        if kind == 'user.message':
            text = frame['text']
            self.truth.add_input(text, 'text', solicits=True)
            self.triggers.append(text)
        elif kind == 'user.interrupt':
            if (response := self.speaking) is not None:
                self._finish_response(response, interrupted=True)
        elif kind == 'client_tool.result':
            call_id = frame['callId']
            self.truth.tool_calls[call_id].output_received = True
            self.truth.add_input(call_id, 'tool_output')
            caller = self.pending_calls.pop(call_id)
            self.answered_calls.append(call_id)
            if not any(response is caller for response in self.pending_calls.values()):
                self.triggers.extend(self.answered_calls)
                self.answered_calls = []

    def on_event_handled(self) -> None:
        tags = self._pending_tags.pop(0) if self._pending_tags else {}
        now = self.truth.tick()
        response = self.truth.responses.get(tags.get('response', ''))
        if response is not None:
            if response.started_read is None:
                response.started_read = now
            if tags.get('content') and response.content_read is None:
                response.content_read = now
            if tags.get('terminal') and response.terminal_read is None:
                response.terminal_read = now
        if (called := self.truth.responses.get(tags.get('called', ''))) is not None and called.terminal_read is None:
            called.terminal_read = now
        for call_id in tags.get('calls', ()):
            self.truth.tool_calls[call_id].read = True
        if (transcript := tags.get('transcript')) is not None:
            self.truth.transcripts_read.setdefault(transcript, now)
            input_ = self.truth.input(transcript)
            assert input_ is not None
            input_.transcript_read = input_.transcript_read or now

    def _reply(self) -> TruthResponse:
        if self.speaking is None:
            triggers, self.triggers = self.triggers, []
            self.speaking = self.truth.new_response(trigger='auto', answers=triggers)
            self._open_segment = f'seg_{self._next_segment}'
            self._next_segment += 1
            if not self.options.text_only:
                self._emit(_AgentStateEvent(state='speaking'))
            else:
                self._emit(_AgentStateEvent(state='thinking'))
        return self.speaking

    def speak(self, chunks: int = 1) -> None:
        response = self._reply()
        word = f'r{response.number}w{len(response.words) + 1}'
        first_word = not response.words
        response.words.append(word)
        self.truth.word_seq[word] = self.truth.tick()
        if not self.options.text_only:
            for _ in range(chunks):
                response.audio_bytes += len(SPEECH_PCM)
                self._emit(
                    _AudioChunkEvent(data=SPEECH_PCM),
                    tags={'response': response.key, 'content': True},
                )
        delta_text = word if first_word else f' {word}'
        self._emit(
            _TranscriptionEvent(
                participant_identity='agent_sim',
                segment_id=self._open_segment,
                text=delta_text,
                is_final=False,
                is_delta=True,
                stream_started=first_word,
            ),
            tags={'response': response.key, 'content': True},
        )

    def _finish_response(self, response: TruthResponse, *, interrupted: bool) -> None:
        self.speaking = None
        seg_id, self._open_segment = self._open_segment, None
        response.status = 'cancelled' if interrupted else 'completed'
        response.seq_end = self.truth.tick()
        self._emit(
            _TranscriptionEvent(
                participant_identity='agent_sim',
                segment_id=seg_id,
                text=' '.join(response.words),
                is_final=True,
                is_delta=False,
                stream_closed=True,
            ),
            tags={'response': response.key, 'content': True, **({'terminal': True} if self.options.text_only else {})},
        )
        if not self.options.text_only:
            self._emit(
                _AgentStateEvent(state='listening'),
                tags={'response': response.key, 'terminal': True},
            )
        else:
            self._emit(_AgentStateEvent(state='idle'))

    def finish(self) -> None:
        response = self.speaking
        assert response is not None and response.words
        self._finish_response(response, interrupted=False)

    def call_tool(self, count: int = 1) -> list[str]:
        assert self.speaking is None
        triggers, self.triggers = self.triggers, []
        response = self.truth.new_response(trigger='auto', answers=triggers)
        ids: list[str] = []
        for _ in range(count):
            call_id = self.truth.new_call_id()
            ids.append(call_id)
            self.truth.tool_calls[call_id] = ToolCallTruth(
                call_id=call_id, response=response.key, name='lookup', seq=self.truth.tick()
            )
            response.tool_calls.append(call_id)
            self.pending_calls[call_id] = response
            payload: dict[str, Any] = {
                'type': 'client_tool.call',
                'callId': call_id,
                'toolName': 'lookup',
                'params': {},
                'expectsResponse': True,
            }
            self._emit(
                _DataEvent(topic='agent-event', payload=json.dumps(payload).encode('utf-8')),
                tags={'response': response.key, 'content': True, 'calls': [call_id]},
            )
        response.status = 'completed'
        response.seq_end = self.truth.tick()
        self.calling = response
        return ids

    def user_says(self) -> str:
        key = self.truth.new_user_turn()
        self.truth.add_input(key, 'speech', solicits=True)
        self.truth.speech_committed.add(key)
        self.triggers.append(key)
        seg_id = f'u_{self._next_segment}'
        self._next_segment += 1
        if (response := self.speaking) is not None:
            # User speech while speaking barges in and cuts off the spoken reply.
            self._emit(
                _TranscriptionEvent(
                    participant_identity='user_sim',
                    segment_id=seg_id,
                    text=key,
                    is_final=True,
                    is_delta=False,
                    stream_closed=True,
                ),
                tags={'transcript': key, 'response': response.key, 'terminal': True},
            )
            self._finish_response(response, interrupted=True)
            return key
        self._emit(
            _TranscriptionEvent(
                participant_identity='user_sim',
                segment_id=seg_id,
                text=key,
                is_final=True,
                is_delta=False,
                stream_closed=True,
            ),
            tags={'transcript': key},
        )
        return key


class FishAudioAgentsSimulation(Simulation):
    """A session with a hosted Fish Audio agent over the simulated LiveKit service."""

    provider = 'fishaudio-agents'
    output_bytes_per_ms = 48  # 24 kHz mono PCM16

    def __init__(
        self,
        *,
        seed: int = 0,
        options: SessionOptions | None = None,
        fishaudio: FishAudioAgentsOptions | None = None,
        strict: bool | None = None,
    ) -> None:
        super().__init__(seed=seed, options=options, strict=strict)
        self.server = FishAudioAgentsServer(fishaudio or FishAudioAgentsOptions())

    @property
    def truth(self) -> GroundTruth:
        return self.server.truth

    def build_model(self) -> RealtimeModel:
        client = httpx2.AsyncClient(transport=httpx2.MockTransport(_rest))
        model = FishAudioAgentsRealtimeModel(
            AGENT_ID, provider=FishAudioProvider(api_key='simulated', http_client=client)
        )

        @asynccontextmanager
        async def _open_sim(
            url: str,
            token: str,
            *,
            input_sample_rate: int,
            output_sample_rate: int,
            connect_timeout: float,
            publish_audio: bool,
        ) -> AsyncGenerator[_LiveKitTransport]:
            transport = _SimLiveKitTransport(self.server)
            self.server.on_connect(transport)
            try:
                yield transport
            finally:
                await transport.close()

        model._open_transport = _open_sim  # pyright: ignore[reportPrivateUsage]
        return model

    def model_settings(self) -> RealtimeModelSettings:
        settings: FishAudioAgentsRealtimeModelSettings = {'fishaudio_agents_tool_sync': 'off'}
        if self.server.options.text_only:
            settings['output_modality'] = 'text'
        return settings

    @contextmanager
    def transport(self) -> Generator[None]:
        yield

    def observe_connection(self, connection: Any) -> None:
        assert isinstance(connection, FishAudioAgentsRealtimeConnection)
        handle = connection._handle_transport_event  # pyright: ignore[reportPrivateUsage]

        def observed_handle(event: _TransportEvent) -> tuple[RealtimeFrame, bool]:
            self.server.on_event_handled()
            return handle(event)

        connection._handle_transport_event = observed_handle  # pyright: ignore[reportPrivateUsage]

        connection_frames = connection.frames
        lifecycle = connection._lifecycle  # pyright: ignore[reportPrivateUsage]
        observe = self.checker.observe_lifecycle_stream(lambda: lifecycle._inputs)  # pyright: ignore[reportPrivateUsage]

        async def observed() -> AsyncIterator[RealtimeFrame]:
            async for frame in connection_frames():
                for event in frame:
                    if not isinstance(event, StaleEvent):  # pragma: no branch
                        observe(event)
                yield frame
            observe(None)

        connection.frames = observed

    def _after_server(self, deliver: bool, ticks: int | None) -> None:
        if deliver and self.server.transport is not None:
            self.server.transport.deliver()
        self._advance(ticks)

    @step
    def deliver(self, count: int | None = None, ticks: int | None = None) -> None:
        assert self.server.transport is not None
        self.server.transport.deliver(count)
        self._advance(ticks)

    @step
    def speak(self, chunks: int = 1, deliver: bool = True, ticks: int | None = None) -> None:
        self.server.speak(chunks)
        self._after_server(deliver, ticks)

    @step
    def finish(self, deliver: bool = True, ticks: int | None = None) -> None:
        self.server.finish()
        self._after_server(deliver, ticks)

    @step
    def call_tool(self, count: int = 1, deliver: bool = True, ticks: int | None = None) -> None:
        self.server.call_tool(count)
        self._after_server(deliver, ticks)

    @step
    def user_says(self, deliver: bool = True, ticks: int | None = None) -> None:
        self.server.user_says()
        self._after_server(deliver, ticks)

    @step
    def advance_time(self, seconds: float, ticks: int | None = None) -> None:
        assert self.server.transport is not None
        self.server.transport.deliver()
        self.loop.run_until_idle()
        if (called := self.server.calling) is not None and seconds >= rt_fish._TOOL_CALL_BATCH_WINDOW:  # pyright: ignore[reportPrivateUsage]
            self.server.calling = None
            called.terminal_read = self.truth.tick()
        self.loop.advance_clock(seconds)
        self._advance(ticks)

    @step
    def drop(self, ticks: int | None = None) -> None:
        self.server.on_disconnect()
        self._advance(ticks)

    def drive_server_to_rest(self) -> bool:
        transport = self.server.transport
        if transport is None or not transport.alive:  # pragma: lax no cover
            return False
        if transport.in_flight():
            transport.deliver()
            return True
        if self.server.speaking is not None:
            self.server.finish()
        elif self.server.triggers:
            self.server.speak()
        else:
            return False
        transport.deliver()
        return True


# Driven only by randomized exploration.
class FishAudioAgentsMachine(SessionMachine):  # pragma: lax no cover
    """Randomized traces against the simulated Fish Audio Agents LiveKit service."""

    provider_options = st.builds(FishAudioAgentsOptions, text_only=st.booleans())

    @staticmethod
    def make_simulation(seed: int, options: SessionOptions, provider_options: Any) -> Simulation:
        return FishAudioAgentsSimulation(seed=seed, options=options, fishaudio=provider_options)

    @property
    def fish_sim(self) -> FishAudioAgentsSimulation:
        sim = self.s
        assert isinstance(sim, FishAudioAgentsSimulation)
        return sim

    def alive(self) -> bool:
        transport = self.fish_sim.server.transport
        return self.live() and transport is not None and transport.alive

    def has_cue(self) -> bool:
        server = self.fish_sim.server
        truth = server.truth
        return server.speaking is not None or bool(server.triggers) or not (truth.inputs or truth.responses)

    @precondition(lambda self: self.alive() and self.has_cue())
    @rule(chunks=st.integers(min_value=1, max_value=2), deliver=st.booleans(), ticks=TICKS)
    def speak(self, chunks: int, deliver: bool, ticks: int | None) -> None:
        self.run(lambda: self.fish_sim.speak(chunks=chunks, deliver=deliver, ticks=ticks))

    @precondition(lambda self: self.alive() and self.fish_sim.server.speaking is not None)
    @rule(deliver=st.booleans(), ticks=TICKS)
    def finish(self, deliver: bool, ticks: int | None) -> None:
        self.run(lambda: self.fish_sim.finish(deliver=deliver, ticks=ticks))

    @precondition(
        lambda self: (
            self.alive()
            and self.fish_sim.server.speaking is None
            and self.fish_sim.server.calling is None
            and bool(self.fish_sim.server.triggers)
        )
    )
    @rule(count=st.integers(1, 3), deliver=st.booleans(), ticks=TICKS)
    def call_tool(self, count: int, deliver: bool, ticks: int | None) -> None:
        self.run(lambda: self.fish_sim.call_tool(count=count, deliver=deliver, ticks=ticks))

    @precondition(lambda self: self.alive())
    @rule(deliver=st.booleans(), ticks=TICKS)
    def user_says(self, deliver: bool, ticks: int | None) -> None:
        self.run(lambda: self.fish_sim.user_says(deliver=deliver, ticks=ticks))

    @precondition(lambda self: self.alive())
    @rule(ticks=TICKS)
    def interrupt(self, ticks: int | None) -> None:
        self.run(lambda: self.fish_sim.interrupt(mode='cancel', ticks=ticks))

    @precondition(
        lambda self: (
            self.alive() and self.fish_sim.server.transport is not None and self.fish_sim.server.transport.in_flight()
        )
    )
    @rule(count=st.one_of(st.none(), st.integers(min_value=1, max_value=3)), ticks=TICKS)
    def deliver(self, count: int | None, ticks: int | None) -> None:
        self.run(lambda: self.fish_sim.deliver(count=count, ticks=ticks))

    @precondition(lambda self: self.alive())
    @rule(ticks=TICKS)
    def drop(self, ticks: int | None) -> None:
        self.run(lambda: self.fish_sim.drop(ticks=ticks))
