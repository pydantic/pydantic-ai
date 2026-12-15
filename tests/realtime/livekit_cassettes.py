"""LiveKit transport cassette utilities for Fish Audio Agents realtime tests.

Fish Audio Agents speaks over a LiveKit WebRTC room rather than a WebSocket, so the HTTP VCR
cassettes only capture the REST preflight/session-creation calls. This module wraps the
`_LiveKitTransport` seam (`FishAudioAgentsRealtimeModel._open_transport`) so a test can record
real LiveKit room events (`next_event()`) and outbound sends (`publish_data()` / `send_audio()`)
under `--record-mode=rewrite` and replay them deterministically offline in CI.

Recording scrubs `local_identity` to `'user_local'`, scrubs secret values, and truncates audio
frames to the same short prefix used by `ws_cassettes.py` (coalescing consecutive identical audio
chunks so cassettes stay small and readable).
"""

from __future__ import annotations as _annotations

import asyncio
import base64
import json
from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

import anyio

from ..conftest import try_import
from .ws_cassettes import realtime_cassette_plan, scrub_cassette_value

with try_import() as imports_successful:
    import yaml
    from livekit import rtc

    from pydantic_ai.realtime.fishaudio_agents import (
        FishAudioAgentsRealtimeModel,
        _AgentStateEvent,  # pyright: ignore[reportPrivateUsage]
        _AudioChunkEvent,  # pyright: ignore[reportPrivateUsage]
        _DataEvent,  # pyright: ignore[reportPrivateUsage]
        _DisconnectEvent,  # pyright: ignore[reportPrivateUsage]
        _LiveKitRoomTransport,  # pyright: ignore[reportPrivateUsage]
        _LiveKitTransport,  # pyright: ignore[reportPrivateUsage]
        _ReconnectEvent,  # pyright: ignore[reportPrivateUsage]
        _TranscriptionEvent,  # pyright: ignore[reportPrivateUsage]
        _TransportEvent,  # pyright: ignore[reportPrivateUsage]
    )

_MAX_AUDIO_BYTES = 32
_LOCAL_IDENTITY_PLACEHOLDER = 'user_local'
_AGENT_IDENTITY_PLACEHOLDER = 'agent_remote'
_SESSION_END_TYPES = frozenset({'user.hangup'})


def _encode_audio_prefix(pcm: bytes) -> str:
    return base64.b64encode(pcm[:_MAX_AUDIO_BYTES]).decode('ascii')


def _append_audio_entry(
    interactions: list[dict[str, Any]],
    *,
    direction: str,
    pcm: bytes,
) -> None:
    pcm_b64 = _encode_audio_prefix(pcm)
    # LiveKit delivers 10ms audio frames (~100 frames/sec). Coalesce consecutive inbound audio
    # chunks into a single entry with `count` (preserving the first chunk's truncated prefix and
    # exact frame count) so cassettes stay small and readable without altering event ordering.
    # For outbound sends, coalesce only identical prefixes so replay still validates sent bytes.
    if (
        interactions
        and interactions[-1]['direction'] == direction
        and interactions[-1]['kind'] == 'audio'
        and (direction == 'received' or interactions[-1]['pcm_b64'] == pcm_b64)
    ):
        interactions[-1]['count'] = interactions[-1].get('count', 1) + 1
    else:
        interactions.append({'direction': direction, 'kind': 'audio', 'pcm_b64': pcm_b64})


def _deserialize_event(entry: dict[str, Any]) -> _TransportEvent:
    kind = entry['kind']
    if kind == 'data':
        if entry.get('invalid_payload'):
            raw = b'\xff\xfe'
        else:
            raw = json.dumps(entry['payload']).encode('utf-8')
        return _DataEvent(topic=entry['topic'], payload=raw)
    if kind == 'audio':
        return _AudioChunkEvent(data=base64.b64decode(entry['pcm_b64']))
    if kind == 'transcription':
        return _TranscriptionEvent(
            participant_identity=entry['participant_identity'],
            segment_id=entry['segment_id'],
            text=entry['text'],
            is_final=entry['is_final'],
            is_delta=entry['is_delta'],
            stream_started=entry['stream_started'],
            stream_closed=entry['stream_closed'],
        )
    if kind == 'agent_state':
        return _AgentStateEvent(state=entry['state'])
    if kind == 'reconnect':
        return _ReconnectEvent(phase=entry['phase'])
    assert kind == 'disconnected'
    return _DisconnectEvent(reason=entry['reason'])


class _LiveKitRecordingTransport:
    """Wrap a live `_LiveKitTransport`, recording every inbound event and outbound send to YAML."""

    def __init__(self, inner: _LiveKitTransport, cassette_path: Path) -> None:
        self._inner = inner
        self._cassette_path = cassette_path
        self._interactions: list[dict[str, Any]] = []
        self._saved = False

    @property
    def local_identity(self) -> str:
        return self._inner.local_identity

    @property
    def is_connected(self) -> bool:
        return self._inner.is_connected

    @property
    def is_reconnecting(self) -> bool:
        return self._inner.is_reconnecting

    async def publish_data(self, payload: bytes, *, topic: str) -> None:
        data = scrub_cassette_value(json.loads(payload.decode('utf-8')))
        entry: dict[str, Any] = {'direction': 'sent', 'kind': 'data', 'topic': topic, 'payload': data}
        if isinstance(self._inner, _LiveKitRoomTransport) and self._inner.agent_identity is not None:
            entry['destination_identities'] = [_AGENT_IDENTITY_PLACEHOLDER]
        self._interactions.append(entry)
        await self._inner.publish_data(payload, topic=topic)

    async def send_audio(self, pcm: bytes) -> None:
        _append_audio_entry(self._interactions, direction='sent', pcm=pcm)
        await self._inner.send_audio(pcm)

    async def next_event(self) -> _TransportEvent:
        event = await self._inner.next_event()
        if isinstance(event, _AudioChunkEvent):
            _append_audio_entry(self._interactions, direction='received', pcm=event.data)
        elif isinstance(event, _DataEvent):
            try:
                payload: Any = scrub_cassette_value(json.loads(event.payload.decode('utf-8')))
                self._interactions.append(
                    {'direction': 'received', 'kind': 'data', 'topic': event.topic, 'payload': payload}
                )
            except (UnicodeDecodeError, json.JSONDecodeError):
                # Never persist unredacted raw bytes from a malformed frame; record a fixed marker so
                # replay still exercises the parse-error path without risking secret leakage.
                self._interactions.append(
                    {'direction': 'received', 'kind': 'data', 'topic': event.topic, 'invalid_payload': True}
                )
        elif isinstance(event, _TranscriptionEvent):
            local_identity = self._inner.local_identity
            identity = (
                _LOCAL_IDENTITY_PLACEHOLDER
                if local_identity and event.participant_identity == local_identity
                else _AGENT_IDENTITY_PLACEHOLDER
            )
            self._interactions.append(
                {
                    'direction': 'received',
                    'kind': 'transcription',
                    'participant_identity': identity,
                    'segment_id': event.segment_id,
                    'text': scrub_cassette_value(event.text),
                    'is_final': event.is_final,
                    'is_delta': event.is_delta,
                    'stream_started': event.stream_started,
                    'stream_closed': event.stream_closed,
                }
            )
        elif isinstance(event, _AgentStateEvent):
            self._interactions.append({'direction': 'received', 'kind': 'agent_state', 'state': event.state})
        elif isinstance(event, _ReconnectEvent):
            self._interactions.append({'direction': 'received', 'kind': 'reconnect', 'phase': event.phase})
        else:
            assert isinstance(event, _DisconnectEvent)
            self._interactions.append({'direction': 'received', 'kind': 'disconnected', 'reason': event.reason})
        return event

    async def save(self) -> None:
        if self._saved:
            return
        self._saved = True
        dest = anyio.Path(self._cassette_path)
        await dest.parent.mkdir(parents=True, exist_ok=True)
        document: dict[str, Any] = {
            'version': 1,
            'local_identity': _LOCAL_IDENTITY_PLACEHOLDER,
            'interactions': self._interactions,
        }
        if isinstance(self._inner, _LiveKitRoomTransport) and self._inner.agent_kind is not None:
            document['agent_kind'] = rtc.ParticipantKind.Name(self._inner.agent_kind)
        await dest.write_text(
            yaml.safe_dump(document, sort_keys=False, allow_unicode=True),
            encoding='utf-8',
        )

    async def close(self) -> None:
        try:
            await self._inner.close()
        finally:
            await self.save()


class _LiveKitReplayTransport:
    """Replay a recorded LiveKit transport cassette, validating outbound sends as they occur."""

    def __init__(
        self, *, local_identity: str, interactions: list[dict[str, Any]], agent_kind: str | None = None
    ) -> None:
        self._local_identity = local_identity
        self._interactions = list(interactions)
        self._agent_kind = agent_kind
        self._position = 0
        self._remaining_count = 0
        self._condition = asyncio.Condition()
        self._connected = True
        self._reconnecting = False
        self._closed = False

    @property
    def agent_kind(self) -> str | None:
        return self._agent_kind

    @classmethod
    async def from_path(cls, cassette_path: Path) -> _LiveKitReplayTransport:
        text = await anyio.Path(cassette_path).read_text(encoding='utf-8')
        raw = yaml.safe_load(text)
        return cls(
            local_identity=raw['local_identity'],
            interactions=raw['interactions'],
            agent_kind=raw.get('agent_kind'),
        )

    @property
    def local_identity(self) -> str:
        return self._local_identity

    @property
    def is_connected(self) -> bool:
        return self._connected and not self._closed

    @property
    def is_reconnecting(self) -> bool:
        return self._reconnecting

    def _peek(self) -> dict[str, Any] | None:
        if self._position >= len(self._interactions):
            return None
        return self._interactions[self._position]

    def _advance(self) -> None:
        self._position += 1
        self._remaining_count = 0
        self._condition.notify_all()

    def _skip_to_matching_session_end(self) -> None:
        for idx in range(self._position, len(self._interactions)):
            entry = self._interactions[idx]
            if entry['direction'] == 'sent':
                if entry['kind'] == 'data' and entry['payload'].get('type') in _SESSION_END_TYPES:
                    self._position = idx
                    self._remaining_count = 0
                return

    async def publish_data(self, payload: bytes, *, topic: str) -> None:
        actual = scrub_cassette_value(json.loads(payload.decode('utf-8')))
        async with self._condition:
            if actual.get('type') in _SESSION_END_TYPES:
                self._skip_to_matching_session_end()
            while (entry := self._peek()) is not None and entry['direction'] == 'received' and not self._closed:
                await self._condition.wait()
            entry = self._peek()
            assert entry is not None and entry['direction'] == 'sent' and entry['kind'] == 'data', (
                f'Outbound LiveKit data frame had no matching recorded send at position {self._position}: '
                f'topic={topic!r} payload={actual!r}'
            )
            assert entry['topic'] == topic and entry['payload'] == actual, (
                f'Outbound LiveKit data frame mismatch at position {self._position}:\n'
                f'expected=({entry["topic"]!r}, {entry["payload"]!r})\nactual=({topic!r}, {actual!r})'
            )
            self._advance()

    async def send_audio(self, pcm: bytes) -> None:
        actual_b64 = _encode_audio_prefix(pcm)
        async with self._condition:
            while (entry := self._peek()) is not None and entry['direction'] == 'received' and not self._closed:
                await self._condition.wait()
            entry = self._peek()
            assert entry is not None and entry['direction'] == 'sent' and entry['kind'] == 'audio', (
                f'Outbound LiveKit audio chunk had no matching recorded send at position {self._position}'
            )
            assert entry['pcm_b64'] == actual_b64, (
                f'Outbound LiveKit audio mismatch at position {self._position}: '
                f'expected={entry["pcm_b64"]!r} actual={actual_b64!r}'
            )
            remaining = self._remaining_count or entry.get('count', 1)
            if remaining > 1:
                self._remaining_count = remaining - 1
            else:
                self._advance()

    async def next_event(self) -> _TransportEvent:
        async with self._condition:
            while True:
                if self._closed:
                    return _DisconnectEvent(reason='CLIENT_INITIATED')
                entry = self._peek()
                if entry is None:
                    self._connected = False
                    self._reconnecting = False
                    return _DisconnectEvent(reason='CLIENT_INITIATED')
                if entry['direction'] == 'sent':
                    await self._condition.wait()
                    continue
                if entry['kind'] == 'audio':
                    remaining = self._remaining_count or entry.get('count', 1)
                    event = _deserialize_event(entry)
                    if remaining > 1:
                        self._remaining_count = remaining - 1
                    else:
                        self._advance()
                    return event
                event = _deserialize_event(entry)
                if isinstance(event, _ReconnectEvent):
                    self._reconnecting = event.phase == 'reconnecting'
                elif isinstance(event, _DisconnectEvent):
                    self._connected = False
                    self._reconnecting = False
                self._advance()
                return event

    async def close(self) -> None:
        async with self._condition:
            self._closed = True
            self._connected = False
            self._reconnecting = False
            self._condition.notify_all()


def attach_livekit_cassette(
    model: FishAudioAgentsRealtimeModel,
    cassette_path: Path,
    *,
    record_mode: str | None,
) -> None:
    """Attach a recording or replaying `_LiveKitTransport` to `model._open_transport` based on `--record-mode`."""
    plan = realtime_cassette_plan(cassette_exists=cassette_path.exists(), record_mode=record_mode)
    if plan == 'error_missing':
        raise RuntimeError(
            f'Missing LiveKit cassette {cassette_path}; run pytest with --record-mode=rewrite to record it.'
        )
    original_open = model._open_transport  # pyright: ignore[reportPrivateUsage]

    @asynccontextmanager
    async def _open_with_cassette(
        url: str,
        token: str,
        *,
        input_sample_rate: int,
        output_sample_rate: int,
        connect_timeout: float,
        publish_audio: bool,
    ) -> AsyncGenerator[_LiveKitTransport]:
        if plan == 'record':
            async with original_open(
                url,
                token,
                input_sample_rate=input_sample_rate,
                output_sample_rate=output_sample_rate,
                connect_timeout=connect_timeout,
                publish_audio=publish_audio,
            ) as live_transport:
                recorder = _LiveKitRecordingTransport(live_transport, cassette_path)
                try:
                    yield recorder
                finally:
                    await recorder.save()
        else:
            replay = await _LiveKitReplayTransport.from_path(cassette_path)
            try:
                yield replay
            finally:
                await replay.close()

    model._open_transport = _open_with_cassette  # pyright: ignore[reportPrivateUsage]
