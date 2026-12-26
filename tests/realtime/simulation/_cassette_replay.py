"""Replay a recorded WebSocket cassette's provider frames through the real connection class, alone.

The conformance check needs only the codec events an adapter makes of a real provider trace, not the
conversation that produced it, so there is no session: the provider's frames are fed, in order, to a
fresh connection, one connection per recorded socket (a cassette of a reconnect holds several), and
whatever it yields is collected. The recorded client frames are read only to count the inputs they sent,
which a lifecycle stream's responses may answer.
"""

from __future__ import annotations as _annotations

import json
import re
from collections.abc import AsyncIterator, Iterator
from pathlib import Path
from typing import Any, Literal

from google.genai import _live_converters as live_converters, types as genai_types
from websockets.exceptions import ConnectionClosedError, ConnectionClosedOK
from websockets.frames import Close

from pydantic_ai._utils import is_str_dict
from pydantic_ai.realtime._lifecycle import LifecycleEvent
from pydantic_ai.realtime._openai_protocol import response_metadata_answers
from pydantic_ai.realtime.azure import (
    AzureRealtimeConnection,
    _VoiceLiveRealtimeConnection,  # pyright: ignore[reportPrivateUsage]
)
from pydantic_ai.realtime.codec import RealtimeCodecEvent, RealtimeConnection
from pydantic_ai.realtime.elevenlabs import ElevenLabsRealtimeConnection
from pydantic_ai.realtime.elevenlabs_agents import ElevenLabsAgentsRealtimeConnection
from pydantic_ai.realtime.google import GoogleRealtimeConnection
from pydantic_ai.realtime.openai import OpenAIRealtimeConnection
from pydantic_ai.realtime.openai_live import OpenAILiveConnection
from pydantic_ai.realtime.xai import XaiRealtimeConnection

from ...realtime_connections import lifecycle_events
from ..ws_cassettes import CassetteClose, RealtimeCassette

Protocol = Literal[
    'openai',
    'azure',
    'azure-voice-live',
    'xai',
    'elevenlabs',
    'gemini',
    'openai-live',
    'openai-live-sideband',
    'elevenlabs-agents',
]

CASSETTES_DIR = Path(__file__).parent.parent / 'cassettes'

_MODULE_PROTOCOLS: dict[str, Protocol] = {
    'test_openai_ws': 'openai',
    'test_openai_ws_sideband': 'openai',
    'test_azure_ws': 'azure',
    'test_azure_ws_sideband': 'azure',
    'test_azure_voice_live_ws': 'azure-voice-live',
    'test_xai_ws': 'xai',
    'test_elevenlabs_ws': 'elevenlabs',
    'test_google_ws': 'gemini',
    'test_openai_live_ws': 'openai-live',
    'test_openai_live_ws_sideband': 'openai-live-sideband',
    'test_openai_live_ws_and_http': 'openai-live',
    'test_elevenlabs_agents_ws_and_http': 'elevenlabs-agents',
}
# Feature modules parametrized over providers, whose cassettes are named by the case id in brackets.
_FEATURE_CASE_PROTOCOLS: dict[str, dict[str, Protocol]] = {
    'test_framing_notes_ws': {'openai': 'openai', 'openai_live': 'openai-live', 'gemini': 'gemini'},
}
_PARITY_PROTOCOLS: dict[str, Protocol] = {
    'openai': 'openai',
    'gateway-openai': 'openai',
    'azure': 'azure',
    'xai': 'xai',
    'elevenlabs': 'elevenlabs',
    'google': 'gemini',
    'gateway-google': 'gemini',
    'openai-live': 'openai-live',
    'elevenlabs-agents': 'elevenlabs-agents',
}


def cassette_protocol(path: Path) -> Protocol:
    """Which adapter a WebSocket cassette's provider frames are meant for.

    Raises `KeyError` for a cassette directory with no mapping, so a new one fails its conformance case
    instead of silently dropping out.
    """
    module = path.parent.name
    if module == 'test_gateway_ws':
        return 'gemini' if 'gemini' in path.stem else 'openai'
    if (cases := _FEATURE_CASE_PROTOCOLS.get(module)) is not None:
        return cases[path.stem.split('[', 1)[1].rstrip(']')]
    if module in ('test_parity_ws', 'test_parity_ws_and_http'):
        variant = path.stem.split('[', 1)[1].rstrip(']')
        return next(
            protocol
            for prefix, protocol in sorted(_PARITY_PROTOCOLS.items(), key=lambda item: -len(item[0]))
            if variant.startswith(prefix)
        )
    return _MODULE_PROTOCOLS[module]


def websocket_cassettes(directory: str | None = None) -> list[Path]:
    """Every WebSocket cassette (the same directories also hold HTTP recordings, e.g. of WebRTC signaling)."""
    pattern = f'{directory}/*.yaml' if directory is not None else '*/*.yaml'
    return sorted(path for path in CASSETTES_DIR.glob(pattern) if _is_websocket(path))


# An HTTP recording's top-level interactions are `request`/`response` pairs, and a LiveKit transport
# recording (`tests/realtime/livekit_cassettes.py`) opens with a top-level `local_identity:` key;
# a WebSocket cassette's frames and closes have indented payloads, so no line of theirs can open like this.
_NON_WEBSOCKET_CASSETTE = re.compile(r'^(?:- request:|local_identity:)', re.MULTILINE)


def _is_websocket(path: Path) -> bool:
    # All three formats can open with `version:`, so tell them apart by their top-level markers: HTTP
    # recordings hold `request`/`response` pairs, LiveKit recordings carry `local_identity:`, and
    # WebSocket ones hold frames and closes.
    # Read only the header rather than the entire multi-megabyte cassette: this runs at collection, in every worker.
    with path.open(encoding='utf-8') as f:
        head = f.read(512)
    return _NON_WEBSOCKET_CASSETTE.search(head) is None


def _segments(cassette: RealtimeCassette) -> Iterator[tuple[list[dict[str, Any]], CassetteClose | None, int]]:
    """The provider's frames per recorded socket, how the socket closed (if the recording says), and how many
    inputs the client had sent on it."""
    frames: list[dict[str, Any]] = []
    inputs_sent = 0
    for interaction in cassette.interactions:
        if isinstance(interaction, CassetteClose):
            yield frames, interaction, inputs_sent
            frames = []
        elif interaction.direction == 'received':
            frames.append(interaction.data)
        else:
            inputs_sent = max([inputs_sent, *(index + 1 for index in _named_inputs(interaction.data))])
    if frames:
        yield frames, None, inputs_sent


def _named_inputs(frame: dict[str, Any]) -> tuple[int, ...]:
    """The inputs a client `response.create` frame's metadata says the response answers.

    That metadata is what the server echoes, and so the only source of a replayed response's answers:
    input indexes count up across a session, so the highest one named by a socket's end covers every
    answer the replay can see there, though not every input sent (audio and tool outputs name none).
    """
    if not is_str_dict(response := frame.get('response')):
        return ()
    return response_metadata_answers(response.get('metadata')) or ()


def _closed(close: CassetteClose | None) -> Exception:
    """What reading past the last frame raises: the recorded close, abnormal ones included."""
    if close is None:
        return ConnectionClosedOK(None, None)
    received = Close(close.code, close.reason)
    return ConnectionClosedOK(received, None) if close.ok else ConnectionClosedError(received, None)


class _InboundOnlySocket:
    """A socket that yields recorded frames, then closes as recorded (what a connection with no session sends is discarded)."""

    def __init__(self, frames: list[dict[str, Any]], close: CassetteClose | None) -> None:
        self._frames = [json.dumps(frame) for frame in frames]
        self._close = close
        self.close_code: int | None = close.code if close is not None else 1000
        self.close_reason = close.reason if close is not None else ''

    async def recv(self, decode: bool | None = None) -> str:
        if not self._frames:
            raise _closed(self._close)
        return self._frames.pop(0)

    async def __aiter__(self) -> AsyncIterator[str]:
        while self._frames:
            yield self._frames.pop(0)
        if self._close is not None and not self._close.ok:
            raise _closed(self._close)

    async def send(self, message: str) -> None:
        """Discard the one frame a connection sends unprompted: ElevenLabs' `pong` answering a recorded `ping`."""


class _InboundOnlyGeminiSession:
    """A `google-genai` session that yields recorded messages, one model turn per `receive()`, like the SDK's."""

    def __init__(self, frames: list[dict[str, Any]], close: CassetteClose | None) -> None:
        self._close = close
        # Parsed exactly as the SDK's own `AsyncSession.receive()` parses the wire.
        self._messages = [
            genai_types.LiveServerMessage._from_response(  # pyright: ignore[reportPrivateUsage]
                response=live_converters._LiveServerMessage_from_mldev(frame),  # pyright: ignore[reportPrivateUsage]
                kwargs={},
            )
            for frame in frames
        ]

    async def receive(self) -> AsyncIterator[genai_types.LiveServerMessage]:
        if not self._messages:
            raise _closed(self._close)
        while self._messages:
            message = self._messages.pop(0)
            yield message
            content = message.server_content
            if content is not None and content.turn_complete:
                if content.interaction_status != genai_types.InteractionStatus.IN_PROGRESS:
                    return


async def _no_reattach() -> Any:
    raise AssertionError('a replay has no reconnect policy, so it never re-attaches')  # pragma: no cover


def _connection(protocol: Protocol, frames: list[dict[str, Any]], close: CassetteClose | None) -> RealtimeConnection:
    socket: Any = _InboundOnlySocket(frames, close)
    if protocol == 'gemini':
        return GoogleRealtimeConnection(_InboundOnlyGeminiSession(frames, close))  # pyright: ignore[reportArgumentType]
    if protocol == 'openai-live':
        return OpenAILiveConnection(socket)
    if protocol == 'openai-live-sideband':
        # A sideband is told apart by its re-attach, which a replay without a `reconnect` policy never calls.
        return OpenAILiveConnection(socket, reattach=_no_reattach)
    if protocol == 'xai':
        return XaiRealtimeConnection(socket)
    if protocol == 'elevenlabs':
        return ElevenLabsRealtimeConnection(socket)
    if protocol == 'elevenlabs-agents':
        return ElevenLabsAgentsRealtimeConnection(socket)
    if protocol == 'azure':
        return AzureRealtimeConnection(socket)
    if protocol == 'azure-voice-live':
        return _VoiceLiveRealtimeConnection(socket)
    return OpenAIRealtimeConnection(socket)


async def replay_codec_events(
    path: Path, *, cassette: RealtimeCassette | None = None
) -> list[list[RealtimeCodecEvent]]:
    """The codec events each recorded socket's provider frames make, per socket."""
    protocol = cassette_protocol(path)
    loaded = cassette if cassette is not None else RealtimeCassette.load(path)
    events: list[list[RealtimeCodecEvent]] = []
    for frames, close, _ in _segments(loaded):
        connection = _connection(protocol, frames, close)
        socket_events: list[RealtimeCodecEvent] = []
        async for event in connection:
            socket_events.append(event)
        events.append(socket_events)
        if isinstance(connection, OpenAILiveConnection):
            await connection.aclose()
    return events


async def replay_lifecycle_events(
    path: Path, *, cassette: RealtimeCassette | None = None
) -> list[tuple[list[RealtimeCodecEvent | LifecycleEvent], int]]:
    """The lifecycle stream each recorded socket's provider frames make, per socket.

    Each comes with how many inputs the recorded client sent by the end of that socket, which its responses
    may answer: the replay doesn't interleave the client's frames, so a response answering an input sent
    after it started still passes.
    """
    protocol = cassette_protocol(path)
    loaded = cassette if cassette is not None else RealtimeCassette.load(path)
    events: list[tuple[list[RealtimeCodecEvent | LifecycleEvent], int]] = []
    for frames, close, inputs_sent in _segments(loaded):
        connection = _connection(protocol, frames, close)
        socket_events: list[RealtimeCodecEvent | LifecycleEvent] = []
        async for event in lifecycle_events(connection):
            socket_events.append(event)
        events.append((socket_events, inputs_sent))
        if isinstance(connection, OpenAILiveConnection):
            await connection.aclose()
    return events


async def replay_both(
    path: Path,
) -> tuple[list[list[RealtimeCodecEvent]], list[tuple[list[RealtimeCodecEvent | LifecycleEvent], int]]]:
    """Parse the cassette once and replay both codec and lifecycle streams."""
    loaded = RealtimeCassette.load(path)
    return (
        await replay_codec_events(path, cassette=loaded),
        await replay_lifecycle_events(path, cassette=loaded),
    )
