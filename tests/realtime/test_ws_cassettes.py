"""Direct unit tests for the realtime WebSocket cassette engine."""

from __future__ import annotations as _annotations

import asyncio
import json
import re
from collections.abc import Iterable
from pathlib import Path
from typing import Any, cast

import pytest

from ..conftest import try_import
from . import ws_cassettes
from .ws_cassettes import (
    CassetteClose,
    CassetteMessage,
    CassettePlan,
    ProviderName,
    RealtimeCassette,
    RealtimeCassetteInteraction,
    RecordingWebSocket,
    ReplayWebSocket,
    patched_ws_connect,
    realtime_cassette_plan,
    ws_cassettes_available,
)

with try_import() as imports_successful:
    from websockets.exceptions import ConnectionClosedError, ConnectionClosedOK
    from websockets.frames import Close

    from pydantic_ai.realtime import openai_live

pytestmark = pytest.mark.skipif(
    not imports_successful() or not ws_cassettes_available(), reason='PyYAML / websockets not installed'
)


class _FakeWebSocket:
    marker = 'wrapped'  # only reachable through `RecordingWebSocket.__getattr__`

    def __init__(self, received: Iterable[str | bytes | BaseException] | None = None) -> None:
        self.received = list(received or ())
        self.sent: list[str | bytes] = []
        self.closed_with: tuple[tuple[object, ...], dict[str, object]] | None = None

    async def send(self, message: str | bytes) -> None:
        self.sent.append(message)

    async def recv(self, **kwargs: object) -> str | bytes:
        del kwargs
        item = self.received.pop(0)
        if isinstance(item, BaseException):
            raise item
        return item

    async def close(self, *args: object, **kwargs: object) -> None:
        self.closed_with = (args, kwargs)


async def test_recording_scrubs_secrets_and_internal_config(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Unit test: recording safety must be pinned without putting real credentials on the wire."""
    monkeypatch.setenv('AZURE_OPENAI_API_KEY', '0paque-azure-key-value-42')
    sent_frame = {
        'type': 'client.config',
        'headers': {
            'Authorization': 'Bearer fake-bearer-token',
            'api-key': 'sk-fake_api_key_123456',
            'google-api-key': 'AIzaFakeApiKey123456',
            'xai-key': 'xai-fake_api_key_123456',
            'xi-api-key': 'sk_0123456789abcdef0123456789abcdef',
        },
        # A WebRTC ephemeral client secret or LiveKit join JWT a provider echoes back inside a frame body.
        'client_secret': 'ek_fake_secret_123456',
        'jwt_token': 'eyJhbGciOiJIUzI1NiJ9.eyJzdWIiOiJ0ZXN0X3VzZXIifQ.c2lnbmF0dXJlMTIzNDU2',
        # An opaque configured credential (e.g. an Azure key) with no recognizable prefix: caught by
        # exact-value redaction of the configured environment credentials, not by pattern.
        'note': 'the key is 0paque-azure-key-value-42 here',
        # Account identifiers a live session echoes, replaced with fixed placeholders.
        'user': 'user-1234',
        'prompt_cache_key': 'live:project:abc123',
    }
    received_frame = {
        'type': 'session.updated',
        'session': {
            'xvad_settings': {'threshold': 0.5},
            'asr_classifier': ['internal-asr'],
            'response_patient_starter_config': {'enabled': True},
            'model_address': 'internal.service:443',
            'xvad_model_name': 'internal-model',
        },
    }
    fake_ws = _FakeWebSocket([json.dumps(received_frame)])
    cassette = RealtimeCassette()
    recording = RecordingWebSocket(fake_ws, cassette)

    await recording.send(json.dumps(sent_frame))
    await recording.recv()
    path = tmp_path / 'cassette.yaml'
    cassette.dump(path)

    persisted = path.read_text(encoding='utf-8')
    for secret in (
        'fake-bearer-token',
        'sk-fake_api_key_123456',
        'AIzaFakeApiKey123456',
        'xai-fake_api_key_123456',
        'sk_0123456789abcdef0123456789abcdef',
        'ek_fake_secret_123456',
        'eyJhbGciOiJIUzI1NiJ9.eyJzdWIiOiJ0ZXN0X3VzZXIifQ.c2lnbmF0dXJlMTIzNDU2',
        '0paque-azure-key-value-42',
        'internal.service:443',
        'internal-model',
        'user-1234',
        'live:project:abc123',
    ):
        assert secret not in persisted
    assert RealtimeCassette.load(path).interactions == [
        CassetteMessage(
            direction='sent',
            data={
                'type': 'client.config',
                'headers': {
                    'Authorization': '<scrubbed>',
                    'api-key': '<scrubbed>',
                    'google-api-key': '<scrubbed>',
                    'xai-key': '<scrubbed>',
                    'xi-api-key': '<scrubbed>',
                },
                'client_secret': '<scrubbed>',
                'jwt_token': '<scrubbed>',
                'note': 'the key is <scrubbed> here',
                'user': 'user-scrubbed',
                'prompt_cache_key': 'live:project:scrubbed',
            },
        ),
        CassetteMessage(
            direction='received',
            data={
                'type': 'session.updated',
                'session': {
                    'xvad_settings': '<scrubbed>',
                    'asr_classifier': '<scrubbed>',
                    'response_patient_starter_config': '<scrubbed>',
                    'model_address': '<scrubbed>',
                    'xvad_model_name': '<scrubbed>',
                },
            },
        ),
    ]


async def test_recording_normalizes_client_ids() -> None:
    """Unit test: generated outbound IDs need deterministic matching without a provider session."""
    first_id = '0123456789abcdef01234567'
    second_id = '89abcdef0123456789abcdef'
    frame = {
        'id': first_id,
        'items': [{'item_id': first_id}, {'previous_item_id': second_id}],
        'response_id': second_id,
        'metadata': {'id': 'ABCDEF0123456789ABCDEF01'},
    }
    fake_ws = _FakeWebSocket()
    cassette = RealtimeCassette()
    recording = RecordingWebSocket(fake_ws, cassette)

    await recording.send(json.dumps(frame))
    await recording.send(json.dumps({'item_id': second_id, 'previous_item_id': first_id}))

    assert cassette.interactions == [
        CassetteMessage(
            direction='sent',
            data={
                'id': '<client-id-1>',
                'items': [{'item_id': '<client-id-1>'}, {'previous_item_id': '<client-id-2>'}],
                'response_id': second_id,
                'metadata': {'id': 'ABCDEF0123456789ABCDEF01'},
            },
        ),
        CassetteMessage(direction='sent', data={'item_id': '<client-id-2>', 'previous_item_id': '<client-id-1>'}),
    ]


@pytest.mark.parametrize(
    ('record_mode', 'missing_plan', 'existing_plan'),
    [
        (None, 'error_missing', 'replay'),
        ('none', 'error_missing', 'replay'),
        ('once', 'record', 'replay'),
        ('rewrite', 'record', 'record'),
        ('all', 'record', 'record'),
    ],
)
def test_realtime_cassette_plan(
    record_mode: str | None, missing_plan: CassettePlan, existing_plan: CassettePlan
) -> None:
    """Unit test: local record/replay selection is deterministic and does not need provider traffic."""
    assert realtime_cassette_plan(cassette_exists=False, record_mode=record_mode) == missing_plan
    assert realtime_cassette_plan(cassette_exists=True, record_mode=record_mode) == existing_plan


async def test_record_dump_load_replays_frames_byte_identically(tmp_path: Path) -> None:
    """Unit test: the raw-frame persistence round-trip can be verified without a live WebSocket."""
    sent_frames = [json.dumps({'type': 'client.one'}), json.dumps({'type': 'client.two', 'value': 'café'})]
    received_frames = [
        json.dumps({'type': 'server.one', 'value': [1, 2]}),
        json.dumps({'type': 'server.two', 'done': True}),
    ]
    fake_ws = _FakeWebSocket(received_frames.copy())
    cassette = RealtimeCassette()
    recording = RecordingWebSocket(fake_ws, cassette)

    for sent, received in zip(sent_frames, received_frames):
        await recording.send(sent)
        assert await recording.recv() == received

    path = tmp_path / 'nested' / 'cassette.yaml'
    cassette.dump(path)
    replay = ReplayWebSocket(RealtimeCassette.load(path))
    for sent, received in zip(sent_frames, received_frames):
        await replay.send(sent)
        assert await replay.recv(decode=False) == received.encode()


async def test_replay_waits_for_send_and_replays_close() -> None:
    """Unit test: full-duplex ordering and close handling require controlled task scheduling."""
    cassette = RealtimeCassette(
        interactions=[
            CassetteMessage(direction='sent', data={'id': '<client-id-1>', 'type': 'client.event'}),
            CassetteMessage(direction='received', data={'type': 'server.event'}),
            CassetteClose(code=1011, reason='provider failure', ok=False),
        ]
    )
    replay = ReplayWebSocket(cassette)

    receive_task = asyncio.create_task(replay.recv())
    await asyncio.sleep(0)
    assert not receive_task.done()
    await replay.send(json.dumps({'id': '0123456789abcdef01234567', 'type': 'client.event'}))
    assert await receive_task == json.dumps({'type': 'server.event'})

    with pytest.raises(ConnectionClosedError) as exc_info:
        await replay.recv()
    assert exc_info.value.rcvd is not None
    assert exc_info.value.rcvd.code == 1011
    assert exc_info.value.rcvd.reason == 'provider failure'


async def test_empty_replay_closes_cleanly_and_disconnect_requires_binding() -> None:
    cassette = RealtimeCassette()
    with pytest.raises(RuntimeError, match='no active WebSocket'):
        await cassette.disconnect()

    replay = ReplayWebSocket(cassette)
    assert [message async for message in replay] == []
    assert replay._peek() is None  # pyright: ignore[reportPrivateUsage]


async def test_replay_can_hold_open_after_last_frame_until_client_closes() -> None:
    replay = ReplayWebSocket(RealtimeCassette(), hold_open=True)

    receive_task = asyncio.create_task(replay.recv())
    await asyncio.sleep(0)
    assert not receive_task.done()

    await replay.close()
    with pytest.raises(ConnectionClosedOK):
        await receive_task


async def test_disconnect_delegates_to_the_bound_connection() -> None:
    """Once bound, `disconnect()` drops the active transport so replay reaches the recorded close.

    Only a resumption test drops its connection mid-cassette, and that lives with the one provider
    whose recordings cover reconnect, so the delegation itself is pinned here instead.
    """
    cassette = RealtimeCassette(
        interactions=[CassetteMessage(direction='received', data={'type': 'server.event'})],
    )
    dropped = False

    async def drop() -> None:
        nonlocal dropped
        dropped = True

    cassette.bind_disconnect(drop)
    await cassette.disconnect()

    assert dropped
    # Binding only arms the drop; the recorded frames are untouched and still replay in order.
    assert [message async for message in ReplayWebSocket(cassette)] == [json.dumps({'type': 'server.event'})]


async def test_recording_truncates_inbound_audio() -> None:
    """Unit test: inbound audio is truncated so cassettes stay small — both provider shapes."""
    long_audio = 'A' * 400  # far longer than the retained byte budget
    openai_frame = {'type': 'response.output_audio.delta', 'delta': long_audio}
    # GPT-Live names the same thing differently, and streams a continuous track, so an untruncated
    # Live cassette is the largest of the three.
    live_frame = {'type': 'session.output_audio.delta', 'delta': long_audio}
    gemini_frame = {'serverContent': {'modelTurn': {'parts': [{'inlineData': {'data': long_audio}}]}}}
    # `inlineData` present but without string `data` (e.g. metadata-only) is walked through untouched.
    gemini_no_data = {'serverContent': {'modelTurn': {'parts': [{'inlineData': {'mimeType': 'audio/pcm'}}]}}}
    fake_ws = _FakeWebSocket(
        [json.dumps(openai_frame), json.dumps(live_frame), json.dumps(gemini_frame), json.dumps(gemini_no_data)]
    )
    cassette = RealtimeCassette()
    recording = RecordingWebSocket(fake_ws, cassette)

    await recording.recv()
    await recording.recv()
    await recording.recv()
    await recording.recv()

    openai_stored, live_stored, gemini_stored, no_data_stored = cassette.interactions
    assert isinstance(openai_stored, CassetteMessage) and isinstance(gemini_stored, CassetteMessage)
    assert isinstance(live_stored, CassetteMessage)
    assert 0 < len(openai_stored.data['delta']) < len(long_audio)
    assert 0 < len(live_stored.data['delta']) < len(long_audio)
    stored_gemini = gemini_stored.data['serverContent']['modelTurn']['parts'][0]['inlineData']['data']
    assert 0 < len(stored_gemini) < len(long_audio)
    assert isinstance(no_data_stored, CassetteMessage)
    assert no_data_stored.data == gemini_no_data  # unchanged: nothing to truncate


_LONG_AUDIO = 'A' * 400  # far longer than the retained byte budget
_GEMINI_MIC = {'realtime_input': {'audio': {'data': _LONG_AUDIO, 'mime_type': 'audio/pcm;rate=16000'}}}


async def test_recording_truncates_outbound_gemini_microphone_audio() -> None:
    """Unit test: Gemini microphone frames are truncated like OpenAI's, so a long call stays a small cassette."""
    cassette = RealtimeCassette()
    recording = RecordingWebSocket(_FakeWebSocket(), cassette)
    untouched = [
        {'realtime_input': {'text': 'hi'}},
        {'realtime_input': {'audio': {'mime_type': 'audio/pcm;rate=16000'}}},
        {'realtime_input': {'video': {'mime_type': 'image/jpeg'}}},
    ]
    for frame in [_GEMINI_MIC, *untouched]:
        await recording.send(json.dumps(frame))

    mic, *rest = cassette.interactions
    assert isinstance(mic, CassetteMessage)
    assert mic.data['realtime_input']['audio']['mime_type'] == 'audio/pcm;rate=16000'
    assert 0 < len(mic.data['realtime_input']['audio']['data']) < len(_LONG_AUDIO)
    assert [message.data for message in rest if isinstance(message, CassetteMessage)] == untouched


async def test_replay_matches_microphone_audio_recorded_untruncated() -> None:
    """Unit test: cassettes recorded before Gemini microphone frames were truncated still replay."""
    replay = ReplayWebSocket(RealtimeCassette(interactions=[CassetteMessage(direction='sent', data=_GEMINI_MIC)]))
    await replay.send(json.dumps(_GEMINI_MIC))


_MIC_FRAME = {'type': 'input_audio_buffer.append', 'audio': 'AAAA'}
_TOOL_RESULT = {'type': 'conversation.item.create'}


async def test_audio_waits_for_its_recorded_turn() -> None:
    """Unit test: a microphone frame waits behind the traffic recorded before it.

    Recording paces the microphone, so provider frames and the session's own sends land between its
    frames; replay streams as fast as it can and would otherwise overtake them.
    """
    cassette = RealtimeCassette(
        interactions=[
            CassetteMessage(direction='received', data={'type': 'server.event'}),
            CassetteMessage(direction='sent', data=_TOOL_RESULT),
            CassetteMessage(direction='sent', data=_MIC_FRAME),
        ]
    )
    replay = ReplayWebSocket(cassette)
    waiting = asyncio.ensure_future(cassette.before_audio_send())
    await asyncio.sleep(0)
    assert json.loads(await replay.recv()) == {'type': 'server.event'}
    await asyncio.sleep(0)
    assert not waiting.done()
    await replay.send(json.dumps(_TOOL_RESULT))
    await waiting
    # Its turn now: nothing to wait for.
    await cassette.before_audio_send()
    await replay.send(json.dumps(_MIC_FRAME))


async def test_audio_turn_wait_gives_up_without_progress(monkeypatch: pytest.MonkeyPatch) -> None:
    """Unit test: if the traffic recorded ahead never comes, the wait ends and `send()` reports the mismatch."""
    monkeypatch.setattr(ws_cassettes, '_REPLAY_PROGRESS_GRACE', 0.01)
    cassette = RealtimeCassette(interactions=[CassetteMessage(direction='sent', data=_TOOL_RESULT)])
    replay = ReplayWebSocket(cassette)
    await cassette.before_audio_send()
    with pytest.raises(AssertionError, match='did not match cassette'):
        await replay.send(json.dumps(_MIC_FRAME))


async def test_audio_turn_wait_is_a_no_op_while_recording() -> None:
    """Unit test: recording sends in real time, so there is no recorded order to wait for."""
    await RealtimeCassette().before_audio_send()


async def test_recording_truncates_elevenlabs_audio() -> None:
    """Unit test: both ElevenLabs audio shapes are truncated when recorded.

    The outbound microphone chunk is the one client message without a `type` field, and the inbound
    `audio` event keeps the per-character `alignment` the session times words by.
    """
    long_audio = 'A' * 400  # far longer than the retained byte budget
    inbound = {
        'type': 'audio',
        'audio_event': {'audio_base_64': long_audio, 'event_id': 7, 'alignment': {'chars': ['H', 'i']}},
    }
    fake_ws = _FakeWebSocket([json.dumps(inbound)])
    cassette = RealtimeCassette()
    recording = RecordingWebSocket(fake_ws, cassette)

    await recording.send(json.dumps({'user_audio_chunk': long_audio}))
    await recording.recv()

    outbound_stored, inbound_stored = cassette.interactions
    assert isinstance(outbound_stored, CassetteMessage) and isinstance(inbound_stored, CassetteMessage)
    assert 0 < len(outbound_stored.data['user_audio_chunk']) < len(long_audio)
    audio_event = inbound_stored.data['audio_event']
    assert 0 < len(audio_event['audio_base_64']) < len(long_audio)
    assert audio_event['event_id'] == 7
    assert audio_event['alignment'] == {'chars': ['H', 'i']}


async def test_recording_records_clean_close_while_iterating() -> None:
    """Unit test: async iteration records inbound frames and persists a clean terminal close."""
    frame = json.dumps({'type': 'server.event'})
    fake_ws = _FakeWebSocket([frame, ConnectionClosedOK(Close(1000, 'bye'), None)])
    cassette = RealtimeCassette()
    recording = RecordingWebSocket(fake_ws, cassette)

    assert [message async for message in recording] == [frame]
    assert cassette.interactions == [
        CassetteMessage(direction='received', data={'type': 'server.event'}),
        CassetteClose(code=1000, reason='bye', ok=True),
    ]


async def test_recording_scrubs_google_cloud_project(monkeypatch: pytest.MonkeyPatch) -> None:
    """Unit test: replay never records, so only this reaches the project scrub on frames and close reasons."""
    monkeypatch.delenv('GOOGLE_PROJECT', raising=False)
    monkeypatch.setenv('GOOGLE_CLOUD_PROJECT', 'my-env-project')
    frame = {
        'projectId': 'my-env-project',
        'projectNumber': 111122223333,
        'projects/my-project-123/locations/us': {'state': 'ready'},
    }
    close = Close(1008, 'denied on projects/my-project-123/locations/global')
    fake_ws = _FakeWebSocket([json.dumps(frame), ConnectionClosedError(close, None)])
    cassette = RealtimeCassette()
    recording = RecordingWebSocket(fake_ws, cassette)

    await recording.recv()
    with pytest.raises(ConnectionClosedError):
        await recording.recv()

    assert cassette.interactions == [
        CassetteMessage(
            direction='received',
            data={
                'projectId': 'pydantic-ai',
                'projectNumber': 123456789012,
                'projects/pydantic-ai/locations/us': {'state': 'ready'},
            },
        ),
        CassetteClose(code=1008, reason='denied on projects/pydantic-ai/locations/global', ok=False),
    ]


async def test_recording_records_error_close_and_delegates_passthrough() -> None:
    """Unit test: an abnormal disconnect records a non-ok close; `close()` and unknown attrs delegate."""
    fake_ws = _FakeWebSocket([ConnectionClosedError(Close(1011, 'boom'), None)])
    cassette = RealtimeCassette()
    recording = RecordingWebSocket(fake_ws, cassette)

    with pytest.raises(ConnectionClosedError):
        await recording.recv()
    assert cassette.interactions == [CassetteClose(code=1011, reason='boom', ok=False)]

    await recording.close(1000, 'done')
    assert fake_ws.closed_with == ((1000, 'done'), {})
    assert recording.marker == 'wrapped'  # unknown attribute falls through to the wrapped socket


def test_load_round_trips_close_frame(tmp_path: Path) -> None:
    """Unit test: a recorded terminal close survives the YAML dump/load round-trip."""
    cassette = RealtimeCassette(
        interactions=[
            CassetteMessage(direction='received', data={'type': 'server.hi'}),
            CassetteClose(code=1000, reason='bye', ok=True),
        ]
    )
    path = tmp_path / 'cassette.yaml'
    cassette.dump(path)
    assert RealtimeCassette.load(path).interactions == cassette.interactions


async def test_replay_rejects_unexpected_outbound_frame(monkeypatch: pytest.MonkeyPatch) -> None:
    """Unit test: replay asserts outbound frames match the recording, catching silent wire drift."""
    monkeypatch.setattr(ws_cassettes, '_REPLAY_PROGRESS_GRACE', 0.01)
    # No recorded send at this position (the next interaction is inbound) → the send is unexpected.
    no_send = RealtimeCassette(interactions=[CassetteMessage(direction='received', data={'type': 'server.event'})])
    with pytest.raises(AssertionError, match='no matching recorded send'):
        await ReplayWebSocket(no_send).send(json.dumps({'type': 'client.unexpected'}))
    # A recorded send at this position, but with different content → a content mismatch.
    wrong_content = RealtimeCassette(interactions=[CassetteMessage(direction='sent', data={'type': 'client.expected'})])
    with pytest.raises(AssertionError, match='did not match cassette'):
        await ReplayWebSocket(wrong_content).send(json.dumps({'type': 'client.unexpected'}))
    # A recorded send the run never makes, after the last inbound frame, which leaves nothing waiting on it.
    trailing_send = RealtimeCassette(
        interactions=[
            CassetteMessage(direction='received', data={'type': 'server.event'}),
            CassetteMessage(direction='sent', data={'type': 'client.expected'}),
        ]
    )
    with pytest.raises(
        AssertionError, match=re.escape("never made these recorded sends: [{'type': 'client.expected'}]")
    ):
        with patched_ws_connect('openai', trailing_send, 'replay'):
            replay = trailing_send._replay  # pyright: ignore[reportPrivateUsage]
            assert replay is not None
            assert await replay.recv() == json.dumps({'type': 'server.event'})
    # `realtime_ws_unsent_heartbeat` excuses a final `pong` or frame of the idle pump's audio, and no other send.
    pong = {'type': 'pong', 'event_id': 1}
    trailing_pong = RealtimeCassette(
        interactions=[
            CassetteMessage(direction='received', data={'type': 'server.event'}),
            CassetteMessage(direction='sent', data=pong),
        ]
    )
    with patched_ws_connect('openai', trailing_pong, 'replay', unsent_heartbeat=True):
        replay = trailing_pong._replay  # pyright: ignore[reportPrivateUsage]
        assert replay is not None
        assert await replay.recv() == json.dumps({'type': 'server.event'})
    audio = {'type': 'session.input_audio.append', 'audio': 'AAAA'}
    expected = {'type': 'client.expected'}
    replay = ReplayWebSocket(
        RealtimeCassette(interactions=[CassetteMessage(direction='sent', data=frame) for frame in (pong, audio)])
    )
    assert replay.unsent() == [pong, audio]
    # Without the pump, audio is the application's own microphone.
    assert replay.unsent(excuse_final_heartbeat=True) == [pong, audio]
    # Only the final heartbeat is excused.
    replay.pumps_audio = True
    assert replay.unsent(excuse_final_heartbeat=True) == [pong]
    trailing_expected = RealtimeCassette(
        interactions=[CassetteMessage(direction='sent', data=frame) for frame in (pong, expected)]
    )
    assert ReplayWebSocket(trailing_expected).unsent(excuse_final_heartbeat=True) == [pong, expected]


_LIVE_MIC_FRAME = {'type': 'session.input_audio.append', 'audio': 'AAAA'}


async def test_replay_waits_for_a_direct_recv_reader() -> None:
    """A send behind recorded inbound frames waits for a reader that calls `recv()` itself.

    GPT-Live keeps one read in flight as its own task rather than iterating the socket, so it never
    counts as an iterating reader; its progress is the only sign the frames are being consumed.
    """
    cassette = RealtimeCassette(
        interactions=[
            CassetteMessage(direction='received', data={'type': 'server.event'}),
            CassetteMessage(direction='sent', data={'type': 'client.event'}),
        ]
    )
    replay = ReplayWebSocket(cassette)
    send = asyncio.ensure_future(replay.send(json.dumps({'type': 'client.event'})))
    await asyncio.sleep(0)
    assert json.loads(await replay.recv()) == {'type': 'server.event'}
    await send


async def test_replay_session_close_overtakes_unread_frames(monkeypatch: pytest.MonkeyPatch) -> None:
    """Unit test: GPT-Live's `session.close` doesn't wait for a reader to take the frames recorded before it.

    The session sends it once it has stopped reading, and only reads the rest (up to `session.closed`)
    after the send returns, so waiting for a reader would stall until the grace period ran out. It stops its idle
    pump first, so waiting for the pump would stall the same way.
    """
    monkeypatch.setattr(ws_cassettes, '_REPLAY_PROGRESS_GRACE', 0.01)
    close = {'type': 'session.close'}
    cassette = RealtimeCassette(
        interactions=[
            CassetteMessage(direction='received', data={'type': 'server.event'}),
            CassetteMessage(direction='sent', data=close),
            CassetteMessage(direction='received', data={'type': 'session.closed'}),
        ]
    )
    replay = ReplayWebSocket(cassette)
    await replay.send(json.dumps(close))
    assert [json.loads(await replay.recv()) for _ in range(2)] == [{'type': 'server.event'}, {'type': 'session.closed'}]
    # The recording itself is left as it was recorded.
    assert cassette.interactions[1] == CassetteMessage(direction='sent', data=close)

    # Nor for the idle audio recorded on the way to it, once the pump that would send it has stopped.
    silence = {'type': 'session.input_audio.append', 'audio': 'AAAA'}
    pumped = RealtimeCassette(
        interactions=[
            CassetteMessage(direction='sent', data=silence),
            CassetteMessage(direction='received', data={'type': 'server.event'}),
            CassetteMessage(direction='sent', data=silence),
            CassetteMessage(direction='sent', data=close),
            CassetteMessage(direction='received', data={'type': 'session.closed'}),
        ]
    )
    replay = ReplayWebSocket(pumped)
    replay.pumps_audio = True
    # While the pump runs, the close waits for it to send its recorded frame.
    with pytest.raises(AssertionError, match='did not match cassette at position 0'):
        await replay.send(json.dumps(close))
    replay = ReplayWebSocket(pumped)
    replay.pumps_audio = replay.pump_stopped = True
    await replay.send(json.dumps(close))
    assert [json.loads(await replay.recv()) for _ in range(2)] == [{'type': 'server.event'}, {'type': 'session.closed'}]
    assert replay.unsent() == []
    assert len(pumped.interactions) == 5

    # It never overtakes a close, nor turns into a send the recording doesn't have.
    stalled: list[list[RealtimeCassetteInteraction]] = [
        [CassetteMessage(direction='received', data={'type': 'server.event'})],
        [
            CassetteMessage(direction='received', data={'type': 'server.event'}),
            CassetteClose(code=1000, reason='', ok=True),
            CassetteMessage(direction='sent', data=close),
        ],
    ]
    for interactions in stalled:
        with pytest.raises(AssertionError, match='no matching recorded send'):
            await ReplayWebSocket(RealtimeCassette(interactions=interactions)).send(json.dumps(close))


@pytest.mark.parametrize(
    ('frame', 'is_audio'),
    [
        (_LIVE_MIC_FRAME, True),
        ({'type': 'input_audio_buffer.append', 'audio': 'AAAA'}, True),
        ({'realtime_input': {'audio': {'data': 'AAAA'}}}, True),
        ({'realtime_input': {'text': 'hi'}}, False),
        ({'type': 'response.create'}, False),
    ],
)
def test_is_audio_send(frame: dict[str, object], is_audio: bool) -> None:
    assert ws_cassettes._is_audio_send(frame) is is_audio  # pyright: ignore[reportPrivateUsage]


async def test_replay_close_is_noop() -> None:
    """Unit test: replay's `close()` accepts the websockets signature and does nothing."""
    replay = ReplayWebSocket(RealtimeCassette())
    await replay.close(1000, 'done')


async def test_recording_stamps_when_each_interaction_happened(tmp_path: Path) -> None:
    """Recording timestamps every interaction from the first one, and the stamps survive a dump/load round trip."""
    fake_ws = _FakeWebSocket([json.dumps({'type': 'server.event'}), ConnectionClosedOK(Close(1000, 'bye'), None)])
    cassette = RealtimeCassette()
    recording = RecordingWebSocket(fake_ws, cassette)
    await recording.send(json.dumps({'type': 'client.event'}))
    await asyncio.sleep(0.01)
    await recording.recv()
    with pytest.raises(ConnectionClosedOK):
        await recording.recv()

    stamps = [interaction.at for interaction in cassette.interactions]
    sent_at, received_at, closed_at = stamps
    assert sent_at == 0.0
    assert received_at is not None and received_at >= 0.01
    assert closed_at is not None and closed_at >= received_at

    path = tmp_path / 'cassette.yaml'
    cassette.dump(path)
    assert [interaction.at for interaction in RealtimeCassette.load(path).interactions] == stamps


def test_untimed_cassette_round_trips_without_timing(tmp_path: Path) -> None:
    """A cassette recorded before timing was captured loads and dumps without it, so replay treats it as before."""
    path = tmp_path / 'cassette.yaml'
    path.write_text(
        'version: 1\ninteractions:\n'
        '- kind: message\n  direction: received\n  data:\n    type: server.event\n'
        '- kind: close\n  code: 1000\n  ok: true\n',
        encoding='utf-8',
    )
    cassette = RealtimeCassette.load(path)
    assert [interaction.at for interaction in cassette.interactions] == [None, None]
    assert not ReplayWebSocket(cassette).timed

    cassette.dump(path)
    assert 'at:' not in path.read_text(encoding='utf-8')


async def test_replay_clock_reads_when_the_frame_being_handled_was_recorded() -> None:
    """`now()` moves to each inbound frame's recorded time as it is taken up, however fast replay runs."""
    replay = ReplayWebSocket(
        RealtimeCassette(
            interactions=[
                CassetteMessage(direction='received', data={'type': 'server.one'}, at=1.25),
                # Stamps only ever move the clock forward, and an unstamped frame leaves it be.
                CassetteMessage(direction='received', data={'type': 'server.two'}, at=1.0),
                CassetteMessage(direction='received', data={'type': 'server.three'}),
                CassetteMessage(direction='received', data={'type': 'server.four'}, at=2.5),
            ]
        )
    )
    assert replay.timed
    # Reading ahead doesn't move the clock: only taking a frame up does, in the order they were read.
    for _ in range(4):
        await replay.recv()
    assert replay.now() == 0.0
    clock: list[float] = []
    for _ in range(4):
        replay.begin_handling_frame()
        clock.append(replay.now())
    assert clock == [1.25, 1.25, 1.25, 2.5]


async def test_replay_clock_ignores_sends_that_overtake_the_frame_being_handled() -> None:
    """A send waiting on an inbound frame can go out before that frame is handled; the clock must not follow it.

    Otherwise the frame would be handled at the send's time rather than its own, and a silence measured
    from it would depend on which task asyncio happened to run first.
    """
    replay = ReplayWebSocket(
        RealtimeCassette(
            interactions=[
                CassetteMessage(direction='received', data={'type': 'server.one'}, at=0.0),
                CassetteMessage(direction='sent', data={'type': 'client.event'}, at=0.7),
                CassetteMessage(direction='received', data={'type': 'server.two'}, at=1.1),
                CassetteClose(code=1000, reason='', ok=True, at=9.0),
            ]
        )
    )
    send = asyncio.ensure_future(replay.send(json.dumps({'type': 'client.event'})))
    await asyncio.sleep(0)
    await replay.recv()
    await send  # the waiting send goes out before the frame it waited on is handled
    replay.begin_handling_frame()
    assert replay.now() == 0.0
    await replay.recv()
    with pytest.raises(ConnectionClosedOK):
        await replay.recv()
    replay.begin_handling_frame()
    assert replay.now() == 1.1


def test_timed_live_replay_runs_the_turn_clock_on_recorded_time() -> None:
    """GPT-Live's turn clock reads the replay's recorded time, and only for a timed GPT-Live replay."""
    real_clock = openai_live._now  # pyright: ignore[reportPrivateUsage]
    timed = RealtimeCassette(interactions=[CassetteMessage(direction='received', data={'type': 'x'}, at=3.0)])
    untimed = RealtimeCassette(interactions=[CassetteMessage(direction='received', data={'type': 'x'})])

    real_map_frame = openai_live.OpenAILiveConnection._map_frame  # pyright: ignore[reportPrivateUsage]
    with patched_ws_connect('openai_live', timed, 'replay'):
        replay = timed._replay  # pyright: ignore[reportPrivateUsage]
        assert replay is not None
        assert openai_live._now == replay.now  # pyright: ignore[reportPrivateUsage]
    assert openai_live._now is real_clock  # pyright: ignore[reportPrivateUsage]
    assert openai_live.OpenAILiveConnection._map_frame is real_map_frame  # pyright: ignore[reportPrivateUsage]

    # An untimed Live cassette, another provider's timed one, and a recording all keep the real clock.
    cases: list[tuple[ProviderName, RealtimeCassette, CassettePlan]] = [
        ('openai_live', untimed, 'replay'),
        ('openai', timed, 'replay'),
        ('openai_live', RealtimeCassette(), 'record'),
    ]
    for provider, cassette, plan in cases:
        with patched_ws_connect(provider, cassette, plan):
            assert openai_live._now is real_clock  # pyright: ignore[reportPrivateUsage]


async def test_live_turn_clock_moves_as_each_frame_is_mapped_not_read() -> None:
    """GPT-Live keeps its next read in flight while it handles a frame, so that read must not move the clock."""
    first = {'type': 'session.unknown_event', 'n': 1}
    second = {'type': 'session.unknown_event', 'n': 2}
    cassette = RealtimeCassette(
        interactions=[
            CassetteMessage(direction='received', data=first, at=0.5),
            CassetteMessage(direction='received', data=second, at=3.0),
        ]
    )
    with patched_ws_connect('openai_live', cassette, 'replay'):
        replay = cassette._replay  # pyright: ignore[reportPrivateUsage]
        assert replay is not None
        connection = openai_live.OpenAILiveConnection(cast(Any, replay))
        raw_first, raw_second = await replay.recv(), await replay.recv()
        assert connection._map_frame(raw_first) == []  # pyright: ignore[reportPrivateUsage]
        assert openai_live._now() == 0.5  # pyright: ignore[reportPrivateUsage]
        assert connection._map_frame(raw_second) == []  # pyright: ignore[reportPrivateUsage]
        assert openai_live._now() == 3.0  # pyright: ignore[reportPrivateUsage]


async def test_replay_holds_other_sends_behind_recorded_idle_audio() -> None:
    """A recorded frame of GPT-Live's idle audio is the pump's to send: another send waits for it to go out."""
    silence = {'type': 'session.input_audio.append', 'audio': 'AAAA'}
    context = {'type': 'session.commentary.append', 'delegation_id': None, 'content': 'hi'}
    replay = ReplayWebSocket(
        RealtimeCassette(
            interactions=[
                CassetteMessage(direction='sent', data=silence),
                CassetteMessage(direction='received', data={'type': 'server.event'}),
                CassetteMessage(direction='sent', data=context),
            ]
        )
    )
    replay.pumps_audio = True

    send_context = asyncio.create_task(replay.send(json.dumps(context)))
    await asyncio.sleep(0)  # the context send is waiting behind the silence
    assert not send_context.done()
    await replay.wait_for_pumped_audio_turn()
    await replay.send(json.dumps(silence))
    # A provider frame recorded after the silence is drained before the context send claims its slot.
    assert json.loads(await replay.recv()) == {'type': 'server.event'}
    await asyncio.wait_for(send_context, timeout=5)


async def test_the_idle_pump_waits_for_its_recorded_turn() -> None:
    """The pump sends nothing until the recording's next interaction is one of its frames."""
    replay = ReplayWebSocket(
        RealtimeCassette(
            interactions=[
                CassetteMessage(direction='received', data={'type': 'server.event'}),
                CassetteMessage(direction='sent', data={'type': 'session.input_audio.append', 'audio': 'AAAA'}),
            ]
        )
    )
    turn = asyncio.create_task(replay.wait_for_pumped_audio_turn())
    await asyncio.sleep(0)
    assert not turn.done()

    await replay.recv()
    await asyncio.wait_for(turn, timeout=5)
