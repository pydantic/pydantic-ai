---
description: "Stream PCM microphone audio, text and images into a Pydantic AI realtime session, play back the spoken reply, and show live captions and input transcription."
---

# Audio, images, and transcripts

A realtime session accepts live audio, text, and supported images while exposing separate views for
playback and captions. Use the high-level session views for media and transcripts; consume the main
[event stream](events.md) for tools, turn boundaries, reconnects, and errors.

## Audio wire contract

You send and receive raw audio samples; there is no container or codec in the live path.
[`send_audio()`][pydantic_ai.realtime.RealtimeSession.send_audio] accepts raw, signed 16-bit
little-endian mono PCM — a single chunk, or an async iterable of chunks (a microphone stream, a
WebSocket receive loop) that it forwards until the iterable ends, so a whole capture loop can be
one task. If the session is closed while consuming the iterable, that task returns cleanly as soon
as the source yields again, without sending that chunk. Cancel the task in application code if the
source can stall indefinitely. Sending a single chunk after close still raises
[`UserError`][pydantic_ai.exceptions.UserError].
[`stream_audio()`][pydantic_ai.realtime.RealtimeSession.stream_audio]
returns the same format. Capture at
[`session.audio_input_sample_rate`][pydantic_ai.realtime.RealtimeSession.audio_input_sample_rate]
and play at
[`session.audio_output_sample_rate`][pydantic_ai.realtime.RealtimeSession.audio_output_sample_rate];
input and output rates can differ.

Start with 100 ms input chunks to balance interactive cadence with per-chunk overhead, then tune for
your transport. The provider pages list their model-specific rates and constraints:
[OpenAI](openai.md#feature-support-and-limitations),
[Azure OpenAI](azure.md#feature-support-and-limitations),
[Google Gemini](gemini.md#feature-support-and-limitations),
[xAI](xai.md#feature-support-and-limitations), and
[ElevenLabs](elevenlabs.md#audio-formats).

For a complete microphone and speaker loop with bounded buffers, playback accounting, and clean
shutdown, use the [realtime voice assistant example](../examples/realtime-voice.md).

## Consuming audio and transcripts

Run media views alongside the main iterator:

```python
import asyncio
from collections.abc import AsyncIterator

from pydantic_ai import Agent
from pydantic_ai.messages import SpeechPart
from pydantic_ai.realtime import RealtimeTurnCompleteEvent

agent = Agent(instructions='You are a helpful voice assistant.')


async def play_audio(chunks: AsyncIterator[bytes]) -> None:
    async for chunk in chunks:
        ...  # Write the PCM16 chunk to your speaker or audio output stream.


async def show_transcripts(parts: AsyncIterator[SpeechPart]) -> None:
    async for part in parts:
        print(part.speaker, part.transcript)
        #> assistant Hello from the realtime assistant.


async def main():
    async with agent.realtime('{{ openai:realtime }}').session() as session:
        audio_task = asyncio.create_task(play_audio(session.stream_audio()))
        transcript_task = asyncio.create_task(show_transcripts(session.stream_transcripts()))
        async for event in session:
            if isinstance(event, RealtimeTurnCompleteEvent):
                break
        # Let the speaker consume every generated chunk before closing the session.
        await session.wait_for_playback()

    # Leaving the `async with` block closes the session, which ends every live view.
    await asyncio.gather(audio_task, transcript_task)
```

Each view is independently bounded; a consumer that falls too far behind drops its oldest item rather
than stalling tools, turn tracking, or other consumers. Models generate speech several times faster
than it plays, so a `stream_audio()` view buffers up to five minutes of audio: a speaker-paced loop
like `play_audio` above receives a long reply in full, well before it finishes playing it. A
`stream_transcripts()` view buffers up to 512 items.
A subscription begins when `stream_audio()` or `stream_transcripts()` is called, so a view handed to
a task with `asyncio.create_task` misses nothing while it waits for its first turn on the event loop,
up to its buffer bound. Call the method where the task is created and pass the iterator in, as
above: an `async for chunk in session.stream_audio()` inside the task body subscribes only once the
task first runs, so audio emitted before then is never seen.
An unconsumed view buffers up to its bound, dropping the oldest item when full, until it is collected.
[`close()`][pydantic_ai.realtime.RealtimeSession.close] discards pending items and ends every live
iterator; [`closed`][pydantic_ai.realtime.RealtimeSession.closed] reports the state.

If nothing is iterating the session, the session keeps the most recent 512 part delta events
(audio, transcript, and text) and the most recent 512 structural events for a late `async for`;
older ones are discarded. Discarding a part's start discards the rest of that part with it, so a late
iterator never receives a delta it cannot attach to a part. A failure parked for the consumer is
never discarded.

After a reply finishes generating, await
[`wait_for_playback()`][pydantic_ai.realtime.RealtimeSession.wait_for_playback] before closing the
session or opening the microphone. It returns once the single `stream_audio()` consumer has accounted
for all audio emitted so far: played, using the same one-chunk-lag accounting as
[`played_audio_bytes`][pydantic_ai.realtime.RealtimeSession.played_audio_bytes], or never played at
all — discarded by a barge-in or by the view's buffer overflowing, or emitted before the view
subscribed. It requires exactly one audio view and also returns if that view or the session closes.

### Live captions

For live captions, pass `delta=True` to
[`stream_transcripts()`][pydantic_ai.realtime.RealtimeSession.stream_transcripts]. Each
[`TranscriptUpdate`][pydantic_ai.realtime.TranscriptUpdate] includes the speaker, new delta, full
transcript so far, and an index identifying the turn. Replace a caption by index rather than blindly
appending, because speech recognition can revise earlier words:

```python
from pydantic_ai.realtime import RealtimeSession

bubbles: dict[int, tuple[str, str]] = {}


async def show_captions(session: RealtimeSession) -> None:
    async for update in session.stream_transcripts(delta=True):
        bubbles[update.index] = (update.speaker, update.transcript)
```

### Speech timestamps

To line the model's words up with its audio, such as revealing each word as it's spoken, turn on
[`output_speech_timestamps`][pydantic_ai.realtime.RealtimeModelSettings.output_speech_timestamps].
Each [`SpeechTimestamp`][pydantic_ai.messages.SpeechTimestamp] gives a piece of text with where it
starts in the audio of its speech part and how long it takes to say, in milliseconds. They stream as
[`SpeechPartDelta.timestamps`][pydantic_ai.messages.SpeechPartDelta.timestamps] on the part's `index`:

```python
from pydantic_ai.messages import PartDeltaEvent, SpeechPartDelta, SpeechTimestamp
from pydantic_ai.realtime import RealtimeSession

words: dict[int, list[SpeechTimestamp]] = {}


async def collect_words(session: RealtimeSession) -> None:
    async for event in session:
        if isinstance(event, PartDeltaEvent) and isinstance(event.delta, SpeechPartDelta):
            words.setdefault(event.index, []).extend(event.delta.timestamps or ())
```

The offsets count from the start of that part's own audio, like
[`SpeechPart.interrupted_at_ms`][pydantic_ai.messages.SpeechPart.interrupted_at_ms], so show a word once
the part has played up to its `start_ms`. They can arrive ahead of the audio they describe, so compare
them with your playback position rather than showing them as they come. Each `SpeechTimestamp`'s
`granularity` says whether it covers one `'word'` or a `'segment'` of several, and the model profile's
[`output_speech_timestamp_granularity`][pydantic_ai.realtime.RealtimeModelProfile.output_speech_timestamp_granularity]
says which a model reports.

The timestamps are also recorded on the [`SpeechPart`][pydantic_ai.messages.SpeechPart] in
[history](history.md), as its `timestamps`. When the user barges in, those starting at or after where
playback stopped are dropped, along with the speech they timed.

[Azure AI Voice Live](azure.md#speech-timestamps) and [ElevenLabs Agents](elevenlabs.md#speech-timestamps) time
each word, and [xAI Grok Voice](xai.md#speech-timestamps) each segment of a few words to a sentence; on other
models, the setting emits an
[`UnsupportedSettingWarning`][pydantic_ai.exceptions.UnsupportedSettingWarning] when the session opens.

## Input transcription

The shared `input_transcription_model` setting controls whether user speech reaches history as text:

| Value | Behavior |
| --- | --- |
| `'auto'` (default) | Uses the provider's recommended transcription path. |
| A model ID | Pins a dedicated transcription model on providers that support one. |
| `None` | Disables input transcription. |

OpenAI gpt-realtime, Azure OpenAI, and xAI use dedicated transcription models. OpenAI GPT-Live and
Eleven Realtime always transcribe and take no transcription model: `None` leaves transcription on, and
a pinned model ID is ignored. Gemini uses native transcription,
configured with `google_input_transcription`: a pinned model ID in the shared setting is ignored
(native transcription stays on), and only `None` turns it off. ElevenLabs Agents and Fish Audio Agents transcribe with the ASR
configured on the agent, which their pipelines need to answer: the setting is ignored, and `None` leaves
transcription on. Provider-specific defaults and
deployment constraints live on the provider pages.

The user transcript is a separate transcription pass, not a readout of what the realtime model
heard directly from the audio. It can be less accurate or simply differ, so treat it as a caption
and history record rather than ground truth for why the model responded as it did.

Disabling transcription changes what a spoken turn contributes to history, replay, and text-agent
handoff; see [History and handoff](history.md#retaining-audio) before relying on it. A
[WebRTC sideband](deployment.md#browser-webrtc-server-sideband) receives no audio bytes to retain, so without input
transcription its user turns contain no spoken text.

## Images

Beyond audio and text, a session accepts the same image content as
[multimodal input](../input.md#image-input) to a standard run. Send an image as context with
[`send()`][pydantic_ai.realtime.RealtimeSession.send]. An image does not trigger a response by
itself; the model uses it on the next voice, text, or manually-created turn. Pass `respond=True` to
ask for a response to the image; see [Text turns](turns.md#text-turns) for the `respond` behavior.

```python
from pydantic_ai import BinaryContent


async def send_image(session):
    jpeg_bytes = b'...'
    await session.send(BinaryContent(data=jpeg_bytes, media_type='image/jpeg'))
```

Streaming images continuously approximates live video: the
[camera example](../examples/realtime-camera.md) sends one camera frame per second alongside
microphone audio. For continuous streams like that, use the session's image-retention controls to
bound local history; they do not change which frames the provider receives. See
[Retaining images](history.md#retaining-images). Gemini-specific live-video settings belong on the
[Gemini provider page](gemini.md#settings).

A model whose profile reports
[`image_input_requires_response`][pydantic_ai.realtime.RealtimeModelProfile.image_input_requires_response]
takes an image only with `respond=True`, and a context-only image raises. OpenAI GPT-Live works this way,
because only its delegated backend sees images; see [Images go to the backend](openai.md#images-go-to-the-backend).

## Edge cases

- Audio and transcript iterators deliberately drop old buffered items when consumers fall behind
  their bound (five minutes of audio, or 512 transcript items).
  [Logfire attributes](observability.md#logfire-instrumentation) report those drops.
- Session failures have different propagation paths when only these views are consumed; see
  [Errors](lifecycle.md#errors).
- Provider speech/interruption signals differ. Use the profile flags and the
  [turns guide](turns.md#barge-in) rather than branching on provider names.
