---
description: "Control turn-taking in Pydantic AI realtime voice agents: voice activity detection (VAD), barge-in when the user talks over the model, and push-to-talk."
---

# Turns and interruptions

Realtime providers normally use voice activity detection (VAD) to decide when the user starts and
stops speaking and when the model should respond. Pydantic AI exposes a shared configuration for
portable behavior, explicit interruption for providers that support it, and manual turn control for
push-to-talk applications.

## Automatic turn detection

Automatic detection is enabled by default. Configure common behavior with
[`TurnDetection`][pydantic_ai.realtime.TurnDetection]: `sensitivity` maps to the closest provider
control, while `prefix_padding_ms` and `silence_duration_ms` pass through where supported.

```python
from pydantic_ai.realtime.openai import OpenAIRealtimeModel, OpenAIRealtimeModelSettings

settings = OpenAIRealtimeModelSettings(
    turn_detection={'sensitivity': 'high', 'silence_duration_ms': 400}
)
model = OpenAIRealtimeModel('{{ openai:realtime.name }}', settings=settings)
```

ElevenLabs Agents, Fish Audio Agents, and OpenAI GPT-Live own turn-taking server-side, so they ignore a `TurnDetection`'s
knobs, and `turn_detection=False` raises [`UserError`][pydantic_ai.exceptions.UserError] before connecting.

Use provider-specific settings only when the shared controls are insufficient:
`openai_turn_detection`, `xai_turn_detection`, and `google_vad` fully override `turn_detection`.
Their accepted values, defaults, and limitations are documented on the
[OpenAI](openai.md#gpt-realtime-settings), [Azure OpenAI](azure.md#settings),
[Google Gemini](gemini.md#settings), and [xAI](xai.md#settings) pages.

## Text turns

Sending a string creates a complete user turn and asks the model to reply:

```python
from pydantic_ai import BinaryImage
from pydantic_ai.realtime import RealtimeSession


async def send_turns(session: RealtimeSession, image: BinaryImage) -> None:
    await session.send('Greet the visitor.')

    # Add context for a later voice or text turn without asking for a reply.
    await session.send('The visitor is called Ada.', respond=False)

    # Show an image and ask for a reply in one operation.
    await session.send(image, respond=True)
```

Images are context-only by default. Asking for a response to an image requires a model that supports
manual turn control, except on OpenAI GPT-Live, which takes an image only with `respond=True` (see
[Images](audio.md#images)).

Do not call `create_response()` after `send('...')`: the text turn already asks for a response, so
the pair asks twice and can make the model say the same thing twice.

When a reply is already in flight, OpenAI-protocol providers queue the text turn and answer it next,
as does Gemini 2.5. Gemini 3.1 instead interrupts the reply in flight, emits a
[`RealtimeResponseInterruptedEvent`][pydantic_ai.realtime.RealtimeResponseInterruptedEvent], records
the partial reply as interrupted, and answers the new text turn.

## System prompts

A [`SystemPromptPart`][pydantic_ai.messages.SystemPromptPart] sent mid-session is a note from your
application rather than something the user said: that a caller has been verified, say, or what a
background check found. Send it with `respond=False` to inform the model's next replies without asking
for one now, or with the default `respond=True` to have the model act on it right away:

```python
from pydantic_ai import SystemPromptPart
from pydantic_ai.realtime import RealtimeSession


async def caller_verified(session: RealtimeSession) -> None:
    await session.send(
        SystemPromptPart('The caller has been verified as the account holder, Jamie. Address them by name.'),
        respond=False,
    )
```

Each provider gets it on the channel it has for the operator's own text, so the model weighs it as
instructions and doesn't later credit the user with it. The model profile's
[`supports_system_messages`][pydantic_ai.realtime.RealtimeModelProfile.supports_system_messages] flag says
whether that channel is a system message the model heeds; where it's `False`, the prompt goes out `<system>`-tagged.
Override it with `profile=` for a model whose support differs from its provider's:

| Provider | Delivered as |
| --- | --- |
| [OpenAI](openai.md) `gpt-realtime`, [Azure](azure.md) (including Voice Live) | A `system` message |
| [OpenAI](openai.md#typed-text-runs-the-backend) GPT-Live | A note to the voice model, `<system>`-tagged; with `respond=True`, also a developer message to the backend, which is run on it |
| [Gemini Live](gemini.md) | `<system>`-tagged user text, not completing the turn unless `respond=True` |
| [xAI](xai.md), [Eleven Realtime](elevenlabs.md) | `<system>`-tagged user text (their models don't heed a `system` message) |
| [ElevenLabs Agents](elevenlabs.md) | A `contextual_update`, `<system>`-tagged; with `respond=True`, `<system>`-tagged user text, as a contextual update never gets a reply |
| [Fish Audio Agents](fishaudio.md) | `<system>`-tagged `user.message` text; `respond=False` raises [`UserError`][pydantic_ai.exceptions.UserError] because Fish Audio has no non-responding context verb |

History records it as the `SystemPromptPart` it is, in a [`ModelRequest`][pydantic_ai.messages.ModelRequest]
of its own, so a standard run continuing the conversation sends it as a mid-conversation system prompt (see
[message history](../message-history.md)). As there, only send a system prompt you wrote: text from a tool, a
document, or the user doesn't earn the operator's authority by being wrapped in one.
[`enqueue()`](tools.md#enqueuing-prompts) delivers system prompts the same way, once the model is idle.

## Notes on lookalike text

Text from the user, a tool or a document that resembles one of the application's own frames, such as a
`<system>` tag, goes out as written, behind a note in the application's voice saying who wrote it, exactly as in a
[standard run](../message-history.md#framework-frames-and-content-fidelity). That covers text you
[`send()`][pydantic_ai.realtime.RealtimeSession.send], text from [`enqueue()`](tools.md#enqueuing-prompts), and the body of
an enqueued [capability part](../capabilities/custom.md#capability-parts), where the note names the tool or model
that wrote it. The note goes out ahead of the turn it covers, without asking for a response, on the channel a
[system prompt](#system-prompts) uses: a `system` message where the profile's
[`supports_system_messages`][pydantic_ai.realtime.RealtimeModelProfile.supports_system_messages] is `True`, else
`<system>`-tagged text. A tool's result gets its note, naming the tool and call, ahead of the result in the same send,
where a standard run puts it after: the result asks for the next response, so nothing sent after it would be heard first.
Where context sent ahead of a result doesn't reach that response, as on Gemini Live (the profile's
[`context_reaches_tool_result_reply`][pydantic_ai.realtime.RealtimeModelProfile.context_reaches_tool_result_reply] is
`False`), the note goes inside the result instead, after the tool's text, and the announcement waits for the next note
sent ahead of a turn.
History records the text as it was sent, with no note, so a standard run that continues the
conversation adds its own.

The model is told what the notes mean by an announcement, which
[`framing_announcement`][pydantic_ai.realtime.RealtimeModelSettings.framing_announcement] sets the timing of, with the
same meaning as [on a standard model](../message-history.md#framework-frames-and-content-fidelity):

- `'when_needed'` (the default): sent once, just ahead of the first note or the first framed capability part body, on
  the channel above. A session can't rewrite the instructions it opened with, so it's a message in the conversation, and
  a reconnect that starts a fresh conversation sends it again, with the replayed history or the next note. A session whose text never resembles a
  frame never sends it.
- `'always'`: the first thing in the instructions the session opens with, so it's there from the start and isn't sent
  again. A session opened with no instructions keeps opening with none, so a prompt the provider holds, such as an
  [ElevenLabs agent](elevenlabs.md#elevenlabs-agents)'s, isn't replaced by the announcement alone: it's sent as for `'when_needed'`. On a GPT-Live WebRTC call, whose attached
  session can't apply instructions, a seeded history with notes opens with the announcement instead, in the offer and the
  attached session alike.
- `'never'`: not sent. The notes still go out.

| Provider | Notes and the announcement |
| --- | --- |
| [OpenAI](openai.md) `gpt-realtime`, [Azure](azure.md) (including Voice Live) | `system` messages |
| [OpenAI](openai.md#typed-text-runs-the-backend) GPT-Live | Developer-role items, which go to the backend. The voice model doesn't see the notes or the announcement ([#16979](https://github.com/pydantic/pydantic-ai/issues/16979)) |
| [Gemini Live](gemini.md) | `<system>`-tagged user turns that don't complete the turn. A tool result's note goes inside the function response, after the tool's text |
| [xAI](xai.md), [Eleven Realtime](elevenlabs.md) | `<system>`-tagged user text |
| [ElevenLabs Agents](elevenlabs.md) | `<system>`-tagged contextual updates |

The history you [seed a session](history.md#seeding-a-session) with, and the history a reconnect replays, get the same
notes on the same channels: ahead of the user's text or a capability part's body, and right after a tool result. With
`'when_needed'`, the announcement goes into that history ahead of the first note, and isn't sent again for later ones.
Neither is added to the history the session records. A capability part whose body is
[structured content][pydantic_ai.messages.StructuredContent] also has its framing tags escaped as `&lt;` in what the
model is sent, because a note can't say who wrote a tag inside it.

!!! warning "Notes are best effort"
    Whether a model acts on these notes varies by model. In our testing, Grok Voice received them in seeded history but
    didn't reliably act on them, so don't rely on them there. Keep seeded history to content its participants may read,
    and authorize tools against trusted [dependencies](../dependencies.md), not against what the conversation says.

## Muting the microphone

With server VAD, muting must preserve the audio stream. Simply stopping audio frames can leave the
provider's current speech segment open indefinitely, so keep sending zero-valued PCM16 frames at the
normal cadence while muted. If you use [manual turn control](#push-to-talk), stop sending instead and
call [`clear_audio()`][pydantic_ai.realtime.RealtimeSession.clear_audio] to discard the partial input.

Server VAD recognizes speech, not arbitrary signal energy. A pure tone may never start a speech
segment, so use recorded speech rather than tones when testing turn detection.

## Barge-in

With server-side turn detection, providers interrupt the model when they detect new user speech.
What remains is the local half of the problem: audio already queued for playback that the user
will never hear, and a provider-side transcript that would otherwise record unheard words.

When playback drains the session's single
[`stream_audio()`][pydantic_ai.realtime.RealtimeSession.stream_audio] iterator — writing each
chunk to the device before pulling the next — the session can handle that half itself. Pass
`handle_barge_in=True` when opening the session:

```python
import asyncio
from collections.abc import AsyncIterator

from pydantic_ai import Agent

agent = Agent(instructions='You are a helpful voice assistant.')


async def play_audio(chunks: AsyncIterator[bytes]) -> None:
    async for chunk in chunks:
        ...  # write the chunk to your speaker, waiting until the device consumed it


async def main():
    realtime = agent.realtime('{{ openai:realtime }}')
    async with realtime.session(handle_barge_in=True) as session:
        playback = asyncio.create_task(play_audio(session.stream_audio()))
        ...  # stream the microphone and handle events; barge-in is handled for you
    await playback  # the audio view ends once the session has closed
```

When the user speaks over the model, the session discards the buffered audio the user will never
hear, truncates the provider's transcript to what was actually played, and cancels the response —
doing nothing when the previous reply was heard in full, since the speech-start signal also fires
on ordinary user turns. A reply that has not reached its first audio chunk is still stopped, so
speaking over the model's thinking time works like speaking over its voice. Provider differences
are absorbed: on a model without output truncation
(xAI) the response is cancelled without sending the provider a truncation point (history still
records where playback stopped), and when the provider interrupts
itself without reporting speech onset (Gemini, ElevenLabs Agents) only the local flush is performed. The events still
reach your iterator, already handled — react to them for UI state or to flush your audio layer's
own in-flight block, the one buffer the session cannot reach. The truncation point is the last
chunk boundary the device reached, so it attributes at most one chunk less than was really heard,
never more. Without that single iterator — no `stream_audio()` consumer, or several — there is no
playback position to attribute, and the flag stands down in favour of the manual paths below.

As an alternative, handle barge-in yourself. The signals: providers whose profile declares
[`emits_input_speech_events`][pydantic_ai.realtime.RealtimeModelProfile.emits_input_speech_events]
(OpenAI gpt-realtime, Azure OpenAI, xAI, and Eleven Realtime) emit
[`RealtimeInputSpeechStartEvent`][pydantic_ai.realtime.RealtimeInputSpeechStartEvent] when user speech begins.
Gemini and ElevenLabs Agents emit [`RealtimeResponseInterruptedEvent`][pydantic_ai.realtime.RealtimeResponseInterruptedEvent]
when they interrupt model output instead; OpenAI GPT-Live reports neither, and Fish Audio Agents emits no
server-side voice barge-in event. Read the flag rather than
waiting on an event a provider never sends.

While playback keeps the single device-paced iterator, staying in control of the trigger costs one
line: the session still tracks the playback position for you, as
[`played_audio_bytes`][pydantic_ai.realtime.RealtimeSession.played_audio_bytes] (a chunk counts as
played once the consumer comes back for the next one), and passing it to
[`interrupt(played_bytes=...)`][pydantic_ai.realtime.RealtimeSession.interrupt] gets the same
flush-attribute-truncate-cancel treatment as `handle_barge_in=True`:

```python
import asyncio
from collections.abc import AsyncIterator

from pydantic_ai.realtime import RealtimeInputSpeechStartEvent, RealtimeSession


async def conversation(session: RealtimeSession) -> None:
    async def play_audio(chunks: AsyncIterator[bytes]) -> None:
        async for chunk in chunks:
            ...  # write the chunk to your speaker, waiting until the device consumed it

    playback = asyncio.create_task(play_audio(session.stream_audio()))
    async for event in session:
        if isinstance(event, RealtimeInputSpeechStartEvent):
            await session.interrupt(played_bytes=session.played_audio_bytes)
    playback.cancel()
```

A playback loop that instead buffers ahead of the device makes `played_audio_bytes` read too far —
count actual device consumption yourself and pass that. This handler covers the providers that
report speech onset; on Gemini, which interrupts itself and leaves only the local flush to do,
prefer `handle_barge_in=True`, which performs that flush for you.

Interrupting between the provider's speech onset and the start of its next response sends only the
truncation on the models whose own turn detection cancels the response being spoken over (OpenAI
and Azure OpenAI by default, and xAI): a second, client-side cancel racing the provider's can be
applied to the *next* response and silence the reply to the barge-in. This holds for every form of
`interrupt()`. An interruption you raise outside that window — a stop button, a tool cutting the
model off — still cancels, since nothing else is stopping it.

Finally, when playback doesn't drain a single session-long `stream_audio()` iterator — several
consumers, a playback layer that buffers ahead of the device, or a transport where the session
never touches the audio — keep your own accounting and pass `played_ms` (or nothing). `Speaker`
here stands in for your playback layer — anything that can report and flush buffered audio:

```python
from typing import Protocol

from pydantic_ai.realtime import RealtimeInputSpeechStartEvent, RealtimeSession


class Speaker(Protocol):
    def has_unplayed_audio(self) -> bool: ...
    def flush(self) -> None: ...
    def played_ms(self) -> int: ...


async def handle_events(session: RealtimeSession, speaker: Speaker):
    async for event in session:
        if isinstance(event, RealtimeInputSpeechStartEvent) and speaker.has_unplayed_audio():
            speaker.flush()
            if session.profile.get('supports_output_truncation', False):
                await session.interrupt(played_ms=speaker.played_ms())
            elif session.profile.get('supports_interruption', False):
                await session.interrupt()
```

With `played_ms`, all of the session-side conveniences above are yours to reimplement: track
unplayed audio before interrupting, and flush buffered playback yourself — `interrupt()` with
`played_ms` never flushes.

On a [WebRTC sideband](deployment.md#browser-webrtc-server-sideband) there is a third buffer between those two: the
provider generates audio well ahead of playback and keeps streaming what it already produced, so
stopping the model is not enough to stop the voice. On gpt-realtime and Azure OpenAI, `interrupt()`
drops that outbound buffer too, which is what actually ends the turn for the listener. GPT-Live
handles barge-in itself and doesn't support `interrupt()`. The browser still owns its own playback
buffer and should flush it on barge-in, as above.

History records a known cutoff on
[`SpeechPart.interrupted_at_ms`][pydantic_ai.messages.SpeechPart.interrupted_at_ms] and marks the
response state as interrupted. When this history is sent to a text model, Pydantic AI adds a readable
interruption note to the prepared request without modifying stored history.

Models generate audio several times faster than it plays, so the reply the user speaks over has
usually finished generating already. With `played_bytes` (or `handle_barge_in=True`), on a model whose
profile sets `supports_output_truncation`, the session still truncates the provider's copy of that reply
where playback stopped. Any reply generated after it, which the user never heard, is truncated at 0. The
model then doesn't take either as heard. On a model without output truncation (xAI), the provider keeps
its whole copy, so the model may take a reply as heard in full, but history still records the cut.

History records each of those replies the same way as one cut off while it was being generated: as
interrupted, with `interrupted_at_ms` on the speech part that was cut. A message you already have is never
edited: a later snapshot holds an interrupted copy at the same position (see
[History](history.md#transcription-and-history-edge-cases)). The transcript stays what the model
generated, as most providers don't report which words were heard. ElevenLabs does, and with it the
transcript becomes what was heard (see [ElevenLabs](elevenlabs.md#provider-specific-quirks)). The
[readable interruption note](history.md#handing-off-to-a-text-agent) is what tells a later model where the
listener stopped.

With `played_ms`, the session can't tell which reply the position belongs to once it has finished, so a
finished reply is neither truncated nor recorded as cut.

## Speaking first

Send a text turn to have the agent open the conversation, with playback already running. Wait for
the greeting's finalized [`SpeechPart`][pydantic_ai.messages.SpeechPart], which arrives once it has
been generated, then let your playback loop drain before opening the microphone. A fixed sleep tells
you neither.

```python
import asyncio
from collections.abc import AsyncIterator

from pydantic_ai import Agent
from pydantic_ai.messages import PartEndEvent, SpeechPart

agent = Agent(instructions='You are a welcoming museum guide.')


async def play_audio(chunks: AsyncIterator[bytes]) -> None:
    async for chunk in chunks:
        ...  # Write the PCM16 chunk to your speaker or audio output stream.


async def main():
    async with agent.realtime('{{ openai:realtime }}').session() as session:
        playback = asyncio.create_task(play_audio(session.stream_audio()))
        await session.send('Greet the visitor.')
        async for event in session:
            if isinstance(event, PartEndEvent) and isinstance(event.part, SpeechPart):
                if event.part.speaker == 'assistant':
                    break
        await session.wait_for_playback()
        ...  # open the microphone and start sending audio
    await playback  # the audio view ends once the session has closed
```

With manual turn control, [`create_response()`][pydantic_ai.realtime.RealtimeSession.create_response]
can request the greeting without adding a text turn. If a response is already active, the request is
held until that response completes and is dropped if the user barges in, so returning from
`create_response()` does not mean speech has started.
A held `create_response()` always goes out, even if nothing joined the conversation since the last response was
requested (unlike [the automatic reply to tool results](tools.md#concurrent-tool-execution)).

Server VAD enables `interrupt_response` by default, so any detected speech cancels a greeting in flight. This
includes speaker echo and microphone transients while the audio path opens. Until the greeting has
played, mute microphone capture while continuing to send digital-silence frames as described in
[Muting the microphone](#muting-the-microphone).

## Push-to-talk

Disable automatic detection with `turn_detection=False` on models whose profile declares
`supports_manual_turn_control`. Stream audio, call
[`commit_audio()`][pydantic_ai.realtime.RealtimeSession.commit_audio] to end the user turn, then
[`create_response()`][pydantic_ai.realtime.RealtimeSession.create_response]. The explicit
`create_response()` call is needed because with turn detection off, committing the buffer only
finalizes the user's input; nothing triggers a reply until you ask for one. Use
[`clear_audio()`][pydantic_ai.realtime.RealtimeSession.clear_audio] to discard uncommitted input.

```python
from pydantic_ai import Agent
from pydantic_ai.realtime.openai import OpenAIRealtimeModel, OpenAIRealtimeModelSettings

agent = Agent()
model = OpenAIRealtimeModel(
    '{{ openai:realtime.name }}', settings=OpenAIRealtimeModelSettings(turn_detection=False)
)


async def main():
    async with agent.realtime(model).session() as session:
        await session.send_audio(b'...')
        await session.commit_audio()
        await session.create_response()
```

Gemini, ElevenLabs Agents, Fish Audio Agents, and OpenAI GPT-Live do not expose manual turn verbs through Pydantic AI;
`turn_detection=False` raises [`UserError`][pydantic_ai.exceptions.UserError] before connecting.

## Checking what the model supports

These are [*model profile*](../models/overview.md#inspecting-a-models-profile) flags describing
what a provider connection can do — not to be confused with
[capabilities](../capabilities/overview.md), which add behavior to an agent. Branch on
[`RealtimeModelProfile`][pydantic_ai.realtime.RealtimeModelProfile] rather than provider names:

| Profile flag | Gates |
| --- | --- |
| `supports_manual_turn_control` | `commit_audio()`, `clear_audio()`, and `create_response()` |
| `supports_interruption` | `interrupt()` |
| `supports_output_truncation` | `interrupt(played_ms=...)` |
| `supports_system_messages` | Whether a [system prompt](#system-prompts) goes out on the provider's channel for the operator's own text, rather than `<system>`-tagged |
| [`supports_context_input`][pydantic_ai.realtime.RealtimeModelProfile.supports_context_input] | Whether `send(..., respond=False)` and mid-session instruction changes are deliverable; when `False`, `respond=False` raises [`UserError`][pydantic_ai.exceptions.UserError] and instruction changes warn and keep the opening instructions |

Calling an unsupported method raises [`UserError`][pydantic_ai.exceptions.UserError] before a
control message is sent. Current provider support is summarized on each provider page.

## Edge cases

- Push-to-talk silence usually means `commit_audio()` or `create_response()` was omitted.
- If playback triggers speech detection, add echo cancellation in the device or WebRTC layer and
  flush playback promptly on real barge-in.
