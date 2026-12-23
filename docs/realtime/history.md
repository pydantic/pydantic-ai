---
description: "Start Pydantic AI voice sessions from earlier text or voice history, continue them later, or hand the conversation to a text model for summaries and extraction."
---

# History and handoff

A realtime session builds the same [`ModelMessage`][pydantic_ai.messages.ModelMessage] history as a
standard agent run — see [Messages and chat history](../message-history.md). Voice conversations
can start from earlier text or voice history, continue in a new realtime session, or hand off to a
text model for summarization, extraction, and follow-up.

Spoken turns use [`SpeechPart`][pydantic_ai.messages.SpeechPart]; text, images, and tools retain the
ordinary [`ModelRequest`][pydantic_ai.messages.ModelRequest] and
[`ModelResponse`][pydantic_ai.messages.ModelResponse] shape.

## Reading session history

The session exposes copy-on-read snapshots:

| Method | Returns |
| --- | --- |
| [`all_messages()`][pydantic_ai.realtime.RealtimeSession.all_messages] | Seeded history plus messages recorded during this session. |
| [`new_messages()`][pydantic_ai.realtime.RealtimeSession.new_messages] | Only messages recorded during this session. |

As in a standard run, a session started without `message_history` records the agent's
[system prompts](../agent.md#system-prompts) first, as a `ModelRequest` of
[`SystemPromptPart`][pydantic_ai.messages.SystemPromptPart]s, so they carry over when the history is
handed off or used to seed another session. The model receives them as part of the session instructions.
A [system prompt sent mid-session](turns.md#system-prompts) is recorded where it was sent, in a request of
its own, and a reconnect that replays the conversation replays it there as `<system>`-tagged text. So is a
[change to the instructions](capabilities.md#instructions-that-change), recorded as the
[`InstructionDeltaPart`][pydantic_ai.messages.InstructionDeltaPart] it is.

With [`output_speech_timestamps`](audio.md#speech-timestamps) on, the model's speech parts also record
when each word or segment was heard, as [`SpeechPart.timestamps`][pydantic_ai.messages.SpeechPart.timestamps]. A
text agent the history is [handed off](#handing-off-to-a-text-agent) to sees only the transcript.

## Seeding a session

Pass `message_history=` to seed a new session. Replayable text, speech transcripts, thinking text,
tool rounds, and supported images are projected into provider conversation items.
[History processors](../message-history.md#processing-message-history) run once over the history before
it's seeded; see [Capabilities and hooks](capabilities.md#processing-seeded-history).

Seeded history is trusted server-side state, as in a standard run: sanitize history a client supplied before
seeding with it. A browser on a
[WebRTC call](deployment.md#browser-webrtc-server-sideband) can read the whole conversation,
seeded tool results included, so seed a call only with history its participants may read.

```python
from pydantic_ai import Agent

voice = Agent(instructions='You are a helpful voice assistant.')


async def main(prior_history=()):
    async with voice.realtime(
        '{{ openai:realtime }}',
        message_history=prior_history,
    ).session() as session:
        await session.send('Continue where we left off.')
```

To continue a text run's conversation, pass its
[`conversation`][pydantic_ai.agent.AgentRunResult.conversation] as `conversation=` instead. It seeds the
history and also carries the running [`usage`][pydantic_ai.usage.RunUsage] and the `conversation_id`, so
[usage limits](../agent.md#usage-limits) keep counting across the handoff and the session correlates with the run
in telemetry. Going the other way, [`session.conversation`][pydantic_ai.realtime.RealtimeSession.conversation]
is the bundle to hand to the next text run.

Seeded tool calls and results are replayed as native function calls where the provider's protocol
permits, and as readable text where it doesn't. Thinking signatures and provider-native execution
metadata are omitted because they belong to the session that produced them.

Content-less speech parts are skipped because they carry no replayable content. Unsupported content
raises [`UserError`][pydantic_ai.exceptions.UserError] instead of being silently dropped. Video,
documents, uploaded-file references, and model-generated files cannot be seeded.

!!! warning "Seeded history is trusted"
    As in a standard run, `message_history` is treated as trusted server-side state: the system
    prompt it opens with goes into the session instructions ahead of the agent's own (later system
    prompts are replayed in place as `<system>`-tagged text), and its image URLs are downloaded by
    your server according to the [download settings](../input.md#user-side-download-vs-direct-file-url)
    each URL carries. Request-level [`instructions`][pydantic_ai.messages.ModelRequest.instructions] on
    seeded history are ignored in favor of the agent's own.
    If the history came from a browser or another untrusted client, pass it through
    [`sanitize_messages`][pydantic_ai.messages.sanitize_messages] before seeding the session; see
    [Loading untrusted history](../message-history.md#loading-untrusted-history).

Speech transcripts are preferred over retained audio. Where no transcript exists, retained user
audio is replayed on models whose profile sets `supports_seeding_audio`, as long as it was recorded
at the model's input sample rate. Assistant speech always needs a transcript for seeding, and an
interrupted one is seeded with the same interruption note a [text handoff](#handing-off-to-a-text-agent)
gets, so the model knows the user didn't hear all of it. Check
`supports_session_seeding`, `supports_seeding_images`, and `supports_seeding_audio` on the
[`RealtimeModelProfile`][pydantic_ai.realtime.RealtimeModelProfile] (see
[Provider support](overview.md#provider-support) for how profiles resolve) before constructing
portable flows.

## Handing off to a text agent

Pass the session snapshot directly to [`Agent.run()`][pydantic_ai.agent.AbstractAgent.run]:

```python
from pydantic_ai import Agent
from pydantic_ai.realtime import RealtimeTurnCompleteEvent

voice = Agent(instructions='You are a helpful voice assistant.')
notetaker = Agent('{{ openai:medium }}', instructions='Summarize the conversation as bullet points.')


async def main():
    async with voice.realtime('{{ openai:realtime }}').session() as session:
        await session.send('Please remind me to book a train tomorrow.')
        async for event in session:
            if isinstance(event, RealtimeTurnCompleteEvent):
                break

    result = await notetaker.run(
        'Summarize the conversation.', message_history=session.all_messages()
    )
    print(result.output)
    #> - Book a train tomorrow.
```

Retained user audio is forwarded to standard models whose profile supports audio input; other models
receive the transcript. Assistant speech is always handed off as transcript text. Interrupted
assistant turns receive a readable interruption note (such as `[Interrupted after 1200 ms]`) when Pydantic
AI prepares the text-model request, and when they are seeded into a realtime session or replayed into one
after a reconnect.

For structured work that must finish while the call remains open, expose a delegated text agent as
a [realtime function tool](tools.md#delegating-work-during-a-call).

## Context window

[`RealtimeSession.context_window_used`][pydantic_ai.realtime.RealtimeSession.context_window_used]
reports the fraction of the model's context window in use, and
[`RunContext.context_window_used`][pydantic_ai.tools.RunContext.context_window_used] returns the same
value inside a session's tools and hooks. Where the provider reports the fraction itself, the session
keeps the latest value; otherwise it is computed as in a standard run, from the latest response's
token usage over the model's
[`context_window`][pydantic_ai.realtime.RealtimeModelProfile.context_window]:

| Provider | Source |
| --- | --- |
| OpenAI | GPT-Live: reported by Live. gpt-realtime: latest response's `total_tokens` over the context window, when the window is known |
| Azure OpenAI, Gemini Live | Latest response's `total_tokens` over the context window, when the window is known |
| xAI Grok Voice | `None`: a response's usage counts only the input it added, not the whole conversation |
| ElevenLabs Agents | The agent's `context_usage` report: `context_tokens` over `context_limit_tokens`, once per reply, and only with `context_usage` in the agent's `client_events` |
| Fish Audio Agents | `None`: Fish Audio does not stream token usage or context-window utilization over LiveKit |

The value is `None` until it can be calculated, and it can go down during a session: providers
compact or truncate the conversation server-side as it grows, and none of them report when that
happens. To control how the provider manages a long conversation, use
[`openai_truncation`](openai.md#gpt-realtime-settings) on OpenAI gpt-realtime and Azure OpenAI or
[`google_context_compression`](gemini.md#settings) on Gemini. To carry a long conversation on
elsewhere, [hand it off to a text agent](#handing-off-to-a-text-agent) or seed a new session with a
summary.

## Retaining audio

By default, only transcripts are retained and `SpeechPart.audio` is `None`. Pass `audio_retention=`
to [`session()`][pydantic_ai.agent.AgentRealtime.session] to retain finalized WAV audio in history:

| [`AudioRetention`][pydantic_ai.realtime.AudioRetention] value | Retains |
| --- | --- |
| `'transcript_only'` (default) | Transcripts only |
| `'input_audio'` | User audio |
| `'output_audio'` | Model audio |
| `'all'` | Both sides' audio |

Retention affects history only. Live input and output remain raw PCM16; finalized retained audio is
wrapped in a WAV container.

Retained audio is bounded the same way as [retained images](#retaining-images). Pass
`retain_audio_max_seconds=` to [`session()`][pydantic_ai.agent.AgentRealtime.session] to set how many
seconds of audio the session keeps, counting both speakers and the turns still being spoken. It
defaults to `1800` (30 minutes, about 86 MB at 24 kHz) and evicts the oldest retained audio when the
budget is reached: that turn's `SpeechPart` keeps its transcript and its `audio` becomes `None`, so the
history stays valid to [hand off](#handing-off-to-a-text-agent) or seed a session with. A single turn
longer than the budget keeps only its most recent audio. Set it to `0` to retain none or `None` to
remove the bound. Like the image settings, this bounds local history, not provider context: the
provider still receives all of the audio. Audio in the `message_history` you seed a session with is
kept as given; the budget covers only the audio the session retains itself. Events the session hasn't
delivered to your app yet, such as a queued [`PartEndEvent`][pydantic_ai.messages.PartEndEvent] or a part
waiting in a [`stream_transcripts()`][pydantic_ai.realtime.RealtimeSession.stream_transcripts] view, keep
their part's audio until they are consumed.

Retained audio is kept in the history
[`all_messages()`][pydantic_ai.realtime.RealtimeSession.all_messages] returns, on every provider, and in what is built
from it: the conversation a tool sees as [`RunContext.messages`][pydantic_ai.tools.RunContext.messages], and the input
and output recorded on each response's [span](observability.md).

Input retention follows provider-reported boundaries rather than locally trimming speech. OpenAI
gpt-realtime, Azure OpenAI, xAI, and Eleven Realtime normally retain microphone input between reported
speech-end boundaries. Gemini Live, GPT-Live, ElevenLabs Agents, and Fish Audio Agents don't report those boundaries,
so they retain input between response completions. Either form can include silence or other
microphone input and should not be treated as a precisely trimmed utterance.

## Retaining images

Pass `retain_images_every_n=` and `retain_images_max=` to
[`session()`][pydantic_ai.agent.AgentRealtime.session] to bound how many images stay in local
history:

```python
from pydantic_ai import Agent

agent = Agent()


async def main():
    async with agent.realtime('{{ openai:realtime }}').session(
        retain_images_every_n=10, retain_images_max=25
    ):
        ...
```

These settings bound local history, not provider context: the provider still receives every frame.
Images sent through [`send()`][pydantic_ai.realtime.RealtimeSession.send] are recorded by default;
`retain_images_every_n=N` keeps the first image and then one of every `N`. `retain_images_max`
defaults to `100` and evicts the oldest retained image when the cap is reached. Set it to `0` to
retain none or `None` to remove the bound.

Sampling controls history growth rate; the maximum provides the actual memory bound. Streaming
images continuously approximates live video — the [camera example](../examples/realtime-camera.md)
sends one frame per second — so for camera and screen streams, use both deliberately.

## Transcription and history edge cases

Input transcription defaults to `'auto'`; see [Input transcription](audio.md#input-transcription)
and each provider page for configuration. Transcripts are recorded with the user turn they describe,
even when they arrive after that turn's response or overlap the following turn (on Gemini Live and
GPT-Live, until that response ends: see below).

History follows the order of the provider's own conversation:

- A spoken turn sits where the provider added it, and text, images, and tool results where they reached
  it. A turn the user started while the model was still answering, but which the provider only committed
  after that answer ended, is recorded after the answer. Gemini Live, GPT-Live, ElevenLabs Agents, and Fish Audio Agents don't say
  where an input joined their conversation, nor when a reply starts: a spoken turn is recorded ahead of the
  reply to it, and something sent while a reply is owed (requested, or already being spoken) is recorded
  after that reply. On Gemini Live and GPT-Live, a spoken turn's transcript is complete when the reply to it
  ends, and words transcribed after that are recorded as a turn of their own, after the reply.
- A message appears in `all_messages()` once everything before it is final. On OpenAI, Azure OpenAI, and
  xAI, a reply waits for the transcript of the spoken turn before it, which can arrive after the reply
  itself is done, for up to 30 seconds after that; past that, the turn is recorded with the transcript it
  has so far.
- Nothing is inserted ahead of messages already returned, so each snapshot starts with the one before it.
  The one exception is a tool's return, which always directly follows the response that called it: a tool
  that finishes after later messages were recorded has its return inserted ahead of them.
- With Gemini Live [asynchronous tool calls](gemini.md#asynchronous-tool-calls) on a model that keeps talking while
  the tool runs, the model goes on in the turn that called the tool. That speech is recorded in the calling
  response, after the [`ToolCallPart`][pydantic_ai.messages.ToolCallPart], since the model said it before it had
  the result. The response ends when the model ends its turn, when the tool's result goes out, or when a spoken
  user turn joins the conversation: whatever the model says after that is a response of its own, recorded after the
  return. That includes the rest of a sentence the result cut into, and what the model says between the results of
  several calls in one response, whose returns all directly follow it. A calling response the user cuts off while
  its tool still runs is recorded as complete, as its tool round goes on.
- GPT-Live talks while its [delegated backend](openai.md#how-delegation-works) works, and the backend's calls land
  wherever Live is in a sentence: what Live says in the reply that delegated is one `SpeechPart`, ahead of the
  calls, rather than a part before each call and one after. That reply goes on to Live's next pause after the
  backend answers, so a sentence Live was finishing isn't recorded as the start of the answer.
- A message already returned is never changed in place, but a later snapshot can hold an updated copy of it
  at the same position. A reply the user [barged in on](turns.md#barge-in) after it was recorded becomes an
  interrupted copy (when the session tracks playback, with `interrupt(played_bytes=...)` or
  `handle_barge_in=True`, and on ElevenLabs Agents, which reports what was heard), and a speech part whose
  [retained audio](#retaining-audio) is evicted loses its audio. If you persist history as it grows, store
  the latest snapshot rather than appending only the messages past the ones you stored.

- Assistant messages from `gpt-realtime-2` models carry their `phase` (`'commentary'` on the way to a tool
  call, or `'final_answer'`) as `'phase'` in the part's `provider_details`, the way a standard OpenAI run
  records [text phases](../models/openai.md#text-phases).

If a reported speech segment never receives a transcript, the session still records its retained audio or
a content-less `SpeechPart`, at the latest when the session closes.

With transcription disabled:

- retained input audio creates an audio-only user `SpeechPart`;
- without input retention, the session records a content-less user `SpeechPart`;
- on providers that report speech boundaries (OpenAI, Azure, and xAI with server VAD), each turn is
  the speech between them: the silence an always-on microphone streams between utterances is no turn.
  Gemini Live reports none, so a turn there is the audio sent since the last reply, recorded as the model
  replies to it;
- with [push-to-talk](turns.md#push-to-talk), each `commit_audio()` after sending audio is a turn once the
  provider has it, even if the session closes or the connection drops before the provider confirms the commit
  (on xAI, commits made while a reply is still under way go out together after it, as one turn, and one still
  held back when the session closes records nothing); a commit with no audio since the last one records nothing;
- content-less parts preserve the local turn boundary but contribute no words to a text handoff and
  are skipped when seeding another realtime session;
- transcript-less assistant audio cannot be handed off or seeded on any provider.

If a future session must be portable across providers or models, retain transcripts. To filter or
transform unsupported parts, filter `message_history` before passing it, or use a
[history processor](capabilities.md#processing-seeded-history), which runs once over the history
before it's seeded.
