---
description: "Handle the Pydantic AI realtime session event stream: content parts, tool activity, turn boundaries, reconnects and recoverable errors, as typed events."
---

# Events

Iterating a [`RealtimeSession`][pydantic_ai.realtime.RealtimeSession] yields the session's event
stream: content parts, tool activity, turn boundaries, reconnects, and recoverable errors. The
high-level [`stream_audio()`][pydantic_ai.realtime.RealtimeSession.stream_audio] and
[`stream_transcripts()`][pydantic_ai.realtime.RealtimeSession.stream_transcripts] views described in
[Audio, images, and transcripts](audio.md) are derived from this same stream, so most applications
iterate the session for control flow and leave media to the views.

If nothing is iterating the session, the session keeps the most recent 512 part delta events
(audio, transcript, and text) and the most recent 512 structural events for a late `async for`;
older ones are discarded. Discarding a part's start discards the rest of that part with it, so a late
iterator never receives a delta it cannot attach to a part. A failure parked for the consumer is
never discarded.

## Event reference

| Event | Meaning |
| --- | --- |
| [`PartStartEvent`][pydantic_ai.messages.PartStartEvent] | A speech, text, or tool part started. |
| [`PartDeltaEvent`][pydantic_ai.messages.PartDeltaEvent] | Incremental speech audio/transcript or text content, and [speech timestamps](audio.md#speech-timestamps). |
| [`PartEndEvent`][pydantic_ai.messages.PartEndEvent] | A finalized part; retained speech audio appears here, not at part start. |
| [`FunctionToolCallEvent`][pydantic_ai.messages.FunctionToolCallEvent] | A local function tool began executing. |
| [`FunctionToolResultEvent`][pydantic_ai.messages.FunctionToolResultEvent] | A local function tool produced a result — a return, a failure, or a retry. |
| [`DeferredToolRequestsEvent`][pydantic_ai.messages.DeferredToolRequestsEvent] | A tool call was deferred (e.g. needs approval); emitted before any inline capability handler runs. |
| [`DeferredToolResultsEvent`][pydantic_ai.messages.DeferredToolResultsEvent] | An inline capability handler resolved the deferred requests; the results go through normal tool processing. |
| [`DeferredToolCallsWaitStartEvent`][pydantic_ai.messages.DeferredToolCallsWaitStartEvent] | A [handler that takes a resume token](../capabilities/handle-deferred-tool-calls.md#showing-the-wait-in-a-stream) started waiting for its answer; carries the pending requests, never the token. |
| [`DeferredToolCallsWaitEndEvent`][pydantic_ai.messages.DeferredToolCallsWaitEndEvent] | That wait ended: answered, failed, or timed out (`error` says why). |
| [`EnqueuedMessagesEvent`][pydantic_ai.messages.EnqueuedMessagesEvent] | Enqueued content was delivered into session history. |
| [`CustomEvent`][pydantic_ai.messages.CustomEvent] / [`CapabilityEvent`][pydantic_ai.messages.CapabilityEvent] | A tool or capability hook [emitted](capabilities.md#the-event-stream) an application or capability event. |
| [`RealtimeInputSpeechStartEvent`][pydantic_ai.realtime.RealtimeInputSpeechStartEvent] | The provider detected that the user started speaking, when the profile declares [`emits_input_speech_events`][pydantic_ai.realtime.RealtimeModelProfile.emits_input_speech_events]. |
| [`RealtimeInputSpeechEndEvent`][pydantic_ai.realtime.RealtimeInputSpeechEndEvent] | The provider detected the end of user speech, when the profile declares [`emits_input_speech_events`][pydantic_ai.realtime.RealtimeModelProfile.emits_input_speech_events]. |
| [`RealtimeResponseInterruptedEvent`][pydantic_ai.realtime.RealtimeResponseInterruptedEvent] | The provider reported an interrupted model response. |
| [`RealtimeInputTranscriptionErrorEvent`][pydantic_ai.realtime.RealtimeInputTranscriptionErrorEvent] | One user turn could not be transcribed; the session remains usable. |
| [`RealtimeOutputSpeechStartEvent`][pydantic_ai.realtime.RealtimeOutputSpeechStartEvent] / [`RealtimeOutputSpeechEndEvent`][pydantic_ai.realtime.RealtimeOutputSpeechEndEvent] | The model became, or stopped being, audible. These are emitted on a gpt-realtime or Azure OpenAI [WebRTC sideband](deployment.md#browser-webrtc-server-sideband), where the provider owns audio playback. |
| [`RealtimeTurnCompleteEvent`][pydantic_ai.realtime.RealtimeTurnCompleteEvent] | The exchange is over: the model gave every reply it owed (or, after a [failure](#the-turn-boundary), never will), and no tool remains active. |
| [`RealtimeSessionReconnectEvent`][pydantic_ai.realtime.RealtimeSessionReconnectEvent] | The connection was automatically re-established. |
| [`RealtimeSessionErrorEvent`][pydantic_ai.realtime.RealtimeSessionErrorEvent] | A recoverable provider error occurred; the session remains usable. |

A part's `index` identifies it for the whole session. A provider can finish an output item after a later
item has started, so text of the item's transcript can arrive after its part ended: the session then
streams that part again under the same `index`, and the new
[`PartStartEvent`][pydantic_ai.messages.PartStartEvent] replaces the part as it ended. Keep parts by
`index` rather than adding one for every [`PartEndEvent`][pydantic_ai.messages.PartEndEvent].

## Shared and realtime-only events

The first nine rows are [`AgentStreamEvent`][pydantic_ai.messages.AgentStreamEvent] members from
[`pydantic_ai.messages`][pydantic_ai.messages] — the same events a
[standard streamed run](../agent.md#streaming-all-events) yields, so event-handling code written for
a text agent (rendering parts, logging tool calls) works on a session unchanged. The `Realtime*`
rows are [`RealtimeSessionEvent`][pydantic_ai.messages.RealtimeSessionEvent] members, the part of
`AgentStreamEvent` that only a session emits: speech detection, interruption, turn completion,
reconnection, and recoverable errors have no equivalent in a request-response run.

A capability's [event stream hooks](../hooks.md#event-stream-hooks) see both kinds flow through the
same stream; see [Capabilities and hooks](capabilities.md#the-event-stream).

## The turn boundary

Use [`RealtimeTurnCompleteEvent`][pydantic_ai.realtime.RealtimeTurnCompleteEvent] as the exchange
boundary. A model can speak, call a tool, and speak again, so receiving speech — or a tool result —
does not imply that the turn is done.

The event marks the end of what [`wait_for_reply()`][pydantic_ai.realtime.RealtimeSession.wait_for_reply]
waits for. When a response ends, the session emits it if the model owes nothing more: no reply to anything
sent, no answer to a tool's result, and no response still under way.

Only the response that answers an input settles its reply: a response already under way when the input reached
the provider never saw it, so it doesn't. Text sent while the model is answering therefore usually gets a reply of
its own, and the event comes once that reply ends too. How a provider answers such text varies: GPT-Live speaks to
it in the reply it is giving (see [OpenAI](openai.md#typed-text-runs-the-backend)), and some Gemini Live models
cut their reply off for it (see [Gemini](gemini.md#provider-specific-quirks)).

A response the user cuts off by speaking ends the exchange, as does a response the provider started on its own
(server-side voice activity detection). The user's transcript can still finish after it.

A [tool that raises](tools.md#function-tools) doesn't end the exchange: the model is told the call failed, and the event
comes once it has answered that. An exchange that fails also ends with the event, once: when a tool's result would pass
a [usage limit](../agent.md#usage-limits), or a tool's result, whether it returned or failed, can't be sent, the model
never gets what it needs to reply. The event follows the exception in the event stream, or comes as the response still
under way ends.

## Reading raw audio events

The audio stream *is* these events under the hood:
[`stream_audio()`][pydantic_ai.realtime.RealtimeSession.stream_audio] is a bounded view over the
speech part deltas, and most applications should use it. As an advanced alternative, play
[`SpeechPartDelta.audio_chunk`][pydantic_ai.messages.SpeechPartDelta.audio_chunk] from raw
[`PartDeltaEvent`][pydantic_ai.messages.PartDeltaEvent]s. Model audio arrives in full whether or not
history retention is enabled. When output audio is retained, the final
[`SpeechPart`][pydantic_ai.messages.SpeechPart] contains the whole turn again as a WAV snapshot for
[history](history.md#retaining-audio); do not play both or the turn will play twice.
