---
description: "Connect a Pydantic AI agent to Fish Audio Hosted Voice Agents over LiveKit WebRTC with FishAudioAgentsRealtimeModel."
---

# Fish Audio

Use a `fishaudio-agents:<agent_id>` model string, or
[`FishAudioAgentsRealtimeModel`][pydantic_ai.realtime.fishaudio_agents.FishAudioAgentsRealtimeModel] for
model-level configuration, to connect an agent to [Fish Audio](https://fish.audio)'s
[Hosted Voice Agents](https://docs.fish.audio/agents/overview) platform. Start with the
[realtime quickstart](overview.md#quickstart).

Fish Audio Hosted Voice Agents runs either a cascaded pipeline (ASR, an LLM, Fish Audio TTS, and
server-side turn-taking) or Fish's Live 3 full-duplex speech engine behind a pre-provisioned, published
agent. Connecting creates an authenticated session over REST (`POST /v1/agent/sessions`) and joins a
LiveKit WebRTC room where audio streams over PCM tracks, transcripts stream over `lk.transcription` text
streams, and client/server events flow over reliable data channels (`client-event` and `agent-event`).

## Setup

Install `pydantic-ai-slim` with the `fishaudio-agents-realtime` optional group, which bundles the
`livekit` Python WebRTC SDK:

```bash
pip/uv-add "pydantic-ai-slim[fishaudio-agents-realtime]"
```

Set `FISH_API_KEY`, or pass a
[`FishAudioProvider`][pydantic_ai.providers.fishaudio.FishAudioProvider] with `api_key=` (and optional
`base_url=` or `http_client=`).

Connecting starts with a REST preflight that fetches the agent (`GET /v1/agent/agents/{agent_id}`): a bad
key or unknown agent id raises a [`ModelHTTPError`][pydantic_ai.exceptions.ModelHTTPError], and an
unreachable API raises a [`RealtimeError`][pydantic_ai.realtime.RealtimeError]. With
`fishaudio_agents_tool_sync` set to `'error'` (the default) or `'off'`, the key only needs read access to
agents and tools plus session creation and teardown (`POST /v1/agent/sessions` and
`POST /v1/agent/sessions/{session_id}/end`); `'sync'` also writes workspace tools and publishes a new agent
version.

## Before you connect

1. Create and **publish** the agent in the Fish Audio console or through the Fish Audio API, and copy its
   `agent_id`. Sessions can only connect to a published (`live`) version. Leave public access
   (`public_enabled`) disabled for backend-controlled agents so callers cannot start billed sessions
   directly with Fish Audio.
2. Add `'system_prompt'` to the agent's `overrides_allowed` if the Pydantic AI agent defines instructions
   or a system prompt, plus the entry for each override setting you use (see
   [Configuration ownership](#configuration-ownership)).
3. Pick a [tool synchronization](#tool-synchronization) mode: with the default, `'error'`, any difference
   between the session's tools and the live version's client tools fails the connect.

This agent connects in the default `'error'` mode (verifying that the hosted agent's client tools match
before opening a session; see [Tool synchronization](#tool-synchronization) for a deploy-time `'sync'`
warm-up):

```python {title="fishaudio_agents_tools.py"}
from pydantic_ai import Agent

agent = Agent(instructions='You are a friendly concierge. Keep answers short.')


@agent.tool_plain
async def find_restaurant(cuisine: str, party_size: int) -> str:
    """Find a restaurant with a free table.

    Args:
        cuisine: The kind of food the guests want, e.g. 'Italian'.
        party_size: How many guests need a seat.
    """
    return f'Trattoria Roma has a table for {party_size} ({cuisine}).'


realtime_agent = agent.realtime('fishaudio-agents:agent_example')
```

## Model names

Use `fishaudio-agents:<agent_id>` as a model string, or
pass `<agent_id>` directly to
[`FishAudioAgentsRealtimeModel`][pydantic_ai.realtime.fishaudio_agents.FishAudioAgentsRealtimeModel].
Every [`ModelResponse`][pydantic_ai.messages.ModelResponse] is stamped with the agent id as its
`model_name`; the underlying LLM configured on the hosted agent is not reported per response.

## Configuration ownership

Pydantic AI is the source of truth wherever Fish Audio allows a per-session override, and fails loudly
where it does not:

- **Instructions**: when the Pydantic AI agent defines instructions or a system prompt, the Fish Audio
  agent must include `'system_prompt'` in `overrides_allowed`; otherwise the preflight raises a
  [`UserError`][pydantic_ai.exceptions.UserError] before creating a session. Without local instructions,
  the hosted agent's prompt is inherited silently.
- **Session overrides**: Fish Audio gates per-session overrides through the agent's `overrides_allowed`
  allowlist (`'first_message'`, `'system_prompt'`, `'voice_id'`, `'language'`, `'asr.model'`, and
  `'llm.fallback'`). All first-message settings (`fishaudio_agents_first_message`,
  `fishaudio_agents_first_message_prompt`, `fishaudio_agents_first_message_start`,
  `fishaudio_agents_first_message_max_wait_ms`, and `fishaudio_agents_first_message_interruptible`) are
  gated by `'first_message'`. The preflight validates every typed override setting against
  `overrides_allowed` before creating a session. The raw `fishaudio_agents_overrides` escape hatch is
  not preflight-checked; see [Settings](#settings).
- **Tools**: client tools are workspace entities attached to published agent versions and cannot be
  overridden per session. By default the preflight errors when the session's tools and the live
  version's client tools differ; see [Tool synchronization](#tool-synchronization).
- **Stays with the agent**: primary LLM selection, TTS model and delivery settings, VAD and turn-taking,
  knowledge bases, and server-side webhook, MCP, and system tools.

## Settings

[`FishAudioAgentsRealtimeModelSettings`][pydantic_ai.realtime.fishaudio_agents.FishAudioAgentsRealtimeModelSettings]
— the realtime counterpart of [model run settings](../agent.md#model-run-settings) — extends the
[shared settings](overview.md#shared-settings) with Fish Audio's per-session overrides, context
controls, recording/event flags, and tool synchronization mode:

```python
from pydantic_ai.realtime.fishaudio_agents import (
    FishAudioAgentsRealtimeModel,
    FishAudioAgentsRealtimeModelSettings,
)

settings = FishAudioAgentsRealtimeModelSettings(
    fishaudio_agents_voice_id='7f92f8afb8ec43bf81429cc1c9199cb1',
    fishaudio_agents_language='en',
    fishaudio_agents_first_message='Hello! How can I help you today?',
    fishaudio_agents_record_audio=False,
)
model = FishAudioAgentsRealtimeModel('agent_example', settings=settings)
```

| Setting | Purpose |
| --- | --- |
| `fishaudio_agents_first_message`, `fishaudio_agents_first_message_prompt` | Fixed greeting or LLM prompt used to generate the opening message (mutually exclusive; gated by `'first_message'`) |
| `fishaudio_agents_first_message_start`, `fishaudio_agents_first_message_max_wait_ms`, `fishaudio_agents_first_message_interruptible` | Opening-turn policy (`'agent_first'` or `'wait_for_caller'`), max wait before speaking, and whether the greeting can be interrupted (gated by `'first_message'`) |
| `fishaudio_agents_voice_id`, `fishaudio_agents_language` | Fish Audio voice id and conversation language code (gated by `'voice_id'` and `'language'`) |
| `fishaudio_agents_asr_model` | Per-session ASR model override (gated by `'asr.model'`) |
| `fishaudio_agents_llm_fallback` | Per-session LLM fallback policy (gated by `'llm.fallback'`) |
| `fishaudio_agents_session_name`, `fishaudio_agents_end_user_id`, `fishaudio_agents_metadata` | Session label, end-user identifier, and custom metadata for Fish Audio analytics |
| `fishaudio_agents_timezone`, `fishaudio_agents_client_timezone` | IANA timezones passed to the session |
| `fishaudio_agents_context` | Per-session agent context switches such as `current_time` ([`FishAudioAgentsContextSettings`][pydantic_ai.realtime.fishaudio_agents.FishAudioAgentsContextSettings]) |
| `fishaudio_agents_dynamic_variables` | Key-value pairs interpolated into `{{placeholders}}` in the agent's prompts |
| `fishaudio_agents_llm_extra_body` | Extra fields forwarded only to a custom LLM endpoint as `fishaudio_extra_body` (ignored for platform models) |
| `fishaudio_agents_tool_events` | Whether Fish Audio broadcasts `tool.started` / `tool.completed` / `tool.failed` frames on the `agent-event` channel |
| `fishaudio_agents_record_audio` | Whether Fish Audio records session audio |
| `fishaudio_agents_tool_sync` | How the session's tools are reconciled with the live version's client tools; see [Tool synchronization](#tool-synchronization) |
| `fishaudio_agents_overrides` | Raw `overrides` keys merged last as a forward-compatibility escape hatch |

!!! warning "Recording and tool event defaults"
    `record_audio` defaults to `null` (inheriting the agent's `conversation.record_audio` setting), and
    `tool_events` defaults to `true`. Set `fishaudio_agents_record_audio=False` if callers have not
    consented to audio recording (Fish Audio still retains the session record and conversation
    transcript). When `tool_events` is enabled, server-side tool inputs and outputs are broadcast over
    the LiveKit `agent-event` data channel; set `fishaudio_agents_tool_events=False` if server-side
    webhook or MCP tools carry sensitive payloads that should not reach the client channel.

OpenTelemetry and [Logfire](../logfire.md) instrumentation omits `fishaudio_agents_llm_extra_body`,
`fishaudio_agents_dynamic_variables`, `fishaudio_agents_llm_fallback`, and
`fishaudio_agents_overrides['llm']['fallback']` from recorded span `model_settings`.

Of the shared settings:

- `output_modality='text'` skips publishing a microphone track at connect time and sends `"audio": false`
  on every `user.message` frame so the agent answers in text without synthesizing audio.
- `tool_choice` cannot restrict or force tools per session: `'required'`, a tool-name list, `'none'`
  (hosted server-side tools would still run), and [`ToolOrOutput`][pydantic_ai.settings.ToolOrOutput]
  allow-lists that drop any registered tool all raise a [`UserError`][pydantic_ai.exceptions.UserError].
- `turn_detection=False` raises a [`UserError`][pydantic_ai.exceptions.UserError]: Fish Audio's
  server-side turn model is always on, so there is no [push-to-talk](turns.md#push-to-talk).
  [`TurnDetection`][pydantic_ai.realtime.TurnDetection] knobs are ignored.
- `input_transcription_model` is ignored: ASR drives the hosted agent pipeline, so input is always
  transcribed.
- `reconnect` is ignored with an
  [`UnsupportedSettingWarning`][pydantic_ai.exceptions.UnsupportedSettingWarning]: Fish Audio does not
  replay dropped data-channel frames or re-seed history on a new session.
- `max_tokens`, `parallel_tool_calls`, `async_tool_calls`, and `thinking` have no per-session surface
  and are ignored; `parallel_tool_calls=False` emits an
  [`UnsupportedSettingWarning`][pydantic_ai.exceptions.UnsupportedSettingWarning].

## Audio formats

The model profile defaults to 24 kHz mono PCM16 for both input and output. LiveKit's WebRTC audio
pipeline resamples between the room's transport audio and the sample rates configured on the profile, so
you can pick another rate via `profile=` when your audio frontend uses a different rate (for example
16 kHz):

```python
from pydantic_ai.realtime.fishaudio_agents import FishAudioAgentsRealtimeModel

model = FishAudioAgentsRealtimeModel(
    'agent_example',
    profile={'audio_input_sample_rate': 16000, 'audio_output_sample_rate': 16000},
)
```

Echo cancellation and noise suppression are handled by the caller's audio frontend (browser or device
audio stack), not by the server-side PCM bridge.

## Tool synchronization

`fishaudio_agents_tool_sync` controls how the session's
[`ToolDefinition`][pydantic_ai.tools.ToolDefinition]s are reconciled with the live version's client
tools at connect time:

- `'error'` (default): inspect the live version's attached client tools and raise a
  [`UserError`][pydantic_ai.exceptions.UserError] listing every difference (missing, extra, description
  or schema mismatch, or `expects_response=false`), so Pydantic AI and Fish Audio never silently
  disagree.
- `'sync'`: reconcile workspace client tools over REST and publish a new version atomically before
  opening the session:
  - Validates every tool name (`^[a-zA-Z][a-zA-Z0-9_-]{0,63}$`) before making any mutation.
  - Compares the agent's current draft `config_hash` against the live version's `config_hash` and
    refuses loudly if the draft already has unrelated unpublished edits.
  - Preserves all server-side webhook, MCP, and system tools on the agent, keeps unchanged attached
    client tools intact, and detaches any attached client tools not defined on the Pydantic AI agent.
  - Leaves existing attached tools untouched instead of mutating them in place when a tool is missing or
    differs: adopts a matching unattached workspace client tool (not shared with another agent) when
    available, or creates a new client tool with Pydantic AI-owned fields (`name`, `description`,
    `parameters`, `parameter_mode`, `expects_response`; Fish Audio defaults apply to provider-side settings
    such as `timeout_seconds`), so neither the live agent nor its attached tools change before publishing.
  - Re-points `tools.tool_ids` and publishes live with `POST /v1/agent/agents/{agent_id}/publish` guarded by
    `expected_config_hash`. If publishing fails with HTTP 409 because of a concurrent draft edit or publish,
    retry connecting once the draft matches live to adopt the newly created tool and complete the publish.
  Treat `'sync'` as a deploy-time or warm-up step rather than something every caller's first connect
  pays for, and avoid running `'sync'` concurrently across workers for the same agent (a concurrent
  publish returns HTTP 409 and raises a retryable [`UserError`][pydantic_ai.exceptions.UserError]).
- `'off'`: trust the live version's configured tools (still verifies that the agent is published). Use
  `'off'` in latency-sensitive deployments where tools are managed out-of-band to skip version and
  tool-definition lookups on connect. Calls to client tools registered with `expects_response: false` are
  executed locally without sending a `client_tool.result` back.

Fish Audio's `timeout_seconds` limits how long the hosted agent waits for a result; it does not stop
the local Python tool. Configure a shorter [local tool timeout](../tools-advanced.md#tool-timeout)
for tools that return results, and make state-changing tools idempotent so retries do not repeat
writes.

Server-side webhook, MCP, and system tools are owned and executed by Fish Audio. When `tool_events` is
enabled, their calls and outcomes are recorded in history as
[`NativeToolCallPart`][pydantic_ai.messages.NativeToolCallPart] and
[`NativeToolReturnPart`][pydantic_ai.messages.NativeToolReturnPart].

## Feature support and limitations

| Feature | Support | Notes |
| --- | --- | --- |
| Audio format | Full feature support | Mono PCM16 (24 kHz default); configurable via `profile=`, see [Audio formats](#audio-formats) |
| Text output | Full feature support | `output_modality='text'` skips microphone publishing and sends `"audio": false` on `user.message` |
| Image input | Unsupported | [`send()`][pydantic_ai.realtime.RealtimeSession.send] rejects images with a `UserError` |
| Manual turns | Unsupported | Fish Audio owns turn-taking server-side; `turn_detection=False` raises |
| Explicit interruption | Limited parameter support | [`interrupt()`](turns.md#barge-in) sends `user.interrupt` (`supports_interruption=True`), but Fish Audio has no output-truncation verb (`supports_output_truncation=False`) and emits no server-side voice-barge-in event |
| Session seeding | Unsupported | Fish Audio sessions have no history-seeding channel |
| Input transcription | Full feature support | Always on via `lk.transcription` streams (cumulative user interims + final); `input_transcription_model` is ignored |
| Speech timestamps | Unsupported | Fish Audio does not emit word-level speech timestamps |
| Native tools | Unsupported | Cannot be configured from the session; configure [local fallbacks](tools.md#native-tools). Server-side webhook/MCP/system tool events are recorded as `NativeToolCallPart` / `NativeToolReturnPart` when `tool_events` is enabled |
| Async tool calls | Unsupported | The hosted agent waits for each client tool result (see [concurrent tool execution](tools.md#concurrent-tool-execution)) |
| Tools revealed mid-session | Unsupported | Client tools belong to published agent versions, so [hidden tools are rejected](tools.md#tools-revealed-mid-session) before connecting |
| Usage | Unsupported | LiveKit streams carry no token counts or cost; [`unmeasured_requests`][pydantic_ai.usage.UsageBase.unmeasured_requests] counts responses and `usage.cost` is `None` (see [Usage and cost](#usage-and-cost)) |
| State-restoring reconnect | Unsupported | `reconnect` is ignored with a warning; if LiveKit reconnects the transport, Fish Audio does not replay dropped data-channel frames, the session emits `RealtimeSessionReconnectEvent(state_restored=False)`, and running client tools are cancelled as interrupted without sending `client_tool.result` |
| Session duration | Agent-configured cap | Capped by the agent's `conversation.max_duration_seconds`; hitting the cap ends the call with `session.ended` (`conversation_timeout`), raising [`RealtimeError`][pydantic_ai.realtime.RealtimeError] |

See [Audio, images, and transcripts](audio.md), [Turns and interruptions](turns.md),
[Tools](tools.md), and [Connection lifecycle](lifecycle.md) for the provider-agnostic workflows.

## Gateway

Fish Audio is not currently available through the [Pydantic AI Gateway](../gateway.md). Connect with a
`fishaudio-agents:<agent_id>` model string, or with `provider='fishaudio'` or a
[`FishAudioProvider`][pydantic_ai.providers.fishaudio.FishAudioProvider].

## Usage and cost

Fish Audio does not stream token usage or billing amounts over LiveKit, so token counts stay zero,
[`unmeasured_requests`][pydantic_ai.usage.UsageBase.unmeasured_requests] counts responses, and
[`usage.cost`][pydantic_ai.usage.RunUsage.cost] is always `None`.

Look up the session's transcript, duration, and tool-call record afterwards via
`GET /v1/agent/sessions/{session_id}`. Every completed
[`ModelResponse`][pydantic_ai.messages.ModelResponse] carries the session id in
`provider_details['session_id']`, and the live connection exposes it as
[`FishAudioAgentsRealtimeConnection.session_id`][pydantic_ai.realtime.fishaudio_agents.FishAudioAgentsRealtimeConnection.session_id].

## Provider-specific quirks

- **Transport and readiness**: connecting validates that `POST /v1/agent/sessions` returns
  `transport: 'livekit'` and fails explicitly with a [`RealtimeError`][pydantic_ai.realtime.RealtimeError]
  on any unrecognized transport value. After joining the LiveKit room, `connect()` waits for the remote
  agent participant to join (up to 15 s, bounded by `handshake_timeout`) and signal `fish.agent.ready`
  (with an 8 s fallback for older runtimes) before yielding the session, so early `send()` calls are not
  dropped.
- **Room trust boundary**: Fish Audio's session response does not identify the agent participant, so
  Pydantic AI accepts inbound data packets (`client_tool.call`, `session.ended`, `tool.*`), participant
  attributes, audio tracks, and remote `lk.transcription` streams only from the first remote
  `PARTICIPANT_KIND_AGENT` participant (dropping frames from non-agent participants, additional agents, or
  unattributed packets) and sends outbound `client-event` frames (`user.message`, `client_tool.result`,
  `user.hangup`) with `destination_identities` set to that pinned agent identity. Keep room join tokens
  confined to your server-side session so no untrusted party can join the room, and authorize every local
  client tool against trusted [`deps`](../dependencies.md).
- **No-replay reconnects**: if LiveKit drops into a `reconnecting` state, outbound data-channel and audio
  sends fail explicitly rather than silently disappearing. When LiveKit reconnects at the transport level,
  Fish Audio does not replay missed `agent-event` or `client-event` frames, so Pydantic AI emits
  [`RealtimeSessionReconnectEvent(state_restored=False)`][pydantic_ai.realtime.RealtimeSessionReconnectEvent]
  and cancels any running client tools with an interrupted return (without sending `client_tool.result` back,
  so the hosted agent waits out its configured tool timeout while the room stays up).
- **Tool result size limit**: Fish Audio's LiveKit data channel caps outbound `client_tool.result` frames
  at ~60 KB. Returning a larger tool result raises [`UserError`][pydantic_ai.exceptions.UserError], delivers
  the standard failed tool return to the model so it is not left waiting for a result, and records that
  same failed [`ToolReturnPart`][pydantic_ai.messages.ToolReturnPart] in `session.all_messages()`.
- **Synthesized turn boundaries**: Fish Audio has no explicit end-of-response frame; Pydantic AI
  synthesizes turn completion from `lk.agent.state` transitions (`speaking` → `listening`/`idle`/
  `thinking`) coordinated with closing `lk.transcription` streams (`synthesizes_turn_boundary=True`).
- **Voice barge-in signaling**: Fish Audio's LiveKit protocol emits no server-side interruption event
  on voice barge-in (`lk.transcription` closes and `lk.agent.state` flips to `'listening'` identically
  to a normal completion). Calling [`interrupt()`](turns.md#barge-in) marks the open response
  interrupted; on voice barge-in, Fish Audio stops audio and closes the truncated transcript cleanly,
  and Pydantic AI finalizes that reply as a normal completed `ModelResponse` without emitting a
  synthetic `RealtimeResponseInterruptedEvent`.
- **Context, mid-session system prompts, and dynamic instructions**: Fish Audio's `client-event` channel
  has no non-responding `contextual_update` verb, so explicit `send(text, respond=False)` raises a
  [`UserError`][pydantic_ai.exceptions.UserError], and mid-session dynamic instruction changes warn once
  and keep the instructions the session opened with rather than ending the live call. Mid-session
  [`SystemPromptPart`][pydantic_ai.messages.SystemPromptPart] inputs are framed in `<system>...</system>`
  tags and sent as ordinary `user.message` text. Callers can send the same tags, so do not use them
  as proof of identity or permissions; enforce caller verification and tool authorization in
  application code.
- **Session end reasons**: exiting the session sends a best-effort `user.hangup`. Server-initiated
  `session.ended` frames with documented error reasons (`conversation_timeout`, `internal_error`) emit a
  non-recoverable [`RealtimeSessionErrorEvent`][pydantic_ai.realtime.RealtimeSessionErrorEvent] and raise a
  [`RealtimeError`][pydantic_ai.realtime.RealtimeError]; clean reasons (`user_hangup`, `agent_hangup`,
  `escalated`) and any unrecognized future reason end the session cleanly while preserving
  `provider_details['end_reason']`. If the LiveKit room join fails or is
  cancelled mid-setup, or the session exits without having delivered `user.hangup` or received
  `session.ended` (for example while LiveKit is reconnecting or after a failed hangup publish),
  Pydantic AI sends a best-effort `POST /v1/agent/sessions/{session_id}/end` request so the session
  and its concurrency slot are released immediately.
