---
description: "Run Pydantic AI realtime voice agents on Azure OpenAI or Azure AI Voice Live with AzureRealtimeModel: deployment names, transcription, Entra ID auth and WebRTC."
---

# Azure Realtime

[`AzureRealtimeModel`][pydantic_ai.realtime.azure.AzureRealtimeModel] connects to Azure's realtime
speech-to-speech with the server-side Pydantic AI agent loop — either the **Azure OpenAI GA** protocol
(the default) or **Azure AI Voice Live** (opt-in). Start with the
[realtime quickstart](overview.md#quickstart) or [text-to-audio example](../examples/realtime-text-to-audio.md).

## Setup

Azure OpenAI realtime uses the OpenAI realtime stack, so install `pydantic-ai-slim` with the
`openai-realtime` optional group:

```bash
pip/uv-add "pydantic-ai-slim[openai-realtime]"
```

Set `AZURE_OPENAI_ENDPOINT` and `AZURE_OPENAI_API_KEY` as for the
[Microsoft Azure / Foundry provider](../models/azure.md).

Use the `azure:` prefix followed
by your Azure deployment name:

```python
from pydantic_ai import Agent

agent = Agent(instructions='You are a helpful voice assistant.')


async def main():
    async with agent.realtime('azure:my-realtime-deployment').session() as session:
        transcripts = session.stream_transcripts()  # subscribe before prompting
        await session.send('Say hello.')

        async for part in transcripts:
            print(f'{part.speaker}: {part.transcript}')
            #> assistant: Hello from the realtime assistant.
            if part.speaker == 'assistant':
                break  # keep listening in a real call; we stop after one reply
```

_(To run this example, ensure `asyncio` is imported and add `asyncio.run(main())`; no other changes are needed.)_

For explicit configuration, use
[`AzureProvider.for_realtime()`][pydantic_ai.providers.azure.AzureProvider.for_realtime]. It accepts
a bare resource endpoint or its `/openai/v1` form. The GA realtime protocol uses `/openai/v1/realtime`
and does not take an `api_version`. Requests authenticate with the resource API key by default, or
with a Microsoft Entra ID token when a `credential` is passed (see
[Browser WebRTC and Microsoft Entra ID](#browser-webrtc-and-microsoft-entra-id)).

Realtime WebSocket connections follow a redirect only to the same host and port, and refuse one to another host.

## Model names

Pass the Azure **deployment name**, which is chosen when the model is deployed and need not match
the underlying model ID. Available realtime models and regions are documented in the
[Azure OpenAI realtime documentation](https://learn.microsoft.com/en-us/azure/ai-services/openai/realtime-audio-quickstart).

## Settings

Azure uses
[`OpenAIRealtimeModelSettings`][pydantic_ai.realtime.openai.OpenAIRealtimeModelSettings] — the
realtime counterpart of [model run settings](../agent.md#model-run-settings) — including the
[shared settings](overview.md#shared-settings) plus:

- `openai_voice` for the provider voice;
- `openai_input_noise_reduction` and `openai_output_speed`;
- `openai_turn_detection` for server or semantic VAD (see [turn detection](turns.md#automatic-turn-detection));
- `openai_truncation` for session context management.

See [OpenAI settings](openai.md#gpt-realtime-settings) for the shared settings. The GA realtime API has
no `temperature`; on Voice Live, use
[`azure_voice_live_temperature`][pydantic_ai.realtime.azure.AzureRealtimeModelSettings.azure_voice_live_temperature]
(see [Azure AI Voice Live](#azure-ai-voice-live)).

### Input transcription deployment

Azure resolves the [`input_transcription_model`](audio.md#input-transcription) setting against
deployments in your resource. The default `'auto'` selects `gpt-realtime-whisper`; a resource
without a matching deployment emits a `DeploymentNotFound` transcription error on every turn.

Deploy a realtime-capable transcription model such as `gpt-realtime-whisper` or
`gpt-4o-transcribe`, then set `input_transcription_model` to that deployment name. A classic
`whisper` deployment is not accepted. Set the field to `None` to disable transcription and use
[`audio_retention='input_audio'`](history.md#retaining-audio) if the spoken turn must remain
available as audio.

## Browser WebRTC and Microsoft Entra ID

Azure OpenAI supports the same browser WebRTC flow as OpenAI — the audio flows browser ↔ Azure directly
while your backend runs a control-plane **sideband**. See [Deployment](deployment.md#browser-webrtc-server-sideband)
for the topology, and use
[`AgentRealtime.answer_webrtc_offer`][pydantic_ai.agent.AgentRealtime.answer_webrtc_offer] /
[`AgentRealtime.create_client_secret`][pydantic_ai.agent.AgentRealtime.create_client_secret] as on OpenAI,
and end the call from the server with [`hang_up()`][pydantic_ai.realtime.RealtimeSession.hang_up].
`answer_webrtc_offer` relays the offer with `webrtcfilter=on`, which limits the events forwarded to the
browser to a safe subset so the session instructions stay on the server's control connection. With
`create_client_secret`, the browser posts its offer to Azure itself: have it post to the secret's
[`webrtc_url`][pydantic_ai.realtime.RealtimeClientSecret.webrtc_url], which carries `webrtcfilter=on`
for the same filtering.

!!! note "Capturing sideband transcripts needs a deployed transcription model"
    The server side of a WebRTC call never receives the user's audio (it flows browser ↔ Azure
    directly), so the only way to capture the *words* the user speaks is a transcription model — the
    `audio_retention='input_audio'` fallback can't apply (there's no audio to retain). Without one, the
    user's turns are still represented in history, but as content-less
    [`SpeechPart`][pydantic_ai.messages.SpeechPart]s. To capture what users say, deploy a transcription
    model on your Azure resource (the default `gpt-realtime-whisper` fails with `DeploymentNotFound`
    until you deploy it, or point `input_transcription_model` at a transcription deployment you have).

!!! note "The browser's filtered event stream differs from the raw protocol"
    `webrtcfilter=on` means the events Azure forwards over the browser's data channel are a privacy-safe
    subset: the browser sees `output_audio_buffer.started` / `output_audio_buffer.stopped` for
    speaking-state, not the raw `response.created` / `response.done`. A frontend that keys "assistant is
    speaking" or latency telemetry off `response.*` needs to map the `output_audio_buffer.*` events
    instead. This affects only client code reading the data channel directly; the server-side session's
    [event stream](events.md) is unaffected — verified live: the session receives the
    `output_audio_buffer.*` frames in full and reports them as
    [`RealtimeOutputSpeechStartEvent`][pydantic_ai.realtime.RealtimeOutputSpeechStartEvent] /
    [`RealtimeOutputSpeechEndEvent`][pydantic_ai.realtime.RealtimeOutputSpeechEndEvent], so a
    listening/speaking indicator can be driven from the server rather than reconstructed in the browser
    (see [Deployment](deployment.md#browser-webrtc-server-sideband)).

Azure requests authenticate with the resource's API key by default. To use **Microsoft Entra ID**
instead — so no API key is involved, e.g. when the resource is locked to managed identity — pass a
`credential` (any [`azure.identity`](https://learn.microsoft.com/python/api/overview/azure/identity-readme)
credential, e.g. `DefaultAzureCredential`). It authenticates **every** request to the resource — the
realtime WebSocket session and the WebRTC signaling — with a bearer token for the Azure OpenAI data
plane (scope `https://ai.azure.com/.default`), which requires the **Cognitive Services User** role on
the resource:

```python
from azure.identity import DefaultAzureCredential

from pydantic_ai.providers.azure import AzureProvider
from pydantic_ai.realtime.azure import AzureRealtimeModel

model = AzureRealtimeModel(
    'gpt-realtime',
    # `entra_authenticated=True` so no resource key is required — a resource locked to managed
    # identity has none. Omit `provider=` entirely to take the endpoint from `AZURE_OPENAI_ENDPOINT`.
    provider=AzureProvider.for_realtime(
        azure_endpoint='https://my-resource.openai.azure.com', entra_authenticated=True
    ),
    credential=DefaultAzureCredential(),
)
# The realtime session, `answer_webrtc_offer`, and `create_client_secret` now authenticate with an Entra
# bearer token; the browser only ever receives the short-lived ephemeral secret, never it or the API key.
```

## Azure AI Voice Live

[Azure AI Voice Live](https://learn.microsoft.com/azure/ai-services/speech-service/voice-live) is
Microsoft's managed speech-to-speech service, with extra session options and a wider model catalog than
the GA realtime API — including cascade pipelines (Azure speech-to-text → a chat model → Azure
text-to-speech) over models like `gpt-4o`, `gpt-4.1`, and `gpt-5`. It's the **same
[`AzureRealtimeModel`][pydantic_ai.realtime.azure.AzureRealtimeModel]**: set
[`azure_voice_live=True`][pydantic_ai.realtime.azure.AzureRealtimeModelSettings.azure_voice_live] and the
model targets the Voice Live endpoint and beta session protocol.

Voice Live is a distinct Azure resource with its own credentials, so set `AZURE_VOICELIVE_ENDPOINT`,
`AZURE_VOICELIVE_API_KEY`, and `AZURE_VOICELIVE_API_VERSION`, or pass `voice_live_endpoint`,
`voice_live_api_key`, and `voice_live_api_version` to
[`AzureProvider`][pydantic_ai.providers.azure.AzureProvider]. Each value resolves the explicit argument
first, then its own `AZURE_VOICELIVE_*` variable. A missing endpoint or key then falls back to the Azure
OpenAI one, each on its own, so a single resource serving both needs configuring only once; the version
falls back to a supported default instead. When the two resources are distinct, set both the Voice Live
endpoint and key, or Voice Live is called with the other resource's value.

The Voice Live values also stand in for the Azure OpenAI configuration, but only when none of it is
set. Once any Azure OpenAI endpoint, key, or version is configured (a leftover `AZURE_OPENAI_ENDPOINT`,
say), it has to be complete on its own: `azure_endpoint` in its `/openai/v1` form or with an
`api_version` / `OPENAI_API_VERSION`, plus `api_key` / `AZURE_OPENAI_API_KEY`. Otherwise constructing the
provider raises a [`UserError`][pydantic_ai.exceptions.UserError].

```python
from pydantic_ai import Agent
from pydantic_ai.providers.azure import AzureProvider
from pydantic_ai.realtime.azure import AzureRealtimeModel, AzureRealtimeModelSettings

provider = AzureProvider(
    voice_live_endpoint='https://my-voice-live.services.ai.azure.com',
    voice_live_api_key='...',
    voice_live_api_version='2026-07-15',
)

agent = Agent(instructions='You are a helpful voice assistant.')
# Pass the Voice Live `provider`, and set `azure_voice_live` on the model rather than per session so
# `model.profile` reflects Voice Live (see the note below).
model = AzureRealtimeModel(
    'gpt-realtime', provider=provider, settings=AzureRealtimeModelSettings(azure_voice_live=True)
)


async def main():
    async with agent.realtime(model).session() as session:
        await session.send('Say hello.')
        await session.wait_for_reply()  # keep listening in a real call; we stop after one reply
```

Voice-Live-only knobs use the `azure_voice_live_*` prefix (e.g.
[`azure_voice_live_turn_detection`][pydantic_ai.realtime.azure.AzureRealtimeModelSettings.azure_voice_live_turn_detection]).
Voice Live defaults input transcription to `whisper-1` when the deployment name starts with
`gpt-realtime`, and to `azure-speech` otherwise. This is a name match, so a custom-named
`gpt-realtime` deployment routed through `profile=` receives the `azure-speech` default; set
`input_transcription_model` explicitly when that is not the intended deployment.

Voice Live applies `thinking`, `openai_turn_detection`, and `openai_input_noise_reduction` as on GA.
On a [cascade model][pydantic_ai.realtime.azure.AzureRealtimeModelProfile.azure_voice_live_cascade],
which can't take OpenAI's semantic VAD or near/far-field noise reduction, they become Voice Live's own
semantic VAD and deep noise suppression. [`azure_voice_live_temperature`][pydantic_ai.realtime.azure.AzureRealtimeModelSettings.azure_voice_live_temperature]
sets the sampling temperature, except on a cascade model with reasoning enabled, where it's dropped
for the session with a `UserWarning`. Set `thinking=False` to keep it on a model that can turn reasoning
off; `gpt-5` can't. Voice Live ignores `openai_output_speed` and `openai_truncation`.

### Turn detection and audio processing

Voice Live's own audio processing is configured with
[`azure_voice_live_turn_detection`][pydantic_ai.realtime.azure.AzureRealtimeModelSettings.azure_voice_live_turn_detection],
[`azure_voice_live_noise_reduction`][pydantic_ai.realtime.azure.AzureRealtimeModelSettings.azure_voice_live_noise_reduction],
and [`azure_voice_live_echo_cancellation`][pydantic_ai.realtime.azure.AzureRealtimeModelSettings.azure_voice_live_echo_cancellation].
[`AzureSemanticVAD`][pydantic_ai.realtime.azure.AzureSemanticVAD] works on every model;
[end-of-utterance detection][pydantic_ai.realtime.azure.AzureEndOfUtteranceDetection], which lets the
user pause mid-sentence, works only on a cascade model:

```python
from pydantic_ai.realtime.azure import (
    AzureEndOfUtteranceDetection,
    AzureRealtimeModelSettings,
    AzureSemanticVAD,
)

settings = AzureRealtimeModelSettings(
    azure_voice_live_turn_detection=AzureSemanticVAD(
        type='azure_semantic_vad_multilingual',
        languages=['en', 'fr'],
        end_of_utterance_detection=AzureEndOfUtteranceDetection(model='semantic_detection_v1_multilingual'),
    ),
    azure_voice_live_noise_reduction='azure_deep_noise_suppression',
    azure_voice_live_echo_cancellation=True,
)
```

### Voices

Cascade models (and `phi4-mm-realtime`) speak only through Azure text-to-speech voices: they reject
`openai_voice` with `Only Azure voice is supported`, which fails the session as it starts. Choose their
voice with
[`azure_voice_live_voice`][pydantic_ai.realtime.azure.AzureRealtimeModelSettings.azure_voice_live_voice],
either a standard voice name or an
[`AzureVoiceLiveVoice`][pydantic_ai.realtime.azure.AzureVoiceLiveVoice] for a custom, personal, or
`azure-realtime-native` voice, or to tune its rate, pitch, or style:

```python
from pydantic_ai.realtime.azure import AzureRealtimeModelSettings, AzureVoiceLiveVoice

standard_voice = AzureRealtimeModelSettings(azure_voice_live_voice='en-US-AvaMultilingualNeural')
tuned_hd_voice = AzureRealtimeModelSettings(
    azure_voice_live_voice=AzureVoiceLiveVoice(
        type='azure-standard', name='en-US-Ava:DragonHDLatestNeural', temperature=0.8, rate='1.1'
    )
)
```

Native-audio models like `gpt-realtime` accept both an Azure voice and `openai_voice`;
`azure_voice_live_voice` takes precedence when both are set. Without either, Voice Live uses the model's
default voice. See Microsoft's
[voice reference](https://learn.microsoft.com/azure/ai-services/speech-service/voice-live-how-to#audio-output-through-azure-text-to-speech)
for the available voices and fields.

### Speech timestamps

Voice Live times each word the model says with
[`output_speech_timestamps=True`][pydantic_ai.realtime.RealtimeModelSettings.output_speech_timestamps]
(see [Speech timestamps](audio.md#speech-timestamps)), but only in an Azure voice: a standard, HD, or
custom voice set with `azure_voice_live_voice`, or a cascade model's default voice. With an OpenAI voice,
an `azure-realtime-native` voice, or a native-audio model's default voice, Voice Live accepts the setting
and then sends no timestamps, so the session warns with an
[`UnsupportedSettingWarning`][pydantic_ai.exceptions.UnsupportedSettingWarning] as it opens. Punctuation
comes as words of its own.

```python
from pydantic_ai.realtime.azure import AzureRealtimeModelSettings

timed_words = AzureRealtimeModelSettings(
    azure_voice_live=True, azure_voice_live_voice='en-US-AvaNeural', output_speech_timestamps=True
)
```

The GA realtime API doesn't time speech.

### Which models use which API

`azure_voice_live` isn't always needed: `AzureRealtimeModel` routes by model. The two APIs overlap but
neither contains the other, so each recognized model is served by the GA realtime API, by Voice Live, or
by both:

- **Both** (e.g. `gpt-realtime`, `gpt-realtime-mini`, `gpt-realtime-2`) — default to GA;
  `azure_voice_live=True` selects Voice Live.
- **Voice Live only** (e.g. `gpt-5` and the other cascade chat models, `phi4-mm-realtime`) — routed to
  Voice Live automatically, with or without the setting.
- **GA only** (e.g. `gpt-4o-realtime-preview`, `gpt-realtime-translate`) — `azure_voice_live=True` raises a
  [`UserError`][pydantic_ai.exceptions.UserError], since Voice Live doesn't serve them.

An unrecognized model (a future release, or a deployment named after something else) defaults to GA and
reaches Voice Live only with `azure_voice_live=True`. When a deployment's name doesn't match its model,
pass a [`profile=`][pydantic_ai.realtime.RealtimeModel.profile]
[`AzureRealtimeModelProfile`][pydantic_ai.realtime.azure.AzureRealtimeModelProfile] with
[`azure_realtime_apis`][pydantic_ai.realtime.azure.AzureRealtimeModelProfile.azure_realtime_apis] to
correct the routing:

```python
from pydantic_ai.providers.azure import AzureProvider
from pydantic_ai.realtime.azure import AzureRealtimeModel, AzureRealtimeModelProfile

# A Voice-Live-only model deployed under a custom name.
model = AzureRealtimeModel(
    'my-voice-bot',
    provider=AzureProvider(
        voice_live_endpoint='https://my-voice-live.services.ai.azure.com', voice_live_api_key='...'
    ),
    profile=AzureRealtimeModelProfile(azure_realtime_apis=frozenset({'voice_live'})),
)
```

!!! note "Browser WebRTC is WebSocket-only for Voice Live"
    The [browser WebRTC](#browser-webrtc-and-microsoft-entra-id) flow above is for the GA Azure OpenAI
    realtime path. Voice Live negotiates WebRTC over its own WebSocket control channel instead, which
    Pydantic AI doesn't implement yet, so `answer_webrtc_offer` / `create_client_secret` raise
    `UserError` whenever the session resolves to Voice Live — set with `azure_voice_live=True`, or
    auto-routed because the model is only served by Voice Live (e.g. `gpt-5`). Use a WebSocket session
    with Voice Live for now.

    [`supports_webrtc`][pydantic_ai.realtime.RealtimeModelProfile.supports_webrtc] reports `False`
    whenever the **model** resolves to Voice Live — forced by `azure_voice_live=True` at construction, or
    auto-routed for a Voice-Live-only model.
    [`profile`][pydantic_ai.realtime.RealtimeModel.profile] is a property of the model and cannot see
    `model_settings` passed per session, so a per-session `azure_voice_live=True` on an otherwise-GA
    model isn't reflected in the flag. The signaling methods still refuse at the point of use in that
    case, so the flag is an early check and the point-of-use guard is the safety net.

## Feature support and limitations

| Feature | Support | Notes |
| --- | --- | --- |
| Audio format | Limited parameter support | Mono PCM16, 24 kHz input and output; the API also offers 8 kHz G.711, which Pydantic AI does not expose |
| Text output | Full feature support | Select with `output_modality='text'` |
| Image input | Full feature support | [Images](audio.md#images) provide context for the next turn |
| Manual turns | Full feature support | `turn_detection=False` plus [commit/create verbs](turns.md#push-to-talk) |
| Interruption/truncation | Full feature support | [`interrupt(played_ms=...)`](turns.md#barge-in) records the heard cutoff |
| Input transcription | Limited parameter support | Requires a [compatible transcription deployment](#input-transcription-deployment) in the Azure resource |
| Native tools | Unsupported | The API offers remote MCP servers (plus Foundry tools and agents on Voice Live) but no web or file search; Pydantic AI doesn't expose the MCP support yet ([#9032](https://github.com/pydantic/pydantic-ai/issues/9032)), so configure [local fallbacks](tools.md#native-tools) |
| Tools revealed mid-session | Full feature support | [Revealed tools](tools.md#tools-revealed-mid-session) are sent with `session.update`, on the GA API and Voice Live |
| Browser WebRTC | Limited parameter support | [GA only](#browser-webrtc-and-microsoft-entra-id) |
| Speech timestamps | Limited parameter support | Per word, on [Voice Live with an Azure voice](#speech-timestamps) only |
| Usage | Full feature support | Token, audio, and cache breakdowns |
| Reconnection | Full feature support | Pydantic AI [replays completed local history](lifecycle.md#state-restoration); in-flight media is lost |

See [Audio, images, and transcripts](audio.md), [Turns and interruptions](turns.md),
[Tools](tools.md), and [Connection lifecycle](lifecycle.md) for the provider-agnostic workflows.

## Provider-specific quirks

- A failed input transcription leaves the user turn represented as
  [retained audio](history.md#retaining-audio) when available, or as a content-less `SpeechPart`
  otherwise.
- Azure AI Voice Live rides the same model behind `azure_voice_live=True`, against its own
  resource and beta session protocol; browser WebRTC is GA-only for now.
- Voice Live's informational `warning` events are raised as Python `UserWarning`s, so escalating
  warnings to errors ends the session.
- Voice Live closes the connection right after a `session_output_overflow` error, which it can send
  during a long spoken reply. Without a [reconnect policy](lifecycle.md#reconnecting), the error is
  reported as a non-recoverable
  [`RealtimeSessionErrorEvent`][pydantic_ai.realtime.RealtimeSessionErrorEvent] and the session raises a
  [`RealtimeError`][pydantic_ai.realtime.RealtimeError]; with one, the error is recoverable and the
  session reconnects.
