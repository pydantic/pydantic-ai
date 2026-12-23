---
title: Transcription
description: "Transcribe recorded speech to text with Pydantic AI's Transcriber API across OpenAI, Groq, ElevenLabs, Deepgram, Cohere, Fish Audio, and OpenAI-compatible providers."
---

# Transcription

Pydantic AI provides a provider-agnostic API for batch speech-to-text: one request per audio clip, audio in and text out.
Use [`Transcriber`][pydantic_ai.transcription.Transcriber] when your application needs the words in a recording, for
example to answer a voice message with an agent whose model doesn't take audio input.

For live, bidirectional voice conversations with an agent, use [realtime](realtime/overview.md) instead.

## Quick Start

Install the optional group for the provider you want to use, for example OpenAI:

```bash
pip/uv-add "pydantic-ai-slim[openai]"
```

Set its API key as an environment variable:

```bash
export OPENAI_API_KEY='your-api-key'
```

Then pass a provider-prefixed model name to [`Transcriber`][pydantic_ai.transcription.Transcriber], and call
[`transcribe()`][pydantic_ai.transcription.Transcriber.transcribe] with the audio:

```python {title="transcription_quickstart.py"}
from pydantic_ai import AudioUrl, Transcriber

transcriber = Transcriber('{{ openai:transcription }}')


async def main():
    result = await transcriber.transcribe(AudioUrl('https://example.com/voice-message.ogg'))
    print(result.text)
    #> Hi, I'd like to book a table for two tonight at seven.
```

_(This example is complete, it can be run "as is" — you'll need to add `asyncio.run(main())` to run `main`.)_

[`transcribe_sync()`][pydantic_ai.transcription.Transcriber.transcribe_sync] provides the same interface for synchronous code.

## Audio Input

The audio can be an [`AudioUrl`][pydantic_ai.messages.AudioUrl], a [`VideoUrl`][pydantic_ai.messages.VideoUrl], or
[`BinaryContent`][pydantic_ai.messages.BinaryContent] (including [`BinaryAudio`][pydantic_ai.messages.BinaryAudio])
holding audio bytes. The media type tells the provider how
the audio is encoded, so `BinaryContent` must carry an audio type, or a video type for containers like MP4 and WebM
whose audio track is transcribed.

Providers on their canonical hosted cloud endpoints (Groq, ElevenLabs, and Deepgram) receive `AudioUrl` and `VideoUrl` URLs without downloading them locally unless `force_download=True` is set (custom/self-hosted `base_url`s default to local download unless overridden with `profile={'supports_url_passthrough': True}`).
OpenAI, Cohere, Fish Audio, and any `force_download=True` URL are downloaded within Pydantic AI's per-request download budget (50 MiB per
file).

OpenAI and Groq accept FLAC, MP3, MP4, MPEG, MPGA, M4A, Ogg, WAV, and WebM; Cohere accepts FLAC, MP3, MPEG, MPGA, Ogg, and WAV; Fish Audio Pro accepts WAV, MP3, AAC, M4A, MP4, FLAC, Ogg, Opus, WebM, Matroska, and MOV (`transcribe-1` excludes WebM, Matroska, and MOV); any other media type raises
[`UserError`][pydantic_ai.exceptions.UserError] before a request is made.

## Using Transcription with an Agent

A transcript is plain text, so it can be passed to any agent, including one whose model doesn't take audio input:

```python {title="voice_message_agent.py"}
from pydantic_ai import Agent, BinaryContent, Transcriber

transcriber = Transcriber('{{ openai:transcription }}', settings={'languages': ['en']})
agent = Agent('{{ openai:medium }}', instructions='You take restaurant bookings.')


async def handle_voice_message(audio: bytes) -> str:
    transcript = await transcriber.transcribe(BinaryContent(data=audio, media_type='audio/ogg'))
    result = await agent.run(transcript.text)
    return result.output
```

## Providers

A `'provider:model-name'` string configures the provider from its usual environment variables.
[`KnownTranscriptionModelName`][pydantic_ai.transcription.KnownTranscriptionModelName] carries the names Pydantic AI
recognizes for autocompletion; any other name is passed through unchanged.

| Provider | Prefix | Install Extra | Env Var | URL Passthrough | Diarization | Timestamps | Keyterms | Notes |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| [OpenAI](#openai) | `openai:`, `azure:`, `gateway/openai:` | `openai` | `OPENAI_API_KEY` | No | No | `whisper-1` (`word`, `segment`) | No | `gpt-transcribe` supports multi-language hints |
| [Groq](#groq) | `groq:`, `gateway/groq:` | `groq` | `GROQ_API_KEY` | Yes | No | `word`, `segment` | No | `whisper-large-v3-turbo` and `whisper-large-v3` |
| [ElevenLabs](#elevenlabs) | `elevenlabs:` | _(core)_ | `ELEVENLABS_API_KEY` | Yes | Yes | `word` (`character` via provider setting) | Yes | `scribe_v3` supports secondary language hints |
| [Deepgram](#deepgram) | `deepgram:` | _(core)_ | `DEEPGRAM_API_KEY` | Yes | Yes | `word`, `segment` | `nova-3` | `nova-3` supports multi-language code-switching |
| [Cohere](#cohere) | `cohere:` | `cohere` | `CO_API_KEY` | No | No | `2.0` (`word`) | No | `cohere-transcribe-2.0` / `2.0-nano` / `03-2026` |
| [Fish Audio](#fish-audio) | `fishaudio:` | _(core)_ | `FISH_API_KEY` | No | Pro | `word`, `segment` (Pro) | `transcribe-2-pro` | `transcribe-2-pro` / `transcribe-1-pro` |

### OpenAI

[`OpenAITranscriptionModel`][pydantic_ai.transcription.openai.OpenAITranscriptionModel] works with OpenAI's
[speech-to-text models](https://developers.openai.com/api/docs/guides/speech-to-text), such as `gpt-transcribe` and
`whisper-1`.

Install `pydantic-ai-slim[openai]`, set `OPENAI_API_KEY`, and use the `openai:` prefix — or build the model yourself to
configure the provider:

```python {title="openai_transcription_model.py"}
from pydantic_ai import Transcriber
from pydantic_ai.providers.openai import OpenAIProvider
from pydantic_ai.transcription.openai import OpenAITranscriptionModel

model = OpenAITranscriptionModel(
    '{{ openai:transcription.name }}',
    provider=OpenAIProvider(api_key='your-api-key'),
)
transcriber = Transcriber(model)
```

#### OpenAI-Compatible Providers {#openai-compatible}

Since [`OpenAITranscriptionModel`][pydantic_ai.transcription.openai.OpenAITranscriptionModel] uses the same provider
system as [`OpenAIChatModel`][pydantic_ai.models.openai.OpenAIChatModel], you can use it with any
[OpenAI-compatible provider](models/overview.md#openai-compatible-providers) that serves `/audio/transcriptions`:

```python {title="openai_compatible_transcription.py"}
from pydantic_ai import Transcriber
from pydantic_ai.providers.openai_compatible import OpenAICompatibleProvider
from pydantic_ai.transcription.openai import OpenAITranscriptionModel

model = OpenAITranscriptionModel(
    'whisper-large-v3',
    provider=OpenAICompatibleProvider(
        'custom-stt',
        base_url='https://stt.example.com/v1',
        api_key='your-api-key',
    ),
)
transcriber = Transcriber(model)
```

Providers with a dedicated OpenAI-client provider class, like [`AzureProvider`][pydantic_ai.providers.azure.AzureProvider],
also take the shorthand syntax, such as `Transcriber('azure:whisper')` with your Azure deployment name. Check that your
provider serves the transcription model you want to use: a provider that doesn't raises
[`ModelHTTPError`][pydantic_ai.exceptions.ModelHTTPError].

### Groq

[`GroqTranscriptionModel`][pydantic_ai.transcription.groq.GroqTranscriptionModel] calls Groq's native Whisper API
(install `pydantic-ai-slim[groq]`, set `GROQ_API_KEY`):

```python {title="groq_transcription.py" test="skip - requires GROQ_API_KEY"}
from pydantic_ai import Transcriber

transcriber = Transcriber('groq:whisper-large-v3-turbo')
```

It supports remote URL passthrough, word and segment timestamps, `groq_prompt`, and `groq_temperature`.

### ElevenLabs

[`ElevenLabsTranscriptionModel`][pydantic_ai.transcription.elevenlabs.ElevenLabsTranscriptionModel] calls ElevenLabs'
Scribe API directly over HTTP (no extra dependency required; set `ELEVENLABS_API_KEY`):

```python {title="elevenlabs_transcription.py" test="skip - requires ELEVENLABS_API_KEY"}
from pydantic_ai import Transcriber

transcriber = Transcriber('elevenlabs:scribe_v2')
```

It supports remote URL passthrough (`cloud_storage_url`), speaker diarization, word and character timestamps,
`keyterms`, audio-event tagging, multichannel transcripts, and entity detection via
[`ElevenLabsTranscriptionSettings`][pydantic_ai.transcription.elevenlabs.ElevenLabsTranscriptionSettings].

### Deepgram

[`DeepgramTranscriptionModel`][pydantic_ai.transcription.deepgram.DeepgramTranscriptionModel] calls Deepgram's
`/v1/listen` API directly over HTTP via [`DeepgramProvider`][pydantic_ai.providers.deepgram.DeepgramProvider] (no extra
dependency required; set `DEEPGRAM_API_KEY`):

```python {title="deepgram_transcription.py" test="skip - requires DEEPGRAM_API_KEY"}
from pydantic_ai import Transcriber

transcriber = Transcriber('deepgram:nova-3')
```

It supports remote URL passthrough, multi-language code-switching (`nova-3`), diarization, word and utterance
timestamps, `keyterms` (`nova-3`), smart formatting, multichannel billing, and PII redaction via
[`DeepgramTranscriptionSettings`][pydantic_ai.transcription.deepgram.DeepgramTranscriptionSettings].

!!! note "Query-string logging for `keyterms`"
    Deepgram passes `keyterms` and `deepgram_keywords` in the `/v1/listen` URL query string. Deployments passing
    sensitive terms (such as patient or customer names) should strip query strings from HTTP client and proxy logs
    (or raise the `httpx2` logger level above `INFO`) in addition to setting `include_content=False` and
    `deepgram_redact_usage=True`.

### Cohere

[`CohereTranscriptionModel`][pydantic_ai.transcription.cohere.CohereTranscriptionModel] calls Cohere's
`/v2/audio/transcriptions` API using [`CohereProvider`][pydantic_ai.providers.cohere.CohereProvider] (install
`pydantic-ai-slim[cohere]`, set `CO_API_KEY`):

```python {title="cohere_transcription.py" test="skip - requires CO_API_KEY"}
from pydantic_ai import Transcriber

transcriber = Transcriber('cohere:cohere-transcribe-2.0')
```

`cohere-transcribe-2.0` and `cohere-transcribe-2.0-nano` support automatic language detection, word timestamps, and
`cohere_transcript_mode` (`'clean'` or `'verbatim'`) via
[`CohereTranscriptionSettings`][pydantic_ai.transcription.cohere.CohereTranscriptionSettings]. `cohere-transcribe-03-2026`
requires an explicit ISO-639-1 language in `languages`.

### Fish Audio

[`FishAudioTranscriptionModel`][pydantic_ai.transcription.fishaudio.FishAudioTranscriptionModel] calls Fish Audio's
`/v1/asr` API directly over HTTP via [`FishAudioProvider`][pydantic_ai.providers.fishaudio.FishAudioProvider] (no extra
dependency required; set `FISH_API_KEY`):

```python {title="fishaudio_transcription.py" test="skip - requires FISH_API_KEY"}
from pydantic_ai import Transcriber

transcriber = Transcriber('fishaudio:transcribe-2-pro')
```

`transcribe-2-pro` supports word timestamps (`segments`, no speaker labels), speaker diarization (turn-level
`speaker_turns`, mapped into `result.timestamps` when `timestamps='segment'`, when `timestamps=True` with
`diarize=True`, or when `diarize=True` is set without `timestamps`), `keyterms`, `fishaudio_tag_audio_events`,
`fishaudio_num_speakers` / `fishaudio_min_speakers` / `fishaudio_max_speakers`, `fishaudio_text_format`
(`'written'` or `'spoken'`), and `fishaudio_verbatim` via
[`FishAudioTranscriptionSettings`][pydantic_ai.transcription.fishaudio.FishAudioTranscriptionSettings].
`transcribe-1-pro` supports diarization, word and turn timestamps, `fishaudio_tag_audio_events`, and speaker counts,
but warns about and omits `keyterms`, `fishaudio_text_format`, and `fishaudio_verbatim`.

## Settings

[`TranscriptionSettings`][pydantic_ai.transcription.TranscriptionSettings] holds the settings shared across providers:

- `languages`: [ISO-639-1](https://en.wikipedia.org/wiki/List_of_ISO_639-1_codes) or BCP-47 language codes. Pass them
  whenever the spoken language is known, because automatic detection can guess wrong on short or accented clips. Models
  with `supports_multiple_languages=True` receive the full list; single-language models use the first entry and emit an
  [`UnsupportedSettingWarning`][pydantic_ai.exceptions.UnsupportedSettingWarning] when more than one language is passed.
- `timestamps`: `True` (provider default granularity), `False` (disable timestamps), `'word'`, or `'segment'`.
- `diarize`: enable or disable speaker diarization (`SpeechTimestamp.speaker_id`).
- `keyterms`: domain terms, names, or phrases to bias recognition toward.
- `timeout`: per-request timeout in seconds.
- `extra_headers`, `extra_body`, `extra_query`: low-level HTTP request escape hatches.

Pass defaults to [`Transcriber`][pydantic_ai.transcription.Transcriber] for every call, or pass `settings=` to a single
[`transcribe()`][pydantic_ai.transcription.Transcriber.transcribe] call to override them:

```python {title="transcription_settings.py"}
from pydantic_ai import BinaryContent, Transcriber

# Default settings for all calls
transcriber = Transcriber('{{ openai:transcription }}', settings={'languages': ['de']})


async def transcribe_english(audio: BinaryContent) -> str:
    # Override the language for this call
    result = await transcriber.transcribe(audio, settings={'languages': ['en']})
    return result.text
```

### Model Profiles

Each adapter declares a [`TranscriptionModelProfile`][pydantic_ai.transcription.TranscriptionModelProfile] describing what
the model supports (`supports_multiple_languages`, `supports_diarization`,
`supported_timestamp_granularities`, `supports_keyterms`, `supports_url_passthrough`). When a shared setting is unsupported by the active profile, Pydantic AI
emits [`UnsupportedSettingWarning`][pydantic_ai.exceptions.UnsupportedSettingWarning].

You can override a model's profile — for example, when an Azure OpenAI deployment uses a custom name that serves a
multi-language model:

```python {title="transcription_profile_override.py" test="skip - requires Azure OpenAI credentials"}
from pydantic_ai import Transcriber
from pydantic_ai.transcription.openai import OpenAITranscriptionModel

model = OpenAITranscriptionModel(
    'my-custom-gpt-transcribe-deployment',
    provider='azure',
    profile={'supports_multiple_languages': True},
)
transcriber = Transcriber(model)
```

### Provider-Specific Settings

Each adapter exposes a `TranscriptionSettings` subclass with provider-prefixed fields — see the
[transcription API reference](api/transcription.md). Pass `timestamps='word'` and `diarize=True` on a
provider such as [`DeepgramTranscriptionModel`][pydantic_ai.transcription.deepgram.DeepgramTranscriptionModel] to get
speaker-attributed word timestamps:

```python {title="deepgram_transcription_timestamps.py"}
from pydantic_ai import BinaryContent, Transcriber
from pydantic_ai.transcription.deepgram import DeepgramTranscriptionSettings

transcriber = Transcriber('deepgram:nova-3')


async def print_subtitles(audio: BinaryContent) -> None:
    result = await transcriber.transcribe(
        audio,
        settings=DeepgramTranscriptionSettings(
            timestamps='word',
            diarize=True,
            deepgram_smart_format=True,
        ),
    )
    for ts in result.timestamps:
        end_ms = ts.start_ms + ts.duration_ms
        speaker = f'{ts.speaker_id}: ' if ts.speaker_id else ''
        print(f'[{ts.start_ms / 1000:.1f}s - {end_ms / 1000:.1f}s] {speaker}{ts.text}')
```

## Results and Usage

[`TranscriptionResult`][pydantic_ai.transcription.TranscriptionResult] carries the transcript `text`, detected
`language` (when reported by the provider, normalized to ISO-639-1 / BCP-47 when mappable — e.g. `'english'` or
`'eng'` maps to `'en'`, `'auto'` maps to `None`, while ISO-639-3-only or region tags like `'yue'` and `'en-US'`
pass through — with the raw provider string preserved in `provider_details`), timed `timestamps`
([`SpeechTimestamp`][pydantic_ai.messages.SpeechTimestamp] entries in milliseconds, with optional `speaker_id` when
diarization is enabled, matching realtime's [`SpeechPart.timestamps`][pydantic_ai.messages.SpeechPart.timestamps]),
request `usage`, model and provider identity, and any `provider_details` returned by the backend. Call
[`to_speech_part()`][pydantic_ai.transcription.TranscriptionResult.to_speech_part] to convert a result into a message-history [`SpeechPart`][pydantic_ai.messages.SpeechPart].

Transcription models are billed either by audio duration — reporting `audio_seconds` in
[`usage`][pydantic_ai.transcription.TranscriptionResult.usage] (with multichannel providers like Deepgram reporting
billed channel-seconds) — or by token, reporting `input_tokens`, `output_tokens`, and `input_audio_tokens`.
When a provider omits usage and duration, `usage.unmeasured_requests` is set to `1` and
[`cost()`][pydantic_ai.transcription.TranscriptionResult.cost] raises `ValueError` rather than silently returning zero.
Otherwise, `cost()` uses [`genai-prices`](https://github.com/pydantic/genai-prices) to price the request:

```python {title="transcription_result.py"}
from decimal import Decimal

from pydantic_ai import AudioUrl, Transcriber

transcriber = Transcriber('{{ openai:transcription }}')


async def transcription_cost(audio: AudioUrl) -> Decimal:
    result = await transcriber.transcribe(audio)
    # Duration-billed models report `result.usage.audio_seconds`; token-billed models report tokens
    return result.cost().total_price
```

## Error Handling

Transcription raises the same categorized exceptions as the rest of Pydantic AI:

- [`UserError`][pydantic_ai.exceptions.UserError] when the request cannot be built, such as for audio in a format the
  provider doesn't accept.
- [`ModelHTTPError`][pydantic_ai.exceptions.ModelHTTPError] and categorized
  [`ModelAPIError`][pydantic_ai.exceptions.ModelAPIError] subclasses (such as
  [`ModelRateLimitError`][pydantic_ai.exceptions.ModelRateLimitError],
  [`ModelAuthenticationError`][pydantic_ai.exceptions.ModelAuthenticationError], and
  [`ModelRequestRejectedError`][pydantic_ai.exceptions.ModelRequestRejectedError]) for 4xx and 5xx provider responses,
  and [`ModelConnectionError`][pydantic_ai.exceptions.ModelConnectionError] /
  [`ModelTimeoutError`][pydantic_ai.exceptions.ModelTimeoutError] when the provider cannot be reached or times out.

## Instrumentation

Enable OpenTelemetry instrumentation for one transcriber or for all transcribers:

```python {title="instrumented_transcription.py"}
import logfire

from pydantic_ai import Transcriber

logfire.configure()

transcriber = Transcriber('{{ openai:transcription }}', instrument=True)

# Or instrument all transcribers globally
Transcriber.instrument_all()
```

Each call opens a span named `transcription {model}` carrying `gen_ai.operation.name='transcription'` and
`gen_ai.output.type='text'`, with the model identity, usage, cost, `timestamp_count`, and operational settings
(`pydantic_ai.request.languages`, `pydantic_ai.request.timestamps`, `pydantic_ai.request.diarize`,
`pydantic_ai.request.timeout`). `transcription` is a custom operation name: the OpenTelemetry GenAI conventions
enumerate no value for speech-to-text. When
[`include_content`][pydantic_ai.models.instrumented.InstrumentationSettings] is disabled, the transcript and
`transcription_settings` dict are omitted while operational `pydantic_ai.request.*` attributes are still recorded.
Audio bytes, request URLs, `extra_headers`, `extra_body`, and `extra_query` are excluded from transcription span
attributes even when `include_content` is enabled; an uncaught error's message (such as a failed URL download) is
recorded only when `include_content` is enabled.

See the [Debugging and Monitoring guide](logfire.md) for more details on using Logfire with Pydantic AI.

## Testing

Use [`TestTranscriptionModel`][pydantic_ai.transcription.TestTranscriptionModel] for deterministic tests without API
calls:

```python {title="test_transcription.py"}
from pydantic_ai import BinaryContent, Transcriber
from pydantic_ai.transcription import TestTranscriptionModel


async def test_voice_message_workflow():
    transcriber = Transcriber('{{ openai:transcription }}')
    test_model = TestTranscriptionModel(text='Book a table for two.')

    with transcriber.override(model=test_model):
        audio = BinaryContent(data=b'...', media_type='audio/ogg')
        result = await transcriber.transcribe(audio, settings={'languages': ['en']})

        assert result.text == 'Book a table for two.'

        # Check what audio and settings were used
        assert test_model.last_audio == audio
        assert test_model.last_settings == {'languages': ['en']}
```

Setting [`ALLOW_MODEL_REQUESTS`][pydantic_ai.models.ALLOW_MODEL_REQUESTS] to `False` also blocks transcription requests,
so a transcriber you forgot to override raises instead of quietly calling the provider.

## Building Custom Transcription Models

To integrate a speech-to-text provider Pydantic AI does not ship, subclass
[`TranscriptionModel`][pydantic_ai.transcription.TranscriptionModel]:

```python {title="custom_transcription_model.py"}
from pydantic_ai.transcription import (
    TranscriptionInput,
    TranscriptionModel,
    TranscriptionResult,
    TranscriptionSettings,
)


class MyCustomTranscriptionModel(TranscriptionModel):
    @property
    def model_name(self) -> str:
        return 'my-custom-model'

    @property
    def system(self) -> str:
        return 'my-provider'

    async def transcribe(
        self, audio: TranscriptionInput, *, settings: TranscriptionSettings | None = None
    ) -> TranscriptionResult:
        settings = self.prepare_transcribe(audio, settings)

        # Call your transcription API here
        text = '...'  # Placeholder

        return TranscriptionResult(text, model_name=self.model_name, provider_name=self.system)
```

`prepare_transcribe()` validates the audio input and merges the model's own default settings under the ones passed in,
so a subclass gets the same portable behavior as the built-in adapters.

Use [`WrapperTranscriptionModel`][pydantic_ai.transcription.WrapperTranscriptionModel] if you want to wrap an existing
model to add custom behavior like caching or logging.
