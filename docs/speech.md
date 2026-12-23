# Speech Synthesis

Pydantic AI provides a provider-agnostic text-to-speech (TTS) interface through [`SpeechGenerator`][pydantic_ai.speech.SpeechGenerator] and [`SpeechModel`][pydantic_ai.speech.SpeechModel], mirroring [`Transcriber`][pydantic_ai.transcription.Transcriber], [`ImageGenerator`][pydantic_ai.images.ImageGenerator], and [`Embedder`][pydantic_ai.embeddings.Embedder].

For live bidirectional voice conversations with tools and turn-taking, use [Realtime](realtime/overview.md) instead.

## Basic Usage

```python
from pydantic_ai import SpeechGenerator

generator = SpeechGenerator('{{ openai:speech }}')


async def main():
    result = await generator.generate('Hello world!', settings={'voice': 'alloy', 'output_format': 'wav'})
    print(result.output_format)
    #> wav
    part = result.to_speech_part()
    print(part.speaker)
    #> assistant
```

Synchronous wrappers are also available via `generator.generate_sync(...)` and `generator.generate_stream_sync(...)`.

## Supported Providers

| Provider | Prefix | Install Extra | Env Var | Models | Streaming | Timestamps | Usage / Cost |
|---|---|---|---|---|---|---|---|
| OpenAI | `openai:` | `openai` | `OPENAI_API_KEY` | `gpt-4o-mini-tts`, `gpt-4o-mini-tts-2025-12-15`, `tts-1`, `tts-1-hd` | Yes | No (`UnsupportedSettingWarning`) | Tokens (`gpt-4o-mini-tts*`, `sse` default) or `input_characters` (`tts-1*`) |
| ElevenLabs | `elevenlabs:` | _(core)_ | `ELEVENLABS_API_KEY` | `eleven_v3`, `eleven_flash_v2_5`, `eleven_turbo_v2_5`, `eleven_multilingual_v2` | Yes | Yes (word-level from character alignment) | `input_characters` (`character-cost` header, fallback `len(text)`) |
| Google Gemini TTS | `google:`, `google-cloud:` | `google` | `GOOGLE_API_KEY` (or `GEMINI_API_KEY`) | `gemini-3.8-flash-tts`, `gemini-3.8-flash-lite-tts`, `gemini-3.1-flash-tts-preview`, `gemini-2.5-flash-preview-tts`, `gemini-2.5-pro-preview-tts` | Yes | No (`UnsupportedSettingWarning`) | Tokens (`input_tokens`, `output_tokens`, `output_audio_tokens`) |
| Fish Audio | `fishaudio:` | _(core)_ | `FISH_API_KEY` | `s3-pro`, `s3-pro-free`, `drama-3`, `s2-pro`, `s1` | Yes | Yes (word-level alignment) | `usage.details['input_utf8_bytes']` (no `genai-prices` v2 byte unit yet) |

Gateway routes `gateway/openai:<model>` and `gateway/google:<model>` are also supported. Unsupported provider prefixes raise `UserError` before credential lookup.

## Streaming Audio

Use `generate_stream()` (or `generate_stream_sync()`, backed by `SyncStreamBridge`) to iterate raw audio chunks or structured stream events (`SpeechAudioChunk`, `SpeechTimestampEvent`, `SpeechFinishEvent`):

```python
from pydantic_ai import SpeechGenerator

generator = SpeechGenerator('{{ elevenlabs:speech }}')


async def main():
    async with generator.generate_stream(
        'Hello world!',
        settings={'voice': 'JBFqnCBsd6RMkjVDRZzb', 'timestamps': True},
        retain_audio=True,
    ) as stream:
        async for chunk in stream.stream_audio():
            assert len(chunk) > 0
        result = await stream.get_result()
        print(len(result.timestamps) > 0)
        #> True
```

Audio chunks are dropped after iteration unless `retain_audio=True`. Calling `get_result()` on an uniterated stream drains it and returns a complete [`SpeechResult`][pydantic_ai.speech.SpeechResult]; calling `get_result()` after iterating without `retain_audio=True` raises `UserError`.

## Shared & Provider-Specific Settings

[`SpeechSettings`][pydantic_ai.speech.SpeechSettings] carries portable settings shared across providers:

- `voice`: voice identifier (required by OpenAI and ElevenLabs)
- `output_format`: `'mp3'`, `'wav'`, `'pcm'`, `'opus'`, `'flac'`, or `'aac'`
- `sample_rate`: output sample rate in Hz (OpenAI and Google Gemini TTS are fixed at 24,000 Hz)
- `speed`: playback speed multiplier (`> 0`)
- `language`: target ISO-639-1 or BCP-47 language tag (ignored by auto-detecting providers)
- `timestamps`: request word-level [`SpeechTimestamp`][pydantic_ai.messages.SpeechTimestamp] alignment
- `timeout`, `extra_headers`, `extra_body`

Provider-prefixed subclasses add native controls:

- [`OpenAISpeechSettings`][pydantic_ai.speech.openai.OpenAISpeechSettings]: `openai_instructions`, `openai_stream_format` (`'sse'` default on `gpt-4o-mini-tts*` so token usage and `cost()` work out of the box; opt out with `'audio'` for raw bytes, which sets `usage.unmeasured_requests=1`).
- [`ElevenLabsSpeechSettings`][pydantic_ai.speech.elevenlabs.ElevenLabsSpeechSettings]: `elevenlabs_output_format`, `elevenlabs_stability`, `elevenlabs_similarity_boost`, `elevenlabs_style`, `elevenlabs_use_speaker_boost`, `elevenlabs_previous_text`, `elevenlabs_next_text`, `elevenlabs_previous_request_ids`, `elevenlabs_next_request_ids`, `elevenlabs_seed`, `elevenlabs_apply_text_normalization`.
- [`GoogleSpeechSettings`][pydantic_ai.speech.google.GoogleSpeechSettings]: `google_instructions`, `google_multi_speaker_voices`.
- [`FishAudioSpeechSettings`][pydantic_ai.speech.fishaudio.FishAudioSpeechSettings]: `fishaudio_volume`, `fishaudio_temperature`, `fishaudio_top_p`, `fishaudio_latency`, `fishaudio_chunk_length`, `fishaudio_normalize`, `fishaudio_mp3_bitrate`, `fishaudio_opus_bitrate`, `fishaudio_pronunciation_dictionary`. Mandatory HTTP `model` header is always set from `model_name`.

## WAV Headers & PCM Conversion

Streaming WAV endpoints (including OpenAI `tts-1` and `gpt-4o-mini-tts` and Fish Audio) emit placeholder RIFF/data chunk sizes such as `0xFFFFFFFF` because total byte length is unknown when headers are sent. Batch `generate()` and `StreamedSpeechResult.get_result()` automatically patch those headers to match the actual buffer length so `wave.open()` and decoders report exact duration. For live streaming playback via `stream_audio()`, prefer `'pcm'` or `'mp3'`/`'opus'`.

[`SpeechResult.to_wav()`][pydantic_ai.speech.SpeechResult.to_wav] returns WAV audio as-is or wraps mono 16-bit PCM using `sample_rate`, and raises `UserError` for compressed formats.

## Testing

Use [`TestSpeechModel`][pydantic_ai.speech.TestSpeechModel] with `generator.override(model=...)`:

```python
from pydantic_ai import SpeechGenerator
from pydantic_ai.speech import TestSpeechModel

test_model = TestSpeechModel()
generator = SpeechGenerator('{{ openai:speech }}')


async def main():
    with generator.override(model=test_model):
        result = await generator.generate('Hello world!', settings={'voice': 'alloy'})
        print(test_model.last_text)
        #> Hello world!
        print(result.output_format)
        #> wav
```

## Building Custom Speech Models

To integrate a text-to-speech backend Pydantic AI does not ship (such as a local TTS server), subclass [`SpeechModel`][pydantic_ai.speech.SpeechModel]:

```python {title="custom_speech_model.py"}
from pydantic_ai.messages import BinaryAudio
from pydantic_ai.speech import SpeechModel, SpeechResult, SpeechSettings


class MyCustomSpeechModel(SpeechModel):
    @property
    def model_name(self) -> str:
        return 'my-custom-tts'

    @property
    def system(self) -> str:
        return 'my-provider'

    async def generate(self, text: str, *, settings: SpeechSettings | None = None) -> SpeechResult:
        text, merged = self.prepare_generate(text, settings)

        # Call your TTS backend here
        audio_bytes = b'...'  # Placeholder
        output_format = merged.get('output_format') or 'wav'

        return SpeechResult(
            audio=BinaryAudio(data=audio_bytes, media_type=f'audio/{output_format}'),
            text=text,
            output_format=output_format,
            model_name=self.model_name,
            provider_name=self.system,
        )
```

`prepare_generate()` validates non-empty text, merges default settings under per-call overrides, and checks portable setting invariants. Override `generate_stream()` for incremental streaming and `_default_profile()` to advertise capabilities.

## OpenTelemetry Instrumentation

Enable tracing and metrics with `SpeechGenerator(..., instrument=True)` or `SpeechGenerator.instrument_all(True)`:

- Operation: `gen_ai.operation.name='speech_generation'`, `gen_ai.output.type='speech'`.
- Operational settings (`timeout`, `voice`, `output_format`, `sample_rate`, `speed`, `language`, `timestamps`) are always recorded on spans.
- `pydantic_ai.speech.input_text` is recorded only when `include_content=True`; `pydantic_ai.speech.settings` is recorded only when both `include_content=True` and `include_model_request_parameters=True`.
- Speech response metadata is recorded under `pydantic_ai.speech.*` (`output_format`, `media_type`, `audio_bytes`, `timestamp_count`, `sample_rate`, `duration_seconds`).
- Synthesized audio bytes, `extra_headers`, and `extra_body` are excluded from speech span attributes even when `include_content=True`; uncaught error messages and tracebacks are recorded on spans only when `include_content=True`.
- Cost prefers gateway-reported `result.usage.cost`, falling back to `genai-prices`.
- Streaming calls record `time_to_first_chunk_histogram` (`gen_ai.client.operation.time_to_first_chunk`).
