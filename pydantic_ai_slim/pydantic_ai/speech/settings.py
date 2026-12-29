from __future__ import annotations

from typing import Literal, TypeAlias

from typing_extensions import TypedDict

SpeechOutputFormat: TypeAlias = Literal['mp3', 'wav', 'pcm', 'opus', 'flac', 'aac']
"""Normalized audio output formats supported across speech synthesis providers."""


class SpeechSettings(TypedDict, total=False):
    """Common settings for configuring text-to-speech models.

    These settings apply across speech synthesis providers. Provider-specific settings classes (e.g.
    [`OpenAISpeechSettings`][pydantic_ai.speech.openai.OpenAISpeechSettings]) extend this with additional
    provider-prefixed options.
    """

    voice: str
    """Voice identifier to synthesize with.

    Required by providers without a default voice (such as OpenAI and ElevenLabs), raising
    [`UserError`][pydantic_ai.exceptions.UserError] when omitted.
    """

    output_format: SpeechOutputFormat
    """Desired output audio container/codec (`'mp3'`, `'wav'`, `'pcm'`, `'opus'`, `'flac'`, `'aac'`).

    Unsupported formats raise [`UserError`][pydantic_ai.exceptions.UserError] rather than silently
    returning a different codec.
    """

    sample_rate: int
    """Desired output sample rate in Hz (e.g. `24000`, `44100`).

    Must be a positive integer. Providers with a fixed rate (OpenAI, Google Gemini TTS at 24,000 Hz)
    raise [`UserError`][pydantic_ai.exceptions.UserError] if another rate is requested.
    """

    speed: float
    """Playback speed multiplier (must be greater than `0`, typically `0.25`–`4.0` depending on provider)."""

    language: str
    """Target spoken language as an ISO-639-1 or BCP-47 tag (e.g. `'en'`, `'pt-BR'`).

    Providers that do not accept a language hint (such as OpenAI and Google Gemini TTS) emit an
    [`UnsupportedSettingWarning`][pydantic_ai.exceptions.UnsupportedSettingWarning].
    """

    timestamps: bool
    """Whether to request word-level [`SpeechTimestamp`][pydantic_ai.messages.SpeechTimestamp] alignment.

    Providers that do not support alignment timestamps emit an
    [`UnsupportedSettingWarning`][pydantic_ai.exceptions.UnsupportedSettingWarning] when `timestamps=True`.
    """

    timeout: float
    """Override the default request timeout for this speech generation call, in seconds."""

    extra_headers: dict[str, str]
    """Extra headers to send to the model.

    Follows the existing `ModelSettings` and `TranscriptionSettings` escape-hatch pattern.
    Prefer provider-prefixed typed settings when a setting is part of the supported public API.
    Never recorded in OpenTelemetry spans.
    """

    extra_body: object
    """Extra body to send to the model.

    Follows the existing `ModelSettings` and `TranscriptionSettings` escape-hatch pattern.
    Prefer provider-prefixed typed settings when a setting is part of the supported public API.
    Never recorded in OpenTelemetry spans.
    """


def merge_speech_settings(base: SpeechSettings | None, overrides: SpeechSettings | None) -> SpeechSettings | None:
    """Merge two sets of speech settings, with overrides taking precedence."""
    # Shallow merge: an override replaces a whole value, including `extra_headers` and `extra_body`.
    if base and overrides:
        return base | overrides
    return base or overrides
