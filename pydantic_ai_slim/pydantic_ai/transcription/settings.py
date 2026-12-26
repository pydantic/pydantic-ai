from __future__ import annotations

from collections.abc import Mapping, Sequence

from typing_extensions import TypedDict

from ..messages import SpeechTimestampGranularity


class TranscriptionSettings(TypedDict, total=False):
    """Common settings for configuring transcription models.

    These settings apply across transcription model providers. Provider-specific settings classes (e.g.
    [`OpenAITranscriptionSettings`][pydantic_ai.transcription.openai.OpenAITranscriptionSettings])
    extend this with additional provider-prefixed options.
    """

    languages: list[str]
    """Expected spoken languages in the audio, as BCP-47 tags (e.g. `['en-US']`, `['pt-BR']`) or
    [ISO-639-1](https://en.wikipedia.org/wiki/List_of_ISO_639-1_codes) primary language subtags
    (e.g. `['en']`, `['en', 'de']`; providers such as ElevenLabs also accept ISO-639-3 codes like `'yue'`).

    When omitted, the provider's default applies (typically automatic language detection, though some
    providers such as Deepgram default to English unless detection is enabled). Models whose
    profile sets `supports_multiple_languages=True` receive the full list; single-language models use the
    first entry and emit an [`UnsupportedSettingWarning`][pydantic_ai.exceptions.UnsupportedSettingWarning]
    when more than one language is passed.
    """

    timestamps: bool | SpeechTimestampGranularity
    """Whether to request timed [`SpeechTimestamp`][pydantic_ai.messages.SpeechTimestamp] entries in
    [`TranscriptionResult.timestamps`][pydantic_ai.transcription.TranscriptionResult.timestamps], and at
    which granularity (`'word'` or `'segment'`).

    Pass `True` to request timestamps at the provider's default granularity, `'word'` or `'segment'` to
    request a specific granularity, or `False` to omit timestamps where optional. Models that don't support
    timestamps (or the requested granularity) emit an
    [`UnsupportedSettingWarning`][pydantic_ai.exceptions.UnsupportedSettingWarning].
    """

    diarize: bool
    """Whether to request speaker diarization, populating
    [`SpeechTimestamp.speaker_id`][pydantic_ai.messages.SpeechTimestamp.speaker_id] where supported.

    Models whose profile sets `supports_diarization=False` emit an
    [`UnsupportedSettingWarning`][pydantic_ai.exceptions.UnsupportedSettingWarning] when `diarize=True`.
    """

    keyterms: Sequence[str]
    """Domain-specific words, names, or phrases to bias recognition toward (e.g. `['Pydantic', 'Logfire']`).

    Distinct from free-text style prompts (`openai_prompt`, `groq_prompt`). Models whose profile sets
    `supports_keyterms=False` emit an
    [`UnsupportedSettingWarning`][pydantic_ai.exceptions.UnsupportedSettingWarning] when `keyterms` is set.
    Treated as content and omitted from telemetry when `include_content=False`.
    """

    timeout: float
    """Override the default request timeout for this transcription call, in seconds."""

    extra_headers: dict[str, str]
    """Extra headers to send to the model.

    This follows the existing `ModelSettings` and `EmbeddingSettings` escape-hatch pattern.
    Prefer provider-prefixed typed settings when a setting is part of the supported public API.
    Never recorded in OpenTelemetry spans.
    """

    extra_body: Mapping[str, object] | None
    """Extra body to send to the model. `None` adds no fields of your own, and clears an `extra_body` set at a lower level.

    This follows the existing `ModelSettings` and `EmbeddingSettings` escape-hatch pattern.
    Prefer provider-prefixed typed settings when a setting is part of the supported public API.
    Never recorded in OpenTelemetry spans.
    """

    extra_query: dict[str, str | int | float | bool | Sequence[str]]
    """Extra query parameters to send to query-configured endpoints (such as Deepgram).

    Sequence values are serialized as repeated query parameters. Never recorded in OpenTelemetry spans.
    """


def merge_transcription_settings(
    base: TranscriptionSettings | None, overrides: TranscriptionSettings | None
) -> TranscriptionSettings | None:
    """Merge two sets of transcription settings, with overrides taking precedence.

    Args:
        base: Base settings (typically from the transcriber or model).
        overrides: Settings that should override the base (typically per-call settings).

    Returns:
        Merged settings, or `None` if both inputs are `None`.
    """
    # A shallow merge: an override replaces a whole value, `extra_headers`, `extra_body`, and
    # `extra_query` included, rather than being merged key by key. Matches `merge_model_settings`.
    if base and overrides:
        return base | overrides
    else:
        return base or overrides
