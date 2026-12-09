"""Transcription model profiles, mirroring [`pydantic_ai.profiles`][pydantic_ai.profiles] and [`pydantic_ai.realtime`][pydantic_ai.realtime]."""

from __future__ import annotations as _annotations

from collections.abc import Callable

from typing_extensions import TypeAliasType, TypedDict

from ..messages import SpeechTimestampGranularity


class TranscriptionModelProfile(TypedDict, total=False):
    """Describes what a [`TranscriptionModel`][pydantic_ai.transcription.TranscriptionModel] supports.

    All fields are optional. Absent boolean flags default to `False`, and absent set fields default to
    an empty `frozenset`. Pass a partial `TranscriptionModelProfile` (or a callable transforming the
    resolved profile) as `profile=` on a transcription model to override defaults — for example, for a
    custom-named Azure deployment of `gpt-transcribe`.
    """

    supports_multiple_languages: bool
    """Whether the model accepts multiple language hints in one request. Default: `False`.

    When `True`, [`TranscriptionSettings.languages`][pydantic_ai.transcription.TranscriptionSettings.languages]
    is forwarded as a multi-language list. When `False`, adapters use `languages[0]` and emit an
    [`UnsupportedSettingWarning`][pydantic_ai.exceptions.UnsupportedSettingWarning] when more than one
    entry is passed.
    """

    supports_url_passthrough: bool
    """Whether the provider can fetch `AudioUrl` / `VideoUrl` inputs directly server-side. Default: `False`.

    When `True`, adapters pass `audio.url` directly to the provider when `audio.force_download` is `False`
    and download locally via `_download_item` only when `audio.force_download` is `True` or `'allow-local'`.
    When `False`, adapters always download URL inputs locally within Pydantic AI's download budget.
    """

    supports_uploaded_files: bool
    """Whether the model accepts [`UploadedFile`][pydantic_ai.messages.UploadedFile] references. Default: `False`."""

    supports_diarization: bool
    """Whether the model supports speaker diarization via [`TranscriptionSettings.diarize`][pydantic_ai.transcription.TranscriptionSettings.diarize]. Default: `False`."""

    supports_timestamps: bool
    """Whether the model can return timed [`SpeechTimestamp`][pydantic_ai.messages.SpeechTimestamp] entries. Default: `False`."""

    supported_timestamp_granularities: frozenset[SpeechTimestampGranularity]
    """The timestamp granularities (`'word'`, `'segment'`) this model supports. Default: empty `frozenset`."""

    supports_keyterms: bool
    """Whether the model supports structured vocabulary biasing via [`TranscriptionSettings.keyterms`][pydantic_ai.transcription.TranscriptionSettings.keyterms]. Default: `False`."""

    supports_prompt: bool
    """Whether the model accepts a free-text prompt to guide style or spelling. Default: `False`."""

    non_content_settings: frozenset[str]
    """Provider-prefixed setting keys known to carry no user/transcript content, preserved on OpenTelemetry
    spans even when `InstrumentationSettings(include_content=False)`. Default: empty `frozenset` (fails closed).
    """

    secret_settings: frozenset[str]
    """Provider-prefixed setting keys that may carry credentials or tokens and are always stripped from
    OpenTelemetry spans, even when `include_content=True`. Default: empty `frozenset`.
    """


DEFAULT_TRANSCRIPTION_PROFILE: TranscriptionModelProfile = {
    'supports_multiple_languages': False,
    'supports_url_passthrough': False,
    'supports_uploaded_files': False,
    'supports_diarization': False,
    'supports_timestamps': False,
    'supported_timestamp_granularities': frozenset(),
    'supports_keyterms': False,
    'supports_prompt': False,
    'non_content_settings': frozenset(),
    'secret_settings': frozenset(),
}
"""Default transcription model profile values."""


TranscriptionModelProfileSpec = TypeAliasType(
    'TranscriptionModelProfileSpec',
    'TranscriptionModelProfile | Callable[[TranscriptionModelProfile], TranscriptionModelProfile]',
)
"""What a user may pass as a transcription model's `profile=`, mirroring [`ModelProfileSpec`][pydantic_ai.profiles.ModelProfileSpec].

Either a partial [`TranscriptionModelProfile`][pydantic_ai.transcription.TranscriptionModelProfile] merged
over the model's default profile, or a callable transforming the resolved profile.
"""


def merge_transcription_profile(
    base: TranscriptionModelProfile | None, *overrides: TranscriptionModelProfile | None
) -> TranscriptionModelProfile:
    """Merge transcription profiles, with later layers overriding earlier ones."""
    resolved: TranscriptionModelProfile = {}
    if base:
        resolved.update(base)
    for override in overrides:
        if override:
            resolved.update(override)
    return resolved
