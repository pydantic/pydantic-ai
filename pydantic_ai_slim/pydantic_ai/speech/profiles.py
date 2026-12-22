"""Speech model profiles, mirroring [`pydantic_ai.profiles`][pydantic_ai.profiles] and [`pydantic_ai.transcription`][pydantic_ai.transcription]."""

from __future__ import annotations as _annotations

from collections.abc import Callable

from typing_extensions import TypeAliasType, TypedDict

from .settings import SpeechOutputFormat


class SpeechModelProfile(TypedDict, total=False):
    """Describes what a [`SpeechModel`][pydantic_ai.speech.SpeechModel] supports.

    All fields are optional. Absent boolean flags default to `False`, and absent set fields default to
    an empty `frozenset`. Pass a partial `SpeechModelProfile` (or a callable transforming the resolved
    profile) as `profile=` on a speech model to override defaults.
    """

    supports_streaming: bool
    """Whether the model streams synthesized audio chunks incrementally via `generate_stream()`. Default: `False`."""

    supports_timestamps: bool
    """Whether the model can return word-level alignment timestamps when `timestamps=True`. Default: `False`."""

    supported_output_formats: frozenset[SpeechOutputFormat]
    """The normalized audio output formats this model supports. Default: empty `frozenset`."""

    supports_instructions: bool
    """Whether the model accepts voice-style instructions (e.g. `openai_instructions`). Default: `False`."""

    supports_sse_stream_format: bool
    """Whether the model supports SSE streaming with usage reporting (e.g. OpenAI `openai_stream_format='sse'`). Default: `False`."""

    default_stream_output_format: SpeechOutputFormat
    """Default output format used by `generate_stream()` when `output_format` is omitted."""


DEFAULT_SPEECH_PROFILE: SpeechModelProfile = {
    'supports_streaming': False,
    'supports_timestamps': False,
    'supported_output_formats': frozenset(),
    'supports_instructions': False,
    'supports_sse_stream_format': False,
}
"""Default speech model profile values."""


SpeechModelProfileSpec = TypeAliasType(
    'SpeechModelProfileSpec',
    'SpeechModelProfile | Callable[[SpeechModelProfile], SpeechModelProfile]',
)
"""What a user may pass as a speech model's `profile=`, mirroring [`ModelProfileSpec`][pydantic_ai.profiles.ModelProfileSpec].

Either a partial [`SpeechModelProfile`][pydantic_ai.speech.SpeechModelProfile] merged over the model's
default profile, or a callable transforming the resolved profile.
"""


def merge_speech_profile(base: SpeechModelProfile | None, *overrides: SpeechModelProfile | None) -> SpeechModelProfile:
    """Merge speech model profiles, with later layers overriding earlier ones."""
    resolved: SpeechModelProfile = {}
    if base:
        resolved.update(base)
    for override in overrides:
        if override:
            resolved.update(override)
    return resolved
