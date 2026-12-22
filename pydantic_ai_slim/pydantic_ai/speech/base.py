from __future__ import annotations

import inspect
from abc import ABC, abstractmethod
from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager
from typing import Any

from pydantic_ai.exceptions import ModelFeatureUnsupportedError, UserError
from pydantic_ai.models import _within_request_download_budget  # pyright: ignore[reportPrivateUsage]

from ._helpers import validate_speech_settings
from .profiles import (
    DEFAULT_SPEECH_PROFILE,
    SpeechModelProfile,
    SpeechModelProfileSpec,
    merge_speech_profile,
)
from .result import SpeechResult, StreamedSpeechResponse
from .settings import SpeechSettings, merge_speech_settings


class SpeechModel(ABC):
    """Abstract base class for text-to-speech models.

    Implement this class to create a custom speech synthesis model. For most use cases, use one of the
    built-in implementations, such as
    [`OpenAISpeechModel`][pydantic_ai.speech.openai.OpenAISpeechModel].
    """

    _settings: SpeechSettings | None = None
    _profile: SpeechModelProfileSpec | None = None

    def __init_subclass__(cls, **kwargs: Any) -> None:
        super().__init_subclass__(**kwargs)
        generate = cls.__dict__.get('generate')
        if inspect.iscoroutinefunction(generate):
            setattr(cls, 'generate', _within_request_download_budget(generate))

    def __init__(
        self,
        *,
        settings: SpeechSettings | None = None,
        profile: SpeechModelProfileSpec | None = None,
    ) -> None:
        """Initialize the model with optional default settings and profile overrides."""
        self._settings = settings
        self._profile = profile

    def _default_profile(self) -> SpeechModelProfile:
        """Return the model's built-in capability profile before any user `profile=` override."""
        return {}

    @property
    def profile(self) -> SpeechModelProfile:
        """The resolved capability profile for this speech model."""
        resolved = merge_speech_profile(DEFAULT_SPEECH_PROFILE, self._default_profile())
        override = self._profile
        if callable(override):
            return override(resolved)
        return merge_speech_profile(resolved, override)

    @property
    def settings(self) -> SpeechSettings | None:
        """Default settings for this model."""
        return self._settings

    @property
    def base_url(self) -> str | None:
        """The base URL for the provider API, if available."""
        return None

    @property
    def supports_streaming(self) -> bool:
        """Whether `generate_stream()` streams synthesized audio chunks incrementally."""
        return bool(self.profile.get('supports_streaming'))

    @property
    @abstractmethod
    def model_name(self) -> str:
        """The name of the speech model."""
        raise NotImplementedError()

    @property
    @abstractmethod
    def system(self) -> str:
        """The speech model provider/system identifier (e.g. `'openai'`)."""
        raise NotImplementedError()

    def prepare_generate(self, text: str, settings: SpeechSettings | None = None) -> tuple[str, SpeechSettings]:
        """Validate non-empty text, merge `self.settings`, and check portable setting invariants."""
        if not isinstance(text, str) or not text.strip():
            raise UserError('Speech synthesis `text` must be a non-empty string.')
        # Read the property rather than `_settings` so wrappers forward the wrapped model's defaults.
        merged = merge_speech_settings(self.settings, settings) or {}
        validate_speech_settings(merged)
        return text, merged

    @abstractmethod
    async def generate(self, text: str, *, settings: SpeechSettings | None = None) -> SpeechResult:
        """Synthesize `text` into audio and return a complete `SpeechResult`."""
        raise NotImplementedError

    @asynccontextmanager
    async def generate_stream(
        self, text: str, *, settings: SpeechSettings | None = None
    ) -> AsyncGenerator[StreamedSpeechResponse]:
        """Stream synthesized audio for `text`, yielding a low-level `StreamedSpeechResponse`."""
        raise ModelFeatureUnsupportedError(
            self.model_name,
            'speech_streaming',
            f'{type(self).__name__} does not support streaming speech synthesis.',
        )
        yield  # pragma: no cover
