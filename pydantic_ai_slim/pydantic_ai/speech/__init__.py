from collections.abc import AsyncGenerator, Callable, Generator
from contextlib import asynccontextmanager, contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from typing import Any, ClassVar, Literal, TypeVar

from typing_extensions import TypeAliasType

from pydantic_ai import _utils
from pydantic_ai._sync_stream import SyncStreamBridge
from pydantic_ai.exceptions import UserError
from pydantic_ai.messages import SpeechTimestamp
from pydantic_ai.models.instrumented import InstrumentationSettings
from pydantic_ai.providers import Provider, infer_provider

from .base import SpeechModel
from .instrumented import InstrumentedSpeechModel, instrument_speech_model
from .profiles import (
    DEFAULT_SPEECH_PROFILE,
    SpeechModelProfile,
    SpeechModelProfileSpec,
    merge_speech_profile,
)
from .result import (
    SpeechAudioChunk,
    SpeechFinishEvent,
    SpeechResult,
    SpeechStreamEvent,
    SpeechTimestampEvent,
    StreamedSpeechResponse,
    StreamedSpeechResult,
    SyncStreamedSpeechResult,
)
from .settings import SpeechOutputFormat, SpeechSettings, merge_speech_settings
from .test import TestSpeechModel
from .wrapper import WrapperSpeechModel

__all__ = [
    'DEFAULT_SPEECH_PROFILE',
    'InstrumentedSpeechModel',
    'KnownSpeechModelName',
    'SpeechAudioChunk',
    'SpeechFinishEvent',
    'SpeechGenerator',
    'SpeechModel',
    'SpeechModelProfile',
    'SpeechModelProfileSpec',
    'SpeechOutputFormat',
    'SpeechResult',
    'SpeechSettings',
    'SpeechStreamEvent',
    'SpeechTimestamp',
    'SpeechTimestampEvent',
    'StreamedSpeechResponse',
    'StreamedSpeechResult',
    'SyncStreamedSpeechResult',
    'TestSpeechModel',
    'WrapperSpeechModel',
    'infer_speech_model',
    'instrument_speech_model',
    'merge_speech_profile',
    'merge_speech_settings',
]

KnownSpeechModelName = TypeAliasType(
    'KnownSpeechModelName',
    Literal[
        'openai:gpt-4o-mini-tts',
        'openai:gpt-4o-mini-tts-2025-12-15',
        'openai:tts-1',
        'openai:tts-1-hd',
        'elevenlabs:eleven_v3',
        'elevenlabs:eleven_flash_v2_5',
        'elevenlabs:eleven_turbo_v2_5',
        'elevenlabs:eleven_multilingual_v2',
        'google:gemini-3.8-flash-tts',
        'google:gemini-3.8-flash-lite-tts',
        'google:gemini-3.1-flash-tts-preview',
        'google:gemini-2.5-flash-preview-tts',
        'google:gemini-2.5-pro-preview-tts',
        'fishaudio:s3-pro',
        'fishaudio:s3-pro-free',
        'fishaudio:drama-3',
        'fishaudio:s2-pro',
        'fishaudio:s1',
    ],
)
"""Known model names that can be used with the `model` parameter of [`SpeechGenerator`][pydantic_ai.speech.SpeechGenerator]."""

_ProviderT = TypeVar('_ProviderT', bound=Provider[Any])


def _require_provider(resolved: Provider[Any], expected: type[_ProviderT], model_cls: str, prefix: str) -> _ProviderT:
    if not isinstance(resolved, expected):
        raise UserError(f'`{model_cls}` requires a `{expected.__name__}` or `provider={prefix!r}`.')
    return resolved


def infer_speech_model(
    model: SpeechModel | KnownSpeechModelName | str,
    *,
    provider_factory: Callable[[str], Provider[Any]] = infer_provider,
) -> SpeechModel:
    """Infer a speech model from `'provider:model'`, validating provider support before credential lookup."""
    if isinstance(model, SpeechModel):
        return model

    try:
        provider_name, model_name = model.split(':', maxsplit=1)
    except ValueError as e:
        raise ValueError('You must provide a provider prefix when specifying a speech model name') from e

    model_kind = provider_name
    if model_kind.startswith('gateway/'):
        from ..providers.gateway import normalize_gateway_provider

        model_kind = normalize_gateway_provider(model_kind)
        if model_kind not in {'openai', 'google-cloud'}:
            raise UserError(f'Provider {provider_name!r} does not support speech generation.')

    if model_kind == 'openai':
        from .openai import OpenAISpeechModel

        return OpenAISpeechModel(model_name, provider=provider_factory(provider_name))
    if model_kind == 'elevenlabs':
        from ..providers.elevenlabs import ElevenLabsProvider
        from .elevenlabs import ElevenLabsSpeechModel

        provider = _require_provider(
            provider_factory(provider_name), ElevenLabsProvider, 'ElevenLabsSpeechModel', 'elevenlabs'
        )
        return ElevenLabsSpeechModel(model_name, provider=provider)
    if model_kind in {'google', 'google-cloud'}:
        from .google import GoogleSpeechModel

        return GoogleSpeechModel(model_name, provider=provider_factory(provider_name))
    if model_kind == 'fishaudio':
        from ..providers.fishaudio import FishAudioProvider
        from .fishaudio import FishAudioSpeechModel

        provider = _require_provider(
            provider_factory(provider_name), FishAudioProvider, 'FishAudioSpeechModel', 'fishaudio'
        )
        return FishAudioSpeechModel(model_name, provider=provider)

    raise UserError(f'Provider {provider_name!r} does not support speech generation.')


@dataclass(init=False, eq=False)
class SpeechGenerator:
    """High-level interface for synthesizing text to speech across providers.

    Example:
    ```python
    from pydantic_ai import SpeechGenerator

    generator = SpeechGenerator('openai:gpt-4o-mini-tts')


    async def main():
        result = await generator.generate('Hello world!', settings={'voice': 'alloy', 'output_format': 'wav'})
        print(result.output_format)
        #> wav
    ```
    """

    instrument: InstrumentationSettings | bool | None
    """Options to automatically instrument with OpenTelemetry."""

    _instrument_default: ClassVar[InstrumentationSettings | bool] = False

    def __init__(
        self,
        model: SpeechModel | KnownSpeechModelName | str,
        *,
        settings: SpeechSettings | None = None,
        defer_model_check: bool = True,
        instrument: InstrumentationSettings | bool | None = None,
    ) -> None:
        self._model = model if defer_model_check else infer_speech_model(model)
        self._settings = settings
        self.instrument = instrument
        self._override_model: ContextVar[SpeechModel | None] = ContextVar('_override_model', default=None)

    @staticmethod
    def instrument_all(instrument: InstrumentationSettings | bool = True) -> None:
        """Set default instrumentation options for all speech generators where `instrument` is unset."""
        SpeechGenerator._instrument_default = instrument

    @property
    def model(self) -> SpeechModel | KnownSpeechModelName | str:
        """The speech model used by this generator."""
        return self._model

    @contextmanager
    def override(
        self,
        *,
        model: SpeechModel | KnownSpeechModelName | str | _utils.Unset = _utils.UNSET,
    ) -> Generator[None]:
        """Temporarily override the speech model inside this context."""
        model_token = self._override_model.set(infer_speech_model(model)) if _utils.is_set(model) else None
        try:
            yield
        finally:
            if model_token is not None:
                self._override_model.reset(model_token)

    def _resolve_model(self) -> SpeechModel:
        if (override := self._override_model.get()) is not None:
            model = override
        else:
            model = self._model = infer_speech_model(self.model)
        instrument = self._instrument_default if self.instrument is None else self.instrument
        return instrument_speech_model(model, instrument)

    async def generate(self, text: str, *, settings: SpeechSettings | None = None) -> SpeechResult:
        """Synthesize `text` into audio and return a complete [`SpeechResult`][pydantic_ai.speech.SpeechResult]."""
        model = self._resolve_model()
        merged = merge_speech_settings(self._settings, settings)
        return await model.generate(text, settings=merged)

    def generate_sync(self, text: str, *, settings: SpeechSettings | None = None) -> SpeechResult:
        """Synchronous version of [`generate()`][pydantic_ai.speech.SpeechGenerator.generate]."""
        return _utils.run_until_complete(self.generate(text, settings=settings))

    @asynccontextmanager
    async def generate_stream(
        self,
        text: str,
        *,
        settings: SpeechSettings | None = None,
        retain_audio: bool = False,
    ) -> AsyncGenerator[StreamedSpeechResult]:
        """Stream synthesized audio for `text`."""
        model = self._resolve_model()
        merged = merge_speech_settings(self._settings, settings)
        async with model.generate_stream(text, settings=merged) as response:
            yield StreamedSpeechResult(response, retain_audio=retain_audio)

    @contextmanager
    def generate_stream_sync(
        self,
        text: str,
        *,
        settings: SpeechSettings | None = None,
        retain_audio: bool = False,
    ) -> Generator[SyncStreamedSpeechResult]:
        """Synchronous version of [`generate_stream()`][pydantic_ai.speech.SpeechGenerator.generate_stream]."""
        bridge = SyncStreamBridge(
            self.generate_stream(text, settings=settings, retain_audio=retain_audio),
            async_alternative='`generate_stream`',
        )
        try:
            yield SyncStreamedSpeechResult(bridge)
        except BaseException as exc:
            bridge.shutdown((type(exc), exc, exc.__traceback__))
            raise
        else:
            bridge.shutdown()
