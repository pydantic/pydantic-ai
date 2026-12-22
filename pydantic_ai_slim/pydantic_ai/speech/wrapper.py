from __future__ import annotations

from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager
from dataclasses import dataclass

from .base import SpeechModel
from .profiles import SpeechModelProfile
from .result import SpeechResult, StreamedSpeechResponse
from .settings import SpeechSettings


@dataclass(init=False)
class WrapperSpeechModel(SpeechModel):
    """Base class for speech models that wrap another model and delegate calls to it."""

    wrapped: SpeechModel
    """The underlying speech model being wrapped."""

    def __init__(self, wrapped: SpeechModel | str):
        from . import infer_speech_model

        super().__init__()
        self.wrapped = infer_speech_model(wrapped) if isinstance(wrapped, str) else wrapped

    async def generate(self, text: str, *, settings: SpeechSettings | None = None) -> SpeechResult:
        return await self.wrapped.generate(text, settings=settings)

    @asynccontextmanager
    async def generate_stream(
        self, text: str, *, settings: SpeechSettings | None = None
    ) -> AsyncGenerator[StreamedSpeechResponse]:
        async with self.wrapped.generate_stream(text, settings=settings) as response:
            yield response

    @property
    def model_name(self) -> str:
        return self.wrapped.model_name

    @property
    def system(self) -> str:
        return self.wrapped.system

    @property
    def profile(self) -> SpeechModelProfile:
        return self.wrapped.profile

    @property
    def settings(self) -> SpeechSettings | None:
        return self.wrapped.settings

    @property
    def base_url(self) -> str | None:
        return self.wrapped.base_url

    @property
    def supports_streaming(self) -> bool:
        return self.wrapped.supports_streaming

    def __getattr__(self, item: str):
        if item == 'wrapped':
            raise AttributeError(item)
        return getattr(self.wrapped, item)
