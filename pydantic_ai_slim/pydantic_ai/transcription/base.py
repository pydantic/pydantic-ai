import inspect
from abc import ABC, abstractmethod
from typing import Any

from typing_extensions import TypeAliasType

from pydantic_ai.exceptions import UserError
from pydantic_ai.messages import AudioUrl, BinaryContent, UploadedFile, VideoUrl
from pydantic_ai.models import _within_request_download_budget  # pyright: ignore[reportPrivateUsage]

from .profiles import (
    DEFAULT_TRANSCRIPTION_PROFILE,
    TranscriptionModelProfile,
    TranscriptionModelProfileSpec,
    merge_transcription_profile,
)
from .result import TranscriptionResult
from .settings import TranscriptionSettings, merge_transcription_settings

TranscriptionInput = TypeAliasType('TranscriptionInput', AudioUrl | VideoUrl | BinaryContent | UploadedFile)
"""The audio to transcribe: an [`AudioUrl`][pydantic_ai.messages.AudioUrl], a
[`VideoUrl`][pydantic_ai.messages.VideoUrl], [`BinaryContent`][pydantic_ai.messages.BinaryContent]
(including [`BinaryAudio`][pydantic_ai.messages.BinaryAudio]) holding the audio bytes, or an
[`UploadedFile`][pydantic_ai.messages.UploadedFile] reference on providers that support file IDs/URIs.

Video containers like MP4 and WebM are accepted too, as long as the provider supports them, since their
audio track is what gets transcribed. Providers whose profile sets `supports_url_passthrough=True` pass
`AudioUrl` and `VideoUrl` directly to the provider when `force_download=False` and download locally within
Pydantic AI's per-request download budget when `force_download` is `True` or `'allow-local'`; binary-only
providers (like OpenAI) always download URL inputs locally within the download budget.
"""


class TranscriptionModel(ABC):
    """Abstract base class for transcription (speech-to-text) models.

    Implement this class to create a custom transcription model. For most use cases, use one of the
    built-in implementations, like
    [`OpenAITranscriptionModel`][pydantic_ai.transcription.openai.OpenAITranscriptionModel].
    """

    _settings: TranscriptionSettings | None = None
    _profile: TranscriptionModelProfileSpec | None = None

    def __init_subclass__(cls, **kwargs: Any) -> None:
        super().__init_subclass__(**kwargs)
        # Each call gets its own total for the file URLs it downloads, as each `Model` and
        # `ImageGenerationModel` request does.
        transcribe = cls.__dict__.get('transcribe')
        if inspect.iscoroutinefunction(transcribe):
            setattr(cls, 'transcribe', _within_request_download_budget(transcribe))

    def __init__(
        self,
        *,
        settings: TranscriptionSettings | None = None,
        profile: TranscriptionModelProfileSpec | None = None,
    ) -> None:
        """Initialize the model with optional settings and profile overrides.

        Args:
            settings: Model-specific settings that will be used as defaults for this model.
            profile: Optional [`TranscriptionModelProfile`][pydantic_ai.transcription.TranscriptionModelProfile]
                (or callable transforming the resolved profile) to override capability defaults.
        """
        self._settings = settings
        self._profile = profile

    def _default_profile(self) -> TranscriptionModelProfile:
        """Return the model's built-in capability profile before any user `profile=` override."""
        return {}

    @property
    def profile(self) -> TranscriptionModelProfile:
        """The resolved capability profile for this transcription model."""
        resolved = merge_transcription_profile(DEFAULT_TRANSCRIPTION_PROFILE, self._default_profile())
        override = self._profile
        if callable(override):
            return override(resolved)
        return merge_transcription_profile(resolved, override)

    @property
    def settings(self) -> TranscriptionSettings | None:
        """Get the default settings for this model."""
        return self._settings

    @property
    def base_url(self) -> str | None:
        """The base URL for the provider API, if available."""
        return None

    @property
    @abstractmethod
    def model_name(self) -> str:
        """The name of the transcription model."""
        raise NotImplementedError()

    @property
    @abstractmethod
    def system(self) -> str:
        """The transcription model provider/system identifier (e.g. `'openai'`)."""
        raise NotImplementedError()

    @abstractmethod
    async def transcribe(
        self, audio: TranscriptionInput, *, settings: TranscriptionSettings | None = None
    ) -> TranscriptionResult:
        """Transcribe the given audio to text.

        Args:
            audio: The audio to transcribe.
            settings: Optional settings to override the model's defaults.

        Returns:
            A [`TranscriptionResult`][pydantic_ai.transcription.TranscriptionResult] containing the
            transcript and metadata.
        """
        raise NotImplementedError

    def merge_settings(
        self,
        base: TranscriptionSettings | None,
        overrides: TranscriptionSettings | None,
    ) -> TranscriptionSettings | None:
        """Merge base and override settings for this model.

        Defaults to [`merge_transcription_settings`][pydantic_ai.transcription.merge_transcription_settings].
        Adapters with provider-specific merge invariants can override this method.
        """
        return merge_transcription_settings(base, overrides)

    def prepare_transcribe(
        self, audio: TranscriptionInput, settings: TranscriptionSettings | None = None
    ) -> TranscriptionSettings:
        """Validate the audio input and merge the settings for a transcription request.

        Subclasses should call this at the start of their `transcribe()` implementation.

        Args:
            audio: The audio to transcribe.
            settings: Optional settings to merge with the model's defaults.

        Returns:
            The merged settings.

        Raises:
            UserError: If `audio` isn't an `AudioUrl`, `VideoUrl`, `BinaryContent` with an audio or video
                media type, or `UploadedFile`.
        """
        if not isinstance(audio, (AudioUrl, VideoUrl, BinaryContent, UploadedFile)):
            raise UserError(
                'Transcription input must be an `AudioUrl`, `VideoUrl`, `BinaryContent`, or `UploadedFile` instance'
            )
        if isinstance(audio, BinaryContent) and not (audio.is_audio or audio.is_video):
            raise UserError(f'Transcription input must have an audio or video media type, got {audio.media_type!r}')

        # Read the property, not the field: wrappers leave `_settings` unset and delegate `settings`
        # to the model they wrap, so the field would drop that model's defaults.
        return self.merge_settings(self.settings, settings) or {}
