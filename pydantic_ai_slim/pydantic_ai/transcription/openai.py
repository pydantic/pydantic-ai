from __future__ import annotations

import warnings
from dataclasses import dataclass, field
from typing import Any, Literal, cast

import httpx2
from typing_extensions import TypedDict

from pydantic_ai import _model_errors
from pydantic_ai._gateway_cost import gateway_reported_cost
from pydantic_ai.exceptions import UnsupportedSettingWarning, UserError
from pydantic_ai.messages import SpeechTimestamp, SpeechTimestampGranularity
from pydantic_ai.models import check_allow_model_requests
from pydantic_ai.models._decode_errors import check_json_response, map_decode_errors
from pydantic_ai.providers import Provider, infer_provider
from pydantic_ai.usage import RequestUsage

from . import OpenAITranscriptionCompatibleProvider
from ._helpers import (
    download_audio_bytes,
    normalize_media_type,
    warn_dropped_languages,
    warn_unsupported_common_settings,
)
from .base import TranscriptionInput, TranscriptionModel
from .profiles import TranscriptionModelProfile, TranscriptionModelProfileSpec
from .result import TranscriptionResult
from .settings import TranscriptionSettings

try:
    from openai import NOT_GIVEN, APIConnectionError, APIStatusError, APITimeoutError, AsyncOpenAI, NotGiven, Omit
    from openai.types.audio import Transcription, TranscriptionVerbose
    from openai.types.audio.transcription import UsageDuration, UsageTokens
    from openai.types.audio.transcription_segment import TranscriptionSegment
    from openai.types.audio.transcription_verbose import Usage as VerboseUsageDuration
    from openai.types.audio.transcription_word import TranscriptionWord

    from pydantic_ai.models.openai import OMIT
except ImportError as _import_error:
    raise ImportError(
        'Please install `openai` to use the OpenAI transcription model, '
        'you can use the `openai` optional group — `pip install "pydantic-ai-slim[openai]"`'
    ) from _import_error

LatestOpenAITranscriptionModelNames = Literal[
    'gpt-transcribe',
    # OpenAI deprecated these three on 2026-08-26 and shuts them down on 2027-02-26, in favor of
    # `gpt-transcribe`.
    'gpt-4o-transcribe',
    'gpt-4o-mini-transcribe',
    'whisper-1',
]
"""Latest OpenAI batch transcription models."""

OpenAITranscriptionModelName = str | LatestOpenAITranscriptionModelNames
"""Possible OpenAI transcription model names.

The `Literal` lists the models to pick from, for autocomplete. Any other model id the API accepts works too, as a `str`.
See the [OpenAI speech-to-text guide](https://developers.openai.com/api/docs/guides/speech-to-text)
for available models.
"""

_MULTI_LANGUAGE_MODEL_PREFIXES = ('gpt-transcribe',)
"""OpenAI transcription model name prefixes that accept the multi-language `languages` request parameter."""

_FILE_EXTENSIONS: dict[str, str] = {
    'audio/flac': 'flac',
    'audio/x-flac': 'flac',
    'audio/mpeg': 'mp3',
    'audio/mp3': 'mp3',
    'audio/mpga': 'mpga',
    'audio/mp4': 'm4a',
    'audio/m4a': 'm4a',
    'audio/x-m4a': 'm4a',
    'audio/mp4a-latm': 'm4a',
    'audio/ogg': 'ogg',
    'audio/wav': 'wav',
    'audio/x-wav': 'wav',
    'audio/wave': 'wav',
    'audio/webm': 'webm',
    'video/webm': 'webm',
    'video/mp4': 'mp4',
    'video/mpeg': 'mpeg',
}
"""Filename extension per media type the transcription endpoint accepts.

The endpoint identifies the audio format by the uploaded file's extension, and accepts flac, mp3, mp4,
mpeg, mpga, m4a, ogg, wav and webm. Several aliases are listed per format because `mimetypes` guesses
differ across platforms and Python versions.
"""


class OpenAITranscriptionSettings(TranscriptionSettings, total=False):
    """Settings used for an OpenAI transcription request.

    All fields from [`TranscriptionSettings`][pydantic_ai.transcription.TranscriptionSettings] are
    supported, plus OpenAI-specific settings prefixed with `openai_`.
    """

    # ALL FIELDS MUST BE `openai_` PREFIXED SO YOU CAN MERGE THEM WITH OTHER MODELS.

    openai_prompt: str
    """Text to guide the model's style, or to continue a previous audio segment.

    The prompt should match the audio language. It's a good place for the spelling of names and
    domain-specific terms. See [OpenAI's prompting guide](https://developers.openai.com/api/docs/guides/speech-to-text#prompting).
    """

    openai_temperature: float
    """The sampling temperature to use for the transcription, between 0 and 1.

    Lower values make the output more focused and deterministic.
    """

    openai_response_format: Literal['json', 'verbose_json']
    """The response format to request. Defaults to `'json'`, which every OpenAI transcription model supports.

    With `'json'`, `gpt-transcribe` reports detected languages in `provider_details['languages']` as a list
    of ISO-639-1 codes (e.g. `['en']`). Set to `'verbose_json'` (supported by `whisper-1`) to also receive
    timestamped [`timestamps`][pydantic_ai.transcription.TranscriptionResult.timestamps], along with OpenAI's
    full language name in `provider_details['language']` (e.g. `'english'`) and the audio duration in seconds
    in `provider_details['duration']`.
    """


# `eq=False`: a model bound to a live provider client compares by identity. `_settings` lives on the
# non-dataclass base, so it is outside generated field equality, which would call two differently
# configured models equal, merge them to the first, and leave the class unhashable.
@dataclass(init=False, eq=False)
class OpenAITranscriptionModel(TranscriptionModel):
    """OpenAI transcription model implementation.

    This model works with OpenAI's audio transcriptions API and any
    [OpenAI-compatible provider](../models/overview.md#openai-compatible-providers) that implements it.

    Example:
    ```python
    from pydantic_ai.providers.openai_compatible import OpenAICompatibleProvider
    from pydantic_ai.transcription.openai import OpenAITranscriptionModel

    # Using OpenAI directly
    model = OpenAITranscriptionModel('gpt-transcribe')

    # Using an OpenAI-compatible provider
    model = OpenAITranscriptionModel(
        'whisper-large-v3',
        provider=OpenAICompatibleProvider('my-provider', base_url='https://my-provider.com/v1', api_key='...'),
    )
    ```
    """

    _model_name: OpenAITranscriptionModelName = field(repr=False)
    _provider: Provider[AsyncOpenAI] = field(repr=False)

    def __init__(
        self,
        model_name: OpenAITranscriptionModelName,
        *,
        provider: OpenAITranscriptionCompatibleProvider | Literal['openai'] | Provider[AsyncOpenAI] = 'openai',
        settings: TranscriptionSettings | None = None,
        profile: TranscriptionModelProfileSpec | None = None,
    ):
        """Initialize an OpenAI transcription model.

        Args:
            model_name: The name of the OpenAI model to use.
                See [OpenAI's speech-to-text guide](https://developers.openai.com/api/docs/guides/speech-to-text)
                for available options.
            provider: The provider to use for authentication and API access. Can be:

                - `'openai'` (default): Uses the standard OpenAI API
                - A provider name string (e.g., `'azure'`, `'litellm'`)
                - A [`Provider`][pydantic_ai.providers.Provider] instance for custom configuration

                See [OpenAI-compatible providers](../models/overview.md#openai-compatible-providers)
                for a list of supported providers.
            settings: Model-specific [`TranscriptionSettings`][pydantic_ai.transcription.TranscriptionSettings]
                to use as defaults for this model.
            profile: Optional [`TranscriptionModelProfile`][pydantic_ai.transcription.TranscriptionModelProfile]
                override (for example, `{'supports_multiple_languages': True}` for a custom-named Azure
                deployment of `gpt-transcribe`).
        """
        self._model_name = model_name

        if isinstance(provider, str):
            provider = infer_provider(provider)
        self._provider = provider

        super().__init__(settings=settings, profile=profile)

    def _default_profile(self) -> TranscriptionModelProfile:
        is_whisper = 'whisper' in self._model_name.lower()
        return {
            'supports_multiple_languages': self._model_name.startswith(_MULTI_LANGUAGE_MODEL_PREFIXES),
            'supports_timestamps': is_whisper,
            'supported_timestamp_granularities': frozenset({'word', 'segment'}) if is_whisper else frozenset(),
        }

    @property
    def _client(self) -> AsyncOpenAI:
        return self._provider.client

    @property
    def base_url(self) -> str:
        return str(self._client.base_url)

    @property
    def model_name(self) -> OpenAITranscriptionModelName:
        """The transcription model name."""
        return self._model_name

    @property
    def system(self) -> str:
        """The transcription model provider."""
        return self._provider.name

    async def transcribe(
        self, audio: TranscriptionInput, *, settings: TranscriptionSettings | None = None
    ) -> TranscriptionResult:
        check_allow_model_requests()
        settings = cast(OpenAITranscriptionSettings, self.prepare_transcribe(audio, settings))
        data, media_type = await download_audio_bytes(audio)

        # Strip MIME parameters like `; codecs=opus` (common on browser MediaRecorder / voice-note uploads)
        # and normalize case before resolving the extension.
        base_media_type = normalize_media_type(media_type)
        extension = _FILE_EXTENSIONS.get(base_media_type)
        if extension is None:
            raise UserError(
                'OpenAI transcription supports FLAC, MP3, MP4, MPEG, M4A, Ogg, WAV, and WebM audio, '
                f'got media type {media_type!r}'
            )
        file = f'audio.{extension}', data, base_media_type

        profile = self.profile
        warn_unsupported_common_settings(self.model_name, settings, profile)
        language_param, languages_param = _language_params(
            self.model_name,
            settings.get('languages'),
            supports_multiple=bool(profile.get('supports_multiple_languages')),
        )
        response_format, granularities = _resolve_format_and_granularities(self.model_name, settings, profile)

        prompt = settings.get('openai_prompt')
        timeout = settings.get('timeout')
        params = _CreateParams(
            file=file,
            model=self.model_name,
            language=language_param,
            languages=languages_param,
            prompt=prompt if prompt is not None else OMIT,
            # `temperature` is forwarded on presence: `0` is a meaningful value, not an unset one.
            temperature=settings.get('openai_temperature', OMIT),
            timestamp_granularities=granularities,
            timeout=timeout if timeout is not None else NOT_GIVEN,
            extra_headers=settings.get('extra_headers'),
            extra_body=settings.get('extra_body'),
        )
        create = self._client.audio.transcriptions.create
        response: Transcription | TranscriptionVerbose
        try:
            with map_decode_errors(self.model_name):
                # The SDK's overloads type the response by `response_format`, so each format is its own call.
                if response_format == 'verbose_json':
                    response = await create(**params, response_format='verbose_json')
                else:
                    response = await create(**params, response_format='json')
        except APIStatusError as e:
            if (status_code := e.status_code) >= 400:
                raise _model_errors.openai_compatible_status_error(
                    self.model_name,
                    status_code=status_code,
                    body=e.body,
                    code=e.code,
                    error_type=e.type,
                    message=e.message,
                    headers=dict(e.response.headers),
                ) from e
            raise  # pragma: lax no cover
        except APIConnectionError as e:
            timeout_err = isinstance(e, APITimeoutError)
            raise _model_errors.connection_error(self.model_name, e.message, e, timeout=timeout_err) from e
        except httpx2.HTTPStatusError as e:
            # A retrying transport raises this for a status it gave up on, and `openai` lets it through unwrapped.
            body, error, text = _model_errors.transport_error_body(e.response)
            code, error_type = _model_errors.openai_error_fields(error)
            raise _model_errors.openai_compatible_status_error(
                self.model_name,
                status_code=e.response.status_code,
                body=body,
                code=code,
                error_type=error_type,
                message=_model_errors.openai_error_message(error, text),
                headers=dict(e.response.headers),
            ) from e

        return self._map_response(
            check_json_response(self.model_name, response),
            timestamps_setting=settings.get('timestamps'),
        )

    def _map_response(
        self,
        response: Transcription | TranscriptionVerbose,
        *,
        timestamps_setting: bool | SpeechTimestampGranularity | None = None,
    ) -> TranscriptionResult:
        timestamps: list[SpeechTimestamp] = []
        provider_details: dict[str, Any] = {}
        duration: float | None = None
        language: str | None = None
        if isinstance(response, TranscriptionVerbose):
            timestamps, extra_details = _map_verbose_timestamps(response, timestamps_setting)
            language = response.language or None
            provider_details['language'] = response.language
            provider_details['duration'] = response.duration
            provider_details.update(extra_details)
            duration = response.duration
        elif response.languages is not None:
            codes = [lang.code for lang in response.languages]
            provider_details['languages'] = codes
            language = codes[0] if codes else None

        return TranscriptionResult(
            response.text,
            language=language,
            timestamps=timestamps,
            usage=_map_usage(response.usage, duration=duration),
            model_name=self.model_name,
            provider_name=self.system,
            provider_url=self.base_url,
            provider_details=provider_details or None,
        )


def _map_verbose_segments(segments: list[TranscriptionSegment]) -> list[SpeechTimestamp]:
    return [
        SpeechTimestamp(
            text=segment.text,
            start_ms=round(segment.start * 1000),
            duration_ms=max(0, round((segment.end - segment.start) * 1000)),
            granularity='segment',
        )
        for segment in segments
    ]


def _map_verbose_words(words: list[TranscriptionWord]) -> list[SpeechTimestamp]:
    return [
        SpeechTimestamp(
            text=word.word,
            start_ms=round(word.start * 1000),
            duration_ms=max(0, round((word.end - word.start) * 1000)),
            granularity='word',
        )
        for word in words
    ]


def _dump_verbose_extras(
    *,
    segments: list[TranscriptionSegment] | None = None,
    words: list[TranscriptionWord] | None = None,
) -> dict[str, Any]:
    extra: dict[str, Any] = {}
    if segments:
        extra['segments'] = [segment.model_dump() for segment in segments]
    if words:
        extra['words'] = [word.model_dump() for word in words]
    return extra


def _map_verbose_timestamps(
    response: TranscriptionVerbose,
    timestamps_setting: bool | SpeechTimestampGranularity | None = None,
) -> tuple[list[SpeechTimestamp], dict[str, Any]]:
    if timestamps_setting is False:
        return [], _dump_verbose_extras(segments=response.segments, words=response.words)
    if response.words and (timestamps_setting == 'word' or not response.segments):
        return _map_verbose_words(response.words), _dump_verbose_extras(segments=response.segments)
    if response.segments:
        return _map_verbose_segments(response.segments), _dump_verbose_extras(words=response.words)
    return [], {}


def _language_params(
    model_name: str,
    languages: list[str] | None,
    *,
    supports_multiple: bool,
) -> tuple[str | Omit, list[str] | Omit]:
    """Map `languages` to OpenAI's `language` or `languages[]` parameter, warning when entries are dropped."""
    if not languages:
        return OMIT, OMIT
    if supports_multiple:
        return OMIT, list(languages)
    if len(languages) > 1:
        warn_dropped_languages(model_name, stacklevel=3)
    return languages[0], OMIT


def _resolve_format_and_granularities(
    model_name: str,
    settings: OpenAITranscriptionSettings,
    profile: TranscriptionModelProfile,
) -> tuple[Literal['json', 'verbose_json'], list[Literal['word', 'segment']] | Omit]:
    """Resolve `response_format` and `timestamp_granularities` from explicit OpenAI and shared `timestamps` settings."""
    explicit_format = settings.get('openai_response_format')
    timestamps = settings.get('timestamps')
    if explicit_format is not None:
        if explicit_format == 'json' and timestamps and profile.get('supports_timestamps'):
            warnings.warn(
                f"Model {model_name!r}: `timestamps` is ignored when `openai_response_format='json'`.",
                UnsupportedSettingWarning,
                stacklevel=3,
            )
        granularities: list[Literal['word', 'segment']] | Omit = (
            [timestamps] if explicit_format == 'verbose_json' and isinstance(timestamps, str) else OMIT
        )
        return explicit_format, granularities
    if timestamps and profile.get('supports_timestamps'):
        return 'verbose_json', [timestamps] if isinstance(timestamps, str) else OMIT
    return 'json', OMIT


class _CreateParams(TypedDict):
    """The arguments shared by every `audio.transcriptions.create` overload this model calls."""

    file: tuple[str, bytes, str]
    model: str
    language: str | Omit
    languages: list[str] | Omit
    prompt: str | Omit
    temperature: float | Omit
    timestamp_granularities: list[Literal['word', 'segment']] | Omit
    timeout: float | NotGiven
    extra_headers: dict[str, str] | None
    extra_body: object | None


def _map_usage(
    usage: UsageTokens | UsageDuration | VerboseUsageDuration | None,
    *,
    duration: float | None = None,
) -> RequestUsage:
    # Token-billed models (`gpt-4o-transcribe` and friends) report tokens; models billed by audio
    # duration (`whisper-1`, `gpt-transcribe`) report the seconds of audio instead. OpenAI-compatible
    # providers like Groq omit `usage` on `verbose_json` and report only top-level `duration`.
    cost = gateway_reported_cost({'usage': usage.model_dump(exclude_none=True)}) if usage is not None else None
    if isinstance(usage, UsageTokens):
        details = usage.input_token_details
        return RequestUsage(
            input_tokens=usage.input_tokens,
            output_tokens=usage.output_tokens,
            input_audio_tokens=(details.audio_tokens if details else None) or 0,
            cost=cost,
        )
    elif usage is not None:
        return RequestUsage(audio_seconds=usage.seconds, cost=cost)
    elif duration is not None:
        return RequestUsage(audio_seconds=duration) if duration > 0 else RequestUsage()
    else:
        return RequestUsage(unmeasured_requests=1)
