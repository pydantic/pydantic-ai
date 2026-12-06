from __future__ import annotations

import warnings
from dataclasses import dataclass, field
from typing import Any, Literal, assert_never, cast

import httpx2
from typing_extensions import TypedDict

from pydantic_ai import _model_errors
from pydantic_ai._gateway_cost import gateway_reported_cost
from pydantic_ai.exceptions import UnsupportedSettingWarning, UserError
from pydantic_ai.messages import AudioUrl, BinaryContent, SpeechTimestamp, VideoUrl
from pydantic_ai.models import _download_item, check_allow_model_requests  # pyright: ignore[reportPrivateUsage]
from pydantic_ai.models._decode_errors import check_json_response, map_decode_errors
from pydantic_ai.providers import Provider, infer_provider
from pydantic_ai.usage import RequestUsage

from . import OpenAITranscriptionCompatibleProvider
from .base import TranscriptionInput, TranscriptionModel
from .result import TranscriptionResult
from .settings import TranscriptionSettings

try:
    from openai import APIConnectionError, APIStatusError, APITimeoutError, AsyncOpenAI, Omit
    from openai.types.audio import Transcription, TranscriptionVerbose
    from openai.types.audio.transcription import UsageDuration, UsageTokens
    from openai.types.audio.transcription_verbose import Usage as VerboseUsageDuration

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
"""OpenAI transcription model name prefixes that accept the multi-language `languages` request parameter.

Matches `gpt-transcribe` and dated snapshots such as `gpt-transcribe-YYYY-MM-DD`. Other OpenAI models
(`whisper-1`, `gpt-4o-*`) and OpenAI-compatible backends accept only the single `language` parameter and
receive `languages[0]` instead.
"""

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
        """
        self._model_name = model_name

        if isinstance(provider, str):
            provider = infer_provider(provider)
        self._provider = provider

        super().__init__(settings=settings)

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
        if isinstance(audio, (AudioUrl, VideoUrl)):
            downloaded = await _download_item(audio, data_format='bytes')
            data, media_type = downloaded['data'], downloaded['data_type']
        elif isinstance(audio, BinaryContent):
            data, media_type = audio.data, audio.media_type
        else:
            assert_never(audio)

        # Strip MIME parameters like `; codecs=opus` (common on browser MediaRecorder / voice-note uploads)
        # and normalize case before resolving the extension.
        base_media_type = media_type.split(';', 1)[0].strip().lower()
        extension = _FILE_EXTENSIONS.get(base_media_type)
        if extension is None:
            raise UserError(
                'OpenAI transcription supports FLAC, MP3, MP4, MPEG, M4A, Ogg, WAV, and WebM audio, '
                f'got media type {media_type!r}'
            )
        file = f'audio.{extension}', data, base_media_type

        language_param, languages_param = _language_params(self.model_name, settings.get('languages'))

        prompt = settings.get('openai_prompt')
        params = _CreateParams(
            file=file,
            model=self.model_name,
            language=language_param,
            languages=languages_param,
            prompt=prompt if prompt is not None else OMIT,
            # `temperature` is forwarded on presence: `0` is a meaningful value, not an unset one.
            temperature=settings.get('openai_temperature', OMIT),
            extra_headers=settings.get('extra_headers'),
            extra_body=settings.get('extra_body'),
        )
        create = self._client.audio.transcriptions.create
        response: Transcription | TranscriptionVerbose
        try:
            with map_decode_errors(self.model_name):
                # The SDK's overloads type the response by `response_format`, so each format is its own call.
                if settings.get('openai_response_format') == 'verbose_json':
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
            timeout = isinstance(e, APITimeoutError)
            raise _model_errors.connection_error(self.model_name, e.message, e, timeout=timeout) from e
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

        return self._map_response(check_json_response(self.model_name, response))

    def _map_response(self, response: Transcription | TranscriptionVerbose) -> TranscriptionResult:
        timestamps: list[SpeechTimestamp] = []
        provider_details: dict[str, Any] = {}
        duration: float | None = None
        if isinstance(response, TranscriptionVerbose):
            if response.segments:
                timestamps = [
                    SpeechTimestamp(
                        text=segment.text,
                        start_ms=round(segment.start * 1000),
                        duration_ms=max(0, round((segment.end - segment.start) * 1000)),
                        granularity='segment',
                    )
                    for segment in response.segments
                ]
            elif response.words:
                timestamps = [
                    SpeechTimestamp(
                        text=word.word,
                        start_ms=round(word.start * 1000),
                        duration_ms=max(0, round((word.end - word.start) * 1000)),
                        granularity='word',
                    )
                    for word in response.words
                ]
            provider_details['language'] = response.language
            provider_details['duration'] = response.duration
            duration = response.duration
        elif response.languages is not None:
            provider_details['languages'] = [language.code for language in response.languages]

        return TranscriptionResult(
            response.text,
            timestamps=timestamps,
            usage=_map_usage(response.usage, duration=duration),
            model_name=self.model_name,
            provider_name=self.system,
            provider_url=self.base_url,
            provider_details=provider_details or None,
        )


def _language_params(model_name: str, languages: list[str] | None) -> tuple[str | Omit, list[str] | Omit]:
    """Map `languages` to OpenAI's `language` or `languages[]` parameter, warning when entries are dropped."""
    if not languages:
        return OMIT, OMIT
    if model_name.startswith(_MULTI_LANGUAGE_MODEL_PREFIXES):
        return OMIT, list(languages)
    if len(languages) > 1:
        # Fixed message per model so Python's default warning registry stays bounded and warns once per model.
        warnings.warn(
            f'Model {model_name!r} only accepts a single language hint; using the first entry and ignoring the rest.',
            UnsupportedSettingWarning,
            stacklevel=2,
        )
    return languages[0], OMIT


class _CreateParams(TypedDict):
    """The arguments shared by every `audio.transcriptions.create` overload this model calls."""

    file: tuple[str, bytes, str]
    model: str
    language: str | Omit
    languages: list[str] | Omit
    prompt: str | Omit
    temperature: float | Omit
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
