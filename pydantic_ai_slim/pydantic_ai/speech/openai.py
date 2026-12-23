from __future__ import annotations

import json
from base64 import b64decode
from collections.abc import AsyncGenerator, AsyncIterator
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from typing import Literal, Protocol, cast

import httpx2
from typing_extensions import TypedDict

from pydantic_ai import _model_errors
from pydantic_ai._adapter_helpers import warn_unsupported_setting
from pydantic_ai.exceptions import UnexpectedModelBehavior, UserError
from pydantic_ai.messages import BinaryAudio
from pydantic_ai.models import check_allow_model_requests
from pydantic_ai.providers import Provider, infer_provider
from pydantic_ai.usage import RequestUsage

from ._audio import finalize_audio_metadata, output_format_media_type
from .base import SpeechModel
from .profiles import SpeechModelProfile, SpeechModelProfileSpec
from .result import SpeechAudioChunk, SpeechFinishEvent, SpeechResult, SpeechStreamEvent, StreamedSpeechResponse
from .settings import SpeechOutputFormat, SpeechSettings

try:
    from openai import NOT_GIVEN, APIConnectionError, APIStatusError, APITimeoutError, AsyncOpenAI, NotGiven, Omit

    from pydantic_ai.models.openai import OMIT
except ImportError as _import_error:
    raise ImportError(
        'Please install `openai` to use the OpenAI speech model, '
        'you can use the `openai` optional group — `pip install "pydantic-ai-slim[openai]"`'
    ) from _import_error

LatestOpenAISpeechModelNames = Literal[
    'gpt-4o-mini-tts',
    'gpt-4o-mini-tts-2025-12-15',
    'tts-1',
    'tts-1-hd',
]
"""Latest OpenAI text-to-speech models."""

OpenAISpeechModelName = str | LatestOpenAISpeechModelNames
"""Possible OpenAI speech model names."""

# Source: installed `openai.types.audio.speech_create_params.SpeechCreateParams.response_format`
# (`Literal['mp3', 'opus', 'aac', 'flac', 'wav', 'pcm']`).
_SUPPORTED_FORMATS: frozenset[SpeechOutputFormat] = frozenset({'mp3', 'wav', 'pcm', 'opus', 'flac', 'aac'})
# Source: OpenAI `POST /v1/audio/speech` API reference ("raw samples in 24kHz (16-bit signed, low-endian)");
# also pinned by the recorded OpenAI speech cassettes.
_OPENAI_SAMPLE_RATE = 24000


class OpenAISpeechModelProfile(SpeechModelProfile, total=False):
    """Profile fields specific to [`OpenAISpeechModel`][pydantic_ai.speech.openai.OpenAISpeechModel]."""

    openai_supports_instructions: bool
    """Whether the model accepts `openai_instructions` (e.g. `gpt-4o-mini-tts*`)."""

    openai_supports_sse_stream_format: bool
    """Whether the model supports `openai_stream_format='sse'` with usage reporting."""


class OpenAISpeechSettings(SpeechSettings, total=False):
    """Settings used for an OpenAI speech synthesis request.

    All fields from [`SpeechSettings`][pydantic_ai.speech.SpeechSettings] are supported, plus
    OpenAI-specific settings prefixed with `openai_`.
    """

    # ALL FIELDS MUST BE `openai_` PREFIXED SO YOU CAN MERGE THEM WITH OTHER MODELS.

    openai_instructions: str
    """Control voice style, tone, pacing, or emotion (supported on `gpt-4o-mini-tts*` models)."""

    openai_stream_format: Literal['audio', 'sse']
    """Wire format for `gpt-4o-mini-tts*` responses.

    Defaults to `'sse'` on `gpt-4o-mini-tts*` so token usage and `result.cost()` work out of the box.
    Opt out with `'audio'` to receive raw audio bytes (sets `usage.unmeasured_requests=1`).
    `tts-1` and `tts-1-hd` always use `'audio'` and report `usage.input_characters`.
    """


class _SpeechCreateParams(TypedDict):
    model: str
    voice: str
    input: str
    response_format: SpeechOutputFormat
    speed: float | Omit
    instructions: str | Omit
    stream_format: Literal['audio', 'sse'] | Omit
    timeout: float | NotGiven
    extra_headers: dict[str, str] | None
    extra_body: object | None


class _OpenAIStreamResponse(Protocol):
    def iter_lines(self) -> AsyncIterator[str]: ...

    def iter_bytes(self) -> AsyncIterator[bytes]: ...


@dataclass(init=False, eq=False)
class OpenAISpeechModel(SpeechModel):
    """OpenAI text-to-speech model implementation (`POST /v1/audio/speech`)."""

    _model_name: OpenAISpeechModelName = field(repr=False)
    _provider: Provider[AsyncOpenAI] = field(repr=False)

    def __init__(
        self,
        model_name: OpenAISpeechModelName,
        *,
        provider: Literal['openai'] | Provider[AsyncOpenAI] = 'openai',
        settings: SpeechSettings | None = None,
        profile: OpenAISpeechModelProfile | SpeechModelProfileSpec | None = None,
    ) -> None:
        self._model_name = model_name
        self._provider = infer_provider(provider) if isinstance(provider, str) else provider
        super().__init__(settings=settings, profile=profile)

    def _default_profile(self) -> OpenAISpeechModelProfile:
        # Per installed `openai.types.audio.speech_create_params.SpeechCreateParams`:
        # `instructions` ("Does not work with `tts-1` or `tts-1-hd`.") and
        # `stream_format` ("`sse` is not supported for `tts-1` or `tts-1-hd`.")
        # apply to `gpt-4o-mini-tts*`, which are also the token-billed TTS models.
        supports_mini_tts = self._model_name.startswith('gpt-4o-mini-tts')
        return {
            'supports_streaming': True,
            'supports_timestamps': False,
            'supported_output_formats': _SUPPORTED_FORMATS,
            'openai_supports_instructions': supports_mini_tts,
            'openai_supports_sse_stream_format': supports_mini_tts,
        }

    @property
    def profile(self) -> OpenAISpeechModelProfile:
        """The resolved capability profile for this OpenAI speech model."""
        return cast(OpenAISpeechModelProfile, super().profile)

    @property
    def _client(self) -> AsyncOpenAI:
        return self._provider.client

    @property
    def base_url(self) -> str:
        return str(self._client.base_url)

    @property
    def model_name(self) -> OpenAISpeechModelName:
        return self._model_name

    @property
    def system(self) -> str:
        return self._provider.name

    def _build_params(
        self, text: str, settings: OpenAISpeechSettings
    ) -> tuple[_SpeechCreateParams, SpeechOutputFormat, Literal['audio', 'sse']]:
        voice = settings.get('voice')
        if not voice:
            raise UserError('OpenAI speech synthesis requires `settings={"voice": ...}`.')

        output_format: SpeechOutputFormat = settings.get('output_format') or 'mp3'
        supported_formats = self.profile.get('supported_output_formats') or frozenset()
        if output_format not in supported_formats:
            raise UserError(
                f'OpenAI speech synthesis does not support `output_format={output_format!r}`. '
                f'Expected one of {sorted(supported_formats)!r}.'
            )

        sample_rate = settings.get('sample_rate')
        if sample_rate is not None and sample_rate != _OPENAI_SAMPLE_RATE:
            raise UserError(
                f'OpenAI speech synthesis uses a fixed {_OPENAI_SAMPLE_RATE} Hz sample rate; '
                f'got `sample_rate={sample_rate}`.'
            )

        if settings.get('language') is not None:
            warn_unsupported_setting(self.model_name, 'language', stacklevel=4)
        if settings.get('timestamps') and not self.profile.get('supports_timestamps'):
            warn_unsupported_setting(self.model_name, 'timestamps', stacklevel=4)

        supports_instructions = bool(self.profile.get('openai_supports_instructions'))
        supports_sse = bool(self.profile.get('openai_supports_sse_stream_format'))
        instructions_param = _resolve_openai_instructions(
            self.model_name, settings.get('openai_instructions'), supports_instructions=supports_instructions
        )
        stream_format, stream_format_param = _resolve_openai_stream_format(
            self.model_name, settings.get('openai_stream_format'), supports_sse=supports_sse
        )

        speed = settings.get('speed')
        timeout = settings.get('timeout')
        params = _SpeechCreateParams(
            model=self.model_name,
            voice=voice,
            input=text,
            response_format=output_format,
            speed=speed if speed is not None else OMIT,
            instructions=instructions_param,
            stream_format=stream_format_param,
            timeout=timeout if timeout is not None else NOT_GIVEN,
            extra_headers=settings.get('extra_headers'),
            extra_body=settings.get('extra_body'),
        )
        return params, output_format, stream_format

    def _map_sdk_error(self, error: Exception) -> Exception:
        if isinstance(error, APIStatusError):
            if (status_code := error.status_code) >= 400:
                return _model_errors.openai_compatible_status_error(
                    self.model_name,
                    status_code=status_code,
                    body=error.body,
                    code=error.code,
                    error_type=error.type,
                    message=error.message,
                    headers=dict(error.response.headers),
                )
            return error  # pragma: lax no cover
        if isinstance(error, APIConnectionError):
            return _model_errors.connection_error(
                self.model_name, error.message, error, timeout=isinstance(error, APITimeoutError)
            )
        if isinstance(error, httpx2.HTTPStatusError):
            body, err, text = _model_errors.transport_error_body(error.response)
            code, error_type = _model_errors.openai_error_fields(err)
            return _model_errors.openai_compatible_status_error(
                self.model_name,
                status_code=error.response.status_code,
                body=body,
                code=code,
                error_type=error_type,
                message=_model_errors.openai_error_message(err, text),
                headers=dict(error.response.headers),
            )
        return error  # pragma: lax no cover

    def _default_usage(self, text: str) -> RequestUsage:
        # Source: OpenAI TTS pricing (https://developers.openai.com/api/docs/pricing) and `genai-prices` `openai`
        # entries: `gpt-4o-mini-tts*` models are token-billed (`stream_format='audio'` omits usage);
        # `tts-1` and `tts-1-hd` are character-billed. Keep billing independent of `openai_supports_sse_stream_format`.
        if self._model_name.startswith('gpt-4o-mini-tts'):
            return RequestUsage(unmeasured_requests=1)
        return RequestUsage(input_characters=len(text))

    async def generate(self, text: str, *, settings: SpeechSettings | None = None) -> SpeechResult:
        """Synthesize `text` using OpenAI's `/v1/audio/speech` endpoint."""
        check_allow_model_requests()
        text, merged = self.prepare_generate(text, settings)
        params, output_format, stream_format = self._build_params(text, cast(OpenAISpeechSettings, merged))

        try:
            response = await self._client.audio.speech.create(**params)
        except (APIStatusError, APIConnectionError, httpx2.HTTPStatusError) as e:
            raise self._map_sdk_error(e) from e

        request_id = response.response.headers.get('x-request-id')
        if stream_format == 'sse':
            audio_bytes, usage = _parse_sse_body(self.model_name, response.text)
            if usage is None:
                usage = RequestUsage(unmeasured_requests=1)
        else:
            audio_bytes = response.content
            usage = self._default_usage(text)

        sample_rate: int | None = _OPENAI_SAMPLE_RATE if output_format in {'wav', 'pcm'} else None
        # Verified live: OpenAI emits placeholder `RIFF\xff\xff\xff\xffWAVE` headers on WAV responses.
        audio_bytes, sample_rate, duration_seconds = finalize_audio_metadata(audio_bytes, output_format, sample_rate)

        return SpeechResult(
            audio=BinaryAudio(data=audio_bytes, media_type=output_format_media_type(output_format)),
            text=text,
            output_format=output_format,
            sample_rate=sample_rate,
            duration_seconds=duration_seconds,
            model_name=self.model_name,
            provider_name=self.system,
            usage=usage,
            provider_response_id=request_id,
            provider_url=self.base_url,
        )

    @asynccontextmanager
    async def generate_stream(
        self, text: str, *, settings: SpeechSettings | None = None
    ) -> AsyncGenerator[StreamedSpeechResponse]:
        """Stream synthesized audio from OpenAI's `/v1/audio/speech` endpoint."""
        check_allow_model_requests()
        text, merged = self.prepare_generate(text, settings)
        params, output_format, stream_format = self._build_params(text, cast(OpenAISpeechSettings, merged))
        sample_rate: int | None = _OPENAI_SAMPLE_RATE if output_format in {'wav', 'pcm'} else None
        media_type = output_format_media_type(output_format)

        try:
            async with self._client.audio.speech.with_streaming_response.create(**params) as response:
                request_id = response.headers.get('x-request-id')

                yield StreamedSpeechResponse(
                    text=text,
                    media_type=media_type,
                    output_format=output_format,
                    model_name=self.model_name,
                    provider_name=self.system,
                    event_stream=self._iter_stream_events(response, text, stream_format),
                    sample_rate=sample_rate,
                    provider_url=self.base_url,
                    provider_response_id=request_id,
                )
        except (APIStatusError, APIConnectionError, httpx2.HTTPStatusError) as e:
            raise self._map_sdk_error(e) from e

    async def _iter_stream_events(
        self,
        response: _OpenAIStreamResponse,
        text: str,
        stream_format: Literal['audio', 'sse'],
    ) -> AsyncIterator[SpeechStreamEvent]:
        try:
            if stream_format == 'sse':
                async for event in _iter_openai_sse_events(self.model_name, response):
                    yield event
            else:
                async for data in response.iter_bytes():
                    if data:
                        yield SpeechAudioChunk(data)
                yield SpeechFinishEvent(usage=self._default_usage(text))
        except (APIStatusError, APIConnectionError, httpx2.HTTPStatusError) as e:
            raise self._map_sdk_error(e) from e


async def _iter_openai_sse_events(
    model_name: str,
    response: _OpenAIStreamResponse,
) -> AsyncIterator[SpeechStreamEvent]:
    usage: RequestUsage | None = None
    async for line in response.iter_lines():
        chunk, done_usage = _parse_sse_line(model_name, line)
        if chunk:
            yield SpeechAudioChunk(chunk)
        if done_usage is not None:
            usage = done_usage
    yield SpeechFinishEvent(usage=usage or RequestUsage(unmeasured_requests=1))


def _resolve_openai_instructions(
    model_name: str, instructions: str | None, *, supports_instructions: bool
) -> str | Omit:
    if instructions is None:
        return OMIT
    if not supports_instructions:
        warn_unsupported_setting(model_name, 'openai_instructions', stacklevel=5)
        return OMIT
    return instructions


def _resolve_openai_stream_format(
    model_name: str,
    explicit: Literal['audio', 'sse'] | None,
    *,
    supports_sse: bool,
) -> tuple[Literal['audio', 'sse'], Literal['audio', 'sse'] | Omit]:
    if supports_sse:
        resolved: Literal['audio', 'sse'] = explicit or 'sse'
        return resolved, resolved
    if explicit == 'sse':
        raise UserError(
            f'Model {model_name!r} does not support `openai_stream_format="sse"`. '
            'Use `gpt-4o-mini-tts` for SSE usage streaming, or omit `openai_stream_format`.'
        )
    return 'audio', OMIT


def _parse_sse_line(model_name: str, line: str) -> tuple[bytes | None, RequestUsage | None]:
    stripped = line.strip()
    if not stripped or not stripped.startswith('data:'):
        return None, None
    payload = stripped[5:].strip()
    if payload == '[DONE]':
        return None, None
    try:
        event = json.loads(payload)
    except ValueError as e:
        raise UnexpectedModelBehavior(f'Invalid SSE event from OpenAI speech model {model_name!r}: {e}') from e
    if not isinstance(event, dict):
        raise UnexpectedModelBehavior(f'Expected JSON object SSE event from OpenAI speech model {model_name!r}.')
    event_dict = cast(dict[str, object], event)
    event_type = event_dict.get('type')
    if event_type == 'speech.audio.delta':
        audio_b64 = event_dict.get('audio')
        if isinstance(audio_b64, str) and audio_b64:
            return b64decode(audio_b64), None
        return None, None
    if event_type == 'speech.audio.done':
        raw_usage = event_dict.get('usage')
        if isinstance(raw_usage, dict):
            usage_dict = cast(dict[str, object], raw_usage)
            input_tokens = usage_dict.get('input_tokens')
            output_tokens = usage_dict.get('output_tokens')
            out_tokens = output_tokens if isinstance(output_tokens, int) else 0
            return None, RequestUsage(
                input_tokens=input_tokens if isinstance(input_tokens, int) else 0,
                output_tokens=out_tokens,
                # OpenAI `gpt-4o-mini-tts` pricing lists text input and audio output; all output tokens are audio.
                output_audio_tokens=out_tokens,
            )
        return None, RequestUsage(unmeasured_requests=1)
    return None, None


def _parse_sse_body(model_name: str, body: str) -> tuple[bytes, RequestUsage | None]:
    chunks: list[bytes] = []
    usage: RequestUsage | None = None
    for line in body.splitlines():
        chunk, done_usage = _parse_sse_line(model_name, line)
        if chunk:
            chunks.append(chunk)
        if done_usage is not None:
            usage = done_usage
    return b''.join(chunks), usage
