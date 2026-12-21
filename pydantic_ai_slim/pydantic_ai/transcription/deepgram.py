from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal, Required, cast

from pydantic import ConfigDict, TypeAdapter, with_config
from typing_extensions import TypedDict

from pydantic_ai.exceptions import UserError
from pydantic_ai.messages import AudioUrl, SpeechTimestamp, VideoUrl
from pydantic_ai.models import check_allow_model_requests
from pydantic_ai.providers import infer_provider
from pydantic_ai.providers.deepgram import DeepgramProvider
from pydantic_ai.usage import RequestUsage

from ._helpers import (
    build_timestamp,
    download_audio_bytes,
    is_hosted_endpoint,
    merge_extra_query,
    merge_headers,
    normalize_media_type,
    post_json,
    resolve_single_language,
    validate_extra_body,
    warn_unsupported_common_settings,
    warn_unsupported_setting,
)
from ._languages import normalize_language
from .base import TranscriptionInput, TranscriptionModel
from .profiles import TranscriptionModelProfile, TranscriptionModelProfileSpec
from .result import TranscriptionResult
from .settings import TranscriptionSettings

LatestDeepgramTranscriptionModelNames = Literal[
    'nova-3',
    'nova-3-general',
    'nova-3-medical',
    'nova-2',
    'whisper-large',
    'whisper-medium',
    'whisper-small',
    'whisper-base',
    'whisper-tiny',
]
"""Latest Deepgram pre-recorded transcription models."""

DeepgramTranscriptionModelName = str | LatestDeepgramTranscriptionModelNames
"""Possible Deepgram transcription model names."""

_NUMBER_ONLY_REDACT_VALUES = frozenset({'numbers', 'aggressive_numbers'})
_RESERVED_EXTRA_QUERY_KEYS = frozenset({'callback', 'callback_method'})
_DEEPGRAM_CLOUD_HOSTS = frozenset({'api.deepgram.com', 'api.eu.deepgram.com'})


class _DeepgramWord(TypedDict, total=False):
    word: str
    punctuated_word: str | None
    start: Required[float]
    end: Required[float]
    speaker: int | str | None


class _DeepgramAlternative(TypedDict, total=False):
    transcript: Required[str]
    languages: list[str] | None
    words: list[_DeepgramWord] | None


class _DeepgramChannel(TypedDict, total=False):
    detected_language: str | None
    language_confidence: float | None
    alternatives: list[_DeepgramAlternative] | None


@with_config(ConfigDict(extra='allow'))
class _DeepgramUtterance(TypedDict, total=False):
    transcript: Required[str]
    start: Required[float]
    end: Required[float]
    speaker: int | str | None


class _DeepgramResults(TypedDict, total=False):
    channels: list[_DeepgramChannel] | None
    utterances: list[_DeepgramUtterance] | None


class _DeepgramMetadata(TypedDict, total=False):
    request_id: str | None
    duration: float | None
    channels: int | None


class _DeepgramResponse(TypedDict, total=False):
    metadata: _DeepgramMetadata | None
    results: Required[_DeepgramResults]


_DEEPGRAM_RESPONSE_ADAPTER = TypeAdapter(_DeepgramResponse)


class DeepgramTranscriptionSettings(TranscriptionSettings, total=False):
    """Settings used for a Deepgram pre-recorded transcription request (`POST /v1/listen`)."""

    # ALL FIELDS MUST BE `deepgram_` PREFIXED SO YOU CAN MERGE THEM WITH OTHER MODELS.

    deepgram_smart_format: bool
    """Format punctuation, numbers, dates, currencies, and emails."""

    deepgram_punctuate: bool
    """Add punctuation and capitalization."""

    deepgram_utterances: bool
    """Segment speech into semantic utterances (`results.utterances`)."""

    deepgram_paragraphs: bool
    """Split transcript into paragraphs (`results.channels[].alternatives[].paragraphs`)."""

    deepgram_detect_language: bool | list[str]
    """Enable automatic language detection (`True`) or restrict detection to candidate BCP-47 languages."""

    deepgram_multichannel: bool
    """Transcribe each audio channel independently (billed per channel).

    Word-level `timestamps` across channels are sorted chronologically by `start_ms`; channel origin is not recorded on `SpeechTimestamp`.
    """

    deepgram_redact: list[str]
    """Redaction policies to apply (e.g. `['pci', 'pii', 'ssn']`)."""

    deepgram_redact_usage: bool
    """Redact selected query parameters (such as `keyterm` and `keywords`) from Deepgram usage logs.

    Deepgram still records `tag` values. Use non-sensitive labels for tags.
    """

    deepgram_mip_opt_out: bool
    """Opt out of Deepgram's Model Improvement Program."""

    deepgram_keywords: list[str]
    """Legacy Nova-2 keyword boosting entries (e.g. `['Pydantic:2']`). Treated as content and redacted when `include_content=False`."""

    deepgram_encoding: str
    """Raw audio encoding for headerless streams (e.g. `'linear16'`)."""

    deepgram_sample_rate: int
    """Sample rate in Hz for headerless audio streams (e.g. `16000`)."""


@dataclass(init=False, eq=False)
class DeepgramTranscriptionModel(TranscriptionModel):
    """Deepgram pre-recorded transcription model implementation (`POST /v1/listen`).

    Uses [`DeepgramProvider`][pydantic_ai.providers.deepgram.DeepgramProvider] directly over `httpx2`,
    supporting native remote URL passthrough (`{"url": ...}`), raw binary uploads, query-parameter
    configuration (including `extra_query`), speaker diarization, Nova-3 multilingual code-switching
    and `keyterms`, and multichannel duration billing.

    Note:
        Deepgram passes `keyterms` and `deepgram_keywords` in the `/v1/listen` URL query string. Deployments
        passing sensitive terms (such as patient or customer names) should strip query strings from HTTP client
        and proxy logs (or raise the `httpx2` logger level above `INFO`) in addition to setting
        `include_content=False` and `deepgram_redact_usage=True`.
    """

    _model_name: DeepgramTranscriptionModelName = field(repr=False)
    _provider: DeepgramProvider = field(repr=False)

    def __init__(
        self,
        model_name: DeepgramTranscriptionModelName,
        *,
        provider: Literal['deepgram'] | DeepgramProvider = 'deepgram',
        settings: TranscriptionSettings | None = None,
        profile: TranscriptionModelProfileSpec | None = None,
    ):
        """Initialize a Deepgram transcription model.

        Args:
            model_name: Deepgram model ID (e.g. `'nova-3'`, `'nova-2'`).
            provider: `'deepgram'` (default) or a [`DeepgramProvider`][pydantic_ai.providers.deepgram.DeepgramProvider].
            settings: Default [`TranscriptionSettings`][pydantic_ai.transcription.TranscriptionSettings] for this model.
            profile: Optional [`TranscriptionModelProfile`][pydantic_ai.transcription.TranscriptionModelProfile] override.
        """
        self._model_name = model_name
        resolved = infer_provider(provider) if isinstance(provider, str) else provider
        if not isinstance(resolved, DeepgramProvider):
            raise UserError('`DeepgramTranscriptionModel` requires a `DeepgramProvider` or `provider="deepgram"`.')
        self._provider = resolved
        super().__init__(settings=settings, profile=profile)

    def _default_profile(self) -> TranscriptionModelProfile:
        # Nova-3 supports `language=multi` with `language_hint` code-switching biasing
        # (https://developers.deepgram.com/docs/multilingual-codeswitching) and `keyterm` prompting
        # (https://developers.deepgram.com/docs/keyterm; Nova-2 uses legacy `keywords`).
        is_nova3 = self._model_name.startswith('nova-3')
        # Hosted and self-hosted Deepgram `/v1/listen` both accept `{"url": ...}`
        # (https://developers.deepgram.com/docs/pre-recorded-audio). Default URL passthrough only on
        # Deepgram's cloud hosts so self-hosted internal endpoints still use local SSRF-checked
        # downloads unless opted in via `profile={'supports_url_passthrough': True}`.
        is_cloud = is_hosted_endpoint(self.base_url, _DEEPGRAM_CLOUD_HOSTS)
        return {
            'supports_multiple_languages': is_nova3,
            'supports_url_passthrough': is_cloud,
            # `/v1/listen` provides `diarize=true`, default word timestamps, and `utterances=true`
            # segment timestamps (https://developers.deepgram.com/docs/pre-recorded-audio).
            'supports_diarization': True,
            'supported_timestamp_granularities': frozenset({'word', 'segment'}),
            'supports_keyterms': is_nova3,
        }

    @property
    def base_url(self) -> str:
        return self._provider.base_url

    @property
    def model_name(self) -> DeepgramTranscriptionModelName:
        """The transcription model name."""
        return self._model_name

    @property
    def system(self) -> str:
        """The transcription model provider."""
        return self._provider.name

    async def transcribe(
        self, audio: TranscriptionInput, *, settings: TranscriptionSettings | None = None
    ) -> TranscriptionResult:
        """Transcribe audio using Deepgram's `/v1/listen` endpoint."""
        check_allow_model_requests()
        settings = cast(DeepgramTranscriptionSettings, self.prepare_transcribe(audio, settings))

        profile = self.profile
        warn_unsupported_common_settings(self.model_name, settings, profile)
        query_params = _build_query_params(self.model_name, settings, profile)
        headers = merge_headers({'Authorization': f'Token {self._provider.api_key}'}, settings.get('extra_headers'))

        payload, request_id = await self._send_request(audio, settings, headers, query_params)
        return self._map_response(payload, settings=settings, request_id=request_id)

    async def _send_request(
        self,
        audio: TranscriptionInput,
        settings: DeepgramTranscriptionSettings,
        headers: dict[str, str],
        query_params: list[tuple[str, str]],
    ) -> tuple[_DeepgramResponse, str | None]:
        url = f'{self.base_url}/v1/listen'
        params = tuple(query_params)
        final_url = self._provider.client.build_request('POST', url, params=params).url
        _validate_final_query_params(list(final_url.params.multi_items()))
        body, content, content_type = await self._prepare_payload(audio, settings)
        request_headers = merge_headers(headers, {'Content-Type': content_type}) if content_type else headers
        payload, response_headers = await post_json(
            self._provider.client,
            url,
            model_name=self.model_name,
            response_adapter=_DEEPGRAM_RESPONSE_ADAPTER,
            headers=request_headers,
            params=params,
            json_body=body,
            content=content,
            timeout=settings.get('timeout'),
        )
        return payload, response_headers.get('dg-request-id')

    async def _prepare_payload(
        self,
        audio: TranscriptionInput,
        settings: DeepgramTranscriptionSettings,
    ) -> tuple[dict[str, object] | None, bytes | None, str | None]:
        if (
            isinstance(audio, (AudioUrl, VideoUrl))
            and not audio.force_download
            and self.profile.get('supports_url_passthrough')
        ):
            body: dict[str, object] = {'url': audio.url}
            extra_dict = validate_extra_body(
                settings.get('extra_body'),
                forbidden={'url'},
                forbidden_error='Cannot override `url` via `extra_body`; pass audio via the `audio` argument.',
            )
            if extra_dict is not None:
                body.update(extra_dict)
            return body, None, None
        if settings.get('extra_body') is not None:
            warn_unsupported_setting(self.model_name, 'extra_body', stacklevel=5)
        data, media_type = await download_audio_bytes(audio)
        base_media_type = normalize_media_type(media_type)
        if not (
            base_media_type.startswith('audio/')
            or base_media_type.startswith('video/')
            or base_media_type == 'application/octet-stream'
        ):
            raise UserError(
                'Deepgram binary transcription requires an audio, video, or octet-stream media type, '
                f'got {media_type!r}'
            )
        return None, data, base_media_type

    def _map_response(
        self,
        payload: _DeepgramResponse,
        *,
        settings: DeepgramTranscriptionSettings,
        request_id: str | None,
    ) -> TranscriptionResult:
        metadata: _DeepgramMetadata = payload.get('metadata') or {}
        results: _DeepgramResults = payload['results']
        channels: list[_DeepgramChannel] = results.get('channels') or []

        text = _extract_text(channels)
        language = normalize_language(_extract_language(channels))
        timestamps = _map_timestamps(results, channels, settings)
        usage = _map_usage(metadata)
        provider_details = _collect_provider_details(metadata, results, channels)
        response_id = metadata.get('request_id') or request_id

        return TranscriptionResult(
            text,
            language=language,
            timestamps=timestamps,
            usage=usage,
            model_name=self.model_name,
            provider_name=self.system,
            provider_url=self.base_url,
            provider_response_id=response_id,
            provider_details=provider_details or None,
        )


def _build_query_params(
    model_name: str,
    settings: DeepgramTranscriptionSettings,
    profile: TranscriptionModelProfile,
) -> list[tuple[str, str]]:
    params: list[tuple[str, str]] = [('model', model_name)]
    _append_language_params(params, model_name, settings, profile)

    if (diarize := settings.get('diarize')) is not None:
        params.append(('diarize', 'true' if diarize else 'false'))

    timestamps = settings.get('timestamps')
    if timestamps == 'segment' and 'deepgram_utterances' not in settings:
        params.append(('utterances', 'true'))

    if (keyterms := settings.get('keyterms')) and profile.get('supports_keyterms'):
        params.extend(('keyterm', term) for term in keyterms)

    _append_provider_params(params, settings)
    extra_query = settings.get('extra_query')
    _validate_extra_query(settings, extra_query)
    merged = merge_extra_query(params, extra_query)
    _validate_final_query_params(merged)
    return merged


def _validate_extra_query(
    settings: DeepgramTranscriptionSettings,
    extra_query: dict[str, Any] | None,
) -> None:
    if not extra_query:
        return
    extra_keys_lower = {k.lower() for k in extra_query}
    for setting_key, wire_key in (
        ('deepgram_redact_usage', 'redact_usage'),
        ('deepgram_mip_opt_out', 'mip_opt_out'),
    ):
        if settings.get(setting_key) is not None and wire_key in extra_keys_lower:
            raise UserError(f'Cannot set both `{setting_key}` and `extra_query[{wire_key!r}]`.')


def _is_english_tag(tag: str) -> bool:
    lower = tag.lower()
    return lower == 'en' or lower.startswith('en-')


def _validate_final_query_params(params: list[tuple[str, str]]) -> None:
    # Callback delivery omits the inline transcript (`https://developers.deepgram.com/docs/pre-recorded-audio`).
    if any(key.lower() in _RESERVED_EXTRA_QUERY_KEYS for key, _ in params):
        raise UserError(
            'Deepgram `callback` and `callback_method` query parameters are not supported by `transcribe()`, '
            'which expects an inline transcript response.'
        )
    # Deepgram entity redaction supports English only; number redaction works across languages
    # (https://developers.deepgram.com/docs/redaction).
    if not any(key.lower() == 'redact' and val.lower() not in _NUMBER_ONLY_REDACT_VALUES for key, val in params):
        return
    for key, val in params:
        key_lower = key.lower()
        if key_lower == 'language' and not _is_english_tag(val):
            raise UserError(
                f'Deepgram entity redaction only supports English, not `language={val!r}`; '
                'use number-only redaction (`["numbers"]`) for multilingual or non-English audio.'
            )
        if key_lower == 'detect_language' and val.lower() != 'false' and not _is_english_tag(val):
            raise UserError(
                'Deepgram entity redaction only supports English and cannot be combined with unrestricted '
                'or non-English `detect_language`; use number-only redaction (`["numbers"]`) instead.'
            )


def _append_language_params(
    params: list[tuple[str, str]],
    model_name: str,
    settings: DeepgramTranscriptionSettings,
    profile: TranscriptionModelProfile,
) -> None:
    languages = settings.get('languages')
    if languages and len(languages) > 1 and profile.get('supports_multiple_languages'):
        params.append(('language', 'multi'))
        params.extend(('language_hint', lang) for lang in languages)
        return
    if (selected := resolve_single_language(model_name, languages, stacklevel=5)) is not None:
        params.append(('language', selected))
        return

    detect = settings.get('deepgram_detect_language')
    if isinstance(detect, bool):
        params.append(('detect_language', 'true' if detect else 'false'))
    elif isinstance(detect, list):
        params.extend(('detect_language', lang) for lang in detect)


def _append_provider_params(params: list[tuple[str, str]], settings: DeepgramTranscriptionSettings) -> None:
    bool_map = (
        ('deepgram_smart_format', 'smart_format'),
        ('deepgram_punctuate', 'punctuate'),
        ('deepgram_utterances', 'utterances'),
        ('deepgram_paragraphs', 'paragraphs'),
        ('deepgram_multichannel', 'multichannel'),
        ('deepgram_redact_usage', 'redact_usage'),
        ('deepgram_mip_opt_out', 'mip_opt_out'),
    )
    params.extend(
        (wire, 'true' if val else 'false') for key, wire in bool_map if isinstance((val := settings.get(key)), bool)
    )
    if (encoding := settings.get('deepgram_encoding')) is not None:
        params.append(('encoding', encoding))
    if (sample_rate := settings.get('deepgram_sample_rate')) is not None:
        params.append(('sample_rate', str(sample_rate)))
    if redact := settings.get('deepgram_redact'):
        params.extend(('redact', policy) for policy in redact)
    if keywords := settings.get('deepgram_keywords'):
        params.extend(('keywords', kw) for kw in keywords)


def _extract_text(channels: list[_DeepgramChannel]) -> str:
    texts: list[str] = []
    for channel in channels:
        alts = channel.get('alternatives') or []
        if alts:
            texts.append(alts[0]['transcript'])
    return '\n'.join(texts)


def _extract_language(channels: list[_DeepgramChannel]) -> str | None:
    if not channels:
        return None
    detected = channels[0].get('detected_language')
    if detected:
        return detected
    alts = channels[0].get('alternatives') or []
    if alts:
        langs = alts[0].get('languages')
        if langs:
            return langs[0]
    return None


def _map_timestamps(
    results: _DeepgramResults,
    channels: list[_DeepgramChannel],
    settings: DeepgramTranscriptionSettings,
) -> list[SpeechTimestamp]:
    timestamps_setting = settings.get('timestamps')
    if timestamps_setting is False:
        return []
    utterances = results.get('utterances')
    if utterances and (
        timestamps_setting == 'segment' or (settings.get('deepgram_utterances') and timestamps_setting != 'word')
    ):
        return [
            build_timestamp(
                utt['transcript'],
                utt['start'],
                utt['end'],
                granularity='segment',
                speaker_id=str(speaker) if (speaker := utt.get('speaker')) is not None else None,
            )
            for utt in utterances
        ]

    return _channel_word_timestamps(channels)


def _channel_word_timestamps(channels: list[_DeepgramChannel]) -> list[SpeechTimestamp]:
    words: list[SpeechTimestamp] = []
    for channel in channels:
        alts = channel.get('alternatives') or []
        if not alts:
            continue
        for w in alts[0].get('words') or []:
            text = w.get('punctuated_word') or w.get('word', '')
            speaker = w.get('speaker')
            words.append(
                build_timestamp(
                    text,
                    w['start'],
                    w['end'],
                    granularity='word',
                    speaker_id=str(speaker) if speaker is not None else None,
                )
            )
    if len(channels) > 1:
        words.sort(key=lambda ts: ts.start_ms)
    return words


def _map_usage(metadata: _DeepgramMetadata) -> RequestUsage:
    duration = metadata.get('duration')
    if duration is None:
        return RequestUsage(unmeasured_requests=1)
    channels = metadata.get('channels')
    channel_count = channels if channels is not None and channels > 0 else 1
    billed_seconds = duration * channel_count
    return RequestUsage(audio_seconds=billed_seconds) if billed_seconds > 0 else RequestUsage()


def _collect_provider_details(
    metadata: _DeepgramMetadata,
    results: _DeepgramResults,
    channels: list[_DeepgramChannel],
) -> dict[str, Any]:
    details: dict[str, Any] = {}
    if (duration := metadata.get('duration')) is not None:
        details['duration'] = duration
    if (channel_count := metadata.get('channels')) is not None:
        details['channels'] = channel_count
    if channels:
        if (detected := channels[0].get('detected_language')) is not None:
            details['detected_language'] = detected
        if (alts := channels[0].get('alternatives')) and (langs := alts[0].get('languages')) is not None:
            details['languages'] = langs
        if (lang_conf := channels[0].get('language_confidence')) is not None:
            details['language_confidence'] = lang_conf
    if utterances := results.get('utterances'):
        details['utterances'] = utterances
    return details
