from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal, cast

import httpx2

from pydantic_ai import _model_errors
from pydantic_ai.exceptions import ModelAPIError, UserError
from pydantic_ai.messages import AudioUrl, BinaryContent, SpeechTimestamp, UploadedFile, VideoUrl
from pydantic_ai.models import check_allow_model_requests
from pydantic_ai.providers import Provider, infer_provider
from pydantic_ai.providers.deepgram import DeepgramProvider
from pydantic_ai.usage import RequestUsage

from ._helpers import (
    download_audio_bytes,
    merge_extra_query,
    merge_headers,
    normalize_media_type,
    warn_dropped_languages,
    warn_unsupported_common_settings,
    warn_unsupported_setting,
)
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

_DEEPGRAM_NON_CONTENT_SETTINGS = frozenset(
    {
        'deepgram_smart_format',
        'deepgram_punctuate',
        'deepgram_utterances',
        'deepgram_paragraphs',
        'deepgram_detect_language',
        'deepgram_multichannel',
        'deepgram_redact',
        'deepgram_redact_usage',
        'deepgram_mip_opt_out',
        'deepgram_encoding',
        'deepgram_sample_rate',
    }
)
_NUMBER_ONLY_REDACT_VALUES = frozenset({'numbers', 'aggressive_numbers'})
_RESERVED_EXTRA_QUERY_KEYS = frozenset({'callback', 'callback_method'})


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
    """Transcribe each audio channel independently (billed per channel)."""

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
        provider: Literal['deepgram'] | Provider[Any] = 'deepgram',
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
        is_nova3 = self._model_name.startswith('nova-3')
        is_cloud = httpx2.URL(self.base_url).host in {'api.deepgram.com', 'api.eu.deepgram.com'}
        return {
            'supports_multiple_languages': is_nova3,
            'supports_url_passthrough': is_cloud,
            'supports_uploaded_files': False,
            'supports_diarization': True,
            'supports_timestamps': True,
            'supported_timestamp_granularities': frozenset({'word', 'segment'}),
            'supports_keyterms': is_nova3,
            'supports_prompt': False,
            'non_content_settings': _DEEPGRAM_NON_CONTENT_SETTINGS,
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
        if isinstance(audio, UploadedFile):
            raise UserError('Deepgram transcription does not support `UploadedFile` inputs')

        profile = self.profile
        warn_unsupported_common_settings(self.model_name, settings, profile)
        query_params = _build_query_params(self.model_name, settings, profile)
        headers = merge_headers({'Authorization': f'Token {self._provider.api_key}'}, settings.get('extra_headers'))

        payload, request_id = await self._send_request(audio, settings, headers, query_params)
        return self._map_response(payload, settings=settings, request_id=request_id)

    async def _send_request(
        self,
        audio: AudioUrl | VideoUrl | BinaryContent,
        settings: DeepgramTranscriptionSettings,
        headers: dict[str, str],
        query_params: list[tuple[str, str]],
    ) -> tuple[dict[str, Any], str | None]:
        url = f'{self.base_url}/v1/listen'
        timeout = settings.get('timeout')
        params = tuple(query_params)
        final_url = self._provider.client.build_request('POST', url, params=params).url
        _validate_final_query_params(list(final_url.params.multi_items()))
        body, content, content_type = await self._prepare_payload(audio, settings)
        request_headers = merge_headers(headers, {'Content-Type': content_type}) if content_type else headers
        try:
            if timeout is not None:
                response = await self._provider.client.post(
                    url, headers=request_headers, params=params, json=body, content=content, timeout=timeout
                )
            else:
                response = await self._provider.client.post(
                    url, headers=request_headers, params=params, json=body, content=content
                )
        except httpx2.HTTPStatusError as e:
            raise _model_errors.transport_status_error(self.model_name, e.response) from e
        except httpx2.TransportError as e:
            raise _model_errors.connection_error(
                self.model_name, str(e), e, timeout=isinstance(e, httpx2.TimeoutException)
            ) from e

        if response.status_code >= 400:
            raise _model_errors.transport_status_error(self.model_name, response)

        try:
            payload = response.json()
        except ValueError as e:
            raise ModelAPIError(model_name=self.model_name, message=f'Invalid JSON response: {e}') from e
        if not isinstance(payload, dict):
            raise ModelAPIError(
                model_name=self.model_name, message=f'Expected a JSON object response, got: {payload!r}'
            )
        return cast(dict[str, Any], payload), response.headers.get('dg-request-id')

    async def _prepare_payload(
        self,
        audio: AudioUrl | VideoUrl | BinaryContent,
        settings: DeepgramTranscriptionSettings,
    ) -> tuple[dict[str, Any] | None, bytes | None, str | None]:
        if (
            isinstance(audio, (AudioUrl, VideoUrl))
            and not audio.force_download
            and self.profile.get('supports_url_passthrough')
        ):
            body: dict[str, Any] = {'url': audio.url}
            if isinstance(extra_body := settings.get('extra_body'), dict):
                extra = cast(dict[str, Any], extra_body)
                if 'url' in extra:
                    raise UserError('Cannot override `url` via `extra_body`; pass audio via the `audio` argument.')
                body.update(extra)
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
        payload: dict[str, Any],
        *,
        settings: DeepgramTranscriptionSettings,
        request_id: str | None,
    ) -> TranscriptionResult:
        metadata = cast(dict[str, Any], payload.get('metadata') or {})
        results = cast(dict[str, Any], payload.get('results') or {})
        channels = cast(list[dict[str, Any]], results.get('channels') or [])

        text = _extract_text(channels)
        language = _extract_language(channels)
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
            provider_response_id=response_id if isinstance(response_id, str) else None,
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
    if any(key.lower() in _RESERVED_EXTRA_QUERY_KEYS for key, _ in params):
        raise UserError(
            'Deepgram `callback` and `callback_method` query parameters are not supported by `transcribe()`, '
            'which expects an inline transcript response.'
        )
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
    if languages:
        if len(languages) > 1:
            warn_dropped_languages(model_name, stacklevel=4)
        params.append(('language', languages[0]))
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


def _extract_text(channels: list[dict[str, Any]]) -> str:
    texts: list[str] = []
    for channel in channels:
        alts = cast(list[dict[str, Any]], channel.get('alternatives') or [])
        if alts:
            texts.append(str(alts[0].get('transcript', '')))
    return '\n'.join(texts)


def _extract_language(channels: list[dict[str, Any]]) -> str | None:
    if not channels:
        return None
    detected = channels[0].get('detected_language')
    if isinstance(detected, str) and detected:
        return detected
    alts = cast(list[dict[str, Any]], channels[0].get('alternatives') or [])
    if alts:
        langs = alts[0].get('languages')
        if isinstance(langs, list) and langs and isinstance(langs[0], str):
            return langs[0]
    return None


def _map_timestamps(
    results: dict[str, Any],
    channels: list[dict[str, Any]],
    settings: DeepgramTranscriptionSettings,
) -> list[SpeechTimestamp]:
    timestamps_setting = settings.get('timestamps')
    if timestamps_setting is False:
        return []
    utterances = results.get('utterances')
    if (
        isinstance(utterances, list)
        and utterances
        and (timestamps_setting == 'segment' or (settings.get('deepgram_utterances') and timestamps_setting != 'word'))
    ):
        return [
            SpeechTimestamp(
                text=str(utt.get('transcript', '')),
                start_ms=round(float(utt.get('start', 0.0)) * 1000),
                duration_ms=max(0, round((float(utt.get('end', 0.0)) - float(utt.get('start', 0.0))) * 1000)),
                granularity='segment',
                speaker_id=str(utt['speaker']) if utt.get('speaker') is not None else None,
            )
            for utt in cast(list[dict[str, Any]], utterances)
        ]

    words: list[SpeechTimestamp] = []
    for channel in channels:
        alts = cast(list[dict[str, Any]], channel.get('alternatives') or [])
        if not alts:
            continue
        for w in cast(list[dict[str, Any]], alts[0].get('words') or []):
            start = float(w.get('start', 0.0))
            end = float(w.get('end', start))
            text = str(w.get('punctuated_word') or w.get('word', ''))
            speaker = w.get('speaker')
            words.append(
                SpeechTimestamp(
                    text=text,
                    start_ms=round(start * 1000),
                    duration_ms=max(0, round((end - start) * 1000)),
                    granularity='word',
                    speaker_id=str(speaker) if speaker is not None else None,
                )
            )
    return words


def _map_usage(metadata: dict[str, Any]) -> RequestUsage:
    duration = metadata.get('duration')
    if not isinstance(duration, (int, float)):
        return RequestUsage(unmeasured_requests=1)
    channels = metadata.get('channels')
    channel_count = channels if isinstance(channels, int) and channels > 0 else 1
    billed_seconds = float(duration) * channel_count
    return RequestUsage(audio_seconds=billed_seconds) if billed_seconds > 0 else RequestUsage()


def _collect_provider_details(
    metadata: dict[str, Any],
    results: dict[str, Any],
    channels: list[dict[str, Any]],
) -> dict[str, Any]:
    details: dict[str, Any] = {}
    if (duration := metadata.get('duration')) is not None:
        details['duration'] = duration
    if (channel_count := metadata.get('channels')) is not None:
        details['channels'] = channel_count
    if channels and (lang_conf := channels[0].get('language_confidence')) is not None:
        details['language_confidence'] = lang_conf
    if isinstance(utterances := results.get('utterances'), list) and utterances:
        details['utterances'] = utterances
    return details
