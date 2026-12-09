from __future__ import annotations

import re
import time
from dataclasses import dataclass, field
from typing import Any, Literal, Required, cast

import anyio
import httpx2
from typing_extensions import TypedDict

from pydantic_ai import _model_errors
from pydantic_ai.exceptions import ModelAPIError, ModelTimeoutError, UserError
from pydantic_ai.messages import AudioUrl, SpeechTimestamp, UploadedFile, VideoUrl
from pydantic_ai.models import check_allow_model_requests
from pydantic_ai.providers import Provider, infer_provider
from pydantic_ai.providers.assemblyai import AssemblyAIProvider
from pydantic_ai.usage import RequestUsage

from ._helpers import (
    download_audio_bytes,
    merge_headers,
    warn_dropped_languages,
    warn_unsupported_common_settings,
)
from .base import TranscriptionInput, TranscriptionModel
from .profiles import TranscriptionModelProfile, TranscriptionModelProfileSpec
from .result import TranscriptionResult
from .settings import TranscriptionSettings

LatestAssemblyAITranscriptionModelNames = Literal[
    'assemblyai-stt-3-7',
    'universal-2',
]
"""Latest AssemblyAI batch transcription models."""

AssemblyAITranscriptionModelName = str | LatestAssemblyAITranscriptionModelNames
"""Possible AssemblyAI transcription model names."""

_TRANSCRIPT_ID_RE = re.compile(r'^[A-Za-z0-9_-]+$')

_ASSEMBLYAI_NON_CONTENT_SETTINGS = frozenset(
    {
        'assemblyai_fallback_models',
        'assemblyai_speakers_expected',
        'assemblyai_multichannel',
        'assemblyai_language_detection',
        'assemblyai_redact_pii',
        'assemblyai_redact_pii_policies',
        'assemblyai_poll_interval',
        'assemblyai_delete_after_transcribe',
    }
)

_ASSEMBLYAI_SECRET_SETTINGS = frozenset({'assemblyai_webhook'})
_WEBHOOK_EXTRA_BODY_KEYS = frozenset({'webhook_url', 'webhook_auth_header_name', 'webhook_auth_header_value'})
_PII_EXTRA_BODY_PAIRS = (
    ('assemblyai_redact_pii', 'redact_pii'),
    ('assemblyai_redact_pii_policies', 'redact_pii_policies'),
)


class AssemblyAIWebhook(TypedDict, total=False):
    """Webhook configuration for AssemblyAI completion notifications.

    Bundling `url` and its authentication header in one mapping keeps destination and credentials
    bound together across shallow settings merges (`merge_transcription_settings`).
    """

    url: Required[str]
    """Webhook URL for completion notifications."""

    auth_header_name: str
    """Header name sent with webhook requests."""

    auth_header_value: str
    """Secret header value sent with webhook requests."""


class AssemblyAITranscriptionSettings(TranscriptionSettings, total=False):
    """Settings used for an AssemblyAI batch transcription request."""

    # ALL FIELDS MUST BE `assemblyai_` PREFIXED SO YOU CAN MERGE THEM WITH OTHER MODELS.

    assemblyai_prompt: str
    """Natural-language domain context prompt (supported on `assemblyai-stt-3-7`, mutually exclusive with `keyterms`)."""

    assemblyai_fallback_models: list[str]
    """Additional models appended after the primary model in `speech_models` (e.g. `['universal-2']`)."""

    assemblyai_speakers_expected: int
    """Expected number of speakers when `diarize=True`."""

    assemblyai_multichannel: bool
    """Transcribe each audio channel independently (billed per channel)."""

    assemblyai_language_detection: bool
    """Enable automatic language detection (AssemblyAI defaults to `en_us` when language params are omitted)."""

    assemblyai_redact_pii: bool
    """Enable PII redaction in the transcript."""

    assemblyai_redact_pii_policies: list[str]
    """PII policy names to redact when `assemblyai_redact_pii=True`."""

    assemblyai_poll_interval: float
    """Polling interval in seconds while awaiting completion. Defaults to `3.0`."""

    assemblyai_delete_after_transcribe: bool
    """Delete the transcript and any temporary upload on AssemblyAI immediately after fetching the completed result."""

    assemblyai_webhook: AssemblyAIWebhook
    """Webhook configuration for completion notifications (always stripped from OpenTelemetry spans)."""


@dataclass(init=False, eq=False)
class AssemblyAITranscriptionModel(TranscriptionModel):
    """AssemblyAI batch transcription model implementation.

    Uses [`AssemblyAIProvider`][pydantic_ai.providers.assemblyai.AssemblyAIProvider] directly over `httpx2`.
    Handles direct remote `audio_url` passthrough (when `AudioUrl.force_download=False`), `/v2/upload` for
    binary bytes, pre-uploaded `UploadedFile(provider_name='assemblyai')` references, and async job submission
    and polling.
    """

    _model_name: AssemblyAITranscriptionModelName = field(repr=False)
    _provider: AssemblyAIProvider = field(repr=False)

    def __init__(
        self,
        model_name: AssemblyAITranscriptionModelName,
        *,
        provider: Literal['assemblyai'] | Provider[Any] = 'assemblyai',
        settings: TranscriptionSettings | None = None,
        profile: TranscriptionModelProfileSpec | None = None,
    ):
        """Initialize an AssemblyAI transcription model.

        Args:
            model_name: AssemblyAI model ID (e.g. `'assemblyai-stt-3-7'`, `'universal-2'`).
            provider: `'assemblyai'` (default) or an [`AssemblyAIProvider`][pydantic_ai.providers.assemblyai.AssemblyAIProvider].
            settings: Default [`TranscriptionSettings`][pydantic_ai.transcription.TranscriptionSettings] for this model.
            profile: Optional [`TranscriptionModelProfile`][pydantic_ai.transcription.TranscriptionModelProfile] override.
        """
        self._model_name = model_name
        resolved = infer_provider(provider) if isinstance(provider, str) else provider
        if not isinstance(resolved, AssemblyAIProvider):
            raise UserError(
                '`AssemblyAITranscriptionModel` requires an `AssemblyAIProvider` or `provider="assemblyai"`.'
            )
        self._provider = resolved
        super().__init__(settings=settings, profile=profile)

    def _default_profile(self) -> TranscriptionModelProfile:
        is_stt3 = self._model_name.startswith('assemblyai-stt-3')
        return {
            'supports_multiple_languages': is_stt3,
            'supports_url_passthrough': True,
            'supports_uploaded_files': True,
            'supports_diarization': True,
            'supports_timestamps': True,
            'supported_timestamp_granularities': frozenset({'word', 'segment'}),
            'supports_keyterms': True,
            'supports_prompt': is_stt3,
            'non_content_settings': _ASSEMBLYAI_NON_CONTENT_SETTINGS,
            'secret_settings': _ASSEMBLYAI_SECRET_SETTINGS,
        }

    @property
    def base_url(self) -> str:
        return self._provider.base_url

    @property
    def model_name(self) -> AssemblyAITranscriptionModelName:
        """The transcription model name."""
        return self._model_name

    @property
    def system(self) -> str:
        """The transcription model provider."""
        return self._provider.name

    async def _submit(self, audio: TranscriptionInput, *, settings: AssemblyAITranscriptionSettings) -> str:
        """Upload (if needed) and submit a transcription job, returning its `transcript_id`."""
        check_allow_model_requests()
        profile = self.profile
        warn_unsupported_common_settings(self.model_name, settings, profile)

        headers = self._headers(settings)
        timeout = settings.get('timeout')
        # Build and validate request settings before uploading binary audio so rejected requests never leave orphan uploads.
        body = _build_submit_body(self.model_name, '', settings, profile)
        body['audio_url'] = await self._resolve_audio_url(audio, headers, timeout=timeout)
        payload = await self._request_json(
            'POST', f'{self.base_url}/v2/transcript', headers=headers, json_body=body, timeout=timeout
        )
        transcript_id = payload.get('id')
        if not isinstance(transcript_id, str) or not transcript_id or not _TRANSCRIPT_ID_RE.fullmatch(transcript_id):
            raise ModelAPIError(
                model_name=self.model_name, message=f'Invalid or missing transcript id in response: {payload!r}'
            )
        return transcript_id

    async def _get_transcript(
        self,
        transcript_id: str,
        *,
        extra_headers: dict[str, str] | None = None,
        timeout: float | None = None,
    ) -> dict[str, Any]:
        headers = self._headers({'extra_headers': extra_headers} if extra_headers else {})
        return await self._request_json(
            'GET', f'{self.base_url}/v2/transcript/{transcript_id}', headers=headers, timeout=timeout
        )

    async def _delete_transcript(
        self,
        transcript_id: str,
        *,
        extra_headers: dict[str, str] | None = None,
        timeout: float | None = None,
    ) -> None:
        headers = self._headers({'extra_headers': extra_headers} if extra_headers else {})
        await self._request_json(
            'DELETE', f'{self.base_url}/v2/transcript/{transcript_id}', headers=headers, timeout=timeout
        )

    async def transcribe(
        self, audio: TranscriptionInput, *, settings: TranscriptionSettings | None = None
    ) -> TranscriptionResult:
        """Submit and poll an AssemblyAI transcription job until completion."""
        typed_settings = cast(AssemblyAITranscriptionSettings, self.prepare_transcribe(audio, settings))
        if typed_settings.get('assemblyai_delete_after_transcribe') and isinstance(audio, UploadedFile):
            raise UserError(
                'Cannot combine `assemblyai_delete_after_transcribe=True` with `UploadedFile`, because deleting an '
                'AssemblyAI transcript also deletes its referenced upload.'
            )
        timeout = typed_settings.get('timeout')
        deadline = time.monotonic() + timeout if timeout is not None else None
        transcript_id = await self._submit(audio, settings=typed_settings)
        payload = await self._poll_transcript(transcript_id, typed_settings, deadline=deadline)
        if typed_settings.get('assemblyai_delete_after_transcribe'):
            await self._delete_transcript(transcript_id, extra_headers=typed_settings.get('extra_headers'))
        return self._map_response(payload, typed_settings)

    async def _poll_transcript(
        self,
        transcript_id: str,
        settings: AssemblyAITranscriptionSettings,
        *,
        deadline: float | None,
    ) -> dict[str, Any]:
        poll_interval = settings.get('assemblyai_poll_interval', 3.0)
        extra_headers = settings.get('extra_headers')
        while True:
            remaining = _remaining_timeout(deadline, self.model_name, f'AssemblyAI transcript {transcript_id!r}')
            payload = await self._get_transcript(transcript_id, extra_headers=extra_headers, timeout=remaining)
            status = payload.get('status')
            if deadline is not None and time.monotonic() >= deadline:
                if status == 'completed' and settings.get('assemblyai_delete_after_transcribe'):
                    await self._delete_transcript(transcript_id, extra_headers=extra_headers)
                raise ModelTimeoutError(
                    model_name=self.model_name,
                    message=f'Timed out waiting for AssemblyAI transcript {transcript_id!r}',
                )
            if status == 'completed':
                return payload
            if status == 'error':
                error_msg = payload.get('error') or 'AssemblyAI transcription failed'
                raise ModelAPIError(model_name=self.model_name, message=str(error_msg))
            sleep_for = poll_interval if deadline is None else min(poll_interval, max(0.0, deadline - time.monotonic()))
            await anyio.sleep(sleep_for)

    def _headers(self, settings: AssemblyAITranscriptionSettings) -> dict[str, str]:
        return merge_headers({'Authorization': self._provider.api_key}, settings.get('extra_headers'))

    async def _resolve_audio_url(
        self, audio: TranscriptionInput, headers: dict[str, str], *, timeout: float | None = None
    ) -> str:
        if isinstance(audio, UploadedFile):
            if audio.provider_name != 'assemblyai':
                raise UserError(
                    "AssemblyAI transcription requires `UploadedFile(provider_name='assemblyai')`, "
                    f'got {audio.provider_name!r}'
                )
            return audio.file_id
        if (
            isinstance(audio, (AudioUrl, VideoUrl))
            and not audio.force_download
            and self.profile.get('supports_url_passthrough')
        ):
            return audio.url
        data, _ = await download_audio_bytes(audio)
        upload_headers = merge_headers(headers, {'Content-Type': 'application/octet-stream'})
        uploaded = await self._request_json(
            'POST', f'{self.base_url}/v2/upload', headers=upload_headers, content=data, timeout=timeout
        )
        upload_url = uploaded.get('upload_url')
        if not isinstance(upload_url, str) or not upload_url:
            raise ModelAPIError(model_name=self.model_name, message=f'Missing upload_url in response: {uploaded!r}')
        return upload_url

    async def _request_json(
        self,
        method: str,
        url: str,
        *,
        headers: dict[str, str],
        json_body: dict[str, Any] | None = None,
        content: bytes | None = None,
        timeout: float | None = None,
    ) -> dict[str, Any]:
        check_allow_model_requests()
        try:
            if timeout is not None:
                response = await self._provider.client.request(
                    method, url, headers=headers, json=json_body, content=content, timeout=timeout
                )
            else:
                response = await self._provider.client.request(
                    method, url, headers=headers, json=json_body, content=content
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
        return cast(dict[str, Any], payload)

    def _map_response(self, payload: dict[str, Any], settings: AssemblyAITranscriptionSettings) -> TranscriptionResult:
        timestamps = _map_timestamps(payload, settings.get('timestamps'))
        usage = _map_usage(payload)
        provider_details = _collect_provider_details(payload)
        model_used = payload.get('speech_model_used')
        language = payload.get('language_code')
        response_id = payload.get('id')

        return TranscriptionResult(
            str(payload.get('text') or ''),
            language=language if isinstance(language, str) and language else None,
            timestamps=timestamps,
            usage=usage,
            model_name=model_used if isinstance(model_used, str) and model_used else self.model_name,
            provider_name=self.system,
            provider_url=self.base_url,
            provider_response_id=response_id if isinstance(response_id, str) else None,
            provider_details=provider_details or None,
        )


def _remaining_timeout(deadline: float | None, model_name: str, label: str) -> float | None:
    if deadline is None:
        return None
    remaining = deadline - time.monotonic()
    if remaining <= 0:
        raise ModelTimeoutError(model_name=model_name, message=f'Timed out waiting for {label}')
    return remaining


def _build_submit_body(
    model_name: str,
    audio_url: str,
    settings: AssemblyAITranscriptionSettings,
    profile: TranscriptionModelProfile,
) -> dict[str, Any]:
    fallbacks = settings.get('assemblyai_fallback_models') or []
    body: dict[str, Any] = {
        'audio_url': audio_url,
        'speech_models': [model_name, *fallbacks],
    }
    _apply_language_body(body, model_name, settings, profile)
    _apply_feature_body(body, settings)
    if isinstance(extra_body := settings.get('extra_body'), dict):
        extra = cast(dict[str, Any], extra_body)
        if settings.get('assemblyai_webhook') is not None and not _WEBHOOK_EXTRA_BODY_KEYS.isdisjoint(extra):
            raise UserError(
                'Cannot combine `assemblyai_webhook` with raw `webhook_*` fields in `extra_body`; '
                'configure the webhook URL and auth headers together in `assemblyai_webhook`.'
            )
        for setting_key, wire_key in _PII_EXTRA_BODY_PAIRS:
            if settings.get(setting_key) is not None and wire_key in extra:
                raise UserError(f'Cannot set both `{setting_key}` and `extra_body[{wire_key!r}]`.')
        body.update(extra)
    if body.get('webhook_auth_header_value') is not None:
        webhook_url = body.get('webhook_url')
        if not isinstance(webhook_url, str) or httpx2.URL(webhook_url).scheme != 'https':
            raise UserError('AssemblyAI webhooks with `auth_header_value` require an `https://` webhook URL.')
    return body


def _apply_language_body(
    body: dict[str, Any],
    model_name: str,
    settings: AssemblyAITranscriptionSettings,
    profile: TranscriptionModelProfile,
) -> None:
    languages = settings.get('languages')
    if languages:
        if profile.get('supports_multiple_languages') and len(languages) > 1:
            body['language_codes'] = list(languages)
        else:
            if len(languages) > 1:
                warn_dropped_languages(model_name, stacklevel=4)
            body['language_code'] = languages[0]
    elif (detect := settings.get('assemblyai_language_detection')) is not None:
        body['language_detection'] = detect


def _apply_feature_body(body: dict[str, Any], settings: AssemblyAITranscriptionSettings) -> None:
    if (diarize := settings.get('diarize')) is not None:
        body['speaker_labels'] = diarize
    if keyterms := settings.get('keyterms'):
        body['keyterms_prompt'] = list(keyterms)
    field_map = (
        ('assemblyai_prompt', 'prompt'),
        ('assemblyai_speakers_expected', 'speakers_expected'),
        ('assemblyai_multichannel', 'multichannel'),
        ('assemblyai_redact_pii', 'redact_pii'),
        ('assemblyai_redact_pii_policies', 'redact_pii_policies'),
    )
    body.update({wire: val for key, wire in field_map if (val := settings.get(key)) is not None})
    if webhook := settings.get('assemblyai_webhook'):
        body['webhook_url'] = webhook['url']
        if (header_name := webhook.get('auth_header_name')) is not None:
            body['webhook_auth_header_name'] = header_name
        if (header_value := webhook.get('auth_header_value')) is not None:
            body['webhook_auth_header_value'] = header_value


def _map_timestamps(
    payload: dict[str, Any], timestamps_setting: bool | Literal['word', 'segment'] | None
) -> list[SpeechTimestamp]:
    if timestamps_setting is False:
        return []
    utterances = payload.get('utterances')
    if timestamps_setting == 'segment' and isinstance(utterances, list) and utterances:
        return [
            SpeechTimestamp(
                text=str(utt.get('text', '')),
                start_ms=int(utt.get('start', 0)),
                duration_ms=max(0, int(utt.get('end', 0)) - int(utt.get('start', 0))),
                granularity='segment',
                speaker_id=str(utt['speaker']) if utt.get('speaker') is not None else None,
            )
            for utt in cast(list[dict[str, Any]], utterances)
        ]
    words = payload.get('words')
    if isinstance(words, list):
        return [
            SpeechTimestamp(
                text=str(word.get('text', '')),
                start_ms=int(word.get('start', 0)),
                duration_ms=max(0, int(word.get('end', 0)) - int(word.get('start', 0))),
                granularity='word',
                speaker_id=str(word['speaker']) if word.get('speaker') is not None else None,
            )
            for word in cast(list[dict[str, Any]], words)
        ]
    return []


def _map_usage(payload: dict[str, Any]) -> RequestUsage:
    duration = payload.get('audio_duration')
    if not isinstance(duration, (int, float)):
        return RequestUsage(unmeasured_requests=1)
    channels = payload.get('audio_channels')
    channel_count = channels if isinstance(channels, int) and channels > 0 else 1
    billed_seconds = float(duration) * channel_count
    return RequestUsage(audio_seconds=billed_seconds) if billed_seconds > 0 else RequestUsage()


def _collect_provider_details(payload: dict[str, Any]) -> dict[str, Any]:
    details: dict[str, Any] = {}
    for key in ('language_confidence', 'confidence', 'audio_channels', 'speech_model_used', 'utterances'):
        if payload.get(key) is not None:
            details[key] = payload[key]
    return details
