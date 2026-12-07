from __future__ import annotations

import base64
import re
import time
from dataclasses import dataclass, field
from typing import Any, Literal, cast

import anyio
import httpx2

from pydantic_ai import _model_errors
from pydantic_ai._http import AsyncHTTPClient, create_async_httpx2_client
from pydantic_ai._ssrf import DownloadTooLargeError
from pydantic_ai.exceptions import ModelAPIError, ModelTimeoutError, UserError
from pydantic_ai.messages import AudioUrl, BinaryContent, SpeechTimestamp, UploadedFile, VideoUrl
from pydantic_ai.models import (
    _download_within_request_budget,  # pyright: ignore[reportPrivateUsage]
    check_allow_model_requests,
)
from pydantic_ai.providers import Provider, infer_provider
from pydantic_ai.providers.google_cloud import GoogleCloudProvider
from pydantic_ai.usage import RequestUsage

from ._helpers import merge_headers, warn_unsupported_common_settings
from .base import TranscriptionInput, TranscriptionModel
from .profiles import TranscriptionModelProfile, TranscriptionModelProfileSpec
from .result import TranscriptionResult
from .settings import TranscriptionSettings

try:
    import google.auth
    from google.auth.credentials import Credentials
    from google.auth.transport.requests import Request as GoogleAuthRequest
except ImportError as _import_error:
    raise ImportError(
        'Please install `google-genai` to use the Google Cloud transcription model, '
        'you can use the `google` optional group — `pip install "pydantic-ai-slim[google]"`'
    ) from _import_error

LatestGoogleTranscriptionModelNames = Literal[
    'chirp_3',
    'chirp_2',
    'long',
    'short',
]
"""Latest Google Cloud Speech-to-Text v2 batch transcription models."""

GoogleTranscriptionModelName = str | LatestGoogleTranscriptionModelNames
"""Possible Google Cloud Speech-to-Text v2 model names."""

_LOCATION_RE = re.compile(r'^[a-z0-9-]+$')
_PROJECT_RE = re.compile(r'^[a-z0-9][a-z0-9.:-]*$')
_RECOGNIZER_RE = re.compile(r'^[A-Za-z0-9_-]+$')
_OPERATION_NAME_RE = re.compile(r'^projects/[a-z0-9][a-z0-9.:-]*/locations/[a-z0-9-]+/operations/[A-Za-z0-9_-]+$')
_MAX_SYNC_AUDIO_BYTES = 10 * 1024 * 1024
"""Google Cloud Speech-to-Text v2 synchronous `Recognize` inline payload limit (10 MiB)."""
_RESERVED_SYNC_EXTRA_BODY_KEYS = frozenset({'content', 'uri'})
_RESERVED_BATCH_EXTRA_BODY_KEYS = frozenset({'files', 'recognitionOutputConfig', 'recognition_output_config'})
_STANDARD_HTTPX_HEADERS = frozenset({'accept', 'accept-encoding', 'connection', 'user-agent'})


def _url_origin(url: str) -> tuple[str, str, int | None]:
    parsed = httpx2.URL(url)
    return parsed.scheme, parsed.host, parsed.port


def _client_has_custom_state(client: AsyncHTTPClient) -> bool:
    return (
        client.auth is not None
        or bool(client.cookies)
        or bool(client.params)
        or any(name.lower() not in _STANDARD_HTTPX_HEADERS for name in client.headers)
    )


def _assert_client_origin_allowed(
    provider: GoogleCloudProvider,
    client: AsyncHTTPClient,
    *,
    inherited: bool,
    speech_url: str,
) -> None:
    if inherited and _client_has_custom_state(client) and _url_origin(speech_url) != _url_origin(provider.base_url):
        raise UserError(
            '`GoogleCloudProvider.http_client` carries custom headers, cookies, params, or auth targeting a '
            'different origin; pass an explicitly scoped `http_client` to `GoogleTranscriptionModel(...)`.'
        )


def _resolve_speech_base_url(provider: GoogleCloudProvider, base_url: str | None) -> str | None:
    if base_url is not None:
        parsed = httpx2.URL(base_url)
        if parsed.scheme != 'https' or not parsed.host:
            raise UserError('Invalid Google Speech `base_url`: must be an `https://` URL with a host.')
        return base_url.rstrip('/')
    provider_host = httpx2.URL(provider.base_url).host
    if provider_host and not (provider_host == 'googleapis.com' or provider_host.endswith('.googleapis.com')):
        raise UserError(
            '`GoogleCloudProvider` is configured with a custom `base_url`, '
            'so `GoogleTranscriptionModel` will not bypass it to call `speech.googleapis.com` directly. '
            'Pass an explicit Speech v2 endpoint via `GoogleTranscriptionModel(..., base_url=...)`.'
        )
    return None


def _resolve_speech_http_client(
    provider: GoogleCloudProvider, http_client: AsyncHTTPClient | None, speech_base_url: str | None
) -> tuple[AsyncHTTPClient, bool]:
    if http_client is not None:
        return http_client, False
    provider_client = provider.http_client
    inherited = provider_client is not None
    resolved_client = provider_client or create_async_httpx2_client()
    speech_url = speech_base_url or f'https://{provider.location or "us"}-speech.googleapis.com/v2'
    _assert_client_origin_allowed(provider, resolved_client, inherited=inherited, speech_url=speech_url)
    return resolved_client, inherited


_GOOGLE_NON_CONTENT_SETTINGS = frozenset(
    {
        'google_recognizer',
        'google_location',
        'google_processing_strategy',
        'google_enable_automatic_punctuation',
        'google_profanity_filter',
        'google_multi_channel',
        'google_poll_interval',
    }
)


class GoogleTranscriptionSettings(TranscriptionSettings, total=False):
    """Settings used for a Google Cloud Speech-to-Text v2 transcription request."""

    # ALL FIELDS MUST BE `google_` PREFIXED SO YOU CAN MERGE THEM WITH OTHER MODELS.

    google_recognizer: str
    """Named Speech v2 Recognizer resource ID, or `'_'` (default) for inline config."""

    google_location: str
    """Regional or multi-regional Speech v2 location (e.g. `'us'`, `'eu'`, `'us-central1'`). Overrides the provider's location."""

    google_processing_strategy: Literal['STANDARD', 'DYNAMIC_BATCHING']
    """BatchRecognize processing strategy. `'DYNAMIC_BATCHING'` uses async slack capacity at a lower rate."""

    google_prompt: str
    """Custom formatting/domain prompt for `chirp_3` (`customPromptConfig.customPrompt`). Treated as content."""

    google_enable_automatic_punctuation: bool
    """Add automatic punctuation to the transcript."""

    google_profanity_filter: bool
    """Replace profanity with asterisks."""

    google_multi_channel: bool
    """Transcribe each audio channel separately (`SEPARATE_RECOGNITION_PER_CHANNEL`)."""

    google_poll_interval: float
    """Polling interval in seconds when waiting on a `BatchRecognize` LRO. Defaults to `3.0`."""


@dataclass(init=False, eq=False)
class GoogleTranscriptionModel(TranscriptionModel):
    """Google Cloud Speech-to-Text v2 transcription model (`chirp_3`, `chirp_2`, `long`, `short`).

    Uses [`GoogleCloudProvider`][pydantic_ai.providers.google_cloud.GoogleCloudProvider] credentials directly
    over `httpx2` against `https://{location}-speech.googleapis.com/v2` (no extra `google-cloud-speech`
    dependency). Routes inline audio via `:recognize` and GCS `gs://` `UploadedFile` / `DYNAMIC_BATCHING`
    requests via `:batchRecognize` with LRO polling.
    """

    _model_name: GoogleTranscriptionModelName = field(repr=False)
    _provider: GoogleCloudProvider = field(repr=False)
    _http_client: AsyncHTTPClient = field(repr=False)
    _inherited_http_client: bool = field(default=False, repr=False)
    _base_url: str | None = field(default=None, repr=False)
    _adc_credentials: Credentials | None = field(default=None, init=False, repr=False)

    def __init__(
        self,
        model_name: GoogleTranscriptionModelName,
        *,
        provider: Literal['google-cloud'] | Provider[Any] = 'google-cloud',
        settings: TranscriptionSettings | None = None,
        profile: TranscriptionModelProfileSpec | None = None,
        http_client: AsyncHTTPClient | None = None,
        base_url: str | None = None,
    ):
        """Initialize a Google Cloud Speech-to-Text v2 transcription model.

        Args:
            model_name: Speech v2 model ID (e.g. `'chirp_3'`, `'chirp_2'`, `'long'`, `'short'`).
            provider: `'google-cloud'` (default) or a [`GoogleCloudProvider`][pydantic_ai.providers.google_cloud.GoogleCloudProvider].
            settings: Default [`TranscriptionSettings`][pydantic_ai.transcription.TranscriptionSettings] for this model.
            profile: Optional [`TranscriptionModelProfile`][pydantic_ai.transcription.TranscriptionModelProfile] override.
            http_client: Optional custom `httpx2.AsyncClient` for Speech v2 REST calls.
            base_url: Optional explicit Speech v2 REST endpoint override (e.g. `'https://gw.example/speech/v2'`).
                Required when `provider` is configured with a custom non-Google `base_url`.
        """
        self._model_name = model_name
        resolved = infer_provider(provider) if isinstance(provider, str) else provider
        if not isinstance(resolved, GoogleCloudProvider):
            raise UserError('`GoogleTranscriptionModel` requires a `GoogleCloudProvider` or `provider="google-cloud"`.')
        self._provider = resolved
        self._base_url = _resolve_speech_base_url(resolved, base_url)
        self._http_client, self._inherited_http_client = _resolve_speech_http_client(
            resolved, http_client, self._base_url
        )
        super().__init__(settings=settings, profile=profile)

    def _default_profile(self) -> TranscriptionModelProfile:
        is_chirp3 = self._model_name == 'chirp_3'
        is_chirp = self._model_name in {'chirp_3', 'chirp_2'}
        return (
            {
                'supports_multiple_languages': True,
                'supports_url_passthrough': True,
                'supports_uploaded_files': True,
                'supports_diarization': is_chirp3,
                'supports_timestamps': True,
                'supported_timestamp_granularities': frozenset({'word'}),
                'supports_keyterms': True,
                'supports_prompt': is_chirp3,
                'non_content_settings': _GOOGLE_NON_CONTENT_SETTINGS,
                'secret_settings': frozenset(),
            }
            if is_chirp
            else {
                'supports_multiple_languages': True,
                'supports_url_passthrough': True,
                'supports_uploaded_files': True,
                'supports_diarization': False,
                'supports_timestamps': True,
                'supported_timestamp_granularities': frozenset({'word'}),
                'supports_keyterms': True,
                'supports_prompt': False,
                'non_content_settings': _GOOGLE_NON_CONTENT_SETTINGS,
                'secret_settings': frozenset(),
            }
        )

    @property
    def base_url(self) -> str:
        if self._base_url is not None:
            return self._base_url
        location = self._provider.location or 'us'
        return f'https://{location}-speech.googleapis.com/v2'

    @property
    def model_name(self) -> GoogleTranscriptionModelName:
        """The transcription model name."""
        return self._model_name

    @property
    def system(self) -> str:
        """The transcription model provider."""
        return self._provider.name

    async def transcribe(
        self, audio: TranscriptionInput, *, settings: TranscriptionSettings | None = None
    ) -> TranscriptionResult:
        """Transcribe audio using Google Cloud Speech-to-Text v2."""
        check_allow_model_requests()
        typed_settings = cast(GoogleTranscriptionSettings, self.prepare_transcribe(audio, settings))
        profile = self.profile
        warn_unsupported_common_settings(self.model_name, typed_settings, profile)

        project = self._provider.project
        if not project:
            raise UserError(
                'Google Cloud Speech-to-Text requires a `project` on `GoogleCloudProvider` '
                '(or the `GOOGLE_CLOUD_PROJECT` environment variable).'
            )
        location = typed_settings.get('google_location') or self._provider.location or 'us'
        recognizer = typed_settings.get('google_recognizer', '_')
        _validate_google_endpoint_parts(project, location, recognizer)
        base_url = self._base_url or f'https://{location}-speech.googleapis.com/v2'
        _assert_client_origin_allowed(
            self._provider, self._http_client, inherited=self._inherited_http_client, speech_url=base_url
        )
        recognizer_path = f'projects/{project}/locations/{location}/recognizers/{recognizer}'

        config = _build_recognition_config(self.model_name, typed_settings, profile)
        gcs_uri = _extract_gcs_uri(audio, profile)

        use_batch = gcs_uri is not None or typed_settings.get('google_processing_strategy') == 'DYNAMIC_BATCHING'
        if use_batch:
            return await self._batch_recognize(
                base_url=base_url,
                recognizer_path=recognizer_path,
                config=config,
                gcs_uri=gcs_uri,
                settings=typed_settings,
            )

        assert not isinstance(audio, UploadedFile)
        raw_bytes = await _load_sync_audio_bytes(audio)
        body: dict[str, Any] = {'config': config, 'content': base64.b64encode(raw_bytes).decode('ascii')}
        if isinstance(extra_body := typed_settings.get('extra_body'), dict):
            extra = cast(dict[str, Any], extra_body)
            if not _RESERVED_SYNC_EXTRA_BODY_KEYS.isdisjoint(extra):
                raise UserError(
                    'Cannot override `content` or `uri` via `extra_body`; pass audio via the `audio` argument.'
                )
            body.update(extra)
        payload = await self._request_json(
            'POST',
            f'{base_url}/{recognizer_path}:recognize',
            settings=typed_settings,
            json_body=body,
            timeout=typed_settings.get('timeout'),
        )
        return self._map_recognize_payload(payload, base_url=base_url, response_id=None, settings=typed_settings)

    async def _batch_recognize(
        self,
        *,
        base_url: str,
        recognizer_path: str,
        config: dict[str, Any],
        gcs_uri: str | None,
        settings: GoogleTranscriptionSettings,
    ) -> TranscriptionResult:
        if gcs_uri is None:
            raise UserError(
                'Google Cloud Speech batch recognition (`DYNAMIC_BATCHING`) requires audio in a Google Cloud '
                'Storage bucket (`gs://` URI).'
            )
        body: dict[str, Any] = {
            'config': config,
            'files': [{'uri': gcs_uri}],
            'recognitionOutputConfig': {'inlineResponseConfig': {}},
        }
        if (strategy := settings.get('google_processing_strategy')) is not None:
            body['processingStrategy'] = strategy
        if isinstance(extra_body := settings.get('extra_body'), dict):
            extra = cast(dict[str, Any], extra_body)
            if not _RESERVED_BATCH_EXTRA_BODY_KEYS.isdisjoint(extra):
                raise UserError(
                    'Cannot override `files` or `recognitionOutputConfig` via `extra_body`; '
                    'pass audio via the `audio` argument and use inline batch results.'
                )
            body.update(extra)

        timeout = settings.get('timeout')
        deadline = time.monotonic() + timeout if timeout is not None else None
        op = await self._request_json(
            'POST',
            f'{base_url}/{recognizer_path}:batchRecognize',
            settings=settings,
            json_body=body,
            timeout=timeout,
        )
        op_name = op.get('name')
        if not isinstance(op_name, str) or not _OPERATION_NAME_RE.fullmatch(op_name) or '..' in op_name:
            raise ModelAPIError(
                model_name=self.model_name, message=f'Invalid or missing operation name in response: {op!r}'
            )

        completed = await self._poll_operation(base_url, op_name, settings, deadline=deadline)
        transcript_payload = _extract_batch_transcript(completed, self.model_name)
        return self._map_recognize_payload(
            transcript_payload, base_url=base_url, response_id=op_name, settings=settings
        )

    async def _poll_operation(
        self,
        base_url: str,
        op_name: str,
        settings: GoogleTranscriptionSettings,
        *,
        deadline: float | None,
    ) -> dict[str, Any]:
        poll_interval = settings.get('google_poll_interval', 3.0)
        op_url = f'{base_url}/{op_name}'
        while True:
            remaining = _remaining_timeout(deadline, self.model_name, f'Google Speech operation {op_name!r}')
            payload = await self._request_json('GET', op_url, settings=settings, timeout=remaining)
            if deadline is not None and time.monotonic() >= deadline:
                raise ModelTimeoutError(
                    model_name=self.model_name,
                    message=f'Timed out waiting for Google Speech operation {op_name!r}',
                )
            if payload.get('done'):
                if error := payload.get('error'):
                    raise ModelAPIError(model_name=self.model_name, message=str(error))
                return payload
            sleep_for = poll_interval if deadline is None else min(poll_interval, max(0.0, deadline - time.monotonic()))
            await anyio.sleep(sleep_for)

    async def _auth_headers(self, settings: GoogleTranscriptionSettings, method: str, url: str) -> dict[str, str]:
        extra_headers = settings.get('extra_headers')
        has_gateway_auth = self._base_url is not None and _client_has_custom_state(self._http_client)
        has_auth_override = (
            self._http_client.auth is not None
            or any(key.lower() == 'authorization' for key in self._http_client.headers)
            or (extra_headers is not None and any(key.lower() == 'authorization' for key in extra_headers))
        )
        if has_gateway_auth or has_auth_override:
            return dict(extra_headers) if extra_headers else {}
        credentials: Credentials | None = self._provider.credentials or self._adc_credentials
        if credentials is None:
            credentials = await anyio.to_thread.run_sync(_default_google_credentials)
            self._adc_credentials = credentials
        auth_headers: dict[str, str] = {}
        await anyio.to_thread.run_sync(
            credentials.before_request,  # pyright: ignore[reportUnknownMemberType,reportUnknownArgumentType]
            GoogleAuthRequest(),
            method,
            url,
            auth_headers,
        )
        return merge_headers(auth_headers, extra_headers)

    async def _request_json(
        self,
        method: str,
        url: str,
        *,
        settings: GoogleTranscriptionSettings,
        json_body: dict[str, Any] | None = None,
        timeout: float | None = None,
    ) -> dict[str, Any]:
        headers = await self._auth_headers(settings, method, url)
        try:
            if timeout is not None:
                response = await self._http_client.request(
                    method, url, headers=headers, json=json_body, timeout=timeout, follow_redirects=False
                )
            else:
                response = await self._http_client.request(
                    method, url, headers=headers, json=json_body, follow_redirects=False
                )
        except httpx2.HTTPStatusError as e:
            raise _model_errors.transport_status_error(self.model_name, e.response) from e
        except httpx2.TransportError as e:
            raise _model_errors.connection_error(
                self.model_name, str(e), e, timeout=isinstance(e, httpx2.TimeoutException)
            ) from e

        if response.status_code >= 300:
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

    def _map_recognize_payload(
        self,
        payload: dict[str, Any],
        *,
        base_url: str,
        response_id: str | None,
        settings: GoogleTranscriptionSettings,
    ) -> TranscriptionResult:
        results = cast(list[dict[str, Any]], payload.get('results') or [])
        text, timestamps, language = _extract_results(
            results, include_timestamps=settings.get('timestamps') is not False
        )
        metadata = cast(dict[str, Any], payload.get('metadata') or {})
        usage = _parse_billed_duration(metadata.get('totalBilledDuration'))
        provider_details: dict[str, Any] = {}
        if (strategy := settings.get('google_processing_strategy')) is not None:
            provider_details['processing_strategy'] = strategy
        if (billed := metadata.get('totalBilledDuration')) is not None:
            provider_details['total_billed_duration'] = billed

        return TranscriptionResult(
            text,
            language=language,
            timestamps=timestamps,
            usage=usage,
            model_name=self.model_name,
            provider_name=self.system,
            provider_url=base_url,
            provider_response_id=response_id,
            provider_details=provider_details or None,
        )


def _default_google_credentials() -> Credentials:
    result = cast(
        tuple[Credentials, str | None],
        google.auth.default(scopes=['https://www.googleapis.com/auth/cloud-platform']),  # pyright: ignore[reportUnknownMemberType]
    )
    return result[0]


def _extract_batch_transcript(completed: dict[str, Any], model_name: str) -> dict[str, Any]:
    batch_response = cast(dict[str, Any], completed.get('response') or {})
    results_map = cast(dict[str, Any], batch_response.get('results') or {})
    first_file: dict[str, Any] = cast(dict[str, Any], next(iter(results_map.values()))) if results_map else {}
    if error := first_file.get('error'):
        raise ModelAPIError(model_name=model_name, message=str(error))
    inline_result = cast(dict[str, Any], first_file.get('inlineResult') or {})
    transcript_payload = cast(dict[str, Any], inline_result.get('transcript') or {})
    if 'metadata' not in transcript_payload and 'metadata' in first_file:
        transcript_payload['metadata'] = first_file['metadata']
    if 'metadata' not in transcript_payload and 'totalBilledDuration' in batch_response:
        transcript_payload['metadata'] = {'totalBilledDuration': batch_response['totalBilledDuration']}
    return transcript_payload


def _validate_google_endpoint_parts(project: str, location: str, recognizer: str) -> None:
    if not _LOCATION_RE.fullmatch(location):
        raise UserError(
            f'Invalid Google Cloud Speech location {location!r}; expected lowercase letters, digits, and hyphens.'
        )
    if not _PROJECT_RE.fullmatch(project) or '..' in project:
        raise UserError(f'Invalid Google Cloud project ID {project!r}.')
    if not _RECOGNIZER_RE.fullmatch(recognizer):
        raise UserError(f'Invalid Google Cloud Speech recognizer ID {recognizer!r}.')


def _remaining_timeout(deadline: float | None, model_name: str, label: str) -> float | None:
    if deadline is None:
        return None
    remaining = deadline - time.monotonic()
    if remaining <= 0:
        raise ModelTimeoutError(model_name=model_name, message=f'Timed out waiting for {label}')
    return remaining


def _extract_gcs_uri(audio: TranscriptionInput, profile: TranscriptionModelProfile) -> str | None:
    if isinstance(audio, UploadedFile):
        if audio.provider_name not in {'google-cloud', 'google-vertex'}:
            raise UserError(
                "Google Cloud transcription requires `UploadedFile(provider_name='google-cloud')`, "
                f'got {audio.provider_name!r}'
            )
        if not audio.file_id.startswith('gs://'):
            raise UserError(
                f'Google Cloud transcription `UploadedFile.file_id` must be a `gs://` URI, got {audio.file_id!r}'
            )
        return audio.file_id
    if isinstance(audio, (AudioUrl, VideoUrl)) and audio.url.startswith('gs://') and not audio.force_download:
        if not profile.get('supports_url_passthrough'):
            raise UserError(
                'Google Cloud `gs://` URL passthrough is disabled by this model profile '
                '(`supports_url_passthrough=False`).'
            )
        return audio.url
    return None


async def _load_sync_audio_bytes(audio: AudioUrl | VideoUrl | BinaryContent) -> bytes:
    if isinstance(audio, BinaryContent):
        data = audio.data
    else:
        if isinstance(audio, VideoUrl) and audio.is_youtube:
            raise UserError('Downloading YouTube videos is not supported.')
        try:
            response = await _download_within_request_budget(
                audio.url, allow_local=audio.force_download == 'allow-local', max_bytes=_MAX_SYNC_AUDIO_BYTES
            )
        except DownloadTooLargeError as e:
            raise UserError(
                f'Google Cloud Speech synchronous recognition accepts at most {_MAX_SYNC_AUDIO_BYTES} bytes of '
                'inline audio; pass a `gs://` URI for larger files.'
            ) from e
        data = response.content
    if len(data) > _MAX_SYNC_AUDIO_BYTES:
        raise UserError(
            f'Google Cloud Speech synchronous recognition accepts at most {_MAX_SYNC_AUDIO_BYTES} bytes of '
            f'inline audio (got {len(data)} bytes); pass a `gs://` URI for larger files.'
        )
    return data


def _build_recognition_config(
    model_name: str,
    settings: GoogleTranscriptionSettings,
    profile: TranscriptionModelProfile,
) -> dict[str, Any]:
    languages = settings.get('languages')
    if languages:
        language_codes = list(languages)
    elif model_name in {'chirp_3', 'chirp_2'}:
        language_codes = ['auto']
    else:
        raise UserError(
            f'Google Cloud Speech model {model_name!r} requires `languages` (BCP-47 codes such as `["en-US"]`).'
        )

    features: dict[str, Any] = {}
    if settings.get('timestamps') in (True, 'word'):
        features['enableWordTimeOffsets'] = True
    if settings.get('diarize') and profile.get('supports_diarization'):
        features['diarizationConfig'] = {}
    if (punct := settings.get('google_enable_automatic_punctuation')) is not None:
        features['enableAutomaticPunctuation'] = punct
    if (profanity := settings.get('google_profanity_filter')) is not None:
        features['profanityFilter'] = profanity
    if settings.get('google_multi_channel'):
        features['multiChannelMode'] = 'SEPARATE_RECOGNITION_PER_CHANNEL'
    if (prompt := settings.get('google_prompt')) and profile.get('supports_prompt'):
        features['customPromptConfig'] = {'customPrompt': prompt}

    config: dict[str, Any] = {
        'autoDecodingConfig': {},
        'model': model_name,
        'languageCodes': language_codes,
    }
    if features:
        config['features'] = features
    if keyterms := settings.get('keyterms'):
        config['adaptation'] = {
            'phraseSets': [{'inlinePhraseSet': {'phrases': [{'value': term} for term in keyterms]}}]
        }
    return config


def _extract_results(
    results: list[dict[str, Any]], *, include_timestamps: bool
) -> tuple[str, list[SpeechTimestamp], str | None]:
    parts: list[str] = []
    timestamps: list[SpeechTimestamp] = []
    language: str | None = None
    for entry in results:
        if language is None and isinstance(lang := entry.get('languageCode'), str) and lang:
            language = lang
        alts = cast(list[dict[str, Any]], entry.get('alternatives') or [])
        if not alts:
            continue
        alt = alts[0]
        if transcript := alt.get('transcript'):
            parts.append(str(transcript))
        if include_timestamps:
            timestamps.extend(_map_google_words(cast(list[dict[str, Any]], alt.get('words') or [])))
    return ' '.join(parts), timestamps, language


def _map_google_words(words: list[dict[str, Any]]) -> list[SpeechTimestamp]:
    mapped: list[SpeechTimestamp] = []
    for word in words:
        start_s = _parse_proto_seconds(word.get('startOffset'))
        end_s = _parse_proto_seconds(word.get('endOffset'))
        speaker = word.get('speakerLabel')
        mapped.append(
            SpeechTimestamp(
                text=str(word.get('word', '')),
                start_ms=round(start_s * 1000),
                duration_ms=max(0, round((end_s - start_s) * 1000)),
                granularity='word',
                speaker_id=str(speaker) if speaker is not None else None,
            )
        )
    return mapped


def _parse_proto_seconds(raw: Any) -> float:
    if isinstance(raw, (int, float)):
        return float(raw)
    if isinstance(raw, str) and raw.endswith('s'):
        try:
            return float(raw[:-1])
        except ValueError:
            return 0.0
    return 0.0


def _parse_billed_duration(raw: Any) -> RequestUsage:
    if raw is None:
        return RequestUsage(unmeasured_requests=1)
    seconds = _parse_proto_seconds(raw)
    return RequestUsage(audio_seconds=seconds) if seconds > 0 else RequestUsage()
