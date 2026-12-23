from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal, NamedTuple, Required, cast

from pydantic import ConfigDict, TypeAdapter, with_config
from typing_extensions import TypedDict

from pydantic_ai.exceptions import UserError
from pydantic_ai.messages import SpeechTimestamp
from pydantic_ai.models import check_allow_model_requests
from pydantic_ai.providers import infer_provider
from pydantic_ai.providers.fishaudio import FishAudioProvider
from pydantic_ai.usage import RequestUsage

from ._helpers import (
    AUDIO_FILE_EXTENSIONS,
    build_timestamp,
    download_audio_bytes,
    merge_extra_query,
    merge_headers,
    post_json,
    resolve_audio_extension,
    resolve_single_language,
    serialize_form_value,
    validate_extra_body,
    warn_unsupported_common_settings,
    warn_unsupported_setting,
)
from ._languages import normalize_language
from .base import TranscriptionInput, TranscriptionModel
from .profiles import TranscriptionModelProfile, TranscriptionModelProfileSpec
from .result import TranscriptionResult
from .settings import TranscriptionSettings

LatestFishAudioTranscriptionModelNames = Literal[
    'transcribe-2-pro',
    'transcribe-1-pro',
]
"""Latest Fish Audio batch speech-to-text models.

`transcribe-1` is deprecated and scheduled for retirement on December 31, 2026 per
https://api.fish.audio/openapi.json, so it is omitted from this alias (still accepted as a `str`).
"""

FishAudioTranscriptionModelName = str | LatestFishAudioTranscriptionModelNames
"""Possible Fish Audio transcription model names."""

_PRO_MODEL_NAMES = frozenset({'transcribe-2-pro', 'transcribe-1-pro'})
_V2_PRO_MODEL_NAME = 'transcribe-2-pro'

# Fish Audio `POST /v1/asr` format support per https://api.fish.audio/openapi.json:
# - Pro models accept WAV, MP3, AAC (including M4A/MP4), FLAC, Ogg (Opus or Vorbis), WebM/Matroska, and MOV.
# - `transcribe-1` (and any unknown header, which silently falls back to `transcribe-1`) accepts WAV, MP3,
#   AAC, FLAC, and Ogg.
# - AIFF, Core Audio Format, WMA, AMR, AC-3, and raw headerless PCM are rejected.
_LEGACY_EXT_NAMES = frozenset({'wav', 'mp3', 'mpga', 'aac', 'm4a', 'mp4', 'flac', 'ogg', 'opus'})
_FISH_AUDIO_LEGACY_EXTENSIONS: dict[str, str] = {
    **{k: v for k, v in AUDIO_FILE_EXTENSIONS.items() if v in _LEGACY_EXT_NAMES},
    'audio/aac': 'aac',
    'audio/x-aac': 'aac',
    'audio/opus': 'opus',
}
_FISH_AUDIO_PRO_EXTENSIONS: dict[str, str] = {
    **_FISH_AUDIO_LEGACY_EXTENSIONS,
    'audio/webm': 'webm',
    'video/webm': 'webm',
    'audio/x-matroska': 'mkv',
    'video/x-matroska': 'mkv',
    'video/quicktime': 'mov',
}

_ScopedFieldKey = Literal[
    'fishaudio_tag_audio_events',
    'fishaudio_num_speakers',
    'fishaudio_min_speakers',
    'fishaudio_max_speakers',
    'fishaudio_text_format',
    'fishaudio_verbatim',
]


class _ScopedField(NamedTuple):
    key: _ScopedFieldKey
    wire_name: str
    is_bool: bool
    scope: Literal['diarization', 'pro', 'v2_pro']


# `diarization` fields follow `profile.get('supports_diarization')`; `pro`/`v2_pro` fields
# (`fishaudio_tag_audio_events`, `fishaudio_text_format`, `fishaudio_verbatim`) and the Pro media-type
# table intentionally key off exact model IDs because `TranscriptionModelProfile` has no flag for them.
_SCOPED_FIELDS: tuple[_ScopedField, ...] = (
    _ScopedField('fishaudio_tag_audio_events', 'tag_audio_events', is_bool=True, scope='pro'),
    _ScopedField('fishaudio_num_speakers', 'num_speakers', is_bool=False, scope='diarization'),
    _ScopedField('fishaudio_min_speakers', 'min_speakers', is_bool=False, scope='diarization'),
    _ScopedField('fishaudio_max_speakers', 'max_speakers', is_bool=False, scope='diarization'),
    _ScopedField('fishaudio_text_format', 'text_format', is_bool=False, scope='v2_pro'),
    _ScopedField('fishaudio_verbatim', 'verbatim', is_bool=True, scope='v2_pro'),
)


@with_config(ConfigDict(extra='allow'))
class _FishAudioSegment(TypedDict):
    text: Required[str]
    start: Required[float]
    end: Required[float]


@with_config(ConfigDict(extra='allow'))
class _FishAudioSpeakerTurn(TypedDict):
    speaker: Required[str]
    text: Required[str]
    start: Required[float]
    end: Required[float]


class _FishAudioResponse(TypedDict, total=False):
    text: Required[str]
    duration: float | None
    segments: list[_FishAudioSegment]
    speaker_turns: list[_FishAudioSpeakerTurn] | None
    language_code: str | None
    language: str | None
    request_id: str | None


_FISH_AUDIO_RESPONSE_ADAPTER = TypeAdapter(_FishAudioResponse)


class FishAudioTranscriptionSettings(TranscriptionSettings, total=False):
    """Settings used for a Fish Audio speech-to-text request (`POST /v1/asr`)."""

    # ALL FIELDS MUST BE `fishaudio_` PREFIXED SO YOU CAN MERGE THEM WITH OTHER MODELS.

    fishaudio_tag_audio_events: bool
    """Pro models only. Keep bracketed emotion and vocal-event cues such as `[laughter]` in `text` and
    `speaker_turns` (API default `True`).
    """

    fishaudio_num_speakers: int
    """Pro models only. Expected speaker count (`>= 1`). Cannot be combined with `fishaudio_min_speakers`,
    `fishaudio_max_speakers`, or `diarize=False`.
    """

    fishaudio_min_speakers: int
    """Pro models only. Minimum expected speaker count (`>= 1`). Cannot exceed `fishaudio_max_speakers` or
    be combined with `fishaudio_num_speakers` or `diarize=False`.
    """

    fishaudio_max_speakers: int
    """Pro models only. Maximum expected speaker count (`>= 1`). Cannot be less than `fishaudio_min_speakers`
    or be combined with `fishaudio_num_speakers` or `diarize=False`.
    """

    fishaudio_text_format: Literal['written', 'spoken']
    """`transcribe-2-pro` only. Format numbers, dates, times, and amounts as digits/symbols (`'written'`,
    API default) or words (`'spoken'`).
    """

    fishaudio_verbatim: bool
    """`transcribe-2-pro` only. Keep filler words, stutters, repetitions, and false starts (API default `True`)."""


@dataclass(init=False, eq=False)
class FishAudioTranscriptionModel(TranscriptionModel):
    """Fish Audio batch speech-to-text model implementation (`POST /v1/asr`).

    Uses [`FishAudioProvider`][pydantic_ai.providers.fishaudio.FishAudioProvider] directly over `httpx2`
    (no extra SDK dependency), sending the model ID in the `model` HTTP header and audio as
    `multipart/form-data`.
    """

    _model_name: FishAudioTranscriptionModelName = field(repr=False)
    _provider: FishAudioProvider = field(repr=False)

    def __init__(
        self,
        model_name: FishAudioTranscriptionModelName,
        *,
        provider: Literal['fishaudio'] | FishAudioProvider = 'fishaudio',
        settings: TranscriptionSettings | None = None,
        profile: TranscriptionModelProfileSpec | None = None,
    ):
        """Initialize a Fish Audio transcription model.

        Args:
            model_name: Fish Audio ASR model ID (e.g. `'transcribe-2-pro'`, `'transcribe-1-pro'`).
            provider: `'fishaudio'` (default) or a [`FishAudioProvider`][pydantic_ai.providers.fishaudio.FishAudioProvider].
            settings: Default [`TranscriptionSettings`][pydantic_ai.transcription.TranscriptionSettings] for this model.
            profile: Optional [`TranscriptionModelProfile`][pydantic_ai.transcription.TranscriptionModelProfile] override.
        """
        self._model_name = model_name
        resolved = infer_provider(provider) if isinstance(provider, str) else provider
        if not isinstance(resolved, FishAudioProvider):
            raise UserError('`FishAudioTranscriptionModel` requires a `FishAudioProvider` or `provider="fishaudio"`.')
        self._provider = resolved
        super().__init__(settings=settings, profile=profile)

    def _default_profile(self) -> TranscriptionModelProfile:
        # Per https://api.fish.audio/openapi.json (`POST /v1/asr`):
        # - Missing or non-exact `model` headers silently fall back to `transcribe-1`, so match Pro IDs exactly.
        # - No URL passthrough (multipart/form-data or MessagePack binary upload only).
        # - Single `language` hint; response reports one language.
        # - Pro models (`transcribe-2-pro`, `transcribe-1-pro`) support diarization, word `segments`, and
        #   turn-level `speaker_turns`; `transcribe-1` returns word `segments` only.
        # - `keyterms` is supported on `transcribe-2-pro` only (`transcribe-1-pro` ignores it).
        is_pro = self._model_name in _PRO_MODEL_NAMES
        is_v2_pro = self._model_name == _V2_PRO_MODEL_NAME
        return {
            'supports_multiple_languages': False,
            'supports_url_passthrough': False,
            'supports_diarization': is_pro,
            'supported_timestamp_granularities': frozenset({'word', 'segment'}) if is_pro else frozenset({'word'}),
            'supports_keyterms': is_v2_pro,
        }

    @property
    def base_url(self) -> str:
        return self._provider.base_url

    @property
    def model_name(self) -> FishAudioTranscriptionModelName:
        """The transcription model name."""
        return self._model_name

    @property
    def system(self) -> str:
        """The transcription model provider."""
        return self._provider.name

    async def transcribe(
        self, audio: TranscriptionInput, *, settings: TranscriptionSettings | None = None
    ) -> TranscriptionResult:
        """Transcribe audio using Fish Audio's `POST /v1/asr` endpoint."""
        check_allow_model_requests()
        typed_settings = cast(FishAudioTranscriptionSettings, self.prepare_transcribe(audio, settings))

        profile = self.profile
        is_pro = self._model_name in _PRO_MODEL_NAMES
        is_v2_pro = self._model_name == _V2_PRO_MODEL_NAME
        supports_diarization = bool(profile.get('supports_diarization'))
        warn_unsupported_common_settings(self.model_name, typed_settings, profile)
        _validate_speaker_settings(typed_settings, supports_diarization=supports_diarization)
        form_fields = _build_form_fields(self.model_name, typed_settings, profile, is_pro=is_pro, is_v2_pro=is_v2_pro)

        extensions = _FISH_AUDIO_PRO_EXTENSIONS if is_pro else _FISH_AUDIO_LEGACY_EXTENSIONS
        error_message = (
            'Fish Audio Pro transcription supports WAV, MP3, AAC, M4A, MP4, FLAC, Ogg, Opus, WebM, Matroska, and MOV audio'
            if is_pro
            else 'Fish Audio `transcribe-1` supports WAV, MP3, AAC, M4A, MP4, FLAC, Ogg, and Opus audio'
        )
        data, media_type = await download_audio_bytes(audio)
        extension, base_media_type = resolve_audio_extension(media_type, extensions, error_message=error_message)
        multipart: list[tuple[str, tuple[None, str] | tuple[str, bytes, str]]] = [
            ('audio', (f'audio.{extension}', data, base_media_type)),
            *form_fields,
        ]

        # Fish Audio selects the ASR model solely from the exact lowercase value of the `model` HTTP header; a
        # missing or non-exact value is silently served and billed as `transcribe-1` (https://api.fish.audio/openapi.json).
        headers = merge_headers(
            {'Authorization': f'Bearer {self._provider.api_key}', 'model': self.model_name},
            typed_settings.get('extra_headers'),
        )
        params = tuple(merge_extra_query([], typed_settings.get('extra_query'))) or None
        payload, response_headers = await post_json(
            self._provider.client,
            f'{self.base_url}/v1/asr',
            model_name=self.model_name,
            response_adapter=_FISH_AUDIO_RESPONSE_ADAPTER,
            headers=headers,
            params=params,
            files=multipart,
            timeout=typed_settings.get('timeout'),
        )
        return self._map_response(payload, typed_settings, request_id=response_headers.get('x-request-id'))

    def _map_response(
        self,
        payload: _FishAudioResponse,
        settings: FishAudioTranscriptionSettings,
        *,
        request_id: str | None,
    ) -> TranscriptionResult:
        timestamps, extra_details = _map_timestamps(payload, settings)
        duration = payload.get('duration')
        if duration is not None:
            usage = RequestUsage(audio_seconds=duration) if duration > 0 else RequestUsage()
        else:
            usage = RequestUsage(unmeasured_requests=1)

        language_code = payload.get('language_code')
        language_name = payload.get('language')
        provider_details: dict[str, Any] = {}
        if duration is not None:
            provider_details['duration'] = duration
        if language_code is not None:
            provider_details['language_code'] = language_code
        if language_name is not None:
            provider_details['language'] = language_name
        provider_details.update(extra_details)

        return TranscriptionResult(
            payload['text'],
            language=normalize_language(language_code or language_name),
            timestamps=timestamps,
            usage=usage,
            model_name=self.model_name,
            provider_name=self.system,
            provider_url=self.base_url,
            provider_response_id=payload.get('request_id') or request_id,
            provider_details=provider_details or None,
        )


def _validate_speaker_settings(settings: FishAudioTranscriptionSettings, *, supports_diarization: bool) -> None:
    if not supports_diarization:
        return
    num = settings.get('fishaudio_num_speakers')
    min_s = settings.get('fishaudio_min_speakers')
    max_s = settings.get('fishaudio_max_speakers')
    for key, val in (
        ('fishaudio_num_speakers', num),
        ('fishaudio_min_speakers', min_s),
        ('fishaudio_max_speakers', max_s),
    ):
        if val is not None and (isinstance(val, bool) or val < 1):
            raise UserError(f'`{key}` must be an integer >= 1, got {val!r}.')
    if num is not None and (min_s is not None or max_s is not None):
        raise UserError(
            'Cannot combine `fishaudio_num_speakers` with `fishaudio_min_speakers` or `fishaudio_max_speakers`.'
        )
    if min_s is not None and max_s is not None and min_s > max_s:
        raise UserError(f'`fishaudio_min_speakers` ({min_s}) cannot exceed `fishaudio_max_speakers` ({max_s}).')
    if settings.get('diarize') is False and any(val is not None for val in (num, min_s, max_s)):
        raise UserError('Speaker count settings cannot be combined with `diarize=False`.')


def _build_form_fields(
    model_name: str,
    settings: FishAudioTranscriptionSettings,
    profile: TranscriptionModelProfile,
    *,
    is_pro: bool,
    is_v2_pro: bool,
) -> list[tuple[str, tuple[None, str]]]:
    fields: list[tuple[str, tuple[None, str]]] = []
    if (language := resolve_single_language(model_name, settings.get('languages'), stacklevel=5)) is not None:
        fields.append(('language', (None, language)))

    # Fish Audio defaults `ignore_timestamps` to `true` server-side (https://api.fish.audio/openapi.json),
    # so explicitly send `false` whenever supported timestamps are requested.
    if (ignore_timestamps := _resolve_ignore_timestamps(model_name, settings, profile)) is not None:
        fields.append(('ignore_timestamps', (None, ignore_timestamps)))

    if profile.get('supports_diarization') and (diarize := settings.get('diarize')) is not None:
        fields.append(('diarize', (None, 'true' if diarize else 'false')))

    _append_model_scoped_fields(
        fields,
        model_name,
        settings,
        is_pro=is_pro,
        is_v2_pro=is_v2_pro,
        supports_diarization=bool(profile.get('supports_diarization')),
    )

    if (keyterms := settings.get('keyterms')) and profile.get('supports_keyterms'):
        fields.extend(('keyterms', (None, term)) for term in keyterms)

    extra_dict = validate_extra_body(
        settings.get('extra_body'),
        forbidden={'audio', 'model'},
        forbidden_error=(
            'Cannot set `audio` or `model` via `extra_body`; pass audio via the `audio` argument '
            'and select the model via the model name (Fish Audio reads `model` from an HTTP header '
            'and ignores a `model` form field).'
        ),
    )
    if extra_dict is not None:
        fields.extend((key, (None, serialize_form_value(value))) for key, value in extra_dict.items())
    return fields


def _resolve_ignore_timestamps(
    model_name: str,
    settings: FishAudioTranscriptionSettings,
    profile: TranscriptionModelProfile,
) -> str | None:
    timestamps = settings.get('timestamps')
    if timestamps is False:
        return 'true'
    if not timestamps:
        if profile.get('supports_diarization') and settings.get('diarize') is True:
            return 'false'
        return None
    granularities = profile.get('supported_timestamp_granularities', frozenset())
    if timestamps == 'segment' and profile.get('supports_diarization') and settings.get('diarize') is False:
        warn_unsupported_setting(model_name, "timestamps='segment' (with diarize=False)", stacklevel=6)
        return None
    if timestamps is True and granularities:
        return 'false'
    return 'false' if isinstance(timestamps, str) and timestamps in granularities else None


def _append_model_scoped_fields(
    fields: list[tuple[str, tuple[None, str]]],
    model_name: str,
    settings: FishAudioTranscriptionSettings,
    *,
    is_pro: bool,
    is_v2_pro: bool,
    supports_diarization: bool,
) -> None:
    scope_enabled = {'diarization': supports_diarization, 'pro': is_pro, 'v2_pro': is_v2_pro}
    for spec in _SCOPED_FIELDS:
        if (val := settings.get(spec.key)) is None:
            continue
        if not scope_enabled[spec.scope]:
            warn_unsupported_setting(model_name, spec.key, stacklevel=6)
            continue
        fields.append((spec.wire_name, (None, ('true' if val else 'false') if spec.is_bool else str(val))))


def _map_timestamps(
    payload: _FishAudioResponse,
    settings: FishAudioTranscriptionSettings,
) -> tuple[list[SpeechTimestamp], dict[str, Any]]:
    timestamps_setting = settings.get('timestamps')
    speaker_turns = payload.get('speaker_turns') or []
    segments = payload.get('segments') or []
    extra: dict[str, Any] = {'speaker_turns': speaker_turns} if speaker_turns else {}
    extra_with_segments = {**extra, 'segments': segments} if segments else extra

    diarize = settings.get('diarize')
    use_turns = bool(speaker_turns) and (
        (timestamps_setting == 'segment' and diarize is not False)
        or (timestamps_setting in (True, None) and diarize is True)
    )
    if not use_turns and (not timestamps_setting or timestamps_setting == 'segment'):
        return [], extra_with_segments
    if use_turns:
        return [
            build_timestamp(t['text'], t['start'], t['end'], granularity='segment', speaker_id=t['speaker'])
            for t in speaker_turns
        ], extra_with_segments
    # Fish Audio word `segments` carry no speaker label (https://api.fish.audio/openapi.json).
    return [build_timestamp(s['text'], s['start'], s['end'], granularity='word') for s in segments], extra
