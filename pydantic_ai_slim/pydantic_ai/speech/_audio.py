"""Audio format, WAV RIFF header repair, and MIME helpers for speech synthesis."""

from __future__ import annotations

import io
import re
import struct
import wave

from .settings import SpeechOutputFormat

__all__ = (
    'finalize_audio_metadata',
    'output_format_media_type',
    'parse_pcm_sample_rate',
    'pcm_duration_seconds',
    'pcm_to_wav',
    'placeholder_wav_header',
    'repair_wav_header',
    'wav_metadata',
)

_FORMAT_MEDIA_TYPES: dict[SpeechOutputFormat, str] = {
    'mp3': 'audio/mpeg',
    'wav': 'audio/wav',
    'pcm': 'audio/pcm',
    'opus': 'audio/opus',
    'flac': 'audio/flac',
    'aac': 'audio/aac',
}

_RATE_PARAM_RE = re.compile(r'(?:^|;)\s*rate\s*=\s*(\d+)', re.IGNORECASE)


def output_format_media_type(output_format: SpeechOutputFormat) -> str:
    """Return the canonical MIME media type for a normalized `SpeechOutputFormat`."""
    return _FORMAT_MEDIA_TYPES[output_format]


def parse_pcm_sample_rate(media_type: str) -> int | None:
    """Extract a `rate=<hz>` parameter from a parameterized MIME type such as `'audio/L16;codec=pcm;rate=24000'`."""
    match = _RATE_PARAM_RE.search(media_type)
    return int(match.group(1)) if match else None


def pcm_duration_seconds(byte_length: int, sample_rate: int, *, channels: int = 1, sample_width: int = 2) -> float:
    """Compute exact playback duration in seconds for raw interleaved PCM bytes."""
    bytes_per_second = sample_rate * channels * sample_width
    if bytes_per_second <= 0:
        return 0.0
    return byte_length / bytes_per_second


def _find_wav_chunks(data: bytes) -> tuple[int | None, int | None, int | None, int | None]:
    """Locate `fmt ` and `data` chunk metadata in a RIFF/WAVE buffer.

    Returns `(sample_rate, byte_rate, data_size_offset, data_payload_offset)`.
    """
    if len(data) < 12 or data[:4] != b'RIFF' or data[8:12] != b'WAVE':
        return None, None, None, None

    sample_rate: int | None = None
    byte_rate: int | None = None
    data_size_offset: int | None = None
    data_payload_offset: int | None = None

    offset = 12
    length = len(data)
    while offset + 8 <= length:
        chunk_id = data[offset : offset + 4]
        chunk_size = struct.unpack_from('<I', data, offset + 4)[0]
        payload_start = offset + 8
        if chunk_id == b'fmt ' and chunk_size >= 16 and payload_start + 16 <= length:
            sample_rate = struct.unpack_from('<I', data, payload_start + 4)[0]
            byte_rate = struct.unpack_from('<I', data, payload_start + 8)[0]
        elif chunk_id == b'data':
            data_size_offset = offset + 4
            data_payload_offset = payload_start
            break
        # RIFF chunks are word-aligned (padded to an even length); unsigned chunk_size may be 0 (e.g. empty JUNK).
        step = chunk_size + (chunk_size & 1)
        if payload_start + step > length:
            break
        offset = payload_start + step

    return sample_rate, byte_rate, data_size_offset, data_payload_offset


def repair_wav_header(data: bytes) -> bytes:
    """Repair placeholder or oversized RIFF and `data` chunk sizes in a WAV buffer.

    Streaming WAV endpoints (including OpenAI `tts-1` / `gpt-4o-mini-tts` and Fish Audio) emit
    placeholder chunk lengths such as `0xFFFFFFFF` because final byte length is unknown when headers
    are sent. `wave.open()` and browser decoders reject or misreport duration on those buffers unless
    both 32-bit little-endian size fields are patched to match the actual buffer length.
    """
    if len(data) < 12 or data[:4] != b'RIFF' or data[8:12] != b'WAVE':
        return data

    _, _, data_size_offset, data_payload_offset = _find_wav_chunks(data)
    if data_size_offset is None or data_payload_offset is None:
        return data

    declared_riff_size = struct.unpack_from('<I', data, 4)[0]
    actual_riff_size = len(data) - 8
    declared_data_size = struct.unpack_from('<I', data, data_size_offset)[0]
    actual_data_size = len(data) - data_payload_offset

    if declared_riff_size <= actual_riff_size and declared_data_size <= actual_data_size:
        return data

    patched = bytearray(data)
    if declared_riff_size > actual_riff_size:
        struct.pack_into('<I', patched, 4, actual_riff_size)
    if declared_data_size > actual_data_size:
        struct.pack_into('<I', patched, data_size_offset, actual_data_size)
    return bytes(patched)


def pcm_to_wav(data: bytes, sample_rate: int) -> bytes:
    """Wrap mono 16-bit PCM bytes in a WAV container at `sample_rate`."""
    buffer = io.BytesIO()
    with wave.open(buffer, 'wb') as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(sample_rate)
        wav.writeframes(data)
    return buffer.getvalue()


def placeholder_wav_header(sample_rate: int) -> bytes:
    """Return a 44-byte mono 16-bit PCM WAV header with `0xFFFFFFFF` placeholder RIFF and `data` lengths."""
    header = bytearray(pcm_to_wav(b'', sample_rate))
    struct.pack_into('<I', header, 4, 0xFFFFFFFF)
    struct.pack_into('<I', header, 40, 0xFFFFFFFF)
    return bytes(header)


def finalize_audio_metadata(
    data: bytes,
    output_format: SpeechOutputFormat | str,
    sample_rate: int | None,
) -> tuple[bytes, int | None, float | None]:
    """Repair placeholder WAV headers when needed and return `(data, sample_rate, duration_seconds)`."""
    if output_format == 'wav':
        repaired = repair_wav_header(data)
        wav_rate, wav_duration = wav_metadata(repaired)
        return repaired, wav_rate or sample_rate, wav_duration
    if output_format == 'pcm' and sample_rate is not None:
        return data, sample_rate, pcm_duration_seconds(len(data), sample_rate)
    return data, sample_rate, None


def wav_metadata(data: bytes) -> tuple[int | None, float | None]:
    """Extract `(sample_rate, duration_seconds)` from a WAV buffer, tolerating placeholder chunk sizes."""
    sample_rate, byte_rate, data_size_offset, data_payload_offset = _find_wav_chunks(data)
    if sample_rate is None or data_size_offset is None or data_payload_offset is None:
        return sample_rate, None
    declared_data_size = struct.unpack_from('<I', data, data_size_offset)[0]
    actual_data_size = len(data) - data_payload_offset
    effective_data_size = min(declared_data_size, actual_data_size)
    duration = effective_data_size / byte_rate if byte_rate else None
    return sample_rate, duration
