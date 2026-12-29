"""Stdlib-only mono 16-bit PCM/WAV conversion helpers shared by `realtime` and `speech`."""

from __future__ import annotations

import io
import wave

from .exceptions import UserError

__all__ = ('pcm_from_wav', 'pcm_to_wav')


def pcm_to_wav(data: bytes, sample_rate: int) -> bytes:
    """Wrap mono 16-bit PCM bytes in a WAV container at `sample_rate`."""
    buffer = io.BytesIO()
    with wave.open(buffer, 'wb') as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(sample_rate)
        wav.writeframes(data)
    return buffer.getvalue()


def pcm_from_wav(data: bytes, *, sample_rate: int, error_prefix: str) -> bytes:
    """Extract mono PCM16 bytes from WAV data recorded at `sample_rate`.

    `error_prefix` opens each error and says what the caller was doing with the audio.
    """
    try:
        with wave.open(io.BytesIO(data), 'rb') as wav:
            source_rate = wav.getframerate()
            channels = wav.getnchannels()
            sample_width = wav.getsampwidth()
            compression = wav.getcomptype()
            if source_rate != sample_rate:
                raise UserError(
                    f'{error_prefix}: it was recorded at {source_rate} Hz, but the session expects {sample_rate} Hz. '
                    'Resample it first.'
                )
            if channels != 1 or sample_width != 2 or compression != 'NONE':
                raise UserError(
                    f'{error_prefix}: expected mono 16-bit PCM WAV, '
                    f'got {channels} channel(s), {sample_width * 8}-bit samples, compression {compression!r}.'
                )
            frame_count = wav.getnframes()
            pcm = wav.readframes(frame_count)
            if len(pcm) != frame_count * channels * sample_width:
                raise wave.Error('truncated audio data')
    except (EOFError, wave.Error) as e:
        raise UserError(f'{error_prefix}: it is not valid WAV audio.') from e
    return pcm
