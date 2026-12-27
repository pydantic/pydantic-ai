from __future__ import annotations

import re

from ..exceptions import UserError


def image_media_type_from_bytes(data: bytes) -> str | None:
    """Return the image media type sniffed from magic bytes, or `None` if unrecognized.

    Image providers echo the requested `output_format` even when the bytes they return use a
    different one (gpt-image-2 has been observed returning PNG while echoing the requested webp:
    https://github.com/openai/openai-node/issues/1850). Sniffing the decoded bytes lets adapters
    report the media type the caller actually received instead of the provider's claim.

    A match overrides the type a server gave for a downloaded `ImageUrl`, so a signature that ordinary text can
    start with, like BMP's `BM`, is checked against the header fields that follow it too.

    Harness's `FileSystem` has its own signatures in `sniff_media_type`
    (`pydantic_ai_harness/file_system/_content.py`) for PNG, JPEG, WebP, GIF and PDF. Change the image ones together.
    """
    if data.startswith(b'\x89PNG'):
        return 'image/png'
    if data.startswith(b'\xff\xd8\xff'):
        return 'image/jpeg'
    if data[:4] == b'RIFF' and data[8:12] == b'WEBP':
        return 'image/webp'
    if data.startswith((b'GIF87a', b'GIF89a')):
        return 'image/gif'
    # Two reserved zero fields, then the size of one of the known DIB headers.
    if data.startswith(b'BM') and data[6:10] == bytes(4) and data[14:18] in _BMP_DIB_HEADER_SIZES:
        return 'image/bmp'
    # Classic TIFF and BigTIFF, in either byte order.
    if data.startswith((b'II*\x00', b'MM\x00*', b'II+\x00\x08\x00\x00\x00', b'MM\x00+\x00\x08\x00\x00')):
        return 'image/tiff'
    return _iso_image_media_type(data)


_BMP_DIB_HEADER_SIZES = frozenset(size.to_bytes(4, 'little') for size in (12, 16, 40, 52, 56, 64, 108, 124))


def _iso_image_media_type(data: bytes) -> str | None:
    """The type of a HEIF-family image, from the brands in the `ftyp` box it starts with."""
    size = int.from_bytes(data[:4], 'big')
    # A real `ftyp` box is a few brands long; text that happens to hold `ftyp` gives a huge size.
    if data[4:8] != b'ftyp' or not 16 <= size <= 1024 or size % 4:
        return None
    # The major brand, then the compatible brands after the minor version.
    brands = {data[8:12], *(data[i : i + 4] for i in range(16, size, 4))}
    if brands & {b'avif', b'avis'}:
        return 'image/avif'
    if brands & {b'heic', b'heix', b'hevc', b'hevx', b'heim', b'heis', b'hevm', b'hevs'}:
        return 'image/heic'
    if brands & {b'mif1', b'msf1'}:
        return 'image/heif'
    return None


# The labels under which bytes `image_media_type_from_bytes` doesn't recognize are refused.
_SNIFFABLE_LABELS = frozenset(
    {
        'image/png',
        'image/x-png',
        'image/apng',
        'image/jpeg',
        'image/jpg',
        'image/pjpeg',
        'image/webp',
        'image/gif',
        'image/bmp',
        'image/x-bmp',
        'image/x-ms-bmp',
        'image/tiff',
        'image/heic',
        'image/heic-sequence',
        'image/heif',
        'image/heif-sequence',
        'image/avif',
    }
)

# The first element is `svg`, after any XML declaration, SVG doctype and comments. The groups are atomic, so a
# file of many comments can't make the match backtrack. It reads the bytes decoded as Latin-1, one character each.
# `re.ASCII` keeps a byte such as 0xA0, a non-breaking space in Latin-1, from counting as whitespace or a name.
_SVG_START = re.compile(
    r'(?:\xef\xbb\xbf)?'
    r'(?>\s|<\?.*?\?>|<!--.*?-->|<!(?i:DOCTYPE)\s+(?:[\w.-]+:)?svg(?>[^>\[]|\[[^\]]*\])*+>)*+'
    r'<(?:[\w.-]+:)?svg[\s/>]',
    re.DOTALL | re.ASCII,
)


def _is_pass_through_image(data: bytes) -> bool:
    """Whether `data` is an ICO, JPEG 2000 or SVG image, which Gemini reads even when labelled as another image type."""
    return (
        data.startswith((b'\x00\x00\x01\x00', b'\x00\x00\x00\x0cjP  \r\n\x87\n', b'\xff\x4f\xff\x51'))
        or _SVG_START.match(data[:1024].decode('latin-1')) is not None
    )


def verified_image_media_type(data: bytes, label: str, *, identifier: str, server_type: str | None) -> str:
    """The media type to send the downloaded `data` of an `ImageUrl` as, instead of `label`.

    Raises a `UserError` if `label` names a type we recognize and the bytes are not an image. It names the file by
    `identifier`.
    """
    if media_type := image_media_type_from_bytes(data):
        return media_type
    if label.lower() in _SNIFFABLE_LABELS and not _is_pass_through_image(data):
        given = f'media type {server_type!r}' if server_type else 'no media type'
        raise UserError(
            f'`ImageUrl` with identifier {identifier!r} returned content that is not an image; the server gave {given}.'
        )
    return label


def output_format_from_media_type(media_type: str) -> str | None:
    """Derive [`GeneratedImage.output_format`][pydantic_ai.images.GeneratedImage] from a media type.

    No provider reports a trustworthy per-image format — Google and xAI report none at all, and
    OpenAI echoes the requested one (openai-node#1850) — so every adapter derives it from the media
    type it settled on for the returned bytes.
    """
    if media_type.startswith('image/'):
        return media_type.removeprefix('image/')
    return None
