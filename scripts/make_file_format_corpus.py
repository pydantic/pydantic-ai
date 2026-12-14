#!/usr/bin/env python
"""Write `tests/assets/formats/`: one small, valid file per media type, for the file input support probe (#12052).

Each file carries something a model that reads it can name, so a recording shows the file was read and not only
accepted: the images are `kiwi.jpg` scaled down, the audio is `marcelo.mp3` (a voice saying a name), the videos are
`small_video.mp4` scaled down, and the documents contain the word `pineapple`.

Needs `ffmpeg` on `PATH`. HEIC is written with `pillow-heif`, which isn't a project dependency, so run this with it:

    uv run --with pillow --with pillow-heif python scripts/make_file_format_corpus.py

The output is checked in, so this only needs to run again to change the corpus.
"""

from __future__ import annotations

import io
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path

ASSETS = Path(__file__).parents[1] / 'tests/assets'
OUTPUT = ASSETS / 'formats'
WORD = 'pineapple'

# Output name -> ffmpeg arguments after the input. Every recording embeds its file, so they're kept small: a 96 px
# image, a 4.5 s 8 kHz mono clip and a 1.3 s 160x90 video.
_IMAGE_SCALE = ['-vf', 'scale=96:-2', '-frames:v', '1']
IMAGES: dict[str, list[str]] = {
    'image.png': [*_IMAGE_SCALE],
    'image.jpg': [*_IMAGE_SCALE, '-q:v', '5'],
    'image.gif': [*_IMAGE_SCALE],
    'image.webp': [*_IMAGE_SCALE, '-c:v', 'libwebp'],
    'image.avif': [*_IMAGE_SCALE, '-c:v', 'libaom-av1', '-still-picture', '1', '-pix_fmt', 'yuv420p'],
    'image.bmp': [*_IMAGE_SCALE],
    'image.tiff': [*_IMAGE_SCALE],
}
_AUDIO = ['-ac', '1', '-ar', '8000']
AUDIO: dict[str, list[str]] = {
    'audio.wav': [*_AUDIO, '-c:a', 'pcm_s16le'],
    'audio.mp3': [*_AUDIO, '-c:a', 'libmp3lame', '-b:a', '32k'],
    'audio.flac': [*_AUDIO, '-c:a', 'flac'],
    'audio.ogg': [*_AUDIO, '-c:a', 'libvorbis', '-q:a', '0'],
    'audio.opus': [*_AUDIO, '-c:a', 'libopus', '-b:a', '16k'],
    'audio.aac': [*_AUDIO, '-c:a', 'aac', '-b:a', '32k', '-f', 'adts'],
    'audio.m4a': [*_AUDIO, '-c:a', 'aac', '-b:a', '32k'],
    'audio.aiff': [*_AUDIO, '-c:a', 'pcm_s16be'],
}
_VIDEO = ['-vf', 'scale=160:90', '-an']
VIDEOS: dict[str, list[str]] = {
    'video.mp4': [*_VIDEO, '-c:v', 'libx264', '-crf', '32', '-pix_fmt', 'yuv420p'],
    'video.mov': [*_VIDEO, '-c:v', 'libx264', '-crf', '32', '-pix_fmt', 'yuv420p'],
    'video.webm': [*_VIDEO, '-c:v', 'libvpx-vp9', '-crf', '45', '-b:v', '0'],
    'video.mkv': [*_VIDEO, '-c:v', 'libx264', '-crf', '32', '-pix_fmt', 'yuv420p'],
    'video.flv': [*_VIDEO, '-c:v', 'flv', '-q:v', '10'],
    'video.mpeg': [*_VIDEO, '-c:v', 'mpeg1video', '-q:v', '10', '-f', 'mpeg'],
    'video.wmv': [*_VIDEO, '-c:v', 'wmv2', '-q:v', '10', '-f', 'asf'],
    'video.3gp': ['-vf', 'scale=176:144', '-an', '-c:v', 'h263', '-q:v', '10'],
}


def _ffmpeg(source: Path, target: Path, args: list[str]) -> None:
    subprocess.run(
        ['ffmpeg', '-hide_banner', '-loglevel', 'error', '-y', '-i', str(source), *args, str(target)], check=True
    )


def _heic(source: Path, target: Path) -> None:
    from PIL import Image
    from pillow_heif import register_heif_opener  # pyright: ignore[reportMissingImports]

    register_heif_opener()
    with Image.open(source) as image:
        image.thumbnail((96, 96))
        image.save(target, format='HEIF', quality=50)


def _ooxml(parts: dict[str, str]) -> bytes:
    """A zip of the given parts, which is all an Office Open XML file is."""
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, 'w', zipfile.ZIP_DEFLATED) as archive:
        for name, xml in parts.items():
            # A fixed timestamp keeps the output the same from run to run.
            archive.writestr(zipfile.ZipInfo(name, date_time=(2026, 1, 1, 0, 0, 0)), xml)
    return buffer.getvalue()


_XML = '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>\n'
_PKG_RELS = 'http://schemas.openxmlformats.org/officeDocument/2006/relationships'
_CT = 'http://schemas.openxmlformats.org/package/2006/content-types'
_RELS = 'http://schemas.openxmlformats.org/package/2006/relationships'


def _docx() -> bytes:
    return _ooxml(
        {
            '[Content_Types].xml': f'{_XML}<Types xmlns="{_CT}">'
            '<Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>'
            '<Default Extension="xml" ContentType="application/xml"/>'
            '<Override PartName="/word/document.xml" '
            'ContentType="application/vnd.openxmlformats-officedocument.wordprocessingml.document.main+xml"/>'
            '</Types>',
            '_rels/.rels': f'{_XML}<Relationships xmlns="{_RELS}">'
            f'<Relationship Id="rId1" Type="{_PKG_RELS}/officeDocument" Target="word/document.xml"/>'
            '</Relationships>',
            'word/document.xml': f'{_XML}<w:document '
            'xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">'
            f'<w:body><w:p><w:r><w:t>The secret word is {WORD}.</w:t></w:r></w:p></w:body></w:document>',
        }
    )


def _xlsx() -> bytes:
    main = 'http://schemas.openxmlformats.org/spreadsheetml/2006/main'
    return _ooxml(
        {
            '[Content_Types].xml': f'{_XML}<Types xmlns="{_CT}">'
            '<Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>'
            '<Default Extension="xml" ContentType="application/xml"/>'
            '<Override PartName="/xl/workbook.xml" '
            'ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet.main+xml"/>'
            '<Override PartName="/xl/worksheets/sheet1.xml" '
            'ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.worksheet+xml"/>'
            '</Types>',
            '_rels/.rels': f'{_XML}<Relationships xmlns="{_RELS}">'
            f'<Relationship Id="rId1" Type="{_PKG_RELS}/officeDocument" Target="xl/workbook.xml"/>'
            '</Relationships>',
            'xl/workbook.xml': f'{_XML}<workbook xmlns="{main}" xmlns:r="{_PKG_RELS}">'
            '<sheets><sheet name="Sheet1" sheetId="1" r:id="rId1"/></sheets></workbook>',
            'xl/_rels/workbook.xml.rels': f'{_XML}<Relationships xmlns="{_RELS}">'
            f'<Relationship Id="rId1" Type="{_PKG_RELS}/worksheet" Target="worksheets/sheet1.xml"/>'
            '</Relationships>',
            'xl/worksheets/sheet1.xml': f'{_XML}<worksheet xmlns="{main}"><sheetData>'
            '<row r="1"><c r="A1" t="inlineStr"><is><t>Secret word</t></is></c>'
            f'<c r="B1" t="inlineStr"><is><t>{WORD}</t></is></c></row>'
            '</sheetData></worksheet>',
        }
    )


DOCUMENTS: dict[str, bytes] = {
    'document.txt': f'The secret word is {WORD}.\n'.encode(),
    'document.md': f'# Note\n\nThe secret word is **{WORD}**.\n'.encode(),
    'document.csv': f'key,value\nsecret word,{WORD}\n'.encode(),
    'document.html': f'<!doctype html><html><body><p>The secret word is {WORD}.</p></body></html>\n'.encode(),
}


def main() -> int:
    """Write every corpus file and print the sizes."""
    if shutil.which('ffmpeg') is None:
        print('ffmpeg is not on PATH', file=sys.stderr)
        return 1
    OUTPUT.mkdir(exist_ok=True)
    for name, args in IMAGES.items():
        _ffmpeg(ASSETS / 'kiwi.jpg', OUTPUT / name, args)
    _heic(ASSETS / 'kiwi.jpg', OUTPUT / 'image.heic')
    for name, args in AUDIO.items():
        _ffmpeg(ASSETS / 'marcelo.mp3', OUTPUT / name, args)
    for name, args in VIDEOS.items():
        _ffmpeg(ASSETS / 'small_video.mp4', OUTPUT / name, args)
    for name, data in DOCUMENTS.items():
        (OUTPUT / name).write_bytes(data)
    (OUTPUT / 'document.docx').write_bytes(_docx())
    (OUTPUT / 'document.xlsx').write_bytes(_xlsx())
    shutil.copyfile(ASSETS / 'dummy.pdf', OUTPUT / 'document.pdf')
    shutil.copyfile(ASSETS / 'dummy.pptx', OUTPUT / 'document.pptx')
    for path in sorted(OUTPUT.iterdir()):
        print(f'{path.stat().st_size:>8}  {path.name}')
    return 0


if __name__ == '__main__':
    sys.exit(main())
