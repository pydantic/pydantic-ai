"""Tests for ACP content-block to Pydantic AI user-content translation."""

from __future__ import annotations

import base64

import pytest
from acp import schema
from acp.experimental.v2 import schema as v2_schema

from pydantic_ai.messages import BinaryContent, ImageUrl
from pydantic_ai_harness.experimental.acp._content import prompt_blocks_to_user_content
from pydantic_ai_harness.experimental.acp._v2_content import v1_presentation_to_v2_content


def test_text_block_becomes_string() -> None:
    content = prompt_blocks_to_user_content([schema.TextContentBlock(type='text', text='hello')])
    assert content == ['hello']


def test_image_with_data_becomes_binary_content() -> None:
    raw = b'\x89PNG\r\n'
    block = schema.ImageContentBlock(type='image', data=base64.b64encode(raw).decode(), mime_type='image/png')
    [item] = prompt_blocks_to_user_content([block])
    assert isinstance(item, BinaryContent)
    assert item.data == raw
    assert item.media_type == 'image/png'


def test_image_with_uri_becomes_image_url() -> None:
    block = schema.ImageContentBlock(type='image', data='', mime_type='image/png', uri='https://example.com/a.png')
    [item] = prompt_blocks_to_user_content([block])
    assert isinstance(item, ImageUrl)
    assert item.url == 'https://example.com/a.png'


def test_image_with_both_data_and_uri_prefers_inline_data() -> None:
    # `data` is required and authoritative; `uri` is only a source reference. A block carrying both
    # must keep the inline bytes rather than be replaced by a link the model may be unable to fetch.
    raw = b'\x89PNG\r\n'
    block = schema.ImageContentBlock(
        type='image', data=base64.b64encode(raw).decode(), mime_type='image/png', uri='https://example.com/a.png'
    )
    [item] = prompt_blocks_to_user_content([block])
    assert isinstance(item, BinaryContent)
    assert item.data == raw


def test_audio_block_becomes_binary_content() -> None:
    block = schema.AudioContentBlock(type='audio', data=base64.b64encode(b'snd').decode(), mime_type='audio/wav')
    [item] = prompt_blocks_to_user_content([block])
    assert isinstance(item, BinaryContent)
    assert item.data == b'snd'
    assert item.media_type == 'audio/wav'


def test_embedded_text_resource_becomes_string() -> None:
    block = schema.EmbeddedResourceContentBlock(
        type='resource', resource=schema.TextResourceContents(uri='file:///a.txt', text='from file')
    )
    assert prompt_blocks_to_user_content([block]) == ['from file']


def test_embedded_blob_resource_becomes_binary_content() -> None:
    block = schema.EmbeddedResourceContentBlock(
        type='resource',
        resource=schema.BlobResourceContents(
            uri='file:///a.bin', blob=base64.b64encode(b'xx').decode(), mime_type='application/x-thing'
        ),
    )
    [item] = prompt_blocks_to_user_content([block])
    assert isinstance(item, BinaryContent)
    assert item.data == b'xx'
    assert item.media_type == 'application/x-thing'


def test_embedded_blob_resource_without_mime_type_uses_octet_stream() -> None:
    block = schema.EmbeddedResourceContentBlock(
        type='resource',
        resource=schema.BlobResourceContents(uri='file:///a.bin', blob=base64.b64encode(b'xx').decode()),
    )
    [item] = prompt_blocks_to_user_content([block])
    assert isinstance(item, BinaryContent)
    # Falls back to the standard "unknown binary" type rather than an invalid empty string.
    assert item.media_type == 'application/octet-stream'


def test_resource_link_labels_uri_with_name() -> None:
    block = schema.ResourceContentBlock(type='resource_link', name='a', uri='file:///a.txt')
    assert prompt_blocks_to_user_content([block]) == ['a (file:///a.txt)']


def test_resource_link_prefers_title_over_name() -> None:
    block = schema.ResourceContentBlock(type='resource_link', name='a.txt', uri='file:///a.txt', title='My File')
    assert prompt_blocks_to_user_content([block]) == ['My File (file:///a.txt)']


def test_resource_link_without_label_falls_back_to_uri() -> None:
    block = schema.ResourceContentBlock(type='resource_link', name='', uri='file:///a.txt')
    assert prompt_blocks_to_user_content([block]) == ['file:///a.txt']


def test_mixed_blocks_preserve_order() -> None:
    blocks = [
        schema.TextContentBlock(type='text', text='look at'),
        schema.ImageContentBlock(type='image', data='', mime_type='image/png', uri='https://example.com/a.png'),
    ]
    content = prompt_blocks_to_user_content(blocks)
    assert content[0] == 'look at'
    assert isinstance(content[1], ImageUrl)


@pytest.mark.parametrize(
    'path, header',
    [
        pytest.param('/home/me/proj/src/a.py', 'diff --git a/src/a.py b/src/a.py\n', id='inside-cwd'),
        pytest.param('src/a.py', 'diff --git a/src/a.py b/src/a.py\n', id='relative'),
        pytest.param('/srv/data/config.yaml', None, id='outside-cwd'),
        pytest.param('C:\\data\\config.yaml', None, id='windows-drive'),
    ],
)
def test_v2_diff_patch_names_paths_relative_to_cwd_only(path: str, header: str | None) -> None:
    """A git patch is labelled relative to the session `cwd`; an edit outside it keeps its real path and no patch.

    Not a VCR test: this checks local diff-patch formatting and sends no model request.
    """
    [diff] = v1_presentation_to_v2_content(
        [schema.FileEditToolCallContent(type='diff', path=path, old_text='a\n', new_text='b\n')], '/home/me/proj'
    )
    assert isinstance(diff, v2_schema.DiffToolCallContent)
    assert diff.changes == [v2_schema.ModifyDiffChange(path=path, file_type='text')]
    if header is None:
        assert diff.patch is None
    else:
        assert diff.patch is not None and diff.patch.text.startswith(header)
