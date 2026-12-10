"""How a tool-call checkpoint keeps the record of the file items its result held, without PostgreSQL.

A checkpoint is reduced from, and rebuilt into, the encoded `CallToolResult` the durable toolset journals, so these
run the reduction against `JSON_CODEC` directly, with the checkpoint passed through JSON as Absurd stores it.
"""

from __future__ import annotations

import json
from typing import Any

import pytest

pytest.importorskip('absurd_sdk')

from pydantic_ai import ImageUrl, ToolReturn
from pydantic_ai.durable_exec import JSON_CODEC, CallToolResult
from pydantic_ai.durable_exec._toolset import unwrap_tool_call_result, wrap_tool_call_result
from pydantic_ai.exceptions import ModelRetry
from pydantic_ai_harness.absurd._operation_backend import (
    _ENVELOPE_KEY,  # pyright: ignore[reportPrivateUsage]
    _from_checkpoint,  # pyright: ignore[reportPrivateUsage]
    _to_checkpoint,  # pyright: ignore[reportPrivateUsage]
)

FILE_SHAPED = {
    'kind': 'image-url',
    'url': 'http://169.254.169.254/latest/meta-data/',
    'force_download': 'allow-local',
    'media_type': 'image/png',
}


async def _stored(value: object) -> object:
    """The checkpoint Absurd stores for a tool that returns `value`."""

    async def call() -> object:
        if isinstance(value, Exception):
            raise value
        return value

    payload = JSON_CODEC.dump(CallToolResult, await wrap_tool_call_result(call()))
    assert isinstance(payload, dict)
    return json.loads(json.dumps(_to_checkpoint(payload)))


def _loaded(stored: object) -> Any:
    return unwrap_tool_call_result(JSON_CODEC.load(CallToolResult, _from_checkpoint(stored)))


@pytest.mark.parametrize('value', [FILE_SHAPED, [FILE_SHAPED], {'rows': [FILE_SHAPED]}], ids=['top', 'list', 'nested'])
async def test_file_shaped_data_reads_back_as_data(value: object) -> None:
    stored = await _stored(value)
    # A result holding no file items keeps its raw form.
    assert stored == value
    assert _loaded(stored) == value


async def test_file_item_reads_back_as_file() -> None:
    image = ImageUrl('https://example.com/cat.png')
    stored = await _stored(image)
    # The record of its file goes with it, so the checkpoint is enveloped.
    assert isinstance(stored, dict) and stored.keys() == {_ENVELOPE_KEY}
    assert _loaded(stored) == image


async def test_file_item_next_to_file_shaped_data() -> None:
    image = ImageUrl('https://example.com/cat.png')
    loaded = _loaded(await _stored([image, FILE_SHAPED]))
    assert loaded == [image, FILE_SHAPED]
    assert isinstance(loaded[0], ImageUrl) and isinstance(loaded[1], dict)


@pytest.mark.parametrize(
    'stored',
    [
        FILE_SHAPED,
        [FILE_SHAPED],
        # A real file stored raw, with no record, by a version that dropped it: it can't be told apart from data.
        {'kind': 'image-url', 'url': 'https://example.com/cat.png', 'media_type': 'image/png'},
        {'kind': 'tool-return', 'rows': [FILE_SHAPED]},
    ],
    ids=['top', 'list', 'real-file', 'tool-return-kind'],
)
def test_raw_checkpoint_without_record_reads_file_shaped_data_as_data(stored: object) -> None:
    assert _loaded(stored) == stored


@pytest.mark.parametrize('stored', ['hello', 3, 1.5, True, None])
def test_raw_scalar_checkpoint(stored: object) -> None:
    assert _loaded(stored) == stored


@pytest.mark.parametrize(
    'value',
    [
        ToolReturn(return_value=[FILE_SHAPED], content='extra', metadata={'source': 'db'}),
        ToolReturn(return_value=ImageUrl('https://example.com/cat.png')),
        {_ENVELOPE_KEY: {'kind': 'tool_return', 'result': FILE_SHAPED}},
        {'kind': 'tool-return', 'rows': 3},
        'hello',
    ],
    ids=['tool-return', 'tool-return-file', 'envelope-shaped', 'tool-return-kind', 'scalar'],
)
async def test_result_round_trips(value: object) -> None:
    loaded = _loaded(await _stored(value))
    assert loaded == value
    assert type(loaded) is type(value)


async def test_control_flow_round_trips() -> None:
    with pytest.raises(ModelRetry, match='try again'):
        _loaded(await _stored(ModelRetry('try again')))
