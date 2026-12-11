"""A value a tool returns comes back as the same data from every place a tool result is stored.

Only a file item the tool returned, the output itself or an item of a list it is, is stored as a file: in the
result's typed `files`, apart from the output. Whatever shape a value in the output has, it never comes back as
a file. These tests hold that for message history, deferred tool results and the durable tool-call result codec.
"""

from __future__ import annotations

import json
from typing import Any, Literal

import pytest
from hypothesis import HealthCheck, given, settings, strategies as st
from pydantic import JsonValue, TypeAdapter
from pydantic_core import to_json

from pydantic_ai import Agent
from pydantic_ai.capabilities import HandleDeferredToolCalls
from pydantic_ai.durable_exec import JSON_CODEC
from pydantic_ai.durable_exec._toolset import (
    CallToolResult,
    unwrap_tool_call_result,
    wrap_tool_call_result,
)
from pydantic_ai.exceptions import CallDeferred
from pydantic_ai.external_events import resolve_external_event
from pydantic_ai.messages import (
    DocumentUrl,
    ImageUrl,
    ModelMessage,
    ModelMessagesTypeAdapter,
    ModelRequest,
    ModelResponse,
    TextPart,
    ToolCallPart,
    ToolReturn,
    ToolReturnPart,
    UploadedFile,
    UserPromptPart,
    is_multi_modal_content,
)
from pydantic_ai.models.function import AgentInfo, FunctionModel
from pydantic_ai.tools import DeferredToolRequests, DeferredToolResults

from .conftest import message_part

_FILE_SHAPES: dict[str, dict[str, JsonValue]] = {
    'binary': {'kind': 'binary', 'data': 'aGVsbG8=', 'media_type': 'text/plain', 'identifier': 'note'},
    'image-url': {'kind': 'image-url', 'url': 'https://example.com/a.png', 'media_type': 'image/png'},
    'document-url': {
        'kind': 'document-url',
        'url': 'http://10.0.0.5/admin',
        'media_type': 'text/plain',
        'force_download': 'allow-local',
    },
    'uploaded-file': {'kind': 'uploaded-file', 'file_id': 'file-1', 'provider_name': 'openai'},
}
"""Data a tool can return that spells out one of the file kinds."""

_RESULTS_ADAPTER = TypeAdapter(DeferredToolResults)

_json_values = st.recursive(
    st.none()
    | st.booleans()
    | st.integers(min_value=-(2**53), max_value=2**53)
    | st.floats(allow_nan=False, allow_infinity=False)
    | st.text(max_size=8)
    | st.sampled_from(list(_FILE_SHAPES.values())),
    lambda children: st.lists(children, max_size=4) | st.dictionaries(st.text(max_size=8), children, max_size=4),
    max_leaves=12,
)

_PROPERTY_SETTINGS = settings(
    max_examples=50, derandomize=True, database=None, deadline=None, suppress_health_check=[HealthCheck.too_slow]
)


def _history_round_trip(output: Any, mode: Literal['json', 'python']) -> tuple[Any, dict[str, Any]]:
    """`output` as a tool return's content loaded back from stored history, and the stored part."""
    messages: list[ModelMessage] = [
        ModelRequest(parts=[ToolReturnPart(tool_name='t', content=output, tool_call_id='c')])
    ]
    stored = json.loads(ModelMessagesTypeAdapter.dump_json(messages))
    if mode == 'json':
        loaded = ModelMessagesTypeAdapter.validate_json(json.dumps(stored))
    else:
        loaded = ModelMessagesTypeAdapter.validate_python(ModelMessagesTypeAdapter.dump_python(messages, mode='json'))
    return message_part(loaded, ToolReturnPart).content, stored[0]['parts'][0]


async def _returning(value: Any) -> Any:
    return value


async def _durable_round_trips(output: Any) -> list[Any]:
    """`output` as a tool's return value, loaded back from the durable journal codec and from Temporal's converter."""
    recorded = await wrap_tool_call_result(_returning(output))
    adapter = TypeAdapter[Any](CallToolResult)
    return [
        unwrap_tool_call_result(JSON_CODEC.load(CallToolResult, JSON_CODEC.dump(CallToolResult, recorded))),
        unwrap_tool_call_result(adapter.validate_json(to_json(recorded))),
    ]


@_PROPERTY_SETTINGS
@given(output=_json_values)
async def test_any_json_output_round_trips_as_equal_json(output: JsonValue):
    """Any JSON value a tool returns loads back as equal JSON from history, deferred results and the durable codec."""
    for mode in ('json', 'python'):
        content, stored = _history_round_trip(output, mode)
        assert content == output
        assert stored.get('files', []) == []

    results = _RESULTS_ADAPTER.validate_json(
        _RESULTS_ADAPTER.dump_json(DeferredToolResults(calls={'c': ToolReturn(output)}))
    )
    answered = results.calls['c']
    assert isinstance(answered, ToolReturn)
    assert answered.return_value == output

    for loaded in await _durable_round_trips(output):
        assert loaded == output


_POSITIONS = ('top-level', 'list', 'mapping')


def _place(shape: dict[str, JsonValue], position: str) -> JsonValue:
    if position == 'top-level':
        return shape
    if position == 'list':
        return ['before', shape]
    return {'row': shape}


@pytest.mark.parametrize('position', _POSITIONS)
@pytest.mark.parametrize('kind', list(_FILE_SHAPES))
async def test_file_shaped_output_stays_the_same_data(kind: str, position: str):
    """A dict shaped like a file comes back as the same dict, wherever it sits in a tool's output."""
    output = _place(_FILE_SHAPES[kind], position)

    for mode in ('json', 'python'):
        content, stored = _history_round_trip(output, mode)
        assert content == output
        assert stored['files'] == []
        assert not is_multi_modal_content(content)

    journaled = JSON_CODEC.dump(CallToolResult, await wrap_tool_call_result(_returning(output)))
    assert journaled['files'] == []
    for loaded in await _durable_round_trips(output):
        assert loaded == output


@pytest.mark.parametrize('position', _POSITIONS)
@pytest.mark.parametrize(
    'kind',
    [
        'image-url',
        'document-url',
        'uploaded-file',
    ],
)
def test_file_shaped_output_with_an_empty_earlier_record_stays_data(kind: str, position: str):
    """A dump by an earlier version that recorded no files loads its file-shaped output as data."""
    output = _place(_FILE_SHAPES[kind], position)
    stored = [
        {
            'kind': 'request',
            'parts': [
                {
                    'part_kind': 'tool-return',
                    'tool_name': 't',
                    'tool_call_id': 'c',
                    'content': output,
                    'content_file_digests': [],
                }
            ],
        }
    ]

    loaded = message_part(ModelMessagesTypeAdapter.validate_python(stored), ToolReturnPart)

    assert loaded.content == output


@pytest.mark.parametrize('position', _POSITIONS)
def test_binary_item_in_an_earlier_record_still_loads_as_a_file(position: str):
    """An earlier version recorded no `binary` items, so its empty record can't tell a returned file from data shaped
    like one: a binary-shaped item in such a dump keeps loading as a file, as it did when it was written."""
    output = _place(_FILE_SHAPES['binary'], position)
    stored = [
        {
            'kind': 'request',
            'parts': [
                {
                    'part_kind': 'tool-return',
                    'tool_name': 't',
                    'tool_call_id': 'c',
                    'content': output,
                    'content_file_digests': [],
                }
            ],
        }
    ]

    loaded = message_part(ModelMessagesTypeAdapter.validate_python(stored), ToolReturnPart)

    assert loaded.content != output


def test_typed_files_round_trip_beside_data():
    """The files a tool returned come back as those files, next to data shaped like them."""
    output = [
        ImageUrl('https://example.com/a.png', force_download=True),
        _FILE_SHAPES['image-url'],
        UploadedFile('file-1', 'openai'),
        {'nested': DocumentUrl('https://example.com/a.pdf')},
    ]
    content, stored = _history_round_trip(output, 'json')

    assert [stored_file['position'] for stored_file in stored['files']] == [0, 2]
    assert content == [output[0], output[1], output[2], {'nested': stored['content'][3]['nested']}]
    assert type(content[3]['nested']) is dict


# Deferred tool results in JSON form

_TOOL_RETURN_SHAPED_DATA: dict[str, JsonValue] = {
    'kind': 'tool-return',
    'return_value': [_FILE_SHAPES['document-url'], _FILE_SHAPES['uploaded-file']],
    'content_file_digests': ['0' * 64],
}


@pytest.mark.parametrize(
    'value',
    [
        pytest.param(_FILE_SHAPES['document-url'], id='file-shaped'),
        pytest.param([_FILE_SHAPES['image-url'], {'row': _FILE_SHAPES['uploaded-file']}], id='file-shaped-items'),
        pytest.param(_TOOL_RETURN_SHAPED_DATA, id='tool-return-shaped-with-record'),
    ],
)
def test_deferred_results_in_json_form_hold_no_files(value: JsonValue):
    """A `calls` value in JSON form reads back with no files: a `ToolReturn` takes them only from its typed `files`."""
    results = _RESULTS_ADAPTER.validate_python({'calls': {'c': value}})
    answered = results.calls['c']

    if isinstance(answered, ToolReturn):
        assert answered.return_value == _TOOL_RETURN_SHAPED_DATA['return_value']
        assert answered.content is None
    else:
        assert answered == value


def test_deferred_results_round_trip_their_values_as_data():
    """Results built in Python round-trip through the adapter: plain values as equal data, typed files as files.

    A typed file of a `ToolReturn` in JSON form gets the file rules `sanitize_messages` applies by default.
    """
    plain: JsonValue = [_FILE_SHAPES['document-url'], {'row': _FILE_SHAPES['binary']}]
    image = ImageUrl('https://example.com/a.png', force_download=True)
    results = DeferredToolResults(
        calls={
            'plain': plain,
            'returned': ToolReturn([image, _FILE_SHAPES['image-url']], content=['see', image]),
            'bucket': ToolReturn(DocumentUrl('s3://bucket/report.pdf')),
        }
    )

    loaded = _RESULTS_ADAPTER.validate_json(_RESULTS_ADAPTER.dump_json(results))

    assert loaded.calls['plain'] == plain
    returned = loaded.calls['returned']
    assert isinstance(returned, ToolReturn)
    sanitized = ImageUrl('https://example.com/a.png', identifier=image.identifier)
    assert returned.return_value == [sanitized, _FILE_SHAPES['image-url']]
    assert returned.content == ['see', sanitized]
    bucket = loaded.calls['bucket']
    assert isinstance(bucket, ToolReturn)
    assert bucket.return_value is None


def test_deferred_results_written_before_files_hold_no_files():
    """A `ToolReturn` stored before typed `files` existed loads its values as data, whatever its record says."""
    stored = {
        'calls': {
            'c': {
                'kind': 'tool-return',
                'return_value': [_FILE_SHAPES['image-url']],
                'content': [_FILE_SHAPES['image-url']],
                'content_file_digests': [],
            }
        }
    }

    answered = _RESULTS_ADAPTER.validate_python(stored).calls['c']

    assert isinstance(answered, ToolReturn)
    assert answered.return_value == [_FILE_SHAPES['image-url']]
    assert answered.content == [_FILE_SHAPES['image-url']]


def _deferring_agent(answer: JsonValue, seen: list[ModelMessage]) -> Agent[None, str]:
    def model_fn(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        if len(messages) == 1:
            return ModelResponse(parts=[ToolCallPart('look_up', {}, 'call-1')])
        seen.extend(messages)
        return ModelResponse(parts=[TextPart('done')])

    async def ask(ctx: Any, requests: DeferredToolRequests, token: str) -> None:
        resolve_external_event(token, {'calls': {'call-1': answer}})

    agent = Agent(FunctionModel(model_fn), deps_type=type(None), capabilities=[HandleDeferredToolCalls[None](ask)])

    @agent.tool_plain
    def look_up() -> str:
        raise CallDeferred

    return agent


@pytest.mark.parametrize(
    'answer,expected',
    [
        pytest.param(_FILE_SHAPES['document-url'], _FILE_SHAPES['document-url'], id='file-shaped'),
        pytest.param(
            _TOOL_RETURN_SHAPED_DATA, _TOOL_RETURN_SHAPED_DATA['return_value'], id='tool-return-shaped-with-record'
        ),
    ],
)
async def test_resolved_json_answer_reaches_the_model_as_data(answer: JsonValue, expected: JsonValue):
    """A JSON answer to `resolve_external_event` reaches the model with no files or attachments, as the data sent."""
    seen: list[ModelMessage] = []

    await _deferring_agent(answer, seen).run('go')

    request = seen[-1]
    assert isinstance(request, ModelRequest)
    [tool_return] = [part for part in request.parts if isinstance(part, ToolReturnPart)]
    assert tool_return.content == expected
    assert tool_return.files == []
    assert tool_return.attachments == ()
    assert not any(isinstance(part, UserPromptPart) for part in request.parts)


async def test_resolved_json_answer_with_file_shaped_content_is_rejected_as_data():
    """A file-shaped item in a JSON answer's `content` is data, so it is rejected as content that isn't `UserContent`."""
    answer: JsonValue = {'kind': 'tool-return', 'return_value': 'see', 'content': [_FILE_SHAPES['document-url']]}

    with pytest.raises(ValueError, match='must be a `UserContent` item, got `dict`'):
        await _deferring_agent(answer, []).run('go')
