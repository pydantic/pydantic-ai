"""A value a tool returns comes back as what it was from every place a tool result is stored.

A tool result lists where the file items it holds are, under `file_positions`, and only the items at those paths load
as files: a file the tool returned stays a file at any depth, and data stays data whatever its shape. These tests hold
that for message history, deferred tool results, the durable tool-call result codec and the UI adapters, for dumps
written before positions existed, and for what `sanitize_messages` lets a file a client supplied be.
These checks compare stored Python and JSON values before a provider request exists, so VCR cannot observe them.
"""

from __future__ import annotations

import json
import warnings
from typing import Any, Literal

import pytest
from hypothesis import HealthCheck, given, settings, strategies as st
from pydantic import JsonValue, TypeAdapter
from pydantic_core import to_json

from pydantic_ai import Agent, RunContext
from pydantic_ai.capabilities import HandleDeferredToolCalls
from pydantic_ai.durable_exec import JSON_CODEC
from pydantic_ai.durable_exec._toolset import (
    CallToolResult,
    _ToolReturn,  # pyright: ignore[reportPrivateUsage]
    unwrap_tool_call_result,
    wrap_tool_call_result,
)
from pydantic_ai.exceptions import CallDeferred, PydanticAIDeprecationWarning
from pydantic_ai.external_events import resolve_external_event
from pydantic_ai.messages import (
    BinaryContent,
    DocumentUrl,
    ImageUrl,
    ModelMessage,
    ModelMessagesTypeAdapter,
    ModelRequest,
    ModelResponse,
    MultiModalContent,
    StructuredContent,
    TextContent,
    TextPart,
    ToolCallPart,
    ToolReturn,
    ToolReturnPart,
    UploadedFile,
    UserPromptPart,
    _file_digest,  # pyright: ignore[reportPrivateUsage]
    is_multi_modal_content,
    sanitize_messages,
)
from pydantic_ai.models.function import AgentInfo, FunctionModel
from pydantic_ai.tools import DeferredToolRequests, DeferredToolResults
from pydantic_ai.ui.vercel_ai import VercelAIAdapter
from pydantic_ai.ui.vercel_ai.request_types import ToolOutputAvailablePart, UIMessage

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

_FILES: dict[str, MultiModalContent] = {
    'binary': BinaryContent(b'hello', media_type='text/plain'),
    'image-url': ImageUrl('https://example.com/a.png', force_download=True),
    'document-url': DocumentUrl('s3://bucket/report.pdf'),
    'uploaded-file': UploadedFile('file-1', 'openai'),
}
"""A file item of each kind a tool can return."""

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

_outputs_with_files = st.recursive(
    st.none()
    | st.integers(min_value=-100, max_value=100)
    | st.text(max_size=8)
    | st.sampled_from(list(_FILES.values())),
    lambda children: st.lists(children, max_size=4) | st.dictionaries(st.text(max_size=8), children, max_size=4),
    max_leaves=12,
)

_PROPERTY_SETTINGS = settings(
    max_examples=50, derandomize=True, database=None, deadline=None, suppress_health_check=[HealthCheck.too_slow]
)

_POSITIONS = ('top-level', 'list', 'mapping')


def _place(item: Any, position: str) -> Any:
    if position == 'top-level':
        return item
    if position == 'list':
        return ['before', item]
    return {'row': {'items': [item]}}


def _history_round_trip(output: Any, mode: Literal['json', 'python']) -> tuple[Any, dict[str, Any]]:
    """`output` as a tool return's content loaded back from stored history, and the stored part."""
    messages: list[ModelMessage] = [
        ModelRequest(parts=[ToolReturnPart(tool_name='t', content=output, tool_call_id='c')])
    ]
    stored = json.loads(ModelMessagesTypeAdapter.dump_json(messages))
    if mode == 'json':
        loaded = ModelMessagesTypeAdapter.validate_json(json.dumps(stored))
    else:
        loaded = ModelMessagesTypeAdapter.validate_python(ModelMessagesTypeAdapter.dump_python(messages))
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


def _stored_part(content: Any, **record: Any) -> list[dict[str, Any]]:
    """History holding one tool return whose content is `content`, with the given record keys."""
    part = {'part_kind': 'tool-return', 'tool_name': 't', 'tool_call_id': 'c', 'content': content, **record}
    return [{'kind': 'request', 'parts': [part]}]


# Data stays data, files stay files


@pytest.mark.slow(reason='round-trips 50 generated outputs through history, deferred results and both durable codecs')
@_PROPERTY_SETTINGS
@given(output=_json_values)
async def test_any_json_output_round_trips_as_equal_json(output: JsonValue):
    """Any JSON value a tool returns loads back as equal JSON from history, deferred results and the durable codec."""
    for mode in ('json', 'python'):
        content, stored = _history_round_trip(output, mode)
        assert content == output
        assert stored.get('file_positions', []) == []

    results = _RESULTS_ADAPTER.validate_json(
        _RESULTS_ADAPTER.dump_json(DeferredToolResults(calls={'c': ToolReturn(output), 'd': output}))
    )
    answered = results.calls['c']
    assert isinstance(answered, ToolReturn)
    assert answered.return_value == output
    assert results.calls['d'] == output

    for loaded in await _durable_round_trips(output):
        assert loaded == output


@pytest.mark.slow(reason='round-trips 50 generated outputs with files through history and both durable codecs')
@_PROPERTY_SETTINGS
@given(output=_outputs_with_files)
async def test_any_output_keeps_its_files_at_any_depth(output: Any):
    """The files a tool returns load back as those files wherever they sit, from history and the durable codec."""
    for mode in ('json', 'python'):
        content, _ = _history_round_trip(output, mode)
        assert content == output

    for loaded in await _durable_round_trips(output):
        assert loaded == output


@pytest.mark.parametrize('position', _POSITIONS)
@pytest.mark.parametrize('kind', list(_FILE_SHAPES))
async def test_file_shaped_output_stays_the_same_data(kind: str, position: str):
    """A dict shaped like a file comes back as the same dict, wherever it sits in a tool's output."""
    output = _place(_FILE_SHAPES[kind], position)

    for mode in ('json', 'python'):
        content, stored = _history_round_trip(output, mode)
        assert content == output
        assert stored['file_positions'] == []
        assert not is_multi_modal_content(content)

    journaled = JSON_CODEC.dump(CallToolResult, await wrap_tool_call_result(_returning(output)))
    assert journaled['file_positions'] == []
    for loaded in await _durable_round_trips(output):
        assert loaded == output


@pytest.mark.parametrize('position', _POSITIONS)
@pytest.mark.parametrize('kind', list(_FILES))
async def test_file_output_stays_the_same_file(kind: str, position: str):
    """A file a tool returns comes back as that file, wherever it sits in the output, listed at the path it's at."""
    output = _place(_FILES[kind], position)

    for mode in ('json', 'python'):
        content, stored = _history_round_trip(output, mode)
        assert content == output
        assert stored['file_positions'] == [
            {'top-level': ['content'], 'list': ['content', 1], 'mapping': ['content', 'row', 'items', 0]}[position]
        ]

    for loaded in await _durable_round_trips(output):
        assert loaded == output


def test_files_and_data_shaped_like_them_side_by_side():
    """Files and data shaped like them, in the same output and the same `ToolReturn`, each come back as they were."""
    image = ImageUrl('https://example.com/a.png')
    output = ['x', _FILES['binary'], image, {'n': image, 'm': [_FILE_SHAPES['image-url'], _FILES['uploaded-file']]}]

    content, stored = _history_round_trip(output, 'json')

    assert content == output
    assert stored['file_positions'] == [['content', 1], ['content', 2], ['content', 3, 'n'], ['content', 3, 'm', 1]]

    tool_return = ToolReturn([image, _FILE_SHAPES['image-url']], content=['see', _FILES['binary']])
    adapter = TypeAdapter(ToolReturn)
    dumped = json.loads(adapter.dump_json(tool_return))
    assert dumped['file_positions'] == [['return_value', 0], ['content', 1]]
    assert adapter.validate_json(json.dumps(dumped)) == tool_return


@pytest.mark.parametrize('kind', ['image-url', 'audio-url', 'video-url', 'document-url', 'uploaded-file'])
@pytest.mark.parametrize('record', [{}, {'file_positions': [['content']]}])
def test_custom_keys_keep_a_tool_result_as_data(kind: str, record: dict[str, Any]):
    item = {**_FILE_SHAPES.get(kind, _FILE_SHAPES['image-url']), 'kind': kind, 'custom': 'retain me'}
    loaded = ModelMessagesTypeAdapter.validate_json(to_json(_stored_part(item, **record)))
    assert message_part(loaded, ToolReturnPart).content == item


def test_sibling_file_positions_copy_the_container_once():
    class Rows(list[Any]):
        copies = 0

        def __iter__(self):
            self.copies += 1
            return super().__iter__()

    rows = Rows([_FILE_SHAPES['uploaded-file'], _FILE_SHAPES['image-url']])
    positions = [['content', 'rows', i] for i in (0, 1, 0, 1)]
    stored = _stored_part({'rows': rows}, file_positions=positions)
    loaded = ModelMessagesTypeAdapter.validate_python(stored)
    assert rows.copies == 1
    assert rows[0] == _FILE_SHAPES['uploaded-file']
    assert message_part(loaded, ToolReturnPart).content == {
        'rows': [_FILES['uploaded-file'], ImageUrl('https://example.com/a.png', media_type='image/png')]
    }


def test_a_listed_path_without_a_file_loads_as_data():
    """A listed path that names nothing in the output, or something that isn't a file, leaves the data as it is."""
    content = ['x', {'kind': 'image-url'}, {'n': 1}, [_FILE_SHAPES['image-url']], {'7': 'seven'}]
    positions: list[JsonValue] = [
        ['content', 9],
        ['content', 0],
        ['content', 0, 'below-a-string'],
        ['content', 4, 7],
        ['content', 1],
        ['content', 2, 'missing'],
        ['content', 'not-an-index'],
        ['content', 3, 0, 'url'],
        ['metadata'],
        [],
        'not-a-path',
        [['content']],
        ['content', True],
    ]

    loaded = ModelMessagesTypeAdapter.validate_python(_stored_part(content, file_positions=positions))

    assert message_part(loaded, ToolReturnPart).content == content


@pytest.mark.parametrize('key', [1.5, (1, 2), True], ids=['float', 'tuple', 'bool'])
def test_a_file_under_a_key_a_position_cant_name_loads_as_data(key: Any):
    """A position names keys as strings or integers, so a file a Python-mode dump keeps under any other key isn't
    listed, and loads back as the mapping it dumped as."""
    file = ImageUrl('https://example.com/a.png', media_type='image/png')
    messages: list[ModelMessage] = [ModelRequest(parts=[ToolReturnPart('t', {key: file}, tool_call_id='c')])]

    dumped = ModelMessagesTypeAdapter.dump_python(messages)

    assert dumped[0]['parts'][0]['file_positions'] == []
    stored_file = dumped[0]['parts'][0]['content'][key]
    assert stored_file == TypeAdapter(ImageUrl).dump_python(file)
    loaded = ModelMessagesTypeAdapter.validate_python(dumped)
    assert message_part(loaded, ToolReturnPart).content == {key: stored_file}


# History saved before positions existed


@pytest.mark.parametrize('position', _POSITIONS)
@pytest.mark.parametrize('kind', ['image-url', 'document-url', 'uploaded-file'])
def test_file_shaped_output_with_an_empty_earlier_record_stays_data(kind: str, position: str):
    """A dump by an earlier version that recorded no files loads its file-shaped output as data."""
    output = _place(_FILE_SHAPES[kind], position)

    loaded = ModelMessagesTypeAdapter.validate_python(_stored_part(output, content_file_digests=[]))

    assert message_part(loaded, ToolReturnPart).content == output


@pytest.mark.parametrize('position', _POSITIONS)
def test_binary_item_in_an_earlier_record_still_loads_as_a_file(position: str):
    """An earlier version recorded no `binary` items, so its empty record can't tell a returned file from data shaped
    like one: a binary-shaped item in such a dump keeps loading as a file, as it did when it was written."""
    output = _place(_FILE_SHAPES['binary'], position)

    with pytest.warns(PydanticAIDeprecationWarning, match='saved before `file_positions`'):
        loaded = ModelMessagesTypeAdapter.validate_python(_stored_part(output, content_file_digests=[]))

    file = BinaryContent(b'hello', media_type='text/plain', identifier='note')
    assert message_part(loaded, ToolReturnPart).content == _place(file, position)


@pytest.mark.parametrize('position', _POSITIONS)
@pytest.mark.parametrize('kind', list(_FILES))
def test_an_earlier_dump_lists_its_files_once_saved_again(kind: str, position: str):
    """History an earlier version saved loads its files as it did then, and saved again lists where they are."""
    output = _place(_FILES[kind], position)
    _, stored = _history_round_trip(output, 'json')
    earlier = _stored_part(stored['content'], content_file_digests=stored['content_file_digests'])

    with pytest.warns(PydanticAIDeprecationWarning, match='saved before `file_positions`'):
        loaded = ModelMessagesTypeAdapter.validate_python(earlier)
    assert message_part(loaded, ToolReturnPart).content == output

    resaved = json.loads(ModelMessagesTypeAdapter.dump_json(loaded))
    assert resaved[0]['parts'][0]['file_positions'] == stored['file_positions']
    reloaded = ModelMessagesTypeAdapter.validate_json(json.dumps(resaved))
    assert message_part(reloaded, ToolReturnPart).content == output


def test_a_dump_read_without_its_positions_loads_as_an_earlier_version_loaded_it():
    """A version from before `file_positions` ignores the key: the rest of a dump is the form it wrote and read.

    Read without its positions by the earlier rules, a dump's files at any depth still load as files, and data shaped
    like a URL or uploaded file as data, because the digest record names exactly the files.
    """
    image = ImageUrl('https://example.com/a.png')
    output = [
        _FILES['binary'],
        {'n': image, 'm': [_FILE_SHAPES['image-url'], _FILES['uploaded-file'], _FILES['document-url']]},
        _FILE_SHAPES['uploaded-file'],
    ]
    _, stored = _history_round_trip(output, 'json')
    without_positions = {key: value for key, value in stored.items() if key != 'file_positions'}

    with pytest.warns(PydanticAIDeprecationWarning, match='saved before `file_positions`'):
        loaded = ModelMessagesTypeAdapter.validate_python([{'kind': 'request', 'parts': [without_positions]}])

    assert message_part(loaded, ToolReturnPart).content == output


@pytest.mark.parametrize(
    'output',
    [
        pytest.param({'n': [1]}, id='data'),
        pytest.param(['text'], id='list'),
        pytest.param(ToolReturn('value', content='text'), id='tool-return'),
    ],
)
def test_a_new_dump_of_data_lists_its_file_positions(output: Any):
    """A dump of data writes `file_positions`, empty if need be; only a scalar or an earlier version's dump goes without."""
    part = ToolReturnPart('t', output, tool_call_id='c')

    stored = json.loads(ModelMessagesTypeAdapter.dump_json([ModelRequest(parts=[part])]))[0]['parts'][0]

    assert stored['file_positions'] == []


@pytest.mark.parametrize(
    'output',
    [
        pytest.param(None, id='none'),
        pytest.param('text', id='text'),
        pytest.param(3, id='scalar'),
    ],
)
def test_a_scalar_dumps_as_before_file_positions(output: Any):
    """A scalar holds no file, so it dumps without `file_positions`, as before, and loads back without a warning."""
    messages: list[ModelMessage] = [ModelRequest(parts=[ToolReturnPart('t', output, tool_call_id='c')])]

    dumped = ModelMessagesTypeAdapter.dump_json(messages)

    assert 'file_positions' not in json.loads(dumped)[0]['parts'][0]
    with warnings.catch_warnings():
        warnings.simplefilter('error')
        loaded = ModelMessagesTypeAdapter.validate_json(dumped)
    assert message_part(loaded, ToolReturnPart).content == output


def test_an_earlier_dump_rebuilding_files_warns_once_until_saved_again():
    """Loading history whose earlier dump has files rebuilt warns once per load, and once saved again, not at all."""
    image = ImageUrl('https://example.com/a.png', media_type='image/png')
    binary = BinaryContent(b'hello', media_type='text/plain', identifier='note')
    earlier = [
        *_stored_part(
            [_FILE_SHAPES['image-url'], {'n': _FILE_SHAPES['binary']}],
            content_file_digests=[_file_digest(_FILE_SHAPES['image-url'])],
        ),
        *_stored_part(_FILE_SHAPES['binary']),
        *_stored_part({'only': 'data'}),
    ]

    with pytest.warns(PydanticAIDeprecationWarning, match='saved before `file_positions`') as warned:
        loaded = ModelMessagesTypeAdapter.validate_python(earlier)
    assert len(warned) == 1
    assert [message_part([message], ToolReturnPart).content for message in loaded] == [
        [image, {'n': binary}],
        binary,
        {'only': 'data'},
    ]

    with warnings.catch_warnings():
        warnings.simplefilter('error')
        assert ModelMessagesTypeAdapter.validate_python(_stored_part({'only': 'data'})) is not None
        reloaded = ModelMessagesTypeAdapter.validate_json(ModelMessagesTypeAdapter.dump_json(loaded))
    assert reloaded == loaded


# Files a client supplies


_PROVIDER_FILE_URL = 'https://generativelanguage.googleapis.com/v1beta/files/abc'


@pytest.mark.parametrize('listed', [True, False], ids=['listed', 'earlier-dump'])
def test_sanitize_messages_holds_every_loaded_file_to_what_a_client_may_send(listed: bool):
    """However a stored tool result's files load, `sanitize_messages` checks each as it checks any a client sends.

    An `http(s)` URL is kept with `force_download` reset, inline binary is kept, and an uploaded file, a non-HTTP URL or
    a provider file URL is dropped, at any depth of a tool's output and in a user prompt. Saved again and loaded, what
    it kept is what comes back.
    """
    content: list[Any] = [
        _FILE_SHAPES['uploaded-file'],
        {**_FILE_SHAPES['image-url'], 'force_download': 'allow-local'},
        {'kind': 'document-url', 'url': 's3://bucket/report.pdf', 'media_type': 'application/pdf'},
        {'row': {'kind': 'document-url', 'url': _PROVIDER_FILE_URL, 'media_type': 'application/pdf'}},
        {'row': _FILE_SHAPES['binary']},
        'kept',
    ]
    positions = [['content', 0], ['content', 1], ['content', 2], ['content', 3, 'row'], ['content', 4, 'row']]
    # An earlier version recorded the digests of the URL and uploaded-file items it dumped.
    files = [content[0], content[1], content[2], content[3]['row']]
    record = {'file_positions': positions} if listed else {'content_file_digests': [_file_digest(f) for f in files]}
    prompt = {
        'part_kind': 'user-prompt',
        'content': ['see', _FILE_SHAPES['uploaded-file'], {**_FILE_SHAPES['image-url'], 'force_download': True}],
    }
    stored = [{'kind': 'request', 'parts': [_stored_part(content, **record)[0]['parts'][0], prompt]}]

    with warnings.catch_warnings():
        # An earlier dump warns that it rebuilt files, and `sanitize_messages` about what it drops.
        warnings.simplefilter('ignore')
        sanitized = sanitize_messages(ModelMessagesTypeAdapter.validate_python(stored))

    image = ImageUrl('https://example.com/a.png', media_type='image/png')
    binary = BinaryContent(b'hello', media_type='text/plain', identifier='note')
    assert message_part(sanitized, ToolReturnPart).content == [image, {}, {'row': binary}, 'kept']
    assert message_part(sanitized, UserPromptPart, part_index=1).content == ['see', image]
    assert ModelMessagesTypeAdapter.validate_json(ModelMessagesTypeAdapter.dump_json(sanitized)) == sanitized


def test_a_ui_adapter_loads_an_earlier_dump_without_its_record():
    """A client-side tool output shaped like a saved tool result gets no trust from the record it carries.

    The adapter rehydrates the file shapes in a client tool's output, which `sanitize_messages` then checks like any
    file the client sends: an uploaded file the record names doesn't come back.
    """
    uploaded = _FILE_SHAPES['uploaded-file']
    output = {
        'part_kind': 'tool-return',
        'content': [uploaded, _FILE_SHAPES['image-url']],
        'content_file_digests': [_file_digest(uploaded)],
    }
    messages = [
        UIMessage(
            id='m',
            role='assistant',
            parts=[
                ToolOutputAvailablePart(
                    type='tool-get', tool_call_id='c', state='output-available', input={}, output=output
                )
            ],
        )
    ]

    # `sanitize_messages` warns about what it drops, the uploaded file included.
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        loaded = sanitize_messages(VercelAIAdapter.load_messages(messages))

    [tool_return] = [part for message in loaded for part in message.parts if isinstance(part, ToolReturnPart)]
    assert tool_return.content == {
        'part_kind': 'tool-return',
        'content': [ImageUrl('https://example.com/a.png', media_type='image/png')],
        'content_file_digests': [_file_digest(uploaded)],
    }


# Deferred tool results in JSON form

_TOOL_RETURN_SHAPED_DATA: dict[str, JsonValue] = {
    'kind': 'tool-return',
    'return_value': [_FILE_SHAPES['document-url'], _FILE_SHAPES['uploaded-file']],
    'content_file_digests': [_file_digest(_FILE_SHAPES['uploaded-file'])],
    'file_positions': [],
}


@pytest.mark.parametrize(
    'value',
    [
        pytest.param(_FILE_SHAPES['document-url'], id='file-shaped'),
        pytest.param([_FILE_SHAPES['image-url'], {'row': _FILE_SHAPES['uploaded-file']}], id='file-shaped-items'),
        pytest.param(_TOOL_RETURN_SHAPED_DATA, id='tool-return-shaped-with-record'),
        pytest.param({**_TOOL_RETURN_SHAPED_DATA, 'content_file_digests': None}, id='tool-return-shaped-no-record'),
    ],
)
def test_deferred_results_in_json_form_hold_no_files_they_dont_list(value: JsonValue):
    """A `calls` value in JSON form reads back with no files unless a `ToolReturn` in it lists them, with no warning."""
    with warnings.catch_warnings():
        warnings.simplefilter('error')
        results = _RESULTS_ADAPTER.validate_python({'calls': {'c': value}})
    answered = results.calls['c']

    if isinstance(answered, ToolReturn):
        assert answered.return_value == _TOOL_RETURN_SHAPED_DATA['return_value']
        assert answered.content is None
    else:
        assert answered == value


def test_deferred_results_in_json_form_cap_the_files_they_list():
    """The files a `ToolReturn` in JSON form lists load capped to what a client may send."""
    value = {
        'kind': 'tool-return',
        'return_value': [{**_FILE_SHAPES['image-url'], 'force_download': True}, _FILE_SHAPES['uploaded-file']],
        'content': ['see', _FILE_SHAPES['binary']],
        'file_positions': [['return_value', 0], ['return_value', 1], ['content', 1]],
    }

    answered = _RESULTS_ADAPTER.validate_python({'calls': {'c': value}}).calls['c']

    assert answered == ToolReturn(
        [ImageUrl('https://example.com/a.png', media_type='image/png')],
        content=['see', BinaryContent(b'hello', media_type='text/plain', identifier='note')],
    )


def test_a_deferred_tool_return_without_positions_loads_its_files_as_before():
    """A `ToolReturn` in JSON form without `file_positions`, as earlier versions wrote one, rebuilds its files by their
    rules and warns once, for all the calls it answers."""
    image = ImageUrl('https://example.com/a.png', media_type='image/png')
    calls = {
        'a': {
            'kind': 'tool-return',
            'return_value': [_FILE_SHAPES['image-url'], 'x'],
            'content': ['see', _FILE_SHAPES['image-url']],
        },
        'b': {'kind': 'tool-return', 'return_value': _FILE_SHAPES['image-url']},
    }

    with pytest.warns(
        PydanticAIDeprecationWarning, match='answered in JSON form with a `ToolReturn` without `file_positions`'
    ) as warned:
        results = _RESULTS_ADAPTER.validate_python({'calls': calls})

    assert len(warned) == 1
    assert results.calls == {'a': ToolReturn([image, 'x'], content=['see', image]), 'b': ToolReturn(image)}


def test_a_deferred_tool_return_without_positions_gets_the_client_file_rules():
    """The files such a `ToolReturn` rebuilds get the file rules `sanitize_messages` applies to what a client sends."""
    escalating = [
        {**_FILE_SHAPES['image-url'], 'force_download': True},
        {'kind': 'document-url', 'url': 's3://bucket/report.pdf', 'media_type': 'application/pdf'},
        _FILE_SHAPES['uploaded-file'],
    ]
    value = {
        'kind': 'tool-return',
        'return_value': escalating,
        'content_file_digests': [_file_digest(item) for item in escalating],
    }

    with pytest.warns(
        PydanticAIDeprecationWarning, match='answered in JSON form with a `ToolReturn` without `file_positions`'
    ):
        answered = _RESULTS_ADAPTER.validate_python({'calls': {'c': value}}).calls['c']

    assert answered == ToolReturn([ImageUrl('https://example.com/a.png', media_type='image/png')])


def test_a_deferred_tool_return_lists_its_positions_whatever_the_dump():
    """A `ToolReturn` in `DeferredToolResults` writes `file_positions`, an empty list included, whatever is excluded."""
    results = DeferredToolResults(
        calls={
            'a': ToolReturn(['x']),
            'b': ToolReturn(ImageUrl('https://example.com/a.png')),
            'c': ToolReturn('ok', content=['x']),
            'd': ToolReturn('ok', content='x'),
        }
    )

    for dump in (
        _RESULTS_ADAPTER.dump_json(results),
        _RESULTS_ADAPTER.dump_json(results, exclude_defaults=True, exclude_none=True, exclude_unset=True),
    ):
        dumped = json.loads(dump)
        assert dumped['calls']['a']['file_positions'] == []
        assert dumped['calls']['b']['file_positions'] == [['return_value']]
        # A scalar return value with `content` that isn't a scalar still lists them; with scalar `content` too, not.
        assert dumped['calls']['c']['file_positions'] == []
        assert 'file_positions' not in dumped['calls']['d']
        journaled = JSON_CODEC.dump(CallToolResult, _ToolReturn(result=results.calls['a']))
        assert journaled['result']['file_positions'] == []
        journaled = JSON_CODEC.dump(CallToolResult, _ToolReturn(result=results.calls['c']))
        assert journaled['result']['file_positions'] == []
        journaled = JSON_CODEC.dump(CallToolResult, _ToolReturn(result=results.calls['d']))
        assert 'file_positions' not in journaled['result']


def test_a_deferred_answer_without_positions_survives_a_durable_payload_round_trip():
    """An answer an earlier version journaled, decoded by Temporal's payload converter, keeps its files and warns once."""
    pytest.importorskip('temporalio')
    from temporalio.api.common.v1 import Payload

    from pydantic_ai.durable_exec.temporal import (
        _payload_converter as temporal_payload_converter,  # pyright: ignore[reportPrivateUsage]
    )

    answer = {
        'calls': {
            'c': {
                'kind': 'tool-return',
                'return_value': [
                    _FILE_SHAPES['image-url'],
                    {'kind': 'document-url', 'url': 'https://example.com/report.pdf', 'media_type': 'application/pdf'},
                ],
            }
        }
    }
    payload = Payload(metadata={'encoding': b'json/plain'}, data=json.dumps(answer).encode())
    converter = temporal_payload_converter.PydanticAIJSONPlainPayloadConverter()

    with pytest.warns(
        PydanticAIDeprecationWarning, match='answered in JSON form with a `ToolReturn` without `file_positions`'
    ) as warned:
        results = converter.from_payload(payload, DeferredToolResults)

    assert len(warned) == 1
    assert results.calls['c'] == ToolReturn(
        [
            ImageUrl('https://example.com/a.png', media_type='image/png'),
            DocumentUrl('https://example.com/report.pdf', media_type='application/pdf'),
        ]
    )


def test_deferred_json_content_keeps_text_and_values_without_client_metadata():
    text = TextContent('summary', metadata={'source': 'app'})
    structured = StructuredContent(value={'count': 3}, metadata={'source': 'app'})
    results = DeferredToolResults(calls={'c': ToolReturn('ok', content=[text, 'and', structured])})

    loaded = _RESULTS_ADAPTER.validate_json(_RESULTS_ADAPTER.dump_json(results))

    assert loaded.calls['c'] == ToolReturn(
        'ok', content=[TextContent('summary'), 'and', StructuredContent(value={'count': 3})]
    )
    assert text.metadata == structured.metadata == {'source': 'app'}


def test_deferred_json_content_drops_client_files_listed_in_a_structured_value():
    """A file an answer lists inside a `StructuredContent`'s value is checked like the rest of a client's files."""
    answer = {
        'kind': 'tool-return',
        'return_value': 'ok',
        'content': [
            {
                'kind': 'structured-content',
                'content': 'files',
                'value': {'uploaded': _FILE_SHAPES['uploaded-file'], 'image': _FILE_SHAPES['image-url']},
            },
            # A value that is itself a file the answer may not send drops the whole item.
            {'kind': 'structured-content', 'content': 'upload', 'value': _FILE_SHAPES['uploaded-file']},
        ],
        'file_positions': [
            ['content', 0, 'value', 'uploaded'],
            ['content', 0, 'value', 'image'],
            ['content', 1, 'value'],
        ],
    }

    loaded = _RESULTS_ADAPTER.validate_json(json.dumps({'calls': {'c': answer}})).calls['c']

    assert isinstance(loaded, ToolReturn)
    assert loaded.content == [
        StructuredContent(
            value={'image': ImageUrl('https://example.com/a.png', media_type='image/png')},
            content='files',
        )
    ]


def test_deferred_results_round_trip_their_values():
    """Results built in Python round-trip through the adapter: plain values as equal data, files capped."""
    plain: JsonValue = [_FILE_SHAPES['document-url'], {'row': _FILE_SHAPES['binary']}]
    image = ImageUrl('https://example.com/a.png', force_download=True)
    results = DeferredToolResults(
        calls={
            'plain': plain,
            'returned': ToolReturn([image, {'n': _FILE_SHAPES['image-url']}], content=['see', image]),
            'bucket': ToolReturn(DocumentUrl('s3://bucket/report.pdf')),
        }
    )

    loaded = _RESULTS_ADAPTER.validate_json(_RESULTS_ADAPTER.dump_json(results))

    assert loaded.calls['plain'] == plain
    capped = ImageUrl('https://example.com/a.png', identifier=image.identifier)
    assert loaded.calls['returned'] == ToolReturn([capped, {'n': _FILE_SHAPES['image-url']}], content=['see', capped])
    assert loaded.calls['bucket'] == ToolReturn(None)


def _deferring_agent(answer: JsonValue, seen: list[ModelMessage]) -> Agent[None, str]:
    def model_fn(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        if len(messages) == 1:
            return ModelResponse(parts=[ToolCallPart('look_up', {}, 'call-1')])
        seen.extend(messages)
        return ModelResponse(parts=[TextPart('done')])

    async def ask(ctx: RunContext[None], requests: DeferredToolRequests, token: str) -> None:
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
        pytest.param(
            {k: v for k, v in _TOOL_RETURN_SHAPED_DATA.items() if k != 'content_file_digests'},
            _TOOL_RETURN_SHAPED_DATA['return_value'],
            id='tool-return-shaped-no-record',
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
    answer: JsonValue = {
        'kind': 'tool-return',
        'return_value': 'see',
        'content': [_FILE_SHAPES['document-url']],
        'file_positions': [],
    }

    with pytest.raises(ValueError, match='must be a `UserContent` item, got `dict`'):
        await _deferring_agent(answer, []).run('go')
