"""Tests for Vertex streamed function-call arguments (`google_stream_function_call_arguments`).

These are unit tests that stub the SDK's `generate_content` / `generate_content_stream` with hand-written chunks,
not VCR tests: there's no Google Cloud project at hand to record `partialArgs` fragments with. The chunk shapes
follow the probe in https://github.com/pydantic/pydantic-ai/issues/12092.
"""

from __future__ import annotations

import json
from collections.abc import AsyncIterator
from typing import Any

import pytest

from pydantic_ai import ModelRequest, ModelResponse, UnexpectedModelBehavior, UserPromptPart
from pydantic_ai.messages import (
    ModelResponseStreamEvent,
    PartDeltaEvent,
    PartStartEvent,
    ToolCallPart,
    ToolCallPartDelta,
)
from pydantic_ai.models import ModelRequestParameters
from pydantic_ai.settings import ModelSettings
from pydantic_ai.tools import ToolDefinition

from ...conftest import try_import

with try_import() as imports_successful:
    from google.genai import Client
    from google.genai.types import GenerateContentResponse

    from pydantic_ai.models.google import (
        GoogleModel,
        GoogleModelProfile,
        _parse_google_json_path,  # pyright: ignore[reportPrivateUsage]
    )
    from pydantic_ai.providers.google import GoogleProvider

pytestmark = [
    pytest.mark.skipif(not imports_successful(), reason='google-genai not installed'),
]


class ModelRequestParametersStub:
    """Minimal parameters describing a text-and-tool-call request."""

    @staticmethod
    def parameters() -> ModelRequestParameters:
        return ModelRequestParameters(
            function_tools=[
                ToolDefinition(
                    name='save_doc',
                    description='Save a document.',
                    parameters_json_schema={
                        'type': 'object',
                        'properties': {
                            'body': {'type': 'string'},
                            'meta': {'type': 'object'},
                            'priority': {'type': 'integer'},
                            'tags': {'type': 'array', 'items': {'type': 'string'}},
                        },
                    },
                )
            ],
            allow_text_output=True,
            output_tools=[],
            output_mode='tool',
        )


async def _stream_chunks(
    model: GoogleModel,
    chunks: list[dict[str, Any]],
    capture: list[dict[str, Any]],
    responses: list[ModelResponse],
) -> AsyncIterator[ModelResponseStreamEvent]:
    """Yield the model stream's events, stubbing the transport boundary and capturing request configs and the final response."""

    async def generate_content_stream(**kwargs: Any) -> AsyncIterator[GenerateContentResponse]:
        capture.append(kwargs['config'])

        async def _chunks() -> AsyncIterator[GenerateContentResponse]:
            for chunk in chunks:
                yield GenerateContentResponse.model_validate(chunk)

        return _chunks()

    model.client.aio.models.generate_content_stream = generate_content_stream

    async with model.request_stream(
        [ModelRequest(parts=[UserPromptPart(content='Hello')])],
        model_settings=ModelSettings(),
        model_request_parameters=ModelRequestParametersStub.parameters(),
    ) as stream:
        async for event in stream:
            yield event
        responses.append(stream.get())


@pytest.fixture
def vertex_model() -> GoogleModel:
    client = Client(vertexai=True, project='test-project', location='us-central1')
    provider = GoogleProvider(client=client)
    return GoogleModel(
        'gemini-2.5-flash',
        provider=provider,
        profile=GoogleModelProfile(google_stream_function_call_arguments=True),
    )


_OPENING_CHUNK: dict[str, Any] = {
    'candidates': [
        {
            'content': {
                'parts': [{'functionCall': {'id': 'call-1', 'name': 'save_doc', 'willContinue': True}}],
                'role': 'model',
            }
        }
    ]
}


def _tool_call_starts(events: list[ModelResponseStreamEvent]) -> list[ToolCallPart]:
    return [
        event.part for event in events if isinstance(event, PartStartEvent) and isinstance(event.part, ToolCallPart)
    ]


def _streamed_args(events: list[ModelResponseStreamEvent]) -> str:
    return ''.join(
        event.delta.args_delta
        for event in events
        if isinstance(event, PartDeltaEvent)
        and isinstance(event.delta, ToolCallPartDelta)
        and isinstance(event.delta.args_delta, str)
    )


def _fragment_chunk(partial_args: list[dict[str, Any]]) -> dict[str, Any]:
    return {
        'candidates': [
            {
                'content': {
                    'parts': [{'functionCall': {'partialArgs': partial_args, 'willContinue': True}}],
                    'role': 'model',
                },
            }
        ]
    }


_CLOSING_CHUNK: dict[str, Any] = {
    'candidates': [{'content': {'parts': [{'functionCall': {}}], 'role': 'model'}, 'finishReason': 'STOP'}]
}


async def test_google_model_iter_stream_function_call_arguments_partial_args_deltas(
    allow_model_requests: None, vertex_model: GoogleModel
):
    """Unit (not VCR, see the module docstring): fragments decode to JSON-text deltas under the call's single `PartStartEvent`, completed when the call ends."""
    chunks = [
        _OPENING_CHUNK,
        _fragment_chunk([{'json_path': '$.body', 'string_value': 'Body start. ', 'will_continue': True}]),
        _fragment_chunk([{'json_path': '$.body', 'string_value': 'The rest.', 'will_continue': True}]),
        _fragment_chunk([{'json_path': '$.body', 'string_value': '', 'will_continue': False}]),
        _fragment_chunk([{'json_path': '$.meta.author', 'string_value': 'Pydantic', 'will_continue': False}]),
        _fragment_chunk([{'json_path': '$.meta.pages', 'number_value': 3.0, 'will_continue': False}]),
        _fragment_chunk([{'json_path': '$.priority', 'number_value': 2.0, 'will_continue': False}]),
        _fragment_chunk([{'json_path': '$.score', 'number_value': 0.5, 'will_continue': False}]),
        _fragment_chunk([{'json_path': '$.draft', 'bool_value': False, 'will_continue': False}]),
        _fragment_chunk([{'json_path': '$.reviewer', 'null_value': 'NULL_VALUE', 'will_continue': False}]),
        _fragment_chunk([{'json_path': '$.tags[0]', 'string_value': 'a', 'will_continue': False}]),
        _fragment_chunk([{'json_path': '$.tags[1]', 'string_value': 'b', 'will_continue': False}]),
        _fragment_chunk([{'json_path': '$.tags[]', 'will_continue': False}]),
        _CLOSING_CHUNK,
    ]
    capture: list[dict[str, Any]] = []
    responses: list[ModelResponse] = []
    events = [event async for event in _stream_chunks(vertex_model, chunks, capture, responses)]

    # Gating: Vertex streaming with the flag on sends the option inside the function-calling config.
    tool_config = capture[0].get('tool_config')
    assert tool_config is not None
    assert tool_config.get('function_calling_config', {}).get('stream_function_call_arguments') is True

    expected = {
        'body': 'Body start. The rest.',
        'meta': {'author': 'Pydantic', 'pages': 3},
        'priority': 2,
        'score': 0.5,
        'draft': False,
        'reviewer': None,
        'tags': ['a', 'b'],
    }
    # One call has one part lifecycle: the opening chunk starts it, and the closing chunk only appends a delta.
    assert [part.tool_name for part in _tool_call_starts(events)] == ['save_doc']
    # Vertex sends every number as a float; integral ones stream as ints, matching complete `args`.
    assert '"pages":3}' in _streamed_args(events)
    assert json.loads(_streamed_args(events)) == expected
    [tool_call] = responses[0].tool_calls
    assert tool_call.tool_call_id == 'call-1'
    assert tool_call.args_as_dict() == expected


async def test_google_model_iter_stream_function_call_arguments_gating(
    allow_model_requests: None, vertex_model: GoogleModel
):
    """Unit (not VCR, see the module docstring): the option only reaches Vertex streaming requests: never the Gemini API, never non-streamed requests."""
    # Gemini API client: the profile narrows the flag away even when set.
    gemini_model = GoogleModel(
        'gemini-2.5-flash',
        provider=GoogleProvider(api_key='mock-api-key'),
        profile=GoogleModelProfile(google_stream_function_call_arguments=True),
    )
    assert gemini_model.profile.get('google_stream_function_call_arguments') is False

    # Non-streamed Vertex request: the config the model sends leaves the option out even when the profile sets it.
    capture: list[dict[str, Any]] = []

    async def generate_content(**kwargs: Any) -> GenerateContentResponse:
        capture.append(kwargs['config'])
        return GenerateContentResponse.model_validate(
            {'candidates': [{'content': {'parts': [{'text': 'Done.'}], 'role': 'model'}, 'finishReason': 'STOP'}]}
        )

    vertex_model.client.aio.models.generate_content = generate_content
    await vertex_model.request(
        [ModelRequest(parts=[UserPromptPart(content='Hello')])],
        model_settings=ModelSettings(),
        model_request_parameters=ModelRequestParametersStub.parameters(),
    )
    assert _sent_function_calling_config(capture[0]) == {'mode': 'VALIDATED'}


def _sent_function_calling_config(config: dict[str, Any]) -> dict[str, Any]:
    """The `function_calling_config` of a config the model handed the SDK."""
    tool_config = config.get('tool_config')
    assert tool_config is not None
    return tool_config['function_calling_config']


async def test_google_model_iter_stream(allow_model_requests: None, vertex_model: GoogleModel):
    """Unit (not VCR, see the module docstring): sequential streamed calls never share a vendor part identity."""
    chunks = [
        _OPENING_CHUNK,
        _fragment_chunk([{'json_path': '$.body', 'string_value': 'One', 'will_continue': False}]),
        _CLOSING_CHUNK,
        {
            'candidates': [
                {
                    'content': {
                        'parts': [{'functionCall': {'id': 'call-2', 'name': 'save_doc', 'willContinue': True}}],
                        'role': 'model',
                    }
                }
            ]
        },
        _fragment_chunk([{'json_path': '$.body', 'string_value': 'Two', 'will_continue': False}]),
        _CLOSING_CHUNK,
    ]
    responses: list[ModelResponse] = []
    events = [event async for event in _stream_chunks(vertex_model, chunks, [], responses)]
    assert [part.tool_call_id for part in _tool_call_starts(events)] == ['call-1', 'call-2']
    assert [(call.tool_call_id, call.args_as_dict()) for call in responses[0].tool_calls] == [
        ('call-1', {'body': 'One'}),
        ('call-2', {'body': 'Two'}),
    ]


async def test_google_model_iter_stream_without_the_flag_takes_complete_args(allow_model_requests: None):
    """Unit (not VCR, see the module docstring): without the flag, a function call arrives with its complete `args`, as before, under one `PartStartEvent`."""
    client = Client(vertexai=True, project='test-project', location='us-central1')
    model = GoogleModel('gemini-2.5-flash', provider=GoogleProvider(client=client))
    chunks: list[dict[str, Any]] = [
        {
            'candidates': [
                {
                    'content': {
                        'parts': [{'functionCall': {'id': 'call-1', 'name': 'save_doc', 'args': {'body': 'One'}}}],
                        'role': 'model',
                    },
                    'finishReason': 'STOP',
                }
            ]
        }
    ]
    capture: list[dict[str, Any]] = []
    responses: list[ModelResponse] = []
    events = [event async for event in _stream_chunks(model, chunks, capture, responses)]

    assert _sent_function_calling_config(capture[0]) == {'mode': 'VALIDATED'}
    assert [part.tool_call_id for part in _tool_call_starts(events)] == ['call-1']
    assert [(call.tool_call_id, call.args_as_dict()) for call in responses[0].tool_calls] == [
        ('call-1', {'body': 'One'})
    ]


async def test_google_model_iter_stream_function_call_arguments_nested_paths(
    allow_model_requests: None, vertex_model: GoogleModel
):
    """Unit (not VCR, see the module docstring): object elements in arrays, nested arrays and empty arrays stream valid JSON."""
    chunks = [
        _OPENING_CHUNK,
        _fragment_chunk([{'json_path': '$.items[0].name', 'string_value': 'a', 'will_continue': False}]),
        _fragment_chunk([{'json_path': '$.items[1].name', 'string_value': 'b', 'will_continue': False}]),
        _fragment_chunk([{'json_path': '$.items[]', 'will_continue': False}]),
        _fragment_chunk([{'json_path': '$.matrix[0][0]', 'number_value': 1.0, 'will_continue': False}]),
        _fragment_chunk([{'json_path': '$.matrix[0][1]', 'number_value': 2.0, 'will_continue': False}]),
        _fragment_chunk([{'json_path': '$.matrix[1][0]', 'number_value': 3.0, 'will_continue': False}]),
        _fragment_chunk([{'json_path': '$.matrix[]', 'will_continue': False}]),
        _fragment_chunk([{'json_path': '$.tags[]', 'will_continue': False}]),
        _fragment_chunk([{'json_path': '$.notes[0]', 'string_value': 'x', 'will_continue': True}]),
        _fragment_chunk([{'json_path': '$.notes[0]', 'string_value': 'y', 'will_continue': False}]),
        _fragment_chunk([{'json_path': '$.notes[]', 'will_continue': False}]),
        _CLOSING_CHUNK,
    ]
    responses: list[ModelResponse] = []
    events = [event async for event in _stream_chunks(vertex_model, chunks, [], responses)]

    expected = {'items': [{'name': 'a'}, {'name': 'b'}], 'matrix': [[1, 2], [3]], 'tags': [], 'notes': ['xy']}
    assert len(_tool_call_starts(events)) == 1
    assert json.loads(_streamed_args(events)) == expected
    assert responses[0].tool_calls[0].args_as_dict() == expected


@pytest.mark.parametrize(
    'fragments,expected',
    [
        pytest.param([], {}, id='no-fragments'),
        pytest.param(
            [_fragment_chunk([{'json_path': '$.meta.author', 'string_value': 'Pyd', 'will_continue': True}])],
            {'meta': {'author': 'Pyd'}},
            id='open-string',
        ),
    ],
)
async def test_google_model_iter_stream_function_call_arguments_close_completes_json(
    allow_model_requests: None, vertex_model: GoogleModel, fragments: list[dict[str, Any]], expected: dict[str, Any]
):
    """Unit (not VCR, see the module docstring): a call that ends with no fragments, or mid-string, still streams valid JSON arguments."""
    responses: list[ModelResponse] = []
    events = [
        event
        async for event in _stream_chunks(vertex_model, [_OPENING_CHUNK, *fragments, _CLOSING_CHUNK], [], responses)
    ]
    assert json.loads(_streamed_args(events)) == expected
    assert responses[0].tool_calls[0].args_as_dict() == expected


@pytest.mark.parametrize(
    ('json_path', 'segments', 'closes_array'),
    [
        pytest.param('$.meta.author', ['meta', 'author'], False, id='dotted'),
        pytest.param('$.matrix[0][1]', ['matrix', 0, 1], False, id='indexes'),
        pytest.param('$.tags[]', ['tags'], True, id='closes-array'),
        pytest.param("$['key with.dots']", ['key with.dots'], False, id='single-quoted'),
        pytest.param('$["a b"][2].c', ['a b', 2, 'c'], False, id='double-quoted'),
        pytest.param(r"$['it\'s \u00e9\n']", ["it's \u00e9\n"], False, id='escapes'),
    ],
)
def test_parse_google_json_path(json_path: str, segments: list[str | int], closes_array: bool):
    """Unit (not VCR): pins each path form on its own. The streaming tests above cover the same forms end to end."""
    assert _parse_google_json_path(json_path) == (segments, closes_array)


@pytest.mark.parametrize('json_path', ['body', '$[x]', "$['unterminated", r"$['bad\q']", '$.a[*]'])
def test_parse_google_json_path_rejects_unsupported_syntax(json_path: str):
    """Unit (not VCR): no provider response sends these paths, so a recording can't reach the error branches."""
    with pytest.raises(UnexpectedModelBehavior, match='Unsupported JSONPath'):
        _parse_google_json_path(json_path)


async def test_google_model_iter_stream_function_call_arguments_quoted_keys(
    allow_model_requests: None, vertex_model: GoogleModel
):
    """Unit (not VCR, see the module docstring): quoted member names, including ones with quotes, stay one key in the streamed JSON."""
    chunks = [
        _OPENING_CHUNK,
        _fragment_chunk([{'json_path': "$['file.name']", 'string_value': 'a.txt', 'will_continue': False}]),
        _fragment_chunk([{'json_path': '$[\'safe":0,"injected\']', 'string_value': 'value', 'will_continue': False}]),
        _CLOSING_CHUNK,
    ]
    responses: list[ModelResponse] = []
    events = [event async for event in _stream_chunks(vertex_model, chunks, [], responses)]
    expected = {'file.name': 'a.txt', 'safe":0,"injected': 'value'}
    assert json.loads(_streamed_args(events)) == expected
    assert responses[0].tool_calls[0].args_as_dict() == expected
