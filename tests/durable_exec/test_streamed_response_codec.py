"""What a model stream produced before failing crosses a durable boundary next to the model error.

Unit tests of the helper the engines share: the values it has to survive come from custom models and providers, and
each engine's own suite covers that it goes through the codec.
"""

from __future__ import annotations

from datetime import UTC, datetime

import pytest
from pydantic import JsonValue, TypeAdapter

from pydantic_ai.durable_exec._streamed_response import dump_streamed_response, load_streamed_response
from pydantic_ai.messages import ModelResponse, ModelResponsePart, TextPart, ThinkingPart, ToolCallPart
from pydantic_ai.usage import RequestUsage

TIMESTAMP = datetime(2026, 1, 2, tzinfo=UTC)


def _response(
    parts: list[ModelResponsePart],
    *,
    usage: RequestUsage | None = None,
    metadata: dict[str, object] | None = None,
) -> ModelResponse:
    return ModelResponse(
        parts=parts,
        usage=usage or RequestUsage(),
        model_name='broken',
        timestamp=TIMESTAMP,
        metadata=metadata,
    )


def test_a_readable_response_is_written_unchanged():
    response = _response([TextPart('hi', provider_details={'a': {1}})], usage=RequestUsage(input_tokens=1))

    assert dump_streamed_response(response) == TypeAdapter(ModelResponse).dump_python(response, mode='json')


@pytest.mark.parametrize(
    'unusable',
    [
        pytest.param(TextPart('lost', provider_details={'a': object()}), id='unwritable'),
        pytest.param(ToolCallPart('tool', [1]), id='unreadable'),  # pyright: ignore[reportArgumentType]
    ],
)
@pytest.mark.filterwarnings('ignore:Pydantic serializer warnings')
def test_the_other_parts_and_fields_are_kept(unusable: ModelResponsePart):
    response = _response([TextPart('kept'), unusable], usage=RequestUsage(input_tokens=1))

    loaded = load_streamed_response(dump_streamed_response(response))

    assert loaded == _response([loaded.parts[0]], usage=RequestUsage(input_tokens=1))
    assert [part.content for part in loaded.parts if isinstance(part, TextPart)] == ['kept']


@pytest.mark.parametrize(
    'usage,metadata',
    [
        pytest.param(None, {'a': object()}, id='unwritable'),
        pytest.param(RequestUsage(input_tokens=1.5), None, id='unreadable'),
    ],
)
@pytest.mark.filterwarnings('ignore:Pydantic serializer warnings')
def test_an_unusable_field_is_left_at_its_default(usage: RequestUsage | None, metadata: dict[str, object] | None):
    response = _response([TextPart('kept')], usage=usage, metadata=metadata)

    loaded = load_streamed_response(dump_streamed_response(response))

    assert loaded == _response([loaded.parts[0]])


@pytest.mark.parametrize(
    'part',
    [
        pytest.param(TextPart('lost', provider_details={'a': object()}), id='unwritable'),
        pytest.param(ToolCallPart('tool', [1]), id='unreadable'),  # pyright: ignore[reportArgumentType]
    ],
)
@pytest.mark.filterwarnings('ignore:Pydantic serializer warnings')
def test_a_response_with_no_usable_part_keeps_an_empty_thinking_part(part: ModelResponsePart):
    """With no parts, the replayed stream would read as one that failed to open, which `ModelFallback` starts over."""
    loaded = load_streamed_response(dump_streamed_response(_response([part])))

    assert [(type(p), p.content) for p in loaded.parts if isinstance(p, ThinkingPart)] == [(ThinkingPart, '')]


def test_an_older_record_keeps_what_validates():
    record: dict[str, JsonValue] = {
        'parts': [{'part_kind': 'text', 'content': 'kept'}],
        'usage': {'input_tokens': 1.5},
        'model_name': 'broken',
        'timestamp': '2026-01-02T00:00:00Z',
    }

    loaded = load_streamed_response(record)

    assert loaded == _response([loaded.parts[0]])


def test_a_serializer_warning_raised_as_an_error_propagates():
    """Only the errors that writing and validating raise are handled: anything else fails the unit as it did."""
    response = _response([TextPart('hi')], usage=RequestUsage(input_tokens=1.5))

    with pytest.raises(UserWarning, match='Pydantic serializer warnings'):
        dump_streamed_response(response)
