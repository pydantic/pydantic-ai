"""Cohere's `response_format`: `NativeOutput` sends the output schema rewritten into what Cohere accepts.

The request tests capture what the mock client receives, as the claim is the request Pydantic AI builds.
"""

from __future__ import annotations as _annotations

import json
from typing import Annotated, cast

import pytest
from pydantic import BaseModel, Field, StringConstraints

from pydantic_ai import Agent, NativeOutput, PromptedOutput
from pydantic_ai.exceptions import UserError

from .._inline_snapshot import snapshot
from ..conftest import try_import

with try_import() as imports_successful:
    from cohere import (
        AssistantMessageResponse,
        TextAssistantMessageResponseContentItem,
        ToolCallV2,
        ToolCallV2Function,
    )

    from pydantic_ai.models.cohere import (
        CohereModel,
        _CohereJsonSchemaTransformer,  # pyright: ignore[reportPrivateUsage]
    )
    from pydantic_ai.providers.cohere import CohereProvider

    from .test_cohere import MockAsyncClientV2, completion_message

pytestmark = [
    pytest.mark.skipif(not imports_successful(), reason='cohere not installed'),
]


class SimpleOutput(BaseModel):
    name: str = Field(min_length=1)


async def test_native_output_sends_response_format(allow_model_requests: None):
    """`NativeOutput` sends the output schema as `response_format`, rewritten into what Cohere accepts.

    Mocked rather than recorded: the claim is the request Pydantic AI builds, which the mock client captures whole.
    """
    c = completion_message(
        AssistantMessageResponse(
            content=[TextAssistantMessageResponseContentItem(text='{"name": "Sam"}')],
            role='assistant',
        )
    )
    mock_client = MockAsyncClientV2.create_mock(c)
    m = CohereModel('command-a-03-2025', provider=CohereProvider(cohere_client=mock_client))
    agent = Agent(m, output_type=NativeOutput(SimpleOutput))
    result = await agent.run('Hello')
    assert result.output == SimpleOutput(name='Sam')
    chat_kwargs = cast(MockAsyncClientV2, mock_client).chat_kwargs[0]
    # `minLength` is one of the keywords Cohere rejects, so it reaches the API as a description instead.
    assert chat_kwargs['response_format'] == snapshot(
        {
            'type': 'json_object',
            'json_schema': {
                'properties': {
                    'name': {'type': 'string', 'description': 'Enforced client-side, not by the API: `minLength`: 1'}
                },
                'required': ['name'],
                'title': 'SimpleOutput',
                'type': 'object',
            },
        }
    )


async def test_native_output_with_tools_sends_response_format(allow_model_requests: None):
    """`NativeOutput` keeps `response_format` when function tools are sent too. Mocked: see the test above."""
    c = completion_message(
        AssistantMessageResponse(
            content=[TextAssistantMessageResponseContentItem(text='{"name": "Sam"}')],
            role='assistant',
        )
    )
    mock_client = MockAsyncClientV2.create_mock(c)
    m = CohereModel('command-a-03-2025', provider=CohereProvider(cohere_client=mock_client))
    agent = Agent(m, output_type=NativeOutput(SimpleOutput))

    @agent.tool_plain
    async def get_location(loc_name: str) -> str:
        return json.dumps({'lat': 51, 'lng': 0})  # pragma: no cover

    await agent.run('Hello')
    chat_kwargs = cast(MockAsyncClientV2, mock_client).chat_kwargs[0]
    assert chat_kwargs['response_format']['type'] == 'json_object'
    assert len(chat_kwargs['tools']) == 1


def _text_model(text: str, model_name: str = 'command-a-03-2025') -> tuple[CohereModel, MockAsyncClientV2]:
    c = completion_message(
        AssistantMessageResponse(content=[TextAssistantMessageResponseContentItem(text=text)], role='assistant')
    )
    mock_client = MockAsyncClientV2.create_mock(c)
    return CohereModel(model_name, provider=CohereProvider(cohere_client=mock_client)), cast(
        MockAsyncClientV2, mock_client
    )


class RewrittenKeywords(BaseModel):
    """Every keyword family the transformer rewrites, produced by real Pydantic models."""

    value: int | str = Field(json_schema_extra={'oneOf': [{'type': 'string'}, {'type': 'integer', 'minimum': 0}]})
    count: int = Field(ge=1, description='Count.')
    tags: list[str] = Field(min_length=1, max_length=3)
    slug: Annotated[str, StringConstraints(pattern='^[a-z]+$')]
    code: Annotated[str, StringConstraints(pattern='[a-z]+')]
    ahead: str = Field(json_schema_extra={'pattern': 'a(?=b)'})
    unique: str = Field(json_schema_extra={'pattern': 'x(?!y)'})


async def test_native_output_rewrites_rejected_keywords_on_the_wire(allow_model_requests: None):
    """`oneOf` becomes `anyOf` and rejected keywords become descriptions; accepted ones (`pattern` without anchors) stay.

    Mocked rather than recorded: Cohere answers a schema with these keywords with a 400, so the request the mock
    captures is the only thing a recording could show.
    """
    m, client = _text_model(
        '{"value": 1, "count": 1, "tags": ["a"], "slug": "a", "code": "a", "ahead": "ab", "unique": "x"}'
    )
    await Agent(m, output_type=NativeOutput(RewrittenKeywords)).run('Hello')
    properties = client.chat_kwargs[0]['response_format']['json_schema']['properties']
    assert properties == snapshot(
        {
            'value': {
                'anyOf': [
                    {'type': 'string'},
                    {'type': 'integer', 'description': 'Enforced client-side, not by the API: `minimum`: 0'},
                ],
            },
            'count': {
                'description': 'Count. (enforced client-side, not by the API: `minimum`: 1)',
                'type': 'integer',
            },
            'tags': {
                'items': {'type': 'string'},
                'type': 'array',
                'description': 'Enforced client-side, not by the API: `maxItems`: 3, `minItems`: 1',
            },
            'slug': {
                'type': 'string',
                'description': "Enforced client-side, not by the API: `pattern`: '^[a-z]+$'",
            },
            'code': {'pattern': '[a-z]+', 'type': 'string'},
            'ahead': {
                'type': 'string',
                'description': "Enforced client-side, not by the API: `pattern`: 'a(?=b)'",
            },
            'unique': {
                'type': 'string',
                'description': "Enforced client-side, not by the API: `pattern`: 'x(?!y)'",
            },
        }
    )


class Inner(BaseModel):
    x: str = Field(min_length=2)


class Outer(BaseModel):
    nested: Inner = Field(description='Outer.')
    other: Inner


async def test_native_output_keeps_defs_and_ref_descriptions(allow_model_requests: None):
    """Shared models stay in `$defs`, which Cohere accepts, rewritten there, and a `$ref` keeps its field description. Mocked: see above."""
    m, client = _text_model('{"nested": {"x": "ab"}, "other": {"x": "cd"}}')
    result = await Agent(m, output_type=NativeOutput(Outer)).run('Hello')
    assert result.output == Outer(nested=Inner(x='ab'), other=Inner(x='cd'))
    schema = client.chat_kwargs[0]['response_format']['json_schema']
    assert schema['$defs']['Inner']['properties']['x']['description'] == snapshot(
        'Enforced client-side, not by the API: `minLength`: 2'
    )
    assert schema['properties']['nested'] == snapshot({'$ref': '#/$defs/Inner', 'description': 'Outer.'})
    assert schema['properties']['other'] == {'$ref': '#/$defs/Inner'}


async def test_prompted_output_sends_json_object_response_format(allow_model_requests: None):
    """`PromptedOutput` asks for a JSON object without a schema. Mocked: the claim is the request that is built."""
    c = completion_message(
        AssistantMessageResponse(
            content=[TextAssistantMessageResponseContentItem(text='{"name": "Sam"}')],
            role='assistant',
        )
    )
    mock_client = MockAsyncClientV2.create_mock(c)
    m = CohereModel('command-a-03-2025', provider=CohereProvider(cohere_client=mock_client))
    agent = Agent(m, output_type=PromptedOutput(SimpleOutput))
    result = await agent.run('Hello')
    assert result.output == SimpleOutput(name='Sam')
    assert cast(MockAsyncClientV2, mock_client).chat_kwargs[0]['response_format'] == {'type': 'json_object'}


async def test_prompted_output_on_unmarked_model_omits_response_format(allow_model_requests: None):
    """`PromptedOutput` sends `response_format` only on models whose profile marks `supports_json_object_output`."""
    m, client = _text_model('{"name": "Sam"}', 'command-r-08-2024')
    result = await Agent(m, output_type=PromptedOutput(SimpleOutput)).run('Hello')
    assert result.output == SimpleOutput(name='Sam')
    assert 'response_format' not in client.chat_kwargs[0]


async def test_tool_output_omits_response_format(allow_model_requests: None):
    """A structured `output_type` stays on the output tool, even on a model that supports native output."""
    c = completion_message(
        AssistantMessageResponse(
            content=None,
            role='assistant',
            tool_calls=[
                ToolCallV2(
                    id='1',
                    type='function',
                    function=ToolCallV2Function(arguments='{"name": "Sam"}', name='final_result'),
                )
            ],
        )
    )
    mock_client = MockAsyncClientV2.create_mock(c)
    m = CohereModel('command-a-03-2025', provider=CohereProvider(cohere_client=mock_client))
    result = await Agent(m, output_type=SimpleOutput).run('Hello')
    assert result.output == SimpleOutput(name='Sam')
    chat_kwargs = cast(MockAsyncClientV2, mock_client).chat_kwargs[0]
    assert 'response_format' not in chat_kwargs
    assert [t.function.name for t in chat_kwargs['tools']] == ['final_result']


def test_native_output_transformer_inlines_single_all_of():
    """A single-member `allOf` is inlined and its description merges with the outer one.

    Unit test: current Pydantic versions emit `$ref` with sibling keys rather than `allOf`, so no `output_type`
    produces these schemas (older Pydantic versions and hand-written schemas do).
    """
    schema = {
        'type': 'object',
        'properties': {
            'a': {'type': 'string', 'description': 'Outer.', 'allOf': [{'description': 'Inner.', 'minLength': 2}]},
            'b': {'type': 'string', 'allOf': [{'description': 'Only inner.'}]},
            'c': {'type': 'string', 'allOf': [{'enum': ['x', 'y']}]},
        },
    }
    assert _CohereJsonSchemaTransformer(schema).walk()['properties'] == snapshot(
        {
            'a': {
                'type': 'string',
                'description': 'Outer. Inner. (enforced client-side, not by the API: `minLength`: 2)',
            },
            'b': {'type': 'string', 'description': 'Only inner.'},
            'c': {'type': 'string', 'enum': ['x', 'y']},
        }
    )


def test_native_output_transformer_keeps_unsafe_all_of():
    """`allOf` is kept when inlining would drop or overwrite constraints.

    Unit test: no Pydantic model produces these schemas (`allOf: [False]`, an `allOf` branch clashing with sibling
    keys), so there is no `output_type` to drive them through `Agent`.
    """
    schema = {
        'type': 'object',
        'properties': {
            'never': {'allOf': [False]},
            'conflict': {'type': 'object', 'properties': {'a': {'type': 'string'}}, 'allOf': [{'type': 'object'}]},
        },
    }
    result = _CohereJsonSchemaTransformer(schema).walk()
    assert result['properties']['never'] == {'allOf': [False]}
    assert result['properties']['conflict']['allOf'] == [{'type': 'object'}]


async def test_native_output_unsupported_model_id_raises_user_error(allow_model_requests: None):
    """A model without structured output support refuses `NativeOutput` before any request is sent."""
    m = CohereModel('command-r-08-2024', provider=CohereProvider(api_key='foobar'))
    agent = Agent(m, output_type=NativeOutput(SimpleOutput))
    with pytest.raises(UserError, match='Native structured output is not supported'):
        await agent.run('Hello')
