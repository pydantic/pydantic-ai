"""Cohere's `response_format`: `NativeOutput` sends the output schema rewritten into what Cohere accepts.

The request tests capture what the mock client receives, as the claim is the request Pydantic AI builds.
"""

from __future__ import annotations as _annotations

import json
from typing import cast

import pytest
from pydantic import BaseModel, Field

from pydantic_ai import Agent, NativeOutput, PromptedOutput
from pydantic_ai.exceptions import UserError

from .._inline_snapshot import snapshot
from ..conftest import try_import

with try_import() as imports_successful:
    from cohere import AssistantMessageResponse, TextAssistantMessageResponseContentItem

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


def test_native_output_transformer_rewrites_rejected_keywords():
    """`oneOf` becomes `anyOf`, `allOf` with one branch is inlined, and rejected keywords become descriptions.

    Unit (not VCR): a schema with these keywords gets a 400 from Cohere, so a recording can only show the rewritten
    schema, which `test_native_output_sends_response_format` already pins on the wire.
    """
    schema = {
        'type': 'object',
        'properties': {
            'value': {'oneOf': [{'type': 'string'}, {'type': 'integer', 'minimum': 0}]},
            'nested': {'allOf': [{'type': 'object', 'properties': {'x': {'type': 'string'}}}]},
        },
        'required': ['value', 'nested'],
    }
    result = _CohereJsonSchemaTransformer(schema, prefer_inlined_defs=True).walk()
    assert result == snapshot(
        {
            'type': 'object',
            'properties': {
                'value': {
                    'anyOf': [
                        {'type': 'string'},
                        {'type': 'integer', 'description': 'Enforced client-side, not by the API: `minimum`: 0'},
                    ]
                },
                'nested': {'type': 'object', 'properties': {'x': {'type': 'string'}}},
            },
            'required': ['value', 'nested'],
        }
    )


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


async def test_tool_output_omits_response_format(allow_model_requests: None):
    """Without `NativeOutput` or `PromptedOutput`, no `response_format` is sent. Mocked: see the tests above."""
    c = completion_message(
        AssistantMessageResponse(
            content=[TextAssistantMessageResponseContentItem(text='hi')],
            role='assistant',
        )
    )
    mock_client = MockAsyncClientV2.create_mock(c)
    m = CohereModel('command-a-03-2025', provider=CohereProvider(cohere_client=mock_client))
    await Agent(m).run('Hello')
    assert 'response_format' not in cast(MockAsyncClientV2, mock_client).chat_kwargs[0]


def test_native_output_transformer_merges_descriptions():
    """An inlined `allOf` branch's description and the rejected keywords merge into the outer description.

    Unit (not VCR): a schema with these keywords gets a 400 from Cohere, so a recording can only show the rewritten
    schema, which `test_native_output_sends_response_format` already pins on the wire.
    """
    schema = {
        'type': 'object',
        'properties': {
            'a': {'type': 'string', 'description': 'Outer.', 'allOf': [{'description': 'Inner.', 'minLength': 2}]},
            'b': {'type': 'string', 'allOf': [{'description': 'Only inner.'}]},
            'c': {'type': 'integer', 'description': 'Count.', 'minimum': 1},
            'd': {'type': 'string', 'allOf': [{'enum': ['x', 'y']}]},
        },
    }
    result = _CohereJsonSchemaTransformer(schema, prefer_inlined_defs=True).walk()
    assert result == snapshot(
        {
            'type': 'object',
            'properties': {
                'a': {
                    'description': 'Outer. Inner. (enforced client-side, not by the API: `minLength`: 2)',
                    'type': 'string',
                },
                'b': {'description': 'Only inner.', 'type': 'string'},
                'c': {
                    'type': 'integer',
                    'description': 'Count. (enforced client-side, not by the API: `minimum`: 1)',
                },
                'd': {'type': 'string', 'enum': ['x', 'y']},
            },
        }
    )


def test_native_output_transformer_keeps_unsafe_all_of():
    """`allOf` is kept when inlining would drop or overwrite constraints.

    Unit (not VCR): a schema with these keywords gets a 400 from Cohere, so a recording can only show the rewritten
    schema, which `test_native_output_sends_response_format` already pins on the wire.
    """
    schema = {
        'type': 'object',
        'properties': {
            'never': {'allOf': [False]},
            'conflict': {'type': 'object', 'properties': {'a': {'type': 'string'}}, 'allOf': [{'type': 'object'}]},
        },
    }
    result = _CohereJsonSchemaTransformer(schema, prefer_inlined_defs=True).walk()
    assert result['properties']['never'] == {'allOf': [False]}
    assert result['properties']['conflict']['allOf'] == [{'type': 'object'}]


async def test_native_output_unsupported_model_id_raises_user_error(allow_model_requests: None):
    """A model without structured output support refuses `NativeOutput` before any request is sent."""
    m = CohereModel('command-r-08-2024', provider=CohereProvider(api_key='foobar'))
    agent = Agent(m, output_type=NativeOutput(SimpleOutput))
    with pytest.raises(UserError, match='Native structured output is not supported'):
        await agent.run('Hello')
