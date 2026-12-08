"""Tests for the warning that a tool sent with `strict=True` lost schema keywords in Anthropic's transformation."""

from __future__ import annotations as _annotations

import json
import warnings
from typing import Annotated

import httpx2
import pytest
from pydantic import Field, JsonValue

from pydantic_ai import Agent, Tool
from pydantic_ai._json_schema import JsonSchema
from pydantic_ai.models import ModelRequestParameters
from pydantic_ai.output import OutputObjectDefinition
from pydantic_ai.tools import ToolDefinition

from ...conftest import try_import

with try_import() as imports_successful:
    from anthropic import AsyncAnthropic, transform_schema

    from pydantic_ai.models.anthropic import AnthropicModel
    from pydantic_ai.profiles.anthropic import _COUNTING_STRICT_SCHEMAS  # pyright: ignore[reportPrivateUsage]
    from pydantic_ai.providers.anthropic import (
        AnthropicJsonSchemaTransformer,
        AnthropicProvider,
        _ClaudeAPIJsonSchemaTransformer,  # pyright: ignore[reportPrivateUsage]
        _removed_keywords,  # pyright: ignore[reportPrivateUsage]
    )

pytestmark = [
    pytest.mark.skipif(not imports_successful(), reason='anthropic not installed'),
]

_ORDER_SCHEMA: JsonSchema = {
    'type': 'object',
    'properties': {'order_id': {'type': 'string', 'pattern': '^ORD-[0-9]{6}$'}},
    'required': ['order_id'],
}


def _model() -> AnthropicModel:
    return AnthropicModel('claude-sonnet-5-5', provider=AnthropicProvider(api_key='test'))


def _lookup(name: str, strict: bool | None, schema: JsonSchema = _ORDER_SCHEMA) -> ToolDefinition:
    return ToolDefinition(name=name, description='Look up an order', parameters_json_schema=schema, strict=strict)


async def test_warning_names_each_lossy_tool_and_the_request_keeps_its_constraints(allow_model_requests: None):
    """Every strict tool that lost a keyword warns by name with what was removed; the request keeps the transform.

    `lookup_invoice` loses two keywords, so the sorted, comma-joined list in the message is pinned. `lookup_plain`
    has nothing to lose and stays silent: it is here to show that `strict=True` alone does not warn.

    A mock transport rather than a recording: the claim is what goes out on the wire, and the response is a stub.
    An explicit `max_tokens` keeps the request from being streamed behind the scenes.
    """
    bodies: list[dict[str, JsonValue]] = []

    def handle(request: httpx2.Request) -> httpx2.Response:
        bodies.append(json.loads(request.content))
        return httpx2.Response(
            200,
            json={
                'id': 'msg_test',
                'type': 'message',
                'role': 'assistant',
                'model': 'claude-sonnet-5-5',
                'content': [{'type': 'text', 'text': 'done'}],
                'stop_reason': 'end_turn',
                'stop_sequence': None,
                'usage': {'input_tokens': 1, 'output_tokens': 1},
            },
        )

    def lookup_order(order_id: Annotated[str, Field(pattern='^ORD-[0-9]{6}$')]) -> str:
        return order_id  # pragma: no cover

    def lookup_invoice(invoice_id: Annotated[str, Field(pattern='^INV-[0-9]{6}$', min_length=11)]) -> str:
        return invoice_id  # pragma: no cover

    def lookup_plain(plain_id: str) -> str:
        return plain_id  # pragma: no cover

    async with httpx2.AsyncClient(transport=httpx2.MockTransport(handle)) as http_client:
        client = AsyncAnthropic(api_key='x', http_client=http_client)
        agent = Agent(
            AnthropicModel('claude-sonnet-5-5', provider=AnthropicProvider(anthropic_client=client)),
            tools=[Tool(lookup_order, strict=True), Tool(lookup_invoice, strict=True), Tool(lookup_plain, strict=True)],
        )
        with pytest.warns(UserWarning) as record:
            result = await agent.run('Reply briefly.', model_settings={'max_tokens': 256})

    assert result.output == 'done'
    assert [str(w.message) for w in record] == [
        "Tool 'lookup_order': the schema keywords `pattern` were removed or moved into the description by "
        "Anthropic's strict-schema transformation, so the model may not enforce them.",
        "Tool 'lookup_invoice': the schema keywords `minLength`, `pattern` were removed or moved into the description by "
        "Anthropic's strict-schema transformation, so the model may not enforce them.",
    ]
    [body] = bodies
    tools = body['tools']
    assert isinstance(tools, list)
    [order_tool, *_] = tools
    assert isinstance(order_tool, dict)
    assert order_tool['strict'] is True
    input_schema = order_tool['input_schema']
    assert isinstance(input_schema, dict)
    properties = input_schema['properties']
    assert isinstance(properties, dict)
    order_id = properties['order_id']
    assert isinstance(order_id, dict)
    assert 'pattern' not in order_id
    assert '^ORD-[0-9]{6}$' in str(order_id['description'])


def test_warning_names_a_strict_output_tool():
    """An output tool sent with `strict=True` warns like a function tool.

    Unit (not VCR): the warning comes before any request, so a recording adds nothing.
    """
    parameters = ModelRequestParameters(output_tools=[_lookup('final_result', True)])
    with pytest.warns(UserWarning, match="Tool 'final_result': .*`pattern`"):
        customized = _model().customize_request_parameters(parameters)
    assert customized.output_tools[0].parameters_json_schema == transform_schema(_ORDER_SCHEMA)


@pytest.mark.parametrize('case', ['strict-unset', 'strict-false', 'native-output', 'counting'])
def test_no_warning_unless_the_tool_asks_for_strict(case: str):
    """Strictness a model or profile forces isn't the user's choice, and counting a schema isn't a request.

    Unit (not VCR): what's checked is that no warning is raised while the request parameters are prepared.
    """
    parameters = {
        'strict-unset': ModelRequestParameters(function_tools=[_lookup('lookup', None)]),
        'strict-false': ModelRequestParameters(function_tools=[_lookup('lookup', False)]),
        'native-output': ModelRequestParameters(
            output_mode='native', output_object=OutputObjectDefinition(json_schema=_ORDER_SCHEMA, strict=True)
        ),
        'counting': ModelRequestParameters(function_tools=[_lookup('lookup', True)]),
    }[case]
    token = _COUNTING_STRICT_SCHEMAS.set(case == 'counting')
    try:
        with warnings.catch_warnings():
            warnings.simplefilter('error')
            _model().customize_request_parameters(parameters)
    finally:
        _COUNTING_STRICT_SCHEMAS.reset(token)


@pytest.mark.parametrize(
    ('properties', 'warns'),
    [
        pytest.param({'default': {'type': 'string', 'pattern': '^ORD-[0-9]{6}$'}}, True, id='argument-named-default'),
        pytest.param({'limit': {'type': 'integer', 'default': 10}}, False, id='default-value'),
    ],
)
def test_default_value_is_not_a_constraint(properties: dict[str, JsonSchema], warns: bool):
    """A `default` value isn't a constraint, but an argument named `default` keeps its constraints checked.

    Unit (not VCR): the warning is raised while the request parameters are prepared, before any request is sent.
    """
    parameters = ModelRequestParameters(
        function_tools=[_lookup('lookup', True, {'type': 'object', 'properties': properties})]
    )
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        _model().customize_request_parameters(parameters)
    assert bool(caught) is warns


def test_transformer_records_the_keywords_it_removed():
    """The transformer reports what `transform_schema()` removed, and says nothing when a walk isn't `strict`.

    A unit test of the transformer: the keywords are what the warning is built from.
    """
    strict = AnthropicJsonSchemaTransformer(_ORDER_SCHEMA, strict=True)
    strict.walk()
    assert strict.removed_keywords == ('pattern',)

    not_strict = AnthropicJsonSchemaTransformer(_ORDER_SCHEMA, strict=None)
    not_strict.walk()
    assert not_strict.removed_keywords == ()


def test_moved_definitions_keep_their_removed_keywords():
    """A keyword lost inside a draft-07 `definitions` entry the Claude API transformer moves under `$defs` is reported.

    A unit test of the transformer: the moved walk is a second transformer, and its keywords are what the warning uses.
    """
    schema: JsonSchema = {
        'type': 'object',
        'properties': {'order': {'$ref': '#/definitions/Order'}},
        'required': ['order'],
        'definitions': {
            'Order': {
                'type': 'object',
                'properties': {'id': {'type': 'string', 'pattern': '^ORD-[0-9]{6}$'}},
                'required': ['id'],
            }
        },
    }
    transformer = _ClaudeAPIJsonSchemaTransformer(schema, strict=True)
    assert '$defs' in transformer.walk()
    assert transformer.removed_keywords == ('pattern',)


def test_warning_escapes_control_characters_in_keywords():
    """A schema key with a newline can't forge a second line in the warning.

    Unit (not VCR): the warning is raised while the request parameters are prepared, before any request is sent.
    """
    schema: JsonSchema = {'type': 'object', 'properties': {'id': {'type': 'string', 'x\nforged': 1}}}
    parameters = ModelRequestParameters(function_tools=[_lookup('lookup', True, schema)])
    with pytest.warns(UserWarning) as record:
        _model().customize_request_parameters(parameters)
    assert all('\n' not in str(w.message) for w in record)


@pytest.mark.parametrize(
    ('before', 'after', 'removed'),
    [
        pytest.param({'enum': ['a', 'b']}, {'enum': ['a']}, {'enum'}, id='shorter-list'),
        pytest.param({'enum': ['a', 'b']}, {'enum': 'a'}, {'enum'}, id='list-replaced'),
        pytest.param({'enum': ['a', 'b']}, {'enum': ['a', 'c']}, {'enum'}, id='list-item-changed'),
        pytest.param({'enum': ['a', 'b']}, {'enum': ['b', 'a']}, set[str](), id='list-reordered'),
        pytest.param({'items': {'type': 'string'}}, {'items': 'string'}, {'items'}, id='schema-replaced'),
        pytest.param({'minimum': 1}, {'minimum': 2}, {'minimum'}, id='value-changed'),
        pytest.param({'description': 'a'}, {'description': 'a, and more'}, set[str](), id='text-kept'),
    ],
)
def test_removed_keywords_compares_lists_schemas_and_values(
    before: dict[str, JsonValue], after: dict[str, JsonValue], removed: set[str]
):
    """A list or schema the transformation shortens, replaces or changes counts as removed information.

    A unit test of the comparison: `transform_schema()` keeps lists as they are today, so no real schema reaches
    the list guards, which stop the positional comparison from indexing past the end of a shorter list.
    """
    assert _removed_keywords(before, after, 'schema') == removed
