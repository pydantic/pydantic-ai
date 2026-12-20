"""Tests for the warning that a tool sent with `strict=True` lost schema keywords in Anthropic's transformation."""

from __future__ import annotations as _annotations

import json
import warnings
from collections.abc import Callable

import httpx2
import pytest
from pydantic import BaseModel, Field, JsonValue

from pydantic_ai import Agent, DeferredToolRequests, ExternalToolset, ModelProfile, ToolOrOutput, ToolOutput
from pydantic_ai._json_schema import JsonSchema
from pydantic_ai.models import ModelRequestParameters
from pydantic_ai.output import OutputObjectDefinition
from pydantic_ai.profiles import InlineDefsJsonSchemaTransformer
from pydantic_ai.tools import ToolDefinition

from ..._inline_snapshot import snapshot
from ...cassette_utils import sse_event
from ...conftest import RequestCapture, try_import

with try_import() as imports_successful:
    from anthropic import AsyncAnthropic, AsyncAnthropicBedrock, AsyncAnthropicVertex, transform_schema

    from pydantic_ai.models.anthropic import (
        AnthropicLossyStrictSchemaWarning,
        AnthropicModel,
        _strict_schema_warning as strict_schema_warning,  # pyright: ignore[reportPrivateUsage]
    )
    from pydantic_ai.providers.anthropic import (
        AnthropicJsonSchemaTransformer,
        AnthropicProvider,
        _removed_keywords,  # pyright: ignore[reportPrivateUsage]
        _restore_literal_types,  # pyright: ignore[reportPrivateUsage]
    )

pytestmark = [
    pytest.mark.skipif(not imports_successful(), reason='anthropic not installed'),
]


@pytest.fixture(autouse=True)
def fresh_warning_registry() -> None:
    """The strict-schema warning dedupes through a process-wide registry; each test starts with it empty."""
    strict_schema_warning._REGISTRY.clear()  # pyright: ignore[reportPrivateUsage]


_ORDER_SCHEMA: JsonSchema = {
    'type': 'object',
    'properties': {'order_id': {'type': 'string', 'pattern': '^ORD-[0-9]{6}$'}},
    'required': ['order_id'],
}


def _model() -> AnthropicModel:
    return AnthropicModel('claude-sonnet-5-5', provider=AnthropicProvider(api_key='test'))


def _prepare(model: AnthropicModel, parameters: ModelRequestParameters) -> ModelRequestParameters:
    return model.prepare_request(None, parameters)[1]


def _lookup(name: str, strict: bool | None, schema: JsonSchema = _ORDER_SCHEMA) -> ToolDefinition:
    return ToolDefinition(name=name, description='Look up an order', parameters_json_schema=schema, strict=strict)


_DISCRIMINATED_UNION_SCHEMA: JsonSchema = {
    'type': 'object',
    'properties': {
        'pet': {
            'oneOf': [
                {'type': 'object', 'properties': {'kind': {'const': 'cat'}}, 'required': ['kind']},
                {'type': 'object', 'properties': {'kind': {'const': 'dog'}}, 'required': ['kind']},
            ],
            'discriminator': {'propertyName': 'kind'},
        }
    },
    'required': ['pet'],
}
_INVOICE_SCHEMA: JsonSchema = {
    'type': 'object',
    'properties': {'invoice_id': {'type': 'string', 'pattern': '^INV-[0-9]{6}$', 'minLength': 10}},
    'required': ['invoice_id'],
}
_PLAIN_SCHEMA: JsonSchema = {'type': 'object', 'properties': {'plain_id': {'type': 'string'}}, 'required': ['plain_id']}

_MESSAGE: dict[str, JsonValue] = {
    'id': 'msg_test',
    'type': 'message',
    'role': 'assistant',
    'model': 'claude-sonnet-5-5',
    'content': [{'type': 'text', 'text': 'done'}],
    'stop_reason': 'end_turn',
    'stop_sequence': None,
    'usage': {'input_tokens': 1, 'output_tokens': 1},
}


_STREAM = ''.join(
    [
        sse_event(
            'message_start', {'type': 'message_start', 'message': {**_MESSAGE, 'content': [], 'stop_reason': None}}
        ),
        sse_event(
            'content_block_start',
            {'type': 'content_block_start', 'index': 0, 'content_block': {'type': 'text', 'text': ''}},
        ),
        sse_event(
            'content_block_delta',
            {'type': 'content_block_delta', 'index': 0, 'delta': {'type': 'text_delta', 'text': 'done'}},
        ),
        sse_event('content_block_stop', {'type': 'content_block_stop', 'index': 0}),
        sse_event(
            'message_delta',
            {'type': 'message_delta', 'delta': {'stop_reason': 'end_turn'}, 'usage': {'output_tokens': 1}},
        ),
        sse_event('message_stop', {'type': 'message_stop'}),
    ]
).encode()


def _mock_client(capture: RequestCapture, message: dict[str, JsonValue] = _MESSAGE) -> httpx2.AsyncClient:
    """A capturing client that answers with `message`, or with `_STREAM` when streaming."""

    def handle(request: httpx2.Request) -> httpx2.Response:
        if json.loads(request.content).get('stream'):
            return httpx2.Response(200, headers={'content-type': 'text/event-stream'}, content=_STREAM)
        return httpx2.Response(200, json=message)

    return capture.http_client(transport=httpx2.MockTransport(handle))


def _agent(
    http_client: httpx2.AsyncClient, *tools: ToolDefinition, profile: ModelProfile | None = None
) -> Agent[None, str | DeferredToolRequests]:
    model = AnthropicModel(
        'claude-sonnet-5-5',
        provider=AnthropicProvider(anthropic_client=AsyncAnthropic(api_key='x', http_client=http_client)),
        profile=profile,
    )
    # An explicit `max_tokens` keeps the request from being streamed behind the scenes.
    return Agent(
        model,
        toolsets=[ExternalToolset(list(tools))],
        output_type=[str, DeferredToolRequests],
        model_settings={'max_tokens': 256},
    )


@pytest.mark.parametrize('streamed', [False, True])
async def test_warning_names_each_lossy_tool_and_the_request_keeps_its_constraints(
    allow_model_requests: None, request_capture: RequestCapture, streamed: bool
):
    """Every strict tool that lost a keyword warns by name with what was removed; the request keeps the transform.

    `lookup_invoice` loses two keywords, so the sorted, comma-joined list in the message is pinned. `lookup_plain`
    has nothing to lose and stays silent: it is here to show that `strict=True` alone does not warn. Streaming goes
    through the same request preparation, and each tool still warns once, so the schema-limit probe is silent.

    A mock transport rather than a recording: the response is a stub, and `request_capture` records what goes out.
    """
    http_client = _mock_client(request_capture)
    agent = _agent(
        http_client,
        _lookup('lookup_order', True),
        _lookup('lookup_invoice', True, _INVOICE_SCHEMA),
        _lookup('lookup_plain', True, _PLAIN_SCHEMA),
    )
    with pytest.warns(AnthropicLossyStrictSchemaWarning) as record:
        if streamed:
            async with agent.run_stream('Reply briefly.') as result:
                output = await result.get_output()
        else:
            output = (await agent.run('Reply briefly.')).output

    assert output == 'done'
    assert [str(w.message) for w in record] == [
        "Tool 'lookup_order': the schema keywords `pattern` were removed or moved into the description by "
        "Anthropic's strict-schema transformation, so the model may not enforce them.",
        "Tool 'lookup_invoice': the schema keywords `minLength`, `pattern` were removed or moved into the "
        "description by Anthropic's strict-schema transformation, so the model may not enforce them.",
    ]
    assert request_capture.body('/v1/messages')['tools'] == [
        {
            'name': name,
            'description': 'Look up an order',
            'input_schema': transform_schema(schema),
            'strict': True,
        }
        for name, schema in [
            ('lookup_order', _ORDER_SCHEMA),
            ('lookup_invoice', _INVOICE_SCHEMA),
            ('lookup_plain', _PLAIN_SCHEMA),
        ]
    ]


@pytest.mark.parametrize('client_name', ['bedrock', 'vertex'])
async def test_warning_names_a_lossy_tool_on_a_cloud_client(
    allow_model_requests: None, request_capture: RequestCapture, client_name: str
):
    """The warning fires for the clients whose profile has the plain Anthropic transformer, not the Claude API one.

    A mock transport rather than a recording: the claim is the warning, and the response is a stub.
    """
    http_client = _mock_client(request_capture)
    client = {
        'bedrock': lambda: AsyncAnthropicBedrock(api_key='x', aws_region='us-east-1', http_client=http_client),
        'vertex': lambda: AsyncAnthropicVertex(
            project_id='p', region='us-east5', access_token='x', http_client=http_client
        ),
    }[client_name]()
    model = AnthropicModel('claude-sonnet-5-5', provider=AnthropicProvider(anthropic_client=client))
    agent = Agent(
        model,
        toolsets=[ExternalToolset([_lookup('lookup_order', True)])],
        output_type=[str, DeferredToolRequests],
        model_settings={'max_tokens': 256},
    )
    with pytest.warns(AnthropicLossyStrictSchemaWarning, match="Tool 'lookup_order': .*`pattern`"):
        result = await agent.run('Reply briefly.')

    assert result.output == 'done'


class _Invoice(BaseModel):
    invoice_id: str = Field(pattern='^INV-[0-9]{6}$', min_length=10)


async def test_strict_output_tool_warns_in_a_run(allow_model_requests: None, request_capture: RequestCapture):
    """An output tool sent with `strict=True` warns in a run, like a function tool does.

    A mock transport rather than a recording: the claim is the warning and the output, and the response is a stub.
    """
    message: dict[str, JsonValue] = {
        **_MESSAGE,
        'content': [
            {'type': 'tool_use', 'id': 'toolu_1', 'name': 'final_result', 'input': {'invoice_id': 'INV-123456'}}
        ],
        'stop_reason': 'tool_use',
    }
    http_client = _mock_client(request_capture, message)
    model = AnthropicModel(
        'claude-sonnet-5-5',
        provider=AnthropicProvider(anthropic_client=AsyncAnthropic(api_key='x', http_client=http_client)),
    )
    agent = Agent(model, output_type=ToolOutput(_Invoice, strict=True), model_settings={'max_tokens': 256})
    with pytest.warns(AnthropicLossyStrictSchemaWarning, match="Tool 'final_result': .*`minLength`, `pattern`"):
        result = await agent.run('Reply briefly.')

    assert result.output == _Invoice(invoice_id='INV-123456')


async def test_default_output_mode_resolution_does_not_repeat_the_warning(
    allow_model_requests: None, request_capture: RequestCapture
):
    """A run that resolves the default output mode prepares the request twice, and the tool warns only once.

    The agent prepares the request once to resolve the mode, with warnings suppressed, and the model prepares it again
    to send it. The mode's own limit check counts the strict schemas, and that pass is silent too.

    A mock transport rather than a recording: the claim is how many warnings the run raises, and the response is a stub.
    """
    message: dict[str, JsonValue] = {
        **_MESSAGE,
        'content': [{'type': 'text', 'text': '{"invoice_id": "INV-123456"}'}],
    }
    http_client = _mock_client(request_capture, message)
    model = AnthropicModel(
        'claude-sonnet-5-5',
        provider=AnthropicProvider(anthropic_client=AsyncAnthropic(api_key='x', http_client=http_client)),
    )
    agent = Agent(
        model,
        toolsets=[ExternalToolset([_lookup('lookup_order', True)])],
        output_type=_Invoice,
        model_settings={'max_tokens': 256},
    )
    with pytest.warns(AnthropicLossyStrictSchemaWarning) as record:
        result = await agent.run('Reply briefly.')

    assert result.output == _Invoice(invoice_id='INV-123456')
    assert [str(w.message).split(':')[0] for w in record] == ["Tool 'lookup_order'"]


@pytest.mark.parametrize('transformer', [None, InlineDefsJsonSchemaTransformer], ids=['none', 'not-anthropic'])
async def test_no_warning_when_the_profile_has_no_anthropic_transformer(
    allow_model_requests: None,
    request_capture: RequestCapture,
    transformer: type[InlineDefsJsonSchemaTransformer] | None,
):
    """A profile whose `json_schema_transformer` isn't an Anthropic one transforms nothing, so nothing is reported.

    A mock transport rather than a recording: what matters is that the request goes out without a warning.
    """
    http_client = _mock_client(request_capture)
    agent = _agent(
        http_client, _lookup('lookup_order', True), profile=ModelProfile(json_schema_transformer=transformer)
    )
    with warnings.catch_warnings():
        warnings.simplefilter('error')
        result = await agent.run('Reply briefly.')

    assert result.output == 'done'
    assert len(request_capture.bodies('/v1/messages')) == 1


def test_warning_names_a_strict_output_tool():
    """An output tool sent with `strict=True` warns like a function tool.

    Unit (not VCR): the warning comes before any request, so a recording adds nothing.
    """
    parameters = ModelRequestParameters(output_mode='tool', output_tools=[_lookup('final_result', True)])
    with pytest.warns(AnthropicLossyStrictSchemaWarning, match="Tool 'final_result': .*`pattern`"):
        customized = _prepare(_model(), parameters)
    assert customized.output_tools[0].parameters_json_schema == transform_schema(_ORDER_SCHEMA)


def test_no_warning_when_strict_is_not_sent():
    """A tool goes out without `strict` when the model has no structured output, so nothing is lost to report.

    Unit (not VCR): the warning is raised while the request parameters are prepared, before any request is sent.
    """
    model = AnthropicModel(
        'claude-sonnet-5-5',
        provider=AnthropicProvider(api_key='test'),
        profile=ModelProfile(supports_json_schema_output=False),
    )
    with warnings.catch_warnings():
        warnings.simplefilter('error')
        _prepare(model, ModelRequestParameters(function_tools=[_lookup('lookup', True)]))


@pytest.mark.parametrize('case', ['strict-unset', 'strict-false', 'native-output'])
def test_no_warning_unless_the_tool_asks_for_strict(case: str):
    """Strictness a model or profile forces isn't the user's choice.

    Unit (not VCR): what's checked is that no warning is raised while the request parameters are prepared.
    """
    parameters = {
        'strict-unset': ModelRequestParameters(function_tools=[_lookup('lookup', None)]),
        'strict-false': ModelRequestParameters(function_tools=[_lookup('lookup', False)]),
        'native-output': ModelRequestParameters(
            output_mode='native', output_object=OutputObjectDefinition(json_schema=_ORDER_SCHEMA, strict=True)
        ),
    }[case]
    with warnings.catch_warnings():
        warnings.simplefilter('error')
        _prepare(_model(), parameters)


@pytest.mark.parametrize(
    ('schema', 'expected_warning'),
    [
        pytest.param(
            {'type': 'object', 'properties': {'default': {'type': 'string', 'pattern': '^ORD-[0-9]{6}$'}}},
            "Tool 'lookup': .*`pattern`",
            id='argument-named-default',
        ),
        pytest.param(
            {'type': 'object', 'properties': {'limit': {'type': 'integer', 'default': 10}}}, None, id='default-value'
        ),
        pytest.param(
            {'type': 'object', 'properties': {'name': {'type': 'string', 'examples': ['a']}}}, None, id='examples'
        ),
        pytest.param(
            {'type': 'object', 'properties': {'old': {'type': 'string', 'deprecated': True}}}, None, id='deprecated'
        ),
        pytest.param(_DISCRIMINATED_UNION_SCHEMA, None, id='discriminated-union'),
        pytest.param(
            {'type': 'object', 'properties': {'kind': {'type': 'string', 'enum': ['cat', 'dog']}}},
            None,
            id='type-beside-enum',
        ),
        pytest.param(
            {
                'type': 'object',
                'properties': {'home': {'$ref': '#/$defs/Address', 'description': 'Home address'}},
                'required': ['home'],
                '$defs': {
                    'Address': {'type': 'object', 'properties': {'city': {'type': 'string'}}, 'required': ['city']}
                },
            },
            None,
            id='description-beside-ref',
        ),
    ],
)
def test_non_constraint_keywords_do_not_warn(schema: JsonSchema, expected_warning: str | None):
    """Keywords that annotate a schema aren't constraints, but an argument named `default` keeps its constraints.

    A `oneOf` the SDK rewrites as an `anyOf` of the same members keeps what it says, and a `type` it drops beside a
    literal `enum` or `const` leaves the user nothing to change.

    Unit (not VCR): the warning is raised while the request parameters are prepared, before any request is sent.
    """
    parameters = ModelRequestParameters(function_tools=[_lookup('lookup', True, schema)])
    if expected_warning is None:
        with warnings.catch_warnings():
            warnings.simplefilter('error')
            _prepare(_model(), parameters)
    else:
        with pytest.warns(AnthropicLossyStrictSchemaWarning, match=expected_warning):
            _prepare(_model(), parameters)


@pytest.mark.parametrize(
    ('schema', 'expected_warning'),
    [
        pytest.param(
            {'anyOf': [{'type': 'string'}, {'type': 'integer'}], 'additionalProperties': {'type': 'string'}},
            "Tool 'lookup': .*`additionalProperties`",
            id='additional-properties-beside-any-of',
        ),
        pytest.param(
            {
                'anyOf': [{'type': 'string'}, {'type': 'integer'}, {'type': 'boolean'}],
                'oneOf': [{'type': 'string'}, {'type': 'integer'}],
            },
            "Tool 'lookup': .*`oneOf`",
            id='one-of-beside-any-of',
        ),
        pytest.param(
            {'type': 'array', 'items': {'type': 'string'}, 'minItems': 2},
            "Tool 'lookup': .*`minItems`",
            id='min-items-above-one',
        ),
        pytest.param(
            {'type': 'object', 'properties': {'x': {'type': 'string', 'format': 'x-custom'}}},
            "Tool 'lookup': .*`format`",
            id='unsupported-format',
        ),
    ],
)
def test_lost_keyword_is_reported(schema: JsonSchema, expected_warning: str):
    """A keyword the SDK moves into the description or drops is reported.

    The SDK replaces only an object's `additionalProperties` and rewrites `oneOf` only without an `anyOf`, so their
    loss elsewhere is reported, as is that of `minItems` above 1 and of an unsupported string `format`.

    Unit (not VCR): the warning is raised while the request parameters are prepared, before any request is sent.
    """
    parameters = ModelRequestParameters(function_tools=[_lookup('lookup', True, schema)])
    with pytest.warns(AnthropicLossyStrictSchemaWarning, match=expected_warning):
        _prepare(_model(), parameters)


def test_warning_is_kept_out_of_the_warning_registry_and_raised_once_per_tool():
    """Tools and keywords from a client don't fill the module's warning registry, and each warns once.

    `warnings.warn` keeps every distinct message in the registry of the module that raised it, for the life of the
    process, which a client submitting tools with ever-changing names would grow without bound.

    Unit (not VCR): the warning is raised while the request parameters are prepared, before any request is sent.
    """
    before = len(getattr(strict_schema_warning, '__warningregistry__', {}))
    model = _model()

    def prepare(*names: str) -> None:
        tools = [_lookup(name, True) for name in names]
        _prepare(model, ModelRequestParameters(function_tools=tools))

    with pytest.warns(AnthropicLossyStrictSchemaWarning) as record:
        warnings.simplefilter('default')
        prepare(*(f'lookup_{index}' for index in range(20)))
        prepare('lookup_0', 'lookup_1')

    assert len(record) == 20
    assert len(getattr(strict_schema_warning, '__warningregistry__', {})) == before


def test_registry_stays_bounded_and_each_tool_still_warns():
    """Past its limit the registry is cleared, so a client submitting many distinct tools can't grow it.

    A tool warned about before the clear warns again after it, so the clear is what the test pins.

    Unit (not VCR): the warning function is called directly, since a request with this many strict tools is over
    Anthropic's strict tool limit.
    """
    limit = strict_schema_warning._REGISTRY_LIMIT  # pyright: ignore[reportPrivateUsage]
    names = [f'lookup_{index}' for index in range(limit + 10)]
    with pytest.warns(AnthropicLossyStrictSchemaWarning) as record:
        warnings.simplefilter('default')
        for name in names:
            strict_schema_warning.warn_lossy_strict_tool(name, ('pattern',))
        assert len(strict_schema_warning._REGISTRY) <= limit  # pyright: ignore[reportPrivateUsage]
        strict_schema_warning.warn_lossy_strict_tool('lookup_0', ('pattern',))

    assert len(record) == len(names) + 1


def test_warning_clips_a_tool_name_and_keywords_a_client_submits():
    """The warning keeps a bounded amount of a client's text, however long its tool name and schema keys are.

    Unit (not VCR): the warning is raised while the request parameters are prepared, before any request is sent.
    """
    schema: JsonSchema = {'type': 'object', 'properties': {'id': {'type': 'string', 'x' * 10_000: 1}}}
    parameters = ModelRequestParameters(function_tools=[_lookup('n' * 10_000, True, schema)])
    with pytest.warns(AnthropicLossyStrictSchemaWarning) as record:
        _prepare(_model(), parameters)
    assert len(str(record[0].message)) < 1_000


async def test_only_the_tools_tool_choice_keeps_warn(allow_model_requests: None, request_capture: RequestCapture):
    """A tool that `tool_choice` leaves out of the request isn't sent, so it doesn't warn.

    A mock transport rather than a recording: the response is a stub, and `request_capture` records what goes out.
    """
    http_client = _mock_client(request_capture)
    agent = _agent(http_client, _lookup('kept', True), _lookup('excluded', True))
    with pytest.warns(AnthropicLossyStrictSchemaWarning) as record:
        await agent.run('Reply briefly.', model_settings={'tool_choice': ToolOrOutput(function_tools=['kept'])})

    assert [str(w.message).split(':')[0] for w in record] == ["Tool 'kept'"]
    tools = request_capture.body('/v1/messages')['tools']
    assert isinstance(tools, list)
    assert [tool['name'] for tool in tools if isinstance(tool, dict)] == ['kept']


def test_tool_choice_none_still_declares_the_tools_so_they_warn():
    """`tool_choice='none'` stops the model calling a tool but still declares it, with its strict schema.

    Unit (not VCR): the warning is raised while the request parameters are prepared, before any request is sent.
    """
    parameters = ModelRequestParameters(function_tools=[_lookup('lookup_none', True)])
    with pytest.warns(AnthropicLossyStrictSchemaWarning, match="Tool 'lookup_none'"):
        _model().prepare_request({'tool_choice': 'none'}, parameters)


def test_warning_is_filterable_by_class():
    """The warning is a public class, so a filter on it silences it without touching other `UserWarning`s.

    Unit (not VCR): the warning is raised while the request parameters are prepared, before any request is sent.
    """
    parameters = ModelRequestParameters(function_tools=[_lookup('lookup_class', True)])
    with warnings.catch_warnings():
        warnings.simplefilter('error', UserWarning)
        warnings.simplefilter('ignore', AnthropicLossyStrictSchemaWarning)
        _prepare(_model(), parameters)


def test_a_withheld_tool_does_not_warn():
    """A tool the request doesn't declare, such as one withheld for tool search, isn't sent, so it doesn't warn.

    Unit (not VCR): the warning is raised while the request parameters are prepared, before any request is sent.
    """
    tool = _lookup('lookup_withheld', True)
    parameters = ModelRequestParameters(function_tools=[tool], tool_visibility={'lookup_withheld': 'withheld'})
    with warnings.catch_warnings():
        warnings.simplefilter('error')
        _prepare(_model(), parameters)


def test_warning_follows_the_warning_filters():
    """The `error` filter raises the warning every time, and `pytest.warns` sees it again after a warning once.

    Unit (not VCR): the warning is raised while the request parameters are prepared, before any request is sent.
    """
    parameters = ModelRequestParameters(function_tools=[_lookup('lookup_filtered', True)])
    model = _model()

    with warnings.catch_warnings():
        warnings.simplefilter('error')
        for _ in range(2):
            with pytest.raises(AnthropicLossyStrictSchemaWarning, match="Tool 'lookup_filtered'"):
                _prepare(model, parameters)

    for _ in range(2):
        with pytest.warns(AnthropicLossyStrictSchemaWarning, match="Tool 'lookup_filtered'"):
            _prepare(model, parameters)


def test_dict_field_raises_only_its_own_warning():
    """A `dict` field is reported by the transformer's dict warning, not again as a removed `additionalProperties`.

    Unit (not VCR): the warnings are raised while the request parameters are prepared, before any request is sent.
    """
    schema: JsonSchema = {
        'type': 'object',
        'properties': {'mapping': {'type': 'object', 'additionalProperties': {'type': 'string'}}},
    }
    parameters = ModelRequestParameters(function_tools=[_lookup('lookup', True, schema)])
    with pytest.warns(UserWarning, match='`dict` fields are not supported') as record:
        _prepare(_model(), parameters)
    assert len(record) == 1


def test_moved_definitions_keep_their_removed_keywords():
    """A keyword lost inside a draft-07 `definitions` entry the Claude API transformer moves under `$defs` is reported.

    Unit (not VCR): the warning is raised while the request parameters are prepared, before any request is sent.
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
    parameters = ModelRequestParameters(function_tools=[_lookup('lookup', True, schema)])
    with pytest.warns(AnthropicLossyStrictSchemaWarning, match="Tool 'lookup': .*`pattern`"):
        customized = _prepare(_model(), parameters)
    assert '$defs' in customized.function_tools[0].parameters_json_schema


def test_warning_escapes_control_characters_in_keywords():
    """A schema key with a newline can't forge a second line in the warning.

    Unit (not VCR): the warning is raised while the request parameters are prepared, before any request is sent.
    """
    schema: JsonSchema = {'type': 'object', 'properties': {'id': {'type': 'string', 'x\nforged': 1}}}
    parameters = ModelRequestParameters(function_tools=[_lookup('lookup', True, schema)])
    with pytest.warns(AnthropicLossyStrictSchemaWarning, match=r'`x\\nforged`') as record:
        _prepare(_model(), parameters)
    assert all('\n' not in str(w.message) for w in record)


@pytest.mark.parametrize(
    ('before', 'after', 'removed'),
    [
        pytest.param({'enum': ['a', 'b']}, {'enum': ['a']}, {'enum'}, id='shorter-list'),
        pytest.param({'enum': ['a', 'b']}, {'enum': 'a'}, {'enum'}, id='list-replaced'),
        pytest.param({'enum': ['a', 'b']}, {'enum': ['a', 'c']}, {'enum'}, id='list-item-changed'),
        pytest.param({'enum': ['a', 'b']}, {'enum': ['b', 'a']}, {'enum'}, id='list-reordered'),
        pytest.param({'items': {'type': 'string'}}, {'items': 'string'}, {'items'}, id='schema-replaced'),
        pytest.param({'minimum': 1}, {'minimum': 2}, {'minimum'}, id='value-changed'),
        pytest.param({'pattern': 'a'}, {'pattern': 'ab'}, {'pattern'}, id='text-changed'),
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


def test_removed_keywords_compares_each_list_item_once(monkeypatch: pytest.MonkeyPatch):
    """A list a client submits costs one comparison per item, however many items lose a keyword.

    A unit test of the comparison: counting calls at two sizes shows the cost is linear without timing it.
    """
    calls = 0

    def counted(before: JsonValue, after: JsonValue, keyword: str, *, name_map: bool = False) -> set[str]:
        nonlocal calls
        calls += 1
        return original(before, after, keyword, name_map=name_map)

    original = _removed_keywords
    monkeypatch.setattr('pydantic_ai.providers.anthropic._removed_keywords', counted)

    def calls_for(size: int) -> int:
        nonlocal calls
        calls = 0
        before: dict[str, JsonValue] = {'anyOf': [{'type': 'string', 'pattern': str(i)} for i in range(size)]}
        after: dict[str, JsonValue] = {'anyOf': [{'type': 'string'} for _ in range(size)]}
        assert counted(before, after, 'schema') == {'pattern'}
        return calls

    small, large = calls_for(100), calls_for(200)
    assert large - small == 200


@pytest.mark.parametrize(
    ('before', 'after', 'expected'),
    [
        pytest.param({'type': 'string', 'enum': ['a']}, {'enum': ['a']}, set[str](), id='type-dropped-beside-enum'),
        pytest.param({'type': 'string', 'const': 'a'}, {'const': 'a'}, set[str](), id='type-dropped-beside-const'),
        pytest.param(
            {'type': 'string', 'enum': ['a'], 'anyOf': [{'type': 'string'}]},
            {'enum': ['a'], 'anyOf': [{'type': 'string'}]},
            set[str](),
            id='type-dropped-beside-enum-and-any-of',
        ),
        pytest.param({'type': 'string', 'enum': ['a']}, {'enum': ['b']}, {'enum'}, id='enum-changed'),
        pytest.param({'type': 'string', 'pattern': '^a$'}, {'description': 'x'}, {'type', 'pattern'}, id='no-literal'),
    ],
)
def test_removed_keywords_type_beside_literals(before: JsonValue, after: JsonValue, expected: set[str]):
    """A `type` the SDK drops beside a primitive `enum` or `const` isn't reported: 1.x drops it beside an `anyOf`, and
    2.x everywhere.

    Unit (not VCR): runs on the locked SDK too, whose `transform_schema()` keeps the `type` elsewhere.
    """
    assert _removed_keywords(before, after, 'schema') == expected


@pytest.mark.parametrize(
    ('before', 'after', 'expected'),
    [
        pytest.param(
            {'type': 'string', 'enum': ['1', '2']},
            {'enum': ['1', '2']},
            {'type': 'string', 'enum': ['1', '2']},
            id='beside-enum',
        ),
        pytest.param(
            {'type': 'string', 'const': 'a'}, {'const': 'a'}, {'const': 'a', 'type': 'string'}, id='beside-const'
        ),
        pytest.param(
            {'properties': {'x': {'anyOf': [{'type': 'string', 'enum': ['a']}, {'type': 'null'}]}}},
            {'properties': {'x': {'anyOf': [{'enum': ['a']}, {'type': 'null'}]}}},
            {'properties': {'x': {'anyOf': [{'enum': ['a'], 'type': 'string'}, {'type': 'null'}]}}},
            id='nested',
        ),
        pytest.param(
            {'oneOf': [{'type': 'string', 'enum': ['a']}, {'type': 'integer', 'enum': [1]}]},
            {'anyOf': [{'enum': ['a']}, {'enum': [1]}]},
            {'anyOf': [{'enum': ['a'], 'type': 'string'}, {'enum': [1], 'type': 'integer'}]},
            id='one-of-as-any-of',
        ),
        pytest.param(
            {'type': 'string', 'enum': ['a'], 'anyOf': [{'type': 'string'}]},
            {'enum': ['a'], 'anyOf': [{'type': 'string'}]},
            {'enum': ['a'], 'anyOf': [{'type': 'string'}]},
            id='beside-any-of',
        ),
        pytest.param(
            {'type': 'string', 'enum': ['a'], 'allOf': [{'type': 'string'}]},
            {'enum': ['a'], 'allOf': [{'type': 'string'}]},
            {'enum': ['a'], 'allOf': [{'type': 'string'}]},
            id='beside-all-of',
        ),
        pytest.param({'enum': ['a', 1]}, {'enum': ['a', 1]}, {'enum': ['a', 1]}, id='untyped'),
        pytest.param(
            {'properties': {'oneOf': {'type': 'string', 'enum': ['1']}, 'type': {'type': 'string', 'enum': ['2']}}},
            {'properties': {'oneOf': {'enum': ['1']}, 'type': {'enum': ['2']}}},
            {'properties': {'oneOf': {'enum': ['1'], 'type': 'string'}, 'type': {'enum': ['2'], 'type': 'string'}}},
            id='property-names',
        ),
        pytest.param(
            {'type': None, 'enum': ['1', '2']},
            {'enum': ['1', '2']},
            {'enum': ['1', '2']},
            id='type-none',
        ),
        pytest.param(
            {'type': 'object', 'enum': ['1']},
            {'enum': ['1']},
            {'enum': ['1']},
            id='type-object',
        ),
        pytest.param(
            {'type': 'array', 'enum': ['1']},
            {'enum': ['1']},
            {'enum': ['1']},
            id='type-array',
        ),
        pytest.param(
            {'anyOf': None, 'oneOf': [{'type': 'string', 'enum': ['a']}]},
            {'anyOf': [{'enum': ['a']}]},
            {'anyOf': [{'enum': ['a'], 'type': 'string'}]},
            id='one-of-with-any-of-none',
        ),
        pytest.param(
            {'anyOf': [{'enum': ['a']}], 'oneOf': [{'type': 'integer', 'enum': [1]}]},
            {'anyOf': [{'enum': ['a']}]},
            {'anyOf': [{'enum': ['a']}]},
            id='one-of-beside-any-of-list',
        ),
        pytest.param(
            {'type': ['string', 'null'], 'enum': ['1', None]},
            {'enum': ['1', None]},
            {'enum': ['1', None]},
            id='list-type',
        ),
        pytest.param(
            {'type': 'null', 'const': None},
            {'const': None},
            {'const': None, 'type': 'null'},
            id='const-null',
        ),
        pytest.param(
            {'type': 'number', 'const': 0.5},
            {'const': 0.5},
            {'const': 0.5, 'type': 'number'},
            id='number',
        ),
        pytest.param(
            {'type': 'boolean', 'const': True},
            {'const': True},
            {'const': True, 'type': 'boolean'},
            id='boolean',
        ),
    ],
)
def test_restore_literal_types(before: JsonValue, after: JsonValue, expected: JsonValue):
    """The `type` SDK 2.x drops beside an `enum` or `const` goes back where 1.x keeps it.

    Unit (not VCR): runs on the locked SDK too, whose `transform_schema()` keeps the `type`.
    """
    _restore_literal_types(before, after)
    assert after == expected


def _drop_literal_types(node: JsonValue) -> JsonValue:
    """Recursively strip `type` beside `enum`/`const`, simulating `anthropic` 2.x `transform_schema()`."""
    if isinstance(node, dict):
        result: dict[str, JsonValue] = {key: _drop_literal_types(value) for key, value in node.items()}
        if 'enum' in result or 'const' in result:
            result.pop('type', None)
        return result
    if isinstance(node, list):
        return [_drop_literal_types(item) for item in node]
    return node


def _simulate_sdk_2x_transform_schema(monkeypatch: pytest.MonkeyPatch) -> None:
    def fake_transform_schema(schema: JsonSchema) -> dict[str, JsonValue]:
        transformed = transform_schema(schema)
        dropped = _drop_literal_types(transformed)
        assert isinstance(dropped, dict)
        return dropped

    monkeypatch.setattr('anthropic.transform_schema', fake_transform_schema)


def test_walk_restores_literal_types_under_simulated_sdk_2x(monkeypatch: pytest.MonkeyPatch):
    """`AnthropicJsonSchemaTransformer.walk()` invokes `_restore_literal_types` when `transform_schema()` drops `type`.

    Unit (not VCR): simulates SDK 2.x's literal-type drop on the locked 1.x SDK so the call site is guarded on both.
    """
    _simulate_sdk_2x_transform_schema(monkeypatch)
    schema: JsonSchema = {
        'type': 'object',
        'properties': {
            'device_class': {'anyOf': [{'type': 'string', 'enum': ['1', '2', '3']}, {'type': 'null'}]},
            'kind': {'type': 'string', 'const': 'a'},
        },
        'required': ['device_class', 'kind'],
    }
    transformed = AnthropicJsonSchemaTransformer(schema, strict=True).walk()
    assert transformed == snapshot(
        {
            'type': 'object',
            'properties': {
                'device_class': {'anyOf': [{'enum': ['1', '2', '3'], 'type': 'string'}, {'type': 'null'}]},
                'kind': {'enum': ['a'], 'type': 'string'},
            },
            'additionalProperties': False,
            'required': ['device_class', 'kind'],
        }
    )


@pytest.mark.parametrize(
    'client_factory',
    [
        pytest.param(lambda: AsyncAnthropic(api_key='test'), id='plain'),
        pytest.param(lambda: AsyncAnthropicBedrock(api_key='x', aws_region='us-east-1'), id='bedrock'),
        pytest.param(
            lambda: AsyncAnthropicVertex(project_id='p', region='us-east5', access_token='x'),
            id='vertex',
        ),
    ],
)
def test_prepare_request_preserves_literal_type_under_simulated_sdk_2x(
    monkeypatch: pytest.MonkeyPatch,
    client_factory: Callable[[], AsyncAnthropic | AsyncAnthropicBedrock | AsyncAnthropicVertex],
):
    """`AnthropicModel.prepare_request()` preserves `type` beside `enum` in strict tools and `NativeOutput` across clients.

    Unit (not VCR): simulates SDK 2.x's literal-type drop on the locked 1.x SDK.
    """
    _simulate_sdk_2x_transform_schema(monkeypatch)
    model = AnthropicModel('claude-sonnet-5-5', provider=AnthropicProvider(anthropic_client=client_factory()))
    schema: JsonSchema = {
        'type': 'object',
        'properties': {'device_class': {'anyOf': [{'type': 'string', 'enum': ['1', '2', '3']}, {'type': 'null'}]}},
        'required': ['device_class'],
    }
    prepared = _prepare(
        model,
        ModelRequestParameters(
            function_tools=[_lookup('classify', True, schema)],
            output_mode='native',
            output_object=OutputObjectDefinition(json_schema=schema, strict=True),
        ),
    )
    assert prepared.output_object is not None
    expected_schema = snapshot(
        {
            'type': 'object',
            'properties': {'device_class': {'anyOf': [{'enum': ['1', '2', '3'], 'type': 'string'}, {'type': 'null'}]}},
            'additionalProperties': False,
            'required': ['device_class'],
        }
    )
    assert prepared.function_tools[0].parameters_json_schema == expected_schema
    assert prepared.output_object.json_schema == expected_schema
