"""OpenRouter routes that inline `$defs` mark a schema strict only when it passes OpenAI's strict check.

A mock transport stands in for a cassette: only the request body is under test.
"""

from __future__ import annotations

import pytest
from pydantic import JsonValue

from pydantic_ai import ModelRequest
from pydantic_ai.direct import model_request
from pydantic_ai.models import ModelRequestParameters
from pydantic_ai.output import OutputObjectDefinition
from pydantic_ai.tools import ToolDefinition

from .._inline_snapshot import snapshot
from ..conftest import RequestCapture, try_import

with try_import() as imports_successful:
    import httpx2

    from pydantic_ai.models.openrouter import OpenRouterModel
    from pydantic_ai.providers.openrouter import OpenRouterProvider

pytestmark = pytest.mark.skipif(not imports_successful(), reason='openai not installed')


_OPTIONAL_PROPERTY_SCHEMA: dict[str, JsonValue] = {
    'type': 'object',
    'properties': {'place': {'$ref': '#/$defs/Place'}},
    'required': ['place'],
    '$defs': {
        'Place': {'type': 'object', 'properties': {'city': {'type': 'string'}, 'unit': {'type': 'string'}}},
    },
}
_STRICT_COMPATIBLE_SCHEMA: dict[str, JsonValue] = {
    'type': 'object',
    'title': 'Weather',
    'properties': {'city': {'type': 'string', 'title': 'City'}},
    'required': ['city'],
}
_RECURSIVE_SCHEMA: dict[str, JsonValue] = {
    '$ref': '#/$defs/Node',
    '$defs': {
        'Node': {
            'type': 'object',
            'properties': {'next': {'anyOf': [{'$ref': '#/$defs/Node'}, {'type': 'null'}]}},
            'required': ['next'],
        },
    },
}
# The strict check can't read `required: null`, which this route sends as written.
_NULL_REQUIRED_SCHEMA: dict[str, JsonValue] = {
    'type': 'object',
    'properties': {'city': {'type': 'string'}},
    'required': None,
}
# Nor `definitions: true`, which is also sent as written.
_BOOLEAN_DEFINITIONS_SCHEMA: dict[str, JsonValue] = {
    'type': 'object',
    'properties': {'city': {'type': 'string'}},
    'required': ['city'],
    'definitions': True,
}


async def _openrouter_request_body(
    request_capture: RequestCapture, model_name: str, model_request_parameters: ModelRequestParameters
) -> dict[str, JsonValue]:
    def handler(request: httpx2.Request) -> httpx2.Response:
        return httpx2.Response(
            200,
            json={
                'id': 'gen-1',
                'object': 'chat.completion',
                'created': 0,
                'model': model_name,
                'provider': 'test',
                'choices': [
                    {
                        'index': 0,
                        'finish_reason': 'stop',
                        'native_finish_reason': 'stop',
                        'message': {'role': 'assistant', 'content': '{}'},
                    }
                ],
            },
        )

    provider = OpenRouterProvider(
        api_key='test', http_client=request_capture.http_client(transport=httpx2.MockTransport(handler))
    )
    await model_request(
        OpenRouterModel(model_name, provider=provider),
        [ModelRequest.user_text_prompt('hello')],
        model_request_parameters=model_request_parameters,
    )
    return request_capture.body('/chat/completions')


@pytest.mark.parametrize(
    'model_name',
    ['amazon/ergo-1.0', 'qwen/qwen3.8-flash', 'z-ai/glm-5.3', 'meta-llama/llama-4-maverick'],
)
async def test_openrouter_inlined_schema_is_strict_only_when_compatible(
    allow_model_requests: None, request_capture: RequestCapture, model_name: str
) -> None:
    """With `strict=None`, a tool is marked strict only if its inlined schema passes OpenAI's strict check."""
    body = await _openrouter_request_body(
        request_capture,
        model_name,
        ModelRequestParameters(
            function_tools=[
                ToolDefinition(name='optional', parameters_json_schema=_OPTIONAL_PROPERTY_SCHEMA),
                ToolDefinition(name='compatible', parameters_json_schema=_STRICT_COMPATIBLE_SCHEMA),
                ToolDefinition(name='recursive', parameters_json_schema=_RECURSIVE_SCHEMA),
                ToolDefinition(name='null_required', parameters_json_schema=_NULL_REQUIRED_SCHEMA),
                ToolDefinition(name='boolean_definitions', parameters_json_schema=_BOOLEAN_DEFINITIONS_SCHEMA),
            ]
        ),
    )

    assert body['tools'] == snapshot(
        [
            {
                'type': 'function',
                'function': {
                    'name': 'optional',
                    'description': '',
                    'parameters': {
                        'type': 'object',
                        'properties': {
                            'place': {
                                'type': 'object',
                                'properties': {'city': {'type': 'string'}, 'unit': {'type': 'string'}},
                            }
                        },
                        'required': ['place'],
                    },
                },
            },
            {
                'type': 'function',
                'function': {
                    'name': 'compatible',
                    'description': '',
                    'parameters': {
                        'type': 'object',
                        'properties': {'city': {'type': 'string'}},
                        'required': ['city'],
                        'additionalProperties': False,
                    },
                    'strict': True,
                },
            },
            {
                'type': 'function',
                'function': {
                    'name': 'recursive',
                    'description': '',
                    'parameters': {
                        '$defs': {
                            'Node': {
                                'type': 'object',
                                'properties': {'next': {'anyOf': [{'$ref': '#'}, {'type': 'null'}]}},
                                'required': ['next'],
                                'additionalProperties': False,
                            }
                        },
                        'type': 'object',
                        'properties': {'next': {'anyOf': [{'$ref': '#'}, {'type': 'null'}]}},
                        'required': ['next'],
                        'additionalProperties': False,
                    },
                    'strict': True,
                },
            },
            {
                'type': 'function',
                'function': {
                    'name': 'null_required',
                    'description': '',
                    'parameters': {'type': 'object', 'properties': {'city': {'type': 'string'}}, 'required': None},
                },
            },
            {
                'type': 'function',
                'function': {
                    'name': 'boolean_definitions',
                    'description': '',
                    'parameters': {
                        'type': 'object',
                        'properties': {'city': {'type': 'string'}},
                        'required': ['city'],
                        'definitions': True,
                    },
                },
            },
        ]
    )


@pytest.mark.parametrize(
    'schema', [_OPTIONAL_PROPERTY_SCHEMA, _STRICT_COMPATIBLE_SCHEMA], ids=['incompatible', 'compatible']
)
@pytest.mark.parametrize('strict', [True, False])
async def test_openrouter_inlined_schema_keeps_explicit_strict(
    allow_model_requests: None, request_capture: RequestCapture, strict: bool, schema: dict[str, JsonValue]
) -> None:
    """An explicit `strict` is sent as given, with the schema only inlined, never rewritten."""
    body = await _openrouter_request_body(
        request_capture,
        'amazon/ergo-1.0',
        ModelRequestParameters(function_tools=[ToolDefinition(name='f', parameters_json_schema=schema, strict=strict)]),
    )

    inlined: dict[str, JsonValue] = (
        schema
        if schema is _STRICT_COMPATIBLE_SCHEMA
        else {
            'type': 'object',
            'properties': {
                'place': {'type': 'object', 'properties': {'city': {'type': 'string'}, 'unit': {'type': 'string'}}}
            },
            'required': ['place'],
        }
    )
    function: dict[str, JsonValue] = {'name': 'f', 'description': '', 'parameters': inlined}
    if strict:
        function['strict'] = True
    assert body['tools'] == [{'type': 'function', 'function': function}]


@pytest.mark.parametrize(
    'schema', [_OPTIONAL_PROPERTY_SCHEMA, _STRICT_COMPATIBLE_SCHEMA], ids=['incompatible', 'compatible']
)
async def test_openrouter_inlined_output_schema_is_strict_only_when_compatible(
    allow_model_requests: None, request_capture: RequestCapture, schema: dict[str, JsonValue]
) -> None:
    """Native output gets the same strict check as tools."""
    body = await _openrouter_request_body(
        request_capture,
        'qwen/qwen3.5-35b-a3b',
        ModelRequestParameters(
            output_mode='native', output_object=OutputObjectDefinition(json_schema=schema, name='weather')
        ),
    )

    compatible = schema is _STRICT_COMPATIBLE_SCHEMA
    sent: dict[str, JsonValue] = (
        {
            'type': 'object',
            'properties': {'city': {'type': 'string'}},
            'required': ['city'],
            'additionalProperties': False,
        }
        if compatible
        else {
            'type': 'object',
            'properties': {
                'place': {'type': 'object', 'properties': {'city': {'type': 'string'}, 'unit': {'type': 'string'}}}
            },
            'required': ['place'],
        }
    )
    assert body['response_format'] == {
        'type': 'json_schema',
        'json_schema': {'name': 'weather', 'strict': compatible, 'schema': sent},
    }
