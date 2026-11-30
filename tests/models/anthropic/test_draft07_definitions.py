"""Strict Anthropic tools whose schemas keep their subschemas under draft-07 `definitions`.

zod v4, through the MCP TypeScript SDK, keeps recursive subschemas there, so such schemas reach tool definitions
from outside Pydantic AI. Anthropic's `transform_schema()` keeps only `$defs`.
"""

from __future__ import annotations as _annotations

from typing import Any

import pytest

from pydantic_ai import Agent, DeferredToolRequests, ExternalToolset, ToolCallPart, ToolDefinition

from ..._inline_snapshot import snapshot
from ...conftest import IsStr, RequestCapture, try_import
from ..conftest import AnthropicModelFactory

with try_import() as imports_successful:
    import anthropic  # pyright: ignore[reportUnusedImport]  # noqa: F401

pytestmark = [
    pytest.mark.skipif(not imports_successful(), reason='anthropic not installed'),
    pytest.mark.vcr,
]

_TREE: dict[str, Any] = {
    'type': 'object',
    'properties': {'root': {'$ref': '#/definitions/Node'}},
    'required': ['root'],
    'definitions': {
        'Node': {
            'type': 'object',
            'properties': {
                'name': {'type': 'string'},
                'children': {'type': 'array', 'items': {'$ref': '#/definitions/Node'}},
            },
            'required': ['name', 'children'],
        }
    },
}


async def test_strict_tool_with_draft07_definitions(
    allow_model_requests: None, anthropic_model: AnthropicModelFactory, request_capture: RequestCapture
):
    """A strict tool's draft-07 `definitions` go out under `$defs`, where its `$ref`s resolve.

    The model then fills in the recursive field as the schema describes it.
    """
    tool = ToolDefinition(name='save_tree', description='Save a tree.', parameters_json_schema=_TREE, strict=True)
    agent = Agent(
        anthropic_model('claude-haiku-4-5', capture=True),
        toolsets=[ExternalToolset([tool])],
        output_type=[str, DeferredToolRequests],
    )

    result = await agent.run('Save a tree whose root is named "a", with one child named "b" that has no children.')

    assert request_capture.body('/v1/messages')['tools'] == snapshot(
        [
            {
                'name': 'save_tree',
                'description': 'Save a tree.',
                'input_schema': {
                    '$defs': {
                        'Node': {
                            'type': 'object',
                            'properties': {
                                'name': {'type': 'string'},
                                'children': {'type': 'array', 'items': {'$ref': '#/$defs/Node'}},
                            },
                            'additionalProperties': False,
                            'required': ['name', 'children'],
                        }
                    },
                    'type': 'object',
                    'properties': {'root': {'$ref': '#/$defs/Node'}},
                    'additionalProperties': False,
                    'required': ['root'],
                },
                'strict': True,
            }
        ]
    )
    assert isinstance(result.output, DeferredToolRequests)
    assert result.output.calls == snapshot(
        [
            ToolCallPart(
                tool_name='save_tree',
                args={'root': {'name': 'a', 'children': [{'name': 'b', 'children': []}]}},
                tool_call_id=IsStr(),
            )
        ]
    )
