"""Anthropic `tool_choice` on a request whose only tools are native ones."""

from __future__ import annotations as _annotations

import pytest

from pydantic_ai import Agent, NativeToolCallPart
from pydantic_ai.capabilities import NativeTool
from pydantic_ai.native_tools import WebSearchTool

from ..._inline_snapshot import snapshot
from ...conftest import RequestCapture, try_import
from ..conftest import AnthropicModelFactory

with try_import() as imports_successful:
    from pydantic_ai.models.anthropic import AnthropicModel

pytestmark = [
    pytest.mark.skipif(not imports_successful(), reason='anthropic not installed'),
    pytest.mark.vcr,
]


async def test_anthropic_tool_choice_none_does_not_stop_native_tools(
    allow_model_requests: None, anthropic_model: AnthropicModelFactory, request_capture: RequestCapture
):
    """With only native tools, Anthropic is sent no `tool_choice`, so `'none'` doesn't stop web search."""
    m: AnthropicModel = anthropic_model('claude-sonnet-5-5', capture=True)
    agent = Agent(m, capabilities=[NativeTool(WebSearchTool())])

    result = await agent.run(
        'Search the web for the latest stable Python release.', model_settings={'tool_choice': 'none'}
    )

    request = request_capture.body('/v1/messages')
    assert 'tool_choice' not in request
    assert [
        part.tool_name
        for message in result.all_messages()
        for part in message.parts
        if isinstance(part, NativeToolCallPart)
    ] == snapshot(['code_execution', 'web_search', 'code_execution', 'code_execution'])
