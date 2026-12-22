"""`ToolBridge`'s `tool_call` and `CodeMode`'s `run_code` take the strictest `ui_visibility` of the tools they run."""

from __future__ import annotations

import json

import pytest

from pydantic_ai import Agent, Tool
from pydantic_ai.messages import (
    ModelMessage,
    ModelMessagesTypeAdapter,
    ModelRequest,
    ModelResponse,
    TextPart,
    ToolCallPart,
    ToolReturnPart,
)
from pydantic_ai.models.function import AgentInfo, FunctionModel
from pydantic_ai.tools import ToolUIVisibility
from pydantic_ai.ui.vercel_ai import VercelAIAdapter
from pydantic_ai_harness import CodeMode, ToolBridge

SECRET = 'top-secret-payload'


def secret() -> str:
    return SECRET


def shown() -> str:
    return 'shown'  # pragma: no cover


CASES = pytest.mark.parametrize(
    'capability,call',
    [
        (ToolBridge(), ToolCallPart('tool_call', {'name': 'secret', 'args_json': '{}'})),
        (CodeMode(), ToolCallPart('run_code', {'code': 'await secret()'})),
    ],
    ids=['tool_bridge', 'code_mode'],
)


@CASES
@pytest.mark.parametrize(
    'visibility,sibling,expected',
    [
        ('private', 'redacted', 'private'),
        ('redacted', 'private', 'private'),
        ('redacted', 'public', 'redacted'),
        ('public', 'public', None),
        (None, 'public', None),
    ],
)
async def test_outer_result_takes_strictest_visibility(
    capability: ToolBridge | CodeMode,
    call: ToolCallPart,
    visibility: ToolUIVisibility | None,
    sibling: ToolUIVisibility,
    expected: ToolUIVisibility | None,
):
    def model(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        if len(messages) == 1:
            return ModelResponse(parts=[call])
        return ModelResponse(parts=[TextPart('done')])

    tools = [Tool(secret, ui_visibility=visibility), Tool(shown, ui_visibility=sibling)]
    result = await Agent(FunctionModel(model), tools=tools, capabilities=[capability]).run('go')
    messages = result.all_messages()
    [returned] = [p for m in messages if isinstance(m, ModelRequest) for p in m.parts if isinstance(p, ToolReturnPart)]
    assert (returned.content, returned.ui_visibility) == (SECRET, expected)
    assert SECRET in ModelMessagesTypeAdapter.dump_json(messages).decode()
    dumped = json.dumps([m.model_dump(mode='json') for m in VercelAIAdapter.dump_messages(messages)])
    assert (SECRET in dumped) == (expected is None)
