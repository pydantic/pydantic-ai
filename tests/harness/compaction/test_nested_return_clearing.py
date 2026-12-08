"""Clearing a `run_code` result also clears the nested returns `CodeMode` keeps in its metadata (#16758)."""

from __future__ import annotations

from typing import Any

import pytest

from pydantic_ai import Agent
from pydantic_ai.capabilities import AbstractCapability
from pydantic_ai.messages import (
    ModelMessage,
    ModelMessagesTypeAdapter,
    ModelRequest,
    ModelResponse,
    TextPart,
    ToolCallPart,
    ToolReturnPart,
    ToolSearchReturnPart,
)
from pydantic_ai.models.function import AgentInfo, FunctionModel
from pydantic_ai_harness import CodeMode, PruneToolResults
from pydantic_ai_harness.compaction import ClearToolResults
from pydantic_ai_harness.compaction._shared import cleared_return
from tests.function_model_prefix import COMPACTION_REWRITES_HISTORY

BLOB = 'A' * 2_000
CODE = 'total = 0\nfor i in range(2):\n    total += len(await read_blob(i=i))\nprint(f"read {total} bytes")\n'


def _agent(responses: list[ModelResponse], *capabilities: AbstractCapability[None]) -> Agent[None, str]:
    def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        return responses.pop(0)

    agent = Agent(FunctionModel(respond), deps_type=type(None), capabilities=[CodeMode(), *capabilities])

    @agent.tool_plain
    def read_blob(i: int) -> str:
        """Return a large blob."""
        return BLOB

    return agent


def _run_code(code: str = CODE, tool_call_id: str = 'rc') -> ModelResponse:
    return ModelResponse(parts=[ToolCallPart('run_code', {'code': code}, tool_call_id=tool_call_id)])


def _run_code_return(messages: list[ModelMessage]) -> ToolReturnPart:
    return next(
        part
        for message in messages
        if isinstance(message, ModelRequest)
        for part in message.parts
        if isinstance(part, ToolReturnPart) and part.tool_call_id == 'rc'
    )


def _nested_contents(part: ToolReturnPart) -> list[object]:
    metadata: dict[str, dict[str, Any]] = part.metadata
    return [
        nested.content if isinstance(nested, ToolReturnPart) else nested['content']
        for nested in metadata['tool_returns'].values()
    ]


@pytest.mark.moves_cache_prefix(reason=COMPACTION_REWRITES_HISTORY)
@pytest.mark.parametrize('round_trip', [False, True])
async def test_clear_tool_results_clears_nested_returns(round_trip: bool) -> None:
    first = await _agent([_run_code(), ModelResponse(parts=[TextPart('done')])]).run('Read the blobs')
    history = first.all_messages()
    assert _nested_contents(_run_code_return(history)) == [BLOB, BLOB]
    if round_trip:
        history = ModelMessagesTypeAdapter.validate_json(ModelMessagesTypeAdapter.dump_json(history))

    agent = _agent([ModelResponse(parts=[TextPart('again')])], ClearToolResults(max_messages=1, keep_pairs=0))
    result = await agent.run('Again', message_history=history)

    cleared = _run_code_return(result.all_messages())
    assert cleared.content == '[tool result cleared]'
    assert _nested_contents(cleared) == ['[tool result cleared]', '[tool result cleared]']


@pytest.mark.moves_cache_prefix(reason=COMPACTION_REWRITES_HISTORY)
async def test_prune_tool_results_clears_nested_returns() -> None:
    prune = _run_code("await prune_tool_result(tool_call_id='rc', summary='read')", tool_call_id='prune')
    agent = _agent([_run_code(), prune, ModelResponse(parts=[TextPart('done')])], PruneToolResults())

    result = await agent.run('Read the blobs')

    pruned = _run_code_return(result.all_messages())
    assert pruned.content == '[tool result pruned] read'
    assert _nested_contents(pruned) == ['[tool result pruned] read', '[tool result pruned] read']


def test_cleared_return_keeps_nested_returns_it_cannot_clear() -> None:
    search = ToolSearchReturnPart(content={'discovered_tools': [{'name': 'alpha'}]}, tool_call_id='search')
    part = ToolReturnPart('run_code', 'ran', tool_call_id='rc', metadata={'tool_returns': {'search': search, 'odd': 1}})

    cleared = cleared_return(part, '[cleared]')

    assert cleared is not None and cleared.metadata is not None
    assert cleared.metadata['tool_returns'] == {'search': search, 'odd': 1}
