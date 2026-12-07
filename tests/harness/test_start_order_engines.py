"""Features that would run durable units concurrently run them one at a time on an engine that identifies each
recorded unit by the order units start in (https://github.com/pydantic/pydantic-ai/issues/14500)."""

from __future__ import annotations

import asyncio
from pathlib import Path

import anyio
import pytest

from pydantic_ai import Agent
from pydantic_ai.capabilities import AbstractCapability, LocalWorkspace
from pydantic_ai.messages import ModelMessage, ModelResponse, TextPart, ToolCallPart
from pydantic_ai.models.function import AgentInfo, FunctionModel
from pydantic_ai_harness import BackgroundTools
from pydantic_ai_harness.guardrails import GuardrailResult, InputGuardrail
from tests.harness._recording_durability import RecordingDurability, StartOrderDurability


def _two_calls(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
    if len(messages) > 1:
        return ModelResponse(parts=[TextPart('done')])
    return ModelResponse(parts=[ToolCallPart('first', {}), ToolCallPart('second', {})])


def _agent(
    *capabilities: AbstractCapability[object], workspace: Path | None = None
) -> tuple[Agent[object, str], list[str]]:
    """An agent whose two tools log when they start and end, the first yielding in between."""
    log: list[str] = []
    agent = Agent(
        FunctionModel(_two_calls),
        name='start_order',
        capabilities=[*([LocalWorkspace(str(workspace))] if workspace else []), *capabilities],
    )

    @agent.tool_plain(metadata={'background': True})
    async def first() -> str:
        log.append('first started')
        await asyncio.sleep(0)
        log.append('first ended')
        return 'one'

    @agent.tool_plain
    async def second() -> str:
        log.append('second started')
        return 'two'

    return agent, log


@pytest.mark.parametrize('durability', [RecordingDurability, StartOrderDurability])
async def test_tools_run_one_at_a_time_with_a_workspace(durability: type[RecordingDurability], tmp_path: Path) -> None:
    agent, log = _agent(durability(), workspace=tmp_path)
    await agent.run('go')
    if durability is StartOrderDurability:
        assert log == ['first started', 'first ended', 'second started']
    else:
        assert log == ['first started', 'second started', 'first ended']


@pytest.mark.parametrize('per_run', [False, True])
async def test_background_tools_run_in_the_foreground_alone(per_run: bool) -> None:
    durability = StartOrderDurability()
    agent, log = _agent(BackgroundTools(), *([] if per_run else [durability]))
    with pytest.warns(
        UserWarning, match=r"runs 'first' in the foreground because recording identifies each recorded unit"
    ):
        result = await agent.run('go', capabilities=[durability] if per_run else None)
    assert result.output == 'done'
    assert log == ['first started', 'first ended', 'second started']


@pytest.mark.parametrize('durability', [RecordingDurability, StartOrderDurability])
async def test_a_parallel_input_guard_runs_before_the_model(durability: type[RecordingDurability]) -> None:
    log: list[str] = []

    async def guard(prompt: str) -> GuardrailResult:
        await anyio.wait_all_tasks_blocked()  # run alongside the guard, the model call gets there first
        log.append('guard')
        return GuardrailResult.allow()

    def model(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        log.append('model')
        return ModelResponse(parts=[TextPart('done')])

    agent = Agent(
        FunctionModel(model),
        name='guarded',
        capabilities=[InputGuardrail(guard=guard, parallel=True, id='guard'), durability()],
    )
    await agent.run('go')
    assert log == (['guard', 'model'] if durability is StartOrderDurability else ['model', 'guard'])
