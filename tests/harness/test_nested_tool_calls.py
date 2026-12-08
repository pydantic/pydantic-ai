"""Calls a durable run's tool makes itself run one at a time where the run isolates tool calls, but only its own."""

from __future__ import annotations

from dataclasses import replace

import anyio

from pydantic_ai import Agent
from pydantic_ai.messages import ModelMessage, ModelResponse, TextPart, ToolCallPart
from pydantic_ai.models.function import AgentInfo, FunctionModel
from tests._timeouts import READINESS_WAIT_TIMEOUT
from tests.harness._recording_durability import RecordingDurability


class _StartOrderDurability(RecordingDurability):
    engine_spec = replace(RecordingDurability.engine_spec, _steps_identified_by_start_order=True)


def _calls(*names: str) -> FunctionModel:
    def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        if len(messages) > 1:
            return ModelResponse(parts=[TextPart('done')])
        return ModelResponse(parts=[ToolCallPart(name, {}, tool_call_id=name) for name in names])

    return FunctionModel(respond)


async def test_an_agent_run_inside_a_tool_runs_its_tools_concurrently() -> None:
    first_started = anyio.Event()
    # `second` starts first and waits for `first`, so it only returns if the inner run's calls overlap.
    inner: Agent[None, str] = Agent(_calls('second', 'first'), name='inner')

    @inner.tool_plain
    async def first() -> str:
        first_started.set()
        return 'one'

    @inner.tool_plain
    async def second() -> str:
        # Only returns if `first` runs while this one is still running.
        with anyio.fail_after(READINESS_WAIT_TIMEOUT):
            await first_started.wait()
        return 'two'

    outer: Agent[object, str] = Agent(_calls('delegate'), name='outer', capabilities=[_StartOrderDurability()])

    @outer.tool_plain
    async def delegate() -> str:
        return (await inner.run('go')).output

    assert (await outer.run('go')).output == 'done'
