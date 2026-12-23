"""`AnnounceWorkingDirectory` under a journaling engine: the line is kept across a tool unit and worked out again on recovery."""

from __future__ import annotations

from pathlib import Path

import pytest

from pydantic_ai import Agent
from pydantic_ai.capabilities import LocalWorkspace
from pydantic_ai.messages import ModelMessage, ModelResponse, TextPart, ToolCallPart
from pydantic_ai.models.function import AgentInfo, FunctionModel
from pydantic_ai_harness import AnnounceWorkingDirectory
from tests.durable_exec.test_durable_unit_side_effects import JournalDurability


async def test_the_line_survives_a_tool_unit_and_a_recovery(tmp_path: Path) -> None:
    lines: list[list[str]] = []
    tool_runs: list[str] = []
    crash = True
    # One instance for every run, as a worker's agent would hold: no run may see another run's line.
    announce = AnnounceWorkingDirectory[None]()

    def model(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        parts = info.model_request_parameters.instruction_parts or []
        lines.append([part.content for part in parts if 'working directory is' in part.content])
        if not any(isinstance(message, ModelResponse) for message in messages):
            return ModelResponse(parts=[ToolCallPart('probe', {}, tool_call_id='probe-1')])
        if crash:
            raise RuntimeError('worker crashed')
        return ModelResponse(parts=[TextPart('done')])

    def build(journal: dict[tuple[str, int], object], working_dir: Path) -> Agent[None, str]:
        agent = Agent(
            FunctionModel(model),
            name='announce_working_directory_journal',
            deps_type=type(None),
            capabilities=[LocalWorkspace(working_dir), announce, JournalDurability(journal)],
        )

        @agent.tool_plain
        def probe() -> str:
            tool_runs.append('probe')
            return 'ok'

        return agent

    first_dir, second_dir = tmp_path / 'first', tmp_path / 'second'
    first_dir.mkdir()
    second_dir.mkdir()
    first_line = f'The working directory is "{first_dir.resolve()}".'
    second_line = f'The working directory is "{second_dir.resolve()}".'
    journal: dict[tuple[str, int], object] = {}

    # The worker crashes on the request after the tool unit, which still carries the line worked out before it.
    with pytest.raises(RuntimeError, match='worker crashed'):
        await build(journal, first_dir).run('go')
    assert lines == [[first_line], [first_line]]

    crash = False
    result = await build(journal, first_dir).run('go')

    assert result.output == 'done'
    # The recovery took the first response, the workspace's answer and the tool call from the journal, and sent the
    # line on the request that crashed.
    assert tool_runs == ['probe']
    assert lines == [[first_line], [first_line], [first_line]]

    # A new run in another directory works its own line out, rather than reusing the line the earlier run kept.
    lines.clear()
    result = await build({}, second_dir).run('go')
    assert result.output == 'done'
    assert lines == [[second_line], [second_line]]
