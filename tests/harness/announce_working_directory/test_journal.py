"""`AnnounceWorkingDirectory` under a journaling engine: the line is kept across a tool unit and worked out again on recovery."""

from __future__ import annotations

from pathlib import Path

import pytest

from pydantic_ai import Agent
from pydantic_ai.capabilities import LocalWorkspace
from pydantic_ai.messages import ModelMessage, ModelResponse, TextPart, ToolCallPart
from pydantic_ai.models.function import AgentInfo, FunctionModel
from pydantic_ai.tools import RunContext
from pydantic_ai_harness import AnnounceWorkingDirectory
from pydantic_ai_harness.announce_working_directory import _capability
from tests.durable_exec.test_durable_unit_side_effects import JournalDurability


async def test_the_line_survives_a_tool_unit_and_a_recovery(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    journal: dict[tuple[str, int], object] = {}
    lines: list[list[str]] = []
    asked: list[str | None] = []
    tool_runs: list[str] = []
    crash = True
    # One instance for both attempts, as a worker's agent would hold: the recovery must not see the first attempt's line.
    announce = AnnounceWorkingDirectory[None]()

    # The durable workspace remembers its directory once journaled, so the asks are counted where the line is worked out.
    ask = _capability._ask_working_directory  # pyright: ignore[reportPrivateUsage]

    async def counting_ask(ctx: RunContext[None]) -> str | None:
        asked.append(line := await ask(ctx))
        return line

    monkeypatch.setattr(_capability, '_ask_working_directory', counting_ask)

    def model(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        parts = info.model_request_parameters.instruction_parts or []
        lines.append([part.content for part in parts if 'working directory is' in part.content])
        if not any(isinstance(message, ModelResponse) for message in messages):
            return ModelResponse(parts=[ToolCallPart('probe', {}, tool_call_id='probe-1')])
        if crash:
            raise RuntimeError('worker crashed')
        return ModelResponse(parts=[TextPart('done')])

    def build() -> Agent[None, str]:
        agent = Agent(
            FunctionModel(model),
            name='announce_working_directory_journal',
            deps_type=type(None),
            capabilities=[LocalWorkspace(tmp_path), announce, JournalDurability(journal)],
        )

        @agent.tool_plain
        def probe() -> str:
            tool_runs.append('probe')
            return 'ok'

        return agent

    line = f'The working directory is "{tmp_path.resolve()}".'

    # The worker crashes on the request after the tool unit, which still carries the line worked out before it.
    with pytest.raises(RuntimeError, match='worker crashed'):
        await build().run('go')
    assert lines == [[line], [line]]
    assert asked == [line]

    crash = False
    result = await build().run('go')

    assert result.output == 'done'
    # The recovery took the first response and the tool call from the journal, worked the line out again once rather
    # than reusing the first attempt's, and sent it on the request that crashed.
    assert tool_runs == ['probe']
    assert lines == [[line], [line], [line]]
    assert asked == [line, line]
