"""Working-directory lines under a journaling engine, kept across a tool unit and worked out again on recovery.

Covers the line `AnnounceWorkingDirectory` announces, and the line a deferred `FileSystem` or `Shell` loads.
"""

from __future__ import annotations

import re
from collections.abc import Callable
from pathlib import Path

import pytest

from pydantic_ai import Agent
from pydantic_ai.capabilities import AbstractCapability, LocalWorkspace
from pydantic_ai.messages import ModelMessage, ModelRequest, ModelResponse, SystemPromptPart, TextPart, ToolCallPart
from pydantic_ai.models.function import AgentInfo, FunctionModel
from pydantic_ai.profiles import ModelProfile
from pydantic_ai_harness import AnnounceWorkingDirectory, FileSystem, Shell
from tests.durable_exec.test_durable_unit_side_effects import JournalDurability

_LINE = re.compile(r'The working directory is "[^"]+"\.')


async def _crash_and_recover(
    tmp_path: Path,
    *,
    name: str,
    capability: AbstractCapability[None],
    tool_calls: list[ToolCallPart],
    lines_of: Callable[[list[ModelMessage], AgentInfo], list[str]],
    profile: ModelProfile | None = None,
    crashed: Callable[[str], list[list[str]]],
    recovered: Callable[[str], list[list[str]]],
    fresh: Callable[[str], list[list[str]]],
) -> None:
    """Crash a worker on the request after its tool unit, recover it from the journal, then run in another directory.

    The model calls `tool_calls` in turn, then crashes or answers. `crashed`, `recovered` and `fresh` take a run's
    working-directory line and give the lines the model should have seen on each request of that run.
    """
    lines: list[list[str]] = []
    tool_runs: list[str] = []
    crash = True

    def model(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        lines.append(lines_of(messages, info))
        answered = sum(isinstance(message, ModelResponse) for message in messages)
        if answered < len(tool_calls):
            return ModelResponse(parts=[tool_calls[answered]])
        if crash:
            raise RuntimeError('worker crashed')
        return ModelResponse(parts=[TextPart('done')])

    def build(journal: dict[tuple[str, int], object], working_dir: Path) -> Agent[None, str]:
        agent = Agent(
            FunctionModel(model, profile=profile),
            name=name,
            deps_type=type(None),
            capabilities=[LocalWorkspace(working_dir), capability, JournalDurability(journal)],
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
    assert lines == crashed(first_line)

    crash = False
    result = await build(journal, first_dir).run('go')

    assert result.output == 'done'
    # The recovery took the journaled responses and the tool call from the journal, worked the line out again, and
    # sent it on the request that crashed.
    assert tool_runs == ['probe']
    assert lines == recovered(first_line)

    # A new run in another directory works its own line out, rather than reusing the line the earlier run kept.
    lines.clear()
    result = await build({}, second_dir).run('go')
    assert result.output == 'done'
    assert lines == fresh(second_line)


async def test_the_line_survives_a_tool_unit_and_a_recovery(tmp_path: Path) -> None:
    def lines_of(messages: list[ModelMessage], info: AgentInfo) -> list[str]:
        parts = info.model_request_parameters.instruction_parts or []
        return [part.content for part in parts if 'working directory is' in part.content]

    await _crash_and_recover(
        tmp_path,
        name='announce_working_directory_journal',
        # One instance for every run, as a worker's agent would hold: no run may see another run's line.
        capability=AnnounceWorkingDirectory[None](),
        tool_calls=[ToolCallPart('probe', {}, tool_call_id='probe-1')],
        lines_of=lines_of,
        crashed=lambda line: [[line], [line]],
        recovered=lambda line: [[line], [line], [line]],
        fresh=lambda line: [[line], [line]],
    )


@pytest.mark.parametrize(
    'capability',
    [
        pytest.param(lambda: Shell[None](id='shell', defer_loading=True), id='shell'),
        pytest.param(lambda: FileSystem[None](id='file_system', defer_loading=True), id='file-system'),
    ],
)
async def test_the_loaded_line_survives_a_tool_unit_and_a_recovery(
    tmp_path: Path, capability: Callable[[], AbstractCapability[None]]
) -> None:
    # One instance for every run, as a worker's agent would hold: no run may see another run's line.
    deferred = capability()
    assert deferred.id is not None

    def lines_of(messages: list[ModelMessage], info: AgentInfo) -> list[str]:
        params = info.model_request_parameters
        texts = [
            part.content
            for part in params.instruction_parts or []
            if params.instruction_visibility_of(part) == 'prefix'
        ]
        texts += [
            part.content
            for message in messages
            if isinstance(message, ModelRequest)
            for part in message.parts
            if isinstance(part, SystemPromptPart)
        ]
        return [line for text in texts for line in _LINE.findall(text)]

    await _crash_and_recover(
        tmp_path,
        name='loaded_working_directory_journal',
        capability=deferred,
        tool_calls=[
            ToolCallPart('load_capability', {'id': deferred.id}, tool_call_id='load-1'),
            ToolCallPart('probe', {}, tool_call_id='probe-1'),
        ],
        lines_of=lines_of,
        # Inline system prompts are the voice a loaded capability's block reaches a model in.
        profile=ModelProfile(supports_inline_system_prompts=True),
        crashed=lambda line: [[], [line], [line]],
        recovered=lambda line: [[], [line], [line], [line]],
        fresh=lambda line: [[], [line], [line]],
    )
