"""`Skills` under a journaling engine: a tool unit, and a recovery, still offer only the skills the run started with."""

from __future__ import annotations

from pathlib import Path

import pytest

from pydantic_ai import Agent
from pydantic_ai.capabilities import LocalWorkspace
from pydantic_ai.messages import ModelMessage, ModelResponse, TextPart, ToolCallPart, ToolReturnPart
from pydantic_ai.models.function import AgentInfo, FunctionModel
from pydantic_ai_harness.skills import Skills
from tests.durable_exec.test_durable_unit_side_effects import JournalDurability


def _write_skill(library: Path, name: str, description: str) -> None:
    directory = library / name
    directory.mkdir(parents=True)
    (directory / 'SKILL.md').write_text(f'---\ndescription: {description}\n---\n\nFollow these directions.\n')


async def test_tool_units_offer_the_skills_the_run_started_with_across_a_recovery(tmp_path: Path) -> None:
    """`list_skills` and `load_skill` run in units of their own, which get the run's lowered skills in their copy.

    `beta` is added after the run read its skills, so a unit that read every library instead would offer it. The
    worker crashes after the `list_skills` unit; the recovery takes that unit and the first response from the journal,
    and the `load_skill` unit it then runs still offers only the skills the run started with.
    """
    _write_skill(tmp_path / 'skills', 'alpha', 'Alpha help.')
    journal: dict[tuple[str, int], object] = {}
    model_calls: list[int] = []
    crash = True
    # One instance for both attempts, as a worker's agent would hold.
    skills = Skills[None]('skills')

    def model(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        answered = sum(isinstance(message, ModelResponse) for message in messages)
        model_calls.append(answered)
        if answered == 0:
            _write_skill(tmp_path / 'skills', 'beta', 'Beta help.')
            return ModelResponse(parts=[ToolCallPart('list_skills', {}, tool_call_id='list')])
        if answered == 1:
            if crash:
                raise RuntimeError('worker crashed')
            return ModelResponse(parts=[ToolCallPart('load_skill', {'name': 'beta'}, tool_call_id='load')])
        return ModelResponse(parts=[TextPart('done')])

    def build() -> Agent[None, str]:
        return Agent(
            FunctionModel(model),
            name='skills_journal',
            deps_type=type(None),
            capabilities=[skills, LocalWorkspace[None](tmp_path, authority='none'), JournalDurability(journal)],
        )

    with pytest.raises(RuntimeError, match='worker crashed'):
        await build().run('go')
    assert model_calls == [0, 1]
    assert any(name.endswith('call_tool:list_skills') for name, _ in journal)

    crash = False
    result = await build().run('go')

    messages = result.all_messages()
    returns = [part.content for message in messages for part in message.parts if isinstance(part, ToolReturnPart)]
    assert returns == [
        {'skills': {'alpha': 'Alpha help.'}},
        "No skill is named 'beta'. Call `list_skills` to see the skills.",
    ]
    # The recovery took the first response and the `list_skills` unit from the journal, and only sent the request that
    # crashed again. Its `for_run` read the skills through the journaled workspace calls, which list only `alpha`.
    assert model_calls == [0, 1, 1, 2]
