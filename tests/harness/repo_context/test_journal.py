"""`RepoContext` under a journaling engine: a recovery rebuilds what the run surfaced over the journaled tool results."""

from __future__ import annotations

import json
from collections.abc import AsyncIterator
from pathlib import Path

import pytest

from pydantic_ai import Agent
from pydantic_ai.capabilities import LocalWorkspace
from pydantic_ai.messages import ModelMessage, ModelRequest, ModelResponse
from pydantic_ai.models.function import AgentInfo, DeltaToolCall, DeltaToolCalls, FunctionModel
from pydantic_ai_harness.file_system import FileSystem
from pydantic_ai_harness.repo_context import ContextFileState, RepoContext
from tests.durable_exec.test_durable_unit_side_effects import JournalDurability


def _nested_notes(messages: list[ModelMessage]) -> list[tuple[str, str | None]]:
    """Each nested file stated, by key, with its text: `None` for a withdrawal."""
    return [
        (part.key, part.text)
        for message in messages
        if isinstance(message, ModelRequest)
        for part in message.parts
        if isinstance(part, ContextFileState)
    ]


def _read(index: int, path: str) -> DeltaToolCall:
    return DeltaToolCall(name='read_file', json_args=json.dumps({'path': path}), tool_call_id=f'read-{index}')


async def test_recovery_after_tool_units_surfaces_the_nested_file_once(tmp_path: Path) -> None:
    (tmp_path / 'AGENTS.md').write_text('ROOT RULES', encoding='utf-8')
    (tmp_path / 'sub').mkdir()
    (tmp_path / 'sub' / 'AGENTS.md').write_text('SUB RULES', encoding='utf-8')
    (tmp_path / 'sub' / 'one.py').write_text('one', encoding='utf-8')
    (tmp_path / 'sub' / 'two.py').write_text('two', encoding='utf-8')
    journal: dict[tuple[str, int], object] = {}
    model_calls: list[int] = []
    crash = True
    # One instance for both attempts, as a worker's agent would hold: the recovery must not see the first attempt's
    # surfaced directories.
    repo_context = RepoContext[None]()

    async def model(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[DeltaToolCalls | str]:
        answered = sum(isinstance(message, ModelResponse) for message in messages)
        model_calls.append(answered)
        if answered == 0:
            # Two reads in one directory, in one response: the nested file only reaches history with the next
            # request, so it's the run's state that tells the second read the first one already surfaced it.
            yield {0: _read(1, 'sub/one.py'), 1: _read(2, 'sub/two.py')}
        elif crash:
            raise RuntimeError('worker crashed')
        else:
            yield 'done'

    def build() -> Agent[None, str]:
        return Agent(
            FunctionModel(stream_function=model),
            name='repo_context_journal',
            deps_type=type(None),
            capabilities=[
                LocalWorkspace[None](tmp_path),
                FileSystem(root_dir=tmp_path),
                repo_context,
                JournalDurability(journal),
            ],
        )

    # The worker crashes on the request after the reads, once both were journaled.
    with pytest.raises(RuntimeError, match='worker crashed'):
        await build().run('Fix the bug')
    assert model_calls == [0, 1]

    crash = False
    result = await build().run('Fix the bug')

    assert result.output == 'done'
    # The recovery took both reads and the first response from the journal, and the replayed reads surfaced the
    # nested file again, once: the first read recorded it in the run's state, where the second read found it.
    assert _nested_notes(result.all_messages()) == [('repo_context/sub', 'SUB RULES')]
    assert model_calls == [0, 1, 1]
