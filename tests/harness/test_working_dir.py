"""Tests for `working_dir=` on `FileSystem`, `Shell` and `Coder`, which brings a local workspace."""

from __future__ import annotations

import json
import re
from collections.abc import AsyncIterator, Callable
from pathlib import Path
from typing import Any

import pytest

from pydantic_ai import Agent
from pydantic_ai.capabilities import AbstractCapability, LocalWorkspace
from pydantic_ai.exceptions import UserError
from pydantic_ai.messages import ModelMessage, ModelResponse, TextPart, ToolCallPart, ToolReturnPart
from pydantic_ai.models.function import AgentInfo, DeltaToolCall, DeltaToolCalls, FunctionModel
from pydantic_ai.models.test import TestModel
from pydantic_ai.workspaces import LocalWorkspaceBackend
from pydantic_ai_harness import FileSystem, Shell
from pydantic_ai_harness.coder import Coder

pytestmark = pytest.mark.anyio

CapabilityFactory = Callable[[str | Path], AbstractCapability[object]]

CASES: list[tuple[str, CapabilityFactory, str, dict[str, Any]]] = [
    ('FileSystem', lambda d: FileSystem[object](working_dir=d), 'read_file', {'path': 'a.txt'}),
    ('Shell', lambda d: Shell[object](working_dir=d), 'run_command', {'command': 'cat a.txt'}),
    ('Coder', lambda d: Coder[object](working_dir=d), 'read_file', {'path': 'a.txt'}),
]


def _calls(tool: str, args: dict[str, Any]) -> FunctionModel:
    """Call `tool` once, then answer; `Coder`'s runs stream."""

    def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        if len(messages) == 1:
            return ModelResponse(parts=[ToolCallPart(tool, args)])
        return ModelResponse(parts=[TextPart('done')])

    async def stream(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[str | DeltaToolCalls]:
        if len(messages) == 1:
            yield {0: DeltaToolCall(name=tool, json_args=json.dumps(args))}
        else:
            yield 'done'

    return FunctionModel(respond, stream_function=stream)


def _tool_output(messages: list[ModelMessage]) -> str:
    return next(str(part.content) for message in messages for part in message.parts if isinstance(part, ToolReturnPart))


@pytest.mark.parametrize(('owner', 'make', 'tool', 'args'), CASES, ids=[case[0] for case in CASES])
class TestWorkingDir:
    async def test_works_in_the_directory_without_a_workspace_capability(
        self, tmp_path: Path, owner: str, make: CapabilityFactory, tool: str, args: dict[str, Any]
    ) -> None:
        (tmp_path / 'a.txt').write_text('hello from the dir\n')
        result = await Agent(_calls(tool, args), capabilities=[make(tmp_path)]).run('go')
        assert 'hello from the dir' in _tool_output(result.all_messages())
        assert result.workspace is not None and result.workspace.ref == LocalWorkspaceBackend(tmp_path).ref

    async def test_relative_directory_is_pinned_at_construction(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        owner: str,
        make: CapabilityFactory,
        tool: str,
        args: dict[str, Any],
    ) -> None:
        (tmp_path / 'repo').mkdir()
        (tmp_path / 'repo' / 'a.txt').write_text('pinned\n')
        monkeypatch.chdir(tmp_path)
        capability = make('repo')
        monkeypatch.chdir('/')
        result = await Agent(_calls(tool, args), capabilities=[capability]).run('go')
        assert 'pinned' in _tool_output(result.all_messages())

    async def test_another_workspace_fails_the_run(
        self, tmp_path: Path, owner: str, make: CapabilityFactory, tool: str, args: dict[str, Any]
    ) -> None:
        other = tmp_path / 'other'
        other.mkdir()
        message = re.escape(
            f'`{owner}(working_dir={str(tmp_path)!r})` brings its own workspace, but the run uses another'
        )
        agent = Agent(TestModel(call_tools=[]), capabilities=[LocalWorkspace[object](other), make(tmp_path)])
        with pytest.raises(UserError, match=message):
            await agent.run('go')
        agent = Agent(TestModel(call_tools=[]), capabilities=[make(tmp_path)])
        with pytest.raises(UserError, match=message):
            await agent.run('go', workspace=LocalWorkspaceBackend(other))

    async def test_the_same_directory_is_shared(
        self, tmp_path: Path, owner: str, make: CapabilityFactory, tool: str, args: dict[str, Any]
    ) -> None:
        (tmp_path / 'a.txt').write_text('shared\n')
        other: AbstractCapability[object] = (
            FileSystem[object](working_dir=tmp_path) if owner == 'Shell' else Shell[object](working_dir=tmp_path)
        )
        capabilities = [LocalWorkspace[object](tmp_path), make(tmp_path), other]
        result = await Agent(_calls(tool, args), capabilities=capabilities).run('go')
        assert 'shared' in _tool_output(result.all_messages())
