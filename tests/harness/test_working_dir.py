"""Tests for `working_dir=` on `FileSystem`, `Shell`, `Coder` and `Freehand`, which brings a local workspace."""

from __future__ import annotations

import json
import re
from collections.abc import AsyncIterator, Callable
from dataclasses import dataclass, replace
from pathlib import Path

import pytest

from pydantic_ai import Agent
from pydantic_ai.capabilities import AbstractCapability, LocalWorkspace
from pydantic_ai.exceptions import UserError
from pydantic_ai.messages import ModelMessage, ModelResponse, TextPart, ToolCallPart, ToolReturnPart
from pydantic_ai.models.function import AgentInfo, DeltaToolCall, DeltaToolCalls, FunctionModel
from pydantic_ai.models.test import TestModel
from pydantic_ai.tools import RunContext
from pydantic_ai.workspaces import LocalWorkspaceBackend, Workspace, WorkspaceBackend, WorkspaceRef
from pydantic_ai_harness import FileSystem, Freehand, Shell
from pydantic_ai_harness.coder import Coder
from pydantic_ai_harness.sub_agents import DelegationWorkspaceRequest, SubAgent, SubAgents

from ..function_model_prefix import REQUEST_SCOPED_PROMPT_DROPPED

CapabilityFactory = Callable[[str | Path], AbstractCapability[object]]
ToolArgs = dict[str, object]

CASES: list[tuple[str, CapabilityFactory, str, ToolArgs]] = [
    ('FileSystem', lambda d: FileSystem[object](working_dir=d), 'read_file', {'path': 'a.txt'}),
    ('Shell', lambda d: Shell[object](working_dir=d), 'run_command', {'command': 'cat a.txt'}),
    ('Coder', lambda d: Coder[object](working_dir=d), 'read_file', {'path': 'a.txt'}),
    ('Freehand', lambda d: Freehand[object](working_dir=d), 'shell', {'command': 'cat a.txt'}),
]


@dataclass
class _Sandbox(AbstractCapability[object]):
    """A workspace capability standing in for a sandbox provider."""

    root: Path

    def get_workspace(self, ctx: RunContext[object], *, ref: WorkspaceRef | None) -> WorkspaceBackend | None:
        return LocalWorkspaceBackend(self.root)


def _calls(tool: str, args: ToolArgs) -> FunctionModel:
    """Call `tool` once, then answer with its output; `Coder`'s runs stream."""

    def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        if len(messages) == 1:
            return ModelResponse(parts=[ToolCallPart(tool, args)])
        return ModelResponse(parts=[TextPart(_tool_output(messages))])

    async def stream(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[str | DeltaToolCalls]:
        if len(messages) == 1:
            yield {0: DeltaToolCall(name=tool, json_args=json.dumps(args))}
        else:
            yield _tool_output(messages)

    return FunctionModel(respond, stream_function=stream)


def _tool_output(messages: list[ModelMessage]) -> str:
    return next(str(part.content) for message in messages for part in message.parts if isinstance(part, ToolReturnPart))


@pytest.mark.parametrize(
    ('owner', 'make', 'tool', 'args'),
    [
        pytest.param(
            *case,
            id=case[0],
            marks=pytest.mark.moves_cache_prefix(reason=REQUEST_SCOPED_PROMPT_DROPPED) if case[0] == 'Freehand' else (),
        )
        for case in CASES
    ],
)
class TestWorkingDir:
    async def test_works_in_the_directory_without_a_workspace_capability(
        self, tmp_path: Path, owner: str, make: CapabilityFactory, tool: str, args: ToolArgs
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
        args: ToolArgs,
    ) -> None:
        (tmp_path / 'repo').mkdir()
        (tmp_path / 'repo' / 'a.txt').write_text('pinned\n')
        monkeypatch.chdir(tmp_path)
        capability = make('repo')
        monkeypatch.chdir('/')
        result = await Agent(_calls(tool, args), capabilities=[capability]).run('go')
        assert 'pinned' in _tool_output(result.all_messages())

    @pytest.mark.parametrize('other_first', [True, False], ids=['other-first', 'other-last'])
    async def test_another_workspace_capability_fails_the_run_in_either_order(
        self, tmp_path: Path, owner: str, make: CapabilityFactory, tool: str, args: ToolArgs, other_first: bool
    ) -> None:
        other_dir = tmp_path / 'other'
        other_dir.mkdir()
        others: list[tuple[AbstractCapability[object], str]] = [
            (LocalWorkspace[object](other_dir), '`LocalWorkspace`'),
            (LocalWorkspace[object](other_dir).prefix_tools('x'), '`LocalWorkspace`'),
            (LocalWorkspace[object](tmp_path, read_only=True).prefix_tools('ro'), '`LocalWorkspace`'),
            (LocalWorkspace[object](tmp_path, read_only=True), '`LocalWorkspace`'),
            (_Sandbox(other_dir), '`_Sandbox`'),
        ]
        for other, name in others:
            pair = [other, make(tmp_path)]
            agent = Agent(TestModel(call_tools=[]), capabilities=pair if other_first else pair[::-1])
            message = re.escape(
                f'`{owner}(working_dir={str(tmp_path)!r})` brings its own workspace, so the run cannot also use {name}.'
            )
            with pytest.raises(UserError, match=message):
                await agent.run('go')
        # Two `working_dir`s: whichever checks first names the other.
        pair = [Shell[object](working_dir=other_dir), make(tmp_path)]
        agent = Agent(TestModel(call_tools=[]), capabilities=pair if other_first else pair[::-1])
        with pytest.raises(UserError, match='so the run cannot also use `') as raised:
            await agent.run('go')
        assert str(other_dir) in str(raised.value)

    async def test_a_wrapper_around_it_is_not_another_workspace(
        self, tmp_path: Path, owner: str, make: CapabilityFactory, tool: str, args: ToolArgs
    ) -> None:
        (tmp_path / 'a.txt').write_text('wrapped\n')
        wrapped = await Agent(_calls(f'x_{tool}', args), capabilities=[make(tmp_path).prefix_tools('x')]).run('go')
        assert 'wrapped' in _tool_output(wrapped.all_messages())

    async def test_a_delegation_to_another_directory_runs_there(
        self, tmp_path: Path, owner: str, make: CapabilityFactory, tool: str, args: ToolArgs
    ) -> None:
        (tmp_path / 'sub').mkdir()
        (tmp_path / 'sub' / 'a.txt').write_text('in sub\n')
        child = Agent(_calls(tool, args), name='worker', capabilities=[make(tmp_path)])

        async def resolve(ctx: RunContext[object], request: DelegationWorkspaceRequest) -> Workspace:
            return Workspace(LocalWorkspaceBackend(await ctx.workspace.resolve(request.directory)))

        delegate = ToolCallPart('delegate_task', {'agent_name': 'worker', 'task': 'go', 'working_directory': 'sub'})
        parent = Agent(
            FunctionModel(lambda m, i: ModelResponse(parts=[delegate] if len(m) == 1 else [TextPart('done')])),
            capabilities=[
                LocalWorkspace[object](tmp_path),
                SubAgents[object](agents=[SubAgent(child)], workspace_resolver=resolve),
            ],
        )
        result = await parent.run('go')
        assert 'in sub' in _tool_output(result.all_messages())

    async def test_a_delegation_from_another_directory_fails(
        self, tmp_path: Path, owner: str, make: CapabilityFactory, tool: str, args: ToolArgs
    ) -> None:
        (tmp_path / 'a').mkdir()
        (tmp_path / 'b').mkdir()
        child = Agent(_calls(tool, args), name='worker', capabilities=[make(tmp_path / 'b')])
        delegate = ToolCallPart('delegate_task', {'agent_name': 'worker', 'task': 'go'})
        parent = Agent(
            FunctionModel(lambda m, i: ModelResponse(parts=[delegate] if len(m) == 1 else [TextPart('done')])),
            capabilities=[LocalWorkspace[object](tmp_path / 'a'), SubAgents[object](agents=[SubAgent(child)])],
        )
        with pytest.raises(UserError, match=r'cannot also use the workspace passed with `workspace=`'):
            await parent.run('go')

    async def test_a_workspace_passed_to_the_run_fails_it(
        self, tmp_path: Path, owner: str, make: CapabilityFactory, tool: str, args: ToolArgs
    ) -> None:
        agent = Agent(TestModel(call_tools=[]), capabilities=[make(tmp_path)])
        with pytest.raises(UserError, match=re.escape('so the run cannot also use the workspace passed with')):
            await agent.run('go', workspace=LocalWorkspaceBackend(tmp_path / '..'))

    async def test_the_same_directory_is_shared(
        self, tmp_path: Path, owner: str, make: CapabilityFactory, tool: str, args: ToolArgs
    ) -> None:
        (tmp_path / 'a.txt').write_text('shared\n')
        other: AbstractCapability[object] = (
            FileSystem[object](working_dir=tmp_path) if owner == 'Shell' else Shell[object](working_dir=tmp_path)
        )
        result = await Agent(_calls(tool, args), capabilities=[make(tmp_path), other]).run('go')
        assert 'shared' in _tool_output(result.all_messages())


@pytest.mark.parametrize('make', [FileSystem[object], Shell[object]])
def test_a_copy_keeps_the_pinned_directory(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, make: Callable[..., FileSystem[object] | Shell[object]]
) -> None:
    """Not a VCR test: it checks constructor and copy state, with no model request to record."""
    (tmp_path / 'a' / 'dir').mkdir(parents=True)
    monkeypatch.chdir(tmp_path / 'a')
    capability = make(working_dir='dir')
    monkeypatch.chdir(tmp_path)
    assert replace(capability).working_dir == str(tmp_path / 'a' / 'dir')
