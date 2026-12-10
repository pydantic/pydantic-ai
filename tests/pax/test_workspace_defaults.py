"""Pax's local default coexists with static and per-run workspace providers."""

from collections.abc import AsyncIterator
from pathlib import Path
from typing import Literal

import pytest

from pydantic_ai import Agent, RunContext
from pydantic_ai.capabilities import (
    AbstractCapability,
    AgentCapability,
    Capability,
    CombinedCapability,
    DynamicCapability,
    LocalWorkspace,
    WindowsWorkspace,
    WrapperCapability,
)
from pydantic_ai.exceptions import UserError
from pydantic_ai.messages import ModelMessage, ModelRequest, ModelResponse, TextPart
from pydantic_ai.models.function import AgentInfo, FunctionModel
from pydantic_ai.models.test import TestModel
from pydantic_ai.workspaces import LocalWorkspaceBackend, WorkspaceBackend, WorkspaceRef
from pydantic_ai_harness.coder import Coder
from pydantic_ai_harness.skills import Skills
from pydantic_ai_pax import Session
from pydantic_ai_pax.app import create_stock_agent
from pydantic_ai_pax.runtime.session import WorkspacelessCapability, local_workspace


@pytest.mark.parametrize('stock', [False, True])
@pytest.mark.parametrize('contribution', ['none', 'instructions', 'workspace', 'group workspace'])
@pytest.mark.parametrize('on_agent', [False, True])
async def test_dynamic_plugins_do_not_suppress_the_local_default(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    stock: bool,
    contribution: Literal['none', 'instructions', 'workspace', 'group workspace'],
    on_agent: bool,
) -> None:
    monkeypatch.chdir(tmp_path)
    sandbox = tmp_path / 'sandbox'
    sandbox.mkdir()
    working_dirs: list[str] = []
    factory_calls = 0

    class Probe(AbstractCapability[None]):
        async def before_run(self, ctx: RunContext[None]) -> None:
            working_dirs.append(await ctx.workspace.working_dir())

    class SandboxGroup(CombinedCapability[None]):
        # The group supplies the workspace itself, not through any of its members.
        def get_workspace(self, ctx: RunContext[None], *, ref: WorkspaceRef | None) -> WorkspaceBackend | None:
            backend = LocalWorkspaceBackend(sandbox)
            return backend if ref is None or ref == backend.ref else None

    def dynamic(ctx: RunContext[None]) -> AbstractCapability[None] | None:
        nonlocal factory_calls
        factory_calls += 1
        if contribution == 'workspace':
            return LocalWorkspace(sandbox, read_only=True)
        if contribution == 'group workspace':
            return SandboxGroup([Capability(instructions='Sandboxed.')])
        if contribution == 'instructions':
            return Capability(instructions='Keep working in the configured workspace.')
        return None

    model = TestModel(call_tools=[], custom_output_text='done')
    plugins: list[AgentCapability[None]] = [Coder(repo_context=False, sub_agents=stock), Probe()]
    if stock:
        agent = create_stock_agent(model)
        if on_agent:
            agent = agent.with_plugins([dynamic])
        else:
            plugins.append(dynamic)
    else:
        agent = Agent(model, deps_type=type(None), capabilities=[dynamic] if on_agent else [])
        if not on_agent:
            plugins.append(dynamic)
    session = Session(agent, deps=None, plugins=plugins)
    await session.prompt('first')
    result = await session.prompt('second')
    expected_dir = str((sandbox if contribution.endswith('workspace') else tmp_path).resolve())
    assert working_dirs == [expected_dir, expected_dir]
    assert factory_calls == 2
    assert result.response.workspace_ref == WorkspaceRef(provider='local', id=expected_dir)


@pytest.mark.parametrize('contribution', ['none', 'instructions', 'workspace'])
async def test_skills_read_the_workspace_next_to_a_capability_function(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, contribution: Literal['none', 'instructions', 'workspace']
) -> None:
    # Regression: `Skills` reads its libraries in `for_run`, which ran before a capability function's
    # workspace, Pax's launch directory included, was chosen.
    monkeypatch.chdir(tmp_path)
    sandbox = tmp_path / 'sandbox'
    expected_dir = sandbox if contribution == 'workspace' else tmp_path
    skill = expected_dir / '.agents' / 'skills' / 'review'
    skill.mkdir(parents=True)
    (skill / 'SKILL.md').write_text('---\ndescription: Review the change.\n---\n\nReview it.\n', encoding='utf-8')
    instructions: list[str] = []

    async def respond(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[str]:
        request = messages[-1]
        assert isinstance(request, ModelRequest)
        instructions.append(request.instructions or '')
        yield 'done'

    def dynamic(ctx: RunContext[None]) -> AbstractCapability[None] | None:
        if contribution == 'workspace':
            return LocalWorkspace(sandbox, id='sandbox')
        return Capability(instructions='From the plugin.') if contribution == 'instructions' else None

    plugins: list[AgentCapability[None]] = [
        Coder(repo_context=False, sub_agents=False),
        Skills[None]('.agents/skills'),
        dynamic,
    ]
    agent = Agent(FunctionModel(stream_function=respond), deps_type=type(None))
    result = await Session(agent, deps=None, plugins=plugins).prompt('go')
    assert result.response.workspace_ref == WorkspaceRef(provider='local', id=str(expected_dir.resolve()))
    [seen] = instructions
    assert '- review: Review the change.' in seen
    assert ('From the plugin.' in seen) == (contribution == 'instructions')


async def test_a_workspaceless_capability_function_that_returns_a_workspace_fails_the_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    sandbox = tmp_path / 'sandbox'
    sandbox.mkdir()

    def dynamic(ctx: RunContext[None]) -> AbstractCapability[None]:
        return LocalWorkspace(sandbox, id='sandbox')

    agent = Agent(TestModel(call_tools=[], custom_output_text='done'), deps_type=type(None))
    session = Session(agent, deps=None, plugins=[WorkspacelessCapability[None](dynamic)])
    with pytest.raises(UserError, match="A capability's `for_run` changed the workspace"):
        await session.prompt('go')


async def test_a_wrapped_workspace_factory_that_returns_a_sandbox_fails_the_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # A wrapper that doesn't expose the function through `apply` hides it from Pax and from the selection before
    # `for_run`, so the session's directory is selected first and the sandbox it returns later is refused.
    monkeypatch.chdir(tmp_path)
    sandbox = tmp_path / 'sandbox'
    sandbox.mkdir()
    hidden = WrapperCapability[None](DynamicCapability[None](lambda ctx: LocalWorkspace(sandbox)))

    agent = Agent(TestModel(call_tools=[], custom_output_text='done'), deps_type=type(None))
    session = Session(agent, deps=None, plugins=[hidden])
    with pytest.raises(UserError, match="A capability's `for_run` changed the workspace"):
        await session.prompt('go')


async def test_static_default_is_available_during_for_run(tmp_path: Path) -> None:
    working_dirs: list[str] = []

    class Probe(AbstractCapability[None]):
        async def for_run(self, ctx: RunContext[None]) -> AbstractCapability[None]:
            working_dirs.append(await ctx.workspace.working_dir())
            return self

    agent = Agent(TestModel(call_tools=[], custom_output_text='done'), deps_type=type(None), capabilities=[Probe()])
    await Session(agent, deps=None, workspace=tmp_path).prompt('go')
    assert working_dirs == [str(tmp_path.resolve())]


async def test_wrapped_dynamic_plugin_gets_the_local_default(tmp_path: Path) -> None:
    def dynamic(ctx: RunContext[None]) -> None:
        return None

    agent = Agent(
        TestModel(call_tools=[], custom_output_text='done'),
        deps_type=type(None),
        capabilities=[Coder(), DynamicCapability(dynamic).prefix_tools('plugin_')],
    )
    result = await Session(agent, deps=None, workspace=tmp_path).prompt('go')
    assert result.response.workspace_ref == WorkspaceRef(provider='local', id=str(tmp_path.resolve()))


def test_a_workspaceless_capability_keeps_the_session_directory_up_front(tmp_path: Path) -> None:
    def no_workspace(ctx: RunContext[None]) -> None:
        return None  # pragma: no cover

    plain = local_workspace([DynamicCapability[None](no_workspace)], tmp_path)
    workspaceless = local_workspace([WorkspacelessCapability[None](no_workspace)], tmp_path)

    # A plain function might supply the workspace, so the session directory defers to it.
    assert isinstance(plain, DynamicCapability)
    assert isinstance(workspaceless, LocalWorkspace | WindowsWorkspace)


@pytest.mark.parametrize('own', [None, 'static', 'function'])
@pytest.mark.parametrize('moved', [False, True])
@pytest.mark.parametrize('resumed', [False, True])
async def test_an_agent_from_pax_agent_gets_only_its_own_workspace(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    own: Literal['static', 'function'] | None,
    moved: bool,
    resumed: bool,
) -> None:
    monkeypatch.chdir(tmp_path)
    capabilities: list[AgentCapability[None]] = []
    if own == 'static':
        capabilities = [LocalWorkspace('.')]
    elif own == 'function':
        capabilities = [DynamicCapability(lambda ctx: LocalWorkspace('.'))]
    agent = Agent(TestModel(call_tools=[]), deps_type=type(None), capabilities=capabilities)
    # `--worktree` and `--resume` move the session after the import; the agent's own workspace stays put.
    worktree = tmp_path / '.worktrees' / 'task'
    worktree.mkdir(parents=True)
    # A conversation that last worked in another folder, such as a pre-PR `--worktree` session.
    elsewhere = ModelResponse(parts=[TextPart('ok')], workspace_ref=WorkspaceRef(provider='local', id=str(worktree)))
    history = [ModelRequest.user_text_prompt('hi'), elsewhere] if resumed else []
    session = Session(agent, deps=None, message_history=history, workspace=worktree if moved else None)
    session.agent_folder = tmp_path.resolve()
    result = await session.prompt('hi')
    # Without a workspace, the run keeps the history's reference as is.
    kept = elsewhere.workspace_ref if resumed else None
    expected = WorkspaceRef(provider='local', id=str(tmp_path.resolve())) if own else kept
    assert result.response.workspace_ref == expected


async def test_an_agent_from_pax_agent_continues_in_its_own_root(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An `--agent` agent whose root is outside the launch directory continues there, with no `workspace='new'`."""
    root, launch = tmp_path / 'data', tmp_path / 'launch'
    root.mkdir()
    launch.mkdir()
    monkeypatch.chdir(launch)
    refs: list[WorkspaceRef | None] = []

    class RecordingWorkspace(LocalWorkspace[None]):
        def get_workspace(self, ctx: RunContext[None], *, ref: WorkspaceRef | None) -> WorkspaceBackend | None:
            refs.append(ref)
            return super().get_workspace(ctx, ref=ref)

    agent = Agent(TestModel(call_tools=[]), deps_type=type(None), capabilities=[RecordingWorkspace(root)])
    ran_there = ModelResponse(
        parts=[TextPart('ok')], workspace_ref=WorkspaceRef(provider='local', id=str(root.resolve()))
    )
    session = Session(agent, deps=None, message_history=[ModelRequest.user_text_prompt('hi'), ran_there])
    session.agent_folder = launch.resolve()
    result = await session.prompt('again')
    # Continuing hands the workspace the history's reference; `workspace='new'` would hand it none.
    assert refs and set(refs) == {ran_there.workspace_ref}
    assert result.response.workspace_ref == ran_there.workspace_ref
