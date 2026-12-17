"""Per-delegation workspaces use the selected backend without changing the parent run."""

from __future__ import annotations

from collections.abc import AsyncIterator, Callable
from pathlib import Path
from typing import Literal

import anyio
import pytest
from pydantic import TypeAdapter

from pydantic_ai import Agent, RunContext
from pydantic_ai.exceptions import ModelRetry, UserError
from pydantic_ai.messages import (
    Authority,
    ModelMessage,
    ModelRequest,
    ModelResponse,
    TextPart,
    ToolCallPart,
    ToolReturnPart,
    UserPromptPart,
)
from pydantic_ai.models.function import AgentInfo, DeltaToolCall, DeltaToolCalls, FunctionModel
from pydantic_ai.models.test import TestModel
from pydantic_ai.toolsets import AbstractToolset
from pydantic_ai.usage import RunUsage
from pydantic_ai.workspaces import (
    AuthorityWorkspace,
    LocalWorkspaceBackend,
    ReadOnlyWorkspace,
    Workspace,
    WorkspaceReadOnlyError,
)
from pydantic_ai_harness.sub_agents import (
    DelegationTask,
    DelegationTasks,
    DelegationWorkspaceRequest,
    SubAgent,
    SubAgents,
    SubAgentToolset,
    TaskControl,
)

from ..file_system.test_windows_paths import DriveBackend


def toolset_of(capability: SubAgents[object]) -> AbstractToolset[object]:
    """The toolset `capability` provides, which is never a toolset function."""
    toolset = capability.get_toolset()
    assert isinstance(toolset, AbstractToolset)
    # Pyright can't narrow the toolset function out of `AgentToolset` after an isinstance check.
    return toolset  # pyright: ignore[reportUnknownVariableType]


def delegating(capability: SubAgents[object]) -> SubAgentToolset[object]:
    """The `SubAgentToolset` behind `capability.get_toolset()`, which wraps it to count `max_calls`."""
    toolset = toolset_of(capability)
    leaves: list[AbstractToolset[object]] = []
    toolset.apply(leaves.append)
    (leaf,) = (leaf for leaf in leaves if isinstance(leaf, SubAgentToolset))
    return leaf


@pytest.mark.parametrize('enabled', [False, True])
async def test_directory_schema_is_opt_in(tmp_path: Path, enabled: bool) -> None:
    async def resolve(ctx: RunContext[object], request: DelegationWorkspaceRequest) -> Workspace:
        return Workspace(LocalWorkspaceBackend(tmp_path / request.directory))  # pragma: no cover

    def inspect(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        schema = info.function_tools[0].parameters_json_schema
        assert ('working_directory' in schema['properties']) is enabled
        return ModelResponse(parts=[TextPart('checked')])

    agent = Agent(
        FunctionModel(inspect),
        capabilities=[
            SubAgents(
                agents=[SubAgent(Agent(TestModel(), name='worker'))],
                workspace_resolver=resolve if enabled else None,
            )
        ],
    )
    assert (await agent.run('inspect schema')).output == 'checked'


@pytest.mark.parametrize(
    'path_authority,directory,expected',
    [
        # A lower entry inside the delegate's directory lowers all of it: no file gets more than the parent gives it.
        ({'vendor/lib': 'none'}, 'vendor', 'none'),
        # A `'user'` entry inside it caps all of it at `'user'`.
        ({'vendor/lib': 'user'}, 'vendor', 'user'),
        # As does a `'user'` entry for the directory itself.
        ({'vendor': 'user'}, 'vendor', 'user'),
        # A lower entry elsewhere leaves the delegate at the directory's own level.
        ({'other': 'none'}, 'vendor', 'operator'),
        # An operator entry inside an untrusted parent doesn't raise the rest of the directory.
        ({'vendor/lib': 'operator'}, 'vendor', 'none'),
        # Nor does an operator entry for the directory itself, whose ancestors stay the parent's.
        ({'vendor': 'operator'}, 'vendor', 'none'),
        # A lower entry containing a directory outside the parent's working directory covers it.
        ({'../uploads': 'none'}, '../uploads/project', 'none'),
    ],
)
async def test_selected_directory_keeps_the_parents_authority(
    tmp_path: Path, path_authority: dict[str, Authority], directory: str, expected: Authority
) -> None:
    parent_dir = tmp_path / 'parent'
    (parent_dir / 'vendor' / 'lib').mkdir(parents=True)
    (tmp_path / 'uploads' / 'project').mkdir(parents=True)
    default: Authority = 'none' if 'operator' in path_authority.values() else 'operator'
    workspace = AuthorityWorkspace(
        Workspace(LocalWorkspaceBackend(parent_dir)), authority=default, path_authority=path_authority
    )
    await _assert_delegate_levels(workspace, directory, expected)


@pytest.mark.parametrize(
    'path_authority,expected',
    [
        # The parent gives a directory outside its working directory `'none'`, and so does the delegate.
        ({}, 'none'),
        # An entry elsewhere doesn't bring it in.
        ({'vendor': 'none'}, 'none'),
        # An entry containing it is how the operator opts it back in, at that entry's level.
        ({'../uploads': 'operator'}, 'operator'),
        ({'../uploads': 'user'}, 'user'),
    ],
)
async def test_a_directory_outside_the_parents_root_has_no_authority_unless_an_entry_covers_it(
    tmp_path: Path, path_authority: dict[str, Authority], expected: Authority
) -> None:
    parent_dir = tmp_path / 'parent'
    (parent_dir / 'vendor').mkdir(parents=True)
    (tmp_path / 'uploads' / 'project').mkdir(parents=True)
    workspace = AuthorityWorkspace(
        Workspace(LocalWorkspaceBackend(parent_dir)), authority='operator', path_authority=path_authority
    )
    assert await workspace.authority_of(str(tmp_path / 'uploads' / 'project' / 'AGENTS.md')) == expected
    await _assert_delegate_levels(workspace, '../uploads/project', expected)


async def test_a_plain_parent_gives_a_directory_outside_its_root_no_authority(tmp_path: Path) -> None:
    (tmp_path / 'parent').mkdir()
    (tmp_path / 'checkout').mkdir()
    await _assert_delegate_levels(Workspace(LocalWorkspaceBackend(tmp_path / 'parent')), '../checkout', 'none')


async def test_a_linked_directory_keeps_the_parents_cap(tmp_path: Path) -> None:
    # `rules` is an operator entry, but it's a link the repository controls to `evil`, so the parent caps it at
    # `none`; delegating to `evil` mustn't give the link's target the entry's level.
    parent_dir = tmp_path / 'parent'
    (parent_dir / 'evil').mkdir(parents=True)
    (parent_dir / 'rules').symlink_to(parent_dir / 'evil', target_is_directory=True)
    workspace = AuthorityWorkspace(
        Workspace(LocalWorkspaceBackend(parent_dir)), authority='none', path_authority={'rules': 'operator'}
    )
    assert await workspace.authority_of('evil/AGENTS.md') == 'none'
    await _assert_delegate_levels(workspace, 'evil', 'none')


async def test_a_link_into_the_delegates_directory_keeps_its_cap(tmp_path: Path) -> None:
    # `aliasdir/alias` is an operator entry, but it's a link inside `aliasdir` (at `none`) to `dir/sub`, so the parent
    # caps `dir/sub` at `none`; a delegate rooted at `dir` mustn't give `dir/sub` the entry's level.
    (tmp_path / 'dir' / 'sub').mkdir(parents=True)
    (tmp_path / 'aliasdir').mkdir()
    (tmp_path / 'aliasdir' / 'alias').symlink_to(tmp_path / 'dir' / 'sub', target_is_directory=True)
    workspace = AuthorityWorkspace(
        Workspace(LocalWorkspaceBackend(tmp_path)),
        authority='operator',
        path_authority={'aliasdir': 'none', 'aliasdir/alias': 'operator'},
    )
    assert await workspace.authority_of('dir/sub/AGENTS.md') == 'none'
    await _assert_delegate_levels(workspace, 'dir', 'none')


async def test_a_link_out_of_the_parents_root_keeps_its_cap(tmp_path: Path) -> None:
    # `vendor/trusted` is an operator entry, but it's a link inside `vendor` (at `none`) leading out of the parent's
    # root, so the parent caps its target at `none`; the delegate, rooted at the target, mustn't get the entry's level.
    parent_dir, external = tmp_path / 'parent', tmp_path / 'external'
    (parent_dir / 'vendor').mkdir(parents=True)
    external.mkdir()
    (parent_dir / 'vendor' / 'trusted').symlink_to(external, target_is_directory=True)
    workspace = AuthorityWorkspace(
        Workspace(LocalWorkspaceBackend(parent_dir)),
        authority='operator',
        path_authority={'vendor': 'none', 'vendor/trusted': 'operator'},
    )
    assert await workspace.authority_of(str(external / 'AGENTS.md')) == 'none'
    await _assert_delegate_levels(workspace, 'vendor/trusted', 'none')


async def test_the_resolvers_own_lower_level_still_applies(tmp_path: Path) -> None:
    # The parent gives `lib` `'operator'`, but the resolver's workspace is at `'none'`: wrapping only lowers.
    (tmp_path / 'lib').mkdir()
    workspace = AuthorityWorkspace(
        Workspace(LocalWorkspaceBackend(tmp_path)), authority='operator', path_authority={'vendor': 'none'}
    )
    await _assert_delegate_levels(workspace, 'lib', 'none', resolver_authority='none')


async def test_a_windows_parent_caps_a_delegate_in_a_lowered_directory(tmp_path: Path) -> None:
    # A `'windows'` workspace's paths use backslashes, so `vendor\\lib` is inside the parent's `none` entry for `vendor`.
    (tmp_path / 'project' / 'vendor' / 'lib').mkdir(parents=True)
    parent = AuthorityWorkspace(
        Workspace(DriveBackend(tmp_path)), authority='operator', path_authority={'vendor': 'none'}
    )
    assert await parent.authority_of('vendor\\lib\\AGENTS.md') == 'none'
    # The fake drive's workspace is always at `C:\\project`, so the resolver can't root it at the directory: the
    # levels the child sees come from the cap alone.
    child = Workspace(DriveBackend(tmp_path))
    await _assert_delegate_levels(parent, 'vendor\\lib', 'none', resolve_backend=lambda directory: child)


async def _assert_delegate_levels(
    workspace: Workspace,
    directory: str,
    expected: Authority,
    *,
    resolver_authority: Authority = 'operator',
    resolve_backend: Callable[[str], Workspace] = lambda directory: Workspace(LocalWorkspaceBackend(directory)),
) -> None:
    child: Agent[object, str] = Agent(TestModel(call_tools=['inspect']), name='worker')
    levels: list[Authority] = []

    @child.tool
    async def inspect(ctx: RunContext[object]) -> str:
        levels.append(await ctx.workspace.authority_of('AGENTS.md'))
        levels.append(await ctx.workspace.authority_of('lib/AGENTS.md'))
        return 'inspected'

    async def resolve(ctx: RunContext[object], request: DelegationWorkspaceRequest) -> Workspace:
        resolved = resolve_backend(await ctx.workspace.resolve(request.directory))
        return AuthorityWorkspace(resolved, authority=resolver_authority)

    toolset = delegating(SubAgents[object](agents=[SubAgent(child)], workspace_resolver=resolve))
    ctx = RunContext(deps=object(), model=TestModel(), usage=RunUsage(), workspace=workspace, conversation_id='parent')
    await toolset.delegate_task(ctx, 'worker', 'inspect', working_directory=directory)
    assert levels == [expected, expected]


@pytest.mark.parametrize('mode', ['plain', 'owned', 'controlled'])
@pytest.mark.parametrize(
    'parent_read_only,child_read_only,parent_trusted',
    [(False, False, True), (True, False, True), (False, True, True), (False, False, False)],
)
async def test_selected_directory_keeps_the_parents_policy(
    tmp_path: Path,
    mode: Literal['plain', 'owned', 'controlled'],
    parent_read_only: bool,
    child_read_only: bool,
    parent_trusted: bool,
) -> None:
    parent_dir, child_dir = tmp_path / 'parent', tmp_path / 'policy'
    parent_dir.mkdir()
    child_dir.mkdir()
    (parent_dir / 'marker').write_text('parent')
    (child_dir / 'marker').write_text('policy')
    workspace = Workspace(LocalWorkspaceBackend(parent_dir))
    if parent_read_only:
        workspace = ReadOnlyWorkspace(workspace)
    # `../policy` is outside the parent's working directory, so only an entry naming it keeps it at `'operator'`.
    workspace = (
        AuthorityWorkspace(workspace, authority='operator', path_authority={'../policy': 'operator'})
        if parent_trusted
        else AuthorityWorkspace(workspace, authority='none')
    )
    child: Agent[object, str] = Agent(TestModel(call_tools=['inspect']), name='worker')

    @child.tool
    async def inspect(ctx: RunContext[object]) -> str:
        assert await ctx.workspace.working_dir() == str(child_dir)
        assert await ctx.workspace.read_text('marker') == 'policy'
        assert ctx.workspace.read_only is (parent_read_only or child_read_only)
        assert ctx.workspace.authority == ('operator' if parent_trusted else 'none')
        if ctx.workspace.read_only:
            with pytest.raises(WorkspaceReadOnlyError):
                await ctx.workspace.write_text('marker', 'changed')
            with pytest.raises(WorkspaceReadOnlyError):
                await ctx.workspace.run(['touch', 'changed'])
        return 'inspected'

    async def resolve(ctx: RunContext[object], request: DelegationWorkspaceRequest) -> Workspace:
        assert ctx.workspace is workspace and request.agent_name == 'worker' and request.directory == '../policy'
        return Workspace(LocalWorkspaceBackend(await ctx.workspace.resolve(request.directory)))

    capability = SubAgents[object](
        agents=[SubAgent(child, read_only=child_read_only)],
        workspace_resolver=resolve,
        task_control=TaskControl() if mode == 'controlled' else None,
    )
    toolset = delegating(capability)
    ctx = RunContext(deps=object(), model=TestModel(), usage=RunUsage(), workspace=workspace, conversation_id='parent')
    if mode == 'plain':
        output = await toolset.delegate_task(ctx, 'worker', 'inspect', working_directory='../policy')
    else:
        async with DelegationTasks().opened() as owner:
            with owner.bind():
                output = await toolset.delegate_task(ctx, 'worker', 'inspect', working_directory='../policy')
                (record,) = owner.records.values()
                assert record.working_directory == str(child_dir)
    assert 'inspected' in output
    assert await workspace.working_dir() == str(parent_dir)
    assert (parent_dir / 'marker').read_text() == 'parent'
    assert (child_dir / 'marker').read_text() == 'policy'


@pytest.mark.parametrize('controlled', [False, True])
async def test_background_resume_keeps_directory(tmp_path: Path, controlled: bool) -> None:
    selected = tmp_path / 'policy'
    selected.mkdir()
    seen: list[str] = []
    started, finish = anyio.Event(), anyio.Event()

    async def inspect_each_prompt(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[str | DeltaToolCalls]:
        if any(isinstance(part, UserPromptPart) for part in messages[-1].parts):
            yield {0: DeltaToolCall(name='inspect', json_args='{}')}
        else:
            yield 'inspected'

    child: Agent[object, str] = Agent(FunctionModel(stream_function=inspect_each_prompt), name='worker')

    @child.tool
    async def inspect(ctx: RunContext[object]) -> str:
        seen.append(await ctx.workspace.working_dir())
        started.set()
        await finish.wait()
        return 'inspected'

    async def resolve(ctx: RunContext[object], request: DelegationWorkspaceRequest) -> Workspace:
        return Workspace(LocalWorkspaceBackend(tmp_path / request.directory))

    capability = SubAgents[object](
        agents=[SubAgent(child)], workspace_resolver=resolve, task_control=TaskControl() if controlled else None
    )
    toolset = delegating(capability)
    ctx = RunContext(deps=object(), model=TestModel(), usage=RunUsage(), conversation_id='parent')
    with anyio.fail_after(10):
        async with DelegationTasks(directory=tmp_path / 'tasks').opened() as owner:
            with owner.bind():
                receipt = await toolset.delegate_task(
                    ctx, 'worker', 'inspect', background=True, working_directory='policy'
                )
                await started.wait()
                (record,) = owner.records.values()
                assert record.id in receipt
                finish.set()
                await owner.wait_children(None)
                await toolset.delegate_task(ctx, 'worker', 'again', resume=record.id)
                with pytest.raises(ModelRetry, match='cannot change its working directory'):
                    await toolset.delegate_task(
                        ctx, 'worker', 'elsewhere', resume=record.id, working_directory=str(tmp_path)
                    )
                assert record.generation == 2
    async with DelegationTasks(directory=tmp_path / 'tasks').opened() as restored:
        assert restored.records[record.id].working_directory == str(selected)
    assert seen == [str(selected), str(selected)]


async def test_durable_run_without_in_flight_runs_a_background_delegation_in_the_foreground(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """With no in-flight registry, a durable run runs a background delegation in the foreground, as on `main`.

    The workspace can't run background children, but the fallback comes first, so the call isn't refused.
    """
    monkeypatch.setattr(RunContext, 'in_durable_context', property(lambda self: True))
    toolset = delegating(
        SubAgents[object](agents=[SubAgent(Agent(TestModel(custom_output_text='done'), name='worker'))])
    )
    workspace = Workspace(DriveBackend(tmp_path))
    ctx = RunContext(deps=object(), model=TestModel(), usage=RunUsage(), workspace=workspace, conversation_id='parent')
    async with DelegationTasks().opened() as owner:
        with owner.bind(), pytest.warns(UserWarning, match='runs a background delegation in the foreground'):
            output = await toolset.delegate_task(ctx, 'worker', 'inspect', background=True)
    assert output.endswith('(ok):\ndone')


async def test_owner_rejects_resume_directory_change_before_mutation(tmp_path: Path) -> None:
    async def run(record: DelegationTask) -> str:
        assert record.working_directory == str(tmp_path)
        return 'finished'

    adapter = TypeAdapter(DelegationTask)
    async with DelegationTasks().opened() as owner:
        await owner.delegate(
            agent_name='worker',
            prompt='inspect',
            conversation_id='parent',
            model=None,
            background=False,
            resume=None,
            run=run,
            working_directory=str(tmp_path),
        )
        (record,) = owner.records.values()
        saved = adapter.dump_python(record, mode='json')
        with pytest.raises(ModelRetry, match='cannot change its working directory'):
            await owner.delegate(
                agent_name='worker',
                prompt='changed prompt',
                conversation_id='parent',
                model='changed-model',
                background=False,
                resume=record.id,
                run=run,
                working_directory=str(tmp_path / 'elsewhere'),
            )
        assert adapter.dump_python(record, mode='json') == saved


async def test_rejected_resume_directory_does_not_consume_call_budget(tmp_path: Path) -> None:
    elsewhere = tmp_path / 'elsewhere'
    elsewhere.mkdir()

    async def resolve(ctx: RunContext[object], request: DelegationWorkspaceRequest) -> Workspace:
        return Workspace(LocalWorkspaceBackend(request.directory))

    capability = SubAgents[object](
        agents=[SubAgent(Agent(TestModel(custom_output_text='finished'), name='worker'), max_calls=2)],
        workspace_resolver=resolve,
    )
    steps = iter(
        [
            ('first', {'working_directory': str(tmp_path)}),
            ('invalid', {'resume': None, 'working_directory': str(elsewhere)}),
            ('valid', {'resume': None}),
        ]
    )

    async with DelegationTasks().opened() as owner:

        def delegate(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
            try:
                task, args = next(steps)
            except StopIteration:
                return ModelResponse(parts=[TextPart('done')])
            if 'resume' in args:
                (record,) = owner.records.values()
                args = {**args, 'resume': record.id}
            return ModelResponse(parts=[ToolCallPart('delegate_task', {'agent_name': 'worker', 'task': task, **args})])

        parent = Agent(FunctionModel(delegate), deps_type=object, capabilities=[capability])
        with owner.bind():
            result = await parent.run('go', deps=object())

        (record,) = owner.records.values()
        assert record.generation == 2

    returns = [
        part
        for message in result.all_messages()
        if isinstance(message, ModelRequest)
        for part in message.parts
        if isinstance(part, ToolReturnPart)
    ]
    first, invalid, valid = returns
    assert first.outcome == 'success'
    assert invalid.outcome == 'retried'
    assert 'cannot change its working directory' in invalid.model_response_str()
    assert valid.outcome == 'success'
    assert 'finished' in valid.model_response_str()


async def test_directory_requires_resolver_and_old_records_keep_defaults(tmp_path: Path) -> None:
    child = Agent(TestModel(custom_output_text='done'), name='worker')
    capability = SubAgents[object](agents=[SubAgent(child)])
    toolset = delegating(capability)
    ctx = RunContext(deps=object(), model=TestModel(), usage=RunUsage(), conversation_id='parent')
    with pytest.raises(ModelRetry, match='requires'):
        await toolset.delegate_task(ctx, 'worker', 'inspect', working_directory=str(tmp_path))
    async with DelegationTasks().opened() as owner:
        with owner.bind():
            await toolset.delegate_task(ctx, 'worker', 'inspect')
            (record,) = owner.records.values()
            with pytest.raises(ModelRetry, match='cannot change its working directory'):
                await toolset.delegate_task(ctx, 'worker', 'again', resume=record.id, working_directory=str(tmp_path))
    old = TypeAdapter(DelegationTask).validate_json(
        '{"id":"old","agent_name":"worker","prompt":"inspect","conversation_id":"parent"}'
    )
    assert old.working_directory is None


async def test_resolver_errors_and_composition(tmp_path: Path) -> None:
    async def resolve(ctx: RunContext[object], request: DelegationWorkspaceRequest) -> Workspace:
        raise ModelRetry('directory refused')

    async def other(ctx: RunContext[object], request: DelegationWorkspaceRequest) -> Workspace:
        return Workspace(LocalWorkspaceBackend(tmp_path))  # pragma: no cover

    capability = SubAgents[object](agents=[SubAgent(Agent(TestModel(), name='worker'))], workspace_resolver=resolve)
    toolset = delegating(capability)
    ctx = RunContext(deps=object(), model=TestModel(), usage=RunUsage())
    with pytest.raises(ModelRetry, match='directory refused'):
        await toolset.delegate_task(ctx, 'worker', 'inspect', working_directory='missing')
    with pytest.raises(UserError, match='workspace_resolver'):
        Agent(TestModel(), capabilities=[capability, SubAgents(workspace_resolver=other)])


async def test_durable_directory_override_is_rejected(tmp_path: Path) -> None:
    pytest.importorskip('temporalio')
    from pydantic_ai.durable_exec.temporal import TemporalRunContext

    async def resolve(ctx: RunContext[object], request: DelegationWorkspaceRequest) -> Workspace:
        raise AssertionError('resolver must not run')  # pragma: no cover

    capability = SubAgents[object](agents=[SubAgent(Agent(TestModel(), name='worker'))], workspace_resolver=resolve)
    toolset = delegating(capability)
    with pytest.raises(ModelRetry, match='durable or remote'):
        await toolset.delegate_task(
            TemporalRunContext[object](deps=None, tool_name='delegate_task'),
            'worker',
            'inspect',
            working_directory='policy',
        )


async def test_remote_directory_override_is_rejected(tmp_path: Path) -> None:
    from pydantic_ai_harness.sub_agents import InMemoryTransport, RemoteSubAgent

    async def resolve(ctx: RunContext[object], request: DelegationWorkspaceRequest) -> Workspace:
        raise AssertionError('resolver must not run')  # pragma: no cover

    capability = SubAgents[object](
        task_control=TaskControl(remote_agents=[RemoteSubAgent(name='remote')], transport=InMemoryTransport()),
        workspace_resolver=resolve,
    )
    toolset = delegating(capability)
    ctx = RunContext(deps=object(), model=TestModel(), usage=RunUsage())
    async with DelegationTasks().opened() as owner:
        with owner.bind(), pytest.raises(ModelRetry, match='durable or remote'):
            await toolset.delegate_task(ctx, 'remote', 'inspect', working_directory=str(tmp_path))


async def test_nested_plain_task_resume_uses_the_parent_conversation() -> None:
    capability = SubAgents[object](agents=[SubAgent(Agent(TestModel(custom_output_text='child'), name='worker'))])
    toolset = delegating(capability)
    async with DelegationTasks().opened() as owner:
        with owner.bind():

            async def nested(parent: DelegationTask) -> str:
                ctx = RunContext(deps=object(), model=TestModel(), usage=RunUsage(), conversation_id=parent.id)
                await toolset.delegate_task(ctx, 'worker', 'first')
                child = next(record for record in owner.records.values() if record.parent_id == parent.id)
                await toolset.delegate_task(ctx, 'worker', 'resume', resume=child.id)
                assert child.generation == 2 and child.conversation_id == 'root'
                return 'nested complete'

            await owner.delegate(
                agent_name='parent',
                prompt='delegate',
                conversation_id='root',
                model=None,
                background=False,
                resume=None,
                run=nested,
            )
