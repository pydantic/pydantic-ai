"""The durable workspace layer, exercised through a fake in-process engine.

Not VCR tests: nothing here talks to a model provider, and the behavior under test is where each
workspace call executes (in a durable unit, or directly inside one), which a recording could not
observe. Each engine's own suite covers the same scenarios against its real runtime; this file pins
the engine-agnostic contract the base owns: one `ensure` unit per run, unit-per-call dispatch from
workflow code, direct calls inside units, errors crossing as data, and what `workspace=` accepts
inside a container.
"""

from __future__ import annotations

import errno
import pickle
import uuid
from collections.abc import Awaitable, Callable
from pathlib import Path
from typing import Any

import anyio
import pytest
from inline_snapshot import snapshot

from pydantic_ai import Agent, RunContext, UserError
from pydantic_ai._run_context import get_current_run_context
from pydantic_ai.capabilities import AbstractCapability, Capability, LocalWorkspace, WrapperCapability
from pydantic_ai.capabilities.abstract import CapabilityOrdering, WrapRunHandler
from pydantic_ai.durable_exec import (
    JSON_CODEC,
    BaseDurabilityCapability,
    CallableOperationBackend,
    DurabilityEngineSpec,
    DurableOperationId,
    JournalOperationNamer,
    RoleBasedOperationConfig,
)
from pydantic_ai.durable_exec._workspace import (
    WORKSPACE_OPERATION_ID,
    DurableWorkspace,
    WorkspaceCall,
    WorkspaceCallError,
    WorkspaceCallResult,
    error_as_data,
    execute_call,
    raise_error,
)
from pydantic_ai.exceptions import PydanticAIDeprecationWarning
from pydantic_ai.models.test import TestModel
from pydantic_ai.run import AgentRunResult
from pydantic_ai.usage import RunUsage
from pydantic_ai.workspaces import (
    AuthorityWorkspace,
    FileEntry,
    LocalWorkspaceBackend,
    PathPolicyWorkspace,
    ReadOnlyWorkspace,
    Workspace,
    WorkspaceBackend,
    WorkspaceError,
    WorkspaceOutputLimitError,
    WorkspaceReadOnlyError,
    WorkspaceRef,
    WorkspaceTimeoutError,
    WorkspaceUnavailableError,
    WrapperWorkspace,
)

from ..workspace_fakes import FakeWorkspace, InMemoryProvider, WorkspaceCapability


class _Backend(CallableOperationBackend[dict[str, Any]]):
    def __init__(self, durability: FakeDurability) -> None:
        super().__init__(
            namer=JournalOperationNamer(durability.name),
            config=RoleBasedOperationConfig(model={}, event={}, capability={}, tool={}),
        )
        self._durability = durability

    async def execute(
        self,
        *,
        operation_id: DurableOperationId,
        name: str,
        body: Callable[[], Awaitable[object]],
        cache_key: tuple[object, ...],
        config: dict[str, Any],
    ) -> object:
        if operation_id == WORKSPACE_OPERATION_ID:
            call = cache_key[0]
            assert isinstance(call, WorkspaceCall)
            name = f'{name}:{call.method}'
            self._durability.calls.append(call)
        self._durability.units.append(name)
        return await body()


class FakeDurability(BaseDurabilityCapability[Any]):
    """An in-process engine that journals nothing but records which units ran."""

    engine_spec = DurabilityEngineSpec(
        engine_name='Fake',
        durable_unit_noun='unit',
        durable_container_noun='journal',
        codec=JSON_CODEC,
    )
    in_container = True

    def __init__(self, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self.units: list[str] = []
        self.calls: list[WorkspaceCall] = []

    @property
    def in_durable_context(self) -> bool:
        return self.in_container

    def get_durable_operation_backend(self) -> _Backend:
        return _Backend(self)


class TransparentDurability(FakeDurability):
    in_container = False


class FreshWorkspaces(AbstractCapability[Any]):
    """A factory-style supplier: a new backend per call, attaching when a ref is given."""

    def __init__(self) -> None:
        self.backends: list[FakeWorkspace] = []

    def get_workspace(self, ctx: RunContext[Any], *, ref: WorkspaceRef | None) -> WorkspaceBackend | None:
        if ref is not None and ref.provider != 'fake':
            return None
        backend = FakeWorkspace(ref.id if ref is not None else 'fresh', ref=ref)
        self.backends.append(backend)
        return backend


async def test_an_engine_without_default_ids_keeps_fresh_uuid7s() -> None:
    """An engine built on the public base supplies no replay-stable `run_id`, so the defaults stay UUID7s."""
    agent = Agent(TestModel(), name='engine_without_default_ids', capabilities=[FakeDurability()])
    result = await agent.run('Hello.')
    assert [uuid.UUID(result.run_id).version, uuid.UUID(result.conversation_id).version] == [7, 7]


def _run_context() -> RunContext[None]:
    return RunContext(deps=None, model=TestModel(), usage=RunUsage())


def _workspace_units(durability: FakeDurability) -> list[str]:
    # `for_agent` binds a shallow copy, so the user's instance shares the recorded list but not the name.
    return [name.split('workspace.call:')[1] for name in durability.units if 'workspace.call:' in name]


async def test_ensure_runs_once_before_hooks_and_every_side_shares_one_environment() -> None:
    """`ensure` runs before `before_run`, a hook's call is a unit, a tool's call is direct, and the result's is a unit."""
    supplier = FreshWorkspaces()
    durability = FakeDurability()
    seen: list[str] = []

    class Hook(AbstractCapability[Any]):
        async def before_run(self, ctx: RunContext[Any]) -> None:
            ref = ctx.workspace.ref
            assert ref is not None
            seen.append(f'before_run:{ref.id}')
            await ctx.workspace.write_text('note.txt', 'from the hook')

    agent = Agent(TestModel(call_tools=['probe']), name='ws', capabilities=[Hook(), supplier, durability])

    @agent.tool
    async def probe(ctx: RunContext[Any]) -> str:
        assert isinstance(ctx.workspace, DurableWorkspace)
        return await ctx.workspace.read_text('note.txt')

    result = await agent.run('go')

    assert result.output == snapshot('{"probe":"from the hook"}')
    assert seen == ['before_run:fake-fresh']
    assert result.workspace.ref == WorkspaceRef(provider='fake', id='fake-fresh')
    # The result's workspace still dispatches units after the run, inside the container.
    assert await result.workspace.exists('note.txt') is True
    assert _workspace_units(durability) == snapshot(['ensure', 'write_bytes', 'exists'])
    # `ensure` created one environment on the live backend an in-process unit shares with the
    # container, so nothing was rebuilt or reattached.
    used = [backend for backend in supplier.backends if backend.create_calls or backend.attach_calls]
    assert [(backend.name, backend.create_calls, backend.attach_calls) for backend in used] == snapshot(
        [('fresh', 1, 0)]
    )


async def test_a_backend_finds_the_runs_context_inside_the_unit() -> None:
    """A backend method takes no `ctx`, so the workspace unit installs the run's context as the current one."""
    seen: list[RunContext[Any] | None] = []

    class ContextReadingWorkspace(FakeWorkspace):
        async def exists(self, path: str) -> bool:
            seen.append(get_current_run_context())
            return await super().exists(path)

    class Supplier(AbstractCapability[Any]):
        def get_workspace(self, ctx: RunContext[Any], *, ref: WorkspaceRef | None) -> WorkspaceBackend | None:
            return ContextReadingWorkspace('ctx', ref=ref)

    agent = Agent(TestModel(), name='ws', capabilities=[Supplier(), FakeDurability()])
    result = await agent.run('go')

    # After the run there is no current run context outside the unit, so only the unit can have installed it.
    assert get_current_run_context() is None
    assert await result.workspace.exists('note.txt') is False
    assert [ctx.run_id if ctx is not None else None for ctx in seen] == [result.run_id]


async def test_working_dir_and_resolve_answer_locally_after_ensure() -> None:
    durability = FakeDurability()
    agent = Agent(TestModel(), name='ws', capabilities=[WorkspaceCapability(), durability])

    result = await agent.run('go')

    assert await result.workspace.working_dir() == '/workspace'
    assert await result.workspace.resolve('a/b') == '/workspace/a/b'
    assert await result.workspace.resolve('/abs/../x') == '/x'
    assert _workspace_units(durability) == ['ensure']


async def test_parallel_first_uses_share_one_ensure() -> None:
    """Two hooks touching the workspace at once, before the companion's eager `ensure`, take the lazy path once."""
    supplier = FreshWorkspaces()
    durability = FakeDurability()

    class EarlyWrapRun(AbstractCapability[Any]):
        # Listed before the durability's companion, so this wraps outside it and its
        # pre-handler code runs before the eager `ensure`.
        def get_ordering(self) -> CapabilityOrdering:
            return CapabilityOrdering(position='outermost')

        async def wrap_run(self, ctx: RunContext[Any], *, handler: WrapRunHandler) -> AgentRunResult[Any]:
            assert ctx.workspace.ref is None
            async with anyio.create_task_group() as tg:
                tg.start_soon(ctx.workspace.write_text, 'a.txt', 'a')
                tg.start_soon(ctx.workspace.write_text, 'b.txt', 'b')
                tg.start_soon(ctx.workspace.working_dir)
            return await handler()

    agent = Agent(TestModel(), name='ws', capabilities=[EarlyWrapRun(), supplier, durability])
    result = await agent.run('go')

    assert result.workspace.ref == WorkspaceRef(provider='fake', id='fake-fresh')
    assert _workspace_units(durability) == snapshot(['ensure', 'write_bytes', 'write_bytes'])
    assert sum(backend.create_calls for backend in supplier.backends) == 1


async def test_policy_wrapper_is_enforced_inside_the_unit(tmp_path: Path) -> None:
    durability = FakeDurability()
    agent = Agent(TestModel(), name='ws', capabilities=[LocalWorkspace(tmp_path, read_only=True), durability])

    result = await agent.run('go')

    assert isinstance(result.workspace, DurableWorkspace)
    assert isinstance(result.workspace.wrapped, ReadOnlyWorkspace)
    with pytest.raises(WorkspaceReadOnlyError, match='read-only'):
        await result.workspace.write_text('x.txt', 'x')
    assert _workspace_units(durability) == ['ensure', 'write_bytes']


async def test_a_run_level_workspace_policy_is_rejected(tmp_path: Path) -> None:
    """Units rebuild the workspace from the agent's capabilities, so a run-level read-only flag would be lost."""
    agent = Agent(TestModel(), name='ws', capabilities=[LocalWorkspace(tmp_path), FakeDurability()])

    with pytest.raises(UserError, match='the workspace comes from the capabilities the agent is built with'):
        await agent.run('go', capabilities=[LocalWorkspace(tmp_path, read_only=True)])


class PolicyWorkspace(WrapperWorkspace):
    def __init__(self, wrapped: Workspace, mode: str):
        super().__init__(wrapped)
        self.mode = mode

    def durable_policy(self) -> tuple[object, ...]:
        return (self.mode,)


class PolicyCapability(WrapperCapability[Any]):
    def __init__(self, wrapped: AbstractCapability[Any], mode: str):
        super().__init__(wrapped)
        self.mode = mode

    def get_workspace(self, ctx: RunContext[Any], *, ref: WorkspaceRef | None) -> WorkspaceBackend | None:
        delegated = super().get_workspace(ctx, ref=ref)
        if delegated is None:
            return None
        workspace = delegated if isinstance(delegated, Workspace) else Workspace(delegated)
        return PolicyWorkspace(workspace, self.mode)


async def test_a_run_level_policy_with_the_same_wrapper_type_is_rejected(tmp_path: Path) -> None:
    agent = Agent(
        TestModel(),
        name='ws',
        capabilities=[PolicyCapability(LocalWorkspace(tmp_path), 'open'), FakeDurability()],
    )

    with pytest.raises(UserError, match='the workspace comes from the capabilities the agent is built with'):
        await agent.run('go', capabilities=[PolicyCapability(LocalWorkspace(tmp_path), 'closed')])


async def test_a_matching_run_level_policy_is_kept(tmp_path: Path) -> None:
    agent = Agent(
        TestModel(),
        name='ws',
        capabilities=[PolicyCapability(LocalWorkspace(tmp_path), 'open'), FakeDurability()],
    )

    result = await agent.run('go', capabilities=[PolicyCapability(LocalWorkspace(tmp_path), 'open')])

    assert isinstance(result.workspace, DurableWorkspace)
    assert isinstance(result.workspace.wrapped, PolicyWorkspace)
    assert result.workspace.wrapped.durable_policy() == ('open',)


async def test_an_explicit_workspace_policy_with_the_same_wrapper_type_is_rejected(tmp_path: Path) -> None:
    agent = Agent(
        TestModel(),
        name='ws',
        capabilities=[PolicyCapability(LocalWorkspace(tmp_path), 'open'), FakeDurability()],
    )

    with pytest.raises(UserError, match=r'a `workspace=` policy would be lost'):
        await agent.run('go', workspace=PolicyWorkspace(Workspace(LocalWorkspaceBackend(tmp_path)), 'closed'))


async def test_a_matching_explicit_workspace_policy_is_kept(tmp_path: Path) -> None:
    agent = Agent(
        TestModel(),
        name='ws',
        capabilities=[PolicyCapability(LocalWorkspace(tmp_path), 'open'), FakeDurability()],
    )

    result = await agent.run('go', workspace=PolicyWorkspace(Workspace(LocalWorkspaceBackend(tmp_path)), 'open'))

    assert isinstance(result.workspace, DurableWorkspace)
    assert isinstance(result.workspace.wrapped, PolicyWorkspace)
    assert result.workspace.wrapped.durable_policy() == ('open',)


async def test_an_explicit_workspace_with_another_authority_is_rejected(tmp_path: Path) -> None:
    agent = Agent(TestModel(), name='ws', capabilities=[LocalWorkspace(tmp_path, authority='user'), FakeDurability()])
    backend = LocalWorkspaceBackend(tmp_path)

    with pytest.raises(UserError, match=r'a `workspace=` policy would be lost'):
        await agent.run('go', workspace=AuthorityWorkspace(Workspace(backend), authority='none'))

    result = await agent.run('go', workspace=AuthorityWorkspace(Workspace(backend), authority='user'))
    assert isinstance(result.workspace, DurableWorkspace)
    assert result.workspace.authority == 'user'


async def test_path_authority_survives_the_durable_layer(tmp_path: Path) -> None:
    (tmp_path / 'vendor').mkdir()
    (tmp_path / 'link.md').symlink_to(tmp_path / 'vendor' / 'AGENTS.md')
    durability = FakeDurability()
    agent = Agent(
        TestModel(call_tools=['probe']),
        name='ws',
        capabilities=[LocalWorkspace(tmp_path, authority={'vendor': 'none'}), durability],
    )

    @agent.tool
    async def probe(ctx: RunContext[Any]) -> list[str]:
        return [await ctx.workspace.authority_of(path) for path in ('AGENTS.md', 'vendor/AGENTS.md', 'link.md')]

    result = await agent.run('go')
    assert result.output == '{"probe":["operator","none","none"]}'
    # Called outside a unit, the symlink resolution it needs runs in units.
    durability.units.clear()
    assert await result.workspace.authority_of('link.md') == 'none'
    assert durability.units and all(unit.endswith('workspace.call:realpath') for unit in durability.units)

    backend = LocalWorkspaceBackend(tmp_path)
    with pytest.raises(UserError, match=r'a `workspace=` policy would be lost'):
        await agent.run(
            'go',
            workspace=AuthorityWorkspace(Workspace(backend), authority={'vendor': 'user'}),
        )
    # The public form of the capability's own levels states the same policy, so it's kept.
    result = await agent.run('go', workspace=AuthorityWorkspace(Workspace(backend), authority={'vendor': 'none'}))
    assert result.output == '{"probe":["operator","none","none"]}'


async def test_the_capability_and_a_run_workspace_state_one_durable_policy(tmp_path: Path) -> None:
    backend = LocalWorkspaceBackend(tmp_path)
    run_level = AuthorityWorkspace(Workspace(backend), authority={'.': 'user', 'vendor': 'none'})
    with pytest.warns(
        PydanticAIDeprecationWarning,
        match=r'`LocalWorkspace\(path_authority=\.\.\.\)` is deprecated and will be removed in v3; '
        r'pass one `authority` mapping',
    ):
        deprecated = LocalWorkspace(tmp_path, authority='user', path_authority={'vendor': 'none'})
    for capability in (LocalWorkspace(tmp_path, authority={'.': 'user', 'vendor': 'none'}), deprecated):
        workspace = capability.get_workspace(_run_context(), ref=None)
        assert isinstance(workspace, AuthorityWorkspace)
        assert workspace.durable_policy() == run_level.durable_policy() == ('user', {'vendor': 'none'})

    agent = Agent(TestModel(), name='ws', capabilities=[deprecated, FakeDurability()])
    result = await agent.run('go', workspace=run_level)
    assert isinstance(result.workspace, DurableWorkspace)
    assert await result.workspace.authority_of('vendor/AGENTS.md') == 'none'


class DeniedPaths(WrapperCapability[object]):
    def __init__(self, wrapped: AbstractCapability[object], denied: tuple[str, ...]):
        super().__init__(wrapped)
        self.denied = denied

    def get_workspace(self, ctx: RunContext[object], *, ref: WorkspaceRef | None) -> WorkspaceBackend | None:
        delegated = super().get_workspace(ctx, ref=ref)
        if delegated is None:
            return None
        workspace = delegated if isinstance(delegated, Workspace) else Workspace(delegated)
        return PathPolicyWorkspace(workspace, denied_patterns=self.denied)


async def test_path_patterns_survive_the_durable_layer(tmp_path: Path) -> None:
    (tmp_path / '.env').write_text('TOKEN=1')
    (tmp_path / 'notes.txt').write_text('notes')
    durability = FakeDurability()
    agent = Agent(TestModel(), name='ws', capabilities=[DeniedPaths(LocalWorkspace(tmp_path), ('.env',)), durability])

    result = await agent.run('go')

    assert isinstance(result.workspace, DurableWorkspace)
    assert isinstance(result.workspace.wrapped, PathPolicyWorkspace)
    with pytest.raises(PermissionError, match='denied by pattern'):
        await result.workspace.read_bytes('.env')
    assert [entry.name for entry in await result.workspace.list_dir('.')] == ['notes.txt']
    assert _workspace_units(durability) == ['ensure', 'read_bytes', 'list_dir']

    backend = LocalWorkspaceBackend(tmp_path)
    with pytest.raises(UserError, match=r'a `workspace=` policy would be lost'):
        await agent.run('go', workspace=PathPolicyWorkspace(Workspace(backend), denied_patterns=('secrets',)))
    kept = await agent.run('go', workspace=PathPolicyWorkspace(Workspace(backend), denied_patterns=('.env',)))
    assert isinstance(kept.workspace, DurableWorkspace)
    other = WorkspaceRef(provider='other', id='nope')
    assert DeniedPaths(LocalWorkspace(tmp_path), ()).get_workspace(_run_context(), ref=other) is None


def test_a_policy_capability_follows_the_wrapped_answer(tmp_path: Path) -> None:
    capability = PolicyCapability(LocalWorkspace(tmp_path), 'open')
    assert capability.get_workspace(_run_context(), ref=WorkspaceRef(provider='other', id='nope')) is None

    read_only = PolicyCapability(LocalWorkspace(tmp_path, read_only=True), 'open').get_workspace(
        _run_context(), ref=None
    )
    assert isinstance(read_only, PolicyWorkspace)
    assert read_only.durable_policy() == ('open',)


async def test_expected_errors_cross_as_data_and_re_raise(tmp_path: Path) -> None:
    durability = FakeDurability()
    agent = Agent(TestModel(), name='ws', capabilities=[LocalWorkspace(tmp_path), durability])
    result = await agent.run('go')
    (tmp_path / 'latin.txt').write_bytes(b'caf\xe9')

    with pytest.raises(FileNotFoundError):
        await result.workspace.read_bytes('missing.txt')
    with pytest.raises(UnicodeDecodeError) as error:
        await result.workspace.read_text('latin.txt')
    assert error.value.object == b'caf\xe9'
    with pytest.raises(TypeError):
        await result.workspace.run('echo hi')
    # Every failure was a completed unit, not a failed one.
    assert _workspace_units(durability) == ['ensure', 'read_bytes', 'read_bytes', 'run']


async def test_backend_is_not_reachable_from_workflow_code() -> None:
    supplier = WorkspaceCapability()
    agent = Agent(TestModel(), name='ws', capabilities=[supplier, FakeDurability()])
    result = await agent.run('go')

    with pytest.raises(UserError, match=r'`workspace\.backend` is not available in durable workflow code'):
        result.workspace.backend
    # Nested wrappers are still reachable for callers that only want to inspect the chain.
    assert isinstance(result.workspace, DurableWorkspace)
    assert result.workspace.wrapped.backend is supplier.backend


async def test_ensure_rejects_a_backend_without_a_ref() -> None:
    class RefLess(FakeWorkspace):
        @property
        def ref(self) -> None:
            return None

    agent = Agent(TestModel(), name='ws', capabilities=[WorkspaceCapability(RefLess('refless')), FakeDurability()])

    with pytest.raises(UserError, match='must report its `ref` once an operation has completed'):
        await agent.run('go')


async def test_an_unexpected_backend_error_fails_the_unit() -> None:
    class Flaky(FakeWorkspace):
        async def read_bytes(self, path: str) -> bytes:
            raise ConnectionError('provider hiccup')

    agent = Agent(TestModel(), name='ws', capabilities=[WorkspaceCapability(Flaky('flaky')), FakeDurability()])
    result = await agent.run('go')

    with pytest.raises(ConnectionError, match='provider hiccup'):
        await result.workspace.read_text('x.txt')


async def test_ensure_failure_surfaces_as_the_workspace_error(tmp_path: Path) -> None:
    class Dead(FakeWorkspace):
        async def working_dir(self) -> str:
            raise WorkspaceUnavailableError('environment expired')

    agent = Agent(TestModel(), name='ws', capabilities=[WorkspaceCapability(Dead('dead')), FakeDurability()])

    with pytest.raises(WorkspaceUnavailableError, match='environment expired'):
        await agent.run('go')

    # A local ref precedes any operation, so `ensure` is what surfaces a directory that is gone.
    durability = FakeDurability()
    missing = Agent(TestModel(), name='ws', capabilities=[LocalWorkspace(tmp_path / 'missing'), durability])
    with pytest.raises(WorkspaceUnavailableError, match='does not exist'):
        await missing.run('go')
    assert _workspace_units(durability) == ['ensure']


async def test_durable_agent_outside_the_container_keeps_the_selected_workspace() -> None:
    supplier = WorkspaceCapability()
    observed: list[Workspace] = []
    agent = Agent(TestModel(call_tools=['probe']), name='ws', capabilities=[supplier, TransparentDurability()])

    @agent.tool
    async def probe(ctx: RunContext[Any]) -> str:
        observed.append(ctx.workspace)
        return 'ok'

    result = await agent.run('go')

    assert type(result.workspace) is Workspace
    assert result.workspace is observed[0]
    assert result.workspace.backend is supplier.backend
    durability = TransparentDurability.from_agent(agent)
    assert durability is not None
    assert [name for name in durability.units if 'workspace.call' in name] == []


async def test_result_workspace_calls_directly_once_the_container_has_ended() -> None:
    """Every method of a `DurableWorkspace` reaches the wrapped workspace once no container is active."""
    supplier = WorkspaceCapability(FakeWorkspace('direct', files={'/workspace/seed.txt': b'seed\n'}))
    durability = FakeDurability()
    agent = Agent(TestModel(), name='ws', capabilities=[supplier, durability])
    result = await agent.run('go')
    workspace = result.workspace
    assert isinstance(workspace, DurableWorkspace)

    bound = FakeDurability.from_agent(agent)
    assert bound is not None
    bound.in_container = False
    assert workspace.backend is supplier.backend
    await workspace.write_text('after.txt', 'done')
    await workspace.write_bytes('after.bin', b'\x00')
    await workspace.make_dir('sub')
    assert await workspace.read_text('after.txt') == 'done'
    assert await workspace.read_bytes('after.bin') == b'\x00'
    assert (await workspace.stat('after.txt')).size == 4
    assert {entry.name for entry in await workspace.list_dir('.')} >= {'after.txt', 'after.bin', 'seed.txt'}
    assert (await workspace.run(['true'])).stdout == 'connected'
    assert await workspace.working_dir() == '/workspace'
    await workspace.remove('after.bin')
    assert await workspace.exists('after.bin') is False
    assert await workspace.realpath('sub/../after.txt') == '/workspace/after.txt'
    assert _workspace_units(durability) == ['ensure']

    # A wrapper that never ran `ensure` asks the wrapped workspace for its working directory too.
    unensured = DurableWorkspace(
        Workspace(FakeWorkspace('never')), durability=TransparentDurability(), ctx=_run_context()
    )
    assert await unensured.working_dir() == '/workspace'


async def test_no_units_are_bound_without_a_construction_time_supplier() -> None:
    """Attaching a workspace per run inside the container is then refused rather than run non-durably."""
    durability = FakeDurability()
    supplier = WorkspaceCapability()
    with pytest.raises(UserError, match='no capability supplied workspaces when the agent was constructed'):
        await Agent(TestModel(), name='ws', capabilities=[durability]).run('go', capabilities=[supplier])


async def test_a_wrapper_capability_supplying_workspaces_binds_the_units() -> None:
    class SuppliesThroughWrapper(WrapperCapability[Any]):
        def get_workspace(self, ctx: RunContext[Any], *, ref: WorkspaceRef | None) -> WorkspaceBackend | None:
            return FakeWorkspace('wrapped', ref=ref)

    durability = FakeDurability()
    agent = Agent(TestModel(), name='ws', capabilities=[SuppliesThroughWrapper(Capability(id='inner')), durability])

    result = await agent.run('go')

    assert result.workspace.ref == WorkspaceRef(provider='fake', id='fake-wrapped')
    assert _workspace_units(durability) == ['ensure']


async def test_explicit_workspace_argument_inside_the_container() -> None:
    """A live instance is only accepted for its identity, and only when a capability claims it."""
    supplier = FreshWorkspaces()
    durability = FakeDurability()
    agent = Agent(TestModel(), name='ws', capabilities=[supplier, durability])
    first = await agent.run('go')

    # A previous result's `DurableWorkspace` unwraps to its ref; the run attaches through the capability.
    second = await agent.run('again', workspace=first.workspace)
    assert second.workspace is not first.workspace
    assert second.workspace.ref == first.workspace.ref
    assert isinstance(second.workspace, DurableWorkspace)
    assert second.workspace.wrapped.backend is supplier.backends[-1]

    # A live instance whose ref a capability recognizes is replaced by the capability-built one.
    third = await agent.run('once more', workspace=FakeWorkspace('x', ref=WorkspaceRef(provider='fake', id='x')))
    assert third.workspace.ref == WorkspaceRef(provider='fake', id='x')
    assert supplier.backends[-1].attach_calls == 1

    with pytest.raises(UserError, match='it has no `WorkspaceRef` yet'):
        await agent.run('nope', workspace=FakeWorkspace('unborn'))
    with pytest.raises(UserError, match="no capability on this agent recognizes workspace 'y' from provider 'other'"):
        await agent.run('nope', workspace=FakeWorkspace('y', ref=WorkspaceRef(provider='other', id='y')))
    with pytest.raises(UserError, match='belongs on that capability'):
        await agent.run('nope', workspace=ReadOnlyWorkspace(Workspace(FakeWorkspace('policy'))))


async def test_explicit_bare_backend_keeps_capability_policy(tmp_path: Path) -> None:
    agent = Agent(TestModel(), name='ws', capabilities=[LocalWorkspace(tmp_path, read_only=True), FakeDurability()])
    result = await agent.run('go', workspace=LocalWorkspaceBackend(tmp_path))
    assert result.workspace.read_only


async def test_forwarded_durable_workspace_without_a_ref_asks_for_a_fresh_environment() -> None:
    supplier = FreshWorkspaces()
    durability = FakeDurability()
    agent = Agent(TestModel(), name='ws', capabilities=[supplier, durability])
    unensured = DurableWorkspace(Workspace(FakeWorkspace('parent')), durability=durability, ctx=_run_context())

    result = await agent.run('go', workspace=unensured)

    assert result.workspace.ref == WorkspaceRef(provider='fake', id='fake-fresh')

    declining = Agent(TestModel(), name='ws', capabilities=[LocalWorkspace('/tmp'), durability])
    other = DurableWorkspace(Workspace(FakeWorkspace('parent')), durability=durability, ctx=_run_context())
    # `LocalWorkspace` supplies without a ref, so this claims a fresh local workspace instead.
    assert (await declining.run('go', workspace=other)).workspace.ref == WorkspaceRef(provider='local', id='/tmp')


async def test_sub_agent_run_from_a_unit_uses_the_forwarded_workspace_directly() -> None:
    """Inside a unit the container check may still hold; the unit marker keeps the sub-run direct."""
    supplier = WorkspaceCapability()
    durability = FakeDurability()
    child = Agent(TestModel(call_tools=['child_probe']), name='child', capabilities=[supplier, durability])
    parent = Agent(TestModel(call_tools=['delegate']), name='parent', capabilities=[supplier, durability])
    child_workspaces: list[Workspace] = []

    @child.tool
    async def child_probe(ctx: RunContext[Any]) -> str:
        child_workspaces.append(ctx.workspace)
        return await ctx.workspace.read_text('shared.txt')

    @parent.tool
    async def delegate(ctx: RunContext[Any]) -> str:
        await ctx.workspace.write_text('shared.txt', 'from parent')
        return (await child.run('go', workspace=ctx.workspace)).output

    result = await parent.run('go')

    assert result.output == snapshot('{"delegate":"{\\"child_probe\\":\\"from parent\\"}"}')
    # The child saw the parent's live durable workspace, and its calls went direct: one `ensure`
    # for the parent run, and no unit for anything the tools did.
    assert type(child_workspaces[0]) is DurableWorkspace
    assert [name for name in durability.units if 'workspace.call' in name] == [
        'parent__capability__workspace.call:ensure'
    ]


async def test_every_method_runs_as_a_unit_against_a_provider_environment() -> None:
    provider = InMemoryProvider()
    durability = FakeDurability()
    agent = Agent(TestModel(), name='ws', capabilities=[provider.capability(), durability])
    result = await agent.run('go')
    workspace = result.workspace

    await workspace.make_dir('sub')
    await workspace.write_text('sub/a.txt', 'alpha')
    await workspace.write_bytes('b.bin', b'\x00\x01')
    assert (await workspace.run(['ls'])).stdout == 'ran:ls'
    assert (await workspace.stat('sub/a.txt')).size == 5
    assert [entry.name for entry in await workspace.list_dir('.')] == ['b.bin', 'sub']
    assert await workspace.exists('b.bin') is True
    assert await workspace.realpath('sub/../b.bin') == '/remote/b.bin'
    await workspace.remove('b.bin')
    assert await workspace.exists('b.bin') is False
    with pytest.raises(FileNotFoundError):
        await workspace.remove('b.bin')
    with pytest.raises(FileNotFoundError):
        await workspace.stat('b.bin')
    with pytest.raises(FileNotFoundError):
        await workspace.read_bytes('b.bin')
    with pytest.raises(TypeError, match='shell'):
        await workspace.run('ls', shell=False)
    assert _workspace_units(durability) == snapshot(
        [
            'ensure',
            'make_dir',
            'write_bytes',
            'write_bytes',
            'run',
            'stat',
            'list_dir',
            'exists',
            'realpath',
            'remove',
            'exists',
            'remove',
            'stat',
            'read_bytes',
            'run',
        ]
    )
    assert provider.log == ['create:env-1']

    # A ref from another provider is declined, and a ref to a vanished environment cannot attach.
    with pytest.raises(UserError, match="Workspace `other:x` was passed to the run, but none of the agent's"):
        await agent.run('go', workspace=WorkspaceRef(provider='other', id='x'))
    with pytest.raises(WorkspaceUnavailableError, match="environment 'expired' does not exist"):
        await agent.run('go', workspace=WorkspaceRef(provider='fake', id='expired'))


async def test_run_journals_cwd_and_checks_it_inside_the_unit(tmp_path: Path) -> None:
    (tmp_path / 'sub').mkdir()
    durability = FakeDurability()
    agent = Agent(TestModel(), name='ws', capabilities=[LocalWorkspace(tmp_path), durability])
    workspace = (await agent.run('go')).workspace

    assert (await workspace.run(['pwd'], cwd='sub')).stdout == f'{tmp_path.resolve() / "sub"}\n'
    with pytest.raises(FileNotFoundError):
        await workspace.run(['pwd'], cwd='missing')
    assert _workspace_units(durability) == ['ensure', 'run', 'run']
    assert [call.cwd for call in durability.calls if call.method == 'run'] == ['sub', 'missing']
    call = durability.calls[-1]
    assert JSON_CODEC.load(WorkspaceCall, JSON_CODEC.dump(WorkspaceCall, call)) == call


async def test_move_and_copy_are_units_that_journal_both_paths(tmp_path: Path) -> None:
    durability = FakeDurability()
    agent = Agent(TestModel(), name='ws', capabilities=[LocalWorkspace(tmp_path), durability])
    workspace = (await agent.run('go')).workspace
    (tmp_path / 'a.txt').write_text('a')

    await workspace.copy('a.txt', 'b.txt')
    await workspace.move('b.txt', 'sub/c.txt')
    with pytest.raises(FileNotFoundError):
        await workspace.move('missing.txt', 'x.txt')

    assert sorted(path.relative_to(tmp_path).as_posix() for path in tmp_path.rglob('*')) == [
        'a.txt',
        'sub',
        'sub/c.txt',
    ]
    assert (tmp_path / 'sub' / 'c.txt').read_text() == 'a'
    assert _workspace_units(durability) == ['ensure', 'copy', 'move', 'move']
    assert [(call.method, call.path, call.destination) for call in durability.calls[1:]] == [
        ('copy', 'a.txt', 'b.txt'),
        ('move', 'b.txt', 'sub/c.txt'),
        ('move', 'missing.txt', 'x.txt'),
    ]
    call = durability.calls[-1]
    assert JSON_CODEC.load(WorkspaceCall, JSON_CODEC.dump(WorkspaceCall, call)) == call

    # Once the container has ended, both go straight to the wrapped workspace.
    bound = FakeDurability.from_agent(agent)
    assert bound is not None
    bound.in_container = False
    await workspace.copy('a.txt', 'd.txt')
    await workspace.move('d.txt', 'e.txt')
    assert (tmp_path / 'e.txt').read_text() == 'a'
    assert _workspace_units(durability) == ['ensure', 'copy', 'move', 'move']


def test_non_utf8_bytes_round_trip_through_json_and_pickle() -> None:
    raw = b'\xff\xfe\x00binary'
    call = WorkspaceCall(method='write_bytes', path='/a', data=raw)
    assert JSON_CODEC.load(WorkspaceCall, JSON_CODEC.dump(WorkspaceCall, call)) == call
    assert pickle.loads(pickle.dumps(call)) == call
    result = WorkspaceCallResult(data=raw, entries=[FileEntry(name='a', path='/a', is_dir=False, size=1)])
    assert JSON_CODEC.load(WorkspaceCallResult, JSON_CODEC.dump(WorkspaceCallResult, result)) == result


@pytest.mark.parametrize(
    'error',
    [
        WorkspaceTimeoutError('slow', stdout='partial', stderr='err'),
        WorkspaceUnavailableError('gone'),
        WorkspaceReadOnlyError('read-only'),
        WorkspaceError('broken'),
        FileNotFoundError('/missing'),
        NotADirectoryError('/file'),
        IsADirectoryError('/dir'),
        PermissionError('/root'),
        FileExistsError('/there'),
        NotImplementedError('no stat'),
        UserError('policy'),
        TypeError('shell'),
        ValueError('offset'),
    ],
)
def test_error_table_round_trips_every_kind(error: Exception) -> None:
    data = error_as_data(error)
    assert data is not None
    restored = JSON_CODEC.load(WorkspaceCallError, JSON_CODEC.dump(WorkspaceCallError, data))
    with pytest.raises(Exception) as raised:
        raise_error(restored)
    assert type(raised.value) is type(error)
    assert str(raised.value) == str(error)
    if isinstance(error, WorkspaceTimeoutError):
        assert isinstance(raised.value, WorkspaceTimeoutError)
        assert (raised.value.stdout, raised.value.stderr) == ('partial', 'err')


async def test_output_limit_error_survives_durable_workspace_call() -> None:
    class LimitedWorkspace(FakeWorkspace):
        async def run(self, *args: Any, **kwargs: Any) -> Any:
            raise WorkspaceOutputLimitError('too much output', limit=42, stdout='first', stderr='warning')

    result = await execute_call(Workspace(LimitedWorkspace('limited')), WorkspaceCall(method='run', command='echo hi'))
    restored = JSON_CODEC.load(WorkspaceCallResult, JSON_CODEC.dump(WorkspaceCallResult, result))
    assert restored.error is not None
    with pytest.raises(WorkspaceOutputLimitError) as raised:
        raise_error(restored.error)
    assert (raised.value.limit, raised.value.stdout, raised.value.stderr) == (42, 'first', 'warning')


@pytest.mark.parametrize(
    'error',
    [
        UnicodeEncodeError('ascii', 'café', 3, 4, 'ordinal not in range'),
        FileNotFoundError(errno.ENOENT, 'No such file', '/remote/old', None, '/remote/new'),
        OSError(errno.ENAMETOOLONG, 'File name too long', '/remote/long-name'),
    ],
)
async def test_a_backend_error_keeps_its_details_across_a_durable_call(error: Exception) -> None:
    class Failing(FakeWorkspace):
        async def read_bytes(self, path: str) -> bytes:
            raise error

    result = await execute_call(Workspace(Failing('failing')), WorkspaceCall(method='read_bytes', path='x'))
    restored = JSON_CODEC.load(WorkspaceCallResult, JSON_CODEC.dump(WorkspaceCallResult, result))
    assert restored.error is not None
    with pytest.raises(type(error)) as raised:
        raise_error(restored.error)
    assert type(raised.value) is type(error)
    assert (raised.value.args, str(raised.value)) == (error.args, str(error))
    assert [getattr(raised.value, name, None) for name in ('errno', 'filename', 'filename2')] == [
        getattr(error, name, None) for name in ('errno', 'filename', 'filename2')
    ]


def test_unexpected_errors_fail_the_unit() -> None:
    assert error_as_data(ConnectionError('flaky')) is None
    assert error_as_data(TimeoutError('flaky')) is None
    assert error_as_data(InterruptedError('flaky')) is None
    assert error_as_data(BlockingIOError('flaky')) is None
    assert error_as_data(OSError('other')) == WorkspaceCallError(type='OSError', message='other')


async def test_known_workspace_ref_is_ensured_once() -> None:
    durability = FakeDurability()
    agent = Agent(TestModel(), name='ws', capabilities=[FreshWorkspaces(), durability])

    result = await agent.run('go', workspace=WorkspaceRef(provider='fake', id='known'))
    assert result.workspace.ref == WorkspaceRef(provider='fake', id='known')
    # A known ref still gets one `ensure`, which journals the working directory and attaches once.
    assert _workspace_units(durability) == ['ensure']


async def test_a_child_result_workspace_used_in_the_parent_reaches_the_childs_environment() -> None:
    """In the parent's workflow code the ambient run context is the parent's, not the child's."""
    child_supplier = WorkspaceCapability(FakeWorkspace('child', {'/workspace/who.txt': b'child'}))
    parent_supplier = WorkspaceCapability(FakeWorkspace('parent', {'/workspace/who.txt': b'parent'}))
    child = Agent(TestModel(), name='child', capabilities=[child_supplier, FakeDurability()])
    seen: list[str] = []

    class Delegate(AbstractCapability[Any]):
        async def before_run(self, ctx: RunContext[Any]) -> None:
            seen.append(await (await child.run('go')).workspace.read_text('who.txt'))

    await Agent(TestModel(), name='parent', capabilities=[Delegate(), parent_supplier, FakeDurability()]).run('go')

    assert seen == ['child']
