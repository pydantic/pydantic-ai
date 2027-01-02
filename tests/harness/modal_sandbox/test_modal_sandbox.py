"""Focused public tests for the Modal workspace capability."""

from __future__ import annotations

import importlib
import os
import re
import sys
import warnings
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, NoReturn
from unittest.mock import AsyncMock

import anyio
import pytest
from pydantic import JsonValue, ValidationError

import pydantic_ai_harness.modal_sandbox as modal_sandbox_package
from pydantic_ai import Agent
from pydantic_ai.agent.spec import AgentSpec
from pydantic_ai.capabilities import AbstractCapability, PrefixTools
from pydantic_ai.exceptions import UserError
from pydantic_ai.messages import (
    Authority,
    ModelMessage,
    ModelRequest,
    ModelResponse,
    TextPart,
    ToolCallPart,
    ToolReturnPart,
)
from pydantic_ai.models.function import AgentInfo, FunctionModel
from pydantic_ai.models.test import TestModel
from pydantic_ai.tools import RunContext
from pydantic_ai.usage import RunUsage
from pydantic_ai.workspaces import (
    AuthorityWorkspace,
    Workspace,
    WorkspaceBackend,
    WorkspaceError,
    WorkspaceRef,
    WorkspaceTimeoutError,
    WorkspaceUnavailableError,
)
from pydantic_ai_harness.coder import Coder
from pydantic_ai_harness.file_system import FileSystem
from pydantic_ai_harness.modal_sandbox import ModalSandbox, ModalSandboxBackend, ModalSandboxNoToolsWarning
from pydantic_ai_harness.resource_ledger import (
    HoldsResources,
    InMemoryResourceLedger,
    ReleaseReport,
    ResourceEntry,
    ResourceEntryClosedError,
    ResourceLedgerError,
    ResourceOwner,
    sweep_abandoned_resources,
)

from .._recording_durability import TokenDrawingDurability
from .._tool_calls import call_tools
from .conftest import skip_or_fail_live_tier
from .fake_modal import FakeModal

posix_only = pytest.mark.skipif(os.name != 'posix', reason='needs a POSIX host')


async def test_client_reaches_create_attach_and_destroy(fake_modal: FakeModal) -> None:
    client: Any = object()
    capability = ModalSandbox(client=client)
    assert capability.client is client
    ctx = RunContext(deps=None, model=TestModel(), usage=RunUsage())
    new = capability.get_workspace(ctx, ref=None)
    assert isinstance(new, ModalSandboxBackend)
    made = await new.get_sandbox()
    assert fake_modal.clients == [client, client]  # the app's lookup, then the create

    ref = WorkspaceRef(provider='modal', id=made.object_id)
    for backend in (capability.get_workspace(ctx, ref=ref), capability.backend(ref)):
        assert isinstance(backend, ModalSandboxBackend)
        await backend.get_sandbox()
    await capability.destroy(ref)
    assert fake_modal.clients == [client] * 5


async def test_no_client_leaves_it_to_modal(fake_modal: FakeModal) -> None:
    await ModalSandboxBackend().get_sandbox()
    assert fake_modal.clients == [None, None]


async def test_a_capability_can_use_each_users_client_from_deps(fake_modal: FakeModal) -> None:
    @dataclass
    class EachUsersClient(AbstractCapability[Any]):
        def get_workspace(self, ctx: RunContext[Any], *, ref: WorkspaceRef | None) -> WorkspaceBackend | None:
            return ModalSandboxBackend(ref=ref, client=ctx.deps)

    agent = Agent(TestModel(call_tools=['run_command']), deps_type=object, capabilities=[EachUsersClient()])

    @agent.tool
    async def run_command(ctx: RunContext[Any]) -> str:
        return (await ctx.workspace.run(['echo', 'ok'])).stdout

    first, second = object(), object()
    await agent.run('run', deps=first)
    await agent.run('run', deps=second)
    assert fake_modal.clients == [first, first, second, second]


async def test_backend_acquires_fresh_workspace_and_records_ref(fake_modal: FakeModal) -> None:
    backend = ModalSandboxBackend()
    assert not fake_modal.sandboxes
    native = await backend.get_sandbox()
    assert native is fake_modal.sandboxes[0]
    assert backend.ref == WorkspaceRef(provider='modal', id=native.object_id)


@pytest.mark.parametrize(
    'authority,path_authority',
    [('none', {'docs': 'user'}), ('operator', {'docs': 'user'})],
    ids=['both', 'path-only'],
)
def test_authority_wraps_the_runs_workspace(
    fake_modal: FakeModal, authority: Authority, path_authority: dict[str, Authority]
) -> None:
    # Modal's own `__init__` takes both fields, and `get_workspace` builds no sandbox, so this needs no run.
    # Path entries alone, with `'.'` at the default `'operator'`, still wrap.
    sandbox = ModalSandbox[object](image='python:3.13-slim', authority={'.': authority, **path_authority})
    ctx = RunContext(deps=object(), model=TestModel(), usage=RunUsage())
    workspace = sandbox.get_workspace(ctx, ref=None)
    assert isinstance(workspace, AuthorityWorkspace)
    assert workspace.durable_policy() == (authority, path_authority)


def test_a_home_relative_path_authority_fails_at_construction() -> None:
    with pytest.raises(UserError, match='`~` is not expanded'):
        ModalSandbox[object](authority={'~/.config/app': 'operator'})


def test_root_package_exports_the_capability_and_backend() -> None:
    import pydantic_ai_harness

    assert pydantic_ai_harness.ModalSandbox is ModalSandbox
    assert pydantic_ai_harness.ModalSandboxBackend is ModalSandboxBackend
    assert {'ModalSandbox', 'ModalSandboxBackend'} <= set(pydantic_ai_harness.__all__)


def test_missing_modal_extra_fails_at_import_with_install_hint(monkeypatch: pytest.MonkeyPatch) -> None:
    """The package refuses to import without `modal`, so no later call can hit a bare `ModuleNotFoundError`."""
    monkeypatch.setitem(sys.modules, 'modal', None)
    for name in [name for name in sys.modules if name.startswith('pydantic_ai_harness.modal_sandbox')]:
        monkeypatch.delitem(sys.modules, name)
    with pytest.raises(ImportError, match=r'^Install `pydantic-ai-harness\[modal\]` to use ModalSandbox\.$'):
        importlib.import_module('pydantic_ai_harness.modal_sandbox')


async def test_backend_attaches_explicit_ref_without_create(fake_modal: FakeModal) -> None:
    backend = ModalSandboxBackend(ref=WorkspaceRef(provider='modal', id='existing'))
    await backend.get_sandbox()
    assert fake_modal.attach_ids == ['existing']
    assert not fake_modal.create_kwargs


@posix_only
async def test_attaching_with_a_missing_working_dir_says_what_to_do(fake_modal: FakeModal, tmp_path: Path) -> None:
    fake_modal.host_root = tmp_path
    missing = str(tmp_path / 'srv' / 'app')
    backend = ModalSandboxBackend(ref=WorkspaceRef(provider='modal', id='existing'), working_dir=missing)
    with pytest.raises(WorkspaceError) as caught:
        await backend.run(['pwd'])
    assert str(caught.value) == (
        f"working_dir {missing!r} does not exist in Modal sandbox 'existing'. "
        'Create it there, or pass a working_dir that exists.'
    )


@posix_only
async def test_a_command_exiting_128_in_an_existing_working_dir_is_its_result(
    fake_modal: FakeModal, tmp_path: Path
) -> None:
    fake_modal.host_root = tmp_path
    backend = ModalSandboxBackend(ref=WorkspaceRef(provider='modal', id='existing'), working_dir=str(tmp_path))
    assert (await backend.run('exit 128', shell=True)).exit_code == 128


@pytest.mark.parametrize(
    ('name', 'expected'),
    [('AuthError', WorkspaceUnavailableError), ('InvalidError', WorkspaceError), ('ConnectionError', None)],
)
async def test_attach_failures_keep_reference_and_do_not_create(
    fake_modal: FakeModal, name: str, expected: type[Exception] | None
) -> None:
    fake_modal.attach_error = fake_modal.exception(name)('failed')
    backend = ModalSandboxBackend(ref=WorkspaceRef(provider='modal', id='existing'))
    with pytest.raises(expected or fake_modal.exception(name)) as exc_info:
        await backend.get_sandbox()
    assert backend.ref == WorkspaceRef(provider='modal', id='existing')
    assert not fake_modal.create_kwargs
    assert fake_modal.attach_error in (exc_info.value, exc_info.value.__cause__)


async def test_native_workspace_identity_is_immediate(fake_modal: FakeModal) -> None:
    native = await ModalSandboxBackend().get_sandbox()
    backend = ModalSandboxBackend(sandbox=native)
    assert backend.ref == WorkspaceRef(provider='modal', id=native.object_id)
    assert await backend.get_sandbox() is native


async def test_native_workspace_and_ref_conflict(fake_modal: FakeModal) -> None:
    native = await ModalSandboxBackend().get_sandbox()
    with pytest.raises(ValueError, match='either `sandbox` or `ref`'):
        ModalSandboxBackend(sandbox=native, ref=WorkspaceRef(provider='modal', id='other'))


async def test_filesystem_not_directory_error_uses_builtin_exception(fake_modal: FakeModal) -> None:
    backend = ModalSandboxBackend()
    await backend.get_sandbox()
    fake_modal.sandboxes[0].fs_error = fake_modal.exception('SandboxFilesystemNotADirectoryError')('file')
    with pytest.raises(NotADirectoryError, match='Not a directory'):
        await backend.read_bytes('/file/child')


async def test_command_start_timeout_is_bounded(fake_modal: FakeModal) -> None:
    fake_modal.exec_hangs = True
    backend = ModalSandboxBackend()
    with pytest.raises(WorkspaceTimeoutError, match=r'^Command timed out after 0\.01 seconds$'):
        with anyio.fail_after(5):
            await backend.run(['echo', 'hello'], timeout=0.01)


async def test_create_timeout_is_a_retryable_timeout(fake_modal: FakeModal, monkeypatch: pytest.MonkeyPatch) -> None:
    # An image build or pull may still be running: report a transient timeout.
    fake_modal.create_gate = anyio.Event()
    fake_modal.create_before_gate = True
    monkeypatch.setattr('pydantic_ai_harness.modal_sandbox._backend._CREATE_TIMEOUT', 0.01)
    backend = ModalSandboxBackend()
    with pytest.raises(TimeoutError, match='image build or pull') as exc_info:
        await backend.get_sandbox()
    assert not isinstance(exc_info.value, WorkspaceError)


async def test_an_sdk_timeout_during_create_propagates_unchanged(fake_modal: FakeModal) -> None:
    error = TimeoutError('grpc deadline')
    fake_modal.create_error = error
    with pytest.raises(TimeoutError) as exc_info:
        await ModalSandboxBackend().get_sandbox()
    assert exc_info.value is error


async def test_command_timeout_starts_once_the_sandbox_is_acquired(fake_modal: FakeModal) -> None:
    # Read the deadline the command runs under instead of racing a real one: a command that must
    # finish in what a slow acquisition leaves of a short timeout fails whenever the runner stalls.
    fake_modal.create_gate = anyio.Event()
    command_deadlines: list[float] = []

    def responder(argv: list[str], timeout: int | None) -> tuple[str, str, int]:
        command_deadlines.append(anyio.current_effective_deadline())
        return ' '.join(argv) + '\n', '', 0

    fake_modal.responder = responder
    backend = ModalSandboxBackend()
    acquired_at: list[float] = []
    async with anyio.create_task_group() as tg:

        async def release() -> None:
            await anyio.wait_all_tasks_blocked()
            assert fake_modal.create_started and fake_modal.create_gate is not None
            acquired_at.append(anyio.current_time())
            fake_modal.create_gate.set()

        tg.start_soon(release)
        result = await backend.run(['echo', 'hello'], timeout=60)
        assert result.stdout == 'echo hello\n'
    (command_deadline,) = command_deadlines
    assert command_deadline >= acquired_at[0] + 60
    assert fake_modal.sandboxes[0].exec_calls[0].timeout == 60


async def test_command_timeout_keeps_captured_output(fake_modal: FakeModal) -> None:
    fake_modal.responder = lambda argv, timeout: ('partial stdout', 'partial stderr', 0)
    fake_modal.wait_hangs = True
    backend = ModalSandboxBackend()
    with pytest.raises(WorkspaceTimeoutError, match=r'^Command timed out after 0\.01 seconds$') as exc_info:
        await backend.run(['echo', 'hello'], timeout=0.01)
    assert exc_info.value.stdout == 'partial stdout'
    assert exc_info.value.stderr == 'partial stderr'


async def test_command_timeout_keeps_completed_stderr_when_stdout_reader_hangs(fake_modal: FakeModal) -> None:
    fake_modal.responder = lambda argv, timeout: ('partial stdout', 'partial stderr', 0)
    fake_modal.stdout_hangs = True
    backend = ModalSandboxBackend()
    with pytest.raises(WorkspaceTimeoutError) as exc_info:
        await backend.run(['echo', 'hello'], timeout=0.01)
    assert exc_info.value.stdout == ''
    assert exc_info.value.stderr == 'partial stderr'


def test_capability_takes_the_base_class_options_and_the_creation_settings() -> None:
    capability = ModalSandbox(id='modal', description='a sandbox', image='python:3.13-slim', env={'A': '1'})
    assert (capability.id, capability.description, capability.defer_loading) == ('modal', 'a sandbox', False)
    assert capability == ModalSandbox(id='modal', description='a sandbox', image='python:3.13-slim', env={'A': '1'})
    assert capability.get_toolset() is None
    assert capability.get_instructions() is None


def test_modal_capability_repr_does_not_expose_env_secrets() -> None:
    assert 'private-token' not in repr(ModalSandbox(env={'TOKEN': 'private-token'}))


def test_defer_loading_is_refused() -> None:
    with pytest.raises(
        UserError,
        match=r'^`ModalSandbox` does not support `defer_loading=True`: '
        r'the workspace is selected before deferred capabilities load\.$',
    ):
        ModalSandbox(id='modal', defer_loading=True)


def test_an_unknown_argument_is_still_a_type_error() -> None:
    with pytest.raises(TypeError, match="unexpected keyword argument 'imag'"):
        ModalSandbox(imag='python:3.13-slim')  # pyright: ignore[reportCallIssue]


async def test_capability_declines_foreign_ref(fake_modal: FakeModal) -> None:
    capability = ModalSandbox()
    ctx = RunContext(deps=None, model=TestModel(), usage=RunUsage())
    assert capability.get_workspace(ctx, ref=WorkspaceRef(provider='other', id='foreign')) is None
    assert not fake_modal.sandboxes


async def test_backend_rejects_foreign_ref(fake_modal: FakeModal) -> None:
    with pytest.raises(ValueError, match="expected 'modal'"):
        ModalSandboxBackend(ref=WorkspaceRef(provider='other', id='foreign'))
    assert not fake_modal.sandboxes


async def test_agent_without_workspace_tool_does_not_create(fake_modal: FakeModal) -> None:
    agent = Agent(TestModel(), capabilities=[ModalSandbox()])
    with pytest.warns(ModalSandboxNoToolsWarning, match='registers no tools') as record:
        result = await agent.run('go')
    assert result.output
    assert not fake_modal.sandboxes
    assert 'await ModalSandbox().destroy(result.workspace.ref)' in str(record[0].message)


async def test_agent_runs_without_history_create_fresh_workspaces(fake_modal: FakeModal) -> None:
    agent = Agent(TestModel(call_tools=['run_command']), capabilities=[ModalSandbox()])

    @agent.tool
    async def run_command(ctx: RunContext[object]) -> str:
        return (await ctx.workspace.run(['printf', 'ok'])).stdout

    await agent.run('go')
    await agent.run('go')
    assert len(fake_modal.sandboxes) == 2


async def test_agent_history_attaches_same_workspace(fake_modal: FakeModal) -> None:
    def model(messages: list[ModelMessage], _info: AgentInfo) -> ModelResponse:
        request = messages[-1]
        if isinstance(request, ModelRequest) and any(isinstance(part, ToolReturnPart) for part in request.parts):
            return ModelResponse(parts=[TextPart(content='done')])
        return ModelResponse(parts=[ToolCallPart(tool_name='run_command', args={}, tool_call_id='call')])

    agent = Agent(FunctionModel(model), capabilities=[ModalSandbox()])
    tool_results: list[str] = []

    @agent.tool
    async def run_command(ctx: RunContext[object]) -> str:
        if await ctx.workspace.exists('/marker.txt'):
            result = await ctx.workspace.read_text('/marker.txt')
        else:
            await ctx.workspace.write_text('/marker.txt', 'persisted')
            result = 'created'
        tool_results.append(result)
        return result

    first = await agent.run('go')
    second = await agent.run('go', message_history=first.all_messages())
    assert first.output == 'done'
    assert second.output == 'done'
    assert tool_results == ['created', 'persisted']
    assert len(fake_modal.sandboxes) == 1
    assert first.workspace.ref is not None
    assert fake_modal.attach_ids == [first.workspace.ref.id]


async def test_concurrent_operations_share_one_acquisition(fake_modal: FakeModal) -> None:
    backend = ModalSandboxBackend()
    fake_modal.create_gate = anyio.Event()

    async with anyio.create_task_group() as tg:
        tg.start_soon(backend.run, ['printf', 'one'])
        tg.start_soon(backend.run, ['printf', 'two'])
        while not fake_modal.create_started:
            await anyio.sleep(0)
        fake_modal.create_gate.set()
    assert fake_modal.owned_creates == 1
    assert len(fake_modal.sandboxes[0].exec_calls) == 2


async def test_filesystem_operation_is_not_blocked_by_command_wait(
    fake_modal: FakeModal,
) -> None:
    fake_modal.wait_hangs = True
    backend = ModalSandboxBackend()
    async with anyio.create_task_group() as tg:
        tg.start_soon(backend.run, ['sleep', '1'])
        while not fake_modal.sandboxes:
            await anyio.sleep(0)
        fake_modal.sandboxes[0].files['/marker.txt'] = b'marker'
        with anyio.fail_after(5):
            assert await Workspace(backend).read_text('/marker.txt') == 'marker'
        tg.cancel_scope.cancel()


async def test_failed_acquisition_can_retry(fake_modal: FakeModal) -> None:
    backend = ModalSandboxBackend()
    fake_modal.create_error = fake_modal.exception('ConnectionError')('temporary')
    with pytest.raises(fake_modal.exception('ConnectionError')):
        await backend.get_sandbox()
    fake_modal.create_error = None
    await backend.get_sandbox()
    assert fake_modal.owned_creates == 1


async def test_cancellation_after_modal_created_the_sandbox_keeps_its_ref(fake_modal: FakeModal) -> None:
    # Cancelled while Modal's create response is in flight, the backend still records the
    # sandbox, so `ref` names it and the next operation reuses it instead of creating another.
    backend = ModalSandboxBackend()
    fake_modal.create_gate = anyio.Event()
    with anyio.CancelScope() as scope:
        async with anyio.create_task_group() as tg:
            tg.start_soon(backend.get_sandbox)
            while not fake_modal.create_started:
                await anyio.sleep(0)
            scope.cancel()
            fake_modal.create_gate.set()
    assert scope.cancelled_caught
    assert backend.ref == WorkspaceRef(provider='modal', id='sb-owned')
    await backend.run(['true'])
    assert fake_modal.owned_creates == 1


async def test_agent_uses_modal_sandbox(fake_modal: FakeModal) -> None:
    agent = Agent(TestModel(call_tools=['run_command']), capabilities=[ModalSandbox()])

    @agent.tool
    async def run_command(ctx: RunContext[object]) -> str:
        result = await ctx.workspace.run(['printf', 'hello'])
        return result.stdout

    result = await agent.run('go')
    assert 'run_command' in result.output
    assert fake_modal.sandboxes[0].exec_calls[0].argv[-2:] == ['printf', 'hello']


@pytest.mark.parametrize(
    ('name', 'replacement'),
    [
        ('ModalSandboxSession', 'ModalSandboxBackend(sandbox=<modal.Sandbox>)'),
        ('ModalSandboxExecResult', 'pydantic_ai.workspaces.CommandResult'),
        ('ModalSandboxError', 'pydantic_ai.workspaces.WorkspaceError'),
        ('ModalSandboxTerminalError', 'pydantic_ai.workspaces.WorkspaceUnavailableError'),
        ('ModalSandboxUnavailableError', 'pydantic_ai.workspaces.WorkspaceUnavailableError'),
        ('ModalSandboxAuthError', 'pydantic_ai.workspaces.WorkspaceUnavailableError'),
    ],
)
def test_removed_names_raise_import_error_naming_the_replacement(name: str, replacement: str) -> None:
    with pytest.raises(ImportError) as exc_info:
        getattr(modal_sandbox_package, name)
    message = str(exc_info.value)
    assert message.startswith(f'`{name}` was removed from `pydantic_ai_harness.modal_sandbox`.')
    assert replacement in message
    assert message.endswith('#upgrading-from-the-previous-modalsandbox')
    assert exc_info.value.name == name


def test_removed_name_fails_a_from_import_with_the_guidance() -> None:
    with pytest.raises(ImportError, match='ModalSandboxBackend'):
        from pydantic_ai_harness.modal_sandbox import ModalSandboxSession  # noqa: F401  # pyright: ignore[reportUnusedImport]


def test_other_missing_names_are_attribute_errors() -> None:
    with pytest.raises(AttributeError, match="has no attribute 'ModalSandboxTypo'"):
        getattr(modal_sandbox_package, 'ModalSandboxTypo')


@pytest.mark.parametrize('value', [0, 9, 86_401, 1.5, True, None])
def test_sandbox_timeout_must_be_within_modal_limits(value: Any) -> None:
    with pytest.raises(
        UserError, match=rf'sandbox_timeout must be an integer between 10 and 86400 seconds, got {value!r}\.'
    ):
        ModalSandbox(sandbox_timeout=value)


@pytest.mark.parametrize('value', [0, -5, 1.5, True])
def test_idle_timeout_must_be_a_positive_integer_or_none(value: Any) -> None:
    with pytest.raises(UserError, match=rf'idle_timeout must be an integer of at least 1 or None, got {value!r}\.'):
        ModalSandbox(idle_timeout=value)


def test_allow_internet_access_must_be_a_bool() -> None:
    with pytest.raises(UserError, match="allow_internet_access must be a bool, got 'false'"):
        ModalSandbox(allow_internet_access='false')  # pyright: ignore[reportArgumentType]
    with pytest.raises(ValueError, match='allow_internet_access must be a bool'):
        ModalSandboxBackend(allow_internet_access='false')  # pyright: ignore[reportArgumentType]


@pytest.mark.parametrize('working_dir', ['relative/dir', '', 'C:\\work'])
def test_working_dir_must_be_an_absolute_posix_path(working_dir: str) -> None:
    with pytest.raises(UserError, match='working_dir must be an absolute POSIX path or None'):
        ModalSandbox(working_dir=working_dir)


async def test_creation_settings_reach_the_sandbox(fake_modal: FakeModal) -> None:
    capability = ModalSandbox(
        sandbox_timeout=10, idle_timeout=2, allow_internet_access=False, working_dir='/work', env={'A': '1'}
    )
    backend = capability.get_workspace(RunContext(deps=None, model=TestModel(), usage=RunUsage()), ref=None)
    assert isinstance(backend, ModalSandboxBackend)
    await backend.get_sandbox()
    created = fake_modal.create_kwargs[-1]
    assert (
        created['timeout'],
        created['idle_timeout'],
        created['block_network'],
        created['workdir'],
        created['env'],
    ) == (
        10,
        2,
        True,
        '/work',
        {'A': '1'},
    )


async def test_each_agent_without_workspace_tools_warns_once(fake_modal: FakeModal) -> None:
    # `ModalSandbox(image=...)` alone was the documented usage when the capability had its own
    # tools; it still builds, so the warning is what tells the user the model lost the sandbox.
    # Under Python's default filter, which shows a message from one location only once, every
    # affected agent must still be told.
    first = Agent(TestModel(), name='first', capabilities=[ModalSandbox(image='python:3.13-slim')])
    second = Agent(TestModel(), name='second', capabilities=[ModalSandbox(image='python:3.13-slim')])
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('default')
        await first.run('go')
        await second.run('go')
        # Under `always`, only the instance itself can keep a repeat run quiet.
        warnings.simplefilter('always')
        await first.run('go again')
    messages = [str(warning.message) for warning in caught if issubclass(warning.category, ModalSandboxNoToolsWarning)]
    assert len(messages) == 2
    assert "this run of agent 'first' has no `Shell` or `FileSystem` tool" in messages[0]
    assert "this run of agent 'second' has no `Shell` or `FileSystem` tool" in messages[1]
    assert messages[0].startswith("`ModalSandbox` supplies the Modal sandbox as the run's `ctx.workspace`")
    assert 'ModalSandbox(warn_if_no_tools=False)' in messages[0]
    assert messages[0].endswith('#upgrading-from-the-previous-modalsandbox')
    assert not fake_modal.sandboxes


async def test_warn_if_no_tools_false_silences_the_warning(fake_modal: FakeModal) -> None:
    agent = Agent(TestModel(), capabilities=[ModalSandbox(warn_if_no_tools=False)])
    with warnings.catch_warnings():
        warnings.simplefilter('error')
        await agent.run('go')


async def test_agent_with_filesystem_does_not_warn(fake_modal: FakeModal) -> None:
    fake_modal.responder = lambda argv, timeout: ('/root\n', '', 0)
    agent = Agent(TestModel(call_tools=[]), capabilities=[ModalSandbox(), FileSystem()])
    with warnings.catch_warnings():
        warnings.simplefilter('error')
        await agent.run('go')


async def test_prefixed_filesystem_does_not_warn(fake_modal: FakeModal) -> None:
    fake_modal.responder = lambda argv, timeout: ('/root\n', '', 0)
    agent = Agent(TestModel(call_tools=[]), capabilities=[ModalSandbox(), PrefixTools(FileSystem(), prefix='repo')])
    with warnings.catch_warnings():
        warnings.simplefilter('error')
        await agent.run('go')


async def test_agent_with_custom_workspace_tool_does_not_warn(fake_modal: FakeModal) -> None:
    agent = Agent(TestModel(call_tools=[]), capabilities=[ModalSandbox()])

    @agent.tool
    async def grep(ctx: RunContext[object], pattern: str) -> str:
        return (await ctx.workspace.run(['grep', '-r', pattern, '.'])).stdout  # pragma: no cover - not called

    with warnings.catch_warnings():
        warnings.simplefilter('error')
        await agent.run('go')


@posix_only
async def test_coder_tools_run_in_the_sandbox(fake_modal: FakeModal, tmp_path: Path) -> None:
    # The fake's host mode runs the sandbox's commands and file operations under `tmp_path`.
    fake_modal.host_root = tmp_path.resolve()
    results = await call_tools(
        [ModalSandbox(), Coder()],
        [
            ('write_file', {'path': 'hello.py', 'content': "print('hello from the sandbox')\n"}),
            ('shell', {'command': 'python3 hello.py'}),
        ],
    )
    assert (tmp_path / 'hello.py').read_text() == "print('hello from the sandbox')\n"
    assert 'hello from the sandbox' in results[1]
    assert len(fake_modal.sandboxes) == 1


@pytest.mark.parametrize(('require', 'outcome'), [('', pytest.skip.Exception), ('1', pytest.fail.Exception)])
def test_live_tier_with_empty_credentials_skips_unless_required(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, require: str, outcome: type[BaseException]
) -> None:
    # An empty secret is how CI spells a missing one; `MODAL_REQUIRE_LIVE` makes that fail.
    monkeypatch.setenv('PYDANTIC_AI_HARNESS_MODAL_LIVE', '1')
    monkeypatch.setenv('MODAL_TOKEN_ID', '')
    monkeypatch.setenv('MODAL_TOKEN_SECRET', '')
    monkeypatch.setenv('HOME', str(tmp_path))
    monkeypatch.setenv('MODAL_REQUIRE_LIVE', require)
    with pytest.raises(outcome):
        skip_or_fail_live_tier()


def test_agent_spec_schema_publishes_the_spec_expressible_fields() -> None:
    """A `modal.Image` annotation must not erase the whole schema entry."""
    definitions = AgentSpec.model_json_schema_with_capabilities([ModalSandbox])['$defs']
    assert sorted(definitions['spec_params_ModalSandbox']['properties']) == [
        'allow_internet_access',
        'app_name',
        'authority',
        'create_app_if_missing',
        'description',
        'desktop',
        'env',
        'environment_name',
        'id',
        'idle_timeout',
        'image',
        'path_authority',
        'sandbox_timeout',
        'warn_if_no_tools',
        'working_dir',
    ]


def test_from_spec_forwards_the_spec_fields() -> None:
    spec_fields: dict[str, Any] = {
        'id': 'modal',
        'description': 'a sandbox',
        'image': 'python:3.13-slim',
        'app_name': 'app',
        'create_app_if_missing': False,
        'sandbox_timeout': 600,
        'idle_timeout': 60,
        'allow_internet_access': False,
        'working_dir': '/work',
        'env': {'A': '1'},
        'desktop': (1440, 900),
        'warn_if_no_tools': False,
    }
    assert ModalSandbox[None].from_spec(**spec_fields) == ModalSandbox(**spec_fields)


class _LostLookup:
    async def aio(self, *args: object, **kwargs: object) -> NoReturn:
        raise RuntimeError('worker lost')


def _durable_agent(durability: TokenDrawingDurability) -> Agent[None, str]:
    """An agent whose `ensure` runs as a unit that rebuilds the backend, as on a worker in another process."""
    return Agent(TestModel(), name='modal_retry', capabilities=[ModalSandbox(warn_if_no_tools=False), durability])


async def _crash_after_create(fake_modal: FakeModal, monkeypatch: pytest.MonkeyPatch, agent: Agent[None, str]) -> None:
    """Run the agent until its `ensure` dies after Modal created the sandbox, before the ref was recorded."""
    with monkeypatch.context() as patch:
        patch.setattr(fake_modal.module.Sandbox, 'from_name', _LostLookup())
        patch.setattr(fake_modal, 'create_reply_error', fake_modal.exception('ConnectionError')('reply lost'))
        with pytest.raises(fake_modal.exception('ConnectionError'), match='reply lost'):
            await agent.run('go', run_id='run-1')


async def test_a_retried_ensure_reuses_the_sandbox_a_crashed_attempt_created(
    fake_modal: FakeModal, monkeypatch: pytest.MonkeyPatch
) -> None:
    # The retry replays the token the crashed attempt drew, and its unit names the sandbox from it.
    fake_modal.responder = lambda argv, timeout: ('/root\n', '', 0)
    agent = _durable_agent(durability := TokenDrawingDurability())
    await _crash_after_create(fake_modal, monkeypatch, agent)
    assert len(fake_modal.sandboxes) == 1

    result = await agent.run('go', run_id='run-1')
    assert result.workspace.ref == WorkspaceRef(provider='modal', id=fake_modal.sandboxes[0].object_id)
    assert len(fake_modal.sandboxes) == 1
    assert len(durability.tokens) == 1


async def test_a_retry_whose_lookup_also_fails_stays_retryable(
    fake_modal: FakeModal, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake_modal.responder = lambda argv, timeout: ('/root\n', '', 0)
    agent = _durable_agent(TokenDrawingDurability())
    await _crash_after_create(fake_modal, monkeypatch, agent)

    # Modal refuses the taken name, and the lookup that would reattach fails too: the error is left for
    # the durable engine to retry, not turned into `WorkspaceUnavailableError`, which would end the run.
    with monkeypatch.context() as patch:
        patch.setattr(fake_modal.module.Sandbox, 'from_name', _LostLookup())
        with pytest.raises(fake_modal.exception('AlreadyExistsError')):
            await agent.run('go', run_id='run-1')

    result = await agent.run('go', run_id='run-1')
    assert result.workspace.ref == WorkspaceRef(provider='modal', id=fake_modal.sandboxes[0].object_id)
    assert len(fake_modal.sandboxes) == 1


async def test_executions_given_the_same_run_id_get_their_own_sandboxes(fake_modal: FakeModal) -> None:
    fake_modal.responder = lambda argv, timeout: ('/root\n', '', 0)
    agent = _durable_agent(durability := TokenDrawingDurability())
    first = await agent.run('go', run_id='chosen')
    durability.new_execution()
    second = await agent.run('go', run_id='chosen')
    assert first.workspace.ref != second.workspace.ref
    assert len({sandbox.name for sandbox in fake_modal.sandboxes}) == 2


async def test_a_run_outside_durable_execution_names_its_sandbox_at_random(fake_modal: FakeModal) -> None:
    fake_modal.responder = lambda argv, timeout: ('/root\n', '', 0)
    agent = Agent(TestModel(), capabilities=[ModalSandbox(warn_if_no_tools=False)])
    for _ in range(2):
        await (await agent.run('go', run_id='chosen')).workspace.working_dir()
    names = [sandbox.name for sandbox in fake_modal.sandboxes]
    assert len(set(names)) == 2
    assert all(re.fullmatch(r'pydantic-ai-[0-9a-f]{32}', name or '') for name in names)


# --- Resource ledger ---------------------------------------------------------------------------


class _FailingResourceLedger(InMemoryResourceLedger):
    def __init__(self) -> None:
        super().__init__()
        self.events: list[str] = []
        self.open_error: Exception | None = None
        self.attach_error: Exception | None = None
        self.attach_gate: anyio.Event | None = None
        self.attach_started: anyio.Event | None = None

    async def open(self, key: str, *, provider: str, owner: ResourceOwner, data: JsonValue) -> None:
        self.events.append(f'open:{key}')
        if self.open_error is not None:
            error = self.open_error
            self.open_error = None
            raise error
        await super().open(key, provider=provider, owner=owner, data=data)

    async def attach(self, key: str, data: JsonValue, *, resource_id: str | None = None) -> None:
        self.events.append(f'attach:{key}')
        if self.attach_started is not None:
            self.attach_started.set()
        if self.attach_gate is not None:
            await self.attach_gate.wait()
        if self.attach_error is not None:
            error = self.attach_error
            self.attach_error = None
            raise error
        await super().attach(key, data, resource_id=resource_id)


def test_modal_resource_ledger_validation(fake_modal: FakeModal) -> None:
    cap = ModalSandbox(warn_if_no_tools=False)
    assert isinstance(cap, HoldsResources)
    assert cap.provider == 'modal'

    # `ledger` and `resource_owner` do not participate in capability equality.
    assert ModalSandbox(ledger=InMemoryResourceLedger()) == ModalSandbox()

    with pytest.raises(UserError, match='`resource_owner` requires `ledger`'):
        ModalSandbox(resource_owner=lambda ctx: ResourceOwner('run', ctx.run_id or 'x'))

    with pytest.raises(UserError, match='spec cannot set `ledger`'):
        ModalSandbox.from_spec(ledger=InMemoryResourceLedger())

    with pytest.raises(UserError, match='spec cannot set `resource_owner`'):
        ModalSandbox.from_spec(resource_owner=lambda _ctx: ResourceOwner('run', 'x'))  # pyright: ignore[reportUnknownLambdaType]

    with pytest.raises(ValueError, match='pass `owner` with `ledger` when creating'):
        ModalSandboxBackend(ledger=InMemoryResourceLedger())

    with pytest.raises(ValueError, match='`owner` requires `ledger`'):
        ModalSandboxBackend(owner=ResourceOwner('conversation', 'c-1'))

    # Resuming by `ref` accepts `ledger` without `owner` (outside a run).
    resumed_backend = ModalSandboxBackend(
        ref=WorkspaceRef(provider='modal', id='sb-existing'),
        ledger=InMemoryResourceLedger(),
    )
    assert resumed_backend.ref == WorkspaceRef(provider='modal', id='sb-existing')

    with pytest.raises(ValueError, match='cannot be combined with a pre-existing `sandbox`'):
        ModalSandboxBackend(
            sandbox=fake_modal.module.Sandbox.from_id('sb-existing'),
            ledger=InMemoryResourceLedger(),
            owner=ResourceOwner('conversation', 'c-1'),
        )


async def test_modal_ledger_opens_before_create_and_attaches_sandbox_id(fake_modal: FakeModal) -> None:
    ledger = _FailingResourceLedger()
    seen_entries_at_create: list[tuple[str, bool]] = []
    real_create = fake_modal.module.Sandbox.create.aio

    async def recording_create(*args: Any, **kwargs: Any) -> Any:
        entries = await ledger.entries()
        seen_entries_at_create.extend((e.key, e.attached) for e in entries)
        return await real_create(*args, **kwargs)

    fake_modal.module.Sandbox.create.aio = recording_create
    fake_modal.responder = lambda argv, timeout: ('/root\n', '', 0)

    owner = ResourceOwner('conversation', 'conv-1')
    backend = ModalSandboxBackend(app_name='my-app', ledger=ledger, owner=owner)
    sandbox = await backend.get_sandbox()

    assert len(seen_entries_at_create) == 1
    created_name, attached_before_create = seen_entries_at_create[0]
    assert attached_before_create is False

    [entry] = await ledger.entries(owner=owner)
    assert entry.key == created_name
    assert entry.provider == 'modal'
    assert entry.owner == owner
    assert entry.attached is True
    assert entry.data == {
        'app_name': 'my-app',
        'app_id': 'ap-fake-1',
        'name': created_name,
        'environment': '',
        'sandbox_id': sandbox.object_id,
    }


async def test_modal_ledger_open_failure_prevents_create_and_stays_retryable(fake_modal: FakeModal) -> None:
    from pydantic_ai.durable_exec._workspace import error_as_data

    ledger = _FailingResourceLedger()
    ledger.open_error = OSError('dns lookup failed')
    backend = ModalSandboxBackend(ledger=ledger, owner=ResourceOwner('conversation', 'conv-1'))

    with pytest.raises(ResourceLedgerError, match='dns lookup failed') as exc_info:
        await backend.get_sandbox()

    # Wrapped in `ResourceLedgerError`, so durable execution retries it instead of journaling `OSError`.
    assert error_as_data(exc_info.value) is None
    assert fake_modal.sandboxes == []
    assert fake_modal.create_kwargs == []
    assert backend.ref is None
    assert await ledger.entries() == ()


async def test_modal_ledger_crash_during_create_sweeps_by_name(
    fake_modal: FakeModal, monkeypatch: pytest.MonkeyPatch
) -> None:
    ledger = _FailingResourceLedger()
    backend = ModalSandboxBackend(app_name='my-app', ledger=ledger, owner=ResourceOwner('conversation', 'conv-1'))
    with monkeypatch.context() as patch:
        patch.setattr(fake_modal, 'create_reply_error', fake_modal.exception('ConnectionError')('reply lost'))
        patch.setattr(fake_modal.module.Sandbox, 'from_name', _LostLookup())
        with pytest.raises(fake_modal.exception('ConnectionError'), match='reply lost'):
            await backend.get_sandbox()

    assert len(fake_modal.sandboxes) == 1
    [entry] = await ledger.entries()
    assert entry.attached is False
    assert entry.data == {
        'app_name': 'my-app',
        'app_id': 'ap-fake-1',
        'name': fake_modal.sandboxes[0].name,
        'environment': '',
    }

    # With `from_name` restored, `sweep_abandoned_resources` terminates the abandoned unattached sandbox past grace.
    from datetime import UTC, datetime, timedelta

    cap = ModalSandbox(warn_if_no_tools=False)
    future = datetime.now(UTC) + timedelta(hours=2)
    report = await sweep_abandoned_resources(ledger, [cap], now=lambda: future)
    assert report == ReleaseReport(released=(entry.key,))
    assert fake_modal.sandboxes[0].shutting_down is True
    assert await ledger.entries() == ()


async def test_modal_ledger_attach_failure_preserves_ref_and_retries_attach(fake_modal: FakeModal) -> None:
    ledger = _FailingResourceLedger()
    ledger.attach_error = RuntimeError('attach failed')
    backend = ModalSandboxBackend(app_name='my-app', ledger=ledger, owner=ResourceOwner('conversation', 'conv-1'))

    with pytest.raises(ResourceLedgerError, match='attach failed'):
        await backend.get_sandbox()

    # The billing sandbox's ref is ALREADY recorded so ref-based cleanup can find it.
    assert len(fake_modal.sandboxes) == 1
    assert backend.ref == WorkspaceRef(provider='modal', id=fake_modal.sandboxes[0].object_id)
    [unattached] = await ledger.entries()
    assert unattached.attached is False

    # The next call completes `attach` against the already-created sandbox without creating another.
    sandbox = await backend.get_sandbox()
    assert sandbox is fake_modal.sandboxes[0]
    assert len(fake_modal.sandboxes) == 1
    [attached] = await ledger.entries()
    assert attached.attached is True
    assert attached.data == {
        'app_name': 'my-app',
        'app_id': 'ap-fake-1',
        'name': fake_modal.sandboxes[0].name,
        'environment': '',
        'sandbox_id': sandbox.object_id,
    }


async def test_modal_ledger_cancel_during_attach_preserves_ref(fake_modal: FakeModal) -> None:
    import asyncio

    ledger = _FailingResourceLedger()
    ledger.attach_started = anyio.Event()
    ledger.attach_gate = anyio.Event()
    backend = ModalSandboxBackend(app_name='my-app', ledger=ledger, owner=ResourceOwner('conversation', 'conv-1'))

    caller = asyncio.create_task(backend.get_sandbox())
    await ledger.attach_started.wait()
    caller.cancel()
    with pytest.raises(asyncio.CancelledError):
        await caller

    # Even though the caller was cancelled during `attach`, `backend.ref` is already recorded.
    assert backend.ref == WorkspaceRef(provider='modal', id=fake_modal.sandboxes[0].object_id)
    ledger.attach_gate.set()
    await anyio.sleep(0)
    [entry] = await ledger.entries()
    assert entry.attached is True


async def test_modal_ledger_early_close_during_create_terminates_or_keeps_ref_on_failure(
    fake_modal: FakeModal,
) -> None:
    """If an entry is closed before `attach`, `attach` destroys the sandbox; if termination fails, `ref` is preserved."""
    ledger = _FailingResourceLedger()
    real_create = fake_modal.module.Sandbox.create.aio

    async def create_then_close_entry(*args: Any, **kwargs: Any) -> Any:
        sandbox = await real_create(*args, **kwargs)
        for entry in await ledger.entries():
            await ledger.close(entry.key)
        return sandbox

    fake_modal.module.Sandbox.create.aio = create_then_close_entry
    backend = ModalSandboxBackend(app_name='my-app', ledger=ledger, owner=ResourceOwner('conversation', 'conv-1'))

    with pytest.raises(WorkspaceUnavailableError, match='sandbox was terminated'):
        await backend.get_sandbox()

    assert fake_modal.sandboxes[0].shutting_down is True
    assert backend.ref is None
    assert await ledger.entries() == ()

    # A second call after successful early-close termination stays permanently unavailable!
    with pytest.raises(WorkspaceUnavailableError, match='ledger entry was closed'):
        await backend.get_sandbox()
    assert len(fake_modal.sandboxes) == 1

    # If termination itself fails during early-close cleanup, `backend.ref` MUST stay set AND subsequent
    # calls MUST refuse to use the untracked sandbox and retry termination until it succeeds!
    fake_modal.attach_error = fake_modal.exception('ConnectionError')('terminate failed')
    backend2 = ModalSandboxBackend(app_name='my-app', ledger=ledger, owner=ResourceOwner('conversation', 'conv-2'))
    with pytest.raises(WorkspaceUnavailableError, match=r'automatic termination failed.*`backend\.ref` still holds'):
        await backend2.get_sandbox()
    assert backend2.ref == WorkspaceRef(provider='modal', id=fake_modal.sandboxes[1].object_id)

    # Next call STILL refuses to attach while termination keeps failing:
    with pytest.raises(WorkspaceUnavailableError, match='termination still failed'):
        await backend2.get_sandbox()
    assert backend2.ref == WorkspaceRef(provider='modal', id=fake_modal.sandboxes[1].object_id)

    # Once termination succeeds on retry, `backend2.ref` is cleared and the call still raises unavailable!
    fake_modal.attach_error = None
    with pytest.raises(WorkspaceUnavailableError, match='has now been terminated'):
        await backend2.get_sandbox()
    assert fake_modal.sandboxes[1].shutting_down is True
    assert backend2.ref is None


async def test_modal_release_verifies_app_id_across_accounts_and_environments(
    fake_modal: FakeModal, monkeypatch: pytest.MonkeyPatch
) -> None:
    import types
    from datetime import UTC, datetime

    client_a: Any = object()
    client_b: Any = object()
    cap_a = ModalSandbox(app_name='my-app', client=client_a, warn_if_no_tools=False)
    cap_b = ModalSandbox(app_name='my-app', client=client_b, warn_if_no_tools=False)

    # First sandbox died (`poll_result = 0`), then a replacement was created under the same name before `attach`.
    fake_modal.responder = lambda argv, timeout: ('/root\n', '', 0)
    ledger = InMemoryResourceLedger()
    backend1 = ModalSandboxBackend(
        app_name='my-app', client=client_a, ledger=ledger, owner=ResourceOwner('conversation', 'c-1')
    )
    sb1 = await backend1.get_sandbox()
    [entry] = await ledger.entries()
    assert isinstance(entry.data, dict)
    assert entry.data['app_id'] == 'ap-fake-1'
    name = fake_modal.sandboxes[0].name
    assert name is not None

    # Releasing with another Modal account's client gets a different `app_id` -> raises `WorkspaceError`!
    with pytest.raises(WorkspaceError, match='wrong Modal account or environment'):
        await cap_b.release(entry)

    # Releasing a default-env entry (`environment=''`) when sweeper has `MODAL_ENVIRONMENT=staging` fails `app_id`!
    with monkeypatch.context() as patch:
        patch.setattr(
            fake_modal.module,
            'config',
            types.SimpleNamespace(config={'environment': 'staging'}),
            raising=False,
        )
        with pytest.raises(WorkspaceError, match='wrong Modal account or environment'):
            await cap_a.release(entry)

    # Mark sb1 dead and create a replacement sandbox with the same name without updating the ledger entry.
    fake_modal.sandboxes[0].poll_result = 0
    app_a = await fake_modal.module.App.lookup.aio('my-app', client=client_a)
    sb2 = await fake_modal.module.Sandbox.create.aio(app=app_a, image=object(), name=name, client=client_a)
    assert sb2.object_id != sb1.object_id

    # `release(entry)` with matching account/app_id sees sb1 exited, falls through to name lookup, and terminates sb2!
    outcome = await cap_a.release(entry)
    assert outcome == 'released'
    assert fake_modal.sandboxes[1].shutting_down is True

    # Wrong provider, empty sandbox_id, or missing app_id are rejected.
    with pytest.raises(ValueError, match='unsupported resource provider'):
        await cap_a.release(
            ResourceEntry(
                key='k',
                provider='docker',
                owner=ResourceOwner('conversation', 'c-1'),
                data={'name': 'x', 'daemon_id': 'd'},
                opened_at=datetime(2026, 1, 1, tzinfo=UTC),
            )
        )
    with pytest.raises(ValidationError):
        await cap_a.release(
            ResourceEntry(
                key='k',
                provider='modal',
                owner=ResourceOwner('conversation', 'c-1'),
                data={'app_name': 'my-app', 'app_id': 'ap-1', 'name': 'n', 'sandbox_id': ''},
                opened_at=datetime(2026, 1, 1, tzinfo=UTC),
            )
        )


async def test_modal_capability_callable_ledger_custom_owner_and_reattach_skips_ledger(fake_modal: FakeModal) -> None:
    ledger = InMemoryResourceLedger()
    fake_modal.responder = lambda argv, timeout: ('/root\n', '', 0)

    cap: ModalSandbox[str] = ModalSandbox(
        warn_if_no_tools=False,
        ledger=lambda ctx: ledger if ctx.deps != 'skip' else None,
        resource_owner=lambda ctx: ResourceOwner('tenant', ctx.deps),
    )
    agent = Agent(TestModel(), deps_type=str, capabilities=[cap])

    res1 = await agent.run('go', deps='acme')
    await res1.workspace.working_dir()
    [entry] = await ledger.entries(owner=ResourceOwner('tenant', 'acme'))
    assert entry.attached is True
    assert res1.workspace.ref is not None

    # Reattaching by ref does not open a second ledger entry.
    res2 = await agent.run('again', deps='acme', workspace=res1.workspace.ref)
    await res2.workspace.working_dir()
    assert len(await ledger.entries()) == 1

    # Factory returning None skips ledger tracking.
    res3 = await agent.run('no ledger', deps='skip')
    await res3.workspace.working_dir()
    assert len(await ledger.entries()) == 1

    # Missing conversation_id without custom `resource_owner` raises `UserError` instead of falling back to `'run'`.
    from pydantic_ai.usage import RunUsage

    plain_cap: ModalSandbox[None] = ModalSandbox(warn_if_no_tools=False, ledger=ledger)
    ctx_no_conv = RunContext(deps=None, model=TestModel(), usage=RunUsage(), run_id='r-1', conversation_id=None)
    with pytest.raises(UserError, match='conversation_id'):
        plain_cap.get_workspace(ctx_no_conv, ref=None)


async def test_modal_cross_owner_resume_reconciles_unattached_entry_and_blocks_releasing(
    fake_modal: FakeModal,
) -> None:
    """Resuming by `ref` under a DIFFERENT owner (bare `workspace=ref`, forked conversation, or run-scoped owner)
    still reconciles the original owner's unattached entry so sweeps never kill it, and refuses a `releasing` entry."""
    from datetime import UTC, datetime, timedelta

    from pydantic_ai.durable_exec._workspace import error_as_data

    fake_modal.responder = lambda argv, timeout: ('/root\n', '', 0)

    # Test all three cross-owner resume modes: bare workspace=ref (new conversation), forked conversation, run-scoped.
    for mode in ('bare', 'fork', 'run-scoped'):
        ledger = _FailingResourceLedger()
        ledger.attach_error = RuntimeError('attach failed on run 1')
        owner1 = ResourceOwner('run' if mode == 'run-scoped' else 'conversation', f'{mode}-orig')

        backend1 = ModalSandboxBackend(app_name='my-app', ledger=ledger, owner=owner1)
        with pytest.raises(ResourceLedgerError, match='attach failed on run 1'):
            await backend1.get_sandbox()
        assert backend1.ref is not None
        [entry] = await ledger.entries(owner=owner1)
        assert entry.attached is False

        if mode == 'run-scoped':
            cap = ModalSandbox(
                app_name='my-app',
                ledger=ledger,
                resource_owner=lambda ctx: ResourceOwner('run', ctx.run_id or 'other'),
                warn_if_no_tools=False,
            )
            agent = Agent(TestModel(), capabilities=[cap])
            res2 = await agent.run('continue', run_id='run-2', workspace=backend1.ref)
        elif mode == 'fork':
            # Real fork: pass prior run's message_history with a brand-new conversation_id='new'.
            cap = ModalSandbox(app_name='my-app', ledger=ledger, warn_if_no_tools=False)
            agent = Agent(TestModel(), capabilities=[cap])
            res_seed = await agent.run('seed', conversation_id='conv-seed', workspace=backend1.ref)
            res2 = await agent.run(
                'forked',
                message_history=res_seed.all_messages(),
                conversation_id='new',
            )
        else:
            cap = ModalSandbox(app_name='my-app', ledger=ledger, warn_if_no_tools=False)
            agent = Agent(TestModel(), capabilities=[cap])
            res2 = await agent.run('bare resume', workspace=backend1.ref)

        await res2.workspace.working_dir()
        # Original owner's entry is now attached (and owner preserved)!
        [reconciled] = await ledger.entries(owner=owner1)
        assert reconciled.attached is True
        assert reconciled.owner == owner1

        # Sweeping 2 hours later leaves the live resumed sandbox completely untouched!
        future = datetime.now(UTC) + timedelta(hours=2)
        sweep = await sweep_abandoned_resources(ledger, [cap], now=lambda: future)
        assert sweep == ReleaseReport()
        assert fake_modal.sandboxes[-1].shutting_down is False

    # Claiming an entry for release rejects BOTH a resumed run under another owner AND a retry `open`!
    claimed = await ledger.claim_for_release(reconciled.key, expected_revision=reconciled.revision)
    assert claimed is not None
    resumed_claimed = ModalSandboxBackend(
        app_name='my-app',
        ref=backend1.ref,
        ledger=ledger,
        owner=ResourceOwner('conversation', 'other-owner'),
    )
    with pytest.raises(WorkspaceUnavailableError, match='claimed for release'):
        await resumed_claimed.get_sandbox()

    retry_backend = ModalSandboxBackend(app_name='my-app', ledger=ledger, owner=owner1)
    retry_backend._create_name = reconciled.key  # pyright: ignore[reportPrivateUsage]
    with pytest.raises(WorkspaceUnavailableError, match='claimed for release') as exc_info:
        await retry_backend.get_sandbox()
    assert error_as_data(exc_info.value) is not None


async def test_modal_ledger_edge_branches_and_native_cancel(
    fake_modal: FakeModal, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Cover Pass 1 skipping `from_name`, Pass 2 refusing unattached `releasing` entry, native `Task.cancel()` during
    early-close termination, `verify_modal_app` errors, missing `app_id`, `ResourceKeyConflictError`, and `resource_scope` TypeErrors."""
    import asyncio
    from datetime import UTC, datetime

    from pydantic_ai_harness.modal_sandbox._backend import verify_modal_app
    from pydantic_ai_harness.resource_ledger import ResourceKeyConflictError

    # 1. `resource_scope` TypeError branches (bad ledger type, bad factory return, bad resource_owner return).
    ctx = RunContext(deps=None, model=TestModel(), usage=RunUsage(), run_id='r', conversation_id='c')
    with pytest.raises(TypeError, match='`ledger` must be'):
        ModalSandbox(ledger='not-a-ledger', warn_if_no_tools=False).get_workspace(ctx, ref=None)  # pyright: ignore[reportArgumentType]
    with pytest.raises(TypeError, match='`ledger` factory must return'):
        ModalSandbox(ledger=lambda _c: 'bad', warn_if_no_tools=False).get_workspace(ctx, ref=None)  # pyright: ignore[reportArgumentType]
    with pytest.raises(TypeError, match='`resource_owner` factory must return'):
        ModalSandbox(
            ledger=InMemoryResourceLedger(),
            resource_owner=lambda _c: 'bad',  # pyright: ignore[reportArgumentType]
            warn_if_no_tools=False,
        ).get_workspace(ctx, ref=None)

    # 2. Pass 1 skips `Sandbox.from_name` even when an unrelated unattached entry exists and `from_name` fails.
    ledger = InMemoryResourceLedger()
    owner = ResourceOwner('conversation', 'c-1')
    b1 = ModalSandboxBackend(app_name='my-app', ledger=ledger, owner=owner)
    sb1 = await b1.get_sandbox()
    await ledger.open(
        'unrelated-unattached',
        provider='modal',
        owner=ResourceOwner('conversation', 'other'),
        data={'app_name': 'other', 'name': 'unrelated-unattached'},
    )
    with monkeypatch.context() as patch:
        patch.setattr(fake_modal.module.Sandbox, 'from_name', _LostLookup())
        resumed_ok = ModalSandboxBackend(
            app_name='my-app', ref=WorkspaceRef(provider='modal', id=sb1.object_id), ledger=ledger, owner=owner
        )
        assert (await resumed_ok.get_sandbox()).object_id == sb1.object_id

    # 3. Pass 2 refuses an unattached entry that is already `releasing=True` (owner deleted before first attach!).
    unattached_ledger = _FailingResourceLedger()
    unattached_ledger.attach_error = RuntimeError('attach failed')
    b2 = ModalSandboxBackend(app_name='my-app', ledger=unattached_ledger, owner=owner)
    with pytest.raises(ResourceLedgerError):
        await b2.get_sandbox()
    assert b2.ref is not None
    [unattached_entry] = await unattached_ledger.entries(owner=owner)
    assert await unattached_ledger.claim_for_release(unattached_entry.key, expected_revision=unattached_entry.revision)
    resumed_pass2 = ModalSandboxBackend(
        app_name='my-app', ref=b2.ref, ledger=unattached_ledger, owner=ResourceOwner('conversation', 'other')
    )
    with pytest.raises(WorkspaceUnavailableError, match='claimed for release'):
        await resumed_pass2.get_sandbox()

    # 4. Native `Task.cancel()` during early-close termination leaves `_ledger_cleanup_pending=True` so next call retries!
    cancel_ledger = _FailingResourceLedger()
    cancel_ledger.attach_error = ResourceEntryClosedError('closed early')
    term_started = anyio.Event()
    term_gate = anyio.Event()

    async def gated_from_id(*args: Any, **kwargs: Any) -> Any:
        term_started.set()
        await term_gate.wait()

    b3 = ModalSandboxBackend(app_name='my-app', ledger=cancel_ledger, owner=owner)
    with monkeypatch.context() as patch:
        patch.setattr(fake_modal.module.Sandbox.from_id, 'aio', gated_from_id)
        task = asyncio.create_task(b3.get_sandbox())
        await term_started.wait()
        # Cancel the underlying acquisition task directly (native `Task.cancel()` pierces `CancelScope(shield=True)`).
        assert b3._acquisition is not None  # pyright: ignore[reportPrivateUsage]
        b3._acquisition.cancel()  # pyright: ignore[reportPrivateUsage]
        with pytest.raises(asyncio.CancelledError):
            await task
    # After native cancel during cleanup, `_ref` and `_ledger_cleanup_pending` stay set so next call finishes termination!
    assert b3.ref is not None
    with pytest.raises(WorkspaceUnavailableError, match='has now been terminated'):
        await b3.get_sandbox()
    assert b3.ref is None

    # 5. `verify_modal_app` missing app and auth error, missing `app_id`, and `ResourceKeyConflictError`.
    class _MissingApp:
        async def aio(self, *args: object, **kwargs: object) -> Any:
            raise fake_modal.exception('NotFoundError')('no such app')

    class _AuthFailApp:
        async def aio(self, *args: object, **kwargs: object) -> Any:
            raise fake_modal.exception('AuthError')('bad token')

    class _NoIdApp:
        async def aio(self, *args: object, **kwargs: object) -> Any:
            return object()

    with monkeypatch.context() as patch:
        patch.setattr(fake_modal.module.App, 'lookup', _MissingApp())
        with pytest.raises(WorkspaceError, match='was not found'):
            await verify_modal_app('my-app', 'ap-1')
    with monkeypatch.context() as patch:
        patch.setattr(fake_modal.module.App, 'lookup', _AuthFailApp())
        with pytest.raises(WorkspaceUnavailableError, match='rejected the credentials'):
            await verify_modal_app('my-app', 'ap-1')
    with monkeypatch.context() as patch:
        patch.setattr(fake_modal.module.App, 'lookup', _NoIdApp())
        b_no_id = ModalSandboxBackend(app_name='my-app', ledger=InMemoryResourceLedger(), owner=owner)
        with pytest.raises(WorkspaceUnavailableError, match='returned no `app_id`'):
            await b_no_id.get_sandbox()

    conflict_ledger = InMemoryResourceLedger()
    await conflict_ledger.open(
        'dup-key',
        provider='modal',
        owner=ResourceOwner('conversation', 'other'),
        data={'app_name': 'my-app', 'name': 'dup-key'},
    )
    b_conflict = ModalSandboxBackend(app_name='my-app', ledger=conflict_ledger, owner=owner)
    b_conflict._create_name = 'dup-key'  # pyright: ignore[reportPrivateUsage]
    with pytest.raises(ResourceKeyConflictError):
        await b_conflict.get_sandbox()

    # 6. Ledger read failure on resume raises `ResourceLedgerError`.
    class _BrokenReadLedger(InMemoryResourceLedger):
        async def entries(self, *, owner: ResourceOwner | None = None) -> Sequence[ResourceEntry]:
            del owner
            raise RuntimeError('db down')

    b_broken_read = ModalSandboxBackend(
        app_name='my-app',
        ref=WorkspaceRef(provider='modal', id=sb1.object_id),
        ledger=_BrokenReadLedger(),
        owner=owner,
    )
    with pytest.raises(ResourceLedgerError, match='db down'):
        await b_broken_read.get_sandbox()
    del datetime, UTC


async def test_modal_destroy_backend_cross_tenant_isolation_and_custom_client_env(
    fake_modal: FakeModal, monkeypatch: pytest.MonkeyPatch
) -> None:
    import types
    from datetime import UTC, datetime, timedelta

    fake_modal.responder = lambda argv, timeout: ('/root\n', '', 0)
    ledger = _FailingResourceLedger()
    client_a: Any = object()
    client_b: Any = object()

    # 1. Custom `client=` fails closed when the server sets `MODAL_ENVIRONMENT` and `environment_name` is omitted
    # or empty; passing `environment_name=` creates in that environment and `release()` succeeds even from a
    # process configured with a DIFFERENT `MODAL_ENVIRONMENT`!
    with monkeypatch.context() as patch:
        patch.setattr(
            fake_modal.module,
            'config',
            types.SimpleNamespace(config={'environment': 'server-staging'}),
            raising=False,
        )
        cap_missing_env = ModalSandbox(app_name='app-a', client=client_a, ledger=ledger, warn_if_no_tools=False)
        with pytest.raises(WorkspaceUnavailableError, match='environment_name'):
            await (
                await Agent(TestModel(), capabilities=[cap_missing_env]).run('go', conversation_id='c-fail')
            ).workspace.working_dir()

        cap_empty_env = ModalSandbox(
            app_name='app-a', environment_name='', client=client_a, ledger=ledger, warn_if_no_tools=False
        )
        with pytest.raises(WorkspaceUnavailableError, match='environment_name'):
            await (
                await Agent(TestModel(), capabilities=[cap_empty_env]).run('go', conversation_id='c-fail2')
            ).workspace.working_dir()

        # Without a ledger, existing `client=` callers with `MODAL_ENVIRONMENT` keep working uninterrupted!
        no_ledger_backend = ModalSandboxBackend(app_name='app-a', client=client_a)
        assert (await no_ledger_backend.get_sandbox()).object_id.startswith('sb-')

        cap_env = ModalSandbox(
            app_name='app-a',
            environment_name='tenant-env',
            client=client_a,
            ledger=ledger,
            warn_if_no_tools=False,
        )
        res_env = await Agent(TestModel(), capabilities=[cap_env]).run('go', conversation_id='conv-env')
        await res_env.workspace.working_dir()
        [entry_env] = await ledger.entries(owner=ResourceOwner('conversation', 'conv-env'))
        assert isinstance(entry_env.data, dict)
        assert entry_env.data['environment'] == 'tenant-env'
        assert res_env.workspace.ref is not None

        # From a process with a DIFFERENT `MODAL_ENVIRONMENT`, `release()` still verifies `tenant-env` cleanly!
        patch.setattr(
            fake_modal.module,
            'config',
            types.SimpleNamespace(config={'environment': 'other-server-env'}),
            raising=False,
        )
        assert await cap_env.release(entry_env) == 'released'
        await ledger.close(entry_env.key)

    # 2. Without ambient `MODAL_ENVIRONMENT`, custom `client=` records `''`; `destroy()` with the WRONG client
    # raises `WorkspaceError` and leaves both the sandbox and the ledger entry intact!
    cap_a = ModalSandbox(app_name='app-a', client=client_a, ledger=ledger, warn_if_no_tools=False)
    cap_b = ModalSandbox(app_name='app-a', client=client_b, ledger=ledger, warn_if_no_tools=False)
    res_a = await Agent(TestModel(), capabilities=[cap_a]).run('go', conversation_id='conv-a')
    await res_a.workspace.working_dir()
    ref_a = res_a.workspace.ref
    assert ref_a is not None
    [entry_a] = await ledger.entries(owner=ResourceOwner('conversation', 'conv-a'))
    assert entry_a.resource_id == ref_a.id

    with pytest.raises(WorkspaceError, match='wrong Modal account or environment'):
        await cap_b.destroy(ref_a)
    [still_open_a] = await ledger.entries(owner=ResourceOwner('conversation', 'conv-a'))
    assert still_open_a.key == entry_a.key and still_open_a.releasing is False

    # With the matching client, `destroy(ref)` terminates and closes the entry; repeating is a quiet no-op.
    await cap_a.destroy(ref_a)
    assert await ledger.entries(owner=ResourceOwner('conversation', 'conv-a')) == ()
    await cap_a.destroy(ref_a)

    # Per-run callable `self.ledger` raises `UserError` on `backend()` / `destroy()` unless `ledger=` is passed.
    callable_cap: ModalSandbox[None] = ModalSandbox(
        app_name='app-a', client=client_a, ledger=lambda _ctx: ledger, warn_if_no_tools=False
    )
    with pytest.raises(UserError, match='explicit `ledger=`'):
        callable_cap.backend(ref_a)
    with pytest.raises(UserError, match='explicit `ledger=`'):
        await callable_cap.destroy(ref_a)

    # 3. `destroy(old_ref)` during a retried `open` cannot close the entry covering the new create!
    owner_retry = ResourceOwner('conversation', 'conv-retry')
    b_r = ModalSandboxBackend(app_name='app-a', client=client_a, ledger=ledger, owner=owner_retry)
    sb_old = await b_r.get_sandbox()
    [e_old] = await ledger.entries(owner=owner_retry)
    await ledger.open(
        e_old.key,
        provider='modal',
        owner=owner_retry,
        data={'app_name': 'app-a', 'app_id': 'ap-fake-1', 'name': e_old.key, 'environment': ''},
    )
    await cap_a.destroy(WorkspaceRef(provider='modal', id=sb_old.object_id))
    # Entry still exists for the retry create (resource_id was cleared on retry open)!
    assert await ledger.get(e_old.key) is not None
    await ledger.close(e_old.key)

    # 4. `backend(ref)` forwards static `self.ledger` without requiring `owner`, reconciling unattached entries.
    ledger.attach_error = RuntimeError('attach transient')
    owner_a = ResourceOwner('conversation', 'conv-a-resume')
    b_unattached = ModalSandboxBackend(app_name='app-a', client=client_a, ledger=ledger, owner=owner_a)
    with pytest.raises(ResourceLedgerError):
        await b_unattached.get_sandbox()
    assert b_unattached.ref is not None
    outside_backend = cap_a.backend(b_unattached.ref)
    await outside_backend.get_sandbox()
    [reconciled_a] = await ledger.entries(owner=owner_a)
    assert reconciled_a.attached is True and reconciled_a.resource_id == b_unattached.ref.id
    await ModalSandbox(client=client_a).destroy(b_unattached.ref, ledger=ledger)
    assert await ledger.entries(owner=owner_a) == ()

    # 5. Redeploy with a new `app_name` (`app-old` -> `app-new` in same account): Pass 2 still finds and attaches
    # the unattached entry from `app-old` so a subsequent sweep does NOT kill the live sandbox!
    ledger.attach_error = RuntimeError('attach failed on old app')
    owner_redeploy = ResourceOwner('conversation', 'conv-redeploy')
    b_old_app = ModalSandboxBackend(app_name='app-old', client=client_a, ledger=ledger, owner=owner_redeploy)
    with pytest.raises(ResourceLedgerError):
        await b_old_app.get_sandbox()
    assert b_old_app.ref is not None
    cap_new_app = ModalSandbox(app_name='app-new', client=client_a, ledger=ledger, warn_if_no_tools=False)
    await cap_new_app.backend(b_old_app.ref).get_sandbox()
    [redeployed_entry] = await ledger.entries(owner=owner_redeploy)
    assert redeployed_entry.attached is True and redeployed_entry.resource_id == b_old_app.ref.id
    sweep = await sweep_abandoned_resources(ledger, [cap_new_app], now=lambda: datetime.now(UTC) + timedelta(hours=2))
    assert sweep == ReleaseReport()
    await cap_new_app.destroy(b_old_app.ref)
    assert await ledger.entries(owner=owner_redeploy) == ()

    # 6. Cross-tenant resume isolation — EVEN when `App.lookup` fails (auth error / network error), Tenant B's
    # unattached entry is NEVER queried via `Sandbox.from_name` and NEVER blocks Tenant A's resume!
    await ledger.open(
        'tenant-b-unattached',
        provider='modal',
        owner=ResourceOwner('conversation', 'tenant-b'),
        data={'app_name': 'app-b', 'app_id': 'ap-tenant-b', 'name': 'tenant-b-unattached', 'environment': ''},
    )
    untracked_b = ModalSandboxBackend(app_name='app-a', client=client_a)
    sb_a = await untracked_b.get_sandbox()
    spy_from_name = AsyncMock()

    async def failing_app_lookup(app_name: str, **kwargs: Any) -> Any:
        assert app_name == 'app-b'
        raise fake_modal.exception('AuthError')('no access to tenant-b app')

    with monkeypatch.context() as patch:
        patch.setattr(fake_modal.module.Sandbox.from_name, 'aio', spy_from_name)
        patch.setattr(fake_modal.module.App.lookup, 'aio', failing_app_lookup)
        resumed_a = cap_a.backend(WorkspaceRef(provider='modal', id=sb_a.object_id))
        assert (await resumed_a.get_sandbox()).object_id == sb_a.object_id
    spy_from_name.assert_not_called()

    # Transient `App.lookup` error (e.g. `ConnectionError`) raises `ResourceLedgerError` so durable resume retries
    # rather than silently skipping reconciliation and letting a sweep kill the live sandbox later!
    async def transient_app_lookup(app_name: str, **kwargs: Any) -> Any:
        del app_name, kwargs
        raise fake_modal.exception('ConnectionError')('modal api blip')

    with monkeypatch.context() as patch:
        patch.setattr(fake_modal.module.App.lookup, 'aio', transient_app_lookup)
        with pytest.raises(ResourceLedgerError, match='modal api blip'):
            await cap_a.backend(WorkspaceRef(provider='modal', id=sb_a.object_id)).get_sandbox()

    # Empty-environment ledger entry with custom `client=` when process sets `MODAL_ENVIRONMENT` also raises
    # `ResourceLedgerError` instead of silently checking the wrong environment!
    with monkeypatch.context() as patch:
        patch.setattr(
            fake_modal.module,
            'config',
            types.SimpleNamespace(config={'environment': 'server-staging'}),
            raising=False,
        )
        with pytest.raises(ResourceLedgerError, match='empty environment'):
            await cap_a.backend(WorkspaceRef(provider='modal', id=sb_a.object_id)).get_sandbox()

    # 7. Concurrent revision bump during `ModalSandbox.destroy()` retries `claim_for_release` instead of returning
    # silently while the sandbox keeps billing; exhausted contention raises `ResourceLedgerError`!
    class _RacyDestroyModalLedger(InMemoryResourceLedger):
        def __init__(self) -> None:
            super().__init__()
            self.raced = False
            self.always_contend = False

        async def claim_for_release(self, key: str, *, expected_revision: str) -> str | None:
            if self.always_contend:
                return None
            if not self.raced:
                self.raced = True
                existing = await self.get(key)
                assert existing is not None
                await self.attach(key, existing.data, resource_id=existing.resource_id)
                return None
            return await super().claim_for_release(key, expected_revision=expected_revision)

    racy_modal_ledger = _RacyDestroyModalLedger()
    racy_cap = ModalSandbox(app_name='app-a', client=client_a, ledger=racy_modal_ledger, warn_if_no_tools=False)
    racy_res = await Agent(TestModel(), capabilities=[racy_cap]).run('go', conversation_id='conv-racy-modal')
    await racy_res.workspace.working_dir()
    racy_ref = racy_res.workspace.ref
    assert racy_ref is not None
    await racy_cap.destroy(racy_ref)
    assert await racy_modal_ledger.entries() == ()

    racy_modal_ledger.always_contend = True
    racy_res2 = await Agent(TestModel(), capabilities=[racy_cap]).run('go', conversation_id='conv-cont-modal')
    await racy_res2.workspace.working_dir()
    assert racy_res2.workspace.ref is not None
    with pytest.raises(ResourceLedgerError, match='concurrent updates'):
        await racy_cap.destroy(racy_res2.workspace.ref)


async def test_modal_ledger_reconciliation_lookup_and_terminate_edge_cases(
    fake_modal: FakeModal, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Cover reconciliation fallbacks, `_lookup_app` failures, `_recover_create` env, and `terminate_named_sandbox` errors."""
    import types

    from pydantic_ai.workspaces import WorkspaceRef, WorkspaceUnavailableError
    from pydantic_ai_harness.modal_sandbox._backend import (
        ModalSandboxBackend,
        _current_modal_environment,  # pyright: ignore[reportPrivateUsage]
        terminate_named_sandbox,
    )
    from pydantic_ai_harness.resource_ledger import (
        InMemoryResourceLedger,
        ResourceEntryClosedError,
        ResourceLedgerError,
        ResourceOwner,
    )

    owner = ResourceOwner('conversation', 'edge-modal')

    # 1. `_current_modal_environment` falls back to `MODAL_ENVIRONMENT` when `config` is absent or empty.
    monkeypatch.setenv('MODAL_ENVIRONMENT', 'from-env-var')
    assert _current_modal_environment(types.SimpleNamespace()) == 'from-env-var'
    assert (
        _current_modal_environment(types.SimpleNamespace(config=types.SimpleNamespace(config={'environment': ''})))
        == 'from-env-var'
    )
    monkeypatch.delenv('MODAL_ENVIRONMENT', raising=False)

    # 2. `terminate_named_sandbox` passes `environment_name`, returns `'not_found'` on `NotFoundError`,
    # and maps `AuthError`, `InvalidError`, and `InvalidError` subclasses.
    assert await terminate_named_sandbox('app-env', 'no-such-sb', environment_name='staging') == 'not_found'
    await ModalSandboxBackend(app_name='app-env', environment_name='staging').get_sandbox()
    env_sb_name = fake_modal.sandboxes[-1].name
    assert env_sb_name is not None
    assert await terminate_named_sandbox('app-env', env_sb_name, environment_name='staging') == 'released'
    with monkeypatch.context() as patch:
        patch.setattr(
            fake_modal.module.Sandbox.from_name,
            'aio',
            AsyncMock(side_effect=fake_modal.exception('AuthError')('bad token')),
        )
        with pytest.raises(WorkspaceUnavailableError, match='Credentials rejected'):
            await terminate_named_sandbox('app-env', 'sb-x')

        patch.setattr(
            fake_modal.module.Sandbox.from_name,
            'aio',
            AsyncMock(side_effect=fake_modal.exception('InvalidError')('bad name')),
        )
        with pytest.raises(WorkspaceUnavailableError, match='rejected sandbox lookup'):
            await terminate_named_sandbox('app-env', 'sb-x')

        class _InvalidSub(fake_modal.exception('InvalidError')):
            pass

        patch.setattr(
            fake_modal.module.Sandbox.from_name,
            'aio',
            AsyncMock(side_effect=_InvalidSub('conflict')),
        )
        with pytest.raises(_InvalidSub, match='conflict'):
            await terminate_named_sandbox('app-env', 'sb-x')

    # 3. `_lookup_app` error mapping (`_create_failure` returning failure vs `None`) and timeout (`app is None`).
    b_err = ModalSandboxBackend(app_name='app-err', environment_name='staging')
    with monkeypatch.context() as patch:
        patch.setattr(
            fake_modal.module.App.lookup,
            'aio',
            AsyncMock(side_effect=fake_modal.exception('AuthError')('bad auth')),
        )
        with pytest.raises(WorkspaceUnavailableError, match='Credentials rejected'):
            await b_err._lookup_app()  # pyright: ignore[reportPrivateUsage]

        patch.setattr(
            fake_modal.module.App.lookup,
            'aio',
            AsyncMock(side_effect=RuntimeError('unexpected lookup boom')),
        )
        with pytest.raises(RuntimeError, match='unexpected lookup boom'):
            await b_err._lookup_app()  # pyright: ignore[reportPrivateUsage]

        async def slow_lookup(*args: Any, **kwargs: Any) -> Any:
            await anyio.sleep_forever()

        patch.setattr('pydantic_ai_harness.modal_sandbox._backend._CREATE_TIMEOUT', 0.01)
        patch.setattr(fake_modal.module.App.lookup, 'aio', slow_lookup)
        with pytest.raises(TimeoutError, match='did not complete'):
            await b_err._lookup_app()  # pyright: ignore[reportPrivateUsage]

    # 4. `_recover_create` with explicit `environment_name` forwards `environment_name` to `Sandbox.from_name`.
    rec_sb = await ModalSandboxBackend(app_name='app-rec', environment_name='staging').get_sandbox()
    rec_sb_name = fake_modal.sandboxes[-1].name
    assert rec_sb_name is not None
    rec_backend = ModalSandboxBackend(app_name='app-rec', environment_name='staging')
    found_rec = await rec_backend._recover_create(rec_sb_name)  # pyright: ignore[reportPrivateUsage]
    assert found_rec is not None and found_rec.object_id == rec_sb.object_id

    # 5. Pass 1 unattached `find_by_resource_id` match + `_attach_resumed_entry` closed/generic errors.
    sb_live = await ModalSandboxBackend(app_name='app-rec').get_sandbox()

    class _PreIndexedUnattachedLedger(InMemoryResourceLedger):
        def __init__(self) -> None:
            super().__init__()
            self.fail_attach: Exception | None = None
            self.fail_entries = False
            self.hide_index = False

        async def find_by_resource_id(self, *, provider: str, resource_id: str) -> ResourceEntry | None:
            del provider, resource_id
            if self.hide_index:
                return None
            return await self.get('k-pre')

        async def entries(self, *, owner: ResourceOwner | None = None) -> Sequence[ResourceEntry]:
            if self.fail_entries:
                raise RuntimeError('entries db down')
            return await super().entries(owner=owner)

        async def attach(self, key: str, data: JsonValue, *, resource_id: str | None = None) -> None:
            if self.fail_attach is not None:
                raise self.fail_attach
            await super().attach(key, data, resource_id=resource_id)

    pre_ledger = _PreIndexedUnattachedLedger()
    await pre_ledger.open(
        'k-pre', provider='modal', owner=owner, data={'sandbox_id': sb_live.object_id, 'app_name': 'app-rec'}
    )
    # `_attach_resumed_entry` closed error -> WorkspaceUnavailableError
    pre_ledger.fail_attach = ResourceEntryClosedError('closed')
    with pytest.raises(WorkspaceUnavailableError, match='was closed'):
        await ModalSandboxBackend(
            ref=WorkspaceRef(provider='modal', id=sb_live.object_id), ledger=pre_ledger
        ).get_sandbox()
    # `_attach_resumed_entry` generic error -> ResourceLedgerError
    pre_ledger.fail_attach = RuntimeError('attach db blip')
    with pytest.raises(ResourceLedgerError, match='attach db blip'):
        await ModalSandboxBackend(
            ref=WorkspaceRef(provider='modal', id=sb_live.object_id), ledger=pre_ledger
        ).get_sandbox()
    # Now let Pass 1 attach succeed!
    pre_ledger.fail_attach = None
    await ModalSandboxBackend(ref=WorkspaceRef(provider='modal', id=sb_live.object_id), ledger=pre_ledger).get_sandbox()
    pre_entry = await pre_ledger.get('k-pre')
    assert pre_entry is not None and pre_entry.attached

    # 6. Pass 2 `entries()` failure -> ResourceLedgerError.
    pre_ledger.hide_index = True
    pre_ledger.fail_entries = True
    with pytest.raises(ResourceLedgerError, match='entries db down'):
        await ModalSandboxBackend(
            ref=WorkspaceRef(provider='modal', id=sb_live.object_id), ledger=pre_ledger
        ).get_sandbox()
    pre_ledger.fail_entries = False

    # 7. Pass 2 `_reconcile_resumed_by_id`: non-matching skipped, already-attached returns True, unattached attaches, releasing raises.
    await pre_ledger.open('k-other', provider='modal', owner=owner, data={'sandbox_id': 'sb-other'})
    # Already-attached `k-pre` matches via `_reconcile_resumed_by_id` and returns without re-attaching.
    await ModalSandboxBackend(ref=WorkspaceRef(provider='modal', id=sb_live.object_id), ledger=pre_ledger).get_sandbox()

    sb_by_id = await ModalSandboxBackend(app_name='app-rec').get_sandbox()
    await pre_ledger.open('k-by-id', provider='modal', owner=owner, data={'sandbox_id': sb_by_id.object_id})
    await ModalSandboxBackend(
        ref=WorkspaceRef(provider='modal', id=sb_by_id.object_id), ledger=pre_ledger
    ).get_sandbox()
    by_id_entry = await pre_ledger.get('k-by-id')
    assert by_id_entry is not None and by_id_entry.attached
    await pre_ledger.claim_for_release('k-by-id', expected_revision=by_id_entry.revision)
    with pytest.raises(WorkspaceUnavailableError, match='claimed for release'):
        await ModalSandboxBackend(
            ref=WorkspaceRef(provider='modal', id=sb_by_id.object_id), ledger=pre_ledger
        ).get_sandbox()

    # 8. Pass 2 `_matching_unattached_entries` (empty unattached, missing app_name, app_id cache hit, legacy no app_id)
    # and `_lookup_unattached_entry_id` (missing name, non-empty env, NotFoundError, generic error -> ResourceLedgerError, mismatched id).
    await ModalSandboxBackend(app_name='app-p2', environment_name='staging').get_sandbox()
    sb_other_name = fake_modal.sandboxes[-1].name
    assert sb_other_name is not None
    sb_target = await ModalSandboxBackend(app_name='app-p2', environment_name='staging').get_sandbox()
    app_p2 = await fake_modal.module.App.lookup.aio('app-p2', environment_name='staging')
    p2_ledger = InMemoryResourceLedger()
    # Empty unattached list hits `if not unattached: return []`.
    await ModalSandboxBackend(
        ref=WorkspaceRef(provider='modal', id=sb_target.object_id), ledger=p2_ledger
    ).get_sandbox()

    await p2_ledger.open('bad-no-app', provider='modal', owner=owner, data={'name': 'x'})
    await p2_ledger.open(
        'bad-no-name',
        provider='modal',
        owner=owner,
        data={'app_name': 'app-p2', 'app_id': app_p2.app_id, 'environment': 'staging'},
    )
    await p2_ledger.open(
        'legacy-missing',
        provider='modal',
        owner=owner,
        data={'app_name': 'app-p2', 'name': 'does-not-exist', 'environment': 'staging'},
    )
    await p2_ledger.open(
        'other-sb',
        provider='modal',
        owner=owner,
        data={'app_name': 'app-p2', 'app_id': app_p2.app_id, 'name': sb_other_name, 'environment': 'staging'},
    )
    # All 4 entries fail to match `sb_target`: bad-no-app skipped, bad-no-name returns (None, None),
    # legacy-missing hits NotFoundError, other-sb hits `found_id != sandbox.object_id` + app_id cache hit!
    await ModalSandboxBackend(
        ref=WorkspaceRef(provider='modal', id=sb_target.object_id), ledger=p2_ledger
    ).get_sandbox()

    # Transient `from_name` error raises `ResourceLedgerError` after scanning entries.
    with monkeypatch.context() as patch:
        patch.setattr(
            fake_modal.module.Sandbox.from_name,
            'aio',
            AsyncMock(side_effect=RuntimeError('from_name transient')),
        )
        with pytest.raises(ResourceLedgerError, match='from_name transient'):
            await ModalSandboxBackend(
                ref=WorkspaceRef(provider='modal', id=sb_target.object_id), ledger=p2_ledger
            ).get_sandbox()

    # 9. Internal guard branches in `_retry_pending_cleanup`, `_ensure_ledger_attached`, and `_acquire`.
    guard_b = ModalSandboxBackend(app_name='app-p2', ledger=p2_ledger, owner=owner)
    await guard_b._retry_pending_cleanup()  # pyright: ignore[reportPrivateUsage]
    guard_sb = await guard_b.get_sandbox()
    # `_ensure_ledger_attached` when already attached returns `_sandbox`; when cleanup pending raises.
    assert await guard_b._ensure_ledger_attached() is guard_sb  # pyright: ignore[reportPrivateUsage]
    assert await guard_b._acquire() is guard_sb  # pyright: ignore[reportPrivateUsage]
    guard_b._ledger_pending_attach = ('pending-k', guard_sb.object_id, '', app_p2.app_id)  # pyright: ignore[reportPrivateUsage]
    await p2_ledger.open('pending-k', provider='modal', owner=owner, data={'app_name': 'app-p2'})
    assert await guard_b._acquire() is guard_sb  # pyright: ignore[reportPrivateUsage]
    guard_b._ledger_closed = True  # pyright: ignore[reportPrivateUsage]
    with pytest.raises(WorkspaceUnavailableError, match='was closed'):
        await guard_b._acquire()  # pyright: ignore[reportPrivateUsage]
    guard_b._ledger_cleanup_pending = True  # pyright: ignore[reportPrivateUsage]
    with pytest.raises(WorkspaceUnavailableError, match='awaits termination'):
        await guard_b._ensure_ledger_attached()  # pyright: ignore[reportPrivateUsage]
    with pytest.raises(WorkspaceUnavailableError, match='awaits termination'):
        await guard_b._acquire()  # pyright: ignore[reportPrivateUsage]
