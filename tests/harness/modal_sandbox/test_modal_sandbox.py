"""Focused public tests for the Modal workspace capability."""

from __future__ import annotations

import importlib
import os
import sys
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import anyio
import pytest

import pydantic_ai_harness.modal_sandbox as modal_sandbox_package
from pydantic_ai import Agent
from pydantic_ai.agent.spec import AgentSpec
from pydantic_ai.capabilities import AbstractCapability, PrefixTools
from pydantic_ai.durable_exec import JSON_CODEC, DurableRunContext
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
from pydantic_ai_harness._warn import HarnessDeprecationWarning
from pydantic_ai_harness.coder import Coder
from pydantic_ai_harness.file_system import FileSystem
from pydantic_ai_harness.modal_sandbox import ModalSandbox, ModalSandboxBackend, ModalSandboxNoToolsWarning

from .._recording_durability import RecordingDurability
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
    # A `path_authority` alone, with the default `'operator'`, still wraps.
    sandbox = ModalSandbox[object](image='python:3.13-slim', authority=authority, path_authority=path_authority)
    ctx = RunContext(deps=object(), model=TestModel(), usage=RunUsage())
    workspace = sandbox.get_workspace(ctx, ref=None)
    assert isinstance(workspace, AuthorityWorkspace)
    assert workspace.durable_policy() == (authority, path_authority)


def test_a_home_relative_path_authority_fails_at_construction() -> None:
    with pytest.raises(UserError, match='`~` is not expanded'):
        ModalSandbox[object](path_authority={'~/.config/app': 'operator'})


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


@pytest.mark.parametrize(
    ('removed_arguments', 'guidance'),
    [
        ({'sandbox_id': 'sb-1'}, "workspace=WorkspaceRef(provider='modal', id=sandbox_id)"),
        ({'session': object()}, 'ModalSandboxBackend(sandbox=<modal.Sandbox>)'),
        ({'default_command_timeout': 5.0}, 'Shell(default_timeout=...)'),
        ({'max_command_timeout': 60}, 'there is no direct equivalent, as nothing caps a timeout the model asks for'),
        ({'max_output_bytes': 1}, 'Shell(max_output_chars=...)'),
        ({'max_output_lines': 1}, 'ToolOutputLimits'),
        ({'max_read_bytes': 1}, 'FileSystem(max_read_lines=..., max_read_chars=...)'),
        ({'instructions': ''}, "belongs in the agent's `instructions`"),
    ],
)
def test_previous_constructor_arguments_warn_with_guidance(removed_arguments: dict[str, Any], guidance: str) -> None:
    # The previous `ModalSandbox` bundled its own tools; each of its arguments still constructs, and
    # the warning points at where that setting lives now.
    with pytest.warns(HarnessDeprecationWarning) as record:
        ModalSandbox(**removed_arguments)
    message = str(record[0].message)
    (name,) = removed_arguments
    assert message.startswith(f'`ModalSandbox({name}=...)` is deprecated')
    assert 'add `Shell()` and/or `FileSystem()`' in message
    assert f'- `{name}`: ' in message
    assert guidance in message
    # Only a sandbox `ModalSandbox` creates used to be terminated at run end; `sandbox_id` names the user's own.
    assert ('no longer terminated when the run ends' in message) == (name != 'sandbox_id')
    assert message.endswith('#upgrading-from-the-previous-modalsandbox')


def test_previous_arguments_passed_as_none_do_not_warn() -> None:
    # A config that spells out an argument as `None` sets nothing that needs moving.
    with warnings.catch_warnings():
        warnings.simplefilter('error')
        capability = ModalSandbox(sandbox_id=None, instructions=None)  # pyright: ignore[reportArgumentType]
    assert capability == ModalSandbox()


def test_several_previous_arguments_are_reported_together() -> None:
    with pytest.warns(
        HarnessDeprecationWarning, match=r'ModalSandbox\(sandbox_id=..., instructions=...\)` is deprecated\. '
    ) as record:
        ModalSandbox(sandbox_id='sb-1', instructions='')  # pyright: ignore[reportArgumentType]
    assert str(record[0].message).count('\n- `') == 2


def test_previous_sandbox_id_still_attaches_when_the_run_has_no_ref() -> None:
    with pytest.warns(HarnessDeprecationWarning, match=r'`ModalSandbox\(sandbox_id=...\)` is deprecated\. '):
        capability = ModalSandbox(sandbox_id='sb-1')  # pyright: ignore[reportArgumentType]
    ctx = RunContext(deps=None, model=TestModel(), usage=RunUsage())
    backend = capability.get_workspace(ctx, ref=None)
    assert isinstance(backend, ModalSandboxBackend)
    assert backend.ref == WorkspaceRef(provider='modal', id='sb-1')
    # A ref the run already has, from its history or its `workspace=`, wins.
    backend = capability.get_workspace(ctx, ref=WorkspaceRef(provider='modal', id='sb-2'))
    assert isinstance(backend, ModalSandboxBackend)
    assert backend.ref == WorkspaceRef(provider='modal', id='sb-2')


def test_previous_sandbox_id_survives_merging_with_a_same_id_capability() -> None:
    # Two capabilities under one `id` merge field by field; the one only `sandbox_id=` states must survive.
    with pytest.warns(HarnessDeprecationWarning):
        attached = ModalSandbox(id='sandbox', sandbox_id='sb-1')  # pyright: ignore[reportArgumentType]
    merged = ModalSandbox.combine([attached, ModalSandbox(id='sandbox')])
    ctx = RunContext(deps=None, model=TestModel(), usage=RunUsage())
    backend = merged.get_workspace(ctx, ref=None)
    assert isinstance(backend, ModalSandboxBackend)
    assert backend.ref == WorkspaceRef(provider='modal', id='sb-1')


def test_an_unknown_argument_is_still_a_type_error() -> None:
    with pytest.raises(TypeError, match="unexpected keyword argument 'imag'"):
        ModalSandbox(imag='python:3.13-slim')  # pyright: ignore[reportArgumentType]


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


async def test_no_tools_warning_does_not_advise_destroying_a_sandbox_id_sandbox(fake_modal: FakeModal) -> None:
    # The sandbox `sandbox_id=` names is the user's own; the previous `ModalSandbox` never terminated it either.
    with pytest.warns(HarnessDeprecationWarning):
        capability = ModalSandbox(sandbox_id='sb-1')  # pyright: ignore[reportArgumentType]
    agent = Agent(TestModel(), capabilities=[capability])
    with pytest.warns(ModalSandboxNoToolsWarning, match='registers no tools') as record:
        await agent.run('go')
    assert 'destroy' not in str(record[0].message)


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


def test_workdir_is_a_deprecated_alias_of_working_dir() -> None:
    with pytest.warns(
        HarnessDeprecationWarning,
        match=r'`ModalSandbox\(workdir=...\)` has been renamed to `ModalSandbox\(working_dir=...\)`',
    ):
        capability = ModalSandbox(workdir='/work')
    assert capability.working_dir == '/work'


def test_workdir_and_working_dir_together_are_refused() -> None:
    with pytest.raises(UserError, match='Pass `working_dir` only'):
        ModalSandbox(workdir='/a', working_dir='/b')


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


def test_empty_sandbox_id_is_rejected() -> None:
    with pytest.warns(HarnessDeprecationWarning), pytest.raises(UserError, match='empty string'):
        ModalSandbox(sandbox_id='')  # pyright: ignore[reportArgumentType]


def test_a_non_string_sandbox_id_is_rejected() -> None:
    # The deprecated argument is typed `Never`, so nothing static stops `sandbox_id=123` from becoming a ref.
    with (
        pytest.warns(HarnessDeprecationWarning),
        pytest.raises(UserError, match='must be a string naming a Modal sandbox, got 123'),
    ):
        ModalSandbox(sandbox_id=123)  # pyright: ignore[reportArgumentType]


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


def test_from_spec_keeps_the_deprecated_arguments_working() -> None:
    with pytest.warns(HarnessDeprecationWarning):
        capability = ModalSandbox[None].from_spec(workdir='/work')
    assert capability.working_dir == '/work'


class _LostLookup:
    async def aio(self, *args: Any, **kwargs: Any) -> Any:
        raise RuntimeError('worker lost')


def _run_ctx(run_id: str) -> RunContext[None]:
    return RunContext(deps=None, model=TestModel(), usage=RunUsage(), run_id=run_id, conversation_id='conversation-1')


def _in_another_worker(ctx: RunContext[None]) -> RunContext[Any]:
    """`ctx` as a durable unit in another worker gets it: serialized to JSON and restored."""
    payload = JSON_CODEC.dump(dict[str, object], DurableRunContext.serialize_run_context(ctx))
    return DurableRunContext.restore(
        JSON_CODEC.load(dict[str, object], payload),
        deps=None,
        agent=None,
        engine_spec=RecordingDurability.engine_spec,
    )


async def _crash_after_create(
    fake_modal: FakeModal, monkeypatch: pytest.MonkeyPatch, capability: ModalSandbox[None], ctx: RunContext[None]
) -> None:
    """Run a durable `ensure` attempt that dies after Modal created the sandbox, before any ref was recorded."""
    with monkeypatch.context() as patch:
        patch.setattr(fake_modal.module.Sandbox, 'from_name', _LostLookup())
        patch.setattr(fake_modal, 'create_reply_error', fake_modal.exception('ConnectionError')('reply lost'))
        crashed = capability.get_workspace(ctx, ref=None)
        assert crashed is not None
        with pytest.raises(fake_modal.exception('ConnectionError'), match='reply lost'):
            await Workspace(crashed).working_dir()


async def _ensure(capability: ModalSandbox[None], ctx: RunContext[Any]) -> WorkspaceRef | None:
    """Run a durable `ensure` attempt as the unit does: a new backend from `get_workspace(ctx, ref=None)`."""
    backend = capability.get_workspace(ctx, ref=None)
    assert backend is not None
    await Workspace(backend).working_dir()
    return backend.ref


async def test_a_retried_ensure_in_a_new_worker_reuses_the_sandbox_a_crashed_attempt_created(
    fake_modal: FakeModal, monkeypatch: pytest.MonkeyPatch
) -> None:
    # A durable `ensure` unit builds its backend with `get_workspace(ctx, ref=None)` on every attempt. A
    # retry in another worker after a crash that followed Modal's create has the same run context, but none
    # of the crashed backend's state.
    fake_modal.responder = lambda argv, timeout: ('/root\n', '', 0)
    capability = ModalSandbox[None]()
    await _crash_after_create(fake_modal, monkeypatch, capability, _run_ctx('run-1'))
    assert len(fake_modal.sandboxes) == 1

    assert await _ensure(capability, _in_another_worker(_run_ctx('run-1'))) == WorkspaceRef(
        provider='modal', id=fake_modal.sandboxes[0].object_id
    )
    assert len(fake_modal.sandboxes) == 1

    await _ensure(capability, _in_another_worker(_run_ctx('run-2')))
    assert len(fake_modal.sandboxes) == 2


async def test_a_retry_whose_lookup_also_fails_stays_retryable(
    fake_modal: FakeModal, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake_modal.responder = lambda argv, timeout: ('/root\n', '', 0)
    capability = ModalSandbox[None]()
    await _crash_after_create(fake_modal, monkeypatch, capability, _run_ctx('run-1'))

    # Modal refuses the taken name, and the lookup that would reattach fails too: the error is left for
    # the durable engine to retry, not turned into `WorkspaceUnavailableError`, which would end the run.
    with monkeypatch.context() as patch:
        patch.setattr(fake_modal.module.Sandbox, 'from_name', _LostLookup())
        with pytest.raises(fake_modal.exception('AlreadyExistsError')):
            await _ensure(capability, _in_another_worker(_run_ctx('run-1')))

    assert await _ensure(capability, _in_another_worker(_run_ctx('run-1'))) == WorkspaceRef(
        provider='modal', id=fake_modal.sandboxes[0].object_id
    )
    assert len(fake_modal.sandboxes) == 1


async def test_capabilities_with_different_ids_in_one_run_each_retry_into_their_own_sandbox(
    fake_modal: FakeModal, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake_modal.responder = lambda argv, timeout: ('/root\n', '', 0)
    capabilities = [ModalSandbox[None](id='first'), ModalSandbox[None](id='second', image='python:3.13-slim')]
    for capability in capabilities:
        await _crash_after_create(fake_modal, monkeypatch, capability, _run_ctx('run-1'))
    assert len(fake_modal.sandboxes) == 2

    refs = [await _ensure(capability, _in_another_worker(_run_ctx('run-1'))) for capability in capabilities]
    assert len(fake_modal.sandboxes) == 2
    assert refs == [WorkspaceRef(provider='modal', id=sandbox.object_id) for sandbox in fake_modal.sandboxes]
