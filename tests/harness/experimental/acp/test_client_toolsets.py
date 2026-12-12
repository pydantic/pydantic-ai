"""Tests for the ACP-client-backed filesystem and terminal toolsets (`_client_toolsets.py`)."""

from __future__ import annotations

import asyncio
from pathlib import Path

import anyio
import pytest
from acp import Client, schema

from pydantic_ai import Agent, DeferredToolRequests, RunContext
from pydantic_ai.capabilities import AbstractCapability, LocalWorkspace, Toolset
from pydantic_ai.messages import ModelMessage, ModelResponse, TextPart, ToolCallPart, ToolReturnPart
from pydantic_ai.models.function import AgentInfo, FunctionModel
from pydantic_ai.models.test import TestModel
from pydantic_ai.toolsets import FunctionToolset
from pydantic_ai.usage import RunUsage
from pydantic_ai.workspaces import LocalWorkspaceBackend, ReadOnlyWorkspace, Workspace
from pydantic_ai_harness._workspace import READ_ONLY_FAILURE
from pydantic_ai_harness.code_mode import CodeMode, CodeModeToolset
from pydantic_ai_harness.experimental.acp import (
    ACPFileSystemToolset,
    ACPSession,
    ACPSessionConfig,
    ACPTerminalToolset,
    PydanticAIACPAgent,
    acp_filesystem,
    acp_terminal,
)
from pydantic_ai_harness.file_system import WRITE_FILE_KIND, WriteFileCallPart
from pydantic_ai_harness.permissions import Permissions
from pydantic_ai_harness.plan_mode import PlanMode
from pydantic_ai_harness.require_verification import RequireVerification, VerificationRequiredPart
from tests.harness._tool_calls import call_tool
from tests.harness.experimental.acp._acp_clients import RecordingClient


def _ctx() -> RunContext[None]:
    return RunContext[None](deps=None, model=TestModel(), usage=RunUsage(), prompt=None, messages=[], run_step=1)


def _session(client: Client, capabilities: schema.ClientCapabilities | None) -> ACPSession:
    return ACPSession(
        cwd='/ws',
        mcp_servers=[],
        client_capabilities=capabilities,
        client=client,
        session_id='sid',
    )


def _fs_caps(*, read: bool, write: bool) -> schema.ClientCapabilities:
    return schema.ClientCapabilities(fs=schema.FileSystemCapabilities(read_text_file=read, write_text_file=write))


async def test_session_toolset_capability_is_scanned_for_approval() -> None:
    class ApprovingClient(RecordingClient):
        async def request_permission(
            self,
            session_id: str,
            tool_call: schema.ToolCallUpdate,
            options: list[schema.PermissionOption],
            **kwargs: object,
        ) -> schema.RequestPermissionResponse:
            starts = [update for update in self.updates if isinstance(update, schema.ToolCallStart)]
            assert len(starts) == 1
            assert starts[0].status == 'pending'
            return schema.RequestPermissionResponse(
                outcome=schema.AllowedOutcome(outcome='selected', option_id='allow_once')
            )

    tools = FunctionToolset[None]()
    executed: list[str] = []

    @tools.tool_plain(requires_approval=True)
    def approve() -> str:
        executed.append('approved')
        return 'done'

    def session_config(session: ACPSession) -> ACPSessionConfig[None]:
        return ACPSessionConfig(deps=None, capabilities=[Toolset(tools)])

    adapter = PydanticAIACPAgent(Agent(TestModel()), session_config=session_config)
    client = ApprovingClient()
    adapter.on_connect(client)
    await adapter.initialize(protocol_version=1)
    session = await adapter.new_session(cwd='/ws')
    await adapter.prompt(
        prompt=[schema.TextContentBlock(type='text', text='Use the tool')], session_id=session.session_id
    )
    assert executed == ['approved']


# --- Filesystem toolset ----------------------------------------------------


async def test_read_file_reads_through_the_client() -> None:
    client = RecordingClient({'/ws/a.py': 'hello'})
    ts = ACPFileSystemToolset[None](client=client, session_id='sid')
    assert await ts.read_file('/ws/a.py') == 'hello'
    assert client.reads == [('/ws/a.py', 'sid')]  # path and session id reached the client unchanged


async def test_write_file_writes_through_the_client() -> None:
    client = RecordingClient()
    ts = ACPFileSystemToolset[None](client=client, session_id='sid')
    result = await ts.write_file(_ctx(), '/ws/b.py', 'data')
    assert client.writes == [('/ws/b.py', 'data', 'sid')]
    assert client.files['/ws/b.py'] == 'data'
    assert '/ws/b.py' in result  # confirmation names the path so the model knows the write landed


async def test_relative_paths_resolve_against_the_session_cwd() -> None:
    # ACP requires absolute paths on the wire, but a model routinely emits workspace-relative
    # ones (the local FileSystem tools take them); with a cwd the toolset resolves them.
    client = RecordingClient({'/ws/src/a.py': 'code'})
    ts = ACPFileSystemToolset[None](client=client, session_id='sid', cwd='/ws')
    assert await ts.read_file('src/a.py') == 'code'
    await ts.write_file(_ctx(), 'src/b.py', 'new')
    assert client.reads == [('/ws/src/a.py', 'sid')]
    assert client.writes == [('/ws/src/b.py', 'new', 'sid')]


async def test_absolute_paths_and_cwdless_toolsets_pass_paths_through() -> None:
    client = RecordingClient({'/elsewhere/a.py': 'x', 'raw.txt': 'y'})
    with_cwd = ACPFileSystemToolset[None](client=client, session_id='sid', cwd='/ws')
    assert await with_cwd.read_file('/elsewhere/a.py') == 'x'  # absolute paths are not rewritten
    without_cwd = ACPFileSystemToolset[None](client=client, session_id='sid')
    assert await without_cwd.read_file('raw.txt') == 'y'  # no cwd: passed through unchanged
    assert client.reads == [('/elsewhere/a.py', 'sid'), ('raw.txt', 'sid')]


async def test_filesystem_registers_read_file_and_write_file_tools() -> None:
    # The tool names match the local FileSystem capability so the default presenter renders them.
    ts = ACPFileSystemToolset[None](client=RecordingClient(), session_id='sid')
    assert set(await ts.get_tools(_ctx())) == {'read_file', 'write_file'}


async def test_acp_filesystem_builds_a_working_capability_when_fs_is_advertised() -> None:
    client = RecordingClient({'/ws/a.py': 'hi'})
    capability = acp_filesystem(_session(client, _fs_caps(read=True, write=True)))
    assert isinstance(capability, Toolset)

    def read_file(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        assert {tool.name for tool in info.function_tools} == {'read_file', 'write_file'}
        if len(messages) == 1:
            return ModelResponse(parts=[ToolCallPart('read_file', {'path': 'a.py'})])
        returns = [part for message in messages for part in message.parts if isinstance(part, ToolReturnPart)]
        assert len(returns) == 1
        assert returns[0].content == 'hi'
        return ModelResponse(parts=[TextPart('done')])

    await Agent(FunctionModel(read_file), deps_type=type(None), capabilities=[capability]).run('Read a.py')
    assert client.reads == [('/ws/a.py', 'sid')]


async def test_acp_filesystem_read_only_client_reads_via_acp_and_writes_locally(tmp_path: Path) -> None:
    # A read-only client keeps editor-native reads, but writes go to the local workspace disk
    # rather than the client (coherent only when the agent shares that disk -- see the helper docs).
    client = RecordingClient({str(tmp_path / 'notes.txt'): 'hello'})
    session = _session(client, _fs_caps(read=True, write=False))
    session = ACPSession(
        cwd=str(tmp_path),
        mcp_servers=session.mcp_servers,
        client_capabilities=session.client_capabilities,
        client=client,
        session_id=session.session_id,
    )
    capability = acp_filesystem(session)
    assert capability is not None

    assert await call_tool([capability], 'read_file', {'path': 'notes.txt'}) == 'hello'
    assert client.reads == [(str(tmp_path / 'notes.txt'), 'sid')]  # the read routed through the editor
    await call_tool([capability], 'write_file', {'path': 'out.txt', 'content': 'data'})
    assert client.writes == []  # the client was never asked to write
    assert (tmp_path / 'out.txt').read_text() == 'data'  # the write landed on local disk
    # With a session workspace configured, the write goes through it instead.
    read_only = ReadOnlyWorkspace(Workspace(LocalWorkspaceBackend(tmp_path)))
    refused = await call_tool([capability], 'write_file', {'path': 'other.txt', 'content': 'data'}, workspace=read_only)
    assert refused == READ_ONLY_FAILURE
    assert not (tmp_path / 'other.txt').exists()


def _write_once(path: str) -> FunctionModel:
    def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        if len(messages) == 1:
            return ModelResponse(parts=[ToolCallPart('write_file', {'path': path, 'content': 'data'})])
        return ModelResponse(parts=[TextPart('done')])

    return FunctionModel(respond)


async def test_write_file_has_the_write_file_tool_kind() -> None:
    """Not a VCR test: it inspects the registered tool definitions, with no provider request."""
    ts = ACPFileSystemToolset[None](client=RecordingClient(), session_id='sid')
    tools = await ts.get_tools(_ctx())
    assert tools['write_file'].tool_def.tool_kind == WRITE_FILE_KIND.id
    assert tools['read_file'].tool_def.tool_kind is None  # reads need no guard


@pytest.mark.parametrize('guard', ['auto', 'read-only', 'protected-path', 'plan-mode'])
async def test_guards_see_the_editor_write_as_a_file_write(tmp_path: Path, guard: str) -> None:
    """`Permissions` and `PlanMode` gate the editor-backed `write_file` like `FileSystem`'s own; `'auto'` lets it run."""
    client = RecordingClient()
    capabilities: list[AbstractCapability[None]] = [
        LocalWorkspace(tmp_path),
        Toolset(ACPFileSystemToolset[None](client=client, session_id='sid', cwd=str(tmp_path))),
    ]
    path = 'out.txt'
    if guard == 'auto':
        capabilities.append(Permissions('auto'))
    elif guard == 'read-only':
        capabilities.append(Permissions('read-only'))
    elif guard == 'protected-path':
        path = '.pax/settings.json'  # relative: the toolset resolves it against `cwd`
        capabilities.append(Permissions('auto', protected_paths=[str(tmp_path / '.pax')]))
    else:
        capabilities.append(PlanMode())
    agent = Agent(
        _write_once(path),
        deps_type=type(None),
        output_type=[str, DeferredToolRequests],
        capabilities=capabilities,
    )

    result = await agent.run('go')

    if guard == 'auto':
        assert result.output == 'done'
        assert client.writes == [(str(tmp_path / path), 'data', 'sid')]  # the client decides the write's reach
        calls = [
            part for message in result.all_messages() for part in message.parts if isinstance(part, WriteFileCallPart)
        ]
        assert [call.typed_args for call in calls] == [{'path': path, 'content': 'data'}]  # promoted by its kind
        return
    assert client.writes == []  # the write never reached the editor
    if guard == 'plan-mode':
        assert result.output == 'done'
    else:
        assert isinstance(result.output, DeferredToolRequests)
        assert [call.tool_name for call in result.output.approvals] == ['write_file']


async def test_require_verification_counts_the_editor_write_as_an_edit(tmp_path: Path) -> None:
    """A `RequireVerification` run that wrote code through the editor is sent back to verify it."""
    agent = Agent(
        _write_once('app.py'),
        deps_type=type(None),
        capabilities=[
            LocalWorkspace(tmp_path),
            Toolset(ACPFileSystemToolset[None](client=RecordingClient(), session_id='sid', cwd=str(tmp_path))),
            RequireVerification(),
        ],
    )

    result = await agent.run('go')

    assert [
        part.attempt
        for message in result.new_messages()
        for part in message.parts
        if isinstance(part, VerificationRequiredPart)
    ] == [1]


@pytest.mark.parametrize(
    'capabilities',
    [
        pytest.param(None, id='no-capabilities'),
        pytest.param(schema.ClientCapabilities(), id='no-fs'),
        pytest.param(_fs_caps(read=False, write=True), id='no-read'),
    ],
)
def test_acp_filesystem_returns_none_when_no_readable_filesystem(
    capabilities: schema.ClientCapabilities | None,
) -> None:
    assert acp_filesystem(_session(RecordingClient(), capabilities)) is None


# --- Terminal toolset ------------------------------------------------------


async def test_run_command_creates_a_terminal_in_the_session_cwd() -> None:
    client = RecordingClient(output='ok')
    await ACPTerminalToolset[None](client=client, session_id='sid', cwd='/ws').run_command('ls')
    assert client.created == [('ls', '/ws')]


async def test_terminal_registers_run_command_tool() -> None:
    ts = ACPTerminalToolset[None](client=RecordingClient(), session_id='sid')
    assert set(await ts.get_tools(_ctx())) == {'run_command'}


async def test_run_command_stays_native_under_code_mode() -> None:
    """`run_command` takes a command line, so CodeMode exposes it beside `run_code`, not inside it.

    Folding it in would make the model write a Monty script whose argument is a shell script
    quoted as a Python string, running the outer script locally and the inner one in the
    editor's terminal.
    """
    ts = ACPTerminalToolset[None](client=RecordingClient(), session_id='sid')
    wrapper = CodeMode[None]().get_wrapper_toolset(ts)
    assert isinstance(wrapper, CodeModeToolset)

    tools = await wrapper.get_tools(_ctx())

    assert set(tools) == {'run_command', 'run_code'}


@pytest.mark.parametrize(
    'kwargs, expected',
    [
        pytest.param({'output': 'hello', 'exit_code': 0}, 'hello', id='success'),
        pytest.param({'output': 'boom', 'exit_code': 2}, 'boom\n[exited with code 2]', id='nonzero-exit'),
        pytest.param(
            {'output': 'gone', 'exit_code': None, 'signal': 'SIGKILL'},
            'gone\n[terminated by signal SIGKILL]',
            id='signal',
        ),
        pytest.param(
            {'output': 'partial', 'truncated': True, 'no_exit_status': True},
            'partial\n[output truncated]',
            id='truncated-no-status',
        ),
    ],
)
async def test_run_command_formats_output_and_releases(kwargs: dict[str, object], expected: str) -> None:
    client = RecordingClient(**kwargs)  # pyright: ignore[reportArgumentType]
    result = await ACPTerminalToolset[None](client=client, session_id='sid', cwd='/ws').run_command('cmd')
    assert result == expected
    assert client.released == ['term-1']  # the terminal is always released


async def test_run_command_kills_and_releases_the_terminal_on_cancel() -> None:
    client = RecordingClient(block_exit=True)
    ts = ACPTerminalToolset[None](client=client, session_id='sid', cwd='/ws')
    async with anyio.create_task_group() as tg:
        tg.start_soon(ts.run_command, 'sleep 100')
        await client.exit_event.wait()  # the terminal exists and the command is running
        tg.cancel_scope.cancel()
    assert client.killed == ['term-1']  # killed before unwinding
    assert client.released == ['term-1']  # and released so it is not left behind


async def test_run_command_cancelled_during_create_still_kills_the_terminal() -> None:
    # A raw `task.cancel()` -- how the adapter and pydantic-ai actually deliver cancellation, and
    # which pierces anyio shields -- lands while the create is in flight. The request was already
    # on the wire, so the client started the command regardless; the late-learned terminal must
    # still be killed and released, not leaked running in the editor.
    client = RecordingClient(block_create=True)
    ts = ACPTerminalToolset[None](client=client, session_id='sid', cwd='/ws')
    task = asyncio.ensure_future(ts.run_command('sleep 100'))
    await asyncio.wait_for(client.create_event.wait(), timeout=5)
    task.cancel()
    client.release_create.set()  # the client answers the create only after the cancellation
    with pytest.raises(asyncio.CancelledError):
        await asyncio.wait_for(task, timeout=5)
    assert client.killed == ['term-1']
    assert client.released == ['term-1']


async def test_run_command_cancelled_during_a_failing_create_has_nothing_to_clean_up() -> None:
    class _CreateFails(RecordingClient):
        async def create_terminal(
            self,
            session_id: str,
            command: str,
            args: list[str] | None = None,
            env: list[schema.EnvVariable] | None = None,
            cwd: str | None = None,
            output_byte_limit: int | None = None,
            **kwargs: object,
        ) -> schema.CreateTerminalResponse:
            self.create_event.set()
            await self.release_create.wait()
            raise RuntimeError('client could not create a terminal')

    client = _CreateFails()
    ts = ACPTerminalToolset[None](client=client, session_id='sid', cwd='/ws')
    task = asyncio.ensure_future(ts.run_command('sleep 100'))
    await asyncio.wait_for(client.create_event.wait(), timeout=5)
    task.cancel()
    client.release_create.set()
    with pytest.raises(asyncio.CancelledError):
        await asyncio.wait_for(task, timeout=5)
    # No terminal ever existed: nothing to kill or release, and the create failure must not
    # replace the cancellation already unwinding.
    assert client.killed == []
    assert client.released == []


async def test_run_command_create_failure_propagates() -> None:
    class _CreateRaises(RecordingClient):
        async def create_terminal(
            self,
            session_id: str,
            command: str,
            args: list[str] | None = None,
            env: list[schema.EnvVariable] | None = None,
            cwd: str | None = None,
            output_byte_limit: int | None = None,
            **kwargs: object,
        ) -> schema.CreateTerminalResponse:
            raise RuntimeError('no terminal for you')

    client = _CreateRaises()
    ts = ACPTerminalToolset[None](client=client, session_id='sid', cwd='/ws')
    with pytest.raises(RuntimeError, match='no terminal'):
        await ts.run_command('ls')
    assert client.released == []  # nothing came into existence, so nothing is released


async def test_run_command_cancel_survives_a_failing_kill() -> None:
    class _KillRaises(RecordingClient):
        async def kill_terminal(
            self, session_id: str, terminal_id: str, **kwargs: object
        ) -> schema.KillTerminalResponse | None:
            self.killed.append(terminal_id)
            raise RuntimeError('client kill failed')

    client = _KillRaises(block_exit=True)
    ts = ACPTerminalToolset[None](client=client, session_id='sid', cwd='/ws')
    async with anyio.create_task_group() as tg:
        tg.start_soon(ts.run_command, 'sleep 100')
        await client.exit_event.wait()
        tg.cancel_scope.cancel()
    # The kill failure is suppressed, so cancellation still unwinds cleanly and the terminal is
    # still released rather than leaked.
    assert client.killed == ['term-1']
    assert client.released == ['term-1']


async def test_acp_terminal_builds_a_capability_when_terminal_is_advertised() -> None:
    client = RecordingClient(output='hi')
    capability = acp_terminal(_session(client, schema.ClientCapabilities(terminal=True)))
    assert isinstance(capability, Toolset)
    result = await Agent(TestModel(), deps_type=type(None), capabilities=[capability]).run('Run a command')
    assert 'hi' in result.output
    assert client.released == ['term-1']


@pytest.mark.parametrize(
    'capabilities',
    [
        pytest.param(None, id='no-capabilities'),
        pytest.param(schema.ClientCapabilities(terminal=False), id='terminal-false'),
        pytest.param(schema.ClientCapabilities(), id='terminal-unset'),
    ],
)
def test_acp_terminal_returns_none_when_terminal_is_unsupported(
    capabilities: schema.ClientCapabilities | None,
) -> None:
    assert acp_terminal(_session(RecordingClient(), capabilities)) is None
