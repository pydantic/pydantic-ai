"""Public AgentCore workspace capability tests."""

from __future__ import annotations

import importlib
import re
import sys
from collections.abc import Callable
from dataclasses import fields

import pytest

from pydantic_ai import Agent
from pydantic_ai.agent.spec import AgentSpec
from pydantic_ai.exceptions import UserError
from pydantic_ai.messages import ModelMessage, ModelRequest, ModelResponse, TextPart, ToolCallPart, ToolReturnPart
from pydantic_ai.models.function import AgentInfo, FunctionModel
from pydantic_ai.models.test import TestModel
from pydantic_ai.tools import RunContext
from pydantic_ai.usage import RunUsage
from pydantic_ai.workspaces import AuthorityWorkspace, Workspace, WorkspaceRef, WorkspaceUnavailableError
from pydantic_ai_harness.bedrock_agentcore_sandbox import BedrockAgentCoreSandbox, BedrockAgentCoreSandboxBackend
from pydantic_ai_harness.coder import Coder

from .._tool_calls import call_tools
from .fake_agentcore import FakeAgentCore, client_error


def _ctx() -> RunContext[None]:
    return RunContext(deps=None, model=TestModel(), usage=RunUsage())


def test_root_package_exports_the_capability_and_backend() -> None:
    import pydantic_ai_harness

    assert pydantic_ai_harness.BedrockAgentCoreSandbox is BedrockAgentCoreSandbox
    assert pydantic_ai_harness.BedrockAgentCoreSandboxBackend is BedrockAgentCoreSandboxBackend
    assert {'BedrockAgentCoreSandbox', 'BedrockAgentCoreSandboxBackend'} <= set(pydantic_ai_harness.__all__)


def test_missing_bedrock_agentcore_extra_has_an_install_hint(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(sys.modules, 'boto3', None)
    for name in [name for name in sys.modules if name.startswith('pydantic_ai_harness.bedrock_agentcore_sandbox')]:
        monkeypatch.delitem(sys.modules, name)
    with pytest.raises(
        ImportError, match=r'^Install `pydantic-ai-harness\[bedrock-agentcore\]` to use BedrockAgentCoreSandbox\.$'
    ):
        importlib.import_module('pydantic_ai_harness.bedrock_agentcore_sandbox')


def test_env_is_not_shown_in_repr() -> None:
    secret = 'sensitive-credential-value'
    assert secret not in repr(BedrockAgentCoreSandbox(env={'TOKEN': secret}))


def test_session_is_not_shown_in_repr(fake_agentcore: FakeAgentCore) -> None:
    assert 'tenant-a' not in repr(BedrockAgentCoreSandbox(session=fake_agentcore.aws_session('tenant-a')))  # pyright: ignore[reportArgumentType]


async def test_session_reaches_start_attach_and_destroy(fake_agentcore: FakeAgentCore) -> None:
    capability = BedrockAgentCoreSandbox[None](session=fake_agentcore.aws_session('tenant-a'))  # pyright: ignore[reportArgumentType]
    new = capability.get_workspace(_ctx(), ref=None)
    assert isinstance(new, BedrockAgentCoreSandboxBackend)
    await new.working_dir()
    assert new.ref is not None
    for backend in (capability.get_workspace(_ctx(), ref=new.ref), capability.backend(new.ref)):
        assert isinstance(backend, BedrockAgentCoreSandboxBackend)
        await backend.working_dir()
    await capability.destroy(new.ref)
    assert [settings['session'] for settings in fake_agentcore.clients] == ['tenant-a'] * 7
    assert not any(session.active for session in fake_agentcore.sessions.values())


async def test_no_session_leaves_it_to_the_default_chain(fake_agentcore: FakeAgentCore) -> None:
    backend = BedrockAgentCoreSandboxBackend()
    await backend.working_dir()
    assert backend.ref is not None
    await BedrockAgentCoreSandbox[None]().destroy(backend.ref)
    assert [settings['session'] for settings in fake_agentcore.clients] == [None] * 3


@pytest.mark.parametrize(
    ('settings', 'message'),
    [
        ({'working_dir': 'repo'}, "working_dir must be an absolute POSIX path or None, got 'repo'"),
        ({'session_timeout': 0}, 'session_timeout must be an integer of at least 1, got 0'),
        ({'session_timeout': True}, 'session_timeout must be an integer of at least 1, got True'),
        ({'session_timeout': 28_801}, 'session_timeout must be at most 28800, got 28801'),
        ({'env': {'PORT': 3000}}, '`env`: env keys and values must be strings.'),
        ({'env': {'A=B': 'x'}}, '`env`: env keys must be non-empty without `=` or NUL'),
        ({'defer_loading': True}, '`BedrockAgentCoreSandbox` does not support `defer_loading=True`'),
        (
            {'path_authority': {'~/repo': 'none'}},
            "`path_authority` paths are paths on the sandbox or host, so `~` is not expanded: got '~/repo'",
        ),
    ],
)
def test_invalid_settings_fail_at_construction(settings: dict[str, object], message: str) -> None:
    with pytest.raises(UserError, match=re.escape(message)):
        BedrockAgentCoreSandbox(**settings)  # pyright: ignore[reportArgumentType]


def test_capability_declines_a_foreign_reference() -> None:
    assert BedrockAgentCoreSandbox[None]().get_workspace(_ctx(), ref=WorkspaceRef(provider='e2b', id='x')) is None


def test_capability_attaches_to_its_own_reference() -> None:
    ref = WorkspaceRef(provider='bedrock-agentcore', id='my-interpreter-abc/session1')
    backend = BedrockAgentCoreSandbox[None]().get_workspace(_ctx(), ref=ref)
    assert isinstance(backend, BedrockAgentCoreSandboxBackend)
    assert backend.ref == ref
    assert BedrockAgentCoreSandbox[None]().backend(ref).ref == ref


async def test_backend_for_a_ref_attaches_with_the_capability_settings(fake_agentcore: FakeAgentCore) -> None:
    started = BedrockAgentCoreSandboxBackend()
    await started.working_dir()
    assert started.ref is not None
    work = fake_agentcore.home / 'work'
    work.mkdir()
    capability = BedrockAgentCoreSandbox[None](
        region_name='eu-central-1', working_dir=str(work), env={'GREETING': 'hello'}
    )
    backend = capability.backend(started.ref)
    assert await backend.working_dir() == str(work)
    assert (await backend.run(['sh', '-c', 'echo "$GREETING"'])).stdout == 'hello\n'
    assert fake_agentcore.clients[-1]['region_name'] == 'eu-central-1'
    assert len(fake_agentcore.sessions) == 1


async def test_agent_runs_start_fresh_sessions_without_history(fake_agentcore: FakeAgentCore) -> None:
    agent = Agent(TestModel(call_tools=['run_command']), capabilities=[BedrockAgentCoreSandbox()])

    @agent.tool
    async def run_command(ctx: RunContext[object]) -> str:
        return (await ctx.workspace.run(['echo', 'ok'])).stdout

    await agent.run('run')
    await agent.run('run')
    assert len(fake_agentcore.sessions) == 2


async def test_a_session_with_lowered_authority_keeps_it_when_attached_again(fake_agentcore: FakeAgentCore) -> None:
    capability = BedrockAgentCoreSandbox(authority='none', path_authority={'own': 'operator'})
    agent = Agent(TestModel(call_tools=['authority_of']), capabilities=[capability])
    seen: list[tuple[str, str]] = []

    @agent.tool
    async def authority_of(ctx: RunContext[object]) -> str:
        await ctx.workspace.write_text('own/notes.md', 'mine')
        seen.append((await ctx.workspace.authority_of('README.md'), await ctx.workspace.authority_of('own/notes.md')))
        return 'ok'

    first = await agent.run('go')
    assert isinstance(first.workspace, AuthorityWorkspace)
    await agent.run('go', workspace=first.workspace.ref)
    assert seen == [('none', 'operator'), ('none', 'operator')]
    assert len(fake_agentcore.sessions) == 1


def test_agent_spec_schema_publishes_every_field_but_the_session() -> None:
    """`from_spec` lists its fields by hand, so each new field must be added there too."""
    definitions = AgentSpec.model_json_schema_with_capabilities([BedrockAgentCoreSandbox])['$defs']
    assert sorted(definitions['spec_params_BedrockAgentCoreSandbox']['properties']) == [
        'authority',
        'code_interpreter',
        'defer_loading',
        'description',
        'env',
        'id',
        'path_authority',
        'region_name',
        'session_timeout',
        'working_dir',
    ]
    published = set(definitions['spec_params_BedrockAgentCoreSandbox']['properties'])
    # Fields set outside `__init__`, such as the `_authority_ceiling` every capability has, aren't spec fields.
    assert published == {field.name for field in fields(BedrockAgentCoreSandbox) if field.init} - {'session'}


def test_from_spec_forwards_the_settings() -> None:
    def build(make: Callable[..., BedrockAgentCoreSandbox[None]]) -> BedrockAgentCoreSandbox[None]:
        return make(
            id='sandbox',
            description='a sandbox',
            region_name='eu-central-1',
            code_interpreter='my-interpreter-abc',
            session_timeout=3600,
            working_dir='/work',
            env={'FOO': 'bar'},
            authority='user',
            path_authority={'/work/vendor': 'none'},
        )

    assert build(BedrockAgentCoreSandbox[None].from_spec) == build(BedrockAgentCoreSandbox[None])


async def test_agent_without_workspace_use_starts_no_session(fake_agentcore: FakeAgentCore) -> None:
    agent = Agent(TestModel(custom_output_text='done'), capabilities=[BedrockAgentCoreSandbox()])
    assert (await agent.run('hello')).output == 'done'
    assert not fake_agentcore.sessions


async def test_capability_forwards_its_settings_and_a_run_does_not_stop_the_session(
    fake_agentcore: FakeAgentCore,
) -> None:
    fake_agentcore.code_interpreters.add('my-interpreter-abc')
    work = fake_agentcore.home / 'work'
    capability = BedrockAgentCoreSandbox(
        region_name='eu-central-1',
        code_interpreter='my-interpreter-abc',
        session_timeout=3600,
        working_dir=str(work),
        env={'GREETING': 'hello'},
    )
    agent = Agent(TestModel(call_tools=['run_command']), capabilities=[capability])

    @agent.tool
    async def run_command(ctx: RunContext[object]) -> str:
        return (await ctx.workspace.run(['sh', '-c', 'echo "$GREETING from $(pwd)"'])).stdout

    result = await agent.run('run')
    assert f'hello from {work}' in result.output
    [session] = fake_agentcore.sessions.values()
    assert (session.code_interpreter, session.timeout, session.active) == ('my-interpreter-abc', 3600, True)
    assert fake_agentcore.clients[0]['region_name'] == 'eu-central-1'
    assert isinstance(result.workspace, Workspace)
    assert result.workspace.ref == WorkspaceRef(
        provider='bedrock-agentcore', id=f'my-interpreter-abc/{session.session_id}'
    )


async def test_agent_history_attaches_the_same_session(fake_agentcore: FakeAgentCore) -> None:
    def model(messages: list[ModelMessage], _info: AgentInfo) -> ModelResponse:
        request = messages[-1]
        if isinstance(request, ModelRequest) and any(isinstance(part, ToolReturnPart) for part in request.parts):
            return ModelResponse(parts=[TextPart(content='done')])
        return ModelResponse(parts=[ToolCallPart(tool_name='remember', args={}, tool_call_id='call')])

    agent = Agent(FunctionModel(model), capabilities=[BedrockAgentCoreSandbox()])
    seen: list[str] = []

    @agent.tool
    async def remember(ctx: RunContext[object]) -> str:
        if await ctx.workspace.exists('marker.txt'):
            seen.append(await ctx.workspace.read_text('marker.txt'))
        else:
            await ctx.workspace.write_text('marker.txt', 'persisted')
            seen.append('created')
        return seen[-1]

    first = await agent.run('go')
    await agent.run('go', message_history=first.all_messages())
    assert seen == ['created', 'persisted']
    assert len(fake_agentcore.sessions) == 1


async def test_coder_works_in_the_session(fake_agentcore: FakeAgentCore) -> None:
    shell_output, read_output = await call_tools(
        [BedrockAgentCoreSandbox(), Coder()],
        [('shell', {'command': 'echo made-in-session > note.txt'}), ('read_file', {'path': 'note.txt'})],
    )
    assert '"exit_code": 0' in shell_output
    assert 'made-in-session' in read_output
    assert (fake_agentcore.home / 'note.txt').read_text() == 'made-in-session\n'


async def test_destroy_stops_the_session_and_is_idempotent(fake_agentcore: FakeAgentCore) -> None:
    backend = BedrockAgentCoreSandboxBackend()
    await backend.working_dir()
    assert backend.ref is not None
    capability = BedrockAgentCoreSandbox[None]()
    await capability.destroy(backend.ref)
    await capability.destroy(backend.ref)
    await capability.destroy(WorkspaceRef(provider='bedrock-agentcore', id='aws.codeinterpreter.v1/never-existed'))
    assert not list(fake_agentcore.active())
    with pytest.raises(WorkspaceUnavailableError, match='is not active in this region'):
        await BedrockAgentCoreSandboxBackend(ref=backend.ref).working_dir()


async def test_destroy_maps_refused_credentials_and_passes_transient_errors(fake_agentcore: FakeAgentCore) -> None:
    ref = WorkspaceRef(provider='bedrock-agentcore', id='aws.codeinterpreter.v1/session1')
    fake_agentcore.queue('stop', client_error('AccessDeniedException', 'not allowed', 'StopCodeInterpreterSession'))
    with pytest.raises(
        WorkspaceUnavailableError, match=r'^AgentCore refused the AWS credentials \(AccessDeniedException\)\.$'
    ):
        await BedrockAgentCoreSandbox[None]().destroy(ref)
    throttled = client_error('ThrottlingException', 'slow down', 'StopCodeInterpreterSession')
    fake_agentcore.queue('stop', throttled)
    with pytest.raises(type(throttled), match='slow down'):
        await BedrockAgentCoreSandbox[None]().destroy(ref)


async def test_destroy_rejects_a_foreign_reference(fake_agentcore: FakeAgentCore) -> None:
    with pytest.raises(
        ValueError, match=re.escape("unsupported workspace provider 'e2b'; expected 'bedrock-agentcore'")
    ):
        await BedrockAgentCoreSandbox[None]().destroy(WorkspaceRef(provider='e2b', id='x'))
    assert not fake_agentcore.clients
