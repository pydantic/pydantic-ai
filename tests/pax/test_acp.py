"""`pax acp`: the stock agent served over the Agent Client Protocol.

The adapter is driven over an in-memory socket pair, through the ACP SDK's real router and codec, with a
`FunctionModel`: what is under test is how Pax configures the harness adapter, not what a provider returns.
One test starts `pax acp` as a process and speaks ACP over its real stdin and stdout.
"""

import asyncio
import json
import os
import sys
from collections.abc import AsyncIterator
from pathlib import Path

import acp
import pytest
from acp import schema
from inline_snapshot import snapshot

from pydantic_ai.messages import ModelMessage, ToolCallPart, ToolReturnPart
from pydantic_ai.models.function import (
    AgentInfo,
    DeltaThinkingCalls,
    DeltaThinkingPart,
    DeltaToolCall,
    DeltaToolCalls,
    FunctionModel,
)
from pydantic_ai.usage import RunUsage, UsageLimits
from pydantic_ai_harness.experimental.acp import ToolCallPresentation
from pydantic_ai_pax.cli import acp as pax_acp, login as pax_login
from pydantic_ai_pax.cli.acp import TERMINAL_AUTH_ID, PaxACPAgent, open_acp_agent
from pydantic_ai_pax.commands import Command
from pydantic_ai_pax.config.settings_store import SettingsStore
from pydantic_ai_pax.models.context_window import ContextWindowModel
from pydantic_ai_pax.plugins import ACPSurface, Plugin, PluginHost, load_plugin
from tests._timeouts import READINESS_WAIT_TIMEOUT
from tests.conftest import IsStr
from tests.harness.experimental.acp._acp_clients import RecordingClientBase
from tests.harness.experimental.acp._wire import wire_agent
from tests.pax.cli_runner import CliRunner


class ApprovingClient(RecordingClientBase):
    """Allows every call it is asked about once, recording each request's title."""

    def __init__(self) -> None:
        super().__init__()
        self.asked: list[str | None] = []

    async def request_permission(
        self,
        session_id: str,
        tool_call: schema.ToolCallUpdate,
        options: list[schema.PermissionOption],
        **kwargs: object,
    ) -> schema.RequestPermissionResponse:
        self.asked.append(tool_call.title)
        return schema.RequestPermissionResponse(
            outcome=schema.AllowedOutcome(outcome='selected', option_id='allow_once')
        )

    def text(self) -> str:
        return ''.join(
            update.content.text
            for update in self.updates
            if isinstance(update, schema.AgentMessageChunk) and isinstance(update.content, schema.TextContentBlock)
        )


def _answered(messages: list[ModelMessage]) -> str | None:
    returned = [part for part in messages[-1].parts if isinstance(part, ToolReturnPart)]
    return str(returned[0].content) if returned else None


@pytest.mark.parametrize('trusted', [True, False])
async def test_a_session_works_in_the_folder_the_client_opens(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], trusted: bool
) -> None:
    """Commands run in the session's folder after the client approves them, with the trust you gave it.

    The launch directory, where the client started `pax acp`, is neither the command's directory nor where
    the instructions come from. A folder you never trusted keeps its `AGENTS.md` out of the instructions,
    and stderr, never stdout, says so, as it names the MCP servers the client offered, which are not connected.
    """
    launch, opened = tmp_path / 'launch', tmp_path / 'opened'
    for folder in (launch, opened):
        folder.mkdir()
        (folder / 'AGENTS.md').write_text(f'Rules from {folder.name}.')
    monkeypatch.chdir(launch)
    store = SettingsStore(tmp_path / 'config.db')
    if trusted:
        store.set_workspace_trust(opened, trusted=True)
    instructions: list[str] = []

    async def stream(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[str | DeltaToolCalls]:
        if (answer := _answered(messages)) is not None:
            yield f'ran in {answer.strip()}'
            return
        instructions.append(info.instructions or '')
        yield {0: DeltaToolCall(name='shell', json_args=json.dumps({'command': 'pwd'}), tool_call_id='pwd')}

    model = FunctionModel(stream_function=stream)
    async with open_acp_agent(workspace=launch, model=model, store=store, usage_limits=UsageLimits()) as adapter:
        async with wire_agent(adapter, ApprovingClient()) as (conn, client):
            await conn.initialize(protocol_version=acp.PROTOCOL_VERSION)
            server = schema.McpServerStdio(name='docs', command='docs-server', args=[], env=[])
            session = await conn.new_session(cwd=str(opened), mcp_servers=[server])
            response = await conn.prompt(session_id=session.session_id, prompt=[acp.text_block('Where are you?')])

    assert response.stop_reason == 'end_turn'
    assert client.asked == ['shell']
    assert client.text().splitlines()[0] == f'ran in {opened.resolve()}'
    assert ('Rules from opened.' in instructions[0]) is trusted
    assert 'Rules from launch.' not in instructions[0]
    captured = capsys.readouterr()
    assert captured.out == ''
    assert ('is untrusted, as you have not decided whether to trust it' in captured.err) is not trusted
    assert 'The MCP servers the client offered are not connected: docs.' in captured.err


REGISTRY_VALIDATOR_CAPABILITIES = {
    'terminal': True,
    'fs': {'readTextFile': True, 'writeTextFile': True},
    '_meta': {'terminal_output': True, 'terminal-auth': True},
}
"""What the ACP Registry's `verify_agents.py --auth-check` sends, which needs a `terminal` or `agent` method back.

From https://github.com/agentclientprotocol/registry/blob/main/.github/workflows/client.py.
"""


@pytest.mark.parametrize(
    'capabilities, terminal',
    [
        pytest.param(schema.ClientCapabilities(auth=schema.AuthCapabilities(terminal=True)), True, id='auth'),
        pytest.param(
            schema.ClientCapabilities.model_validate(REGISTRY_VALIDATOR_CAPABILITIES), True, id='registry-meta'
        ),
        pytest.param(schema.ClientCapabilities(auth=schema.AuthCapabilities(terminal=False)), False, id='declined'),
        pytest.param(schema.ClientCapabilities(), False, id='unsaid'),
        pytest.param(None, False, id='none'),
    ],
)
async def test_terminal_auth_is_offered_to_clients_that_run_it(
    tmp_path: Path, capabilities: schema.ClientCapabilities | None, terminal: bool
) -> None:
    """The client appends `--login` to the command it runs `pax acp` with: the sign-in, which exits when done.

    A client says it can with ACP's `auth.terminal`, or, as older clients and the ACP Registry's validator do,
    with `_meta['terminal-auth']`.
    """
    store = SettingsStore(tmp_path / 'config.db')
    async with open_acp_agent(workspace=tmp_path, model='test', store=store, usage_limits=UsageLimits()) as adapter:
        async with wire_agent(adapter) as (conn, _client):
            response = await conn.initialize(protocol_version=acp.PROTOCOL_VERSION, client_capabilities=capabilities)
    assert response.agent_info is not None
    assert response.agent_info.name == 'pax'
    methods = [method.model_dump(exclude_none=True) for method in response.auth_methods or ()]
    expected: list[dict[str, object]] = [
        {
            'id': TERMINAL_AUTH_ID,
            'name': 'Sign in with pax',
            'description': (
                'Runs pax --login to sign in to openai-codex or github-copilot, then exits. For an API key '
                'used as PROVIDER@PROFILE:MODEL, run pax --login PROVIDER@PROFILE in a terminal.'
            ),
            'args': ['--login'],
            'type': 'terminal',
        }
    ]
    assert methods == (expected if terminal else [])


async def test_the_agent_keeps_its_name_under_another_command(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Under the deprecated `clai2` command, clients still see `pax`, and Terminal Auth names the command it opens."""
    monkeypatch.setattr(pax_acp, 'command_name', lambda: 'clai2')
    store = SettingsStore(tmp_path / 'config.db')
    async with open_acp_agent(workspace=tmp_path, model='test', store=store, usage_limits=UsageLimits()) as adapter:
        async with wire_agent(adapter) as (conn, _client):
            response = await conn.initialize(
                protocol_version=acp.PROTOCOL_VERSION,
                client_capabilities=schema.ClientCapabilities(auth=schema.AuthCapabilities(terminal=True)),
            )
    assert response.agent_info is not None
    assert response.agent_info.name == 'pax'
    assert [method.name for method in response.auth_methods or ()] == ['Sign in with clai2']


async def test_authenticate_needs_nothing_more(tmp_path: Path) -> None:
    """Credentials are read when a turn runs, so authenticating after the terminal sign-in just succeeds."""
    store = SettingsStore(tmp_path / 'config.db')
    async with open_acp_agent(workspace=tmp_path, model='test', store=store, usage_limits=UsageLimits()) as adapter:
        async with wire_agent(adapter) as (conn, _client):
            await conn.initialize(protocol_version=acp.PROTOCOL_VERSION)
            assert await conn.authenticate(method_id=TERMINAL_AUTH_ID) == schema.AuthenticateResponse()


@pytest.fixture
def served(monkeypatch: pytest.MonkeyPatch) -> list[PaxACPAgent]:
    """Each adapter `pax acp` would serve on stdio, captured instead of reading this process's stdin."""
    adapters: list[PaxACPAgent] = []

    async def run_agent(agent: PaxACPAgent, **kwargs: object) -> None:
        assert kwargs == {'use_unstable_protocol': True}
        adapters.append(agent)

    monkeypatch.setattr(acp, 'run_agent', run_agent)
    return adapters


@pytest.fixture
def models(monkeypatch: pytest.MonkeyPatch) -> list[object]:
    """The model and request limit each `pax acp` launch serves the stock agent with."""
    seen: list[object] = []
    serve = pax_acp.serve_acp

    async def serve_acp(*, workspace: Path, model: str, store: SettingsStore, usage_limits: UsageLimits) -> None:
        seen.append((model, usage_limits.request_limit))
        await serve(workspace=workspace, model=model, store=store, usage_limits=usage_limits)

    monkeypatch.setattr(pax_acp, 'serve_acp', serve_acp)
    return seen


def test_pax_acp_serves_over_stdio(run_cli: CliRunner, served: list[PaxACPAgent], models: list[object]) -> None:
    result = run_cli('acp')
    assert (result.returncode, result.stdout) == (0, '')
    assert len(served) == 1
    # Pax's default model, its default request limit.
    assert models == snapshot([('openai-codex:gpt-6-astra', 10000)])


def test_the_model_follows_the_flag_then_the_environment_then_your_settings(
    run_cli: CliRunner, served: list[PaxACPAgent], models: list[object], monkeypatch: pytest.MonkeyPatch
) -> None:
    # Saved in a session, as `pax config` refuses a model change: the agent can run `pax` too.
    SettingsStore().set('model', 'anthropic:claude-sonnet-4-6')
    run_cli('acp')
    monkeypatch.setenv('CLAI_MODEL', 'openai:gpt-5.2')
    run_cli('acp', '--request-limit', '7')
    run_cli('-m', 'test', 'acp')
    run_cli('acp', '-m', 'test')
    assert models == snapshot(
        [
            ('anthropic:claude-sonnet-4-6', 10000),
            ('openai:gpt-5.2', 7),
            ('test', 10000),
            ('test', 10000),
        ]
    )


@pytest.fixture
def logins(monkeypatch: pytest.MonkeyPatch) -> list[list[str]]:
    """The `/login` arguments each `--login` runs, answering as a sign-in that succeeded."""
    seen: list[list[str]] = []

    async def login_command(args: list[str], **kwargs: object) -> str:
        seen.append(args)
        return 'openai@work connected, saved in the OS credential store. Use openai@work:MODEL.'

    monkeypatch.setattr(pax_login, 'login_command', login_command)
    return seen


@pytest.mark.parametrize(
    'args, target',
    [
        pytest.param(['--login'], [], id='replaced'),
        pytest.param(['acp', '--login'], [], id='appended'),
        pytest.param(['acp', '-m', 'test', '--request-limit', '7', '--login'], [], id='appended-to-options'),
        pytest.param(['--login', 'openai@work'], ['openai@work'], id='named'),
    ],
)
def test_login_signs_in_and_exits(
    run_cli: CliRunner, served: list[PaxACPAgent], logins: list[list[str]], args: list[str], target: list[str]
) -> None:
    """Terminal Auth's `--login` works whether the client appends it to `pax acp` or replaces the arguments with it.

    It signs in and exits 0 without serving ACP, so the client reconnects, as ACP's auth-methods RFD asks.
    """
    result = run_cli(*args)
    assert (result.returncode, result.stdout.strip()) == (
        0,
        'openai@work connected, saved in the OS credential store. Use openai@work:MODEL.',
    )
    assert logins == [target]
    assert served == []


@pytest.mark.parametrize(
    'answer, error',
    [
        pytest.param('', 'Sign-in cancelled.', id='picker-dismissed'),
        pytest.param('GitHub Copilot sign-in cancelled.', 'GitHub Copilot sign-in cancelled.', id='prompt-cancelled'),
    ],
)
def test_a_cancelled_login_exits_1(
    run_cli: CliRunner, monkeypatch: pytest.MonkeyPatch, answer: str, error: str
) -> None:
    """A client treats a non-zero exit as a failed sign-in, and stays where it was."""

    async def login_command(args: list[str], **kwargs: object) -> str:
        return answer

    monkeypatch.setattr(pax_login, 'login_command', login_command)
    result = run_cli('acp', '--login')
    assert (result.returncode, result.stdout) == (1, '')
    assert error in result.stderr


def test_a_login_pax_cannot_run_exits_1(run_cli: CliRunner) -> None:
    result = run_cli('--login', 'nonsense')
    assert (result.returncode, result.stdout) == (1, '')
    assert 'openai-codex' in result.stderr


def test_ctrl_c_ends_a_login_with_status_130(run_cli: CliRunner, monkeypatch: pytest.MonkeyPatch) -> None:
    async def login_command(args: list[str], **kwargs: object) -> str:
        raise KeyboardInterrupt

    monkeypatch.setattr(pax_login, 'login_command', login_command)
    assert run_cli('acp', '--login').returncode == 130


@pytest.mark.parametrize(
    'args',
    [
        ['--login', '-p', 'hi'],
        ['--login', '--web'],
        ['--login', '--update'],
        ['--login', '--resume', 'abc'],
        ['--login', '-c'],
        ['--login', '--session-id', 'abc'],
        ['--login', '--fork-session'],
        ['--login', '--worktree'],
        ['--login', '-a', 'module:agent'],
        ['--login', '-x', 'sandbox'],
        ['plugins', 'list'],
    ],
)
def test_options_login_cannot_take(run_cli: CliRunner, logins: list[list[str]], args: list[str]) -> None:
    if args[0] == 'plugins':
        args = ['--login=openai@work', *args]
    result = run_cli(*args)
    assert result.returncode == 2
    assert '--login can only be combined with acp, --model, --request-limit, and --database' in result.stderr
    assert logins == []


def test_ctrl_c_ends_acp_with_status_130(run_cli: CliRunner, monkeypatch: pytest.MonkeyPatch) -> None:
    """A client, or you in the terminal it started, interrupting the server: `pax acp` exits 130, as `pax -p` does."""

    async def run_agent(agent: PaxACPAgent, **kwargs: object) -> None:
        raise KeyboardInterrupt

    monkeypatch.setattr(acp, 'run_agent', run_agent)
    result = run_cli('acp', '-m', 'test')
    assert (result.returncode, result.stdout) == (130, '')


def test_without_a_model_acp_says_how_to_choose_one(run_cli: CliRunner, served: list[PaxACPAgent]) -> None:
    SettingsStore().set('model', None)
    result = run_cli('acp')
    assert result.returncode == 2
    assert 'Choose a model with -m PROVIDER:NAME' in result.stderr
    assert served == []


@pytest.mark.parametrize('source', ['saved', 'flag', 'environment'])
def test_a_fallback_chain_stops_acp_at_launch(
    run_cli: CliRunner, served: list[PaxACPAgent], monkeypatch: pytest.MonkeyPatch, source: str
) -> None:
    """Chains live in your settings database, which `open_stock_agent` does not read, so every prompt would fail."""
    args = ['acp']
    if source == 'saved':
        SettingsStore().set('model', 'chain:work')
    elif source == 'flag':
        args += ['-m', 'chain:work']
    else:
        monkeypatch.setenv('CLAI_MODEL', 'chain:work')
    result = run_cli(*args)
    assert result.returncode == 2
    assert 'pax acp cannot run chain:work; choose a model with -m PROVIDER:NAME' in result.stderr
    assert served == []


@pytest.mark.parametrize(
    'args, error',
    [
        (['acp', 'extra'], '`acp` does not accept arguments'),
        (['acp', 'config'], '`acp` does not accept arguments'),
        (['acp', '--', 'hi'], '`acp` does not accept arguments'),
        (['acp', '-p', 'hi'], '`acp` cannot be combined with --prompt'),
        (['acp', '--web'], '`acp` cannot be combined with --prompt'),
        (['acp', '--update'], '`acp` cannot be combined with --prompt'),
        (['acp', '--resume', 'abc'], '`acp` cannot be combined with --prompt'),
        (['acp', '-c'], '`acp` cannot be combined with --prompt'),
        (['acp', '--session-id', 'abc'], '`acp` cannot be combined with --prompt'),
        (['acp', '--fork-session'], '`acp` cannot be combined with --prompt'),
        (['acp', '--worktree'], '`acp` cannot be combined with --prompt'),
        (['acp', '-a', 'module:agent'], '`acp` cannot be combined with --prompt'),
        (['acp', '-x', 'sandbox'], '`acp` cannot be combined with --prompt'),
    ],
)
def test_options_acp_cannot_take(run_cli: CliRunner, served: list[PaxACPAgent], args: list[str], error: str) -> None:
    result = run_cli(*args)
    assert result.returncode == 2
    assert error in result.stderr
    assert served == []


@pytest.mark.subprocess(reason='stdout must carry nothing but the protocol, which only a real stdio peer shows')
async def test_pax_acp_passes_the_registry_auth_check_over_stdio(tmp_path: Path) -> None:
    """The ACP Registry's handshake, as its validator writes it: the first line on stdout must be the answer.

    It needs an auth method of type `terminal` or `agent`; then a session opens in the folder sent.
    """
    env = {name: value for name, value in os.environ.items() if not name.startswith('COVERAGE_')}
    process = await asyncio.create_subprocess_exec(
        *(sys.executable, '-m', 'pydantic_ai_pax', 'acp', '-m', 'test'),
        stdin=asyncio.subprocess.PIPE,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.DEVNULL,
        env=env,
        cwd=tmp_path,
    )
    assert process.stdin is not None and process.stdout is not None

    async def call(request_id: int, method: str, params: dict[str, object]) -> dict[str, object]:
        assert process.stdin is not None and process.stdout is not None
        request = {'jsonrpc': '2.0', 'id': request_id, 'method': method, 'params': params}
        process.stdin.write(json.dumps(request).encode() + b'\n')
        await process.stdin.drain()
        async with asyncio.timeout(READINESS_WAIT_TIMEOUT):  # A server that never answers fails, not hangs.
            line = await process.stdout.readline()
        response = json.loads(line)
        assert response['id'] == request_id, response
        return response['result']

    try:
        initialized = await call(
            1,
            'initialize',
            {
                'protocolVersion': 1,
                'clientInfo': {'name': 'ACP Registry Validator', 'version': '1.0.0'},
                'clientCapabilities': REGISTRY_VALIDATOR_CAPABILITIES,
            },
        )
        session = await call(2, 'session/new', {'cwd': str(tmp_path), 'mcpServers': []})
    finally:
        process.stdin.close()
        await process.wait()
    assert initialized['agentInfo'] == {'name': 'pax', 'version': IsStr()}
    assert initialized['authMethods'] == [
        {
            'id': TERMINAL_AUTH_ID,
            'name': 'Sign in with pax',
            'description': (
                'Runs pax --login to sign in to openai-codex or github-copilot, then exits. For an API key '
                'used as PROVIDER@PROFILE:MODEL, run pax --login PROVIDER@PROFILE in a terminal.'
            ),
            'args': ['--login'],
            'type': 'terminal',
        }
    ]
    assert session['sessionId'] == IsStr()


def test_plugin_get_acp_surface_default_and_override() -> None:
    from io import StringIO

    from rich.console import Console

    class PlainPlugin(Plugin):
        pass

    surface = ACPSurface(models=('openai:gpt-5.2',))

    class SurfacePlugin(Plugin):
        def get_acp_surface(self) -> ACPSurface | None:
            return surface

    host = PluginHost(name='test', console=Console(file=StringIO()), settings={})
    assert load_plugin(PlainPlugin, host).acp_surface is None
    assert load_plugin(SurfacePlugin, host).acp_surface is surface


async def test_acp_settings_configure_capabilities_models_and_approval(tmp_path: Path) -> None:
    store = SettingsStore(tmp_path / 'config.db')
    store.set('acp.approval', 'full')
    store.set('acp.prompt.image', True)
    store.set('acp.prompt.audio', True)
    store.set('acp.prompt.embedded_context', True)
    store.set('acp.models', 'saved')
    store.set('acp.connect_client_mcp_servers', True)
    store.add_model(name='anthropic:claude-sonnet-4-6')

    async with open_acp_agent(workspace=tmp_path, model='test', store=store, usage_limits=UsageLimits()) as adapter:
        async with wire_agent(adapter, ApprovingClient()) as (conn, _client):
            init = await conn.initialize(protocol_version=acp.PROTOCOL_VERSION)
            session = await conn.new_session(cwd=str(tmp_path), mcp_servers=[])

    assert init.agent_capabilities is not None
    assert init.agent_capabilities.prompt_capabilities == schema.PromptCapabilities(
        image=True, audio=True, embedded_context=True
    )
    assert init.agent_capabilities.mcp_capabilities == schema.McpCapabilities(http=True, sse=True)
    assert session.config_options is not None
    assert len(session.config_options) == 1
    model_option = session.config_options[0]
    assert isinstance(model_option, schema.SessionConfigOptionSelect)
    assert [opt.value for opt in model_option.options] == ['test', 'anthropic:claude-sonnet-4-6']

    # Verify `acp.approval='full'` runs tools without asking permission.
    store.set('acp.models', 'none')

    async def stream(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[str | DeltaToolCalls]:
        if (answer := _answered(messages)) is not None:
            yield f'done: {answer.strip()}'
            return
        yield {0: DeltaToolCall(name='shell', json_args=json.dumps({'command': 'echo ok'}), tool_call_id='c1')}

    model = FunctionModel(stream_function=stream)
    async with open_acp_agent(workspace=tmp_path, model=model, store=store, usage_limits=UsageLimits()) as adapter:
        async with wire_agent(adapter, ApprovingClient()) as (conn, client):
            await conn.initialize(protocol_version=acp.PROTOCOL_VERSION)
            session = await conn.new_session(cwd=str(tmp_path), mcp_servers=[])
            response = await conn.prompt(session_id=session.session_id, prompt=[acp.text_block('run')])

    assert response.stop_reason == 'end_turn'
    assert client.asked == []
    assert 'done: ok' in client.text()


def test_connect_mcp_servers_builds_toolsets_and_reports_unsupported(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    servers = [
        schema.McpServerStdio(
            name='local',
            command='echo',
            args=['hi'],
            env=[schema.EnvVariable(name='FOO', value='bar')],
        ),
        schema.HttpMcpServer(
            type='http',
            name='remote-http',
            url='https://example.com/mcp',
            headers=[schema.HttpHeader(name='Authorization', value='Bearer x')],
        ),
        schema.SseMcpServer(
            type='sse',
            name='remote-sse',
            url='https://example.com/sse',
            headers=[],
        ),
        schema.AcpMcpServer(type='acp', name='acp-native', id='acp-1'),
    ]
    toolsets = pax_acp._connect_mcp_servers(servers, tmp_path)  # pyright: ignore[reportPrivateUsage]
    assert [t.id for t in toolsets] == ['local', 'remote-http', 'remote-sse']
    assert 'Unsupported client MCP server transport: acp-native.' in capsys.readouterr().err


async def test_acp_surface_composition_precedence_and_presenter_chaining(tmp_path: Path) -> None:
    store = SettingsStore(tmp_path / 'config.db')
    seen_usage: list[RunUsage] = []

    def first_presenter(call: ToolCallPart) -> ToolCallPresentation | None:
        if call.tool_name == 'custom_tool':
            return ToolCallPresentation(kind='search', title='First presenter')
        return None

    def second_presenter(call: ToolCallPart) -> ToolCallPresentation | None:
        if call.tool_name == 'shell':
            return ToolCallPresentation(kind='execute', title='Second presenter shell')
        return None

    def custom_usage(usage: RunUsage) -> schema.UsageUpdate:
        seen_usage.append(usage)
        return schema.UsageUpdate(session_update='usage_update', used=usage.input_tokens, size=128_000)

    first = ACPSurface(
        prompt_capabilities=schema.PromptCapabilities(image=True),
        tool_presenter=first_presenter,
        commands=(
            Command(name='ping', description='Reply pong', handler=lambda args: f'pong {" ".join(args)}'.strip()),
        ),
        usage=custom_usage,
    )
    second = ACPSurface(
        prompt_capabilities=schema.PromptCapabilities(audio=True),
        tool_presenter=second_presenter,
        commands=(Command(name='ignored', description='Ignored', handler=lambda _: 'no'),),
        usage=lambda _: schema.UsageUpdate(session_update='usage_update', used=0, size=1),
    )

    async def stream(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[str | DeltaToolCalls]:
        if (answer := _answered(messages)) is not None:
            yield f'ran: {answer.strip()}'
            return
        yield {0: DeltaToolCall(name='shell', json_args=json.dumps({'command': 'echo hi'}), tool_call_id='s1')}

    model = FunctionModel(stream_function=stream)
    async with open_acp_agent(
        workspace=tmp_path, model=model, store=store, usage_limits=UsageLimits(), surfaces=(first, second)
    ) as adapter:
        async with wire_agent(adapter, ApprovingClient()) as (conn, client):
            init = await conn.initialize(protocol_version=acp.PROTOCOL_VERSION)
            session = await conn.new_session(cwd=str(tmp_path), mcp_servers=[])
            cmd_resp = await conn.prompt(session_id=session.session_id, prompt=[acp.text_block('/ping world')])
            turn_resp = await conn.prompt(session_id=session.session_id, prompt=[acp.text_block('run shell')])

    assert init.agent_capabilities is not None
    # First non-None prompt_capabilities wins.
    assert init.agent_capabilities.prompt_capabilities == schema.PromptCapabilities(image=True)
    # First non-None commands wins, advertised via AvailableCommandsUpdate, and dispatched on /ping.
    cmd_updates = [u for u in client.updates if isinstance(u, schema.AvailableCommandsUpdate)]
    assert len(cmd_updates) == 1
    assert [(c.name, c.description) for c in cmd_updates[0].available_commands] == [('ping', 'Reply pong')]
    assert cmd_resp.stop_reason == 'end_turn'
    assert 'pong world' in client.text()
    # Second presenter chained after first and presented `shell`.
    assert client.asked == ['Second presenter shell']
    assert turn_resp.stop_reason == 'end_turn'
    # First non-None usage wins.
    usage_updates = [u for u in client.updates if isinstance(u, schema.UsageUpdate)]
    assert len(usage_updates) == 1
    assert usage_updates[0].size == 128_000
    assert len(seen_usage) == 1

    # First non-None `models` wins over later plugins and `acp.models`.
    async with open_acp_agent(
        workspace=tmp_path,
        model='test',
        store=store,
        usage_limits=UsageLimits(),
        surfaces=(
            ACPSurface(models=('openai:gpt-5.2', 'anthropic:claude-sonnet-4-6')),
            ACPSurface(models=('google-gla:gemini-2.5-pro',)),
        ),
    ) as adapter:
        async with wire_agent(adapter, ApprovingClient()) as (conn, _client):
            await conn.initialize(protocol_version=acp.PROTOCOL_VERSION)
            session = await conn.new_session(cwd=str(tmp_path), mcp_servers=[])
    assert session.config_options is not None
    opt = session.config_options[0]
    assert isinstance(opt, schema.SessionConfigOptionSelect)
    assert [o.value for o in opt.options] == ['openai:gpt-5.2', 'anthropic:claude-sonnet-4-6']


async def test_thought_chunks_and_default_usage_update_work_by_default(tmp_path: Path) -> None:
    store = SettingsStore(tmp_path / 'config.db')
    calls = 0

    async def stream(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[str | DeltaThinkingCalls]:
        nonlocal calls
        calls += 1
        if calls == 1:
            yield {0: DeltaThinkingPart(content='thinking deeply')}
        else:
            yield 'final answer'

    model = ContextWindowModel(FunctionModel(stream_function=stream), window=64_000)
    async with open_acp_agent(
        workspace=tmp_path,
        model=model,
        store=store,
        usage_limits=UsageLimits(),
    ) as adapter:
        async with wire_agent(adapter, ApprovingClient()) as (conn, client):
            await conn.initialize(protocol_version=acp.PROTOCOL_VERSION)
            session = await conn.new_session(cwd=str(tmp_path), mcp_servers=[])
            response = await conn.prompt(session_id=session.session_id, prompt=[acp.text_block('hello')])

    assert response.stop_reason == 'end_turn'
    thoughts = ''.join(
        u.content.text
        for u in client.updates
        if isinstance(u, schema.AgentThoughtChunk) and isinstance(u.content, schema.TextContentBlock)
    )
    assert thoughts == 'thinking deeply'
    usage_updates = [u for u in client.updates if isinstance(u, schema.UsageUpdate)]
    assert len(usage_updates) == 1
    assert usage_updates[0].size == 64_000
    assert usage_updates[0].used >= 0


@pytest.mark.parametrize(
    'surface, exc_type',
    [
        pytest.param(ACPSurface(prompt_capabilities='bad'), TypeError, id='bad-prompt-caps'),  # type: ignore[arg-type]
        pytest.param(ACPSurface(tool_presenter='not-callable'), TypeError, id='bad-presenter'),  # type: ignore[arg-type]
        pytest.param(ACPSurface(models='openai:gpt-5.2'), TypeError, id='models-str'),
        pytest.param(ACPSurface(models=('',)), ValueError, id='models-empty'),
        pytest.param(ACPSurface(commands=('not-a-command',)), TypeError, id='bad-command'),  # type: ignore[arg-type]
        pytest.param(
            ACPSurface(
                commands=(
                    Command(name='dup', description='a', handler=lambda _: ''),
                    Command(name='dup', description='b', handler=lambda _: ''),
                )
            ),
            ValueError,
            id='duplicate-commands',
        ),
        pytest.param(ACPSurface(usage='not-callable'), TypeError, id='bad-usage'),  # type: ignore[arg-type]
    ],
)
async def test_invalid_acp_surface_fails_before_initialize(
    tmp_path: Path, surface: ACPSurface, exc_type: type[Exception]
) -> None:
    store = SettingsStore(tmp_path / 'config.db')
    with pytest.raises(exc_type):
        async with open_acp_agent(
            workspace=tmp_path, model='test', store=store, usage_limits=UsageLimits(), surfaces=(surface,)
        ):
            pass  # pragma: no cover
