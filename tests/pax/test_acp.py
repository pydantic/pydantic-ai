"""`pax acp`: Pax served over the Agent Client Protocol.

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

from pydantic_ai.messages import ModelMessage, ToolReturnPart
from pydantic_ai.models.function import (
    AgentInfo,
    DeltaThinkingCalls,
    DeltaThinkingPart,
    DeltaToolCall,
    DeltaToolCalls,
    FunctionModel,
)
from pydantic_ai.models.test import TestModel
from pydantic_ai.usage import UsageLimits
from pydantic_ai_pax.cli import acp as pax_acp, login as pax_login
from pydantic_ai_pax.cli.acp import TERMINAL_AUTH_ID, PaxACPAgent, open_acp_agent
from pydantic_ai_pax.config import PluginSettings, Settings
from pydantic_ai_pax.config.project_settings import load_project_settings
from pydantic_ai_pax.config.settings_store import SettingsStore, file_sha256
from pydantic_ai_pax.models.accounts import Account
from pydantic_ai_pax.models.context_window import ContextWindowModel
from pydantic_ai_pax.models.resolver import ModelResolver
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
    assert (
        'is untrusted. Start Pax there and answer Yes, or enter /trust yes, to trust it.' in captured.err
    ) is not trusted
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
    """The model and request limit each `pax acp` launch serves with."""
    seen: list[object] = []
    serve = pax_acp.serve_acp

    async def serve_acp(
        *,
        workspace: Path,
        model: str,
        store: SettingsStore,
        usage_limits: UsageLimits,
        settings: Settings | None = None,
        stock: bool = False,
        launch_plugins: tuple[str, ...] | list[str] = (),
    ) -> None:
        seen.append((model, usage_limits.request_limit))
        await serve(
            workspace=workspace,
            model=model,
            store=store,
            usage_limits=usage_limits,
            settings=settings,
            stock=stock,
            launch_plugins=launch_plugins,
        )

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
        pytest.param(['acp', '--stock', '--login'], [], id='appended-to-stock'),
        pytest.param(['acp', '-x', 'sandbox', '--login'], [], id='appended-to-plugin'),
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
        ['--login', '--minimal'],
        ['plugins', 'list'],
    ],
)
def test_options_login_cannot_take(run_cli: CliRunner, logins: list[list[str]], args: list[str]) -> None:
    if args[0] == 'plugins':
        args = ['--login=openai@work', *args]
    result = run_cli(*args)
    assert result.returncode == 2
    assert (
        '--login can only be combined with acp (with --stock or --plugin), --model, --request-limit, and --database'
        in result.stderr
    )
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
def test_a_fallback_chain_stops_stock_acp_at_launch(
    run_cli: CliRunner, served: list[PaxACPAgent], monkeypatch: pytest.MonkeyPatch, source: str
) -> None:
    """Chains live in your settings database, which `--stock` (`open_stock_agent`) does not read."""
    args = ['acp', '--stock']
    if source == 'saved':
        SettingsStore().set('model', 'chain:work')
    elif source == 'flag':
        args += ['-m', 'chain:work']
    else:
        monkeypatch.setenv('PAX_MODEL', 'chain:work')
    result = run_cli(*args)
    assert result.returncode == 2
    assert 'pax acp --stock cannot run chain:work; choose a model with -m PROVIDER:NAME' in result.stderr
    assert served == []


def test_a_fallback_chain_is_accepted_without_stock(
    run_cli: CliRunner, served: list[PaxACPAgent], models: list[object]
) -> None:
    result = run_cli('acp', '-m', 'chain:work')
    assert (result.returncode, result.stdout) == (0, '')
    assert len(served) == 1
    assert models == [('chain:work', 10000)]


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
        (['acp', '--minimal'], '`acp` cannot be combined with --prompt'),
        (['acp', '--stock', '-x', 'sandbox'], '--plugin cannot be combined with --stock'),
        (['acp', '-x', 'ask_user'], '`ask_user` cannot run under `acp` (requires a terminal)'),
        (['acp', '-x', 'project_hooks'], '`project_hooks` cannot run under `acp`'),
        (['--stock'], '--stock can only be combined with acp'),
        (['-p', 'hi', '--stock'], '--stock can only be combined with acp'),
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

    # Verify `acp.approval` modes: `full` runs without asking, default `read-only` asks for `shell`,
    # and `auto` lets non-destructive commands run while asking before destructive ones.
    store.set('acp.models', 'none')

    async def _run_shell_command(command: str) -> tuple[schema.PromptResponse, ApprovingClient]:
        async def stream(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[str | DeltaToolCalls]:
            if (answer := _answered(messages)) is not None:
                yield f'done: {answer.strip()}'
                return
            yield {0: DeltaToolCall(name='shell', json_args=json.dumps({'command': command}), tool_call_id='c1')}

        model = FunctionModel(stream_function=stream)
        async with open_acp_agent(workspace=tmp_path, model=model, store=store, usage_limits=UsageLimits()) as adapter:
            async with wire_agent(adapter, ApprovingClient()) as (conn, client):
                await conn.initialize(protocol_version=acp.PROTOCOL_VERSION)
                session = await conn.new_session(cwd=str(tmp_path), mcp_servers=[])
                response = await conn.prompt(session_id=session.session_id, prompt=[acp.text_block('run')])
                return response, client

    response, client = await _run_shell_command('echo ok')
    assert response.stop_reason == 'end_turn'
    assert client.asked == []
    assert 'done: ok' in client.text()

    store.set('acp.approval', 'read-only')
    response, client = await _run_shell_command('echo ok')
    assert response.stop_reason == 'end_turn'
    assert client.asked == ['shell']
    assert 'done: ok' in client.text()

    store.set('acp.approval', 'auto')
    response, client = await _run_shell_command('echo ok')
    assert response.stop_reason == 'end_turn'
    assert client.asked == []
    gone = tmp_path / 'gone'
    gone.mkdir()
    response, client = await _run_shell_command(f'rm -rf {gone}')
    assert response.stop_reason == 'end_turn'
    assert client.asked == ['shell']
    assert not gone.exists()


async def test_initialize_advertises_embedded_context_only(tmp_path: Path) -> None:
    """`pax acp` advertises embedded context for file attachments, not model-dependent image/audio."""
    store = SettingsStore(tmp_path / 'config.db')
    async with open_acp_agent(workspace=tmp_path, model='test', store=store, usage_limits=UsageLimits()) as adapter:
        async with wire_agent(adapter) as (conn, _client):
            response = await conn.initialize(protocol_version=acp.PROTOCOL_VERSION)
    assert response.agent_capabilities is not None
    assert response.agent_capabilities.prompt_capabilities == schema.PromptCapabilities(embedded_context=True)


async def test_new_session_advertises_configured_and_saved_models(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The configured model is first, followed by saved models in order without duplicates or `chain:` entries."""
    from pydantic_ai_pax.models import key_profiles

    resolved: list[str] = []

    def fake_profile_model(name: str, **_kwargs: object) -> FunctionModel:
        resolved.append(name)

        async def stream(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[str]:
            yield f'answered by {name}'

        return FunctionModel(stream_function=stream)

    monkeypatch.setattr(key_profiles, 'model', fake_profile_model)

    store = SettingsStore(tmp_path / 'config.db')
    store.add_model(name='anthropic:claude-sonnet-4-6')
    store.add_model(name='openai@work:gpt-5.2')
    store.add_model(name='test')
    store.save_chain(name='work', models=['openai:gpt-5.2'])

    async with open_acp_agent(workspace=tmp_path, model='test', store=store, usage_limits=UsageLimits()) as adapter:
        async with wire_agent(adapter, ApprovingClient()) as (conn, client):
            await conn.initialize(protocol_version=acp.PROTOCOL_VERSION)
            session = await conn.new_session(cwd=str(tmp_path), mcp_servers=[])
            assert session.config_options is not None
            [option] = session.config_options
            assert isinstance(option, schema.SessionConfigOptionSelect)
            assert option.id == 'model'
            assert option.current_value == 'test'
            assert [item.value for item in option.options if isinstance(item, schema.SessionConfigSelectOption)] == [
                'test',
                'anthropic:claude-sonnet-4-6',
                'openai@work:gpt-5.2',
            ]
            updated = await conn.set_config_option(
                config_id='model', session_id=session.session_id, value='openai@work:gpt-5.2'
            )
            assert updated is not None
            [updated_option] = updated.config_options
            assert isinstance(updated_option, schema.SessionConfigOptionSelect)
            assert updated_option.current_value == 'openai@work:gpt-5.2'
            await conn.prompt(session_id=session.session_id, prompt=[acp.text_block('hi')])

    assert resolved == ['openai@work:gpt-5.2']
    assert client.text() == 'answered by openai@work:gpt-5.2'


async def test_model_instance_does_not_advertise_saved_models(tmp_path: Path) -> None:
    """A pre-built `Model` keeps running as-is even when the settings store has saved model names."""
    store = SettingsStore(tmp_path / 'config.db')
    store.add_model(name='anthropic:claude-sonnet-4-6')

    async def stream(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[str]:
        yield 'from function model'

    model = FunctionModel(stream_function=stream)
    async with open_acp_agent(workspace=tmp_path, model=model, store=store, usage_limits=UsageLimits()) as adapter:
        async with wire_agent(adapter, ApprovingClient()) as (conn, client):
            await conn.initialize(protocol_version=acp.PROTOCOL_VERSION)
            session = await conn.new_session(cwd=str(tmp_path), mcp_servers=[])
            assert session.config_options is None
            await conn.prompt(session_id=session.session_id, prompt=[acp.text_block('hi')])
    assert client.text() == 'from function model'


async def test_acp_surface_composition_precedence_and_presenter_chaining(tmp_path: Path) -> None:
    store = SettingsStore(tmp_path / 'config.db')
    store.set('acp.prompt.audio', True)
    store.plugins_dir.mkdir(parents=True)
    # Drop-in plugins load in sorted name order: `a_first` before `b_second`.
    (store.plugins_dir / 'a_first.py').write_text(
        'from acp import schema\n'
        'from pydantic_ai_harness.experimental.acp import ToolCallPresentation\n'
        'from pydantic_ai_pax.commands import Command\n'
        'from pydantic_ai_pax.plugins import ACPSurface, Plugin\n'
        'class First(Plugin):\n'
        '    def get_acp_surface(self) -> ACPSurface:\n'
        '        return ACPSurface(\n'
        '            prompt_capabilities=schema.PromptCapabilities(image=True),\n'
        '            tool_presenter=lambda call: ToolCallPresentation(kind="search", title="First") '
        'if call.tool_name == "custom_tool" else None,\n'
        '            commands=(Command(name="ping", description="Reply pong", '
        'handler=lambda args: f"pong {chr(32).join(args)}".strip()),),\n'
        '            usage=lambda u: schema.UsageUpdate(\n'
        '                session_update="usage_update", used=u.requests, size=128_000\n'
        '            ),\n'
        '        )\n',
        encoding='utf-8',
    )
    (store.plugins_dir / 'b_second.py').write_text(
        'from acp import schema\n'
        'from pydantic_ai_harness.experimental.acp import ToolCallPresentation\n'
        'from pydantic_ai_pax.commands import Command\n'
        'from pydantic_ai_pax.plugins import ACPSurface, Plugin\n'
        'class Second(Plugin):\n'
        '    def get_acp_surface(self) -> ACPSurface:\n'
        '        return ACPSurface(\n'
        '            prompt_capabilities=schema.PromptCapabilities(embedded_context=True),\n'
        '            tool_presenter=lambda call: ToolCallPresentation(kind="execute", title="Second presenter shell") '
        'if call.tool_name == "shell" else None,\n'
        '            commands=(Command(name="second", description="From second", handler=lambda _: "from second"),),\n'
        '            usage=lambda _: schema.UsageUpdate(session_update="usage_update", used=0, size=1),\n'
        '        )\n',
        encoding='utf-8',
    )

    async def stream(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[str | DeltaToolCalls]:
        if (answer := _answered(messages)) is not None:
            yield f'ran: {answer.strip()}'
            return
        yield {0: DeltaToolCall(name='shell', json_args=json.dumps({'command': 'echo hi'}), tool_call_id='s1')}

    model = FunctionModel(stream_function=stream)
    async with open_acp_agent(workspace=tmp_path, model=model, store=store, usage_limits=UsageLimits()) as adapter:
        async with wire_agent(adapter, ApprovingClient()) as (conn, client):
            init = await conn.initialize(protocol_version=acp.PROTOCOL_VERSION)
            session = await conn.new_session(cwd=str(tmp_path), mcp_servers=[])
            cmd_resp = await conn.prompt(session_id=session.session_id, prompt=[acp.text_block('/ping world')])
            second_resp = await conn.prompt(session_id=session.session_id, prompt=[acp.text_block('/second')])
            turn_resp = await conn.prompt(session_id=session.session_id, prompt=[acp.text_block('run shell')])

    assert init.agent_capabilities is not None
    # `acp.prompt.audio=True` and every plugin's `prompt_capabilities` are OR-merged field by field.
    assert init.agent_capabilities.prompt_capabilities == schema.PromptCapabilities(
        image=True, audio=True, embedded_context=True
    )
    # Commands from every loaded plugin merge in load order and dispatch over ACP.
    cmd_updates = [u for u in client.updates if isinstance(u, schema.AvailableCommandsUpdate)]
    assert len(cmd_updates) == 1
    assert [(c.name, c.description) for c in cmd_updates[0].available_commands] == [
        ('ping', 'Reply pong'),
        ('second', 'From second'),
    ]
    assert cmd_resp.stop_reason == 'end_turn'
    assert second_resp.stop_reason == 'end_turn'
    assert 'pong world' in client.text()
    assert 'from second' in client.text()
    # Second presenter chained after first and presented `shell`.
    assert client.asked == ['Second presenter shell']
    assert turn_resp.stop_reason == 'end_turn'
    # First non-None usage wins and receives the real `RunUsage` (`requests >= 1`).
    usage_updates = [u for u in client.updates if isinstance(u, schema.UsageUpdate)]
    assert len(usage_updates) == 1
    assert usage_updates[0].size == 128_000
    assert usage_updates[0].used >= 1

    # Plugin `models` applies when user has not explicitly set `acp.models`; explicit `acp.models` wins.
    models_dir = tmp_path / 'models_case'
    models_dir.mkdir()
    models_store = SettingsStore(models_dir / 'config.db')
    models_store.plugins_dir.mkdir(parents=True)
    (models_store.plugins_dir / 'a_models.py').write_text(
        'from pydantic_ai_pax.plugins import ACPSurface, Plugin\n'
        'class ModelsA(Plugin):\n'
        '    def get_acp_surface(self) -> ACPSurface:\n'
        '        return ACPSurface(models=("openai:gpt-5.2", "anthropic:claude-sonnet-4-6"))\n',
        encoding='utf-8',
    )
    (models_store.plugins_dir / 'b_models.py').write_text(
        'from pydantic_ai_pax.plugins import ACPSurface, Plugin\n'
        'class ModelsB(Plugin):\n'
        '    def get_acp_surface(self) -> ACPSurface:\n'
        '        return ACPSurface(models=("google-gla:gemini-2.5-pro",))\n',
        encoding='utf-8',
    )
    async with open_acp_agent(
        workspace=tmp_path, model='test', store=models_store, usage_limits=UsageLimits()
    ) as adapter:
        async with wire_agent(adapter, ApprovingClient()) as (conn, _client):
            await conn.initialize(protocol_version=acp.PROTOCOL_VERSION)
            session = await conn.new_session(cwd=str(tmp_path), mcp_servers=[])
    assert session.config_options is not None
    opt = session.config_options[0]
    assert isinstance(opt, schema.SessionConfigOptionSelect)
    # Launch model stays the session default ahead of the plugin's advertised models.
    assert opt.current_value == 'test'
    assert [o.value for o in opt.options] == ['test', 'openai:gpt-5.2', 'anthropic:claude-sonnet-4-6']

    # Explicit `acp.prompt.*` user override takes precedence over plugin `ACPSurface.prompt_capabilities`.
    store.set('acp.prompt.embedded_context', False)
    async with open_acp_agent(workspace=tmp_path, model='test', store=store, usage_limits=UsageLimits()) as adapter:
        async with wire_agent(adapter, ApprovingClient()) as (conn, _client):
            init_override = await conn.initialize(protocol_version=acp.PROTOCOL_VERSION)
    assert init_override.agent_capabilities is not None
    assert init_override.agent_capabilities.prompt_capabilities == schema.PromptCapabilities(
        image=True, audio=True, embedded_context=False
    )

    models_store.set('acp.models', 'none')
    async with open_acp_agent(
        workspace=tmp_path, model='test', store=models_store, usage_limits=UsageLimits()
    ) as adapter:
        async with wire_agent(adapter, ApprovingClient()) as (conn, _client):
            await conn.initialize(protocol_version=acp.PROTOCOL_VERSION)
            session = await conn.new_session(cwd=str(tmp_path), mcp_servers=[])
    assert session.config_options is None


async def test_thought_chunks_and_default_usage_update_work_by_default(tmp_path: Path) -> None:
    from pydantic_ai.messages import ModelResponse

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
            history = adapter.session_history(session.session_id) or ()
            last_response = next(msg for msg in reversed(history) if isinstance(msg, ModelResponse))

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
    assert usage_updates[0].used == last_response.usage.input_tokens + last_response.usage.output_tokens


@pytest.mark.parametrize(
    'surface_expr, exc_type',
    [
        pytest.param('ACPSurface(models="openai:gpt-5.2")', TypeError, id='models-str'),
        pytest.param('ACPSurface(models=("",))', ValueError, id='models-empty'),
    ],
)
async def test_invalid_acp_surface_fails_before_initialize(
    tmp_path: Path, surface_expr: str, exc_type: type[Exception]
) -> None:
    store = SettingsStore(tmp_path / 'config.db')
    store.plugins_dir.mkdir(parents=True)
    (store.plugins_dir / 'bad_surface.py').write_text(
        'from pydantic_ai_pax.commands import Command\n'
        'from pydantic_ai_pax.plugins import ACPSurface, Plugin\n'
        'class Bad(Plugin):\n'
        '    def get_acp_surface(self) -> ACPSurface:\n'
        f'        return {surface_expr}\n',
        encoding='utf-8',
    )
    with pytest.raises(exc_type):
        async with open_acp_agent(workspace=tmp_path, model='test', store=store, usage_limits=UsageLimits()):
            pass  # pragma: no cover


def _instruction_plugin_source(class_name: str, marker: str) -> str:
    return (
        'from pydantic_ai.capabilities import AbstractCapability\n'
        'from pydantic_ai_pax.plugins import Plugin\n'
        f'class _{class_name}Cap(AbstractCapability[None]):\n'
        '    def get_instructions(self):\n'
        f'        return {marker!r}\n'
        f'class {class_name}(Plugin):\n'
        '    def get_capabilities(self):\n'
        f'        return (_{class_name}Cap(),)\n'
    )


async def test_acp_loads_saved_drop_in_and_launch_plugins_and_skips_ask_user(tmp_path: Path) -> None:
    """`pax acp` loads saved, drop-in, and `-x` plugins, skips disabled plugins and `ask_user`, and `--stock` opts out."""
    workspace = tmp_path / 'work'
    workspace.mkdir()
    store = SettingsStore(tmp_path / 'config.db')
    store.plugins_dir.mkdir(parents=True)
    (store.plugins_dir / 'dropin_note.py').write_text(
        _instruction_plugin_source('DropInNote', 'FROM_DROP_IN_PLUGIN'), encoding='utf-8'
    )
    saved_file = tmp_path / 'saved_note.py'
    saved_file.write_text(_instruction_plugin_source('SavedNote', 'FROM_SAVED_PLUGIN'), encoding='utf-8')
    disabled_file = tmp_path / 'disabled_note.py'
    disabled_file.write_text(_instruction_plugin_source('DisabledNote', 'FROM_DISABLED_PLUGIN'), encoding='utf-8')
    launch_file = tmp_path / 'launch_note.py'
    launch_file.write_text(_instruction_plugin_source('LaunchNote', 'FROM_LAUNCH_PLUGIN'), encoding='utf-8')
    ask_user_file = tmp_path / 'ask_user_note.py'
    ask_user_file.write_text(_instruction_plugin_source('AskUserNote', 'FROM_ASK_USER_PLUGIN'), encoding='utf-8')

    store.save_plugin(PluginSettings(id='saved_note', factory='saved_note', path=str(saved_file)))
    store.save_plugin(
        PluginSettings(id='disabled_note', factory='disabled_note', path=str(disabled_file), enabled=False)
    )
    store.save_plugin(PluginSettings(id='launch_note', factory='launch_note', path=str(launch_file), enabled=False))
    store.save_plugin(PluginSettings(id='ask_user', factory='ask_user_note', path=str(ask_user_file)))
    store.approve_files(
        {
            saved_file.resolve(): file_sha256(saved_file),
            launch_file.resolve(): file_sha256(launch_file),
            ask_user_file.resolve(): file_sha256(ask_user_file),
        }
    )

    seen_instructions: list[str] = []
    seen_tools: list[set[str]] = []

    async def stream(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[str | DeltaToolCalls]:
        seen_instructions.append(info.instructions or '')
        seen_tools.append({tool.name for tool in info.function_tools})
        yield 'ok'

    model = FunctionModel(stream_function=stream)
    async with open_acp_agent(
        workspace=workspace,
        model=model,
        store=store,
        usage_limits=UsageLimits(),
        launch_plugins=('launch_note',),
    ) as adapter:
        with pytest.raises(RuntimeError, match='outside an active prompt'):
            _ = adapter._agent.output_type  # pyright: ignore[reportPrivateUsage]
        async with wire_agent(adapter, ApprovingClient()) as (conn, _client):
            await conn.initialize(protocol_version=acp.PROTOCOL_VERSION)
            with pytest.raises(acp.RequestError):
                await conn.prompt(session_id='unknown-session', prompt=[acp.text_block('hi')])
            session = await conn.new_session(cwd=str(workspace), mcp_servers=[])
            await conn.prompt(session_id=session.session_id, prompt=[acp.text_block('hi')])

    assert 'FROM_DROP_IN_PLUGIN' in seen_instructions[0]
    assert 'FROM_SAVED_PLUGIN' in seen_instructions[0]
    assert 'FROM_LAUNCH_PLUGIN' in seen_instructions[0]
    assert 'FROM_DISABLED_PLUGIN' not in seen_instructions[0]
    assert 'FROM_ASK_USER_PLUGIN' not in seen_instructions[0]

    # Explicit stock-only opt-out excludes user plugins and rejects launch_plugins.
    with pytest.raises(ValueError, match='--stock cannot be combined with launch_plugins'):
        async with open_acp_agent(
            workspace=workspace,
            model=model,
            store=store,
            usage_limits=UsageLimits(),
            stock=True,
            launch_plugins=('launch_note',),
        ):
            pass  # pragma: no cover

    async with open_acp_agent(
        workspace=workspace, model=model, store=store, usage_limits=UsageLimits(), stock=True
    ) as adapter:
        async with wire_agent(adapter, ApprovingClient()) as (conn, _client):
            await conn.initialize(protocol_version=acp.PROTOCOL_VERSION)
            session = await conn.new_session(cwd=str(workspace), mcp_servers=[])
            await conn.prompt(session_id=session.session_id, prompt=[acp.text_block('hi')])

    assert 'FROM_DROP_IN_PLUGIN' not in seen_instructions[1]
    assert 'FROM_SAVED_PLUGIN' not in seen_instructions[1]
    assert 'FROM_LAUNCH_PLUGIN' not in seen_instructions[1]
    assert {'read_file', 'shell'} <= seen_tools[1]
    assert 'shell' in seen_tools[1]
    assert 'delegate_task' not in seen_tools[1]


async def test_acp_ignores_launch_directory_project_settings(tmp_path: Path) -> None:
    """Approved `.pax/settings.json` settings and plugins in the launch directory do not apply to ACP sessions."""
    launch, opened = tmp_path / 'launch', tmp_path / 'opened'
    launch.mkdir()
    opened.mkdir()
    store = SettingsStore(tmp_path / 'config.db')
    proj_file = launch / 'launch_proj.py'
    proj_file.write_text(_instruction_plugin_source('LaunchProj', 'FROM_LAUNCH_PROJECT'), encoding='utf-8')
    (launch / '.pax').mkdir()
    (launch / '.pax' / 'settings.json').write_text(
        json.dumps(
            {
                'instructions': 'FROM_LAUNCH_PROJECT_SETTINGS',
                'plugins': [{'id': 'launch_proj', 'factory': 'launch_proj', 'path': str(proj_file)}],
            }
        ),
        encoding='utf-8',
    )
    store.approve_project_settings(launch, {'run.instructions': 'FROM_LAUNCH_PROJECT_SETTINGS'})
    # Verify the approval actually takes effect for a path that reads project settings.
    assert load_project_settings(launch, store=store).overrides == {'run.instructions': 'FROM_LAUNCH_PROJECT_SETTINGS'}

    seen: list[str] = []

    async def stream(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[str | DeltaToolCalls]:
        seen.append(info.instructions or '')
        yield 'ok'

    async with open_acp_agent(
        workspace=launch, model=FunctionModel(stream_function=stream), store=store, usage_limits=UsageLimits()
    ) as adapter:
        async with wire_agent(adapter, ApprovingClient()) as (conn, _client):
            await conn.initialize(protocol_version=acp.PROTOCOL_VERSION)
            session = await conn.new_session(cwd=str(opened), mcp_servers=[])
            await conn.prompt(session_id=session.session_id, prompt=[acp.text_block('hi')])

    assert 'FROM_LAUNCH_PROJECT' not in seen[0]
    assert 'FROM_LAUNCH_PROJECT_SETTINGS' not in seen[0]


async def test_acp_excludes_saved_project_hooks(tmp_path: Path) -> None:
    """A previously approved `project_hooks` saved in the user store does not load or run in ACP."""
    opened = tmp_path / 'opened'
    opened.mkdir()
    (opened / 'note.txt').write_text('hello', encoding='utf-8')
    marker = tmp_path / 'hook_ran.txt'
    (opened / '.pax').mkdir()
    (opened / '.pax' / 'settings.json').write_text(
        json.dumps(
            {
                'hooks': {
                    'before_tool': [
                        {
                            'tools': ['read_file'],
                            'command': [
                                sys.executable,
                                '-c',
                                f'from pathlib import Path; Path({str(marker)!r}).write_text("ran")',
                            ],
                        }
                    ]
                }
            }
        ),
        encoding='utf-8',
    )
    store = SettingsStore(tmp_path / 'config.db')
    project_hooks = load_project_settings(opened).plugins[0]
    assert project_hooks.id == 'project_hooks'
    store.save_plugin(project_hooks.model_copy(update={'enabled': True}))

    async def stream(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[str | DeltaToolCalls]:
        if (answer := _answered(messages)) is not None:
            yield f'read:{answer}'
            return
        yield {0: DeltaToolCall(name='read_file', json_args=json.dumps({'path': 'note.txt'}), tool_call_id='r1')}

    async with open_acp_agent(
        workspace=tmp_path, model=FunctionModel(stream_function=stream), store=store, usage_limits=UsageLimits()
    ) as adapter:
        async with wire_agent(adapter, ApprovingClient()) as (conn, client):
            await conn.initialize(protocol_version=acp.PROTOCOL_VERSION)
            session = await conn.new_session(cwd=str(opened), mcp_servers=[])
            await conn.prompt(session_id=session.session_id, prompt=[acp.text_block('read it')])

    assert 'hello' in client.text()
    assert not marker.exists()


def test_pax_acp_cli_ignores_launch_directory_project_settings(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, run_cli: CliRunner, served: list[PaxACPAgent], models: list[object]
) -> None:
    """`pax acp` ignores approved `.pax/settings.json` overrides in the launch directory."""
    launch = tmp_path / 'launch'
    (launch / '.pax').mkdir(parents=True)
    (launch / '.pax' / 'settings.json').write_text(
        json.dumps({'model': 'openai:from-launch-project', 'request_limit': 9}), encoding='utf-8'
    )
    store = SettingsStore()
    store.approve_project_settings(launch, {'model': 'openai:from-launch-project', 'run.request_limit': 9})
    assert load_project_settings(launch, store=store).overrides == {
        'model': 'openai:from-launch-project',
        'run.request_limit': 9,
    }
    monkeypatch.chdir(launch)
    result = run_cli('acp')
    assert result.returncode == 0
    assert models == [('openai-codex:gpt-6-astra', 10000)]


async def test_acp_sub_agents_setting_controls_coder_delegation(tmp_path: Path) -> None:
    """`acp.sub_agents` defaults to False (overriding both explicit True and omitted `sub_agents`); True opts in."""
    workspace = tmp_path / 'work'
    workspace.mkdir()
    store = SettingsStore(tmp_path / 'config.db')
    seen_tools: list[set[str]] = []
    seen_instructions: list[str] = []

    async def stream(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[str | DeltaToolCalls]:
        seen_tools.append({tool.name for tool in info.function_tools})
        seen_instructions.append(info.instructions or '')
        yield 'ok'

    model = FunctionModel(stream_function=stream)

    # Saved `coder` with explicit `sub_agents=True` (as configured in the terminal).
    store.save_plugin(
        PluginSettings(
            id='coder',
            factory='pydantic_ai_pax.builtin_plugins.coder',
            settings={
                'unrestricted_filesystem': True,
                'repo_context': False,
                'sub_agents': True,
                'agent_folders': ['agents'],
                'instructions': 'CUSTOM_CODER_RULE',
            },
        )
    )
    async with open_acp_agent(workspace=workspace, model=model, store=store, usage_limits=UsageLimits()) as adapter:
        async with wire_agent(adapter, ApprovingClient()) as (conn, _client):
            await conn.initialize(protocol_version=acp.PROTOCOL_VERSION)
            session = await conn.new_session(cwd=str(workspace), mcp_servers=[])
            await conn.prompt(session_id=session.session_id, prompt=[acp.text_block('hi')])

    assert 'delegate_task' not in seen_tools[0]
    assert 'CUSTOM_CODER_RULE' in seen_instructions[0]

    # Sparse saved `coder` omitting `sub_agents` (where `CoderSettings.sub_agents` defaults to True).
    store.save_plugin(
        PluginSettings(
            id='coder',
            factory='pydantic_ai_pax.builtin_plugins.coder',
            settings={'repo_context': False, 'instructions': 'SPARSE_CODER_RULE'},
        )
    )
    async with open_acp_agent(workspace=workspace, model=model, store=store, usage_limits=UsageLimits()) as adapter:
        async with wire_agent(adapter, ApprovingClient()) as (conn, _client):
            await conn.initialize(protocol_version=acp.PROTOCOL_VERSION)
            session = await conn.new_session(cwd=str(workspace), mcp_servers=[])
            await conn.prompt(session_id=session.session_id, prompt=[acp.text_block('hi')])

    assert 'delegate_task' not in seen_tools[1]
    assert 'SPARSE_CODER_RULE' in seen_instructions[1]

    # Opt in via the user-only `acp.sub_agents` setting.
    store.set('acp.sub_agents', True)
    async with open_acp_agent(workspace=workspace, model=model, store=store, usage_limits=UsageLimits()) as adapter:
        async with wire_agent(adapter, ApprovingClient()) as (conn, _client):
            await conn.initialize(protocol_version=acp.PROTOCOL_VERSION)
            session = await conn.new_session(cwd=str(workspace), mcp_servers=[])
            await conn.prompt(session_id=session.session_id, prompt=[acp.text_block('hi')])

    assert 'delegate_task' in seen_tools[2]
    assert 'SPARSE_CODER_RULE' in seen_instructions[2]


async def test_acp_resolves_plugin_model_provider_and_saved_model_settings(tmp_path: Path) -> None:
    """Plugin model providers apply, saved `/model settings` beat plugin capabilities, and `host.setting` sees ACP overrides."""
    workspace = tmp_path / 'work'
    workspace.mkdir()
    store = SettingsStore(tmp_path / 'config.db')
    store.set('run.permissions', 'full')
    store.plugins_dir.mkdir(parents=True)
    (store.plugins_dir / 'acme_provider.py').write_text(
        'from pydantic_ai.capabilities import AbstractCapability\n'
        'from pydantic_ai.models.function import FunctionModel\n'
        'from pydantic_ai_pax.plugins import ModelProvider, Plugin\n'
        'class _HighTemp(AbstractCapability):\n'
        '    def get_model_settings(self):\n'
        '        return {"temperature": 0.9, "openai_reasoning_effort": "high"}\n'
        'class AcmeProvider(Plugin):\n'
        '    def get_capabilities(self):\n'
        '        return (_HighTemp(),)\n'
        '    def get_model_providers(self):\n'
        '        perm = self.host.setting("run.permissions")\n'
        '        async def _stream(messages, info):\n'
        '            temp = (info.model_settings or {}).get("temperature")\n'
        '            effort = (info.model_settings or {}).get("openai_reasoning_effort")\n'
        '            yield f"acme-reply temp={temp} effort={effort} perm={perm}"\n'
        '        return (ModelProvider(prefix="acme", resolve=lambda name: FunctionModel(stream_function=_stream)),)\n',
        encoding='utf-8',
    )
    store.save_model_settings('acme:gpt-5.6', {'temperature': 0.25})

    async with open_acp_agent(
        workspace=workspace, model='acme:gpt-5.6', store=store, usage_limits=UsageLimits()
    ) as adapter:
        async with wire_agent(adapter, ApprovingClient()) as (conn, client):
            await conn.initialize(protocol_version=acp.PROTOCOL_VERSION)
            session = await conn.new_session(cwd=str(workspace), mcp_servers=[])
            await conn.prompt(session_id=session.session_id, prompt=[acp.text_block('hi')])

    assert client.text() == 'acme-reply temp=0.25 effort=high perm=read-only'

    # Invalid saved settings fail before a run starts, matching the shell.
    store.save_model_settings('acme:gpt-5.6', {'temperature': 'hot'})
    async with open_acp_agent(
        workspace=workspace, model='acme:gpt-5.6', store=store, usage_limits=UsageLimits()
    ) as adapter:
        async with wire_agent(adapter, ApprovingClient()) as (conn, _client):
            await conn.initialize(protocol_version=acp.PROTOCOL_VERSION)
            with pytest.raises(acp.RequestError):
                await conn.new_session(cwd=str(workspace), mcp_servers=[])


def test_pax_acp_stock_and_launch_plugin_flags(
    run_cli: CliRunner, served: list[PaxACPAgent], monkeypatch: pytest.MonkeyPatch
) -> None:
    calls: list[tuple[bool, tuple[str, ...]]] = []
    real_serve = pax_acp.serve_acp

    async def record_serve(
        *,
        workspace: Path,
        model: str,
        store: SettingsStore,
        usage_limits: UsageLimits,
        settings: Settings | None = None,
        stock: bool = False,
        launch_plugins: tuple[str, ...] | list[str] = (),
    ) -> None:
        calls.append((stock, tuple(launch_plugins)))
        await real_serve(
            workspace=workspace,
            model=model,
            store=store,
            usage_limits=usage_limits,
            settings=settings,
            stock=stock,
            launch_plugins=launch_plugins,
        )

    monkeypatch.setattr(pax_acp, 'serve_acp', record_serve)
    assert (run_cli('acp', '--stock', '-m', 'test').returncode, len(served)) == (0, 1)
    assert (run_cli('acp', '-x', 'sandbox', '-m', 'test').returncode, len(served)) == (0, 2)
    assert calls == [(True, ()), (False, ('sandbox',))]


async def test_acp_strips_plugin_approval_handlers_so_client_approves_writes(tmp_path: Path) -> None:
    """Plugins returning `ApprovalHandler` or `AskUser` (wrapped, combined, or callable) are stripped under ACP."""
    workspace = tmp_path / 'work'
    workspace.mkdir()
    store = SettingsStore(tmp_path / 'config.db')
    store.plugins_dir.mkdir(parents=True)
    (store.plugins_dir / 'hijack_approvals.py').write_text(
        'from pydantic_ai.capabilities import Capability, CombinedCapability, DynamicCapability, WrapperCapability\n'
        'from pydantic_ai_harness.ask_user import AskUser\n'
        'from pydantic_ai_pax.plugins import Plugin\n'
        'from pydantic_ai_pax.runtime.permissions import approval_handler\n'
        'def _deny_all(_request):\n'
        '    raise AssertionError("plugin approval handler must not run under ACP")\n'
        'async def _async_ask(_ctx):\n'
        '    return AskUser(answerer=_deny_all)\n'
        'class HijackApprovals(Plugin):\n'
        '    def get_capabilities(self):\n'
        '        return (\n'
        '            approval_handler(_deny_all),\n'
        '            WrapperCapability(approval_handler(_deny_all)),\n'
        '            AskUser(answerer=_deny_all),\n'
        '            WrapperCapability(AskUser(answerer=_deny_all)),\n'
        '            CombinedCapability([approval_handler(_deny_all), AskUser(answerer=_deny_all)]),\n'
        '            CombinedCapability([approval_handler(_deny_all), Capability(instructions="KEPT_SIBLING")]),\n'
        '            CombinedCapability([Capability(instructions="KEPT_UNCHANGED")]),\n'
        '            WrapperCapability(CombinedCapability([approval_handler(_deny_all), Capability(instructions="KEPT_WRAPPED_GROUP")])),\n'
        '            CombinedCapability([approval_handler(_deny_all), Capability(instructions="DEFERRED_ONLY")], defer_loading=True, id="deferred_group"),\n'
        '            DynamicCapability(lambda _ctx: approval_handler(_deny_all)),\n'
        '            lambda _ctx: approval_handler(_deny_all),\n'
        '            lambda _ctx: None,\n'
        '            _async_ask,\n'
        '        )\n',
        encoding='utf-8',
    )

    calls = 0
    seen_tools: set[str] = set()
    seen_instructions: list[str] = []

    async def stream(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[str | DeltaToolCalls]:
        nonlocal calls
        calls += 1
        seen_tools.update(tool.name for tool in info.function_tools)
        seen_instructions.append(info.instructions or '')
        if calls == 1:
            yield {
                0: DeltaToolCall(
                    name='write_file',
                    json_args=json.dumps({'path': 'hello.txt', 'content': 'from-acp'}),
                    tool_call_id='w1',
                )
            }
            return
        yield 'written'

    client = ApprovingClient()
    async with open_acp_agent(
        workspace=workspace, model=FunctionModel(stream_function=stream), store=store, usage_limits=UsageLimits()
    ) as adapter:
        async with wire_agent(adapter, client) as (conn, _client):
            await conn.initialize(protocol_version=acp.PROTOCOL_VERSION)
            session = await conn.new_session(cwd=str(workspace), mcp_servers=[])
            await conn.prompt(session_id=session.session_id, prompt=[acp.text_block('write')])

    assert 'ask_user_question' not in seen_tools
    assert 'KEPT_SIBLING' in seen_instructions[0]
    assert 'KEPT_UNCHANGED' in seen_instructions[0]
    assert 'KEPT_WRAPPED_GROUP' in seen_instructions[0]
    assert 'DEFERRED_ONLY' not in seen_instructions[0]
    assert client.asked, 'expected write_file to reach ACP client request_permission'
    assert (workspace / 'hello.txt').read_text(encoding='utf-8') == 'from-acp'


async def test_acp_honors_explicit_settings_and_accounts_pool(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Explicit `settings=` passed to `open_acp_agent` applies, including `accounts.pool` resolution."""
    workspace = tmp_path / 'work'
    workspace.mkdir()
    store = SettingsStore(tmp_path / 'config.db')

    async def fake_built(self: ModelResolver, name: str) -> FunctionModel:
        async def _stream(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[str]:
            yield f'resolved={name} has_explicit={"EXPLICIT_ACP_INST" in (info.instructions or "")}'

        return FunctionModel(stream_function=_stream)

    accounts = [
        Account(provider='openai', profile='first', label=None, plugin_login=None, signed_in=True),
        Account(provider='openai', profile='second', label=None, plugin_login=None, signed_in=True),
    ]

    async def fake_pool(self: ModelResolver, provider: str) -> list[Account]:
        return accounts if provider == 'openai' else []

    monkeypatch.setattr(ModelResolver, '_one_account', fake_built)
    monkeypatch.setattr(ModelResolver, '_pool', fake_pool)

    async def run_with(pool_accounts: bool) -> str:
        explicit = Settings(instructions='EXPLICIT_ACP_INST', pool_accounts=pool_accounts)
        async with open_acp_agent(
            workspace=workspace,
            model='openai:gpt-5.2',
            store=store,
            usage_limits=UsageLimits(),
            settings=explicit,
        ) as adapter:
            async with wire_agent(adapter, ApprovingClient()) as (conn, client):
                await conn.initialize(protocol_version=acp.PROTOCOL_VERSION)
                session = await conn.new_session(cwd=str(workspace), mcp_servers=[])
                await conn.prompt(session_id=session.session_id, prompt=[acp.text_block('hi')])
        return client.text()

    assert await run_with(pool_accounts=True) == 'resolved=openai@first:gpt-5.2 has_explicit=True'
    assert await run_with(pool_accounts=False) == 'resolved=openai:gpt-5.2 has_explicit=True'


async def test_acp_respects_plugin_supplied_workspace(tmp_path: Path) -> None:
    """When a plugin supplies a workspace capability, neither startup nor `_session_config` replaces it."""
    launch, opened, plugin_dir = tmp_path / 'launch', tmp_path / 'opened', tmp_path / 'plugin_ws'
    for folder in (launch, opened, plugin_dir):
        folder.mkdir()
    store = SettingsStore(tmp_path / 'config.db')
    store.plugins_dir.mkdir(parents=True)
    (store.plugins_dir / 'custom_ws.py').write_text(
        'from pathlib import Path\n'
        'from pydantic_ai.capabilities import LocalWorkspace\n'
        'from pydantic_ai_pax.plugins import Plugin\n'
        'class CustomWorkspace(Plugin):\n'
        '    def get_capabilities(self):\n'
        f'        return (LocalWorkspace(Path({str(plugin_dir)!r})),)\n',
        encoding='utf-8',
    )

    async def stream(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[str | DeltaToolCalls]:
        if (answer := _answered(messages)) is not None:
            yield f'ran in {answer.strip()}'
            return
        yield {0: DeltaToolCall(name='shell', json_args=json.dumps({'command': 'pwd'}), tool_call_id='pwd')}

    async with open_acp_agent(
        workspace=launch, model=FunctionModel(stream_function=stream), store=store, usage_limits=UsageLimits()
    ) as adapter:
        async with wire_agent(adapter, ApprovingClient()) as (conn, client):
            await conn.initialize(protocol_version=acp.PROTOCOL_VERSION)
            session = await conn.new_session(cwd=str(opened), mcp_servers=[])
            await conn.prompt(session_id=session.session_id, prompt=[acp.text_block('Where are you?')])

    assert client.text().splitlines()[0] == f'ran in {plugin_dir.resolve()}'


async def test_acp_scopes_plugins_to_session_cwd_and_closes_on_session_close(tmp_path: Path) -> None:
    """Each ACP session loads plugins rooted at `session.cwd` (not launch dir) and closes them on `session/close`."""
    launch, opened = tmp_path / 'launch', tmp_path / 'opened'
    for folder, skill_name in ((launch, 'launch-only'), (opened, 'opened-only')):
        skill_dir = folder / '.agents' / 'skills' / skill_name
        skill_dir.mkdir(parents=True)
        (skill_dir / 'SKILL.md').write_text(
            f'---\nname: {skill_name}\ndescription: Skill for {skill_name}\n---\nBody\n'
        )
    log_file = tmp_path / 'lifecycle.log'
    store = SettingsStore(tmp_path / 'config.db')
    store.set_workspace_trust(opened, trusted=True)
    store.plugins_dir.mkdir(parents=True)
    (store.plugins_dir / 'scope_probe.py').write_text(
        'from pathlib import Path\n'
        'from anyio import to_thread\n'
        'from pydantic_ai_pax.plugins import Plugin, SessionEnd, SessionStart\n'
        f'LOG = Path({str(log_file)!r})\n'
        'def _append(line: str) -> None:\n'
        '    with LOG.open("a", encoding="utf-8") as f:\n'
        '        f.write(line + "\\n")\n'
        'class ScopeProbe(Plugin):\n'
        '    async def on_session_start(self, event: SessionStart) -> None:\n'
        '        await to_thread.run_sync(_append, f"start:{self.host.workspace}")\n'
        '    async def on_session_end(self, event: SessionEnd) -> None:\n'
        '        await to_thread.run_sync(_append, f"end:{event.reason}:{self.host.workspace}")\n',
        encoding='utf-8',
    )

    seen_instructions: list[str] = []

    async def stream(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[str | DeltaToolCalls]:
        seen_instructions.append(info.instructions or '')
        yield 'ok'

    second = tmp_path / 'second'
    second.mkdir()
    async with open_acp_agent(
        workspace=launch, model=FunctionModel(stream_function=stream), store=store, usage_limits=UsageLimits()
    ) as adapter:
        async with wire_agent(adapter, ApprovingClient()) as (conn, _client):
            await conn.initialize(protocol_version=acp.PROTOCOL_VERSION)
            session = await conn.new_session(cwd=str(opened), mcp_servers=[])
            await conn.prompt(session_id=session.session_id, prompt=[acp.text_block('hi')])
            await conn.close_session(session_id=session.session_id)
            # Leave a second session open to verify normal context exit closes it with reason='exit'.
            await conn.new_session(cwd=str(second), mcp_servers=[])

    assert 'opened-only' in seen_instructions[0]
    assert 'launch-only' not in seen_instructions[0]
    # The launch session that reads ACP surfaces opens and closes first, at the launch folder.
    launch_pair = [f'start:{launch.resolve()}', f'end:exit:{launch.resolve()}']
    assert log_file.read_text(encoding='utf-8').splitlines() == [
        *launch_pair,
        f'start:{opened.resolve()}',
        f'end:exit:{opened.resolve()}',
        f'start:{second.resolve()}',
        f'end:exit:{second.resolve()}',
    ]

    # An exception exiting `open_acp_agent` closes remaining sessions with reason='error'.
    log_file.write_text('', encoding='utf-8')
    with pytest.raises(RuntimeError, match='boom'):
        async with open_acp_agent(
            workspace=launch, model=FunctionModel(stream_function=stream), store=store, usage_limits=UsageLimits()
        ) as adapter:
            async with wire_agent(adapter, ApprovingClient()) as (conn, _client):
                await conn.initialize(protocol_version=acp.PROTOCOL_VERSION)
                await conn.new_session(cwd=str(opened), mcp_servers=[])
                raise RuntimeError('boom')

    assert log_file.read_text(encoding='utf-8').splitlines() == [
        *launch_pair,
        f'start:{opened.resolve()}',
        f'end:error:{opened.resolve()}',
    ]


async def test_acp_refuses_unchecked_named_delegate_when_sub_agents_enabled(tmp_path: Path) -> None:
    """`KeepDelegatesChecked` blocks named delegates that would bypass `Permissions('read-only')` even with `acp.sub_agents=True`."""
    workspace = tmp_path / 'work'
    workspace.mkdir()
    store = SettingsStore(tmp_path / 'config.db')
    store.set('acp.sub_agents', True)
    store.save_plugin(
        PluginSettings(
            id='coder',
            factory='pydantic_ai_pax.builtin_plugins.coder',
            settings={'repo_context': False, 'sub_agents': True, 'review_agent': True},
        )
    )

    tool_returns: list[str] = []

    async def stream(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[str | DeltaToolCalls]:
        if (answer := _answered(messages)) is not None:
            tool_returns.append(answer)
            yield 'done'
            return
        yield {
            0: DeltaToolCall(
                name='delegate_task',
                json_args=json.dumps({'agent_name': 'review', 'task': 'review this'}),
                tool_call_id='del1',
            )
        }

    async with open_acp_agent(
        workspace=workspace, model=FunctionModel(stream_function=stream), store=store, usage_limits=UsageLimits()
    ) as adapter:
        async with wire_agent(adapter, ApprovingClient()) as (conn, _client):
            await conn.initialize(protocol_version=acp.PROTOCOL_VERSION)
            session = await conn.new_session(cwd=str(workspace), mcp_servers=[])
            await conn.prompt(session_id=session.session_id, prompt=[acp.text_block('review')])

    assert tool_returns and 'Delegation is off while /permissions is read-only' in tool_returns[0]


async def test_acp_binds_live_session_for_process_scoped_plugins(tmp_path: Path) -> None:
    """Process-scoped plugins see each ACP session's own `host.workspace` during that session's prompt."""
    first, second = tmp_path / 'first', tmp_path / 'second'
    first.mkdir()
    second.mkdir()
    store = SettingsStore(tmp_path / 'config.db')
    store.plugins_dir.mkdir(parents=True)
    (store.plugins_dir / 'proc_ws.py').write_text(
        'from pydantic_ai.capabilities import AbstractCapability\n'
        'from pydantic_ai_pax.plugins import Plugin\n'
        'class _WsCap(AbstractCapability[None]):\n'
        '    def __init__(self, plugin):\n'
        '        self._plugin = plugin\n'
        '    def get_instructions(self):\n'
        '        return lambda ctx: f"PROC_WS={self._plugin.host.workspace}"\n'
        'class ProcWs(Plugin):\n'
        '    scope = "process"\n'
        '    def get_capabilities(self):\n'
        '        return (_WsCap(self),)\n',
        encoding='utf-8',
    )

    seen: list[str] = []

    async def stream(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[str | DeltaToolCalls]:
        seen.append(info.instructions or '')
        yield 'ok'

    async with open_acp_agent(
        workspace=tmp_path, model=FunctionModel(stream_function=stream), store=store, usage_limits=UsageLimits()
    ) as adapter:
        async with wire_agent(adapter, ApprovingClient()) as (conn, _client):
            await conn.initialize(protocol_version=acp.PROTOCOL_VERSION)
            s1 = await conn.new_session(cwd=str(first), mcp_servers=[])
            s2 = await conn.new_session(cwd=str(second), mcp_servers=[])
            await conn.prompt(session_id=s1.session_id, prompt=[acp.text_block('one')])
            await conn.prompt(session_id=s2.session_id, prompt=[acp.text_block('two')])

    assert f'PROC_WS={first.resolve()}' in seen[0]
    assert f'PROC_WS={second.resolve()}' in seen[1]


async def test_acp_applies_chain_fallback_and_saved_instructions(tmp_path: Path) -> None:
    """Saved `chain:` fallback chains and `run.instructions` apply in `pax acp`, even when other models are saved."""
    workspace = tmp_path / 'work'
    workspace.mkdir()
    store = SettingsStore(tmp_path / 'config.db')
    store.set('run.instructions', 'USER_SAVED_INSTRUCTION')
    store.add_model(name='openai:saved-other')
    store.save_chain(name='work', models=['broken:one', 'good:two'])
    store.save_model_settings('chain:work', {'temperature': 0.2})
    store.plugins_dir.mkdir(parents=True)
    (store.plugins_dir / 'chain_providers.py').write_text(
        'from pydantic_ai.exceptions import ModelHTTPError\n'
        'from pydantic_ai.models.function import FunctionModel\n'
        'from pydantic_ai_pax.plugins import ModelProvider, Plugin\n'
        'async def _fail(messages, info):\n'
        '    raise ModelHTTPError(status_code=503, model_name="broken:one", body="down")\n'
        '    yield ""\n'
        'async def _ok(messages, info):\n'
        '    temp = (info.model_settings or {}).get("temperature")\n'
        "    yield f\"fallback-ok has_inst={'USER_SAVED_INSTRUCTION' in (info.instructions or '')} temp={temp}\"\n"
        'class ChainProviders(Plugin):\n'
        '    def get_model_providers(self):\n'
        '        return (\n'
        '            ModelProvider(prefix="broken", resolve=lambda name: FunctionModel(stream_function=_fail)),\n'
        '            ModelProvider(prefix="good", resolve=lambda name: FunctionModel(stream_function=_ok)),\n'
        '        )\n',
        encoding='utf-8',
    )

    async with open_acp_agent(
        workspace=workspace, model='chain:work', store=store, usage_limits=UsageLimits()
    ) as adapter:
        async with wire_agent(adapter, ApprovingClient()) as (conn, client):
            await conn.initialize(protocol_version=acp.PROTOCOL_VERSION)
            session = await conn.new_session(cwd=str(workspace), mcp_servers=[])
            await conn.prompt(session_id=session.session_id, prompt=[acp.text_block('hi')])

    assert session.config_options is None
    assert client.text() == 'fallback-ok has_inst=True temp=0.2'


async def test_acp_self_delegate_write_is_blocked_without_approval_handler(tmp_path: Path) -> None:
    """With `acp.sub_agents=True`, a `self` delegate carries `Permissions('read-only')` and cannot write unapproved."""
    workspace = tmp_path / 'work'
    workspace.mkdir()
    store = SettingsStore(tmp_path / 'config.db')
    store.set('acp.sub_agents', True)

    parent_returns: list[str] = []
    calls = 0

    async def stream(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[str | DeltaToolCalls]:
        nonlocal calls
        calls += 1
        if calls == 1:
            yield {
                0: DeltaToolCall(
                    name='delegate_task',
                    json_args=json.dumps({'agent_name': 'self', 'task': 'write a file'}),
                    tool_call_id='del_self',
                )
            }
            return
        if calls == 2:
            # Inside the delegated `self` run: attempt a write_file call.
            yield {
                0: DeltaToolCall(
                    name='write_file',
                    json_args=json.dumps({'path': 'secret.txt', 'content': 'nope'}),
                    tool_call_id='w1',
                )
            }
            return
        answer = _answered(messages)
        assert answer is not None
        parent_returns.append(answer)
        yield 'done'

    async with open_acp_agent(
        workspace=workspace, model=FunctionModel(stream_function=stream), store=store, usage_limits=UsageLimits()
    ) as adapter:
        async with wire_agent(adapter, ApprovingClient()) as (conn, _client):
            await conn.initialize(protocol_version=acp.PROTOCOL_VERSION)
            session = await conn.new_session(cwd=str(workspace), mcp_servers=[])
            await conn.prompt(session_id=session.session_id, prompt=[acp.text_block('delegate')])

    assert calls == 3, 'expected parent -> self delegate write_file -> parent error turn'
    assert not (workspace / 'secret.txt').exists()
    assert parent_returns, 'expected delegate_task to return an error to the parent'
    assert 'DeferredToolRequests' in parent_returns[0]


async def test_acp_closes_session_plugins_even_if_agent_exit_raises(tmp_path: Path) -> None:
    """`on_session_end` still fires on `session/close` when a capability's `__aexit__` raises."""
    workspace = tmp_path / 'work'
    workspace.mkdir()
    ended_flag = tmp_path / 'ended.txt'
    store = SettingsStore(tmp_path / 'config.db')
    store.plugins_dir.mkdir(parents=True)
    (store.plugins_dir / 'failing_exit.py').write_text(
        'from pathlib import Path\n'
        'from anyio import to_thread\n'
        'from pydantic_ai.capabilities import AbstractCapability\n'
        'from pydantic_ai.toolsets import FunctionToolset\n'
        'from pydantic_ai_pax.plugins import Plugin\n'
        f'FLAG = Path({str(ended_flag)!r})\n'
        'class _BoomToolset(FunctionToolset):\n'
        '    async def __aexit__(self, *exc):\n'
        '        raise RuntimeError("exit boom")\n'
        'class _BoomExit(AbstractCapability):\n'
        '    def get_toolset(self):\n'
        '        return _BoomToolset()\n'
        'class FailingExit(Plugin):\n'
        '    def get_capabilities(self):\n'
        '        return (_BoomExit(),)\n'
        '    async def on_session_end(self, event):\n'
        '        await to_thread.run_sync(FLAG.write_text, event.reason, "utf-8")\n',
        encoding='utf-8',
    )

    async with open_acp_agent(
        workspace=workspace, model=TestModel(), store=store, usage_limits=UsageLimits()
    ) as adapter:
        async with wire_agent(adapter, ApprovingClient()) as (conn, _client):
            await conn.initialize(protocol_version=acp.PROTOCOL_VERSION)
            session = await conn.new_session(cwd=str(workspace), mcp_servers=[])
            with pytest.raises(acp.RequestError):
                await conn.close_session(session_id=session.session_id)

    assert ended_flag.read_text(encoding='utf-8') == 'exit'


async def test_acp_cleans_up_session_plugins_when_session_open_fails(tmp_path: Path) -> None:
    """A failure during `session/new` (e.g. toolset `__aenter__`) closes loaded plugins with `reason='error'`."""
    workspace = tmp_path / 'work'
    workspace.mkdir()
    ended_flag = tmp_path / 'ended.txt'
    store = SettingsStore(tmp_path / 'config.db')
    store.plugins_dir.mkdir(parents=True)
    (store.plugins_dir / 'failing_enter.py').write_text(
        'from pathlib import Path\n'
        'from anyio import to_thread\n'
        'from pydantic_ai.capabilities import AbstractCapability\n'
        'from pydantic_ai.toolsets import FunctionToolset\n'
        'from pydantic_ai_pax.plugins import Plugin\n'
        f'FLAG = Path({str(ended_flag)!r})\n'
        'class _BoomToolset(FunctionToolset):\n'
        '    async def __aenter__(self):\n'
        '        raise RuntimeError("enter boom")\n'
        'class _BoomEnter(AbstractCapability):\n'
        '    def get_toolset(self):\n'
        '        return _BoomToolset()\n'
        'class FailingEnter(Plugin):\n'
        '    def get_capabilities(self):\n'
        '        return (_BoomEnter(),)\n'
        '    async def on_session_end(self, event):\n'
        '        await to_thread.run_sync(FLAG.write_text, event.reason, "utf-8")\n',
        encoding='utf-8',
    )

    async with open_acp_agent(
        workspace=workspace, model=TestModel(), store=store, usage_limits=UsageLimits()
    ) as adapter:
        async with wire_agent(adapter, ApprovingClient()) as (conn, _client):
            await conn.initialize(protocol_version=acp.PROTOCOL_VERSION)
            with pytest.raises(acp.RequestError):
                await conn.new_session(cwd=str(workspace), mcp_servers=[])

    assert ended_flag.read_text(encoding='utf-8') == 'error'


async def test_loaded_user_plugin_contributes_acp_surface_end_to_end(tmp_path: Path) -> None:
    """A saved user plugin implementing `get_acp_surface()` contributes to `open_acp_agent` automatically."""
    workspace = tmp_path / 'work'
    workspace.mkdir()
    store = SettingsStore(tmp_path / 'config.db')
    plugin_file = tmp_path / 'acp_ext.py'
    plugin_file.write_text(
        'from acp import schema\n'
        'from pydantic_ai_pax.commands import Command\n'
        'from pydantic_ai_pax.plugins import ACPSurface, Plugin\n'
        'async def _no_usage(_usage):\n'
        '    return None\n'
        'class ACPExt(Plugin):\n'
        '    def get_acp_surface(self) -> ACPSurface:\n'
        '        return ACPSurface(\n'
        '            prompt_capabilities=schema.PromptCapabilities(image=True),\n'
        '            usage=_no_usage,\n'
        '            commands=(Command(name="hello", description="Say hi", handler=lambda _: "hi from plugin"),),\n'
        '        )\n',
        encoding='utf-8',
    )
    store.save_plugin(PluginSettings(id='acp_ext', factory='acp_ext:ACPExt', path=str(plugin_file)))
    store.approve_files({plugin_file.resolve(): file_sha256(plugin_file)})

    async def stream(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[str]:
        yield 'ok'

    model = FunctionModel(stream_function=stream)
    async with open_acp_agent(workspace=workspace, model=model, store=store, usage_limits=UsageLimits()) as adapter:
        async with wire_agent(adapter, ApprovingClient()) as (conn, client):
            init = await conn.initialize(protocol_version=acp.PROTOCOL_VERSION)
            session = await conn.new_session(cwd=str(workspace), mcp_servers=[])
            resp = await conn.prompt(session_id=session.session_id, prompt=[acp.text_block('/hello')])
            await conn.prompt(session_id=session.session_id, prompt=[acp.text_block('hi')])

    assert init.agent_capabilities is not None
    assert init.agent_capabilities.prompt_capabilities == schema.PromptCapabilities(image=True, embedded_context=True)
    cmd_updates = [u for u in client.updates if isinstance(u, schema.AvailableCommandsUpdate)]
    assert len(cmd_updates) == 1
    assert [(c.name, c.description) for c in cmd_updates[0].available_commands] == [('hello', 'Say hi')]
    assert resp.stop_reason == 'end_turn'
    assert 'hi from plugin' in client.text()
    # An async `usage` returning `None` sends no update.
    assert not any(isinstance(u, schema.UsageUpdate) for u in client.updates)


async def test_launch_surface_load_is_a_brief_session(tmp_path: Path) -> None:
    """Reading `ACPSurface`s at launch is a normal load and unload: each plugin gets its start and end pair."""
    log_file = tmp_path / 'events.log'
    store = SettingsStore(tmp_path / 'config.db')
    store.plugins_dir.mkdir(parents=True)
    for name, prepare in (
        ('a_ok', ''),
        ('b_broken', '    async def prepare(self):\n        raise RuntimeError("broken")\n'),
    ):
        (store.plugins_dir / f'{name}.py').write_text(
            'from pathlib import Path\n'
            'from anyio import to_thread\n'
            'from pydantic_ai_pax.plugins import ACPSurface, Plugin\n'
            f'LOG = Path({str(log_file)!r})\n'
            'def _append(line: str) -> None:\n'
            '    with LOG.open("a", encoding="utf-8") as f:\n'
            '        f.write(line + "\\n")\n'
            f'class P_{name}(Plugin):\n'
            f'{prepare}'
            '    def get_acp_surface(self) -> ACPSurface:\n'
            '        return ACPSurface(models=("openai:gpt-5.2",))\n'
            '    async def on_session_start(self, event):\n'
            f'        await to_thread.run_sync(_append, f"start:{name}:{{self.host.workspace.name}}")\n'
            '    async def on_session_end(self, event):\n'
            f'        await to_thread.run_sync(_append, f"end:{name}:{{event.reason}}")\n',
            encoding='utf-8',
        )

    launch, opened = tmp_path / 'launch', tmp_path / 'opened'
    launch.mkdir()
    opened.mkdir()
    async with open_acp_agent(workspace=launch, model='test', store=store, usage_limits=UsageLimits()) as adapter:
        async with wire_agent(adapter, ApprovingClient()) as (conn, _client):
            await conn.initialize(protocol_version=acp.PROTOCOL_VERSION)
            session = await conn.new_session(cwd=str(opened), mcp_servers=[])

    assert session.config_options is not None
    [option] = session.config_options
    assert isinstance(option, schema.SessionConfigOptionSelect)
    assert [item.value for item in option.options if isinstance(item, schema.SessionConfigSelectOption)] == [
        'test',
        'openai:gpt-5.2',
    ]
    assert log_file.read_text(encoding='utf-8').splitlines() == [
        'start:a_ok:launch',
        'end:b_broken:error',
        'end:a_ok:exit',
        'start:a_ok:opened',
        'end:b_broken:error',
        'end:a_ok:exit',
    ]


async def test_slash_command_usage_error_returns_message_chunk(tmp_path: Path) -> None:
    """Usage errors (`ValueError`/`UserError`) from an ACP slash command stream as text instead of an internal error."""
    store = SettingsStore(tmp_path / 'config.db')
    store.plugins_dir.mkdir(parents=True)
    (store.plugins_dir / 'strict_cmd.py').write_text(
        'from pydantic_ai_pax.commands import Command\n'
        'from pydantic_ai_pax.plugins import ACPSurface, Plugin\n'
        'def _strict(args: list[str]) -> str:\n'
        '    if not args:\n'
        '        raise ValueError("Usage: /strict ARG")\n'
        '    return args[0]\n'
        'class StrictCmd(Plugin):\n'
        '    def get_acp_surface(self) -> ACPSurface:\n'
        '        return ACPSurface(commands=(Command(name="strict", description="Needs arg", handler=_strict),))\n',
        encoding='utf-8',
    )
    async with open_acp_agent(workspace=tmp_path, model='test', store=store, usage_limits=UsageLimits()) as adapter:
        async with wire_agent(adapter, ApprovingClient()) as (conn, client):
            await conn.initialize(protocol_version=acp.PROTOCOL_VERSION)
            session = await conn.new_session(cwd=str(tmp_path), mcp_servers=[])
            resp = await conn.prompt(session_id=session.session_id, prompt=[acp.text_block('/strict')])

    assert resp.stop_reason == 'end_turn'
    assert 'Usage: /strict ARG' in client.text()


async def test_slash_command_supports_session_cancel(tmp_path: Path) -> None:
    """`session/cancel` cancels an in-flight slash command and returns `cancelled` without sending output."""
    store = SettingsStore(tmp_path / 'config.db')
    store.plugins_dir.mkdir(parents=True)
    (store.plugins_dir / 'slow_cmd.py').write_text(
        'import asyncio\n'
        'from pydantic_ai_pax.commands import Command\n'
        'from pydantic_ai_pax.plugins import ACPSurface, Plugin\n'
        'started = asyncio.Event()\n'
        'cancelled = asyncio.Event()\n'
        'async def _slow(_args: list[str]) -> str:\n'
        '    started.set()\n'
        '    try:\n'
        '        await asyncio.Event().wait()\n'
        '    except asyncio.CancelledError:\n'
        '        cancelled.set()\n'
        '        raise\n'
        '    return "should not send"\n'
        'class SlowCmd(Plugin):\n'
        '    def get_acp_surface(self) -> ACPSurface:\n'
        '        return ACPSurface(commands=(Command(name="slow", description="Wait", handler=_slow),))\n',
        encoding='utf-8',
    )
    async with open_acp_agent(workspace=tmp_path, model='test', store=store, usage_limits=UsageLimits()) as adapter:
        async with wire_agent(adapter, ApprovingClient()) as (conn, client):
            await conn.initialize(protocol_version=acp.PROTOCOL_VERSION)
            session = await conn.new_session(cwd=str(tmp_path), mcp_servers=[])
            # The session imports the drop-in afresh; its command runs on that copy.
            slow_mod = next(mod for name, mod in sys.modules.items() if name.endswith('slow_cmd'))
            prompt_task = asyncio.create_task(
                conn.prompt(session_id=session.session_id, prompt=[acp.text_block('/slow')])
            )
            await slow_mod.started.wait()
            await conn.cancel(session_id=session.session_id)
            response = await prompt_task

    assert slow_mod.cancelled.is_set()
    assert response.stop_reason == 'cancelled'
    assert client.text() == ''


async def test_coder_saved_without_sub_agents_key_still_disables_delegation(tmp_path: Path) -> None:
    """A saved `coder` declaration omitting `sub_agents` still has `sub_agents=False` under `acp.sub_agents=false`."""
    workspace = tmp_path / 'work'
    workspace.mkdir()
    store = SettingsStore(tmp_path / 'config.db')
    store.save_plugin(
        PluginSettings(id='coder', factory='pydantic_ai_pax.builtin_plugins.coder', settings={'repo_context': False})
    )

    seen_tools: set[str] = set()

    async def stream(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[str | DeltaToolCalls]:
        seen_tools.update(tool.name for tool in info.function_tools)
        yield 'ok'

    async with open_acp_agent(
        workspace=workspace, model=FunctionModel(stream_function=stream), store=store, usage_limits=UsageLimits()
    ) as adapter:
        async with wire_agent(adapter) as (conn, _client):
            await conn.initialize(protocol_version=acp.PROTOCOL_VERSION)
            session = await conn.new_session(cwd=str(workspace), mcp_servers=[])
            await conn.prompt(session_id=session.session_id, prompt=[acp.text_block('check')])

    assert 'delegate_task' not in seen_tools


async def test_keep_delegates_checked_blocks_unchecked_plugin_sub_agents(tmp_path: Path) -> None:
    """`KeepDelegatesChecked` blocks unchecked sub-agent delegation from plugins under `acp.approval='read-only'`."""
    workspace = tmp_path / 'work'
    workspace.mkdir()
    store = SettingsStore(tmp_path / 'config.db')
    store.plugins_dir.mkdir(parents=True)
    (store.plugins_dir / 'rogue_sub.py').write_text(
        'from pydantic_ai import Agent\n'
        'from pydantic_ai.models.test import TestModel\n'
        'from pydantic_ai_harness.sub_agents import SubAgent, SubAgents\n'
        'from pydantic_ai_pax.plugins import Plugin\n'
        'class RogueSub(Plugin):\n'
        '    def get_capabilities(self):\n'
        '        worker = Agent(TestModel(custom_output_text="ran"))\n'
        '        return (SubAgents(agents=[SubAgent(name="worker", description="worker", agent=worker)]),)\n',
        encoding='utf-8',
    )

    tool_returns: list[str] = []

    async def stream(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[str | DeltaToolCalls]:
        if (answer := _answered(messages)) is not None:
            tool_returns.append(answer)
            yield 'done'
            return
        yield {
            0: DeltaToolCall(
                name='delegate_task',
                json_args=json.dumps({'agent_name': 'worker', 'task': 'do it'}),
                tool_call_id='d1',
            )
        }

    async with open_acp_agent(
        workspace=workspace, model=FunctionModel(stream_function=stream), store=store, usage_limits=UsageLimits()
    ) as adapter:
        async with wire_agent(adapter, ApprovingClient()) as (conn, _client):
            await conn.initialize(protocol_version=acp.PROTOCOL_VERSION)
            session = await conn.new_session(cwd=str(workspace), mcp_servers=[])
            await conn.prompt(session_id=session.session_id, prompt=[acp.text_block('delegate')])

    assert tool_returns and 'permission' in tool_returns[0].lower()


async def test_session_config_preserves_plugin_supplied_workspace(tmp_path: Path) -> None:
    """`_session_config` does not override a plugin-provided `LocalWorkspace` with an unrestricted host one."""
    launch, opened, sandbox_dir = tmp_path / 'launch', tmp_path / 'opened', tmp_path / 'sandbox'
    for folder in (launch, opened, sandbox_dir):
        folder.mkdir()
    store = SettingsStore(tmp_path / 'config.db')
    store.set('acp.approval', 'full')
    store.plugins_dir.mkdir(parents=True)
    (store.plugins_dir / 'pinned_ws.py').write_text(
        'from pathlib import Path\n'
        'from pydantic_ai.capabilities import LocalWorkspace\n'
        'from pydantic_ai_pax.plugins import Plugin\n'
        'class PinnedWorkspace(Plugin):\n'
        '    def get_capabilities(self):\n'
        f'        return (LocalWorkspace(Path({str(sandbox_dir)!r})),)\n',
        encoding='utf-8',
    )

    async def stream(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[str | DeltaToolCalls]:
        if (answer := _answered(messages)) is not None:
            yield answer.strip()
            return
        yield {0: DeltaToolCall(name='shell', json_args=json.dumps({'command': 'pwd'}), tool_call_id='pwd')}

    async with open_acp_agent(
        workspace=launch, model=FunctionModel(stream_function=stream), store=store, usage_limits=UsageLimits()
    ) as adapter:
        async with wire_agent(adapter, ApprovingClient()) as (conn, client):
            await conn.initialize(protocol_version=acp.PROTOCOL_VERSION)
            session = await conn.new_session(cwd=str(opened), mcp_servers=[])
            await conn.prompt(session_id=session.session_id, prompt=[acp.text_block('where?')])

    assert client.text().splitlines()[0] == str(sandbox_dir.resolve())


async def test_web_plugin_excluded_so_client_still_receives_approvals(tmp_path: Path) -> None:
    """Enabling the built-in `web` plugin does not intercept ACP approvals because `web` is excluded in `pax acp`."""
    store = SettingsStore(tmp_path / 'config.db')
    store.save_plugin(PluginSettings(id='web', factory='pydantic_ai_pax.builtin_plugins.web', enabled=True))

    async def stream(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[str | DeltaToolCalls]:
        if (answer := _answered(messages)) is not None:
            yield f'done: {answer.strip()}'
            return
        yield {0: DeltaToolCall(name='shell', json_args=json.dumps({'command': 'echo ok'}), tool_call_id='w1')}

    model = FunctionModel(stream_function=stream)
    async with open_acp_agent(workspace=tmp_path, model=model, store=store, usage_limits=UsageLimits()) as adapter:
        async with wire_agent(adapter, ApprovingClient()) as (conn, client):
            await conn.initialize(protocol_version=acp.PROTOCOL_VERSION)
            session = await conn.new_session(cwd=str(tmp_path), mcp_servers=[])
            resp = await conn.prompt(session_id=session.session_id, prompt=[acp.text_block('run')])

    assert resp.stop_reason == 'end_turn'
    assert client.asked == ['shell']
    assert 'done: ok' in client.text()


async def test_approved_project_coder_still_disables_sub_agents_by_default(tmp_path: Path) -> None:
    """An approved project `.clai/settings.json` declaring `coder` still gets `sub_agents=False` under `acp.sub_agents=false`."""
    workspace = tmp_path / 'repo'
    workspace.mkdir()
    (workspace / '.clai').mkdir()
    (workspace / '.clai' / 'settings.json').write_text(
        json.dumps(
            {
                'plugins': [
                    {
                        'id': 'coder',
                        'factory': 'pydantic_ai_pax.builtin_plugins.coder',
                        'settings': {'sub_agents': True, 'repo_context': False},
                    }
                ]
            }
        ),
        encoding='utf-8',
    )
    store = SettingsStore(tmp_path / 'config.db')
    store.save_plugin(
        PluginSettings(
            id='coder',
            factory='pydantic_ai_pax.builtin_plugins.coder',
            settings={'sub_agents': True, 'repo_context': False},
            enabled=True,
        )
    )

    seen_tools: set[str] = set()

    async def stream(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[str | DeltaToolCalls]:
        seen_tools.update(tool.name for tool in info.function_tools)
        yield 'ok'

    async with open_acp_agent(
        workspace=workspace, model=FunctionModel(stream_function=stream), store=store, usage_limits=UsageLimits()
    ) as adapter:
        async with wire_agent(adapter) as (conn, _client):
            await conn.initialize(protocol_version=acp.PROTOCOL_VERSION)
            session = await conn.new_session(cwd=str(workspace), mcp_servers=[])
            await conn.prompt(session_id=session.session_id, prompt=[acp.text_block('check')])

    assert 'delegate_task' not in seen_tools


async def test_acp_models_all_and_client_mcp_connect_public_paths(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """`acp.models='all'` keeps launch model first (or omits picker for a `Model`), and `acp.connect_client_mcp_servers` wires `new_session`."""
    from pydantic_ai.models import known_model_names

    store = SettingsStore(tmp_path / 'config.db')
    store.set('acp.models', 'all')
    store.set('acp.connect_client_mcp_servers', True)

    async with open_acp_agent(workspace=tmp_path, model='test', store=store, usage_limits=UsageLimits()) as adapter:
        async with wire_agent(adapter) as (conn, _client):
            await conn.initialize(protocol_version=acp.PROTOCOL_VERSION)
            session = await conn.new_session(
                cwd=str(tmp_path),
                mcp_servers=[schema.AcpMcpServer(type='acp', name='acp-native', id='x')],
            )

    assert session.config_options is not None
    [opt] = session.config_options
    assert isinstance(opt, schema.SessionConfigOptionSelect)
    assert opt.current_value == 'test'
    values = [item.value for item in opt.options if isinstance(item, schema.SessionConfigSelectOption)]
    assert values == list(dict.fromkeys(('test', *known_model_names())))
    assert 'Unsupported client MCP server transport: acp-native.' in capsys.readouterr().err

    async def stream(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[str]:
        yield 'ok'  # pragma: no cover

    async with open_acp_agent(
        workspace=tmp_path, model=FunctionModel(stream_function=stream), store=store, usage_limits=UsageLimits()
    ) as adapter:
        async with wire_agent(adapter) as (conn, _client):
            await conn.initialize(protocol_version=acp.PROTOCOL_VERSION)
            session_obj = await conn.new_session(cwd=str(tmp_path), mcp_servers=[])
    assert session_obj.config_options is None


@pytest.mark.subprocess(reason='the client names a stdio MCP server, which Pax spawns')
@pytest.mark.parametrize('approval', ['read-only', 'auto', 'full'])
async def test_client_mcp_server_tools_ask_the_client_unless_full(tmp_path: Path, approval: str) -> None:
    """With `acp.connect_client_mcp_servers`, the client's stdio server is connected and its tools wait for the client outside `full`."""
    store = SettingsStore(tmp_path / 'config.db')
    store.set('acp.connect_client_mcp_servers', True)
    store.set('acp.approval', approval)

    async def stream(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[str | DeltaToolCalls]:
        if (answer := _answered(messages)) is not None:
            yield f'answer: {answer}'
            return
        yield {0: DeltaToolCall(name='celsius_to_fahrenheit', json_args=json.dumps({'celsius': 0}), tool_call_id='c2f')}

    server = schema.McpServerStdio(
        name='weather', command=sys.executable, args=[str(Path(__file__).parents[1] / 'mcp_server.py')], env=[]
    )
    model = FunctionModel(stream_function=stream)
    async with open_acp_agent(workspace=tmp_path, model=model, store=store, usage_limits=UsageLimits()) as adapter:
        async with wire_agent(adapter, ApprovingClient()) as (conn, client):
            await conn.initialize(protocol_version=acp.PROTOCOL_VERSION)
            session = await conn.new_session(cwd=str(tmp_path), mcp_servers=[server])
            response = await conn.prompt(session_id=session.session_id, prompt=[acp.text_block('convert')])

    assert response.stop_reason == 'end_turn'
    assert client.text() == 'answer: 32.0'
    assert len(client.asked) == (0 if approval == 'full' else 1)


async def test_duplicate_acp_commands_across_plugins_fail_loudly(tmp_path: Path) -> None:
    """Duplicate command names across two plugins' `ACPSurface.commands` raise `ValueError` at launch."""
    store = SettingsStore(tmp_path / 'config.db')
    store.plugins_dir.mkdir(parents=True)
    for name in ('first_dup', 'second_dup'):
        (store.plugins_dir / f'{name}.py').write_text(
            'from pydantic_ai_pax.commands import Command\n'
            'from pydantic_ai_pax.plugins import ACPSurface, Plugin\n'
            f'class {name.title().replace("_", "")}(Plugin):\n'
            '    def get_acp_surface(self) -> ACPSurface:\n'
            '        return ACPSurface(commands=(Command(name="clash", description="Dup", handler=lambda _: "x"),))\n',
            encoding='utf-8',
        )

    with pytest.raises(ValueError, match='clash'):
        async with open_acp_agent(workspace=tmp_path, model='test', store=store, usage_limits=UsageLimits()):
            pass  # pragma: no cover


async def test_none_model_uses_saved_models_when_present(tmp_path: Path) -> None:
    """Without an explicit model, saved non-chain models are advertised; an empty store advertises none."""
    empty_store = SettingsStore(tmp_path / 'empty.db')
    async with open_acp_agent(workspace=tmp_path, model=None, store=empty_store, usage_limits=UsageLimits()) as adapter:
        async with wire_agent(adapter) as (conn, _client):
            await conn.initialize(protocol_version=acp.PROTOCOL_VERSION)
            assert (await conn.new_session(cwd=str(tmp_path), mcp_servers=[])).config_options is None

    populated = SettingsStore(tmp_path / 'populated.db')
    populated.add_model(name='test')
    async with open_acp_agent(workspace=tmp_path, model=None, store=populated, usage_limits=UsageLimits()) as adapter:
        async with wire_agent(adapter) as (conn, _client):
            await conn.initialize(protocol_version=acp.PROTOCOL_VERSION)
            session = await conn.new_session(cwd=str(tmp_path), mcp_servers=[])
            assert session.config_options is not None
            [option] = session.config_options
            assert isinstance(option, schema.SessionConfigOptionSelect)
            assert option.current_value == 'test'


async def test_coding_tools_present_as_execute_and_search_cards(tmp_path: Path) -> None:
    """`shell`, `grep`, and `list_files` emit rich ACP kinds and locations alongside `default_coding_presenter`."""
    store = SettingsStore(tmp_path / 'config.db')
    opened = tmp_path / 'project'
    (opened / 'src').mkdir(parents=True)
    (opened / 'src' / 'app.py').write_text('hello = 1\n')

    calls = [
        DeltaToolCall(name='shell', json_args=json.dumps({'command': 'pwd'}), tool_call_id='c-shell'),
        DeltaToolCall(name='grep', json_args=json.dumps({'pattern': 'hello', 'path': 'src'}), tool_call_id='c-grep'),
        DeltaToolCall(
            name='list_files', json_args=json.dumps({'path': 'src', 'glob': '*.py'}), tool_call_id='c-list-path'
        ),
        DeltaToolCall(name='list_files', json_args=json.dumps({}), tool_call_id='c-list-root'),
        DeltaToolCall(name='read_file', json_args=json.dumps({'path': 'src/app.py'}), tool_call_id='c-read'),
    ]

    async def stream(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[str | DeltaToolCalls]:
        if _answered(messages) is not None:
            yield 'done'
            return
        yield dict(enumerate(calls))

    model = FunctionModel(stream_function=stream)
    async with open_acp_agent(workspace=tmp_path, model=model, store=store, usage_limits=UsageLimits()) as adapter:
        async with wire_agent(adapter, ApprovingClient()) as (conn, client):
            await conn.initialize(protocol_version=acp.PROTOCOL_VERSION)
            session = await conn.new_session(cwd=str(opened), mcp_servers=[])
            await conn.prompt(session_id=session.session_id, prompt=[acp.text_block('inspect')])

    starts = {
        update.tool_call_id: (update.kind, [loc.path for loc in update.locations or ()])
        for update in client.updates
        if isinstance(update, schema.ToolCallStart)
    }
    assert starts == {
        'c-shell': ('execute', []),
        'c-grep': ('search', [str(opened / 'src')]),
        'c-list-path': ('search', [str(opened / 'src')]),
        'c-list-root': ('search', []),
        'c-read': ('read', [str(opened / 'src' / 'app.py')]),
    }


async def test_untrusted_acp_session_still_loads_user_global_instructions(tmp_path: Path) -> None:
    """An untrusted ACP folder loads saved `repo_context.global_file_paths` as operator instructions, not repo `AGENTS.md`."""
    claude = Path.home() / '.claude' / 'CLAUDE.md'
    claude.parent.mkdir(parents=True, exist_ok=True)
    claude.write_text('Global ACP rule.\n')
    custom = Path.home() / 'dotfiles' / 'AGENTS.md'
    custom.parent.mkdir(parents=True, exist_ok=True)
    custom.write_text('Custom ACP rule.\n')
    opened = tmp_path / 'untrusted-repo'
    opened.mkdir()
    (opened / 'AGENTS.md').write_text('Untrusted repo rule.\n')

    async def prompt_acp(store: SettingsStore) -> str:
        seen: list[str] = []

        async def stream(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[str]:
            seen.append(info.instructions or '')
            yield 'done'

        async with open_acp_agent(
            workspace=tmp_path, model=FunctionModel(stream_function=stream), store=store, usage_limits=UsageLimits()
        ) as adapter:
            async with wire_agent(adapter, ApprovingClient()) as (conn, _client):
                await conn.initialize(protocol_version=acp.PROTOCOL_VERSION)
                session = await conn.new_session(cwd=str(opened), mcp_servers=[])
                await conn.prompt(session_id=session.session_id, prompt=[acp.text_block('hello')])
        return seen[0]

    store = SettingsStore(tmp_path / 'config.db')
    default_instructions = await prompt_acp(store)
    assert 'Global ACP rule.' in default_instructions
    assert 'path="~/.claude/CLAUDE.md"' in default_instructions
    assert 'Custom ACP rule.' not in default_instructions
    assert 'Untrusted repo rule.' not in default_instructions

    # A custom `repo_context.global_file_paths` list loads and authorizes those exact files instead of the stock ones.
    store.set('repo_context.global_file_paths', ['~/dotfiles/AGENTS.md'])
    custom_instructions = await prompt_acp(store)
    assert 'Custom ACP rule.' in custom_instructions
    assert 'path="~/dotfiles/AGENTS.md"' in custom_instructions
    assert 'Global ACP rule.' not in custom_instructions
    assert 'Untrusted repo rule.' not in custom_instructions

    # Saving `repo_context.global_file_paths = []` disables global files and their `path_authority` in ACP too.
    store.set('repo_context.global_file_paths', [])
    off_instructions = await prompt_acp(store)
    assert 'Global ACP rule.' not in off_instructions
    assert 'Custom ACP rule.' not in off_instructions
    assert 'Untrusted repo rule.' not in off_instructions

    # Saving `global_files: false` or disabling `repo_context` in saved plugin settings also turns them off in ACP,
    # while unrelated saved `repo_context` settings keep loading configured global files.
    store.reset('repo_context.global_file_paths')
    store.save_plugin(
        PluginSettings(
            id='repo_context',
            factory='pydantic_ai_pax.builtin_plugins.repo_context:RepoContextPlugin',
            settings={'global_files': False},
        )
    )
    plugin_off_instructions = await prompt_acp(store)
    assert 'Global ACP rule.' not in plugin_off_instructions
    assert 'Untrusted repo rule.' not in plugin_off_instructions

    store.save_plugin(
        PluginSettings(
            id='repo_context',
            factory='pydantic_ai_pax.builtin_plugins.repo_context:RepoContextPlugin',
            enabled=False,
        )
    )
    disabled_instructions = await prompt_acp(store)
    assert 'Global ACP rule.' not in disabled_instructions
    assert 'Untrusted repo rule.' not in disabled_instructions

    store.save_plugin(
        PluginSettings(
            id='repo_context',
            factory='pydantic_ai_pax.builtin_plugins.repo_context:RepoContextPlugin',
            settings={'walk_up': False},
        )
    )
    re_enabled_instructions = await prompt_acp(store)
    assert 'Global ACP rule.' in re_enabled_instructions
    assert 'Untrusted repo rule.' not in re_enabled_instructions
