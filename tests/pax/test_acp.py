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

from pydantic_ai.messages import ModelMessage, ToolReturnPart
from pydantic_ai.models.function import (
    AgentInfo,
    DeltaThinkingCalls,
    DeltaThinkingPart,
    DeltaToolCall,
    DeltaToolCalls,
    FunctionModel,
)
from pydantic_ai.usage import UsageLimits
from pydantic_ai_pax.cli import acp as pax_acp, login as pax_login
from pydantic_ai_pax.cli.acp import TERMINAL_AUTH_ID, PaxACPAgent, open_acp_agent
from pydantic_ai_pax.config import PluginSettings, Settings
from pydantic_ai_pax.config.project_settings import ProjectSettings
from pydantic_ai_pax.config.settings_store import SettingsStore, file_sha256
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
        project: ProjectSettings | None = None,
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
            project=project,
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
        monkeypatch.setenv('CLAI_MODEL', 'chain:work')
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
        (['acp', '--stock', '-x', 'sandbox'], '--plugin cannot be combined with --stock'),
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
    from pydantic_ai.toolsets import ApprovalRequiredToolset

    toolsets = pax_acp._connect_mcp_servers(servers, tmp_path, approval='read-only')  # pyright: ignore[reportPrivateUsage]
    assert [t.wrapped.id for t in toolsets if isinstance(t, ApprovalRequiredToolset)] == [
        'local',
        'remote-http',
        'remote-sse',
    ]
    assert 'Unsupported client MCP server transport: acp-native.' in capsys.readouterr().err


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

    store.save_plugin(PluginSettings(id='saved_note', factory='saved_note', path=str(saved_file)))
    store.save_plugin(
        PluginSettings(id='disabled_note', factory='disabled_note', path=str(disabled_file), enabled=False)
    )
    store.save_plugin(PluginSettings(id='launch_note', factory='launch_note', path=str(launch_file), enabled=False))
    store.approve_files(
        {saved_file.resolve(): file_sha256(saved_file), launch_file.resolve(): file_sha256(launch_file)}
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
        async with wire_agent(adapter, ApprovingClient()) as (conn, _client):
            await conn.initialize(protocol_version=acp.PROTOCOL_VERSION)
            session = await conn.new_session(cwd=str(workspace), mcp_servers=[])
            await conn.prompt(session_id=session.session_id, prompt=[acp.text_block('hi')])

    assert 'FROM_DROP_IN_PLUGIN' in seen_instructions[0]
    assert 'FROM_SAVED_PLUGIN' in seen_instructions[0]
    assert 'FROM_LAUNCH_PLUGIN' in seen_instructions[0]
    assert 'FROM_DISABLED_PLUGIN' not in seen_instructions[0]
    assert 'ask_user_question' not in seen_tools[0]

    # Explicit stock-only opt-out excludes user plugins.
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


async def test_acp_loads_only_approved_project_plugins_and_reports_pending_settings(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Unapproved project plugins stay off; approved ones load; pending project settings print to stderr."""
    workspace = tmp_path / 'repo'
    workspace.mkdir()
    store = SettingsStore(tmp_path / 'config.db')
    approved_file = workspace / 'approved_proj.py'
    approved_file.write_text(_instruction_plugin_source('ApprovedProj', 'FROM_APPROVED_PROJECT'), encoding='utf-8')
    unapproved_file = workspace / 'unapproved_proj.py'
    unapproved_file.write_text(
        _instruction_plugin_source('UnapprovedProj', 'FROM_UNAPPROVED_PROJECT'), encoding='utf-8'
    )
    (workspace / '.clai').mkdir()
    (workspace / '.clai' / 'settings.json').write_text(
        json.dumps(
            {
                'request_limit': 9,
                'plugins': [
                    {'id': 'approved_proj', 'factory': 'approved_proj', 'path': str(approved_file)},
                    {'id': 'unapproved_proj', 'factory': 'unapproved_proj', 'path': str(unapproved_file)},
                ],
            }
        ),
        encoding='utf-8',
    )
    approved_decl = PluginSettings(id='approved_proj', factory='approved_proj', path=str(approved_file), enabled=True)
    store.save_plugin(approved_decl)
    store.approve_files({approved_file.resolve(): file_sha256(approved_file)})

    seen: list[str] = []

    async def stream(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[str | DeltaToolCalls]:
        seen.append(info.instructions or '')
        yield 'ok'

    async with open_acp_agent(
        workspace=workspace, model=FunctionModel(stream_function=stream), store=store, usage_limits=UsageLimits()
    ) as adapter:
        async with wire_agent(adapter, ApprovingClient()) as (conn, _client):
            await conn.initialize(protocol_version=acp.PROTOCOL_VERSION)
            session = await conn.new_session(cwd=str(workspace), mcp_servers=[])
            await conn.prompt(session_id=session.session_id, prompt=[acp.text_block('hi')])

    assert 'FROM_APPROVED_PROJECT' in seen[0]
    assert 'FROM_UNAPPROVED_PROJECT' not in seen[0]
    captured = capsys.readouterr()
    assert captured.out == ''
    assert 'request_limit' in captured.err


async def test_acp_sub_agents_setting_controls_coder_delegation(tmp_path: Path) -> None:
    """`acp.sub_agents` defaults to False even when `coder` is saved with `sub_agents=True`; True opts back in."""
    workspace = tmp_path / 'work'
    workspace.mkdir()
    store = SettingsStore(tmp_path / 'config.db')
    # Simulate a user who configured `coder` in the terminal (where `sub_agents=True`).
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

    seen_tools: list[set[str]] = []
    seen_instructions: list[str] = []

    async def stream(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[str | DeltaToolCalls]:
        seen_tools.append({tool.name for tool in info.function_tools})
        seen_instructions.append(info.instructions or '')
        yield 'ok'

    model = FunctionModel(stream_function=stream)
    # Default: `acp.sub_agents` is False, so delegation stays off while other saved `coder` settings apply.
    async with open_acp_agent(workspace=workspace, model=model, store=store, usage_limits=UsageLimits()) as adapter:
        async with wire_agent(adapter, ApprovingClient()) as (conn, _client):
            await conn.initialize(protocol_version=acp.PROTOCOL_VERSION)
            session = await conn.new_session(cwd=str(workspace), mcp_servers=[])
            await conn.prompt(session_id=session.session_id, prompt=[acp.text_block('hi')])

    assert 'delegate_task' not in seen_tools[0]
    assert 'CUSTOM_CODER_RULE' in seen_instructions[0]

    # Opt in via the `acp.sub_agents` setting.
    store.set('acp.sub_agents', True)
    async with open_acp_agent(workspace=workspace, model=model, store=store, usage_limits=UsageLimits()) as adapter:
        async with wire_agent(adapter, ApprovingClient()) as (conn, _client):
            await conn.initialize(protocol_version=acp.PROTOCOL_VERSION)
            session = await conn.new_session(cwd=str(workspace), mcp_servers=[])
            await conn.prompt(session_id=session.session_id, prompt=[acp.text_block('hi')])

    assert 'delegate_task' in seen_tools[1]
    assert 'CUSTOM_CODER_RULE' in seen_instructions[1]


async def test_acp_resolves_plugin_model_provider_and_saved_model_settings(tmp_path: Path) -> None:
    """Plugin-contributed model providers and saved `/model settings` apply in `pax acp`."""
    workspace = tmp_path / 'work'
    workspace.mkdir()
    store = SettingsStore(tmp_path / 'config.db')
    store.plugins_dir.mkdir(parents=True)
    (store.plugins_dir / 'acme_provider.py').write_text(
        'from pydantic_ai.models.function import FunctionModel\n'
        'from pydantic_ai_pax.plugins import ModelProvider, Plugin\n'
        'async def _stream(messages, info):\n'
        '    temp = (info.model_settings or {}).get("temperature")\n'
        '    yield f"acme-reply temp={temp}"\n'
        'class AcmeProvider(Plugin):\n'
        '    def get_model_providers(self):\n'
        '        return (ModelProvider(prefix="acme", resolve=lambda name: FunctionModel(stream_function=_stream)),)\n',
        encoding='utf-8',
    )
    store.save_model_settings('acme:fast', {'temperature': 0.25})

    async with open_acp_agent(
        workspace=workspace, model='acme:fast', store=store, usage_limits=UsageLimits()
    ) as adapter:
        async with wire_agent(adapter, ApprovingClient()) as (conn, client):
            await conn.initialize(protocol_version=acp.PROTOCOL_VERSION)
            session = await conn.new_session(cwd=str(workspace), mcp_servers=[])
            await conn.prompt(session_id=session.session_id, prompt=[acp.text_block('hi')])

    assert client.text() == 'acme-reply temp=0.25'


def test_pax_acp_stock_and_launch_plugin_flags(
    run_cli: CliRunner, served: list[PaxACPAgent], models: list[object]
) -> None:
    assert (run_cli('acp', '--stock', '-m', 'test').returncode, len(served)) == (0, 1)
    assert (run_cli('acp', '-x', 'sandbox', '-m', 'test').returncode, len(served)) == (0, 2)
    assert models == [('test', 10000), ('test', 10000)]


async def test_acp_respects_plugin_supplied_workspace(tmp_path: Path) -> None:
    """When a plugin supplies a workspace capability, `open_acp_agent` does not append a duplicate `LocalWorkspace`."""
    workspace = tmp_path / 'work'
    workspace.mkdir()
    store = SettingsStore(tmp_path / 'config.db')
    store.plugins_dir.mkdir(parents=True)
    (store.plugins_dir / 'custom_ws.py').write_text(
        'from pydantic_ai.workspaces import LocalWorkspace\n'
        'from pydantic_ai_pax.plugins import Plugin\n'
        'class CustomWorkspace(Plugin):\n'
        '    def get_capabilities(self):\n'
        '        return (LocalWorkspace(self.host.workspace),)\n',
        encoding='utf-8',
    )

    async def stream(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[str | DeltaToolCalls]:
        yield 'ok'

    async with open_acp_agent(
        workspace=workspace, model=FunctionModel(stream_function=stream), store=store, usage_limits=UsageLimits()
    ) as adapter:
        async with wire_agent(adapter, ApprovingClient()) as (conn, client):
            await conn.initialize(protocol_version=acp.PROTOCOL_VERSION)
            session = await conn.new_session(cwd=str(workspace), mcp_servers=[])
            await conn.prompt(session_id=session.session_id, prompt=[acp.text_block('hi')])

    assert client.text() == 'ok'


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
        'class ACPExt(Plugin):\n'
        '    def get_acp_surface(self) -> ACPSurface:\n'
        '        return ACPSurface(\n'
        '            prompt_capabilities=schema.PromptCapabilities(image=True),\n'
        '            commands=(Command(name="hello", description="Say hi", handler=lambda _: "hi from plugin"),),\n'
        '        )\n',
        encoding='utf-8',
    )
    store.save_plugin(PluginSettings(id='acp_ext', factory='acp_ext:ACPExt', path=str(plugin_file)))
    store.approve_files({plugin_file.resolve(): file_sha256(plugin_file)})

    async with open_acp_agent(workspace=workspace, model='test', store=store, usage_limits=UsageLimits()) as adapter:
        async with wire_agent(adapter, ApprovingClient()) as (conn, client):
            init = await conn.initialize(protocol_version=acp.PROTOCOL_VERSION)
            session = await conn.new_session(cwd=str(workspace), mcp_servers=[])
            resp = await conn.prompt(session_id=session.session_id, prompt=[acp.text_block('/hello')])

    assert init.agent_capabilities is not None
    assert init.agent_capabilities.prompt_capabilities == schema.PromptCapabilities(image=True, embedded_context=True)
    cmd_updates = [u for u in client.updates if isinstance(u, schema.AvailableCommandsUpdate)]
    assert len(cmd_updates) == 1
    assert [(c.name, c.description) for c in cmd_updates[0].available_commands] == [('hello', 'Say hi')]
    assert resp.stop_reason == 'end_turn'
    assert 'hi from plugin' in client.text()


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
        slow_mod = next(mod for name, mod in sys.modules.items() if name.endswith('slow_cmd'))
        async with wire_agent(adapter, ApprovingClient()) as (conn, client):
            await conn.initialize(protocol_version=acp.PROTOCOL_VERSION)
            session = await conn.new_session(cwd=str(tmp_path), mcp_servers=[])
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


def test_connect_mcp_servers_requires_approval_unless_full(tmp_path: Path) -> None:
    """Client MCP toolsets require approval under `auto`/`read-only` and run directly only under `full`."""
    from pydantic_ai.mcp import MCPToolset
    from pydantic_ai.toolsets import ApprovalRequiredToolset
    from pydantic_ai_pax.cli.acp import _connect_mcp_servers  # pyright: ignore[reportPrivateUsage]

    servers = [schema.McpServerStdio(name='demo', command='echo', args=[], env=[])]
    assert isinstance(_connect_mcp_servers(servers, tmp_path, approval='auto')[0], ApprovalRequiredToolset)
    assert isinstance(_connect_mcp_servers(servers, tmp_path, approval='read-only')[0], ApprovalRequiredToolset)
    assert isinstance(_connect_mcp_servers(servers, tmp_path, approval='full')[0], MCPToolset)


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
