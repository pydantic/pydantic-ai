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
import anyio
import pytest
from acp import schema
from acp.experimental.negotiation import AgentProtocolRouter
from acp.experimental.v2 import schema as v2_schema
from inline_snapshot import snapshot

from pydantic_ai import Agent
from pydantic_ai.messages import ModelMessage, ToolReturnPart
from pydantic_ai.models.function import AgentInfo, DeltaToolCall, DeltaToolCalls, FunctionModel
from pydantic_ai.models.test import TestModel
from pydantic_ai.usage import UsageLimits
from pydantic_ai_harness.experimental.acp import ACPRouter
from pydantic_ai_pax.cli import acp as pax_acp, login as pax_login
from pydantic_ai_pax.cli.acp import TERMINAL_AUTH_ID, open_acp_router
from pydantic_ai_pax.config import PluginSettings
from pydantic_ai_pax.config.settings_store import SettingsStore
from pydantic_ai_pax.models import SignInCancelled
from tests._timeouts import READINESS_WAIT_TIMEOUT
from tests.conftest import IsStr
from tests.harness.experimental.acp._acp_clients import RecordingClientBase
from tests.harness.experimental.acp._wire import V2WireClient, wire_router_v1, wire_router_v2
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


@pytest.mark.parametrize(('trusted', 'opened_name'), [(True, 'opened'), (False, 'opened'), (False, 'launch')])
async def test_a_session_works_in_the_folder_the_client_opens(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    trusted: bool,
    opened_name: str,
) -> None:
    """Commands run in the session's folder after the client approves them, with the trust you gave it.

    The launch directory, where the client started `pax acp`, is the command's directory only when the client opens
    it, and gives no instructions of its own. A folder you never trusted, even the launch directory itself, keeps its
    `AGENTS.md` out of the instructions, and stderr, never stdout, says so, as it names the MCP servers the client
    offered, which are not connected.
    """
    launch, opened = tmp_path / 'launch', tmp_path / opened_name
    for folder in {launch, opened}:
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
    async with open_acp_router(workspace=launch, model=model, store=store, usage_limits=UsageLimits()) as router:
        async with wire_router_v1(router, ApprovingClient()) as (conn, client):
            await conn.initialize(protocol_version=acp.PROTOCOL_VERSION)
            server = schema.McpServerStdio(name='docs', command='docs-server', args=[], env=[])
            session = await conn.new_session(cwd=str(opened), mcp_servers=[server])
            response = await conn.prompt(
                session_id=session.session_id, prompt=[schema.TextContentBlock(type='text', text='Where are you?')]
            )

    assert response.stop_reason == 'end_turn'
    assert client.asked == ['pwd']
    assert client.text().splitlines()[0] == f'ran in {opened.resolve()}'
    assert (f'Rules from {opened_name}.' in instructions[0]) is trusted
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
    async with open_acp_router(workspace=tmp_path, model='test', store=store, usage_limits=UsageLimits()) as router:
        async with wire_router_v1(router) as (conn, _client):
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
    async with open_acp_router(workspace=tmp_path, model='test', store=store, usage_limits=UsageLimits()) as router:
        async with wire_router_v1(router) as (conn, _client):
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
    async with open_acp_router(workspace=tmp_path, model='test', store=store, usage_limits=UsageLimits()) as router:
        async with wire_router_v1(router) as (conn, _client):
            await conn.initialize(protocol_version=acp.PROTOCOL_VERSION)
            assert await conn.authenticate(method_id=TERMINAL_AUTH_ID) == schema.AuthenticateResponse()


@pytest.fixture
def served(monkeypatch: pytest.MonkeyPatch) -> list[AgentProtocolRouter]:
    """Each dual-stack router `pax acp` would serve on stdio, captured instead of reading this process's stdin."""
    routers: list[AgentProtocolRouter] = []

    async def run_router(router: AgentProtocolRouter, **kwargs: object) -> None:
        routers.append(router)

    monkeypatch.setattr(AgentProtocolRouter, 'run', run_router)
    return routers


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


def test_pax_acp_serves_over_stdio(run_cli: CliRunner, served: list[AgentProtocolRouter], models: list[object]) -> None:
    result = run_cli('acp')
    assert (result.returncode, result.stdout) == (0, '')
    assert len(served) == 1
    # Pax's default model, its default request limit.
    assert models == snapshot([('openai-codex:gpt-6-astra', 10000)])


def test_the_model_follows_the_flag_then_the_environment_then_your_settings(
    run_cli: CliRunner, served: list[AgentProtocolRouter], models: list[object], monkeypatch: pytest.MonkeyPatch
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
    run_cli: CliRunner, served: list[AgentProtocolRouter], logins: list[list[str]], args: list[str], target: list[str]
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
        pytest.param(
            SignInCancelled('GitHub Copilot sign-in cancelled.'),
            'GitHub Copilot sign-in cancelled.',
            id='prompt-cancelled',
        ),
        pytest.param(SignInCancelled('Sign-in stopped. Run /login to try again.'), 'Sign-in stopped.', id='reworded'),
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


def test_a_plain_login_message_ending_in_cancelled_exits_0(run_cli: CliRunner, monkeypatch: pytest.MonkeyPatch) -> None:
    """Exit status comes from `SignInCancelled`, not message wording."""

    async def login_command(args: list[str], **kwargs: object) -> str:
        return 'Signed in; previous session cancelled.'

    monkeypatch.setattr(pax_login, 'login_command', login_command)
    result = run_cli('acp', '--login')
    assert (result.returncode, result.stdout.strip(), result.stderr) == (
        0,
        'Signed in; previous session cancelled.',
        '',
    )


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

    async def run_router(router: AgentProtocolRouter, **kwargs: object) -> None:
        raise KeyboardInterrupt

    monkeypatch.setattr(AgentProtocolRouter, 'run', run_router)
    result = run_cli('acp', '-m', 'test')
    assert (result.returncode, result.stdout) == (130, '')


def test_without_a_model_acp_says_how_to_choose_one(run_cli: CliRunner, served: list[AgentProtocolRouter]) -> None:
    SettingsStore().set('model', None)
    result = run_cli('acp')
    assert result.returncode == 2
    assert 'Choose a model with -m PROVIDER:NAME' in result.stderr
    assert served == []


@pytest.mark.parametrize('source', ['saved', 'flag', 'environment'])
def test_a_fallback_chain_stops_acp_at_launch(
    run_cli: CliRunner, served: list[AgentProtocolRouter], monkeypatch: pytest.MonkeyPatch, source: str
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
def test_options_acp_cannot_take(
    run_cli: CliRunner, served: list[AgentProtocolRouter], args: list[str], error: str
) -> None:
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


async def test_initialize_advertises_embedded_context_only(tmp_path: Path) -> None:
    """`pax acp` advertises embedded context for file attachments, not model-dependent image/audio."""
    store = SettingsStore(tmp_path / 'config.db')
    async with open_acp_router(workspace=tmp_path, model='test', store=store, usage_limits=UsageLimits()) as router:
        async with wire_router_v1(router) as (conn, _client):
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

    async with open_acp_router(workspace=tmp_path, model='test', store=store, usage_limits=UsageLimits()) as router:
        async with wire_router_v1(router, ApprovingClient()) as (conn, client):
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
            await conn.prompt(session_id=session.session_id, prompt=[schema.TextContentBlock(type='text', text='hi')])

    assert resolved == ['openai@work:gpt-5.2']
    assert client.text() == 'answered by openai@work:gpt-5.2'


async def test_model_instance_does_not_advertise_saved_models(tmp_path: Path) -> None:
    """A pre-built `Model` keeps running as-is even when the settings store has saved model names."""
    store = SettingsStore(tmp_path / 'config.db')
    store.add_model(name='anthropic:claude-sonnet-4-6')

    async def stream(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[str]:
        yield 'from function model'

    model = FunctionModel(stream_function=stream)
    async with open_acp_router(workspace=tmp_path, model=model, store=store, usage_limits=UsageLimits()) as router:
        async with wire_router_v1(router, ApprovingClient()) as (conn, client):
            await conn.initialize(protocol_version=acp.PROTOCOL_VERSION)
            session = await conn.new_session(cwd=str(tmp_path), mcp_servers=[])
            assert session.config_options is None
            await conn.prompt(session_id=session.session_id, prompt=[schema.TextContentBlock(type='text', text='hi')])
    assert client.text() == 'from function model'


async def test_none_model_uses_saved_models_when_present(tmp_path: Path) -> None:
    """Without an explicit model, saved non-chain models are advertised; an empty store advertises none."""
    empty_store = SettingsStore(tmp_path / 'empty.db')
    async with open_acp_router(workspace=tmp_path, model=None, store=empty_store, usage_limits=UsageLimits()) as router:
        async with wire_router_v1(router) as (conn, _client):
            await conn.initialize(protocol_version=acp.PROTOCOL_VERSION)
            assert (await conn.new_session(cwd=str(tmp_path), mcp_servers=[])).config_options is None

    populated = SettingsStore(tmp_path / 'populated.db')
    populated.add_model(name='test')
    async with open_acp_router(workspace=tmp_path, model=None, store=populated, usage_limits=UsageLimits()) as router:
        async with wire_router_v1(router) as (conn, _client):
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
    async with open_acp_router(workspace=tmp_path, model=model, store=store, usage_limits=UsageLimits()) as router:
        async with wire_router_v1(router, ApprovingClient()) as (conn, client):
            await conn.initialize(protocol_version=acp.PROTOCOL_VERSION)
            session = await conn.new_session(cwd=str(opened), mcp_servers=[])
            await conn.prompt(
                session_id=session.session_id, prompt=[schema.TextContentBlock(type='text', text='inspect')]
            )

    starts = {
        update.tool_call_id: (update.title, update.kind, [loc.path for loc in update.locations or ()])
        for update in client.updates
        if isinstance(update, schema.ToolCallStart)
    }
    assert starts == {
        'c-shell': ('pwd', 'execute', []),
        'c-grep': ("Search 'hello' in src", 'search', [str(opened / 'src')]),
        'c-list-path': ('Find *.py in src', 'search', [str(opened / 'src')]),
        'c-list-root': ('List files', 'search', []),
        'c-read': ('Read src/app.py', 'read', [str(opened / 'src' / 'app.py')]),
    }


async def test_a_session_reads_skills_from_its_own_repository(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A session's skills come from its folder and its repository's root, never the launch folder's repository."""
    for name in ('launch', 'opened'):
        repository = tmp_path / name
        (repository / '.git').mkdir(parents=True)
        skill = repository / '.agents' / 'skills' / f'{name}-skill'
        skill.mkdir(parents=True)
        (skill / 'SKILL.md').write_text(f'---\ndescription: From {name}.\n---\n\nDo it.\n')
        (repository / 'sub').mkdir()
    monkeypatch.chdir(tmp_path / 'launch' / 'sub')
    listed: list[str] = []

    async def stream(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[str | DeltaToolCalls]:
        if (answer := _answered(messages)) is not None:
            listed.append(answer)
            yield 'done'
            return
        yield {0: DeltaToolCall(name='list_skills', json_args='{}', tool_call_id='c-skills')}

    store = SettingsStore(tmp_path / 'config.db')
    async with open_acp_router(
        workspace=tmp_path / 'launch' / 'sub',
        model=FunctionModel(stream_function=stream),
        store=store,
        usage_limits=UsageLimits(),
    ) as router:
        async with wire_router_v1(router, ApprovingClient()) as (conn, _client):
            await conn.initialize(protocol_version=acp.PROTOCOL_VERSION)
            session = await conn.new_session(cwd=str(tmp_path / 'opened' / 'sub'), mcp_servers=[])
            await conn.prompt(
                session_id=session.session_id, prompt=[schema.TextContentBlock(type='text', text='skills?')]
            )

    [answer] = listed
    assert 'opened-skill' in answer
    assert 'launch-skill' not in answer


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

        async with open_acp_router(
            workspace=tmp_path, model=FunctionModel(stream_function=stream), store=store, usage_limits=UsageLimits()
        ) as router:
            async with wire_router_v1(router, ApprovingClient()) as (conn, _client):
                await conn.initialize(protocol_version=acp.PROTOCOL_VERSION)
                session = await conn.new_session(cwd=str(opened), mcp_servers=[])
                await conn.prompt(
                    session_id=session.session_id, prompt=[schema.TextContentBlock(type='text', text='hello')]
                )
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


@pytest.mark.parametrize(
    'capabilities, terminal',
    [
        pytest.param(
            v2_schema.ClientCapabilities(
                auth=v2_schema.ClientAuthCapabilities(terminal=v2_schema.TerminalAuthCapabilities())
            ),
            True,
            id='v2-auth-terminal',
        ),
        pytest.param(
            v2_schema.ClientCapabilities(field_meta={'terminal-auth': True}),
            True,
            id='v2-meta-terminal-auth',
        ),
        pytest.param(v2_schema.ClientCapabilities(), False, id='v2-unsaid'),
        pytest.param(None, False, id='v2-none'),
    ],
)
async def test_v2_terminal_auth_is_offered_through_open_acp_router(
    tmp_path: Path, capabilities: v2_schema.ClientCapabilities | None, terminal: bool
) -> None:
    """`open_acp_router` negotiates ACP v2 and offers v2 `TerminalAuthMethod` when the client supports it."""
    store = SettingsStore(tmp_path / 'config.db')
    async with open_acp_router(workspace=tmp_path, model='test', store=store, usage_limits=UsageLimits()) as router:
        async with wire_router_v2(router) as (conn, _client):
            response = await conn.initialize(
                protocol_version=2,
                info=v2_schema.Implementation(name='delta', version='1.0.0'),
                capabilities=capabilities,
            )
            assert await conn.login(method_id=TERMINAL_AUTH_ID) == v2_schema.LoginAuthResponse()
    assert response.protocol_version == 2
    assert response.info.name == 'pax'
    methods = [method.model_dump(exclude_none=True) for method in response.auth_methods or ()]
    expected: list[dict[str, object]] = [
        {
            'method_id': TERMINAL_AUTH_ID,
            'name': 'Sign in with pax',
            'description': (
                'Runs pax --login to sign in to openai-codex or github-copilot, then exits. For an API key '
                'used as PROVIDER@PROFILE:MODEL, run pax --login PROVIDER@PROFILE in a terminal.'
            ),
            'args': ['--login'],
            'env': [],
            'type': 'terminal',
        }
    ]
    assert methods == (expected if terminal else [])


async def test_open_acp_router_serves_v1_clients_with_pax_session_config(tmp_path: Path) -> None:
    """`open_acp_router` serves v1 clients through `PaxACPAgent` with Pax's prompt capabilities and repo context."""
    folder = tmp_path / 'project'
    folder.mkdir()
    (folder / 'AGENTS.md').write_text('Trusted v1 router rule.\n')
    store = SettingsStore(tmp_path / 'config.db')
    store.set_workspace_trust(folder, trusted=True)

    seen_instructions: list[str] = []

    async def stream(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[str]:
        seen_instructions.append(info.instructions or '')
        yield 'v1 ok'

    model = FunctionModel(stream_function=stream)
    async with open_acp_router(workspace=tmp_path, model=model, store=store, usage_limits=UsageLimits()) as router:
        async with wire_router_v1(router) as (conn, client):
            init = await conn.initialize(protocol_version=1)
            session = await conn.new_session(cwd=str(folder), mcp_servers=[])
            res = await conn.prompt(
                session_id=session.session_id,
                prompt=[schema.TextContentBlock(type='text', text='hi')],
            )

    assert init.protocol_version == 1
    assert init.agent_capabilities is not None
    assert init.agent_capabilities.prompt_capabilities == schema.PromptCapabilities(embedded_context=True)
    assert res.stop_reason == 'end_turn'
    assert client.texts() == 'v1 ok'
    assert seen_instructions and 'Trusted v1 router rule.' in seen_instructions[0]


async def test_open_acp_router_serves_v2_session_config_and_closes_adapters_on_exit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """`open_acp_router` wires Pax's session config on v2 and awaits `aclose()` on exit, including under cancellation."""
    folder = tmp_path / 'project-v2'
    folder.mkdir()
    (folder / 'AGENTS.md').write_text('Trusted v2 router rule.\n')
    store = SettingsStore(tmp_path / 'config.db')
    store.set_workspace_trust(folder, trusted=True)

    seen_instructions: list[str] = []
    closed_count = 0
    orig_aclose = pax_acp.PaxACPv2Agent.aclose

    async def track_aclose(self: pax_acp.PaxACPv2Agent) -> None:
        nonlocal closed_count
        closed_count += 1
        await orig_aclose(self)

    monkeypatch.setattr(pax_acp.PaxACPv2Agent, 'aclose', track_aclose)

    async def stream(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[str]:
        seen_instructions.append(info.instructions or '')
        yield 'v2 ok'

    model = FunctionModel(stream_function=stream)
    async with open_acp_router(workspace=tmp_path, model=model, store=store, usage_limits=UsageLimits()) as router:
        async with wire_router_v2(router) as (conn, client):
            init = await conn.initialize(
                protocol_version=2,
                info=v2_schema.Implementation(name='zed', version='1.0.0'),
            )
            session = await conn.new_session(cwd=str(folder))
            await conn.prompt(
                session_id=session.session_id,
                prompt=[v2_schema.TextContentBlock(text='hi')],
            )
            idle = await client.wait_for_idle()

    assert init.protocol_version == 2
    assert idle.stop_reason == 'end_turn'
    assert client.texts() == 'v2 ok'
    assert seen_instructions and 'Trusted v2 router rule.' in seen_instructions[0]
    assert closed_count == 1

    # Also verify `open_acp_router`'s own `finally: await router.aclose()` completes under a cancelled
    # outer scope even when `router.run()` was never called.
    router_aclose_completed = False
    orig_router_aclose = ACPRouter.aclose

    async def track_router_aclose(self: ACPRouter) -> None:
        nonlocal router_aclose_completed
        await orig_router_aclose(self)
        router_aclose_completed = True

    monkeypatch.setattr(ACPRouter, 'aclose', track_router_aclose)
    with anyio.CancelScope() as scope:
        async with open_acp_router(workspace=tmp_path, model=model, store=store, usage_limits=UsageLimits()):
            scope.cancel()
    assert router_aclose_completed


async def test_pax_acp_v2_rejects_unapproved_tools_without_opening_terminals(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """`open_acp_router` handles v2 prompt receipts, permission rejections, and streams to idle without phantom terminals."""
    store = SettingsStore(tmp_path / 'config.db')
    client = V2WireClient(
        decider=lambda _req: v2_schema.RequestPermissionResponse(
            outcome=v2_schema.SelectedPermissionOutcomeVariant(option_id='reject_once')
        )
    )
    async with open_acp_router(workspace=tmp_path, model='test', store=store, usage_limits=UsageLimits()) as router:
        async with wire_router_v2(router, client) as (conn, _client):
            init = await conn.initialize(
                protocol_version=2,
                info=v2_schema.Implementation(name='delta', version='1.0.0'),
                capabilities=v2_schema.ClientCapabilities(
                    auth=v2_schema.ClientAuthCapabilities(terminal=v2_schema.TerminalAuthCapabilities())
                ),
            )
            assert init.protocol_version == 2
            assert init.info.name == 'pax'
            assert init.auth_methods and init.auth_methods[0].method_id == TERMINAL_AUTH_ID

            session = await conn.new_session(
                cwd=str(tmp_path), mcp_servers=[v2_schema.OtherMcpServer(type='custom-mcp')]
            )
            receipt = await conn.prompt(
                session_id=session.session_id,
                prompt=[v2_schema.TextContentBlock(text='hello')],
            )
            assert receipt.message_id
            idle = await client.wait_for_idle()

    assert idle.stop_reason == 'end_turn'
    assert client.permission_requests
    assert any(isinstance(u, v2_schema.RunningSessionStateUpdate) for u in client.updates)
    assert client.texts()
    assert 'The MCP servers the client offered are not connected: custom-mcp.' in capsys.readouterr().err
    # Rejected execute calls must never open a phantom terminal or stream denial text as terminal output.
    assert not any(
        isinstance(u, (v2_schema.SessionTerminalUpdate, v2_schema.SessionTerminalOutputChunk)) for u in client.updates
    )


async def test_a_client_without_capabilities_gets_no_terminal_auth() -> None:
    """The SDK passes defaults rather than `None` over the wire, so both adapters are initialized directly."""
    v1_response = await pax_acp.PaxACPAgent(Agent(TestModel())).initialize(
        protocol_version=acp.PROTOCOL_VERSION, client_capabilities=None
    )
    assert not v1_response.auth_methods
    v2_response = await pax_acp.PaxACPv2Agent(Agent(TestModel())).initialize(
        protocol_version=2,
        info=v2_schema.Implementation(name='delta', version='1.0.0'),
        capabilities=None,
    )
    assert not v2_response.auth_methods
