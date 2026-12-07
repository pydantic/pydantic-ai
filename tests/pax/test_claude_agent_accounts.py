"""`claude-agent@PROFILE`: Claude Code's own sign-in into a directory Pax keeps, and models that run on it."""

import io
import json
import os
import shlex
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path

import pytest
from rich.console import Console

from pydantic_ai.exceptions import UserError
from pydantic_ai.models.claude_agent import ClaudeAgentModel
from pydantic_ai_pax.auth import CodexAuth, login_command
from pydantic_ai_pax.config.settings_store import SettingsStore
from pydantic_ai_pax.models import claude_agent
from pydantic_ai_pax.models.accounts import accounts, login_choices, pool, sign_out
from pydantic_ai_pax.models.model_options import model_options, validate_model_options
from pydantic_ai_pax.models.model_settings import ModelSettingsForm
from pydantic_ai_pax.models.resolver import ModelResolver
from pydantic_ai_pax.paths import config_dir
from pydantic_ai_pax.ui.menus.accounts_menu import sign_out_account
from tests.pax.dialog_script import Confirm, ScriptedDialogs

CLI = '/opt/claude'


class FakeClaude:
    """Stands in for the `claude` process: records each run and answers `auth status --json`."""

    def __init__(self, *, login_code: int = 0, status: str = '{"loggedIn": true, "email": "me@work.example"}') -> None:
        self.login_code = login_code
        self.status = status
        self.runs: list[tuple[list[str], dict[str, str], bool]] = []

    def __call__(self, command: Sequence[str], env: Mapping[str, str], capture: bool) -> tuple[int, str]:
        self.runs.append((list(command), dict(env), capture))
        if command[1:] == ['auth', 'login']:
            return self.login_code, ''
        return 0, self.status


@pytest.fixture
def claude(monkeypatch: pytest.MonkeyPatch) -> FakeClaude:
    fake = FakeClaude()
    monkeypatch.setattr(claude_agent, '_execute', fake)
    monkeypatch.setattr(claude_agent, 'executable', lambda: CLI)
    return fake


def codex() -> CodexAuth:
    return CodexAuth(Console(file=io.StringIO()))


def resolver(store: SettingsStore | None = None) -> ModelResolver:
    return ModelResolver(console=Console(file=io.StringIO()), store=store)


async def test_login_runs_claude_codes_own_sign_in_in_the_profile_directory(
    tmp_path: Path, claude: FakeClaude, monkeypatch: pytest.MonkeyPatch
) -> None:
    # A login in the environment would win over the directory's, and `auth status` would report it signed in.
    monkeypatch.setenv('CLAUDE_CODE_OAUTH_TOKEN', 'sk-ant-oat-from-the-environment')
    monkeypatch.setenv('ANTHROPIC_API_KEY', 'sk-ant-from-the-environment')
    monkeypatch.setenv('ANTHROPIC_PROFILE', 'another-org')
    # Claude Code would keep the login there instead, in another profile's store.
    monkeypatch.setenv('CLAUDE_SECURESTORAGE_CONFIG_DIR', str(tmp_path / 'elsewhere'))
    store = SettingsStore(tmp_path / 'config.db')
    message = await login_command(['claude-agent@work'], codex=codex(), store=store)
    directory = config_dir() / 'claude-agent' / 'work'
    assert message == 'Signed in to claude-agent@work as me@work.example. Use claude-agent@work:MODEL.'
    [(login, login_env, login_capture), (status, status_env, status_capture)] = claude.runs
    assert (login, login_capture) == ([CLI, 'auth', 'login'], False)
    assert (status, status_capture) == ([CLI, 'auth', 'status', '--json'], True)
    assert login_env['CLAUDE_CONFIG_DIR'] == status_env['CLAUDE_CONFIG_DIR'] == str(directory)
    assert (
        login_env['CLAUDE_SECURESTORAGE_CONFIG_DIR'] == status_env['CLAUDE_SECURESTORAGE_CONFIG_DIR'] == str(directory)
    )
    assert login_env['PATH'] == os.environ['PATH']
    for env in (login_env, status_env):
        assert (env['CLAUDE_CODE_OAUTH_TOKEN'], env['ANTHROPIC_API_KEY'], env['ANTHROPIC_PROFILE']) == ('', '', '')
    assert directory.is_dir()
    [item] = accounts(store)
    assert (item.provider, item.profile, item.label, item.signed_in) == (
        'claude-agent',
        'work',
        'me@work.example',
        True,
    )
    assert item.login == 'claude-agent@work'
    assert pool(store, 'claude-agent') == [item]


async def test_login_without_an_email_still_signs_in(tmp_path: Path, claude: FakeClaude) -> None:
    claude.status = '{"loggedIn": true}'
    message = await login_command(['claude-agent@work'], codex=codex(), store=None)
    assert message == 'Signed in to claude-agent@work. Use claude-agent@work:MODEL.'


@pytest.mark.parametrize(
    ('login_code', 'status'),
    [(1, '{"loggedIn": true}'), (0, '{"loggedIn": false}'), (0, 'not json'), (0, '{}')],
    ids=['exit-code', 'not-logged-in', 'not-json', 'missing-field'],
)
async def test_a_failed_login_reports_it_and_records_nothing(
    tmp_path: Path, claude: FakeClaude, login_code: int, status: str
) -> None:
    claude.login_code, claude.status = login_code, status
    store = SettingsStore(tmp_path / 'config.db')
    with pytest.raises(UserError, match=r'did not sign in to claude-agent@work\. Run /login claude-agent@work'):
        await login_command(['claude-agent@work'], codex=codex(), store=store)
    assert accounts(store) == []
    assert not (config_dir() / 'claude-agent' / 'work').exists()


async def test_a_failed_status_check_after_the_login_exits_nonzero(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def execute(command: Sequence[str], env: Mapping[str, str], capture: bool) -> tuple[int, str]:
        return (0, '') if command[1] == 'auth' and command[2] == 'login' else (1, '')

    monkeypatch.setattr(claude_agent, '_execute', execute)
    monkeypatch.setattr(claude_agent, 'executable', lambda: CLI)
    with pytest.raises(UserError, match='did not sign in'):
        await login_command(['claude-agent@work'], codex=codex(), store=None)


async def test_login_names_follow_the_existing_profile_rules(claude: FakeClaude) -> None:
    with pytest.raises(ValueError, match='Profile'):
        await login_command(['claude-agent@Bad/Name'], codex=codex())
    with pytest.raises(ValueError, match=r'claude-agent@\* means every'):
        await login_command(['claude-agent@*'], codex=codex())
    with pytest.raises(ValueError, match='your own Claude Code login by default'):
        await login_command(['claude-agent'], codex=codex())
    with pytest.raises(ValueError, match='your own Claude Code login by default'):
        await login_command(['claude-agent@default'], codex=codex())
    assert claude.runs == []


async def test_login_from_a_menu_asks_for_the_terminal(claude: FakeClaude) -> None:
    class Dialogs:  # Never asked: Claude Code needs the terminal.
        pass

    with pytest.raises(ValueError, match=r'Sign in to claude-agent@work in the terminal: /login claude-agent@work\.'):
        await login_command(['claude-agent@work'], codex=codex(), dialogs=Dialogs())  # pyright: ignore[reportArgumentType]
    assert claude.runs == []


def test_executable_prefers_the_bundled_cli(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    bundled = Path(__import__('claude_agent_sdk').__file__).parent / '_bundled' / 'claude'
    assert claude_agent.executable() == (str(bundled) if bundled.is_file() else claude_agent.executable())

    def not_a_file(self: Path) -> bool:
        return False

    def found(name: str) -> str | None:
        return '/usr/bin/claude'

    def not_found(name: str) -> str | None:
        return None

    monkeypatch.setattr(Path, 'is_file', not_a_file)
    monkeypatch.setattr(claude_agent.shutil, 'which', found)
    assert claude_agent.executable() == '/usr/bin/claude'
    monkeypatch.setattr(claude_agent.shutil, 'which', not_found)
    with pytest.raises(UserError, match='Claude Code was not found'):
        claude_agent.executable()


def test_windows_looks_for_claude_exe_only_in_absolute_path_entries(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # `shutil.which` would search the working directory first on Windows, where a checkout could plant one.
    planted, installed = tmp_path / 'checkout', tmp_path / 'bin'
    for directory in (planted, installed):
        directory.mkdir()
        (directory / 'claude.exe').touch()
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(claude_agent.os, 'name', 'nt')
    monkeypatch.setenv('PATH', os.pathsep.join(['checkout', str(installed)]))
    assert claude_agent._on_path() == os.path.join(installed, 'claude.exe')  # pyright: ignore[reportPrivateUsage]
    monkeypatch.setenv('PATH', 'checkout')
    assert claude_agent._on_path() is None  # pyright: ignore[reportPrivateUsage]


def test_the_logout_command_quotes_the_directory(monkeypatch: pytest.MonkeyPatch) -> None:
    def profile_dir(profile: str) -> Path:
        return Path('/home/me/My Config') / profile

    monkeypatch.setattr(claude_agent, 'profile_dir', profile_dir)
    assert (
        "run `CLAUDE_CONFIG_DIR='/home/me/My Config/work' "
        "CLAUDE_SECURESTORAGE_CONFIG_DIR='/home/me/My Config/work' claude auth logout`."
    ) in claude_agent.sign_out_message('work')


async def test_signing_out_from_the_menu_says_the_sign_in_stays(tmp_path: Path, claude: FakeClaude) -> None:
    store = SettingsStore(tmp_path / 'config.db')
    await login_command(['claude-agent@work'], codex=codex(), store=store)
    [item] = accounts(store)
    dialogs = ScriptedDialogs([Confirm(yes=True)])
    message = await sign_out_account(store, item, dialogs)
    assert (
        dialogs.asked[0].description
        == 'Removes it from the list. The sign-in itself stays; Pax then says how to end it.'
    )
    assert message.startswith('Removed claude-agent@work from the list.')


def test_execute_runs_the_command_with_the_given_environment() -> None:
    code, output = claude_agent._execute(  # pyright: ignore[reportPrivateUsage]
        ['true'], {'PATH': os.environ['PATH']}, True
    )
    assert (code, output) == (0, '')


async def test_a_profile_model_runs_on_the_profile_directory(tmp_path: Path) -> None:
    directory = config_dir() / 'claude-agent' / 'work'
    directory.mkdir(parents=True)
    model = await resolver().resolve('claude-agent@work:claude-opus-5-5')
    assert isinstance(model, ClaudeAgentModel)
    assert model.model_name == 'claude-opus-5-5'
    assert model._provider._sessions.options.config_dir == directory  # pyright: ignore[reportPrivateUsage,reportAttributeAccessIssue,reportUnknownMemberType]
    again = await resolver().resolve('claude-agent@work:claude-sonnet-5-5')
    assert again._provider is model._provider  # pyright: ignore[reportPrivateUsage,reportAttributeAccessIssue,reportUnknownMemberType]


async def test_a_profile_that_never_signed_in_says_how() -> None:
    with pytest.raises(UserError, match=r'claude-agent@work is not signed in\. Run /login claude-agent@work\.'):
        await resolver().resolve('claude-agent@work:claude-opus-5-5')


async def test_the_default_account_keeps_claude_codes_own_login() -> None:
    assert await resolver().resolve('claude-agent:claude-opus-5-5') == 'claude-agent:claude-opus-5-5'
    assert await resolver().resolve('claude-agent@default:claude-opus-5-5') == 'claude-agent:claude-opus-5-5'


async def test_claude_agent_accounts_run_only_when_named(tmp_path: Path, claude: FakeClaude) -> None:
    store = SettingsStore(tmp_path / 'config.db')
    for profile in ('work', 'home'):
        await login_command([f'claude-agent@{profile}'], codex=codex(), store=store)
    pooling = ModelResolver(console=Console(file=io.StringIO()), store=store, pool_accounts=lambda: True)
    assert await pooling.resolve('claude-agent:claude-opus-5-5') == 'claude-agent:claude-opus-5-5'
    with pytest.raises(
        UserError, match=r'claude-agent accounts are used one at a time: name one, as claude-agent@PROFILE\.'
    ):
        await pooling.resolve('claude-agent@*:claude-opus-5-5')


def test_the_claude_code_mcp_servers_setting_is_offered_for_claude_agent_models_only() -> None:
    form = ModelSettingsForm(claude_agent_inherit_mcp_servers=True)
    assert form.to_model_settings() == {'claude_agent_inherit_mcp_servers': True}
    assert ModelSettingsForm().to_model_settings() is None
    assert 'claude_agent_inherit_mcp_servers' in model_options(model='claude-agent@work:claude-opus-5-5')
    assert 'claude_agent_inherit_mcp_servers' not in model_options(model='anthropic:claude-opus-5-5')
    with pytest.raises(ValueError, match='claude_agent_inherit_mcp_servers is not supported'):
        validate_model_options(model='anthropic:claude-opus-5-5', form=form)


def test_adding_an_account_offers_claude_agent_with_a_name(tmp_path: Path) -> None:
    [choice] = [choice for choice in login_choices({}) if choice.login == 'claude-agent']
    assert (choice.provider, choice.kind, choice.profiles, choice.has_default) == (
        'claude-agent',
        'claude code',
        True,
        False,
    )


async def test_signing_out_only_forgets_the_account(tmp_path: Path, claude: FakeClaude) -> None:
    store = SettingsStore(tmp_path / 'config.db')
    await login_command(['claude-agent@work'], codex=codex(), store=store)
    [item] = accounts(store)
    message = sign_out(store, item)
    directory = config_dir() / 'claude-agent' / 'work'
    assert message.startswith('Removed claude-agent@work from the list.')
    quoted = shlex.quote(str(directory))
    assert f'CLAUDE_CONFIG_DIR={quoted} CLAUDE_SECURESTORAGE_CONFIG_DIR={quoted} claude auth logout' in message
    assert accounts(store) == []
    assert directory.is_dir()


def test_the_status_reply_is_all_pax_reads() -> None:
    status = claude_agent._Status.model_validate_json(  # pyright: ignore[reportPrivateUsage]
        json.dumps({'loggedIn': True, 'email': 'a@b.c', 'orgName': 'x'})
    )
    assert (status.logged_in, status.email) == (True, 'a@b.c')


@pytest.mark.parametrize('module', ['claude_agent_sdk', 'pydantic_ai.providers.claude_agent'])
async def test_a_missing_extra_says_how_to_install_it(monkeypatch: pytest.MonkeyPatch, module: str) -> None:
    monkeypatch.setitem(sys.modules, module, None)
    claude_agent._provider.cache_clear()  # pyright: ignore[reportPrivateUsage]
    (config_dir() / 'claude-agent' / 'work').mkdir(parents=True)
    if module == 'claude_agent_sdk':
        with pytest.raises(UserError, match=r'pydantic-ai-pax\[claude-agent\]'):
            await login_command(['claude-agent@work'], codex=codex())
    else:
        with pytest.raises(UserError, match=r'pydantic-ai-pax\[claude-agent\]'):
            await resolver().resolve('claude-agent@work:claude-opus-5-5')
    claude_agent._provider.cache_clear()  # pyright: ignore[reportPrivateUsage]


async def test_a_missing_model_module_says_how_to_install_it(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(sys.modules, 'pydantic_ai.models.claude_agent', None)
    (config_dir() / 'claude-agent' / 'work').mkdir(parents=True)
    with pytest.raises(UserError, match=r'pydantic-ai-pax\[claude-agent\]'):
        await resolver().resolve('claude-agent@work:claude-opus-5-5')
