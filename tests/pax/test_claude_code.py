"""`/login claude-agent`: Claude Code's own sign-in, through the bundled `claude` executable.

Not VCR tests: these drive a fake `claude` and pure local helpers, and make no model request.
"""

import asyncio
import io
import json
import os
import queue
import subprocess
import sys
import threading
from collections.abc import Awaitable, Callable, Iterator, Mapping
from functools import partial
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import Literal, TypeVar, TypeVarTuple, cast

import pytest
from anyio import to_thread
from rich.console import Console
from termflow.tui import MenuItem

from pydantic_ai.exceptions import UserError
from pydantic_ai.models import known_model_names
from pydantic_ai_pax.auth import CodexAuth, login_command
from pydantic_ai_pax.config.settings_store import SettingsStore, StoredAccount
from pydantic_ai_pax.models import SignInCancelled, claude_code
from pydantic_ai_pax.models.accounts import accounts, sign_out
from pydantic_ai_pax.models.model_catalog import CLAUDE_AGENT_MODELS
from pydantic_ai_pax.ui.menus.accounts_menu import AccountsMenu, account_key, accounts_settings_menu
from tests._timeouts import READINESS_WAIT_TIMEOUT
from tests.conftest import try_import
from tests.pax.dialog_script import Back, Confirm, Finish, Pick, ScriptedDialogs

ADDED = f'Added {len(CLAUDE_AGENT_MODELS)} Claude Code models.'
LINK = 'https://claude.com/cai/oauth/authorize?code=true&state=x'
STATE = '{"email": "user@example.com", "subscriptionType": "max"}'
REAL_CLAUDE = f"""
import sys
from pathlib import Path

state = Path(__file__).with_name('state.json')
if sys.argv[1:3] == ['auth', 'status']:
    print(state.read_text() if state.exists() else '{{}}')
    sys.exit(0 if state.exists() else 1)
print("If the browser didn't open, visit: {LINK}")
print('Paste code here if prompted > ', end='', flush=True)
if sys.stdin.readline().strip() != 'good-code':
    print('Invalid code')
    sys.exit(1)
state.write_text('{STATE[:-1]}, "loggedIn": true}}')
"""


def real_claude(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, *, calls: list[str] | None = None) -> None:
    """A `claude` child process, for what only real pipes and exit codes show. Its test needs the `subprocess` mark."""
    calls = [] if calls is None else calls
    script = tmp_path / 'claude.py'
    script.write_text(REAL_CLAUDE)
    for name in [name for name in os.environ if name.startswith('COVERAGE_')]:
        monkeypatch.delenv(name)  # pragma: lax no cover

    def command() -> list[str]:
        calls.append('claude_command')
        return [sys.executable, str(script)]

    async def ensure_sdk(console: Console) -> None:
        calls.append('ensure_sdk')

    monkeypatch.setattr(claude_code, 'claude_command', command)
    monkeypatch.setattr(claude_code, 'ensure_sdk', ensure_sdk)


ThreadResult = TypeVar('ThreadResult')
ThreadArgs = TypeVarTuple('ThreadArgs')
Login = Literal['code', 'browser', 'no-link']
"""How `FakeLogin` ends: once `good-code` is pasted, by itself as the browser finishes, or with no link."""


class FakeLogin:
    """`claude auth login` in this process, as the `Popen` and both pipes Pax holds."""

    def __init__(self, state: Path, *, login: Login) -> None:
        self.stdin = self.stdout = self
        self.returncode: int | None = None
        self._state = state
        self._lines: queue.Queue[str | None] = queue.Queue()
        self._exited = threading.Event()
        if login == 'no-link':
            self._exit(1, 'no link here')
            return
        self._lines.put(f"If the browser didn't open, visit: {LINK}\n")
        if login == 'browser':
            self.write('good-code')

    def _exit(self, code: int, line: str) -> None:
        self.returncode = code
        self._lines.put(f'{line}\n')
        self._lines.put(None)
        self._exited.set()

    def write(self, text: str) -> None:
        assert text.strip() == 'good-code'
        self._state.parent.mkdir(parents=True, exist_ok=True)
        self._state.write_text(STATE)
        self._exit(0, 'Login successful.')

    def flush(self) -> None:
        pass

    def close(self) -> None:
        pass

    def __enter__(self) -> 'FakeLogin':
        return self

    def __exit__(self, *args: object) -> None:
        pass

    def __iter__(self) -> Iterator[str]:
        while (line := self._lines.get()) is not None:
            yield line

    def poll(self) -> int | None:
        return self.returncode

    def terminate(self) -> None:
        self._exit(-15, 'Terminated')

    def wait(self, timeout: float | None = None) -> int | None:
        self._exited.wait()
        return self.returncode


def fake_claude(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, *, login: Login = 'code', logout_fails: bool = False
) -> None:
    """`claude` in this process, keeping its login in `state.json` in its configuration directory."""

    def state(env: Mapping[str, str]) -> Path:
        return Path(env.get('CLAUDE_CONFIG_DIR') or tmp_path) / 'state.json'

    def run(command: list[str], *, env: Mapping[str, str], **kwargs: object) -> subprocess.CompletedProcess[str]:
        file = state(env)
        if command[1:3] == ['auth', 'logout']:
            if logout_fails:
                return subprocess.CompletedProcess(command, 1, 'cannot log out\n', '')
            file.unlink()
            return subprocess.CompletedProcess(command, 0, 'Logged out.\n', '')
        assert command[1:] == ['auth', 'status', '--json']
        if not file.exists():
            return subprocess.CompletedProcess(command, 1, '{"loggedIn": false, "authMethod": "none"}', '')
        answer = {'loggedIn': True, 'authMethod': 'claude.ai', **json.loads(file.read_text())}
        return subprocess.CompletedProcess(command, 0, json.dumps(answer), '')

    def popen(command: list[str], *, env: Mapping[str, str], **kwargs: object) -> FakeLogin:
        assert command[1:] == ['auth', 'login']
        return FakeLogin(state(env), login=login)

    monkeypatch.setattr(claude_code, 'subprocess', SimpleNamespace(**{**vars(subprocess), 'run': run, 'Popen': popen}))
    monkeypatch.setattr(claude_code, 'claude_command', lambda: ['claude'])
    monkeypatch.setattr(claude_code, 'sdk_installed', lambda: True)


def no_program(name: str) -> str | None:
    # Only Windows asks `windows_program`.
    return None  # pragma: lax no cover


def which_claude(name: str) -> str:
    return '/bin/claude'


def no_which(name: str) -> str | None:
    return None


def not_a_file(self: Path) -> bool:
    return False


def always_a_file(self: Path) -> bool:
    return True


def returning_run(**fields: object) -> Callable[..., object]:
    def run(*args: object, **kwargs: object) -> object:
        return SimpleNamespace(**fields)

    return run


def failing_run(error: BaseException) -> Callable[..., object]:
    def run(*args: object, **kwargs: object) -> object:
        raise error

    return run


def pasted(values: list[str | None]) -> Callable[..., Awaitable[str | None]]:
    async def read_line(prompt: str, *, console: Console, hidden: bool = False) -> str | None:
        assert hidden
        if not values:
            await asyncio.Event().wait()  # Wait for the browser or the process ending.
            raise AssertionError('unreachable')  # pragma: no cover
        return values.pop(0)

    return read_line


@pytest.mark.subprocess(reason='`claude auth login` reads a pasted code from a real pipe and exits')
async def test_login_shows_the_link_and_takes_a_pasted_code(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[str] = []
    real_claude(tmp_path, monkeypatch, calls=calls)
    monkeypatch.setattr(claude_code.line_input, 'read_line', pasted(['', 'good-code']))
    output = io.StringIO()
    message = await claude_code.login(console=Console(file=output))
    assert calls[:2] == ['ensure_sdk', 'claude_command'], 'the SDK is installed before Claude Code starts'
    assert message == 'Claude Code connected (user@example.com max). Use claude-agent:MODEL.'
    assert LINK in output.getvalue()
    assert 'over SSH' in output.getvalue()
    assert 'good-code' not in output.getvalue()
    assert (await to_thread.run_sync(claude_code.status)).logged_in


async def test_a_profile_signs_in_to_its_own_claude_code_config_dir(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv('XDG_CONFIG_HOME', str(tmp_path))
    monkeypatch.setattr(claude_code.line_input, 'read_line', pasted(['good-code']))
    fake_claude(tmp_path, monkeypatch)
    message = await claude_code.login(console=Console(file=io.StringIO()), account='claude-agent@work')
    assert message == 'Claude Code profile work connected (user@example.com max). Use claude-agent@work:MODEL.'
    assert (await to_thread.run_sync(partial(claude_code.status, 'work'))).logged_in
    assert not (await to_thread.run_sync(claude_code.status)).logged_in
    assert claude_code.profile_config_dir('work') == tmp_path / 'pydantic-ai-pax' / 'claude-agent' / 'work'


async def test_a_cancelled_paste_signs_nothing_in(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    fake_claude(tmp_path, monkeypatch)
    monkeypatch.setattr(claude_code.line_input, 'read_line', pasted([None]))
    message = await claude_code.login(console=Console(file=io.StringIO()))
    assert message == claude_code.CANCELLED
    assert isinstance(message, SignInCancelled)
    assert not (await to_thread.run_sync(claude_code.status)).logged_in


@pytest.mark.parametrize('path', ['cancel', 'timeout'])
async def test_login_does_not_wait_for_the_thread_waiting_on_claude(
    path: Literal['cancel', 'timeout'], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Since `anyio` 4.17.0 a cancelled `run_sync` waits for its thread unless `abandon_on_cancel=True`.

    Not a VCR test: it talks to `claude`, not a provider, and stands in for an `anyio` version newer than the lock's.
    """
    fake_claude(tmp_path, monkeypatch)
    running: list[claude_code.RunningLogin] = []
    start_login = claude_code.start_login
    waiting = asyncio.Event()
    abandoned_on_cancel: list[bool] = []

    def start(profile: str | None) -> claude_code.RunningLogin:
        running.append(start_login(profile))
        return running[-1]

    async def run_sync(
        func: Callable[[*ThreadArgs], ThreadResult],
        *args: *ThreadArgs,
        abandon_on_cancel: bool = False,
    ) -> ThreadResult:
        if not any(func == login.process.wait for login in running):
            return await to_thread.run_sync(func, *args, abandon_on_cancel=abandon_on_cancel)
        waiting.set()
        try:
            return await to_thread.run_sync(func, *args, abandon_on_cancel=True)
        except asyncio.CancelledError:
            # Without `abandon_on_cancel`, 4.17.0 would wait here for a thread that only `login` can end afterwards.
            # Record that instead of waiting, so a regression fails at once.
            abandoned_on_cancel.append(abandon_on_cancel)
            raise

    async def read_line(prompt: str, *, console: Console, hidden: bool = False) -> str | None:
        await waiting.wait()
        if path == 'timeout':
            await asyncio.Event().wait()
        return None

    monkeypatch.setattr(claude_code, 'start_login', start)
    monkeypatch.setattr(claude_code, 'to_thread', SimpleNamespace(run_sync=run_sync))
    monkeypatch.setattr(claude_code.line_input, 'read_line', read_line)
    if path == 'timeout':
        monkeypatch.setattr(claude_code, 'LOGIN_TIMEOUT', 0)
        with pytest.raises(UserError, match='Claude Code login timed out'):
            await claude_code.login(console=Console(file=io.StringIO()))
    else:
        assert await claude_code.login(console=Console(file=io.StringIO())) == claude_code.CANCELLED
    assert abandoned_on_cancel == [True]


@pytest.mark.subprocess(reason='`claude auth login` reads a pasted code from a real pipe and exits')
async def test_a_rejected_code_fails_the_login(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    real_claude(tmp_path, monkeypatch)
    monkeypatch.setattr(claude_code.line_input, 'read_line', pasted(['wrong-code']))
    with pytest.raises(UserError, match='Invalid code'):
        await claude_code.login(console=Console(file=io.StringIO()))
    assert not (await to_thread.run_sync(claude_code.status)).logged_in


@pytest.mark.parametrize(
    ('name', 'profile', 'prefix'),
    [('claude-agent', None, 'claude-agent:'), ('claude-agent@work', 'work', 'claude-agent@work:')],
)
async def test_login_command_records_and_saves_the_claude_code_models(
    name: str, profile: str | None, prefix: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake_claude(tmp_path, monkeypatch)
    monkeypatch.setattr(claude_code.line_input, 'read_line', pasted(['good-code']))
    store = SettingsStore(tmp_path / 'config.db')
    auth = CodexAuth(Console(file=io.StringIO()))
    message = await login_command([name], codex=auth, store=store)
    who = 'Claude Code' if profile is None else f'Claude Code profile {profile}'
    assert message == f'{who} connected (user@example.com max). Use {prefix}MODEL. {ADDED}'
    assert sorted(store.models()) == sorted(prefix + name.partition(':')[2] for name in CLAUDE_AGENT_MODELS)
    assert [(row.plugin_login, row.profile) for row in store.accounts()] == [('claude-agent', profile)]


async def test_the_first_login_uses_the_claude_code_login_already_there(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake_claude(tmp_path, monkeypatch)
    (tmp_path / 'state.json').write_text('{"email": "mine@example.com"}')
    monkeypatch.setattr(claude_code.line_input, 'read_line', pasted(['good-code']))
    store = SettingsStore(tmp_path / 'config.db')
    auth = CodexAuth(Console(file=io.StringIO()))
    assert await login_command(['claude-agent'], codex=auth, store=store) == (
        'Claude Code connected (mine@example.com). Use claude-agent:MODEL. '
        f'Run /login claude-agent again to switch accounts. {ADDED}'
    )
    message = await login_command(['claude-agent'], codex=auth, store=store)
    assert message.startswith('Claude Code connected (user@example.com max).')


async def test_the_first_login_signs_in_when_the_login_already_there_cannot_be_read(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake_claude(tmp_path, monkeypatch, login='browser')
    monkeypatch.setattr(claude_code.line_input, 'read_line', pasted([]))
    status = claude_code.status
    failures = [UserError('unreadable')]

    def unreadable_once(profile: str | None = None) -> claude_code.AuthStatus:
        if failures:
            raise failures.pop()
        return status(profile)

    monkeypatch.setattr(claude_code, 'status', unreadable_once)
    message = await claude_code.login(console=Console(file=io.StringIO()), reuse=True)
    assert message == 'Claude Code connected (user@example.com max). Use claude-agent:MODEL.'
    assert failures == []


def test_claude_agent_offers_cores_anthropic_models() -> None:
    anthropic = [name.partition(':')[2] for name in known_model_names() if name.startswith('anthropic:')]
    assert anthropic
    assert [name.partition(':')[2] for name in CLAUDE_AGENT_MODELS] == anthropic
    assert {name.partition(':')[0] for name in CLAUDE_AGENT_MODELS} == {'claude-agent'}


def test_the_default_model_is_the_newest_fable_or_opus() -> None:
    newer_opus = ['claude-agent:claude-opus-5-5', 'claude-agent:claude-fable-5-2', 'claude-agent:claude-sonnet-6']
    assert claude_code.default_model(newer_opus) == 'claude-agent:claude-opus-5-5'
    newer_fable = ['claude-agent:claude-fable-5-2', 'claude-agent:claude-opus-4-8']
    assert claude_code.default_model(newer_fable) == 'claude-agent:claude-fable-5-2'
    others = ['claude-agent:claude-sonnet-4-6', 'claude-agent:claude-haiku-5-5']
    assert claude_code.default_model(others) == 'claude-agent:claude-haiku-5-5'


async def test_login_selects_the_latest_model_when_none_is_chosen(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake_claude(tmp_path, monkeypatch)
    monkeypatch.setattr(claude_code.line_input, 'read_line', pasted(['good-code']))
    store = SettingsStore(tmp_path / 'config.db')
    auth = CodexAuth(Console(file=io.StringIO()))
    picked: list[str] = []

    def select_default(model: str) -> bool:
        picked.append(model)
        return True

    message = await login_command(['claude-agent'], codex=auth, store=store, select_default=select_default)
    preferred = claude_code.default_model(CLAUDE_AGENT_MODELS)
    assert message == (
        f'Claude Code connected (user@example.com max). Use claude-agent:MODEL. {ADDED} Selected {preferred}.'
    )
    assert picked == [preferred]


def test_logout_signs_claude_code_out(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    fake_claude(tmp_path, monkeypatch)
    assert not claude_code.status().logged_in
    script = tmp_path / 'state.json'
    script.write_text(json.dumps({'email': 'user@example.com'}))
    assert claude_code.status().logged_in
    assert claude_code.logout() == 'Signed out of Claude Code.'
    assert not claude_code.status().logged_in


def test_claude_code_is_not_installed_says_how(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(sys.modules, 'claude_agent_sdk', None)
    monkeypatch.setattr(claude_code, 'windows_program', no_program)
    monkeypatch.setattr(claude_code, 'absolute_program', no_which)
    monkeypatch.setattr(Path, 'is_file', not_a_file)
    with pytest.raises(UserError, match=r'Run /login claude-agent to install .* or install Claude Code itself'):
        claude_code.claude_command()


def test_a_profile_keeps_other_sign_ins_out_of_claude_codes_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv('ANTHROPIC_API_KEY', 'sk-test')
    monkeypatch.setenv('CLAUDE_CODE_USE_BEDROCK', '1')
    monkeypatch.setenv('ANTHROPIC_UNIX_SOCKET', '/tmp/anthropic.sock')
    env = claude_code.claude_environment()
    assert 'ANTHROPIC_API_KEY' not in env
    assert 'CLAUDE_CODE_USE_BEDROCK' not in env
    assert 'ANTHROPIC_UNIX_SOCKET' not in env
    profile_env = claude_code.claude_environment('work')
    assert 'ANTHROPIC_API_KEY' not in profile_env
    assert 'CLAUDE_CODE_USE_BEDROCK' not in profile_env
    assert 'ANTHROPIC_UNIX_SOCKET' not in profile_env
    assert profile_env['CLAUDE_CONFIG_DIR'] == str(claude_code.profile_config_dir('work'))


def test_other_login_blanks_what_core_blanks() -> None:
    """Core's `_ENV` blanks every variable it overrides with an empty string; Pax removes the same ones."""
    with try_import() as sdk_available:
        from pydantic_ai.providers._claude_agent_sessions import _ENV  # pyright: ignore[reportPrivateUsage]
    if not sdk_available():
        pytest.skip('Claude Agent SDK not installed')  # pragma: lax no cover
    # Only a job with the Claude Agent SDK installed gets here, and a pull request's CI can skip that job.
    core = {name for name, value in _ENV.items() if value == ''}  # pragma: lax no cover
    assert set(claude_code._OTHER_LOGIN) == core  # pyright: ignore[reportPrivateUsage]  # pragma: lax no cover


def test_add_sdk_path_puts_sdk_dir_last_once(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(claude_code, 'sdk_dir', lambda: tmp_path / 'site-packages')
    monkeypatch.setattr(sys, 'path', [*sys.path])
    claude_code.add_sdk_path()
    claude_code.add_sdk_path()
    assert sys.path[-1] == str(tmp_path / 'site-packages')
    assert sys.path.count(str(tmp_path / 'site-packages')) == 1


def test_install_command_prefers_uv(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(claude_code, 'sdk_dir', lambda: Path('pax') / 'sdk')
    monkeypatch.setattr('pydantic_ai_pax.cli.self_update.find_uv', lambda: '/usr/bin/uv')
    assert claude_code.install_command() == [
        '/usr/bin/uv',
        'pip',
        'install',
        '--no-config',
        '--python',
        sys.executable,
        '--no-deps',
        '--target',
        str(Path('pax') / 'sdk'),
    ]
    monkeypatch.setattr('pydantic_ai_pax.cli.self_update.find_uv', lambda: None)
    assert claude_code.install_command() == [
        sys.executable,
        '-I',
        '-m',
        'pip',
        'install',
        '--isolated',
        '--upgrade',
        '--no-deps',
        '--target',
        str(Path('pax') / 'sdk'),
    ]


class FakeDistribution:
    def __init__(self, version: str = '1.0', requires: list[str] | None = None) -> None:
        self.version = version
        self.requires = requires or []


def _distributions(monkeypatch: pytest.MonkeyPatch, found: dict[str, FakeDistribution]) -> None:
    def requires(name: str) -> list[str]:
        return [
            'anthropic>=1.15.0,<3; extra == "claude-agent"',
            'claude-agent-sdk>=0.2.185,<0.3; extra == "claude-agent"',
            'mcp>=2.0.0,<3; extra == "claude-agent"',
            'genai-prices; extra == "groq"',
            'pydantic>=2',
        ]

    monkeypatch.setattr(claude_code.importlib.metadata, 'requires', requires)

    def distribution(name: str) -> FakeDistribution:
        if name not in found:
            raise claude_code.importlib.metadata.PackageNotFoundError(name)
        return found[name]

    monkeypatch.setattr(claude_code.importlib.metadata, 'distribution', distribution)


def test_sdk_requirements_are_what_this_python_lacks(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(claude_code, 'sdk_dir', lambda: tmp_path / 'site-packages')
    monkeypatch.setattr(sys, 'path', [*sys.path])
    _distributions(
        monkeypatch,
        {
            'anthropic': FakeDistribution('1.15.0', ['typing-extensions>=4']),
            'mcp': FakeDistribution('3.0.0'),
            'typing-extensions': FakeDistribution('4.15.0'),
        },
    )
    missing = claude_code.sdk_requirements()
    assert sorted(missing) == ['claude-agent-sdk<0.3,>=0.2.185', 'mcp<3,>=2.0.0']


def test_sdk_requirements_follows_what_is_installed_to_what_it_needs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(claude_code, 'sdk_dir', lambda: tmp_path / 'site-packages')
    monkeypatch.setattr(sys, 'path', [*sys.path])
    _distributions(
        monkeypatch,
        {
            'anthropic': FakeDistribution('1.15.0'),
            'claude-agent-sdk': FakeDistribution('0.2.185', ['mcp>=2.0.0', 'sniffio', 'mcp>=2.0.0']),
            'mcp': FakeDistribution(
                '2.0.0', ['typing-extensions>=4; python_version >= "3.0"', 'pytest; extra == "dev"']
            ),
            'typing-extensions': FakeDistribution('4.15.0'),
        },
    )
    assert claude_code.sdk_requirements() == ['sniffio']


def test_a_sdk_pax_installed_counts_only_for_the_pydantic_ai_slim_it_was_installed_for(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    site_packages = tmp_path / 'claude-agent' / 'site-packages'
    file = site_packages / 'claude_agent_sdk' / '__init__.py'
    file.parent.mkdir(parents=True)
    file.write_text('', encoding='utf-8')
    module = ModuleType('claude_agent_sdk')
    module.__file__ = str(file)
    monkeypatch.setitem(sys.modules, 'claude_agent_sdk', module)
    monkeypatch.setitem(sys.modules, 'pydantic_ai.models.claude_agent', ModuleType('pydantic_ai.models.claude_agent'))
    monkeypatch.setattr(sys, 'path', [*sys.path])
    monkeypatch.setattr(claude_code, 'sdk_dir', lambda: site_packages)

    monkeypatch.setattr(claude_code, 'sdk_requirements', lambda: ['claude-agent-sdk>=0.2.185,<0.3'])
    assert claude_code.sdk_installed() is False
    monkeypatch.setattr(claude_code, 'sdk_requirements', lambda: list[str]())
    assert claude_code.sdk_installed() is True
    monkeypatch.setitem(sys.modules, 'claude_agent_sdk', ModuleType('claude_agent_sdk'))
    assert claude_code.sdk_installed() is True


async def test_ensure_sdk_installs_it_when_missing(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(claude_code, 'sdk_dir', lambda: tmp_path / 'claude-agent' / 'site-packages')
    installed = iter([False, True])
    monkeypatch.setattr(claude_code, 'sdk_installed', lambda: next(installed))
    missing = iter([['claude-agent-sdk>=0.2.185,<0.3'], []])
    monkeypatch.setattr(claude_code, 'sdk_requirements', lambda: next(missing))
    monkeypatch.setattr(claude_code, 'install_command', lambda: ['uv', 'pip', 'install'])
    calls: list[list[str]] = []

    def run(command: list[str], **kwargs: object) -> object:
        calls.append(command)
        return SimpleNamespace(returncode=0, stdout='', stderr='')

    monkeypatch.setattr(claude_code.subprocess, 'run', run)
    output = io.StringIO()
    await claude_code.ensure_sdk(Console(file=output))
    assert calls == [['uv', 'pip', 'install', 'claude-agent-sdk>=0.2.185,<0.3']]
    assert 'Installing the Claude Agent SDK' in output.getvalue()


async def test_ensure_sdk_reinstalls_an_sdk_installed_for_another_pydantic_ai_slim(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    site_packages = tmp_path / 'claude-agent' / 'site-packages'
    file = site_packages / 'claude_agent_sdk' / '__init__.py'
    file.parent.mkdir(parents=True)
    file.write_text('', encoding='utf-8')
    module = ModuleType('claude_agent_sdk')
    module.__file__ = str(file)
    monkeypatch.setitem(sys.modules, 'claude_agent_sdk', module)
    monkeypatch.setitem(sys.modules, 'pydantic_ai.models.claude_agent', ModuleType('pydantic_ai.models.claude_agent'))
    monkeypatch.setattr(sys, 'path', [*sys.path])
    monkeypatch.setattr(claude_code, 'sdk_dir', lambda: site_packages)
    found = {
        'anthropic': FakeDistribution('1.15.0'),
        'mcp': FakeDistribution('2.0.0'),
        'claude-agent-sdk': FakeDistribution('0.2.184'),
    }
    _distributions(monkeypatch, found)
    monkeypatch.setattr(claude_code, 'install_command', lambda: ['uv', 'pip', 'install', '--no-deps'])

    def run(command: list[str], **kwargs: object) -> object:
        assert command == ['uv', 'pip', 'install', '--no-deps', 'claude-agent-sdk<0.3,>=0.2.185']
        found['claude-agent-sdk'] = FakeDistribution('0.2.185')
        return SimpleNamespace(returncode=0, stdout='', stderr='')

    monkeypatch.setattr(claude_code.subprocess, 'run', run)
    with pytest.raises(UserError, match='Restart Pax'):
        await claude_code.ensure_sdk(Console(file=io.StringIO()))
    assert found['claude-agent-sdk'].version == '0.2.185'


def test_install_sdk_says_when_the_environment_s_own_sdk_shadows_the_folder(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(claude_code, 'sdk_dir', lambda: tmp_path / 'claude-agent' / 'site-packages')
    monkeypatch.setattr(claude_code, 'sdk_requirements', lambda: ['claude-agent-sdk>=0.2.185,<0.3'])
    monkeypatch.setattr(claude_code, 'install_command', lambda: ['uv', 'pip', 'install'])
    monkeypatch.setattr(claude_code.subprocess, 'run', returning_run(returncode=0, stdout='', stderr=''))
    with pytest.raises(UserError, match=r'does not match.*uv pip install --upgrade .*claude-agent-sdk'):
        claude_code.install_sdk()


async def test_a_failed_install_says_how_to_do_it_by_hand(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(claude_code, 'sdk_dir', lambda: tmp_path / 'claude-agent' / 'site-packages')
    monkeypatch.setattr(claude_code, 'sdk_installed', lambda: False)
    monkeypatch.setattr(claude_code, 'sdk_requirements', lambda: ['claude-agent-sdk>=0.2.185,<0.3'])
    monkeypatch.setattr(claude_code, 'install_command', lambda: ['uv', 'pip', 'install'])

    def run(command: list[str], **kwargs: object) -> object:
        return SimpleNamespace(returncode=1, stdout='', stderr='no network\n')

    monkeypatch.setattr(claude_code.subprocess, 'run', run)
    with pytest.raises(UserError, match=r'no network.*pip install --no-deps --target.*claude-agent-sdk.*/login'):
        await claude_code.ensure_sdk(Console(file=io.StringIO()))


def test_the_model_needs_the_claude_agent_extra(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(sys.modules, 'claude_agent_sdk', None)
    monkeypatch.delitem(sys.modules, 'pydantic_ai.models.claude_agent', raising=False)
    monkeypatch.delitem(sys.modules, 'pydantic_ai.providers.claude_agent', raising=False)
    monkeypatch.delitem(sys.modules, 'pydantic_ai.providers._claude_agent_sessions', raising=False)
    with pytest.raises(UserError, match='claude-agent'):
        claude_code.model('claude-agent:claude-opus-5-5')


async def test_login_through_dialogs_shows_the_link_and_finishes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake_claude(tmp_path, monkeypatch, login='browser')
    dialogs = ScriptedDialogs([Finish()])
    message = await claude_code.login(console=Console(file=io.StringIO()), dialogs=dialogs)
    assert message == 'Claude Code connected (user@example.com max). Use claude-agent:MODEL.'
    [asked] = dialogs.asked
    assert asked.title == 'Signing in to Claude Code'
    assert any(LINK in shown for shown in asked.shown)


async def test_dialogs_cancelling_the_waiting_screen_cancels_the_sign_in(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake_claude(tmp_path, monkeypatch)
    message = await claude_code.login(console=Console(file=io.StringIO()), dialogs=ScriptedDialogs([Back()]))
    assert message == claude_code.CANCELLED
    assert not (await to_thread.run_sync(claude_code.status)).logged_in


async def test_dialogs_sign_in_without_a_link_reports_it(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    fake_claude(tmp_path, monkeypatch, login='no-link')
    with pytest.raises(UserError, match='claude auth login failed: no link here'):
        await claude_code.login(console=Console(file=io.StringIO()), dialogs=ScriptedDialogs([Finish()]))


async def test_a_terminal_sign_in_without_a_link_reports_it(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    fake_claude(tmp_path, monkeypatch, login='no-link')
    with pytest.raises(UserError, match='claude auth login failed: no link here'):
        await claude_code.login(console=Console(file=io.StringIO()))


def test_authorization_url_gives_up_when_the_process_exited() -> None:
    exited = claude_code.RunningLogin(process=cast(subprocess.Popen[str], SimpleNamespace(poll=lambda: 1)))

    class EmptyOutput(queue.Queue[str | None]):
        def get(self, block: bool = True, timeout: float | None = None) -> str | None:
            raise queue.Empty

    exited.output = EmptyOutput()
    assert claude_code.authorization_url(exited) is None
    closed = claude_code.RunningLogin(process=cast(subprocess.Popen[str], SimpleNamespace(poll=lambda: 0)))
    closed.output.put(None)
    assert claude_code.authorization_url(closed) is None


def test_authorization_url_waits_for_a_link_that_is_not_printed_yet() -> None:
    class SlowOutput(queue.Queue[str | None]):
        waited = False

        def get(self, block: bool = True, timeout: float | None = None) -> str | None:
            if not self.waited:
                self.waited = True
                raise queue.Empty
            return LINK

    running = claude_code.RunningLogin(process=cast(subprocess.Popen[str], SimpleNamespace(poll=lambda: None)))
    running.output = SlowOutput()
    assert claude_code.authorization_url(running) == LINK


def test_authorization_url_times_out_when_no_link_is_printed() -> None:
    running = claude_code.RunningLogin(process=cast(subprocess.Popen[str], SimpleNamespace(poll=lambda: None)))
    assert claude_code.authorization_url(running, timeout=0) is None


def test_claude_command_finds_the_users_cli(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(sys.modules, 'claude_agent_sdk', None)
    monkeypatch.setattr(claude_code, 'windows_program', which_claude)
    monkeypatch.setattr(claude_code, 'absolute_program', which_claude)
    assert claude_code.claude_command() == ['/bin/claude']


@pytest.mark.skipif(os.name == 'nt', reason='Windows finds `claude` through `windows_program`')
def test_claude_command_skips_relative_path_entries(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    planted = tmp_path / 'repo'
    trusted = tmp_path / 'bin'
    for directory in (planted, trusted, planted / 'repo'):
        directory.mkdir()
        executable = directory / 'claude'
        executable.write_text('')
        executable.chmod(0o755)
    monkeypatch.setitem(sys.modules, 'claude_agent_sdk', None)
    # The bundled and fixed-location fallbacks consult `Path.is_file`; keep them out of this test.
    monkeypatch.setattr(Path, 'is_file', not_a_file)
    monkeypatch.chdir(planted)
    monkeypatch.setenv('PATH', os.pathsep.join(['.', 'repo', '']))
    with pytest.raises(UserError, match='Claude Code is not installed'):
        claude_code.claude_command()
    monkeypatch.setenv('PATH', os.pathsep.join(['.', str(trusted)]))
    assert claude_code.claude_command() == [str(trusted / 'claude')]


def test_claude_command_finds_a_cli_in_its_usual_locations(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(sys.modules, 'claude_agent_sdk', None)
    monkeypatch.setattr(claude_code, 'windows_program', no_program)
    monkeypatch.setattr(claude_code, 'absolute_program', no_which)
    monkeypatch.setattr(Path, 'is_file', always_a_file)
    (found,) = claude_code.claude_command()
    assert Path(found).name in ('claude', 'claude.exe')


@pytest.mark.skipif(os.name == 'nt', reason='Windows has one location')
@pytest.mark.parametrize('location', ['node_modules/.bin/claude', '.yarn/bin/claude'])
def test_claude_command_looks_where_the_sdk_does(
    location: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setitem(sys.modules, 'claude_agent_sdk', None)
    monkeypatch.setattr(claude_code, 'absolute_program', no_which)
    monkeypatch.setattr(Path, 'home', lambda: tmp_path)

    def is_file(self: Path) -> bool:
        return self == tmp_path / location

    monkeypatch.setattr(Path, 'is_file', is_file)
    assert claude_code.claude_command() == [str(tmp_path / location)]


def test_bundled_cli_is_found_in_the_sdk_package(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    name = 'claude.exe' if os.name == 'nt' else 'claude'
    bundled = tmp_path / '_bundled' / name
    bundled.parent.mkdir()
    bundled.write_text('')
    package = ModuleType('claude_agent_sdk')
    package.__file__ = str(tmp_path / '__init__.py')
    monkeypatch.setitem(sys.modules, 'claude_agent_sdk', package)
    monkeypatch.setattr(claude_code, 'windows_program', which_claude)
    monkeypatch.setattr(claude_code, 'absolute_program', which_claude)
    assert claude_code.claude_command() == [str(bundled)]
    bundled.unlink()
    assert claude_code.claude_command() == ['/bin/claude']
    monkeypatch.setitem(sys.modules, 'claude_agent_sdk', None)
    assert claude_code.claude_command() == ['/bin/claude']


def test_status_says_when_claude_code_does_not_answer(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(claude_code, 'claude_command', lambda: ['claude'])

    monkeypatch.setattr(claude_code.subprocess, 'run', failing_run(subprocess.TimeoutExpired('claude', 20)))
    with pytest.raises(UserError, match='did not answer'):
        claude_code.status()


def test_status_rejects_unreadable_output(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(claude_code, 'claude_command', lambda: ['claude'])
    monkeypatch.setattr(claude_code.subprocess, 'run', returning_run(returncode=0, stdout='not json', stderr=''))
    with pytest.raises(UserError, match='cannot read'):
        claude_code.status()


def test_a_claude_that_cannot_start_is_reported(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(claude_code, 'claude_command', lambda: ['claude'])
    monkeypatch.setattr(claude_code.subprocess, 'run', failing_run(PermissionError('denied')))
    monkeypatch.setattr(claude_code.subprocess, 'Popen', failing_run(PermissionError('denied')))
    with pytest.raises(UserError, match='claude auth status could not start: denied'):
        claude_code.status()
    with pytest.raises(UserError, match='claude auth login could not start: denied'):
        claude_code.start_login()


def test_logout_failure_is_reported(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(claude_code, 'claude_command', lambda: ['claude'])
    monkeypatch.setattr(
        claude_code.subprocess,
        'run',
        returning_run(returncode=1, stdout='', stderr='cannot log out\n'),
    )
    with pytest.raises(UserError, match='claude auth logout failed: cannot log out'):
        claude_code.logout('work')
    monkeypatch.setattr(claude_code.subprocess, 'run', failing_run(subprocess.TimeoutExpired('claude', 20)))
    with pytest.raises(UserError, match='claude auth logout did not answer'):
        claude_code.logout('work')


def test_install_sdk_reports_an_os_error(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(claude_code, 'sdk_dir', lambda: tmp_path / 'claude-agent' / 'site-packages')
    monkeypatch.setattr(claude_code, 'sdk_requirements', lambda: ['claude-agent-sdk>=0.2.185,<0.3'])
    monkeypatch.setattr(claude_code, 'install_command', lambda: ['uv', 'pip', 'install'])

    monkeypatch.setattr(claude_code.subprocess, 'run', failing_run(OSError('uv is gone')))
    with pytest.raises(UserError, match='uv is gone'):
        claude_code.install_sdk()


async def test_ensure_sdk_says_when_the_import_still_fails(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(claude_code, 'sdk_dir', lambda: tmp_path / 'claude-agent' / 'site-packages')
    monkeypatch.setattr(claude_code, 'sdk_installed', lambda: False)
    monkeypatch.setattr(claude_code, 'sdk_requirements', lambda: list[str]())
    with pytest.raises(UserError, match='Restart Pax'):
        await claude_code.ensure_sdk(Console(file=io.StringIO()))


def test_sdk_installed_is_false_without_the_sdk(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(sys.modules, 'claude_agent_sdk', None)
    monkeypatch.delitem(sys.modules, 'pydantic_ai.models.claude_agent', raising=False)
    monkeypatch.delitem(sys.modules, 'pydantic_ai.providers.claude_agent', raising=False)
    monkeypatch.delitem(sys.modules, 'pydantic_ai.providers._claude_agent_sessions', raising=False)
    assert claude_code.sdk_installed() is False


async def test_the_paste_prompt_keeps_going_while_claude_code_works(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake_claude(tmp_path, monkeypatch)
    answers = ['', 'good-code']

    async def read_line(prompt: str, *, console: Console, hidden: bool = False) -> str:
        if answers:
            return answers.pop(0)
        await asyncio.Event().wait()  # The process ends while the prompt is open, closing it.
        return ''  # pragma: no cover

    monkeypatch.setattr(claude_code.line_input, 'read_line', read_line)
    message = await claude_code.login(console=Console(file=io.StringIO()))
    assert message == 'Claude Code connected (user@example.com max). Use claude-agent:MODEL.'


async def test_finished_reports_a_status_pax_cannot_read(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    fake_claude(tmp_path, monkeypatch, login='browser')
    monkeypatch.setattr(claude_code.line_input, 'read_line', pasted([]))

    def status(profile: str | None = None) -> claude_code.AuthStatus:
        raise UserError('status broke')

    monkeypatch.setattr(claude_code, 'status', status)
    with pytest.raises(UserError, match='status broke'):
        await claude_code.login(console=Console(file=io.StringIO()))


def logged_out(profile: str | None = None) -> claude_code.AuthStatus:
    return claude_code.AuthStatus()


async def test_finished_fails_when_claude_code_is_not_logged_in(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake_claude(tmp_path, monkeypatch, login='browser')
    monkeypatch.setattr(claude_code.line_input, 'read_line', pasted([]))
    monkeypatch.setattr(claude_code, 'status', logged_out)
    with pytest.raises(UserError, match='finished, but claude auth status shows no login'):
        await claude_code.login(console=Console(file=io.StringIO()))


class PendingLogin:
    """A `claude auth login` that exits only once stopped."""

    stdin = None
    wait_ran_out = False

    def __init__(self) -> None:
        self.stopped = threading.Event()

    def poll(self) -> int | None:
        return 0 if self.stopped.is_set() else None

    def terminate(self) -> None:
        self.stopped.set()

    kill = terminate

    def wait(self, timeout: float | None = None) -> int:
        # Bounded so that a wait nothing stops fails the test through `wait_ran_out` instead of hanging it.
        self.wait_ran_out = not self.stopped.wait(READINESS_WAIT_TIMEOUT)
        return 0


@pytest.mark.parametrize('mode', ['no-link', 'terminal', 'dialogs'])
async def test_login_timeout_stops_claude(mode: str, monkeypatch: pytest.MonkeyPatch) -> None:
    process = PendingLogin()
    running = claude_code.RunningLogin(cast(subprocess.Popen[str], process))
    if mode != 'no-link':
        running.output.put('https://example.com/login')
    monkeypatch.setattr(claude_code, 'URL_TIMEOUT', 0 if mode == 'no-link' else claude_code.URL_TIMEOUT)
    monkeypatch.setattr(claude_code, 'LOGIN_TIMEOUT', 0)
    monkeypatch.setattr(claude_code, 'sdk_installed', lambda: True)
    closed = asyncio.Event()

    async def read_line(prompt: str, *, console: Console, hidden: bool = False) -> str | None:
        try:
            await asyncio.Event().wait()
        finally:
            closed.set()

    monkeypatch.setattr(claude_code.line_input, 'read_line', read_line)

    def start(profile: str | None) -> claude_code.RunningLogin:
        return running

    monkeypatch.setattr(claude_code, 'start_login', start)
    dialogs = ScriptedDialogs([Finish()]) if mode == 'dialogs' else None
    error = 'showed no sign-in link' if mode == 'no-link' else 'Claude Code login timed out'
    with pytest.raises(UserError, match=error):
        await claude_code.login(console=Console(file=io.StringIO()), dialogs=dialogs)
    assert process.stopped.is_set()
    assert not process.wait_ran_out
    assert closed.is_set() == (mode == 'terminal')


def test_a_code_pasted_after_claude_code_exited_is_dropped() -> None:
    class Closed(io.StringIO):
        def write(self, text: str) -> int:
            raise BrokenPipeError

    process = SimpleNamespace(stdin=Closed())
    claude_code.RunningLogin(cast(subprocess.Popen[str], process)).send('late-code')


def test_strip_removes_osc8_links_and_control_sequences() -> None:
    line = '\x1b]8;;https://example.com\x07https://example.com\x1b]8;;\x07 and \x1b[31mred\x1b[0m'
    assert claude_code._strip(line) == 'https://example.com and red'  # pyright: ignore[reportPrivateUsage]
    assert claude_code._strip('before \x1b]8;;never closed') == 'before'  # pyright: ignore[reportPrivateUsage]
    assert claude_code._strip('a\x1bQb') == 'a\x1bQb'  # pyright: ignore[reportPrivateUsage]


def test_stop_kills_a_process_that_does_not_exit() -> None:
    class Stubborn:
        stdin = None
        killed = False

        def poll(self) -> None:
            return None

        def terminate(self) -> None:
            pass

        def wait(self, timeout: float | None = None) -> int:
            if not self.killed:
                raise subprocess.TimeoutExpired('claude', timeout or 0)
            return 0

        def kill(self) -> None:
            self.killed = True

    stubborn = Stubborn()
    claude_code._stop(cast(subprocess.Popen[str], stubborn))  # pyright: ignore[reportPrivateUsage]
    assert stubborn.killed


def test_model_uses_core_claude_agent_provider(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: dict[str, object] = {}

    class FakeModel:
        def __init__(self, name: str, *, provider: object = None, settings: object = None) -> None:
            calls.update(name=name, provider=provider, settings=settings)

    class FakeProvider:
        def __init__(self, *, cli_path: str | None = None) -> None:
            calls['cli_path'] = cli_path

    def fake_settings(**kwargs: object) -> dict[str, object]:
        return kwargs

    models_mod = ModuleType('pydantic_ai.models.claude_agent')
    vars(models_mod).update(ClaudeAgentModel=FakeModel, ClaudeAgentModelSettings=fake_settings)
    providers_mod = ModuleType('pydantic_ai.providers.claude_agent')
    vars(providers_mod).update(ClaudeAgentProvider=FakeProvider)
    monkeypatch.setitem(sys.modules, 'pydantic_ai.models.claude_agent', models_mod)
    monkeypatch.setitem(sys.modules, 'pydantic_ai.providers.claude_agent', providers_mod)
    monkeypatch.setattr(claude_code, 'claude_command', lambda: ['/bin/claude'])

    claude_code.model('claude-agent@work:claude-opus-5-5')
    assert calls['cli_path'] == '/bin/claude'
    assert calls['name'] == 'claude-opus-5-5'
    assert isinstance(calls['provider'], FakeProvider)
    assert calls['settings'] == {'claude_agent_config_dir': claude_code.profile_config_dir('work')}
    claude_code.model('claude-agent:claude-opus-5-5')
    assert isinstance(calls['provider'], FakeProvider)
    assert calls['settings'] is None


@pytest.mark.parametrize(
    ('profile', 'leave', 'yes', 'message', 'signed_out'),
    [
        (
            None,
            'Remove from the list',
            'Remove',
            'Removed claude-agent from the list. Claude Code keeps the sign-in; use its own logout to end it.',
            [],
        ),
        ('work', 'Sign out...', 'Sign out', 'Signed out of Claude Code profile work.', ['work']),
    ],
)
async def test_accounts_leaves_the_users_own_claude_code_signed_in(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    profile: str | None,
    leave: str,
    yes: str,
    message: str,
    signed_out: list[str],
) -> None:
    fake_claude(tmp_path, monkeypatch)
    monkeypatch.setenv('XDG_CONFIG_HOME', str(tmp_path / 'config'))
    logout = claude_code.logout
    calls: list[str | None] = []

    def recorded(profile: str | None = None) -> str:
        calls.append(profile)
        return logout(profile)

    monkeypatch.setattr(claude_code, 'logout', recorded)
    for folder in (tmp_path, claude_code.profile_config_dir('work')):
        folder.mkdir(parents=True, exist_ok=True)
        (folder / 'state.json').write_text('{}')
    store = SettingsStore(tmp_path / 'config.db')
    store.add_account(StoredAccount(provider='claude-agent', profile=profile, plugin_login='claude-agent'))
    (item,) = accounts(store)
    details = AccountsMenu(store).details(MenuItem('', value=item))
    assert ('Claude Code keeps the sign-in.' in details) == (profile is None)
    assert not any('plugin' in line.lower() for line in details)

    async def unused(*args: object) -> str:
        raise AssertionError('not asked for')  # pragma: no cover

    async def forget(login: str) -> None:
        pass

    menu = accounts_settings_menu(store, sign_in=unused, plugins=dict, forget=forget)
    dialogs = ScriptedDialogs([Pick(value='sign-out'), Confirm(yes=True)])
    assert await menu.actions[account_key(item)](dialogs) == [message]
    choose, confirm = dialogs.asked
    assert choose.options[-1].label == leave
    assert confirm.yes == yes
    assert store.accounts() == []
    assert calls == signed_out
    assert (await to_thread.run_sync(claude_code.status)).logged_in, "the user's own `claude` stays signed in"


def test_sign_out_of_a_claude_agent_profile_reports_a_logout_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake_claude(tmp_path, monkeypatch, logout_fails=True)
    store = SettingsStore(tmp_path / 'config.db')
    store.add_account(StoredAccount(provider='claude-agent', profile='work', plugin_login='claude-agent'))
    (item,) = accounts(store)
    assert sign_out(store, item) == (
        'claude-agent@work stays in the list, as signing out failed. claude auth logout failed: cannot log out'
    )
    assert accounts(store) == [item]


def test_check_installed_accepts_claude_agent_when_the_sdk_is_there(monkeypatch: pytest.MonkeyPatch) -> None:
    from pydantic_ai_pax.models import model_catalog

    monkeypatch.setitem(sys.modules, 'claude_agent_sdk', ModuleType('claude_agent_sdk'))
    monkeypatch.setitem(sys.modules, 'pydantic_ai.models.claude_agent', ModuleType('pydantic_ai.models.claude_agent'))
    model_catalog.check_installed('claude-agent:claude-opus-5-5')


def test_check_installed_says_how_to_install_the_claude_agent_sdk(monkeypatch: pytest.MonkeyPatch) -> None:
    from pydantic_ai_pax.models import model_catalog

    monkeypatch.setitem(sys.modules, 'claude_agent_sdk', None)
    with pytest.raises(ValueError, match='login claude-agent'):
        model_catalog.check_installed('claude-agent:claude-opus-5-5')


@pytest.mark.parametrize(('tool', 'pip'), [(False, True), (True, False)], ids=['pip', 'uv-tool'])
def test_sdk_hint_offers_pip_only_outside_a_uv_tool_install(
    monkeypatch: pytest.MonkeyPatch, tool: bool, pip: bool
) -> None:
    """A `uv tool` environment has no `pip`, and a `pip` on `PATH` installs into another Python."""
    from pydantic_ai_pax.cli import self_update

    monkeypatch.setattr(self_update, 'running', lambda: self_update.Installed(version='1.0.0', tool=tool))
    assert claude_code.sdk_hint().startswith('Run /login claude-agent to install it')
    assert ('pip install' in claude_code.sdk_hint()) is pip


def test_check_installed_refuses_an_sdk_sign_in_would_replace(monkeypatch: pytest.MonkeyPatch) -> None:
    from pydantic_ai_pax.models import model_catalog

    monkeypatch.setitem(sys.modules, 'claude_agent_sdk', ModuleType('claude_agent_sdk'))
    monkeypatch.setitem(sys.modules, 'pydantic_ai.models.claude_agent', ModuleType('pydantic_ai.models.claude_agent'))
    monkeypatch.setitem(
        sys.modules, 'pydantic_ai.providers.claude_agent', ModuleType('pydantic_ai.providers.claude_agent')
    )
    monkeypatch.setattr(claude_code, '_sdk_from_pax', lambda: True)
    monkeypatch.setattr(claude_code, 'sdk_requirements', lambda: ['claude-agent-sdk>=99'])
    with pytest.raises(ValueError, match='login claude-agent'):
        model_catalog.check_installed('claude-agent:claude-opus-5-5')


def test_model_has_credentials_knows_a_claude_agent_account(tmp_path: Path) -> None:
    from pydantic_ai_pax.models.resolver import model_has_credentials

    store = SettingsStore(tmp_path / 'config.db')
    assert not model_has_credentials(store, 'claude-agent:claude-opus-5-5')
    store.add_account(StoredAccount(provider='openai-codex', profile=None))
    store.add_account(StoredAccount(provider='claude-agent', profile='work', plugin_login='claude-agent'))
    assert not model_has_credentials(store, 'claude-agent:claude-opus-5-5')
    store.add_account(StoredAccount(provider='claude-agent', profile=None, plugin_login='claude-agent'))
    assert model_has_credentials(store, 'claude-agent:claude-opus-5-5')


@pytest.mark.parametrize(
    ('key', 'value', 'error'),
    [('base_url', 'https://example.test', 'has no endpoint'), ('api_key', 'TEAM_KEY', 'takes no API key')],
)
async def test_claude_agent_refuses_connection_overrides(tmp_path: Path, key: str, value: str, error: str) -> None:
    from pydantic_ai_pax.models.resolver import ModelResolver, model_has_credentials

    name = 'claude-agent:claude-opus-5-5'
    store = SettingsStore(tmp_path / 'config.db')
    store.add_account(StoredAccount(provider='claude-agent', profile=None, plugin_login='claude-agent'))
    assert model_has_credentials(store, name)
    store.save_model_settings(name, {key: value})
    assert not model_has_credentials(store, name)
    resolver = ModelResolver(console=Console(file=io.StringIO()), store=store)
    with pytest.raises(UserError, match=f'claude-agent {error}'):
        await resolver.resolve(name)


async def test_resolver_builds_a_claude_agent_model(monkeypatch: pytest.MonkeyPatch) -> None:
    from pydantic_ai.models.test import TestModel
    from pydantic_ai_pax.models.resolver import ModelResolver

    built = TestModel()
    calls: list[str] = []

    def resolve(name: str) -> TestModel:
        calls.append(name)
        return built

    monkeypatch.setattr(claude_code, 'model', resolve)
    resolver = ModelResolver(console=Console(file=io.StringIO()))
    model = await resolver.resolve('claude-agent:claude-opus-5-5')
    assert model is built
    assert calls == ['claude-agent:claude-opus-5-5']


def test_sdk_installed_is_true_when_the_sdk_is_there(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(sys.modules, 'claude_agent_sdk', ModuleType('claude_agent_sdk'))
    monkeypatch.setitem(sys.modules, 'pydantic_ai.models.claude_agent', ModuleType('pydantic_ai.models.claude_agent'))
    assert claude_code.sdk_installed() is True


async def test_ensure_sdk_does_nothing_when_the_sdk_is_there(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(claude_code, 'sdk_installed', lambda: True)
    output = io.StringIO()
    await claude_code.ensure_sdk(Console(file=output))
    assert output.getvalue() == ''
