"""`/login claude-agent`: Claude Code's own sign-in, through the bundled `claude` executable."""

import asyncio
import io
import json
import sys
from functools import partial
from pathlib import Path
from types import SimpleNamespace

import pytest
from anyio import to_thread
from rich.console import Console

from pydantic_ai.exceptions import UserError
from pydantic_ai_pax.auth import CodexAuth, login_command
from pydantic_ai_pax.config.settings_store import SettingsStore
from pydantic_ai_pax.models import SignInCancelled, claude_code

pytestmark = pytest.mark.subprocess(reason='drives a fake `claude` CLI as a real child process')

FAKE_CLAUDE = """
import json, os, sys
from pathlib import Path

CONFIG = Path(os.environ.get('CLAUDE_CONFIG_DIR') or Path(__file__).parent)
STATE = CONFIG / 'state.json'
ARGS = sys.argv[1:]


def status():
    if not STATE.exists():
        print(json.dumps({'loggedIn': False, 'authMethod': 'none'}))
        sys.exit(1)
    data = json.loads(STATE.read_text())
    print(json.dumps({'loggedIn': True, 'authMethod': 'claude.ai', **data}))
    sys.exit(0)


if ARGS[:2] == ['auth', 'status']:
    status()
if ARGS[:2] == ['auth', 'logout']:
    STATE.unlink(missing_ok=True)
    print('Logged out.')
    sys.exit(0)
if ARGS[:2] == ['auth', 'login']:
    print('Opening browser to sign in...')
    print('If the browser didn\\'t open, visit: https://claude.com/cai/oauth/authorize?code=true&state=x')
    print('Paste code here if prompted > ', end='', flush=True)
    code = sys.stdin.readline().strip()
    if code == 'good-code':
        CONFIG.mkdir(parents=True, exist_ok=True)
        STATE.write_text(json.dumps({'email': 'user@example.com', 'subscriptionType': 'max'}))
        print('Login successful.')
        sys.exit(0)
    print('Invalid code')
    sys.exit(1)
raise SystemExit(2)
"""


def fake_claude(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    script = tmp_path / 'claude.py'
    script.write_text(FAKE_CLAUDE)
    monkeypatch.setattr(claude_code, 'claude_command', lambda: [sys.executable, str(script)])
    return script


def pasted(values: list[str | None]):
    async def read_line(prompt: str, *, console: Console, hidden: bool = False) -> str | None:
        assert hidden
        if not values:
            await asyncio.Event().wait()  # Wait for the browser or the process ending.
            raise AssertionError('unreachable')  # pragma: no cover
        return values.pop(0)

    return read_line


async def test_login_shows_the_link_and_takes_a_pasted_code(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    fake_claude(tmp_path, monkeypatch)
    monkeypatch.setattr(claude_code.line_input, 'read_line', pasted(['', 'good-code']))
    output = io.StringIO()
    message = await claude_code.login(console=Console(file=output))
    assert message == 'Claude Code connected (user@example.com max). Use claude-agent:MODEL.'
    assert 'https://claude.com/cai/oauth/authorize?code=true&state=x' in output.getvalue()
    assert 'over SSH' in output.getvalue()
    assert 'good-code' not in output.getvalue()
    assert (await to_thread.run_sync(claude_code.status)).loggedIn


async def test_a_profile_signs_in_to_its_own_claude_code_config_dir(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv('XDG_CONFIG_HOME', str(tmp_path))
    monkeypatch.setattr(claude_code.line_input, 'read_line', pasted(['good-code']))
    fake_claude(tmp_path, monkeypatch)
    message = await claude_code.login(console=Console(file=io.StringIO()), account='claude-agent@work')
    assert message == 'Claude Code profile work connected (user@example.com max). Use claude-agent@work:MODEL.'
    assert (await to_thread.run_sync(partial(claude_code.status, 'work'))).loggedIn
    assert not (await to_thread.run_sync(claude_code.status)).loggedIn
    assert claude_code.profile_config_dir('work') == tmp_path / 'pydantic-ai-pax' / 'claude-agent' / 'work'


async def test_a_cancelled_paste_signs_nothing_in(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    fake_claude(tmp_path, monkeypatch)
    monkeypatch.setattr(claude_code.line_input, 'read_line', pasted([None]))
    message = await claude_code.login(console=Console(file=io.StringIO()))
    assert message == claude_code.CANCELLED
    assert isinstance(message, SignInCancelled)
    assert not (await to_thread.run_sync(claude_code.status)).loggedIn


async def test_a_rejected_code_fails_the_login(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    fake_claude(tmp_path, monkeypatch)
    monkeypatch.setattr(claude_code.line_input, 'read_line', pasted(['wrong-code']))
    message = await claude_code.login(console=Console(file=io.StringIO()))
    assert message.startswith('claude auth login failed:')
    assert not (await to_thread.run_sync(claude_code.status)).loggedIn


@pytest.mark.parametrize('name', ['claude-agent', 'claude-code'])
async def test_login_command_records_and_saves_the_claude_code_models(
    name: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake_claude(tmp_path, monkeypatch)
    monkeypatch.setattr(claude_code.line_input, 'read_line', pasted(['good-code']))
    store = SettingsStore(tmp_path / 'config.db')
    auth = CodexAuth(Console(file=io.StringIO()))
    message = await login_command([name], codex=auth, store=store)
    assert message == (
        'Claude Code connected (user@example.com max). Use claude-agent:MODEL. Added 7 Claude Code models.'
    )
    assert 'claude-agent:claude-opus-5-5' in store.models()
    assert [row.plugin_login for row in store.accounts()] == ['claude-agent']


def test_the_default_model_is_the_newest_fable_or_opus() -> None:
    from pydantic_ai_pax.models.model_catalog import CLAUDE_AGENT_MODELS

    assert claude_code.default_model(CLAUDE_AGENT_MODELS) == 'claude-agent:claude-opus-5-5'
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
    assert message == (
        'Claude Code connected (user@example.com max). Use claude-agent:MODEL. '
        'Added 7 Claude Code models. Selected claude-agent:claude-opus-5-5.'
    )
    assert picked == ['claude-agent:claude-opus-5-5']


def test_logout_signs_claude_code_out(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    fake_claude(tmp_path, monkeypatch)
    assert not claude_code.signed_in()
    script = tmp_path / 'state.json'
    script.write_text(json.dumps({'email': 'user@example.com'}))
    assert claude_code.signed_in()
    assert claude_code.logout() == 'Signed out of Claude Code.'
    assert not claude_code.signed_in()


def test_claude_code_is_not_installed_says_how(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(claude_code, '_bundled_cli', lambda: None)
    monkeypatch.setattr(claude_code, 'windows_program', lambda name: None)
    monkeypatch.setattr(claude_code.shutil, 'which', lambda name: None)
    monkeypatch.setattr(Path, 'is_file', lambda self: False)
    with pytest.raises(UserError, match='claude-agent'):
        claude_code.claude_command()


def test_a_profile_keeps_other_sign_ins_out_of_claude_codes_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv('ANTHROPIC_API_KEY', 'sk-test')
    monkeypatch.setenv('CLAUDE_CODE_USE_BEDROCK', '1')
    env = claude_code.claude_environment()
    assert 'ANTHROPIC_API_KEY' not in env
    assert 'CLAUDE_CODE_USE_BEDROCK' not in env
    profile_env = claude_code.claude_environment('work')
    assert profile_env['CLAUDE_CONFIG_DIR'] == str(claude_code.profile_config_dir('work'))


def test_install_command_prefers_uv(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr('pydantic_ai_pax.cli.self_update.find_uv', lambda: '/usr/bin/uv')
    assert claude_code.install_command() == [
        '/usr/bin/uv',
        'pip',
        'install',
        '--python',
        sys.executable,
        'claude-agent-sdk>=0.2.185,<0.3',
    ]
    monkeypatch.setattr('pydantic_ai_pax.cli.self_update.find_uv', lambda: None)
    assert claude_code.install_command() == [
        sys.executable,
        '-m',
        'pip',
        'install',
        'claude-agent-sdk>=0.2.185,<0.3',
    ]


async def test_ensure_sdk_installs_it_when_missing(monkeypatch: pytest.MonkeyPatch) -> None:
    installed = iter([False, True])
    monkeypatch.setattr(claude_code, 'sdk_installed', lambda: next(installed))
    monkeypatch.setattr(claude_code, 'install_command', lambda: ['uv', 'pip', 'install'])
    calls: list[list[str]] = []

    def run(command: list[str], **kwargs: object) -> object:
        calls.append(command)
        return SimpleNamespace(returncode=0, stdout='', stderr='')

    monkeypatch.setattr(claude_code.subprocess, 'run', run)
    output = io.StringIO()
    await claude_code.ensure_sdk(Console(file=output))
    assert calls == [['uv', 'pip', 'install']]
    assert 'Installing the Claude Agent SDK' in output.getvalue()


async def test_a_failed_install_says_how_to_do_it_by_hand(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(claude_code, 'sdk_installed', lambda: False)
    monkeypatch.setattr(claude_code, 'install_command', lambda: ['uv', 'pip', 'install'])

    def run(command: list[str], **kwargs: object) -> object:
        return SimpleNamespace(returncode=1, stdout='', stderr='no network\n')

    monkeypatch.setattr(claude_code.subprocess, 'run', run)
    with pytest.raises(UserError, match=r'no network.*pip install'):
        await claude_code.ensure_sdk(Console(file=io.StringIO()))


def test_the_model_needs_the_claude_agent_extra(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(sys.modules, 'claude_agent_sdk', None)
    monkeypatch.delitem(sys.modules, 'pydantic_ai.models.claude_agent', raising=False)
    monkeypatch.delitem(sys.modules, 'pydantic_ai.providers.claude_agent', raising=False)
    monkeypatch.delitem(sys.modules, 'pydantic_ai.providers._claude_agent_sessions', raising=False)
    with pytest.raises(UserError, match='claude-agent'):
        claude_code.model('claude-agent:claude-opus-5-5')
