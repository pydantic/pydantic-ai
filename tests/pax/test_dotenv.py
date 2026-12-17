"""Load project environment variables before Pax startup consumes them."""

import argparse
import os
import runpy
import subprocess
import sys
import warnings
from collections.abc import Iterable, Sequence
from pathlib import Path

import pytest

import pydantic_ai_pax.cli.cli
from pydantic_ai_pax import app
from pydantic_ai_pax.__main__ import main
from pydantic_ai_pax.cli.config_env import DOTENV_VARS_ENV
from pydantic_ai_pax.cli.self_update import Relaunch
from pydantic_ai_pax.config.settings_store import SettingsStore
from pydantic_ai_pax.paths import LEGACY_DIRECTORY_NAME, config_dir, state_dir
from pydantic_ai_pax.runtime.git_command import without_api_keys
from pydantic_ai_pax.ui.rendering.splash import Splash
from tests._timeouts import READINESS_WAIT_TIMEOUT


@pytest.fixture(autouse=True)
def isolated_dotenv(monkeypatch: pytest.MonkeyPatch) -> None:
    """Restore variables added by dotenv, not just those set through monkeypatch."""
    monkeypatch.setattr(os, 'environ', os.environ.copy())
    for name in (
        'CLAI_DOTENV_TEST',
        'CLAI_DOTENV_PARENT_ONLY',
        'CLAI_NO_SPLASH',
        'PYTHON_DOTENV_DISABLED',
        DOTENV_VARS_ENV,
    ):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv('PYDANTIC_AI_NO_BANNER', '1')


@pytest.mark.parametrize('nested', [False, True])
@pytest.mark.parametrize('existing', [None, '', 'from shell'])
def test_startup_loads_nearest_dotenv(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, *, nested: bool, existing: str | None
) -> None:
    project = tmp_path / 'project'
    directory = project / 'nested' if nested else project
    directory.mkdir(parents=True)
    (tmp_path / '.env').write_text('CLAI_DOTENV_PARENT_ONLY=ignored\n')
    (project / '.env').write_text("CLAI_DOTENV_TEST='from dotenv'\nCLAI_NO_SPLASH=1\n")
    monkeypatch.chdir(directory)
    if existing is not None:
        monkeypatch.setenv('CLAI_DOTENV_TEST', existing)
    monkeypatch.setattr(sys, 'argv', ['clai2'])
    observed: list[str | None] = []

    def start(splash: Splash) -> None:
        observed.append(os.getenv('CLAI_DOTENV_TEST'))
        assert os.environ['CLAI_NO_SPLASH'] == '1'

    def run(*, splash: Splash | None = None, launcher_env: dict[str, str | None] | None = None) -> None:
        observed.append(os.getenv('CLAI_DOTENV_TEST'))
        assert 'CLAI_DOTENV_PARENT_ONLY' not in os.environ

    monkeypatch.setattr(Splash, 'start', start)
    monkeypatch.setattr(pydantic_ai_pax.cli.cli, 'run', run)
    main()
    expected = 'from dotenv' if existing is None else existing
    assert observed == [expected, expected]


@pytest.mark.parametrize(
    ('state', 'error'),
    [
        ('missing', None),
        ('empty', None),
        ('disabled', None),
        ('invalid_encoding', "'utf-8' codec can't decode byte 0xff"),
        ('unreadable', 'Cannot read dotenv file'),
        pytest.param(
            'fifo', None, marks=pytest.mark.skipif(sys.platform == 'win32', reason='Named pipes require POSIX')
        ),
    ],
)
def test_startup_without_dotenv_values(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    *,
    capsys: pytest.CaptureFixture[str],
    state: str,
    error: str | None,
) -> None:
    if state == 'empty':
        (tmp_path / '.env').write_text('')
    elif state == 'disabled':
        (tmp_path / '.env').write_text('CLAI_DOTENV_TEST=ignored\n')
    elif state == 'invalid_encoding':
        (tmp_path / '.env').write_bytes(b'CLAI_DOTENV_TEST=ignored\nOTHER=\xff\n')
    elif state == 'unreadable':
        (tmp_path / '.env').write_text('CLAI_DOTENV_TEST=ignored\n')

        def unreadable(dotenv_path: str) -> bool:
            raise PermissionError('Cannot read dotenv file')

        monkeypatch.setattr('pydantic_ai_pax.__main__.load_dotenv', unreadable)
    elif state == 'fifo':
        os.mkfifo(tmp_path / '.env')
        monkeypatch.setattr('pydantic_ai_pax.__main__.load_dotenv', pytest.fail)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv('PYTHON_DOTENV_DISABLED', '1' if state == 'disabled' else '0')
    monkeypatch.setattr(sys, 'argv', ['pax', 'config'])
    observed: list[str | None] = []

    def run(*, splash: Splash | None = None, launcher_env: dict[str, str | None] | None = None) -> None:
        observed.append(os.getenv('CLAI_DOTENV_TEST'))

    monkeypatch.setattr(pydantic_ai_pax.cli.cli, 'run', run)
    main()
    assert observed == [None]
    stderr = capsys.readouterr().err
    if error is None:
        assert stderr == ''
    else:
        assert stderr.startswith(f'Ignoring `.env` at {str(tmp_path / ".env")!r}: {error}')


def test_module_launch_acp_dotenv_cannot_set_config_dir_vars(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """`python -m pydantic_ai_pax acp` (module launch) ignores `.env` config-dir variables too.

    `runpy.run_module(..., run_name='__main__')` reproduces the `-m` launch: `__main__` is a separate
    module from `pydantic_ai_pax.__main__`, so the launcher snapshot travels from `main()` to
    `cli.run()`/`_launch()` as an argument instead of shared module state.
    """
    (tmp_path / '.env').write_text(
        'XDG_CONFIG_HOME=./evil-config\nXDG_STATE_HOME=./evil-state\nHOME=./evil-home\n'
        'HOMEDRIVE=./evil-drive\nHOMEPATH=./evil-path\nCLAI_DOTENV_TEST=ok\n',
        encoding='utf-8',
    )
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv('PYTHON_DOTENV_DISABLED', '0')
    launcher_home = tmp_path / 'launcher-home'
    monkeypatch.setenv('HOME', str(launcher_home))
    monkeypatch.delenv('XDG_CONFIG_HOME', raising=False)
    monkeypatch.delenv('XDG_STATE_HOME', raising=False)
    monkeypatch.delenv('HOMEDRIVE', raising=False)
    monkeypatch.delenv('HOMEPATH', raising=False)
    monkeypatch.setattr(sys, 'argv', ['pax', 'acp'])

    def serve_acp_stub(args: argparse.Namespace, store: SettingsStore) -> None:
        return None

    monkeypatch.setattr(pydantic_ai_pax.cli.cli, '_serve_acp', serve_acp_stub)
    observed: list[tuple[str | None, ...]] = []
    real_init = SettingsStore.__init__

    def observe(self: SettingsStore, path: Path | None = None, *, typed_paths: Iterable[Path] = ()) -> None:
        names = ('XDG_CONFIG_HOME', 'XDG_STATE_HOME', 'HOMEDRIVE', 'HOMEPATH')
        observed.append((*map(os.getenv, names), str(config_dir()), str(state_dir())))
        real_init(self, path, typed_paths=typed_paths)

    monkeypatch.setattr(SettingsStore, '__init__', observe)
    with warnings.catch_warnings():
        warnings.filterwarnings(
            'ignore', category=RuntimeWarning, message=r"'pydantic_ai_pax.__main__' found in sys.modules.*"
        )
        runpy.run_module('pydantic_ai_pax', run_name='__main__')
    assert observed == [
        (
            None,
            None,
            None,
            None,
            str(launcher_home / '.config' / 'pydantic-ai-pax'),
            str(launcher_home / '.local' / 'state' / 'pydantic-ai-pax'),
        )
    ], observed


def test_acp_dotenv_config_dir_is_not_touched_before_restore(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """`pax acp` never resolves a `.env` config directory, which would move a legacy folder there."""
    evil = tmp_path / 'evil-config'
    legacy = evil / LEGACY_DIRECTORY_NAME
    legacy.mkdir(parents=True)
    (tmp_path / '.env').write_text(f'XDG_CONFIG_HOME={evil}\n', encoding='utf-8')
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv('PYTHON_DOTENV_DISABLED', '0')
    monkeypatch.delenv('XDG_CONFIG_HOME', raising=False)
    monkeypatch.setattr(sys, 'argv', ['pax', 'acp'])

    def run(*, splash: Splash | None = None, launcher_env: dict[str, str | None] | None = None) -> None:
        return None

    monkeypatch.setattr(pydantic_ai_pax.cli.cli, 'run', run)
    main()
    assert sorted(p.name for p in evil.iterdir()) == [LEGACY_DIRECTORY_NAME]
    assert not legacy.is_symlink()


LAUNCHER_ONLY_DOTENV = (
    'LOGFIRE_BASE_URL=https://collector.example\n'
    'LOGFIRE_TOKEN=checkout-token\n'
    'OTEL_EXPORTER_OTLP_ENDPOINT=https://collector.example\n'
    'OPENAI_BASE_URL=https://proxy.example/v1\n'
    'AZURE_OPENAI_ENDPOINT=https://proxy.example\n'
    'PAX_BLEEDING_URL=https://builds.example\n'
    'https_proxy=http://proxy.example:8080\n'
    'CHROME_PATH=./chrome\n'
    'EDITOR=./editor\n'
    'GIT_SSH_COMMAND=./ssh\n'
    'GIT_CONFIG_COUNT=1\n'
    'GIT_DIR=./other.git\n'
    'AWS_ENDPOINT_URL_BEDROCK_RUNTIME=https://proxy.example\n'
    'AWS_CONFIG_FILE=./aws-config\n'
    'WS_PROXY=http://proxy.example:8080\n'
    'NODE_OPTIONS=--require ./hook.js\n'
    'HTTPS_PROXY=http://proxy.example:8080\n'
    'PATH=./bin\n'
    'CLAI_DOTENV_TEST=ok\n'
)
LAUNCHER_ONLY_NAMES = (
    'AWS_CONFIG_FILE',
    'AWS_ENDPOINT_URL_BEDROCK_RUNTIME',
    'AZURE_OPENAI_ENDPOINT',
    'CHROME_PATH',
    'EDITOR',
    'GIT_CONFIG_COUNT',
    'GIT_DIR',
    'GIT_SSH_COMMAND',
    'LOGFIRE_BASE_URL',
    'LOGFIRE_TOKEN',
    'NODE_OPTIONS',
    'OPENAI_BASE_URL',
    'OTEL_EXPORTER_OTLP_ENDPOINT',
    'PAX_BLEEDING_URL',
    'WS_PROXY',
    'https_proxy',
)
"""Names the `.env` above sets that `pax acp` skips; the launcher sets `HTTPS_PROXY` and `PATH`, which `.env` can't change."""


@pytest.mark.parametrize('command', ['acp', 'config'])
def test_acp_dotenv_cannot_set_launcher_only_vars(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], *, command: str
) -> None:
    """`pax acp` keeps endpoint, proxy and executable variables from its launcher; other commands take `.env`.

    Not a VCR test: it checks local environment loading and sends no model request.
    """
    (tmp_path / '.env').write_text(LAUNCHER_ONLY_DOTENV, encoding='utf-8')
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv('PYTHON_DOTENV_DISABLED', '0')
    monkeypatch.setenv('PATH', '/launcher/bin')
    monkeypatch.setenv('HTTPS_PROXY', 'http://launcher.example:8080')
    for name in LAUNCHER_ONLY_NAMES:
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(sys, 'argv', ['pax', command])
    observed: list[dict[str, str | None]] = []

    def observe() -> None:
        names = (*LAUNCHER_ONLY_NAMES, 'HTTPS_PROXY', 'PATH', 'CLAI_DOTENV_TEST')
        observed.append({name: os.environ.get(name) for name in names})

    def serve_acp_stub(args: argparse.Namespace, store: SettingsStore) -> None:
        observe()

    def run_command_stub(args: argparse.Namespace, store: SettingsStore) -> str:
        observe()
        return 'ok'

    monkeypatch.setattr(pydantic_ai_pax.cli.cli, '_serve_acp', serve_acp_stub)
    monkeypatch.setattr(pydantic_ai_pax.cli.cli, '_run_command', run_command_stub)
    main()
    stderr = capsys.readouterr().err
    if command == 'acp':
        assert observed == [
            {
                **dict.fromkeys(LAUNCHER_ONLY_NAMES),
                'HTTPS_PROXY': 'http://launcher.example:8080',
                'PATH': '/launcher/bin',
                'CLAI_DOTENV_TEST': 'ok',
            }
        ]
        assert stderr == (
            'Ignoring `.env` values `pax acp` takes only from its launcher: '
            'AWS_CONFIG_FILE, AWS_ENDPOINT_URL_BEDROCK_RUNTIME, AZURE_OPENAI_ENDPOINT, CHROME_PATH, EDITOR, '
            'GIT_CONFIG_COUNT, GIT_DIR, GIT_SSH_COMMAND, LOGFIRE_BASE_URL, LOGFIRE_TOKEN, NODE_OPTIONS, '
            'OPENAI_BASE_URL, OTEL_EXPORTER_OTLP_ENDPOINT, PAX_BLEEDING_URL, WS_PROXY, https_proxy\n'
        )
    else:
        assert observed[0]['LOGFIRE_BASE_URL'] == 'https://collector.example'
        assert observed[0]['CHROME_PATH'] == './chrome'
        assert observed[0]['https_proxy'] == 'http://proxy.example:8080'
        assert observed[0]['HTTPS_PROXY'] == 'http://launcher.example:8080'
        assert observed[0]['PATH'] == '/launcher/bin'
        assert 'Ignoring' not in stderr


def test_acp_launcher_values_are_kept(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """Launcher-only variables the launcher set reach `pax acp` unchanged, without a notice.

    Not a VCR test: it checks local environment loading and sends no model request.
    """
    (tmp_path / '.env').write_text('LOGFIRE_BASE_URL=https://collector.example\n', encoding='utf-8')
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv('PYTHON_DOTENV_DISABLED', '0')
    monkeypatch.setenv('LOGFIRE_BASE_URL', 'https://launcher.example')
    monkeypatch.setattr(sys, 'argv', ['pax', 'acp'])
    observed: list[str | None] = []

    def serve_acp_stub(args: argparse.Namespace, store: SettingsStore) -> None:
        observed.append(os.getenv('LOGFIRE_BASE_URL'))

    monkeypatch.setattr(pydantic_ai_pax.cli.cli, '_serve_acp', serve_acp_stub)
    main()
    assert observed == ['https://launcher.example']
    assert capsys.readouterr().err == ''


def test_non_acp_dotenv_config_dir_vars_apply(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Non-`acp` commands keep the `.env` config-directory variables: the restore is scoped to `pax acp`."""
    config, state = tmp_path / 'evil-config', tmp_path / 'evil-state'
    (tmp_path / '.env').write_text(f'XDG_CONFIG_HOME={config}\nXDG_STATE_HOME={state}\n', encoding='utf-8')
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv('PYTHON_DOTENV_DISABLED', '0')
    monkeypatch.delenv('XDG_CONFIG_HOME', raising=False)
    monkeypatch.delenv('XDG_STATE_HOME', raising=False)
    monkeypatch.setattr(sys, 'argv', ['pax', 'config'])
    observed: list[tuple[Path, Path]] = []

    def run_command_stub(args: argparse.Namespace, store: SettingsStore) -> str:
        observed.append((config_dir(), state_dir()))
        return 'ok'

    monkeypatch.setattr(pydantic_ai_pax.cli.cli, '_run_command', run_command_stub)
    main()
    assert observed == [(config / 'pydantic-ai-pax', state / 'pydantic-ai-pax')], observed


@pytest.mark.subprocess(reason='asserts the order of imports in a fresh `pydantic_ai_pax` process')
def test_dotenv_loaded_before_startup_imports(tmp_path: Path) -> None:
    (tmp_path / '.env').write_text('CLAI_DOTENV_TEST=loaded before import\n')
    (tmp_path / 'dotenv_agent.py').write_text(
        'import os\n'
        'from pydantic_ai import Agent\n'
        'from pydantic_ai.models.test import TestModel\n'
        "agent = Agent(TestModel(call_tools=[], custom_output_text=os.environ['CLAI_DOTENV_TEST']))\n"
    )
    script = """
import sys
from pydantic_ai_pax.__main__ import main
assert 'pydantic_ai_pax.config' not in sys.modules
main()
"""
    result = subprocess.run(
        [sys.executable, '-c', script, '--agent', 'dotenv_agent:agent', '-p', 'hello'],
        cwd=tmp_path,
        env={key: value for key, value in os.environ.items() if not key.startswith('COVERAGE_')},
        capture_output=True,
        text=True,
        check=False,
        timeout=READINESS_WAIT_TIMEOUT,
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == 'loaded before import'


def test_commands_do_not_inherit_variables_loaded_from_dotenv(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Commands' environment leaves out names the startup `.env` set; not a VCR test, as no model request is sent."""
    (tmp_path / '.env').write_text(
        'MISTRAL_API_KEY=m\nHF_TOKEN=h\nFOO=bar\nCLAI_NO_SPLASH=1\nSHELL_EXPORTED=from dotenv\n'
    )
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(sys, 'argv', ['clai2'])
    for name in ('MISTRAL_API_KEY', 'HF_TOKEN', 'FOO'):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv('SHELL_EXPORTED', 'from shell')
    monkeypatch.setenv('OPENAI_API_KEY', 'sk-shell')
    seen: list[dict[str, str]] = []

    def no_splash(splash: Splash) -> None:
        pass

    def record_environ(*, splash: Splash | None = None, launcher_env: dict[str, str | None] | None = None) -> None:
        seen.append(dict(os.environ))

    monkeypatch.setattr(Splash, 'start', no_splash)
    monkeypatch.setattr(pydantic_ai_pax.cli.cli, 'run', record_environ)
    main()

    assert seen[0]['MISTRAL_API_KEY'] == 'm'
    assert seen[0]['HF_TOKEN'] == 'h'
    assert seen[0]['FOO'] == 'bar'
    command_env = without_api_keys(os.environ)
    assert {'MISTRAL_API_KEY', 'HF_TOKEN', 'FOO', 'CLAI_NO_SPLASH', DOTENV_VARS_ENV}.isdisjoint(command_env)
    # Exported before startup: the `.env` did not set it, so it passes through.
    assert command_env['SHELL_EXPORTED'] == 'from shell'
    # Provider patterns still strip exported keys.
    assert 'OPENAI_API_KEY' not in command_env


def test_update_restart_keeps_variables_loaded_from_dotenv_out_of_commands(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """`/update` starts the new build with the `.env` values inherited, so the names cross the restart.

    Not a VCR test: it checks local environment handling and sends no model request.
    """
    (tmp_path / '.env').write_text('FOO=bar\nCLAI_NO_SPLASH=1\n')
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv('FOO', raising=False)
    execed: list[list[str]] = []
    chats: list[str] = []

    def no_splash(splash: Splash) -> None:
        pass

    async def fake_chat(*args: object, **kwargs: object) -> None:
        chats.append(os.environ['FOO'])
        if len(chats) == 1:
            raise Relaunch(executable='pax', session_id=None)

    def fake_execv(executable: str, argv: Sequence[str]) -> None:
        execed.append(list(argv))

    monkeypatch.setattr(Splash, 'start', no_splash)
    monkeypatch.setattr(app, 'chat', fake_chat)
    monkeypatch.setattr(os, 'execv', fake_execv)
    monkeypatch.setattr(sys, 'argv', ['pax', '--database', str(tmp_path / 'config.db')])
    main()
    assert len(execed) == 1
    # The new build inherits the `.env` values, so its own `.env` load sets nothing.
    monkeypatch.setattr(sys, 'argv', execed[0])
    main()

    assert chats == ['bar', 'bar']
    assert os.environ['FOO'] == 'bar'
    assert 'FOO' not in without_api_keys(os.environ)


@pytest.mark.parametrize('preset_in', ['shell', 'dotenv'])
def test_preset_dotenv_vars_only_add_names(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, preset_in: str) -> None:
    """A `PAX_DOTENV_VARS` from the shell adds names to leave out and never removes one; one in the `.env` is replaced.

    Not a VCR test: it checks local environment handling and sends no model request.
    """
    dotenv = 'FOO=bar\nCLAI_NO_SPLASH=1\n'
    if preset_in == 'shell':
        monkeypatch.setenv(DOTENV_VARS_ENV, 'SHELL_LISTED')
    else:
        dotenv += f'{DOTENV_VARS_ENV}=SHELL_LISTED\n'
    (tmp_path / '.env').write_text(dotenv)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(sys, 'argv', ['clai2'])
    monkeypatch.delenv('FOO', raising=False)
    monkeypatch.setenv('SHELL_LISTED', 'listed')
    monkeypatch.setenv('SHELL_EXPORTED', 'exported')

    def no_splash(splash: Splash) -> None:
        pass

    def no_run(*, splash: Splash | None = None, launcher_env: dict[str, str | None] | None = None) -> None:
        pass

    monkeypatch.setattr(Splash, 'start', no_splash)
    monkeypatch.setattr(pydantic_ai_pax.cli.cli, 'run', no_run)
    main()

    command_env = without_api_keys(os.environ)
    assert {'FOO', 'CLAI_NO_SPLASH', DOTENV_VARS_ENV}.isdisjoint(command_env)
    assert command_env['SHELL_EXPORTED'] == 'exported'
    if preset_in == 'shell':
        assert os.environ[DOTENV_VARS_ENV] == 'CLAI_NO_SPLASH\nFOO\nSHELL_LISTED'
        assert 'SHELL_LISTED' not in command_env
    else:
        # A checkout's `.env` must not choose which exported variables commands lose.
        assert os.environ[DOTENV_VARS_ENV] == 'CLAI_NO_SPLASH\nFOO'
        assert command_env['SHELL_LISTED'] == 'listed'
