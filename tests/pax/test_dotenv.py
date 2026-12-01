"""A folder's `.env` loads only once the folder is trusted, and never moves Pax's own folders."""

import io
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from rich.console import Console

import pydantic_ai_pax.cli.cli as cli
from pydantic_ai_pax.app import _decide_trust  # pyright: ignore[reportPrivateUsage]
from pydantic_ai_pax.config.settings_store import SettingsStore
from pydantic_ai_pax.dotenv_loading import load_project_dotenv
from pydantic_ai_pax.paths import config_dir
from pydantic_ai_pax.runtime.workspace_trust import WorkspaceTrust, trust_scope


@pytest.fixture(autouse=True)
def isolated_dotenv(monkeypatch: pytest.MonkeyPatch) -> None:
    """Restore variables added by dotenv, not just those set through monkeypatch."""
    monkeypatch.setattr(os, 'environ', os.environ.copy())
    for name in ('CLAI_DOTENV_TEST', 'CLAI_DOTENV_PARENT_ONLY', 'CLAI_NO_SPLASH', 'PYTHON_DOTENV_DISABLED'):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv('PYDANTIC_AI_NO_BANNER', '1')


@pytest.mark.parametrize('nested', [False, True])
@pytest.mark.parametrize('existing', [None, '', 'from shell'])
def test_loads_nearest_dotenv(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, *, nested: bool, existing: str | None
) -> None:
    project = tmp_path / 'project'
    directory = project / 'nested' if nested else project
    directory.mkdir(parents=True)
    (tmp_path / '.env').write_text('CLAI_DOTENV_PARENT_ONLY=ignored\n')
    (project / '.env').write_text("CLAI_DOTENV_TEST='from dotenv'\n")
    monkeypatch.chdir(directory)
    if existing is not None:
        monkeypatch.setenv('CLAI_DOTENV_TEST', existing)
    load_project_dotenv()
    assert os.environ['CLAI_DOTENV_TEST'] == ('from dotenv' if existing is None else existing)
    assert 'CLAI_DOTENV_PARENT_ONLY' not in os.environ


@pytest.mark.parametrize('name', ['XDG_CONFIG_HOME', 'XDG_STATE_HOME'])
def test_dotenv_cannot_move_pax_folders(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], name: str
) -> None:
    monkeypatch.delenv('XDG_CONFIG_HOME', raising=False)
    monkeypatch.delenv('XDG_STATE_HOME', raising=False)
    before = config_dir()
    (tmp_path / '.env').write_text(f'{name}={tmp_path / "elsewhere"}\nCLAI_DOTENV_TEST=kept\n')
    monkeypatch.chdir(tmp_path)
    load_project_dotenv()
    assert config_dir() == before
    assert name not in os.environ
    assert os.environ['CLAI_DOTENV_TEST'] == 'kept'
    assert f'Ignoring {name} in the `.env` at' in capsys.readouterr().err


def test_real_environment_can_still_move_pax_folders(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    (tmp_path / '.env').write_text('XDG_CONFIG_HOME=/from/dotenv\n')
    monkeypatch.setenv('XDG_CONFIG_HOME', str(tmp_path / 'real'))
    monkeypatch.chdir(tmp_path)
    load_project_dotenv()
    assert config_dir() == tmp_path / 'real' / 'pydantic-ai-pax'


def launch(monkeypatch: pytest.MonkeyPatch, folder: Path, database: Path, *argv: str) -> list[str | None]:
    """Run `pax` from `folder` through `cli.run`, up to the subcommand, noting what it saw of the `.env`."""
    monkeypatch.chdir(folder)
    monkeypatch.setattr(sys, 'argv', ['pax', '--database', str(database), *argv])
    seen: list[str | None] = []

    def command(args: object, store: object) -> str:
        seen.append(os.getenv('CLAI_DOTENV_TEST'))
        return ''

    monkeypatch.setattr(cli, '_run_command', command)
    cli.run(splash=None)
    return seen


@pytest.fixture
def folder(tmp_path: Path) -> Path:
    project = tmp_path / 'project'
    project.mkdir()
    (project / '.env').write_text('CLAI_DOTENV_TEST=from dotenv\n')
    return project


@pytest.mark.parametrize('decision', [None, False])
def test_untrusted_folder_dotenv_is_not_loaded(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    folder: Path,
    decision: bool | None,
) -> None:
    database = tmp_path / 'config.db'
    if decision is not None:
        SettingsStore(database).set_workspace_trust(trust_scope(folder).key, trusted=decision)
    assert launch(monkeypatch, folder, database, 'config') == [None]
    assert 'CLAI_DOTENV_TEST' not in os.environ
    assert 'as its folder is not trusted. Start `pax` there and answer Yes to trust it.' in capsys.readouterr().err


def test_trusted_folder_dotenv_is_loaded_headless(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], folder: Path
) -> None:
    database = tmp_path / 'config.db'
    SettingsStore(database).set_workspace_trust(trust_scope(folder).key, trusted=True)
    assert launch(monkeypatch, folder, database, 'config') == ['from dotenv']
    assert capsys.readouterr().err == ''


async def test_dotenv_loads_after_yes_at_the_trust_prompt(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, folder: Path
) -> None:
    store = SettingsStore(tmp_path / 'config.db')
    trust = WorkspaceTrust.saved(store, folder)
    monkeypatch.chdir(folder)
    monkeypatch.setattr('sys.stdin.isatty', lambda: True)

    async def decide(trust: WorkspaceTrust, *, trusted: bool) -> None:
        trust.decide(store, trusted=trusted)

    shell: Any = SimpleNamespace(
        session=SimpleNamespace(trust=trust, workspace=str(folder)), process=SimpleNamespace(decide_trust=decide)
    )

    async def yes(details: str) -> bool:
        assert 'CLAI_DOTENV_TEST' not in os.environ, 'nothing is loaded before the answer'
        return True

    console = Console(file=io.StringIO(), force_terminal=True)
    await _decide_trust(shell, console=console, ask=yes)
    assert os.environ['CLAI_DOTENV_TEST'] == 'from dotenv'


async def test_dotenv_stays_unloaded_after_no_at_the_trust_prompt(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, folder: Path
) -> None:
    store = SettingsStore(tmp_path / 'config.db')
    trust = WorkspaceTrust.saved(store, folder)
    monkeypatch.chdir(folder)
    monkeypatch.setattr('sys.stdin.isatty', lambda: True)

    async def decide(trust: WorkspaceTrust, *, trusted: bool) -> None:
        trust.decide(store, trusted=trusted)

    shell: Any = SimpleNamespace(
        session=SimpleNamespace(trust=trust, workspace=str(folder)), process=SimpleNamespace(decide_trust=decide)
    )

    async def no(details: str) -> bool:
        return False

    output = io.StringIO()
    await _decide_trust(shell, console=Console(file=output, force_terminal=True, width=300), ask=no)
    assert 'CLAI_DOTENV_TEST' not in os.environ
    assert 'as its folder is not trusted' in output.getvalue()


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
def test_dotenv_without_values(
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

        monkeypatch.setattr('pydantic_ai_pax.dotenv_loading.load_dotenv', unreadable)
    elif state == 'fifo':
        os.mkfifo(tmp_path / '.env')
        monkeypatch.setattr('pydantic_ai_pax.dotenv_loading.load_dotenv', pytest.fail)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv('PYTHON_DOTENV_DISABLED', '1' if state == 'disabled' else '0')
    load_project_dotenv()
    assert os.getenv('CLAI_DOTENV_TEST') is None
    stderr = capsys.readouterr().err
    if error is None:
        assert stderr == ''
    else:
        assert stderr.startswith(f'Ignoring `.env` at {str(tmp_path / ".env")!r}: {error}')


@pytest.mark.subprocess(reason='asserts the order of imports in a fresh `pydantic_ai_pax` process')
def test_trusted_dotenv_loaded_before_startup_imports(tmp_path: Path) -> None:
    config = tmp_path / 'config'
    SettingsStore(config / 'pydantic-ai-pax' / 'config.db').set_workspace_trust(trust_scope(tmp_path).key, trusted=True)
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
        env={
            **{key: value for key, value in os.environ.items() if not key.startswith('COVERAGE_')},
            'XDG_CONFIG_HOME': str(config),
        },
        capture_output=True,
        text=True,
        check=False,
        timeout=15,
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == 'loaded before import'
