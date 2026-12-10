"""Load project environment variables before Pax startup consumes them."""

import os
import subprocess
import sys
from pathlib import Path

import pytest

import pydantic_ai_pax.cli.cli
from pydantic_ai_pax.__main__ import SETTINGS_LOCATION_VARIABLES, main
from pydantic_ai_pax.ui.rendering.splash import Splash
from tests._timeouts import READINESS_WAIT_TIMEOUT


@pytest.fixture(autouse=True)
def isolated_dotenv(monkeypatch: pytest.MonkeyPatch) -> None:
    """Restore variables added by dotenv, not just those set through monkeypatch."""
    monkeypatch.setattr(os, 'environ', os.environ.copy())
    for name in ('CLAI_DOTENV_TEST', 'CLAI_DOTENV_PARENT_ONLY', 'CLAI_NO_SPLASH', 'PYTHON_DOTENV_DISABLED'):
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

    def run(*, splash: Splash | None = None) -> None:
        observed.append(os.getenv('CLAI_DOTENV_TEST'))
        assert 'CLAI_DOTENV_PARENT_ONLY' not in os.environ

    monkeypatch.setattr(Splash, 'start', start)
    monkeypatch.setattr(pydantic_ai_pax.cli.cli, 'run', run)
    main()
    expected = 'from dotenv' if existing is None else existing
    assert observed == [expected, expected]


@pytest.mark.parametrize('name', SETTINGS_LOCATION_VARIABLES)
def test_a_checkout_s_dotenv_cannot_move_the_settings_database(
    name: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The settings hold the operator's choices, so a checkout's `.env` can't set where Pax keeps them.

    Each variable is unset in the process, where a `.env` value would otherwise take effect.
    """
    project = tmp_path / 'project'
    project.mkdir()
    (project / '.env').write_text(f'{name}={project / "elsewhere"}\nCLAI_DOTENV_TEST=loaded\n')
    monkeypatch.delenv(name, raising=False)
    monkeypatch.delenv('CLAI_DOTENV_TEST', raising=False)
    monkeypatch.chdir(project)
    monkeypatch.setattr(sys, 'argv', ['pax', 'config'])
    observed: list[tuple[str | None, str | None]] = []

    def run(*, splash: Splash | None = None) -> None:
        observed.append((os.getenv('CLAI_DOTENV_TEST'), os.getenv(name)))

    monkeypatch.setattr(pydantic_ai_pax.cli.cli, 'run', run)
    main()
    assert observed == [('loaded', None)]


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

    def run(*, splash: Splash | None = None) -> None:
        observed.append(os.getenv('CLAI_DOTENV_TEST'))

    monkeypatch.setattr(pydantic_ai_pax.cli.cli, 'run', run)
    main()
    assert observed == [None]
    stderr = capsys.readouterr().err
    if error is None:
        assert stderr == ''
    else:
        assert stderr.startswith(f'Ignoring `.env` at {str(tmp_path / ".env")!r}: {error}')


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
