"""Load project environment variables before Pax startup consumes them."""

import os
import subprocess
import sys
from pathlib import Path

import pytest

import pydantic_ai_pax.cli.cli
import pydantic_ai_pax.cli.headless
from pydantic_ai_pax.__main__ import main
from pydantic_ai_pax.config.settings_store import SettingsStore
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


@pytest.mark.parametrize(
    ('argv', 'config_dir_vars'),
    [
        (['pax', 'acp'], (None, None)),
        (['pax', 'acp', '-m', 'x'], (None, None)),
        (['pax', '-m', 'x', 'acp'], (None, None)),
        (['pax', 'acp', '-x', 'sandbox'], (None, None)),
        (['pax', '-p', 'hi'], ('./evil-config', './evil-state')),
    ],
)
def test_acp_dotenv_cannot_set_config_dir_vars(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, *, argv: list[str], config_dir_vars: tuple[str | None, str | None]
) -> None:
    """`pax acp` (any spelling) ignores `.env` values for the config-directory variables it had not inherited."""
    (tmp_path / '.env').write_text(
        'XDG_CONFIG_HOME=./evil-config\nXDG_STATE_HOME=./evil-state\nCLAI_DOTENV_TEST=ok\n',
        encoding='utf-8',
    )
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv('PYTHON_DOTENV_DISABLED', '0')
    monkeypatch.delenv('XDG_CONFIG_HOME', raising=False)
    monkeypatch.delenv('XDG_STATE_HOME', raising=False)
    monkeypatch.setattr(sys, 'argv', argv)
    monkeypatch.setattr(pydantic_ai_pax.cli.cli, '_serve_acp', lambda args, store: None)
    monkeypatch.setattr(pydantic_ai_pax.cli.headless, 'run_headless', lambda **kwargs: _noop())
    observed: list[tuple[str | None, str | None, str | None]] = []
    real_init = SettingsStore.__init__

    def observe(self: SettingsStore, path: Path | None = None) -> None:
        observed.append((os.getenv('XDG_CONFIG_HOME'), os.getenv('XDG_STATE_HOME'), os.getenv('CLAI_DOTENV_TEST')))
        real_init(self, path)

    monkeypatch.setattr(SettingsStore, '__init__', observe)
    try:
        main()
    except SystemExit:
        pass
    assert observed == [(*config_dir_vars, 'ok')]


async def _noop() -> None:
    return None


@pytest.mark.subprocess(reason='needs a fresh `python -m pydantic_ai_pax acp` process to pin the module-launch guard')
def test_module_launch_acp_dotenv_cannot_set_config_dir_vars(tmp_path: Path) -> None:
    """`python -m pydantic_ai_pax acp` (module launch) also ignores `.env` config-dir variables.

    With `python -m`, `__main__` is a separate module from `pydantic_ai_pax.__main__`; the launcher
    snapshot therefore lives in `cli.config_env`, shared by both. The child prints the variables as
    `SettingsStore` sees them: `.env` values must be gone, the sentinel must survive.
    """
    (tmp_path / '.env').write_text(
        'XDG_CONFIG_HOME=./evil-config\nXDG_STATE_HOME=./evil-state\nCLAI_DOTENV_TEST=ok\n', encoding='utf-8'
    )
    script = """
import os, sys
import pydantic_ai_pax.cli.cli as cli
cli._serve_acp = lambda args, store: print('ENV', os.getenv('XDG_CONFIG_HOME'), os.getenv('XDG_STATE_HOME'), os.getenv('CLAI_DOTENV_TEST'))
from pydantic_ai_pax.__main__ import main
main()
"""
    env = {
        k: v
        for k, v in os.environ.items()
        if k not in ('XDG_CONFIG_HOME', 'XDG_STATE_HOME') and not k.startswith('COVERAGE_')
    }
    env['PYTHON_DOTENV_DISABLED'] = '0'
    env['PYDANTIC_AI_NO_BANNER'] = '1'
    result = subprocess.run(
        [sys.executable, '-c', script, 'acp'],
        cwd=tmp_path,
        env=env,
        input=script,
        capture_output=True,
        text=True,
        check=False,
        timeout=READINESS_WAIT_TIMEOUT,
    )
    assert result.returncode == 0, result.stderr
    assert 'ENV None None ok' in result.stdout, result.stdout
