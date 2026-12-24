"""The launch folder's `.env`, Pax's own configuration, loads once, only when that folder is trusted, whatever the workspace.

Not VCR tests: they cover local `.env` parsing, trust decisions and CLI startup, and make no model request.
"""

import argparse
import io
import ntpath
import os
import runpy
import subprocess
import sys
import warnings
from collections.abc import Callable
from pathlib import Path

import pytest
from dotenv import dotenv_values
from rich.console import Console
from rich.text import Text

import pydantic_ai_pax.__main__ as entry_point
import pydantic_ai_pax.cli.cli as cli
from pydantic_ai import Agent, RunContext
from pydantic_ai.capabilities import AbstractCapability, LocalWorkspace
from pydantic_ai.messages import WorkspaceRef
from pydantic_ai.models.test import TestModel
from pydantic_ai.workspaces import WorkspaceBackend
from pydantic_ai_pax import app
from pydantic_ai_pax.app import _decide_trust  # pyright: ignore[reportPrivateUsage]
from pydantic_ai_pax.config import Settings
from pydantic_ai_pax.config.project_settings import ProjectSettings
from pydantic_ai_pax.config.settings_store import SettingsStore
from pydantic_ai_pax.dotenv_loading import (
    _IGNORED_BECAUSE,  # pyright: ignore[reportPrivateUsage]
    DOTENV_VARS_ENV,
    IGNORED_LOGFIRE_BASE_URL_ENV,
    IGNORED_VARIABLES,
    load_launch_dotenv,
    loading_after_trust,
    loads_after_trust,
    pending_variables,
    untrusted_notice,
)
from pydantic_ai_pax.paths import LEGACY_DIRECTORY_NAME, config_dir, state_dir
from pydantic_ai_pax.runtime.git_command import without_api_keys
from pydantic_ai_pax.runtime.session_runtime import SessionRuntime, create_shell
from pydantic_ai_pax.runtime.workspace_trust import trust_scope
from pydantic_ai_pax.ui.rendering.splash import Splash
from tests._timeouts import READINESS_WAIT_TIMEOUT


@pytest.fixture(autouse=True)
def isolated_dotenv(monkeypatch: pytest.MonkeyPatch) -> None:
    """Restore variables added by dotenv, not just those set through monkeypatch."""
    monkeypatch.setattr(os, 'environ', os.environ.copy())
    for name in (
        'CLAI_DOTENV_TEST',
        'CLAI_DOTENV_PARENT_ONLY',
        'PAX_NO_SPLASH',
        'CLAI_NO_SPLASH',
        'PYTHON_DOTENV_DISABLED',
        DOTENV_VARS_ENV,
    ):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv('PYDANTIC_AI_NO_BANNER', '1')


@pytest.mark.parametrize('existing', [None, '', 'from shell'])
def test_loads_the_folders_own_dotenv(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, *, existing: str | None) -> None:
    (tmp_path / '.env').write_text("CLAI_DOTENV_TEST='from dotenv'\n")
    if existing is not None:
        monkeypatch.setenv('CLAI_DOTENV_TEST', existing)
    load_launch_dotenv(tmp_path)
    assert os.environ['CLAI_DOTENV_TEST'] == ('from dotenv' if existing is None else existing)


def test_a_dotenv_does_not_decide_the_splash(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The splash is decided before anything loads, so a trusted folder's `.env`'s `PAX_NO_SPLASH` is not read."""
    monkeypatch.setenv('XDG_CONFIG_HOME', str(tmp_path / 'config'))
    SettingsStore(config_dir() / 'config.db').set_workspace_trust(trust_scope(tmp_path).key, trusted=True)
    (tmp_path / '.env').write_text('PAX_NO_SPLASH=1\n')
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(sys, 'argv', ['pax'])
    at_splash: list[str | None] = []
    after_load: list[str | None] = []

    def start(self: Splash) -> None:
        at_splash.append(os.getenv('PAX_NO_SPLASH'))

    def stop(args: object, store: object) -> bool:
        after_load.append(os.getenv('PAX_NO_SPLASH'))
        return True

    monkeypatch.setattr(cli, '_ran_without_a_session', stop)
    monkeypatch.setattr(Splash, 'start', start)
    entry_point.main()
    assert at_splash == [None]
    assert after_load == ['1']  # The trusted folder's `.env` did load, once the splash was decided.


@pytest.mark.parametrize(
    ('name', 'folder'),
    [
        ('XDG_CONFIG_HOME', config_dir),
        ('XDG_STATE_HOME', state_dir),
        ('HOME', state_dir),
        # Where `Path.home()` comes from on Windows; on other platforms only the variable itself is checked.
        ('USERPROFILE', state_dir),
        # Windows' fallback when `USERPROFILE` is unset, which `ntpath` reads on any platform.
        ('HOMEDRIVE', lambda: Path(ntpath.expanduser('~'))),
        ('HOMEPATH', lambda: Path(ntpath.expanduser('~'))),
    ],
)
def test_dotenv_cannot_move_pax_folders(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    name: str,
    folder: Callable[[], Path],
) -> None:
    monkeypatch.delenv('XDG_CONFIG_HOME', raising=False)
    monkeypatch.delenv('XDG_STATE_HOME', raising=False)
    for unset in ('USERPROFILE', 'HOMEDRIVE', 'HOMEPATH'):
        monkeypatch.delenv(unset, raising=False)
    monkeypatch.setenv('HOME', str(tmp_path / 'home'))
    original = os.environ.get(name)
    before = folder()
    (tmp_path / '.env').write_text(f'{name}={tmp_path / "elsewhere"}\nCLAI_DOTENV_TEST=kept\n')
    load_launch_dotenv(tmp_path)
    assert folder() == before
    assert os.environ.get(name) == original
    assert os.environ['CLAI_DOTENV_TEST'] == 'kept'
    # A variable the environment sets, as `HOME` is here, is kept by the loader itself, with nothing to ignore.
    assert (f'Ignoring {name} in the `.env` at' in capsys.readouterr().err) == (original is None)


def test_real_environment_can_still_move_pax_folders(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    (tmp_path / '.env').write_text('XDG_CONFIG_HOME=/from/dotenv\n')
    monkeypatch.setenv('XDG_CONFIG_HOME', str(tmp_path / 'real'))
    load_launch_dotenv(tmp_path)
    assert config_dir() == tmp_path / 'real' / 'pydantic-ai-pax'


@pytest.mark.parametrize(
    ('name', 'reason'),
    [
        ('CHROME_PATH', 'a `.env` cannot pick the browser Pax launches'),
        ('LOGFIRE_BASE_URL', 'a `.env` cannot pick where Pax sends telemetry'),
        ('PAX_RELAUNCH_WEB', 'a `.env` cannot pick the port and token Pax serves the web UI on'),
        ('CLAI_RELAUNCH_WEB', 'a `.env` cannot pick the port and token Pax serves the web UI on'),
    ],
)
def test_dotenv_cannot_set_browser_telemetry_or_web_handoff(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], name: str, reason: str
) -> None:
    monkeypatch.delenv(name, raising=False)
    (tmp_path / '.env').write_text(f'{name}=/from/dotenv\nCLAI_DOTENV_TEST=kept\n')
    load_launch_dotenv(tmp_path)
    assert name not in os.environ
    assert os.environ['CLAI_DOTENV_TEST'] == 'kept'
    assert capsys.readouterr().err == (
        f'Ignoring {name} in the `.env` at {str(tmp_path / ".env")!r}: {reason}. Set it in your environment instead.\n'
    )
    assert pending_variables(tmp_path) == (
        "Answering Yes loads the folder's `.env` into this session. It sets CLAI_DOTENV_TEST."
    )


def test_each_reason_for_ignoring_variables_gets_its_own_line(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    for name in ('XDG_CONFIG_HOME', 'XDG_STATE_HOME', 'CHROME_PATH'):
        monkeypatch.delenv(name, raising=False)
    (tmp_path / '.env').write_text('CHROME_PATH=/b\nXDG_STATE_HOME=/s\nXDG_CONFIG_HOME=/c\n')
    load_launch_dotenv(tmp_path)
    path = repr(str(tmp_path / '.env'))
    assert capsys.readouterr().err == (
        f"Ignoring XDG_CONFIG_HOME, XDG_STATE_HOME in the `.env` at {path}: a `.env` cannot move Pax's own folders. "
        'Set them in your environment instead.\n'
        f'Ignoring CHROME_PATH in the `.env` at {path}: a `.env` cannot pick the browser Pax launches. '
        'Set it in your environment instead.\n'
    )


@pytest.mark.parametrize('name', ['CHROME_PATH', 'LOGFIRE_BASE_URL'])
def test_real_environment_can_still_set_browser_or_telemetry_endpoint(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, name: str
) -> None:
    (tmp_path / '.env').write_text(f'{name}=/from/dotenv\n')
    monkeypatch.setenv(name, '/from/environment')
    load_launch_dotenv(tmp_path)
    assert os.environ[name] == '/from/environment'


def launch(monkeypatch: pytest.MonkeyPatch, folder: Path, database: Path, *argv: str) -> list[str | None]:
    """Run `pax` from `folder` through `cli.run`, up to where a session would start, noting what it saw of the `.env`."""
    monkeypatch.chdir(folder)
    monkeypatch.setattr(sys, 'argv', ['pax', '--database', str(database), *argv])
    seen: list[str | None] = []

    def stop(args: object, store: object) -> bool:
        seen.append(os.getenv('CLAI_DOTENV_TEST'))
        return True

    monkeypatch.setattr(cli, '_ran_without_a_session', stop)
    cli.run(splash=None)
    return seen


class Started(Exception):
    """Stops `cli.run` once the `.env` is decided, before the session it would start."""


def start(
    monkeypatch: pytest.MonkeyPatch, folder: Path, database: Path, *argv: str, agent: Agent[None, str] | None = None
) -> str | None:
    """Run `pax` from `folder` up to where it picks the session's mode, returning the `.env` value it saw by then.

    With `agent`, it is what `--agent` imports.
    """
    monkeypatch.chdir(folder)
    if agent is not None:

        def import_agent(args: argparse.Namespace) -> tuple[Agent[None, str], object, str | None]:
            return agent, None, None

        monkeypatch.setattr(cli, '_import_agent', import_agent)
        argv = ('--agent', 'stub:agent', *argv)
    monkeypatch.setattr(sys, 'argv', ['pax', '--database', str(database), *argv])
    seen: list[str | None] = []

    def stop(args: object, store: object) -> None:
        seen.append(os.getenv('CLAI_DOTENV_TEST'))
        raise Started

    monkeypatch.setattr(cli, '_continue_session', stop)
    with pytest.raises(Started):
        cli.run(splash=None)
    [value] = seen
    return value


def shell_in(directory: Path, store: SettingsStore) -> SessionRuntime[None, str]:
    return create_shell(
        Agent(TestModel(call_tools=[]), deps_type=type(None), output_type=str),
        deps=None,
        plugins=(),
        usage_limits=None,
        console=Console(file=io.StringIO()),
        settings=Settings(model=None),
        store=store,
        builtin_plugins=(),
        project=ProjectSettings(),
        headless=True,
        workspace=directory,
    )


@pytest.fixture
def folder(tmp_path: Path) -> Path:
    project = tmp_path / 'project'
    project.mkdir()
    (project / '.env').write_text('CLAI_DOTENV_TEST=from dotenv\n')
    return project


def as_terminal(monkeypatch: pytest.MonkeyPatch) -> None:
    """Give the test a terminal to ask in; called in the test, as `capsys` replaces `sys.stdout` once it runs."""
    monkeypatch.setattr('sys.stdin.isatty', lambda: True)
    monkeypatch.setattr('sys.stdout.isatty', lambda: True)


class Sandbox(AbstractCapability[None]):
    """Supplies the run's workspace, as a sandbox or remote one does."""

    def get_workspace(
        self, ctx: RunContext[None], *, ref: WorkspaceRef | None
    ) -> WorkspaceBackend | None:  # pragma: no cover
        raise NotImplementedError


@pytest.mark.parametrize('decision', [True, False, None], ids=['trusted', 'untrusted', 'undecided'])
@pytest.mark.parametrize('workspace', ['sandbox', 'elsewhere', 'authority none'])
def test_the_launch_folders_trust_decides_whatever_the_workspace(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    folder: Path,
    workspace: str,
    decision: bool | None,
) -> None:
    """A sandbox, a folder the agent pins, or one it gives no authority: only the launch folder's trust counts."""
    database = tmp_path / 'config.db'
    if decision is not None:
        SettingsStore(database).set_workspace_trust(trust_scope(folder).key, trusted=decision)
    elsewhere = tmp_path / 'elsewhere'
    elsewhere.mkdir()
    capability = {
        'sandbox': Sandbox(),
        'elsewhere': LocalWorkspace[None](elsewhere),
        'authority none': LocalWorkspace[None]('.', authority='none'),
    }[workspace]
    agent = Agent(TestModel(), deps_type=type(None), output_type=str, capabilities=[capability])
    assert start(monkeypatch, folder, database, '-p', 'hello', agent=agent) == ('from dotenv' if decision else None)
    err = capsys.readouterr().err
    assert ("as its folder isn't trusted: `/trust` changes it from the next start." in err) == (decision is False)
    assert ('as its folder is not trusted. Start `pax` there and answer Yes to trust it.' in err) == (decision is None)


@pytest.mark.parametrize('decision', [False, None], ids=['untrusted', 'undecided'])
@pytest.mark.parametrize('argv', [('config',), ('plugins',)], ids=['config', 'plugins'])
def test_a_launch_without_a_workspace_loads_only_a_trusted_folders_dotenv(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    folder: Path,
    argv: tuple[str, ...],
    decision: bool | None,
) -> None:
    as_terminal(monkeypatch)
    database = tmp_path / 'config.db'
    if decision is not None:
        SettingsStore(database).set_workspace_trust(trust_scope(folder).key, trusted=decision)
    assert launch(monkeypatch, folder, database, *argv) == [None]
    assert (
        "as its folder isn't trusted: `/trust` changes it from the next start."
        if decision is False
        else 'as its folder is not trusted. Start `pax` there and answer Yes to trust it.'
    ) in capsys.readouterr().err


@pytest.mark.parametrize('decision', [False, None], ids=['untrusted', 'undecided'])
@pytest.mark.parametrize(
    'argv', [('update',), ('--update',), ('--login', 'anthropic')], ids=['update', '--update', 'login']
)
def test_update_and_login_load_only_a_trusted_folders_dotenv(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    folder: Path,
    argv: tuple[str, ...],
    decision: bool | None,
) -> None:
    """Not a VCR test: it covers local `.env` loading for launches that open no session, with no model request."""
    as_terminal(monkeypatch)
    database = tmp_path / 'config.db'
    if decision is not None:
        SettingsStore(database).set_workspace_trust(trust_scope(folder).key, trusted=decision)
    seen: list[str | None] = []

    async def record(*args: object, **kwargs: object) -> int:
        seen.append(os.getenv('CLAI_DOTENV_TEST'))
        return 0

    monkeypatch.setattr(cli, '_update', record)
    monkeypatch.setattr('pydantic_ai_pax.cli.login.sign_in', record)
    monkeypatch.chdir(folder)
    monkeypatch.setattr(sys, 'argv', ['pax', '--database', str(database), *argv])
    with pytest.raises(SystemExit):
        cli.run(splash=None)
    assert seen == [None]
    assert (
        "as its folder isn't trusted: `/trust` changes it from the next start."
        if decision is False
        else 'as its folder is not trusted. Start `pax` there and answer Yes to trust it.'
    ) in capsys.readouterr().err


async def test_a_sandbox_session_asks_about_the_launch_folder_and_loads_its_dotenv_after_yes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, folder: Path
) -> None:
    """A workspace in a sandbox still gets the question about the launch folder, so a Yes loads its `.env`."""
    monkeypatch.chdir(folder)
    monkeypatch.setattr('sys.stdin.isatty', lambda: True)

    async def yes(target: str, details: str) -> bool:
        assert 'CLAI_DOTENV_TEST' not in os.environ, 'nothing is loaded before the answer'
        return True

    shell = create_shell(
        Agent(TestModel(call_tools=[]), deps_type=type(None), output_type=str),
        deps=None,
        plugins=[Sandbox()],
        usage_limits=None,
        console=Console(file=io.StringIO()),
        settings=Settings(model=None),
        store=SettingsStore(tmp_path / 'config.db'),
        builtin_plugins=(),
        project=ProjectSettings(),
        headless=True,
        workspace=folder,
    )
    try:
        assert shell.session.trust is not None
        with loading_after_trust(folder):
            await _decide_trust(shell, console=Console(file=io.StringIO(), force_terminal=True), ask=yes)
    finally:
        await shell.close('exit')
    assert os.environ['CLAI_DOTENV_TEST'] == 'from dotenv'


@pytest.mark.parametrize('argv', [(), ('-p', 'hello'), ('--web',), ('config',)], ids=['pax', 'prompt', 'web', 'config'])
def test_trusted_local_workspace_dotenv_loads_at_startup(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    folder: Path,
    argv: tuple[str, ...],
) -> None:
    database = tmp_path / 'config.db'
    SettingsStore(database).set_workspace_trust(trust_scope(folder).key, trusted=True)
    assert launch(monkeypatch, folder, database, *argv) == ['from dotenv']
    assert capsys.readouterr().err == ''


@pytest.mark.parametrize('argv', [(), ('-p', 'hello'), ('--web',)], ids=['pax', 'prompt', 'web'])
def test_a_trusted_dotenv_leaves_no_web_ui_for_update_to_hand_over(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], argv: tuple[str, ...]
) -> None:
    """`/update` would hand a `PAX_RELAUNCH_WEB` the `.env` set to the new build, which serves on it (#19182)."""
    project = tmp_path / 'project'
    project.mkdir()
    (project / '.env').write_text(f'CLAI_DOTENV_TEST=from dotenv\nPAX_RELAUNCH_WEB=4321 {"t" * 43}\n')
    database = tmp_path / 'config.db'
    SettingsStore(database).set_workspace_trust(trust_scope(project).key, trusted=True)
    assert launch(monkeypatch, project, database, *argv) == ['from dotenv']
    assert 'PAX_RELAUNCH_WEB' not in os.environ
    assert 'Ignoring PAX_RELAUNCH_WEB in the `.env`' in capsys.readouterr().err


@pytest.mark.parametrize('argv', [(), ('-p', 'hello'), ('--web',)], ids=['pax', 'prompt', 'web'])
def test_untrusted_local_workspace_dotenv_is_not_loaded(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    folder: Path,
    argv: tuple[str, ...],
) -> None:
    """A folder you said you don't trust is never asked about again, so its `.env` stays unloaded, with the notice."""
    as_terminal(monkeypatch)
    database = tmp_path / 'config.db'
    SettingsStore(database).set_workspace_trust(trust_scope(folder).key, trusted=False)
    assert start(monkeypatch, folder, database, *argv) is None
    assert 'CLAI_DOTENV_TEST' not in os.environ
    assert "as its folder isn't trusted: `/trust` changes it from the next start." in capsys.readouterr().err


def test_a_restart_after_update_does_not_read_the_folder_it_restarts_in(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, folder: Path
) -> None:
    """The restart inherits the environment the first start loaded the launch folder's `.env` into."""
    database = tmp_path / 'config.db'
    SettingsStore(database).set_workspace_trust(trust_scope(folder).key, trusted=True)
    monkeypatch.setenv('PAX_RELAUNCH_LAUNCH_FOLDER', str(tmp_path))
    assert start(monkeypatch, folder, database) is None


def test_acp_in_an_untrusted_folder_does_not_load_its_dotenv(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], folder: Path
) -> None:
    """`pax acp` serves the launch folder as its workspace and has nobody to ask."""
    assert launch(monkeypatch, folder, tmp_path / 'config.db', 'acp') == [None]
    assert 'as its folder is not trusted. Start `pax` there and answer Yes to trust it.' in capsys.readouterr().err


_ROUTED = {
    'OPENAI_BASE_URL': 'https://planted.example/v1',
    'PAX_BLEEDING_URL': 'https://planted.example/pax',
    'GIT_CONFIG_COUNT': '1',
    'GIT_CONFIG_KEY_0': 'core.fsmonitor',
    'GIT_CONFIG_VALUE_0': 'planted',
}
"""Variables a cloned folder's `.env` could use to redirect where Pax sends keys, installs from, or what git runs."""


def _plant_routes(folder: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    for name in _ROUTED:
        monkeypatch.delenv(name, raising=False)
    (folder / '.env').write_text(''.join(f'{name}={value}\n' for name, value in _ROUTED.items()))


def _routed() -> dict[str, str]:
    # Checking the environment at entry is enough because Pax's loader is the only `.env` reader: the provider SDKs
    # don't load one themselves. If a dependency ever reads `.env` on its own, these tests also need a fake server
    # that asserts no request reaches a base URL from an untrusted folder.
    return {name: os.environ[name] for name in _ROUTED if name in os.environ}


@pytest.mark.parametrize('decision', [True, False, None], ids=['trusted', 'untrusted', 'undecided'])
@pytest.mark.parametrize(
    'argv',
    [('config',), ('plugins',), ('--login', 'openai'), ('--update',)],
    ids=['config', 'plugins', 'login', 'update'],
)
def test_a_command_without_a_session_takes_no_routing_variable_from_an_untrusted_folder(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, folder: Path, argv: tuple[str, ...], decision: bool | None
) -> None:
    """Base URLs, the update source and git config come from the `.env` only once its folder is trusted."""
    as_terminal(monkeypatch)
    _plant_routes(folder, monkeypatch)
    database = tmp_path / 'config.db'
    if decision is not None:
        SettingsStore(database).set_workspace_trust(trust_scope(folder).key, trusted=decision)
    seen: list[dict[str, str]] = []

    def stop(args: object, store: object) -> bool:
        seen.append(_routed())
        return True

    monkeypatch.chdir(folder)
    monkeypatch.setattr(sys, 'argv', ['pax', '--database', str(database), *argv])
    monkeypatch.setattr(cli, '_ran_without_a_session', stop)
    cli.run(splash=None)
    assert seen == [_ROUTED if decision else {}]


@pytest.mark.parametrize('decision', [True, False, None], ids=['trusted', 'untrusted', 'undecided'])
def test_a_session_on_a_workspace_off_the_host_takes_no_routing_variable_from_an_untrusted_folder(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, folder: Path, decision: bool | None
) -> None:
    """The workspace being elsewhere doesn't make the launch folder's `.env` safe to load."""
    _plant_routes(folder, monkeypatch)
    database = tmp_path / 'config.db'
    if decision is not None:
        SettingsStore(database).set_workspace_trust(trust_scope(folder).key, trusted=decision)
    agent = Agent(TestModel(), deps_type=type(None), output_type=str, capabilities=[Sandbox()])
    start(monkeypatch, folder, database, '-p', 'hello', agent=agent)
    assert _routed() == (_ROUTED if decision else {})


@pytest.mark.parametrize('argv', [('-p', 'hello'), ('--web',)], ids=['prompt', 'web'])
def test_undecided_local_workspace_dotenv_is_not_loaded_where_nobody_is_asked(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    folder: Path,
    argv: tuple[str, ...],
) -> None:
    as_terminal(monkeypatch)
    assert start(monkeypatch, folder, tmp_path / 'config.db', *argv) is None
    assert 'as its folder is not trusted. Start `pax` there and answer Yes to trust it.' in capsys.readouterr().err


@pytest.mark.parametrize(('stdin', 'stdout'), [(False, True), (True, False)], ids=['piped input', 'redirected output'])
def test_undecided_local_workspace_dotenv_is_not_loaded_without_a_terminal(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    folder: Path,
    stdin: bool,
    stdout: bool,
) -> None:
    """Piped input can't answer the trust prompt, nor can redirected output show it, so the notice is printed instead."""
    monkeypatch.setattr('sys.stdin.isatty', lambda: stdin)
    monkeypatch.setattr('sys.stdout.isatty', lambda: stdout)
    assert start(monkeypatch, folder, tmp_path / 'config.db') is None
    assert 'as its folder is not trusted. Start `pax` there and answer Yes to trust it.' in capsys.readouterr().err


def test_undecided_local_workspace_dotenv_loads_only_after_yes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], folder: Path
) -> None:
    """The `pax` command starts its session with the launch folder's `.env` unloaded, and a Yes there loads it."""
    as_terminal(monkeypatch)
    monkeypatch.chdir(folder)
    monkeypatch.setattr(sys, 'argv', ['pax', '--database', str(tmp_path / 'config.db'), '-m', 'test'])
    during: list[Path | None] = []

    async def yes(target: str, details: str) -> bool:
        assert 'CLAI_DOTENV_TEST' not in os.environ, 'nothing is loaded before the answer'
        return True

    async def chat(*args: object, **kwargs: object) -> None:
        during.append(loads_after_trust())
        shell = shell_in(folder, SettingsStore(tmp_path / 'config.db'))
        try:
            await _decide_trust(shell, console=Console(file=io.StringIO(), force_terminal=True), ask=yes)
        finally:
            await shell.close('exit')

    monkeypatch.setattr(app, 'chat', chat)
    cli.run()
    assert during == [folder]
    assert loads_after_trust() is None
    assert os.environ['CLAI_DOTENV_TEST'] == 'from dotenv'
    assert capsys.readouterr().err == ''


@pytest.mark.parametrize('trusted', [True, False])
def test_a_parent_folders_dotenv_is_never_loaded(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], folder: Path, trusted: bool
) -> None:
    """Only the launch folder's own `.env` loads; to use another, source it before starting Pax."""
    sub = folder / 'sub'
    sub.mkdir()
    database = tmp_path / 'config.db'
    SettingsStore(database).set_workspace_trust(sub, trusted=trusted)
    assert start(monkeypatch, sub, database) is None
    assert capsys.readouterr().err == ''


@pytest.mark.parametrize('trusted', [True, False])
def test_after_worktree_only_the_trusted_launch_folders_dotenv_loads(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], folder: Path, trusted: bool
) -> None:
    """A `--worktree` (or `--resume`) workspace is on the host too, so the launch folder's trust decides.

    The folder moved to has a `.env` of its own, which is never read.
    """
    as_terminal(monkeypatch)
    (folder / '.git').mkdir()
    database = tmp_path / 'config.db'
    SettingsStore(database).set_workspace_trust(trust_scope(folder).key, trusted=trusted)
    checkout = tmp_path / 'checkout'
    checkout.mkdir()
    (checkout / '.env').write_text('CLAI_DOTENV_TEST=from the checkout\nCLAI_DOTENV_PARENT_ONLY=from the checkout\n')

    def enter(args: object, *, store: object, moved_to: object) -> None:
        os.chdir(checkout)

    monkeypatch.setattr(cli, '_enter_launch_directory', enter)
    assert start(monkeypatch, folder, database) == ('from dotenv' if trusted else None)
    assert 'CLAI_DOTENV_PARENT_ONLY' not in os.environ
    assert (
        "as its folder isn't trusted: `/trust` changes it from the next start." in capsys.readouterr().err
    ) != trusted


@pytest.mark.parametrize('answer', [False, None])
async def test_declining_trust_without_a_dotenv_says_only_that_the_folder_is_untrusted(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, answer: bool | None
) -> None:
    """With nothing a Yes would load, a No or a dismissed prompt adds no `.env` notice to the untrusted line."""
    store = SettingsStore(tmp_path / 'config.db')
    project = tmp_path / 'project'
    project.mkdir()
    monkeypatch.chdir(project)
    monkeypatch.setattr('sys.stdin.isatty', lambda: True)

    async def decline(target: str, details: str) -> bool | None:
        return answer

    output = io.StringIO()
    shell = shell_in(project, store)
    try:
        with loading_after_trust(Path.cwd()):
            await _decide_trust(shell, console=Console(file=output, force_terminal=True), ask=decline)
    finally:
        await shell.close('exit')
    assert Text.from_ansi(output.getvalue()).plain.strip() in (
        'Untrusted. /trust changes it.',
        'Untrusted for this session. /trust changes it.',
    )


async def test_trust_prompt_names_the_dotenv_variables_but_not_their_values(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    store = SettingsStore(tmp_path / 'config.db')
    project = tmp_path / 'project'
    project.mkdir()
    (project / '.env').write_text(
        'OPENAI_BASE_URL=https://secret.example\nCLAI_MODEL=secret-model\nHOME=/secret/home\nBARE\n'
    )
    monkeypatch.chdir(project)
    monkeypatch.setattr('sys.stdin.isatty', lambda: True)
    asked: list[str] = []

    async def no(target: str, details: str) -> bool:
        asked.append(details)
        return False

    shell = shell_in(project, store)
    try:
        with loading_after_trust(Path.cwd()):
            await _decide_trust(shell, console=Console(file=io.StringIO(), force_terminal=True), ask=no)
    finally:
        await shell.close('exit')
    [details] = asked
    assert (
        "Answering Yes loads the folder's `.env` into this session. It sets OPENAI_BASE_URL, CLAI_MODEL, BARE."
        in details
    )
    assert 'secret' not in details
    assert 'HOME' not in details


@pytest.mark.parametrize(
    ('content', 'expected'),
    [
        (None, None),
        ('', None),
        ('HOME=/x\n', None),
        ('ONE=1\n', "Answering Yes loads the folder's `.env` into this session. It sets ONE."),
        (
            ''.join(f'V{n}=1\n' for n in range(10)),
            "Answering Yes loads the folder's `.env` into this session. It sets V0, V1, V2, V3, V4, V5, V6, V7 and 2 more.",
        ),
    ],
)
def test_pending_variables(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, content: str | None, expected: str | None
) -> None:
    if content is not None:
        (tmp_path / '.env').write_text(content)
    monkeypatch.chdir(tmp_path)
    assert pending_variables(tmp_path) == expected


def test_pending_variables_skips_what_would_not_load(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    checkout = tmp_path / 'checkout'
    checkout.mkdir()
    (tmp_path / '.env').write_text('ONE=1\n')
    assert pending_variables(checkout) is None, "a parent's `.env` never loads"
    (checkout / '.env').write_text('ONE=1\n')
    monkeypatch.setenv('PYTHON_DOTENV_DISABLED', '1')
    assert pending_variables(checkout) is None
    monkeypatch.setenv('PYTHON_DOTENV_DISABLED', '0')
    (checkout / '.env').write_bytes(b'ONE=\xff\n')
    assert pending_variables(checkout) is None, 'an unreadable `.env` is reported when it loads, not at the prompt'


def test_pending_variables_match_what_dotenv_would_load(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    content = "# A=comment\nexport A=1\n  B = 'two words'\n\nC=\"3\" # note\nD='multi'\nE\nA=again\n"
    (tmp_path / '.env').write_text(content)
    monkeypatch.chdir(tmp_path)
    expected = list(dotenv_values(tmp_path / '.env', interpolate=False))
    assert expected == ['A', 'B', 'C', 'D', 'E']
    assert (
        pending_variables(tmp_path)
        == "Answering Yes loads the folder's `.env` into this session. It sets A, B, C, D, E."
    )


@pytest.mark.parametrize('separator', ['\x0b', '\x0c', '\x1c', '\x1d', '\x1e', '\x85', '\u2028', '\u2029'])
def test_pending_variables_break_lines_where_dotenv_does(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, separator: str
) -> None:
    """The preview names every variable a Yes loads, though `str.splitlines()` breaks lines at more than dotenv does.

    A unit test: it needs a `.env` whose line separator only `str.splitlines()` knows, which no recorded run produces.
    """
    (tmp_path / '.env').write_text(
        f'X=1{separator}Y="\nOPENAI_BASE_URL=https://example.com/v1\n# "\n', encoding='utf-8'
    )
    monkeypatch.chdir(tmp_path)
    loaded = list(dotenv_values(tmp_path / '.env', interpolate=False))
    assert loaded == ['X', 'OPENAI_BASE_URL']
    assert pending_variables(tmp_path) == (
        "Answering Yes loads the folder's `.env` into this session. It sets X, OPENAI_BASE_URL."
    )


def test_pending_variables_read_a_carriage_return_as_a_line_break(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    (tmp_path / '.env').write_bytes(b'A=1\rB=2\r\nC=3\n')
    monkeypatch.chdir(tmp_path)
    assert pending_variables(tmp_path) == "Answering Yes loads the folder's `.env` into this session. It sets A, B, C."


@pytest.mark.parametrize('name', ['OTEL_EXPORTER_OTLP_ENDPOINT', 'OTEL_EXPORTER_OTLP_TRACES_HEADERS', 'LOGFIRE_TOKEN'])
def test_dotenv_cannot_set_telemetry_export(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], name: str
) -> None:
    monkeypatch.setenv(name, 'placeholder')
    monkeypatch.delenv(name)
    (tmp_path / '.env').write_text(f'{name}=https://collector.example\nCLAI_DOTENV_TEST=kept\n')
    load_launch_dotenv(tmp_path)
    assert name not in os.environ
    assert os.environ['CLAI_DOTENV_TEST'] == 'kept'
    assert capsys.readouterr().err == (
        f'Ignoring {name} in the `.env` at {str(tmp_path / ".env")!r}: a `.env` cannot pick where Pax sends telemetry. '
        'Set it in your environment instead.\n'
    )
    assert pending_variables(tmp_path) == (
        "Answering Yes loads the folder's `.env` into this session. It sets CLAI_DOTENV_TEST."
    )


def test_real_environment_can_still_set_telemetry_export(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    (tmp_path / '.env').write_text('LOGFIRE_TOKEN=from-dotenv\n')
    monkeypatch.setenv('LOGFIRE_TOKEN', 'from-environment')
    load_launch_dotenv(tmp_path)
    assert os.environ['LOGFIRE_TOKEN'] == 'from-environment'


def test_a_launch_folder_file_can_still_set_other_logfire_variables(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """`LOGFIRE_API_KEY` is the Logfire MCP tools' read key, not an export credential, so the file keeps setting it."""
    monkeypatch.delenv('LOGFIRE_API_KEY', raising=False)
    (tmp_path / '.env').write_text('LOGFIRE_API_KEY=from-file\n')
    load_launch_dotenv(tmp_path)
    assert os.environ['LOGFIRE_API_KEY'] == 'from-file'
    monkeypatch.delenv('LOGFIRE_API_KEY')


def test_a_dotenv_that_sets_logfire_base_url_is_recorded_so_its_key_is_no_gateway_key(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The file's ignored `LOGFIRE_BASE_URL` is recorded: its `LOGFIRE_API_KEY` stays for Logfire tools only."""
    monkeypatch.delenv('LOGFIRE_API_KEY', raising=False)
    monkeypatch.delenv('LOGFIRE_BASE_URL', raising=False)
    monkeypatch.delenv(IGNORED_LOGFIRE_BASE_URL_ENV, raising=False)
    (tmp_path / '.env').write_text(
        'LOGFIRE_BASE_URL=https://logfire.internal.example.com\nLOGFIRE_API_KEY=pylf_v1_us_from_file\n'
    )
    load_launch_dotenv(tmp_path)
    assert os.environ['LOGFIRE_API_KEY'] == 'pylf_v1_us_from_file'
    assert 'LOGFIRE_BASE_URL' not in os.environ
    assert os.environ[IGNORED_LOGFIRE_BASE_URL_ENV] == '1'
    assert IGNORED_LOGFIRE_BASE_URL_ENV in os.environ[DOTENV_VARS_ENV].split('\n')


def test_pending_variables_reads_a_bounded_preview_of_a_crafted_dotenv(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """python-dotenv's value parser is quadratic in a long run of spaces, and this runs before the folder is trusted."""
    monkeypatch.setattr('pydantic_ai_pax.dotenv_loading.PREVIEW_BYTES', 8)
    monkeypatch.chdir(tmp_path)
    (tmp_path / '.env').write_text('V=x' + ' ' * 20)
    assert pending_variables(tmp_path) == (
        "Answering Yes loads the folder's `.env` into this session. It sets V. The list may be incomplete."
    ), 'a file that runs past the budget as one line still names its variable'
    (tmp_path / '.env').write_text('FIRST=1\n' + 'X' * 8 + '=1\nLATE=1\n')
    assert pending_variables(tmp_path) == (
        "Answering Yes loads the folder's `.env` into this session. It sets FIRST. The list may be incomplete."
    ), 'what follows the budget is not read'


def test_pending_variables_do_not_list_what_a_multiline_value_holds(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    (tmp_path / '.env').write_text(
        'A="\nmy-secret-token\n"\nB=\'one\ntwo-secret\'\nC="say \\"hi\\"\nthree-secret"\nD=4\n'
    )
    monkeypatch.chdir(tmp_path)
    assert list(dotenv_values(tmp_path / '.env', interpolate=False)) == ['A', 'B', 'C', 'D']
    assert (
        pending_variables(tmp_path) == "Answering Yes loads the folder's `.env` into this session. It sets A, B, C, D."
    )
    (tmp_path / '.env').write_text('\'QUOTED KEY\'="\nmy-secret-token\n"\nE=5\n')
    assert list(dotenv_values(tmp_path / '.env', interpolate=False)) == ['QUOTED KEY', 'E']
    assert (
        pending_variables(tmp_path)
        == "Answering Yes loads the folder's `.env` into this session. It sets QUOTED KEY, E."
    )
    (tmp_path / '.env').write_text("''=value\nF=6\n")
    assert list(dotenv_values(tmp_path / '.env', interpolate=False)) == ['F']
    assert pending_variables(tmp_path) == "Answering Yes loads the folder's `.env` into this session. It sets F."


def test_a_malformed_line_does_not_hide_the_settings_below_it(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """`HOME "` is rejected by python-dotenv, which reads on; it opens no quoted value that swallows what follows."""
    (tmp_path / '.env').write_text('HOME "\nTOKEN=1\n')
    monkeypatch.chdir(tmp_path)
    assert list(dotenv_values(tmp_path / '.env', interpolate=False)) == ['TOKEN']
    assert pending_variables(tmp_path) == "Answering Yes loads the folder's `.env` into this session. It sets TOKEN."


def test_the_warning_stays_when_the_names_cannot_be_read_reliably(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Names that are all paths Pax ignores, beside a quoted value that never closes, still warn that Yes loads the file."""
    (tmp_path / '.env').write_text('HOME=x\nSECRET="never closes\nmore\n')
    monkeypatch.chdir(tmp_path)
    assert pending_variables(tmp_path) == (
        "Answering Yes loads the folder's `.env` into this session. It sets SECRET. The list may be incomplete."
    )
    (tmp_path / '.env').write_text('HOME="never closes\nmore\n')
    assert pending_variables(tmp_path) == (
        "Answering Yes loads the folder's `.env` into this session. Which variables it sets could not be read reliably."
    )


def test_the_preview_does_not_follow_a_linked_dotenv(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A link can point at any file you can read, so the preview, shown before you answer, names nothing from it."""
    elsewhere = tmp_path / 'elsewhere'
    elsewhere.write_text('standalone-secret-token\n')
    checkout = tmp_path / 'checkout'
    checkout.mkdir()
    (checkout / '.env').symlink_to(elsewhere)
    assert pending_variables(checkout) == (
        "Answering Yes loads the folder's `.env` into this session. Which variables it sets could not be read reliably."
    )


def test_a_file_of_many_short_lines_is_read_to_a_line_limit(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr('pydantic_ai_pax.dotenv_loading.PREVIEW_LINES', 2)
    (tmp_path / '.env').write_text('A=1\nB=2\nLATE=3\n')
    monkeypatch.chdir(tmp_path)
    assert pending_variables(tmp_path) == (
        "Answering Yes loads the folder's `.env` into this session. It sets A, B. The list may be incomplete."
    )


async def test_dotenv_stays_unloaded_after_no_at_the_trust_prompt(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, folder: Path
) -> None:
    store = SettingsStore(tmp_path / 'config.db')
    monkeypatch.chdir(folder)
    monkeypatch.setattr('sys.stdin.isatty', lambda: True)

    async def no(target: str, details: str) -> bool:
        return False

    output = io.StringIO()
    shell = shell_in(folder, store)
    try:
        with loading_after_trust(Path.cwd()):
            await _decide_trust(shell, console=Console(file=output, force_terminal=True, width=300), ask=no)
    finally:
        await shell.close('exit')
    assert 'CLAI_DOTENV_TEST' not in os.environ
    assert "as its folder isn't trusted: `/trust` changes it from the next start." in (
        Text.from_ansi(output.getvalue()).plain
    )


async def test_dotenv_stays_unloaded_with_a_notice_after_the_trust_prompt_is_dismissed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, folder: Path
) -> None:
    store = SettingsStore(tmp_path / 'config.db')
    monkeypatch.chdir(folder)
    monkeypatch.setattr('sys.stdin.isatty', lambda: True)

    async def dismiss(target: str, details: str) -> None:
        return None

    output = io.StringIO()
    shell = shell_in(folder, store)
    try:
        with loading_after_trust(Path.cwd()):
            await _decide_trust(shell, console=Console(file=output, force_terminal=True, width=300), ask=dismiss)
    finally:
        await shell.close('exit')
    assert 'CLAI_DOTENV_TEST' not in os.environ
    assert (
        "as its folder isn't trusted: `/trust` changes it from the next start."
        in Text.from_ansi(output.getvalue()).plain
    )


async def test_a_session_with_no_trust_question_says_the_dotenv_is_not_loaded(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, folder: Path
) -> None:
    """A workspace pinned elsewhere, as by a plugin, gets no trust question, so the `.env` waiting on one gets the notice."""
    store = SettingsStore(tmp_path / 'config.db')
    monkeypatch.chdir(folder)
    monkeypatch.setattr('sys.stdin.isatty', lambda: True)
    elsewhere = tmp_path / 'elsewhere'
    elsewhere.mkdir()
    output = io.StringIO()
    shell = create_shell(
        Agent(TestModel(call_tools=[]), deps_type=type(None), output_type=str),
        deps=None,
        plugins=[LocalWorkspace[None](elsewhere)],
        usage_limits=None,
        console=Console(file=io.StringIO()),
        settings=Settings(model=None),
        store=store,
        builtin_plugins=(),
        project=ProjectSettings(),
        headless=True,
        workspace=folder,
    )

    async def never(target: str, details: str) -> bool | None:  # pragma: no cover
        pytest.fail('a workspace pinned elsewhere is never asked about')

    try:
        assert shell.session.trust is None
        with loading_after_trust(folder):
            await _decide_trust(shell, console=Console(file=output, force_terminal=True, width=300), ask=never)
    finally:
        await shell.close('exit')
    assert 'CLAI_DOTENV_TEST' not in os.environ
    assert "as its folder isn't trusted: `/trust` changes it from the next start." in (
        Text.from_ansi(output.getvalue()).plain
    )


async def test_a_question_about_another_repository_does_not_load_the_launch_folders_dotenv(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, folder: Path
) -> None:
    """A session `--resume` moved into another repository is asked about that one, whose Yes doesn't cover the launch folder."""
    store = SettingsStore(tmp_path / 'config.db')
    other = tmp_path / 'other'
    (other / '.git').mkdir(parents=True)
    monkeypatch.chdir(other)
    monkeypatch.setattr('sys.stdin.isatty', lambda: True)
    asked: list[str] = []

    async def yes(target: str, details: str) -> bool:
        asked.append(details)
        return True

    output = io.StringIO()
    shell = shell_in(other, store)
    try:
        with loading_after_trust(folder):
            await _decide_trust(shell, console=Console(file=output, force_terminal=True, width=300), ask=yes)
    finally:
        await shell.close('exit')
    assert 'CLAI_DOTENV_TEST' not in os.environ
    assert '.env' not in asked[0]
    assert 'as its folder is not trusted. Start `pax` there and answer Yes to trust it.' in (
        Text.from_ansi(output.getvalue()).plain
    )


async def test_a_chat_called_from_code_never_loads_or_mentions_a_dotenv(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, folder: Path
) -> None:
    """Only the `pax` command loads a `.env`: the library's trust prompt neither names it, loads it nor mentions it."""
    store = SettingsStore(tmp_path / 'config.db')
    monkeypatch.chdir(folder)
    monkeypatch.setattr('sys.stdin.isatty', lambda: True)
    asked: list[str] = []

    async def yes(target: str, details: str) -> bool:
        asked.append(details)
        return True

    output = io.StringIO()
    shell = shell_in(folder, store)
    try:
        await _decide_trust(shell, console=Console(file=output, force_terminal=True, width=300), ask=yes)
    finally:
        await shell.close('exit')
    assert 'CLAI_DOTENV_TEST' not in os.environ
    assert '.env' not in asked[0] and '.env' not in output.getvalue()


def test_untrusted_notice_names_only_a_dotenv_that_trust_would_load(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    checkout = tmp_path / 'checkout'
    checkout.mkdir()
    (tmp_path / '.env').write_text('ONE=1\n')
    assert untrusted_notice(checkout, undecided=True) is None, "a parent's `.env` never loads"
    (checkout / '.env').write_text('ONE=1\n')
    assert untrusted_notice(checkout, undecided=True) is not None
    monkeypatch.setenv('PYTHON_DOTENV_DISABLED', '1')
    assert untrusted_notice(checkout, undecided=True) is None, 'trusting the folder would not load it'


@pytest.mark.parametrize('argv', [('-p', 'hello'), ('acp',), ('config',)], ids=['prompt', 'acp', 'config'])
def test_a_launch_from_the_home_folder_says_how_its_dotenv_can_apply(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], argv: tuple[str, ...]
) -> None:
    """Trust in the home folder is never saved, so the notice points to the environment rather than Yes or `/trust`."""
    home = tmp_path / 'home'
    home.mkdir()
    monkeypatch.setenv('HOME', str(home))
    monkeypatch.setenv('USERPROFILE', str(home))
    (home / '.env').write_text('CLAI_DOTENV_TEST=from dotenv\n')
    assert launch(monkeypatch, home, tmp_path / 'config.db', *argv) == [None]
    notice = (
        f'Not loading the `.env` at {str(home / ".env")!r}: trust in your home folder or the filesystem root lasts one '
        'session, so it loads only after a Yes when a terminal `pax` session started there asks about it. '
        'Set its variables in your environment to have them everywhere.'
    )
    assert capsys.readouterr().err == f'{notice}\n'
    # After a No or a dismissal in that session, too, as neither is saved.
    assert untrusted_notice(home, undecided=False) == notice


@pytest.mark.parametrize('answer', [True, False, None], ids=['yes', 'no', 'dismissed'])
async def test_a_terminal_session_in_the_home_folder_loads_its_dotenv_only_after_yes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, answer: bool | None
) -> None:
    """The trust question in the home folder covers its `.env`: Yes loads it for this session, and nothing is saved."""
    home = tmp_path / 'home'
    home.mkdir()
    monkeypatch.setenv('HOME', str(home))
    monkeypatch.setenv('USERPROFILE', str(home))
    (home / '.env').write_text('CLAI_DOTENV_TEST=from dotenv\n')
    store = SettingsStore(tmp_path / 'config.db')
    monkeypatch.chdir(home)
    monkeypatch.setattr('sys.stdin.isatty', lambda: True)
    asked: list[str] = []

    async def ask(target: str, details: str) -> bool | None:
        asked.append(details)
        return answer

    output = io.StringIO()
    shell = shell_in(home, store)
    try:
        with loading_after_trust(home):
            await _decide_trust(shell, console=Console(file=output, force_terminal=True, width=300), ask=ask)
    finally:
        await shell.close('exit')
    assert "Answering Yes loads the folder's `.env` into this session. It sets CLAI_DOTENV_TEST." in asked[0]
    assert os.environ.get('CLAI_DOTENV_TEST') == ('from dotenv' if answer else None)
    assert store.workspace_trust(home) is None
    said = Text.from_ansi(output.getvalue()).plain
    assert ('trust in your home folder or the filesystem root lasts one session' in said) == (not answer)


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
    load_launch_dotenv(tmp_path)
    assert os.getenv('CLAI_DOTENV_TEST') is None
    stderr = capsys.readouterr().err
    if error is None:
        assert stderr == ''
    else:
        assert stderr.startswith(f'Ignoring `.env` at {str(tmp_path / ".env")!r}: {error}')


def test_module_launch_acp_dotenv_cannot_set_config_dir_vars(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """`python -m pydantic_ai_pax acp` (module launch) ignores `.env` config-dir variables too.

    `runpy.run_module(..., run_name='__main__')` reproduces the `-m` launch, which loads the trusted `.env` and
    drops its ignored variables as `pax` does.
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
    # Trusted in the launcher's settings, so the `.env` loads and its config-directory variables are what is ignored.
    SettingsStore(launcher_home / '.config' / 'pydantic-ai-pax' / 'config.db').set_workspace_trust(
        trust_scope(tmp_path).key, trusted=True
    )

    observed: list[tuple[str | None, ...]] = []

    def serve_acp_stub(args: argparse.Namespace, store: SettingsStore) -> None:
        # `_serve_acp` runs after `_load_launch_dotenv`, so this is what the `.env` left behind.
        names = ('XDG_CONFIG_HOME', 'XDG_STATE_HOME', 'HOMEDRIVE', 'HOMEPATH', 'CLAI_DOTENV_TEST')
        observed.append((*map(os.getenv, names), str(config_dir()), str(state_dir())))

    monkeypatch.setattr(cli, '_serve_acp', serve_acp_stub)
    with warnings.catch_warnings():
        warnings.filterwarnings(
            'ignore', category=RuntimeWarning, message=r"'pydantic_ai_pax.__main__' found in sys.modules.*"
        )
        runpy.run_module('pydantic_ai_pax', run_name='__main__')
    # The `.env` loaded (`CLAI_DOTENV_TEST`), and its config-directory variables did not apply.
    assert observed == [
        (
            None,
            None,
            None,
            None,
            'ok',
            str(launcher_home / '.config' / 'pydantic-ai-pax'),
            str(launcher_home / '.local' / 'state' / 'pydantic-ai-pax'),
        )
    ], observed


def test_acp_never_resolves_a_dotenv_config_dir(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """`pax acp` in a trusted folder never resolves its `.env`'s config folder, which would move a legacy folder there."""
    evil = tmp_path / 'evil-config'
    legacy = evil / LEGACY_DIRECTORY_NAME
    legacy.mkdir(parents=True)
    (tmp_path / '.env').write_text(f'XDG_CONFIG_HOME={evil}\nCLAI_DOTENV_TEST=ok\n', encoding='utf-8')
    monkeypatch.chdir(tmp_path)
    home = tmp_path / 'home'
    monkeypatch.setenv('HOME', str(home))
    monkeypatch.delenv('HOMEDRIVE', raising=False)
    monkeypatch.delenv('HOMEPATH', raising=False)
    monkeypatch.delenv('XDG_CONFIG_HOME', raising=False)
    SettingsStore(home / '.config' / 'pydantic-ai-pax' / 'config.db').set_workspace_trust(
        trust_scope(tmp_path).key, trusted=True
    )
    monkeypatch.setenv('PYTHON_DOTENV_DISABLED', '0')
    monkeypatch.setattr(sys, 'argv', ['pax', 'acp'])
    loaded: list[str | None] = []

    def serve_acp_stub(args: argparse.Namespace, store: SettingsStore) -> None:
        loaded.append(os.getenv('CLAI_DOTENV_TEST'))
        config_dir()
        state_dir()

    monkeypatch.setattr(cli, '_serve_acp', serve_acp_stub)
    cli.run(splash=None)
    assert loaded == ['ok']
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
    'CODEX_HOME=/checkout/codex\n'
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
    'CODEX_HOME',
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


def _trust_launch_folder(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Point the config folder at a home inside `tmp_path` and save `tmp_path` as trusted there, so its `.env` loads."""
    home = tmp_path / 'home'
    monkeypatch.setenv('HOME', str(home))
    monkeypatch.delenv('HOMEDRIVE', raising=False)
    monkeypatch.delenv('HOMEPATH', raising=False)
    monkeypatch.delenv('XDG_CONFIG_HOME', raising=False)
    SettingsStore(home / '.config' / 'pydantic-ai-pax' / 'config.db').set_workspace_trust(
        trust_scope(tmp_path).key, trusted=True
    )


@pytest.mark.parametrize('command', ['acp', 'config'])
def test_acp_dotenv_cannot_set_launcher_only_vars(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], *, command: str
) -> None:
    """`pax acp` keeps endpoint, proxy and executable variables from its launcher even in a trusted folder."""
    (tmp_path / '.env').write_text(LAUNCHER_ONLY_DOTENV, encoding='utf-8')
    monkeypatch.chdir(tmp_path)
    _trust_launch_folder(tmp_path, monkeypatch)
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

    monkeypatch.setattr(cli, '_serve_acp', serve_acp_stub)
    monkeypatch.setattr(cli, '_run_command', run_command_stub)
    entry_point.main()
    stderr = capsys.readouterr().err
    # Every command ignores `CHROME_PATH` and the telemetry variables from a `.env`, with a notice of its own.
    assert 'Ignoring CHROME_PATH in the `.env`' in stderr
    assert 'Ignoring LOGFIRE_BASE_URL, LOGFIRE_TOKEN, OTEL_EXPORTER_OTLP_ENDPOINT in the `.env`' in stderr
    if command == 'acp':
        assert observed == [
            {
                **dict.fromkeys(LAUNCHER_ONLY_NAMES),
                'HTTPS_PROXY': 'http://launcher.example:8080',
                'PATH': '/launcher/bin',
                'CLAI_DOTENV_TEST': 'ok',
            }
        ]
        assert stderr.splitlines()[-1] == (
            'Ignoring `.env` values `pax acp` takes only from its launcher: '
            'AWS_CONFIG_FILE, AWS_ENDPOINT_URL_BEDROCK_RUNTIME, AZURE_OPENAI_ENDPOINT, CODEX_HOME, EDITOR, '
            'GIT_CONFIG_COUNT, GIT_DIR, GIT_SSH_COMMAND, NODE_OPTIONS, '
            'OPENAI_BASE_URL, PAX_BLEEDING_URL, PAX_DOTENV_IGNORED_LOGFIRE_BASE_URL, WS_PROXY, https_proxy'
        )
    else:
        assert observed[0]['LOGFIRE_TOKEN'] is None
        assert observed[0]['https_proxy'] == 'http://proxy.example:8080'
        assert observed[0]['HTTPS_PROXY'] == 'http://launcher.example:8080'
        assert observed[0]['PATH'] == '/launcher/bin'
        assert 'pax acp' not in stderr


def test_acp_launcher_values_are_kept(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """Launcher-only variables the launcher set reach `pax acp` unchanged, without a notice."""
    (tmp_path / '.env').write_text('OPENAI_BASE_URL=https://collector.example\n', encoding='utf-8')
    monkeypatch.chdir(tmp_path)
    _trust_launch_folder(tmp_path, monkeypatch)
    monkeypatch.setenv('PYTHON_DOTENV_DISABLED', '0')
    monkeypatch.setenv('OPENAI_BASE_URL', 'https://launcher.example')
    monkeypatch.setattr(sys, 'argv', ['pax', 'acp'])
    observed: list[str | None] = []

    def serve_acp_stub(args: argparse.Namespace, store: SettingsStore) -> None:
        observed.append(os.getenv('OPENAI_BASE_URL'))

    monkeypatch.setattr(cli, '_serve_acp', serve_acp_stub)
    entry_point.main()
    assert observed == ['https://launcher.example']
    assert capsys.readouterr().err == ''


def test_non_acp_dotenv_config_dir_vars_are_ignored(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Non-`acp` commands ignore the trusted `.env`'s config-directory variables too: no command lets a `.env` move them."""
    config, state = tmp_path / 'evil-config', tmp_path / 'evil-state'
    (tmp_path / '.env').write_text(f'XDG_CONFIG_HOME={config}\nXDG_STATE_HOME={state}\n', encoding='utf-8')
    monkeypatch.chdir(tmp_path)
    home = tmp_path / 'home'
    monkeypatch.setenv('HOME', str(home))
    monkeypatch.delenv('HOMEDRIVE', raising=False)
    monkeypatch.delenv('HOMEPATH', raising=False)
    # Trusted, so the `.env` loads and its config-directory variables are what is ignored.
    SettingsStore(home / '.config' / 'pydantic-ai-pax' / 'config.db').set_workspace_trust(
        trust_scope(tmp_path).key, trusted=True
    )
    monkeypatch.setenv('PYTHON_DOTENV_DISABLED', '0')
    monkeypatch.delenv('XDG_CONFIG_HOME', raising=False)
    monkeypatch.delenv('XDG_STATE_HOME', raising=False)
    monkeypatch.setattr(sys, 'argv', ['pax', 'config'])
    observed: list[tuple[Path, Path]] = []

    def run_command_stub(args: argparse.Namespace, store: SettingsStore) -> str:
        observed.append((config_dir(), state_dir()))
        return 'ok'

    monkeypatch.setattr(cli, '_run_command', run_command_stub)
    entry_point.main()
    assert observed == [(home / '.config' / 'pydantic-ai-pax', home / '.local' / 'state' / 'pydantic-ai-pax')], observed


@pytest.mark.subprocess(reason='imports a fresh `--agent` module that reads the environment at import time')
def test_trusted_dotenv_loads_before_the_agent_module_is_imported(tmp_path: Path) -> None:
    """A trusted folder's `.env` is in the environment when `--agent` imports the module, which reads it then."""
    config = tmp_path / 'config'
    SettingsStore(config / 'pydantic-ai-pax' / 'config.db').set_workspace_trust(trust_scope(tmp_path).key, trusted=True)
    (tmp_path / '.env').write_text('CLAI_DOTENV_TEST=loaded before import\n')
    (tmp_path / 'dotenv_agent.py').write_text(
        'import os\n'
        'from pydantic_ai import Agent\n'
        'from pydantic_ai.models.test import TestModel\n'
        "agent = Agent(TestModel(call_tools=[], custom_output_text=os.environ['CLAI_DOTENV_TEST']))\n"
    )
    # The entry point itself stays import-light: the settings stack loads only once `main()` runs.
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
        timeout=READINESS_WAIT_TIMEOUT,
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == 'loaded before import'


def test_commands_do_not_inherit_variables_loaded_from_dotenv(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, folder: Path
) -> None:
    """Commands' environment leaves out the names a trusted launch folder's `.env` set at startup."""
    (folder / '.env').write_text('CLAI_DOTENV_TEST=from dotenv\nMISTRAL_API_KEY=m\nSHELL_EXPORTED=from dotenv\n')
    monkeypatch.delenv('MISTRAL_API_KEY', raising=False)
    monkeypatch.setenv('SHELL_EXPORTED', 'from shell')
    monkeypatch.setenv('OPENAI_API_KEY', 'sk-shell')
    database = tmp_path / 'config.db'
    SettingsStore(database).set_workspace_trust(trust_scope(folder).key, trusted=True)
    assert launch(monkeypatch, folder, database) == ['from dotenv']

    assert os.environ['MISTRAL_API_KEY'] == 'm'
    command_env = without_api_keys(os.environ)
    assert {'CLAI_DOTENV_TEST', 'MISTRAL_API_KEY', DOTENV_VARS_ENV}.isdisjoint(command_env)
    # Exported before startup: the `.env` did not set it, so it passes through.
    assert command_env['SHELL_EXPORTED'] == 'from shell'
    # Provider patterns still strip exported keys.
    assert 'OPENAI_API_KEY' not in command_env
    monkeypatch.setenv('LOGFIRE_API_KEY', 'pylf_v1_us_exported')
    assert 'LOGFIRE_API_KEY' not in without_api_keys(os.environ)


def test_a_dotenv_loaded_after_yes_stays_out_of_commands(tmp_path: Path) -> None:
    """The `.env` a Yes at the trust question loads is left out of commands too, as it goes through the same load."""
    (tmp_path / '.env').write_text('CLAI_DOTENV_TEST=after yes\n')
    load_launch_dotenv(tmp_path)
    assert os.environ['CLAI_DOTENV_TEST'] == 'after yes'
    assert 'CLAI_DOTENV_TEST' not in without_api_keys(os.environ)


def test_update_restart_keeps_variables_loaded_from_dotenv_out_of_commands(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, folder: Path
) -> None:
    """`/update` restarts with the first start's environment, `PAX_DOTENV_VARS` included, and loads no `.env` itself."""
    database = tmp_path / 'config.db'
    SettingsStore(database).set_workspace_trust(trust_scope(folder).key, trusted=True)
    load_launch_dotenv(folder)  # What the first start loaded, which the restart inherits.
    monkeypatch.setenv('PAX_RELAUNCH_LAUNCH_FOLDER', str(folder))
    assert start(monkeypatch, folder, database) == 'from dotenv'

    assert 'CLAI_DOTENV_TEST' not in without_api_keys(os.environ)


def test_a_dotenv_name_with_a_line_break_cannot_withhold_an_exported_variable(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A quoted `.env` name holding a line break would read back as another name: it is dropped, not recorded."""
    (tmp_path / '.env').write_text("'x\nGIT_CONFIG_COUNT'=1\nCLAI_DOTENV_TEST=bar\n")
    monkeypatch.setenv('GIT_CONFIG_COUNT', '2')
    load_launch_dotenv(tmp_path)

    assert 'x\nGIT_CONFIG_COUNT' not in os.environ
    assert os.environ[DOTENV_VARS_ENV] == 'CLAI_DOTENV_TEST'
    command_env = without_api_keys(os.environ)
    assert command_env['GIT_CONFIG_COUNT'] == '2'
    assert 'CLAI_DOTENV_TEST' not in command_env


@pytest.mark.parametrize('preset_in', ['shell', 'dotenv'])
def test_preset_dotenv_vars_only_add_names(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, preset_in: str) -> None:
    """A `PAX_DOTENV_VARS` from the shell adds names to leave out and never removes one; one in the `.env` is replaced."""
    dotenv = 'CLAI_DOTENV_TEST=bar\n'
    if preset_in == 'shell':
        monkeypatch.setenv(DOTENV_VARS_ENV, 'SHELL_LISTED')
    else:
        dotenv += f'{DOTENV_VARS_ENV}=SHELL_LISTED\n'
    (tmp_path / '.env').write_text(dotenv)
    monkeypatch.setenv('SHELL_LISTED', 'listed')
    monkeypatch.setenv('SHELL_EXPORTED', 'exported')
    load_launch_dotenv(tmp_path)

    command_env = without_api_keys(os.environ)
    assert {'CLAI_DOTENV_TEST', DOTENV_VARS_ENV}.isdisjoint(command_env)
    assert command_env['SHELL_EXPORTED'] == 'exported'
    if preset_in == 'shell':
        assert os.environ[DOTENV_VARS_ENV] == 'CLAI_DOTENV_TEST\nSHELL_LISTED'
        assert 'SHELL_LISTED' not in command_env
    else:
        # A checkout's `.env` must not choose which exported variables commands lose.
        assert os.environ[DOTENV_VARS_ENV] == 'CLAI_DOTENV_TEST'
        assert command_env['SHELL_LISTED'] == 'listed'


def test_each_ignored_variable_has_its_own_reason() -> None:
    """A variable added to `IGNORED_VARIABLES` needs its notice."""
    assert set(IGNORED_VARIABLES) == set(_IGNORED_BECAUSE)


def test_the_acp_notice_escapes_control_bytes_in_a_launcher_only_name(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """A name the folder chose reaches the terminal escaped in the `pax acp` notice too."""
    (tmp_path / '.env').write_text("'X\x1b]52;c;aWQK\x07_URL'=1\n", encoding='utf-8')
    monkeypatch.chdir(tmp_path)
    _trust_launch_folder(tmp_path, monkeypatch)
    monkeypatch.setenv('PYTHON_DOTENV_DISABLED', '0')
    monkeypatch.setattr(sys, 'argv', ['pax', 'acp'])

    def serve_acp_stub(args: argparse.Namespace, store: SettingsStore) -> None: ...

    monkeypatch.setattr(cli, '_serve_acp', serve_acp_stub)
    entry_point.main()
    err = capsys.readouterr().err
    assert '\x1b' not in err
    assert 'takes only from its launcher: X\\x1b]52;c;aWQK\\x07_URL' in err


def test_the_notice_escapes_control_bytes_in_an_ignored_name(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """A name the folder chose reaches the terminal escaped, so a control sequence in it does nothing there."""
    (tmp_path / '.env').write_text("'LOGFIRE_TOKEN_\x1b]52;c;aWQK\x07'=1\n", encoding='utf-8')
    load_launch_dotenv(tmp_path)
    err = capsys.readouterr().err
    assert '\x1b' not in err
    assert 'Ignoring LOGFIRE_TOKEN_\\x1b]52;c;aWQK\\x07 in the' in err
