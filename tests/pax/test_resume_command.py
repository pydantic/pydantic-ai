"""When a terminal session ends, Pax prints the command that resumes it.

The runs use `TestModel` rather than a cassette: nothing printed depends on a provider's response.
"""

import asyncio
import os
import sys
from collections.abc import Callable, Iterator, Sequence
from io import StringIO
from pathlib import Path
from types import SimpleNamespace
from typing import ClassVar

import pytest
from rich.console import Console

from pydantic_ai import Agent
from pydantic_ai.models.test import TestModel
from pydantic_ai_harness.step_persistence.conversations import SqliteSessionStore
from pydantic_ai_pax import app, chat
from pydantic_ai_pax.cli import agent_import, cli, install
from pydantic_ai_pax.cli.self_update import Relaunch
from pydantic_ai_pax.commands import Command
from pydantic_ai_pax.config import PluginSettings
from pydantic_ai_pax.config.settings_store import SettingsStore
from pydantic_ai_pax.plugins import Plugin
from pydantic_ai_pax.runtime import worktrees
from pydantic_ai_pax.runtime.session_runtime import SessionRuntime

from .test_app_edges import inputs
from .test_live_runtimes import until

agent = Agent(TestModel())
AGENT = 'tests.pax.test_resume_command:agent'


def saved_ids(folder: Path) -> list[str]:
    async def read() -> list[str]:
        return [entry.id for entry in await SqliteSessionStore(database=folder / 'sessions.db').listing()]

    return asyncio.run(read())


@pytest.mark.parametrize(
    'ending',
    [['/exit'], [EOFError()], [KeyboardInterrupt(), KeyboardInterrupt()]],
    ids=['exit', 'ctrl-d', 'ctrl-c-twice'],
)
def test_exit_prints_the_resume_command(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    ending: list[str | BaseException],
) -> None:
    monkeypatch.chdir(tmp_path)
    database = tmp_path / 'config.db'
    monkeypatch.setattr('sys.argv', ['pax', '--database', str(database), '--agent', AGENT])
    inputs(monkeypatch, ['hello', *ending])
    cli.run()
    [session_id] = saved_ids(tmp_path)
    assert capsys.readouterr().out.endswith(
        f'Resume this session with:\npax --resume {session_id} --database {database} --agent {AGENT}\n'
    )


def test_a_session_never_saved_prints_nothing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr('sys.argv', ['pax', '--database', str(tmp_path / 'config.db'), '--agent', AGENT])
    inputs(monkeypatch, ['/exit'])
    cli.run()
    assert 'Resume this session' not in capsys.readouterr().out


def test_an_exception_prints_the_resume_command_and_still_raises(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr('sys.argv', ['pax', '--database', str(tmp_path / 'config.db'), '--agent', AGENT])
    inputs(monkeypatch, ['hello', RuntimeError('the read loop broke')])
    with pytest.raises(RuntimeError, match='the read loop broke'):
        cli.run()
    [session_id] = saved_ids(tmp_path)
    assert f'Resume this session with:\npax --resume {session_id} ' in capsys.readouterr().out


def test_a_cleanup_failure_still_prints_the_resume_command(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    async def fail(*args: object) -> None:
        raise RuntimeError('cleanup broke')

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr('pydantic_ai_pax.plugins.loader.SessionPlugins.close', fail)
    monkeypatch.setattr('sys.argv', ['pax', '--database', str(tmp_path / 'config.db'), '--agent', AGENT])
    inputs(monkeypatch, ['hello', '/exit'])
    with pytest.raises(RuntimeError, match='cleanup broke'):
        cli.run()
    [session_id] = saved_ids(tmp_path)
    assert f'Resume this session with:\npax --resume {session_id} ' in capsys.readouterr().out


def test_a_headless_run_prints_no_resume_command(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr('sys.argv', ['pax', '--database', str(tmp_path / 'config.db'), '--agent', AGENT, '-p', 'hello'])
    with pytest.raises(SystemExit) as exited:
        cli.run()
    assert exited.value.code == 0
    assert saved_ids(tmp_path)
    assert 'pax --resume' not in capsys.readouterr().out


class Spawn(Plugin):
    """`/spawn` saves a session beside the home one, then has the terminal `/resume` it."""

    scope = 'process'  # Only such a plugin gets `host.live`.
    entered: ClassVar[list[str | BaseException]]
    folder: ClassVar[Path | None] = None
    spawned: ClassVar[list[str]] = []

    def get_commands(self) -> Sequence[Command]:
        return (Command(name='spawn', description='Open another session', handler=self.spawn),)

    async def spawn(self, args: list[str]) -> str:
        live = self.host.live
        assert live is not None
        session = await live.new(directory=self.folder)
        session.send_input('go')
        await until(live, lambda: bool(session.conversation.messages) and not session.running)
        self.spawned.append(session.conversation.conversation_id)
        self.entered.insert(0, f'/resume {session.conversation.conversation_id}')
        return ''


async def test_a_shown_session_that_fails_alone_is_reported_once(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A failing session shown beside the home one ends Pax with reason `'error'`, but no exception leaves `chat`."""
    values: list[str | BaseException] = ['/spawn', RuntimeError('the shown session broke')]
    Spawn.entered = values
    inputs(monkeypatch, values)
    resumable: list[tuple[str, Path]] = []
    folder = tmp_path / 'elsewhere'
    folder.mkdir()
    Spawn.folder = folder
    await chat(
        Agent(TestModel()),
        deps=None,
        console=Console(file=StringIO()),
        store=SettingsStore(tmp_path / 'config.db'),
        builtin_plugins=[PluginSettings(id='spawn', factory='tests.pax.test_resume_command:Spawn')],
        on_resumable_exit=lambda session_id, session_folder: resumable.append((session_id, session_folder)),
    )
    assert values == []
    assert resumable == [(Spawn.spawned[-1], folder)]


def test_a_reload_still_reports_the_session_once(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(tmp_path)

    def rebuild(build: Callable[[], SessionRuntime[None, str]]) -> SessionRuntime[None, str]:
        return build()  # Without reloading Pax's modules.

    monkeypatch.setattr(app, 'reload_pax', rebuild)
    inputs(monkeypatch, ['hello', '/reload', '/exit'])
    resumable: list[tuple[str, Path]] = []
    asyncio.run(
        chat(
            Agent(TestModel()),
            deps=None,
            console=Console(file=StringIO()),
            store=SettingsStore(tmp_path / 'config.db'),
            builtin_plugins=[],
            on_resumable_exit=lambda session_id, folder: resumable.append((session_id, folder)),
        )
    )
    [session_id] = saved_ids(tmp_path)
    assert resumable == [(session_id, tmp_path)]


def ending_in(
    monkeypatch: pytest.MonkeyPatch, folder: Path, *, platform: str = sys.platform, session_id: str = 'abc'
) -> None:
    """Replace `chat` with one that ends saved session `session_id` working in `folder`, then runs on `platform`."""

    async def chat(*args: object, on_resumable_exit: Callable[[str, Path], None], **kwargs: object) -> None:
        monkeypatch.setattr(sys, 'platform', platform)
        on_resumable_exit(session_id, folder)

    monkeypatch.setattr(app, 'chat', chat)


@pytest.mark.parametrize(('platform', 'quote'), [('linux', "'"), ('win32', '"')])
def test_the_command_is_quoted_for_the_platform(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], platform: str, quote: str
) -> None:
    monkeypatch.chdir(tmp_path)
    database = tmp_path / 'my settings' / 'config.db'
    monkeypatch.setattr('sys.argv', ['pax', '--database', str(database)])
    ending_in(monkeypatch, tmp_path, platform=platform)
    cli.run()
    assert f'pax --resume abc --database {quote}{database}{quote}\n' in capsys.readouterr().out


def test_the_command_names_the_legacy_clai2_command_in_a_pydantic_clai2_install(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(install, 'tool_distribution', lambda: install.LEGACY_DISTRIBUTION)
    monkeypatch.setattr('sys.argv', ['clai2'])
    ending_in(monkeypatch, tmp_path)
    cli.run()
    assert capsys.readouterr().out.endswith('Resume this session with:\nclai2 --resume abc\n')


@pytest.fixture
def local_agent(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[str]:
    """An agent module only the launch folder provides, as `MODULE:ATTR`."""
    (tmp_path / 'launch_folder_agent.py').write_text(
        'from pydantic_ai import Agent\nfrom pydantic_ai.models.test import TestModel\nagent = Agent(TestModel())\n'
    )
    monkeypatch.setattr(sys, 'path', [*sys.path])  # Pax appends the launch folder to it.
    yield 'launch_folder_agent:agent'
    sys.modules.pop('launch_folder_agent', None)


@pytest.mark.parametrize(
    ('local', 'elsewhere', 'printed'),
    [(True, True, False), (True, False, True), (False, True, True)],
    ids=['local module, other folder', 'local module, launch folder', 'installed module, other folder'],
)
def test_a_command_that_imports_the_agent_differently_from_another_folder_is_left_out(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    local_agent: str,
    local: bool,
    elsewhere: bool,
    printed: bool,
) -> None:
    folder = tmp_path / 'elsewhere' if elsewhere else tmp_path
    folder.mkdir(exist_ok=True)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(
        'sys.argv', ['pax', '--database', str(tmp_path / 'config.db'), '--agent', local_agent if local else AGENT]
    )
    ending_in(monkeypatch, folder)
    cli.run()
    assert ('Resume this session' in capsys.readouterr().out) is printed


def test_a_folder_the_worktree_cleanup_removes_gets_the_browser_command(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    folder = tmp_path / 'worktree'
    folder.mkdir()
    database = tmp_path / 'config.db'
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr('sys.argv', ['pax', '--database', str(database)])

    def remove_folder(**kwargs: object) -> None:
        folder.rmdir()

    monkeypatch.setattr(worktrees, 'offer_worktree_cleanup', remove_folder)
    ending_in(monkeypatch, folder)
    cli.run()
    assert capsys.readouterr().out.endswith(
        f'was removed. Select the session in the browser:\npax --resume --database {database}\n'
    )


def test_a_spec_file_agent_keeps_its_command_in_another_folder(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """A spec file is resolved to an absolute path at launch, so it reads the same from any folder."""
    spec = tmp_path / 'agent.yml'
    spec.write_text('model: test\n')
    elsewhere = tmp_path / 'elsewhere'
    elsewhere.mkdir()
    database = tmp_path / 'config.db'
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr('sys.argv', ['pax', '--database', str(database), '--agent', 'agent.yml'])
    ending_in(monkeypatch, elsewhere)
    cli.run()
    assert capsys.readouterr().out.endswith(
        f'Resume this session from {elsewhere} with:\npax --resume abc --database {database} --agent {spec.resolve()}\n'
    )


@pytest.mark.parametrize(
    ('platform', 'argument', 'printed'),
    [
        ('linux', '-a.b', "'-a.b'"),
        ('linux', '--a.b', '--a.b'),
        ('linux', '--%', None),
        ('linux', '~/x', "'~/x'"),
        ('linux', '=ls', "'=ls'"),
        ('linux', '@a', "'@a'"),
        ('linux', '#a', "'#a'"),
        ('linux', 'my_pkg.agents:agent', 'my_pkg.agents:agent'),
        ('win32', 'C:\\dir\\', None),
        ('win32', 'C:\\x\\a.db', 'C:\\x\\a.db'),
        ('win32', '-a.b', '"-a.b"'),
        ('win32', 'a"b', None),
        ('linux', 'a"b', "'a\"b'"),
        ('win32', '~\\x', '"~\\x"'),
    ],
)
def test_the_quoting_of_one_argument(
    monkeypatch: pytest.MonkeyPatch, platform: str, argument: str, printed: str | None
) -> None:
    """`run()` builds only flags, UUIDs, absolute paths and `MODULE:ATTR`, so these shapes cannot reach it through `run()`."""
    monkeypatch.setattr(sys, 'platform', platform)
    assert cli._shell_command([argument]) == printed  # pyright: ignore[reportPrivateUsage]


def test_a_removed_folder_still_gets_the_browser_command_with_a_local_agent(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], local_agent: str
) -> None:
    database = tmp_path / 'config.db'
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr('sys.argv', ['pax', '--database', str(database), '--agent', local_agent])
    ending_in(monkeypatch, tmp_path / 'gone')
    cli.run()
    assert capsys.readouterr().out.endswith(
        f'was removed. Select the session in the browser:\npax --resume --database {database} --agent {local_agent}\n'
    )


def test_an_agent_module_in_an_environment_inside_the_launch_folder_counts_as_installed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], local_agent: str
) -> None:
    """A virtual environment inside the project holds installed modules, which import from any folder."""
    elsewhere = tmp_path / 'elsewhere'
    elsewhere.mkdir()
    database = tmp_path / 'config.db'
    monkeypatch.chdir(tmp_path)
    # A patched `sys.prefix` makes `sysconfig` rebuild its variables, which races with other threads reading them.
    monkeypatch.setattr(agent_import, 'sys', SimpleNamespace(modules=sys.modules, path=sys.path, prefix=str(tmp_path)))
    monkeypatch.setattr('sys.argv', ['pax', '--database', str(database), '--agent', local_agent])
    ending_in(monkeypatch, elsewhere)
    cli.run()
    assert capsys.readouterr().out.endswith(
        f'Resume this session from {elsewhere} with:\npax --resume abc --database {database} --agent {local_agent}\n'
    )


@pytest.mark.parametrize(
    ('platform', 'name', 'quoted'),
    [
        ('linux', 'plain', '{}'),
        ('linux', "o'brien", None),
        ('linux', 'OneDrive - Contoso, Ltd', "'{}'"),
        ('linux', 'R&D (x86); $HOME `x` #1 @a ~b =c %d', "'{}'"),
        ('linux', 'say\u201cit\u201d', "'{}'"),
        ('linux', 'jos\u00e9', "'{}'"),
        ('win32', 'jos\u00e9', '"{}"'),
        ('win32', 'PROGRA~1', '"{}"'),
        ('win32', "O'Brien", '"{}"'),
        ('win32', 'OneDrive - Contoso, Ltd', '"{}"'),
        ('win32', 'R&D', '"{}"'),
        ('win32', 'plain', '{}'),
        ('win32', '100%', None),
        ('win32', 'a$b', None),
        ('win32', 'wow!', None),
        ('win32', 'a`b', None),
        ('win32', 'Dave\u2018s', '"{}"'),
        ('win32', 'Dave\u2019s', '"{}"'),
        ('win32', 'high\u201b', '"{}"'),
        ('win32', 'low\u201a', '"{}"'),
        ('win32', 'say\u201cit', None),
        ('win32', 'say\u201dit', None),
        ('win32', 'say\u201eit', None),
        ('linux', 'new\nline', None),
        ('linux', "a\\'b; echo hi #", None),
        ('linux', 'back\\slash', None),
        ('linux', 'wow!', None),
        ('linux', 'q\u2018x', None),
        ('linux', 'q\u2019x', None),
        ('linux', 'q\u201ax', None),
        ('linux', 'q\u201bx', None),
        ('win32', 'esc\x1b', None),
    ],
)
def test_a_command_a_shell_would_misread_is_quoted_or_left_out(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    platform: str,
    name: str,
    quoted: str | None,
) -> None:
    monkeypatch.chdir(tmp_path)
    database = tmp_path / name / 'config.db'
    monkeypatch.setattr('sys.argv', ['pax', '--database', str(database)])
    ending_in(monkeypatch, tmp_path, platform=platform)
    cli.run()
    output = capsys.readouterr().out
    if quoted is None:
        assert 'Resume this session' not in output
    else:
        assert output.endswith(f'pax --resume abc --database {quoted.format(database)}\n')


@pytest.mark.parametrize(
    ('platform', 'name', 'shown'),
    [
        ('linux', '$(echo PWNED >&2)', "'{}'"),
        ('linux', "o'brien", None),
        ('linux', 'esc\x1b', None),
        ('win32', 'R&D', '"{}"'),
        ('win32', 'a$b', None),
    ],
)
def test_the_named_folder_is_quoted_as_an_argument_or_nothing_prints(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    platform: str,
    name: str,
    shown: str | None,
) -> None:
    """Pasted with the command, the line naming the folder runs too."""
    monkeypatch.chdir(tmp_path)
    folder = tmp_path / name
    folder.mkdir()
    monkeypatch.setattr('sys.argv', ['pax'])
    ending_in(monkeypatch, folder, platform=platform)
    cli.run()
    output = capsys.readouterr().out
    if shown is None:
        assert 'Resume this session' not in output
    else:
        assert output.endswith(f'Resume this session from {shown.format(folder)} with:\npax --resume abc\n')


def test_the_launch_folder_is_not_named_so_it_needs_no_quoting(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    folder = tmp_path / "o'brien"
    folder.mkdir()
    monkeypatch.chdir(folder)
    monkeypatch.setattr('sys.argv', ['pax'])
    ending_in(monkeypatch, folder)
    cli.run()
    assert capsys.readouterr().out.endswith('Resume this session with:\npax --resume abc\n')


def test_the_default_database_is_left_out_and_another_folder_is_named(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.chdir(tmp_path)
    folder = tmp_path / 'elsewhere'
    folder.mkdir()
    monkeypatch.setattr('sys.argv', ['pax'])
    ending_in(monkeypatch, folder)
    cli.run()
    assert capsys.readouterr().out.endswith(f'Resume this session from {folder} with:\npax --resume abc\n')


def test_a_removed_folder_points_to_the_session_browser(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    folder = tmp_path / 'removed'
    monkeypatch.setattr('sys.argv', ['pax'])
    ending_in(monkeypatch, folder)
    cli.run()
    assert capsys.readouterr().out.endswith(
        f'The folder of session abc, {folder}, was removed. Select the session in the browser:\npax --resume\n'
    )


@pytest.mark.parametrize(
    ('session_id', 'name', 'named'),
    [
        ('$(echo PWNED >&2)', 'removed', "'$(echo PWNED >&2)', {}"),
        ('abc', '$(echo PWNED >&2)', "abc, '{}'"),
        ('abc\x1b', 'removed', None),
        ("it's", 'removed', None),
        ('abc', "o'brien", None),
    ],
)
def test_a_removed_folder_and_its_session_id_are_quoted_as_arguments_or_nothing_prints(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    session_id: str,
    name: str,
    named: str | None,
) -> None:
    folder = tmp_path / name
    monkeypatch.setattr('sys.argv', ['pax'])
    ending_in(monkeypatch, folder, session_id=session_id)
    cli.run()
    output = capsys.readouterr().out
    if named is None:
        assert 'was removed' not in output
    else:
        assert output.endswith(
            f'The folder of session {named.format(folder)}, was removed. Select the session in the browser:\npax --resume\n'
        )


def test_an_update_restart_keeps_the_launch_folder(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """`/update` restarts Pax where the session worked, while the user's shell stays where Pax was launched."""
    moved = tmp_path / 'moved'
    moved.mkdir()
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr('sys.argv', ['pax'])
    # Registers the variable `run` sets for the new build, so it is restored after the test.
    monkeypatch.setenv('PAX_RELAUNCH_LAUNCH_FOLDER', '')
    monkeypatch.delenv('PAX_RELAUNCH_LAUNCH_FOLDER')

    async def restart(*args: object, **kwargs: object) -> None:
        os.chdir(moved)
        raise Relaunch(executable='/b/pax', session_id='abc')

    def execv(path: str, argv: list[str]) -> None:
        pass

    monkeypatch.setattr(app, 'chat', restart)
    monkeypatch.setattr(os, 'execv', execv)
    cli.run()
    ending_in(monkeypatch, moved)
    cli.run()
    assert capsys.readouterr().out.endswith(f'Resume this session from {moved} with:\npax --resume abc\n')


@pytest.mark.parametrize('folder', ['link', 'li:nk'])
def test_an_update_restart_keeps_the_database_folder_as_typed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, folder: str
) -> None:
    """`--database` stays the resolved path across `/update`; the as-typed one travels beside it, to stay protected."""
    (tmp_path / 'real').mkdir()
    (tmp_path / folder).symlink_to(tmp_path / 'real', target_is_directory=True)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr('sys.argv', ['pax', '--database', f'{folder}/config.db'])
    # Registers the variable `_relaunch` sets for the new build, so it is restored after the test.
    monkeypatch.setenv('PAX_RELAUNCH_DATABASE_AS_TYPED', '')
    monkeypatch.delenv('PAX_RELAUNCH_DATABASE_AS_TYPED')
    stores: list[SettingsStore] = []
    restarts: list[list[str]] = []

    async def restart(*args: object, store: SettingsStore, **kwargs: object) -> None:
        stores.append(store)
        if not restarts:
            raise Relaunch(executable='/b/pax', session_id='abc')

    def execv(path: str, argv: list[str]) -> None:
        restarts.append(argv)

    monkeypatch.setattr(app, 'chat', restart)
    monkeypatch.setattr(os, 'execv', execv)
    cli.run()
    assert restarts[0][restarts[0].index('--database') + 1] == str(tmp_path / 'real' / 'config.db')
    monkeypatch.setattr('sys.argv', ['pax', *restarts[0][1:]])
    cli.run()
    assert [store.path for store in stores] == [tmp_path / 'real' / 'config.db'] * 2
    assert all(tmp_path / folder / 'config.db' in store.typed_paths for store in stores)
