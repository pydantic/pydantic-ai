"""Exercise the command line: one installed entry point smoke test, the rest in-process."""

import argparse
import asyncio
import gc
import os
import sqlite3
import subprocess
import sys
import threading
from collections.abc import Coroutine
from contextlib import closing
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Literal

import pytest

import pydantic_ai_pax.ui.rendering.splash
from pydantic_ai.messages import ModelMessage, ModelRequest, ModelResponse, TextPart, UserPromptPart
from pydantic_ai.models import infer_model_profile
from pydantic_ai.profiles import ModelProfile
from pydantic_ai_harness.step_persistence import ContinuableSnapshot, RunRecord, SqliteStepStore, StepEvent
from pydantic_ai_pax.__main__ import main
from pydantic_ai_pax.cli import cli, self_update
from pydantic_ai_pax.cli.self_update import Installed
from pydantic_ai_pax.config.settings_store import SettingsStore
from pydantic_ai_pax.models import claude_code
from pydantic_ai_pax.paths import config_dir
from pydantic_ai_pax.runtime import session_runtime
from pydantic_ai_pax.ui.rendering.splash import Splash
from tests._timeouts import READINESS_WAIT_TIMEOUT
from tests.pax.cli_runner import CliRunner


@pytest.mark.subprocess(
    reason='smoke-tests the installed `python -m pydantic_ai_pax` entry point; the other CLI tests run in-process'
)
def test_installed_entry_point_starts_and_exits(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """`python -m pydantic_ai_pax` without a model: the one launch here that crosses the process boundary."""
    # Subprocess coverage adds import overhead to the CLI startup hang guard.
    for name in tuple(os.environ):
        if name.startswith('COVERAGE_'):
            monkeypatch.delenv(name)
    env = dict(os.environ, CLAI_NO_SPLASH='1')
    env.pop('CLAI_MODEL', None)
    result = subprocess.run(
        [sys.executable, '-m', 'pydantic_ai_pax', '--database', str(tmp_path / 'config.db')],
        input='/exit\n',
        text=True,
        capture_output=True,
        env=env,
        timeout=READINESS_WAIT_TIMEOUT,
        check=False,
    )
    assert result.returncode == 0, result.stderr


@pytest.mark.parametrize(
    ('args', 'returncode'), [([], 0), (['--model', 'test', '--request-limit', '12'], 0), (['--request-limit', '0'], 2)]
)
def test_cli_startup(tmp_path: Path, run_cli: CliRunner, args: list[str], returncode: int) -> None:
    result = run_cli('--database', str(tmp_path / 'config.db'), *args, cwd=tmp_path)
    assert result.returncode == returncode, result.stderr


@pytest.mark.parametrize(
    ('running', 'printed'),
    [
        (Installed(version='0.73.0'), 'pax 0.73.0'),
        (Installed(version='0.74.0.dev3', commit='0123456789abcdef'), 'pax 0.74.0.dev3 (012345678)'),
    ],
    ids=['release', 'main'],
)
def test_version_prints_and_exits(
    tmp_path: Path, run_cli: CliRunner, monkeypatch: pytest.MonkeyPatch, running: Installed, printed: str
) -> None:
    monkeypatch.setattr(self_update, 'installed', lambda: running)
    # Other arguments are ignored, as with argparse's own `version` action: no prompt runs, no database is made.
    result = run_cli('--version', '--database', str(tmp_path / 'config.db'), '-p', 'hello', cwd=tmp_path)
    assert (result.returncode, result.stdout, result.stderr) == (0, f'{printed}\n', '')
    assert not (tmp_path / 'config.db').exists()


def test_version_names_the_legacy_clai2_command(
    tmp_path: Path, run_cli: CliRunner, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A `uv tool install pydantic-clai2` environment runs Pax as `clai2`, so `--version` says so."""
    monkeypatch.setattr(sys, 'prefix', str(tmp_path / 'tools' / 'pydantic-clai2'))
    monkeypatch.setattr(self_update, 'installed', lambda: Installed(version='0.73.0'))
    assert run_cli('--version').stdout == 'clai2 0.73.0\n'


def test_version_reads_the_installed_distribution(run_cli: CliRunner) -> None:
    # A `git+` or `main` install appends its short commit, so only the start is fixed.
    assert run_cli('--version').stdout.startswith(f'pax {self_update.installed().version}')


def test_first_model_window_lookup_runs_off_the_event_loop(
    tmp_path: Path, run_cli: CliRunner, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The first lookup imports the model's provider SDK: on the event loop, keys typed at the new prompt would wait."""
    on_event_loop: list[bool] = []

    def recorded(model: str) -> ModelProfile:
        on_event_loop.append(threading.current_thread() is threading.main_thread())
        return infer_model_profile(model)

    monkeypatch.setattr(session_runtime, 'infer_model_profile', recorded)
    result = run_cli('--database', str(tmp_path / 'config.db'), '--model', 'openai:gpt-5', cwd=tmp_path)
    assert result.returncode == 0, result.stderr
    assert on_event_loop[0] is False


@pytest.mark.parametrize(
    ('model', 'modules', 'missing'),
    [
        ('groq:llama-3.3-70b-versatile', ('groq',), 'the `groq` extra is not installed'),
        ('claude-agent:claude-opus-5-5', ('claude_agent_sdk',), 'has no Claude Agent SDK'),
    ],
)
def test_saved_model_without_its_sdk_keeps_the_session(
    tmp_path: Path,
    run_cli: CliRunner,
    monkeypatch: pytest.MonkeyPatch,
    model: str,
    modules: tuple[str, ...],
    missing: str,
) -> None:
    """A saved model whose provider SDK is missing is reported at startup and on a turn, and `/model` still runs."""
    monkeypatch.setattr(claude_code, 'add_sdk_path', lambda: None)
    for name in modules:
        monkeypatch.setitem(sys.modules, name, None)
    for name in (
        'pydantic_ai.models.groq',
        'pydantic_ai.providers.groq',
        'pydantic_ai.models.claude_agent',
        'pydantic_ai.providers.claude_agent',
        'pydantic_ai.providers._claude_agent_sessions',
    ):
        monkeypatch.delitem(sys.modules, name, raising=False)
    database = tmp_path / 'config.db'
    SettingsStore(database).set('model', model)
    result = run_cli('--database', str(database), cwd=tmp_path, input='hello\n/model test\n/exit\n')
    assert result.returncode == 0, result.stderr
    output = ' '.join(result.stdout.split())
    assert missing in output
    assert output.count('Run /login claude-agent' if 'claude' in model else 'uv tool install') == 2
    assert 'Turn failed' in output
    assert 'Saved model. Applied.' in output
    assert 'never ran' not in output


def test_startup_looks_in_the_claude_agent_sdk_folder_first(
    tmp_path: Path, run_cli: CliRunner, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The SDK `/login claude-agent` installs in Pax's own folder is importable when the saved model's profile loads."""
    calls: list[str] = []
    monkeypatch.setattr(claude_code, 'add_sdk_path', lambda: calls.append('sdk path'))

    def profile(model: str) -> ModelProfile:
        calls.append(model)
        return ModelProfile()

    monkeypatch.setattr(session_runtime, 'infer_model_profile', profile)
    database = tmp_path / 'config.db'
    SettingsStore(database).set('model', 'claude-agent:claude-opus-5-5')
    result = run_cli('--database', str(database), cwd=tmp_path)
    assert result.returncode == 0, result.stderr
    assert calls[:2] == ['sdk path', 'claude-agent:claude-opus-5-5']


@pytest.mark.parametrize('args', [[], ['config', 'show']])
def test_cli_recovers_unsupported_theme_without_losing_unknown_settings(
    tmp_path: Path, run_cli: CliRunner, args: list[str]
) -> None:
    path = tmp_path / 'config.db'
    saved = {
        'display.theme': '"light"',
        'future.setting': '{"enabled":true}',
        'display.thinking': 'false',
        'model': '"test"',
    }
    with closing(sqlite3.connect(path)) as connection, connection:
        connection.execute('PRAGMA user_version = 1')
        connection.execute('CREATE TABLE settings (key TEXT PRIMARY KEY, value_json TEXT NOT NULL)')
        connection.executemany('INSERT INTO settings VALUES (?, ?)', saved.items())
    result = run_cli('--database', str(path), *args, cwd=tmp_path)
    assert result.returncode == 2, result.stderr
    assert 'Unknown theme: light' in result.stderr
    with closing(sqlite3.connect(path)) as connection:
        assert dict(connection.execute('SELECT key, value_json FROM settings')) == saved
    for command in (['config', 'reset', 'display.theme'], args):
        result = run_cli('--database', str(path), *command)
        assert result.returncode == 0, result.stderr
    del saved['display.theme']
    store = SettingsStore(path)
    assert store.overrides() == {'display.thinking': False, 'model': 'test'}
    assert not store.load().thinking
    with closing(sqlite3.connect(path)) as connection:
        assert dict(connection.execute('SELECT key, value_json FROM settings')) == saved


@pytest.mark.parametrize('args', [[], ['config', 'show']])
def test_cli_names_each_rejected_saved_setting_and_how_to_clear_it(
    tmp_path: Path, run_cli: CliRunner, args: list[str]
) -> None:
    """Not a VCR test: the setting is read from a local SQLite settings database before any model request."""
    path = tmp_path / 'config.db'
    # Saved out of alphabetical order, as a later `/set` would leave them; Pax names them sorted.
    saved = {'run.request_limit': '0', 'model': '"test"', 'display.theme': '"light"'}
    with closing(sqlite3.connect(path)) as connection, connection:
        connection.execute('PRAGMA user_version = 1')
        connection.execute('CREATE TABLE settings (key TEXT PRIMARY KEY, value_json TEXT NOT NULL)')
        connection.executemany('INSERT INTO settings VALUES (?, ?)', saved.items())
    result = run_cli('--database', str(path), *args, cwd=tmp_path)
    assert result.returncode == 2, result.stderr
    lines = result.stderr.splitlines()
    # The reset names this `--database`, so it clears the setting that stopped this launch.
    reset = f'pax --database {path.resolve()} config reset'
    assert lines[0].startswith('pax: saved setting display.theme is invalid: Unknown theme: light. Choose from: ')
    assert lines[0].endswith(f'Run `{reset} display.theme` to fix it.')
    assert lines[1:] == [
        'pax: saved setting run.request_limit is invalid: Input should be greater than 0. '
        f'Run `{reset} run.request_limit` to fix it.'
    ]
    # `run.request_limit` is otherwise changed only from a session, which cannot start while its value is rejected.
    for command in (['config', 'reset', 'display.theme'], ['config', 'reset', 'run.request_limit'], args):
        result = run_cli('--database', str(path), *command)
        assert result.returncode == 0, result.stderr
    assert SettingsStore(path).overrides() == {'model': 'test'}


def test_cli_reset_hint_names_the_command_and_leaves_out_the_default_database(
    tmp_path: Path, run_cli: CliRunner
) -> None:
    """Under `python -m`, the hint still names the installed command, and the default database needs no `--database`.

    Not a VCR test: the setting is read from a local SQLite settings database before any model request.
    """
    path = config_dir() / 'config.db'
    path.parent.mkdir(parents=True)
    with closing(sqlite3.connect(path)) as connection, connection:
        connection.execute('PRAGMA user_version = 1')
        connection.execute('CREATE TABLE settings (key TEXT PRIMARY KEY, value_json TEXT NOT NULL)')
        connection.execute("INSERT INTO settings VALUES ('run.request_limit', '0')")
    result = run_cli('config', 'show', cwd=tmp_path, prog='__main__.py')
    assert result.returncode == 2, result.stderr
    assert result.stderr == (
        '__main__.py: saved setting run.request_limit is invalid: Input should be greater than 0. '
        'Run `pax config reset run.request_limit` to fix it.\n'
    )


def test_cli_names_a_rejected_saved_setting_without_a_command_it_cannot_quote(
    tmp_path: Path, run_cli: CliRunner
) -> None:
    """A database path no shell quoting carries intact gets no reset command to paste, only the setting's name.

    Not a VCR test: the setting is read from a local SQLite settings database before any model request.
    """
    folder = tmp_path / "it's"
    folder.mkdir()
    path = folder / 'config.db'
    with closing(sqlite3.connect(path)) as connection, connection:
        connection.execute('PRAGMA user_version = 1')
        connection.execute('CREATE TABLE settings (key TEXT PRIMARY KEY, value_json TEXT NOT NULL)')
        connection.execute("INSERT INTO settings VALUES ('run.request_limit', '0')")
    result = run_cli('--database', str(path), 'config', 'show', cwd=tmp_path)
    assert result.returncode == 2, result.stderr
    assert result.stderr == 'pax: saved setting run.request_limit is invalid: Input should be greater than 0.\n'


@pytest.mark.parametrize(
    'args',
    [
        ['sessions', 'foo'],
        ['sessions', '-p', 'hi'],
        ['sessions', '--model', 'x'],
        ['--model', 'x', 'sessions'],
        ['--prompt', 'hi', 'sessions'],
        ['--web', 'sessions'],
        ['--request-limit', '3', 'sessions'],
        ['--database', 'unused.db', 'sessions'],
        ['sessions', '--', 'foo'],
        ['sessions', '--json', 'foo'],
    ],
)
def test_sessions_rejects_ignored_arguments(run_cli: CliRunner, args: list[str]) -> None:
    result = run_cli(*args)
    assert result.returncode == 2
    assert (
        '`sessions` takes only `--json`, `send`, or `prune` or `compact` with `--database`, and no chat or settings options'
        in result.stderr
    )


@pytest.mark.parametrize('database_at', [None, 'before', 'after'])
def test_sessions_prune_deletes_runs_finished_before_the_cutoff(
    run_cli: CliRunner, tmp_path: Path, database_at: Literal['before', 'after'] | None
) -> None:
    """It prunes the sessions beside the default or a `--database` settings database.

    Not a VCR test: local SQLite state, with no model request.
    """
    database = ['--database', str(tmp_path / 'custom' / 'config.db')] if database_at else []
    folder = tmp_path / 'custom' if database_at else config_dir()
    steps = SqliteStepStore(database=folder / 'sessions.db')

    async def finish(run_id: str, age: int) -> None:
        await steps.register_run(RunRecord(run_id=run_id))
        at = datetime.now(UTC) - timedelta(days=age)
        await steps.append_event(StepEvent(run_id=run_id, kind='run_completed', step_index=0, timestamp=at))

    for run_id, age in (('oldest', 40), ('older', 40), ('old', 31), ('new', 29)):
        asyncio.run(finish(run_id, age))
    for days, deleted in (('35', '2 finished runs'), ('30', '1 finished run'), ('30', '0 finished runs')):
        prune = ['sessions', 'prune', '--older-than', days]
        result = run_cli(*(prune + database if database_at == 'after' else database + prune))
        assert result.returncode == 0
        assert f'Deleted the step data of {deleted}.' in result.stdout
    assert [run.run_id for run in asyncio.run(steps.list_runs())] == ['new']
    for days in ('-1', '36501'):
        result = run_cli('sessions', 'prune', '--older-than', days)
        assert result.returncode == 2
        assert 'DAYS is a whole number of days, from 0 to 36500' in result.stderr


@pytest.mark.parametrize('database_at', [None, 'before', 'after'])
def test_sessions_compact_stores_old_checkpoints_once(
    run_cli: CliRunner, tmp_path: Path, database_at: Literal['before', 'after'] | None
) -> None:
    """Not a VCR test: local CLI and SQLite state, with no provider request to record."""
    option = ['--database', str(tmp_path / 'custom' / 'config.db')] if database_at else []
    command = ['sessions', 'compact', *option] if database_at == 'after' else [*option, 'sessions', 'compact']
    database = (tmp_path / 'custom' if database_at else config_dir()) / 'sessions.db'
    assert run_cli(*command).stdout == 'Nothing to compact.\n'
    asyncio.run(SqliteStepStore(database=database).latest_snapshot(run_id='r1'))
    with closing(sqlite3.connect(database)) as conn, conn:
        # A checkpoint as Pax saved it before 0.58, with its history inline.
        conn.execute(
            'INSERT INTO snapshots (run_id, step_index, timestamp, messages) VALUES (?, ?, ?, ?)',
            ('r1', 0, '2026-01-01T00:00:00+00:00', '[]'),
        )

    result = run_cli(*command)
    assert result.returncode == 0
    assert result.stdout == (
        'Stored checkpoints and messages compacted: 1. To return the freed space to the disk, close every Pax '
        f"and run `sqlite3 sessions.db 'VACUUM'` in {database.parent}.\n"
    )
    with closing(sqlite3.connect(database)) as conn:
        assert conn.execute('SELECT messages FROM snapshots').fetchall() == [('{"stored_messages": 0}',)]


@pytest.mark.parametrize('inline', [False, True], ids=['deltas-only', 'both'])
def test_sessions_compact_rewrites_full_reference_snapshots_as_deltas(run_cli: CliRunner, inline: bool) -> None:
    """Not a VCR test: local CLI and SQLite state, with no provider request to record."""
    database = config_dir() / 'sessions.db'
    store = SqliteStepStore(database=database, media_store=None)

    async def save_whole_history() -> None:
        history: list[ModelMessage] = []
        for turn in range(3):
            history = [
                *history,
                ModelRequest(parts=[UserPromptPart(content=f'question {turn}')]),
                ModelResponse(parts=[TextPart(content=f'answer {turn}')]),
            ]
            # A direct save references the whole history, as every save did before deltas.
            await store.save_snapshot(ContinuableSnapshot(run_id='r1', step_index=turn, messages=history))

    asyncio.run(save_whole_history())
    with closing(sqlite3.connect(database)) as conn, conn:
        before = conn.execute('SELECT COUNT(*) FROM snapshot_message_refs').fetchone()[0]
        if inline:
            # And a checkpoint of another run as Pax saved it before 0.58, so both passes have something to report.
            conn.execute(
                'INSERT INTO snapshots (run_id, step_index, timestamp, messages) VALUES (?, ?, ?, ?)',
                ('r0', 0, '2026-01-01T00:00:00+00:00', '[]'),
            )

    result = run_cli('sessions', 'compact')
    assert result.returncode == 0
    stored = 'Stored checkpoints and messages compacted: 1. ' if inline else ''
    assert result.stdout == (
        f'{stored}Snapshots rewritten as deltas of later ones: 2. To return the freed space to the disk, close every '
        f"Pax and run `sqlite3 sessions.db 'VACUUM'` in {database.parent}.\n"
    )
    with closing(sqlite3.connect(database)) as conn:
        assert conn.execute('SELECT COUNT(*) FROM snapshot_message_refs').fetchone()[0] < before
    # The compacted run still reads back whole, and a second pass finds nothing to do.
    snap = asyncio.run(store.latest_snapshot(run_id='r1'))
    assert snap is not None and len(snap.messages) == 6
    assert run_cli('sessions', 'compact').stdout == 'Nothing to compact.\n'


@pytest.mark.parametrize(
    ('code', 'raised', 'match'),
    [
        (sqlite3.SQLITE_BUSY, SystemExit, 'stayed locked by another Pax; run it again'),
        (sqlite3.SQLITE_IOERR, sqlite3.OperationalError, 'disk I/O error'),
    ],
)
def test_sessions_compact_explains_only_a_locked_database(
    monkeypatch: pytest.MonkeyPatch, code: int, raised: type[BaseException], match: str
) -> None:
    """Not a VCR test: local CLI and SQLite state, with no provider request to record."""
    asyncio.run(SqliteStepStore(database=config_dir() / 'sessions.db').latest_snapshot(run_id='r1'))
    error = sqlite3.OperationalError('database is locked' if code == sqlite3.SQLITE_BUSY else 'disk I/O error')
    error.sqlite_errorcode = code

    async def compact(self: SqliteStepStore) -> int:
        raise error

    monkeypatch.setattr(SqliteStepStore, 'compact_inline_snapshots', compact)
    monkeypatch.setattr(sys, 'argv', ['pax', 'sessions', 'compact'])
    with pytest.raises(raised, match=match):
        cli.run()


def test_cli_startup_interrupt(tmp_path: Path, run_cli: CliRunner, monkeypatch: pytest.MonkeyPatch) -> None:
    def interrupted(coroutine: Coroutine[object, object, object]) -> None:
        coroutine.close()
        raise KeyboardInterrupt

    monkeypatch.setattr(asyncio, 'run', interrupted)
    assert run_cli('--database', str(tmp_path / 'config.db'), cwd=tmp_path).returncode == 0


@pytest.mark.parametrize(('state', 'enabled'), [('enabled', True), ('disabled', False), ('corrupt', False)])
def test_startup_saved_splash(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, state: str, enabled: bool) -> None:
    """A bare launch reads `display.splash` before the heavy imports, and a corrupt database turns it off."""
    monkeypatch.setenv('XDG_CONFIG_HOME', str(tmp_path))
    monkeypatch.delenv('PAX_NO_SPLASH', raising=False)
    monkeypatch.delenv('CLAI_NO_SPLASH', raising=False)
    monkeypatch.setenv('PYDANTIC_AI_NO_BANNER', '1')  # `main` sets it; this restores it after the test.
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(sys, 'argv', ['clai2'])
    path = tmp_path / 'pydantic-ai-pax' / 'config.db'
    store = SettingsStore(path)
    if state == 'corrupt':
        path.write_text('not sqlite')
    else:
        store.set('display.splash', state == 'enabled')
    requested: list[bool] = []

    class RecordingSplash(Splash):
        def __init__(self, *, enabled: bool = True) -> None:
            requested.append(enabled)
            super().__init__(enabled=enabled)

    def run(*, splash: Splash | None = None) -> None:
        assert isinstance(splash, RecordingSplash)

    monkeypatch.setattr(pydantic_ai_pax.ui.rendering.splash, 'Splash', RecordingSplash)
    monkeypatch.setattr(cli, 'run', run)
    main()
    assert requested == [enabled]


@pytest.mark.parametrize(
    ('pax_value', 'clai_value', 'expected_enabled'),
    [
        ('1', None, False),
        (None, '1', False),
        ('1', '', False),
        ('', '1', False),
        ('', '', True),
    ],
)
def test_no_splash_env_prefers_pax_and_accepts_clai(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    pax_value: str | None,
    clai_value: str | None,
    expected_enabled: bool,
) -> None:
    """`PAX_NO_SPLASH` and fallback `CLAI_NO_SPLASH` both disable the startup splash."""
    monkeypatch.setenv('XDG_CONFIG_HOME', str(tmp_path))
    monkeypatch.delenv('PAX_NO_SPLASH', raising=False)
    monkeypatch.delenv('CLAI_NO_SPLASH', raising=False)
    if pax_value is not None:
        monkeypatch.setenv('PAX_NO_SPLASH', pax_value)
    if clai_value is not None:
        monkeypatch.setenv('CLAI_NO_SPLASH', clai_value)
    monkeypatch.setenv('PYDANTIC_AI_NO_BANNER', '1')
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(sys, 'argv', ['pax'])
    requested: list[bool] = []

    class RecordingSplash(Splash):
        def __init__(self, *, enabled: bool = True) -> None:
            requested.append(enabled)
            super().__init__(enabled=enabled)

    def run(*, splash: Splash | None = None) -> None:
        assert isinstance(splash, RecordingSplash)

    monkeypatch.setattr(pydantic_ai_pax.ui.rendering.splash, 'Splash', RecordingSplash)
    monkeypatch.setattr(cli, 'run', run)
    main()
    assert requested == [expected_enabled]


def test_a_launch_imports_with_the_collector_off_and_stops_its_splash(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class Stopped(Exception):
        pass

    calls: list[str] = []

    class StoppedSplash(Splash):
        def stop(self) -> None:
            calls.append('stop')

    def resolve_paths(args: argparse.Namespace) -> None:
        calls.append('resolve')
        raise Stopped

    for name in ('disable', 'freeze', 'enable'):
        monkeypatch.setattr(gc, name, lambda name=name: calls.append(name))
    monkeypatch.setattr(cli, '_resolve_paths', resolve_paths)
    monkeypatch.setattr(sys, 'argv', ['pax'])
    with pytest.raises(Stopped):
        cli.run(splash=StoppedSplash(enabled=False))
    # The imports ran between `disable` and `freeze`; the paths resolve with the collector back on.
    assert calls == ['disable', 'freeze', 'enable', 'stop', 'resolve']
