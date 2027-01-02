"""Settings survive upgrades, branch switches, and rejected operations."""

import io
import json
import os
import sqlite3
from contextlib import closing
from pathlib import Path

import pytest
from pydantic import BaseModel, ConfigDict, JsonValue, TypeAdapter, ValidationError, model_validator
from rich.console import Console

from pydantic_ai import Agent, FunctionToolCallEvent, FunctionToolResultEvent
from pydantic_ai.capabilities import CompactionThreshold
from pydantic_ai.messages import ToolCallPart, ToolReturnPart
from pydantic_ai.models.test import TestModel
from pydantic_ai_harness.compaction import FallbackCompaction
from pydantic_ai_harness.file_system import FileChangeRequestedEvent, FileWrittenEvent
from pydantic_ai_harness.shell import CommandFinishedEvent, CommandOutputEvent, CommandStartedEvent
from pydantic_ai_pax import DEFAULT_PLUGINS, StreamRenderer
from pydantic_ai_pax.builtin_plugins.aoe import AoePlugin
from pydantic_ai_pax.builtin_plugins.cdp_browser import CDPBrowserSettings
from pydantic_ai_pax.builtin_plugins.coder import DEFAULT_SKILL_FOLDERS, CoderSettings
from pydantic_ai_pax.builtin_plugins.compaction import CompactionPlugin, CompactionSettings
from pydantic_ai_pax.builtin_plugins.day_ai import DayAISource
from pydantic_ai_pax.builtin_plugins.freehand import FreehandSettings
from pydantic_ai_pax.builtin_plugins.logfire import LogfireAccount, LogfireSettings, LogfireSource
from pydantic_ai_pax.builtin_plugins.logfire_mcp import LogfireMCPSettings
from pydantic_ai_pax.builtin_plugins.notion import NotionSettings, NotionSource
from pydantic_ai_pax.builtin_plugins.ordinal import OrdinalSource
from pydantic_ai_pax.builtin_plugins.pylon import PylonSettings
from pydantic_ai_pax.builtin_plugins.workspaces import WorkspacesSettings, WorkspacesSource
from pydantic_ai_pax.cli.cli import _settings_for  # pyright: ignore[reportPrivateUsage]
from pydantic_ai_pax.cli.command_context import CommandContext
from pydantic_ai_pax.commands import Commands, config_command
from pydantic_ai_pax.config import (
    DEFAULT_FOOTER_FIELDS,
    DEFAULT_GLOBAL_INSTRUCTION_FILES,
    SETTING_FIELDS,
    PluginSettings,
    Settings,
    features,
    settings_store,
)
from pydantic_ai_pax.config.api_keys import KeyReference
from pydantic_ai_pax.config.input_bindings import InputBindings
from pydantic_ai_pax.config.plugin_requirements import apply_requirements, stored_requirements
from pydantic_ai_pax.config.project_settings import PROJECT_FILE, load_project_settings
from pydantic_ai_pax.config.settings_store import SettingsStore, StoredAccount
from pydantic_ai_pax.mcp import MCPSettings, StdioServer
from pydantic_ai_pax.models import model_settings
from pydantic_ai_pax.models.model_settings import model_settings_from_json
from pydantic_ai_pax.plugins import PluginHost, SessionStart
from pydantic_ai_pax.plugins.loader import PluginLoader
from pydantic_ai_pax.plugins.menus import SettingsMenu
from pydantic_ai_pax.plugins.process_plugins import ProcessPlugins
from pydantic_ai_pax.ui.menus import model_menu
from pydantic_ai_pax.ui.menus.field_menu import FieldMenu
from pydantic_ai_pax.ui.menus.footer_menu import FOOTER_SETTING
from pydantic_ai_pax.ui.menus.input_menu import input_menu
from pydantic_ai_pax.ui.menus.model_menu import ModelSettingsSource
from pydantic_ai_pax.ui.menus.set_menu import SettingsSource
from tests.pax.compaction_triggers import compacts_past_share
from tests.pax.dialog_script import Pick, ScriptedDialogs, Type
from tests.pax.test_logfire import Recorder, observability_loader, recorder as recorder


@pytest.mark.parametrize('user_tag', [None, 'git-email', 'false'])
async def test_logfire_user_tag_settings_survive_older_builds(
    tmp_path: Path, recorder: Recorder, monkeypatch: pytest.MonkeyPatch, user_tag: str | None
) -> None:
    loader, store = observability_loader(tmp_path)
    # Saved by a build before user tags: set up with a token, but no sign-in email was recorded.
    previous = PluginSettings(
        id='observability',
        factory='pydantic_clai2.builtin_plugins.logfire',
        settings={
            'send_to_logfire': False,
            'include_content': False,
            'service_name': 'shared-project',
            'token': {'name': 'LOGFIRE_TOKEN_TEAM'},
        },
    )
    store.save_plugin(previous)
    try:
        await loader.load_all()
        loaded = loader.entries()[0].loaded
        assert loaded is not None
        settings = loaded.plugin.host.settings(LogfireSettings)
        assert (settings.user_tag, settings.account) == ('logfire-account', None)  # No identity to tag with.
        assert settings.httpx is False
        assert store.plugins() == [previous]  # Loading an old declaration does not rewrite it.
        source = LogfireSource(loaded.plugin.host)
        rows = {row.key: row for row in source.rows()}
        if user_tag is None:
            source.apply(rows['service_name'], 'changed-project')  # Even an unrelated edit saves the defaults.
        else:
            source.apply(rows['user_tag'], user_tag)
        [saved] = store.plugins()
        assert (
            saved.settings['user_tag'] == {None: 'logfire-account', 'git-email': 'git-email', 'false': False}[user_tag]
        )
        assert saved.settings['account'] is None
        requirements = store.plugin_requirements('observability')
        assert requirements == {
            'user_tag': ['logfire-user-tag'],
            'account': ['logfire-user-tag'],
            'httpx': ['logfire-httpx'],
            'variables_key': ['logfire-variables-key'],
        }
        old_view = apply_requirements(
            saved.settings, stored_requirements(requirements, saved.settings), defaults={}, supported=frozenset()
        )
        assert old_view.settings == {
            key: value
            for key, value in saved.settings.items()
            if key not in ('user_tag', 'account', 'httpx', 'variables_key')
        }
        monkeypatch.setattr(features, 'SUPPORTED_FEATURES', frozenset[str]())
        await loader.reload('observability')
        reloaded = loader.entries()[0].loaded
        assert reloaded is not None
        old_settings = reloaded.plugin.host.settings(LogfireSettings)
        assert old_settings.user_tag == 'logfire-account'
        assert not old_settings.include_content
        assert store.plugins() == [saved]  # An older build can read without discarding the newer preference.
    finally:
        await loader.close('exit')
    assert recorder.exporters and all(exporter.closed for exporter in recorder.exporters)


async def test_httpx_opt_in_is_ignored_by_older_builds(tmp_path: Path, recorder: Recorder) -> None:
    loader, store = observability_loader(tmp_path)
    try:
        await loader.load_all()
        host = _observability_host(loader)
        source = LogfireSource(host)
        row = next(row for row in source.rows() if row.key == 'httpx')
        source.apply(row, 'true')
        [saved] = store.plugins()
        assert saved.settings['httpx'] is True
        requirements = store.plugin_requirements('observability')
        assert requirements == {
            'httpx': ['logfire-httpx'],
            'user_tag': ['logfire-user-tag'],
            'account': ['logfire-user-tag'],
            'variables_key': ['logfire-variables-key'],
        }
        old_view = apply_requirements(
            saved.settings,
            stored_requirements(requirements, saved.settings),
            defaults={'httpx': False},
            supported=frozenset({'logfire-user-tag'}),
        )
        assert old_view.settings['httpx'] is False
        assert store.plugins() == [saved]
    finally:
        await loader.close('exit')


async def test_freehand_purist_mode_is_ignored_by_older_builds(tmp_path: Path) -> None:
    """An older build reads Freehand without `purist`, so its plugin still loads, and the saved value stays."""
    store = SettingsStore(tmp_path / 'config.db')
    freehand = next(plugin for plugin in DEFAULT_PLUGINS if plugin.id == 'freehand')
    loader: PluginLoader[None] = PluginLoader(
        store=store,
        console=Console(file=io.StringIO()),
        commands=Commands(),
        session_start=lambda: SessionStart(agent=Agent(TestModel())),
        builtin=(freehand,),
    )
    await loader.load_all()
    await loader.enable('freehand')
    await loader.save_settings('freehand', FreehandSettings(purist=True))
    [saved] = store.plugins()
    requirements = store.plugin_requirements('freehand')
    assert (saved.settings['purist'], requirements) == (True, {'purist': ['freehand-purist']})
    old_view = apply_requirements(
        saved.settings, stored_requirements(requirements, saved.settings), defaults={}, supported=frozenset()
    )
    assert 'purist' not in old_view.settings
    FreehandSettings.model_validate(old_view.settings)
    assert store.plugins() == [saved]
    await loader.close('exit')


async def test_variables_key_is_ignored_by_older_builds(tmp_path: Path, recorder: Recorder) -> None:
    """A build without `variables_key` forbids unknown settings, so the key is tagged for it to drop instead."""
    loader, store = observability_loader(tmp_path)
    try:
        await loader.load_all()
        source = LogfireSource(_observability_host(loader))
        row = next(row for row in source.rows() if row.key == 'variables_key')
        source.apply(row, 'LOGFIRE_API_KEY_TEAM')
        [saved] = store.plugins()
        assert saved.settings['variables_key'] == {'name': 'LOGFIRE_API_KEY_TEAM'}
        requirements = store.plugin_requirements('observability')
        old_view = apply_requirements(
            saved.settings,
            stored_requirements(requirements, saved.settings),
            defaults={},
            supported=frozenset({'logfire-user-tag', 'logfire-httpx'}),
        )
        assert 'variables_key' not in old_view.settings
        assert old_view.ignored == {'variables_key': frozenset({'logfire-variables-key'})}
        assert store.plugins() == [saved]
    finally:
        await loader.close('exit')


@pytest.mark.parametrize('ui_events', [None, False, True])
async def test_logfire_ui_events_default_preserves_saved_overrides(
    tmp_path: Path, recorder: Recorder, ui_events: bool | None
) -> None:
    loader, store = observability_loader(tmp_path)
    # Historical declarations either omitted UI events (then default off), or saved an explicit choice.
    previous = PluginSettings(
        id='observability',
        factory='pydantic_clai2.builtin_plugins.logfire',
        settings={'send_to_logfire': False, 'include_content': False, 'service_name': 'shared-project'},
    )
    if ui_events is not None:
        previous.settings['ui_events'] = ui_events
    store.save_plugin(previous)
    expected = ui_events is not False
    try:
        await loader.load_all()
        host = _observability_host(loader)
        assert host.settings(LogfireSettings).ui_events is expected
        assert store.plugins() == [previous]  # No migration or write on load.
        source = LogfireSource(host)
        rows = {row.key: row for row in source.rows()}
        source.apply(rows['service_name'], 'changed-project')
        [saved] = store.plugins()
        assert saved.settings['ui_events'] is expected
        assert saved.settings['include_content'] is False
        assert saved.settings['send_to_logfire'] is False
        assert SettingsStore(store.path).plugins() == [saved]
        await loader.reload('observability')
        assert _observability_host(loader).settings(LogfireSettings).ui_events is expected
        assert store.plugins() == [saved]
    finally:
        await loader.close('exit')
    assert recorder.exporters and all(exporter.closed for exporter in recorder.exporters)


@pytest.mark.parametrize('include_content', [None, False, True])
async def test_logfire_content_default_is_off_and_keeps_saved_opt_ins(
    tmp_path: Path, recorder: Recorder, include_content: bool | None
) -> None:
    loader, store = observability_loader(tmp_path)
    # Declarations that omitted the content flags were saved when they defaulted on; they now leave content out,
    # deliberately, so an ambient `LOGFIRE_TOKEN` alone never exports prompts. An explicit choice is kept.
    previous = PluginSettings(
        id='observability', factory='pydantic_clai2.builtin_plugins.logfire', settings={'send_to_logfire': False}
    )
    if include_content is not None:
        previous.settings['include_content'] = include_content
        previous.settings['include_binary_content'] = include_content
    store.save_plugin(previous)
    expected = include_content is True
    try:
        await loader.load_all()
        settings = _observability_host(loader).settings(LogfireSettings)
        assert (settings.include_content, settings.include_binary_content) == (expected, expected)
        assert store.plugins() == [previous]  # No migration or write on load.
        source = LogfireSource(_observability_host(loader))
        source.apply(next(row for row in source.rows() if row.key == 'service_name'), 'changed-project')
        [saved] = store.plugins()
        # Saved explicitly, so older builds, which defaulted content on, keep the same choice.
        assert (saved.settings['include_content'], saved.settings['include_binary_content']) == (expected, expected)
    finally:
        await loader.close('exit')


def _observability_host(loader: PluginLoader[None]) -> PluginHost[None]:
    loaded = loader.entries()[0].loaded
    assert loaded is not None
    return loaded.plugin.host


@pytest.mark.parametrize('older_token', [None, KeyReference(name='LOGFIRE_TOKEN_OTHER')])
async def test_an_older_build_changing_the_token_retires_the_sign_in_email(
    tmp_path: Path, recorder: Recorder, monkeypatch: pytest.MonkeyPatch, older_token: KeyReference | None
) -> None:
    loader, store = observability_loader(tmp_path)
    team = KeyReference(name='LOGFIRE_TOKEN_TEAM')
    supported = features.SUPPORTED_FEATURES
    store.save_plugin(
        PluginSettings(
            id='observability', factory='pydantic_clai2.builtin_plugins.logfire', settings={'send_to_logfire': False}
        )
    )
    try:
        await loader.load_all()
        # This build's project setup saves the token with the account that signed in, then reloads.
        host = _observability_host(loader)
        account = LogfireAccount(email='mike@example.com', token=team)
        host.save_settings(host.settings(LogfireSettings).model_copy(update={'token': team, 'account': account}))
        await loader.reload('observability')
        # An older build, which ignores `account`, sets up another project or resets the project row.
        monkeypatch.setattr(features, 'SUPPORTED_FEATURES', frozenset[str]())
        await loader.reload('observability')
        host = _observability_host(loader)
        assert host.settings(LogfireSettings).account is None
        host.save_settings(host.settings(LogfireSettings).model_copy(update={'token': older_token}))
        [saved] = store.plugins()
        assert saved.settings['account'] == account.model_dump(mode='json')  # Written back, as unknown settings are.
        monkeypatch.setattr(features, 'SUPPORTED_FEATURES', supported)
        await loader.reload('observability')
    finally:
        await loader.close('exit')
    tags = [(span.attributes or {})['logfire.tags'] for span in recorder.spans() if span.name == 'Pax session']
    assert tags == [(), ('mike@example.com',), (), ()]


@pytest.mark.parametrize(('version', 'has_model_settings'), [(0, False), (1, False), (1, True)])
def test_upgrade_legacy_database_preserves_data(tmp_path: Path, version: int, has_model_settings: bool) -> None:
    path = tmp_path / 'config.db'
    with closing(sqlite3.connect(path)) as connection, connection:
        connection.execute(f'PRAGMA user_version = {version}')
        connection.execute('CREATE TABLE settings (key TEXT PRIMARY KEY, value_json TEXT NOT NULL)')
        connection.execute('CREATE TABLE plugins (id TEXT PRIMARY KEY, declaration TEXT NOT NULL)')
        connection.executemany(
            'INSERT INTO settings VALUES (?, ?)', [('model', '"test"'), ('display.thinking', 'false')]
        )
        connection.execute(
            'INSERT INTO plugins VALUES (?, ?)',
            ('notify', '{"id":"notify","factory":"notify","enabled":false,"settings":{"sound":false}}'),
        )
        if has_model_settings:
            connection.execute('CREATE TABLE model_settings (model TEXT PRIMARY KEY, settings_json TEXT NOT NULL)')
            connection.execute('INSERT INTO model_settings VALUES (?, ?)', ('test', '{"max_tokens":64}'))

    store = SettingsStore(path)
    assert store.load() == Settings(model='test', thinking=False)
    # Databases from before speculative execution keep it off, and default code mode backend to monty.
    assert store.load().speculative_code_mode is False
    assert store.load().code_mode_backend == 'monty'
    # Databases from before `/spinner` keep the braille they always showed.
    assert store.load().spinner == 'working'
    # Databases from before `/update` follow stable releases.
    assert store.load().update_channel == 'stable'
    # Databases from before grouped tool calls keep one line per call.
    assert store.load().tool_calls == 'detailed'
    # Databases from before compact transcript mode keep the full transcript layout.
    assert store.load().transcript == 'full'
    # Databases without a saved `run.permissions` now default to `auto`.
    assert store.load().permissions == 'auto'
    # Older databases show the model in delegated-task rows unless the user turns it off.
    assert store.load().task_models is True
    # Databases from before `/system-prompt` add no instructions of the user's own.
    assert store.load().instructions == ''
    assert store.load().repo_context_walk_up_roots == ['~']
    assert store.load().repo_context_autoload_symlink_roots == []
    assert store.load().repo_context_global_file_paths == list(DEFAULT_GLOBAL_INSTRUCTION_FILES)
    # Databases from before `workspace.untrusted_paths` lower only the defaults and submodules.
    assert store.load().workspace_untrusted_paths == []
    assert store.overrides() == {'model': 'test', 'display.thinking': False}
    assert store.plugins() == [PluginSettings(id='notify', factory='notify', enabled=False, settings={'sound': False})]
    assert store.models() == []
    assert store.model_settings('test') == ({'max_tokens': 64} if has_model_settings else {})
    store.add_model(name='test')
    store.save_model_settings('test', {'max_tokens': 100})
    with closing(sqlite3.connect(path)) as connection:
        snapshot = list(connection.iterdump())
        assert connection.execute('PRAGMA user_version').fetchone() == (1,)

    reopened = SettingsStore(path)
    assert reopened.load() == store.load()
    assert reopened.plugins() == store.plugins()
    assert reopened.models() == ['test']
    assert reopened.model_settings('test') == {'max_tokens': 100}
    with closing(sqlite3.connect(path)) as connection:
        assert list(connection.iterdump()) == snapshot
        assert connection.execute('PRAGMA user_version').fetchone() == (1,)


def logfire_declaration(service_name: str, *, factory: str = 'pydantic_clai2.builtin_plugins.logfire') -> str:
    settings = {'service_name': service_name, 'include_content': True}
    return json.dumps({'id': 'logfire', 'factory': factory, 'enabled': True, 'settings': settings})


def stored_declarations(path: Path) -> dict[str, JsonValue]:
    with closing(sqlite3.connect(path)) as connection:
        rows = connection.execute('SELECT id, declaration FROM plugins').fetchall()
    return {plugin_id: json.loads(declaration)['settings'] for plugin_id, declaration in rows}


def applied_migrations(path: Path) -> list[str]:
    with closing(sqlite3.connect(path)) as connection:
        return [name for (name,) in connection.execute('SELECT name FROM applied_migrations')]


@pytest.mark.parametrize(('saved', 'expected'), [('pydantic-clai2', 'pydantic-ai-pax'), ('my-service', 'my-service')])
def test_the_old_logfire_service_name_default_is_migrated_once(tmp_path: Path, saved: str, expected: str) -> None:
    """The settings menu saves every option, so `pydantic-clai2` was saved by anyone who changed any of them."""
    path = tmp_path / 'config.db'
    with closing(sqlite3.connect(path)) as connection, connection:
        connection.execute('PRAGMA user_version = 1')
        connection.execute('CREATE TABLE plugins (id TEXT PRIMARY KEY, declaration TEXT NOT NULL)')
        connection.executemany(
            'INSERT INTO plugins VALUES (?, ?)',
            [
                ('logfire', logfire_declaration(saved)),
                (
                    'tracing',
                    logfire_declaration('pydantic-clai2', factory='my_plugins.tracing').replace(
                        'logfire', 'tracing', 1
                    ),
                ),
            ],
        )

    store = SettingsStore(path)
    [observability, tracing] = store.plugins()
    assert observability.id == 'observability'
    assert observability.settings == {'service_name': expected, 'include_content': True}
    assert tracing.settings['service_name'] == 'pydantic-clai2', 'only the Logfire plugin is migrated'
    assert applied_migrations(path) == ['logfire-service-name']

    # An older Pax saves the old default again; the migration has run, so it stays.
    with closing(sqlite3.connect(path)) as connection, connection:
        connection.execute('UPDATE plugins SET declaration = ? WHERE id = ?', (logfire_declaration(saved), 'logfire'))
    SettingsStore(path)
    assert stored_declarations(path)['logfire'] == {'service_name': saved, 'include_content': True}
    assert applied_migrations(path) == ['logfire-service-name']


def test_a_failed_logfire_service_name_migration_changes_nothing_and_runs_again(tmp_path: Path) -> None:
    """The rewrite and its `applied_migrations` row commit together, so a failure leaves no half-migrated store."""
    path = tmp_path / 'config.db'
    with closing(sqlite3.connect(path)) as connection, connection:
        connection.execute('PRAGMA user_version = 1')
        connection.execute('CREATE TABLE plugins (id TEXT PRIMARY KEY, declaration TEXT NOT NULL)')
        connection.execute('INSERT INTO plugins VALUES (?, ?)', ('logfire', logfire_declaration('pydantic-clai2')))
        connection.execute("CREATE TRIGGER refuse_update BEFORE UPDATE ON plugins BEGIN SELECT RAISE(FAIL, 'no'); END")

    with pytest.raises(sqlite3.IntegrityError):
        SettingsStore(path)
    assert stored_declarations(path)['logfire'] == {'service_name': 'pydantic-clai2', 'include_content': True}
    assert applied_migrations(path) == []

    with closing(sqlite3.connect(path)) as connection, connection:
        connection.execute('DROP TRIGGER refuse_update')
    SettingsStore(path)
    assert stored_declarations(path)['logfire'] == {'service_name': 'pydantic-ai-pax', 'include_content': True}
    assert applied_migrations(path) == ['logfire-service-name']


def test_a_store_without_logfire_settings_records_the_migration(tmp_path: Path) -> None:
    path = tmp_path / 'config.db'
    SettingsStore(path)
    assert applied_migrations(path) == ['logfire-service-name']
    assert stored_declarations(path) == {}


def test_reopening_a_current_store_takes_no_write_lock(tmp_path: Path) -> None:
    """An already-current database opens read-only: no schema or migration transaction runs."""
    path = tmp_path / 'config.db'
    SettingsStore(path).add_model(name='test')
    with closing(sqlite3.connect(path)) as holder:
        holder.execute('BEGIN IMMEDIATE')
        try:
            # A write transaction here would wait out the 5s busy timeout on the held lock.
            assert SettingsStore(path).models() == ['test']
        finally:
            holder.rollback()


def test_a_current_store_missing_a_table_gets_it_back(tmp_path: Path) -> None:
    """A version-1 database missing a table is behind current, so the schema transaction recreates it."""
    path = tmp_path / 'config.db'
    SettingsStore(path)
    with closing(sqlite3.connect(path)) as connection, connection:
        connection.execute('DROP TABLE models')
    store = SettingsStore(path)
    assert store.models() == []
    with closing(sqlite3.connect(path)) as connection:
        assert connection.execute('PRAGMA user_version').fetchone() == (1,)
        assert applied_migrations(path) == ['logfire-service-name']


def test_a_current_store_missing_the_migration_row_reruns_it(tmp_path: Path) -> None:
    """A current-schema database without the migration row gets the migration rerun."""
    path = tmp_path / 'config.db'
    SettingsStore(path)
    with closing(sqlite3.connect(path)) as connection, connection:
        connection.execute('INSERT INTO plugins VALUES (?, ?)', ('logfire', logfire_declaration('pydantic-clai2')))
        connection.execute('DELETE FROM applied_migrations')
    SettingsStore(path)
    assert stored_declarations(path)['logfire'] == {'service_name': 'pydantic-ai-pax', 'include_content': True}
    assert applied_migrations(path) == ['logfire-service-name']


def test_full_screen_preference_defaults_off_and_survives_reopen(tmp_path: Path) -> None:
    path = tmp_path / 'config.db'
    with closing(sqlite3.connect(path)) as connection, connection:
        # A database from a build without the setting.
        connection.execute('CREATE TABLE settings (key TEXT PRIMARY KEY, value_json TEXT NOT NULL)')
        connection.execute('INSERT INTO settings VALUES (?, ?)', ('display.thinking', 'false'))
    store = SettingsStore(path)
    assert store.load().full_screen is False
    store.set('display.full_screen', True)
    reopened = SettingsStore(path)
    assert reopened.load().full_screen is True
    assert reopened.overrides() == {'display.thinking': False, 'display.full_screen': True}
    reopened.reset('display.full_screen')
    assert SettingsStore(path).overrides() == {'display.thinking': False}


def test_diff_blocks_defaults_off_and_survives_reopen(tmp_path: Path) -> None:
    path = tmp_path / 'config.db'
    with closing(sqlite3.connect(path)) as connection, connection:
        # A database from a build without the setting.
        connection.execute('CREATE TABLE settings (key TEXT PRIMARY KEY, value_json TEXT NOT NULL)')
        connection.execute('INSERT INTO settings VALUES (?, ?)', ('display.thinking', 'false'))
    store = SettingsStore(path)
    assert store.load().diff_blocks is False
    assert store.overrides() == {'display.thinking': False}
    store.set('display.diff_blocks', True)
    reopened = SettingsStore(path)
    assert reopened.load().diff_blocks is True
    assert reopened.overrides() == {'display.thinking': False, 'display.diff_blocks': True}
    reopened.reset('display.diff_blocks')
    reset = SettingsStore(path)
    assert reset.load().diff_blocks is False
    assert reset.overrides() == {'display.thinking': False}


def test_task_model_display_preference_survives_reopen(tmp_path: Path) -> None:
    path = tmp_path / 'config.db'
    store = SettingsStore(path)
    assert store.load().task_models is True
    store.set('display.task_models', False)
    reopened = SettingsStore(path)
    assert reopened.load().task_models is False
    assert reopened.overrides() == {'display.task_models': False}
    reopened.reset('display.task_models')
    assert SettingsStore(path).load().task_models is True


@pytest.mark.parametrize('layout', [[], ['activity', 'assistant_age', 'model']])
def test_footer_layout_survives_a_build_without_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, layout: list[str]
) -> None:
    path = tmp_path / 'config.db'
    with closing(sqlite3.connect(path)) as connection, connection:
        connection.execute('PRAGMA user_version = 1')
        connection.execute('CREATE TABLE settings (key TEXT PRIMARY KEY, value_json TEXT NOT NULL)')
        connection.execute('INSERT INTO settings VALUES (?, ?)', ('model', '"test"'))
    store = SettingsStore(path)
    defaults: list[str] = [
        'model',
        'workspace',
        'permissions',
        'context',
        'output',
        'cost',
        'activity',
        'plugins',
        'updates',
        'live',
        'queued',
    ]
    assert store.load().footer_fields == defaults
    assert store.overrides() == {'model': 'test'}
    config_command(store, ['set', 'display.footer_fields', json.dumps(layout)])
    assert SettingsStore(path).load().footer_fields == layout

    older = {key: name for key, name in SETTING_FIELDS.items() if key != 'display.footer_fields'}
    with monkeypatch.context() as build:
        build.setattr('pydantic_ai_pax.config.SETTING_FIELDS', older)
        build.setattr('pydantic_ai_pax.config.settings_store.SETTING_FIELDS', older)
        store = SettingsStore(path)
        assert store.load().footer_fields == defaults
        assert store.overrides() == {'model': 'test'}
        config_command(store, ['set', 'display.thinking', 'false'])
        assert not SettingsStore(path).load().thinking
        config_command(store, ['reset', 'display.thinking'])
    reopened = SettingsStore(path)
    assert reopened.load().footer_fields == layout
    assert reopened.overrides() == {'model': 'test', 'display.footer_fields': layout}
    reopened.reset('display.footer_fields')
    assert SettingsStore(path).load().footer_fields == defaults
    assert SettingsStore(path).overrides() == {'model': 'test'}


@pytest.mark.parametrize('fields', [['model', 'future-field', 'activity'], ['future-field']])
def test_future_layout_fields_are_read_without_rewriting_saved_or_project_values(
    tmp_path: Path, fields: list[str]
) -> None:
    store = SettingsStore(tmp_path / 'settings.db')
    raw = json.dumps(fields)
    with closing(sqlite3.connect(store.path)) as connection, connection:
        connection.execute('INSERT INTO settings VALUES (?, ?)', (FOOTER_SETTING, raw))
    expected = [name for name in fields if name != 'future-field']
    assert store.load().footer_fields == expected
    context = CommandContext(settings=store.load(), store=store, apply_setting=lambda key, settings: None)
    context.set_setting(['display.thinking', 'false'])
    context.reset_setting('display.thinking')
    assert SettingsStore(store.path).load().footer_fields == expected
    assert store.overrides()[FOOTER_SETTING] == fields
    with closing(sqlite3.connect(store.path)) as connection:
        assert (
            connection.execute('SELECT value_json FROM settings WHERE key = ?', (FOOTER_SETTING,)).fetchone()[0] == raw
        )
    project_file = tmp_path / '.clai' / 'settings.json'
    project_file.parent.mkdir()
    contents = json.dumps({'footer_fields': fields, 'thinking': False, 'future_setting': {'keep': True}})
    project_file.write_text(contents)
    project = load_project_settings(tmp_path, store=store)
    assert project.overrides[FOOTER_SETTING] == fields
    settings_for = _settings_for(store, model=None, request_limit=None)
    assert settings_for(project).footer_fields == expected
    context.use_project(project, settings_for(project))
    context.set_setting(['display.spinner', 'working'])
    assert load_project_settings(tmp_path, store=store).overrides[FOOTER_SETTING] == fields
    assert project_file.read_text() == contents
    assert store.overrides()[FOOTER_SETTING] == fields
    for write in (
        lambda: store.set(FOOTER_SETTING, list(fields)),
        lambda: context.set_setting([FOOTER_SETTING, raw]),
        lambda: config_command(store, ['set', FOOTER_SETTING, raw]),
    ):
        with pytest.raises(ValidationError):
            write()
    context.set_setting([FOOTER_SETTING, '["activity"]'])
    assert store.load().footer_fields == ['activity']
    config_command(store, ['reset', FOOTER_SETTING])
    assert store.load().footer_fields == list(DEFAULT_FOOTER_FIELDS)
    assert project_file.read_text() == contents


@pytest.mark.parametrize('fields', ['model', [1], ['model', 'model']])
def test_saved_layout_tolerance_keeps_invalid_values_strict(tmp_path: Path, fields: object) -> None:
    store = SettingsStore(tmp_path / 'config.db')
    raw = json.dumps(fields)
    with closing(sqlite3.connect(store.path)) as connection, connection:
        connection.execute('INSERT INTO settings VALUES (?, ?)', (FOOTER_SETTING, raw))
    with pytest.raises(ValidationError):
        store.load()
    project_file = tmp_path / '.clai' / 'settings.json'
    project_file.parent.mkdir()
    project_file.write_text(json.dumps({'footer_fields': fields}))
    with pytest.raises(ValueError):
        load_project_settings(tmp_path)
    store.reset(FOOTER_SETTING)
    with closing(sqlite3.connect(store.path)) as connection, connection:
        connection.execute('INSERT INTO settings VALUES (?, ?)', ('display.thinking', '"invalid"'))
    with pytest.raises(ValidationError):
        store.load()


def test_session_naming_keeps_saved_choices(tmp_path: Path) -> None:
    """A user who turned naming on while it was opt-in keeps it on."""
    path = tmp_path / 'config.db'
    SettingsStore(path)  # creates the settings table an older build wrote the row into
    with closing(sqlite3.connect(path)) as connection, connection:
        connection.execute("INSERT INTO settings VALUES ('sessions.naming', 'true')")
    loaded = SettingsStore(path).load()
    # Explicit, not the default: naming then covers every session, as it did while it was opt-in.
    assert loaded.session_namer is True and 'session_namer' in loaded.model_fields_set
    assert 'session_namer' not in SettingsStore(tmp_path / 'fresh.db').load().model_fields_set


def test_decision_model_is_unset_in_older_databases_and_survives_other_edits(tmp_path: Path) -> None:
    path = tmp_path / 'config.db'
    SettingsStore(path)
    with closing(sqlite3.connect(path)) as connection, connection:
        connection.execute("INSERT INTO settings VALUES ('sessions.naming', 'false')")
    store = SettingsStore(path)
    loaded = store.load()
    assert loaded.decision_model is None and 'decision_model' not in loaded.model_fields_set
    assert loaded.session_namer is False
    store.set('run.decision_model', 'system-one:nimble')
    store.reset('sessions.naming')
    assert SettingsStore(path).load().decision_model == 'system-one:nimble'


def test_session_naming_is_on_by_default_unless_turned_off(tmp_path: Path) -> None:
    """Naming is on again by default (#13748 had made it opt-in); a saved `false` still turns it off."""
    assert Settings().session_namer is True
    path = tmp_path / 'config.db'
    store = SettingsStore(path)
    assert store.load().session_namer is True
    with closing(sqlite3.connect(path)) as connection, connection:
        connection.execute("INSERT INTO settings VALUES ('sessions.naming', 'false')")
    assert SettingsStore(path).load().session_namer is False
    store.reset('sessions.naming')
    assert SettingsStore(path).load().session_namer is True


def test_session_import_is_on_for_databases_from_before_the_setting(tmp_path: Path) -> None:
    """Older databases have no `sessions.import_external` row, so `/resume` keeps listing imports; `false` turns it off."""
    path = tmp_path / 'config.db'
    store = SettingsStore(path)
    store.set('sessions.naming', False)
    assert store.load().session_import_external is True
    with closing(sqlite3.connect(path)) as connection, connection:
        connection.execute("INSERT INTO settings VALUES ('sessions.import_external', 'false')")
    loaded = SettingsStore(path).load()
    assert loaded.session_import_external is False and loaded.session_namer is False


def test_sessions_accept_messages_is_on_for_databases_from_before_the_setting(tmp_path: Path) -> None:
    """Older databases have no `sessions.accept_messages` row, so live sessions take messages; a saved `false` holds.

    Not a VCR test: settings persistence and validation make no model request.
    """
    path = tmp_path / 'config.db'
    store = SettingsStore(path)
    store.set('sessions.naming', False)
    assert store.load().session_accept_messages is True
    store.set('sessions.accept_messages', False)
    store.set('sessions.import_external', False)
    loaded = SettingsStore(path).load()
    assert loaded.session_accept_messages is False and loaded.session_namer is False


def test_interrupt_note_is_pax_own_for_databases_from_before_the_setting(tmp_path: Path) -> None:
    """Older databases have no `run.interrupt_note` row, so Pax's own note is used; a saved wording holds.

    Not a VCR test: settings persistence and validation make no model request.
    """
    path = tmp_path / 'config.db'
    store = SettingsStore(path)
    store.set('sessions.naming', False)
    assert store.load().interrupt_note == ''
    store.set('run.interrupt_note', 'Stopped on purpose.')
    loaded = SettingsStore(path).load()
    assert loaded.interrupt_note == 'Stopped on purpose.' and loaded.session_namer is False


def test_transcript_display_defaults_to_full_and_persists_compact(tmp_path: Path) -> None:
    """Older databases have no `display.transcript` row and stay `full`; saving `compact` preserves `display.tool_calls`."""
    path = tmp_path / 'config.db'
    store = SettingsStore(path)
    store.set('display.tool_calls', 'grouped')
    assert store.load().transcript == 'full'
    assert store.load().tool_calls == 'grouped'
    store.set('display.transcript', 'compact')
    reopened = SettingsStore(path).load()
    assert reopened.transcript == 'compact'
    assert reopened.tool_calls == 'grouped'
    store.reset('display.transcript')
    assert SettingsStore(path).load().transcript == 'full'


@pytest.mark.parametrize('value_json', ['false', 'true'])
async def test_historical_tool_output_preference_is_preserved(tmp_path: Path, value_json: str) -> None:
    path = tmp_path / 'config.db'
    store = SettingsStore(path)
    with closing(sqlite3.connect(path)) as connection, connection:
        connection.execute('INSERT INTO settings VALUES (?, ?)', ('display.tool_output', value_json))

    # File diffs no longer depend on this setting; its saved shell/grep preference stays intact.
    assert store.load().tool_output is (value_json == 'true')
    reopened = SettingsStore(path)
    assert reopened.overrides() == {'display.tool_output': value_json == 'true'}
    output = io.StringIO()
    renderer = StreamRenderer(
        Console(file=output), stop_loading=lambda: None, show_tool_output=reopened.load().tool_output
    )
    for event in (
        FileChangeRequestedEvent(
            path='file.txt', root_dir='/tmp', operation='write', diff='visible diff', truncated=False
        ),
        FileWrittenEvent(path='file.txt', root_dir='/tmp', content_hash='hash'),
        CommandStartedEvent(command='echo preview', pid=1),
        CommandOutputEvent(text='shell preview\n'),
        CommandFinishedEvent(pid=1, output_path='/tmp/output', status_path='/tmp/status', exit_code=0, truncated=False),
        FunctionToolCallEvent(part=ToolCallPart('grep', {'pattern': 'preview'}, tool_call_id='grep')),
        FunctionToolResultEvent(part=ToolReturnPart('grep', 'grep preview\n', tool_call_id='grep')),
    ):
        await renderer.on_stream_event(event)
    await renderer.finish()
    assert 'visible diff' in output.getvalue()
    assert ('shell preview' in output.getvalue()) == (value_json == 'true')
    assert ('grep preview' in output.getvalue()) == (value_json == 'true')
    with closing(sqlite3.connect(path)) as connection:
        assert connection.execute(
            'SELECT value_json FROM settings WHERE key = ?', ('display.tool_output',)
        ).fetchone() == (value_json,)
        assert connection.execute('PRAGMA user_version').fetchone() == (1,)


@pytest.mark.parametrize(
    ('key', 'value_json'),
    [
        ('future.setting', '{"enabled":true}'),
        ('future.setting', 'unrecognized encoding'),
        # Saved by a `main` build before `repo_context.walk_up_roots` replaced it; never released.
        ('repo_context.walk_up_root', '"/offline mount/projects"'),
    ],
)
def test_unknown_saved_settings_survive_edits(tmp_path: Path, key: str, value_json: str) -> None:
    path = tmp_path / 'config.db'
    store = SettingsStore(path)
    store.set('model', 'test')
    with closing(sqlite3.connect(path)) as connection, connection:
        connection.execute('INSERT INTO settings VALUES (?, ?)', (key, value_json))

    store = SettingsStore(path)
    assert store.load() == Settings(model='test')
    assert store.overrides() == {'model': 'test'}
    assert Settings.model_validate_json(config_command(store, ['show'])) == Settings(model='test')
    config_command(store, ['set', 'display.thinking', 'false'])
    assert not SettingsStore(path).load().thinking
    config_command(store, ['reset', 'display.thinking'])
    assert SettingsStore(path).load() == Settings(model='test')
    snapshot = path.read_bytes()
    with pytest.raises(ValueError, match='Unknown settings:'):
        store.set(key, 'replacement')
    with pytest.raises(ValueError, match='Unknown setting:'):
        store.reset(key)
    with pytest.raises(ValidationError):
        store.set('model', '')
    with pytest.raises(ValidationError):
        store.set('run.request_limit', -1)
    assert path.read_bytes() == snapshot
    with closing(sqlite3.connect(path)) as connection:
        assert dict(connection.execute('SELECT key, value_json FROM settings')) == {
            'model': '"test"',
            key: value_json,
        }


@pytest.mark.parametrize(
    ('key', 'value_json'),
    [
        ('run.request_limit', '-1'),
        ('run.request_limit', '"10"'),
        ('run.request_limit', 'invalid json'),
        ('display.theme', '"light"'),
        ('display.spinner', '""'),
        ('display.spinner', '3'),
        ('run.code_mode_backend', '"invalid"'),
        ('run.speculative_code_mode', '"yes"'),
        ('run.instructions', '42'),
        ('run.permissions', '"sometimes"'),
        ('accounts.pool', '"off"'),
        ('repo_context.walk_up_roots', '["relative"]'),
        ('repo_context.autoload_symlink_roots', '["~other-user/shared"]'),
        ('workspace.untrusted_paths', '[""]'),
        ('workspace.untrusted_paths', '["bad\\u0000path"]'),
    ],
)
def test_invalid_known_settings_fail_without_data_loss(tmp_path: Path, key: str, value_json: str) -> None:
    store = SettingsStore(tmp_path / 'config.db')
    store.set('model', 'test')
    with closing(sqlite3.connect(store.path)) as connection, connection:
        connection.execute('INSERT INTO settings VALUES (?, ?)', (key, value_json))
    snapshot = store.path.read_bytes()
    with pytest.raises(ValidationError):
        store.load()
    assert store.path.read_bytes() == snapshot


def test_saved_instructions_survive_a_build_without_them(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    path = tmp_path / 'config.db'
    SettingsStore(path).set('run.instructions', 'Line one\nLine two')
    older = {key: name for key, name in SETTING_FIELDS.items() if key != 'run.instructions'}
    with monkeypatch.context() as build:
        build.setattr('pydantic_ai_pax.config.SETTING_FIELDS', older)
        build.setattr('pydantic_ai_pax.config.settings_store.SETTING_FIELDS', older)
        store = SettingsStore(path)
        assert store.load() == Settings()
        store.set('display.thinking', False)
        store.reset('display.thinking')
    assert SettingsStore(path).overrides() == {'run.instructions': 'Line one\nLine two'}


def test_database_from_before_account_pooling_keeps_its_settings(tmp_path: Path) -> None:
    path = tmp_path / 'config.db'
    SettingsStore(path)
    # Literal rows an earlier build wrote, with a saved profile model and no `accounts.pool`.
    with closing(sqlite3.connect(path)) as connection, connection:
        connection.executemany(
            'INSERT INTO settings VALUES (?, ?)',
            [('model', '"claude-code@work:opus"'), ('display.thinking', 'false'), ('future.setting', '1')],
        )
    store = SettingsStore(path)
    settings = store.load()
    # Pooling is opt-in, so an existing database without `accounts.pool` keeps running plain models on one account.
    assert settings.pool_accounts is False
    assert settings.worktree_remove_commands == {}
    assert settings.model == 'claude-code@work:opus' and settings.thinking is False
    config_command(store, ['set', 'accounts.pool', 'true'])
    assert SettingsStore(path).load().pool_accounts is True
    config_command(store, ['reset', 'accounts.pool'])
    assert SettingsStore(path).load() == settings
    with closing(sqlite3.connect(path)) as connection:
        assert dict(connection.execute('SELECT key, value_json FROM settings')) == {
            'model': '"claude-code@work:opus"',
            'display.thinking': 'false',
            'future.setting': '1',
        }


def test_database_from_before_account_and_chain_settings_keeps_its_data(tmp_path: Path) -> None:
    path = tmp_path / 'config.db'
    store = SettingsStore(path)
    store.save_chain(name='team', models=['openai:gpt-5', 'anthropic:claude-sonnet-4-5'])
    store.save_model_settings('chain:team', {'max_tokens': 10})
    store.add_account(StoredAccount(provider='openai', profile='work', label='Work'))
    before = store.load()
    assert before.accounts == [] and before.chains == {}
    context = CommandContext(settings=before, store=store, apply_setting=lambda key, settings: None)
    for key, value, bad in [
        ('accounts.list', '[{"account": "openai@work", "label": "Team"}]', '[{"account": "openai@*"}]'),
        ('models.chains', '{"team": ["openai:gpt-5", "openai@work:gpt-5"]}', '{"team": ["openai:gpt-5"]}'),
    ]:
        context.set_setting([key, value])
        with pytest.raises(ValueError):
            context.set_setting([key, bad])
        assert SettingsStore(path).overrides()[key] == json.loads(value)
    # A configured chain shadows the saved one of the same name; the saved one, and its settings, stay.
    assert context.chains()['team'] == ['openai:gpt-5', 'openai@work:gpt-5']
    assert context.models().count('chain:team') == 1
    for key in ('accounts.list', 'models.chains'):
        context.reset_setting(key)
    reopened = SettingsStore(path)
    assert reopened.load() == before and context.chains() == reopened.chains()
    assert reopened.chains() == {'team': ['openai:gpt-5', 'anthropic:claude-sonnet-4-5']}
    assert reopened.model_settings('chain:team') == {'max_tokens': 10}
    assert [(row.profile, row.label) for row in reopened.accounts()] == [('work', 'Work')]


def test_update_channel_main_keeps_its_former_name_on_disk(tmp_path: Path) -> None:
    """`main` was called `bleeding`: older builds' rows read as `main`, and `main` is saved as `bleeding` for them."""
    path = tmp_path / 'config.db'
    store = SettingsStore(path)
    # Literal rows an earlier build wrote.
    with closing(sqlite3.connect(path)) as connection, connection:
        connection.executemany(
            'INSERT INTO settings VALUES (?, ?)',
            [('updates.channel', '"bleeding"'), ('display.thinking', 'false'), ('future.setting', '1')],
        )
    settings = SettingsStore(path).load()
    assert (settings.update_channel, settings.thinking) == ('main', False)
    assert config_command(store, ['get', 'updates.channel']) == '"main"'
    config_command(store, ['set', 'updates.channel', 'stable'])
    assert SettingsStore(path).load().update_channel == 'stable'
    config_command(store, ['set', 'updates.channel', 'main'])
    assert SettingsStore(path).load() == settings
    snapshot = path.read_bytes()
    with pytest.raises(ValidationError):
        store.set('updates.channel', 'nightly')
    assert path.read_bytes() == snapshot
    with closing(sqlite3.connect(path)) as connection:
        assert dict(connection.execute('SELECT key, value_json FROM settings')) == {
            'updates.channel': '"bleeding"',
            'display.thinking': 'false',
            'future.setting': '1',
        }


def test_plugin_factories_keep_the_former_package_name_on_disk(tmp_path: Path) -> None:
    """`pydantic_ai_pax` was `pydantic_clai2`: saved factories keep that name, which older builds still import."""
    path = tmp_path / 'config.db'
    store = SettingsStore(path)
    web = next(plugin for plugin in DEFAULT_PLUGINS if plugin.id == 'web')
    store.save_plugin(web.model_copy(update={'enabled': True}))
    store.save_plugin(PluginSettings(id='mine', factory='my_plugins.search'))
    with closing(sqlite3.connect(path)) as connection:
        stored = {row[0]: json.loads(row[1])['factory'] for row in connection.execute('SELECT * FROM plugins')}
    assert stored == {'web': 'pydantic_clai2.builtin_plugins.web', 'mine': 'my_plugins.search'}
    assert {plugin.id: plugin.factory for plugin in SettingsStore(path).plugins()} == {
        'web': web.factory,
        'mine': 'my_plugins.search',
    }
    assert web.factory == 'pydantic_ai_pax.builtin_plugins.web'


def test_incompatible_schema_is_not_modified(tmp_path: Path) -> None:
    store = SettingsStore(tmp_path / 'config.db')
    store.set('model', 'test')
    with closing(sqlite3.connect(store.path)) as connection, connection:
        connection.execute('PRAGMA user_version = 2')
        connection.execute('CREATE TABLE future_data (value TEXT NOT NULL)')
        connection.execute('INSERT INTO future_data VALUES (?)', ('keep me',))
    snapshot = store.path.read_bytes()
    with pytest.raises(ValueError, match='Unsupported settings schema version: 2'):
        SettingsStore(store.path)
    assert store.path.read_bytes() == snapshot


def test_historical_model_preferences_survive_new_editor(tmp_path: Path) -> None:
    path = tmp_path / 'config.db'
    store = SettingsStore(path)
    # Literal persisted JSON, not generated from today's schema or defaults.
    with closing(sqlite3.connect(path)) as connection, connection:
        connection.execute(
            'INSERT INTO model_settings VALUES (?, ?)',
            (
                'openai:gpt-4o',
                '{"temperature":0.5,"custom_params":{"chat_template_kwargs.reasoning_level":30},'
                '"future_option":{"enabled":true}}',
            ),
        )
    original = store.model_settings('openai:gpt-4o')
    assert model_settings_from_json(original).to_model_settings() == {
        'temperature': 0.5,
        'extra_body': {'chat_template_kwargs': {'reasoning_level': 30}},
    }
    assert SettingsStore(path).model_settings('openai:gpt-4o') == original
    source = ModelSettingsSource(store, 'openai:gpt-4o')
    row = FieldMenu(source).row_for('temperature')
    assert row is not None
    assert source.apply(row, '0.8').startswith('Saved')
    assert SettingsStore(path).model_settings('openai:gpt-4o') == {**original, 'temperature': 0.8}
    source.reset(row)
    expected = dict(original)
    expected.pop('temperature')
    assert SettingsStore(path).model_settings('openai:gpt-4o') == expected


@pytest.mark.parametrize('tier', ['auto', 'default', 'flex', 'priority'])
def test_codex_speed_labels_preserve_existing_preferences(tmp_path: Path, tier: str) -> None:
    path = tmp_path / 'config.db'
    store = SettingsStore(path)
    name = 'openai-codex:gpt-6-astra'
    with closing(sqlite3.connect(path)) as connection, connection:
        connection.execute(
            'INSERT INTO model_settings VALUES (?, ?)',
            (name, '{"service_tier":"' + tier + '","openai_reasoning_effort":"high","future_option":42}'),
        )
    original = store.model_settings(name)
    source = ModelSettingsSource(SettingsStore(path), name)
    menu = FieldMenu(source)
    row = menu.row_for('service_tier')
    assert row is not None and source.current(row) == tier
    assert SettingsStore(path).model_settings(name) == original
    assert source.apply(row, 'priority').startswith('Saved')
    assert SettingsStore(path).model_settings(name) == {**original, 'service_tier': 'priority'}
    settings = model_settings_from_json(SettingsStore(path).model_settings(name), model=name).to_model_settings()
    assert settings is not None and settings.get('service_tier') == 'priority'
    assert settings.get('openai_reasoning_effort') == 'high'
    snapshot = path.read_bytes()
    assert not source.apply(row, 'fast').startswith('Saved')
    assert path.read_bytes() == snapshot
    source.reset(row)
    assert SettingsStore(path).model_settings(name) == {'openai_reasoning_effort': 'high', 'future_option': 42}
    assert source.current(row) == 'default'


@pytest.mark.parametrize(
    ('stored', 'speed', 'tier'),
    [
        pytest.param('{"service_tier":"default"}', 'standard', 'default', id='fast-off'),
        pytest.param('{"service_tier":"priority"}', 'fast', 'priority', id='fast-on'),
        pytest.param('{"service_tier":"flex"}', '(not set)', 'flex', id='other-tier'),
        pytest.param('{"max_tokens":64}', 'ultrafast', 'ultrafast', id='unrelated'),
    ],
)
def test_codex_speed_default_keeps_saved_tiers(tmp_path: Path, stored: str, speed: str, tier: str) -> None:
    """A tier an older Pax's `/fast` saved picks the speed instead of the ultrafast default; other rows gain it."""
    path = tmp_path / 'config.db'
    SettingsStore(path)
    name = 'openai-codex:gpt-6-astra'
    with closing(sqlite3.connect(path)) as connection, connection:
        connection.execute('INSERT INTO model_settings VALUES (?, ?)', (name, stored))
    settings = model_settings_from_json(SettingsStore(path).model_settings(name), model=name).to_model_settings() or {}
    assert (settings.get('openai_service_tier') or settings.get('service_tier')) == tier
    source = ModelSettingsSource(SettingsStore(path), name)
    row = FieldMenu(source).row_for('codex_speed')
    assert row is not None and source.current(row) == speed
    assert SettingsStore(path).model_settings(name) == json.loads(stored)


@pytest.mark.parametrize(
    ('stored', 'speed', 'tier'),
    [
        pytest.param(
            '{"codex_speed":"ultrafast","service_tier":"default"}', 'standard', 'default', id='off-after-ultrafast'
        ),
        pytest.param('{"codex_speed":"fast","service_tier":"default"}', 'standard', 'default', id='off-after-fast'),
        pytest.param(
            '{"codex_speed":"standard","service_tier":"priority"}', 'fast', 'priority', id='on-after-standard'
        ),
        pytest.param('{"codex_speed":"ultrafast","service_tier":"priority"}', 'ultrafast', 'ultrafast', id='unchanged'),
    ],
)
async def test_older_builds_fast_outranks_a_stale_speed(tmp_path: Path, stored: str, speed: str, tier: str) -> None:
    """An older build's `/fast` rewrites only `service_tier`; that later choice wins over the `codex_speed` beside it."""
    path = tmp_path / 'config.db'
    SettingsStore(path)
    name = 'openai-codex:gpt-6-astra'
    with closing(sqlite3.connect(path)) as connection, connection:
        connection.execute('INSERT INTO model_settings VALUES (?, ?)', (name, stored))
    store = SettingsStore(path)
    settings = model_settings_from_json(store.model_settings(name), model=name).to_model_settings() or {}
    assert settings.get('openai_service_tier') == tier
    source = ModelSettingsSource(store, name)
    row = FieldMenu(source).row_for('codex_speed')
    assert row is not None and source.current(row) == speed
    assert store.model_settings(name) == json.loads(stored)


def test_codex_chain_keeps_its_saved_tier(tmp_path: Path) -> None:
    """A chain's tier, as an older Pax's `/fast` saved it, picks its Codex members' speed."""
    path = tmp_path / 'config.db'
    store = SettingsStore(path)
    members = ['openai-codex:gpt-6-astra', 'openai-codex@work:gpt-6-astra']
    store.save_chain(name='pool', models=members)
    with closing(sqlite3.connect(path)) as connection, connection:
        connection.execute('INSERT INTO model_settings VALUES (?, ?)', ('chain:pool', '{"service_tier":"priority"}'))
    context = CommandContext(
        settings=Settings(model='chain:pool'), store=store, apply_setting=lambda key, settings: None
    )
    defaults = context.model_defaults('chain:pool')
    assert [(defaults(member) or {}).get('openai_service_tier') for member in members] == ['priority', 'priority']


def test_codex_speed_survives_edits_to_other_settings(tmp_path: Path) -> None:
    path = tmp_path / 'config.db'
    store = SettingsStore(path)
    name = 'openai-codex:gpt-6-astra'
    original: dict[str, JsonValue] = {'codex_speed': 'fast', 'future_option': 42}
    store.save_model_settings(name, original)
    source = ModelSettingsSource(SettingsStore(path), name)
    row = FieldMenu(source).row_for('openai_reasoning_effort')
    assert row is not None and source.apply(row, 'high').startswith('Saved')
    assert SettingsStore(path).model_settings(name) == {**original, 'openai_reasoning_effort': 'high'}
    settings = model_settings_from_json(SettingsStore(path).model_settings(name), model=name).to_model_settings()
    assert settings is not None and settings.get('openai_service_tier') == 'priority'


def test_saved_coder_declarations_keep_delegation_off(tmp_path: Path) -> None:
    """A `coder` saved before `sub_agents` existed keeps its previous delegation opt-out."""
    store = SettingsStore(tmp_path / 'settings.db')
    with closing(sqlite3.connect(store.path)) as connection, connection:
        connection.executemany(
            'INSERT INTO plugins VALUES (?, ?)',
            [
                (
                    'coder',
                    '{"id": "coder", "factory": "pydantic_ai_harness.coder:Coder", "enabled": false, '
                    '"settings": {"unrestricted_filesystem": true, "repo_context": false}}',
                ),
                (
                    'mine',
                    '{"id": "mine", "factory": "pydantic_ai_harness.coder:Coder", "settings": {"sub_agents": true}}',
                ),
                ('other', '{"id": "other", "factory": "my_package.other"}'),
            ],
        )
    assert {plugin.id: plugin.settings for plugin in store.plugins()} == {
        'coder': {'unrestricted_filesystem': True, 'repo_context': False, 'sub_agents': False},
        'mine': {'sub_agents': True},
        'other': {},
    }


@pytest.mark.parametrize('domains', [[], ['']])
def test_saved_blank_browser_domains_fail_closed_and_are_kept(tmp_path: Path, domains: list[str]) -> None:
    """A `browser` saved with no domains, which allowed no host, fails to load with a fix instead of allowing every host.

    Not a VCR test: settings persistence and validation make no model request.
    """
    store = SettingsStore(tmp_path / 'settings.db')
    settings = {'allowed_domains': domains}
    declaration = {'id': 'browser', 'factory': 'pydantic_ai_pax.builtin_plugins.browser', 'settings': settings}
    with closing(sqlite3.connect(store.path)) as connection, connection:
        connection.execute('INSERT INTO plugins VALUES (?, ?)', ('browser', json.dumps(declaration)))
    [saved] = [plugin for plugin in store.plugins() if plugin.id == 'browser']
    assert saved.settings == settings
    with pytest.raises(ValidationError, match='Name at least one domain, or reset to allow every public host'):
        CDPBrowserSettings.model_validate(saved.settings)


def test_saved_cdp_browser_and_playwright_browser_follow_the_browser_name(tmp_path: Path) -> None:
    """Saved `cdp_browser` rows surface as `browser` (keeping `cdp_browser` on disk), and legacy Playwright rows migrate disabled.

    Not a VCR test: local settings persistence and factory migration make no model request.
    """
    cdp_path = tmp_path / 'cdp.db'
    legacy_cdp = (
        '{"id":"cdp_browser","factory":"pydantic_clai2.builtin_plugins.cdp_browser","enabled":true,'
        '"settings":{"headless":false,"chrome_path":"/opt/chrome","chrome_sandbox":false}}'
    )
    with closing(sqlite3.connect(cdp_path)) as connection, connection:
        connection.execute('PRAGMA user_version = 1')
        connection.execute('CREATE TABLE plugins (id TEXT PRIMARY KEY, declaration TEXT NOT NULL)')
        connection.execute('INSERT INTO plugins VALUES (?, ?)', ('cdp_browser', legacy_cdp))
    store = SettingsStore(cdp_path)
    [saved] = store.plugins()
    assert saved.id == 'browser' and saved.enabled is True
    assert saved.factory == 'pydantic_ai_pax.builtin_plugins.cdp_browser'
    assert CDPBrowserSettings.model_validate(saved.settings).chrome_path == '/opt/chrome'
    # Saving back keeps the stored id as `cdp_browser` so older builds keep sharing preferences.
    store.save_plugin(saved.model_copy(update={'enabled': False}))
    with closing(sqlite3.connect(store.path)) as connection:
        rows = connection.execute('SELECT id FROM plugins').fetchall()
    assert rows == [('cdp_browser',)]

    # A legacy Playwright `browser` row upgrades its factory to `cdp_browser` with `enabled=False` and migrates `chromium_sandbox`.
    pw_path = tmp_path / 'playwright.db'
    legacy_pw = (
        '{"id":"browser","factory":"pydantic_clai2.builtin_plugins.browser","enabled":true,'
        '"settings":{"headless":false,"chromium_sandbox":false,"allowed_domains":["example.com"]}}'
    )
    with closing(sqlite3.connect(pw_path)) as connection, connection:
        connection.execute('PRAGMA user_version = 1')
        connection.execute('CREATE TABLE plugins (id TEXT PRIMARY KEY, declaration TEXT NOT NULL)')
        connection.execute('INSERT INTO plugins VALUES (?, ?)', ('browser', legacy_pw))
    pw_store = SettingsStore(pw_path)
    [pw_saved] = pw_store.plugins()
    process = ProcessPlugins(store=pw_store, builtin=DEFAULT_PLUGINS)
    upgraded = process.upgrade(pw_saved)
    assert upgraded.id == 'browser' and upgraded.enabled is False
    assert upgraded.factory == 'pydantic_ai_pax.builtin_plugins.cdp_browser'
    assert upgraded.settings == {'headless': False, 'chrome_sandbox': False, 'allowed_domains': ['example.com']}
    validated = CDPBrowserSettings.model_validate(upgraded.settings)
    assert (validated.headless, validated.chrome_sandbox, validated.allowed_domains) == (False, False, ['example.com'])
    # Re-enabling persists the upgraded factory and renamed `chrome_sandbox` key under `cdp_browser` so older builds load it cleanly.
    pw_store.save_plugin(upgraded.model_copy(update={'enabled': True}))
    [re_enabled] = pw_store.plugins()
    assert process.upgrade(re_enabled).enabled is True
    assert re_enabled.settings == {'headless': False, 'chrome_sandbox': False, 'allowed_domains': ['example.com']}
    with closing(sqlite3.connect(pw_path)) as connection:
        [(stored_json,)] = connection.execute(
            'SELECT declaration FROM plugins WHERE id = ?', ('cdp_browser',)
        ).fetchall()
    stored_settings = json.loads(stored_json)['settings']
    assert stored_settings['chrome_sandbox'] is False
    assert 'chromium_sandbox' not in stored_settings
    # Upgrading a Playwright row without `chromium_sandbox` preserves its settings as is and disables it.
    plain_pw = PluginSettings(
        id='browser',
        factory='pydantic_ai_pax.builtin_plugins.browser',
        enabled=True,
        settings={'headless': True},
    )
    plain_upgraded = process.upgrade(plain_pw)
    assert plain_upgraded.enabled is False
    assert plain_upgraded.factory == 'pydantic_ai_pax.builtin_plugins.cdp_browser'
    assert plain_upgraded.settings == {'headless': True}
    # When both `chromium_sandbox` and `chrome_sandbox` are present, `chrome_sandbox` wins and `chromium_sandbox` is dropped.
    both_keys_pw = PluginSettings(
        id='browser',
        factory='pydantic_ai_pax.builtin_plugins.browser',
        enabled=True,
        settings={'chromium_sandbox': False, 'chrome_sandbox': True},
    )
    assert process.upgrade(both_keys_pw).settings == {'chrome_sandbox': True}


def test_cdp_browser_wins_over_retired_playwright_browser_but_not_custom_browser(tmp_path: Path) -> None:
    """When both `cdp_browser` and retired Playwright `browser` rows exist, `cdp_browser` wins; a custom `browser` stays.

    Not a VCR test: local SQLite conflict resolution makes no model request.
    """
    legacy_cdp = (
        '{"id":"cdp_browser","factory":"pydantic_clai2.builtin_plugins.cdp_browser","enabled":true,'
        '"settings":{"headless":false,"chrome_path":"/opt/chrome","chrome_sandbox":false}}'
    )
    legacy_pw = (
        '{"id":"browser","factory":"pydantic_clai2.builtin_plugins.browser","enabled":false,'
        '"settings":{"headless":true,"chromium_sandbox":true}}'
    )
    both_path = tmp_path / 'both.db'
    store = SettingsStore(both_path)
    # Even when an older build writes a retired Playwright `browser` row AFTER the store was initialized, `cdp_browser` wins.
    with closing(sqlite3.connect(both_path)) as connection, connection:
        connection.executemany(
            'INSERT INTO plugins VALUES (?, ?)',
            [('cdp_browser', legacy_cdp), ('browser', legacy_pw)],
        )
        connection.executemany(
            'INSERT INTO plugin_requirements VALUES (?, ?)',
            [('cdp_browser', '{"chrome_path":["cdp.v1"]}'), ('browser', '{"headless":["browser.v1"]}')],
        )

    [saved] = store.plugins()
    assert saved.id == 'browser' and saved.enabled is True
    assert saved.factory == 'pydantic_ai_pax.builtin_plugins.cdp_browser'
    assert saved.settings == {'headless': False, 'chrome_path': '/opt/chrome', 'chrome_sandbox': False}
    assert store.plugin_requirements('browser') == {'chrome_path': ['cdp.v1']}
    # Saving back preserves `cdp_browser`'s settings & requirements and clears the stale retired `browser` row.
    store.save_plugin(saved.model_copy(update={'enabled': False}))
    [resaved] = store.plugins()
    assert resaved.settings == {'headless': False, 'chrome_path': '/opt/chrome', 'chrome_sandbox': False}
    assert store.plugin_requirements('browser') == {'chrome_path': ['cdp.v1']}
    with closing(sqlite3.connect(both_path)) as connection:
        assert connection.execute('SELECT id FROM plugins').fetchall() == [('cdp_browser',)]
        assert connection.execute('SELECT id FROM plugin_requirements').fetchall() == [('cdp_browser',)]

    # A custom plugin declared under `browser` (not the retired built-in) still takes precedence over `cdp_browser`.
    custom_browser = (
        '{"id":"browser","factory":"pydantic_ai_harness.playwright:PlaywrightBrowser","enabled":true,"settings":{}}'
    )
    custom_path = tmp_path / 'custom.db'
    custom_store = SettingsStore(custom_path)
    with closing(sqlite3.connect(custom_path)) as connection, connection:
        connection.executemany(
            'INSERT INTO plugins VALUES (?, ?)',
            [('cdp_browser', legacy_cdp), ('browser', custom_browser)],
        )
        connection.execute('INSERT INTO plugin_requirements VALUES (?, ?)', ('browser', '{"custom":["custom.v1"]}'))
    [kept] = custom_store.plugins()
    assert kept.id == 'browser' and kept.factory == 'pydantic_ai_harness.playwright:PlaywrightBrowser'
    assert custom_store.plugin_requirements('browser') == {'custom': ['custom.v1']}


def test_database_without_requirement_tags_loads_unchanged(tmp_path: Path) -> None:
    """A database from before requirement tags, written as those builds wrote it, keeps every setting."""
    path = tmp_path / 'config.db'
    with closing(sqlite3.connect(path)) as connection, connection:
        connection.execute('PRAGMA user_version = 1')
        connection.execute('CREATE TABLE settings (key TEXT PRIMARY KEY, value_json TEXT NOT NULL)')
        connection.execute('CREATE TABLE plugins (id TEXT PRIMARY KEY, declaration TEXT NOT NULL)')
        connection.execute(
            'INSERT INTO plugins VALUES (?, ?)',
            (
                'coder',
                '{"id": "coder", "factory": "pydantic_ai_harness.coder:Coder", "enabled": true, '
                '"settings": {"unrestricted_filesystem": true, "repo_context": false, "sub_agents": true}}',
            ),
        )
    store = SettingsStore(path)
    assert store.plugins() == [
        PluginSettings(
            id='coder',
            factory='pydantic_ai_harness.coder:Coder',
            settings={'unrestricted_filesystem': True, 'repo_context': False, 'sub_agents': True},
        )
    ]
    assert store.plugin_requirements('coder') is None
    with closing(sqlite3.connect(path)) as connection:
        snapshot = list(connection.iterdump())
        assert connection.execute('PRAGMA user_version').fetchone() == (1,)
    SettingsStore(path)
    SettingsStore(path)
    with closing(sqlite3.connect(path)) as connection:
        assert list(connection.iterdump()) == snapshot
        # Older builds refuse any other version, so the requirements table must not bump it.
        assert connection.execute('PRAGMA user_version').fetchone() == (1,)
        # Tags sit in their own table; older builds never read it.
        tables = {row[0] for row in connection.execute("SELECT name FROM sqlite_master WHERE type = 'table'")}
        assert 'plugin_requirements' in tables


def test_database_without_approved_files_keeps_its_approvals_and_gains_the_table(tmp_path: Path) -> None:
    """A database from before Pax kept approved file contents opens unchanged; they go in a table older builds never read."""
    path = tmp_path / 'config.db'
    helper = Path('/work/repo/plugins/helper.py')
    with closing(sqlite3.connect(path)) as connection, connection:
        connection.execute('PRAGMA user_version = 1')
        connection.execute('CREATE TABLE settings (key TEXT PRIMARY KEY, value_json TEXT NOT NULL)')
        connection.execute('CREATE TABLE plugins (id TEXT PRIMARY KEY, declaration TEXT NOT NULL)')
        connection.execute(
            'INSERT INTO plugins VALUES (?, ?)',
            (
                'helper',
                f'{{"id": "helper", "factory": "helper", "path": "{helper}", "enabled": true, "settings": {{}}}}',
            ),
        )
    store = SettingsStore(path)
    approval = PluginSettings(id='helper', factory='helper', path=str(helper))
    assert store.plugins() == [approval]
    assert store.approved_sha256(helper) is None, 'loading asks for this approval again'
    with closing(sqlite3.connect(path)) as connection:
        snapshot = list(connection.iterdump())
    SettingsStore(path)
    with closing(sqlite3.connect(path)) as connection:
        assert list(connection.iterdump()) == snapshot
        # Older builds refuse any other version; approved contents live in a table they never read.
        assert connection.execute('PRAGMA user_version').fetchone() == (1,)
    store.approve_files({helper: 'abc'})
    reopened = SettingsStore(path)
    assert reopened.approved_sha256(helper) == 'abc'
    assert reopened.plugins() == [approval], 'the declaration older builds read is untouched'


def test_database_without_chains_keeps_models_and_gains_chains(tmp_path: Path) -> None:
    """A database from before fallback chains and auth profiles keeps its models and settings unchanged."""
    path = tmp_path / 'config.db'
    with closing(sqlite3.connect(path)) as connection, connection:
        connection.execute('PRAGMA user_version = 1')
        connection.execute('CREATE TABLE settings (key TEXT PRIMARY KEY, value_json TEXT NOT NULL)')
        connection.execute('CREATE TABLE models (name TEXT PRIMARY KEY)')
        connection.execute('CREATE TABLE model_settings (model TEXT PRIMARY KEY, settings_json TEXT NOT NULL)')
        connection.execute('INSERT INTO settings VALUES (?, ?)', ('model', '"openai-codex:gpt-6-astra"'))
        connection.execute('INSERT INTO models VALUES (?)', ('openai-codex:gpt-6-astra',))
        connection.execute(
            'INSERT INTO model_settings VALUES (?, ?)', ('openai-codex:gpt-6-astra', '{"service_tier":"priority"}')
        )
    store = SettingsStore(path)
    assert store.load().model == 'openai-codex:gpt-6-astra'
    assert store.models() == ['openai-codex:gpt-6-astra']
    assert store.model_settings('openai-codex:gpt-6-astra') == {'service_tier': 'priority'}
    assert store.chains() == {}
    with closing(sqlite3.connect(path)) as connection:
        snapshot = list(connection.iterdump())
    SettingsStore(path)
    with closing(sqlite3.connect(path)) as connection:
        assert list(connection.iterdump()) == snapshot
        # Older builds refuse any other version; chains live in a table they never read.
        assert connection.execute('PRAGMA user_version').fetchone() == (1,)
    store.save_chain(name='pool', models=['openai-codex:gpt-6-astra', 'openai-codex@work:gpt-6-astra'])
    with closing(sqlite3.connect(path)) as connection, connection:
        # A row another build wrote in a shape this one cannot read is skipped, not rewritten.
        connection.execute('INSERT INTO model_chains VALUES (?, ?)', ('future', '{"models": []}'))
    reopened = SettingsStore(path)
    assert reopened.chains() == {'pool': ['openai-codex:gpt-6-astra', 'openai-codex@work:gpt-6-astra']}
    assert reopened.models() == ['chain:pool', 'openai-codex:gpt-6-astra']
    assert reopened.model_settings('openai-codex:gpt-6-astra') == {'service_tier': 'priority'}
    with closing(sqlite3.connect(path)) as connection:
        assert connection.execute("SELECT models_json FROM model_chains WHERE name = 'future'").fetchone() == (
            '{"models": []}',
        )


def test_database_without_accounts_keeps_its_data_and_gains_accounts(tmp_path: Path) -> None:
    """A database from before `/accounts` opens unchanged; accounts go in a table older builds never read."""
    path = tmp_path / 'config.db'
    with closing(sqlite3.connect(path)) as connection, connection:
        connection.execute('PRAGMA user_version = 1')
        connection.execute('CREATE TABLE settings (key TEXT PRIMARY KEY, value_json TEXT NOT NULL)')
        connection.execute('CREATE TABLE models (name TEXT PRIMARY KEY)')
        connection.execute('CREATE TABLE model_chains (name TEXT PRIMARY KEY, models_json TEXT NOT NULL)')
        connection.execute('INSERT INTO settings VALUES (?, ?)', ('model', '"openai-codex@work:gpt-6-astra"'))
        connection.execute('INSERT INTO models VALUES (?)', ('openai-codex@work:gpt-6-astra',))
        connection.execute('INSERT INTO model_chains VALUES (?, ?)', ('pool', '["openai:gpt-5", "openai@work:gpt-5"]'))
    store = SettingsStore(path)
    assert store.accounts() == []
    with closing(sqlite3.connect(path)) as connection:
        snapshot = list(connection.iterdump())
    SettingsStore(path)
    with closing(sqlite3.connect(path)) as connection:
        assert list(connection.iterdump()) == snapshot
        assert connection.execute('PRAGMA user_version').fetchone() == (1,)
    store.add_account(StoredAccount(provider='openai-codex', profile='work', label='Work'))
    reopened = SettingsStore(path)
    assert reopened.load().model == 'openai-codex@work:gpt-6-astra'
    assert reopened.models() == ['openai-codex@work:gpt-6-astra']
    assert reopened.chains() == {'pool': ['openai:gpt-5', 'openai@work:gpt-5']}
    assert reopened.accounts() == [StoredAccount(provider='openai-codex', profile='work', label='Work')]


def test_saved_spinner_from_a_removed_plugin_is_kept(tmp_path: Path) -> None:
    """Plugin and user spinners are unknown when settings load, so any saved name survives."""
    path = tmp_path / 'config.db'
    SettingsStore(path).set('display.spinner', 'wave')
    store = SettingsStore(path)
    assert store.load().spinner == 'wave'
    config_command(store, ['set', 'display.thinking', 'false'])
    assert SettingsStore(path).overrides() == {'display.spinner': 'wave', 'display.thinking': False}


@pytest.mark.parametrize('enabled', [False, True])
@pytest.mark.parametrize('factory', ['pydantic_clai2.logfire', 'pydantic_clai2.builtin_plugins.logfire'])
def test_logfire_preferences_follow_the_observability_name(tmp_path: Path, enabled: bool, factory: str) -> None:
    store = SettingsStore(tmp_path / 'config.db')
    legacy = (
        f'{{"id":"logfire","factory":"{factory}","enabled":{str(enabled).lower()},'
        '"settings":{"token":{"name":"TEAM_LOGFIRE"},"base_url":"https://logfire-eu.pydantic.dev",'
        '"include_content":false,"ui_events":true}}'
    )
    with closing(sqlite3.connect(store.path)) as connection, connection:
        connection.execute('INSERT INTO plugins VALUES (?, ?)', ('logfire', legacy))

    expected = PluginSettings.model_validate_json(legacy).model_copy(update={'id': 'observability'})
    assert store.plugins() == [expected]
    assert SettingsStore(store.path).plugins() == [expected]
    with closing(sqlite3.connect(store.path)) as connection:
        assert connection.execute('SELECT id, declaration FROM plugins').fetchall() == [('logfire', legacy)]

    updated = expected.model_copy(
        update={'enabled': not enabled, 'settings': {**expected.settings, 'ui_events': False}}
    )
    store.save_plugin(updated)
    assert SettingsStore(store.path).plugins() == [updated]
    # Older builds still see the same plugin and its latest settings, not a second tracing plugin.
    with closing(sqlite3.connect(store.path)) as connection:
        rows = connection.execute('SELECT id, declaration FROM plugins').fetchall()
    assert len(rows) == 1 and rows[0][0] == 'logfire'
    assert PluginSettings.model_validate_json(rows[0][1]) == updated.model_copy(update={'id': 'logfire'})

    store.delete_plugin('observability')
    assert SettingsStore(store.path).plugins() == []


def test_new_observability_preferences_remain_readable_by_older_builds(tmp_path: Path) -> None:
    store = SettingsStore(tmp_path / 'config.db')
    plugin = PluginSettings(id='observability', factory='my_custom_tracing', enabled=False)
    store.save_plugin(plugin)
    store.save_plugin(PluginSettings(id='mcp', factory='pydantic_clai2.mcp'))
    assert [saved.id for saved in store.plugins()] == ['mcp', 'observability']
    with closing(sqlite3.connect(store.path)) as connection:
        stored = connection.execute('SELECT declaration FROM plugins WHERE id = ?', ('logfire',)).fetchone()
    assert stored is not None
    assert PluginSettings.model_validate_json(stored[0]) == plugin.model_copy(update={'id': 'logfire'})
    store.delete_plugin('observability')
    assert [saved.id for saved in store.plugins()] == ['mcp']


@pytest.mark.parametrize('with_legacy', [False, True])
@pytest.mark.parametrize('action', ['disable', 'remove'])
def test_existing_observability_rows_are_coalesced(tmp_path: Path, with_legacy: bool, action: str) -> None:
    store = SettingsStore(tmp_path / 'config.db')
    current = PluginSettings(id='observability', factory='custom_tracing', settings={'include_content': False})
    with closing(sqlite3.connect(store.path)) as connection, connection:
        connection.execute('INSERT INTO plugins VALUES (?, ?)', (current.id, current.model_dump_json()))
        if with_legacy:
            legacy = PluginSettings(id='logfire', factory='pydantic_clai2.builtin_plugins.logfire', enabled=False)
            connection.execute('INSERT INTO plugins VALUES (?, ?)', (legacy.id, legacy.model_dump_json()))
    assert store.plugins() == [current]
    if action == 'disable':
        store.save_plugin(current.model_copy(update={'enabled': False}))
    else:
        store.delete_plugin('observability')
    assert store.plugins() == ([current.model_copy(update={'enabled': False})] if action == 'disable' else [])
    with closing(sqlite3.connect(store.path)) as connection:
        assert connection.execute('SELECT id FROM plugins').fetchall() == (
            [('logfire',)] if action == 'disable' else []
        )


def test_saving_observability_keeps_the_tags_of_the_row_it_reads(tmp_path: Path) -> None:
    """Tags on the `observability` row that `plugins()` prefers survive saving it back under `logfire`."""
    store = SettingsStore(tmp_path / 'config.db')
    current = PluginSettings(id='observability', factory='custom_tracing', settings={'mode': 'fancy', 'color': 'red'})
    legacy = PluginSettings(id='logfire', factory='pydantic_clai2.builtin_plugins.logfire', enabled=False)
    with closing(sqlite3.connect(store.path)) as connection, connection:
        for plugin in (current, legacy):
            connection.execute('INSERT INTO plugins VALUES (?, ?)', (plugin.id, plugin.model_dump_json()))
        connection.execute('INSERT INTO plugin_requirements VALUES (?, ?)', (current.id, '{"mode":["fancy-mode"]}'))
    assert store.plugin_requirements('observability') == {'mode': ['fancy-mode']}
    store.update_plugin_requirements(current, requires={'color': frozenset({'color-mode'})})
    expected = {'mode': ['fancy-mode'], 'color': ['color-mode']}
    assert store.plugin_requirements('observability') == expected
    store.save_plugin(current.model_copy(update={'enabled': False}))
    assert store.plugin_requirements('observability') == expected
    with closing(sqlite3.connect(store.path)) as connection:
        assert connection.execute('SELECT id FROM plugin_requirements').fetchall() == [('logfire',)]


@pytest.mark.parametrize('overwrite', [True, False])
def test_save_plugin_reads_and_writes_in_one_immediate_transaction(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, overwrite: bool
) -> None:
    """A deferred read-modify-write would fail at once with `SQLITE_BUSY` on its write, or merge stale tags."""
    store = SettingsStore(tmp_path / 'config.db')
    statements: list[str] = []
    connect = sqlite3.connect

    def traced(database: Path, timeout: float) -> sqlite3.Connection:
        connection = connect(database, timeout=timeout)
        connection.set_trace_callback(statements.append)
        return connection

    monkeypatch.setattr(sqlite3, 'connect', traced)
    store.save_plugin(PluginSettings(id='p', factory='p'), overwrite=overwrite)
    assert statements[0] == 'BEGIN IMMEDIATE'


def test_plugin_alias_coalescing_rolls_back_on_failure(tmp_path: Path) -> None:
    store = SettingsStore(tmp_path / 'config.db')
    plugin = PluginSettings(id='observability', factory='custom_tracing')
    with closing(sqlite3.connect(store.path)) as connection, connection:
        connection.execute('INSERT INTO plugins VALUES (?, ?)', (plugin.id, plugin.model_dump_json()))
        connection.execute("CREATE TRIGGER refuse_insert BEFORE INSERT ON plugins BEGIN SELECT RAISE(FAIL, 'no'); END")
        original = list(connection.iterdump())
    with pytest.raises(sqlite3.IntegrityError):
        store.save_plugin(plugin.model_copy(update={'enabled': False}))
    with closing(sqlite3.connect(store.path)) as connection:
        assert list(connection.iterdump()) == original


@pytest.mark.parametrize(
    'url',
    [
        'https://logfire-eu.pydantic.dev/mcp',
        'https://logfire.example.com/mcp',
        'https://logfire.example.com/x/mcp',
        # Not as the picker writes them, but browser sign-ins are stored under these exact URLs.
        'https://logfire-eu.pydantic.dev/mcp/',
        'https://Logfire-EU.pydantic.dev/mcp',
        'https://logfire.pydantic.dev/mcp',
    ],
)
def test_logfire_mcp_settings_from_older_builds_load_under_the_same_id(tmp_path: Path, url: str) -> None:
    """The plugin is shown as Logfire, but keeps the `logfire_mcp` id, and every MCP URL older builds saved loads as is.

    The URL is the OAuth resource a browser sign-in is stored under, so normalizing it would sign the user out.

    `logfire` cannot become its id: it is the `observability` plugin's stored id, which older builds still read.
    """
    store = SettingsStore(tmp_path / 'config.db')
    legacy = (
        '{"id":"logfire_mcp","factory":"pydantic_clai2.builtin_plugins.logfire_mcp","enabled":true,'
        f'"settings":{{"key":null,"url":"{url}","oauth":true,"read_only":false,"include_instructions":true}}}}'
    )
    with closing(sqlite3.connect(store.path)) as connection, connection:
        connection.execute('INSERT INTO plugins VALUES (?, ?)', ('logfire_mcp', legacy))
    [saved] = store.plugins()
    assert saved == PluginSettings.model_validate_json(legacy)
    settings = PluginHost[None](name='logfire_mcp', console=Console(), settings=saved.settings).settings(
        LogfireMCPSettings
    )
    assert (settings.url, settings.read_only) == (url, False)
    # A `logfire` row still means `observability`, as in older builds.
    store.save_plugin(PluginSettings(id='logfire', factory='pydantic_clai2.builtin_plugins.logfire', enabled=False))
    assert {plugin.id: plugin.enabled for plugin in store.plugins()} == {'logfire_mcp': True, 'observability': False}


@pytest.mark.parametrize('supported', [True, False], ids=['this-build', 'build-without-skill-folders'])
async def test_saved_skill_folders_load_in_builds_with_and_without_the_feature(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, supported: bool
) -> None:
    """A `coder` saved before skills existed gets the default folders; a build lacking the feature drops a saved list."""
    store = SettingsStore(tmp_path / 'settings.db')
    with closing(sqlite3.connect(store.path)) as connection, connection:
        connection.execute(
            'INSERT INTO plugins VALUES (?, ?)',
            (
                'coder',
                '{"id": "coder", "factory": "pydantic_clai2.builtin_plugins.coder", "enabled": true, '
                '"settings": {"repo_context": false, "sub_agents": false, "skill_folders": ["team-skills"]}}',
            ),
        )
        connection.execute(
            'INSERT INTO plugins VALUES (?, ?)',
            (
                'older',
                '{"id": "older", "factory": "pydantic_clai2.builtin_plugins.coder", "enabled": true, '
                '"settings": {"repo_context": false, "sub_agents": false}}',
            ),
        )
    store.save_plugin(store.plugins()[0], requires={'skill_folders': frozenset({'coder-skill-folders'})})
    saved = store.plugins()
    if not supported:
        monkeypatch.setattr(features, 'SUPPORTED_FEATURES', frozenset[str]())
    loader: PluginLoader[None] = PluginLoader(
        store=store,
        console=Console(file=io.StringIO(), width=200),
        commands=Commands(),
        session_start=lambda: SessionStart(agent=Agent(TestModel())),
    )

    await loader.load_all()

    entries = {entry.name: entry for entry in loader.entries() if entry.name in {'coder', 'older'}}
    # Through the host: an earlier `loader.reload('coder')` in this process may have replaced the module's class.
    folders = {
        name: entry.loaded.plugin.host.settings(CoderSettings).skill_folders
        for name, entry in entries.items()
        if entry.loaded is not None
    }
    assert folders == {
        'coder': ['team-skills'] if supported else list(DEFAULT_SKILL_FOLDERS),
        'older': list(DEFAULT_SKILL_FOLDERS),
    }
    # `/plugins` shows the notice; startup does not print it.
    assert entries['coder'].ignored == (
        None if supported else 'coder: ignored saved skill_folders (needs coder-skill-folders); using defaults.'
    )
    assert store.plugins() == saved
    await loader.close('exit')


@pytest.mark.parametrize(
    ('stored', 'ignored'),
    [
        ('{"threshold": 0.7}', None),
        (
            '{"threshold": 0.7, "background_compaction": true, "background_start": 0.9}',
            'compaction: ignored saved background_compaction, background_start (needs compaction-background); '
            'using defaults.',
        ),
    ],
    ids=['saved-without-background-compaction', 'saved-by-a-build-with-background-compaction'],
)
async def test_saved_background_compaction_is_ignored_and_kept_for_older_builds(
    tmp_path: Path, stored: str, ignored: str | None
) -> None:
    """Background compaction is gone: a saved setting for it is ignored, and kept for the builds that still read it."""
    assert 'compaction-background' not in features.SUPPORTED_FEATURES
    store = SettingsStore(tmp_path / 'settings.db')
    with closing(sqlite3.connect(store.path)) as connection, connection:
        connection.execute(
            'INSERT INTO plugins VALUES (?, ?)',
            (
                'compaction',
                '{"id": "compaction", "factory": "pydantic_clai2.builtin_plugins.compaction", "enabled": true, '
                f'"settings": {stored}}}',
            ),
        )
    if 'background' in stored:
        # As the builds that had background compaction saved it.
        requires = frozenset({'compaction-background'})
        store.save_plugin(
            store.plugins()[0], requires={'background_compaction': requires, 'background_start': requires}
        )
    saved = store.plugins()
    loader: PluginLoader[None] = PluginLoader(
        store=store,
        console=Console(file=io.StringIO(), width=200),
        commands=Commands(),
        session_start=lambda: SessionStart(agent=Agent(TestModel())),
    )

    await loader.load_all()

    [entry] = [entry for entry in loader.entries() if entry.name == 'compaction']
    assert entry.loaded is not None and isinstance(entry.loaded.plugin, CompactionPlugin)
    threshold, chain, *_ = entry.loaded.capabilities
    assert await compacts_past_share(threshold, 0.7)
    assert isinstance(chain, FallbackCompaction)
    assert entry.ignored == ignored
    assert store.plugins() == saved

    await loader.save_settings('compaction', CompactionSettings(threshold=0.6))

    [declaration] = store.plugins()
    background = {key: value for key, value in json.loads(stored).items() if key.startswith('background')}
    assert declaration.settings == {'threshold': 0.6, **background}
    assert store.plugin_requirements('compaction') == (
        {'background_compaction': ['compaction-background'], 'background_start': ['compaction-background']}
        if background
        else None
    )
    await loader.close('exit')


@pytest.mark.parametrize(
    ('stored', 'supported', 'trigger'),
    [
        ('{"threshold": 0.7}', True, 0.7),
        ('{"threshold": 0.7, "threshold_tokens": 150000}', True, CompactionThreshold(tokens=150_000)),
        ('{"threshold": 0.7, "threshold_tokens": 150000}', False, 0.7),
    ],
    ids=['saved-before-threshold-tokens', 'this-build', 'build-without-threshold-tokens'],
)
async def test_saved_threshold_tokens_loads_in_builds_with_and_without_the_feature(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    stored: str,
    supported: bool,
    trigger: CompactionThreshold | float,
) -> None:
    """A build lacking the feature drops a saved `threshold_tokens` and compacts at `threshold` again."""
    store = SettingsStore(tmp_path / 'settings.db')
    with closing(sqlite3.connect(store.path)) as connection, connection:
        connection.execute(
            'INSERT INTO plugins VALUES (?, ?)',
            (
                'compaction',
                '{"id": "compaction", "factory": "pydantic_clai2.builtin_plugins.compaction", "enabled": true, '
                f'"settings": {stored}}}',
            ),
        )
    if 'threshold_tokens' in stored:
        store.save_plugin(store.plugins()[0], requires={'threshold_tokens': frozenset({'compaction-threshold-tokens'})})
    saved = store.plugins()
    if not supported:
        monkeypatch.setattr(
            features, 'SUPPORTED_FEATURES', features.SUPPORTED_FEATURES - {'compaction-threshold-tokens'}
        )
    loader: PluginLoader[None] = PluginLoader(
        store=store,
        console=Console(file=io.StringIO(), width=200),
        commands=Commands(),
        session_start=lambda: SessionStart(agent=Agent(TestModel())),
    )

    await loader.load_all()

    [entry] = [entry for entry in loader.entries() if entry.name == 'compaction']
    assert entry.loaded is not None and isinstance(entry.loaded.plugin, CompactionPlugin)
    threshold = entry.loaded.capabilities[0]
    if isinstance(trigger, float):
        # Of the model's window, or of 200k for a model without one.
        assert await compacts_past_share(threshold, trigger)
    else:
        assert threshold == trigger
    assert entry.ignored == (
        None
        if supported
        else 'compaction: ignored saved threshold_tokens (needs compaction-threshold-tokens); using defaults.'
    )
    assert store.plugins() == saved
    await loader.close('exit')


@pytest.mark.parametrize(
    ('chosen', 'feature'),
    [('reset', 'compaction-reset'), ('sliding_window', None), ('summarization', None)],
)
async def test_a_strategy_chosen_in_the_menu_loads_in_builds_without_reset(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, chosen: str, feature: str | None
) -> None:
    """Choosing `reset` tags it as it is saved, so a build without it summarizes instead of failing to load
    `compaction`; `sliding_window` is saved untagged as `truncation`, and `summarization` untagged, so such a build
    keeps them."""
    store = SettingsStore(tmp_path / 'settings.db')
    with closing(sqlite3.connect(store.path)) as connection, connection:
        connection.execute(
            'INSERT INTO plugins VALUES (?, ?)',
            (
                'compaction',
                '{"id": "compaction", "factory": "pydantic_clai2.builtin_plugins.compaction", "enabled": true, '
                '"settings": {}}',
            ),
        )

    def build() -> PluginLoader[None]:
        return PluginLoader(
            store=store,
            console=Console(file=io.StringIO(), width=200),
            commands=Commands(),
            session_start=lambda: SessionStart(agent=Agent(TestModel())),
        )

    async def choose(menu: SettingsMenu) -> str:
        [row] = [row for row in menu.source.rows() if row.key == 'strategy']
        return menu.source.apply(row, chosen)

    this_build = build()
    await this_build.load_all()
    assert await this_build.edit_settings('compaction', choose) == 'Saved Strategy.'
    [entry] = [entry for entry in this_build.entries() if entry.name == 'compaction']
    assert entry.loaded is not None and isinstance(entry.loaded.plugin, CompactionPlugin)
    assert entry.loaded.plugin.settings.strategy == chosen
    assert stored_requirements(store.plugin_requirements('compaction'), {'strategy': chosen}) == (
        {'strategy': frozenset({feature})} if feature else {}
    )
    await this_build.close('exit')
    saved = store.plugins()
    [stored] = [plugin for plugin in saved if plugin.id == 'compaction']
    assert stored.settings['strategy'] == ('truncation' if chosen == 'sliding_window' else chosen)

    monkeypatch.setattr(features, 'SUPPORTED_FEATURES', features.SUPPORTED_FEATURES - {'compaction-reset'})
    older_build = build()
    await older_build.load_all()

    [entry] = [entry for entry in older_build.entries() if entry.name == 'compaction']
    assert entry.loaded is not None and isinstance(entry.loaded.plugin, CompactionPlugin)
    assert entry.loaded.plugin.settings.strategy == ('summarization' if feature else chosen)
    assert entry.ignored == (
        f'compaction: ignored saved strategy (needs {feature}); using defaults.' if feature else None
    )
    assert store.plugins() == saved
    await older_build.close('exit')


@pytest.mark.parametrize(
    ('setting', 'feature', 'chosen'),
    [
        ('search_history', 'compaction-search-history', True),
        ('native', 'compaction-native', False),
        ('in_context', 'compaction-in-context', True),
    ],
)
@pytest.mark.parametrize(
    ('saved_it', 'supported'),
    [(False, True), (True, True), (True, False)],
    ids=['saved-before-the-setting', 'this-build', 'build-without-the-feature'],
)
async def test_saved_feature_settings_load_in_builds_with_and_without_the_feature(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    setting: str,
    feature: str,
    chosen: bool,
    saved_it: bool,
    supported: bool,
) -> None:
    """A build lacking the feature drops the saved setting and keeps the saved row intact."""
    store = SettingsStore(tmp_path / 'settings.db')
    stored = {'threshold': 0.7, **({setting: chosen} if saved_it else {})}
    with closing(sqlite3.connect(store.path)) as connection, connection:
        connection.execute(
            'INSERT INTO plugins VALUES (?, ?)',
            (
                'compaction',
                '{"id": "compaction", "factory": "pydantic_clai2.builtin_plugins.compaction", "enabled": true, '
                f'"settings": {json.dumps(stored)}}}',
            ),
        )
    if saved_it:
        store.save_plugin(store.plugins()[0], requires={setting: frozenset({feature})})
    saved = store.plugins()
    if not supported:
        monkeypatch.setattr(features, 'SUPPORTED_FEATURES', features.SUPPORTED_FEATURES - {feature})
    loader: PluginLoader[None] = PluginLoader(
        store=store,
        console=Console(file=io.StringIO(), width=200),
        commands=Commands(),
        session_start=lambda: SessionStart(agent=Agent(TestModel())),
    )

    await loader.load_all()

    [entry] = [entry for entry in loader.entries() if entry.name == 'compaction']
    assert entry.loaded is not None and isinstance(entry.loaded.plugin, CompactionPlugin)
    assert getattr(entry.loaded.plugin.settings, setting) is (chosen if saved_it and supported else not chosen)
    assert entry.ignored == (
        None if supported else f'compaction: ignored saved {setting} (needs {feature}); using defaults.'
    )
    assert store.plugins() == saved
    await loader.close('exit')


@pytest.mark.parametrize(
    ('stored', 'supported', 'titles'),
    [('{}', True, False), ('{"titles": true}', True, True), ('{"titles": true}', False, False)],
    ids=['saved-before-titles', 'this-build', 'build-without-titles'],
)
async def test_saved_aoe_titles_load_in_builds_with_and_without_the_feature(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, stored: str, supported: bool, titles: bool
) -> None:
    """An `aoe` saved before `titles` existed keeps titles off; a build lacking the feature drops the setting."""
    store = SettingsStore(tmp_path / 'settings.db')
    with closing(sqlite3.connect(store.path)) as connection, connection:
        connection.execute(
            'INSERT INTO plugins VALUES (?, ?)',
            (
                'aoe',
                '{"id": "aoe", "factory": "pydantic_clai2.builtin_plugins.aoe", "enabled": true, '
                f'"settings": {stored}}}',
            ),
        )
    if 'titles' in stored:
        store.save_plugin(store.plugins()[0], requires={'titles': frozenset({'aoe-titles'})})
    saved = store.plugins()
    if not supported:
        monkeypatch.setattr(features, 'SUPPORTED_FEATURES', features.SUPPORTED_FEATURES - {'aoe-titles'})
    loader: PluginLoader[None] = PluginLoader(
        store=store,
        console=Console(file=io.StringIO(), width=200),
        commands=Commands(),
        session_start=lambda: SessionStart(agent=Agent(TestModel())),
    )

    await loader.load_all()

    [entry] = [entry for entry in loader.entries() if entry.name == 'aoe']
    assert entry.loaded is not None and isinstance(entry.loaded.plugin, AoePlugin)
    assert entry.loaded.plugin.settings.titles is titles
    assert entry.ignored == (None if supported else 'aoe: ignored saved titles (needs aoe-titles); using defaults.')
    assert store.plugins() == saved
    await loader.close('exit')


@pytest.mark.parametrize(
    ('row', 'defer_loading'),
    [
        (
            '{"id": "mcp", "factory": "pydantic_clai2.mcp", "enabled": true, "settings": '
            '{"servers": {"docs": {"type": "stdio", "command": "docs"}}}}',
            None,
        ),
        (
            '{"id": "mcp", "factory": "pydantic_clai2.mcp", "enabled": true, "settings": '
            '{"servers": {"docs": {"type": "stdio", "command": "docs", "defer_loading": true}}}}',
            True,
        ),
        (
            '{"id": "mcp", "factory": "pydantic_clai2.mcp", "enabled": true, "settings": '
            '{"servers": {"docs": {"type": "stdio", "command": "docs", "defer_loading": false}}}}',
            False,
        ),
    ],
    ids=['unset', 'on-demand', 'eager'],
)
async def test_saved_on_demand_mcp_servers_load_in_builds_with_and_without_the_feature(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, row: str, defer_loading: bool | None
) -> None:
    """`mcp` plugin-settings servers setting `defer_loading` are tagged; a build lacking the feature drops them.

    A server saved without the key, as older builds saved an eager one, now loads on demand and stays untagged.
    """
    store = SettingsStore(tmp_path / 'settings.db')
    with closing(sqlite3.connect(store.path)) as connection, connection:
        connection.execute('INSERT INTO plugins VALUES (?, ?)', ('mcp', row))

    def loader() -> PluginLoader[None]:
        return PluginLoader(
            store=store,
            console=Console(file=io.StringIO(), width=200),
            commands=Commands(),
            session_start=lambda: SessionStart(agent=Agent(TestModel())),
        )

    this_build = loader()
    await this_build.load_all()
    [entry] = [entry for entry in this_build.entries() if entry.name == 'mcp']
    assert entry.loaded is not None
    assert entry.loaded.plugin.settings.model_dump()['servers']['docs']['defer_loading'] is (defer_loading is not False)
    await this_build.disable('mcp')
    await this_build.enable('mcp')
    await this_build.close('exit')
    if defer_loading is None:
        assert store.plugin_requirements('mcp') is None, 'a server without the key loads in every build'
        return
    assert store.plugin_requirements('mcp') == {'servers': ['mcp-defer-loading']}, 'saving tags the servers'
    saved = store.plugins()

    monkeypatch.setattr(features, 'SUPPORTED_FEATURES', features.SUPPORTED_FEATURES - {'mcp-defer-loading'})
    older = loader()
    await older.load_all()

    [entry] = [entry for entry in older.entries() if entry.name == 'mcp']
    assert entry.loaded is not None, 'a build without on-demand servers drops them, not the plugin'
    assert entry.loaded.plugin.settings.model_dump() == {'servers': {}}
    assert entry.ignored == 'mcp: ignored saved servers (needs mcp-defer-loading); using defaults.'
    assert store.plugins() == saved
    await older.close('exit')


@pytest.mark.parametrize('reloads', [True, False], ids=['host.plugins.save_settings', 'host.save_settings'])
async def test_saving_mcp_settings_tags_the_servers_being_saved(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, reloads: bool
) -> None:
    """The tags fit the saved servers, not the ones `mcp` loaded with, whether or not the save loads it again."""
    store = SettingsStore(tmp_path / 'settings.db')
    row = (
        '{"id": "mcp", "factory": "pydantic_clai2.mcp", "enabled": true, "settings": '
        '{"servers": {"docs": {"type": "stdio", "command": "docs"}}}}'
    )
    with closing(sqlite3.connect(store.path)) as connection, connection:
        connection.execute('INSERT INTO plugins VALUES (?, ?)', ('mcp', row))

    def loader() -> PluginLoader[None]:
        return PluginLoader(
            store=store,
            console=Console(file=io.StringIO(), width=200),
            commands=Commands(),
            session_start=lambda: SessionStart(agent=Agent(TestModel())),
        )

    this_build = loader()
    await this_build.load_all()

    async def save(settings: MCPSettings) -> None:
        [plugin] = this_build.loaded_plugins()
        if reloads:
            await this_build.save_settings('mcp', settings)
        else:
            plugin.host.save_settings(settings)
        assert (plugin not in this_build.loaded_plugins()) is reloads

    # A save writes every field, so even a server that sets none of the on-demand keys is stored with all of them.
    await save(MCPSettings(servers={'docs': StdioServer(type='stdio', command='docs')}))
    assert store.plugin_requirements('mcp') == {'servers': ['mcp-authority', 'mcp-defer-loading']}
    with monkeypatch.context() as patched:
        patched.setattr(features, 'SUPPORTED_FEATURES', features.SUPPORTED_FEATURES - {'mcp-defer-loading'})
        older = loader()
        await older.load_all()
        [plugin] = older.loaded_plugins()
        assert plugin.settings == MCPSettings(), 'a build without on-demand servers drops them, not the plugin'
        await older.close('exit')

    # Loaded again, `mcp` starts with the tag, which neither a save without servers nor `disable` may keep.
    await this_build.disable('mcp')
    await this_build.enable('mcp')
    await save(MCPSettings())
    assert store.plugin_requirements('mcp') is None
    await this_build.disable('mcp')
    assert store.plugin_requirements('mcp') is None, 'disabling does not bring the tag back'
    await this_build.close('exit')


@pytest.mark.parametrize('supported', [True, False], ids=['this-build', 'build-without-disabled-skills'])
async def test_saved_disabled_skills_load_in_builds_with_and_without_the_feature(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, supported: bool
) -> None:
    """A `coder` saved before skill toggles existed offers every skill; a build lacking the feature drops the list."""
    store = SettingsStore(tmp_path / 'settings.db')
    with closing(sqlite3.connect(store.path)) as connection, connection:
        connection.execute(
            'INSERT INTO plugins VALUES (?, ?)',
            (
                'coder',
                '{"id": "coder", "factory": "pydantic_clai2.builtin_plugins.coder", "enabled": true, '
                '"settings": {"repo_context": false, "sub_agents": false, "skill_folders": ["team-skills"], '
                '"disabled_skills": ["pre-push-review"]}}',
            ),
        )
        connection.execute(
            'INSERT INTO plugins VALUES (?, ?)',
            (
                'older',
                '{"id": "older", "factory": "pydantic_clai2.builtin_plugins.coder", "enabled": true, '
                '"settings": {"repo_context": false, "sub_agents": false}}',
            ),
        )
    store.save_plugin(
        store.plugins()[0],
        requires={
            'skill_folders': frozenset({'coder-skill-folders'}),
            'disabled_skills': frozenset({'coder-disabled-skills'}),
        },
    )
    saved = store.plugins()
    if not supported:
        monkeypatch.setattr(features, 'SUPPORTED_FEATURES', features.SUPPORTED_FEATURES - {'coder-disabled-skills'})
    loader: PluginLoader[None] = PluginLoader(
        store=store,
        console=Console(file=io.StringIO(), width=200),
        commands=Commands(),
        session_start=lambda: SessionStart(agent=Agent(TestModel())),
    )

    await loader.load_all()

    entries = {entry.name: entry for entry in loader.entries() if entry.name in {'coder', 'older'}}
    # Through the host: an earlier `loader.reload('coder')` in this process may have replaced the module's class.
    loaded = {
        name: entry.loaded.plugin.host.settings(CoderSettings)
        for name, entry in entries.items()
        if entry.loaded is not None
    }
    assert {name: (settings.skill_folders, settings.disabled_skills) for name, settings in loaded.items()} == {
        'coder': (['team-skills'], ['pre-push-review'] if supported else []),
        'older': (list(DEFAULT_SKILL_FOLDERS), []),
    }
    assert entries['coder'].ignored == (
        None if supported else 'coder: ignored saved disabled_skills (needs coder-disabled-skills); using defaults.'
    )
    assert store.plugins() == saved
    await loader.close('exit')


@pytest.mark.parametrize('supported', [True, False], ids=['this-build', 'build-without-task-control'])
async def test_saved_task_control_loads_in_builds_with_and_without_the_feature(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, supported: bool
) -> None:
    """A `coder` saved before `task_control` existed has it on; a build lacking the feature drops a saved value."""
    store = SettingsStore(tmp_path / 'settings.db')
    with closing(sqlite3.connect(store.path)) as connection, connection:
        connection.execute(
            'INSERT INTO plugins VALUES (?, ?)',
            (
                'coder',
                '{"id": "coder", "factory": "pydantic_clai2.builtin_plugins.coder", "enabled": true, '
                '"settings": {"repo_context": false, "task_control": false}}',
            ),
        )
        connection.execute(
            'INSERT INTO plugins VALUES (?, ?)',
            (
                'older',
                '{"id": "older", "factory": "pydantic_clai2.builtin_plugins.coder", "enabled": true, '
                '"settings": {"repo_context": false}}',
            ),
        )
    store.save_plugin(store.plugins()[0], requires={'task_control': frozenset({'coder-task-control'})})
    saved = store.plugins()
    if not supported:
        monkeypatch.setattr(features, 'SUPPORTED_FEATURES', features.SUPPORTED_FEATURES - {'coder-task-control'})
    loader: PluginLoader[None] = PluginLoader(
        store=store,
        console=Console(file=io.StringIO(), width=200),
        commands=Commands(),
        session_start=lambda: SessionStart(agent=Agent(TestModel())),
    )

    await loader.load_all()

    entries = {entry.name: entry for entry in loader.entries() if entry.name in {'coder', 'older'}}
    # Through the host: an earlier `loader.reload('coder')` in this process may have replaced the module's class.
    loaded = {
        name: entry.loaded.plugin.host.settings(CoderSettings)
        for name, entry in entries.items()
        if entry.loaded is not None
    }
    assert {name: (settings.repo_context, settings.task_control) for name, settings in loaded.items()} == {
        'coder': (False, not supported),
        'older': (False, True),
    }
    assert entries['coder'].ignored == (
        None if supported else 'coder: ignored saved task_control (needs coder-task-control); using defaults.'
    )
    assert store.plugins() == saved
    await loader.close('exit')


@pytest.mark.parametrize(
    ('name', 'previous', 'saved'),
    [
        ('day_ai', {'auth': None}, {'auth': 'oauth', 'include_instructions': False}),
        (
            'notion',
            {'auth': None, 'read_only': True},
            {'auth': 'oauth', 'read_only': True, 'include_instructions': False},
        ),
        ('ordinal', {'sign_in': 'auto'}, {'sign_in': 'browser', 'include_instructions': False}),
    ],
)
async def test_automatic_sign_in_saved_by_older_builds_means_the_browser(
    tmp_path: Path, name: str, previous: dict[str, JsonValue], saved: dict[str, JsonValue]
) -> None:
    store = SettingsStore(tmp_path / 'settings.db')
    builtin = next(plugin for plugin in DEFAULT_PLUGINS if plugin.id == name)
    declaration = builtin.model_copy(update={'enabled': True, 'settings': previous})
    store.save_plugin(declaration)
    loader = PluginLoader[None](
        store=store,
        console=Console(file=io.StringIO()),
        commands=Commands(),
        session_start=lambda: SessionStart(agent=Agent(TestModel())),
        builtin=(builtin,),
    )
    try:
        await loader.load_all()
        [entry] = loader.entries()
        assert entry.loaded is not None, 'the automatic choice older builds saved still loads'
        assert store.plugins() == [declaration], 'loading does not rewrite it'
        host = entry.loaded.plugin.host
        source = {'day_ai': DayAISource, 'notion': NotionSource, 'ordinal': OrdinalSource}[name](host)
        [instructions] = [row for row in source.rows() if row.key == 'include_instructions']
        source.apply(instructions, 'false')
        # An unrelated edit saves the browser sign-in, a value older builds read too.
        assert [plugin.settings for plugin in store.plugins()] == [saved]
    finally:
        await loader.close('exit')


async def test_a_workspace_kind_keeps_the_model_older_builds_saved() -> None:
    """A kind's `model`, which builds that ran each workspace's own Pax read, survives editing other settings."""
    saved: list[dict[str, JsonValue]] = []
    host = PluginHost[None](
        name='workspaces',
        console=Console(file=io.StringIO()),
        settings={'kinds': {'local-worktree': {'model': 'openai:gpt-5'}}},
        save_settings=saved.append,
    )
    source = WorkspacesSource(host)
    rows = {row.key: row for row in source.rows()}
    assert 'local-worktree.model' not in rows, 'the menu no longer offers it'
    source.apply(rows['local-worktree.teardown'], 'keep')
    source.reset(rows['local-worktree.teardown'])
    assert await source.add(ScriptedDialogs([Type(text='docs')])) == ['Added workspace kind docs.']
    models = [WorkspacesSettings.model_validate(settings).kinds['local-worktree'].model for settings in saved]
    assert models == ['openai:gpt-5'] * 3


@pytest.mark.parametrize('supported', [True, False], ids=['this-build', 'build-without-require-verification'])
async def test_saved_require_verification_loads_in_builds_with_and_without_the_feature(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, supported: bool
) -> None:
    """A `coder` saved before `require_verification` existed has it off; a menu save tags it for older builds."""
    from pydantic_ai_pax.builtin_plugins.coder import CoderSource

    store = SettingsStore(tmp_path / 'settings.db')
    with closing(sqlite3.connect(store.path)) as connection, connection:
        connection.execute(
            'INSERT INTO plugins VALUES (?, ?)',
            (
                'coder',
                '{"id": "coder", "factory": "pydantic_clai2.builtin_plugins.coder", "enabled": true, '
                '"settings": {"repo_context": false, "skill_folders": []}}',
            ),
        )

    def loader() -> PluginLoader[None]:
        return PluginLoader(
            store=store,
            console=Console(file=io.StringIO(), width=200),
            commands=Commands(),
            session_start=lambda: SessionStart(agent=Agent(TestModel())),
        )

    first = loader()
    await first.load_all()
    [entry] = [entry for entry in first.entries() if entry.name == 'coder']
    assert entry.loaded is not None
    assert entry.loaded.plugin.host.settings(CoderSettings).require_verification is False
    source = CoderSource(entry.loaded.plugin.host)
    source.apply(next(row for row in source.rows() if row.key == 'require_verification'), 'true')
    await first.close('exit')
    requirements = store.plugin_requirements('coder')
    assert isinstance(requirements, dict) and requirements['require_verification'] == ['coder-require-verification']

    if not supported:
        monkeypatch.setattr(
            features, 'SUPPORTED_FEATURES', features.SUPPORTED_FEATURES - {'coder-require-verification'}
        )
    saved = store.plugins()
    second = loader()
    await second.load_all()
    [entry] = [entry for entry in second.entries() if entry.name == 'coder']
    assert entry.loaded is not None
    assert entry.loaded.plugin.host.settings(CoderSettings).require_verification is supported
    assert entry.ignored == (
        None
        if supported
        else 'coder: ignored saved require_verification (needs coder-require-verification); using defaults.'
    )
    assert store.plugins() == saved
    await second.close('exit')


@pytest.mark.parametrize('supported', [True, False], ids=['this-build', 'build-without-session-recall'])
async def test_saved_session_recall_loads_in_builds_with_and_without_the_feature(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, supported: bool
) -> None:
    """A `coder` saved before `session_recall` existed keeps it on; a menu opt-out is tagged for older builds."""
    from pydantic_ai_pax.builtin_plugins.coder import CoderSource

    store = SettingsStore(tmp_path / 'settings.db')
    with closing(sqlite3.connect(store.path)) as connection, connection:
        connection.execute(
            'INSERT INTO plugins VALUES (?, ?)',
            (
                'coder',
                '{"id": "coder", "factory": "pydantic_clai2.builtin_plugins.coder", "enabled": true, '
                '"settings": {"repo_context": false, "skill_folders": []}}',
            ),
        )

    def loader() -> PluginLoader[None]:
        return PluginLoader(
            store=store,
            console=Console(file=io.StringIO(), width=200),
            commands=Commands(),
            session_start=lambda: SessionStart(agent=Agent(TestModel())),
        )

    first = loader()
    await first.load_all()
    [entry] = [entry for entry in first.entries() if entry.name == 'coder']
    assert entry.loaded is not None
    assert entry.loaded.plugin.host.settings(CoderSettings).conversation_search is True
    source = CoderSource(entry.loaded.plugin.host)
    source.apply(next(row for row in source.rows() if row.key == 'conversation_search'), 'false')
    await first.close('exit')
    requirements = store.plugin_requirements('coder')
    assert isinstance(requirements, dict) and requirements['session_recall'] == ['coder-session-recall']
    assert store.plugins()[0].settings['session_recall'] is False, 'saved under the key older builds read'
    assert 'conversation_search' not in store.plugins()[0].settings

    if not supported:
        monkeypatch.setattr(features, 'SUPPORTED_FEATURES', features.SUPPORTED_FEATURES - {'coder-session-recall'})
    saved = store.plugins()
    second = loader()
    await second.load_all()
    [entry] = [entry for entry in second.entries() if entry.name == 'coder']
    assert entry.loaded is not None
    assert entry.loaded.plugin.host.settings(CoderSettings).conversation_search is (not supported)
    assert entry.ignored == (
        None if supported else 'coder: ignored saved session_recall (needs coder-session-recall); using defaults.'
    )
    assert store.plugins() == saved
    await second.close('exit')


@pytest.mark.parametrize('supported', [True, False], ids=['this-build', 'build-without-cache-notices'])
async def test_saved_cache_notices_loads_in_builds_with_and_without_the_feature(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, supported: bool
) -> None:
    """A `coder` saved before `cache_notices` existed has it on; a menu save tags it for older builds."""
    from pydantic_ai_pax.builtin_plugins.coder import CoderSource

    store = SettingsStore(tmp_path / 'settings.db')
    with closing(sqlite3.connect(store.path)) as connection, connection:
        connection.execute(
            'INSERT INTO plugins VALUES (?, ?)',
            (
                'coder',
                '{"id": "coder", "factory": "pydantic_clai2.builtin_plugins.coder", "enabled": true, '
                '"settings": {"repo_context": false, "skill_folders": []}}',
            ),
        )

    def loader() -> PluginLoader[None]:
        return PluginLoader(
            store=store,
            console=Console(file=io.StringIO(), width=200),
            commands=Commands(),
            session_start=lambda: SessionStart(agent=Agent(TestModel())),
        )

    first = loader()
    await first.load_all()
    [entry] = [entry for entry in first.entries() if entry.name == 'coder']
    assert entry.loaded is not None
    assert entry.loaded.plugin.host.settings(CoderSettings).cache_notices is True
    source = CoderSource(entry.loaded.plugin.host)
    source.apply(next(row for row in source.rows() if row.key == 'cache_notices'), 'false')
    await first.close('exit')
    requirements = store.plugin_requirements('coder')
    assert isinstance(requirements, dict) and requirements['cache_notices'] == ['coder-cache-notices']

    if not supported:
        monkeypatch.setattr(features, 'SUPPORTED_FEATURES', features.SUPPORTED_FEATURES - {'coder-cache-notices'})
    saved = store.plugins()
    second = loader()
    await second.load_all()
    [entry] = [entry for entry in second.entries() if entry.name == 'coder']
    assert entry.loaded is not None
    assert entry.loaded.plugin.host.settings(CoderSettings).cache_notices is (not supported)
    assert entry.ignored == (
        None if supported else 'coder: ignored saved cache_notices (needs coder-cache-notices); using defaults.'
    )
    assert store.plugins() == saved
    await second.close('exit')


@pytest.mark.parametrize('supported', [True, False], ids=['this-build', 'older-build'])
@pytest.mark.parametrize('review_supported', [True, False])
async def test_delegate_models_survive_feature_downgrade_and_unrelated_edits(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, supported: bool, review_supported: bool
) -> None:
    from pydantic_ai_pax.builtin_plugins.coder import CoderSource

    store = SettingsStore(tmp_path / 'settings.db')
    with closing(sqlite3.connect(store.path)) as connection, connection:
        connection.execute(
            'INSERT INTO plugins VALUES (?, ?)',
            (
                'coder',
                '{"id":"coder","factory":"pydantic_clai2.builtin_plugins.coder","enabled":true,'
                '"settings":{"repo_context":false,"skill_folders":[],"review_agent":true,"delegate_models":'
                '{"review-light":{"model":"chain:review-light","settings":{"thinking":"high"}}}}}',
            ),
        )
        connection.execute(
            'INSERT INTO plugins VALUES (?, ?)',
            (
                'older',
                '{"id":"older","factory":"pydantic_clai2.builtin_plugins.coder","enabled":true,'
                '"settings":{"repo_context":false,"skill_folders":[]}}',
            ),
        )
    store.save_plugin(
        store.plugins()[0],
        requires={
            'delegate_models': frozenset({'coder-delegate-models'}),
            'review_agent': frozenset({'coder-review-agent'}),
        },
    )
    original = store.plugins()[0].settings['delegate_models']
    if not supported:
        monkeypatch.setattr(features, 'SUPPORTED_FEATURES', features.SUPPORTED_FEATURES - {'coder-delegate-models'})
    if not review_supported:
        monkeypatch.setattr(features, 'SUPPORTED_FEATURES', features.SUPPORTED_FEATURES - {'coder-review-agent'})
    loader: PluginLoader[None] = PluginLoader(
        store=store,
        console=Console(file=io.StringIO()),
        commands=Commands(),
        session_start=lambda: SessionStart(agent=Agent(TestModel())),
    )
    await loader.load_all()
    entries = {entry.name: entry for entry in loader.entries()}
    loaded = entries['coder'].loaded
    old = entries['older'].loaded
    assert loaded is not None and old is not None
    assert bool(loaded.plugin.host.settings(CoderSettings).sub_agent_models) is supported
    assert loaded.plugin.host.settings(CoderSettings).review_agent is review_supported
    assert old.plugin.host.settings(CoderSettings).sub_agent_models == {}
    assert old.plugin.host.settings(CoderSettings).review_agent is False
    source = CoderSource(loaded.plugin.host)
    unrelated = next(row for row in source.rows() if row.key == 'unrestricted_filesystem')
    source.apply(unrelated, 'true')
    source.reset(unrelated)
    assert store.plugins()[0].settings['delegate_models'] == original
    assert store.plugins()[0].settings['review_agent'] is True
    if supported:
        row = next(row for row in source.rows() if row.key == 'sub_agent_models')
        saved = store.plugins()
        with pytest.raises(ValidationError):
            source.apply(row, '{"review-light":{"model":"chain:review-light","settings":{"thinking":"bad"}}}')
        assert store.plugins() == saved
    if review_supported:
        row = next(row for row in source.rows() if row.key == 'review_agent')
        saved = store.plugins()
        with pytest.raises(ValidationError):
            source.apply(row, '"true"')
        assert store.plugins() == saved
    await loader.close('exit')
    reopened = SettingsStore(store.path)
    assert reopened.plugins()[0].settings['delegate_models'] == original
    assert reopened.plugins()[0].settings['review_agent'] is True


def test_repo_context_boundaries_survive_a_build_without_them(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    path = tmp_path / 'config.db'
    store = SettingsStore(path)
    saved: dict[str, JsonValue] = {
        'repo_context.walk_up_roots': ['~', '/offline mount/projects'],
        'repo_context.autoload_symlink_roots': ['~/shared tooling', '/offline mount/instructions'],
        'repo_context.global_file_paths': ['~/.claude/CLAUDE.md', '/offline mount/global.md'],
        'workspace.untrusted_paths': ['vendor-local', '~/code/shared'],
    }
    for key, value in saved.items():
        store.set(key, value)
    store.set('model', 'test')
    plugin = PluginSettings(id='notify', factory='notify', enabled=False, settings={'sound': False})
    store.save_plugin(plugin)
    store.add_model(name='test')
    store.save_model_settings('test', {'max_tokens': 64})
    older = {key: name for key, name in SETTING_FIELDS.items() if key not in saved}
    with monkeypatch.context() as build:
        build.setattr('pydantic_ai_pax.config.SETTING_FIELDS', older)
        build.setattr('pydantic_ai_pax.config.settings_store.SETTING_FIELDS', older)
        store = SettingsStore(path)
        assert store.overrides() == {'model': 'test'}
        store.set('display.thinking', False)
        store.reset('display.thinking')
    reopened = SettingsStore(path)
    assert reopened.overrides() == saved | {'model': 'test'}
    assert reopened.plugins() == [plugin]
    assert reopened.models() == ['test']
    assert reopened.model_settings('test') == {'max_tokens': 64}
    with closing(sqlite3.connect(path)) as connection:
        snapshot = list(connection.iterdump())
        assert connection.execute('PRAGMA user_version').fetchone() == (1,)
    SettingsStore(path)
    with closing(sqlite3.connect(path)) as connection:
        assert list(connection.iterdump()) == snapshot


@pytest.mark.parametrize(
    ('key', 'value'),
    [
        ('repo_context.walk_up_roots', '/'),
        ('repo_context.walk_up_roots', ['']),
        ('repo_context.walk_up_roots', ['   ']),
        ('repo_context.walk_up_roots', ['relative/path']),
        ('repo_context.walk_up_roots', ['.']),
        ('repo_context.walk_up_roots', ['./']),
        ('repo_context.walk_up_roots', ['~another-user']),
        ('repo_context.walk_up_roots', ['~another-user/path']),
        ('repo_context.walk_up_roots', ['$HOME/projects']),
        ('repo_context.walk_up_roots', ['/bad\x00path']),
        ('repo_context.walk_up_roots', [42]),
        ('repo_context.walk_up_roots', ['~', 'bad']),
        ('repo_context.autoload_symlink_roots', '/'),
        ('repo_context.autoload_symlink_roots', [1]),
        ('repo_context.autoload_symlink_roots', ['']),
        ('repo_context.autoload_symlink_roots', ['/bad\x00path']),
        ('repo_context.autoload_symlink_roots', ['relative']),
        ('repo_context.autoload_symlink_roots', ['.']),
        ('repo_context.autoload_symlink_roots', ['./']),
        ('repo_context.autoload_symlink_roots', ['~another-user/path']),
        ('repo_context.autoload_symlink_roots', ['/', 'bad']),
        ('repo_context.global_file_paths', '/'),
        ('repo_context.global_file_paths', ['relative/CLAUDE.md']),
        ('repo_context.global_file_paths', ['~another-user/CLAUDE.md']),
        ('repo_context.global_file_paths', ['/bad\x00path']),
        ('workspace.untrusted_paths', ['   ']),
        ('workspace.untrusted_paths', ['bad\x00path']),
    ],
)
def test_invalid_repo_context_boundary_writes_preserve_data(tmp_path: Path, key: str, value: JsonValue) -> None:
    store = SettingsStore(tmp_path / 'config.db')
    store.set('repo_context.walk_up_roots', ['~/projects'])
    store.set('repo_context.autoload_symlink_roots', ['/offline/shared'])
    store.set('repo_context.global_file_paths', ['~/.claude/CLAUDE.md'])
    store.set('model', 'test')
    snapshot = store.path.read_bytes()
    with pytest.raises(ValidationError):
        store.set(key, value)
    assert store.path.read_bytes() == snapshot


@pytest.mark.parametrize('path', ['~', '~/offline mount', '/offline mount'])
def test_repo_context_paths_are_stored_without_requiring_existence(tmp_path: Path, path: str) -> None:
    store = SettingsStore(tmp_path / 'config.db')
    config_command(store, ['set', 'repo_context.walk_up_roots', f'["{path}"]'])
    config_command(store, ['set', 'repo_context.autoload_symlink_roots', f'["{path}"]'])
    config_command(store, ['set', 'repo_context.global_file_paths', f'["{path}"]'])
    settings = SettingsStore(store.path).load()
    assert settings.repo_context_walk_up_roots == [path]
    assert settings.repo_context_autoload_symlink_roots == [path]
    assert settings.repo_context_global_file_paths == [path]
    config_command(store, ['reset', 'repo_context.walk_up_roots'])
    config_command(store, ['reset', 'repo_context.autoload_symlink_roots'])
    config_command(store, ['reset', 'repo_context.global_file_paths'])
    assert store.load().repo_context_walk_up_roots == ['~']
    assert store.load().repo_context_autoload_symlink_roots == []
    assert store.load().repo_context_global_file_paths == list(DEFAULT_GLOBAL_INSTRUCTION_FILES)


def test_worktree_command_setting_validation(tmp_path: Path) -> None:
    key = str((tmp_path / 'repo.git').resolve())
    valid = {key: ['sh', '-c', 'rm -r "$1"', 'clai', '{path}']}
    assert Settings(worktree_remove_commands=valid).worktree_remove_commands == valid
    literal_tokens = {key: ['tool', '{"key": 1}', '{ echo hello; }']}
    assert Settings(worktree_remove_commands=literal_tokens).worktree_remove_commands == literal_tokens
    assert SETTING_FIELDS['worktrees.remove_commands'] == 'worktree_remove_commands'

    invalid_values: list[dict[str, list[str]]] = [
        {'relative': ['command']},
        {key: []},
        {key: ['', 'argument']},
        {key: ['command', '\x00']},
        {key: ['command', '{unknown}']},
        {key: ['command', '--worktree={path}']},
        {key: ['command', '{repo}/scripts']},
        {key: ['command', 'prefix-{branch}']},
    ]
    for value in invalid_values:
        with pytest.raises(ValidationError):
            Settings(worktree_remove_commands=value)


def test_project_cannot_register_worktree_commands(tmp_path: Path) -> None:
    project = tmp_path / PROJECT_FILE
    project.parent.mkdir()
    project.write_text('{"worktree_remove_commands": {"/repo": ["command"]}}')
    with pytest.raises(ValueError, match='user-only'):
        load_project_settings(tmp_path)


def test_keeping_a_worktree_forgets_checkouts_that_are_gone(tmp_path: Path) -> None:
    store = SettingsStore(tmp_path / 'config.db')
    gone, kept, new = tmp_path / 'gone', tmp_path / 'kept', tmp_path / 'new'
    gone.mkdir()
    kept.mkdir()
    store.keep_worktree(gone, checkout='gone')
    store.keep_worktree(kept, checkout='kept')
    gone.rmdir()
    store.keep_worktree(new, checkout='new')
    assert (store.kept_worktree(gone), store.kept_worktree(kept), store.kept_worktree(new)) == (None, 'kept', 'new')


@pytest.mark.skipif(
    os.name == 'nt' or getattr(os, 'geteuid', lambda: 1)() == 0,
    reason='POSIX mode bits must apply to this process.',
)
def test_an_unreadable_kept_worktree_does_not_block_keeping_another(tmp_path: Path) -> None:
    store = SettingsStore(tmp_path / 'config.db')
    locked = tmp_path / 'locked'
    (locked / 'checkout').mkdir(parents=True)
    store.keep_worktree(locked / 'checkout', checkout='old')
    locked.chmod(0)
    try:
        store.keep_worktree(tmp_path / 'new', checkout='new')
    finally:
        locked.chmod(0o755)
    assert store.kept_worktree(tmp_path / 'new') == 'new'


def test_kept_worktrees_preserve_existing_database(tmp_path: Path) -> None:
    """The additive table leaves version-1 settings readable and survives unrelated writes."""
    path = tmp_path / 'config.db'
    with closing(sqlite3.connect(path)) as connection, connection:
        connection.execute('CREATE TABLE settings (key TEXT PRIMARY KEY, value_json TEXT NOT NULL)')
        connection.execute('INSERT INTO settings VALUES (?, ?)', ('model', '"test:model"'))
        connection.execute('PRAGMA user_version = 1')
    store = SettingsStore(path)
    checkout = tmp_path / 'checkout'
    assert store.kept_worktree(checkout) is None
    store.keep_worktree(checkout, checkout='first')
    # Older builds only access the tables they know; they accept the same schema version.
    with closing(sqlite3.connect(path)) as connection, connection:
        assert connection.execute('PRAGMA user_version').fetchone() == (1,)
        connection.execute('INSERT INTO settings VALUES (?, ?)', ('future.setting', '{"kept":true}'))
    reopened = SettingsStore(path)
    assert reopened.load().model == 'test:model'
    assert reopened.kept_worktree(checkout) == 'first'
    reopened.set('display.thinking', False)
    reopened.keep_worktree(checkout, checkout='replacement')
    assert SettingsStore(path).kept_worktree(checkout) == 'replacement'
    with closing(sqlite3.connect(path)) as connection:
        assert connection.execute('SELECT value_json FROM settings WHERE key = ?', ('future.setting',)).fetchone() == (
            '{"kept":true}',
        )


def test_worktree_commands_roundtrip_and_older_reader(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    path = tmp_path / 'config.db'
    store = SettingsStore(path)
    store.set('model', 'test:model')
    store.set('display.thinking', False)
    store.save_plugin(PluginSettings(id='sample', factory='sample:Plugin'))
    store.save_model_settings('test:model', {'temperature': 0.2})
    key = str((tmp_path / 'repo.git').resolve())
    command_map = {key: ['tool', '{path}']}
    config_command(store, ['set', 'worktrees.remove_commands', json.dumps(command_map)])
    assert config_command(SettingsStore(path), ['get', 'worktrees.remove_commands']) == json.dumps(command_map)
    reopened = SettingsStore(path)
    settings = reopened.load()
    assert settings.worktree_remove_commands == command_map
    assert settings.model == 'test:model' and settings.thinking is False
    assert reopened.plugins() == store.plugins()
    assert reopened.model_settings('test:model') == {'temperature': 0.2}
    assert SettingsStore(path).load().worktree_remove_commands == command_map

    older = {name: field for name, field in SETTING_FIELDS.items() if name != 'worktrees.remove_commands'}
    monkeypatch.setattr('pydantic_ai_pax.config.SETTING_FIELDS', older)
    monkeypatch.setattr('pydantic_ai_pax.config.settings_store.SETTING_FIELDS', older)
    old_store = SettingsStore(path)
    assert old_store.load().worktree_remove_commands == {}
    old_store.set('display.thinking', True)
    old_store.reset('display.thinking')
    assert SettingsStore(path).load().worktree_remove_commands == {}
    monkeypatch.setattr('pydantic_ai_pax.config.SETTING_FIELDS', SETTING_FIELDS)
    monkeypatch.setattr('pydantic_ai_pax.config.settings_store.SETTING_FIELDS', SETTING_FIELDS)
    assert SettingsStore(path).load().worktree_remove_commands == command_map


def test_exit_removal_commands_ignore_unrelated_invalid_json(tmp_path: Path) -> None:
    store = SettingsStore(tmp_path / 'config.db')
    commands: dict[str, JsonValue] = {str(tmp_path.resolve()): ['remove', '{path}']}
    store.set('worktrees.remove_commands', commands)
    with closing(sqlite3.connect(store.path)) as connection, connection:
        connection.execute('INSERT INTO settings VALUES (?, ?)', ('display.theme', 'not JSON from another build'))
    assert store.worktree_remove_commands() == commands
    with closing(sqlite3.connect(store.path)) as connection:
        assert connection.execute('SELECT value_json FROM settings WHERE key = ?', ('display.theme',)).fetchone() == (
            'not JSON from another build',
        )


def test_invalid_worktree_command_write_preserves_saved_map(tmp_path: Path) -> None:
    store = SettingsStore(tmp_path / 'config.db')
    key = str((tmp_path / 'repo').resolve())
    original = {key: ['remove', '{path}']}
    json_values: TypeAdapter[JsonValue] = TypeAdapter(JsonValue)
    store.set('worktrees.remove_commands', json_values.validate_python(original))
    for invalid in ({key: ['bad', '\x00']}, {'/bad\x00key': ['bad']}):
        with pytest.raises(ValidationError):
            store.set('worktrees.remove_commands', json_values.validate_python(invalid))
        assert SettingsStore(store.path).load().worktree_remove_commands == original


@pytest.mark.parametrize('alias_kind', ['symlink', 'trailing-slash'])
def test_worktree_commands_reject_duplicate_repository_keys(tmp_path: Path, alias_kind: str) -> None:
    directory = tmp_path / 'repo.git'
    directory.mkdir()
    if alias_kind == 'symlink':
        link = tmp_path / 'alias.git'
        link.symlink_to(directory, target_is_directory=True)
        alias = str(link)
    else:
        alias = str(directory) + '/'
    commands: dict[str, JsonValue] = {str(directory): ['first'], alias: ['second']}
    store = SettingsStore(tmp_path / 'config.db')
    store.set('worktrees.remove_commands', {str(directory): ['original']})
    with pytest.raises(ValidationError, match='resolve to the same directory') as error:
        store.set('worktrees.remove_commands', commands)
    assert repr(str(directory)) in str(error.value)
    assert repr(alias) in str(error.value)
    assert store.worktree_remove_commands() == {str(directory.resolve()): ['original']}


def test_worktree_command_symlink_key_is_canonical_and_menu_is_json(tmp_path: Path) -> None:
    target = tmp_path / 'repo.git'
    target.mkdir()
    alias = tmp_path / 'alias.git'
    alias.symlink_to(target, target_is_directory=True)
    settings = Settings(worktree_remove_commands={str(alias): ['remove']})
    assert settings.worktree_remove_commands == {str(target.resolve()): ['remove']}
    store = SettingsStore(tmp_path / 'config.db')
    context = CommandContext(settings=Settings(), store=store, apply_setting=lambda key, settings: None)
    source = SettingsSource(context)
    row = next(row for row in source.rows() if row.key == 'worktrees.remove_commands')
    assert source.current(row) == '{}'
    assert row.default == '{}'
    assert 'absolute Git common directory' in row.description
    assert 'confirmed removal on exit' in row.description.lower()
    assert source.problem(row, '{"/repo": ["remove"]}') is None
    assert context.set_setting(['worktrees.remove_commands', '{"/repo": ["remove"]}']).startswith('Saved')
    assert source.current(row) == '{"/repo": ["remove"]}'
    context.reset_setting('worktrees.remove_commands')
    assert source.current(row) == '{}'


def test_database_from_before_folder_trust_keeps_its_settings_and_trusts_nothing(tmp_path: Path) -> None:
    """A database an older build wrote has no `workspace_trust` table: it gains an empty one, and keeps the rest."""
    path = tmp_path / 'config.db'
    with closing(sqlite3.connect(path)) as connection, connection:
        connection.execute('PRAGMA user_version = 1')
        connection.execute('CREATE TABLE settings (key TEXT PRIMARY KEY, value_json TEXT NOT NULL)')
        connection.execute('INSERT INTO settings VALUES (?, ?)', ('model', '"test"'))
        connection.execute('INSERT INTO settings VALUES (?, ?)', ('future.setting', '1'))
    store = SettingsStore(path)
    assert store.workspace_trust(tmp_path) is None
    store.set_workspace_trust(tmp_path, trusted=True)
    assert not store.deferred_plugins('chat')
    store.defer_plugin('chat', 'greeter')
    reopened = SettingsStore(path)
    assert reopened.deferred_plugins('chat') == {'greeter'}
    reopened.delete_plugin('greeter')
    assert not store.deferred_plugins('chat')
    assert reopened.workspace_trust(tmp_path) is True
    assert reopened.overrides() == {'model': 'test'}
    with closing(sqlite3.connect(path)) as connection:
        assert connection.execute("SELECT value_json FROM settings WHERE key = 'future.setting'").fetchone() == ('1',)
        assert connection.execute('PRAGMA user_version').fetchone() == (1,)


def test_database_from_before_one_time_notices_keeps_its_settings(tmp_path: Path) -> None:
    """A database an older build wrote has no `shown_notices` table: it gains an empty one and keeps the rest.

    Not a VCR test: opening a SQLite database makes no provider request.
    """
    path = tmp_path / 'config.db'
    with closing(sqlite3.connect(path)) as connection, connection:
        connection.execute('PRAGMA user_version = 1')
        connection.execute('CREATE TABLE settings (key TEXT PRIMARY KEY, value_json TEXT NOT NULL)')
        connection.execute('INSERT INTO settings VALUES (?, ?)', ('model', '"test"'))
        connection.execute('INSERT INTO settings VALUES (?, ?)', ('future.setting', '1'))
    store = SettingsStore(path)
    assert store.first_notice('persistent-reasoning')
    assert not SettingsStore(path).first_notice('persistent-reasoning')
    assert store.overrides() == {'model': 'test'}
    with closing(sqlite3.connect(path)) as connection:
        assert connection.execute("SELECT value_json FROM settings WHERE key = 'future.setting'").fetchone() == ('1',)
        assert connection.execute('PRAGMA user_version').fetchone() == (1,)


def test_older_builds_ignore_a_saved_persistent_reasoning_setting(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A build without the setting reads the rest of the row, and its edits keep the setting saved.

    Not a VCR test: reading and saving model settings makes no provider request.
    """

    class LegacyForm(BaseModel):
        model_config = ConfigDict(extra='forbid', strict=True)
        max_tokens: int | None = None

    monkeypatch.setattr(model_settings, 'ModelSettingsForm', LegacyForm)
    monkeypatch.setattr(model_menu, 'ModelSettingsForm', LegacyForm)

    def validate_nothing(*, model: str, form: LegacyForm) -> None:
        pass

    monkeypatch.setattr(model_menu, 'validate_model_options', validate_nothing)
    store = SettingsStore(tmp_path / 'config.db')
    model = 'openai:gpt-6.3-astra'
    store.save_model_settings(model, {'openai_persistent_reasoning': False, 'max_tokens': 100})
    assert model_settings_from_json(store.model_settings(model)).model_dump(exclude_none=True) == {'max_tokens': 100}
    source = ModelSettingsSource(store, model)
    row = FieldMenu(source).row_for('max_tokens')
    assert row is not None
    assert source.apply(row, '200').startswith('Saved')
    assert store.model_settings(model) == {'openai_persistent_reasoning': False, 'max_tokens': 200}


def test_input_preferences_roundtrip_and_unknown_settings_survive(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    store = SettingsStore(tmp_path / 'settings.db')
    store.set('display.thinking', False)
    previous = store.overrides()
    assert previous == {'display.thinking': False}
    assert store.load().input_bindings == InputBindings()
    assert store.load().busy_delivery == 'next-checkpoint', 'busy prompts steer by default'
    assert store.load().question_placement == 'picker'
    assert store.load().keyboard_labels == 'neutral', 'a store saved before input settings existed loads'
    store.set('input.busy_delivery', 'after-turn')
    store.set('input.questions', 'composer')
    store.set('input.keyboard_labels', 'mac')
    store.set('input.question_submit', 'answer')
    store.set('input.bindings', {'send': 'ctrl-s', 'steer': 'alt-enter', 'newline': 'shift-enter'})
    reopened = SettingsStore(store.path)
    assert reopened.load().keyboard_labels == 'mac'
    assert reopened.load().question_submit == 'answer'
    assert reopened.load().busy_delivery == 'after-turn', 'a saved after-turn outlives the new default'
    assert reopened.load().question_placement == 'composer'
    assert reopened.load().input_bindings == InputBindings(
        send='ctrl-s', steer='alt-enter', newline='shift-enter', question='f2', queue='f4'
    )
    store.set(
        'input.bindings',
        {'send': 'ctrl-s', 'steer': 'alt-enter', 'newline': 'shift-enter', 'question': 'alt-a', 'queue': 'ctrl-t'},
    )
    assert SettingsStore(store.path).load().input_bindings == InputBindings(
        send='ctrl-s', steer='alt-enter', newline='shift-enter', question='alt-a', queue='ctrl-t'
    )
    reopened = SettingsStore(store.path)
    saved = reopened.overrides()
    with pytest.raises(ValidationError, match='collide'):
        reopened.set('input.bindings', {'send': 'enter', 'newline': 'ctrl-enter'})
    assert reopened.overrides() == saved
    # An older build knows none of these names but must preserve their stored values.
    older = {key: field for key, field in SETTING_FIELDS.items() if not key.startswith('input.')}
    with monkeypatch.context() as build:
        build.setattr('pydantic_ai_pax.config.SETTING_FIELDS', older)
        build.setattr('pydantic_ai_pax.config.settings_store.SETTING_FIELDS', older)
        older_store = SettingsStore(store.path)
        assert older_store.overrides() == previous
        older_store.set('display.thinking', True)
        older_store.reset('display.thinking')
        assert older_store.overrides() == {}
    inputs = {key: value for key, value in saved.items() if key.startswith('input.')}
    assert len(inputs) == 5
    assert SettingsStore(store.path).overrides() == inputs


def test_acp_sub_agents_setting_defaults_false_and_survives_older_builds(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    store = SettingsStore(tmp_path / 'config.db')
    assert store.load().acp_sub_agents is False
    store.set('acp.sub_agents', True)
    assert SettingsStore(store.path).load().acp_sub_agents is True

    older = {key: field for key, field in SETTING_FIELDS.items() if key != 'acp.sub_agents'}
    with monkeypatch.context() as build:
        build.setattr('pydantic_ai_pax.config.SETTING_FIELDS', older)
        build.setattr('pydantic_ai_pax.config.settings_store.SETTING_FIELDS', older)
        older_store = SettingsStore(store.path)
        assert older_store.overrides() == {}
        older_store.set('display.thinking', False)
        older_store.reset('display.thinking')
    assert SettingsStore(store.path).overrides() == {'acp.sub_agents': True}


async def test_extended_input_bindings_stay_compatible_with_v278_and_future_builds(tmp_path: Path) -> None:
    """Saving question/queue or new keys keeps `input.bindings` valid for v2.78/v2.79 and tolerates future fields."""
    legacy_keys = {
        'enter',
        'alt-enter',
        'shift-enter',
        'super-enter',
        'alt-shift-enter',
        'super-shift-enter',
        'ctrl-s',
        'alt-s',
        'alt-n',
        'f3',
    }
    legacy_aliases = {
        'ctrl-m': 'enter',
        'ctrl-enter': 'enter',
        'ctrl-shift-enter': 'enter',
        'option-enter': 'alt-enter',
        'cmd-enter': 'super-enter',
    }

    class LegacyInputBindings(BaseModel):
        """Exact `InputBindings` schema shipped in v2.78.0 / v2.79.0."""

        model_config = ConfigDict(extra='forbid', frozen=True, strict=True)
        send: str = 'enter'
        steer: str = 'alt-enter'
        newline: str = 'shift-enter'

        @model_validator(mode='after')
        def distinct_actions(self) -> 'LegacyInputBindings':
            keys = tuple(legacy_aliases.get(k.lower(), k.lower()) for k in (self.send, self.steer, self.newline))
            assert all(k in legacy_keys for k in keys) and len(set(keys)) == len(keys)
            return self

    def load_as_v278(path: Path) -> LegacyInputBindings:
        with closing(sqlite3.connect(path)) as connection:
            row = connection.execute("SELECT value_json FROM settings WHERE key = 'input.bindings'").fetchone()
        return LegacyInputBindings.model_validate_json(row[0]) if row is not None else LegacyInputBindings()

    store = SettingsStore(tmp_path / 'settings.db')
    context = CommandContext(settings=store.load(), store=store, apply_setting=lambda key, settings: None)
    menu = input_menu(context, start_test=lambda: None)

    # Rebinding send via `/input` keeps the database clean for v2.78/v2.79 without writing a companion row.
    await menu.actions['send'](ScriptedDialogs([Pick(value='ctrl-s')]))
    assert load_as_v278(store.path) == LegacyInputBindings(send='ctrl-s')
    assert SettingsStore(store.path).load().input_bindings == InputBindings(send='ctrl-s')

    # Rebinding question/queue via `/input` keeps `input.bindings` v2.78-safe while restoring all five keys here.
    await menu.actions['question'](ScriptedDialogs([Pick(value='alt-a')]))
    await menu.actions['queue'](ScriptedDialogs([Pick(value='ctrl-t')]))
    assert load_as_v278(store.path) == LegacyInputBindings(send='ctrl-s')
    assert SettingsStore(store.path).load().input_bindings == InputBindings(
        send='ctrl-s', question='alt-a', queue='ctrl-t'
    )
    with closing(sqlite3.connect(store.path)) as connection:
        assert connection.execute(
            "SELECT key FROM settings WHERE key LIKE 'input.bindings%' ORDER BY key"
        ).fetchall() == [
            ('input.bindings',),
            ('input.bindings.v2',),
        ]

    # Saving legacy-only bindings deletes an existing companion row instead of leaving stale `.v2` overrides behind.
    store.set('input.bindings', {'send': 'ctrl-s', 'steer': 'alt-enter', 'newline': 'shift-enter'})
    with closing(sqlite3.connect(store.path)) as connection:
        assert connection.execute(
            "SELECT key FROM settings WHERE key LIKE 'input.bindings%' ORDER BY key"
        ).fetchall() == [
            ('input.bindings',),
        ]
    assert SettingsStore(store.path).load().input_bindings == InputBindings(send='ctrl-s')

    # Binding send to a new key (`ctrl-t`) and newline to `enter` (which collides with v2.78's default send)
    # must omit both from the legacy row so v2.78 does not crash on collision, while this build restores all five.
    store.set('input.bindings', {'send': 'ctrl-t', 'newline': 'enter', 'question': 'alt-a', 'queue': 'alt-q'})
    assert load_as_v278(store.path) == LegacyInputBindings(steer='alt-enter')
    assert SettingsStore(store.path).load().input_bindings == InputBindings(
        send='ctrl-t', steer='alt-enter', newline='enter', question='alt-a', queue='alt-q'
    )

    # Cascading two-hop eviction: omitting send (`ctrl-t`) defaults send to `enter`, evicting newline (`enter`),
    # whose default `shift-enter` then evicts steer (`shift-enter`) so v2.78 sees no collision.
    store.set('input.bindings', {'send': 'ctrl-t', 'steer': 'shift-enter', 'newline': 'enter'})
    assert load_as_v278(store.path) == LegacyInputBindings()
    assert SettingsStore(store.path).load().input_bindings == InputBindings(
        send='ctrl-t', steer='shift-enter', newline='enter'
    )

    # Resetting `input.bindings` clears both the legacy row and the companion row.
    store.reset('input.bindings')
    assert store.overrides() == {}
    assert load_as_v278(store.path) == LegacyInputBindings()
    with closing(sqlite3.connect(store.path)) as connection:
        assert connection.execute("SELECT key FROM settings WHERE key LIKE 'input.bindings%'").fetchall() == []

    # An older build resetting `input.bindings` deletes only the main row; ignore the stale companion row.
    with closing(sqlite3.connect(store.path)) as connection, connection:
        connection.execute(
            "INSERT INTO settings VALUES ('input.bindings.v2', ?)",
            ('{"question": "alt-a", "queue": "alt-q"}',),
        )
    assert store.overrides() == {}
    assert SettingsStore(store.path).load().input_bindings == InputBindings()

    # An older build editing `input.bindings` wins over stale legacy keys in `.v2`, while `.v2` question/queue survive.
    with closing(sqlite3.connect(store.path)) as connection, connection:
        connection.execute('DELETE FROM settings')
        connection.execute(
            "INSERT INTO settings VALUES ('input.bindings', ?)",
            ('{"send": "f3", "steer": "alt-enter", "newline": "shift-enter"}',),
        )
        connection.execute(
            "INSERT INTO settings VALUES ('input.bindings.v2', ?)",
            ('{"send": "ctrl-t", "question": "alt-a", "queue": "alt-q"}',),
        )
    assert SettingsStore(store.path).load().input_bindings == InputBindings(
        send='f3', steer='alt-enter', newline='shift-enter', question='alt-a', queue='alt-q'
    )

    # A future build saving unknown action names, unknown keys, or cross-version collisions loads gracefully here.
    with closing(sqlite3.connect(store.path)) as connection, connection:
        connection.execute('DELETE FROM settings')
        connection.execute(
            "INSERT INTO settings VALUES ('input.bindings', ?)",
            ('{"send": "f3"}',),
        )
        connection.execute(
            "INSERT INTO settings VALUES ('input.bindings.v2', ?)",
            ('{"question": "f3", "queue": "f9", "future_action": "alt-p"}',),
        )
    assert SettingsStore(store.path).load().input_bindings == InputBindings(send='f3')

    # Known actions with non-string types still fail strict validation rather than falling back silently.
    with closing(sqlite3.connect(store.path)) as connection, connection:
        connection.execute('DELETE FROM settings')
        connection.execute(
            "INSERT INTO settings VALUES ('input.bindings', ?)",
            ('{"steer": 123}',),
        )
    with pytest.raises(ValidationError):
        SettingsStore(store.path).load()

    # Dropping an unknown future key back to its default resolves any collision with another explicit action.
    with closing(sqlite3.connect(store.path)) as connection, connection:
        connection.execute('DELETE FROM settings')
        connection.execute(
            "INSERT INTO settings VALUES ('input.bindings', ?)",
            ('{"send": "alt-enter"}',),
        )
        connection.execute(
            "INSERT INTO settings VALUES ('input.bindings.v2', ?)",
            ('{"steer": "f9"}',),
        )
    assert SettingsStore(store.path).load().input_bindings == InputBindings()


@pytest.mark.parametrize('supported', [True, False], ids=['this-build', 'build-without-stale-files'])
async def test_saved_report_stale_files_loads_in_builds_with_and_without_the_feature(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, supported: bool
) -> None:
    """A `coder` saved before `report_stale_files` existed has it off; a menu save tags it for older builds."""
    from pydantic_ai_pax.builtin_plugins.coder import CoderSource

    store = SettingsStore(tmp_path / 'settings.db')
    with closing(sqlite3.connect(store.path)) as connection, connection:
        connection.execute(
            'INSERT INTO plugins VALUES (?, ?)',
            (
                'coder',
                '{"id": "coder", "factory": "pydantic_clai2.builtin_plugins.coder", "enabled": true, '
                '"settings": {"repo_context": false, "skill_folders": []}}',
            ),
        )

    def loader() -> PluginLoader[None]:
        return PluginLoader(
            store=store,
            console=Console(file=io.StringIO(), width=200),
            commands=Commands(),
            session_start=lambda: SessionStart(agent=Agent(TestModel())),
        )

    first = loader()
    await first.load_all()
    [entry] = [entry for entry in first.entries() if entry.name == 'coder']
    assert entry.loaded is not None
    assert entry.loaded.plugin.host.settings(CoderSettings).report_stale_files is False
    source = CoderSource(entry.loaded.plugin.host)
    source.apply(next(row for row in source.rows() if row.key == 'report_stale_files'), 'true')
    await first.close('exit')
    requirements = store.plugin_requirements('coder')
    assert isinstance(requirements, dict) and requirements['report_stale_files'] == ['coder-report-stale-files']

    if not supported:
        monkeypatch.setattr(features, 'SUPPORTED_FEATURES', features.SUPPORTED_FEATURES - {'coder-report-stale-files'})
    saved = store.plugins()
    second = loader()
    await second.load_all()
    [entry] = [entry for entry in second.entries() if entry.name == 'coder']
    assert entry.loaded is not None
    assert entry.loaded.plugin.host.settings(CoderSettings).report_stale_files is supported
    assert entry.ignored == (
        None
        if supported
        else 'coder: ignored saved report_stale_files (needs coder-report-stale-files); using defaults.'
    )
    assert store.plugins() == saved
    await second.close('exit')


def test_legacy_model_label_edits_preserve_saved_overrides(tmp_path: Path) -> None:
    """Not a VCR test: settings persistence and validation make no model request."""
    path = tmp_path / 'config.db'
    with closing(sqlite3.connect(path)) as connection, connection:
        connection.execute('CREATE TABLE models (name TEXT PRIMARY KEY)')
        connection.execute('CREATE TABLE model_settings (model TEXT PRIMARY KEY, settings_json TEXT NOT NULL)')
        connection.execute('INSERT INTO models VALUES (?)', ('openai:deployment',))
        connection.execute(
            'INSERT INTO model_settings VALUES (?, ?)',
            (
                'openai:deployment',
                '{"max_tokens":64,"api_key":"WORK","custom_params":{"extra_body.flag":true},"future_native":"keep"}',
            ),
        )
        connection.execute('PRAGMA user_version = 1')
    store = SettingsStore(path)
    source = ModelSettingsSource(store, 'openai:deployment')
    rows = {row.key: row for row in source.rows()}
    assert source.current(rows['display_name']) == ''
    source.apply(rows['display_name'], 'Work')
    source.apply(rows['max_tokens'], '128')
    assert store.model_settings('openai:deployment')['display_name'] == 'Work'
    source.reset(rows['display_name'])
    reopened = SettingsStore(path)
    assert 'openai:deployment' in reopened.models()
    assert reopened.model_settings('openai:deployment') == {
        'max_tokens': 128,
        'api_key': 'WORK',
        'custom_params': {'extra_body.flag': True},
        'future_native': 'keep',
    }
    assert SettingsStore(path).model_settings('openai:deployment') == reopened.model_settings('openai:deployment')
    # Downgrade direction: a labelled row's `display_name` never reaches a request, and a
    # non-label edit preserves it (with the unknown future key) for an older build to read.
    source.apply(rows['display_name'], 'Work')
    requested = model_settings_from_json(store.model_settings('openai:deployment')).model_dump(exclude_none=True)
    assert 'display_name' not in requested
    assert requested['max_tokens'] == 128
    source.apply(rows['max_tokens'], '256')
    downgraded = SettingsStore(path).model_settings('openai:deployment')
    assert downgraded['display_name'] == 'Work'
    assert downgraded['future_native'] == 'keep'
    assert downgraded['max_tokens'] == 256


def test_settings_store_creates_owner_only_directory_and_database(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Not a VCR test: settings persistence and validation make no model request."""
    path = tmp_path / 'nested' / 'pax' / 'config.db'
    real_connect = sqlite3.connect
    checked = False

    def connect(database: Path, *, timeout: float = 5.0) -> sqlite3.Connection:
        nonlocal checked
        if not checked:
            checked = True
            assert database == path
            if os.name != 'nt':  # pragma: no branch
                assert path.is_file() and path.stat().st_size == 0
                assert path.parent.stat().st_mode & 0o777 == 0o700
                assert path.stat().st_mode & 0o777 == 0o600
        return real_connect(database, timeout=timeout)

    monkeypatch.setattr(settings_store.sqlite3, 'connect', connect)
    previous_umask = os.umask(0o022)
    try:
        store = SettingsStore(path)
    finally:
        os.umask(previous_umask)
    assert checked
    assert store.load() == Settings()
    if os.name != 'nt':  # pragma: no branch
        assert path.parent.stat().st_mode & 0o777 == 0o700
        assert path.stat().st_mode & 0o777 == 0o600


def test_settings_store_tightens_existing_permissions_without_losing_data(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    store = SettingsStore()
    path = store.path
    store.set('model', 'test')
    store.save_model_settings('test', {'max_tokens': 64})
    path.parent.chmod(0o755)
    path.chmod(0o644)

    with monkeypatch.context() as patch:
        patch.setattr(settings_store.os, 'close', None)
        reopened = SettingsStore()
    assert reopened.load().model == 'test'
    assert reopened.model_settings('test') == {'max_tokens': 64}
    if os.name != 'nt':  # pragma: no branch
        assert path.parent.stat().st_mode & 0o777 == 0o700
        assert path.stat().st_mode & 0o777 == 0o600


def test_settings_store_preserves_existing_custom_database_permissions(tmp_path: Path) -> None:
    shared = tmp_path / 'shared'
    shared.mkdir(mode=0o755)
    shared.chmod(0o755)
    path = shared / 'config.db'
    previous_umask = os.umask(0o022)
    try:
        store = SettingsStore(path)
    finally:
        os.umask(previous_umask)
    store.set('model', 'test')
    if os.name != 'nt':  # pragma: no branch
        assert shared.stat().st_mode & 0o777 == 0o755
        assert path.stat().st_mode & 0o777 == 0o600

    path.chmod(0o644)
    reopened = SettingsStore(path)
    assert reopened.load().model == 'test'
    if os.name != 'nt':  # pragma: no branch
        assert shared.stat().st_mode & 0o777 == 0o755
        assert path.stat().st_mode & 0o777 == 0o644


def test_settings_store_uses_sqlite_creation_without_chmod_on_windows(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = tmp_path / 'windows' / 'config.db'
    existed_before_connect: list[bool] = []
    real_connect = sqlite3.connect

    def connect(database: Path, *, timeout: float = 5.0) -> sqlite3.Connection:
        existed_before_connect.append(path.exists())
        return real_connect(database, timeout=timeout)

    with monkeypatch.context() as patch:
        patch.setattr(os, 'name', 'nt')
        patch.setattr(Path, 'chmod', None)
        patch.setattr(settings_store.sqlite3, 'connect', connect)
        store = SettingsStore(path)
    assert existed_before_connect == [False]
    assert store.load() == Settings()


@pytest.mark.parametrize('name', ['notion', 'pylon'])
@pytest.mark.parametrize(('saved', 'read_only'), [({'read_only': False}, False), ({}, True)])
def test_saved_read_only_choice_survives_the_read_only_default(
    tmp_path: Path, name: str, saved: dict[str, JsonValue], read_only: bool
) -> None:
    """Declarations saved before tools defaulted to read-only keep an explicit `read_only: false`.

    Not a VCR test: settings persistence and validation make no model request.
    """
    store = SettingsStore(tmp_path / 'config.db')
    store.save_plugin(
        PluginSettings(id=name, factory=f'pydantic_ai_pax.builtin_plugins.{name}', enabled=True, settings=saved)
    )
    [stored] = store.plugins()
    settings = PluginHost[None](name=name, console=Console(), settings=stored.settings).settings(
        NotionSettings if name == 'notion' else PylonSettings
    )
    assert settings.read_only is read_only
