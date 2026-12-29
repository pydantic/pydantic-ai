"""Feature tags on saved plugin settings: other builds' settings are ignored, never misapplied."""

import io
import logging
import sqlite3
import sys
import types
from collections.abc import Sequence
from contextlib import closing
from pathlib import Path
from typing import Generic, TypeVar, cast

import pytest
from pydantic import BaseModel, Field, JsonValue
from rich.console import Console
from termflow.tui import MenuItem

from pydantic_ai import Agent
from pydantic_ai.capabilities import AbstractCapability, AgentCapability, Capability, Hooks
from pydantic_ai.exceptions import UserError
from pydantic_ai.models.test import TestModel
from pydantic_ai_harness.sub_agents import SubAgents
from pydantic_ai_pax.app import DEFAULT_PLUGINS
from pydantic_ai_pax.builtin_plugins.aoe import AoePlugin
from pydantic_ai_pax.builtin_plugins.ask_user_menu import AskUserPlugin
from pydantic_ai_pax.builtin_plugins.coder import CoderPlugin
from pydantic_ai_pax.builtin_plugins.compaction import CompactionPlugin
from pydantic_ai_pax.builtin_plugins.logfire import LogfirePlugin
from pydantic_ai_pax.builtin_plugins.repo_context import RepoContextPlugin
from pydantic_ai_pax.builtin_plugins.terminal_status import (
    OSC_SETTINGS_FEATURE,
    TerminalStatusPlugin,
    TerminalStatusSettings,
)
from pydantic_ai_pax.commands import Commands
from pydantic_ai_pax.config import PluginSettings, features
from pydantic_ai_pax.config.features import check_feature_name
from pydantic_ai_pax.config.plugin_requirements import (
    UNREADABLE,
    Requirements,
    apply_requirements,
    declared_requirements,
    ignored_notice,
    merged_requirements,
    stored_requirements,
    withheld,
)
from pydantic_ai_pax.config.project_settings import ProjectSettings
from pydantic_ai_pax.config.settings_store import SettingsStore
from pydantic_ai_pax.plugins import Plugin, PluginHost, SessionStart, TurnStart
from pydantic_ai_pax.plugins.loader import PluginLoader
from pydantic_ai_pax.runtime.capability_guard import CapabilitySetupError
from pydantic_ai_pax.runtime.session import Session
from pydantic_ai_pax.runtime.session_runtime import SessionRuntime, create_shell
from pydantic_ai_pax.ui.menus.plugin_menu import PluginMenu

FANCY = """
from pydantic import BaseModel
from pydantic_ai_pax.plugins import Plugin, PluginHost
from pydantic_ai_pax.plugins.menus import ActionFieldSource, SettingsMenu

SEEN = []


class Settings(BaseModel):
    mode: str = 'plain'
    color: str = 'blue'


class Fancy(Plugin[Settings]):
    @classmethod
    def from_host(cls, host):
        return cls(host, host.settings(Settings, requires={'mode': ['fancy-mode']}))

    def __init__(self, host, settings):
        super().__init__(host, settings)
        SEEN.append(settings.model_dump())
        host.console.print(f'mode={settings.mode} color={settings.color}')

    def settings_menu(self):
        return SettingsMenu(source=FancySource())

    async def _configure(self):
        # Stands in for the user choosing a colour in the menu, which needs a terminal.
        self.host.save_settings(self.settings.model_copy(update={'color': 'green'}))
        return 'saved'


class FancySource(ActionFieldSource):
    title = 'Fancy'

    def rows(self):
        return ()

    def current(self, row):
        return ''
"""


def tags(store: SettingsStore, plugin_id: str) -> JsonValue | None:
    return store.plugin_requirements(plugin_id)


def save_raw(store: SettingsStore, plugin_id: str, declaration: str, requirements: str | None) -> None:
    """Rows written as another build would, not through today's models."""
    with closing(sqlite3.connect(store.path)) as connection, connection:
        connection.execute('INSERT OR REPLACE INTO plugins VALUES (?, ?)', (plugin_id, declaration))
        if requirements is not None:
            connection.execute('INSERT OR REPLACE INTO plugin_requirements VALUES (?, ?)', (plugin_id, requirements))


class Harness:
    def __init__(self, tmp_path: Path, *, builtin: tuple[PluginSettings, ...] = ()) -> None:
        self.store = SettingsStore(tmp_path / 'config.db')
        self.store.plugins_dir.mkdir(exist_ok=True)
        (self.store.plugins_dir / 'fancy.py').write_text(FANCY)
        self.output = io.StringIO()
        self.loader: PluginLoader[None] = PluginLoader(
            store=self.store,
            console=Console(file=self.output, width=200),
            commands=Commands(),
            session_start=lambda: SessionStart(agent=Agent(TestModel())),
            builtin=builtin,
        )

    @property
    def text(self) -> str:
        return self.output.getvalue()

    def fancy(self, settings: str, requirements: str | None) -> None:
        path = self.store.plugins_dir / 'fancy.py'
        declaration = f'{{"id": "fancy", "factory": "fancy", "path": "{path}", "settings": {settings}}}'
        save_raw(self.store, 'fancy', declaration, requirements)


def test_feature_names_are_hyphenated_lowercase_words() -> None:
    assert check_feature_name('stock-bound-delegation') == 'stock-bound-delegation'
    for bad in ('Stock', 'two  words', 'trailing-', '-leading', 'under_score', '', UNREADABLE):
        with pytest.raises(ValueError, match='lowercase words joined by hyphens'):
            check_feature_name(bad)


def test_declarations_are_validated() -> None:
    assert declared_requirements({'sub_agents': ['stock-bound-delegation']}) == {
        'sub_agents': frozenset({'stock-bound-delegation'})
    }
    with pytest.raises(ValueError, match='lists no required features'):
        declared_requirements({'sub_agents': []})
    with pytest.raises(ValueError, match='lowercase words'):
        declared_requirements({'sub_agents': ['Bad Name']})


def test_stored_rows_are_read_safely() -> None:
    settings: dict[str, JsonValue] = {'a': 1, 'b': 2, 'c': 3}
    assert stored_requirements(None, settings) == {}
    assert stored_requirements({'a': ['x'], 'b': 'x', 'gone': ['y'], 'c': []}, settings) == {
        'a': frozenset({'x'}),
        'b': frozenset({UNREADABLE}),
        'c': frozenset(),
    }
    assert stored_requirements('not json', {'a': 1}) == {'a': frozenset({UNREADABLE})}


def test_unsupported_settings_fall_back_to_defaults_only() -> None:
    settings: dict[str, JsonValue] = {'shipped': 1, 'plugin': 2, 'kept': 3}
    requirements = {
        'shipped': frozenset({'missing'}),
        'plugin': frozenset({'missing', 'present'}),
        'kept': frozenset({'present'}),
        'absent': frozenset({'missing'}),
    }
    applied = apply_requirements(settings, requirements, defaults={'shipped': 0}, supported=frozenset({'present'}))
    assert applied.settings == {'shipped': 0, 'kept': 3}
    assert applied.ignored == {'shipped': frozenset({'missing'}), 'plugin': frozenset({'missing'})}
    assert withheld(settings, {'plugin': frozenset({'unknown-feature'})}) == {'plugin': 2}
    assert ignored_notice('coder', {'sub_agents': frozenset({'stock-bound-delegation'})}) == (
        'coder: ignored saved sub_agents (needs stock-bound-delegation); using defaults.'
    )


def test_tags_survive_writers_that_do_not_change_the_value() -> None:
    old: dict[str, JsonValue] = {'same': True, 'changed': True, 'odd': 1, 'untagged': 0}
    new: dict[str, JsonValue] = {'same': True, 'changed': False, 'odd': 1, 'untagged': 0, 'added': 5}
    row = merged_requirements(
        old_settings=old,
        old_row={'same': ['old-feature'], 'changed': ['old-feature'], 'odd': {'future': 'format'}},
        new_settings=new,
        declared={'same': frozenset({'new-feature'}), 'added': frozenset({'new-feature'})},
    )
    assert row == {
        'same': ['new-feature', 'old-feature'],
        'odd': {'future': 'format'},
        'added': ['new-feature'],
    }
    # A stored `null` entry stays unreadable rather than counting as untagged.
    nulled = merged_requirements(old_settings=old, old_row={'same': None}, new_settings=new, declared={})
    assert nulled == {'same': [UNREADABLE]}
    unreadable = merged_requirements(old_settings=old, old_row='garbage', new_settings=new, declared={})
    assert unreadable == {'same': [UNREADABLE], 'odd': [UNREADABLE], 'untagged': [UNREADABLE]}
    assert merged_requirements(old_settings={}, old_row=None, new_settings=new, declared={}) == {}


BAD_TAGS = """
from pydantic import BaseModel
from pydantic_ai_pax.plugins import Plugin


class Settings(BaseModel):
    mode: str = 'plain'


class BadTags(Plugin[Settings]):
    @classmethod
    def from_host(cls, host):
        return cls(host, host.settings(Settings, requires={'mode': ['Not A Name']}))
"""


async def test_rejected_declaration_leaves_stored_data_intact(tmp_path: Path) -> None:
    harness = Harness(tmp_path)
    (harness.store.plugins_dir / 'fancy.py').write_text(BAD_TAGS)
    harness.fancy('{"mode": "fancy"}', '{"mode": ["fancy-mode"]}')
    snapshot = harness.store.path.read_bytes()
    await harness.loader.load_all()
    assert "Plugin 'fancy': ValueError: Feature name 'Not A Name'" in harness.text
    assert harness.store.path.read_bytes() == snapshot


def test_store_keeps_tags_beside_declarations(tmp_path: Path) -> None:
    store = SettingsStore(tmp_path / 'config.db')
    plugin = PluginSettings(id='p', factory='p', settings={'mode': 'fancy', 'color': 'red'})
    store.save_plugin(plugin, requires={'mode': frozenset({'fancy-mode'})})
    assert tags(store, 'p') == {'mode': ['fancy-mode']}
    # A build that knows nothing of the feature saves an unchanged value: the tag stays.
    store.save_plugin(plugin.model_copy(update={'enabled': False}))
    assert tags(store, 'p') == {'mode': ['fancy-mode']}
    # The declaration itself never carries tags, so older builds still validate it.
    with closing(sqlite3.connect(store.path)) as connection:
        assert PluginSettings.model_validate_json(connection.execute('SELECT declaration FROM plugins').fetchone()[0])
    store.save_plugin(plugin.model_copy(update={'settings': {'mode': 'plain'}}))
    assert tags(store, 'p') is None
    store.save_plugin(plugin, requires={'mode': frozenset({'fancy-mode'})})
    store.delete_plugin('p')
    assert tags(store, 'p') is None and store.plugins() == []


def test_replacing_the_factory_drops_the_old_plugins_tags(tmp_path: Path) -> None:
    store = SettingsStore(tmp_path / 'config.db')
    store.save_plugin(
        PluginSettings(id='p', factory='old', settings={'mode': 'fancy'}), requires={'mode': frozenset({'old-only'})}
    )
    store.save_plugin(PluginSettings(id='p', factory='new', settings={'mode': 'fancy'}))
    assert tags(store, 'p') is None


@pytest.mark.parametrize('plugin_id', ['p', 'observability'])
def test_learned_requirements_keep_current_settings_and_removed_plugins(tmp_path: Path, plugin_id: str) -> None:
    store = SettingsStore(tmp_path / 'config.db')
    other = SettingsStore(store.path)
    original = PluginSettings(id=plugin_id, factory='p', settings={'mode': 'plain', 'future': True})
    store.save_plugin(original)
    current = original.model_copy(update={'settings': {'mode': 'custom', 'future': True}, 'enabled': False})
    other.save_plugin(current, requires={'future': frozenset({'future-feature'})})

    store.update_plugin_requirements(original, requires={'mode': frozenset({'fancy-mode'})})

    assert other.plugins() == [current]
    assert tags(other, plugin_id) == {'mode': ['fancy-mode'], 'future': ['future-feature']}

    other.delete_plugin(plugin_id)
    store.update_plugin_requirements(original, requires={'mode': frozenset({'fancy-mode'})})
    assert other.plugins() == []
    assert tags(other, plugin_id) is None


@pytest.mark.parametrize('changed', [{'factory': 'replacement'}, {'path': '/replacement/plugin.py'}])
def test_learned_requirements_do_not_tag_a_replacement(tmp_path: Path, changed: dict[str, str]) -> None:
    store = SettingsStore(tmp_path / 'config.db')
    original = PluginSettings(id='p', factory='p', settings={'mode': 'custom'})
    store.save_plugin(original)
    other = SettingsStore(store.path)
    replacement = original.model_copy(update=changed)
    other.save_plugin(replacement)

    store.update_plugin_requirements(original, requires={'mode': frozenset({'old-only'})})

    assert other.plugins() == [replacement]
    assert tags(other, 'p') is None


def test_null_requirements_row_is_unreadable(tmp_path: Path) -> None:
    store = SettingsStore(tmp_path / 'config.db')
    save_raw(store, 'p', '{"id": "p", "factory": "p", "settings": {"mode": "fancy"}}', 'null')
    assert stored_requirements(store.plugin_requirements('p'), {'mode': 'fancy'}) == {'mode': frozenset({UNREADABLE})}


def test_renamed_plugin_tags_follow_its_stored_id(tmp_path: Path) -> None:
    """`observability` is stored as `logfire` for older builds; its tags live under the same ID."""
    store = SettingsStore(tmp_path / 'config.db')
    plugin = PluginSettings(id='observability', factory='p', settings={'mode': 'fancy'})
    store.save_plugin(plugin, requires={'mode': frozenset({'fancy-mode'})})
    assert tags(store, 'observability') == tags(store, 'logfire') == {'mode': ['fancy-mode']}
    with closing(sqlite3.connect(store.path)) as connection:
        assert [row[0] for row in connection.execute('SELECT id FROM plugin_requirements')] == ['logfire']
    store.save_plugin(plugin.model_copy(update={'enabled': False}))
    assert tags(store, 'observability') == {'mode': ['fancy-mode']}
    store.delete_plugin('observability')
    assert tags(store, 'logfire') is None


def test_unreadable_and_stale_rows(tmp_path: Path) -> None:
    store = SettingsStore(tmp_path / 'config.db')
    save_raw(store, 'p', '{"id": "p", "factory": "p", "settings": {"mode": "fancy"}}', 'not json')
    assert tags(store, 'p') == 'not json'
    store.save_plugin(PluginSettings(id='p', factory='p', settings={'mode': 'fancy'}))
    assert tags(store, 'p') == {'mode': [UNREADABLE]}
    # Tags left by a build that deleted the declaration without knowing the table do not carry over.
    with closing(sqlite3.connect(store.path)) as connection, connection:
        connection.execute('DELETE FROM plugins')
    store.save_plugin(PluginSettings(id='p', factory='p', settings={'mode': 'fancy'}))
    assert tags(store, 'p') is None
    # A declaration row another build wrote unreadably is replaced like any other.
    save_raw(store, 'q', 'not json', None)
    store.save_plugin(PluginSettings(id='q', factory='q', settings={'a': 1}), requires={'a': frozenset({'x'})})
    assert tags(store, 'q') == {'a': ['x']}


async def test_unsupported_setting_is_dropped_quietly(
    tmp_path: Path, caplog: pytest.LogCaptureFixture, capsys: pytest.CaptureFixture[str]
) -> None:
    caplog.set_level(logging.DEBUG, logger='pydantic_ai_pax.plugins.loader')
    harness = Harness(tmp_path)
    harness.fancy('{"mode": "fancy", "color": "red"}', '{"mode": ["fancy-mode"]}')
    await harness.loader.load_all()
    assert 'mode=plain color=red' in harness.text
    # Another build's settings are expected in the shared database, so startup does not announce them.
    assert 'ignored' not in harness.text
    assert capsys.readouterr() == ('', '')
    assert caplog.messages == ['fancy: ignored saved mode (needs fancy-mode); using defaults.']
    assert '(needs fancy-mode)' in await harness.loader.command(['reload', 'fancy'])
    menu = PluginMenu(harness.loader, apply=lambda action: None)
    assert 'fancy: ignored saved mode' in menu.details(MenuItem('fancy', value='fancy'))
    # Nothing was rewritten by reading.
    assert harness.store.plugins()[0].settings == {'mode': 'fancy', 'color': 'red'}


async def test_supported_setting_is_applied(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(features, 'SUPPORTED_FEATURES', frozenset({'fancy-mode'}))
    harness = Harness(tmp_path)
    harness.fancy('{"mode": "fancy", "color": "red"}', '{"mode": ["fancy-mode"]}')
    await harness.loader.load_all()
    assert 'mode=fancy color=red' in harness.text
    assert 'ignored' not in harness.text
    assert await harness.loader.command(['reload', 'fancy']) == 'Reloaded fancy.'


async def test_unknown_or_unreadable_feature_drops_the_setting(tmp_path: Path) -> None:
    harness = Harness(tmp_path)
    harness.fancy('{"mode": "fancy", "color": "red"}', '{"mode": ["feature-from-the-future"], "color": 7}')
    await harness.loader.load_all()
    assert 'mode=plain color=blue' in harness.text
    reloaded = await harness.loader.command(['reload', 'fancy'])
    assert f'ignored saved color, mode (needs {UNREADABLE}, feature-from-the-future)' in reloaded


async def test_settings_left_by_another_build_stay_saved_and_silent(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """The incident: an experimental build saved keys this build has never heard of, tagged with its feature."""
    harness = Harness(tmp_path)
    harness.fancy(
        '{"mode": "fancy", "color": "red", "api_key": "secret", "team": "core"}',
        '{"api_key": ["fleet-control"], "team": ["fleet-control"]}',
    )
    snapshot = harness.store.path.read_bytes()
    await harness.loader.load_all()
    assert 'mode=fancy color=red' in harness.text
    assert 'ignored' not in harness.text
    assert capsys.readouterr() == ('', '')
    # Reading never rewrites: the other build still finds its settings and tags.
    assert harness.store.path.read_bytes() == snapshot
    menu = PluginMenu(harness.loader, apply=lambda action: None)
    assert 'fancy: ignored saved api_key, team' in menu.details(MenuItem('fancy', value='fancy'))


async def test_untagged_settings_and_staged_adds_load_as_saved(tmp_path: Path) -> None:
    harness = Harness(tmp_path)
    harness.fancy('{"mode": "fancy"}', '{"color": ["fancy-mode"]}')
    await harness.loader.load_all()
    assert 'mode=fancy' in harness.text and 'ignored' not in harness.text


async def test_saving_writes_tags_and_keeps_ignored_values(tmp_path: Path) -> None:
    harness = Harness(tmp_path)
    harness.fancy('{"mode": "fancy", "color": "red"}', '{"mode": ["fancy-mode"]}')
    await harness.loader.load_all()
    assert await harness.loader.configure('fancy') == 'saved'
    # This build could not judge `mode`, so it wrote the saved value back, still tagged.
    assert harness.store.plugins()[0].settings == {'mode': 'fancy', 'color': 'green'}
    assert tags(harness.store, 'fancy') == {'mode': ['fancy-mode']}


async def test_plugin_declared_tags_are_attached_on_enable_and_kept(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(features, 'SUPPORTED_FEATURES', frozenset({'fancy-mode'}))
    harness = Harness(tmp_path)
    harness.fancy('{"mode": "fancy"}', None)
    await harness.loader.command(['disable', 'fancy'])
    assert tags(harness.store, 'fancy') is None  # Not loaded, so it has not said what it needs yet.
    await harness.loader.enable('fancy')
    assert tags(harness.store, 'fancy') == {'mode': ['fancy-mode']}
    assert harness.store.plugins()[0].settings == {'mode': 'fancy'}
    await harness.loader.command(['disable', 'fancy'])
    # Enabling from the command also opens its settings menu, which saves too.
    assert await harness.loader.command(['enable', 'fancy']) == 'Enabled fancy.\nsaved'
    assert tags(harness.store, 'fancy') == {'mode': ['fancy-mode']}
    await harness.loader.command(['disable', 'fancy'])
    await harness.loader.command(['enable', 'fancy'])
    await harness.loader.command(['remove', 'fancy'])
    assert tags(harness.store, 'fancy') == {'mode': ['fancy-mode']}


async def test_add_attaches_the_plugins_own_tags(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    harness = Harness(tmp_path)
    (tmp_path / 'fancy_module.py').write_text(FANCY)
    monkeypatch.setattr(sys, 'path', [str(tmp_path), *sys.path])
    added = await harness.loader.command(['add', 'mine', 'fancy_module', '{"mode": "fancy"}'])
    assert added == 'Added and loaded mine.\nsaved'
    assert tags(harness.store, 'mine') == {'mode': ['fancy-mode']}
    await harness.loader.close('exit')


def test_host_rejects_bad_requirement_declarations() -> None:
    class Model(BaseModel):
        mode: str = Field(default='plain', alias='Mode')

    host = PluginHost[None](name='p', console=Console(file=io.StringIO()), settings={})
    assert host.settings(Model, requires={'Mode': ['fancy-mode']}).mode == 'plain'
    assert host.requirements == {'Mode': frozenset({'fancy-mode'})}
    with pytest.raises(ValueError, match='has no setting colour'):
        host.settings(Model, requires={'colour': ['fancy-mode']})
    with pytest.raises(ValueError, match='lowercase words'):
        host.settings(Model, requires={'mode': ['Fancy']})
    assert host.requirements == {'Mode': frozenset({'fancy-mode'})}


def test_host_tags_the_settings_being_saved() -> None:
    """A function of the settings decides their tags again on every save; a save that fails keeps the old ones."""

    class Model(BaseModel):
        mode: str = 'plain'

    def requires(settings: Model) -> dict[str, list[str]]:
        return {'fancy': {'mode': ['fancy-mode']}, 'broken': {'colour': ['fancy-mode']}}.get(settings.mode, {})

    saved: list[tuple[JsonValue, Requirements]] = []

    def save(settings: dict[str, JsonValue]) -> None:
        if settings['mode'] == 'refused':
            raise OSError('read-only database')
        saved.append((settings['mode'], host.requirements))

    host = PluginHost[None](name='p', console=Console(file=io.StringIO()), settings={}, save_settings=save)
    assert host.settings(Model, requires=requires).mode == 'plain'
    assert host.requirements == {}
    for mode in ('fancy', 'plain', 'fancy'):
        host.save_settings(Model(mode=mode))
    tagged: Requirements = {'mode': frozenset({'fancy-mode'})}
    assert saved == [('fancy', tagged), ('plain', {}), ('fancy', tagged)]

    with pytest.raises(OSError, match='read-only database'):
        host.save_settings(Model(mode='refused'))
    with pytest.raises(ValueError, match='has no setting colour'):
        host.save_settings(Model(mode='broken'))
    assert (len(saved), host.settings(Model).mode, host.requirements) == (3, 'fancy', tagged)

    # Without a loader, nothing reads the tags as it saves.
    unsaved = PluginHost[None](name='p', console=Console(file=io.StringIO()), settings={})
    unsaved.settings(Model, requires=requires)
    with pytest.raises(ValueError, match='has no setting colour'):
        unsaved.save_settings(Model(mode='broken'))
    assert unsaved.requirements == {}
    broken = PluginHost[None](name='p', console=Console(file=io.StringIO()), settings={'mode': 'broken'})
    with pytest.raises(ValueError, match='has no setting colour'):
        broken.settings(Model, requires=requires)


GATE = """
from pydantic_ai.capabilities import Capability, Hooks
from pydantic_ai.exceptions import UserError
from pydantic_ai_pax.plugins import Plugin


async def refuse(ctx, *, handler):
    raise UserError('blocked by policy')


class Gate(Plugin):
    def get_capabilities(self):
        return [Capability(instructions='Be brief.'), Hooks(run=refuse)]
"""


WRAPPED_GATE = """
from dataclasses import dataclass, field

from pydantic_ai.capabilities import AbstractCapability, Hooks, WrapperCapability
from pydantic_ai.exceptions import UserError


async def refuse(ctx, *, handler):
    raise UserError('blocked by policy')


@dataclass
class Gated(WrapperCapability[None]):
    wrapped: AbstractCapability[None] = field(default_factory=lambda: Hooks(run=refuse))
"""


async def run_unguarded(tmp_path: Path, guarded: list[AgentCapability[None]]) -> None:
    reported: list[CapabilitySetupError] = []
    conversation = Session(Agent(TestModel()), deps=None, plugins=guarded, workspace=tmp_path)
    conversation.on_setup_error = reported.append
    with pytest.raises(UserError, match='blocked by policy'):
        await conversation.prompt('hello')
    assert reported == []


async def test_plugin_hooks_and_contributions_stay_unguarded(tmp_path: Path) -> None:
    """Fail-soft covers only capabilities built from saved settings: a gate that raises still stops every run."""
    harness = Harness(tmp_path)
    (harness.store.plugins_dir / 'fancy.py').unlink()
    (harness.store.plugins_dir / 'gate.py').write_text(GATE)
    await harness.loader.load_all()
    guarded = harness.loader.run_capabilities()
    assert [type(capability) for capability in guarded] == [Capability, Hooks]
    await run_unguarded(tmp_path, guarded)


async def test_settings_built_capability_with_nested_hooks_stays_unguarded(tmp_path: Path) -> None:
    harness = Harness(tmp_path)
    (harness.store.plugins_dir / 'fancy.py').unlink()
    path = harness.store.plugins_dir / 'wrapped_gate.py'
    path.write_text(WRAPPED_GATE)
    save_raw(
        harness.store,
        'wrapped_gate',
        f'{{"id": "wrapped_gate", "factory": "wrapped_gate:Gated", "path": "{path}"}}',
        None,
    )
    await harness.loader.load_all()
    guarded = harness.loader.run_capabilities()
    assert [type(capability).__name__ for capability in guarded] == ['Gated']
    await run_unguarded(tmp_path, guarded)


def coder_shell(tmp_path: Path, output: io.StringIO, *, sub_agents_tags: str | None) -> SessionRuntime[None, str]:
    store = SettingsStore(tmp_path / 'settings.db')
    store.plugins_dir.mkdir(exist_ok=True)
    path = store.plugins_dir / 'bare_coder.py'
    path.write_text('from pydantic_ai_harness.coder import Coder\n')
    factory = 'bare_coder:Coder'
    save_raw(
        store,
        'coder',
        f'{{"id": "coder", "factory": "{factory}", "path": "{path}", "settings": '
        '{"unrestricted_filesystem": true, "repo_context": false, "sub_agents": true}}',
        sub_agents_tags,
    )
    return create_shell(
        Agent(TestModel(call_tools=[])),
        deps=None,
        plugins=(),
        usage_limits=None,
        settings=None,
        project=ProjectSettings(),
        console=Console(file=output, width=300),
        store=store,
        builtin_plugins=[PluginSettings(id='coder', factory=factory, path=str(path), settings={'sub_agents': False})],
    )


def delegates(capabilities: Sequence[AgentCapability[None]]) -> bool:
    leaves: list[AbstractCapability[None]] = []
    for capability in capabilities:
        assert isinstance(capability, AbstractCapability)
        cast(AbstractCapability[None], capability).apply(leaves.append)
    return any(isinstance(leaf, SubAgents) for leaf in leaves)


async def test_forks_report_setup_errors_like_the_foreground(tmp_path: Path) -> None:
    shell = coder_shell(tmp_path, io.StringIO(), sub_agents_tags=None)
    assert (await shell.fork_session(None, [])).on_setup_error == shell.capability_failed


# Coder compacts past a share of the context window, which `TestModel` doesn't know, so it warns.
async def test_coder_delegation_saved_by_another_build_is_ignored(tmp_path: Path) -> None:
    """The incident: a branch saved `sub_agents: true`, which this build cannot run."""
    output = io.StringIO()
    shell = coder_shell(tmp_path, output, sub_agents_tags='{"sub_agents": ["stock-bound-delegation"]}')
    await shell.loader.load_all()
    try:
        assert 'ignored' not in output.getvalue()
        coder = next(entry for entry in shell.loader.entries() if entry.name == 'coder')
        assert coder.ignored == 'coder: ignored saved sub_agents (needs stock-bound-delegation); using defaults.'
        assert not delegates(shell.loader.capabilities())
        ended = await shell.run_turn(TurnStart(text='hello'), headless=True)
        assert ended.outcome == 'completed', ended.error
    finally:
        await shell.loader.close('exit')


async def test_untagged_setup_error_costs_one_turn_then_the_capability(tmp_path: Path) -> None:
    """Fail-soft: the same setting saved untagged makes `Coder` refuse the run. That turn fails closed;
    later turns run without `Coder` until it is reloaded."""
    output = io.StringIO()
    shell = coder_shell(tmp_path, output, sub_agents_tags=None)
    await shell.loader.load_all()
    try:
        assert delegates(shell.loader.capabilities())
        # Stock-agent binding compares capability identity; reading the snapshot must not rebuild guards.
        guarded = shell.loader.run_capabilities()
        assert guarded[0] is shell.loader.run_capabilities()[0]
        first = await shell.run_turn(TurnStart(text='hello'), headless=True)
        assert first.outcome == 'failed'
        assert isinstance(first.error, CapabilitySetupError)
        assert "Plugin 'coder': UserError: `SubAgents(include_self=True)`" in str(first.error)
        second = await shell.run_turn(TurnStart(text='again'), headless=True)
        assert second.outcome == 'completed', second.error
        text = output.getvalue()
        assert text.count('Leaving the failing coder capability out of later turns') == 1
        assert 'run /plugins reload coder' in text
        assert shell.loader.capabilities() == []
        await shell.loader.command(['reload', 'coder'])
        assert delegates(shell.loader.capabilities())
    finally:
        await shell.loader.close('exit')


async def test_repo_context_global_files_setting_is_tagged_for_older_builds(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    harness = Harness(tmp_path)
    await harness.loader.command(
        ['add', 'repo_context', 'pydantic_ai_pax.builtin_plugins.repo_context', '{"global_files": false}']
    )
    assert tags(harness.store, 'repo_context') == {'global_files': ['repo-context-global-files']}
    monkeypatch.setattr(features, 'SUPPORTED_FEATURES', features.SUPPORTED_FEATURES - {'repo-context-global-files'})
    older = PluginLoader[None](
        store=harness.store,
        console=Console(file=io.StringIO()),
        commands=Commands(),
        session_start=lambda: SessionStart(agent=Agent(TestModel())),
    )
    await older.load('repo_context', reason='enabled')
    entry = next(entry for entry in older.entries() if entry.name == 'repo_context')
    assert entry.loaded is not None
    assert (
        entry.ignored == 'repo_context: ignored saved global_files (needs repo-context-global-files); using defaults.'
    )


async def test_ask_user_unattended_settings_are_tagged_for_older_builds(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A build that predates the settings drops them and keeps asking, instead of rejecting the declaration.

    Not a VCR test: this is local settings storage and plugin loading, with no provider exchange to record.
    """
    harness = Harness(tmp_path)
    await harness.loader.command(
        [
            'add',
            'ask_user',
            'pydantic_ai_pax.builtin_plugins.ask_user_menu',
            '{"questions": false, "question_timeout_seconds": 60}',
        ]
    )
    assert tags(harness.store, 'ask_user') == {
        'questions': ['ask-user-unattended'],
        'question_timeout_seconds': ['ask-user-unattended'],
    }
    monkeypatch.setattr(features, 'SUPPORTED_FEATURES', features.SUPPORTED_FEATURES - {'ask-user-unattended'})
    older = PluginLoader[None](
        store=harness.store,
        console=Console(file=io.StringIO()),
        commands=Commands(),
        session_start=lambda: SessionStart(agent=Agent(TestModel())),
    )
    await older.load('ask_user', reason='enabled')
    entry = next(entry for entry in older.entries() if entry.name == 'ask_user')
    assert entry.loaded is not None
    assert (
        entry.ignored
        == 'ask_user: ignored saved question_timeout_seconds, questions (needs ask-user-unattended); using defaults.'
    )


def test_plugin_class_requires_passes_tags_through_from_host() -> None:
    class Options(BaseModel):
        mode: str = 'plain'
        color: str = 'blue'

    class Tagged(Plugin[Options]):
        requires = {'mode': ['fancy-mode']}

    class Child(Tagged):
        pass

    class Untagged(Plugin[Options]):
        pass

    assert Plugin.requires == {}
    assert Tagged.requires == {'mode': ['fancy-mode']}
    assert Child.requires == {'mode': ['fancy-mode']}

    tagged_host = PluginHost[None](name='tagged', console=Console(file=io.StringIO()), settings={'mode': 'fancy'})
    plugin = Tagged.from_host(tagged_host)
    assert plugin.settings == Options(mode='fancy', color='blue')
    assert tagged_host.requirements == {'mode': frozenset({'fancy-mode'})}

    child_host = PluginHost[None](name='child', console=Console(file=io.StringIO()), settings={})
    Child.from_host(child_host)
    assert child_host.requirements == {'mode': frozenset({'fancy-mode'})}

    preset = {'color': frozenset({'existing-feature'})}
    untagged_host = PluginHost[None](
        name='untagged', console=Console(file=io.StringIO()), settings={}, requirements=preset
    )
    Untagged.from_host(untagged_host)
    assert untagged_host.requirements == preset

    with pytest.raises(ValueError, match='Options has no setting missing'):
        types.new_class('UnknownKey', (Plugin[Options],), exec_body=lambda ns: ns.update(requires={'missing': ['a']}))

    with pytest.raises(ValueError, match='lowercase words'):
        types.new_class('BadFeature', (Plugin[Options],), exec_body=lambda ns: ns.update(requires={'mode': ['Bad']}))

    with pytest.raises(ValueError, match='NoSettings has no setting mode'):
        types.new_class('BareWithRequires', (Plugin,), exec_body=lambda ns: ns.update(requires={'mode': ['a']}))

    # An unspecialized generic base defers validation until a subclass binds its settings model.
    settings_t = TypeVar('settings_t', bound=BaseModel)

    class GenericTagged(Plugin[settings_t], Generic[settings_t]):
        requires = {'mode': ['fancy-mode']}

    class ConcreteTagged(GenericTagged[Options]):
        pass

    assert ConcreteTagged.requires == {'mode': ['fancy-mode']}


def test_builtin_plugins_declare_supported_requires() -> None:
    for plugin_cls in (
        AoePlugin,
        AskUserPlugin,
        CoderPlugin,
        CompactionPlugin,
        LogfirePlugin,
        RepoContextPlugin,
        TerminalStatusPlugin,
    ):
        assert plugin_cls.requires
        for required_features in plugin_cls.requires.values():
            for feature in required_features:
                assert feature in features.SUPPORTED_FEATURES


async def test_terminal_status_settings_requirements_and_legacy_row(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    builtin = tuple(plugin for plugin in DEFAULT_PLUGINS if plugin.id == 'terminal_status')
    harness = Harness(tmp_path, builtin=builtin)
    await harness.loader.load_all()
    try:
        await harness.loader.save_settings(
            'terminal_status', TerminalStatusSettings(status=False, title='off', progress='on')
        )
        assert tags(harness.store, 'terminal_status') == {
            'status': [OSC_SETTINGS_FEATURE],
            'title': [OSC_SETTINGS_FEATURE],
            'progress': [OSC_SETTINGS_FEATURE],
        }
        monkeypatch.setattr(features, 'SUPPORTED_FEATURES', features.SUPPORTED_FEATURES - {OSC_SETTINGS_FEATURE})
        reopened = Harness(tmp_path, builtin=builtin)
        await reopened.loader.load_all()
        try:
            entry = next(entry for entry in reopened.loader.entries() if entry.name == 'terminal_status')
            assert entry.loaded is not None
            assert isinstance(entry.loaded.plugin, TerminalStatusPlugin)
            assert entry.loaded.plugin.settings == TerminalStatusSettings()
            assert (
                entry.ignored
                == 'terminal_status: ignored saved progress, status, title (needs terminal-status-osc); using defaults.'
            )
        finally:
            await reopened.loader.close('exit')
    finally:
        await harness.loader.close('exit')

    legacy = Harness(tmp_path / 'legacy', builtin=builtin)
    save_raw(
        legacy.store,
        'terminal_status',
        '{"id": "terminal_status", "factory": "pydantic_ai_pax.builtin_plugins.terminal_status", "settings": {}}',
        None,
    )
    await legacy.loader.load_all()
    try:
        loaded = next(entry for entry in legacy.loader.entries() if entry.name == 'terminal_status').loaded
        assert loaded is not None
        assert isinstance(loaded.plugin, TerminalStatusPlugin)
        assert loaded.plugin.settings == TerminalStatusSettings()
    finally:
        await legacy.loader.close('exit')
