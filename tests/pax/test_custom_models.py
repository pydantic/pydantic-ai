"""Guided model creation and cosmetic labels, with request IDs kept separate."""

import asyncio
import io
import json
import sqlite3
from collections.abc import Callable, Iterable
from contextlib import closing
from pathlib import Path

import pytest
from pydantic import JsonValue
from termflow.tui.menu import MenuResult
from termflow.tui.textinput import TextInputResult

from pydantic_ai.exceptions import UserError
from pydantic_ai.models.openai import OpenAIChatModel
from pydantic_ai_pax.cli.command_context import CommandContext
from pydantic_ai_pax.config import PluginSettings, Settings, api_keys
from pydantic_ai_pax.config.api_keys import save_key
from pydantic_ai_pax.config.credential_store import save_credentials
from pydantic_ai_pax.config.managed import (
    LoadedManaged,
    ManagedRequirements,
    ManagedSettings,
    ManagedSettingsError,
)
from pydantic_ai_pax.config.model_references import model_references, plugin_model_pins, renamed_references
from pydantic_ai_pax.config.project_settings import ProjectSettings
from pydantic_ai_pax.config.settings_store import SettingsStore, setting_json
from pydantic_ai_pax.models.resolver import ModelResolver
from pydantic_ai_pax.ui.menus import model_menu
from pydantic_ai_pax.ui.menus.custom_model_menu import create_custom_model, provider_problem
from pydantic_ai_pax.ui.menus.dialogs import TerminalDialogs
from pydantic_ai_pax.ui.menus.key_menu import ADD
from pydantic_ai_pax.ui.menus.model_identity import (
    display_label_problem,
    model_label,
)
from pydantic_ai_pax.ui.menus.model_menu import ModelSettingsSource, add_model
from pydantic_ai_pax.ui.menus.model_picker import (
    DuplicateModel,
    EditModel,
    ModelPickerAction,
    build_model_picker,
    model_command,
)
from tests.pax import test_forks
from tests.pax.dialog_script import Answer, Back, Pick, ScriptedDialogs, Type
from tests.pax.menu_script import QUIET, Script, make_context, pick, typed
from tests.pax.test_live_runtimes import Fleet

CLOSE = MenuResult(cancelled=True)


@pytest.fixture
def model_keys(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv('DEEPSEEK_API_KEY', 'sk-env')
    save_key(name='WORK_KEY', value='sk-work')
    save_key(name='PROXY_KEY', value='sk-proxy')
    save_key(name='OWN_KEY', value='sk-own')
    save_credentials(account='deepseek@work', value=json.dumps({'token': 'sk-profile'}))


async def resolved_model(resolver: ModelResolver, name: str) -> OpenAIChatModel:
    model = await resolver.resolve(name)
    assert isinstance(model, OpenAIChatModel)
    return model


async def test_create_custom_model_and_select_without_command_syntax(tmp_path: Path) -> None:
    context, _ = make_context(tmp_path)
    dialogs = ScriptedDialogs(
        [Pick(value='custom'), Type(text='openai'), Type(text='my-deployment'), Type(text='Work')]
    )
    assert await add_model(context, dialogs) == ['Saved model. Applied.']
    assert not dialogs.unused
    name = 'openai:my-deployment'
    assert context.settings.model == name
    assert name in SettingsStore(context.store.path).models()
    assert model_label(context.store, name) == 'Work (openai:my-deployment)'
    assert 'display_name' not in (context.model_settings(name) or {})
    assert await ModelResolver(console=QUIET, store=context.store).resolve(name) == name
    picker = build_model_picker(context)
    assert picker.highlighted is not None and picker.highlighted.label.startswith('Work (openai:my-deployment)')


@pytest.mark.parametrize('step', [0, 1, 2])
async def test_custom_model_wizard_cancel_is_atomic(tmp_path: Path, step: int) -> None:
    context, _ = make_context(tmp_path)
    before = context.store.models()
    answers: list[Answer] = [Type(text='openai'), Type(text='my-deployment'), Type(text='Work')]
    dialogs = ScriptedDialogs([*answers[:step], Back()])
    assert await create_custom_model(context, dialogs) is None
    assert not dialogs.unused
    assert SettingsStore(context.store.path).models() == before
    assert context.store.model_settings('openai:my-deployment') == {}


@pytest.mark.parametrize('label', ['', '  '])
async def test_custom_model_with_known_provider_and_no_label(tmp_path: Path, label: str) -> None:
    context, _ = make_context(tmp_path)
    dialogs = ScriptedDialogs([Type(text='deployment:version@date'), Type(text=label)])
    name = await create_custom_model(context, dialogs, provider='openai@work')
    assert not dialogs.unused
    assert name == 'openai@work:deployment:version@date'
    assert context.store.model_settings(name) == {}
    assert model_label(context.store, name) == name


@pytest.mark.parametrize('provider', ['', 'openai:model', 'open ai', 'openai\x1b[0m', 'openai@Invalid', 'chain'])
def test_custom_provider_validation(provider: str) -> None:
    assert provider_problem(provider)


def test_editor_checks_model_before_saving(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    context, _ = make_context(tmp_path)
    context.store.add_model(name='openai:old')
    context.store.save_model_settings('openai:old', {'thinking': 'high'})

    def check_installed(name: str) -> None:
        if name == 'openai:new':
            raise ValueError('Provider SDK missing')

    monkeypatch.setattr('pydantic_ai_pax.models.model_catalog.check_installed', check_installed)
    source = model_menu.ModelMenu(context).settings_menu('openai:old').source
    assert isinstance(source, ModelSettingsSource)
    row = next(row for row in source.rows() if row.key == 'model_id')
    assert source.problem(row, 'old') is None
    assert source.problem(row, '') == 'Enter the provider model ID without spaces or control characters.'
    assert source.problem(row, 'new') == 'Provider SDK missing'
    assert source.apply(row, 'new') == 'Provider SDK missing'
    assert context.store.model_settings('openai:old') == {'thinking': 'high'}
    assert 'openai:old' in context.store.models()
    assert 'openai:new' not in context.store.models()


@pytest.mark.usefixtures('model_keys')
async def test_second_process_fails_closed_on_a_renamed_away_id(tmp_path: Path) -> None:
    context, _ = make_context(tmp_path)
    context.set_setting(['model', 'openai:old'])
    context.store.save_model_settings('openai:old', {'base_url': 'https://example.com/v1', 'api_key': 'WORK_KEY'})
    stale = context.settings
    context.rename_model('openai:old', 'openai:new')
    # A second store and resolver on the same database, as another Pax process would open.
    other_store = SettingsStore(context.store.path)
    assert other_store.renamed_to('openai:old') == 'openai:new'
    resolver = ModelResolver(console=QUIET, store=other_store)
    with pytest.raises(UserError, match=r'`openai:old` was renamed to `openai:new`'):
        await resolver.resolve('openai:old')
    moved = await resolver.resolve('openai:new')
    assert not isinstance(moved, str) and moved.model_name == 'new'
    assert moved.base_url is not None and moved.base_url.rstrip('/') == 'https://example.com/v1'
    # A second process started on the old ID does not undo the record at startup.
    CommandContext(settings=stale, store=other_store, apply_setting=lambda key, settings: None)
    assert other_store.renamed_to('openai:old') == 'openai:new'
    assert 'openai:old' not in other_store.models()
    # Reusing the old name clears the record and builds with its own saved settings again.
    other_store.add_model(name='openai:old', settings={'base_url': 'https://other.example/v1'})
    assert other_store.renamed_to('openai:old') is None
    reused = await resolver.resolve('openai:old')
    assert not isinstance(reused, str) and reused.model_name == 'old'
    assert reused.base_url is not None and reused.base_url.rstrip('/') == 'https://other.example/v1'
    # A pooled name is checked as written, before expansion rewrites it to a pinned account name.
    other_store.add_model(name='deepseek@*:deepseek-chat', settings={'base_url': 'https://example.com/v1'})
    other_store.rename_model(old='deepseek@*:deepseek-chat', new='deepseek@*:deepseek-reasoner')
    with pytest.raises(UserError, match=r'was renamed to `deepseek@\*:deepseek-reasoner`'):
        await resolver.expand('deepseek@*:deepseek-chat')


def test_rename_keeps_another_sessions_unrelated_change_saved_during_the_move(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    context, _ = make_context(tmp_path)
    context.set_setting(['model', 'openai:old'])
    context.set_setting(['sessions.naming_model', 'openai:other'])
    other = CommandContext(settings=context.settings, store=context.store, apply_setting=lambda key, settings: None)
    context.model_contexts = lambda: [other]
    store_rename = context.store.rename_model

    def rename_during_move(
        *,
        old: str,
        new: str,
        live_models: Iterable[str] = (),
        project_plugin_pins: Iterable[tuple[str, str]] = (),
        before_commit: Callable[[], None] = lambda: None,
    ) -> None:
        store_rename(
            old=old,
            new=new,
            live_models=live_models,
            project_plugin_pins=project_plugin_pins,
            before_commit=before_commit,
        )
        other.set_setting(['sessions.naming_model', 'openai:backup'])

    monkeypatch.setattr(context.store, 'rename_model', rename_during_move)
    context.rename_model('openai:old', 'openai:new')
    assert other.settings.model == 'openai:new'
    assert other.settings.session_namer_model == 'openai:backup'


def test_rename_refuses_a_managed_locked_reference(tmp_path: Path) -> None:
    context, _ = make_context(tmp_path)
    context.set_setting(['model', 'openai:old'])
    context.set_setting(['sessions.naming_model', 'openai:old'])
    context.managed = LoadedManaged(
        path=tmp_path / 'managed.json',
        settings=ManagedSettings(requirements=ManagedRequirements(locked=['sessions.naming_model'])),
        fingerprint='sha256:test',
        locked_down=True,
    )
    with pytest.raises(ManagedSettingsError):
        context.rename_model('openai:old', 'openai:new')
    assert context.settings.model == 'openai:old'
    assert context.settings.session_namer_model == 'openai:old'
    assert 'openai:new' not in context.store.models()
    assert context.store.renamed_to('openai:old') is None


def test_workspace_sync_does_not_clear_a_rename_record(tmp_path: Path) -> None:
    context, _ = make_context(tmp_path)
    context.set_setting(['model', 'openai:old'])
    context.store.save_model_settings('openai:old', {'base_url': 'https://example.com/v1'})
    stale = context.settings
    context.rename_model('openai:old', 'openai:new')
    other = CommandContext(settings=context.settings, store=context.store, apply_setting=lambda key, settings: None)
    other.use_project(other.project, stale)
    assert context.store.renamed_to('openai:old') == 'openai:new'
    assert 'openai:old' not in context.store.models()


def test_rename_records_follow_chains_and_clear_when_the_name_is_reused(tmp_path: Path) -> None:
    context, _ = make_context(tmp_path)
    store = context.store
    store.add_model(name='openai:a', settings={'base_url': 'https://example.com/v1'})
    store.rename_model(old='openai:a', new='openai:b')
    assert store.renamed_to('openai:a') == 'openai:b'
    store.rename_model(old='openai:b', new='openai:c')
    assert store.renamed_to('openai:a') == 'openai:c'
    assert store.renamed_to('openai:b') == 'openai:c'
    store.save_model_settings('openai:a', {'max_tokens': 1})
    assert store.renamed_to('openai:a') is None
    store.rename_model(old='openai:c', new='openai:d')
    assert store.renamed_to('openai:b') == 'openai:d'
    store.set('model', 'openai:b')
    assert store.renamed_to('openai:b') is None


def test_rename_applies_to_other_sessions_after_releasing_its_own_lock(tmp_path: Path) -> None:
    context, _ = make_context(tmp_path)
    context.set_setting(['model', 'openai:old'])
    other = CommandContext(settings=context.settings, store=context.store, apply_setting=lambda key, settings: None)
    context.model_contexts = lambda: [other]
    locked_when_applied: list[bool] = []

    def record_locked(*, old: str, new: str) -> None:
        locked_when_applied.append(context.edits.locked())

    setattr(other, '_apply_renamed', record_locked)
    context.rename_model('openai:old', 'openai:new')
    assert locked_when_applied == [False]


def test_edit_label_and_provider_id_preserves_preferences_and_references(tmp_path: Path) -> None:
    context, applied = make_context(tmp_path)
    old, new = 'openai:old-deployment', 'openai:new-deployment'
    context.set_setting(['model', old])
    context.set_setting(['sessions.naming_model', old])
    context.set_setting(['models.chains', '{"team": ["openai:old-deployment", "openai:backup"]}'])
    context.store.save_chain(name='fallback', models=[old, 'openai:backup'])
    saved: dict[str, JsonValue] = {
        'api_key': 'WORK_KEY',
        'base_url': 'https://example.com/v1',
        'thinking': 'high',
        'custom_params': {'extra_body.provider_flag': True},
        'future_field': {'value': 3},
    }
    context.store.save_model_settings(old, saved)
    other_applied: list[str] = []
    other = CommandContext(
        settings=context.settings,
        store=context.store,
        apply_setting=lambda key, settings: other_applied.append(key),
    )
    context.model_contexts = lambda: [other]
    source = ModelSettingsSource(context.store, old, rename_model=context.rename_model)
    rows = {row.key: row for row in source.rows()}
    source.apply(rows['display_name'], 'Work')
    source.apply(rows['display_name'], ' ')
    assert context.store.model_settings(old) == saved
    assert model_label(context.store, old) == old
    source.apply(rows['display_name'], 'Work')
    assert source.problem(rows['model_id'], 'bad id')
    assert source.problem(rows['model_id'], '')
    assert source.problem(rows['display_name'], 'bad\nlabel')
    assert source.apply(rows['display_name'], 'bad\nlabel').startswith('Use a single line')
    assert source.problem(rows['model_id'], 'new-deployment') is None
    assert 'Saved provider model ID' in source.apply(rows['model_id'], 'new-deployment')
    assert source.current(rows['model_id']) == 'new-deployment'
    assert source.current(rows['display_name']) == 'Work'
    assert source.reset(rows['model_id']).startswith('The provider model ID has no default')
    assert context.settings.model == context.settings.session_namer_model == new
    assert context.settings.chains == {'team': [new, 'openai:backup']}
    reopened = SettingsStore(context.store.path)
    assert reopened.model_settings(new) == {**saved, 'display_name': 'Work'}
    assert reopened.model_settings(old) == {} and old not in reopened.models()
    assert reopened.load().model == reopened.load().session_namer_model == new
    assert reopened.chains() == {'fallback': [new, 'openai:backup']}
    assert reopened.load().chains == {'team': [new, 'openai:backup']}
    source.apply(rows['max_tokens'], '123')
    assert reopened.model_settings(new)['future_field'] == {'value': 3}
    source.reset(rows['display_name'])
    assert model_label(reopened, new) == new
    assert other.settings.model == other.settings.session_namer_model == new
    assert other.settings.chains == {'team': [new, 'openai:backup']}
    assert set(applied) == set(other_applied) == {'model', 'models.chains', 'sessions.naming_model'}


def test_id_edit_preserves_a_plugin_settings_template(tmp_path: Path) -> None:
    context, _ = make_context(tmp_path)
    context.set_setting(['model', 'openai:old'])
    source = ModelSettingsSource(
        context.store, 'openai:old', settings_as='anthropic:template', rename_model=context.rename_model
    )
    rows = {row.key: row for row in source.rows()}
    assert 'anthropic_thinking_mode' in rows and 'base_url' not in rows
    assert 'Saved provider model ID' in source.apply(rows['model_id'], 'new')
    rows = {row.key: row for row in source.rows()}
    assert 'anthropic_thinking_mode' in rows and 'base_url' not in rows
    assert source.apply(rows['anthropic_thinking_mode'], 'enabled').startswith('Saved')
    assert context.store.model_settings('openai:new') == {'anthropic_thinking_mode': 'enabled'}
    assert context.store.model_settings('openai:old') == {}
    assert context.settings.model == 'openai:new'


@pytest.mark.parametrize('occupied', ['entry', 'settings'])
def test_model_id_collision_never_overwrites(tmp_path: Path, occupied: str) -> None:
    context, _ = make_context(tmp_path)
    old, new = 'openai:old', 'openai:taken'
    context.set_setting(['model', old])
    context.store.save_model_settings(old, {'thinking': 'high'})
    if occupied == 'entry':
        context.store.add_model(name=new)
    else:
        context.store.save_model_settings(new, {'future_field': 7})
    source = ModelSettingsSource(context.store, old, rename_model=context.rename_model)
    row = next(row for row in source.rows() if row.key == 'model_id')
    assert source.problem(row, 'taken')
    assert 'already' in source.apply(row, 'taken')
    with pytest.raises(ValueError, match='already'):
        context.rename_model(old, new)
    with pytest.raises(ValueError, match='already'):
        context.store.add_model(name=new, settings={'display_name': 'overwrite'})
    assert context.settings.model == old
    assert context.store.model_settings(old) == {'thinking': 'high'}
    assert context.store.model_settings(new) == ({} if occupied == 'entry' else {'future_field': 7})


def test_in_flight_provider_id_change_is_refused(tmp_path: Path) -> None:
    context, applied = make_context(tmp_path)
    context.set_setting(['model', 'openai:old'])
    context.set_setting(['run.decision_model', 'system-one:old'])
    context.set_setting(['sessions.naming_model', 'openai:old'])
    context.store.save_model_settings('openai:old', {'max_tokens': 5, 'future_field': 7})
    context.store.save_chain(name='team', models=['openai:old', 'openai:backup'])
    source = ModelSettingsSource(context.store, 'openai:old', rename_model=context.rename_model)
    rows = {row.key: row for row in source.rows()}
    context.identity_busy = lambda: True
    settings_before = context.settings
    applied_before = applied.copy()
    with closing(sqlite3.connect(context.store.path)) as database:
        database_before = tuple(database.iterdump())
    assert 'all active turns, forks and tasks finish' in source.apply(rows['model_id'], 'new')
    with closing(sqlite3.connect(context.store.path)) as database:
        assert tuple(database.iterdump()) == database_before
    assert context.settings == settings_before
    assert applied == applied_before
    assert context.settings.model == source.model == 'openai:old'
    assert source.apply(rows['display_name'], 'Work').startswith('Saved display label')
    assert source.apply(rows['max_tokens'], '11').startswith('Saved max_tokens')
    assert context.store.model_settings('openai:old') == {'max_tokens': 11, 'future_field': 7, 'display_name': 'Work'}


async def test_terminal_custom_model_opens_settings_then_selects_edited_id(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    context, _ = make_context(tmp_path)
    pressed = iter(['home', 'enter'])
    monkeypatch.setattr('pydantic_ai_pax.ui.menus.model_menu.menu_key', lambda: next(pressed))
    custom = model_menu.ModelMenu(context).build_providers().run()
    script = Script(
        lists=[custom, pick('model_id'), pick('base_url'), pick('api_key'), pick('max_tokens'), CLOSE],
        choices=[pick(ADD)],
        texts=[
            typed('openai'),
            typed('old'),
            typed('Work'),
            typed('new'),
            typed('https://gateway.example/v1'),
            typed('work'),
            typed('sk-custom-test'),
            typed('42'),
        ],
    )
    result = await model_command(context, ['add'], console=QUIET, runners=script.runners)
    assert 'Saved provider model ID' in result
    assert context.settings.model == 'openai:new'
    assert 'openai:old' not in context.store.models()
    assert context.store.model_settings('openai:old') == {}
    assert SettingsStore(context.store.path).model_settings('openai:new') == {
        'display_name': 'Work',
        'base_url': 'https://gateway.example/v1',
        'api_key': 'WORK',
        'max_tokens': 42,
    }
    assert api_keys.load_keys()['WORK'].get_secret_value() == 'sk-custom-test'
    assert 'sk-custom-test' not in result
    assert model_label(context.store, 'openai:new') == 'Work (openai:new)'


@pytest.mark.parametrize('label_only', [False, True])
async def test_ordinary_picker_actions_return_to_the_updated_model(tmp_path: Path, label_only: bool) -> None:
    context, _ = make_context(tmp_path)
    old = 'openai:old'
    context.set_setting(['model', old])
    lists = [pick(EditModel(name=old, label_only=label_only))]
    lists += [] if label_only else [pick('model_id'), CLOSE]
    lists += [CLOSE]
    script = Script(lists=lists, choices=[], texts=[typed('Work' if label_only else 'new')])
    assert 'Saved' in await model_command(context, [], console=QUIET, runners=script.runners)
    assert context.settings.model == (old if label_only else 'openai:new')
    assert context.settings.model is not None
    assert model_label(context.store, context.settings.model).startswith('Work' if label_only else 'openai:new')


async def test_label_cancel_keeps_the_entry(tmp_path: Path) -> None:
    context, _ = make_context(tmp_path)
    context.set_setting(['model', 'openai:old'])
    script = Script(
        lists=[pick(EditModel(name='openai:old', label_only=True)), CLOSE],
        choices=[],
        texts=[TextInputResult(cancelled=True)],
    )
    assert await model_command(context, [], console=QUIET, runners=script.runners) == 'No changes.'
    assert context.store.model_settings('openai:old') == {}
    assert 'openai:old' in SettingsStore(context.store.path).models()


async def test_duplicate_model_copies_settings_and_opens_the_copy_editor(tmp_path: Path) -> None:
    context, _ = make_context(tmp_path)
    # The source is the current, delete-protected model; copying it is still allowed.
    context.set_setting(['model', 'openai:source'])
    saved: dict[str, JsonValue] = {
        'display_name': 'Source',
        'base_url': 'https://gateway.example/v1',
        'api_key': 'WORK_KEY',
        'max_tokens': 64,
        'custom_params': {'extra_body.flag': True},
        'future_field': {'value': 3},
    }
    context.store.save_model_settings('openai:source', saved)
    script = Script(
        lists=[pick(DuplicateModel(name='openai:source')), pick('max_tokens'), CLOSE, CLOSE],
        choices=[],
        texts=[typed('openai:copy'), typed('128')],
    )
    result = await model_command(context, [], console=QUIET, runners=script.runners)
    assert 'Duplicated openai:source as openai:copy.' in result
    # The copy's editor opened and changed only the copy.
    assert context.store.model_settings('openai:copy') == {**saved, 'max_tokens': 128}
    assert context.store.model_settings('openai:source') == saved
    assert 'openai:copy' in context.store.models()


@pytest.mark.parametrize(
    ('name', 'expected'),
    [
        ('openai:taken', 'already has a saved entry or settings'),
        ('chain:team', 'not a fallback chain'),
        ('openai@Invalid:copy', 'must be 1 to 32 lowercase'),
        ('barename', 'full provider model ID'),
        ('openai:', 'full provider model ID'),
        (':copy', 'full provider model ID'),
        ('chain@work:copy', 'not a fallback chain'),
    ],
)
async def test_duplicate_model_refuses_taken_names_and_creates_nothing(
    tmp_path: Path, name: str, expected: str
) -> None:
    context, _ = make_context(tmp_path)
    context.set_setting(['model', 'openai:source'])
    context.set_setting(['models.chains', '{"team": ["openai:source", "openai:backup"]}'])
    context.store.add_model(name='openai:taken')
    context.store.save_model_settings('openai:taken', {'max_tokens': 5})
    before = context.store.models()
    script = Script(lists=[pick(DuplicateModel(name='openai:source')), CLOSE], choices=[], texts=[typed(name)])
    result = await model_command(context, [], console=QUIET, runners=script.runners)
    assert expected in result
    assert context.store.models() == before
    assert context.store.model_settings('openai:taken') == {'max_tokens': 5}
    assert 'chain:team' not in context.store.models()


async def test_duplicate_model_carries_inherited_connection_settings(tmp_path: Path) -> None:
    context, _ = make_context(tmp_path)
    context.store.save_model_settings('openai:my-vllm', {'base_url': 'https://vllm.internal/v1', 'api_key': 'WORK_KEY'})
    script = Script(
        lists=[pick(DuplicateModel(name='openai@work:my-vllm')), CLOSE, CLOSE],
        choices=[],
        texts=[typed('openai@work:my-vllm-2')],
    )
    result = await model_command(context, [], console=QUIET, runners=script.runners)
    assert 'Duplicated openai@work:my-vllm as openai@work:my-vllm-2.' in result
    # base_url inherits from the plain row; api_key does not cross profiles, matching rename.
    assert context.store.model_settings('openai@work:my-vllm-2') == {'base_url': 'https://vllm.internal/v1'}


async def test_duplicate_model_refuses_a_destination_inheriting_a_different_endpoint(tmp_path: Path) -> None:
    context, _ = make_context(tmp_path)
    context.store.save_model_settings('openai:dest', {'base_url': 'https://other.example/v1'})
    script = Script(
        lists=[pick(DuplicateModel(name='openai@work:src')), CLOSE],
        choices=[],
        texts=[typed('openai@work:dest')],
    )
    result = await model_command(context, [], console=QUIET, runners=script.runners)
    assert 'inherits a different base_url' in result
    assert 'openai@work:dest' not in context.store.models()
    assert context.store.model_settings('openai@work:dest') == {}


async def test_rename_without_connection_settings_writes_no_rename_record(tmp_path: Path) -> None:
    context, _ = make_context(tmp_path)
    context.store.add_model(name='openai:gpt-5', settings={'max_tokens': 10})
    context.rename_model('openai:gpt-5', 'openai:gpt-5-new')
    assert context.store.renamed_to('openai:gpt-5') is None
    other = ModelResolver(console=QUIET, store=SettingsStore(context.store.path))
    resolved = await other.resolve('openai:gpt-5')
    assert not (isinstance(resolved, str) and 'renamed to' in resolved)


def test_duplicate_model_store_refuses_a_taken_name_and_copies_settingless_models(tmp_path: Path) -> None:
    context, _ = make_context(tmp_path)
    store = context.store
    store.add_model(name='openai:src', settings={'base_url': 'https://example.com/v1'})
    store.add_model(name='openai:taken')
    with pytest.raises(ValueError, match='already has a saved entry or settings'):
        store.duplicate_model(source='openai:src', name='openai:taken')
    store.duplicate_model(source='openai:taken', name='openai:copy')
    assert 'openai:copy' in store.models()
    assert store.model_settings('openai:copy') == {}


async def test_duplicate_model_refuses_when_a_dependent_would_change_endpoint(tmp_path: Path) -> None:
    context, _ = make_context(tmp_path)
    context.store.add_model(name='openai:proxy', settings={'base_url': 'https://proxy.example/v1'})
    context.store.add_model(name='openai@work:dest')
    script = Script(
        lists=[pick(DuplicateModel(name='openai:proxy')), CLOSE],
        choices=[],
        texts=[typed('openai:dest')],
    )
    result = await model_command(context, [], console=QUIET, runners=script.runners)
    assert 'dependent model' in result and 'would use different connection settings' in result
    assert 'openai:dest' not in context.store.models()
    assert context.store.model_settings('openai:dest') == {}


async def test_duplicate_model_name_taken_at_save_creates_nothing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    context, _ = make_context(tmp_path)
    context.set_setting(['model', 'openai:source'])
    context.store.save_model_settings('openai:source', {'max_tokens': 64})

    def taken(*, source: str, name: str, live_models: Iterable[str] = ()) -> None:
        raise ValueError(f'{name} already has a saved entry or settings. Nothing was changed.')

    monkeypatch.setattr(context.store, 'duplicate_model', taken)
    script = Script(
        lists=[pick(DuplicateModel(name='openai:source')), CLOSE],
        choices=[],
        texts=[typed('openai:copy')],
    )
    result = await model_command(context, [], console=QUIET, runners=script.runners)
    assert 'already has a saved entry or settings. Nothing was changed.' in result
    assert 'openai:copy' not in context.store.models()
    assert context.store.model_settings('openai:source') == {'max_tokens': 64}


@pytest.mark.parametrize('answer', [TextInputResult(cancelled=True), typed('')])
async def test_duplicate_model_cancel_creates_nothing(tmp_path: Path, answer: TextInputResult) -> None:
    context, _ = make_context(tmp_path)
    context.set_setting(['model', 'openai:source'])
    context.store.save_model_settings('openai:source', {'max_tokens': 64})
    before = context.store.models()
    script = Script(
        lists=[pick(DuplicateModel(name='openai:source')), CLOSE],
        choices=[],
        texts=[answer],
    )
    assert await model_command(context, [], console=QUIET, runners=script.runners) == 'No changes.'
    assert context.store.models() == before
    assert context.store.model_settings('openai:source') == {'max_tokens': 64}


def test_renaming_preserves_unknown_database_rows(tmp_path: Path) -> None:
    store = SettingsStore(tmp_path / 'config.db')
    store.add_model(name='openai:old')
    with closing(sqlite3.connect(store.path)) as connection, connection:
        connection.execute('INSERT INTO settings VALUES (?, ?)', ('future_setting', 'future encoding'))
        connection.execute('INSERT INTO model_chains VALUES (?, ?)', ('future_chain', '{"future": true}'))
    store.rename_model(old='openai:old', new='openai:new')
    store.rename_model(old='openai:new', new='openai:new')
    with closing(sqlite3.connect(store.path)) as connection, connection:
        assert connection.execute('SELECT value_json FROM settings WHERE key = ?', ('future_setting',)).fetchone() == (
            'future encoding',
        )
        assert connection.execute(
            'SELECT models_json FROM model_chains WHERE name = ?', ('future_chain',)
        ).fetchone() == ('{"future": true}',)


def test_edit_decision_model_id_follows_saved_setting(tmp_path: Path) -> None:
    context, _ = make_context(tmp_path)
    context.set_setting(['run.decision_model', 'system-one:old'])
    context.rename_model('system-one:old', 'system-one:new')
    assert context.settings.decision_model == 'system-one:new'
    assert context.store.load().decision_model == 'system-one:new'


@pytest.mark.parametrize('running', [False, True])
def test_live_model_references_and_project_pins(tmp_path: Path, running: bool) -> None:
    context, _ = make_context(tmp_path)
    context.store.add_model(name='openai:old')
    other = CommandContext(settings=context.store.load(), store=context.store, apply_setting=lambda key, settings: None)
    other.set_setting(['model', 'openai:old'])
    other.project = ProjectSettings(path=tmp_path / '.pax' / 'settings.json', overrides={'model': 'openai:old'})
    other.identity_busy = lambda: running
    context.model_contexts = lambda: [other]
    source = ModelSettingsSource(context.store, 'openai:old', rename_model=context.rename_model)
    row = next(row for row in source.rows() if row.key == 'model_id')
    message = source.apply(row, 'new')
    if running:
        assert 'all active turns, forks and tasks finish' in message
        assert other.settings.model == 'openai:old'
        assert context.store.load().model == 'openai:old'
    else:
        # A project file pinning `model` refuses the rename before anything changes.
        assert str(other.project.path) in message and 'still pins openai:old' in message
        assert 'Nothing was changed' in message
        assert other.settings.model == 'openai:old'
        assert context.store.load().model == 'openai:old'
        assert 'openai:new' not in context.store.models()
        assert other.project.overrides == {'model': 'openai:old'}


@pytest.mark.parametrize('shortcut', ['ctrl-e', 'ctrl-r'])
def test_picker_keys_on_an_ordinary_model(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, shortcut: str) -> None:
    context, _ = make_context(tmp_path)
    context.set_setting(['model', 'openai:deployment'])
    pressed = iter([shortcut])
    monkeypatch.setattr('pydantic_ai_pax.ui.menus.model_picker.menu_key', lambda: next(pressed))
    result = build_model_picker(context).run()
    assert result.item is not None
    assert result.item.value == EditModel(name='openai:deployment', label_only=shortcut == 'ctrl-r')


def test_picker_duplicate_key_only_acts_on_ordinary_models(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    context, _ = make_context(tmp_path)
    context.set_setting(['model', 'openai:deployment'])
    context.store.save_chain(name='best', models=['openai:deployment'])
    for focus in ('openai:deployment', 'chain:best', ModelPickerAction.ADD, ModelPickerAction.NEW_CHAIN):
        pressed = iter(['ctrl-y', 'escape'])
        monkeypatch.setattr('pydantic_ai_pax.ui.menus.model_picker.menu_key', lambda: next(pressed))
        result = build_model_picker(context, focus=focus).run()
        if focus == 'openai:deployment':
            assert result.item is not None and result.item.value == DuplicateModel(name='openai:deployment')
        else:
            assert result.cancelled


async def test_custom_creation_from_a_provider_catalog_and_cancelled_creation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    context, _ = make_context(tmp_path)
    pressed = iter(['home', 'enter', 'home', 'enter'])
    monkeypatch.setattr('pydantic_ai_pax.ui.menus.model_menu.menu_key', lambda: next(pressed))
    custom = model_menu.ModelMenu(context, provider='openai').build().run()
    script = Script(lists=[pick('openai'), custom, CLOSE], choices=[], texts=[typed('deployment'), typed('')])
    assert 'Saved model' in await model_command(context, ['add'], console=QUIET, runners=script.runners)
    assert context.settings.model == 'openai:deployment'
    before = context.store.models()
    custom = model_menu.ModelMenu(context).build_providers().run()
    cancelled = Script(lists=[custom, CLOSE], choices=[], texts=[TextInputResult(cancelled=True)])
    assert await model_command(context, ['add'], console=QUIET, runners=cancelled.runners) == 'No changes.'
    assert context.store.models() == before
    dialogs = ScriptedDialogs([Pick(value='custom'), Back(), Back()])
    assert await add_model(context, dialogs) == []
    assert not dialogs.unused


def test_model_id_change_rolls_back_if_storage_rejects_the_move(tmp_path: Path) -> None:
    context, _ = make_context(tmp_path)
    context.set_setting(['model', 'openai:old'])
    context.store.save_model_settings('openai:old', {'thinking': 'high'})
    with closing(sqlite3.connect(context.store.path)) as connection, connection:
        connection.execute(
            "CREATE TRIGGER reject_move BEFORE INSERT ON model_settings BEGIN SELECT RAISE(ABORT, 'rejected'); END"
        )
    with pytest.raises(sqlite3.IntegrityError, match='rejected'):
        context.rename_model('openai:old', 'openai:new')
    reopened = SettingsStore(context.store.path)
    assert 'openai:old' in reopened.models() and 'openai:new' not in reopened.models()
    assert reopened.model_settings('openai:old') == {'thinking': 'high'}
    assert context.settings.model == reopened.load().model == 'openai:old'


@pytest.mark.parametrize('model_id', ['bad id', 'bad\x1b[0m', 'taken'])
async def test_custom_wizard_rejects_invalid_ids_before_writing(tmp_path: Path, model_id: str) -> None:
    context, _ = make_context(tmp_path)
    context.store.add_model(name='openai:taken')
    before = context.store.models()
    script = Script(lists=[], choices=[], texts=[typed(model_id)])
    with pytest.raises(ValueError, match=r'spaces or control|already has'):
        await create_custom_model(context, TerminalDialogs(script.runners), provider='openai')
    assert context.store.models() == before


async def test_custom_wizard_rechecks_the_sdk_before_writing(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    context, _ = make_context(tmp_path)

    def missing(name: str) -> None:
        raise ValueError('Provider SDK missing')

    monkeypatch.setattr('pydantic_ai_pax.models.model_catalog.check_installed', missing)
    script = Script(lists=[], choices=[], texts=[typed('deployment')])
    with pytest.raises(ValueError, match='Provider SDK missing'):
        await create_custom_model(context, TerminalDialogs(script.runners), provider='openai')
    assert 'openai:deployment' not in context.store.models()


async def test_custom_wizard_rejects_a_bad_provider_and_empty_id(tmp_path: Path) -> None:
    context, _ = make_context(tmp_path)
    with pytest.raises(ValueError, match='provider prefix'):
        await create_custom_model(context, ScriptedDialogs([]), provider='bad provider')
    for value in ('', '   '):
        script = Script(lists=[], choices=[], texts=[typed(value)])
        assert await create_custom_model(context, TerminalDialogs(script.runners), provider='openai') is None


def test_renaming_references_preserves_unknown_chain_shapes() -> None:
    values: dict[str, JsonValue] = {'models.chains': {'future': {'model': 'openai:old'}, 'unchanged': ['openai:other']}}
    assert renamed_references(values, old='openai:old', new='openai:new') == {}
    assert values == {'models.chains': {'future': {'model': 'openai:old'}, 'unchanged': ['openai:other']}}


@pytest.mark.parametrize('text', ['bad\nlabel', 'bad\x7flabel', 'bad\x82label'])
def test_display_labels_reject_terminal_controls(text: str) -> None:
    assert display_label_problem(text)


def test_display_labels_keep_unicode_text() -> None:
    assert display_label_problem('Forecast ☀') is None


@pytest.mark.parametrize(
    'plugin_id,settings,location',
    [
        (
            'coder',
            {'delegate_models': {'worker': {'model': 'openai:old', 'description': 'Fast worker'}}},
            'coder.delegate_models[worker].model',
        ),
        ('compaction', {'summarization_model': 'openai:old'}, 'compaction.summarization_model'),
        ('summary', {'summarization_model': 'openai:old'}, 'summary.summarization_model'),
    ],
)
def test_plugin_pins_refuse_id_changes_atomically(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, plugin_id: str, settings: dict[str, JsonValue], location: str
) -> None:
    context, applied = make_context(tmp_path)
    context.set_setting(['model', 'openai:old'])
    context.set_setting(['sessions.naming_model', 'openai:old'])
    context.set_setting(['models.chains', '{"configured": ["openai:old", "openai:backup"]}'])
    context.store.save_chain(name='fallback', models=['openai:old', 'openai:backup'])
    saved: dict[str, JsonValue] = {'display_name': 'Work', 'thinking': 'high', 'future_setting': 7}
    context.store.save_model_settings('openai:old', saved)
    plugin = PluginSettings(id=plugin_id, factory=f'pydantic_ai_pax.builtin_plugins.{plugin_id}', settings=settings)
    context.store.save_plugin(plugin)
    with closing(sqlite3.connect(context.store.path)) as database:
        before = tuple(database.iterdump())
    settings_before, applied_before = context.settings, applied.copy()
    source = ModelSettingsSource(context.store, 'openai:old', rename_model=context.rename_model)
    row = next(row for row in source.rows() if row.key == 'model_id')
    statements: list[str] = []
    original_connect = sqlite3.connect

    def traced_connect(database: str | Path, *, timeout: float = 5) -> sqlite3.Connection:
        connection = original_connect(database, timeout=timeout)
        connection.set_trace_callback(statements.append)
        return connection

    with monkeypatch.context() as patch:
        patch.setattr(sqlite3, 'connect', traced_connect)
        message = source.apply(row, 'new')
    assert location in message
    assert '/plugins configure NAME' in message
    assert '/plugins remove NAME then /plugins add NAME MODULE JSON' in message
    assert not any(statement.lstrip().upper().startswith(('INSERT', 'UPDATE', 'DELETE')) for statement in statements)
    with closing(sqlite3.connect(context.store.path)) as database:
        assert tuple(database.iterdump()) == before
    assert context.settings == settings_before
    assert applied == applied_before
    assert source.model == 'openai:old'
    context.store.save_plugin(plugin.model_copy(update={'settings': {}}))
    assert 'Saved provider model ID' in source.apply(row, 'new')
    assert context.settings.model == context.store.load().model == 'openai:new'
    assert context.settings.session_namer_model == context.store.load().session_namer_model == 'openai:new'
    assert (
        context.settings.chains['configured']
        == context.store.load().chains['configured']
        == ['openai:new', 'openai:backup']
    )
    assert context.store.model_settings('openai:new') == saved
    assert context.store.model_settings('openai:old') == {}
    assert context.store.chains()['fallback'] == ['openai:new', 'openai:backup']


@pytest.mark.parametrize(
    'plugin_id,settings,location',
    [
        ('coder', {'delegate_models': {'worker': {'model': 'openai:old'}}}, 'coder.delegate_models[worker].model'),
        ('coder', {'sub_agent_models': {'worker': {'model': 'openai:old'}}}, 'coder.sub_agent_models[worker].model'),
        ('advisor', {'model': 'openai:old'}, 'advisor.model'),
        ('compaction', {'summarization_model': 'openai:old'}, 'compaction.summarization_model'),
    ],
)
def test_project_plugin_pin_is_a_visible_refusal(
    tmp_path: Path, plugin_id: str, settings: dict[str, JsonValue], location: str
) -> None:
    context, applied = make_context(tmp_path)
    context.set_setting(['model', 'openai:old'])
    context.set_setting(['sessions.naming_model', 'openai:old'])
    context.set_setting(['models.chains', '{"configured": ["openai:old", "openai:backup"]}'])
    context.store.save_chain(name='fallback', models=['openai:old', 'openai:backup'])
    saved: dict[str, JsonValue] = {'display_name': 'Work', 'thinking': 'high', 'future_setting': 7}
    context.store.save_model_settings('openai:old', saved)
    context.project = ProjectSettings(
        path=tmp_path / '.pax' / 'settings.json',
        plugins=(
            PluginSettings(id=plugin_id, factory=f'pydantic_ai_pax.builtin_plugins.{plugin_id}', settings=settings),
        ),
    )
    other = PluginSettings(id='saved-summary', factory='example:Plugin', settings={'summarization_model': 'openai:old'})
    context.store.save_plugin(other)
    with closing(sqlite3.connect(context.store.path)) as database:
        before = tuple(database.iterdump())
    live_before = context.settings, context.project, applied.copy()
    assert context.rename_model('openai:old', 'openai:old') == ''
    source = model_menu.ModelMenu(context).settings_menu('openai:old').source
    assert isinstance(source, ModelSettingsSource)
    row = next(row for row in source.rows() if row.key == 'model_id')
    assert source.apply(row, 'old') == 'No changes.'
    with pytest.raises(ValueError, match=r'plugins\[\]\.settings.*?/reload') as error:
        context.rename_model('openai:old', 'openai:new')
    assert location in str(error.value)
    assert str(context.project.path) in str(error.value)
    assert 'saved-summary.summarization_model' in str(error.value)
    assert '/plugins configure NAME' in str(error.value)
    with closing(sqlite3.connect(context.store.path)) as database:
        assert tuple(database.iterdump()) == before
    assert (context.settings, context.project, applied) == live_before
    context.project = ProjectSettings(path=context.project.path)
    context.store.save_plugin(other.model_copy(update={'settings': {}}))
    assert 'Saved provider model ID' in source.apply(row, 'new')
    assert context.settings.model == context.store.load().model == 'openai:new'
    assert context.settings.session_namer_model == context.store.load().session_namer_model == 'openai:new'
    assert (
        context.settings.chains['configured']
        == context.store.load().chains['configured']
        == ['openai:new', 'openai:backup']
    )
    assert context.store.chains()['fallback'] == ['openai:new', 'openai:backup']
    assert context.store.model_settings('openai:new') == saved
    assert context.store.model_settings('openai:old') == {}


@pytest.mark.parametrize(
    'plugin_id,settings',
    [
        ('coder', None),
        ('coder', {'delegate_models': {'a': 'future', 'b': {'model': 'other'}}}),
        ('compaction', {'summarization_model': 'other'}),
        ('workspaces', {'kinds': {'worktree': {'model': 'openai:old'}}}),
    ],
)
def test_plugin_pin_detection_preserves_unrelated_and_retired_fields(
    tmp_path: Path, plugin_id: str, settings: JsonValue
) -> None:
    assert plugin_model_pins(plugin_id, settings, model='openai:old') == []
    if isinstance(settings, dict):
        context, _ = make_context(tmp_path)
        context.set_setting(['model', 'openai:old'])
        plugin = PluginSettings(id=plugin_id, factory='example:Plugin', settings=settings)
        context.store.save_plugin(plugin)
        context.rename_model('openai:old', 'openai:new')
        # Main now loads the retired `workspaces` declaration under its built-in `worktrees` id.
        assert [saved.settings for saved in context.store.plugins()] == [settings]
        assert context.store.load().model == 'openai:new'


def test_identity_change_rechecks_activity_before_commit(tmp_path: Path) -> None:
    context, applied = make_context(tmp_path)
    context.set_setting(['model', 'openai:old'])
    context.set_setting(['run.decision_model', 'system-one:old'])
    context.set_setting(['sessions.naming_model', 'openai:old'])
    context.set_setting(['models.chains', '{"configured": ["openai:old", "openai:backup"]}'])
    context.store.save_model_settings('openai:old', {'display_name': 'Work', 'future_field': 7})
    context.store.save_chain(name='team', models=['openai:old', 'openai:backup'])
    settings_before = context.settings
    applied_before = applied.copy()
    with closing(sqlite3.connect(context.store.path)) as database:
        database_before = tuple(database.iterdump())
    checks = iter([False, True])
    context.identity_busy = lambda: next(checks)
    with pytest.raises(ValueError, match='all active turns, forks and tasks finish'):
        context.rename_model('openai:old', 'openai:new')
    with closing(sqlite3.connect(context.store.path)) as database:
        assert tuple(database.iterdump()) == database_before
    assert context.settings == settings_before
    assert applied == applied_before
    assert context.settings.model == context.store.load().model == 'openai:old'
    assert context.store.model_settings('openai:old') == {'display_name': 'Work', 'future_field': 7}
    assert context.store.model_settings('openai:new') == {}
    assert context.store.chains() == {'team': ['openai:old', 'openai:backup']}
    assert 'openai:new' not in context.store.models()


async def test_background_fork_blocks_identity_but_not_settings(tmp_path: Path) -> None:

    model = test_forks.Model()
    shell = test_forks.shell_for(tmp_path, model, io.StringIO())
    context = shell.context
    context.store.add_model(name='openai:old')
    context.store.save_model_settings('openai:old', {'max_tokens': 5})
    try:
        await shell.commands.execute_async('/fork block')
        await model.started.wait()
        assert not shell.turning and shell.forks.records[0].status == 'running'
        with pytest.raises(ValueError, match='all active turns, forks and tasks finish'):
            context.rename_model('openai:old', 'openai:new')
        source = ModelSettingsSource(context.store, 'openai:old', rename_model=context.rename_model)
        rows = {row.key: row for row in source.rows()}
        source.apply(rows['display_name'], 'Work')
        source.apply(rows['max_tokens'], '11')
        assert context.store.model_settings('openai:old') == {'max_tokens': 11, 'display_name': 'Work'}
        assert 'openai:new' not in context.store.models()
        model.release.set()
        await shell.forks.records[0].task
        context.rename_model('openai:old', 'openai:new')
        assert context.store.model_settings('openai:new') == {'max_tokens': 11, 'display_name': 'Work'}
    finally:
        model.release.set()
        await shell.forks.records[0].task
        await shell.close('exit')


async def test_background_delegated_task_blocks_identity(tmp_path: Path) -> None:
    from pydantic_ai_harness.sub_agents import DelegationTask

    shell = test_forks.shell_for(tmp_path, test_forks.Model(), io.StringIO())
    started, release = asyncio.Event(), asyncio.Event()

    async def run(record: DelegationTask) -> str:
        started.set()
        await release.wait()
        return 'done'

    context = shell.context
    context.set_setting(['model', 'openai:old'])
    context.store.save_model_settings('openai:old', {'max_tokens': 5})
    try:
        async with shell.tasks.owner.opened():
            await shell.tasks.owner.delegate(
                agent_name='worker',
                prompt='work',
                conversation_id=shell.session.summary.id,
                model='openai:old',
                background=True,
                resume=None,
                run=run,
            )
            try:
                await started.wait()
                assert not shell.turning and shell.tasks.running()
                with pytest.raises(ValueError, match='all active turns, forks and tasks finish'):
                    context.rename_model('openai:old', 'openai:new')
                assert context.settings.model == context.store.load().model == 'openai:old'
                assert context.store.model_settings('openai:old') == {'max_tokens': 5}
                assert 'openai:new' not in context.store.models()
            finally:
                release.set()
                await shell.tasks.owner.wait_children(None)
        context.rename_model('openai:old', 'openai:new')
        assert context.settings.model == 'openai:new'
    finally:
        await shell.close('exit')


async def test_pooled_fallback_chain_blocks_a_member_identity_edit(tmp_path: Path) -> None:
    from pydantic_ai.models.function import FunctionModel
    from pydantic_ai_pax.models.accounts import remember
    from pydantic_ai_pax.plugins import ModelProvider, TurnStart
    from tests.pax.test_accounts import plugin_login

    model = test_forks.Model()
    shell = test_forks.shell_for(tmp_path, model, io.StringIO())
    context = shell.context
    login = plugin_login(name='claude-code', models=('claude-code:deployment',))
    for profile in ('work', 'side'):
        remember(context.store, login='claude-code', profile=profile, plugin=login)
    context.store.save_chain(name='team', models=['claude-code@*:deployment', 'test'])
    context.set_setting(['model', 'chain:team'])
    providers: dict[str, ModelProvider] = {
        'claude-code': ModelProvider(
            prefix='claude-code',
            resolve=lambda name: FunctionModel(stream_function=model.respond),
            resolve_profile=lambda name, profile: FunctionModel(stream_function=model.respond),
        ),
    }
    resolver = ModelResolver(console=QUIET, store=context.store, plugins=lambda: providers)
    assert await resolver.expand('chain:team') == ['claude-code@work:deployment', 'claude-code@side:deployment', 'test']
    shell.session.resolve_model, shell.session.expand_model = resolver.resolve, resolver.expand
    context.store.save_model_settings('claude-code@side:deployment', {'max_tokens': 5})
    turn = asyncio.create_task(shell.run_turn(TurnStart(text='block'), headless=True))
    try:
        await model.started.wait()
        assert shell.turning
        with pytest.raises(ValueError, match='all active turns, forks and tasks finish'):
            context.rename_model('claude-code@side:deployment', 'claude-code@side:new')
        assert context.store.model_settings('claude-code@side:deployment') == {'max_tokens': 5}
        assert 'claude-code@side:new' not in context.store.models()
        assert context.store.chains() == {'team': ['claude-code@*:deployment', 'test']}
        source = ModelSettingsSource(context.store, 'claude-code@side:deployment', rename_model=context.rename_model)
        rows = {row.key: row for row in source.rows()}
        assert source.apply(rows['display_name'], 'Work').startswith('Saved display label')
        assert source.apply(rows['max_tokens'], '11').startswith('Saved max_tokens')
        assert context.store.model_settings('claude-code@side:deployment') == {'max_tokens': 11, 'display_name': 'Work'}
        assert shell.turning
    finally:
        model.release.set()
        await turn
        await shell.close('exit')


async def test_identity_migration_preserves_each_live_sessions_chain_settings(tmp_path: Path) -> None:
    fleet = Fleet(tmp_path, load_plugins=False, builtin=())
    runtimes = tuple(fleet.build(fleet.folder(name)) for name in ('a', 'b', 'c'))
    configurations: tuple[dict[str, list[str]], ...] = (
        {'alpha': ['openai:old', 'openai:backup']},
        {'beta': ['openai:old', 'openai:backup']},
        {'gamma': ['openai:other', 'openai:backup']},
    )
    try:
        for runtime, chains in zip(runtimes, configurations):
            runtime.context.settings = Settings(model='openai:old', chains=chains)
        runtimes[0].context.store.add_model(name='openai:old')
        runtimes[0].context.rename_model('openai:old', 'openai:new')
        assert runtimes[0].context.settings.chains == {'alpha': ['openai:new', 'openai:backup']}
        assert runtimes[1].context.settings.chains == {'beta': ['openai:new', 'openai:backup']}
        assert runtimes[2].context.settings.chains == {'gamma': ['openai:other', 'openai:backup']}
    finally:
        for runtime in runtimes:
            await runtime.close('exit')


@pytest.mark.parametrize('cancel', [False, True])
async def test_custom_model_after_returning_from_settings(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, cancel: bool
) -> None:
    context, _ = make_context(tmp_path)
    context.set_setting(['model', 'openai:old'])
    pressed = iter(['tab', 'home', 'enter'])
    monkeypatch.setattr('pydantic_ai_pax.ui.menus.model_menu.menu_key', lambda: next(pressed))
    menu = model_menu.ModelMenu(context, provider='openai')
    edit = menu.build(menu.index_of('openai:old')).run()
    custom = menu.build().run()
    script = Script(
        lists=[pick('openai'), edit, CLOSE, custom, *([CLOSE, CLOSE] if cancel else [CLOSE])],
        choices=[],
        texts=[TextInputResult(cancelled=True)] if cancel else [typed('after-settings'), typed('Work')],
    )
    result = await model_menu.open_add_model_menu(context, console=QUIET, runners=script.runners)
    assert context.settings.model == ('openai:old' if cancel else 'openai:after-settings')
    assert ('openai:after-settings' in context.store.models()) is not cancel
    assert 'Saved model' in result if not cancel else result == 'No changes.'


@pytest.mark.parametrize('field', ['api_key', 'base_url'])
@pytest.mark.usefixtures('model_keys')
async def test_model_id_edit_preserves_inherited_connection_setting(tmp_path: Path, field: str) -> None:
    context, _ = make_context(tmp_path)
    old, new = 'deepseek@default:old', 'deepseek@default:new'
    inherited = 'WORK_KEY' if field == 'api_key' else 'https://example.com/v1'
    inherited_settings: dict[str, JsonValue] = {field: inherited}
    exact_settings: dict[str, JsonValue] = (
        {'base_url': 'https://example.com/v1'} if field == 'api_key' else {'api_key': 'WORK_KEY'}
    )
    context.store.save_model_settings('deepseek:old', inherited_settings)
    context.store.save_model_settings(old, exact_settings)
    resolver = ModelResolver(console=QUIET, store=context.store)
    before = await resolved_model(resolver, old)
    assert before.client.api_key == 'sk-work'
    assert before.base_url is not None and before.base_url.rstrip('/') == 'https://example.com/v1'
    context.rename_model(old, new)
    after = await resolved_model(resolver, new)
    assert after.client.api_key == before.client.api_key
    assert after.base_url == before.base_url
    assert after.model_name == 'new'


@pytest.mark.parametrize('project', [False, True])
def test_plugin_pin_messages_escape_terminal_controls(tmp_path: Path, project: bool) -> None:
    context, _ = make_context(tmp_path)
    old = 'openai:old'
    context.set_setting(['model', old])
    declaration = PluginSettings(
        id='custom\x1b[2J',
        factory='example:Plugin',
        enabled=False,
        settings={'summarization_model': old, 'delegate_models': {'worker\x1b[0m': {'model': old}}},
    )
    if project:
        context.project = ProjectSettings(path=tmp_path / '.pax' / 'settings.json', plugins=(declaration,))
    else:
        context.store.save_plugin(declaration)
    with pytest.raises(ValueError) as caught:
        context.rename_model(old, 'openai:new')
    assert '\x1b' not in str(caught.value)
    assert context.store.load().model == old
    assert 'openai:new' not in context.store.models()


@pytest.mark.parametrize(
    ('model', 'inherited_model'),
    [
        ('deepseek@work:old', 'deepseek@*:old'),
        ('deepseek@work:old', 'deepseek:old'),
        ('deepseek:old', 'deepseek@*:old'),
    ],
)
@pytest.mark.usefixtures('model_keys')
async def test_model_id_edit_carries_inherited_endpoint_without_exact_settings(
    tmp_path: Path, model: str, inherited_model: str
) -> None:
    context, _ = make_context(tmp_path)
    endpoint = 'https://example.com/v1'
    context.store.save_model_settings(inherited_model, {'base_url': endpoint})
    new = model.replace(':old', ':new')
    resolver = ModelResolver(console=QUIET, store=context.store)
    assert context.store.model_settings(model) == {}
    before = await resolved_model(resolver, model)
    assert before.base_url is not None and before.base_url.rstrip('/') == endpoint
    context.rename_model(model, new)
    after = await resolved_model(resolver, new)
    assert after.base_url == before.base_url
    assert after.client.api_key == before.client.api_key
    assert after.model_name == 'new'
    assert context.store.model_settings(inherited_model) == {'base_url': endpoint}


@pytest.mark.parametrize('field', ['api_key', 'base_url'])
def test_model_id_edit_rejects_new_inherited_connection_without_writes(tmp_path: Path, field: str) -> None:
    context, _ = make_context(tmp_path)
    old, new = 'deepseek@default:old', 'deepseek@default:new'
    context.set_setting(['model', old])
    context.store.save_model_settings(old, {'display_name': 'Work', 'temperature': 0.5})
    inherited: dict[str, JsonValue] = {field: 'WORK_KEY' if field == 'api_key' else 'https://example.com/v1'}
    context.store.save_model_settings('deepseek:new', inherited)
    context.store.save_chain(name='team', models=[old, 'test'])
    before = context.store.load()
    with pytest.raises(ValueError, match=f'inherits a different {field}'):
        context.rename_model(old, new)
    assert context.store.load() == before
    assert context.settings.model == old
    assert context.store.model_settings(old) == {'display_name': 'Work', 'temperature': 0.5}
    assert context.store.model_settings('deepseek:new') == inherited
    assert new not in context.store.models()
    assert context.store.model_settings(new) == {}
    assert context.store.chains() == {'team': [old, 'test']}


@pytest.mark.usefixtures('model_keys')
async def test_model_id_edit_preserves_dependent_connection_bindings(tmp_path: Path) -> None:
    context, _ = make_context(tmp_path)
    context.store.save_model_settings('deepseek:old', {'api_key': 'PROXY_KEY'})
    context.store.save_model_settings('deepseek@default:old', {'base_url': 'https://example.com/v1'})
    resolver = ModelResolver(console=QUIET, store=context.store)
    assert (await resolved_model(resolver, 'deepseek@default:old')).client.api_key == 'sk-proxy'
    with pytest.raises(ValueError, match='depend'):
        context.rename_model('deepseek:old', 'deepseek:new')
    assert (await resolved_model(resolver, 'deepseek@default:old')).client.api_key == 'sk-proxy'
    assert context.store.model_settings('deepseek:old') == {'api_key': 'PROXY_KEY'}
    assert context.store.model_settings('deepseek:new') == {}


@pytest.mark.parametrize('direction', ['old', 'new'])
@pytest.mark.parametrize(
    'source',
    [
        'entry',
        'settings',
        'selected',
        'naming',
        'decision',
        'chain',
        'setting-chain',
        'plugin',
        'project-plugin',
        'project',
        'live',
        'live-chain',
    ],
)
def test_connection_dependency_guard_checks_persisted_and_live_references(
    tmp_path: Path, source: str, direction: str
) -> None:
    context, _ = make_context(tmp_path)
    old, new = 'system-one:old', 'system-one:new'
    dependent = f'system-one@default:{direction}'
    context.store.save_model_settings(old, {'api_key': 'PROXY_KEY'})
    if source == 'entry':
        context.store.add_model(name=dependent)
    elif source == 'settings':
        context.store.save_model_settings(dependent, {'temperature': 0.5})
    elif source in ('selected', 'naming', 'decision', 'setting-chain'):
        key = {
            'selected': 'model',
            'naming': 'sessions.naming_model',
            'decision': 'run.decision_model',
            'setting-chain': 'models.chains',
        }[source]
        value: JsonValue = {'team': [dependent, 'system-one:backup']} if source == 'setting-chain' else dependent
        with closing(sqlite3.connect(context.store.path)) as connection, connection:
            connection.execute('INSERT OR REPLACE INTO settings VALUES (?, ?)', (key, setting_json(value)))
    elif source == 'chain':
        context.store.save_chain(name='team', models=[dependent, 'system-one:backup'])
    elif source == 'project':
        project_path = tmp_path / '.pax' / 'settings.json'
        project_path.parent.mkdir(parents=True)
        project_path.write_text(setting_json({'model': dependent}))
        context.project = ProjectSettings(path=project_path, overrides={'model': dependent})
    elif source in ('plugin', 'project-plugin'):
        declaration = PluginSettings(
            id='custom',
            factory='example:Plugin',
            enabled=False,
            settings={'delegate_models': {'work': {'model': dependent}}},
        )
        if source == 'plugin':
            context.store.save_plugin(declaration)
        else:
            context.project = ProjectSettings(path=tmp_path / '.pax' / 'settings.json', plugins=(declaration,))
    else:
        other = CommandContext(
            settings=Settings(model=dependent)
            if source == 'live'
            else Settings(chains={'team': [dependent, 'system-one:backup']}),
            store=context.store,
            apply_setting=lambda key, settings: None,
        )
        context.model_contexts = lambda: [other]
    before = context.store.load()
    live_before = context.settings
    with pytest.raises(ValueError, match='dependent model'):
        context.rename_model(old, new)
    assert context.store.load() == before
    assert context.settings == live_before
    assert context.store.model_settings(old) == {'api_key': 'PROXY_KEY'}
    assert context.store.model_settings(new) == {}
    assert new not in context.store.models()
    if source == 'project':
        assert context.project.path is not None
        assert context.project.path.read_text() == setting_json({'model': dependent})


@pytest.mark.parametrize('old', ['deepseek:old', 'deepseek@*:old'])
@pytest.mark.usefixtures('model_keys')
async def test_model_id_edit_protects_dependent_profile_endpoint(tmp_path: Path, old: str) -> None:
    context, _ = make_context(tmp_path)
    dependent = 'deepseek@work:old'
    context.store.save_model_settings(old, {'base_url': 'https://example.com/v1'})
    context.store.add_model(name=dependent)
    resolver = ModelResolver(console=QUIET, store=context.store)
    before = await resolved_model(resolver, dependent)
    assert before.base_url is not None and before.base_url.rstrip('/') == 'https://example.com/v1'
    with pytest.raises(ValueError, match='dependent model'):
        context.rename_model(old, old.replace(':old', ':new'))
    assert (await resolved_model(resolver, dependent)).base_url == before.base_url


@pytest.mark.usefixtures('model_keys')
async def test_explicit_profile_connections_allow_other_model_id_edits(tmp_path: Path) -> None:
    context, _ = make_context(tmp_path)
    context.store.save_model_settings('deepseek:old', {'api_key': 'PROXY_KEY'})
    context.store.save_model_settings(
        'deepseek@default:old', {'api_key': 'OWN_KEY', 'base_url': 'https://example.com/v1'}
    )
    context.store.save_model_settings('deepseek@Invalid:old', {'future': True})
    context.rename_model('deepseek:old', 'deepseek:new')
    resolver = ModelResolver(console=QUIET, store=context.store)
    assert (await resolved_model(resolver, 'deepseek@default:old')).client.api_key == 'sk-own'
    assert context.store.model_settings('deepseek:new') == {'api_key': 'PROXY_KEY'}
    assert context.store.model_settings('deepseek@Invalid:old') == {'future': True}


def test_model_reference_inventory_ignores_unknown_shapes_and_history() -> None:
    values: dict[str, JsonValue] = {
        'model': 'one',
        'sessions.naming_model': 'two',
        'models.chains': {'team': ['one', 4], 'future': True},
        'history': 'ignored',
    }
    plugins: list[JsonValue] = [
        None,
        {},
        {
            'summarization_model': 'three',
            'delegate_models': {'work': {'model': 'four'}, 'future': False, 'unknown': {'model': 4}},
        },
    ]
    assert model_references(values, plugins=plugins) == {'one', 'two', 'three', 'four'}


@pytest.mark.usefixtures('model_keys')
async def test_connection_dependency_guard_includes_default_account_from_pool(tmp_path: Path) -> None:
    context, _ = make_context(tmp_path)
    settings = Settings.model_validate({'accounts': [{'account': 'deepseek'}]})
    context.store.save_model_settings('deepseek:old', {'api_key': 'PROXY_KEY'})
    context.store.add_model(name='deepseek@*:old')
    resolver = ModelResolver(console=QUIET, store=context.store, settings=lambda: settings)
    assert await resolver.expand('deepseek@*:old') == ['deepseek@default:old']
    assert (await resolved_model(resolver, 'deepseek@*:old')).client.api_key == 'sk-proxy'
    with pytest.raises(ValueError, match='dependent model'):
        context.rename_model('deepseek:old', 'deepseek:new')
    assert (await resolved_model(resolver, 'deepseek@*:old')).client.api_key == 'sk-proxy'


@pytest.mark.parametrize(
    ('current', 'offered'), [('openai:active', False), ('chain:fast', False), ('openai:active', True)]
)
def test_saved_chains_stay_out_of_the_provider_catalog(tmp_path: Path, current: str, offered: bool) -> None:
    context, _ = make_context(tmp_path)
    context.store.save_chain(name='fast', models=['openai:deployment'])
    context.set_setting(['model', current])
    if offered:
        context.plugin_models = lambda: ('chain:fast',)
    assert 'chain' not in model_menu.ModelMenu(context).providers()
    assert 'chain:fast' in context.models()
    assert context.store.chains() == {'fast': ['openai:deployment']}


@pytest.mark.parametrize('profile', ['default', 'work', '*'])
def test_account_picks_do_not_add_duplicate_catalog_rows(tmp_path: Path, profile: str) -> None:
    context, _ = make_context(tmp_path)
    plain = model_menu.ModelMenu(context, provider='openai').models[0].name
    pinned = plain.replace('openai:', f'openai@{profile}:', 1)
    context.store.add_model(name=pinned)
    context.store.add_model(name='openai@work:custom-deployment')
    context.store.add_model(name='openai:plain-deployment')
    menu = model_menu.ModelMenu(context, provider='openai')
    names = {model.name for model in menu.models}
    assert plain in names
    assert pinned not in names
    assert 'openai@work:custom-deployment' not in names
    assert 'openai:plain-deployment' in names
    assert pinned in context.models()
    context.set_setting(['model', pinned])
    assert pinned in {model.name for model in model_menu.ModelMenu(context, provider='openai').models}


def test_add_model_defaults_to_a_provider_and_catalog_model(tmp_path: Path) -> None:
    context, _ = make_context(tmp_path)
    menu = model_menu.ModelMenu(context, provider='openai')
    highlighted = menu.build(menu.index_of(context.settings.model)).highlighted
    assert highlighted is not None
    assert highlighted.value == menu.models[0].name
    default = menu.build().highlighted
    assert default is not None
    assert default.value == menu.models[0].name
    provider = menu.build_providers().highlighted
    assert provider is not None
    assert provider.value == menu.providers()[0]
    empty_menu = model_menu.ModelMenu(context, provider='not-a-provider')
    assert empty_menu.index_of(None) == 0
    empty = empty_menu.build().highlighted
    assert empty is not None
    assert empty.label == 'Custom model...'


def test_display_label_is_not_a_request_setting_in_previews(tmp_path: Path) -> None:
    context, _ = make_context(tmp_path)
    context.store.add_model(name='openai:custom', settings={'display_name': 'Work', 'temperature': 0.5})
    menu = model_menu.ModelMenu(context)
    item = next(item for item in menu.items() if item.value == 'openai:custom')
    details = menu.details(item)
    summary = model_menu.model_settings_summary(store=context.store, model='openai:custom')
    assert 'Work (openai:custom)' in summary
    assert 'temperature=0.5' in details
    assert 'Temperature: 0.5' in summary
    assert 'display_name=' not in details
    assert 'Display Name:' not in summary
