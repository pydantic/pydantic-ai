"""Guided model creation and cosmetic labels, with request IDs kept separate.

Unit tests, not VCR tests: they drive local menus and the settings store directly and make no model request.
"""

import importlib
import sqlite3
from contextlib import closing
from pathlib import Path
from types import UnionType
from typing import Union, get_args, get_origin

import pytest
from pydantic import BaseModel, JsonValue
from termflow.tui.menu import MenuResult
from termflow.tui.textinput import TextInputResult

from pydantic_ai_pax.config import api_keys
from pydantic_ai_pax.config.builtins import DEFAULT_PLUGINS
from pydantic_ai_pax.config.model_references import _plugin_model_references, model_references  # pyright: ignore[reportPrivateUsage] -- same package
from pydantic_ai_pax.config.settings_store import SettingsStore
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
    EditModel,
    build_model_picker,
    model_command,
)
from tests.pax.dialog_script import Answer, Back, Pick, ScriptedDialogs, Type
from tests.pax.menu_script import QUIET, Script, make_context, pick, typed

CLOSE = MenuResult(cancelled=True)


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


async def test_custom_model_wizard_reasks_the_id_when_the_name_is_taken_at_save(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    context, _ = make_context(tmp_path)
    real_add_model = context.store.add_model
    attempts = iter([True, False])

    def taken_once(*, name: str, settings: dict[str, JsonValue] | None = None) -> None:
        if next(attempts):
            raise ValueError(f'{name!r} already has a saved entry or settings. Nothing was changed.')
        real_add_model(name=name, settings=settings)

    monkeypatch.setattr(context.store, 'add_model', taken_once)
    dialogs = ScriptedDialogs([Type(text='taken'), Type(text='Work'), Type(text='free'), Type(text='Work')])
    assert await create_custom_model(context, dialogs, provider='openai') == 'openai:free'
    assert not dialogs.unused
    assert context.store.model_settings('openai:free') == {'display_name': 'Work'}
    assert context.store.model_settings('openai:taken') == {}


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


async def test_terminal_custom_model_opens_settings_then_selects_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    context, _ = make_context(tmp_path)
    pressed = iter(['home', 'enter'])
    monkeypatch.setattr('pydantic_ai_pax.ui.menus.model_menu.menu_key', lambda: next(pressed))
    custom = model_menu.ModelMenu(context).build_providers().run()
    script = Script(
        lists=[custom, pick('base_url'), pick('api_key'), pick('max_tokens'), CLOSE],
        choices=[pick(ADD)],
        texts=[
            typed('openai'),
            typed('old'),
            typed('Work'),
            typed('https://gateway.example/v1'),
            typed('work'),
            typed('sk-custom-test'),
            typed('42'),
        ],
    )
    result = await model_command(context, ['add'], console=QUIET, runners=script.runners)
    assert 'Saved model' in result
    assert context.settings.model == 'openai:old'
    assert 'openai:old' in context.store.models()
    assert SettingsStore(context.store.path).model_settings('openai:old') == {
        'display_name': 'Work',
        'base_url': 'https://gateway.example/v1',
        'api_key': 'WORK',
        'max_tokens': 42,
    }
    assert api_keys.load_keys()['WORK'].get_secret_value() == 'sk-custom-test'
    assert 'sk-custom-test' not in result
    assert model_label(context.store, 'openai:old') == 'Work (openai:old)'


async def test_ordinary_picker_actions_return_to_the_updated_model(tmp_path: Path) -> None:
    context, _ = make_context(tmp_path)
    old = 'openai:old'
    context.set_setting(['model', old])
    lists = [pick(EditModel(name=old, label_only=True)), CLOSE]
    script = Script(lists=lists, choices=[], texts=[typed('Work')])
    assert 'Saved' in await model_command(context, [], console=QUIET, runners=script.runners)
    assert context.settings.model == old
    assert model_label(context.store, context.settings.model).startswith('Work')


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


@pytest.mark.parametrize('shortcut', ['ctrl-e', 'ctrl-r'])
def test_picker_keys_on_an_ordinary_model(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, shortcut: str) -> None:
    context, _ = make_context(tmp_path)
    context.set_setting(['model', 'openai:deployment'])
    pressed = iter([shortcut])
    monkeypatch.setattr('pydantic_ai_pax.ui.menus.model_picker.menu_key', lambda: next(pressed))
    result = build_model_picker(context).run()
    assert result.item is not None
    assert result.item.value == EditModel(name='openai:deployment', label_only=shortcut == 'ctrl-r')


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


@pytest.mark.parametrize('text', ['bad\nlabel', 'bad\x7flabel', 'bad\x82label'])
def test_display_labels_reject_terminal_controls(text: str) -> None:
    assert display_label_problem(text)


def test_display_labels_keep_unicode_text() -> None:
    assert display_label_problem('Forecast ☀') is None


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
    assert ('openai:after-settings' in context.store.models()) == (not cancel)
    if cancel:
        assert result == 'No changes.'
    else:
        assert 'Saved model' in result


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
            'model': 'five',
            'summarization_model': 'three',
            'delegate_models': {'work': {'model': 'four'}, 'future': False, 'unknown': {'model': 4}},
            'sub_agent_models': {'helper': {'model': 'six'}},
        },
    ]
    assert model_references(values, plugins=plugins) == {'one', 'two', 'three', 'four', 'five', 'six'}


def test_every_builtin_plugin_model_field_is_in_the_duplicate_reference_inventory() -> None:
    sentinel = 'sentinel:model'

    def is_str_annotation(annotation: object) -> bool:
        if annotation is str:
            return True
        return get_origin(annotation) in (Union, UnionType) and str in get_args(annotation)

    def has_model_field(model: type[BaseModel]) -> bool:
        field = model.model_fields.get('model')
        return field is not None and is_str_annotation(field.annotation)

    samples: list[JsonValue] = []
    for plugin in DEFAULT_PLUGINS:
        module = importlib.import_module(plugin.factory)
        classes = [
            value
            for value in vars(module).values()
            if isinstance(value, type) and issubclass(value, BaseModel) and value.__module__ == module.__name__
        ]
        for settings_model in classes:
            for name, field in settings_model.model_fields.items():
                annotation = field.annotation
                if 'model' in name and is_str_annotation(annotation):
                    samples.append({name: sentinel})
                elif get_origin(annotation) is dict and len(get_args(annotation)) == 2:
                    value_type = get_args(annotation)[1]
                    if (
                        isinstance(value_type, type)
                        and issubclass(value_type, BaseModel)
                        and has_model_field(value_type)
                    ):
                        samples.append({name: {'w': {'model': sentinel}}})
                elif isinstance(annotation, type) and issubclass(annotation, BaseModel) and has_model_field(annotation):
                    samples.append({name: {'model': sentinel}})
    assert len(samples) >= 3
    for sample in samples:
        assert sentinel in _plugin_model_references(sample)


def test_add_model_with_settings_refuses_a_taken_name(tmp_path: Path) -> None:
    store = SettingsStore(tmp_path / 'config.db')
    store.add_model(name='openai:taken')
    with pytest.raises(ValueError, match='already has a saved entry or settings'):
        store.add_model(name='openai:taken', settings={'max_tokens': 5})
    assert store.model_settings('openai:taken') == {}


def test_duplicate_skips_unreadable_saved_chains_and_unparseable_live_models(tmp_path: Path) -> None:
    store = SettingsStore(tmp_path / 'config.db')
    store.add_model(name='openai:src', settings={'base_url': 'https://example.com/v1'})
    with closing(sqlite3.connect(store.path)) as connection, connection:
        connection.execute("INSERT INTO model_chains VALUES ('broken', 'not json')")
    store.duplicate_model(source='openai:src', name='openai:copy', live_models=['openai@Invalid:copy'])
    assert 'openai:copy' in store.models()


def test_settings_menu_label_problem_and_clear(tmp_path: Path) -> None:
    context, _ = make_context(tmp_path)
    context.store.add_model(name='openai:old')
    source = model_menu.ModelMenu(context).settings_menu('openai:old').source
    assert isinstance(source, ModelSettingsSource)
    rows = {row.key: row for row in source.rows()}
    assert source.apply(rows['display_name'], 'bad\nlabel').startswith('Use a single line')
    assert 'Saved display label' in source.apply(rows['display_name'], 'Work')
    assert model_label(context.store, 'openai:old') == 'Work (openai:old)'
    source.apply(rows['display_name'], '')
    assert context.store.model_settings('openai:old') == {}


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
