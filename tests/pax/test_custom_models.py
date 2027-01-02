"""Guided model creation and cosmetic labels, with request IDs kept separate.

Unit tests, not VCR tests: they drive local menus and the settings store directly and make no model request.
"""

import importlib
import threading
from pathlib import Path
from types import UnionType
from typing import Union, get_args, get_origin

import pytest
from pydantic import BaseModel, JsonValue
from termflow.tui.menu import MenuResult
from termflow.tui.textinput import TextInputResult

from pydantic_ai_pax.config import Settings, api_keys
from pydantic_ai_pax.config.builtins import DEFAULT_PLUGINS
from pydantic_ai_pax.config.credential_store import save_credentials
from pydantic_ai_pax.config.model_references import model_references
from pydantic_ai_pax.config.settings_store import SettingsStore
from pydantic_ai_pax.models.model_catalog import CatalogModel
from pydantic_ai_pax.models.resolver import ModelResolver
from pydantic_ai_pax.ui.menus import model_menu
from pydantic_ai_pax.ui.menus.custom_model_menu import create_custom_model
from pydantic_ai_pax.ui.menus.dialogs import TerminalDialogs
from pydantic_ai_pax.ui.menus.key_menu import ADD
from pydantic_ai_pax.ui.menus.model_identity import (
    display_label,
    display_label_problem,
    provider_problem,
)
from pydantic_ai_pax.ui.menus.model_menu import AddModel, ModelSettingsSource, add_model
from pydantic_ai_pax.ui.menus.model_picker import (
    build_model_picker,
    model_command,
)
from tests.pax.dialog_script import Answer, Back, Pick, ScriptedDialogs, Type
from tests.pax.menu_script import QUIET, Script, make_context, pick, typed

CLOSE = MenuResult(cancelled=True)


async def test_create_custom_model_and_select_without_command_syntax(tmp_path: Path) -> None:
    context, _ = make_context(tmp_path)
    dialogs = ScriptedDialogs(
        [Pick(value=AddModel.CUSTOM.value), Type(text='openai'), Type(text='my-deployment'), Type(text='Work')]
    )
    assert await add_model(context, dialogs) == ['Saved model. Applied.']
    assert not dialogs.unused
    name = 'openai:my-deployment'
    assert context.settings.model == name
    assert name in SettingsStore(context.store.path).models()
    assert display_label(context.store, name) == 'Work (openai:my-deployment)'
    assert 'display_name' not in (context.model_settings(name) or {})
    assert await ModelResolver(console=QUIET, store=context.store).resolve(name) == name
    picker = build_model_picker(context)
    assert picker.highlighted is not None and picker.highlighted.label.startswith('Work (openai:my-deployment)')


@pytest.mark.parametrize(
    ('label', 'stored'),
    [('  Foo  ', {'display_name': 'Foo'}), ('   ', {})],
)
async def test_custom_model_label_is_stripped_before_saving(tmp_path: Path, label: str, stored: dict[str, str]) -> None:
    context, _ = make_context(tmp_path)
    dialogs = ScriptedDialogs([Type(text='my-deployment'), Type(text=label)])
    name = await create_custom_model(context, dialogs, provider='openai')
    assert not dialogs.unused
    assert name == 'openai:my-deployment'
    assert context.store.model_settings(name) == stored


async def test_custom_model_asks_which_account_when_the_provider_has_several(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    context, _ = make_context(tmp_path)
    monkeypatch.setenv('OPENAI_API_KEY', 'sk-test')
    save_credentials(account='openai@team', value='{}')
    context.settings = Settings.model_validate({'accounts': [{'account': 'openai'}, {'account': 'openai@team'}]})
    dialogs = ScriptedDialogs([Type(text='my-deployment'), Type(text='Work'), Pick(value='openai@team:my-deployment')])
    assert await create_custom_model(context, dialogs, provider='openai') == 'openai@team:my-deployment'
    assert not dialogs.unused
    assert [asked.kind for asked in dialogs.asked] == ['text', 'text', 'choose']
    assert context.store.model_settings('openai@team:my-deployment') == {'display_name': 'Work'}


async def test_custom_model_cancelled_at_the_account_choice_saves_nothing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    context, _ = make_context(tmp_path)
    monkeypatch.setenv('OPENAI_API_KEY', 'sk-test')
    save_credentials(account='openai@team', value='{}')
    context.settings = Settings.model_validate({'accounts': [{'account': 'openai'}, {'account': 'openai@team'}]})
    dialogs = ScriptedDialogs([Type(text='my-deployment'), Type(text='Work'), Back()])
    assert await create_custom_model(context, dialogs, provider='openai') is None
    assert not dialogs.unused
    assert 'openai:my-deployment' not in context.store.models()
    assert context.store.model_settings('openai:my-deployment') == {}
    assert context.store.model_settings('openai@team:my-deployment') == {}


def test_menu_items_label_a_settings_only_model(tmp_path: Path) -> None:
    context, _ = make_context(tmp_path)
    context.store.save_model_settings('openai:my-deployment', {'display_name': 'Work'})
    discovered = [CatalogModel(name='openai:my-deployment', provider='openai', label='My Deployment')]
    menu = model_menu.ModelMenu(context, discovered=discovered)
    labels = {item.value: item.label for item in menu.items()}
    assert labels['openai:my-deployment'] == 'Work (openai:my-deployment)'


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
    retry = dialogs.asked[2]
    assert retry.kind == 'text' and "'openai:taken' was saved elsewhere meanwhile" in retry.description
    assert context.store.model_settings('openai:free') == {'display_name': 'Work'}
    assert context.store.model_settings('openai:taken') == {}


async def test_custom_model_wizard_reasks_with_the_edit_message_when_the_account_name_is_taken(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    context, _ = make_context(tmp_path)
    monkeypatch.setenv('OPENAI_API_KEY', 'sk-test')
    save_credentials(account='openai@team', value='{}')
    context.settings = Settings.model_validate({'accounts': [{'account': 'openai'}, {'account': 'openai@team'}]})
    context.store.add_model(name='openai@team:my-deployment', settings={'max_tokens': 5})
    dialogs = ScriptedDialogs(
        [
            Type(text='my-deployment'),
            Type(text='Work'),
            Pick(value='openai@team:my-deployment'),
            Type(text='free'),
            Type(text='Work'),
            Pick(value='openai@team:free'),
        ]
    )
    assert await create_custom_model(context, dialogs, provider='openai') == 'openai@team:free'
    assert not dialogs.unused
    retry = dialogs.asked[3]
    assert retry.kind == 'text'
    assert "'openai@team:my-deployment' already has a saved entry or settings" in retry.description
    assert 'Edit it with /model settings.' in retry.description
    assert 'saved elsewhere meanwhile' not in retry.description
    assert context.store.model_settings('openai@team:my-deployment') == {'max_tokens': 5}


async def test_custom_model_wizard_checks_the_account_name_off_the_event_loop(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    context, _ = make_context(tmp_path)
    monkeypatch.setenv('OPENAI_API_KEY', 'sk-test')
    save_credentials(account='openai@team', value='{}')
    context.settings = Settings.model_validate({'accounts': [{'account': 'openai'}, {'account': 'openai@team'}]})
    context.store.add_model(name='openai@team:my-deployment', settings={'max_tokens': 5})
    loop_thread = threading.get_ident()
    checked: list[tuple[str, int]] = []
    real_taken = context.store.name_taken

    def recording_taken(name: str) -> bool:
        checked.append((name, threading.get_ident()))
        return real_taken(name)

    monkeypatch.setattr(context.store, 'name_taken', recording_taken)
    dialogs = ScriptedDialogs(
        [
            Type(text='my-deployment'),
            Type(text='Work'),
            Pick(value='openai@team:my-deployment'),
            Type(text='free'),
            Type(text='Work'),
            Pick(value='openai@team:free'),
        ]
    )
    assert await create_custom_model(context, dialogs, provider='openai') == 'openai@team:free'
    qualified = [ident for name, ident in checked if name == 'openai@team:my-deployment']
    assert qualified and loop_thread not in qualified


async def test_custom_model_wizard_reasks_a_taken_plain_name_with_the_saved_message(tmp_path: Path) -> None:
    context, _ = make_context(tmp_path)
    context.store.add_model(name='openai:taken', settings={'max_tokens': 5})
    dialogs = ScriptedDialogs([Type(text='taken'), Type(text='free'), Type(text='Work')])
    assert await create_custom_model(context, dialogs, provider='openai') == 'openai:free'
    assert not dialogs.unused
    retry = dialogs.asked[1]
    assert retry.kind == 'text'
    assert "'openai:taken' already has a saved entry or settings. Edit it with /model settings." in retry.description
    assert context.store.model_settings('openai:taken') == {'max_tokens': 5}


@pytest.mark.parametrize('label', ['', '  '])
async def test_custom_model_with_known_provider_and_no_label(tmp_path: Path, label: str) -> None:
    context, _ = make_context(tmp_path)
    dialogs = ScriptedDialogs([Type(text='deployment:version@date'), Type(text=label)])
    name = await create_custom_model(context, dialogs, provider='openai@work')
    assert not dialogs.unused
    assert name == 'openai@work:deployment:version@date'
    assert context.store.model_settings(name) == {}
    assert display_label(context.store, name) == name


def test_display_label_ignores_a_non_string_saved_label(tmp_path: Path) -> None:
    context, _ = make_context(tmp_path)
    context.store.add_model(name='openai:odd')
    context.store.save_model_settings('openai:odd', {'display_name': 42})
    assert display_label(context.store, 'openai:odd') == 'openai:odd'
    source = ModelSettingsSource(context.store, 'openai:odd')
    label_row = next(row for row in source.rows() if row.key == 'display_name')
    assert source.current(label_row) == ''
    context.store.save_model_settings('openai:odd', {'display_name': ''})
    assert display_label(context.store, 'openai:odd') == 'openai:odd'


@pytest.mark.parametrize(
    ('provider', 'expected'),
    [
        ('', 'Enter a provider prefix, without a colon, spaces, or control characters.'),
        ('openai:model', 'Enter a provider prefix, without a colon, spaces, or control characters.'),
        ('open ai', 'Enter a provider prefix, without a colon, spaces, or control characters.'),
        (
            'openai\x1b[0m',
            'Enter a provider prefix, without a colon, spaces, or control characters.',
        ),
        (
            'openai@Invalid',
            "Profile 'Invalid' must be 1 to 32 lowercase letters, digits, hyphens, or underscores, "
            'starting with a letter or digit.',
        ),
        ('chain', 'Use /model chains to create a fallback chain.'),
    ],
)
def test_custom_provider_validation(provider: str, expected: str) -> None:
    assert provider_problem(provider) == expected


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
    assert display_label(context.store, 'openai:old') == 'Work (openai:old)'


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
    dialogs = ScriptedDialogs([Pick(value=AddModel.CUSTOM.value), Back(), Back()])
    assert await add_model(context, dialogs) == []
    assert not dialogs.unused


@pytest.mark.parametrize('model_id', ['bad id', 'bad\x1b[0m'])
async def test_custom_wizard_reasks_invalid_ids_before_writing(tmp_path: Path, model_id: str) -> None:
    context, _ = make_context(tmp_path)
    script = Script(lists=[], choices=[], texts=[typed(model_id), typed('good'), typed('')])
    assert await create_custom_model(context, TerminalDialogs(script.runners), provider='openai') == 'openai:good'
    assert 'openai:good' in context.store.models()
    assert f'openai:{model_id}' not in context.store.models()


async def test_custom_wizard_rechecks_the_sdk_before_writing(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    context, _ = make_context(tmp_path)
    calls: list[str] = []

    def missing_at_save(name: str) -> None:
        calls.append(name)
        if len(calls) == 2:
            raise ValueError('Provider SDK missing')

    monkeypatch.setattr('pydantic_ai_pax.models.model_catalog.check_installed', missing_at_save)
    saved: list[str] = []
    add_model = context.store.add_model

    def recording_add_model(*, name: str, settings: dict[str, JsonValue] | None = None) -> None:
        saved.append(name)
        add_model(name=name, settings=settings)

    monkeypatch.setattr(context.store, 'add_model', recording_add_model)
    dialogs = ScriptedDialogs([Type(text='deployment'), Type(text=''), Type(text='deployment'), Type(text='')])
    assert await create_custom_model(context, dialogs, provider='openai') == 'openai:deployment'
    assert not dialogs.unused
    # Round-one identity check, failed pre-save recheck, round-two identity check, passing recheck.
    assert calls == ['openai:deployment'] * 4
    retry = dialogs.asked[2]
    assert retry.kind == 'text' and 'Provider SDK missing' in retry.description
    # The failed recheck saved nothing; only the second round wrote the model.
    assert saved == ['openai:deployment']
    assert 'openai:deployment' in context.store.models()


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
        'run.decision_model': 'eight',
        'sessions.naming_model': 'two',
        'models.chains': {'team': ['one', 'seven', 4], 'future': True},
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
    assert model_references(values, plugins=plugins) == {'one', 'two', 'three', 'four', 'five', 'six', 'seven', 'eight'}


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
    assert len(samples) >= 3
    for sample in samples:
        assert sentinel in model_references({}, plugins=[sample])


def test_add_model_with_settings_refuses_a_taken_name(tmp_path: Path) -> None:
    store = SettingsStore(tmp_path / 'config.db')
    store.add_model(name='openai:taken')
    with pytest.raises(ValueError, match='already has a saved entry or settings'):
        store.add_model(name='openai:taken', settings={'max_tokens': 5})
    assert store.model_settings('openai:taken') == {}


def test_settings_menu_label_problem_and_clear(tmp_path: Path) -> None:
    context, _ = make_context(tmp_path)
    context.store.add_model(name='openai:old')
    source = model_menu.ModelMenu(context).settings_menu('openai:old').source
    assert isinstance(source, ModelSettingsSource)
    rows = {row.key: row for row in source.rows()}
    assert source.apply(rows['display_name'], 'bad\nlabel').startswith('Use a single line')
    assert 'Saved display label' in source.apply(rows['display_name'], 'Work')
    assert display_label(context.store, 'openai:old') == 'Work (openai:old)'
    assert source.apply(rows['display_name'], '') == 'Cleared display label for openai:old.'
    assert context.store.model_settings('openai:old') == {}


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
    assert context.model_settings('openai:custom') == {'temperature': 0.5, 'cache': True}
