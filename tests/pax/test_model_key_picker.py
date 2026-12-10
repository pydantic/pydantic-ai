"""Create a named API key from model settings through the terminal and web dialog paths."""

from pathlib import Path

import pytest
from keyring.errors import KeyringError
from termflow.tui.menu import MenuResult

from pydantic_ai_pax.builtin_plugins.web.menu_forms import menu_info, run_action
from pydantic_ai_pax.config import api_keys
from pydantic_ai_pax.config.settings_store import SettingsStore
from pydantic_ai_pax.ui.menus.dialogs import run_settings_menu
from pydantic_ai_pax.ui.menus.model_menu import model_settings_menu
from tests.pax.dialog_script import Answer, Back, Pick, ScriptedDialogs, Type
from tests.pax.menu_script import Script, pick, typed
from tests.pax.test_model_api_key import key, resolver

MODEL = 'openai:gpt-5'


@pytest.mark.parametrize('existing', [False, True])
async def test_create_and_select_key(tmp_path: Path, existing: bool) -> None:
    store = SettingsStore(tmp_path / 'config.db')
    if existing:
        api_keys.save_key(name='OLD', value='old-secret')
        store.save_model_settings(MODEL, {'api_key': 'OLD'})
    menu = model_settings_menu(store, MODEL)
    dialogs = ScriptedDialogs([Pick(value='add'), Type(text='my_key'), Type(text='new-secret')])
    messages = await run_action(menu, path=[], key='api_key', dialogs=dialogs, owner='/model')
    assert store.model_settings(MODEL) == {'api_key': 'MY_KEY'}
    assert key(await resolver(store).resolve(MODEL)) == 'new-secret'
    assert api_keys.load_keys()['MY_KEY'].get_secret_value() == 'new-secret'
    assert [option.value for option in dialogs.asked[0].options] == (['OLD', 'add'] if existing else ['add'])
    assert [asked.secret for asked in dialogs.asked] == [False, False, True]
    assert 'Saved MY_KEY' in messages[0] and f'Saved api_key for {MODEL}' in messages[0]
    assert 'new-secret' not in str(messages) + str(menu_info(menu, [])) + str(dialogs.asked)
    assert not dialogs.unused
    if existing:
        assert api_keys.load_keys()['OLD'].get_secret_value() == 'old-secret'
    # Reopening reads the new key and focuses its name.
    dialogs = ScriptedDialogs([Back()])
    assert await menu.actions['api_key'](dialogs) == []
    assert [option.value for option in dialogs.asked[0].options][-2:] == ['MY_KEY', 'add']
    assert dialogs.asked[0].current == 'MY_KEY'


@pytest.mark.parametrize(
    'answers',
    [[Back()], [Pick(value='add'), Back()], [Pick(value='add'), Type(text='NEW'), Back()]],
)
async def test_cancellation_keeps_current_key(tmp_path: Path, answers: list[Answer]) -> None:
    api_keys.save_key(name='OLD', value='old-secret')
    store = SettingsStore(tmp_path / 'config.db')
    store.save_model_settings(MODEL, {'api_key': 'OLD', 'base_url': 'https://example.test/v1'})
    menu = model_settings_menu(store, MODEL)
    assert await menu.actions['api_key'](ScriptedDialogs(answers)) == []
    assert store.model_settings(MODEL) == {'api_key': 'OLD', 'base_url': 'https://example.test/v1'}
    assert list(api_keys.load_keys()) == ['OLD']


async def test_terminal_selects_saved_key_and_resets(tmp_path: Path) -> None:
    api_keys.save_key(name='TEAM', value='team-secret')
    store = SettingsStore(tmp_path / 'config.db')
    store.save_model_settings(MODEL, {'base_url': 'https://example.test/v1'})
    menu = model_settings_menu(store, MODEL)
    script = Script(lists=[pick('api_key'), MenuResult(cancelled=True)], choices=[pick('TEAM')], texts=[])
    assert await run_settings_menu(menu, script.runners) == [
        f'Saved api_key for {MODEL}. Applies when this model is selected.'
    ]
    assert store.model_settings(MODEL) == {'base_url': 'https://example.test/v1', 'api_key': 'TEAM'}
    row = next(row for row in menu.source.rows() if row.key == 'api_key')
    menu.source.reset(row)
    assert store.model_settings(MODEL) == {'base_url': 'https://example.test/v1'}


async def test_terminal_creates_key(tmp_path: Path) -> None:
    store = SettingsStore(tmp_path / 'config.db')
    script = Script(
        lists=[pick('api_key'), MenuResult(cancelled=True)],
        choices=[pick('add')],
        texts=[typed('TEAM'), typed('team-secret')],
    )
    messages = await run_settings_menu(model_settings_menu(store, MODEL), script.runners)
    assert store.model_settings(MODEL) == {'api_key': 'TEAM'}
    assert key(await resolver(store).resolve(MODEL)) == 'team-secret'
    assert script.opened == ['list', 'choice', 'text', 'text', 'list']
    assert 'team-secret' not in str(messages)


@pytest.mark.parametrize('failure', [OSError('private-secret'), KeyringError('private-secret')])
async def test_storage_error_is_sanitized(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, failure: Exception) -> None:
    store = SettingsStore(tmp_path / 'config.db')

    def broken(*, name: str, value: str, replace: bool = True) -> str:
        raise failure

    monkeypatch.setattr(api_keys, 'save_key', broken)
    dialogs = ScriptedDialogs([Pick(value='add'), Type(text='TEAM'), Type(text='new-secret')])
    with pytest.raises(ValueError, match=r'^Credential operation failed\. Check your credential backend\.$'):
        await model_settings_menu(store, MODEL).actions['api_key'](dialogs)
    assert store.model_settings(MODEL) == {}
    assert api_keys.load_keys() == {}


async def test_concurrent_creation_does_not_replace_key(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    store = SettingsStore(tmp_path / 'config.db')
    save = api_keys.save_key

    def concurrently_saved(*, name: str, value: str, replace: bool = True) -> str:
        save(name=name, value='other-session-secret')
        return save(name=name, value=value, replace=replace)

    monkeypatch.setattr(api_keys, 'save_key', concurrently_saved)
    dialogs = ScriptedDialogs([Pick(value='add'), Type(text='TEAM'), Type(text='new-secret')])
    with pytest.raises(ValueError, match='TEAM is already saved'):
        await model_settings_menu(store, MODEL).actions['api_key'](dialogs)
    assert store.model_settings(MODEL) == {}
    assert api_keys.load_keys()['TEAM'].get_secret_value() == 'other-session-secret'


async def test_models_without_api_key_have_no_picker(tmp_path: Path) -> None:
    store = SettingsStore(tmp_path / 'config.db')
    menu = model_settings_menu(store, 'openai-codex:gpt-5')
    assert 'api_key' not in [row.key for row in menu.source.rows()]
    dialogs = ScriptedDialogs([])
    with pytest.raises(ValueError, match='This model takes no API key'):
        await menu.actions['api_key'](dialogs)
    assert dialogs.asked == []
