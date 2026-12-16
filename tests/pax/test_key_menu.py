"""Drive credential management without a terminal or real secrets."""

from collections.abc import Callable

import keyring
import pytest
from keyring.errors import KeyringError, NoKeyringError
from pydantic import JsonValue
from termflow.tui import MenuItem
from termflow.tui.menu import Menu, MenuResult
from termflow.tui.textinput import TextInputResult

from pydantic_ai.exceptions import UserError
from pydantic_ai_pax.config import PluginSettings, api_keys
from pydantic_ai_pax.config.credential_store import save_credentials
from pydantic_ai_pax.config.settings_store import SettingsStore
from pydantic_ai_pax.ui.menus import key_menu
from pydantic_ai_pax.ui.menus.dialogs import run_settings_menu
from pydantic_ai_pax.ui.menus.field_menu import (
    SAVE_AND_CLOSE_DETAILS,
    FieldMenu,
    Runners,
    is_save_and_close,
    save_and_close_item,
)
from pydantic_ai_pax.ui.menus.key_menu import (
    KeyAction,
    KeysSource,
    build_keys_menu,
    keys_command,
    keys_menu,
    run_keys_flow,
    storage,
)
from tests.pax.menu_script import Script, labels, pick, preview, typed


async def test_management_flow(store: SettingsStore) -> None:
    script = Script(
        lists=[
            pick(KeyAction(action='add')),
            pick('FIRST'),
            pick(KeyAction(action='rename', name='FIRST')),
            pick(KeyAction(action='delete', name='RENAMED')),
            MenuResult(cancelled=True),
        ],
        choices=[pick(True)],
        texts=[typed(' first '), typed('secret'), typed('replacement'), typed('renamed')],
    )
    await run_keys_flow(runners=script.runners, store=store)
    assert api_keys.load_keys() == {}
    assert script.opened == ['list', 'text', 'text', 'list', 'text', 'list', 'text', 'list', 'choice', 'list']


@pytest.mark.parametrize('cancel', [MenuResult(cancelled=True), MenuResult(item=None), pick(False)])
async def test_delete_cancel(cancel: MenuResult, store: SettingsStore) -> None:
    api_keys.save_key(name='KEY', value='secret')
    script = Script(
        lists=[pick(KeyAction(action='delete', name='KEY')), MenuResult(item=None)], choices=[cancel], texts=[]
    )
    await run_keys_flow(runners=script.runners, store=store)
    assert api_keys.resolve_key(token=api_keys.KeyReference(name='KEY')) == 'secret'


@pytest.mark.parametrize('result', [TextInputResult(cancelled=True), TextInputResult(value=None)])
@pytest.mark.parametrize('action', [KeyAction(action='add'), 'KEY'])
async def test_input_cancel(result: TextInputResult, action: KeyAction | str, store: SettingsStore) -> None:
    api_keys.save_key(name='KEY', value='secret')
    script = Script(lists=[pick(action), MenuResult(cancelled=True)], choices=[], texts=[result])
    await run_keys_flow(runners=script.runners, store=store)
    assert list(api_keys.load_keys()) == ['KEY']


@pytest.mark.parametrize(
    ('action', 'texts'),
    [(KeyAction(action='add'), ['KEY']), (KeyAction(action='add'), ['bad-name']), ('KEY', [''])],
)
async def test_validation_keeps_key(action: KeyAction | str, texts: list[str], store: SettingsStore) -> None:
    api_keys.save_key(name='KEY', value='secret')
    script = Script(lists=[pick(action), MenuResult(cancelled=True)], choices=[], texts=[typed(t) for t in texts])
    await run_keys_flow(runners=script.runners, store=store)
    assert api_keys.load_keys()['KEY'].get_secret_value() == 'secret'


async def test_unknown_action(store: SettingsStore) -> None:
    script = Script(lists=[pick(42), MenuResult(cancelled=True)], choices=[], texts=[])
    await run_keys_flow(runners=script.runners, store=store)
    assert not api_keys.load_keys()


@pytest.mark.parametrize('key', ['a', 'r', 'd', 'enter', 'escape', 'ctrl-c'])
def test_menu_keys(monkeypatch: pytest.MonkeyPatch, key: str) -> None:
    pressed = iter([key])
    monkeypatch.setattr(key_menu, 'menu_key', lambda: next(pressed))
    result = build_keys_menu(names=['KEY']).run()
    if key in ('escape', 'ctrl-c'):
        assert result.cancelled
    else:
        assert result.item is not None
        expected = {
            'a': KeyAction(action='add'),
            'r': KeyAction(action='rename', name='KEY'),
            'd': KeyAction(action='delete', name='KEY'),
            'enter': 'KEY',
        }
        assert result.item.value == expected[key]


@pytest.mark.parametrize('message', ['', 'Saved KEY.'])
async def test_save_and_close_is_the_last_row_and_leaves(
    monkeypatch: pytest.MonkeyPatch, message: str, store: SettingsStore
) -> None:
    pressed = iter(['end', 'enter'])
    monkeypatch.setattr(key_menu, 'menu_key', lambda: next(pressed))
    result = build_keys_menu(names=['KEY'], message=message).run()
    assert result.item is not None and is_save_and_close(result.item)
    script = Script(lists=[MenuResult(item=save_and_close_item())], choices=[], texts=[])
    await run_keys_flow(runners=script.runners, store=store)
    assert script.opened == ['list']


def test_empty_menu_action(monkeypatch: pytest.MonkeyPatch) -> None:
    pressed = iter(['r', 'd', 'a'])
    monkeypatch.setattr(key_menu, 'menu_key', lambda: next(pressed))
    result = build_keys_menu(names=[]).run()
    assert result.item is not None and result.item.value == KeyAction(action='add')


def test_masked_editor(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], store: SettingsStore
) -> None:
    api_keys.save_key(name='KEY', value='existing-secret')
    source = KeysSource(store=store)
    row = source.rows()[0]
    assert source.current(row) == '(hidden)'
    assert source.problem(row, '') is not None
    assert source.problem(row, 'new-secret') is None
    pressed = iter([*'new-secret', 'enter'])
    monkeypatch.setattr('pydantic_ai_pax.ui.menus.field_menu.menu_key', lambda: next(pressed))
    widget = FieldMenu(source).build_editor(row)
    assert widget.run().value == 'new-secret'
    output = capsys.readouterr().out
    assert 'existing-secret' not in output and 'new-secret' not in output


@pytest.mark.parametrize('failure', [OSError('secret'), KeyringError('secret'), UserError('invalid bundle')])
async def test_backend_failure(monkeypatch: pytest.MonkeyPatch, failure: Exception, store: SettingsStore) -> None:
    def broken() -> dict[str, object]:
        raise failure

    monkeypatch.setattr(api_keys, 'load_keys', broken)
    script = Script(lists=[pick(KeyAction(action='add')), MenuResult(cancelled=True)], choices=[], texts=[typed('KEY')])
    await run_keys_flow(runners=script.runners, store=store)


async def test_plaintext_storage(monkeypatch: pytest.MonkeyPatch, store: SettingsStore) -> None:
    def unavailable(service: str, account: str) -> None:
        raise NoKeyringError

    monkeypatch.setattr(keyring, 'get_password', unavailable)
    api_keys.save_key(name='KEY', value='secret')
    script = Script(lists=[MenuResult(cancelled=True)], choices=[], texts=[])
    await run_keys_flow(runners=script.runners, store=store)


async def test_command(monkeypatch: pytest.MonkeyPatch, store: SettingsStore) -> None:
    pressed = iter(['escape'])
    monkeypatch.setattr(key_menu, 'menu_key', lambda: next(pressed))
    assert await keys_command([], store=store) == ''
    with pytest.raises(ValueError, match='Usage'):
        await keys_command(['secret'], store=store)


def test_storage_rename_and_delete(store: SettingsStore) -> None:
    api_keys.save_key(name='KEY', value='secret')
    assert api_keys.rename_key(name='KEY', new_name='key', store=store) == 'API key unchanged.'
    with pytest.raises(ValueError, match='no longer exists'):
        api_keys.rename_key(name='MISSING', new_name='NEW', store=store)
    api_keys.save_key(name='OTHER', value='other')
    with pytest.raises(ValueError, match='already exists'):
        api_keys.rename_key(name='KEY', new_name='OTHER', store=store)
    save_credentials(account='vllm', value='{"token":{"name":"KEY"}}')
    save_credentials(account='openrouter', value='{"token":"inline"}')
    assert api_keys.key_users(name='KEY', store=store) == ['vllm']
    with pytest.raises(ValueError, match='used by vllm'):
        api_keys.rename_key(name='KEY', new_name='NEW', store=store)
    save_credentials(account='vllm', value='broken')
    with pytest.raises(UserError, match='invalid vllm'):
        api_keys.key_users(name='KEY', store=store)
    api_keys.delete_key(name='MISSING')
    assert set(api_keys.load_keys()) == {'KEY', 'OTHER'}


def _hosted_login(store: SettingsStore) -> None:
    save_credentials(account='deepinfra', value='{"token":{"name":"KEY"}}')


def _model_setting(store: SettingsStore) -> None:
    store.save_model_settings('openai:gpt-6', {'api_key': 'KEY'})


def _plugin_setting(store: SettingsStore) -> None:
    settings: dict[str, JsonValue] = {'service_name': 'pax', 'tags': ['pax'], 'accounts': [{'token': {'name': 'KEY'}}]}
    store.save_plugin(
        PluginSettings(id='observability', factory='pydantic_ai_pax.builtin_plugins.logfire', settings=settings)
    )


@pytest.mark.parametrize(
    ('setup', 'user'),
    [(_hosted_login, 'deepinfra'), (_model_setting, 'model openai:gpt-6'), (_plugin_setting, 'plugin observability')],
)
def test_rename_refuses_other_key_users(
    store: SettingsStore, setup: Callable[[SettingsStore], None], user: str
) -> None:
    api_keys.save_key(name='KEY', value='secret')
    api_keys.save_key(name='OTHER', value='other')
    setup(store)
    assert api_keys.key_users(name='KEY', store=store) == [user]
    assert api_keys.key_users(name='OTHER', store=store) == []
    with pytest.raises(ValueError, match=f'used by {user}'):
        api_keys.rename_key(name='KEY', new_name='NEW', store=store)
    assert api_keys.rename_key(name='OTHER', new_name='RENAMED', store=store) == 'Renamed OTHER to RENAMED.'


def test_key_users_default_to_the_user_settings_database() -> None:
    api_keys.save_key(name='KEY', value='secret')
    _model_setting(SettingsStore())
    assert api_keys.key_users(name='KEY') == ['model openai:gpt-6']
    with pytest.raises(ValueError, match='used by model openai:gpt-6'):
        api_keys.rename_key(name='KEY', new_name='NEW')


def test_rename_preserves_other_keys(store: SettingsStore) -> None:
    api_keys.save_key(name='KEY', value='secret')
    api_keys.save_key(name='OTHER', value='other-secret')
    save_credentials(account='vllm', value='{"token":{"name":"OTHER"}}')
    assert api_keys.rename_key(name='KEY', new_name=' new ', store=store) == 'Renamed KEY to NEW.'
    assert set(api_keys.load_keys()) == {'NEW', 'OTHER'}
    assert api_keys.resolve_key(token=api_keys.KeyReference(name='NEW')) == 'secret'
    assert api_keys.resolve_key(token=api_keys.KeyReference(name='OTHER')) == 'other-secret'


def test_disabled_row_has_no_key_actions(monkeypatch: pytest.MonkeyPatch) -> None:
    # Filtering can focus a disabled status row, which is not a credential.
    pressed = iter(['/', 'z', 'enter', 'r', 'd', 'escape', 'escape'])
    monkeypatch.setattr(key_menu, 'menu_key', lambda: next(pressed))
    assert build_keys_menu(names=['KEY'], message='zzz status').run().cancelled


async def test_resetting_a_key_is_refused_and_keeps_it(store: SettingsStore) -> None:
    api_keys.save_key(name='KEY', value='secret')
    menu = keys_menu(store=store)
    reset = FieldMenu(menu.source, searchable=False).reset_marker(object(), MenuItem('KEY', value='KEY'))
    script = Script(lists=[reset, MenuResult(cancelled=True)], choices=[], texts=[])
    assert await run_settings_menu(menu, script.runners) == ['An API key is required. Delete it from its menu instead.']
    assert 'KEY' in api_keys.load_keys()


async def test_the_keys_menu_follows_keys_saved_while_it_is_open(store: SettingsStore) -> None:
    api_keys.save_key(name='KEY', value='secret')
    menu = keys_menu(store=store)
    cancel = MenuResult(cancelled=True)
    script = Script(lists=[pick('KEY'), pick('LATER'), cancel], choices=[cancel, cancel], texts=[])

    def save_then_run_list(shown: Menu) -> MenuResult:
        if not script.opened:
            api_keys.save_key(name='LATER', value='secret')
        return script.run_list(shown)

    runners = Runners(run_list=save_then_run_list, run_choice=script.run_choice, run_text=script.run_text)
    # A key saved after the menu opened is listed on the next pass and opens its own action.
    assert await run_settings_menu(menu, runners) == []
    assert script.opened == ['list', 'choice', 'list', 'choice', 'list']


async def test_status_rows_are_single_lines_and_save_and_close_previews_its_details(store: SettingsStore) -> None:
    menus: list[Menu] = []

    def run_list(menu: Menu) -> MenuResult:
        menus.append(menu)
        return next(results)

    results = iter([pick(KeyAction(action='add')), MenuResult(cancelled=True)])
    script = Script(lists=[], choices=[], texts=[typed('KEY'), typed('secret')])
    runners = Runners(run_list=run_list, run_choice=script.run_choice, run_text=script.run_text)
    await run_keys_flow(runners=runners, store=store)
    close = save_and_close_item()
    assert [labels(menu) for menu in menus] == [
        ['No saved API keys', 'Add API key...', storage(), close.label],
        ['KEY', 'Add API key...', 'Saved KEY in the OS keyring.', storage(), close.label],
    ]
    assert {preview(menu, close) for menu in menus} == {SAVE_AND_CLOSE_DETAILS}
    first_row = preview(menus[0], MenuItem('No saved API keys'))
    assert first_row.startswith('No saved API keys\n\nOnly names are displayed.')
    assert first_row.endswith(f'cannot be renamed. Existing inline credentials are unchanged.\n\n{storage()}')
    assert labels(build_keys_menu(names=[], message='first\n\nsecond'))[2:4] == ['first', 'second']
