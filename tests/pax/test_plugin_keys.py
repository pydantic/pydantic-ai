"""A plugin settings menu's credential rows: a masked new value saved under the plugin's name, or a saved key's name."""

import asyncio
import threading
from collections.abc import Sequence

import anyio
import pytest
from anyio import to_thread
from pydantic import SecretStr
from termflow.tui.menu import Menu, MenuResult
from termflow.tui.textinput import TextInput, TextInputResult

from pydantic_ai.exceptions import UserError
from pydantic_ai_pax.config import api_keys
from pydantic_ai_pax.config.api_keys import KeyReference
from pydantic_ai_pax.config.credential_store import delete_credentials, load_credentials, save_credentials
from pydantic_ai_pax.config.settings_store import SettingsStore
from pydantic_ai_pax.plugins import keys as keys_module
from pydantic_ai_pax.plugins.keys import KeySlot, choose_key, on_loop
from pydantic_ai_pax.plugins.menus import Option
from pydantic_ai_pax.ui.menus.dialogs import TerminalDialogs
from pydantic_ai_pax.ui.menus.field_menu import Runners
from pydantic_ai_pax.ui.menus.key_menu import keys_command
from tests.pax.dialog_script import Answer, Asked, Back, Confirm, Pick, ScriptedDialogs, Type
from tests.pax.menu_script import pick, typed

TYPING = Asked(
    kind='text',
    title='Demo token',
    label='Token',
    placeholder='Paste the token; it is saved in /keys as DEMO_TOKEN',
    secret=True,
)


async def choose(dialogs: ScriptedDialogs) -> KeyReference | None:
    reference = await choose_key(name='DEMO_TOKEN', label='Demo token', dialogs=dialogs)
    assert dialogs.unused == []
    return reference


def reject_bots(value: str) -> None:
    if value.startswith('bot-'):
        raise ValueError('Bot tokens are refused.')


async def test_with_no_saved_keys_a_masked_value_is_typed_and_saved_under_the_plugins_name() -> None:
    dialogs = ScriptedDialogs([Type(text=' secret ')])
    assert await choose(dialogs) == KeyReference(name='DEMO_TOKEN')
    assert dialogs.asked == [TYPING]
    assert api_keys.load_keys()['DEMO_TOKEN'].get_secret_value() == 'secret'


@pytest.mark.parametrize('answer', [Back(), Type(text='   ')])
async def test_backing_out_or_an_empty_value_saves_nothing(answer: Answer) -> None:
    assert await choose(ScriptedDialogs([answer])) is None
    assert api_keys.load_keys() == {}


async def test_saved_keys_are_offered_by_name_before_typing_a_new_one() -> None:
    api_keys.save_key(name='OTHER', value='other-secret')
    api_keys.save_key(name='ALPHA', value='alpha-secret')
    dialogs = ScriptedDialogs([Pick(value='OTHER')])
    assert await choose(dialogs) == KeyReference(name='OTHER')
    assert dialogs.asked == [
        Asked(
            kind='choose',
            title='Demo token',
            options=(
                Option(value='ALPHA', label='ALPHA'),
                Option(value='OTHER', label='OTHER'),
                Option(value='enter', label='Enter a different API key'),
            ),
            description='Choose a saved key for this connection. Only key names are displayed.',
        )
    ]
    assert await choose(ScriptedDialogs([Back()])) is None
    dialogs = ScriptedDialogs([Pick(value='enter'), Type(text='typed-secret')])
    assert await choose(dialogs) == KeyReference(name='DEMO_TOKEN')
    assert dialogs.asked[1] == TYPING
    assert api_keys.load_keys()['DEMO_TOKEN'].get_secret_value() == 'typed-secret'


@pytest.mark.parametrize(
    ('confirm', 'kept'), [(Back(), 'old'), (Confirm(yes=False), 'old'), (Confirm(yes=True), 'new')]
)
async def test_replacing_a_shared_key_asks_first(confirm: Answer, kept: str) -> None:
    api_keys.save_key(name='DEMO_TOKEN', value='old')
    dialogs = ScriptedDialogs([Pick(value='enter'), Type(text='new'), confirm])
    assert await choose(dialogs) == (KeyReference(name='DEMO_TOKEN') if kept == 'new' else None)
    assert dialogs.asked[-1] == Asked(
        kind='confirm',
        title='DEMO_TOKEN is already in /keys',
        yes='Replace DEMO_TOKEN for every plugin and connection that uses it',
        no='Cancel, keeping the saved token',
    )
    assert api_keys.load_keys()['DEMO_TOKEN'].get_secret_value() == kept


@pytest.mark.parametrize(('confirm', 'kept'), [(Back(), 'theirs'), (Confirm(yes=True), 'mine')])
async def test_a_key_saved_by_another_session_meanwhile_is_only_replaced_after_asking(
    monkeypatch: pytest.MonkeyPatch, confirm: Answer, kept: str
) -> None:
    dialogs = ScriptedDialogs([Type(text='mine'), confirm])
    real_load_keys = api_keys.load_keys

    def load_keys_then_another_session_saves() -> dict[str, SecretStr]:
        keys = real_load_keys()
        if dialogs.asked:  # The name was free when the typed token was checked against /keys.
            api_keys.save_key(name='DEMO_TOKEN', value='theirs')
        return keys

    monkeypatch.setattr('pydantic_ai_pax.ui.menus.key_picker.load_keys', load_keys_then_another_session_saves)
    assert await choose(dialogs) == (KeyReference(name='DEMO_TOKEN') if kept == 'mine' else None)
    assert [asked.kind for asked in dialogs.asked] == ['text', 'confirm']
    assert api_keys.load_keys()['DEMO_TOKEN'].get_secret_value() == kept


async def test_check_refuses_a_picked_or_typed_value_the_service_would_reject(monkeypatch: pytest.MonkeyPatch) -> None:
    api_keys.save_key(name='BOT', value='bot-picked')
    for answers in ([Pick(value='BOT')], [Pick(value='enter'), Type(text='bot-typed')]):
        with pytest.raises(ValueError, match='Bot tokens are refused'):
            await choose_key(name='DEMO_TOKEN', label='Demo token', dialogs=ScriptedDialogs(answers), check=reject_bots)
    assert 'DEMO_TOKEN' not in api_keys.load_keys()
    # A value `check` accepts is saved as usual.
    accepted = ScriptedDialogs([Pick(value='enter'), Type(text='user-typed')])
    assert await choose_key(name='DEMO_TOKEN', label='Demo token', dialogs=accepted, check=reject_bots) == KeyReference(
        name='DEMO_TOKEN'
    )
    api_keys.delete_key(name='DEMO_TOKEN')

    real_load_keys = api_keys.load_keys
    dialogs = ScriptedDialogs([Pick(value='BOT')])

    def load_keys_after_another_session_deleted_it() -> dict[str, SecretStr]:
        if dialogs.asked:
            api_keys.delete_key(name='BOT')
        return real_load_keys()

    monkeypatch.setattr('pydantic_ai_pax.ui.menus.key_picker.load_keys', load_keys_after_another_session_deleted_it)
    # Nothing to check: saving the reference reports the missing key.
    reference = await choose_key(name='DEMO_TOKEN', label='Demo token', dialogs=dialogs, check=reject_bots)
    assert reference == KeyReference(name='BOT')


async def test_the_terminal_shows_the_key_list_the_masked_input_and_the_replace_question() -> None:
    api_keys.save_key(name='DEMO_TOKEN', value='old')
    menus: list[Menu] = []
    widgets: list[TextInput] = []
    answers = [pick('enter'), pick(True)]

    def run_choice(menu: Menu) -> MenuResult:
        menus.append(menu)
        return answers.pop(0)

    def run_text(widget: TextInput) -> TextInputResult:
        widgets.append(widget)
        return typed(' new ')

    dialogs = TerminalDialogs(Runners(run_choice=run_choice, run_text=run_text))
    assert await choose_key(name='DEMO_TOKEN', label='Demo token', dialogs=dialogs) == KeyReference(name='DEMO_TOKEN')
    assert api_keys.load_keys()['DEMO_TOKEN'].get_secret_value() == 'new'
    [keys, replace] = menus
    assert keys._title == 'Demo token'  # pyright: ignore[reportPrivateUsage]
    assert [item.label for item in keys._items] == ['DEMO_TOKEN', 'Enter a different API key']  # pyright: ignore[reportPrivateUsage]
    preview = keys._preview  # pyright: ignore[reportPrivateUsage]
    assert preview is not None
    assert preview(keys._items[0]) == 'Choose a saved key for this connection. Only key names are displayed.'  # pyright: ignore[reportPrivateUsage]
    [widget] = widgets
    assert (widget._prompt, widget._placeholder, widget._mask) == (  # pyright: ignore[reportPrivateUsage]
        'Token: ',
        'Paste the token; it is saved in /keys as DEMO_TOKEN',
        '*',
    )
    assert replace._title == 'DEMO_TOKEN is already in /keys'  # pyright: ignore[reportPrivateUsage]
    assert [item.label for item in replace._items] == [  # pyright: ignore[reportPrivateUsage]
        'Cancel, keeping the saved token',
        'Replace DEMO_TOKEN for every plugin and connection that uses it',
    ]


async def test_a_flows_own_timeout_reaches_the_menu_instead_of_being_polled_forever() -> None:
    # `concurrent.futures.TimeoutError` is the builtin since Python 3.11, so it must not double as "still waiting".
    async def timed_out() -> str:
        raise TimeoutError('the service did not answer')

    loop = asyncio.get_running_loop()
    with pytest.raises(TimeoutError, match='the service did not answer'):
        await to_thread.run_sync(on_loop, timed_out, loop)


async def test_the_flows_result_is_returned() -> None:
    async def answered() -> str:
        await asyncio.sleep(0.1)  # Past one polling interval.
        return 'done'

    assert await to_thread.run_sync(on_loop, answered, asyncio.get_running_loop()) == 'done'


async def test_key_slot_menu_row_value_and_action() -> None:
    """Not a VCR test: scripted dialogs and local credential state make no model request."""
    slot = KeySlot('demo-slot', default_name='DEMO_TOKEN', service='Demo', setup='Run /demo setup.')
    pick = slot.pick_action(
        label='Demo key', chosen=lambda key: f'Uses {key.name}.', unchanged=['Unchanged.'], check=reject_bots
    )
    assert await to_thread.run_sync(lambda: slot.display(unset='(none)')) == '(none)'
    assert await pick(ScriptedDialogs([Back()])) == ['Unchanged.']
    assert await pick(ScriptedDialogs([Type(text='bot-token')])) == ['Bot tokens are refused.']
    assert await to_thread.run_sync(slot.load) is None

    assert await pick(ScriptedDialogs([Type(text='secret-value')])) == ['Uses DEMO_TOKEN.']
    assert await to_thread.run_sync(lambda: slot.display(unset='(none)')) == 'DEMO_TOKEN'

    class Deleting(ScriptedDialogs):
        """Another Pax deletes the key just as it is picked."""

        async def choose(
            self, *, title: str, options: Sequence[Option], current: str | None = None, description: str = ''
        ) -> str | None:
            picked = await super().choose(title=title, options=options, current=current, description=description)
            api_keys.delete_key(name='DEMO_TOKEN')
            return picked

    assert await pick(Deleting([Pick(value='DEMO_TOKEN')])) == [
        'The selected API key no longer exists. Run /demo setup.'
    ]

    await to_thread.run_sync(lambda: save_credentials(account=slot.storage_account, value='not-json'))
    assert await to_thread.run_sync(lambda: slot.display(unset='(none)')) == '(invalid; choose again)'
    assert await to_thread.run_sync(lambda: slot.display(unset='(none)', invalid='(invalid)')) == '(invalid)'
    await to_thread.run_sync(slot.clear)


async def test_key_slot_lifecycle_and_notes(store: SettingsStore) -> None:
    slot = KeySlot('demo-slot', default_name='DEMO_TOKEN', service='Demo', setup='Run /demo setup.')
    assert await to_thread.run_sync(slot.load) is None
    assert await to_thread.run_sync(slot.resolve) is None
    assert await to_thread.run_sync(slot.note) == ''
    assert await to_thread.run_sync(lambda: slot.note(unset='choose a key')) == 'choose a key'

    # Cancelled choose saves nothing.
    assert await slot.choose(ScriptedDialogs([Back()])) is None
    assert await to_thread.run_sync(slot.load) is None

    # Choosing saves both the secret in `/keys` and the reference in the slot.
    picked = await slot.choose(ScriptedDialogs([Type(text='secret-value')]))
    assert picked == KeyReference(name='DEMO_TOKEN')
    assert await to_thread.run_sync(slot.load) == KeyReference(name='DEMO_TOKEN')
    assert await to_thread.run_sync(slot.resolve) == 'secret-value'
    assert await to_thread.run_sync(slot.note) == ''

    # `/keys` discovers third-party slots, refuses to rename a key in use, and surfaces `setup` and `/keys forget`.
    assert await to_thread.run_sync(lambda: api_keys.key_users(name='DEMO_TOKEN', store=store)) == ['plugin demo-slot']
    assert await to_thread.run_sync(lambda: api_keys.key_users(name='OTHER_TOKEN', store=store)) == []
    with pytest.raises(ValueError, match=r'used by plugin demo-slot.*Run /demo setup\..*/keys forget demo-slot'):
        await to_thread.run_sync(lambda: api_keys.rename_key(name='DEMO_TOKEN', new_name='RENAMED', store=store))

    # Deleting the key from `/keys` makes resolve fail closed and note report missing.
    await to_thread.run_sync(lambda: api_keys.delete_key(name='DEMO_TOKEN'))
    assert await to_thread.run_sync(slot.note) == 'missing from /keys'
    with pytest.raises(UserError, match='DEMO_TOKEN is missing'):
        await to_thread.run_sync(slot.resolve)
    # Saving a missing key surfaces the slot's `setup` instead of `/login`.
    with pytest.raises(UserError, match=r'The selected API key no longer exists\. Run /demo setup\.'):
        await to_thread.run_sync(slot.save, KeyReference(name='DEMO_TOKEN'))

    # Corrupt `/keys` bundle is reported by `note()` without raising; restore it afterwards.
    await to_thread.run_sync(lambda: save_credentials(account='api-keys', value='not-json'))
    assert await to_thread.run_sync(slot.note) == '/keys is unreadable'
    await to_thread.run_sync(lambda: delete_credentials(account='api-keys'))

    # Clearing removes only the slot reference (and lets `/keys` rename freely again).
    await to_thread.run_sync(slot.clear)
    assert await to_thread.run_sync(slot.load) is None
    assert await to_thread.run_sync(lambda: api_keys.key_users(name='DEMO_TOKEN', store=store)) == []

    # Corrupt third-party slot fails closed on `load()`/`note()`, but does not wedge `/keys` for unrelated keys.
    await to_thread.run_sync(lambda: api_keys.save_key(name='OTHER_KEY', value='other-secret'))
    await to_thread.run_sync(lambda: save_credentials(account=slot.storage_account, value='{"token": "inline-secret"}'))
    assert await to_thread.run_sync(slot.note) == 'invalid; choose again'
    with pytest.raises(UserError, match=r'The saved Demo key choice is invalid\. Run /demo setup\.'):
        await to_thread.run_sync(slot.load)
    assert await to_thread.run_sync(lambda: api_keys.key_users(name='OTHER_KEY', store=store)) == []
    assert (
        await to_thread.run_sync(lambda: api_keys.rename_key(name='OTHER_KEY', new_name='MOVED_KEY', store=store))
        == 'Renamed OTHER_KEY to MOVED_KEY.'
    )
    assert await keys_command(['forget', 'demo-slot'], store=store) == 'Forgot plugin key slot demo-slot.'
    assert await to_thread.run_sync(slot.load) is None


async def test_orphaned_third_party_key_slot_can_be_forgotten_through_keys_command(store: SettingsStore) -> None:
    await to_thread.run_sync(lambda: api_keys.save_key(name='ORPHAN_KEY', value='secret'))
    slot = KeySlot('removed-plugin', default_name='ORPHAN_KEY', service='Removed', setup='Run /removed key.')
    await to_thread.run_sync(slot.save, KeyReference(name='ORPHAN_KEY'))

    # While the orphaned slot remains on disk, `/keys` refuses to rename and explains how to forget it.
    with pytest.raises(ValueError, match=r'/keys forget removed-plugin'):
        await to_thread.run_sync(lambda: api_keys.rename_key(name='ORPHAN_KEY', new_name='RENAMED_KEY', store=store))

    # `/keys forget` removes only the orphaned slot reference, leaving the key intact and renameable.
    assert await keys_command(['forget', 'removed-plugin'], store=store) == 'Forgot plugin key slot removed-plugin.'
    assert await to_thread.run_sync(slot.load) is None
    assert (
        await to_thread.run_sync(lambda: api_keys.rename_key(name='ORPHAN_KEY', new_name='RENAMED_KEY', store=store))
        == 'Renamed ORPHAN_KEY to RENAMED_KEY.'
    )
    assert await to_thread.run_sync(lambda: api_keys.resolve_key(token=KeyReference(name='RENAMED_KEY'))) == 'secret'

    # Forgetting a nonexistent slot fails cleanly without touching provider logins of the same name.
    await to_thread.run_sync(lambda: save_credentials(account='openai', value='{"token": "provider-login"}'))
    with pytest.raises(ValueError, match="No saved plugin key slot named 'openai'"):
        await keys_command(['forget', 'openai'], store=store)
    assert await to_thread.run_sync(lambda: load_credentials(account='openai')) == '{"token": "provider-login"}'


async def test_key_slot_isolates_namespace_and_validates_account() -> None:
    for bad in ('', '../escape', 'a/b', 'openai@work', 'foo.bar', '-leading', 'Demo'):
        with pytest.raises(ValueError, match='Invalid KeySlot account'):
            KeySlot(bad, default_name='DEMO_TOKEN', service='Demo', setup='Run /demo setup.')

    # A plugin choosing a provider name as its slot account cannot overwrite or clear that provider login.
    await to_thread.run_sync(lambda: save_credentials(account='openai', value='{"token": "provider-login"}'))
    await to_thread.run_sync(lambda: api_keys.save_key(name='DEMO_TOKEN', value='plugin-secret'))
    slot = KeySlot('openai', default_name='DEMO_TOKEN', service='My Plugin', setup='Run /my-plugin key.')
    assert slot.storage_account == 'plugin-key-openai'
    await to_thread.run_sync(slot.save, KeyReference(name='DEMO_TOKEN'))
    assert await to_thread.run_sync(lambda: load_credentials(account='openai')) == '{"token": "provider-login"}'
    await to_thread.run_sync(slot.clear)
    assert await to_thread.run_sync(lambda: load_credentials(account='openai')) == '{"token": "provider-login"}'


async def test_a_stopping_menu_worker_cancels_its_flow(monkeypatch: pytest.MonkeyPatch) -> None:
    cancelled = anyio.Event()

    async def flow() -> None:
        try:
            await anyio.sleep_forever()
        finally:
            cancelled.set()

    monkeypatch.setattr(keys_module, 'worker_stopping', lambda: True)
    loop = asyncio.get_running_loop()
    assert await to_thread.run_sync(on_loop, flow, loop) is None
    assert cancelled.is_set()


@pytest.mark.parametrize('answer', [Pick(value='DEMO_TOKEN'), Type(text='typed-token')])
async def test_the_check_runs_off_the_event_loop(answer: Answer) -> None:
    """A check may build a provider, which blocks. Not a VCR test: no provider request runs."""
    api_keys.save_key(name='DEMO_TOKEN', value='saved-token')
    threads: list[threading.Thread] = []
    answers: list[Answer] = [Pick(value='enter'), answer] if isinstance(answer, Type) else [answer]
    if isinstance(answer, Type):
        answers.append(Confirm(yes=True))
    reference = await choose_key(
        name='DEMO_TOKEN',
        label='Demo token',
        dialogs=ScriptedDialogs(answers),
        check=lambda value: threads.append(threading.current_thread()),
    )
    assert reference == KeyReference(name='DEMO_TOKEN')
    assert len(threads) == 1 and threads[0] is not threading.main_thread()


async def test_a_storage_failure_while_saving_is_reported_not_offered_as_a_replacement(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Not a VCR test: no provider request runs; the claim is the local error path."""
    monkeypatch.setattr('pydantic_ai_pax.ui.menus.key_picker.load_keys', dict)
    save_credentials(account='api-keys', value='{"KEY": ["corrupt"]}')
    dialogs = ScriptedDialogs([Type(text='new-token')])
    with pytest.raises(UserError, match='Stored API keys are invalid'):
        await choose_key(name='DEMO_TOKEN', label='Demo token', dialogs=dialogs)
    assert [asked.kind for asked in dialogs.asked] == ['text'], 'no replacement prompt'


async def test_a_key_slot_check_runs_off_the_event_loop() -> None:
    """A plugin's `check` through `KeySlot.choose` runs in a worker thread. Not a VCR test: no provider request runs."""
    slot = KeySlot('demo', default_name='DEMO_TOKEN', service='Demo', setup='Run /plugins configure demo.')
    threads: list[threading.Thread] = []
    reference = await slot.choose(
        ScriptedDialogs([Type(text='typed-token')]), check=lambda value: threads.append(threading.current_thread())
    )
    assert reference == KeyReference(name='DEMO_TOKEN')
    assert len(threads) == 1 and threads[0] is not threading.main_thread()
