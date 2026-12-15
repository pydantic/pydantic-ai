"""A plugin settings menu's credential rows: a masked new value saved under the plugin's name, or a saved key's name."""

import asyncio
from collections.abc import Callable, Sequence
from dataclasses import dataclass

import anyio
import pytest
from anyio import to_thread
from pydantic import SecretStr
from termflow.tui.menu import Menu, MenuResult
from termflow.tui.textinput import TextInput, TextInputResult

from pydantic_ai.exceptions import PydanticAIDeprecationWarning, UserError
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


class IgnoresCheck(ScriptedDialogs):
    """A `Dialogs` that accepts any typed text, whatever its `check` says."""

    async def text(
        self,
        *,
        title: str,
        label: str = 'Value',
        placeholder: str = '',
        initial: str = '',
        secret: bool = False,
        check: Callable[[str], str | None] | None = None,
        description: str = '',
        multiline: bool = False,
    ) -> str | None:
        return await super().text(
            title=title,
            label=label,
            placeholder=placeholder,
            initial=initial,
            secret=secret,
            description=description,
            multiline=multiline,
        )


class RefusesSilently:
    """A deprecated raising check whose `ValueError` says nothing."""

    def __call__(self, value: str) -> None:
        raise ValueError


def bot_problem(value: str) -> str | None:
    return 'Bot tokens are refused.' if value.startswith('bot-') else None


def reject_bots(value: str) -> None:
    """A check in the deprecated style, raising instead of returning the problem."""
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
        no='Keep the saved token',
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

    monkeypatch.setattr('pydantic_ai_pax.plugins.keys.load_keys', load_keys_then_another_session_saves)
    assert await choose(dialogs) == (KeyReference(name='DEMO_TOKEN') if kept == 'mine' else None)
    assert [asked.kind for asked in dialogs.asked] == ['text', 'confirm']
    assert api_keys.load_keys()['DEMO_TOKEN'].get_secret_value() == kept


async def test_check_refuses_a_picked_or_typed_value_the_service_would_reject(monkeypatch: pytest.MonkeyPatch) -> None:
    api_keys.save_key(name='BOT', value='bot-picked')
    picked_bot = ScriptedDialogs([Pick(value='BOT')])
    with pytest.raises(ValueError, match='Bot tokens are refused'):
        await choose_key(name='DEMO_TOKEN', label='Demo token', dialogs=picked_bot, check=bot_problem)
    # A typed value is checked as it is typed, as `Dialogs.text` does: the dialog stays open until it is acceptable.
    typed_bot = ScriptedDialogs([Pick(value='enter'), Type(text='bot-typed')])
    with pytest.raises(AssertionError, match='would not accept'):
        await choose_key(name='DEMO_TOKEN', label='Demo token', dialogs=typed_bot, check=bot_problem)
    # A `Dialogs` that ignores `check` still cannot save the value.
    with pytest.raises(ValueError, match='Bot tokens are refused'):
        await choose_key(
            name='DEMO_TOKEN',
            label='Demo token',
            dialogs=IgnoresCheck([Pick(value='enter'), Type(text='bot-typed')]),
            check=bot_problem,
        )
    assert 'DEMO_TOKEN' not in api_keys.load_keys()
    accepted = ScriptedDialogs([Pick(value='enter'), Type(text='user-typed')])
    assert await choose_key(name='DEMO_TOKEN', label='Demo token', dialogs=accepted, check=bot_problem) == KeyReference(
        name='DEMO_TOKEN'
    )
    api_keys.delete_key(name='DEMO_TOKEN')
    # A check that raises, as they used to, still refuses the value.
    with pytest.warns(
        PydanticAIDeprecationWarning,
        match='Key check `reject_bots` raises `ValueError`, which is deprecated; return the problem instead',
    ):
        with pytest.raises(ValueError, match='Bot tokens are refused'):
            await choose_key(
                name='DEMO_TOKEN', label='Demo token', dialogs=ScriptedDialogs([Pick(value='BOT')]), check=reject_bots
            )
    # One raising a bare `ValueError()`, from an instance with no `__qualname__`, is still named and refuses.
    with pytest.warns(PydanticAIDeprecationWarning, match=r'Key check `<.*RefusesSilently object at .*>` raises'):
        with pytest.raises(ValueError, match=r'^This value is not accepted.$'):
            await choose_key(
                name='DEMO_TOKEN',
                label='Demo token',
                dialogs=ScriptedDialogs([Pick(value='BOT')]),
                check=RefusesSilently(),
            )

    real_load_keys = api_keys.load_keys
    dialogs = ScriptedDialogs([Pick(value='BOT')])

    def load_keys_after_another_session_deleted_it() -> dict[str, SecretStr]:
        if dialogs.asked:
            api_keys.delete_key(name='BOT')
        return real_load_keys()

    monkeypatch.setattr('pydantic_ai_pax.plugins.keys.load_keys', load_keys_after_another_session_deleted_it)
    # Nothing to check: saving the reference reports the missing key.
    reference = await choose_key(name='DEMO_TOKEN', label='Demo token', dialogs=dialogs, check=bot_problem)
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
        'Keep the saved token',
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
    slot = KeySlot(account='demo-slot', default_name='DEMO_TOKEN', service='Demo', setup='Run /demo setup.')
    pick = slot.pick_action(
        label='Demo key', chosen=lambda key: f'Uses {key.name}.', unchanged=['Unchanged.'], check=bot_problem
    )
    assert await to_thread.run_sync(lambda: slot.display(unset='(none)')) == '(none)'
    assert await pick(ScriptedDialogs([Back()])) == ['Unchanged.']
    assert await pick(IgnoresCheck([Type(text='bot-token')])) == ['Bot tokens are refused.']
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
    slot = KeySlot(account='demo-slot', default_name='DEMO_TOKEN', service='Demo', setup='Run /demo setup.')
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
    slot = KeySlot(account='removed-plugin', default_name='ORPHAN_KEY', service='Removed', setup='Run /removed key.')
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
            KeySlot(account=bad, default_name='DEMO_TOKEN', service='Demo', setup='Run /demo setup.')

    # A plugin choosing a provider name as its slot account cannot overwrite or clear that provider login.
    await to_thread.run_sync(lambda: save_credentials(account='openai', value='{"token": "provider-login"}'))
    await to_thread.run_sync(lambda: api_keys.save_key(name='DEMO_TOKEN', value='plugin-secret'))
    slot = KeySlot(account='openai', default_name='DEMO_TOKEN', service='My Plugin', setup='Run /my-plugin key.')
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


@dataclass(frozen=True)
class Extended(KeySlot):
    extra: str = ''


async def test_key_slot_takes_every_field_by_keyword() -> None:
    """Checks `KeySlot`'s constructor signature and validation locally; no provider exchange, so no cassette."""
    fields = {'default_name': 'DEMO_TOKEN', 'service': 'Demo', 'setup': 'Run /demo setup.'}
    slot = KeySlot(account='demo-slot', **fields)
    assert slot.storage_account == 'plugin-key-demo-slot'
    with pytest.warns(PydanticAIDeprecationWarning, match='Pass `account` to `KeySlot` by keyword'):
        assert KeySlot('demo-slot', **fields) == slot  # pyright: ignore[reportDeprecated]
    with pytest.raises(ValueError, match='Invalid KeySlot account'):
        Extended(account='Bad Name!', **fields)
    with pytest.raises(TypeError):
        Extended('demo-slot', 'DEMO_TOKEN', 'Demo', 'Run /demo setup.')  # pyright: ignore[reportCallIssue]
    with pytest.raises(TypeError, match="multiple values for argument 'account'"):
        KeySlot('demo-slot', account='demo-slot', **fields)  # pyright: ignore[reportCallIssue]
