"""The built-in `ordinal` plugin: a settings menu, a `/keys` token by name, the environment, or a browser sign-in."""

import io
import re
import sys
import threading
from collections.abc import Callable
from dataclasses import replace
from pathlib import Path

import anyio
import keyring
import pytest
from fastmcp import Client
from fastmcp.client.auth import OAuth
from fastmcp.client.auth.oauth import TokenStorageAdapter
from fastmcp.client.transports import StreamableHttpTransport
from keyring.errors import KeyringLocked
from mcp.shared.auth import OAuthToken
from pydantic import JsonValue
from rich.console import Console
from termflow.tui import MenuItem
from termflow.tui.menu import MenuResult
from termflow.tui.textinput import TextInputResult

from pydantic_ai import Agent
from pydantic_ai.exceptions import UserError
from pydantic_ai.mcp import MCPToolset
from pydantic_ai.models.test import TestModel
from pydantic_ai.tools import RunContext
from pydantic_ai.usage import RunUsage
from pydantic_ai_harness.ordinal import Ordinal
from pydantic_ai_pax import DEFAULT_PLUGINS
from pydantic_ai_pax.builtin_plugins import ordinal
from pydantic_ai_pax.builtin_plugins.ordinal import (
    INSTRUCTIONS,
    INVALID,
    KEY,
    KEY_ACCOUNT,
    KEY_NAME,
    METHOD,
    SIGN_IN,
    TOKENS,
    URL,
    USAGE,
    OrdinalAuth,
    OrdinalPlugin,
    OrdinalSettings,
    OrdinalSource,
    SignIn as SignInMethod,
)
from pydantic_ai_pax.commands import Commands
from pydantic_ai_pax.config import PluginSettings
from pydantic_ai_pax.config.api_keys import delete_key, load_keys, rename_key, save_key
from pydantic_ai_pax.config.credential_store import delete_credentials, load_credentials, save_credentials
from pydantic_ai_pax.config.project_settings import ProjectSettings
from pydantic_ai_pax.config.settings_store import SettingsStore
from pydantic_ai_pax.mcp import OAuthSignIn, SignIn as MCPSignIn, TokenStore
from pydantic_ai_pax.plugins import LoadedPlugin, PluginError, PluginHost, SessionStart, prepare_plugin
from pydantic_ai_pax.plugins.loader import PluginLoader
from pydantic_ai_pax.plugins.menus import Option, SettingsMenu
from pydantic_ai_pax.plugins.process_plugins import RETIRED_BUILTINS
from pydantic_ai_pax.runtime.session_runtime import create_shell
from pydantic_ai_pax.ui.menus import dialogs
from pydantic_ai_pax.ui.menus.field_menu import FieldMenu
from pydantic_ai_pax.ui.menus.plugin_menu import PluginMenu, open_plugins_menu
from tests.pax.conftest import stored_accounts
from tests.pax.dialog_script import Answer, Asked, Back, Confirm, Finish, Pick, ScriptedDialogs, Type
from tests.pax.menu_script import UNTIL_CLOSED, Script, pick, typed

BUILTIN = next(plugin for plugin in DEFAULT_PLUGINS if plugin.id == 'ordinal')
CLOSE = MenuResult(cancelled=True)
Vault = dict[tuple[str, str], str]
NOT_SIGNED_IN = 'Not signed in to Ordinal. Run /ordinal login to sign in.'
UNCHANGED = 'Ordinal: nothing changed.'
LABEL = f'Ordinal access token (saved in /keys as {KEY_NAME})'
TYPING = Asked(
    kind='text',
    title=LABEL,
    label='Token',
    placeholder=f'Paste the token; it is saved in /keys as {KEY_NAME}',
    secret=True,
)
METHODS = Asked(
    kind='choose',
    title='Choose Sign-in',
    options=(
        Option(value='browser', label='Browser sign-in'),
        Option(value='key', label='Saved key from /keys'),
        Option(value='environment', label=f'{KEY_NAME} environment variable'),
    ),
    current='browser',
)


class SignIn:
    """Stands in for `OAuthSignIn.sign_in`, which would open the browser; it stores tokens as FastMCP would."""

    attempts: int = 0
    error: Exception | None = None
    unfinished: bool = False
    """The browser sign-in is never completed, so it waits until cancelled."""

    @staticmethod
    async def sign_in(method: OAuthSignIn, *, show: Callable[[str], object]) -> None:
        assert method is SIGN_IN
        SignIn.attempts += 1
        if SignIn.error is not None:
            raise SignIn.error
        if SignIn.unfinished:
            show('https://ordinal.example/authorize')
            await anyio.sleep_forever()
        await store_sign_in()


@pytest.fixture(autouse=True)
def sign_in(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(OAuthSignIn, 'sign_in', SignIn.sign_in)
    monkeypatch.setattr(SignIn, 'attempts', 0)
    monkeypatch.setattr(SignIn, 'error', None)
    monkeypatch.setattr(SignIn, 'unfinished', False)


async def store_sign_in() -> None:
    token = OAuthToken(access_token='access', token_type='Bearer', refresh_token='refresh', expires_in=3600)
    await TokenStorageAdapter(TokenStore(TOKENS), server_url=URL).set_tokens(token)


@pytest.fixture
def vault(monkeypatch: pytest.MonkeyPatch) -> Vault:
    """A fresh keyring, and a terminal on stdin unless a test says otherwise."""
    entries: Vault = {}

    def get(service: str, account: str) -> str | None:
        return entries.get((service, account))

    def set_value(service: str, account: str, value: str) -> None:
        entries[service, account] = value

    monkeypatch.setattr(keyring, 'get_password', get)
    monkeypatch.setattr(keyring, 'set_password', set_value)
    monkeypatch.delenv(KEY_NAME, raising=False)
    terminal(monkeypatch, attached=True)
    return entries


def terminal(monkeypatch: pytest.MonkeyPatch, *, attached: bool) -> None:
    monkeypatch.setattr(sys.stdin, 'isatty', lambda: attached)


def script(
    monkeypatch: pytest.MonkeyPatch,
    lists: list[MenuResult],
    choices: list[MenuResult] | None = None,
    texts: list[TextInputResult] | None = None,
) -> Script:
    """Answer the terminal settings menu's widgets in order, its actions' dialogs included; the list closes after `lists`."""
    scripted = Script(lists=[*lists, CLOSE], choices=choices or [], texts=texts or [])
    monkeypatch.setattr(dialogs, 'RUNNERS', scripted.runners)
    return scripted


async def settings_menu(**settings: JsonValue) -> SettingsMenu:
    """The declared menu over a host outside the loader, which keeps saved settings for this load."""
    menu = (await load_ordinal(plugin_host(settings))).plugin.settings_menu()
    assert menu is not None
    return menu


async def act(menu: SettingsMenu, row: str, answers: list[Answer]) -> tuple[list[str], list[Asked]]:
    """Run the action for `row` with scripted dialogs, as the web UI runs it; its messages and what it asked."""
    scripted = ScriptedDialogs(answers)
    messages = list(await menu.actions[row](scripted))
    assert scripted.unused == []
    return messages, scripted.asked


def choose_saved_key(name: str) -> None:
    save_credentials(account=KEY_ACCOUNT, value=f'{{"token": {{"name": "{name}"}}}}')


class Shell:
    """A loader with only the `ordinal` built-in, plus its output and settings file."""

    def __init__(self, tmp_path: Path, settings: dict[str, JsonValue] | None = None) -> None:
        self.path = tmp_path / 'config.db'
        self.store = SettingsStore(self.path)
        self.output = io.StringIO()
        self.commands = Commands()
        declaration = BUILTIN if settings is None else BUILTIN.model_copy(update={'settings': settings})
        self.loader: PluginLoader[None] = PluginLoader(
            store=self.store,
            console=Console(file=self.output, width=200, force_terminal=True, color_system=None),
            commands=self.commands,
            session_start=lambda: SessionStart(agent=Agent(TestModel())),
            builtin=(declaration,),
        )

    def saved(self) -> dict[str, JsonValue]:
        [declaration] = self.store.plugins()
        assert declaration.enabled
        return declaration.settings

    def auth(self) -> OrdinalAuth[None]:
        [capability] = self.loader.capabilities()
        assert isinstance(capability, OrdinalAuth)
        return capability  # pyright: ignore[reportUnknownVariableType]

    async def run_capability(self) -> Ordinal[None] | None:
        ordinal = await self.auth()(RunContext[None](deps=None, model=TestModel(), usage=RunUsage()))
        assert ordinal is None or ordinal.defer_loading
        return ordinal

    async def next_run(self) -> Ordinal[None]:
        ordinal = await self.run_capability()
        assert ordinal is not None
        return ordinal


async def enabled(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, **settings: JsonValue) -> Shell:
    """A shell with `ordinal` enabled and its first menu closed untouched."""
    shell = Shell(tmp_path, settings or None)
    script(monkeypatch, lists=[])
    await shell.loader.command(['enable', 'ordinal'])
    return shell


def plugin_host(settings: dict[str, JsonValue] | None = None) -> PluginHost[None]:
    return PluginHost[None](name='ordinal', console=Console(file=io.StringIO()), settings=settings or {})


async def load_ordinal(plugin_host: PluginHost[None]) -> LoadedPlugin[None]:
    return await prepare_plugin(OrdinalPlugin, plugin_host)


async def run(plugin: LoadedPlugin[None], *args: str) -> str:
    [command] = list(plugin.commands)
    result = command.handler(list(args))
    return result if isinstance(result, str) else await result


def test_declared_as_a_disabled_built_in_with_no_settings() -> None:
    assert BUILTIN.factory == 'pydantic_ai_pax.builtin_plugins.ordinal'
    assert not BUILTIN.enabled
    assert BUILTIN.settings == {}
    assert RETIRED_BUILTINS['ordinal'].factory == 'pydantic_ai_harness.ordinal:Ordinal'


def test_url_matches_the_harness_endpoint() -> None:
    toolset = Ordinal[None](auth='token').get_toolset()
    assert isinstance(toolset, MCPToolset)
    assert isinstance(toolset.client, Client)
    transport = toolset.client.transport
    assert isinstance(transport, StreamableHttpTransport)
    assert transport.url == URL


async def test_enable_opens_the_menu_and_every_option_saves_immediately(
    vault: Vault, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    shown = script(
        monkeypatch,
        lists=[pick('auth'), pick('key'), pick('include_instructions')],
        choices=[pick('environment'), pick('false')],
        texts=[typed(' ord_new ')],
    )
    shell = Shell(tmp_path)
    assert await shell.loader.command(['enable', 'ordinal']) == '\n'.join(
        [
            'Enabled ordinal.',
            'Saved Sign-in.',
            'Ordinal uses ORDINAL_ACCESS_TOKEN from /keys. Manage it there.',
            'Saved Sign-in: Saved key from /keys.',
            'Saved Server instructions.',
        ]
    )
    assert shown.opened == ['list', 'choice', 'list', 'text', 'list', 'choice', 'list']
    assert load_keys()[KEY_NAME].get_secret_value() == 'ord_new'
    assert shell.saved() == {'auth': 'key', 'include_instructions': False, 'sign_in': 'key'}
    assert b'ord_new' not in shell.path.read_bytes()
    assert 'ord_new' not in (load_credentials(account=KEY_ACCOUNT) or '')
    ordinal = await shell.next_run()
    assert ordinal.auth == 'ord_new' and not ordinal.include_instructions


async def test_reopening_repicks_a_saved_key_and_options_without_reinstalling(
    vault: Vault, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, store: SettingsStore
) -> None:
    save_key(name='SHARED_ORDINAL', value='shared-token')
    shell = await enabled(tmp_path, monkeypatch, sign_in='environment')
    shown = script(monkeypatch, lists=[pick('key')], choices=[pick('SHARED_ORDINAL')])
    assert await shell.loader.command(['configure', 'ordinal']) == '\n'.join(
        ['Ordinal uses SHARED_ORDINAL from /keys. Manage it there.', 'Saved Sign-in: Saved key from /keys.']
    )
    assert shown.opened == ['list', 'choice', 'list']
    assert shell.saved() == {'auth': 'key', 'include_instructions': True, 'sign_in': 'key'}
    assert (await shell.next_run()).auth == 'shared-token'
    assert set(load_keys()) == {'SHARED_ORDINAL'}
    with pytest.raises(ValueError, match='used by ordinal'):
        rename_key(name='SHARED_ORDINAL', new_name='ELSEWHERE', store=store)


async def test_key_is_resolved_every_run_and_fails_closed(
    vault: Vault, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv(KEY_NAME, 'from-the-environment')
    save_key(name=KEY_NAME, value='first')
    choose_saved_key(KEY_NAME)
    shell = await enabled(tmp_path, monkeypatch, sign_in='key')
    assert (await shell.next_run()).auth == 'first', 'a chosen key wins over the environment'
    script(monkeypatch, lists=[pick('key')], choices=[pick(KEY_NAME)])
    assert await shell.loader.configure('ordinal') == f'Ordinal uses {KEY_NAME} from /keys. Manage it there.'
    save_key(name=KEY_NAME, value='replaced')
    assert (await shell.next_run()).auth == 'replaced'
    delete_key(name=KEY_NAME)
    with pytest.raises(UserError, match=f'{KEY_NAME} is missing'):
        await shell.next_run()


async def test_menu_marks_a_missing_or_invalid_key_and_r_resets(
    vault: Vault, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    save_key(name=KEY_NAME, value='token')
    choose_saved_key(KEY_NAME)
    shell = await enabled(tmp_path, monkeypatch, sign_in='key', include_instructions=False)
    source = OrdinalSource(plugin_host(shell.saved()))
    assert [row.note for row in source.rows()] == ['', '', '']
    delete_key(name=KEY_NAME)
    assert [row.note for row in source.rows()] == ['', 'missing from /keys', '']

    # `/keys` is empty, so the key row goes straight to the masked input.
    script(monkeypatch, lists=[pick('key'), pick('auth')], choices=[CLOSE], texts=[TextInputResult(cancelled=True)])
    assert await shell.loader.configure('ordinal') == UNCHANGED

    menu = FieldMenu(source)
    presses = [menu.reset_marker(None, MenuItem(row.label, value=row.key)) for row in (KEY, INSTRUCTIONS, METHOD)]
    script(monkeypatch, lists=presses)
    assert await shell.loader.configure('ordinal') == (
        'Ordinal uses no /keys entry.\nReset Server instructions.\nReset Sign-in.'
    )
    assert shell.saved() == {'auth': 'browser', 'include_instructions': True, 'sign_in': 'browser'}
    assert source.current(KEY) == KEY.default

    save_credentials(account=KEY_ACCOUNT, value='{"token": "a raw secret"}')
    assert source.current(KEY) == INVALID
    assert [row.note for row in source.rows()] == ['', '', '']


def test_menu_validates_like_saving_would() -> None:
    source = OrdinalSource(plugin_host())
    assert source.problem(METHOD, 'key') is None
    assert source.problem(METHOD, 'sometimes') is not None
    assert source.problem(INSTRUCTIONS, 'false') is None
    assert source.problem(INSTRUCTIONS, 'maybe') is not None
    assert source.current(INSTRUCTIONS) == 'true'
    assert source.apply(METHOD, 'browser') == 'Saved Sign-in.'
    assert source.current(METHOD) == 'browser'
    assert source.title == 'Ordinal'


async def test_typed_token_needs_confirmation_to_replace_a_shared_key(
    vault: Vault, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    save_key(name=KEY_NAME, value='kept')
    shell = await enabled(tmp_path, monkeypatch)
    script(
        monkeypatch,
        lists=[pick('key'), pick('key')],
        choices=[pick('enter'), pick(False), pick('enter'), CLOSE],
        texts=[typed('unwanted'), typed('unwanted')],
    )
    assert await shell.loader.configure('ordinal') == UNCHANGED
    assert load_keys()[KEY_NAME].get_secret_value() == 'kept'

    script(monkeypatch, lists=[pick('key')], choices=[pick('enter'), pick(True)], texts=[typed('wanted')])
    assert 'ORDINAL_ACCESS_TOKEN from /keys' in await shell.loader.configure('ordinal')
    assert load_keys()[KEY_NAME].get_secret_value() == 'wanted'


async def test_cancelled_or_blank_token_changes_nothing(
    vault: Vault, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    shell = await enabled(tmp_path, monkeypatch)
    # No saved keys: the key row goes straight to the masked input.
    script(monkeypatch, lists=[pick('key'), pick('key')], texts=[TextInputResult(cancelled=True), typed('  ')])
    assert await shell.loader.configure('ordinal') == UNCHANGED
    assert load_keys() == {}
    assert shell.saved() == {}


async def test_the_menu_declares_its_rows_and_the_rows_that_ask_more(vault: Vault) -> None:
    menu = await settings_menu()
    assert menu.source.title == 'Ordinal'
    assert [(row.key, row.label) for row in menu.source.rows()] == [
        ('auth', 'Sign-in'),
        ('key', '/keys entry'),
        ('include_instructions', 'Server instructions'),
    ]
    assert list(menu.actions) == ['auth', 'key'] and menu.searchable


async def test_configure_outside_a_terminal_explains_how(vault: Vault) -> None:
    assert await (await load_ordinal(plugin_host())).plugin.configure() == (
        'Configure Ordinal from a terminal: /plugins configure ordinal'
    )


async def test_the_key_action_saves_a_typed_token_and_switches_to_the_key_once(vault: Vault) -> None:
    menu = await settings_menu()
    messages, asked = await act(menu, 'key', [Type(text='ord_typed')])
    assert messages == [
        f'Ordinal uses {KEY_NAME} from /keys. Manage it there.',
        'Saved Sign-in: Saved key from /keys.',
    ]
    assert asked == [TYPING]
    assert menu.source.current(METHOD) == 'key'
    assert menu.source.current(KEY) == KEY_NAME
    assert load_keys()[KEY_NAME].get_secret_value() == 'ord_typed'

    save_key(name='TEAM_ORDINAL', value='ord_team')
    messages, asked = await act(menu, 'key', [Pick(value='TEAM_ORDINAL')])
    assert messages == ['Ordinal uses TEAM_ORDINAL from /keys. Manage it there.']
    [choosing] = asked
    assert (choosing.kind, choosing.title) == ('choose', LABEL)
    assert [option.label for option in choosing.options] == [KEY_NAME, 'TEAM_ORDINAL', 'Enter a different API key']
    assert menu.source.current(KEY) == 'TEAM_ORDINAL'
    assert 'ord_team' not in (load_credentials(account=KEY_ACCOUNT) or '')


async def test_the_key_action_asks_before_replacing_and_backing_out_changes_nothing(vault: Vault) -> None:
    save_key(name=KEY_NAME, value='kept')
    menu = await settings_menu()
    messages, asked = await act(menu, 'key', [Pick(value='enter'), Type(text='unwanted'), Confirm(yes=False)])
    assert messages == []
    assert [(question.kind, question.title) for question in asked] == [
        ('choose', LABEL),
        ('text', LABEL),
        ('confirm', f'{KEY_NAME} is already in /keys'),
    ]
    assert asked[1].secret
    assert (asked[2].yes, asked[2].no) == (
        f'Replace {KEY_NAME} for every plugin and connection that uses it',
        'Keep the saved token',
    )
    assert await act(menu, 'key', [Back()]) == ([], [asked[0]])
    assert load_keys()[KEY_NAME].get_secret_value() == 'kept'
    assert menu.source.current(KEY) == KEY.default
    assert menu.source.current(METHOD) == 'browser'


async def test_the_sign_in_action_saves_the_choice_and_signs_in_only_when_needed(vault: Vault) -> None:
    menu = await settings_menu()
    assert await act(menu, 'auth', [Back()]) == ([], [METHODS])
    assert await act(menu, 'auth', [Pick(value='environment')]) == (['Saved Sign-in.'], [METHODS])
    messages, asked = await act(menu, 'auth', [Pick(value='browser'), Finish()])
    assert messages == ['Saved Sign-in.', 'Signed in to Ordinal.']
    assert asked[0] == replace(METHODS, current='environment')
    assert (asked[1].kind, asked[1].title) == ('wait', 'Signing in to Ordinal')
    assert SignIn.attempts == 1
    assert await act(menu, 'auth', [Pick(value='browser')]) == (['Saved Sign-in.'], [METHODS])
    assert SignIn.attempts == 1, 'already signed in, so the browser stays closed'


async def test_backing_out_of_the_sign_in_action_cancels_it(vault: Vault) -> None:
    SignIn.unfinished = True
    messages, asked = await act(await settings_menu(sign_in='environment'), 'auth', [Pick(value='browser'), Back()])
    assert messages == ['Saved Sign-in.', 'Ordinal sign-in cancelled. Run /ordinal login to try again.']
    assert asked[1].shown == ['https://ordinal.example/authorize']
    assert SignIn.attempts == 1


async def test_each_sign_in_method_is_used_alone(vault: Vault, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    save_key(name=KEY_NAME, value='token')
    choose_saved_key(KEY_NAME)
    monkeypatch.setenv(KEY_NAME, 'from-the-environment')

    environment = await enabled(tmp_path / 'environment', monkeypatch, sign_in='environment')
    ordinal = await environment.next_run()
    assert ordinal.auth is None and ordinal.client is None

    browser = await enabled(tmp_path / 'browser', monkeypatch, sign_in='browser')
    assert await browser.run_capability() is None, 'no sign-in stored, so no tools and no browser'
    await store_sign_in()
    client = (await browser.next_run()).client
    assert isinstance(client, Client)
    assert isinstance(client.transport, StreamableHttpTransport)
    assert client.transport.url == URL
    assert isinstance(client.transport.auth, OAuth) and isinstance(client.transport.auth, MCPSignIn)
    assert SignIn.attempts == 0

    delete_credentials(account=KEY_ACCOUNT)
    key = await enabled(tmp_path / 'key', monkeypatch, sign_in='key')
    with pytest.raises(UserError, match='no /keys entry'):
        await key.next_run()


async def test_automatic_saved_by_an_earlier_build_means_the_browser(
    vault: Vault, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    assert OrdinalSettings.model_validate({'sign_in': 'auto'}) == OrdinalSettings()
    monkeypatch.setenv(KEY_NAME, 'from-the-environment')
    save_key(name='MINE', value='token')
    choose_saved_key('MINE')
    shell = await enabled(tmp_path, monkeypatch, sign_in='auto')
    assert await shell.run_capability() is None, 'neither the environment nor the chosen key is used'
    assert NOT_SIGNED_IN in shell.output.getvalue()
    await store_sign_in()
    assert isinstance((await shell.next_run()).client, Client)
    assert OrdinalSource(plugin_host(shell.saved())).current(METHOD) == 'browser'
    assert SignIn.attempts == 0


async def test_status_names_the_credential_in_use(vault: Vault, monkeypatch: pytest.MonkeyPatch) -> None:
    async def status(**settings: JsonValue) -> str:
        plugin = await load_ordinal(plugin_host(settings))
        return await run(plugin)

    setup = 'Run /plugins configure ordinal to choose how it signs in.'
    assert await status() == NOT_SIGNED_IN
    assert await status(sign_in='key') == f'Ordinal has no /keys entry, so runs fail. {setup}'
    assert await status(sign_in='environment') == f'Ordinal uses `{KEY_NAME}`, which is not set, so runs fail. {setup}'
    monkeypatch.setenv(KEY_NAME, 'token')
    assert await status(sign_in='environment') == f'Ordinal uses `{KEY_NAME}` from the environment.'
    save_key(name='MINE', value='token')
    choose_saved_key('MINE')
    # The browser is the default; neither the environment nor a chosen key replaces it.
    assert await status() == NOT_SIGNED_IN
    assert await status(sign_in='key') == 'Ordinal uses MINE from /keys.'
    delete_key(name='MINE')
    assert await status(sign_in='key') == f'Ordinal uses MINE, which is missing from /keys, so runs fail. {setup}'


async def test_logout_ends_the_browser_session(vault: Vault, monkeypatch: pytest.MonkeyPatch) -> None:
    await store_sign_in()
    terminal(monkeypatch, attached=False)
    plugin = await load_ordinal(plugin_host({'sign_in': 'browser'}))
    assert await run(plugin) == 'Signed in to Ordinal.'
    assert await run(plugin, 'status') == 'Signed in to Ordinal.'
    [auth] = plugin.capabilities
    assert isinstance(auth, OrdinalAuth)
    context = RunContext[None](deps=None, model=TestModel(), usage=RunUsage())
    assert isinstance(await auth(context), Ordinal)
    assert await run(plugin, 'logout') == 'Signed out of Ordinal. Run /ordinal login to sign in again.'
    assert stored_accounts() == set()
    assert await auth(context) is None, 'the next run has no tools rather than reusing the old sign-in'
    assert await run(plugin) == NOT_SIGNED_IN
    assert SignIn.attempts == 0


async def test_unreadable_keyring_is_reported(vault: Vault, monkeypatch: pytest.MonkeyPatch) -> None:
    plugin = await load_ordinal(plugin_host())

    def locked(service: str, account: str) -> str | None:
        raise KeyringLocked('locked')

    monkeypatch.setattr(keyring, 'get_password', locked)
    assert await run(plugin) == 'Could not tell whether Ordinal is signed in: the keyring could not be read.'


async def test_invalid_saved_choice_fails_closed(vault: Vault) -> None:
    save_credentials(account=KEY_ACCOUNT, value='{"token": "a raw secret"}')
    plugin = await load_ordinal(plugin_host({'sign_in': 'key'}))
    [auth] = plugin.capabilities
    assert isinstance(auth, OrdinalAuth)
    with pytest.raises(UserError, match='/plugins configure ordinal'):
        await auth(RunContext[None](deps=None, model=TestModel(), usage=RunUsage()))


@pytest.mark.parametrize('settings', [{'token': 'ord_secret'}, {'sign_in': 'always'}, {'include_instructions': 'yes'}])
async def test_settings_cannot_hold_a_secret_or_invalid_options(
    vault: Vault, tmp_path: Path, settings: dict[str, JsonValue]
) -> None:
    shell = Shell(tmp_path, settings)
    with pytest.raises(PluginError) as raised:
        await shell.loader.enable('ordinal')
    assert 'ord_secret' not in str(raised.value)
    assert shell.loader.capabilities() == []


async def test_command_usage_and_completion(vault: Vault) -> None:
    plugin = await load_ordinal(plugin_host())
    [command] = list(plugin.commands)
    assert command.name == 'ordinal'
    with pytest.raises(ValueError, match=re.escape(USAGE)):
        await run(plugin, 'nope')
    assert list(command.complete([''])) == ['login', 'logout', 'status']
    assert list(command.complete(['logout', ''])) == []


async def test_no_credential_and_no_terminal_fails_to_enable(
    vault: Vault, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    terminal(monkeypatch, attached=False)
    shell = Shell(tmp_path, {'sign_in': 'key'})
    with pytest.raises(PluginError, match='/plugins configure ordinal'):
        await shell.loader.enable('ordinal')
    assert shell.loader.capabilities() == []

    save_key(name=KEY_NAME, value='token')
    choose_saved_key(KEY_NAME)
    script(monkeypatch, lists=[])
    await shell.loader.enable('ordinal')
    assert (await shell.next_run()).auth == 'token'


async def test_without_a_terminal_only_the_chosen_method_counts(vault: Vault, monkeypatch: pytest.MonkeyPatch) -> None:
    terminal(monkeypatch, attached=False)
    monkeypatch.setenv(KEY_NAME, 'token')
    with pytest.raises(UserError, match='sign-in `key`'):
        await load_ordinal(plugin_host({'sign_in': 'key'}))
    plugin = await load_ordinal(plugin_host({'sign_in': 'environment'}))
    assert len(plugin.capabilities) == 1
    monkeypatch.delenv(KEY_NAME)
    with pytest.raises(UserError, match='sign-in `environment`'):
        await load_ordinal(plugin_host({'sign_in': 'environment'}))


@pytest.mark.parametrize('settings', [{}, {'sign_in': 'browser'}])
async def test_no_sign_in_loads_without_tools_and_says_how_never_opening_the_browser(
    vault: Vault, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, settings: dict[str, JsonValue]
) -> None:
    """Loading waits for every plugin, so a browser left open at load would leave Pax unable to run anything."""
    SignIn.unfinished = True
    for attached in (True, False):
        terminal(monkeypatch, attached=attached)
        folder = tmp_path / f'terminal-{attached}'
        folder.mkdir()
        shell = Shell(folder, settings or None)
        with anyio.fail_after(5):
            await shell.loader.enable('ordinal')
            assert await shell.run_capability() is None
        assert NOT_SIGNED_IN in shell.output.getvalue()
        assert SignIn.attempts == 0
        await shell.loader.close('exit')


async def test_key_and_environment_print_no_sign_in_notice(
    vault: Vault, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    shell = Shell(tmp_path, {'sign_in': 'environment'})
    await shell.loader.enable('ordinal')
    assert shell.output.getvalue() == ''
    await shell.loader.close('exit')


async def test_an_invalid_key_choice_is_reported_at_session_start(
    vault: Vault, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    save_credentials(account=KEY_ACCOUNT, value='{"token": "a raw secret"}')
    shell = Shell(tmp_path, {'sign_in': 'key'})
    await shell.loader.enable('ordinal')
    assert 'The saved Ordinal key choice is invalid. Run /plugins configure ordinal' in shell.output.getvalue()
    assert 'a raw secret' not in shell.output.getvalue()
    await shell.loader.close('exit')


async def test_ordinal_login_signs_in_and_the_next_run_connects_without_a_reload(
    vault: Vault, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(
        'pydantic_ai_pax.plugins.sign_in.RUNNERS', Script(lists=[], choices=[UNTIL_CLOSED], texts=[]).runners
    )
    shell = Shell(tmp_path, {'sign_in': 'browser'})
    await shell.loader.enable('ordinal')
    assert await shell.run_capability() is None
    commands = shell.commands
    assert await commands.execute_async('/ordinal') == NOT_SIGNED_IN
    assert await commands.execute_async('/ordinal login') == 'Signed in to Ordinal.'
    assert isinstance((await shell.next_run()).client, Client), 'no reload needed'
    assert await commands.execute_async('/ordinal logout') == (
        'Signed out of Ordinal. Run /ordinal login to sign in again.'
    )
    assert await shell.run_capability() is None
    assert SignIn.attempts == 1
    await shell.loader.close('exit')


async def test_choosing_the_browser_in_the_menu_signs_in(
    vault: Vault, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    shell = Shell(tmp_path)
    await shell.loader.enable('ordinal')
    script(monkeypatch, lists=[pick('auth')], choices=[pick('browser'), UNTIL_CLOSED])
    assert await shell.loader.configure('ordinal') == 'Saved Sign-in.\nSigned in to Ordinal.'
    assert shell.saved() == {'auth': 'browser', 'include_instructions': True, 'sign_in': 'browser'}
    assert isinstance((await shell.next_run()).client, Client)
    assert SignIn.attempts == 1
    await shell.loader.close('exit')


async def test_choosing_the_browser_when_already_signed_in_does_not_open_it(
    vault: Vault, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    await store_sign_in()
    shell = Shell(tmp_path)
    await shell.loader.enable('ordinal')
    shown = script(monkeypatch, lists=[pick('auth')], choices=[pick('browser')])
    assert await shell.loader.configure('ordinal') == 'Saved Sign-in.'
    assert shown.opened == ['list', 'choice', 'list']
    assert SignIn.attempts == 0
    await shell.loader.close('exit')


async def test_esc_cancels_an_unfinished_sign_in(vault: Vault, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    SignIn.unfinished = True
    shell = Shell(tmp_path)
    await shell.loader.enable('ordinal')
    script(monkeypatch, lists=[pick('auth')], choices=[pick('browser'), CLOSE])
    with anyio.fail_after(5):
        message = await shell.loader.configure('ordinal')
    assert message == 'Saved Sign-in.\nOrdinal sign-in cancelled. Run /ordinal login to try again.'
    assert SignIn.attempts == 1
    assert await shell.run_capability() is None
    await shell.loader.close('exit')


async def test_failed_sign_in_is_reported_and_adds_no_tools(
    vault: Vault, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    SignIn.error = RuntimeError('Client failed to connect: authorization denied')
    shell = Shell(tmp_path)
    await shell.loader.enable('ordinal')
    script(monkeypatch, lists=[pick('auth')], choices=[pick('browser'), UNTIL_CLOSED])
    assert await shell.loader.configure('ordinal') == (
        'Saved Sign-in.\nCould not sign in to Ordinal: Client failed to connect: authorization denied. '
        'Run /ordinal login to try again.'
    )
    assert await shell.run_capability() is None
    await shell.loader.close('exit')


async def test_add_replacing_the_builtin_opens_the_menu(
    vault: Vault, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    await store_sign_in()
    shell = Shell(tmp_path)
    script(monkeypatch, lists=[pick('include_instructions')], choices=[pick('true')])
    assert await shell.loader.command(
        ['add', 'ordinal', 'pydantic_ai_pax.builtin_plugins.ordinal', '{"include_instructions": false}']
    ) == ('Replaced built-in ordinal.\nSaved Server instructions.')
    assert (await shell.next_run()).include_instructions


async def test_configure_needs_a_loaded_plugin_with_a_menu(vault: Vault, tmp_path: Path) -> None:
    shell = Shell(tmp_path)
    with pytest.raises(ValueError, match='not loaded; enable it before configuring'):
        await shell.loader.command(['configure', 'ordinal'])
    shell.store.save_plugin(
        BUILTIN.model_copy(update={'id': 'plain', 'factory': 'pydantic_ai_pax.builtin_plugins.repo_context'})
    )
    assert await shell.loader.command(['enable', 'plain']) == 'Enabled plain.'
    with pytest.raises(ValueError, match='no settings menu'):
        await shell.loader.configure('plain')


class Redraw:
    def replace_items(self, items: object) -> None:
        pass


async def test_enabling_in_the_plugins_menu_opens_the_settings_menu(
    vault: Vault, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    shell = Shell(tmp_path)
    script(monkeypatch, lists=[pick('auth')], choices=[pick('environment')])
    notices: list[str | None] = []

    def run_menu(menu: PluginMenu[None]) -> MenuResult:
        notices.append(menu.notice)
        item, save_and_close = menu.items()
        result = menu.toggle(Redraw(), item) if len(notices) == 1 else MenuResult(item=save_and_close)
        assert result is not None
        return result

    assert await open_plugins_menu(shell.loader, run=run_menu) == 'Saved Sign-in.'
    assert notices == [None, 'Saved Sign-in.']
    assert shell.saved() == {'auth': 'environment', 'include_instructions': True, 'sign_in': 'environment'}


async def test_saved_catalog_toggle_becomes_the_built_in(
    vault: Vault, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setenv(KEY_NAME, 'token')
    store = SettingsStore(tmp_path / 'settings.db')

    def shell():
        return create_shell(
            Agent(TestModel()),
            deps=None,
            plugins=(),
            usage_limits=None,
            settings=None,
            project=ProjectSettings(),
            console=Console(file=io.StringIO(), force_terminal=True),
            store=store,
            builtin_plugins=[BUILTIN],
        )

    commands = shell().commands
    [plugins_command] = [command for command in commands if command.name == 'plugins']
    assert 'configure' in list(plugins_command.complete(['']))

    store.save_plugin(PluginSettings(id='ordinal', factory='pydantic_ai_harness.ordinal:Ordinal', enabled=True))
    loader = shell().loader
    [entry] = loader.entries()
    assert entry.builtin and entry.declaration.enabled
    assert entry.declaration.factory == 'pydantic_ai_pax.builtin_plugins.ordinal'
    await loader.load_all()
    [capability] = loader.capabilities()
    # `/plugins reload` re-imports the module, so compare where the class lives rather than its identity.
    assert type(capability).__module__ == 'pydantic_ai_pax.builtin_plugins.ordinal'

    customized = PluginSettings(id='ordinal', factory='pydantic_ai_harness.ordinal:Ordinal', settings={'id': 'mine'})
    store.save_plugin(customized)
    [entry] = shell().loader.entries()
    assert entry.declaration == customized and not entry.builtin


async def test_the_no_terminal_check_runs_off_the_event_loop(vault: Vault, monkeypatch: pytest.MonkeyPatch) -> None:
    terminal(monkeypatch, attached=False)
    on_loop: list[bool] = []
    check = ordinal.missing

    def missing(method: SignInMethod) -> bool:
        on_loop.append(threading.current_thread() is threading.main_thread())
        return check(method)

    monkeypatch.setattr(ordinal, 'missing', missing)
    with pytest.raises(UserError, match='sign-in `key`'):
        await load_ordinal(plugin_host({'sign_in': 'key'}))
    assert on_loop == [False]
