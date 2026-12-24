"""The built-in `pylon` plugin: its declaration, settings menu, `/keys` reference, and connection."""

import inspect
import io
import threading
from collections.abc import Callable
from pathlib import Path
from types import SimpleNamespace

import anyio
import pytest
from fastmcp import Client
from fastmcp.client.auth.oauth import TokenStorageAdapter
from fastmcp.client.transports import StreamableHttpTransport
from mcp.shared.auth import OAuthToken
from pydantic import JsonValue, ValidationError
from rich.console import Console
from termflow.tui import MenuItem
from termflow.tui.completion import CompleteEvent, Document
from termflow.tui.menu import MenuResult
from termflow.tui.textinput import TextInputResult

from pydantic_ai import Agent, RunContext
from pydantic_ai.capabilities import AbstractCapability
from pydantic_ai.exceptions import UserError
from pydantic_ai.models.test import TestModel
from pydantic_ai.usage import RunUsage
from pydantic_ai_harness.pylon import Pylon
from pydantic_ai_pax import DEFAULT_PLUGINS
from pydantic_ai_pax.builtin_plugins import pylon
from pydantic_ai_pax.commands import Commands
from pydantic_ai_pax.config import api_keys
from pydantic_ai_pax.config.credential_store import load_credentials, save_credentials
from pydantic_ai_pax.config.settings_store import SettingsStore
from pydantic_ai_pax.mcp import OAuthSignIn, SignIn as MCPSignIn, TokenStore, http_client
from pydantic_ai_pax.plugins import LoadedPlugin, PluginHost, SessionStart, load_plugin
from pydantic_ai_pax.plugins.loader import PluginLoader
from pydantic_ai_pax.plugins.menus import Option, SettingsMenu
from pydantic_ai_pax.ui.menus import dialogs
from pydantic_ai_pax.ui.menus.field_menu import FieldMenu
from pydantic_ai_pax.ui.menus.menu_worker import without_terminal
from tests.pax.dialog_script import Back, Confirm, Finish, Pick, ScriptedDialogs, Type
from tests.pax.menu_script import UNTIL_CLOSED, Script, pick, typed

pytestmark = pytest.mark.anyio

CLOSE = MenuResult(cancelled=True)
CTX = RunContext[None](deps=None, model=TestModel(), usage=RunUsage())
SIGNED_OUT = 'Not signed in to Pylon. Run /pylon login to sign in.'
CANCELLED = 'Pylon sign-in cancelled. Run /pylon login to try again.'
FAILED = 'Could not sign in to Pylon: authorization denied. Run /pylon login to try again.'
CHOSE_BROWSER = 'Pylon sign-in: Browser sign-in (OAuth). Applies from the next run.'
CHOSE_KEY = 'Pylon sign-in: Named key from /keys. Applies from the next run.'
KEY_LABEL = 'PYLON_ACCESS_TOKEN (a Pylon OAuth access token; Pylon API keys are not accepted)'


class SignIn:
    """Stands in for `OAuthSignIn.sign_in`, which would open the browser; it stores tokens as FastMCP would."""

    attempts: int = 0
    error: Exception | None = None
    unfinished: bool = False
    """The browser sign-in is never completed, so it waits until cancelled."""

    @staticmethod
    async def sign_in(method: OAuthSignIn, *, show: Callable[[str], object]) -> None:
        assert method is pylon.SIGN_IN
        SignIn.attempts += 1
        if SignIn.error is not None:
            raise SignIn.error
        if SignIn.unfinished:
            show('Open https://mcp.usepylon.com/authorize')
            await anyio.sleep_forever()
        await store_sign_in()


@pytest.fixture(autouse=True)
def sign_in(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(OAuthSignIn, 'sign_in', SignIn.sign_in)
    monkeypatch.setattr(SignIn, 'attempts', 0)
    monkeypatch.setattr(SignIn, 'error', None)
    monkeypatch.setattr(SignIn, 'unfinished', False)


async def store_sign_in() -> None:
    tokens = TokenStorageAdapter(TokenStore(pylon.TOKEN_ACCOUNT), server_url=pylon.PYLON_MCP_URL)
    await tokens.set_tokens(OAuthToken(access_token='access', token_type='Bearer', expires_in=3600))


def make_plugin(settings: dict[str, JsonValue] | None = None, *, terminal: bool = False) -> LoadedPlugin[None]:
    host: PluginHost[None] = PluginHost(
        name='pylon', console=Console(file=io.StringIO(), force_terminal=terminal), settings=settings or {}
    )
    return load_plugin(pylon.PylonPlugin, host)


def menu(loaded: LoadedPlugin[None]) -> SettingsMenu:
    plugin = loaded.plugin
    assert isinstance(plugin, pylon.PylonPlugin)
    return plugin.settings_menu()


async def for_run(loaded: LoadedPlugin[None]) -> Pylon[None] | None:
    """What the plugin builds for the next run."""
    [capability] = loaded.capabilities
    assert not isinstance(capability, AbstractCapability), 'rebuilt per run from the current settings'
    running = capability(CTX)
    assert inspect.isawaitable(running)
    result = await running
    assert result is None or (isinstance(result, Pylon) and result.defer_loading)
    return result


async def built(loaded: LoadedPlugin[None]) -> Pylon[None]:
    """The `Pylon` the plugin builds for the next run, which must connect."""
    result = await for_run(loaded)
    assert result is not None
    return result


def config(settings: dict[str, JsonValue] | None = None) -> pylon.PylonSource[None]:
    return pylon.PylonSource(make_plugin(settings).host)


def reset(key: str) -> MenuResult:
    return FieldMenu(config()).reset_marker(None, MenuItem(key, value=key))


def loader(
    store: SettingsStore,
    *,
    settings: dict[str, JsonValue] | None = None,
    output: io.StringIO | None = None,
    terminal: bool = False,
) -> PluginLoader[None]:
    [declaration] = [plugin for plugin in DEFAULT_PLUGINS if plugin.id == 'pylon']
    if settings is not None:
        declaration = declaration.model_copy(update={'settings': settings})
    return PluginLoader(
        store=store,
        console=Console(file=output or io.StringIO(), width=200, force_terminal=terminal),
        commands=Commands(),
        session_start=lambda: SessionStart(agent=Agent(TestModel())),
        builtin=(declaration,),
    )


async def command(loaded: LoadedPlugin[None], *args: str) -> str:
    [registered] = loaded.commands
    result = registered.handler(list(args))
    assert not isinstance(result, str)
    return await result


def pylon_tools(loaded: LoadedPlugin[None]) -> list[str]:
    """Run once and report the Pylon tools the run could see; `TestModel` calls none of them."""
    model = TestModel(call_tools=[])
    Agent(model, deps_type=type(None), capabilities=loaded.capabilities).run_sync('hi')
    assert model.last_model_request_parameters is not None
    return [tool.name for tool in model.last_model_request_parameters.function_tools]


class TestDeclarationAndConnection:
    def test_declared_as_disabled_clai_built_in(self) -> None:
        [declaration] = [plugin for plugin in DEFAULT_PLUGINS if plugin.id == 'pylon']
        assert declaration.factory == 'pydantic_ai_pax.builtin_plugins.pylon'
        assert not declaration.enabled
        assert declaration.settings == {}, 'nothing secret, or otherwise, is declared'

    def test_no_key_chosen_means_no_pylon_tools(self) -> None:
        assert pylon_tools(make_plugin()) == []

    async def test_key_mode_passes_the_capability_options(self) -> None:
        api_keys.save_key(name='SHARED_PYLON', value='secret')
        save_credentials(account='pylon', value='{"token": {"name": "SHARED_PYLON"}}')
        capability = await built(make_plugin({'read_only': True, 'include_instructions': False}))
        assert capability.client is None and capability.read_only and not capability.include_instructions

    async def test_shared_key_is_referenced_and_resolved_each_run(self, store: SettingsStore) -> None:
        api_keys.save_key(name='SHARED_PYLON', value='first')
        assert await pylon.pick_key(ScriptedDialogs([Pick(value='SHARED_PYLON')])) == [
            'Pylon connects with SHARED_PYLON from /keys.'
        ]
        loaded = make_plugin()
        assert (await built(loaded)).auth == 'first'
        api_keys.save_key(name='SHARED_PYLON', value='replaced')
        assert (await built(loaded)).auth == 'replaced', (
            'replacing the key in /keys reaches the next run without a reload'
        )
        with pytest.raises(ValueError, match='used by pylon'):
            api_keys.rename_key(name='SHARED_PYLON', new_name='OTHER', store=store)

    def test_deleted_key_fails_the_run_closed(self) -> None:
        api_keys.save_key(name='PYLON_ACCESS_TOKEN', value='secret')
        save_credentials(account='pylon', value='{"token": {"name": "PYLON_ACCESS_TOKEN"}}')
        api_keys.delete_key(name='PYLON_ACCESS_TOKEN')
        with pytest.raises(UserError, match='PYLON_ACCESS_TOKEN is missing'):
            pylon_tools(make_plugin())

    def test_invalid_saved_reference_fails_closed(self) -> None:
        save_credentials(account='pylon', value='{"token": "inline-secret"}')
        with pytest.raises(UserError, match='/pylon key'):
            pylon.saved_key()
        assert config().current(config().rows()[1]) == '(invalid; choose again)'

    async def test_stored_browser_sign_in_connects_without_the_browser(self) -> None:
        await store_sign_in()
        capability = await built(make_plugin({'auth': 'browser'}))
        client = capability.client
        assert isinstance(client, Client)
        transport = client.transport
        assert isinstance(transport, StreamableHttpTransport)
        assert transport.url == pylon.PYLON_MCP_URL == 'https://mcp.usepylon.com'
        assert isinstance(transport.auth, MCPSignIn) and transport.httpx_client_factory is http_client
        assert SignIn.attempts == 0

    async def test_signed_out_browser_adds_no_tools_and_says_how_to_sign_in(self, tmp_path: Path) -> None:
        """Loading and runs never open the browser, so an unfinished sign-in cannot hold up every prompt."""
        SignIn.unfinished = True
        store = SettingsStore(tmp_path / 'settings.db')
        output = io.StringIO()
        plugins = loader(store, settings={'auth': 'browser'}, output=output)
        with anyio.fail_after(5):
            await plugins.enable('pylon')
            [entry] = plugins.entries()
            assert entry.loaded is not None
            assert await for_run(entry.loaded) is None
        assert output.getvalue().count(SIGNED_OUT) == 1
        assert SignIn.attempts == 0
        await plugins.close('exit')

    async def test_key_mode_says_nothing_about_the_browser(self, tmp_path: Path) -> None:
        output = io.StringIO()
        plugins = loader(SettingsStore(tmp_path / 'settings.db'), output=output)
        await plugins.enable('pylon')
        assert output.getvalue() == ''
        await plugins.close('exit')

    @pytest.mark.parametrize('settings', [{'token': 'pylon-token'}, {'auth': 'env'}])
    def test_settings_reject_secrets_and_unknown_modes(self, settings: dict[str, JsonValue]) -> None:
        with pytest.raises(ValidationError):
            make_plugin(settings)


class TestKeyAction:
    async def test_new_token_is_saved_in_keys_and_only_its_name_is_referenced(self) -> None:
        asked = ScriptedDialogs([Type(text=' pylon-secret ')])
        assert await pylon.pick_key(asked) == ['Pylon connects with PYLON_ACCESS_TOKEN from /keys.']
        [text] = asked.asked
        assert (text.kind, text.title, text.secret) == ('text', KEY_LABEL, True), 'no saved keys: straight to typing'
        assert api_keys.load_keys()['PYLON_ACCESS_TOKEN'].get_secret_value() == 'pylon-secret'
        raw = load_credentials(account='pylon')
        assert raw is not None and 'pylon-secret' not in raw
        assert pylon.saved_key() == api_keys.KeyReference(name='PYLON_ACCESS_TOKEN')

    async def test_existing_label_is_not_replaced_without_consent(self) -> None:
        api_keys.save_key(name='PYLON_ACCESS_TOKEN', value='keep')
        asked = ScriptedDialogs([Pick(value='enter'), Type(text='new'), Confirm(yes=False)])
        assert await pylon.pick_key(asked) == []
        [picker, _, confirm] = asked.asked
        assert picker.title == KEY_LABEL
        assert [option.label for option in picker.options] == ['PYLON_ACCESS_TOKEN', 'Enter a different API key']
        assert confirm.title == 'PYLON_ACCESS_TOKEN is already in /keys'
        assert api_keys.load_keys()['PYLON_ACCESS_TOKEN'].get_secret_value() == 'keep'
        assert pylon.saved_key() is None

    async def test_replacing_the_label_with_consent(self) -> None:
        api_keys.save_key(name='PYLON_ACCESS_TOKEN', value='old')
        asked = ScriptedDialogs([Pick(value='enter'), Type(text='new'), Confirm(yes=True)])
        assert await pylon.pick_key(asked) == ['Pylon connects with PYLON_ACCESS_TOKEN from /keys.']
        assert api_keys.load_keys()['PYLON_ACCESS_TOKEN'].get_secret_value() == 'new'

    @pytest.mark.parametrize('answer', [Back(), Type(text='  ')])
    async def test_cancel_and_blank_entries_save_nothing(self, answer: Back | Type) -> None:
        assert await pylon.pick_key(ScriptedDialogs([answer])) == []
        assert pylon.saved_key() is None and api_keys.load_keys() == {}

    async def test_key_deleted_while_picking_is_reported(self, monkeypatch: pytest.MonkeyPatch) -> None:
        async def deleted(**_: object) -> api_keys.KeyReference:
            return api_keys.KeyReference(name='GONE')

        monkeypatch.setattr('pydantic_ai_pax.plugins.keys.choose_key', deleted)
        [message] = await pylon.pick_key(ScriptedDialogs([]))
        assert message.startswith('The selected API key no longer exists.')
        assert pylon.saved_key() is None


class TestSettingsMenu:
    def test_rows_follow_the_sign_in_mode(self) -> None:
        assert [row.key for row in config().rows()] == ['auth', 'key', 'read_only', 'include_instructions']
        browser = config({'auth': 'browser'})
        assert [row.key for row in browser.rows()] == ['auth', 'read_only', 'include_instructions']
        [auth, key, read_only, _] = config().rows()
        assert auth.choices == ('key', 'browser') and not auth.allow_custom
        assert config().current(key) == pylon.NOT_CHOSEN and config().current(read_only) == 'true'

    def test_problem_checks_values_against_the_model(self) -> None:
        [auth, *_] = config().rows()
        assert config().problem(auth, 'browser') is None
        assert config().problem(auth, 'env') is not None

    def test_declares_its_rows_and_the_sign_in_and_key_actions(self) -> None:
        loaded = make_plugin()
        declared = menu(loaded)
        loaded.host.save_settings(pylon.PylonSettings(read_only=False))
        [read_only] = [row for row in declared.source.rows() if row.key == 'read_only']
        assert declared.source.current(read_only) == 'false', 'the menu reads the plugin host'
        assert set(declared.actions) == {'auth', 'key'} and declared.searchable

    async def test_choosing_the_browser_signs_in_through_the_dialogs(self) -> None:
        loaded = make_plugin()
        asked = ScriptedDialogs([Pick(value='browser'), Finish()])
        assert await menu(loaded).actions['auth'](asked) == [CHOSE_BROWSER, 'Signed in to Pylon.']
        [choose, wait] = asked.asked
        assert choose.title == 'Choose Sign-in' and choose.current == 'key'
        assert choose.options == (
            Option(value='key', label='Named key from /keys'),
            Option(value='browser', label='Browser sign-in (OAuth)'),
        )
        assert (wait.kind, wait.title) == ('wait', 'Signing in to Pylon')
        assert loaded.host.settings(pylon.PylonSettings).auth == 'browser'
        assert SignIn.attempts == 1

    @pytest.mark.parametrize(
        ('error', 'unfinished', 'answer', 'message'),
        [(None, True, Back(), CANCELLED), (RuntimeError('authorization denied'), False, Finish(), FAILED)],
    )
    async def test_sign_in_cancelled_or_failed_stays_signed_out(
        self, error: Exception | None, unfinished: bool, answer: Back | Finish, message: str
    ) -> None:
        SignIn.error, SignIn.unfinished = error, unfinished
        loaded = make_plugin()
        with anyio.fail_after(5):
            messages = await menu(loaded).actions['auth'](ScriptedDialogs([Pick(value='browser'), answer]))
        assert messages == [CHOSE_BROWSER, message]
        assert SignIn.attempts == 1
        assert await for_run(make_plugin({'auth': 'browser'})) is None

    async def test_does_not_sign_in_again_or_for_a_key(self) -> None:
        await store_sign_in()
        auth = menu(make_plugin()).actions['auth']
        assert await auth(ScriptedDialogs([Pick(value='browser')])) == [CHOSE_BROWSER]
        assert await auth(ScriptedDialogs([Back()])) == []
        assert await auth(ScriptedDialogs([Pick(value='key')])) == [CHOSE_KEY]
        assert SignIn.attempts == 0

    async def test_configure_shows_the_menu_in_the_terminal(self, monkeypatch: pytest.MonkeyPatch) -> None:
        loaded = make_plugin(terminal=True)
        script = Script(
            lists=[pick('read_only'), pick('include_instructions'), pick('auth'), CLOSE],
            choices=[pick('false'), pick('false'), pick('browser'), UNTIL_CLOSED],
            texts=[],
        )
        monkeypatch.setattr(dialogs, 'RUNNERS', script.runners)
        assert (await loaded.plugin.configure()).splitlines() == [
            'Pylon read-only tools: false. Applies from the next run.',
            'Pylon server instructions: false. Applies from the next run.',
            CHOSE_BROWSER,
            'Signed in to Pylon.',
        ]
        assert loaded.host.settings(pylon.PylonSettings) == pylon.PylonSettings(
            auth='browser', read_only=False, include_instructions=False
        )
        assert SignIn.attempts == 1

    async def test_key_row_opens_the_key_picker_and_reopens_the_menu(self, monkeypatch: pytest.MonkeyPatch) -> None:
        api_keys.save_key(name='SHARED_PYLON', value='secret')
        script = Script(lists=[pick('key'), CLOSE], choices=[pick('SHARED_PYLON')], texts=[])
        monkeypatch.setattr(dialogs, 'RUNNERS', script.runners)
        assert await make_plugin(terminal=True).plugin.configure() == 'Pylon connects with SHARED_PYLON from /keys.'
        assert script.opened == ['list', 'choice', 'list'], 'the menu comes back after the picker'

    async def test_reset_forgets_the_key_and_restores_defaults(self, monkeypatch: pytest.MonkeyPatch) -> None:
        api_keys.save_key(name='SHARED_PYLON', value='secret')
        save_credentials(account='pylon', value='{"token": {"name": "SHARED_PYLON"}}')
        loaded = make_plugin({'read_only': False}, terminal=True)
        script = Script(lists=[reset('key'), reset('read_only'), CLOSE], choices=[], texts=[])
        monkeypatch.setattr(dialogs, 'RUNNERS', script.runners)
        assert (await loaded.plugin.configure()).splitlines() == [
            'Pylon no longer uses a /keys entry; runs get no Pylon tools until you choose one.',
            'Pylon read-only tools: true. Applies from the next run.',
        ]
        assert pylon.saved_key() is None and loaded.host.settings(pylon.PylonSettings) == pylon.PylonSettings()
        assert 'SHARED_PYLON' in api_keys.load_keys(), 'the key itself stays in /keys'

    async def test_closing_without_changes(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr(dialogs, 'RUNNERS', Script(lists=[pick('auth'), CLOSE], choices=[CLOSE], texts=[]).runners)
        assert await make_plugin(terminal=True).plugin.configure() == 'Pylon settings: nothing changed.'

    async def test_configure_outside_a_terminal_explains_how(self) -> None:
        assert await make_plugin().plugin.configure() == (
            'Configure Pylon settings from a terminal: /plugins configure pylon'
        )

    async def test_menu_edits_reach_the_running_capability(self, monkeypatch: pytest.MonkeyPatch) -> None:
        api_keys.save_key(name='SHARED_PYLON', value='secret')
        save_credentials(account='pylon', value='{"token": {"name": "SHARED_PYLON"}}')
        loaded = make_plugin(terminal=True)
        script = Script(lists=[pick('read_only'), CLOSE], choices=[pick('false')], texts=[])
        monkeypatch.setattr(dialogs, 'RUNNERS', script.runners)
        assert await loaded.plugin.configure() == 'Pylon read-only tools: false. Applies from the next run.'
        assert not (await built(loaded)).read_only, 'no reload needed'

    async def test_settings_saved_elsewhere_reach_the_next_run(self) -> None:
        api_keys.save_key(name='SHARED_PYLON', value='secret')
        save_credentials(account='pylon', value='{"token": {"name": "SHARED_PYLON"}}')
        loaded = make_plugin()
        loaded.host.save_settings(pylon.PylonSettings(read_only=False))
        assert not (await built(loaded)).read_only


class TestShellIntegration:
    async def test_enabling_opens_the_settings_menu(self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
        store = SettingsStore(tmp_path / 'settings.db')
        script = Script(lists=[pick('read_only'), CLOSE], choices=[pick('false')], texts=[])
        monkeypatch.setattr(dialogs, 'RUNNERS', script.runners)
        plugins = loader(store, terminal=True)
        assert await plugins.command(['enable', 'pylon']) == (
            'Enabled pylon.\nPylon read-only tools: false. Applies from the next run.'
        )
        assert len(plugins.capabilities()) == 1
        [saved] = store.plugins()
        assert saved.enabled and not pylon.PylonSettings.model_validate(saved.settings).read_only

    async def test_configure_reopens_the_settings_menu(self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
        plugins = loader(SettingsStore(tmp_path / 'settings.db'), terminal=True)
        await plugins.enable('pylon')
        assert plugins.configurable('pylon')
        monkeypatch.setattr(dialogs, 'RUNNERS', Script(lists=[CLOSE], choices=[], texts=[]).runners)
        assert await plugins.command(['configure', 'pylon']) == 'Pylon settings: nothing changed.'

    async def test_saved_settings_survive_a_reload(self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
        store = SettingsStore(tmp_path / 'settings.db')
        monkeypatch.setattr(
            dialogs,
            'RUNNERS',
            Script(lists=[pick('auth'), CLOSE], choices=[pick('browser'), UNTIL_CLOSED], texts=[]).runners,
        )
        plugins = loader(store, terminal=True)
        await plugins.command(['enable', 'pylon'])
        await plugins.reload('pylon')
        [entry] = plugins.entries()
        assert entry.loaded is not None
        assert isinstance((await built(entry.loaded)).client, Client)

    async def test_an_action_run_elsewhere_reloads_the_plugin(self, tmp_path: Path) -> None:
        """As the web UI runs it: the action asks through its own dialogs, then the plugin loads with the new settings."""
        plugins = loader(SettingsStore(tmp_path / 'settings.db'))
        await plugins.enable('pylon')
        asked = ScriptedDialogs([Pick(value='browser'), Finish()])
        messages = await plugins.edit_settings('pylon', lambda declared: declared.actions['auth'](asked))
        assert messages == [CHOSE_BROWSER, 'Signed in to Pylon.']
        [entry] = plugins.entries()
        assert entry.loaded is not None
        assert isinstance((await built(entry.loaded)).client, Client)
        await plugins.close('exit')

    async def test_command_key_status_and_help(self, monkeypatch: pytest.MonkeyPatch) -> None:
        loaded = make_plugin()
        assert 'no key yet' in await command(loaded, 'status')
        assert await command(loaded) == await command(loaded, 'status'), 'bare /pylon reports, as /posthog does'
        script = Script(lists=[], choices=[], texts=[TextInputResult(cancelled=True), typed('secret')])
        monkeypatch.setattr(dialogs, 'RUNNERS', script.runners)
        assert await command(loaded, 'key') == 'Pylon key unchanged.'
        assert await command(loaded, 'key') == 'Pylon connects with PYLON_ACCESS_TOKEN from /keys.'
        assert script.opened == ['text', 'text']
        assert await command(loaded, 'status') == (
            'Pylon connects with PYLON_ACCESS_TOKEN from /keys; read-only tools true, server instructions true.'
        )
        assert await command(make_plugin({'auth': 'browser'}), 'status') == (
            f'{SIGNED_OUT} Pylon uses the browser sign-in; read-only tools true, server instructions true.'
        )
        with pytest.raises(ValueError, match='Usage: /pylon'):
            await command(loaded, 'nope')
        [registered] = loaded.commands
        assert list(registered.complete([])) == ['key', 'login', 'logout', 'status']
        assert list(registered.complete(['s'])) == ['key', 'login', 'logout', 'status']
        assert list(registered.complete(['key', ''])) == []
        registry = Commands()
        registry.register(registered)
        assert [c.text for c in registry.get_completions(Document('/pylon s'), CompleteEvent())] == ['status']
        assert [c.text for c in registry.get_completions(Document('/pylon lo'), CompleteEvent())] == ['login', 'logout']

    async def test_login_and_logout_apply_to_the_next_run_without_a_reload(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(
            'pydantic_ai_pax.plugins.sign_in.RUNNERS', Script(lists=[], choices=[UNTIL_CLOSED], texts=[]).runners
        )
        loaded = make_plugin({'auth': 'browser'})
        assert await for_run(loaded) is None
        assert await command(loaded, 'login') == 'Signed in to Pylon.'
        assert isinstance((await built(loaded)).client, Client), 'no reload needed'
        assert (await command(loaded, 'status')).startswith('Signed in to Pylon. Pylon uses the browser sign-in;')
        assert await command(loaded, 'logout') == 'Signed out of Pylon. Run /pylon login to sign in again.'
        assert await for_run(loaded) is None
        assert SignIn.attempts == 1

    async def test_login_cancelled_or_failed(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr(
            'pydantic_ai_pax.plugins.sign_in.RUNNERS', Script(lists=[], choices=[CLOSE, UNTIL_CLOSED], texts=[]).runners
        )
        SignIn.unfinished = True
        loaded = make_plugin({'auth': 'browser'})
        with anyio.fail_after(5):
            assert await command(loaded, 'login') == CANCELLED
        SignIn.error = RuntimeError('authorization denied')
        assert await command(loaded, 'login') == FAILED
        assert await for_run(loaded) is None


async def test_the_key_is_resolved_off_the_event_loop(monkeypatch: pytest.MonkeyPatch) -> None:
    on_loop: list[bool] = []

    def resolve() -> None:
        on_loop.append(threading.current_thread() is threading.main_thread())

    monkeypatch.setattr(pylon, '_KEY_SLOT', SimpleNamespace(resolve=resolve))
    assert await for_run(make_plugin({'auth': 'key'})) is None
    assert on_loop == [False]


def test_tools_default_to_read_only() -> None:
    """Not a VCR test: it pins a local settings default and the menu row that shows it."""
    assert pylon.PylonSettings().read_only
    assert [row.default for row in config().rows() if row.key == 'read_only'] == ['true']


async def test_key_command_asks_through_the_web_ui() -> None:
    api_keys.save_key(name='SHARED_PYLON', value='secret')
    asked = ScriptedDialogs([Pick(value='SHARED_PYLON')])
    with without_terminal('/pylon key', dialogs=asked):
        assert await command(make_plugin(), 'key') == 'Pylon connects with SHARED_PYLON from /keys.'
    assert asked.unused == []
