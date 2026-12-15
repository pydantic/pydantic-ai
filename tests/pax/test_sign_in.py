"""The shared sign-in API: sign in only on request, behind a waiting screen; runs never open a browser."""

import gc
import io
import os
import socket
import subprocess
import threading
import webbrowser
from collections.abc import AsyncIterator, Callable
from functools import partial
from pathlib import Path
from types import SimpleNamespace

import anyio
import httpx
import httpx2
import pytest
import uvicorn
from fastmcp import FastMCP
from fastmcp.client.auth.oauth import OAuth, TokenStorageAdapter
from fastmcp.client.transports import SSETransport
from fastmcp.server.auth.providers.in_memory import InMemoryOAuthProvider
from mcp.server.auth.settings import ClientRegistrationOptions
from mcp.shared.auth import OAuthToken
from rich.console import Console
from termflow.ansi import make_link
from termflow.tui import MenuItem
from termflow.tui.menu import Menu, MenuResult

from pydantic_ai.exceptions import PydanticAIDeprecationWarning, UserError
from pydantic_ai_pax.commands import Command, Commands
from pydantic_ai_pax.mcp import OAuthSignIn, TokenStore
from pydantic_ai_pax.mcp.client import Shown
from pydantic_ai_pax.plugins import sign_in
from pydantic_ai_pax.plugins.sign_in import (
    SignInRequiredError,
    run_subcommand,
    sign_in_command,
    sign_in_now,
    sign_out_now,
    status,
    wait_for_sign_in,
    warn_if_signed_out,
)
from pydantic_ai_pax.ui.menus import dialogs
from pydantic_ai_pax.ui.menus.dialogs import TerminalDialogs, use_runners
from pydantic_ai_pax.ui.menus.field_menu import Runners
from tests._timeouts import READINESS_WAIT_TIMEOUT
from tests.pax.dialog_script import Asked, Back, Finish, ScriptedDialogs
from tests.pax.menu_script import UNTIL_CLOSED, Script, show_through
from tests.pax.planted_programs import simulate_windows_webbrowser

pytestmark = pytest.mark.anyio

CLOSE = MenuResult(cancelled=True)


class Service:
    """A `SignInMethod` whose sign-in waits for the test, or fails, instead of a browser."""

    service = 'Example'
    setup = '/example login'

    def __init__(self, *, state: bool | None = False, error: Exception | None = None, hang: bool = False) -> None:
        self.state = state
        self.error = error
        self.hang = hang
        self.shown: Callable[[str], object] | None = None
        self.started = threading.Event()
        """Set once the sign-in has shown its first lines, for a waiting screen that runs on another thread."""
        self.checks = 0

    def signed_in(self) -> bool | None:
        self.checks += 1
        return self.state

    async def sign_in(self, *, show: Callable[[str], object]) -> None:
        self.shown = show
        show('Open https://example.test/one')
        show('Open https://example.test/two')
        self.started.set()
        if self.error is not None:
            raise self.error
        if self.hang:
            await anyio.sleep_forever()
        self.state = True

    def sign_out(self) -> None:
        self.state = False


def runners(*choices: MenuResult) -> Runners:
    return Script(lists=[], choices=list(choices), texts=[]).runners


async def test_status_has_one_wording_for_each_state() -> None:
    assert status(Service(state=True)) == 'Signed in to Example.'
    assert status(Service(state=False)) == 'Not signed in to Example. Run /example login to sign in.'
    assert status(Service(state=None)) == (
        'Could not tell whether Example is signed in: the keyring could not be read.'
    )


async def test_sign_in_now_reports_success_failure_and_cancellation() -> None:
    service = Service()
    signing_in = ScriptedDialogs([Finish()])
    assert await sign_in_now(service, dialogs=signing_in) == 'Signed in to Example.'
    assert service.state is True
    assert signing_in.asked == [
        Asked(
            kind='wait',
            title='Signing in to Example',
            description=(
                'Finish signing in to Example in your browser.\n\nEsc cancels; Pax keeps working without Example.'
            ),
            shown=['Open https://example.test/one', 'Open https://example.test/two'],
        )
    ]
    failing = Service(error=RuntimeError('Client failed to connect: access_denied.'))
    assert await sign_in_now(failing, dialogs=ScriptedDialogs([Finish()])) == (
        'Could not sign in to Example: Client failed to connect: access_denied. Run /example login to try again.'
    )
    waiting = Service(hang=True)
    with anyio.fail_after(5):
        message = await sign_in_now(waiting, dialogs=ScriptedDialogs([Back()]))
    assert message == 'Example sign-in cancelled. Run /example login to try again.'
    assert waiting.state is False


async def test_the_terminal_waiting_screen_closes_when_the_sign_in_finishes_or_on_esc() -> None:
    service = Service()
    assert await wait_for_sign_in(service, dialogs=TerminalDialogs(runners(UNTIL_CLOSED)))
    assert service.state is True
    waiting = Service(hang=True)
    with anyio.fail_after(5):
        assert not await wait_for_sign_in(waiting, dialogs=TerminalDialogs(runners(CLOSE)))
    assert waiting.state is False


async def test_the_waiting_screen_shows_the_latest_text_and_repaints_for_it(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(dialogs, 'menu_key', lambda: 'esc')
    service = Service(hang=True)
    seen: list[tuple[str, str]] = []

    def run_choice(menu: Menu) -> MenuResult:
        assert service.started.wait(timeout=5)
        read_key: Callable[[], str] = menu._read_key  # pyright: ignore[reportPrivateUsage]
        preview = menu._preview  # pyright: ignore[reportPrivateUsage]
        assert preview is not None and service.shown is not None
        item = MenuItem('Cancel', value=None)
        seen.append((read_key(), preview(item)))
        service.shown('Enter code: ABCD')
        seen.append((read_key(), preview(item)))
        assert read_key() == 'esc', 'with nothing new, keys come from the terminal'
        return CLOSE  # Esc

    scripted = Runners(run_list=lambda menu: CLOSE, run_choice=run_choice, run_text=lambda widget: CLOSE)  # pyright: ignore[reportArgumentType]
    with anyio.fail_after(5):
        assert not await wait_for_sign_in(service, dialogs=TerminalDialogs(scripted))
    [(first_key, first), (second_key, second)] = seen
    assert first_key == second_key == dialogs._REDRAW  # pyright: ignore[reportPrivateUsage]
    assert first.splitlines() == [
        'Finish signing in to Example in your browser.',
        '',
        'Esc cancels; Pax keeps working without Example.',
        '',
        f'Open {make_link("https://example.test/two", "https://example.test/two")}',
    ]
    assert second.endswith('Esc cancels; Pax keeps working without Example.\n\nEnter code: ABCD')


async def test_sign_out_and_the_session_start_notice() -> None:
    service = Service(state=True)
    output = io.StringIO()
    console = Console(file=output, width=200)
    assert await warn_if_signed_out(service, console)
    assert output.getvalue() == ''
    assert await sign_out_now(service) == 'Signed out of Example. Run /example login to sign in again.'
    checks = service.checks
    assert not await warn_if_signed_out(service, console)
    assert output.getvalue() == 'Not signed in to Example. Run /example login to sign in.\n'
    assert service.checks == checks + 1, 'the notice reuses the answer read off the loop'
    service.state = None
    assert not await warn_if_signed_out(service, console)
    assert output.getvalue().endswith('Could not tell whether Example is signed in: the keyring could not be read.\n')
    assert await sign_in.is_signed_in(service) is False
    service.state = True
    assert await sign_in.is_signed_in(service) is True


async def test_the_shared_command(monkeypatch: pytest.MonkeyPatch) -> None:
    service = Service()
    show_through(runners(UNTIL_CLOSED))
    command = sign_in_command('example', service)
    commands = Commands()
    commands.register_many([command])
    assert list(command.complete([])) == ['login', 'logout', 'status']
    assert list(command.complete(['login', ''])) == []
    assert await commands.execute_async('/example') == 'Not signed in to Example. Run /example login to sign in.'
    assert await commands.execute_async('/example login') == 'Signed in to Example.'
    assert await commands.execute_async('/example status') == 'Signed in to Example.'
    assert await commands.execute_async('/example logout') == (
        'Signed out of Example. Run /example login to sign in again.'
    )
    assert await run_subcommand(service, []) == 'Not signed in to Example. Run /example login to sign in.'
    assert await run_subcommand(service, ['login'], dialogs=ScriptedDialogs([Finish()])) == 'Signed in to Example.'
    assert await run_subcommand(service, ['status']) == 'Signed in to Example.'
    assert await run_subcommand(service, ['logout']) == 'Signed out of Example. Run /example login to sign in again.'
    assert await run_subcommand(service, ['key']) is None
    assert await run_subcommand(service, ['login', 'extra']) is None
    with pytest.raises(ValueError, match=r'Usage: /example \[login \| logout \| status\]'):
        await commands.execute_async('/example key')

    # `sign_in_subcommands` accepts a dynamic callable and merges with custom subcommands.
    current = [Service(state=False)]
    merged = Command.subcommands(
        'dyn',
        'Dynamic sign-in',
        {'extra': lambda: 'extra-ok', **sign_in.sign_in_subcommands(lambda: current[0])},
        default='status',
    )
    assert await merged.run(['extra']) == 'extra-ok'
    assert await merged.run(['status']) == 'Not signed in to Example. Run /example login to sign in.'
    current[0] = Service(state=True)
    assert await merged.run(['status']) == 'Signed in to Example.'
    assert await merged.run(['logout']) == 'Signed out of Example. Run /example login to sign in again.'


@pytest.fixture
async def oauth_server() -> AsyncIterator[str]:
    """A local MCP server behind OAuth; its authorization endpoint approves at once, as a signed-in user would."""
    # The server is handed the socket it will serve on, so no other process can take the port in between.
    reserved = socket.socket()
    reserved.bind(('127.0.0.1', 0))
    port = reserved.getsockname()[1]
    base = f'http://127.0.0.1:{port}'
    server = FastMCP(
        'signed',
        auth=InMemoryOAuthProvider(base_url=base, client_registration_options=ClientRegistrationOptions(enabled=True)),
    )

    @server.tool
    def ping() -> str:
        return 'pong'  # pragma: no cover -- listed, never called

    running = uvicorn.Server(uvicorn.Config(server.http_app(), log_level='error'))
    with reserved:
        async with anyio.create_task_group() as tasks:
            tasks.start_soon(partial(running.serve, sockets=[reserved]))
            with anyio.fail_after(10):
                while not running.started:
                    await anyio.sleep(0.01)
            yield f'{base}/mcp'
            running.should_exit = True
    # Collect the stream the server leaves now, under this test's warning filter, not during a later test.
    gc.collect()


@pytest.fixture
def browser(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """Approve in a 'browser' by following the authorization redirects to Pax's callback server."""
    opened: list[str] = []

    def open_browser(url: str, *args: object, **kwargs: object) -> bool:
        opened.append(url)
        threading.Thread(target=lambda: httpx.get(url, follow_redirects=True, timeout=10), daemon=True).start()
        return True

    monkeypatch.setattr(webbrowser, 'open', open_browser)
    return opened


# The in-process MCP server, not Pax's client, leaves a session stream for the collector (`mcp.server.streamable_http`).
@pytest.mark.filterwarnings(
    # Python 3.14 says "while calling deallocator"; earlier versions say "in:".
    r'ignore:Exception ignored .*MemoryObjectReceiveStream\.__del__:pytest.PytestUnraisableExceptionWarning'
)
async def test_oauth_runs_never_open_a_browser_and_sign_in_is_only_on_request(
    oauth_server: str, browser: list[str]
) -> None:
    method = OAuthSignIn(name='plugin_example', service='Example', setup='/example login', url=oauth_server)
    assert not await anyio.to_thread.run_sync(method.signed_in)
    with anyio.fail_after(10), pytest.raises(RuntimeError) as raised:
        async with method.client():
            pass  # pragma: no cover -- never connects
    assert 'Not signed in to Example. Run /example login to sign in.' in str(raised.value)
    assert isinstance(raised.value.__cause__, SignInRequiredError)
    assert browser == []

    shown: list[str] = []
    with anyio.fail_after(30):
        await method.sign_in(show=shown.append)
    assert len(browser) == 1
    assert shown[-1] == f'If no browser opened, open this link:\n{browser[0]}'
    assert await anyio.to_thread.run_sync(method.signed_in)

    async with method.client() as client:
        assert [tool.name for tool in await client.list_tools()] == ['ping']
    assert len(browser) == 1, 'a run with stored tokens opens nothing'

    await anyio.to_thread.run_sync(method.sign_out)
    assert not await anyio.to_thread.run_sync(method.signed_in)


def use_browsers(monkeypatch: pytest.MonkeyPatch, *controllers: webbrowser.BaseBrowser) -> None:
    """Make `controllers` all the browsers `webbrowser` knows, in the order it tries them."""
    monkeypatch.setattr(webbrowser, '_tryorder', [])
    monkeypatch.setattr(webbrowser, '_browsers', {})
    for index, controller in enumerate(controllers):
        webbrowser.register(f'browser-{index}', None, controller)


@pytest.mark.parametrize(
    ('platform', 'controllers', 'filename', 'refused'),
    [
        ('win32', [webbrowser.BackgroundBrowser('firefox')], 'firefox.exe', 'firefox.exe'),
        # Not a `GenericBrowser`, as Windows' Edge entry is not, and a name with an extension is started as written.
        ('win32', [webbrowser.Chrome('MicrosoftEdge.exe')], 'MicrosoftEdge.exe', 'MicrosoftEdge.exe'),
        ('win32', [webbrowser.GenericBrowser(['opener.cmd', '%s'])], 'opener.cmd', 'opener.cmd'),
        ('win32', [webbrowser.BackgroundBrowser('firefox')], 'firefox', None),
        # A drive alone is no folder: Windows reads `C:firefox` from that drive's working directory.
        ('win32', [webbrowser.BackgroundBrowser('C:firefox')], 'firefox.exe', 'firefox.exe'),
        # A program given with its folder is not looked up.
        ('win32', [webbrowser.BackgroundBrowser('./firefox')], 'firefox.exe', None),
        # Windows' default browser has no program name.
        ('win32', [webbrowser.GenericBrowser('')], '.exe', None),
        # A later browser, which `webbrowser.open` goes on to when the ones before it fail.
        (
            'win32',
            [webbrowser.GenericBrowser(''), webbrowser.BackgroundBrowser('firefox')],
            'firefox.exe',
            'firefox.exe',
        ),
        (
            'win32',
            [webbrowser.BackgroundBrowser('./chrome'), webbrowser.BackgroundBrowser('firefox')],
            'firefox.exe',
            'firefox.exe',
        ),
        ('linux', [webbrowser.BackgroundBrowser('firefox')], 'firefox.exe', None),
    ],
)
async def test_a_browser_in_the_working_directory(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    platform: str,
    controllers: list[webbrowser.BaseBrowser],
    filename: str,
    refused: str | None,
) -> None:
    """Windows could start it instead of the browser `webbrowser` names, and FastMCP's handler takes no path to one."""
    handled: list[str] = []

    async def redirect_handler(self: OAuth, authorization_url: str) -> None:
        handled.append(authorization_url)

    monkeypatch.setattr(OAuth, 'redirect_handler', redirect_handler)
    use_browsers(monkeypatch, *controllers)
    monkeypatch.setattr('pydantic_ai_pax.mcp.client.sys', SimpleNamespace(platform=platform))
    monkeypatch.chdir(tmp_path)
    (tmp_path / filename).write_text('')
    shown: list[str] = []
    auth = Shown('plugin_example', callback_host='127.0.0.1', show=shown.append)
    url = 'https://auth.example/authorize'
    if refused is None:
        await auth.redirect_handler(url)
        assert handled == [url]
        assert shown == [f'If no browser opened, open this link:\n{url}']
    else:
        with pytest.raises(RuntimeError) as raised:
            await auth.redirect_handler(url)
        assert str(raised.value) == (
            f'The folder Pax runs in holds {refused}, which Windows could run as your browser. '
            'Move it out, or start Pax from another folder.'
        )
        assert handled == shown == []


@pytest.mark.parametrize(
    'browsers',
    [
        pytest.param(None, id='default-browser-fails'),
        pytest.param(('missing-browser', 'firefox'), id='first-of-BROWSER-is-missing'),
    ],
)
async def test_no_fallback_browser_comes_from_the_working_directory(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, browsers: tuple[str, ...] | None
) -> None:
    """When a browser fails on Windows, FastMCP's `webbrowser.open` goes on to the next one, by bare name.

    Simulated on POSIX: `webbrowser` registers its browsers as on Windows, and the only one it finds besides
    Windows' default is a file in the working directory. `Popen` is replaced, so nothing starts a process.
    """
    handed: list[object] = []

    monkeypatch.chdir(tmp_path)
    (tmp_path / 'firefox.exe').touch()
    monkeypatch.delenv('BROWSER', raising=False)
    if browsers is not None:
        monkeypatch.setenv('BROWSER', os.pathsep.join(browsers))
    simulate_windows_webbrowser(monkeypatch, webbrowser.BaseBrowser)
    monkeypatch.setattr(subprocess, 'Popen', handed.append)
    monkeypatch.setattr('pydantic_ai_pax.mcp.client.sys', SimpleNamespace(platform='win32'))
    shown: list[str] = []
    auth = Shown('plugin_example', callback_host='127.0.0.1', show=shown.append)
    transport = httpx2.MockTransport(lambda request: httpx2.Response(302))
    monkeypatch.setattr(auth, 'httpx_client_factory', partial(httpx2.AsyncClient, transport=transport))
    with pytest.raises(RuntimeError, match=r'The folder Pax runs in holds firefox\.exe'):
        await auth.redirect_handler('https://auth.example/authorize')
    assert handed == shown == []


# The in-process MCP server, not Pax's client, leaves a session stream for the collector (`mcp.server.streamable_http`).
@pytest.mark.filterwarnings(
    r'ignore:Exception ignored .*MemoryObjectReceiveStream\.__del__:pytest.PytestUnraisableExceptionWarning'
)
async def test_a_refused_browser_reaches_the_sign_in_error(
    oauth_server: str, browser: list[str], monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    use_browsers(monkeypatch, webbrowser.BackgroundBrowser('firefox'))
    monkeypatch.setattr('pydantic_ai_pax.mcp.client.sys', SimpleNamespace(platform='win32'))
    monkeypatch.chdir(tmp_path)
    (tmp_path / 'firefox.exe').write_text('')
    method = OAuthSignIn(name='plugin_example', service='Example', setup='/example login', url=oauth_server)
    with (
        anyio.fail_after(READINESS_WAIT_TIMEOUT),
        pytest.raises(RuntimeError, match=r'The folder Pax runs in holds firefox\.exe'),
    ):
        await method.sign_in(show=list[str]().append)
    assert browser == []


async def test_a_sign_in_belongs_to_the_url_it_was_made_for() -> None:
    """A plugin whose URL follows its settings is signed out after the URL changes, so its menu offers to sign in."""
    read_only = 'https://mcp.example/mcp?read_only=true'
    await TokenStorageAdapter(TokenStore('plugin_example'), server_url=read_only).set_tokens(
        OAuthToken(access_token='a', token_type='Bearer', expires_in=3600)
    )

    def method(url: str) -> OAuthSignIn:
        return OAuthSignIn(name='plugin_example', service='Example', setup='/x', url=url)

    assert method(read_only).signed_in()
    assert method(f'{read_only}/').signed_in(), 'FastMCP keys tokens without a trailing slash'
    assert not method('https://mcp.example/mcp').signed_in()
    assert TokenStore('plugin_example').signed_in(), 'without a URL, any stored sign-in counts'


async def test_oauth_over_sse_and_with_headers() -> None:
    method = OAuthSignIn(
        name='plugin_example',
        service='Example',
        setup='/x',
        url='https://mcp.example/sse',
        headers={'X-A': 'b'},
        sse=True,
    )
    transport = method.transport()
    assert isinstance(transport, SSETransport)
    assert transport.headers == {'X-A': 'b'}
    assert transport.url == 'https://mcp.example/sse'


def test_sign_in_required_error_is_a_user_error() -> None:
    assert issubclass(SignInRequiredError, UserError)
    assert not hasattr(sign_in, 'SignInRequired')


async def test_dialogs_go_by_keyword_and_the_method_can_follow_settings() -> None:
    """Pins the sign-in helpers' argument and deprecation handling in-process; no provider exchange, so no cassette."""
    service = Service()
    with pytest.warns(PydanticAIDeprecationWarning, match='Pass `dialogs` to `wait_for_sign_in` by keyword'):
        assert await wait_for_sign_in(service, ScriptedDialogs([Finish()]))  # pyright: ignore[reportDeprecated]
    with pytest.warns(PydanticAIDeprecationWarning, match='Pass `dialogs` to `sign_in_now` by keyword'):
        assert await sign_in_now(service, ScriptedDialogs([Finish()])) == 'Signed in to Example.'  # pyright: ignore[reportDeprecated]
    with pytest.warns(PydanticAIDeprecationWarning, match='Pass `dialogs` to `run_subcommand` by keyword'):
        assert await run_subcommand(service, ['status'], None) == 'Signed in to Example.'  # pyright: ignore[reportDeprecated]
    with pytest.raises(TypeError, match="multiple values for argument 'dialogs'"):
        await sign_in_now(service, None, dialogs=ScriptedDialogs([]))  # pyright: ignore[reportCallIssue]
    assert await run_subcommand(lambda: service, ['logout']) == (
        'Signed out of Example. Run /example login to sign in again.'
    )
    resolved: list[Service] = []

    def when_settings_allow() -> Service:
        resolved.append(service)
        return service

    commands = Commands()
    commands.register_many([sign_in_command('example', when_settings_allow)])
    assert resolved == []  # Building the command does not need the method yet.
    assert await commands.execute_async('/example') == 'Not signed in to Example. Run /example login to sign in.'


async def test_the_deprecated_runners_still_show_the_waiting_screen() -> None:
    """Pins the deprecated `RUNNERS` path for the waiting screen in-process; no provider exchange, so no cassette."""
    service = Service()
    with pytest.warns(
        PydanticAIDeprecationWarning, match='Module-level `RUNNERS` is deprecated; pass a `Dialogs` through `dialogs=`'
    ):
        assert sign_in.RUNNERS is not None
    sign_in.RUNNERS = runners(UNTIL_CLOSED)
    try:
        with pytest.warns(
            PydanticAIDeprecationWarning,
            match='Module-level `RUNNERS` is deprecated; pass a `Dialogs` through `dialogs=`',
        ):
            assert await wait_for_sign_in(service)
    finally:
        del sign_in.RUNNERS
    with pytest.raises(AttributeError, match="has no attribute 'MISSING'"):
        sign_in.MISSING
    with use_runners(runners(CLOSE)):
        service.hang = True
        assert not await wait_for_sign_in(service)
