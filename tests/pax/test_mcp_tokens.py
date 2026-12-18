"""OAuth tokens for MCP servers survive a restart through the keyring, and `/mcp auth` manages them."""

import importlib.metadata
import json
import sqlite3
import threading
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from pathlib import Path

import anyio
import keyring
import pytest
from fastmcp.client.auth import OAuth
from fastmcp.client.auth.oauth import TokenStorageAdapter
from fastmcp.client.oauth_callback import create_oauth_callback_server
from keyring.errors import KeyringLocked
from mcp.shared.auth import OAuthClientInformationFull, OAuthToken
from pydantic import AnyUrl, HttpUrl
from termflow.tui.menu import MenuResult

from pydantic_ai import RunContext
from pydantic_ai.capabilities import AbstractCapability
from pydantic_ai.mcp import MCPToolset
from pydantic_ai.models.test import TestModel
from pydantic_ai.usage import RunUsage
from pydantic_ai_pax.config.credential_store import credential_lock, load_credentials
from pydantic_ai_pax.mcp import (
    HTTPServer,
    MCPCommand,
    MCPServers,
    MCPStore,
    OAuthSignIn,
    SSEServer,
    StdioServer,
    TokenStore,
)
from pydantic_ai_pax.mcp.runtime import (
    _sign_in_required as sign_in_required,  # pyright: ignore[reportPrivateUsage]
    sign_in as sign_in_for,
)
from pydantic_ai_pax.plugins.sign_in import SignInRequiredError
from tests._timeouts import READINESS_WAIT_TIMEOUT
from tests.pax.conftest import stored_accounts
from tests.pax.menu_script import UNTIL_CLOSED, Script, pick, typed

CLOSE = MenuResult(cancelled=True)

URL = 'https://mcp.example.com/mcp'
Vault = dict[tuple[str, str], str]


def token() -> OAuthToken:
    return OAuthToken(access_token='access', token_type='Bearer', refresh_token='refresh', expires_in=3600)


def test_browser_sign_in_callback_server_loads() -> None:
    """FastMCP 3's callback server imports `websockets`, which `fastmcp-slim[client]` does not declare.

    `load()` raises if the import fails. FastMCP 4 turns the server's websockets off (`ws="none"`).
    """
    requires = importlib.metadata.metadata('pydantic-ai-pax').get_all('Requires-Dist') or []
    websockets = [req for req in requires if req.startswith('websockets')]
    assert websockets, 'websockets must be a pydantic-ai-pax dependency'
    assert all('extra ==' not in req for req in websockets)

    server = create_oauth_callback_server(port=0, server_url=URL)
    server.config.load()


async def test_tokens_survive_a_restart_in_the_keyring(vault: Vault) -> None:
    first = TokenStorageAdapter(TokenStore('logfire'), server_url=URL)
    await first.set_tokens(token())
    client = OAuthClientInformationFull(client_id='cid', redirect_uris=[AnyUrl('http://127.0.0.1/cb')])
    await first.set_client_info(client)
    assert stored_accounts() == {'mcp-logfire'}
    assert 'refresh' in (load_credentials(account='mcp-logfire') or '')

    restarted = TokenStorageAdapter(TokenStore('logfire'), server_url=URL)
    assert await restarted.get_tokens() == token()
    assert (await restarted.get_token_expiry() or 0) > 0
    stored = await restarted.get_client_info()
    assert stored is not None and stored.client_id == 'cid'
    assert TokenStore('logfire').signed_in() and not TokenStore('other').signed_in()
    moved = TokenStorageAdapter(TokenStore('logfire'), server_url='https://moved.example.com')
    assert await moved.get_tokens() is None, 'tokens are tied to the URL they were issued for'

    await restarted.clear()
    assert stored_accounts() == set() and not TokenStore('logfire').signed_in()


async def test_key_value_protocol_edges(vault: Vault) -> None:
    store = TokenStore('x')
    await store.put('a', {'v': 1}, ttl=60)
    await store.put('gone', {'v': 2}, collection='c', ttl=-1)
    value, left = await store.ttl('a')
    assert value == {'v': 1} and left is not None and 0 < left <= 60
    assert await store.get('gone', collection='c') is None, 'expired entries are hidden'
    await store.put_many(['b', 'c'], [{'v': 3}, {'v': 4}])
    assert await store.get_many(['b', 'c', 'nope']) == [{'v': 3}, {'v': 4}, None]
    assert await store.ttl('b') == ({'v': 3}, None)
    assert await store.delete('b') and not await store.delete('b')
    assert await store.delete_many(['a', 'c']) == 2
    assert stored_accounts() == set(), 'the credential goes once nothing is stored'


async def test_unreadable_bundle_means_signing_in_again(vault: Vault) -> None:
    vault['pydantic-clai2', 'mcp-x'] = 'not json'
    assert await TokenStore('x').get('a') is None
    vault['pydantic-clai2', 'mcp-x'] = 'clai-chunks-v1:broken'
    assert not TokenStore('x').signed_in()


@pytest.mark.parametrize('change', ['put', 'forget'])
def test_writes_wait_for_another_process(vault: Vault, monkeypatch: pytest.MonkeyPatch, change: str) -> None:
    """A write or sign-out waits on another Pax process's lock rather than clobbering its update.

    Not a VCR test: the lock and the credential are local state; no provider request is made.
    """
    store = TokenStore('x')

    def put(key: str) -> None:
        anyio.run(partial(store.put, key, {'v': 1}))

    write = partial(put, 'b') if change == 'put' else store.forget
    original = sqlite3.connect
    locking = threading.Event()

    def connect(path: Path, *, timeout: float) -> sqlite3.Connection:
        locking.set()
        return original(path, timeout=timeout)

    # SQLite connections are independent lock participants, just as in separate processes.
    with ThreadPoolExecutor(max_workers=1) as pool:
        pool.submit(put, 'a').result(timeout=READINESS_WAIT_TIMEOUT)
        with credential_lock(account='mcp-x', busy='busy'):
            monkeypatch.setattr(sqlite3, 'connect', connect)
            writing = pool.submit(write)
            writing.add_done_callback(lambda _: locking.set())  # Not waiting fails at once, not at the timeout.
            assert locking.wait(timeout=READINESS_WAIT_TIMEOUT)
            assert not writing.done()
        writing.result(timeout=READINESS_WAIT_TIMEOUT)
    assert stored_accounts() == ({'mcp-x'} if change == 'put' else set())


def test_oauth_uses_the_keyring_store() -> None:
    assert sign_in_for('x', HTTPServer(type='http', url=HttpUrl(URL))) is None
    method = sign_in_for('x', SSEServer(type='sse', url=HttpUrl(URL), auth='oauth'))
    assert method is not None and isinstance(method.transport().auth, OAuth)


def make(tmp_path: Path, script: Script | None = None) -> tuple[MCPCommand, MCPStore]:
    store = MCPStore(tmp_path / 'config', workspace=tmp_path)
    command = MCPCommand(servers=MCPServers(store))
    if script is not None:
        command.runners = script.runners
    return command, store


async def test_auth_command(tmp_path: Path, vault: Vault, monkeypatch: pytest.MonkeyPatch) -> None:
    command, store = make(tmp_path)
    dead = 'http://127.0.0.1:9/mcp'
    store.put('local', StdioServer(type='stdio', command='python'))
    store.put('plain', HTTPServer(type='http', url=HttpUrl(URL)))
    store.put('dead', HTTPServer(type='http', url=HttpUrl(dead), auth='oauth', timeout=5))
    for name in ('local', 'plain'):
        with pytest.raises(ValueError, match=f'{name} does not use OAuth'):
            await command(['auth', name])
    with pytest.raises(ValueError, match='Usage: /mcp auth NAME'):
        await command(['auth', 'dead', 'now'])
    assert 'oauth' not in await command(['status', 'plain'])
    assert 'oauth    not signed in' in await command(['status', 'dead'])

    await TokenStorageAdapter(TokenStore('dead'), server_url=dead).set_tokens(token())
    assert 'oauth    signed in (/mcp auth dead [logout])' in await command(['status', 'dead'])
    assert (await command(['auth', 'dead', 'logout'])).startswith('Signed out of dead.')
    assert stored_accounts() == set()

    await TokenStore('dead').put('k', {'v': 1})
    before_sign_in: list[set[str]] = []

    async def sign_in(method: OAuthSignIn, *, show: Callable[[str], object]) -> None:
        assert method.setup == '/mcp auth dead'
        before_sign_in.append(stored_accounts())
        await TokenStorageAdapter(TokenStore('dead'), server_url=dead).set_tokens(token())

    monkeypatch.setattr(OAuthSignIn, 'sign_in', sign_in)
    command.runners = Script(lists=[], choices=[UNTIL_CLOSED], texts=[]).runners
    signed_in, started = (await command(['auth', 'dead'])).splitlines()
    assert signed_in == 'Signed in to dead.'
    assert started.startswith('Could not start dead: '), 'signing in reconnects'
    assert before_sign_in == [set()], 'old tokens are dropped before signing in again'
    assert tuple(command.complete(['auth', 'dead', ''])) == ('logout',)

    command.runners = Script(lists=[], choices=[CLOSE], texts=[]).runners
    monkeypatch.setattr(OAuthSignIn, 'sign_in', hang)
    with anyio.fail_after(5):
        assert await command(['auth', 'dead']) == 'dead sign-in cancelled. Run /mcp auth dead to try again.'

    await TokenStore('dead').put('k', {'v': 1})
    await command(['remove', 'dead'])
    assert stored_accounts() == set(), 'removing a server signs it out'


async def hang(method: OAuthSignIn, *, show: Callable[[str], object]) -> None:
    await anyio.sleep_forever()


async def test_a_signed_out_server_is_an_error_and_a_run_never_signs_in(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(OAuthSignIn, 'sign_in', hang)
    command, store = make(tmp_path)
    store.put(
        'docs', SSEServer(type='sse', url=HttpUrl(URL), auth='oauth', headers={'X-Team': 'a'}, defer_loading=False)
    )
    servers = command.servers
    with anyio.fail_after(5):
        assert await servers.toolset(RunContext[None](deps=None, model=TestModel(), usage=RunUsage())) is None
    entry = servers.get('docs')
    assert servers.state(entry) == 'error'
    assert servers.problem(entry) == 'Not signed in to docs. Run /mcp auth docs to sign in.'
    assert await command(['start', 'docs']) == (
        'Could not start docs: Not signed in to docs. Run /mcp auth docs to sign in. See /mcp logs docs.'
    )
    method = sign_in_for('docs', entry.server)
    assert method is not None and method.sse and method.headers == {'X-Team': 'a'}
    assert sign_in_for('local', StdioServer(type='stdio', command='python')) is None


async def test_listing_tools_never_signs_in(tmp_path: Path, vault: Vault, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(OAuthSignIn, 'sign_in', hang)
    command, store = make(tmp_path)
    dead = 'http://127.0.0.1:9/mcp'
    store.put('docs', HTTPServer(type='http', url=HttpUrl(dead), auth='oauth', timeout=5))
    hint = r'^Not signed in to docs\. Run /mcp auth docs to sign in\.$'
    with anyio.fail_after(5), pytest.raises(ValueError, match=hint):
        await command(['tools', 'docs'])

    await TokenStorageAdapter(TokenStore('docs'), server_url=dead).set_tokens(token())

    async def rejected(toolset: MCPToolset[None]) -> MCPToolset[None]:
        try:
            raise SignInRequiredError('Not signed in to docs. Run /mcp auth docs to sign in.')
        except SignInRequiredError as exc:
            raise RuntimeError('Client failed to connect') from exc

    monkeypatch.setattr(MCPToolset, '__aenter__', rejected)
    with pytest.raises(ValueError, match=hint):
        await command(['tools', 'docs'])

    async def refused(toolset: MCPToolset[None]) -> MCPToolset[None]:
        raise RuntimeError('refused')

    monkeypatch.setattr(MCPToolset, '__aenter__', refused)
    with pytest.raises(RuntimeError, match='refused'):
        await command(['tools', 'docs'])


def test_a_rejected_sign_in_reads_as_signing_in_again() -> None:
    required = SignInRequiredError('Not signed in to docs. Run /mcp auth docs to sign in.')
    try:
        try:
            raise required
        except SignInRequiredError as exc:
            raise RuntimeError('Client failed to connect') from exc
    except RuntimeError as wrapped:
        assert sign_in_required(wrapped) is required
    assert sign_in_required(RuntimeError('refused')) is None


async def test_rename_signs_out_the_old_name(tmp_path: Path, vault: Vault) -> None:
    command, store = make(tmp_path, Script(lists=[], choices=[pick('name'), pick('save')], texts=[typed('renamed')]))
    store.put('docs', HTTPServer(type='http', url=HttpUrl(URL), auth='oauth'))
    await TokenStore('docs').put('k', {'v': 1})
    assert (await command(['edit', 'docs'])).startswith('Updated renamed.')
    assert stored_accounts() == set() and json.loads(store.path.read_text())['servers']['renamed']['auth'] == 'oauth'


async def test_locked_keyring_does_not_break_status(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    def locked(service: str, account: str) -> str | None:
        raise KeyringLocked('locked')

    monkeypatch.setattr(keyring, 'get_password', locked)
    command, store = make(tmp_path)
    store.put('docs', HTTPServer(type='http', url=HttpUrl(URL), auth='oauth'))
    assert TokenStore('docs').signed_in() is None
    assert 'oauth    unknown; the keyring could not be read' in await command(['status', 'docs'])


class _DummyCapability(AbstractCapability[None]):
    def __init__(self, client: object) -> None:
        self.client = client


async def test_oauth_sign_in_for_run(vault: Vault, monkeypatch: pytest.MonkeyPatch) -> None:
    sign_in = OAuthSignIn(name='plugin_demo', service='Demo', setup='/demo login', url=URL)
    ctx = RunContext[None](deps=None, model=TestModel(), usage=RunUsage())
    per_run = sign_in.for_run(_DummyCapability)

    assert await per_run(ctx) is None

    await TokenStorageAdapter(TokenStore('plugin_demo'), server_url=URL).set_tokens(token())
    built = await per_run(ctx)
    assert isinstance(built, _DummyCapability)

    # Unreadable keyring (`signed_in() -> None`) yields `None`.
    def unreadable(_self: OAuthSignIn) -> None:
        return None

    monkeypatch.setattr(OAuthSignIn, 'signed_in', unreadable)
    assert await per_run(ctx) is None


async def test_tokens_an_older_build_kept_move_to_the_plugin_name(vault: Vault) -> None:
    """Sign-ins stored under an older plugin token name move to `mcp-plugin_NAME` once, so nobody signs in again.

    Not a VCR test: token storage is local keyring state with no provider request.
    """
    old = TokenStorageAdapter(TokenStore('x_plugin'), server_url=URL)
    current = TokenStorageAdapter(TokenStore('plugin_x'), server_url=URL)
    sign_in = OAuthSignIn(name='plugin_x', renamed_from='x_plugin', service='X', setup='/x login', url=URL)
    await old.set_tokens(token())
    assert sign_in.signed_in()
    assert stored_accounts() == {'mcp-plugin_x'}

    newer = token().model_copy(update={'access_token': 'newer'})
    await current.set_tokens(newer)
    await old.set_tokens(token())
    await TokenStorageAdapter(TokenStore('x_plugin'), server_url='https://stale.example.com').set_tokens(token())
    assert sign_in.signed_in()
    assert stored_accounts() == {'mcp-plugin_x'}
    assert await current.get_tokens() == newer, 'the current name wins for the same server'
    assert TokenStore('plugin_x').signed_in(url='https://stale.example.com'), 'other servers join the current ones'

    await old.set_tokens(token())
    assert stored_accounts() == {'mcp-plugin_x', 'mcp-x_plugin'}
    sign_in.sign_out()
    assert stored_accounts() == set(), 'signing out clears both names'


def test_a_keyring_that_fails_the_move_reads_as_signed_out(vault: Vault, monkeypatch: pytest.MonkeyPatch) -> None:
    """Not a VCR test: token storage is local keyring state with no provider request."""

    def locked(_self: TokenStore, _old: str) -> None:
        raise KeyringLocked('locked')

    monkeypatch.setattr(TokenStore, 'adopt', locked)
    sign_in = OAuthSignIn(name='plugin_x', renamed_from='x_plugin', service='X', setup='/x login', url=URL)
    assert sign_in.signed_in() is False, 'the move is tried again on the next check'


def test_plugin_sign_ins_keep_tokens_under_the_plugin_name() -> None:
    """Not a VCR test: it checks built-in sign-in names and makes no provider request."""
    from pydantic_ai_pax.builtin_plugins import day_ai, grain, linear, notion, ordinal, posthog, pylon

    sign_ins = {
        'day_ai': day_ai.SIGN_IN,
        'grain': grain.SIGN_IN,
        'linear': linear.sign_in(read_only=True),
        'notion': notion.SIGN_IN,
        'ordinal': ordinal.SIGN_IN,
        'posthog': posthog.browser(posthog.PostHogSettings()),
        'pylon': pylon.SIGN_IN,
    }
    assert {plugin: method.name for plugin, method in sign_ins.items()} == {
        plugin: f'plugin_{plugin}' for plugin in sign_ins
    }
    assert {plugin: method.renamed_from for plugin, method in sign_ins.items() if method.renamed_from} == {
        'day_ai': 'day_ai',
        'linear': 'linear_plugin',
        'posthog': 'posthog_plugin',
    }
