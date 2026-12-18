"""Keep MCP OAuth tokens in the OS keyring, so restarting Pax does not mean signing in again.

FastMCP stores tokens through an `AsyncKeyValue`. This one keeps every entry for a server in one
credential (`mcp-NAME`) using Pax's credential store: the keyring, chunked for Windows' size limit,
or a private file when no keyring exists. FastMCP keys entries by server URL, so a new URL signs in again.
"""

import time
from collections.abc import Awaitable, Callable, Mapping, Sequence
from contextlib import AbstractContextManager, nullcontext, suppress
from dataclasses import dataclass
from typing import TYPE_CHECKING, SupportsFloat, TypeVar

from anyio import to_thread
from keyring.errors import KeyringError
from pydantic import BaseModel, JsonValue, TypeAdapter, ValidationError

from pydantic_ai.exceptions import UserError
from pydantic_ai_pax.config.credential_store import (
    credential_lock,
    delete_credentials,
    load_credentials,
    save_credentials,
)
from pydantic_ai_pax.mcp.settings import OAUTH_TIMEOUT
from pydantic_ai_pax.plugins.sign_in import is_signed_in, not_signed_in

if TYPE_CHECKING:
    from fastmcp import Client
    from fastmcp.client.transports import SSETransport, StreamableHttpTransport

    from pydantic_ai_pax.mcp.client import SignIn

_CapT = TypeVar('_CapT')

_TOKENS = 'mcp-oauth-token'
"""The collection FastMCP keeps access and refresh tokens in."""


class _Entry(BaseModel):
    value: dict[str, JsonValue]
    expires_at: float | None = None

    def live(self, now: float) -> bool:
        return self.expires_at is None or self.expires_at > now


_BUNDLE: TypeAdapter[dict[str, _Entry]] = TypeAdapter(dict[str, _Entry])
Bundle = dict[str, _Entry]


def account(name: str) -> str:
    """The credential account holding one server's tokens."""
    return f'mcp-{name}'


def _lock(name: str) -> AbstractContextManager[None]:
    """Serialize one server's credential updates across stores and Pax processes; each rewrites the whole bundle."""
    return credential_lock(
        account=account(name), busy=f'Another Pax process is updating the {name} MCP sign-in. Try again.'
    )


def _slot(collection: str | None, key: str) -> str:
    return f'{collection or "default"}/{key}'


def _load(name: str) -> Bundle:
    try:
        raw = load_credentials(account=account(name))
        return _BUNDLE.validate_json(raw) if raw else {}
    except (UserError, ValidationError, UnicodeDecodeError):
        return {}  # An unreadable bundle means signing in again, not a failed connection.


def _save(name: str, bundle: Bundle) -> None:
    now = time.time()
    live = {slot: entry for slot, entry in bundle.items() if entry.live(now)}
    if live:
        save_credentials(value=_BUNDLE.dump_json(live).decode(), account=account(name))
    else:
        delete_credentials(account=account(name))


class TokenStore:
    """FastMCP's `AsyncKeyValue` protocol over one server's credential. Keyring calls run in a thread."""

    def __init__(self, name: str) -> None:
        """Entries are stored under the `mcp-NAME` credential account."""
        self.name = name

    def signed_in(self, url: str | None = None) -> bool | None:
        """Whether tokens are stored, for `url` when given (they may still need a refresh).

        `None` when the keyring cannot be read. FastMCP keys tokens by the server URL without a trailing `/`.
        """
        try:
            bundle = _load(self.name)
        except KeyringError:
            return None
        now = time.time()
        prefix = f'{_TOKENS}/' if url is None else _slot(_TOKENS, f'{url.rstrip("/")}/tokens')
        return any(slot.startswith(prefix) and entry.live(now) for slot, entry in bundle.items())

    def forget(self, old: str | None = None) -> None:
        """Sign out: drop the tokens and the registered client, and those an older build kept under the name `old`."""
        with _lock(self.name), nullcontext() if old is None else _lock(old):
            delete_credentials(account=account(self.name))
            if old is not None:
                delete_credentials(account=account(old))

    def adopt(self, old: str) -> None:
        """Move the entries an older build kept under the store name `old` here; this store's own entries win."""
        if load_credentials(account=account(old)) is None:
            return  # Already moved, the usual case: no locks taken.
        with _lock(self.name), _lock(old):
            _save(self.name, {**_load(old), **_load(self.name)})
            delete_credentials(account=account(old))

    async def _update(self, change: Callable[[Bundle], int]) -> int:
        return await to_thread.run_sync(self._update_now, change)

    def _update_now(self, change: Callable[[Bundle], int]) -> int:
        with _lock(self.name):
            bundle = _load(self.name)
            count = change(bundle)
            _save(self.name, bundle)
            return count

    async def ttl_many(
        self, keys: Sequence[str], *, collection: str | None = None
    ) -> list[tuple[dict[str, JsonValue] | None, float | None]]:
        """Values and seconds left, `(None, None)` for missing or expired keys."""
        bundle = await to_thread.run_sync(_load, self.name)
        now = time.time()
        results: list[tuple[dict[str, JsonValue] | None, float | None]] = []
        for key in keys:
            entry = bundle.get(_slot(collection, key))
            if entry is None or not entry.live(now):
                results.append((None, None))
            else:
                results.append((entry.value, None if entry.expires_at is None else entry.expires_at - now))
        return results

    async def ttl(self, key: str, *, collection: str | None = None) -> tuple[dict[str, JsonValue] | None, float | None]:
        """One value and its seconds left."""
        [result] = await self.ttl_many([key], collection=collection)
        return result

    async def get_many(
        self, keys: Sequence[str], *, collection: str | None = None
    ) -> list[dict[str, JsonValue] | None]:
        """Values, `None` for missing or expired keys."""
        return [value for value, _ in await self.ttl_many(keys, collection=collection)]

    async def get(self, key: str, *, collection: str | None = None) -> dict[str, JsonValue] | None:
        """One value."""
        return (await self.ttl(key, collection=collection))[0]

    async def put_many(
        self,
        keys: Sequence[str],
        values: Sequence[Mapping[str, object]],
        *,
        collection: str | None = None,
        ttl: SupportsFloat | None = None,
    ) -> None:
        """Store values, expiring after `ttl` seconds when given."""
        expires_at = None if ttl is None else time.time() + float(ttl)
        entries = {
            _slot(collection, key): _Entry.model_validate({'value': value, 'expires_at': expires_at})
            for key, value in zip(keys, values, strict=True)
        }
        await self._update(lambda bundle: bundle.update(entries) or len(entries))

    async def put(
        self, key: str, value: Mapping[str, object], *, collection: str | None = None, ttl: SupportsFloat | None = None
    ) -> None:
        """Store one value."""
        await self.put_many([key], [value], collection=collection, ttl=ttl)

    async def delete_many(self, keys: Sequence[str], *, collection: str | None = None) -> int:
        """Remove keys; returns how many existed."""
        slots = [_slot(collection, key) for key in keys]
        return await self._update(lambda bundle: sum(bundle.pop(slot, None) is not None for slot in slots))

    async def delete(self, key: str, *, collection: str | None = None) -> bool:
        """Remove one key."""
        return await self.delete_many([key], collection=collection) == 1


@dataclass(frozen=True, kw_only=True)
class OAuthSignIn:
    """An MCP server's browser OAuth sign-in: a `SignInMethod` whose run connections never open a browser.

    Tokens persist in the `mcp-NAME` credential (see `TokenStore`). `client()` builds a run's connection: it uses and
    refreshes those tokens, and fails with `SignInRequiredError` when the server wants a new sign-in. Only `sign_in`, which
    `pydantic_ai_pax.plugins.sign_in.sign_in_now` runs from a menu or command, opens the browser.
    """

    name: str
    """The token store name; the credential is `mcp-NAME`. `/mcp` server names cannot contain `_`, so plugins use it."""
    service: str
    """The service's name in messages."""
    setup: str
    """The command that signs in, such as `/plugins configure notion`."""
    url: str
    """The MCP endpoint."""
    headers: Mapping[str, str] | None = None
    """Extra request headers."""
    sse: bool = False
    """Connect over SSE rather than Streamable HTTP."""
    init_timeout: float | None = None
    """Seconds a run allows for the handshake; `None` keeps FastMCP's default."""
    callback_host: str = '127.0.0.1'
    """The loopback host the browser returns to; some servers register only `localhost`."""
    renamed_from: str | None = None
    """The token store name an older build used; `signed_in` moves its tokens to `name`."""

    def signed_in(self) -> bool | None:
        """Whether tokens are stored for this URL; `None` when the keyring cannot be read.

        Tokens belong to the URL they were issued for, so a plugin whose URL follows its settings (read-only tools,
        a region) is signed out after the URL changes, and its menu offers to sign in again.
        """
        store = TokenStore(self.name)
        if self.renamed_from is not None:
            with suppress(KeyringError, UserError):  # The next check tries again.
                store.adopt(self.renamed_from)
        return store.signed_in(url=self.url)

    def for_run(
        self,
        build: Callable[['Client[StreamableHttpTransport | SSETransport]'], _CapT | None],
    ) -> Callable[[object], Awaitable[_CapT | None]]:
        """Per-run capability function: returns `None` while signed out, else `build(self.client())`.

        Checks stored tokens off the event loop on every run, so signing in or out from a menu or command
        reaches the next prompt without reloading the plugin. Each run gets a fresh client so a sign-out
        drops in-memory tokens.
        """

        async def _for_run(_ctx: object) -> _CapT | None:
            if not await is_signed_in(self):
                return None
            return build(self.client())

        return _for_run

    def sign_out(self) -> None:
        """Forget the tokens and the registered client, under the older name too."""
        TokenStore(self.name).forget(self.renamed_from)

    def transport(self) -> 'StreamableHttpTransport | SSETransport':
        """A run's transport. Each call holds its own tokens, so a sign-out reaches the next run."""
        from pydantic_ai_pax.mcp.client import StoredOnly

        return self._transport(StoredOnly(self.name, callback_host=self.callback_host, refusal=not_signed_in(self)))

    def client(self) -> 'Client[StreamableHttpTransport | SSETransport]':
        """A run's connection; see `transport`."""
        from pydantic_ai_pax.mcp.client import Client

        return Client(self.transport(), init_timeout=self.init_timeout)

    async def sign_in(self, *, show: Callable[[str], object]) -> None:
        """Connect once, so FastMCP opens the browser and stores the tokens."""
        from pydantic_ai_pax.mcp.client import Client, Shown

        auth = Shown(self.name, callback_host=self.callback_host, show=show)
        async with Client(self._transport(auth), init_timeout=OAUTH_TIMEOUT):
            pass

    def _transport(self, auth: 'SignIn') -> 'StreamableHttpTransport | SSETransport':
        from pydantic_ai_pax.mcp.client import SSETransport, StreamableHttpTransport, http_client

        headers = dict(self.headers) if self.headers else None
        if self.sse:
            return SSETransport(self.url, headers=headers, auth=auth, httpx_client_factory=http_client)
        return StreamableHttpTransport(self.url, headers=headers, auth=auth, httpx_client_factory=http_client)
