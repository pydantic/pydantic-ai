"""Browser sign-in to Logfire with the OAuth device flow (RFC 8628), as Code Puppy's Logfire plugin does.

Pax shows a link and a code and opens the link. That Logfire page signs the user in, or signs a new
user up, and approves the code. No local callback server is involved, so it also works over SSH: open
the link on any device. The client registers itself (RFC 7591) and uses PKCE; the authorization server
is discovered from the MCP URL (RFC 9728), so self-hosted Logfire works too.

Tokens are kept per MCP URL in Pax's credential store (the OS keyring, or a private file) and refreshed
when they expire. A run never starts a sign-in: `DeviceAuth` raises `SignInRequiredError` instead, and
`LogfireSignIn` signs in when the user asks, from `/logfire login` or the settings menu.
"""

import base64
import hashlib
import secrets
import time
import webbrowser
from collections.abc import AsyncGenerator, Awaitable, Callable, Generator
from contextlib import AbstractContextManager
from dataclasses import dataclass, field
from typing import Annotated, Literal, TypeVar
from urllib.parse import urlsplit

import anyio
import httpx
import httpx2
from anyio import from_thread, to_thread
from keyring.errors import KeyringError
from pydantic import (
    AfterValidator,
    BaseModel,
    ConfigDict,
    Field,
    JsonValue,
    TypeAdapter,
    ValidationError,
    field_validator,
)

from pydantic_ai.exceptions import UserError
from pydantic_ai_pax.config.credential_store import (
    credential_lock,
    delete_credentials,
    load_credentials,
    save_credentials,
)
from pydantic_ai_pax.plugins.sign_in import SignInRequiredError
from pydantic_ai_pax.ui.browser import open_browser
from pydantic_ai_pax.ui.rendering.tool_output import terminal_text

ACCOUNT = 'logfire-oauth'
"""The credential account holding Logfire sign-ins, one per MCP URL."""
READ_SCOPE = 'project:read'
"""The scope Logfire's MCP server requires; read-and-write sign-ins also ask for every scope it lists."""
SERVICE = 'Logfire'
SETUP = '/logfire login'
"""The command that signs in."""
DEVICE_GRANT = 'urn:ietf:params:oauth:grant-type:device_code'
_REFRESH_MARGIN = 60.0

Announce = Callable[[str], None]
Sleep = Callable[[float], Awaitable[None]]
_RequestT = TypeVar('_RequestT', httpx.Request, httpx2.Request)


class SignInError(Exception):
    """Browser sign-in did not complete; the message says why and how to retry."""

    def __init__(self, message: str) -> None:
        # Messages can quote the server's own error text, so terminal controls in it are made inert.
        super().__init__(terminal_text(message))


class Tokens(BaseModel):
    """One completed sign-in and what refreshing it needs."""

    model_config = ConfigDict(extra='forbid', frozen=True)
    client_id: str
    token_endpoint: str
    access_token: str = Field(repr=False)
    refresh_token: str | None = Field(default=None, repr=False)
    expires_at: float
    writable: bool = False
    """Whether the sign-in asked for write access; asking again would get the same grant, so it serves write tools."""

    def serves(self, *, read_only: bool) -> bool:
        """Whether its scopes cover the tools in use."""
        return read_only or self.writable

    def fresh(self) -> bool:
        """Whether the access token has more than a minute left."""
        return self.expires_at - _REFRESH_MARGIN > time.time()


_STORE: TypeAdapter[dict[str, Tokens]] = TypeAdapter(dict[str, Tokens])
_ENTRIES: TypeAdapter[dict[str, JsonValue]] = TypeAdapter(dict[str, JsonValue])
_UNSAVED: dict[str, Tokens] = {}
"""Sign-ins the keyring or file refused, kept in memory so they last this session; written under `_lock()`."""
_logouts: int = 0
"""Bumped by `forget()`, so a sign-in that started earlier knows not to save."""
_MIN_INTERVAL = 1.0
_REFRESH_LIMIT = 10.0
"""Seconds a refresh may hold `_lock()`, well inside the 20 s other holders wait for it."""


def _lock() -> AbstractContextManager[None]:
    """Serialize updates to the sign-ins across Pax processes, so a rotated refresh token is never lost."""
    return credential_lock(account=ACCOUNT, busy='Another Pax process is updating the Logfire sign-in. Try again.')


def _load_all() -> dict[str, Tokens]:
    try:
        raw = load_credentials(account=ACCOUNT)
        entries = _ENTRIES.validate_json(raw) if raw else {}
    except (UserError, ValidationError, UnicodeDecodeError, KeyringError, OSError):
        return {}  # An unreadable (or concurrently deleted) store means signing in again, not a failed connection.
    store: dict[str, Tokens] = {}
    for resource, entry in entries.items():
        try:
            store[resource] = Tokens.model_validate(entry)
        except ValidationError:
            continue  # One unreadable sign-in means signing in to that URL again, not losing the others.
    return store


def load(resource: str) -> Tokens | None:
    """The sign-in for one MCP URL, if any, even when it has expired; no lock, as saves replace the file whole."""
    return _UNSAVED.get(resource) or _load_all().get(resource)


def _save(resource: str, tokens: Tokens) -> str | None:
    """Store `tokens` under `_lock()`; the reason when the keyring or file refused them."""
    try:
        store = _load_all()
        store[resource] = tokens
        save_credentials(value=_STORE.dump_json(store).decode(), account=ACCOUNT)
    except (UserError, KeyringError, OSError) as exc:
        _UNSAVED[resource] = tokens
        return type(exc).__name__
    _UNSAVED.pop(resource, None)
    return None


def _save_sign_in(resource: str, tokens: Tokens, logouts: int) -> str | None:
    """`_save`, unless a logout came after `logouts`."""
    with _lock():
        if logouts != _logouts:
            raise SignInError('Signed out of Logfire while signing in, so this sign-in was discarded.')
        return _save(resource, tokens)


def forget() -> bool:
    """Sign out everywhere, including sign-ins in progress; `False` when there was nothing to forget."""
    global _logouts
    with _lock():
        _logouts += 1
        try:
            stored = bool(load_credentials(account=ACCOUNT))
        except (UserError, UnicodeDecodeError, KeyringError, OSError):
            stored = True  # Unreadable now is not gone: delete it so it cannot come back.
        unsaved = bool(_UNSAVED)
        _UNSAVED.clear()
        delete_credentials(account=ACCOUNT)
        return stored or unsaved


def _https(url: str) -> str:
    # Device codes and refresh tokens are sent to these URLs.
    if urlsplit(url).scheme != 'https':
        raise ValueError(f'Logfire OAuth URLs must use https, not {url}')
    return url


_Https = Annotated[str, AfterValidator(_https)]


class _Resource(BaseModel):
    resource: str
    authorization_servers: list[_Https] = Field(min_length=1)
    scopes_supported: list[str] = []


class _Server(BaseModel):
    issuer: str
    device_authorization_endpoint: _Https
    token_endpoint: _Https
    registration_endpoint: _Https | None = None


class _Registered(BaseModel):
    client_id: str = Field(min_length=1)


class _Device(BaseModel):
    device_code: str
    user_code: str
    verification_uri: _Https
    verification_uri_complete: _Https | None = None
    expires_in: float = 600
    interval: float = 5


class _Granted(BaseModel):
    access_token: str = Field(min_length=1)
    token_type: str
    refresh_token: str | None = None
    expires_in: float = 3600
    scope: str | None = None
    """Absent when the server granted exactly the scopes asked for (RFC 6749 section 5.1)."""

    @field_validator('token_type')
    @classmethod
    def _bearer(cls, token_type: str) -> str:
        # MCP sends tokens as `Authorization: Bearer`; another scheme would be sent wrongly.
        if token_type.lower() != 'bearer':
            raise ValueError(f'Pax needs a Bearer token, not {token_type!r}')
        return token_type

    def covers(self, scope: str) -> bool:
        return self.scope is None or set(scope.split()) <= set(self.scope.split())


class _Problem(BaseModel):
    error: str = 'server_error'
    error_description: str | None = None


def _problem(response: httpx.Response) -> _Problem:
    """Logfire nests OAuth errors under `detail`; standard servers do not."""
    try:
        body: object = response.json()
    except ValueError:
        return _Problem(error_description=f'HTTP {response.status_code}')
    if isinstance(body, dict) and isinstance(detail := body.get('detail'), dict):  # pyright: ignore[reportUnknownMemberType,reportUnknownVariableType]
        body = detail  # pyright: ignore[reportUnknownVariableType]
    try:
        return _Problem.model_validate(body)
    except ValidationError:
        return _Problem(error_description=f'HTTP {response.status_code}')


async def _discover(http: httpx.AsyncClient, resource: str) -> tuple[_Server, list[str]]:
    parts = urlsplit(resource)
    origin = f'{parts.scheme}://{parts.netloc}'
    path = '' if parts.path == '/' else parts.path
    response = await http.get(f'{origin}/.well-known/oauth-protected-resource{path}')
    if response.is_success:
        described = _Resource.model_validate_json(response.content)
        if described.resource != resource:
            # RFC 9728 section 3.3: metadata for another resource must not choose where the user signs in.
            raise SignInError(f'{resource} described itself as {described.resource}; not signing in.')
        issuer, scopes = described.authorization_servers[0], described.scopes_supported
    else:
        issuer, scopes = origin, []
    # RFC 8414 section 3.1: the well-known segment goes between the host and any issuer path.
    issuer_parts = urlsplit(issuer)
    well_known = '/.well-known/oauth-authorization-server' + issuer_parts.path.rstrip('/')
    response = await http.get(f'{issuer_parts.scheme}://{issuer_parts.netloc}{well_known}')
    response.raise_for_status()
    server = _Server.model_validate_json(response.content)
    if server.issuer.rstrip('/') != issuer.rstrip('/'):
        # RFC 8414 section 3.3: metadata served for one issuer must not be used for another.
        raise SignInError(f'{issuer} described itself as {server.issuer}; not signing in.')
    return server, scopes


async def _register(http: httpx.AsyncClient, server: _Server, scope: str) -> str:
    if server.registration_endpoint is None:
        raise SignInError('This Logfire server does not let Pax register for browser sign-in. Use an API key.')
    response = await http.post(
        server.registration_endpoint,
        json={
            'client_name': 'Pax',
            'client_uri': 'https://github.com/pydantic/pydantic-ai',
            'grant_types': [DEVICE_GRANT, 'refresh_token'],
            'token_endpoint_auth_method': 'none',
            'application_type': 'native',
            'scope': scope,
        },
    )
    if response.is_error:
        raise SignInError(f'Logfire refused to register Pax: {_problem(response).error_description}')
    return _Registered.model_validate_json(response.content).client_id


def _pkce() -> tuple[str, str]:
    verifier = secrets.token_urlsafe(64)
    challenge = base64.urlsafe_b64encode(hashlib.sha256(verifier.encode()).digest()).rstrip(b'=').decode()
    return verifier, challenge


def _open(url: str) -> bool:
    try:
        return open_browser(url)
    except webbrowser.Error:
        return False


async def sign_in(
    *, resource: str, read_only: bool, announce: Announce, http: httpx.AsyncClient, sleep: Sleep = anyio.sleep
) -> Tokens:
    """Run the device flow now and save the result; raises `SignInError` when it is denied or expires."""
    logouts = _logouts
    try:
        server, offered = await _discover(http, resource)
        writable = not read_only
        # Without a published list, only the scope the MCP server needs is known.
        scope = ' '.join(dict.fromkeys([READ_SCOPE, *offered])) if writable else READ_SCOPE
        previous = await to_thread.run_sync(load, resource)
        # A client registered for read-only sign-in may not be allowed the write scopes.
        reusable = previous is not None and previous.token_endpoint == server.token_endpoint and not writable
        client_id = previous.client_id if previous is not None and reusable else await _register(http, server, scope)
        verifier, challenge = _pkce()
        # RFC 8707: the token is issued for this MCP URL only, so no other server can reuse it.
        form = {'scope': scope, 'resource': resource, 'code_challenge': challenge, 'code_challenge_method': 'S256'}
        response = await http.post(server.device_authorization_endpoint, data={**form, 'client_id': client_id})
        if reusable and response.is_error and _problem(response).error == 'invalid_client':
            # The server forgot the client Pax registered earlier; register again once.
            client_id = await _register(http, server, scope)
            response = await http.post(server.device_authorization_endpoint, data={**form, 'client_id': client_id})
        if response.is_error:
            raise SignInError(f'Logfire refused browser sign-in: {_problem(response).error_description}')
        device = _Device.model_validate_json(response.content)
        link = device.verification_uri_complete or device.verification_uri
        announce(f'Sign in to Logfire (new users can sign up there): open {link}')
        announce(f'Enter code: {device.user_code}')
        announce('Approve only the code shown here. You can open the link on another device.')
        if not await to_thread.run_sync(_open, link):
            announce('No browser opened; open the link above yourself.')
        granted = await _poll(
            http, server=server, resource=resource, client_id=client_id, device=device, verifier=verifier, sleep=sleep
        )
        if not granted.covers(READ_SCOPE):
            raise SignInError(f'Logfire did not grant {READ_SCOPE}, which the MCP server needs.')
        if not granted.covers(scope):
            # Asking again would get the same grant, so say so once rather than on every request.
            announce('Logfire granted fewer scopes than asked; some write tools may be refused.')
    except (httpx.HTTPError, ValidationError) as exc:
        raise SignInError(f'Logfire sign-in failed: {type(exc).__name__}. Run /logfire login to retry.') from exc
    tokens = Tokens(
        client_id=client_id,
        token_endpoint=server.token_endpoint,
        access_token=granted.access_token,
        refresh_token=granted.refresh_token,
        expires_at=time.time() + granted.expires_in,
        writable=writable,
    )
    problem = await to_thread.run_sync(_save_sign_in, resource, tokens, logouts)
    # The approval is spent either way, so an unsaved sign-in still serves this session.
    announce(
        'Signed in to Logfire.'
        if problem is None
        else f'Signed in to Logfire for this session only: saving the sign-in failed ({problem}).'
    )
    return tokens


async def _poll(
    http: httpx.AsyncClient,
    *,
    server: _Server,
    resource: str,
    client_id: str,
    device: _Device,
    verifier: str,
    sleep: Sleep,
) -> _Granted:
    interval = max(device.interval, _MIN_INTERVAL)  # A zero or negative interval would poll without pause.
    deadline = time.monotonic() + device.expires_in
    while time.monotonic() < deadline:
        # A server-chosen interval cannot outlast the code.
        await sleep(max(min(interval, deadline - time.monotonic()), 0))
        # Logfire requires PKCE on the device flow too, so the verifier goes with the device code.
        try:
            response = await http.post(
                server.token_endpoint,
                data={
                    'grant_type': DEVICE_GRANT,
                    'device_code': device.device_code,
                    'client_id': client_id,
                    'code_verifier': verifier,
                    'resource': resource,
                },
            )
        except httpx.TransportError:
            interval += 5  # Back off as for `slow_down`, even when the server asked for no wait.
            continue  # A slow or dropped poll is retried; the approval on the Logfire page still stands.
        if response.is_success:
            return _Granted.model_validate_json(response.content)
        problem = _problem(response)
        if problem.error == 'slow_down':
            interval += 5
        elif problem.error != 'authorization_pending':
            reason = 'was denied' if problem.error == 'access_denied' else f'failed: {problem.error_description}'
            raise SignInError(f'Logfire sign-in {reason}. Run /logfire login to retry.')
    raise SignInError('The Logfire sign-in code expired before it was approved. Run /logfire login to retry.')


async def _refresh(http: httpx.AsyncClient, *, resource: str, tokens: Tokens) -> Tokens | None:
    if tokens.refresh_token is None:
        return None
    try:
        with anyio.fail_after(_REFRESH_LIMIT):
            response = await http.post(
                tokens.token_endpoint,
                data={
                    'grant_type': 'refresh_token',
                    'refresh_token': tokens.refresh_token,
                    'client_id': tokens.client_id,
                    'resource': resource,
                },
            )
        if response.is_error:
            return None
        granted = _Granted.model_validate_json(response.content)
    except (httpx.HTTPError, ValidationError, TimeoutError):
        return None
    if not granted.covers(READ_SCOPE):
        return None  # Unusable for MCP; signing in again beats replacing a working token with it.
    return tokens.model_copy(
        update={
            'access_token': granted.access_token,
            'refresh_token': granted.refresh_token or tokens.refresh_token,
            'expires_at': time.time() + granted.expires_in,
        }
    )


def _http() -> httpx.AsyncClient:
    """The device flow's own client, with the MCP SDK's timeouts and no redirects."""
    return httpx.AsyncClient(timeout=httpx.Timeout(30, read=300))


# The MCP connection's client is legacy `httpx` under FastMCP 3 and `httpx2` under FastMCP 4, and each
# rejects another family's `Auth` as an invalid `auth`. The flows below serve either, so be both; the
# unused `auth_flow` the two declare for their own `Request` is what Pyright objects to.
class DeviceAuth(httpx.Auth, httpx2.Auth):  # pyright: ignore[reportIncompatibleMethodOverride]
    """Bearer tokens from a stored sign-in, refreshed when they expire; `SignInRequiredError` when there is none."""

    def __init__(self, *, resource: str, read_only: bool, http: Callable[[], httpx.AsyncClient] = _http) -> None:
        """Tokens for `resource`, the MCP URL."""
        self._resource = resource
        self._read_only = read_only
        self._http = http
        self._lock = anyio.Lock()

    def sync_auth_flow(self, request: _RequestT) -> Generator[_RequestT, object, None]:
        """Unsupported: signing in waits on the network, and MCP clients are async."""
        raise RuntimeError('Logfire sign-in needs an async client.')

    async def async_auth_flow(self, request: _RequestT) -> AsyncGenerator[_RequestT, httpx.Response | httpx2.Response]:
        """Send the token; on a 401, refresh or sign in again and retry once."""
        tokens = await self._tokens(rejected=None)
        request.headers['Authorization'] = f'Bearer {tokens.access_token}'
        response = yield request
        if response.status_code == 401:
            tokens = await self._tokens(rejected=tokens)
            request.headers['Authorization'] = f'Bearer {tokens.access_token}'
            yield request

    async def _tokens(self, *, rejected: Tokens | None) -> Tokens:
        # One refresh at a time: an MCP connection sends several requests at once.
        async with self._lock:
            return await to_thread.run_sync(self._tokens_locked, rejected)

    def _tokens_locked(self, rejected: Tokens | None) -> Tokens:
        # The refresh runs on the event loop while this thread holds the lock: refresh tokens rotate.
        with _lock():
            tokens = load(self._resource)
            if tokens is None or not tokens.serves(read_only=self._read_only):
                raise SignInRequiredError(NOT_SIGNED_IN)
            if tokens != rejected and tokens.fresh():
                return tokens  # Another request, or another Pax process, may have refreshed it already.
            refreshed = from_thread.run(self._refresh, tokens)
            if refreshed is None:
                raise SignInRequiredError(NOT_SIGNED_IN)
            _save(self._resource, refreshed)  # Unsaved, it lasts this session.
            return refreshed

    async def _refresh(self, tokens: Tokens) -> Tokens | None:
        async with self._http() as http:
            return await _refresh(http, resource=self._resource, tokens=tokens)


NOT_SIGNED_IN = f'Not signed in to {SERVICE}. Run {SETUP} to sign in.'


@dataclass(frozen=True, kw_only=True)
class LogfireSignIn:
    """Logfire's device sign-in as a `pydantic_ai_pax.plugins.sign_in.SignInMethod`, for one MCP URL."""

    resource: str
    read_only: bool
    http: Callable[[], httpx.AsyncClient] = field(default=_http, repr=False)
    sleep: Sleep = field(default=anyio.sleep, repr=False)
    service: str = SERVICE
    setup: str = SETUP

    def signed_in(self) -> bool:
        """Whether runs can use a stored sign-in, refreshing it if needed."""
        return status(resource=self.resource, read_only=self.read_only) == 'signed in'

    def sign_out(self) -> None:
        """Forget every Logfire sign-in."""
        forget()

    async def sign_in(self, *, show: Callable[[str], object]) -> Tokens:
        """Run the device flow now, showing every line so far: the link, the code, and what happened."""
        lines: list[str] = []

        def announce(line: str) -> None:
            # Links and notices can carry text from a self-hosted server, so terminal controls are made inert.
            lines.append(terminal_text(line))
            show('\n'.join(lines))

        async with self.http() as http:
            return await sign_in(
                resource=self.resource, read_only=self.read_only, announce=announce, http=http, sleep=self.sleep
            )


Status = Literal['signed in', 'expired', 'signed out']


def status(*, resource: str, read_only: bool) -> Status:
    """Whether runs can use a stored sign-in; `expired` ones need `/logfire login` again."""
    tokens = load(resource)
    if tokens is None or not tokens.serves(read_only=read_only):
        return 'signed out'
    return 'signed in' if tokens.fresh() or tokens.refresh_token else 'expired'
