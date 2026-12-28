"""What every `/workspace` provider implements, and the GitHub credential it gives the sandbox's `git` and `gh`."""

import base64
import os
import posixpath
import uuid
from abc import ABC, abstractmethod
from collections.abc import AsyncGenerator, Awaitable, Callable, Mapping, Sequence
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from functools import partial
from importlib.util import find_spec
from typing import Generic, Protocol, TypeVar, runtime_checkable
from weakref import WeakKeyDictionary

import anyio
from anyio import to_thread

from pydantic_ai.exceptions import UserError
from pydantic_ai.workspaces import Workspace, WorkspaceRef
from pydantic_ai_pax.builtin_plugins.sandbox.seed import GITHUB_TOKEN_FILE, SandboxBackend
from pydantic_ai_pax.cli.install import install_hint
from pydantic_ai_pax.config.api_keys import load_keys

ClientT = TypeVar('ClientT')

GITHUB_HOSTS = ('github.com', 'api.github.com', 'uploads.github.com')
"""The hosts the proxy signs requests to. None of them echoes request headers back, which would show the token."""

SANDBOX_ENV: Mapping[str, str] = {'GIT_TERMINAL_PROMPT': '0'}
"""What every command in a sandbox gets: git fails instead of waiting for a password no one can type."""

SECRET_PREFIX = 'PAX_GITHUB_'
"""The start of the name of each GitHub secret Pax makes on a provider whose proxy holds the token."""
FORMER_SECRET_PREFIX = 'CLAI_GITHUB_'
"""`SECRET_PREFIX` of secrets made before the `pax` name, which `delete` cleans up too."""


@dataclass(frozen=True, kw_only=True)
class GitHubCredential:
    """The user's `gh` login, which the sandbox's `git` and `gh` act as while the sandbox lives."""

    login: str
    token: str = field(repr=False)

    @property
    def basic(self) -> str:
        """The `Authorization` value `git` sends over HTTPS."""
        return 'Basic ' + base64.b64encode(f'x-access-token:{self.token}'.encode()).decode()

    @property
    def bearer(self) -> str:
        """The `Authorization` value `gh` sends to the API."""
        return f'token {self.token}'

    def authorization(self, host: str) -> str:
        """The `Authorization` value for `host`, one of `GITHUB_HOSTS`: git's on `github.com`, gh's on the API hosts."""
        return self.basic if host == 'github.com' else self.bearer


def ref_provider(name: str) -> str:
    """What `WorkspaceRef.provider` holds for the sandboxes of the provider named `name`, such as `local-smol`.

    The name, with a hyphen for each space. Never `local`, which names this machine's own folder.
    """
    return name.replace(' ', '-')


class SandboxProvider(Protocol):
    """A sandbox service, here or in the cloud, that `/workspace` can make, reopen, and delete sandboxes on."""

    @property
    def name(self) -> str:
        """The name `/workspace` takes, such as `e2b` or `local smol`; its refs' `provider` is `ref_provider(name)`."""
        ...

    @property
    def title(self) -> str:
        """The name to show, such as `E2B`."""
        ...

    @property
    def working_dir(self) -> str:
        """Where the checkout goes in the sandbox."""
        ...

    @property
    def token_in_sandbox(self) -> bool:
        """Whether the GitHub token is written into the sandbox, as it is where no proxy can sign requests."""
        ...

    @property
    def desktop_at_create(self) -> bool:
        """Whether only `create` can give a sandbox a desktop; otherwise `reopen(ref, desktop=True)` adds one."""
        ...

    def missing(self, *, desktop: bool = False) -> str | None:
        """What to do before a sandbox can be made, such as a key to add; `None` when nothing is missing."""
        ...

    async def create(
        self, *, github: GitHubCredential | None, desktop: bool = False
    ) -> tuple[WorkspaceRef, SandboxBackend]:
        """A new, running sandbox whose commands get `SANDBOX_ENV`, and its reference.

        With `github`, a provider whose proxy can sign requests gives the proxy the token for this sandbox only,
        and the sandbox holds a stand-in the proxy replaces. Where it cannot (`token_in_sandbox`), `/workspace`
        writes the token in afterwards with `give_github_login`. Before raising, `create` deletes whatever it
        made, as no caller has its reference to delete it later. `desktop=True` gives the sandbox a screen
        for `ComputerUse`.
        """
        ...

    def reopen(self, ref: WorkspaceRef, *, desktop: bool = False) -> SandboxBackend:
        """The sandbox `ref` names, attached on first use; its commands get `SANDBOX_ENV`."""
        ...

    async def delete(self, ref: WorkspaceRef) -> None:
        """Delete the sandbox `ref` names, and the provider's copy of the token with it; one already gone is fine."""
        ...

    async def close(self, backend: SandboxBackend) -> None:
        """Close what `create` or `reopen` opened for `backend`, such as an API client; the sandbox keeps its files.

        It keeps running too, except one that would otherwise outlive this process, such as a `local smol` VM run through
        the `smolvm` CLI: that one may be stopped, and its next command starts it again.
        """
        ...


@runtime_checkable
class SupportsDesktopUrl(Protocol):
    """A provider whose own website shows a sandbox's desktop, which the status row's `watch live ↗` opens."""

    desktop_link_seconds: int | None
    """How long a link from `desktop_url` opens the desktop; `None` when it does not expire."""

    async def desktop_url(self, backend: SandboxBackend) -> str | None:
        """A new link to the desktop of the sandbox `backend` is attached to; `None` when there is none."""
        ...


def saved_key(name: str) -> str | None:
    """The key saved in `/keys` as `name`, else the environment variable `name`, without surrounding whitespace.

    A key with a space or control character inside is refused: the provider's SDK would send it in a header, and
    the HTTP library refusing that header quotes the key in its error, which `/workspace` then shows.
    """
    saved = load_keys().get(name)
    key = (saved.get_secret_value() if saved is not None else os.environ.get(name) or '').strip()
    if any(char.isspace() or not char.isprintable() for char in key):
        raise UserError(f'{name} contains a space or control character; save it again in /keys.')
    return key or None


def not_installed(*, title: str, extra: str, modules: Sequence[str] = ()) -> str | None:
    """What `missing` says when any of `modules` (by default `extra`'s own) is not installed; else `None`."""
    if any(find_spec(module) is None for module in modules or (extra,)):
        return f'{title} support is not installed. Install Pax with it: {install_hint(extra)}.'
    return None


def check_extra_or_key(
    *, title: str, extra: str, add_keys: str, keys: Sequence[str], modules: Sequence[str] = ()
) -> str | None:
    """What `missing` says when any of `modules` (by default `extra`'s own) is not installed, or `add_keys` when any of `keys` is not saved; else `None`."""
    if (missing := not_installed(title=title, extra=extra, modules=modules)) is not None:
        return missing
    return add_keys if any(saved_key(key) is None for key in keys) else None


async def undo(*steps: Callable[[], Awaitable[object]] | None) -> None:
    """Undo a failed `create`: run each of `steps` that is not `None` in order, shielded, even if one before raised."""
    with anyio.CancelScope(shield=True):
        for index, step in enumerate(steps):
            if step is not None:
                try:
                    await step()
                except BaseException:
                    await undo(*steps[index + 1 :])
                    raise


def github_secret_name() -> str:
    """A new name for the provider secret that holds the GitHub token for one sandbox."""
    return f'{SECRET_PREFIX}{uuid.uuid4().hex.upper()}'


async def verify_github_stand_in(
    backend: SandboxBackend, *, variable: str, github: GitHubCredential, title: str, sandbox: str = 'sandbox'
) -> str:
    """The stand-in the provider's proxy put in the sandbox's `variable` for `github.token`.

    Raises if it put nothing there, or the token itself, which would then sit in every command's environment.
    """
    stand_in = (await backend.run(['printenv', variable])).stdout.strip()
    if not stand_in or stand_in == github.token:
        raise RuntimeError(f'{title} did not give the {sandbox} a stand-in for the GitHub token')
    return stand_in


@dataclass(frozen=True)
class ClientProvider(ABC, Generic[ClientT]):
    """A provider whose backends are each given an API client, which the backend leaves open, so `close` closes it."""

    _clients: 'WeakKeyDictionary[SandboxBackend, ClientT]' = field(
        default_factory=WeakKeyDictionary[SandboxBackend, ClientT], init=False, compare=False, repr=False
    )

    @abstractmethod
    def _client(self) -> ClientT:
        """A new client, with keys from `/keys`; it may read files, so async callers run it in a thread."""

    @abstractmethod
    async def _aclose(self, client: ClientT) -> None:
        """Close `client`'s connections."""

    @abstractmethod
    async def _destroy(self, client: ClientT, ref: WorkspaceRef) -> None:
        """Delete the sandbox `ref` names, with `client`."""

    def _track(self, backend: SandboxBackend, client: ClientT) -> None:
        self._clients[backend] = client

    @asynccontextmanager
    async def _open_client(self) -> AsyncGenerator[ClientT]:
        client = await to_thread.run_sync(self._client)
        try:
            yield client
        finally:
            await self._aclose(client)

    async def _rollback(
        self,
        client: ClientT,
        backend: SandboxBackend | None,
        *,
        delete_secret: Callable[[], Awaitable[object]] | None = None,
    ) -> None:
        """Undo a failed `create`: delete the GitHub secret, then the sandbox `backend` recorded, if any, then close `client`.

        The secret, which holds the token, goes first, so it goes even if deleting the sandbox fails.
        """
        ref = None if backend is None else backend.ref
        await undo(
            delete_secret, None if ref is None else partial(self._destroy, client, ref), partial(self._aclose, client)
        )

    async def close(self, backend: SandboxBackend) -> None:
        if (client := self._clients.pop(backend, None)) is not None:
            await self._aclose(client)

    async def delete(self, ref: WorkspaceRef) -> None:
        async with self._open_client() as client:
            await self._destroy(client, ref)


async def give_github_login(backend: SandboxBackend, github: GitHubCredential) -> None:
    """Sign the sandbox's `git` and `gh` in as `github.login` by writing the token into the sandbox's home.

    Without a proxy to hold it, the token must be in the sandbox, so anything run there can read it. It goes
    through the backend's file API, kept off command lines a provider may log or send in a URL. A backend
    with only commands gets it base64-encoded in a command, as `Workspace` writes files there.
    """
    home = (await backend.run(['sh', '-c', 'printf %s "$HOME"'])).stdout
    if not posixpath.isabs(home):
        raise RuntimeError('the sandbox has no home folder for the GitHub login')
    token = posixpath.join(home, GITHUB_TOKEN_FILE)
    # `gh` reads its login from here when `GH_TOKEN` is unset.
    hosts = posixpath.join(home, '.config/gh/hosts.yml')
    # Folders only their user can enter, made before the files, so no other user can read a file as it is written.
    # `chmod` too, as `mkdir -p` leaves an existing `~/.config/gh` as it was.
    folders = [posixpath.dirname(token), posixpath.dirname(hosts)]
    await _check(backend, ['mkdir', '-p', *folders])
    await _check(backend, ['chmod', '700', *folders])
    files = Workspace(backend)
    await files.write_bytes(token, github.token.encode())
    await files.write_bytes(
        hosts,
        f'github.com:\n    oauth_token: {github.token}\n    user: {github.login}\n    git_protocol: https\n'.encode(),
    )
    await _check(backend, ['chmod', '600', token, hosts])


async def _check(backend: SandboxBackend, argv: list[str]) -> None:
    result = await backend.run(argv)
    if result.exit_code != 0:
        raise RuntimeError(f'Could not sign the sandbox in to GitHub: {(result.stderr or result.stdout).strip()}')
