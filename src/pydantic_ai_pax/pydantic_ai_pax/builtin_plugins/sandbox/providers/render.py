"""`/workspace render`: the GitHub token is written into the sandbox, where anything run there can read it.

Render's network has no proxy that could sign requests, so `give_github_login` writes the token into the
sandbox's home, and it goes when the sandbox does. A Render sandbox lives at most 24 hours.

Render cannot change a sandbox's environment, so the harness backend passes `env` with each command, inside
the launch argument it sends to Render's API; a key `request_env` sets travels that way too.
"""

from dataclasses import dataclass
from typing import TYPE_CHECKING

from anyio import to_thread

from pydantic_ai.workspaces import WorkspaceRef
from pydantic_ai_pax.builtin_plugins.sandbox.providers.base import (
    SANDBOX_ENV,
    ClientProvider,
    GitHubCredential,
    check_extra_or_key,
    saved_key,
)
from pydantic_ai_pax.builtin_plugins.sandbox.seed import SandboxBackend

if TYPE_CHECKING:
    from render import RenderAsync

    from pydantic_ai_harness.render_sandbox import RenderSandboxBackend

KEY_NAME = 'RENDER_API_KEY'
WORKSPACE_KEY_NAME = 'RENDER_WORKSPACE_ID'


@dataclass(frozen=True)
class RenderProvider(ClientProvider['RenderAsync']):
    """[Render](https://render.com/docs/sandboxes) sandboxes, with keys from `/keys` or the environment."""

    name: str = 'render'
    title: str = 'Render'
    # Commands run as `root`; the harness backend makes this folder on a new sandbox.
    working_dir: str = '/root/workspace'
    token_in_sandbox: bool = True
    desktop_at_create: bool = False

    def missing(self, *, desktop: bool = False) -> str | None:
        del desktop
        return check_extra_or_key(
            title=self.title,
            extra='render',
            add_keys=f'Add your Render API key in /keys as {KEY_NAME}, and the tea-... ID of a workspace with sandboxes '
            f'as {WORKSPACE_KEY_NAME}. Make a key as https://render.com/docs/api#1-create-an-api-key says.',
            keys=[KEY_NAME, WORKSPACE_KEY_NAME],
        )

    def _client(self) -> 'RenderAsync':
        from render import RenderAsync

        # The constructor reads its package's metadata, so async callers run it in a thread.
        return RenderAsync(token=saved_key(KEY_NAME), owner_id=saved_key(WORKSPACE_KEY_NAME))

    async def _aclose(self, client: 'RenderAsync') -> None:
        # Render's client has no close of its own; its connections are in its sandbox API's HTTP client.
        await client.sandboxes.client.get_async_httpx_client().aclose()

    def _backend(
        self, client: 'RenderAsync', ref: WorkspaceRef | None = None, *, desktop: bool = False
    ) -> 'RenderSandboxBackend':
        from pydantic_ai_harness.render_sandbox import RenderSandboxBackend

        # Render's longest lifetime, 24 hours.
        backend = RenderSandboxBackend(
            client=client,
            ref=ref,
            working_dir=self.working_dir,
            env=SANDBOX_ENV,
            sandbox_timeout=86_400,
            desktop=desktop,
        )
        self._track(backend, client)
        return backend

    async def create(
        self, *, github: GitHubCredential | None, desktop: bool = False
    ) -> tuple[WorkspaceRef, SandboxBackend]:
        client = await to_thread.run_sync(self._client)
        backend = self._backend(client, desktop=desktop)
        try:
            await backend.working_dir()  # Creates the sandbox, waits until it runs, and makes `working_dir`.
        except BaseException:
            # The sandbox may exist already: the backend waits for it and makes the working folder after creating it.
            await self._rollback(client, backend)
            raise
        assert backend.ref is not None
        return backend.ref, backend

    def reopen(self, ref: WorkspaceRef, *, desktop: bool = False) -> SandboxBackend:
        # Built here, though it reads its package's metadata: the keys may be only in `/keys`, which a backend
        # left to open its own client would not read.
        return self._backend(self._client(), ref, desktop=desktop)

    async def _destroy(self, client: 'RenderAsync', ref: WorkspaceRef) -> None:
        from pydantic_ai_harness.render_sandbox import RenderSandbox

        await RenderSandbox[None](client=client).destroy(ref)
