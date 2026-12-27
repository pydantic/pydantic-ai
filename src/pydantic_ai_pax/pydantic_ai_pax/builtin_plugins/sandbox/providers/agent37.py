"""`/workspace agent37`: the GitHub token is written into the instance, where anything run there can read it.

The harness backend offers no proxy that could sign requests, and no secret to hold the token for one: it takes
an API key and an HTTP client, and create options for metadata, sleeping and its idle timeout, and auto-deleting.
So `give_github_login` writes the token into the instance's home. The backend has no file API, so the token reaches the instance
base64-encoded inside the exec request's body sent to Agent37's API, never in a URL, as `Workspace` writes files
there; anyone who can read those requests, or anything run in the instance, can read it too. It goes when the
instance is deleted. An instance keeps its files until it is deleted.

The harness backend takes each command's environment on the command itself, inside the launch argument of the
exec request's body, so a key `request_env` sets travels that way and reaches no URL. Pax's backend below merges
`SANDBOX_ENV` under each command's own environment, as the other providers' `env=` does.
"""

from collections.abc import Mapping
from dataclasses import dataclass
from typing import TYPE_CHECKING

from anyio import to_thread

from pydantic_ai.workspaces import CommandResult, WorkspaceCommand, WorkspaceRef
from pydantic_ai_pax.builtin_plugins.sandbox.providers.base import (
    SANDBOX_ENV,
    ClientProvider,
    GitHubCredential,
    check_extra_or_key,
    saved_key,
)
from pydantic_ai_pax.builtin_plugins.sandbox.seed import SandboxBackend

if TYPE_CHECKING:
    import httpx2

KEY_NAME = 'AGENT37_API_KEY'


@dataclass(frozen=True)
class Agent37Provider(ClientProvider['httpx2.AsyncClient']):
    """[Agent37](https://www.agent37.com/docs/) instances, with the key from `/keys` or the `AGENT37_API_KEY` environment variable."""

    name: str = 'agent37'
    title: str = 'Agent37'
    working_dir: str = '/home/node/workspace'
    token_in_sandbox: bool = True
    desktop_at_create: bool = False

    def missing(self, *, desktop: bool = False) -> str | None:
        if desktop:
            return 'Agent37 has no desktop for /computer-use. Use another provider, such as e2b or daytona.'
        # The module named is the harness backend's, not the extra's: the base harness package ships it, so this
        # check never fails on a Pax install.
        return check_extra_or_key(
            title=self.title,
            extra='agent37',
            add_keys=(
                f'Add your Agent37 API key in /keys as {KEY_NAME}. '
                'Make one at https://www.agent37.com/docs/agents-api/concepts#two-planes-one-key.'
            ),
            keys=[KEY_NAME],
            modules=('pydantic_ai_harness.agent37_sandbox',),
        )

    def _client(self) -> 'httpx2.AsyncClient':
        import httpx2

        return httpx2.AsyncClient()

    async def _aclose(self, client: 'httpx2.AsyncClient') -> None:
        await client.aclose()

    def _backend(
        self, client: 'httpx2.AsyncClient', ref: WorkspaceRef | None = None, *, api_key: str | None
    ) -> SandboxBackend:
        from pydantic_ai_harness.agent37_sandbox import Agent37SandboxBackend

        # The subclass is built here because the harness import is deferred, as in the sibling providers.
        class _Agent37Backend(Agent37SandboxBackend):
            """The harness backend with `SANDBOX_ENV` under each command's own environment, taken per command."""

            async def run(
                self,
                command: WorkspaceCommand,
                *,
                shell: bool = False,
                env: Mapping[str, str] | None = None,
                timeout: float | None = None,
            ) -> CommandResult:
                return await super().run(command, shell=shell, env={**SANDBOX_ENV, **(env or {})}, timeout=timeout)

        backend = _Agent37Backend(api_key=api_key, http_client=client, ref=ref, working_dir=self.working_dir)
        self._track(backend, client)
        return backend

    async def create(
        self, *, github: GitHubCredential | None, desktop: bool = False
    ) -> tuple[WorkspaceRef, SandboxBackend]:
        del github, desktop  # `missing` refuses a desktop.
        # The key is read before the client is made, off the event loop: it may raise, and no client is leaked.
        api_key = await to_thread.run_sync(saved_key, KEY_NAME)
        client = await to_thread.run_sync(self._client)
        backend = self._backend(client, api_key=api_key)
        try:
            await backend.working_dir()  # Creates the instance, waits until it runs, and makes `working_dir`.
        except BaseException:
            # The instance may exist already: the backend waits for it and makes the working folder after creating it.
            # TODO: a create whose response was lost leaves `backend.ref` unset, so `_rollback` cannot delete the
            # instance, which bills until deleted. The harness backend should re-send the create under its kept
            # idempotency key, as the other sandbox backends recover a lost create:
            # https://github.com/pydantic/pydantic-ai/issues/20325
            await self._rollback(client, backend)
            raise
        assert backend.ref is not None
        return backend.ref, backend

    def reopen(self, ref: WorkspaceRef, *, desktop: bool = False) -> SandboxBackend:
        del desktop  # `missing` refuses a desktop.
        # Read first, though it reads the key store: a key that raises must not leak the client made next.
        api_key = saved_key(KEY_NAME)
        return self._backend(self._client(), ref, api_key=api_key)

    async def _destroy(self, client: 'httpx2.AsyncClient', ref: WorkspaceRef) -> None:
        from pydantic_ai_harness.agent37_sandbox import Agent37Sandbox

        await Agent37Sandbox[None](api_key=await to_thread.run_sync(saved_key, KEY_NAME), http_client=client).destroy(
            ref
        )
