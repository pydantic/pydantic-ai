"""A bead sandbox behind Pydantic AI's E2B-compatible workspace protocol."""

from __future__ import annotations

import os
from collections.abc import Mapping
from dataclasses import replace

try:
    import e2b
except ImportError as error:
    raise ImportError('Install pydantic-ai-harness[bead] to use BeadSandbox.') from error

from pydantic_ai.workspaces import WorkspaceRef
from pydantic_ai_harness._workspace_provider import check_provider
from pydantic_ai_harness.e2b_sandbox._backend import DEFAULT_SANDBOX_TIMEOUT, E2BSandboxBackend, kill_sandbox

__all__ = ('BeadSandboxBackend',)

BEAD_DOMAIN = 'bead.run'
BEAD_API_URL = 'https://api.bead.run'


def _bead_client() -> e2b.E2B:
    """Build the E2B client configured for bead."""
    api_key = os.environ.get('BEAD_API_KEY')
    if not api_key or not api_key.strip():
        raise ValueError('BEAD_API_KEY must be set to use BeadSandbox, or pass a configured e2b.E2B as client.')
    return e2b.E2B(api_key=api_key, domain=BEAD_DOMAIN, api_url=BEAD_API_URL)


class BeadSandboxBackend(E2BSandboxBackend):
    """An E2B-compatible bead sandbox as a Pydantic AI workspace backend.

    The command, file, lifecycle and display implementation is inherited from
    E2BSandboxBackend. Only the provider identity and endpoint differ.
    """

    def __init__(
        self,
        *,
        sandbox: e2b.AsyncSandbox | None = None,
        client: e2b.E2B | None = None,
        ref: WorkspaceRef | None = None,
        template: str | None = None,
        allow_internet_access: bool = True,
        sandbox_timeout: int = DEFAULT_SANDBOX_TIMEOUT,
        idle_timeout: int | None = None,
        working_dir: str | None = None,
        env: Mapping[str, str] | None = None,
        network: e2b.SandboxNetworkOpts | None = None,
        desktop: bool | tuple[int, int] = False,
    ) -> None:
        if ref is not None:
            check_provider(ref, 'bead')
            ref = replace(ref, provider='e2b')
        super().__init__(
            sandbox=sandbox,
            client=client,
            ref=ref,
            template=template,
            allow_internet_access=allow_internet_access,
            sandbox_timeout=sandbox_timeout,
            idle_timeout=idle_timeout,
            working_dir=working_dir,
            env=env,
            network=network,
            desktop=desktop,
        )

    async def _create(self) -> e2b.AsyncSandbox:
        if self._client is None:
            self._client = _bead_client()
        return await super()._create()

    async def _attach(self, sandbox_id: str) -> e2b.AsyncSandbox:
        if self._client is None:
            self._client = _bead_client()
        return await super()._attach(sandbox_id)

    @property
    def ref(self) -> WorkspaceRef | None:
        """Return the named bead reference for this workspace."""
        ref = super().ref
        return replace(ref, provider='bead') if ref is not None else None


async def kill_bead_sandbox(sandbox_id: str, *, client: e2b.E2B | None = None) -> None:
    """Kill a bead sandbox by ID without attaching to it."""
    await kill_sandbox(sandbox_id, client=client if client is not None else _bead_client())
