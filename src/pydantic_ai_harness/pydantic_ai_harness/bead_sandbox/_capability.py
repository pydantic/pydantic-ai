"""Capability that supplies a bead sandbox to an agent run."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

from pydantic_ai.messages import Authority
from pydantic_ai.tools import AgentDepsT, RunContext
from pydantic_ai.workspaces import WorkspaceBackend, WorkspaceRef
from pydantic_ai_harness._workspace_provider import check_provider
from pydantic_ai_harness.bead_sandbox._backend import BeadSandboxBackend, kill_bead_sandbox
from pydantic_ai_harness.e2b_sandbox._backend import DEFAULT_SANDBOX_TIMEOUT
from pydantic_ai_harness.e2b_sandbox._capability import E2BSandbox


@dataclass(kw_only=True)
class BeadSandbox(E2BSandbox[AgentDepsT]):
    """Supply an isolated bead sandbox as the run's workspace.

    This is a thin E2B subclass with bead's endpoint and API-key environment variable.
    """

    @classmethod
    def from_spec(
        cls,
        *,
        id: str | None = None,
        description: str | None = None,
        defer_loading: bool = False,
        template: str | None = None,
        allow_internet_access: bool = True,
        sandbox_timeout: int = DEFAULT_SANDBOX_TIMEOUT,
        idle_timeout: int | None = None,
        working_dir: str | None = None,
        env: Mapping[str, str] | None = None,
        authority: Authority = 'operator',
        path_authority: Mapping[str, Authority] | None = None,
        desktop: bool | tuple[int, int] = False,
    ) -> BeadSandbox[Any]:
        """Build from an agent spec, naming the fields a spec can express."""
        return cls(
            id=id,
            description=description,
            defer_loading=defer_loading,
            template=template,
            allow_internet_access=allow_internet_access,
            sandbox_timeout=sandbox_timeout,
            idle_timeout=idle_timeout,
            working_dir=working_dir,
            env=env,
            authority=authority,
            path_authority=path_authority,
            desktop=desktop,
        )

    def backend(self, ref: WorkspaceRef) -> BeadSandboxBackend:
        """Attach lazily to an existing bead sandbox."""
        return BeadSandboxBackend(
            client=self.client,
            ref=ref,
            sandbox_timeout=self.sandbox_timeout,
            idle_timeout=self.idle_timeout,
            working_dir=self.working_dir,
            env=self.env,
            desktop=self.desktop,
        )

    async def destroy(self, ref: WorkspaceRef) -> None:
        """Kill a bead sandbox by ID, including a paused sandbox."""
        check_provider(ref, 'bead')
        await kill_bead_sandbox(ref.id, client=self.client)

    def _run_backend(self, ctx: RunContext[AgentDepsT], *, ref: WorkspaceRef | None) -> WorkspaceBackend | None:
        """Build the backend without performing I/O."""
        del ctx
        if ref is not None and ref.provider != 'bead':
            return None
        return BeadSandboxBackend(
            client=self.client,
            ref=ref,
            template=self.template,
            allow_internet_access=self.allow_internet_access,
            sandbox_timeout=self.sandbox_timeout,
            idle_timeout=self.idle_timeout,
            working_dir=self.working_dir,
            env=self.env,
            network=self.network,
            desktop=self.desktop,
        )
