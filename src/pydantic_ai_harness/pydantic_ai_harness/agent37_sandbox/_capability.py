"""Capability that supplies an Agent37 workspace."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field

import httpx2
from pydantic import JsonValue

from pydantic_ai.capabilities import AbstractCapability
from pydantic_ai.capabilities.abstract import DeferLoading
from pydantic_ai.messages import Authority
from pydantic_ai.tools import AgentDepsT, RunContext
from pydantic_ai.workspaces import WorkspaceBackend, WorkspaceRef
from pydantic_ai_harness._workspace import authority_workspace
from pydantic_ai_harness._workspace_provider import (
    check_provider,
    check_working_dir,
    reject_defer_loading,
    workspace_authority,
)

from ._api import Agent37API
from ._backend import PROVIDER, Agent37SandboxBackend, CreateOptions


@dataclass(kw_only=True)
class Agent37Sandbox(AbstractCapability[AgentDepsT]):
    """Give coding tools a persistent [Agent37](https://www.agent37.com/docs/) workspace.

    The first workspace operation creates an `agent37-base` instance or attaches to an existing
    one by reference. Compose with `Shell`, `FileSystem`, or `Coder` to use it. Save the
    workspace reference to continue later and call `destroy(ref)` when you are done.
    """

    api_key: str | None = field(default=None, repr=False)
    """Agent37 API key. Defaults to the `AGENT37_API_KEY` environment variable on first use."""

    http_client: httpx2.AsyncClient | None = field(default=None, repr=False)
    """An optional caller-owned HTTP client for both Agent37 endpoints."""

    working_dir: str | None = None
    """Absolute workspace directory, or `None` for the image user's home directory.

    Created on a new instance. It must already exist on an attached instance.
    """

    metadata: Mapping[str, JsonValue] | None = None
    """Application metadata stored with each new instance."""

    auto_sleep: bool = False
    """Enable [Agent37 auto-sleep](https://www.agent37.com/docs/agents-api/instance-auto-sleep) on creation."""

    idle_timeout_seconds: int | None = None
    """Idle time before sleep in seconds. With auto-sleep enabled, `None` uses the
    [Agent37 default](https://www.agent37.com/docs/agents-api/instances/create#request-body)."""

    auto_delete_seconds: int | None = None
    """Delay in seconds for [Agent37 auto-delete](https://www.agent37.com/docs/agents-api/instance-auto-delete).
    Applied on creation."""

    authority: Authority | Mapping[str, Authority] = 'operator'
    """The [authority][pydantic_ai.messages.Authority] of the workspace's files: `'none'` for files nobody on the
    application's side wrote, such as a cloned third-party repository, and `'user'` for the user's own files.
    Anything below `'operator'` wraps the workspace in an [`AuthorityWorkspace`][pydantic_ai.workspaces.AuthorityWorkspace].

    It can also map paths to levels, such as `{'vendor': 'none'}`: `'.'` is the working directory (`'operator'`
    when left out), and the most specific path wins, so a file beats its directory. Paths are instance paths: relative
    ones resolve against the working directory, and `~` isn't expanded. See
    [`Workspace.authority_of`][pydantic_ai.workspaces.Workspace.authority_of]."""

    path_authority: Mapping[str, Authority] | None = None
    """Deprecated: put these paths in the `authority` mapping instead."""

    def __post_init__(self) -> None:
        reject_defer_loading('Agent37Sandbox', self.defer_loading)
        check_working_dir(self.working_dir)
        self.authority = workspace_authority('Agent37Sandbox', self.authority, self.path_authority)  # pyright: ignore[reportIncompatibleVariableOverride]
        self.path_authority = None
        CreateOptions(
            auto_sleep=self.auto_sleep,
            idle_timeout_seconds=self.idle_timeout_seconds,
            auto_delete_seconds=self.auto_delete_seconds,
        )

    @classmethod
    def from_spec(
        cls,
        *,
        id: str | None = None,
        description: str | None = None,
        defer_loading: DeferLoading = False,
        working_dir: str | None = None,
        metadata: Mapping[str, JsonValue] | None = None,
        auto_sleep: bool = False,
        idle_timeout_seconds: int | None = None,
        auto_delete_seconds: int | None = None,
        authority: Authority | Mapping[str, Authority] = 'operator',
        path_authority: Mapping[str, Authority] | None = None,
    ) -> Agent37Sandbox[object]:
        """Build from an agent spec, taking credentials from the environment at runtime."""
        return Agent37Sandbox(
            id=id,
            description=description,
            defer_loading=defer_loading,
            working_dir=working_dir,
            metadata=metadata,
            auto_sleep=auto_sleep,
            idle_timeout_seconds=idle_timeout_seconds,
            auto_delete_seconds=auto_delete_seconds,
            authority=authority,
            path_authority=path_authority,
        )

    def backend(self, ref: WorkspaceRef | None = None) -> Agent37SandboxBackend:
        """Build a backend that creates an instance or attaches to `ref` on first use."""
        return Agent37SandboxBackend(
            api_key=self.api_key,
            http_client=self.http_client,
            working_dir=self.working_dir,
            ref=ref,
            metadata=self.metadata,
            auto_sleep=self.auto_sleep,
            idle_timeout_seconds=self.idle_timeout_seconds,
            auto_delete_seconds=self.auto_delete_seconds,
        )

    async def destroy(self, ref: WorkspaceRef) -> None:
        """[Delete an Agent37 instance](https://www.agent37.com/docs/agents-api/instances/delete#what-deletion-does).

        Return normally if the instance is already gone.
        """
        check_provider(ref, PROVIDER)
        await Agent37API(self.api_key, self.http_client).destroy(ref.id)

    def get_workspace(self, ctx: RunContext[AgentDepsT], *, ref: WorkspaceRef | None) -> WorkspaceBackend | None:
        """Supply a lazy workspace for a new instance or a reference belonging to Agent37."""
        if ref is not None and ref.provider != PROVIDER:
            return None
        return authority_workspace(self.backend(ref), self.authority)
