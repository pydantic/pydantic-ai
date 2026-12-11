from __future__ import annotations

import os
from collections.abc import Mapping, Sequence
from dataclasses import KW_ONLY, dataclass
from pathlib import Path

from pydantic_ai._run_context import AgentDepsT, RunContext
from pydantic_ai.messages import Authority
from pydantic_ai.workspaces import (
    AuthorityWorkspace,
    LocalWorkspaceBackend,
    ReadOnlyWorkspace,
    Workspace,
    WorkspaceBackend,
    WorkspaceRef,
)
from pydantic_ai.workspaces._authority_paths import authority_layer, merge_path_authority, with_path_authority
from pydantic_ai.workspaces._host import HostWorkspaceBackend

from .abstract import AbstractCapability


@dataclass
class LocalWorkspace(AbstractCapability[AgentDepsT]):
    """Gives runs a [workspace](../workspace.md) on this machine: host subprocesses and the host filesystem.

    This isolates nothing: `working_dir` sets where commands start and where relative paths resolve, not a
    boundary, so commands reach anywhere on the host this process can. With Pydantic AI Harness's
    [`Coder`](../harness/coder.md), only the file tools stay inside `working_dir` (unless
    `unrestricted_filesystem=True`); `shell` commands do not. When you need confinement, use a
    [sandbox workspace](../workspace.md#supported-workspaces) for isolation,
    [`Permissions`](../harness/permissions.md) to gate `shell` calls, or
    [`FileSystem`](../harness/filesystem.md) without [`Shell`](../harness/shell.md).

    ```python
    from pydantic_ai import Agent
    from pydantic_ai.capabilities import LocalWorkspace

    agent = Agent('anthropic:claude-opus-5-5', capabilities=[LocalWorkspace('~/project')])
    ```

    It declines a ref for any other directory, so a ref in message history can't point it elsewhere on the host.
    """

    working_dir: str | Path
    """Where commands start and relative paths resolve; `~` is expanded and `'.'` is today's directory."""

    _: KW_ONLY

    read_only: bool = False
    """Whether to wrap the workspace in a [`ReadOnlyWorkspace`][pydantic_ai.workspaces.ReadOnlyWorkspace]."""

    authority: Authority | Mapping[str, Authority] = 'operator'  # pyright: ignore[reportIncompatibleVariableOverride]
    """The [authority][pydantic_ai.messages.Authority] of the directory's files: `'user'` for the user's own files,
    `'none'` for files nobody on the application's side wrote. Anything below `'operator'` wraps the workspace in an
    [`AuthorityWorkspace`][pydantic_ai.workspaces.AuthorityWorkspace].

    It can also map paths to levels, such as `{'vendor': 'none'}`: `'.'` is `working_dir` (`'operator'` when left
    out), relative paths resolve against it, `~` is expanded, and the most specific path wins, so a file beats its
    directory. A path outside `working_dir`, such as `'~/.config/my-app/AGENTS.md'`, is part of the workspace only
    when it's listed here; any other is at `'none'`. A path above its directory, such as `'AGENTS.md': 'operator'`
    under `'.': 'none'`, trusts whatever is at that path. See
    [`Workspace.authority_of`][pydantic_ai.workspaces.Workspace.authority_of].

    As for any capability, the level of `'.'` is also the most what `LocalWorkspace` itself enqueues can carry."""

    path_authority: Mapping[str, Authority] | None = None
    """Deprecated: put these paths in the `authority` mapping instead."""

    env: Mapping[str, str] | None = None
    """Environment variables for every command, on top of `PATH`, `HOME`, `LANG`, `LC_ALL` and `LC_CTYPE`.

    Nothing else from this process's environment reaches commands; don't pass `os.environ` (secrets).
    """

    id: str | None = 'local_workspace'
    """Fixed, so a later `LocalWorkspace` replaces an earlier one whole; pass distinct ids to keep both."""

    def __post_init__(self) -> None:
        # Pin a relative `working_dir` to today's directory, and surface an unusable platform where the
        # capability is written, not on the first run.
        self.working_dir = self._backend().ref.id
        authority = with_path_authority(self.authority, self.path_authority, owner='LocalWorkspace', stacklevel=3)
        self.path_authority = None
        if not isinstance(authority, str):
            # Two spellings of one path, like `~/x` and `/home/me/x`, keep the lower level.
            authority = merge_path_authority(
                (path if path == '.' else os.path.expanduser(path), level) for path, level in authority.items()
            )
        self.authority = authority

    @classmethod
    def combine(cls, capabilities: Sequence[AbstractCapability[AgentDepsT]]) -> AbstractCapability[AgentDepsT]:
        # The later configuration replaces the earlier one whole, so an `env` (and its secrets), `read_only` or
        # `authority` stated only on the replaced one never carries over.
        return capabilities[-1]

    def _backend(self) -> HostWorkspaceBackend:
        return LocalWorkspaceBackend(self.working_dir, env=self.env)

    def get_workspace(self, ctx: RunContext[AgentDepsT], *, ref: WorkspaceRef | None) -> WorkspaceBackend | None:
        backend = self._backend()
        if ref is not None and ref != backend.ref:
            # A ref from history never redirects host access away from the configured backend.
            return None
        workspace: WorkspaceBackend = backend
        if self.read_only:
            workspace = ReadOnlyWorkspace(Workspace(workspace))
        if authority_layer(self.authority) != ('operator', {}):
            workspace = AuthorityWorkspace(Workspace(workspace), authority=self.authority)
        return workspace
