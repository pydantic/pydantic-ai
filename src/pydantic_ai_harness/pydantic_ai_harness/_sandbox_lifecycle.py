"""Provider-neutral single-sandbox lifecycle protocols.

Core [`WorkspaceBackend`][pydantic_ai.workspaces.WorkspaceBackend] models operating inside one
environment and leaves lifetime ownership to the caller holding a
[`WorkspaceRef`][pydantic_ai.workspaces.WorkspaceRef]. These protocols expose the single-sandbox
verbs on sandbox capabilities so applications can create, inspect, pause, resume, and destroy
sandboxes without importing each provider's SDK directly.

Across every protocol below, missing or refused credentials raise
[`WorkspaceAccessError`][pydantic_ai.workspaces.WorkspaceAccessError] and transient provider
failures propagate unchanged so callers do not mistake an outage for a deleted sandbox.
"""

from __future__ import annotations

from typing import Literal, Protocol, TypeAlias, runtime_checkable

from pydantic_ai.workspaces import WorkspaceBackend, WorkspaceRef

__all__ = (
    'SandboxProvider',
    'SandboxState',
    'SupportsSandboxSleep',
    'SupportsSandboxStatus',
)

SandboxState: TypeAlias = Literal[
    'starting',
    'running',
    'stopping',
    'stopped',
    'deleting',
    'ended',
    'missing',
    'unknown',
]
"""Live state of a sandbox as observed from its provider without waking it.

- `'starting'`: being provisioned, booted, or restored.
- `'running'`: provider reports the sandbox is running.
- `'stopping'`: transitioning to a stopped, paused, or archived state.
- `'stopped'`: paused, suspended, hibernated, archived, or stopped, with identity and files kept.
- `'deleting'`: being permanently removed.
- `'ended'`: permanently terminated or failed and cannot be restarted.
- `'missing'`: provider confirmed this account has no such sandbox.
- `'unknown'`: provider reported an unclassified state; callers must keep the ref.
"""


class SandboxProvider(Protocol):
    """Single-sandbox provisioning and teardown exposed by a sandbox capability.

    Currently satisfied by `E2BSandbox`, `DaytonaSandbox`, `BoxdSandbox`, `DockerContainer`, and
    `Agent37Sandbox`. Other sandbox capabilities still require `ref` in `backend(ref)` and do not
    conform yet (tracked in https://github.com/pydantic/pydantic-ai/issues/20609).

    Not `@runtime_checkable`: `isinstance` checks only method names, not whether `backend()` accepts
    `ref=None`. Use structural typing for `SandboxProvider`, and `isinstance` on the optional
    `SupportsSandboxStatus` and `SupportsSandboxSleep` protocols.
    """

    def backend(self, ref: WorkspaceRef | None = None) -> WorkspaceBackend:
        """Build a lazy backend for an existing sandbox (`ref`) or a fresh one (`ref=None`).

        Performs no I/O. When `ref` is `None`, the first operation on the returned backend creates
        the sandbox using this provider's configured creation options and sets `backend.ref`.
        Raises `UserError` if this provider is configured to attach only and cannot create one.
        For providers whose SDK uses a persistent client (such as `DaytonaSandbox` and
        `BoxdSandbox`), pass a caller-managed `client=` when sharing the capability through this
        protocol so callers have no backend client to close.
        """
        ...

    async def destroy(self, ref: WorkspaceRef) -> None:
        """Permanently delete the sandbox named by `ref`, whether running or stopped.

        Succeeds quietly when the provider confirms the sandbox is already gone.
        """
        ...


@runtime_checkable
class SupportsSandboxStatus(Protocol):
    """Optional non-waking status inspection on a sandbox capability."""

    async def status(self, ref: WorkspaceRef) -> SandboxState:
        """Read the live state of `ref` without waking, attaching, or running commands.

        Returns `'missing'` only when the provider confirms this account has no such sandbox.
        """
        ...


@runtime_checkable
class SupportsSandboxSleep(Protocol):
    """Optional explicit pause/stop and resume operations on a sandbox capability.

    Only providers with an explicit sleep operation implement this protocol. `sleep` requests a
    transition that preserves the sandbox's identity and filesystem for later reuse without
    promising that running processes survive. Both methods are idempotent when the sandbox is
    already in or transitioning to the target state and raise
    [`WorkspaceGoneError`][pydantic_ai.workspaces.WorkspaceGoneError] if it is gone or ended.
    """

    async def sleep(self, ref: WorkspaceRef) -> None:
        """Pause or stop the sandbox named by `ref` without waking it first.

        Refuses with [`WorkspaceError`][pydantic_ai.workspaces.WorkspaceError] if stopping the
        sandbox would delete it (for example, Docker `--rm` or an ephemeral Daytona sandbox).
        """
        ...

    async def wake(self, ref: WorkspaceRef) -> None:
        """Resume or start a stopped sandbox named by `ref` without running an agent command."""
        ...
