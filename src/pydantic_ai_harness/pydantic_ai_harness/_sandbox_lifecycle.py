"""Provider-neutral single-sandbox lifecycle protocols.

Core [`WorkspaceBackend`][pydantic_ai.workspaces.WorkspaceBackend] models operating inside one
environment and leaves lifetime ownership to the caller holding a
[`WorkspaceRef`][pydantic_ai.workspaces.WorkspaceRef]. These protocols expose the single-sandbox
verbs on sandbox capabilities so applications can create, inspect, pause, resume, and destroy
sandboxes without importing each provider's SDK directly.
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
- `'running'`: awake and able to accept work.
- `'stopping'`: transitioning to a stopped, paused, or archived state.
- `'stopped'`: paused, suspended, hibernated, archived, or stopped, with identity and files kept.
- `'deleting'`: being permanently removed.
- `'ended'`: permanently terminated or failed and cannot be restarted.
- `'missing'`: provider confirmed this account has no such sandbox.
- `'unknown'`: provider reported a state outside the categories above; callers must keep the ref.
"""


class SandboxProvider(Protocol):
    """Single-sandbox provisioning and teardown exposed by a sandbox capability.

    Not `@runtime_checkable`: `isinstance` checks only method names, not whether `backend()` accepts
    `ref=None`. Use structural typing for `SandboxProvider`, and `isinstance` on the optional
    `SupportsSandboxStatus` and `SupportsSandboxSleep` protocols.
    """

    def backend(self, ref: WorkspaceRef | None = None) -> WorkspaceBackend:
        """Build a lazy backend for an existing sandbox (`ref`) or a fresh one (`ref=None`).

        Performs no I/O. When `ref` is `None`, the first operation on the returned backend creates
        the sandbox using this provider's configured creation options and sets `backend.ref`.
        Raises `UserError` if this provider is configured to attach only and cannot create one.
        Backends that open their own SDK client (such as `DaytonaSandboxBackend` and
        `BoxdSandboxBackend` when no `client=` was passed) should be closed with `aclose()`.
        """
        ...

    async def destroy(self, ref: WorkspaceRef) -> None:
        """Permanently delete the sandbox named by `ref`, whether running or stopped.

        Succeeds quietly when the provider confirms the sandbox is already gone. Raises
        [`WorkspaceAccessError`][pydantic_ai.workspaces.WorkspaceAccessError] on missing or refused
        credentials, and lets transient failures propagate.
        """
        ...


@runtime_checkable
class SupportsSandboxStatus(Protocol):
    """Optional non-waking status inspection on a sandbox capability."""

    async def status(self, ref: WorkspaceRef) -> SandboxState:
        """Read the live state of `ref` without waking, attaching, or running commands.

        Returns `'missing'` only when the provider confirms this account has no such sandbox.
        Raises [`WorkspaceAccessError`][pydantic_ai.workspaces.WorkspaceAccessError] on missing or
        refused credentials, and lets transient provider failures propagate so callers do not
        mistake an outage for a deleted sandbox.
        """
        ...


@runtime_checkable
class SupportsSandboxSleep(Protocol):
    """Optional explicit pause/stop and resume operations on a sandbox capability.

    Only providers with an explicit sleep operation implement this protocol. `sleep` requests a
    transition that preserves the sandbox's identity and filesystem for later reuse without
    promising that running processes survive.
    """

    async def sleep(self, ref: WorkspaceRef) -> None:
        """Pause or stop the sandbox named by `ref` without waking it first.

        Succeeds quietly when the sandbox is already stopped. Raises
        [`WorkspaceGoneError`][pydantic_ai.workspaces.WorkspaceGoneError] if it is gone or ended,
        and [`WorkspaceAccessError`][pydantic_ai.workspaces.WorkspaceAccessError] on refused
        credentials.
        """
        ...

    async def wake(self, ref: WorkspaceRef) -> None:
        """Resume or start a stopped sandbox named by `ref` without running an agent command.

        Succeeds quietly when the sandbox is already running. Raises
        [`WorkspaceGoneError`][pydantic_ai.workspaces.WorkspaceGoneError] if it is gone or ended,
        and [`WorkspaceAccessError`][pydantic_ai.workspaces.WorkspaceAccessError] on refused
        credentials.
        """
        ...
