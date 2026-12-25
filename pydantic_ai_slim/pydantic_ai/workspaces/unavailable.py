"""A workspace backend whose every operation raises `WorkspaceUnavailableError` with a reason."""

from __future__ import annotations

import sys
from collections.abc import Mapping
from typing import Never

from .protocol import SupportsCommands, WorkspaceBackend, WorkspaceCommand, WorkspaceRef, WorkspaceUnavailableError

__all__ = ('UnavailableWorkspace',)


class UnavailableWorkspace(WorkspaceBackend, SupportsCommands):
    """A `WorkspaceBackend` whose operations raise `WorkspaceUnavailableError` with a configured reason."""

    def __init__(self, reason: str, *, unattached: bool = False):
        self.reason = reason
        self.unattached = unattached
        """Whether this is core's automatic placeholder for a run with no workspace, rather than a caller's choice."""

    @property
    def ref(self) -> None:
        """Always `None`: there is no environment to name, so nothing can be reconnected to later."""
        return None

    async def run(
        self,
        command: WorkspaceCommand,
        *,
        shell: bool = False,
        env: Mapping[str, str] | None = None,
        timeout: float | None = None,
    ) -> Never:
        raise WorkspaceUnavailableError(self.reason)

    async def working_dir(self) -> Never:
        raise WorkspaceUnavailableError(self.reason)


HOST_WORKSPACE = 'WindowsWorkspace' if sys.platform == 'win32' else 'LocalWorkspace'
"""The capability that gives a run this machine: `LocalWorkspace` needs POSIX."""


def _unattached_reason(history_ref: WorkspaceRef | None = None) -> str:
    reason = (
        f"No workspace is attached to this run. Attach `capabilities=[{HOST_WORKSPACE}('.')]` to the agent, or pass "
        f"`workspace={HOST_WORKSPACE}Backend('.')` to the run method, to use the local machine (unsafe: commands and "
        'file operations run with the full permissions of this process); attach another capability that supplies a '
        'workspace through its `get_workspace` hook; or, with a capability that can reconnect to an existing '
        'environment, pass its `WorkspaceRef`. '
    )
    if history_ref is not None:
        reason += (
            f'The message history continues in workspace `{history_ref.provider}:{history_ref.id}`; attach the '
            f'capability that provides `{history_ref.provider}` workspaces to continue there, or pass `workspace=` '
            f'to the run. '
        )
    return reason + 'See https://pydantic.dev/docs/ai/workspace/ for details.'


NO_WORKSPACE = UnavailableWorkspace(_unattached_reason(), unattached=True)
"""The backend of a run with no workspace. Unlike an `UnavailableWorkspace` a caller passes, it is not a choice:
a child run handed it still selects its own workspace."""


def unattached_workspace(history_ref: WorkspaceRef | None = None) -> UnavailableWorkspace:
    """The automatic placeholder for a run with no workspace, naming the history's workspace when there is one."""
    if history_ref is None:
        return NO_WORKSPACE
    return UnavailableWorkspace(_unattached_reason(history_ref), unattached=True)


def is_unattached_workspace(backend: object) -> bool:
    """Whether `backend` is core's automatic placeholder for a run with no workspace."""
    return isinstance(backend, UnavailableWorkspace) and backend.unattached
