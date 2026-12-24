"""`/workspace bubblewrap`: run the agent's commands and file tools in a bubblewrap wrapper around this folder.

Harness `BubblewrappedWorkspace` wraps the `LocalWorkspace` Pax attaches, so every conversation on this
machine keeps its history and its folder; only how its commands run changes. It is Linux only, best effort,
and not a security boundary: see the harness docs for what the wrapper stops and what it doesn't.
"""

import sys

from pydantic_ai.capabilities import AbstractCapability
from pydantic_ai.exceptions import UserError
from pydantic_ai.tools import RunContext
from pydantic_ai.workspaces import Workspace, WorkspaceBackend, WorkspaceRef
from pydantic_ai_harness.bubblewrap_sandbox import BubblewrappedWorkspace, BubblewrapWorkspace
from pydantic_ai_pax.runtime.processes import absolute_program

__all__ = (
    'BUBBLEWRAP_FEATURE',
    'PaxBubblewrap',
    'bubblewrap_missing',
    'bubblewrap_unsupported',
    'bubblewrapped',
    'wrap_in_bubblewrap',
)

BUBBLEWRAP_FEATURE = 'sandbox-bubblewrap'
"""The feature the `workspace` plugin's `bubblewrap` setting needs, so a build without it ignores the setting."""

OFF_HINT = '/workspace bubblewrap off runs them without it.'

# The network stays on: a coding agent installs packages, fetches, and starts local servers for tests, and
# `/permissions auto` asks before the commands that reach it.
NETWORK = True


def bubblewrap_unsupported() -> str | None:
    """Why this system cannot run the bubblewrap wrapper at all; `None` on Linux. It does no I/O."""
    if sys.platform != 'linux':
        return (
            'Bubblewrap runs on Linux only. /workspace local runs a new conversation in a VM on this machine instead.'
        )
    return None


def bubblewrap_missing() -> str | None:
    """What this machine lacks to run the bubblewrap wrapper; `None` when it runs Linux and has `bwrap` on `PATH`.

    It looks through `PATH`, so call it off the event loop.
    """
    if (unsupported := bubblewrap_unsupported()) is not None:
        return unsupported
    # Not `shutil.which`, which honours relative `PATH` entries such as `.`; the wrapper runs this path.
    if absolute_program('bwrap') is None:
        return (
            'Bubblewrap needs the bwrap command: install the bubblewrap package, such as with apt install bubblewrap.'
        )
    return None


def _bwrap_path() -> str:
    """The `bwrap` the wrapper runs: from an absolute `PATH` directory, else the bare name for its own error.

    `absolute_program` skips relative `PATH` entries such as `.`, so the host doesn't run a `bwrap` the
    working directory planted; the bare-name fallback only applies when `bubblewrap_missing` already refused.
    """
    return absolute_program('bwrap') or 'bwrap'


class PaxBubblewrap(BubblewrappedWorkspace[None]):
    """Harness `BubblewrappedWorkspace` around Pax's folder, sharing this machine's network.

    A run on a system other than Linux fails before it starts, rather than running unwrapped. Without `bwrap`,
    or where it cannot create a user namespace, each command fails with the harness's own explanation.
    """

    def get_workspace(self, ctx: RunContext[None], *, ref: WorkspaceRef | None) -> WorkspaceBackend | None:
        _refuse_unsupported()
        return super().get_workspace(ctx, ref=ref)


def _refuse_unsupported() -> None:
    if (unsupported := bubblewrap_unsupported()) is not None:
        raise UserError(f"Bubblewrap is on for this folder's commands, but cannot run here. {unsupported} {OFF_HINT}")


def wrap_in_bubblewrap(local: AbstractCapability[None]) -> AbstractCapability[None]:
    """Wrap the capability supplying Pax's folder, as `ConversationWorkspace.local_wrapper` does."""
    return PaxBubblewrap(local, allow_internet_access=NETWORK, bwrap=_bwrap_path())


def bubblewrapped(local: WorkspaceBackend) -> BubblewrapWorkspace:
    """`local`, the folder's workspace, wrapped as `PaxBubblewrap` wraps it for runs, for a `!` line."""
    _refuse_unsupported()
    return BubblewrapWorkspace(Workspace(local), network=NETWORK, bwrap=_bwrap_path())
