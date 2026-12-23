"""Let the model keep notes that later sessions in the same project recall; adds /memory and /memory import.

The built-in `memory` plugin: harness `Memory` over a `FileMemoryStore` in Pax's state folder, one folder per
project. A project is what folder trust is kept for: a repository's main checkout, so its worktrees share one
memory, or else the session's folder. Your home folder and the filesystem root are no project, so a session there
gets no memory.

`/memory import` previews copying Claude Code's memory of the same project in, and `/memory import approve` writes
what it showed (`memory_import.py`).
"""

from __future__ import annotations

import hashlib
import re
from collections.abc import Sequence
from functools import cache
from pathlib import Path
from typing import TYPE_CHECKING

import anyio
import anyio.to_thread

from pydantic_ai.capabilities import AgentCapability
from pydantic_ai.tools import RunContext
from pydantic_ai.workspaces import LocalWorkspaceBackend
from pydantic_ai_harness.memory import FileMemoryStore, Memory
from pydantic_ai_pax.commands import Command
from pydantic_ai_pax.paths import state_dir
from pydantic_ai_pax.plugins import DepsT, NoSettings, Plugin, PluginHost
from pydantic_ai_pax.runtime.session import WorkspacelessCapability, supports_local_workspace
from pydantic_ai_pax.runtime.workspace_trust import trust_scope

if TYPE_CHECKING:
    from pydantic_ai_pax.builtin_plugins.memory_import import Plan

AGENT_NAME = 'main'
"""`Memory`'s `agent_name`, the folder inside a project's memory folder that holds `MEMORY.md`."""

_UNSAFE = re.compile(r'[^a-z0-9_.-]+')


def memory_root() -> Path:
    """The folder that holds every project's memory folder."""
    return state_dir() / 'memory'


def project_folder(workspace: Path) -> str | None:
    """The name of the memory folder for a session working in `workspace`, or `None` when it is in no project.

    The project's folder name, for reading, then a hash of its full path, so two projects with one name stay apart.
    Lowercase, so a case-insensitive filesystem cannot merge two names that differ in case only.
    """
    scope = trust_scope(workspace)
    if not scope.remembered:
        # Home and `/`: memory kept there would collect notes from whatever unrelated work starts there.
        return None
    name = _UNSAFE.sub('-', scope.key.name.lower()).strip('.-') or 'project'
    digest = hashlib.sha256(str(scope.key).encode()).hexdigest()[:16]
    return f'{name}-{digest}'


@cache
def project_store(root: Path, folder: str) -> FileMemoryStore:
    """One store per memory folder, so overlapping runs in this process share its write lock."""
    return FileMemoryStore(folder, workspace=LocalWorkspaceBackend(root))


class MemoryPlugin(Plugin[NoSettings, DepsT]):
    """Harness `Memory` with a `FileMemoryStore` in `memory_root()`, in the session's project's folder."""

    def __init__(self, host: PluginHost[DepsT], settings: NoSettings) -> None:
        super().__init__(host, settings)
        self.pending: Plan | None = None
        """What the last `/memory import` showed, for `/memory import approve` to write."""

    def get_capabilities(self) -> Sequence[AgentCapability[DepsT]]:
        if not supports_local_workspace():
            # `FileMemoryStore` replaces a file with `mv`, which a `WindowsWorkspaceBackend` doesn't have.
            return ()
        # The id qualifies the memory toolset's `directory` instruction block, which the wrapper's toolset carries.
        return (WorkspacelessCapability(self._for_run, id='memory'),)

    def get_commands(self) -> Sequence[Command]:
        return (
            Command(
                name='memory',
                description="Show where this project's memory is kept; import Claude Code's memory of it",
                handler=self._command,
                complete=_completions,
            ),
        )

    async def _for_run(self, _ctx: RunContext[DepsT]) -> Memory[DepsT] | None:
        folder = await anyio.to_thread.run_sync(project_folder, self.host.directory)
        if folder is None:
            return None
        root = memory_root()
        await anyio.Path(root).mkdir(mode=0o700, parents=True, exist_ok=True)
        return Memory[DepsT](store=project_store(root, folder), agent_name=AGENT_NAME)

    async def _command(self, args: list[str]) -> str:
        if not supports_local_workspace():
            return 'Memory is not available on Windows yet.'
        scope = await anyio.to_thread.run_sync(trust_scope, self.host.directory)
        folder = await anyio.to_thread.run_sync(project_folder, self.host.directory)
        if folder is None:
            return 'No memory here: your home folder and `/` are no project. Start Pax in a project folder.'
        target = memory_root() / folder / AGENT_NAME
        match args:
            case []:
                return (
                    f"This project's memory is in {target}: `MEMORY.md` and any other notes the model saved. "
                    'Edit or delete them there; delete the folder to forget everything. '
                    "/memory import copies Claude Code's memory of this project in."
                )
            case ['import']:
                from pydantic_ai_pax.builtin_plugins import memory_import

                root = memory_root()
                await anyio.Path(root).mkdir(mode=0o700, parents=True, exist_ok=True)
                found = await memory_import.plan(
                    source=memory_import.claude_folder(scope.key),
                    target=target,
                    store=project_store(root, folder),
                    scope=AGENT_NAME,
                )
                self.pending = found if found.changes else None
                return memory_import.preview(found)
            case ['import', 'approve']:
                from pydantic_ai_pax.builtin_plugins import memory_import

                found, self.pending = self.pending, None
                if found is None or found.target != target:
                    raise ValueError('Nothing to approve: run /memory import first to see what it would change.')
                return await memory_import.apply(found, store=project_store(memory_root(), folder), scope=AGENT_NAME)
            case _:
                raise ValueError('Usage: /memory [import [approve]]')


def _completions(args: list[str]) -> tuple[str, ...]:
    """`import`, then `approve`."""
    if len(args) <= 1:
        return ('import',)
    return ('approve',) if args[0] == 'import' and len(args) == 2 else ()
