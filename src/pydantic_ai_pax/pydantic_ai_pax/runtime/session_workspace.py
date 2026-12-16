"""Session directories: under `pax --web`, each live session works in its own, moved to between turns.

The terminal shell stays in the directory it started in, except that resuming a Claude Code or Codex
session moves it into that session's. Under `pax --web`, a session that moves
records its new directory as its workspace, then loads its plugins again there: the coding tools,
`repo_context`, skills, and MCP project files read it through `PluginHost.workspace`. The process's
working directory stays where Pax started, as other live sessions work in other directories.
"""

from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Generic, TypeVar

from anyio import to_thread

from pydantic_ai_pax.cli.command_context import CommandContext
from pydantic_ai_pax.commands import Command, Commands
from pydantic_ai_pax.config import Settings
from pydantic_ai_pax.config.project_settings import ProjectSettings, load_project_settings
from pydantic_ai_pax.plugins.loader import SessionPlugins
from pydantic_ai_pax.runtime.session import Session
from pydantic_ai_pax.runtime.sessions import Sessions
from pydantic_ai_pax.runtime.workspace_trust import trust_folder
from pydantic_ai_pax.ui.rendering.status import Status

DepsT = TypeVar('DepsT')
OutputT = TypeVar('OutputT')


def workspace_directory(path: str) -> Path:
    """`path` as a session's working directory, resolved; `ValueError` unless it is an existing absolute directory."""
    directory = Path(path)
    if not path or not directory.is_absolute():
        raise ValueError(f'Choose a directory by its absolute path, not {path!r}.')
    if not directory.is_dir():
        problem = 'is not a directory' if directory.exists() else 'does not exist'
        raise ValueError(f'{path} {problem}.')
    return directory.resolve()


@dataclass(kw_only=True)
class SessionWorkspace(Generic[DepsT, OutputT]):
    """Moves a live session into another directory, as if Pax had started there.

    Never while a turn, a background fork, or a delegated task runs: their tools still use the plugins loaded now.
    """

    session: Session[DepsT, OutputT]
    context: CommandContext
    loader: SessionPlugins[DepsT]
    status: Status
    settings: Callable[[ProjectSettings], Settings]
    """The settings Pax starts with beside a project file: saved ones, then the project's, then launch flags."""
    busy: Callable[[], bool] = lambda: False
    """Whether a background fork or a delegated task runs."""

    def attach(self, *, sessions: Sessions[DepsT, OutputT], commands: Commands) -> None:
        """Make `/resume ID` move into the session's directory, and add `/workspace`."""
        sessions.relocate = self.move
        commands.register(
            Command(
                name='workspace',
                description='Start a new session in DIRECTORY, an absolute path; bare, show where this one works',
                handler=self.command,
                raw=True,
                during_turn=True,
            )
        )

    async def move(self, path: str) -> None:
        """Make `path` the working directory of the next run; the conversation is left as it is.

        Raises `ValueError` for a path that is not a directory or a project file that does not load,
        and `RuntimeError` while something runs; either way nothing changes.
        """
        directory = await to_thread.run_sync(workspace_directory, path)
        if str(directory) == self.session.workspace:
            return
        if self.session.running or self.busy():
            raise RuntimeError('Something is running. Switch directories once it ends.')
        project = await to_thread.run_sync(lambda: load_project_settings(directory, store=self.context.store))
        assert self.session.resolve_trust is not None, 'create_shell attaches process trust resolution to every session'
        # A session the agent's own workspace keeps out of folder trust stays out of it in any folder.
        # The agent's workspace stays in the folder Pax picked for it, so the decision stays about that folder, not the
        # one the session moves to.
        folder = trust_folder(self.session.configured_capabilities, directory, agent_folder=self.session.agent_folder)
        trust = None if self.session.trust is None else await self.session.resolve_trust(folder)
        folder_trust = None if self.session.folder_trust is None else await self.session.resolve_trust(directory)
        settings = self.settings(project)
        self.session.workspace = self.status.workspace = str(directory)
        # The new directory gets its own decision, as if Pax had started there; it is never asked here.
        self.session.trust = trust
        self.session.folder_trust = folder_trust
        self.context.use_project(project, settings)
        await self.loader.restart(project=project.plugins)

    async def command(self, args: list[str]) -> str:
        """`/workspace DIRECTORY` starts a new session in DIRECTORY; bare, it names this session's."""
        if not args:
            return f'This session works in {self.session.workspace}.'
        await self.move(args[0])
        await self.session.clear()
        untrusted = self.session.trust is not None and not self.session.trust.trusted
        return f'New session in {self.session.workspace}.' + (
            ' This folder is untrusted: /trust shows why.' if untrusted else ''
        )
