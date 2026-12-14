"""Where `/mcp` keeps servers: a user file, plus project files that load only once trusted.

A repository can ship `.pax/mcp_servers.json` (with `.clai/mcp_servers.json` fallback) and Claude Code's `.mcp.json`. A stdio server
runs a program, so a cloned repository must not be able to start one by shipping either.
Trust is recorded on the user side, keyed by the file's path and a SHA-256 of its bytes: any
edit makes the file untrusted again, and a repository cannot trust itself. A symlinked file
(or `.pax`/`.clai` folder) is never trusted, so a repository cannot borrow trust given to a file
elsewhere. Files are opened with `O_NOFOLLOW` where the platform has it, so a symlink swapped
in after the check is not read. This follows Code Puppy's `/mcp trust`.
"""

import hashlib
import os
import stat
from contextlib import suppress
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from pydantic_ai_pax.config.credential_store import write_private
from pydantic_ai_pax.config.hooks import project_program
from pydantic_ai_pax.config.project_settings import find_project_file
from pydantic_ai_pax.mcp.settings import HTTPServer, Server, Servers, SSEServer, StdioServer
from pydantic_ai_pax.paths import config_dir

PROJECT_MCP_FILE = Path('.pax') / 'mcp_servers.json'
_LEGACY_PROJECT_MCP_FILE = Path('.clai') / 'mcp_servers.json'
PAX_MCP_FILES = (PROJECT_MCP_FILE, _LEGACY_PROJECT_MCP_FILE)
"""Pax project MCP paths in precedence order: `.pax/mcp_servers.json` with `.clai/mcp_servers.json` fallback."""
CLAUDE_MCP_FILE = Path('.mcp.json')
PROJECT_MCP_FILES = (PROJECT_MCP_FILE, CLAUDE_MCP_FILE)
"""Project files in precedence order: when both define a name, the earlier file wins; `.pax/` falls back to `.clai/`."""
TrustState = Literal['trusted', 'changed', 'untrusted']


class UserFile(BaseModel):
    """The user's `mcp.json`: servers and accepted project files."""

    model_config = ConfigDict(extra='forbid', frozen=True, hide_input_in_errors=True)
    servers: Servers = Field(default_factory=dict[str, StdioServer | HTTPServer | SSEServer])
    trusted_projects: dict[str, str] = Field(default_factory=dict[str, str])
    """Absolute project file path to the SHA-256 accepted by `/mcp trust`."""


class ProjectFile(BaseModel):
    """A repository's `.pax/mcp_servers.json` (or legacy `.clai/mcp_servers.json`)."""

    model_config = ConfigDict(extra='forbid', frozen=True, hide_input_in_errors=True)
    servers: Servers = Field(default_factory=dict[str, StdioServer | HTTPServer | SSEServer])


class ClaudeProjectFile(BaseModel):
    """Claude Code's project `.mcp.json`: the same servers under `mcpServers`, `type` optional for stdio."""

    model_config = ConfigDict(extra='forbid', frozen=True, hide_input_in_errors=True)
    # Named after the file's key rather than aliased to `servers`: pydantic 2.13 accepts an aliased
    # field by its name too, so a `servers` key would no longer be rejected as extra.
    mcpServers: Servers = Field(default_factory=dict[str, StdioServer | HTTPServer | SSEServer])

    @property
    def servers(self) -> Servers:
        return self.mcpServers


_MCP_SOURCES: tuple[tuple[tuple[Path, ...], type[ProjectFile | ClaudeProjectFile]], ...] = (
    (PAX_MCP_FILES, ProjectFile),
    ((CLAUDE_MCP_FILE,), ClaudeProjectFile),
)


class MCPStore:
    """Read and write the user file; find and gate the project file."""

    def __init__(self, directory: Path | None = None, *, workspace: Path | None = None) -> None:
        """`directory` defaults to the Pax config folder, `workspace` to the current directory."""
        directory = directory or config_dir()
        self.path = directory / 'mcp.json'
        self.logs = directory / 'mcp_logs'
        self._workspace = workspace

    @property
    def workspace(self) -> Path:
        """The session's directory: project files are found from it, and stdio servers start in it."""
        return self._workspace or Path.cwd()

    def log_path(self, name: str) -> Path:
        """Where the server's stderr and lifecycle lines go."""
        return self.logs / f'{name}.log'

    def forget_log(self, name: str) -> None:
        """Remove the server's log; one a running process still holds open on Windows stays."""
        with suppress(OSError):
            self.log_path(name).unlink(missing_ok=True)

    def load(self) -> UserFile:
        """The saved file, or an empty one. A malformed file fails loudly with its path."""
        try:
            return UserFile.model_validate_json(self.path.read_bytes())
        except FileNotFoundError:
            return UserFile()
        except ValidationError as exc:
            raise ValueError(f'{self.path}: {exc}') from exc

    def save(self, data: UserFile) -> None:
        """Replace the file atomically, readable only by the user since headers may be sensitive."""
        write_private(path=self.path, value=data.model_dump_json(indent=2, exclude_defaults=True) + '\n')

    def put(self, name: str, server: Server) -> None:
        """Add or replace one user server."""
        data = self.load()
        self.save(data.model_copy(update={'servers': {**data.servers, name: server}}))

    def delete(self, name: str) -> bool:
        """Forget one user server; `False` when there was none."""
        data = self.load()
        if name not in data.servers:
            return False
        self.save(data.model_copy(update={'servers': {k: v for k, v in data.servers.items() if k != name}}))
        return True

    def project_files(self) -> list[Path]:
        """The nearest file of each project MCP source (`.pax/mcp_servers.json` or its `.clai/` fallback, and `.mcp.json`)."""
        return list(self._project_files())

    def _project_files(self) -> dict[Path, type[ProjectFile | ClaudeProjectFile]]:
        found = ((find_project_file(self.workspace, names), model) for names, model in _MCP_SOURCES)
        return {path: model for path, model in found if path is not None}

    def trust_state(self, path: Path) -> TrustState:
        """Whether the file's current bytes are the ones the user accepted."""
        accepted = self.load().trusted_projects.get(_key(path))
        if accepted is None or not _regular(path):
            return 'untrusted'
        try:
            current = _digest(_read_regular(path))
        except OSError:
            return 'changed'
        return 'trusted' if accepted == current else 'changed'

    def trust(self, *paths: Path) -> None:
        """Accept the files' current bytes: all of them, or none when one is a symlink."""
        if linked := [str(path) for path in paths if not _regular(path)]:
            raise ValueError(f'{", ".join(linked)}: a symlink; only a file inside the repository can be trusted.')
        data = self.load()
        try:
            digests = {_key(path): _digest(_read_regular(path)) for path in paths}
        except OSError as exc:
            raise ValueError(f'Cannot trust a project MCP file: {exc}') from exc
        trusted = {**data.trusted_projects, **digests}
        self.save(data.model_copy(update={'trusted_projects': trusted}))

    def revoke(self, *paths: Path) -> list[Path]:
        """Withdraw acceptance; the paths that had it."""
        data = self.load()
        revoked = [path for path in paths if _key(path) in data.trusted_projects]
        if revoked:
            keys = {_key(path) for path in revoked}
            trusted = {k: v for k, v in data.trusted_projects.items() if k not in keys}
            self.save(data.model_copy(update={'trusted_projects': trusted}))
        return revoked

    def revoke_project_files(self) -> list[Path]:
        """Withdraw acceptance for every active or shadowed project MCP file for `workspace`; the paths that had it."""
        candidates: list[Path] = []
        for names, _ in _MCP_SOURCES:
            for name in names:
                found = find_project_file(self.workspace, name)
                if found is None:
                    continue
                root = found.parents[len(name.parts) - 1]
                candidates.extend(root / other for other in names)
        return self.revoke(*dict.fromkeys(candidates))

    def review(self, path: Path) -> str:
        """A project file's text, to read before trusting it, or why it cannot be read."""
        if not _regular(path):
            return 'A symlink, which is never trusted.'
        try:
            return _read_regular(path).decode(errors='replace')
        except OSError as exc:
            return f'Cannot read it: {exc}'

    def project_servers(self) -> dict[Path, Servers]:
        """Each trusted project file's servers, in precedence order; absent and untrusted files are left out.

        A stdio server's relative `command` path (such as `./scripts/mcp-server`) is anchored to the folder
        holding `.mcp.json`, `.pax`, or `.clai`, not the session's subdirectory.
        """
        accepted = self.load().trusted_projects
        loaded = ((path, _read_trusted(path, model, accepted)) for path, model in self._project_files().items())
        return {path: servers for path, servers in loaded if servers is not None}


def _read_trusted(path: Path, model: type[ProjectFile | ClaudeProjectFile], accepted: dict[str, str]) -> Servers | None:
    """The file's servers when its bytes are the accepted ones.

    The bytes are read once, so the file cannot be swapped between the hash check and parsing.
    """
    if not _regular(path):
        return None
    try:
        content = _read_regular(path)
    except OSError:
        return None
    if accepted.get(_key(path)) != _digest(content):
        return None
    try:
        servers = model.model_validate_json(content).servers
    except ValidationError as exc:
        raise ValueError(f'{path}: {exc}') from exc
    # The folder holding `.pax`/`.clai` for `.pax/mcp_servers.json` (or `.clai/mcp_servers.json`), or the folder holding `.mcp.json`.
    root = path.parent.parent if model is ProjectFile else path.parent
    return {
        name: server.model_copy(update={'command': project_program(server.command, root)})
        if isinstance(server, StdioServer)
        else server
        for name, server in servers.items()
    }


def _key(path: Path) -> str:
    return str(path.absolute())


def _regular(path: Path) -> bool:
    return not (path.is_symlink() or path.parent.is_symlink())


_OPEN_FLAGS = os.O_RDONLY | getattr(os, 'O_NOFOLLOW', 0) | getattr(os, 'O_NONBLOCK', 0)
"""`O_NONBLOCK` so opening a FIFO a repository ships returns at once instead of waiting for a writer."""


def _read_regular(path: Path) -> bytes:
    """The file's bytes; an `OSError` when it is now a symlink, or anything but a regular file."""
    with os.fdopen(os.open(path, _OPEN_FLAGS), 'rb') as file:
        if not stat.S_ISREG(os.fstat(file.fileno()).st_mode):
            raise OSError(f'{path} is not a regular file')
        return file.read()


def _digest(content: bytes) -> str:
    return hashlib.sha256(content).hexdigest()
