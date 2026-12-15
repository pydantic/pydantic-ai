"""Where `/mcp` keeps servers: a user file, plus project files that load only once trusted.

A repository can ship `.pax/mcp_servers.json` (with `.clai/mcp_servers.json` fallback) and Claude Code's `.mcp.json`. A stdio server
runs a program, so a cloned repository must not be able to start one by shipping either.
Trust is recorded on the user side, keyed by the file's path and a SHA-256 of its bytes, and of each
repository file its stdio servers run or name (`_runs`): any edit to either makes the file untrusted
again, and a repository cannot trust itself. A symlinked file
(or `.pax`/`.clai` folder) is never trusted, so a repository cannot borrow trust given to a file
elsewhere. Files are opened with `O_NOFOLLOW` where the platform has it, so a symlink swapped
in after the check is not read. This follows Code Puppy's `/mcp trust`.
"""

import hashlib
import os
import stat
from collections.abc import Iterable, Mapping
from contextlib import suppress
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from pydantic_ai_pax.config.credential_store import write_private
from pydantic_ai_pax.config.hooks import command_files, project_program
from pydantic_ai_pax.config.project_settings import find_project_file
from pydantic_ai_pax.config.settings_store import file_sha256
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
    """Absolute project file path, or that path, a NUL, and a repository file its servers run, to the SHA-256
    `/mcp trust` accepted."""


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


_MCP_SOURCES = (PAX_MCP_FILES, (CLAUDE_MCP_FILE,))

LOG_LIMIT = 1_000_000
"""Bytes a server's log may reach before its next start moves it to `NAME.log.1`."""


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

    def rotate_log(self, name: str) -> None:
        """Move a log over `LOG_LIMIT` bytes to `NAME.log.1`, replacing the previous one; call before the server starts.

        One another process still holds open on Windows stays.
        """
        path = self.log_path(name)
        with suppress(OSError):
            if path.stat().st_size > LOG_LIMIT:
                path.replace(_previous(path))

    def forget_log(self, name: str) -> None:
        """Remove the server's logs; one a running process still holds open on Windows stays."""
        for path in (self.log_path(name), _previous(self.log_path(name))):
            with suppress(OSError):
                path.unlink(missing_ok=True)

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
        found = (find_project_file(self.workspace, names) for names in _MCP_SOURCES)
        return [path for path in found if path is not None]

    def trust_state(self, path: Path) -> TrustState:
        """Whether the file's current bytes, and the repository files its servers run, are the ones the user accepted."""
        accepted = self.load().trusted_projects
        if _key(path) not in accepted or not _regular(path):
            return 'untrusted'
        try:
            return 'changed' if self._read_trusted(path, accepted) is None else 'trusted'
        except ValueError:  # Accepted bytes that declare no valid servers run nothing.
            return 'trusted'

    def trust(self, *paths: Path, reviewed: Mapping[Path, bytes | str] | None = None) -> None:
        """Accept the files' bytes, as `reviewed` by `read` or else as they are now: all of them, or none.

        The repository files their stdio servers run are accepted as they are now.
        """
        contents = reviewed if reviewed is not None else {path: self.read(path) for path in paths}
        read = {path: contents.get(path, 'not reviewed') for path in paths}
        files = {path: content for path, content in read.items() if isinstance(content, bytes)}
        if unreadable := [f'{path}: {content}' for path, content in read.items() if path not in files]:
            raise ValueError(f'Cannot trust a project MCP file: {"; ".join(unreadable)}')
        digests: dict[str, str] = {}
        for path, content in files.items():
            digests[_key(path)] = _digest(content)
            with suppress(ValueError):
                digests |= {
                    _runs_key(path, file): file_sha256(file) for file in self._runs(path, _servers(path, content))
                }
        data = self.load()
        trusted = {**_without(data.trusted_projects, digests.keys()), **digests}
        self.save(data.model_copy(update={'trusted_projects': trusted}))

    def revoke(self, *paths: Path) -> list[Path]:
        """Withdraw acceptance; the paths that had it."""
        data = self.load()
        revoked = [path for path in paths if _key(path) in data.trusted_projects]
        if revoked:
            trusted = _without(data.trusted_projects, {_key(path) for path in revoked})
            self.save(data.model_copy(update={'trusted_projects': trusted}))
        return revoked

    def revoke_project_files(self) -> list[Path]:
        """Withdraw acceptance for every active or shadowed project MCP file for `workspace`; the paths that had it."""
        candidates: list[Path] = []
        for names in _MCP_SOURCES:
            for name in names:
                found = find_project_file(self.workspace, name)
                if found is None:
                    continue
                root = found.parents[len(name.parts) - 1]
                candidates.extend(root / other for other in names)
        return self.revoke(*dict.fromkeys(candidates))

    def read(self, path: Path) -> bytes | str:
        """A project file's bytes, to review and then `trust`, or why it cannot be read."""
        if not _regular(path):
            return 'A symlink, which is never trusted.'
        try:
            return _read_regular(path)
        except OSError as exc:
            return f'Cannot read it: {exc}'

    def project_servers(self) -> dict[Path, Servers]:
        """Each trusted project file's servers, in precedence order; absent and untrusted files are left out.

        A stdio server's relative `command` path (such as `./scripts/mcp-server`) is anchored to the folder
        holding `.mcp.json`, `.pax`, or `.clai`, not the session's subdirectory.
        """
        accepted = self.load().trusted_projects
        loaded = ((path, self._read_trusted(path, accepted)) for path in self.project_files())
        return {path: servers for path, servers in loaded if servers is not None}

    def _read_trusted(self, path: Path, accepted: Mapping[str, str]) -> Servers | None:
        """The file's servers when its bytes, and the repository files they run, are the accepted ones.

        The file's bytes are read once, so it cannot be swapped between the hash check and parsing.
        """
        content = self.read(path)
        if not isinstance(content, bytes) or accepted.get(_key(path)) != _digest(content):
            return None
        servers = _servers(path, content)
        if any(accepted.get(_runs_key(path, file)) != file_sha256(file) for file in self._runs(path, servers)):
            return None
        return servers

    def _runs(self, path: Path, servers: Servers) -> list[Path]:
        """The repository files the stdio `servers` of the project file at `path` run, from the folder each starts in.

        A server's `command`, and each argument naming a repository file, such as the script `uv run` or an
        interpreter runs, whichever launcher runs it; `command_files` cannot tell a script from a file it writes.
        """
        root = project_root(path)
        files = (
            file
            for server in servers.values()
            if isinstance(server, StdioServer)
            for file in command_files([server.command, *server.args], root, self.workspace / (server.cwd or ''))
        )
        return list(dict.fromkeys(files))


def project_root(path: Path) -> Path:
    """The folder holding `.pax`/`.clai` for `.pax/mcp_servers.json` (or `.clai/`), or the one holding `.mcp.json`."""
    return path.parent if path.name == CLAUDE_MCP_FILE.name else path.parent.parent


def _servers(path: Path, content: bytes) -> Servers:
    """The servers a project file's bytes declare, each stdio `command` taken from its project folder by `project_program`."""
    model = ClaudeProjectFile if path.name == CLAUDE_MCP_FILE.name else ProjectFile
    try:
        servers = model.model_validate_json(content).servers
    except ValidationError as exc:
        raise ValueError(f'{path}: {exc}') from exc
    root = project_root(path)
    return {
        name: server.model_copy(update={'command': project_program(server.command, root)})
        if isinstance(server, StdioServer)
        else server
        for name, server in servers.items()
    }


def _previous(log: Path) -> Path:
    return log.with_name(f'{log.name}.1')


def _key(path: Path) -> str:
    return str(path.absolute())


def _runs_key(path: Path, file: Path) -> str:
    """The key of `file`, run by the project file at `path`: trusted only as that file's, never as a project file."""
    return f'{_key(path)}\0{_key(file)}'


def _without(trusted: Mapping[str, str], keys: Iterable[str]) -> dict[str, str]:
    """`trusted` without the project files `keys` name, and the files they run."""
    files = {key.partition('\0')[0] for key in keys}
    return {key: digest for key, digest in trusted.items() if key.partition('\0')[0] not in files}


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
