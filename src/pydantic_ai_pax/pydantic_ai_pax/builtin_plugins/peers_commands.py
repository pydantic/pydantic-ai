"""Settings, handle/metadata helpers, and `/peers` command formatting for the built-in `peers` plugin."""

from __future__ import annotations

import os
import re
import sys
import unicodedata
from collections.abc import Sequence
from pathlib import Path
from typing import Literal, Self, TypeAlias

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    JsonValue,
    SerializerFunctionWrapHandler,
    model_serializer,
    model_validator,
)

from pydantic_ai_harness.peers import PeerInfo
from pydantic_ai_pax.paths import MAX_SUN_PATH_BYTES, SOCKET_FILE_RESERVE, peer_socket_dir, state_dir
from pydantic_ai_pax.plugins import DepsT, PluginHost
from pydantic_ai_pax.plugins.menus import FieldRow, ModelFieldSource
from pydantic_ai_pax.ui.rendering.tool_output import terminal_text

PeerBackend: TypeAlias = Literal['sqlite', 'socket']
ParsedCommand: TypeAlias = (
    tuple[Literal['list'], None, None] | tuple[Literal['name'], str, None] | tuple[Literal['send'], str, str]
)

SLUG_UNSAFE = re.compile(r'[^a-z0-9_.-]+')
MAX_HANDLE_BYTES = 64
MAX_IDENTITY_BYTES = 512
MAX_WORKSPACE_BYTES = 200
MAX_TITLE_BYTES = 160
MIN_ID_PREFIX = 4


def default_sqlite_path() -> Path:
    """Default SQLite peer network path under Pax's private state directory."""
    return state_dir() / 'peers' / 'peers.sqlite'


def default_socket_directory() -> Path:
    """Default private per-user Unix socket directory, guaranteed short enough for macOS `sun_path`."""
    return peer_socket_dir()


def default_handle_base(directory: Path) -> str:
    """Derive a safe default peer handle base from the session's workspace directory name."""
    slug = SLUG_UNSAFE.sub('-', directory.name.lower()).strip('.-')
    return (slug or 'pax')[:40]


def truncate_utf8(value: str, max_bytes: int) -> str:
    """Truncate `value` so its UTF-8 encoding fits within `max_bytes` bytes."""
    if max_bytes <= 0:
        return ''
    encoded = value.encode('utf-8')
    if len(encoded) <= max_bytes:
        return value
    return encoded[:max_bytes].decode('utf-8', errors='ignore')


def bounded_metadata(address: str, handle: str, workspace: str, title: str) -> tuple[str, str]:
    """Fit workspace and title inside `LocalSocketPeerNetwork`'s 512-byte total identity cap."""
    budget = max(0, MAX_IDENTITY_BYTES - len(address.encode('utf-8')) - len(handle.encode('utf-8')))
    safe_workspace = truncate_utf8(workspace, min(MAX_WORKSPACE_BYTES, budget))
    remaining = max(0, budget - len(safe_workspace.encode('utf-8')))
    safe_title = truncate_utf8(title, min(MAX_TITLE_BYTES, remaining))
    return safe_workspace, safe_title


def validate_handle(value: str) -> str:
    """Validate and normalize a peer handle, rejecting empty, control, whitespace, or >64-byte values."""
    cleaned = value.strip()
    if not cleaned:
        raise ValueError('`handle` must not be empty.')
    if any(ch.isspace() or not ch.isprintable() or unicodedata.category(ch)[0] in ('C', 'Z') for ch in cleaned):
        raise ValueError('`handle` must not contain whitespace or control characters.')
    if len(cleaned.encode('utf-8')) > MAX_HANDLE_BYTES:
        raise ValueError(f'`handle` must be at most {MAX_HANDLE_BYTES} UTF-8 bytes.')
    return cleaned


def resolve_peer_target(peers: Sequence[PeerInfo], target: str) -> PeerInfo:
    """Resolve `/peers send <target>` matching `send_message`: exact ID -> exact handle -> unique ID prefix."""
    for matches in (
        [peer for peer in peers if peer.id == target],
        [peer for peer in peers if peer.handle == target],
        [peer for peer in peers if len(target) >= MIN_ID_PREFIX and peer.id.startswith(target)],
    ):
        if len(matches) == 1:
            return matches[0]
        if len(matches) > 1:
            raise ValueError(f'Several peers match {target!r}. Run `/peers` to list active peers.')
    raise ValueError(f'No peer matches {target!r}. Run `/peers` to list active peers.')


def parse_peers_command(args: list[str]) -> ParsedCommand:
    """Parse raw `/peers` command input while preserving apostrophes, quotes, and spacing in message text."""
    raw = args[0].strip() if args else ''
    if not raw or raw == 'list':
        return ('list', None, None)
    parts = raw.split(None, 2)
    if parts[0] == 'name' and len(parts) == 2:
        return ('name', validate_handle(parts[1]), None)
    if parts[0] == 'send' and len(parts) == 3 and parts[2].strip():
        return ('send', parts[1], parts[2])
    raise ValueError('Usage: /peers [list | name <handle> | send <target> <text>]')


def format_peer_line(peer: PeerInfo) -> str:
    """Format one peer entry for `/peers list`, escaping untrusted fields for terminal output."""
    parts = [f'- {terminal_text(peer.handle, keep="")} ({terminal_text(peer.id[:8], keep="")}): {peer.status}']
    if not peer.accepts_messages:
        parts.append('not accepting')
    if peer.pending:
        parts.append(f'{peer.pending} pending')
    if peer.title:
        parts.append(f'title={terminal_text(peer.title, keep="")!r}')
    if peer.workspace:
        parts.append(f'workspace={terminal_text(peer.workspace, keep="")}')
    return ', '.join(parts)


def format_peers_list(
    *,
    handle: str,
    address: str,
    backend: PeerBackend,
    storage_path: Path,
    peers: Sequence[PeerInfo],
) -> str:
    """Format the full `/peers list` output including this session header and other peers."""
    header = (
        f'This session: {terminal_text(handle, keep="")} '
        f'({terminal_text(address[:8], keep="")}) | backend: {backend} '
        f'({terminal_text(str(storage_path), keep="")})'
    )
    if not peers:
        return f'{header}\nNo other peer sessions online.'
    lines = [header, 'Other peers:', *(format_peer_line(peer) for peer in peers)]
    return '\n'.join(lines)


class PeersSettings(BaseModel):
    """Settings for the built-in `peers` plugin."""

    model_config = ConfigDict(extra='forbid', frozen=True, strict=True)
    backend: PeerBackend = Field(
        default='sqlite',
        description=(
            "Cross-process transport: 'sqlite' (default; cross-platform and keeps unread messages across "
            "restarts and conversation switches) or 'socket' (Linux/macOS Unix sockets; live-only with "
            'instant push wake-up).'
        ),
    )
    handle: str | None = Field(
        default=None,
        description='Optional preferred peer handle base for this session (defaults to the workspace folder name).',
    )
    path: str | None = Field(
        default=None,
        description=(
            "Optional absolute path: SQLite database file for backend='sqlite', or Unix socket directory "
            "for backend='socket'."
        ),
    )
    auto_wake: bool = Field(
        default=True,
        description='Wake an idle interactive Pax prompt automatically when a peer message arrives.',
    )
    accept_messages: bool = Field(
        default=True,
        description='Whether other peer sessions can send messages to this session (also gated by sessions.accept_messages).',
    )
    poll_interval_seconds: float = Field(
        default=1.0,
        gt=0.0,
        le=60.0,
        allow_inf_nan=False,
        description='How often the background watcher syncs settings and checks SQLite for newly arrived messages.',
    )
    max_consecutive_peer_wakes: int = Field(
        default=5,
        ge=0,
        description='Maximum consecutive automated peer wake-ups before waiting for user input (0 disables auto-wake).',
    )
    max_messages_per_run: int = Field(default=10, ge=1, description='Maximum peer messages one run may send.')
    max_received_per_request: int = Field(
        default=10, ge=1, description='Maximum pending peer messages delivered per model request.'
    )

    @model_validator(mode='after')
    def _check(self) -> Self:
        if self.handle is not None:
            validate_handle(self.handle)
        if self.backend == 'socket' and sys.platform == 'win32':
            raise ValueError("`backend='socket'` requires Unix sockets on Linux or macOS; use `backend='sqlite'`.")
        if self.path is not None:
            resolved = Path(self.path).expanduser()
            if not resolved.is_absolute():
                raise ValueError('`path` must be an absolute path.')
            if self.backend == 'socket' and len(os.fsencode(resolved)) + SOCKET_FILE_RESERVE > MAX_SUN_PATH_BYTES:
                raise ValueError(
                    f'Socket directory {resolved} is too long for Unix sockets '
                    f'(max {MAX_SUN_PATH_BYTES - SOCKET_FILE_RESERVE} bytes).'
                )
        return self

    @model_serializer(mode='wrap')
    def _only_chosen(self, handler: SerializerFunctionWrapHandler) -> dict[str, JsonValue]:
        dumped: dict[str, JsonValue] = handler(self)
        return {key: value for key, value in dumped.items() if key in self.model_fields_set}

    def resolved_path(self) -> Path:
        """Resolved storage path for the configured backend."""
        if self.path is not None:
            return Path(self.path).expanduser()
        return default_sqlite_path() if self.backend == 'sqlite' else default_socket_directory()


def settings_source(host: PluginHost[DepsT]) -> ModelFieldSource[PeersSettings]:
    """Configuration rows shown by `/plugins configure peers`."""
    fields = PeersSettings.model_fields
    return ModelFieldSource(
        host,
        PeersSettings,
        title='Peers settings',
        rows=(
            FieldRow(
                key='backend',
                label='Backend',
                description=fields['backend'].description or '',
                default='sqlite',
                choices=('sqlite', 'socket'),
                allow_custom=False,
            ),
            FieldRow(
                key='handle',
                label='Handle',
                description=fields['handle'].description or '',
                default='(auto from folder)',
            ),
            FieldRow(
                key='path',
                label='Path',
                description=fields['path'].description or '',
                default='(default)',
            ),
            FieldRow(
                key='auto_wake',
                label='Auto wake',
                description=fields['auto_wake'].description or '',
                default='true',
                choices=('true', 'false'),
                allow_custom=False,
            ),
            FieldRow(
                key='accept_messages',
                label='Accept messages',
                description=fields['accept_messages'].description or '',
                default='true',
                choices=('true', 'false'),
                allow_custom=False,
            ),
        ),
    )
