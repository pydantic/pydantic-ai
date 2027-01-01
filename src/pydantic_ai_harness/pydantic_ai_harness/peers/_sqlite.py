"""SQLite WAL peer network for multiple local processes on one machine (such as Pax CLI sessions)."""

from __future__ import annotations

import json
import os
import sqlite3
import stat
import threading
import time
from collections.abc import Callable, Generator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from uuid import NAMESPACE_URL, uuid5

from anyio.to_thread import run_sync

from pydantic_ai.exceptions import UserError
from pydantic_ai.run import PendingMessagePriority
from pydantic_ai_harness.peers._types import (
    MAX_MESSAGE_BYTES,
    MAX_PENDING,
    PeerDelivery,
    PeerEndpoint,
    PeerInfo,
    PeerMessage,
    PeerMessageBatch,
    PeerSender,
    PeerStatus,
)


class _UnsetType:
    pass


_UNSET = _UnsetType()
_wall_time = time.time


def _pick(current: str, incoming: str | _UnsetType) -> str:
    return current if isinstance(incoming, _UnsetType) else incoming


_SCHEMA = """
CREATE TABLE IF NOT EXISTS peer_addresses (
    address TEXT PRIMARY KEY,
    handle TEXT NOT NULL,
    registered INTEGER NOT NULL DEFAULT 1,
    title TEXT NOT NULL DEFAULT '',
    workspace TEXT NOT NULL DEFAULT '',
    branch TEXT NOT NULL DEFAULT '',
    status TEXT NOT NULL DEFAULT 'idle',
    waiting_for TEXT NOT NULL DEFAULT '',
    status_since TEXT,
    accepting INTEGER NOT NULL DEFAULT 1,
    owner_run_id TEXT,
    owner_epoch INTEGER NOT NULL DEFAULT 0,
    claimed_at REAL
);
CREATE UNIQUE INDEX IF NOT EXISTS peer_addresses_registered_handle
    ON peer_addresses(handle)
    WHERE registered = 1;
CREATE TABLE IF NOT EXISTS peer_messages (
    seq INTEGER PRIMARY KEY AUTOINCREMENT,
    recipient TEXT NOT NULL,
    message_id TEXT NOT NULL,
    sender_id TEXT NOT NULL,
    sender_handle TEXT NOT NULL,
    sender_workspace TEXT NOT NULL DEFAULT '',
    text TEXT NOT NULL,
    sent_at TEXT NOT NULL,
    reply_to TEXT,
    taken_by TEXT,
    taken_key TEXT,
    acked_at TEXT,
    priority TEXT NOT NULL DEFAULT 'asap',
    UNIQUE(recipient, message_id)
);
CREATE INDEX IF NOT EXISTS peer_messages_pending
    ON peer_messages(recipient, seq)
    WHERE acked_at IS NULL;
CREATE TABLE IF NOT EXISTS peer_take_batches (
    recipient TEXT NOT NULL,
    run_id TEXT NOT NULL,
    read_key TEXT NOT NULL,
    message_ids_json TEXT NOT NULL,
    created_at TEXT NOT NULL,
    PRIMARY KEY (recipient, run_id, read_key)
);
CREATE TABLE IF NOT EXISTS peer_counters (
    name TEXT PRIMARY KEY,
    value INTEGER NOT NULL
);
"""


def _message_id(sender_id: str, key: str) -> str:
    """Collision-free deterministic message id scoped by `(sender_id, key)`."""
    return uuid5(NAMESPACE_URL, json.dumps([sender_id, key], separators=(',', ':'))).hex


def _check_parent_dir(parent: Path) -> None:
    if parent.is_symlink():
        raise UserError(f'Refusing symlink path for SqlitePeerNetwork: {parent}')
    if not parent.exists():
        parent.mkdir(parents=True, exist_ok=True, mode=0o700)
        os.chmod(parent, 0o700)
    geteuid = getattr(os, 'geteuid', None)
    if geteuid is None:  # pragma: no cover
        return
    st = parent.lstat()
    # A directory's owner can rename or replace the files in it. Root can do that in any directory, so a root-owned
    # one is accepted, as OpenSSH's `StrictModes` does.
    if st.st_uid not in (geteuid(), 0):
        raise UserError(f'Refusing directory not owned by current user or root for SqlitePeerNetwork: {parent}')
    # A sticky bit doesn't make a shared directory private: other users can still create files in it.
    if stat.S_IMODE(st.st_mode) & 0o022:
        raise UserError(f'Refusing group- or world-writable directory for SqlitePeerNetwork: {parent}')


def _ensure_private_file(path: Path) -> None:
    """Create parent directory (`0o700`) and file (`0o600`), refusing a symlink path or parent and a file another user owns."""
    if path.is_symlink():
        raise UserError(f'Refusing symlink path for SqlitePeerNetwork: {path}')
    _check_parent_dir(path.parent)
    flags = os.O_CREAT | os.O_RDWR
    if hasattr(os, 'O_NOFOLLOW'):  # pragma: no branch
        flags |= os.O_NOFOLLOW
    try:
        fd = os.open(path, flags, 0o600)
    except OSError as exc:  # pragma: no cover
        raise UserError(f'Could not open SqlitePeerNetwork database at {path}: {exc}') from exc
    try:
        geteuid = getattr(os, 'geteuid', None)
        if geteuid is not None and os.fstat(fd).st_uid != geteuid():
            raise UserError(f'Refusing SqlitePeerNetwork database not owned by current user: {path}')
        if hasattr(os, 'fchmod'):  # pragma: no branch
            os.fchmod(fd, 0o600)
        else:  # pragma: no cover
            os.chmod(path, 0o600)
    finally:
        os.close(fd)


def _verify_private_file(path: Path) -> os.stat_result:
    """Refuse a symlink path or parent, a non-regular file, a file another user owns, and group or other access."""
    if path.is_symlink() or path.parent.is_symlink():
        raise UserError(f'Refusing symlink path for SqlitePeerNetwork: {path}')
    st = path.lstat()
    if not stat.S_ISREG(st.st_mode):
        raise UserError(f'Refusing SqlitePeerNetwork database that is not a regular file: {path}')
    geteuid = getattr(os, 'geteuid', None)
    if geteuid is None:  # pragma: no cover
        return st
    if st.st_uid != geteuid():
        raise UserError(f'Refusing SqlitePeerNetwork database not owned by current user: {path}')
    if stat.S_IMODE(st.st_mode) & 0o077:
        raise UserError(f'Refusing SqlitePeerNetwork database accessible to other users: {path}')
    return st


def _chmod_sidecars(path: Path) -> None:
    """Restrict WAL/SHM sidecar files to `0o600` if SQLite created them, refusing ones another user owns."""
    geteuid = getattr(os, 'geteuid', None)
    for suffix in ('-wal', '-shm'):
        sidecar = Path(f'{path}{suffix}')
        # SQLite creates both in WAL mode, as regular files.
        if not sidecar.exists() or sidecar.is_symlink():  # pragma: no cover
            continue
        if geteuid is not None and os.lstat(sidecar).st_uid != geteuid():
            raise UserError(f'Refusing SqlitePeerNetwork file not owned by current user: {sidecar}')
        os.chmod(sidecar, 0o600)


def _connect(path: Path, *, init_wal: bool = False) -> sqlite3.Connection:
    checked = _verify_private_file(path)
    conn = sqlite3.connect(str(path), timeout=30.0, isolation_level=None)
    # SQLite opens the path itself and follows symlinks, and `sqlite3` does not expose the file it holds. Comparing the
    # path's device and inode before and after the open is a best-effort check: it can't catch every replacement.
    try:
        if not os.path.samestat(checked, _verify_private_file(path)):
            raise UserError(f'SqlitePeerNetwork database was replaced while it was being opened: {path}')
    except BaseException:
        conn.close()
        raise
    conn.row_factory = sqlite3.Row
    conn.execute('PRAGMA busy_timeout=5000')
    if init_wal:
        conn.execute('PRAGMA journal_mode=WAL')
        conn.execute('PRAGMA synchronous=NORMAL')
    return conn


def _add_priority_column(conn: sqlite3.Connection) -> None:
    """Upgrade a 1.0 database in place; the default keeps it usable by 1.0 processes, so the version stays 1."""
    conn.execute('BEGIN IMMEDIATE')
    if 'priority' not in {row['name'] for row in conn.execute('PRAGMA table_info(peer_messages)')}:
        conn.execute("ALTER TABLE peer_messages ADD COLUMN priority TEXT NOT NULL DEFAULT 'asap'")
    conn.execute('COMMIT')


def _row_to_message(row: sqlite3.Row) -> PeerMessage:
    return PeerMessage(
        id=str(row['message_id']),
        sender=PeerSender(
            id=str(row['sender_id']),
            handle=str(row['sender_handle']),
            workspace=str(row['sender_workspace']),
        ),
        recipient=str(row['recipient']),
        text=str(row['text']),
        sent_at=datetime.fromisoformat(str(row['sent_at'])),
        reply_to=None if row['reply_to'] is None else str(row['reply_to']),
        priority=row['priority'],
    )


def _check_claim(state: sqlite3.Row | None, run_id: str, claim_token: str | None) -> bool:
    if state is None or state['owner_run_id'] != run_id:
        return False
    expected = f'{state["owner_run_id"]}:{state["owner_epoch"]}'
    return claim_token == expected


@dataclass(kw_only=True)
class _SqliteEndpoint:
    network: SqlitePeerNetwork
    address: str

    async def list_peers(self) -> Sequence[PeerInfo]:
        return await run_sync(self.network._list_peers_sync, self.address)  # pyright: ignore[reportPrivateUsage]

    async def send(
        self, recipient: str, text: str, *, idempotency_key: str, reply_to: str | None = None
    ) -> PeerDelivery:
        return await run_sync(self.network._send_sync, self.address, recipient, text, idempotency_key, reply_to)  # pyright: ignore[reportPrivateUsage]

    async def take(self, run_id: str, *, read_key: str, limit: int | None = None) -> PeerMessageBatch:
        return await run_sync(self.network._take_sync, self.address, run_id, read_key, limit)  # pyright: ignore[reportPrivateUsage]

    async def acknowledge(self, run_id: str, message_ids: Sequence[str], *, claim_token: str | None = None) -> None:
        await run_sync(self.network._acknowledge_sync, self.address, run_id, list(message_ids), claim_token)  # pyright: ignore[reportPrivateUsage]

    async def release(self, run_id: str, *, claim_token: str | None = None) -> None:
        await run_sync(self.network._release_sync, self.address, run_id, claim_token)  # pyright: ignore[reportPrivateUsage]


class SqlitePeerNetwork:
    """Multi-process local `PeerNetwork` backed by a SQLite WAL database.

    Safe for concurrent processes on one machine (such as separate Pax CLI sessions). Creates a
    `0700` parent directory and `0600` database file (refusing a symlink path or parent directory, writable shared
    directories, a directory owned by a user other than the current one or root, a database path that is not a regular
    file, and a file another user owns), uses atomic `BEGIN IMMEDIATE` transactions, keyed take batches for crash
    recovery, monotonic epoch fencing on `acknowledge` and `release`, automatic `claim_ttl_seconds` claim reaping for
    crashed workers, and scrubs acknowledged message bodies while keeping a bounded dedup window (`max_pending * 4`
    recent IDs per recipient). Once an unregistered address is unclaimed and has no pending messages, its address row,
    batch rows, and acknowledged message rows are deleted so dynamic per-conversation addresses stay bounded on disk.

    Each open also checks that the path still names the same file once SQLite has opened it. This is a best-effort
    check: it can't catch every replacement. Put the database in a directory that only you can write to, under parent
    directories that no other user can change.

    `claim_ttl_seconds` defaults to `300.0` seconds (5 minutes) and is refreshed on `take()`. If a
    durable run suspends or a single active step (such as a slow tool call) runs for longer than
    `claim_ttl_seconds` while holding unacknowledged messages, another run can reap the claim and
    deliver those messages (at-least-once delivery), fencing out the first run's late
    `acknowledge`/`release`. Pass `claim_ttl_seconds=None` or a value larger than the maximum wait
    or step duration when runs can stay between `take()` calls longer than 5 minutes.
    """

    def __init__(
        self,
        path: Path | str,
        *,
        allow_discover: Callable[[str, str], bool] | None = None,
        allow_send: Callable[[str, str], bool] | None = None,
        claim_ttl_seconds: float | None = 300.0,
        max_pending: int = MAX_PENDING,
        max_message_bytes: int = MAX_MESSAGE_BYTES,
    ) -> None:
        if max_pending < 1 or max_message_bytes < 1:
            raise UserError('Network limits must be positive.')
        if claim_ttl_seconds is not None and claim_ttl_seconds <= 0:
            raise UserError('`claim_ttl_seconds` must be positive.')
        self._path = Path(path)
        self._allow_discover = allow_discover
        self._allow_send = allow_send
        self._claim_ttl_seconds = claim_ttl_seconds
        self._max_pending = max_pending
        self._max_message_bytes = max_message_bytes
        self._initialized = False
        self._init_lock = threading.Lock()

    def _ensure_initialized(self) -> None:
        if self._initialized:
            return
        with self._init_lock:
            if self._initialized:  # pragma: no cover
                return
            _ensure_private_file(self._path)
            conn = _connect(self._path, init_wal=True)
            try:
                version = int(conn.execute('PRAGMA user_version').fetchone()[0])
                if version > 1:
                    raise UserError(
                        f'Unsupported SqlitePeerNetwork schema version {version}; upgrade pydantic-ai-harness.'
                    )
                conn.executescript(_SCHEMA)
                _add_priority_column(conn)
                if version == 0:
                    conn.execute('PRAGMA user_version=1')
                _chmod_sidecars(self._path)
            finally:
                conn.close()
            self._initialized = True

    @contextmanager
    def _open_conn(self) -> Generator[sqlite3.Connection]:
        self._ensure_initialized()
        conn = _connect(self._path, init_wal=False)
        try:
            yield conn
        finally:
            conn.close()

    @contextmanager
    def _transaction(self) -> Generator[sqlite3.Connection]:
        with self._open_conn() as conn:
            conn.execute('BEGIN IMMEDIATE')
            try:
                yield conn
                conn.execute('COMMIT')
            except BaseException:
                conn.execute('ROLLBACK')
                raise

    @property
    def path(self) -> Path:
        return self._path

    def endpoint(self, address: str) -> PeerEndpoint:
        """Return a `PeerEndpoint` bound to `address`. Pure and non-blocking."""
        return _SqliteEndpoint(network=self, address=address)

    async def register(
        self,
        address: str,
        *,
        handle: str | None = None,
        title: str = '',
        workspace: str = '',
        branch: str = '',
        status: PeerStatus = 'idle',
        waiting_for: str = '',
        status_since: datetime | None = None,
        accepts_messages: bool = True,
    ) -> PeerEndpoint:
        """Register a discoverable peer at `address` and return its `PeerEndpoint`."""
        resolved_handle = address if handle is None else handle
        await run_sync(
            self._register_sync,
            address,
            resolved_handle,
            title,
            workspace,
            branch,
            status,
            waiting_for,
            status_since,
            accepts_messages,
        )
        return _SqliteEndpoint(network=self, address=address)

    def _register_sync(
        self,
        address: str,
        handle: str,
        title: str,
        workspace: str,
        branch: str,
        status: PeerStatus,
        waiting_for: str,
        status_since: datetime | None,
        accepting: bool,
    ) -> None:
        status_since_iso = None if status_since is None else status_since.isoformat()
        with self._transaction() as conn:
            existing = conn.execute(
                'SELECT registered FROM peer_addresses WHERE address = ?',
                (address,),
            ).fetchone()
            if existing is not None and int(existing['registered']):
                raise UserError(f'Peer address {address!r} is already registered.')
            conflict = conn.execute(
                'SELECT address FROM peer_addresses WHERE handle = ? AND registered = 1 AND address != ?',
                (handle, address),
            ).fetchone()
            if conflict is not None:
                raise UserError(f'Peer handle {handle!r} is already in use.')
            if existing is not None:
                conn.execute(
                    """
                    UPDATE peer_addresses
                    SET handle = ?, registered = 1, title = ?, workspace = ?, branch = ?,
                        status = ?, waiting_for = ?, status_since = ?, accepting = ?
                    WHERE address = ?
                    """,
                    (
                        handle,
                        title,
                        workspace,
                        branch,
                        status,
                        waiting_for,
                        status_since_iso,
                        1 if accepting else 0,
                        address,
                    ),
                )
            else:
                conn.execute(
                    """
                    INSERT INTO peer_addresses
                        (address, handle, registered, title, workspace, branch, status, waiting_for, status_since, accepting)
                    VALUES (?, ?, 1, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        address,
                        handle,
                        title,
                        workspace,
                        branch,
                        status,
                        waiting_for,
                        status_since_iso,
                        1 if accepting else 0,
                    ),
                )

    async def update(
        self,
        address: str,
        *,
        handle: str | _UnsetType = _UNSET,
        title: str | _UnsetType = _UNSET,
        workspace: str | _UnsetType = _UNSET,
        branch: str | _UnsetType = _UNSET,
        status: PeerStatus | _UnsetType = _UNSET,
        waiting_for: str | _UnsetType = _UNSET,
        status_since: datetime | None | _UnsetType = _UNSET,
        accepts_messages: bool | _UnsetType = _UNSET,
    ) -> None:
        """Update metadata or status for a registered peer without overwriting omitted fields."""
        await run_sync(
            self._update_sync,
            address,
            handle,
            title,
            workspace,
            branch,
            status,
            waiting_for,
            status_since,
            accepts_messages,
        )

    def _update_sync(
        self,
        address: str,
        handle: str | _UnsetType,
        title: str | _UnsetType,
        workspace: str | _UnsetType,
        branch: str | _UnsetType,
        status: PeerStatus | _UnsetType,
        waiting_for: str | _UnsetType,
        status_since: datetime | None | _UnsetType,
        accepting: bool | _UnsetType,
    ) -> None:
        with self._transaction() as conn:
            row = conn.execute(
                'SELECT * FROM peer_addresses WHERE address = ? AND registered = 1',
                (address,),
            ).fetchone()
            if row is None:
                raise LookupError(f'No peer {address!r}.')
            new_handle = _pick(str(row['handle']), handle)
            if new_handle != str(row['handle']):
                conflict = conn.execute(
                    'SELECT address FROM peer_addresses WHERE handle = ? AND registered = 1 AND address != ?',
                    (new_handle, address),
                ).fetchone()
                if conflict is not None:
                    raise UserError(f'Peer handle {new_handle!r} is already in use.')
            new_status_since = (
                row['status_since']
                if isinstance(status_since, _UnsetType)
                else (None if status_since is None else status_since.isoformat())
            )
            new_accepting = int(row['accepting']) if isinstance(accepting, _UnsetType) else int(accepting)
            conn.execute(
                """
                UPDATE peer_addresses
                SET handle = ?, title = ?, workspace = ?, branch = ?, status = ?,
                    waiting_for = ?, status_since = ?, accepting = ?
                WHERE address = ?
                """,
                (
                    new_handle,
                    _pick(str(row['title']), title),
                    _pick(str(row['workspace']), workspace),
                    _pick(str(row['branch']), branch),
                    _pick(str(row['status']), status),
                    _pick(str(row['waiting_for']), waiting_for),
                    new_status_since,
                    new_accepting,
                    address,
                ),
            )

    async def unregister(self, address: str) -> None:
        """Remove a peer from discovery and release any active claim on its mailbox."""
        await run_sync(self._unregister_sync, address)

    def _unregister_sync(self, address: str) -> None:
        with self._transaction() as conn:
            conn.execute(
                """
                UPDATE peer_addresses
                SET registered = 0, owner_run_id = NULL, claimed_at = NULL
                WHERE address = ?
                """,
                (address,),
            )
            conn.execute(
                'UPDATE peer_messages SET taken_by = NULL, taken_key = NULL WHERE recipient = ? AND acked_at IS NULL',
                (address,),
            )
            conn.execute('DELETE FROM peer_take_batches WHERE recipient = ?', (address,))
            self._prune_idle_unregistered_locked(conn, address)

    async def list_pending(self, address: str) -> list[PeerMessage]:
        """Undelivered messages waiting for `address`, oldest first."""
        return await run_sync(self._pending_sync, address)

    def _pending_sync(self, address: str) -> list[PeerMessage]:
        with self._open_conn() as conn:
            rows = conn.execute(
                'SELECT * FROM peer_messages WHERE recipient = ? AND acked_at IS NULL ORDER BY seq ASC',
                (address,),
            ).fetchall()
            return [_row_to_message(r) for r in rows]

    async def clear_pending(self, address: str) -> int:
        """Discard pending unacknowledged messages for `address` and return how many were removed."""
        return await run_sync(self._clear_sync, address)

    def _prune_acked_locked(self, conn: sqlite3.Connection, address: str) -> None:
        conn.execute(
            """
            DELETE FROM peer_messages
            WHERE recipient = ? AND acked_at IS NOT NULL
              AND seq NOT IN (
                  SELECT seq FROM peer_messages
                  WHERE recipient = ? AND acked_at IS NOT NULL
                  ORDER BY seq DESC
                  LIMIT ?
              )
            """,
            (address, address, self._max_pending * 4),
        )

    def _prune_idle_unregistered_locked(self, conn: sqlite3.Connection, address: str) -> None:
        row = conn.execute(
            'SELECT registered, owner_run_id FROM peer_addresses WHERE address = ?',
            (address,),
        ).fetchone()
        if row is None or int(row['registered']) or row['owner_run_id'] is not None:
            return
        pending = conn.execute(
            'SELECT 1 FROM peer_messages WHERE recipient = ? AND acked_at IS NULL LIMIT 1',
            (address,),
        ).fetchone()
        if pending is not None:
            return
        conn.execute('DELETE FROM peer_take_batches WHERE recipient = ?', (address,))
        conn.execute('DELETE FROM peer_messages WHERE recipient = ?', (address,))
        conn.execute('DELETE FROM peer_addresses WHERE address = ?', (address,))

    def _clear_sync(self, address: str) -> int:
        now = datetime.now(UTC).isoformat()
        with self._transaction() as conn:
            cur = conn.execute(
                """
                UPDATE peer_messages
                SET acked_at = ?, text = '', taken_by = NULL, taken_key = NULL
                WHERE recipient = ? AND acked_at IS NULL
                """,
                (now, address),
            )
            self._prune_acked_locked(conn, address)
            self._prune_idle_unregistered_locked(conn, address)
            return cur.rowcount

    async def deliver(
        self,
        *,
        sender: PeerSender,
        recipient: str,
        text: str,
        idempotency_key: str,
        reply_to: str | None = None,
        priority: PendingMessagePriority = 'asap',
    ) -> PeerDelivery:
        """Deliver a host-authenticated message (e.g. from Slack, a webhook, or CLI) to `recipient`.

        Creates a non-discoverable mailbox row if `recipient` is not yet registered, so a host
        can queue messages before the recipient's first run without exposing unregistered addresses
        in `list_peers`.
        """
        return await run_sync(self._deliver_sync, sender, recipient, text, idempotency_key, reply_to, priority)

    def _deliver_sync(
        self,
        sender: PeerSender,
        recipient: str,
        text: str,
        key: str,
        reply_to: str | None,
        priority: PendingMessagePriority,
    ) -> PeerDelivery:
        msg_id = _message_id(sender.id, key)
        sent_at = datetime.now(UTC).isoformat()
        with self._transaction() as conn:
            conn.execute(
                'INSERT OR IGNORE INTO peer_addresses (address, handle, registered) VALUES (?, ?, 0)',
                (recipient, recipient),
            )
            delivery = self._insert_message_locked(
                conn,
                recipient=recipient,
                msg_id=msg_id,
                sender=sender,
                text=text,
                sent_at=sent_at,
                reply_to=reply_to,
                priority=priority,
            )
            if delivery.status == 'refused':
                self._prune_idle_unregistered_locked(conn, recipient)
            return delivery

    def _insert_message_locked(
        self,
        conn: sqlite3.Connection,
        *,
        recipient: str,
        msg_id: str,
        sender: PeerSender,
        text: str,
        sent_at: str,
        reply_to: str | None,
        priority: PendingMessagePriority = 'asap',
    ) -> PeerDelivery:
        state = conn.execute(
            'SELECT accepting, owner_run_id FROM peer_addresses WHERE address = ?',
            (recipient,),
        ).fetchone()
        assert state is not None
        pending_count = int(
            conn.execute(
                'SELECT COUNT(*) FROM peer_messages WHERE recipient = ? AND acked_at IS NULL',
                (recipient,),
            ).fetchone()[0]
        )
        existing = conn.execute(
            'SELECT acked_at FROM peer_messages WHERE recipient = ? AND message_id = ?',
            (recipient, msg_id),
        ).fetchone()
        if existing is not None:
            if existing['acked_at'] is not None:
                return PeerDelivery(message_id=msg_id, status='delivered', pending=pending_count)
            return PeerDelivery(
                message_id=msg_id,
                status='delivered' if state['owner_run_id'] is not None else 'queued',
                pending=pending_count,
            )
        if not state['accepting']:
            return PeerDelivery(
                message_id=msg_id, status='refused', reason='does not accept messages', pending=pending_count
            )
        if len(text.encode('utf-8')) > self._max_message_bytes:
            return PeerDelivery(message_id=msg_id, status='refused', reason='too long', pending=pending_count)
        if pending_count >= self._max_pending:
            return PeerDelivery(message_id=msg_id, status='refused', reason='inbox full', pending=pending_count)

        conn.execute(
            """
            INSERT INTO peer_messages
                (recipient, message_id, sender_id, sender_handle, sender_workspace, text, sent_at, reply_to, priority)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (recipient, msg_id, sender.id, sender.handle, sender.workspace, text, sent_at, reply_to, priority),
        )
        status = 'delivered' if state['owner_run_id'] is not None else 'queued'
        return PeerDelivery(message_id=msg_id, status=status, pending=pending_count + 1)

    def _list_peers_sync(self, address: str) -> list[PeerInfo]:
        with self._open_conn() as conn:
            rows = conn.execute(
                """
                SELECT a.address, a.handle, a.title, a.workspace, a.branch, a.status,
                       a.waiting_for, a.status_since, a.accepting, a.owner_run_id,
                       (SELECT COUNT(*) FROM peer_messages m
                        WHERE m.recipient = a.address AND m.acked_at IS NULL) AS pending_count
                FROM peer_addresses a
                WHERE a.registered = 1 AND a.address != ?
                ORDER BY a.address ASC
                """,
                (address,),
            ).fetchall()
            peers: list[PeerInfo] = []
            for row in rows:
                peer_addr = str(row['address'])
                if self._allow_discover is not None and not self._allow_discover(address, peer_addr):
                    continue
                stored_status = str(row['status'])
                if stored_status == 'waiting':
                    effective_status: PeerStatus = 'waiting'
                elif stored_status == 'running' or row['owner_run_id'] is not None:
                    effective_status = 'running'
                else:
                    effective_status = 'idle'
                status_since = None if row['status_since'] is None else datetime.fromisoformat(str(row['status_since']))
                peers.append(
                    PeerInfo(
                        id=peer_addr,
                        handle=str(row['handle']),
                        title=str(row['title']),
                        workspace=str(row['workspace']),
                        branch=str(row['branch']),
                        status=effective_status,
                        waiting_for=str(row['waiting_for']),
                        status_since=status_since,
                        pending=int(row['pending_count']),
                        accepts_messages=bool(row['accepting']),
                    )
                )
            return peers

    def _send_sync(
        self, sender_address: str, recipient: str, text: str, key: str, reply_to: str | None
    ) -> PeerDelivery:
        # Check authorization BEFORE querying the DB so unauthorized senders cannot probe existence or queue depth.
        if self._allow_send is not None and not self._allow_send(sender_address, recipient):
            return PeerDelivery(
                message_id='',
                status='refused',
                reason='not authorized to message this peer',
                pending=0,
            )
        with self._transaction() as conn:
            target = conn.execute(
                'SELECT address FROM peer_addresses WHERE address = ? AND registered = 1',
                (recipient,),
            ).fetchone()
            if target is None:
                raise LookupError(f'No peer {recipient!r}.')
            me = conn.execute(
                'SELECT address, handle, workspace FROM peer_addresses WHERE address = ?',
                (sender_address,),
            ).fetchone()
            sender = PeerSender(
                id=sender_address,
                handle=str(me['handle']) if me is not None else sender_address,
                workspace=str(me['workspace']) if me is not None else '',
            )
            msg_id = _message_id(sender.id, key)
            return self._insert_message_locked(
                conn,
                recipient=recipient,
                msg_id=msg_id,
                sender=sender,
                text=text,
                sent_at=datetime.now(UTC).isoformat(),
                reply_to=reply_to,
            )

    def _acquire_claim_locked(self, conn: sqlite3.Connection, address: str, run_id: str, now: float) -> str | None:
        conn.execute(
            'INSERT OR IGNORE INTO peer_addresses (address, handle, registered) VALUES (?, ?, 0)',
            (address, address),
        )
        state = conn.execute(
            'SELECT owner_run_id, owner_epoch, claimed_at FROM peer_addresses WHERE address = ?',
            (address,),
        ).fetchone()
        owner = state['owner_run_id']
        epoch = int(state['owner_epoch'])
        claimed_at = state['claimed_at']

        if owner is not None and owner != run_id:
            expired = (
                self._claim_ttl_seconds is not None
                and claimed_at is not None
                and (now - float(claimed_at)) >= self._claim_ttl_seconds
            )
            if not expired:
                return None
            # Reap stale claim from crashed worker and fence zombie with a new epoch.
            conn.execute(
                'UPDATE peer_messages SET taken_by = NULL, taken_key = NULL WHERE recipient = ? AND acked_at IS NULL',
                (address,),
            )
            conn.execute('DELETE FROM peer_take_batches WHERE recipient = ?', (address,))
            owner = None

        if owner is None:
            conn.execute(
                """
                INSERT INTO peer_counters (name, value) VALUES ('epoch', 1)
                ON CONFLICT(name) DO UPDATE SET value = value + 1
                """
            )
            epoch = int(conn.execute("SELECT value FROM peer_counters WHERE name = 'epoch'").fetchone()[0])
            conn.execute(
                'UPDATE peer_addresses SET owner_run_id = ?, owner_epoch = ?, claimed_at = ? WHERE address = ?',
                (run_id, epoch, now, address),
            )
        else:
            conn.execute('UPDATE peer_addresses SET claimed_at = ? WHERE address = ?', (now, address))
        return f'{run_id}:{epoch}'

    def _take_sync(self, address: str, run_id: str, read_key: str, limit: int | None) -> PeerMessageBatch:
        with self._transaction() as conn:
            # Sample the claim timestamp AFTER acquiring the write lock so lock contention never pre-ages the TTL.
            now = _wall_time()
            token = self._acquire_claim_locked(conn, address, run_id, now)
            if token is None:
                return PeerMessageBatch(messages=(), claim_token=None)
            existing = conn.execute(
                'SELECT message_ids_json FROM peer_take_batches WHERE recipient = ? AND run_id = ? AND read_key = ?',
                (address, run_id, read_key),
            ).fetchone()
            if existing is not None:
                ids: list[str] = json.loads(str(existing['message_ids_json']))
                messages = self._load_unacked_batch(conn, address, ids)
            else:
                messages = self._claim_new_batch(conn, address, run_id, read_key, limit)
            return PeerMessageBatch(messages=tuple(messages), claim_token=token)

    @staticmethod
    def _load_unacked_batch(conn: sqlite3.Connection, address: str, ids: list[str]) -> list[PeerMessage]:
        if not ids:
            return []
        placeholders = ','.join('?' for _ in ids)
        rows = conn.execute(
            f'SELECT * FROM peer_messages WHERE recipient = ? AND acked_at IS NULL AND message_id IN ({placeholders})',
            [address, *ids],
        ).fetchall()
        by_id = {str(r['message_id']): _row_to_message(r) for r in rows}
        return [by_id[mid] for mid in ids if mid in by_id]

    @staticmethod
    def _claim_new_batch(
        conn: sqlite3.Connection, address: str, run_id: str, read_key: str, limit: int | None
    ) -> list[PeerMessage]:
        if limit is None:
            rows = conn.execute(
                'SELECT * FROM peer_messages WHERE recipient = ? AND acked_at IS NULL AND taken_by IS NULL ORDER BY seq ASC',
                (address,),
            ).fetchall()
        else:
            rows = conn.execute(
                'SELECT * FROM peer_messages WHERE recipient = ? AND acked_at IS NULL AND taken_by IS NULL ORDER BY seq ASC LIMIT ?',
                (address, limit),
            ).fetchall()
        messages = [_row_to_message(r) for r in rows]
        ids = [m.id for m in messages]
        if ids:
            placeholders = ','.join('?' for _ in ids)
            conn.execute(
                f'UPDATE peer_messages SET taken_by = ?, taken_key = ? WHERE recipient = ? AND message_id IN ({placeholders})',
                [run_id, read_key, address, *ids],
            )
        conn.execute(
            """
            INSERT INTO peer_take_batches (recipient, run_id, read_key, message_ids_json, created_at)
            VALUES (?, ?, ?, ?, ?)
            """,
            (
                address,
                run_id,
                read_key,
                json.dumps(ids),
                datetime.now(UTC).isoformat(),
            ),
        )
        return messages

    def _acknowledge_sync(self, address: str, run_id: str, message_ids: list[str], claim_token: str | None) -> None:
        if not message_ids:
            return
        with self._transaction() as conn:
            state = conn.execute(
                'SELECT owner_run_id, owner_epoch FROM peer_addresses WHERE address = ?',
                (address,),
            ).fetchone()
            if not _check_claim(state, run_id, claim_token):
                return
            placeholders = ','.join('?' for _ in message_ids)
            # Scrub acknowledged message text while keeping a bounded dedup window of recent IDs.
            conn.execute(
                f"""
                UPDATE peer_messages SET acked_at = ?, text = ''
                WHERE recipient = ? AND message_id IN ({placeholders}) AND acked_at IS NULL
                """,
                [datetime.now(UTC).isoformat(), address, *message_ids],
            )
            self._prune_acked_locked(conn, address)

    def _release_sync(self, address: str, run_id: str, claim_token: str | None) -> None:
        with self._transaction() as conn:
            state = conn.execute(
                'SELECT owner_run_id, owner_epoch FROM peer_addresses WHERE address = ?',
                (address,),
            ).fetchone()
            if not _check_claim(state, run_id, claim_token):
                return
            conn.execute(
                'UPDATE peer_messages SET taken_by = NULL, taken_key = NULL WHERE recipient = ? AND taken_by = ? AND acked_at IS NULL',
                (address, run_id),
            )
            conn.execute(
                'DELETE FROM peer_take_batches WHERE recipient = ? AND run_id = ?',
                (address, run_id),
            )
            conn.execute(
                'UPDATE peer_addresses SET owner_run_id = NULL, claimed_at = NULL WHERE address = ?',
                (address,),
            )
            self._prune_idle_unregistered_locked(conn, address)
