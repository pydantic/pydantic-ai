"""The lowest trust each `/workspace` sandbox ran with, saved in `sessions.db` beside the history but not in it.

Rewinding past the run that recorded a trust can't remove it there, and it only ever goes down.
"""

from __future__ import annotations

import sqlite3
from contextlib import closing
from pathlib import Path

from anyio.to_thread import run_sync

from pydantic_ai.exceptions import UserError
from pydantic_ai.messages import Authority
from pydantic_ai.workspaces import WorkspaceRef
from pydantic_ai_harness.step_persistence._helpers import ensure_private_file

TRUST_ORDER: tuple[Authority, ...] = ('none', 'user', 'operator')
"""The authority levels, least trusted first."""


class SandboxTrustStore:
    """Each sandbox's saved trust, read and lowered one sandbox at a time, off the event loop.

    The file and table are only made by the first lowering. A database that fails, as when locked by another Pax
    process past the timeout, read-only or corrupt, raises `UserError`: the run it is for stops, as its trust can't be
    known or kept where a rewind can't remove it.
    """

    def __init__(self, database: Path) -> None:
        self.database = database

    async def lower(self, ref: WorkspaceRef, level: Authority) -> Authority:
        """Lower `ref`'s saved trust to `level`, and return what is saved; `'operator'`, the top, only reads."""
        return await run_sync(self._lower, ref, level)

    async def forget(self, ref: WorkspaceRef) -> None:
        """Delete `ref`'s saved trust, as once its sandbox is deleted."""
        await run_sync(self._forget, ref)

    def _forget(self, ref: WorkspaceRef) -> None:
        if not self.database.exists():
            return
        try:
            with closing(sqlite3.connect(self.database, timeout=30)) as connection, connection:
                if _has_table(connection):
                    connection.execute(
                        'DELETE FROM pax_sandbox_trust WHERE provider = ? AND id = ?', (ref.provider, ref.id)
                    )
        except (OSError, sqlite3.Error) as exc:
            raise UserError(f"Could not delete this sandbox's trust in {self.database}: {exc}") from exc

    def _lower(self, ref: WorkspaceRef, level: Authority) -> Authority:
        write = level != 'operator'
        if not write and not self.database.exists():
            return 'operator'
        try:
            if write:
                ensure_private_file(self.database)
            with closing(sqlite3.connect(self.database, timeout=30)) as connection, connection:
                if write:
                    connection.execute(
                        'CREATE TABLE IF NOT EXISTS pax_sandbox_trust '
                        '(provider TEXT NOT NULL, id TEXT NOT NULL, level INTEGER NOT NULL, PRIMARY KEY (provider, id))'
                    )
                    connection.execute(
                        'INSERT INTO pax_sandbox_trust VALUES (?, ?, ?) '
                        'ON CONFLICT DO UPDATE SET level = min(level, excluded.level)',
                        (ref.provider, ref.id, TRUST_ORDER.index(level)),
                    )
                elif not _has_table(connection):
                    return 'operator'
                row: tuple[object] | None = connection.execute(
                    'SELECT level FROM pax_sandbox_trust WHERE provider = ? AND id = ?', (ref.provider, ref.id)
                ).fetchone()
        except (OSError, sqlite3.Error) as exc:
            raise UserError(f"Could not read or save this sandbox's trust in {self.database}: {exc}") from exc
        if row is None:
            return 'operator'
        if not isinstance(row[0], int) or not 0 <= row[0] < len(TRUST_ORDER):
            raise UserError(f"This sandbox's saved trust in {self.database} is not a trust level: {row[0]!r}")
        return TRUST_ORDER[row[0]]


def _has_table(connection: sqlite3.Connection) -> bool:
    return (
        connection.execute("SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = 'pax_sandbox_trust'").fetchone()
        is not None
    )
