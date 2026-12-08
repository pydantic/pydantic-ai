"""The lowest trust each `/sandbox` sandbox ran with, saved in `sessions.db` beside the history but not in it.

Rewinding past the run that recorded a trust can't remove it there, and it only ever goes down.
"""

from __future__ import annotations

import logging
import sqlite3
from contextlib import closing
from pathlib import Path

from anyio.to_thread import run_sync

from pydantic_ai.messages import Authority
from pydantic_ai.workspaces import WorkspaceRef
from pydantic_ai_harness.step_persistence._helpers import ensure_private_file

TRUST_ORDER: tuple[Authority, ...] = ('none', 'user', 'operator')
"""The authority levels, least trusted first."""

logger = logging.getLogger(__name__)


class SandboxTrustStore:
    """Each sandbox's saved trust, read and lowered one sandbox at a time, off the event loop.

    The file and table are only made by the first lowering. A database that fails, as when locked by another Pax
    process past the timeout, read-only or corrupt, is logged and reads as `'none'`, so trust fails closed.
    """

    def __init__(self, database: Path) -> None:
        self.database = database

    async def lower(self, ref: WorkspaceRef, level: Authority = 'operator') -> Authority:
        """Lower `ref`'s saved trust to `level`, and return what is saved; `'operator'`, the top, only reads."""
        return await run_sync(self._lower, ref, level)

    def _lower(self, ref: WorkspaceRef, level: Authority) -> Authority:
        write = level != 'operator'
        if not write and not self.database.exists():
            return 'operator'
        try:
            if write:
                ensure_private_file(self.database)
            with closing(sqlite3.connect(self.database, timeout=5)) as connection, connection:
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
                elif not connection.execute(
                    "SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = 'pax_sandbox_trust'"
                ).fetchone():
                    return 'operator'
                row: tuple[int] | None = connection.execute(
                    'SELECT level FROM pax_sandbox_trust WHERE provider = ? AND id = ?', (ref.provider, ref.id)
                ).fetchone()
        except (OSError, sqlite3.Error):
            logger.warning(
                'Could not read the saved sandbox trust in %s; holding it to none', self.database, exc_info=True
            )
            return 'none'
        return 'operator' if row is None else TRUST_ORDER[row[0]]
