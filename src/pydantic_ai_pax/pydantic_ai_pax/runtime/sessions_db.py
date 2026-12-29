"""Short-lived connections to `sessions.db` for the per-conversation stores beside the saved history."""

from __future__ import annotations

import sqlite3
from collections.abc import Generator
from contextlib import contextmanager
from pathlib import Path

from pydantic_ai_harness.step_persistence._helpers import ensure_private_file


def is_lock_error(exc: sqlite3.OperationalError) -> bool:
    """Whether `exc` is SQLite reporting lock contention (`SQLITE_BUSY` or `SQLITE_LOCKED`)."""
    # One raised by hand rather than by SQLite carries no code; it is no lock either.
    code = getattr(exc, 'sqlite_errorcode', None)
    return code is not None and code & 0xFF in (sqlite3.SQLITE_BUSY, sqlite3.SQLITE_LOCKED)


class SessionsDb:
    """Short-lived `sessions.db` connection with lazy table creation, shared by the per-conversation stores."""

    def __init__(self, database: Path, *, create: bool) -> None:
        self.database = database
        self.create = create

    @contextmanager
    def connection(self, create_table: str) -> Generator[sqlite3.Connection | None]:
        if not self.create and not self.database.exists():
            yield None
            return
        if self.create:
            ensure_private_file(self.database)
        conn = sqlite3.connect(self.database, timeout=10)
        try:
            if self.create:
                conn.execute('PRAGMA journal_mode=WAL')
                conn.execute(create_table)
            with conn:
                yield conn
        finally:
            conn.close()

    @staticmethod
    def has_table(conn: sqlite3.Connection, name: str) -> bool:
        return (
            conn.execute("SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = ?", (name,)).fetchone()
            is not None
        )
