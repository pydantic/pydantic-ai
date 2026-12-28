"""Turn-taking for calls that share a caller's `sqlite3.Connection`, whichever store makes them."""

from __future__ import annotations

import sqlite3
import threading
from types import TracebackType
from weakref import WeakValueDictionary


class ConnectionTurns:
    """The lock of one connection, held by one store call at a time."""

    def __init__(self, connection: sqlite3.Connection) -> None:
        # A strong reference, so the connection's `id()` isn't reused while this object lives.
        self.connection = connection
        # Reentrant, so a call made from inside another on the same thread doesn't wait for itself.
        self._lock = threading.RLock()

    def __enter__(self) -> None:
        self._lock.acquire()

    def __exit__(
        self, exc_type: type[BaseException] | None, exc: BaseException | None, traceback: TracebackType | None
    ) -> None:
        self._lock.release()


# Entries go away with the last store that holds them.
_turns: WeakValueDictionary[int, ConnectionTurns] = WeakValueDictionary()
_turns_lock = threading.Lock()


def connection_turns(connection: sqlite3.Connection) -> ConnectionTurns:
    """The turns of `connection`, the same object for as long as any caller holds it."""
    with _turns_lock:
        turns = _turns.get(id(connection))
        if turns is None or turns.connection is not connection:
            turns = _turns[id(connection)] = ConnectionTurns(connection)
        return turns
