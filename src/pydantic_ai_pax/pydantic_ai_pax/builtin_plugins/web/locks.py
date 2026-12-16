"""Locks by key, each kept only while a task holds or awaits it."""

from collections import Counter
from collections.abc import AsyncGenerator, Hashable
from contextlib import asynccontextmanager
from typing import Generic, TypeVar

from anyio import Lock

K = TypeVar('K', bound=Hashable)


class KeyedLocks(Generic[K]):
    """One `Lock` per key while in use, so the map never outgrows its users and none is replaced while awaited."""

    def __init__(self) -> None:
        self._locks: dict[K, Lock] = {}
        self._users: Counter[K] = Counter()

    def __len__(self) -> int:
        return len(self._locks)

    def __contains__(self, key: object) -> bool:
        """Whether a task holds or awaits `key`'s lock."""
        return key in self._locks

    @asynccontextmanager
    async def hold(self, key: K) -> AsyncGenerator[None]:
        lock = self._locks.setdefault(key, Lock())
        self._users[key] += 1
        try:
            async with lock:
                yield
        finally:
            self._users[key] -= 1
            if not self._users[key]:
                del self._users[key], self._locks[key]
