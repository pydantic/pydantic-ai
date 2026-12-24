"""The conversation search index over Pax's `sessions.db`, which a `PaxProcess` holds for every session it runs."""

from __future__ import annotations

import asyncio
import logging
import sys
from collections.abc import Awaitable, Callable, Generator
from contextlib import contextmanager
from pathlib import Path

import anyio

from pydantic_ai.exceptions import UserError
from pydantic_ai_harness.conversation_search import SqliteIndexedHistorySource
from pydantic_ai_harness.step_persistence import SqliteStepStore

_INDEX_RETRY_SECONDS = 60.0
"""How long a process waits before building the search index again after a failure, or while another builds it."""

_WARMUP_QUERY = 'index'
"""Any word: a search with `limit=0` only brings the index up to date."""

_logger = logging.getLogger(__name__)


class SearchIndex:
    """The FTS5 search index in a `sessions.db`, which one background task per process brings up to date.

    Building it reads every stored message once, which takes minutes on a large database, so a search of every
    conversation scans its fallback until it is `ready`; a search of one conversation asks `source` right away, which
    indexes that conversation's changed runs first. The index commits each run as it goes, so a build that is cut
    short resumes, and a lock file beside the database lets one Pax process build it while the others wait for it.
    Every session in the process shares the build, so it runs until the last session that started it stops it.

    Before competing for that lock, the build warms each started session's own repository (its `scope`), so
    repository recall uses the index for those conversations (`scope_warmed`) while the full build still runs, in
    this process or another. A scoped warm-up that is cancelled or fails leaves its scope unready for a later retry.
    """

    def __init__(self, database: Path) -> None:
        self.database = database
        # A plain store on the same file: `SqliteIndexedHistorySource` takes no subclass, and `SessionStepStore`
        # only changes how writes fail, not what a run's history holds.
        self.source = SqliteIndexedHistorySource(SqliteStepStore(database=database))
        self.ready = False
        self._task: asyncio.Task[None] | None = None
        # Keyed by `id`, holding the owner so its id is not reused while it is here.
        self._owners: dict[int, object] = {}
        # Each owner's repository conversations, warmed before the lock; keyed by owner `id`.
        self._scopes: dict[int, Callable[[], Awaitable[set[str]]]] = {}
        # The conversations a completed scoped warm-up has indexed, so recall uses the index for them.
        self._warmed: set[str] = set()

    def start(self, owner: object, *, scope: Callable[[], Awaitable[set[str]]] | None = None) -> None:
        """Start bringing the index up to date in the background for `owner`, unless it is or that already runs.

        `scope`, when given, lists `owner`'s repository conversations; they are indexed first, before this process
        competes for the database-wide build lock, so repository recall uses the index for them while the full
        build still runs here or in another process.
        """
        self._owners[id(owner)] = owner
        if scope is not None:
            self._scopes[id(owner)] = scope
        if self.ready or (self._task is not None and not self._task.done()):
            return
        self._task = asyncio.get_running_loop().create_task(self._build(), name='pax-search-index')

    def scope_warmed(self, conversation_ids: set[str]) -> bool:
        """Whether a scoped warm-up has indexed every one of `conversation_ids` (an empty scope is trivially warm).

        An empty scope is warm but never a global search: recall still passes those ids to the index, which then
        searches only them.
        """
        return conversation_ids <= self._warmed

    async def wait(self) -> None:
        """Wait for the build `start` began, if any, to finish."""
        if self._task is not None:
            await asyncio.shield(self._task)

    async def stop(self, owner: object) -> None:
        """Let `owner` go, cancelling a build in progress once no owner is left; what it committed stays."""
        if self._owners.pop(id(owner), None) is None:
            return
        self._scopes.pop(id(owner), None)
        if self._owners:
            return
        task, self._task = self._task, None
        if task is not None:
            task.cancel()
            await asyncio.wait((task,))

    async def _build(self) -> None:
        while True:
            try:
                await self._warm_scopes()
                with _build_lock(self.database) as held:
                    if held:
                        await self.source.search(
                            _WARMUP_QUERY, conversation_id=None, run_id=None, limit=0, context_lines=0
                        )
                        self.ready = True
                        return
            except Exception:
                _logger.warning('Building the conversation search index failed; retrying later', exc_info=True)
            await anyio.sleep(_INDEX_RETRY_SECONDS)

    async def _warm_scopes(self) -> None:
        """Index each registered scope's conversations before the build lock, newest first, so repository recall
        uses the index for them while the full build runs.

        A completed scope's ids join `_warmed`. A warm-up that is cancelled or fails leaves its scope unready, for
        a later retry: `_warmed` grows only once a scope's search returns. A failure is logged rather than raised, so
        a scope that keeps failing doesn't hold up the full build. An empty scope needs no search.
        """
        for scope in list(self._scopes.values()):
            try:
                ids = await scope()
                if ids <= self._warmed:
                    continue
                await self.source.search(
                    _WARMUP_QUERY, conversation_id=None, run_id=None, limit=0, context_lines=0, conversation_ids=ids
                )
            except Exception:
                _logger.warning("Indexing this repository's conversations failed; retrying later", exc_info=True)
                continue
            self._warmed |= ids


def open_search_index(database: Path) -> SearchIndex | None:
    """A search index over `database`, or `None` when this Python's SQLite lacks FTS5.

    `PaxProcess` opens one for its `sessions.db`, which every session it runs shares.
    """
    try:
        return SearchIndex(database)
    except UserError:
        # Recall then keeps scanning the repository's sessions.
        return None


@contextmanager
def _build_lock(database: Path) -> Generator[bool]:
    """Hold the lock file beside `database` without waiting, yielding whether this process got it."""
    if sys.platform == 'win32':  # pragma: no cover -- `fcntl` is POSIX only; Windows builds without the lock.
        yield True
        return
    import fcntl

    with database.with_name(f'{database.name}.search-index.lock').open('a') as file:
        try:
            fcntl.flock(file, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            yield False
            return
        try:
            yield True
        finally:
            fcntl.flock(file, fcntl.LOCK_UN)
