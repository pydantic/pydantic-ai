"""Session recall for `CoderPlugin` over Harness `ConversationSearch`.

Every saved session through the step store's search index, and this repository's by scanning until it is built.
"""

from __future__ import annotations

import asyncio
import logging
import sys
from collections.abc import Awaitable, Callable, Generator, Mapping, Sequence
from contextlib import contextmanager
from datetime import UTC, datetime, timedelta
from pathlib import Path

import anyio
from anyio import to_thread

from pydantic_ai.capabilities import AgentCapability, Capability
from pydantic_ai.exceptions import UserError
from pydantic_ai.messages import ModelMessage
from pydantic_ai_harness._history_bm25 import Bm25Params
from pydantic_ai_harness.conversation_search import (
    ConversationSearch,
    HistoryMatch,
    HistoryMatches,
    HistorySource,
    SnapshotHistorySource,
    SnapshotStore,
    SqliteIndexedHistorySource,
)
from pydantic_ai_harness.conversation_search._source import (
    delta_keys,
    inherited_count,
    part_hashes,
    without_compaction_artifacts,
)
from pydantic_ai_harness.conversation_search._toolset import (
    DEFAULT_BM25_B,
    DEFAULT_BM25_K1,
    DEFAULT_MAX_SCANNED_MESSAGES,
    newest_sections,
    rank_windows,
)
from pydantic_ai_harness.step_persistence import RunRecord, SqliteStepStore
from pydantic_ai_harness.step_persistence.conversations import ConversationSummary
from pydantic_ai_pax.plugins import DepsT, PluginHost, SessionCatalog
from pydantic_ai_pax.runtime.imported_sessions import held_with
from pydantic_ai_pax.runtime.session import SessionStepStore
from pydantic_ai_pax.runtime.workspace_trust import RepositoryGitDirs, TrustScope, repository_git_dirs, trust_scope

_SCAN_LIMIT = 5000
"""Maximum saved sessions read from the conversation store before scoping to the current repository."""

_MAX_REPO_SESSIONS = 25
"""Maximum newest repository sessions included in one recall scan; the current conversation is always kept."""

_CACHE_MAX_MESSAGES = 2_000
"""Maximum messages held in each of the step-run and saved-session history caches; histories past it reload."""

_SESSION_RUN_PREFIX = 'session:'
"""Synthetic `run_id` prefix for saved conversations supplementing step-store snapshots."""

_ConvCacheKey = tuple[int, datetime, str, str | None]
_StepCacheEntry = tuple[_ConvCacheKey | None, list[ModelMessage]]
_SavedCacheEntry = tuple[_ConvCacheKey, list[ModelMessage]]
_StepRunSpec = tuple[bool, _ConvCacheKey | None]

_INDEX_RETRY_SECONDS = 60.0
"""How long a process waits before building the search index again after a failure, or while another builds it."""

_INDEX_OVERFETCH = 3
"""How many times `limit` matches to ask the index for when some conversations are filtered out after ranking,
and how many times more to ask for again while too few of them are allowed."""

_INDEX_FETCH_ROUNDS = 4
"""Most requests one filtered search makes to the index before returning the allowed matches it has."""

_WARMUP_QUERY = 'index'
"""Any word: a search with `limit=0` only brings the index up to date."""

_logger = logging.getLogger(__name__)

REPO_RECALL_INSTRUCTIONS = (
    'A `search_conversation_history` tool searches earlier turns of this conversation '
    '(including messages dropped by context compaction) and earlier saved sessions: all of them '
    'once its search index is built, and until then those in this repository and its worktrees. '
    'Reach for it when the current context lacks a prior decision, failed attempt, file path, or detail.'
)


def _removed_checkout_allowed(
    workspace: Path, checkout_root: Path, *, current_key: Path, worktree_roots: frozenset[Path]
) -> bool:
    """Whether a deleted checkout root is verifiably owned by `current_key`'s repository.

    Accepts the main checkout itself, Pax's own `<repo>/.worktrees/<name>` checkouts, and roots
    still listed in `common_git/worktrees/*/gitdir`, as long as `workspace` sat inside `checkout_root`.
    Arbitrary paths outside the repository fail closed so a deleted folder that carried a forged
    `.git` pointer cannot join this repository's recall.
    """
    return workspace.resolve().is_relative_to(checkout_root) and (
        checkout_root == current_key
        or checkout_root.parent == current_key / '.worktrees'
        or checkout_root in worktree_roots
    )


def _live_scope_info(workspace: Path) -> tuple[TrustScope, Path | None] | None:
    if not workspace.exists():
        return None
    scope = trust_scope(workspace)
    return scope, repository_git_dirs(scope).common_git


def _in_scope(
    entry: ConversationSummary,
    *,
    current: TrustScope,
    git_dirs: RepositoryGitDirs,
    cache: dict[str, tuple[TrustScope, Path | None] | None],
) -> bool:
    """Whether `entry` belongs to `current`'s repository (including verified worktrees) or directory."""
    workspace = Path(entry.workspace)
    if not workspace.is_absolute():
        return False
    # Check persisted checkout metadata before trusting the live filesystem, so a nested repo whose
    # `.git` was later removed cannot inherit the parent repository's scope (including in submodules
    # and bare-repo worktrees). Unverified/broken `.git` layouts fail closed on checkout entries.
    if entry.checkout is not None and (
        git_dirs.repository is None or Path(entry.checkout.repository).resolve() != git_dirs.repository
    ):
        return False
    if entry.workspace not in cache:
        cache[entry.workspace] = _live_scope_info(workspace)
    live = cache[entry.workspace]
    if live is not None:
        entry_scope, entry_common_git = live
        if entry_scope.repository != current.repository:
            return False
        return entry_scope.key == current.key or (
            git_dirs.common_git is not None and entry_common_git == git_dirs.common_git
        )
    if entry.checkout is not None and git_dirs.common_git is not None:
        return _removed_checkout_allowed(
            workspace,
            Path(entry.checkout.root).resolve(),
            current_key=current.key,
            worktree_roots=git_dirs.worktree_roots,
        )
    return not current.repository and workspace.resolve() == current.key


def _repo_summaries(entries: Sequence[ConversationSummary], workspace: Path) -> list[ConversationSummary]:
    """The entries in `workspace`'s repository or directory, preserving `entries` order."""
    current = trust_scope(workspace)
    git_dirs = repository_git_dirs(current)
    cache: dict[str, tuple[TrustScope, Path | None] | None] = {}
    return [entry for entry in entries if _in_scope(entry, current=current, git_dirs=git_dirs, cache=cache)]


def _utc(timestamp: datetime) -> datetime:
    return timestamp if timestamp.tzinfo is not None else timestamp.replace(tzinfo=UTC)


def _conv_cache_key(entry: ConversationSummary) -> _ConvCacheKey:
    return (entry.revision, entry.updated_at, entry.outcome, entry.run_id)


def _step_cache_spec(
    run: RunRecord,
    *,
    entry: ConversationSummary | None,
    current_id: str,
    latest_current_run_id: str | None,
) -> _StepRunSpec:
    """Return `(cacheable, key)` for one step run.

    Finished earlier runs of the current conversation are immutable once a newer run starts (`key=None`).
    Idle earlier sessions key on their saved conversation metadata. Active/in-progress runs are not cached.
    """
    if run.conversation_id == current_id:
        is_active = run.run_id == latest_current_run_id or (
            entry is not None and entry.outcome == 'running' and run.run_id == entry.run_id
        )
        return (False, None) if is_active else (True, None)
    if entry is not None and entry.outcome != 'running':
        return (True, _conv_cache_key(entry))
    return (False, None)


class RepoHistorySource:
    """`HistorySource` scoped to the current conversation and saved sessions in the same repository.

    Prefers step-store snapshots so compaction-dropped messages and mid-run steps stay searchable,
    loads step runs on read, caches rebuilt histories of finished runs and of idle earlier sessions up to
    `_CACHE_MAX_MESSAGES`, and emits trailing `session:<id>` runs from `SessionCatalog.saved()` so conversations
    without snapshots or with dropped checkpoint writes stay searchable while Harness `ConversationSearch`
    deduplicates any prefix already covered by earlier step runs.
    """

    def __init__(
        self,
        *,
        step_store: SnapshotStore | None,
        sessions: SessionCatalog,
        workspace: Callable[[], Path],
        conversation_id: Callable[[], str],
        active_model: Callable[[], str | None] = lambda: None,
        cross_model: bool = False,
    ) -> None:
        self._snapshot_source = SnapshotHistorySource(step_store) if step_store is not None else None
        self._sessions = sessions
        self._workspace = workspace
        self._conversation_id = conversation_id
        self._active_model = active_model
        self._cross_model = cross_model
        self._session_runs: dict[str, list[ModelMessage]] = {}
        self._step_runs: dict[str, _StepRunSpec] = {}
        self._step_cache: dict[str, _StepCacheEntry] = {}
        self._saved_cache: dict[str, _SavedCacheEntry] = {}

    async def _step_messages(self, run_id: str, *, cacheable: bool, key: _ConvCacheKey | None) -> list[ModelMessage]:
        assert self._snapshot_source is not None
        cached = self._step_cache.get(run_id)
        if cacheable and cached is not None and cached[0] == key:
            return cached[1]
        self._step_cache.pop(run_id, None)
        messages = await self._snapshot_source.run_history(run_id=run_id)
        if cacheable and messages and _fits(self._step_cache, messages):
            self._step_cache[run_id] = (key, messages)
        return messages

    async def _load_step_runs(
        self,
        *,
        allowed_conversations: set[str],
        entries_by_id: dict[str, ConversationSummary],
        current_id: str,
    ) -> tuple[list[RunRecord], dict[str, _StepRunSpec], dict[str, datetime]]:
        if self._snapshot_source is None:
            return [], {}, {}
        scoped = [
            run
            for run in await self._snapshot_source.list_runs()
            if run.conversation_id is not None and run.conversation_id in allowed_conversations
        ]
        scoped.sort(key=lambda run: _utc(run.started_at))
        latest_current_run_id = next(
            (run.run_id for run in reversed(scoped) if run.conversation_id == current_id),
            None,
        )
        specs: dict[str, _StepRunSpec] = {}
        latest_step_time: dict[str, datetime] = {}
        for run in scoped:
            assert run.conversation_id is not None
            specs[run.run_id] = _step_cache_spec(
                run,
                entry=entries_by_id.get(run.conversation_id),
                current_id=current_id,
                latest_current_run_id=latest_current_run_id,
            )
            latest_step_time[run.conversation_id] = _utc(run.started_at)
        for stale in self._step_cache.keys() - {run_id for run_id, spec in specs.items() if spec[0]}:
            del self._step_cache[stale]
        return scoped, specs, latest_step_time

    async def _saved_messages(
        self,
        entry: ConversationSummary,
        *,
        current_id: str,
        cached_saved_ids: set[str],
    ) -> list[ModelMessage]:
        cacheable = entry.id != current_id and entry.outcome != 'running'
        key = _conv_cache_key(entry)
        if cacheable:
            cached_saved_ids.add(entry.id)
            cached = self._saved_cache.get(entry.id)
            if cached is not None and cached[0] == key:
                return cached[1]
            self._saved_cache.pop(entry.id, None)
        try:
            saved = await self._sessions.saved(entry.id)
        except LookupError:
            return []
        messages = without_compaction_artifacts(saved.messages)
        if cacheable and _fits(self._saved_cache, messages):
            self._saved_cache[entry.id] = (key, messages)
        return messages

    async def _load_saved_runs(
        self,
        *,
        selected: Sequence[ConversationSummary],
        current_id: str,
        latest_step_time: dict[str, datetime],
    ) -> tuple[list[RunRecord], dict[str, list[ModelMessage]]]:
        runs: list[RunRecord] = []
        session_runs: dict[str, list[ModelMessage]] = {}
        cached_saved_ids: set[str] = set()
        for entry in selected:
            if entry.message_count == 0:
                continue
            messages = await self._saved_messages(entry, current_id=current_id, cached_saved_ids=cached_saved_ids)
            if not messages:
                continue
            synthetic_id = f'{_SESSION_RUN_PREFIX}{entry.id}'
            session_runs[synthetic_id] = messages
            step_time = latest_step_time.get(entry.id)
            started_at = (
                max(_utc(entry.updated_at), step_time + timedelta(microseconds=1))
                if step_time is not None
                else (entry.created_at or entry.updated_at)
            )
            runs.append(RunRecord(run_id=synthetic_id, conversation_id=entry.id, started_at=started_at))
        for stale in self._saved_cache.keys() - cached_saved_ids:
            del self._saved_cache[stale]
        return runs, session_runs

    async def list_runs(self) -> list[RunRecord]:
        """Persisted runs belonging to the current conversation or saved sessions in this repository."""
        entries = await self._sessions.listing(limit=_SCAN_LIMIT, archived=False, backfill_names=False)
        matched = await to_thread.run_sync(_repo_summaries, entries, self._workspace())
        current_id = self._conversation_id()
        if not self._cross_model:
            active_model = self._active_model()
            matched = [entry for entry in matched if entry.id == current_id or held_with(entry, active_model)]
        selected = matched[:_MAX_REPO_SESSIONS]
        selected_ids = {entry.id for entry in selected}
        if (
            current_id not in selected_ids
            and (current_entry := next((entry for entry in entries if entry.id == current_id), None)) is not None
        ):
            selected = [*selected[: _MAX_REPO_SESSIONS - 1], current_entry]
        entries_by_id = {entry.id: entry for entry in selected}
        allowed_conversations = set(entries_by_id) | {current_id}

        step_records, step_runs, latest_step_time = await self._load_step_runs(
            allowed_conversations=allowed_conversations,
            entries_by_id=entries_by_id,
            current_id=current_id,
        )
        saved_records, session_runs = await self._load_saved_runs(
            selected=selected,
            current_id=current_id,
            latest_step_time=latest_step_time,
        )

        self._step_runs, self._session_runs = step_runs, session_runs
        runs = [*step_records, *saved_records]
        runs.sort(key=lambda run: _utc(run.started_at))
        return runs

    async def run_history(self, *, run_id: str) -> list[ModelMessage]:
        """Durable message record for an authorized run in scope; returns `[]` for anything else."""
        if (messages := self._session_runs.get(run_id)) is None:
            if (spec := self._step_runs.get(run_id)) is None:
                return []
            cacheable, key = spec
            messages = await self._step_messages(run_id, cacheable=cacheable, key=key)
        return list(messages)


def _fits(cache: Mapping[str, tuple[object, list[ModelMessage]]], messages: list[ModelMessage]) -> bool:
    """Whether `cache` can also hold `messages` within `_CACHE_MAX_MESSAGES`."""
    return sum(len(entry[1]) for entry in cache.values()) + len(messages) <= _CACHE_MAX_MESSAGES


class SearchIndex:
    """The FTS5 search index in a `sessions.db`, which one background task per process brings up to date.

    Building it reads every stored message once, which takes minutes on a large database, so searches scan their
    fallback until it is `ready`. The index commits each run as it goes, so a build that is cut short resumes, and a
    lock file beside the database lets one Pax process build it while the others wait for it. Every session in the
    process shares the build, so it runs until the last session that started it stops it.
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

    def start(self, owner: object) -> None:
        """Start bringing the index up to date in the background for `owner`, unless it is or that already runs."""
        self._owners[id(owner)] = owner
        if self.ready or (self._task is not None and not self._task.done()):
            return
        self._task = asyncio.get_running_loop().create_task(self._build(), name='pax-search-index')

    async def wait(self) -> None:
        """Wait for the build `start` began, if any, to finish."""
        if self._task is not None:
            await asyncio.shield(self._task)

    async def stop(self, owner: object) -> None:
        """Let `owner` go, cancelling a build in progress once no owner is left; what it committed stays."""
        if self._owners.pop(id(owner), None) is None or self._owners:
            return
        task, self._task = self._task, None
        if task is not None:
            task.cancel()
            await asyncio.wait((task,))

    async def _build(self) -> None:
        while True:
            try:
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


_INDEXES: dict[Path, SearchIndex] = {}
"""One index per database in this process, shared by every plugin and conversation that searches it."""


def search_index(store: object) -> SearchIndex | None:
    """The search index of Pax's `sessions.db` step store, or `None` for any other store or a SQLite without FTS5."""
    if not isinstance(store, SessionStepStore) or store.search_database is None:
        return None
    database = store.search_database.resolve()
    if (index := _INDEXES.get(database)) is None:
        try:
            index = SearchIndex(database)
        except UserError:
            # This Python's SQLite lacks FTS5, so recall keeps scanning the repository's sessions.
            return None
        _INDEXES[database] = index
    return index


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


class IndexedHistorySource:
    """A `SearchableHistorySource` over a `SearchIndex`, scanning `fallback` until the index is built.

    `allowed` returns the conversations a match may come from, or `None` for any; the index ranks every
    conversation, so matches outside it are dropped after ranking, and the index is asked for more until
    `limit` allowed matches are found, it has no more, or `_INDEX_FETCH_ROUNDS` requests were made.
    """

    def __init__(
        self,
        index: SearchIndex,
        fallback: HistorySource,
        *,
        allowed: Callable[[], Awaitable[set[str] | None]] | None = None,
    ) -> None:
        self._index = index
        self._fallback = fallback
        self._allowed = allowed

    async def search(
        self,
        query: str,
        *,
        conversation_id: str | None,
        run_id: str | None,
        limit: int,
        context_lines: int,
    ) -> Sequence[HistoryMatch]:
        """Matches from the index once it is built; until then, from scanning the fallback."""
        if not self._index.ready:
            return await _scan(
                self._fallback,
                query,
                conversation_id=conversation_id,
                run_id=run_id,
                limit=limit,
                context_lines=context_lines,
            )
        allowed = None if self._allowed is None else await self._allowed()
        if allowed is None:
            return await self._index.source.search(
                query, conversation_id=conversation_id, run_id=run_id, limit=limit, context_lines=context_lines
            )
        fetch = limit * _INDEX_OVERFETCH
        kept: list[HistoryMatch] = []
        for _ in range(_INDEX_FETCH_ROUNDS):
            matches = await self._index.source.search(
                query, conversation_id=conversation_id, run_id=run_id, limit=fetch, context_lines=context_lines
            )
            kept = [match for match in matches if match.conversation_id in allowed]
            # Fewer matches than asked for means the index has no more.
            if len(kept) >= limit or len(matches) < fetch:
                break
            fetch *= _INDEX_OVERFETCH
        return kept[:limit]


async def _scan(
    source: HistorySource,
    query: str,
    *,
    conversation_id: str | None,
    run_id: str | None,
    limit: int,
    context_lines: int,
) -> HistoryMatches:
    """What `ConversationSearch` finds over `source` itself: BM25 over the newest in-scope messages."""
    runs = await source.list_runs()
    runs = [
        run
        for run in runs
        if (conversation_id is None or run.conversation_id == conversation_id)
        and (run_id is None or run.run_id == run_id)
    ]
    loaded: list[tuple[str, list[ModelMessage], int]] = []
    owners: dict[str, RunRecord] = {}
    seen: set[str] = set()
    for run in runs:
        messages = await source.run_history(run_id=run.run_id)
        inherited = inherited_count([[*part_hashes(message), *delta_keys(message)] for message in messages], seen)
        if messages := messages[inherited:]:
            loaded.append((run.run_id, messages, inherited))
            owners[run.run_id] = run
    sections, total = newest_sections(loaded, DEFAULT_MAX_SCANNED_MESSAGES)
    _, windows = rank_windows(
        query,
        sections,
        Bm25Params(k1=DEFAULT_BM25_K1, b=DEFAULT_BM25_B),
        limit=limit,
        context_lines=context_lines,
    )
    return HistoryMatches(
        (
            HistoryMatch(
                messages=[section.messages[index] for index in window],
                conversation_id=owners[section.label].conversation_id,
                run_id=section.label,
                first_index=section.first_index + window.start,
            )
            for section, window, _, _ in windows
        ),
        searched_messages=sum(len(section.messages) for section in sections),
        total_messages=total,
    )


def _allowed_conversations(
    sessions: SessionCatalog,
    *,
    conversation_id: Callable[[], str],
    active_model: Callable[[], str | None],
    cross_model: bool,
) -> Callable[[], Awaitable[set[str]]]:
    """The saved, unarchived conversations recall may quote, and the current one.

    Unless `cross_model`, only those held with the active model, as `RepoHistorySource` keeps them.
    """

    async def allowed() -> set[str]:
        entries = await sessions.listing(limit=_SCAN_LIMIT, archived=False, backfill_names=False)
        model = active_model()
        return {entry.id for entry in entries if cross_model or held_with(entry, model)} | {conversation_id()}

    return allowed


def recall_capabilities(host: PluginHost[DepsT], *, cross_model: bool = False) -> tuple[AgentCapability[DepsT], ...]:
    """Build Harness `ConversationSearch` capabilities for `host`.

    Over Pax's `sessions.db`, recall searches every saved session through the step store's search index, and the
    repository's sessions by scanning until it is built; over another store, the repository's sessions only.
    """
    raw_store = host.conversation.step_store
    snapshot_store = raw_store if isinstance(raw_store, SnapshotStore) else None
    index = search_index(raw_store)
    if host.sessions is not None:

        def active_model() -> str | None:
            return m if isinstance((m := host.conversation.model), str) else None

        repo = RepoHistorySource(
            step_store=snapshot_store,
            sessions=host.sessions,
            workspace=lambda: host.directory,
            conversation_id=lambda: host.conversation.conversation_id,
            active_model=active_model,
            cross_model=cross_model,
        )
        source: HistorySource | IndexedHistorySource = repo
        if index is not None:
            source = IndexedHistorySource(
                index,
                repo,
                allowed=_allowed_conversations(
                    host.sessions,
                    conversation_id=lambda: host.conversation.conversation_id,
                    active_model=active_model,
                    cross_model=cross_model,
                ),
            )
        return (
            ConversationSearch[DepsT](source, scope='all', add_instructions=False),
            Capability[DepsT](id='coder_session_recall', instructions=REPO_RECALL_INSTRUCTIONS),
        )
    if snapshot_store is not None:
        return (ConversationSearch[DepsT](conversation_source(snapshot_store), scope='conversation'),)
    return ()


def conversation_source(store: SnapshotStore) -> HistorySource | IndexedHistorySource:
    """The source of a `scope='conversation'` search over `store`: its search index once built, if it has one."""
    fallback = SnapshotHistorySource(store)
    index = search_index(store)
    return fallback if index is None else IndexedHistorySource(index, fallback)
