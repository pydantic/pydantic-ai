"""Session recall for `CoderPlugin` over Harness `ConversationSearch`.

Every saved session through the step store's search index, and this repository's by scanning until it is built.
"""

from __future__ import annotations

import asyncio
import threading
from collections.abc import Awaitable, Callable, Mapping, Sequence
from concurrent.futures import Future
from contextlib import suppress
from datetime import UTC, datetime, timedelta
from pathlib import Path

import anyio
from anyio import to_thread

from pydantic_ai.capabilities import AbstractCapability, Capability
from pydantic_ai.messages import ModelMessage
from pydantic_ai_harness._history_bm25 import Bm25Params
from pydantic_ai_harness.conversation_search import (
    ConversationSearch,
    HistoryMatch,
    HistoryMatches,
    HistorySource,
    SnapshotHistorySource,
    SnapshotStore,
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
    SEARCH_DEADLINE_SECONDS,
    newest_sections,
    rank_windows,
    without_rewritten_state,
)
from pydantic_ai_harness.step_persistence import RunRecord
from pydantic_ai_harness.step_persistence.conversations import ConversationSummary
from pydantic_ai_pax.plugins import DepsT, PluginHost, SessionCatalog
from pydantic_ai_pax.runtime.imported_sessions import held_with
from pydantic_ai_pax.runtime.search_index import SearchIndex
from pydantic_ai_pax.runtime.session import SessionStepStore
from pydantic_ai_pax.runtime.workspace_trust import RepositoryGitDirs, TrustScope, repository_git_dirs, trust_scope

_SCAN_SECONDS = SEARCH_DEADLINE_SECONDS / 2
"""How long a scan loads runs before it ranks what it has, so a search of a large store answers (#18335).

Half the tool's own deadline, which would otherwise end the search with no answer, so ranking has time left."""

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
_SavedRunSpec = tuple[ConversationSummary, bool]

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
        self._session_runs: dict[str, _SavedRunSpec] = {}
        self._step_runs: dict[str, _StepRunSpec] = {}
        self._step_cache: dict[str, _StepCacheEntry] = {}
        self._saved_cache: dict[str, _SavedCacheEntry] = {}
        # A load a scan that ran out of time left running, kept, with what it loads once done, until a later scan reads
        # that session or no longer lists it: at most one load for each listed session.
        self._saved_loads: dict[str, tuple[_ConvCacheKey, Future[list[ModelMessage]]]] = {}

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

    async def _saved_messages(self, entry: ConversationSummary, *, cacheable: bool) -> list[ModelMessage]:
        key = _conv_cache_key(entry)
        if cacheable:
            cached = self._saved_cache.get(entry.id)
            if cached is not None and cached[0] == key:
                return cached[1]
            self._saved_cache.pop(entry.id, None)
        load = self._saved_loads.get(entry.id)
        if load is None or load[0] != key:
            # One load of a session at a time: a scan that runs out of time leaves it loading, and the next scan waits
            # for that load rather than starting another.
            load = self._saved_loads[entry.id] = (key, _start_load(self._sessions, entry.id))
        try:
            messages = await _load_result(load[1])
        except LookupError:
            self._forget_load(entry.id, load)
            return []
        except BaseException:
            # A failed load, such as one that found the database locked, is tried again by the next scan. A cancelled
            # read leaves a load that hasn't finished for the next scan to wait for.
            if load[1].done():
                self._forget_load(entry.id, load)
            raise
        self._forget_load(entry.id, load)
        if cacheable and _fits(self._saved_cache, messages):
            self._saved_cache[entry.id] = (key, messages)
        return messages

    def _forget_load(self, conversation_id: str, load: tuple[_ConvCacheKey, Future[list[ModelMessage]]]) -> None:
        """Drop `load` once its result was taken.

        Unless another reader of the same load already dropped it, or a load of a newer revision replaced it.
        """
        if self._saved_loads.get(conversation_id) is load:
            del self._saved_loads[conversation_id]

    async def _load_saved_runs(
        self,
        *,
        selected: Sequence[ConversationSummary],
        current_id: str,
        latest_step_time: dict[str, datetime],
    ) -> tuple[list[RunRecord], dict[str, _SavedRunSpec]]:
        """The `session:<id>` runs of `selected`, from the listing alone.

        Their messages load in `run_history`, as step runs' do, so the search deadline covers loading them run by
        run, newest first, instead of `list_runs` loading them all before the search reads any (#18960).
        """
        runs: list[RunRecord] = []
        session_runs: dict[str, _SavedRunSpec] = {}
        cached_saved_ids: set[str] = set()
        for entry in selected:
            if entry.message_count == 0:
                continue
            cacheable = entry.id != current_id and entry.outcome != 'running'
            if cacheable:
                cached_saved_ids.add(entry.id)
            synthetic_id = f'{_SESSION_RUN_PREFIX}{entry.id}'
            session_runs[synthetic_id] = (entry, cacheable)
            step_time = latest_step_time.get(entry.id)
            started_at = (
                max(_utc(entry.updated_at), step_time + timedelta(microseconds=1))
                if step_time is not None
                else (entry.created_at or entry.updated_at)
            )
            runs.append(RunRecord(run_id=synthetic_id, conversation_id=entry.id, started_at=started_at))
        for stale in self._saved_cache.keys() - cached_saved_ids:
            del self._saved_cache[stale]
        # A load left running for a session no longer listed is forgotten: its thread finishes on its own.
        listed = {entry.id for entry, _ in session_runs.values()}
        self._saved_loads = {key: load for key, load in self._saved_loads.items() if key in listed}
        return runs, session_runs

    async def list_runs(self) -> list[RunRecord]:
        """Persisted runs belonging to the current conversation or saved sessions in this repository."""
        entries = await self._sessions.listing(limit=_SCAN_LIMIT, archived=False, backfill_names=False)
        # Abandoned on cancel so the search deadline isn't held up by a scan that only reads the file system.
        matched = await to_thread.run_sync(_repo_summaries, entries, self._workspace(), abandon_on_cancel=True)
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
        if (saved := self._session_runs.get(run_id)) is not None:
            entry, cacheable = saved
            return list(await self._saved_messages(entry, cacheable=cacheable))
        if (spec := self._step_runs.get(run_id)) is None:
            return []
        cacheable, key = spec
        return list(await self._step_messages(run_id, cacheable=cacheable, key=key))


def _start_load(sessions: SessionCatalog, conversation_id: str) -> Future[list[ModelMessage]]:
    """Load a saved session's messages in a daemon thread of its own, which runs until it has, waited for or not.

    The thread runs `sessions.saved` on an event loop of its own (#20065), so `saved` must not depend on the caller's
    event loop. Pax's own catalog doesn't: its store and media store open a connection for each read, in the thread
    that reads. The thread starts from an empty context, not the caller's, whose running-loop marker would stop
    `anyio.run`: a span the load records is a root span, not nested under the search's.
    """
    loaded: Future[list[ModelMessage]] = Future()

    def load() -> None:
        try:
            saved = anyio.run(sessions.saved, conversation_id)
            loaded.set_result(without_compaction_artifacts(saved.messages))
        except BaseException as exc:  # noqa: BLE001
            # Any exception, `KeyboardInterrupt` included, is handed to whoever waits for the load, who'd otherwise
            # wait forever. It isn't raised again: the thread would only print it, over the TUI.
            loaded.set_exception(exc)

    threading.Thread(target=load, name='pax-recall-load', daemon=True).start()
    return loaded


async def _load_result(loaded: Future[list[ModelMessage]]) -> list[ModelMessage]:
    """The messages `loaded` loads, waited for on this event loop rather than in a worker thread.

    So a cancel ends the wait at once, and a scan that runs out of time leaves only the load's own thread behind: a
    read waiting in a worker thread would hold one of the event loop's shared worker threads until the load finished.
    """
    if not loaded.done():
        loop = asyncio.get_running_loop()
        finished = asyncio.Event()

        def wake(_: Future[list[ModelMessage]]) -> None:
            with suppress(RuntimeError):  # The event loop closed while the session loaded, so nothing waits for it.
                loop.call_soon_threadsafe(finished.set)

        loaded.add_done_callback(wake)
        await finished.wait()
    return loaded.result()


def _fits(cache: Mapping[str, tuple[object, list[ModelMessage]]], messages: list[ModelMessage]) -> bool:
    """Whether `cache` can also hold `messages` within `_CACHE_MAX_MESSAGES`."""
    return sum(len(entry[1]) for entry in cache.values()) + len(messages) <= _CACHE_MAX_MESSAGES


def search_index(store: object) -> SearchIndex | None:
    """The process's search index that Pax's `sessions.db` step store carries, or `None` for any other store."""
    return store.search_index if isinstance(store, SessionStepStore) else None


class IndexedHistorySource:
    """A `SearchableHistorySource` over a `SearchIndex`.

    A search of every conversation scans `fallback` until the index is built; a search of one asks the index.

    `allowed` returns the conversations a match may come from once the full build is done, or `None` for any. The
    index searches only those, leaving the others out before it ranks and dedups history inherited across runs, so an
    allowed fork of a conversation left out keeps the history the two share.

    `scope` returns this repository's conversations: once the index has warmed them (`SearchIndex.scope_warmed`),
    a search of every conversation is served from the index scoped to them, and the current conversation, instead of
    scanning, even while the full build still runs. It keeps scanning until then, and an empty scope stays scoped
    rather than becoming a global search.
    """

    def __init__(
        self,
        index: SearchIndex,
        fallback: HistorySource,
        *,
        allowed: Callable[[], Awaitable[set[str] | None]] | None = None,
        scope: Callable[[], Awaitable[set[str]]] | None = None,
        conversation_id: Callable[[], str] | None = None,
    ) -> None:
        self._index = index
        self._fallback = fallback
        self._allowed = allowed
        self._scope = scope
        self._conversation_id = conversation_id

    async def search(
        self,
        query: str,
        *,
        conversation_id: str | None,
        run_id: str | None,
        limit: int,
        context_lines: int,
    ) -> Sequence[HistoryMatch]:
        """Matches from the index; for a search of every conversation, from scanning the fallback until it is built.

        A search of one conversation asks the index right away, which first indexes only that conversation's runs
        that changed, while the build of every conversation goes on. A search of every conversation is served from
        the index once the full build is done, and before that from the index scoped to this repository once its
        warm-up is done; until then it scans the fallback.
        """
        if conversation_id is None and not self._index.ready:
            scoped = await self._scoped_conversation_ids()
            if scoped is None:
                return await _scan(
                    self._fallback,
                    query,
                    conversation_id=conversation_id,
                    run_id=run_id,
                    limit=limit,
                    context_lines=context_lines,
                )
            return await self._index.source.search(
                query,
                conversation_id=None,
                run_id=run_id,
                limit=limit,
                context_lines=context_lines,
                conversation_ids=scoped,
            )
        return await self._index.source.search(
            query,
            conversation_id=conversation_id,
            run_id=run_id,
            limit=limit,
            context_lines=context_lines,
            conversation_ids=None if self._allowed is None else await self._allowed(),
        )

    async def _scoped_conversation_ids(self) -> set[str] | None:
        """This repository's conversations to search from the index before the full build, or `None` to scan.

        `None` while the scope is not yet warm, so recall keeps scanning. Once the repository's conversations are
        warm, the current conversation joins them (and is re-indexed on the spot if it changed since the warm-up),
        and an empty repository searches the current conversation alone rather than every conversation.
        """
        if self._scope is None:
            return None
        current = None if self._conversation_id is None else self._conversation_id()
        repo_ids = await self._scope()
        # Once its first turn is saved, the current conversation is a repository session the warm-up never indexed;
        # the scoped search refreshes its changed runs anyway, so it doesn't count against the warm-up.
        if not self._index.scope_warmed(repo_ids - {current}):
            return None
        return repo_ids if current is None else repo_ids | {current}


async def _scan(
    source: HistorySource,
    query: str,
    *,
    conversation_id: str | None,
    run_id: str | None,
    limit: int,
    context_lines: int,
) -> HistoryMatches:
    """What `ConversationSearch` finds over `source` itself: BM25 over the newest in-scope messages.

    Loading stops after `_SCAN_SECONDS`, newest runs first, and what it loaded is ranked: the result then says
    older messages were not searched, rather than the search running for as long as a large store takes to read. The
    limit bounds what is ranked, not what tells a state value a later statement replaced: when a loaded run may hold
    one, the other runs of its conversation are read afterwards however long that takes, keeping only their statements.
    """
    fetched: list[tuple[RunRecord, list[ModelMessage]]] = []
    scoped: list[RunRecord] = []
    complete = False
    with anyio.move_on_after(_SCAN_SECONDS):
        scoped = [
            run for run in await source.list_runs() if conversation_id is None or run.conversation_id == conversation_id
        ]
        runs = [run for run in scoped if run_id is None or run.run_id == run_id]
        # `list_runs` returns runs oldest first.
        for run in reversed(runs):
            fetched.append((run, await source.run_history(run_id=run.run_id)))
        complete = True
    # Outside the time limit: a value a later statement replaced is never searched, however long that takes.
    histories = await without_rewritten_state(source, scoped, {run.run_id: messages for run, messages in fetched})
    loaded: list[tuple[str, list[ModelMessage], int]] = []
    owners: dict[str, RunRecord] = {}
    seen: set[str] = set()
    # Oldest first, so history a later run inherits counts as the earlier run's.
    for run, _ in reversed(fetched):
        messages = histories[run.run_id]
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
        total_messages=total if complete else None,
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


def _repo_conversation_ids(
    sessions: SessionCatalog,
    workspace: Callable[[], Path],
    *,
    select: Callable[[list[ConversationSummary]], set[str]],
) -> Callable[[], Awaitable[set[str]]]:
    """The conversations `select` picks from the unarchived ones in `workspace`'s repository and verified worktrees.

    `select` gets them newest first, as `RepoHistorySource.list_runs` matches them.
    """

    async def ids() -> set[str]:
        entries = await sessions.listing(limit=_SCAN_LIMIT, archived=False, backfill_names=False)
        matched = await to_thread.run_sync(_repo_summaries, entries, workspace(), abandon_on_cancel=True)
        return select(matched)

    return ids


def _newest(matched: Sequence[ConversationSummary], keep: Callable[[ConversationSummary], bool]) -> set[str]:
    """The newest `_MAX_REPO_SESSIONS` of `matched` that `keep` keeps, as `RepoHistorySource.list_runs` cuts them."""
    return {entry.id for entry in [entry for entry in matched if keep(entry)][:_MAX_REPO_SESSIONS]}


def _newest_for_any_model(matched: list[ConversationSummary]) -> set[str]:
    """What recall's scope can hold under any model: the newest sessions overall, and the newest held with each model.

    Recall without `cross_model` cuts the sessions held with the active model, so warming the newest of every
    model's sessions covers it whichever model is active, without indexing the whole repository first.
    """
    ids = _newest(matched, lambda entry: True)
    for model in {entry.model for entry in matched}:
        ids |= {entry.id for entry in [entry for entry in matched if held_with(entry, model)][:_MAX_REPO_SESSIONS]}
    return ids


def repo_scope(host: PluginHost[DepsT]) -> Callable[[], Awaitable[set[str]]] | None:
    """The scoped warm-up for `host`'s repository, indexed before the full build, or `None` without a catalog.

    It covers the sessions `RepoHistorySource` scans in the same repository and verified worktrees, for any model:
    the newest overall and the newest held with each model.
    """
    if host.sessions is None:
        return None
    return _repo_conversation_ids(host.sessions, lambda: host.directory, select=_newest_for_any_model)


def recall_capabilities(host: PluginHost[DepsT], *, cross_model: bool = False) -> tuple[AbstractCapability[DepsT], ...]:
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
                scope=_repo_conversation_ids(
                    host.sessions,
                    lambda: host.directory,
                    select=lambda matched: _newest(
                        matched,
                        lambda entry: (
                            entry.id == host.conversation.conversation_id
                            or cross_model
                            or held_with(entry, active_model())
                        ),
                    ),
                ),
                conversation_id=lambda: host.conversation.conversation_id,
            )
        return (
            ConversationSearch[DepsT](source, scope='all', add_instructions=False),
            Capability[DepsT](id='coder_session_recall', instructions=REPO_RECALL_INSTRUCTIONS),
        )
    if snapshot_store is not None:
        return (ConversationSearch[DepsT](conversation_source(snapshot_store), scope='conversation'),)
    return ()


def conversation_source(store: SnapshotStore) -> HistorySource | IndexedHistorySource:
    """The source of a `scope='conversation'` search over `store`.

    Its search index, if it has one, which indexes the conversation's changed runs on each search.
    """
    fallback = SnapshotHistorySource(store)
    index = search_index(store)
    return fallback if index is None else IndexedHistorySource(index, fallback)
