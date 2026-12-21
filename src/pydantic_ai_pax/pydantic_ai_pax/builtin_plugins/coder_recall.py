"""Repo-scoped session recall for `CoderPlugin` over Harness `ConversationSearch`."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from datetime import UTC, datetime, timedelta
from pathlib import Path

from anyio import to_thread

from pydantic_ai.capabilities import AgentCapability, Capability
from pydantic_ai.messages import ModelMessage
from pydantic_ai_harness.conversation_search import (
    ConversationSearch,
    SnapshotHistorySource,
    SnapshotStore,
)
from pydantic_ai_harness.conversation_search._source import without_compaction_artifacts
from pydantic_ai_harness.step_persistence import RunRecord
from pydantic_ai_harness.step_persistence.conversations import ConversationSummary
from pydantic_ai_pax.plugins import DepsT, PluginHost, SessionCatalog
from pydantic_ai_pax.runtime.imported_sessions import held_with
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
_SavedRunSpec = tuple[ConversationSummary, bool, _ConvCacheKey]

REPO_RECALL_INSTRUCTIONS = (
    'A `search_conversation_history` tool searches earlier turns of this conversation '
    '(including messages dropped by context compaction) and earlier saved sessions in this '
    'repository and its worktrees. Reach for it when the current context lacks a prior '
    'decision, failed attempt, file path, or detail.'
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
        cacheable: bool,
        key: _ConvCacheKey,
    ) -> list[ModelMessage]:
        if cacheable:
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
    ) -> tuple[list[RunRecord], dict[str, _SavedRunSpec]]:
        runs: list[RunRecord] = []
        session_runs: dict[str, _SavedRunSpec] = {}
        cached_saved_ids: set[str] = set()
        for entry in selected:
            if entry.message_count == 0:
                continue
            cacheable = entry.id != current_id and entry.outcome != 'running'
            key = _conv_cache_key(entry)
            if cacheable:
                cached_saved_ids.add(entry.id)
            synthetic_id = f'{_SESSION_RUN_PREFIX}{entry.id}'
            session_runs[synthetic_id] = (entry, cacheable, key)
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
        if (saved_spec := self._session_runs.get(run_id)) is not None:
            entry, cacheable, key = saved_spec
            messages = await self._saved_messages(entry, cacheable=cacheable, key=key)
            return list(messages)
        if (step_spec := self._step_runs.get(run_id)) is None:
            return []
        cacheable, key = step_spec
        messages = await self._step_messages(run_id, cacheable=cacheable, key=key)
        return list(messages)


def _fits(cache: Mapping[str, tuple[object, list[ModelMessage]]], messages: list[ModelMessage]) -> bool:
    """Whether `cache` can also hold `messages` within `_CACHE_MAX_MESSAGES`."""
    return sum(len(entry[1]) for entry in cache.values()) + len(messages) <= _CACHE_MAX_MESSAGES


def recall_capabilities(host: PluginHost[DepsT], *, cross_model: bool = False) -> tuple[AgentCapability[DepsT], ...]:
    """Build Harness `ConversationSearch` capabilities for `host`, scoped to the repository when possible."""
    raw_store = host.conversation.step_store
    snapshot_store = raw_store if isinstance(raw_store, SnapshotStore) else None
    if host.sessions is not None:
        source = RepoHistorySource(
            step_store=snapshot_store,
            sessions=host.sessions,
            workspace=lambda: host.directory,
            conversation_id=lambda: host.conversation.conversation_id,
            active_model=lambda: m if isinstance((m := host.conversation.model), str) else None,
            cross_model=cross_model,
        )
        return (
            ConversationSearch[DepsT](source, scope='all', add_instructions=False),
            Capability[DepsT](id='coder_session_recall', instructions=REPO_RECALL_INSTRUCTIONS),
        )
    if snapshot_store is not None:
        return (ConversationSearch[DepsT](SnapshotHistorySource(snapshot_store), scope='conversation'),)
    return ()
