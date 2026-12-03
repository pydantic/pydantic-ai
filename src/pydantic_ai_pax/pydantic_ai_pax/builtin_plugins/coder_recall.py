"""Repo-scoped session recall for `CoderPlugin` over Harness `ConversationSearch`."""

from __future__ import annotations

from collections.abc import Callable, Sequence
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
from pydantic_ai_harness.conversation_search._source import without_summary_artifacts
from pydantic_ai_harness.step_persistence import RunRecord
from pydantic_ai_harness.step_persistence.conversations import ConversationSummary
from pydantic_ai_pax.plugins import DepsT, PluginHost, SessionCatalog
from pydantic_ai_pax.runtime.imported_sessions import import_source
from pydantic_ai_pax.runtime.workspace_trust import RepositoryGitDirs, TrustScope, repository_git_dirs, trust_scope

_SCAN_LIMIT = 5000
"""Maximum saved sessions read from the conversation store before scoping to the current repository."""

_MAX_REPO_SESSIONS = 25
"""Maximum newest repository sessions included in one recall scan; the current conversation is always kept."""

_SESSION_RUN_PREFIX = 'session:'
"""Synthetic `run_id` prefix for saved conversations supplementing step-store snapshots."""

_ConvCacheKey = tuple[int, datetime, str, str | None]
_StepCacheEntry = tuple[_ConvCacheKey | None, list[ModelMessage]]
_SavedCacheEntry = tuple[_ConvCacheKey, list[ModelMessage]]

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


def _same_model_allowed(entry: ConversationSummary, active_model: str | None) -> bool:
    """Whether `active_model` may recall `entry` without explicit cross-model opt-in.

    Mirrors `Sessions.naming_may_see`: when recall is on only by default, a model sees only earlier
    sessions held with the same model, never sessions from another model or imported sessions (and
    forks of imports) whose originating model is unknown.
    """
    if entry.model != active_model:
        return False
    return entry.model is not None or not (entry.tags and import_source(entry.tags[0]))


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
) -> tuple[bool, _ConvCacheKey | None]:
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
    caches rebuilt histories of finished runs and idle earlier sessions, and emits trailing
    `session:<id>` runs from `SessionCatalog.saved()` so conversations without snapshots or with
    dropped checkpoint writes stay searchable while Harness `ConversationSearch` deduplicates any
    prefix already covered by earlier step runs.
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
        self._allowed_runs: dict[str, list[ModelMessage]] = {}
        self._step_cache: dict[str, _StepCacheEntry] = {}
        self._saved_cache: dict[str, _SavedCacheEntry] = {}

    async def _run_messages(
        self,
        *,
        source: SnapshotHistorySource,
        run: RunRecord,
        entry: ConversationSummary | None,
        current_id: str,
        latest_current_run_id: str | None,
        cached_run_ids: set[str],
    ) -> list[ModelMessage]:
        cacheable, key = _step_cache_spec(
            run, entry=entry, current_id=current_id, latest_current_run_id=latest_current_run_id
        )
        if cacheable:
            cached_run_ids.add(run.run_id)
            cached = self._step_cache.get(run.run_id)
            if cached is not None and cached[0] == key:
                return cached[1]
        messages = await source.run_history(run_id=run.run_id)
        if cacheable:
            self._step_cache[run.run_id] = (key, messages)
        return messages

    async def _load_step_runs(
        self,
        *,
        allowed_conversations: set[str],
        entries_by_id: dict[str, ConversationSummary],
        current_id: str,
    ) -> tuple[list[RunRecord], dict[str, list[ModelMessage]], dict[str, datetime]]:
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
        runs: list[RunRecord] = []
        step_runs: dict[str, list[ModelMessage]] = {}
        latest_step_time: dict[str, datetime] = {}
        cached_run_ids: set[str] = set()
        for run in scoped:
            assert run.conversation_id is not None
            messages = await self._run_messages(
                source=self._snapshot_source,
                run=run,
                entry=entries_by_id.get(run.conversation_id),
                current_id=current_id,
                latest_current_run_id=latest_current_run_id,
                cached_run_ids=cached_run_ids,
            )
            if not messages:
                continue
            runs.append(run)
            step_runs[run.run_id] = messages
            latest_step_time[run.conversation_id] = _utc(run.started_at)
        for stale in self._step_cache.keys() - cached_run_ids:
            del self._step_cache[stale]
        return runs, step_runs, latest_step_time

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
        try:
            saved = await self._sessions.saved(entry.id)
        except LookupError:
            return []
        messages = without_summary_artifacts(saved.messages)
        if cacheable:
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
            matched = [entry for entry in matched if entry.id == current_id or _same_model_allowed(entry, active_model)]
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

        self._allowed_runs = {**step_runs, **session_runs}
        runs = [*step_records, *saved_records]
        runs.sort(key=lambda run: _utc(run.started_at))
        return runs

    async def run_history(self, *, run_id: str) -> list[ModelMessage]:
        """Durable message record for an authorized run in scope; returns `[]` for anything else."""
        messages = self._allowed_runs.get(run_id)
        return list(messages) if messages is not None else []


def recall_capabilities(host: PluginHost[DepsT], *, cross_model: bool = False) -> tuple[AgentCapability[DepsT], ...]:
    """Build Harness `ConversationSearch` capabilities for `host`, scoped to the repository when possible."""
    raw_store = host.conversation.step_store
    snapshot_store = raw_store if isinstance(raw_store, SnapshotStore) else None
    if host.sessions is not None:
        source = RepoHistorySource(
            step_store=snapshot_store,
            sessions=host.sessions,
            workspace=lambda: host.workspace,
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
