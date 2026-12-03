"""Repo-scoped session recall for `CoderPlugin` over Harness `ConversationSearch`."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from datetime import UTC, datetime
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
from pydantic_ai_pax.runtime.sessions import Sessions
from pydantic_ai_pax.runtime.workspace_trust import TrustScope, trust_scope

_SCAN_LIMIT = 5000
"""Maximum saved sessions read from the conversation store before scoping to the current repository."""

_MAX_REPO_SESSIONS = 25
"""Maximum newest repository sessions included in one recall scan; the current conversation is always kept."""

_SESSION_RUN_PREFIX = 'session:'
"""Synthetic `run_id` prefix for saved conversations that have no usable snapshots in the step store."""

_ConvCacheKey = tuple[int, datetime, str, str | None]

REPO_RECALL_INSTRUCTIONS = (
    'A `search_conversation_history` tool searches earlier turns of this conversation '
    '(including messages dropped by context compaction) and earlier saved sessions in this '
    'repository and its worktrees. Reach for it when the current context lacks a prior '
    'decision, failed attempt, file path, or detail.'
)


def _common_git_dir(scope: TrustScope) -> Path | None:
    """Verified `.git` directory of `scope.key`, or `None` outside a standard Git main checkout."""
    if not scope.repository:
        return None
    dot_git = scope.key / '.git'
    if dot_git.is_symlink() or not dot_git.is_dir():
        return None
    return dot_git.resolve()


def _worktree_root_from_gitdir(entry: Path) -> Path | None:
    """Checkout root named by one `common_git/worktrees/<name>/gitdir` back-pointer, or `None`."""
    gitdir_file = entry / 'gitdir'
    if not gitdir_file.is_file():
        return None
    try:
        lines = gitdir_file.read_text(encoding='utf-8').splitlines()
    except (OSError, UnicodeDecodeError):  # pragma: no cover -- unreadable git metadata
        return None
    raw = lines[0].strip() if lines else ''
    if not raw:
        return None
    target = Path(raw)
    if not target.is_absolute():
        target = entry / target
    return target.parent.resolve() if target.name == '.git' else None


def _known_worktree_roots(common_git: Path | None) -> frozenset[Path]:
    """Checkout roots listed in `common_git/worktrees/*/gitdir` (verified back-pointers recorded by Git)."""
    if common_git is None:
        return frozenset()
    worktrees_dir = common_git / 'worktrees'
    if not worktrees_dir.is_dir():
        return frozenset()
    roots = {root for entry in worktrees_dir.iterdir() if (root := _worktree_root_from_gitdir(entry)) is not None}
    return frozenset(roots)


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


def _in_scope(
    entry: ConversationSummary,
    *,
    current: TrustScope,
    common_git: Path | None,
    worktree_roots: frozenset[Path],
    cache: dict[str, TrustScope | None],
) -> bool:
    """Whether `entry` belongs to `current`'s repository (including verified worktrees) or directory."""
    workspace = Path(entry.workspace)
    if not workspace.is_absolute():
        return False
    # Check persisted checkout metadata before trusting the live filesystem, so a nested repo whose
    # `.git` was later removed cannot inherit the parent repository's scope.
    if entry.checkout is not None:
        if common_git is None or Path(entry.checkout.repository).resolve() != common_git:
            return False
    if entry.workspace not in cache:
        cache[entry.workspace] = trust_scope(workspace) if workspace.exists() else None
    entry_scope = cache[entry.workspace]
    if entry_scope is not None:
        return entry_scope.repository == current.repository and entry_scope.key == current.key
    if entry.checkout is not None:
        return _removed_checkout_allowed(
            workspace, Path(entry.checkout.root).resolve(), current_key=current.key, worktree_roots=worktree_roots
        )
    return not current.repository and workspace.resolve() == current.key


def _repo_summaries(entries: Sequence[ConversationSummary], workspace: Path) -> list[ConversationSummary]:
    """The entries in `workspace`'s repository or directory, preserving `entries` order."""
    current = trust_scope(workspace)
    common_git = _common_git_dir(current)
    worktree_roots = _known_worktree_roots(common_git)
    cache: dict[str, TrustScope | None] = {}
    return [
        entry
        for entry in entries
        if _in_scope(
            entry,
            current=current,
            common_git=common_git,
            worktree_roots=worktree_roots,
            cache=cache,
        )
    ]


def _utc(timestamp: datetime) -> datetime:
    return timestamp if timestamp.tzinfo is not None else timestamp.replace(tzinfo=UTC)


async def _list_summaries(sessions: SessionCatalog) -> list[ConversationSummary]:
    """Read saved summaries without triggering `SessionNamer.backfill` side effects."""
    if isinstance(sessions, Sessions):
        return await sessions.store.listing(limit=_SCAN_LIMIT, archived=None)
    return await sessions.listing(limit=_SCAN_LIMIT, archived=None)


class RepoHistorySource:
    """`HistorySource` scoped to the current conversation and saved sessions in the same repository.

    Prefers step-store snapshots so compaction-dropped messages and mid-run steps stay searchable,
    caches rebuilt histories of idle earlier sessions by conversation metadata, and falls back to
    `SessionCatalog.saved()` for saved repository conversations without usable step snapshots
    (such as imported sessions, forked copies, failed runs without complete snapshots, or sessions
    created with persistence off).
    """

    def __init__(
        self,
        *,
        step_store: SnapshotStore | None,
        sessions: SessionCatalog,
        workspace: Callable[[], Path],
        conversation_id: Callable[[], str],
    ) -> None:
        self._snapshot_source = SnapshotHistorySource(step_store) if step_store is not None else None
        self._sessions = sessions
        self._workspace = workspace
        self._conversation_id = conversation_id
        self._allowed_step_runs: dict[str, list[ModelMessage]] = {}
        self._allowed_session_runs: dict[str, str] = {}
        self._history_cache: dict[str, tuple[_ConvCacheKey, list[ModelMessage]]] = {}

    async def _run_messages(
        self,
        *,
        source: SnapshotHistorySource,
        run_id: str,
        conversation_id: str,
        entry: ConversationSummary | None,
        current_id: str,
        cached_run_ids: set[str],
    ) -> list[ModelMessage]:
        if conversation_id != current_id and entry is not None and entry.outcome != 'running':
            key: _ConvCacheKey = (entry.revision, entry.updated_at, entry.outcome, entry.run_id)
            cached_run_ids.add(run_id)
            cached = self._history_cache.get(run_id)
            if cached is not None and cached[0] == key:
                return cached[1]
            messages = await source.run_history(run_id=run_id)
            self._history_cache[run_id] = (key, messages)
            return messages
        return await source.run_history(run_id=run_id)

    async def _load_step_runs(
        self,
        *,
        allowed_conversations: set[str],
        entries_by_id: dict[str, ConversationSummary],
        current_id: str,
    ) -> tuple[list[RunRecord], dict[str, list[ModelMessage]], set[str]]:
        if self._snapshot_source is None:
            return [], {}, set()
        runs: list[RunRecord] = []
        step_runs: dict[str, list[ModelMessage]] = {}
        covered_conversations: set[str] = set()
        cached_run_ids: set[str] = set()
        for run in await self._snapshot_source.list_runs():
            if run.conversation_id is None or run.conversation_id not in allowed_conversations:
                continue
            messages = await self._run_messages(
                source=self._snapshot_source,
                run_id=run.run_id,
                conversation_id=run.conversation_id,
                entry=entries_by_id.get(run.conversation_id),
                current_id=current_id,
                cached_run_ids=cached_run_ids,
            )
            if not messages:
                continue
            runs.append(run)
            step_runs[run.run_id] = messages
            covered_conversations.add(run.conversation_id)
        for stale in self._history_cache.keys() - cached_run_ids:
            del self._history_cache[stale]
        return runs, step_runs, covered_conversations

    async def list_runs(self) -> list[RunRecord]:
        """Persisted runs belonging to the current conversation or saved sessions in this repository."""
        entries = await _list_summaries(self._sessions)
        matched = await to_thread.run_sync(_repo_summaries, entries, self._workspace())
        current_id = self._conversation_id()
        selected = matched[:_MAX_REPO_SESSIONS]
        selected_ids = {entry.id for entry in selected}
        if (
            current_id not in selected_ids
            and (current_entry := next((entry for entry in entries if entry.id == current_id), None)) is not None
        ):
            selected = [*selected[: _MAX_REPO_SESSIONS - 1], current_entry]
        entries_by_id = {entry.id: entry for entry in selected}
        allowed_conversations = set(entries_by_id) | {current_id}

        runs, step_runs, covered_conversations = await self._load_step_runs(
            allowed_conversations=allowed_conversations,
            entries_by_id=entries_by_id,
            current_id=current_id,
        )

        session_runs: dict[str, str] = {}
        for entry in selected:
            if entry.id in covered_conversations or entry.message_count == 0:
                continue
            synthetic_id = f'{_SESSION_RUN_PREFIX}{entry.id}'
            session_runs[synthetic_id] = entry.id
            runs.append(
                RunRecord(
                    run_id=synthetic_id,
                    conversation_id=entry.id,
                    started_at=entry.created_at or entry.updated_at,
                )
            )

        self._allowed_step_runs = step_runs
        self._allowed_session_runs = session_runs
        runs.sort(key=lambda run: _utc(run.started_at))
        return runs

    async def run_history(self, *, run_id: str) -> list[ModelMessage]:
        """Durable message record for an authorized run in scope; returns `[]` for anything else."""
        if (messages := self._allowed_step_runs.get(run_id)) is not None:
            return list(messages)
        if (conversation_id := self._allowed_session_runs.get(run_id)) is not None:
            try:
                saved = await self._sessions.saved(conversation_id)
            except LookupError:
                return []
            return without_summary_artifacts(saved.messages)
        return []


def recall_capabilities(host: PluginHost[DepsT]) -> tuple[AgentCapability[DepsT], ...]:
    """Build Harness `ConversationSearch` capabilities for `host`, scoped to the repository when possible."""
    raw_store = host.conversation.step_store
    snapshot_store = raw_store if isinstance(raw_store, SnapshotStore) else None
    if host.sessions is not None:
        source = RepoHistorySource(
            step_store=snapshot_store,
            sessions=host.sessions,
            workspace=lambda: host.workspace,
            conversation_id=lambda: host.conversation.conversation_id,
        )
        return (
            ConversationSearch[DepsT](source, scope='all', add_instructions=False),
            Capability[DepsT](id='coder_session_recall', instructions=REPO_RECALL_INSTRUCTIONS),
        )
    if snapshot_store is not None:
        return (ConversationSearch[DepsT](SnapshotHistorySource(snapshot_store), scope='conversation'),)
    return ()
