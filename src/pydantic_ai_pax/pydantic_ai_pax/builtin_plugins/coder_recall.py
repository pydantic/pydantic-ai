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
from pydantic_ai_pax.runtime.workspace_trust import TrustScope, trust_scope

_SCAN_LIMIT = 5000
"""Maximum saved sessions read from `SessionCatalog` before scoping to the current repository."""

_MAX_REPO_SESSIONS = 100
"""Maximum newest repository sessions included in one recall scan; the current conversation is always kept."""

_SESSION_RUN_PREFIX = 'session:'
"""Synthetic `run_id` prefix for saved conversations that have no runs in the step store."""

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


def _in_scope(
    entry: ConversationSummary,
    *,
    current: TrustScope,
    common_git: Path | None,
    cache: dict[str, TrustScope | None],
) -> bool:
    """Whether `entry` belongs to `current`'s repository (including verified worktrees) or directory."""
    workspace = Path(entry.workspace)
    if not workspace.is_absolute():
        return False
    if entry.workspace not in cache:
        cache[entry.workspace] = trust_scope(workspace) if workspace.exists() else None
    entry_scope = cache[entry.workspace]
    if entry_scope is not None:
        return entry_scope.repository == current.repository and entry_scope.key == current.key
    if common_git is not None:
        if entry.checkout is not None:
            return Path(entry.checkout.repository).resolve() == common_git
        # Legacy sessions saved before `checkout` existed, e.g. a removed `.worktrees/<name>` checkout.
        return workspace.is_relative_to(current.key)
    return not current.repository and workspace == current.key


def _repo_summaries(entries: Sequence[ConversationSummary], workspace: Path) -> list[ConversationSummary]:
    """The entries in `workspace`'s repository or directory, preserving `entries` order."""
    current = trust_scope(workspace)
    common_git = _common_git_dir(current)
    cache: dict[str, TrustScope | None] = {}
    return [entry for entry in entries if _in_scope(entry, current=current, common_git=common_git, cache=cache)]


def _utc(timestamp: datetime) -> datetime:
    return timestamp if timestamp.tzinfo is not None else timestamp.replace(tzinfo=UTC)


async def has_repo_sessions(sessions: SessionCatalog, *, workspace: Path) -> bool:
    """Whether `sessions` holds at least one non-empty saved conversation for `workspace`'s repository."""
    entries = await sessions.listing(limit=_SCAN_LIMIT, archived=None)
    matched = await to_thread.run_sync(_repo_summaries, entries, workspace)
    return any(entry.message_count > 0 for entry in matched)


class RepoHistorySource:
    """`HistorySource` scoped to the current conversation and saved sessions in the same repository.

    Prefers step-store snapshots so compaction-dropped messages and mid-run steps stay searchable,
    and falls back to `SessionCatalog.saved()` for saved repository conversations without step runs
    (such as imported sessions, forked copies, or sessions created with step persistence off).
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
        self._allowed_step_runs: frozenset[str] = frozenset()
        self._allowed_session_runs: dict[str, str] = {}

    async def list_runs(self) -> list[RunRecord]:
        """Persisted runs belonging to the current conversation or saved sessions in this repository."""
        entries = await self._sessions.listing(limit=_SCAN_LIMIT, archived=None)
        matched = await to_thread.run_sync(_repo_summaries, entries, self._workspace())
        current_id = self._conversation_id()
        selected = matched[:_MAX_REPO_SESSIONS]
        selected_ids = {entry.id for entry in selected}
        if (
            current_id not in selected_ids
            and (current_entry := next((entry for entry in entries if entry.id == current_id), None)) is not None
        ):
            selected = [*selected[: _MAX_REPO_SESSIONS - 1], current_entry]
        allowed_conversations = {entry.id for entry in selected} | {current_id}

        runs: list[RunRecord] = []
        covered_conversations: set[str] = set()
        step_run_ids: set[str] = set()
        if self._snapshot_source is not None:
            for run in await self._snapshot_source.list_runs():
                if run.conversation_id is not None and run.conversation_id in allowed_conversations:
                    runs.append(run)
                    step_run_ids.add(run.run_id)
                    covered_conversations.add(run.conversation_id)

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

        self._allowed_step_runs = frozenset(step_run_ids)
        self._allowed_session_runs = session_runs
        runs.sort(key=lambda run: _utc(run.started_at))
        return runs

    async def run_history(self, *, run_id: str) -> list[ModelMessage]:
        """Durable message record for an authorized run in scope; returns `[]` for anything else."""
        if run_id in self._allowed_step_runs and self._snapshot_source is not None:
            return await self._snapshot_source.run_history(run_id=run_id)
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
