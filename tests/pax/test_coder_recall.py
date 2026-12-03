"""Repo-scoped `ConversationSearch` recall in `coder`, worktree boundaries, caching, and opt-out."""

from __future__ import annotations

import io
from collections.abc import Sequence
from dataclasses import replace
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest
from rich.console import Console

from pydantic_ai import Agent
from pydantic_ai.capabilities import LocalWorkspace
from pydantic_ai.messages import (
    CompactionPart,
    ModelMessage,
    ModelRequest,
    ModelResponse,
    TextPart,
    ToolCallPart,
    ToolReturnPart,
)
from pydantic_ai.models.function import AgentInfo, FunctionModel
from pydantic_ai.models.test import TestModel
from pydantic_ai_harness.compaction import SlidingWindowCompaction
from pydantic_ai_harness.compaction._summary import SUMMARY_METADATA_KEY
from pydantic_ai_harness.conversation_search import ConversationSearch, SnapshotHistorySource
from pydantic_ai_harness.step_persistence import (
    ContinuableSnapshot,
    InMemoryStepStore,
    RunRecord,
    StepPersistence,
)
from pydantic_ai_harness.step_persistence.conversations import (
    ConversationOrder,
    ConversationSummary,
    GitCheckout,
    SavedConversation,
    SqliteSessionStore,
)
from pydantic_ai_pax.app import open_stock_agent
from pydantic_ai_pax.builtin_plugins import coder_recall
from pydantic_ai_pax.builtin_plugins.coder import CoderPlugin, CoderSettings
from pydantic_ai_pax.builtin_plugins.coder_recall import (
    REPO_RECALL_INSTRUCTIONS,
    RepoHistorySource,
    recall_capabilities,
)
from pydantic_ai_pax.cli.command_context import CommandContext
from pydantic_ai_pax.config import Settings
from pydantic_ai_pax.config.settings_store import SettingsStore
from pydantic_ai_pax.plugins import JsonValue, PluginHost, SessionCatalog, Transcript, collect
from pydantic_ai_pax.runtime.session import Session, SessionStepStore, step_store
from pydantic_ai_pax.runtime.sessions import Sessions
from tests.function_model_prefix import COMPACTION_REWRITES_HISTORY


def _init_repo(path: Path) -> Path:
    (path / '.git').mkdir(parents=True)
    return path.resolve()


def _init_linked_worktree(main_repo: Path, worktree: Path, name: str = 'wt', *, relative_gitdir: bool = False) -> Path:
    worktree.mkdir(parents=True)
    wt_gitdir = main_repo / '.git' / 'worktrees' / name
    wt_gitdir.mkdir(parents=True)
    (worktree / '.git').write_text(f'gitdir: {wt_gitdir}\n', encoding='utf-8')
    gitdir_target = Path('..') / '..' / '..' / '..' / worktree.name / '.git' if relative_gitdir else worktree / '.git'
    (wt_gitdir / 'gitdir').write_text(f'{gitdir_target}\n', encoding='utf-8')
    (wt_gitdir / 'commondir').write_text('../..\n', encoding='utf-8')
    return worktree.resolve()


def _exchange(prompt: str, reply: str) -> list[ModelMessage]:
    return [ModelRequest.user_text_prompt(prompt), ModelResponse(parts=[TextPart(reply)])]


class _StoreCatalog:
    """Thin `SessionCatalog` adapter over `SqliteSessionStore` for recall tests."""

    def __init__(self, store: SqliteSessionStore) -> None:
        self._store = store

    @property
    def follows_workspace(self) -> bool:
        return False  # pragma: no cover

    async def listing(
        self,
        *,
        query: str = '',
        limit: int = 200,
        archived: bool | None = False,
        order_by: ConversationOrder = 'updated_at',
    ) -> list[ConversationSummary]:
        return await self._store.listing(query=query, limit=limit, archived=archived, order_by=order_by)

    async def saved(self, conversation_id: str) -> SavedConversation:
        return await self._store.get(conversation_id=conversation_id)

    async def rename(self, conversation_id: str, title: str) -> None:
        raise NotImplementedError  # pragma: no cover

    async def delete(self, conversation_id: str) -> None:
        raise NotImplementedError  # pragma: no cover

    async def fork(self, conversation_id: str) -> ConversationSummary:
        raise NotImplementedError  # pragma: no cover

    async def archive(self, conversation_id: str) -> ConversationSummary:
        return await self._store.set_archived(conversation_id=conversation_id, archived=True)

    async def unarchive(self, conversation_id: str) -> ConversationSummary:
        raise NotImplementedError  # pragma: no cover


async def _record_step_run(
    steps: SessionStepStore | InMemoryStepStore,
    *,
    run_id: str,
    conversation_id: str | None,
    messages: Sequence[ModelMessage],
    started_at: datetime | None = None,
    step_index: int = 0,
) -> None:
    await steps.register_run(
        RunRecord(
            run_id=run_id,
            conversation_id=conversation_id,
            started_at=started_at or datetime.now(UTC),
        )
    )
    await steps.save_snapshot(
        ContinuableSnapshot(
            run_id=run_id,
            conversation_id=conversation_id,
            step_index=step_index,
            messages=list(messages),
        )
    )


async def _run_search(
    *,
    host: PluginHost[None],
    query: str,
    run_id: str | None = None,
) -> tuple[str, str]:
    """Run `CoderPlugin`'s `search_conversation_history` tool through a real `Agent` and return `(result, instructions)`."""
    plugin = CoderPlugin[None].from_host(host)
    await plugin.prepare()
    loaded = collect(plugin)
    seen_instructions: list[str] = []
    args: dict[str, str] = {'query': query}
    if run_id is not None:
        args['run_id'] = run_id

    def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        seen_instructions.append(info.instructions or '')
        if len(messages) == 1:
            return ModelResponse(parts=[ToolCallPart('search_conversation_history', args)])
        return ModelResponse(parts=[TextPart('done')])

    agent = Agent(FunctionModel(respond), deps_type=type(None))
    result = await agent.run(
        'recall',
        conversation_id=host.conversation.conversation_id,
        capabilities=[*loaded.capabilities, LocalWorkspace(host.workspace)],
    )
    [tool_return] = [
        part
        for message in result.all_messages()
        if isinstance(message, ModelRequest)
        for part in message.parts
        if isinstance(part, ToolReturnPart) and part.tool_name == 'search_conversation_history'
    ]
    assert isinstance(tool_return.content, str)
    return tool_return.content, seen_instructions[0]


def _coder_host(
    *,
    workspace: Path,
    conversation_id: str,
    steps: SessionStepStore | InMemoryStepStore | None,
    sessions: SessionCatalog | None,
    extra_settings: dict[str, JsonValue] | None = None,
) -> PluginHost[None]:
    transcript = Transcript(conversation_id=conversation_id)
    transcript.step_store = steps
    settings: dict[str, JsonValue] = {'repo_context': False, 'sub_agents': False, 'skill_folders': []}
    if extra_settings:
        settings.update(extra_settings)
    return PluginHost[None](
        name='coder',
        console=Console(file=io.StringIO()),
        settings=settings,
        conversation=transcript,
        sessions=sessions,
        workspace=lambda: workspace,
    )


async def test_recalls_same_repo_worktree_subdir_removed_and_archived_only(tmp_path: Path) -> None:
    """Repo recall includes main, subdir, verified worktrees, verified removed checkouts, and archived sessions; excludes other/nested/forged repos."""
    store = SqliteSessionStore(database=tmp_path / 'sessions.db')
    steps = step_store(store)
    catalog = _StoreCatalog(store)

    repo = _init_repo(tmp_path / 'repo')
    subdir = repo / 'packages' / 'app'
    subdir.mkdir(parents=True)
    wt = _init_linked_worktree(repo, tmp_path / 'repo-wt')

    # Removed external worktree still listed in `repo/.git/worktrees/*/gitdir` (absolute and relative).
    removed_linked_wt = (tmp_path / 'removed-linked-wt').resolve()
    gone_gitdir = repo / '.git' / 'worktrees' / 'gone-abs'
    gone_gitdir.mkdir(parents=True)
    (gone_gitdir / 'gitdir').write_text(f'{removed_linked_wt / ".git"}\n', encoding='utf-8')

    removed_rel_wt = _init_linked_worktree(repo, tmp_path / 'removed-rel-wt', name='gone-rel', relative_gitdir=True)
    (removed_rel_wt / '.git').unlink()
    removed_rel_wt.rmdir()

    # Non-directory / empty / non-.git entries under `.git/worktrees` are ignored cleanly.
    (repo / '.git' / 'worktrees' / 'stray-file').write_text('ignored', encoding='utf-8')
    empty_wt = repo / '.git' / 'worktrees' / 'empty-wt'
    empty_wt.mkdir()
    (empty_wt / 'gitdir').write_text('\n', encoding='utf-8')
    weird_wt = repo / '.git' / 'worktrees' / 'weird-wt'
    weird_wt.mkdir()
    (weird_wt / 'gitdir').write_text(f'{tmp_path / "not-a-dot-git"}\n', encoding='utf-8')

    other_repo = _init_repo(tmp_path / 'other-repo')
    nested_repo = _init_repo(repo / 'vendor' / 'nested')

    # A nested repo whose `.git` was later removed while its directory remained on disk.
    nested_stripped = repo / 'vendor' / 'nested-stripped'
    nested_stripped.mkdir(parents=True)

    # A directory with a forged `.git` file pointing at `repo`'s worktrees without a back-pointer.
    forged = tmp_path / 'forged'
    forged.mkdir()
    (forged / '.git').write_text(f'gitdir: {repo / ".git" / "worktrees" / "wt"}\n', encoding='utf-8')

    removed_pax_wt = repo / '.worktrees' / 'old-wt'
    removed_subdir = repo / 'packages' / 'deleted-sub'
    removed_other_wt = tmp_path / 'removed-other-wt'
    forged_deleted = tmp_path / 'forged-deleted'
    spoofed_outside = tmp_path / 'spoofed-outside'
    legacy_removed_nested = repo / 'vendor' / 'legacy-nested'
    legacy_outside = tmp_path / 'unrelated-gone'

    base_time = datetime(2026, 6, 1, 12, 0, tzinfo=UTC)
    cases = [
        ('conv-main', str(repo), None, 'run-main', 'alpha-main-token', False),
        ('conv-main-2', str(repo), None, 'run-main-2', 'alpha-cached-workspace-token', False),
        ('conv-subdir', str(subdir), None, 'run-subdir', 'alpha-subdir-token', False),
        ('conv-wt', str(wt), None, 'run-wt', 'alpha-worktree-token', True),
        (
            'conv-removed-pax-wt',
            str(removed_pax_wt),
            GitCheckout(repository=str(repo / '.git'), name='repo', root=str(removed_pax_wt), branch='feat'),
            'run-removed-pax-wt',
            'alpha-removed-pax-wt-token',
            False,
        ),
        (
            'conv-removed-linked',
            str(removed_linked_wt),
            GitCheckout(repository=str(repo / '.git'), name='repo', root=str(removed_linked_wt), branch='feat'),
            'run-removed-linked',
            'alpha-removed-linked-token',
            False,
        ),
        (
            'conv-removed-rel',
            str(removed_rel_wt),
            GitCheckout(repository=str(repo / '.git'), name='repo', root=str(removed_rel_wt), branch='feat'),
            'run-removed-rel',
            'alpha-removed-rel-token',
            False,
        ),
        (
            'conv-removed-subdir',
            str(removed_subdir),
            GitCheckout(repository=str(repo / '.git'), name='repo', root=str(repo), branch='main'),
            'run-removed-subdir',
            'alpha-removed-subdir-token',
            False,
        ),
        (
            'conv-nested-stripped',
            str(nested_stripped),
            GitCheckout(repository=str(nested_stripped / '.git'), name='nested', root=str(nested_stripped)),
            'run-nested-stripped',
            'alpha-nested-stripped-token',
            False,
        ),
        (
            'conv-forged-deleted',
            str(forged_deleted),
            GitCheckout(repository=str(repo / '.git'), name='repo', root=str(forged_deleted), branch='feat'),
            'run-forged-deleted',
            'alpha-forged-deleted-token',
            False,
        ),
        (
            'conv-spoofed-outside',
            str(spoofed_outside),
            GitCheckout(repository=str(repo / '.git'), name='repo', root=str(repo), branch='main'),
            'run-spoofed-outside',
            'alpha-spoofed-outside-token',
            False,
        ),
        (
            'conv-removed-other',
            str(removed_other_wt),
            GitCheckout(repository=str(other_repo / '.git'), name='other', root=str(removed_other_wt), branch='main'),
            'run-removed-other',
            'alpha-removed-other-token',
            False,
        ),
        (
            'conv-legacy-nested',
            str(legacy_removed_nested),
            None,
            'run-legacy-nested',
            'alpha-legacy-nested-token',
            False,
        ),
        ('conv-legacy-out', str(legacy_outside), None, 'run-legacy-out', 'alpha-legacy-out-token', False),
        ('conv-other', str(other_repo), None, 'run-other', 'alpha-other-repo-token', False),
        ('conv-nested', str(nested_repo), None, 'run-nested', 'alpha-nested-repo-token', False),
        ('conv-forged', str(forged), None, 'run-forged', 'alpha-forged-token', False),
        ('conv-relative', 'relative/old/path', None, 'run-relative', 'alpha-relative-token', False),
    ]
    for index, (conv_id, ws, checkout, run_id, token, archive) in enumerate(cases):
        msgs = _exchange(f'Discuss {token}', f'Recorded {token}')
        await store.save(summary=ConversationSummary(id=conv_id, workspace=ws, checkout=checkout), messages=msgs)
        if archive:
            await catalog.archive(conv_id)
        await _record_step_run(
            steps,
            run_id=run_id,
            conversation_id=conv_id,
            messages=msgs,
            started_at=base_time + timedelta(minutes=index),
        )
    # Unlabelled run and delegated-task-like run (conversation_id not in repo) stay out of scope.
    await _record_step_run(
        steps, run_id='run-unlabelled', conversation_id=None, messages=_exchange('alpha-unlabelled', 'no')
    )
    await _record_step_run(
        steps, run_id='run-task', conversation_id='task-id-999', messages=_exchange('alpha-task-token', 'no')
    )

    host = _coder_host(workspace=wt, conversation_id='conv-current', steps=steps, sessions=catalog)
    output, instructions = await _run_search(host=host, query='alpha')

    assert REPO_RECALL_INSTRUCTIONS in instructions
    for expected in (
        'alpha-main-token',
        'alpha-cached-workspace-token',
        'alpha-subdir-token',
        'alpha-worktree-token',
        'alpha-removed-pax-wt-token',
        'alpha-removed-linked-token',
        'alpha-removed-rel-token',
        'alpha-removed-subdir-token',
    ):
        assert expected in output
    for forbidden in (
        'alpha-other-repo-token',
        'alpha-nested-repo-token',
        'alpha-nested-stripped-token',
        'alpha-forged-token',
        'alpha-forged-deleted-token',
        'alpha-spoofed-outside-token',
        'alpha-removed-other-token',
        'alpha-legacy-nested-token',
        'alpha-legacy-out-token',
        'alpha-relative-token',
        'alpha-unlabelled',
        'alpha-task-token',
    ):
        assert forbidden not in output

    # Requesting an out-of-repo run_id explicitly fails closed.
    blocked, _ = await _run_search(host=host, query='alpha-other-repo-token', run_id='run-other')
    assert "No persisted history for run 'run-other'." in blocked

    # A session opened inside the forged directory cannot reach the victim repo's live or removed sessions.
    forged_host = _coder_host(workspace=forged, conversation_id='conv-forged-live', steps=steps, sessions=catalog)
    forged_out, _ = await _run_search(host=forged_host, query='alpha')
    assert 'alpha-forged-token' in forged_out
    assert 'alpha-main-token' not in forged_out
    assert 'alpha-removed-pax-wt-token' not in forged_out
    assert 'alpha-forged-deleted-token' not in forged_out


async def test_outside_git_matches_exact_directory_only_and_handles_missing_dir(tmp_path: Path) -> None:
    store = SqliteSessionStore(database=tmp_path / 'sessions.db')
    steps = step_store(store)
    catalog = _StoreCatalog(store)

    folder = (tmp_path / 'plain-a').resolve()
    sibling = (tmp_path / 'plain-b').resolve()
    child = folder / 'sub'
    gone_same = (tmp_path / 'plain-gone').resolve()
    gone_other = (tmp_path / 'plain-gone-other').resolve()
    folder.mkdir()
    sibling.mkdir()
    child.mkdir()

    # A repo with no `.git/worktrees` directory also checks the empty worktrees branch.
    bare_repo = _init_repo(tmp_path / 'bare-repo')
    await store.save(
        summary=ConversationSummary(id='c-bare', workspace=str(bare_repo)),
        messages=_exchange('Note zebra-bare', 'Saved zebra-bare'),
    )

    for conv_id, ws, checkout, token in (
        ('c-same', str(folder), None, 'zebra-same'),
        (
            'c-former-repo',
            str(folder),
            GitCheckout(repository=str(folder / '.git'), name='plain-a', root=str(folder)),
            'zebra-former-repo',
        ),
        ('c-sib', str(sibling), None, 'zebra-sibling'),
        ('c-sub', str(child), None, 'zebra-child'),
        ('c-gone-same', str(gone_same), None, 'zebra-gone-same'),
        ('c-gone-other', str(gone_other), None, 'zebra-gone-other'),
    ):
        msgs = _exchange(f'Note {token}', f'Saved {token}')
        await store.save(summary=ConversationSummary(id=conv_id, workspace=ws, checkout=checkout), messages=msgs)
        await _record_step_run(steps, run_id=f'run-{conv_id}', conversation_id=conv_id, messages=msgs)

    host = _coder_host(workspace=folder, conversation_id='c-now', steps=steps, sessions=catalog)
    output, _ = await _run_search(host=host, query='zebra')
    assert 'zebra-same' in output
    assert 'zebra-former-repo' not in output
    assert 'zebra-sibling' not in output
    assert 'zebra-child' not in output
    assert 'zebra-gone-same' not in output

    gone_host = _coder_host(workspace=gone_same, conversation_id='c-gone-now', steps=steps, sessions=catalog)
    gone_output, _ = await _run_search(host=gone_host, query='zebra')
    assert 'zebra-gone-same' in gone_output
    assert 'zebra-gone-other' not in gone_output

    bare_host = _coder_host(workspace=bare_repo, conversation_id='c-bare-now', steps=steps, sessions=catalog)
    bare_output, _ = await _run_search(host=bare_host, query='zebra-bare')
    assert 'zebra-bare' in bare_output


async def test_falls_back_to_saved_sessions_without_usable_snapshots_and_strips_summaries(tmp_path: Path) -> None:
    """Saved sessions with no step runs, 0 snapshots, or summary-only snapshots fall back to `sessions.saved()`."""
    store = SqliteSessionStore(database=tmp_path / 'sessions.db')
    steps = step_store(store)
    catalog = _StoreCatalog(store)
    repo = _init_repo(tmp_path / 'repo')

    summary_only: list[ModelMessage] = [
        ModelRequest(
            parts=[
                CompactionPart(
                    content='summary-artifact-secret',
                    metadata={SUMMARY_METADATA_KEY: True},
                )
            ]
        )
    ]
    compacted_messages: list[ModelMessage] = [
        *summary_only,
        *_exchange('Remember quartz-fallback-detail', 'Noted quartz-fallback-detail'),
    ]
    await store.save(
        summary=ConversationSummary(id='conv-imported', workspace=str(repo)),
        messages=compacted_messages,
    )
    await store.save(
        summary=ConversationSummary(id='conv-no-snapshots', workspace=str(repo)),
        messages=_exchange('Remember quartz-zero-snap', 'Noted quartz-zero-snap'),
    )
    await store.save(
        summary=ConversationSummary(id='conv-summary-only-snap', workspace=str(repo)),
        messages=_exchange('Remember quartz-compacted-only', 'Noted quartz-compacted-only'),
    )
    await store.save(summary=ConversationSummary(id='conv-empty', workspace=str(repo)), messages=[])

    # Register a step run with zero snapshots and one whose only snapshot is a summary artifact.
    await steps.register_run(RunRecord(run_id='run-empty', conversation_id='conv-no-snapshots'))
    await _record_step_run(
        steps, run_id='run-summary-only', conversation_id='conv-summary-only-snap', messages=summary_only
    )

    # With step_store attached, conversations whose registered runs yielded no messages still fall back to saved messages.
    with_steps_host = _coder_host(workspace=repo, conversation_id='conv-now', steps=steps, sessions=catalog)
    with_steps_out, _ = await _run_search(host=with_steps_host, query='quartz')
    assert 'quartz-fallback-detail' in with_steps_out
    assert 'quartz-zero-snap' in with_steps_out
    assert 'quartz-compacted-only' in with_steps_out

    # `step_store=None` exercises the pure SessionCatalog path as well.
    host = _coder_host(workspace=repo, conversation_id='conv-now', steps=None, sessions=catalog)
    output, _ = await _run_search(host=host, query='quartz-fallback-detail')
    assert 'quartz-fallback-detail' in output
    assert 'conversation: conv-imported' in output

    summary_search, _ = await _run_search(host=host, query='summary-artifact-secret')
    assert 'No matches' in summary_search

    # Direct `RepoHistorySource` checks: fail-closed on unauthorized run_id and graceful LookupError on deleted session.
    source = RepoHistorySource(
        step_store=None,
        sessions=catalog,
        workspace=lambda: repo,
        conversation_id=lambda: 'conv-now',
    )
    runs = await source.list_runs()
    assert {run.run_id for run in runs} == {
        'session:conv-imported',
        'session:conv-no-snapshots',
        'session:conv-summary-only-snap',
    }
    assert await source.run_history(run_id='session:unauthorized') == []

    saved_conv = await store.get(conversation_id='conv-imported')
    await store.delete(source=saved_conv.summary)
    assert await source.run_history(run_id='session:conv-imported') == []


async def test_caches_idle_step_runs_invalidates_on_update_and_refreshes_live_runs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Idle earlier step runs are cached across searches, invalidated on revision bump, pruned on delete, and live runs stay fresh."""
    store = SqliteSessionStore(database=tmp_path / 'sessions.db')
    steps = InMemoryStepStore()
    catalog = _StoreCatalog(store)
    repo = _init_repo(tmp_path / 'repo')

    idle_summary = await store.save(
        summary=ConversationSummary(id='conv-idle', workspace=str(repo), outcome='completed'),
        messages=_exchange('v1-idle-note', 'ok'),
    )
    await _record_step_run(
        steps, run_id='run-idle', conversation_id='conv-idle', messages=_exchange('v1-idle-note', 'ok')
    )
    await store.save(
        summary=ConversationSummary(id='conv-running', workspace=str(repo), outcome='running'),
        messages=_exchange('live-other', 'ok'),
    )
    await _record_step_run(
        steps, run_id='run-running', conversation_id='conv-running', messages=_exchange('live-other', 'ok')
    )
    await _record_step_run(
        steps, run_id='run-current', conversation_id='conv-now', messages=_exchange('current-step', 'ok')
    )

    calls: list[str] = []
    original_run_history = SnapshotHistorySource.run_history

    async def tracked_run_history(self: SnapshotHistorySource, *, run_id: str) -> list[ModelMessage]:
        calls.append(run_id)
        return await original_run_history(self, run_id=run_id)

    monkeypatch.setattr(SnapshotHistorySource, 'run_history', tracked_run_history)

    source = RepoHistorySource(
        step_store=steps,
        sessions=catalog,
        workspace=lambda: repo,
        conversation_id=lambda: 'conv-now',
    )

    # First search populates the cache for `run-idle` and reads live runs fresh.
    await source.list_runs()
    assert calls == ['run-idle', 'run-running', 'run-current']

    # Second search hits cache for `run-idle`, only refreshing `run-running` and `run-current`.
    calls.clear()
    await source.list_runs()
    assert calls == ['run-running', 'run-current']
    assert 'v1-idle-note' in str(await source.run_history(run_id='run-idle'))

    # Updating `conv-idle` bumps its revision and invalidates its cached history.
    updated_msgs = _exchange('v2-idle-note', 'ok')
    updated_summary = await store.save(summary=replace(idle_summary, outcome='completed'), messages=updated_msgs)
    await steps.save_snapshot(
        ContinuableSnapshot(run_id='run-idle', conversation_id='conv-idle', step_index=1, messages=updated_msgs)
    )
    calls.clear()
    await source.list_runs()
    assert calls == ['run-idle', 'run-running', 'run-current']
    assert 'v2-idle-note' in str(await source.run_history(run_id='run-idle'))

    # Deleting `conv-idle` removes it from scope and prunes its stale cache entry.
    await store.delete(source=updated_summary)
    await source.list_runs()
    assert await source.run_history(run_id='run-idle') == []


@pytest.mark.moves_cache_prefix(reason=COMPACTION_REWRITES_HISTORY)
async def test_recovers_compaction_dropped_messages_in_current_conversation(tmp_path: Path) -> None:
    """Pre-compaction turns persisted by `StepPersistence` remain searchable via `coder` after compaction drops them."""
    store = SqliteSessionStore(database=tmp_path / 'sessions.db')
    steps = step_store(store)
    catalog = _StoreCatalog(store)
    repo = _init_repo(tmp_path / 'repo')
    conv_id = 'conv-compacted'

    # Run 1 writes a detail in turn 2 that sliding-window compaction drops before turn 3.
    agent_step1 = Agent(
        TestModel(custom_output_text='Acknowledged cobalt-port-9443.'),
        deps_type=type(None),
        capabilities=[StepPersistence(store=steps, capture_frontier=True)],
    )
    first = await agent_step1.run('Start session.', conversation_id=conv_id)
    second = await agent_step1.run(
        'Use cobalt-port-9443 for the proxy.',
        message_history=first.all_messages(),
        conversation_id=conv_id,
    )

    # Compact down to the tail, then search from a follow-up turn using `CoderPlugin`.
    host = _coder_host(workspace=repo, conversation_id=conv_id, steps=steps, sessions=catalog)
    plugin = CoderPlugin[None].from_host(host)
    await plugin.prepare()
    loaded = collect(plugin)

    def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        # Confirm compaction actually dropped the original detail from the live messages.
        if not any(
            isinstance(part, ToolReturnPart) and part.tool_name == 'search_conversation_history'
            for message in messages
            if isinstance(message, ModelRequest)
            for part in message.parts
        ):
            assert 'cobalt-port-9443' not in str(messages)
            return ModelResponse(parts=[ToolCallPart('search_conversation_history', {'query': 'cobalt-port-9443'})])
        return ModelResponse(parts=[TextPart('Recovered cobalt-port-9443')])

    agent = Agent(FunctionModel(respond), deps_type=type(None))
    result = await agent.run(
        'What port did we pick?',
        message_history=second.all_messages(),
        conversation_id=conv_id,
        capabilities=[
            SlidingWindowCompaction[None](max_messages=2, keep_messages=1),
            StepPersistence[None](store=steps, capture_frontier=True),
            *loaded.capabilities,
            LocalWorkspace(repo),
        ],
    )
    returns = [
        str(part.content)
        for message in result.all_messages()
        if isinstance(message, ModelRequest)
        for part in message.parts
        if isinstance(part, ToolReturnPart) and part.tool_name == 'search_conversation_history'
    ]
    assert any('cobalt-port-9443' in content for content in returns)


async def test_session_cap_keeps_current_conversation_and_handles_naive_timestamps(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """When repo sessions exceed `_MAX_REPO_SESSIONS`, the current conversation stays in scope and naive timestamps sort."""
    monkeypatch.setattr(coder_recall, '_MAX_REPO_SESSIONS', 2)
    store = SqliteSessionStore(database=tmp_path / 'sessions.db')
    steps = InMemoryStepStore()
    catalog = _StoreCatalog(store)
    repo = _init_repo(tmp_path / 'repo')
    other = _init_repo(tmp_path / 'other')

    # Save an older conversation in `other` (simulating a resumed session from another directory) plus 2 newer repo sessions.
    await store.save(
        summary=ConversationSummary(id='conv-resumed', workspace=str(other)),
        messages=_exchange('resumed-needle', 'resumed-reply'),
    )
    await store.save(
        summary=ConversationSummary(id='conv-new-1', workspace=str(repo)),
        messages=_exchange('new-1', 'ok'),
    )
    await store.save(
        summary=ConversationSummary(id='conv-new-2', workspace=str(repo)),
        messages=_exchange('new-2', 'ok'),
    )
    # Naive timestamp on the kept repo session verifies UTC normalization during sorting against aware timestamps.
    await _record_step_run(
        steps,
        run_id='run-naive',
        conversation_id='conv-new-2',
        messages=_exchange('naive-ts', 'ok'),
        started_at=datetime(2026, 5, 1, 10, 0),
    )

    source = RepoHistorySource(
        step_store=steps,
        sessions=catalog,
        workspace=lambda: repo,
        conversation_id=lambda: 'conv-resumed',
    )
    runs = await source.list_runs()
    assert [run.run_id for run in runs] == ['run-naive', 'session:conv-resumed']
    assert {run.conversation_id for run in runs} == {'conv-new-2', 'conv-resumed'}


async def test_real_sessions_catalog_searches_without_triggering_namer_backfill(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Driving recall against a real `Sessions` catalog reads `sessions.store` directly without calling `namer.backfill`."""
    store = SqliteSessionStore(database=tmp_path / 'sessions.db')
    steps = step_store(store)
    repo = _init_repo(tmp_path / 'repo')
    other = _init_repo(tmp_path / 'other')

    # Untitled conversations in both repos that `Sessions.listing()` would queue for naming.
    await store.save(
        summary=ConversationSummary(id='conv-repo-untitled', workspace=str(repo), title_source='fallback'),
        messages=_exchange('Remember beryl-real-sessions', 'Noted beryl-real-sessions'),
    )
    await store.save(
        summary=ConversationSummary(id='conv-other-untitled', workspace=str(other), title_source='fallback'),
        messages=_exchange('Remember beryl-other-repo', 'Noted beryl-other-repo'),
    )

    session = Session[None, str](
        Agent(TestModel(), deps_type=type(None)),
        deps=None,
        conversations=store,
        workspace=repo,
    )
    sessions = Sessions(
        session=session,
        store=store,
        context=CommandContext(
            settings=Settings(session_namer=True),
            store=SettingsStore(tmp_path / 'config.db'),
            apply_setting=lambda _key, _settings: None,
        ),
    )
    try:
        backfill_calls: list[int] = []
        original_backfill = sessions.namer.backfill

        def spy_backfill(entries: Sequence[ConversationSummary], *, client: object) -> None:
            backfill_calls.append(len(entries))

        monkeypatch.setattr(sessions.namer, 'backfill', spy_backfill)

        host = _coder_host(workspace=repo, conversation_id=session.conversation_id, steps=steps, sessions=sessions)
        output, _ = await _run_search(host=host, query='beryl')

        assert 'beryl-real-sessions' in output
        assert 'beryl-other-repo' not in output
        assert backfill_calls == []

        # Sanity check: calling `sessions.listing()` directly DOES invoke `namer.backfill`.
        await sessions.listing(archived=None)
        assert len(backfill_calls) == 1
        monkeypatch.setattr(sessions.namer, 'backfill', original_backfill)
    finally:
        sessions.close()


async def test_session_recall_setting_disables_tool_when_false(tmp_path: Path) -> None:
    """`CoderSettings.session_recall` defaults to `True`; setting it to `False` omits `search_conversation_history`."""
    assert CoderSettings().session_recall is True
    store = SqliteSessionStore(database=tmp_path / 'sessions.db')
    steps = step_store(store)
    catalog = _StoreCatalog(store)
    repo = _init_repo(tmp_path / 'repo')

    host = _coder_host(
        workspace=repo,
        conversation_id='conv-disabled',
        steps=steps,
        sessions=catalog,
        extra_settings={'session_recall': False},
    )
    plugin = CoderPlugin[None].from_host(host)
    await plugin.prepare()
    loaded = collect(plugin)

    assert not any(isinstance(cap, ConversationSearch) for cap in loaded.capabilities)
    seen_tools: set[str] = set()
    seen_instructions: list[str] = []

    def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        seen_tools.update(tool.name for tool in info.function_tools)
        seen_instructions.append(info.instructions or '')
        return ModelResponse(parts=[TextPart('ok')])

    agent = Agent(FunctionModel(respond), deps_type=type(None))
    await agent.run(
        'hello',
        conversation_id='conv-disabled',
        capabilities=[*loaded.capabilities, LocalWorkspace(repo)],
    )
    assert 'search_conversation_history' not in seen_tools
    assert REPO_RECALL_INSTRUCTIONS not in seen_instructions[0]


async def test_step_store_without_sessions_uses_conversation_scope_and_stock_agent_omits_recall(tmp_path: Path) -> None:
    """With only `step_store`, `coder` restricts recall to the current conversation; `open_stock_agent` binds no recall."""
    steps = InMemoryStepStore()
    await _record_step_run(steps, run_id='r-here', conversation_id='conv-a', messages=_exchange('topaz-here', 'ok'))
    await _record_step_run(steps, run_id='r-other', conversation_id='conv-b', messages=_exchange('topaz-other', 'ok'))

    host = _coder_host(workspace=tmp_path, conversation_id='conv-a', steps=steps, sessions=None)
    caps = recall_capabilities(host)
    assert len(caps) == 1 and isinstance(caps[0], ConversationSearch) and caps[0].scope == 'conversation'

    output, _ = await _run_search(host=host, query='topaz')
    assert 'topaz-here' in output
    assert 'topaz-other' not in output

    bare_host = _coder_host(workspace=tmp_path, conversation_id='conv-a', steps=None, sessions=None)
    assert recall_capabilities(bare_host) == ()

    # `open_stock_agent` has no session catalog or step store, so it stays isolated from user sessions.
    stock_model = TestModel(call_tools=[])
    async with open_stock_agent(workspace=tmp_path, model=stock_model) as agent:
        await agent.run('hello')
    assert stock_model.last_model_request_parameters is not None
    assert 'search_conversation_history' not in {
        tool.name for tool in stock_model.last_model_request_parameters.function_tools
    }
