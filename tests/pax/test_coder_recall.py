"""Repo-scoped `ConversationSearch` recall in `coder`, worktree boundaries, caching, and opt-out."""

from __future__ import annotations

import io
import re
import sqlite3
import threading
from collections.abc import Sequence
from dataclasses import replace
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import cast

import anyio
import pytest
from rich.console import Console

from pydantic_ai import Agent
from pydantic_ai.capabilities import CompactionThreshold, LocalWorkspace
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
from pydantic_ai_pax.runtime.search_index import open_search_index
from pydantic_ai_pax.runtime.session import Session, SessionStepStore, step_store
from pydantic_ai_pax.runtime.sessions import Sessions
from tests._timeouts import READINESS_WAIT_TIMEOUT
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
        self.saved_calls: list[str] = []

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
        backfill_names: bool = True,
    ) -> list[ConversationSummary]:
        return await self._store.listing(query=query, limit=limit, archived=archived, order_by=order_by)

    async def saved(self, conversation_id: str) -> SavedConversation:
        self.saved_calls.append(conversation_id)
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
        capabilities=[*loaded.capabilities, LocalWorkspace(host.directory)],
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
    model: str | None = None,
    extra_settings: dict[str, JsonValue] | None = None,
) -> PluginHost[None]:
    transcript = Transcript(conversation_id=conversation_id, model=model)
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
        directory=lambda: workspace,
    )


async def test_recalls_same_repo_worktree_subdir_and_removed_excludes_archived_and_other_repos(tmp_path: Path) -> None:
    """Repo recall includes main, subdir, verified worktrees, submodules, and verified removed checkouts; excludes archived, other, nested, and forged repos."""
    store = SqliteSessionStore(database=tmp_path / 'sessions.db')
    steps = step_store(store)
    steps.search_index = open_search_index(store.database)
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

    # A submodule whose `.git` is a file pointing to `repo/.git/modules/sub` (so `common_git` is `None`).
    submodule_gitdir = repo / '.git' / 'modules' / 'sub'
    submodule_gitdir.mkdir(parents=True)
    submodule = (repo / 'libs' / 'sub').resolve()
    submodule.mkdir(parents=True)
    (submodule / '.git').write_text(f'gitdir: {submodule_gitdir}\n', encoding='utf-8')
    submodule_gone = submodule / 'deleted-sub'
    submodule_nested_stripped = submodule / 'nested-stripped'
    submodule_nested_stripped.mkdir(parents=True)

    # Two sibling linked worktrees of a bare repository (`git clone --bare` + `git worktree add`),
    # plus a forged `.git` file pointing directly at `bare.git` without a worktree back-pointer.
    bare_git = (tmp_path / 'bare.git').resolve()
    bare_wt_gitdir = bare_git / 'worktrees' / 'bare-wt'
    bare_wt_gitdir.mkdir(parents=True)
    bare_wt = (tmp_path / 'bare-wt').resolve()
    bare_wt.mkdir(parents=True)
    (bare_wt / '.git').write_text(f'gitdir: {bare_wt_gitdir}\n', encoding='utf-8')
    (bare_wt_gitdir / 'gitdir').write_text(f'{bare_wt / ".git"}\n', encoding='utf-8')
    (bare_wt_gitdir / 'commondir').write_text('../..\n', encoding='utf-8')

    bare_wt_sibling_gitdir = bare_git / 'worktrees' / 'bare-wt-sibling'
    bare_wt_sibling_gitdir.mkdir(parents=True)
    bare_wt_sibling = (tmp_path / 'bare-wt-sibling').resolve()
    bare_wt_sibling.mkdir(parents=True)
    (bare_wt_sibling / '.git').write_text(f'gitdir: {bare_wt_sibling_gitdir}\n', encoding='utf-8')
    (bare_wt_sibling_gitdir / 'gitdir').write_text(f'{bare_wt_sibling / ".git"}\n', encoding='utf-8')
    (bare_wt_sibling_gitdir / 'commondir').write_text('../..\n', encoding='utf-8')

    bare_forged_direct = (tmp_path / 'bare-forged-direct').resolve()
    bare_forged_direct.mkdir(parents=True)
    (bare_forged_direct / '.git').write_text(f'gitdir: {bare_git}\n', encoding='utf-8')

    bare_nested_stripped = bare_wt / 'nested-stripped'
    bare_nested_stripped.mkdir(parents=True)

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
        ('conv-wt', str(wt), None, 'run-wt', 'alpha-worktree-token', False),
        ('conv-archived', str(repo), None, 'run-archived', 'alpha-archived-token', True),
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
            'conv-submodule',
            str(submodule),
            GitCheckout(repository=str(submodule_gitdir), name='sub', root=str(submodule), branch='main'),
            'run-submodule',
            'alpha-submodule-token',
            False,
        ),
        (
            'conv-submodule-gone',
            str(submodule_gone),
            GitCheckout(repository=str(submodule_gitdir), name='sub', root=str(submodule), branch='main'),
            'run-submodule-gone',
            'alpha-submodule-gone-token',
            False,
        ),
        (
            'conv-submodule-nested-stripped',
            str(submodule_nested_stripped),
            GitCheckout(
                repository=str(submodule_nested_stripped / '.git'), name='nested', root=str(submodule_nested_stripped)
            ),
            'run-submodule-nested-stripped',
            'alpha-submodule-nested-stripped-token',
            False,
        ),
        (
            'conv-bare-wt',
            str(bare_wt),
            GitCheckout(repository=str(bare_git), name='bare', root=str(bare_wt), branch='main'),
            'run-bare-wt',
            'alpha-bare-wt-token',
            False,
        ),
        (
            'conv-bare-wt-sibling',
            str(bare_wt_sibling),
            GitCheckout(repository=str(bare_git), name='bare', root=str(bare_wt_sibling), branch='feat'),
            'run-bare-wt-sibling',
            'alpha-bare-wt-sibling-token',
            False,
        ),
        (
            'conv-bare-forged-direct',
            str(bare_forged_direct),
            GitCheckout(repository=str(bare_git), name='bare', root=str(bare_forged_direct), branch='main'),
            'run-bare-forged-direct',
            'alpha-bare-forged-direct-token',
            False,
        ),
        (
            'conv-bare-nested-stripped',
            str(bare_nested_stripped),
            GitCheckout(repository=str(bare_nested_stripped / '.git'), name='nested', root=str(bare_nested_stripped)),
            'run-bare-nested-stripped',
            'alpha-bare-nested-stripped-token',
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
        'alpha-archived-token',
        'alpha-submodule-token',
        'alpha-submodule-gone-token',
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

    # A session inside a submodule (`.git` file, `common_git is None`) recalls its own live sessions,
    # rejects a nested repo whose `.git` was removed, fails closed on removed paths, and stays isolated from parent.
    sub_host = _coder_host(workspace=submodule, conversation_id='conv-sub-live', steps=steps, sessions=catalog)
    sub_out, _ = await _run_search(host=sub_host, query='alpha')
    assert 'alpha-submodule-token' in sub_out
    assert 'alpha-submodule-nested-stripped-token' not in sub_out
    assert 'alpha-submodule-gone-token' not in sub_out
    assert 'alpha-main-token' not in sub_out

    # Sibling linked worktrees of a bare repo share recall, while forged direct `.git` pointers and
    # nested repos whose `.git` was removed stay excluded.
    bare_wt_host = _coder_host(workspace=bare_wt, conversation_id='conv-bare-wt-live', steps=steps, sessions=catalog)
    bare_wt_out, _ = await _run_search(host=bare_wt_host, query='alpha')
    assert 'alpha-bare-wt-token' in bare_wt_out
    assert 'alpha-bare-wt-sibling-token' in bare_wt_out
    assert 'alpha-bare-forged-direct-token' not in bare_wt_out
    assert 'alpha-bare-nested-stripped-token' not in bare_wt_out
    assert 'alpha-main-token' not in bare_wt_out

    # Requesting an out-of-repo run_id explicitly fails closed.
    # The query matches an in-scope run too, so ignoring `run_id` would show it.
    blocked, _ = await _run_search(host=host, query='alpha', run_id='run-other')
    assert "No matches for 'alpha' in persisted history." in blocked
    assert 'alpha-main-token' not in blocked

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


async def test_falls_back_to_saved_sessions_for_missing_or_incomplete_snapshots_and_strips_summaries(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Saved sessions without step runs, with 0/summary-only snapshots, or with dropped later checkpoints stay searchable."""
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
    # Turn 1 was captured in step store, but turn 2's final checkpoint write was dropped while `store.save()` kept it.
    turn1 = _exchange('Remember quartz-early-turn', 'Noted quartz-early-turn')
    turn2 = _exchange('Follow up on turn 2', 'Final answer quartz-dropped-checkpoint')
    await store.save(
        summary=ConversationSummary(id='conv-partial-snaps', workspace=str(repo)),
        messages=[*turn1, *turn2],
    )
    await store.save(summary=ConversationSummary(id='conv-empty', workspace=str(repo)), messages=[])

    # Register step runs: empty, summary-only, and partial (turn 1 only, missing turn 2).
    await steps.register_run(RunRecord(run_id='run-empty', conversation_id='conv-no-snapshots'))
    await _record_step_run(
        steps, run_id='run-summary-only', conversation_id='conv-summary-only-snap', messages=summary_only
    )
    await _record_step_run(steps, run_id='run-partial-1', conversation_id='conv-partial-snaps', messages=turn1)

    with_steps_host = _coder_host(workspace=repo, conversation_id='conv-now', steps=steps, sessions=catalog)
    with_steps_out, _ = await _run_search(host=with_steps_host, query='quartz')
    assert 'quartz-fallback-detail' in with_steps_out
    assert 'quartz-zero-snap' in with_steps_out
    assert 'quartz-compacted-only' in with_steps_out
    assert 'quartz-early-turn' in with_steps_out
    assert 'quartz-dropped-checkpoint' in with_steps_out

    # Harness deduplicates turn 1 even though both `run-partial-1` and `session:conv-partial-snaps` carry it.
    dedup_out, _ = await _run_search(host=with_steps_host, query='early')
    assert re.match(r"^Searched at: \d{4}-\d{2}-\d{2} \d{2}:\d{2} UTC\n\nFound 1 match\(es\) for 'early'", dedup_out)
    assert 'run: run-partial-1' in dedup_out
    assert 'run: session:conv-partial-snaps' not in dedup_out

    # `step_store=None` exercises the pure SessionCatalog path as well.
    host = _coder_host(workspace=repo, conversation_id='conv-now', steps=None, sessions=catalog)
    output, _ = await _run_search(host=host, query='quartz-fallback-detail')
    assert 'quartz-fallback-detail' in output
    assert 'conversation: conv-imported' in output

    summary_search, _ = await _run_search(host=host, query='summary-artifact-secret')
    assert 'No matches' in summary_search

    # Direct `RepoHistorySource` checks: fail-closed on unauthorized run_id and graceful LookupError on concurrent delete.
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
        'session:conv-partial-snaps',
    }
    assert await source.run_history(run_id='session:unauthorized') == []

    # Simulate a conversation deleted between `listing()` and `saved()`; only `conv-imported` is read below.
    async def vanished(conversation_id: str) -> SavedConversation:
        raise LookupError(conversation_id)

    monkeypatch.setattr(catalog, 'saved', vanished)
    fresh_source = RepoHistorySource(
        step_store=None,
        sessions=catalog,
        workspace=lambda: repo,
        conversation_id=lambda: 'conv-now',
    )
    after_vanish = await fresh_source.list_runs()
    # Listed from the listing alone, so the deletion shows only once its messages are read.
    assert 'session:conv-imported' in {run.run_id for run in after_vanish}
    assert await fresh_source.run_history(run_id='session:conv-imported') == []


async def test_a_saved_session_that_never_loads_does_not_hold_up_listing_or_newer_runs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """`list_runs` lists saved sessions without loading them, so newer step runs are still read (#18960).

    Not a VCR test: the catalog is made to hang before any model request, which no provider exchange records.
    """
    store = SqliteSessionStore(database=tmp_path / 'sessions.db')
    steps = InMemoryStepStore()
    catalog = _StoreCatalog(store)
    repo = _init_repo(tmp_path / 'repo')
    t0 = datetime(2026, 6, 1, 12, 0, tzinfo=UTC)
    await store.save(
        summary=ConversationSummary(
            id='conv-old-imported', workspace=str(repo), created_at=t0, updated_at=t0, outcome='completed'
        ),
        messages=_exchange('old-imported-detail', 'ok'),
    )
    await _record_step_run(
        steps,
        run_id='run-newest',
        conversation_id='conv-now',
        messages=_exchange('newest-step-detail', 'ok'),
        started_at=t0 + timedelta(minutes=5),
    )
    loads: list[str] = []

    # Only reached if listing loads saved sessions.
    async def hanging_saved(conversation_id: str) -> SavedConversation:  # pragma: no cover
        loads.append(conversation_id)
        await anyio.Event().wait()
        raise AssertionError('unreachable')

    monkeypatch.setattr(catalog, 'saved', hanging_saved)
    source = RepoHistorySource(
        step_store=steps, sessions=catalog, workspace=lambda: repo, conversation_id=lambda: 'conv-now'
    )
    with anyio.fail_after(READINESS_WAIT_TIMEOUT):
        runs = await source.list_runs()
        assert [run.run_id for run in runs] == ['session:conv-old-imported', 'run-newest']
        assert 'newest-step-detail' in str(await source.run_history(run_id='run-newest'))
    assert loads == []


async def test_caches_idle_and_finished_runs_invalidates_on_update_and_refreshes_active_runs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Finished runs of the current conversation and idle earlier sessions stay cached; active runs refresh live."""
    store = SqliteSessionStore(database=tmp_path / 'sessions.db')
    steps = InMemoryStepStore()
    catalog = _StoreCatalog(store)
    repo = _init_repo(tmp_path / 'repo')

    t0 = datetime(2026, 6, 1, 12, 0, tzinfo=UTC)
    idle_msgs = _exchange('v1-idle-note', 'ok')
    idle_summary = await store.save(
        summary=ConversationSummary(id='conv-idle', workspace=str(repo), outcome='completed'),
        messages=idle_msgs,
    )
    await _record_step_run(steps, run_id='run-idle', conversation_id='conv-idle', messages=idle_msgs, started_at=t0)
    running_msgs = _exchange('live-other', 'ok')
    await store.save(
        summary=ConversationSummary(id='conv-running', workspace=str(repo), outcome='running'),
        messages=running_msgs,
    )
    await _record_step_run(
        steps,
        run_id='run-running',
        conversation_id='conv-running',
        messages=running_msgs,
        started_at=t0 + timedelta(minutes=1),
    )
    # Current conversation has a finished earlier turn (`run-current-1`) and an active turn (`run-current-2`).
    turn1 = _exchange('current-turn-1', 'ok')
    turn2 = [*turn1, *_exchange('current-turn-2', 'working')]
    await store.save(
        summary=ConversationSummary(id='conv-now', workspace=str(repo), outcome='running', run_id='run-current-2'),
        messages=turn2,
    )
    await _record_step_run(
        steps,
        run_id='run-current-1',
        conversation_id='conv-now',
        messages=turn1,
        started_at=t0 + timedelta(minutes=2),
    )
    await _record_step_run(
        steps,
        run_id='run-current-2',
        conversation_id='conv-now',
        messages=turn2,
        started_at=t0 + timedelta(minutes=3),
    )

    step_calls: list[str] = []
    original_run_history = SnapshotHistorySource.run_history

    async def tracked_run_history(self: SnapshotHistorySource, *, run_id: str) -> list[ModelMessage]:
        step_calls.append(run_id)
        return await original_run_history(self, run_id=run_id)

    monkeypatch.setattr(SnapshotHistorySource, 'run_history', tracked_run_history)

    source = RepoHistorySource(
        step_store=steps,
        sessions=catalog,
        workspace=lambda: repo,
        conversation_id=lambda: 'conv-now',
    )

    # First search populates caches for `run-idle`, `conv-idle` saved history, and finished `run-current-1`.
    await _search(source)
    assert step_calls == ['run-idle', 'run-running', 'run-current-1', 'run-current-2']
    assert 'conv-idle' in catalog.saved_calls

    # Second search hits cache for `run-idle`, `conv-idle`, and `run-current-1`; only active runs refresh.
    step_calls.clear()
    catalog.saved_calls.clear()
    await _search(source)
    assert step_calls == ['run-running', 'run-current-2']
    assert 'conv-idle' not in catalog.saved_calls
    assert 'v1-idle-note' in str(await source.run_history(run_id='run-idle'))
    assert 'current-turn-1' in str(await source.run_history(run_id='run-current-1'))

    # Updating `conv-idle` bumps its revision and invalidates both its step cache and saved-session cache.
    updated_msgs = _exchange('v2-idle-note', 'ok')
    updated_summary = await store.save(summary=replace(idle_summary, outcome='completed'), messages=updated_msgs)
    await steps.save_snapshot(
        ContinuableSnapshot(run_id='run-idle', conversation_id='conv-idle', step_index=1, messages=updated_msgs)
    )
    step_calls.clear()
    catalog.saved_calls.clear()
    await _search(source)
    assert step_calls == ['run-idle', 'run-running', 'run-current-2']
    assert 'conv-idle' in catalog.saved_calls
    assert 'v2-idle-note' in str(await source.run_history(run_id='run-idle'))

    # Deleting `conv-idle` removes it from scope and prunes both stale cache entries.
    await store.delete(source=updated_summary)
    await _search(source)
    assert await source.run_history(run_id='run-idle') == []
    assert 'run-idle' not in source._step_cache  # pyright: ignore[reportPrivateUsage]
    assert 'conv-idle' not in source._saved_cache  # pyright: ignore[reportPrivateUsage]
    assert 'run-current-1' in source._step_cache  # pyright: ignore[reportPrivateUsage]


async def _search(source: RepoHistorySource) -> list[list[ModelMessage]]:
    """Read every run `source` lists, as `ConversationSearch` does."""
    return [await source.run_history(run_id=run.run_id) for run in await source.list_runs()]


async def test_cancelling_a_recall_search_stops_waiting_for_the_repository_scan(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A cancelled `list_runs` returns while the repository scan's thread is still running (#19151).

    Not a VCR test: the scan reads only the file system and makes no model request.
    """
    source = RepoHistorySource(
        step_store=None,
        sessions=_StoreCatalog(SqliteSessionStore(database=tmp_path / 'sessions.db')),
        workspace=lambda: tmp_path,
        conversation_id=lambda: 'current',
    )
    scanning, scan_done, listing_done = anyio.Event(), anyio.Event(), anyio.Event()
    release = threading.Event()

    def blocked_scan(entries: Sequence[ConversationSummary], workspace: Path) -> list[ConversationSummary]:
        anyio.from_thread.run_sync(scanning.set)
        release.wait()
        anyio.from_thread.run_sync(scan_done.set)
        return []

    monkeypatch.setattr(coder_recall, '_repo_summaries', blocked_scan)
    scope = anyio.CancelScope()

    async def list_runs() -> None:
        with scope:
            await source.list_runs()
        listing_done.set()

    async with anyio.create_task_group() as tasks:
        tasks.start_soon(list_runs)
        try:
            with anyio.fail_after(READINESS_WAIT_TIMEOUT):
                await scanning.wait()
                scope.cancel()
                # Without abandoning the thread, `list_runs` would wait here until the scan finished.
                await listing_done.wait()
            assert scope.cancelled_caught
            assert not scan_done.is_set()
        finally:
            release.set()
            with anyio.fail_after(READINESS_WAIT_TIMEOUT):
                await scan_done.wait()


class _SlowSession:
    """A saved session in a repository whose catalog reads it in a worker thread a cancel waits for.

    As `SqliteSessionStore.get` does. The read blocks until `release` is set; `loads` records each load started.
    """

    def __init__(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        self.store = SqliteSessionStore(database=tmp_path / 'sessions.db')
        self.catalog = _StoreCatalog(self.store)
        self.repo = _init_repo(tmp_path / 'repo')
        self.source = RepoHistorySource(
            step_store=None, sessions=self.catalog, workspace=lambda: self.repo, conversation_id=lambda: 'conv-now'
        )
        self.loading, self.release, self.finished = threading.Event(), threading.Event(), threading.Event()
        self.loads: list[str] = []
        monkeypatch.setattr(self.catalog, 'saved', self._saved)

    async def save(self, text: str) -> ConversationSummary:
        t0 = datetime(2026, 6, 1, 12, 0, tzinfo=UTC)
        return await self.store.save(
            summary=ConversationSummary(
                id='conv-huge', workspace=str(self.repo), created_at=t0, updated_at=t0, outcome='completed'
            ),
            messages=_exchange(text, 'ok'),
        )

    def _read_row(self) -> None:
        self.loading.set()
        self.release.wait()

    async def _saved(self, conversation_id: str) -> SavedConversation:
        self.loads.append(conversation_id)
        try:
            await anyio.to_thread.run_sync(self._read_row)
            return await self.store.get(conversation_id=conversation_id)
        finally:
            self.finished.set()

    async def read(self) -> list[ModelMessage]:
        with anyio.fail_after(READINESS_WAIT_TIMEOUT):
            return await self.source.run_history(run_id='session:conv-huge')

    async def cancel_a_read(self) -> None:
        """Start a read, cancel it once its load is under way, and check it returned while the load went on."""
        scope = anyio.CancelScope()
        loaded: list[list[ModelMessage]] = []
        read_done = anyio.Event()

        async def read() -> None:
            with scope:
                loaded.append(await self.source.run_history(run_id='session:conv-huge'))
            read_done.set()

        async with anyio.create_task_group() as tasks:
            tasks.start_soon(read)
            try:
                with anyio.fail_after(READINESS_WAIT_TIMEOUT):
                    await anyio.to_thread.run_sync(self.loading.wait, abandon_on_cancel=True)
                    scope.cancel()
                    # Without abandoning the load, `run_history` would wait here until the session was read.
                    await read_done.wait()
                    # Nor does the cancelled read hold one of the event loop's worker threads while the load goes on.
                    assert anyio.to_thread.current_default_thread_limiter().borrowed_tokens == 0
            finally:
                # Released either way, so a read still waiting for the load ends rather than holding the test.
                self.release.set()
        assert scope.cancelled_caught
        assert loaded == []

    async def finish_the_load(self) -> None:
        self.release.set()
        with anyio.fail_after(READINESS_WAIT_TIMEOUT):
            await anyio.to_thread.run_sync(self.finished.wait, abandon_on_cancel=True)


async def test_cancelling_the_load_of_a_saved_session_stops_waiting_for_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A cancelled `run_history` returns while a saved session still loads, so the scan's time limit holds (#20065).

    The next read takes that load's result rather than starting another. Not a VCR test: loading a saved session
    makes no model request.
    """
    slow = _SlowSession(tmp_path, monkeypatch)
    await slow.save('huge-session-detail')
    assert [run.run_id for run in await slow.source.list_runs()] == ['session:conv-huge']
    try:
        await slow.cancel_a_read()
    finally:
        await slow.finish_the_load()
    assert 'huge-session-detail' in str(await slow.read())
    assert slow.loads == ['conv-huge']


async def test_a_session_changed_since_its_load_was_left_running_is_loaded_again(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A load left running for an earlier revision of a session isn't taken for its newer one, which loads afresh.

    Not a VCR test: loading a saved session makes no model request.
    """
    slow = _SlowSession(tmp_path, monkeypatch)
    summary = await slow.save('first-revision-detail')
    await slow.source.list_runs()
    try:
        await slow.cancel_a_read()
    finally:
        await slow.finish_the_load()
    await slow.store.save(summary=summary, messages=_exchange('second-revision-detail', 'ok'))
    await slow.source.list_runs()
    assert 'second-revision-detail' in str(await slow.read())
    assert slow.loads == ['conv-huge', 'conv-huge']


async def test_reads_of_a_saved_session_at_the_same_time_share_one_load(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Two scans reading a saved session together wait for the same load, and both get the session.

    Not a VCR test: loading a saved session makes no model request.
    """
    slow = _SlowSession(tmp_path, monkeypatch)
    await slow.save('shared-load-detail')
    await slow.source.list_runs()
    read: list[list[ModelMessage]] = []

    async def read_once() -> None:
        read.append(await slow.read())

    async with anyio.create_task_group() as tasks:
        tasks.start_soon(read_once)
        tasks.start_soon(read_once)
        try:
            with anyio.fail_after(READINESS_WAIT_TIMEOUT):
                await anyio.to_thread.run_sync(slow.loading.wait, abandon_on_cancel=True)
            await anyio.wait_all_tasks_blocked()
        finally:
            await slow.finish_the_load()
    assert len(read) == 2
    assert all('shared-load-detail' in str(messages) for messages in read)
    assert slow.loads == ['conv-huge']


async def test_a_load_left_running_for_a_session_no_longer_listed_is_forgotten(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Once a scan no longer lists a session, the load a cancelled read left running is dropped with what it loaded.

    So a session the user archived doesn't keep its decoded history in memory. Not a VCR test: loading a saved
    session makes no model request.
    """
    slow = _SlowSession(tmp_path, monkeypatch)
    await slow.save('unlisted-detail')
    await slow.source.list_runs()
    try:
        await slow.cancel_a_read()
    finally:
        await slow.finish_the_load()
    assert 'conv-huge' in slow.source._saved_loads  # pyright: ignore[reportPrivateUsage]
    await slow.catalog.archive('conv-huge')
    assert await slow.source.list_runs() == []
    assert slow.source._saved_loads == {}  # pyright: ignore[reportPrivateUsage]


class _LoadInterrupted(BaseException):
    """A `BaseException` raised in the thread loading a saved session, as `KeyboardInterrupt` can be."""


@pytest.mark.parametrize(
    'error',
    [sqlite3.OperationalError('database is locked'), _LoadInterrupted('database is locked')],
    ids=['exception', 'base-exception'],
)
async def test_a_saved_session_whose_load_failed_is_loaded_again_by_the_next_read(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, error: BaseException
) -> None:
    """A load that failed, such as on a database another Pax had locked, isn't kept: the next read tries again.

    A `BaseException` reaches the reader too, rather than leaving it waiting for a load that never finishes. Not a VCR
    test: loading a saved session makes no model request.
    """
    store = SqliteSessionStore(database=tmp_path / 'sessions.db')
    catalog = _StoreCatalog(store)
    repo = _init_repo(tmp_path / 'repo')
    t0 = datetime(2026, 6, 1, 12, 0, tzinfo=UTC)
    await store.save(
        summary=ConversationSummary(
            id='conv-locked', workspace=str(repo), created_at=t0, updated_at=t0, outcome='completed'
        ),
        messages=_exchange('locked-session-detail', 'ok'),
    )
    source = RepoHistorySource(
        step_store=None, sessions=catalog, workspace=lambda: repo, conversation_id=lambda: 'conv-now'
    )
    assert [run.run_id for run in await source.list_runs()] == ['session:conv-locked']
    loads: list[str] = []

    async def locked_once(conversation_id: str) -> SavedConversation:
        loads.append(conversation_id)
        if len(loads) == 1:
            raise error
        return await store.get(conversation_id=conversation_id)

    monkeypatch.setattr(catalog, 'saved', locked_once)
    with pytest.raises(type(error), match='database is locked'):
        await source.run_history(run_id='session:conv-locked')
    assert 'locked-session-detail' in str(await source.run_history(run_id='session:conv-locked'))
    assert loads == ['conv-locked', 'conv-locked']


def _retained_messages(source: RepoHistorySource) -> int:
    """Messages reachable from `source` through its attribute containers."""
    stack: list[object] = [vars(source)]
    seen: set[int] = set()
    count = 0
    while stack:
        obj = stack.pop()
        if id(obj) in seen:
            continue
        seen.add(id(obj))
        if isinstance(obj, ModelRequest | ModelResponse):
            count += 1
        elif isinstance(obj, dict):
            stack.extend(cast(dict[object, object], obj).values())
        elif isinstance(obj, list | tuple):
            stack.extend(cast(Sequence[object], obj))
    return count


async def test_step_cache_stays_bounded_across_uncompacted_turns_and_new_conversation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Cumulative per-run histories don't pile up in the source across searches and `/new`."""
    monkeypatch.setattr(coder_recall, '_CACHE_MAX_MESSAGES', 50)
    store = SqliteSessionStore(database=tmp_path / 'sessions.db')
    steps = step_store(store)
    repo = _init_repo(tmp_path / 'repo')
    current = 'conv-long'
    source = RepoHistorySource(
        step_store=steps, sessions=_StoreCatalog(store), workspace=lambda: repo, conversation_id=lambda: current
    )
    t0 = datetime(2026, 6, 1, 12, 0, tzinfo=UTC)
    history: list[ModelMessage] = []
    for turn in range(30):
        history = [*history, *_exchange(f'turn-{turn}', 'ok')]
        await _record_step_run(
            steps,
            run_id=f'run-{turn}',
            conversation_id=current,
            messages=history,
            started_at=t0 + timedelta(minutes=turn),
        )
    await store.save(summary=ConversationSummary(id=current, workspace=str(repo)), messages=history)

    for _ in range(2):
        loaded = await _search(source)
        assert sum(map(len, loaded)) > 900
        assert 'turn-0' in str(loaded[0]) and 'turn-29' in str(loaded[-2])
        assert _retained_messages(source) <= 50 + len(history)

    # A search listing runs concurrently doesn't hide step runs from one already reading them.
    listed = await source.list_runs()
    listing, release = anyio.Event(), anyio.Event()
    original_list_runs = steps.list_runs

    async def gated_list_runs() -> list[RunRecord]:
        listing.set()
        await release.wait()
        return await original_list_runs()

    monkeypatch.setattr(steps, 'list_runs', gated_list_runs)
    async with anyio.create_task_group() as tg:
        tg.start_soon(source.list_runs)
        await listing.wait()
        assert 'turn-0' in str(await source.run_history(run_id=listed[0].run_id))
        release.set()

    current = 'conv-new'
    await store.save(summary=ConversationSummary(id=current, workspace=str(repo)), messages=_exchange('fresh', 'ok'))
    loaded = await _search(source)
    assert 'turn-29' in str(loaded) and 'fresh' in str(loaded[-1])
    assert _retained_messages(source) <= 50 + len(history) + 2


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
            SlidingWindowCompaction[None](keep_messages=1),
            StepPersistence[None](store=steps, capture_frontier=True),
            *loaded.capabilities,
            # After coder's own threshold, which it replaces.
            CompactionThreshold(tokens=1),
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
    naive_msgs = _exchange('naive-ts', 'ok')
    await store.save(
        summary=ConversationSummary(id='conv-new-2', workspace=str(repo)),
        messages=naive_msgs,
    )
    # Naive timestamp on the kept repo session verifies UTC normalization during sorting against aware timestamps.
    await _record_step_run(
        steps,
        run_id='run-naive',
        conversation_id='conv-new-2',
        messages=naive_msgs,
        started_at=datetime(2026, 5, 1, 10, 0),
    )

    source = RepoHistorySource(
        step_store=steps,
        sessions=catalog,
        workspace=lambda: repo,
        conversation_id=lambda: 'conv-resumed',
    )
    runs = await source.list_runs()
    assert runs[0].run_id == 'run-naive'
    assert {run.conversation_id for run in runs} == {'conv-new-2', 'conv-resumed'}
    assert 'session:conv-resumed' in {run.run_id for run in runs}


async def test_real_sessions_catalog_searches_without_triggering_namer_backfill(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Driving recall against a real `Sessions` catalog lists with `backfill_names=False`, skipping `namer.backfill`."""
    store = SqliteSessionStore(database=tmp_path / 'sessions.db')
    steps = step_store(store)
    repo = _init_repo(tmp_path / 'repo')
    other = _init_repo(tmp_path / 'other')

    # Untitled conversations in both repos that default `Sessions.listing()` would queue for naming.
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

        def fail_backfill(entries: Sequence[ConversationSummary], *, client: object) -> None:
            raise AssertionError('recall must not trigger namer.backfill')  # pragma: no cover

        monkeypatch.setattr(sessions.namer, 'backfill', fail_backfill)

        host = _coder_host(workspace=repo, conversation_id=session.conversation_id, steps=steps, sessions=sessions)
        output, _ = await _run_search(host=host, query='beryl')

        assert 'beryl-real-sessions' in output
        assert 'beryl-other-repo' not in output
    finally:
        sessions.close()


async def test_conversation_search_setting_disables_tool_when_false(tmp_path: Path) -> None:
    """`CoderSettings.conversation_search` defaults to `True`; saving `session_recall: false` omits `search_conversation_history`."""
    assert CoderSettings().conversation_search is True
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


async def test_same_model_default_excludes_other_models_and_imports_until_opted_in(tmp_path: Path) -> None:
    """Unsaved `session_recall` restricts recall to the active model and skips unrun imports; saving `true` recalls all models."""
    store = SqliteSessionStore(database=tmp_path / 'sessions.db')
    steps = step_store(store)
    steps.search_index = open_search_index(store.database)
    catalog = _StoreCatalog(store)
    repo = _init_repo(tmp_path / 'repo')

    hosted_msgs = _exchange('Note opal-hosted-same', 'Saved opal-hosted-same')
    ollama_msgs = _exchange('Note opal-ollama-local', 'Saved opal-ollama-local')
    default_msgs = _exchange('Note opal-default-model', 'Saved opal-default-model')
    imported_msgs = _exchange('Note opal-claude-import', 'Saved opal-claude-import')
    continued_import_msgs = _exchange('Note opal-continued-import', 'Saved opal-continued-import')

    for conv_id, model, tags, msgs in (
        ('conv-hosted', 'anthropic:claude-sonnet-4-6', (), hosted_msgs),
        ('conv-ollama', 'ollama:llama3', (), ollama_msgs),
        ('conv-default', None, (), default_msgs),
        ('conv-import', None, ('claude',), imported_msgs),
        ('conv-import-continued', 'anthropic:claude-sonnet-4-6', ('claude',), continued_import_msgs),
    ):
        await store.save(
            summary=ConversationSummary(id=conv_id, workspace=str(repo), model=model, tags=tags),
            messages=msgs,
        )
        await _record_step_run(steps, run_id=f'run-{conv_id}', conversation_id=conv_id, messages=msgs)

    # Default (unsaved `session_recall`) on a hosted model: sees same-model and already-continued import only.
    hosted_host = _coder_host(
        workspace=repo,
        conversation_id='conv-hosted-now',
        steps=steps,
        sessions=catalog,
        model='anthropic:claude-sonnet-4-6',
    )
    hosted_out, _ = await _run_search(host=hosted_host, query='opal')
    assert 'opal-hosted-same' in hosted_out
    assert 'opal-continued-import' in hosted_out
    assert 'opal-ollama-local' not in hosted_out
    assert 'opal-default-model' not in hosted_out
    assert 'opal-claude-import' not in hosted_out

    # Step-run direct run_id request for an excluded other-model run also fails closed.
    # The query matches an allowed run too, so ignoring `run_id` would show it.
    blocked, _ = await _run_search(host=hosted_host, query='opal', run_id='run-conv-ollama')
    assert "No matches for 'opal' in persisted history." in blocked
    assert 'opal-hosted-same' not in blocked

    # Default (unsaved `session_recall`) on agent default (`model=None`): sees default-model sessions, excludes imports and other models.
    default_host = _coder_host(
        workspace=repo,
        conversation_id='conv-default-now',
        steps=steps,
        sessions=catalog,
        model=None,
    )
    default_out, _ = await _run_search(host=default_host, query='opal')
    assert 'opal-default-model' in default_out
    assert 'opal-claude-import' not in default_out
    assert 'opal-ollama-local' not in default_out
    assert 'opal-hosted-same' not in default_out

    # Explicitly saving `session_recall=True` opts into cross-model recall (including Ollama and unrun imports).
    opted_in_host = _coder_host(
        workspace=repo,
        conversation_id='conv-opted-in',
        steps=steps,
        sessions=catalog,
        model='anthropic:claude-sonnet-4-6',
        extra_settings={'session_recall': True},
    )
    opted_in_out, _ = await _run_search(host=opted_in_host, query='opal')
    for token in (
        'opal-hosted-same',
        'opal-ollama-local',
        'opal-default-model',
        'opal-claude-import',
        'opal-continued-import',
    ):
        assert token in opted_in_out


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


async def test_saved_history_cache_stays_within_its_message_budget(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Not a VCR test: the cache's message budget is internal memory behavior that no provider exchange shows."""
    monkeypatch.setattr(coder_recall, '_CACHE_MAX_MESSAGES', 10)
    store = SqliteSessionStore(database=tmp_path / 'sessions.db')
    repo = _init_repo(tmp_path / 'repo')
    source = RepoHistorySource(
        step_store=None, sessions=_StoreCatalog(store), workspace=lambda: repo, conversation_id=lambda: 'current'
    )
    for n in range(5):
        history = [message for turn in range(4) for message in _exchange(f'conv-{n}-{turn}', 'ok')]
        await store.save(summary=ConversationSummary(id=f'conv-{n}', workspace=str(repo)), messages=history)
    assert len(await _search(source)) == 5
    cached = source._saved_cache.values()  # pyright: ignore[reportPrivateUsage]
    assert 0 < sum(len(messages) for _, messages in cached) <= 10
