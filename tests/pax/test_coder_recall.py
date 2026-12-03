"""Repo-scoped `ConversationSearch` recall in `coder`, worktree boundaries, and `/reflect` integration."""

from __future__ import annotations

import io
from collections.abc import AsyncIterator, Callable, Sequence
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
    UserPromptPart,
)
from pydantic_ai.models.function import AgentInfo, DeltaToolCall, DeltaToolCalls, FunctionModel
from pydantic_ai.models.test import TestModel
from pydantic_ai_harness.compaction import SlidingWindowCompaction
from pydantic_ai_harness.compaction._summary import SUMMARY_METADATA_KEY
from pydantic_ai_harness.conversation_search import ConversationSearch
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
from pydantic_ai_pax.app import DEFAULT_PLUGINS, open_stock_agent
from pydantic_ai_pax.builtin_plugins import coder_recall
from pydantic_ai_pax.builtin_plugins.coder import CoderPlugin
from pydantic_ai_pax.builtin_plugins.coder_recall import (
    REPO_RECALL_INSTRUCTIONS,
    RepoHistorySource,
    recall_capabilities,
)
from pydantic_ai_pax.builtin_plugins.refinement import REFLECT_INSTRUCTIONS
from pydantic_ai_pax.config import Settings
from pydantic_ai_pax.config.project_settings import ProjectSettings
from pydantic_ai_pax.config.settings_store import SettingsStore
from pydantic_ai_pax.plugins import PluginHost, SessionCatalog, Transcript, collect
from pydantic_ai_pax.runtime.session import SessionStepStore, step_store
from pydantic_ai_pax.runtime.session_runtime import create_shell


def _streamed(respond: Callable[[list[ModelMessage], AgentInfo], ModelResponse]) -> FunctionModel:
    async def stream(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[DeltaToolCalls | str]:
        for index, part in enumerate(respond(messages, info).parts):
            if isinstance(part, TextPart):
                yield part.content
            else:
                assert isinstance(part, ToolCallPart)
                yield {index: DeltaToolCall(name=part.tool_name, json_args=part.args_as_json_str())}

    return FunctionModel(respond, stream_function=stream)


def _init_repo(path: Path) -> Path:
    (path / '.git').mkdir(parents=True)
    return path.resolve()


def _init_linked_worktree(main_repo: Path, worktree: Path, name: str = 'wt') -> Path:
    worktree.mkdir(parents=True)
    wt_gitdir = main_repo / '.git' / 'worktrees' / name
    wt_gitdir.mkdir(parents=True)
    (worktree / '.git').write_text(f'gitdir: {wt_gitdir}\n', encoding='utf-8')
    (wt_gitdir / 'gitdir').write_text(f'{worktree / ".git"}\n', encoding='utf-8')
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
            step_index=0,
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
) -> PluginHost[None]:
    transcript = Transcript(conversation_id=conversation_id)
    transcript.step_store = steps
    return PluginHost[None](
        name='coder',
        console=Console(file=io.StringIO()),
        settings={'repo_context': False, 'sub_agents': False, 'skill_folders': []},
        conversation=transcript,
        sessions=sessions,
        workspace=lambda: workspace,
    )


async def test_recalls_same_repo_worktree_subdir_removed_and_archived_only(tmp_path: Path) -> None:
    """Repo recall includes main, subdir, verified worktree, removed worktrees, and archived sessions; excludes other repos and forged `.git`."""
    store = SqliteSessionStore(database=tmp_path / 'sessions.db')
    steps = step_store(store)
    catalog = _StoreCatalog(store)

    repo = _init_repo(tmp_path / 'repo')
    subdir = repo / 'packages' / 'app'
    subdir.mkdir(parents=True)
    wt = _init_linked_worktree(repo, tmp_path / 'repo-wt')

    other_repo = _init_repo(tmp_path / 'other-repo')
    nested_repo = _init_repo(repo / 'vendor' / 'nested')

    # A directory with a forged `.git` file pointing at `repo`'s worktrees without a back-pointer.
    forged = tmp_path / 'forged'
    forged.mkdir()
    (forged / '.git').write_text(f'gitdir: {repo / ".git" / "worktrees" / "wt"}\n', encoding='utf-8')

    removed_wt = tmp_path / 'removed-wt'
    removed_other_wt = tmp_path / 'removed-other-wt'
    legacy_removed = repo / '.worktrees' / 'legacy-wt'
    legacy_outside = tmp_path / 'unrelated-gone'

    base_time = datetime(2026, 6, 1, 12, 0, tzinfo=UTC)
    cases = [
        ('conv-main', str(repo), None, 'run-main', 'alpha-main-token', False),
        ('conv-main-2', str(repo), None, 'run-main-2', 'alpha-cached-workspace-token', False),
        ('conv-subdir', str(subdir), None, 'run-subdir', 'alpha-subdir-token', False),
        ('conv-wt', str(wt), None, 'run-wt', 'alpha-worktree-token', True),
        (
            'conv-removed-wt',
            str(removed_wt),
            GitCheckout(repository=str(repo / '.git'), name='repo', root=str(removed_wt), branch='feat'),
            'run-removed-wt',
            'alpha-removed-wt-token',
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
        ('conv-legacy-in', str(legacy_removed), None, 'run-legacy-in', 'alpha-legacy-in-token', False),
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
        'alpha-removed-wt-token',
        'alpha-legacy-in-token',
    ):
        assert expected in output
    for forbidden in (
        'alpha-other-repo-token',
        'alpha-nested-repo-token',
        'alpha-forged-token',
        'alpha-removed-other-token',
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
    assert 'alpha-removed-wt-token' not in forged_out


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

    for conv_id, ws, token in (
        ('c-same', str(folder), 'zebra-same'),
        ('c-sib', str(sibling), 'zebra-sibling'),
        ('c-sub', str(child), 'zebra-child'),
        ('c-gone-same', str(gone_same), 'zebra-gone-same'),
        ('c-gone-other', str(gone_other), 'zebra-gone-other'),
    ):
        msgs = _exchange(f'Note {token}', f'Saved {token}')
        await store.save(summary=ConversationSummary(id=conv_id, workspace=ws), messages=msgs)
        await _record_step_run(steps, run_id=f'run-{conv_id}', conversation_id=conv_id, messages=msgs)

    host = _coder_host(workspace=folder, conversation_id='c-now', steps=steps, sessions=catalog)
    output, _ = await _run_search(host=host, query='zebra')
    assert 'zebra-same' in output
    assert 'zebra-sibling' not in output
    assert 'zebra-child' not in output
    assert 'zebra-gone-same' not in output

    gone_host = _coder_host(workspace=gone_same, conversation_id='c-gone-now', steps=steps, sessions=catalog)
    gone_output, _ = await _run_search(host=gone_host, query='zebra')
    assert 'zebra-gone-same' in gone_output
    assert 'zebra-gone-other' not in gone_output


async def test_falls_back_to_saved_sessions_without_step_runs_and_strips_summaries(tmp_path: Path) -> None:
    """Imported/no-step-run sessions are searchable via `sessions.saved()`, skip compaction summaries, and survive deletion."""
    store = SqliteSessionStore(database=tmp_path / 'sessions.db')
    catalog = _StoreCatalog(store)
    repo = _init_repo(tmp_path / 'repo')

    compacted_messages: list[ModelMessage] = [
        ModelRequest(
            parts=[
                CompactionPart(
                    content='summary-artifact-secret',
                    metadata={SUMMARY_METADATA_KEY: True},
                )
            ]
        ),
        *_exchange('Remember quartz-fallback-detail', 'Noted quartz-fallback-detail'),
    ]
    await store.save(
        summary=ConversationSummary(id='conv-imported', workspace=str(repo)),
        messages=compacted_messages,
    )
    await store.save(summary=ConversationSummary(id='conv-empty', workspace=str(repo)), messages=[])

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
    assert [run.run_id for run in runs] == ['session:conv-imported']
    assert await source.run_history(run_id='session:unauthorized') == []

    saved_conv = await store.get(conversation_id='conv-imported')
    await store.delete(source=saved_conv.summary)
    assert await source.run_history(run_id='session:conv-imported') == []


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
    """When repo sessions exceed `_MAX_REPO_SESSIONS`, the current conversation stays in scope."""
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
    # Naive timestamp in step store verifies UTC normalization during sorting.
    await _record_step_run(
        steps,
        run_id='run-naive',
        conversation_id='conv-new-1',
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
    assert {run.conversation_id for run in runs} == {'conv-new-2', 'conv-resumed'}
    assert 'session:conv-resumed' in {run.run_id for run in runs}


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


async def test_reflect_command_end_to_end_with_repo_recall_in_shell(tmp_path: Path) -> None:
    """In a real Pax shell, `/reflect` submits reflection instructions and the model can recall earlier repo sessions."""
    repo = _init_repo(tmp_path / 'repo')
    store = SettingsStore(tmp_path / 'config.db')

    seen_prompts: list[str] = []
    recalled: list[str] = []

    def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        if len(messages) == 1 and isinstance(messages[0], ModelRequest):
            prompt = next(
                part.content
                for part in messages[0].parts
                if isinstance(part, UserPromptPart) and isinstance(part.content, str)
            )
            seen_prompts.append(prompt)
            if prompt.startswith('Reflect on the friction'):
                assert 'search_conversation_history' in {tool.name for tool in info.function_tools}
                return ModelResponse(
                    parts=[ToolCallPart('search_conversation_history', {'query': 'obsidian-flake-note'})]
                )
            return ModelResponse(parts=[TextPart('Recorded obsidian-flake-note.')])
        tool_returns = [
            str(part.content)
            for message in messages
            if isinstance(message, ModelRequest)
            for part in message.parts
            if isinstance(part, ToolReturnPart) and part.tool_name == 'search_conversation_history'
        ]
        recalled.extend(tool_returns)
        return ModelResponse(parts=[TextPart('Proposed AGENTS.md edit based on earlier session.')])

    plugins = [p for p in DEFAULT_PLUGINS if p.id in ('coder', 'refinement', 'persistence')]
    shell = create_shell(
        Agent(_streamed(respond), deps_type=type(None)),
        deps=None,
        plugins=(),
        usage_limits=None,
        console=Console(file=io.StringIO()),
        settings=Settings(model=None, code_mode=False),
        store=store,
        builtin_plugins=plugins,
        project=ProjectSettings(),
        workspace=repo,
        headless=True,
    )
    try:
        await shell.loader.load_all()
        shell.send_input('We hit obsidian-flake-note when running pytest.')
        shell.send_input('/new')
        shell.send_input('/reflect pytest flakes')
        shell.send_input('/exit')
        await shell.run()
        assert any(prompt == f'{REFLECT_INSTRUCTIONS}\n\nFocus on: pytest flakes' for prompt in seen_prompts)
        assert any('obsidian-flake-note' in content for content in recalled)
    finally:
        await shell.close('exit')
