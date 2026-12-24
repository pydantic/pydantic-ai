"""`coder` and `compaction` recall over the step store's search index, and the scan they fall back to until it is built.

Not VCR tests: the behavior is local SQLite index upkeep and which saved sessions a search reaches.
"""

from __future__ import annotations

import io
import sys
from collections.abc import Awaitable, Callable, Generator, Sequence
from contextlib import contextmanager
from datetime import UTC, datetime, timedelta
from pathlib import Path

import anyio
import pytest
from rich.console import Console

from pydantic_ai import Agent
from pydantic_ai.messages import (
    ModelMessage,
    ModelRequest,
    ModelResponse,
    StatePart,
    TextPart,
    UserPromptPart,
    UserSource,
)
from pydantic_ai.models.test import TestModel
from pydantic_ai_harness.conversation_search import (
    HistoryMatch,
    HistoryMatches,
    HistorySource,
    SnapshotHistorySource,
)
from pydantic_ai_harness.step_persistence import InMemoryStepStore, RunRecord
from pydantic_ai_harness.step_persistence.conversations import ConversationSummary, SqliteSessionStore
from pydantic_ai_pax.builtin_plugins import coder_recall
from pydantic_ai_pax.builtin_plugins.coder import CoderPlugin
from pydantic_ai_pax.builtin_plugins.coder_recall import (
    IndexedHistorySource,
    RepoHistorySource,
    conversation_source,
    repo_scope,
    search_index,
)
from pydantic_ai_pax.builtin_plugins.compaction import CompactionPlugin
from pydantic_ai_pax.config.project_settings import ProjectSettings
from pydantic_ai_pax.config.settings_store import SettingsStore
from pydantic_ai_pax.plugins import PluginHost, SessionEnd, SessionStart, Transcript
from pydantic_ai_pax.runtime import search_index as search_index_module
from pydantic_ai_pax.runtime.process import PaxProcess
from pydantic_ai_pax.runtime.search_index import SearchIndex, open_search_index
from pydantic_ai_pax.runtime.session import SessionStepStore, step_store
from pydantic_ai_pax.runtime.session_runtime import create_shell
from tests._timeouts import READINESS_WAIT_TIMEOUT
from tests.pax.test_coder_recall import (
    _coder_host,  # pyright: ignore[reportPrivateUsage]
    _exchange,  # pyright: ignore[reportPrivateUsage]
    _init_linked_worktree,  # pyright: ignore[reportPrivateUsage]
    _init_repo,  # pyright: ignore[reportPrivateUsage]
    _record_step_run,  # pyright: ignore[reportPrivateUsage]
    _run_search,  # pyright: ignore[reportPrivateUsage]
    _StoreCatalog,  # pyright: ignore[reportPrivateUsage]
)

_OWNER = object()
"""The session a test starts and stops a `SearchIndex` for."""


def _indexed_steps(store: SqliteSessionStore) -> SessionStepStore:
    """The step store a session of a `PaxProcess` over `store` gets, carrying the process's search index."""
    steps = step_store(store)
    steps.search_index = open_search_index(store.database)
    return steps


async def _built(index: SearchIndex) -> None:
    index.start(_OWNER)
    with anyio.fail_after(READINESS_WAIT_TIMEOUT):
        await index.wait()
    assert index.ready


async def _save(
    store: SqliteSessionStore,
    steps: SessionStepStore,
    conversation_id: str,
    workspace: Path,
    *,
    model: str | None = None,
) -> None:
    messages = _exchange(f'garnet-{conversation_id}', 'ok')
    await store.save(
        summary=ConversationSummary(id=conversation_id, workspace=str(workspace), model=model), messages=messages
    )
    await _record_step_run(steps, run_id=f'run-{conversation_id}', conversation_id=conversation_id, messages=messages)


async def test_recall_reaches_every_saved_session_once_the_index_is_built(tmp_path: Path) -> None:
    store = SqliteSessionStore(database=tmp_path / 'sessions.db')
    steps = _indexed_steps(store)
    catalog = _StoreCatalog(store)
    repo, other = _init_repo(tmp_path / 'repo'), _init_repo(tmp_path / 'other')
    await _save(store, steps, 'here', repo)
    await _save(store, steps, 'elsewhere', other)
    await _save(store, steps, 'archived', other)
    await catalog.archive('archived')
    await _save(store, steps, 'other-model', other, model='openai:gpt-5')
    host = _coder_host(workspace=repo, conversation_id='current', steps=steps, sessions=catalog)

    # Until the index is built, recall scans this repository's sessions.
    scanned, instructions = await _run_search(host=host, query='garnet')
    assert 'garnet-here' in scanned
    assert 'garnet-elsewhere' not in scanned
    assert coder_recall.REPO_RECALL_INSTRUCTIONS in instructions

    index = search_index(steps)
    assert index is not None and index is search_index(steps)
    await _built(index)

    indexed, _ = await _run_search(host=host, query='garnet')
    assert 'garnet-here' in indexed
    assert 'garnet-elsewhere' in indexed
    # Archived sessions and sessions held with another model stay out, as in the scan.
    assert 'garnet-archived' not in indexed
    assert 'garnet-other-model' not in indexed

    opted_in = _coder_host(
        workspace=repo,
        conversation_id='current',
        steps=steps,
        sessions=catalog,
        extra_settings={'session_recall': True},
    )
    assert 'garnet-other-model' in (await _run_search(host=opted_in, query='garnet'))[0]


@pytest.mark.skipif(sys.platform == 'win32', reason='the build lock is a POSIX `fcntl` lock')
async def test_the_index_is_left_to_the_process_holding_its_lock(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import fcntl

    monkeypatch.setattr(search_index_module, '_INDEX_RETRY_SECONDS', 0)
    database = tmp_path / 'sessions.db'
    store = SqliteSessionStore(database=database)
    steps = step_store(store)
    await _save(store, steps, 'here', tmp_path)
    index = SearchIndex(database)
    turned_away = anyio.Event()
    build_lock = search_index_module._build_lock  # pyright: ignore[reportPrivateUsage]

    @contextmanager
    def watched(database: Path) -> Generator[bool]:
        with build_lock(database) as held:
            if not held:
                turned_away.set()
            yield held

    monkeypatch.setattr(search_index_module, '_build_lock', watched)

    with (tmp_path / 'sessions.db.search-index.lock').open('a') as other_process:
        fcntl.flock(other_process, fcntl.LOCK_EX)
        index.start(_OWNER)
        with anyio.fail_after(READINESS_WAIT_TIMEOUT):
            await turned_away.wait()
        assert not index.ready
        fcntl.flock(other_process, fcntl.LOCK_UN)
    await _built(index)
    # Starting a built index does nothing.
    index.start(_OWNER)
    await index.stop(_OWNER)


async def test_a_failed_build_is_retried(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(search_index_module, '_INDEX_RETRY_SECONDS', 0.01)
    store = SqliteSessionStore(database=tmp_path / 'sessions.db')
    steps = step_store(store)
    await _save(store, steps, 'here', tmp_path)
    index = SearchIndex(tmp_path / 'sessions.db')
    search = index.source.search
    failures: list[str] = []

    async def fail_once(query: str, **kwargs: object) -> object:
        if not failures:
            failures.append(query)
            raise OSError('disk I/O error')
        return await search(query, **kwargs)  # pyright: ignore[reportArgumentType]

    monkeypatch.setattr(index.source, 'search', fail_once)

    await _built(index)
    assert failures == ['index']


async def test_stopping_cancels_a_build_in_progress(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    index = SearchIndex(tmp_path / 'sessions.db')
    started, cancelled = anyio.Event(), anyio.Event()

    async def never(query: str, **kwargs: object) -> object:
        started.set()
        try:
            await anyio.sleep_forever()
        finally:
            cancelled.set()

    monkeypatch.setattr(index.source, 'search', never)
    await index.wait()  # Nothing started yet.
    index.start(_OWNER)
    index.start(_OWNER)
    await started.wait()

    await index.stop(_OWNER)
    assert cancelled.is_set()
    assert not index.ready
    await index.stop(_OWNER)


async def test_a_cancelled_build_resumes_when_started_again(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    store = SqliteSessionStore(database=tmp_path / 'sessions.db')
    steps = step_store(store)
    await _save(store, steps, 'here', tmp_path)
    index = SearchIndex(tmp_path / 'sessions.db')
    search = index.source.search
    started = anyio.Event()

    async def hang(query: str, **kwargs: object) -> object:
        started.set()
        await anyio.sleep_forever()

    monkeypatch.setattr(index.source, 'search', hang)
    index.start(_OWNER)
    await started.wait()
    await index.stop(_OWNER)
    assert not index.ready

    # The lock file was let go, so the next start (the next session) takes it and finishes the build.
    monkeypatch.setattr(index.source, 'search', search)
    await _built(index)
    matches = await index.source.search('garnet', conversation_id=None, run_id=None, limit=10, context_lines=0)
    assert [match.conversation_id for match in matches] == ['here']


async def test_coder_builds_the_index_while_the_session_runs(tmp_path: Path) -> None:
    store = SqliteSessionStore(database=tmp_path / 'sessions.db')
    steps = _indexed_steps(store)
    host = _coder_host(workspace=tmp_path, conversation_id='current', steps=steps, sessions=_StoreCatalog(store))
    plugin = CoderPlugin[None].from_host(host)
    index = search_index(steps)
    assert index is not None

    await plugin.on_session_start(SessionStart(agent=Agent(TestModel())))
    with anyio.fail_after(READINESS_WAIT_TIMEOUT):
        await index.wait()
    assert index.ready
    await plugin.on_session_end(SessionEnd(reason='exit'))

    # With `session_recall` off, a session on an indexable store starts no build.
    off_store = SqliteSessionStore(database=tmp_path / 'off-sessions.db')
    off_steps = _indexed_steps(off_store)
    off_index = search_index(off_steps)
    assert off_index is not None
    off = _coder_host(
        workspace=tmp_path,
        conversation_id='current',
        steps=off_steps,
        sessions=_StoreCatalog(off_store),
        extra_settings={'session_recall': False},
    )
    off_plugin = CoderPlugin[None].from_host(off)
    await off_plugin.on_session_start(SessionStart(agent=Agent(TestModel())))
    await off_index.wait()
    assert not off_index.ready
    await off_plugin.on_session_end(SessionEnd(reason='exit'))


async def test_compaction_search_history_leaves_the_full_build_to_coder(tmp_path: Path) -> None:
    """`search_history` asks the index for its conversation alone, so it starts no build of every conversation."""
    store = SqliteSessionStore(database=tmp_path / 'sessions.db')
    steps = _indexed_steps(store)
    index = search_index(steps)
    assert index is not None
    transcript = Transcript(conversation_id='current')
    transcript.step_store = steps
    for search_history in (False, True):
        host = PluginHost[None](
            name='compaction',
            console=Console(file=io.StringIO()),
            settings={'search_history': search_history},
            conversation=transcript,
        )
        plugin = CompactionPlugin.from_host(host)
        await plugin.on_session_start(SessionStart(agent=Agent(TestModel())))
        # Nothing to wait for: a started build would finish here on the empty database and mark the index ready.
        with anyio.fail_after(READINESS_WAIT_TIMEOUT):
            await index.wait()
        assert not index.ready
        await plugin.on_session_end(SessionEnd(reason='exit'))


async def test_ending_one_session_leaves_the_build_to_the_others(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    store = SqliteSessionStore(database=tmp_path / 'sessions.db')
    steps = _indexed_steps(store)
    await _save(store, steps, 'here', tmp_path)
    first, second = (
        CoderPlugin[None].from_host(
            _coder_host(workspace=tmp_path, conversation_id=conversation_id, steps=steps, sessions=_StoreCatalog(store))
        )
        for conversation_id in ('first', 'second')
    )
    index = search_index(steps)
    assert index is not None
    search = index.source.search
    started, release = anyio.Event(), anyio.Event()

    async def gated(query: str, **kwargs: object) -> object:
        started.set()
        await release.wait()
        return await search(query, **kwargs)  # pyright: ignore[reportArgumentType]

    monkeypatch.setattr(index.source, 'search', gated)
    await first.on_session_start(SessionStart(agent=Agent(TestModel())))
    await second.on_session_start(SessionStart(agent=Agent(TestModel())))
    with anyio.fail_after(READINESS_WAIT_TIMEOUT):
        await started.wait()

    # The second session still uses the index, so the first ending does not cancel the build.
    await first.on_session_end(SessionEnd(reason='exit'))
    release.set()
    with anyio.fail_after(READINESS_WAIT_TIMEOUT):
        await index.wait()
    assert index.ready
    await second.on_session_end(SessionEnd(reason='exit'))


async def test_the_last_owner_ending_cancels_the_build(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    index = SearchIndex(tmp_path / 'sessions.db')
    started, cancelled = anyio.Event(), anyio.Event()

    async def hang(query: str, **kwargs: object) -> object:
        started.set()
        try:
            await anyio.sleep_forever()
        finally:
            cancelled.set()

    monkeypatch.setattr(index.source, 'search', hang)
    first, second = object(), object()
    index.start(first)
    index.start(second)
    await started.wait()

    await index.stop(first)
    # Stopping for a session that never started the build changes nothing either.
    await index.stop(object())
    assert not cancelled.is_set()
    await index.stop(second)
    assert cancelled.is_set()
    assert not index.ready


async def test_an_allowed_fork_keeps_the_history_it_shares_with_an_archived_source(tmp_path: Path) -> None:
    """The index leaves out the archived source before it dedups inherited history, so the fork's copy is found."""
    store = SqliteSessionStore(database=tmp_path / 'sessions.db')
    steps = _indexed_steps(store)
    shared = _exchange('the shared heron question', 'an answer')
    forked = [*shared, *_exchange('a follow-up', 'done')]
    started = datetime.now(UTC)
    for conversation_id, messages, minute in (('source', shared, 0), ('fork', forked, 1)):
        await _record_step_run(
            steps,
            run_id=f'run-{conversation_id}',
            conversation_id=conversation_id,
            messages=messages,
            started_at=started + timedelta(minutes=minute),
        )
    index = search_index(steps)
    assert index is not None
    await _built(index)

    async def allowed() -> set[str]:
        # The source is archived, so recall leaves it out.
        return {'fork', 'current'}

    source = IndexedHistorySource(index, SnapshotHistorySource(InMemoryStepStore()), allowed=allowed)
    matches = await source.search('heron', conversation_id=None, run_id=None, limit=10, context_lines=0)
    assert [(match.conversation_id, match.run_id) for match in matches] == [('fork', 'run-fork')]
    # Across every conversation, the shared history belongs to the source's earlier run.
    everything = await index.source.search('heron', conversation_id=None, run_id=None, limit=10, context_lines=0)
    assert [match.run_id for match in everything] == ['run-source']


async def test_recall_scans_when_sqlite_lacks_fts5(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr('pydantic_ai_harness.conversation_search._fts._FTS5_AVAILABLE', False)
    store = SqliteSessionStore(database=tmp_path / 'sessions.db')
    steps = _indexed_steps(store)
    repo = _init_repo(tmp_path / 'repo')
    await _save(store, steps, 'here', repo)
    assert search_index(steps) is None
    assert isinstance(conversation_source(steps), SnapshotHistorySource)

    host = _coder_host(workspace=repo, conversation_id='current', steps=steps, sessions=_StoreCatalog(store))
    plugin = CoderPlugin[None].from_host(host)
    await plugin.on_session_start(SessionStart(agent=Agent(TestModel())))
    scanned, _ = await _run_search(host=host, query='garnet')
    assert 'garnet-here' in scanned
    await plugin.on_session_end(SessionEnd(reason='exit'))


async def test_conversation_scope_finds_the_same_matches_before_and_after_the_build(tmp_path: Path) -> None:
    """A conversation-scoped search answers from the index, so the build finishing changes nothing it finds."""
    store = SqliteSessionStore(database=tmp_path / 'sessions.db')
    steps = _indexed_steps(store)
    await _save(store, steps, 'here', tmp_path)
    await _save(store, steps, 'there', tmp_path)
    memory = InMemoryStepStore()
    assert isinstance(conversation_source(memory), SnapshotHistorySource)
    assert search_index(memory) is None
    assert search_index(SessionStepStore(database=tmp_path / 'sessions.db')) is None

    source = conversation_source(steps)
    assert isinstance(source, IndexedHistorySource)
    for built in (False, True):
        if built:
            index = search_index(steps)
            assert index is not None
            await _built(index)
        matches = await source.search('garnet', conversation_id='here', run_id=None, limit=10, context_lines=0)
        assert [match.conversation_id for match in matches] == ['here'], built
        assert (
            await source.search('garnet', conversation_id='here', run_id='run-there', limit=10, context_lines=0) == []
        )


async def test_each_process_holds_the_index_its_sessions_share(tmp_path: Path) -> None:
    """The index lives on `PaxProcess`, not the module: another process over the same database builds its own."""
    settings = SettingsStore(tmp_path / 'config.db')
    async with PaxProcess[None].open(settings) as first, PaxProcess[None].open(settings) as second:
        assert first.search_index is not None and second.search_index is not None
        assert first.search_index is not second.search_index
        assert first.search_index.database == first.conversations.database
        # A shell the process runs, and a `/fork` of it, carry the process's index.
        shell = create_shell(
            Agent(TestModel()),
            deps=None,
            plugins=(),
            usage_limits=None,
            console=Console(file=io.StringIO()),
            settings=None,
            store=None,
            builtin_plugins=[],
            project=ProjectSettings(),
            headless=True,
            workspace=tmp_path,
            process=first,
        )
        assert search_index(shell.session.step_store) is first.search_index
        fork = await shell.fork_session(None, [])
        assert search_index(fork.step_store) is first.search_index


async def test_a_conversation_scoped_search_asks_the_index_before_it_is_built(tmp_path: Path) -> None:
    """Searching one conversation indexes just its runs, so it never scans, even while the full build is pending."""
    store = SqliteSessionStore(database=tmp_path / 'sessions.db')
    steps = _indexed_steps(store)
    await _save(store, steps, 'here', tmp_path)
    await _save(store, steps, 'there', tmp_path)
    index = search_index(steps)
    assert index is not None and not index.ready

    class NeverScanned:
        async def list_runs(self) -> list[RunRecord]:
            raise AssertionError('a conversation-scoped search does not scan')

        async def run_history(self, *, run_id: str) -> list[ModelMessage]:
            raise AssertionError('a conversation-scoped search does not scan')  # pragma: no cover

    source = IndexedHistorySource(index, NeverScanned())
    matches = await source.search('garnet', conversation_id='here', run_id=None, limit=10, context_lines=0)
    assert [match.conversation_id for match in matches] == ['here']
    assert not index.ready
    with pytest.raises(AssertionError, match='does not scan'):
        await source.search('garnet', conversation_id=None, run_id=None, limit=10, context_lines=0)


async def test_a_scan_out_of_time_ranks_the_newest_runs_it_loaded(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Until the index is built, a scan stops loading runs at its deadline, newest first, and says it was cut (#18335).

    The deadline is already past, so the scan is cut at the first run that waits, without the test waiting for it.
    """
    monkeypatch.setattr(coder_recall, '_SCAN_SECONDS', 0)
    started = datetime.now(UTC)

    class SlowOldRuns:
        async def list_runs(self) -> list[RunRecord]:
            return [
                RunRecord(run_id='old', conversation_id='chat', started_at=started),
                RunRecord(run_id='new', conversation_id='chat', started_at=started + timedelta(minutes=1)),
            ]

        async def run_history(self, *, run_id: str) -> list[ModelMessage]:
            if run_id == 'old':
                await anyio.sleep_forever()
            return _exchange('the heron', 'ok')

    index = open_search_index(SqliteSessionStore(database=tmp_path / 'sessions.db').database)
    assert index is not None and not index.ready
    matches = await IndexedHistorySource(index, SlowOldRuns()).search(
        'heron', conversation_id=None, run_id=None, limit=10, context_lines=0
    )
    assert [match.run_id for match in matches] == ['new']
    assert isinstance(matches, HistoryMatches)
    assert (matches.searched_messages, matches.total_messages) == (2, None)


async def test_a_scan_past_its_deadline_still_reads_the_run_that_replaced_a_value(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The deadline bounds what the scan ranks, not the runs that tell which values were replaced (#19490).

    The search is narrowed to the older run, so the run whose statement replaced its value is read only to decide
    replacements, after the deadline has passed.
    """
    monkeypatch.setattr(coder_recall, '_SCAN_SECONDS', 0)
    started = datetime.now(UTC)

    def secret(value: str) -> StatePart:
        return StatePart(key='secret', content=value, on_change='rewrite', source=UserSource())

    older: list[ModelMessage] = [
        ModelRequest(parts=[UserPromptPart('start'), secret('OLDSECRET token')]),
        ModelResponse(parts=[TextPart('x')]),
    ]
    newer: list[ModelMessage] = [*older, ModelRequest(parts=[secret('NEWSECRET token'), UserPromptPart('go')])]

    class SlowNewRun:
        async def list_runs(self) -> list[RunRecord]:
            return [
                RunRecord(run_id='old', conversation_id='chat', started_at=started),
                RunRecord(run_id='new', conversation_id='chat', started_at=started + timedelta(minutes=1)),
            ]

        async def run_history(self, *, run_id: str) -> list[ModelMessage]:
            if run_id == 'new':
                # Waits, so a read bounded by the deadline, which has passed, would be cut here.
                await anyio.sleep(0)
                return newer
            return older

    index = open_search_index(SqliteSessionStore(database=tmp_path / 'sessions.db').database)
    assert index is not None and not index.ready
    source = IndexedHistorySource(index, SlowNewRun())
    [match] = await source.search('start', conversation_id=None, run_id='old', limit=10, context_lines=0)

    assert match.run_id == 'old'
    assert 'OLDSECRET' not in repr(match.messages)


async def test_a_scan_leaves_out_a_value_a_later_run_replaced(tmp_path: Path) -> None:
    """Until the index is built, a scan doesn't recall a `rewrite` statement a later run replaced (#19490).

    The agent's requests leave that value off, so it holds even for a search narrowed to the run that stated it. A
    later run that inherits the current value unchanged repeats it, and that copy doesn't replace it.
    """

    def secret(value: str) -> StatePart:
        return StatePart(key='secret', content=value, on_change='rewrite', source=UserSource())

    first: list[ModelMessage] = [
        ModelRequest(parts=[UserPromptPart('start'), secret('OLDSECRET token')]),
        ModelResponse(parts=[TextPart('x')]),
    ]
    later: list[ModelMessage] = [
        *first,
        ModelRequest(parts=[secret('NEWSECRET token'), UserPromptPart('go')]),
        ModelResponse(parts=[TextPart('y')]),
    ]
    histories = {'r1': first, 'r2': later, 'r3': [*later, ModelResponse(parts=[TextPart('z')])]}
    started = datetime.now(UTC)

    class ThreeRuns:
        async def list_runs(self) -> list[RunRecord]:
            return [
                RunRecord(run_id=run_id, conversation_id='chat', started_at=started + timedelta(minutes=minute))
                for minute, run_id in enumerate(histories)
            ]

        async def run_history(self, *, run_id: str) -> list[ModelMessage]:
            return histories[run_id]

    index = open_search_index(SqliteSessionStore(database=tmp_path / 'sessions.db').database)
    assert index is not None and not index.ready
    source = IndexedHistorySource(index, ThreeRuns())
    for run_id in (None, 'r1'):
        assert not await source.search('OLDSECRET', conversation_id=None, run_id=run_id, limit=10, context_lines=0)
    [found] = await source.search('NEWSECRET', conversation_id=None, run_id=None, limit=10, context_lines=0)
    assert found.run_id == 'r2'
    assert await source.search('NEWSECRET', conversation_id=None, run_id='r2', limit=10, context_lines=0)


_SCOPED = frozenset({'conversation_id', 'run_id', 'conversation_ids'})
"""The three keyword arguments a `SqliteIndexedHistorySource.search` call scopes with."""


def _is_full_build(kwargs: dict[str, object]) -> bool:
    """Whether a `source.search` call is the full build of every conversation, not a scoped warm-up or recall."""
    return all(kwargs.get(key) is None for key in _SCOPED)


def _match_ids(matches: Sequence[HistoryMatch]) -> list[str]:
    return sorted(match.conversation_id for match in matches if match.conversation_id is not None)


# Recall served from the index never scans, so this never runs.
async def _never_scan(*args: object, **kwargs: object) -> HistoryMatches:  # pragma: no cover
    raise AssertionError('recall scanned instead of using the warmed index')


class _NeverScanned:
    """A fallback that proves recall used the index: scanning it is a test failure."""

    async def list_runs(self) -> list[RunRecord]:  # pragma: no cover
        raise AssertionError('recall scanned the fallback instead of using the warmed index')

    async def run_history(self, *, run_id: str) -> list[ModelMessage]:  # pragma: no cover
        raise AssertionError('recall scanned the fallback instead of using the warmed index')


def _scope(catalog: _StoreCatalog, workspace: Path) -> Callable[[], Awaitable[set[str]]]:
    """A repository scope over every model, built through the public `repo_scope`, as production registers it."""
    host = _coder_host(workspace=workspace, conversation_id='current', steps=None, sessions=catalog)
    scope = repo_scope(host)
    assert scope is not None
    return scope


async def test_repository_recall_is_served_from_the_index_once_its_scope_is_warm(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """After the scoped phase, repository recall comes from the index, matching the scan, while the full build waits."""
    store = SqliteSessionStore(database=tmp_path / 'sessions.db')
    steps = _indexed_steps(store)
    catalog = _StoreCatalog(store)
    repo = _init_repo(tmp_path / 'repo')
    worktree = _init_linked_worktree(repo, tmp_path / 'repo-wt')
    other = _init_repo(tmp_path / 'other')
    await _save(store, steps, 'here', repo)
    await _save(store, steps, 'in-worktree', worktree)
    await _save(store, steps, 'elsewhere', other)
    index = search_index(steps)
    assert index is not None and not index.ready

    real = index.source.search
    release, warmed = anyio.Event(), anyio.Event()

    async def gated(query: str, **kwargs: object) -> object:
        if _is_full_build(kwargs):
            await release.wait()
        result = await real(query, **kwargs)  # pyright: ignore[reportArgumentType]
        if kwargs.get('conversation_ids') is not None:
            warmed.set()
        return result

    monkeypatch.setattr(index.source, 'search', gated)
    scope = _scope(catalog, repo)

    # Before the warm-up, recall scans this repository's sessions (the worktree included, the other repo excluded).
    fallback = RepoHistorySource(
        step_store=steps,
        sessions=catalog,
        workspace=lambda: repo,
        conversation_id=lambda: 'current',
        cross_model=True,
    )
    scanning = IndexedHistorySource(index, fallback, scope=scope, conversation_id=lambda: 'current')
    scanned = _match_ids(await scanning.search('garnet', conversation_id=None, run_id=None, limit=10, context_lines=0))
    assert scanned == ['here', 'in-worktree']

    index.start(_OWNER, scope=scope)
    with anyio.fail_after(READINESS_WAIT_TIMEOUT):
        await warmed.wait()
    assert not index.ready
    assert index.scope_warmed(await scope())

    # With the scope warm and the full build still paused, recall is served from the index, never the fallback.
    indexed = IndexedHistorySource(index, _NeverScanned(), scope=scope, conversation_id=lambda: 'current')
    served = _match_ids(await indexed.search('garnet', conversation_id=None, run_id=None, limit=10, context_lines=0))
    assert served == scanned
    assert not index.ready

    release.set()
    with anyio.fail_after(READINESS_WAIT_TIMEOUT):
        await index.wait()
    assert index.ready
    await index.stop(_OWNER)


@pytest.mark.skipif(sys.platform == 'win32', reason='the build lock is a POSIX `fcntl` lock')
async def test_another_process_holding_the_global_lock_does_not_block_the_scoped_warm_up(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The scoped warm-up runs before the lock, so a process holding it does not keep this repository from the index."""
    import fcntl

    monkeypatch.setattr(search_index_module, '_INDEX_RETRY_SECONDS', 0.01)
    database = tmp_path / 'sessions.db'
    store = SqliteSessionStore(database=database)
    steps = _indexed_steps(store)
    catalog = _StoreCatalog(store)
    repo = _init_repo(tmp_path / 'repo')
    await _save(store, steps, 'here', repo)
    index = search_index(steps)
    assert index is not None

    real = index.source.search
    warmed = anyio.Event()

    async def signalling(query: str, **kwargs: object) -> object:
        result = await real(query, **kwargs)  # pyright: ignore[reportArgumentType]
        if kwargs.get('conversation_ids') is not None:
            warmed.set()
        return result

    monkeypatch.setattr(index.source, 'search', signalling)
    scope = _scope(catalog, repo)

    with (database.parent / 'sessions.db.search-index.lock').open('a') as other_process:
        fcntl.flock(other_process, fcntl.LOCK_EX)
        index.start(_OWNER, scope=scope)
        with anyio.fail_after(READINESS_WAIT_TIMEOUT):
            await warmed.wait()
        assert index.scope_warmed(await scope())
        assert not index.ready
        fcntl.flock(other_process, fcntl.LOCK_UN)
    with anyio.fail_after(READINESS_WAIT_TIMEOUT):
        await index.wait()
    assert index.ready
    await index.stop(_OWNER)


async def test_an_empty_scope_stays_scoped_and_never_searches_every_conversation(tmp_path: Path) -> None:
    """An empty repository searches only its own (and the current) conversation, so an unrelated backlog stays out."""
    store = SqliteSessionStore(database=tmp_path / 'sessions.db')
    steps = _indexed_steps(store)
    catalog = _StoreCatalog(store)
    empty_repo = _init_repo(tmp_path / 'repo')
    other = _init_repo(tmp_path / 'other')
    await _save(store, steps, 'elsewhere', other)
    index = search_index(steps)
    assert index is not None and not index.ready

    # The empty scope is warm with no warm-up, so recall uses the index at once, scoped to nothing (no `current`).
    scope = _scope(catalog, empty_repo)
    assert await scope() == set()
    assert index.scope_warmed(await scope())
    source = IndexedHistorySource(index, _NeverScanned(), scope=scope, conversation_id=None)
    assert await source.search('garnet', conversation_id=None, run_id=None, limit=10, context_lines=0) == []

    # The backlog is there to be found: the full build reaches it, proving the empty scope held recall back, not a gap.
    await _built(index)
    whole = await index.source.search('garnet', conversation_id=None, run_id=None, limit=10, context_lines=0)
    assert _match_ids(whole) == ['elsewhere']
    await index.stop(_OWNER)


async def test_a_cancelled_scoped_warm_up_leaves_the_scope_unready(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Cancelling the build mid-warm-up leaves the scope unready: recall scans until a later build warms it."""
    store = SqliteSessionStore(database=tmp_path / 'sessions.db')
    steps = _indexed_steps(store)
    catalog = _StoreCatalog(store)
    repo = _init_repo(tmp_path / 'repo')
    await _save(store, steps, 'here', repo)
    index = search_index(steps)
    assert index is not None

    started, cancelled = anyio.Event(), anyio.Event()

    async def hang_scope(query: str, **kwargs: object) -> object:
        # The scoped warm-up runs before the full build, so it is the first search the build makes.
        assert kwargs.get('conversation_ids') is not None
        started.set()
        try:
            await anyio.sleep_forever()
        finally:
            cancelled.set()

    monkeypatch.setattr(index.source, 'search', hang_scope)
    scope = _scope(catalog, repo)
    index.start(_OWNER, scope=scope)
    with anyio.fail_after(READINESS_WAIT_TIMEOUT):
        await started.wait()

    await index.stop(_OWNER)
    assert cancelled.is_set()
    assert not index.ready
    assert not index.scope_warmed(await scope())


async def test_a_failing_scoped_warm_up_does_not_hold_up_the_full_build(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A scoped warm-up that keeps failing leaves its scope unready, and the full build still runs."""
    store = SqliteSessionStore(database=tmp_path / 'sessions.db')
    steps = _indexed_steps(store)
    catalog = _StoreCatalog(store)
    repo = _init_repo(tmp_path / 'repo')
    await _save(store, steps, 'here', repo)
    index = search_index(steps)
    assert index is not None

    real = index.source.search

    async def fail_every_scope(query: str, **kwargs: object) -> object:
        if kwargs.get('conversation_ids') is not None:
            raise OSError('disk I/O error')
        return await real(query, **kwargs)  # pyright: ignore[reportArgumentType]

    monkeypatch.setattr(index.source, 'search', fail_every_scope)
    scope = _scope(catalog, repo)
    index.start(_OWNER, scope=scope)
    with anyio.fail_after(READINESS_WAIT_TIMEOUT):
        await index.wait()
    assert index.ready
    assert not index.scope_warmed(await scope())
    await index.stop(_OWNER)


@pytest.mark.skipif(sys.platform == 'win32', reason='the build lock is a POSIX `fcntl` lock')
async def test_a_failed_scoped_warm_up_is_retried_and_then_warms_the_scope(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A scoped warm-up that fails leaves the scope unready; while another process builds, the retry warms it."""
    import fcntl

    monkeypatch.setattr(search_index_module, '_INDEX_RETRY_SECONDS', 0.01)
    database = tmp_path / 'sessions.db'
    store = SqliteSessionStore(database=database)
    steps = _indexed_steps(store)
    catalog = _StoreCatalog(store)
    repo = _init_repo(tmp_path / 'repo')
    await _save(store, steps, 'here', repo)
    index = search_index(steps)
    assert index is not None

    real = index.source.search
    failures: list[str] = []
    warmed = anyio.Event()

    async def fail_scope_once(query: str, **kwargs: object) -> object:
        if kwargs.get('conversation_ids') is not None and not failures:
            failures.append(query)
            raise OSError('disk I/O error')
        result = await real(query, **kwargs)  # pyright: ignore[reportArgumentType]
        if kwargs.get('conversation_ids') is not None:
            warmed.set()
        return result

    monkeypatch.setattr(index.source, 'search', fail_scope_once)
    scope = _scope(catalog, repo)

    with (database.parent / 'sessions.db.search-index.lock').open('a') as other_process:
        fcntl.flock(other_process, fcntl.LOCK_EX)
        index.start(_OWNER, scope=scope)
        with anyio.fail_after(READINESS_WAIT_TIMEOUT):
            await warmed.wait()
        assert failures == ['index']
        assert index.scope_warmed(await scope())
        assert not index.ready
        fcntl.flock(other_process, fcntl.LOCK_UN)
    with anyio.fail_after(READINESS_WAIT_TIMEOUT):
        await index.wait()
    assert index.ready
    await index.stop(_OWNER)


def test_repo_scope_is_none_without_a_session_catalog() -> None:
    """A host with no session catalog starts no scoped warm-up, only the full build."""
    host = PluginHost[None](
        name='coder',
        console=Console(file=io.StringIO()),
        settings={},
        conversation=Transcript(conversation_id='current'),
        sessions=None,
        directory=lambda: Path.cwd(),
    )
    assert repo_scope(host) is None


async def test_the_scoped_search_joins_the_current_conversation_outside_the_repository(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The scoped index search joins the current conversation, even when it is no saved repository session.

    The current conversation has a step run but no catalog entry, so `scope()` leaves it out; only the
    `repo_ids | {current}` join reaches it. Dropping that join would drop its match and fail this test.
    """
    store = SqliteSessionStore(database=tmp_path / 'sessions.db')
    steps = _indexed_steps(store)
    catalog = _StoreCatalog(store)
    repo = _init_repo(tmp_path / 'repo')
    await _save(store, steps, 'here', repo)
    # A step run for the current conversation, with no saved catalog entry, so it falls outside `scope()`.
    await _record_step_run(
        steps, run_id='run-current', conversation_id='current', messages=_exchange('garnet-now', 'ok')
    )
    index = search_index(steps)
    assert index is not None

    scope = _scope(catalog, repo)
    assert await scope() == {'here'}

    real = index.source.search
    release, warmed = anyio.Event(), anyio.Event()

    async def gated(query: str, **kwargs: object) -> object:
        if _is_full_build(kwargs):
            await release.wait()
        result = await real(query, **kwargs)  # pyright: ignore[reportArgumentType]
        if kwargs.get('conversation_ids') is not None:
            warmed.set()
        return result

    monkeypatch.setattr(index.source, 'search', gated)
    index.start(_OWNER, scope=scope)
    with anyio.fail_after(READINESS_WAIT_TIMEOUT):
        await warmed.wait()
    assert not index.ready

    source = IndexedHistorySource(index, _NeverScanned(), scope=scope, conversation_id=lambda: 'current')
    served = _match_ids(await source.search('garnet', conversation_id=None, run_id=None, limit=10, context_lines=0))
    assert served == ['current', 'here']

    release.set()
    with anyio.fail_after(READINESS_WAIT_TIMEOUT):
        await index.wait()
    await index.stop(_OWNER)


async def test_the_current_conversation_saved_after_the_warm_up_keeps_recall_on_the_index(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Recall stays on the index once the current conversation's first turn is saved in the repository.

    That turn makes it a repository session the warm-up never indexed. Recall must not go back to scanning until
    the next warm-up, which waits for the full build when this process holds the lock.
    """
    store = SqliteSessionStore(database=tmp_path / 'sessions.db')
    steps = _indexed_steps(store)
    catalog = _StoreCatalog(store)
    repo = _init_repo(tmp_path / 'repo')
    await _save(store, steps, 'here', repo)
    index = search_index(steps)
    assert index is not None

    real = index.source.search
    release, warmed = anyio.Event(), anyio.Event()

    async def gated(query: str, **kwargs: object) -> object:
        if _is_full_build(kwargs):
            await release.wait()
        result = await real(query, **kwargs)  # pyright: ignore[reportArgumentType]
        if kwargs.get('conversation_ids') is not None:
            warmed.set()
        return result

    monkeypatch.setattr(index.source, 'search', gated)
    scope = _scope(catalog, repo)
    index.start(_OWNER, scope=scope)
    with anyio.fail_after(READINESS_WAIT_TIMEOUT):
        await warmed.wait()
    assert not index.ready

    # The session's first turn is saved in the repository after the warm-up.
    await _save(store, steps, 'current', repo)
    assert await scope() == {'here', 'current'}
    assert not index.scope_warmed(await scope())

    source = IndexedHistorySource(index, _NeverScanned(), scope=scope, conversation_id=lambda: 'current')
    served = _match_ids(await source.search('garnet', conversation_id=None, run_id=None, limit=10, context_lines=0))
    assert served == ['current', 'here']

    release.set()
    with anyio.fail_after(READINESS_WAIT_TIMEOUT):
        await index.wait()
    await index.stop(_OWNER)


async def test_the_warm_up_indexes_only_the_newest_repository_sessions_recall_reads(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The warm-up indexes the newest sessions repository recall reads, for any model, not the whole repository.

    With more repository sessions than `_MAX_REPO_SESSIONS`, it warms the newest overall and the newest held with
    each model, so a large repository's first pass stays small. Recall served from it reads the same newest sessions
    the scan would, and never scans.
    """
    monkeypatch.setattr(coder_recall, '_MAX_REPO_SESSIONS', 2)
    store = SqliteSessionStore(database=tmp_path / 'sessions.db')
    steps = _indexed_steps(store)
    catalog = _StoreCatalog(store)
    repo = _init_repo(tmp_path / 'repo')
    for conversation_id in ('oldest', 'older', 'newer', 'newest'):
        await _save(store, steps, conversation_id, repo)
    await _save(store, steps, 'other-model', repo, model='openai:gpt-5')
    index = search_index(steps)
    assert index is not None

    real = index.source.search
    release, warmed = anyio.Event(), anyio.Event()

    async def gated(query: str, **kwargs: object) -> object:
        if _is_full_build(kwargs):
            await release.wait()
        result = await real(query, **kwargs)  # pyright: ignore[reportArgumentType]
        if kwargs.get('conversation_ids') is not None:
            warmed.set()
        return result

    monkeypatch.setattr(index.source, 'search', gated)
    monkeypatch.setattr(coder_recall, '_scan', _never_scan)

    host = _coder_host(workspace=repo, conversation_id='current', steps=steps, sessions=catalog)
    plugin = CoderPlugin[None].from_host(host)
    await plugin.on_session_start(SessionStart(agent=Agent(TestModel())))
    with anyio.fail_after(READINESS_WAIT_TIMEOUT):
        await warmed.wait()
    assert not index.ready
    # The newest two overall (`other-model`, `newest`) and the newest two held with each model, and no older ones.
    assert index.scope_warmed({'other-model', 'newest', 'newer'})
    assert not index.scope_warmed({'older'})
    assert not index.scope_warmed({'oldest'})

    result, _ = await _run_search(host=host, query='garnet')
    assert 'garnet-newest' in result
    assert 'garnet-newer' in result
    assert 'garnet-older' not in result
    assert 'garnet-oldest' not in result
    assert 'garnet-other-model' not in result

    release.set()
    with anyio.fail_after(READINESS_WAIT_TIMEOUT):
        await index.wait()
    await plugin.on_session_end(SessionEnd(reason='exit'))


async def test_the_coder_session_warms_the_repository_and_recall_uses_the_index_for_its_model(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """End to end through the plugin: `on_session_start` warms every model, recall serves its own model from the index.

    The repository holds a session on another model, so the warmed scope is wider than recall's model-filtered
    scope. With the full build paused, recall is served from the index (never scanning the fallback) for the active
    model's sessions only, exercising both production call sites' `scope=` wiring and their subset relationship.
    """
    store = SqliteSessionStore(database=tmp_path / 'sessions.db')
    steps = _indexed_steps(store)
    catalog = _StoreCatalog(store)
    repo = _init_repo(tmp_path / 'repo')
    await _save(store, steps, 'here', repo)
    await _save(store, steps, 'other-model', repo, model='openai:gpt-5')
    index = search_index(steps)
    assert index is not None

    real = index.source.search
    release, warmed = anyio.Event(), anyio.Event()

    async def gated(query: str, **kwargs: object) -> object:
        if _is_full_build(kwargs):
            await release.wait()
        result = await real(query, **kwargs)  # pyright: ignore[reportArgumentType]
        if kwargs.get('conversation_ids') is not None:
            warmed.set()
        return result

    monkeypatch.setattr(index.source, 'search', gated)

    scanned = False
    real_scan = coder_recall._scan  # pyright: ignore[reportPrivateUsage]

    # Recall served from the index never scans, so this never runs.
    async def tracking_scan(  # pragma: no cover
        source: HistorySource,
        query: str,
        *,
        conversation_id: str | None,
        run_id: str | None,
        limit: int,
        context_lines: int,
    ) -> HistoryMatches:
        nonlocal scanned
        scanned = True
        return await real_scan(
            source, query, conversation_id=conversation_id, run_id=run_id, limit=limit, context_lines=context_lines
        )

    monkeypatch.setattr(coder_recall, '_scan', tracking_scan)

    host = _coder_host(workspace=repo, conversation_id='current', steps=steps, sessions=catalog)
    plugin = CoderPlugin[None].from_host(host)
    await plugin.on_session_start(SessionStart(agent=Agent(TestModel())))
    with anyio.fail_after(READINESS_WAIT_TIMEOUT):
        await warmed.wait()
    assert not index.ready
    # The warm-up spans every model; recall's scope is narrowed to the active model (here, none).
    assert index.scope_warmed({'here', 'other-model'})

    result, _ = await _run_search(host=host, query='garnet')
    assert 'garnet-here' in result
    assert 'garnet-other-model' not in result
    assert not scanned

    release.set()
    with anyio.fail_after(READINESS_WAIT_TIMEOUT):
        await index.wait()
    assert index.ready
    await plugin.on_session_end(SessionEnd(reason='exit'))
