"""`coder` and `compaction` recall over the step store's search index, and the scan they fall back to until it is built.

Not VCR tests: the behavior is local SQLite index upkeep and which saved sessions a search reaches.
"""

from __future__ import annotations

import fcntl
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

import anyio
import pytest

from pydantic_ai import Agent
from pydantic_ai.models.test import TestModel
from pydantic_ai_harness.conversation_search import SnapshotHistorySource
from pydantic_ai_harness.step_persistence import InMemoryStepStore
from pydantic_ai_harness.step_persistence.conversations import ConversationSummary, SqliteSessionStore
from pydantic_ai_pax.builtin_plugins import coder_recall
from pydantic_ai_pax.builtin_plugins.coder import CoderPlugin
from pydantic_ai_pax.builtin_plugins.coder_recall import (
    IndexedHistorySource,
    SearchIndex,
    conversation_source,
    search_index,
)
from pydantic_ai_pax.plugins import SessionEnd, SessionStart
from pydantic_ai_pax.runtime.session import SessionStepStore, step_store
from tests._timeouts import READINESS_WAIT_TIMEOUT
from tests.pax.test_coder_recall import (
    _coder_host,  # pyright: ignore[reportPrivateUsage]
    _exchange,  # pyright: ignore[reportPrivateUsage]
    _init_repo,  # pyright: ignore[reportPrivateUsage]
    _record_step_run,  # pyright: ignore[reportPrivateUsage]
    _run_search,  # pyright: ignore[reportPrivateUsage]
    _StoreCatalog,  # pyright: ignore[reportPrivateUsage]
)


async def _built(index: SearchIndex) -> None:
    index.start()
    with anyio.fail_after(READINESS_WAIT_TIMEOUT):
        await index.wait()
    assert index.ready


async def _save(
    store: SqliteSessionStore, steps: SessionStepStore, conversation_id: str, workspace: Path, **summary: object
) -> None:
    messages = _exchange(f'garnet-{conversation_id}', 'ok')
    await store.save(
        summary=ConversationSummary(id=conversation_id, workspace=str(workspace), **summary), messages=messages
    )  # pyright: ignore[reportArgumentType]
    await _record_step_run(steps, run_id=f'run-{conversation_id}', conversation_id=conversation_id, messages=messages)


async def test_recall_reaches_every_saved_session_once_the_index_is_built(tmp_path: Path) -> None:
    store = SqliteSessionStore(database=tmp_path / 'sessions.db')
    steps = step_store(store)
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


async def test_the_index_is_left_to_the_process_holding_its_lock(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(coder_recall, '_INDEX_RETRY_SECONDS', 0)
    database = tmp_path / 'sessions.db'
    store = SqliteSessionStore(database=database)
    steps = step_store(store)
    await _save(store, steps, 'here', tmp_path)
    index = SearchIndex(database)
    turned_away = anyio.Event()
    build_lock = coder_recall._build_lock  # pyright: ignore[reportPrivateUsage]

    @contextmanager
    def watched(database: Path) -> Iterator[bool]:
        with build_lock(database) as held:
            if not held:
                turned_away.set()
            yield held

    monkeypatch.setattr(coder_recall, '_build_lock', watched)

    with (tmp_path / 'sessions.db.search-index.lock').open('a') as other_process:
        fcntl.flock(other_process, fcntl.LOCK_EX)
        index.start()
        with anyio.fail_after(READINESS_WAIT_TIMEOUT):
            await turned_away.wait()
        assert not index.ready
        fcntl.flock(other_process, fcntl.LOCK_UN)
    await _built(index)
    # Starting a built index does nothing.
    index.start()
    await index.stop()


async def test_a_failed_build_is_retried(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(coder_recall, '_INDEX_RETRY_SECONDS', 0.01)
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
    started = anyio.Event()

    async def never(query: str, **kwargs: object) -> object:
        started.set()
        await anyio.sleep_forever()

    monkeypatch.setattr(index.source, 'search', never)
    await index.wait()  # Nothing started yet.
    index.start()
    index.start()
    await started.wait()

    await index.stop()
    assert not index.ready
    await index.stop()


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
    index.start()
    await started.wait()
    await index.stop()
    assert not index.ready

    # The lock file was let go, so the next start (the next session) takes it and finishes the build.
    monkeypatch.setattr(index.source, 'search', search)
    await _built(index)
    matches = await index.source.search('garnet', conversation_id=None, run_id=None, limit=10, context_lines=0)
    assert [match.conversation_id for match in matches] == ['here']


async def test_coder_builds_the_index_while_the_session_runs(tmp_path: Path) -> None:
    store = SqliteSessionStore(database=tmp_path / 'sessions.db')
    steps = step_store(store)
    host = _coder_host(workspace=tmp_path, conversation_id='current', steps=steps, sessions=_StoreCatalog(store))
    plugin = CoderPlugin[None].from_host(host)
    index = search_index(steps)
    assert index is not None

    await plugin.on_session_start(SessionStart(agent=Agent(TestModel())))
    with anyio.fail_after(READINESS_WAIT_TIMEOUT):
        await index.wait()
    assert index.ready
    await plugin.on_session_end(SessionEnd(reason='quit'))

    off = _coder_host(
        workspace=tmp_path,
        conversation_id='current',
        steps=InMemoryStepStore(),
        sessions=None,
        extra_settings={'session_recall': False},
    )
    await CoderPlugin[None].from_host(off).on_session_start(SessionStart(agent=Agent(TestModel())))


async def test_conversation_scope_uses_the_index_once_built(tmp_path: Path) -> None:
    store = SqliteSessionStore(database=tmp_path / 'sessions.db')
    steps = step_store(store)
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
