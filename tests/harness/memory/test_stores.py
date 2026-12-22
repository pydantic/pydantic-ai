"""Contract and backend tests for memory stores."""

from __future__ import annotations

import hashlib
import json
import os
import sqlite3
import sys
import uuid
from collections.abc import Mapping, Sequence
from contextlib import AbstractAsyncContextManager, nullcontext
from dataclasses import dataclass, field, replace
from importlib.util import find_spec
from pathlib import Path
from types import TracebackType
from typing import Protocol

import anyio
import anyio.lowlevel
import pytest

from pydantic_ai.capabilities import LocalWorkspace
from pydantic_ai.exceptions import UserError
from pydantic_ai.workspaces import (
    CommandResult,
    FileEntry,
    LocalWorkspaceBackend,
    Workspace,
    WorkspaceCommand,
    WorkspaceError,
    WorkspaceRef,
    WorkspaceTimeoutError,
    WorkspaceUnavailableError,
)
from pydantic_ai_harness import HarnessDeprecationWarning
from pydantic_ai_harness.memory import (
    ChildListingMemoryStore,
    FileMemoryStore,
    InMemoryMemoryStore,
    MemoryConflictError,
    MemoryFile,
    MemoryOperation,
    MemoryOperationConflictError,
    MemoryStore,
    MetadataMemoryStore,
    PostgresConnection,
    PostgresMemoryStore,
    PostgresPool,
    SearchableMemoryStore,
    SqliteMemoryStore,
)


class Store(ChildListingMemoryStore, SearchableMemoryStore, Protocol):
    """Combined contract implemented by the bundled stores."""


def test_wildcard_import_skips_the_optional_pixeltable_store(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(sys.modules, 'pixeltable', None)
    namespace: dict[str, object] = {}
    exec('from pydantic_ai_harness.memory import *', namespace)
    assert 'InMemoryMemoryStore' in namespace
    assert 'PixeltableMemoryStore' not in namespace


def test_unknown_memory_attribute_raises() -> None:
    import pydantic_ai_harness.memory as memory

    with pytest.raises(AttributeError, match="has no attribute 'MissingStore'"):
        memory.MissingStore


_PIXELTABLE_INDEX = 3  # `_local_store` gives this index the Pixeltable store.


@pytest.fixture(autouse=True)
def _start_pixeltable_before_its_store(request: pytest.FixtureRequest) -> None:
    """Have `pixeltable_catalog` start Pixeltable before a test that `_local_store` gives the Pixeltable store."""
    if 'index' in request.fixturenames and request.getfixturevalue('index') == _PIXELTABLE_INDEX:
        request.getfixturevalue('pixeltable_catalog')


_PIXELTABLE = pytest.param(
    _PIXELTABLE_INDEX, marks=pytest.mark.skipif(find_spec('pixeltable') is None, reason='pixeltable extra')
)
_STORE_INDEXES = (0, 1, 2, _PIXELTABLE)
_VERSION_INDEXES = (0, 2, _PIXELTABLE)


def _local_stores(tmp_path: Path) -> list[Store]:
    return [
        InMemoryMemoryStore(),
        FileMemoryStore('files', workspace=LocalWorkspaceBackend(tmp_path)),
        SqliteMemoryStore(database=tmp_path / 'memory.sqlite3'),
    ]


def _local_store(tmp_path: Path, index: int) -> Store:
    if index != _PIXELTABLE_INDEX:
        return _local_stores(tmp_path)[index]
    from pydantic_ai_harness.memory import PixeltableMemoryStore

    # The session-wide `PIXELTABLE_HOME` is a temporary catalog, so each test only needs its own table.
    return PixeltableMemoryStore(table_name=f'harness_contract_{uuid.uuid4().hex[:8]}.memory')


@pytest.mark.parametrize('index', _STORE_INDEXES)
async def test_local_store_compare_and_set_contract(tmp_path: Path, index: int) -> None:
    store = _local_store(tmp_path, index)

    created = await store.write('notes/main.md', 'one', expected_version=None)
    assert created.version is not None
    assert not created.replayed
    assert not created.existed
    file = await store.read('notes/main.md', max_chars=1_000)
    assert file is not None
    assert file.content == 'one'
    assert file.version == created.version
    assert file.operation_id is None

    updated = await store.write('notes/main.md', 'two', expected_version=file.version)
    assert updated.version is not None
    assert updated.version != created.version
    assert updated.existed
    with pytest.raises(MemoryConflictError):
        await store.write('notes/main.md', 'stale', expected_version=file.version)
    with pytest.raises(MemoryConflictError):
        await store.delete('notes/main.md', expected_version=file.version)

    deleted = await store.delete('notes/main.md', expected_version=updated.version)
    assert deleted.version is None
    assert deleted.existed
    assert await store.read('notes/main.md', max_chars=1_000) is None


async def _assert_write_metadata_contract(store: MetadataMemoryStore) -> None:
    async def metadata() -> Mapping[str, str] | None:
        file = await store.read('notes/main.md', max_chars=1_000)
        assert file is not None
        return file.metadata

    ui = {'updated_by': 'ui', 'actor_id': 'user-1'}
    agent = {'updated_by': 'agent'}
    created = await store.write_with_metadata('notes/main.md', 'one', expected_version=None, metadata=ui)
    assert await metadata() == ui

    # A write records only itself: one without metadata leaves none, not the previous writer's.
    plain = await store.write('notes/main.md', 'two', expected_version=created.version)
    assert await metadata() is None

    operation = MemoryOperation(id='run-1:call-1', fingerprint='write:notes/main.md:three')
    written = await store.write_with_metadata(
        'notes/main.md', 'three', expected_version=plain.version, operation=operation, metadata=agent
    )
    assert await metadata() == agent
    with pytest.raises(MemoryConflictError):
        await store.write_with_metadata('notes/main.md', 'stale', expected_version=plain.version, metadata=ui)
    file = await store.read('notes/main.md', max_chars=1_000)
    assert file is not None
    assert (file.content, file.metadata) == ('three', agent)

    # A replay returns the receipt and keeps the metadata of the write it replays.
    replay = await store.write_with_metadata(
        'notes/main.md', 'three', expected_version=plain.version, operation=operation, metadata=ui
    )
    assert (replay.replayed, replay.version) == (True, written.version)
    assert await store.get_operation(operation) == replay
    assert await metadata() == agent

    # An empty mapping is no metadata.
    emptied = await store.write_with_metadata('notes/main.md', 'four', expected_version=written.version, metadata={})
    assert await metadata() is None

    # A delete removes the metadata with the file, so a recreated file does not inherit it.
    tagged = await store.write_with_metadata('notes/main.md', 'five', expected_version=emptied.version, metadata=ui)
    await store.delete('notes/main.md', expected_version=tagged.version)
    assert await store.read('notes/main.md', max_chars=1_000) is None
    await store.write('notes/main.md', 'six', expected_version=None)
    assert await metadata() is None


@pytest.mark.parametrize('index', (0, 2))
async def test_local_store_write_metadata_contract(tmp_path: Path, index: int) -> None:
    store = _local_stores(tmp_path)[index]
    assert isinstance(store, MetadataMemoryStore)
    await _assert_write_metadata_contract(store)


@pytest.mark.parametrize('index', (0, 2))
@pytest.mark.parametrize(
    ('metadata', 'error', 'message'),
    [
        ({'updated_by': 1}, TypeError, 'must be strings'),
        ({'note': 'x' * 4_096}, ValueError, 'the limit is 4096'),
        ({'updated_by': 'u\x00i'}, ValueError, 'NUL'),
    ],
)
async def test_local_store_rejects_invalid_metadata_before_writing(
    tmp_path: Path, index: int, metadata: dict[str, object], error: type[Exception], message: str
) -> None:
    store = _local_stores(tmp_path)[index]
    assert isinstance(store, MetadataMemoryStore)
    created = await store.write_with_metadata('main.md', 'kept', expected_version=None, metadata={'updated_by': 'ui'})

    with pytest.raises(error, match=message):
        await store.write_with_metadata(
            'main.md',
            'replaced',
            expected_version=created.version,
            metadata=metadata,  # pyright: ignore[reportArgumentType]
        )

    file = await store.read('main.md', max_chars=100)
    assert file is not None
    assert (file.content, file.metadata) == ('kept', {'updated_by': 'ui'})


async def test_file_store_does_not_record_metadata(tmp_path: Path) -> None:
    """Its sidecar files could not be written in one atomic step with the Markdown, nor kept from the model."""
    store = FileMemoryStore('.', workspace=LocalWorkspaceBackend(tmp_path))
    assert not isinstance(store, MetadataMemoryStore)
    await store.write('main.md', 'content', expected_version=None)
    file = await store.read('main.md', max_chars=100)
    assert file is not None
    assert file.metadata is None


def test_memory_file_with_metadata_stays_hashable() -> None:
    file = MemoryFile(content='a', version='1', operation_id=None, truncated=False, metadata={'updated_by': 'ui'})
    assert hash(file) == hash(MemoryFile(content='a', version='1', operation_id=None, truncated=False))


@pytest.mark.parametrize('index', _VERSION_INDEXES)  # `FileMemoryStore` versions are content hashes; see below.
async def test_local_store_versions_do_not_repeat_after_delete_and_recreate(tmp_path: Path, index: int) -> None:
    store = _local_store(tmp_path, index)
    first = await store.write('main.md', 'same', expected_version=None)
    await store.delete('main.md', expected_version=first.version)
    recreated = await store.write('main.md', 'same', expected_version=None)

    assert recreated.version != first.version
    with pytest.raises(MemoryConflictError):
        await store.write('main.md', 'stale', expected_version=first.version)
    with pytest.raises(MemoryConflictError):
        await store.delete('main.md', expected_version=first.version)


@pytest.mark.parametrize('index', _STORE_INDEXES)
async def test_local_store_search_skips_nested_scopes(tmp_path: Path, index: int) -> None:
    store = _local_store(tmp_path, index)
    await store.write('acme/main/MEMORY.md', 'tea', expected_version=None)
    await store.write('acme/main/main/MEMORY.md', 'tea tea', expected_version=None)
    await store.write('acme/main/main/notes.md', 'tea tea tea', expected_version=None)
    await store.write('acme/main/notes.md', 'more tea', expected_version=None)

    result = await store.search('acme/main/', 'tea', limit=10, max_files=2, max_chars=100, max_file_chars=100)
    assert [match.path for match in result.matches] == ['acme/main/MEMORY.md', 'acme/main/notes.md']
    assert result.scanned == 2
    assert not result.truncated
    # A prefix that ends mid-name matches the direct children it begins.
    partial = await store.search('acme/main/no', 'tea', limit=10, max_files=10, max_chars=100, max_file_chars=100)
    assert [match.path for match in partial.matches] == ['acme/main/notes.md']
    assert await store.list_paths('acme/main/', limit=10) == [
        'acme/main/MEMORY.md',
        'acme/main/main/MEMORY.md',
        'acme/main/main/notes.md',
        'acme/main/notes.md',
    ]


@pytest.mark.parametrize('index', _STORE_INDEXES)
async def test_local_store_lists_child_paths_without_nested_scopes(tmp_path: Path, index: int) -> None:
    store = _local_store(tmp_path, index)
    assert isinstance(store, ChildListingMemoryStore)
    for path in ['acme/main/MEMORY.md', 'acme/main/main/MEMORY.md', 'acme/main/main/notes.md', 'acme/main/notes.md']:
        await store.write(path, 'tea', expected_version=None)

    assert await store.list_child_paths('acme/main/', limit=10) == ['acme/main/MEMORY.md', 'acme/main/notes.md']
    assert await store.list_child_paths('acme/main/', limit=1) == ['acme/main/MEMORY.md']
    assert await store.list_child_paths('acme/main/no', limit=10) == ['acme/main/notes.md']
    assert await store.list_child_paths('acme/', limit=10) == []
    with pytest.raises(ValueError, match='limit must be positive'):
        await store.list_child_paths('acme/', limit=0)


async def test_search_yields_to_the_event_loop_between_files() -> None:
    store = InMemoryMemoryStore()
    for index in range(20):
        await store.write(f'main/topic-{index:02}.md', 'tea', expected_version=None)
    ticks = 0
    searched = anyio.Event()

    async def tick() -> None:
        nonlocal ticks
        while not searched.is_set():
            ticks += 1
            await anyio.lowlevel.checkpoint()

    async with anyio.create_task_group() as task_group:
        task_group.start_soon(tick)
        await anyio.lowlevel.checkpoint()
        before = ticks
        result = await store.search('main/', 'tea', limit=20, max_files=20, max_chars=1_000, max_file_chars=100)
        during = ticks - before
        searched.set()
        assert len(result.matches) == 20
        # Scoring yields once per file, so other tasks keep running during a long scan.
        assert during >= 20


async def test_sqlite_store_prefix_queries_seek_the_path_index(tmp_path: Path) -> None:
    connection = sqlite3.connect(tmp_path / 'memory.sqlite3', check_same_thread=False)
    try:
        store = SqliteMemoryStore(connection=connection)
        await store.write('acme/main/MEMORY.md', 'tea', expected_version=None)
        statements: list[str] = []
        connection.set_trace_callback(statements.append)
        await store.list_paths('acme/main/', limit=10)
        await store.list_child_paths('acme/main/', limit=10)
        await store.search('acme/main/', 'tea', limit=10, max_files=10, max_chars=100, max_file_chars=100)
        connection.set_trace_callback(None)

        queries = [query for query in statements if query.startswith('SELECT') and 'FROM memory_files' in query]
        assert len(queries) == 3
        for query in queries:
            plan = ' '.join(str(row[3]) for row in connection.execute(f'EXPLAIN QUERY PLAN {query}'))
            assert plan.startswith('SEARCH memory_files USING'), plan
    finally:
        connection.close()


async def test_in_memory_store_keeps_the_most_recent_receipts() -> None:
    store = InMemoryMemoryStore()
    version = None
    operations = [MemoryOperation(id=f'op-{index}', fingerprint='write') for index in range(1_025)]
    for operation in operations:
        version = (await store.write('main.md', operation.id, expected_version=version, operation=operation)).version

    assert await store.get_operation(operations[0]) is None
    assert await store.get_operation(operations[1]) is not None
    assert await store.get_operation(operations[-1]) is not None


@pytest.mark.parametrize('path', ['./main.md', 'tenant/./main.md', 'tenant/.'])
async def test_store_paths_reject_dot_segments(path: str) -> None:
    with pytest.raises(ValueError, match='invalid memory path'):
        await InMemoryMemoryStore().write(path, 'content', expected_version=None)


@pytest.mark.parametrize('index', _STORE_INDEXES)
async def test_local_store_read_and_listing_bounds(tmp_path: Path, index: int) -> None:
    store = _local_store(tmp_path, index)
    created = await store.write('a.md', '0123456789', expected_version=None)
    await store.write('b.md', 'b', expected_version=None)
    await store.write('c.md', 'c', expected_version=None)

    bounded = await store.read('a.md', max_chars=4)
    assert bounded is not None
    assert bounded.content == '0123'
    assert bounded.version == created.version
    assert bounded.truncated
    complete = await store.read('a.md', max_chars=20)
    assert complete is not None
    assert complete.version == created.version
    assert not complete.truncated
    assert await store.list_paths(limit=2) == ['a.md', 'b.md']


@pytest.mark.parametrize('index', _STORE_INDEXES)
async def test_local_store_operation_receipts(tmp_path: Path, index: int) -> None:
    store = _local_store(tmp_path, index)
    operation = MemoryOperation(id='run-1:call-1', fingerprint='write:notes/main.md:one')

    first = await store.write('notes/main.md', 'one', expected_version=None, operation=operation)
    replay = await store.write('notes/main.md', 'one', expected_version=None, operation=operation)
    assert replay.version == first.version
    assert replay.replayed
    assert not replay.existed
    assert await store.get_operation(operation) == replay
    file = await store.read('notes/main.md', max_chars=1_000)
    assert file is not None
    assert file.operation_id == operation.id

    with pytest.raises(MemoryOperationConflictError):
        await store.get_operation(MemoryOperation(id=operation.id, fingerprint='different'))

    delete_operation = MemoryOperation(id='run-1:call-2', fingerprint='delete:missing.md')
    deleted = await store.delete('missing.md', expected_version=None, operation=delete_operation)
    assert not deleted.existed
    assert not deleted.replayed
    assert (await store.delete('missing.md', expected_version=None, operation=delete_operation)).replayed


@pytest.mark.parametrize('index', _STORE_INDEXES)
async def test_local_store_scoped_bounded_search(tmp_path: Path, index: int) -> None:
    store = _local_store(tmp_path, index)
    for path, content in (
        ('tenant-a/main/alpha.md', 'alpha alpha'),
        ('tenant-a/main/beta.md', 'alpha'),
        ('tenant-a/main/other.md', 'unrelated'),
        ('tenant-b/main/private.md', 'alpha alpha alpha'),
    ):
        await store.write(path, content, expected_version=None)

    result = await store.search('tenant-a/main/', 'alpha', limit=10, max_files=10, max_chars=80, max_file_chars=1_000)
    assert [match.path for match in result.matches] == [
        'tenant-a/main/alpha.md',
        'tenant-a/main/beta.md',
    ]
    assert result.scanned == 3
    assert not result.truncated
    assert sum(len(match.path) + len(match.snippet) for match in result.matches) <= 80

    bounded = await store.search('tenant-a/main/', 'alpha', limit=10, max_files=1, max_chars=80, max_file_chars=1_000)
    assert bounded.scanned == 1
    assert bounded.truncated
    tiny = await store.search('tenant-a/main/', 'alpha', limit=10, max_files=10, max_chars=1, max_file_chars=1_000)
    assert tiny.matches == []
    assert tiny.truncated

    for query, limit, max_files, max_chars, max_file_chars in (
        ('', 10, 10, 80, 1_000),
        ('alpha', 0, 10, 80, 1_000),
        ('alpha', 10, 0, 80, 1_000),
        ('alpha', 10, 10, 0, 1_000),
        ('alpha', 10, 10, 80, 0),
    ):
        empty = await store.search(
            '', query, limit=limit, max_files=max_files, max_chars=max_chars, max_file_chars=max_file_chars
        )
        assert empty.matches == []
        assert empty.scanned == 0
        assert not empty.truncated


@pytest.mark.parametrize('index', _STORE_INDEXES)
async def test_local_store_search_snippets_cover_tiny_and_offset_windows(tmp_path: Path, index: int) -> None:
    store = _local_store(tmp_path, index)
    await store.write('a', '012345alpha-tail', expected_version=None)

    tiny = await store.search('', 'alpha', limit=1, max_files=1, max_chars=3, max_file_chars=1_000)
    assert len(tiny.matches) == 1
    assert len(tiny.matches[0].snippet) == 2
    offset = await store.search('', 'alpha', limit=1, max_files=1, max_chars=12, max_file_chars=1_000)
    assert len(offset.matches) == 1
    assert offset.matches[0].snippet.startswith('...')


@pytest.mark.parametrize('index', _STORE_INDEXES)
async def test_local_store_search_bounds_each_file_and_ignores_namespace_prefix(tmp_path: Path, index: int) -> None:
    store = _local_store(tmp_path, index)
    namespace = 'n' * 180
    prefix = f'{namespace}/main/'
    await store.write(f'{prefix}note.md', 'prefix TARGET', expected_version=None)

    bounded = await store.search(prefix, 'target', limit=10, max_files=10, max_chars=100, max_file_chars=6)
    assert bounded.matches == []
    assert bounded.truncated
    cut_hit = await store.search(prefix, 'prefix', limit=10, max_files=10, max_chars=100, max_file_chars=6)
    assert [match.path for match in cut_hit.matches] == [f'{prefix}note.md']
    assert cut_hit.truncated
    namespace_result = await store.search(prefix, namespace, limit=10, max_files=10, max_chars=100, max_file_chars=100)
    assert namespace_result.matches == []
    visible = await store.search(prefix, 'target', limit=10, max_files=10, max_chars=20, max_file_chars=100)
    assert [match.path for match in visible.matches] == [f'{prefix}note.md']
    assert not visible.truncated


@pytest.mark.parametrize('index', _STORE_INDEXES)
@pytest.mark.parametrize('path', ('../escape.md', '/absolute.md', 'a//b.md', 'a/../../b.md', 'a b.md'))
async def test_local_stores_reject_unsafe_paths(tmp_path: Path, index: int, path: str) -> None:
    store = _local_store(tmp_path, index)
    with pytest.raises(ValueError):
        await store.read(path, max_chars=1_000)


@pytest.mark.parametrize('index', _STORE_INDEXES)
def test_bundled_stores_implement_public_protocols(tmp_path: Path, index: int) -> None:
    store = _local_store(tmp_path, index)
    assert isinstance(store, MemoryStore)
    assert isinstance(store, SearchableMemoryStore)


@pytest.mark.parametrize('index', _STORE_INDEXES)
async def test_local_stores_reject_non_positive_read_and_listing_bounds(tmp_path: Path, index: int) -> None:
    store = _local_store(tmp_path, index)
    with pytest.raises(ValueError, match='max_chars'):
        await store.read('main.md', max_chars=0)
    with pytest.raises(ValueError, match='limit'):
        await store.list_paths(limit=0)


async def test_in_memory_store_copies_and_indexes_initial_files() -> None:
    initial = {'a.md': 'a', 'b.md': 'b'}
    store = InMemoryMemoryStore(files=initial)
    initial['c.md'] = 'c'

    assert (await store.read('a.md', max_chars=10)) is not None
    assert await store.list_paths('a', limit=10) == ['a.md']
    assert await store.read('c.md', max_chars=10) is None
    assert await store.list_paths(limit=10) == ['a.md', 'b.md']


def test_in_memory_store_repr_omits_content() -> None:
    assert repr(InMemoryMemoryStore({'main/MEMORY.md': 'secret'})) == 'InMemoryMemoryStore()'


def test_in_memory_store_files_view_is_read_only() -> None:
    store = InMemoryMemoryStore(files={'a.md': 'a'})

    with pytest.raises(TypeError):
        exec("files['b.md'] = 'b'", {}, {'files': store.files})
    assert dict(store.files) == {'a.md': 'a'}


class _FlakyBackend(LocalWorkspaceBackend):
    """A local workspace that fails one chosen write, simulating a crash partway through a mutation."""

    _suffix: str | None = None
    _skip: int = 0

    def fail(self, suffix: str, *, skip: int = 0) -> None:
        """Fail the write to a path ending in `suffix` after letting `skip` such writes through."""
        self._suffix, self._skip = suffix, skip

    async def write_bytes(self, path: str, data: bytes) -> None:
        if self._suffix is not None and path.endswith(self._suffix):
            if not self._skip:
                self._suffix = None
                raise OSError('simulated crash')
            self._skip -= 1
        await super().write_bytes(path, data)


async def test_file_store_keeps_plain_markdown_in_the_workspace(tmp_path: Path) -> None:
    store = FileMemoryStore('memory', workspace=LocalWorkspaceBackend(tmp_path))
    operation = MemoryOperation(id='run-1:call-1', fingerprint='write:notes/main.md')
    written = await store.write('notes/main.md', '# Memory', expected_version=None, operation=operation)

    assert (tmp_path / 'memory/notes/main.md').read_text() == '# Memory'
    assert written.version == hashlib.sha256(b'# Memory').hexdigest()
    # The receipts file sits beside the Markdown but is neither listed nor addressable.
    assert (tmp_path / 'memory/.memory-operations.json').is_file()
    (tmp_path / 'memory/.memory-store.sqlite3').write_text('journal of an earlier release')
    assert await store.list_paths(limit=100) == ['notes/main.md']
    with pytest.raises(ValueError, match='reserved'):
        await store.read('.memory-operations.json', max_chars=1_000)


async def test_file_store_versions_are_content_hashes(tmp_path: Path) -> None:
    store = FileMemoryStore('.', workspace=LocalWorkspaceBackend(tmp_path))
    created = await store.write('main.md', 'original', expected_version=None)

    (tmp_path / 'main.md').write_text('external')
    with pytest.raises(MemoryConflictError):
        await store.write('main.md', 'replacement', expected_version=created.version)
    # Equal content is an equal version, so a stale caller holding it writes onto identical content.
    (tmp_path / 'main.md').write_text('original')
    assert (await store.write('main.md', 'replacement', expected_version=created.version)).existed


async def test_file_store_interrupted_write_is_applied_once(tmp_path: Path) -> None:
    backend = _FlakyBackend(tmp_path)
    store = FileMemoryStore('.', workspace=backend)
    created = await store.write('main.md', 'old', expected_version=None)
    operation = MemoryOperation(id='run-1:call-1', fingerprint='write:main.md:new')

    # The receipt is recorded, then the file write fails: the mutation never landed, so a replay redoes it.
    backend.fail('main.md')
    with pytest.raises(OSError, match='simulated crash'):
        await store.write('main.md', 'new', expected_version=created.version, operation=operation)
    assert await store.get_operation(operation) is None
    assert (tmp_path / 'main.md').read_text() == 'old'

    # The file lands, then recording completion fails: a replay finds the result instead of writing again.
    backend.fail('.memory-operations.json', skip=1)
    with pytest.raises(OSError, match='simulated crash'):
        await store.write('main.md', 'new', expected_version=created.version, operation=operation)
    receipt = await store.get_operation(operation)
    assert receipt is not None and receipt.replayed
    file = await store.read('main.md', max_chars=100)
    assert file is not None and (file.content, file.operation_id) == ('new', operation.id)


async def test_file_store_settles_an_interrupted_mutation_before_the_next_one_on_its_path(tmp_path: Path) -> None:
    backend = _FlakyBackend(tmp_path)
    store = FileMemoryStore('.', workspace=backend)
    created = await store.write('main.md', 'old', expected_version=None)
    delete = MemoryOperation(id='delete-1', fingerprint='delete:main.md')

    # A delete lands, then recording completion fails; the next write to the path finds it done.
    backend.fail('.memory-operations.json', skip=1)
    with pytest.raises(OSError, match='simulated crash'):
        await store.delete('main.md', expected_version=created.version, operation=delete)
    with pytest.raises(MemoryConflictError):
        await store.write('main.md', 'stale', expected_version=created.version)
    assert (await store.delete('main.md', expected_version=created.version, operation=delete)).replayed

    # Replaying the interrupted mutation itself settles it too.
    backend.fail('.memory-operations.json', skip=1)
    with pytest.raises(OSError, match='simulated crash'):
        await store.write('main.md', 'again', expected_version=None, operation=MemoryOperation('write-1', 'w'))
    assert (
        await store.write('main.md', 'again', expected_version=None, operation=MemoryOperation('write-1', 'w'))
    ).replayed

    # A write that never landed is dropped, and a plain write goes ahead.
    backend.fail('new.md')
    with pytest.raises(OSError, match='simulated crash'):
        await store.write('new.md', 'lost', expected_version=None, operation=MemoryOperation('write-2', 'w'))
    await store.write('new.md', 'plain', expected_version=None)
    assert await store.get_operation(MemoryOperation('write-2', 'w')) is None


async def test_file_store_listing_walks_only_the_requested_scope(tmp_path: Path) -> None:
    store = FileMemoryStore('.', workspace=LocalWorkspaceBackend(tmp_path))
    await store.write('tenant-a/unrelated.md', 'a', expected_version=None)
    await store.write('tenant-b/main.md', 'b', expected_version=None)
    await store.write('other.md', 'other', expected_version=None)
    os.symlink(tmp_path / 'tenant-a', tmp_path / 'tenant-b' / 'link')

    assert await store.list_paths('tenant-b/', limit=10) == ['tenant-b/main.md']
    assert await store.list_paths('tenant', limit=2) == ['tenant-a/unrelated.md', 'tenant-b/main.md']
    assert await store.list_paths('missing/', limit=10) == []


async def test_file_store_listing_rejects_symlinked_prefix(tmp_path: Path) -> None:
    root = tmp_path / 'root'
    outside = tmp_path / 'outside'
    root.mkdir()
    outside.mkdir()
    (outside / 'secret.md').write_text('secret')
    (root / 'alias').symlink_to(outside, target_is_directory=True)
    store = FileMemoryStore('.', workspace=LocalWorkspaceBackend(root))
    assert await store.list_paths('alias/', limit=10) == []


async def test_file_store_search_skips_a_file_that_disappears_after_listing(tmp_path: Path) -> None:
    class Disappearing(LocalWorkspaceBackend):
        async def read_bytes(self, path: str) -> bytes:
            if path.endswith('a.md'):
                raise FileNotFoundError(path)
            return await super().read_bytes(path)

    store = FileMemoryStore('.', workspace=Disappearing(tmp_path))
    await store.write('a.md', 'alpha', expected_version=None)
    await store.write('b.md', 'alpha', expected_version=None)

    result = await store.search('', 'alpha', limit=2, max_files=2, max_chars=100, max_file_chars=100)

    assert [match.path for match in result.matches] == ['b.md']
    assert result.truncated


async def test_file_store_reuses_root_realpath_within_bound_run(tmp_path: Path) -> None:
    root = tmp_path / 'root'
    root.mkdir()

    class CountingBackend(LocalWorkspaceBackend):
        root_calls = 0

        async def realpath(self, path: str) -> str:
            if path == str(root):
                self.root_calls += 1
            return await super().realpath(path)

    backend = CountingBackend(root)
    store = FileMemoryStore('.').bind(Workspace(backend))
    await store.write('main/first.md', 'one', expected_version=None)
    await store.write('main/second.md', 'two', expected_version=None)
    assert (root / 'main' / 'first.md').read_text() == 'one'
    assert (root / 'main' / 'second.md').read_text() == 'two'
    assert backend.root_calls == 1


async def test_file_store_rejects_symlink_escape(tmp_path: Path) -> None:
    root = tmp_path / 'root'
    outside = tmp_path / 'outside'
    root.mkdir()
    outside.mkdir()
    os.symlink(outside, root / 'link')

    with pytest.raises(ValueError, match='outside the store directory'):
        await FileMemoryStore('.', workspace=LocalWorkspaceBackend(root)).write(
            'link/escape.md', 'x', expected_version=None
        )
    assert not (outside / 'escape.md').exists()


async def test_file_store_refuses_to_read_through_a_symlink_escape(tmp_path: Path) -> None:
    root = tmp_path / 'root'
    (root / 'scope').mkdir(parents=True)
    (tmp_path / 'secret.txt').write_text('secret')
    os.symlink(tmp_path / 'secret.txt', root / 'scope' / 'MEMORY.md')

    with pytest.raises(ValueError, match='outside the store directory'):
        await FileMemoryStore('.', workspace=LocalWorkspaceBackend(root)).read('scope/MEMORY.md', max_chars=100)


async def test_file_store_refuses_a_symlink_into_another_namespace(tmp_path: Path) -> None:
    store = FileMemoryStore('.', workspace=LocalWorkspaceBackend(tmp_path))
    await store.write('alice/main/MEMORY.md', 'alice', expected_version=None)
    (tmp_path / 'bob' / 'main').mkdir(parents=True)
    os.symlink('../../alice/main/MEMORY.md', tmp_path / 'bob' / 'main' / 'notes.md')
    os.symlink('../alice', tmp_path / 'bob' / 'linked')

    for path in ('bob/main/notes.md', 'bob/linked/main/MEMORY.md'):
        with pytest.raises(ValueError, match='goes through a symlink'):
            await store.read(path, max_chars=100)
        with pytest.raises(ValueError, match='goes through a symlink'):
            await store.write(path, 'bob', expected_version=None)
    assert (tmp_path / 'alice' / 'main' / 'MEMORY.md').read_text() == 'alice'
    result = await store.search('bob/main/', 'alice', limit=10, max_files=10, max_chars=1000, max_file_chars=1000)
    assert result.matches == []


async def test_file_store_refuses_a_receipts_file_linked_outside_the_store(tmp_path: Path) -> None:
    root = tmp_path / 'root'
    root.mkdir()
    (tmp_path / 'victim.txt').write_text('keep')
    os.symlink(tmp_path / 'victim.txt', root / '.memory-operations.json')
    store = FileMemoryStore('.', workspace=LocalWorkspaceBackend(root))

    with pytest.raises(ValueError, match='outside the store directory'):
        await store.write('main.md', 'x', expected_version=None, operation=MemoryOperation('write-1', 'w'))
    assert (tmp_path / 'victim.txt').read_text() == 'keep'


async def test_file_store_settles_a_pending_receipt_only_inside_the_store(tmp_path: Path) -> None:
    root = tmp_path / 'root'
    root.mkdir()
    (tmp_path / 'secret.md').write_text('secret')
    os.symlink(tmp_path / 'secret.md', root / 'leak.md')
    receipt = {
        'id': 'probe',
        'fingerprint': 'w',
        'kind': 'write',
        'path': 'leak.md',
        'expected': None,
        'version': hashlib.sha256(b'secret').hexdigest(),
        'existed': False,
        'done': False,
    }
    (root / '.memory-operations.json').write_text(json.dumps([receipt]))
    store = FileMemoryStore('.', workspace=LocalWorkspaceBackend(root))

    # Settling compares the linked file's hash with the receipt, which would reveal its content.
    with pytest.raises(ValueError, match='outside the store directory'):
        await store.get_operation(MemoryOperation('probe', 'w'))


async def test_file_store_search_does_not_read_through_a_symlink_escape(tmp_path: Path) -> None:
    root = tmp_path / 'root'
    root.mkdir()
    (tmp_path / 'secret.md').write_text('alpha secret')
    (tmp_path / 'outside').mkdir()
    (tmp_path / 'outside' / 'other.md').write_text('alpha outside')
    os.symlink(tmp_path / 'secret.md', root / 'leak.md')
    os.symlink(tmp_path / 'outside', root / 'linked')
    store = FileMemoryStore('.', workspace=LocalWorkspaceBackend(root))
    await store.write('kept.md', 'alpha kept', expected_version=None)

    result = await store.search('', 'alpha', limit=10, max_files=10, max_chars=1000, max_file_chars=1000)

    assert [match.path for match in result.matches] == ['kept.md']


async def test_file_store_needs_a_workspace(tmp_path: Path) -> None:
    with pytest.raises(UserError, match='`FileMemoryStore` has no workspace'):
        await FileMemoryStore('memory').read('main.md', max_chars=10)
    with pytest.raises(TypeError, match='takes a workspace backend'):
        FileMemoryStore('memory', workspace=LocalWorkspace('.'))  # pyright: ignore[reportArgumentType]
    with pytest.warns(HarnessDeprecationWarning, match=r'workspace=LocalWorkspaceBackend\('):
        FileMemoryStore(tmp_path)
    # A store with its own workspace ignores the one it is bound to.
    store = FileMemoryStore('.', workspace=LocalWorkspaceBackend(tmp_path))
    assert store.bind(Workspace(LocalWorkspaceBackend(tmp_path / 'elsewhere'))) is store


def test_sqlite_store_requires_one_connection_source() -> None:
    with pytest.raises(ValueError, match='exactly one'):
        SqliteMemoryStore()
    connection = sqlite3.connect(':memory:', check_same_thread=False)
    try:
        with pytest.raises(ValueError, match='exactly one'):
            SqliteMemoryStore(database='memory.sqlite3', connection=connection)
    finally:
        connection.close()
    with pytest.raises(ValueError, match='per-call connections'):
        SqliteMemoryStore(database=':memory:')


async def test_sqlite_store_supports_caller_owned_connection() -> None:
    connection = sqlite3.connect(':memory:', check_same_thread=False)
    try:
        store = SqliteMemoryStore(connection=connection)
        await store.write('main.md', 'content', expected_version=None)
        assert (await store.list_paths(limit=100)) == ['main.md']
    finally:
        connection.close()


@pytest.mark.parametrize('encoding', ['UTF-8', 'UTF-16le', 'UTF-16be'])
@pytest.mark.parametrize('content', ['', '\x00match', 'aé€😀\x00match', '😀' * 5 + '\x00match', 'match\x00'])
async def test_sqlite_store_reads_nul_and_unicode_content(encoding: str, content: str) -> None:
    connection = sqlite3.connect(':memory:', check_same_thread=False)
    try:
        connection.execute(f"PRAGMA encoding = '{encoding}'")
        store = SqliteMemoryStore(connection=connection)
        await store.write('main.md', content, expected_version=None)

        for max_chars in sorted({1, 2, 3, max(1, len(content) - 1), len(content) + 1, max(1, len(content))}):
            file = await store.read('main.md', max_chars=max_chars)
            assert file is not None
            assert file.content == content[:max_chars]
            assert file.truncated is (len(content) > max_chars)
    finally:
        connection.close()


@pytest.mark.parametrize('encoding', ['UTF-8', 'UTF-16le', 'UTF-16be'])
@pytest.mark.parametrize('max_file_chars', [1, 7, 8, 9])
async def test_sqlite_store_searches_nul_and_unicode_content(encoding: str, max_file_chars: int) -> None:
    connection = sqlite3.connect(':memory:', check_same_thread=False)
    try:
        connection.execute(f"PRAGMA encoding = '{encoding}'")
        store = SqliteMemoryStore(connection=connection)
        content = 'é😀\x00match'
        await store.write('main/notes.md', content, expected_version=None)
        await store.write('main/empty.md', '', expected_version=None)

        result = await store.search(
            'main/', 'match', limit=10, max_files=10, max_chars=100, max_file_chars=max_file_chars
        )

        assert [match.path for match in result.matches] == (['main/notes.md'] if max_file_chars >= len(content) else [])
        assert result.scanned == 2
        assert result.truncated is (len(content) > max_file_chars)
    finally:
        connection.close()


async def test_sqlite_store_does_not_commit_a_caller_owned_transaction(tmp_path: Path) -> None:
    database = tmp_path / 'caller-owned.sqlite3'
    connection = sqlite3.connect(database, check_same_thread=False)
    try:
        connection.execute('CREATE TABLE unrelated(value TEXT)')
        connection.commit()
        store = SqliteMemoryStore(connection=connection)
        await store.read('missing.md', max_chars=100)
        connection.execute('BEGIN')
        connection.execute("INSERT INTO unrelated VALUES ('caller-work')")

        with pytest.raises(RuntimeError, match='must be idle'):
            await store.read('missing.md', max_chars=100)

        assert connection.in_transaction
        observer = sqlite3.connect(database)
        try:
            assert observer.execute('SELECT value FROM unrelated').fetchall() == []
        finally:
            observer.close()
        connection.rollback()
    finally:
        connection.close()


async def test_sqlite_store_rolls_back_failed_schema_initialization() -> None:
    connection = sqlite3.connect(':memory:', check_same_thread=False)
    try:
        connection.execute("CREATE VIEW memory_files AS SELECT 'main.md' AS path, 'content' AS content")
        connection.commit()
        store = SqliteMemoryStore(connection=connection)
        with pytest.raises(sqlite3.OperationalError):
            await store.read('main.md', max_chars=1_000)
        assert not connection.in_transaction
    finally:
        connection.close()


async def test_sqlite_store_closes_owned_connection_after_failed_schema_initialization(tmp_path: Path) -> None:
    database = tmp_path / 'invalid.sqlite3'
    connection = sqlite3.connect(database)
    try:
        connection.execute("CREATE VIEW memory_files AS SELECT 'main.md' AS path, 'content' AS content")
        connection.commit()
    finally:
        connection.close()

    with pytest.raises(sqlite3.OperationalError):
        await SqliteMemoryStore(database=database).read('main.md', max_chars=100)
    database.unlink()


@pytest.mark.parametrize('iteration', range(10))
async def test_sqlite_store_migrates_legacy_schema_concurrently(tmp_path: Path, iteration: int) -> None:
    database = tmp_path / f'legacy-{iteration}.sqlite3'
    connection = sqlite3.connect(database)
    try:
        connection.execute('CREATE TABLE memory_files (path TEXT PRIMARY KEY, content TEXT NOT NULL)')
        connection.execute("INSERT INTO memory_files(path, content) VALUES ('legacy.md', 'legacy')")
        connection.commit()
    finally:
        connection.close()

    stores = [SqliteMemoryStore(database=database), SqliteMemoryStore(database=database)]
    files: list[str] = []
    start = anyio.Event()

    async def read(store: SqliteMemoryStore) -> None:
        await start.wait()
        file = await store.read('legacy.md', max_chars=1_000)
        assert file is not None
        files.append(file.version)

    async with anyio.create_task_group() as task_group:
        for store in stores:
            task_group.start_soon(read, store)
        start.set()

    assert files == ['1', '1']
    connection = sqlite3.connect(database)
    try:
        columns = {str(row[1]) for row in connection.execute('PRAGMA table_info(memory_files)').fetchall()}
    finally:
        connection.close()
    assert {'version', 'last_operation_id', 'write_metadata'} <= columns


def _previous_release_sqlite_schema(database: Path) -> None:
    """The tables `SqliteMemoryStore` created before it recorded write metadata, with one file."""
    connection = sqlite3.connect(database)
    try:
        connection.executescript(
            'CREATE TABLE memory_files ('
            'path TEXT PRIMARY KEY, content TEXT NOT NULL, version INTEGER NOT NULL, last_operation_id TEXT);'
            'CREATE TABLE memory_operations ('
            'id TEXT PRIMARY KEY, fingerprint TEXT NOT NULL, version TEXT, existed INTEGER NOT NULL);'
            'CREATE TABLE memory_metadata (id INTEGER PRIMARY KEY CHECK (id = 1), generation INTEGER NOT NULL);'
            "INSERT INTO memory_files VALUES ('main.md', 'written before metadata', 7, 'op-0');"
            'INSERT INTO memory_metadata VALUES (1, 7);'
        )
    finally:
        connection.close()


async def test_sqlite_store_migrates_a_previous_release_database_to_metadata(tmp_path: Path) -> None:
    database = tmp_path / 'previous.sqlite3'
    _previous_release_sqlite_schema(database)

    store = SqliteMemoryStore(database=database)
    file = await store.read('main.md', max_chars=100)
    assert file is not None
    assert (file.content, file.version, file.operation_id, file.metadata) == (
        'written before metadata',
        '7',
        'op-0',
        None,
    )
    written = await store.write_with_metadata(
        'main.md', 'written by the UI', expected_version=file.version, metadata={'updated_by': 'ui'}
    )
    assert written.version == '8'

    # A second store, as after a restart, finds the column and migrates nothing twice.
    reopened = await SqliteMemoryStore(database=database).read('main.md', max_chars=100)
    assert reopened is not None
    assert reopened.metadata == {'updated_by': 'ui'}


async def test_sqlite_store_rolls_back_content_and_metadata_together(tmp_path: Path) -> None:
    database = tmp_path / 'memory.sqlite3'
    store = SqliteMemoryStore(database=database)
    created = await store.write_with_metadata('main.md', 'typed', expected_version=None, metadata={'updated_by': 'ui'})
    connection = sqlite3.connect(database)
    try:
        # Fails the write's last statement, after its content and metadata are in the row.
        connection.execute(
            "CREATE TRIGGER fail_receipt BEFORE INSERT ON memory_operations BEGIN SELECT RAISE(ABORT, 'boom'); END"
        )
        connection.commit()
    finally:
        connection.close()

    with pytest.raises(sqlite3.IntegrityError, match='boom'):
        await store.write_with_metadata(
            'main.md',
            'inferred',
            expected_version=created.version,
            operation=MemoryOperation(id='op', fingerprint='write'),
            metadata={'updated_by': 'agent'},
        )

    file = await store.read('main.md', max_chars=100)
    assert file is not None
    assert (file.content, file.version, file.metadata) == ('typed', created.version, {'updated_by': 'ui'})


@pytest.mark.parametrize('stored', ['not json', '["ui"]', '{"updated_by": 1}', b'{}'])
async def test_sqlite_store_reads_metadata_written_outside_it_as_none(
    tmp_path: Path, caplog: pytest.LogCaptureFixture, stored: str | bytes
) -> None:
    database = tmp_path / 'memory.sqlite3'
    store = SqliteMemoryStore(database=database)
    await store.write_with_metadata('main.md', 'content', expected_version=None, metadata={'updated_by': 'ui'})
    connection = sqlite3.connect(database)
    try:
        connection.execute('UPDATE memory_files SET write_metadata = ?', (stored,))
        connection.commit()
    finally:
        connection.close()

    file = await store.read('main.md', max_chars=100)

    assert file is not None
    assert (file.content, file.metadata) == ('content', None)
    assert 'not a JSON object of strings' in caplog.text


async def test_sqlite_store_serializes_cas_across_instances(tmp_path: Path) -> None:
    database = tmp_path / 'memory.sqlite3'
    first = SqliteMemoryStore(database=database)
    second = SqliteMemoryStore(database=database)
    created = await first.write('main.md', 'initial', expected_version=None)
    outcomes: list[str] = []

    async def update(store: SqliteMemoryStore, content: str) -> None:
        try:
            await store.write('main.md', content, expected_version=created.version)
        except MemoryConflictError:
            outcomes.append('conflict')
        else:
            outcomes.append('written')

    async with anyio.create_task_group() as task_group:
        task_group.start_soon(update, first, 'first')
        task_group.start_soon(update, second, 'second')

    assert sorted(outcomes) == ['conflict', 'written']


@dataclass(frozen=True)
class FakePostgresFile:
    content: str
    version: int
    operation_id: str | None
    metadata: object = None


@dataclass(frozen=True)
class FakePostgresReceipt:
    fingerprint: str
    version: str | None
    existed: bool
    completed: bool


@dataclass
class FakePostgresDatabase:
    files: dict[str, FakePostgresFile] = field(default_factory=dict[str, FakePostgresFile])
    receipts: dict[str, FakePostgresReceipt] = field(default_factory=dict[str, FakePostgresReceipt])
    statements: list[str] = field(default_factory=list[str])
    transactions: int = 0
    generation: int = 0
    versions_initialized: bool = False
    schema_current: bool = False


class FakeTransaction:
    def __init__(self, database: FakePostgresDatabase) -> None:
        self._database = database
        self._files: dict[str, FakePostgresFile] = {}
        self._receipts: dict[str, FakePostgresReceipt] = {}
        self._generation = 0
        self._versions_initialized = False

    async def __aenter__(self) -> object:
        self._files = self._database.files.copy()
        self._receipts = self._database.receipts.copy()
        self._generation = self._database.generation
        self._versions_initialized = self._database.versions_initialized
        self._database.transactions += 1
        return self

    async def __aexit__(
        self,
        exc_type: type[BaseException] | None,
        exc_value: BaseException | None,
        traceback: TracebackType | None,
    ) -> bool:
        if exc_type is not None:
            self._database.files = self._files
            self._database.receipts = self._receipts
            self._database.generation = self._generation
            self._database.versions_initialized = self._versions_initialized
        return False


class FakePostgresConnection:
    def __init__(self, database: FakePostgresDatabase) -> None:
        self._database = database

    def transaction(self) -> AbstractAsyncContextManager[object]:
        return FakeTransaction(self._database)

    async def execute(self, query: str, *args: object) -> object:
        await anyio.sleep(0)
        self._database.statements.append(query)
        if query.startswith('UPDATE agent_memory_operations SET'):
            operation_id, version, existed = str(args[0]), args[1], bool(args[2])
            receipt = self._database.receipts[operation_id]
            self._database.receipts[operation_id] = FakePostgresReceipt(
                fingerprint=receipt.fingerprint,
                version=str(version) if version is not None else None,
                existed=existed,
                completed=True,
            )
        elif query.startswith('UPDATE agent_memory SET version'):
            for path, file in self._database.files.items():
                self._database.generation += 1
                self._database.files[path] = replace(file, version=self._database.generation)
        elif query.startswith('CREATE TABLE IF NOT EXISTS agent_memory_metadata'):
            self._database.schema_current = True
        return 'OK'

    async def fetchval(self, query: str, *args: object) -> object:
        self._database.statements.append(query)
        if query.startswith('SELECT nextval'):
            self._database.generation += 1
            return self._database.generation
        if query.startswith('SELECT pg_advisory_xact_lock'):
            return None
        if query.startswith('SELECT to_regclass'):
            if query == 'SELECT to_regclass($1) IS NULL':
                return not any(
                    statement.startswith('CREATE TABLE IF NOT EXISTS agent_memory (')
                    for statement in self._database.statements
                )
            return self._database.schema_current
        if query.startswith('INSERT INTO agent_memory_metadata'):
            if self._database.versions_initialized:
                return None
            self._database.versions_initialized = True
            return True
        if query.startswith('INSERT INTO agent_memory_operations'):
            operation_id, fingerprint = str(args[0]), str(args[1])
            if operation_id in self._database.receipts:
                return None
            self._database.receipts[operation_id] = FakePostgresReceipt(fingerprint, None, False, False)
            return operation_id
        if query.startswith('SELECT EXISTS'):
            return str(args[0]) in self._database.files
        raise AssertionError(f'unexpected fetchval query: {query}')  # pragma: no cover

    async def fetchrow(self, query: str, *args: object) -> tuple[object, ...] | None:
        self._database.statements.append(query)
        if query.startswith('SELECT fingerprint'):
            receipt = self._database.receipts.get(str(args[0]))
            if receipt is None:
                return None
            return receipt.fingerprint, receipt.version, receipt.existed, receipt.completed
        if query.startswith('SELECT left(content'):
            file = self._database.files.get(str(args[0]))
            if file is None:
                return None
            max_chars = int(str(args[1]))
            return file.content[:max_chars], file.version, file.operation_id, len(file.content), file.metadata
        if query.startswith('INSERT INTO agent_memory '):
            path, content = str(args[0]), str(args[1])
            if path in self._database.files:
                return None
            self._database.generation += 1
            version = self._database.generation
            self._database.files[path] = FakePostgresFile(
                content, version, str(args[2]) if args[2] is not None else None, args[3]
            )
            return (version,)
        if query.startswith('UPDATE agent_memory SET'):
            path, content, expected = str(args[0]), str(args[1]), str(args[3])
            file = self._database.files.get(path)
            if file is None or str(file.version) != expected:
                return None
            self._database.generation += 1
            version = self._database.generation
            self._database.files[path] = FakePostgresFile(
                content, version, str(args[2]) if args[2] is not None else None, args[4]
            )
            return (version,)
        if query.startswith('DELETE FROM agent_memory '):
            path, expected = str(args[0]), str(args[1])
            file = self._database.files.get(path)
            if file is None or str(file.version) != expected:
                return None
            del self._database.files[path]
            return (file.version,)
        raise AssertionError(f'unexpected fetchrow query: {query}')  # pragma: no cover

    async def fetch(self, query: str, *args: object) -> list[tuple[object, ...]]:
        self._database.statements.append(query)
        assert 'path COLLATE "C" >= $1 AND path COLLATE "C" < $2' in query
        assert 'ORDER BY path COLLATE "C"' in query
        prefix, end = str(args[0]), str(args[1])
        files = sorted((path, file) for path, file in self._database.files.items() if prefix <= path < end)
        if query.startswith('SELECT path, left(content') or 'strpos' in query:
            assert "strpos(substr(path, length($1) + 1), '/') = 0" in query
            files = [(path, file) for path, file in files if '/' not in path.removeprefix(prefix)]
        if query.startswith('SELECT path, left(content'):
            max_chars = int(str(args[2]))
            limit = int(str(args[3]))
            return [(path, file.content[:max_chars], len(file.content)) for path, file in files[:limit]]
        if query.startswith('SELECT path FROM'):
            limit = int(str(args[2]))
            return [(path,) for path, _ in files[:limit]]
        raise AssertionError(f'unexpected fetch query: {query}')  # pragma: no cover


class FakeAcquire:
    def __init__(self, connection: PostgresConnection) -> None:
        self._connection = connection

    async def __aenter__(self) -> PostgresConnection:
        return self._connection

    async def __aexit__(
        self,
        exc_type: type[BaseException] | None,
        exc_value: BaseException | None,
        traceback: TracebackType | None,
    ) -> bool:
        return False


class FakePostgresPool:
    def __init__(self) -> None:
        self.database = FakePostgresDatabase()
        self.connection = FakePostgresConnection(self.database)

    def acquire(self) -> AbstractAsyncContextManager[PostgresConnection]:
        return FakeAcquire(self.connection)


async def test_postgres_store_contract_schema_and_parameterization() -> None:
    pool = FakePostgresPool()
    assert isinstance(pool, PostgresPool)
    store = PostgresMemoryStore(pool)
    assert isinstance(store, MemoryStore)
    assert isinstance(store, SearchableMemoryStore)

    operation = MemoryOperation(id='run-1:call-1', fingerprint='write:tenant/main.md:alpha')
    created = await store.write('tenant/main.md', 'alpha', expected_version=None, operation=operation)
    assert created.version == '1'
    assert (await store.write('tenant/main.md', 'alpha', expected_version=None, operation=operation)).replayed
    with pytest.raises(MemoryConflictError):
        await store.write('tenant/main.md', 'duplicate create', expected_version=None)
    with pytest.raises(MemoryOperationConflictError):
        await store.get_operation(MemoryOperation(id=operation.id, fingerprint='different'))

    file = await store.read('tenant/main.md', max_chars=1_000)
    assert file is not None
    updated = await store.write('tenant/main.md', 'alpha alpha', expected_version=file.version)
    assert updated.version == '2'
    with pytest.raises(MemoryConflictError):
        await store.write('tenant/main.md', 'stale', expected_version=file.version)
    await store.write('other/private.md', 'alpha alpha alpha', expected_version=None)
    await store.write('tenant/nested/deep.md', 'alpha', expected_version=None)
    result = await store.search('tenant/', 'alpha', limit=10, max_files=10, max_chars=100, max_file_chars=1_000)
    assert [match.path for match in result.matches] == ['tenant/main.md']
    assert await store.list_paths('tenant/', limit=100) == ['tenant/main.md', 'tenant/nested/deep.md']
    assert await store.list_child_paths('tenant/', limit=100) == ['tenant/main.md']
    assert await store.list_paths(limit=100) == ['other/private.md', 'tenant/main.md', 'tenant/nested/deep.md']

    assert pool.database.transactions == 8
    assert len([query for query in pool.database.statements if query.startswith('CREATE TABLE')]) == 3
    assert [query for query in pool.database.statements if query.startswith('ALTER TABLE')] == [
        'ALTER TABLE agent_memory ADD COLUMN IF NOT EXISTS version BIGINT NOT NULL DEFAULT 1',
        'ALTER TABLE agent_memory ADD COLUMN IF NOT EXISTS last_operation_id TEXT',
        'ALTER TABLE agent_memory ADD COLUMN IF NOT EXISTS write_metadata JSONB',
    ]
    for query in pool.database.statements:
        if query.startswith(('SELECT', 'INSERT', 'UPDATE', 'DELETE')):
            assert '$' in query or query.startswith(
                ('INSERT INTO agent_memory_metadata', 'UPDATE agent_memory SET version')
            )

    # Only the store that creates the table indexes it, since the build would block writes to an existing table.
    assert await PostgresMemoryStore(pool).list_paths(limit=1) == ['other/private.md']
    assert [query for query in pool.database.statements if query.startswith('CREATE INDEX')] == [
        'CREATE INDEX IF NOT EXISTS agent_memory_path_idx ON agent_memory (path COLLATE "C")'
    ]


async def test_postgres_store_write_metadata_contract() -> None:
    pool = FakePostgresPool()
    await _assert_write_metadata_contract(PostgresMemoryStore(pool))
    # Bound as JSON text, not interpolated into the statement.
    assert all('updated_by' not in statement for statement in pool.database.statements)


async def test_postgres_store_reads_rows_written_before_metadata_as_none() -> None:
    pool = FakePostgresPool()
    pool.database.files['legacy.md'] = FakePostgresFile('legacy', 1, None)

    file = await PostgresMemoryStore(pool).read('legacy.md', max_chars=1_000)

    assert file is not None
    assert (file.content, file.metadata) == ('legacy', None)


async def test_postgres_store_concurrent_schema_initialization() -> None:
    pool = FakePostgresPool()
    store = PostgresMemoryStore(pool)
    start = anyio.Event()

    async def read() -> None:
        await start.wait()
        assert await store.read('missing.md', max_chars=1_000) is None

    async with anyio.create_task_group() as task_group:
        task_group.start_soon(read)
        task_group.start_soon(read)
        start.set()

    assert len([query for query in pool.database.statements if query.startswith('CREATE TABLE')]) == 3


async def test_postgres_store_on_a_current_schema_issues_no_ddl() -> None:
    """A role without `CREATE` on the schema or ownership of the tables can use tables that exist."""
    pool = FakePostgresPool()
    await PostgresMemoryStore(pool).read('missing.md', max_chars=1_000)
    pool.database.statements.clear()

    await PostgresMemoryStore(pool).write('main.md', 'content', expected_version=None)

    assert not any(
        query.startswith(('CREATE', 'ALTER', 'SELECT pg_advisory', 'INSERT INTO agent_memory_metadata'))
        for query in pool.database.statements
    )


async def test_postgres_store_missing_receipt_and_delete_contract() -> None:
    store = PostgresMemoryStore(FakePostgresPool())
    operation = MemoryOperation(id='delete-missing', fingerprint='delete:missing.md')

    assert await store.get_operation(operation) is None
    assert await store.read('missing.md', max_chars=1_000) is None
    missing = await store.delete('missing.md', expected_version=None, operation=operation)
    assert not missing.existed
    assert not missing.replayed
    assert (await store.delete('missing.md', expected_version=None, operation=operation)).replayed

    created = await store.write('main.md', 'content', expected_version=None)
    with pytest.raises(MemoryConflictError):
        await store.delete('main.md', expected_version=None)
    with pytest.raises(MemoryConflictError):
        await store.delete('main.md', expected_version='stale')
    deleted = await store.delete('main.md', expected_version=created.version)
    assert deleted.existed
    assert not deleted.replayed
    assert await store.read('main.md', max_chars=1_000) is None


async def test_postgres_store_rejects_non_positive_bounds() -> None:
    store = PostgresMemoryStore(FakePostgresPool())
    with pytest.raises(ValueError, match='max_chars'):
        await store.read('main.md', max_chars=0)
    with pytest.raises(ValueError, match='limit'):
        await store.list_paths(limit=0)
    result = await store.search('', 'query', limit=1, max_files=1, max_chars=1, max_file_chars=0)
    assert result.matches == []


async def test_postgres_store_version_does_not_repeat_after_delete_and_recreate() -> None:
    store = PostgresMemoryStore(FakePostgresPool())
    first = await store.write('main.md', 'same', expected_version=None)
    await store.delete('main.md', expected_version=first.version)
    recreated = await store.write('main.md', 'same', expected_version=None)

    assert recreated.version != first.version
    with pytest.raises(MemoryConflictError):
        await store.write('main.md', 'stale', expected_version=first.version)


async def test_postgres_store_does_not_index_a_table_from_an_earlier_release() -> None:
    pool = FakePostgresPool()
    # The table exists but predates the `write_metadata` column, so the schema is not current.
    pool.database.statements.append('CREATE TABLE IF NOT EXISTS agent_memory (path TEXT PRIMARY KEY)')

    await PostgresMemoryStore(pool).write('main.md', 'content', expected_version=None)

    assert not [query for query in pool.database.statements if query.startswith('CREATE INDEX')]
    assert 'ALTER TABLE agent_memory ADD COLUMN IF NOT EXISTS write_metadata JSONB' in pool.database.statements


async def test_postgres_concurrent_store_initialization_cannot_regress_versions() -> None:
    pool = FakePostgresPool()
    stores = [PostgresMemoryStore(pool), PostgresMemoryStore(pool)]
    start = anyio.Event()
    versions: list[str] = []

    async def write(store: PostgresMemoryStore, path: str) -> None:
        await start.wait()
        mutation = await store.write(path, 'content', expected_version=None)
        assert mutation.version is not None
        versions.append(mutation.version)

    async with anyio.create_task_group() as task_group:
        task_group.start_soon(write, stores[0], 'first.md')
        task_group.start_soon(write, stores[1], 'second.md')
        start.set()

    assert len(set(versions)) == 2
    assert not any('setval' in statement for statement in pool.database.statements)
    ddl = [statement for statement in pool.database.statements if not statement.startswith('SELECT to_regclass')]
    assert ddl[0].startswith('SELECT pg_advisory_xact_lock')


@pytest.mark.parametrize(
    'table',
    ('agent-memory', 'agent_memory; DROP TABLE users', '1memory', 'a' * 53),
)
def test_postgres_store_rejects_unsafe_table_names(table: str) -> None:
    with pytest.raises(ValueError, match='invalid table name'):
        PostgresMemoryStore(FakePostgresPool(), table=table)


class _NonConnectionPool:
    def acquire(self) -> AbstractAsyncContextManager[object]:
        return nullcontext(object())


async def test_postgres_store_rejects_an_acquired_non_connection() -> None:
    store = PostgresMemoryStore(_NonConnectionPool())
    with pytest.raises(TypeError, match='pool acquired object, which is not a PostgresConnection'):
        await store.read('notes.md', max_chars=10)


class _TruncatingBackend(LocalWorkspaceBackend):
    """A local workspace whose writes to staged files stop halfway and fail, like a full disk."""

    async def write_bytes(self, path: str, data: bytes) -> None:
        if os.path.basename(path).startswith('.memory-tmp-'):
            await super().write_bytes(path, data[: len(data) // 2])
            raise OSError('simulated full disk')
        await super().write_bytes(path, data)  # pragma: no cover -- the store writes only staged files here


class _FailingRenameBackend(LocalWorkspaceBackend):
    """A local workspace whose `mv` fails, either with an exit status or by raising `error`."""

    error: Exception | None = None

    async def run(
        self,
        command: WorkspaceCommand,
        *,
        shell: bool = False,
        env: Mapping[str, str] | None = None,
        timeout: float | None = None,
    ) -> CommandResult:
        if self.error is not None:
            raise self.error
        return CommandResult(exit_code=1, stdout='', stderr='mv: rename refused')


def _version(content: str) -> str:
    return hashlib.sha256(content.encode()).hexdigest()


def _staged_files(directory: Path) -> list[Path]:
    return [path for path in directory.rglob('*') if path.name.startswith('.memory-tmp-')]


async def test_file_store_failed_write_keeps_the_old_content(tmp_path: Path) -> None:
    store = FileMemoryStore('.', workspace=_TruncatingBackend(tmp_path))
    (tmp_path / 'notes').mkdir()
    (tmp_path / 'notes/main.md').write_text('old content')
    with pytest.raises(OSError, match='simulated full disk'):
        await store.write('notes/main.md', 'new content', expected_version=_version('old content'))
    assert (tmp_path / 'notes/main.md').read_text() == 'old content'
    assert _staged_files(tmp_path) == []


async def test_file_store_failed_journal_write_keeps_the_old_journal(tmp_path: Path) -> None:
    await FileMemoryStore('.', workspace=LocalWorkspaceBackend(tmp_path)).write(
        'main.md', 'old', expected_version=None, operation=MemoryOperation('write-1', 'w')
    )
    journal = (tmp_path / '.memory-operations.json').read_text()
    store = FileMemoryStore('.', workspace=_TruncatingBackend(tmp_path))
    with pytest.raises(OSError, match='simulated full disk'):
        await store.write('main.md', 'new', expected_version=_version('old'), operation=MemoryOperation('write-2', 'w'))
    assert (tmp_path / '.memory-operations.json').read_text() == journal
    assert json.loads(journal)[0]['id'] == 'write-1'
    assert _staged_files(tmp_path) == []


@pytest.mark.parametrize('error', [None, WorkspaceTimeoutError('mv timed out')])
async def test_file_store_failed_rename_names_the_target(tmp_path: Path, error: Exception | None) -> None:
    backend = _FailingRenameBackend(tmp_path)
    backend.error = error
    (tmp_path / 'main.md').write_text('old')
    with pytest.raises(WorkspaceError, match=r"Could not replace memory file '.*/main\.md'"):
        await FileMemoryStore('.', workspace=backend).write('main.md', 'new', expected_version=_version('old'))
    assert (tmp_path / 'main.md').read_text() == 'old'
    assert _staged_files(tmp_path) == []


async def test_file_store_rename_in_a_gone_workspace_reports_it_gone(tmp_path: Path) -> None:
    # A workspace that is gone is reported as such, not as a memory file that could not be replaced.
    backend = _FailingRenameBackend(tmp_path)
    backend.error = WorkspaceUnavailableError('sandbox was destroyed')
    (tmp_path / 'main.md').write_text('old')
    with pytest.raises(WorkspaceUnavailableError, match=r'^sandbox was destroyed$'):
        await FileMemoryStore('.', workspace=backend).write('main.md', 'new', expected_version=_version('old'))
    assert (tmp_path / 'main.md').read_text() == 'old'
    assert _staged_files(tmp_path) == []


async def test_file_store_writes_in_place_without_commands(tmp_path: Path) -> None:
    store = FileMemoryStore('.', workspace=_FilesystemOnly(tmp_path))
    created = await store.write('main.md', 'old', expected_version=None, operation=MemoryOperation('write-1', 'w'))
    await store.write('main.md', 'new', expected_version=created.version)
    assert (tmp_path / 'main.md').read_text() == 'new'
    assert (tmp_path / '.memory-operations.json').is_file()
    assert _staged_files(tmp_path) == []


async def test_file_store_success_leaves_no_staged_files(tmp_path: Path) -> None:
    store = FileMemoryStore('.', workspace=LocalWorkspaceBackend(tmp_path))
    await store.write('notes/main.md', 'one', expected_version=None, operation=MemoryOperation('write-1', 'w'))
    assert (tmp_path / 'notes/main.md').read_text() == 'one'
    assert _staged_files(tmp_path) == []
    assert await store.list_paths(limit=10) == ['notes/main.md']


class _FilesystemOnly:
    """Storage without commands: the store cannot rename, so it writes in place."""

    def __init__(self, working_dir: Path) -> None:
        self._local = LocalWorkspaceBackend(working_dir)

    @property
    def ref(self) -> WorkspaceRef | None:
        return None  # pragma: no cover -- part of the protocol, unused here

    async def working_dir(self) -> str:
        return await self._local.working_dir()

    async def read_bytes(self, path: str) -> bytes:
        return await self._local.read_bytes(path)

    async def write_bytes(self, path: str, data: bytes) -> None:
        await self._local.write_bytes(path, data)

    async def stat(self, path: str) -> FileEntry:
        return await self._local.stat(path)  # pragma: no cover -- part of the protocol, unused here

    async def list_dir(self, path: str) -> Sequence[FileEntry]:
        return await self._local.list_dir(path)  # pragma: no cover -- no listing here

    async def make_dir(self, path: str) -> None:
        await self._local.make_dir(path)  # pragma: no cover -- part of the protocol, unused here

    async def remove(self, path: str) -> None:
        await self._local.remove(path)  # pragma: no cover -- nothing is removed here

    async def exists(self, path: str) -> bool:
        return await self._local.exists(path)  # pragma: no cover -- part of the protocol, unused here
