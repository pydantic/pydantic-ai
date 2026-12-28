"""`WriteDiffs`: announced writes are committed and saved beside the history.

Not VCR tests: `FunctionModel` drives the runs and the assertions pin recorder and side-table state, with no
provider request to record.
"""

import json
import sqlite3
from collections.abc import AsyncIterator
from contextlib import closing
from pathlib import Path

import anyio

from pydantic_ai import Agent, RunContext
from pydantic_ai.capabilities.abstract import AbstractCapability
from pydantic_ai.messages import AgentStreamEvent, ModelMessage, ModelRequest, ToolReturnPart
from pydantic_ai.models.function import AgentInfo, DeltaToolCall, DeltaToolCalls, FunctionModel
from pydantic_ai.workspaces import LocalWorkspaceBackend
from pydantic_ai_harness.file_system import FileChangeRequestedEvent, FileSystem
from pydantic_ai_pax.runtime.write_diffs import SqliteWriteDiffs, WriteDiffs


class Recorder(AbstractCapability[None]):
    def __init__(self, write_diffs: WriteDiffs) -> None:
        self.write_diffs = write_diffs

    async def on_event(self, ctx: RunContext[None], *, event: AgentStreamEvent) -> None:
        self.write_diffs.record(event)


async def test_only_successful_writes_are_committed(tmp_path: Path) -> None:
    """A committed write keeps its diff; a cancelled write, a write invalidated by a concurrent change, a write rejected before announcement, and edits do not."""
    (tmp_path / 'committed.py').write_text('a\n', encoding='utf-8')
    (tmp_path / 'cancelled.py').write_text('a\n', encoding='utf-8')
    (tmp_path / 'raced.py').write_text('a\n', encoding='utf-8')
    (tmp_path / 'dir').mkdir()
    seen: list[tuple[str, bool]] = []

    class CancelA(AbstractCapability[None]):
        async def on_event(self, ctx: RunContext[None], *, event: AgentStreamEvent) -> None:
            if isinstance(event, FileChangeRequestedEvent) and event.path == 'cancelled.py':
                seen.append(('cancel', event.cancelled))
                event.cancel()
                seen.append(('after-cancel', event.cancelled))
            if isinstance(event, FileChangeRequestedEvent) and event.path == 'raced.py':
                # Rewrite the file while the write is announced, so the guard re-hash rejects it.
                await anyio.Path(tmp_path / 'raced.py').write_text('c\n')

    async def turns(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[str | DeltaToolCalls]:
        if any(isinstance(part, ToolReturnPart) for message in messages for part in message.parts):
            yield 'Done.'
        else:
            yield {
                0: DeltaToolCall(
                    name='write_file',
                    json_args=json.dumps({'path': 'committed.py', 'content': 'b\n'}),
                    tool_call_id='wok',
                ),
                1: DeltaToolCall(
                    name='write_file',
                    json_args=json.dumps({'path': 'cancelled.py', 'content': 'b\n'}),
                    tool_call_id='wcancel',
                ),
                2: DeltaToolCall(
                    name='write_file', json_args=json.dumps({'path': 'dir', 'content': 'b\n'}), tool_call_id='wfail'
                ),
                3: DeltaToolCall(
                    name='write_file',
                    json_args=json.dumps({'path': 'raced.py', 'content': 'b\n'}),
                    tool_call_id='wraced',
                ),
                4: DeltaToolCall(
                    name='edit_file',
                    json_args=json.dumps({'path': 'committed.py', 'old_text': 'b\n', 'new_text': 'c\n'}),
                    tool_call_id='e1',
                ),
            }

    write_diffs = WriteDiffs()
    agent = Agent(
        FunctionModel(stream_function=turns),
        deps_type=type(None),
        capabilities=[FileSystem(root_dir=tmp_path), Recorder(write_diffs), CancelA()],
    )
    result = await agent.run('go', workspace=LocalWorkspaceBackend(tmp_path))
    write_diffs.commit(result.all_messages())
    assert [outcome for _, outcome in seen] == [False, True]
    assert list(write_diffs.committed_entries()) == ['wok']


async def test_unbound_write_diffs_commit_accepted_and_drop_cancelled(tmp_path: Path) -> None:
    """An unbound recorder commits the accepted write and drops the cancelled one."""
    (tmp_path / 'kept.py').write_text('b\n', encoding='utf-8')
    (tmp_path / 'refused.py').write_text('b\n', encoding='utf-8')

    async def probe(msgs: list[ModelMessage], info: AgentInfo) -> AsyncIterator[str | DeltaToolCalls]:
        if any(isinstance(part, ToolReturnPart) for message in msgs for part in message.parts):
            yield 'done'
        else:
            yield DeltaToolCalls(
                {
                    0: DeltaToolCall(
                        name='write_file',
                        json_args=json.dumps({'path': 'kept.py', 'content': 'z\n'}),
                        tool_call_id='w1',
                    ),
                    1: DeltaToolCall(
                        name='write_file',
                        json_args=json.dumps({'path': 'refused.py', 'content': 'z\n'}),
                        tool_call_id='w2',
                    ),
                }
            )

    bare = WriteDiffs()
    agent = Agent(
        FunctionModel(stream_function=probe),
        deps_type=type(None),
        capabilities=[FileSystem(root_dir=tmp_path), Recorder(bare)],
    )

    @agent.on_event(FileChangeRequestedEvent)
    async def refuse_second(ctx: RunContext[None], event: FileChangeRequestedEvent) -> None:
        if event.path == 'refused.py':
            event.cancel('not approved')

    result = await agent.run('go', workspace=LocalWorkspaceBackend(tmp_path))
    assert (tmp_path / 'kept.py').read_text(encoding='utf-8') == 'z\n'
    assert (tmp_path / 'refused.py').read_text(encoding='utf-8') == 'b\n'
    bare.commit(result.all_messages())
    entries = bare.committed_entries()
    assert entries == {'w1': ('kept.py', '--- a/kept.py\n+++ b/kept.py\n@@ -1 +1 @@\n-b\n+z', False)}
    bare.sync_store()
    assert bare.committed_entries() == entries


async def test_commit_drops_pending_write_absent_from_messages(tmp_path: Path) -> None:
    """A pending write with no return part in `messages` is dropped, not committed."""
    (tmp_path / 'gone.py').write_text('b\n', encoding='utf-8')

    async def probe(msgs: list[ModelMessage], info: AgentInfo) -> AsyncIterator[str | DeltaToolCalls]:
        yield (
            'done'
            if any(isinstance(part, ToolReturnPart) for message in msgs for part in message.parts)
            else DeltaToolCalls(
                {
                    0: DeltaToolCall(
                        name='write_file',
                        json_args=json.dumps({'path': 'gone.py', 'content': 'z\n'}),
                        tool_call_id='w1',
                    )
                }
            )
        )

    bare = WriteDiffs()
    agent = Agent(
        FunctionModel(stream_function=probe),
        deps_type=type(None),
        capabilities=[FileSystem(root_dir=tmp_path), Recorder(bare)],
    )
    await agent.run('go', workspace=LocalWorkspaceBackend(tmp_path))
    bare.commit([])
    assert bare.committed_entries() == {}


def test_store_round_trip_writes_only_changes(tmp_path: Path) -> None:
    """A bound recorder writes changed entries, `retain` prunes calls gone from the history, and `load` reads them back."""
    store = SqliteWriteDiffs(database=tmp_path / 'sessions.db', conversation_id='c')
    recorder = WriteDiffs()
    recorder.bind_store(store, load=True)
    assert recorder.committed_entries() == {}
    recorder.seed_committed({'w1': ('a.py', '-a', False), 'w2': ('b.py', '-b', True)})
    recorder.sync_store()
    assert store.load() == {'w1': ('a.py', '-a', False), 'w2': ('b.py', '-b', True)}
    kept = [ModelRequest(parts=[ToolReturnPart(tool_name='write_file', content='ok', tool_call_id='w1')])]
    recorder.retain(kept)
    recorder.retain(kept)
    recorder.sync_store()
    assert store.load() == {'w1': ('a.py', '-a', False)}
    store.replace({'w3': ('c.py', '-c', False)})
    recorder.sync_store()
    assert store.load() == {'w3': ('c.py', '-c', False)}
    store.delete()
    assert store.load() == {}


def test_a_store_bound_without_load_keeps_its_earlier_rows(tmp_path: Path) -> None:
    """A recorder rebound to a saved conversation without loading it, as after `/reload`, adds its writes to the saved rows."""
    store = SqliteWriteDiffs(database=tmp_path / 'sessions.db', conversation_id='c')
    store.replace({'w1': ('a.py', '-a', False)})
    recorder = WriteDiffs()
    recorder.bind_store(store)
    recorder.sync_store()
    assert store.load() == {'w1': ('a.py', '-a', False)}
    recorder.seed_committed({'w2': ('b.py', '-b', False)})
    recorder.sync_store()
    assert store.load() == {'w1': ('a.py', '-a', False), 'w2': ('b.py', '-b', False)}
    assert recorder.committed_entries() == store.load()
    rebound = WriteDiffs()
    rebound.bind_store(store)
    rebound.seed_committed({'w1': ('a.py', '-a', False)})
    rebound.retain([])
    rebound.sync_store()
    assert store.load() == {'w2': ('b.py', '-b', False)}


def test_sync_writes_only_new_and_dropped_rows(tmp_path: Path) -> None:
    """After the first sync, a commit inserts only its new row and `retain` deletes only the dropped ones."""
    database = tmp_path / 'sessions.db'
    store = SqliteWriteDiffs(database=database, conversation_id='c')
    recorder = WriteDiffs()
    recorder.bind_store(store, load=True)
    with closing(sqlite3.connect(database)) as conn:
        conn.executescript(
            'CREATE TABLE log (op TEXT, call_id TEXT);'
            "CREATE TRIGGER ins AFTER INSERT ON write_diffs BEGIN INSERT INTO log VALUES ('insert', NEW.tool_call_id); END;"
            "CREATE TRIGGER del AFTER DELETE ON write_diffs BEGIN INSERT INTO log VALUES ('delete', OLD.tool_call_id); END;"
        )

    def ops() -> list[tuple[str, str]]:
        with closing(sqlite3.connect(database)) as conn, conn:
            rows = conn.execute('SELECT op, call_id FROM log').fetchall()
            conn.execute('DELETE FROM log')
        return rows

    def returns(*call_ids: str) -> list[ModelMessage]:
        parts = [ToolReturnPart(tool_name='write_file', content='ok', tool_call_id=call_id) for call_id in call_ids]
        return [ModelRequest(parts=parts)]

    recorder.seed_committed({'w1': ('w1.py', '-w1', False), 'w2': ('w2.py', '-w2', False)})
    recorder.sync_store()
    assert sorted(ops()) == [('insert', 'w1'), ('insert', 'w2')]

    recorder.record(
        FileChangeRequestedEvent(
            path='w3.py', root_dir='.', operation='write', diff='-w3', truncated=False, tool_call_id='w3'
        )
    )
    recorder.commit(returns('w1', 'w2', 'w3'))
    recorder.sync_store()
    assert ops() == [('insert', 'w3')]

    recorder.retain(returns('w1', 'w3'))
    recorder.sync_store()
    assert ops() == [('delete', 'w2')]
    assert store.load() == {'w1': ('w1.py', '-w1', False), 'w3': ('w3.py', '-w3', False)}
