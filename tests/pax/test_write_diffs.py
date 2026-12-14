"""`WriteDiffs`: announced writes are committed, saved beside the history, and stamped for display.

Not VCR tests: `FunctionModel` drives the runs and the assertions pin recorder and side-table state, with no
provider request to record.
"""

import json
from collections.abc import AsyncIterator
from pathlib import Path

import anyio

from pydantic_ai import Agent, RunContext
from pydantic_ai.capabilities import ValidatedToolArgs
from pydantic_ai.capabilities.abstract import AbstractCapability
from pydantic_ai.messages import AgentStreamEvent, ModelMessage, ModelRequest, ToolCallPart, ToolReturnPart
from pydantic_ai.models.function import AgentInfo, DeltaToolCall, DeltaToolCalls, FunctionModel
from pydantic_ai.tools import ToolDefinition, ToolReturn
from pydantic_ai.workspaces import LocalWorkspaceBackend
from pydantic_ai_harness.file_system import FileChangeRequestedEvent, FileSystem
from pydantic_ai_pax.runtime.write_diffs import WRITE_DIFF, SqliteWriteDiffs, WriteDiffs, stamped_history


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


async def test_write_diffs_preserves_existing_tool_return_metadata(tmp_path: Path) -> None:
    """The display copy adds the diff beside existing return metadata, leaves opaque metadata alone, and the history stays clean."""
    call_metadata: dict[str, object] = {'none': None, 'dict': {'other': 1}, 'opaque': 'keep'}
    for kind in call_metadata:
        (tmp_path / f'{kind}.py').write_text('a\n', encoding='utf-8')

    class WrapReturn(AbstractCapability[None]):
        async def after_tool_execute(
            self,
            ctx: RunContext[None],
            *,
            call: ToolCallPart,
            tool_def: ToolDefinition,
            args: ValidatedToolArgs,
            result: object,
        ) -> object:
            return ToolReturn(result, metadata=call_metadata[call.tool_call_id])

    async def turns(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[str | DeltaToolCalls]:
        if any(isinstance(part, ToolReturnPart) for message in messages for part in message.parts):
            yield 'Done.'
        else:
            yield {
                index: DeltaToolCall(
                    name='write_file',
                    json_args=json.dumps({'path': f'{kind}.py', 'content': 'b\n'}),
                    tool_call_id=kind,
                )
                for index, kind in enumerate(call_metadata)
            }

    write_diffs = WriteDiffs()
    agent = Agent(
        FunctionModel(stream_function=turns),
        deps_type=type(None),
        capabilities=[FileSystem(root_dir=tmp_path), WrapReturn(), Recorder(write_diffs)],
    )
    result = await agent.run('go', workspace=LocalWorkspaceBackend(tmp_path))
    write_diffs.commit(result.all_messages())
    stamped = stamped_history(result.all_messages(), write_diffs.committed_entries())
    returns = {
        part.tool_call_id: part for message in stamped for part in message.parts if isinstance(part, ToolReturnPart)
    }
    assert returns['none'].metadata == {
        WRITE_DIFF: {'path': 'none.py', 'diff': '--- a/none.py\n+++ b/none.py\n@@ -1 +1 @@\n-a\n+b', 'truncated': False}
    }
    assert returns['dict'].metadata == {
        'other': 1,
        WRITE_DIFF: {
            'path': 'dict.py',
            'diff': '--- a/dict.py\n+++ b/dict.py\n@@ -1 +1 @@\n-a\n+b',
            'truncated': False,
        },
    }
    assert returns['opaque'].metadata == 'keep'
    original = {
        part.tool_call_id: part.metadata
        for message in result.all_messages()
        for part in message.parts
        if isinstance(part, ToolReturnPart)
    }
    assert original == {'none': None, 'dict': {'other': 1}, 'opaque': 'keep'}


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


def test_stamped_history_of_nothing_is_empty() -> None:
    assert stamped_history([], {}) == []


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
