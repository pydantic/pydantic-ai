"""`WriteDiffs`: announced writes are committed, stamped at save, and restored on reload."""

import json
from collections.abc import AsyncIterator
from pathlib import Path

import anyio

from pydantic_ai import Agent, RunContext
from pydantic_ai.capabilities import ValidatedToolArgs
from pydantic_ai.capabilities.abstract import AbstractCapability
from pydantic_ai.messages import AgentStreamEvent, ModelMessage, ToolCallPart, ToolReturnPart
from pydantic_ai.models.function import AgentInfo, DeltaToolCall, DeltaToolCalls, FunctionModel
from pydantic_ai.tools import ToolDefinition, ToolReturn
from pydantic_ai.workspaces import LocalWorkspaceBackend
from pydantic_ai_harness.file_system import FileChangeRequestedEvent, FileSystem
from pydantic_ai_pax.runtime.write_diffs import WRITE_DIFF, WriteDiffs, apply_saved_write_diffs, stamped_history


async def test_only_committed_writes_are_stamped(tmp_path: Path) -> None:
    """A committed write stamps its diff, while a cancelled write, a write invalidated by a concurrent change, a write rejected before announcement, and edits stay unstamped."""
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
        capabilities=[FileSystem(root_dir=tmp_path), write_diffs, CancelA()],
    )
    result = await agent.run('go', workspace=LocalWorkspaceBackend(tmp_path))
    write_diffs.commit(list(result.all_messages()))
    write_diffs.stamp(list(result.all_messages()))
    returns = {
        part.tool_call_id: part
        for message in result.all_messages()
        for part in message.parts
        if isinstance(part, ToolReturnPart)
    }
    assert [outcome for _, outcome in seen] == [False, True]
    assert returns['wok'].metadata is not None and WRITE_DIFF in returns['wok'].metadata
    assert returns['wcancel'].metadata is None
    assert returns['wfail'].metadata is None
    assert returns['wraced'].outcome != 'success'
    assert returns['wraced'].metadata is None
    assert returns['e1'].metadata is None


async def test_write_diffs_preserves_existing_tool_return_metadata(tmp_path: Path) -> None:
    """Pre-existing return metadata survives the save-time stamp; a successful write shows its persisted diff only after the stamp, and opaque metadata is left untouched."""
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
        capabilities=[FileSystem(root_dir=tmp_path), WrapReturn(), write_diffs],
    )
    result = await agent.run('go', workspace=LocalWorkspaceBackend(tmp_path))
    returns = {
        part.tool_call_id: part
        for message in result.all_messages()
        for part in message.parts
        if isinstance(part, ToolReturnPart)
    }
    assert returns['none'].metadata is None
    assert returns['dict'].metadata == {'other': 1}
    assert returns['opaque'].metadata == 'keep'
    write_diffs.commit(list(result.all_messages()))
    write_diffs.stamp(list(result.all_messages()))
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
    write_diffs.unstamp(list(result.all_messages()))
    assert returns['dict'].metadata == {'other': 1}
    assert returns['none'].metadata is None
    assert returns['opaque'].metadata == 'keep'


async def test_unbound_write_diffs_commit_accepted_and_drop_cancelled(tmp_path: Path) -> None:
    """An unbound recorder commits the accepted write, drops the cancelled one, and stamps only the live copy."""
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
        capabilities=[FileSystem(root_dir=tmp_path), bare],
    )

    @agent.on_event(FileChangeRequestedEvent)
    async def refuse_second(ctx: RunContext[None], event: FileChangeRequestedEvent) -> None:
        if event.path == 'refused.py':
            event.cancel('not approved')

    result = await agent.run('go', workspace=LocalWorkspaceBackend(tmp_path))
    assert (tmp_path / 'kept.py').read_text(encoding='utf-8') == 'z\n'
    assert (tmp_path / 'refused.py').read_text(encoding='utf-8') == 'b\n'
    messages = list(result.all_messages())
    bare.commit(messages)
    entries = bare.committed_entries()
    assert entries == {'w1': ('kept.py', '--- a/kept.py\n+++ b/kept.py\n@@ -1 +1 @@\n-b\n+z', False)}
    bare.sync_store()  # unbound: no-op
    assert bare.load_store() == entries
    stamped = stamped_history(messages, entries)
    parts = {
        part.tool_call_id: part for message in stamped for part in message.parts if isinstance(part, ToolReturnPart)
    }
    kept_metadata = parts['w1'].metadata
    assert isinstance(kept_metadata, dict) and WRITE_DIFF in kept_metadata
    refused_metadata = parts['w2'].metadata
    assert refused_metadata is None or WRITE_DIFF not in refused_metadata
    bare.unstamp(stamped)
    kept_after = parts['w1'].metadata
    assert kept_after is None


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
        FunctionModel(stream_function=probe), deps_type=type(None), capabilities=[FileSystem(root_dir=tmp_path), bare]
    )
    await agent.run('go', workspace=LocalWorkspaceBackend(tmp_path))
    bare.commit([])
    assert bare.committed_entries() == {}


async def test_empty_side_store_entries_leave_history_unstamped() -> None:
    """An empty side-store entry set stamps nothing, and an unbound recorder loads its empty cache."""
    apply_saved_write_diffs([], {})
    assert stamped_history([], {}) == []
    assert WriteDiffs().load_store() == {}
