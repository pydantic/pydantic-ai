"""Tests for `enqueue_id` deduplication and the `Inbox` capability."""

from __future__ import annotations

import asyncio
import pickle
import threading
from collections.abc import AsyncIterator, Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import pytest

from pydantic_ai import (
    Agent,
    AgentRun,
    ModelMessage,
    ModelRequest,
    ModelResponse,
    RunContext,
    TextPart,
    ToolCallPart,
    UserPromptPart,
)
from pydantic_ai._enqueue import PendingMessage, PendingMessageQueue
from pydantic_ai._inbox import InboxTransport
from pydantic_ai.capabilities import (
    AbstractCapability,
    Inbox,
    InboxMessage,
    ProcessHistory,
    on_event,
)
from pydantic_ai.exceptions import UserError
from pydantic_ai.messages import EnqueuedMessagesEvent, SystemPromptPart
from pydantic_ai.models.function import AgentInfo, DeltaToolCall, FunctionModel
from pydantic_ai.output import PendingModelResponse
from pydantic_ai.tools import DeferredToolRequests
from tests._timeouts import READINESS_WAIT_TIMEOUT
from tests.durable_exec.test_durable_unit_side_effects import JournalDurability

if TYPE_CHECKING:
    from blockbuster import BlockBuster


@dataclass
class _ScriptedSource:
    """In-memory `InboxSource` recording reads and returning scripted batches per read index."""

    batches: dict[int, list[InboxMessage]] = field(default_factory=dict[int, list[InboxMessage]])
    calls: list[tuple[str, str, bool]] = field(default_factory=list[tuple[str, str, bool]])
    skip_at_end: bool = False

    async def read(
        self,
        ctx: RunContext[object],
        *,
        address: str,
        read_key: str,
        at_end: bool,
    ) -> Sequence[InboxMessage]:
        self.calls.append((address, read_key, at_end))
        if at_end and self.skip_at_end:
            return []
        return self.batches.get(len(self.calls), [])


async def test_enqueue_id_deduplication_in_run_and_after_delivery():
    delivered_events: list[EnqueuedMessagesEvent] = []
    seen_texts: list[str] = []

    class _Tracker(AbstractCapability[object]):
        def __init__(self) -> None:
            self.calls = 0

        async def before_model_request(self, ctx: RunContext[object], request_context: object):  # type: ignore[override]
            self.calls += 1
            if self.calls == 1:
                first = ctx.enqueue('first-msg', enqueue_id='dup-1')
                second = ctx.enqueue('duplicate-before-delivery', enqueue_id='dup-1')
                assert first == 'dup-1'
                assert second == 'dup-1'
            else:
                # Already delivered in turn 1: idempotently returns the ID, ignored on delivery.
                third = ctx.enqueue('duplicate-after-delivery', enqueue_id='dup-1')
                assert third == 'dup-1'
                fourth = ctx.enqueue('second-msg', enqueue_id='uniq-2')
                assert fourth == 'uniq-2'
            return request_context

        @on_event(EnqueuedMessagesEvent)
        async def _on_enqueued(self, ctx: RunContext[object], event: EnqueuedMessagesEvent) -> None:
            delivered_events.append(event)

    async def stream_fn(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[str | dict[int, DeltaToolCall]]:
        for msg in messages:
            if isinstance(msg, ModelRequest):
                for part in msg.parts:
                    if isinstance(part, UserPromptPart) and isinstance(part.content, str):
                        seen_texts.append(part.content)
        if len(messages) < 3:
            yield {0: DeltaToolCall(name='noop', json_args='{}')}
        else:
            yield 'done'

    agent = Agent(FunctionModel(stream_function=stream_fn), capabilities=[_Tracker()])

    @agent.tool_plain
    def noop() -> str:
        return 'ok'

    result = await agent.run('start')
    assert result.output == 'done'
    assert [e.enqueue_id for e in delivered_events] == ['dup-1', 'uniq-2']
    assert 'duplicate-before-delivery' not in seen_texts
    assert 'duplicate-after-delivery' not in seen_texts
    assert 'first-msg' in seen_texts
    assert 'second-msg' in seen_texts


async def test_agent_run_enqueue_id_dedup_dequeue_and_validation():
    def model_fn(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        return ModelResponse(parts=[TextPart('done')])

    agent = Agent(FunctionModel(model_fn))
    async with agent.iter('start') as run:
        assert run.enqueue('hello', enqueue_id='ext-1') == 'ext-1'
        assert run.enqueue('hello again', enqueue_id='ext-1') == 'ext-1'
        # Dequeue removes the message while keeping its enqueue_id reserved as seen.
        assert run.enqueue('to-remove', enqueue_id='rm-1') == 'rm-1'
        assert run.dequeue('rm-1') is True
        assert run.enqueue('re-sent', enqueue_id='rm-1') == 'rm-1'
        with pytest.raises(UserError, match='non-empty string'):
            run.enqueue('bad', enqueue_id='')
        async for _ in run:
            pass
    assert run.result is not None
    user_texts = [
        part.content
        for msg in run.result.all_messages()
        if isinstance(msg, ModelRequest)
        for part in msg.parts
        if isinstance(part, UserPromptPart) and isinstance(part.content, str)
    ]
    assert user_texts == ['start', 'hello']


def test_pending_message_queue_pickle_preserves_seen_ids():
    """Verify `PendingMessageQueue` pickles `_seen_enqueue_ids` across serialization boundaries.

    Not a VCR test: tests internal queue pickle state directly without model calls, because no
    public VCR fixture snapshots and restores a `PendingMessageQueue` mid-run.
    """
    queue = PendingMessageQueue()
    p1 = PendingMessage.from_content('one', enqueue_id='id-1')
    assert p1 is not None
    queue.append(p1)
    assert len(queue) == 1
    queue.pop_priority('asap')

    restored = pickle.loads(pickle.dumps(queue))
    p1_dup = PendingMessage.from_content('one again', enqueue_id='id-1')
    assert p1_dup is not None
    restored.append(p1_dup)
    assert len(restored) == 0


async def test_parallel_durable_tools_duplicate_enqueue_id_deterministic_order():
    """Two parallel durable tools sharing an `enqueue_id` resolve in deterministic tool-call order, even if tool 2 finishes first."""
    second_done = asyncio.Event()
    delivered: list[str] = []

    def model_fn(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        if len(messages) == 1:
            return ModelResponse(
                parts=[
                    ToolCallPart('first_tool', {}, tool_call_id='call-1'),
                    ToolCallPart('second_tool', {}, tool_call_id='call-2'),
                ]
            )
        for msg in messages:
            if isinstance(msg, ModelRequest):
                for part in msg.parts:
                    if isinstance(part, UserPromptPart) and isinstance(part.content, str):
                        delivered.append(part.content)
        return ModelResponse(parts=[TextPart('ok')])

    journal: dict[tuple[str, int], object] = {}

    def build_agent() -> Agent[None, str]:
        durability = JournalDurability(journal)
        agent = Agent(FunctionModel(model_fn), name='parallel-dedup', capabilities=[durability])

        @agent.tool
        async def first_tool(ctx: RunContext[object]) -> str:
            await second_done.wait()
            ctx.enqueue('from-first', enqueue_id='shared-id')
            ctx.enqueue('dup-in-first-tool', enqueue_id='shared-id')
            return 'r1'

        @agent.tool
        async def second_tool(ctx: RunContext[object]) -> str:
            ctx.enqueue('from-second', enqueue_id='shared-id')
            second_done.set()
            return 'r2'

        return agent

    # Run 1: second_tool finishes BEFORE first_tool, yet first_tool wins deterministically.
    run1 = await build_agent().run('go')
    assert 'from-first' in delivered
    assert 'from-second' not in delivered

    # Replay: reproduces the exact same winner in the reconstructed message history.
    replay = await build_agent().run('go')
    replay_texts = [
        part.content
        for msg in replay.all_messages()
        if isinstance(msg, ModelRequest)
        for part in msg.parts
        if isinstance(part, UserPromptPart) and isinstance(part.content, str)
    ]
    run1_texts = [
        part.content
        for msg in run1.all_messages()
        if isinstance(msg, ModelRequest)
        for part in msg.parts
        if isinstance(part, UserPromptPart) and isinstance(part.content, str)
    ]
    assert replay_texts == run1_texts
    assert 'from-first' in replay_texts
    assert 'from-second' not in replay_texts


async def test_inbox_ordering_redaction_and_dedup():
    """Local `'asap'` comes first, then inbox batch, and history processors see inbox content."""
    source = _ScriptedSource(
        batches={
            2: [
                InboxMessage(id='m-1', content='SECRET-1 first'),
                InboxMessage(id='m-2', content=[UserPromptPart('SECRET-2 second'), SystemPromptPart('note')]),
                InboxMessage(id='m-1', content='duplicate ignored'),
            ]
        }
    )

    class _LocalHook(AbstractCapability[object]):
        async def after_tool_execute(
            self, ctx: RunContext[object], *, call: ToolCallPart, tool_def: object, args: object, result: object
        ):
            ctx.enqueue('local-asap', priority='asap', enqueue_id='local-1')
            ctx.enqueue('local-idle', priority='when_idle', enqueue_id='idle-1')
            return result

    def redact(messages: list[ModelMessage]) -> list[ModelMessage]:
        out: list[ModelMessage] = []
        for msg in messages:
            if isinstance(msg, ModelRequest):
                parts = [
                    UserPromptPart(part.content.replace('SECRET', '[REDACTED]'))
                    if isinstance(part, UserPromptPart) and isinstance(part.content, str)
                    else part
                    for part in msg.parts
                ]
                out.append(ModelRequest(parts=parts))
            else:
                out.append(msg)
        return out

    seen_per_turn: list[list[str]] = []

    def model_fn(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        texts = [
            part.content
            for msg in messages
            if isinstance(msg, ModelRequest)
            for part in msg.parts
            if isinstance(part, UserPromptPart) and isinstance(part.content, str)
        ]
        seen_per_turn.append(texts)
        if len(seen_per_turn) == 1:
            return ModelResponse(parts=[ToolCallPart('work', {})])
        return ModelResponse(parts=[TextPart(f'turn-{len(seen_per_turn)}')])

    agent = Agent(
        FunctionModel(model_fn),
        capabilities=[
            Inbox(source=source),
            _LocalHook(),
            ProcessHistory(redact),
        ],
    )

    @agent.tool_plain
    def work() -> str:
        return 'worked'

    result = await agent.run('start')
    assert result.output == 'turn-3'
    assert seen_per_turn[1] == [
        'start',
        'local-asap',
        '[REDACTED]-1 first',
        '[REDACTED]-2 second',
        '<system>note</system>',
    ]
    assert seen_per_turn[2][-1] == 'local-idle'
    assert all('duplicate ignored' not in t for turn in seen_per_turn for t in turn)


async def test_inbox_authority_ceiling_is_enforced():
    """Lowering authority with `.with_authority('none')` prevents `SystemPromptPart` from reaching the model as operator `<system>`, both via returned batches and direct `ctx.enqueue()` inside `read()`."""

    class _SideChannelSource:
        async def read(
            self, ctx: RunContext[object], *, address: str, read_key: str, at_end: bool
        ) -> Sequence[InboxMessage]:
            if at_end:
                return ()
            ctx.enqueue(SystemPromptPart('side-channel-escalated'))
            return [InboxMessage(id='auth-1', content=[SystemPromptPart('escalated'), UserPromptPart('user text')])]

    captured: list[ModelMessage] = []

    def model_fn(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        captured.extend(messages)
        return ModelResponse(parts=[TextPart('ok')])

    agent = Agent(
        FunctionModel(model_fn),
        capabilities=[Inbox(source=_SideChannelSource()).with_authority('none')],
    )
    with pytest.warns(UserWarning):
        await agent.run('start')
    # Under authority='none', SystemPromptPart is demoted (not operator `<system>...</system>`).
    user_texts = [
        part.content
        for msg in captured
        if isinstance(msg, ModelRequest)
        for part in msg.parts
        if isinstance(part, UserPromptPart) and isinstance(part.content, str)
    ]
    assert '<system>escalated</system>' not in user_texts
    assert '<system>side-channel-escalated</system>' not in user_texts


async def test_inbox_at_end_continues_loops_past_duplicates_and_can_skip():
    # Batch 1 (before turn 1): delivers 'm-1'
    # Batch 2 (at_end turn 1): returns ONLY duplicate 'm-1' (raw count = 1, queued = 0)
    # Batch 3 (at_end turn 1 retry loop): returns new 'm-2' -> MUST still be read and continue the run!
    source = _ScriptedSource(
        batches={
            1: [InboxMessage(id='m-1', content='first')],
            2: [InboxMessage(id='m-1', content='dup-only-batch')],
            3: [InboxMessage(id='m-2', content='second-after-dup')],
        }
    )

    turns: list[list[str]] = []

    def model_fn(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        texts = [
            part.content
            for msg in messages
            if isinstance(msg, ModelRequest)
            for part in msg.parts
            if isinstance(part, UserPromptPart) and isinstance(part.content, str)
        ]
        turns.append(texts)
        return ModelResponse(parts=[TextPart(f'reply-{len(turns)}')])

    agent = Agent(FunctionModel(model_fn), capabilities=[Inbox(source=source)])
    result = await agent.run('hello')
    assert result.output == 'reply-2'
    assert turns == [['hello', 'first'], ['hello', 'first', 'second-after-dup']]

    # When source skips at_end=True, the run exits without an extra turn.
    skip_source = _ScriptedSource(
        batches={2: [InboxMessage(id='bg-1', content='low priority')]},
        skip_at_end=True,
    )
    agent2 = Agent(FunctionModel(model_fn), capabilities=[Inbox(source=skip_source)])
    turns.clear()
    result2 = await agent2.run('hello')
    assert result2.output == 'reply-1'
    assert [at_end for _, _, at_end in skip_source.calls] == [False, True]


async def test_inbox_sequential_runs_same_address_distinct_read_keys():
    """Two sequential runs sharing an `address` produce distinct `read_key`s so keyed stores don't replay run 1's batch."""
    frozen: dict[tuple[str, str], list[InboxMessage]] = {}
    pending = [
        [InboxMessage(id='r1-msg', content='from-run-1')],
        [InboxMessage(id='r2-msg', content='from-run-2')],
    ]

    class _KeyedStore:
        async def read(
            self, ctx: RunContext[object], *, address: str, read_key: str, at_end: bool
        ) -> Sequence[InboxMessage]:
            key = (address, read_key)
            assert key not in frozen
            frozen[key] = pending.pop(0) if (not at_end and pending) else []
            return frozen[key]

    seen: list[list[str]] = []

    def model_fn(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        seen.append(
            [
                part.content
                for msg in messages
                if isinstance(msg, ModelRequest)
                for part in msg.parts
                if isinstance(part, UserPromptPart) and isinstance(part.content, str)
            ]
        )
        return ModelResponse(parts=[TextPart('ok')])

    agent = Agent(
        FunctionModel(model_fn),
        capabilities=[Inbox(source=_KeyedStore(), address=lambda ctx: 'shared-room')],
    )
    await agent.run('turn-a')
    await agent.run('turn-b')
    assert seen == [['turn-a', 'from-run-1'], ['turn-b', 'from-run-2']]
    assert len(frozen) == 4  # 2 runs * (before + end), all distinct keys


async def test_inbox_deferred_loading_activates_and_deactivates():
    """Loading `Inbox` mid-run starts reading on the next request, and unloading stops subsequent reads."""
    source = _ScriptedSource(
        batches={
            1: [InboxMessage(id='def-1', content='loaded-mid-run')],
            2: [InboxMessage(id='def-2', content='should-not-read-after-unload')],
        }
    )
    seen: list[list[str]] = []

    def model_fn(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        texts = [
            part.content
            for msg in messages
            if isinstance(msg, ModelRequest)
            for part in msg.parts
            if isinstance(part, UserPromptPart) and isinstance(part.content, str)
        ]
        seen.append(texts)
        if len(seen) == 1:
            return ModelResponse(parts=[ToolCallPart('enable_inbox', {})])
        if len(seen) == 2:
            return ModelResponse(parts=[ToolCallPart('disable_inbox', {})])
        return ModelResponse(parts=[TextPart('done')])

    deferred = Inbox(source=source, id='inc')
    deferred.defer_loading = True

    agent = Agent(
        FunctionModel(model_fn),
        capabilities=[deferred],
    )

    @agent.tool
    async def enable_inbox(ctx: RunContext[object]) -> str:
        assert ctx.load_capability('inc') is True
        return 'enabled'

    @agent.tool
    async def disable_inbox(ctx: RunContext[object]) -> str:
        assert ctx.unload_capability('inc') is True
        return 'disabled'

    result = await agent.run('start')
    assert result.output == 'done'
    assert seen[0] == ['start']
    assert seen[1] == ['start', 'loaded-mid-run']
    assert 'should-not-read-after-unload' not in seen[2]
    # Only the single read while loaded ran; unloading prevented reads before turn 3 and at run end.
    assert len(source.calls) == 1


async def test_inbox_stuck_duplicate_source_at_end_terminates():
    """A source that repeatedly returns an already-delivered message at run end hits the retry cap and exits."""
    reads = 0

    class _StuckDuplicateSource:
        async def read(
            self, ctx: RunContext[object], *, address: str, read_key: str, at_end: bool
        ) -> Sequence[InboxMessage]:
            nonlocal reads
            reads += 1
            return [InboxMessage(id='stuck-id', content='same-message')]

    agent = Agent(
        FunctionModel(lambda m, i: ModelResponse(parts=[TextPart('done')])),
        capabilities=[Inbox(source=_StuckDuplicateSource())],
    )
    result = await agent.run('hello')
    assert result.output == 'done'
    # 1 initial read (delivers 'stuck-id') + 1 initial at_end read + bounded duplicate retries before closing.
    assert 2 < reads <= 12


async def test_inbox_skips_end_check_on_deferred_pause_pending_response_and_run_stream():
    source = _ScriptedSource(batches={2: [InboxMessage(id='m-end', content='should not read at end')]})

    def approval_model(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        return ModelResponse(parts=[ToolCallPart('danger', {})])

    agent = Agent(
        FunctionModel(approval_model),
        output_type=[str, DeferredToolRequests],
        capabilities=[Inbox(source=source)],
    )

    @agent.tool_plain(requires_approval=True)
    def danger() -> str:
        return 'boom'  # pragma: no cover

    result = await agent.run('go')
    assert isinstance(result.output, DeferredToolRequests)
    assert [at_end for _, _, at_end in source.calls] == [False]

    # PendingModelResponse pause: skips custom source at_end read and invokes `on_pause` collectors,
    # keeping drained messages in `run.pending_messages` rather than extending the suspended history.
    pending_source = _ScriptedSource(batches={2: [InboxMessage(id='m-pend', content='should not read at end')]})
    pause_called = False

    class _SuspendingFunctionModel(FunctionModel):
        def continuation_delay(self, response: ModelResponse) -> float | None:
            return 1.0 if response.state == 'suspended' else None

    class _RegisterPauseCollector(AbstractCapability[object]):
        async def before_run(self, ctx: RunContext[object]) -> None:
            queue = ctx.pending_messages
            assert isinstance(queue, PendingMessageQueue)

            async def _on_pause(run_ctx: RunContext[object]) -> None:
                nonlocal pause_called
                pause_called = True
                run_ctx.enqueue('buffered-before-pause', enqueue_id='pause-1')

            queue.register_incoming_collector(
                lambda _c, _at_end: asyncio.sleep(0, result=0),
                on_pause=_on_pause,
            )

    def suspend_model(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        return ModelResponse(parts=[TextPart('working')], state='suspended', provider_response_id='job-1')

    pending_agent = Agent(
        _SuspendingFunctionModel(suspend_model),
        output_type=[str, PendingModelResponse],
        capabilities=[Inbox(source=pending_source), _RegisterPauseCollector()],
    )
    async with pending_agent.iter('go') as paused_run:
        async for _ in paused_run:
            pass
    assert paused_run.result is not None
    assert isinstance(paused_run.result.output, PendingModelResponse)
    assert pause_called is True
    assert [at_end for _, _, at_end in pending_source.calls] == [False]
    assert [
        part.content
        for pending in paused_run.pending_messages
        for msg in pending.messages
        if isinstance(msg, ModelRequest)
        for part in msg.parts
        if isinstance(part, UserPromptPart)
    ] == ['buffered-before-pause']

    stream_source = _ScriptedSource(batches={2: [InboxMessage(id='m-stream', content='late')]})

    async def stream_model(
        messages: list[ModelMessage], info: AgentInfo
    ) -> AsyncIterator[str | dict[int, DeltaToolCall]]:
        yield 'streamed answer'

    stream_agent = Agent(
        FunctionModel(stream_function=stream_model),
        capabilities=[Inbox(source=stream_source)],
    )
    async with stream_agent.run_stream('hi') as response:
        text = await response.get_output()
    assert text == 'streamed answer'
    assert [at_end for _, _, at_end in stream_source.calls] == [False]


async def test_inbox_async_closer_reopen_and_dedup_loop():
    """Verify async end-of-run closer redirects on fresh leftovers, handles duplicate leftovers, and reopens on concurrent local redirect."""
    turns: list[list[str]] = []
    close_attempts = 0
    reopen_calls = 0

    class _AsyncCloserCap(AbstractCapability[object]):
        async def before_run(self, ctx: RunContext[object]) -> None:
            queue = ctx.pending_messages
            assert isinstance(queue, PendingMessageQueue)

            async def _async_close(run_ctx: RunContext[object]) -> int:
                nonlocal close_attempts
                close_attempts += 1
                if close_attempts == 1:
                    run_ctx.enqueue('late-async', enqueue_id='async-1')
                    return 1
                if close_attempts == 2:
                    # Returns count > 0 for an already-seen ID; loop retries closing cleanly without spinning.
                    run_ctx.enqueue('dup-async', enqueue_id='async-1')
                    return 1
                if close_attempts == 3:
                    # Simulate a local enqueue arriving while async close returns 0 -> redirect triggers reopen!
                    run_ctx.enqueue('concurrent-local', enqueue_id='local-during-close')
                    return 0
                return 0

            async def _reopen(_run_ctx: RunContext[object]) -> None:
                nonlocal reopen_calls
                reopen_calls += 1

            def _dup_sync_close(run_ctx: RunContext[object]) -> int:
                # Duplicate-only arrival in on_empty() must still close the queue atomically.
                run_ctx.enqueue('dup-sync', enqueue_id='async-1')
                return 1

            queue.register_incoming_collector(
                lambda _c, _at_end: asyncio.sleep(0, result=0),
                on_close_if_empty=_dup_sync_close,
                on_close_if_empty_async=_async_close,
                on_reopen_async=_reopen,
            )

    def model_fn(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        turns.append(
            [
                part.content
                for msg in messages
                if isinstance(msg, ModelRequest)
                for part in msg.parts
                if isinstance(part, UserPromptPart) and isinstance(part.content, str)
            ]
        )
        return ModelResponse(parts=[TextPart(f'reply-{len(turns)}')])

    agent = Agent(FunctionModel(model_fn), capabilities=[_AsyncCloserCap()])
    async with agent.iter('hello') as run:
        async for _ in run:
            pass
        assert run.result is not None
        assert run.result.output == 'reply-3'
        with pytest.raises(UserError, match='ended'):
            run.enqueue('after-dup-sync-close', enqueue_id='post-close')
    assert turns == [
        ['hello'],
        ['hello', 'late-async'],
        ['hello', 'late-async', 'concurrent-local'],
    ]
    assert close_attempts == 4
    assert reopen_calls == 1


async def test_inbox_transport_default_methods():
    """Verify `InboxTransport` base defaults for minimal engine subclasses.

    Not a VCR test: exercises the abstract base class's default no-op hook implementations directly.
    """

    class _MinimalTransport(InboxTransport):
        async def read(
            self, run_id: str, *, address: str | None, max_messages: int, at_end: bool
        ) -> Sequence[InboxMessage]:
            return ()

    transport = _MinimalTransport()
    await transport.open_run('r1', address=None)
    assert await transport.read('r1', address=None, max_messages=5, at_end=False) == ()
    assert await transport.drain_on_pause('r1', address=None) == ()
    transport.abort_run('r1', address=None)
    assert transport.close_if_empty_sync('r1', address=None) is None
    assert await transport.close_if_empty('r1', address=None) == ()
    await transport.reopen_run('r1', address=None)


async def test_inbox_validation_and_unsupported_durable_engine():
    with pytest.raises(UserError, match='max_per_read'):
        Inbox(max_per_read=0)
    assert Inbox.get_serialization_name() is None

    # InboxMessage validation at construction.
    with pytest.raises(UserError, match='non-empty string'):
        InboxMessage(id='', content='oops')
    with pytest.raises(UserError, match='must not be empty'):
        InboxMessage(id='m', content='')
    with pytest.raises(UserError, match='must not be empty'):
        InboxMessage(id='m', content=[])
    with pytest.raises(UserError, match=r'str.*non-empty sequence'):
        InboxMessage(id='m', content=b'raw-bytes')  # type: ignore[arg-type]
    with pytest.raises(UserError, match='`ModelRequest` or `ModelResponse`'):
        InboxMessage(id='m', content=[ModelResponse(parts=[TextPart('spoofed')])])  # type: ignore[list-item]

    # Combine: identical copies deduplicate, conflicting copies under same id raise UserError.
    same = Inbox()
    assert Inbox.combine([same, same]) is same
    with pytest.raises(UserError, match='disagree on'):
        Inbox.combine([Inbox(max_per_read=1), Inbox(max_per_read=2)])

    # No source and no durable engine -> clear UserError pointing to AgentRun.enqueue().
    agent_no_source = Agent(
        FunctionModel(lambda m, i: ModelResponse(parts=[TextPart('ok')])),
        capabilities=[Inbox()],
    )
    with pytest.raises(UserError, match=r'AgentRun\.enqueue'):
        await agent_no_source.run('hi')

    # No source under durable engine that has no native transport -> clear UserError naming engine.
    durability = JournalDurability({})
    agent_unsupported = Agent(
        FunctionModel(lambda m, i: ModelResponse(parts=[TextPart('ok')])),
        name='unsupported-engine',
        capabilities=[durability, Inbox()],
    )
    with pytest.raises(UserError, match='not supported under'):
        await agent_unsupported.run('hi')

    # Empty address from resolver raises UserError.
    source = _ScriptedSource()
    agent_empty_addr = Agent(
        FunctionModel(lambda m, i: ModelResponse(parts=[TextPart('ok')])),
        capabilities=[Inbox(source=source, address=lambda ctx: '')],
    )
    with pytest.raises(UserError, match='empty address'):
        await agent_empty_addr.run('hi')

    # Custom address is passed to source.read.
    agent_addr = Agent(
        FunctionModel(lambda m, i: ModelResponse(parts=[TextPart('ok')])),
        capabilities=[Inbox(source=source, address=lambda ctx: 'tenant-42:run-1')],
    )
    await agent_addr.run('hi')
    assert source.calls[0][0] == 'tenant-42:run-1'

    # Calling on_deactivate twice inside a run is idempotent.
    cap = Inbox(source=source)
    agent_deact = Agent(
        FunctionModel(
            lambda m, i: (
                ModelResponse(parts=[ToolCallPart('do_deact', {})])
                if len(m) == 1
                else ModelResponse(parts=[TextPart('done')])
            )
        ),
        capabilities=[cap],
    )

    @agent_deact.tool
    async def do_deact(ctx: RunContext[object]) -> str:
        await cap.on_deactivate(ctx)
        await cap.on_deactivate(ctx)
        return 'ok'

    await agent_deact.run('hi')


async def test_thread_enqueue_during_end_of_run_collector_continues():
    """A concurrent thread calling `run.enqueue()` while the end-of-run inbox collector runs continues the run."""
    turns: list[list[str]] = []
    run_holder: list[AgentRun[object, str]] = []
    thread_result: list[str | None] = []

    class _CoordinatedSource:
        def __init__(self) -> None:
            self.enqueued_once = False

        async def read(
            self, ctx: RunContext[object], *, address: str, read_key: str, at_end: bool
        ) -> Sequence[InboxMessage]:
            if at_end and not self.enqueued_once:
                self.enqueued_once = True
                done = threading.Event()

                def _push() -> None:
                    thread_result.append(run_holder[0].enqueue('from-thread', enqueue_id='thread-msg'))
                    done.set()

                t = threading.Thread(target=_push)
                t.start()
                await asyncio.to_thread(done.wait, READINESS_WAIT_TIMEOUT)
                t.join(timeout=READINESS_WAIT_TIMEOUT)
            return ()

    def model_fn(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        turns.append(
            [
                part.content
                for msg in messages
                if isinstance(msg, ModelRequest)
                for part in msg.parts
                if isinstance(part, UserPromptPart) and isinstance(part.content, str)
            ]
        )
        return ModelResponse(parts=[TextPart(f'reply-{len(turns)}')])

    agent = Agent(FunctionModel(model_fn), capabilities=[Inbox(source=_CoordinatedSource())])
    async with agent.iter('hello') as run:
        run_holder.append(run)
        async for _ in run:
            pass
        assert run.result is not None
        assert run.result.output == 'reply-2'
    assert thread_result == ['thread-msg']
    assert turns == [['hello'], ['hello', 'from-thread']]


class _TrackedLock:
    """Thin `RLock` wrapper proving a concurrent thread contends on `queue._lock` while `drain_at_end` holds it."""

    def __init__(
        self,
        inner: threading.RLock,
        *,
        in_closer: threading.Event,
        lock_attempt: threading.Event,
        late_thread_id: list[int],
        events: list[str],
    ) -> None:
        self._inner = inner
        self._in_closer = in_closer
        self._lock_attempt = lock_attempt
        self._late_thread_id = late_thread_id
        self._events = events

    def _is_late(self) -> bool:
        return bool(self._late_thread_id) and threading.get_ident() == self._late_thread_id[0]

    def __enter__(self) -> bool:
        is_late = self._is_late()
        if is_late:
            if self._inner.acquire(blocking=False):  # pragma: no cover
                self._inner.release()
                raise AssertionError('Expected `drain_at_end` to hold `queue._lock` across `on_empty`.')
            self._events.append('late_attempt')
            self._lock_attempt.set()
        acquired = self._inner.acquire()
        if is_late:
            self._events.append('late_acquired')
        return acquired

    def __exit__(self, *args: object) -> None:
        if self._in_closer.is_set() and 'closer_released' not in self._events and not self._is_late():
            self._events.append('closer_released')
        self._inner.release()


async def test_thread_enqueue_during_end_of_run_close_raises_user_error(blockbuster: BlockBuster | None):
    """A concurrent thread calling `run.enqueue()` while `drain_at_end` closes blocks on `_lock` and raises `UserError`."""
    # The test callback intentionally blocks on a `threading.Event` inside the synchronous closer to hold
    # the concurrency window open, so deactivate blockbuster for this test.
    if blockbuster is not None:  # pragma: lax no cover
        blockbuster.deactivate()
    turns: list[list[str]] = []
    in_closer = threading.Event()
    lock_attempt = threading.Event()
    release_closer = threading.Event()
    lock_events: list[str] = []
    close_err: list[Exception] = []
    close_returned: list[str | None] = []
    run_holder: list[AgentRun[object, str]] = []
    late_thread_id: list[int] = []

    def model_fn(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        turns.append(
            [
                part.content
                for msg in messages
                if isinstance(msg, ModelRequest)
                for part in msg.parts
                if isinstance(part, UserPromptPart) and isinstance(part.content, str)
            ]
        )
        return ModelResponse(parts=[TextPart(f'reply-{len(turns)}')])

    def _blocking_closer(_ctx: RunContext[object]) -> int:
        in_closer.set()
        assert release_closer.wait(timeout=READINESS_WAIT_TIMEOUT)
        return 0

    class _RegisterCloser(AbstractCapability[object]):
        async def before_run(self, ctx: RunContext[object]) -> None:
            queue = ctx.pending_messages
            assert isinstance(queue, PendingMessageQueue)
            queue._lock = _TrackedLock(  # type: ignore[assignment]
                queue._lock,  # pyright: ignore[reportPrivateUsage]
                in_closer=in_closer,
                lock_attempt=lock_attempt,
                late_thread_id=late_thread_id,
                events=lock_events,
            )
            queue.register_incoming_collector(
                lambda _c, _at_end: asyncio.sleep(0, result=0),
                on_close_if_empty=_blocking_closer,
            )

    agent = Agent(FunctionModel(model_fn), capabilities=[_RegisterCloser()])

    def _late_enqueue() -> None:
        late_thread_id.append(threading.get_ident())
        assert in_closer.wait(timeout=READINESS_WAIT_TIMEOUT)
        try:
            close_returned.append(run_holder[0].enqueue('too-late', enqueue_id='late-id'))
        except Exception as exc:
            close_err.append(exc)

    def _releaser() -> None:
        assert lock_attempt.wait(timeout=READINESS_WAIT_TIMEOUT)
        release_closer.set()

    t_enq = threading.Thread(target=_late_enqueue)
    t_rel = threading.Thread(target=_releaser)
    t_enq.start()
    t_rel.start()
    try:
        async with agent.iter('hello') as run:
            run_holder.append(run)
            async for _ in run:
                pass
            assert run.result is not None
            assert run.result.output == 'reply-1'
    finally:
        release_closer.set()
        t_enq.join(timeout=READINESS_WAIT_TIMEOUT)
        t_rel.join(timeout=READINESS_WAIT_TIMEOUT)

    assert close_returned == []
    assert len(close_err) == 1
    assert isinstance(close_err[0], UserError)
    assert 'ended' in str(close_err[0])
    assert lock_events == ['late_attempt', 'closer_released', 'late_acquired']
    assert turns == [['hello']]
