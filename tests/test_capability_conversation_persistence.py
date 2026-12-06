from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator, Sequence
from dataclasses import dataclass
from typing import Any

import anyio
import pytest
from pydantic import BaseModel, TypeAdapter

from pydantic_ai import (
    Agent,
    AgentRunResult,
    AgentRunResultEvent,
    CallDeferred,
    Conversation,
    DeferredToolRequests,
    DeferredToolResults,
    ModelHTTPError,
    ModelRetry,
    RunCancelled,
    RunContext,
    UsageLimitExceeded,
    UsageLimits,
    UserError,
    capture_run_conversation,
)
from pydantic_ai._run_conversation import current_live_run_conversation
from pydantic_ai.capabilities import (
    AbstractCapability,
    ConversationPersistence,
    Hooks,
    ModelFallback,
    ProcessHistory,
)
from pydantic_ai.conversation_store import (
    ConversationConflict,
    ConversationEntry,
    InMemoryConversationStore,
)
from pydantic_ai.messages import (
    ModelMessage,
    ModelRequest,
    ModelResponse,
    TextPart,
    ToolCallPart,
    UserPromptPart,
)
from pydantic_ai.models.function import AgentInfo, DeltaToolCall, DeltaToolCalls, FunctionModel
from pydantic_ai.models.test import TestModel
from pydantic_ai.run import AgentRun
from pydantic_ai.usage import RunUsage

from .function_model_prefix import COMPACTION_REWRITES_HISTORY


@dataclass
class _SaveEvent:
    conversation_id: str
    entry_count: int
    total_messages: int
    revision: str | None
    usage: RunUsage
    deferred_tool_requests: DeferredToolRequests | None
    scope: str | None


class _SpyStore(InMemoryConversationStore):
    """In-memory store that records every `save()` call and can inject failures or delays."""

    def __init__(self) -> None:
        super().__init__()
        self.saves: list[_SaveEvent] = []
        self.fail_on_call: dict[int, BaseException] = {}
        self.delay_on_save: bool = False
        self._call_count: int = 0

    async def save(
        self,
        conversation: Conversation | AgentRunResult[Any] | AgentRun[Any, Any],
        *,
        scope: str | None = None,
    ) -> list[ConversationEntry]:
        self._call_count += 1
        if self.delay_on_save:
            await anyio.sleep(0)
        if (error := self.fail_on_call.get(self._call_count)) is not None:
            raise error
        entries = await super().save(conversation, scope=scope)
        snapshot = conversation if isinstance(conversation, Conversation) else conversation.conversation
        self.saves.append(
            _SaveEvent(
                conversation_id=snapshot.conversation_id,
                entry_count=len(entries),
                total_messages=len(snapshot.messages),
                revision=snapshot.revision,
                usage=snapshot.usage,
                deferred_tool_requests=snapshot.deferred_tool_requests,
                scope=scope,
            )
        )
        return entries


def _tool_step_model(steps: Sequence[tuple[str, dict[str, Any]]], final_text: str = 'All done.') -> FunctionModel:
    """Return a model that makes one tool call per step in `steps`, then answers with `final_text`."""

    def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        del info
        step = sum(isinstance(message, ModelResponse) for message in messages)
        if step < len(steps):
            name, args = steps[step]
            return ModelResponse(parts=[ToolCallPart(name, args, tool_call_id=f'call_{step}')])
        return ModelResponse(parts=[TextPart(final_text)])

    async def stream(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[str | DeltaToolCalls]:
        del info
        step = sum(isinstance(message, ModelResponse) for message in messages)
        if step < len(steps):
            name, args = steps[step]
            import json

            yield {0: DeltaToolCall(name=name, json_args=json.dumps(args), tool_call_id=f'call_{step}')}
        else:
            midpoint = max(1, len(final_text) // 2)
            yield final_text[:midpoint]
            yield final_text[midpoint:]

    return FunctionModel(respond, stream_function=stream)


async def test_persists_incrementally_across_multi_step_tool_run() -> None:
    store = _SpyStore()
    observed_during_run: list[tuple[str, int]] = []
    conversation = Conversation(conversation_id='conv-multi')

    async def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        del info
        loaded = await store.load('conv-multi')
        assert loaded is not None
        step = sum(isinstance(message, ModelResponse) for message in messages)
        observed_during_run.append((f'model_{step}', len(loaded.messages)))
        if step == 0:
            return ModelResponse(parts=[ToolCallPart('step_one', {'x': 'a'}, tool_call_id='call_0')])
        if step == 1:
            return ModelResponse(parts=[ToolCallPart('step_two', {'x': 'b'}, tool_call_id='call_1')])
        return ModelResponse(parts=[TextPart('Final answer')])

    agent = Agent(FunctionModel(respond), capabilities=[ConversationPersistence(store)])

    @agent.tool_plain
    async def step_one(x: str) -> str:
        loaded = await store.load('conv-multi')
        assert loaded is not None
        observed_during_run.append(('tool_0', len(loaded.messages)))
        return f'one:{x}'

    @agent.tool_plain
    async def step_two(x: str) -> str:
        loaded = await store.load('conv-multi')
        assert loaded is not None
        observed_during_run.append(('tool_1', len(loaded.messages)))
        return f'two:{x}'

    result = await agent.run('Start', conversation=conversation)

    assert result.output == 'Final answer'
    # Each finalized ModelRequest is stored BEFORE model inference, and each accepted ModelResponse
    # is stored BEFORE tool execution.
    assert observed_during_run == [
        ('model_0', 1),
        ('tool_0', 2),
        ('model_1', 3),
        ('tool_1', 4),
        ('model_2', 5),
    ]
    # 6 incremental saves (3 requests + 3 responses), 0 redundant save in after_run.
    assert len(store.saves) == 6
    assert [event.entry_count for event in store.saves] == [1, 1, 1, 1, 1, 1]
    assert [event.total_messages for event in store.saves] == [1, 2, 3, 4, 5, 6]
    assert len({event.revision for event in store.saves}) == 6

    loaded = await store.load('conv-multi')
    assert loaded is not None
    assert loaded.messages == result.all_messages()
    assert loaded.revision == result.conversation.revision
    assert loaded.usage == result.usage
    record = await store.read_record('conv-multi')
    assert record is not None
    assert record.branches == []

    # Calling store.save(result) after the run is a no-op with no duplicates or conflicts.
    extra_entries = await store.save(result)
    assert extra_entries == []
    entries = await store.load_entries('conv-multi')
    assert entries is not None
    assert len(entries) == 6

    # Serialized and reloaded AgentRunResult also stays marked saved without duplicating or conflicting.
    adapter = TypeAdapter(AgentRunResult[str])
    roundtripped = adapter.validate_json(adapter.dump_json(result))
    assert roundtripped.conversation.revision == result.conversation.revision
    assert await store.save(roundtripped) == []


async def test_multi_turn_continuation_and_no_duplicates() -> None:
    store = _SpyStore()
    agent = Agent(TestModel(custom_output_text='reply'), capabilities=[ConversationPersistence(store)])

    first = await agent.run('Turn 1', conversation=Conversation(conversation_id='conv-turns'))
    second = await agent.run('Turn 2', conversation=first.conversation)
    loaded_before_third = await store.load('conv-turns')
    assert loaded_before_third is not None
    third = await agent.run('Turn 3', conversation=loaded_before_third)

    loaded = await store.load('conv-turns')
    assert loaded is not None
    assert loaded.messages == third.all_messages()
    assert len(loaded.messages) == 6
    assert loaded.revision == third.conversation.revision
    assert loaded.usage.requests == 3
    record = await store.read_record('conv-turns')
    assert record is not None
    assert record.branches == []
    assert [event.entry_count for event in store.saves] == [1, 1, 1, 1, 1, 1]
    assert second.conversation.revision != first.conversation.revision


async def test_pre_seeded_unsaved_conversation_and_already_stored_request() -> None:
    store = _SpyStore()
    agent = Agent(TestModel(custom_output_text='answered'), capabilities=[ConversationPersistence(store)])

    # Brand-new conversation with a pre-seeded unsaved request and no user_prompt still persists before model call.
    seeded = Conversation(conversation_id='conv-seeded', messages=[ModelRequest.user_text_prompt('Pre-seeded')])
    first = await agent.run(None, conversation=seeded)
    assert [event.entry_count for event in store.saves] == [1, 1]
    assert first.output == 'answered'

    # A loaded conversation whose last message is already a stored ModelRequest skips the pre-model save.
    store.saves.clear()
    await store.save(Conversation(conversation_id='conv-stored-req', messages=[ModelRequest.user_text_prompt('Wait')]))
    store.saves.clear()
    loaded = await store.load('conv-stored-req')
    assert loaded is not None
    second = await agent.run(None, conversation=loaded)
    assert [event.entry_count for event in store.saves] == [1]
    assert len(second.all_messages()) == 2


def test_run_sync_persists_incrementally() -> None:
    store = _SpyStore()
    agent = Agent(_tool_step_model([('ping', {})], 'pong'), capabilities=[ConversationPersistence(store)])

    @agent.tool_plain
    def ping() -> str:
        return 'ok'

    result = agent.run_sync('go', conversation=Conversation(conversation_id='conv-sync'))
    assert result.output == 'pong'
    assert [event.entry_count for event in store.saves] == [1, 1, 1, 1]
    loaded = asyncio.run(store.load('conv-sync'))
    assert loaded is not None
    assert loaded.messages == result.all_messages()
    assert loaded.revision == result.conversation.revision


async def test_iter_with_capability_and_early_break() -> None:
    store = _SpyStore()
    agent = Agent(_tool_step_model([('work', {})], 'done'), capabilities=[ConversationPersistence(store)])

    @agent.tool_plain
    def work() -> str:
        return 'worked'

    async with agent.iter('begin', conversation=Conversation(conversation_id='conv-iter')) as agent_run:
        async for node in agent_run:
            if Agent.is_call_tools_node(node):
                # Once CallToolsNode is reached, ModelRequestNode has completed and both request 1 and response 1 are stored.
                loaded = await store.load('conv-iter')
                assert loaded is not None
                assert len(loaded.messages) == 2
                break

    # Early break kept the persisted prefix intact and resumable.
    loaded_after_break = await store.load('conv-iter')
    assert loaded_after_break is not None
    assert len(loaded_after_break.messages) == 2
    assert len(store.saves) == 2


async def test_manual_store_save_with_agent_run_in_iter() -> None:
    store = _SpyStore()
    agent = Agent(_tool_step_model([('step_a', {})], 'finished'))

    @agent.tool_plain
    def step_a() -> str:
        return 'alpha'

    async with agent.iter('hello', conversation=Conversation(conversation_id='conv-manual-iter')) as agent_run:
        async for node in agent_run:
            if Agent.is_model_request_node(node) or Agent.is_call_tools_node(node):
                await store.save(agent_run)
        # Also test saving agent_run once finished (`agent_run.result is not None`).
        final_entries = await store.save(agent_run)
        assert final_entries == []
        result = agent_run.result
        assert result is not None
        assert agent_run.conversation == result.conversation

    loaded = await store.load('conv-manual-iter')
    assert loaded is not None
    assert loaded.messages == result.all_messages()
    assert loaded.revision == result.conversation.revision
    assert [event.entry_count for event in store.saves if event.entry_count > 0] == [2, 2]
    record = await store.read_record('conv-manual-iter')
    assert record is not None
    assert record.branches == []
    assert await store.save(result) == []


async def test_run_stream_text_persists_incrementally_and_syncs_settled_result() -> None:
    store = _SpyStore()
    seen_in_tool: list[int] = []
    agent = Agent(_tool_step_model([('lookup', {'q': 'sky'})], 'It is blue.'), capabilities=[ConversationPersistence(store)])

    @agent.tool_plain
    async def lookup(q: str) -> str:
        loaded = await store.load('conv-stream-text')
        assert loaded is not None
        seen_in_tool.append(len(loaded.messages))
        return f'result:{q}'

    async with agent.run_stream('Ask', conversation=Conversation(conversation_id='conv-stream-text')) as stream:
        # Before consuming the final stream, steps 1..3 (prompt, tool-call response, tool-return request) are stored.
        loaded_mid = await store.load('conv-stream-text')
        assert loaded_mid is not None
        assert len(loaded_mid.messages) == 3

        output = await stream.get_output()
        # Access `stream.result` INSIDE the `async with` block before `after_run` fires to verify revision sync on exit.
        settled_inside = stream.result

    assert output == 'It is blue.'
    assert seen_in_tool == [2]
    loaded_end = await store.load('conv-stream-text')
    assert loaded_end is not None
    assert len(loaded_end.messages) == 4
    assert loaded_end.messages == settled_inside.all_messages()
    assert settled_inside.conversation.revision == loaded_end.revision
    assert await store.save(settled_inside) == []


async def test_run_stream_output_tool_persists_final_tool_return_in_order() -> None:
    class Answer(BaseModel):
        value: int

    store = _SpyStore()
    agent = Agent(TestModel(), output_type=Answer, capabilities=[ConversationPersistence(store)])

    async with agent.run_stream('Compute', conversation=Conversation(conversation_id='conv-stream-output-tool')) as stream:
        output = await stream.get_output()

    settled = stream.result
    assert isinstance(output, Answer)
    loaded = await store.load('conv-stream-output-tool')
    assert loaded is not None
    # Request 1 -> ModelResponse(final_result tool call) -> ModelRequest(final_result tool return)
    assert len(loaded.messages) == 3
    assert loaded.messages == settled.all_messages()
    assert loaded.revision == settled.conversation.revision
    record = await store.read_record('conv-stream-output-tool')
    assert record is not None
    assert record.branches == []
    assert await store.save(settled) == []

    def keep_all(msgs: list[ModelMessage]) -> list[ModelMessage]:
        return msgs

    # Also verify output-tool streaming when ProcessHistory tracks full history (`appended_messages.messages` populated).
    store_trimmed = _SpyStore()
    agent_trimmed = Agent(
        TestModel(),
        output_type=Answer,
        capabilities=[ConversationPersistence(store_trimmed), ProcessHistory(keep_all)],
    )
    async with agent_trimmed.run_stream(
        'Compute trimmed', conversation=Conversation(conversation_id='conv-stream-output-trimmed')
    ) as stream_trimmed:
        await stream_trimmed.get_output()
    loaded_trimmed = await store_trimmed.load('conv-stream-output-trimmed')
    assert loaded_trimmed is not None
    assert loaded_trimmed.messages == stream_trimmed.result.all_messages()
    assert loaded_trimmed.revision == stream_trimmed.result.conversation.revision


async def test_run_stream_early_break_preserves_earlier_steps() -> None:
    store = _SpyStore()
    agent = Agent(_tool_step_model([('prep', {})], 'Long streamed answer'), capabilities=[ConversationPersistence(store)])

    @agent.tool_plain
    def prep() -> str:
        return 'ready'

    async with agent.run_stream('Start', conversation=Conversation(conversation_id='conv-stream-break')) as stream:
        async for _chunk in stream.stream_text():
            break

    loaded = await store.load('conv-stream-break')
    assert loaded is not None
    # Request 1, tool-call response 1, and tool-return request 2 were all persisted before the interrupted stream.
    assert len(loaded.messages) == 3


async def test_run_stream_events_persists_incrementally() -> None:
    store = _SpyStore()
    agent = Agent(_tool_step_model([('ping', {})], 'streamed'), capabilities=[ConversationPersistence(store)])

    @agent.tool_plain
    def ping() -> str:
        return 'pong'

    final_result: AgentRunResult[str] | None = None
    async with agent.run_stream_events('Hi', conversation=Conversation(conversation_id='conv-events')) as events:
        async for event in events:
            if isinstance(event, AgentRunResultEvent):
                final_result = event.result

    assert final_result is not None
    assert final_result.output == 'streamed'
    loaded = await store.load('conv-events')
    assert loaded is not None
    assert loaded.messages == final_result.all_messages()
    assert loaded.revision == final_result.conversation.revision


async def test_mid_run_tool_error_preserves_progress_and_allows_recovery() -> None:
    store = _SpyStore()
    fail_tool = True
    agent = Agent(
        _tool_step_model([('first_tool', {}), ('second_tool', {})], 'Recovered!'),
        capabilities=[ConversationPersistence(store)],
    )

    @agent.tool_plain
    def first_tool() -> str:
        return 'first-ok'

    @agent.tool_plain
    def second_tool() -> str:
        if fail_tool:
            raise RuntimeError('tool crashed')
        return 'second-ok'

    with capture_run_conversation() as captured:
        with pytest.raises(RuntimeError, match='tool crashed'):
            await agent.run('Run pipeline', conversation=Conversation(conversation_id='conv-crash'))

    loaded_after_crash = await store.load('conv-crash')
    assert loaded_after_crash is not None
    # Prompt, call_0 response, call_0 return, call_1 response, plus the interrupted tool-return request marker.
    assert len(loaded_after_crash.messages) == 5
    assert isinstance(loaded_after_crash.messages[-1], ModelRequest)
    assert loaded_after_crash.messages[-1].state == 'interrupted'
    assert captured.conversation is not None
    assert captured.conversation.revision == loaded_after_crash.revision

    # Recover in a fresh run starting from the persisted conversation.
    fail_tool = False
    recovery_agent = Agent(TestModel(custom_output_text='Resumed'), capabilities=[ConversationPersistence(store)])
    resumed = await recovery_agent.run('Continue after failure', conversation=loaded_after_crash)
    loaded_after_resume = await store.load('conv-crash')
    assert loaded_after_resume is not None
    assert loaded_after_resume.messages == [*loaded_after_crash.messages, *resumed.new_messages()]
    assert loaded_after_resume.revision == resumed.conversation.revision
    record = await store.read_record('conv-crash')
    assert record is not None
    assert record.branches == []


async def test_usage_limit_exceeded_persists_progress_and_carries_revision() -> None:
    store = _SpyStore()
    agent = Agent(_tool_step_model([('step', {})], 'unreachable'), capabilities=[ConversationPersistence(store)])

    @agent.tool_plain
    def step() -> str:
        return 'step-done'

    with pytest.raises(UsageLimitExceeded) as exc_info:
        await agent.run(
            'Go',
            conversation=Conversation(conversation_id='conv-limit'),
            usage_limits=UsageLimits(request_limit=1),
        )

    loaded = await store.load('conv-limit')
    assert loaded is not None
    # Request 1, response 1 (tool call), and tool return request 2 were persisted before step 2 hit request_limit.
    assert len(loaded.messages) == 3
    assert exc_info.value.conversation is not None
    assert exc_info.value.conversation.revision == loaded.revision


async def test_run_cancelled_and_external_task_cancel_persist_shielded() -> None:
    # 1. First-party cancellation via ctx.cancel()
    store_first_party = _SpyStore()
    store_first_party.delay_on_save = True
    agent_fp = Agent(
        _tool_step_model([('cancel_me', {})], 'never'),
        capabilities=[ConversationPersistence(store_first_party)],
    )

    @agent_fp.tool
    async def cancel_me(ctx: RunContext[Any]) -> str:
        ctx.cancel()
        return 'cancelled'  # pragma: no cover

    with pytest.raises(RunCancelled) as exc_info:
        await agent_fp.run('Stop me', conversation=Conversation(conversation_id='conv-cancel-fp'))

    loaded_fp = await store_first_party.load('conv-cancel-fp')
    assert loaded_fp is not None
    assert len(loaded_fp.messages) >= 2
    assert exc_info.value.conversation is not None
    assert exc_info.value.conversation.revision == loaded_fp.revision

    # 2. External asyncio Task.cancel() while a tool is awaiting an event
    store_ext = _SpyStore()
    store_ext.delay_on_save = True
    entered_tool = anyio.Event()
    agent_ext = Agent(
        _tool_step_model([('wait_forever', {})], 'never'),
        capabilities=[ConversationPersistence(store_ext)],
    )

    @agent_ext.tool_plain
    async def wait_forever() -> str:
        entered_tool.set()
        await anyio.sleep(10)
        return 'done'  # pragma: no cover

    task = asyncio.create_task(agent_ext.run('Wait', conversation=Conversation(conversation_id='conv-cancel-ext')))
    await entered_tool.wait()
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task

    loaded_ext = await store_ext.load('conv-cancel-ext')
    assert loaded_ext is not None
    assert len(loaded_ext.messages) >= 2


async def test_early_node_failure_skips_empty_new_and_unchanged_loaded() -> None:
    store = _SpyStore()
    hooks = Hooks[Any]()

    @hooks.on.before_node_run
    async def fail_before_prompt(ctx: RunContext[Any], *, node: Any) -> Any:
        del ctx, node
        raise RuntimeError('blocked before prompt')

    agent = Agent(TestModel(), capabilities=[ConversationPersistence(store), hooks])

    # 1. Brand-new conversation failing in the run body before any message is appended creates no ghost empty record.
    with pytest.raises(RuntimeError, match='blocked before prompt'):
        await agent.run('Hi', conversation=Conversation(conversation_id='conv-empty-fail'))
    assert await store.load('conv-empty-fail') is None
    assert store.saves == []

    # 2. Loaded conversation failing in the run body before any changes skips no-op save.
    await store.save(Conversation(conversation_id='conv-loaded-fail', messages=[ModelRequest.user_text_prompt('old')]))
    store.saves.clear()
    loaded = await store.load('conv-loaded-fail')
    assert loaded is not None
    with pytest.raises(RuntimeError, match='blocked before prompt'):
        await agent.run('Hi', conversation=loaded)
    assert store.saves == []


async def test_request_scoped_prompt_dropped_on_model_error_updates_stored_request() -> None:
    from pydantic_ai.messages import InstructionCapabilityPart, OperatorSource

    @dataclass(kw_only=True)
    class RequestHintPart(InstructionCapabilityPart, namespace='test_conversation_persistence'):
        pass

    store = _SpyStore()
    hooks = Hooks[Any]()

    @hooks.on.before_model_request
    async def add_hint(ctx: RunContext[Any], request_context: Any) -> Any:
        ctx.enqueue(RequestHintPart(content='one-shot hint', source=OperatorSource(), scope='request'))
        return request_context

    def fail_model(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        del messages, info
        raise RuntimeError('model blew up')

    agent = Agent(
        FunctionModel(fail_model),
        capabilities=[hooks, ConversationPersistence(store)],
    )
    with capture_run_conversation() as captured:
        with pytest.raises(RuntimeError, match='model blew up'):
            await agent.run('Question', conversation=Conversation(conversation_id='conv-req-scoped-err'))

    # Pre-model save stored the request with the request-scoped part; on model failure the run dropped
    # that part from the unanswered request, so on_run_error compares against the stored prefix and updates.
    assert len(store.saves) == 2
    loaded = await store.load('conv-req-scoped-err')
    assert loaded is not None
    assert captured.conversation is not None
    assert loaded.revision == captured.conversation.revision
    assert loaded.messages == captured.conversation.messages


async def test_storage_conflict_and_store_errors_propagate_without_retrying_in_on_run_error() -> None:
    # 1. Concurrent external save triggers ConversationConflict before the next model request.
    store = _SpyStore()
    model_calls = 0

    def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        nonlocal model_calls
        del info
        model_calls += 1
        if sum(isinstance(m, ModelResponse) for m in messages) == 0:
            return ModelResponse(parts=[ToolCallPart('clobber', {}, tool_call_id='call_0')])
        return ModelResponse(parts=[TextPart('should not run')])  # pragma: no cover

    agent = Agent(FunctionModel(respond), capabilities=[ConversationPersistence(store)])

    @agent.tool_plain
    async def clobber() -> str:
        # Simulate another process advancing the stored conversation concurrently.
        other = await store.load('conv-conflict')
        assert other is not None
        other.messages.append(ModelRequest.user_text_prompt('concurrent writer'))
        await store.save(other)
        return 'clobbered'

    with capture_run_conversation() as captured:
        with pytest.raises(ConversationConflict):
            await agent.run('Start', conversation=Conversation(conversation_id='conv-conflict'))

    # Model step 2 must NOT have executed after the pre-request save failed with ConversationConflict.
    assert model_calls == 1
    # Saves: step 1 request, step 1 response, external clobber (failed step 2 request is NOT retried by on_run_error).
    assert len(store.saves) == 3
    assert captured.conversation is not None
    assert captured.conversation.revision == store.saves[1].revision

    # 2. Transient I/O error on save #2 propagates cleanly without masking or re-entering save in on_run_error.
    failing_store = _SpyStore()
    failing_store.fail_on_call[2] = OSError('disk full')
    agent_io = Agent(TestModel(), capabilities=[ConversationPersistence(failing_store)])

    with pytest.raises(OSError, match='disk full'):
        await agent_io.run('Hi', conversation=Conversation(conversation_id='conv-io-err'))

    # Save #1 (pre-model request) succeeded and stayed in the store; save #2 failed; on_run_error did not retry.
    assert len(failing_store.saves) == 1
    assert failing_store._call_count == 2  # pyright: ignore[reportPrivateUsage]
    loaded_io = await failing_store.load('conv-io-err')
    assert loaded_io is not None
    assert len(loaded_io.messages) == 1

    # 3. Failing scope callable is also not re-invoked by on_run_error.
    scope_calls = 0

    def bad_scope(ctx: RunContext[Any]) -> str:
        nonlocal scope_calls
        del ctx
        scope_calls += 1
        raise ValueError('bad scope')

    scope_store = _SpyStore()
    agent_scope = Agent(TestModel(), capabilities=[ConversationPersistence(scope_store, scope=bad_scope)])
    with pytest.raises(ValueError, match='bad scope'):
        await agent_scope.run('Hi', conversation=Conversation(conversation_id='conv-bad-scope'))
    assert scope_calls == 1


def _ping() -> str:
    return 'ok'


async def test_persistence_boundary_flags() -> None:
    # 1. persist_before_model_request=False
    store_no_before = _SpyStore()
    agent_no_before = Agent(
        _tool_step_model([('ping', {})], 'done'),
        capabilities=[ConversationPersistence(store_no_before, persist_before_model_request=False)],
    )
    agent_no_before.tool_plain(name='ping')(_ping)
    await agent_no_before.run('Hi', conversation=Conversation(conversation_id='conv-no-before'))
    # Saved only after response 1 (2 messages) and after response 2 (2 more messages); 0 redundant after_run save.
    assert [event.entry_count for event in store_no_before.saves] == [2, 2]

    # 2. persist_after_model_request=False
    store_no_after = _SpyStore()
    agent_no_after = Agent(
        _tool_step_model([('ping', {})], 'done'),
        capabilities=[ConversationPersistence(store_no_after, persist_after_model_request=False)],
    )
    agent_no_after.tool_plain(name='ping')(_ping)
    await agent_no_after.run('Hi', conversation=Conversation(conversation_id='conv-no-after'))
    # Saved before request 1 (1), before request 2 (2: resp1 + req2), and at after_run (1: resp2).
    assert [event.entry_count for event in store_no_after.saves] == [1, 2, 1]

    # 3. Both mid-run flags False: single save at after_run
    store_end_only = _SpyStore()
    agent_end_only = Agent(
        _tool_step_model([('ping', {})], 'done'),
        capabilities=[
            ConversationPersistence(
                store_end_only,
                persist_before_model_request=False,
                persist_after_model_request=False,
            )
        ],
    )
    agent_end_only.tool_plain(name='ping')(_ping)
    await agent_end_only.run('Hi', conversation=Conversation(conversation_id='conv-end-only'))
    assert [event.entry_count for event in store_end_only.saves] == [4]

    # 4. persist_on_error=False keeps earlier saves intact and does not write during error teardown.
    store_no_err = _SpyStore()
    agent_no_err = Agent(
        _tool_step_model([('boom', {})], 'never'),
        capabilities=[
            ConversationPersistence(
                store_no_err,
                persist_after_model_request=False,
                persist_on_error=False,
            )
        ],
    )

    @agent_no_err.tool_plain
    def boom() -> str:
        raise RuntimeError('kaboom')

    with pytest.raises(RuntimeError, match='kaboom'):
        await agent_no_err.run('Hi', conversation=Conversation(conversation_id='conv-no-err'))
    # Only the pre-request save ran; response 1 was NOT written in on_run_error because persist_on_error=False.
    assert [event.entry_count for event in store_no_err.saves] == [1]


async def test_scope_static_sync_and_async() -> None:
    # Static scope
    store_static = _SpyStore()
    agent_static = Agent(
        _tool_step_model([('ping', {})], 'done'),
        capabilities=[ConversationPersistence(store_static, scope='tenant-1')],
    )
    agent_static.tool_plain(name='ping')(_ping)
    await agent_static.run('Hi', conversation=Conversation(conversation_id='conv-static'))
    record_static = await store_static.read_record('conv-static')
    assert record_static is not None
    assert record_static.scope == 'tenant-1'

    # Sync callable scope (resolved once per run)
    sync_calls = 0

    def sync_scope(ctx: RunContext[str]) -> str:
        nonlocal sync_calls
        sync_calls += 1
        return f'sync:{ctx.deps}'

    store_sync = _SpyStore()
    agent_sync = Agent(
        _tool_step_model([('ping', {})], 'done'),
        deps_type=str,
        capabilities=[ConversationPersistence(store_sync, scope=sync_scope)],
    )
    agent_sync.tool_plain(name='ping')(_ping)
    await agent_sync.run('Hi', deps='alice', conversation=Conversation(conversation_id='conv-sync-scope'))
    assert sync_calls == 1
    record_sync = await store_sync.read_record('conv-sync-scope')
    assert record_sync is not None
    assert record_sync.scope == 'sync:alice'

    # Async callable scope (resolved once per run)
    async_calls = 0

    async def async_scope(ctx: RunContext[str]) -> str:
        nonlocal async_calls
        async_calls += 1
        return f'async:{ctx.deps}'

    store_async = _SpyStore()
    agent_async = Agent(
        _tool_step_model([('ping', {})], 'done'),
        deps_type=str,
        capabilities=[ConversationPersistence(store_async, scope=async_scope)],
    )
    agent_async.tool_plain(name='ping')(_ping)
    await agent_async.run('Hi', deps='bob', conversation=Conversation(conversation_id='conv-async-scope'))
    assert async_calls == 1
    record_async = await store_async.read_record('conv-async-scope')
    assert record_async is not None
    assert record_async.scope == 'async:bob'


def test_combine_and_serialization_name() -> None:
    assert ConversationPersistence.get_serialization_name() is None

    store_a = InMemoryConversationStore()
    store_b = InMemoryConversationStore()
    cap_a = ConversationPersistence(store_a, scope='s1')
    cap_same = ConversationPersistence(store_a, scope='s1')
    assert ConversationPersistence.combine([cap_a, cap_same]) is cap_a

    disagreeing = ConversationPersistence(
        store_b,
        scope='s2',
        persist_before_model_request=False,
        persist_after_model_request=False,
        persist_on_error=False,
    )
    with pytest.raises(UserError) as exc_info:
        ConversationPersistence.combine([cap_a, disagreeing])
    message = str(exc_info.value)
    for field_name in (
        'store',
        'scope',
        'persist_before_model_request',
        'persist_after_model_request',
        'persist_on_error',
    ):
        assert repr(field_name) in message


@pytest.mark.moves_cache_prefix(reason=COMPACTION_REWRITES_HISTORY)
async def test_process_history_trimming_and_mid_run_rewrite() -> None:
    # 1. Trimming older messages still persists the full untrimmed conversation with zero branches.
    store = _SpyStore()
    trim_calls = 0

    def trim_model(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        nonlocal trim_calls
        del messages, info
        trim_calls += 1
        if trim_calls in (1, 3):
            return ModelResponse(parts=[ToolCallPart('ping', {}, tool_call_id=f'call_{trim_calls}')])
        return ModelResponse(parts=[TextPart('trimmed-ok')])

    def keep_last(msgs: list[ModelMessage]) -> list[ModelMessage]:
        return msgs[-1:]

    agent = Agent(
        FunctionModel(trim_model),
        capabilities=[ConversationPersistence(store), ProcessHistory(keep_last)],
    )
    agent.tool_plain(name='ping')(_ping)

    first = await agent.run('Turn 1', conversation=Conversation(conversation_id='conv-trim'))
    second = await agent.run('Turn 2', conversation=first.conversation)

    loaded = await store.load('conv-trim')
    assert loaded is not None
    assert loaded.messages == second.conversation.messages
    assert len(loaded.messages) == 8
    record = await store.read_record('conv-trim')
    assert record is not None
    assert record.branches == []

    # 2. Replacing an already-saved message mid-run falls back cleanly to store comparison without crashing.
    store_rewrite = _SpyStore()
    replaced_once = False
    rewrite_calls = 0

    def rewrite_model(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        nonlocal rewrite_calls
        del messages, info
        rewrite_calls += 1
        if rewrite_calls == 1:
            return ModelResponse(parts=[ToolCallPart('ping', {}, tool_call_id='call_0')])
        return ModelResponse(parts=[TextPart('rewritten-ok')])

    def rewrite_saved(msgs: list[ModelMessage]) -> list[ModelMessage]:
        nonlocal replaced_once
        if len(msgs) >= 3 and not replaced_once:
            replaced_once = True
            return [ModelRequest.user_text_prompt('Summary of turn'), msgs[-1]]
        return msgs

    agent_rewrite = Agent(
        FunctionModel(rewrite_model),
        capabilities=[ConversationPersistence(store_rewrite), ProcessHistory(rewrite_saved)],
    )
    agent_rewrite.tool_plain(name='ping')(_ping)

    rewritten_result = await agent_rewrite.run('Original', conversation=Conversation(conversation_id='conv-rewrite'))
    loaded_rewrite = await store_rewrite.load('conv-rewrite')
    assert loaded_rewrite is not None
    assert loaded_rewrite.messages == rewritten_result.conversation.messages
    assert loaded_rewrite.revision == rewritten_result.conversation.revision


async def test_windowed_load_and_merged_tail_incremental_persistence() -> None:
    store = _SpyStore()
    call_count = 0

    def window_model(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        nonlocal call_count
        del messages, info
        call_count += 1
        if call_count in (1, 3):
            return ModelResponse(parts=[ToolCallPart('ping', {}, tool_call_id=f'call_{call_count}')])
        return ModelResponse(parts=[TextPart('reply')])

    agent = Agent(FunctionModel(window_model), capabilities=[ConversationPersistence(store)])
    agent.tool_plain(name='ping')(_ping)

    # Seed 4 stored messages.
    first = await agent.run('First', conversation=Conversation(conversation_id='conv-window'))
    assert len(first.all_messages()) == 4

    # Load only the last 2 messages, append an unsaved ModelRequest before running (merged tail), then run.
    windowed = await store.load('conv-window', limit=2)
    assert windowed is not None
    assert len(windowed.messages) == 2
    windowed.messages.append(ModelRequest.user_text_prompt('Queued before run'))

    second = await agent.run('Second', conversation=windowed)
    loaded_full = await store.load('conv-window')
    assert loaded_full is not None
    # All 4 messages from first run + queued unsaved request + 4 messages from second run = 9 messages.
    assert len(loaded_full.messages) == 9
    assert loaded_full.revision == second.conversation.revision
    record = await store.read_record('conv-window')
    assert record is not None
    assert record.branches == []


async def test_deferred_tool_requests_pause_and_resume() -> None:
    store = _SpyStore()
    agent = Agent(
        _tool_step_model([('external_work', {'item': '42'})], 'Completed with deferred result'),
        output_type=[str, DeferredToolRequests],
        capabilities=[ConversationPersistence(store)],
    )

    @agent.tool_plain
    def external_work(item: str) -> str:
        raise CallDeferred(metadata={'item': item})

    paused = await agent.run('Do external work', conversation=Conversation(conversation_id='conv-deferred'))
    assert isinstance(paused.output, DeferredToolRequests)
    loaded_paused = await store.load('conv-deferred')
    assert loaded_paused is not None
    assert loaded_paused.deferred_tool_requests == paused.output
    assert loaded_paused.revision == paused.conversation.revision

    # Resume with DeferredToolResults
    results = DeferredToolResults(calls={'call_0': 'external-result'})
    resumed = await agent.run(None, conversation=loaded_paused, deferred_tool_results=results)
    assert resumed.output == 'Completed with deferred result'
    loaded_resumed = await store.load('conv-deferred')
    assert loaded_resumed is not None
    assert loaded_resumed.deferred_tool_requests is None
    assert loaded_resumed.messages == resumed.all_messages()
    assert loaded_resumed.revision == resumed.conversation.revision

    # Also test pausing via run_stream()
    store_stream = _SpyStore()
    agent_stream = Agent(
        _tool_step_model([('external_work', {'item': '99'})], 'never'),
        output_type=[str, DeferredToolRequests],
        capabilities=[ConversationPersistence(store_stream)],
    )
    agent_stream.tool_plain(external_work)

    async with agent_stream.run_stream('Stream pause', conversation=Conversation(conversation_id='conv-def-stream')) as s:
        stream_output = await s.get_output()
    assert isinstance(stream_output, DeferredToolRequests)
    loaded_stream_paused = await store_stream.load('conv-def-stream')
    assert loaded_stream_paused is not None
    assert loaded_stream_paused.deferred_tool_requests == stream_output
    assert loaded_stream_paused.revision == s.result.conversation.revision


async def test_model_fallback_and_model_retry() -> None:
    # 1. ModelFallback: primary fails on attempt 1, fallback succeeds on attempt 2 -> only 1 pre-model save.
    store_fb = _SpyStore()

    def failing_primary(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        del messages, info
        raise ModelHTTPError(status_code=503, model_name='primary')

    agent_fb = Agent(
        FunctionModel(failing_primary),
        capabilities=[
            ConversationPersistence(store_fb),
            ModelFallback(TestModel(custom_output_text='fallback-ok')),
        ],
    )
    res_fb = await agent_fb.run('Hello', conversation=Conversation(conversation_id='conv-fallback'))
    assert res_fb.output == 'fallback-ok'
    # Exactly 2 saves: pre-request (attempt 1 only) + post-response (fallback's accepted response).
    assert [event.entry_count for event in store_fb.saves] == [1, 1]

    # 2. ModelRetry from a flaky tool persists retry feedback and recovery cleanly.
    store_retry = _SpyStore()
    attempts = 0
    agent_retry = Agent(
        _tool_step_model([('flaky', {}), ('flaky', {})], 'retried-ok'),
        capabilities=[ConversationPersistence(store_retry)],
    )

    @agent_retry.tool_plain
    def flaky() -> str:
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            raise ModelRetry('try again')
        return 'succeeded'

    res_retry = await agent_retry.run('Go', conversation=Conversation(conversation_id='conv-retry'))
    assert res_retry.output == 'retried-ok'
    loaded_retry = await store_retry.load('conv-retry')
    assert loaded_retry is not None
    assert loaded_retry.messages == res_retry.all_messages()
    record_retry = await store_retry.read_record('conv-retry')
    assert record_retry is not None
    assert record_retry.branches == []


async def test_parallel_and_nested_runs_are_isolated() -> None:
    store = _SpyStore()
    sub_agent = Agent(TestModel(custom_output_text='sub-answer'), capabilities=[ConversationPersistence(store, scope='sub')])

    async def slow_model(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        del info
        await anyio.sleep(0)
        if sum(isinstance(m, ModelResponse) for m in messages) == 0:
            return ModelResponse(parts=[ToolCallPart('delegate', {}, tool_call_id='call_0')])
        return ModelResponse(parts=[TextPart('outer-done')])

    outer_agent = Agent(
        FunctionModel(slow_model),
        deps_type=str,
        capabilities=[ConversationPersistence(store, scope=lambda ctx: f'outer:{ctx.deps}')],
    )

    @outer_agent.tool
    async def delegate(ctx: RunContext[str]) -> str:
        sub_result = await sub_agent.run(
            f'sub for {ctx.deps}',
            conversation=Conversation(conversation_id=f'sub-{ctx.deps}'),
        )
        return sub_result.output

    res_a, res_b = await asyncio.gather(
        outer_agent.run('Task A', deps='a', conversation=Conversation(conversation_id='outer-a')),
        outer_agent.run('Task B', deps='b', conversation=Conversation(conversation_id='outer-b')),
    )

    for cid, expected_scope, expected_result in (
        ('outer-a', 'outer:a', res_a),
        ('outer-b', 'outer:b', res_b),
    ):
        loaded = await store.load(cid)
        assert loaded is not None
        assert loaded.messages == expected_result.all_messages()
        assert loaded.revision == expected_result.conversation.revision
        record = await store.read_record(cid)
        assert record is not None
        assert record.scope == expected_scope

    for sub_cid in ('sub-a', 'sub-b'):
        sub_loaded = await store.load(sub_cid)
        assert sub_loaded is not None
        assert len(sub_loaded.messages) == 2


async def test_compact_history_does_not_persist_to_store() -> None:
    from pydantic_ai.capabilities import CompactionRequest, CompactionResult
    from pydantic_ai.messages import CompactionPart

    store = _SpyStore()

    @dataclass
    class _StubCompactor(AbstractCapability[Any]):
        async def compact_history(self, ctx: RunContext[Any], request: CompactionRequest) -> CompactionResult | None:
            del ctx
            part = CompactionPart(content='summary')
            return CompactionResult(
                messages=[ModelRequest(parts=[part]), request.messages[-1]],
                part=part,
                handler='stub',
            )

    agent = Agent(TestModel(), capabilities=[ConversationPersistence(store), _StubCompactor()])
    history: list[ModelMessage] = [
        ModelRequest(parts=[UserPromptPart('one')]),
        ModelResponse(parts=[TextPart('two')]),
    ]
    await agent.compact_history(history)
    assert store.saves == []


async def test_durable_retry_idempotency_and_real_conflict() -> None:
    """Unit test for `_persist_conversation` durable at-least-once retry handling."""
    store = _SpyStore()
    cap = ConversationPersistence(store)
    msg1 = ModelRequest.user_text_prompt('step 1')
    msg2 = ModelResponse(parts=[TextPart('answer 1')])
    ctx = RunContext(deps=None, model=TestModel(), usage=RunUsage())

    # Initial save commits rev1.
    conv1 = Conversation(conversation_id='conv-durable', messages=[msg1], usage=RunUsage(requests=1))
    rev1 = await cap._persist_conversation(ctx, conversation=conv1, scope='s', allow_replay_match=True)  # pyright: ignore[reportPrivateUsage]

    # Simulate at-least-once durable retry of the exact same save (stale revision=None): returns rev1 cleanly.
    retry_conv1 = Conversation(conversation_id='conv-durable', messages=[msg1], usage=RunUsage(requests=1))
    assert (
        await cap._persist_conversation(ctx, conversation=retry_conv1, scope='s', allow_replay_match=True) == rev1  # pyright: ignore[reportPrivateUsage]
    )

    # Second save commits rev2; retry of windowed copy also matches and returns rev2.
    conv2 = Conversation(conversation_id='conv-durable', messages=[msg1, msg2], usage=RunUsage(requests=1), revision=rev1)
    rev2 = await cap._persist_conversation(ctx, conversation=conv2, scope='s', allow_replay_match=True)  # pyright: ignore[reportPrivateUsage]
    windowed_retry = Conversation(conversation_id='conv-durable', messages=[msg2], usage=RunUsage(requests=1), revision=rev1)
    assert (
        await cap._persist_conversation(ctx, conversation=windowed_retry, scope='s', allow_replay_match=True) == rev2  # pyright: ignore[reportPrivateUsage]
    )

    # Empty conversation durable retry matches empty stored conversation.
    empty_conv = Conversation(conversation_id='conv-durable-empty')
    rev_empty = await cap._persist_conversation(ctx, conversation=empty_conv, scope=None, allow_replay_match=True)  # pyright: ignore[reportPrivateUsage]
    assert (
        await cap._persist_conversation(  # pyright: ignore[reportPrivateUsage]
            ctx, conversation=Conversation(conversation_id='conv-durable-empty'), scope=None, allow_replay_match=True
        )
        == rev_empty
    )

    # Real conflict in durable context (different usage or different messages) still raises.
    diff_usage = Conversation(conversation_id='conv-durable', messages=[msg1, msg2], usage=RunUsage(requests=99), revision=rev1)
    with pytest.raises(ConversationConflict):
        await cap._persist_conversation(ctx, conversation=diff_usage, scope='s', allow_replay_match=True)  # pyright: ignore[reportPrivateUsage]

    diff_msg = Conversation(
        conversation_id='conv-durable',
        messages=[msg1, ModelResponse(parts=[TextPart('different')])],
        usage=RunUsage(requests=1),
        revision=rev1,
    )
    with pytest.raises(ConversationConflict):
        await cap._persist_conversation(ctx, conversation=diff_msg, scope='s', allow_replay_match=True)  # pyright: ignore[reportPrivateUsage]

    # In a plain non-durable run (allow_replay_match=False), ConversationConflict always re-raises immediately.
    with pytest.raises(ConversationConflict):
        await cap._persist_conversation(ctx, conversation=retry_conv1, scope='s', allow_replay_match=False)  # pyright: ignore[reportPrivateUsage]


async def test_live_run_conversation_scope_and_out_of_scope_hooks() -> None:
    """Unit test for defensive out-of-scope guards on `current_live_run_conversation` and capability hooks."""
    assert current_live_run_conversation() is None
    assert current_live_run_conversation('missing-run-id') is None

    store = _SpyStore()
    cap = ConversationPersistence(store)
    ctx = RunContext(deps=None, model=TestModel(), usage=RunUsage(), run_id='outside-run')
    await cap.before_run(ctx)
    await cap._save_live(ctx)  # pyright: ignore[reportPrivateUsage]
    assert store.saves == []

    # Check mismatched run_id inside a real run.
    checked_mismatch: list[bool] = []
    hooks = Hooks[Any]()

    @hooks.on.before_run
    async def check_mismatch(run_ctx: RunContext[Any]) -> None:
        checked_mismatch.append(current_live_run_conversation('wrong-run-id') is None)
        checked_mismatch.append(current_live_run_conversation(run_ctx.run_id) is not None)

    await Agent(TestModel(), capabilities=[hooks]).run('Hi')
    assert checked_mismatch == [True, True]

    # A closed LiveRunConversation handle (e.g. captured by a copied ContextVar) reports None and is ignored.
    from pydantic_ai._run_conversation import LiveRunConversation, _live_run_conversation  # pyright: ignore[reportPrivateUsage]

    closed_handle = LiveRunConversation(_state=None, _deps=None)
    token = _live_run_conversation.set(closed_handle)
    try:
        assert closed_handle.run_id is None
        assert closed_handle.compaction_only is False
        assert current_live_run_conversation() is None
    finally:
        _live_run_conversation.reset(token)


async def test_conversation_persistence_releases_deps_without_gc() -> None:
    import gc
    import weakref

    class _Deps:
        pass

    store = _SpyStore()
    agent = Agent(TestModel(), deps_type=_Deps, capabilities=[ConversationPersistence(store)])
    gc.collect()
    gc.disable()
    try:
        deps = _Deps()
        ref = weakref.ref(deps)
        result = await agent.run('Hi', deps=deps, infer_name=False)
        del deps, result
        assert ref() is None
    finally:
        gc.enable()
