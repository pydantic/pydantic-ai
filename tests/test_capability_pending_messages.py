"""Tests for the capability pending-message queue.

Split out of `test_capabilities.py` per #7304.
"""

from __future__ import annotations

import copy
import pickle
import threading
from collections.abc import AsyncIterable, AsyncIterator, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, replace
from datetime import UTC, datetime
from typing import Any, cast
from uuid import UUID

import anyio
import pytest
from pydantic import BaseModel, TypeAdapter

from pydantic_ai import _agent_graph, capture_run_messages
from pydantic_ai._enqueue import EnqueueGuard, PendingMessage, PendingMessagePriority, PendingMessageQueue
from pydantic_ai._run_context import RunContext
from pydantic_ai._run_durability import RunDurability
from pydantic_ai.agent import Agent
from pydantic_ai.capabilities import (
    ProcessHistory,
    ToolSearch,
    WrapModelRequestHandler,
    on_event,
)
from pydantic_ai.capabilities.abstract import (
    AbstractCapability,
    AgentNode,
    CapabilityOrdering,
    NodeResult,
)
from pydantic_ai.exceptions import (
    ApprovalRequired,
    ModelRetry,
    UserError,
)
from pydantic_ai.messages import (
    AgentStreamEvent,
    CapabilityEvent,
    CapabilitySource,
    DataCapabilityPart,
    EnqueuedMessagesEvent,
    ImageUrl,
    InstructionCapabilityPart,
    InstructionPart,
    ModelMessage,
    ModelMessagesTypeAdapter,
    ModelRequest,
    ModelRequestPart,
    ModelResponse,
    ModelResponseStreamEvent,
    OperatorSource,
    PartStartEvent,
    RetryFeedbackPart,
    RetryInfo,
    SystemPromptPart,
    TextPart,
    ToolAvailabilityDeltaPart,
    ToolCallPart,
    ToolReturnPart,
    UserPromptPart,
    _clean_message_history,  # pyright: ignore[reportPrivateUsage]
)
from pydantic_ai.models import (
    ModelRequestContext,
)
from pydantic_ai.models.function import AgentInfo, DeltaToolCall, DeltaToolCalls, FunctionModel
from pydantic_ai.models.test import TestModel
from pydantic_ai.output import PendingModelResponse
from pydantic_ai.result import AgentStream
from pydantic_ai.run import AgentRun, AgentRunResult, AgentRunResultEvent
from pydantic_ai.tools import DeferredToolRequests
from pydantic_ai.usage import RequestUsage, RunUsage
from pydantic_graph import End
from tests.function_model_prefix import INSTRUCTIONS_CHANGE_MID_RUN
from tests.models.conftest import json_objects

from ._inline_snapshot import snapshot
from .conftest import IsDatetime, IsSameStr, IsStr, RequestCapture, iter_message_parts, try_import

with try_import() as anthropic_imports_successful:
    from pydantic_ai.models.anthropic import AnthropicModel
    from pydantic_ai.providers.anthropic import AnthropicProvider

_SEARCH_TOOLS_NAME = ToolSearch.function_tool_name

pytestmark = []


_ENQUEUED_REQUEST_INSTRUCTIONS = 'an enqueued `ModelRequest` carries instructions of its own'


# ===== Pending Message Queue Tests =====


def test_pending_message_queue_state_and_copy_round_trip():
    pending = PendingMessage(messages=[ModelRequest(parts=[UserPromptPart(content='queued')])])
    state = _agent_graph.GraphAgentState(pending_messages=[pending])
    adapter = TypeAdapter(_agent_graph.GraphAgentState)

    queues = [
        state.pending_messages,
        adapter.validate_python(adapter.dump_python(state)).pending_messages,
        copy.deepcopy(state.pending_messages),
        pickle.loads(pickle.dumps(state.pending_messages)),
    ]

    for queue in queues:
        assert isinstance(queue, PendingMessageQueue)
        assert queue == [pending]


@pytest.mark.parametrize(
    'held_at_start',
    [None, [UserPromptPart(content='held')], []],
    ids=['not-read-yet', 'none-matched-yet', 'all-matched'],
)
def test_pickling_a_queue_keeps_its_held_parts(held_at_start: list[ModelRequestPart] | None):
    """A run resumed at a step boundary doesn't match a held copy again that a copy matched before it.

    Not a VCR test: this pins how a queue serializes its held parts, which no provider exchange observes. A queue whose
    held parts were all matched keeps the empty list rather than `None`, which would read the history again.
    """
    queue = PendingMessageQueue(held_at_start=held_at_start)
    for restored in (pickle.loads(pickle.dumps(queue)), copy.deepcopy(queue)):
        assert restored._held_at_start == held_at_start  # pyright: ignore[reportPrivateUsage]
        assert (restored._held_at_start is None) == (held_at_start is None)  # pyright: ignore[reportPrivateUsage]


@pytest.mark.parametrize('at_end', [False, True], ids=['between-nodes', 'run-ending'])
def test_sync_enqueue_does_not_race_pending_message_drain(at_end: bool):
    """A worker enqueue either survives a mid-run drain or is rejected at run end."""
    drain_started = threading.Event()
    enqueue_started = threading.Event()
    release_drain = threading.Event()

    class BlockingQueue(PendingMessageQueue):
        def append(self, pending: PendingMessage) -> None:
            enqueue_started.set()
            super().append(pending)

        def _pop_priority(self, priority: PendingMessagePriority) -> list[PendingMessage]:
            if priority == 'asap' and not drain_started.is_set():
                drain_started.set()
                assert release_drain.wait(timeout=5)
            return super()._pop_priority(priority)

    queue = BlockingQueue()
    ctx = RunContext(
        deps=None,
        model=TestModel(),
        usage=RunUsage(),
        pending_messages=queue,
    )

    drain = queue.drain_at_end if at_end else lambda: queue.pop_priority('asap')
    with ThreadPoolExecutor(max_workers=2) as executor:
        drain_future = executor.submit(drain)
        assert drain_started.wait(timeout=5)
        enqueue_future = executor.submit(ctx.enqueue, 'from sync tool')
        assert enqueue_started.wait(timeout=5)
        assert not enqueue_future.done()
        release_drain.set()
        drain_future.result(timeout=5)
        if at_end:
            with pytest.raises(UserError, match='run has ended'):
                enqueue_future.result(timeout=5)
        else:
            enqueue_future.result(timeout=5)

    assert len(queue) == (0 if at_end else 1)


@pytest.mark.parametrize('finish_run', [False, True], ids=['early-exit', 'finished'])
async def test_agent_run_enqueue_after_run_ends_raises(finish_run: bool):
    agent = Agent(TestModel())

    async with agent.iter('hello') as agent_run:
        if finish_run:
            async for _ in agent_run:
                pass

    with pytest.raises(UserError, match='run has ended'):
        agent_run.enqueue('too late')


@pytest.mark.parametrize('hook_redirects', [True, False], ids=['hook-redirects', 'drain-redirects'])
async def test_outermost_hook_can_enqueue_on_end(hook_redirects: bool):
    """The final drain runs after every hook, so an outermost hook can still enqueue on `End`."""

    class RedirectCapability(AbstractCapability[object]):
        enqueued = False

        def get_ordering(self) -> CapabilityOrdering:
            return CapabilityOrdering(position='outermost', wraps=[AbstractCapability])

        async def after_node_run(
            self, ctx: RunContext[object], *, node: AgentNode[object], result: NodeResult[object]
        ) -> NodeResult[object]:
            if isinstance(result, End) and not self.enqueued:
                self.enqueued = True
                ctx.enqueue('after redirect')
                if hook_redirects:
                    return _agent_graph.ModelRequestNode(
                        request=ModelRequest(parts=[UserPromptPart(content='redirect')])
                    )
            return result

    agent = Agent(TestModel(), capabilities=[RedirectCapability()])
    result = await agent.run('hello')

    assert any(
        isinstance(part, UserPromptPart) and part.content == 'after redirect'
        for message in result.all_messages()
        if isinstance(message, ModelRequest)
        for part in message.parts
    )


async def test_enqueue_asap_message_from_tool():
    """`'asap'` messages enqueued from a tool land right after its `ToolReturnPart`, in the same request."""

    def model_fn(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        if any(isinstance(msg, ModelResponse) for msg in messages):
            return ModelResponse(
                parts=[TextPart(content='done')],
                usage=RequestUsage(input_tokens=10, output_tokens=5),
            )
        return ModelResponse(
            parts=[ToolCallPart(tool_name='inject_msg', args='{}')],
            usage=RequestUsage(input_tokens=10, output_tokens=5),
        )

    agent = Agent(FunctionModel(model_fn))

    @agent.tool
    def inject_msg(ctx: RunContext[object]) -> str:
        ctx.enqueue('Injected asap message')
        return 'ok'

    result = await agent.run('Hello')
    assert result.output == 'done'
    assert result.all_messages() == snapshot(
        [
            ModelRequest(
                parts=[UserPromptPart(content='Hello', timestamp=IsDatetime())],
                timestamp=IsDatetime(),
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
            ModelResponse(
                parts=[ToolCallPart(tool_name='inject_msg', args='{}', tool_call_id=IsStr())],
                usage=RequestUsage(input_tokens=10, output_tokens=5),
                model_name='function:model_fn:',
                model_id='function:function:model_fn:',
                timestamp=IsDatetime(),
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
            ModelRequest(
                parts=[
                    ToolReturnPart(
                        tool_name='inject_msg',
                        content='ok',
                        tool_call_id=IsStr(),
                        timestamp=IsDatetime(),
                    ),
                    UserPromptPart(content='Injected asap message', timestamp=IsDatetime()),
                ],
                timestamp=IsDatetime(),
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
            ModelResponse(
                parts=[TextPart(content='done')],
                usage=RequestUsage(input_tokens=10, output_tokens=5),
                model_name='function:model_fn:',
                model_id='function:function:model_fn:',
                timestamp=IsDatetime(),
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
        ]
    )


async def test_enqueue_asap_delivery_event_from_tool():
    """An `EnqueuedMessagesEvent` is emitted when an `'asap'` message is delivered, before the next model response."""
    events: list[AgentStreamEvent] = []
    enqueue_id: str | None = None

    async def stream_fn(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[str | DeltaToolCalls]:
        if any(isinstance(msg, ModelResponse) for msg in messages):
            yield 'done'
            return
        yield {0: DeltaToolCall(name='inject_msg', json_args='{}')}

    agent = Agent(FunctionModel(stream_function=stream_fn))

    @agent.tool
    def inject_msg(ctx: RunContext[Any]) -> str:
        nonlocal enqueue_id
        enqueue_id = ctx.enqueue('Injected asap message')
        return 'ok'

    async def event_stream_handler(_: RunContext[Any], stream: AsyncIterable[AgentStreamEvent]) -> None:
        async for event in stream:
            events.append(event)

    result = await agent.run('Hello', event_stream_handler=event_stream_handler)

    assert enqueue_id is not None
    delivery_events = [event for event in events if isinstance(event, EnqueuedMessagesEvent)]
    tool_request = result.all_messages()[2]
    assert isinstance(tool_request, ModelRequest)
    assert delivery_events == [
        EnqueuedMessagesEvent(
            enqueue_id=enqueue_id,
            messages=(
                ModelRequest(
                    parts=[tool_request.parts[1]],
                    timestamp=IsDatetime(),
                    run_id=IsStr(),
                    conversation_id=IsStr(),
                ),
            ),
            parts=(tool_request.parts[1],),
        )
    ]
    # `parts` are the very objects in history; `messages` holds them in a request of their own.
    assert delivery_events[0].parts[0] is tool_request.parts[1]
    assert delivery_events[0].messages[0] not in result.all_messages()
    # The delivery event precedes the model response that can depend on the delivered message.
    delivery_index = events.index(delivery_events[0])
    done_index = next(
        i
        for i, event in enumerate(events)
        if isinstance(event, PartStartEvent) and isinstance(event.part, TextPart) and event.part.content == 'done'
    )
    assert delivery_index < done_index


async def test_enqueue_when_idle_delivery_event_during_iter_streaming():
    """A `'when_idle'` delivery surfaces as an `EnqueuedMessagesEvent` during `agent.iter` streaming."""
    call_count = 0

    async def stream_fn(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[str]:
        nonlocal call_count
        call_count += 1
        yield f'response {call_count}'

    agent = Agent(FunctionModel(stream_function=stream_fn))
    events: list[AgentStreamEvent] = []

    async with agent.iter('Hello') as agent_run:
        enqueue_id = agent_run.enqueue('External follow-up', priority='when_idle')
        # Drive with `next()` (not bare `async for`) so `when_idle` messages drain, while
        # streaming each model-request node to observe its events.
        node = agent_run.next_node
        while not isinstance(node, End):
            if Agent.is_model_request_node(node):
                async with node.stream(agent_run.ctx) as stream:
                    async for event in stream:
                        events.append(event)
            node = await agent_run.next(node)

    assert enqueue_id is not None
    assert agent_run.result is not None
    delivery_events = [event for event in events if isinstance(event, EnqueuedMessagesEvent)]
    assert delivery_events == [
        EnqueuedMessagesEvent(enqueue_id=enqueue_id, messages=(agent_run.result.all_messages()[2],))
    ]
    delivery_index = events.index(delivery_events[0])
    response_2_index = next(
        i
        for i, event in enumerate(events)
        if isinstance(event, PartStartEvent) and isinstance(event.part, TextPart) and event.part.content == 'response 2'
    )
    assert delivery_index < response_2_index


async def test_multiple_enqueue_delivery_events_keep_order():
    """Multiple `enqueue` calls each emit one `EnqueuedMessagesEvent`, in enqueue order, via `run_stream_events`."""
    enqueue_ids: list[str] = []

    async def stream_fn(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[str | DeltaToolCalls]:
        if any(isinstance(msg, ModelResponse) for msg in messages):
            yield 'done'
            return
        yield {0: DeltaToolCall(name='inject_msgs', json_args='{}')}

    agent = Agent(FunctionModel(stream_function=stream_fn))

    @agent.tool
    def inject_msgs(ctx: RunContext[Any]) -> str:
        first = ctx.enqueue('First injected message')
        second = ctx.enqueue('Second injected message')
        assert first is not None and second is not None
        enqueue_ids.extend([first, second])
        return 'ok'

    delivery_events: list[EnqueuedMessagesEvent] = []
    result: AgentRunResult[Any] | None = None
    async with agent.run_stream_events('Hello') as stream:
        async for event in stream:
            if isinstance(event, EnqueuedMessagesEvent):
                delivery_events.append(event)
            elif isinstance(event, AgentRunResultEvent):
                result = event.result

    assert result is not None
    tool_request = result.all_messages()[2]
    assert isinstance(tool_request, ModelRequest)
    assert delivery_events == [
        EnqueuedMessagesEvent(
            enqueue_id=enqueue_ids[0],
            messages=(
                ModelRequest(
                    parts=[tool_request.parts[1]],
                    timestamp=IsDatetime(),
                    run_id=IsStr(),
                    conversation_id=IsStr(),
                ),
            ),
            parts=(tool_request.parts[1],),
        ),
        EnqueuedMessagesEvent(
            enqueue_id=enqueue_ids[1],
            messages=(
                ModelRequest(
                    parts=[tool_request.parts[2]],
                    timestamp=IsDatetime(),
                    run_id=IsStr(),
                    conversation_id=IsStr(),
                ),
            ),
            parts=(tool_request.parts[2],),
        ),
    ]


async def test_enqueue_delivery_event_survives_history_processor_rebuild():
    """The delivery event still matches final history when a history processor rebuilds message objects."""
    events: list[AgentStreamEvent] = []
    enqueue_id: str | None = None

    async def stream_fn(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[str | DeltaToolCalls]:
        if any(isinstance(msg, ModelResponse) for msg in messages):
            yield 'done'
            return
        yield {0: DeltaToolCall(name='inject_msg', json_args='{}')}

    def rebuild_messages(messages: list[ModelMessage]) -> list[ModelMessage]:
        # Round-trip through JSON so every message is a fresh, equal-but-not-identical object.
        return ModelMessagesTypeAdapter.validate_json(ModelMessagesTypeAdapter.dump_json(messages))

    agent = Agent(FunctionModel(stream_function=stream_fn), capabilities=[ProcessHistory(rebuild_messages)])

    @agent.tool
    def inject_msg(ctx: RunContext[Any]) -> str:
        nonlocal enqueue_id
        enqueue_id = ctx.enqueue('Injected asap message')
        return 'ok'

    async def event_stream_handler(_: RunContext[Any], stream: AsyncIterable[AgentStreamEvent]) -> None:
        async for event in stream:
            events.append(event)

    result = await agent.run('Hello', event_stream_handler=event_stream_handler)

    assert enqueue_id is not None
    delivery_events = [event for event in events if isinstance(event, EnqueuedMessagesEvent)]
    tool_request = result.all_messages()[2]
    assert isinstance(tool_request, ModelRequest)
    assert delivery_events == [
        EnqueuedMessagesEvent(
            enqueue_id=enqueue_id,
            messages=(
                ModelRequest(
                    parts=[tool_request.parts[1]],
                    timestamp=IsDatetime(),
                    run_id=IsStr(),
                    conversation_id=IsStr(),
                ),
            ),
            parts=(tool_request.parts[1],),
        )
    ]


async def test_empty_enqueue_emits_no_delivery_event():
    """An empty `enqueue()` call delivers nothing and emits no `EnqueuedMessagesEvent`."""

    async def stream_fn(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[str | DeltaToolCalls]:
        if any(isinstance(msg, ModelResponse) for msg in messages):
            yield 'done'
            return
        yield {0: DeltaToolCall(name='noop_enqueue', json_args='{}')}

    agent = Agent(FunctionModel(stream_function=stream_fn))

    @agent.tool
    def noop_enqueue(ctx: RunContext[Any]) -> str:
        assert ctx.enqueue() is None
        return 'ok'

    events: list[AgentStreamEvent] = []

    async def event_stream_handler(_: RunContext[Any], stream: AsyncIterable[AgentStreamEvent]) -> None:
        async for event in stream:
            events.append(event)

    await agent.run('Hello', event_stream_handler=event_stream_handler)

    assert [event for event in events if isinstance(event, EnqueuedMessagesEvent)] == []


def test_enqueued_messages_event_serialization_roundtrip():
    """`EnqueuedMessagesEvent` round-trips through the `AgentStreamEvent` union as JSON.

    Durable execution (e.g. Temporal's per-event `event_stream_handler` wrapping) serializes
    events to JSON across the activity boundary, so JSON mode is the actual constraint.
    """
    event = EnqueuedMessagesEvent(
        enqueue_id='enq-1',
        messages=(ModelRequest(parts=[UserPromptPart(content='hi')]),),
    )
    adapter = TypeAdapter[AgentStreamEvent](AgentStreamEvent)
    dumped = adapter.dump_python(event)
    assert dumped['event_kind'] == 'enqueued_messages'
    assert adapter.validate_python(dumped) == event
    assert adapter.validate_json(adapter.dump_json(event)) == event


def test_pending_message_positional_construction_keeps_priority_second():
    """`PendingMessage(messages, priority)` positional construction still sets `priority`.

    Guards the field order: `enqueue_id` (which has a generated default) must stay after
    `priority`, or positional callers would silently assign their priority to `enqueue_id`.
    """
    pending = PendingMessage([ModelRequest(parts=[UserPromptPart(content='hi')])], 'when_idle')
    assert pending.priority == 'when_idle'
    assert pending.enqueue_id != 'when_idle'
    assert UUID(pending.enqueue_id).version == 7


async def test_single_enqueue_with_multiple_messages_emits_one_event():
    """One `enqueue` call carrying multiple messages emits a single event with all delivered messages."""
    events: list[AgentStreamEvent] = []
    enqueue_id: str | None = None

    async def stream_fn(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[str | DeltaToolCalls]:
        if any(isinstance(msg, ModelResponse) for msg in messages):
            yield 'done'
            return
        yield {0: DeltaToolCall(name='inject_exchange', json_args='{}')}

    agent = Agent(FunctionModel(stream_function=stream_fn))

    @agent.tool
    def inject_exchange(ctx: RunContext[Any]) -> str:
        nonlocal enqueue_id
        # A synthetic prior turn (a complete response) followed by a fresh user request:
        # one enqueue call, two delivered messages.
        enqueue_id = ctx.enqueue(
            ModelResponse(parts=[TextPart(content='synthetic recap')]),
            'Follow up on the recap',
        )
        return 'ok'

    async def event_stream_handler(_: RunContext[Any], stream: AsyncIterable[AgentStreamEvent]) -> None:
        async for event in stream:
            events.append(event)

    result = await agent.run('Hello', event_stream_handler=event_stream_handler)

    assert enqueue_id is not None
    delivery_events = [event for event in events if isinstance(event, EnqueuedMessagesEvent)]
    assert delivery_events == [EnqueuedMessagesEvent(enqueue_id=enqueue_id, messages=tuple(result.all_messages()[3:5]))]
    assert isinstance(delivery_events[0].messages[0], ModelResponse)
    assert isinstance(delivery_events[0].messages[1], ModelRequest)


async def test_enqueue_delivery_event_via_run_stream():
    """The delivery event surfaces through `agent.run_stream`'s `event_stream_handler`."""
    events: list[AgentStreamEvent] = []
    enqueue_id: str | None = None

    async def stream_fn(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[str | DeltaToolCalls]:
        if any(isinstance(msg, ModelResponse) for msg in messages):
            yield 'done'
            return
        yield {0: DeltaToolCall(name='inject_msg', json_args='{}')}

    agent = Agent(FunctionModel(stream_function=stream_fn))

    @agent.tool
    def inject_msg(ctx: RunContext[Any]) -> str:
        nonlocal enqueue_id
        enqueue_id = ctx.enqueue('Injected asap message')
        return 'ok'

    async def event_stream_handler(_: RunContext[Any], stream: AsyncIterable[AgentStreamEvent]) -> None:
        async for event in stream:
            events.append(event)

    async with agent.run_stream('Hello', event_stream_handler=event_stream_handler) as result:
        output = await result.get_output()

    assert output == 'done'
    assert enqueue_id is not None
    delivery_events = [event for event in events if isinstance(event, EnqueuedMessagesEvent)]
    tool_request = result.all_messages()[2]
    assert isinstance(tool_request, ModelRequest)
    assert delivery_events == [
        EnqueuedMessagesEvent(
            enqueue_id=enqueue_id,
            messages=(
                ModelRequest(
                    parts=[tool_request.parts[1]],
                    timestamp=IsDatetime(),
                    run_id=IsStr(),
                    conversation_id=IsStr(),
                ),
            ),
            parts=(tool_request.parts[1],),
        )
    ]


def _queued_before_or_while_text_streams_agent(
    *, while_streaming: bool
) -> tuple[Agent[None, str], list[RunContext[None]], list[list[str]]]:
    """An agent whose tool queues `'QUEUED'` before the model answers with text.

    With `while_streaming`, the tool keeps its context, and the model queues the message through it as the text
    streams instead. The model answers `'final'` once it has seen the message.
    """
    contexts: list[RunContext[None]] = []
    prompts_seen: list[list[str]] = []

    async def stream_fn(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[str | DeltaToolCalls]:
        prompts = [
            part.content
            for message in messages
            if isinstance(message, ModelRequest)
            for part in message.parts
            if isinstance(part, UserPromptPart) and isinstance(part.content, str)
        ]
        prompts_seen.append(prompts)
        if 'QUEUED' in prompts:
            yield 'final'
        elif any(isinstance(message, ModelResponse) for message in messages):
            yield 'part1 '
            if while_streaming:
                contexts[0].enqueue('QUEUED')
            yield 'part2'
        else:
            yield {0: DeltaToolCall(name='note', json_args='{}', tool_call_id='call-note')}

    agent = Agent(FunctionModel(stream_function=stream_fn), deps_type=type(None))

    @agent.tool
    def note(ctx: RunContext[None]) -> str:
        contexts.append(ctx)
        if not while_streaming:
            ctx.enqueue('QUEUED', priority='when_idle')
        return 'noted'

    return agent, contexts, prompts_seen


def _drain_work_queues_after_text_agent() -> tuple[Agent[None, str], list[RunContext[None]]]:
    """An agent whose tool starts `'drain'` work that queues `'WORK DONE'` once the model's text answer has started."""
    contexts: list[RunContext[None]] = []
    release = anyio.Event()

    async def stream_fn(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[str | DeltaToolCalls]:
        if any(isinstance(message, ModelResponse) for message in messages):
            yield 'part1 '
            release.set()
            yield 'part2'
        else:
            yield {0: DeltaToolCall(name='start_work', json_args='{}', tool_call_id='call-work')}

    agent = Agent(FunctionModel(stream_function=stream_fn), deps_type=type(None))

    @agent.tool
    async def start_work(ctx: RunContext[None]) -> str:
        contexts.append(ctx)

        async def work() -> None:
            await release.wait()
            ctx.enqueue('WORK DONE')

        ctx.in_flight.start(work, kind='test', name='work', id='work')
        return 'started'

    return agent, contexts


class _Answer(BaseModel):
    value: int


def _queued_after_output_tool_agent() -> tuple[Agent[None, _Answer], list[RunContext[None]]]:
    """An agent whose model queues `'FIRST'` and `'SECOND'` once its output tool call has started streaming."""
    contexts: list[RunContext[None]] = []

    async def stream_fn(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[DeltaToolCalls]:
        if not any(isinstance(message, ModelResponse) for message in messages):
            yield {0: DeltaToolCall(name='note', json_args='{}', tool_call_id='call-note')}
            return
        output_tool = info.output_tools[0].name
        yield {0: DeltaToolCall(name=output_tool, json_args='{"value": ', tool_call_id='call-output')}
        contexts[0].enqueue('FIRST')
        contexts[0].enqueue('SECOND')
        yield {0: DeltaToolCall(json_args='1}')}

    agent = Agent(FunctionModel(stream_function=stream_fn), deps_type=type(None), output_type=_Answer)

    @agent.tool
    def note(ctx: RunContext[None]) -> str:
        contexts.append(ctx)
        return 'noted'

    return agent, contexts


async def test_run_stream_text_output_with_content_queued_goes_on_to_deliver_it():
    """`run_stream()` doesn't commit a text output while content is queued, so the content reaches the model.

    As in `run()`, the text ends the model's turn, the end-of-run drain sends the queued content in another request,
    and the answer to that one is the output the caller streams.

    A `FunctionModel` test, not VCR: the claim is when queued content is sent relative to the streamed text, which a
    recording of the requests can't pin.
    """
    agent, contexts, prompts_seen = _queued_before_or_while_text_streams_agent(while_streaming=False)
    events: list[AgentStreamEvent] = []

    async def handler(_: RunContext[None], stream: AsyncIterable[AgentStreamEvent]) -> None:
        events.extend([event async for event in stream])

    async with agent.run_stream('Hello', event_stream_handler=handler) as result:
        assert [text async for text in result.stream_text(debounce_by=None)] == ['final']
        assert await result.get_output() == 'final'

    assert prompts_seen == [['Hello'], ['Hello'], ['Hello', 'QUEUED']]
    assert result.all_messages() == snapshot(
        [
            ModelRequest(
                parts=[UserPromptPart(content='Hello', timestamp=IsDatetime())],
                timestamp=IsDatetime(),
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
            ModelResponse(
                parts=[ToolCallPart(tool_name='note', args='{}', tool_call_id='call-note')],
                usage=RequestUsage(input_tokens=50, output_tokens=1),
                model_name='function::stream_fn',
                model_id='function:function::stream_fn',
                timestamp=IsDatetime(),
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
            ModelRequest(
                parts=[
                    ToolReturnPart(tool_name='note', content='noted', tool_call_id='call-note', timestamp=IsDatetime()),
                ],
                timestamp=IsDatetime(),
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
            ModelResponse(
                parts=[TextPart(content='part1 part2')],
                usage=RequestUsage(input_tokens=50, output_tokens=2),
                model_name='function::stream_fn',
                model_id='function:function::stream_fn',
                timestamp=IsDatetime(),
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
            ModelRequest(
                parts=[UserPromptPart(content='QUEUED', timestamp=IsDatetime())],
                timestamp=IsDatetime(),
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
            ModelResponse(
                parts=[TextPart(content='final')],
                usage=RequestUsage(input_tokens=50, output_tokens=1),
                model_name='function::stream_fn',
                model_id='function:function::stream_fn',
                timestamp=IsDatetime(),
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
        ]
    )
    delivered = [event for event in events if isinstance(event, EnqueuedMessagesEvent)]
    assert [event.messages for event in delivered] == [(result.all_messages()[4],)]
    assert contexts[0].pending_messages == []


async def test_run_stream_leaves_content_queued_after_it_committed_a_text_output():
    """Content queued once `run_stream()` handed a text output to the caller stays queued rather than being lost.

    The caller already has the output, so the run ends there without another model request: the content isn't
    delivered, and isn't taken off the queue either.

    A `FunctionModel` test, not VCR: the claim is what's left in the in-process queue after the stream commits, which
    no request shows.
    """
    agent, contexts, prompts_seen = _queued_before_or_while_text_streams_agent(while_streaming=True)
    events: list[AgentStreamEvent] = []

    async def handler(_: RunContext[None], stream: AsyncIterable[AgentStreamEvent]) -> None:
        events.extend([event async for event in stream])

    async with agent.run_stream('Hello', event_stream_handler=handler) as result:
        assert await result.get_output() == 'part1 part2'

    assert prompts_seen == [['Hello'], ['Hello']]
    assert not any(isinstance(event, EnqueuedMessagesEvent) for event in events)
    assert result.all_messages() == snapshot(
        [
            ModelRequest(
                parts=[UserPromptPart(content='Hello', timestamp=IsDatetime())],
                timestamp=IsDatetime(),
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
            ModelResponse(
                parts=[ToolCallPart(tool_name='note', args='{}', tool_call_id='call-note')],
                usage=RequestUsage(input_tokens=50, output_tokens=1),
                model_name='function::stream_fn',
                model_id='function:function::stream_fn',
                timestamp=IsDatetime(),
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
            ModelRequest(
                parts=[
                    ToolReturnPart(tool_name='note', content='noted', tool_call_id='call-note', timestamp=IsDatetime()),
                ],
                timestamp=IsDatetime(),
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
            ModelResponse(
                parts=[TextPart(content='part1 part2')],
                usage=RequestUsage(input_tokens=50, output_tokens=2),
                model_name='function::stream_fn',
                model_id='function:function::stream_fn',
                timestamp=IsDatetime(),
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
        ]
    )
    queue = contexts[0].pending_messages
    assert queue is not None
    assert [pending.messages for pending in queue] == snapshot(
        [[ModelRequest(parts=[UserPromptPart(content='QUEUED', timestamp=IsDatetime())])]]
    )
    with pytest.raises(UserError):
        contexts[0].enqueue('too late')


async def test_run_stream_leaves_queued_what_drain_work_queues_after_a_text_output():
    """Content `'drain'` work queues once `run_stream()` committed a text output stays queued rather than being lost.

    The run waits for the work before it ends, as in `run()`, but the caller already has the output, so the result
    the work queued isn't delivered or recorded.

    A `FunctionModel` test, not VCR: the claim is the order of the in-process work, the commit and the queue, which a
    recording can't pin.
    """
    agent, contexts = _drain_work_queues_after_text_agent()
    events: list[AgentStreamEvent] = []

    async def handler(_: RunContext[None], stream: AsyncIterable[AgentStreamEvent]) -> None:
        events.extend([event async for event in stream])

    async with agent.run_stream('Hello', event_stream_handler=handler) as result:
        assert await result.get_output() == 'part1 part2'

    assert result.all_messages() == snapshot(
        [
            ModelRequest(
                parts=[UserPromptPart(content='Hello', timestamp=IsDatetime())],
                timestamp=IsDatetime(),
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
            ModelResponse(
                parts=[ToolCallPart(tool_name='start_work', args='{}', tool_call_id='call-work')],
                usage=RequestUsage(input_tokens=50, output_tokens=1),
                model_name='function::stream_fn',
                model_id='function:function::stream_fn',
                timestamp=IsDatetime(),
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
            ModelRequest(
                parts=[
                    ToolReturnPart(
                        tool_name='start_work',
                        content='started',
                        tool_call_id='call-work',
                        timestamp=IsDatetime(),
                    ),
                ],
                timestamp=IsDatetime(),
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
            ModelResponse(
                parts=[TextPart(content='part1 part2')],
                usage=RequestUsage(input_tokens=50, output_tokens=2),
                model_name='function::stream_fn',
                model_id='function:function::stream_fn',
                timestamp=IsDatetime(),
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
        ]
    )
    assert not any(isinstance(event, EnqueuedMessagesEvent) for event in events)
    queue = contexts[0].pending_messages
    assert queue is not None
    assert [pending.messages for pending in queue] == snapshot(
        [[ModelRequest(parts=[UserPromptPart(content='WORK DONE', timestamp=IsDatetime())])]]
    )


async def test_run_stream_leaves_content_queued_after_it_committed_an_output_tool_call():
    """Content queued once `run_stream()` committed an output tool call stays queued, none of it recorded.

    Taking it off the queue would record all but the last message in the history and report them as delivered,
    though the run ends without the request the last one was for.

    A `FunctionModel` test, not VCR: the claim is the history shape and the in-process queue once the output tool call
    is cut, which no request shows.
    """
    agent, contexts = _queued_after_output_tool_agent()
    events: list[AgentStreamEvent] = []

    async def handler(_: RunContext[None], stream: AsyncIterable[AgentStreamEvent]) -> None:
        events.extend([event async for event in stream])

    async with agent.run_stream('Hello', event_stream_handler=handler) as result:
        assert await result.get_output() == _Answer(value=1)

    assert result.all_messages() == snapshot(
        [
            ModelRequest(
                parts=[UserPromptPart(content='Hello', timestamp=IsDatetime())],
                timestamp=IsDatetime(),
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
            ModelResponse(
                parts=[ToolCallPart(tool_name='note', args='{}', tool_call_id='call-note')],
                usage=RequestUsage(input_tokens=50, output_tokens=1),
                model_name='function::stream_fn',
                model_id='function:function::stream_fn',
                timestamp=IsDatetime(),
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
            ModelRequest(
                parts=[
                    ToolReturnPart(tool_name='note', content='noted', tool_call_id='call-note', timestamp=IsDatetime()),
                ],
                timestamp=IsDatetime(),
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
            ModelResponse(
                parts=[
                    ToolCallPart(
                        tool_name='final_result', args='{"value": 1}', tool_call_id='call-output', tool_kind='output'
                    ),
                ],
                usage=RequestUsage(input_tokens=50, output_tokens=4),
                model_name='function::stream_fn',
                model_id='function:function::stream_fn',
                timestamp=IsDatetime(),
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
            ModelRequest(
                parts=[
                    ToolReturnPart(
                        tool_name='final_result',
                        content='Final result processed.',
                        tool_call_id='call-output',
                        tool_kind='output',
                        timestamp=IsDatetime(),
                    ),
                ],
                timestamp=IsDatetime(),
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
        ]
    )
    assert not any(isinstance(event, EnqueuedMessagesEvent) for event in events)
    queue = contexts[0].pending_messages
    assert queue is not None
    assert [pending.messages for pending in queue] == snapshot(
        [
            [ModelRequest(parts=[UserPromptPart(content='FIRST', timestamp=IsDatetime())])],
            [ModelRequest(parts=[UserPromptPart(content='SECOND', timestamp=IsDatetime())])],
        ]
    )


async def test_run_stream_recorded_committing_a_text_output_with_content_queued_replays_that_way(
    monkeypatch: pytest.MonkeyPatch,
):
    """A durable run recorded while `run_stream()` committed a text output with content queued replays as recorded.

    Its next recorded unit is the caller's, not another model request, so the text is committed, and the content
    stays queued.

    A `FunctionModel` test, not VCR: the claim is which branch a replay takes on a mocked patch answer, which no
    request shows.
    """
    asked: list[str] = []

    async def patched(durability: RunDurability, patch_id: str) -> bool:
        asked.append(patch_id)
        return False

    monkeypatch.setattr(RunDurability, '_patched', patched)
    agent, contexts, prompts_seen = _queued_before_or_while_text_streams_agent(while_streaming=False)

    async with agent.run_stream('Hello') as result:
        assert await result.get_output() == 'part1 part2'

    assert asked == ['pydantic_ai:run_stream_text_waits_for_queued']
    assert prompts_seen == [['Hello'], ['Hello']]
    queue = contexts[0].pending_messages
    assert queue is not None
    [queued] = queue
    assert queued.priority == 'when_idle'


async def test_with_event_stream_buffer_drains_around_node_stream():
    """`_with_event_stream_buffer` yields buffered events before and after the node stream.

    It deliberately does not drain between node events: a live node stream yields buffered events
    itself as they are emitted, and draining here as well could invert emission order.
    """
    buffer: list[AgentStreamEvent] = [initial := EnqueuedMessagesEvent(enqueue_id='initial', messages=())]
    during = EnqueuedMessagesEvent(enqueue_id='during', messages=())
    after = EnqueuedMessagesEvent(enqueue_id='after', messages=())
    model_event = PartStartEvent(index=0, part=TextPart(content='done'))

    async def stream() -> AsyncIterator[AgentStreamEvent]:
        buffer.append(during)
        yield model_event
        buffer.append(after)

    drained = [event async for event in _agent_graph._with_event_stream_buffer(stream(), buffer)]  # pyright: ignore[reportPrivateUsage]
    assert drained == [initial, model_event, during, after]


async def test_agent_stream_events_iter_drains_buffer_before_each_pull():
    """`AgentStream._events_iter` drains buffered run events before each pull from the model stream.

    Events buffered while a pull is in flight surface on the next pull; events buffered after the
    last model event are not drained here — they flow through the response-handling node's stream
    (`_with_event_stream_buffer`'s trailing drain) once this stream is exhausted.
    """
    initial = EnqueuedMessagesEvent(enqueue_id='initial', messages=())
    during = EnqueuedMessagesEvent(enqueue_id='during', messages=())
    after = EnqueuedMessagesEvent(enqueue_id='after', messages=())
    model_event = PartStartEvent(index=0, part=TextPart(content='done'))
    buffer: list[AgentStreamEvent] = [initial]

    async def base_iter() -> AsyncIterator[ModelResponseStreamEvent]:
        buffer.append(during)
        yield model_event
        buffer.append(after)

    stream = cast(AgentStream[Any, str], object.__new__(AgentStream))
    stream._event_stream_buffer_getter = lambda: buffer  # pyright: ignore[reportPrivateUsage]
    stream._anext_lock = anyio.Lock()  # pyright: ignore[reportPrivateUsage]

    drained = [event async for event in stream._events_iter(base_iter())]  # pyright: ignore[reportPrivateUsage]
    assert drained == [initial, model_event, during]
    # `after` stays buffered for the response-handling node's stream to deliver.
    assert buffer == [after]


class _FixedEventsAgentStream(AgentStream[Any, str]):
    """An `AgentStream` whose event stream is a fixed list, for testing the event filters."""

    def __init__(self, events: list[AgentStreamEvent]) -> None:
        self._events = events

    def __aiter__(self) -> AsyncIterator[AgentStreamEvent]:
        return self._iter_events()

    async def _iter_events(self) -> AsyncIterator[AgentStreamEvent]:
        for event in self._events:
            yield event


async def test_agent_stream_model_response_events_skips_buffered_events():
    """`AgentStream._model_response_events` filters buffered run events out of the model response stream."""
    buffered = EnqueuedMessagesEvent(enqueue_id='buffered', messages=())
    model_event = PartStartEvent(index=0, part=TextPart(content='done'))
    stream = _FixedEventsAgentStream([buffered, model_event])

    drained = [event async for event in stream._model_response_events()]  # pyright: ignore[reportPrivateUsage]
    assert drained == [model_event]


async def test_enqueue_when_idle_message_prevents_end():
    """`'when_idle'` messages prevent the agent from ending and are drained into a new ModelRequest."""
    call_count = 0

    def model_fn(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        nonlocal call_count
        call_count += 1
        if call_count == 1:
            return ModelResponse(
                parts=[ToolCallPart(tool_name='inject_follow_up', args='{}')],
                usage=RequestUsage(input_tokens=10, output_tokens=5),
            )
        elif call_count == 2:
            # Agent produces final result, but follow-up is pending
            return ModelResponse(
                parts=[TextPart(content='premature end')],
                usage=RequestUsage(input_tokens=10, output_tokens=5),
            )
        else:
            # After follow-up is drained, agent produces real final result
            return ModelResponse(
                parts=[TextPart(content='final answer after follow-up')],
                usage=RequestUsage(input_tokens=10, output_tokens=5),
            )

    agent = Agent(FunctionModel(model_fn))

    @agent.tool
    def inject_follow_up(ctx: RunContext[object]) -> str:
        ctx.enqueue('Follow-up context', priority='when_idle')
        return 'ok'

    result = await agent.run('Hello')
    assert result.output == 'final answer after follow-up'
    assert call_count == 3
    assert result.all_messages() == snapshot(
        [
            ModelRequest(
                parts=[UserPromptPart(content='Hello', timestamp=IsDatetime())],
                timestamp=IsDatetime(),
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
            ModelResponse(
                parts=[ToolCallPart(tool_name='inject_follow_up', args='{}', tool_call_id=IsStr())],
                usage=RequestUsage(input_tokens=10, output_tokens=5),
                model_name='function:model_fn:',
                model_id='function:function:model_fn:',
                timestamp=IsDatetime(),
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
            ModelRequest(
                parts=[
                    ToolReturnPart(
                        tool_name='inject_follow_up',
                        content='ok',
                        tool_call_id=IsStr(),
                        timestamp=IsDatetime(),
                    )
                ],
                timestamp=IsDatetime(),
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
            ModelResponse(
                parts=[TextPart(content='premature end')],
                usage=RequestUsage(input_tokens=10, output_tokens=5),
                model_name='function:model_fn:',
                model_id='function:function:model_fn:',
                timestamp=IsDatetime(),
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
            ModelRequest(
                parts=[UserPromptPart(content='Follow-up context', timestamp=IsDatetime())],
                timestamp=IsDatetime(),
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
            ModelResponse(
                parts=[TextPart(content='final answer after follow-up')],
                usage=RequestUsage(input_tokens=10, output_tokens=5),
                model_name='function:model_fn:',
                model_id='function:function:model_fn:',
                timestamp=IsDatetime(),
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
        ]
    )


async def test_enqueue_when_idle_refuses_an_output_tool_call_and_reaches_the_next_request():
    """A pending `when_idle` message keeps an output tool call from ending the run.

    The output was made without the message, so it's refused with a free `'unavailable_tool'` retry, and the
    message reaches the model with the next request: the run would otherwise have ended there. The final
    `result.output` comes from that later turn.
    """

    class Answer(BaseModel):
        value: int

    call_count = 0

    def model_fn(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        nonlocal call_count
        call_count += 1
        output_tool = info.output_tools[0].name
        if call_count == 1:
            return ModelResponse(
                parts=[ToolCallPart(tool_name='inject_follow_up', args='{}')],
                usage=RequestUsage(input_tokens=10, output_tokens=5),
            )
        if call_count == 2:
            # Would end the run via the output tool, but a `when_idle` message is pending.
            return ModelResponse(
                parts=[ToolCallPart(tool_name=output_tool, args='{"value": 1}')],
                usage=RequestUsage(input_tokens=10, output_tokens=5),
            )
        # After the follow-up is drained, the model produces the real final output.
        return ModelResponse(
            parts=[ToolCallPart(tool_name=output_tool, args='{"value": 2}')],
            usage=RequestUsage(input_tokens=10, output_tokens=5),
        )

    agent = Agent(FunctionModel(model_fn), output_type=Answer)

    @agent.tool
    def inject_follow_up(ctx: RunContext[object]) -> str:
        ctx.enqueue('Follow-up context', priority='when_idle')
        return 'ok'

    result = await agent.run('Hello')

    assert result.output == Answer(value=2)
    assert call_count == 3
    # The first output-tool call is refused while the `when_idle` follow-up is pending, so the follow-up
    # lands as its own request and the second output-tool call produces the real output.
    assert result.all_messages() == snapshot(
        [
            ModelRequest(
                parts=[UserPromptPart(content='Hello', timestamp=IsDatetime())],
                timestamp=IsDatetime(),
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
            ModelResponse(
                parts=[ToolCallPart(tool_name='inject_follow_up', args='{}', tool_call_id=IsStr())],
                usage=RequestUsage(input_tokens=10, output_tokens=5),
                model_name='function:model_fn:',
                model_id='function:function:model_fn:',
                timestamp=IsDatetime(),
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
            ModelRequest(
                parts=[
                    ToolReturnPart(
                        tool_name='inject_follow_up',
                        content='ok',
                        tool_call_id=IsStr(),
                        timestamp=IsDatetime(),
                    )
                ],
                timestamp=IsDatetime(),
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
            ModelResponse(
                parts=[
                    ToolCallPart(
                        tool_name='final_result', args='{"value": 1}', tool_call_id=IsStr(), tool_kind='output'
                    )
                ],
                usage=RequestUsage(input_tokens=10, output_tokens=5),
                model_name='function:model_fn:',
                model_id='function:function:model_fn:',
                timestamp=IsDatetime(),
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
            ModelRequest(
                parts=[
                    ToolReturnPart(
                        tool_name='final_result',
                        content='Output not used as the final result - new messages arrived for you. Call `final_result` again with your final result once you have read what follows.',
                        tool_call_id=IsStr(),
                        tool_kind='output',
                        timestamp=IsDatetime(),
                        outcome='retried',
                        retry=RetryInfo(cause='unavailable_tool'),
                    )
                ],
                timestamp=IsDatetime(),
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
            ModelRequest(
                parts=[UserPromptPart(content='Follow-up context', timestamp=IsDatetime())],
                timestamp=IsDatetime(),
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
            ModelResponse(
                parts=[
                    ToolCallPart(
                        tool_name='final_result', args='{"value": 2}', tool_call_id=IsStr(), tool_kind='output'
                    )
                ],
                usage=RequestUsage(input_tokens=10, output_tokens=5),
                model_name='function:model_fn:',
                model_id='function:function:model_fn:',
                timestamp=IsDatetime(),
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
            ModelRequest(
                parts=[
                    ToolReturnPart(
                        tool_name='final_result',
                        content='Final result processed.',
                        tool_call_id=IsStr(),
                        tool_kind='output',
                        timestamp=IsDatetime(),
                    )
                ],
                timestamp=IsDatetime(),
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
        ]
    )


async def test_enqueue_from_agent_run():
    """Messages can be enqueued from external code via AgentRun.enqueue."""
    call_count = 0

    def model_fn(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        nonlocal call_count
        call_count += 1
        return ModelResponse(
            parts=[TextPart(content=f'response {call_count}')],
            usage=RequestUsage(input_tokens=10, output_tokens=5),
        )

    agent = Agent(FunctionModel(model_fn))

    async with agent.iter('Hello') as agent_run:
        assert agent_run.pending_messages == []
        # Enqueue a when_idle message from external code before iteration
        agent_run.enqueue('External follow-up', priority='when_idle')
        assert len(agent_run.pending_messages) == 1
        # Use next() to drive iteration so after_node_run fires
        node = agent_run.next_node
        while not isinstance(node, End):
            node = await agent_run.next(node)

    assert agent_run.result is not None
    assert call_count == 2  # First response triggers End, follow-up prevents it, second response is final
    assert agent_run.result.all_messages() == snapshot(
        [
            ModelRequest(
                parts=[UserPromptPart(content='Hello', timestamp=IsDatetime())],
                timestamp=IsDatetime(),
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
            ModelResponse(
                parts=[TextPart(content='response 1')],
                usage=RequestUsage(input_tokens=10, output_tokens=5),
                model_name='function:model_fn:',
                model_id='function:function:model_fn:',
                timestamp=IsDatetime(),
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
            ModelRequest(
                parts=[UserPromptPart(content='External follow-up', timestamp=IsDatetime())],
                timestamp=IsDatetime(),
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
            ModelResponse(
                parts=[TextPart(content='response 2')],
                usage=RequestUsage(input_tokens=10, output_tokens=5),
                model_name='function:model_fn:',
                model_id='function:function:model_fn:',
                timestamp=IsDatetime(),
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
        ]
    )


async def test_bare_async_for_drains_pending_messages():
    """Bare `async for` drains `when_idle` messages, because it advances through `next()`.

    `when_idle` messages (and end-of-step `asap` leftovers) drain in `after_node_run`. Bare
    iteration used to skip the node hooks and strand them, raising `UndrainedPendingMessagesError`
    instead; it now fires the same hooks as `agent.run()`, so the message is delivered.
    """

    def model_fn(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        return ModelResponse(
            parts=[TextPart(content='done')],
            usage=RequestUsage(input_tokens=10, output_tokens=5),
        )

    agent = Agent(FunctionModel(model_fn))

    async with agent.iter('hi') as agent_run:
        agent_run.enqueue('stranded follow-up', priority='when_idle')
        async for _ in agent_run:
            pass

        assert agent_run.pending_messages == []
        assert any(
            isinstance(part, UserPromptPart) and part.content == 'stranded follow-up'
            for message in agent_run.all_messages()
            for part in message.parts
        )


async def test_pending_messages_accessible_on_run_context():
    """RunContext.pending_messages is accessible and initially empty."""

    def model_fn(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        if any(isinstance(msg, ModelResponse) for msg in messages):
            return ModelResponse(
                parts=[TextPart(content='done')],
                usage=RequestUsage(input_tokens=10, output_tokens=5),
            )
        return ModelResponse(
            parts=[ToolCallPart(tool_name='check_queue', args='{}')],
            usage=RequestUsage(input_tokens=10, output_tokens=5),
        )

    agent = Agent(FunctionModel(model_fn))

    @agent.tool
    def check_queue(ctx: RunContext[object]) -> str:
        # The queue must be live (mutations from inside a tool reach the drain).
        assert ctx.pending_messages is not None
        assert len(ctx.pending_messages) == 0
        ctx.enqueue('observed', priority='asap')
        assert len(ctx.pending_messages) == 1
        return 'done'

    result = await agent.run('Test')
    assert result.all_messages() == snapshot(
        [
            ModelRequest(
                parts=[UserPromptPart(content='Test', timestamp=IsDatetime())],
                timestamp=IsDatetime(),
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
            ModelResponse(
                parts=[ToolCallPart(tool_name='check_queue', args='{}', tool_call_id=IsStr())],
                usage=RequestUsage(input_tokens=10, output_tokens=5),
                model_name='function:model_fn:',
                model_id='function:function:model_fn:',
                timestamp=IsDatetime(),
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
            ModelRequest(
                parts=[
                    ToolReturnPart(
                        tool_name='check_queue',
                        content='done',
                        tool_call_id=IsStr(),
                        timestamp=IsDatetime(),
                    ),
                    UserPromptPart(content='observed', timestamp=IsDatetime()),
                ],
                timestamp=IsDatetime(),
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
            ModelResponse(
                parts=[TextPart(content='done')],
                usage=RequestUsage(input_tokens=10, output_tokens=5),
                model_name='function:model_fn:',
                model_id='function:function:model_fn:',
                timestamp=IsDatetime(),
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
        ]
    )


async def test_enqueue_with_no_args_is_a_noop():
    """`ctx.enqueue()` and `agent_run.enqueue()` with no content are silent no-ops.

    Producers that conditionally enqueue (e.g. "announce if new tools were discovered")
    can call `enqueue(*maybe_items)` without guarding for the empty case — `enqueue`
    simply doesn't append a `PendingMessage` when there's nothing to send.
    """

    def model_fn(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        if any(isinstance(msg, ModelResponse) for msg in messages):
            return ModelResponse(
                parts=[TextPart(content='done')],
                usage=RequestUsage(input_tokens=10, output_tokens=5),
            )
        return ModelResponse(
            parts=[ToolCallPart(tool_name='from_tool', args='{}')],
            usage=RequestUsage(input_tokens=10, output_tokens=5),
        )

    agent = Agent(FunctionModel(model_fn))

    @agent.tool
    def from_tool(ctx: RunContext[Any]) -> str:
        assert ctx.enqueue() is None  # no-op, no exception, no id
        assert ctx.pending_messages == []
        return 'ok'

    async with agent.iter('hi') as agent_run:
        assert agent_run.enqueue() is None  # no-op, no exception, no id
        assert agent_run.pending_messages == []
        async for _ in agent_run:
            pass


async def test_enqueue_coerces_string_to_user_prompt():
    """A bare string passed to `enqueue` is wrapped in a `UserPromptPart`."""

    def model_fn(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        if any(isinstance(msg, ModelResponse) for msg in messages):
            return ModelResponse(
                parts=[TextPart(content='done')],
                usage=RequestUsage(input_tokens=10, output_tokens=5),
            )
        return ModelResponse(
            parts=[ToolCallPart(tool_name='inject_msg', args='{}')],
            usage=RequestUsage(input_tokens=10, output_tokens=5),
        )

    agent = Agent(FunctionModel(model_fn))

    @agent.tool
    def inject_msg(ctx: RunContext[object]) -> str:
        ctx.enqueue('steering as plain string')
        return 'ok'

    result = await agent.run('Hello')
    injected = [
        part
        for part in iter_message_parts(result.all_messages(), ModelRequest, UserPromptPart)
        if part.content == 'steering as plain string'
    ]
    assert len(injected) == 1, 'string-coerced enqueue did not land as a UserPromptPart'


async def test_enqueue_accepts_multimodal_user_content():
    """Adjacent user-content args (text + multi-modal) are gathered into one `UserPromptPart`."""
    image = ImageUrl(url='https://example.com/image.png')

    def model_fn(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        if any(isinstance(msg, ModelResponse) for msg in messages):
            return ModelResponse(
                parts=[TextPart(content='done')],
                usage=RequestUsage(input_tokens=10, output_tokens=5),
            )
        return ModelResponse(
            parts=[ToolCallPart(tool_name='inject_msg', args='{}')],
            usage=RequestUsage(input_tokens=10, output_tokens=5),
        )

    agent = Agent(FunctionModel(model_fn))

    @agent.tool
    def inject_msg(ctx: RunContext[object]) -> str:
        ctx.enqueue('look at this', image)
        return 'ok'

    result = await agent.run('Hello')
    injected = [
        part
        for part in iter_message_parts(result.all_messages(), ModelRequest, UserPromptPart)
        if part.content == ['look at this', image]
    ]
    assert len(injected) == 1


@pytest.mark.moves_cache_prefix(reason=_ENQUEUED_REQUEST_INSTRUCTIONS)
async def test_enqueue_accepts_model_request_passthrough():
    """A full `ModelRequest` is enqueued verbatim, preserving `instructions`/`metadata`.

    Two passthroughs cover both branches of the fill-in-if-unset stamping logic:
    one with `timestamp`/`run_id` unset (drain stamps them); one with both set
    (drain leaves them alone).
    """

    def model_fn(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        if any(isinstance(msg, ModelResponse) for msg in messages):
            return ModelResponse(
                parts=[TextPart(content='done')],
                usage=RequestUsage(input_tokens=10, output_tokens=5),
            )
        return ModelResponse(
            parts=[ToolCallPart(tool_name='inject_msg', args='{}')],
            usage=RequestUsage(input_tokens=10, output_tokens=5),
        )

    agent = Agent(FunctionModel(model_fn))
    unstamped = ModelRequest(
        parts=[UserPromptPart(content='wire-level payload')],
        instructions='do this carefully',
        metadata={'origin': 'webhook-42'},
    )
    preset_timestamp = datetime(2024, 1, 1, tzinfo=UTC)
    prestamped = ModelRequest(
        parts=[UserPromptPart(content='already stamped')],
        instructions='preserve me',
        timestamp=preset_timestamp,
        run_id='caller-run-id',
        conversation_id='caller-conv-id',
    )

    @agent.tool
    def inject_msg(ctx: RunContext[object]) -> str:
        ctx.enqueue(unstamped)
        ctx.enqueue(prestamped)
        return 'ok'

    result = await agent.run('Hello')

    injected_unstamped = next(
        msg
        for msg in result.all_messages()
        if isinstance(msg, ModelRequest) and msg.instructions == 'do this carefully'
    )
    assert injected_unstamped.metadata == {'origin': 'webhook-42'}
    # Drain should have stamped timestamp/run_id/conversation_id since the user didn't set them.
    assert injected_unstamped.timestamp is not None
    assert injected_unstamped.run_id is not None
    assert injected_unstamped.conversation_id is not None

    injected_prestamped = next(
        msg for msg in result.all_messages() if isinstance(msg, ModelRequest) and msg.instructions == 'preserve me'
    )
    # Producer-supplied timestamp/run_id/conversation_id are preserved (drain doesn't overwrite).
    assert injected_prestamped.timestamp == preset_timestamp
    assert injected_prestamped.run_id == 'caller-run-id'
    assert injected_prestamped.conversation_id == 'caller-conv-id'


def test_pending_message_drain_capability_is_not_spec_constructible():
    """`PendingMessageDrainCapability` is auto-injected only; can't be in an `AgentSpec`."""
    from pydantic_ai.capabilities._pending_messages import PendingMessageDrainCapability

    assert PendingMessageDrainCapability.get_serialization_name() is None


def test_pending_message_allows_empty_request():
    """`PendingMessage` doesn't validate its `messages`; empty-parts requests are tolerated.

    `enqueue()` already filters out the no-args case (no `PendingMessage` is appended).
    An empty `ModelRequest` reaching the queue is harmless — the drain stamps and forwards
    it, and downstream wire-merging absorbs zero-part messages as a natural no-op.
    """
    msg = PendingMessage(messages=[ModelRequest(parts=[])])
    assert msg.priority == 'asap'
    assert msg.messages[0].parts == []


def test_enqueue_without_live_queue_raises():
    """`ctx.enqueue` raises when the `RunContext` isn't backed by a running agent's queue.

    Synthetic contexts (e.g. the one `Agent.system_prompt_parts` builds to resolve system
    prompts outside a run) have no queue to drain to, so enqueue fails loudly instead of
    silently dropping the message.
    """
    ctx = RunContext[None](deps=None, model=TestModel(), usage=RunUsage(), prompt=None, messages=[])
    assert ctx.pending_messages is None
    with pytest.raises(UserError, match='only available during an agent run'):
        ctx.enqueue('this has nowhere to go')


async def test_enqueue_parts_style_calls_keep_their_own_parts():
    """Each `enqueue` call keeps its own part: two calls from one tool aren't coalesced into one prompt.

    Both land in the tool's request, after its return, in the order they were enqueued.
    """

    def model_fn(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        if any(isinstance(msg, ModelResponse) for msg in messages):
            return ModelResponse(
                parts=[TextPart(content='done')],
                usage=RequestUsage(input_tokens=10, output_tokens=5),
            )
        return ModelResponse(
            parts=[ToolCallPart(tool_name='inject_msg', args='{}')],
            usage=RequestUsage(input_tokens=10, output_tokens=5),
        )

    agent = Agent(FunctionModel(model_fn))

    @agent.tool
    def inject_msg(ctx: RunContext[object]) -> str:
        ctx.enqueue('first hint')
        ctx.enqueue('second hint')
        return 'ok'

    result = await agent.run('Hello')
    drained = [
        msg
        for msg in result.all_messages()
        if isinstance(msg, ModelRequest)
        and any(isinstance(p, UserPromptPart) and p.content in ('first hint', 'second hint') for p in msg.parts)
    ]
    assert [[type(p).__name__ for p in msg.parts] for msg in drained] == [
        ['ToolReturnPart', 'UserPromptPart', 'UserPromptPart']
    ]
    assert [p.content for p in iter_message_parts(drained, ModelRequest, UserPromptPart)] == [
        'first hint',
        'second hint',
    ]


@pytest.mark.moves_cache_prefix(reason=_ENQUEUED_REQUEST_INSTRUCTIONS)
async def test_enqueue_passthrough_stays_separate_from_parts_style():
    """A passthrough `ModelRequest` stays its own message, and nothing enqueued after it moves ahead of it.

    It may carry its own `instructions` or other message-level fields, so it's never put into the tool's
    request. Content enqueued before it goes into the tool's request; content enqueued after it follows it as
    its own message, so the model gets all three in enqueue order.
    """
    received: list[list[ModelMessage]] = []

    def model_fn(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        received.append(messages)
        if any(isinstance(msg, ModelResponse) for msg in messages):
            return ModelResponse(
                parts=[TextPart(content='done')],
                usage=RequestUsage(input_tokens=10, output_tokens=5),
            )
        return ModelResponse(
            parts=[ToolCallPart(tool_name='inject_msg', args='{}')],
            usage=RequestUsage(input_tokens=10, output_tokens=5),
        )

    agent = Agent(FunctionModel(model_fn))

    @agent.tool
    def inject_msg(ctx: RunContext[object]) -> str:
        ctx.enqueue('before')
        ctx.enqueue(
            ModelRequest(parts=[UserPromptPart(content='passthrough')], instructions='careful'),
        )
        ctx.enqueue('after')
        return 'ok'

    def contents(messages: Sequence[ModelMessage]) -> list[list[str]]:
        return [
            [
                f'return:{p.content}' if isinstance(p, ToolReturnPart) else str(p.content)
                for p in message.parts
                if isinstance(p, ToolReturnPart | UserPromptPart)
            ]
            for message in messages
            if isinstance(message, ModelRequest)
        ]

    result = await agent.run('Hello')
    assert contents(result.all_messages()[2:]) == [['return:ok', 'before'], ['passthrough'], ['after']]
    passthrough = result.all_messages()[3]
    assert isinstance(passthrough, ModelRequest)
    # Passthrough preserved its instructions.
    assert passthrough.instructions == 'careful'
    assert contents(received[-1])[-1] == ['return:ok', 'before', 'passthrough', 'after']


async def test_parallel_tool_enqueues_land_after_their_own_returns():
    """Content enqueued by parallel tool calls lands after its own call's return, in enqueue order per call.

    The calls interleave their enqueues (`a1`, `b1`, `a2`) and their returns are stored in call order
    (`tool_b` first), so `b1` goes in ahead of `tool_a`'s content and must not push `a2` ahead of `a1`.
    `tool_c` enqueues nothing and asks for a retry, so its result gets nothing after it. The model still
    gets every tool result ahead of the enqueued content, as providers require.
    """
    model_requests: list[ModelRequest] = []

    async def stream_fn(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[str | DeltaToolCalls]:
        assert isinstance(messages[-1], ModelRequest)
        model_requests.append(messages[-1])
        if any(isinstance(msg, ModelResponse) for msg in messages):
            yield 'done'
            return
        yield {
            0: DeltaToolCall(name='tool_b', json_args='{}', tool_call_id='call-b'),
            1: DeltaToolCall(name='tool_a', json_args='{}', tool_call_id='call-a'),
            2: DeltaToolCall(name='tool_c', json_args='{}', tool_call_id='call-c'),
        }

    agent = Agent(FunctionModel(stream_function=stream_fn))
    a1_enqueued, b1_enqueued = anyio.Event(), anyio.Event()

    @agent.tool
    async def tool_a(ctx: RunContext[object]) -> str:
        ctx.enqueue('a1')
        a1_enqueued.set()
        await b1_enqueued.wait()
        ctx.enqueue('a2')
        return 'a'

    @agent.tool
    async def tool_b(ctx: RunContext[object]) -> str:
        await a1_enqueued.wait()
        ctx.enqueue('b1')
        b1_enqueued.set()
        return 'b'

    @agent.tool_plain
    def tool_c() -> str:
        raise ModelRetry('try again')

    events: list[AgentStreamEvent] = []

    async def event_stream_handler(_: RunContext[Any], stream: AsyncIterable[AgentStreamEvent]) -> None:
        async for event in stream:
            events.append(event)

    result = await agent.run('Hello', event_stream_handler=event_stream_handler)

    def describe(request: ModelMessage) -> list[str]:
        assert isinstance(request, ModelRequest)
        return [
            f'{part.part_kind}:{part.tool_name}'
            if isinstance(part, ToolReturnPart)
            else f'{part.part_kind}:{part.content}'
            for part in request.parts
            if isinstance(part, ToolReturnPart | UserPromptPart)
        ]

    assert describe(result.all_messages()[2]) == snapshot(
        [
            'tool-return:tool_b',
            'user-prompt:b1',
            'tool-return:tool_a',
            'user-prompt:a1',
            'user-prompt:a2',
            'tool-return:tool_c',
        ]
    )
    # One event per `enqueue` call, in the order the content lands in history.
    assert [
        [part.content for part in event.parts if isinstance(part, UserPromptPart)]
        for event in events
        if isinstance(event, EnqueuedMessagesEvent)
    ] == [['b1'], ['a1'], ['a2']]
    assert describe(model_requests[-1]) == snapshot(
        [
            'tool-return:tool_b',
            'tool-return:tool_a',
            'tool-return:tool_c',
            'user-prompt:b1',
            'user-prompt:a1',
            'user-prompt:a2',
        ]
    )


async def test_enqueue_from_tool_is_its_own_request_when_the_request_was_rebuilt():
    """When a wrapper has replaced the request's messages with copies, the tool's request isn't there to add to.

    The enqueued content is then added as its own request, so the model still sees it and history keeps it.
    """
    received: list[list[ModelMessage]] = []

    def model_fn(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        received.append(messages)
        if any(isinstance(msg, ModelResponse) for msg in messages):
            return ModelResponse(parts=[TextPart(content='done')])
        return ModelResponse(parts=[ToolCallPart(tool_name='inject_msg', args='{}', tool_call_id='call-1')])

    @dataclass
    class CopyMessages(AbstractCapability[Any]):
        async def wrap_model_request(
            self,
            ctx: RunContext[Any],
            *,
            request_context: ModelRequestContext,
            handler: WrapModelRequestHandler,
        ) -> ModelResponse:
            request_context.messages = copy.deepcopy(request_context.messages)
            return await handler(request_context)

    agent = Agent(FunctionModel(model_fn), capabilities=[CopyMessages()])

    @agent.tool
    def inject_msg(ctx: RunContext[object]) -> str:
        ctx.enqueue('Injected asap message')
        return 'ok'

    result = await agent.run('Hello')
    assert [[part.part_kind for part in message.parts] for message in result.all_messages()[2:4]] == [
        ['tool-return'],
        ['user-prompt'],
    ]
    assert [part.part_kind for part in received[-1][-1].parts] == ['tool-return', 'user-prompt']


@pytest.mark.vcr
@pytest.mark.skipif(not anthropic_imports_successful(), reason='anthropic not installed')
async def test_parallel_tool_enqueues_reach_anthropic(allow_model_requests: None, anthropic_api_key: str):
    """Anthropic accepts the request after parallel tool calls that each enqueue content.

    It requires every tool result to lead the message answering the calls, and in history each call's
    content sits between the results.
    """
    model = AnthropicModel('claude-haiku-5-5', provider=AnthropicProvider(api_key=anthropic_api_key))
    agent = Agent(model)

    @agent.tool
    def get_weather(ctx: RunContext[object], city: str) -> str:
        ctx.enqueue(f'The {city} reading came from a backup station.')
        return f'Sunny in {city}'

    result = await agent.run(
        'Call get_weather for Paris and for London in parallel, then summarize both in one short sentence.'
    )
    tool_request = result.all_messages()[2]
    assert isinstance(tool_request, ModelRequest)
    assert [type(part).__name__ for part in tool_request.parts] == snapshot(
        ['ToolReturnPart', 'UserPromptPart', 'ToolReturnPart', 'UserPromptPart']
    )
    assert result.output == snapshot(
        'Both Paris and London are reported as sunny, but both readings came from backup weather stations, so they may be less reliable than primary-station data.'
    )


async def test_late_enqueue_from_an_earlier_call_with_a_reused_id_is_its_own_request():
    """Content an earlier call enqueues late isn't put next to a later call's return that reuses its id.

    The model calls `tool_a` with `call_0` twice, in two steps, and each call's own content follows its return.
    The first call also starts a task that enqueues while the second call runs, so that content still carries
    `call_0`, but it doesn't belong to the second return.
    """
    model_calls = 0
    second_call_started, late_enqueued = anyio.Event(), anyio.Event()

    def model_fn(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        nonlocal model_calls
        model_calls += 1
        if model_calls <= 2:
            return ModelResponse(parts=[ToolCallPart('tool_a', {'call': model_calls}, tool_call_id='call_0')])
        return ModelResponse(parts=[TextPart(content='done')])

    agent = Agent(FunctionModel(model_fn))

    async with anyio.create_task_group() as task_group:

        @agent.tool
        async def tool_a(ctx: RunContext[object], call: int) -> str:
            ctx.enqueue(f'from call {call}')
            if call == 1:

                async def report_later() -> None:
                    await second_call_started.wait()
                    ctx.enqueue('late from the first call')
                    late_enqueued.set()

                task_group.start_soon(report_later)
            else:
                second_call_started.set()
                await late_enqueued.wait()
            return f'result {call}'

        result = await agent.run('Hello')
        assert [
            [part.content for part in message.parts if isinstance(part, ToolReturnPart | UserPromptPart)]
            for message in result.all_messages()
            if isinstance(message, ModelRequest)
        ] == [
            ['Hello'],
            ['result 1', 'from call 1'],
            ['result 2', 'from call 2'],
            ['late from the first call'],
        ]


async def test_tool_call_content_delivered_in_two_drains_keeps_enqueue_order():
    """Content for a call enqueued after the first delivery of the step still lands after what that delivery put in.

    A `before_model_request` hook enqueues `b` through the tool call's own context, between the delivery ahead of the
    hooks and the one after them.
    """
    tool_contexts: list[RunContext[object]] = []

    def model_fn(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        if any(isinstance(msg, ModelResponse) for msg in messages):
            return ModelResponse(parts=[TextPart(content='done')])
        return ModelResponse(parts=[ToolCallPart(tool_name='inject_msg', args='{}', tool_call_id='call-1')])

    @dataclass
    class EnqueueForTheCall(AbstractCapability[object]):
        async def before_model_request(
            self, ctx: RunContext[object], request_context: ModelRequestContext
        ) -> ModelRequestContext:
            if tool_contexts and any(isinstance(part, ToolReturnPart) for part in ctx.messages[-1].parts):
                tool_contexts.pop().enqueue('b')
            return request_context

    agent = Agent(FunctionModel(model_fn), capabilities=[EnqueueForTheCall()])

    @agent.tool
    async def inject_msg(ctx: RunContext[object]) -> str:
        ctx.enqueue('a')
        tool_contexts.append(ctx)
        return 'ok'

    result = await agent.run('Hello')
    tool_request = result.all_messages()[2]
    assert isinstance(tool_request, ModelRequest)
    assert [part.content for part in tool_request.parts if isinstance(part, ToolReturnPart | UserPromptPart)] == [
        'ok',
        'a',
        'b',
    ]


@dataclass
class _ScreensRequestInput(AbstractCapability[object]):
    """Stands in for a capability, such as `InputGuardrail`, whose request hooks screen what enters the request."""

    @property
    def _screens_request_input(self) -> bool:
        return True


@pytest.mark.parametrize('screens', [False, True])
async def test_content_a_task_enqueues_while_the_request_hooks_run_waits_for_the_next_request_when_screened(
    screens: bool,
):
    """Content a tool's task enqueues while a `before_model_request` hook runs waits only for a screening capability.

    The task enqueues `b` between the delivery ahead of the hooks and the one after them. With a capability that
    screens what enters the request, that delivery takes only what the hooks enqueued themselves, so `b` goes to the
    next request, whose hooks see it. Without one, `b` goes into the request being prepared, as before.

    A `FunctionModel` test, not VCR: the claim is the in-process order in which queued content is delivered, which a
    recording can't pin.
    """
    first_delivered, b_enqueued = anyio.Event(), anyio.Event()

    def model_fn(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        if any(isinstance(msg, ModelResponse) for msg in messages):
            return ModelResponse(parts=[TextPart(content='done')])
        return ModelResponse(parts=[ToolCallPart(tool_name='inject_msg', args='{}', tool_call_id='call-1')])

    @dataclass
    class WaitForLateContent(AbstractCapability[object]):
        async def before_model_request(
            self, ctx: RunContext[object], request_context: ModelRequestContext
        ) -> ModelRequestContext:
            if any(isinstance(part, ToolReturnPart) for part in ctx.messages[-1].parts):
                first_delivered.set()
                await b_enqueued.wait()
            return request_context

    agent = Agent(
        FunctionModel(model_fn), capabilities=[WaitForLateContent(), *([_ScreensRequestInput()] if screens else [])]
    )

    async with anyio.create_task_group() as task_group:

        @agent.tool
        async def inject_msg(ctx: RunContext[object]) -> str:
            ctx.enqueue('a')

            async def enqueue_later() -> None:
                await first_delivered.wait()
                ctx.enqueue('b')
                b_enqueued.set()

            task_group.start_soon(enqueue_later)
            return 'ok'

        result = await agent.run('Hello')
        assert [
            [part.content for part in message.parts if isinstance(part, ToolReturnPart | UserPromptPart)]
            for message in result.new_messages()
            if isinstance(message, ModelRequest)
        ] == ([['Hello'], ['ok', 'a'], ['b']] if screens else [['Hello'], ['ok', 'a', 'b']])


@pytest.mark.parametrize('screens', [False, True])
async def test_outside_enqueue_while_the_request_hooks_run_lands_one_request_later_when_screened(screens: bool):
    """`AgentRun.enqueue` while `before_model_request` runs waits for the next request, with a screening capability.

    The hook's own content goes into the request it prepares either way. Without a capability that screens what
    enters the request, the outside content joins it too, as before.

    A `FunctionModel` test, not VCR: the claim is the in-process order in which queued content is delivered, which a
    recording can't pin.
    """
    sent: list[list[str]] = []
    runs: list[AgentRun[None, str]] = []

    def model_fn(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        sent.append(
            [
                part.content
                for message in messages
                if isinstance(message, ModelRequest)
                for part in message.parts
                if isinstance(part, UserPromptPart) and isinstance(part.content, str)
            ]
        )
        return ModelResponse(parts=[TextPart(content='done')])

    @dataclass
    class EnqueueBoth(AbstractCapability[object]):
        async def before_model_request(
            self, ctx: RunContext[object], request_context: ModelRequestContext
        ) -> ModelRequestContext:
            if ctx.run_step == 1:
                ctx.enqueue('from the hook')
                runs[0].enqueue('from outside')
                await anyio.sleep(0)
            return request_context

    agent = Agent(FunctionModel(model_fn), capabilities=[EnqueueBoth(), *([_ScreensRequestInput()] if screens else [])])

    async with agent.iter('Hello') as agent_run:
        runs.append(agent_run)
        async for _ in agent_run:
            pass

    if screens:
        assert sent == [['Hello', 'from the hook'], ['Hello', 'from the hook', 'from outside']]
    else:
        assert sent == [['Hello', 'from the hook', 'from outside']]


@pytest.mark.moves_cache_prefix(reason=INSTRUCTIONS_CHANGE_MID_RUN)
async def test_request_with_tool_call_content_records_what_was_sent():
    """The request tool-call content went into is the step's request: what's recorded on it lands in history.

    A `before_model_request` hook adds an instruction part each step, and the instructions sent are recorded on
    the step's request, which the content was put into by a copy.
    """

    def model_fn(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        if any(isinstance(msg, ModelResponse) for msg in messages):
            return ModelResponse(parts=[TextPart(content='done')])
        return ModelResponse(parts=[ToolCallPart(tool_name='inject_msg', args='{}', tool_call_id='call-1')])

    @dataclass
    class StepInstructions(AbstractCapability[Any]):
        async def before_model_request(
            self, ctx: RunContext[Any], request_context: ModelRequestContext
        ) -> ModelRequestContext:
            parameters = request_context.model_request_parameters
            request_context.model_request_parameters = replace(
                parameters,
                instruction_parts=[*(parameters.instruction_parts or []), InstructionPart(f'step {ctx.run_step}')],
            )
            return request_context

    agent = Agent(FunctionModel(model_fn), instructions='base', capabilities=[StepInstructions()])

    @agent.tool
    def inject_msg(ctx: RunContext[object]) -> str:
        ctx.enqueue('side effect')
        return 'ok'

    nodes: list[_agent_graph.ModelRequestNode[Any, Any]] = []
    async with agent.iter('Hello') as run:
        async for node in run:
            if isinstance(node, _agent_graph.ModelRequestNode):
                nodes.append(node)
    assert run.result is not None
    history = run.result.all_messages()
    assert [any(node.request is message for message in history) for node in nodes] == [True, True]
    tool_request = history[2]
    assert isinstance(tool_request, ModelRequest)
    assert [part.part_kind for part in tool_request.parts] == ['tool-return', 'user-prompt']
    assert tool_request.instructions == 'base\n\nstep 2'


async def test_directly_built_pending_message_with_several_messages_is_delivered_whole():
    """A `PendingMessage` built by hand, holding more than one request's worth, is added as its own messages."""

    def model_fn(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        if any(isinstance(msg, ModelResponse) for msg in messages):
            return ModelResponse(parts=[TextPart(content='done')])
        return ModelResponse(parts=[ToolCallPart(tool_name='inject_msg', args='{}', tool_call_id='call-1')])

    agent = Agent(FunctionModel(model_fn))

    @agent.tool
    def inject_msg(ctx: RunContext[object]) -> str:
        assert ctx.pending_messages is not None and ctx.tool_call_id is not None
        ctx.pending_messages.append(
            PendingMessage(
                messages=[
                    ModelResponse(parts=[TextPart(content='synthetic')]),
                    ModelRequest(parts=[UserPromptPart(content='follow-up')]),
                ],
                _tool_call=(ctx.tool_call_id, ctx.run_step),
            )
        )
        return 'ok'

    result = await agent.run('Hello')
    assert [message.kind for message in result.all_messages()[2:5]] == ['request', 'response', 'request']


async def test_enqueue_from_tool_renders_like_its_own_request():
    """The model gets the same bytes as when the enqueued content was its own request after the tool's."""
    received: list[list[ModelMessage]] = []

    def model_fn(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        received.append(messages)
        if any(isinstance(msg, ModelResponse) for msg in messages):
            return ModelResponse(parts=[TextPart(content='done')])
        return ModelResponse(parts=[ToolCallPart(tool_name='inject_msg', args='{}', tool_call_id='call-1')])

    agent = Agent(FunctionModel(model_fn))

    @agent.tool
    def inject_msg(ctx: RunContext[object]) -> str:
        ctx.enqueue('first hint')
        ctx.enqueue('second hint')
        return 'ok'

    result = await agent.run('Hello')
    *before, tool_request, _ = result.all_messages()
    assert isinstance(tool_request, ModelRequest)
    tool_return, *enqueued = tool_request.parts
    own_request = [*before, replace(tool_request, parts=[tool_return]), replace(tool_request, parts=enqueued)]
    expected = _clean_message_history(own_request, repair_last_response=True)
    # Merging two requests drops their `run_id` / `conversation_id`, which are never sent to the model.
    sent = [*received[-1][:-1], replace(received[-1][-1], run_id=None, conversation_id=None)]
    assert ModelMessagesTypeAdapter.dump_json(sent) == ModelMessagesTypeAdapter.dump_json(expected)


@pytest.mark.parametrize(
    'parts',
    [
        pytest.param([UserPromptPart('Then this.'), ToolReturnPart('tool_a', 'a', 'call-a')], id='prompt-first'),
        pytest.param([ToolReturnPart('tool_a', 'a', 'call-a'), UserPromptPart('Then this.')], id='prompt-last'),
        pytest.param(
            [
                RetryFeedbackPart('Try again.', retry=RetryInfo(cause='model_retry')),
                ToolReturnPart('tool_a', 'a', 'call-a'),
            ],
            id='plain-retry-first',
        ),
        pytest.param(
            [
                ToolReturnPart('tool_a', 'a', 'call-a'),
                ToolAvailabilityDeltaPart(tools_added=['tool_c']),
                ToolReturnPart('tool_b', 'b', 'call-b'),
            ],
            id='delta-between-results',
        ),
    ],
)
def test_requests_without_parts_between_tool_results_are_sent_unchanged(parts: list[ModelRequestPart]):
    """Only parts sitting between a request's tool results move; any other request goes out exactly as stored.

    A unit test because it pins the wire shape of histories that enqueue doesn't produce, such as persisted ones.
    """
    calls = [
        ToolCallPart(part.tool_name, {}, tool_call_id=part.tool_call_id)
        for part in parts
        if isinstance(part, ToolReturnPart)
    ]
    history: list[ModelMessage] = [
        ModelRequest(parts=[UserPromptPart('Hello')]),
        ModelResponse(parts=calls),
        ModelRequest(parts=parts),
    ]
    cleaned = _clean_message_history(history)
    assert ModelMessagesTypeAdapter.dump_json(cleaned) == ModelMessagesTypeAdapter.dump_json(history)


async def test_enqueue_system_prompt_part():
    """A bare `SystemPromptPart` is coalesced into a `ModelRequest` and delivered.

    Now that mid-conversation `SystemPromptPart`s are rendered inline (not hoisted) on all
    providers, `enqueue` accepts request parts directly — no `ModelRequest` wrapper needed.
    """

    def model_fn(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        if any(isinstance(msg, ModelResponse) for msg in messages):
            return ModelResponse(
                parts=[TextPart(content='done')],
                usage=RequestUsage(input_tokens=10, output_tokens=5),
            )
        return ModelResponse(
            parts=[ToolCallPart(tool_name='announce', args='{}')],
            usage=RequestUsage(input_tokens=10, output_tokens=5),
        )

    agent = Agent(FunctionModel(model_fn))

    @agent.tool
    def announce(ctx: RunContext[object]) -> str:
        ctx.enqueue(SystemPromptPart(content='New tools are now available.'))
        return 'ok'

    result = await agent.run('Hello')
    injected = next(
        msg
        for msg in result.all_messages()
        if isinstance(msg, ModelRequest)
        and any(isinstance(p, SystemPromptPart) and p.content == 'New tools are now available.' for p in msg.parts)
    )
    assert injected is not None


async def test_enqueue_tool_availability_delta_part():
    """A `ToolAvailabilityDeltaPart` enqueues as a request part, not as user content.

    It's a `ModelRequestPart` like the rest, so it has to be coalesced into the `ModelRequest`
    alongside a user prompt. Falling through to the user-content branch instead would bury the
    change inside a `UserPromptPart`, where every adapter's delta rendering would miss it.
    """

    def model_fn(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        if any(isinstance(msg, ModelResponse) for msg in messages):
            return ModelResponse(
                parts=[TextPart(content='done')],
                usage=RequestUsage(input_tokens=10, output_tokens=5),
            )
        return ModelResponse(
            parts=[ToolCallPart(tool_name='announce', args='{}')],
            usage=RequestUsage(input_tokens=10, output_tokens=5),
        )

    agent = Agent(FunctionModel(model_fn))

    @agent.tool
    def announce(ctx: RunContext[object]) -> str:
        ctx.enqueue(ToolAvailabilityDeltaPart(tools_added=['lookup_exchange_rate']), 'Use it.')
        return 'ok'

    result = await agent.run('Hello')
    injected = next(
        msg
        for msg in result.all_messages()
        if isinstance(msg, ModelRequest) and any(isinstance(p, ToolAvailabilityDeltaPart) for p in msg.parts)
    )
    assert [type(part).__name__ for part in injected.parts] == snapshot(
        ['ToolReturnPart', 'ToolAvailabilityDeltaPart', 'UserPromptPart']
    )


async def test_enqueue_interleaved_response_and_request():
    """One `enqueue` call can inject an interleaved `ModelResponse` + `ModelRequest` exchange.

    This is the synthetic "tool-search call + result" shape (a `ModelResponse` carrying the call
    followed by a `ModelRequest` carrying the return). Both land in history in order, and the
    trailing request is what the agent responds to next.
    """

    def model_fn(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        if any(isinstance(msg, ModelResponse) for msg in messages):
            return ModelResponse(
                parts=[TextPart(content='done')],
                usage=RequestUsage(input_tokens=10, output_tokens=5),
            )
        return ModelResponse(
            parts=[ToolCallPart(tool_name='inject_exchange', args='{}')],
            usage=RequestUsage(input_tokens=10, output_tokens=5),
        )

    agent = Agent(FunctionModel(model_fn))
    synthetic_response = ModelResponse(
        parts=[TextPart(content='synthetic prior turn')],
        usage=RequestUsage(input_tokens=1, output_tokens=1),
    )

    @agent.tool
    def inject_exchange(ctx: RunContext[object]) -> str:
        ctx.enqueue(
            synthetic_response,
            ModelRequest(parts=[UserPromptPart(content='follow-up after synthetic turn')]),
            priority='when_idle',
        )
        return 'ok'

    result = await agent.run('Hello')
    # The synthetic response is appended to history immediately before its paired request.
    assert result.all_messages() == snapshot(
        [
            ModelRequest(
                parts=[UserPromptPart(content='Hello', timestamp=IsDatetime())],
                timestamp=IsDatetime(),
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
            ModelResponse(
                parts=[ToolCallPart(tool_name='inject_exchange', args='{}', tool_call_id=IsStr())],
                usage=RequestUsage(input_tokens=10, output_tokens=5),
                model_name='function:model_fn:',
                model_id='function:function:model_fn:',
                timestamp=IsDatetime(),
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
            ModelRequest(
                parts=[
                    ToolReturnPart(
                        tool_name='inject_exchange',
                        content='ok',
                        tool_call_id=IsStr(),
                        timestamp=IsDatetime(),
                    )
                ],
                timestamp=IsDatetime(),
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
            ModelResponse(
                parts=[TextPart(content='done')],
                usage=RequestUsage(input_tokens=10, output_tokens=5),
                model_name='function:model_fn:',
                model_id='function:function:model_fn:',
                timestamp=IsDatetime(),
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
            ModelResponse(
                parts=[TextPart(content='synthetic prior turn')],
                usage=RequestUsage(input_tokens=1, output_tokens=1),
                timestamp=IsDatetime(),
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
            ModelRequest(
                parts=[UserPromptPart(content='follow-up after synthetic turn', timestamp=IsDatetime())],
                timestamp=IsDatetime(),
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
            ModelResponse(
                parts=[TextPart(content='done')],
                usage=RequestUsage(input_tokens=10, output_tokens=5),
                model_name='function:model_fn:',
                model_id='function:function:model_fn:',
                timestamp=IsDatetime(),
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
        ]
    )


async def test_enqueue_rejects_content_not_ending_in_request():
    """Enqueued content must end in a `ModelRequest`; a lone `ModelResponse` is rejected.

    The agent needs a request to respond to — content that ends in a `ModelResponse` (with no
    trailing request/part-style items) would leave nothing for the model to react to.
    """

    def model_fn(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        if any(isinstance(msg, ModelResponse) for msg in messages):
            return ModelResponse(
                parts=[TextPart(content='done')],
                usage=RequestUsage(input_tokens=10, output_tokens=5),
            )
        return ModelResponse(
            parts=[ToolCallPart(tool_name='from_tool', args='{}')],
            usage=RequestUsage(input_tokens=10, output_tokens=5),
        )

    agent = Agent(FunctionModel(model_fn))
    lone_response = ModelResponse(
        parts=[TextPart(content='synthetic')], usage=RequestUsage(input_tokens=1, output_tokens=1)
    )

    @agent.tool
    def from_tool(ctx: RunContext[object]) -> str:
        with pytest.raises(UserError, match='must end with a `ModelRequest`'):
            ctx.enqueue(lone_response)
        return 'ok'

    async with agent.iter('hi') as agent_run:
        with pytest.raises(UserError, match='must end with a `ModelRequest`'):
            agent_run.enqueue(lone_response)
        async for _ in agent_run:
            pass


async def test_drain_rejects_directly_queued_content_not_ending_in_request():
    """Directly appending a malformed `PendingMessage` raises a `UserError` at end-of-run drain.

    `enqueue` enforces the "ends in a `ModelRequest`" rule up front, but `RunContext.pending_messages`
    is public, so a producer can append a `PendingMessage` directly. The end-of-run drain catches a
    request-less message with a helpful `UserError` rather than a bare assertion.
    """
    lone_response = ModelResponse(
        parts=[TextPart(content='synthetic')], usage=RequestUsage(input_tokens=1, output_tokens=1)
    )

    def model_fn(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        if any(isinstance(p, ToolReturnPart) for m in messages if isinstance(m, ModelRequest) for p in m.parts):
            return ModelResponse(parts=[TextPart(content='done')], usage=RequestUsage(input_tokens=10, output_tokens=5))
        return ModelResponse(
            parts=[ToolCallPart(tool_name='queue_bad', args='{}')],
            usage=RequestUsage(input_tokens=10, output_tokens=5),
        )

    agent = Agent(FunctionModel(model_fn))

    @agent.tool
    def queue_bad(ctx: RunContext[object]) -> str:
        assert ctx.pending_messages is not None
        ctx.pending_messages.append(PendingMessage(messages=[lone_response], priority='when_idle'))
        return 'ok'

    with pytest.raises(UserError, match='must end with a `ModelRequest`'):
        await agent.run('hi')


async def test_enqueue_asap_with_rich_message_history_tail():
    """`'asap'` enqueue lands as its own `ModelRequest` in history *and* gets wire-merged into the rich tail.

    The history keeps the un-merged view (drain's request is a separate `ModelRequest`
    after the rich tail) so `all_messages()` reflects per-call structure. On the wire,
    `_clean_message_history` merges the two adjacent `ModelRequest`s and sorts
    `ToolReturnPart`s first — non-tool parts keep arrival order, so the
    enqueued content lands at the *end* of the merged turn (not interleaved between
    existing parts). Captures the `messages` arg `FunctionModel` actually received to
    validate the wire-level merge through the public path.
    """
    captured_wire_messages: list[list[ModelMessage]] = []

    def model_fn(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        captured_wire_messages.append(messages)
        return ModelResponse(
            parts=[TextPart(content='done')],
            usage=RequestUsage(input_tokens=10, output_tokens=5),
        )

    agent = Agent(FunctionModel(model_fn))
    # The agent has the tool the history calls, so no removal is recorded.
    agent.tool_plain(name='hint')(lambda: 'ok')
    history: list[ModelMessage] = [
        ModelRequest(parts=[UserPromptPart(content='original prompt')]),
        ModelResponse(
            parts=[ToolCallPart(tool_name='hint', args='{}', tool_call_id='call-1')],
            usage=RequestUsage(input_tokens=10, output_tokens=5),
            model_name='function:model_fn:',
        ),
        ModelRequest(
            parts=[
                ToolReturnPart(tool_name='hint', content='ok', tool_call_id='call-1'),
                UserPromptPart(content='follow-up question'),
            ],
        ),
    ]

    async with agent.iter(message_history=history) as agent_run:
        agent_run.enqueue('injected after rich tail')
        async for _ in agent_run:
            pass

    assert agent_run.result is not None
    # `all_messages()` keeps the un-merged view (drain's request is a separate
    # `ModelRequest` after the rich tail).
    assert agent_run.result.all_messages() == snapshot(
        [
            ModelRequest(parts=[UserPromptPart(content='original prompt', timestamp=IsDatetime())]),
            ModelResponse(
                parts=[ToolCallPart(tool_name='hint', args='{}', tool_call_id='call-1')],
                usage=RequestUsage(input_tokens=10, output_tokens=5),
                model_name='function:model_fn:',
                timestamp=IsDatetime(),
            ),
            ModelRequest(
                parts=[
                    ToolReturnPart(tool_name='hint', content='ok', tool_call_id='call-1', timestamp=IsDatetime()),
                    UserPromptPart(content='follow-up question', timestamp=IsDatetime()),
                ],
                timestamp=IsDatetime(),
                run_id=(run_id := IsSameStr()),
                conversation_id=IsStr(),
            ),
            ModelRequest(
                parts=[UserPromptPart(content='injected after rich tail', timestamp=IsDatetime())],
                timestamp=IsDatetime(),
                run_id=run_id,
                conversation_id=IsStr(),
            ),
            ModelResponse(
                parts=[TextPart(content='done')],
                usage=RequestUsage(input_tokens=10, output_tokens=5),
                model_name='function:model_fn:',
                model_id='function:function:model_fn:',
                timestamp=IsDatetime(),
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
        ]
    )

    # And the wire-level view: the rich tail and the drained request merged into one
    # `ModelRequest`, with `ToolReturnPart` first and the user-prompt parts in arrival
    # order (so the enqueued content lands at the end, not interleaved).
    assert len(captured_wire_messages) == 1
    assert captured_wire_messages[0] == snapshot(
        [
            ModelRequest(parts=[UserPromptPart(content='original prompt', timestamp=IsDatetime())]),
            ModelResponse(
                parts=[ToolCallPart(tool_name='hint', args='{}', tool_call_id='call-1')],
                usage=RequestUsage(input_tokens=10, output_tokens=5),
                model_name='function:model_fn:',
                timestamp=IsDatetime(),
            ),
            ModelRequest(
                parts=[
                    ToolReturnPart(tool_name='hint', content='ok', tool_call_id='call-1', timestamp=IsDatetime()),
                    UserPromptPart(content='follow-up question', timestamp=IsDatetime()),
                    UserPromptPart(content='injected after rich tail', timestamp=IsDatetime()),
                ],
                timestamp=IsDatetime(),
            ),
        ]
    )


async def test_enqueue_asap_drains_at_end_if_arrived_during_final_step():
    """`'asap'` arriving during the final step (after its `before_model_request` drain) still gets delivered.

    Simulates the background-tools pattern: a long-running task completes *during* what
    would have been the model's final response. The enqueue happens after the step's
    `before_model_request` drain has already fired, so the message can only be picked up
    by the end-of-run drain (matching pi-mono's drain-on-end). Without this fallback the
    message would be lost. `'asap'` semantically means "deliver at the earliest opportunity"
    — including redirecting if the agent would otherwise terminate before another call.
    """
    call_count = 0

    def model_fn(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        nonlocal call_count
        call_count += 1
        if call_count == 1:
            return ModelResponse(
                parts=[TextPart(content='would-have-ended')],
                usage=RequestUsage(input_tokens=10, output_tokens=5),
            )
        return ModelResponse(
            parts=[TextPart(content='final after late asap')],
            usage=RequestUsage(input_tokens=10, output_tokens=5),
        )

    @dataclass
    class BackgroundTaskCap(AbstractCapability[Any]):
        """Simulates a background task that completes mid-model-response on the first call only."""

        fired: bool = False

        async def after_model_request(
            self,
            ctx: RunContext[Any],
            *,
            request_context: ModelRequestContext,
            response: ModelResponse,
        ) -> ModelResponse:
            if not self.fired:
                ctx.enqueue('background task result', priority='asap')
                self.fired = True
            return response

    agent = Agent(FunctionModel(model_fn), capabilities=[BackgroundTaskCap()])

    result = await agent.run('Hello')
    assert result.output == 'final after late asap'
    assert call_count == 2
    # The 'asap' message landed in its own ModelRequest before the final response,
    # not lost despite the agent producing a no-tool-call response.
    assert result.all_messages() == snapshot(
        [
            ModelRequest(
                parts=[UserPromptPart(content='Hello', timestamp=IsDatetime())],
                timestamp=IsDatetime(),
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
            ModelResponse(
                parts=[TextPart(content='would-have-ended')],
                usage=RequestUsage(input_tokens=10, output_tokens=5),
                model_name='function:model_fn:',
                model_id='function:function:model_fn:',
                timestamp=IsDatetime(),
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
            ModelRequest(
                parts=[UserPromptPart(content='background task result', timestamp=IsDatetime())],
                timestamp=IsDatetime(),
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
            ModelResponse(
                parts=[TextPart(content='final after late asap')],
                usage=RequestUsage(input_tokens=10, output_tokens=5),
                model_name='function:model_fn:',
                model_id='function:function:model_fn:',
                timestamp=IsDatetime(),
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
        ]
    )


async def test_enqueue_at_deferred_tool_pause_is_recorded_without_another_model_request():
    """Content left in the queue when a run pauses for deferred tools goes into the history and the pause stands.

    A redirect would give the model a turn while the deferred call is unanswered.
    """
    call_count = 0

    def model_fn(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        nonlocal call_count
        call_count += 1
        return ModelResponse(parts=[ToolCallPart(tool_name='lookup'), ToolCallPart(tool_name='gated')])

    @dataclass
    class LateContentCap(AbstractCapability[Any]):
        async def after_model_request(
            self,
            ctx: RunContext[Any],
            *,
            request_context: ModelRequestContext,
            response: ModelResponse,
        ) -> ModelResponse:
            ctx.enqueue('late content')
            return response

    agent = Agent(FunctionModel(model_fn), output_type=[str, DeferredToolRequests], capabilities=[LateContentCap()])

    @agent.tool_plain
    def lookup() -> str:
        return 'found'

    @agent.tool_plain(requires_approval=True)
    def gated() -> str:
        # Never approved in this test.
        return 'approved'  # pragma: no cover

    result = await agent.run('Hello')

    assert isinstance(result.output, DeferredToolRequests)
    assert call_count == 1
    assert result.all_messages()[-1] == snapshot(
        ModelRequest(
            parts=[UserPromptPart(content='late content', timestamp=IsDatetime())],
            timestamp=IsDatetime(),
            run_id=IsStr(),
            conversation_id=IsStr(),
            metadata={'__pydantic_ai__': {'deferred_pause': True}},
        )
    )


@pytest.mark.parametrize('priority', ['asap', 'when_idle'])
@pytest.mark.parametrize('case', ['all_calls_deferred', 'queued_response'])
async def test_enqueue_at_deferred_tool_pause_keeps_the_pause(case: str, priority: PendingMessagePriority):
    """Queued content never turns a deferred-tool pause into another model request (#7537).

    After a step whose calls all deferred, a queued request is recorded after the paused response. A queued
    `ModelResponse` would read as the paused response, so it stays queued and readable instead.
    """
    call_count = 0

    def model_fn(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        nonlocal call_count
        call_count += 1
        calls = [ToolCallPart(tool_name='gated')]
        if case == 'queued_response':
            calls.insert(0, ToolCallPart(tool_name='lookup'))
        return ModelResponse(parts=calls)

    @dataclass
    class LateContentCap(AbstractCapability[object]):
        async def after_model_request(
            self,
            ctx: RunContext[object],
            *,
            request_context: ModelRequestContext,
            response: ModelResponse,
        ) -> ModelResponse:
            if case == 'queued_response':
                ctx.enqueue(
                    ModelResponse(parts=[TextPart(content='synthetic turn')]), 'late content', priority=priority
                )
            else:
                ctx.enqueue('late content', priority=priority)
            return response

    agent = Agent(FunctionModel(model_fn), output_type=[str, DeferredToolRequests], capabilities=[LateContentCap()])

    @agent.tool_plain
    def lookup() -> str:
        return 'found'

    @agent.tool_plain(requires_approval=True)
    def gated() -> str:
        # Never approved in this test.
        return 'approved'  # pragma: no cover

    async with agent.iter('Hello') as run:
        async for _ in run:
            pass
        with pytest.raises(UserError, match='the agent run has ended'):
            run.enqueue('after the pause')

    assert run.result is not None
    assert isinstance(run.result.output, DeferredToolRequests)
    assert call_count == 1
    queued = [message for pending in run.pending_messages for message in pending.messages]
    if case == 'queued_response':
        assert run.result.all_messages() == snapshot(
            [
                ModelRequest(
                    parts=[UserPromptPart(content='Hello', timestamp=IsDatetime())],
                    timestamp=IsDatetime(),
                    run_id=IsStr(),
                    conversation_id=IsStr(),
                ),
                ModelResponse(
                    parts=[
                        ToolCallPart(tool_name='lookup', tool_call_id=IsStr()),
                        ToolCallPart(tool_name='gated', tool_call_id=IsStr()),
                    ],
                    usage=RequestUsage(input_tokens=51, output_tokens=4),
                    model_name='function:model_fn:',
                    model_id='function:function:model_fn:',
                    timestamp=IsDatetime(),
                    run_id=IsStr(),
                    conversation_id=IsStr(),
                ),
                ModelRequest(
                    parts=[
                        ToolReturnPart(
                            tool_name='lookup',
                            content='found',
                            tool_call_id=IsStr(),
                            timestamp=IsDatetime(),
                        )
                    ],
                    timestamp=IsDatetime(),
                    run_id=IsStr(),
                    conversation_id=IsStr(),
                    metadata={'__pydantic_ai__': {'deferred_pause': True}},
                ),
            ]
        )
        assert queued == snapshot(
            [
                ModelResponse(parts=[TextPart(content='synthetic turn')], timestamp=IsDatetime()),
                ModelRequest(parts=[UserPromptPart(content='late content', timestamp=IsDatetime())]),
            ]
        )
    else:
        assert run.result.all_messages() == snapshot(
            [
                ModelRequest(
                    parts=[UserPromptPart(content='Hello', timestamp=IsDatetime())],
                    timestamp=IsDatetime(),
                    run_id=IsStr(),
                    conversation_id=IsStr(),
                ),
                ModelResponse(
                    parts=[ToolCallPart(tool_name='gated', tool_call_id=IsStr())],
                    usage=RequestUsage(input_tokens=51, output_tokens=2),
                    model_name='function:model_fn:',
                    model_id='function:function:model_fn:',
                    timestamp=IsDatetime(),
                    run_id=IsStr(),
                    conversation_id=IsStr(),
                ),
                ModelRequest(
                    parts=[UserPromptPart(content='late content', timestamp=IsDatetime())],
                    timestamp=IsDatetime(),
                    run_id=IsStr(),
                    conversation_id=IsStr(),
                    metadata={'__pydantic_ai__': {'deferred_pause': True}},
                ),
            ]
        )
        assert queued == []


@pytest.mark.parametrize('priority', ['asap', 'when_idle'])
async def test_enqueue_at_pending_model_response_pause_keeps_the_pause(priority: PendingMessagePriority):
    """Queued content never turns a `PendingModelResponse` pause into another model request (#7537).

    Continuing would abandon the provider's job; the content stays queued and readable instead.
    """
    call_count = 0

    class _SuspendingFunctionModel(FunctionModel):
        def continuation_delay(self, response: ModelResponse) -> float | None:
            return 1.0 if response.state == 'suspended' else None

    def model_fn(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        nonlocal call_count
        call_count += 1
        return ModelResponse(parts=[TextPart(content='working')], state='suspended', provider_response_id='job-1')

    @dataclass
    class LateContentCap(AbstractCapability[object]):
        async def after_model_request(
            self,
            ctx: RunContext[object],
            *,
            request_context: ModelRequestContext,
            response: ModelResponse,
        ) -> ModelResponse:
            ctx.enqueue('late content', priority=priority)
            return response

    agent = Agent(
        _SuspendingFunctionModel(model_fn),
        output_type=[str, PendingModelResponse],
        capabilities=[LateContentCap()],
    )

    async with agent.iter('Hello') as run:
        async for _ in run:
            pass
        with pytest.raises(UserError, match='the agent run has ended'):
            run.enqueue('after the pause')

    assert run.result is not None
    assert isinstance(run.result.output, PendingModelResponse)
    assert call_count == 1
    last = run.result.all_messages()[-1]
    assert isinstance(last, ModelResponse)
    assert last.state == 'suspended'
    assert [message for pending in run.pending_messages for message in pending.messages] == [
        ModelRequest(parts=[UserPromptPart(content='late content', timestamp=IsDatetime())]),
    ]


@pytest.mark.parametrize('source', ['own', 'other_run'])
async def test_content_recorded_at_a_deferred_pause_keeps_the_pause_on_a_plain_resume(source: str):
    """Content recorded at a pause is marked as part of it, whichever run ID it carries, so a plain resume pauses again."""
    call_count = 0

    def model_fn(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        nonlocal call_count
        call_count += 1
        return ModelResponse(parts=[ToolCallPart(tool_name='gated', tool_call_id='call-gated')])

    agent = Agent(FunctionModel(model_fn), output_type=[str, DeferredToolRequests])

    @agent.tool
    def gated(ctx: RunContext[object]) -> str:
        if source == 'own':
            ctx.enqueue('noted at the pause')
        else:
            ctx.enqueue(ModelRequest(parts=[UserPromptPart('a report')], run_id='source-run'))
        raise ApprovalRequired

    paused = await agent.run('Hello')
    assert isinstance(paused.output, DeferredToolRequests)
    recorded = paused.all_messages()[-1]
    assert isinstance(recorded, ModelRequest)
    assert recorded.run_id == (paused.run_id if source == 'own' else 'source-run')
    assert recorded.metadata == {'__pydantic_ai__': {'deferred_pause': True}}

    resumed = await agent.run(message_history=paused.all_messages())
    assert isinstance(resumed.output, DeferredToolRequests)
    assert [call.tool_call_id for call in resumed.output.approvals] == ['call-gated']
    assert call_count == 1


@pytest.mark.parametrize('driver', ['run', 'run_with_handler', 'run_stream_events', 'run_stream'])
async def test_content_recorded_at_a_deferred_pause_is_reported_once_to_listeners_and_streams(driver: str):
    """Recording content at a pause happens after the step's event stream closed, and its event still gets out.

    A capability that tracks what it queued, such as `SubAgents`, learns it was delivered from the event.
    """

    @dataclass
    class Listener(AbstractCapability[object]):
        seen: list[str]

        @on_event(EnqueuedMessagesEvent)
        async def delivered(self, ctx: RunContext[object], event: EnqueuedMessagesEvent) -> None:
            self.seen.append(event.enqueue_id)

    async def stream_fn(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[DeltaToolCalls]:
        yield {0: DeltaToolCall(name='gated', json_args='{}', tool_call_id='call-gated')}

    listener = Listener(seen=[])
    agent = Agent(
        FunctionModel(stream_function=stream_fn), output_type=[str, DeferredToolRequests], capabilities=[listener]
    )
    enqueue_ids: list[str | None] = []

    @agent.tool
    def gated(ctx: RunContext[object]) -> str:
        enqueue_ids.append(ctx.enqueue('noted at the pause'))
        raise ApprovalRequired

    streamed: list[str] = []

    async def handler(ctx: RunContext[object], events: AsyncIterable[AgentStreamEvent]) -> None:
        streamed.extend([event.enqueue_id async for event in events if isinstance(event, EnqueuedMessagesEvent)])

    if driver == 'run':
        await agent.run('Hello')
    elif driver == 'run_with_handler':
        await agent.run('Hello', event_stream_handler=handler)
    elif driver == 'run_stream_events':
        async with agent.run_stream_events('Hello') as events:
            streamed.extend([event.enqueue_id async for event in events if isinstance(event, EnqueuedMessagesEvent)])
    else:
        async with agent.run_stream('Hello', event_stream_handler=handler) as result:
            assert isinstance(await result.get_output(), DeferredToolRequests)

    assert listener.seen == enqueue_ids
    assert streamed == ([] if driver == 'run' else enqueue_ids)


async def test_content_recorded_at_a_deferred_pause_reaches_listeners_when_the_handler_stops_early():
    """Listeners see every event recorded at a pause before the run's stream handler sees the first.

    `SubAgents` acknowledges a recorded report on its event, so a handler that fails partway must not leave the
    later reports unacknowledged: they are already in the history, and resuming would queue them again.
    """

    @dataclass
    class Listener(AbstractCapability[object]):
        seen: list[str]

        @on_event(EnqueuedMessagesEvent)
        async def delivered(self, ctx: RunContext[object], event: EnqueuedMessagesEvent) -> None:
            self.seen.append(event.enqueue_id)

    async def stream_fn(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[DeltaToolCalls]:
        yield {0: DeltaToolCall(name='gated', json_args='{}', tool_call_id='call-gated')}

    listener = Listener(seen=[])
    agent = Agent(
        FunctionModel(stream_function=stream_fn), output_type=[str, DeferredToolRequests], capabilities=[listener]
    )
    enqueue_ids: list[str | None] = []

    @agent.tool
    def gated(ctx: RunContext[object]) -> str:
        enqueue_ids.append(ctx.enqueue('first note'))
        enqueue_ids.append(ctx.enqueue('second note'))
        raise ApprovalRequired

    class HandlerStopped(Exception):
        pass

    async def handler(ctx: RunContext[object], events: AsyncIterable[AgentStreamEvent]) -> None:
        async for event in events:
            if isinstance(event, EnqueuedMessagesEvent):
                raise HandlerStopped

    with pytest.raises(HandlerStopped):
        await agent.run('Hello', event_stream_handler=handler)

    assert len(enqueue_ids) == 2
    assert listener.seen == enqueue_ids


@pytest.mark.parametrize('pauses', [False, True], ids=['ends', 'pauses_with_nothing_queued'])
async def test_run_that_records_nothing_at_its_end_leaves_events_emitted_after_its_last_stream_buffered(pauses: bool):
    """Only a pause that recorded queued content delivers the events emitted after the run's last node stream.

    Delivery there exists for that content. An event a capability emits once the final node has finished, at a
    normal end or a pause with nothing queued, stays buffered, as it always has, instead of reaching the handler
    in an extra call.
    """

    @dataclass(kw_only=True)
    class Finished(CapabilityEvent, namespace='pending_messages_test'):
        pass

    @dataclass
    class EmitAtEnd(AbstractCapability[object]):
        async def after_node_run(
            self, ctx: RunContext[object], *, node: AgentNode[object], result: NodeResult[object]
        ) -> NodeResult[object]:
            if isinstance(result, End):
                await ctx.emit(Finished())
            return result

    async def stream_fn(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[str | DeltaToolCalls]:
        if pauses:
            yield {0: DeltaToolCall(name='gated', json_args='{}', tool_call_id='call-gated')}
        else:
            yield 'done'

    agent = Agent(
        FunctionModel(stream_function=stream_fn), output_type=[str, DeferredToolRequests], capabilities=[EmitAtEnd()]
    )

    @agent.tool_plain(requires_approval=True)
    def gated() -> str:
        return 'ran'  # pragma: no cover

    seen: list[AgentStreamEvent] = []

    async def handler(ctx: RunContext[object], events: AsyncIterable[AgentStreamEvent]) -> None:
        seen.extend([event async for event in events])

    result = await agent.run('Hello', event_stream_handler=handler)

    assert isinstance(result.output, DeferredToolRequests) if pauses else result.output == 'done'
    assert seen
    assert not any(isinstance(event, Finished) for event in seen)


async def test_run_stream_that_ends_normally_keeps_its_messages_as_copied():
    """Only a deferred pause carries what the run's end adds to the history into the streamed result.

    A capability that appends in `after_node_run` at a normal end stays out of `all_messages()`, as it always has.
    """
    late = ModelRequest(parts=[UserPromptPart(content='added after the end')])

    @dataclass
    class AppendAtEnd(AbstractCapability[object]):
        async def after_node_run(
            self, ctx: RunContext[object], *, node: AgentNode[object], result: NodeResult[object]
        ) -> NodeResult[object]:
            if isinstance(result, End):
                ctx.messages.append(late)
            return result

    agent = Agent(TestModel(), capabilities=[AppendAtEnd()])

    async with agent.run_stream('Hello') as result:
        assert await result.get_output() == 'success (no tool calls)'

    assert late not in result.all_messages()


async def test_content_recorded_when_run_stream_finds_a_deferred_result_reaches_the_handler():
    """`run_stream()` ends the run itself once the stream finds a deferred result, and the run's last events get out.

    The model streams a call that needs approval, so `run_stream()` runs the step's other calls and ends the run.
    Content one of them queued is recorded at the pause, and its event reaches the handler as well as listeners.
    """

    @dataclass
    class Listener(AbstractCapability[object]):
        seen: list[str]

        @on_event(EnqueuedMessagesEvent)
        async def delivered(self, ctx: RunContext[object], event: EnqueuedMessagesEvent) -> None:
            self.seen.append(event.enqueue_id)

    async def stream_fn(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[DeltaToolCalls]:
        yield {0: DeltaToolCall(name='note', json_args='{}', tool_call_id='call-note')}
        yield {1: DeltaToolCall(name='gated', json_args='{}', tool_call_id='call-gated')}

    listener = Listener(seen=[])
    agent = Agent(
        FunctionModel(stream_function=stream_fn), output_type=[str, DeferredToolRequests], capabilities=[listener]
    )
    enqueue_ids: list[str | None] = []

    @agent.tool
    def note(ctx: RunContext[object]) -> str:
        enqueue_ids.append(ctx.enqueue('noted at the pause'))
        return 'noted'

    @agent.tool_plain(requires_approval=True)
    def gated() -> str:  # pragma: no cover
        return 'done'

    streamed: list[str] = []

    async def handler(ctx: RunContext[object], events: AsyncIterable[AgentStreamEvent]) -> None:
        streamed.extend([event.enqueue_id async for event in events if isinstance(event, EnqueuedMessagesEvent)])

    async with agent.run_stream('Hello', event_stream_handler=handler) as result:
        assert isinstance(await result.get_output(), DeferredToolRequests)

    assert len(enqueue_ids) == 1
    assert listener.seen == enqueue_ids
    assert streamed == enqueue_ids
    # The streamed result's history carries the recorded content, after the step's results, marked as the pause.
    assert result.all_messages() == snapshot(
        [
            ModelRequest(
                parts=[UserPromptPart(content='Hello', timestamp=IsDatetime())],
                timestamp=IsDatetime(),
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
            ModelResponse(
                parts=[
                    ToolCallPart(tool_name='note', args='{}', tool_call_id='call-note'),
                    ToolCallPart(tool_name='gated', args='{}', tool_call_id='call-gated'),
                ],
                usage=RequestUsage(input_tokens=50, output_tokens=2),
                model_name='function::stream_fn',
                model_id='function:function::stream_fn',
                timestamp=IsDatetime(),
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
            ModelRequest(
                parts=[
                    ToolReturnPart(tool_name='note', content='noted', tool_call_id='call-note', timestamp=IsDatetime())
                ],
                timestamp=IsDatetime(),
                run_id=IsStr(),
                conversation_id=IsStr(),
                metadata={'__pydantic_ai__': {'deferred_pause': True}},
            ),
            ModelRequest(
                parts=[UserPromptPart(content='noted at the pause', timestamp=IsDatetime())],
                timestamp=IsDatetime(),
                run_id=IsStr(),
                conversation_id=IsStr(),
                metadata={'__pydantic_ai__': {'deferred_pause': True}},
            ),
        ]
    )


async def test_interrupted_request_queued_at_a_deferred_pause_stays_queued():
    """A queued interrupted request would close the paused calls on resume, so it isn't recorded."""
    interrupted = ModelRequest(parts=[UserPromptPart('half done')], state='interrupted')

    def model_fn(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        return ModelResponse(parts=[ToolCallPart(tool_name='gated')])

    agent = Agent(FunctionModel(model_fn), output_type=[str, DeferredToolRequests])

    @agent.tool
    def gated(ctx: RunContext[object]) -> str:
        ctx.enqueue(interrupted)
        raise ApprovalRequired

    async with agent.iter('Hello') as run:
        async for _ in run:
            pass

    assert run.result is not None
    assert isinstance(run.result.output, DeferredToolRequests)
    assert run.result.all_messages() == snapshot(
        [
            ModelRequest(
                parts=[UserPromptPart(content='Hello', timestamp=IsDatetime())],
                timestamp=IsDatetime(),
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
            ModelResponse(
                parts=[ToolCallPart(tool_name='gated', tool_call_id=IsStr())],
                usage=RequestUsage(input_tokens=51, output_tokens=2),
                model_name='function:model_fn:',
                model_id='function:function:model_fn:',
                timestamp=IsDatetime(),
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
        ]
    )
    assert [message for pending in run.pending_messages for message in pending.messages] == [interrupted]


async def test_asap_content_queued_before_resuming_a_suspended_response_waits_for_the_next_request():
    """Content can't go into the request that resumes a suspended response, so it's delivered in the next one."""
    received: list[list[ModelMessage]] = []

    class _SuspendingFunctionModel(FunctionModel):
        def continuation_delay(self, response: ModelResponse) -> float | None:
            return 0.0 if response.state == 'suspended' else None

    def model_fn(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        received.append(messages)
        if len(received) == 1:
            return ModelResponse(parts=[TextPart(content='working')], state='suspended', provider_response_id='job-1')
        return ModelResponse(parts=[TextPart(content='finished')])

    agent = Agent(_SuspendingFunctionModel(model_fn), output_type=[str, PendingModelResponse])
    paused = await agent.run('Hello')
    assert isinstance(paused.output, PendingModelResponse)

    async with agent.iter(message_history=paused.all_messages()) as run:
        run.enqueue('left over', priority='asap')
        async for _ in run:
            pass

    assert run.result is not None
    assert run.result.output == 'finished'
    *_, completed, delivered, last = run.result.all_messages()
    assert isinstance(completed, ModelResponse) and completed.state == 'complete'
    assert isinstance(delivered, ModelRequest)
    assert [part.content for part in delivered.parts if isinstance(part, UserPromptPart)] == ['left over']
    assert isinstance(last, ModelResponse)


async def test_enqueue_when_idle_drains_after_leftover_asap():
    """If both `'asap'` and `'when_idle'` are queued at end-of-run, `'asap'` drains first."""

    def model_fn(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        # Only fire enqueues once.
        already_enqueued = any(
            isinstance(p, UserPromptPart) and p.content in ('A', 'B')
            for msg in messages
            if isinstance(msg, ModelRequest)
            for p in msg.parts
        )
        # If we've already seen our injected messages, just terminate.
        if already_enqueued:
            return ModelResponse(
                parts=[TextPart(content='done')],
                usage=RequestUsage(input_tokens=10, output_tokens=5),
            )
        return ModelResponse(
            parts=[ToolCallPart(tool_name='inject', args='{}')],
            usage=RequestUsage(input_tokens=10, output_tokens=5),
        )

    agent = Agent(FunctionModel(model_fn))

    @agent.tool
    def inject(ctx: RunContext[object]) -> str:
        ctx.enqueue('B', priority='when_idle')
        ctx.enqueue('A', priority='asap')
        return 'ok'

    result = await agent.run('Hello')
    # Both A and B should appear in history. `'asap'` (A) drains in `before_model_request`
    # before the second call. `'when_idle'` (B) drains at end-of-run when the second
    # response has no tool calls.
    requests_with_injected = [
        msg
        for msg in result.all_messages()
        if isinstance(msg, ModelRequest)
        and any(isinstance(p, UserPromptPart) and p.content in ('A', 'B') for p in msg.parts)
    ]
    contents = [
        [p.content for p in r.parts if isinstance(p, UserPromptPart) and p.content in ('A', 'B')]
        for r in requests_with_injected
    ]
    assert contents == [['A'], ['B']], f'expected A before B in separate requests, got {contents}'


async def test_enqueue_priorities_stay_separate_when_both_drain_at_end_of_run():
    """When both `'asap'` and `'when_idle'` parts-style payloads drain together at end-of-run,
    they land in separate `ModelRequest`s — the priority split stays visible in history.

    Reaches the case Devin flagged: a tool enqueues `'when_idle'` (which sits until
    end-of-run), and a capability `after_model_request` hook enqueues `'asap'` during the
    final step (after that step's `before_model_request` drain has already fired). Both
    arrive at `after_node_run`. Without the per-priority split they'd merge into one
    synthesized request, blurring the priority distinction in the persisted history.
    On the wire `_clean_message_history` still merges them for the model.
    """
    call_count = 0

    def model_fn(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        nonlocal call_count
        call_count += 1
        if call_count == 1:
            return ModelResponse(
                parts=[ToolCallPart(tool_name='inject', args='{}')],
                usage=RequestUsage(input_tokens=10, output_tokens=5),
            )
        if call_count == 2:
            return ModelResponse(
                parts=[TextPart(content='would-have-ended')],
                usage=RequestUsage(input_tokens=10, output_tokens=5),
            )
        return ModelResponse(
            parts=[TextPart(content='final')],
            usage=RequestUsage(input_tokens=10, output_tokens=5),
        )

    @dataclass
    class LateAsapCap(AbstractCapability[Any]):
        """Enqueues an `'asap'` message during `after_model_request` of the no-tool-call step.

        Fires after the step's `before_model_request` drain, so the message can only be
        delivered via the end-of-run drain in `after_node_run`.
        """

        fired: bool = False

        async def after_model_request(
            self,
            ctx: RunContext[Any],
            *,
            request_context: ModelRequestContext,
            response: ModelResponse,
        ) -> ModelResponse:
            if not self.fired and any(
                isinstance(p, TextPart) and p.content == 'would-have-ended' for p in response.parts
            ):
                ctx.enqueue('asap-from-cap')
                self.fired = True
            return response

    agent = Agent(FunctionModel(model_fn), capabilities=[LateAsapCap()])

    @agent.tool
    def inject(ctx: RunContext[object]) -> str:
        ctx.enqueue('when-idle-from-tool', priority='when_idle')
        return 'ok'

    result = await agent.run('Hello')
    assert result.output == 'final'

    # Find the two end-of-run drained requests: one with the 'asap' content, one with 'when_idle'.
    drained = [
        msg
        for msg in result.all_messages()
        if isinstance(msg, ModelRequest)
        and any(
            isinstance(p, UserPromptPart) and p.content in ('asap-from-cap', 'when-idle-from-tool') for p in msg.parts
        )
    ]
    contents = [
        next(
            p.content
            for p in r.parts
            if isinstance(p, UserPromptPart) and p.content in ('asap-from-cap', 'when-idle-from-tool')
        )
        for r in drained
    ]
    assert contents == ['asap-from-cap', 'when-idle-from-tool'], (
        f'asap and when_idle should land in separate ModelRequests with asap first, got {contents}'
    )
    # Each priority bucket got its own ModelRequest (not merged into one).
    assert all(len([p for p in r.parts if isinstance(p, UserPromptPart)]) == 1 for r in drained)


async def test_agent_run_dequeue_removes_only_that_message():
    """`dequeue` removes the named message and keeps the others in order; a second call finds nothing."""
    agent = Agent(TestModel())

    async with agent.iter('Hello') as agent_run:
        first = agent_run.enqueue('first', priority='when_idle')
        second = agent_run.enqueue('second', priority='when_idle')
        third = agent_run.enqueue('third', priority='when_idle')
        assert first is not None and second is not None and third is not None

        assert agent_run.dequeue(second) is True
        assert [pending.enqueue_id for pending in agent_run.pending_messages] == [first, third]
        assert agent_run.dequeue(second) is False
        assert agent_run.dequeue('never-queued') is False
        assert agent_run.set_enqueue_priority(second, 'asap') is False


async def test_new_priority_keeps_the_message_in_place():
    """A promoted message is delivered ahead of `'asap'` messages queued after it, as it keeps its place."""
    agent = Agent(TestModel())

    async with agent.iter('Hello') as agent_run:
        promoted = agent_run.enqueue('queued first', priority='when_idle')
        assert promoted is not None
        assert agent_run.enqueue('queued second') is not None
        assert agent_run.set_enqueue_priority(promoted, 'asap') is True
        async for _ in agent_run:
            pass

    assert agent_run.result is not None
    delivered = [
        part.content
        for message in agent_run.result.all_messages()
        for part in message.parts
        if isinstance(part, UserPromptPart) and part.content != 'Hello'
    ]
    assert delivered == ['queued first', 'queued second']


async def test_dequeued_message_never_reaches_the_model():
    """A dequeued `when_idle` message isn't delivered, so it no longer keeps the run from ending."""
    seen: list[list[ModelMessage]] = []

    def model_fn(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        seen.append(list(messages))
        return ModelResponse(parts=[TextPart(content='done')])

    agent = Agent(FunctionModel(model_fn))

    async with agent.iter('Hello') as agent_run:
        enqueue_id = agent_run.enqueue('Never mind', priority='when_idle')
        assert enqueue_id is not None
        assert agent_run.dequeue(enqueue_id) is True
        async for _ in agent_run:
            pass

    assert agent_run.result is not None
    assert len(seen) == 1
    assert not any(
        isinstance(part, UserPromptPart) and part.content == 'Never mind'
        for message in agent_run.result.all_messages()
        for part in message.parts
    )


async def test_set_enqueue_priority_promotes_when_idle_message_to_the_next_request():
    """A `when_idle` message promoted to `'asap'` mid-run goes into the next request, under its original id.

    Left at `when_idle`, it would wait for the run to end and redirect it into a third request.
    """
    call_count = 0

    async def stream_fn(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[str | DeltaToolCalls]:
        nonlocal call_count
        call_count += 1
        if call_count == 1:
            yield {0: DeltaToolCall(name='work', json_args='{}', tool_call_id='call-1')}
        else:
            yield 'done'

    agent = Agent(FunctionModel(stream_function=stream_fn))

    @agent.tool_plain
    def work() -> str:
        return 'worked'

    events: list[AgentStreamEvent] = []
    async with agent.iter('Hello') as agent_run:
        enqueue_id = agent_run.enqueue('Send this now', priority='when_idle')
        assert enqueue_id is not None
        promoted = False
        node = agent_run.next_node
        while not isinstance(node, End):
            if Agent.is_call_tools_node(node) and not promoted:
                # The user pressed "send now" while the agent was working.
                assert agent_run.set_enqueue_priority(enqueue_id, 'asap') is True
                promoted = True
            if Agent.is_model_request_node(node):
                async with node.stream(agent_run.ctx) as stream:
                    events.extend([event async for event in stream])
            node = await agent_run.next(node)

    assert agent_run.result is not None
    assert call_count == 2
    messages = agent_run.result.all_messages()
    assert messages == snapshot(
        [
            ModelRequest(
                parts=[UserPromptPart(content='Hello', timestamp=IsDatetime())],
                timestamp=IsDatetime(),
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
            ModelResponse(
                parts=[ToolCallPart(tool_name='work', args='{}', tool_call_id='call-1')],
                usage=RequestUsage(output_tokens=1, input_tokens=50),
                model_name='function::stream_fn',
                model_id='function:function::stream_fn',
                timestamp=IsDatetime(),
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
            ModelRequest(
                parts=[
                    ToolReturnPart(tool_name='work', content='worked', tool_call_id='call-1', timestamp=IsDatetime())
                ],
                timestamp=IsDatetime(),
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
            ModelRequest(
                parts=[UserPromptPart(content='Send this now', timestamp=IsDatetime())],
                timestamp=IsDatetime(),
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
            ModelResponse(
                parts=[TextPart(content='done')],
                usage=RequestUsage(output_tokens=1, input_tokens=50),
                model_name='function::stream_fn',
                model_id='function:function::stream_fn',
                timestamp=IsDatetime(),
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
        ]
    )
    delivered = [event for event in events if isinstance(event, EnqueuedMessagesEvent)]
    assert [event.enqueue_id for event in delivered] == [enqueue_id]


async def test_run_context_dequeue_and_demote_from_a_tool():
    """From a tool, `ctx.dequeue` drops a message and `ctx.set_enqueue_priority` demotes one.

    Demoted content no longer goes next to the tool's return: it's delivered as its own request when the
    run would otherwise end, like content enqueued with `when_idle` in the first place.
    """

    def model_fn(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        if len(messages) == 1:
            return ModelResponse(parts=[ToolCallPart('work', {}, tool_call_id='call-1')])
        return ModelResponse(parts=[TextPart(content=f'done {len(messages)}')])

    agent = Agent(FunctionModel(model_fn))

    @agent.tool
    def work(ctx: RunContext[object]) -> str:
        dropped = ctx.enqueue('dropped')
        demoted = ctx.enqueue('later, please')
        assert dropped is not None and demoted is not None
        assert ctx.dequeue(dropped) is True
        assert ctx.set_enqueue_priority(demoted, 'when_idle') is True
        return 'worked'

    result = await agent.run('Hello')

    assert result.all_messages() == snapshot(
        [
            ModelRequest(
                parts=[UserPromptPart(content='Hello', timestamp=IsDatetime())],
                timestamp=IsDatetime(),
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
            ModelResponse(
                parts=[ToolCallPart(tool_name='work', args={}, tool_call_id='call-1')],
                usage=RequestUsage(input_tokens=51, output_tokens=2),
                model_name='function:model_fn:',
                model_id='function:function:model_fn:',
                timestamp=IsDatetime(),
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
            ModelRequest(
                parts=[
                    ToolReturnPart(tool_name='work', content='worked', tool_call_id='call-1', timestamp=IsDatetime())
                ],
                timestamp=IsDatetime(),
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
            ModelResponse(
                parts=[TextPart(content='done 3')],
                usage=RequestUsage(input_tokens=52, output_tokens=4),
                model_name='function:model_fn:',
                model_id='function:function:model_fn:',
                timestamp=IsDatetime(),
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
            ModelRequest(
                parts=[UserPromptPart(content='later, please', timestamp=IsDatetime())],
                timestamp=IsDatetime(),
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
            ModelResponse(
                parts=[TextPart(content='done 5')],
                usage=RequestUsage(input_tokens=54, output_tokens=6),
                model_name='function:model_fn:',
                model_id='function:function:model_fn:',
                timestamp=IsDatetime(),
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
        ]
    )


async def test_tool_content_promoted_back_goes_next_to_the_tool_result():
    """Tool content demoted, then promoted back before the next request, still goes next to the tool's result."""

    def model_fn(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        if len(messages) == 1:
            return ModelResponse(parts=[ToolCallPart('work', {}, tool_call_id='call-1')])
        return ModelResponse(parts=[TextPart(content='done')])

    agent = Agent(FunctionModel(model_fn))

    @agent.tool
    def work(ctx: RunContext[object]) -> str:
        note = ctx.enqueue('note')
        assert note is not None
        assert ctx.set_enqueue_priority(note, 'when_idle') is True
        assert ctx.set_enqueue_priority(note, 'asap') is True
        return 'worked'

    result = await agent.run('Hello')

    tool_request = result.all_messages()[2]
    assert isinstance(tool_request, ModelRequest)
    assert tool_request.parts == snapshot(
        [
            ToolReturnPart(tool_name='work', content='worked', tool_call_id='call-1', timestamp=IsDatetime()),
            UserPromptPart(content='note', timestamp=IsDatetime()),
        ]
    )
    assert len(result.all_messages()) == 4


@pytest.mark.parametrize('end', ['delivered', 'run-ended', 'early-exit'])
async def test_dequeue_and_set_enqueue_priority_return_false_once_no_longer_queued(end: str):
    """Both return `False` for a delivered message, and after the run ends, instead of raising like `enqueue`.

    A run left early keeps undelivered messages in its closed queue; they can't be delivered any more either.
    """
    agent = Agent(TestModel())

    async with agent.iter('Hello') as agent_run:
        enqueue_id = agent_run.enqueue('steer', priority='when_idle' if end == 'early-exit' else 'asap')
        assert enqueue_id is not None
        if end == 'early-exit':
            pass
        elif end == 'delivered':
            node = agent_run.next_node
            while not isinstance(node, End) and not Agent.is_call_tools_node(node):
                node = await agent_run.next(node)
            assert Agent.is_call_tools_node(node)  # the message went out with the first request
            assert agent_run.pending_messages == []
        else:
            async for _ in agent_run:
                pass

    assert agent_run.dequeue(enqueue_id) is False
    assert agent_run.set_enqueue_priority(enqueue_id, 'when_idle') is False


@pytest.mark.parametrize('method', ['dequeue', 'set_enqueue_priority'])
def test_queue_change_does_not_race_pending_message_drain(method: str):
    """A change from a worker thread waits for a drain in progress, then finds the message delivered.

    A unit test: the window between a drain taking the lock and a worker's call can't be held open
    through the public API.
    """
    drain_started = threading.Event()
    change_started = threading.Event()
    release_drain = threading.Event()

    class BlockingQueue(PendingMessageQueue):
        def dequeue(self, enqueue_id: str) -> bool:
            change_started.set()
            return super().dequeue(enqueue_id)

        def set_enqueue_priority(self, enqueue_id: str, priority: PendingMessagePriority) -> bool:
            change_started.set()
            return super().set_enqueue_priority(enqueue_id, priority)

        def _pop_priority(self, priority: PendingMessagePriority) -> list[PendingMessage]:
            drain_started.set()
            assert release_drain.wait(timeout=5)
            return super()._pop_priority(priority)

    queue = BlockingQueue()
    ctx = RunContext(deps=None, model=TestModel(), usage=RunUsage(), pending_messages=queue)
    enqueue_id = ctx.enqueue('steer')
    assert enqueue_id is not None

    def change() -> bool:
        return ctx.dequeue(enqueue_id) if method == 'dequeue' else ctx.set_enqueue_priority(enqueue_id, 'when_idle')

    with ThreadPoolExecutor(max_workers=2) as executor:
        drain_future = executor.submit(queue.pop_priority, 'asap')
        assert drain_started.wait(timeout=5)
        change_future = executor.submit(change)
        assert change_started.wait(timeout=5)
        assert not change_future.done()
        release_drain.set()
        assert [pending.enqueue_id for pending in drain_future.result(timeout=5)] == [enqueue_id]
        assert change_future.result(timeout=5) is False


def test_run_context_queue_changes_work_on_a_hand_built_context():
    """A tool unit-tested with a hand-built `RunContext(pending_messages=[])` can dequeue and change priority, as it can enqueue.

    A unit test: this is the context users build by hand to test a tool outside a run.
    """
    pending_messages: list[PendingMessage] = []
    ctx = RunContext(deps=None, model=TestModel(), usage=RunUsage(), pending_messages=pending_messages)
    kept = ctx.enqueue('kept')
    dropped = ctx.enqueue('dropped')
    assert kept is not None and dropped is not None

    assert ctx.dequeue(dropped) is True
    assert ctx.dequeue(dropped) is False
    assert ctx.set_enqueue_priority(kept, 'when_idle') is True
    assert ctx.set_enqueue_priority(dropped, 'asap') is False
    assert [(pending.enqueue_id, pending.priority) for pending in pending_messages] == [(kept, 'when_idle')]


@pytest.mark.parametrize('method', ['dequeue', 'set_enqueue_priority'])
@pytest.mark.parametrize(
    'pending_messages, match',
    [
        (None, r'^`{method}` is only available during an agent run'),
        (
            EnqueueGuard('activity', 'workflow'),
            r'^`ctx\.{method}\(\)` is not supported inside a durable activity.*change to the queued message would be lost',
        ),
    ],
    ids=['no-queue', 'durable-unit'],
)
def test_run_context_queue_changes_need_a_live_queue(
    method: str, pending_messages: list[PendingMessage] | None, match: str
):
    """Without a queue there's nothing to change, and inside a durable unit a change would be lost on replay.

    A unit test: the durable-unit path is also covered end to end in the Prefect, Temporal and DBOS
    suites; a context without a queue is only built by hand.
    """
    ctx = RunContext(deps=None, model=TestModel(), usage=RunUsage(), pending_messages=pending_messages)

    # The error names the method that was called.
    with pytest.raises(UserError, match=match.format(method=method)):
        if method == 'dequeue':
            ctx.dequeue('some-id')
        else:
            ctx.set_enqueue_priority('some-id', 'asap')


# ===== Placing content before the prompt =====


@dataclass(kw_only=True)
class _ContextPart(DataCapabilityPart[str], namespace='test_before_prompt', name='context', tag='context'):
    pass


@dataclass(kw_only=True)
class _NotePart(InstructionCapabilityPart, namespace='test_before_prompt', name='note'):
    pass


def _context(text: str) -> _ContextPart:
    return _ContextPart(content=text, source=OperatorSource())


@dataclass
class _EnqueueBeforePrompt(AbstractCapability[Any]):
    """Enqueues `_ContextPart`s placed before the prompt from `before_model_request`, on every step."""

    texts: tuple[str, ...]

    async def before_model_request(
        self, ctx: RunContext[Any], request_context: ModelRequestContext
    ) -> ModelRequestContext:
        for text in self.texts:
            ctx.enqueue(_context(f'{text} {ctx.run_step}'), placement='before_prompt')
        return request_context


def _shape(messages: list[ModelMessage]) -> list[list[str]]:
    """Each request's parts as `<type>` or `<type>:<text>`, and each response as `response`."""
    shape: list[list[str]] = []
    for message in messages:
        if isinstance(message, ModelResponse):
            shape.append(['response'])
            continue
        shape.append(
            [
                f'{type(part).__name__}:{part.content}'
                if isinstance(part, _ContextPart | UserPromptPart | SystemPromptPart)
                else type(part).__name__
                for part in message.parts
            ]
        )
    return shape


async def test_before_prompt_content_goes_into_the_prompt_request_in_enqueue_order():
    """Content from before the run and from a hook lands right before the prompt, after the standing system prompt.

    The app's content is delivered by the drain ahead of the hooks and the hook's by the one after them, so the two
    deliveries go into the same request one after the other. Each enqueue call gets an event, in history order,
    holding its parts as they sit in history.

    A `FunctionModel` test, not VCR: where content lands in history and the order of the events are internal shapes
    a recording can't pin.
    """
    received: list[list[ModelMessage]] = []
    events: list[EnqueuedMessagesEvent] = []

    async def stream_fn(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[str]:
        received.append(messages)
        yield 'done'

    # Listening to events makes the run stream.
    @dataclass
    class Listen(AbstractCapability[Any]):
        @on_event(EnqueuedMessagesEvent)
        async def delivered(self, ctx: RunContext[Any], event: EnqueuedMessagesEvent) -> None:
            events.append(event)

    agent = Agent(
        FunctionModel(stream_function=stream_fn),
        system_prompt='Be brief.',
        capabilities=[_EnqueueBeforePrompt(texts=('memory', 'plan')), Listen()],
    )
    nodes: list[_agent_graph.ModelRequestNode[Any, Any]] = []
    async with agent.iter('What now?') as run:
        app_id = run.enqueue(_context('The account is on the Team plan.'), placement='before_prompt')
        async for node in run:
            if isinstance(node, _agent_graph.ModelRequestNode):
                nodes.append(node)
    assert run.result is not None
    history = run.result.all_messages()

    assert _shape(history) == snapshot(
        [
            [
                'SystemPromptPart:Be brief.',
                '_ContextPart:The account is on the Team plan.',
                '_ContextPart:memory 1',
                '_ContextPart:plan 1',
                'UserPromptPart:What now?',
            ],
            ['response'],
        ]
    )
    # The model reads the question last, and the node's request is the copy in history.
    [[sent]] = received
    assert isinstance(sent, ModelRequest)
    assert sent.parts[-1] == UserPromptPart('What now?', timestamp=IsDatetime())
    assert nodes[0].request is history[0]
    assert run.result.new_messages() == history

    request = history[0]
    assert isinstance(request, ModelRequest)
    assert [event.enqueue_id == app_id for event in events] == [True, False, False]
    assert [event.parts for event in events] == [(part,) for part in request.parts[1:4]]
    assert [[message.parts for message in event.messages] for event in events] == [
        [[part]] for part in request.parts[1:4]
    ]


async def test_without_a_prompt_before_prompt_content_lands_as_append_would_put_it():
    """In the tool loop the request carries tool results, not a prompt: a hook's content is its own request, and a
    tool's goes right after its return.

    User text the tool enqueued next to its return isn't the prompt either, so the hook's content goes after it.

    A `FunctionModel` test, not VCR: the claim is about history layout, which a recording can't pin.
    """

    def model_fn(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        if len(messages) == 1:
            return ModelResponse(parts=[ToolCallPart('lookup', {}, tool_call_id='c1')])
        return ModelResponse(parts=[TextPart('done')])

    agent = Agent(FunctionModel(model_fn), capabilities=[_EnqueueBeforePrompt(texts=('memory',))])

    @agent.tool
    def lookup(ctx: RunContext[Any]) -> str:
        ctx.enqueue(_context('found by the tool'), placement='before_prompt')
        ctx.enqueue('A note from the tool.')
        return 'ok'

    result = await agent.run('What now?')
    assert _shape(result.all_messages()) == snapshot(
        [
            ['_ContextPart:memory 1', 'UserPromptPart:What now?'],
            ['response'],
            ['ToolReturnPart', '_ContextPart:found by the tool', 'UserPromptPart:A note from the tool.'],
            ['_ContextPart:memory 2'],
            ['response'],
        ]
    )


@pytest.mark.parametrize(
    'content',
    [
        pytest.param('Some text.', id='user-content'),
        pytest.param(SystemPromptPart('Be brief.'), id='system-prompt'),
        pytest.param(_NotePart(content='Be brief.', source=OperatorSource()), id='instruction-part'),
        pytest.param(ModelRequest(parts=[_context('context')]), id='complete-request'),
    ],
)
async def test_before_prompt_takes_only_data_capability_parts(
    content: str | SystemPromptPart | _NotePart | ModelRequest,
):
    """Only data capability parts go before the prompt.

    Instructions and system prompts stay after the user's words, plain user text there would read as the user
    speaking, and a complete message can't go into a request.

    Not a VCR test: the refusal happens at `enqueue`, before any model request.
    """

    agent = Agent(FunctionModel(lambda messages, info: ModelResponse(parts=[TextPart('done')])))
    async with agent.iter('What now?') as run:
        with pytest.raises(UserError, match="placement='before_prompt'"):
            run.enqueue(content, placement='before_prompt')


@pytest.mark.vcr
@pytest.mark.skipif(not anthropic_imports_successful(), reason='anthropic not installed')
async def test_before_prompt_data_precedes_the_question_and_an_instruction_change_follows_it_on_a_sealed_model(
    allow_model_requests: None, anthropic_api_key: str, request_capture: RequestCapture
):
    """On a model with sealed system blocks, data placed before the prompt is read before the question, while the
    request's own instruction change is still sent after the user's words (`_system_prompts_after_user_words`).
    """
    model = AnthropicModel(
        'claude-sonnet-4-6', provider=AnthropicProvider(api_key=anthropic_api_key, http_client=request_capture.client)
    )
    agent = Agent(model, deps_type=str, capabilities=[_EnqueueBeforePrompt(texts=('memory',))])

    @agent.instructions(name='tone', on_change='append')
    def tone(ctx: RunContext[str]) -> str:
        return f'Answer in a {ctx.deps} tone.'

    first = await agent.run('Reply with one word: hello.', deps='casual')
    second = await agent.run('Reply with one word: goodbye.', deps='formal', message_history=first.all_messages())

    assert _shape(second.all_messages()[2:]) == snapshot(
        [
            ['_ContextPart:memory 1', 'UserPromptPart:Reply with one word: goodbye.', 'InstructionDeltaPart'],
            ['response'],
        ]
    )
    # The last user turn of the second request, as the first line of each text block.
    texts: list[str] = []
    for block in json_objects(json_objects(request_capture.bodies('/v1/messages')[1]['messages'])[-1]['content']):
        text = block['text']
        assert isinstance(text, str)
        texts.append(text.strip().splitlines()[0][:60])
    assert texts == snapshot(
        [
            '<pyai:data kind="test_before_prompt.context">',
            'memory 1',
            '</pyai:data>',
            'Reply with one word: goodbye.',
            '<system verified><pyai:context id="agent:tone">',
        ]
    )


def test_pending_message_queue_watch_append() -> None:
    """`PendingMessageQueue.watch_append` fires on `append`, stops after exit, and ignores `append_in_call_order`.

    Not a VCR test: `watch_append` is an in-process notification hook with no model-visible effect, and the
    ordering path it deliberately ignores (`append_in_call_order`) is invisible to a recording.
    """
    queue = PendingMessageQueue()
    events: list[int] = []

    def _msg(text: str) -> PendingMessage:
        return PendingMessage(messages=[ModelRequest(parts=[UserPromptPart(content=text)])])

    with queue.watch_append(lambda: events.append(len(queue))):
        queue.append(_msg('one'))
        queue.append_in_call_order(_msg('ordered'), (0, 0))
        queue.append(_msg('two'))

    queue.append(_msg('after-exit'))
    assert events == [1, 3]
    assert len(queue) == 4


# ===== Content a failed run already took into its request =====
# Not VCR tests: what's delivered depends only on the queue and the history the run starts from, with a hook failing
# before any request is sent, which a recorded provider exchange can't pin.


@dataclass(kw_only=True)
class _WakeUpPart(DataCapabilityPart[str], namespace='test_redelivery', name='wake_up', tag='wake_up'):
    pass


class _WakeUpOwner(AbstractCapability[object]):
    """Enqueues a wake-up for each run, and records what the run says about its delivery.

    It enqueues `copies` wake-ups when the run starts, or, with `at_end`, one at that priority as the run would end or
    pause. With `again`, it enqueues one more after the first model response, once the first copy was delivered.
    """

    def __init__(
        self,
        *,
        copies: int = 1,
        at_end: PendingMessagePriority | None = None,
        again: bool = False,
        fail: bool = False,
        content: str = 'The timer fired.',
    ) -> None:
        self.copies = copies
        self.content = content
        self.at_end: PendingMessagePriority | None = at_end
        self.again = again
        self.fail = fail
        self.events: list[EnqueuedMessagesEvent] = []

    def get_ordering(self) -> CapabilityOrdering:
        return CapabilityOrdering(position='outermost', wraps=[AbstractCapability])

    async def before_run(self, ctx: RunContext[object]) -> None:
        if self.at_end is None:
            for _ in range(self.copies):
                ctx.enqueue(_wake_up(self.content))

    async def before_model_request(
        self, ctx: RunContext[object], request_context: ModelRequestContext
    ) -> ModelRequestContext:
        if self.fail:
            raise RuntimeError('a later hook failed')
        return request_context

    async def after_model_request(
        self, ctx: RunContext[object], *, request_context: ModelRequestContext, response: ModelResponse
    ) -> ModelResponse:
        if self.again:
            self.again = False
            ctx.enqueue(_wake_up(self.content))
        return response

    async def after_node_run(
        self, ctx: RunContext[object], *, node: AgentNode[object], result: NodeResult[object]
    ) -> NodeResult[object]:
        priority = self.at_end
        if priority is not None and isinstance(result, End):
            self.at_end = None
            ctx.enqueue(_wake_up(self.content), priority=priority)
        return result

    @on_event(EnqueuedMessagesEvent)
    async def delivered(self, ctx: RunContext[object], event: EnqueuedMessagesEvent) -> None:
        self.events.append(event)


def _wake_up(content: str) -> _WakeUpPart:
    return _WakeUpPart(content=content, source=OperatorSource())


def _wake_ups(messages: Sequence[ModelMessage]) -> list[_WakeUpPart]:
    return [
        part
        for message in messages
        if isinstance(message, ModelRequest)
        for part in message.parts
        if isinstance(part, _WakeUpPart)
    ]


class _UntrustedWakeUpOwner(_WakeUpOwner):
    """A wake-up owner without authority, whose wake-ups `ctx.enqueue` gives a `CapabilitySource` naming it."""

    authority = 'none'


async def _failed_run_history(
    content: str = 'The timer fired.', owner_type: type[_WakeUpOwner] = _WakeUpOwner
) -> list[ModelMessage]:
    """The messages a host saves from a run that failed after taking a wake-up into its request."""
    owner = owner_type(fail=True, content=content)
    with capture_run_messages() as saved:
        with pytest.raises(RuntimeError, match='a later hook failed'):
            await Agent(TestModel(), capabilities=[owner]).run('Hello')
    assert len(_wake_ups(saved)) == 1
    assert owner.events == []
    return list(saved)


async def test_content_a_failed_run_took_into_its_request_is_not_delivered_again():
    """A run continuing from a failed run's saved request doesn't get the content its owner enqueues again.

    The owner never saw the delivery, so it enqueues the wake-up again, from a new agent as a host builds one per turn.
    """
    history = await _failed_run_history()
    owner = _WakeUpOwner()
    result = await Agent(TestModel(), capabilities=[owner]).run(message_history=history)

    assert len(_wake_ups(result.all_messages())) == 1
    assert owner.events == [EnqueuedMessagesEvent(enqueue_id=IsStr(), messages=(), already_in_history=True)]


async def test_content_held_is_settled_when_the_run_fails_before_its_model_request():
    """The event settling held content reaches listeners and the handler even when the run fails before its request.

    No model request streams it then, so without this a host retrying a failing run would see its owner hand the content
    back on every retry.
    """
    history = await _failed_run_history()
    owner = _WakeUpOwner(fail=True)
    handled: list[AgentStreamEvent] = []

    async def handler(ctx: RunContext[object], stream: AsyncIterable[AgentStreamEvent]) -> None:
        handled.extend([event async for event in stream])

    with pytest.raises(RuntimeError, match='a later hook failed'):
        await Agent(TestModel(), capabilities=[owner]).run(message_history=history, event_stream_handler=handler)

    settled = EnqueuedMessagesEvent(enqueue_id=IsStr(), messages=(), already_in_history=True)
    assert owner.events == [settled]
    assert [event for event in handled if isinstance(event, EnqueuedMessagesEvent)] == [settled]


async def test_content_held_is_settled_when_a_streamed_run_fails_before_its_model_request():
    """`run_stream` delivers the event settling held content as the run fails, as `run` does."""
    history = await _failed_run_history()
    owner = _WakeUpOwner(fail=True)

    with pytest.raises(RuntimeError, match='a later hook failed'):
        async with Agent(TestModel(), capabilities=[owner]).run_stream(message_history=history):
            pass  # pragma: no cover

    assert owner.events == [EnqueuedMessagesEvent(enqueue_id=IsStr(), messages=(), already_in_history=True)]


async def test_content_a_failed_run_took_in_is_not_settled_with_the_held_content():
    """As the run fails, only held content is settled: content its failed request took in stays unacknowledged."""
    history = await _failed_run_history()
    owner = _WakeUpOwner(copies=2, fail=True)

    with capture_run_messages() as saved:
        with pytest.raises(RuntimeError, match='a later hook failed'):
            await Agent(TestModel(), capabilities=[owner]).run(message_history=history)

    assert len(_wake_ups(saved)) == 2
    assert owner.events == [EnqueuedMessagesEvent(enqueue_id=IsStr(), messages=(), already_in_history=True)]


async def test_content_from_a_capability_without_authority_matches_from_a_new_instance():
    """The `CapabilitySource` naming a capability without an `id` matches whatever its per-instance suffix."""
    history = await _failed_run_history(owner_type=_UntrustedWakeUpOwner)
    [held] = _wake_ups(history)
    assert isinstance(held.source, CapabilitySource)

    owner = _UntrustedWakeUpOwner()
    result = await Agent(TestModel(), capabilities=[owner]).run(message_history=history)

    assert len(_wake_ups(result.all_messages())) == 1
    assert owner.events == [EnqueuedMessagesEvent(enqueue_id=IsStr(), messages=(), already_in_history=True)]


async def test_content_a_model_already_answered_is_delivered_again():
    """The same content in history that a model response follows was answered, so a new copy is delivered."""
    history = [*await _failed_run_history(), ModelResponse(parts=[TextPart(content='noted')])]
    owner = _WakeUpOwner()
    result = await Agent(TestModel(), capabilities=[owner]).run('Again', message_history=history)

    assert len(_wake_ups(result.all_messages())) == 2
    assert [event.already_in_history for event in owner.events] == [False]


async def test_each_held_copy_settles_one_enqueue_and_the_rest_is_delivered():
    """Each copy the starting history holds matches one enqueued message; identical content beyond that is delivered."""
    history = await _failed_run_history()
    owner = _WakeUpOwner(copies=2)
    result = await Agent(TestModel(), capabilities=[owner]).run(message_history=history)

    assert len(_wake_ups(result.all_messages())) == 2
    assert [event.already_in_history for event in owner.events] == [True, False]


async def test_identical_content_enqueued_twice_in_one_run_is_delivered_twice():
    """Only the history a run started from counts: content it delivered itself never makes a copy skipped."""
    owner = _WakeUpOwner(copies=2)
    result = await Agent(TestModel(), capabilities=[owner]).run('Hello')

    assert len(_wake_ups(result.all_messages())) == 2
    assert [event.already_in_history for event in owner.events] == [False, False]


async def test_content_enqueued_again_after_the_run_delivered_it_is_delivered():
    """A later drain doesn't read the run's current history: a copy of content the run delivered itself still goes."""
    owner = _WakeUpOwner(again=True)
    result = await Agent(TestModel(), capabilities=[owner]).run('Hello')

    assert len(_wake_ups(result.all_messages())) == 2
    assert [event.already_in_history for event in owner.events] == [False, False]


@pytest.mark.parametrize('priority', ['asap', 'when_idle'])
async def test_content_held_when_the_run_would_end_does_not_continue_it(priority: PendingMessagePriority):
    """Content queued as the run ends that the starting history holds is settled, and the run ends."""
    history = await _failed_run_history()
    calls = 0

    async def stream_fn(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[str]:
        nonlocal calls
        calls += 1
        yield 'done'

    owner = _WakeUpOwner(at_end=priority)
    result = await Agent(FunctionModel(stream_function=stream_fn), capabilities=[owner]).run(message_history=history)

    assert calls == 1
    assert len(_wake_ups(result.all_messages())) == 1
    assert owner.events == [EnqueuedMessagesEvent(enqueue_id=IsStr(), messages=(), already_in_history=True)]


async def test_a_run_recorded_redirecting_on_held_content_at_the_end_replays_that_way(monkeypatch: pytest.MonkeyPatch):
    """A durable run recorded before the final drain skipped held content redirected with it, and replays that way.

    Its next recorded unit is that model request, so the patch is asked, and on `False` the run redirects with the
    content rather than ending, delivering it as it did then.
    """
    asked: list[str] = []

    async def patched(durability: RunDurability, patch_id: str) -> bool:
        asked.append(patch_id)
        return False

    history = await _failed_run_history()
    monkeypatch.setattr(RunDurability, '_patched', patched)
    calls = 0

    async def stream_fn(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[str]:
        nonlocal calls
        calls += 1
        yield 'done'

    owner = _WakeUpOwner(at_end='when_idle')
    result = await Agent(FunctionModel(stream_function=stream_fn), capabilities=[owner]).run(message_history=history)

    assert asked == ['pydantic_ai:skip_already_held_at_end']
    assert calls == 2
    assert len(_wake_ups(result.all_messages())) == 2
    assert [event.already_in_history for event in owner.events] == [False]


async def test_content_held_at_a_deferred_tool_pause_is_not_recorded_again():
    """Content queued as a run pauses for deferred tools that the starting history holds is settled, not recorded."""
    history = await _failed_run_history()

    async def stream_fn(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[DeltaToolCalls]:
        yield {0: DeltaToolCall(name='approve_me', json_args='{}')}

    owner = _WakeUpOwner(at_end='asap')
    agent = Agent(
        FunctionModel(stream_function=stream_fn), output_type=[str, DeferredToolRequests], capabilities=[owner]
    )

    @agent.tool_plain(requires_approval=True)
    def approve_me() -> str:
        # The run pauses for approval before the tool is called.
        return 'approved'  # pragma: no cover

    result = await agent.run(message_history=history)

    assert isinstance(result.output, DeferredToolRequests)
    assert len(_wake_ups(result.all_messages())) == 1
    assert owner.events == [EnqueuedMessagesEvent(enqueue_id=IsStr(), messages=(), already_in_history=True)]


async def test_text_shaped_like_a_capability_id_is_compared_as_written():
    """Only capability ids lose their per-instance suffix: content that looks like one must match exactly."""
    history = await _failed_run_history(content='<job:abc123>')
    owner = _WakeUpOwner(content='<job:def456>')
    result = await Agent(TestModel(), capabilities=[owner]).run(message_history=history)

    assert [part.content for part in _wake_ups(result.all_messages())] == ['<job:abc123>', '<job:def456>']
    assert [event.already_in_history for event in owner.events] == [False]


async def test_a_prompt_repeating_the_resumed_request_is_delivered():
    """Only capability parts are matched: text repeating an unanswered request's prompt is a message of its own."""

    class _PromptOwner(AbstractCapability[object]):
        async def before_run(self, ctx: RunContext[object]) -> None:
            ctx.enqueue('Q')

    history: list[ModelMessage] = [ModelRequest(parts=[UserPromptPart(content='Q')])]
    result = await Agent(TestModel(), capabilities=[_PromptOwner()]).run(message_history=history)

    prompts = [
        part.content
        for message in result.all_messages()
        if isinstance(message, ModelRequest)
        for part in message.parts
        if isinstance(part, UserPromptPart)
    ]
    assert prompts == ['Q', 'Q']


async def test_redirect_with_malformed_pending_message_restores_queue():
    """A `UserError` during end-of-run drain restores the popped item instead of dropping it."""
    lone_response = ModelResponse(
        parts=[TextPart(content='synthetic')], usage=RequestUsage(input_tokens=1, output_tokens=1)
    )

    def model_fn(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        if any(isinstance(p, ToolReturnPart) for m in messages if isinstance(m, ModelRequest) for p in m.parts):
            return ModelResponse(parts=[TextPart(content='done')], usage=RequestUsage(input_tokens=10, output_tokens=5))
        return ModelResponse(
            parts=[ToolCallPart(tool_name='queue_bad', args='{}')],
            usage=RequestUsage(input_tokens=10, output_tokens=5),
        )

    agent = Agent(FunctionModel(model_fn))

    @agent.tool
    def queue_bad(ctx: RunContext[object]) -> str:
        assert ctx.pending_messages is not None
        ctx.pending_messages.append(PendingMessage(messages=[lone_response], priority='when_idle'))
        return 'ok'

    async with agent.iter('hi') as agent_run:
        with pytest.raises(UserError, match='must end with a `ModelRequest`'):
            async for _ in agent_run:
                pass
        assert len(agent_run.pending_messages) == 1
        assert agent_run.pending_messages[0].messages == [lone_response]


async def test_redirect_with_commits_final_before_redirect_node_runs():
    """Exiting right as the redirect `ModelRequestNode` is yielded does not drop its message or duplicate it."""
    from pydantic_ai._agent_graph import ModelRequestNode
    from pydantic_ai.messages import UserPromptPart

    def model_fn(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        if any(
            isinstance(p, UserPromptPart) and p.content == 'follow-up'
            for m in messages
            if isinstance(m, ModelRequest)
            for p in m.parts
        ):
            return ModelResponse(
                parts=[TextPart(content='handled follow-up')], usage=RequestUsage(input_tokens=10, output_tokens=5)
            )
        if any(isinstance(p, ToolReturnPart) for m in messages if isinstance(m, ModelRequest) for p in m.parts):
            return ModelResponse(
                parts=[TextPart(content='first done')], usage=RequestUsage(input_tokens=10, output_tokens=5)
            )
        return ModelResponse(
            parts=[ToolCallPart(tool_name='queue_follow_up', args='{}')],
            usage=RequestUsage(input_tokens=10, output_tokens=5),
        )

    agent = Agent(FunctionModel(model_fn))

    @agent.tool
    def queue_follow_up(ctx: RunContext[object]) -> str:
        assert ctx.pending_messages is not None
        follow_up = ModelRequest(parts=[UserPromptPart(content='follow-up')])
        ctx.pending_messages.append(PendingMessage(messages=[follow_up], priority='when_idle'))
        return 'ok'

    # Case A: stop right after `_redirect_with` yields the redirect node, before `_prepare_request` runs.
    async with agent.iter('hi') as agent_run:
        seen_request_nodes = 0
        async for node in agent_run:
            if isinstance(node, ModelRequestNode):
                seen_request_nodes += 1
                if seen_request_nodes == 3:
                    break
        assert seen_request_nodes == 3
        assert agent_run.pending_messages == []
        follow_ups = [
            p
            for m in agent_run.all_messages()
            if isinstance(m, ModelRequest)
            for p in m.parts
            if isinstance(p, UserPromptPart) and p.content == 'follow-up'
        ]
        assert len(follow_ups) == 1

    # Case B: let the redirect complete and confirm `_in_history=True` prevents a duplicate append.
    result = await agent.run('hi')
    follow_ups = [
        p
        for m in result.all_messages()
        if isinstance(m, ModelRequest)
        for p in m.parts
        if isinstance(p, UserPromptPart) and p.content == 'follow-up'
    ]
    assert len(follow_ups) == 1


def test_restore_front_preserves_order_after_concurrent_append_and_close():
    """Restored items stay ahead of concurrent enqueues even after the queue is closed."""
    from pydantic_ai._enqueue import PendingMessageQueue
    from pydantic_ai.messages import UserPromptPart

    first = PendingMessage(messages=[ModelRequest(parts=[UserPromptPart(content='first')])], priority='asap')
    second = PendingMessage(messages=[ModelRequest(parts=[UserPromptPart(content='second')])], priority='when_idle')
    third = PendingMessage(messages=[ModelRequest(parts=[UserPromptPart(content='third')])], priority='asap')

    queue = PendingMessageQueue([first, second])
    asap, when_idle = queue.drain_at_end()
    queue.append(third)
    queue.close()
    queue.restore_front([*asap, *when_idle])

    assert [p.enqueue_id for p in queue] == [first.enqueue_id, second.enqueue_id, third.enqueue_id]


@pytest.mark.parametrize('use_replace', [True, False])
async def test_before_node_run_replaces_redirect_request(use_replace: bool):
    """Replacing a redirect `ModelRequestNode`'s request updates history and what the model receives."""
    import dataclasses
    from typing import cast

    from pydantic_ai._agent_graph import ModelRequestNode
    from pydantic_ai.capabilities.abstract import AbstractCapability
    from pydantic_ai.messages import UserPromptPart

    captured_contents: list[str] = []

    class RedactRedirect(AbstractCapability[object]):
        async def before_node_run(self, ctx: RunContext[object], *, node: Any) -> Any:
            if not isinstance(node, ModelRequestNode):
                return node
            request_node = cast(ModelRequestNode[Any, Any], node)
            if any(
                isinstance(p, UserPromptPart) and p.content == 'SECRET follow-up' for p in request_node.request.parts
            ):
                redacted = dataclasses.replace(request_node.request, parts=[UserPromptPart(content='[REDACTED]')])
                if use_replace:
                    return dataclasses.replace(request_node, request=redacted)
                return ModelRequestNode[Any, Any](request=redacted)
            return request_node

    def model_fn(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        for m in messages:
            if isinstance(m, ModelRequest):
                for p in m.parts:
                    if isinstance(p, UserPromptPart) and isinstance(p.content, str):
                        captured_contents.append(p.content)
        if any(
            isinstance(p, UserPromptPart) and p.content == '[REDACTED]'
            for m in messages
            if isinstance(m, ModelRequest)
            for p in m.parts
        ):
            return ModelResponse(
                parts=[TextPart(content='handled redacted')], usage=RequestUsage(input_tokens=10, output_tokens=5)
            )
        if any(isinstance(p, ToolReturnPart) for m in messages if isinstance(m, ModelRequest) for p in m.parts):
            return ModelResponse(
                parts=[TextPart(content='first done')], usage=RequestUsage(input_tokens=10, output_tokens=5)
            )
        return ModelResponse(
            parts=[ToolCallPart(tool_name='queue_secret', args='{}')],
            usage=RequestUsage(input_tokens=10, output_tokens=5),
        )

    agent = Agent(FunctionModel(model_fn), capabilities=[RedactRedirect()])

    @agent.tool
    def queue_secret(ctx: RunContext[object]) -> str:
        assert ctx.pending_messages is not None
        follow_up = ModelRequest(parts=[UserPromptPart(content='SECRET follow-up')])
        ctx.pending_messages.append(PendingMessage(messages=[follow_up], priority='when_idle'))
        return 'ok'

    result = await agent.run('hi')

    assert 'SECRET follow-up' not in captured_contents
    assert '[REDACTED]' in captured_contents
    for msgs in (result.all_messages(), result.conversation.messages):
        user_texts = [
            p.content for m in msgs if isinstance(m, ModelRequest) for p in m.parts if isinstance(p, UserPromptPart)
        ]
        assert 'SECRET follow-up' not in user_texts
        assert user_texts.count('[REDACTED]') == 1


async def test_wrap_node_run_skipping_redirect_clears_pending_redirect():
    """Skipping the redirect `ModelRequestNode` in `wrap_node_run` does not leave a stale redirect pointer."""
    from pydantic_ai._agent_graph import ModelRequestNode
    from pydantic_ai._enqueue import PendingMessageQueue
    from pydantic_ai.capabilities.abstract import AbstractCapability
    from pydantic_ai.messages import UserPromptPart
    from pydantic_ai.result import FinalResult
    from pydantic_graph import End

    class SkipRedirect(AbstractCapability[object]):
        async def wrap_node_run(self, ctx: RunContext[object], *, node: Any, handler: Any) -> Any:
            if isinstance(node, ModelRequestNode) and any(
                isinstance(p, UserPromptPart) and p.content == 'follow-up' for p in node.request.parts
            ):
                return End(FinalResult(output='stopped early'))
            return await handler(node)

    def model_fn(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        if any(isinstance(p, ToolReturnPart) for m in messages if isinstance(m, ModelRequest) for p in m.parts):
            return ModelResponse(
                parts=[TextPart(content='first done')], usage=RequestUsage(input_tokens=10, output_tokens=5)
            )
        return ModelResponse(
            parts=[ToolCallPart(tool_name='queue_follow_up', args='{}')],
            usage=RequestUsage(input_tokens=10, output_tokens=5),
        )

    agent = Agent(FunctionModel(model_fn), capabilities=[SkipRedirect()])

    @agent.tool
    def queue_follow_up(ctx: RunContext[object]) -> str:
        assert ctx.pending_messages is not None
        follow_up = ModelRequest(parts=[UserPromptPart(content='follow-up')])
        ctx.pending_messages.append(PendingMessage(messages=[follow_up], priority='when_idle'))
        return 'ok'

    async with agent.iter('hi') as agent_run:
        async for _ in agent_run:
            pass
        assert isinstance(agent_run.pending_messages, PendingMessageQueue)
        assert agent_run.pending_messages.peek_redirect_request() is None
