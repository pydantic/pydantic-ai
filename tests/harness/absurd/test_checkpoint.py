"""Unit and in-memory replay tests for Absurd tool-call checkpoint encoding."""

from __future__ import annotations

import json
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Any

import pytest

pytest.importorskip('absurd_sdk')

from absurd_sdk import (
    AsyncTaskContext,
    _current_task_context,  # pyright: ignore[reportPrivateUsage]
)

from pydantic_ai import Agent, RunContext
from pydantic_ai._utils import is_str_dict
from pydantic_ai.messages import (
    AgentStreamEvent,
    CustomEvent,
    EnqueuedMessagesEvent,
    ModelMessage,
    ModelRequest,
    ModelResponse,
    TextPart,
    ToolCallPart,
    ToolReturnPart,
    UserPromptPart,
)
from pydantic_ai.models.function import AgentInfo, DeltaToolCall, DeltaToolCalls, FunctionModel
from pydantic_ai.toolsets import FunctionToolset
from pydantic_ai_harness.absurd import AbsurdDurability
from pydantic_ai_harness.absurd._operation_backend import (
    _ENVELOPE_KEY,  # pyright: ignore[reportPrivateUsage]
    _from_checkpoint,  # pyright: ignore[reportPrivateUsage]
    _to_checkpoint,  # pyright: ignore[reportPrivateUsage]
)


@dataclass(kw_only=True)
class _ToolNoteEvent(CustomEvent, name='absurd_tool_note'):
    note: str


@dataclass
class _FakeStepHandle:
    name: str
    done: bool
    state: Any = None


class _InMemoryAsyncTaskContext(AsyncTaskContext):
    """Minimal `AsyncTaskContext` backed by a JSON-round-tripped dict, for replay tests without PostgreSQL."""

    def __init__(self, store: dict[str, Any]) -> None:
        self.task_id = 'test-task'
        self._store = store
        self._counts: dict[str, int] = {}
        self._task: Any = {'max_attempts': 3, 'attempt': 1, 'retry_strategy': {'kind': 'none'}}

    def _slot(self, name: str) -> str:
        n = self._counts.get(name, 0) + 1
        self._counts[name] = n
        return name if n == 1 else f'{name}#{n}'

    async def step(self, name: str, fn: Callable[[], Awaitable[Any]]) -> Any:
        slot = self._slot(name)
        if slot in self._store:
            return json.loads(json.dumps(self._store[slot]))
        value = await fn()
        self._store[slot] = json.loads(json.dumps(value))
        return json.loads(json.dumps(self._store[slot]))

    async def begin_step(self, name: str) -> Any:
        slot = self._slot(name)
        if slot in self._store:
            return _FakeStepHandle(name=slot, done=True, state=json.loads(json.dumps(self._store[slot])))
        return _FakeStepHandle(name=slot, done=False)

    async def complete_step(self, handle: Any, value: Any) -> Any:
        self._store[handle.name] = json.loads(json.dumps(value))
        return json.loads(json.dumps(self._store[handle.name]))


@contextmanager
def _in_memory_task_context(store: dict[str, Any]):
    ctx = _InMemoryAsyncTaskContext(store)
    token = _current_task_context.set(ctx)
    try:
        yield ctx
    finally:
        _current_task_context.reset(token)


def _tool_calling_model(call: ToolCallPart, seen_messages: list[list[ModelMessage]] | None = None) -> FunctionModel:
    def fn(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        if seen_messages is not None:
            seen_messages.append(list(messages))
        if any(isinstance(p, ToolReturnPart) for m in messages for p in m.parts):
            return ModelResponse(parts=[TextPart(content='done')])
        return ModelResponse(parts=[call])

    async def stream_fn(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[str | DeltaToolCalls]:
        if seen_messages is not None:
            seen_messages.append(list(messages))
        if any(isinstance(p, ToolReturnPart) for m in messages for p in m.parts):
            yield 'done'
            return
        yield {0: DeltaToolCall(name=call.tool_name, json_args=call.args_as_json_str())}

    return FunctionModel(fn, stream_function=stream_fn, model_name='fn')


class TestToolCheckpointEncoding:
    def test_plain_result_without_side_effects_stores_raw(self) -> None:
        payload: dict[str, object] = {'kind': 'tool_return', 'result': 'ok'}
        stored = _to_checkpoint(payload)
        assert stored == 'ok'
        assert _from_checkpoint(stored) == payload

    def test_plain_result_with_side_effects_is_enveloped(self) -> None:
        payload: dict[str, object] = {
            'kind': 'tool_return',
            'result': 'ok',
            'side_effects': {'emitted': [{'kind': 'custom', 'name': 'n', 'data': {}}], 'enqueued': []},
        }
        stored = _to_checkpoint(payload)
        assert stored == {_ENVELOPE_KEY: payload}
        assert _from_checkpoint(stored) == payload

    def test_tool_content_result_with_side_effects_is_enveloped(self) -> None:
        payload: dict[str, object] = {
            'kind': 'tool_content_result',
            'result': {'kind': 'tool-return', 'rows': 3},
            'side_effects': {'emitted': [], 'enqueued': [{'messages': [], 'priority': 'asap'}]},
        }
        stored = _to_checkpoint(payload)
        assert stored == {_ENVELOPE_KEY: payload}
        assert _from_checkpoint(stored) == payload

    def test_envelope_shaped_result_with_side_effects_round_trips(self) -> None:
        raw_value: dict[str, object] = {
            _ENVELOPE_KEY: {'kind': 'tool_return', 'result': 'inner'},
        }
        payload: dict[str, object] = {
            'kind': 'tool_return',
            'result': raw_value,
            'side_effects': {'emitted': [{'kind': 'custom', 'name': 'n', 'data': {}}], 'enqueued': []},
        }
        stored = _to_checkpoint(payload)
        assert stored == {_ENVELOPE_KEY: payload}
        assert _from_checkpoint(stored) == payload

    @pytest.mark.parametrize('raw_value', [None, False, 0, '', [], {}])
    def test_falsy_result_with_side_effects_is_enveloped(self, raw_value: object) -> None:
        payload: dict[str, object] = {
            'kind': 'tool_return',
            'result': raw_value,
            'side_effects': {'emitted': [{'kind': 'custom', 'name': 'n', 'data': {}}], 'enqueued': []},
        }
        stored = _to_checkpoint(payload)
        assert stored == {_ENVELOPE_KEY: payload}
        assert _from_checkpoint(stored) == payload

    def test_pre_fix_raw_checkpoints_still_load_unchanged(self) -> None:
        assert _from_checkpoint('charged 42') == {'kind': 'tool_return', 'result': 'charged 42'}
        assert _from_checkpoint({'kind': 'tool-return', 'rows': 3}) == {
            'kind': 'tool_content_result',
            'result': {'kind': 'tool-return', 'rows': 3},
        }


class TestToolSideEffectsReplay:
    async def test_emit_from_tool_survives_replay(self) -> None:
        tool_calls = {'calls': 0}
        toolset = FunctionToolset[object](id='tools')

        @toolset.tool
        async def notify(ctx: RunContext[object]) -> str:
            tool_calls['calls'] += 1
            await ctx.emit(_ToolNoteEvent(note='event:tool'))
            return 'notified'

        agent = Agent(
            _tool_calling_model(ToolCallPart('notify', {})),
            name='emit',
            toolsets=[toolset],
            capabilities=[AbsurdDurability()],
        )

        store: dict[str, Any] = {}
        first_events: list[str] = []
        replayed_events: list[str] = []

        async def collect(sink: list[str], ctx: RunContext[object], stream: Any) -> None:
            event: AgentStreamEvent
            async for event in stream:
                if isinstance(event, _ToolNoteEvent):
                    sink.append(event.note)

        with _in_memory_task_context(store):
            first = await agent.run('go', event_stream_handler=lambda c, s: collect(first_events, c, s))

        stored_tool = store['emit__function_toolset__tools.call_tool:notify']
        assert is_str_dict(stored_tool)
        assert set(stored_tool) == {_ENVELOPE_KEY}
        enveloped = stored_tool[_ENVELOPE_KEY]
        assert is_str_dict(enveloped)
        assert 'side_effects' in enveloped

        with _in_memory_task_context(store):
            replayed = await agent.run('go', event_stream_handler=lambda c, s: collect(replayed_events, c, s))

        assert first.output == replayed.output == 'done'
        assert tool_calls['calls'] == 1
        assert first_events == ['event:tool']
        assert replayed_events == ['event:tool']

    async def test_enqueue_from_tool_survives_replay(self) -> None:
        tool_calls = {'calls': 0}
        toolset = FunctionToolset[object](id='tools')

        @toolset.tool
        def add_note(ctx: RunContext[object]) -> str:
            tool_calls['calls'] += 1
            ctx.enqueue('note from the tool')
            return 'added'

        seen_first: list[list[ModelMessage]] = []
        seen_replayed: list[list[ModelMessage]] = []
        agent_first = Agent(
            _tool_calling_model(ToolCallPart('add_note', {}), seen_messages=seen_first),
            name='enq',
            toolsets=[toolset],
            capabilities=[AbsurdDurability()],
        )
        agent_replayed = Agent(
            _tool_calling_model(ToolCallPart('add_note', {}), seen_messages=seen_replayed),
            name='enq',
            toolsets=[toolset],
            capabilities=[AbsurdDurability()],
        )

        store: dict[str, Any] = {}
        first_enqueued: list[str] = []
        replayed_enqueued: list[str] = []

        async def collect(sink: list[str], ctx: RunContext[object], stream: Any) -> None:
            event: AgentStreamEvent
            async for event in stream:
                if isinstance(event, EnqueuedMessagesEvent):
                    for message in event.messages:
                        if isinstance(message, ModelRequest):
                            for part in message.parts:
                                if isinstance(part, UserPromptPart) and isinstance(part.content, str):
                                    sink.append(part.content)

        with _in_memory_task_context(store):
            first = await agent_first.run('go', event_stream_handler=lambda c, s: collect(first_enqueued, c, s))

        stored_tool = store['enq__function_toolset__tools.call_tool:add_note']
        assert is_str_dict(stored_tool)
        assert set(stored_tool) == {_ENVELOPE_KEY}
        enveloped = stored_tool[_ENVELOPE_KEY]
        assert is_str_dict(enveloped)
        assert 'side_effects' in enveloped

        with _in_memory_task_context(store):
            replayed = await agent_replayed.run(
                'go', event_stream_handler=lambda c, s: collect(replayed_enqueued, c, s)
            )

        assert first.output == replayed.output == 'done'
        assert tool_calls['calls'] == 1
        assert first_enqueued == ['note from the tool']
        assert replayed_enqueued == ['note from the tool']

        def user_prompts(messages: list[ModelMessage]) -> list[str]:
            return [
                p.content
                for m in messages
                if isinstance(m, ModelRequest)
                for p in m.parts
                if isinstance(p, UserPromptPart) and isinstance(p.content, str)
            ]

        assert 'note from the tool' in user_prompts(first.all_messages())
        assert 'note from the tool' in user_prompts(replayed.all_messages())
