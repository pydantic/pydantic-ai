"""Unit and in-memory recovery tests for Absurd's tool-call checkpoint encoding."""

from __future__ import annotations

import json
from collections.abc import AsyncIterator
from dataclasses import dataclass

import pytest

pytest.importorskip('absurd_sdk')

import absurd_sdk

from pydantic_ai import Agent, AgentRunResultEvent, RunContext, ToolReturn
from pydantic_ai.durable_exec._codec import JSON_CODEC
from pydantic_ai.durable_exec._toolset import CallToolResult
from pydantic_ai.messages import (
    CustomEvent,
    ModelMessage,
    ModelRequest,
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


class _AbsurdTask(absurd_sdk.AsyncTaskContext):
    """One attempt of an Absurd task, journaling its steps in memory instead of Postgres."""

    def __init__(self, checkpoints: dict[str, absurd_sdk.JsonValue], attempt: int) -> None:
        self.task_id = 'task'
        self._task = {  # pyright: ignore[reportAttributeAccessIssue]
            'task_id': 'task',
            'attempt': attempt,
            'max_attempts': 3,
            'retry_strategy': None,
        }
        self._checkpoint_cache = checkpoints
        self._step_name_counter: dict[str, int] = {}

    async def _lookup_checkpoint(self, checkpoint_name: str) -> object:
        return self._checkpoint_cache.get(checkpoint_name, absurd_sdk._CHECKPOINT_NOT_FOUND)  # pyright: ignore[reportPrivateUsage]

    async def _persist_checkpoint(self, checkpoint_name: str, value: object) -> None:
        self._checkpoint_cache[checkpoint_name] = json.loads(json.dumps(value))


@dataclass(kw_only=True)
class _ToolNote(CustomEvent, name='absurd_test_tool_note'):
    label: str


def test_to_checkpoint_keeps_plain_results_raw_and_envelopes_side_effects() -> None:
    plain: dict[str, object] = {'kind': 'tool_return', 'result': 'ok'}
    assert _to_checkpoint(plain) == 'ok'
    assert _from_checkpoint('ok') == plain

    legacy_envelope = {_ENVELOPE_KEY: {'kind': 'tool_return', 'result': {'kind': 'tool-return', 'return_value': 'x'}}}
    assert _from_checkpoint(legacy_envelope) == legacy_envelope[_ENVELOPE_KEY]

    raw_colliding = {'kind': 'tool-return', 'rows': 3}
    colliding_without_effects: dict[str, object] = {'kind': 'tool_content_result', 'result': raw_colliding}
    assert _to_checkpoint(colliding_without_effects) == raw_colliding
    assert _from_checkpoint(raw_colliding) == colliding_without_effects

    with_effects: dict[str, object] = {
        'kind': 'tool_return',
        'result': 'ok',
        'side_effects': {'emitted': [{'label': 'tool', 'event_kind': 'custom', 'kind': 'absurd_test_tool_note'}]},
    }
    stored = _to_checkpoint(with_effects)
    assert stored == {_ENVELOPE_KEY: with_effects}
    assert _from_checkpoint(stored) == with_effects

    colliding_with_effects: dict[str, object] = {
        'kind': 'tool_content_result',
        'result': raw_colliding,
        'side_effects': {'enqueued': [{'parts': [{'content': 'note', 'part_kind': 'user-prompt'}]}]},
    }
    stored_colliding = _to_checkpoint(colliding_with_effects)
    assert stored_colliding == {_ENVELOPE_KEY: colliding_with_effects}
    assert _from_checkpoint(stored_colliding) == colliding_with_effects


async def test_replay_reapplies_tool_emit_and_enqueue_without_rerunning_tool() -> None:
    """Crash recovery replays a plain tool's `ctx.emit` and `ctx.enqueue` without re-running it."""
    model_calls = {'calls': 0}
    tool_calls = {'calls': 0}
    observed_messages: list[str] = []

    async def stream_model(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[str | DeltaToolCalls]:
        del info
        model_calls['calls'] += 1
        has_return = any(isinstance(p, ToolReturnPart) for m in messages for p in m.parts)
        if not has_return:
            yield {0: DeltaToolCall(name='emit_and_enqueue', json_args='{}', tool_call_id='c1')}
            return
        if model_calls['calls'] == 2:
            # Simulate a worker crash right after the tool checkpoint is committed, before the final answer.
            raise RuntimeError('crash before second model response completes')
        for message in messages:
            if isinstance(message, ModelRequest):
                for part in message.parts:
                    if isinstance(part, UserPromptPart) and isinstance(part.content, str):
                        observed_messages.append(part.content)
        yield 'done'

    toolset = FunctionToolset[None](id='tools')

    @toolset.tool
    async def emit_and_enqueue(ctx: RunContext[None]) -> str:
        tool_calls['calls'] += 1
        await ctx.emit(_ToolNote(label='tool'))
        ctx.enqueue('note from the tool')
        return 'ok'

    agent = Agent(
        FunctionModel(stream_function=stream_model, model_name='fn'),
        name='side_effects',
        deps_type=type(None),
        toolsets=[toolset],
        capabilities=[AbsurdDurability()],
    )
    checkpoints: dict[str, absurd_sdk.JsonValue] = {}

    token = absurd_sdk._current_task_context.set(_AbsurdTask(checkpoints, attempt=1))  # pyright: ignore[reportPrivateUsage]
    try:
        with pytest.raises(RuntimeError, match='crash before second model response completes'):
            async with agent.run_stream_events('go') as stream:
                async for _ in stream:
                    pass
    finally:
        absurd_sdk._current_task_context.reset(token)  # pyright: ignore[reportPrivateUsage]

    [stored_payload] = [payload for name, payload in checkpoints.items() if 'emit_and_enqueue' in name]
    rebuilt = _from_checkpoint(stored_payload)
    assert JSON_CODEC.load(CallToolResult, rebuilt).side_effects is not None

    observed_events: list[str] = []
    observed_messages.clear()
    output = ''
    token = absurd_sdk._current_task_context.set(_AbsurdTask(checkpoints, attempt=2))  # pyright: ignore[reportPrivateUsage]
    try:
        async with agent.run_stream_events('go') as stream:
            async for event in stream:
                if isinstance(event, _ToolNote):
                    observed_events.append(f'event:{event.label}')
                elif isinstance(event, AgentRunResultEvent):
                    output = event.result.output
    finally:
        absurd_sdk._current_task_context.reset(token)  # pyright: ignore[reportPrivateUsage]

    assert output == 'done'
    assert tool_calls['calls'] == 1
    assert observed_events == ['event:tool']
    assert observed_messages == ['go', 'note from the tool']


async def test_replay_reapplies_tool_return_and_colliding_dict_side_effects() -> None:
    tool_calls = {'calls': 0}
    model_calls = {'calls': 0}

    async def stream_model(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[str | DeltaToolCalls]:
        del info
        model_calls['calls'] += 1
        returns = [p for m in messages for p in m.parts if isinstance(p, ToolReturnPart)]
        if not returns:
            yield {0: DeltaToolCall(name='colliding', json_args='{}', tool_call_id='c1')}
            return
        if model_calls['calls'] == 2:
            raise RuntimeError('crash after tool')
        yield 'done'

    toolset = FunctionToolset[None](id='tools')

    @toolset.tool
    async def colliding(ctx: RunContext[None]) -> ToolReturn:
        tool_calls['calls'] += 1
        await ctx.emit(_ToolNote(label='tr'))
        ctx.enqueue('tr queued')
        return ToolReturn(return_value={'kind': 'tool-return', 'rows': 1}, content='extra')

    agent = Agent(
        FunctionModel(stream_function=stream_model, model_name='fn'),
        name='tr_side_effects',
        deps_type=type(None),
        toolsets=[toolset],
        capabilities=[AbsurdDurability()],
    )
    checkpoints: dict[str, absurd_sdk.JsonValue] = {}

    token = absurd_sdk._current_task_context.set(_AbsurdTask(checkpoints, attempt=1))  # pyright: ignore[reportPrivateUsage]
    try:
        with pytest.raises(RuntimeError, match='crash after tool'):
            async with agent.run_stream_events('go') as stream:
                async for _ in stream:
                    pass
    finally:
        absurd_sdk._current_task_context.reset(token)  # pyright: ignore[reportPrivateUsage]

    token = absurd_sdk._current_task_context.set(_AbsurdTask(checkpoints, attempt=2))  # pyright: ignore[reportPrivateUsage]
    try:
        async with agent.run_stream_events('go') as stream:
            events = [event async for event in stream]
    finally:
        absurd_sdk._current_task_context.reset(token)  # pyright: ignore[reportPrivateUsage]

    observed_events = [f'event:{e.label}' for e in events if isinstance(e, _ToolNote)]
    result_event = next(e for e in events if isinstance(e, AgentRunResultEvent))
    assert result_event.result.output == 'done'
    assert tool_calls['calls'] == 1
    assert observed_events == ['event:tr']
    assert any(
        isinstance(part, UserPromptPart) and part.content == 'tr queued'
        for msg in result_event.result.all_messages()
        if isinstance(msg, ModelRequest)
        for part in msg.parts
    )
