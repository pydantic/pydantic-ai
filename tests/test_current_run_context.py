"""`get_current_run_context()` is set for the whole agent run, so code without a `RunContext` can find its run.

These use `TestModel` and `FunctionModel` rather than VCR because what they assert, which `RunContext` is current at
each hook and that a task or sub-agent run restores the outer one, never appears in a recorded provider exchange.
"""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterable
from dataclasses import dataclass, field
from typing import Any

import pytest

from pydantic_ai import Agent, AgentStreamEvent, ModelMessage, ModelRequestContext, ModelResponse, RunContext
from pydantic_ai._run_context import get_current_run_context
from pydantic_ai.capabilities import AbstractCapability, ProcessHistory, RawToolArgs
from pydantic_ai.capabilities.abstract import AgentNode, NodeResult, WrapNodeRunHandler, WrapRunHandler
from pydantic_ai.messages import ToolCallPart
from pydantic_ai.models.function import AgentInfo, FunctionModel
from pydantic_ai.models.test import TestModel
from pydantic_ai.run import AgentRunResult
from pydantic_ai.tools import ToolDefinition


def _is_set(seen: dict[str, RunContext[Any] | None], location: str) -> bool:
    return seen[location] is not None


@dataclass
class Recorder(AbstractCapability[None]):
    """Records `get_current_run_context()` at every hook, keyed by location."""

    seen: dict[str, RunContext[Any] | None] = field(default_factory=dict[str, RunContext[Any] | None])

    def record(self, location: str) -> None:
        self.seen[location] = get_current_run_context()

    async def wrap_run(self, ctx: RunContext[None], *, handler: WrapRunHandler) -> AgentRunResult[Any]:
        self.record('wrap_run:before')
        result = await handler()
        self.record('wrap_run:after')
        return result

    async def before_run(self, ctx: RunContext[None]) -> None:
        self.record('before_run')

    async def after_run(self, ctx: RunContext[None], *, result: AgentRunResult[Any]) -> AgentRunResult[Any]:
        self.record('after_run')
        return result

    async def wrap_node_run(
        self, ctx: RunContext[None], *, node: AgentNode[None], handler: WrapNodeRunHandler[None]
    ) -> NodeResult[None]:
        self.seen.setdefault('wrap_node_run', get_current_run_context())
        return await handler(node)

    async def before_model_request(
        self, ctx: RunContext[None], request_context: ModelRequestContext
    ) -> ModelRequestContext:
        self.record('before_model_request')
        return request_context

    async def after_model_request(
        self, ctx: RunContext[None], *, request_context: ModelRequestContext, response: ModelResponse
    ) -> ModelResponse:
        self.record('after_model_request')
        return response

    async def before_tool_validate(
        self, ctx: RunContext[None], *, call: ToolCallPart, tool_def: ToolDefinition, args: RawToolArgs
    ) -> RawToolArgs:
        self.record('before_tool_validate')
        return args

    async def before_tool_execute(
        self, ctx: RunContext[None], *, call: ToolCallPart, tool_def: ToolDefinition, args: dict[str, Any]
    ) -> dict[str, Any]:
        self.record('before_tool_execute')
        return args

    async def after_tool_execute(
        self,
        ctx: RunContext[None],
        *,
        call: ToolCallPart,
        tool_def: ToolDefinition,
        args: dict[str, Any],
        result: Any,
    ) -> Any:
        self.record('after_tool_execute')
        return result


def build_agent(recorder: Recorder) -> Agent[None, str]:
    def processor(messages: list[ModelMessage]) -> list[ModelMessage]:
        recorder.record('history_processor')
        return messages

    agent = Agent(TestModel(), deps_type=type(None), capabilities=[recorder, ProcessHistory[None](processor)])

    @agent.tool_plain
    async def tool() -> str:
        recorder.record('tool')
        recorder.seen['tool_task'] = await asyncio.create_task(_current())
        return 'ok'

    @agent.output_validator
    def validate(output: str) -> str:
        recorder.record('output_validator')
        return output

    return agent


async def _current() -> RunContext[Any] | None:
    return get_current_run_context()


LOCATIONS = [
    'before_run',
    'wrap_node_run',
    'history_processor',
    'before_model_request',
    'after_model_request',
    'before_tool_validate',
    'before_tool_execute',
    'tool',
    'tool_task',
    'after_tool_execute',
    'output_validator',
    'event_stream_handler',
    'after_run',
    'wrap_run:after',
]


async def event_handler_for(recorder: Recorder):
    async def handler(ctx: RunContext[None], events: AsyncIterable[AgentStreamEvent]) -> None:
        recorder.record('event_stream_handler')
        async for _ in events:
            pass

    return handler


async def test_set_at_every_location_in_run():
    recorder = Recorder()
    agent = build_agent(recorder)
    await agent.run('hi', event_stream_handler=await event_handler_for(recorder))
    assert {location: _is_set(recorder.seen, location) for location in LOCATIONS} == dict.fromkeys(LOCATIONS, True)
    assert get_current_run_context() is None


async def test_tool_call_context_is_current_while_the_call_is_validated_and_executed():
    """The tool call's own context is current from validation on, not only around execution."""
    recorder = Recorder()
    await build_agent(recorder).run('hi')
    tool_names = {
        location: getattr(recorder.seen[location], 'tool_name', None)
        for location in ('before_tool_validate', 'before_tool_execute', 'tool')
    }
    assert tool_names == {'before_tool_validate': 'tool', 'before_tool_execute': 'tool', 'tool': 'tool'}


async def test_not_set_in_wrap_run_before_its_handler():
    """`wrap_run` has `ctx` as an argument; before it calls its handler there is no current run context.

    So a `durable_operation` that takes no `RunContext`, called there, runs inline as it always has, and a
    workflow recorded before this change replays the same sequence of durable units.
    """
    recorder = Recorder()
    await build_agent(recorder).run('hi')
    assert recorder.seen['wrap_run:before'] is None


async def test_set_at_every_location_in_run_stream():
    recorder = Recorder()
    agent = build_agent(recorder)
    async with agent.run_stream('hi', event_stream_handler=await event_handler_for(recorder)) as stream:
        await stream.get_output()
    assert {location: _is_set(recorder.seen, location) for location in LOCATIONS} == dict.fromkeys(LOCATIONS, True)
    assert get_current_run_context() is None


async def test_set_while_iterating():
    recorder = Recorder()
    agent = build_agent(recorder)
    between_nodes: list[RunContext[Any] | None] = []
    async with agent.iter('hi') as agent_run:
        async for _ in agent_run:
            between_nodes.append(get_current_run_context())
    assert between_nodes and all(ctx is not None for ctx in between_nodes)
    assert all(recorder.seen[location] is not None for location in LOCATIONS if location != 'event_stream_handler')
    assert get_current_run_context() is None


async def test_run_context_belongs_to_the_run():
    recorder = Recorder()
    agent = build_agent(recorder)
    await agent.run('hi')
    ctx = recorder.seen['tool']
    assert ctx is not None
    assert ctx.run_id == recorder.seen['before_run'].run_id  # pyright: ignore[reportOptionalMemberAccess]
    assert ctx.tool_name == 'tool'


async def test_sub_agent_sets_and_restores_context():
    seen: dict[str, RunContext[Any] | None] = {}
    sub_agent = Agent(TestModel(custom_output_text='sub'), name='sub')

    @sub_agent.tool_plain
    def sub_tool() -> str:
        seen['sub_tool'] = get_current_run_context()
        return 'sub'

    parent = Agent(TestModel(), name='parent')

    @parent.tool_plain
    async def delegate() -> str:
        seen['parent_before'] = get_current_run_context()
        await sub_agent.run('go')
        seen['parent_after'] = get_current_run_context()
        return 'done'

    await parent.run('go')
    parent_ctx, sub_ctx = seen['parent_before'], seen['sub_tool']
    assert parent_ctx is not None and sub_ctx is not None
    assert parent_ctx.run_id != sub_ctx.run_id
    assert seen['parent_after'] is not None
    assert seen['parent_after'].run_id == parent_ctx.run_id
    assert get_current_run_context() is None


async def test_none_outside_run_and_after_failed_run():
    def fail(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        raise RuntimeError('boom')

    assert get_current_run_context() is None
    with pytest.raises(RuntimeError, match='boom'):
        await Agent(FunctionModel(fail)).run('hi')
    assert get_current_run_context() is None
