"""`user_id`: the end user a run is for, set by the application and inherited by the runs it starts.

These use `TestModel` and `FunctionModel` rather than VCR because the behavior under test is how a run carries
`user_id` to its tools, hooks and the runs they start, all in-process: no provider request carries it, so a recording
would add a live call and nothing these tests check.
"""

from __future__ import annotations

import asyncio
from collections.abc import AsyncGenerator, AsyncIterable, AsyncIterator
from contextlib import asynccontextmanager
from dataclasses import dataclass
from typing import Any

import pytest

from pydantic_ai import Agent, RunContext
from pydantic_ai.agent import WrapperAgent
from pydantic_ai.capabilities import AbstractCapability, AgentNode, ValidatedToolArgs
from pydantic_ai.messages import AgentStreamEvent, ModelMessage, ModelResponse, TextPart, ToolCallPart
from pydantic_ai.models import ModelRequestContext, ModelRequestParameters, StreamedResponse
from pydantic_ai.models.function import AgentInfo, DeltaToolCall, DeltaToolCalls, FunctionModel
from pydantic_ai.models.test import TestModel
from pydantic_ai.run import AgentRunResult
from pydantic_ai.settings import ModelSettings
from pydantic_ai.tools import ToolDefinition

from .continuation_utils import ScriptedContinuationModel, StreamSegment


def _recording_agent(seen: list[str | None]) -> Agent[object, str]:
    agent = Agent(TestModel(call_tools=['read_user']), name='recorder')

    @agent.tool
    def read_user(ctx: RunContext[object]) -> str:
        seen.append(ctx.user_id)
        return 'ok'

    return agent


async def test_user_id_defaults_to_none():
    seen: list[str | None] = []
    await _recording_agent(seen).run('hi')
    assert seen == [None]


async def test_run_user_id():
    seen: list[str | None] = []
    await _recording_agent(seen).run('hi', user_id='u-1')
    assert seen == ['u-1']


def test_run_sync_user_id():
    seen: list[str | None] = []
    _recording_agent(seen).run_sync('hi', user_id='u-2')
    assert seen == ['u-2']


async def test_iter_user_id():
    seen: list[str | None] = []
    async with _recording_agent(seen).iter('hi', user_id='u-3') as agent_run:
        async for _ in agent_run:
            pass
    assert seen == ['u-3']


async def test_run_stream_user_id():
    seen: list[str | None] = []
    async with _recording_agent(seen).run_stream('hi', user_id='u-4') as result:
        await result.get_output()
    assert seen == ['u-4']


async def test_run_stream_events_user_id():
    seen: list[str | None] = []
    async with _recording_agent(seen).run_stream_events('hi', user_id='u-5') as events:
        async for _ in events:
            pass
    assert seen == ['u-5']


def _delegating_agents(
    seen: list[tuple[str, str | None]], *, delegate_user_id: str | None = None
) -> Agent[object, str]:
    inner = Agent(TestModel(call_tools=['read_user']), name='inner')

    @inner.tool
    def read_user(ctx: RunContext[object]) -> str:
        seen.append(('inner', ctx.user_id))
        return 'ok'

    outer = Agent(TestModel(call_tools=['delegate']), name='outer')

    @outer.tool
    async def delegate(ctx: RunContext[object]) -> str:
        seen.append(('outer', ctx.user_id))
        result = await inner.run('delegated', user_id=delegate_user_id)
        return result.output

    return outer


async def test_nested_run_inherits_user_id():
    seen: list[tuple[str, str | None]] = []
    await _delegating_agents(seen).run('hi', user_id='u-1')
    assert seen == [('outer', 'u-1'), ('inner', 'u-1')]


async def test_nested_run_explicit_user_id_wins():
    seen: list[tuple[str, str | None]] = []
    await _delegating_agents(seen, delegate_user_id='u-2').run('hi', user_id='u-1')
    assert seen == [('outer', 'u-1'), ('inner', 'u-2')]


async def test_nested_run_without_outer_user_id_has_none():
    seen: list[tuple[str, str | None]] = []
    await _delegating_agents(seen).run('hi')
    assert seen == [('outer', None), ('inner', None)]


async def test_user_id_does_not_leak_to_later_runs():
    seen: list[str | None] = []
    agent = _recording_agent(seen)
    await agent.run('hi', user_id='u-1')
    await agent.run('hi')
    assert seen == ['u-1', None]


async def test_user_id_is_not_read_from_message_history_or_metadata():
    seen: list[str | None] = []
    agent = Agent(TestModel(), name='recorder')

    @agent.instructions
    def record(ctx: RunContext[object]) -> str:
        seen.append(ctx.user_id)
        return ''

    first = await agent.run('hi', user_id='u-1', metadata={'user_id': 'u-meta'})
    await agent.run('again', message_history=first.all_messages(), metadata={'user_id': 'u-meta'})
    assert seen == ['u-1', None]


async def test_concurrent_runs_keep_their_own_user_id():
    seen: list[tuple[str, str | None]] = []
    gate = asyncio.Event()
    inner = Agent(TestModel(call_tools=['read_user']), name='inner')

    @inner.tool
    def read_user(ctx: RunContext[object]) -> str:
        seen.append(('inner', ctx.user_id))
        return 'ok'

    outer = Agent(TestModel(call_tools=['delegate']), name='outer')

    @outer.tool
    async def delegate(ctx: RunContext[object]) -> str:
        # Both outer runs are active before either starts its inner run.
        if ctx.user_id == 'u-1':
            await gate.wait()
        else:
            gate.set()
        await inner.run('delegated')
        return str(ctx.user_id)

    first, second = await asyncio.gather(outer.run('hi', user_id='u-1'), outer.run('hi', user_id='u-2'))

    assert (first.output, second.output) == ('{"delegate":"u-1"}', '{"delegate":"u-2"}')
    assert sorted(seen) == [('inner', 'u-1'), ('inner', 'u-2')]


def test_run_stream_sync_user_id():
    seen: list[str | None] = []
    result = _recording_agent(seen).run_stream_sync('hi', user_id='u-6')
    result.get_output()
    assert seen == ['u-6']


async def test_wrapper_agent_forwards_user_id():
    seen: list[str | None] = []
    wrapper = WrapperAgent(_recording_agent(seen))
    await wrapper.run('hi', user_id='u-w')
    async with wrapper.iter('hi', user_id='u-w') as agent_run:
        async for _ in agent_run:
            pass
    assert seen == ['u-w', 'u-w']


def _delegating_agent(seen: list[tuple[str | None, str | None]]) -> Agent[object, str]:
    """An agent whose tool starts a nested run without a `user_id`, recording who each run is."""
    inner = Agent(TestModel(call_tools=['read_user']), name='inner')

    @inner.tool
    def read_user(ctx: RunContext[object]) -> str:
        seen.append(('inner', ctx.user_id))
        return 'ok'

    outer = Agent(TestModel(call_tools=['delegate']), name='outer')

    @outer.tool
    async def delegate(ctx: RunContext[object]) -> str:
        await inner.run('delegated')
        return 'done'

    return outer


@pytest.mark.parametrize('advance_first', ['alice', 'bob'])
async def test_interleaved_runs_start_nested_runs_as_their_own_user(advance_first: str):
    seen: list[tuple[str | None, str | None]] = []
    agent = _delegating_agent(seen)

    async with agent.iter('hi', user_id='alice') as alice, agent.iter('hi', user_id='bob') as bob:
        runs = {'alice': alice, 'bob': bob}
        order = [advance_first, 'bob' if advance_first == 'alice' else 'alice']
        for name in order:
            async for _ in runs[name]:
                pass
            seen.append(('finished', name))

    # Each nested run belongs to the run being advanced, not the one opened last.
    other = order[1]
    assert seen == [('inner', advance_first), ('finished', advance_first), ('inner', other), ('finished', other)]
    # Nothing stays bound once both runs are done.
    after: list[str | None] = []
    await _recording_agent(after).run('hi')
    assert after == [None]


async def test_for_run_hook_starting_a_run_inherits_user_id():
    seen: list[str | None] = []
    inner = _recording_agent(seen)

    @dataclass
    class StartsRun(AbstractCapability[object]):
        async def for_run(self, ctx: RunContext[object]) -> AbstractCapability[object]:
            await inner.run('from for_run')
            return self

    agent = Agent(TestModel(), capabilities=[StartsRun()])
    await agent.run('hi', user_id='u-hook')
    assert seen == ['u-hook']


@pytest.mark.parametrize('order', [('alice', 'bob'), ('bob', 'alice')])
async def test_streamed_model_request_hook_starts_nested_runs_as_the_streamed_runs_user(order: tuple[str, str]):
    seen: list[str | None] = []
    pairs: list[tuple[str | None, str | None]] = []
    inner = _recording_agent(seen)

    @dataclass
    class StartsRun(AbstractCapability[object]):
        async def before_model_request(
            self, ctx: RunContext[object], request_context: ModelRequestContext
        ) -> ModelRequestContext:
            await inner.run('from the hook')
            pairs.append((ctx.user_id, seen[-1]))
            return request_context

    agent = Agent(TestModel(custom_output_text='streamed'), capabilities=[StartsRun()])

    async with (
        agent.run_stream('hi', user_id='alice') as alice,
        agent.run_stream('hi', user_id='bob') as bob,
    ):
        results = {'alice': alice, 'bob': bob}
        for name in order:
            await results[name].get_output()

    # Each run's hook starts its nested run as that run's user, whichever opened last or finished first.
    assert sorted(pairs, key=str) == [('alice', 'alice'), ('bob', 'bob')]


async def test_a_tool_step_stream_runs_tools_as_the_runs_user_and_leaves_its_consumer_unbound():
    seen: list[str | None] = []
    agent = _recording_agent(seen)
    consumer_seen: list[str | None] = []
    from_consumer = _recording_agent(consumer_seen)

    async with agent.iter('hi', user_id='u-close') as run:
        async for node in run:
            if Agent.is_call_tools_node(node):
                async with node.stream(run.ctx) as events:
                    async for _ in events:
                        # A run the consumer starts between events isn't for the streamed run's user.
                        await from_consumer.run('between events')

    assert seen == ['u-close']
    assert consumer_seen and set(consumer_seen) == {None}


@pytest.mark.parametrize('fail', [False, True])
async def test_post_run_hooks_start_nested_runs_as_the_runs_user_not_the_callers(fail: bool):
    """`after_run` and `on_run_error` run after the run's body, which the caller drives; they still act for the run's user."""
    seen: list[str | None] = []
    recorder = _recording_agent(seen)

    @dataclass
    class StartsRunAfter(AbstractCapability[object]):
        async def after_run(self, ctx: RunContext[object], *, result: AgentRunResult[Any]) -> AgentRunResult[Any]:
            await recorder.run('from after_run')
            return result

        async def on_run_error(self, ctx: RunContext[object], *, error: BaseException) -> AgentRunResult[Any]:
            await recorder.run('from on_run_error')
            raise error

    def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        if fail:
            raise RuntimeError('model failed')
        return ModelResponse(parts=[TextPart('done')])

    bobs = Agent(FunctionModel(respond), capabilities=[StartsRunAfter()])
    caller = Agent(TestModel(call_tools=['run_for_bob']))

    @caller.tool_plain
    async def run_for_bob() -> str:
        try:
            await bobs.run('hi', user_id='bob')
        except RuntimeError:
            pass
        return 'ok'

    await caller.run('go', user_id='alice')
    assert seen == ['bob']


async def test_a_tool_step_its_consumer_stops_early_finishes_as_the_runs_user():
    """A consumer that stops iterating a tool step leaves the rest of the step, hooks included, to finish as the run's user."""
    seen: list[str | None] = []
    recorder = _recording_agent(seen)

    @dataclass
    class StartsRunAfterTool(AbstractCapability[object]):
        async def after_tool_execute(
            self,
            ctx: RunContext[object],
            *,
            call: ToolCallPart,
            tool_def: ToolDefinition,
            args: ValidatedToolArgs,
            result: Any,
        ) -> Any:
            await recorder.run('after the tool')
            return result

    agent = Agent(TestModel(call_tools=['noop']), capabilities=[StartsRunAfterTool()])

    @agent.tool_plain
    def noop() -> str:
        return 'ok'

    async with agent.iter('hi', user_id='u-early') as run:
        async for node in run:
            if Agent.is_call_tools_node(node):
                async with node.stream(run.ctx) as events:
                    async for _ in events:
                        break

    assert seen == ['u-early']


async def test_run_stream_exhaustive_tool_validation_starts_nested_runs_as_the_streamed_runs_user():
    """With `end_strategy='exhaustive'`, the tool calls left after a streamed final result are processed as the consumer
    completes the stream; an argument validator that starts a run does so as the streamed run's user."""
    seen: list[str | None] = []
    recorder = _recording_agent(seen)

    async def stream_text_then_tool(
        messages: list[ModelMessage], info: AgentInfo
    ) -> AsyncIterator[str | DeltaToolCalls]:
        yield 'done'
        yield {0: DeltaToolCall(name='lookup', json_args='{}', tool_call_id='call-1')}

    async def check(ctx: RunContext[object]) -> None:
        await recorder.run('from the args validator')

    bobs = Agent(FunctionModel(stream_function=stream_text_then_tool), end_strategy='exhaustive')

    @bobs.tool(args_validator=check)
    def lookup(ctx: RunContext[object]) -> str:
        return 'looked up'

    caller = Agent(TestModel(call_tools=['stream_for_bob']))

    @caller.tool_plain
    async def stream_for_bob() -> str:
        async with bobs.run_stream('hi', user_id='bob') as result:
            await result.get_output()
        return 'ok'

    await caller.run('go', user_id='alice')
    assert seen == ['bob']


async def test_a_tool_step_stream_closed_after_a_consumer_error_cleans_up_as_the_runs_user():
    """When a consumer of a tool step's stream fails, the stream is closed without the drain; the wrappers' cleanup
    still runs as the run's user."""
    seen: list[str | None] = []
    recorder = _recording_agent(seen)

    @dataclass
    class StartsRunOnCleanup(AbstractCapability[object]):
        async def wrap_run_event_stream(
            self, ctx: RunContext[object], *, stream: AsyncIterable[AgentStreamEvent]
        ) -> AsyncIterable[AgentStreamEvent]:
            try:
                async for event in stream:
                    yield event
            finally:
                await recorder.run('from the stream cleanup')

    agent = Agent(TestModel(call_tools=['noop']), capabilities=[StartsRunOnCleanup()])

    @agent.tool_plain
    def noop() -> str:
        # The consumer fails on the call event, before the tool runs.
        return 'ok'  # pragma: no cover

    with pytest.raises(RuntimeError, match='consumer failed'):
        async with agent.iter('hi', user_id='u-error') as run:
            # Both loops are left by the raise below, never by running out.
            async for node in run:  # pragma: no branch
                if Agent.is_call_tools_node(node):
                    async with node.stream(run.ctx) as events:
                        async for _ in events:  # pragma: no branch
                            raise RuntimeError('consumer failed')

    assert seen and set(seen) == {'u-error'}


class _UserRecordingContinuationModel(ScriptedContinuationModel):
    """Starts a run as each streamed segment opens, recording the `user_id` it inherits."""

    def __init__(self, segments: list[StreamSegment]) -> None:
        super().__init__(segments=segments)
        self.seen: list[str | None] = []
        self._recorder = _recording_agent(self.seen)

    @asynccontextmanager
    async def request_stream(
        self,
        messages: list[ModelMessage],
        model_settings: ModelSettings | None,
        model_request_parameters: ModelRequestParameters,
        run_context: RunContext[Any] | None = None,
    ) -> AsyncGenerator[StreamedResponse]:
        await self._recorder.run('a segment opens')
        async with super().request_stream(messages, model_settings, model_request_parameters, run_context) as sr:
            yield sr


async def test_streamed_continuation_segments_open_as_the_runs_user():
    # Later segments open lazily while the caller iterates the stream, outside any node binding.
    model = _UserRecordingContinuationModel(
        [
            StreamSegment(['a'], 'suspended', 'r1', input_tokens=1, output_tokens=1),
            StreamSegment(['b'], 'complete', 'r1', input_tokens=1, output_tokens=1),
        ]
    )
    agent = Agent(model)

    async with agent.run_stream('hi', user_id='u-1') as result:
        await result.get_output()

    assert model.seen == ['u-1', 'u-1']
    after: list[str | None] = []
    await _recording_agent(after).run('after the stream')
    assert after == [None]


@pytest.mark.parametrize('callback', ['before_node_run', 'event_stream_handler', 'output_validator'])
async def test_run_stream_callbacks_start_nested_runs_as_the_streamed_runs_user_not_the_callers(callback: str):
    """`run_stream()` runs `before_node_run`, the event stream handler and output validators as the consumer drives it."""
    seen: list[str | None] = []
    recorder = _recording_agent(seen)

    @dataclass
    class StartsRunBeforeNode(AbstractCapability[object]):
        async def before_node_run(self, ctx: RunContext[object], *, node: AgentNode[object]) -> AgentNode[object]:
            await recorder.run('from before_node_run')
            return node

    async def handler(ctx: RunContext[object], events: AsyncIterable[AgentStreamEvent]) -> None:
        async for _ in events:
            pass
        await recorder.run('from the event stream handler')

    bobs = Agent(
        TestModel(custom_output_text='streamed'),
        capabilities=[StartsRunBeforeNode()] if callback == 'before_node_run' else [],
    )

    @bobs.output_validator
    async def validate(output: str) -> str:
        if callback == 'output_validator':
            await recorder.run('from the output validator')
        return output

    caller = Agent(TestModel(call_tools=['stream_for_bob']))

    @caller.tool_plain
    async def stream_for_bob() -> str:
        async with bobs.run_stream(
            'hi', user_id='bob', event_stream_handler=handler if callback == 'event_stream_handler' else None
        ) as result:
            await result.get_output()
        return 'ok'

    await caller.run('go', user_id='alice')
    assert seen and set(seen) == {'bob'}
