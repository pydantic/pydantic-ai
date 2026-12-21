"""`get_current_run_context()` is set for the whole agent run, so code without a `RunContext` can find its run.

These use `TestModel` and `FunctionModel` rather than VCR because what they assert, which `RunContext` is current at
each hook and that a task or sub-agent run restores the outer one, never appears in a recorded provider exchange.
"""

from __future__ import annotations

import asyncio
from collections.abc import AsyncGenerator, AsyncIterable, Awaitable, Callable
from contextlib import asynccontextmanager
from contextvars import Context, ContextVar, copy_context
from dataclasses import dataclass, field
from typing import Any

import pytest

from pydantic_ai import Agent, AgentStreamEvent, ModelMessage, ModelRequestContext, ModelResponse, RunContext
from pydantic_ai._run_context import (
    RUN_STEP_VALUES_VAR,
    RunStepValues,
    entered_in_run_step,
    get_current_run_context,
    run_step_scope,
)
from pydantic_ai.capabilities import AbstractCapability, ProcessHistory, RawToolArgs
from pydantic_ai.capabilities.abstract import AgentNode, NodeResult, WrapNodeRunHandler, WrapRunHandler
from pydantic_ai.messages import ToolCallPart
from pydantic_ai.models.function import AgentInfo, FunctionModel
from pydantic_ai.models.test import TestModel
from pydantic_ai.run import AgentRun, AgentRunResult
from pydantic_ai.tools import ToolDefinition
from pydantic_ai.usage import RunUsage
from pydantic_graph import End

from .conftest import Instrumented, try_import

with try_import() as otel_sdk_installed:
    from opentelemetry.sdk.trace import ReadableSpan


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


STEP_VAR: ContextVar[str | None] = ContextVar('test_current_run_context.step_var', default=None)
"""Set by `StepProbe.wrap_run` to the run's deps, so a step can tell whose `wrap_run` values it sees."""


@dataclass
class Seen:
    location: str
    run_id: str | None
    current_run_id: str | None
    step_var: str | None
    deps: str

    @property
    def sees_its_own_run(self) -> bool:
        return self.current_run_id == self.run_id and self.step_var == self.deps


@dataclass
class StepProbe(AbstractCapability[str]):
    """Records, at each step, which run's context and `wrap_run` value are current."""

    seen: list[Seen] = field(default_factory=list[Seen])

    def record(self, location: str, ctx: RunContext[str]) -> None:
        current = get_current_run_context()
        self.seen.append(
            Seen(location, ctx.run_id, current.run_id if current is not None else None, STEP_VAR.get(), ctx.deps)
        )

    async def wrap_run(self, ctx: RunContext[str], *, handler: WrapRunHandler) -> AgentRunResult[object]:
        token = STEP_VAR.set(ctx.deps)
        try:
            return await handler()
        finally:
            STEP_VAR.reset(token)

    async def before_node_run(self, ctx: RunContext[str], *, node: AgentNode[str]) -> AgentNode[str]:
        self.record('before_node_run', ctx)
        return node

    async def after_node_run(
        self, ctx: RunContext[str], *, node: AgentNode[str], result: NodeResult[str]
    ) -> NodeResult[str]:
        self.record('after_node_run', ctx)
        return result

    async def wrap_run_event_stream(
        self, ctx: RunContext[str], *, stream: AsyncIterable[AgentStreamEvent]
    ) -> AsyncIterable[AgentStreamEvent]:
        async for event in stream:
            self.record('wrap_run_event_stream', ctx)
            yield event


def build_step_agent(probe: StepProbe) -> Agent[str, str]:
    agent = Agent(TestModel(call_tools=['tool']), deps_type=str, capabilities=[probe])

    @agent.tool
    async def tool(ctx: RunContext[str]) -> str:
        probe.record('tool', ctx)
        return 'ok'

    @agent.output_validator
    def validate(ctx: RunContext[str], output: str) -> str:
        probe.record('output_validator', ctx)
        return output

    return agent


async def _stream_step(agent_run: AgentRun[str, str], node: AgentNode[str]) -> NodeResult[str]:
    """Stream the node's events, if it has any, then run it."""
    if Agent.is_model_request_node(node) or Agent.is_call_tools_node(node):
        async with node.stream(agent_run.ctx) as events:
            async for _ in events:
                pass
    return await agent_run.next(node)


async def _advance_in_turn(
    runs: list[AgentRun[str, str]],
    step: Callable[[AgentRun[str, str], AgentNode[str]], Awaitable[NodeResult[str]]] | None = None,
) -> None:
    """Advance each run one node in turn, from this task, until every run reaches `End`, with `step` or `AgentRun.next`."""
    nodes: list[NodeResult[str]] = [agent_run.next_node for agent_run in runs]
    while not all(isinstance(node, End) for node in nodes):
        for index, agent_run in enumerate(runs):
            node = nodes[index]
            # Runs of the same agent reach `End` together, so this is a conditional expression rather than a branch.
            nodes[index] = (
                node
                if isinstance(node, End)
                else await (step(agent_run, node) if step is not None else agent_run.next(node))
            )


async def test_a_single_runs_steps_see_a_context_with_the_current_run_step():
    """In a single run, the context current in a node hook is built for that step, so its `run_step` is the run's
    current one rather than the one the run started with."""
    run_steps: list[tuple[int, int]] = []

    @dataclass
    class RunSteps(AbstractCapability[object]):
        async def before_node_run(self, ctx: RunContext[object], *, node: AgentNode[object]) -> AgentNode[object]:
            current = get_current_run_context()
            assert current is not None
            run_steps.append((current.run_step, ctx.run_step))
            return node

    await Agent(TestModel(call_tools=[]), capabilities=[RunSteps()]).run('go')
    assert run_steps and all(current == own for current, own in run_steps)
    assert len({own for _, own in run_steps}) > 1


async def test_each_step_sees_its_own_run_context_with_two_runs_advanced_from_one_task():
    """Two runs opened with `iter()` in one task and advanced in turn: each step of each run sees that run's context
    and the values its `wrap_run` set."""
    probe = StepProbe()
    agent = build_step_agent(probe)
    async with agent.iter('a', deps='A') as run_a, agent.iter('b', deps='B') as run_b:
        await _advance_in_turn([run_a, run_b], _stream_step)
    assert run_a.result is not None and run_b.result is not None

    assert {seen.location for seen in probe.seen} == {
        'before_node_run',
        'after_node_run',
        'wrap_run_event_stream',
        'tool',
        'output_validator',
    }
    assert {seen.deps for seen in probe.seen} == {'A', 'B'}
    assert [seen for seen in probe.seen if not seen.sees_its_own_run] == []
    assert get_current_run_context() is None
    assert STEP_VAR.get() is None


async def test_each_step_sees_its_own_run_context_with_two_run_streams_consumed_from_one_task():
    """Two `run_stream()` runs opened in one task and consumed in turn: the hooks, tools, event stream handler and
    output validator each see their own run's context and `wrap_run` values."""
    probe = StepProbe()
    agent = build_step_agent(probe)

    async def handler(ctx: RunContext[str], events: AsyncIterable[AgentStreamEvent]) -> None:
        async for _ in events:
            probe.record('event_stream_handler', ctx)

    async with (
        agent.run_stream('a', deps='A', event_stream_handler=handler) as stream_a,
        agent.run_stream('b', deps='B', event_stream_handler=handler) as stream_b,
    ):
        async for _ in stream_a.stream_text(debounce_by=None):
            pass
        async for _ in stream_b.stream_text(debounce_by=None):
            pass
        assert await stream_a.get_output() == await stream_b.get_output()

    assert {'before_node_run', 'event_stream_handler', 'tool', 'output_validator'} <= {
        seen.location for seen in probe.seen
    }
    assert {seen.deps for seen in probe.seen} == {'A', 'B'}
    assert [seen for seen in probe.seen if not seen.sees_its_own_run] == []
    assert get_current_run_context() is None


async def test_a_run_iterated_from_a_tool_sees_its_own_context_at_each_step():
    """A run iterated from a tool of another run: each of its steps sees its own context and `wrap_run` values."""
    inner_probe = StepProbe()
    inner = build_step_agent(inner_probe)
    outer: Agent[object, str] = Agent(TestModel(call_tools=['delegate']))

    @outer.tool
    async def delegate(ctx: RunContext[object]) -> str:
        async with inner.iter('go', deps='inner') as inner_run:
            async for _ in inner_run:
                pass
        return 'done'

    await outer.run('go')
    assert inner_probe.seen and [seen for seen in inner_probe.seen if not seen.sees_its_own_run] == []


async def test_a_value_a_step_sets_carries_to_its_own_runs_later_steps():
    """A hook that changes a value `wrap_run` set, without restoring it, changes it for the rest of its own run: its
    later steps and `after_run` see the change, and another run advanced from the same task never does."""
    seen: list[tuple[str, str, str | None]] = []

    @dataclass
    class Changes(StepProbe):
        async def before_node_run(self, ctx: RunContext[str], *, node: AgentNode[str]) -> AgentNode[str]:
            seen.append((ctx.deps, 'before_node_run', STEP_VAR.get()))
            STEP_VAR.set(f'changed-{ctx.deps}')
            return node

        async def after_run(self, ctx: RunContext[str], *, result: AgentRunResult[object]) -> AgentRunResult[object]:
            seen.append((ctx.deps, 'after_run', STEP_VAR.get()))
            return result

    agent = Agent(TestModel(), deps_type=str, capabilities=[Changes()])
    async with agent.iter('a', deps='A') as run_a, agent.iter('b', deps='B') as run_b:
        await _advance_in_turn([run_a, run_b])

    for deps in ('A', 'B'):
        values = [value for run, _, value in seen if run == deps]
        assert values[0] == deps
        assert values[1:] and set(values[1:]) == {f'changed-{deps}'}
    assert ('A', 'after_run', 'changed-A') in seen
    assert ('B', 'after_run', 'changed-B') in seen


@pytest.mark.skipif(not otel_sdk_installed(), reason='opentelemetry-sdk not installed')
async def test_each_steps_spans_are_under_its_own_runs_span_with_two_runs_advanced_from_one_task(
    instrumented: Instrumented,
):
    """With two runs advanced in turn from one task, each run's model request and tool spans are children of that
    run's own `invoke_agent` span, which `Instrumentation.wrap_run` made current."""
    instrumentation, exporter = instrumented(True)
    agent = Agent(TestModel(call_tools=['tool']), deps_type=str, capabilities=[instrumentation])

    @agent.tool
    def tool(ctx: RunContext[str]) -> str:
        return ctx.deps

    async with agent.iter('prompt-a', deps='prompt-a') as run_a, agent.iter('prompt-b', deps='prompt-b') as run_b:
        await _advance_in_turn([run_a, run_b])

    def run_of(span: ReadableSpan) -> str:
        """Which run a span is for, from the content it records: the prompt, or the deps the tool returns."""
        attributes = span.attributes or {}
        recorded = str(
            attributes.get('pydantic_ai.all_messages')
            or attributes.get('gen_ai.input.messages')
            or attributes.get('gen_ai.tool.call.result')
        )
        [run] = [run for run in ('prompt-a', 'prompt-b') if run in recorded]
        return run

    spans = exporter.get_finished_spans()
    by_id = {span.context.span_id: span for span in spans if span.context is not None}
    steps = [span for span in spans if span.name in ('chat test', 'execute_tool tool')]
    parents: list[tuple[str, str, str | None, str | None]] = []
    for span in steps:
        parent = by_id[span.parent.span_id] if span.parent is not None else None
        if parent is None:
            parents.append((span.name, run_of(span), None, None))
        else:
            parents.append((span.name, run_of(span), parent.name, run_of(parent)))
    parents.sort()
    # Every model request and tool span, two requests and one tool call per run, under its own run's span.
    assert parents == [
        ('chat test', 'prompt-a', 'invoke_agent agent', 'prompt-a'),
        ('chat test', 'prompt-a', 'invoke_agent agent', 'prompt-a'),
        ('chat test', 'prompt-b', 'invoke_agent agent', 'prompt-b'),
        ('chat test', 'prompt-b', 'invoke_agent agent', 'prompt-b'),
        ('execute_tool tool', 'prompt-a', 'invoke_agent agent', 'prompt-a'),
        ('execute_tool tool', 'prompt-b', 'invoke_agent agent', 'prompt-b'),
    ]


NO_DEFAULT_VAR: ContextVar[str] = ContextVar('test_current_run_context.no_default_var')


def test_a_step_closed_in_another_context_sets_what_was_current_before_back():
    """A step closed in a different `Context` than it began in, as a Temporal workflow evicted mid-step is, sets the
    values that were current before it back there, so neither the run context nor a `wrap_run` value stays behind.

    A variable with neither a value nor a default before the step can't be unset there, so it keeps the step's.
    Driven through `run_step_scope` directly: an eviction can't be brought about in-process through the public API.
    """
    run_context = RunContext(deps=None, model=TestModel(), usage=RunUsage())
    step = run_step_scope(run_context, [(STEP_VAR, 'A'), (NO_DEFAULT_VAR, 'A')])
    entered_in = copy_context()
    entered_in.run(step.__enter__)
    # A copy taken after the step began carries its values, but `reset` with tokens from `entered_in` raises there.
    closed_in = entered_in.run(copy_context)
    closed_in.run(step.__exit__, None, None, None)
    assert closed_in.run(get_current_run_context) is None
    assert closed_in.run(STEP_VAR.get) is None
    assert closed_in.run(NO_DEFAULT_VAR.get) == 'A'


async def test_each_step_sees_its_own_values_when_two_runs_share_a_run_id():
    """Two live runs given the same `run_id`, advanced in turn from one task: each step still sees its own run's
    `wrap_run` values, since which run's values are current isn't told by `run_id`."""
    probe = StepProbe()
    agent = build_step_agent(probe)
    async with agent.iter('a', deps='A', run_id='shared') as run_a, agent.iter('b', deps='B', run_id='shared') as run_b:
        await _advance_in_turn([run_a, run_b])
    assert {seen.deps for seen in probe.seen} == {'A', 'B'}
    assert [seen for seen in probe.seen if seen.step_var != seen.deps] == []


def test_a_step_closed_in_a_context_without_its_runs_values_keeps_none_of_that_contexts_values():
    """A step closed in a `Context` that doesn't hold its run's values leaves the run's kept values as they were."""
    run_context = RunContext(deps=None, model=TestModel(), usage=RunUsage())
    run_values = RunStepValues([(STEP_VAR, 'A')])
    step = run_step_scope(run_context, run_values)
    entered_in = copy_context()
    entered_in.run(step.__enter__)
    entered_in.run(STEP_VAR.set, 'changed')
    copy_context().run(step.__exit__, None, None, None)
    assert run_values == [(STEP_VAR, 'A')]

    step = run_step_scope(run_context, run_values)
    entered_in = copy_context()
    entered_in.run(step.__enter__)
    entered_in.run(STEP_VAR.set, 'changed')
    entered_in.run(step.__exit__, None, None, None)
    assert run_values == [(STEP_VAR, 'changed')]


async def test_a_runs_steps_after_a_run_opened_in_it_closes_see_its_latest_values():
    """A run opened while another is open, and closed before it: the first run's later steps still see the values its
    own steps last set, not the ones that were current when the second run opened."""
    seen: list[tuple[str, str | None]] = []

    @dataclass
    class Counts(StepProbe):
        async def before_node_run(self, ctx: RunContext[str], *, node: AgentNode[str]) -> AgentNode[str]:
            seen.append((ctx.deps, STEP_VAR.get()))
            STEP_VAR.set(f'{ctx.deps}-{len(seen)}')
            return node

    agent = Agent(TestModel(), deps_type=str, capabilities=[Counts()])
    async with agent.iter('a', deps='A') as run_a:
        first_a = run_a.next_node
        assert not isinstance(first_a, End)
        node_a = await run_a.next(first_a)
        async with agent.iter('b', deps='B') as run_b:
            assert not isinstance(node_a, End)
            node_a = await run_a.next(node_a)
            first_b = run_b.next_node
            assert not isinstance(first_b, End)
            await run_b.next(first_b)
        expected = [value for run, value in seen if run == 'A']
        last_set = f'A-{max(index for index, (run, _) in enumerate(seen, 1) if run == "A")}'
        assert not isinstance(node_a, End)
        await run_a.next(node_a)
    after_b_closed = [value for run, value in seen if run == 'A'][len(expected)]
    assert after_b_closed == last_set


def test_a_scope_nested_in_a_step_that_applied_its_runs_values_keeps_what_the_step_set():
    """Where a step applied its run's values over another run's, a scope nested in it, like a streamed event's, finds
    what the step has set so far current, not the values the run's list held when the step began."""
    run_context = RunContext(deps=None, model=TestModel(), usage=RunUsage())
    other_values = RunStepValues([(STEP_VAR, 'B')])
    run_values = RunStepValues([(STEP_VAR, 'A')])

    def step() -> list[str | None]:
        seen: list[str | None] = []
        with run_step_scope(run_context, other_values):
            with run_step_scope(run_context, run_values):
                STEP_VAR.set('set in the step')
                with run_step_scope(run_context, run_values):
                    seen.append(STEP_VAR.get())
            seen.append(STEP_VAR.get())
        return seen

    assert copy_context().run(step) == ['set in the step', 'B']
    assert run_values == [(STEP_VAR, 'set in the step')]


def test_a_step_running_beside_another_step_of_its_run_applies_its_runs_values():
    """Where the context holds a run's marker with values older than its kept ones, a step opened beside another of
    the run's open steps, in a sibling task rather than nested in it, still gets the run's latest values."""
    run_context = RunContext(deps=None, model=TestModel(), usage=RunUsage())
    run_values = RunStepValues([(STEP_VAR, 'latest')])
    run_values.applied = True

    def stale_context() -> Context:
        RUN_STEP_VALUES_VAR.set(run_values)
        STEP_VAR.set('stale')
        return copy_context()

    base = copy_context().run(stale_context)
    first, beside = base.copy(), base.copy()
    first_step = run_step_scope(run_context, run_values)
    first.run(first_step.__enter__)
    beside_step = run_step_scope(run_context, run_values)
    beside.run(beside_step.__enter__)
    assert beside.run(STEP_VAR.get) == 'latest'
    beside.run(beside_step.__exit__, None, None, None)
    first.run(first_step.__exit__, None, None, None)


def test_a_value_the_closing_context_lacks_stays_as_the_run_kept_it():
    """A step's run keeps the value it had for a variable the context it closes in has no value for."""
    run_context = RunContext(deps=None, model=TestModel(), usage=RunUsage())
    run_values = RunStepValues([(NO_DEFAULT_VAR, 'kept')])

    def step() -> None:
        RUN_STEP_VALUES_VAR.set(run_values)
        with run_step_scope(run_context, run_values):
            pass

    copy_context().run(step)
    assert run_values == [(NO_DEFAULT_VAR, 'kept')]


async def test_an_exception_a_context_manager_suppresses_on_exit_in_a_step_is_not_raised():
    """`entered_in_run_step` exits the context manager as a step of the run, and leaves an exception it suppresses
    suppressed."""
    run_context = RunContext(deps=None, model=TestModel(), usage=RunUsage())
    exited_in: list[RunContext[None] | None] = []

    @asynccontextmanager
    async def suppressing() -> AsyncGenerator[None]:
        try:
            yield
        except ValueError:
            exited_in.append(get_current_run_context())

    async with entered_in_run_step(suppressing(), run_context):
        raise ValueError('suppressed')
    assert exited_in == [run_context]
