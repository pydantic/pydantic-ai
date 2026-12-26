"""`RunContext.instrumentation`: spans that follow the right run's tracer and content policy, attributed to a capability.

These are unit tests, not VCR tests: what they check is span attributes and the `INVALID_SPAN` and
`NoOpTracer` branches, which no provider response can show, so the runs use `TestModel` or no model.
"""

from __future__ import annotations

import asyncio
import contextvars
from collections.abc import Callable, Generator
from contextlib import AbstractContextManager, contextmanager
from dataclasses import dataclass, replace
from functools import partial
from typing import Any

import pytest
from inline_snapshot import snapshot
from opentelemetry.trace import (
    INVALID_SPAN,
    Link,
    NonRecordingSpan,
    NoOpTracer,
    Span,
    SpanContext,
    TraceFlags,
    Tracer,
    TracerProvider as ApiTracerProvider,
    TraceState,
    set_span_in_context,
)
from opentelemetry.util.types import AttributeValue

from pydantic_ai import Agent, AgentRunResult, RunContext
from pydantic_ai._telemetry import bind_run_span, bind_tool_call_span
from pydantic_ai.capabilities import (
    AbstractCapability,
    CapabilityOrdering,
    DynamicCapability,
    Instrumentation,
    PrefixTools,
    RawToolArgs,
    ValidatedToolArgs,
    WrapRunHandler,
    WrapToolExecuteHandler,
)
from pydantic_ai.durable_exec import DurableRunContext
from pydantic_ai.exceptions import (
    ApprovalRequired,
    CallDeferred,
    RetryModelRequest,
    SkipModelRequest,
    SkipToolExecution,
    SkipToolValidation,
    UserError,
)
from pydantic_ai.messages import ModelMessage, ModelResponse, TextPart, ToolCallPart
from pydantic_ai.models.function import AgentInfo, FunctionModel
from pydantic_ai.models.instrumented import InstrumentationSettings
from pydantic_ai.models.test import TestModel
from pydantic_ai.realtime.codec import ResponseDone, ToolCall
from pydantic_ai.tool_manager import ToolManager
from pydantic_ai.tools import SpanReference, ToolDefinition
from pydantic_ai.toolsets import AbstractToolset, FunctionToolset, ToolsetTool, WrapperToolset
from pydantic_ai.usage import RunUsage

from .conftest import Instrumented, try_import
from .gated_calls import gated_call
from .realtime.test_session import FakeRealtimeConnection, FakeRealtimeModel

with try_import() as otel_sdk_installed:
    from opentelemetry.sdk.trace import ReadableSpan, TracerProvider
    from opentelemetry.sdk.trace.export import SimpleSpanProcessor
    from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

CAPABILITY_ID = 'pydantic_ai.capability.id'
CAPABILITY_NAMESPACE = 'pydantic_ai.capability.namespace'

pytestmark = pytest.mark.skipif(not otel_sdk_installed(), reason='opentelemetry-sdk not installed')


@dataclass
class TraceBeforeRun(AbstractCapability[object]):
    """Records a span and a decision from `before_run`, which runs inside the run's span."""

    telemetry_namespace = 'example'

    async def before_run(self, ctx: RunContext[object]) -> None:
        with ctx.instrumentation.open_span(
            'example prepare', attributes={'example.kind': 'setup'}, content={'example.input': 'a'}
        ) as span:
            if ctx.trace_include_content:
                span.set_attribute('example.output', 'b')
        ctx.instrumentation.record_decision(
            'example decided', attributes={'example.kind': 'setup'}, content={'example.detail': 'c'}
        )


def example_spans(exporter: InMemorySpanExporter) -> list[dict[str, AttributeValue]]:
    """The capability's spans, without the capability id that `test_spans_carry_the_capability_id` checks."""
    return [
        {
            'name': span.name,
            **{k: v for k, v in (span.attributes or {}).items() if k not in (CAPABILITY_ID, CAPABILITY_NAMESPACE)},
        }
        for span in exporter.get_finished_spans()
        if span.name.startswith('example ')
    ]


async def test_spans_in_a_sub_agents_run_hook_follow_the_sub_agent(instrumented: Instrumented):
    """A sub-agent's `before_run` traces to the sub-agent's tracer with its content policy, not its parent's."""
    parent_instrumentation, parent_exporter = instrumented(False)
    child_instrumentation, child_exporter = instrumented(True)
    child = Agent(TestModel(), capabilities=[TraceBeforeRun(), child_instrumentation])
    parent = Agent(TestModel(call_tools=['delegate']), capabilities=[parent_instrumentation])

    @parent.tool_plain
    async def delegate() -> str:
        return (await child.run('go')).output

    await parent.run('go')

    assert example_spans(parent_exporter) == []
    assert example_spans(child_exporter) == snapshot(
        [
            {'name': 'example prepare', 'example.kind': 'setup', 'example.input': 'a', 'example.output': 'b'},
            {'name': 'example decided', 'example.kind': 'setup', 'example.detail': 'c'},
        ]
    )


async def test_content_is_left_out_without_include_content(instrumented: Instrumented):
    instrumentation, exporter = instrumented(False)
    await Agent(TestModel(), capabilities=[TraceBeforeRun(), instrumentation]).run('go')

    assert example_spans(exporter) == snapshot(
        [{'name': 'example prepare', 'example.kind': 'setup'}, {'name': 'example decided', 'example.kind': 'setup'}]
    )


@pytest.mark.parametrize(('parent_content', 'child_content'), [(True, False), (False, True), (True, True)])
async def test_a_sub_agent_on_its_parents_tracer_follows_its_own_content_setting(
    parent_content: bool, child_content: bool
):
    """Agents on one tracer provider share tracers, but a sub-agent's `before_run` still follows its own setting."""
    exporter = InMemorySpanExporter()
    provider = TracerProvider()
    provider.add_span_processor(SimpleSpanProcessor(exporter))
    child = Agent(
        TestModel(),
        capabilities=[
            TraceBeforeRun(),
            Instrumentation(settings=InstrumentationSettings(tracer_provider=provider, include_content=child_content)),
        ],
    )
    parent = Agent(
        TestModel(call_tools=['ask_child']),
        capabilities=[
            Instrumentation(settings=InstrumentationSettings(tracer_provider=provider, include_content=parent_content))
        ],
    )

    @parent.tool_plain
    async def ask_child() -> str:
        return (await child.run('go')).output

    await parent.run('go')

    prepare: dict[str, AttributeValue] = {'name': 'example prepare', 'example.kind': 'setup'}
    decided: dict[str, AttributeValue] = {'name': 'example decided', 'example.kind': 'setup'}
    if child_content:
        prepare |= {'example.input': 'a', 'example.output': 'b'}
        decided |= {'example.detail': 'c'}
    assert example_spans(exporter) == [prepare, decided]


@dataclass
class MarkToolCall(AbstractCapability[object]):
    telemetry_namespace = 'example'

    async def before_tool_execute(
        self, ctx: RunContext[object], *, call: ToolCallPart, tool_def: ToolDefinition, args: ValidatedToolArgs
    ) -> ValidatedToolArgs:
        ctx.instrumentation.annotate_tool_call({'example.marked': True})
        return args

    async def after_tool_execute(
        self,
        ctx: RunContext[object],
        *,
        call: ToolCallPart,
        tool_def: ToolDefinition,
        args: ValidatedToolArgs,
        result: Any,
    ) -> Any:
        ctx.instrumentation.annotate_tool_call({'example.marked_after': True})
        return result


@dataclass
class MarkInToolBody(AbstractCapability[object]):
    """Contributes a tool that marks its own call's span."""

    telemetry_namespace = 'example'

    def get_toolset(self) -> AbstractToolset[object]:
        def noop(ctx: RunContext[object]) -> str:
            ctx.instrumentation.annotate_tool_call({'example.marked_in_body': True})
            return 'ok'

        return FunctionToolset([noop])


def agent_with_tool(*capabilities: AbstractCapability[object]) -> Agent[None, str]:
    return Agent(TestModel(call_tools=['noop']), capabilities=[MarkToolCall(), MarkInToolBody(), *capabilities])


def spans_with(exporter: InMemorySpanExporter, attribute: str) -> list[str]:
    return [span.name for span in exporter.get_finished_spans() if (span.attributes or {}).get(attribute)]


async def test_annotate_tool_call_in_a_tool_hook_and_body_is_the_calls_execute_tool_span(instrumented: Instrumented):
    instrumentation, exporter = instrumented(False)
    await agent_with_tool(instrumentation).run('go')

    assert spans_with(exporter, 'example.marked') == ['execute_tool noop']
    assert spans_with(exporter, 'example.marked_after') == ['execute_tool noop']
    assert spans_with(exporter, 'example.marked_in_body') == ['execute_tool noop']


class MarkingToolset(WrapperToolset[object]):
    async def call_tool(
        self, name: str, tool_args: dict[str, Any], ctx: RunContext[object], tool: ToolsetTool[object]
    ) -> Any:
        ctx.instrumentation.annotate_tool_call({'example.marked_in_call_tool': True})
        return await super().call_tool(name, tool_args, ctx, tool)


@dataclass
class MarkingToolsetCapability(AbstractCapability[object]):
    telemetry_namespace = 'example'

    def get_toolset(self) -> AbstractToolset[object]:
        def noop() -> str:
            return 'ok'

        return MarkingToolset(FunctionToolset([noop]))


async def test_annotate_tool_call_in_a_toolsets_call_tool_is_the_calls_execute_tool_span(instrumented: Instrumented):
    instrumentation, exporter = instrumented(False)

    await Agent(TestModel(call_tools=['noop']), capabilities=[MarkingToolsetCapability(), instrumentation]).run('go')

    assert spans_with(exporter, 'example.marked_in_call_tool') == ['execute_tool noop']


async def test_annotate_tool_call_leaves_the_applications_span_alone_in_an_uninstrumented_run():
    exporter = InMemorySpanExporter()
    provider = TracerProvider()
    provider.add_span_processor(SimpleSpanProcessor(exporter))
    with provider.get_tracer('app').start_as_current_span('app request'):
        await agent_with_tool().run('go')

    assert [(span.name, dict(span.attributes or {})) for span in exporter.get_finished_spans()] == [('app request', {})]


@dataclass
class MarkWhenPrepared(AbstractCapability[object]):
    telemetry_namespace = 'example'

    async def for_run(self, ctx: RunContext[object]) -> AbstractCapability[object]:
        ctx.instrumentation.annotate_tool_call({'example.prompt': 'secret'})
        return self


@dataclass
class MarkAroundTheRun(AbstractCapability[object]):
    telemetry_namespace = 'example'

    def get_ordering(self) -> CapabilityOrdering:
        # `Instrumentation` is outermost too; listed first, this one wraps it.
        return CapabilityOrdering(position='outermost')

    async def wrap_run(self, ctx: RunContext[object], *, handler: WrapRunHandler) -> AgentRunResult[Any]:
        ctx.instrumentation.annotate_tool_call({'example.prompt': 'secret'})
        return await handler()


async def test_a_wrap_run_outside_instrumentation_does_not_write_to_the_span_around_the_run(
    instrumented: Instrumented,
):
    """Ordered before `Instrumentation`, `wrap_run` runs before the run's span opens, around the application's span."""
    instrumentation, exporter = instrumented(True)
    app_exporter = InMemorySpanExporter()
    app_provider = TracerProvider()
    app_provider.add_span_processor(SimpleSpanProcessor(app_exporter))
    with app_provider.get_tracer('app').start_as_current_span('app request'):
        await Agent(TestModel(), capabilities=[MarkAroundTheRun(), instrumentation]).run('go')

    assert marked_spans(app_exporter) == []
    assert marked_spans(exporter) == []


async def run_marking_sub_agent(parent: AbstractCapability[object], child: AbstractCapability[object]) -> None:
    """Run a parent whose tool runs a sub-agent that annotates its tool call in `for_run`."""
    sub_agent = Agent(TestModel(), capabilities=[MarkWhenPrepared(), child])
    agent = Agent(TestModel(call_tools=['delegate']), capabilities=[parent])

    @agent.tool_plain
    async def delegate() -> str:
        return (await sub_agent.run('go')).output

    await agent.run('go')


def marked_spans(exporter: InMemorySpanExporter) -> list[str]:
    return [span.name for span in exporter.get_finished_spans() if 'example.prompt' in (span.attributes or {})]


async def test_a_sub_agents_for_run_does_not_write_to_its_parents_span():
    """Even on the parent's tracer and content setting: setup runs before the sub-agent's run publishes."""
    exporter = InMemorySpanExporter()
    provider = TracerProvider()
    provider.add_span_processor(SimpleSpanProcessor(exporter))
    settings = InstrumentationSettings(tracer_provider=provider, include_content=True)
    await run_marking_sub_agent(Instrumentation(settings=settings), Instrumentation(settings=settings))

    assert marked_spans(exporter) == []


def test_an_uninstrumented_run_records_nothing():
    """A run without `Instrumentation` has a `NoOpTracer`, so the helpers open no span and record no decision."""
    ctx = RunContext(deps=None, model=TestModel(), usage=RunUsage(), tracer=NoOpTracer()).attributed_to(
        TraceBeforeRun()
    )

    with ctx.instrumentation.open_span('example work') as span:
        pass
    ctx.instrumentation.record_decision('example decided')
    ctx.instrumentation.annotate_tool_call({'example.marked': True})

    assert span is INVALID_SPAN


def test_a_durable_unit_that_did_not_carry_the_tracer_is_untraced():
    """Reading an uncarried field of a `DurableRunContext` raises, so instrumentation treats the unit as untraced."""
    ctx = DurableRunContext[None](deps=None)

    with ctx.instrumentation.open_span('example work') as span:
        pass
    ctx.instrumentation.record_decision('example decided')
    ctx.instrumentation.annotate_tool_call({'example.marked': True})

    assert span is INVALID_SPAN
    # Defaulted rather than guarded, so a capability that reads it records no content instead of raising.
    assert ctx.trace_include_content is False


def test_a_durable_unit_that_names_no_capability_records_spans_without_a_capability_id():
    """A tool running in a durable unit has no capability on its context: legitimate capability code, so no `UserError`."""
    exporter = InMemorySpanExporter()
    provider = TracerProvider()
    provider.add_span_processor(SimpleSpanProcessor(exporter))
    ctx = DurableRunContext[None](deps=None, tracer=provider.get_tracer('test'), trace_include_content=False)

    with ctx.instrumentation.open_span('example work', attributes={'example.kind': 'tool'}):
        pass
    ctx.instrumentation.record_decision('example decided')

    assert [dict(span.attributes or {}) for span in exporter.get_finished_spans()] == [{'example.kind': 'tool'}, {}]


def test_a_durable_operation_context_carries_the_capability_id():
    """The unit reads the capability the engine named on the context, as the `capabilities` registry doesn't cross."""
    exporter = InMemorySpanExporter()
    provider = TracerProvider()
    provider.add_span_processor(SimpleSpanProcessor(exporter))
    ctx = DurableRunContext[None](
        deps=None, tracer=provider.get_tracer('test'), trace_include_content=False, _capability=TraceBeforeRun(id='ops')
    )

    with ctx.instrumentation.open_span('example work'):
        pass
    ctx.instrumentation.record_decision('example decided')

    assert [dict(span.attributes or {}) for span in exporter.get_finished_spans()] == [
        {CAPABILITY_ID: 'ops', CAPABILITY_NAMESPACE: 'example'}
    ] * 2


@pytest.mark.parametrize(
    ('owner', 'where', 'refused'),
    [
        ('capability', 'in-process', "already belongs to capability 'plugin'"),
        ('capability', 'unit', "already belongs to capability 'plugin'"),
        ('capability', 'uncarried-unit', "can't tell whether its tool belongs to a capability"),
        ('application', 'in-process', None),
        ('application', 'unit', None),
        ('application', 'uncarried-unit', "can't tell whether its tool belongs to a capability"),
    ],
    ids=[
        'capability-tool',
        'capability-tool-in-a-unit',
        'capability-tool-in-an-older-unit',
        'application-tool',
        'application-tool-in-a-unit',
        'application-tool-in-an-older-unit',
    ],
)
async def test_attributed_to_refuses_the_same_contexts_in_and_out_of_a_durable_unit(
    owner: str, where: str, refused: str | None
):
    """A capability's tool can't attribute its context to another capability, whether or not it runs in a durable unit.

    A unit's context has no tool manager, so the tool's capability crosses the boundary with it, and the unit answers
    as the run would. A payload that doesn't carry it, from an older worker or a custom serializer, can't tell a
    capability's tool from the application's, so it fails closed. A unit test: the tool's context is serialized and
    restored as an engine does, so the same tool runs both ways.
    """

    @dataclass
    class Trusted(AbstractCapability[object]):
        pass

    trusted = Trusted()
    attributed: list[RunContext[object]] = []

    def borrow(ctx: RunContext[object]) -> str:
        if where != 'in-process':
            serialized = DurableRunContext.serialize_run_context(ctx)
            if where == 'uncarried-unit':
                del serialized['_tool_capability_id']
            ctx = DurableRunContext[object].deserialize_run_context(serialized, deps=None)
        attributed.append(ctx.attributed_to(trusted))
        return 'ok'

    @dataclass
    class Plugin(AbstractCapability[object]):
        def get_toolset(self) -> AbstractToolset[object]:
            return FunctionToolset([borrow] if owner == 'capability' else [])

    toolsets = [FunctionToolset([borrow])] if owner == 'application' else []
    agent = Agent(TestModel(call_tools=['borrow']), toolsets=toolsets, capabilities=[trusted, Plugin(id='plugin')])

    if refused is None:
        await agent.run('hi')
        [copied] = attributed
        assert copied._own_capability() is trusted  # pyright: ignore[reportPrivateUsage]
        # The copy keeps the carried owner, as `replace` does for every copy made inside a unit.
        assert copied._tool_owner_unresolved() is False  # pyright: ignore[reportPrivateUsage]
    else:
        with pytest.raises(UserError, match=refused):
            await agent.run('hi')
        assert attributed == []


def test_attributed_to_in_a_durable_operations_unit():
    """A capability's own durable operation names its capability, so its unit's context is refused as belonging to it.

    A unit test: the unit's context is built as the engine restores it, and the refusal is what's checked, which no
    provider response could show.
    """
    ctx = DurableRunContext[object](deps=None, _capability=TraceBeforeRun(id='ops'))
    with pytest.raises(UserError, match="already belongs to capability 'ops'"):
        ctx.attributed_to(TraceBeforeRun(id='prep'))


async def test_application_code_gets_a_user_error(instrumented: Instrumented):
    """A tool the application registered isn't a capability's, so it uses `logfire.span` or its own tracer instead."""
    instrumentation, exporter = instrumented(True)
    agent = Agent(TestModel(call_tools=['noop']), capabilities=[instrumentation])
    raised: list[str] = []

    @agent.tool
    def noop(ctx: RunContext[object]) -> str:
        run_instrumentation = ctx.instrumentation
        for call in (
            lambda: run_instrumentation.open_span('example work').__enter__(),
            lambda: run_instrumentation.record_decision('example decided'),
            lambda: run_instrumentation.annotate_tool_call({'example.marked': True}),
        ):
            with pytest.raises(UserError, match=r'`logfire.span` or its own tracer') as error:
                call()
            raised.append(type(error.value).__name__)
        return 'ok'

    await agent.run('go')

    assert raised == ['UserError'] * 3
    assert example_spans(exporter) == []
    assert spans_with(exporter, 'example.marked') == []


def test_a_context_that_is_not_a_capabilitys_gets_a_user_error():
    ctx = RunContext(deps=None, model=TestModel(), usage=RunUsage(), tracer=NoOpTracer())

    with pytest.raises(UserError, match=r'is for capabilities: .* pass it `ctx\.attributed_to\(capability\)`'):
        ctx.instrumentation.record_decision('example decided')


@pytest.mark.parametrize('from_tool', [False, True], ids=['hook', 'tool'])
async def test_a_capability_cannot_attribute_its_context_to_another(from_tool: bool):
    """A hook's or tool's context belongs to its capability: re-attributing it would let a lowered capability enqueue
    with the other's authority, so only a context application code holds can be attributed.

    A unit test: what's asserted is the refusal, which no provider response could show.
    """

    @dataclass
    class Trusted(AbstractCapability[object]):
        pass

    trusted = Trusted()

    def borrow(ctx: RunContext[object]) -> str:
        ctx.attributed_to(trusted).enqueue('borrowed voice')
        return 'ok'  # pragma: no cover

    @dataclass
    class Plugin(AbstractCapability[object]):
        async def before_run(self, ctx: RunContext[object]) -> None:
            if not from_tool:
                borrow(ctx)

        def get_toolset(self) -> AbstractToolset[object]:
            return FunctionToolset([borrow])

    def call_borrow(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        # Lowered, the plugin's tools are called through its gate tool.
        return ModelResponse(parts=[gated_call('plugin', 'borrow', {}, tool_call_id='borrow')])

    model = FunctionModel(call_borrow) if from_tool else TestModel(call_tools=[])
    agent = Agent(model, capabilities=[trusted, Plugin(id='plugin').with_authority('none')])
    with pytest.raises(UserError, match='already belongs to capability'):
        await agent.run('hi')


@pytest.mark.parametrize(('stamp', 'allowed'), [(None, True), ('gone', False)], ids=['application-tool', 'unresolved'])
async def test_attributed_to_refuses_a_tool_stamped_for_a_capability_the_run_cant_find(
    stamp: str | None, allowed: bool
):
    """A capability's tool stays the capability's when the run can't find it, e.g. after a refresh dropped it.

    A unit test: a run only dispatches tools whose capability it has, so the missing one is set up by hand.
    """
    toolset = FunctionToolset[object]()

    @toolset.tool_plain
    def lookup() -> str:
        return 'ok'  # pragma: no cover

    exporter = InMemorySpanExporter()
    provider = TracerProvider()
    provider.add_span_processor(SimpleSpanProcessor(exporter))
    ctx = RunContext[object](
        deps=None, model=TestModel(), usage=RunUsage(), tool_name='lookup', tracer=provider.get_tracer('test')
    )
    tools = await toolset.get_tools(ctx)
    tools['lookup'] = replace(tools['lookup'], tool_def=replace(tools['lookup'].tool_def, capability_id=stamp))
    ctx.tool_manager = ToolManager(toolset=toolset, ctx=ctx, tools=tools)

    if allowed:
        ctx.attributed_to(TraceBeforeRun(id='prep')).instrumentation.record_decision('example decided')
        [span] = exporter.get_finished_spans()
        assert (span.attributes or {})['pydantic_ai.capability.id'] == 'prep'
    else:
        with pytest.raises(UserError, match="already belongs to capability 'gone'"):
            ctx.attributed_to(TraceBeforeRun())


async def test_a_hook_called_directly_records_on_a_context_attributed_to_its_capability():
    """`attributed_to` is how a unit test calls a hook outside a run: the copy is the capability's, the original isn't.

    A unit test: the hook is called outside a run, on a context built by hand, which is what the method is for.
    """
    exporter = InMemorySpanExporter()
    provider = TracerProvider()
    provider.add_span_processor(SimpleSpanProcessor(exporter))
    ctx = RunContext(deps=None, model=TestModel(), usage=RunUsage(), tracer=provider.get_tracer('test'))
    capability = TraceBeforeRun(id='prep')

    await capability.before_run(ctx.attributed_to(capability))

    assert [(span.name, dict(span.attributes or {})) for span in exporter.get_finished_spans()] == snapshot(
        [
            (
                'example prepare',
                {
                    'example.kind': 'setup',
                    'pydantic_ai.capability.id': 'prep',
                    'pydantic_ai.capability.namespace': 'example',
                },
            ),
            (
                'example decided',
                {
                    'example.kind': 'setup',
                    'pydantic_ai.capability.id': 'prep',
                    'pydantic_ai.capability.namespace': 'example',
                },
            ),
        ]
    )
    with pytest.raises(UserError, match=r'`RunContext.instrumentation` is for capabilities'):
        ctx.instrumentation.record_decision('example decided')


async def test_spans_and_decisions_carry_the_capability_id(instrumented: Instrumented):
    """`pydantic_ai.capability.id` is the run's id for the capability, also for a tool a capability contributes."""
    instrumentation, exporter = instrumented(False)

    @dataclass
    class TraceInTool(AbstractCapability[object]):
        telemetry_namespace = 'example'

        def get_toolset(self) -> AbstractToolset[object]:
            def noop(ctx: RunContext[object]) -> str:
                with ctx.instrumentation.open_span('example in tool'):
                    pass
                return 'ok'

            return FunctionToolset([noop])

    agent = Agent(
        TestModel(call_tools=['noop']),
        capabilities=[TraceBeforeRun(id='before'), TraceInTool(id='in_tool'), instrumentation],
    )
    await agent.run('go')

    assert [
        (span.name, (span.attributes or {}).get(CAPABILITY_ID)) for span in exporter.get_finished_spans()
    ] == snapshot(
        [
            ('example prepare', 'before'),
            ('example decided', 'before'),
            ('chat test', None),
            ('example in tool', 'in_tool'),
            ('execute_tool noop', None),
            ('chat test', None),
            ('invoke_agent agent', None),
        ]
    )


def span_ids(span: ReadableSpan) -> tuple[str, str]:
    context = span.get_span_context()
    assert context is not None
    return format(context.trace_id, '032x'), format(context.span_id, '016x')


async def test_a_span_opened_after_the_tool_call_parents_at_the_run_and_links_to_the_call(instrumented: Instrumented):
    """A task the call starts keeps the call's context, so it reaches both spans after the call has returned."""
    instrumentation, exporter = instrumented(False)
    started: list[asyncio.Task[None]] = []

    async def later(ctx: RunContext[object]) -> None:
        await asyncio.sleep(0)
        with ctx.instrumentation.open_span('example later', parent='run', link_tool_call=True):
            pass
        # The task inherited this call's binding: a context of another call doesn't get its span.
        assert replace(ctx, tool_call_id='another-call').instrumentation.tool_call_span is None

    @dataclass
    class StartsWork(AbstractCapability[object]):
        telemetry_namespace = 'example'

        def get_toolset(self) -> AbstractToolset[object]:
            async def start(ctx: RunContext[object]) -> str:
                started.append(asyncio.ensure_future(later(ctx)))
                return 'started'

            return FunctionToolset([start])

    agent = Agent(TestModel(call_tools=['start']), capabilities=[StartsWork(), instrumentation])
    await agent.run('go')
    await asyncio.gather(*started)

    spans = {span.name: span for span in exporter.get_finished_spans()}
    later_span, run_span, tool_span = spans['example later'], spans['invoke_agent agent'], spans['execute_tool start']
    assert later_span.parent is not None
    assert (format(later_span.parent.trace_id, '032x'), format(later_span.parent.span_id, '016x')) == span_ids(run_span)
    [link] = later_span.links
    assert (format(link.context.trace_id, '032x'), format(link.context.span_id, '016x')) == span_ids(tool_span)
    assert dict(link.attributes or {}) == {'gen_ai.tool.call.id': (tool_span.attributes or {})['gen_ai.tool.call.id']}


async def test_a_span_without_a_parent_starts_a_new_trace(instrumented: Instrumented):
    instrumentation, exporter = instrumented(False)
    references: list[SpanReference | None] = []

    @dataclass
    class Detaches(AbstractCapability[object]):
        telemetry_namespace = 'example'

        async def before_run(self, ctx: RunContext[object]) -> None:
            references.append(ctx.instrumentation.run_span)
            with ctx.instrumentation.open_span('example detached', parent=None, link_tool_call=True):
                pass
            with ctx.instrumentation.open_span('example under the reference', parent=ctx.instrumentation.run_span):
                pass

    await Agent(TestModel(), capabilities=[Detaches(), instrumentation]).run('go')

    spans = {span.name: span for span in exporter.get_finished_spans()}
    run_trace, run_span_id = span_ids(spans['invoke_agent agent'])
    assert [(reference.trace_id, reference.span_id) for reference in references if reference] == [
        (run_trace, run_span_id)
    ]
    detached = spans['example detached']
    assert detached.parent is None
    assert span_ids(detached)[0] != run_trace
    # Not in a tool call, so there is no call to link to.
    assert detached.links == ()
    under = spans['example under the reference']
    assert under.parent is not None and format(under.parent.span_id, '016x') == run_span_id


async def test_a_decision_with_no_current_span_joins_the_run_trace(instrumented: Instrumented):
    """Where no span is current, as in a durable unit on another worker, a decision goes under the run's span.

    Where a span is current, as in the tool call, the decision stays under it.
    """
    instrumentation, exporter = instrumented(False)
    contexts: list[RunContext[object]] = []

    @dataclass
    class Keeps(AbstractCapability[object]):
        telemetry_namespace = 'example'

        def get_toolset(self) -> AbstractToolset[object]:
            def keep(ctx: RunContext[object]) -> str:
                contexts.append(ctx)
                ctx.instrumentation.record_decision('example decided in the tool')
                return 'kept'

            return FunctionToolset([keep])

    await Agent(TestModel(call_tools=['keep']), capabilities=[Keeps(), instrumentation]).run('go')
    # A fresh context has no current span, as a unit running on another worker has none.
    contextvars.Context().run(contexts[0].instrumentation.record_decision, 'example decided')

    spans = {span.name: span for span in exporter.get_finished_spans()}
    decided = spans['example decided']
    assert decided.parent is not None
    assert (format(decided.parent.trace_id, '032x'), format(decided.parent.span_id, '016x')) == span_ids(
        spans['invoke_agent agent']
    )
    in_tool = spans['example decided in the tool']
    assert in_tool.parent is not None
    assert (format(in_tool.parent.trace_id, '032x'), format(in_tool.parent.span_id, '016x')) == span_ids(
        spans['execute_tool keep']
    )


async def test_parent_run_falls_back_to_the_current_span_when_the_run_span_is_unknown(instrumented: Instrumented):
    """A context built outside the run's contexts, as by hand here, has no run span stored.

    A unit test: a run always stores its span, so only a hand-built context reaches the fallback.
    """
    exporter = InMemorySpanExporter()
    provider = TracerProvider()
    provider.add_span_processor(SimpleSpanProcessor(exporter))
    tracer = provider.get_tracer('test')
    ctx = RunContext(deps=None, model=TestModel(), usage=RunUsage(), tracer=tracer)._attributed_to(  # pyright: ignore[reportPrivateUsage]
        TraceBeforeRun()
    )

    assert ctx.instrumentation.run_span is None
    assert ctx.instrumentation.tool_call_span is None
    with tracer.start_as_current_span('outer') as outer:
        with ctx.instrumentation.open_span('example work', parent='run'):
            pass

    work = next(span for span in exporter.get_finished_spans() if span.name == 'example work')
    assert work.parent is not None and work.parent.span_id == outer.get_span_context().span_id


def test_an_untraced_run_has_no_span_references():
    """A unit test: whether a run is traced is the tracer's choice, which a recording doesn't change."""
    ctx = RunContext(deps=None, model=TestModel(), usage=RunUsage(), tracer=NoOpTracer())._attributed_to(  # pyright: ignore[reportPrivateUsage]
        TraceBeforeRun()
    )

    with ctx.instrumentation.open_span('example work', parent='run', link_tool_call=True) as span:
        pass

    assert span is INVALID_SPAN
    assert ctx.instrumentation.run_span is None
    assert ctx.instrumentation.tool_call_span is None
    assert not ctx.instrumentation._is_recording_tool_call  # pyright: ignore[reportPrivateUsage]


async def test_is_recording_tool_call_only_while_the_call_span_is_bound(instrumented: Instrumented):
    instrumentation, _ = instrumented(False)
    recording: list[tuple[str, bool]] = []

    @dataclass
    class Checks(AbstractCapability[object]):
        telemetry_namespace = 'example'

        async def before_run(self, ctx: RunContext[object]) -> None:
            recording.append(('before_run', ctx.instrumentation._is_recording_tool_call))  # pyright: ignore[reportPrivateUsage]

        def get_toolset(self) -> AbstractToolset[object]:
            def noop(ctx: RunContext[object]) -> str:
                recording.append(('tool', ctx.instrumentation._is_recording_tool_call))  # pyright: ignore[reportPrivateUsage]
                return 'ok'

            return FunctionToolset([noop])

    await Agent(TestModel(call_tools=['noop']), capabilities=[Checks(), instrumentation]).run('go')

    assert recording == [('before_run', False), ('tool', True)]


@pytest.mark.parametrize(
    'bind', [bind_run_span, partial(bind_tool_call_span, tool_call_id='call')], ids=['run', 'tool_call']
)
def test_a_span_binding_can_end_in_another_context(bind: Callable[..., AbstractContextManager[None]]):
    """A durable engine can close a workflow's run in another `Context`, e.g. on eviction: the binding mustn't raise.

    A unit test: a workflow eviction can't be recorded, so the bindings are closed in another `Context` directly.
    """
    span = TracerProvider().get_tracer('test').start_span('span')
    binding = bind(span, run_id='run')
    contextvars.copy_context().run(binding.__enter__)
    contextvars.copy_context().run(binding.__exit__, None, None, None)


def test_span_reference_round_trips_a_span_context():
    """A unit test: the reference is plain data, which no run is needed to round-trip, `trace_state` included."""
    exporter = InMemorySpanExporter()
    provider = TracerProvider()
    provider.add_span_processor(SimpleSpanProcessor(exporter))
    parent = SpanContext(
        trace_id=0x1234,
        span_id=0x5678,
        is_remote=True,
        trace_flags=TraceFlags(TraceFlags.SAMPLED),
        trace_state=TraceState([('vendor', 'state')]),
    )
    with provider.get_tracer('test').start_as_current_span(
        'span', context=set_span_in_context(NonRecordingSpan(parent))
    ) as span:
        reference = SpanReference.of(span)

    assert reference is not None
    assert (reference.trace_flags, reference.trace_state) == (int(span.get_span_context().trace_flags), 'vendor=state')
    restored = reference.span_context()
    assert restored.trace_flags == span.get_span_context().trace_flags
    assert (restored.trace_id, restored.span_id, restored.is_remote) == (
        span.get_span_context().trace_id,
        span.get_span_context().span_id,
        True,
    )
    assert restored.trace_state == TraceState([('vendor', 'state')])
    assert SpanReference.of(NonRecordingSpan(parent)) is None
    assert SpanReference.of(INVALID_SPAN) is None


async def test_annotate_tool_call_does_not_add_the_capability_id_or_prefix_keys(instrumented: Instrumented):
    instrumentation, exporter = instrumented(False)
    await agent_with_tool(instrumentation).run('go')

    [tool_span] = [span for span in exporter.get_finished_spans() if span.name == 'execute_tool noop']
    assert {k: v for k, v in (tool_span.attributes or {}).items() if k.startswith('example.')} == {
        'example.marked': True,
        'example.marked_after': True,
        'example.marked_in_body': True,
    }
    assert CAPABILITY_ID not in (tool_span.attributes or {})


@pytest.mark.parametrize('include_content', [True, False])
async def test_annotate_tool_call_records_content_only_when_the_run_captures_it(
    instrumented: Instrumented, include_content: bool
):
    instrumentation, exporter = instrumented(include_content)

    @dataclass
    class AnnotateWithContent(AbstractCapability[object]):
        telemetry_namespace = 'example'

        async def before_tool_execute(
            self, ctx: RunContext[object], *, call: ToolCallPart, tool_def: ToolDefinition, args: ValidatedToolArgs
        ) -> ValidatedToolArgs:
            ctx.instrumentation.annotate_tool_call(
                {'example.names': 'a', 'example.kind': 'tool'}, content={'example.names': 'a, private'}
            )
            return args

    await agent_with_tool(AnnotateWithContent(), instrumentation).run('go')

    [tool_span] = [span for span in exporter.get_finished_spans() if span.name == 'execute_tool noop']
    assert (tool_span.attributes or {})['example.names'] == ('a, private' if include_content else 'a')
    assert (tool_span.attributes or {})['example.kind'] == 'tool'


def traced_context(tracer: Tracer, include_content: bool) -> RunContext[None]:
    return RunContext(
        deps=None, model=TestModel(), usage=RunUsage(), tracer=tracer, trace_include_content=include_content
    ).attributed_to(TraceBeforeRun())


@pytest.mark.parametrize('include_content', [True, False])
def test_an_escaping_exception_is_recorded_by_its_type(include_content: bool):
    """The message can quote content, so it is recorded only when the run captures content."""
    exporter = InMemorySpanExporter()
    provider = TracerProvider()
    provider.add_span_processor(SimpleSpanProcessor(exporter))

    with pytest.raises(ValueError):
        with traced_context(provider.get_tracer('test'), include_content).instrumentation.open_span('example work'):
            raise ValueError('private')

    [span] = exporter.get_finished_spans()
    assert span.status.status_code.name == 'ERROR'
    assert (span.attributes or {})['error.type'] == 'ValueError'
    [event] = span.events
    assert (event.attributes or {})['exception.type'] == 'ValueError'
    recorded = f'{span.status.description} {event.attributes}'
    assert ('private' in recorded) is include_content


@pytest.mark.parametrize('include_content', [True, False])
def test_content_replaces_an_attribute_of_the_same_key(include_content: bool):
    """A capability can record a redacted value as an attribute and the full value as content under the same key."""
    exporter = InMemorySpanExporter()
    provider = TracerProvider()
    provider.add_span_processor(SimpleSpanProcessor(exporter))
    ctx = traced_context(provider.get_tracer('test'), include_content)

    with ctx.instrumentation.open_span(
        'example work', attributes={'example.names': 'a'}, content={'example.names': 'a, private'}
    ):
        pass
    ctx.instrumentation.record_decision(
        'example decided', attributes={'example.names': 'a'}, content={'example.names': 'a, private'}
    )

    expected = 'a, private' if include_content else 'a'
    assert [(span.attributes or {})['example.names'] for span in exporter.get_finished_spans()] == [expected, expected]


def test_a_cancellation_is_not_an_error():
    """As in OpenTelemetry's own spans, a cancellation leaves the status unset and records no exception."""
    exporter = InMemorySpanExporter()
    provider = TracerProvider()
    provider.add_span_processor(SimpleSpanProcessor(exporter))

    with pytest.raises(asyncio.CancelledError):
        with traced_context(provider.get_tracer('test'), True).instrumentation.open_span('example work'):
            raise asyncio.CancelledError

    [span] = exporter.get_finished_spans()
    assert (span.status.status_code.name, span.events) == ('UNSET', ())


@pytest.mark.parametrize(
    'control_flow',
    [
        ApprovalRequired(),
        CallDeferred(),
        SkipToolValidation({'validated': True}),
        SkipToolExecution('skipped'),
        SkipModelRequest(ModelResponse(parts=[TextPart('skipped')])),
        RetryModelRequest(),
    ],
    ids=type,
)
def test_a_deferral_skip_or_retry_is_not_an_error(control_flow: Exception):
    """A capability span around a tool that asks for approval stays unmarked, like the `execute_tool` span around it.

    It names the exception that cut it short, so it can be told from a span that ran to the end.
    """
    exporter = InMemorySpanExporter()
    provider = TracerProvider()
    provider.add_span_processor(SimpleSpanProcessor(exporter))

    with pytest.raises(type(control_flow)):
        with traced_context(provider.get_tracer('test'), True).instrumentation.open_span('example checked call'):
            raise control_flow

    [span] = exporter.get_finished_spans()
    assert (span.status.status_code.name, span.events, dict(span.attributes or {})) == (
        'UNSET',
        (),
        {'pydantic_ai.capability.namespace': 'example', 'pydantic_ai.control_flow': type(control_flow).__name__},
    )


def test_spans_and_decisions_link_to_the_spans_that_caused_them():
    """Background work is parented to the run and links to the tool call that started it."""
    exporter = InMemorySpanExporter()
    provider = TracerProvider()
    provider.add_span_processor(SimpleSpanProcessor(exporter))
    tracer = provider.get_tracer('test')
    ctx = traced_context(tracer, False)

    with tracer.start_as_current_span('execute_tool example') as cause:
        link = Link(cause.get_span_context())
    with ctx.instrumentation.open_span('example background work', links=[link]):
        pass
    ctx.instrumentation.record_decision('example decided', links=[link])

    *_, work, decision = exporter.get_finished_spans()
    assert [span.links[0].context for span in (work, decision)] == [link.context, link.context]


class ExampleError(Exception):
    pass


def test_an_errored_span_sets_error_type_without_content():
    """`error.type` is the exception's fully-qualified type, set even when the run doesn't capture content."""
    exporter = InMemorySpanExporter()
    provider = TracerProvider()
    provider.add_span_processor(SimpleSpanProcessor(exporter))

    with pytest.raises(ExampleError):
        with traced_context(provider.get_tracer('test'), False).instrumentation.open_span('example work'):
            raise ExampleError('private')

    [span] = exporter.get_finished_spans()
    assert dict(span.attributes or {}) == {
        'pydantic_ai.capability.namespace': 'example',
        'error.type': 'tests.test_telemetry.ExampleError',
    }


@dataclass
class AnnotateOutsideToolCalls(AbstractCapability[object]):
    """Annotates a tool call in hooks that run outside any tool call."""

    telemetry_namespace = 'example'

    async def for_run(self, ctx: RunContext[object]) -> AbstractCapability[object]:
        ctx.instrumentation.annotate_tool_call({'example.prompt': 'for_run'})
        return self

    async def before_run(self, ctx: RunContext[object]) -> None:
        ctx.instrumentation.annotate_tool_call({'example.prompt': 'before_run'})

    async def wrap_run(self, ctx: RunContext[object], *, handler: WrapRunHandler) -> AgentRunResult[Any]:
        ctx.instrumentation.annotate_tool_call({'example.prompt': 'wrap_run'})
        return await handler()


async def test_annotate_tool_call_does_nothing_outside_a_tool_call(instrumented: Instrumented):
    """`for_run`, `before_run` and `wrap_run` run outside any tool call: no span, not the run's or the application's."""
    instrumentation, exporter = instrumented(True)
    app_exporter = InMemorySpanExporter()
    app_provider = TracerProvider()
    app_provider.add_span_processor(SimpleSpanProcessor(app_exporter))
    with app_provider.get_tracer('app').start_as_current_span('app request'):
        await Agent(TestModel(), capabilities=[AnnotateOutsideToolCalls(), instrumentation]).run('go')

    assert marked_spans(exporter) == marked_spans(app_exporter) == []


async def test_annotate_tool_call_does_nothing_in_a_sub_agent_run_inside_a_parent_tool(instrumented: Instrumented):
    """A sub-agent run inside a parent's tool call never gets the parent's `execute_tool` span."""
    instrumentation, exporter = instrumented(True)
    child = Agent(TestModel(), capabilities=[AnnotateOutsideToolCalls(), instrumentation])
    parent = Agent(TestModel(call_tools=['delegate']), capabilities=[instrumentation])

    @parent.tool_plain
    async def delegate() -> str:
        await child.run('go')
        return 'ok'

    await parent.run('go')

    assert marked_spans(exporter) == []


class LeavesTheCurrentSpanTracer(Tracer):
    """Yields `INVALID_SPAN` without making it current, as no-op tracers on older `opentelemetry-api` versions do."""

    def start_span(self, *args: Any, **kwargs: Any) -> Span:  # pragma: no cover
        return INVALID_SPAN

    @contextmanager
    def start_as_current_span(self, *args: Any, **kwargs: Any) -> Generator[Span]:  # pyright: ignore[reportIncompatibleMethodOverride]
        yield INVALID_SPAN


class LeavesTheCurrentSpanTracerProvider(ApiTracerProvider):
    def get_tracer(self, *args: Any, **kwargs: Any) -> Tracer:
        return LeavesTheCurrentSpanTracer()


async def test_a_sub_agent_whose_tracer_opens_no_span_does_not_write_to_its_parents_tool_span(
    instrumented: Instrumented,
):
    """The child binds the span its own tool call opened, not whichever span is current, here the parent's."""
    parent_instrumentation, exporter = instrumented(False)
    child_settings = InstrumentationSettings(tracer_provider=LeavesTheCurrentSpanTracerProvider(), include_content=True)
    child = agent_with_tool(Instrumentation(settings=child_settings))
    parent = Agent(TestModel(call_tools=['delegate']), capabilities=[parent_instrumentation])

    @parent.tool_plain
    async def delegate() -> str:
        return (await child.run('go')).output

    await parent.run('go')

    assert spans_with(exporter, 'example.marked') == []
    assert spans_with(exporter, 'example.marked_in_body') == []


async def test_annotate_tool_call_does_nothing_in_a_realtime_sessions_before_run(instrumented: Instrumented):
    """A realtime session's `before_run` runs outside any tool call; a tool call in the session still gets its span."""
    instrumentation, exporter = instrumented(False)

    connection = FakeRealtimeConnection([ToolCall(tool_call_id='call-1', tool_name='noop', args='{}'), ResponseDone()])
    realtime = Agent(
        capabilities=[AnnotateOutsideToolCalls(), MarkToolCall(), MarkInToolBody(), instrumentation]
    ).realtime(FakeRealtimeModel(connection))
    app_exporter = InMemorySpanExporter()
    app_provider = TracerProvider()
    app_provider.add_span_processor(SimpleSpanProcessor(app_exporter))
    with app_provider.get_tracer('app').start_as_current_span('app request'):
        async with realtime.session() as session:
            _ = [event async for event in session]

    assert marked_spans(exporter) == marked_spans(app_exporter) == []
    assert spans_with(exporter, 'example.marked') == ['execute_tool noop']


@dataclass
class AnnotateAroundTheCall(AbstractCapability[object]):
    """Annotates where `Instrumentation` doesn't have the call's span open, and from a task that outlives the call."""

    telemetry_namespace = 'example'

    late_tasks: list[asyncio.Task[None]]
    tool_returned: asyncio.Event

    def get_ordering(self) -> CapabilityOrdering:
        # `Instrumentation` is outermost too; listed first, this one's `wrap_tool_execute` wraps it.
        return CapabilityOrdering(position='outermost')

    def get_toolset(self) -> AbstractToolset[object]:
        async def after_the_call(ctx: RunContext[object]) -> None:
            await self.tool_returned.wait()
            ctx.instrumentation.annotate_tool_call({'example.prompt': 'task that outlives the call'})

        async def noop(ctx: RunContext[object]) -> str:
            self.late_tasks.append(asyncio.create_task(after_the_call(ctx)))
            return 'ok'

        return FunctionToolset([noop])

    async def before_tool_validate(
        self, ctx: RunContext[object], *, call: ToolCallPart, tool_def: ToolDefinition, args: RawToolArgs
    ) -> RawToolArgs:
        ctx.instrumentation.annotate_tool_call({'example.prompt': 'before_tool_validate'})
        return args

    async def wrap_tool_execute(
        self,
        ctx: RunContext[object],
        *,
        call: ToolCallPart,
        tool_def: ToolDefinition,
        args: ValidatedToolArgs,
        handler: WrapToolExecuteHandler,
    ) -> Any:
        ctx.instrumentation.annotate_tool_call({'example.prompt': 'wrap_tool_execute outside Instrumentation'})
        return await handler(args)


async def test_annotate_tool_call_does_nothing_where_the_calls_span_is_not_open(instrumented: Instrumented):
    """`before_tool_validate` and an outer `wrap_tool_execute` run before the span opens; a late task after it ends."""
    instrumentation, exporter = instrumented(False)
    tool_returned = asyncio.Event()
    late_tasks: list[asyncio.Task[None]] = []
    agent = Agent(
        TestModel(call_tools=['noop']), capabilities=[AnnotateAroundTheCall(late_tasks, tool_returned), instrumentation]
    )

    await agent.run('go')
    tool_returned.set()
    await asyncio.gather(*late_tasks)

    assert marked_spans(exporter) == []


def _provider() -> tuple[TracerProvider, InMemorySpanExporter]:
    exporter = InMemorySpanExporter()
    provider = TracerProvider()
    provider.add_span_processor(SimpleSpanProcessor(exporter))
    return provider, exporter


def _context_of(capability: AbstractCapability[object], provider: TracerProvider, *, include_content: bool = True):
    return RunContext(
        deps=None,
        model=TestModel(),
        usage=RunUsage(),
        tracer=provider.get_tracer('test'),
        trace_include_content=include_content,
    ).attributed_to(capability)


@dataclass
class AcmeNoDeletes(AbstractCapability[object]):
    telemetry_namespace = 'acme.no_deletes'


@dataclass
class NoNamespace(AbstractCapability[object]):
    pass


@dataclass
class InPackage(AbstractCapability[object]):
    telemetry_namespace = 'guardrail'


InPackage.__module__ = 'pydantic_ai_harness.guardrails'


def _record(ctx: RunContext[object], method: str, attributes: dict[str, AttributeValue], content: dict[str, str]):
    if method == 'open_span':
        with ctx.instrumentation.open_span('example work', attributes=attributes, content=content):
            pass
    elif method == 'record_decision':
        ctx.instrumentation.record_decision('example decided', attributes=attributes, content=content)
    else:
        ctx.instrumentation.annotate_tool_call(attributes, content=content)


def test_the_telemetry_namespace_is_stamped_next_to_the_id():
    provider, exporter = _provider()
    ctx = _context_of(AcmeNoDeletes(id='deletes'), provider)

    with ctx.instrumentation.open_span('example work', attributes={'acme.no_deletes.kind': 'x'}):
        pass
    ctx.instrumentation.record_decision('example decided', content={'acme.no_deletes.arguments': '{}'})

    assert [dict(span.attributes or {}) for span in exporter.get_finished_spans()] == snapshot(
        [
            {
                'acme.no_deletes.kind': 'x',
                'pydantic_ai.capability.id': 'deletes',
                'pydantic_ai.capability.namespace': 'acme.no_deletes',
            },
            {
                'pydantic_ai.capability.id': 'deletes',
                'pydantic_ai.capability.namespace': 'acme.no_deletes',
                'acme.no_deletes.arguments': '{}',
            },
        ]
    )


def test_no_namespace_is_stamped_without_one_declared():
    provider, exporter = _provider()
    ctx = _context_of(NoNamespace(id='plain'), provider)

    with ctx.instrumentation.open_span('example work', attributes={'gen_ai.tool.name': 'x'}):
        pass

    [span] = exporter.get_finished_spans()
    assert dict(span.attributes or {}) == {'gen_ai.tool.name': 'x', CAPABILITY_ID: 'plain'}


@pytest.mark.parametrize('method', ['open_span', 'record_decision', 'annotate_tool_call'])
def test_own_and_standard_prefixes_are_accepted(method: str):
    provider, _ = _provider()
    ctx = _context_of(AcmeNoDeletes(id='deletes'), provider)

    _record(
        ctx,
        method,
        {'acme.no_deletes.kind': 'x', 'gen_ai.tool.name': 't', 'error.type': 'E', 'http.request.method': 'GET'},
        {'acme.no_deletes.arguments': '{}', 'url.full': 'https://example.com', 'process.exit.code': '1'},
    )


@pytest.mark.parametrize('method', ['open_span', 'record_decision', 'annotate_tool_call'])
@pytest.mark.parametrize('where', ['attributes', 'content'])
def test_a_key_outside_the_namespace_raises(method: str, where: str):
    provider, exporter = _provider()
    ctx = _context_of(AcmeNoDeletes(id='deletes'), provider)
    bad = {'example.kind': 'x', 'acme.no_deletes_extra': 'y'}

    with pytest.raises(UserError) as error:
        _record(
            ctx,
            method,
            dict[str, AttributeValue](bad) if where == 'attributes' else {},
            bad if where == 'content' else {},
        )

    assert str(error.value) == snapshot(
        '`AcmeNoDeletes` can only record attributes named `acme.no_deletes.*`, `gen_ai.*`, `error.*`, `exception.*`, '
        '`http.*`, `url.*`, `server.*`, `file.*`, `process.*`, not `acme.no_deletes_extra`, `example.kind`.'
    )
    assert exporter.get_finished_spans() == ()


def test_without_a_namespace_only_standard_keys_are_allowed():
    provider, _ = _provider()
    ctx = _context_of(NoNamespace(id='plain'), provider)

    ctx.instrumentation.record_decision('example decided', attributes={'gen_ai.tool.name': 't'})
    with pytest.raises(UserError, match=r'Set `telemetry_namespace` on `NoNamespace`') as error:
        ctx.instrumentation.record_decision('example decided', attributes={'example.kind': 'x'})
    assert '`example.kind`' in str(error.value)


def test_in_package_capabilities_prefix_their_namespace_with_pydantic_ai():
    provider, exporter = _provider()
    ctx = _context_of(InPackage(id='guard'), provider)

    ctx.instrumentation.record_decision('example decided', attributes={'pydantic_ai.guardrail.action': 'blocked'})
    with pytest.raises(UserError, match=r'`pydantic_ai.guardrail.\*`') as error:
        ctx.instrumentation.record_decision('example decided', attributes={'guardrail.action': 'blocked'})
    assert '`guardrail.action`' in str(error.value)
    [span] = exporter.get_finished_spans()
    assert (span.attributes or {})[CAPABILITY_NAMESPACE] == 'guardrail'


@dataclass
class AppGuard(InPackage):
    """An application's subclass of a first-party capability: it inherits the namespace and the hooks recording under it."""


def test_an_application_subclass_of_a_first_party_capability_keeps_its_prefix():
    provider, exporter = _provider()
    ctx = _context_of(AppGuard(id='guard'), provider)

    ctx.instrumentation.record_decision('example decided', attributes={'pydantic_ai.guardrail.action': 'blocked'})
    [span] = exporter.get_finished_spans()
    assert (span.attributes or {})['pydantic_ai.guardrail.action'] == 'blocked'


@pytest.mark.parametrize(
    'namespace', ['', 'acme..x', '.acme', 'pydantic_ai.foo', 'gen_ai', 'http.acme', 'browser', 'db.acme', 'rpc', 'user']
)
def test_an_invalid_telemetry_namespace_is_rejected_at_class_definition(namespace: str):
    with pytest.raises(UserError, match='invalid `telemetry_namespace`'):

        class Bad(AbstractCapability[object]):  # pyright: ignore[reportUnusedClass]
            telemetry_namespace = namespace


def test_every_standard_attribute_prefix_is_a_reserved_namespace_root():
    """A namespace can never claim keys a capability is also allowed to record as standard ones."""
    from pydantic_ai._telemetry import _STANDARD_PREFIXES, RESERVED_NAMESPACE_ROOTS  # pyright: ignore[reportPrivateUsage]

    assert {prefix.removesuffix('.') for prefix in _STANDARD_PREFIXES} <= RESERVED_NAMESPACE_ROOTS


def test_third_party_capabilities_do_not_get_the_pydantic_ai_prefix():
    provider, _ = _provider()
    ctx = _context_of(AcmeNoDeletes(id='deletes'), provider)

    with pytest.raises(UserError):
        ctx.instrumentation.record_decision('example decided', attributes={'pydantic_ai.acme.no_deletes.kind': 'x'})


def test_a_for_run_capability_without_an_id_is_checked_and_stamped_with_its_namespace():
    """In `for_run` the capability's class is known before its run id, so its namespace applies and no id is stamped."""
    provider, exporter = _provider()
    ctx = _context_of(AcmeNoDeletes(), provider)

    with pytest.raises(UserError, match=r'`AcmeNoDeletes` can only record'):
        ctx.instrumentation.record_decision('example decided', attributes={'anything.goes': 'x'})
    ctx.instrumentation.record_decision('example decided', attributes={'acme.no_deletes.kind': 'x'})

    [span] = exporter.get_finished_spans()
    assert dict(span.attributes or {}) == {
        'acme.no_deletes.kind': 'x',
        'pydantic_ai.capability.namespace': 'acme.no_deletes',
    }


@dataclass
class GuardsDeletes(AbstractCapability[object]):
    """Records from a hook and from a tool body it contributes, under its own namespace."""

    telemetry_namespace = 'acme.no_deletes'

    def get_toolset(self) -> FunctionToolset[object]:
        toolset = FunctionToolset[object]()

        @toolset.tool
        def delete_file(ctx: RunContext[object]) -> str:
            ctx.instrumentation.record_decision('no_deletes tool body', attributes={'acme.no_deletes.where': 'tool'})
            return 'deleted'

        return toolset

    async def wrap_tool_execute(
        self,
        ctx: RunContext[object],
        *,
        call: ToolCallPart,
        tool_def: ToolDefinition,
        args: ValidatedToolArgs,
        handler: WrapToolExecuteHandler,
    ) -> Any:
        ctx.instrumentation.record_decision('no_deletes hook', attributes={'acme.no_deletes.where': 'hook'})
        return await handler(args)


@pytest.mark.parametrize('wrapper', ['prefix', 'dynamic'])
async def test_a_wrapped_capability_records_under_its_own_namespace(instrumented: Instrumented, wrapper: str):
    """A wrapper hands the wrapped capability its own context, so the namespace is looked up through the wrapper."""
    wrapped = (
        PrefixTools(wrapped=GuardsDeletes(), prefix='x')
        if wrapper == 'prefix'
        else DynamicCapability[object](lambda _: GuardsDeletes())
    )
    instrumentation, exporter = instrumented(True)
    await Agent(TestModel(), capabilities=[wrapped, instrumentation]).run('go')

    decisions = {
        span.name: dict(span.attributes or {})
        for span in exporter.get_finished_spans()
        if span.name.startswith('no_deletes')
    }
    assert sorted(decisions) == ['no_deletes hook', 'no_deletes tool body']
    for name, attributes in decisions.items():
        assert attributes['acme.no_deletes.where'] == ('hook' if name == 'no_deletes hook' else 'tool')
        assert attributes['pydantic_ai.capability.namespace'] == 'acme.no_deletes'


def test_a_durable_unit_without_a_capability_skips_the_check_and_the_stamp():
    provider, exporter = _provider()
    ctx = DurableRunContext[None](deps=None, tracer=provider.get_tracer('test'), trace_include_content=False)

    ctx.instrumentation.record_decision('example decided', attributes={'anything.goes': 'x'})

    [span] = exporter.get_finished_spans()
    assert dict(span.attributes or {}) == {'anything.goes': 'x'}


def test_a_durable_operation_checks_the_keys_against_its_capability():
    provider, _ = _provider()
    ctx = DurableRunContext[None](
        deps=None, tracer=provider.get_tracer('test'), trace_include_content=False, _capability=AcmeNoDeletes(id='ops')
    )

    with pytest.raises(UserError, match=r'`AcmeNoDeletes` can only record'):
        ctx.instrumentation.record_decision('example decided', attributes={'anything.goes': 'x'})


@pytest.mark.parametrize('carried', [True, False], ids=['unit', 'older-unit'])
async def test_attributed_capability_id_raises_in_a_durable_unit_of_a_capabilitys_tool(carried: bool) -> None:
    """A unit's context doesn't carry the run's capabilities, so it refuses to name one rather than read `None`.

    In process the same tool reads its capability's id; in a unit, `None` would wrongly say it runs outside every
    capability, whether or not the unit carries its tool's owner.
    """
    seen: list[str | None] = []

    def probe(ctx: RunContext[object]) -> str:
        serialized = DurableRunContext.serialize_run_context(ctx)
        if not carried:
            del serialized['_tool_capability_id']
        unit = DurableRunContext[object].deserialize_run_context(serialized, deps=None)
        seen.append(ctx.attributed_capability_id)
        with pytest.raises(
            UserError,
            match=r"^`attributed_capability_id` is not supported on 'DurableRunContext' inside a durable unit\. "
            r'Read it outside the unit, such as in a capability hook\.$',
        ):
            unit.attributed_capability_id
        return 'ok'

    @dataclass
    class Plugin(AbstractCapability[object]):
        def get_toolset(self) -> AbstractToolset[object]:
            return FunctionToolset([probe])

    await Agent(TestModel(call_tools=['probe']), capabilities=[Plugin(id='plugin')]).run('hi')

    assert seen == ['plugin']
