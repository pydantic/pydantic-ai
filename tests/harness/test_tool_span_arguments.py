"""An instrumented tool call keeps its arguments on the pending span beside capabilities that only pass them on."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from pathlib import Path

import pytest
from opentelemetry.context import Context
from opentelemetry.sdk.trace import ReadableSpan, Span, SpanProcessor, TracerProvider

from pydantic_ai import Agent, DeferredToolRequests, RunContext
from pydantic_ai.capabilities import AbstractCapability, LocalWorkspace
from pydantic_ai.capabilities.instrumentation import Instrumentation
from pydantic_ai.messages import ModelMessage, ModelResponse, TextPart, ToolCallPart, ToolReturnPart
from pydantic_ai.models.function import AgentInfo, FunctionModel
from pydantic_ai.models.instrumented import InstrumentationSettings
from pydantic_ai.models.test import TestModel
from pydantic_ai.tools import Tool, ToolAnnotations
from pydantic_ai.usage import UsageLimits
from pydantic_ai_harness import (
    BackgroundTools,
    CapabilityCreation,
    Freehand,
    PlanMode,
    RequireVerification,
    StepPersistence,
    SubAgent,
    SubAgents,
    ToolCallJudge,
    WorkLog,
)
from pydantic_ai_harness.permissions import Permissions
from pydantic_ai_harness.tool_budgets import ToolBudgets
from pydantic_ai_harness.work_log import InMemoryWorkLogStore

Build = Callable[[Path], Sequence[AbstractCapability[None]]]


class _RecordStarts(SpanProcessor):
    def __init__(self) -> None:
        self.arguments: list[object] = []
        self.ended: list[object] = []

    def on_end(self, span: ReadableSpan) -> None:
        attributes = span.attributes or {}
        if attributes.get('gen_ai.tool.name') == 'probe':
            self.ended.append(attributes.get('gen_ai.tool.call.arguments'))

    def on_start(self, span: Span, parent_context: Context | None = None) -> None:
        attributes = span.attributes or {}
        if attributes.get('gen_ai.tool.name') == 'probe':
            self.arguments.append(attributes.get('gen_ai.tool.call.arguments'))


def _instrumentation(starts: _RecordStarts) -> Instrumentation:
    provider = TracerProvider()
    provider.add_span_processor(starts)
    return Instrumentation(InstrumentationSettings(tracer_provider=provider, include_content=True))


def _call_probe(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
    if any(isinstance(part, ToolReturnPart) for message in messages for part in message.parts):
        return ModelResponse(parts=[TextPart('done')])
    return ModelResponse(parts=[ToolCallPart('probe', '{"value":1}')])


def probe(value: int) -> str:
    return 'ok'


BUILDS: dict[str, Build] = {
    'BackgroundTools': lambda _: [BackgroundTools[None]()],
    'CapabilityCreation': lambda root: [LocalWorkspace(root), CapabilityCreation[None](directory=root / 'authored')],
    'Freehand': lambda root: [LocalWorkspace(root), Freehand[None]()],
    'Permissions': lambda _: [Permissions[None]()],
    'PlanMode': lambda _: [PlanMode[None]()],
    'RequireVerification': lambda _: [RequireVerification(verification_commands=[r'true\b'])],
    'StepPersistence': lambda _: [StepPersistence[None]()],
    'ToolBudgets': lambda _: [ToolBudgets[None]()],
    'ToolCallJudge': lambda _: [ToolCallJudge(TestModel(), question='Is this call safe?')],
    'WorkLog': lambda _: [WorkLog[None](InMemoryWorkLogStore())],
}


async def pending_probe_arguments(capabilities: Sequence[AbstractCapability[None]]) -> list[object]:
    """The arguments on the pending `probe` span of a run beside `capabilities`."""
    starts = _RecordStarts()
    agent = Agent(
        FunctionModel(_call_probe),
        deps_type=type(None),
        output_type=[str, DeferredToolRequests],
        tools=[probe],
        capabilities=[_instrumentation(starts), *capabilities],
    )

    await agent.run('go')

    return starts.arguments


@pytest.mark.parametrize('name', BUILDS)
async def test_pending_tool_span_has_the_arguments(name: str, tmp_path: Path) -> None:
    assert await pending_probe_arguments(BUILDS[name](tmp_path)) == ['{"value":1}']


async def test_pending_tool_span_of_a_limited_delegate_has_the_arguments() -> None:
    """The parent's usage limits reach a delegate through a capability of its own."""
    starts = _RecordStarts()
    instrumentation = _instrumentation(starts)
    delegate = Agent(
        FunctionModel(_call_probe),
        name='helper',
        description='Probes.',
        tools=[probe],
        capabilities=[instrumentation],
    )

    def parent(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        if len(messages) == 1:
            return ModelResponse(parts=[ToolCallPart('delegate_task', {'agent_name': 'helper', 'task': 'go'})])
        return ModelResponse(parts=[TextPart('done')])

    agent = Agent(
        FunctionModel(parent),
        capabilities=[
            instrumentation,
            # A delegate with its own limits counts separately, so the parent's need that capability.
            SubAgents(agents=[SubAgent(delegate, usage_limits=UsageLimits(tool_calls_limit=5))]),
        ],
    )

    await agent.run('go', usage_limits=UsageLimits(tool_calls_limit=5))

    assert starts.arguments == ['{"value":1}']


async def test_permissions_with_a_review_keeps_the_arguments_off_the_pending_span() -> None:
    """`review` gets the arguments the tool will run with, and can edit them."""
    ran: list[int] = []
    starts = _RecordStarts()

    async def review(ctx: RunContext[None], call: ToolCallPart) -> bool:
        assert isinstance(call.args, dict)
        call.args['value'] = 2
        return True

    def edited(value: int) -> str:
        ran.append(value)
        return 'ok'

    agent = Agent(
        FunctionModel(_call_probe),
        deps_type=type(None),
        tools=[Tool(edited, name='probe', annotations=ToolAnnotations(read_only=False))],
        capabilities=[_instrumentation(starts), Permissions[None](mode='auto', review=review)],
    )

    await agent.run('go')

    assert ran == [2]
    assert starts.arguments == [None]
    assert starts.ended == ['{"value":"[REDACTED]"}']
