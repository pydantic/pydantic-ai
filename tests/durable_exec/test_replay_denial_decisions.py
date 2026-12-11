"""A denied deferred call's approval decision record under a durable engine's replay.

A durable engine resumes a run by replaying it, so the denial is applied again on the
replay — but it was already recorded when the run first ran, and must not be recorded
twice. These tests drive the denial through a [`replay_scope()`][pydantic_ai.durable_exec.replay_scope]
whose `is_replaying` the test controls, the way `test_replay_telemetry.py` does.
"""

from __future__ import annotations

from collections.abc import Callable

import pytest
from opentelemetry.util.types import AttributeValue

from pydantic_ai import Agent
from pydantic_ai.capabilities import Instrumentation
from pydantic_ai.durable_exec import replay_scope
from pydantic_ai.messages import ModelMessage, ModelResponse, TextPart, ToolCallPart
from pydantic_ai.models.function import AgentInfo, FunctionModel
from pydantic_ai.models.instrumented import InstrumentationSettings
from pydantic_ai.tools import DeferredToolRequests, DeferredToolResults, ToolDenied
from tests.conftest import try_import

with try_import() as otel_sdk_installed:
    # `opentelemetry-sdk` arrives with the `logfire` extra, so it is not importable in the
    # `pydantic-ai-slim` / `pydantic-evals` install groups.
    from opentelemetry.sdk.trace import TracerProvider
    from opentelemetry.sdk.trace.export import SimpleSpanProcessor
    from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter


def _denial_agent(
    exporter: InMemorySpanExporter, *, on_resume: Callable[[], None] | None = None
) -> Agent[None, str | DeferredToolRequests]:
    """An instrumented agent whose only tool requires approval, denied on resume.

    `on_resume`, if given, runs when the model is next called on the resumed run —
    which is after the run's deferred results, the denial included, are processed.
    """

    def llm(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        if len(messages) == 1:
            return ModelResponse(parts=[ToolCallPart('my_tool', {'x': 1}, tool_call_id='call-1')])
        if on_resume is not None:
            on_resume()
        return ModelResponse(parts=[TextPart('Done!')])

    tracer_provider = TracerProvider()
    tracer_provider.add_span_processor(SimpleSpanProcessor(exporter))
    agent = Agent(
        FunctionModel(llm),
        output_type=[str, DeferredToolRequests],
        capabilities=[Instrumentation(settings=InstrumentationSettings(tracer_provider=tracer_provider))],
    )

    @agent.tool_plain(requires_approval=True)
    def my_tool(x: int) -> int:  # pragma: no cover
        raise AssertionError('a denied call never runs')

    return agent


def _decision_events(exporter: InMemorySpanExporter) -> list[dict[str, AttributeValue]]:
    """The attributes of every approval decision event on the exported spans."""
    return [
        dict(event.attributes or {})
        for span in exporter.get_finished_spans()
        for event in span.events
        if event.name == 'pydantic_ai.approval.decision'
    ]


def _run_span_count(exporter: InMemorySpanExporter) -> int:
    """How many of the exported spans are the run's `invoke_agent` span."""
    return sum(
        1
        for span in exporter.get_finished_spans()
        if (span.attributes or {}).get('gen_ai.operation.name') == 'invoke_agent'
    )


async def _denied_resume(exporter: InMemorySpanExporter, agent: Agent[None, str | DeferredToolRequests]) -> str:
    """Run `agent` to its deferred request, clear the exporter, and resume it with the call denied."""
    result = await agent.run('Hello')
    assert isinstance(result.output, DeferredToolRequests)
    exporter.clear()

    result = await agent.run(
        message_history=result.all_messages(),
        deferred_tool_results=DeferredToolResults(approvals={'call-1': ToolDenied()}),
    )
    assert isinstance(result.output, str)
    return result.output


@pytest.mark.skipif(not otel_sdk_installed(), reason='opentelemetry-sdk not installed')
async def test_denial_not_recorded_while_replaying() -> None:
    """While the engine reports it is replaying as the denial is processed, nothing is recorded.

    The replaying report ends before the run does — the catch-up shape, where the run
    catches up with work it has not done yet — so the run's span still ends and is
    exported afterwards, carrying no decision event.

    Not a VCR test: what it varies is the replay state the engine reports, which no recording holds.
    """
    exporter = InMemorySpanExporter()
    replaying = {'now': True}
    agent = _denial_agent(exporter, on_resume=lambda: replaying.update(now=False))

    with replay_scope(is_replaying=lambda: replaying['now']):
        output = await _denied_resume(exporter, agent)

    assert output == 'Done!'
    assert _run_span_count(exporter) == 1
    assert _decision_events(exporter) == []


@pytest.mark.skipif(not otel_sdk_installed(), reason='opentelemetry-sdk not installed')
async def test_denial_recorded_when_not_replaying() -> None:
    """The live twin: inside a scope that reports it is not replaying, the denial is recorded once.

    Not a VCR test: what it varies is the replay state the engine reports, which no recording holds.
    """
    exporter = InMemorySpanExporter()
    agent = _denial_agent(exporter)

    with replay_scope(is_replaying=lambda: False):
        output = await _denied_resume(exporter, agent)

    assert output == 'Done!'
    assert _decision_events(exporter) == [
        {'gen_ai.tool.call.id': 'call-1', 'gen_ai.tool.name': 'my_tool', 'pydantic_ai.approval.approved': False}
    ]


@pytest.mark.skipif(not otel_sdk_installed(), reason='opentelemetry-sdk not installed')
async def test_denial_recorded_when_engine_cannot_report_replaying() -> None:
    """A scope whose engine reports per-unit results cannot say it is replaying: the denial is recorded.

    Not a VCR test: what it varies is the replay state the engine reports, which no recording holds.
    """
    exporter = InMemorySpanExporter()
    agent = _denial_agent(exporter)

    with replay_scope():
        output = await _denied_resume(exporter, agent)

    assert output == 'Done!'
    assert _decision_events(exporter) == [
        {'gen_ai.tool.call.id': 'call-1', 'gen_ai.tool.name': 'my_tool', 'pydantic_ai.approval.approved': False}
    ]
