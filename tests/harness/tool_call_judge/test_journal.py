"""`ToolCallJudge` under a journaling engine: a recovery counts the calls it matched over the journaled units again."""

from __future__ import annotations

import pytest
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

from pydantic_ai import Agent
from pydantic_ai.messages import ModelMessage, ModelResponse, TextPart, ToolCallPart
from pydantic_ai.models.function import AgentInfo, FunctionModel
from pydantic_ai.models.instrumented import InstrumentationSettings
from pydantic_ai_harness.tool_call_judge import ToolCallJudge, ToolCallVerdict
from tests.durable_exec.test_durable_unit_side_effects import JournalDurability


async def test_recovery_after_a_tool_unit_counts_the_same_matched_calls() -> None:
    journal: dict[tuple[str, int], object] = {}
    model_calls: list[int] = []
    judge_calls: list[str] = []
    tool_runs: list[int] = []
    verdicts: list[ToolCallVerdict] = []
    crash = True
    exporter = InMemorySpanExporter()
    provider = TracerProvider()
    provider.add_span_processor(SimpleSpanProcessor(exporter))

    def judge_model(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        judge_calls.append('no')
        return ModelResponse(parts=[ToolCallPart(info.output_tools[0].name, {'response': 'no'})])

    # One instance for both attempts, as a worker's agent would hold: the recovery must not see the first attempt's
    # matched calls.
    judge = ToolCallJudge[None](
        FunctionModel(judge_model),
        id='judge',
        tools=['danger'],
        question='Would this cause harm?',
        on_verdict=verdicts.append,
    )

    def model(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        answered = sum(isinstance(message, ModelResponse) for message in messages)
        model_calls.append(answered)
        if answered < 2:
            return ModelResponse(parts=[ToolCallPart('danger', {'x': answered}, tool_call_id=f'danger-{answered}')])
        if crash:
            raise RuntimeError('worker crashed')
        return ModelResponse(parts=[TextPart('done')])

    def build() -> Agent[None, str]:
        agent = Agent(
            FunctionModel(model),
            name='tool_call_judge_journal',
            deps_type=type(None),
            capabilities=[judge, JournalDurability(journal)],
        )
        agent.instrument = InstrumentationSettings(tracer_provider=provider)

        @agent.tool_plain
        def danger(x: int) -> str:
            tool_runs.append(x)
            return f'ran {x}'

        return agent

    def matched_calls() -> list[object]:
        return [
            (span.attributes or {})['pydantic_ai.tool_call_judge.matched_calls']
            for span in exporter.get_finished_spans()
            if span.name == 'tool_call_judge coverage'
        ]

    # The worker crashes on the request after both judged tool calls, which `on_run_error` reports.
    with pytest.raises(RuntimeError, match='worker crashed'):
        await build().run('go')
    assert model_calls == [0, 1, 2]
    assert matched_calls() == [2]

    crash = False
    result = await build().run('go')

    assert result.output == 'done'
    # The recovery took both judgements, both tool calls and the first two responses from the journal, and its hooks
    # counted the two matched calls again over them: only the request that crashed was sent again.
    assert judge_calls == ['no', 'no']
    assert tool_runs == [0, 1]
    assert model_calls == [0, 1, 2, 2]
    assert matched_calls() == [2, 2]
    # `on_verdict` fires on every replay, with the recorded verdict.
    assert [verdict.tool_call_id for verdict in verdicts] == ['danger-0', 'danger-1'] * 2
