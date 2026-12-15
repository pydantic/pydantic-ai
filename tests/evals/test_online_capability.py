"""Tests for OnlineEvaluation capability — agent integration for online evaluators."""

from __future__ import annotations as _annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Literal

import pytest

from .._inline_snapshot import snapshot
from ..conftest import try_import

with try_import() as imports_successful:
    from opentelemetry.trace import NoOpTracerProvider, StatusCode

    from pydantic_ai import Agent, RunContext
    from pydantic_ai.capabilities.abstract import AbstractCapability, WrapRunHandler
    from pydantic_ai.capabilities.instrumentation import Instrumentation
    from pydantic_ai.messages import ModelMessage, ModelResponse
    from pydantic_ai.models.function import AgentInfo, FunctionModel
    from pydantic_ai.models.instrumented import InstrumentationSettings
    from pydantic_ai.models.test import TestModel
    from pydantic_ai.run import AgentRunResult
    from pydantic_evals.evaluators import (
        EvaluationReason,
        EvaluationResult,
        Evaluator,
        EvaluatorContext,
        EvaluatorFailure,
    )
    from pydantic_evals.evaluators.evaluator import EvaluatorOutput
    from pydantic_evals.online import (
        OnlineEvalConfig,
        OnlineEvaluator,
        SamplingContext,
        SinkPayload,
        SpanReference,
        configure,
        disable_evaluation,
        wait_for_evaluations,
    )
    from pydantic_evals.online_capability import OnlineEvaluation
    from pydantic_evals.otel.span_tree import SpanTree

with try_import() as logfire_import_successful:
    from logfire.testing import CaptureLogfire

pytestmark = pytest.mark.skipif(not imports_successful(), reason='pydantic-evals not installed')

needs_logfire = pytest.mark.skipif(not logfire_import_successful(), reason='logfire not installed')


if TYPE_CHECKING or imports_successful():

    @dataclass
    class AlwaysTrue(Evaluator):
        def evaluate(self, ctx: EvaluatorContext) -> EvaluatorOutput:
            return True

    @dataclass
    class OutputEquals(Evaluator):
        value: Any

        def evaluate(self, ctx: EvaluatorContext) -> EvaluatorOutput:
            return ctx.output == self.value

    @dataclass
    class FailingEvaluator(Evaluator):
        def evaluate(self, ctx: EvaluatorContext) -> EvaluatorOutput:
            raise ValueError('Simulated evaluator failure')

    class Collector:
        def __init__(self) -> None:
            self.calls: list[
                tuple[list[EvaluationResult[Any]], list[EvaluatorFailure], EvaluatorContext[Any, Any, Any]]
            ] = []

        async def __call__(
            self,
            results: Sequence[EvaluationResult[Any]],
            failures: Sequence[EvaluatorFailure],
            context: EvaluatorContext[Any, Any, Any],
        ) -> None:
            self.calls.append((list(results), list(failures), context))

    class SpanCollector:
        def __init__(self) -> None:
            self.span_refs: list[SpanReference | None] = []

        async def submit(self, payload: SinkPayload) -> None:
            self.span_refs.append(payload.span_reference)


async def test_basic_dispatch():
    """OnlineEvaluation dispatches evaluators after agent.run()."""
    collector = Collector()
    config = OnlineEvalConfig(default_sink=collector)

    agent = Agent(
        TestModel(),
        capabilities=[OnlineEvaluation(evaluators=[AlwaysTrue()], config=config)],
    )

    result = await agent.run('hello')
    await wait_for_evaluations()

    assert result.output == 'success (no tool calls)'
    assert len(collector.calls) == 1
    results, failures, ctx = collector.calls[0]
    assert len(results) == 1
    assert results[0].value is True
    assert len(failures) == 0
    assert ctx.output == 'success (no tool calls)'


async def test_evaluator_context_fields():
    """EvaluatorContext is populated with correct agent run data."""
    collector = Collector()
    config = OnlineEvalConfig(default_sink=collector, metadata={'env': 'test'})

    agent = Agent(
        TestModel(),
        name='my-agent',
        capabilities=[
            OnlineEvaluation(evaluators=[AlwaysTrue()], config=config),
        ],
    )

    result = await agent.run('what is 2+2?')
    await wait_for_evaluations()

    assert len(collector.calls) == 1
    _, _, ctx = collector.calls[0]
    # Context name defaults to the agent run id (a ULID-ish string).
    assert isinstance(ctx.name, str) and ctx.name
    assert ctx.inputs == 'what is 2+2?'
    assert ctx.output == result.output
    assert ctx.expected_output is None
    assert ctx.duration > 0
    assert ctx.metadata is not None
    assert ctx.metadata['env'] == 'test'


@needs_logfire
async def test_usage_metrics(capfire: CaptureLogfire):
    """Span tree metrics are extracted into EvaluatorContext when instrumented."""
    collector = Collector()
    config = OnlineEvalConfig(default_sink=collector)

    agent = Agent(
        TestModel(),
        capabilities=[
            OnlineEvaluation(evaluators=[AlwaysTrue()], config=config),
            Instrumentation(settings=InstrumentationSettings()),
        ],
    )

    await agent.run('hello')
    await wait_for_evaluations()

    assert len(collector.calls) == 1
    _, _, ctx = collector.calls[0]
    assert ctx.metrics.get('requests', 0) > 0


async def test_sampling_zero_rate():
    """Evaluators with sample_rate=0.0 are never dispatched."""
    collector = Collector()
    config = OnlineEvalConfig(default_sink=collector)

    agent = Agent(
        TestModel(),
        capabilities=[
            OnlineEvaluation(
                evaluators=[OnlineEvaluator(evaluator=AlwaysTrue(), sample_rate=0.0)],
                config=config,
            ),
        ],
    )

    await agent.run('hello')
    await wait_for_evaluations()

    assert len(collector.calls) == 0


async def test_sampling_context_inputs_match_evaluator_inputs():
    """Sampling and evaluation see the same agent inputs value."""
    collector = Collector()
    sampled_inputs: list[Any] = []
    config = OnlineEvalConfig(default_sink=collector)

    def capture_rate(ctx: SamplingContext) -> bool:
        sampled_inputs.append(ctx.inputs)
        return True

    @dataclass
    class InputsMatchSampled(Evaluator):
        def evaluate(self, ctx: EvaluatorContext) -> EvaluatorOutput:
            return ctx.inputs == sampled_inputs[0]

    agent = Agent(
        TestModel(),
        capabilities=[
            OnlineEvaluation(
                evaluators=[OnlineEvaluator(evaluator=InputsMatchSampled(), sample_rate=capture_rate)],
                config=config,
            ),
        ],
    )

    await agent.run('hello')
    await wait_for_evaluations()

    assert sampled_inputs == ['hello']
    assert len(collector.calls) == 1
    results, failures, ctx = collector.calls[0]
    assert len(results) == 1
    assert results[0].value is True
    assert len(failures) == 0
    assert ctx.inputs == 'hello'


async def test_disable_evaluation():
    """disable_evaluation() context manager prevents dispatch."""
    collector = Collector()
    config = OnlineEvalConfig(default_sink=collector)

    agent = Agent(
        TestModel(),
        capabilities=[OnlineEvaluation(evaluators=[AlwaysTrue()], config=config)],
    )

    with disable_evaluation():
        await agent.run('hello')
    await wait_for_evaluations()

    assert len(collector.calls) == 0


async def test_config_disabled():
    """Config with enabled=False prevents dispatch."""
    collector = Collector()
    config = OnlineEvalConfig(default_sink=collector, enabled=False)

    agent = Agent(
        TestModel(),
        capabilities=[OnlineEvaluation(evaluators=[AlwaysTrue()], config=config)],
    )

    result = await agent.run('hello')
    await wait_for_evaluations()

    assert result.output == 'success (no tool calls)'
    assert len(collector.calls) == 0


async def test_multiple_evaluators():
    """Multiple evaluators all dispatch concurrently."""
    collector = Collector()
    config = OnlineEvalConfig(default_sink=collector)

    agent = Agent(
        TestModel(),
        capabilities=[
            OnlineEvaluation(
                evaluators=[AlwaysTrue(), OutputEquals(value='success (no tool calls)')],
                config=config,
            ),
        ],
    )

    await agent.run('hello')
    await wait_for_evaluations()

    # Evaluators sharing a sink are batched into a single submit call.
    assert len(collector.calls) == 1
    results, _, _ = collector.calls[0]
    assert len(results) == 2
    assert all(r.value is True for r in results)


if TYPE_CHECKING or imports_successful():

    def _failing_model(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        raise RuntimeError('model exploded')


async def test_run_on_errors_default_skips_dispatch_on_exception():
    """By default, sampled evaluators are not dispatched when the agent run raises."""
    collector = Collector()
    config = OnlineEvalConfig(default_sink=collector)

    agent = Agent(
        FunctionModel(_failing_model),
        capabilities=[OnlineEvaluation(evaluators=[AlwaysTrue()], config=config)],
    )

    with pytest.raises(RuntimeError, match='model exploded'):
        await agent.run('hello')
    await wait_for_evaluations()

    assert collector.calls == []


async def test_run_on_errors_dispatches_with_exception_as_output():
    """`run_on_errors=True` dispatches the evaluator with the raised exception as `output`."""
    collector = Collector()
    config = OnlineEvalConfig(default_sink=collector)

    agent = Agent(
        FunctionModel(_failing_model),
        capabilities=[
            OnlineEvaluation(
                evaluators=[OnlineEvaluator(evaluator=AlwaysTrue(), run_on_errors=True)],
                config=config,
            ),
        ],
    )

    with pytest.raises(RuntimeError, match='model exploded'):
        await agent.run('hello')
    await wait_for_evaluations()

    assert len(collector.calls) == 1
    results, _failures, ctx = collector.calls[0]
    assert len(results) == 1
    assert results[0].value is True
    assert isinstance(ctx.output, RuntimeError)
    assert str(ctx.output) == 'model exploded'


async def test_run_on_errors_only_dispatches_opted_in_evaluators():
    """When some evaluators opt in and some don't, only the opted-in ones run on error."""
    collector = Collector()
    config = OnlineEvalConfig(default_sink=collector)

    agent = Agent(
        FunctionModel(_failing_model),
        capabilities=[
            OnlineEvaluation(
                evaluators=[
                    OnlineEvaluator(evaluator=AlwaysTrue(), run_on_errors=True),
                    AlwaysTrue(),  # default run_on_errors=False
                ],
                config=config,
            ),
        ],
    )

    with pytest.raises(RuntimeError, match='model exploded'):
        await agent.run('hello')
    await wait_for_evaluations()

    assert len(collector.calls) == 1
    results, _, _ = collector.calls[0]
    assert len(results) == 1


@needs_logfire
async def test_run_on_errors_evaluator_sees_spans_and_metrics_on_exception(capfire: CaptureLogfire):
    """Error evaluators receive the spans recorded before the exception and their metrics.

    Regression test for #6927: when the wrapped run raised, the span tree was not
    finalized and span-derived metrics were not extracted, so `run_on_errors=True`
    evaluators saw an empty `span_tree` even though the failing model call had
    completed spans.
    """
    collector = Collector()
    config = OnlineEvalConfig(default_sink=collector)

    agent = Agent(
        FunctionModel(_failing_model),
        capabilities=[
            OnlineEvaluation(
                evaluators=[OnlineEvaluator(evaluator=AlwaysTrue(), run_on_errors=True)],
                config=config,
            ),
        ],
    )
    agent.instrument = True

    with pytest.raises(RuntimeError, match='model exploded'):
        await agent.run('hello')
    await wait_for_evaluations()

    assert len(collector.calls) == 1
    _results, _failures, ctx = collector.calls[0]
    assert isinstance(ctx.span_tree, SpanTree)
    assert len(list(ctx.span_tree)) >= 1
    assert ctx.metrics.get('requests', 0) >= 1


async def test_failing_evaluator_does_not_crash_agent():
    """Evaluator exceptions don't crash the agent run."""
    collector = Collector()
    config = OnlineEvalConfig(default_sink=collector)

    agent = Agent(
        TestModel(),
        capabilities=[
            OnlineEvaluation(evaluators=[FailingEvaluator()], config=config),
        ],
    )

    result = await agent.run('hello')
    await wait_for_evaluations()

    assert result.output == 'success (no tool calls)'
    assert len(collector.calls) == 1
    results, failures, _ = collector.calls[0]
    assert len(results) == 0
    assert len(failures) == 1


async def test_metadata_merging():
    """Config metadata and run metadata are merged."""
    collector = Collector()
    config = OnlineEvalConfig(default_sink=collector, metadata={'config_key': 'config_val'})

    agent = Agent(
        TestModel(),
        capabilities=[OnlineEvaluation(evaluators=[AlwaysTrue()], config=config)],
    )

    await agent.run('hello', metadata={'run_key': 'run_val'})
    await wait_for_evaluations()

    assert len(collector.calls) == 1
    _, _, ctx = collector.calls[0]
    assert ctx.metadata is not None
    assert ctx.metadata['config_key'] == 'config_val'
    assert ctx.metadata['run_key'] == 'run_val'


async def test_empty_config_metadata_is_preserved():
    """An empty config metadata dict stays an empty dict instead of becoming None."""
    collector = Collector()
    config = OnlineEvalConfig(default_sink=collector, metadata={})

    agent = Agent(
        TestModel(),
        capabilities=[OnlineEvaluation(evaluators=[AlwaysTrue()], config=config)],
    )

    await agent.run('hello')
    await wait_for_evaluations()

    assert len(collector.calls) == 1
    _, _, ctx = collector.calls[0]
    assert ctx.metadata == {}


async def test_name_defaults_to_run_id():
    """EvaluatorContext name defaults to run_id when no name is provided."""
    collector = Collector()
    config = OnlineEvalConfig(default_sink=collector)

    agent = Agent(
        TestModel(),
        capabilities=[OnlineEvaluation(evaluators=[AlwaysTrue()], config=config)],
    )

    result = await agent.run('hello')
    await wait_for_evaluations()

    assert len(collector.calls) == 1
    _, _, ctx = collector.calls[0]
    assert ctx.name == result.run_id


async def test_default_config_fallback():
    """OnlineEvaluation uses DEFAULT_CONFIG when no config is provided."""
    collector = Collector()

    configure(default_sink=collector)
    try:
        agent = Agent(
            TestModel(),
            capabilities=[OnlineEvaluation(evaluators=[AlwaysTrue()])],
        )

        await agent.run('hello')
        await wait_for_evaluations()

        assert len(collector.calls) == 1
    finally:
        configure(default_sink=None)


def test_serialization_name_is_none():
    """OnlineEvaluation opts out of spec serialization."""
    assert OnlineEvaluation.get_serialization_name() is None


async def test_streaming_dispatches_after_context_exit():
    """Streaming runs dispatch evaluations only after the stream context exits."""
    collector = Collector()
    config = OnlineEvalConfig(default_sink=collector)

    agent = Agent(
        TestModel(),
        capabilities=[OnlineEvaluation(evaluators=[AlwaysTrue()], config=config)],
    )

    async with agent.run_stream('hello') as result:
        assert await result.get_output() == 'success (no tool calls)'
        assert len(collector.calls) == 0

    await wait_for_evaluations()

    assert len(collector.calls) == 1
    results, failures, ctx = collector.calls[0]
    assert len(results) == 1
    assert len(failures) == 0
    assert ctx.output == 'success (no tool calls)'


async def test_iter_dispatches_after_context_exit():
    """Iter-based runs dispatch evaluations only after the context exits."""
    collector = Collector()
    config = OnlineEvalConfig(default_sink=collector)

    agent = Agent(
        TestModel(),
        capabilities=[OnlineEvaluation(evaluators=[AlwaysTrue()], config=config)],
    )

    async with agent.iter('hello') as agent_run:
        async for _ in agent_run:
            pass
        assert agent_run.result is not None
        assert agent_run.result.output == 'success (no tool calls)'
        assert len(collector.calls) == 0

    await wait_for_evaluations()

    assert len(collector.calls) == 1
    results, failures, ctx = collector.calls[0]
    assert len(results) == 1
    assert len(failures) == 0
    assert ctx.output == 'success (no tool calls)'


@needs_logfire
async def test_span_reference_with_logfire(capfire: CaptureLogfire):
    """OnlineEvaluation produces a valid SpanReference when logfire is configured."""
    collector = SpanCollector()
    config = OnlineEvalConfig(default_sink=collector)

    agent = Agent(
        TestModel(),
        capabilities=[
            OnlineEvaluation(evaluators=[AlwaysTrue()], config=config),
            Instrumentation(settings=InstrumentationSettings()),
        ],
    )

    await agent.run('hello')
    await wait_for_evaluations()

    assert len(collector.span_refs) == 1
    ref = collector.span_refs[0]
    assert ref is not None
    assert isinstance(ref, SpanReference)
    assert len(ref.trace_id) == 32
    assert len(ref.span_id) == 16


@pytest.mark.parametrize(
    'traceparent',
    (
        'malformed',
        f'00-{"0" * 32}-1234567890abcdef-01',
        f'00-1234567890abcdef1234567890abcdef-{"0" * 16}-01',
    ),
)
async def test_malformed_traceparent_yields_no_span_reference(monkeypatch: pytest.MonkeyPatch, traceparent: str):
    """Malformed traceparents do not produce span references."""
    monkeypatch.setattr(
        'pydantic_evals.online_capability.logfire_api.get_context',
        lambda: {'traceparent': traceparent},
    )

    collector = SpanCollector()
    config = OnlineEvalConfig(default_sink=collector)

    agent = Agent(
        TestModel(),
        capabilities=[OnlineEvaluation(evaluators=[AlwaysTrue()], config=config)],
    )

    await agent.run('hello')
    await wait_for_evaluations()

    assert collector.span_refs == [None]


async def test_multiple_capabilities_each_evaluate_the_run():
    """Every `OnlineEvaluation` on an agent evaluates the run, against the same captured context."""
    first, second = Collector(), Collector()
    agent = Agent(
        TestModel(),
        capabilities=[
            OnlineEvaluation(evaluators=[AlwaysTrue()], config=OnlineEvalConfig(default_sink=first)),
            OnlineEvaluation(
                evaluators=[OutputEquals('success (no tool calls)')],
                config=OnlineEvalConfig(default_sink=second, metadata={'team': 'b'}),
            ),
        ],
    )

    result = await agent.run('hello')
    await wait_for_evaluations()

    [(_, _, first_ctx)] = first.calls
    [(second_results, _, second_ctx)] = second.calls
    assert second_results[0].value is True
    assert first_ctx.name == second_ctx.name == result.run_id
    assert first_ctx.duration == second_ctx.duration
    assert first_ctx.metadata is None
    assert second_ctx.metadata == {'team': 'b'}


async def test_multiple_capabilities_on_error_dispatch_their_own_opted_in_evaluators():
    """On a failed run, each `OnlineEvaluation` dispatches only its own `run_on_errors` evaluators."""
    outer, inner = Collector(), Collector()
    agent = Agent(
        FunctionModel(_failing_model),
        capabilities=[
            OnlineEvaluation(evaluators=[AlwaysTrue()], config=OnlineEvalConfig(default_sink=outer)),
            OnlineEvaluation(
                evaluators=[OnlineEvaluator(evaluator=AlwaysTrue(), run_on_errors=True)],
                config=OnlineEvalConfig(default_sink=inner),
            ),
        ],
    )

    with pytest.raises(RuntimeError, match='model exploded'):
        await agent.run('hello')
    await wait_for_evaluations()

    assert outer.calls == []
    [(_, _, ctx)] = inner.calls
    assert isinstance(ctx.output, RuntimeError)


async def test_agent_run_nested_in_an_evaluated_run_is_not_evaluated():
    """A different agent run inside an evaluated one stays unevaluated, as inside `Dataset.evaluate()`."""
    outer_collector, inner_collector = Collector(), Collector()
    inner_agent = Agent(
        TestModel(),
        capabilities=[
            OnlineEvaluation(evaluators=[AlwaysTrue()], config=OnlineEvalConfig(default_sink=inner_collector))
        ],
    )
    outer_agent = Agent(
        TestModel(),
        capabilities=[
            OnlineEvaluation(evaluators=[AlwaysTrue()], config=OnlineEvalConfig(default_sink=outer_collector))
        ],
    )

    @outer_agent.tool_plain
    async def ask_inner() -> str:
        return (await inner_agent.run('inner')).output

    await outer_agent.run('outer')
    await wait_for_evaluations()

    assert len(outer_collector.calls) == 1
    assert inner_collector.calls == []


async def test_multiple_capabilities_skip_a_disabled_one():
    """An `OnlineEvaluation` whose config is disabled stays quiet when another one captures the run."""
    first, second = Collector(), Collector()
    agent = Agent(
        TestModel(),
        capabilities=[
            OnlineEvaluation(evaluators=[AlwaysTrue()], config=OnlineEvalConfig(default_sink=first)),
            OnlineEvaluation(evaluators=[AlwaysTrue()], config=OnlineEvalConfig(default_sink=second, enabled=False)),
        ],
    )

    await agent.run('hello')
    await wait_for_evaluations()

    assert len(first.calls) == 1
    assert second.calls == []


async def test_multiple_capabilities_each_see_their_own_outcome():
    """A capability between two `OnlineEvaluation`s can change the outcome; each evaluates the one it saw."""

    @dataclass
    class RejectAfterRun(AbstractCapability[Any]):
        async def wrap_run(self, ctx: RunContext[Any], *, handler: WrapRunHandler) -> AgentRunResult[Any]:
            await handler()
            raise ValueError('rejected after the run')

    outer, inner = Collector(), Collector()
    agent = Agent(
        TestModel(),
        capabilities=[
            OnlineEvaluation(
                evaluators=[OnlineEvaluator(evaluator=AlwaysTrue(), run_on_errors=True)],
                config=OnlineEvalConfig(default_sink=outer),
            ),
            RejectAfterRun(),
            OnlineEvaluation(evaluators=[AlwaysTrue()], config=OnlineEvalConfig(default_sink=inner)),
        ],
    )

    with pytest.raises(ValueError, match='rejected after the run'):
        await agent.run('hello')
    await wait_for_evaluations()

    [(_, _, outer_ctx)] = outer.calls
    [(_, _, inner_ctx)] = inner.calls
    assert isinstance(outer_ctx.output, ValueError)
    assert inner_ctx.output == 'success (no tool calls)'


async def test_multiple_capabilities_respect_disable_evaluation_between_them():
    """`disable_evaluation()` entered between two `OnlineEvaluation`s silences the inner one."""

    @dataclass
    class DisableInside(AbstractCapability[Any]):
        async def wrap_run(self, ctx: RunContext[Any], *, handler: WrapRunHandler) -> AgentRunResult[Any]:
            with disable_evaluation():
                return await handler()

    outer, inner = Collector(), Collector()
    agent = Agent(
        TestModel(),
        capabilities=[
            OnlineEvaluation(evaluators=[AlwaysTrue()], config=OnlineEvalConfig(default_sink=outer)),
            DisableInside(),
            OnlineEvaluation(evaluators=[AlwaysTrue()], config=OnlineEvalConfig(default_sink=inner)),
        ],
    )

    await agent.run('hello')
    await wait_for_evaluations()

    assert len(outer.calls) == 1
    assert inner.calls == []


PROMPT = 'prompt-sentinel'
OUTPUT = 'output-sentinel'


if TYPE_CHECKING or imports_successful():

    @dataclass
    class QuoteInReason(Evaluator):
        def evaluate(self, ctx: EvaluatorContext) -> EvaluationReason:
            return EvaluationReason(value=False, reason=f'{ctx.inputs} gave {ctx.output}')

    @dataclass
    class RaiseQuoting(Evaluator):
        def evaluate(self, ctx: EvaluatorContext) -> bool:
            raise ValueError(f'could not judge {ctx.inputs}')


def evaluation_events(capfire: CaptureLogfire) -> dict[str, dict[str, object]]:
    """The body and explanation of each `gen_ai.evaluation.result` event, by evaluation name."""
    events: dict[str, dict[str, object]] = {}
    for data in capfire.log_exporter.get_finished_logs():
        attributes = dict(data.log_record.attributes or {})
        events[str(attributes['gen_ai.evaluation.name'])] = {
            'body': data.log_record.body,
            'explanation': attributes.get('gen_ai.evaluation.explanation'),
        }
    return events


def evaluator_exceptions(capfire: CaptureLogfire) -> list[dict[str, object]]:
    """The exception events and status description of each `evaluator` span that ended in an error."""
    return [
        {
            'exceptions': [
                {
                    'type': attributes.get('exception.type'),
                    'message': attributes.get('exception.message'),
                    'has_stacktrace': 'exception.stacktrace' in attributes,
                }
                for event in span.events
                if event.name == 'exception'
                for attributes in [event.attributes or {}]
            ],
            'status': span.status.description,
        }
        for span in capfire.exporter.exported_spans
        if span.name == 'evaluator: {evaluator_name}' and span.status.status_code is StatusCode.ERROR
    ]


def exported_telemetry(capfire: CaptureLogfire) -> str:
    """Every exported span and log record, as one string to search."""
    logs = [
        f'{data.log_record.body} {dict(data.log_record.attributes or {})}'
        for data in capfire.log_exporter.get_finished_logs()
    ]
    return '\n'.join([span.to_json() for span in capfire.exporter.exported_spans] + logs)


@dataclass(frozen=True)
class Instrumented:
    """How the evaluated run is instrumented: each field is the `include_content` of that layer's settings, if any."""

    id: str
    capability: bool | None = None
    """An `Instrumentation` capability on the agent."""
    agent: bool | Literal['off'] | None = None
    """The agent's own `instrument`; `'off'` sets it to `False`."""
    run: bool | None = None
    """An `Instrumentation` capability passed to this one run."""
    instrument_all: bool | None = None
    """`Agent.instrument_all()`; `None` turns it off."""
    records_spans: bool = True
    """`False` gives the `Instrumentation` capability a tracer provider that records nothing."""


async def run_evaluated_agent(case: Instrumented) -> list[str | None]:
    """Run an agent evaluated by `QuoteInReason` and `RaiseQuoting`, and return the reasons and errors its sink got."""
    received: list[str | None] = []

    def sink(
        results: Sequence[EvaluationResult], failures: Sequence[EvaluatorFailure], context: EvaluatorContext
    ) -> None:
        received.extend(result.reason for result in results)
        received.extend(failure.error_message for failure in failures)

    Agent.instrument_all(
        False if case.instrument_all is None else InstrumentationSettings(include_content=case.instrument_all)
    )
    evaluation = OnlineEvaluation[object](
        evaluators=[QuoteInReason(), RaiseQuoting()], config=OnlineEvalConfig(default_sink=sink)
    )
    capabilities: list[AbstractCapability[object]] = [evaluation]
    if case.capability is not None:
        settings = InstrumentationSettings(
            include_content=case.capability, tracer_provider=None if case.records_spans else NoOpTracerProvider()
        )
        capabilities.append(Instrumentation(settings=settings))
    agent = Agent(TestModel(custom_output_text=OUTPUT), capabilities=capabilities)
    if case.agent == 'off':
        agent.instrument = False
    elif case.agent is not None:
        agent.instrument = InstrumentationSettings(include_content=case.agent)
    run_capabilities: list[AbstractCapability[object]] | None = (
        [Instrumentation(settings=InstrumentationSettings(include_content=case.run))] if case.run is not None else None
    )
    await agent.run(PROMPT, capabilities=run_capabilities)
    await wait_for_evaluations()
    return received


CONTENT_ALLOWED = [
    Instrumented(id='not_instrumented'),
    Instrumented(id='capability_includes_content', capability=True),
    Instrumented(id='instrument_all_includes_content', instrument_all=True),
    Instrumented(id='agent_not_instrumented_under_instrument_all_without_content', agent='off', instrument_all=False),
]


@needs_logfire
@pytest.mark.parametrize('case', [pytest.param(c, id=c.id) for c in CONTENT_ALLOWED])
async def test_content_exported_where_the_run_allows_it(capfire: CaptureLogfire, case: Instrumented):
    """A run whose telemetry may include content, or that isn't instrumented, exports what its evaluators said about it.

    Not a VCR test: it checks the telemetry this process emits, and no provider request is made for a cassette to record.
    """
    await run_evaluated_agent(case)

    assert evaluation_events(capfire) == snapshot(
        {
            'QuoteInReason': {
                'body': 'evaluation: QuoteInReason=False',
                'explanation': 'prompt-sentinel gave output-sentinel',
            },
            'RaiseQuoting': {
                'body': 'evaluation: RaiseQuoting failed: ValueError: could not judge prompt-sentinel',
                'explanation': 'ValueError: could not judge prompt-sentinel',
            },
        }
    )
    assert evaluator_exceptions(capfire) == snapshot(
        [
            {
                'exceptions': [
                    {'type': 'ValueError', 'message': 'could not judge prompt-sentinel', 'has_stacktrace': True}
                ],
                'status': 'ValueError: could not judge prompt-sentinel',
            }
        ]
    )


CONTENT_WITHHELD = [
    Instrumented(id='capability_without_content', capability=False),
    Instrumented(id='agent_instrument_without_content', agent=False),
    Instrumented(id='run_without_content', run=False),
    Instrumented(id='instrument_all_without_content', instrument_all=False),
    Instrumented(
        id='capability_without_content_under_instrument_all_with_content', capability=False, instrument_all=True
    ),
    Instrumented(
        id='capability_without_content_and_a_tracer_that_records_nothing', capability=False, records_spans=False
    ),
]


@needs_logfire
@pytest.mark.parametrize('case', [pytest.param(c, id=c.id) for c in CONTENT_WITHHELD])
async def test_content_withheld_where_the_run_withholds_it(capfire: CaptureLogfire, case: Instrumented):
    """A run instrumented with `include_content=False` exports its evaluators' scores, not what they said about it.

    Sinks aren't telemetry, so they still get every reason and error message.

    Not a VCR test: it checks the telemetry this process emits, and no provider request is made for a cassette to record.
    """
    received = await run_evaluated_agent(case)

    assert evaluation_events(capfire) == snapshot(
        {
            'QuoteInReason': {'body': 'evaluation: QuoteInReason=False', 'explanation': None},
            'RaiseQuoting': {'body': 'evaluation: RaiseQuoting failed', 'explanation': None},
        }
    )
    assert evaluator_exceptions(capfire) == snapshot(
        [{'exceptions': [{'type': 'ValueError', 'message': None, 'has_stacktrace': False}], 'status': None}]
    )
    exported = exported_telemetry(capfire)
    assert PROMPT not in exported
    assert OUTPUT not in exported
    assert received == snapshot(['prompt-sentinel gave output-sentinel', 'ValueError: could not judge prompt-sentinel'])
