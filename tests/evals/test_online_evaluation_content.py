"""What online evaluation exports about the run it judged: explanations, failure messages and evaluator exceptions.

Not VCR tests: the behavior under test is which telemetry the evaluation path exports, which no provider request
shows, so the agents run on `TestModel` and the assertions read the in-memory span and log exporters.
"""

from __future__ import annotations as _annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING

import pytest
from inline_snapshot import snapshot

from ..conftest import try_import

with try_import() as imports_successful:
    from logfire.testing import CaptureLogfire
    from opentelemetry.trace import StatusCode

    from pydantic_ai import Agent
    from pydantic_ai.capabilities import AbstractCapability
    from pydantic_ai.capabilities.instrumentation import Instrumentation
    from pydantic_ai.models.instrumented import InstrumentationSettings
    from pydantic_ai.models.test import TestModel
    from pydantic_evals import Case, Dataset
    from pydantic_evals.evaluators import (
        EvaluationReason,
        EvaluationResult,
        Evaluator,
        EvaluatorContext,
        EvaluatorFailure,
    )
    from pydantic_evals.online import OnlineEvalConfig, evaluate, wait_for_evaluations
    from pydantic_evals.online_capability import OnlineEvaluation

pytestmark = pytest.mark.skipif(not imports_successful(), reason='pydantic-evals or logfire not installed')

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
    """How the evaluated run is instrumented."""

    id: str
    capability: InstrumentationSettings | None = None
    """Settings of an `Instrumentation` capability on the agent."""
    agent: InstrumentationSettings | bool | None = None
    """The agent's own `instrument`."""
    run: InstrumentationSettings | None = None
    """Settings of an `Instrumentation` capability passed to this one run."""
    instrument_all: InstrumentationSettings | bool = False


async def run_evaluated_agent(case: Instrumented) -> list[str | None]:
    """Run an agent evaluated by `QuoteInReason` and `RaiseQuoting`, and return the reasons and errors its sink got."""
    received: list[str | None] = []

    def sink(
        results: Sequence[EvaluationResult], failures: Sequence[EvaluatorFailure], context: EvaluatorContext
    ) -> None:
        received.extend(result.reason for result in results)
        received.extend(failure.error_message for failure in failures)

    Agent.instrument_all(case.instrument_all)
    evaluation = OnlineEvaluation[object](
        evaluators=[QuoteInReason(), RaiseQuoting()], config=OnlineEvalConfig(default_sink=sink)
    )
    capabilities: list[AbstractCapability[object]] = [evaluation]
    if case.capability is not None:
        capabilities.append(Instrumentation(settings=case.capability))
    agent = Agent(TestModel(custom_output_text=OUTPUT), capabilities=capabilities)
    agent.instrument = case.agent
    run_capabilities: list[AbstractCapability[object]] | None = (
        [Instrumentation(settings=case.run)] if case.run is not None else None
    )
    await agent.run(PROMPT, capabilities=run_capabilities)
    await wait_for_evaluations()
    return received


CONTENT_ALLOWED = [
    Instrumented(id='not_instrumented'),
    Instrumented(id='capability_includes_content', capability=InstrumentationSettings(include_content=True)),
    Instrumented(id='instrument_all_includes_content', instrument_all=InstrumentationSettings(include_content=True)),
    Instrumented(
        id='agent_not_instrumented_under_instrument_all_without_content',
        agent=False,
        instrument_all=InstrumentationSettings(include_content=False),
    ),
]


@pytest.mark.parametrize('case', [pytest.param(c, id=c.id) for c in CONTENT_ALLOWED])
async def test_content_exported_where_the_run_allows_it(capfire: CaptureLogfire, case: Instrumented):
    """A run whose telemetry may include content, or that isn't instrumented, exports what its evaluators said about it."""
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
    Instrumented(id='capability_without_content', capability=InstrumentationSettings(include_content=False)),
    Instrumented(id='agent_instrument_without_content', agent=InstrumentationSettings(include_content=False)),
    Instrumented(id='run_without_content', run=InstrumentationSettings(include_content=False)),
    Instrumented(id='instrument_all_without_content', instrument_all=InstrumentationSettings(include_content=False)),
    Instrumented(
        id='capability_without_content_under_instrument_all_with_content',
        capability=InstrumentationSettings(include_content=False),
        instrument_all=InstrumentationSettings(include_content=True),
    ),
]


@pytest.mark.parametrize('case', [pytest.param(c, id=c.id) for c in CONTENT_WITHHELD])
async def test_content_withheld_where_the_run_withholds_it(capfire: CaptureLogfire, case: Instrumented):
    """A run instrumented with `include_content=False` exports its evaluators' scores, not what they said about it.

    Sinks aren't telemetry, so they still get every reason and error message.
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


async def test_evaluate_decorator_keeps_content(capfire: CaptureLogfire):
    """A function evaluated with `@evaluate` has no `include_content` to follow, even when `instrument_all` sets one."""
    Agent.instrument_all(InstrumentationSettings(include_content=False))

    @evaluate(QuoteInReason(), RaiseQuoting())
    async def answer(prompt: str) -> str:
        return OUTPUT

    await answer(PROMPT)
    await wait_for_evaluations()

    assert evaluation_events(capfire) == snapshot(
        {
            'QuoteInReason': {
                'body': 'evaluation: QuoteInReason=False',
                'explanation': "{'prompt': 'prompt-sentinel'} gave output-sentinel",
            },
            'RaiseQuoting': {
                'body': "evaluation: RaiseQuoting failed: ValueError: could not judge {'prompt': 'prompt-sentinel'}",
                'explanation': "ValueError: could not judge {'prompt': 'prompt-sentinel'}",
            },
        }
    )
    assert evaluator_exceptions(capfire) == snapshot(
        [
            {
                'exceptions': [
                    {
                        'type': 'ValueError',
                        'message': "could not judge {'prompt': 'prompt-sentinel'}",
                        'has_stacktrace': True,
                    }
                ],
                'status': "ValueError: could not judge {'prompt': 'prompt-sentinel'}",
            }
        ]
    )


async def test_offline_evaluator_exception_keeps_its_message(capfire: CaptureLogfire):
    """`Dataset.evaluate` records a failing evaluator's exception message on its `evaluator` span."""

    async def task(inputs: str) -> str:
        return OUTPUT

    dataset = Dataset[str, str, None](name='content', cases=[Case(inputs=PROMPT)], evaluators=[RaiseQuoting()])
    await dataset.evaluate(task, progress=False)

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
