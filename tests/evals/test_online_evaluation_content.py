"""What online evaluation exports about the run it judged: explanations, failure messages and evaluator exceptions."""

from __future__ import annotations as _annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import pytest
from inline_snapshot import snapshot

from ..conftest import try_import

with try_import() as imports_successful:
    from logfire.testing import CaptureLogfire
    from opentelemetry.trace import StatusCode

    from pydantic_ai import Agent
    from pydantic_ai.capabilities.instrumentation import Instrumentation
    from pydantic_ai.models.instrumented import InstrumentationSettings
    from pydantic_ai.models.test import TestModel
    from pydantic_evals import Case, Dataset
    from pydantic_evals.evaluators import EvaluationReason, Evaluator, EvaluatorContext
    from pydantic_evals.online import wait_for_evaluations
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


def evaluation_events(capfire: CaptureLogfire) -> dict[str, dict[str, Any]]:
    """The body and explanation of each `gen_ai.evaluation.result` event, by evaluation name."""
    events: dict[str, dict[str, Any]] = {}
    for data in capfire.log_exporter.get_finished_logs():
        attributes = dict(data.log_record.attributes or {})
        events[str(attributes['gen_ai.evaluation.name'])] = {
            'body': data.log_record.body,
            'explanation': attributes.get('gen_ai.evaluation.explanation'),
        }
    return events


def evaluator_exceptions(capfire: CaptureLogfire) -> list[dict[str, Any]]:
    """The exception events and status description of each `evaluator` span that ended in an error."""
    return [
        {
            'exceptions': [
                (event.attributes or {}).get('exception.message') for event in span.events if event.name == 'exception'
            ],
            'status': span.status.description,
        }
        for span in capfire.exporter.exported_spans
        if span.name == 'evaluator: {evaluator_name}' and span.status.status_code is StatusCode.ERROR
    ]


@dataclass(frozen=True)
class ContentAllowed:
    id: str
    agent_instrument: InstrumentationSettings | None = None
    global_instrument: InstrumentationSettings | bool = False


CONTENT_ALLOWED = [
    ContentAllowed(id='not_instrumented'),
    ContentAllowed(id='agent_include_content', agent_instrument=InstrumentationSettings(include_content=True)),
    ContentAllowed(id='global_include_content', global_instrument=InstrumentationSettings(include_content=True)),
]


@pytest.mark.parametrize('case', [pytest.param(c, id=c.id) for c in CONTENT_ALLOWED])
async def test_content_exported_where_the_run_allows_it(capfire: CaptureLogfire, case: ContentAllowed):
    """A run whose telemetry may include content, or isn't instrumented, exports what its evaluators said about it."""
    Agent.instrument_all(case.global_instrument)
    capabilities: list[Any] = [OnlineEvaluation(evaluators=[QuoteInReason(), RaiseQuoting()])]
    if case.agent_instrument is not None:
        capabilities.append(Instrumentation(settings=case.agent_instrument))
    agent = Agent(TestModel(custom_output_text=OUTPUT), capabilities=capabilities)

    await agent.run(PROMPT)
    await wait_for_evaluations()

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
        [{'exceptions': ['could not judge prompt-sentinel'], 'status': 'ValueError: could not judge prompt-sentinel'}]
    )


async def test_offline_evaluator_exception_keeps_its_message(capfire: CaptureLogfire):
    """`Dataset.evaluate` records a failing evaluator's exception message on its `evaluator` span."""

    async def task(inputs: str) -> str:
        return OUTPUT

    dataset = Dataset[str, str, None](name='content', cases=[Case(inputs=PROMPT)], evaluators=[RaiseQuoting()])
    await dataset.evaluate(task, progress=False)

    assert evaluator_exceptions(capfire) == snapshot(
        [{'exceptions': ['could not judge prompt-sentinel'], 'status': 'ValueError: could not judge prompt-sentinel'}]
    )
