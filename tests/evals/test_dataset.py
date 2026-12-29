from __future__ import annotations as _annotations

import asyncio
import inspect
import json
import math
import threading
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from datetime import timedelta
from functools import partial, wraps
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal, NotRequired

import anyio
import pytest
import yaml
from dirty_equals import HasRepr, IsNumber, IsOneOf
from pydantic import BaseModel, TypeAdapter
from typing_extensions import TypedDict

from tests._timeouts import READINESS_WAIT_TIMEOUT

from .._inline_snapshot import snapshot
from ..clock_utils import LONG_TIMEOUT, Clock
from ..conftest import IsStr, try_import
from .utils import render_table

if TYPE_CHECKING:
    from decimal import Decimal

with try_import() as imports_successful:
    from rich.table import Table

    from pydantic_ai.messages import ModelMessage, ModelResponse, ToolCallPart, UserPromptPart
    from pydantic_ai.models.function import AgentInfo, FunctionModel
    from pydantic_ai.models.test import TestModel
    from pydantic_ai.settings import ToolOrOutput
    from pydantic_evals import Case, Dataset
    from pydantic_evals.dataset import increment_eval_metric, set_eval_attribute
    from pydantic_evals.evaluators import (
        EvaluationReason,
        EvaluationResult,
        Evaluator,
        EvaluatorFailure,
        EvaluatorOutput,
        EvaluatorSpec,
        GEval,
        HasMatchingSpan,
        LLMJudge,
        MaxDuration,
        StructuredJudge,
    )
    from pydantic_evals.evaluators.common import OutputConfig
    from pydantic_evals.evaluators.context import EvaluatorContext
    from pydantic_evals.generation import generate_dataset
    from pydantic_evals.otel.span_tree import SpanQuery
    from pydantic_evals.reporting import EvaluationReport, ReportCase, ReportCaseAdapter, ReportCaseFailure

    BareNoneDatasetCase = tuple[
        type[Dataset[str | None, str | None, str | None]],
        type[Dataset[str | None, str | None, str | None]],
        str | None,
        str | None,
        str | None,
    ]

    @dataclass
    class MockEvaluator(Evaluator[object, object, object]):
        """This is just for testing purposes. It just returns the wrapped value."""

        output: EvaluatorOutput

        def evaluate(self, ctx: EvaluatorContext[object, object, object]) -> EvaluatorOutput:
            return self.output

    @dataclass(repr=False)
    class Python(Evaluator[object, object, object]):
        expression: str
        evaluation_name: str | None = field(default=None)

        def evaluate(self, ctx: EvaluatorContext[object, object, object]) -> EvaluatorOutput:
            # Evaluate the condition, exposing access to the evaluator context as `ctx`.
            return eval(self.expression, {'ctx': ctx})


with try_import() as logfire_import_successful:
    import logfire
    from logfire.testing import CaptureLogfire


with try_import() as tenacity_import_successful:
    from tenacity import retry_if_not_exception_type, stop_after_attempt

    from pydantic_ai.retries import RetryConfig


pytestmark = [pytest.mark.skipif(not imports_successful(), reason='pydantic-evals not installed')]

needs_logfire = pytest.mark.skipif(not logfire_import_successful(), reason='logfire not installed')

# Matchers for fields that vary depending on whether logfire is installed:
# with CaptureLogfire, spans have sequential IDs and mock-clock durations;
# without logfire, trace/span IDs are None and durations are real wall-clock values.
_any_trace_id: str | None = IsOneOf(IsStr(), None)  # type: ignore[assignment]
_any_span_id: str | None = IsOneOf(IsStr(), None)  # type: ignore[assignment]
_any_duration: float = IsNumber()  # type: ignore[assignment]


if logfire_import_successful():

    @pytest.fixture(autouse=True)
    def use_logfire(capfire: CaptureLogfire):
        assert capfire


class TaskInput(BaseModel):
    query: str


class TaskOutput(BaseModel):
    answer: str
    confidence: float = 1.0


def test_evaluate_sync_replaces_closed_event_loop(closed_event_loop: asyncio.AbstractEventLoop):
    """`evaluate_sync` must replace a closed thread-current event loop.

    This uses a local task rather than VCR because the failure occurs while scheduling the
    evaluation coroutine, before any model request could be made.
    """
    dataset = Dataset(name='test', cases=[Case(name='case', inputs='input')])
    report = dataset.evaluate_sync(lambda value: value, progress=False)
    replacement_loop = asyncio.get_event_loop()

    assert report.cases[0].output == 'input'
    assert replacement_loop is not closed_event_loop
    assert not replacement_loop.is_closed()

    dataset.evaluate_sync(lambda value: value, progress=False)
    assert asyncio.get_event_loop() is replacement_loop
    assert not asyncio.all_tasks(replacement_loop)


def test_evaluate_sync_creates_missing_event_loop(missing_event_loop: asyncio.AbstractEventLoop):
    """`evaluate_sync` must create and install an event loop when the thread has none."""
    dataset = Dataset(name='test', cases=[Case(name='case', inputs='input')])
    report = dataset.evaluate_sync(lambda value: value, progress=False)
    replacement_loop = asyncio.get_event_loop()

    assert report.cases[0].output == 'input'
    assert replacement_loop is not missing_event_loop
    assert not replacement_loop.is_closed()
    assert not asyncio.all_tasks(replacement_loop)


class TaskMetadata(BaseModel):
    difficulty: str = 'easy'
    category: str = 'general'


@pytest.fixture
def example_cases() -> list[Case[TaskInput, TaskOutput, TaskMetadata]]:
    return [
        Case(
            name='case1',
            inputs=TaskInput(query='What is 2+2?'),
            expected_output=TaskOutput(answer='4'),
            metadata=TaskMetadata(difficulty='easy'),
        ),
        Case(
            name='case2',
            inputs=TaskInput(query='What is the capital of France?'),
            expected_output=TaskOutput(answer='Paris'),
            metadata=TaskMetadata(difficulty='medium', category='geography'),
        ),
    ]


@pytest.fixture
def example_dataset(
    example_cases: list[Case[TaskInput, TaskOutput, TaskMetadata]],
) -> Dataset[TaskInput, TaskOutput, TaskMetadata]:
    return Dataset[TaskInput, TaskOutput, TaskMetadata](name='example', cases=example_cases)


@pytest.fixture
def simple_evaluator() -> type[Evaluator[TaskInput, TaskOutput, TaskMetadata]]:
    @dataclass
    class SimpleEvaluator(Evaluator[TaskInput, TaskOutput, TaskMetadata]):
        def evaluate(self, ctx: EvaluatorContext[TaskInput, TaskOutput, TaskMetadata]):
            if ctx.expected_output is None:  # pragma: no cover
                return {'result': 'no_expected_output'}

            return {
                'correct': ctx.output.answer == ctx.expected_output.answer,
                'confidence': ctx.output.confidence,
            }

    return SimpleEvaluator


def test_dataset_name_required(
    example_cases: list[Case[TaskInput, TaskOutput, TaskMetadata]],
):
    """Test that omitting the name parameter raises a validation error."""
    with pytest.raises(Exception, match='name'):
        Dataset(cases=example_cases)  # pyright: ignore[reportCallIssue]


def test_from_file_uses_filename_as_default_name(tmp_path: Path):
    """Test that from_file uses filename stem as name."""
    yaml_content = 'cases:\n- name: test\n  inputs:\n    query: hello\n'
    yaml_path = tmp_path / 'my_dataset.yaml'
    yaml_path.write_text(yaml_content, encoding='utf-8')

    dataset = Dataset[TaskInput, TaskOutput, TaskMetadata].from_file(yaml_path)
    assert dataset.name == 'my_dataset'


def test_from_dict_without_name_raises():
    """If neither the serialized data nor `default_name` supplies a name, `from_dict` errors."""
    data = {'cases': [{'name': 'test', 'inputs': {'query': 'hi'}}]}
    with pytest.raises(ValueError, match='Dataset name is required'):
        Dataset[TaskInput, TaskOutput, TaskMetadata].from_dict(data)


def test_from_dict_without_generic_params_warns():
    """Calling `from_dict` on the bare `Dataset` class (no generic params) warns and falls back to `Any`."""
    data = {'name': 'demo', 'cases': [{'name': 'c1', 'inputs': {'q': 'hi'}}]}
    with pytest.warns(UserWarning, match='Could not determine the generic parameters'):
        dataset = Dataset.from_dict(data)
    assert dataset.name == 'demo'


async def test_dataset_init(
    example_cases: list[Case[TaskInput, TaskOutput, TaskMetadata]],
    simple_evaluator: type[Evaluator[TaskInput, TaskOutput, TaskMetadata]],
):
    """Test Dataset initialization."""
    dataset = Dataset(name='test_init', cases=example_cases, evaluators=[simple_evaluator()])

    assert len(dataset.cases) == 2
    assert dataset.cases[0].name == 'case1'
    assert dataset.cases[1].name == 'case2'
    assert len(dataset.evaluators) == 1


@pytest.mark.parametrize(
    ('names', 'expected'),
    [
        pytest.param([None, 'Case 1'], ['Case 1 (2)', 'Case 1'], id='generated-name-is-explicit'),
        pytest.param([None, 'Case 1', 'Case 1 (2)'], ['Case 1 (3)', 'Case 1', 'Case 1 (2)'], id='suffix-is-explicit'),
        pytest.param([None, None, 'Case 2'], ['Case 1', 'Case 2 (2)', 'Case 2'], id='later-position'),
        pytest.param([None, 'Case 1 [1/2]'], ['Case 1', 'Case 1 [1/2]'], id='repeat-label-lookalike'),
        pytest.param(['a', None, 'Case 9', None], ['a', 'Case 2', 'Case 9', 'Case 4'], id='no-collision'),
    ],
)
async def test_generated_case_names_skip_explicit_names(names: list[str | None], expected: list[str]):
    dataset = Dataset(name='names', cases=[Case(name=name, inputs=i) for i, name in enumerate(names)])

    report = await dataset.evaluate(lambda x: x, name='run', progress=False)

    assert [case.name for case in report.cases] == expected


@pytest.mark.parametrize('repeat', [1, 2])
async def test_generated_case_name_collision_keeps_cases_apart_in_reports(repeat: int):
    """Both cases keep their own group and their own rows in a diff against a baseline."""
    dataset = Dataset(name='names', cases=[Case(inputs=1), Case(name='Case 1', inputs=2)])

    baseline = await dataset.evaluate(lambda x: x, name='baseline', progress=False, repeat=repeat)
    report = await dataset.evaluate(lambda x: x, name='run', progress=False, repeat=repeat)

    groups = report.case_groups()
    if repeat == 1:
        assert groups is None
    else:
        assert groups is not None
        assert [(group.name, [run.inputs for run in group.runs]) for group in groups] == [
            ('Case 1 (2)', [1, 1]),
            ('Case 1', [2, 2]),
        ]
    table = render_table(report.console_table(baseline=baseline, include_durations=False, include_averages=False))
    assert table.count('Case 1 (2)') == repeat
    assert table.count('Case 1 ') == 2 * repeat


async def test_add_evaluator(
    example_dataset: Dataset[TaskInput, TaskOutput, TaskMetadata],
    simple_evaluator: type[Evaluator[TaskInput, TaskOutput, TaskMetadata]],
):
    """Test adding evaluators to a dataset."""

    assert len(example_dataset.evaluators) == 0

    example_dataset.add_evaluator(simple_evaluator())
    assert len(example_dataset.evaluators) == 1

    @dataclass
    class MetadataEvaluator(Evaluator[TaskInput, TaskOutput, TaskMetadata]):
        def evaluate(self, ctx: EvaluatorContext[TaskInput, TaskOutput, TaskMetadata]):  # pragma: no cover
            """Evaluator that uses metadata."""
            if ctx.metadata is None:
                return {'result': 'no_metadata'}

            return {
                'difficulty': ctx.metadata.difficulty,
                'category': ctx.metadata.category,
            }

    example_dataset.add_evaluator(MetadataEvaluator())
    assert len(example_dataset.evaluators) == 2

    dataset = Dataset[TaskInput, TaskOutput, TaskMetadata](
        name='add_evaluator_test',
        cases=[
            Case(
                name='My Case 1',
                inputs=TaskInput(query='What is 1+1?'),
            ),
            Case(
                name='My Case 2',
                inputs=TaskInput(query='What is 2+2?'),
            ),
        ],
    )
    dataset.add_evaluator(Python('ctx.output > 0'))
    dataset.add_evaluator(Python('ctx.output == 2'), specific_case='My Case 1')
    dataset.add_evaluator(Python('ctx.output == 4'), specific_case='My Case 2')
    with pytest.raises(ValueError) as exc_info:
        dataset.add_evaluator(Python('ctx.output == 4'), specific_case='My Case 3')
    assert str(exc_info.value) == snapshot("Case 'My Case 3' not found in the dataset")

    assert dataset.model_dump(mode='json', exclude_defaults=True, context={'use_short_form': True}) == {
        'name': 'add_evaluator_test',
        'cases': [
            {
                'evaluators': [{'Python': 'ctx.output == 2'}],
                'inputs': {'query': 'What is 1+1?'},
                'name': 'My Case 1',
            },
            {
                'evaluators': [{'Python': 'ctx.output == 4'}],
                'inputs': {'query': 'What is 2+2?'},
                'name': 'My Case 2',
            },
        ],
        'evaluators': [{'Python': 'ctx.output > 0'}],
    }


async def test_evaluate_async(
    example_dataset: Dataset[TaskInput, TaskOutput, TaskMetadata],
    simple_evaluator: type[Evaluator[TaskInput, TaskOutput, TaskMetadata]],
):
    """Test evaluating a dataset."""
    example_dataset.add_evaluator(simple_evaluator())

    async def mock_async_task(inputs: TaskInput) -> TaskOutput:
        if inputs.query == 'What is 2+2?':
            return TaskOutput(answer='4')
        elif inputs.query == 'What is the capital of France?':
            return TaskOutput(answer='Paris')
        return TaskOutput(answer='Unknown')  # pragma: no cover

    report = await example_dataset.evaluate(mock_async_task)

    assert report is not None
    assert len(report.cases) == 2
    assert ReportCaseAdapter.dump_python(report.cases[0]) == snapshot(
        {
            'assertions': {
                'correct': {
                    'name': 'correct',
                    'reason': None,
                    'source': {'name': 'SimpleEvaluator', 'arguments': None},
                    'value': True,
                    'evaluator_version': None,
                }
            },
            'attributes': {},
            'evaluator_failures': [],
            'expected_output': {'answer': '4', 'confidence': 1.0},
            'inputs': {'query': 'What is 2+2?'},
            'labels': {},
            'metadata': {'category': 'general', 'difficulty': 'easy'},
            'metrics': {},
            'name': 'case1',
            'output': {'answer': '4', 'confidence': 1.0},
            'scores': {
                'confidence': {
                    'name': 'confidence',
                    'reason': None,
                    'source': {'name': 'SimpleEvaluator', 'arguments': None},
                    'value': 1.0,
                    'evaluator_version': None,
                }
            },
            'span_id': _any_span_id,
            'source_case_name': None,
            'task_duration': _any_duration,
            'total_duration': _any_duration,
            'trace_id': _any_trace_id,
        }
    )


async def test_evaluate_sync(
    example_dataset: Dataset[TaskInput, TaskOutput, TaskMetadata],
    simple_evaluator: type[Evaluator[TaskInput, TaskOutput, TaskMetadata]],
):
    """Test evaluating a dataset."""
    example_dataset.add_evaluator(simple_evaluator())

    def mock_sync_task(inputs: TaskInput) -> TaskOutput:
        if inputs.query == 'What is 2+2?':
            return TaskOutput(answer='4')
        elif inputs.query == 'What is the capital of France?':
            return TaskOutput(answer='Paris')
        return TaskOutput(answer='Unknown')  # pragma: no cover

    report = await example_dataset.evaluate(mock_sync_task)

    assert report is not None
    assert len(report.cases) == 2
    assert ReportCaseAdapter.dump_python(report.cases[0]) == snapshot(
        {
            'assertions': {
                'correct': {
                    'name': 'correct',
                    'reason': None,
                    'source': {'name': 'SimpleEvaluator', 'arguments': None},
                    'value': True,
                    'evaluator_version': None,
                }
            },
            'attributes': {},
            'evaluator_failures': [],
            'expected_output': {'answer': '4', 'confidence': 1.0},
            'inputs': {'query': 'What is 2+2?'},
            'labels': {},
            'metadata': {'category': 'general', 'difficulty': 'easy'},
            'metrics': {},
            'name': 'case1',
            'output': {'answer': '4', 'confidence': 1.0},
            'scores': {
                'confidence': {
                    'name': 'confidence',
                    'reason': None,
                    'source': {'name': 'SimpleEvaluator', 'arguments': None},
                    'value': 1.0,
                    'evaluator_version': None,
                }
            },
            'span_id': _any_span_id,
            'source_case_name': None,
            'task_duration': _any_duration,  # the runtime behavior is not deterministic due to threading
            'total_duration': _any_duration,  # the runtime behavior is not deterministic due to threading
            'trace_id': _any_trace_id,
        }
    )


async def test_evaluate_async_callable_instance(
    example_dataset: Dataset[TaskInput, TaskOutput, TaskMetadata],
    simple_evaluator: type[Evaluator[TaskInput, TaskOutput, TaskMetadata]],
):
    """An async callable instance is awaited; this local task dispatch has no provider boundary to record."""
    example_dataset.add_evaluator(simple_evaluator())

    class AsyncCallable:
        async def __call__(self, inputs: TaskInput) -> TaskOutput:
            if inputs.query == 'What is 2+2?':
                return TaskOutput(answer='4')
            return TaskOutput(answer='Paris')

    report = await example_dataset.evaluate(AsyncCallable(), progress=False)

    assert len(report.cases) == 2
    assert report.cases[0].output == TaskOutput(answer='4')
    assert report.cases[1].output == TaskOutput(answer='Paris')
    assert inspect.isawaitable(report.cases[0].output) is False
    assert len(report.failures) == 0


async def test_evaluate_sync_callable_returning_awaitable(
    example_dataset: Dataset[TaskInput, TaskOutput, TaskMetadata],
    simple_evaluator: type[Evaluator[TaskInput, TaskOutput, TaskMetadata]],
):
    """A sync task's awaitable result is awaited; this local dispatch has no provider boundary to record."""
    example_dataset.add_evaluator(simple_evaluator())

    def task(inputs: TaskInput) -> Awaitable[TaskOutput]:
        async def result() -> TaskOutput:
            if inputs.query == 'What is 2+2?':
                return TaskOutput(answer='4')
            return TaskOutput(answer='Paris')

        return result()

    report = await example_dataset.evaluate(task, progress=False)

    assert len(report.cases) == 2
    assert report.cases[0].output == TaskOutput(answer='4')
    assert report.cases[1].output == TaskOutput(answer='Paris')
    assert len(report.failures) == 0


@pytest.mark.skipif(not tenacity_import_successful(), reason='tenacity not installed')
async def test_evaluate_with_retried_task_and_evaluator(
    example_dataset: Dataset[TaskInput, TaskOutput, TaskMetadata],
):
    task_attempt = 0

    async def mock_async_task(inputs: TaskInput) -> TaskOutput:
        nonlocal task_attempt
        if task_attempt < 3:
            task_attempt += 1
            raise RuntimeError(f'task failure {task_attempt}')
        if inputs.query == 'What is 2+2?':
            return TaskOutput(answer='4')
        elif inputs.query == 'What is the capital of France?':
            return TaskOutput(answer='Paris')
        return TaskOutput(answer='Unknown')  # pragma: no cover

    evaluator_attempt = 0

    @dataclass
    class RetryEvaluator(Evaluator[TaskInput, TaskOutput, TaskMetadata]):
        def evaluate(self, ctx: EvaluatorContext[TaskInput, TaskOutput, TaskMetadata]):
            nonlocal evaluator_attempt
            if evaluator_attempt < 3:
                evaluator_attempt += 1
                raise RuntimeError(f'evaluator failure {evaluator_attempt}')
            if ctx.expected_output is None:  # pragma: no cover
                return {'result': 'no_expected_output'}
            return {
                'correct': ctx.output.answer == ctx.expected_output.answer,
                'confidence': ctx.output.confidence,
            }

    example_dataset.add_evaluator(RetryEvaluator())

    report = await example_dataset.evaluate(
        mock_async_task,
        retry_task=RetryConfig(stop=stop_after_attempt(3)),
        retry_evaluators=RetryConfig(stop=stop_after_attempt(3)),
    )

    assert task_attempt == 3
    assert evaluator_attempt == 3

    assert report is not None
    assert len(report.cases) == 2
    assert ReportCaseAdapter.dump_python(report.cases[0]) == snapshot(
        {
            'assertions': {
                'correct': {
                    'name': 'correct',
                    'reason': None,
                    'source': {'name': 'RetryEvaluator', 'arguments': None},
                    'value': True,
                    'evaluator_version': None,
                }
            },
            'attributes': {},
            'evaluator_failures': [],
            'expected_output': {'answer': '4', 'confidence': 1.0},
            'inputs': {'query': 'What is 2+2?'},
            'labels': {},
            'metadata': {'category': 'general', 'difficulty': 'easy'},
            'metrics': {},
            'name': 'case1',
            'output': {'answer': '4', 'confidence': 1.0},
            'scores': {
                'confidence': {
                    'name': 'confidence',
                    'reason': None,
                    'source': {'name': 'RetryEvaluator', 'arguments': None},
                    'value': 1.0,
                    'evaluator_version': None,
                }
            },
            'span_id': _any_span_id,
            'source_case_name': None,
            'task_duration': _any_duration,
            'total_duration': _any_duration,
            'trace_id': _any_trace_id,
        }
    )


async def test_evaluate_with_concurrency(
    example_dataset: Dataset[TaskInput, TaskOutput, TaskMetadata],
    simple_evaluator: type[Evaluator[TaskInput, TaskOutput, TaskMetadata]],
):
    """Test evaluating a dataset with concurrency limits."""
    example_dataset.add_evaluator(simple_evaluator())

    async def mock_task(inputs: TaskInput) -> TaskOutput:
        if inputs.query == 'What is 2+2?':
            return TaskOutput(answer='4')
        elif inputs.query == 'What is the capital of France?':
            return TaskOutput(answer='Paris')
        return TaskOutput(answer='Unknown')  # pragma: no cover

    report = await example_dataset.evaluate(mock_task, max_concurrency=1)

    assert report is not None
    assert len(report.cases) == 2
    assert ReportCaseAdapter.dump_python(report.cases[0]) == snapshot(
        {
            'assertions': {
                'correct': {
                    'name': 'correct',
                    'reason': None,
                    'source': {'name': 'SimpleEvaluator', 'arguments': None},
                    'value': True,
                    'evaluator_version': None,
                }
            },
            'attributes': {},
            'evaluator_failures': [],
            'expected_output': {'answer': '4', 'confidence': 1.0},
            'inputs': {'query': 'What is 2+2?'},
            'labels': {},
            'metadata': {'category': 'general', 'difficulty': 'easy'},
            'metrics': {},
            'name': 'case1',
            'output': {'answer': '4', 'confidence': 1.0},
            'scores': {
                'confidence': {
                    'name': 'confidence',
                    'reason': None,
                    'source': {'name': 'SimpleEvaluator', 'arguments': None},
                    'value': 1.0,
                    'evaluator_version': None,
                }
            },
            'span_id': _any_span_id,
            'source_case_name': None,
            'task_duration': _any_duration,
            'total_duration': _any_duration,
            'trace_id': _any_trace_id,
        }
    )


@pytest.mark.parametrize('max_concurrency', [0, -1])
async def test_evaluate_with_invalid_max_concurrency(
    example_dataset: Dataset[TaskInput, TaskOutput, TaskMetadata], max_concurrency: int
):
    async def mock_task(inputs: TaskInput) -> TaskOutput:  # pragma: no cover
        return TaskOutput(answer=inputs.query)

    with pytest.raises(ValueError, match=f'max_concurrency must be >= 1, got {max_concurrency}'):
        await example_dataset.evaluate(mock_task, max_concurrency=max_concurrency)


async def test_evaluate_with_failing_task(
    example_dataset: Dataset[TaskInput, TaskOutput, TaskMetadata],
    simple_evaluator: type[Evaluator[TaskInput, TaskOutput, TaskMetadata]],
):
    """Test evaluating a dataset with a failing task."""
    example_dataset.add_evaluator(simple_evaluator())

    async def failing_task(inputs: TaskInput) -> TaskOutput:
        if inputs.query == 'What is 2+2?':
            raise ValueError('Task error')
        return TaskOutput(answer='Paris')

    report = await example_dataset.evaluate(failing_task)
    assert report.cases == snapshot(
        [
            ReportCase(
                name='case2',
                inputs=TaskInput(query='What is the capital of France?'),
                metadata=TaskMetadata(difficulty='medium', category='geography'),
                expected_output=TaskOutput(answer='Paris', confidence=1.0),
                output=TaskOutput(answer='Paris', confidence=1.0),
                metrics={},
                attributes={},
                scores={
                    'confidence': EvaluationResult(
                        name='confidence', value=1.0, reason=None, source=simple_evaluator().as_spec()
                    )
                },
                labels={},
                assertions={
                    'correct': EvaluationResult(
                        name='correct', value=True, reason=None, source=simple_evaluator().as_spec()
                    )
                },
                task_duration=_any_duration,
                total_duration=_any_duration,
                trace_id=_any_trace_id,
                span_id=_any_span_id,
                evaluator_failures=[],
            )
        ]
    )
    assert report.failures == snapshot(
        [
            ReportCaseFailure(
                name='case1',
                inputs=TaskInput(query='What is 2+2?'),
                metadata=TaskMetadata(difficulty='easy', category='general'),
                expected_output=TaskOutput(answer='4', confidence=1.0),
                error_message='ValueError: Task error',
                error_stacktrace=IsStr(),
                trace_id=_any_trace_id,
                span_id=_any_span_id,
            )
        ]
    )


async def test_evaluate_with_failing_evaluator(example_dataset: Dataset[TaskInput, TaskOutput, TaskMetadata]):
    """Test evaluating a dataset with a failing evaluator."""

    class FailingEvaluator(Evaluator[TaskInput, TaskOutput, TaskMetadata]):
        def evaluate(self, ctx: EvaluatorContext[TaskInput, TaskOutput, TaskMetadata]):
            raise ValueError('Evaluator error')

    example_dataset.add_evaluator(FailingEvaluator())

    async def mock_task(inputs: TaskInput) -> TaskOutput:
        return TaskOutput(answer='4')

    report = await example_dataset.evaluate(mock_task)
    assert report.cases == snapshot(
        [
            ReportCase(
                name='case1',
                inputs=TaskInput(query='What is 2+2?'),
                metadata=TaskMetadata(difficulty='easy', category='general'),
                expected_output=TaskOutput(answer='4', confidence=1.0),
                output=TaskOutput(answer='4', confidence=1.0),
                metrics={},
                attributes={},
                scores={},
                labels={},
                assertions={},
                task_duration=_any_duration,
                total_duration=_any_duration,
                trace_id=_any_trace_id,
                span_id=_any_span_id,
                evaluator_failures=[
                    EvaluatorFailure(
                        name='FailingEvaluator',
                        error_message='ValueError: Evaluator error',
                        error_stacktrace=IsStr(),
                        source=FailingEvaluator().as_spec(),
                        error_type='ValueError',
                    )
                ],
            ),
            ReportCase(
                name='case2',
                inputs=TaskInput(query='What is the capital of France?'),
                metadata=TaskMetadata(difficulty='medium', category='geography'),
                expected_output=TaskOutput(answer='Paris', confidence=1.0),
                output=TaskOutput(answer='4', confidence=1.0),
                metrics={},
                attributes={},
                scores={},
                labels={},
                assertions={},
                task_duration=_any_duration,
                total_duration=_any_duration,
                trace_id=_any_trace_id,
                span_id=_any_span_id,
                evaluator_failures=[
                    EvaluatorFailure(
                        name='FailingEvaluator',
                        error_message='ValueError: Evaluator error',
                        error_stacktrace=IsStr(),
                        source=FailingEvaluator().as_spec(),
                        error_type='ValueError',
                    )
                ],
            ),
        ]
    )
    assert report.failures == snapshot([])


@needs_logfire
async def test_failing_evaluator_span_keeps_the_exception_message(capfire: CaptureLogfire):
    """`Dataset.evaluate` records a failing evaluator's exception message and stack trace on its `evaluator` span.

    Not a VCR test: it checks the telemetry this process emits, and no provider request is made for a cassette to record.
    """

    class QuotingEvaluator(Evaluator[str, str, None]):
        def evaluate(self, ctx: EvaluatorContext[str, str, None]) -> bool:
            raise ValueError(f'could not judge {ctx.inputs}')

    async def task(inputs: str) -> str:
        return 'output-sentinel'

    dataset = Dataset[str, str, None](
        name='content', cases=[Case(inputs='prompt-sentinel')], evaluators=[QuotingEvaluator()]
    )
    await dataset.evaluate(task, progress=False)

    assert [
        (attributes.get('exception.message'), 'exception.stacktrace' in attributes)
        for span in capfire.exporter.exported_spans
        if span.name == 'evaluator: {evaluator_name}'
        for event in span.events
        if event.name == 'exception'
        for attributes in [event.attributes or {}]
    ] == snapshot([('could not judge prompt-sentinel', True)])


async def test_increment_eval_metric(example_dataset: Dataset[TaskInput, TaskOutput, TaskMetadata]):
    """Test the increment_eval_metric function."""

    async def my_task(inputs: TaskInput) -> TaskOutput:
        for _ in inputs.query:
            increment_eval_metric('chars', 1)

        increment_eval_metric('phantom', 0)  # doesn't get created due to being zero

        set_eval_attribute('is_about_france', 'France' in inputs.query)
        return TaskOutput(answer=f'answer to {inputs.query}')

    report = await example_dataset.evaluate(my_task)
    assert report.cases == snapshot(
        [
            ReportCase(
                name='case1',
                inputs=TaskInput(query='What is 2+2?'),
                metadata=TaskMetadata(difficulty='easy', category='general'),
                expected_output=TaskOutput(answer='4', confidence=1.0),
                output=TaskOutput(answer='answer to What is 2+2?', confidence=1.0),
                metrics={'chars': 12},
                attributes={'is_about_france': False},
                scores={},
                labels={},
                assertions={},
                task_duration=_any_duration,
                total_duration=_any_duration,
                trace_id=_any_trace_id,
                span_id=_any_span_id,
            ),
            ReportCase(
                name='case2',
                inputs=TaskInput(query='What is the capital of France?'),
                metadata=TaskMetadata(difficulty='medium', category='geography'),
                expected_output=TaskOutput(answer='Paris', confidence=1.0),
                output=TaskOutput(answer='answer to What is the capital of France?', confidence=1.0),
                metrics={'chars': 30},
                attributes={'is_about_france': True},
                scores={},
                labels={},
                assertions={},
                task_duration=_any_duration,
                total_duration=_any_duration,
                trace_id=_any_trace_id,
                span_id=_any_span_id,
            ),
        ]
    )


async def test_repeated_name_outputs(example_dataset: Dataset[TaskInput, TaskOutput, TaskMetadata]):
    """Test the increment_eval_metric function."""

    async def my_task(inputs: TaskInput) -> TaskOutput:
        return TaskOutput(answer=f'answer to {inputs.query}')

    example_dataset.add_evaluator(MockEvaluator({'output': 'a'}))
    example_dataset.add_evaluator(MockEvaluator({'output': 'b'}))
    example_dataset.add_evaluator(MockEvaluator({'output': 'c'}))

    report = await example_dataset.evaluate(my_task)
    assert report.cases == snapshot(
        [
            ReportCase(
                name='case1',
                inputs=TaskInput(query='What is 2+2?'),
                metadata=TaskMetadata(difficulty='easy', category='general'),
                expected_output=TaskOutput(answer='4', confidence=1.0),
                output=TaskOutput(answer='answer to What is 2+2?', confidence=1.0),
                metrics={},
                attributes={},
                scores={},
                labels={
                    'output': EvaluationResult(
                        name='output', value='a', reason=None, source=MockEvaluator(output={'output': 'a'}).as_spec()
                    ),
                    'output_2': EvaluationResult(
                        name='output', value='b', reason=None, source=MockEvaluator(output={'output': 'b'}).as_spec()
                    ),
                    'output_3': EvaluationResult(
                        name='output', value='c', reason=None, source=MockEvaluator(output={'output': 'c'}).as_spec()
                    ),
                },
                assertions={},
                task_duration=_any_duration,
                total_duration=_any_duration,
                trace_id=_any_trace_id,
                span_id=_any_span_id,
            ),
            ReportCase(
                name='case2',
                inputs=TaskInput(query='What is the capital of France?'),
                metadata=TaskMetadata(difficulty='medium', category='geography'),
                expected_output=TaskOutput(answer='Paris', confidence=1.0),
                output=TaskOutput(answer='answer to What is the capital of France?', confidence=1.0),
                metrics={},
                attributes={},
                scores={},
                labels={
                    'output': EvaluationResult(
                        name='output', value='a', reason=None, source=MockEvaluator(output={'output': 'a'}).as_spec()
                    ),
                    'output_2': EvaluationResult(
                        name='output', value='b', reason=None, source=MockEvaluator(output={'output': 'b'}).as_spec()
                    ),
                    'output_3': EvaluationResult(
                        name='output', value='c', reason=None, source=MockEvaluator(output={'output': 'c'}).as_spec()
                    ),
                },
                assertions={},
                task_duration=_any_duration,
                total_duration=_any_duration,
                trace_id=_any_trace_id,
                span_id=_any_span_id,
            ),
        ]
    )


async def test_report_round_trip_serialization(example_dataset: Dataset[TaskInput, TaskOutput, TaskMetadata]):
    """Test the increment_eval_metric function."""

    async def my_task(inputs: TaskInput) -> TaskOutput:
        return TaskOutput(answer=f'answer to {inputs.query}')

    example_dataset.add_evaluator(MockEvaluator({'output': 'a'}))

    report = await example_dataset.evaluate(my_task)
    assert report == snapshot(
        EvaluationReport(
            name='my_task',
            cases=[
                ReportCase(
                    name='case1',
                    inputs=TaskInput(query='What is 2+2?'),
                    metadata=TaskMetadata(difficulty='easy', category='general'),
                    expected_output=TaskOutput(answer='4', confidence=1.0),
                    output=TaskOutput(answer='answer to What is 2+2?', confidence=1.0),
                    metrics={},
                    attributes={},
                    scores={},
                    labels={
                        'output': EvaluationResult(
                            name='output',
                            value='a',
                            reason=None,
                            source=EvaluatorSpec(name='MockEvaluator', arguments={'output': {'output': 'a'}}),
                        )
                    },
                    assertions={},
                    task_duration=_any_duration,
                    total_duration=_any_duration,
                    trace_id=_any_trace_id,
                    span_id=_any_span_id,
                ),
                ReportCase(
                    name='case2',
                    inputs=TaskInput(query='What is the capital of France?'),
                    metadata=TaskMetadata(difficulty='medium', category='geography'),
                    expected_output=TaskOutput(answer='Paris', confidence=1.0),
                    output=TaskOutput(answer='answer to What is the capital of France?', confidence=1.0),
                    metrics={},
                    attributes={},
                    scores={},
                    labels={
                        'output': EvaluationResult(
                            name='output',
                            value='a',
                            reason=None,
                            source=EvaluatorSpec(name='MockEvaluator', arguments={'output': {'output': 'a'}}),
                        )
                    },
                    assertions={},
                    task_duration=_any_duration,
                    total_duration=_any_duration,
                    trace_id=_any_trace_id,
                    span_id=_any_span_id,
                ),
            ],
            span_id=_any_span_id,
            trace_id=_any_trace_id,
            dataset_name='example',
        )
    )

    report_adapter = TypeAdapter(EvaluationReport[TaskInput, TaskOutput, TaskMetadata])
    assert report == report_adapter.validate_json(report_adapter.dump_json(report, indent=2))


@needs_logfire
async def test_genai_attribute_collection(example_dataset: Dataset[TaskInput, TaskOutput, TaskMetadata]):
    async def my_task(inputs: TaskInput) -> TaskOutput:
        with logfire.span(
            'my chat span',
            **{  # pyright: ignore[reportArgumentType]
                'gen_ai.operation.name': 'chat',
                'gen_ai.request.model': 'gpt-5-mini',
                'gen_ai.usage.input_tokens': 1,
                'gen_ai.usage.details.special_tokens': 2,
                'other_attribute': 3,
                'operation.cost': 1.23,
            },
        ):
            with logfire.span('some other span'):
                pass
        return TaskOutput(answer=f'answer to {inputs.query}')

    report = await example_dataset.evaluate(my_task)
    assert report.cases == snapshot(
        [
            ReportCase(
                name='case1',
                inputs=TaskInput(query='What is 2+2?'),
                metadata=TaskMetadata(difficulty='easy', category='general'),
                expected_output=TaskOutput(answer='4', confidence=1.0),
                output=TaskOutput(answer='answer to What is 2+2?', confidence=1.0),
                metrics={'cost': 1.23, 'requests': 1, 'input_tokens': 1, 'special_tokens': 2},
                attributes={},
                scores={},
                labels={},
                assertions={},
                task_duration=_any_duration,
                total_duration=_any_duration,
                trace_id=_any_trace_id,
                span_id=_any_span_id,
            ),
            ReportCase(
                name='case2',
                inputs=TaskInput(query='What is the capital of France?'),
                metadata=TaskMetadata(difficulty='medium', category='geography'),
                expected_output=TaskOutput(answer='Paris', confidence=1.0),
                output=TaskOutput(answer='answer to What is the capital of France?', confidence=1.0),
                metrics={'cost': 1.23, 'requests': 1, 'input_tokens': 1, 'special_tokens': 2},
                attributes={},
                scores={},
                labels={},
                assertions={},
                task_duration=_any_duration,
                total_duration=_any_duration,
                trace_id=_any_trace_id,
                span_id=_any_span_id,
            ),
        ]
    )


async def test_serialization_to_yaml(example_dataset: Dataset[TaskInput, TaskOutput, TaskMetadata], tmp_path: Path):
    """Test serializing a dataset to YAML."""
    yaml_path = tmp_path / 'test_cases.yaml'
    example_dataset.to_file(yaml_path)

    assert yaml_path.exists()

    # Test loading back
    loaded_dataset = Dataset[TaskInput, TaskOutput, TaskMetadata].from_file(yaml_path)
    assert len(loaded_dataset.cases) == 2
    assert loaded_dataset.name == 'example'
    assert loaded_dataset.cases[0].name == 'case1'
    assert loaded_dataset.cases[0].inputs.query == 'What is 2+2?'


async def test_serialization_to_yaml_preserves_unicode(tmp_path: Path):
    dataset = Dataset[TaskInput, TaskOutput](
        name='unicode',
        cases=[
            Case(
                inputs=TaskInput(query='Привет'),
                expected_output=TaskOutput(answer='Здравствуйте'),
            )
        ],
    )
    yaml_path = tmp_path / 'test_cases.yaml'

    dataset.to_file(yaml_path)

    content = yaml_path.read_text(encoding='utf-8')
    assert 'Привет' in content
    assert 'Здравствуйте' in content


async def test_deserializing_without_name(
    example_dataset: Dataset[TaskInput, TaskOutput, TaskMetadata], tmp_path: Path
):
    """Test serializing a dataset to YAML."""
    # Save the dataset
    yaml_path = tmp_path / 'test_cases.yaml'
    example_dataset.to_file(yaml_path)

    # Rewrite the file _without_ a name to test deserializing a name-less file
    obj = yaml.safe_load(yaml_path.read_text(encoding='utf-8'))
    obj.pop('name', None)
    yaml_path.write_text(yaml.dump(obj), encoding='utf-8')

    # Test loading results in the name coming from the filename stem
    loaded_dataset = Dataset[TaskInput, TaskOutput, TaskMetadata].from_file(yaml_path)
    assert loaded_dataset.name == 'test_cases'


async def test_serialization_to_json(example_dataset: Dataset[TaskInput, TaskOutput, TaskMetadata], tmp_path: Path):
    """Test serializing a dataset to JSON."""
    json_path = tmp_path / 'test_cases.json'
    example_dataset.to_file(json_path, fmt='json')  # purposely specify fmt, for coverage reasons

    assert json_path.exists()

    # Test loading back
    loaded_dataset = Dataset[TaskInput, TaskOutput, TaskMetadata].from_file(json_path)
    assert len(loaded_dataset.cases) == 2
    assert loaded_dataset.cases[0].name == 'case1'
    assert loaded_dataset.cases[0].inputs.query == 'What is 2+2?'

    raw = json.loads(json_path.read_text(encoding='utf-8'))
    schema = raw['$schema']
    assert isinstance(schema, str)
    assert (tmp_path / schema).exists()


def test_serialization_to_json_with_absolute_schema_path(
    example_dataset: Dataset[TaskInput, TaskOutput, TaskMetadata], tmp_path: Path
):
    json_path = tmp_path / 'test_cases.json'
    schema_path = tmp_path / 'test_cases_schema.json'

    example_dataset.to_file(json_path, schema_path=schema_path, fmt='json')

    raw = json.loads(json_path.read_text(encoding='utf-8'))
    assert raw['$schema'] == 'test_cases_schema.json'
    assert schema_path.exists()


def test_serializing_parts_with_discriminators(tmp_path: Path):
    class Foo(BaseModel):
        foo: str
        kind: Literal['foo'] = 'foo'

    class Bar(BaseModel):
        bar: str
        kind: Literal['bar'] = 'bar'

    items = [Foo(foo='foo'), Bar(bar='bar')]

    dataset = Dataset[list[Foo | Bar]](name='discriminators', cases=[Case(inputs=items)])
    yaml_path = tmp_path / 'test_cases.yaml'
    dataset.to_file(yaml_path)

    loaded_dataset = Dataset[list[Foo | Bar]].from_file(yaml_path)
    assert loaded_dataset == snapshot(
        Dataset(
            name='discriminators',
            cases=[
                Case(
                    name=None,
                    inputs=[
                        Foo(foo='foo'),
                        Bar(bar='bar'),
                    ],
                )
            ],
        )
    )


def test_serialization_errors(tmp_path: Path):
    with pytest.raises(ValueError) as exc_info:
        Dataset[TaskInput, TaskOutput, TaskMetadata].from_file(tmp_path / 'test_cases.abc')

    assert str(exc_info.value) == snapshot(
        "Could not infer format for filename 'test_cases.abc'. Use the `fmt` argument to specify the format."
    )


@pytest.fixture(
    params=[
        pytest.param((Dataset[None, str, str], Dataset[type(None), str, str], None, 'out', 'meta'), id='inputs'),
        pytest.param((Dataset[str, None, str], Dataset[str, type(None), str], 'in', None, 'meta'), id='output'),
        pytest.param((Dataset[str, str, None], Dataset[str, str, type(None)], 'in', 'out', None), id='metadata'),
    ]
    if imports_successful()
    else [],
)
def bare_none_dataset_case(request: pytest.FixtureRequest) -> BareNoneDatasetCase:
    return request.param


def test_to_file_roundtrip_bare_none_type_argument(
    tmp_path: Path,
    bare_none_dataset_case: BareNoneDatasetCase,
):
    """A dataset parametrized with a bare `None` type argument serializes exactly like the `NoneType` spelling."""
    dataset_type, none_type_dataset_type, inputs, expected_output, metadata = bare_none_dataset_case
    bare_none = dataset_type(
        name='test_cases',
        cases=[Case(name='case1', inputs=inputs, expected_output=expected_output, metadata=metadata)],
    )
    none_type_spelling = none_type_dataset_type(
        name='test_cases',
        cases=[Case(name='case1', inputs=inputs, expected_output=expected_output, metadata=metadata)],
    )

    bare_dir, none_type_dir = tmp_path / 'bare', tmp_path / 'none_type'
    bare_dir.mkdir()
    none_type_dir.mkdir()
    bare_none.to_file(bare_dir / 'test_cases.yaml')
    none_type_spelling.to_file(none_type_dir / 'test_cases.yaml')

    # The dataset file and its generated schema file must be byte-identical to the `NoneType` spelling's output.
    assert (bare_dir / 'test_cases.yaml').read_bytes() == (none_type_dir / 'test_cases.yaml').read_bytes()
    assert (bare_dir / 'test_cases_schema.json').read_bytes() == (none_type_dir / 'test_cases_schema.json').read_bytes()

    loaded = dataset_type.from_file(bare_dir / 'test_cases.yaml')
    assert loaded.cases[0].name == 'case1'
    assert loaded.cases[0].inputs == inputs
    assert loaded.cases[0].expected_output == expected_output
    assert loaded.cases[0].metadata == metadata


def test_from_file_schema_mismatch(tmp_path: Path):
    path = tmp_path / 'test_cases.yaml'
    path.write_text('cases: not-a-list\n')

    with pytest.raises(ValueError, match=r'test_cases\.yaml contains data that does not match the schema for Dataset'):
        Dataset[TaskInput, TaskOutput, TaskMetadata].from_file(path)


@pytest.mark.parametrize('fmt', ['json', 'yaml'])
def test_from_file_roundtrip_with_utf8_bom(tmp_path: Path, fmt: Literal['json', 'yaml']):
    """A dataset file re-saved with a UTF-8 byte order mark still loads."""
    dataset = Dataset[int, int, None](name='bom', cases=[Case(name='café ✓ 日本', inputs=1, expected_output=1)])
    path = tmp_path / f'bom.{fmt}'
    dataset.to_file(path)
    path.write_bytes(b'\xef\xbb\xbf' + path.read_bytes())

    assert Dataset[int, int, None].from_file(path) == dataset


@pytest.mark.parametrize('content', [b'\xef', b'\xef\xbb'])
def test_from_file_truncated_utf8_bom_raises(tmp_path: Path, content: bytes):
    """A file holding only part of a byte order mark is not valid UTF-8."""
    path = tmp_path / 'truncated.json'
    path.write_bytes(content)

    with pytest.raises(UnicodeDecodeError):
        Dataset[int, int, None].from_file(path)


async def test_from_text():
    """Test creating a dataset from text."""
    dataset_dict = {
        'name': 'my dataset',
        'cases': [
            {
                'name': '1',
                'inputs': {'query': 'What is the capital of Germany?'},
                'expected_output': {'answer': 'Berlin', 'confidence': 0.9},
                'metadata': {'difficulty': 'hard', 'category': 'geography'},
            },
            {
                'name': '2',
                'inputs': {'query': 'What is the capital of Germany?'},
                'expected_output': {'answer': 'Berlin', 'confidence': 0.9},
                'metadata': {'difficulty': 'hard', 'category': 'geography'},
                'evaluators': [{'LLMJudge': 'my rubric'}],
            },
        ],
        'evaluators': [{'LLMJudge': 'my rubric'}],
    }

    loaded_dataset = Dataset[TaskInput, TaskOutput, TaskMetadata].from_text(json.dumps(dataset_dict))
    assert loaded_dataset.name == 'my dataset'
    assert loaded_dataset.cases == snapshot(
        [
            Case(
                name='1',
                inputs=TaskInput(query='What is the capital of Germany?'),
                metadata=TaskMetadata(difficulty='hard', category='geography'),
                expected_output=TaskOutput(answer='Berlin', confidence=0.9),
                evaluators=(),
            ),
            Case(
                name='2',
                inputs=TaskInput(query='What is the capital of Germany?'),
                metadata=TaskMetadata(difficulty='hard', category='geography'),
                expected_output=TaskOutput(answer='Berlin', confidence=0.9),
                evaluators=(LLMJudge(rubric='my rubric'),),
            ),
        ]
    )
    assert loaded_dataset.evaluators == snapshot([LLMJudge(rubric='my rubric')])


async def test_from_text_failure():
    """Test creating a dataset from text."""
    dataset_dict = {
        'cases': [
            {
                'name': 'text_case',
                'inputs': {'query': 'What is the capital of Germany?'},
                'expected_output': {'answer': 'Berlin', 'confidence': 0.9},
                'metadata': {'difficulty': 'hard', 'category': 'geography'},
                'evaluators': ['NotAnEvaluator'],
            }
        ],
        'evaluators': ['NotAnEvaluator'],
    }
    with pytest.raises(ExceptionGroup) as exc_info:
        Dataset[TaskInput, TaskOutput, TaskMetadata].from_text(json.dumps(dataset_dict))
    assert exc_info.value == HasRepr(
        repr(
            ExceptionGroup(
                '2 error(s) loading evaluators from registry',
                [
                    ValueError(
                        "Evaluator 'NotAnEvaluator' is not in the provided `custom_evaluator_types`. Valid choices: ['Equals', 'EqualsExpected', 'Contains', 'IsInstance', 'MaxDuration', 'LLMJudge', 'StructuredJudge', 'HasMatchingSpan', 'ToolCorrectness', 'TrajectoryMatch', 'ArgumentCorrectness', 'MaxToolCalls', 'MaxModelRequests', 'GEval']. If you are trying to use a custom evaluator, you must include it in the `custom_evaluator_types` argument."
                    ),
                    ValueError(
                        "Evaluator 'NotAnEvaluator' is not in the provided `custom_evaluator_types`. Valid choices: ['Equals', 'EqualsExpected', 'Contains', 'IsInstance', 'MaxDuration', 'LLMJudge', 'StructuredJudge', 'HasMatchingSpan', 'ToolCorrectness', 'TrajectoryMatch', 'ArgumentCorrectness', 'MaxToolCalls', 'MaxModelRequests', 'GEval']. If you are trying to use a custom evaluator, you must include it in the `custom_evaluator_types` argument."
                    ),
                ],
            )
        )
    )

    dataset_dict = {
        'cases': [
            {
                'name': 'text_case',
                'inputs': {'query': 'What is the capital of Germany?'},
                'expected_output': {'answer': 'Berlin', 'confidence': 0.9},
                'metadata': {'difficulty': 'hard', 'category': 'geography'},
                'evaluators': ['LLMJudge'],
            }
        ],
        'evaluators': ['LLMJudge'],
    }
    with pytest.raises(ExceptionGroup) as exc_info:
        Dataset[TaskInput, TaskOutput, TaskMetadata].from_text(json.dumps(dataset_dict))
    assert exc_info.value == HasRepr(  # pragma: lax no cover
        repr(
            ExceptionGroup(
                '2 error(s) loading evaluators from registry',
                [
                    ValueError(
                        "Failed to instantiate evaluator 'LLMJudge' for dataset: LLMJudge.__init__() missing 1 required positional argument: 'rubric'"
                    ),
                    ValueError(
                        "Failed to instantiate evaluator 'LLMJudge' for case 'text_case': LLMJudge.__init__() missing 1 required positional argument: 'rubric'"
                    ),
                ],
            )
        )
    )


async def test_duplicate_evaluator_failure(example_dataset: Dataset[TaskInput, TaskOutput, TaskMetadata]):
    @dataclass
    class FirstEvaluator(Evaluator[TaskInput, TaskOutput, TaskMetadata]):
        def evaluate(self, ctx: EvaluatorContext[TaskInput, TaskOutput, TaskMetadata]):  # pragma: no cover
            return False

    @dataclass
    class SecondEvaluator(Evaluator[TaskInput, TaskOutput, TaskMetadata]):
        def evaluate(self, ctx: EvaluatorContext[TaskInput, TaskOutput, TaskMetadata]):  # pragma: no cover
            return False

    SecondEvaluator.__name__ = FirstEvaluator.__name__
    with pytest.raises(ValueError) as exc_info:
        Dataset[TaskInput, TaskOutput, TaskMetadata].from_dict(
            {'cases': []}, custom_evaluator_types=(FirstEvaluator, SecondEvaluator)
        )
    assert str(exc_info.value) == snapshot("Duplicate evaluator class name: 'FirstEvaluator'")


async def test_invalid_evaluator_output_type(example_dataset: Dataset[TaskInput, TaskOutput, TaskMetadata]):
    """Test that an invalid evaluator output type raises an error."""
    invalid_evaluator = Python(expression='...')
    example_dataset.add_evaluator(invalid_evaluator)

    async def mock_task(inputs: TaskInput) -> TaskOutput:
        return TaskOutput(answer='4')

    report = await example_dataset.evaluate(mock_task)
    assert report.cases == snapshot(
        [
            ReportCase(
                name='case1',
                inputs=TaskInput(query='What is 2+2?'),
                metadata=TaskMetadata(difficulty='easy', category='general'),
                expected_output=TaskOutput(answer='4', confidence=1.0),
                output=TaskOutput(answer='4', confidence=1.0),
                metrics={},
                attributes={},
                scores={},
                labels={},
                assertions={},
                task_duration=_any_duration,
                total_duration=_any_duration,
                trace_id=_any_trace_id,
                span_id=_any_span_id,
                evaluator_failures=[
                    EvaluatorFailure(
                        name='Python',
                        error_message='ValueError: '
                        "Python(expression='...').evaluate "
                        'returned a value '
                        'of an invalid '
                        'type: Ellipsis.',
                        error_stacktrace=IsStr(),
                        source=Python(expression='...').as_spec(),
                        error_type='ValueError',
                    )
                ],
            ),
            ReportCase(
                name='case2',
                inputs=TaskInput(query='What is the capital of France?'),
                metadata=TaskMetadata(difficulty='medium', category='geography'),
                expected_output=TaskOutput(answer='Paris', confidence=1.0),
                output=TaskOutput(answer='4', confidence=1.0),
                metrics={},
                attributes={},
                scores={},
                labels={},
                assertions={},
                task_duration=_any_duration,
                total_duration=_any_duration,
                trace_id=_any_trace_id,
                span_id=_any_span_id,
                evaluator_failures=[
                    EvaluatorFailure(
                        name='Python',
                        error_message='ValueError: '
                        "Python(expression='...').evaluate "
                        'returned a value '
                        'of an invalid '
                        'type: Ellipsis.',
                        error_stacktrace=IsStr(),
                        source=Python(expression='...').as_spec(),
                        error_type='ValueError',
                    )
                ],
            ),
        ]
    )
    assert report.failures == snapshot([])


async def test_dataset_evaluate_with_failing_task(example_dataset: Dataset[TaskInput, TaskOutput, TaskMetadata]):
    """Test evaluating a dataset with a failing task."""

    async def failing_task(inputs: TaskInput) -> TaskOutput:
        raise ValueError('Task failed')

    report = await example_dataset.evaluate(failing_task)
    assert report.cases == snapshot([])
    assert report.failures == snapshot(
        [
            ReportCaseFailure(
                name='case1',
                inputs=TaskInput(query='What is 2+2?'),
                metadata=TaskMetadata(difficulty='easy', category='general'),
                expected_output=TaskOutput(answer='4', confidence=1.0),
                error_message='ValueError: Task failed',
                error_stacktrace=IsStr(),
                trace_id=_any_trace_id,
                span_id=_any_span_id,
            ),
            ReportCaseFailure(
                name='case2',
                inputs=TaskInput(query='What is the capital of France?'),
                metadata=TaskMetadata(difficulty='medium', category='geography'),
                expected_output=TaskOutput(answer='Paris', confidence=1.0),
                error_message='ValueError: Task failed',
                error_stacktrace=IsStr(),
                trace_id=_any_trace_id,
                span_id=_any_span_id,
            ),
        ]
    )


async def test_dataset_evaluate_with_failing_evaluator(example_dataset: Dataset[TaskInput, TaskOutput, TaskMetadata]):
    """Test evaluating a dataset with a failing evaluator."""

    class FailingEvaluator(Evaluator[TaskInput, TaskOutput, TaskMetadata]):
        def evaluate(self, ctx: EvaluatorContext[TaskInput, TaskOutput, TaskMetadata]) -> bool:
            raise ValueError('Evaluator failed')

    example_dataset.add_evaluator(FailingEvaluator())

    async def task(inputs: TaskInput) -> TaskOutput:
        return TaskOutput(answer=inputs.query.upper())

    report = await example_dataset.evaluate(task)
    assert report.cases == snapshot(
        [
            ReportCase(
                name='case1',
                inputs=TaskInput(query='What is 2+2?'),
                metadata=TaskMetadata(difficulty='easy', category='general'),
                expected_output=TaskOutput(answer='4', confidence=1.0),
                output=TaskOutput(answer='WHAT IS 2+2?', confidence=1.0),
                metrics={},
                attributes={},
                scores={},
                labels={},
                assertions={},
                task_duration=_any_duration,
                total_duration=_any_duration,
                trace_id=_any_trace_id,
                span_id=_any_span_id,
                evaluator_failures=[
                    EvaluatorFailure(
                        name='FailingEvaluator',
                        error_message='ValueError: Evaluator failed',
                        error_stacktrace=IsStr(),
                        source=FailingEvaluator().as_spec(),
                        error_type='ValueError',
                    )
                ],
            ),
            ReportCase(
                name='case2',
                inputs=TaskInput(query='What is the capital of France?'),
                metadata=TaskMetadata(difficulty='medium', category='geography'),
                expected_output=TaskOutput(answer='Paris', confidence=1.0),
                output=TaskOutput(answer='WHAT IS THE CAPITAL OF FRANCE?', confidence=1.0),
                metrics={},
                attributes={},
                scores={},
                labels={},
                assertions={},
                task_duration=_any_duration,
                total_duration=_any_duration,
                trace_id=_any_trace_id,
                span_id=_any_span_id,
                evaluator_failures=[
                    EvaluatorFailure(
                        name='FailingEvaluator',
                        error_message='ValueError: Evaluator failed',
                        error_stacktrace=IsStr(),
                        source=FailingEvaluator().as_spec(),
                        error_type='ValueError',
                    )
                ],
            ),
        ]
    )
    assert report.failures == snapshot([])


async def test_dataset_evaluate_with_invalid_evaluator_result(
    example_dataset: Dataset[TaskInput, TaskOutput, TaskMetadata],
):
    """Test evaluating a dataset with an evaluator that returns an invalid result type."""

    @dataclass
    class MyObject:
        pass

    class InvalidEvaluator(Evaluator[TaskInput, TaskOutput, TaskMetadata]):
        def evaluate(self, ctx: EvaluatorContext[TaskInput, TaskOutput, TaskMetadata]) -> Any:
            return MyObject()  # Return an invalid type

    example_dataset.add_evaluator(InvalidEvaluator())

    async def task(inputs: TaskInput) -> TaskOutput:
        return TaskOutput(answer=inputs.query.upper())

    report = await example_dataset.evaluate(task)
    assert report.cases == snapshot(
        [
            ReportCase(
                name='case1',
                inputs=TaskInput(query='What is 2+2?'),
                metadata=TaskMetadata(difficulty='easy', category='general'),
                expected_output=TaskOutput(answer='4', confidence=1.0),
                output=TaskOutput(answer='WHAT IS 2+2?', confidence=1.0),
                metrics={},
                attributes={},
                scores={},
                labels={},
                assertions={},
                task_duration=_any_duration,
                total_duration=_any_duration,
                trace_id=_any_trace_id,
                span_id=_any_span_id,
                evaluator_failures=[
                    EvaluatorFailure(
                        name='InvalidEvaluator',
                        error_message='ValueError: '
                        'test_dataset_evaluate_with_invalid_evaluator_result.<locals>.InvalidEvaluator().evaluate '
                        'returned a value '
                        'of an invalid '
                        'type: '
                        'test_dataset_evaluate_with_invalid_evaluator_result.<locals>.MyObject().',
                        error_stacktrace=IsStr(),
                        source=InvalidEvaluator().as_spec(),
                        error_type='ValueError',
                    )
                ],
            ),
            ReportCase(
                name='case2',
                inputs=TaskInput(query='What is the capital of France?'),
                metadata=TaskMetadata(difficulty='medium', category='geography'),
                expected_output=TaskOutput(answer='Paris', confidence=1.0),
                output=TaskOutput(answer='WHAT IS THE CAPITAL OF FRANCE?', confidence=1.0),
                metrics={},
                attributes={},
                scores={},
                labels={},
                assertions={},
                task_duration=_any_duration,
                total_duration=_any_duration,
                trace_id=_any_trace_id,
                span_id=_any_span_id,
                evaluator_failures=[
                    EvaluatorFailure(
                        name='InvalidEvaluator',
                        error_message='ValueError: '
                        'test_dataset_evaluate_with_invalid_evaluator_result.<locals>.InvalidEvaluator().evaluate '
                        'returned a value '
                        'of an invalid '
                        'type: '
                        'test_dataset_evaluate_with_invalid_evaluator_result.<locals>.MyObject().',
                        error_stacktrace=IsStr(),
                        source=InvalidEvaluator().as_spec(),
                        error_type='ValueError',
                    )
                ],
            ),
        ]
    )
    assert report.failures == snapshot([])


@pytest.mark.parametrize(
    'output_factory',
    [
        pytest.param(lambda: math.nan, id='nan-scalar'),
        pytest.param(lambda: math.inf, id='inf-scalar'),
        pytest.param(lambda: -math.inf, id='negative-inf-scalar'),
        pytest.param(lambda: {'score': math.nan}, id='nan-mapping'),
        pytest.param(lambda: EvaluationReason(value=math.nan, reason='not finite'), id='nan-reason'),
        pytest.param(lambda: {'score': EvaluationReason(value=math.inf, reason='not finite')}, id='inf-mapped-reason'),
    ],
)
async def test_dataset_evaluate_with_non_finite_evaluator_result(
    example_dataset: Dataset[TaskInput, TaskOutput, TaskMetadata], output_factory: Callable[[], Any]
):
    """Non-finite evaluator scores should be reported as evaluator failures."""
    output = output_factory()

    class NonFiniteEvaluator(Evaluator[TaskInput, TaskOutput, TaskMetadata]):
        def evaluate(self, ctx: EvaluatorContext[TaskInput, TaskOutput, TaskMetadata]) -> Any:
            return output

    example_dataset.add_evaluator(NonFiniteEvaluator())

    async def task(inputs: TaskInput) -> TaskOutput:
        return TaskOutput(answer=inputs.query.upper())

    report = await example_dataset.evaluate(task)

    assert report.failures == []
    assert len(report.cases) == 2
    for case in report.cases:
        assert case.scores == {}
        assert len(case.evaluator_failures) == 1
        failure = case.evaluator_failures[0]
        assert failure.name == 'NonFiniteEvaluator'
        assert failure.error_type == 'ValueError'
        assert 'returned a value of an invalid type' in failure.error_message
        assert repr(output) in failure.error_message


async def test_nonfinite_metric_renders_in_report():
    """Non-finite metric values render in the report, and against a finite baseline show `old → new` with no diff text.

    A `nan` change has no direction, so it gets neither the increase nor the decrease style.
    """
    dataset = Dataset[str, str, None](
        name='non_finite',
        cases=[Case(name=name, inputs=name) for name in ('inf', '-inf', 'nan')],
    )

    async def baseline_task(inputs: str) -> str:
        increment_eval_metric('ratio', 1.5)
        return inputs

    async def task(inputs: str) -> str:
        increment_eval_metric('ratio', float(inputs))
        return inputs

    baseline = await dataset.evaluate(baseline_task)
    report = await dataset.evaluate(task)

    assert render_table(report.console_table(include_durations=False)) == snapshot("""\
 Evaluation Summary: task
┏━━━━━━━━━━┳━━━━━━━━━━━━━┓
┃ Case ID  ┃ Metrics     ┃
┡━━━━━━━━━━╇━━━━━━━━━━━━━┩
│ inf      │ ratio: inf  │
├──────────┼─────────────┤
│ -inf     │ ratio: -inf │
├──────────┼─────────────┤
│ nan      │ ratio: nan  │
├──────────┼─────────────┤
│ Averages │ ratio: nan  │
└──────────┴─────────────┘
""")
    diff_table = report.console_table(baseline=baseline, include_durations=False)
    assert isinstance(diff_table, Table)
    assert render_table(diff_table) == snapshot("""\
Evaluation Diff: baseline_task →
              task
┏━━━━━━━━━━┳━━━━━━━━━━━━━━━━━━━━┓
┃ Case ID  ┃ Metrics            ┃
┡━━━━━━━━━━╇━━━━━━━━━━━━━━━━━━━━┩
│ -inf     │ ratio: 1.50 → -inf │
├──────────┼────────────────────┤
│ inf      │ ratio: 1.50 → inf  │
├──────────┼────────────────────┤
│ nan      │ ratio: 1.50 → nan  │
├──────────┼────────────────────┤
│ Averages │ ratio: 1.50 → nan  │
└──────────┴────────────────────┘
""")
    assert list(diff_table.columns[1].cells) == snapshot(
        [
            '[bold]ratio[/]: [green]1.50 → -inf[/]',
            '[bold]ratio[/]: [red]1.50 → inf[/]',
            'ratio: 1.50 → nan',
            'ratio: 1.50 → nan',
        ]
    )


async def test_dataset_evaluate_with_custom_name(example_dataset: Dataset[TaskInput, TaskOutput, TaskMetadata]):
    """Test evaluating a dataset with a custom task name."""

    async def task(inputs: TaskInput) -> TaskOutput:
        return TaskOutput(answer=inputs.query.upper())

    report = await example_dataset.evaluate(task, task_name='custom_task')
    assert report.name == 'custom_task'


async def test_dataset_evaluate_with_sync_task(example_dataset: Dataset[TaskInput, TaskOutput, TaskMetadata]):
    """Test evaluating a dataset with a synchronous task."""

    def sync_task(inputs: TaskInput) -> TaskOutput:
        return TaskOutput(answer=inputs.query.upper())

    report = await example_dataset.evaluate(sync_task)
    assert report.name == 'sync_task'
    assert len(report.cases) == 2


async def test_evaluate_wrapped_partial_task_name():
    """A task wrapped with `@wraps` around a partial infers the underlying function's name."""

    def add(value: int, offset: int = 0) -> int:
        return value + offset

    @wraps(partial(add, offset=2))
    async def wrapped_task(value: int) -> int:
        return partial(add, offset=2)(value)

    dataset = Dataset(name='example', cases=[Case(name='case', inputs=3)])
    report = await dataset.evaluate(wrapped_task, progress=False)
    assert report.cases[0].output == 5
    assert report.name == 'add'


def test_evaluate_sync_wrapped_partial_task_name():
    """`evaluate_sync` infers the same underlying name for a `@wraps`-wrapped partial task."""

    def add(value: int, offset: int = 0) -> int:
        return value + offset

    @wraps(partial(add, offset=2))
    def wrapped_task(value: int) -> int:
        return partial(add, offset=2)(value)

    dataset = Dataset(name='example', cases=[Case(name='case', inputs=3)])
    report = dataset.evaluate_sync(wrapped_task, progress=False)
    assert report.cases[0].output == 5
    assert report.name == 'add'


@pytest.mark.parametrize('wrapper', ['partial', 'nested partial', 'wraps'])
def test_evaluate_sync_wrapped_callable_instance_task_name(wrapper: str):
    class Task:
        def __call__(self, value: int) -> int:
            return value + 2

    @wraps(Task())
    def decorated(value: int) -> int:
        return value + 2

    tasks: dict[str, Callable[[int], int]] = {
        'partial': partial(Task()),
        'nested partial': partial(partial(Task())),
        'wraps': decorated,
    }
    dataset = Dataset(name='example', cases=[Case(name='case', inputs=3)])
    report = dataset.evaluate_sync(tasks[wrapper], progress=False)
    assert report.cases[0].output == 5
    assert report.name == 'test_evaluate_sync_wrapped_callable_instance_task_name.<locals>.Task.__call__'

    # A given `task_name` still leaves the task to be named for the spans.
    report = dataset.evaluate_sync(tasks[wrapper], task_name='given', progress=False)
    assert report.name == 'given'
    assert report.cases[0].output == 5


async def test_dataset_evaluate_with_no_expected_output(example_dataset: Dataset[TaskInput, TaskOutput, TaskMetadata]):
    """Test evaluating a dataset with no expected output."""
    case = Case(
        name='no_output',
        inputs=TaskInput(query='hello'),
        metadata=TaskMetadata(difficulty='easy'),
    )
    dataset = Dataset(name='no_expected_output', cases=[case])

    async def task(inputs: TaskInput) -> TaskOutput:
        return TaskOutput(answer=inputs.query.upper())

    report = await dataset.evaluate(task)
    assert len(report.cases) == 1
    assert report.cases[0].name == 'no_output'


async def test_dataset_evaluate_with_no_metadata(example_dataset: Dataset[TaskInput, TaskOutput, TaskMetadata]):
    """Test evaluating a dataset with no metadata."""
    case = Case(
        name='no_metadata',
        inputs=TaskInput(query='hello'),
        expected_output=TaskOutput(answer='HELLO'),
    )
    dataset = Dataset(name='no_metadata', cases=[case])

    async def task(inputs: TaskInput) -> TaskOutput:
        return TaskOutput(answer=inputs.query.upper())

    report = await dataset.evaluate(task)
    assert len(report.cases) == 1
    assert report.cases[0].name == 'no_metadata'


async def test_dataset_evaluate_with_empty_cases(example_dataset: Dataset[TaskInput, TaskOutput, TaskMetadata]):
    """Test evaluating a dataset with no cases."""
    dataset = Dataset(name='empty_cases', cases=[])

    async def task(inputs: TaskInput) -> TaskOutput:  # pragma: no cover
        return TaskOutput(answer=inputs.query.upper())

    report = await dataset.evaluate(task)
    assert len(report.cases) == 0


async def test_dataset_evaluate_with_multiple_evaluators(example_dataset: Dataset[TaskInput, TaskOutput, TaskMetadata]):
    """Test evaluating a dataset with multiple evaluators."""

    class FirstEvaluator(Evaluator[TaskInput, TaskOutput, TaskMetadata]):
        def evaluate(self, ctx: EvaluatorContext[TaskInput, TaskOutput, TaskMetadata]) -> int:
            return len(ctx.output.answer)

    class SecondEvaluator(Evaluator[TaskInput, TaskOutput, TaskMetadata]):
        def evaluate(self, ctx: EvaluatorContext[TaskInput, TaskOutput, TaskMetadata]) -> int:
            return len(ctx.output.answer) + 1

    example_dataset.add_evaluator(FirstEvaluator())
    example_dataset.add_evaluator(SecondEvaluator())

    async def task(inputs: TaskInput) -> TaskOutput:
        return TaskOutput(answer=inputs.query.upper())

    report = await example_dataset.evaluate(task)
    assert len(report.cases) == 2
    assert len(report.cases[0].scores) == 2


async def test_failed_evaluator_keeps_its_name_reserved():
    """A same-named evaluator keeps its suffix when an earlier one fails on a case."""

    @dataclass
    class Judge(Evaluator[str, str, None]):
        rubric: str

        def evaluate(self, ctx: EvaluatorContext[str, str, None]) -> float:
            if ctx.inputs == f'{self.rubric} fails':
                raise RuntimeError('judge quota exhausted')
            return 0.0 if self.rubric == 'strict' else 1.0

    dataset = Dataset[str, str, None](
        name='same_name_failures',
        cases=[Case(name=inputs, inputs=inputs) for inputs in ('none fails', 'strict fails', 'lenient fails')],
        evaluators=[Judge(rubric='strict'), Judge(rubric='lenient')],
    )

    async def task(inputs: str) -> str:
        return inputs

    report = await dataset.evaluate(task)

    assert {
        case.name: {
            'scores': {name: result.value for name, result in case.scores.items()},
            'failures': [failure.name for failure in case.evaluator_failures],
        }
        for case in report.cases
    } == snapshot(
        {
            'none fails': {'scores': {'Judge': 0.0, 'Judge_2': 1.0}, 'failures': []},
            'strict fails': {'scores': {'Judge_2': 1.0}, 'failures': ['Judge']},
            'lenient fails': {'scores': {'Judge': 0.0}, 'failures': ['Judge']},
        }
    )
    averages = report.averages()
    assert averages is not None
    assert averages.scores == snapshot({'Judge': 0.0, 'Judge_2': 1.0})


def _llm_judge(rubric: str, *, score: OutputConfig | Literal[False] = False, assertion: bool = True) -> LLMJudge:
    """An `LLMJudge` whose judge model raises when the inputs say this rubric fails."""

    def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        prompt = messages[-1].parts[-1]
        assert isinstance(prompt, UserPromptPart)
        if f'{rubric} fails' in str(prompt.content):
            raise RuntimeError('judge quota exhausted')
        answer = {'reason': rubric, 'pass': True, 'score': 1.0}
        return ModelResponse(parts=[ToolCallPart(info.output_tools[0].name, answer)])

    return LLMJudge(
        rubric=rubric,
        model=FunctionModel(respond),
        score=score,
        assertion=OutputConfig() if assertion else False,
    )


async def _result_names(*evaluators: Evaluator[str, str, None]) -> dict[str | None, list[str]]:
    """Run a case with no failure, one where `first` fails and one where `second` fails; return each case's keys."""
    dataset = Dataset[str, str, None](
        name='same_name_failures',
        cases=[Case(name=inputs, inputs=inputs) for inputs in ('none fails', 'first fails', 'second fails')],
        evaluators=list(evaluators),
    )

    async def task(inputs: str) -> str:
        return inputs

    report = await dataset.evaluate(task)
    return {case.name: [*case.scores, *case.assertions, *case.labels] for case in report.cases}


@pytest.mark.parametrize(
    'first_has_score,second_has_score,expected',
    [
        pytest.param(
            True,
            False,
            snapshot(
                {
                    'none fails': ['LLMJudge_score', 'LLMJudge_pass', 'LLMJudge'],
                    'first fails': ['LLMJudge'],
                    'second fails': ['LLMJudge_score', 'LLMJudge_pass'],
                }
            ),
            id='first-has-two-results',
        ),
        pytest.param(
            True,
            True,
            snapshot(
                {
                    'none fails': ['LLMJudge_score', 'LLMJudge_score_2', 'LLMJudge_pass', 'LLMJudge_pass_2'],
                    'first fails': ['LLMJudge_score_2', 'LLMJudge_pass_2'],
                    'second fails': ['LLMJudge_score', 'LLMJudge_pass'],
                }
            ),
            id='both-have-two-results',
        ),
        pytest.param(
            False,
            False,
            snapshot(
                {
                    'none fails': ['LLMJudge', 'LLMJudge_2'],
                    'first fails': ['LLMJudge_2'],
                    'second fails': ['LLMJudge'],
                }
            ),
            id='both-default',
        ),
    ],
)
async def test_failed_llm_judge_holds_the_names_it_reports(
    first_has_score: bool,
    second_has_score: bool,
    expected: object,
):
    names = await _result_names(
        _llm_judge('first', score=OutputConfig() if first_has_score else False),
        _llm_judge('second', score=OutputConfig() if second_has_score else False),
    )

    assert names == expected


async def test_failed_llm_judge_holds_its_evaluation_name():
    """An `OutputConfig(evaluation_name=...)` is the name held, not the class name."""
    named = _llm_judge('first', score=OutputConfig(evaluation_name='quality'), assertion=False)
    second = _llm_judge('second', score=OutputConfig(evaluation_name='quality'), assertion=False)

    both = _llm_judge('first', score=OutputConfig(evaluation_name='quality'))
    both.assertion = OutputConfig(evaluation_name='quality')
    assert await _result_names(both, second) == snapshot(
        {'none fails': ['quality_2', 'quality'], 'first fails': ['quality_2'], 'second fails': ['quality']}
    )
    assert await _result_names(named, second) == snapshot(
        {
            'none fails': ['quality', 'quality_2'],
            'first fails': ['quality_2'],
            'second fails': ['quality'],
        }
    )


@pytest.mark.parametrize(
    'questions,expected',
    [
        pytest.param(
            'Is it polite?',
            snapshot(
                {
                    'none fails': ['StructuredJudge', 'StructuredJudge_2'],
                    'first fails': ['StructuredJudge_2'],
                    'second fails': ['StructuredJudge'],
                }
            ),
            id='question',
        ),
        pytest.param(
            {'polite': 'It is polite.', 'brief': 'It is brief.'},
            snapshot(
                {
                    'none fails': ['polite', 'brief', 'polite_2', 'brief_2'],
                    'first fails': ['polite_2', 'brief_2'],
                    'second fails': ['polite', 'brief'],
                }
            ),
            id='rubrics',
        ),
    ],
)
async def test_failed_structured_judge_holds_the_names_it_reports(questions: str | dict[str, str], expected: object):
    def judge(rubric: str) -> StructuredJudge:
        def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
            prompt = messages[-1].parts[-1]
            assert isinstance(prompt, UserPromptPart)
            if f'{rubric} fails' in str(prompt.content):
                raise RuntimeError('judge quota exhausted')
            answer = {'response': True} if isinstance(questions, str) else dict.fromkeys(questions, True)
            return ModelResponse(parts=[ToolCallPart(info.output_tools[0].name, answer)])

        return StructuredJudge(questions, model=FunctionModel(respond), include_input=False)

    assert await _result_names(judge('first'), judge('second')) == expected


class _NoteModel(BaseModel):
    note: str | None


class _NoteTypedDict(TypedDict):
    note: NotRequired[str]


@pytest.mark.parametrize(
    'questions,output_type,evaluation_name,answered,unanswered',
    [
        pytest.param(_NoteModel, bool, None, {'note': 'ok'}, {'note': None}, id='nullable-field'),
        pytest.param(_NoteTypedDict, bool, None, {'note': 'ok'}, {}, id='not-required-key'),
        pytest.param(
            'Is it polite?',
            bool | None,
            'note',
            {'response': True},
            {'response': None},
            id='nullable-question',
        ),
    ],
)
async def test_failed_structured_judge_holds_optional_fields(
    questions: str | type[object],
    output_type: type[object],
    evaluation_name: str | None,
    answered: dict[str, object],
    unanswered: dict[str, object],
):
    """A failed `StructuredJudge` holds every field it declares, including ones that can be `None`.

    Nothing at failure time says whether the judge would have answered `None`, so a later same-named result is
    named `note_2`, even though it is `note` when the judge succeeds and answers `None`.
    """

    def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        prompt = messages[-1].parts[-1]
        assert isinstance(prompt, UserPromptPart)
        if 'judge fails' in str(prompt.content):
            raise RuntimeError('judge quota exhausted')
        answer = unanswered if 'unanswered' in str(prompt.content) else answered
        # A nullable single question has one output tool per type, such as `final_result_None`.
        tool = next((t for t in info.output_tools if answer == {'response': None} and t.name.endswith('None')), None)
        return ModelResponse(parts=[ToolCallPart((tool or info.output_tools[0]).name, answer)])

    @dataclass
    class Later(Evaluator[str, str, None]):
        def evaluate(self, ctx: EvaluatorContext[str, str, None]) -> dict[str, str]:
            return {'note': 'later'}

    dataset = Dataset[str, str, None](
        name='optional_field_failures',
        cases=[Case(name=inputs, inputs=inputs) for inputs in ('answered', 'unanswered', 'judge fails')],
        evaluators=[
            StructuredJudge(
                questions, output_type=output_type, evaluation_name=evaluation_name, model=FunctionModel(respond)
            ),
            Later(),
        ],
    )

    async def task(inputs: str) -> str:
        return inputs

    report = await dataset.evaluate(task)

    assert {case.name: [*case.assertions, *case.labels] for case in report.cases} == snapshot(
        {
            'answered': ['note', 'note_2'],
            'unanswered': ['note'],
            'judge fails': ['note_2'],
        }
    )


async def test_unnamed_cases():
    dataset = Dataset[TaskInput, TaskOutput, TaskMetadata](
        name='unnamed_cases',
        cases=[
            Case(
                name=None,
                inputs=TaskInput(query='What is 1+1?'),
            ),
            Case(
                name='My Case',
                inputs=TaskInput(query='What is 2+2?'),
            ),
            Case(
                name=None,
                inputs=TaskInput(query='What is 1+2?'),
            ),
        ],
    )

    async def task(inputs: TaskInput) -> TaskOutput:
        return TaskOutput(answer='4')

    result = await dataset.evaluate(task)
    assert [case.name for case in dataset.cases] == [None, 'My Case', None]
    assert [case.name for case in result.cases] == ['Case 1', 'My Case', 'Case 3']


def test_add_case_unnamed():
    """`add_case` makes no model request, so there is nothing to record."""
    dataset = Dataset[TaskInput, TaskOutput, TaskMetadata](
        name='unnamed_cases',
        cases=[Case(inputs=TaskInput(query='What is 1+1?'))],
    )

    dataset.add_case(inputs=TaskInput(query='What is 2+2?'))
    dataset.add_case(inputs=TaskInput(query='What is 1+2?'))

    assert [case.name for case in dataset.cases] == [None, None, None]


async def test_duplicate_case_names():
    with pytest.raises(ValueError) as exc_info:
        Dataset[TaskInput, TaskOutput, TaskMetadata](
            name='duplicate_test',
            cases=[
                Case(
                    name='My Case',
                    inputs=TaskInput(query='What is 1+1?'),
                ),
                Case(
                    name='My Case',
                    inputs=TaskInput(query='What is 2+2?'),
                ),
            ],
        )
    assert str(exc_info.value) == "Duplicate case name: 'My Case'"

    dataset = Dataset[TaskInput, TaskOutput, TaskMetadata](
        name='duplicate_test',
        cases=[
            Case(
                name='My Case',
                inputs=TaskInput(query='What is 1+1?'),
            ),
        ],
    )
    dataset.add_case(
        name='My Other Case',
        inputs=TaskInput(query='What is 2+2?'),
    )

    with pytest.raises(ValueError) as exc_info:
        dataset.add_case(
            name='My Case',
            inputs=TaskInput(query='What is 1+2?'),
        )
    assert str(exc_info.value) == "Duplicate case name: 'My Case'"


def test_add_invalid_evaluator():
    class NotAnEvaluator:
        pass

    class SimpleEvaluator(Evaluator[TaskInput, TaskOutput, TaskMetadata]):
        def evaluate(self, ctx: EvaluatorContext[TaskInput, TaskOutput, TaskMetadata]):  # pragma: no cover
            return False

    dataset = Dataset[TaskInput, TaskOutput, TaskMetadata](name='invalid_evaluator', cases=[])

    with pytest.raises(ValueError) as exc_info:
        dataset.model_json_schema_with_evaluators((NotAnEvaluator,))  # pyright: ignore[reportArgumentType]
    assert str(exc_info.value).startswith('All custom evaluator classes must be subclasses of Evaluator')

    with pytest.raises(ValueError) as exc_info:
        dataset.model_json_schema_with_evaluators((SimpleEvaluator,))
    assert str(exc_info.value).startswith('All custom evaluator classes must be decorated with `@dataclass`')


def test_evaluator_schema_with_type_checking_only_hint():
    """A parameter whose hint resolves only under `TYPE_CHECKING` is left out of the schema.

    Schema generation makes no model request, so there is nothing to record.
    """

    @dataclass
    class PricedEvaluator(Evaluator[TaskInput, TaskOutput, TaskMetadata]):
        threshold: int = 1
        rate: Decimal | None = None

        def evaluate(self, ctx: EvaluatorContext[TaskInput, TaskOutput, TaskMetadata]) -> bool:  # pragma: no cover
            return True

    schema = Dataset[TaskInput, TaskOutput, TaskMetadata].model_json_schema_with_evaluators([PricedEvaluator])
    assert {key: schema['$defs'][key] for key in schema['$defs'] if key.endswith('_PricedEvaluator')} == snapshot(
        {
            'short_spec_PricedEvaluator': {
                'additionalProperties': False,
                'properties': {'PricedEvaluator': {'title': 'Pricedevaluator', 'type': 'integer'}},
                'required': ['PricedEvaluator'],
                'title': 'short_spec_PricedEvaluator',
                'type': 'object',
            },
            'spec_PricedEvaluator': {
                'additionalProperties': False,
                'properties': {'PricedEvaluator': {'$ref': '#/$defs/spec_params_PricedEvaluator'}},
                'required': ['PricedEvaluator'],
                'title': 'spec_PricedEvaluator',
                'type': 'object',
            },
            'spec_params_PricedEvaluator': {
                'additionalProperties': False,
                'properties': {'threshold': {'title': 'Threshold', 'type': 'integer'}},
                'title': 'spec_params_PricedEvaluator',
                'type': 'object',
            },
        }
    )


def test_evaluator_schema_with_type_checking_only_hint_and_hand_written_init():
    """An evaluator whose `__init__` `@dataclass` didn't generate has its hints resolved together, which raises here.

    Its `__init__` may take parameters its signature doesn't show. Schema generation makes no model request, so there is
    nothing to record.
    """

    @dataclass(init=False)
    class PricedHandInitEvaluator(Evaluator[TaskInput, TaskOutput, TaskMetadata]):
        threshold: int = 1
        rate: Decimal | None = None

        def __init__(self, threshold: int = 1, rate: Decimal | None = None) -> None: ...  # pragma: no cover

        def evaluate(self, ctx: EvaluatorContext[TaskInput, TaskOutput, TaskMetadata]) -> bool:  # pragma: no cover
            return True

    with pytest.raises(NameError, match="name 'Decimal' is not defined"):
        Dataset[TaskInput, TaskOutput, TaskMetadata].model_json_schema_with_evaluators([PricedHandInitEvaluator])


def test_evaluator_schema_with_type_checking_only_hint_and_no_spec_form():
    """An evaluator with a required `Callable` and a hint that doesn't resolve gets no spec form, and the schema builds.

    Schema generation makes no model request, so there is nothing to record.
    """

    @dataclass
    class PricedHookEvaluator(Evaluator[TaskInput, TaskOutput, TaskMetadata]):
        hook: Callable[[], None]
        rate: Decimal | None = None

        def evaluate(self, ctx: EvaluatorContext[TaskInput, TaskOutput, TaskMetadata]) -> bool:  # pragma: no cover
            return True

    schema = Dataset[TaskInput, TaskOutput, TaskMetadata].model_json_schema_with_evaluators([PricedHookEvaluator])
    assert [key for key in schema['$defs'] if key.endswith('_PricedHookEvaluator')] == []


def test_evaluator_schema_with_type_checking_only_hint_before_other_parameter():
    """An evaluator whose first parameter's hint doesn't resolve publishes the keyword form for the rest, not a short form.

    The short form's positional value would load into the left-out parameter. Schema generation makes no model request,
    so there is nothing to record.
    """

    @dataclass
    class ScaleEvaluator(Evaluator[TaskInput, TaskOutput, TaskMetadata]):
        rate: Decimal | None = None
        n: int = 0

        def evaluate(self, ctx: EvaluatorContext[TaskInput, TaskOutput, TaskMetadata]) -> bool:  # pragma: no cover
            return True

    schema = Dataset[TaskInput, TaskOutput, TaskMetadata].model_json_schema_with_evaluators([ScaleEvaluator])
    assert sorted(key for key in schema['$defs'] if key.endswith('_ScaleEvaluator')) == snapshot(
        ['spec_ScaleEvaluator', 'spec_params_ScaleEvaluator']
    )
    assert list(schema['$defs']['spec_params_ScaleEvaluator']['properties']) == ['n']
    doc = {'name': 'scaled', 'cases': [], 'evaluators': [{'ScaleEvaluator': {'n': 5}}]}
    [evaluator] = (
        Dataset[TaskInput, TaskOutput, TaskMetadata].from_dict(doc, custom_evaluator_types=[ScaleEvaluator]).evaluators
    )
    assert evaluator == ScaleEvaluator(n=5)


def test_evaluator_schema_with_type_checking_only_hint_short_and_keyword_forms():
    """An evaluator on the per-parameter path gets a short form only for its first parameter, and a keyword form.

    `Scored`'s short form would load into `scorer`, which has no JSON form. Schema generation makes no model request, so
    there is nothing to record.
    """

    def score(output: str) -> float:  # pragma: no cover
        return 0.0

    @dataclass
    class Scored(Evaluator[TaskInput, TaskOutput, TaskMetadata]):
        scorer: Callable[[str], float] = score
        n: int = 0
        rate: Decimal | None = None

        def evaluate(self, ctx: EvaluatorContext[TaskInput, TaskOutput, TaskMetadata]) -> bool:  # pragma: no cover
            return True

    schema = Dataset[TaskInput, TaskOutput, TaskMetadata].model_json_schema_with_evaluators([Scored])
    assert sorted(key for key in schema['$defs'] if key.endswith('_Scored')) == snapshot(
        ['spec_Scored', 'spec_params_Scored']
    )
    assert list(schema['$defs']['spec_params_Scored']['properties']) == ['n']


def test_evaluator_schema_with_type_checking_only_hint_and_self_and_cls_fields():
    """Fields named `self` and `cls` are spec parameters like any other when the hints are resolved one at a time.

    Schema generation makes no model request, so there is nothing to record.
    """

    @dataclass
    class EvSelf(Evaluator[TaskInput, TaskOutput, TaskMetadata]):
        self: int
        rate: Decimal | None = None

        def evaluate(self, ctx: EvaluatorContext[TaskInput, TaskOutput, TaskMetadata]) -> bool:  # pragma: no cover
            return True

    @dataclass
    class EvCls(Evaluator[TaskInput, TaskOutput, TaskMetadata]):
        cls: int
        rate: Decimal | None = None

        def evaluate(self, ctx: EvaluatorContext[TaskInput, TaskOutput, TaskMetadata]) -> bool:  # pragma: no cover
            return True

    schema = Dataset[TaskInput, TaskOutput, TaskMetadata].model_json_schema_with_evaluators([EvSelf, EvCls])
    assert {name: list(schema['$defs'][f'spec_params_{name}']['properties']) for name in ('EvSelf', 'EvCls')} == (
        snapshot({'EvSelf': ['self'], 'EvCls': ['cls']})
    )
    doc = {'name': 'fields', 'cases': [], 'evaluators': [{'EvSelf': 5}, {'EvSelf': {'self': 5}}, {'EvCls': {'cls': 5}}]}
    evaluators = (
        Dataset[TaskInput, TaskOutput, TaskMetadata].from_dict(doc, custom_evaluator_types=[EvSelf, EvCls]).evaluators
    )
    assert evaluators == [EvSelf(self=5), EvSelf(self=5), EvCls(cls=5)]


def test_import_generate_dataset():
    # This function is tough to test in an interesting way outside an example...
    # This at least ensures importing it doesn't fail.
    # TODO: Add an "example" that actually makes use of this functionality
    from pydantic_evals.generation import generate_dataset

    assert generate_dataset


async def test_generate_dataset_bare_none_type_argument_completes(
    bare_none_dataset_case: BareNoneDatasetCase,
):
    """`generate_dataset` completes for a dataset type parametrized with a bare `None` type argument."""
    dataset_type, _, inputs, expected_output, metadata = bare_none_dataset_case
    dataset = await generate_dataset(
        dataset_type=dataset_type,
        model=TestModel(
            custom_output_text=json.dumps(
                {'cases': [{'inputs': inputs, 'expected_output': expected_output, 'metadata': metadata}]}
            )
        ),
        n_examples=1,
    )
    assert len(dataset.cases) == 1
    assert dataset.cases[0].inputs == inputs
    assert dataset.cases[0].expected_output == expected_output
    assert dataset.cases[0].metadata == metadata


@needs_logfire
def test_evaluate_non_serializable_inputs():
    @dataclass
    class MyInputs:
        output_type: type[str] | type[int]

    my_dataset = Dataset[MyInputs, Any, Any](
        name='non_serializable',
        cases=[
            Case(
                name='str',
                inputs=MyInputs(output_type=str),
                expected_output='abc',
            ),
            Case(
                name='int',
                inputs=MyInputs(output_type=int),
                expected_output=123,
            ),
        ],
    )

    async def my_task(my_inputs: MyInputs) -> int | str:
        if issubclass(my_inputs.output_type, str):
            return my_inputs.output_type('abc')
        else:
            return my_inputs.output_type(123)

    report = my_dataset.evaluate_sync(task=my_task)
    assert [c.inputs for c in report.cases] == snapshot([MyInputs(output_type=str), MyInputs(output_type=int)])

    table = report.console_table(include_input=True)
    assert render_table(table) == snapshot("""\
                                        Evaluation Summary: my_task
┏━━━━━━━━━━┳━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━┳━━━━━━━━━━┓
┃ Case ID  ┃ Inputs                                                                             ┃ Duration ┃
┡━━━━━━━━━━╇━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━╇━━━━━━━━━━┩
│ str      │ test_evaluate_non_serializable_inputs.<locals>.MyInputs(output_type=<class 'str'>) │     1.0s │
├──────────┼────────────────────────────────────────────────────────────────────────────────────┼──────────┤
│ int      │ test_evaluate_non_serializable_inputs.<locals>.MyInputs(output_type=<class 'int'>) │     1.0s │
├──────────┼────────────────────────────────────────────────────────────────────────────────────┼──────────┤
│ Averages │                                                                                    │     1.0s │
└──────────┴────────────────────────────────────────────────────────────────────────────────────┴──────────┘
""")


@needs_logfire
async def test_evaluate_async_logfire(
    example_dataset: Dataset[TaskInput, TaskOutput, TaskMetadata],
    simple_evaluator: type[Evaluator[TaskInput, TaskOutput, TaskMetadata]],
    capfire: CaptureLogfire,
):  # pragma: lax no cover
    """Test evaluating a dataset."""
    example_dataset.add_evaluator(simple_evaluator())

    async def mock_async_task(inputs: TaskInput) -> TaskOutput:
        if inputs.query == 'What is 2+2?':
            return TaskOutput(answer='4')
        elif inputs.query == 'What is the capital of France?':
            return TaskOutput(answer='Paris')
        return TaskOutput(answer='Unknown')  # pragma: no cover

    await example_dataset.evaluate(mock_async_task, metadata={'key': 'value'})

    spans = capfire.exporter.exported_spans_as_dict(parse_json_attributes=True)
    spans.sort(key=lambda s: s['start_time'])

    for span in spans:
        # These may or may not be present and may have weird values due to things running in async
        span['attributes'].pop('code.filepath', None)
        span['attributes'].pop('code.function', None)
        span['attributes'].pop('code.lineno', None)

    assert [(span['name'], span['attributes']) for span in spans] == snapshot(
        [
            (
                'evaluate {name}',
                {
                    'assertion_pass_rate': 1.0,
                    'dataset_name': 'example',
                    'gen_ai.operation.name': 'experiment',
                    'logfire.json_schema': {
                        'properties': {
                            'assertion_pass_rate': {},
                            'dataset_name': {},
                            'gen_ai.operation.name': {},
                            'n_cases': {},
                            'name': {},
                            'metadata': {'type': 'object'},
                            'test.suite.name': {},
                            'logfire.experiment.metadata': {
                                'type': 'object',
                                'properties': {
                                    'averages': {
                                        'type': 'object',
                                        'title': 'ReportCaseAggregate',
                                        'x-python-datatype': 'PydanticModel',
                                    }
                                },
                            },
                            'task_name': {},
                        },
                        'type': 'object',
                    },
                    'logfire.msg': 'evaluate mock_async_task',
                    'metadata': {'key': 'value'},
                    'test.suite.name': 'example',
                    'logfire.msg_template': 'evaluate {name}',
                    'logfire.span_type': 'span',
                    'n_cases': 2,
                    'logfire.experiment.metadata': {
                        'n_cases': 2,
                        'metadata': {'key': 'value'},
                        'averages': {
                            'name': 'Averages',
                            'scores': {'confidence': 1.0},
                            'labels': {},
                            'metrics': {},
                            'assertions': 1.0,
                            'task_duration': _any_duration,
                            'total_duration': _any_duration,
                        },
                    },
                    'name': 'mock_async_task',
                    'task_name': 'mock_async_task',
                },
            ),
            (
                'case: {case_name}',
                {
                    'task_name': 'mock_async_task',
                    'case_name': 'case1',
                    'inputs': {'query': 'What is 2+2?'},
                    'metadata': {'difficulty': 'easy', 'category': 'general'},
                    'expected_output': {'answer': '4', 'confidence': 1.0},
                    'logfire.msg_template': 'case: {case_name}',
                    'logfire.msg': 'case: case1',
                    'logfire.span_type': 'span',
                    'test.case.name': 'case1',
                    'output': {'answer': '4', 'confidence': 1.0},
                    'task_duration': _any_duration,
                    'metrics': {},
                    'attributes': {},
                    'assertions': {
                        'correct': {
                            'name': 'correct',
                            'value': True,
                            'reason': None,
                            'source': {'name': 'SimpleEvaluator', 'arguments': None},
                            'evaluator_version': None,
                        }
                    },
                    'scores': {
                        'confidence': {
                            'name': 'confidence',
                            'value': 1.0,
                            'reason': None,
                            'source': {'name': 'SimpleEvaluator', 'arguments': None},
                            'evaluator_version': None,
                        }
                    },
                    'labels': {},
                    'logfire.json_schema': {
                        'type': 'object',
                        'properties': {
                            'task_name': {},
                            'case_name': {},
                            'inputs': {'type': 'object', 'title': 'TaskInput', 'x-python-datatype': 'PydanticModel'},
                            'metadata': {
                                'type': 'object',
                                'title': 'TaskMetadata',
                                'x-python-datatype': 'PydanticModel',
                            },
                            'expected_output': {
                                'type': 'object',
                                'title': 'TaskOutput',
                                'x-python-datatype': 'PydanticModel',
                            },
                            'test.case.name': {},
                            'output': {'type': 'object', 'title': 'TaskOutput', 'x-python-datatype': 'PydanticModel'},
                            'task_duration': {},
                            'metrics': {'type': 'object'},
                            'attributes': {'type': 'object'},
                            'assertions': {'type': 'object'},
                            'scores': {'type': 'object'},
                            'labels': {'type': 'object'},
                        },
                    },
                },
            ),
            (
                'execute {task}',
                {
                    'task': 'mock_async_task',
                    'logfire.msg_template': 'execute {task}',
                    'logfire.msg': 'execute mock_async_task',
                    'logfire.json_schema': {'type': 'object', 'properties': {'task': {}}},
                    'logfire.span_type': 'span',
                },
            ),
            (
                'case: {case_name}',
                {
                    'task_name': 'mock_async_task',
                    'case_name': 'case2',
                    'inputs': {'query': 'What is the capital of France?'},
                    'metadata': {'difficulty': 'medium', 'category': 'geography'},
                    'expected_output': {'answer': 'Paris', 'confidence': 1.0},
                    'logfire.msg_template': 'case: {case_name}',
                    'logfire.msg': 'case: case2',
                    'logfire.span_type': 'span',
                    'test.case.name': 'case2',
                    'output': {'answer': 'Paris', 'confidence': 1.0},
                    'task_duration': _any_duration,
                    'metrics': {},
                    'attributes': {},
                    'assertions': {
                        'correct': {
                            'name': 'correct',
                            'value': True,
                            'reason': None,
                            'source': {'name': 'SimpleEvaluator', 'arguments': None},
                            'evaluator_version': None,
                        }
                    },
                    'scores': {
                        'confidence': {
                            'name': 'confidence',
                            'value': 1.0,
                            'reason': None,
                            'source': {'name': 'SimpleEvaluator', 'arguments': None},
                            'evaluator_version': None,
                        }
                    },
                    'labels': {},
                    'logfire.json_schema': {
                        'type': 'object',
                        'properties': {
                            'task_name': {},
                            'case_name': {},
                            'inputs': {'type': 'object', 'title': 'TaskInput', 'x-python-datatype': 'PydanticModel'},
                            'metadata': {
                                'type': 'object',
                                'title': 'TaskMetadata',
                                'x-python-datatype': 'PydanticModel',
                            },
                            'expected_output': {
                                'type': 'object',
                                'title': 'TaskOutput',
                                'x-python-datatype': 'PydanticModel',
                            },
                            'test.case.name': {},
                            'output': {'type': 'object', 'title': 'TaskOutput', 'x-python-datatype': 'PydanticModel'},
                            'task_duration': {},
                            'metrics': {'type': 'object'},
                            'attributes': {'type': 'object'},
                            'assertions': {'type': 'object'},
                            'scores': {'type': 'object'},
                            'labels': {'type': 'object'},
                        },
                    },
                },
            ),
            (
                'execute {task}',
                {
                    'task': 'mock_async_task',
                    'logfire.msg_template': 'execute {task}',
                    'logfire.msg': 'execute mock_async_task',
                    'logfire.json_schema': {'type': 'object', 'properties': {'task': {}}},
                    'logfire.span_type': 'span',
                },
            ),
            (
                'evaluator: {evaluator_name}',
                {
                    'evaluator_name': 'SimpleEvaluator',
                    'logfire.msg_template': 'Calling evaluator: {evaluator_name}',
                    'logfire.msg': 'Calling evaluator: SimpleEvaluator',
                    'logfire.json_schema': {
                        'type': 'object',
                        'properties': {'evaluator_name': {}},
                    },
                    'logfire.span_type': 'span',
                },
            ),
            (
                'evaluator: {evaluator_name}',
                {
                    'evaluator_name': 'SimpleEvaluator',
                    'logfire.msg_template': 'Calling evaluator: {evaluator_name}',
                    'logfire.msg': 'Calling evaluator: SimpleEvaluator',
                    'logfire.json_schema': {
                        'type': 'object',
                        'properties': {'evaluator_name': {}},
                    },
                    'logfire.span_type': 'span',
                },
            ),
        ]
    )


async def test_evaluate_with_experiment_metadata(example_dataset: Dataset[TaskInput, TaskOutput, TaskMetadata]):
    """Test that experiment metadata passed to evaluate() appears in the report."""

    async def task(inputs: TaskInput) -> TaskOutput:
        return TaskOutput(answer=inputs.query.upper())

    # Pass experiment metadata to evaluate()
    experiment_metadata = {
        'model': 'gpt-4o',
        'prompt_version': 'v2.1',
        'temperature': 0.7,
        'max_tokens': 1000,
    }

    report = await example_dataset.evaluate(task, metadata=experiment_metadata)

    # Verify that the report contains the experiment metadata
    assert report.experiment_metadata == experiment_metadata


# --- Report evaluator serialization/deserialization tests ---


async def test_serialization_to_yaml_with_report_evaluators(tmp_path: Path):
    """Round-trip through YAML with built-in report evaluators."""
    from pydantic_evals.evaluators import ConfusionMatrixEvaluator

    dataset = Dataset[TaskInput, TaskOutput, TaskMetadata](
        name='with_report_evals',
        cases=[
            Case(
                name='case1',
                inputs=TaskInput(query='test'),
                expected_output=TaskOutput(answer='result'),
            ),
        ],
        report_evaluators=[ConfusionMatrixEvaluator()],
    )

    yaml_path = tmp_path / 'test_report_eval.yaml'
    dataset.to_file(yaml_path)

    loaded = Dataset[TaskInput, TaskOutput, TaskMetadata].from_file(yaml_path)
    assert len(loaded.report_evaluators) == 1
    assert isinstance(loaded.report_evaluators[0], ConfusionMatrixEvaluator)
    assert loaded.name == 'with_report_evals'


async def test_serialization_to_json_with_report_evaluators(tmp_path: Path):
    """Round-trip through JSON with built-in report evaluators."""
    from pydantic_evals.evaluators import ConfusionMatrixEvaluator, PrecisionRecallEvaluator

    dataset = Dataset[TaskInput, TaskOutput, TaskMetadata](
        name='json_report_evals',
        cases=[
            Case(
                name='case1',
                inputs=TaskInput(query='test'),
                expected_output=TaskOutput(answer='result'),
            ),
        ],
        report_evaluators=[
            ConfusionMatrixEvaluator(),
            PrecisionRecallEvaluator(score_key='confidence', positive_from='assertions', positive_key='is_correct'),
        ],
    )

    json_path = tmp_path / 'test_report_eval.json'
    dataset.to_file(json_path)

    loaded = Dataset[TaskInput, TaskOutput, TaskMetadata].from_file(json_path)
    assert len(loaded.report_evaluators) == 2
    assert isinstance(loaded.report_evaluators[0], ConfusionMatrixEvaluator)
    assert isinstance(loaded.report_evaluators[1], PrecisionRecallEvaluator)
    assert loaded.report_evaluators[1].score_key == 'confidence'
    assert loaded.report_evaluators[1].positive_key == 'is_correct'


async def test_from_text_with_report_evaluators():
    """Deserialize report_evaluators from YAML text."""
    from pydantic_evals.evaluators import ConfusionMatrixEvaluator

    yaml_text = """\
name: report_evaluators_test
cases:
  - name: c1
    inputs:
      query: hello
report_evaluators:
  - ConfusionMatrixEvaluator
"""
    loaded = Dataset[TaskInput, TaskOutput, TaskMetadata].from_text(yaml_text)
    assert len(loaded.report_evaluators) == 1
    assert isinstance(loaded.report_evaluators[0], ConfusionMatrixEvaluator)


async def test_from_text_with_report_evaluators_and_args():
    """Deserialize report_evaluators with arguments from YAML text."""
    from pydantic_evals.evaluators import ConfusionMatrixEvaluator

    yaml_text = """\
name: report_evaluators_args_test
cases:
  - name: c1
    inputs:
      query: hello
report_evaluators:
  - ConfusionMatrixEvaluator:
      predicted_from: labels
      predicted_key: pred
      title: Custom CM
"""
    loaded = Dataset[TaskInput, TaskOutput, TaskMetadata].from_text(yaml_text)
    assert len(loaded.report_evaluators) == 1
    cm = loaded.report_evaluators[0]
    assert isinstance(cm, ConfusionMatrixEvaluator)
    assert cm.predicted_from == 'labels'
    assert cm.predicted_key == 'pred'
    assert cm.title == 'Custom CM'


async def test_custom_report_evaluator_round_trip(tmp_path: Path):
    """Custom @dataclass report evaluator round-trip via custom_report_evaluator_types."""
    from pydantic_evals.evaluators import ReportEvaluator, ReportEvaluatorContext
    from pydantic_evals.reporting.analyses import ScalarResult

    @dataclass
    class MyAccuracy(ReportEvaluator):
        threshold: float = 0.5

        def evaluate(self, ctx: ReportEvaluatorContext) -> ScalarResult:  # pragma: no cover
            return ScalarResult(title='Accuracy', value=100.0)

    dataset = Dataset[TaskInput, TaskOutput, TaskMetadata](
        name='custom_re',
        cases=[Case(name='c1', inputs=TaskInput(query='hi'))],
        report_evaluators=[MyAccuracy(threshold=0.8)],
    )

    yaml_path = tmp_path / 'custom_re.yaml'
    dataset.to_file(yaml_path, custom_report_evaluator_types=[MyAccuracy])

    loaded = Dataset[TaskInput, TaskOutput, TaskMetadata].from_file(
        yaml_path, custom_report_evaluator_types=[MyAccuracy]
    )
    assert len(loaded.report_evaluators) == 1
    assert isinstance(loaded.report_evaluators[0], MyAccuracy)
    assert loaded.report_evaluators[0].threshold == 0.8


async def test_report_evaluator_json_schema():
    """Verify model_json_schema_with_evaluators includes report_evaluators property."""
    schema = Dataset[TaskInput, TaskOutput, TaskMetadata].model_json_schema_with_evaluators()
    assert 'report_evaluators' in schema['properties']


def test_invalid_report_evaluator_type():
    """Error on non-ReportEvaluator subclass or non-@dataclass."""
    from pydantic_evals.evaluators import ReportEvaluator

    class NotAReportEvaluator:
        pass

    with pytest.raises(ValueError, match='must be subclasses of ReportEvaluator'):
        Dataset[TaskInput, TaskOutput, TaskMetadata].from_dict(
            {'cases': []},
            custom_report_evaluator_types=(NotAReportEvaluator,),  # pyright: ignore[reportArgumentType]
        )

    class NotADataclass(ReportEvaluator):
        def evaluate(self, ctx: Any) -> Any:  # pragma: no cover
            pass

    with pytest.raises(ValueError, match='must be decorated with `@dataclass`'):
        Dataset[TaskInput, TaskOutput, TaskMetadata].from_dict(
            {'cases': []}, custom_report_evaluator_types=(NotADataclass,)
        )


async def test_from_text_with_unknown_report_evaluator():
    """Loading a YAML with an unknown report evaluator name raises an error."""
    yaml_text = """\
cases:
  - name: c1
    inputs:
      query: hello
report_evaluators:
  - NonExistentEvaluator
"""
    with pytest.raises(ExceptionGroup, match=r'error.*loading evaluators'):
        Dataset[TaskInput, TaskOutput, TaskMetadata].from_text(yaml_text)


async def test_from_text_with_invalid_report_evaluator_args():
    """Loading a report evaluator with invalid constructor args raises an error."""
    yaml_text = """\
cases:
  - name: c1
    inputs:
      query: hello
report_evaluators:
  - ConfusionMatrixEvaluator:
      nonexistent_param: true
"""
    with pytest.raises(ExceptionGroup, match=r'error.*loading evaluators'):
        Dataset[TaskInput, TaskOutput, TaskMetadata].from_text(yaml_text)


async def test_duplicate_report_evaluator_class_name():
    """Duplicate custom report evaluator class names raise an error."""
    from pydantic_evals.evaluators import ReportEvaluator, ReportEvaluatorContext
    from pydantic_evals.reporting.analyses import ScalarResult

    @dataclass
    class DupeEvaluator(ReportEvaluator):
        def evaluate(self, ctx: ReportEvaluatorContext) -> ScalarResult:  # pragma: no cover
            return ScalarResult(title='x', value=0)

    @dataclass
    class DupeEvaluator2(ReportEvaluator):
        def evaluate(self, ctx: ReportEvaluatorContext) -> ScalarResult:  # pragma: no cover
            return ScalarResult(title='x', value=0)

        @classmethod
        def get_serialization_name(cls) -> str:
            return 'DupeEvaluator'

    with pytest.raises(ValueError, match='Duplicate report evaluator class name'):
        Dataset[TaskInput, TaskOutput, TaskMetadata].from_dict(
            {'cases': []},
            custom_report_evaluator_types=(DupeEvaluator, DupeEvaluator2),
        )


async def test_lifecycle_prepare_context(example_dataset: Dataset[TaskInput, TaskOutput, TaskMetadata]):
    """Test that lifecycle.prepare_context can enrich metrics before evaluators run."""
    from pydantic_evals.lifecycle import CaseLifecycle

    class EnrichMetrics(CaseLifecycle[TaskInput, TaskOutput, TaskMetadata]):
        async def prepare_context(
            self, ctx: EvaluatorContext[TaskInput, TaskOutput, TaskMetadata]
        ) -> EvaluatorContext[TaskInput, TaskOutput, TaskMetadata]:
            ctx.metrics['custom_metric'] = 42
            ctx.metrics['input_length'] = len(self.case.inputs.query)
            return ctx

    async def task(inputs: TaskInput) -> TaskOutput:
        return TaskOutput(answer='test')

    report = await example_dataset.evaluate(task, lifecycle=EnrichMetrics)

    assert len(report.cases) == 2
    for case in report.cases:
        assert case.metrics['custom_metric'] == 42
        assert 'input_length' in case.metrics


async def test_lifecycle_setup_and_teardown(example_dataset: Dataset[TaskInput, TaskOutput, TaskMetadata]):
    """Test that lifecycle setup runs before task and teardown runs after evaluators."""
    from pydantic_evals.lifecycle import CaseLifecycle

    events: list[str] = []

    class TrackingLifecycle(CaseLifecycle[TaskInput, TaskOutput, TaskMetadata]):
        async def setup(self) -> None:
            events.append(f'setup:{self.case.name}')

        async def teardown(
            self,
            result: ReportCase[TaskInput, TaskOutput, TaskMetadata]
            | ReportCaseFailure[TaskInput, TaskOutput, TaskMetadata]
            | None,
        ) -> None:
            events.append(f'teardown:{self.case.name}:{type(result).__name__ if result is not None else "NoneType"}')

    async def task(inputs: TaskInput) -> TaskOutput:
        return TaskOutput(answer='test')

    await example_dataset.evaluate(task, max_concurrency=1, lifecycle=TrackingLifecycle)

    assert events == snapshot(['setup:case1', 'teardown:case1:ReportCase', 'setup:case2', 'teardown:case2:ReportCase'])


async def test_lifecycle_teardown_on_task_failure():
    """Test that teardown runs even when the task fails, and receives ReportCaseFailure."""
    from pydantic_evals.lifecycle import CaseLifecycle

    teardown_results: list[ReportCase | ReportCaseFailure | None] = []

    class TeardownTracker(CaseLifecycle[str, str, None]):
        async def teardown(self, result: ReportCase[str, str, None] | ReportCaseFailure[str, str, None] | None) -> None:
            teardown_results.append(result)

    dataset = Dataset[str, str, None](
        name='teardown_on_failure',
        cases=[
            Case(name='success', inputs='hello'),
            Case(name='failure', inputs='fail'),
        ],
    )

    async def task(inputs: str) -> str:
        if inputs == 'fail':
            raise ValueError('boom')
        return inputs.upper()

    report = await dataset.evaluate(task, max_concurrency=1, lifecycle=TeardownTracker)

    assert len(report.cases) == 1
    assert len(report.failures) == 1
    assert len(teardown_results) == 2
    result_types = {type(r).__name__ for r in teardown_results}
    assert result_types == {'ReportCase', 'ReportCaseFailure'}


async def test_lifecycle_per_case_state():
    """Test that each case gets its own lifecycle instance with independent state."""
    from pydantic_evals.lifecycle import CaseLifecycle

    class StatefulLifecycle(CaseLifecycle[str, str, None]):
        def __init__(self, case: Case[str, str, None]) -> None:
            super().__init__(case)
            self.setup_called = False

        async def setup(self) -> None:
            self.setup_called = True
            assert 'StatefulLifecycle(case=' in repr(self)

        async def prepare_context(self, ctx: EvaluatorContext[str, str, None]) -> EvaluatorContext[str, str, None]:
            assert self.setup_called, 'setup should have been called before prepare_context'
            ctx.metrics['case_name_length'] = len(self.case.name or '')
            return ctx

    dataset = Dataset[str, str, None](
        name='per_case_state',
        cases=[
            Case(name='short', inputs='a'),
            Case(name='much_longer_name', inputs='b'),
        ],
    )

    async def task(inputs: str) -> str:
        return inputs.upper()

    report = await dataset.evaluate(task, lifecycle=StatefulLifecycle)

    assert len(report.cases) == 2
    metrics_by_name = {c.name: c.metrics for c in report.cases}
    assert metrics_by_name['short']['case_name_length'] == 5
    assert metrics_by_name['much_longer_name']['case_name_length'] == 16


async def test_lifecycle_evaluator_sees_enriched_context():
    """Test that evaluators see the context after prepare_context has modified it."""
    from pydantic_evals.lifecycle import CaseLifecycle

    @dataclass
    class CheckMetric(Evaluator[str, str, None]):
        def evaluate(self, ctx: EvaluatorContext[str, str, None]) -> bool:
            return ctx.metrics.get('enriched') == 1

    class Enricher(CaseLifecycle[str, str, None]):
        async def prepare_context(self, ctx: EvaluatorContext[str, str, None]) -> EvaluatorContext[str, str, None]:
            ctx.metrics['enriched'] = 1
            return ctx

    dataset = Dataset[str, str, None](
        name='enriched_context',
        cases=[Case(name='test', inputs='hello')],
        evaluators=[CheckMetric()],
    )

    async def task(inputs: str) -> str:
        return inputs.upper()

    report = await dataset.evaluate(task, lifecycle=Enricher)

    assert len(report.cases) == 1
    assert report.cases[0].assertions['CheckMetric'].value is True


async def test_lifecycle_with_object_types():
    """Test that a lifecycle with object types works with any dataset."""
    from pydantic_evals.lifecycle import CaseLifecycle

    class GenericLifecycle(CaseLifecycle):
        async def prepare_context(self, ctx: EvaluatorContext) -> EvaluatorContext:
            ctx.metrics['generic'] = 1
            return ctx

    dataset = Dataset[str, str, None](name='object_types', cases=[Case(name='test', inputs='hello')])

    async def task(inputs: str) -> str:
        return inputs.upper()

    report = await dataset.evaluate(task, lifecycle=GenericLifecycle)

    assert report.cases[0].metrics['generic'] == 1


async def test_lifecycle_teardown_exception_propagates():
    """Test that a teardown exception propagates to the caller."""
    from pydantic_evals.lifecycle import CaseLifecycle

    class BrokenTeardown(CaseLifecycle[str, str, None]):
        async def teardown(self, result: ReportCase[str, str, None] | ReportCaseFailure[str, str, None] | None) -> None:
            raise RuntimeError('teardown exploded')

    dataset = Dataset[str, str, None](name='teardown_exception', cases=[Case(name='case1', inputs='hello')])

    async def task(inputs: str) -> str:
        return inputs.upper()

    with pytest.raises(ExceptionGroup, match='unhandled errors in a TaskGroup'):
        await dataset.evaluate(task, lifecycle=BrokenTeardown)


async def test_lifecycle_setup_failure_produces_case_failure_and_calls_teardown():
    """Test that a setup failure produces ReportCaseFailure and teardown is still called."""
    from pydantic_evals.lifecycle import CaseLifecycle

    teardown_called = False

    class BrokenSetup(CaseLifecycle[str, str, None]):
        async def setup(self) -> None:
            raise RuntimeError('setup failed')

        async def teardown(self, result: ReportCase[str, str, None] | ReportCaseFailure[str, str, None] | None) -> None:
            nonlocal teardown_called
            teardown_called = True
            assert result is not None
            assert isinstance(result, ReportCaseFailure)
            assert 'setup failed' in result.error_message

    dataset = Dataset[str, str, None](name='setup_failure', cases=[Case(name='case1', inputs='hello')])

    async def task(inputs: str) -> str:
        return inputs.upper()  # pragma: no cover

    report = await dataset.evaluate(task, lifecycle=BrokenSetup)

    assert len(report.failures) == 1
    assert 'setup failed' in report.failures[0].error_message
    assert teardown_called


async def test_lifecycle_via_partial(example_dataset: Dataset[TaskInput, TaskOutput, TaskMetadata]):
    """Test that the lifecycle can be passed as a partial to provide additional configuration."""
    from pydantic_evals.lifecycle import CaseLifecycle

    class ConfigurableLifecycle(CaseLifecycle[TaskInput, TaskOutput, TaskMetadata]):
        def __init__(self, case: Case[TaskInput, TaskOutput, TaskMetadata], my_config: int) -> None:
            super().__init__(case)
            self.my_config = my_config

    async def task(inputs: TaskInput) -> TaskOutput:
        raise NotImplementedError()

    lifecycle = partial(ConfigurableLifecycle, my_config=123)
    await example_dataset.evaluate(task, lifecycle=lifecycle)


async def test_task_timeout_fails_only_the_slow_case():
    cancelled = anyio.Event()

    async def task(inputs: str) -> str:
        if inputs == 'slow':
            try:
                await anyio.Event().wait()
            finally:
                cancelled.set()
        return inputs.upper()

    dataset = Dataset[str, str, None](
        name='timeout', cases=[Case(name='slow', inputs='slow'), Case(name='fast', inputs='fast')]
    )
    report = await dataset.evaluate(task, task_timeout=0.01)

    assert cancelled.is_set()
    assert [(case.name, case.output) for case in report.cases] == [('fast', 'FAST')]
    assert report.failures == snapshot(
        [
            ReportCaseFailure(
                name='slow',
                inputs='slow',
                metadata=None,
                expected_output=None,
                error_message='TimeoutError: Task timed out after 0.01s',
                error_stacktrace=IsStr(),
                trace_id=_any_trace_id,
                span_id=_any_span_id,
            )
        ]
    )


async def test_task_timeout_does_not_rewrite_task_raised_timeout_error():
    async def task(inputs: str) -> str:
        raise TimeoutError('provider deadline')

    dataset = Dataset[str, str, None](name='timeout', cases=[Case(inputs='input')])
    report = await dataset.evaluate(task, task_timeout=60)

    assert report.failures[0].error_message == 'TimeoutError: provider deadline'


@pytest.mark.skipif(not tenacity_import_successful(), reason='tenacity not installed')
async def test_task_timeout_applies_to_each_retry_attempt():
    attempts = 0

    async def task(inputs: str) -> str:
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            await anyio.Event().wait()
        return inputs.upper()

    dataset = Dataset[str, str, None](name='timeout', cases=[Case(inputs='input')])
    report = await dataset.evaluate(task, task_timeout=0.01, retry_task=RetryConfig(stop=stop_after_attempt(2)))

    assert attempts == 2
    assert report.failures == []
    assert [case.output for case in report.cases] == ['INPUT']


@pytest.mark.skipif(not tenacity_import_successful(), reason='tenacity not installed')
async def test_task_timeout_can_be_excluded_from_retries():
    attempts = 0

    async def task(inputs: str) -> str:
        nonlocal attempts
        attempts += 1
        await anyio.Event().wait()
        raise NotImplementedError

    dataset = Dataset[str, str, None](name='timeout', cases=[Case(inputs='input')])
    report = await dataset.evaluate(
        task,
        task_timeout=0.01,
        retry_task=RetryConfig(
            stop=stop_after_attempt(3), retry=retry_if_not_exception_type(TimeoutError), reraise=True
        ),
    )

    assert attempts == 1
    assert report.failures[0].error_message == 'TimeoutError: Task timed out after 0.01s'


@pytest.mark.parametrize('task_timeout', [0, -1, math.inf, math.nan, True])
async def test_task_timeout_validation(task_timeout: float):
    async def task(inputs: str) -> str:
        raise NotImplementedError

    dataset = Dataset[str, str, None](name='timeout', cases=[Case(inputs='input')])
    with pytest.raises(ValueError, match='`task_timeout` must be a finite number of seconds greater than 0, got '):
        await dataset.evaluate(task, task_timeout=task_timeout)


@pytest.mark.parametrize('anyio_backend', ['asyncio'])
async def test_task_timeout_abandons_sync_task_thread(anyio_backend: str, monkeypatch: pytest.MonkeyPatch):
    started = threading.Event()
    release = threading.Event()
    finished = threading.Event()

    def task(inputs: str) -> str:
        started.set()
        try:
            release.wait(READINESS_WAIT_TIMEOUT)
            return inputs.upper()
        finally:
            finished.set()

    # A deadline that passes before a worker thread picks the task up abandons a task that never ran.
    clock = Clock()
    clock.install(monkeypatch)

    async def pass_deadline_once_started() -> None:
        assert await anyio.to_thread.run_sync(started.wait, READINESS_WAIT_TIMEOUT)
        clock.advance()

    dataset = Dataset[str, str, None](name='timeout', cases=[Case(inputs='input')])
    try:
        async with anyio.create_task_group() as tg:
            tg.start_soon(pass_deadline_once_started)
            report = await dataset.evaluate(task, task_timeout=LONG_TIMEOUT, progress=False)

            # The deadline is enforced before the worker thread returns: it is abandoned, not awaited.
            assert not finished.is_set()
            assert report.failures[0].error_message == 'TimeoutError: Task timed out after 10s'
    finally:
        release.set()
    assert await anyio.to_thread.run_sync(finished.wait, READINESS_WAIT_TIMEOUT)


def test_task_timeout_sync_task_within_deadline():
    def task(inputs: str) -> str:
        return inputs.upper()

    dataset = Dataset[str, str, None](name='timeout', cases=[Case(inputs='input')])
    report = dataset.evaluate_sync(task, task_timeout=60, progress=False)

    assert [case.output for case in report.cases] == ['INPUT']


@needs_logfire
async def test_task_timeout_recorded_on_spans(capfire: CaptureLogfire):
    async def task(inputs: str) -> str:
        await anyio.Event().wait()
        raise NotImplementedError

    dataset = Dataset[str, str, None](name='timeout', cases=[Case(name='slow', inputs='input')])
    await dataset.evaluate(task, task_timeout=0.01)

    spans = capfire.exporter.exported_spans_as_dict()
    exception_events = {
        span['name']: [
            (event['attributes']['exception.type'], event['attributes']['exception.message'])
            for event in span.get('events', [])
            if event['name'] == 'exception'
        ]
        for span in spans
        if span['name'] in ('case: {case_name}', 'execute {task}')
    }
    assert exception_events == snapshot(
        {
            'execute {task}': [('TimeoutError', 'Task timed out after 0.01s')],
            'case: {case_name}': [('TimeoutError', 'Task timed out after 0.01s')],
        }
    )


@needs_logfire
@pytest.mark.parametrize('fmt', ['yaml', 'json'])
def test_to_file_roundtrip_duration_evaluators(capfire: CaptureLogfire, tmp_path: Path, fmt: Literal['yaml', 'json']):
    """Duration bounds still evaluate after `to_file` writes `timedelta` values as ISO-8601 strings."""
    dataset_file = tmp_path / f'dataset.{fmt}'
    dataset = Dataset[str, str, None](
        name='durations',
        cases=[Case(name='case', inputs='in', evaluators=(MaxDuration(seconds=timedelta(seconds=5)),))],
        evaluators=[
            MaxDuration(seconds=60.0),
            HasMatchingSpan(
                query=SpanQuery(name_equals='work span', min_duration=timedelta(0), max_duration=timedelta(hours=1)),
                evaluation_name='bounded',
            ),
            HasMatchingSpan(
                query=SpanQuery(
                    name_equals='outer span',
                    some_child_has=SpanQuery(name_equals='work span', max_duration=timedelta(0)),
                ),
                evaluation_name='nested_too_slow',
            ),
        ],
    )
    dataset.to_file(dataset_file)
    serialized = dataset_file.read_text()
    assert all(value in serialized for value in ('PT5S', 'PT0S', 'PT1H', '60.0'))

    def run_task(inputs: str) -> str:
        with logfire.span('outer span'), logfire.span('work span'):
            return 'out'

    case = Dataset[str, str, None].from_file(dataset_file).evaluate_sync(run_task, progress=False).cases[0]
    assert case.evaluator_failures == []
    assert {name: result.value for name, result in case.assertions.items()} == snapshot(
        {'MaxDuration': True, 'MaxDuration_2': True, 'bounded': True, 'nested_too_slow': False}
    )


@pytest.mark.parametrize(
    ('name', 'arguments'),
    [
        ('LLMJudge', {'rubric': 'r'}),
        ('StructuredJudge', {'questions': 'Is it polite?'}),
        ('GEval', {'criteria': 'c', 'evaluation_steps': ['s']}),
    ],
)
def test_judge_tool_choice_is_read_from_a_dataset(name: str, arguments: dict[str, Any]):
    """A judge's `tool_choice` mapping in a dataset is read as the `ToolOrOutput` it stands for.

    Not a VCR test: what's under test is how a dataset is loaded, before any request is made.
    """

    def load(tool_choice: dict[str, Any]) -> Dataset[str, str, None]:
        evaluator = {name: {**arguments, 'model_settings': {'tool_choice': tool_choice}}}
        text = json.dumps({'name': 'judged', 'cases': [{'inputs': 'x'}], 'evaluators': [evaluator]})
        return Dataset[str, str, None].from_text(text, fmt='json')

    (judge,) = load({'function_tools': []}).evaluators
    assert isinstance(judge, LLMJudge | StructuredJudge | GEval)
    assert judge.model_settings == {'tool_choice': ToolOrOutput(function_tools=[])}


def test_judge_dataset_with_a_tool_or_output_subclass_still_reloads(tmp_path: Path):
    """A subclass is written with its extra field, which is no `ToolOrOutput` to read back.

    Not a VCR test: what's under test is how a dataset is loaded, before any request is made.
    """

    @dataclass
    class SourcedToolOrOutput(ToolOrOutput):
        source: str = 'config'

    judge = LLMJudge(rubric='r', model_settings={'tool_choice': SourcedToolOrOutput(function_tools=[])})
    path = tmp_path / 'dataset.json'
    Dataset[str, str, None](name='judged', cases=[Case(inputs='x')], evaluators=[judge]).to_file(path, schema_path=None)

    (loaded,) = Dataset[str, str, None].from_file(path).evaluators

    assert isinstance(loaded, LLMJudge)
    assert loaded.model_settings == {'tool_choice': {'function_tools': [], 'source': 'config'}}
