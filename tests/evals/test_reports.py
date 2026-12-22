from __future__ import annotations as _annotations

from dataclasses import dataclass
from typing import Any

import pytest
from pydantic import BaseModel

from .._inline_snapshot import snapshot
from ..conftest import try_import

with try_import() as imports_successful:
    from pydantic_evals import Case, Dataset
    from pydantic_evals.evaluators import (
        EqualsExpected,
        EvaluationReason,
        EvaluationResult,
        Evaluator,
        EvaluatorContext,
    )
    from pydantic_evals.evaluators.evaluator import EvaluatorOutput
    from pydantic_evals.evaluators.report_evaluator import ReportEvaluator, ReportEvaluatorContext
    from pydantic_evals.reporting import (
        EvaluationReport,
        EvaluationReportAdapter,
        RenderNumberConfig,
        RenderValueConfig,
        ReportCase,
        ReportCaseAdapter,
        ReportCaseAggregate,
    )
    from pydantic_evals.reporting.analyses import ReportAnalysis

    @dataclass
    class _RaisingEvaluator(Evaluator[object, object, object]):
        def evaluate(self, ctx: EvaluatorContext[object, object, object]) -> bool:
            raise RuntimeError('evaluator boom')

    @dataclass
    class _RaisingReportEvaluator(ReportEvaluator[object, object, object]):
        def evaluate(self, ctx: ReportEvaluatorContext[object, object, object]) -> ReportAnalysis:
            raise RuntimeError('report evaluator boom')

    @dataclass
    class _FailWithReason(Evaluator[object, object, object]):
        def evaluate(self, ctx: EvaluatorContext[object, object, object]) -> EvaluationReason:
            return EvaluationReason(value=False, reason='because reasons')

    @dataclass
    class _ThreePassesOrOneFailure(Evaluator[str, str, None]):
        """Three passing assertions for the input `'many'`, and one failing assertion for any other."""

        def evaluate(self, ctx: EvaluatorContext[str, str, None]) -> EvaluatorOutput:
            if ctx.inputs == 'many':
                return {'a': True, 'b': True, 'c': True}
            return {'x': False}


pytestmark = [pytest.mark.skipif(not imports_successful(), reason='pydantic-evals not installed')]


class TaskInput(BaseModel):
    query: str


class TaskOutput(BaseModel):
    answer: str


class TaskMetadata(BaseModel):
    difficulty: str


@pytest.fixture
def sample_evaluator_output() -> dict[str, Any]:
    return {'correct': True, 'confidence': 0.95}


@pytest.fixture
def mock_evaluator() -> Evaluator[TaskInput, TaskOutput, TaskMetadata]:
    class MockEvaluator(Evaluator[TaskInput, TaskOutput, TaskMetadata]):
        def evaluate(self, ctx: EvaluatorContext[TaskInput, TaskOutput, TaskMetadata]) -> bool:
            raise NotImplementedError

    return MockEvaluator()


@pytest.fixture
def sample_evaluation_result(
    sample_evaluator_output: dict[str, Any], mock_evaluator: Evaluator[TaskInput, TaskOutput, TaskMetadata]
) -> EvaluationResult[bool]:
    return EvaluationResult(
        name='MockEvaluator',
        value=True,
        reason=None,
        source=mock_evaluator.as_spec(),
    )


@pytest.fixture
def sample_report_case(sample_evaluation_result: EvaluationResult[bool]) -> ReportCase:
    return ReportCase(
        name='test_case',
        inputs={'query': 'What is 2+2?'},
        output={'answer': '4'},
        expected_output={'answer': '4'},
        metadata={'difficulty': 'easy'},
        metrics={},
        attributes={},
        scores={},
        labels={},
        assertions={sample_evaluation_result.name: sample_evaluation_result},
        task_duration=0.1,
        total_duration=0.2,
        trace_id='test-trace-id',
        span_id='test-span-id',
    )


@pytest.fixture
def sample_report(sample_report_case: ReportCase) -> EvaluationReport:
    return EvaluationReport(
        cases=[sample_report_case],
        name='test_report',
    )


async def test_report_init(sample_report_case: ReportCase):
    """Test EvaluationReport initialization."""
    report = EvaluationReport(
        cases=[sample_report_case],
        name='test_report',
    )

    assert report.name == 'test_report'
    assert len(report.cases) == 1


async def test_report_add_case(
    sample_report: EvaluationReport,
    sample_report_case: ReportCase,
    mock_evaluator: Evaluator[TaskInput, TaskOutput, TaskMetadata],
):
    """Test adding cases to a report."""
    initial_case_count = len(sample_report.cases)

    # Create a new case
    new_case = ReportCase(
        name='new_case',
        inputs={'query': 'What is 3+3?'},
        output={'answer': '6'},
        expected_output={'answer': '6'},
        metadata={'difficulty': 'medium'},
        metrics={},
        attributes={},
        scores={},
        labels={},
        assertions={},
        task_duration=0.1,
        total_duration=0.15,
        trace_id='test-trace-id-2',
        span_id='test-span-id-2',
    )

    # Add the case
    sample_report.cases.append(new_case)

    # Check that the case was added
    assert len(sample_report.cases) == initial_case_count + 1
    assert sample_report.cases[-1].name == 'new_case'


async def test_report_case_aggregate():
    """Test ReportCaseAggregate functionality."""
    # Create a case aggregate
    aggregate = ReportCaseAggregate(
        name='test_aggregate',
        scores={'test_evaluator': 0.75},
        labels={'test_label': {'value': 0.75}},
        metrics={'accuracy': 0.75},
        assertions=0.75,
        task_duration=0.1,
        total_duration=0.2,
    )

    assert aggregate.name == 'test_aggregate'
    assert aggregate.scores['test_evaluator'] == 0.75
    assert aggregate.labels['test_label']['value'] == 0.75
    assert aggregate.metrics['accuracy'] == 0.75
    assert aggregate.assertions == 0.75
    assert aggregate.task_duration == 0.1
    assert aggregate.total_duration == 0.2


async def test_report_serialization(sample_report: EvaluationReport):
    """Test serializing a report to dict."""
    # Serialize the report
    serialized = EvaluationReportAdapter.dump_python(sample_report)

    # Check the serialized structure
    assert 'cases' in serialized
    assert 'name' in serialized

    # Check the values
    assert serialized['name'] == 'test_report'
    assert len(serialized['cases']) == 1


async def test_report_with_error(mock_evaluator: Evaluator[TaskInput, TaskOutput, TaskMetadata]):
    """Test a report with error in one of the cases."""
    # Create an evaluator output
    error_output = EvaluationResult[bool](
        name='error_evaluator',
        value=False,  # No result
        reason='Test error message',
        source=mock_evaluator.as_spec(),
    )

    # Create a case
    error_case = ReportCase(
        name='error_case',
        inputs={'query': 'What is 1/0?'},
        output=None,
        expected_output={'answer': 'Error'},
        metadata={'difficulty': 'hard'},
        metrics={},
        attributes={'error': 'Division by zero'},
        scores={},
        labels={},
        assertions={error_output.name: error_output},
        task_duration=0.05,
        total_duration=0.1,
        trace_id='test-error-trace-id',
        span_id='test-error-span-id',
    )

    # Create a report with the error case
    report = EvaluationReport(
        cases=[error_case],
        name='error_report',
    )

    assert ReportCaseAdapter.dump_python(report.cases[0]) == snapshot(
        {
            'assertions': {
                'error_evaluator': {
                    'name': 'error_evaluator',
                    'reason': 'Test error message',
                    'source': {'arguments': None, 'name': 'MockEvaluator'},
                    'value': False,
                    'evaluator_version': None,
                }
            },
            'attributes': {'error': 'Division by zero'},
            'evaluator_failures': [],
            'expected_output': {'answer': 'Error'},
            'inputs': {'query': 'What is 1/0?'},
            'labels': {},
            'metadata': {'difficulty': 'hard'},
            'metrics': {},
            'name': 'error_case',
            'output': None,
            'scores': {},
            'span_id': 'test-error-span-id',
            'source_case_name': None,
            'task_duration': 0.05,
            'total_duration': 0.1,
            'trace_id': 'test-error-trace-id',
        }
    )


async def test_render_config():
    """Test render configuration objects."""
    # Test RenderNumberConfig
    number_config: RenderNumberConfig = {
        'value_formatter': '{:.0%}',
        'diff_formatter': '{:+.0%}',
        'diff_atol': 0.01,
        'diff_rtol': 0.05,
        'diff_increase_style': 'green',
        'diff_decrease_style': 'red',
    }

    # Assert the dictionary has the expected keys
    assert 'value_formatter' in number_config
    assert 'diff_formatter' in number_config
    assert 'diff_atol' in number_config
    assert 'diff_rtol' in number_config
    assert 'diff_increase_style' in number_config
    assert 'diff_decrease_style' in number_config

    # Test RenderValueConfig
    value_config: RenderValueConfig = {
        'value_formatter': '{value}',
        'diff_checker': lambda x, y: x != y,
        'diff_formatter': None,
        'diff_style': 'magenta',
    }

    # Assert the dictionary has the expected keys
    assert 'value_formatter' in value_config
    assert 'diff_checker' in value_config
    assert 'diff_formatter' in value_config
    assert 'diff_style' in value_config


def _passing_dataset() -> Dataset[str, str, None]:
    return Dataset[str, str, None](
        name='uppercase',
        cases=[Case(inputs='hello', expected_output='HELLO')],
        evaluators=[EqualsExpected()],
    )


def _failing_task(text: str) -> str:
    raise ValueError('task boom')


def _evaluator_failure_dataset() -> Dataset[str, str, None]:
    return Dataset[str, str, None](
        name='eval-fail',
        cases=[Case(inputs='hello', expected_output='HELLO')],
        evaluators=[EqualsExpected(), _RaisingEvaluator()],
    )


def _report_evaluator_failure_dataset() -> Dataset[str, str, None]:
    return Dataset[str, str, None](
        name='report-eval-fail',
        cases=[Case(inputs='hello', expected_output='HELLO')],
        evaluators=[EqualsExpected()],
        report_evaluators=[_RaisingReportEvaluator()],
    )


def test_assert_passed() -> None:
    _passing_dataset().evaluate_sync(str.upper, progress=False).assert_passed()


def test_assert_passed_fails_on_task_failures() -> None:
    report = _passing_dataset().evaluate_sync(_failing_task, progress=False)

    with pytest.raises(AssertionError, match='1 task failure'):
        report.assert_passed()
    report.assert_passed(fail_on_task_failures=False, require_assertions=False)


def test_assert_passed_fails_on_evaluator_failures() -> None:
    report = _evaluator_failure_dataset().evaluate_sync(str.upper, progress=False)

    with pytest.raises(AssertionError, match='1 evaluator failure'):
        report.assert_passed()
    report.assert_passed(fail_on_evaluator_failures=False)


def test_assert_passed_fails_on_report_evaluator_failures() -> None:
    report = _report_evaluator_failure_dataset().evaluate_sync(str.upper, progress=False)

    with pytest.raises(AssertionError, match='1 report evaluator failure'):
        report.assert_passed()
    report.assert_passed(fail_on_report_evaluator_failures=False)


def test_assert_passed_requires_assertions() -> None:
    """With no assertions there's no pass rate to check, so `require_assertions=False` alone lets the run pass."""
    dataset = Dataset[str, str, None](name='no-evaluators', cases=[Case(inputs='hello')])
    report = dataset.evaluate_sync(str.upper, progress=False)

    with pytest.raises(AssertionError, match='no assertions were produced'):
        report.assert_passed()
    report.assert_passed(require_assertions=False)


def test_assert_passed_failed_assertions() -> None:
    dataset = Dataset[str, str, None](
        name='reasoned',
        cases=[Case(name='basic', inputs='hello')],
        evaluators=[_FailWithReason()],
    )
    report = dataset.evaluate_sync(str.upper, progress=False)

    with pytest.raises(AssertionError) as exc_info:
        report.assert_passed()
    assert str(exc_info.value) == snapshot("""\
Evaluation 'upper' failed its pass criteria:

- 0/1 assertions passed, below the required pass rate of 1.0
- 1 failed assertion

Failed assertions:
- basic: _FailWithReason - because reasons\
""")
    with pytest.raises(AssertionError) as exc_info:
        report.assert_passed(include_reasons=False)
    assert 'because reasons' not in str(exc_info.value)

    report.assert_passed(min_assertion_pass_rate=None)
    with pytest.raises(ValueError, match='`min_assertion_pass_rate` must be between 0 and 1'):
        report.assert_passed(min_assertion_pass_rate=1.5)


def test_assert_passed_truncates_failed_assertions() -> None:
    dataset = Dataset[str, str, None](
        name='many-wrong',
        cases=[Case(name=f'case-{i}', inputs='hello', expected_output='NOPE') for i in range(12)],
        evaluators=[EqualsExpected()],
    )

    with pytest.raises(AssertionError, match='2 more'):
        dataset.evaluate_sync(str.upper, max_concurrency=1, progress=False).assert_passed()


@pytest.mark.parametrize('repeat', [1, 2])
def test_assert_passed_weighs_every_assertion_once(repeat: int) -> None:
    """The pass rate is the share of all assertions that passed, so `repeat` doesn't change it: 3 of 4 here."""
    dataset = Dataset[str, str, None](
        name='weights',
        cases=[Case(name='many', inputs='many'), Case(name='one', inputs='one')],
        evaluators=[_ThreePassesOrOneFailure()],
    )
    report = dataset.evaluate_sync(str.upper, repeat=repeat, progress=False)

    report.assert_passed(min_assertion_pass_rate=0.75)
    passed = f'{3 * repeat}/{4 * repeat} assertions passed, below the required pass rate of 0.8'
    with pytest.raises(AssertionError, match=passed):
        report.assert_passed(min_assertion_pass_rate=0.8)
