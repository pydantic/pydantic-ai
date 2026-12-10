"""Tests for the `pydantic_evals.pytest` plugin and helpers.

They run the plugin and helpers in-process (or via `pytester`) and make no HTTP requests, so there is nothing to
record and none of these is a VCR test.
"""

from __future__ import annotations

import builtins
import inspect
import textwrap
from dataclasses import dataclass
from typing import Any

import pytest

from ..conftest import try_import

with try_import() as imports_successful:
    from opentelemetry import trace

    from pydantic_evals import Case, Dataset
    from pydantic_evals.evaluators import EqualsExpected, Evaluator, EvaluatorContext
    from pydantic_evals.evaluators.evaluator import EvaluationReason, EvaluatorOutput
    from pydantic_evals.evaluators.report_evaluator import ReportEvaluator, ReportEvaluatorContext
    from pydantic_evals.pytest import (
        _EVALUATE_KWARGS,  # pyright: ignore[reportPrivateUsage]
        assert_evaluation_passes,
        assert_evaluation_passes_sync,
    )
    from pydantic_evals.reporting import EvaluationReport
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


pytest_plugins = ['pytester']

pytestmark = pytest.mark.skipif(not imports_successful(), reason='pydantic-evals not installed')


def _passing_dataset() -> Dataset[str, str, None]:
    return Dataset[str, str, None](
        name='uppercase',
        cases=[Case(inputs='hello', expected_output='HELLO')],
        evaluators=[EqualsExpected()],
    )


def test_assert_evaluation_passes_sync_returns_report() -> None:
    report = assert_evaluation_passes_sync(_passing_dataset(), str.upper)

    assert report.name == 'upper'


async def test_assert_evaluation_passes_returns_report() -> None:
    async def upper(text: str) -> str:
        return text.upper()

    report = await assert_evaluation_passes(_passing_dataset(), upper)

    assert report.name == 'upper'


def test_assert_evaluation_passes_sync_invokes_report_check() -> None:
    seen: list[EvaluationReport[str, str, None]] = []
    assert_evaluation_passes_sync(_passing_dataset(), str.upper, report_check=seen.append)

    assert len(seen) == 1
    assert seen[0].name == 'upper'


def test_assert_evaluation_passes_sync_fails_on_task_failures() -> None:
    def failing_task(text: str) -> str:
        raise ValueError('task boom')

    with pytest.raises(pytest.fail.Exception, match='1 task failure'):
        assert_evaluation_passes_sync(_passing_dataset(), failing_task)


def test_assert_evaluation_passes_sync_fails_on_evaluator_failures() -> None:
    dataset = Dataset[str, str, None](
        name='eval-fail',
        cases=[Case(inputs='hello', expected_output='HELLO')],
        evaluators=[EqualsExpected(), _RaisingEvaluator()],
    )

    with pytest.raises(pytest.fail.Exception, match='1 evaluator failure'):
        assert_evaluation_passes_sync(dataset, str.upper)


def test_assert_evaluation_passes_sync_fails_on_report_evaluator_failures() -> None:
    dataset = Dataset[str, str, None](
        name='report-eval-fail',
        cases=[Case(inputs='hello', expected_output='HELLO')],
        evaluators=[EqualsExpected()],
        report_evaluators=[_RaisingReportEvaluator()],
    )

    with pytest.raises(pytest.fail.Exception, match='1 report evaluator failure'):
        assert_evaluation_passes_sync(dataset, str.upper)


def test_assert_evaluation_passes_sync_requires_assertions() -> None:
    dataset = Dataset[str, str, None](name='no-evaluators', cases=[Case(inputs='hello')])

    with pytest.raises(pytest.fail.Exception, match='no assertions were produced'):
        assert_evaluation_passes_sync(dataset, str.upper)


def test_assert_evaluation_passes_sync_ignores_missing_assertions_when_disabled() -> None:
    """With no assertions there's no pass rate to check, so `require_assertions=False` alone lets the run pass."""
    dataset = Dataset[str, str, None](name='no-evaluators', cases=[Case(inputs='hello')])

    report = assert_evaluation_passes_sync(dataset, str.upper, require_assertions=False)

    assert report.name == 'upper'


def test_assert_evaluation_passes_sync_reports_failed_assertion_count() -> None:
    dataset = Dataset[str, str, None](
        name='wrong',
        cases=[Case(name='basic', inputs='hello', expected_output='NOPE')],
        evaluators=[EqualsExpected()],
    )

    with pytest.raises(pytest.fail.Exception, match='1 failed assertion'):
        assert_evaluation_passes_sync(dataset, str.upper)


def test_assert_evaluation_passes_sync_includes_assertion_reason() -> None:
    dataset = Dataset[str, str, None](
        name='reasoned',
        cases=[Case(name='basic', inputs='hello')],
        evaluators=[_FailWithReason()],
    )

    with pytest.raises(pytest.fail.Exception, match='basic: _FailWithReason - because reasons'):
        assert_evaluation_passes_sync(dataset, str.upper)


def test_assert_evaluation_passes_sync_truncates_failed_assertions() -> None:
    dataset = Dataset[str, str, None](
        name='many-wrong',
        cases=[Case(name=f'case-{i}', inputs='hello', expected_output='NOPE') for i in range(12)],
        evaluators=[EqualsExpected()],
    )

    with pytest.raises(pytest.fail.Exception, match='2 more'):
        assert_evaluation_passes_sync(dataset, str.upper, max_concurrency=1)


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


def test_assert_evaluation_passes_sync_allows_task_failures_when_disabled() -> None:
    report = assert_evaluation_passes_sync(
        _passing_dataset(),
        _failing_task,
        fail_on_task_failures=False,
        require_assertions=False,
        min_assertion_pass_rate=None,
    )

    assert len(report.failures) == 1


def test_assert_evaluation_passes_sync_allows_evaluator_failures_when_disabled() -> None:
    report = assert_evaluation_passes_sync(_evaluator_failure_dataset(), str.upper, fail_on_evaluator_failures=False)

    assert len(report.cases[0].evaluator_failures) == 1


def test_assert_evaluation_passes_sync_allows_report_evaluator_failures_when_disabled() -> None:
    report = assert_evaluation_passes_sync(
        _report_evaluator_failure_dataset(), str.upper, fail_on_report_evaluator_failures=False
    )

    assert len(report.report_evaluator_failures) == 1


async def test_assert_evaluation_passes_fails_on_failing_dataset() -> None:
    dataset = Dataset[str, str, None](
        name='wrong',
        cases=[Case(name='basic', inputs='hello', expected_output='NOPE')],
        evaluators=[EqualsExpected()],
    )

    async def upper(text: str) -> str:
        return text.upper()

    with pytest.raises(pytest.fail.Exception, match='1 failed assertion'):
        await assert_evaluation_passes(dataset, upper)


async def test_assert_evaluation_passes_invokes_report_check() -> None:
    seen: list[EvaluationReport[str, str, None]] = []

    async def upper(text: str) -> str:
        return text.upper()

    await assert_evaluation_passes(_passing_dataset(), upper, report_check=seen.append)

    assert len(seen) == 1
    assert seen[0].name == 'upper'


def test_assert_evaluation_passes_sync_omits_reasons_when_disabled() -> None:
    dataset = Dataset[str, str, None](
        name='reasoned',
        cases=[Case(name='basic', inputs='hello')],
        evaluators=[_FailWithReason()],
    )

    with pytest.raises(pytest.fail.Exception, match='basic: _FailWithReason') as exc_info:
        assert_evaluation_passes_sync(dataset, str.upper, include_reasons=False)

    assert 'because reasons' not in str(exc_info.value)


@pytest.mark.parametrize('repeat', [1, 2])
def test_assert_evaluation_passes_sync_weighs_every_assertion_once(repeat: int) -> None:
    """The pass rate is the share of all assertions that passed, so `repeat` doesn't change it: 3 of 4 here."""
    dataset = Dataset[str, str, None](
        name='weights',
        cases=[Case(name='many', inputs='many'), Case(name='one', inputs='one')],
        evaluators=[_ThreePassesOrOneFailure()],
    )

    assert_evaluation_passes_sync(dataset, str.upper, min_assertion_pass_rate=0.75, repeat=repeat)
    with pytest.raises(pytest.fail.Exception, match=r'assertion pass rate 0\.75 is below required 0\.80'):
        assert_evaluation_passes_sync(dataset, str.upper, min_assertion_pass_rate=0.8, repeat=repeat)


def test_eval_mark_accepts_every_dataset_evaluate_argument() -> None:
    """The marker passes `Dataset.evaluate`'s keyword arguments through, so a new one must be added here too."""
    parameters = set(inspect.signature(Dataset.evaluate).parameters) - {'self', 'task'}
    assert _EVALUATE_KWARGS == parameters
    for helper in (assert_evaluation_passes, assert_evaluation_passes_sync):
        assert parameters <= set(inspect.signature(helper).parameters)


def test_invalid_min_assertion_pass_rate_raises() -> None:
    calls: list[str] = []

    def task(text: str) -> str:  # pragma: no cover
        calls.append(text)
        return text

    with pytest.raises(ValueError, match=r'`min_assertion_pass_rate` must be between 0 and 1\.'):
        assert_evaluation_passes_sync(_passing_dataset(), task, min_assertion_pass_rate=2.0)
    assert calls == []


_DATASET_HEADER = """\
import pytest

from pydantic_evals import Case, Dataset
from pydantic_evals.evaluators import EqualsExpected

dataset = Dataset(
    name='uppercase',
    cases=[Case(name='basic', inputs='hello', expected_output='HELLO')],
    evaluators=[EqualsExpected()],
)
"""

_UPPERCASE_TEST = """
@pytest.mark.eval(dataset)
async def test_uppercase(text: str) -> str:
    return text.upper()
"""


def _with_dataset(body: str) -> str:
    return _DATASET_HEADER + '\n\n' + textwrap.dedent(body)


def _run(pytester: pytest.Pytester, *args: str) -> pytest.RunResult:
    # `pytest-pretty` replaces the terminal output that `assert_outcomes` and `fnmatch_lines` parse.
    return pytester.runpytest('-p', 'no:pretty', '-p', 'pydantic_evals.pytest', *args)


def _output(result: pytest.RunResult) -> str:
    return result.stdout.str() + result.stderr.str()


def test_plugin_does_nothing_until_a_suite_enables_it(pytester: pytest.Pytester) -> None:
    """Installing `pydantic-evals` doesn't load the plugin: without `-p` or `pytest_plugins`, the marker does nothing."""
    pytester.makepyfile(_with_dataset(_UPPERCASE_TEST))

    result = pytester.runpytest('-p', 'no:pretty')

    result.assert_outcomes(errors=1)
    result.stdout.fnmatch_lines(["*fixture 'text' not found*"])
    assert 'Pydantic Evals' not in result.stdout.str()


def test_eval_mark_uses_function_as_task(pytester: pytest.Pytester) -> None:
    pytester.makepyfile(_with_dataset(_UPPERCASE_TEST))

    result = _run(pytester)

    result.assert_outcomes(passed=1)
    result.stdout.fnmatch_lines(['*Pydantic Evals*', '*Evaluation Summary: test_uppercase*'])


def test_eval_mark_reports_failed_assertions(pytester: pytest.Pytester) -> None:
    pytester.makepyfile(
        _with_dataset(
            """
            failing = Dataset(
                name='uppercase',
                cases=[Case(name='basic', inputs='hello', expected_output='NOPE')],
                evaluators=[EqualsExpected()],
            )


            @pytest.mark.eval(failing)
            async def test_uppercase(text: str) -> str:
                return text.upper()
            """
        )
    )

    result = _run(pytester)

    result.assert_outcomes(failed=1)
    result.stdout.fnmatch_lines(
        [
            "*Evaluation 'test_uppercase' failed its pass criteria:*",
            '*assertion pass rate 0.00 is below required 1.00*',
            '*basic: EqualsExpected*',
        ]
    )


def test_eval_mark_supports_task_factory_with_fixtures(pytester: pytest.Pytester) -> None:
    pytester.makepyfile(
        _with_dataset(
            """
            suffixed = Dataset(
                name='suffix',
                cases=[Case(name='basic', inputs='hello', expected_output='hello!')],
                evaluators=[EqualsExpected()],
            )


            @pytest.fixture
            def suffix() -> str:
                return '!'


            @pytest.mark.eval(suffixed, task_factory=True)
            def test_suffix(suffix: str):
                def task(text: str) -> str:
                    return text + suffix

                return task
            """
        )
    )

    result = _run(pytester)

    result.assert_outcomes(passed=1)
    result.stdout.fnmatch_lines(['*Pydantic Evals*', '*Evaluation Summary: task*'])


def test_eval_mark_supports_async_task_factory(pytester: pytest.Pytester) -> None:
    pytester.makepyfile(
        _with_dataset(
            """
            @pytest.fixture
            def suffix() -> str:
                return '!'


            @pytest.mark.eval(
                Dataset(
                    name='suffix',
                    cases=[Case(name='basic', inputs='hello', expected_output='hello!')],
                    evaluators=[EqualsExpected()],
                ),
                task_factory=True,
            )
            async def test_suffix(suffix: str, *args, **kwargs):
                def task(text: str) -> str:
                    return text + suffix

                return task
            """
        )
    )

    result = _run(pytester)

    result.assert_outcomes(passed=1)


def test_eval_mark_supports_direct_task_methods(pytester: pytest.Pytester) -> None:
    pytester.makepyfile(
        _with_dataset(
            """
            class TestUppercase:
                @pytest.mark.eval(dataset)
                async def test_uppercase(self, text: str) -> str:
                    return text.upper()
            """
        )
    )

    result = _run(pytester)

    result.assert_outcomes(passed=1)
    result.stdout.fnmatch_lines(['*Evaluation Summary: test_uppercase*'])


def test_eval_mark_direct_task_parameters_with_defaults(pytester: pytest.Pytester) -> None:
    pytester.makepyfile(
        _with_dataset(
            """
            @pytest.mark.eval(dataset)
            async def test_uppercase(text: str, suffix: str = '', *args: str, **kwargs: str) -> str:
                return text.upper() + suffix


            class TestUppercase:
                @pytest.mark.eval(dataset)
                def test_uppercase(self, text: str, /, suffix: str = '') -> str:
                    return text.upper() + suffix
            """
        )
    )

    result = _run(pytester)

    result.assert_outcomes(passed=2)


@pytest.mark.parametrize(
    'signature',
    [
        pytest.param('()', id='no-parameters'),
        pytest.param('(text: str, suffix: str)', id='parameter-without-default'),
        pytest.param('(*, text: str)', id='keyword-only-inputs'),
    ],
)
def test_eval_mark_rejects_functions_that_are_not_direct_tasks(pytester: pytest.Pytester, signature: str) -> None:
    pytester.makepyfile(
        _with_dataset(
            f"""
            @pytest.mark.eval(dataset)
            def test_uppercase{signature}:
                return str.upper
            """
        )
    )

    result = _run(pytester)

    assert result.ret != 0
    assert (
        "`pytest.mark.eval` test 'test_uppercase' must take the case inputs as its one positional parameter, "
        'with defaults for any others. To use pytest fixtures, pass `task_factory=True` and return the task.'
    ) in _output(result)


def test_eval_mark_supports_parametrized_task_factory(pytester: pytest.Pytester) -> None:
    pytester.makepyfile(
        _with_dataset(
            """
            @pytest.fixture
            def prefix() -> str:
                return ''


            @pytest.mark.eval(dataset, task_factory=True)
            @pytest.mark.parametrize('method', ['upper', 'lower'])
            def test_case(prefix: str, method: str):
                def task(text: str) -> str:
                    return prefix + getattr(text, method)()

                return task
            """
        )
    )

    result = _run(pytester, '-v')

    result.assert_outcomes(passed=1, failed=1)
    result.stdout.fnmatch_lines(
        [
            '*test_case?upper? PASSED*',
            '*test_case?lower? FAILED*',
            '*Pydantic Evals*',
            '*test_case?upper? -*',
            '*test_case?lower? -*',
        ]
    )


def test_eval_marker_without_dataset_runs_as_ordinary_test(pytester: pytest.Pytester) -> None:
    pytester.makepyfile(
        """
        import pytest


        @pytest.fixture
        def value() -> int:
            return 2


        @pytest.mark.eval
        def test_bare_marker(value: int) -> None:
            assert value == 2


        @pytest.mark.eval('slow')
        def test_marker_with_other_argument(value: int) -> None:
            assert value == 2


        @pytest.mark.eval(speed='slow')
        def test_marker_with_keyword_only(value: int) -> None:
            assert value == 2
        """
    )

    result = _run(pytester)

    result.assert_outcomes(passed=3)
    assert 'Pydantic Evals' not in result.stdout.str()


def test_suite_without_eval_tests_leaves_global_state_alone(
    pytester: pytest.Pytester, monkeypatch: pytest.MonkeyPatch
) -> None:
    logfire = pytest.importorskip('logfire')

    def configure(*args: object, **kwargs: object) -> None:  # pragma: no cover
        raise AssertionError('`logfire.configure` must not be called by the pytest plugin')

    monkeypatch.setattr(logfire, 'configure', configure)
    provider_before = trace.get_tracer_provider()
    pytester.makepyfile(
        """
        def test_plain() -> None:
            assert 1 + 1 == 2
        """
    )

    result = _run(pytester)

    result.assert_outcomes(passed=1)
    assert 'Pydantic Evals' not in result.stdout.str()
    assert trace.get_tracer_provider() is provider_before


def test_eval_mark_does_not_configure_logfire(pytester: pytest.Pytester, monkeypatch: pytest.MonkeyPatch) -> None:
    logfire = pytest.importorskip('logfire')

    def configure(*args: object, **kwargs: object) -> None:  # pragma: no cover
        raise AssertionError('`logfire.configure` must not be called by the pytest plugin')

    monkeypatch.setattr(logfire, 'configure', configure)
    pytester.makepyfile(_with_dataset(_UPPERCASE_TEST))

    result = _run(pytester)

    result.assert_outcomes(passed=1)


def test_eval_report_terminal_summary_can_be_disabled(pytester: pytest.Pytester) -> None:
    pytester.makepyfile(_with_dataset(_UPPERCASE_TEST))

    result = _run(pytester, '--pydantic-evals-report=none')

    result.assert_outcomes(passed=1)
    assert 'Pydantic Evals' not in result.stdout.str()
    assert 'Evaluation Summary' not in result.stdout.str()


def test_eval_report_failures_mode_skips_passing_reports(pytester: pytest.Pytester) -> None:
    pytester.makepyfile(_with_dataset(_UPPERCASE_TEST))

    result = _run(pytester, '--pydantic-evals-report=failures')

    result.assert_outcomes(passed=1)
    assert 'Pydantic Evals' not in result.stdout.str()


def test_eval_report_failures_mode_shows_failing_reports(pytester: pytest.Pytester) -> None:
    pytester.makepyfile(
        _with_dataset(
            """
            failing = Dataset(
                name='uppercase',
                cases=[Case(name='basic', inputs='hello', expected_output='NOPE')],
                evaluators=[EqualsExpected()],
            )


            @pytest.mark.eval(failing)
            async def test_uppercase(text: str) -> str:
                return text.upper()
            """
        )
    )

    result = _run(pytester, '--pydantic-evals-report=failures')

    result.assert_outcomes(failed=1)
    result.stdout.fnmatch_lines(['*Pydantic Evals*'])


def test_eval_mark_passes_evaluate_kwargs(pytester: pytest.Pytester) -> None:
    pytester.makepyfile(
        _with_dataset(
            """
            @pytest.mark.eval(dataset, name='custom', repeat=2)
            async def test_uppercase(text: str) -> str:
                return text.upper()
            """
        )
    )

    result = _run(pytester)

    result.assert_outcomes(passed=1)
    result.stdout.fnmatch_lines(['*Evaluation Summary: custom*', '*basic [[]1/2]*', '*basic [[]2/2]*'])


def test_eval_mark_allows_failures_when_flag_disabled(pytester: pytest.Pytester) -> None:
    pytester.makepyfile(
        _with_dataset(
            """
            from dataclasses import dataclass

            from pydantic_evals.evaluators import Evaluator


            @dataclass
            class Raising(Evaluator):
                def evaluate(self, ctx) -> bool:
                    raise RuntimeError('evaluator boom')


            raising = Dataset(
                name='raising',
                cases=[Case(name='basic', inputs='hello', expected_output='HELLO')],
                evaluators=[EqualsExpected(), Raising()],
            )


            @pytest.mark.eval(raising, fail_on_evaluator_failures=False)
            async def test_uppercase(text: str) -> str:
                return text.upper()
            """
        )
    )

    result = _run(pytester)

    result.assert_outcomes(passed=1)


def test_eval_report_failures_mode_shows_reports_failing_report_check(pytester: pytest.Pytester) -> None:
    pytester.makepyfile(
        _with_dataset(
            """
            from pydantic_evals.reporting import EvaluationReport


            def check(report: EvaluationReport) -> None:
                raise AssertionError('custom check failed')


            @pytest.mark.eval(dataset, report_check=check)
            async def test_uppercase(text: str) -> str:
                return text.upper()
            """
        )
    )

    result = _run(pytester, '--pydantic-evals-report=failures')

    result.assert_outcomes(failed=1)
    result.stdout.fnmatch_lines(['*custom check failed*', '*Pydantic Evals*'])


def _patch_logfire_url(monkeypatch: pytest.MonkeyPatch, url: str | None) -> None:
    logfire = pytest.importorskip('logfire')

    def url_from_eval(report: object) -> str | None:
        return url

    monkeypatch.setattr(logfire, 'url_from_eval', url_from_eval, raising=False)


_LOGFIRE_URL = 'https://logfire-us.pydantic.dev/kludex/potato/evals/uppercase/compare?experiment=abc-def'


def test_terminal_summary_prints_logfire_eval_links(pytester: pytest.Pytester, monkeypatch: pytest.MonkeyPatch) -> None:
    _patch_logfire_url(monkeypatch, _LOGFIRE_URL)
    pytester.makepyfile(_with_dataset(_UPPERCASE_TEST))

    result = _run(pytester, '--color=yes')

    result.assert_outcomes(passed=1)
    output = result.stdout.str()
    assert f'Logfire (uppercase): \033]8;;{_LOGFIRE_URL}\033\\\033[36m{_LOGFIRE_URL}\033[0m\033]8;;\033\\' in output


def test_terminal_summary_prints_plain_logfire_links_without_color(
    pytester: pytest.Pytester, monkeypatch: pytest.MonkeyPatch
) -> None:
    _patch_logfire_url(monkeypatch, _LOGFIRE_URL)
    pytester.makepyfile(_with_dataset(_UPPERCASE_TEST))

    result = _run(pytester, '--color=no')

    result.assert_outcomes(passed=1)
    result.stdout.fnmatch_lines([f'Logfire (uppercase): {_LOGFIRE_URL}'])
    assert '\x1b' not in result.stdout.str()


def test_terminal_summary_skips_logfire_without_a_url(
    pytester: pytest.Pytester, monkeypatch: pytest.MonkeyPatch
) -> None:
    _patch_logfire_url(monkeypatch, None)
    pytester.makepyfile(_with_dataset(_UPPERCASE_TEST))

    result = _run(pytester)

    result.assert_outcomes(passed=1)
    assert 'Logfire (' not in result.stdout.str()


def test_terminal_summary_supports_logfire_without_url_from_eval(
    pytester: pytest.Pytester, monkeypatch: pytest.MonkeyPatch
) -> None:
    logfire = pytest.importorskip('logfire')
    monkeypatch.delattr(logfire, 'url_from_eval', raising=False)
    pytester.makepyfile(_with_dataset(_UPPERCASE_TEST))

    result = _run(pytester)

    result.assert_outcomes(passed=1)
    assert 'Logfire (' not in result.stdout.str()


def test_terminal_summary_supports_missing_logfire(pytester: pytest.Pytester, monkeypatch: pytest.MonkeyPatch) -> None:
    real_import = builtins.__import__

    def import_without_logfire(name: str, *args: Any, **kwargs: Any) -> Any:
        if name == 'logfire':
            raise ImportError('logfire is not installed')
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, '__import__', import_without_logfire)
    pytester.makepyfile(_with_dataset(_UPPERCASE_TEST))

    result = _run(pytester)

    result.assert_outcomes(passed=1)
    assert 'Pydantic Evals' in result.stdout.str()
    assert 'Logfire (' not in result.stdout.str()


def test_eval_mark_rejects_parametrize_for_direct_tasks(pytester: pytest.Pytester) -> None:
    pytester.makepyfile(
        _with_dataset(
            """
            @pytest.mark.eval(dataset)
            @pytest.mark.parametrize('value', [1, 2])
            async def test_uppercase(text: str, value: int) -> str:
                return text.upper()
            """
        )
    )

    result = _run(pytester)

    assert result.ret != 0
    assert (
        '`pytest.mark.eval` can only be combined with `pytest.mark.parametrize` when `task_factory=True`.'
    ) in _output(result)


def test_eval_mark_rejects_class_parametrize_for_direct_tasks(pytester: pytest.Pytester) -> None:
    pytester.makepyfile(
        _with_dataset(
            """
            @pytest.mark.parametrize('value', [1, 2])
            class TestUppercase:
                @pytest.mark.eval(dataset)
                async def test_uppercase(self, text: str, value: int = 0) -> str:
                    return text.upper()
            """
        )
    )

    result = _run(pytester)

    assert result.ret != 0
    assert (
        '`pytest.mark.eval` can only be combined with `pytest.mark.parametrize` when `task_factory=True`.'
    ) in _output(result)


@pytest.mark.parametrize(
    'tests',
    [
        pytest.param(
            """
            @pytest.mark.eval(dataset)
            class TestUppercase:
                async def test_uppercase(self, text: str) -> str:
                    return text.upper()
            """,
            id='class',
        ),
        pytest.param(
            """
            pytestmark = pytest.mark.eval(dataset)


            async def test_uppercase(text: str) -> str:
                return text.upper()
            """,
            id='module',
        ),
    ],
)
def test_eval_mark_must_be_on_the_test_function(pytester: pytest.Pytester, tests: str) -> None:
    pytester.makepyfile(_with_dataset(tests))

    result = _run(pytester)

    assert result.ret != 0
    assert (
        "`pytest.mark.eval` must be applied to each test function, not to the class or module of 'test_uppercase'."
    ) in _output(result)


def test_eval_mark_failure_leaves_the_report_to_the_terminal_summary(pytester: pytest.Pytester) -> None:
    pytester.makepyfile(
        _with_dataset(
            """
            @pytest.mark.eval(dataset)
            async def test_uppercase(text: str) -> str:
                return text.lower()
            """
        )
    )

    result = _run(pytester, '-rN')

    result.assert_outcomes(failed=1)
    # The report table is shown once, in the summary, rather than in the failure message as well.
    assert result.stdout.str().count('Evaluation Summary') == 1


def test_eval_mark_failure_shows_the_report_when_the_summary_is_off(pytester: pytest.Pytester) -> None:
    pytester.makepyfile(
        _with_dataset(
            """
            @pytest.mark.eval(dataset)
            async def test_uppercase(text: str) -> str:
                return text.lower()
            """
        )
    )

    # `-rN` leaves out the short test summary, which repeats the whole failure message on CI.
    result = _run(pytester, '--pydantic-evals-report=none', '-rN')

    result.assert_outcomes(failed=1)
    assert 'Pydantic Evals' not in result.stdout.str()
    assert result.stdout.str().count('Evaluation Summary') == 1


def test_eval_mark_rejects_multiple_markers(pytester: pytest.Pytester) -> None:
    pytester.makepyfile(
        _with_dataset(
            """
            @pytest.mark.eval(dataset)
            @pytest.mark.eval(dataset)
            async def test_uppercase(text: str) -> str:
                return text.upper()
            """
        )
    )

    result = _run(pytester)

    assert result.ret != 0
    assert 'Only one `pytest.mark.eval` marker can be applied to a test.' in _output(result)


def test_eval_mark_requires_single_positional_argument(pytester: pytest.Pytester) -> None:
    pytester.makepyfile(
        _with_dataset(
            """
            @pytest.mark.eval(dataset, dataset)
            async def test_uppercase(text: str) -> str:
                return text.upper()
            """
        )
    )

    result = _run(pytester)

    assert result.ret != 0
    assert '`pytest.mark.eval` requires exactly one positional argument: the dataset.' in _output(result)


def test_eval_mark_rejects_unknown_kwargs(pytester: pytest.Pytester) -> None:
    pytester.makepyfile(
        _with_dataset(
            """
            @pytest.mark.eval(dataset, bogus=1, nope=2)
            async def test_uppercase(text: str) -> str:
                return text.upper()
            """
        )
    )

    result = _run(pytester)

    assert result.ret != 0
    assert 'Unexpected `pytest.mark.eval` keyword argument(s): bogus, nope.' in _output(result)


def test_eval_mark_rejects_invalid_min_assertion_pass_rate(pytester: pytest.Pytester) -> None:
    pytester.makepyfile(
        _with_dataset(
            """
            @pytest.mark.eval(dataset, min_assertion_pass_rate=2.0)
            async def test_uppercase(text: str) -> str:
                return text.upper()
            """
        )
    )

    result = _run(pytester)

    assert result.ret != 0
    assert '`min_assertion_pass_rate` must be between 0 and 1.' in _output(result)


def test_eval_mark_rejects_non_boolean_task_factory(pytester: pytest.Pytester) -> None:
    pytester.makepyfile(
        _with_dataset(
            """
            @pytest.mark.eval(dataset, task_factory='yes')
            def test_uppercase():
                return str.upper
            """
        )
    )

    result = _run(pytester)

    assert result.ret != 0
    assert '`pytest.mark.eval` keyword argument `task_factory` must be a boolean.' in _output(result)


def test_eval_mark_task_factory_must_return_callable(pytester: pytest.Pytester) -> None:
    pytester.makepyfile(
        _with_dataset(
            """
            @pytest.mark.eval(dataset, task_factory=True)
            def test_uppercase():
                return 'not callable'
            """
        )
    )

    result = _run(pytester)

    assert result.ret != 0
    assert 'A `pytest.mark.eval(..., task_factory=True)` test must return the task callable.' in _output(result)


def test_eval_mark_leaves_test_function_signature_alone(pytester: pytest.Pytester) -> None:
    pytester.makepyfile(
        _with_dataset(
            _UPPERCASE_TEST
            + """

def test_signature_after_collection() -> None:
    import inspect

    assert list(inspect.signature(test_uppercase).parameters) == ['text']
"""
        )
    )

    result = _run(pytester)

    result.assert_outcomes(passed=2)


_ASYNC_EVAL_TESTS = """
@pytest.fixture
def anyio_backend() -> str:
    return 'asyncio'


@pytest.mark.eval(dataset)
async def test_uppercase(text: str) -> str:
    return text.upper()


@pytest.mark.eval(
    Dataset(name='wrong', cases=[Case(name='basic', inputs='hello', expected_output='WRONG')], evaluators=[EqualsExpected()]),
    task_factory=True,
)
async def test_factory():
    async def task(text: str) -> str:
        return text.upper()

    return task
"""


@pytest.mark.parametrize(
    ('ini', 'module_mark'),
    [
        pytest.param('anyio_mode = auto', '', id='anyio-auto-mode'),
        pytest.param('', 'pytestmark = pytest.mark.anyio', id='anyio-marker'),
    ],
)
def test_eval_mark_runs_async_tests_under_anyio(pytester: pytest.Pytester, ini: str, module_mark: str) -> None:
    """anyio's `tryfirst` hooks run every coroutine test it claims, so an `async def` eval test must not be claimed.

    Claimed, the direct task would be called without its inputs, and the task factory would pass without evaluating.
    """
    pytester.makeini(f'[pytest]\n{ini}\n')
    pytester.makepyfile(_with_dataset(module_mark + '\n' + _ASYNC_EVAL_TESTS))

    result = _run(pytester, '--pydantic-evals-report=none')

    result.assert_outcomes(passed=1, failed=1)
    result.stdout.fnmatch_lines(['*_ test_factory _*', '*- 1 failed assertion'])


def test_eval_mark_task_factory_shares_the_async_fixtures_loop(pytester: pytest.Pytester) -> None:
    """Under anyio, an async fixture runs on anyio's loop, so the task it builds must run there too."""
    pytester.makeini('[pytest]\nanyio_mode = auto\n')
    pytester.makepyfile(
        _with_dataset(
            """
            import asyncio


            @pytest.fixture
            def anyio_backend() -> str:
                return 'asyncio'


            @pytest.fixture
            async def fixture_loop() -> asyncio.AbstractEventLoop:
                return asyncio.get_running_loop()


            @pytest.mark.eval(dataset, task_factory=True)
            async def test_factory(fixture_loop: asyncio.AbstractEventLoop):
                async def task(text: str) -> str:
                    assert asyncio.get_running_loop() is fixture_loop
                    return text.upper()

                return task
            """
        )
    )

    result = _run(pytester, '--pydantic-evals-report=none')

    result.assert_outcomes(passed=1)


@pytest.mark.subprocess(reason='`pytest-xdist` runs the eval tests in worker processes')
def test_terminal_summary_shows_reports_from_xdist_workers(pytester: pytest.Pytester) -> None:
    pytest.importorskip('xdist')
    pytester.makepyfile(
        _with_dataset(
            _UPPERCASE_TEST
            + """

@pytest.mark.eval(Dataset(name='wrong', cases=[Case(inputs='hello', expected_output='NOPE')], evaluators=[EqualsExpected()]))
async def test_wrong(text: str) -> str:
    return text.upper()
"""
        )
    )

    result = _run(pytester, '-p', 'xdist', '-n', '2', '--pydantic-evals-report=failures')

    result.assert_outcomes(passed=1, failed=1)
    output = result.stdout.str()
    assert '= Pydantic Evals =' in output
    assert 'Evaluation Summary: test_wrong' in output.split('= Pydantic Evals =')[1]
    assert 'Evaluation Summary: test_uppercase' not in output
