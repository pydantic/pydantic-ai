"""Pytest integration for Pydantic Evals."""

from __future__ import annotations

import functools
import inspect
import weakref
from collections.abc import Awaitable, Callable, Generator
from dataclasses import dataclass
from types import FunctionType
from typing import TYPE_CHECKING, Any, TypeAlias, TypeGuard

import pytest
from typing_extensions import TypedDict, TypeVar

from .dataset import Case, Dataset
from .reporting import EvaluationReport

if TYPE_CHECKING:
    from _pytest.terminal import TerminalReporter

    from pydantic_ai.retries import RetryConfig

    from .lifecycle import CaseLifecycle

__all__ = ('assert_evaluation_passes', 'assert_evaluation_passes_sync')

InputsT = TypeVar('InputsT', default=Any)
OutputT = TypeVar('OutputT', default=Any)
MetadataT = TypeVar('MetadataT', default=Any)

EvalTask: TypeAlias = Callable[[InputsT], Awaitable[OutputT]] | Callable[[InputsT], OutputT]
ReportCheck: TypeAlias = Callable[[EvaluationReport[InputsT, OutputT, MetadataT]], None]

_EVALUATE_KWARGS = {
    'name',
    'max_concurrency',
    'progress',
    'retry_task',
    'retry_evaluators',
    'task_name',
    'metadata',
    'repeat',
    'lifecycle',
    'task_timeout',
}
_CONFIG_KWARGS = {
    'min_assertion_pass_rate',
    'require_assertions',
    'fail_on_task_failures',
    'fail_on_evaluator_failures',
    'fail_on_report_evaluator_failures',
    'include_input',
    'include_metadata',
    'include_output',
    'include_expected_output',
    'include_reasons',
    'include_error_stacktrace',
    'report_check',
}
_MARKER_KWARGS = _EVALUATE_KWARGS | _CONFIG_KWARGS | {'task_factory'}
_EVAL_REPORT_OPTION = '--pydantic-evals-report'

_STAND_INS: weakref.WeakSet[FunctionType] = weakref.WeakSet()
"""The functions pytest collects in place of `pytest.mark.eval` test functions; see `pytest_pycollect_makeitem`."""


class _EvalReportSummary(TypedDict):
    """What the terminal summary shows for an eval test, carried on its test report.

    It's rendered where the test runs and holds only plain values, so `pytest-xdist` can ship it from a worker to the
    controller, which writes the terminal summary.
    """

    dataset_name: str
    rendered: str
    logfire_url: str | None


_REPORT_SUMMARY_ATTR = 'pydantic_evals_report'
"""The attribute of an eval test's call-phase `TestReport` that holds its `_EvalReportSummary`."""

_ITEM_SUMMARY_KEY: pytest.StashKey[_EvalReportSummary] = pytest.StashKey()


@dataclass(kw_only=True)
class _EvalReportEntry:
    nodeid: str
    summary: _EvalReportSummary
    failed: bool
    """Whether the test failed on the report, by its criteria or its `report_check`."""


class _EvalReportCollector:
    """Collects the eval reports for the terminal summary, from test reports that may come from `pytest-xdist` workers."""

    def __init__(self) -> None:
        self.entries: list[_EvalReportEntry] = []

    def pytest_runtest_logreport(self, report: pytest.TestReport) -> None:
        summary: _EvalReportSummary | None = getattr(report, _REPORT_SUMMARY_ATTR, None)
        if summary is not None:
            # Nothing runs after the evaluation, so a failed eval test failed on its report.
            self.entries.append(_EvalReportEntry(nodeid=report.nodeid, summary=summary, failed=report.failed))


_EVAL_REPORTS_KEY: pytest.StashKey[_EvalReportCollector] = pytest.StashKey()


@dataclass(kw_only=True)
class _EvaluationTestConfig:
    min_assertion_pass_rate: float | None = 1.0
    require_assertions: bool = True
    fail_on_task_failures: bool = True
    fail_on_evaluator_failures: bool = True
    fail_on_report_evaluator_failures: bool = True
    include_input: bool = False
    include_metadata: bool = False
    include_output: bool = True
    include_expected_output: bool = True
    include_reasons: bool = True
    include_error_stacktrace: bool = False
    report_check: ReportCheck[Any, Any, Any] | None = None

    def __post_init__(self) -> None:
        if self.min_assertion_pass_rate is not None and not 0 <= self.min_assertion_pass_rate <= 1:
            raise ValueError('`min_assertion_pass_rate` must be between 0 and 1.')


@dataclass(kw_only=True)
class _EvalMarkConfig:
    dataset: Dataset[Any, Any, Any]
    test_config: _EvaluationTestConfig
    evaluate_kwargs: dict[str, Any]
    task_factory: bool


async def assert_evaluation_passes(
    dataset: Dataset[InputsT, OutputT, MetadataT],
    task: EvalTask[InputsT, OutputT],
    *,
    min_assertion_pass_rate: float | None = 1.0,
    require_assertions: bool = True,
    fail_on_task_failures: bool = True,
    fail_on_evaluator_failures: bool = True,
    fail_on_report_evaluator_failures: bool = True,
    include_input: bool = False,
    include_metadata: bool = False,
    include_output: bool = True,
    include_expected_output: bool = True,
    include_reasons: bool = True,
    include_error_stacktrace: bool = False,
    report_check: ReportCheck[InputsT, OutputT, MetadataT] | None = None,
    name: str | None = None,
    max_concurrency: int | None = None,
    progress: bool = False,
    retry_task: RetryConfig | None = None,
    retry_evaluators: RetryConfig | None = None,
    task_name: str | None = None,
    metadata: dict[str, Any] | None = None,
    repeat: int = 1,
    lifecycle: (
        type[CaseLifecycle[InputsT, OutputT, MetadataT]]
        | Callable[[Case[InputsT, OutputT, MetadataT]], CaseLifecycle[InputsT, OutputT, MetadataT]]
        | None
    ) = None,
    task_timeout: float | None = None,
) -> EvaluationReport[InputsT, OutputT, MetadataT]:
    """Run an evaluation and fail the current pytest test if the report does not satisfy the criteria.

    Args:
        dataset: The dataset to evaluate.
        task: The task to evaluate each case with, as for [`Dataset.evaluate`][pydantic_evals.dataset.Dataset.evaluate].
        min_assertion_pass_rate: The share of assertions, from 0 to 1, that must pass. Defaults to all of them.
            `None` skips the check. A run without assertions has no pass rate to check, so `require_assertions`
            alone decides whether it fails.
        require_assertions: Whether the run fails when the evaluators produce no assertions.
        fail_on_task_failures: Whether the run fails when the task raises on any case.
        fail_on_evaluator_failures: Whether the run fails when a case evaluator raises.
        fail_on_report_evaluator_failures: Whether the run fails when a report evaluator raises.
        include_input: Whether the report in the failure message shows each case's inputs.
        include_metadata: Whether the report in the failure message shows each case's metadata.
        include_output: Whether the report in the failure message shows each case's output.
        include_expected_output: Whether the report in the failure message shows each case's expected output.
        include_reasons: Whether the failure message shows the reasons assertions give.
        include_error_stacktrace: Whether the report in the failure message shows task failures' stack traces.
        report_check: A function that's called with the report once the criteria above pass, for checks of your
            own; it fails the test by raising, for example with `assert`.
        name: Passed to [`Dataset.evaluate`][pydantic_evals.dataset.Dataset.evaluate].
        max_concurrency: Passed to [`Dataset.evaluate`][pydantic_evals.dataset.Dataset.evaluate].
        progress: Passed to [`Dataset.evaluate`][pydantic_evals.dataset.Dataset.evaluate]; off by default here.
        retry_task: Passed to [`Dataset.evaluate`][pydantic_evals.dataset.Dataset.evaluate].
        retry_evaluators: Passed to [`Dataset.evaluate`][pydantic_evals.dataset.Dataset.evaluate].
        task_name: Passed to [`Dataset.evaluate`][pydantic_evals.dataset.Dataset.evaluate].
        metadata: Passed to [`Dataset.evaluate`][pydantic_evals.dataset.Dataset.evaluate].
        repeat: Passed to [`Dataset.evaluate`][pydantic_evals.dataset.Dataset.evaluate].
        lifecycle: Passed to [`Dataset.evaluate`][pydantic_evals.dataset.Dataset.evaluate].
        task_timeout: Passed to [`Dataset.evaluate`][pydantic_evals.dataset.Dataset.evaluate].

    Returns:
        The evaluation report, when it meets the criteria.
    """
    report = await dataset.evaluate(
        task,
        name=name,
        max_concurrency=max_concurrency,
        progress=progress,
        retry_task=retry_task,
        retry_evaluators=retry_evaluators,
        task_name=task_name,
        metadata=metadata,
        repeat=repeat,
        lifecycle=lifecycle,
        task_timeout=task_timeout,
    )
    _assert_report_passes(
        report,
        _EvaluationTestConfig(
            min_assertion_pass_rate=min_assertion_pass_rate,
            require_assertions=require_assertions,
            fail_on_task_failures=fail_on_task_failures,
            fail_on_evaluator_failures=fail_on_evaluator_failures,
            fail_on_report_evaluator_failures=fail_on_report_evaluator_failures,
            include_input=include_input,
            include_metadata=include_metadata,
            include_output=include_output,
            include_expected_output=include_expected_output,
            include_reasons=include_reasons,
            include_error_stacktrace=include_error_stacktrace,
            report_check=report_check,
        ),
    )
    return report


def assert_evaluation_passes_sync(
    dataset: Dataset[InputsT, OutputT, MetadataT],
    task: EvalTask[InputsT, OutputT],
    *,
    min_assertion_pass_rate: float | None = 1.0,
    require_assertions: bool = True,
    fail_on_task_failures: bool = True,
    fail_on_evaluator_failures: bool = True,
    fail_on_report_evaluator_failures: bool = True,
    include_input: bool = False,
    include_metadata: bool = False,
    include_output: bool = True,
    include_expected_output: bool = True,
    include_reasons: bool = True,
    include_error_stacktrace: bool = False,
    report_check: ReportCheck[InputsT, OutputT, MetadataT] | None = None,
    name: str | None = None,
    max_concurrency: int | None = None,
    progress: bool = False,
    retry_task: RetryConfig | None = None,
    retry_evaluators: RetryConfig | None = None,
    task_name: str | None = None,
    metadata: dict[str, Any] | None = None,
    repeat: int = 1,
    lifecycle: (
        type[CaseLifecycle[InputsT, OutputT, MetadataT]]
        | Callable[[Case[InputsT, OutputT, MetadataT]], CaseLifecycle[InputsT, OutputT, MetadataT]]
        | None
    ) = None,
    task_timeout: float | None = None,
) -> EvaluationReport[InputsT, OutputT, MetadataT]:
    """Run an evaluation synchronously and fail the current pytest test if the report does not satisfy the criteria.

    Args:
        dataset: The dataset to evaluate.
        task: The task to evaluate each case with, as for [`Dataset.evaluate`][pydantic_evals.dataset.Dataset.evaluate].
        min_assertion_pass_rate: The share of assertions, from 0 to 1, that must pass. Defaults to all of them.
            `None` skips the check. A run without assertions has no pass rate to check, so `require_assertions`
            alone decides whether it fails.
        require_assertions: Whether the run fails when the evaluators produce no assertions.
        fail_on_task_failures: Whether the run fails when the task raises on any case.
        fail_on_evaluator_failures: Whether the run fails when a case evaluator raises.
        fail_on_report_evaluator_failures: Whether the run fails when a report evaluator raises.
        include_input: Whether the report in the failure message shows each case's inputs.
        include_metadata: Whether the report in the failure message shows each case's metadata.
        include_output: Whether the report in the failure message shows each case's output.
        include_expected_output: Whether the report in the failure message shows each case's expected output.
        include_reasons: Whether the failure message shows the reasons assertions give.
        include_error_stacktrace: Whether the report in the failure message shows task failures' stack traces.
        report_check: A function that's called with the report once the criteria above pass, for checks of your
            own; it fails the test by raising, for example with `assert`.
        name: Passed to [`Dataset.evaluate`][pydantic_evals.dataset.Dataset.evaluate].
        max_concurrency: Passed to [`Dataset.evaluate`][pydantic_evals.dataset.Dataset.evaluate].
        progress: Passed to [`Dataset.evaluate`][pydantic_evals.dataset.Dataset.evaluate]; off by default here.
        retry_task: Passed to [`Dataset.evaluate`][pydantic_evals.dataset.Dataset.evaluate].
        retry_evaluators: Passed to [`Dataset.evaluate`][pydantic_evals.dataset.Dataset.evaluate].
        task_name: Passed to [`Dataset.evaluate`][pydantic_evals.dataset.Dataset.evaluate].
        metadata: Passed to [`Dataset.evaluate`][pydantic_evals.dataset.Dataset.evaluate].
        repeat: Passed to [`Dataset.evaluate`][pydantic_evals.dataset.Dataset.evaluate].
        lifecycle: Passed to [`Dataset.evaluate`][pydantic_evals.dataset.Dataset.evaluate].
        task_timeout: Passed to [`Dataset.evaluate`][pydantic_evals.dataset.Dataset.evaluate].

    Returns:
        The evaluation report, when it meets the criteria.
    """
    report = dataset.evaluate_sync(
        task,
        name=name,
        max_concurrency=max_concurrency,
        progress=progress,
        retry_task=retry_task,
        retry_evaluators=retry_evaluators,
        task_name=task_name,
        metadata=metadata,
        repeat=repeat,
        lifecycle=lifecycle,
        task_timeout=task_timeout,
    )
    _assert_report_passes(
        report,
        _EvaluationTestConfig(
            min_assertion_pass_rate=min_assertion_pass_rate,
            require_assertions=require_assertions,
            fail_on_task_failures=fail_on_task_failures,
            fail_on_evaluator_failures=fail_on_evaluator_failures,
            fail_on_report_evaluator_failures=fail_on_report_evaluator_failures,
            include_input=include_input,
            include_metadata=include_metadata,
            include_output=include_output,
            include_expected_output=include_expected_output,
            include_reasons=include_reasons,
            include_error_stacktrace=include_error_stacktrace,
            report_check=report_check,
        ),
    )
    return report


def pytest_addoption(parser: pytest.Parser) -> None:
    group = parser.getgroup('pydantic-evals')
    group.addoption(
        _EVAL_REPORT_OPTION,
        choices=('all', 'failures', 'none'),
        default='all',
        help='Control pydantic-evals report rendering in the pytest terminal summary.',
    )


def pytest_configure(config: pytest.Config) -> None:
    collector = _EvalReportCollector()
    config.stash[_EVAL_REPORTS_KEY] = collector
    config.pluginmanager.register(collector, 'pydantic-evals-reports')
    config.addinivalue_line(
        'markers',
        (
            'eval(dataset, *, task_factory=False, ...): run a pydantic-evals dataset as a pytest test. '
            'By default the marked function is used as the task and receives each case input. '
            'Use task_factory=True when the function should receive pytest fixtures and return the task callable.'
        ),
    )


def pytest_pycollect_makeitem(
    collector: pytest.Module | pytest.Class, name: str, obj: object
) -> pytest.Collector | pytest.Item | list[pytest.Collector | pytest.Item] | None:
    if not isinstance(obj, FunctionType) or obj in _STAND_INS:
        return None

    eval_mark = _get_eval_mark(obj)
    if eval_mark is None:
        if any(_is_plugin_eval_mark(mark) for mark in collector.iter_markers('eval')):
            raise pytest.UsageError(
                f'`pytest.mark.eval` must be applied to each test function, not to the class or module of {name!r}.'
            )
        return None

    config = _parse_eval_mark(eval_mark)
    inputs_parameter: str | None = None
    if not config.task_factory:
        if _has_parametrize_mark(obj) or any(collector.iter_markers('parametrize')):
            raise pytest.UsageError(
                '`pytest.mark.eval` can only be combined with `pytest.mark.parametrize` when `task_factory=True`.'
            )
        inputs_parameter = _direct_task_inputs_parameter(obj)
        if inputs_parameter is None:
            raise pytest.UsageError(
                f'`pytest.mark.eval` test {name!r} must take the case inputs as its one positional parameter, '
                'with defaults for any others. To use pytest fixtures, pass `task_factory=True` and return the task.'
            )

    # pytest requests a fixture for each parameter of a test function without a default, but a direct task's inputs
    # parameter takes each case's inputs, which the plugin passes in. So pytest collects the test from a stand-in
    # without that parameter, which leaves the test function itself unchanged. The items it makes still run the test
    # function.
    stand_in = _stand_in(obj, inputs_parameter=inputs_parameter)
    _STAND_INS.add(stand_in)
    return collector.ihook.pytest_pycollect_makeitem(collector=collector, name=name, obj=stand_in)


@pytest.hookimpl(wrapper=True)
def pytest_pyfunc_call(pyfuncitem: pytest.Function) -> Generator[None, object | None, object | None]:
    # Plugins that run coroutine tests, like anyio, claim them in a `tryfirst` `pytest_pyfunc_call`. While this
    # wrapper runs, an eval test's call object is a synchronous function that evaluates the dataset, so they leave it
    # to pytest, which calls it with the test's fixtures.
    function: object = pyfuncitem.obj
    eval_mark = _get_eval_mark(function)
    if eval_mark is None or not callable(function):
        return (yield)

    pyfuncitem.obj = functools.partial(_evaluate, pyfuncitem, function, _parse_eval_mark(eval_mark))
    try:
        return (yield)
    finally:
        pyfuncitem.obj = function


def _evaluate(
    pyfuncitem: pytest.Function, function: Callable[..., Any], config: _EvalMarkConfig, /, **fixtures: Any
) -> None:
    task = _call_task_factory(function, fixtures) if config.task_factory else function

    report = config.dataset.evaluate_sync(task, **config.evaluate_kwargs)
    pyfuncitem.stash[_ITEM_SUMMARY_KEY] = _summarize(config.dataset.name, report, config.test_config)
    # The terminal summary shows a failed eval test's report unless it's turned off, so the failure message needn't.
    in_summary = pyfuncitem.config.getoption(_EVAL_REPORT_OPTION) != 'none'
    _assert_report_passes(report, config.test_config, include_report=not in_summary)


@pytest.hookimpl(wrapper=True)
def pytest_runtest_makereport(
    item: pytest.Item, call: pytest.CallInfo[None]
) -> Generator[None, pytest.TestReport, pytest.TestReport]:
    report = yield
    if call.when == 'call' and (summary := item.stash.get(_ITEM_SUMMARY_KEY, None)) is not None:
        setattr(report, _REPORT_SUMMARY_ATTR, summary)
    return report


def _stand_in(function: FunctionType, *, inputs_parameter: str | None) -> FunctionType:
    """A function with `function`'s name and marks, and its parameters but a direct task's inputs."""
    stand_in = FunctionType(_never_called.__code__, function.__globals__)
    functools.update_wrapper(stand_in, function)
    parameters = inspect.signature(function).parameters.values()
    stand_in.__signature__ = inspect.Signature([p for p in parameters if p.name != inputs_parameter])
    return stand_in


def _never_called(*args: Any, **kwargs: Any) -> None:  # pragma: no cover
    raise AssertionError('pytest runs the `pytest.mark.eval` test function, not the stand-in it collected.')


def pytest_terminal_summary(terminalreporter: TerminalReporter, exitstatus: int, config: pytest.Config) -> None:
    report_mode = config.getoption(_EVAL_REPORT_OPTION)
    if report_mode == 'none':
        return

    entries = config.stash[_EVAL_REPORTS_KEY].entries
    if report_mode == 'failures':
        entries = [entry for entry in entries if entry.failed]
    if not entries:
        return

    terminalreporter.section('Pydantic Evals')
    for entry in entries:
        terminalreporter.write_sep('-', entry.nodeid)
        terminalreporter.write_line(entry.summary['rendered'])
        if url := entry.summary['logfire_url']:
            link = _terminal_hyperlink(url) if terminalreporter.hasmarkup else url
            terminalreporter.write_line(f'Logfire ({entry.summary["dataset_name"]}): {link}')
            terminalreporter.write_line('')


def _summarize(
    dataset_name: str, report: EvaluationReport[Any, Any, Any], config: _EvaluationTestConfig
) -> _EvalReportSummary:
    return _EvalReportSummary(
        dataset_name=dataset_name,
        rendered=report.render(
            width=120,
            include_input=config.include_input,
            include_metadata=config.include_metadata,
            include_output=config.include_output,
            include_expected_output=config.include_expected_output,
            include_reasons=config.include_reasons,
            include_error_stacktrace=config.include_error_stacktrace,
        ),
        logfire_url=_logfire_eval_url(report),
    )


def _logfire_eval_url(report: EvaluationReport[Any, Any, Any]) -> str | None:
    """The Logfire page of this evaluation run, when Logfire is configured to send it there."""
    try:
        import logfire
    except ImportError:
        return None

    # `logfire.url_from_eval` is newer than the oldest `logfire` this package supports.
    url_from_eval: Callable[[EvaluationReport[Any, Any, Any]], str | None] | None = getattr(
        logfire, 'url_from_eval', None
    )
    return None if url_from_eval is None else url_from_eval(report)


def _terminal_hyperlink(url: str) -> str:
    """`url` as a clickable link in a terminal that supports OSC 8 hyperlinks, colored like pytest's own markup."""
    return f'\033]8;;{url}\033\\\033[36m{url}\033[0m\033]8;;\033\\'


def _call_task_factory(factory: Callable[..., Any], fixtures: dict[str, Any]) -> EvalTask[Any, Any]:
    task = factory(**fixtures)
    if inspect.isawaitable(task):
        from ._utils import get_event_loop

        task = get_event_loop().run_until_complete(task)
    if not callable(task):
        raise TypeError('A `pytest.mark.eval(..., task_factory=True)` test must return the task callable.')
    return task


def _assert_report_passes(
    report: EvaluationReport[InputsT, OutputT, MetadataT], config: _EvaluationTestConfig, *, include_report: bool = True
) -> None:
    problems = _collect_report_problems(report, config)
    if problems:
        pytest.fail(_format_failure_message(report, config, problems, include_report=include_report), pytrace=False)
    if config.report_check is not None:
        config.report_check(report)


def _collect_report_problems(report: EvaluationReport[Any, Any, Any], config: _EvaluationTestConfig) -> list[str]:
    problems: list[str] = []

    if config.fail_on_task_failures and report.failures:
        problems.append(_pluralize(len(report.failures), 'task failure'))

    problems.extend(_assertion_problems(report, config))

    n_evaluator_failures = sum(len(case.evaluator_failures) for case in report.cases)
    if config.fail_on_evaluator_failures and n_evaluator_failures:
        problems.append(_pluralize(n_evaluator_failures, 'evaluator failure'))

    if config.fail_on_report_evaluator_failures and report.report_evaluator_failures:
        problems.append(_pluralize(len(report.report_evaluator_failures), 'report evaluator failure'))

    return problems


def _assertion_problems(report: EvaluationReport[Any, Any, Any], config: _EvaluationTestConfig) -> list[str]:
    problems: list[str] = []
    n_assertions, n_failed_assertions = _count_assertions(report)
    if config.require_assertions and n_assertions == 0:
        problems.append('no assertions were produced')
    if config.min_assertion_pass_rate is None:
        return problems

    averages = report.averages()
    # Without assertions there's no pass rate to check: `require_assertions` alone decides that case.
    assertion_pass_rate = averages.assertions if averages is not None else None
    if assertion_pass_rate is not None and assertion_pass_rate < config.min_assertion_pass_rate:
        # A pass rate below the minimum means at least one assertion failed.
        problems.append(
            f'assertion pass rate {assertion_pass_rate:.2f} is below required {config.min_assertion_pass_rate:.2f}'
        )
        problems.append(_pluralize(n_failed_assertions, 'failed assertion'))
    return problems


def _format_failure_message(
    report: EvaluationReport[Any, Any, Any], config: _EvaluationTestConfig, problems: list[str], *, include_report: bool
) -> str:
    lines = [f'Evaluation {report.name!r} failed pytest criteria:', '']
    lines.extend(f'- {problem}' for problem in problems)
    failed_assertions = _failed_assertion_lines(report, include_reasons=config.include_reasons)
    if failed_assertions:
        lines.append('')
        lines.append('Failed assertions:')
        lines.extend(f'- {line}' for line in failed_assertions[:10])
        if len(failed_assertions) > 10:
            lines.append(f'- ... {len(failed_assertions) - 10} more')
    if not include_report:
        return '\n'.join(lines)
    lines.append('')
    lines.append(
        report.render(
            width=120,
            include_input=config.include_input,
            include_metadata=config.include_metadata,
            include_output=config.include_output,
            include_expected_output=config.include_expected_output,
            include_reasons=config.include_reasons,
            include_error_stacktrace=config.include_error_stacktrace,
        )
    )
    return '\n'.join(lines)


def _count_assertions(report: EvaluationReport[Any, Any, Any]) -> tuple[int, int]:
    n_assertions = 0
    n_failed_assertions = 0
    for case in report.cases:
        n_assertions += len(case.assertions)
        n_failed_assertions += sum(not assertion.value for assertion in case.assertions.values())
    return n_assertions, n_failed_assertions


def _failed_assertion_lines(report: EvaluationReport[Any, Any, Any], *, include_reasons: bool) -> list[str]:
    lines: list[str] = []
    for case in report.cases:
        for assertion in case.assertions.values():
            if assertion.value:
                continue
            line = f'{case.name}: {assertion.name}'
            if include_reasons and assertion.reason:
                line += f' - {assertion.reason}'
            lines.append(line)
    return lines


def _pluralize(count: int, singular: str) -> str:
    return f'{count} {singular}' if count == 1 else f'{count} {singular}s'


def _get_eval_mark(obj: object) -> pytest.Mark | None:
    """The function's own `pytest.mark.eval(dataset, ...)` marker, if it has one.

    An `eval` marker whose first argument isn't a `Dataset` belongs to the project, not this plugin, so the test is
    left as it is: a project that enables the plugin can have an `eval` marker of its own.
    """
    marks = getattr(obj, 'pytestmark', ())
    eval_marks = [mark for mark in marks if isinstance(mark, pytest.Mark) and _is_plugin_eval_mark(mark)]
    if len(eval_marks) > 1:
        raise pytest.UsageError('Only one `pytest.mark.eval` marker can be applied to a test.')
    return eval_marks[0] if eval_marks else None


def _parse_eval_mark(mark: pytest.Mark) -> _EvalMarkConfig:
    if len(mark.args) != 1:
        raise pytest.UsageError('`pytest.mark.eval` requires exactly one positional argument: the dataset.')
    dataset: Dataset[Any, Any, Any] = mark.args[0]

    unknown_kwargs = set(mark.kwargs) - _MARKER_KWARGS
    if unknown_kwargs:
        unknown = ', '.join(sorted(unknown_kwargs))
        raise pytest.UsageError(f'Unexpected `pytest.mark.eval` keyword argument(s): {unknown}.')

    config_kwargs = {key: value for key, value in mark.kwargs.items() if key in _CONFIG_KWARGS}
    evaluate_kwargs = {key: value for key, value in mark.kwargs.items() if key in _EVALUATE_KWARGS}
    evaluate_kwargs.setdefault('progress', False)
    try:
        test_config = _EvaluationTestConfig(**config_kwargs)
    except ValueError as e:
        raise pytest.UsageError(str(e)) from e
    task_factory = mark.kwargs.get('task_factory', False)
    if not isinstance(task_factory, bool):
        raise pytest.UsageError('`pytest.mark.eval` keyword argument `task_factory` must be a boolean.')

    return _EvalMarkConfig(
        dataset=dataset,
        test_config=test_config,
        evaluate_kwargs=evaluate_kwargs,
        task_factory=task_factory,
    )


def _is_plugin_eval_mark(mark: pytest.Mark) -> bool:
    return mark.name == 'eval' and bool(mark.args) and _is_dataset(mark.args[0])


def _has_parametrize_mark(obj: object) -> bool:
    marks = getattr(obj, 'pytestmark', ())
    return any(isinstance(mark, pytest.Mark) and mark.name == 'parametrize' for mark in marks)


def _is_dataset(value: object) -> TypeGuard[Dataset[Any, Any, Any]]:
    return isinstance(value, Dataset)


def _direct_task_inputs_parameter(function: Callable[..., Any]) -> str | None:
    """The name of the parameter a direct task takes the case inputs with, if `function` can be one.

    That's its first positional parameter after `self`, when it can be called with only that argument.
    """
    parameters = list(inspect.signature(function).parameters.values())
    if parameters and parameters[0].name in {'self', 'cls'}:
        parameters = parameters[1:]
    if not parameters:
        return None
    inputs, *others = parameters
    if inputs.kind not in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD):
        return None
    if any(parameter.default is inspect.Parameter.empty and parameter.kind not in _VARIADIC for parameter in others):
        return None
    return inputs.name


_VARIADIC = (inspect.Parameter.VAR_POSITIONAL, inspect.Parameter.VAR_KEYWORD)
