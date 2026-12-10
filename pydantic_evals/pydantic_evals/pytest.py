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
from typing_extensions import TypeVar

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


@dataclass(kw_only=True)
class _EvalReportEntry:
    nodeid: str
    dataset_name: str
    report: EvaluationReport[Any, Any, Any]
    test_config: _EvaluationTestConfig
    failed: bool = False
    """Whether the test failed on the report, by its criteria or its `report_check`."""


_EVAL_REPORTS_KEY: pytest.StashKey[list[_EvalReportEntry]] = pytest.StashKey()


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
    """Run an evaluation and fail the current pytest test if the report does not satisfy the criteria."""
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
    """Run an evaluation and fail the current pytest test if the report does not satisfy the criteria."""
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
    config.stash[_EVAL_REPORTS_KEY] = []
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
        return None

    config = _parse_eval_mark(eval_mark)
    if _has_parametrize_mark(obj):
        raise pytest.UsageError('`pytest.mark.eval` cannot be combined with `pytest.mark.parametrize`.')

    # pytest requests a fixture for each parameter of a test function, but a direct task's last parameter takes each
    # case's inputs, which the plugin passes in. So pytest collects the test from a stand-in without that parameter,
    # which leaves the test function itself unchanged. The items it makes still run the test function.
    stand_in = _stand_in(obj, direct_task=not config.task_factory and _is_direct_task(obj))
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
    if not config.task_factory and _is_direct_task(function):
        task = function
    else:
        task = _call_task_factory(function, fixtures)

    report = config.dataset.evaluate_sync(task, **config.evaluate_kwargs)
    entry = _add_report(pyfuncitem, config.dataset.name, report, config.test_config)
    try:
        _assert_report_passes(report, config.test_config)
    except BaseException:
        entry.failed = True
        raise


def _stand_in(function: FunctionType, *, direct_task: bool) -> FunctionType:
    """A function with `function`'s name and marks, and its parameters but a direct task's inputs."""
    stand_in = FunctionType(_never_called.__code__, function.__globals__)
    functools.update_wrapper(stand_in, function)
    parameters = list(inspect.signature(function).parameters.values())
    stand_in.__signature__ = inspect.Signature(parameters[:-1] if direct_task else parameters)
    return stand_in


def _never_called(*args: Any, **kwargs: Any) -> None:  # pragma: no cover
    raise AssertionError('pytest runs the `pytest.mark.eval` test function, not the stand-in it collected.')


def pytest_terminal_summary(terminalreporter: TerminalReporter, exitstatus: int, config: pytest.Config) -> None:
    report_mode = config.getoption(_EVAL_REPORT_OPTION)
    if report_mode == 'none':
        return

    empty_reports: list[_EvalReportEntry] = []
    reports = config.stash.get(_EVAL_REPORTS_KEY, empty_reports)
    if not reports:
        return

    entries = reports
    if report_mode == 'failures':
        entries = [entry for entry in reports if entry.failed]
    if not entries:
        return

    terminalreporter.section('Pydantic Evals')
    for entry in entries:
        terminalreporter.write_sep('-', entry.nodeid)
        terminalreporter.write_line(
            entry.report.render(
                width=120,
                include_input=entry.test_config.include_input,
                include_metadata=entry.test_config.include_metadata,
                include_output=entry.test_config.include_output,
                include_expected_output=entry.test_config.include_expected_output,
                include_reasons=entry.test_config.include_reasons,
                include_error_stacktrace=entry.test_config.include_error_stacktrace,
            )
        )
        if url := _logfire_eval_url(entry.report):
            link = _terminal_hyperlink(url) if terminalreporter.hasmarkup else url
            terminalreporter.write_line(f'Logfire ({entry.dataset_name}): {link}')
            terminalreporter.write_line('')


def _add_report(
    pyfuncitem: pytest.Function,
    dataset_name: str,
    report: EvaluationReport[Any, Any, Any],
    test_config: _EvaluationTestConfig,
) -> _EvalReportEntry:
    entry = _EvalReportEntry(
        nodeid=pyfuncitem.nodeid, dataset_name=dataset_name, report=report, test_config=test_config
    )
    pyfuncitem.config.stash[_EVAL_REPORTS_KEY].append(entry)
    return entry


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


def _assert_report_passes(report: EvaluationReport[InputsT, OutputT, MetadataT], config: _EvaluationTestConfig) -> None:
    problems = _collect_report_problems(report, config)
    if problems:
        pytest.fail(_format_failure_message(report, config, problems), pytrace=False)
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
    assertion_pass_rate = averages.assertions if averages is not None else None
    if assertion_pass_rate is None:
        if not config.require_assertions:
            problems.append('assertion pass rate is unavailable')
    elif assertion_pass_rate < config.min_assertion_pass_rate:
        # A pass rate below the minimum means at least one assertion failed.
        problems.append(
            f'assertion pass rate {assertion_pass_rate:.2f} is below required {config.min_assertion_pass_rate:.2f}'
        )
        problems.append(_pluralize(n_failed_assertions, 'failed assertion'))
    return problems


def _format_failure_message(
    report: EvaluationReport[Any, Any, Any], config: _EvaluationTestConfig, problems: list[str]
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
    eval_marks = [
        mark
        for mark in marks
        if isinstance(mark, pytest.Mark) and mark.name == 'eval' and mark.args and _is_dataset(mark.args[0])
    ]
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


def _has_parametrize_mark(obj: object) -> bool:
    marks = getattr(obj, 'pytestmark', ())
    return any(isinstance(mark, pytest.Mark) and mark.name == 'parametrize' for mark in marks)


def _is_dataset(value: object) -> TypeGuard[Dataset[Any, Any, Any]]:
    return isinstance(value, Dataset)


def _is_direct_task(obj: Callable[..., Any]) -> bool:
    signature = inspect.signature(obj)
    parameters = list(signature.parameters.values())
    if parameters and parameters[0].name in {'self', 'cls'}:
        parameters = parameters[1:]
    return len(parameters) == 1 and parameters[0].kind in (
        inspect.Parameter.POSITIONAL_ONLY,
        inspect.Parameter.POSITIONAL_OR_KEYWORD,
    )
