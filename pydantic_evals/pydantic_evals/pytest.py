"""Pytest plugin for Pydantic Evals, adding the `pytest.mark.eval` marker.

Enable it with `pytest_plugins = ['pydantic_evals.pytest']` or `-p pydantic_evals.pytest`.
"""

from __future__ import annotations

import functools
import inspect
import weakref
from collections.abc import Callable, Generator
from dataclasses import dataclass
from types import FunctionType
from typing import TYPE_CHECKING, Any, TypeAlias

import pytest
from typing_extensions import TypedDict

from pydantic_ai._utils import get_signature

from ._utils import check_min_assertion_pass_rate, run_until_complete
from .dataset import Dataset
from .reporting import EvaluationReport

if TYPE_CHECKING:
    from _pytest.terminal import TerminalReporter


__all__ = ()

_ReportCheck: TypeAlias = Callable[[EvaluationReport[Any, Any, Any]], None]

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
_METHOD_WRAPPERS: tuple[type, ...] = (staticmethod, classmethod)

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
    report_check: _ReportCheck | None = None

    def __post_init__(self) -> None:
        check_min_assertion_pass_rate(self.min_assertion_pass_rate)


@dataclass(kw_only=True)
class _EvalMarkConfig:
    dataset: Dataset[Any, Any, Any]
    test_config: _EvaluationTestConfig
    evaluate_kwargs: dict[str, Any]
    task_factory: bool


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
    # pytest passes static and class methods here still wrapped. The mark and the parameters are on the function.
    wrapped_method = isinstance(collector, pytest.Class) and isinstance(obj, _METHOD_WRAPPERS)
    function: object = getattr(obj, '__func__') if wrapped_method else obj
    if not isinstance(function, FunctionType) or function in _STAND_INS:
        return None

    eval_mark = _get_eval_mark(function)
    if eval_mark is None:
        # pytest collects an unmarked static or class method itself.
        if not wrapped_method and any(_is_plugin_eval_mark(mark) for mark in collector.iter_markers('eval')):
            raise pytest.UsageError(
                f'`pytest.mark.eval` must be applied to each test function, not to the class or module of {name!r}.'
            )
        return None

    config = _parse_eval_mark(eval_mark)
    inputs_parameter: str | None = None
    if not config.task_factory:
        # Binding drops a class method's `cls`, so a wrapped method is inspected as pytest runs it.
        task = getattr(collector.obj, name) if wrapped_method else function
        inputs_parameter = _require_direct_task(collector, name, task, skip_receiver=not wrapped_method)

    # pytest requests a fixture for each parameter of a test function without a default, but a direct task's inputs
    # parameter takes each case's inputs, which the plugin passes in. So pytest collects the test from a stand-in
    # without that parameter, which leaves the test function itself unchanged. The items it makes still run the test
    # function.
    stand_in = _stand_in(function, inputs_parameter=inputs_parameter)
    _STAND_INS.add(stand_in)
    return collector.ihook.pytest_pycollect_makeitem(collector=collector, name=name, obj=stand_in)


def _require_direct_task(
    collector: pytest.Module | pytest.Class, name: str, task: Callable[..., Any], *, skip_receiver: bool
) -> str:
    """The inputs parameter of the direct task `name`, raising a usage error if it can't be one."""
    own_marks: list[pytest.Mark] = getattr(task, 'pytestmark', [])
    if any(mark.name == 'parametrize' for mark in own_marks) or any(collector.iter_markers('parametrize')):
        raise pytest.UsageError(
            '`pytest.mark.eval` can only be combined with `pytest.mark.parametrize` when `task_factory=True`.'
        )
    inputs_parameter = _direct_task_inputs_parameter(task, skip_receiver=skip_receiver)
    if inputs_parameter is None:
        raise pytest.UsageError(
            f'`pytest.mark.eval` test {name!r} must take the case inputs as its one positional parameter, '
            'with defaults for any others. To use pytest fixtures, pass `task_factory=True` and return the task.'
        )
    return inputs_parameter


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
    test_config = config.test_config
    rendered = report.render(
        width=120,
        include_input=test_config.include_input,
        include_metadata=test_config.include_metadata,
        include_output=test_config.include_output,
        include_expected_output=test_config.include_expected_output,
        include_reasons=test_config.include_reasons,
        include_error_stacktrace=test_config.include_error_stacktrace,
    )
    pyfuncitem.stash[_ITEM_SUMMARY_KEY] = _EvalReportSummary(
        dataset_name=config.dataset.name,
        rendered=rendered,
        logfire_url=_logfire_eval_url(report),
    )
    try:
        report.assert_passed(
            min_assertion_pass_rate=test_config.min_assertion_pass_rate,
            require_assertions=test_config.require_assertions,
            fail_on_task_failures=test_config.fail_on_task_failures,
            fail_on_evaluator_failures=test_config.fail_on_evaluator_failures,
            fail_on_report_evaluator_failures=test_config.fail_on_report_evaluator_failures,
            include_reasons=test_config.include_reasons,
        )
    except AssertionError as e:
        # The terminal summary shows a failed eval test's report unless it's turned off, so the message needn't.
        in_summary = pyfuncitem.config.getoption(_EVAL_REPORT_OPTION) != 'none'
        # Raised `from None`: `pytest.fail` would chain it to this error and print the message twice.
        raise pytest.fail.Exception(str(e) if in_summary else f'{e}\n\n{rendered}', pytrace=False) from None
    if test_config.report_check is not None:
        test_config.report_check(report)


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
    parameters = get_signature(function).parameters.values()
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
            # With markup on, an OSC 8 hyperlink, colored like pytest's own markup.
            link = f'\033]8;;{url}\033\\\033[36m{url}\033[0m\033]8;;\033\\' if terminalreporter.hasmarkup else url
            terminalreporter.write_line(f'Logfire ({entry.summary["dataset_name"]}): {link}')
            terminalreporter.write_line('')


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


def _call_task_factory(factory: Callable[..., Any], fixtures: dict[str, Any]) -> Callable[[Any], Any]:
    task = factory(**fixtures)
    if inspect.isawaitable(task):
        task = run_until_complete(task)
    if not callable(task):
        raise TypeError('A `pytest.mark.eval(..., task_factory=True)` test must return the task callable.')
    return task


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
    return mark.name == 'eval' and bool(mark.args) and isinstance(mark.args[0], Dataset)


def _direct_task_inputs_parameter(function: Callable[..., Any], *, skip_receiver: bool) -> str | None:
    """The name of the parameter a direct task takes the case inputs with, if `function` can be one.

    That's its first positional parameter, after `self` if `skip_receiver`, when it can be called with only that
    argument.
    """
    parameters = list(get_signature(function).parameters.values())
    if skip_receiver and parameters and parameters[0].name in {'self', 'cls'}:
        parameters = parameters[1:]
    if not parameters:
        return None
    inputs, *others = parameters
    if inputs.kind not in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD):
        return None
    variadic = (inspect.Parameter.VAR_POSITIONAL, inspect.Parameter.VAR_KEYWORD)
    if any(parameter.default is inspect.Parameter.empty and parameter.kind not in variadic for parameter in others):
        return None
    return inputs.name
