"""Dataset management for pydantic evals.

This module provides functionality for creating, loading, saving, and evaluating datasets of test cases.
Each case must have inputs, and can optionally have a name, expected output, metadata, and case-specific evaluators.

Datasets can be loaded from and saved to YAML or JSON files, and can be evaluated against
a task function to produce an evaluation report.
"""

from __future__ import annotations as _annotations

import functools
import math
import time
import traceback
import warnings
from collections.abc import Awaitable, Callable, Mapping, Sequence
from contextlib import AsyncExitStack, nullcontext
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any, Generic, Literal, Self, Union, cast

import anyio
import logfire_api
import yaml
from anyio import to_thread
from pydantic import BaseModel, Field, TypeAdapter, ValidationError, model_serializer
from pydantic_core import to_json
from pydantic_core.core_schema import SerializationInfo, SerializerFunctionWrapHandler
from rich.progress import Progress
from typing_extensions import TypeVar

from pydantic_ai._request_settings import restore_tool_choice
from pydantic_ai._spec import build_registry, build_schema_types, load_from_registry
from pydantic_ai._utils import await_maybe, is_async_callable
from pydantic_evals._utils import run_until_complete

from . import _task_run
from ._ci_provenance import ci_provenance_attributes
from ._utils import get_function_serialization_name, get_unwrapped_task_name, logfire_span, task_group_gather
from .evaluators import EvaluationResult, Evaluator
from .evaluators._base import BaseEvaluator
from .evaluators._run_evaluator import as_evaluator, run_evaluator
from .evaluators.common import DEFAULT_EVALUATORS, GEval, LLMJudge, StructuredJudge
from .evaluators.context import EvaluatorContext
from .evaluators.evaluator import EvaluatorFailure, EvaluatorFunc, FunctionEvaluator
from .evaluators.report_common import DEFAULT_REPORT_EVALUATORS
from .evaluators.report_evaluator import ReportEvaluator, ReportEvaluatorContext
from .evaluators.spec import EvaluatorSpec
from .lifecycle import CaseLifecycle
from .otel import SpanTree
from .otel._context_subtree import context_subtree
from .reporting import EvaluationReport, ReportCase, ReportCaseAggregate, ReportCaseFailure

if TYPE_CHECKING:
    from pydantic_ai.retries import RetryConfig

__all__ = (
    'Case',
    'Dataset',
    'increment_eval_metric',
    'set_eval_attribute',
)

_logfire = logfire_api.Logfire(otel_scope='pydantic-evals')

InputsT = TypeVar('InputsT', default=Any)
"""Generic type for the inputs to the task being evaluated."""
OutputT = TypeVar('OutputT', default=Any)
"""Generic type for the expected output of the task being evaluated."""
MetadataT = TypeVar('MetadataT', default=Any)
"""Generic type for the metadata associated with the task being evaluated."""

DEFAULT_DATASET_PATH = './test_cases.yaml'
"""Default path for saving/loading datasets."""
DEFAULT_SCHEMA_PATH_TEMPLATE = './{stem}_schema.json'
"""Default template for schema file paths, where {stem} is replaced with the dataset filename stem."""
_YAML_SCHEMA_LINE_PREFIX = '# yaml-language-server: $schema='


_REPORT_CASES_ADAPTER = TypeAdapter(list[ReportCase])
_REPORT_CASE_FAILURES_ADAPTER = TypeAdapter(list[ReportCaseFailure])
_REPORT_CASE_AGGREGATE_ADAPTER = TypeAdapter(ReportCaseAggregate)


class _CaseModel(BaseModel, Generic[InputsT, OutputT, MetadataT], extra='forbid'):
    """Internal model for a case, used for serialization/deserialization."""

    name: str | None = None
    inputs: InputsT
    metadata: MetadataT | None = None
    expected_output: OutputT | None = None
    evaluators: list[EvaluatorSpec] = Field(default_factory=list[EvaluatorSpec])


class _DatasetModel(BaseModel, Generic[InputsT, OutputT, MetadataT], extra='forbid'):
    """Internal model for a dataset, used for serialization/deserialization."""

    # $schema is included to avoid validation fails from the `$schema` key, see `_add_json_schema` below for context
    json_schema_path: str | None = Field(default=None, alias='$schema')
    name: str | None = None
    cases: list[_CaseModel[InputsT, OutputT, MetadataT]]
    evaluators: list[EvaluatorSpec] = Field(default_factory=list[EvaluatorSpec])
    report_evaluators: list[EvaluatorSpec] = Field(default_factory=list[EvaluatorSpec])


@dataclass(init=False)
class Case(Generic[InputsT, OutputT, MetadataT]):
    """A single row of a [`Dataset`][pydantic_evals.Dataset].

    Each case represents a single test scenario with inputs to test. A case may optionally specify a name, expected
    outputs to compare against, and arbitrary metadata.

    Cases can also have their own specific evaluators which are run in addition to dataset-level evaluators.

    Example:
    ```python
    from pydantic_evals import Case

    case = Case(
        name='Simple addition',
        inputs={'a': 1, 'b': 2},
        expected_output=3,
        metadata={'description': 'Tests basic addition'},
    )
    ```
    """

    name: str | None
    """Name of the case. This is used to identify the case in the report and can be used to filter cases."""
    inputs: InputsT
    """Inputs to the task. This is the input to the task that will be evaluated."""
    metadata: MetadataT | None = None
    """Metadata to be used in the evaluation.

    This can be used to provide additional information about the case to the evaluators.
    """
    expected_output: OutputT | None = None
    """Expected output of the task. This is the expected output of the task that will be evaluated."""
    evaluators: list[Evaluator[InputsT, OutputT, MetadataT]] = field(
        default_factory=list[Evaluator[InputsT, OutputT, MetadataT]]
    )
    """Evaluators to be used just on this case."""

    def __init__(
        self,
        *,
        name: str | None = None,
        inputs: InputsT,
        metadata: MetadataT | None = None,
        expected_output: OutputT | None = None,
        # Not `Sequence`: with it, pyright infers narrower type parameters (like a `Literal` for
        # `inputs`) that then don't match the dataset's, so tuples and lists are spelled out instead.
        evaluators: tuple[Evaluator[InputsT, OutputT, MetadataT] | EvaluatorFunc[InputsT, OutputT, MetadataT], ...]
        | list[Evaluator[InputsT, OutputT, MetadataT] | EvaluatorFunc[InputsT, OutputT, MetadataT]] = (),
    ):
        """Initialize a new test case.

        Args:
            name: Optional name for the case. If not provided, a generic name will be assigned when added to a dataset.
            inputs: The inputs to the task being evaluated.
            metadata: Optional metadata for the case, which can be used by evaluators.
            expected_output: Optional expected output of the task, used for comparison in evaluators.
            evaluators: Evaluators specific to this case. These are in addition to any
                dataset-level evaluators. Plain functions are wrapped in a
                [`FunctionEvaluator`][pydantic_evals.evaluators.FunctionEvaluator].

        """
        self.name = name
        self.inputs = inputs
        self.metadata = metadata
        self.expected_output = expected_output
        self.evaluators = [as_evaluator(evaluator) for evaluator in evaluators]


class Dataset(BaseModel, Generic[InputsT, OutputT, MetadataT], extra='forbid', arbitrary_types_allowed=True):
    """A dataset of test [cases][pydantic_evals.Case].

    Datasets allow you to organize a collection of test cases and evaluate them against a task function.
    They can be loaded from and saved to YAML or JSON files, and can have dataset-level evaluators that
    apply to all cases.

    Example:
    ```python
    # Create a dataset with two test cases
    from dataclasses import dataclass

    from pydantic_evals import Case, Dataset
    from pydantic_evals.evaluators import Evaluator, EvaluatorContext


    @dataclass
    class ExactMatch(Evaluator):
        def evaluate(self, ctx: EvaluatorContext) -> bool:
            return ctx.output == ctx.expected_output

    dataset = Dataset(
        name='uppercase_tests',
        cases=[
            Case(name='test1', inputs={'text': 'Hello'}, expected_output='HELLO'),
            Case(name='test2', inputs={'text': 'World'}, expected_output='WORLD'),
        ],
        evaluators=[ExactMatch()],
    )

    # Evaluate the dataset against a task function
    async def uppercase(inputs: dict) -> str:
        return inputs['text'].upper()

    async def main():
        report = await dataset.evaluate(uppercase)
        report.print()
    '''
       Evaluation Summary: uppercase
    ┏━━━━━━━━━━┳━━━━━━━━━━━━┳━━━━━━━━━━┓
    ┃ Case ID  ┃ Assertions ┃ Duration ┃
    ┡━━━━━━━━━━╇━━━━━━━━━━━━╇━━━━━━━━━━┩
    │ test1    │ ✔          │     10ms │
    ├──────────┼────────────┼──────────┤
    │ test2    │ ✔          │     10ms │
    ├──────────┼────────────┼──────────┤
    │ Averages │ 100.0% ✔   │     10ms │
    └──────────┴────────────┴──────────┘
    '''
    ```
    """

    name: str
    """Name of the dataset."""
    cases: list[Case[InputsT, OutputT, MetadataT]]
    """List of test cases in the dataset."""
    evaluators: list[Evaluator[InputsT, OutputT, MetadataT]] = []
    """List of evaluators to be used on all cases in the dataset."""
    report_evaluators: list[ReportEvaluator[InputsT, OutputT, MetadataT]] = []
    """Evaluators that operate on the full report to produce experiment-wide analyses."""

    def __init__(
        self,
        *,
        name: str,
        cases: Sequence[Case[InputsT, OutputT, MetadataT]],
        evaluators: Sequence[Evaluator[InputsT, OutputT, MetadataT] | EvaluatorFunc[InputsT, OutputT, MetadataT]] = (),
        report_evaluators: Sequence[ReportEvaluator[InputsT, OutputT, MetadataT]] = (),
    ):
        """Initialize a new dataset with test cases and optional evaluators.

        Args:
            name: Name for the dataset.
            cases: Sequence of test cases to include in the dataset.
            evaluators: Optional sequence of evaluators to apply to all cases in the dataset. Plain functions
                are wrapped in a [`FunctionEvaluator`][pydantic_evals.evaluators.FunctionEvaluator].
            report_evaluators: Optional sequence of report evaluators that run on the full evaluation report.
        """
        case_names = set[str]()
        for case in cases:
            if case.name is None:
                continue
            if case.name in case_names:
                raise ValueError(f'Duplicate case name: {case.name!r}')
            case_names.add(case.name)

        super().__init__(
            name=name,
            cases=cases,
            evaluators=[as_evaluator(evaluator) for evaluator in evaluators],
            report_evaluators=list(report_evaluators),
        )

    def _report_case_names(self) -> list[str]:
        """Name each case for the report: its own name, or a generated `Case {i}`."""
        # Reports group cases and match baselines by name, so a generated name must not repeat an explicit one.
        explicit_names = {case.name for case in self.cases if case.name}
        case_names: list[str] = []
        for i, case in enumerate(self.cases, 1):
            case_name = case.name
            if not case_name:
                case_name = f'Case {i}'
                suffix = 2
                while case_name in explicit_names:
                    case_name = f'Case {i} ({suffix})'
                    suffix += 1
            case_names.append(case_name)
        return case_names

    def _build_tasks_to_run(self, repeat: int) -> list[tuple[Case[InputsT, OutputT, MetadataT], str, str | None]]:
        """Build the list of (case, report_case_name, source_case_name) tuples for evaluation."""
        case_names = self._report_case_names()

        if repeat > 1:
            return [
                (case, f'{case_name} [{run_idx}/{repeat}]', case_name)
                for case, case_name in zip(self.cases, case_names, strict=True)
                for run_idx in range(1, repeat + 1)
            ]
        else:
            return [(case, case_name, None) for case, case_name in zip(self.cases, case_names, strict=True)]

    async def evaluate(
        self,
        task: Callable[[InputsT], Awaitable[OutputT]] | Callable[[InputsT], OutputT],
        *,
        name: str | None = None,
        max_concurrency: int | None = None,
        progress: bool = True,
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
        """Evaluates the test cases in the dataset using the given task.

        This method runs the task on each case in the dataset, applies evaluators,
        and collects results into a report. Cases are run concurrently, limited by `max_concurrency` if specified.

        Args:
            task: The task to evaluate. This should be a callable that takes the inputs of the case
                and returns the output.
            name: The name of the experiment being run, this is used to identify the experiment in the report.
                If omitted, the task_name will be used; if that is not specified, the name of the task function is used.
            max_concurrency: The maximum number of concurrent evaluations of the task to allow.
                If None, all cases will be evaluated concurrently.
            progress: Whether to show a progress bar for the evaluation. Defaults to `True`.
            retry_task: Optional retry configuration for the task execution.
            retry_evaluators: Optional retry configuration for evaluator execution.
            task_name: Optional override to the name of the task being executed, otherwise the name of the task
                function will be used.
            metadata: Optional dict of experiment metadata.
            repeat: Number of times to run each case. When > 1, each case is run multiple times and
                results are grouped by the original case name for aggregation. Defaults to 1.
            lifecycle: Optional lifecycle class for per-case setup, context preparation, and teardown hooks.
                A new instance is created for each case. See [`CaseLifecycle`][pydantic_evals.lifecycle.CaseLifecycle].
            task_timeout: Optional maximum number of seconds for each call of the task. A call that overruns it
                raises `TimeoutError`, which counts as a failed attempt for `retry_task` and, once no attempt
                succeeds, is reported as a case failure while the other cases continue. Lifecycle hooks and
                evaluators are not bounded. A sync task runs in a worker thread that can't be interrupted, so
                on timeout it keeps running in the background and its result is discarded.
                If None (the default), tasks run without a time limit.

        Returns:
            A report containing the results of the evaluation.
        """
        _check_evaluate_arguments(repeat, max_concurrency, task_timeout)

        task_name = task_name or get_unwrapped_task_name(task)
        name = name or task_name

        tasks_to_run = self._build_tasks_to_run(repeat)
        total_tasks = len(tasks_to_run)
        progress_bar = Progress() if progress else None

        limiter = anyio.Semaphore(max_concurrency) if max_concurrency is not None else AsyncExitStack()

        extra_attributes: dict[str, Any] = {'gen_ai.operation.name': 'experiment'}
        if metadata is not None:
            extra_attributes['metadata'] = metadata
        if repeat > 1:
            extra_attributes['logfire.experiment.repeat'] = repeat
        # The OTel test semantic conventions: a dataset is a test suite, and each case a test case.
        extra_attributes['test.suite.name'] = self.name
        with (
            logfire_span(
                'evaluate {name}',
                name=name,
                task_name=task_name,
                dataset_name=self.name,
                n_cases=len(self.cases),
                **extra_attributes,
            ) as eval_span,
            progress_bar or nullcontext(),
        ):
            if eval_span.is_recording():
                # Only when the span is recording, since detection may read the GitHub Actions event payload file.
                # It runs in a worker thread so it doesn't block the event loop.
                eval_span.set_attributes(await to_thread.run_sync(ci_provenance_attributes))
            task_id = progress_bar.add_task(f'Evaluating {task_name}', total=total_tasks) if progress_bar else None

            async def _handle_case(
                case: Case[InputsT, OutputT, MetadataT],
                report_case_name: str,
                source_case_name: str | None,
            ):
                async with limiter:
                    result = await _run_task_and_evaluators(
                        task,
                        case,
                        report_case_name,
                        self.evaluators,
                        retry_task,
                        retry_evaluators,
                        source_case_name=source_case_name,
                        lifecycle=lifecycle,
                        task_timeout=task_timeout,
                    )
                    if progress_bar and task_id is not None:  # pragma: no branch
                        progress_bar.update(task_id, advance=1)
                    return result

            if (context := eval_span.context) is None:
                trace_id = None
                span_id = None
            else:
                trace_id = f'{context.trace_id:032x}'
                span_id = f'{context.span_id:016x}'
            cases_and_failures = await task_group_gather(
                [
                    lambda case=case, rn=report_name, scn=source_name: _handle_case(case, rn, scn)
                    for case, report_name, source_name in tasks_to_run
                ]
            )
            cases, failures = _split_cases_and_failures(cases_and_failures)
            report = EvaluationReport(
                name=name,
                cases=cases,
                failures=failures,
                experiment_metadata=metadata,
                span_id=span_id,
                trace_id=trace_id,
                dataset_name=self.name,
            )

            # Run report evaluators
            if self.report_evaluators:
                report_ctx = ReportEvaluatorContext(
                    name=name,
                    report=report,
                    experiment_metadata=metadata,
                )
                await _run_report_evaluators(self.report_evaluators, report_ctx)

            _set_experiment_span_attributes(eval_span, report, metadata, len(self.cases), repeat)
        return report

    def evaluate_sync(
        self,
        task: Callable[[InputsT], Awaitable[OutputT]] | Callable[[InputsT], OutputT],
        *,
        name: str | None = None,
        max_concurrency: int | None = None,
        progress: bool = True,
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
        """Evaluates the test cases in the dataset using the given task.

        This is a synchronous wrapper around [`evaluate`][pydantic_evals.dataset.Dataset.evaluate] provided for convenience.

        Args:
            task: The task to evaluate. This should be a callable that takes the inputs of the case
                and returns the output.
            name: The name of the experiment being run, this is used to identify the experiment in the report.
                If omitted, the task_name will be used; if that is not specified, the name of the task function is used.
            max_concurrency: The maximum number of concurrent evaluations of the task to allow.
                If None, all cases will be evaluated concurrently.
            progress: Whether to show a progress bar for the evaluation. Defaults to `True`.
            retry_task: Optional retry configuration for the task execution.
            retry_evaluators: Optional retry configuration for evaluator execution.
            task_name: Optional override to the name of the task being executed, otherwise the name of the task
                function will be used.
            metadata: Optional dict of experiment metadata.
            repeat: Number of times to run each case. When > 1, each case is run multiple times and
                results are grouped by the original case name for aggregation. Defaults to 1.
            lifecycle: Optional lifecycle class for per-case setup, context preparation, and teardown hooks.
                A new instance is created for each case. See [`CaseLifecycle`][pydantic_evals.lifecycle.CaseLifecycle].
            task_timeout: Optional maximum number of seconds for each call of the task. A call that overruns it
                raises `TimeoutError`, which counts as a failed attempt for `retry_task` and, once no attempt
                succeeds, is reported as a case failure while the other cases continue. Lifecycle hooks and
                evaluators are not bounded. A sync task runs in a worker thread that can't be interrupted, so
                on timeout it keeps running in the background and its result is discarded.
                If None (the default), tasks run without a time limit.

        Returns:
            A report containing the results of the evaluation.
        """
        return run_until_complete(
            self.evaluate(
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
        )

    def add_case(
        self,
        *,
        name: str | None = None,
        inputs: InputsT,
        metadata: MetadataT | None = None,
        expected_output: OutputT | None = None,
        evaluators: Sequence[Evaluator[InputsT, OutputT, MetadataT] | EvaluatorFunc[InputsT, OutputT, MetadataT]] = (),
    ) -> None:
        """Adds a case to the dataset.

        This is a convenience method for creating a [`Case`][pydantic_evals.Case] and adding it to the dataset.

        Args:
            name: Optional name for the case. If not provided, a generic name will be assigned.
            inputs: The inputs to the task being evaluated.
            metadata: Optional metadata for the case, which can be used by evaluators.
            expected_output: The expected output of the task, used for comparison in evaluators.
            evaluators: Evaluators specific to this case, in addition to dataset-level evaluators. Plain functions
                are wrapped in a [`FunctionEvaluator`][pydantic_evals.evaluators.FunctionEvaluator].
        """
        if name is not None and name in {case.name for case in self.cases}:
            raise ValueError(f'Duplicate case name: {name!r}')

        case = Case[InputsT, OutputT, MetadataT](
            name=name,
            inputs=inputs,
            metadata=metadata,
            expected_output=expected_output,
            evaluators=list(evaluators),
        )
        self.cases.append(case)

    def add_evaluator(
        self,
        evaluator: Evaluator[InputsT, OutputT, MetadataT] | EvaluatorFunc[InputsT, OutputT, MetadataT],
        specific_case: str | None = None,
    ) -> None:
        """Adds an evaluator to the dataset or a specific case.

        Args:
            evaluator: The evaluator to add. A plain function is wrapped in a
                [`FunctionEvaluator`][pydantic_evals.evaluators.FunctionEvaluator].
            specific_case: If provided, the evaluator will only be added to the case with this name.
                If None, the evaluator will be added to all cases in the dataset.

        Raises:
            ValueError: If `specific_case` is provided but no case with that name exists in the dataset.
        """
        evaluator = as_evaluator(evaluator)
        if specific_case is None:
            self.evaluators.append(evaluator)
        else:
            # If this is too slow, we could try to add a case lookup dict.
            # Note that if we do that, we'd need to make the cases list private to prevent modification.
            added = False
            for case in self.cases:
                if case.name == specific_case:
                    case.evaluators.append(evaluator)
                    added = True
            if not added:
                raise ValueError(f'Case {specific_case!r} not found in the dataset')

    @classmethod
    @functools.cache
    def _params(cls) -> tuple[type[InputsT], type[OutputT], type[MetadataT]]:
        """Get the type parameters for the Dataset class.

        Returns:
            A tuple of (InputsT, OutputT, MetadataT) types.
        """
        for c in cls.__mro__:
            metadata = getattr(c, '__pydantic_generic_metadata__', {})
            if len(args := (metadata.get('args', ()) or getattr(c, '__args__', ()))) == 3:  # pragma: no branch
                # A bare `None` type argument arrives here as the `None` singleton; normalize it to
                # `NoneType` so postponed annotations like `metadata: MetadataT | None` can resolve.
                # Pyright cannot correlate the normalized arguments with the generic return types.
                return tuple(type(None) if arg is None else arg for arg in args)  # pyright: ignore[reportReturnType]
        else:
            warnings.warn(
                f'Could not determine the generic parameters for {cls}; using `Any` for each.'
                f' You should explicitly set the generic parameters via `Dataset[MyInputs, MyOutput, MyMetadata]`'
                f' when serializing or deserializing.',
                UserWarning,
            )
            return Any, Any, Any  # pyright: ignore[reportReturnType]

    @classmethod
    def from_file(
        cls,
        path: Path | str,
        fmt: Literal['yaml', 'json'] | None = None,
        custom_evaluator_types: Sequence[
            type[Evaluator[InputsT, OutputT, MetadataT]] | EvaluatorFunc[InputsT, OutputT, MetadataT]
        ] = (),
        custom_report_evaluator_types: Sequence[type[ReportEvaluator[InputsT, OutputT, MetadataT]]] = (),
    ) -> Self:
        """Load a dataset from a file.

        Args:
            path: Path to the file to load.
            fmt: Format of the file. If None, the format will be inferred from the file extension.
                Must be either 'yaml' or 'json'.
            custom_evaluator_types: Custom evaluator classes and evaluator functions to use when deserializing the dataset.
                These are additional evaluators beyond the default ones.
            custom_report_evaluator_types: Custom report evaluator classes to use when deserializing the dataset.
                These are additional report evaluators beyond the default ones.

        Returns:
            A new Dataset instance loaded from the file.

        Raises:
            ValidationError: If the file cannot be parsed as a valid dataset.
            ValueError: If the format cannot be inferred from the file extension.
        """
        path = Path(path)
        fmt = cls._infer_fmt(path, fmt)

        # Not `encoding='utf-8-sig'`: `read_text` returns '' for a lone b'\xef' or b'\xef\xbb' instead of raising.
        raw = Path(path).read_text(encoding='utf-8').removeprefix('\ufeff')
        try:
            return cls.from_text(
                raw,
                fmt=fmt,
                custom_evaluator_types=custom_evaluator_types,
                custom_report_evaluator_types=custom_report_evaluator_types,
                default_name=path.stem,
            )
        except ValidationError as e:
            raise ValueError(f'{path} contains data that does not match the schema for {cls.__name__}:\n{e}.') from e

    @classmethod
    def from_text(
        cls,
        contents: str,
        fmt: Literal['yaml', 'json'] = 'yaml',
        custom_evaluator_types: Sequence[
            type[Evaluator[InputsT, OutputT, MetadataT]] | EvaluatorFunc[InputsT, OutputT, MetadataT]
        ] = (),
        custom_report_evaluator_types: Sequence[type[ReportEvaluator[InputsT, OutputT, MetadataT]]] = (),
        *,
        default_name: str | None = None,
    ) -> Self:
        """Load a dataset from a string.

        Args:
            contents: The string content to parse.
            fmt: Format of the content. Must be either 'yaml' or 'json'.
            custom_evaluator_types: Custom evaluator classes and evaluator functions to use when deserializing the dataset.
                These are additional evaluators beyond the default ones.
            custom_report_evaluator_types: Custom report evaluator classes to use when deserializing the dataset.
                These are additional report evaluators beyond the default ones.
            default_name: Default name of the dataset, to be used if not specified in the serialized contents.

        Returns:
            A new Dataset instance parsed from the string.

        Raises:
            ValidationError: If the content cannot be parsed as a valid dataset.
        """
        if fmt == 'yaml':
            loaded = yaml.safe_load(contents)
            return cls.from_dict(
                loaded, custom_evaluator_types, custom_report_evaluator_types, default_name=default_name
            )
        else:
            dataset_model_type = cls._serialization_type()
            dataset_model = dataset_model_type.model_validate_json(contents)
            return cls._from_dataset_model(
                dataset_model, custom_evaluator_types, custom_report_evaluator_types, default_name
            )

    @classmethod
    def from_dict(
        cls,
        data: dict[str, Any],
        custom_evaluator_types: Sequence[
            type[Evaluator[InputsT, OutputT, MetadataT]] | EvaluatorFunc[InputsT, OutputT, MetadataT]
        ] = (),
        custom_report_evaluator_types: Sequence[type[ReportEvaluator[InputsT, OutputT, MetadataT]]] = (),
        *,
        default_name: str | None = None,
    ) -> Self:
        """Load a dataset from a dictionary.

        Args:
            data: Dictionary representation of the dataset.
            custom_evaluator_types: Custom evaluator classes and evaluator functions to use when deserializing the dataset.
                These are additional evaluators beyond the default ones.
            custom_report_evaluator_types: Custom report evaluator classes to use when deserializing the dataset.
                These are additional report evaluators beyond the default ones.
            default_name: Default name of the dataset, to be used if not specified in the data.

        Returns:
            A new Dataset instance created from the dictionary.

        Raises:
            ValidationError: If the dictionary cannot be converted to a valid dataset.
        """
        dataset_model_type = cls._serialization_type()
        dataset_model = dataset_model_type.model_validate(data)
        return cls._from_dataset_model(
            dataset_model, custom_evaluator_types, custom_report_evaluator_types, default_name
        )

    @classmethod
    def _from_dataset_model(
        cls,
        dataset_model: _DatasetModel[InputsT, OutputT, MetadataT],
        custom_evaluator_types: Sequence[
            type[Evaluator[InputsT, OutputT, MetadataT]] | EvaluatorFunc[InputsT, OutputT, MetadataT]
        ] = (),
        custom_report_evaluator_types: Sequence[type[ReportEvaluator[InputsT, OutputT, MetadataT]]] = (),
        default_name: str | None = None,
    ) -> Self:
        """Create a Dataset from a _DatasetModel.

        Args:
            dataset_model: The _DatasetModel to convert.
            custom_evaluator_types: Custom evaluator classes and evaluator functions to register for deserialization.
            custom_report_evaluator_types: Custom report evaluator classes to register for deserialization.
            default_name: Default name of the dataset, to be used if the value is `None` in the provided model.

        Returns:
            A new Dataset instance created from the _DatasetModel.
        """
        registry = _get_evaluator_registry(
            _evaluator_types(custom_evaluator_types), Evaluator, DEFAULT_EVALUATORS, 'evaluator'
        )
        report_evaluator_registry = _get_evaluator_registry(
            custom_report_evaluator_types, ReportEvaluator, DEFAULT_REPORT_EVALUATORS, 'report evaluator'
        )

        cases: list[Case[InputsT, OutputT, MetadataT]] = []
        errors: list[ValueError] = []
        dataset_evaluators: list[Evaluator] = []
        for spec in dataset_model.evaluators:
            try:
                dataset_evaluator = _load_evaluator_from_registry(
                    registry, spec, 'evaluator', 'custom_evaluator_types', context='dataset'
                )
            except ValueError as e:
                errors.append(e)
                continue
            dataset_evaluators.append(dataset_evaluator)

        report_evaluators: list[ReportEvaluator] = []
        for spec in dataset_model.report_evaluators:
            try:
                report_evaluator = _load_evaluator_from_registry(
                    report_evaluator_registry,
                    spec,
                    'report evaluator',
                    'custom_report_evaluator_types',
                    context='dataset',
                )
            except ValueError as e:
                errors.append(e)
                continue
            report_evaluators.append(report_evaluator)

        for row in dataset_model.cases:
            evaluators: list[Evaluator] = []
            for spec in row.evaluators:
                try:
                    evaluator = _load_evaluator_from_registry(
                        registry, spec, 'evaluator', 'custom_evaluator_types', context=f'case {row.name!r}'
                    )
                except ValueError as e:
                    errors.append(e)
                    continue
                evaluators.append(evaluator)
            row = Case[InputsT, OutputT, MetadataT](
                name=row.name,
                inputs=row.inputs,
                metadata=row.metadata,
                expected_output=row.expected_output,
            )
            row.evaluators = evaluators
            cases.append(row)
        if errors:
            raise ExceptionGroup(f'{len(errors)} error(s) loading evaluators from registry', errors[:3])
        name = dataset_model.name if dataset_model.name is not None else default_name
        if name is None:
            raise ValueError('Dataset name is required: provide one in the serialized data or via `default_name`.')
        result = cls(name=name, cases=cases, report_evaluators=report_evaluators)
        result.evaluators = dataset_evaluators
        return result

    def to_file(
        self,
        path: Path | str,
        fmt: Literal['yaml', 'json'] | None = None,
        schema_path: Path | str | None = DEFAULT_SCHEMA_PATH_TEMPLATE,
        custom_evaluator_types: Sequence[
            type[Evaluator[InputsT, OutputT, MetadataT]] | EvaluatorFunc[InputsT, OutputT, MetadataT]
        ] = (),
        custom_report_evaluator_types: Sequence[type[ReportEvaluator[InputsT, OutputT, MetadataT]]] = (),
    ):
        """Save the dataset to a file.

        Args:
            path: Path to save the dataset to.
            fmt: Format to use. If None, the format will be inferred from the file extension.
                Must be either 'yaml' or 'json'.
            schema_path: Path to save the JSON schema to. If None, no schema will be saved.
                Can be a string template with {stem} which will be replaced with the dataset filename stem.
            custom_evaluator_types: Custom evaluator classes and evaluator functions to include in the schema.
            custom_report_evaluator_types: Custom report evaluator classes to include in the schema.
        """
        path = Path(path)
        fmt = self._infer_fmt(path, fmt)

        schema_ref: str | None = None
        if schema_path is not None:  # pragma: no branch
            if isinstance(schema_path, str):  # pragma: no branch
                schema_path = Path(schema_path.format(stem=path.stem))

            if not schema_path.is_absolute():
                schema_ref = str(schema_path)
                schema_path = path.parent / schema_path
            elif schema_path.is_relative_to(path.parent):
                schema_ref = str(_get_relative_path_reference(schema_path, path.parent))
            else:  # pragma: no cover
                schema_ref = str(schema_path)

        # Dump before writing any file, so a dataset that can't be serialized doesn't leave a schema file behind.
        context: dict[str, Any] = {'use_short_form': True}
        if fmt == 'yaml':
            dumped_data = self.model_dump(mode='json', by_alias=True, context=context)
            content = yaml.dump(dumped_data, sort_keys=False, allow_unicode=True)
            if schema_ref:  # pragma: no branch
                yaml_language_server_line = f'{_YAML_SCHEMA_LINE_PREFIX}{schema_ref}'
                content = f'{yaml_language_server_line}\n{content}'
        else:
            context['$schema'] = schema_ref
            content = self.model_dump_json(indent=2, by_alias=True, context=context) + '\n'

        if schema_path is not None:  # pragma: no branch
            self._save_schema(schema_path, custom_evaluator_types, custom_report_evaluator_types)
        path.write_text(content, encoding='utf-8')

    @classmethod
    def model_json_schema_with_evaluators(
        cls,
        custom_evaluator_types: Sequence[
            type[Evaluator[InputsT, OutputT, MetadataT]] | EvaluatorFunc[InputsT, OutputT, MetadataT]
        ] = (),
        custom_report_evaluator_types: Sequence[type[ReportEvaluator[InputsT, OutputT, MetadataT]]] = (),
    ) -> dict[str, Any]:
        """Generate a JSON schema for this dataset type, including evaluator details.

        This is useful for generating a schema that can be used to validate YAML-format dataset files.

        Args:
            custom_evaluator_types: Custom evaluator classes and evaluator functions to include in the schema.
            custom_report_evaluator_types: Custom report evaluator classes to include in the schema.

        Returns:
            A dictionary representing the JSON schema.
        """
        evaluator_schema_types = _build_evaluator_schema_types(
            _get_evaluator_registry(
                _evaluator_types(custom_evaluator_types), Evaluator, DEFAULT_EVALUATORS, 'evaluator'
            )
        )
        report_evaluator_schema_types = _build_evaluator_schema_types(
            _get_evaluator_registry(
                custom_report_evaluator_types, ReportEvaluator, DEFAULT_REPORT_EVALUATORS, 'report evaluator'
            )
        )

        in_type, out_type, meta_type = cls._params()

        # Note: we shadow the `Case` and `Dataset` class names here to generate a clean JSON schema
        class Case(BaseModel, extra='forbid'):  # pyright: ignore[reportUnusedClass]  # this _is_ used below, but pyright doesn't seem to notice..
            name: str | None = None
            inputs: in_type  # pyright: ignore[reportInvalidTypeForm]
            metadata: meta_type | None = None  # pyright: ignore[reportInvalidTypeForm]
            expected_output: out_type | None = None  # pyright: ignore[reportInvalidTypeForm]
            if evaluator_schema_types:  # pragma: no branch
                evaluators: list[Union[tuple(evaluator_schema_types)]] = []  # pyright: ignore[reportInvalidTypeArguments, reportInvalidTypeForm, reportUnknownVariableType]  # noqa: UP007

        class Dataset(BaseModel, extra='forbid'):
            name: str | None = None
            cases: list[Case]
            if evaluator_schema_types:  # pragma: no branch
                evaluators: list[Union[tuple(evaluator_schema_types)]] = []  # pyright: ignore[reportInvalidTypeArguments, reportInvalidTypeForm, reportUnknownVariableType]  # noqa: UP007
            if report_evaluator_schema_types:  # pragma: no branch
                report_evaluators: list[Union[tuple(report_evaluator_schema_types)]] = []  # pyright: ignore[reportInvalidTypeArguments, reportInvalidTypeForm, reportUnknownVariableType]  # noqa: UP007

        json_schema = Dataset.model_json_schema()
        # See `_add_json_schema` below, since `$schema` is added to the JSON, it has to be supported in the JSON
        json_schema['properties']['$schema'] = {'type': 'string'}
        return json_schema

    @classmethod
    def _save_schema(
        cls,
        path: Path | str,
        custom_evaluator_types: Sequence[
            type[Evaluator[InputsT, OutputT, MetadataT]] | EvaluatorFunc[InputsT, OutputT, MetadataT]
        ] = (),
        custom_report_evaluator_types: Sequence[type[ReportEvaluator[InputsT, OutputT, MetadataT]]] = (),
    ):
        """Save the JSON schema for this dataset type to a file.

        Args:
            path: Path to save the schema to.
            custom_evaluator_types: Custom evaluator classes and evaluator functions to include in the schema.
            custom_report_evaluator_types: Custom report evaluator classes to include in the schema.
        """
        path = Path(path)
        json_schema = cls.model_json_schema_with_evaluators(custom_evaluator_types, custom_report_evaluator_types)
        schema_content = to_json(json_schema, indent=2).decode() + '\n'
        if not path.exists() or path.read_text(encoding='utf-8') != schema_content:  # pragma: no branch
            path.write_text(schema_content, encoding='utf-8')

    @classmethod
    @functools.cache
    def _serialization_type(cls) -> type[_DatasetModel[InputsT, OutputT, MetadataT]]:
        """Get the serialization type for this dataset class.

        Returns:
            A _DatasetModel type with the same generic parameters as this Dataset class.
        """
        input_type, output_type, metadata_type = cls._params()
        return _DatasetModel[input_type, output_type, metadata_type]

    @classmethod
    def _infer_fmt(cls, path: Path, fmt: Literal['yaml', 'json'] | None) -> Literal['yaml', 'json']:
        """Infer the format to use for a file based on its extension.

        Args:
            path: The path to infer the format for.
            fmt: The explicitly provided format, if any.

        Returns:
            The inferred format ('yaml' or 'json').

        Raises:
            ValueError: If the format cannot be inferred from the file extension.
        """
        if fmt is not None:
            return fmt
        suffix = path.suffix.lower()
        if suffix in {'.yaml', '.yml'}:
            return 'yaml'
        elif suffix == '.json':
            return 'json'
        raise ValueError(
            f'Could not infer format for filename {path.name!r}. Use the `fmt` argument to specify the format.'
        )

    @model_serializer(mode='wrap')
    def _add_json_schema(self, nxt: SerializerFunctionWrapHandler, info: SerializationInfo) -> dict[str, Any]:
        """Add the JSON schema path to the serialized output.

        See <https://github.com/json-schema-org/json-schema-spec/issues/828> for context, that seems to be the nearest
        there is to a spec for this.
        """
        _check_function_evaluator_names([*self.evaluators, *(e for case in self.cases for e in case.evaluators)])
        context = cast(dict[str, Any] | None, info.context)
        if isinstance(context, dict) and (schema := context.get('$schema')):
            return {'$schema': schema} | nxt(self)
        else:
            return nxt(self)


def _check_function_evaluator_names(evaluators: Sequence[Evaluator[Any, Any, Any]]) -> None:
    """Raise if two different functions would be saved under the same name, as loading could not tell them apart."""
    functions: dict[str, Callable[..., Any]] = {}
    for evaluator in evaluators:
        # A function with no name fails later, when the evaluator itself is serialized.
        if isinstance(evaluator, FunctionEvaluator) and (name := get_function_serialization_name(evaluator.function)):
            if functions.setdefault(name, evaluator.function) is not evaluator.function:
                raise ValueError(
                    f'Two different evaluator functions are named {name!r}. A function evaluator is saved under its '
                    'name, so the dataset could not be loaded unambiguously. Rename one of the functions.'
                )


def _get_relative_path_reference(target: Path, source: Path, _prefix: str = '') -> Path:
    """Get a relative path reference from source to target.

    Recursively resolve a relative path to target from source, adding '..' as needed.
    This is useful for creating a relative path reference from a source file to a target file.

    Args:
        target: The target path to reference.
        source: The source path to reference from.
        _prefix: Internal prefix used during recursion.

    Returns:
        A Path object representing the relative path from source to target.

    Example:
        If source is '/a/b/c.py' and target is '/a/d/e.py', the relative path reference
        would be '../../d/e.py'.
    """
    # Recursively resolve a relative path to target from source, adding '..' as needed.
    # This is useful for creating a relative path reference from a source file to a target file.
    # For example, if source is '/a/b/c.py' and target is '/a/d/e.py', the relative path reference
    # would be '../../d/e.py'.
    if not target.is_absolute():  # pragma: no branch
        target = target.resolve()  # pragma: no cover
    try:
        return Path(f'{_prefix}{Path(target).relative_to(source)}')
    except ValueError:  # pragma: no cover
        return _get_relative_path_reference(target, source.parent, _prefix=f'{_prefix}../')


async def _run_task(
    task: Callable[[InputsT], Awaitable[OutputT] | OutputT],
    case: Case[InputsT, OutputT, MetadataT],
    retry: RetryConfig | None = None,
    timeout: float | None = None,
) -> EvaluatorContext[InputsT, OutputT, MetadataT]:
    """Run a task on a case and return the context for evaluators.

    Args:
        task: The task to run.
        case: The case to run the task on.
        retry: The retry config to use.
        timeout: The maximum number of seconds for each attempt, or None for no limit.

    Returns:
        An EvaluatorContext containing the inputs, actual output, expected output, and metadata.

    Raises:
        Exception: Any exception raised by the task.
        TimeoutError: If an attempt takes longer than `timeout`; like any other exception, `retry` may retry it.
    """

    async def _call_task() -> OutputT:
        if is_async_callable(task):
            return await await_maybe(task(case.inputs))
        # A plain `def` may still return an awaitable, which `to_thread.run_sync` would leave un-awaited.
        # Under a timeout, abandon the worker thread so the deadline is enforced instead of waiting for it.
        return await await_maybe(await to_thread.run_sync(task, case.inputs, abandon_on_cancel=timeout is not None))

    async def _call_task_with_timeout() -> OutputT:
        if timeout is None:
            return await _call_task()
        with anyio.move_on_after(timeout):
            return await _call_task()
        raise TimeoutError(f'Task timed out after {timeout:g}s')

    async def _run_once():
        task_run_ = _task_run.TaskRun()
        if _task_run.CURRENT_TASK_RUN.get() is not None:  # pragma: no cover
            raise RuntimeError('A task run has already been entered. Task runs should not be nested')

        token = _task_run.CURRENT_TASK_RUN.set(task_run_)
        try:
            with (
                logfire_span('execute {task}', task=get_unwrapped_task_name(task)) as task_span,
                context_subtree() as span_tree_,
            ):
                t0 = time.perf_counter()
                task_output_ = await _call_task_with_timeout()
                fallback_duration = time.perf_counter() - t0
            duration_ = _get_span_duration(task_span, fallback_duration)
            return task_run_, task_output_, duration_, span_tree_
        finally:
            _task_run.CURRENT_TASK_RUN.reset(token)

    if retry:
        # import from pydantic_ai.retries to trigger more descriptive import error if tenacity is missing
        from pydantic_ai.retries import retry as tenacity_retry  # pyright: ignore[reportPrivateImportUsage]

        _run_once = tenacity_retry(**retry)(_run_once)

    task_run, task_output, duration, span_tree = await _run_once()

    if isinstance(span_tree, SpanTree):  # pragma: no branch
        _task_run.extract_span_tree_metrics(task_run, span_tree)

    return EvaluatorContext[InputsT, OutputT, MetadataT](
        name=case.name,
        inputs=case.inputs,
        metadata=case.metadata,
        expected_output=case.expected_output,
        output=task_output,
        duration=duration,
        _span_tree=span_tree,
        attributes=task_run.attributes,
        metrics=task_run.metrics,
    )


async def _run_report_evaluators(
    report_evaluators: list[ReportEvaluator],
    report_ctx: ReportEvaluatorContext[Any, Any, Any],
) -> None:
    """Run report evaluators and append their analyses to the report."""
    report = report_ctx.report
    for report_eval in report_evaluators:
        evaluator_name = report_eval.get_serialization_name()
        with logfire_span(
            'report_evaluator: {evaluator_name}',
            evaluator_name=evaluator_name,
        ):
            try:
                result = await report_eval.evaluate_async(report_ctx)
            except Exception as e:
                report.report_evaluator_failures.append(
                    EvaluatorFailure(
                        name=evaluator_name,
                        error_message=f'{type(e).__name__}: {e}',
                        error_stacktrace=traceback.format_exc(),
                        source=report_eval.as_spec(),
                        error_type=type(e).__name__,
                    )
                )
            else:
                if isinstance(result, list):
                    report.analyses.extend(result)
                else:
                    report.analyses.append(result)


def _set_experiment_span_attributes(
    eval_span: logfire_api.LogfireSpan,
    report: EvaluationReport[Any, Any, Any],
    metadata: dict[str, Any] | None,
    n_cases: int,
    repeat: int,
) -> None:
    full_experiment_metadata: dict[str, Any] = {'n_cases': n_cases}
    if repeat > 1:
        full_experiment_metadata['repeat'] = repeat
    if metadata is not None:
        full_experiment_metadata['metadata'] = metadata
    if (averages := report.averages()) is not None:
        full_experiment_metadata['averages'] = averages
        if averages.assertions is not None:
            eval_span.set_attribute('assertion_pass_rate', averages.assertions)
    eval_span.set_attribute('logfire.experiment.metadata', full_experiment_metadata)

    if report.analyses:
        eval_span.set_attribute(
            'logfire.experiment.analyses',
            [analysis.model_dump() for analysis in report.analyses],
        )

    if report.report_evaluator_failures:
        eval_span.set_attribute(
            'logfire.experiment.report_evaluator_failures',
            [
                {
                    'name': f.name,
                    'error_message': f.error_message,
                    'error_stacktrace': f.error_stacktrace,
                    'source': f.source.model_dump(),
                }
                for f in report.report_evaluator_failures
            ],
        )


def _check_evaluate_arguments(repeat: int, max_concurrency: int | None, task_timeout: float | None) -> None:
    if repeat < 1:
        raise ValueError(f'repeat must be >= 1, got {repeat}')
    if max_concurrency is not None and max_concurrency < 1:
        raise ValueError(f'max_concurrency must be >= 1, got {max_concurrency}')
    if task_timeout is not None and (
        isinstance(task_timeout, bool) or not math.isfinite(task_timeout) or task_timeout <= 0
    ):
        raise ValueError(f'`task_timeout` must be a finite number of seconds greater than 0, got {task_timeout!r}')


def _split_cases_and_failures(
    cases_and_failures: Sequence[ReportCase | ReportCaseFailure],
) -> tuple[list[ReportCase], list[ReportCaseFailure]]:
    cases: list[ReportCase] = []
    failures: list[ReportCaseFailure] = []
    for item in cases_and_failures:
        if isinstance(item, ReportCase):
            cases.append(item)
        else:
            failures.append(item)
    return cases, failures


async def _run_task_and_evaluators(
    task: Callable[[InputsT], Awaitable[OutputT]] | Callable[[InputsT], OutputT],
    case: Case[InputsT, OutputT, MetadataT],
    report_case_name: str,
    dataset_evaluators: list[Evaluator[InputsT, OutputT, MetadataT]],
    retry_task: RetryConfig | None,
    retry_evaluators: RetryConfig | None,
    *,
    source_case_name: str | None = None,
    lifecycle: (
        type[CaseLifecycle[InputsT, OutputT, MetadataT]]
        | Callable[[Case[InputsT, OutputT, MetadataT]], CaseLifecycle[InputsT, OutputT, MetadataT]]
        | None
    ) = None,
    task_timeout: float | None = None,
) -> ReportCase[InputsT, OutputT, MetadataT] | ReportCaseFailure[InputsT, OutputT, MetadataT]:
    """Run a task on a case and evaluate the results.

    Args:
        task: The task to run.
        case: The case to run the task on.
        report_case_name: The name to use for this case in the report.
        dataset_evaluators: Evaluators from the dataset to apply to this case.
        retry_task: The retry config to use for running the task.
        retry_evaluators: The retry config to use for running the evaluators.
        source_case_name: The original case name before run-indexing (for multi-run experiments).
        lifecycle: Optional lifecycle class to instantiate for this case.
        task_timeout: The maximum number of seconds for each task attempt, or None for no limit.

    Returns:
        A ReportCase containing the evaluation results.
    """
    lc: CaseLifecycle[Any, Any, Any] | None = None
    result: ReportCase[InputsT, OutputT, MetadataT] | ReportCaseFailure[InputsT, OutputT, MetadataT] | None = None
    trace_id: str | None = None
    span_id: str | None = None
    with logfire_span(
        'case: {case_name}',
        task_name=get_unwrapped_task_name(task),
        case_name=report_case_name,
        inputs=case.inputs,
        metadata=case.metadata,
        expected_output=case.expected_output,
    ) as case_span:
        t0 = time.time()

        context = case_span.context
        if context is not None:  # pragma: no branch
            trace_id = f'{context.trace_id:032x}'
            span_id = f'{context.span_id:016x}'

        # The OTel test semantic conventions. Repeats of one case share its name, as they run the same test case.
        case_span.set_attribute('test.case.name', source_case_name or report_case_name)
        if source_case_name is not None:
            case_span.set_attribute('logfire.experiment.source_case_name', source_case_name)

        try:
            if lifecycle is not None:
                lc = lifecycle(case)

            if lc is not None:
                await lc.setup()

            scoring_context = await _run_task(task, case, retry_task, task_timeout)

            if lc is not None:
                scoring_context = await lc.prepare_context(scoring_context)

            case_span.set_attribute('output', scoring_context.output)
            case_span.set_attribute('task_duration', scoring_context.duration)
            case_span.set_attribute('metrics', scoring_context.metrics)
            case_span.set_attribute('attributes', scoring_context.attributes)

            evaluators = case.evaluators + dataset_evaluators
            evaluator_outputs_by_task: Sequence[list[EvaluationResult] | EvaluatorFailure] = []
            if evaluators:
                evaluator_outputs_by_task = await task_group_gather(
                    [lambda ev=ev: run_evaluator(ev, scoring_context, retry_evaluators) for ev in evaluators]
                )
            evaluator_failures = [o for o in evaluator_outputs_by_task if isinstance(o, EvaluatorFailure)]

            assertions, scores, labels = _group_evaluator_outputs_by_type(
                [
                    output if isinstance(output, list) else evaluator._reported_evaluation_names()  # pyright: ignore[reportPrivateUsage]
                    for evaluator, output in zip(evaluators, evaluator_outputs_by_task, strict=True)
                ]
            )
            case_span.set_attribute('assertions', _evaluation_results_adapter.dump_python(assertions))
            case_span.set_attribute('scores', _evaluation_results_adapter.dump_python(scores))
            case_span.set_attribute('labels', _evaluation_results_adapter.dump_python(labels))

            result = ReportCase[InputsT, OutputT, MetadataT](
                name=report_case_name,
                inputs=case.inputs,
                metadata=case.metadata,
                expected_output=case.expected_output,
                output=scoring_context.output,
                metrics=scoring_context.metrics,
                attributes=scoring_context.attributes,
                scores=scores,
                labels=labels,
                assertions=assertions,
                task_duration=scoring_context.duration,
                total_duration=time.time() - t0,  # this gets updated below, but is close enough for teardown
                source_case_name=source_case_name,
                trace_id=trace_id,
                span_id=span_id,
                evaluator_failures=evaluator_failures,
            )
        except Exception as exc:
            # Note: This error is not _actually_ escaping the span, so `escaped=True` on the following line is a lie.
            # However, I've added this because it affects the details of the otel span, and passing `escaped=True`
            # better matches the behavior from prior to this change.
            # We could consider changing this in the future.
            case_span.record_exception(exc, escaped=True)
            result = ReportCaseFailure[InputsT, OutputT, MetadataT](
                name=report_case_name,
                inputs=case.inputs,
                metadata=case.metadata,
                expected_output=case.expected_output,
                error_message=f'{type(exc).__name__}: {exc}',
                error_stacktrace=traceback.format_exc(),
                source_case_name=source_case_name,
                trace_id=trace_id,
                span_id=span_id,
            )
        finally:
            # Teardown exceptions are intentionally not caught here — they propagate
            # to the caller. If your teardown may raise and you don't want it to crash
            # the evaluation, handle exceptions within your teardown() implementation.
            # If you don't like this behavior, let us know and we can change it.
            if lc is not None:
                await lc.teardown(result)

    if isinstance(result, ReportCase):
        # Update the total duration to reflect the teardown time.
        # Note this means that modifications to this field inside the teardown will not be reflected.
        result.total_duration = _get_span_duration(case_span, time.time() - t0)

    assert result is not None
    return result


_evaluation_results_adapter = TypeAdapter(Mapping[str, EvaluationResult])


def _group_evaluator_outputs_by_type(
    evaluator_outputs: Sequence[list[EvaluationResult] | tuple[str, ...]],
) -> tuple[
    dict[str, EvaluationResult[bool]],
    dict[str, EvaluationResult[int | float]],
    dict[str, EvaluationResult[str]],
]:
    """Group evaluator outputs by their result type.

    Args:
        evaluator_outputs: One entry per evaluator, in evaluator order: its results, or for a failed evaluator
            the names it holds. Held names are numbered like results, so that a later result with the same name
            gets the suffix it would have if the failed evaluator had reported them. A custom evaluator holds only
            its default evaluation name, even if it would have returned a mapping with other names. A failed
            `StructuredJudge` holds every field it declares, including optional ones.

    Returns:
        A tuple of dictionaries mapping evaluator names to their results, grouped by result type:
        (success_evaluations, metric_evaluations, string_evaluations)
    """
    assertions: dict[str, EvaluationResult[bool]] = {}
    scores: dict[str, EvaluationResult[int | float]] = {}
    labels: dict[str, EvaluationResult[str]] = {}
    seen_names = set[str]()
    results_and_held_names = [item for output in evaluator_outputs for item in output]
    for item in results_and_held_names:
        base_name = name = item if isinstance(item, str) else item.name
        # Dedupe repeated names by adding a numeric suffix
        suffix = 1
        while name in seen_names:
            suffix += 1
            name = f'{base_name}_{suffix}'
        seen_names.add(name)
        if isinstance(item, str):
            continue
        if assertion := item.downcast(bool):
            assertions[name] = assertion
        elif score := item.downcast(int, float):
            scores[name] = score
        elif label := item.downcast(str):  # pragma: no branch
            labels[name] = label
    return assertions, scores, labels


def set_eval_attribute(name: str, value: Any) -> None:
    """Set an attribute on the current task run.

    Args:
        name: The name of the attribute.
        value: The value of the attribute.
    """
    current_case = _task_run.CURRENT_TASK_RUN.get()
    if current_case is not None:  # pragma: no branch
        current_case.record_attribute(name, value)


def increment_eval_metric(name: str, amount: int | float) -> None:
    """Increment a metric on the current task run.

    Args:
        name: The name of the metric.
        amount: The amount to increment by.
    """
    current_case = _task_run.CURRENT_TASK_RUN.get()
    if current_case is not None:  # pragma: no branch
        current_case.increment_metric(name, amount)


def _get_span_duration(span: logfire_api.LogfireSpan, fallback: float) -> float:
    """Calculate the duration of a span in seconds.

    We prefer to obtain the duration from a span for the sake of consistency with observability and to make
    the values more reliable during testing. However, if the span is not available (e.g. when using logfire_api
    without logfire installed), we fall back to the provided duration.

    Args:
        span: The span to calculate the duration for.
        fallback: The fallback duration to use if unable to obtain the duration from the span.

    Returns:
        The duration of the span in seconds.
    """
    try:
        return (span.end_time - span.start_time) / 1_000_000_000  # pyright: ignore[reportOperatorIssue, reportUnknownVariableType]
    except (AttributeError, TypeError):  # pragma: lax no cover
        return fallback


BaseEvalT = TypeVar('BaseEvalT', bound=BaseEvaluator)


def _evaluator_types(
    custom_evaluator_types: Sequence[
        type[Evaluator[InputsT, OutputT, MetadataT]] | EvaluatorFunc[InputsT, OutputT, MetadataT]
    ],
) -> list[type[Evaluator[InputsT, OutputT, MetadataT]]]:
    """Replace each evaluator function with an evaluator type that loads it, so it can be registered like a class."""
    evaluator_types: list[type[Evaluator[InputsT, OutputT, MetadataT]]] = []
    # The class or function behind each name, to tell a function sharing its name apart from one passed twice.
    sources: dict[str, set[int]] = {}
    function_names: list[str] = []
    for evaluator_type in custom_evaluator_types:
        if isinstance(evaluator_type, type):
            evaluator_types.append(evaluator_type)
            # Anything else is rejected when the registry is built.
            if issubclass(evaluator_type, BaseEvaluator):
                sources.setdefault(evaluator_type.get_serialization_name(), set()).add(id(evaluator_type))
        elif isinstance(evaluator_type, BaseEvaluator):
            raise TypeError(
                f'{evaluator_type!r} cannot be used in `custom_evaluator_types`, which takes evaluator classes and '
                'functions, not evaluator instances.'
            )
        else:
            function_type = _function_evaluator_type(evaluator_type)
            evaluator_types.append(function_type)
            name = function_type.get_serialization_name()
            function_names.append(name)
            sources.setdefault(name, set()).add(id(evaluator_type))

    for name in function_names:
        if len(sources[name]) > 1:
            raise ValueError(
                f'Duplicate evaluator name: {name!r}. An evaluator function is identified by its name, so it must be '
                'different from the names of the other `custom_evaluator_types`. Rename the function.'
            )
    return evaluator_types


def _function_evaluator_type(
    function: EvaluatorFunc[InputsT, OutputT, MetadataT],
) -> type[Evaluator[InputsT, OutputT, MetadataT]]:
    """Build an evaluator type that loads a serialized `FunctionEvaluator` for `function`.

    Its serialization name and dataclass fields match what `FunctionEvaluator` serializes to, so the registry and the
    JSON schema treat it like any other custom evaluator class, while instantiating it returns a `FunctionEvaluator`.
    """
    name = get_function_serialization_name(function)
    if name is None:
        raise TypeError(
            f'{function!r} cannot be used in `custom_evaluator_types`, as an evaluator function is identified by its '
            'name, which only a plain function defined with `def` has, not a lambda, bound method, `functools.partial` '
            'or other callable. Use a plain function or an `Evaluator` subclass instead.'
        )

    # Not instantiated itself (see `__new__`), so the fields only describe the serialized arguments.
    @dataclass(init=False, repr=False, eq=False)
    class LoadFunctionEvaluator(FunctionEvaluator[Any, Any, Any]):
        evaluation_name: str | None = None
        version: str | None = None

        def __new__(
            cls, *args: Any, evaluation_name: str | None = None, version: str | None = None
        ) -> FunctionEvaluator[Any, Any, Any]:
            if args:
                raise TypeError(
                    'an evaluator function only takes the `evaluation_name` and `version` arguments by name'
                )
            return FunctionEvaluator(function, evaluation_name=evaluation_name, version=version)

        @classmethod
        def get_serialization_name(cls) -> str:
            return name

    # Name the evaluator in errors about unexpected arguments, instead of this factory.
    LoadFunctionEvaluator.__new__.__qualname__ = name
    return LoadFunctionEvaluator


def _get_evaluator_registry(
    custom_types: Sequence[type[BaseEvalT]],
    base_class: type[BaseEvalT],
    defaults: Sequence[type[BaseEvalT]],
    label: str,
) -> Mapping[str, type[BaseEvalT]]:
    """Create a registry of evaluator types from default and custom types."""

    def _validate_evaluator(cls: type[BaseEvalT]) -> None:
        if not issubclass(cls, base_class):
            raise ValueError(
                f'All custom {label} classes must be subclasses of {base_class.__name__}, but {cls} is not'
            )
        if '__dataclass_fields__' not in cls.__dict__:
            raise ValueError(f'All custom {label} classes must be decorated with `@dataclass`, but {cls} is not')

    return build_registry(
        custom_types=custom_types,
        defaults=defaults,
        get_name=lambda cls: cls.get_serialization_name(),
        label=label,
        validate=_validate_evaluator,
    )


def _load_evaluator_from_registry(
    registry: Mapping[str, type[BaseEvalT]],
    spec: EvaluatorSpec,
    label: str,
    custom_types_param: str,
    context: str | None = None,
) -> BaseEvalT:
    """Load an evaluator from the registry based on a specification."""

    def instantiate(cls: type[BaseEvalT], args: tuple[object, ...], kwargs: dict[str, object]) -> BaseEvalT:
        evaluator = cls(*args, **kwargs)
        # A judge's settings are written in the file, which holds a `ToolOrOutput` as a mapping.
        if isinstance(evaluator, LLMJudge | StructuredJudge | GEval):
            evaluator.model_settings = restore_tool_choice(evaluator.model_settings, strict=True)
        return evaluator

    return load_from_registry(
        registry,
        spec,
        label=label,
        custom_types_param=custom_types_param,
        context=context,
        instantiate=instantiate,
    )


def _build_evaluator_schema_types(registry: Mapping[str, type[Any]]) -> list[Any]:
    """Build a list of schema types for evaluators from a registry."""
    return build_schema_types(registry)
