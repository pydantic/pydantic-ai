from __future__ import annotations

import traceback
from collections.abc import Mapping
from dataclasses import replace
from typing import TYPE_CHECKING, Any, Protocol, cast, runtime_checkable

from opentelemetry.trace import get_current_span
from pydantic import (
    ConfigDict,
    TypeAdapter,
    ValidationError,
)
from typing_extensions import TypeVar

from pydantic_ai._instrumentation import record_exception, set_error_status
from pydantic_evals._utils import logfire_span

from .context import EvaluatorContext
from .evaluator import (
    EvaluationReason,
    EvaluationResult,
    EvaluationScalar,
    Evaluator,
    EvaluatorFailure,
    EvaluatorFunc,
    EvaluatorOutput,
    FunctionEvaluator,
)

if TYPE_CHECKING:
    from pydantic_ai.retries import RetryConfig


InputsT = TypeVar('InputsT', default=Any, contravariant=True)
OutputT = TypeVar('OutputT', default=Any, contravariant=True)
MetadataT = TypeVar('MetadataT', default=Any, contravariant=True)


def as_evaluator(
    evaluator: Evaluator[InputsT, OutputT, MetadataT] | EvaluatorFunc[InputsT, OutputT, MetadataT],
) -> Evaluator[InputsT, OutputT, MetadataT]:
    """Wrap a plain evaluator function in a `FunctionEvaluator`, leaving `Evaluator` instances as they are."""
    if isinstance(evaluator, Evaluator):
        # Pyright also narrows the function arm to an `Evaluator` subclass that's callable, with unknown
        # type parameters, but either way the value is an `Evaluator[InputsT, OutputT, MetadataT]`.
        return cast(Evaluator[InputsT, OutputT, MetadataT], evaluator)
    if isinstance(evaluator, type):
        raise TypeError(f'Expected an evaluator instance or function, got the class {evaluator.__name__!r}.')
    if not callable(evaluator):
        raise TypeError(f'Expected an evaluator instance or function, got {evaluator!r}.')
    return FunctionEvaluator(evaluator)


async def run_evaluator(
    evaluator: Evaluator[InputsT, OutputT, MetadataT],
    ctx: EvaluatorContext[InputsT, OutputT, MetadataT],
    retry: RetryConfig | None = None,
    *,
    include_content: bool = True,
) -> list[EvaluationResult] | EvaluatorFailure:
    """Run an evaluator and return the results.

    This function runs an evaluator on the given context and processes the results into
    a standardized format.

    Args:
        evaluator: The evaluator to run.
        ctx: The context containing the inputs, outputs, and metadata for evaluation.
        retry: The retry configuration to use for running the evaluator.
        include_content: When False, the evaluator's span records only the type of an exception it raises,
            not its message and stack trace, which can quote the inputs and output being evaluated.

    Returns:
        A list of evaluation results, or an evaluator failure if an exception is raised during its execution.

    Raises:
        ValueError: If the evaluator returns a value of an invalid type.
    """
    evaluate = evaluator.evaluate_async
    if retry is not None:
        # import from pydantic_ai.retries to trigger more descriptive import error if tenacity is missing
        from pydantic_ai.retries import retry as tenacity_retry  # pyright: ignore[reportPrivateImportUsage]

        evaluate = tenacity_retry(**retry)(evaluate)

    evaluator_version = evaluator.get_evaluator_version()
    evaluator_name = evaluator.get_default_evaluation_name()
    source = evaluator.as_spec()

    details: list[EvaluationResult] = []
    error: Exception | None = None
    try:
        # Keep `_span_name='evaluator: {evaluator_name}'` stable: existing logfire
        # queries filter on the span name, so only the user-facing msg_template changes.
        with logfire_span(
            'Calling evaluator: {evaluator_name}',
            evaluator_name=evaluator_name,
            _span_name='evaluator: {evaluator_name}',
        ) as evaluator_span:
            try:
                raw_results = await evaluate(ctx)

                try:
                    results = _EVALUATOR_OUTPUT_ADAPTER.validate_python(_convert_bool_like_results(raw_results))
                except ValidationError as e:
                    raise ValueError(
                        f'{evaluator!r}.evaluate returned a value of an invalid type: {raw_results!r}.'
                    ) from e

                results = _convert_to_mapping(results, scalar_name=evaluator_name)

                for name, result in results.items():
                    if not isinstance(result, EvaluationReason):
                        result = EvaluationReason(value=result)
                    details.append(
                        EvaluationResult(
                            name=name,
                            value=result.value,
                            reason=result.reason,
                            source=source,
                            evaluator_version=evaluator_version,
                        )
                    )
            except Exception as e:
                if include_content:
                    raise
                # An exception leaving the span is recorded with its message and stack trace, so record its type here.
                # Without `logfire`, `logfire-api` opens no span, and the current span is someone else's.
                if evaluator_span.is_recording():
                    span = get_current_span()
                    record_exception(span, e, include_content=False)
                    set_error_status(span, e, include_content=False)
                error = e
    except Exception as e:
        error = e

    if error is not None:
        return EvaluatorFailure(
            name=evaluator_name,
            error_message=f'{type(error).__name__}: {error}',
            error_stacktrace=''.join(traceback.format_exception(error)),
            source=source,
            error_type=type(error).__name__,
            evaluator_version=evaluator_version,
        )
    return details


# `EvaluationReason` is a plain dataclass, so pydantic would otherwise trust
# existing instances and skip validating `value` against the finite-float constraint.
_EVALUATOR_OUTPUT_ADAPTER = TypeAdapter[EvaluatorOutput](
    EvaluatorOutput, config=ConfigDict(revalidate_instances='always')
)


@runtime_checkable
class _ArrayLike(Protocol):
    """Anything with `ndim` and `item()`, such as a NumPy scalar or array, matched without importing NumPy."""

    @property
    def ndim(self) -> int: ...

    def item(self) -> object: ...


_ValueT = TypeVar('_ValueT')


def _convert_bool_like(value: _ValueT) -> _ValueT | bool:
    """Convert a zero-dimensional boolean, such as `numpy.bool_`, to `bool`, also as an `EvaluationReason.value`.

    Any other value is returned as it is, for validation to accept or reject.
    """
    if isinstance(value, EvaluationReason):
        converted = _convert_bool_like(value.value)
        return value if converted is value.value else replace(value, value=converted)
    # Plain values skip the runtime protocol check.
    if not isinstance(value, (bool, int, float, str)) and isinstance(value, _ArrayLike) and value.ndim == 0:
        item = value.item()
        if isinstance(item, bool):
            return item
    return value


def _convert_bool_like_results(output: EvaluatorOutput) -> EvaluatorOutput:
    """Convert each boolean scalar in an evaluator output to `bool`, before validation turns it into a float.

    NumPy and pandas checks return `numpy.bool_`, which validation would record as a score instead of an assertion.
    """
    if isinstance(output, Mapping):
        return {name: _convert_bool_like(result) for name, result in output.items()}
    return _convert_bool_like(output)


def _convert_to_mapping(
    result: EvaluatorOutput, *, scalar_name: str
) -> Mapping[str, EvaluationScalar | EvaluationReason]:
    """Convert an evaluator output to a mapping from names to scalar values or evaluation reasons.

    Args:
        result: The evaluator output to convert.
        scalar_name: The name to use for a scalar result.

    Returns:
        A mapping from names to scalar values or evaluation reasons.
    """
    if isinstance(result, Mapping):
        return result
    return {scalar_name: result}
