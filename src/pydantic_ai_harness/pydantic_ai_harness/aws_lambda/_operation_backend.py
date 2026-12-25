from __future__ import annotations

import functools
import json
import math
from collections.abc import Awaitable, Callable, Generator, Mapping
from contextlib import contextmanager
from dataclasses import fields, replace
from typing import TYPE_CHECKING, Any, Literal

from aws_durable_execution_sdk_python import exceptions as sdk_exceptions
from aws_durable_execution_sdk_python.concurrency.models import BatchResult
from aws_durable_execution_sdk_python.config import Duration, ParallelConfig, StepConfig, StepSemantics
from aws_durable_execution_sdk_python.exceptions import DurableExecutionsError
from aws_durable_execution_sdk_python.lambda_service import ErrorObject
from aws_durable_execution_sdk_python.retries import RetryDecision, RetryPresets
from aws_durable_execution_sdk_python.serdes import SerDes, SerDesContext
from pydantic import ConfigDict, JsonValue, TypeAdapter, ValidationError
from typing_extensions import TypedDict

from pydantic_ai.durable_exec import (
    DurableOperationId,
    JournalCallableOperationBackend,
    RoleBasedOperationConfig,
    is_non_retryable,
    model_error_retry_after,
)
from pydantic_ai.durable_exec._toolset import FAILED_UNIT_SIDE_EFFECTS_KEY, failed_unit_side_effects
from pydantic_ai.exceptions import ModelAPIError, RetryModelRequest, UserError
from pydantic_ai.toolsets import ToolsetTool

from .._model_errors import (
    ERROR_CARRYING_MODEL_OPERATION_IDS,
    ModelErrorCrossing,
    fails_every_attempt,
    model_error_in,
)
from .._retry_after import MINIMUM_RETRY_AFTER_CAP, MODEL_OPERATION_IDS
from ._bridge import ENGINE_NAME, StepBridge, current_bridge, current_step_attempt

if TYPE_CHECKING:
    from aws_durable_execution_sdk_python.exceptions import DurableOperationError, StepError
else:
    # SDK 1.x has neither: there, `_FailedUnitError` is never raised (see `_KEEPS_ERROR_DATA`).
    DurableOperationError = getattr(sdk_exceptions, 'DurableOperationError', DurableExecutionsError)
    StepError = getattr(sdk_exceptions, 'StepError', DurableExecutionsError)

TOOL_CONFIG_KEY = 'aws_lambda'
# Derived rather than listed so a new SDK `StepConfig` field is accepted, not rejected as unknown.
_STEP_CONFIG_FIELDS = frozenset(field.name for field in fields(StepConfig))
_STEP_CONFIG_MAPPING_ADAPTER = TypeAdapter(dict[str, object])
_RETRY_STRATEGY_ADAPTER: TypeAdapter[Callable[[Exception, int], RetryDecision] | None] = TypeAdapter(
    Callable[[Exception, int], RetryDecision] | None,
    config=ConfigDict(arbitrary_types_allowed=True),
)
_STEP_SEMANTICS_ADAPTER = TypeAdapter(StepSemantics)
_SERDES_ADAPTER: TypeAdapter[SerDes[object] | None] = TypeAdapter(
    SerDes[object] | None, config=ConfigDict(arbitrary_types_allowed=True)
)
_STEP_CONFIG_VALUE_ADAPTERS = {
    'retry_strategy': (_RETRY_STRATEGY_ADAPTER, 'a callable or None'),
    'step_semantics': (_STEP_SEMANTICS_ADAPTER, 'StepSemantics'),
    'serdes': (_SERDES_ADAPTER, 'SerDes or None'),
}


class AWSLambdaOperationConfig(RoleBasedOperationConfig[StepConfig | None]):
    def __init__(self, base: Mapping[str, Any] | None) -> None:
        base_config = _parse_step_config(base)
        self.base_step_config = base_config
        """The `StepConfig` every step gets unless a tool's metadata overrides it."""
        self.serdes = _serdes(base_config)
        """The configured `serdes`, which a `parallel` operation's results are checkpointed with too."""
        self.parallel_config = _parallel_config(self.serdes)

        def resolve_tool(
            operation_id: DurableOperationId, tool: object | None, tool_name: str
        ) -> StepConfig | Literal[False] | None:
            del operation_id
            toolset_tool = _toolset_tool(tool)
            metadata = toolset_tool.tool_def.metadata if toolset_tool is not None else None
            metadata_config: object = metadata.get(TOOL_CONFIG_KEY) if metadata is not None else None
            if metadata_config is False:
                return False
            if metadata_config is not None and not isinstance(metadata_config, dict):
                raise UserError(
                    f'Tool {tool_name!r} has invalid {TOOL_CONFIG_KEY!r} metadata: expected a dict '
                    f'(`{ENGINE_NAME} durable config`) or `False`, got {type(metadata_config).__name__}.'
                )
            config = dict(base or {})
            if metadata_config:
                try:
                    config.update(_STEP_CONFIG_MAPPING_ADAPTER.validate_python(metadata_config, strict=True))
                except ValidationError:
                    # Raised as a `ValidationError`, this would reach the model as invalid tool arguments.
                    raise UserError(
                        f'Tool {tool_name!r} has invalid {TOOL_CONFIG_KEY!r} metadata: '
                        'step config keys must be strings.'
                    ) from None
            return _parse_step_config(config)

        super().__init__(
            model=base_config, event=base_config, capability=base_config, tool=base_config, resolve_tool=resolve_tool
        )


class AWSLambdaOperationBackend(JournalCallableOperationBackend[StepConfig | None]):
    def __init__(
        self,
        *,
        agent_name: str,
        default_model_id: str | None,
        config: AWSLambdaOperationConfig,
    ) -> None:
        super().__init__(agent_name=agent_name, default_model_id=default_model_id, config=config)

    def execution_attempt(self) -> int:
        # The SDK's retry strategy also waits a model error's `retry_after`, so its attempt counts those runs too.
        return current_step_attempt()

    async def execute(
        self,
        *,
        operation_id: DurableOperationId,
        name: str,
        body: Callable[[], Awaitable[object]],
        cache_key: tuple[object, ...],
        config: StepConfig | None,
    ) -> object:
        del cache_key

        bridge = current_bridge()
        # Execution in a durable context guarantees a bridge.
        assert bridge is not None
        if not isinstance(operation_id, ERROR_CARRYING_MODEL_OPERATION_IDS):
            return await _run_unit_step(bridge, name, body, config)
        config = _deciding_on_model_errors(
            _waiting_retry_after(_not_retrying_non_retryable(config, fails_every_attempt))
        )
        try:
            return await bridge.run_step(name, functools.partial(_raising_crossing, body), config)
        except Exception as error:
            # The SDK raises its own error for a failed step, which keeps only the message, on the first run and on
            # a replay alike.
            if (model_error := model_error_in(error)) is not None:
                raise model_error from error
            raise


async def _run_unit_step(
    bridge: StepBridge, name: str, body: Callable[[], Awaitable[object]], config: StepConfig | None
) -> object:
    """Run a step that isn't a model request, raising a failure that carries side effects with the original's type.

    The SDK fails the step with its own `StepError`, rebuilt from what it checkpointed, on the first run and on a
    replay alike. When the body's error carried what the body enqueued and emitted, the step checkpointed them as a
    `_FailedUnitError` (see `_failed_unit_side_effects_in_data`): the error is raised again as the `StepError` the
    SDK would have raised for the original error, carrying them for `AWSLambdaDurability` to deliver. So hooks,
    fallbacks and the handler see the original error's type, never the harness class.
    """
    step_config = _looking_through_failed_units(_not_retrying_non_retryable(config, is_non_retryable))
    # The SDK checkpoints an error's data as is, without the step's `serdes`, which may encrypt what it records: under
    # one, a failed step drops them rather than checkpoint them in the clear.
    carry = _KEEPS_ERROR_DATA and _serdes(config) is None
    try:
        return await bridge.run_step(name, functools.partial(_raising_failed_unit, body, carry=carry), step_config)
    except DurableOperationError as error:
        if not _KEEPS_ERROR_DATA or (failed_unit := _failed_unit_in(error)) is None:
            raise
        failed = error
    # Rebuilt outside the `except`, so the SDK's error for the `_FailedUnitError` isn't left on it as `__context__`.
    raise _rebuilt_step_error(failed, failed_unit)


def _rebuilt_step_error(error: DurableOperationError, failed_unit: _FailedUnit) -> Exception:
    """The `StepError` the SDK would have raised for the original error, carrying what its step enqueued and emitted.

    The SDK checkpoints no stack trace for an error it didn't raise itself, the original's or the `_FailedUnitError`'s,
    so the rebuilt error has the same, empty, one.
    """
    try:
        _recorded_error(error, failed_unit['type']).raise_as_operation_error(StepError)
    except StepError as rebuilt:
        setattr(rebuilt, FAILED_UNIT_SIDE_EFFECTS_KEY, failed_unit['side_effects'])
        return rebuilt
    raise AssertionError('`raise_as_operation_error` always raises.')  # pragma: no cover


_FAILED_UNIT_DATA_LIMIT = 32 * 1024
"""The longest checkpointed error data that carries what a failed step's body enqueued and emitted, in characters.

The data counts toward the execution's checkpoint budget like a step result, so a larger one, like that of a tool that
enqueued a file, fails the step without them, as a body whose side effects can't be dumped as JSON does.
"""

_KEEPS_ERROR_DATA = hasattr(sdk_exceptions, 'DurableOperationError')
"""Whether the SDK checkpoints a failed step's error data, which it does for a `DurableOperationError` from SDK 2.0.

Checked by the class rather than the SDK's version, as that's what `ErrorObject.from_exception` keeps the data for.
On SDK 1.x it records the error's message and class name only, so a failed step drops what its body enqueued and
emitted, as before.
"""

_DECIDED_BY_TYPE = (RetryModelRequest, ModelAPIError, DurableExecutionsError)
"""The errors a step fails with as themselves, whatever their body enqueued and emitted, with those `is_non_retryable`.

The retry strategy and the run decide on them by their class: a model error, a request for another model attempt, an
error a retry can't fix, and the SDK's own errors, like a fatal `ExecutionError`, which the SDK doesn't retry.
"""


class _FailedUnit(TypedDict):
    type: str
    """The error type the SDK would have checkpointed for the original error."""
    side_effects: JsonValue
    """What the step's body enqueued and emitted, as `carrying_unit_side_effects` put it on the error."""


_FAILED_UNIT_ADAPTER: TypeAdapter[_FailedUnit] = TypeAdapter(_FailedUnit)


class _FailedUnitError(DurableOperationError):
    """A step body's error that carries what the body enqueued and emitted, with both encoded in its `data`.

    The SDK checkpoints a failed step's error as its message, its class's qualified name and, for a
    `DurableOperationError` only, its `data`, and raises a `StepError` rebuilt from them. The retry strategy decides
    on `error`, the original.
    """

    def __init__(self, error: Exception, data: str) -> None:
        super().__init__(message=str(error), data=data)
        self.error = error


_FAILED_UNIT_ERROR_TYPE = f'{_FailedUnitError.__module__}.{_FailedUnitError.__qualname__}'
"""The error type the SDK checkpoints a `_FailedUnitError` with, its qualified name like any other error's."""


async def _raising_failed_unit(body: Callable[[], Awaitable[object]], *, carry: bool) -> object:
    with _failed_unit_side_effects_in_data(carry=carry):
        return await body()


@contextmanager
def _failed_unit_side_effects_in_data(*, carry: bool) -> Generator[None]:
    """Raise a step body's error that carries what the body enqueued and emitted as a `_FailedUnitError`.

    What it carried is taken off every error, so an enclosing unit the error goes on to end doesn't carry it too.
    An error decided on by its class (`_DECIDED_BY_TYPE`), or whose encoding is over the limit, is raised as itself,
    and its step drops them, on the first run as on a replay of the checkpointed failure.
    """
    try:
        yield
    except Exception as error:
        side_effects = failed_unit_side_effects(error)
        if side_effects is None or not carry or _decided_by_type(error):
            raise
        failed_unit: _FailedUnit = {'type': _recorded_error_type(error), 'side_effects': side_effects}
        # `json.dumps` without an indent writes a single line.
        data = json.dumps(failed_unit)
        if len(data) > _FAILED_UNIT_DATA_LIMIT:
            raise
        raise _FailedUnitError(error, data) from error


def _decided_by_type(error: Exception) -> bool:
    return isinstance(error, _DECIDED_BY_TYPE) or is_non_retryable(error)


def _recorded_error_type(error: Exception) -> str:
    """The error type the SDK checkpoints for a step that failed with `error`."""
    error_type = ErrorObject.from_exception(error).type
    # `ErrorObject.from_exception` always records the type.
    assert error_type is not None
    return error_type


def _failed_unit_in(error: DurableOperationError) -> _FailedUnit | None:
    """What a step that failed with a `_FailedUnitError` checkpointed, if `error` is the SDK's error for one.

    Only this module's `_FailedUnitError` is trusted to carry side effects, by the qualified name the SDK checkpointed:
    any other error's data, like an application error's of the same name, isn't.
    """
    if error.error_type != _FAILED_UNIT_ERROR_TYPE or error.data is None:
        return None
    try:
        return _FAILED_UNIT_ADAPTER.validate_json(error.data)
    except ValidationError:  # pragma: no cover
        # Only `_failed_unit_side_effects_in_data` raises the class, with valid data.
        return None


def _recorded_error(error: DurableOperationError, error_type: str) -> ErrorObject:
    """The error the SDK would have checkpointed for the original error of the `_FailedUnitError` `error` stands for."""
    return ErrorObject(message=error.message, type=error_type, data=None, stack_trace=error.stack_trace)


def _looking_through_failed_units(config: StepConfig) -> StepConfig:
    """A step's config whose retry strategy decides on the original error a `_FailedUnitError` carries.

    So the strategy a user configured sees the error the body raised, as it would if the body hadn't enqueued or
    emitted anything.
    """
    strategy = config.retry_strategy
    assert strategy is not None

    def retry_strategy(error: Exception, attempts_made: int) -> RetryDecision:
        return strategy(error.error if isinstance(error, _FailedUnitError) else error, attempts_made)

    return replace(config, retry_strategy=retry_strategy)


async def _raising_crossing(body: Callable[[], Awaitable[object]]) -> object:
    """Run a model step's body, raising a model error as a `ModelErrorCrossing` the caller rebuilds it from."""
    try:
        return await body()
    except ModelAPIError as error:
        if (crossing := ModelErrorCrossing.of(error)) is None:
            raise
        raise crossing from error


def _deciding_on_model_errors(config: StepConfig) -> StepConfig:
    """A model step's config whose retry strategy decides on the model error a `ModelErrorCrossing` carries.

    So the strategy a user configured sees the error the model raised, as it would without the crossing.
    """
    strategy = config.retry_strategy
    assert strategy is not None

    def retry_strategy(error: Exception, attempts_made: int) -> RetryDecision:
        return strategy(error.error if isinstance(error, ModelErrorCrossing) else error, attempts_made)

    return replace(config, retry_strategy=retry_strategy)


def _not_retrying_non_retryable(
    config: StepConfig | None, fails_every_attempt: Callable[[Exception], bool]
) -> StepConfig:
    """A step's config whose retry strategy fails an error a retry can't fix once, rather than retrying it.

    For a model step, that includes a rejected request, like a 400, which the provider rejects again. The step's
    retry strategy, the SDK's default when none is set, retries any other error as before. The SDK's own strategies
    retry every error, so without this a step that raised `UsageLimitExceeded`, say, would run again up to the
    strategy's attempt limit and fail the same way each time.
    """
    step_config = config or StepConfig()
    strategy = step_config.retry_strategy or RetryPresets.default()

    def retry_strategy(error: Exception, attempts_made: int) -> RetryDecision:
        if fails_every_attempt(error):
            return RetryDecision.no_retry()
        return strategy(error, attempts_made)

    return replace(step_config, retry_strategy=retry_strategy)


def _waiting_retry_after(config: StepConfig | None) -> StepConfig:
    """A model step's config whose retry strategy waits the `retry_after` a model error asked for.

    The step's retry strategy, the SDK's default when none is set, still decides whether to retry. When it does and
    the model error has a `retry_after`, the SDK suspends the execution for that long instead of the strategy's delay,
    rounded up to whole seconds and at least one, as the SDK's own strategies wait. A strategy is a function with no
    maximum to read, so the wait is capped at the strategy's own delay for the attempt or a minute, whichever is
    longer.
    """
    step_config = config or StepConfig()
    strategy = step_config.retry_strategy or RetryPresets.default()

    def retry_strategy(error: Exception, attempts_made: int) -> RetryDecision:
        decision = strategy(error, attempts_made)
        if not decision.should_retry:
            return decision
        delay = model_error_retry_after(error, maximum=max(decision.delay_seconds, MINIMUM_RETRY_AFTER_CAP))
        if delay is None:
            return decision
        # Like the SDK's own strategies, wait at least a second: a `Retry-After: 0` asks for no wait.
        return RetryDecision.retry(Duration(seconds=max(1, math.ceil(delay))))

    return replace(step_config, retry_strategy=retry_strategy)


def _serdes(config: StepConfig | None) -> SerDes[Any] | None:
    return config.serdes if config is not None else None  # pyright: ignore[reportUnknownMemberType,reportUnknownVariableType]


def _parallel_config(serdes: SerDes[Any] | None) -> ParallelConfig | None:
    return None if serdes is None else ParallelConfig(serdes=_BatchResultSerDes(serdes), item_serdes=serdes)


class _BatchResultSerDes(SerDes[BatchResult[Any]]):
    """Checkpoints a `parallel` operation's `BatchResult` through a serializer of plain values."""

    def __init__(self, inner: SerDes[Any]) -> None:
        self._inner = inner

    def serialize(self, value: BatchResult[Any], serdes_context: SerDesContext) -> str:
        data: dict[str, Any] = value.to_dict()  # pyright: ignore[reportUnknownMemberType,reportUnknownVariableType]
        return self._inner.serialize(data, serdes_context)

    def deserialize(self, data: str, serdes_context: SerDesContext) -> BatchResult[Any]:
        batch: BatchResult[Any] = BatchResult.from_dict(self._inner.deserialize(data, serdes_context))  # pyright: ignore[reportUnknownMemberType,reportUnknownVariableType]
        return batch


def _parse_step_config(config: Mapping[str, Any] | None) -> StepConfig | None:
    """Validate and build a `StepConfig` from a step configuration mapping."""
    if not config:
        return None
    unknown = sorted(set(config) - _STEP_CONFIG_FIELDS)
    if unknown:
        raise UserError(
            f'Unknown {TOOL_CONFIG_KEY!r} step config {"key" if len(unknown) == 1 else "keys"} '
            f'{", ".join(repr(key) for key in unknown)}. Supported keys are '
            f'{", ".join(repr(field) for field in sorted(_STEP_CONFIG_FIELDS))}.'
        )
    for key, value in config.items():
        _validate_step_config_value(key, value)
    return StepConfig(**config)


def _validate_step_config_value(key: str, value: object) -> None:
    adapter_config = _STEP_CONFIG_VALUE_ADAPTERS.get(key)
    if adapter_config is None:
        return
    adapter, expected = adapter_config
    try:
        adapter.validate_python(value, strict=True)
    except ValidationError:
        raise UserError(
            f'Invalid {TOOL_CONFIG_KEY!r} step config value for {key!r}: expected {expected}, '
            f'got {type(value).__name__}.'
        ) from None


def _toolset_tool(value: object | None) -> ToolsetTool[Any] | None:
    if isinstance(value, ToolsetTool):
        return value  # pyright: ignore[reportUnknownVariableType]
    return None
