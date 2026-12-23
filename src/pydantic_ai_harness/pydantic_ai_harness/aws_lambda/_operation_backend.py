from __future__ import annotations

import functools
import math
from collections.abc import Awaitable, Callable, Mapping
from dataclasses import fields, replace
from typing import Any, Literal

from aws_durable_execution_sdk_python.concurrency.models import BatchResult
from aws_durable_execution_sdk_python.config import Duration, ParallelConfig, StepConfig, StepSemantics
from aws_durable_execution_sdk_python.retries import RetryDecision, RetryPresets
from aws_durable_execution_sdk_python.serdes import SerDes, SerDesContext
from pydantic import ConfigDict, TypeAdapter, ValidationError

from pydantic_ai.durable_exec import (
    DurableOperationId,
    JournalCallableOperationBackend,
    RoleBasedOperationConfig,
    is_non_retryable,
    model_error_retry_after,
)
from pydantic_ai.exceptions import ModelAPIError, UserError
from pydantic_ai.toolsets import ToolsetTool

from .._model_errors import ModelErrorCrossing, fails_every_attempt, model_error_in
from .._retry_after import MINIMUM_RETRY_AFTER_CAP, MODEL_OPERATION_IDS
from ._bridge import ENGINE_NAME, current_bridge, current_step_attempt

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
        if not isinstance(operation_id, MODEL_OPERATION_IDS):
            return await bridge.run_step(name, body, _not_retrying_non_retryable(config, is_non_retryable))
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
