from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import math
import re
from collections.abc import Callable, Generator, Mapping, Sequence
from contextlib import AbstractAsyncContextManager, contextmanager
from dataclasses import dataclass, replace
from datetime import timedelta
from typing import Any, Generic, Literal, TypeVar, cast

from anyio.from_thread import BlockingPortal, start_blocking_portal
from durabletask import task
from durabletask.exception_properties import ExceptionPropertiesProvider
from durabletask.grpc_options import GrpcChannelOptions
from durabletask.internal import helpers as _helpers, orchestrator_service_pb2 as _pb
from durabletask.serialization import JsonDataConverter
from durabletask.worker import TaskHubGrpcWorker
from google.protobuf.json_format import MessageToDict, ParseDict
from pydantic import JsonValue, TypeAdapter, ValidationError
from pydantic_core import PydanticSerializationError

from pydantic_ai.durable_exec import (
    BoundDurableOperation,
    DurableOperation,
    DurableOperationConfig,
    DurableOperationId,
    JournalOperationNamer,
    ParameterTransports,
    RegisteredOperationBackend,
    ToolsetGetInstructionsId,
    ToolsetGetToolsId,
    durable_unit_scope,
    is_non_retryable,
    model_error_retry_after,
)
from pydantic_ai.durable_exec._toolset import (
    FAILED_UNIT_SIDE_EFFECTS_KEY,
    failed_unit_side_effects,
    load_failed_unit_side_effects,
)
from pydantic_ai.exceptions import ModelAPIError, RetryModelRequest, UserError

from .._model_errors import (
    ModelErrorCrossing,
    fails_every_attempt,
    model_error_in,
    rebuild_model_error,
)
from .._non_retryable import failure_record, rebuild_failure
from .._retry_after import MINIMUM_RETRY_AFTER_CAP, MODEL_OPERATION_IDS
from ._bridge import current_loop
from ._transports import INPUT, JsonTransport

ParamsT = TypeVar('ParamsT')
WireT = TypeVar('WireT')
ResultT = TypeVar('ResultT')
__all__ = ('AzureDurableTaskOperationBackend',)


_JSON = TypeAdapter[JsonValue](JsonValue)
_JSON_OBJECT = TypeAdapter[dict[str, JsonValue]](dict[str, JsonValue])
_RESULT_FORMAT: Literal['pydantic-ai-durabletask-result-v1'] = 'pydantic-ai-durabletask-result-v1'
_ESCAPED_NAME_CHARACTER = re.compile(r'-|[^a-zA-Z0-9_.`+:-]')
_DEFAULT_CONFIG = object()


class _AzureDurableTaskNamer(JournalOperationNamer):
    def operation_name(self, operation_id: DurableOperationId) -> str:
        original = super().operation_name(operation_id)
        name = _ESCAPED_NAME_CHARACTER.sub(lambda match: '--' if match[0] == '-' else f'-x{ord(match[0]):X}-', original)
        if len(name) > 100:
            name = f'{name[:83]}-{hashlib.sha256(original.encode()).hexdigest()[:16]}'
        return name


class SerializationFailure(UserError):
    def __init__(self, error: Exception) -> None:
        super().__init__(f'Durable Task serialization failed: {error}')


@dataclass(kw_only=True)
class _ActivityResult:
    format: Literal['pydantic-ai-durabletask-result-v1']
    value: JsonValue = None
    error: str | None = None
    retry_after: float | None = None
    """The wait a model error asked for before the model activity is attempted again.

    See `_BoundOperation._call_waiting_retry_after`.
    """
    failure: dict[str, JsonValue] | None = None
    """The `TaskFailureDetails` the model error would have failed the activity with, as JSON."""
    non_retryable: dict[str, str] | None = None
    """The error a retry can't fix that the activity failed with, which the orchestration raises.

    The SDK's retry policy retries every activity failure, so the activity completes with the error instead.
    """
    model_error: dict[str, JsonValue] | None = None
    """The model error a retry can't fix that a model activity failed with, which the orchestration raises.

    Recorded with `model_error_record`, so the orchestration raises it as its own class.
    """


_RESULT = TypeAdapter(_ActivityResult)


def _failure(error: UserError) -> object:
    return _RESULT.dump_python(_ActivityResult(format=_RESULT_FORMAT, error=str(error)), mode='json')


def _retry_after_result(error: Exception, failed_with: Exception) -> object | None:
    """The result a model activity records instead of failing with `error`, when a model error asked to wait.

    The SDK's retry policy can't wait longer or shorter than its own backoff for one failure, so the activity completes
    with the wait instead, and the orchestration waits it on a durable timer before attempting the activity again; see
    `_BoundOperation._call_waiting_retry_after`. The failure details travel with it, so an orchestration that doesn't
    attempt the activity again fails the way the activity would have, with `failed_with`.
    """
    retry_after = model_error_retry_after(error, maximum=math.inf)
    if retry_after is None:
        return None
    # The SDK builds an activity's failure details with this internal helper; there is no public equivalent.
    failure = _JSON_OBJECT.validate_python(MessageToDict(_helpers.new_failure_details(failed_with)))
    return _RESULT.dump_python(
        _ActivityResult(format=_RESULT_FORMAT, retry_after=retry_after, failure=failure), mode='json'
    )


def _retry_after_cap(policy: task.RetryPolicy, attempts: int) -> float:
    """The longest wait before the attempt after `attempts`: the policy's `max_retry_interval`, if it sets one.

    Without one, the policy's own backoff for the attempt or a minute, whichever is longer.
    """
    if policy.max_retry_interval is not None:
        return policy.max_retry_interval.total_seconds()
    backoff = policy.first_retry_interval.total_seconds() * (policy.backoff_coefficient or 1.0) ** (attempts - 1)
    return max(backoff, MINIMUM_RETRY_AFTER_CAP)


def _continued_policy(policy: task.RetryPolicy, attempts: int, elapsed: timedelta) -> task.RetryPolicy:
    """The retry policy for the attempts `policy` has left after `attempts`, with the backoff where it left off."""
    # In seconds, as the SDK works out its backoff, so a long one is capped before it can overflow a `timedelta`.
    first_retry_interval = policy.first_retry_interval.total_seconds() * (policy.backoff_coefficient or 1.0) ** attempts
    if policy.max_retry_interval is not None:
        first_retry_interval = min(first_retry_interval, policy.max_retry_interval.total_seconds())
    retry_timeout = policy.retry_timeout
    return task.RetryPolicy(
        first_retry_interval=timedelta(seconds=first_retry_interval),
        max_number_of_attempts=policy.max_number_of_attempts - attempts,
        backoff_coefficient=policy.backoff_coefficient,
        max_retry_interval=policy.max_retry_interval,
        retry_timeout=max(retry_timeout - elapsed, timedelta()) if retry_timeout is not None else None,
    )


class _BoundOperation(BoundDurableOperation[ParamsT, WireT, ResultT], Generic[ParamsT, WireT, ResultT]):
    def __init__(
        self, operation: DurableOperation[ParamsT, WireT, ResultT], *, name: str, options: task.RetryPolicy | None
    ) -> None:
        self._operation = operation
        self._name = name
        self._options = options

    @property
    def operation(self) -> DurableOperation[ParamsT, WireT, ResultT]:
        return self._operation

    def _failed_activity_model_error(self, failed: task.TaskFailedError) -> Exception | None:
        """The model error a failed model activity raised, if any.

        Otherwise `failed` carries what the activity's body enqueued and emitted, for `AzureDurableTaskDurability` to
        deliver.
        """
        side_effects = _take_failed_unit_side_effects(failed)
        # A model activity raised a `ModelErrorCrossing`, whose message the failure keeps.
        if (
            isinstance(self.operation.operation_id, MODEL_OPERATION_IDS)
            and (model_error := model_error_in(failed)) is not None
        ):
            return model_error
        if side_effects is not None:
            setattr(failed, FAILED_UNIT_SIDE_EFFECTS_KEY, side_effects)
        return None

    async def __call__(self, params: ParamsT, *, config: object | None = _DEFAULT_CONFIG) -> ResultT:
        loop = current_loop()
        if loop is None:  # pragma: no cover - core only calls bound operations inside a durable context
            return await self.operation.handler(params)
        if loop.abandoned:
            # Fail fast, so best-effort cleanup like withdrawing a pending model response gives up instead of waiting.
            raise UserError('Agent cleanup started durable work after its orchestration was abandoned.')
        # Discovery builders pass None for inherited configuration, not a per-tool override.
        if config is _DEFAULT_CONFIG or (
            config is None and isinstance(self.operation.operation_id, (ToolsetGetToolsId, ToolsetGetInstructionsId))
        ):
            config = self._options
        if config is not None and not isinstance(
            config, task.RetryPolicy
        ):  # pragma: no cover - typed resolvers return a policy
            raise UserError('Durable Task activity configuration must be a `durabletask.task.RetryPolicy`.')
        try:
            recorded = await self._call_waiting_retry_after(
                _JSON.validate_python(self.operation.parameter_transport.dump(params)), config
            )
        except task.TaskFailedError as failed:
            if (model_error := self._failed_activity_model_error(failed)) is not None:
                raise model_error from failed
            raise
        if recorded.error is not None:
            raise UserError(recorded.error)
        if recorded.non_retryable is not None:
            raise rebuild_failure(recorded.non_retryable)
        if recorded.model_error is not None:
            raise rebuild_model_error(recorded.model_error) or UserError(
                f'Activity {self._name!r} failed with a model error this worker cannot rebuild.'
            )
        return self.operation.result_codec.load(recorded.value)

    async def _call_waiting_retry_after(self, payload: JsonValue, policy: task.RetryPolicy | None) -> _ActivityResult:
        """Call the activity, and again after each wait a model error asked for, within the retry policy.

        Only a model activity whose retry policy allows another attempt asks for a wait; see `_retry_after_result`.
        Each call carries the retry policy, continued from the attempts before it, so a failure that asks for no wait
        gets the policy's own backoff and the activity is attempted no more often than the policy allows.
        `asyncio.sleep` waits on a durable timer here.
        """
        loop = current_loop()
        assert loop is not None
        started = loop.time()
        attempts = 0
        call_policy = policy
        while True:
            pending = loop.context.call_activity(
                self._name, input=payload, retry_policy=call_policy, return_type=object
            )
            recorded = _RESULT.validate_python(await loop.wait(pending))
            if recorded.retry_after is None:
                return recorded
            assert policy is not None, 'Only a model activity with a retry policy asks for a wait.'
            # The SDK counts a retried activity's attempts on the task, but doesn't expose the count.
            attempts += pending._attempt_count if isinstance(pending, task.RetryableTask) else 1  # pyright: ignore[reportPrivateUsage]
            if attempts >= policy.max_number_of_attempts or (
                policy.retry_timeout is not None and loop.time() - started >= policy.retry_timeout.total_seconds()
            ):
                assert recorded.failure is not None
                failure = ParseDict(recorded.failure, _pb.TaskFailureDetails())
                raise task.TaskFailedError(
                    f'{loop.context.instance_id}: Activity {self._name!r} failed: {failure.errorMessage}', failure
                )
            await asyncio.sleep(min(recorded.retry_after, _retry_after_cap(policy, attempts)))  # noqa: TID251  (not converted to anyio yet)
            call_policy = _continued_policy(policy, attempts, timedelta(seconds=loop.time() - started))


async def _run_operation(
    operation: DurableOperation[ParamsT, WireT, ResultT], params: ParamsT, *, wait_retry_after: bool
) -> object:
    """Run the operation in its activity, and record its result, an error a retry can't fix, or a model error's wait.

    A model activity's model error crosses with its type, see `_model_errors`.
    """
    try:
        result = await operation.handler(params)
    except Exception as exc:
        # Taken off the error whatever the activity does with it, so only `_carry_failed_unit_side_effects` keeps them.
        side_effects = failed_unit_side_effects(exc)
        crossing = ModelErrorCrossing.from_unit(operation.operation_id, exc)
        if (recorded := _recorded_failure(exc, crossing, wait_retry_after=wait_retry_after)) is not None:
            return recorded
        if crossing is None:
            _carry_failed_unit_side_effects(exc, side_effects)
            raise
        # A model error the retry policy retries fails the activity with the error encoded in its message.
        raise crossing from exc
    try:
        value = _JSON.validate_python(operation.result_codec.dump(result))
    except (ValidationError, PydanticSerializationError, UnicodeDecodeError) as exc:
        return _failure(SerializationFailure(exc))
    return _RESULT.dump_python(_ActivityResult(format=_RESULT_FORMAT, value=value), mode='json')


def _recorded_failure(
    error: Exception, crossing: ModelErrorCrossing | None, *, wait_retry_after: bool
) -> object | None:
    """The result an activity records instead of failing with `error`, or `None` if it fails.

    That's a model error or another error a retry can't fix, or a model error's wait.
    """
    if crossing is not None and fails_every_attempt(error):
        return _RESULT.dump_python(_ActivityResult(format=_RESULT_FORMAT, model_error=crossing.record), mode='json')
    if is_non_retryable(error):
        return _RESULT.dump_python(
            _ActivityResult(format=_RESULT_FORMAT, non_retryable=failure_record(error)), mode='json'
        )
    return _retry_after_result(error, crossing or error) if wait_retry_after else None


_FAILED_UNIT_PROPERTY_LIMIT = 32 * 1024
"""The longest exception property that carries what a failed activity's body enqueued and emitted, in characters.

The property is stored in the orchestration history with the activity's failure details, so a larger one, like that of
a tool that enqueued a file, fails the activity without them, as a body whose side effects can't be dumped as JSON does.
"""

_DECIDED_BY_TYPE = (RetryModelRequest, ModelAPIError)
"""The errors an activity fails with without what their body enqueued and emitted.

The retry policy and the run decide on them by their class: a request for another model attempt and a model error. An
error a retry can't fix doesn't fail the activity at all, as `_recorded_failure` records it as the activity's result.
"""

_FAILED_UNIT_PROPERTY_ATTRIBUTE = '_pydantic_ai_harness_failed_unit_property'
"""The attribute of an activity's error with the exception property `_FailedUnitPropertiesProvider` records for it."""


def _carry_failed_unit_side_effects(error: Exception, side_effects: object | None) -> None:
    """Have the failure details of the activity that fails with `error` carry what its body enqueued and emitted.

    `_FailedUnitPropertiesProvider` records them as an exception property when the SDK builds the failure details, as
    one JSON string: the SDK stores a property's numbers as floats. An error decided on by its class
    (`_DECIDED_BY_TYPE`), or side effects whose encoding is over the limit, fail the activity without them.
    """
    error.__dict__.pop(_FAILED_UNIT_PROPERTY_ATTRIBUTE, None)
    if side_effects is None or isinstance(error, _DECIDED_BY_TYPE):
        return
    # `json.dumps` without an indent writes a single line.
    encoded = json.dumps(side_effects)
    if len(encoded) <= _FAILED_UNIT_PROPERTY_LIMIT:
        setattr(error, _FAILED_UNIT_PROPERTY_ATTRIBUTE, encoded)


def _take_failed_unit_side_effects(error: task.TaskFailedError) -> JsonValue | None:
    """What the body of the activity that failed with `error` enqueued and emitted, from its failure details.

    The property is taken out of the error's failure details at every depth, so it doesn't reach a parent orchestration
    through an orchestration that fails with the error: the SDK nests the error's failure details in the
    orchestration's own. The error keeps its type and everything else of its failure details. A property that's
    malformed or over the limit, which `_FailedUnitPropertiesProvider` never records, carries nothing.
    """
    # The SDK keeps the failure details it raised the error from, which are those of the history event, on the error.
    recorded: _pb.TaskFailureDetails = error._failure_details  # pyright: ignore[reportPrivateUsage]
    encoded: str | None = None
    # Looked up first, as indexing a protobuf map adds a missing key.
    if FAILED_UNIT_SIDE_EFFECTS_KEY in recorded.properties:
        value = recorded.properties[FAILED_UNIT_SIDE_EFFECTS_KEY]
        if value.WhichOneof('kind') == 'string_value':
            encoded = value.string_value
    stripped = _pb.TaskFailureDetails()
    stripped.CopyFrom(recorded)
    if not _strip_failed_unit_property(stripped):
        return None
    # A copy, so the history event the details came from is left as the SDK recorded it.
    error._failure_details = stripped  # pyright: ignore[reportPrivateUsage]
    error._details = _helpers.failure_details_from_protobuf(stripped)  # pyright: ignore[reportPrivateUsage]
    if encoded is None or len(encoded) > _FAILED_UNIT_PROPERTY_LIMIT:
        return None
    try:
        side_effects = _JSON.validate_json(encoded)
        load_failed_unit_side_effects(side_effects)
    except Exception:
        # Whatever loading them raises, the activity's error wins, without them.
        return None
    return side_effects


def _strip_failed_unit_property(details: _pb.TaskFailureDetails) -> bool:
    """Take the side effects property out of `details` and its inner failures, returning whether any of them had it."""
    found = FAILED_UNIT_SIDE_EFFECTS_KEY in details.properties
    if found:
        del details.properties[FAILED_UNIT_SIDE_EFFECTS_KEY]
    if details.HasField('innerFailure'):
        found = _strip_failed_unit_property(details.innerFailure) or found
    return found


class _FailedUnitPropertiesProvider:
    """The worker's `exception_properties_provider`, recording what a failed activity's body enqueued and emitted.

    It keeps the properties of the provider the worker was configured with, if any. The side effects property is set
    only on the error `_carry_failed_unit_side_effects` marked, and taken out of the configured provider's properties
    at every depth, so only this module puts it in failure details. It never raises: the SDK drops every property of an
    error whose provider raised. Under a worker's own data converter it records no side effects at all.
    """

    def __init__(self, wrapped: ExceptionPropertiesProvider | None, logger: logging.Logger, *, carries: bool) -> None:
        self.wrapped = wrapped
        self._logger = logger
        self.carries = carries
        """Whether it records the side effects property, which it doesn't under a worker's own data converter."""
        self.scopes = 1
        """The `worker_scope`s using this provider, which the last of them to exit uninstalls."""

    def get_exception_properties(self, exception: Exception) -> Mapping[str, Any] | None:
        properties = self._wrapped_properties(exception)
        encoded = exception.__dict__.get(_FAILED_UNIT_PROPERTY_ATTRIBUTE)
        if self.carries and isinstance(encoded, str):
            properties = {**(properties or {}), FAILED_UNIT_SIDE_EFFECTS_KEY: encoded}
        return properties

    def _wrapped_properties(self, exception: Exception) -> dict[str, Any] | None:
        if self.wrapped is None:
            return None
        try:
            provided: object = self.wrapped.get_exception_properties(exception)
            if provided is None:
                return None
            if not isinstance(provided, Mapping):
                raise TypeError('ExceptionPropertiesProvider.get_exception_properties() must return a mapping or None.')
            return _without_failed_unit_property(cast(Mapping[Any, Any], provided))
        except Exception:
            # As the SDK does for a provider that raises, but keeping the side effects property.
            self._logger.warning(
                'ExceptionPropertiesProvider failed while processing %s.',
                _helpers.get_qualified_name(type(exception)),
                exc_info=True,
            )
            return None


def _without_failed_unit_property(properties: Mapping[Any, Any]) -> dict[str, Any]:
    """`properties` without the side effects property, at every depth, like in an inner failure's properties."""
    return {
        str(key): _value_without_failed_unit_property(value)
        for key, value in properties.items()
        if str(key) != FAILED_UNIT_SIDE_EFFECTS_KEY
    }


def _value_without_failed_unit_property(value: Any) -> Any:
    if isinstance(value, Mapping):
        return _without_failed_unit_property(cast(Mapping[Any, Any], value))
    if isinstance(value, list | tuple):
        return [_value_without_failed_unit_property(item) for item in cast(Sequence[Any], value)]
    return value


@contextmanager
def _recording_failed_unit_properties(worker: TaskHubGrpcWorker) -> Generator[None]:
    """Install `_FailedUnitPropertiesProvider` as `worker`'s `exception_properties_provider` while it's registered.

    The SDK has no public setter for the provider after construction. The agents registered on one worker share one
    provider, which the last of them to exit replaces with the one the worker was configured with again.
    """
    current = worker._exception_properties_provider  # pyright: ignore[reportPrivateUsage]
    if isinstance(current, _FailedUnitPropertiesProvider):
        provider = current
        provider.scopes += 1
    else:
        # Exception properties don't go through the worker's data converter, so under one of its own, which may encrypt
        # what the history records, a failed activity carries nothing in the clear.
        carries = type(worker._data_converter) is JsonDataConverter  # pyright: ignore[reportPrivateUsage]
        provider = _FailedUnitPropertiesProvider(
            current,
            worker._logger,  # pyright: ignore[reportPrivateUsage]
            carries=carries,
        )
        worker._exception_properties_provider = provider  # pyright: ignore[reportPrivateUsage]
    try:
        yield
    finally:
        provider.scopes -= 1
        if provider.scopes == 0:
            worker._exception_properties_provider = provider.wrapped  # pyright: ignore[reportPrivateUsage]


class AzureDurableTaskOperationBackend(RegisteredOperationBackend[task.RetryPolicy | None]):
    """Register named Durable Task activities for the base durability declarations.

    Normally constructed by `AzureDurableTaskDurability`. Native retry policies apply to
    activities, not the agent's semantic `ModelRetry` control flow.
    """

    def __init__(
        self,
        *,
        agent_name: str,
        default_model_id: str | None = None,
        config: DurableOperationConfig[task.RetryPolicy | None],
        activity_scope: Callable[[JsonValue], AbstractAsyncContextManager[None]],
        parameter_transports: ParameterTransports | None = None,
    ) -> None:
        self._portal: BlockingPortal | None = None
        self._activity_scope = activity_scope
        self._activity_names: set[str] = set()

        super().__init__(
            namer=_AzureDurableTaskNamer(agent_name, default_model_id=default_model_id or 'default'),
            config=config,
            parameter_transports=parameter_transports,
        )

    def register(
        self,
        operation: DurableOperation[ParamsT, WireT, ResultT],
        *,
        name: str,
        config: task.RetryPolicy | None,
    ) -> tuple[BoundDurableOperation[ParamsT, WireT, ResultT], Sequence[Callable[..., object]]]:
        if name in self._activity_names:  # pragma: no cover - needs a SHA-256 prefix collision
            raise UserError(
                f'Azure Durable Task activity name {name!r} is not unique after escaping. '
                'Choose distinct agent, model and toolset identities.'
            )
        self._activity_names.add(name)
        transport = operation.parameter_transport
        if not isinstance(transport, JsonTransport):  # pragma: no cover - this capability installs every transport
            raise TypeError(f'{type(transport).__name__} does not accept the Durable Task JSON wire.')
        json_transport: JsonTransport[ParamsT] = transport
        # Bound model operations are always called with the policy they're registered with. Without one that allows
        # another attempt, a model activity fails natively, as it would without waiting `retry_after`.
        wait_retry_after = (
            isinstance(operation.operation_id, MODEL_OPERATION_IDS)
            and config is not None
            and config.max_number_of_attempts > 1
        )

        async def execute(payload: object) -> object:
            try:
                wire = INPUT.validate_python(payload)
            except ValidationError as exc:
                return _failure(SerializationFailure(exc))
            try:
                async with self._activity_scope(wire.deps_input):
                    with durable_unit_scope():
                        try:
                            params = json_transport.load(payload, runtime=self)
                        except ValidationError as exc:
                            return _failure(SerializationFailure(exc))
                        return await _run_operation(operation, params, wait_retry_after=wait_retry_after)
            except UserError as exc:
                # SDK RetryPolicy retries every activity exception. Raise recorded codec and
                # configuration failures in orchestration code instead, outside its retry boundary.
                return _failure(exc)

        def activity(context: task.ActivityContext, payload: object) -> object:
            if self._portal is None:
                raise UserError('Enter `AzureDurableTaskDurability.register(worker)` before starting the worker.')
            return self._portal.call(execute, payload)

        activity.__name__ = name
        return _BoundOperation(operation, name=name, options=config), [activity]

    @contextmanager
    def worker_scope(self, worker: TaskHubGrpcWorker) -> Generator[None]:
        """Own the activity event loop while its registered worker accepts and drains work.

        Enter before starting the worker and exit after stopping it. Dependency and
        toolset resources belong to activity attempts on this loop, not the orchestrator.
        """
        if self._portal is not None:
            raise UserError('These Azure Durable Task activities are already registered with an active worker.')
        # The SDK creates its channel lazily at start; in-memory workers may not configure a channel.
        if hasattr(worker, '_channel_options'):
            # The SDK has no public setter for channel options after construction.
            channel_options = worker._channel_options or GrpcChannelOptions()  # pyright: ignore[reportPrivateUsage]
            raw_options = list(channel_options.raw_options)
            for index, (key, value) in enumerate(raw_options):
                if key == 'grpc.primary_user_agent':
                    if 'pydantic-ai' not in value.split():
                        raw_options[index] = (key, f'{value} pydantic-ai'.strip())
                    break
            else:
                raw_options.append(('grpc.primary_user_agent', 'pydantic-ai'))
            worker._channel_options = replace(channel_options, raw_options=raw_options)  # pyright: ignore[reportPrivateUsage]
        with start_blocking_portal(name='pydantic-ai-durabletask') as portal, _recording_failed_unit_properties(worker):
            self._portal = portal
            try:
                for activity in self.registrations():
                    worker.add_activity(activity)
                yield
            finally:
                self._portal = None
