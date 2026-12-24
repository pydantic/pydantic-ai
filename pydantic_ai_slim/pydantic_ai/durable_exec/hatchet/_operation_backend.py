"""Registered Pydantic AI operations backed by Hatchet tasks.

Each durable operation is a Hatchet task, registered when the agent is constructed so the worker can
serve it. Inside a durable task, an operation runs by spawning its task as a child run: the durable
task's event log records the spawn and its result, so a replayed durable task gets the result back
without running the operation again.
"""

from __future__ import annotations

import json
import re
from collections.abc import Callable, Coroutine, Generator, Mapping, Sequence
from contextlib import contextmanager
from datetime import UTC, datetime, timedelta
from typing import TYPE_CHECKING, Any, Generic, TypeVar, cast

from hatchet_sdk import (
    ConcurrencyStrategy,
    Context,
    DesiredWorkerLabel,
    Hatchet,
    NonRetryableError,
    RateLimit,
    RetryAfterError,
    Standalone,
    TaskRunError,
)
from hatchet_sdk.types.priority import Priority
from pydantic import BaseModel, JsonValue, TypeAdapter
from pydantic.errors import PydanticUserError
from typing_extensions import TypedDict

from pydantic_ai._model_request_attempts import AttemptTiming, attempt_timing, mark_attempt_timing
from pydantic_ai.durable_exec._model_error_codec import decode_model_error, encode_model_error
from pydantic_ai.durable_exec._operation import (
    CapabilityOperationId,
    DurableOperation,
    DurableOperationId,
    EventStreamHandlerId,
    ModelCancelSuspendedResponseId,
    ModelCompactMessagesId,
    ModelCountTokensId,
    ModelRequestId,
    ParameterTransports,
    ToolsetCallToolId,
    ToolsetGetInstructionsId,
    ToolsetGetToolsId,
    ToolsetValidateToolArgumentsId,
)
from pydantic_ai.durable_exec._operation_backend import (
    BoundDurableOperation,
    RegisteredOperationBackend,
    RoleBasedOperationConfig,
    durable_unit_scope,
)
from pydantic_ai.durable_exec._operation_names import (
    DurableInvocationName,
    DurableOperationNamer,
    JournalOperationNamer,
)
from pydantic_ai.durable_exec._retry_after import model_error_retry_after
from pydantic_ai.durable_exec._toolset import FAILED_UNIT_SIDE_EFFECTS_KEY, failed_unit_side_effects
from pydantic_ai.durable_exec._utils import (
    mark_resolved_output_mode,
    mark_streamed_before_failing,
    resolved_output_mode,
    streamed_before_failing,
)
from pydantic_ai.exceptions import (
    FallbackExceptionGroup,
    ModelAPIError,
    RetryModelRequest,
    UnexpectedModelBehavior,
    UsageLimitExceeded,
    UserError,
)
from pydantic_ai.messages import ModelResponse
from pydantic_ai.workspaces import (
    WorkspaceOutputLimitError,
    WorkspaceReadOnlyError,
    WorkspaceTimeoutError,
    WorkspaceUnavailableError,
)

from ._clock import advance_durable_clock
from ._transports import TaskInput

if TYPE_CHECKING:
    from ._durability import HatchetDurability

ParamsT = TypeVar('ParamsT')
WireT = TypeVar('WireT')
ResultT = TypeVar('ResultT')


class HatchetTaskConfig(TypedDict, total=False):
    """Options for the Hatchet tasks that run an agent's model requests, tool calls, and other operations.

    The registration options are fixed when the agent is constructed, as Hatchet registers each task
    once, so they can only vary per toolset (see `toolset_task_config`). The run options are applied
    each time a task is spawned, so a tool's `'hatchet'` metadata can also set them.
    """

    # Registration options, passed to `Hatchet.task()`.
    retries: int
    """How many times Hatchet retries a failed task. Defaults to `0`."""
    execution_timeout: timedelta
    """How long one attempt may run before Hatchet fails it. Defaults to 60 seconds."""
    schedule_timeout: timedelta
    """How long a task may wait for a worker before Hatchet fails it. Defaults to 5 minutes."""
    backoff_factor: float
    """The exponential backoff factor between retries."""
    backoff_max: timedelta
    """The maximum backoff between retries."""
    rate_limits: list[RateLimit]
    """Hatchet rate limits the task consumes, e.g. to cap the requests a model provider gets across workers."""
    concurrency: int | ConcurrencyStrategy | list[ConcurrencyStrategy]
    """Hatchet concurrency limits for the task."""
    default_priority: Priority
    """The priority the task's runs get unless `priority` is set."""

    # Run options, passed to `Standalone.aio_run()`.
    priority: Priority
    """The priority of each run of the task."""
    sticky: bool
    """Whether to run the task on the worker running the durable task, which keeps its local state warm."""
    desired_worker_labels: list[DesiredWorkerLabel]
    """Labels the worker running the task should have, e.g. to run a tool on a worker with a GPU."""
    additional_metadata: dict[str, str]
    """Extra metadata attached to each run, shown and filterable in the Hatchet dashboard."""


_REGISTRATION_KEYS = frozenset(
    {
        'retries',
        'execution_timeout',
        'schedule_timeout',
        'backoff_factor',
        'backoff_max',
        'rate_limits',
        'concurrency',
        'default_priority',
    }
)
_RUN_KEYS = frozenset({'priority', 'sticky', 'desired_worker_labels', 'additional_metadata'})

NON_RETRYABLE_ERRORS: tuple[type[Exception], ...] = (
    UserError,
    PydanticUserError,
    UnexpectedModelBehavior,
    FallbackExceptionGroup,
    # Every attempt of a task checks the limit against the usage it was started with.
    UsageLimitExceeded,
    # A retry cannot fix a workspace timeout, output flood, read-only refusal, or lost environment;
    # restarting a command could repeat its already-completed side effects.
    WorkspaceTimeoutError,
    WorkspaceOutputLimitError,
    WorkspaceReadOnlyError,
    WorkspaceUnavailableError,
)
"""Errors a retry can't fix, which fail a task without Hatchet retrying it, subclasses included."""

_RETRY_AFTER_MAXIMUM = 60.0
"""The longest `Retry-After` a model error can make Hatchet wait before retrying its task, in seconds."""

_ERROR_PREFIX = 'pydantic_ai_error:'
"""Marks a task failure message that holds an encoded error, which the durable task rebuilds."""

_FAILED_UNIT_MESSAGE_LIMIT = 32 * 1024
"""The longest failure message that carries what a failed unit's body enqueued and emitted, in characters.

Hatchet shows the message wherever the task's error shows, like its dashboard and the worker's logs, so a larger one,
like that of a tool that enqueued a file, crosses without them, as one that can't be dumped as JSON does.
"""

_response_adapter: TypeAdapter[ModelResponse] = TypeAdapter(ModelResponse)

_attempt_timing_adapter: TypeAdapter[AttemptTiming] = TypeAdapter(AttemptTiming)


class TaskOutput(BaseModel):
    """The JSON output of every Hatchet task that runs a durable operation."""

    payload: JsonValue
    completed_at: datetime
    """When the task finished, which the durable task's replay-safe clock advances to."""


def validate_task_config(config: Mapping[str, object], label: str) -> HatchetTaskConfig:
    """Reject a key `HatchetTaskConfig` doesn't have, which would otherwise only fail when the task runs."""
    unknown = set(config) - _REGISTRATION_KEYS - _RUN_KEYS
    if unknown:
        raise UserError(f'{label} has unknown Hatchet task config keys: {sorted(unknown)!r}.')
    return cast(HatchetTaskConfig, dict(config))


def _encoded_error_message(kind: str, payload: JsonValue, message: str) -> str:
    # `TaskRunError` keeps a single-line message intact, which `json.dumps` without an indent always is.
    return f'{_ERROR_PREFIX}{json.dumps({"kind": kind, "payload": payload, "message": message})}'


def _model_error_message(error: ModelAPIError) -> str:
    """The failure message for a model error, encoded so the durable task can rebuild it, if it can be encoded."""
    try:
        encoded = encode_model_error(error)
    except Exception:
        # A field that can't be encoded, like a response body that isn't UTF-8, leaves the error to cross as text.
        encoded = None
    if encoded is None or decode_model_error(encoded) is None:
        return str(error)
    # What the stream produced before failing, which tells the run its events already went out.
    streamed = streamed_before_failing(error)
    model_error: dict[str, JsonValue] = {
        'error': encoded,
        'streamed': _response_adapter.dump_python(streamed, mode='json') if streamed is not None else None,
    }
    if (output_mode := resolved_output_mode(error)) is not None:
        # The output mode the stream's answering model resolved `'auto'` to, absent from errors that don't carry one.
        model_error['output_mode'] = output_mode
    if (timing := attempt_timing(error)) is not None:
        # When the request started and how long it ran, which the run records on the failed attempt. Without it, a
        # replay would time the attempt again, and the next task's input would differ from the recorded one.
        model_error['attempt_timing'] = _attempt_timing_adapter.dump_python(timing, mode='json')
    return _encoded_error_message('model_error', model_error, str(error))


def _rebuild_model_error(model_error: dict[str, Any]) -> BaseException | None:
    """The model error `_model_error_message` encoded, with what it carries across the task boundary.

    That's what its stream produced, the output mode it resolved and the timing of the request it ended. An error a
    task encoded before the timing was carried rebuilds without it.
    """
    rebuilt = decode_model_error(model_error['error'])
    if rebuilt is not None and (streamed := model_error.get('streamed')) is not None:
        mark_streamed_before_failing(rebuilt, _response_adapter.validate_python(streamed))
    if rebuilt is not None and (output_mode := model_error.get('output_mode')) in ('tool', 'native', 'prompted'):
        mark_resolved_output_mode(rebuilt, output_mode)
    if rebuilt is not None and (timing := model_error.get('attempt_timing')) is not None:
        mark_attempt_timing(rebuilt, _attempt_timing_adapter.validate_python(timing))
    return rebuilt


def _rebuild_error(error: TaskRunError, *, failed_units: bool = True) -> BaseException | None:
    """The error a task encoded in its failure message, rebuilt with its original type, if it encoded one.

    Without `failed_units`, a unit's error that carries what it enqueued and emitted isn't rebuilt: a durable task
    recorded before they were delivered saw Hatchet's own error, and its replay must see it again.
    """
    message = error.exc
    if not message.startswith(_ERROR_PREFIX):
        return None
    try:
        encoded = json.loads(message[len(_ERROR_PREFIX) :])
    except json.JSONDecodeError:
        return None
    kind = encoded.get('kind')
    payload = encoded.get('payload')
    if kind == 'model_error' and isinstance(payload, dict):
        return _rebuild_model_error(cast(dict[str, Any], payload))
    if kind == 'retry_model_request':
        model = cast(dict[str, Any], payload).get('model') if isinstance(payload, dict) else None
        return RetryModelRequest(model if isinstance(model, str) else None)
    if kind == 'user_error':
        return UserError(str(encoded.get('message', '')))
    # Only a `_FailedUnitError` carries side effects: any other error's message, which can hold text from outside,
    # such as an upstream response's, isn't trusted to. Hatchet records the raised class by its name alone, so an
    # application class of that name would be trusted too.
    if (
        failed_units
        and kind == 'failed_unit'
        and error.exc_type == _FailedUnitError.__name__
        and isinstance(payload, dict)
    ):
        return _rebuild_failed_unit_error(error, str(encoded.get('message', '')), cast(dict[str, Any], payload))
    return None


def _rebuild_failed_unit_error(error: TaskRunError, message: str, failed_unit: dict[str, Any]) -> TaskRunError:
    """The task's failure as Hatchet reports it, with the original error's message and class name.

    It carries what the unit's body enqueued and emitted before it raised, as `carrying_unit_side_effects` put it on
    the original error, so the durable task delivers them (see `HatchetDurability._failed_unit_side_effects`).
    """
    rebuilt = TaskRunError(message, str(failed_unit.get('type', '')), error.trace, error.task_run_external_id)
    setattr(rebuilt, FAILED_UNIT_SIDE_EFFECTS_KEY, failed_unit.get('side_effects'))
    return rebuilt


async def run_operation_in_task(
    operation: DurableOperation[ParamsT, WireT, ResultT],
    input: TaskInput,
    *,
    runtime: object,
    non_retryable_model_errors: tuple[type[ModelAPIError], ...],
) -> TaskOutput:
    """Run an operation's handler as a task body, raising each failure as Hatchet should treat it."""
    try:
        # Loading can fail with a `UserError` too, e.g. for a tool removed during the run, the same way every attempt.
        params = operation.parameter_transport.load(cast(WireT, input), runtime=runtime)
        with durable_unit_scope(), _failed_unit_side_effects_in_message():
            value = await operation.handler(params)
    except RetryModelRequest as retry:
        if retry.model is not None and not isinstance(retry.model, str):
            raise NonRetryableError(
                _encoded_error_message(
                    'user_error',
                    None,
                    '`RetryModelRequest` raised from a capability hook that runs as a durable operation can only '
                    'name the model to attempt by its name: register a model instance with the durability '
                    "capability's `models` and pass its name.",
                )
            ) from retry
        # Asking for another attempt is the hook's answer, not a failure to retry.
        raise NonRetryableError(
            _encoded_error_message('retry_model_request', {'model': retry.model}, str(retry))
        ) from retry
    except ModelAPIError as error:
        message = _model_error_message(error)
        if isinstance(error, non_retryable_model_errors):
            raise NonRetryableError(message) from error
        if (retry_after := model_error_retry_after(error, maximum=_RETRY_AFTER_MAXIMUM)) is not None:
            # Hatchet waits the provider's `Retry-After` before the next attempt, instead of its own backoff.
            raise RetryAfterError(message, after=timedelta(seconds=retry_after)) from error
        raise _RetryableModelError(message) from error
    except NON_RETRYABLE_ERRORS as error:
        payload = _encoded_error_message('user_error', None, str(error)) if isinstance(error, UserError) else str(error)
        raise NonRetryableError(payload) from error
    try:
        return TaskOutput(payload=cast(JsonValue, operation.result_codec.dump(value)), completed_at=datetime.now(UTC))
    except UserError as error:
        # The result codec reports a result it can't encode as a `UserError`. It fails the same way on every
        # attempt, so it isn't retried.
        raise NonRetryableError(_encoded_error_message('user_error', None, str(error))) from error


class _RetryableModelError(Exception):
    """A retryable model error, raised from its task with the error encoded so the durable task can rebuild it."""


class _FailedUnitError(Exception):
    """A unit's error that carries what its body enqueued and emitted, raised from its task with both encoded."""


@contextmanager
def _failed_unit_side_effects_in_message() -> Generator[None]:
    """Raise a unit's error that carries what its body enqueued and emitted as a `_FailedUnitError` with both encoded.

    Hatchet keeps a failed task's message as its only record of the error, and retries the `_FailedUnitError` like the
    error itself. The errors `run_operation_in_task` encodes otherwise are left to it, and so are Hatchet's own
    `NonRetryableError` and `RetryAfterError`, which Hatchet decides on by their class: they drop what the unit
    carried, as before.
    """
    try:
        yield
    except (RetryModelRequest, ModelAPIError, NonRetryableError, RetryAfterError, *NON_RETRYABLE_ERRORS):
        raise
    except Exception as error:
        if (side_effects := failed_unit_side_effects(error)) is None:
            raise
        failed_unit: JsonValue = {'type': type(error).__name__, 'side_effects': side_effects}
        message = _encoded_error_message('failed_unit', failed_unit, str(error))
        if len(message) > _FAILED_UNIT_MESSAGE_LIMIT:
            # Taken off the error, so the first run drops them as a replay of the recorded failure does.
            raise
        raise _FailedUnitError(message) from error


_ESCAPED_NAME_CHARACTERS = re.compile(r'[^a-zA-Z0-9._]')


def hatchet_task_name(name: str) -> str:
    """Escape each character Hatchet doesn't allow in a task name, like the `<agent>` toolset ID's brackets.

    Hatchet names may only contain letters, digits, `.`, `-` and `_`. Each other character becomes `-<hex>-`, and
    `-` itself is escaped too, so two different names never escape to the same task name. The escape is
    deterministic, so a task keeps its name across deploys.
    """
    return _ESCAPED_NAME_CHARACTERS.sub(lambda match: f'-{ord(match.group()):x}-', name)


class HatchetOperationNamer(DurableOperationNamer):
    """The standard journal operation names, escaped into valid Hatchet task names."""

    def __init__(self, agent_name: str) -> None:
        self._journal = JournalOperationNamer(agent_name)

    def operation_name(self, operation_id: DurableOperationId) -> str:
        return hatchet_task_name(self._journal.operation_name(operation_id))

    def invocation_name(self, operation_id: DurableOperationId, *, label: str | None) -> DurableInvocationName:
        return DurableInvocationName(self.operation_name(operation_id))


def _summary_metadata(operation_id: DurableOperationId, params: object) -> dict[str, str]:
    """What a task run is doing, attached as metadata so the Hatchet dashboard can filter runs by it."""
    match operation_id:
        case ModelRequestId(model_name=model_name) | ModelCompactMessagesId(model_name=model_name):
            return {'pydantic_ai_model': cast(Any, params).model_id or model_name}
        case ModelCancelSuspendedResponseId(model_name=model_name) | ModelCountTokensId(model_name=model_name):
            return {'pydantic_ai_model': cast(Any, params).model_id or model_name}
        case ToolsetCallToolId(toolset_id=toolset_id) | ToolsetValidateToolArgumentsId(toolset_id=toolset_id):
            return {'pydantic_ai_toolset': toolset_id, 'pydantic_ai_tool': cast(Any, params).name}
        case ToolsetGetToolsId(toolset_id=toolset_id) | ToolsetGetInstructionsId(toolset_id=toolset_id):
            return {'pydantic_ai_toolset': toolset_id}
        case CapabilityOperationId(capability_id=capability_id, operation=operation):
            return {'pydantic_ai_capability': f'{capability_id}.{operation}'}
        case EventStreamHandlerId():
            return {'pydantic_ai_event': cast(Any, params).event.event_kind}
        case _:
            return {}


class HatchetBoundOperation(BoundDurableOperation[ParamsT, WireT, ResultT], Generic[ParamsT, WireT, ResultT]):
    """Run one operation by spawning its Hatchet task from the durable task."""

    def __init__(
        self,
        operation: DurableOperation[ParamsT, WireT, ResultT],
        *,
        task: Standalone[TaskInput, TaskOutput],
        name: str,
        config: HatchetTaskConfig,
        agent_name: str,
        delivers_failed_units: Callable[[], bool],
    ) -> None:
        self._operation = operation
        self.task = task
        self._name = name
        self._config = config
        self._agent_name = agent_name
        self._delivers_failed_units = delivers_failed_units

    @property
    def operation(self) -> DurableOperation[ParamsT, WireT, ResultT]:
        return self._operation

    async def __call__(self, params: ParamsT, *, config: object | None = None) -> ResultT:
        resolved = cast(HatchetTaskConfig, config) if config is not None else self._config
        changed = {key for key in _REGISTRATION_KEYS if resolved.get(key) != self._config.get(key)}
        if changed:
            raise UserError(
                f'Hatchet task options {sorted(changed)!r} are fixed when the agent is constructed, as Hatchet '
                f'registers the {self._name!r} task once, so a tool can only override its run options '
                f'({", ".join(sorted(_RUN_KEYS))}). Put tools needing different task options in a separate toolset '
                'and configure it with `toolset_task_config`.'
            )
        payload = cast(TaskInput, self._operation.parameter_transport.dump(params))
        metadata = _summary_metadata(self._operation.operation_id, params)
        try:
            output = await run_task(self.task, payload, resolved, agent_name=self._agent_name, metadata=metadata)
        except TaskRunError as error:
            rebuilt = _rebuild_error(error, failed_units=self._delivers_failed_units())
            if rebuilt is not None:
                raise rebuilt from error
            raise
        advance_durable_clock(output.completed_at)
        return self._operation.result_codec.load(_stored_key_order(output.payload))


def register_task(
    hatchet: Hatchet,
    name: str,
    fn: Callable[[TaskInput, Context], Coroutine[Any, Any, TaskOutput]],
    config: HatchetTaskConfig,
) -> Standalone[TaskInput, TaskOutput]:
    """Register `fn` as a Hatchet task with `config`'s registration options."""
    registration: dict[str, Any] = {key: config[key] for key in _REGISTRATION_KEYS if key in config}
    return hatchet.task(name=name, input_validator=TaskInput, **registration)(fn)


async def run_task(
    task: Standalone[TaskInput, TaskOutput],
    payload: TaskInput,
    config: HatchetTaskConfig,
    *,
    agent_name: str,
    metadata: Mapping[str, str] | None = None,
) -> TaskOutput:
    """Spawn `task` from the durable task with `config`'s run options."""
    return await task.aio_run(
        payload,
        additional_metadata={
            'pydantic_ai_agent': agent_name,
            **(metadata or {}),
            **config.get('additional_metadata', {}),
        },
        priority=config.get('priority'),
        sticky=config.get('sticky', False),
        desired_worker_labels=config.get('desired_worker_labels'),
    )


def _stored_key_order(value: JsonValue) -> JsonValue:
    """`value` with its objects' keys in the order Hatchet's `jsonb` storage keeps: shorter keys first, then by bytes.

    A replay reads a child task's result back from storage in that order, while a live run gets it as the task
    returned it. Anything built from the result, like a later task's input, has to come out the same on both.
    """
    if isinstance(value, dict):
        return {
            key: _stored_key_order(value[key])
            for key in sorted(value, key=lambda key: (len(key.encode()), key.encode()))
        }
    if isinstance(value, list):
        return [_stored_key_order(item) for item in value]
    return value


class HatchetOperationBackend(RegisteredOperationBackend[HatchetTaskConfig]):
    """Register each Pydantic AI operation as a Hatchet task."""

    def __init__(
        self,
        hatchet: Hatchet,
        *,
        runtime: HatchetDurability[Any],
        agent_name: str,
        config: RoleBasedOperationConfig[HatchetTaskConfig],
        parameter_transports: ParameterTransports,
        non_retryable_model_errors: tuple[type[ModelAPIError], ...],
    ) -> None:
        super().__init__(
            namer=HatchetOperationNamer(agent_name), config=config, parameter_transports=parameter_transports
        )
        self._hatchet = hatchet
        self._runtime = runtime
        self._agent_name = agent_name
        self._non_retryable_model_errors = non_retryable_model_errors

    def register(
        self,
        operation: DurableOperation[ParamsT, WireT, ResultT],
        *,
        name: str,
        config: HatchetTaskConfig,
    ) -> tuple[BoundDurableOperation[ParamsT, WireT, ResultT], Sequence[Callable[..., object]]]:
        runtime = self._runtime
        non_retryable_model_errors = self._non_retryable_model_errors

        async def operation_task(input: TaskInput, ctx: Context) -> TaskOutput:
            return await run_operation_in_task(
                operation, input, runtime=runtime, non_retryable_model_errors=non_retryable_model_errors
            )

        task = register_task(self._hatchet, name, operation_task, config)
        runtime._register_task(task)  # pyright: ignore[reportPrivateUsage]
        bound = HatchetBoundOperation(
            operation,
            task=task,
            name=name,
            config=config,
            agent_name=self._agent_name,
            delivers_failed_units=runtime._delivers_failed_units,  # pyright: ignore[reportPrivateUsage]
        )
        return bound, (cast(Callable[..., object], task),)
