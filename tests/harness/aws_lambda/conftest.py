"""A recording stand-in for `DurableContext`.

The real `DurableContext` talks to the durable-execution service, so tests drive a fake that
reproduces the behaviours this capability depends on:

- a step result is checkpointed through the SDK's serializer, so a value that cannot be
  serialized fails here exactly as it would in production;
- a resumed execution serves a completed step from its checkpoint without running the body
  again, and a step whose body raised is recorded as failed;
- a callback's result suspends the execution until a test resolves the callback, and a resumed
  execution reads the resolution from the journal;
- a wait suspends the execution until a test elapses it, and a resumed execution then passes it
  straight away;
- the checkpoint at the next position can be looked up without consuming it, as `_peek_next_checkpoint`
  does on the real one;
- with `sdk_failures=True`, a failed step body is retried as the step's retry strategy decides, and the step
  then fails with the error the SDK raises, rebuilt from the `ErrorObject` it checkpoints for the original error
  (its message and type name, and its `data` for a `DurableOperationError` on SDK 2.0 and later). A resumed
  execution raises a new error rebuilt from that checkpoint, as the SDK does, never the one the first run raised.
"""

from __future__ import annotations

import threading
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import pytest

pytest.importorskip('aws_durable_execution_sdk_python')

from aws_durable_execution_sdk_python.config import CallbackConfig, Duration, StepConfig
from aws_durable_execution_sdk_python.exceptions import CallbackError, NonDeterministicExecutionError, SuspendExecution
from aws_durable_execution_sdk_python.lambda_service import ErrorObject
from aws_durable_execution_sdk_python.retries import RetryPresets
from aws_durable_execution_sdk_python.serdes import deserialize as _deserialize, serialize as _serialize

# The SDK's helpers are generic over an unbound TypeVar when no SerDes is supplied.
deserialize: Callable[..., Any] = _deserialize
serialize: Callable[..., str] = _serialize

_ARN = 'arn:aws:lambda:us-east-1:000000000000:function:test'


@dataclass
class Operation:
    """One recorded durable operation."""

    name: str | None
    status: str
    payload: str | None = None
    error: BaseException | None = None
    error_object: ErrorObject | None = None
    """What the SDK checkpointed for a step that failed with `sdk_failures`, which a replay raises its error from."""
    config: StepConfig | None = None
    thread_id: int = 0
    callback_id: str | None = None
    callback_config: CallbackConfig | None = None
    wait_seconds: int | None = None


@dataclass
class Checkpoint:
    """Stand-in for the SDK's `CheckpointedResult`: the operation recorded at a position, if any."""

    operation: Operation | None


@dataclass
class ExecutionState:
    """Stand-in for the SDK's `ExecutionState`, which names the execution."""

    durable_execution_arn: str = _ARN


@dataclass
class StepContext:
    """Stand-in for the `StepContext` the SDK passes to a step body."""

    attempt: int = 1


class FakeCallback:
    """Stand-in for the SDK's `Callback`, reading its outcome from the recorded operation."""

    def __init__(self, operation: Operation) -> None:
        assert operation.callback_id is not None
        self.callback_id = operation.callback_id
        self._operation = operation

    def result(self) -> str | None:
        if self._operation.status == 'succeeded':
            return self._operation.payload
        if self._operation.error is not None:
            raise self._operation.error
        raise SuspendExecution('Callback result not received yet. Suspending execution while waiting for result.')


def _sdk_step_error(error_object: ErrorObject) -> Exception:
    """The error the SDK raises for a step whose failure it checkpointed as `error_object`, on the first run and on a
    replay alike (`operation/step.py`'s `retry_handler` and `check_result_status` on SDK 3.x)."""
    try:
        if hasattr(error_object, 'raise_as_operation_error'):
            from aws_durable_execution_sdk_python.exceptions import StepError

            error_object.raise_as_operation_error(StepError)
        # SDK versions before 2.0 raise a `CallableRuntimeError` instead of a `StepError`.
        to_callable_runtime_error: Callable[[], Exception] = getattr(error_object, 'to_callable_runtime_error')
        raise to_callable_runtime_error()
    except Exception as sdk_error:
        return sdk_error


class FakeDurableContext:
    """Records the durable steps run against it.

    Pass `journal` (the `operations` of an earlier context) to replay: completed steps are
    served from their checkpoints and their bodies are not run.
    """

    def __init__(self, journal: list[Operation] | None = None, *, sdk_failures: bool = False) -> None:
        self.state = ExecutionState()
        self.sdk_failures = sdk_failures
        self.retry_decisions: list[tuple[str | None, int, bool]] = []
        """Each retry decision made with `sdk_failures`: the step, the attempt that failed, and whether it's retried."""
        self.journal: list[Operation] = journal or []
        self.operations: list[Operation] = []
        self.invoked: list[str | None] = []
        self.step_attempt: int | None = 1
        """The attempt the next step body is told it's on, or `None` for an SDK whose step context has no attempt."""
        self._cursor = 0

    def step(
        self,
        func: Callable[[Any], Any],
        name: str | None = None,
        config: StepConfig | None = None,
    ) -> Any:
        recorded = self._replay(name)
        if recorded is not None:
            if recorded.error_object is not None:
                raise _sdk_step_error(recorded.error_object)
            if recorded.error is not None:
                raise recorded.error
            return self._load(recorded.payload)

        self.invoked.append(name)
        attempt = self.step_attempt or 1
        while True:
            try:
                value = func(StepContext(attempt) if self.step_attempt is not None else object())
                payload = self._dump(value)
            except Exception as exc:
                if not self.sdk_failures:
                    self.operations.append(Operation(name=name, status='failed', error=exc, config=config))
                    raise
                strategy = (config.retry_strategy if config is not None else None) or RetryPresets.default()
                retry = strategy(exc, attempt).should_retry
                self.retry_decisions.append((name, attempt, retry))
                if retry:
                    # Lambda would suspend the execution and run the step again in a later invocation.
                    attempt += 1
                    continue
                error_object = ErrorObject.from_exception(exc)
                error = _sdk_step_error(error_object)
                self.operations.append(
                    Operation(name=name, status='failed', error=error, error_object=error_object, config=config)
                )
                # Raised in this `except` block, like the SDK's, so the error keeps the cause the SDK chains to it.
                raise error
            except BaseException as exc:
                self.operations.append(Operation(name=name, status='failed', error=exc, config=config))
                raise
            break
        self.operations.append(
            Operation(
                name=name,
                status='succeeded',
                payload=payload,
                config=config,
                thread_id=threading.get_ident(),
            )
        )
        return self._load(payload)

    def create_callback(self, name: str | None = None, config: CallbackConfig | None = None) -> FakeCallback:
        recorded = self._replay(name)
        if recorded is not None:
            return FakeCallback(recorded)

        operation = Operation(
            name=name, status='started', callback_id=f'callback-{len(self.operations)}', callback_config=config
        )
        self.operations.append(operation)
        return FakeCallback(operation)

    def wait(self, duration: Duration, name: str | None = None) -> None:
        recorded = self._replay(name)
        if recorded is None:
            self.operations.append(Operation(name=name, status='started', wait_seconds=duration.seconds))
            raise SuspendExecution(f'Wait for {duration.seconds} seconds')
        # Lambda only invokes the function again once the wait is over.
        assert recorded.status == 'succeeded', f'wait {name!r} replayed before it elapsed'

    def elapse_waits(self) -> None:
        """End every started wait, as Lambda does once its time has passed."""
        for operation in self.operations:
            if operation.wait_seconds is not None:
                operation.status = 'succeeded'

    def _peek_next_checkpoint(self) -> Checkpoint:
        """The operation journaled at the cursor, without consuming it."""
        return Checkpoint(self.journal[self._cursor] if self._cursor < len(self.journal) else None)

    def _replay(self, name: str | None) -> Operation | None:
        """The journaled operation at the cursor, if this context is replaying one, after checking it is the same operation."""
        index = self._cursor
        self._cursor += 1
        if index >= len(self.journal):
            return None
        recorded = self.journal[index]
        if recorded.name != name:
            # SDK 2.0 and later check each replayed operation's name the same way.
            raise NonDeterministicExecutionError(
                f'replay divergence at operation {index}: recorded {recorded.name!r}, got {name!r}', step_id=str(index)
            )
        self.operations.append(recorded)
        return recorded

    def complete_callback(self, callback_id: str, result: str | None) -> None:
        """Resolve a callback the way `SendDurableExecutionCallbackSuccess` does."""
        operation = self._callback(callback_id)
        operation.status = 'succeeded'
        operation.payload = result

    def fail_callback(self, callback_id: str, message: str) -> None:
        """End a callback the way a timeout or `SendDurableExecutionCallbackFailure` does."""
        operation = self._callback(callback_id)
        operation.status = 'failed'
        operation.error = CallbackError(message)

    def _callback(self, callback_id: str) -> Operation:
        return next(operation for operation in self.operations if operation.callback_id == callback_id)

    @staticmethod
    def _dump(value: Any) -> str:
        return serialize(None, value, 'operation', _ARN)

    @staticmethod
    def _load(payload: str | None) -> Any:
        assert payload is not None
        return deserialize(None, payload, 'operation', _ARN)

    @property
    def step_names(self) -> list[str | None]:
        return [operation.name for operation in self.operations]

    @property
    def failed(self) -> list[Operation]:
        return [operation for operation in self.operations if operation.status == 'failed']
