"""Carry a model error across a durable unit boundary with its original type, as Temporal's `_model_errors` does.

Workflow code decides what to do about a failed model request from the error's type: `ModelFallback` moves on, the
Tool Output fallback switches output mode, an `on_model_request_error` hook checks it. An engine that runs the
request in a step, activity or child task reports the failure to the caller as its own error, which keeps at most
the message. So the unit encodes the model error, as JSON, where the engine carries it, and the caller rebuilds it:

- AWS Lambda checkpoints a failed step's message, and Azure Durable Task and Render Workflows report a failed
  activity's or child task's message, so a model error the engine should retry is raised as a `ModelErrorCrossing`,
  whose message is the encoded error. The caller finds it in the engine's error with `model_error_in`.
- Azure Durable Task and Render Workflows retry every failure, so a model error a retry can't fix
  (`fails_every_attempt`) is returned as the unit's result instead, with `model_error_record`, and the caller raises
  it from the record with `rebuild_model_error`.

Only Pydantic AI's own error classes are rebuilt (see `pydantic_ai.durable_exec._model_error_codec`); any other
error, or one whose fields can't be encoded, fails as the engine's own error as before.
"""

from __future__ import annotations

import json

from pydantic import JsonValue, TypeAdapter

from pydantic_ai._model_request_attempts import AttemptTiming, attempt_timing, mark_attempt_timing
from pydantic_ai._utils import is_str_dict
from pydantic_ai.durable_exec import is_non_retryable
from pydantic_ai.durable_exec._model_error_codec import decode_model_error, encode_model_error
from pydantic_ai.durable_exec._utils import (
    mark_resolved_output_mode,
    mark_streamed_before_failing,
    resolved_output_mode,
    streamed_before_failing,
)
from pydantic_ai.exceptions import (
    ModelAPIError,
    ModelEmptyResponseError,
    ModelInvalidResponseError,
    ModelRequestRejectedError,
)
from pydantic_ai.messages import ModelResponse

from pydantic_ai.durable_exec import ModelCountTokensId

from ._retry_after import MODEL_OPERATION_IDS

ERROR_CARRYING_MODEL_OPERATION_IDS = (*MODEL_OPERATION_IDS, ModelCountTokensId)
"""Model operations whose `ModelAPIError` subclass is carried across durable step boundaries.

Includes `ModelCountTokensId` so token-count errors keep their class on AWS Lambda, Render, and
Azure Durable Task without adding `retry_after` waits to Absurd or pgtask journals.
"""

__all__ = (
    'ERROR_CARRYING_MODEL_OPERATION_IDS',
    'ModelErrorCrossing',
    'fails_every_attempt',
    'model_error_in',
    'model_error_record',
    'rebuild_model_error',
)

_PREFIX = 'pydantic_ai_model_error:'
"""Marks the encoded model error in an engine's error message."""

_response_adapter: TypeAdapter[ModelResponse] = TypeAdapter(ModelResponse)
_timing_adapter: TypeAdapter[AttemptTiming] = TypeAdapter(AttemptTiming)
_decoder = json.JSONDecoder()

_RESPONSE_ERRORS = (ModelEmptyResponseError, ModelInvalidResponseError)
"""The model errors whose message leaves out their `body`, a response that can hold the whole completion."""


def fails_every_attempt(error: BaseException) -> bool:
    """Whether another attempt of the unit that failed with `error` would fail the same way.

    That's an error [`is_non_retryable`][pydantic_ai.durable_exec.is_non_retryable] counts, or a rejected request,
    which Temporal and Hatchet don't retry by default either: a request the provider rejected, like a 400, is
    rejected again.
    """
    return is_non_retryable(error) or isinstance(error, ModelRequestRejectedError)


def model_error_record(error: ModelAPIError, *, body: bool = True) -> dict[str, JsonValue] | None:
    """The JSON record `rebuild_model_error` rebuilds `error` from, or `None` if it can't be rebuilt.

    Besides the error, it holds what a stream produced before the error ended it, the output mode the stream
    resolved `'auto'` to, and the attempt's timing, which the caller's run reads from the error. Without `body`, it
    leaves out the body of a response the model layer couldn't use, which the error's own message leaves out too.
    """
    try:
        encoded = encode_model_error(error)
    except Exception:
        # A field that can't be encoded, like a response body that isn't UTF-8, leaves the error as it was.
        return None
    if encoded is None or decode_model_error(encoded) is None:
        return None
    if not body and isinstance(error, _RESPONSE_ERRORS):
        encoded = {**encoded, 'state': {**encoded['state'], 'body': None}}
    record: dict[str, JsonValue] = {'error': encoded}
    if (streamed := streamed_before_failing(error)) is not None:
        record['streamed'] = _response_adapter.dump_python(streamed, mode='json')
    if (output_mode := resolved_output_mode(error)) is not None:
        record['output_mode'] = output_mode
    if (timing := attempt_timing(error)) is not None:
        record['timing'] = _timing_adapter.dump_python(timing, mode='json')
    return record


def rebuild_model_error(record: object) -> ModelAPIError | None:
    """The model error `model_error_record` recorded, or `None` if `record` isn't one."""
    if not is_str_dict(record) or not is_str_dict(encoded := record.get('error')):
        return None
    error = decode_model_error(encoded)
    if error is None:
        return None
    if (streamed := record.get('streamed')) is not None:
        mark_streamed_before_failing(error, _response_adapter.validate_python(streamed))
    if (output_mode := record.get('output_mode')) in ('tool', 'native', 'prompted'):
        mark_resolved_output_mode(error, output_mode)
    if (timing := record.get('timing')) is not None:
        mark_attempt_timing(error, _timing_adapter.validate_python(timing))
    return error


class ModelErrorCrossing(Exception):
    """A model error raised from a durable unit with the error encoded in its message, for the engine to retry.

    The engine's retry decision is made on `error`, the original, where the engine lets it be made in code. An engine
    logs and shows the message, so it leaves out the body of a response the model layer couldn't use (see
    `model_error_record`); `record` keeps it, for an engine that carries the error as data, like a unit's result. What
    a stream produced before the error does cross in the message, as Hatchet's does: without it, the caller would fall
    back from a stream whose output already went out.
    """

    def __init__(self, error: ModelAPIError, record: dict[str, JsonValue], message: dict[str, JsonValue]) -> None:
        # `json.dumps` without an indent writes a single line, which an engine's error message keeps intact.
        super().__init__(f'{_PREFIX}{json.dumps(message)}')
        self.error = error
        self.record = record

    @classmethod
    def of(cls, error: ModelAPIError) -> ModelErrorCrossing | None:
        """The crossing for `error`, or `None` if it can't be rebuilt on the other side."""
        record = model_error_record(error)
        message = model_error_record(error, body=False)
        return None if record is None or message is None else cls(error, record, message)

    @classmethod
    def from_unit(cls, operation_id: object, error: Exception) -> ModelErrorCrossing | None:
        """The crossing for the model error a model unit failed with, or `None` for any other unit or error."""
        if not isinstance(error, ModelAPIError) or not isinstance(operation_id, ERROR_CARRYING_MODEL_OPERATION_IDS):
            return None
        return cls.of(error)


def model_error_in(error: BaseException) -> ModelAPIError | None:
    """The model error a `ModelErrorCrossing` encoded in the message of the engine's `error`, if it has one.

    An engine reports the unit's failure as its own error, whose message holds the crossing's, possibly after a
    prefix of its own, like Render's `Subtask failed: `.
    """
    message = str(error)
    start = message.find(_PREFIX)
    if start < 0:
        return None
    try:
        record, _ = _decoder.raw_decode(message, start + len(_PREFIX))
    except ValueError:
        return None
    return rebuild_model_error(record)
