"""Deprecated write-back of messages appended to `request_context.messages` in `before_model_request`."""

from __future__ import annotations

import warnings
from collections.abc import Iterable
from typing import TYPE_CHECKING, Self

from ._warnings import PydanticAIDeprecationWarning
from .exceptions import UserError
from .messages import ModelMessage, ModelResponse

if TYPE_CHECKING:
    from ._appended_messages import AppendedMessages
    from ._state_parts import RequestState
    from .models import ModelRequestContext

_WARNING = (
    'Appending to `request_context.messages` in `before_model_request` to add messages to the history is deprecated. '
    'Use `ctx.enqueue(...)`, which adds it to this request and to the history, or '
    '`request_context.messages = [*request_context.messages, msg]` plus `ctx.messages.append(msg)` instead.'
)


class MirroredHistory:
    """The history that every mirroring list in one before-chain adds to, until the chain finishes."""

    def __init__(self, messages: list[ModelMessage], appended: AppendedMessages, state: RequestState):
        self.state = state
        self.messages: list[ModelMessage] | None = messages
        self.appended = appended
        """The run's record of the messages it appends, which messages added to history here join."""


class HistoryMirroringMessages(list[ModelMessage]):
    """The `ModelRequestContext.messages` list that `before_model_request` hooks receive.

    Before hooks used to have their final request list written back to the message history, so code
    that appended to `request_context.messages` also changed history. Messages appended here with
    `append`, `extend` or `+=` are still added to the end of history, with a deprecation warning, until
    the before-chain finishes and `detach()` turns every list of the chain into a plain request-only list.
    """

    def __init__(self, messages: Iterable[ModelMessage], history: MirroredHistory):
        super().__init__(messages)
        self._history = history

    @property
    def mirrored(self) -> list[ModelMessage] | None:
        """The history this list's appends are written to, or `None` once the chain has finished."""
        return self._history.messages

    def detach(self) -> None:
        self._history.messages = None

    def _add_to_history(self, messages: list[ModelMessage]) -> None:
        if self._history.messages is not None and messages:
            # stacklevel points at the hook's `append`/`extend`/`+=` call.
            warnings.warn(_WARNING, PydanticAIDeprecationWarning, stacklevel=3)
            self._history.appended.append(self._history.messages, *messages)

    def append(self, message: ModelMessage) -> None:
        super().append(message)
        self._add_to_history([message])

    def extend(self, messages: Iterable[ModelMessage]) -> None:
        messages = list(messages)
        super().extend(messages)
        self._add_to_history(messages)

    def __iadd__(self, messages: Iterable[ModelMessage]) -> Self:
        messages = list(messages)
        super().extend(messages)
        self._add_to_history(messages)
        return self


def validate_model_response(response: ModelResponse | None) -> ModelResponse:
    """Return `response`, raising `UserError` when a model-request hook returned `None` instead of one."""
    if response is None:
        raise UserError(
            'A `wrap_model_request` or `after_model_request` hook returned None instead of a `ModelResponse`. '
            'Return a `ModelResponse`.'
        )
    return response


def validate_before_model_request_context(request_context: ModelRequestContext | None) -> ModelRequestContext:
    """Return `request_context`, raising `UserError` when a `before_model_request` hook returned `None`."""
    if request_context is None:
        raise UserError(
            'A `before_model_request` hook returned None instead of a `ModelRequestContext`. '
            'Return a `ModelRequestContext`.'
        )
    return request_context


def keep_mirroring(previous: list[ModelMessage], request_context: ModelRequestContext) -> None:
    """After a hook replaces the mirroring list, wrap the new one so later hooks' appends still reach history."""
    if isinstance(previous, HistoryMirroringMessages):
        history = previous._history  # pyright: ignore[reportPrivateUsage]
        history.state.observe(request_context.messages)
        if not isinstance(request_context.messages, HistoryMirroringMessages):
            request_context.messages = HistoryMirroringMessages(request_context.messages, history)
