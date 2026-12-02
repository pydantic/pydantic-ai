from __future__ import annotations

from typing import Any

from pydantic_ai.exceptions import UserError
from pydantic_ai.messages import ModelResponse


class InvalidModelRequestErrorHookReturn(UserError):
    """Raised when an `on_model_request_error` hook returns a non-`ModelResponse` value."""


def validate_model_request_error_result(
    result: Any,
    *,
    hook_label: str,
    cause: Exception,
) -> ModelResponse:
    """Validate that `on_model_request_error` returned a `ModelResponse`."""
    if isinstance(result, ModelResponse):
        return result
    raise InvalidModelRequestErrorHookReturn(
        f'{hook_label} must raise an exception or return a `ModelResponse`, got {type(result).__name__}'
    ) from cause
