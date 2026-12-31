"""A model whose token count fails, shared by the durable engine suites."""

from __future__ import annotations

from typing import Any

import pytest

from pydantic_ai.exceptions import ModelFeatureUnsupportedError, ModelHTTPError, ModelRequestRejectedError
from pydantic_ai.messages import ModelMessage, ModelResponse, TextPart
from pydantic_ai.models import ModelRequestParameters
from pydantic_ai.models.function import FunctionModel
from pydantic_ai.profiles import ModelProfile
from pydantic_ai.settings import ModelSettings
from pydantic_ai.usage import RequestUsage


class FailingCountModel(FunctionModel):
    """A model whose token count refuses the request, or fails with `error`, counting the counts it receives."""

    def __init__(self, error: ModelHTTPError | None) -> None:
        super().__init__(
            lambda messages, info: ModelResponse(parts=[TextPart('ok')]),
            model_name='primary',
            profile=ModelProfile(supports_tools=error is not None),
        )
        self.error = error
        self.counts = 0

    async def count_tokens(
        self,
        messages: list[ModelMessage],
        model_settings: ModelSettings | None,
        model_request_parameters: ModelRequestParameters,
    ) -> RequestUsage:
        self.counts += 1
        # A real model refuses what its profile can't serve here, before it sends anything.
        self.prepare_request(model_settings, model_request_parameters)
        assert self.error is not None
        raise self.error


def count_errors(*, server_error_attempts: int) -> list[Any]:
    """Cases of `(error, raised_as, attempts)` for a token count that fails.

    A refusal and a rejected request are sent once. A server error is sent `server_error_attempts` times.
    """
    rejected = ModelHTTPError.for_category(ModelRequestRejectedError, status_code=400, model_name='primary')
    return [
        pytest.param(None, ModelFeatureUnsupportedError, 1, id='refusal'),
        pytest.param(rejected, type(rejected), 1, id='400'),
        pytest.param(ModelHTTPError(500, 'primary'), ModelHTTPError, server_error_attempts, id='500'),
    ]
