"""A model that is unavailable for its first requests, shared by the durable engine suites."""

from __future__ import annotations

from pydantic_ai.exceptions import ModelUnavailableError
from pydantic_ai.messages import ModelMessage, ModelResponse, TextPart
from pydantic_ai.models.function import AgentInfo, FunctionModel


def unavailable_model(calls: list[int], failures: int) -> FunctionModel:
    """Fails its first `failures` requests with a transient error, then answers with the request's number."""

    def fn(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        calls.append(len(calls) + 1)
        if len(calls) <= failures:
            raise ModelUnavailableError('fn', 'unavailable')
        return ModelResponse(parts=[TextPart(content=f'answer {len(calls)}')])

    return FunctionModel(fn, model_name='fn')


class AppUnavailableError(ModelUnavailableError):
    """An application's own model error, which can't be saved: only Pydantic AI's own classes are rebuilt."""
