"""A delegating model and a worker, for the `SubAgents` suites of the durable engines."""

from __future__ import annotations

from collections.abc import Callable, Sequence

from pydantic_ai import Agent
from pydantic_ai.messages import ModelMessage, ModelResponse, TextPart, ToolCallPart, ToolReturnPart, UserPromptPart
from pydantic_ai.models.function import AgentInfo, FunctionModel

TASK = 'Work on it'
"""The task the model delegates, which tells a nested run of the same agent apart from the delegating one."""


def delegate_once(agent_name: str, calls: list[str]) -> FunctionModel:
    """A model that delegates `TASK` to `agent_name` once, then answers with what the delegation returned.

    A run started with `TASK`, such as the nested run a delegation to `self` starts, answers `'from the child'`.
    Each request appends `'lead'` or `'child'` to `calls`, so a test can tell which requests a replay made again.
    """
    return delegate_each((agent_name,), calls)


def delegate_each(agent_names: Sequence[str], calls: list[str]) -> FunctionModel:
    """A model that delegates `TASK` to each name in `agent_names` in turn, then answers with all results."""
    return FunctionModel(delegating_each(agent_names, calls))


def delegating(agent_name: str, calls: list[str]) -> Callable[[list[ModelMessage], AgentInfo], ModelResponse]:
    """The function behind `delegate_once`, for a test that wraps it."""
    return delegating_each((agent_name,), calls)


def delegating_each(
    agent_names: Sequence[str], calls: list[str]
) -> Callable[[list[ModelMessage], AgentInfo], ModelResponse]:
    """The function behind `delegate_each`, for a test that wraps it."""

    def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        prompts = [part.content for part in messages[0].parts if isinstance(part, UserPromptPart)]
        if prompts == [TASK]:
            calls.append('child')
            return ModelResponse(parts=[TextPart('from the child')])
        calls.append('lead')
        returns = [part for message in messages for part in message.parts if isinstance(part, ToolReturnPart)]
        if len(returns) < len(agent_names):
            return ModelResponse(
                parts=[ToolCallPart('delegate_task', {'agent_name': agent_names[len(returns)], 'task': TASK})]
            )
        joined = ', '.join(part.model_response_str() for part in returns)
        return ModelResponse(parts=[TextPart(f'lead got: {joined}')])

    return respond


def worker(calls: list[str]) -> Agent[None, str]:
    """A plain agent named `worker` that answers `'from the worker'`, appending `'worker'` to `calls`."""

    def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        calls.append('worker')
        return ModelResponse(parts=[TextPart('from the worker')])

    return Agent(FunctionModel(respond), name='worker')
