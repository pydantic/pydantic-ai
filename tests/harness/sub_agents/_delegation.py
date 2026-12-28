"""A delegating model and a worker, for the `SubAgents` suites of the durable engines."""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator, Callable, Sequence

from pydantic_ai import Agent
from pydantic_ai.messages import ModelMessage, ModelResponse, TextPart, ToolCallPart, ToolReturnPart
from pydantic_ai.models.function import AgentInfo, DeltaToolCall, DeltaToolCalls, FunctionModel
from pydantic_ai.usage import UsageLimits
from pydantic_ai_harness.sub_agents import SubAgent, SubAgents, TaskControl
from tests._timeouts import READINESS_WAIT_TIMEOUT

from ._sent import sent_texts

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


def delegating_each(
    agent_names: Sequence[str], calls: list[str]
) -> Callable[[list[ModelMessage], AgentInfo], ModelResponse]:
    """The function behind `delegate_each`, for a test that wraps it."""

    def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        if sent_texts(messages[:1]) == [TASK]:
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


def delegate_in_parallel(agent_name: str, count: int) -> FunctionModel:
    """A model that delegates `TASK` to `agent_name` `count` times in one response, then answers with the results."""

    def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        returns = [part for message in messages for part in message.parts if isinstance(part, ToolReturnPart)]
        if returns:
            return ModelResponse(parts=[TextPart('\n'.join(part.model_response_str() for part in returns))])
        return ModelResponse(
            parts=[
                ToolCallPart('delegate_task', {'agent_name': agent_name, 'task': TASK}, tool_call_id=f'delegate_{i}')
                for i in range(count)
            ]
        )

    return FunctionModel(respond)


PARENT_LIMITS = UsageLimits(tool_calls_limit=10)
"""A parent `tool_calls_limit`, so the parent reserves its in-flight `delegate_task` calls against the shared usage."""


def budgeted_children(works: list[str], *, managed: bool = True) -> SubAgents[None]:
    """`SubAgents` whose `worker` makes one tool call on a budget of two, appending `'work'` to `works` per call.

    `managed` gives it a `TaskControl`, so each child shares the parent's usage instead of counting its own.

    Run under `PARENT_LIMITS`, two delegations in parallel each fit: their own call and their sibling's, but not also
    the two `delegate_task` calls in flight when they launched, which their budgets start after.
    """

    def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        if any(isinstance(part, ToolReturnPart) for message in messages for part in message.parts):
            return ModelResponse(parts=[TextPart('worked')])
        return ModelResponse(parts=[ToolCallPart('work', tool_call_id='work')])

    async def stream(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[str | DeltaToolCalls]:
        if any(isinstance(part, ToolReturnPart) for message in messages for part in message.parts):
            yield 'worked'
        else:
            yield {0: DeltaToolCall(name='work', json_args='{}', tool_call_id='work')}

    # Task runs stream their requests; a delegation that isn't a task makes them plainly.
    child = Agent(FunctionModel(respond, stream_function=stream), name='worker')

    @child.tool_plain
    def work() -> str:
        works.append('work')
        return 'done'

    return SubAgents[None](
        agents=[SubAgent(child, usage_limits=UsageLimits(tool_calls_limit=2))],
        task_control=TaskControl() if managed else None,
        agent_folders=None,
    )


def meeting_children(requests: list[None]) -> SubAgents[None]:
    """`SubAgents` whose two parallel `worker` delegations, each on its own budget, meet between their two requests.

    So each comes to its second request while the other is still running. `requests` gets an entry per request made.
    """
    arrived: list[None] = []
    both = asyncio.Event()

    def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        requests.append(None)
        # The parent's shared limits stop each child before its second response, unless each counts on its own.
        returned = any(isinstance(part, ToolReturnPart) for message in messages for part in message.parts)
        return ModelResponse(parts=[TextPart('worked') if returned else ToolCallPart('meet', tool_call_id='meet')])

    child = Agent(FunctionModel(respond), name='worker')

    @child.tool_plain
    async def meet() -> str:
        arrived.append(None)
        if len(arrived) == 2:
            both.set()
        await asyncio.wait_for(both.wait(), timeout=READINESS_WAIT_TIMEOUT)
        return 'met'

    return SubAgents[None](agents=[SubAgent(child, usage_limits=UsageLimits(request_limit=5))], agent_folders=None)
