"""Two sub-agents gathered by a script, where the one dispatched first finishes last."""

from __future__ import annotations

import asyncio
from collections.abc import Callable
from typing import Any

from pydantic_ai import Agent, Tool
from pydantic_ai.capabilities import AbstractCapability
from pydantic_ai.messages import ModelMessage, ModelResponse, TextPart, ToolCallPart, ToolReturnPart
from pydantic_ai.models.function import AgentInfo, FunctionModel
from pydantic_ai_harness.dynamic_workflow import DynamicWorkflow, WorkflowCall
from tests._timeouts import READINESS_WAIT_TIMEOUT
from tests.harness.sub_agents._sent import sent_texts

SCRIPT = "import asyncio\nawait asyncio.gather(summarize(task='alpha'), summarize(task='beta'))"
EXPECTED = "done: ['summary of alpha', 'summary of beta']"


class DeferredStarts:
    """A `WorkflowCallScheduler` that registers every call before the script's wait, then starts them together."""

    def __init__(self, events: list[str]) -> None:
        self.events = events
        self._gates: list[asyncio.Future[None]] = []

    async def run(self, call: WorkflowCall) -> object:
        gate = asyncio.get_running_loop().create_future()
        self._gates.append(gate)
        self.events.append(f'register {call.agent_name}')
        await gate
        self.events.append(f'start {call.agent_name}')
        return await call.start()

    async def flush(self) -> None:
        self.events.append('flush')
        for gate in self._gates:
            gate.set_result(None)
        self._gates.clear()


def summarize_model(
    calls: list[str], on_call: Callable[[str], None] | None = None, *, must_overlap: bool = True
) -> FunctionModel:
    """A sub-agent model that records its requests in `calls` as `'<task> <message count>'`, then calls `on_call`.

    With `must_overlap`, beta's first request waits until alpha has started, and alpha's until beta has
    finished, so the two must run concurrently, and alpha, dispatched first, finishes last. A dispatch that
    runs them one at a time, in either order, fails on the timeout rather than hanging.
    """
    alpha_started, beta_done = asyncio.Event(), asyncio.Event()

    async def summarize(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        (task,) = sent_texts(messages[:1])
        calls.append(f'{task} {len(messages)}')
        if on_call is not None:
            on_call(calls[-1])
        if len(messages) > 1:
            if task == 'beta':
                beta_done.set()
            return ModelResponse(parts=[TextPart(f'summary of {task}')])
        if task == 'alpha':
            alpha_started.set()
        if must_overlap:
            other = beta_done if task == 'alpha' else alpha_started
            await asyncio.wait_for(other.wait(), timeout=READINESS_WAIT_TIMEOUT)
        return ModelResponse(parts=[ToolCallPart('noop')])

    return FunctionModel(summarize)


def orchestrator_model(script: str) -> FunctionModel:
    def orchestrate(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        returns = [part for part in messages[-1].parts if isinstance(part, ToolReturnPart)]
        if not returns:
            return ModelResponse(parts=[ToolCallPart('run_workflow', {'code': script})])
        return ModelResponse(parts=[TextPart(f'done: {returns[0].content}')])

    return FunctionModel(orchestrate)


def noop() -> str:
    return 'ok'


def build_orchestrator(
    durability: Callable[[], AbstractCapability[Any]],
    summarize: FunctionModel,
    *,
    durable_orchestrator: bool = True,
    durable_sub_agents: bool = True,
    script: str = SCRIPT,
    tool: Callable[[], str] = noop,
) -> Agent[None, str]:
    """An orchestrator that runs `script`, by default gathering two `summarize` sub-agents, which carry `durability()`."""
    summarize_agent = Agent(
        summarize,
        name='summarize',
        description='Summarize a text.',
        tools=[Tool(tool, name='noop')],
        capabilities=[durability()] if durable_sub_agents else [],
    )
    return Agent(
        orchestrator_model(script),
        name='orchestrator',
        capabilities=[DynamicWorkflow(agents=[summarize_agent]), *([durability()] if durable_orchestrator else [])],
    )
