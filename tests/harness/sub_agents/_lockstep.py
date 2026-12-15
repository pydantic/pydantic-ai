"""Two runs of one agent opened with `agent.iter()` in one task and advanced in turn, and what each run got."""

from __future__ import annotations

from collections.abc import AsyncIterator
from dataclasses import dataclass, field

from pydantic_ai import Agent, RunContext
from pydantic_ai.capabilities import AbstractCapability, on_event
from pydantic_ai.capabilities.abstract import NodeResult
from pydantic_ai.messages import (
    CapabilityEvent,
    ModelMessage,
    ModelResponse,
    TextPart,
    ToolCallPart,
    ToolReturnPart,
    UserPromptPart,
)
from pydantic_ai.models.function import AgentInfo, DeltaToolCall, DeltaToolCalls, FunctionModel
from pydantic_ai.run import AgentRunResult
from pydantic_graph import End


@dataclass
class TaskEvents(AbstractCapability[str]):
    """Records the `SubAgents` events each run's listeners get, by the run's deps."""

    seen: list[tuple[str, str]] = field(default_factory=list[tuple[str, str]])

    @on_event(CapabilityEvent)
    async def record(self, ctx: RunContext[str], event: CapabilityEvent) -> None:
        if event.kind.startswith('sub_agents.'):
            self.seen.append((ctx.deps, event.kind))


def _respond(messages: list[ModelMessage], *, background: bool) -> ModelResponse:
    """Run `prompt-a` delegates a task to `researcher`, then says whether it got the findings; `prompt-b` answers at once."""
    first = messages[0].parts[-1]
    assert isinstance(first, UserPromptPart)
    delegated = any(isinstance(part, ToolReturnPart) for message in messages for part in message.parts)
    if first.content == 'prompt-a' and not delegated:
        args = {'agent_name': 'researcher', 'task': 'research for a', 'background': background}
        return ModelResponse(parts=[ToolCallPart('delegate_task', args)])
    reported = 'findings for a' in str(messages[1:])
    return ModelResponse(parts=[TextPart(f'reported={reported}')])


def delegating_parent(*, background: bool) -> FunctionModel:
    """The parent model both runs use: see `_respond`."""

    def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        return _respond(messages, background=background)

    async def stream(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[str | DeltaToolCalls]:
        [part] = _respond(messages, background=background).parts
        if isinstance(part, TextPart):
            yield part.content
        else:
            assert isinstance(part, ToolCallPart)
            yield {0: DeltaToolCall(name=part.tool_name, json_args=part.args_as_json_str())}

    return FunctionModel(respond, stream_function=stream)


async def run_in_lockstep(agent: Agent[str, str]) -> tuple[AgentRunResult[str], AgentRunResult[str]]:
    """Run `prompt-a` (deps `A`) and `prompt-b` (deps `B`) from this task, one step of each in turn."""
    async with agent.iter('prompt-a', deps='A') as run_a, agent.iter('prompt-b', deps='B') as run_b:
        runs = [run_a, run_b]
        nodes: list[NodeResult[str]] = [run_a.next_node, run_b.next_node]
        while not all(isinstance(node, End) for node in nodes):
            for index, agent_run in enumerate(runs):
                if not isinstance(node := nodes[index], End):
                    nodes[index] = await agent_run.next(node)
    assert run_a.result is not None and run_b.result is not None
    return run_a.result, run_b.result
