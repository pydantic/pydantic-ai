"""An agent with a deferred tool call handler whose model streams a call to a tool that requires approval.

`tests/test_streaming.py` builds its `run_stream()` agents from the same stream function and handler, and the engine
suites use the agent to pin that `run_stream()` gives the call to the handler only in a durable run recorded with
the `pydantic_ai:run_stream_deferred_handlers` patch, so a run recorded while it ended on the call replays as recorded.
"""

from __future__ import annotations

from collections.abc import AsyncIterator

from pydantic_ai import Agent, DeferredToolRequests, DeferredToolResults, ModelMessage, RunContext, ToolReturnPart
from pydantic_ai.capabilities import AbstractCapability, HandleDeferredToolCalls
from pydantic_ai.models.function import AgentInfo, DeltaToolCall, DeltaToolCalls, FunctionModel


async def deferred_call_then_text(
    messages: list[ModelMessage], _info: AgentInfo
) -> AsyncIterator[str | DeltaToolCalls]:
    if any(isinstance(part, ToolReturnPart) for message in messages for part in message.parts):
        yield 'done'
    else:
        yield {0: DeltaToolCall(name='delete_file', json_args='{"path": "a.txt"}', tool_call_id='c1')}


def approve_all(ctx: RunContext[None], requests: DeferredToolRequests) -> DeferredToolResults:
    return requests.build_results(approve_all=True)


def delete_file(path: str) -> str:
    return f'deleted {path}'


def streamed_deferred_call_agent(
    name: str, durability: AbstractCapability[None]
) -> Agent[None, str | DeferredToolRequests]:
    agent = Agent(
        FunctionModel(stream_function=deferred_call_then_text),
        name=name,
        deps_type=type(None),
        output_type=[str, DeferredToolRequests],
        capabilities=[durability, HandleDeferredToolCalls(handler=approve_all)],
    )
    agent.tool_plain(requires_approval=True)(delete_file)
    return agent


async def run_stream_output(agent: Agent[None, str | DeferredToolRequests]) -> str:
    """What `run_stream()` ends on: the text after the handler approved the call, or `'deferred'` for the call itself."""
    async with agent.run_stream('rm a.txt') as result:
        output = await result.get_output()
    return output if isinstance(output, str) else 'deferred'
