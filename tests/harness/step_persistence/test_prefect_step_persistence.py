"""`StepPersistence` under Prefect, which keys each recorded task on its inputs."""

from __future__ import annotations

import asyncio
from collections import Counter

import pytest

pytest.importorskip('prefect')

from prefect import flow

from pydantic_ai import Agent
from pydantic_ai.durable_exec.prefect import PrefectDurability
from pydantic_ai.messages import ModelMessage, ModelResponse, TextPart, ToolCallPart
from pydantic_ai.models.function import AgentInfo, FunctionModel
from pydantic_ai_harness.step_persistence import InMemoryStepStore, StepPersistence

pytestmark = [pytest.mark.xdist_group(name='prefect'), pytest.mark.usefixtures('prefect_test_server')]


async def test_a_retried_flow_records_each_parallel_tool_event_once() -> None:
    """A retried flow whose parallel tool calls finish in another order records each tool event once.

    On the first attempt `fast` finishes before `slow`; on the retry both replay from Prefect's cache in the order they
    were called. A tool event's key doesn't depend on that order, so the retry's events match the first attempt's.

    Not a VCR test: what's pinned is the store's events across a Prefect flow retry; the model is a `FunctionModel`.
    """
    store = InMemoryStepStore()
    attempts = 0
    fast_done = asyncio.Event()

    def model(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        if len(messages) == 1:
            return ModelResponse(
                parts=[ToolCallPart('slow', {}, tool_call_id='s'), ToolCallPart('fast', {}, tool_call_id='f')]
            )
        return ModelResponse(parts=[TextPart('done')])

    agent = Agent(
        FunctionModel(model),
        name='step_persistence_parallel_retry',
        capabilities=[PrefectDurability(), StepPersistence(store)],
    )

    @agent.tool_plain
    async def slow() -> str:
        await fast_done.wait()
        return 'slow'

    @agent.tool_plain
    async def fast() -> str:
        fast_done.set()
        return 'fast'

    @flow(retries=1, name='test_step_persistence_parallel_retry')
    async def run_flow() -> str:
        nonlocal attempts
        attempts += 1
        output = (await agent.run('go')).output
        if attempts == 1:
            raise RuntimeError('retry the flow')
        return output

    assert await run_flow() == 'done'
    assert attempts == 2
    [run] = await store.list_runs()
    events = [event for event in await store.list_events(run_id=run.run_id) if event.tool_call_id is not None]
    counts = Counter((event.kind, event.tool_call_id) for event in events)
    assert counts == {
        ('tool_call_started', 's'): 1,
        ('tool_call_started', 'f'): 1,
        ('tool_call_completed', 's'): 1,
        ('tool_call_completed', 'f'): 1,
    }
