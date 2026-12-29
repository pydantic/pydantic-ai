"""Settings a capability resolves with `resolve_model_settings` reach the request inside the Render child task, unrecorded.

These run child tasks through `TaskBoundary` rather than a VCR recording: the claim is about what Render journals,
which only the JSON envelopes that cross the task boundary show, and no provider is involved.
"""

from __future__ import annotations

import inspect
import json
from collections.abc import AsyncIterable, AsyncIterator
from dataclasses import dataclass

import pytest
from render.workflows import TaskContext, Workflows

from pydantic_ai import Agent, RunContext
from pydantic_ai.capabilities import AbstractCapability
from pydantic_ai.messages import AgentStreamEvent, ModelMessage, ModelResponse, TextPart
from pydantic_ai.models import Model, ModelResolutionContext
from pydantic_ai.models.function import AgentInfo, FunctionModel
from pydantic_ai.settings import ModelSettings
from pydantic_ai_harness import RenderWorkflows

from .conftest import TaskBoundary

SECRETS = {'acme': 'Bearer s3cret-acme'}


@dataclass
class TenantCredentials(AbstractCapability[str]):
    """Looks the tenant's credential up where the request is sent, so only the tenant name is in the journaled deps."""

    async def resolve_model_settings(self, ctx: ModelResolutionContext[str], *, model: Model) -> ModelSettings | None:
        return {'extra_headers': {'Authorization': SECRETS[ctx.deps]}}


@pytest.mark.parametrize('stream', [False, True])
async def test_resolved_headers_reach_the_child_task_but_not_its_envelopes(stream: bool) -> None:
    seen: list[ModelSettings | None] = []

    def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        seen.append(info.model_settings)
        return ModelResponse(parts=[TextPart('done')])

    async def stream_respond(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[str]:
        seen.append(info.model_settings)
        yield 'done'

    async def handle_events(ctx: RunContext[str], events: AsyncIterable[AgentStreamEvent]) -> None:
        async for _ in events:
            pass

    runtime = RenderWorkflows[str](Workflows(), deps_type=str)
    agent = Agent[str, str](
        FunctionModel(respond, stream_function=stream_respond),
        name='support',
        deps_type=str,
        capabilities=[runtime, TenantCredentials()],
    )
    context = TaskBoundary()

    @runtime.task
    async def root(ctx: TaskContext) -> str:
        result = await agent.run(
            'go',
            deps='acme',
            model_settings={'extra_headers': {'X-Request-Id': '1'}},
            event_stream_handler=handle_events if stream else None,
        )
        return result.output

    pending = root.func(context)
    assert inspect.isawaitable(pending)
    assert await pending == 'done'

    assert context.started == ['support__model.request_stream' if stream else 'support__model.request']
    assert [settings and settings.get('extra_headers') for settings in seen] == [
        {'X-Request-Id': '1', 'Authorization': 'Bearer s3cret-acme'}
    ]
    journal = json.dumps([*context.requests, *context.results])
    # The static header is in the child task's recorded input, which shows this is where settings would be journaled.
    assert 'X-Request-Id' in journal
    assert 's3cret-acme' not in journal
