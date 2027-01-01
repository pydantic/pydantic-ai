"""Which model settings reach the request inside the Render child task, and what they look like there.

Settings a capability resolves with `resolve_model_settings` reach it unrecorded, and a `ToolOrOutput` `tool_choice`
is read back from JSON.

These run child tasks in process rather than against a VCR recording: the claims are about what crosses the task
boundary, which only the JSON envelopes show, and no provider is involved.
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
from pydantic_ai.models import Model, ModelRequestContext, ModelResolutionContext
from pydantic_ai.models.function import AgentInfo, FunctionModel
from pydantic_ai.settings import ModelSettings
from pydantic_ai_harness import RenderWorkflows
from tests.tool_choice_read_back import TOOL_CHOICE_SITES, tool_choice_agent

from .conftest import RecordingTaskContext, TaskBoundary, run_agent_in_task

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


async def test_tool_choice_is_read_back() -> None:
    """A `ToolOrOutput` in the settings reaches a durable hook and the model as one.

    Not a VCR test: what's under test is the type that crosses the task boundary, which no provider sees.
    """
    runtime = RenderWorkflows[None](Workflows(), deps_type=type(None))
    seen: list[tuple[str, object]] = []
    agent = tool_choice_agent('tool_choice_read_back', runtime, seen)

    assert await run_agent_in_task(agent, runtime, RecordingTaskContext()) == 'done'
    assert seen == TOOL_CHOICE_SITES


async def test_inline_hook_after_a_durable_hook_gets_the_recorded_settings() -> None:
    """Code in the durable container gets what the durable hook recorded, so a replay takes the same path.

    Not a VCR test: what's under test is the type that crosses the task boundary, which no provider sees.
    """

    class InlineHook(AbstractCapability[None]):
        async def before_model_request(
            self, ctx: RunContext[None], request_context: ModelRequestContext
        ) -> ModelRequestContext:
            seen.append(('inline hook', (request_context.model_settings or {}).get('tool_choice')))
            return request_context

    runtime = RenderWorkflows[None](Workflows(), deps_type=type(None))
    seen: list[tuple[str, object]] = []
    agent = tool_choice_agent('tool_choice_read_back', runtime, seen, after_hook=[InlineHook()])

    assert await run_agent_in_task(agent, runtime, RecordingTaskContext()) == 'done'
    hook, request = TOOL_CHOICE_SITES
    assert seen == [hook, ('inline hook', {'function_tools': []}), request]
