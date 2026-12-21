"""Settings a capability resolves with `resolve_model_settings` reach the request inside the AWS Lambda step, unrecorded.

These drive `FakeDurableContext` rather than a VCR recording: the claim is about what the durable journal holds, which
only the step payloads checkpointed through the SDK's serializer show, and no provider is involved.
"""

from __future__ import annotations

from collections.abc import AsyncIterable, AsyncIterator
from dataclasses import dataclass

import pytest

from pydantic_ai import Agent, RunContext
from pydantic_ai.capabilities import AbstractCapability
from pydantic_ai.messages import AgentStreamEvent, ModelMessage, ModelResponse, TextPart
from pydantic_ai.models import Model, ModelResolutionContext
from pydantic_ai.models.function import AgentInfo, FunctionModel
from pydantic_ai.settings import ModelSettings
from pydantic_ai_harness.aws_lambda import AWSLambdaDurability, run_durable

from .conftest import FakeDurableContext

SECRETS = {'acme': 'Bearer s3cret-acme'}


@dataclass
class TenantCredentials(AbstractCapability[str]):
    """Looks the tenant's credential up where the request is sent, so only the tenant name is in the journaled deps."""

    async def resolve_model_settings(self, ctx: ModelResolutionContext[str], *, model: Model) -> ModelSettings | None:
        return {'extra_headers': {'Authorization': SECRETS[ctx.deps]}}


@pytest.mark.parametrize('stream', [False, True])
def test_resolved_headers_reach_the_step_but_not_the_journal(stream: bool) -> None:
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

    agent = Agent(
        FunctionModel(respond, stream_function=stream_respond),
        name='a',
        deps_type=str,
        capabilities=[AWSLambdaDurability(), TenantCredentials()],
    )
    ctx = FakeDurableContext()

    result = run_durable(
        lambda: agent.run(
            'go',
            deps='acme',
            model_settings={'extra_headers': {'X-Request-Id': '1'}},
            event_stream_handler=handle_events if stream else None,
        ),
        context=ctx,
    )

    assert result.output == 'done'
    assert ctx.step_names == ['a__model.request_stream' if stream else 'a__model.request']
    assert [settings and settings.get('extra_headers') for settings in seen] == [
        {'X-Request-Id': '1', 'Authorization': 'Bearer s3cret-acme'}
    ]
    # Lambda checkpoints a step's result, not its input, so the result is all the journal holds.
    assert 'done' in (ctx.operations[0].payload or '')
    assert not any('s3cret-acme' in (operation.payload or '') for operation in ctx.operations)
