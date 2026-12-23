"""Settings a capability resolves with `resolve_model_settings` reach the request inside the Durable Task activity, unrecorded.

These drive the in-memory worker rather than a VCR recording: the claim is about what the orchestration history holds,
which only the activity inputs and results the real SDK serializes into it show, and no provider is involved.
"""

from __future__ import annotations

from collections.abc import AsyncIterable, AsyncIterator, Generator
from dataclasses import dataclass

import pytest

from pydantic_ai import Agent, RunContext
from pydantic_ai.capabilities import AbstractCapability
from pydantic_ai.messages import AgentStreamEvent, ModelMessage, ModelResponse, TextPart
from pydantic_ai.models import Model, ModelResolutionContext
from pydantic_ai.models.function import AgentInfo, FunctionModel
from pydantic_ai.settings import ModelSettings

from ...conftest import try_import

with try_import() as imports_successful:
    from durabletask import task

    from pydantic_ai_harness.azure_durable_task import AzureDurableTaskDurability, run_durable

    from .worker import InMemoryWorker, completed, registered_agent

pytestmark = pytest.mark.skipif(not imports_successful(), reason='durabletask not installed')

SECRETS = {'acme': 'Bearer s3cret-acme'}


@dataclass
class TenantCredentials(AbstractCapability[str]):
    """Looks the tenant's credential up where the request is sent, so only the tenant name is in the journaled deps."""

    async def resolve_model_settings(self, ctx: ModelResolutionContext[str], *, model: Model) -> ModelSettings | None:
        return {'extra_headers': {'Authorization': SECRETS[ctx.deps]}}


@pytest.mark.parametrize('stream', [False, True])
def test_resolved_headers_reach_the_activity_but_not_the_history(durable_worker: InMemoryWorker, stream: bool) -> None:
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
        name='support',
        deps_type=str,
        capabilities=[AzureDurableTaskDurability(), TenantCredentials()],
    )

    def support_workflow(
        context: task.OrchestrationContext, payload: object
    ) -> Generator[task.Task[object], object, str]:
        result = yield from run_durable(
            context,
            lambda: agent.run(
                'Hi',
                deps='acme',
                model_settings={'extra_headers': {'X-Request-Id': '1'}},
                event_stream_handler=handle_events if stream else None,
            ),
        )
        return result.output

    with registered_agent(durable_worker, agent):
        durable_worker.add_orchestrator(support_workflow)
        instance_id = durable_worker.schedule(support_workflow)
        assert completed(durable_worker, instance_id) == 'done'

    assert durable_worker.activity_calls == ['support__model.request_stream' if stream else 'support__model.request']
    assert [settings and settings.get('extra_headers') for settings in seen] == [
        {'X-Request-Id': '1', 'Authorization': 'Bearer s3cret-acme'}
    ]
    instance = durable_worker.instances[instance_id]
    journal = '\n'.join([str(event) for event in instance.history] + [instance.input or '', instance.output or ''])
    # The static header is in the activity's recorded input, which shows this is where settings would be journaled.
    assert 'X-Request-Id' in journal
    assert 's3cret-acme' not in journal
