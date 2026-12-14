"""How long a `ClaudeAgentModel`'s Claude Code process lives under `TemporalDurability`, with a real Temporal server.

Not VCR tests: the behavior under test is which model activities of a workflow share one Claude Code process, which
the scripted Claude Code in `claude_code_fake` shows by the sessions it starts.
"""

from __future__ import annotations

from datetime import timedelta
from uuid import uuid4

import pytest

from pydantic_ai import Agent

try:
    from temporalio import workflow
    from temporalio.client import Client
    from temporalio.common import RetryPolicy
    from temporalio.worker import UnsandboxedWorkflowRunner, Worker

    from pydantic_ai.durable_exec.temporal import AgentPlugin, TemporalDurability
except ImportError:  # pragma: lax no cover
    pytest.skip('temporal not installed', allow_module_level=True)

try:
    from pydantic_ai.models.claude_agent import ClaudeAgentModel
    from pydantic_ai.providers.claude_agent import ClaudeAgentProvider

    from ...models.claude_code_fake import FakeClaudeCode, FakeResponse, text, tool_use
except ImportError:  # pragma: lax no cover
    pytest.skip('claude-agent-sdk not installed', allow_module_level=True)

pytestmark = [pytest.mark.xdist_group(name='temporal-claude-agent')]

_agent: Agent[None, str]


@workflow.defn
class LookUp:
    @workflow.run
    async def run(self, prompt: str) -> str:
        return (await _agent.run(prompt)).output


def look_up() -> str:
    return 'The answer.'


async def test_a_worker_that_enters_the_model_keeps_one_claude_code_process_for_a_runs_model_activities(
    client: Client, allow_model_requests: None
) -> None:
    """A durable run holds no model across its model activities; a worker that enters the model does.

    Without it, each activity's request starts a Claude Code process, which is sent the whole history again.
    """
    global _agent
    fake = FakeClaudeCode(
        [
            FakeResponse([tool_use('toolu_1', 'look_up', {})], stop_reason='tool_use'),
            FakeResponse([text('Found it.')]),
            FakeResponse([tool_use('toolu_2', 'look_up', {})], stop_reason='tool_use'),
            FakeResponse([text('Found it again.')]),
        ]
    )
    provider = ClaudeAgentProvider()
    provider._sessions.transport_factory = fake  # pyright: ignore[reportPrivateUsage]
    model = ClaudeAgentModel('claude-sonnet-5-5', provider=provider, settings={'max_retries': 0})
    durability = TemporalDurability(
        activity_config={
            'start_to_close_timeout': timedelta(seconds=15),
            'retry_policy': RetryPolicy(maximum_attempts=1),
        }
    )
    _agent = Agent(model, name='claude_agent_look_up', tools=[look_up], capabilities=[durability])

    def worker(queue: str) -> Worker:
        return Worker(
            client,
            task_queue=queue,
            workflows=[LookUp],
            plugins=[AgentPlugin(_agent)],
            workflow_runner=UnsandboxedWorkflowRunner(),
        )

    queue = f'claude-agent-{uuid4()}'
    async with model, worker(queue):
        output = await client.execute_workflow(LookUp.run, 'Look it up.', id=f'entered-{uuid4()}', task_queue=queue)
        assert output == 'Found it.'
        assert len(fake.sessions) == 1
    assert provider._sessions.sessions == {}  # pyright: ignore[reportPrivateUsage]

    queue = f'claude-agent-{uuid4()}'
    async with worker(queue):
        output = await client.execute_workflow(LookUp.run, 'Look it up.', id=f'not-entered-{uuid4()}', task_queue=queue)
        assert output == 'Found it again.'
    assert len(fake.sessions) == 3
