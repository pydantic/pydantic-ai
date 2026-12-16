"""Registered event and part classes whose module the Temporal workflow sandbox hasn't imported."""

from __future__ import annotations

import sys
from datetime import timedelta

import pytest

from pydantic_ai import Agent, RunContext
from pydantic_ai.messages import CapabilityPart, CustomEvent, OperatorSource
from pydantic_ai.models.test import TestModel

try:
    from temporalio import workflow
    from temporalio.client import Client
    from temporalio.worker import Worker

    from pydantic_ai.durable_exec.temporal import AgentPlugin, TemporalDurability
except ImportError:  # pragma: lax no cover
    pytest.skip('temporal not installed', allow_module_level=True)

if sys.version_info >= (3, 14):  # pragma: lax no cover
    pytest.skip(
        'temporalio sandbox is incompatible with Python 3.14: '
        'sandbox module state accumulates across validation cycles causing import failures after ~22 workflows '
        '(remove when https://github.com/temporalio/sdk-python/issues/1326 closes)',
        allow_module_level=True,
    )

with workflow.unsafe.imports_passed_through():
    from ..._inline_snapshot import snapshot
    from ._shared import BASE_ACTIVITY_CONFIG, TASK_QUEUE

# Imported at module level, unlike the usual function-local import: a serializer built before a class registers drops
# that class's payload, so the classes must be registered at collection, before any test builds one. The sandbox's
# re-import of this module skips it, which is what leaves the classes' module unimported there.
if not workflow.unsafe.in_sandbox():  # pragma: no branch
    from ... import sandbox_unimported_classes  # pyright: ignore[reportUnusedImport] # noqa: F401

pytestmark = [pytest.mark.xdist_group(name='temporal-sandbox-unimported-classes')]

sandbox_unimported_agent = Agent(
    TestModel(),
    name='sandbox_unimported_agent',
    deps_type=list[str],
    capabilities=[TemporalDurability(activity_config=BASE_ACTIVITY_CONFIG)],
)


@sandbox_unimported_agent.tool
async def report(ctx: RunContext[list[str]]) -> str:
    # Runs in an activity, on the host.
    from ...sandbox_unimported_classes import SandboxUnimportedEvent, SandboxUnimportedPart

    await ctx.emit(SandboxUnimportedEvent(payload={'pct': 50}))
    ctx.enqueue(SandboxUnimportedPart(source=OperatorSource(), content='progress', meta={'step': 1}))
    return 'reported'


@sandbox_unimported_agent.on_event(CustomEvent)
def record_custom_event(ctx: RunContext[list[str]], event: CustomEvent) -> None:
    ctx.deps.append(repr((type(event).__name__, getattr(event, 'payload', None))))


@workflow.defn
class SandboxUnimportedClassesWorkflow:
    @workflow.run
    async def run(self, prompt: str) -> list[str]:
        seen: list[str] = []
        result = await sandbox_unimported_agent.run(prompt, deps=seen)
        parts = [
            part for message in result.all_messages() for part in message.parts if isinstance(part, CapabilityPart)
        ]
        return seen + [repr((type(part).__name__, getattr(part, 'meta', None))) for part in parts]


async def test_classes_from_a_module_the_sandbox_has_not_imported_decode_as_themselves(client: Client) -> None:
    """A registered class resolves its postponed annotations in the sandbox even if only the host imported its module.

    The workflow decodes the tool activity's result in the sandbox. A warning there would fail the workflow task, since
    warnings are errors here, and so would a part class that can't be built, which Temporal retries until the
    `execution_timeout` fails the test.
    """
    async with Worker(
        client,
        task_queue=TASK_QUEUE,
        workflows=[SandboxUnimportedClassesWorkflow],
        plugins=[AgentPlugin(sandbox_unimported_agent)],
    ):
        output = await client.execute_workflow(
            SandboxUnimportedClassesWorkflow.run,
            args=['Report progress'],
            id=SandboxUnimportedClassesWorkflow.__name__,
            task_queue=TASK_QUEUE,
            execution_timeout=timedelta(seconds=30),
        )
    assert output == snapshot(["('SandboxUnimportedEvent', {'pct': 50})", "('SandboxUnimportedPart', {'step': 1})"])
