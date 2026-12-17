"""Where a sandbox's startup spans land in a Temporal run, over the fake `docker`."""

from __future__ import annotations

import os
from datetime import timedelta
from pathlib import Path
from uuid import uuid4

import pytest

from pydantic_ai import Agent, RunContext
from pydantic_ai.capabilities import Instrumentation
from pydantic_ai.models.instrumented import InstrumentationSettings
from pydantic_ai.models.test import TestModel

pytest.importorskip('temporalio')

from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
from temporalio import workflow
from temporalio.client import Client
from temporalio.contrib.opentelemetry import TracingInterceptor
from temporalio.testing import WorkflowEnvironment
from temporalio.worker import UnsandboxedWorkflowRunner, Worker

from pydantic_ai.durable_exec.temporal import PydanticAIPlugin, PydanticAIWorkflow, TemporalDurability
from pydantic_ai_harness.docker_container import DockerContainer
from tests.temporal_utils import temporal_dev_server_cache_dir

from .docker_container._fake_docker import install_fake_docker

pytestmark = [
    pytest.mark.temporal,
    pytest.mark.xdist_group(name='harness-temporal'),
    pytest.mark.skipif(os.name != 'posix', reason='`DockerContainerBackend` runs `docker` as a POSIX subprocess'),
]


@workflow.defn
class StartupSpansWorkflow(PydanticAIWorkflow):
    agent: Agent[None, str]

    @workflow.run
    async def run(self) -> str:
        return (await self.agent.run('go')).output


async def test_temporal_creates_the_sandbox_only_in_ensure(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The sandbox is created once, in the `ensure` activity; the tool's activity attaches to it beside its call.

    A tool's activity rebuilds the backend from the ref `ensure` journaled, so the startup hook there can only
    attach: if it created, the run would hold two sandboxes.
    """
    docker = install_fake_docker(tmp_path, monkeypatch)
    working_dir = tmp_path / 'container'
    working_dir.mkdir()
    exporter = InMemorySpanExporter()
    tracer_provider = TracerProvider()
    tracer_provider.add_span_processor(SimpleSpanProcessor(exporter))
    agent = Agent(
        TestModel(call_tools=['run_command']),
        name='temporal_startup_spans',
        deps_type=type(None),
        capabilities=[
            Instrumentation(settings=InstrumentationSettings(tracer_provider=tracer_provider)),
            DockerContainer(image='fake-image', working_dir=str(working_dir)),
            TemporalDurability(),
        ],
    )

    @agent.tool
    async def run_command(ctx: RunContext[None]) -> str:
        return (await ctx.workspace.run(['true'])).stdout

    StartupSpansWorkflow.agent = agent
    StartupSpansWorkflow.__pydantic_ai_agents__ = [agent]
    queue = f'startup-spans-{uuid4().hex}'
    async with await WorkflowEnvironment.start_local(download_dest_dir=temporal_dev_server_cache_dir()) as env:  # pyright: ignore[reportUnknownMemberType]
        # Temporal's own spans, on the same provider, are the activities the workspace spans run in.
        client = await Client.connect(
            env.client.service_client.config.target_host,
            plugins=[PydanticAIPlugin()],
            interceptors=[TracingInterceptor(tracer_provider.get_tracer('temporal'))],
        )
        async with Worker(
            client, task_queue=queue, workflows=[StartupSpansWorkflow], workflow_runner=UnsandboxedWorkflowRunner()
        ):
            await client.execute_workflow(
                StartupSpansWorkflow.run, id=queue, task_queue=queue, execution_timeout=timedelta(seconds=120)
            )

    spans = sorted(exporter.get_finished_spans(), key=lambda span: span.start_time or 0)
    names = {span.context.span_id: span.name for span in spans if span.context is not None}
    workspace_spans = [span for span in spans if span.name.startswith('workspace ')]
    assert [(span.name, names[span.parent.span_id]) for span in workspace_spans if span.parent is not None] == [
        ('workspace create', 'RunActivity:agent__temporal_startup_spans__capability__workspace__call'),
        ('workspace attach', 'RunActivity:agent__temporal_startup_spans__toolset__<agent>__call_tool'),
        ('workspace run', 'RunActivity:agent__temporal_startup_spans__toolset__<agent>__call_tool'),
    ]
    _, attach, run = workspace_spans
    assert (attach.end_time or 0) <= (run.start_time or 0)
    assert [call.split()[0] for call in docker.calls].count('run') == 1
