"""A `SummarizingCompaction` summary under Temporal gets the settings the run's capabilities add with `resolve_model_settings`.

The summary runs in an activity on the worker, where the agent run that writes it is started in the activity's run
context, so the run's capability is asked about the summary request there. Not a VCR test: the claim is about the settings
the summary request is sent with, which the scripted summarizer reports, and about what the workflow history records.
"""

from __future__ import annotations

import base64
import json
from dataclasses import dataclass
from typing import cast
from uuid import uuid4

import pytest

from pydantic_ai import Agent, ModelMessage, ModelRequest, ModelResponse, TextPart, UserPromptPart
from pydantic_ai.capabilities import AbstractCapability, CompactionThreshold
from pydantic_ai.models import Model, ModelResolutionContext
from pydantic_ai.models.function import AgentInfo, FunctionModel
from pydantic_ai.settings import ModelSettings

pytest.importorskip('temporalio')

from temporalio import workflow
from temporalio.client import Client, WorkflowHistory
from temporalio.testing import WorkflowEnvironment
from temporalio.worker import UnsandboxedWorkflowRunner, Worker

from pydantic_ai.durable_exec.temporal import AgentPlugin, PydanticAIPlugin, TemporalDurability
from pydantic_ai_harness.compaction import SummarizingCompaction
from tests.harness._temporal import ignore_source_reads_left_open, skip_temporal_sandbox_on_314
from tests.temporal_utils import temporal_dev_server_cache_dir

pytestmark = [
    pytest.mark.temporal,
    pytest.mark.xdist_group(name='harness-temporal-request-settings'),
    skip_temporal_sandbox_on_314,
    ignore_source_reads_left_open,
]

SECRET = 's3cret-acme'
_SECRETS = {'acme': f'Bearer {SECRET}'}


@dataclass
class TenantCredentials(AbstractCapability[str]):
    """Looks the tenant's credential up where the request is sent: only the tenant's name is in `deps`."""

    async def resolve_model_settings(self, ctx: ModelResolutionContext[str], *, model: Model) -> ModelSettings | None:
        return {'extra_headers': {'Authorization': _SECRETS[ctx.deps]}}


_summary_settings: list[ModelSettings | None] = []


def _main(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
    return ModelResponse(parts=[TextPart('done')])


def _summarize(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
    # Runs in the summary's activity, with the settings the summary request is sent with.
    _summary_settings.append(info.model_settings)
    return ModelResponse(parts=[TextPart('the summary')])


agent = Agent(
    FunctionModel(_main),
    name='temporal_summary_request_settings',
    deps_type=str,
    capabilities=[
        TenantCredentials(),
        # Compacts before the request, in workflow code; the summary itself runs in an activity.
        CompactionThreshold(tokens=1),
        SummarizingCompaction(model=FunctionModel(_summarize), keep_messages=1),
        TemporalDurability(),
    ],
)


@workflow.defn
class SummaryRequestSettingsWorkflow:
    @workflow.run
    async def run(self, tenant: str) -> str:
        history: list[ModelMessage] = [
            ModelRequest(parts=[UserPromptPart('earlier question')]),
            ModelResponse(parts=[TextPart('earlier answer')]),
        ]
        return (await agent.run('go', deps=tenant, message_history=history)).output


def _recorded_payloads(history: WorkflowHistory) -> str:
    """Every payload the history records, decoded: the inputs and results of the workflow and its activities."""
    decoded: list[str] = []

    def collect(value: object) -> None:
        if isinstance(value, dict):
            for key, item in cast(dict[str, object], value).items():
                if key == 'data' and isinstance(item, str):
                    decoded.append(base64.b64decode(item).decode(errors='replace'))
                else:
                    collect(item)
        elif isinstance(value, list):
            for item in cast(list[object], value):
                collect(item)

    collect(json.loads(history.to_json()))
    return '\n'.join(decoded)


async def test_temporal_summary_request_gets_the_runs_resolved_settings_without_recording_them() -> None:
    _summary_settings.clear()
    async with await WorkflowEnvironment.start_local(download_dest_dir=temporal_dev_server_cache_dir()) as env:  # pyright: ignore[reportUnknownMemberType]
        client = await Client.connect(env.client.service_client.config.target_host, plugins=[PydanticAIPlugin()])
        async with Worker(
            client,
            task_queue='summary-request-settings',
            workflows=[SummaryRequestSettingsWorkflow],
            plugins=[AgentPlugin(agent)],
            workflow_runner=UnsandboxedWorkflowRunner(),
        ):
            handle = await client.start_workflow(
                SummaryRequestSettingsWorkflow.run,
                'acme',
                id=uuid4().hex,
                task_queue='summary-request-settings',
            )
            assert await handle.result() == 'done'
            history = await handle.fetch_history()

    assert _summary_settings == [{'extra_headers': {'Authorization': f'Bearer {SECRET}'}}]
    recorded = _recorded_payloads(history)
    # The summary is recorded as its activity's result.
    assert 'the summary' in recorded
    assert SECRET not in recorded
