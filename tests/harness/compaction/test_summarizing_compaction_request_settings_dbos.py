"""A `SummarizingCompaction` summary request gets the settings the run's capabilities add with `resolve_model_settings`.

Not VCR tests: the claim is about the settings the summary request is sent with, which the scripted summarizer
reports, and, under DBOS, about what the system database records.
"""

from __future__ import annotations

import uuid
from collections.abc import AsyncGenerator
from dataclasses import dataclass
from pathlib import Path

import pytest

from pydantic_ai import Agent, ModelMessage, ModelResponse, RunContext, TextPart, ToolCallPart
from pydantic_ai.capabilities import AbstractCapability
from pydantic_ai.models import Model, ModelResolutionContext
from pydantic_ai.models.function import AgentInfo, FunctionModel
from pydantic_ai.settings import ModelSettings
from pydantic_ai_harness import SummarizingCompaction

try:
    from dbos import DBOS, DBOSConfig, SetWorkflowID

    from pydantic_ai.durable_exec.dbos import DBOSDurability
    from tests.dbos_utils import launch_dbos
except ImportError:  # pragma: lax no cover
    pytest.skip('DBOS is not installed', allow_module_level=True)

pytestmark = pytest.mark.xdist_group(name='dbos')

SECRET = 's3cret-acme'
_SECRETS = {'acme': f'Bearer {SECRET}'}


@dataclass
class TenantCredentials(AbstractCapability[str]):
    """Looks the tenant's credential up where the request is sent: only the tenant's name is in `deps`."""

    async def resolve_model_settings(self, ctx: ModelResolutionContext[str], *, model: Model) -> ModelSettings | None:
        return {'extra_headers': {'Authorization': _SECRETS[ctx.deps]}}


@pytest.fixture(scope='module')
async def dbos_directory(tmp_path_factory: pytest.TempPathFactory) -> AsyncGenerator[Path]:
    # An async module-scoped fixture keeps one event loop for the module: DBOS binds its async
    # machinery to the loop it is launched under, and a per-test loop would leave it on a closed one.
    directory = tmp_path_factory.mktemp('dbos')
    dbos_config: DBOSConfig = {
        'name': 'pydantic_summarizing_compaction_request_settings',
        'system_database_url': f'sqlite:///{directory / "dbostest.sqlite"}',
        'enable_otlp': False,
    }
    launch_dbos(dbos_config)
    try:
        yield directory
    finally:
        DBOS.destroy()


def _agent(name: str, summary_settings: list[ModelSettings | None], *durability: AbstractCapability[str]) -> Agent[str]:
    def main(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        if len(messages) == 1:
            return ModelResponse(parts=[ToolCallPart('compact', {})])
        return ModelResponse(parts=[TextPart('done')])

    def summarize(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        summary_settings.append(info.model_settings)
        return ModelResponse(parts=[TextPart('summary')])

    agent = Agent(
        FunctionModel(main),
        name=name,
        deps_type=str,
        capabilities=[
            TenantCredentials(),
            SummarizingCompaction(model=FunctionModel(summarize), keep_messages=1),
            *durability,
        ],
    )

    @agent.tool
    def compact(ctx: RunContext[str]) -> str:
        ctx.request_compaction()
        return 'scheduled'

    return agent


async def test_summary_request_gets_the_runs_resolved_settings() -> None:
    """The summary is written by an agent run of the capability's own, started in the run, so the run's capability adds
    its settings to the summary request too."""
    summary_settings: list[ModelSettings | None] = []
    result = await _agent('summarizing', summary_settings).run('go', deps='acme')

    assert result.output == 'done'
    assert summary_settings == [{'extra_headers': {'Authorization': f'Bearer {SECRET}'}}]


async def test_durable_summary_request_gets_the_runs_resolved_settings_without_recording_them(
    dbos_directory: Path,
) -> None:
    """Under DBOS, the summary runs in a step of its own, whose request gets the settings where it's sent."""
    summary_settings: list[ModelSettings | None] = []
    agent = _agent('durable_summarizing', summary_settings, DBOSDurability())

    @DBOS.workflow(name='durable_summarizing_workflow')
    async def run_workflow(tenant: str) -> str:
        return (await agent.run('go', deps=tenant)).output

    workflow_id = str(uuid.uuid4())
    with SetWorkflowID(workflow_id):
        assert await run_workflow('acme') == 'done'
    assert summary_settings == [{'extra_headers': {'Authorization': f'Bearer {SECRET}'}}]
    steps = await DBOS.list_workflow_steps_async(workflow_id)
    raw = b''.join(path.read_bytes() for path in sorted(dbos_directory.iterdir()))
    recorded = '\n'.join([repr(steps), raw.decode(errors='replace')])
    # The summary is recorded as its step's output.
    assert any('summarize' in step['function_name'] for step in steps)
    assert "'summary'" in recorded
    assert SECRET not in recorded
