"""Settings a capability adds with `resolve_model_settings` under Prefect: sent with the request, never recorded.

Not VCR tests: what's under test is what Prefect records for the flow's task runs, and the scripted model reports the
settings the task sent it with.
"""

from __future__ import annotations

import time
from collections.abc import AsyncIterable, AsyncIterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from uuid import UUID

import pytest

from pydantic_ai import Agent, ModelMessage, ModelResponse, TextPart
from pydantic_ai.capabilities import AbstractCapability
from pydantic_ai.messages import AgentStreamEvent
from pydantic_ai.models import Model, ModelResolutionContext
from pydantic_ai.models.function import AgentInfo, FunctionModel
from pydantic_ai.settings import ModelSettings
from pydantic_ai.tools import RunContext

from ..conftest import try_import

with try_import() as imports_successful:
    from prefect import flow
    from prefect.client.orchestration import get_client
    from prefect.client.schemas.filters import FlowRunFilter, FlowRunFilterId, FlowRunFilterParentFlowRunId
    from prefect.context import FlowRunContext
    from prefect.results import ResultRecord
    from prefect.settings import PREFECT_LOCAL_STORAGE_PATH

    from pydantic_ai.durable_exec.prefect import PrefectAgent, PrefectDurability  # pyright: ignore[reportDeprecated]

pytestmark = [
    pytest.mark.skipif(not imports_successful(), reason='prefect not installed'),
    pytest.mark.usefixtures('prefect_test_server'),
    pytest.mark.xdist_group(name='prefect'),
    pytest.mark.filterwarnings(
        'ignore:`PrefectAgent` is deprecated:pydantic_ai._warnings.PydanticAIDeprecationWarning'
    ),
]

SECRET = 's3cret-acme'
_SECRETS = {'acme': f'Bearer {SECRET}'}


@pytest.fixture(autouse=True)
def blockbuster_excluded_modules() -> tuple[str, ...]:
    """Prefect inspects flow source synchronously while constructing its tasks."""
    return ('pydantic_ai.durable_exec.prefect',)


@dataclass
class TenantCredentials(AbstractCapability[str]):
    """Looks the tenant's credential up where the request is sent: only the tenant's name is in `deps`."""

    async def resolve_model_settings(self, ctx: ModelResolutionContext[str], *, model: Model) -> ModelSettings | None:
        return {'extra_headers': {'Authorization': _SECRETS[ctx.deps]}}


def _recording_model(sent: list[ModelSettings | None]) -> FunctionModel:
    def reply(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        sent.append(info.model_settings)
        return ModelResponse(parts=[TextPart('done')])

    async def stream_reply(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[str]:
        sent.append(info.model_settings)
        yield 'done'

    return FunctionModel(reply, stream_function=stream_reply)


async def _drain(ctx: RunContext[str], events: AsyncIterable[AgentStreamEvent]) -> None:
    async for _ in events:
        pass


_RUN_SETTINGS: ModelSettings = {'extra_headers': {'X-Request-Id': 'r1'}}
_SENT: ModelSettings = {'extra_headers': {'X-Request-Id': 'r1', 'Authorization': f'Bearer {SECRET}'}}


def _current_flow_run_id() -> UUID:
    context = FlowRunContext.get()
    assert context is not None and context.flow_run is not None
    return context.flow_run.id


async def _recorded(flow_run_id: UUID, since: float) -> str:
    """What Prefect recorded for the flow run and its subflows: their runs, task runs, and the results persisted `since`."""
    async with get_client() as client:
        flow_runs = [await client.read_flow_run(flow_run_id)]
        flow_runs += await client.read_flow_runs(
            flow_run_filter=FlowRunFilter(parent_flow_run_id=FlowRunFilterParentFlowRunId(any_=[flow_run_id]))
        )
        task_runs = await client.read_task_runs(
            flow_run_filter=FlowRunFilter(id=FlowRunFilterId(any_=[flow_run.id for flow_run in flow_runs]))
        )
    runs = [run.model_dump_json() for run in [*flow_runs, *task_runs]]
    storage = Path(PREFECT_LOCAL_STORAGE_PATH.value())
    persisted = [
        repr(ResultRecord[Any].deserialize(path.read_bytes()).result)
        for path in storage.iterdir()
        if path.is_file() and path.stat().st_mtime >= since
    ]
    return '\n'.join([*runs, *persisted])


@pytest.mark.parametrize('stream', [False, True])
async def test_resolved_settings_are_sent_but_never_recorded(stream: bool) -> None:
    """The task sends the credential with the run's own header, and Prefect records none of it.

    With an event stream handler, the request is streamed in its task.
    """
    sent: list[ModelSettings | None] = []
    agent = Agent(
        _recording_model(sent),
        name=f'prefect_request_settings_{"stream" if stream else "request"}',
        deps_type=str,
        capabilities=[TenantCredentials(), PrefectDurability(event_stream_handler=_drain if stream else None)],
    )

    flow_run_ids: list[UUID] = []

    @flow
    async def run_flow(tenant: str) -> str:
        flow_run_ids.append(_current_flow_run_id())
        return (await agent.run('go', deps=tenant, model_settings=_RUN_SETTINGS)).output

    since = time.time()
    assert await run_flow('acme') == 'done'
    assert sent == [_SENT]
    recorded = await _recorded(flow_run_ids[0], since)
    # The model's response is persisted as its task's result.
    assert "TextPart(content='done'" in recorded
    assert SECRET not in recorded


@pytest.mark.parametrize('stream', [False, True])
async def test_legacy_prefect_agent_sends_resolved_settings_without_recording_them(stream: bool) -> None:
    """The deprecated `PrefectAgent`'s request and streamed request tasks add the settings where they're sent too."""
    sent: list[ModelSettings | None] = []
    agent = PrefectAgent(  # pyright: ignore[reportDeprecated]
        Agent(
            _recording_model(sent),
            name=f'legacy_prefect_request_settings_{"stream" if stream else "request"}',
            deps_type=str,
            capabilities=[TenantCredentials()],
        ),
        event_stream_handler=_drain if stream else None,
    )

    flow_run_ids: list[UUID] = []

    @flow
    async def run_flow(tenant: str) -> str:
        flow_run_ids.append(_current_flow_run_id())
        return (await agent.run('go', deps=tenant, model_settings=_RUN_SETTINGS)).output

    since = time.time()
    assert await run_flow('acme') == 'done'
    assert sent == [_SENT]
    recorded = await _recorded(flow_run_ids[0], since)
    assert "TextPart(content='done'" in recorded
    assert SECRET not in recorded
