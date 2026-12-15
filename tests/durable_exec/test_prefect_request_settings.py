"""Settings a capability adds with `resolve_model_settings` under Prefect: sent with the request, never recorded.

Not VCR tests: what's under test is what Prefect records for the flow's task runs, and the scripted model reports the
settings the task sent it with.
"""

from __future__ import annotations

import time
import warnings
from collections.abc import AsyncIterable, AsyncIterator, Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock
from uuid import UUID

import httpx
import pytest
from inline_snapshot import snapshot

from pydantic_ai import Agent, ModelMessage, ModelResponse, TextPart
from pydantic_ai.capabilities import AbstractCapability
from pydantic_ai.messages import AgentStreamEvent
from pydantic_ai.models import Model, ModelRequestContext, ModelResolutionContext
from pydantic_ai.models.function import AgentInfo, FunctionModel
from pydantic_ai.settings import ModelSettings
from pydantic_ai.tools import RunContext

from ..conftest import try_import

with try_import() as imports_successful:
    from prefect import flow
    from prefect.client.orchestration import get_client
    from prefect.client.schemas.filters import FlowRunFilter, FlowRunFilterId, FlowRunFilterParentFlowRunId
    from prefect.context import FlowRunContext, TaskRunContext
    from prefect.results import ResultRecord
    from prefect.settings import PREFECT_RESULTS_LOCAL_STORAGE_PATH, temporary_settings

    from pydantic_ai.durable_exec.prefect import (
        PrefectAgent,  # pyright: ignore[reportDeprecated]
        PrefectDurability,
        PrefectModel,
        TaskConfig,
        _request_settings as prefect_request_settings,
    )
    from pydantic_ai.durable_exec.prefect._cache_policies import PrefectAgentInputs

pytestmark = [
    pytest.mark.skipif(not imports_successful(), reason='prefect not installed'),
    pytest.mark.usefixtures('prefect_test_server'),
    pytest.mark.xdist_group(name='prefect'),
    pytest.mark.filterwarnings(
        'ignore:`PrefectAgent` is deprecated:pydantic_ai._warnings.PydanticAIDeprecationWarning'
    ),
]

SECRET = 's3cret-acme'
_SECRETS = {'acme': f'Bearer {SECRET}', 'globex': 'Bearer s3cret-globex'}


@pytest.fixture(autouse=True)
def blockbuster_excluded_modules() -> tuple[str, ...]:
    """Prefect inspects flow source synchronously while constructing its tasks."""
    return ('pydantic_ai.durable_exec.prefect',)


@pytest.fixture(autouse=True)
async def isolated_result_storage(tmp_path: Path) -> AsyncIterator[None]:
    """Persist each test's task results to its own directory, which the tests read back: the default one is shared
    with every other process using Prefect on the machine."""
    with temporary_settings({PREFECT_RESULTS_LOCAL_STORAGE_PATH: tmp_path}):
        yield


@dataclass
class TenantCredentials(AbstractCapability[str]):
    """Looks the tenant's credential up where the request is sent: only the tenant's name is in `deps`."""

    async def resolve_model_settings(self, ctx: ModelResolutionContext[str], *, model: Model) -> ModelSettings | None:
        return {'extra_headers': {'Authorization': _SECRETS[ctx.deps]}}


def _recording_model(sent: list[ModelSettings | None], task_parameters: list[str] | None = None) -> FunctionModel:
    def reply(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        sent.append(info.model_settings)
        if task_parameters is not None:
            # The parameters Prefect called the model request task with, which its cache policy hashes.
            task_run = TaskRunContext.get()
            assert task_run is not None
            task_parameters.append(repr(task_run.parameters))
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
    storage = Path(PREFECT_RESULTS_LOCAL_STORAGE_PATH.value())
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


def _persisted_response_keys(since: float, model_name: str) -> set[str]:
    """The keys Prefect persisted `model_name`'s responses under `since`: each is its task's cache key."""
    storage = Path(PREFECT_RESULTS_LOCAL_STORAGE_PATH.value())
    return {
        path.name
        for path in storage.iterdir()
        if path.is_file()
        and path.stat().st_mtime >= since
        and isinstance(response := ResultRecord[Any].deserialize(path.read_bytes()).result, ModelResponse)
        and response.model_name == model_name
    }


async def test_a_request_outside_a_flow_resolves_nothing_in_the_model() -> None:
    """Outside a flow, the agent graph adds the settings before the model gets the request, so the model's dispatch
    asks no capability and keeps its task config.

    A unit test: a Prefect task called outside a flow runs as a standalone task run, which an agent run here can't
    make without blocking the event loop.
    """
    model = PrefectModel(_recording_model([]), task_config=TaskConfig(retries=2), get_event_stream_handler=lambda: None)
    async with model._dispatch(None) as dispatched:  # pyright: ignore[reportPrivateUsage]
        assert dispatched is model.task_config
        assert prefect_request_settings.dispatched_request_settings() is None


@dataclass
class AsksInner(AbstractCapability[str]):
    """Runs `inner` before each model request, as a capability's own run, like a summary or a review."""

    inner: Agent[None, str]

    async def before_model_request(
        self, ctx: RunContext[str], request_context: ModelRequestContext
    ) -> ModelRequestContext:
        # The same nested run for every tenant: only the enclosing run's capability tells them apart.
        await self.inner.run('the same question')
        return request_context


async def test_nested_runs_with_different_resolved_settings_get_their_own_cache_keys() -> None:
    """Two nested runs in one flow with the same inputs, whose enclosing runs add different credentials, aren't served
    each other's response: the digest of the settings forks the model request task's cache key."""
    sent: list[ModelSettings | None] = []
    task_parameters: list[str] = []
    inner_model = _recording_model(sent, task_parameters)
    inner = Agent(inner_model, name='prefect_nested_inner', capabilities=[PrefectDurability()])

    def outer_reply(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        return ModelResponse(parts=[TextPart('done')])

    outer = Agent(
        FunctionModel(outer_reply),
        name='prefect_nested_outer',
        deps_type=str,
        capabilities=[TenantCredentials(), AsksInner(inner), PrefectDurability()],
    )

    flow_run_ids: list[UUID] = []

    @flow
    async def run_flow() -> list[str]:
        flow_run_ids.append(_current_flow_run_id())
        return [(await outer.run('go', deps=tenant)).output for tenant in ('acme', 'globex')]

    since = time.time()
    assert await run_flow() == ['done', 'done']
    assert sent == [
        {'extra_headers': {'Authorization': f'Bearer {SECRET}'}},
        {'extra_headers': {'Authorization': 'Bearer s3cret-globex'}},
    ]
    # Without the digest, the second request would have been served the first's entry, and only one persisted.
    assert len(_persisted_response_keys(since, inner_model.model_name)) == 2
    recorded = await _recorded(flow_run_ids[0], since)
    # The settings aren't task parameters, so neither credential is among the task runs' recorded inputs.
    assert len(task_parameters) == 2
    assert not any(SECRET in parameters or 's3cret-globex' in parameters for parameters in task_parameters)
    assert SECRET not in recorded
    assert 's3cret-globex' not in recorded


@dataclass
class UnkeyableSettings(AbstractCapability[str]):
    """Adds a credential next to a value with no JSON form, so the settings can't be digested."""

    async def resolve_model_settings(self, ctx: ModelResolutionContext[str], *, model: Model) -> ModelSettings | None:
        return {'extra_headers': {'Authorization': _SECRETS[ctx.deps]}, 'extra_body': {'client': object()}}


async def test_unkeyable_resolved_settings_turn_the_task_cache_off(monkeypatch: pytest.MonkeyPatch) -> None:
    """Settings that aren't plain JSON aren't keyed by a stand-in, which could be the same for two tenants: the task
    runs uncached, every time, and a warning says so once per process."""
    monkeypatch.setattr(prefect_request_settings, '_warned_uncacheable', False)
    sent: list[ModelSettings | None] = []
    agent = Agent(
        _recording_model(sent),
        name='prefect_unkeyable_request_settings',
        deps_type=str,
        capabilities=[UnkeyableSettings(), PrefectDurability()],
    )

    @flow
    async def run_flow() -> list[str]:
        return [(await agent.run('go', deps='acme')).output for _ in range(2)]

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        assert await run_flow() == ['done', 'done']
    # Both identical requests were sent: neither was served from the other's cache entry.
    assert [settings and settings.get('extra_headers') for settings in sent] == [
        {'Authorization': f'Bearer {SECRET}'},
        {'Authorization': f'Bearer {SECRET}'},
    ]
    assert len([warning for warning in caught if 'not plain JSON' in str(warning.message)]) == 1


def test_cache_key_is_unchanged_without_resolved_settings() -> None:
    """A request no capability added settings to keeps the key it had before the digest was keyed."""
    policy = PrefectAgentInputs()
    inputs = {'messages': ['the same question'], 'model_settings': {'temperature': 0.5}}

    def key() -> str | None:
        return policy.compute_key(task_ctx=MagicMock(), inputs=dict(inputs), flow_parameters={})

    unresolved = key()
    # The key these inputs had before resolved settings were keyed.
    assert unresolved == snapshot('769b9376178a35978d7ce82ac09bc0bd')
    with prefect_request_settings.dispatch_request_settings(None):
        assert key() == unresolved
    with prefect_request_settings.dispatch_request_settings({}):
        assert key() == unresolved
    with prefect_request_settings.dispatch_request_settings({'extra_headers': {'Authorization': 'Bearer a'}}):
        acme = key()
    with prefect_request_settings.dispatch_request_settings({'extra_headers': {'Authorization': 'Bearer b'}}):
        globex = key()
    assert len({unresolved, acme, globex}) == 3


class _NoText:
    """A value whose `str()` and `repr()` fail, so a digest that fell back to either would raise."""

    def __repr__(self) -> str:
        raise AssertionError('repr() of resolved settings')  # pragma: no cover

    __str__ = __repr__


@pytest.mark.parametrize(
    ('make_settings', 'cacheable'),
    [
        (lambda: {'temperature': 0.5, 'stop_sequences': ['end'], 'extra_body': {'flag': True, 'nothing': None}}, True),
        (lambda: {'temperature': float('nan')}, False),
        (lambda: {'extra_body': ('end',)}, False),
        (lambda: {'extra_body': {1: 'one'}}, False),
        (lambda: {'extra_body': b'bytes'}, False),
        (lambda: {'extra_body': {'callback': len}}, False),
        (lambda: {'extra_body': {'client': httpx.AsyncClient()}}, False),
        (lambda: {'extra_body': {'secret': _NoText()}}, False),
    ],
    ids=['json', 'nan', 'tuple', 'non-str-key', 'bytes', 'callable', 'http-client', 'no-text-form'],
)
def test_only_plain_json_settings_are_digested(
    make_settings: Callable[[], ModelSettings], cacheable: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A value with no single JSON form isn't digested: a stand-in for it could be the same for two tenants."""
    monkeypatch.setattr(prefect_request_settings, '_warned_uncacheable', True)
    with prefect_request_settings.dispatch_request_settings(make_settings()) as dispatched:
        assert dispatched.cacheable is cacheable
        assert (dispatched.digest is not None) is cacheable
