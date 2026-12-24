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
from unittest.mock import MagicMock
from uuid import UUID

import httpx
import pytest
from inline_snapshot import snapshot

from pydantic_ai import Agent, ModelMessage, ModelRequest, ModelResponse, TextPart
from pydantic_ai.capabilities import AbstractCapability, NativeCompaction
from pydantic_ai.messages import AgentStreamEvent
from pydantic_ai.models import Model, ModelRequestContext, ModelRequestParameters, ModelResolutionContext
from pydantic_ai.models.function import AgentInfo, FunctionModel
from pydantic_ai.settings import ModelSettings
from pydantic_ai.tools import RunContext

from ..conftest import try_import
from ._request_settings import COUNTED, CountingCompactingModel, compactable_history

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
    def record(info: AgentInfo) -> None:
        sent.append(info.model_settings)
        if task_parameters is not None:
            # The parameters Prefect called the model request task with, which its cache policy hashes.
            task_run = TaskRunContext.get()
            assert task_run is not None
            task_parameters.append(repr(task_run.parameters))

    def reply(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        record(info)
        return ModelResponse(parts=[TextPart('done')])

    async def stream_reply(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[str]:
        record(info)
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
        repr(ResultRecord[object].deserialize(path.read_bytes()).result)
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
    task_parameters: list[str] = []
    agent = Agent(
        _recording_model(sent, task_parameters),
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
    # The run's own header is a task parameter, as every static setting is; the credential isn't.
    assert len(task_parameters) == 1
    assert 'X-Request-Id' in task_parameters[0]
    assert SECRET not in task_parameters[0]
    assert SECRET not in await _recorded(flow_run_ids[0], since)


@pytest.mark.parametrize('stream', [False, True])
async def test_legacy_prefect_agent_sends_resolved_settings_without_recording_them(stream: bool) -> None:
    """The deprecated `PrefectAgent`'s request and streamed request tasks add the settings where they're sent too."""
    sent: list[ModelSettings | None] = []
    task_parameters: list[str] = []
    agent = PrefectAgent(  # pyright: ignore[reportDeprecated]
        Agent(
            _recording_model(sent, task_parameters),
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
    # The run's own header is a task parameter, as every static setting is; the credential isn't.
    assert len(task_parameters) == 1
    assert 'X-Request-Id' in task_parameters[0]
    assert SECRET not in task_parameters[0]
    assert SECRET not in await _recorded(flow_run_ids[0], since)


def _persisted_response_keys(since: float, model_name: str) -> set[str]:
    """The keys Prefect persisted `model_name`'s responses under `since`: each is its task's cache key."""
    storage = Path(PREFECT_RESULTS_LOCAL_STORAGE_PATH.value())
    return {
        path.name
        for path in storage.iterdir()
        if path.is_file()
        and path.stat().st_mtime >= since
        and isinstance(response := ResultRecord[object].deserialize(path.read_bytes()).result, ModelResponse)
        and response.model_name == model_name
    }


async def test_a_model_request_outside_a_flow_asks_no_capability() -> None:
    """Outside a flow, `PrefectModel.request` runs its task without resolving settings: there is no run to ask, and in an
    agent run outside a flow, the agent graph already added them."""
    sent: list[ModelSettings | None] = []
    model = PrefectModel(_recording_model(sent), task_config=TaskConfig(), get_event_stream_handler=lambda: None)

    # The task runs standalone, and Prefect warns that its logs have no flow run to go to.
    with pytest.warns(UserWarning, match='without a flow run id'):
        response = await model.request([ModelRequest.user_text_prompt('go')], None, ModelRequestParameters())

    assert response.parts == [TextPart('done')]
    assert sent == [None]


@dataclass
class TenantHeader(AbstractCapability[str]):
    """Adds a header naming the tenant, which isn't credential-shaped, so the model request task stays cached."""

    async def resolve_model_settings(self, ctx: ModelResolutionContext[str], *, model: Model) -> ModelSettings | None:
        return {'extra_headers': {'X-Tenant': ctx.deps}}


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


@pytest.mark.parametrize('credential', [True, False], ids=['credential', 'tenant-header'])
async def test_nested_runs_with_different_resolved_settings_are_not_served_each_others_response(
    credential: bool,
) -> None:
    """Two nested runs in one flow with the same inputs, whose enclosing runs add different settings, each send their own
    request: a credential-shaped header turns the model request task's cache off, and other settings fork its key."""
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
        capabilities=[TenantCredentials() if credential else TenantHeader(), AsksInner(inner), PrefectDurability()],
    )

    flow_run_ids: list[UUID] = []

    @flow
    async def run_flow() -> list[str]:
        flow_run_ids.append(_current_flow_run_id())
        return [(await outer.run('go', deps=tenant)).output for tenant in ('acme', 'globex')]

    since = time.time()
    assert await run_flow() == ['done', 'done']
    if not credential:
        assert sent == [{'extra_headers': {'X-Tenant': 'acme'}}, {'extra_headers': {'X-Tenant': 'globex'}}]
        # Without the digest, the second request would have been served the first's entry, and only one persisted.
        assert len(_persisted_response_keys(since, inner_model.model_name)) == 2
        return
    # Both identical requests were sent: neither was served from the other's cache entry.
    assert sent == [
        {'extra_headers': {'Authorization': f'Bearer {SECRET}'}},
        {'extra_headers': {'Authorization': 'Bearer s3cret-globex'}},
    ]
    recorded = await _recorded(flow_run_ids[0], since)
    # The settings aren't task parameters, so neither credential is among the task runs' recorded inputs.
    assert len(task_parameters) == 2
    assert not any(SECRET in parameters or 's3cret-globex' in parameters for parameters in task_parameters)
    assert SECRET not in recorded
    assert 's3cret-globex' not in recorded


@dataclass
class SeenModels(AbstractCapability[object]):
    """Notes the model each request is said to go to."""

    models: list[Model]

    async def resolve_model_settings(
        self, ctx: ModelResolutionContext[object], *, model: Model
    ) -> ModelSettings | None:
        self.models.append(model)
        return None


@dataclass
class CountsAndCompactsInner(AsksInner):
    """Runs `inner` the same way for every tenant, compacting its history and counting its tokens."""

    async def before_model_request(
        self, ctx: RunContext[str], request_context: ModelRequestContext
    ) -> ModelRequestContext:
        await self.inner.run(
            'the same question', message_history=compactable_history(), compact=True, usage_limits=COUNTED
        )
        return request_context


@pytest.mark.parametrize('credential', [True, False], ids=['credential', 'tenant-header'])
async def test_token_counts_and_native_compactions_are_sent_and_keyed_on_resolved_settings(credential: bool) -> None:
    """The tasks that count and compact get each tenant's settings, and are keyed on them like the request's.

    A repeated run's count and request are served from the cache, or sent again when the settings hold a credential. Its
    compaction is always sent again (https://github.com/pydantic/pydantic-ai/issues/20189).
    """
    sent: list[tuple[str, ModelSettings | None]] = []
    models: list[Model] = []
    inner_model = CountingCompactingModel(sent)
    inner = Agent(
        inner_model,
        name='prefect_count_and_compact_inner',
        capabilities=[NativeCompaction(), SeenModels(models), PrefectDurability()],
    )
    outer = Agent(
        _recording_model([]),
        name='prefect_count_and_compact_outer',
        deps_type=str,
        capabilities=[
            TenantCredentials() if credential else TenantHeader(),
            CountsAndCompactsInner(inner),
            PrefectDurability(),
        ],
    )
    flow_run_ids: list[UUID] = []

    @flow
    async def run_flow() -> list[str]:
        flow_run_ids.append(_current_flow_run_id())
        return [(await outer.run('go', deps=tenant)).output for tenant in ('acme', 'globex', 'acme')]

    since = time.time()
    assert await run_flow() == ['done'] * 3
    header = 'Authorization' if credential else 'X-Tenant'
    acme, globex = _SECRETS.values() if credential else _SECRETS
    kinds = ['compact_messages', 'count_tokens', 'request']
    expected = [(acme, kinds), (globex, kinds), (acme, kinds if credential else kinds[:1])]
    assert sent == [(kind, {'extra_headers': {header: value}}) for value, sent_kinds in expected for kind in sent_kinds]
    assert models == [inner_model] * 9
    recorded = await _recorded(flow_run_ids[0], since)
    assert not any(secret in recorded for secret in _SECRETS.values())


@dataclass
class UnkeyableSettings(AbstractCapability[str]):
    """Adds a tenant header next to a value with no JSON form, so the settings can't be digested."""

    async def resolve_model_settings(self, ctx: ModelResolutionContext[str], *, model: Model) -> ModelSettings | None:
        return {'extra_headers': {'X-Tenant': ctx.deps}, 'extra_body': {'client': object()}}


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
    assert [settings and settings.get('extra_headers') for settings in sent] == [{'X-Tenant': 'acme'}] * 2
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
    with prefect_request_settings.dispatch_request_settings({'extra_headers': {'X-Tenant': 'acme'}}):
        acme = key()
    with prefect_request_settings.dispatch_request_settings({'extra_headers': {'X-Tenant': 'globex'}}):
        globex = key()
    with prefect_request_settings.dispatch_request_settings({'extra_headers': {'Authorization': 'Bearer a'}}):
        assert key() == unresolved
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
        (lambda: {'extra_headers': {'x-api-key': 'k'}}, False),
    ],
    ids=['json', 'nan', 'tuple', 'non-str-key', 'bytes', 'callable', 'http-client', 'no-text-form', 'credential'],
)
def test_only_plain_json_settings_without_credentials_are_digested(
    make_settings: Callable[[], ModelSettings], cacheable: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A value with no single JSON form isn't digested, as a stand-in for it could be the same for two tenants, and a
    credential-shaped header isn't, as Prefect persists the key."""
    monkeypatch.setattr(prefect_request_settings, '_warned_uncacheable', True)
    with prefect_request_settings.dispatch_request_settings(make_settings()) as dispatched:
        assert dispatched.cacheable is cacheable
        assert (dispatched.digest is not None) is cacheable
