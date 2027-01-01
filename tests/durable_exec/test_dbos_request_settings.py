"""Settings a capability adds with `resolve_model_settings` under DBOS (sqlite): sent with the request, never recorded.

Not VCR tests: what's under test is what the DBOS system database records, and the scripted model reports the
settings the step sent it with.
"""

from __future__ import annotations

import uuid
import warnings
from collections.abc import AsyncGenerator, AsyncIterable, AsyncIterator
from dataclasses import dataclass
from pathlib import Path

import pytest

from pydantic_ai import Agent, ModelMessage, ModelResponse, TextPart, UsageLimits
from pydantic_ai._warnings import PydanticAIDeprecationWarning
from pydantic_ai.capabilities import AbstractCapability, NativeCompaction
from pydantic_ai.messages import AgentStreamEvent
from pydantic_ai.models import Model, ModelResolutionContext
from pydantic_ai.models.function import AgentInfo, FunctionModel
from pydantic_ai.settings import ModelSettings
from pydantic_ai.tools import RunContext

from ._request_settings import COUNTED, CountingCompactingModel, compactable_history

try:
    from dbos import DBOS, DBOSConfig, SetWorkflowID

    from pydantic_ai.durable_exec.dbos import DBOSAgent, DBOSDurability  # pyright: ignore[reportDeprecated]
    from tests.dbos_utils import launch_dbos
except ImportError:  # pragma: lax no cover
    pytest.skip('DBOS is not installed', allow_module_level=True)

pytestmark = [
    pytest.mark.xdist_group(name='dbos'),
    pytest.mark.filterwarnings('ignore:`DBOSAgent` is deprecated:pydantic_ai._warnings.PydanticAIDeprecationWarning'),
]

SECRET = 's3cret-acme'
_SECRETS = {'acme': f'Bearer {SECRET}'}


@dataclass
class TenantCredentials(AbstractCapability[str]):
    """Looks the tenant's credential up where the request is sent: only the tenant's name is in `deps`."""

    async def resolve_model_settings(self, ctx: ModelResolutionContext[str], *, model: Model) -> ModelSettings | None:
        return {'extra_headers': {'Authorization': _SECRETS[ctx.deps]}}


@dataclass
class _Database:
    dbos: DBOS
    directory: Path

    async def recorded(self, workflow_id: str) -> str:
        """What the system database records for the workflow and its children: their inputs and outputs, and their
        steps' outputs, decoded, plus the database's raw bytes, its write-ahead log included."""
        workflows = await DBOS.list_workflows_async(workflow_ids=[workflow_id])
        workflows += await DBOS.list_workflows_async(parent_workflow_id=workflow_id)
        steps = [step for workflow in workflows for step in await DBOS.list_workflow_steps_async(workflow.workflow_id)]
        raw = b''.join(path.read_bytes() for path in sorted(self.directory.iterdir()))
        return '\n'.join([repr(workflows), repr(steps), raw.decode(errors='replace')])


@pytest.fixture(scope='module')
async def database(tmp_path_factory: pytest.TempPathFactory) -> AsyncGenerator[_Database]:
    # An async module-scoped fixture keeps one event loop for the module: DBOS binds its async
    # machinery to the loop it is launched under, and a per-test loop would leave it on a closed one.
    directory = tmp_path_factory.mktemp('dbos')
    dbos_config: DBOSConfig = {
        'name': 'pydantic_dbos_request_settings',
        'system_database_url': f'sqlite:///{directory / "dbostest.sqlite"}',
        'enable_otlp': False,
    }
    dbos = launch_dbos(dbos_config)
    try:
        yield _Database(dbos, directory)
    finally:
        DBOS.destroy()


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


@pytest.mark.parametrize('stream', [False, True])
async def test_resolved_settings_are_sent_but_never_recorded(database: _Database, stream: bool) -> None:
    """The step sends the credential with the run's own header, and neither the database nor a replay sees it.

    With an event stream handler, the request is streamed in its step.
    """
    sent: list[ModelSettings | None] = []
    agent = Agent(
        _recording_model(sent),
        name=f'dbos_request_settings_{"stream" if stream else "request"}',
        deps_type=str,
        capabilities=[TenantCredentials(), DBOSDurability(event_stream_handler=_drain if stream else None)],
    )

    @DBOS.workflow(name=f'dbos_request_settings_workflow_{stream}')
    async def run_workflow(tenant: str) -> str:
        return (await agent.run('go', deps=tenant, model_settings=_RUN_SETTINGS)).output

    workflow_id = str(uuid.uuid4())
    with SetWorkflowID(workflow_id):
        assert await run_workflow('acme') == 'done'
    assert sent == [_SENT]
    recorded = await database.recorded(workflow_id)
    # The model's response is recorded as its step's output.
    assert "TextPart(content='done'" in recorded
    assert SECRET not in recorded

    sent.clear()
    steps = await database.dbos.list_workflow_steps_async(workflow_id)
    fork = await database.dbos.fork_workflow_async(workflow_id, max(step['function_id'] for step in steps) + 1)
    assert await fork.get_result() == 'done'
    assert sent == []


async def test_token_counts_and_native_compactions_are_sent_resolved_settings(database: _Database) -> None:
    """The steps that count and compact add the credential like the request's, and neither the database nor a replay sees it."""
    sent: list[tuple[str, ModelSettings | None]] = []
    agent = Agent(
        CountingCompactingModel(sent),
        name='dbos_count_and_compact_settings',
        deps_type=str,
        capabilities=[TenantCredentials(), NativeCompaction(), DBOSDurability()],
    )

    @DBOS.workflow(name='dbos_count_and_compact_settings_workflow')
    async def run_workflow(tenant: str) -> str:
        result = await agent.run(
            'go',
            deps=tenant,
            message_history=compactable_history(),
            model_settings=_RUN_SETTINGS,
            compact=True,
            usage_limits=COUNTED,
        )
        return result.output

    workflow_id = str(uuid.uuid4())
    with SetWorkflowID(workflow_id):
        assert await run_workflow('acme') == 'done'
    assert sent == [('compact_messages', _SENT), ('count_tokens', _SENT), ('request', _SENT)]
    assert SECRET not in await database.recorded(workflow_id)

    sent.clear()
    steps = await database.dbos.list_workflow_steps_async(workflow_id)
    fork = await database.dbos.fork_workflow_async(workflow_id, max(step['function_id'] for step in steps) + 1)
    assert await fork.get_result() == 'done'
    assert sent == []


_RECORDED_CREDENTIAL: ModelSettings = {'extra_headers': {'Authorization': 'x'}}


async def test_credential_headers_warn_before_a_native_compaction_request(database: _Database) -> None:
    """Not a VCR test: the warning is about what DBOS records, not what a provider is sent."""
    sent: list[tuple[str, ModelSettings | None]] = []
    agent = Agent(
        CountingCompactingModel(sent),
        name='dbos_recorded_credentials_native_compaction',
        capabilities=[NativeCompaction(), DBOSDurability()],
    )

    @DBOS.workflow(name='dbos_recorded_credentials_native_compaction_workflow')
    async def run_workflow() -> None:
        await agent.compact_history(compactable_history(), model_settings=_RECORDED_CREDENTIAL)

    with warnings.catch_warnings():
        warnings.simplefilter('error', PydanticAIDeprecationWarning)
        with pytest.raises(PydanticAIDeprecationWarning, match="The 'Authorization' header"):
            await run_workflow()
    assert sent == []


async def test_credential_headers_warn_before_a_token_count_over_the_limit(database: _Database) -> None:
    """Not a VCR test: the warning is about what DBOS records, not what a provider is sent."""
    sent: list[tuple[str, ModelSettings | None]] = []
    agent = Agent(
        CountingCompactingModel(sent),
        name='dbos_recorded_credentials_token_count',
        capabilities=[DBOSDurability()],
    )
    limits = UsageLimits(input_tokens_limit=1, count_tokens_before_request=True)

    @DBOS.workflow(name='dbos_recorded_credentials_token_count_workflow')
    async def run_workflow() -> str:
        return (await agent.run('go', model_settings=_RECORDED_CREDENTIAL, usage_limits=limits)).output

    with warnings.catch_warnings():
        warnings.simplefilter('error', PydanticAIDeprecationWarning)
        with pytest.raises(PydanticAIDeprecationWarning, match="The 'Authorization' header"):
            await run_workflow()
    assert sent == []


async def test_legacy_dbos_agent_warns_only_before_the_request_a_step_records(database: _Database) -> None:
    """The deprecated `DBOSAgent` compacts and counts from workflow code, which records no step for them.

    Not a VCR test: the warning is about what DBOS records, not what a provider is sent.
    """
    sent: list[tuple[str, ModelSettings | None]] = []
    agent = DBOSAgent(  # pyright: ignore[reportDeprecated]
        Agent(CountingCompactingModel(sent), name='legacy_dbos_recorded_credentials', capabilities=[NativeCompaction()])
    )

    with warnings.catch_warnings():
        warnings.simplefilter('error', PydanticAIDeprecationWarning)
        with pytest.raises(PydanticAIDeprecationWarning, match="The 'Authorization' header"):
            await agent.run(
                'go',
                message_history=compactable_history(),
                model_settings=_RECORDED_CREDENTIAL,
                compact=True,
                usage_limits=COUNTED,
            )
    assert [kind for kind, _ in sent] == ['compact_messages', 'count_tokens']


@pytest.mark.parametrize('stream', [False, True])
async def test_legacy_dbos_agent_sends_resolved_settings_without_recording_them(
    database: _Database, stream: bool
) -> None:
    """The deprecated `DBOSAgent`'s request and streamed request steps add the settings where they're sent too."""
    sent: list[ModelSettings | None] = []
    agent = DBOSAgent(  # pyright: ignore[reportDeprecated]
        Agent(
            _recording_model(sent),
            name=f'legacy_dbos_request_settings_{"stream" if stream else "request"}',
            deps_type=str,
            capabilities=[TenantCredentials()],
        ),
        event_stream_handler=_drain if stream else None,
    )

    workflow_id = str(uuid.uuid4())
    with SetWorkflowID(workflow_id):
        assert (await agent.run('go', deps='acme', model_settings=_RUN_SETTINGS)).output == 'done'
    assert sent == [_SENT]
    recorded = await database.recorded(workflow_id)
    assert "TextPart(content='done'" in recorded
    assert SECRET not in recorded


async def test_credential_headers_in_recorded_settings_warn(database: _Database) -> None:
    """Static headers a durable run records warn when their name looks like a credential, and only then."""
    agent = Agent(_recording_model([]), name='dbos_recorded_credentials', capabilities=[DBOSDurability()])
    headers = {
        'Authorization': 'a',
        'proxy-authorization': 'b',
        'COOKIE': 'c',
        'X-Api-Key': 'd',
        'X-Auth-Token': 'e',
        'Client-Secret': 'f',
        'X-Request-Id': 'g',
        'X-Keyboard': 'h',
        'Tokens': 'i',
    }

    @DBOS.workflow(name='dbos_recorded_credentials_workflow')
    async def run_workflow() -> str:
        return (await agent.run('go', model_settings={'extra_headers': headers})).output

    with pytest.warns(PydanticAIDeprecationWarning) as recorded:
        assert await run_workflow() == 'done'
    warned = [str(warning.message).split("'")[1] for warning in recorded]
    assert warned == ['Authorization', 'proxy-authorization', 'COOKIE', 'X-Api-Key', 'X-Auth-Token', 'Client-Secret']
    assert str(recorded[0].message) == (
        "The 'Authorization' header in `extra_headers` is recorded in the durable engine history with every model "
        "request. Return it from a capability's `resolve_model_settings`, which runs where the request is sent and "
        "is never recorded, or set it on the provider's HTTP client. Credential headers in the settings of a durable "
        'run are deprecated.'
    )

    # Outside a workflow, nothing is recorded, so nothing warns.
    with warnings.catch_warnings():
        warnings.simplefilter('error', PydanticAIDeprecationWarning)
        assert (await agent.run('go', model_settings={'extra_headers': headers})).output == 'done'
