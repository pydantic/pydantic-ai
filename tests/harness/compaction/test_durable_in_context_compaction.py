"""`InContextCompaction` under DBOS: its record request is the run's model step, which a replay reads back.

Core builds the model the record request is sent with from the run's prepared model, which durability wrapped, so
the request is recorded like the run's own, and the cancellation of a suspended record is recorded too.
"""

from __future__ import annotations

import asyncio
import uuid
import warnings
from collections.abc import Generator
from pathlib import Path

import pytest

try:
    from dbos import DBOS, DBOSConfig, SetWorkflowID

    from pydantic_ai.durable_exec.dbos import DBOSAgent, DBOSDurability  # pyright: ignore[reportDeprecated]
    from tests.dbos_utils import launch_dbos
except ImportError:  # pragma: lax no cover
    pytest.skip('dbos not installed', allow_module_level=True)

from pydantic_ai import Agent, UsageLimits
from pydantic_ai.capabilities import CompactionThreshold
from pydantic_ai.exceptions import PydanticAIDeprecationWarning, UsageLimitExceeded
from pydantic_ai.messages import (
    CompactionPart,
    ModelMessage,
    ModelMessagesTypeAdapter,
    ModelRequest,
    ModelResponse,
    TextPart,
    UserPromptPart,
)
from pydantic_ai.models import ModelRequestParameters
from pydantic_ai.models.function import AgentInfo, FunctionModel
from pydantic_ai.settings import ModelSettings
from pydantic_ai.usage import RequestUsage, RunUsage
from pydantic_ai_harness.compaction import InContextCompaction
from tests._timeouts import READINESS_WAIT_TIMEOUT
from tests.durable_exec._request_settings import CountingCompactingModel, compactable_history
from tests.function_model_prefix import COMPACTION_REWRITES_HISTORY

pytestmark = [
    pytest.mark.xdist_group(name='harness-dbos'),
    pytest.mark.moves_cache_prefix(reason=COMPACTION_REWRITES_HISTORY),
]

SUMMARY = 'The user asked the assistant to explore the repository, which it did.'

_record_requests: list[str] = []
"""The first prompt of each record request the model answered."""
_cancelled: list[ModelResponse] = []
"""The suspended records the model cancelled."""


@pytest.fixture
def dbos(tmp_path: Path) -> Generator[DBOS, None, None]:
    config: DBOSConfig = {
        'name': 'durable_in_context_compaction',
        'system_database_url': f'sqlite:///{tmp_path / "dbos.sqlite"}',
    }
    instance = launch_dbos(config)
    try:
        yield instance
    finally:
        DBOS.destroy()


def _history(prompt: str) -> list[ModelMessage]:
    return [
        ModelRequest(parts=[UserPromptPart(prompt)]),
        ModelResponse(parts=[TextPart('explored the repository ' * 50)]),
    ]


def _respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
    """Answer the record request with a record, or a suspended one when the history starts with `suspend`."""
    last = messages[-1].parts[-1]
    if not (isinstance(last, UserPromptPart) and '<compaction>' in str(last.content)):
        return ModelResponse(parts=[TextPart('done')])
    first = messages[0].parts[0]
    assert isinstance(first, UserPromptPart) and isinstance(first.content, str)
    _record_requests.append(first.content)
    if first.content == 'suspend':
        return ModelResponse(parts=[TextPart(f'<summary>{SUMMARY}</summary>')], state='suspended')
    return ModelResponse(parts=[TextPart(f'<summary>{SUMMARY}</summary>')])


class _CancellingModel(FunctionModel):
    async def cancel_suspended_response(self, response: ModelResponse) -> None:
        _cancelled.append(response)


_agent: Agent[None, str] = Agent(
    _CancellingModel(_respond, model_name='in_context'),
    name='durable_in_context',
    deps_type=type(None),
    capabilities=[CompactionThreshold(tokens=1), InContextCompaction[None](), DBOSDurability[None]()],
)


@DBOS.workflow(name='durable_in_context')
async def _workflow(prompt: str) -> str:
    return (await _agent.run('continue', message_history=_history(prompt))).all_messages_json().decode()


def _summaries(messages_json: str) -> list[str | None]:
    return [
        part.content
        for message in ModelMessagesTypeAdapter.validate_json(messages_json)
        for part in message.parts
        if isinstance(part, CompactionPart)
    ]


def _contents(messages_json: str) -> list[list[tuple[str, object]]]:
    """Each message's parts, by kind and content, without the timestamps a fork's run stamps anew."""
    return [
        [(part.part_kind, getattr(part, 'content', None)) for part in message.parts]
        for message in ModelMessagesTypeAdapter.validate_json(messages_json)
    ]


async def _steps(dbos: DBOS, workflow_id: str) -> list[tuple[int, str, str]]:
    return [
        (step['function_id'], step['function_name'], str(step['output']))
        for step in await dbos.list_workflow_steps_async(workflow_id)
    ]


async def test_dbos_records_the_record_request_and_replays_it(dbos: DBOS) -> None:
    _record_requests.clear()
    workflow_id = str(uuid.uuid4())

    with SetWorkflowID(workflow_id):
        compacted = await _workflow('explore')

    assert _summaries(compacted) == [SUMMARY]
    assert _record_requests == ['explore']
    # The record request is the run's first model step, then the compacted-size patch marker, then the request it
    # compacted for.
    steps = await _steps(dbos, workflow_id)
    assert [name for _, name, _ in steps] == [
        'durable_in_context__model.request',
        'DBOS.patch-pydantic_ai:compacted_size',
        'durable_in_context__model.request',
    ]
    assert SUMMARY in steps[0][2]

    # A fork after the last step reads every model step back from the journal: the model isn't asked again.
    fork = await dbos.fork_workflow_async(workflow_id, steps[-1][0] + 1)
    assert _contents(await fork.get_result()) == _contents(compacted)
    assert _record_requests == ['explore']


async def test_dbos_warns_about_a_credential_header_before_compact_history_sends_the_record_request(dbos: DBOS) -> None:
    """Not a VCR test: the warning is about what DBOS records, not what a provider is sent."""
    _record_requests.clear()
    agent = Agent(
        FunctionModel(_respond),
        name='durable_in_context_credentials',
        capabilities=[InContextCompaction(), DBOSDurability()],
    )

    @DBOS.workflow(name='durable_in_context_credentials_workflow')
    async def run_workflow() -> None:
        await agent.compact_history(_history('explore'), model_settings={'extra_headers': {'Authorization': 'x'}})

    with warnings.catch_warnings():
        warnings.simplefilter('error', PydanticAIDeprecationWarning)
        with pytest.raises(PydanticAIDeprecationWarning, match="The 'Authorization' header"):
            await run_workflow()
    assert _record_requests == []


async def test_dbos_warns_about_a_credential_header_before_the_record_request_is_counted(dbos: DBOS) -> None:
    """Not a VCR test: the warning is about what DBOS records, not what a provider is sent."""
    sent: list[tuple[str, ModelSettings | None]] = []
    agent = Agent(
        CountingCompactingModel(sent),
        name='durable_in_context_counted_credentials',
        capabilities=[InContextCompaction(), DBOSDurability()],
    )

    @DBOS.workflow(name='durable_in_context_counted_credentials_workflow')
    async def run_workflow() -> None:
        await agent.compact_history(
            compactable_history(),
            model_settings={'extra_headers': {'Authorization': 'x'}},
            usage_limits=UsageLimits(input_tokens_limit=1, count_tokens_before_request=True),
        )

    with warnings.catch_warnings():
        warnings.simplefilter('error', PydanticAIDeprecationWarning)
        with pytest.raises(PydanticAIDeprecationWarning, match="The 'Authorization' header"):
            await run_workflow()
    assert sent == []


async def test_dbos_warns_once_for_the_count_when_it_declines_the_record_request(dbos: DBOS) -> None:
    """Not a VCR test: the warning is about what DBOS records, not what a provider is sent."""
    sent: list[tuple[str, ModelSettings | None]] = []
    agent = Agent(
        CountingCompactingModel(sent),
        name='durable_in_context_declined_credentials',
        capabilities=[InContextCompaction(), DBOSDurability()],
    )

    @DBOS.workflow(name='durable_in_context_declined_credentials_workflow')
    async def run_workflow() -> None:
        await agent.compact_history(
            compactable_history(),
            model_settings={'extra_headers': {'Authorization': 'x'}},
            usage_limits=UsageLimits(input_tokens_limit=1, count_tokens_before_request=True),
        )

    with pytest.warns(PydanticAIDeprecationWarning, match="The 'Authorization' header") as recorded:
        with pytest.raises(UsageLimitExceeded):
            await run_workflow()
    # One warning, for the count: the record request is never made.
    assert len(recorded) == 1
    assert [kind for kind, _ in sent] == ['count_tokens']


@pytest.mark.filterwarnings('ignore:`DBOSAgent` is deprecated:pydantic_ai._warnings.PydanticAIDeprecationWarning')
async def test_legacy_dbos_agent_warns_before_compact_history_sends_the_record_request(dbos: DBOS) -> None:
    """The deprecated `DBOSAgent` sends the record request in a step, which records its settings.

    Not a VCR test: the warning is about what DBOS records, not what a provider is sent.
    """
    _record_requests.clear()
    agent = DBOSAgent(  # pyright: ignore[reportDeprecated]
        Agent(FunctionModel(_respond), name='legacy_in_context_credentials', capabilities=[InContextCompaction()])
    )

    @DBOS.workflow(name='legacy_in_context_credentials_workflow')
    async def run_workflow() -> None:
        await agent.compact_history(_history('explore'), model_settings={'extra_headers': {'Authorization': 'x'}})

    with warnings.catch_warnings():
        warnings.simplefilter('error', PydanticAIDeprecationWarning)
        with pytest.raises(PydanticAIDeprecationWarning, match="The 'Authorization' header"):
            await run_workflow()
    assert _record_requests == []


class _RacingModel(CountingCompactingModel):
    """Returns from both counts together, and answers a record request only once the other run was refused."""

    def __init__(self, sent: list[tuple[str, ModelSettings | None]]) -> None:
        super().__init__(sent)
        self.counted = asyncio.Barrier(2)
        self.refused = asyncio.Event()

    async def count_tokens(
        self,
        messages: list[ModelMessage],
        model_settings: ModelSettings | None,
        model_request_parameters: ModelRequestParameters,
    ) -> RequestUsage:
        usage = await super().count_tokens(messages, model_settings, model_request_parameters)
        await asyncio.wait_for(self.counted.wait(), READINESS_WAIT_TIMEOUT)
        return usage

    async def request(
        self,
        messages: list[ModelMessage],
        model_settings: ModelSettings | None,
        model_request_parameters: ModelRequestParameters,
    ) -> ModelResponse:
        await asyncio.wait_for(self.refused.wait(), READINESS_WAIT_TIMEOUT)
        self.sent.append(('request', model_settings))
        return ModelResponse(parts=[TextPart(f'<summary>{SUMMARY}</summary>')])


async def test_dbos_does_not_warn_for_a_record_request_the_limit_refuses_after_its_count(dbos: DBOS) -> None:
    """Another run sharing the `RunUsage` takes the last request while this one's is counted.

    Not a VCR test: the warning is about what DBOS records, not what a provider is sent.
    """
    sent: list[tuple[str, ModelSettings | None]] = []
    model = _RacingModel(sent)
    agent = Agent(model, name='racing_in_context_credentials', capabilities=[InContextCompaction(), DBOSDurability()])
    limits = UsageLimits(request_limit=3, input_tokens_limit=1000, count_tokens_before_request=True)

    @DBOS.workflow(name='racing_in_context_credentials_workflow')
    async def run_workflow() -> None:
        usage = RunUsage()

        async def compact() -> None:
            try:
                await agent.compact_history(
                    compactable_history(),
                    model_settings={'extra_headers': {'Authorization': 'x'}},
                    usage=usage,
                    usage_limits=limits,
                )
            except UsageLimitExceeded:
                model.refused.set()

        await asyncio.gather(compact(), compact())

    with warnings.catch_warnings(record=True) as recorded:
        warnings.simplefilter('always', PydanticAIDeprecationWarning)
        await run_workflow()
    assert model.refused.is_set()
    assert [kind for kind, _ in sent] == ['count_tokens', 'count_tokens', 'request']
    # One warning for each request sent.
    assert len([w for w in recorded if issubclass(w.category, PydanticAIDeprecationWarning)]) == 3


async def test_dbos_releases_the_reserved_request_when_the_record_request_warning_raises(dbos: DBOS) -> None:
    """With the warning turned into an error, the `RunUsage` has room for the next record request.

    Not a VCR test: the subject is the request limit of a request that is never sent.
    """
    _record_requests.clear()
    agent = Agent(
        FunctionModel(_respond),
        name='released_in_context_credentials',
        capabilities=[InContextCompaction(), DBOSDurability()],
    )
    # The run holds one request for its own step, which leaves one for the record request.
    limits = UsageLimits(request_limit=2)

    @DBOS.workflow(name='released_in_context_credentials_workflow')
    async def run_workflow() -> None:
        usage = RunUsage()
        with pytest.raises(PydanticAIDeprecationWarning, match="The 'Authorization' header"):
            await agent.compact_history(
                _history('explore'),
                model_settings={'extra_headers': {'Authorization': 'x'}},
                usage=usage,
                usage_limits=limits,
            )
        assert _record_requests == []
        await agent.compact_history(_history('explore'), usage=usage, usage_limits=limits)

    with warnings.catch_warnings():
        warnings.simplefilter('error', PydanticAIDeprecationWarning)
        await run_workflow()
    assert _record_requests == ['explore']


async def test_dbos_records_the_cancellation_of_a_suspended_record(dbos: DBOS) -> None:
    _record_requests.clear()
    _cancelled.clear()
    workflow_id = str(uuid.uuid4())

    with SetWorkflowID(workflow_id):
        uncompacted = await _workflow('suspend')

    assert _summaries(uncompacted) == []
    assert _record_requests == ['suspend']
    assert [response.state for response in _cancelled] == ['suspended']
    steps = await _steps(dbos, workflow_id)
    assert [name for _, name, _ in steps] == [
        'durable_in_context__model.request',
        'durable_in_context__model.cancel_suspended_response',
        'durable_in_context__model.request',
    ]

    fork = await dbos.fork_workflow_async(workflow_id, steps[-1][0] + 1)
    assert _contents(await fork.get_result()) == _contents(uncompacted)
    assert _record_requests == ['suspend']
    assert len(_cancelled) == 1
