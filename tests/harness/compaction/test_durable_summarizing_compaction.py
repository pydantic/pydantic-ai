from __future__ import annotations

import uuid
from collections.abc import Generator
from pathlib import Path

import pytest

try:
    from dbos import DBOS, DBOSConfig, SetWorkflowID

    from pydantic_ai.durable_exec.dbos import DBOSDurability
    from tests.dbos_utils import launch_dbos
except ImportError:  # pragma: lax no cover
    pytest.skip('dbos not installed', allow_module_level=True)

from pydantic_ai import Agent, ModelSettings
from pydantic_ai.capabilities import CompactionThreshold, Instrumentation
from pydantic_ai.messages import CompactionPart, ModelMessage, ModelRequest, ModelResponse, TextPart, UserPromptPart
from pydantic_ai.models.function import AgentInfo, FunctionModel
from pydantic_ai.profiles import ModelProfile
from pydantic_ai_harness.compaction import SummarizingCompaction
from tests.harness._nested_settings import nested

try:
    from logfire.testing import CaptureLogfire

    logfire_installed = True
except ImportError:  # pragma: no cover
    logfire_installed = False

pytestmark = [pytest.mark.xdist_group(name='harness-dbos')]


@pytest.fixture
def dbos(tmp_path: Path) -> Generator[DBOS, None, None]:
    config: DBOSConfig = {
        'name': 'durable_summarizing_compaction',
        'system_database_url': f'sqlite:///{tmp_path / "dbos.sqlite"}',
    }
    instance = launch_dbos(config)
    try:
        yield instance
    finally:
        DBOS.destroy()


def _history() -> list[ModelMessage]:
    return [
        ModelRequest(parts=[UserPromptPart('first')]),
        ModelResponse(parts=[TextPart('response')]),
        ModelRequest(parts=[UserPromptPart('second')]),
        ModelResponse(parts=[TextPart('response')]),
    ]


_summary_calls = 0


async def _respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
    del info
    global _summary_calls
    if any(
        isinstance(part, UserPromptPart) and isinstance(part.content, str) and '<messages>' in part.content
        for message in messages
        for part in message.parts
    ):
        _summary_calls += 1
        return ModelResponse(parts=[TextPart(f'summary {_summary_calls}')])
    return ModelResponse(parts=[TextPart('done')])


_compaction: SummarizingCompaction[None] = SummarizingCompaction(
    keep_messages=1,
)
_agent: Agent[None, str] = Agent(
    FunctionModel(_respond),
    name='durable_summary',
    deps_type=type(None),
    capabilities=[CompactionThreshold(tokens=1), _compaction, DBOSDurability[None]()],
)


@DBOS.workflow(name='durable_summary')
async def _workflow() -> tuple[str, int]:
    result = await _agent.run('continue', message_history=_history())
    first = result.all_messages()[0]
    assert isinstance(first, ModelRequest)
    [summary_part] = first.parts
    assert isinstance(summary_part, CompactionPart) and summary_part.content is not None
    return summary_part.content, result.usage.requests


_custom_compaction: SummarizingCompaction[None] = SummarizingCompaction(
    id='custom_summary',
    keep_messages=1,
)
_custom_agent: Agent[None, str] = Agent(
    FunctionModel(_respond),
    name='durable_custom_summary',
    deps_type=type(None),
    capabilities=[CompactionThreshold(tokens=1), _custom_compaction, DBOSDurability[None]()],
)


@DBOS.workflow(name='durable_custom_summary')
async def _custom_workflow() -> str:
    return (await _custom_agent.run('continue', message_history=_history())).output


def test_default_id_is_stable() -> None:
    assert _compaction.id == 'summarizing_compaction'


async def test_dbos_replays_the_recorded_summary(dbos: DBOS) -> None:
    global _summary_calls
    _summary_calls = 0
    workflow_id = str(uuid.uuid4())

    with SetWorkflowID(workflow_id):
        assert await _workflow() == ('summary 1', 2)
    with SetWorkflowID(workflow_id):
        assert await _workflow() == ('summary 1', 2)

    assert _summary_calls == 1
    steps = await dbos.list_workflow_steps_async(workflow_id)
    assert 'durable_summary__capability__summarizing_compaction.summarize' in {step['function_name'] for step in steps}


async def test_dbos_uses_custom_id_for_durable_summary(dbos: DBOS) -> None:
    global _summary_calls
    _summary_calls = 0
    workflow_id = str(uuid.uuid4())

    with SetWorkflowID(workflow_id):
        assert await _custom_workflow() == 'done'

    assert _summary_calls == 1
    steps = await dbos.list_workflow_steps_async(workflow_id)
    assert 'durable_custom_summary__capability__custom_summary.summarize' in {step['function_name'] for step in steps}


def _long_history() -> list[ModelMessage]:
    """Twelve turns, too many for one request to `_chunking_agent`'s 2,300-token summarizer window."""
    history: list[ModelMessage] = []
    for index in range(12):
        history += [
            ModelRequest(parts=[UserPromptPart(f'question {index}')]),
            ModelResponse(parts=[TextPart(f'answer {index} ' + 'x' * 1_200)]),
        ]
    return history


_chunking_agent: Agent[None, str] = Agent(
    FunctionModel(_respond, profile=ModelProfile(context_window=2_300)),
    name='durable_chunked_summary',
    deps_type=type(None),
    capabilities=[
        CompactionThreshold(tokens=1),
        SummarizingCompaction(keep_messages=1),
        DBOSDurability[None](),
    ],
)


@DBOS.workflow(name='durable_chunked_summary')
async def _chunking_workflow() -> str:
    return (await _chunking_agent.run('continue', message_history=_long_history())).output


_settings_observed: list[ModelSettings | None] = []


async def _respond_recording_settings(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
    _settings_observed.append(info.model_settings)
    if any(
        isinstance(part, UserPromptPart) and isinstance(part.content, str) and '<messages>' in part.content
        for message in messages
        for part in message.parts
    ):
        return ModelResponse(parts=[TextPart('summary with settings')])
    return ModelResponse(parts=[TextPart('done')])


_settings_agent: Agent[None, str] = Agent(
    FunctionModel(_respond_recording_settings),
    name='durable_summary_settings',
    deps_type=type(None),
    capabilities=[
        CompactionThreshold(tokens=1),
        SummarizingCompaction(keep_messages=1),
        DBOSDurability[None](),
    ],
)


@DBOS.workflow(name='durable_summary_settings')
async def _settings_workflow() -> str:
    return (
        await _settings_agent.run(
            'continue',
            message_history=_history(),
            model_settings=ModelSettings(extra_headers={'x-tenant': 'acme'}, tool_choice='none', temperature=1.0),
        )
    ).output


async def test_dbos_summary_inherits_allowlisted_run_settings(dbos: DBOS) -> None:
    _settings_observed.clear()
    workflow_id = str(uuid.uuid4())

    with SetWorkflowID(workflow_id):
        assert await _settings_workflow() == 'done'
    with SetWorkflowID(workflow_id):
        assert await _settings_workflow() == 'done'

    assert _settings_observed == [
        nested(ModelSettings(extra_headers={'x-tenant': 'acme'}, tool_choice='none')),
        ModelSettings(extra_headers={'x-tenant': 'acme'}, tool_choice='none', temperature=1.0),
    ]


@pytest.mark.skipif(not logfire_installed, reason='logfire not installed')
@pytest.mark.usefixtures('instrument_all_agents')
async def test_dbos_records_the_summary_calls_on_the_span_on_replay(dbos: DBOS, capfire: CaptureLogfire) -> None:
    """The call count comes back with the recorded summary, so a replay that skips the requests still records it."""
    global _summary_calls
    _summary_calls = 0
    workflow_id = str(uuid.uuid4())

    with SetWorkflowID(workflow_id):
        assert await _chunking_workflow() == 'done'
    # A fork from the step after the summary reuses the recorded summary without running it again.
    steps = await dbos.list_workflow_steps_async(workflow_id)
    [summarize] = [step['function_id'] for step in steps if step['function_name'].endswith('.summarize')]
    fork = await dbos.fork_workflow_async(workflow_id, summarize + 1)
    assert await fork.get_result() == 'done'

    assert _summary_calls == 6
    spans = [span for span in capfire.exporter.exported_spans_as_dict() if span['name'] == 'compact_messages']
    assert [span['attributes'].get('compaction.summary_calls') for span in spans] == [6, 6]


@DBOS.workflow(name='durable_instrumented')
async def _instrumented_workflow() -> tuple[int, int]:
    result = await _agent.run('continue', message_history=_history(), capabilities=[Instrumentation()])
    return result.usage.input_tokens, result.usage.output_tokens


@pytest.mark.skipif(not logfire_installed, reason='logfire not installed')
async def test_dbos_summary_usage_is_reported_once(dbos: DBOS, capfire: CaptureLogfire) -> None:
    """A recorded summary carries where its own run reported its usage, so a replay's spans leave it out too."""
    workflow_id = str(uuid.uuid4())
    with SetWorkflowID(workflow_id):
        usage = await _instrumented_workflow()

    def spans() -> list[dict[str, object]]:
        return [span['attributes'] for span in capfire.exporter.exported_spans_as_dict()]

    def reported(spans: list[dict[str, object]], prefix: str) -> tuple[int, int]:
        input_tokens, output_tokens = (
            sum(tokens for span in spans if isinstance(tokens := span.get(f'{prefix}.{kind}_tokens'), int))
            for kind in ('input', 'output')
        )
        return input_tokens, output_tokens

    first = spans()
    summary = [span for span in first if span.get('gen_ai.agent.name') == 'summarizing_compaction']
    summary_usage = reported(summary, 'gen_ai.usage')
    assert summary_usage > (0, 0)
    for prefix in ('gen_ai.usage', 'gen_ai.aggregated_usage'):
        assert reported(first, prefix) == usage

    # A fork from the step after the summary reuses the recorded summary without running it again.
    capfire.exporter.clear()
    steps = await dbos.list_workflow_steps_async(workflow_id)
    [summarize] = [step['function_id'] for step in steps if step['function_name'].endswith('.summarize')]
    fork = await dbos.fork_workflow_async(workflow_id, summarize + 1)
    assert await fork.get_result() == usage

    replayed = spans()
    assert 'summarizing_compaction' not in {span.get('gen_ai.agent.name') for span in replayed}
    for prefix in ('gen_ai.usage', 'gen_ai.aggregated_usage'):
        assert reported(replayed, prefix) == (usage[0] - summary_usage[0], usage[1] - summary_usage[1])
