"""Compaction under Temporal: the `compact_history` hooks run in workflow code, and a replay reproduces the run.

In a module of its own: a Temporal workflow imports its module again in the sandbox for every run.
"""

from __future__ import annotations

import json
from datetime import timedelta
from typing import Any, cast

import pytest

from pydantic_ai import (
    Agent,
    CompactionPart,
    ModelMessage,
    ModelMessagesTypeAdapter,
    ModelRequest,
    ModelResponse,
    RunContext,
    SystemPromptPart,
    TextPart,
    ToolCallPart,
    ToolReturnPart,
    UserPromptPart,
)
from pydantic_ai._token_estimate import estimate_token_count
from pydantic_ai.capabilities import (
    AbstractCapability,
    CompactionRequest,
    CompactionResult,
    CompactionThreshold,
    NativeCompaction,
)
from pydantic_ai.exceptions import ModelContextWindowExceededError
from pydantic_ai.messages import (
    CapabilityInstructionSource,
    CapabilitySource,
    InstructionBaselinePart,
    InstructionDeltaPart,
    InstructionId,
)
from pydantic_ai.models import ModelRequestContext
from pydantic_ai.models.function import AgentInfo, FunctionModel
from pydantic_ai.profiles import ModelProfile
from pydantic_ai.usage import RequestUsage

try:
    from temporalio import workflow
    from temporalio.client import Client
    from temporalio.worker import Replayer, Worker

    from pydantic_ai.durable_exec.temporal import (
        AgentPlugin,
        PydanticAIPlugin,
        TemporalAgent,  # pyright: ignore[reportDeprecated]
        TemporalDurability,
    )

    from ._shared import BASE_ACTIVITY_CONFIG, TASK_QUEUE
except ImportError:  # pragma: lax no cover
    pytest.skip('temporal not installed', allow_module_level=True)

try:
    from openai.types.responses import ResponseOutputMessage, ResponseOutputText
    from openai.types.responses.response_output_message import Content

    from pydantic_ai.durable_exec.temporal._model import TemporalModel
    from pydantic_ai.models.openai import OpenAIResponsesModel
    from pydantic_ai.providers.openai import OpenAIProvider

    with workflow.unsafe.imports_passed_through():
        from ...models.mock_openai import MockOpenAIResponses, get_mock_responses_kwargs, response_message
except ImportError:  # pragma: lax no cover
    pytest.skip('openai not installed', allow_module_level=True)

pytestmark = [pytest.mark.xdist_group(name='temporal-compaction')]


def _model_fn(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
    # The first request overflows; once a context-overflow compaction is in the history, the next one fits.
    summaries = [p.content for m in messages for p in m.parts if isinstance(p, CompactionPart)]
    if summaries == ['threshold summary']:
        raise ModelContextWindowExceededError('m', 'context_length_exceeded')
    return ModelResponse(parts=[TextPart('done')], usage=RequestUsage(input_tokens=10, output_tokens=2))


class _RequestCompaction(AbstractCapability[Any]):
    async def before_model_request(
        self, ctx: RunContext[Any], request_context: ModelRequestContext
    ) -> ModelRequestContext:
        ctx.request_compaction(reason='threshold')
        return request_context


class _Summarize(AbstractCapability[Any]):
    async def compact_history(self, ctx: RunContext[Any], request: CompactionRequest) -> CompactionResult | None:
        part = CompactionPart(content=f'{request.reason} summary')
        return CompactionResult(
            messages=[ModelRequest(parts=[part]), request.messages[-1]],
            part=part,
            handler='summarize',
            usage=RequestUsage(input_tokens=100, output_tokens=5),
        )


_agent = Agent(
    FunctionModel(_model_fn, model_name='m'),
    name='temporal_compaction',
    capabilities=[_RequestCompaction(), _Summarize(), TemporalDurability(activity_config=BASE_ACTIVITY_CONFIG)],
)


@workflow.defn
class CompactionWorkflow:
    @workflow.run
    async def run(self, prompt: str) -> tuple[list[str], int, int]:
        result = await _agent.run(prompt)
        usage = result.usage
        return [record.reason for record in result.compactions], usage.input_tokens, usage.output_tokens


async def test_compaction_runs_in_the_workflow_and_replays(client: Client):
    """A hook's requested compaction and a context overflow's compaction run in workflow code, and replay.

    The requested compaction's attempt overflows, so it's discarded and the overflow's compaction is kept; both are
    billed.

    The compaction's priced timestamp comes from the history, not the clock (see
    `test_compaction_usage_is_priced_at_a_timestamp_from_the_history`), so the replay commits the same record.
    """
    async with Worker(client, task_queue=TASK_QUEUE, workflows=[CompactionWorkflow], plugins=[AgentPlugin(_agent)]):
        handle = await client.start_workflow(
            CompactionWorkflow.run,
            args=['Hello'],
            id=CompactionWorkflow.__name__,
            task_queue=TASK_QUEUE,
            execution_timeout=timedelta(seconds=30),
        )
        handlers, input_tokens, output_tokens = await handle.result()
        history = await handle.fetch_history()
    # Both compactions are billed (100 + 5 each), next to the one model request that answered (10 + 2).
    assert (handlers, input_tokens, output_tokens) == (['context_overflow'], 210, 12)

    await Replayer(workflows=[CompactionWorkflow], plugins=[PydanticAIPlugin()]).replay_workflow(history)


_ENCRYPTED = {'encrypted_content': 'gAAAAB-opaque-compaction', 'type': 'compaction'}
"""What a provider's encrypted compaction item carries, which only the provider can read."""


class _NativeCompactingModel(FunctionModel):
    """A model whose on-demand compaction returns an encrypted `CompactionPart`, like OpenAI's."""

    def __init__(self) -> None:
        super().__init__(
            self._respond,
            model_name='native',
            profile=ModelProfile(supports_compaction_on_demand=True, compaction_instructions='replaces_prompt'),
        )

    def _respond(self, messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        # Answered from the compacted history, so the part sent back is the one the compaction activity returned.
        [part] = [p for m in messages for p in m.parts if isinstance(p, CompactionPart)]
        assert part.provider_details == _ENCRYPTED
        return ModelResponse(parts=[TextPart('done')], usage=RequestUsage(input_tokens=10, output_tokens=2))

    async def compact_messages(
        self, request_context: ModelRequestContext, *, instructions: str | None = None
    ) -> ModelResponse:
        part = CompactionPart(id='cmp_1', provider_name=self.system, provider_details=dict(_ENCRYPTED))
        return ModelResponse(
            parts=[part], usage=RequestUsage(input_tokens=100, output_tokens=5), model_name=self.model_name
        )


_native_agent = Agent(
    _NativeCompactingModel(),
    name='temporal_native_compaction',
    capabilities=[NativeCompaction(), TemporalDurability(activity_config=BASE_ACTIVITY_CONFIG)],
)


@workflow.defn
class NativeCompactionWorkflow:
    @workflow.run
    async def run(self, history: str) -> tuple[list[str], str]:
        result = await _native_agent.run(
            'And now?', message_history=ModelMessagesTypeAdapter.validate_json(history), compact=True
        )
        return [record.handler for record in result.compactions], result.all_messages_json().decode()


async def test_native_compaction_part_crosses_an_activity_and_replays(client: Client):
    """`compact=True` with `NativeCompaction` makes the model's compaction an activity, and the run replays.

    The encrypted `CompactionPart` the compaction activity returns crosses the activity payload intact, is sent back
    to the model in the next activity, and is kept in the history the workflow returns. Replaying the recorded history
    reproduces the run: the part comes from the recorded activity result, not a new compaction call.
    """
    history: list[ModelMessage] = [
        ModelRequest(parts=[UserPromptPart('Hello')]),
        ModelResponse(parts=[TextPart('Hi')], model_name='native'),
    ]
    async with Worker(
        client, task_queue=TASK_QUEUE, workflows=[NativeCompactionWorkflow], plugins=[AgentPlugin(_native_agent)]
    ):
        handle = await client.start_workflow(
            NativeCompactionWorkflow.run,
            args=[ModelMessagesTypeAdapter.dump_json(history).decode()],
            id=NativeCompactionWorkflow.__name__,
            task_queue=TASK_QUEUE,
            execution_timeout=timedelta(seconds=30),
        )
        handlers, messages_json = await handle.result()
        recorded = await handle.fetch_history()

    assert handlers == ['native']
    # The compaction is an activity of its own, before the request it serves.
    assert [
        event.activity_task_scheduled_event_attributes.activity_type.name
        for event in recorded.events
        if event.HasField('activity_task_scheduled_event_attributes')
    ] == [
        'agent__temporal_native_compaction__model_compact_messages',
        'agent__temporal_native_compaction__model_request',
    ]
    messages = ModelMessagesTypeAdapter.validate_json(messages_json)
    [part] = [p for m in messages for p in m.parts if isinstance(p, CompactionPart)]
    assert part == CompactionPart(id='cmp_1', provider_name='function', provider_details=_ENCRYPTED)

    await Replayer(workflows=[NativeCompactionWorkflow], plugins=[PydanticAIPlugin()]).replay_workflow(recorded)


def _estimating_model_fn(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
    if len(messages) == 1:
        return ModelResponse(parts=[ToolCallPart('_estimate', {})])
    [returned] = [part.content for part in messages[-1].parts if isinstance(part, ToolReturnPart)]
    return ModelResponse(parts=[TextPart(str(returned))])


class _ThresholdModel(FunctionModel):
    """A model with a 1000-token window that compacts on demand."""

    def __init__(self) -> None:
        super().__init__(
            self._respond,
            model_name='threshold',
            profile=ModelProfile(
                context_window=1000, supports_compaction_on_demand=True, compaction_instructions='replaces_prompt'
            ),
        )

    def _respond(self, messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        # The first run's answer reports the input tokens the workflow was started with, the second's few.
        [prompt] = [part.content for part in messages[-1].parts if isinstance(part, UserPromptPart)]
        input_tokens = int(prompt) if isinstance(prompt, str) and prompt.isdigit() else 40
        return ModelResponse(parts=[TextPart('done')], usage=RequestUsage(input_tokens=input_tokens, output_tokens=20))

    async def compact_messages(
        self, request_context: ModelRequestContext, *, instructions: str | None = None
    ) -> ModelResponse:
        return ModelResponse(
            parts=[CompactionPart(content='a summary')],
            usage=RequestUsage(input_tokens=900, output_tokens=20),
            model_name=self.model_name,
        )


_threshold_native = NativeCompaction()
_threshold_agent = Agent(
    _ThresholdModel(),
    name='temporal_compaction_threshold',
    capabilities=[
        # Scoped to the native compaction, so `_Summarize` ahead of it isn't asked.
        CompactionThreshold(capability=_threshold_native),
        _Summarize(),
        _threshold_native,
        TemporalDurability(activity_config=BASE_ACTIVITY_CONFIG),
    ],
)


@workflow.defn
class CompactionThresholdWorkflow:
    @workflow.run
    async def run(self, input_tokens: int) -> list[str]:
        # The first run's request records the model's window on its response, which the second run decides with.
        first = await _threshold_agent.run(str(input_tokens))
        result = await _threshold_agent.run('And now?', message_history=first.all_messages())
        return [f'{record.reason} by {record.handler}' for record in result.compactions]


_LIVE_WINDOW_WARNING = 'no response in the history recorded one'


@pytest.mark.parametrize(
    ('input_tokens', 'reasons', 'activities'),
    [
        (880, ['threshold by native'], ['model_request', 'model_compact_messages', 'model_request']),
        (100, [], ['model_request', 'model_request']),
    ],
)
async def test_compaction_threshold_decides_in_the_workflow_and_replays(
    client: Client, monkeypatch: pytest.MonkeyPatch, input_tokens: int, reasons: list[str], activities: list[str]
):
    """`CompactionThreshold` decides in workflow code with the window the model activity recorded, and no activity of its own.

    Past 85% of the window the compaction is an activity before the request, and under it there's none. The threshold
    is scoped to the native compaction, which compacts in place of the capability ahead of it. The replay
    runs where the model reports another window, as another release or pricing data could: it still decides with
    the recorded one, so it schedules the same activities. The first run's request has no recorded window, so it
    warns once.
    """
    with pytest.warns(UserWarning, match=_LIVE_WINDOW_WARNING):
        async with Worker(
            client,
            task_queue=TASK_QUEUE,
            workflows=[CompactionThresholdWorkflow],
            plugins=[AgentPlugin(_threshold_agent)],
        ):
            handle = await client.start_workflow(
                CompactionThresholdWorkflow.run,
                args=[input_tokens],
                id=f'{CompactionThresholdWorkflow.__name__}-{input_tokens}',
                task_queue=TASK_QUEUE,
                execution_timeout=timedelta(seconds=30),
            )
            assert await handle.result() == reasons
            recorded = await handle.fetch_history()

    assert [
        event.activity_task_scheduled_event_attributes.activity_type.name
        for event in recorded.events
        if event.HasField('activity_task_scheduled_event_attributes')
    ] == [f'agent__temporal_compaction_threshold__{activity}' for activity in activities]

    # Measured with this window, 880 tokens would be far under 85% of it.
    monkeypatch.setattr(FunctionModel, 'context_window', property(lambda self: 100_000))
    with pytest.warns(UserWarning, match=_LIVE_WINDOW_WARNING):
        await Replayer(workflows=[CompactionThresholdWorkflow], plugins=[PydanticAIPlugin()]).replay_workflow(recorded)


def _lowered_statement_history() -> list[ModelMessage]:
    """A 1000-token lowered statement, then a new instruction window, with no usage to measure by."""
    statement = InstructionDeltaPart(
        id=InstructionId(CapabilityInstructionSource(''), name='notes'),
        content='word ' * 800,
        source=CapabilitySource(capability_id=':notes', authority='user'),
    )
    return [
        ModelRequest(parts=[UserPromptPart('Hi'), statement]),
        ModelResponse(parts=[TextPart('ok')]),
        ModelRequest(parts=[UserPromptPart('Hi'), InstructionBaselinePart(instructions=[])]),
        ModelResponse(parts=[TextPart('ok')]),
    ]


class _LoweredStatementModel(_ThresholdModel):
    """The same window, for a history whose lowered statement reaches the model next to the prompt."""

    def _respond(self, messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        return ModelResponse(parts=[TextPart('done')])


_lowered_native = NativeCompaction()
_lowered_agent = Agent(
    _LoweredStatementModel(),
    name='temporal_lowered_estimate',
    capabilities=[
        CompactionThreshold(tokens=500, capability=_lowered_native),
        _lowered_native,
        TemporalDurability(activity_config=BASE_ACTIVITY_CONFIG),
    ],
)


@workflow.defn
class LoweredEstimateWorkflow:
    @workflow.run
    async def run(self, history: str) -> list[str]:
        result = await _lowered_agent.run('And now?', message_history=ModelMessagesTypeAdapter.validate_json(history))
        return [record.reason for record in result.compactions]


async def test_a_run_recorded_with_the_old_estimate_replays_without_compacting(
    client: Client, monkeypatch: pytest.MonkeyPatch
):
    """A lowered statement from an earlier window is now counted, which puts this history over the threshold.

    A run recorded before didn't count it and didn't compact, and its replay mustn't either. Answering the patch as
    code without the gate would, the replay schedules a compaction the history doesn't have.

    Not a VCR test: it pins what Temporal replays; the model is a `FunctionModel`.
    """

    async def before_the_change(self: TemporalDurability, patch_id: str) -> bool:
        return False

    monkeypatch.setattr(TemporalDurability, '_patched', before_the_change)
    async with Worker(
        client, task_queue=TASK_QUEUE, workflows=[LoweredEstimateWorkflow], plugins=[AgentPlugin(_lowered_agent)]
    ):
        handle = await client.start_workflow(
            LoweredEstimateWorkflow.run,
            args=[ModelMessagesTypeAdapter.dump_json(_lowered_statement_history()).decode()],
            id=LoweredEstimateWorkflow.__name__,
            task_queue=TASK_QUEUE,
            execution_timeout=timedelta(seconds=30),
        )
        assert await handle.result() == []
        recorded = await handle.fetch_history()
    monkeypatch.undo()

    replayer = Replayer(workflows=[LoweredEstimateWorkflow], plugins=[PydanticAIPlugin()])
    await replayer.replay_workflow(recorded)

    async def without_the_gate(self: TemporalDurability, patch_id: str) -> bool:
        return True

    monkeypatch.setattr(TemporalDurability, '_patched', without_the_gate)
    with pytest.raises(workflow.NondeterminismError):
        await replayer.replay_workflow(recorded)


async def _estimate() -> int:
    return estimate_token_count(_lowered_statement_history())


_estimating_agent = Agent(
    FunctionModel(_estimating_model_fn, model_name='m'),
    name='temporal_estimate_in_tool',
    tools=[_estimate],
    capabilities=[TemporalDurability(activity_config=BASE_ACTIVITY_CONFIG)],
)


@workflow.defn
class EstimateInToolWorkflow:
    @workflow.run
    async def run(self, prompt: str) -> str:
        result = await _estimating_agent.run(prompt)
        return result.output


async def test_the_estimate_inside_a_tool_activity_counts_as_the_current_release_does(client: Client):
    """The activity's run context carries no patch answer, and reading for one doesn't raise.

    Not a VCR test: it pins what a tool sees inside an activity; the model is a `FunctionModel`.
    """
    async with Worker(
        client, task_queue=TASK_QUEUE, workflows=[EstimateInToolWorkflow], plugins=[AgentPlugin(_estimating_agent)]
    ):
        output = await client.execute_workflow(
            EstimateInToolWorkflow.run,
            args=['Hello'],
            id=EstimateInToolWorkflow.__name__,
            task_queue=TASK_QUEUE,
            execution_timeout=timedelta(seconds=30),
        )
    assert int(output) == estimate_token_count(_lowered_statement_history()) > 500


def _answer(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
    # A request here would mean the compaction-only run continued the conversation.
    raise AssertionError('`compact_history` sends no model request')  # pragma: no cover


# Instructions give a run continuing the history something to send, which a regular run then would.
_legacy_agent = TemporalAgent(  # pyright: ignore[reportDeprecated]
    Agent(
        FunctionModel(_answer, model_name='m'),
        name='temporal_legacy_compact_history',
        instructions='Be brief.',
        capabilities=[_Summarize()],
    ),
    activity_config=BASE_ACTIVITY_CONFIG,
)


@workflow.defn
class LegacyCompactHistoryWorkflow:
    @workflow.run
    async def run(self, prompt: str) -> tuple[list[str], list[str]]:
        result = await _legacy_agent.compact_history(
            [ModelRequest(parts=[UserPromptPart(prompt)]), ModelResponse(parts=[TextPart('Hello!')])]
        )
        summaries = [p.content or '' for m in result.all_messages() for p in m.parts if isinstance(p, CompactionPart)]
        return [record.reason for record in result.compactions], summaries


async def test_temporal_agent_compact_history_runs_in_the_workflow_and_replays(client: Client):
    """`TemporalAgent.compact_history()` runs in the workflow that calls it, and a replay compacts again.

    Replay re-executes the workflow code, `compact_history()` call included, so the run is compaction-only again.
    """
    async with Worker(
        client,
        task_queue=TASK_QUEUE,
        workflows=[LegacyCompactHistoryWorkflow],
        plugins=[AgentPlugin(_legacy_agent)],
    ):
        handle = await client.start_workflow(
            LegacyCompactHistoryWorkflow.run,
            args=['Hello'],
            id=LegacyCompactHistoryWorkflow.__name__,
            task_queue=TASK_QUEUE,
            execution_timeout=timedelta(seconds=30),
        )
        assert await handle.result() == (['manual'], ['manual summary'])
        history = await handle.fetch_history()

    await Replayer(workflows=[LegacyCompactHistoryWorkflow], plugins=[PydanticAIPlugin()]).replay_workflow(history)


def _openai_text_model() -> OpenAIResponsesModel:
    """An OpenAI Responses model whose two requests, the durable one and the plain one, are answered with text."""
    output = ResponseOutputMessage(
        id='msg_1',
        content=cast(list[Content], [ResponseOutputText(text='done', type='output_text', annotations=[])]),
        role='assistant',
        status='completed',
        type='message',
    )
    client = MockOpenAIResponses.create_mock([response_message([output]), response_message([output])])
    return OpenAIResponsesModel('gpt-5.2', provider=OpenAIProvider(openai_client=client))


def _server_compacted_history() -> list[ModelMessage]:
    """A 50 KB tool result, then a response in which OpenAI compacted the conversation on its side."""
    return [
        ModelRequest(parts=[SystemPromptPart('Be brief.'), UserPromptPart('Read the log.')]),
        ModelResponse(
            parts=[ToolCallPart('read_log', {}, tool_call_id='call_1')], provider_name='openai', model_name='gpt-5.2'
        ),
        ModelRequest(parts=[ToolReturnPart('read_log', 'x' * 50_000, tool_call_id='call_1')]),
        ModelResponse(
            parts=[
                CompactionPart(
                    id='cmp_1', provider_name='openai', provider_details={'encrypted_content': 'gAAAAB-enc'}
                ),
                TextPart('The log is fine.'),
            ],
            provider_name='openai',
            model_name='gpt-5.2',
        ),
    ]


_server_compaction_model = _openai_text_model()
_server_compaction_agent = Agent(
    _server_compaction_model,
    name='temporal_server_compaction',
    capabilities=[TemporalDurability(activity_config=BASE_ACTIVITY_CONFIG)],
)
_legacy_server_compaction_model = _openai_text_model()
_legacy_server_compaction_agent = TemporalAgent(  # pyright: ignore[reportDeprecated]
    Agent(_legacy_server_compaction_model, name='temporal_legacy_server_compaction'),
    activity_config=BASE_ACTIVITY_CONFIG,
)


@workflow.defn
class ServerCompactionWorkflow:
    @workflow.run
    async def run(self, history: str) -> str:
        result = await _server_compaction_agent.run(
            'And now?', message_history=ModelMessagesTypeAdapter.validate_json(history)
        )
        return result.all_messages_json().decode()


@workflow.defn
class LegacyServerCompactionWorkflow:
    @workflow.run
    async def run(self, history: str) -> str:
        result = await _legacy_server_compaction_agent.run(
            'And now?', message_history=ModelMessagesTypeAdapter.validate_json(history)
        )
        return result.all_messages_json().decode()


@pytest.mark.parametrize('legacy', [False, True], ids=['durability', 'temporal_agent'])
async def test_server_compaction_drops_earlier_history_from_the_model_activity(
    allow_model_requests: None, client: Client, legacy: bool
):
    """The model activity's input leaves out the history before a server-side `CompactionPart`.

    Only the adapter dropped it before, inside the activity, so the activity input carried it, and kept growing
    with it. The request the activity sends is the one a run outside Temporal sends with the whole history, and the
    run's own messages keep all of it.
    """
    agent, model, workflow_class, name = (
        (
            _legacy_server_compaction_agent,
            _legacy_server_compaction_model,
            LegacyServerCompactionWorkflow,
            'temporal_legacy_server_compaction',
        )
        if legacy
        else (
            _server_compaction_agent,
            _server_compaction_model,
            ServerCompactionWorkflow,
            'temporal_server_compaction',
        )
    )
    history = _server_compacted_history()
    async with Worker(client, task_queue=TASK_QUEUE, workflows=[workflow_class], plugins=[AgentPlugin(agent)]):
        handle = await client.start_workflow(
            workflow_class.run,
            args=[ModelMessagesTypeAdapter.dump_json(history).decode()],
            id=workflow_class.__name__,
            task_queue=TASK_QUEUE,
            execution_timeout=timedelta(seconds=30),
        )
        messages = ModelMessagesTypeAdapter.validate_json(await handle.result())
        recorded = await handle.fetch_history()
    # The run keeps the whole history.
    assert messages[: len(history)] == history

    [payload] = [
        event.activity_task_scheduled_event_attributes.input.payloads[0].data
        for event in recorded.events
        if event.HasField('activity_task_scheduled_event_attributes')
        and event.activity_task_scheduled_event_attributes.activity_type.name == f'agent__{name}__model_request'
    ]
    sent = ModelMessagesTypeAdapter.validate_python(json.loads(payload)['messages'])
    # The standing prompt, then everything from the compaction part on: no tool call or 50 KB result.
    assert [type(message) for message in sent] == [ModelRequest, ModelResponse, ModelRequest]
    assert sent[0].parts == [history[0].parts[0]]
    assert sent[1].parts == history[3].parts
    whole = len(ModelMessagesTypeAdapter.dump_json(messages[: len(history) + 1]))
    assert len(payload) < 5_000 < 50_000 < whole

    # Outside Temporal, the same history gives the same request.
    await agent.run('And now?', message_history=history)
    durable_request, plain_request = get_mock_responses_kwargs(model.client)
    assert durable_request == plain_request


def test_temporal_model_keeps_the_history_for_an_unregistered_model_id():
    """A model ID the activity builds a model for has no model in the workflow to ask, so nothing is dropped."""
    model = TemporalModel(
        _openai_text_model(), activity_name_prefix='trim', activity_config=BASE_ACTIVITY_CONFIG, deps_type=type(None)
    )
    history = _server_compacted_history()
    assert model._durable_unit_messages(history, None) is not history  # pyright: ignore[reportPrivateUsage]
    with model.using_model('openai-responses:gpt-5.2'):
        assert model._durable_unit_messages(history, None) is history  # pyright: ignore[reportPrivateUsage]
