"""`NativeCompaction`, requesting compaction from a run, and the generic compaction profile flags.

These run `Agent`s on `FunctionModel`s that compact with a stand-in for a provider's `compact_messages`: what's under
test is how `NativeCompaction` maps a `CompactionRequest` onto the model and back, and how a run's handles and
`compact=` request compaction. The provider calls themselves are recorded in `tests/models/test_native_compaction.py`.
"""

from __future__ import annotations

from collections.abc import AsyncIterator
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Any

import pytest

from pydantic_ai import (
    Agent,
    AgentRunResultEvent,
    CompactionEndEvent,
    CompactionPart,
    CompactionRecord,
    CompactionStartEvent,
    CompactionSurvival,
    FunctionToolCallEvent,
    ModelMessage,
    ModelRequest,
    ModelResponse,
    RunContext,
    SystemPromptPart,
    TextPart,
    ToolCallPart,
    ToolReturnPart,
    UserPromptPart,
)
from pydantic_ai.agent import AbstractAgent, AgentRunResult, CompactionOptions, WrapperAgent
from pydantic_ai.capabilities import (
    AbstractCapability,
    CompactionModelRequest,
    CompactionRequest,
    CompactionResult,
    ModelFallback,
    NativeCompaction,
    WrapRunHandler,
    on_event,
)
from pydantic_ai.exceptions import ModelAPIError, UnexpectedModelBehavior, UserError
from pydantic_ai.messages import (
    CapabilityInstructionSource,
    DataCapabilityPart,
    InstructionBaselinePart,
    InstructionDeltaPart,
    InstructionId,
    OperatorSource,
)
from pydantic_ai.models import ModelRequestContext, ModelRequestParameters
from pydantic_ai.models.fallback import FallbackModel
from pydantic_ai.models.function import AgentInfo, DeltaToolCall, DeltaToolCalls, FunctionModel
from pydantic_ai.profiles import CompactionInstructionsMode, ModelProfile
from pydantic_ai.usage import RequestUsage, RunUsage

from ._inline_snapshot import snapshot
from .conftest import IsDatetime

COMPACTION_USAGE = RequestUsage(input_tokens=1000, output_tokens=50)
TIMESTAMP = datetime(2026, 1, 1, tzinfo=UTC)


class CompactingModel(FunctionModel):
    """A `FunctionModel` that compacts on demand, like a provider's `compact_messages`, recording what it was asked."""

    def __init__(
        self,
        model_name: str,
        *,
        supports: bool = True,
        instructions: CompactionInstructionsMode | None = 'replaces_prompt',
        fails: bool = False,
        parts: list[TextPart] | None = None,
    ) -> None:
        super().__init__(
            self._respond,
            stream_function=self._stream,
            model_name=model_name,
            profile=ModelProfile(supports_compaction_on_demand=supports, compaction_instructions=instructions),
        )
        self.fails = fails
        self.parts = parts
        self.compacted: list[tuple[list[ModelMessage], str | None]] = []
        self.seen: list[list[ModelMessage]] = []

    def _respond(self, messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        self.seen.append(messages)
        return ModelResponse(parts=[TextPart(f'answered by {self.model_name}')])

    async def _stream(self, messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[str]:
        self.seen.append(messages)
        yield f'answered by {self.model_name}'

    async def compact_messages(
        self, request_context: ModelRequestContext, *, instructions: str | None = None
    ) -> ModelResponse:
        if any(
            isinstance(part, InstructionDeltaPart | InstructionBaselinePart)
            for message in request_context.messages
            for part in message.parts
        ):
            # Like the provider adapters, which can only send a history `prepare_messages` rendered.
            raise UserError('Instruction state must be rendered by `prepare_messages` before compacting.')
        self.compacted.append((list(request_context.messages), instructions))
        if self.fails:
            raise ModelAPIError(model_name=self.model_name, message='compaction rate limited')
        parts = self.parts if self.parts is not None else [CompactionPart(content=f'summary by {self.model_name}')]
        return ModelResponse(parts=[*parts], usage=COMPACTION_USAGE, model_name=self.model_name, timestamp=TIMESTAMP)


@dataclass
class RequestOnce(AbstractCapability[Any]):
    """Requests compaction for the run's first request."""

    focus: str | None = None

    async def before_run(self, ctx: RunContext[Any]) -> None:
        ctx.request_compaction(reason='threshold', focus=self.focus)


@dataclass
class Summarize(AbstractCapability[Any]):
    """The next capability in the chain: compacts any request into a summary of its own."""

    calls: list[CompactionRequest] = field(default_factory=list[CompactionRequest])

    async def compact_history(self, ctx: RunContext[Any], request: CompactionRequest) -> CompactionResult | None:
        self.calls.append(request)
        part = CompactionPart(content='summarized')
        return CompactionResult(
            messages=[ModelRequest(parts=[part]), request.messages[-1]], part=part, handler='summarize'
        )


@dataclass
class RecordEvents(AbstractCapability[Any]):
    events: list[CompactionStartEvent | CompactionEndEvent] = field(
        default_factory=list[CompactionStartEvent | CompactionEndEvent]
    )

    @on_event(CompactionStartEvent, CompactionEndEvent)
    async def _record(self, ctx: RunContext[Any], event: CompactionStartEvent | CompactionEndEvent) -> None:
        self.events.append(event)


def history() -> list[ModelMessage]:
    return [
        ModelRequest(parts=[UserPromptPart('My name is Bob.', timestamp=TIMESTAMP)], timestamp=TIMESTAMP),
        ModelResponse(parts=[TextPart('Hi Bob!')], timestamp=TIMESTAMP),
    ]


async def test_native_compaction_compacts_with_the_model_and_keeps_the_turn():
    """The model compacts everything before the request being answered, which follows its compaction response."""
    model = CompactingModel('primary')
    agent = Agent(model, capabilities=[RequestOnce(), NativeCompaction()])
    result = await agent.run('What is my name?', message_history=history())

    assert model.compacted == [(history(), None)]
    assert result.all_messages() == snapshot(
        [
            ModelResponse(
                parts=[CompactionPart(content='summary by primary')],
                usage=RequestUsage(input_tokens=1000, output_tokens=50),
                model_name='primary',
                timestamp=IsDatetime(),
                metadata={'__pydantic_ai__': {'context_input_tokens': 0}},
            ),
            ModelRequest(
                parts=[UserPromptPart(content='What is my name?', timestamp=IsDatetime())],
                timestamp=IsDatetime(),
                run_id=result.run_id,
                conversation_id=result.conversation_id,
            ),
            ModelResponse(
                parts=[TextPart(content='answered by primary')],
                usage=RequestUsage(input_tokens=54, output_tokens=3),
                model_name='primary',
                model_id='function:primary',
                timestamp=IsDatetime(),
                run_id=result.run_id,
                conversation_id=result.conversation_id,
            ),
        ]
    )
    [record] = result.compactions
    assert (record.handler, record.model_name, record.messages_before, record.messages_after, record.kept_from) == (
        'native',
        'primary',
        3,
        2,
        1,
    )
    assert result.usage.input_tokens == 1054


async def test_native_compaction_keeps_the_standing_system_prompt():
    """The application's system prompt keeps opening the history, so it's still sent, through a second compaction too."""
    model = CompactingModel('primary')
    agent = Agent(model, system_prompt='You are a pirate.', capabilities=[NativeCompaction()])

    first = await agent.run('My name is Bob.')
    second = await agent.run('What is my name?', message_history=first.all_messages(), compact=True)
    third = await agent.run('And now?', message_history=second.all_messages(), compact=True)

    for result in (second, third):
        opening = result.all_messages()[0]
        assert isinstance(opening, ModelRequest)
        [system_prompt] = opening.parts
        assert isinstance(system_prompt, SystemPromptPart) and system_prompt.content == 'You are a pirate.'
        [record] = result.compactions
        assert record.kept_from == 2
        # The provider's compaction is the first part of the response after the standing system prompt.
        assert (record.part_message_index, record.part_index) == (1, 0)
        holder = result.all_messages()[record.part_message_index]
        assert isinstance(holder, ModelResponse) and holder.parts[record.part_index] is record.part
    # The request sent after each compaction still opens with the system prompt, ahead of the provider's compaction.
    for sent in model.seen[1:]:
        opening = sent[0]
        assert isinstance(opening, ModelRequest) and isinstance(opening.parts[0], SystemPromptPart)
        assert isinstance(sent[1], ModelResponse) and isinstance(sent[1].parts[0], CompactionPart)
    # The second compaction was given the system prompt to keep again.
    compacted_second, _ = model.compacted[1]
    assert isinstance(compacted_second[0], ModelRequest) and isinstance(compacted_second[0].parts[0], SystemPromptPart)


async def test_native_compaction_keeps_a_tool_call_with_its_result():
    """A tool result can't be sent without its call, so the response that made the call is kept too."""
    model = CompactingModel('primary')
    calls = 0

    def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        nonlocal calls
        calls += 1
        if calls == 1:
            return ModelResponse(parts=[ToolCallPart('compact_now', {}, tool_call_id='call')])
        return ModelResponse(parts=[TextPart('done')])

    model.function = respond
    agent = Agent(model, capabilities=[NativeCompaction()])

    @agent.tool
    def compact_now(ctx: RunContext[Any]) -> str:
        ctx.request_compaction()
        return 'compacting'

    result = await agent.run('Compact, please.', message_history=history())

    # Everything before the response with the call: the history and the request that asked for it.
    [(compacted, _)] = model.compacted
    assert compacted[:2] == history()
    assert [part.content for part in compacted[2].parts if isinstance(part, UserPromptPart)] == ['Compact, please.']
    messages = result.all_messages()
    assert [type(message).__name__ for message in messages] == [
        'ModelResponse',
        'ModelResponse',
        'ModelRequest',
        'ModelResponse',
    ]
    assert isinstance(messages[0].parts[0], CompactionPart)
    assert messages[1].parts == [ToolCallPart('compact_now', {}, tool_call_id='call')]
    assert isinstance(messages[2].parts[0], ToolReturnPart)
    assert result.compactions[0].kept_from == 1


async def test_native_compaction_keeps_the_system_prompt_when_a_tool_compacts_the_first_turn():
    """Compacting on a run's first turn, where only its opening request precedes the tool call, keeps the system prompt."""
    model = CompactingModel('primary')
    calls = 0

    def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        nonlocal calls
        calls += 1
        if calls == 1:
            return ModelResponse(parts=[ToolCallPart('compact_now', {}, tool_call_id='call')])
        return ModelResponse(parts=[TextPart('done')])

    model.function = respond
    agent = Agent(model, system_prompt='You are a pirate.', capabilities=[NativeCompaction()])

    @agent.tool
    def compact_now(ctx: RunContext[Any]) -> str:
        ctx.request_compaction()
        return 'compacting'

    result = await agent.run('Compact, please.')

    [(compacted, _)] = model.compacted
    [opening_request] = compacted
    assert isinstance(opening_request, ModelRequest)
    messages = result.all_messages()
    assert [type(message).__name__ for message in messages] == [
        'ModelRequest',
        'ModelResponse',
        'ModelResponse',
        'ModelRequest',
        'ModelResponse',
    ]
    [system_prompt] = messages[0].parts
    assert isinstance(system_prompt, SystemPromptPart) and system_prompt.content == 'You are a pirate.'
    assert isinstance(messages[1].parts[0], CompactionPart)
    assert messages[2].parts == [ToolCallPart('compact_now', {}, tool_call_id='call')]
    assert result.compactions[0].kept_from == 2


async def test_native_compaction_leaves_out_a_request_scoped_prompt_the_tool_call_answered():
    """Compacting after a tool call, the request the call answered leaves out its request-scoped prompt.

    On a model that can't clear a request-scoped system prompt itself, the conversation's own request leaves it out,
    and the history the model compacts did too, rather than sending it as a reminder at its end.
    Not a VCR test: what's under test is the history handed to `compact_messages`, which a stand-in records exactly.
    """
    model = CompactingModel('primary')
    assert not model.profile.get('supports_request_scoped_system_prompts', False)
    asked = ModelRequest(
        parts=[
            UserPromptPart('Look it up.', timestamp=TIMESTAMP),
            SystemPromptPart('Answer in one word.', scope='request', timestamp=TIMESTAMP),
        ],
        timestamp=TIMESTAMP,
    )
    turn = [
        ModelResponse(parts=[ToolCallPart('look_up', {}, tool_call_id='call')], timestamp=TIMESTAMP),
        ModelRequest(
            parts=[ToolReturnPart('look_up', 'Bob', tool_call_id='call', timestamp=TIMESTAMP)], timestamp=TIMESTAMP
        ),
    ]
    request = CompactionRequest(
        reason='threshold',
        messages=[*history(), asked, *turn],
        conversation_request=CompactionModelRequest(model=model, settings=None, parameters=ModelRequestParameters()),
    )

    ctx = RunContext[None](deps=None, model=model, usage=RunUsage())

    result = await NativeCompaction().compact_history(ctx, request)

    [(compacted, _)] = model.compacted
    assert compacted[:2] == history()
    assert [type(message).__name__ for message in compacted] == ['ModelRequest', 'ModelResponse', 'ModelRequest']
    assert compacted[2].parts == [UserPromptPart('Look it up.', timestamp=TIMESTAMP)]
    assert result is not None and result.messages[-2:] == turn


async def test_native_compaction_sends_the_history_as_prepare_messages_renders_it():
    """Instruction state in the stored history is rendered before the model compacts it, as for any request.

    Sent as stored, the adapter rejected it with a `UserError`, failing every request once compaction triggered.
    Not a VCR test: what's under test is the history handed to `compact_messages`, which a stand-in records exactly.
    """
    model = CompactingModel('primary')
    delta = InstructionDeltaPart(id=InstructionId(CapabilityInstructionSource('clock')), content='It is noon.')
    stored = [
        ModelRequest(parts=[UserPromptPart('My name is Bob.', timestamp=TIMESTAMP), delta], timestamp=TIMESTAMP),
        ModelResponse(parts=[TextPart('Hi Bob!')], timestamp=TIMESTAMP),
    ]
    # Sent as stored, the model rejects it, as the adapters do.
    unrendered = ModelRequestContext(
        model=model, messages=stored, model_settings=None, model_request_parameters=ModelRequestParameters()
    )
    with pytest.raises(UserError):
        await model.compact_messages(unrendered)
    agent = Agent(model, capabilities=[RequestOnce(), NativeCompaction()])
    result = await agent.run('What is my name?', message_history=stored)

    [(compacted, _)] = model.compacted
    assert compacted == snapshot(
        [
            ModelRequest(
                parts=[
                    UserPromptPart(content='My name is Bob.', timestamp=IsDatetime()),
                    UserPromptPart(
                        content="""\
<system><pyai:context id="capability:clock">
It is noon.
</pyai:context></system>\
""",
                        timestamp=IsDatetime(),
                    ),
                ],
                timestamp=IsDatetime(),
            ),
            ModelResponse(parts=[TextPart(content='Hi Bob!')], timestamp=IsDatetime()),
        ]
    )
    assert result.output == 'answered by primary'


async def test_native_compaction_leaves_an_unsupported_model_to_the_next_capability():
    model = CompactingModel('primary', supports=False)
    summarize = Summarize()
    agent = Agent(model, capabilities=[RequestOnce(), NativeCompaction(), summarize])
    result = await agent.run('hi', message_history=history())

    assert model.compacted == []
    assert len(summarize.calls) == 1
    assert result.compactions[0].handler == 'summarize'


async def test_native_compaction_leaves_a_fallback_model_to_the_next_capability():
    """A `FallbackModel` has no profile of its own, so which of its models would compact isn't known."""
    model = CompactingModel('primary')
    summarize = Summarize()
    agent = Agent(FallbackModel(model), capabilities=[RequestOnce(), NativeCompaction(), summarize])
    await agent.run('hi', message_history=history())

    assert model.compacted == []
    assert len(summarize.calls) == 1


async def test_native_compaction_has_nothing_to_compact_before_the_first_request():
    model = CompactingModel('primary')
    summarize = Summarize()
    agent = Agent(model, capabilities=[RequestOnce(), NativeCompaction(), summarize])
    await agent.run('hi')

    assert model.compacted == []
    assert len(summarize.calls) == 1


@pytest.mark.parametrize(
    ('instructions', 'focus_as_system_prompt', 'sent'),
    [
        pytest.param('replaces_prompt', False, 'the name', id='replaces-prompt'),
        pytest.param('system_prompt', False, None, id='system-prompt-declines'),
        pytest.param('system_prompt', True, 'the name', id='system-prompt-sent'),
        pytest.param(None, True, None, id='no-instructions-declines'),
    ],
)
async def test_native_compaction_maps_the_focus(
    instructions: CompactionInstructionsMode | None, focus_as_system_prompt: bool, sent: str | None
):
    """A focus goes to a model that wraps it in its summarization prompt; one that would lose the cache declines.

    Declining leaves the focused request to the next capability, which can keep the cache, unless
    `focus_as_system_prompt` accepts the cost.
    """
    model = CompactingModel('primary', instructions=instructions)
    summarize = Summarize()
    agent = Agent(
        model,
        capabilities=[
            RequestOnce(focus=' the name '),
            NativeCompaction(focus_as_system_prompt=focus_as_system_prompt),
            summarize,
        ],
    )
    await agent.run('hi', message_history=history())

    if sent is None:
        assert model.compacted == []
        assert summarize.calls[0].focus == ' the name '
    else:
        assert model.compacted == [(history(), sent)]
        assert summarize.calls == []


async def test_native_compaction_ignores_a_blank_focus():
    model = CompactingModel('primary', instructions='system_prompt')
    agent = Agent(model, capabilities=[RequestOnce(focus='  '), NativeCompaction()])
    await agent.run('hi', message_history=history())

    assert model.compacted == [(history(), None)]


async def test_native_compaction_compacts_for_the_fallback_candidate_not_the_step_model():
    """Under `ModelFallback`, the compaction is for the candidate serving the attempt, not `ctx.model`.

    The primary's compaction call is rate limited, which fails its attempt, so the fallback compacts for itself.
    """
    primary = CompactingModel('primary', fails=True)
    fallback = CompactingModel('fallback')
    step_models: list[str] = []

    @dataclass
    class StepModel(AbstractCapability[Any]):
        async def compact_history(self, ctx: RunContext[Any], request: CompactionRequest) -> CompactionResult | None:
            step_model = ctx.model
            assert isinstance(step_model, CompactingModel)
            step_models.append(f'{step_model.model_name} for {request.conversation_request.model.model_name}')
            return None

    agent = Agent(primary, capabilities=[RequestOnce(), StepModel(), NativeCompaction(), ModelFallback(fallback)])
    result = await agent.run('hi', message_history=history())

    assert step_models == ['primary for primary', 'primary for fallback']
    assert [messages for messages, _ in primary.compacted] == [history()]
    assert [messages for messages, _ in fallback.compacted] == [history()]
    assert primary.seen == []
    assert result.compactions[0].model_name == 'fallback'
    assert result.output == 'answered by fallback'


async def test_native_compaction_without_a_compaction_part():
    model = CompactingModel('primary', parts=[TextPart('not a summary')])
    agent = Agent(model, capabilities=[RequestOnce(), NativeCompaction()])
    with pytest.raises(UnexpectedModelBehavior, match="'primary' returned no compaction part"):
        await agent.run('hi', message_history=history())


def tool_then_text(model: CompactingModel) -> None:
    """Make `model` call a tool on its first request and answer on its second."""

    def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        model.seen.append(messages)
        if len(model.seen) == 1:
            return ModelResponse(parts=[ToolCallPart('look_up', {}, tool_call_id='call')])
        return ModelResponse(parts=[TextPart('done')])

    async def stream(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[str | DeltaToolCalls]:
        model.seen.append(messages)
        if len(model.seen) == 1:
            yield {0: DeltaToolCall(name='look_up', json_args='{}', tool_call_id='call')}
        else:
            yield 'done'

    model.function = respond
    model.stream_function = stream


def look_up() -> str:
    return 'Bob'


async def test_run_compact_with_a_focus_reaches_the_handler():
    """`compact=` compacts before the run's first request, with the focus the options carry."""
    model = CompactingModel('primary')
    events = RecordEvents()
    agent = Agent(model, capabilities=[events, NativeCompaction()])

    result = await agent.run('What is my name?', message_history=history(), compact={'focus': 'the name'})

    assert model.compacted == [(history(), 'the name')]
    [record] = result.compactions
    assert (record.reason, record.handler, record.messages_before, record.kept_from) == ('manual', 'native', 3, 1)
    assert record.summarized == history()
    start, end = events.events
    assert isinstance(start, CompactionStartEvent) and isinstance(end, CompactionEndEvent)
    assert (start.reason, start.focus) == ('manual', 'the name')
    # The first request was answered from the compacted history.
    [first_request] = model.seen
    assert isinstance(first_request[0], ModelResponse)
    assert isinstance(first_request[0].parts[0], CompactionPart)
    assert result.output == 'answered by primary'


@pytest.mark.parametrize(
    ('compact', 'reason'),
    [
        pytest.param(True, 'manual', id='true'),
        pytest.param({}, 'manual', id='empty'),
        pytest.param({'reason': 'threshold'}, 'threshold', id='reason'),
    ],
)
async def test_run_compact_with_a_function_handler(compact: bool | CompactionOptions, reason: str):
    summarize = Summarize()
    agent = Agent(CompactingModel('primary', supports=False), capabilities=[summarize])

    result = await agent.run('hi', message_history=history(), compact=compact)

    [request] = summarize.calls
    assert (request.reason, request.focus) == (reason, None)
    assert [record.reason for record in result.compactions] == [reason]


async def test_run_compact_focus_survives_an_automatic_request():
    """A `/compact <focus>` passed as `compact=` isn't dropped by a capability's automatic request for the same request."""

    @dataclass
    class OnCacheExpiry(AbstractCapability[Any]):
        async def before_model_request(
            self, ctx: RunContext[Any], request_context: ModelRequestContext
        ) -> ModelRequestContext:
            ctx.request_compaction(reason='cache_expiry')
            return request_context

    summarize = Summarize()
    agent = Agent(CompactingModel('primary', supports=False), capabilities=[OnCacheExpiry(), summarize])

    result = await agent.run('hi', message_history=history(), compact={'focus': 'the name'})

    [request] = summarize.calls
    assert (request.reason, request.focus) == ('manual', 'the name')
    assert [record.reason for record in result.compactions] == ['manual']


async def test_run_without_compact_does_not_compact():
    summarize = Summarize()
    agent = Agent(CompactingModel('primary', supports=False), capabilities=[summarize])

    result = await agent.run('hi', message_history=history(), compact=False)

    assert summarize.calls == []
    assert result.compactions == []


async def test_run_compact_runs_the_full_lifecycle():
    """The compacting run is a run like any other: `after_run` gets its result, with the compaction on it."""
    calls: list[str] = []

    @dataclass
    class Lifecycle(AbstractCapability[Any]):
        async def before_run(self, ctx: RunContext[Any]) -> None:
            calls.append('before_run')

        async def wrap_run(self, ctx: RunContext[Any], *, handler: WrapRunHandler) -> AgentRunResult[Any]:
            calls.append('wrap_run')
            return await handler()

        async def after_run(self, ctx: RunContext[Any], *, result: AgentRunResult[Any]) -> AgentRunResult[Any]:
            calls.append(f'after_run with {[record.handler for record in result.compactions]}')
            return result

    agent = Agent(CompactingModel('primary'), capabilities=[Lifecycle(), NativeCompaction()])
    result = await agent.run('hi', message_history=history(), compact=True)

    assert calls == ['wrap_run', 'before_run', "after_run with ['native']"]
    assert len(result.compactions) == 1


async def _run_with_compact(agent: AbstractAgent[None, str], method: str) -> list[CompactionRecord]:
    """Run `agent` on `history()` with `compact=True` through the async run method `method`, returning its compactions."""
    if method == 'run_stream':
        async with agent.run_stream('hi', message_history=history(), compact=True) as stream:
            await stream.get_output()
        return stream.compactions
    if method == 'run_stream_events':
        async with agent.run_stream_events('hi', message_history=history(), compact=True) as events:
            [*_, final] = [event async for event in events]
        assert isinstance(final, AgentRunResultEvent)
        return final.result.compactions
    async with agent.iter('hi', message_history=history(), compact=True) as agent_run:
        async for _ in agent_run:
            pass
    assert agent_run.result is not None
    return agent_run.result.compactions


@pytest.mark.parametrize('method', ['run_stream', 'run_stream_events', 'iter'])
@pytest.mark.parametrize('wrapped', [False, True], ids=['agent', 'wrapper-agent'])
async def test_run_methods_compact(method: str, wrapped: bool):
    """Every run method, on an `Agent` and a `WrapperAgent`, compacts once before the first request with `compact=`."""
    model = CompactingModel('primary')
    agent: AbstractAgent[None, str] = Agent(model, capabilities=[NativeCompaction()])
    if wrapped:
        agent = WrapperAgent(agent)

    compactions = await _run_with_compact(agent, method)

    assert model.compacted == [(history(), None)]
    assert [record.handler for record in compactions] == ['native']


@pytest.mark.parametrize('method', ['run_sync', 'run_stream_sync'])
@pytest.mark.parametrize('wrapped', [False, True], ids=['agent', 'wrapper-agent'])
def test_sync_run_methods_compact(method: str, wrapped: bool):
    """The sync run methods, on an `Agent` and a `WrapperAgent`, compact once before the first request with `compact=`."""
    model = CompactingModel('primary')
    agent: AbstractAgent[None, str] = Agent(model, capabilities=[NativeCompaction()])
    if wrapped:
        agent = WrapperAgent(agent)

    if method == 'run_sync':
        compactions = agent.run_sync('hi', message_history=history(), compact=True).compactions
    else:
        result = agent.run_stream_sync('hi', message_history=history(), compact=True)
        result.get_output()
        compactions = result.compactions

    assert model.compacted == [(history(), None)]
    assert [record.handler for record in compactions] == ['native']


async def test_agent_run_request_compaction_mid_run():
    """`AgentRun.request_compaction()` between steps of an `iter()` loop compacts before the next request."""
    model = CompactingModel('primary')
    tool_then_text(model)
    agent = Agent(model, capabilities=[NativeCompaction()], tools=[look_up])

    async with agent.iter('What is my name?', message_history=history()) as agent_run:
        async for node in agent_run:
            if Agent.is_call_tools_node(node):
                agent_run.request_compaction(reason='threshold', focus='the name')

    # The tool call's response and its result are kept; everything before them is compacted.
    [(compacted, focus)] = model.compacted
    assert focus == 'the name'
    assert compacted[:2] == history()
    assert [part.content for part in compacted[2].parts if isinstance(part, UserPromptPart)] == ['What is my name?']
    assert agent_run.result is not None
    [record] = agent_run.result.compactions
    assert (record.reason, record.handler) == ('threshold', 'native')
    second_request = model.seen[1]
    assert isinstance(second_request[0].parts[0], CompactionPart)
    assert second_request[1].parts == [ToolCallPart('look_up', {}, tool_call_id='call')]

    with pytest.raises(UserError, match='The run has ended'):
        agent_run.request_compaction()


async def test_run_stream_events_request_compaction():
    """The `run_stream_events()` iterator requests compaction once started, like `AgentRun`."""
    model = CompactingModel('primary')
    tool_then_text(model)
    agent = Agent(model, capabilities=[NativeCompaction()], tools=[look_up])

    async with agent.run_stream_events('What is my name?', message_history=history()) as events:
        with pytest.raises(UserError):
            events.request_compaction()
        async for event in events:
            if isinstance(event, FunctionToolCallEvent):
                events.request_compaction(focus='the name')

    assert [focus for _, focus in model.compacted] == ['the name']
    assert events.result is not None
    assert len(events.result.compactions) == 1


@dataclass(kw_only=True)
class SessionPart(
    DataCapabilityPart[str],
    namespace='test_native_compaction',
    tag='session',
    compaction_survival=CompactionSurvival(keep_latest_by=()),
):
    pass


async def test_native_compaction_keeps_the_latest_part_that_must_survive():
    """A provider's compaction drops the whole history it was given; the latest surviving part is added after it."""
    model = CompactingModel('primary')
    agent = Agent(model, capabilities=[RequestOnce(), NativeCompaction()])
    earlier = SessionPart(content='state v1', source=OperatorSource())
    latest = SessionPart(content='state v2', source=OperatorSource())
    history: list[ModelMessage] = [
        ModelRequest(parts=[UserPromptPart('My name is Bob.', timestamp=TIMESTAMP), earlier], timestamp=TIMESTAMP),
        ModelResponse(parts=[TextPart('Hi Bob!')], timestamp=TIMESTAMP),
        ModelRequest(parts=[latest], timestamp=TIMESTAMP),
        ModelResponse(parts=[TextPart('Noted.')], timestamp=TIMESTAMP),
    ]
    result = await agent.run('What is my name?', message_history=history)

    messages = result.all_messages()
    assert [[type(part).__name__ for part in message.parts] for message in messages] == snapshot(
        [['CompactionPart'], ['SessionPart'], ['UserPromptPart'], ['TextPart']]
    )
    assert messages[1].parts[0] is latest
    # Sent to the model after the compaction response, rendered.
    [seen] = model.seen
    assert 'state v2' in repr(seen) and 'state v1' not in repr(seen)
    [record] = result.compactions
    assert (record.messages_before, record.messages_after, record.kept_from) == (5, 3, 2)


async def test_keeps_active_tool_turn_when_asap_message_is_enqueued():
    """A request trailing the active one doesn't move the kept turn off the tool call whose result it sends."""
    model = CompactingModel('primary')
    agent = Agent(model, capabilities=[RequestOnce(), NativeCompaction()])
    messages = [
        *history()[:2],
        ModelResponse(parts=[ToolCallPart('look_up', {}, tool_call_id='call')], timestamp=TIMESTAMP),
        ModelRequest(
            parts=[ToolReturnPart('look_up', 'Bob', tool_call_id='call', timestamp=TIMESTAMP)], timestamp=TIMESTAMP
        ),
        ModelRequest(parts=[UserPromptPart('enqueued before this request')], timestamp=TIMESTAMP),
    ]

    result = await agent.run('What is my name?', message_history=messages)

    # Only the completed turn before the tool call is summarized; the tool call, its result and the trailing enqueued
    # request all survive after the compaction part.
    assert model.compacted == [(history()[:1], None)]
    [record] = result.compactions
    assert record.kept_from == 1
    compacted_after = result.all_messages()
    assert isinstance(compacted_after[0], ModelResponse) and isinstance(compacted_after[0].parts[0], CompactionPart)
    kept = [part for message in compacted_after[1:] for part in message.parts]
    assert any(isinstance(part, ToolCallPart) and part.tool_call_id == 'call' for part in kept)
    assert any(isinstance(part, ToolReturnPart) and part.content == 'Bob' for part in kept)
    assert any(isinstance(part, UserPromptPart) and part.content == 'enqueued before this request' for part in kept)


async def test_no_compaction_on_opening_turn_with_trailing_enqueued_request():
    """Enqueued content trailing the opening request leaves nothing before the turn to compact."""
    model = CompactingModel('primary')
    agent = Agent(model, capabilities=[RequestOnce(), NativeCompaction()])

    result = await agent.run(
        'hi',
        message_history=[ModelRequest(parts=[UserPromptPart('enqueued request')], timestamp=TIMESTAMP)],
    )

    assert model.compacted == []
    assert result.compactions == []
