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
    FunctionToolCallEvent,
    ModelMessage,
    ModelRequest,
    ModelResponse,
    ModelResponsePart,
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
    CompactionRequest,
    CompactionResult,
    ModelFallback,
    NativeCompaction,
    WrapRunHandler,
    on_event,
)
from pydantic_ai.exceptions import ModelAPIError, ModelHTTPError, UnexpectedModelBehavior, UserError
from pydantic_ai.models import ModelRequestContext
from pydantic_ai.models.fallback import FallbackModel
from pydantic_ai.models.function import AgentInfo, DeltaToolCall, DeltaToolCalls, FunctionModel
from pydantic_ai.profiles import CompactionInstructionsMode, ModelProfile
from pydantic_ai.usage import RequestUsage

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
        parts: list[ModelResponsePart] | None = None,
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
    """The model compacts everything before the request being answered, and its compaction response goes in ahead of it.

    The history keeps the messages it compacted: the response is a marker, from which the model's own provider sends.
    """
    model = CompactingModel('primary')
    agent = Agent(model, capabilities=[RequestOnce(), NativeCompaction()])
    result = await agent.run('What is my name?', message_history=history())

    assert model.compacted == [(history(), None)]
    assert result.all_messages() == snapshot(
        [
            ModelRequest(
                parts=[UserPromptPart(content='My name is Bob.', timestamp=IsDatetime())], timestamp=IsDatetime()
            ),
            ModelResponse(parts=[TextPart(content='Hi Bob!')], timestamp=IsDatetime()),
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
                usage=RequestUsage(input_tokens=59, output_tokens=5),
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
        4,
        3,
    )
    assert (record.part_message_index, record.part_index) == (2, 0)
    assert record.summarized == history()


async def test_native_compaction_keeps_the_standing_system_prompt():
    """The application's system prompt keeps opening the history, so it's still sent, through a second compaction too."""
    model = CompactingModel('primary')
    agent = Agent(model, system_prompt='You are a pirate.', capabilities=[NativeCompaction()])

    first = await agent.run('My name is Bob.')
    second = await agent.run('What is my name?', message_history=first.all_messages(), compact=True)
    third = await agent.run('And now?', message_history=second.all_messages(), compact=True)

    for result, marker in ((second, 2), (third, 5)):
        opening = result.all_messages()[0]
        assert isinstance(opening, ModelRequest)
        system_prompt = opening.parts[0]
        assert isinstance(system_prompt, SystemPromptPart) and system_prompt.content == 'You are a pirate.'
        [record] = result.compactions
        assert record.kept_from == marker + 1
        # The provider's compaction goes in right before the request being answered, keeping what it compacted.
        assert (record.part_message_index, record.part_index) == (marker, 0)
        holder = result.all_messages()[record.part_message_index]
        assert isinstance(holder, ModelResponse) and holder.parts[record.part_index] is record.part
    # The request sent after each compaction still opens with the system prompt, and the compaction is right before
    # the request being answered.
    for sent in model.seen[1:]:
        opening = sent[0]
        assert isinstance(opening, ModelRequest) and isinstance(opening.parts[0], SystemPromptPart)
        assert isinstance(sent[-2], ModelResponse) and isinstance(sent[-2].parts[0], CompactionPart)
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
        'ModelRequest',
        'ModelResponse',
        'ModelRequest',
        'ModelResponse',
        'ModelResponse',
        'ModelRequest',
        'ModelResponse',
    ]
    assert messages[:2] == history()
    assert isinstance(messages[3].parts[0], CompactionPart)
    assert messages[4].parts == [ToolCallPart('compact_now', {}, tool_call_id='call')]
    assert isinstance(messages[5].parts[0], ToolReturnPart)
    assert result.compactions[0].kept_from == 4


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
    system_prompt, user_prompt = messages[0].parts
    assert isinstance(system_prompt, SystemPromptPart) and system_prompt.content == 'You are a pirate.'
    assert isinstance(user_prompt, UserPromptPart) and user_prompt.content == 'Compact, please.'
    assert isinstance(messages[1].parts[0], CompactionPart)
    assert messages[2].parts == [ToolCallPart('compact_now', {}, tool_call_id='call')]
    assert result.compactions[0].kept_from == 2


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
    assert (record.reason, record.handler, record.messages_before, record.kept_from) == ('manual', 'native', 3, 3)
    assert record.summarized == history()
    start, end = events.events
    assert isinstance(start, CompactionStartEvent) and isinstance(end, CompactionEndEvent)
    assert (start.reason, start.focus) == ('manual', 'the name')
    # The first request was sent with the compaction right before the request being answered.
    [first_request] = model.seen
    assert isinstance(first_request[2], ModelResponse)
    assert isinstance(first_request[2].parts[0], CompactionPart)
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
    assert isinstance(second_request[3].parts[0], CompactionPart)
    assert second_request[4].parts == [ToolCallPart('look_up', {}, tool_call_id='call')]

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


ENCRYPTED_ONLY = CompactionPart(provider_name='openai', provider_details={'encrypted_content': 'opaque'})


def sent_text(messages: list[ModelMessage]) -> str:
    """The text a model was sent, to tell which messages it got."""
    return ' '.join(
        str(part.content)
        for message in messages
        for part in message.parts
        if isinstance(part, UserPromptPart | TextPart)
    )


async def test_a_model_that_cant_read_a_compaction_gets_the_history_it_stands_for():
    """A provider's compaction with no readable summary is a marker: another provider's model gets the earlier history.

    https://github.com/pydantic/pydantic-ai/issues/16143: the history keeps every message, so a model that can't send
    the provider's part, here a `FunctionModel` after an OpenAI compaction, is answered from what it stands for, with
    no note saying anything is missing.
    """
    compacting = CompactingModel('primary', parts=[ENCRYPTED_ONLY])
    first = await Agent(compacting, capabilities=[RequestOnce(), NativeCompaction()]).run(
        'What is 2+2?', message_history=history()
    )

    messages = first.all_messages()
    assert messages[:2] == history()
    [record] = first.compactions
    holder = messages[record.part_message_index]
    assert isinstance(holder, ModelResponse) and holder.parts == [ENCRYPTED_ONLY]
    # The marker is new in this run, so a store that appends `new_messages()` gets it.
    assert first.new_messages() == messages[record.part_message_index :]

    other = CompactingModel('other', supports=False)
    await Agent(other).run('What is my name?', message_history=messages)

    [sent] = other.seen
    assert sent_text(sent) == 'My name is Bob. Hi Bob! What is 2+2? answered by primary What is my name?'


@dataclass
class SummarizeAfterSystemPrompt(AbstractCapability[Any]):
    """Summarizes everything before the request being answered into the request that opens with the system prompt."""

    async def compact_history(self, ctx: RunContext[Any], request: CompactionRequest) -> CompactionResult | None:
        part = CompactionPart(content='The user is Bob.')
        first = request.messages[0]
        system_prompt = [p for p in first.parts if isinstance(p, SystemPromptPart)]
        return CompactionResult(
            messages=[ModelRequest(parts=[*system_prompt, part]), request.messages[-1]],
            part=part,
            handler='summarize',
            kept_from=1,
        )


async def test_a_summary_is_where_every_model_starts():
    """A summary a capability wrote is a marker too, which every model can read, so each is sent the history from it."""
    model = CompactingModel('primary', supports=False)
    agent = Agent(model, system_prompt='Be brief.', capabilities=[SummarizeAfterSystemPrompt()])
    first = await agent.run('My name is Bob.')
    result = await agent.run('What is my name?', message_history=first.all_messages(), compact=True)

    messages = result.all_messages()
    [record] = result.compactions
    # The history keeps what was summarized; the summary goes in ahead of the request it was made for, without the
    # system prompt the history already opens with.
    assert messages[:2] == first.all_messages()
    assert (record.messages_before, record.messages_after, record.part_message_index, record.kept_from) == (3, 4, 2, 3)
    assert record.summarized == first.all_messages()
    summary = messages[record.part_message_index]
    assert isinstance(summary, ModelRequest) and summary.parts == [record.part]
    assert result.new_messages() == messages[record.part_message_index :]

    other = CompactingModel('other', supports=False)
    await Agent(other).run('And now?', message_history=messages)

    for sent in (model.seen[1], other.seen[0]):
        assert 'Bob.' not in sent_text(sent)
        opening = sent[0]
        assert isinstance(opening, ModelRequest)
        system_prompt, summary_part, *_ = opening.parts
        assert isinstance(system_prompt, SystemPromptPart) and system_prompt.content == 'Be brief.'
        assert summary_part is record.part


async def summarized_history() -> tuple[list[ModelMessage], CompactionPart]:
    """A conversation whose history before its last request was summarized after the system prompt."""
    agent = Agent(CompactingModel('primary', supports=False), system_prompt='Be brief.')
    first = await agent.run('My name is Bob.')
    agent = Agent(CompactingModel('primary', supports=False), capabilities=[SummarizeAfterSystemPrompt()])
    result = await agent.run('What is my name?', message_history=first.all_messages(), compact=True)
    [record] = result.compactions
    return result.all_messages(), record.part


def assert_sent_from(sent: list[ModelMessage], summary: CompactionPart) -> None:
    assert 'Bob.' not in sent_text(sent)
    opening = sent[0]
    assert isinstance(opening, ModelRequest)
    assert [type(part).__name__ for part in opening.parts][:2] == ['SystemPromptPart', 'CompactionPart']
    assert opening.parts[1] is summary


async def test_a_streamed_request_starts_at_the_summary_too():
    """A streamed request is sent the history from the latest summary on, like a request that isn't streamed."""
    messages, summary = await summarized_history()
    other = CompactingModel('other', supports=False)

    async with Agent(other).run_stream('And now?', message_history=messages) as stream:
        assert await stream.get_output() == 'answered by other'

    [sent] = other.seen
    assert_sent_from(sent, summary)


async def test_a_fallback_to_another_model_starts_at_the_summary_too():
    """When `FallbackModel` moves on to its next model, that model is sent the history from the summary on as well."""
    messages, summary = await summarized_history()

    def overloaded(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        raise ModelHTTPError(503, 'down', 'overloaded')

    other = CompactingModel('other', supports=False)
    result = await Agent(FallbackModel(FunctionModel(overloaded, model_name='down'), other)).run(
        'And now?', message_history=messages
    )

    assert result.output == 'answered by other'
    [sent] = other.seen
    assert_sent_from(sent, summary)


@dataclass
class KeepEarlierTurnAfterSummary(AbstractCapability[Any]):
    """Summarizes the history, keeping its first user turn after the summary, ahead of the request being answered."""

    async def compact_history(self, ctx: RunContext[Any], request: CompactionRequest) -> CompactionResult | None:
        part = CompactionPart(content='The user greeted us.')
        first_turn = request.messages[0]
        return CompactionResult(
            messages=[ModelRequest(parts=[part]), first_turn, request.messages[-1]],
            part=part,
            handler='keep_earlier_turn',
            kept_from=2,
        )


async def test_a_message_kept_after_the_summary_is_sent():
    """A message of the given history the handler keeps after its summary reaches the model, after the summary.

    Every model is sent the history from the summary on, so the message's original place, ahead of it, isn't sent.
    """
    model = CompactingModel('primary', supports=False)
    agent = Agent(model, capabilities=[KeepEarlierTurnAfterSummary()])
    await agent.run('What is my name?', message_history=history(), compact=True)

    [sent] = model.seen
    assert isinstance(sent[0].parts[0], CompactionPart)
    assert sent_text(sent) == 'My name is Bob. What is my name?'


def test_a_provider_served_responses_evidence_starts_at_a_summary():
    """Evidence for a provider's response starts at a summary in a request, as every model's history does."""
    from pydantic_ai.messages import _post_compaction_window_for_response  # pyright: ignore[reportPrivateUsage]

    serving = ModelResponse(parts=[TextPart('answer')], provider_name='openai')
    summary = ModelRequest(parts=[CompactionPart(content='Earlier, the model found the `lookup` tool.')])
    messages: list[ModelMessage] = [
        ModelRequest(parts=[UserPromptPart('find a tool')]),
        ModelResponse(parts=[TextPart('found lookup')], provider_name='openai'),
        summary,
        ModelRequest(parts=[UserPromptPart('use it')]),
        serving,
    ]

    assert _post_compaction_window_for_response(messages, serving)[0] == summary


async def test_a_summary_is_the_boundary_with_no_record_of_how_it_was_written():
    """A summary in a request is where every model starts, however it got into the history: nothing marks it.

    So it survives anything that keeps the part, like a UI adapter's round trip, which keeps no message metadata. A
    message a strategy kept ahead of its summary, like the first user message, is behind the boundary, so isn't sent.
    """
    model = CompactingModel('primary', supports=False)
    summarized: list[ModelMessage] = [
        ModelRequest(parts=[UserPromptPart('My name is Bob.')]),
        ModelRequest(parts=[CompactionPart(content='Bob asked about the weather.')]),
        ModelResponse(parts=[TextPart('It was sunny.')]),
    ]
    await Agent(model).run('What is my name?', message_history=summarized)

    [sent] = model.seen
    assert sent_text(sent) == 'It was sunny. What is my name?'
    assert isinstance(sent[0].parts[0], CompactionPart)


async def test_a_model_that_cant_read_a_compaction_falls_back_to_the_summary_before_it():
    """After a summary and then a provider's compaction, another provider's model is sent the history from the summary."""
    summarized = await Agent(CompactingModel('primary', supports=False), capabilities=[Summarize()]).run(
        'What is 2+2?', message_history=history(), compact=True
    )
    compacted = await Agent(CompactingModel('primary', parts=[ENCRYPTED_ONLY]), capabilities=[NativeCompaction()]).run(
        'And 3+3?', message_history=summarized.all_messages(), compact=True
    )
    [summary] = summarized.compactions
    [provider_compaction] = compacted.compactions
    messages = compacted.all_messages()
    # Every message is kept: the earlier history, the summary and the provider's compaction after it.
    assert messages[:2] == summarized.all_messages()[:2]
    assert summary.part in messages[2].parts
    assert messages[provider_compaction.part_message_index].parts == [ENCRYPTED_ONLY]

    other = CompactingModel('other', supports=False)
    await Agent(other).run('What is my name?', message_history=messages)

    [sent] = other.seen
    assert sent_text(sent) == ('What is 2+2? answered by primary And 3+3? answered by primary What is my name?')
    assert sent[0].parts[0] is summary.part
