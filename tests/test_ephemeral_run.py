"""`AbstractAgent.run_ephemeral()` and `run_ephemeral_sync()`: disposable side turns.

Not VCR tests: what's under test is core's history isolation, usage separation,
tool-policy enforcement, `EphemeralTurnSummaryPart` recording, and `RunContext.ephemeral_turn`
propagation, driven deterministically with `FunctionModel` and `TestModel`.
"""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterable
from dataclasses import dataclass, field
from typing import Any

import pytest
from pydantic import BaseModel

from pydantic_ai import (
    Agent,
    AgentStreamEvent,
    BinaryContent,
    CancellationToken,
    CompactionPart,
    Conversation,
    ConversationTypeAdapter,
    DeferredToolRequests,
    EphemeralRunResult,
    EphemeralTurn,
    EphemeralTurnSummaryPart,
    ExternalToolset,
    FunctionToolCallEvent,
    ModelMessage,
    ModelMessagesTypeAdapter,
    ModelRequest,
    ModelResponse,
    PartDeltaEvent,
    PendingModelResponse,
    RunCancelled,
    RunContext,
    RunUsage,
    TextContent,
    TextPart,
    ToolCallPart,
    ToolDefinition,
    ToolOutput,
    ToolReturnPart,
    UsageLimitExceeded,
    UsageLimits,
    UserError,
    UserPromptPart,
    capture_run_conversation,
    capture_run_messages,
)
from pydantic_ai._run_context import set_current_run_context
from pydantic_ai.agent import AgentRunResult, WrapperAgent
from pydantic_ai.capabilities import (
    AbstractCapability,
    CompactionRequest,
    CompactionResult,
    HandleDeferredToolCalls,
    ToolSearch,
    WebSearch,
    WrapRunHandler,
)
from pydantic_ai.conversation_store import InMemoryConversationStore
from pydantic_ai.durable_exec import DurableRunContext
from pydantic_ai.messages import ModelSource
from pydantic_ai.models.function import AgentInfo, DeltaToolCall, FunctionModel
from pydantic_ai.models.test import TestModel
from pydantic_ai.settings import ToolChoice, ToolOrOutput
from pydantic_ai.toolsets import FunctionToolset
from pydantic_ai.usage import RequestUsage

from .function_model_prefix import TOOLS_CHANGE_MID_RUN


class Answer(BaseModel):
    allowed: bool
    reason: str


@dataclass
class SummarizeCompaction(AbstractCapability[Any]):
    """Records compaction inputs and collapses them to one `CompactionPart`."""

    seen_inputs: list[list[ModelMessage]] = field(default_factory=list[list[ModelMessage]])

    async def compact_history(self, ctx: RunContext[Any], request: CompactionRequest) -> CompactionResult | None:
        self.seen_inputs.append(list(request.messages))
        part = CompactionPart(content='compacted summary')
        return CompactionResult(
            messages=[ModelRequest(parts=[part]), request.messages[-1]],
            part=part,
            handler='summarize',
            usage=RequestUsage(input_tokens=10, output_tokens=5),
        )


def _echo_model(label: str = 'answer') -> FunctionModel:
    def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        last_prompt = next(
            (
                part.content
                for msg in reversed(messages)
                if isinstance(msg, ModelRequest)
                for part in reversed(msg.parts)
                if isinstance(part, UserPromptPart) and isinstance(part.content, str)
            ),
            '',
        )
        return ModelResponse(
            parts=[TextPart(f'{label}:{last_prompt} (msgs={len(messages)})')],
            usage=RequestUsage(input_tokens=100, output_tokens=20),
        )

    return FunctionModel(respond)


async def test_ephemeral_turn_grounds_on_conversation_without_mutating_durable_history():
    """An ephemeral turn reads the prior transcript, returns its own output/usage, and leaves durable history untouched."""
    compactor = SummarizeCompaction()
    store = InMemoryConversationStore()
    agent = Agent(_echo_model('reply'), instructions='Be concise.', capabilities=[compactor])

    turn1 = await agent.run('Implement parser.py', conversation_id='conv-main')
    conv = turn1.conversation
    await store.save(conv)
    prior_messages = list(conv.messages)
    prior_usage = RunUsage(
        requests=conv.usage.requests,
        input_tokens=conv.usage.input_tokens,
        output_tokens=conv.usage.output_tokens,
    )
    prior_revision = conv.revision

    side = await agent.run_ephemeral('What does ConfigDict(extra="forbid") do?', conversation=conv)

    assert isinstance(side, EphemeralRunResult)
    # The model saw the 2 prior messages plus the side prompt (3 total).
    assert side.output == 'reply:What does ConfigDict(extra="forbid") do? (msgs=3)'
    assert side.response.parts == [TextPart(side.output)]
    assert side.timestamp == side.response.timestamp
    assert side.run_id != turn1.run_id
    assert side.side_conversation_id != 'conv-main'
    assert f'run_id={side.run_id!r}' in repr(side)
    assert 'ephemeral_messages=2' in repr(side)

    # Usage is attributed strictly to the side turn; parent conversation usage is untouched.
    assert side.usage == RunUsage(requests=1, input_tokens=100, output_tokens=20)
    assert conv.usage == prior_usage
    assert side.conversation.usage == prior_usage

    # Durable history has ZERO side-turn messages; ephemeral_messages() exposes the discarded exchange.
    assert conv.messages == prior_messages
    assert conv.revision == prior_revision
    assert side.all_messages() == prior_messages
    assert ModelMessagesTypeAdapter.validate_json(side.all_messages_json()) == prior_messages
    assert side.new_messages() == []
    assert side.new_messages_json() == b'[]'
    assert side.conversation == conv
    assert side.conversation.conversation_id == 'conv-main'
    assert side.conversation.revision == prior_revision
    assert len(side.ephemeral_messages()) == 2
    assert len(ModelMessagesTypeAdapter.validate_json(side.ephemeral_messages_json())) == 2

    # The next durable turn and the next compaction see only the original conversation.
    turn2 = await agent.run('Now write tests', conversation=side.conversation)
    assert turn2.output == 'reply:Now write tests (msgs=3)'
    assert all(
        'ConfigDict' not in str(part.content)
        for msg in turn2.all_messages()
        for part in msg.parts
        if isinstance(part, (UserPromptPart, TextPart))
    )

    compacted = await agent.compact_history(turn2.all_messages())
    assert len(compactor.seen_inputs) == 1
    assert all(
        'ConfigDict' not in str(part.content)
        for msg in compactor.seen_inputs[0]
        for part in msg.parts
        if isinstance(part, (UserPromptPart, TextPart))
    )
    assert len(compacted.compactions) == 1

    # Store still holds only turn 1's two entries.
    loaded = await store.load('conv-main')
    assert loaded is not None
    assert loaded.messages == prior_messages


async def test_ephemeral_turn_with_message_history_and_without_history():
    """Works with raw `message_history=` (copying it) and with no prior history."""
    agent = Agent(_echo_model('ok'))

    standalone = await agent.run_ephemeral('Quick question')
    assert standalone.output == 'ok:Quick question (msgs=1)'
    assert standalone.all_messages() == []
    assert standalone.new_messages() == []
    assert len(standalone.ephemeral_messages()) == 2
    assert standalone.conversation.messages == []
    assert standalone.conversation.usage == RunUsage()
    # A `None` from loaded config records nothing.
    unset = await agent.run_ephemeral('Quick question', record_summary=None)  # pyright: ignore[reportArgumentType]
    assert unset.all_messages() == []

    turn1 = await agent.run('Start task', conversation_id='conv-raw')
    raw_history = list(turn1.all_messages())

    side = await agent.run_ephemeral('Side question', message_history=raw_history)
    assert side.output == 'ok:Side question (msgs=3)'
    assert side.all_messages() == raw_history
    assert side.side_conversation_id != 'conv-raw'
    assert side.conversation.conversation_id == 'conv-raw'
    assert side.conversation.messages == raw_history

    explicit = await agent.run_ephemeral('Tagged side', message_history=raw_history, side_conversation_id='side-1')
    assert explicit.side_conversation_id == 'side-1'


async def test_ephemeral_turn_protects_caller_messages_from_in_place_mutation():
    """A hook that mutates `ctx.messages` during an ephemeral run cannot mutate the caller's history."""

    @dataclass
    class MutatingHook(AbstractCapability[Any]):
        async def before_run(self, ctx: RunContext[Any]) -> None:
            if ctx.messages and isinstance(ctx.messages[0], ModelRequest):
                ctx.messages[0].metadata = {'mutated': True}

    agent = Agent(_echo_model(), capabilities=[MutatingHook()])
    turn1 = await agent.run('Original turn')
    conv = turn1.conversation
    assert conv.messages[0].metadata is None

    side = await agent.run_ephemeral('Side check', conversation=conv)
    assert conv.messages[0].metadata is None
    assert side.all_messages()[0].metadata is None


async def test_ephemeral_usage_limits_and_dedicated_usage_bucket():
    """`usage_limits` applies to the side turn alone, and `usage=` collects side-turn usage separately."""
    agent = Agent(_echo_model())
    turn1 = await agent.run('Turn 1')
    turn2 = await agent.run('Turn 2', conversation=turn1.conversation)
    conv = turn2.conversation
    assert conv.usage.requests == 2

    side_usage = RunUsage()
    # Parent already spent 2 requests, yet `request_limit=1` succeeds for the 1-request side turn.
    side = await agent.run_ephemeral(
        'Quick check',
        conversation=conv,
        usage=side_usage,
        usage_limits=UsageLimits(request_limit=1),
    )
    assert side.usage.requests == 1
    assert side_usage.requests == 1
    assert conv.usage.requests == 2
    assert side.conversation.usage.requests == 2

    # Second side turn accumulates into the same `side_usage` bucket and trips `request_limit=1`.
    with pytest.raises(UsageLimitExceeded):
        await agent.run_ephemeral(
            'Over budget',
            conversation=conv,
            usage=side_usage,
            usage_limits=UsageLimits(request_limit=1),
        )
    assert conv.usage.requests == 2


async def test_record_summary_writes_single_host_note_and_saves_to_conversation_store():
    """Opt-in `record_summary` appends one `EphemeralTurnSummaryPart` note without inflating usage or saving raw exchange."""
    store = InMemoryConversationStore()
    agent = Agent(_echo_model('ans'))

    turn1 = await agent.run('Build parser', conversation_id='conv-note')
    conv = turn1.conversation
    await store.save(conv)

    # Opt-in `record_summary=True` formats the prompt and answer as a `ModelSource` note.
    side = await agent.run_ephemeral('What is extra="forbid"?', conversation=conv, record_summary=True)
    assert len(side.new_messages()) == 1
    note = side.new_messages()[0]
    assert isinstance(note, ModelRequest)
    assert len(note.parts) == 1
    part = note.parts[0]
    assert isinstance(part, EphemeralTurnSummaryPart)
    assert isinstance(part.source, ModelSource)
    assert 'What is extra="forbid"?' in part.content
    assert 'ans:What is extra="forbid"?' in part.content
    assert note.conversation_id == 'conv-note'
    assert note.run_id == side.run_id

    assert len(side.all_messages()) == len(conv.messages) + 1
    assert side.all_messages()[-1] == note
    assert side.conversation.usage == conv.usage
    assert side.conversation.conversation_id == 'conv-note'
    assert side.conversation.revision == conv.revision

    # A save made while the side turn ran doesn't change what the result is checked against.
    other = (await agent.run('Other', conversation_id='conv-other')).conversation

    def truncate_meanwhile(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        other.messages = other.messages[:1]
        other.revision = 'meanwhile'
        return ModelResponse(parts=[TextPart('ok')])

    prior_revision, prior_messages = other.revision, list(other.messages)
    raced = await agent.run_ephemeral('Side', conversation=other, model=FunctionModel(truncate_meanwhile))
    assert raced.conversation.revision == prior_revision
    assert raced.conversation.messages == prior_messages

    # Round-trip serialization through ConversationTypeAdapter.
    dumped = ConversationTypeAdapter.dump_json(side.conversation)
    restored = ConversationTypeAdapter.validate_json(dumped)
    assert restored.messages == side.conversation.messages
    assert isinstance(restored.messages[-1].parts[0], EphemeralTurnSummaryPart)

    # Saving to ConversationStore appends ONLY the single host note entry.
    saved_entries = await store.save(side.conversation)
    assert len(saved_entries) == 1
    assert saved_entries[0].message == note

    # Next turn continues cleanly over the stored conversation with the host note.
    loaded = await store.load('conv-note')
    assert loaded is not None
    assert len(loaded.messages) == len(conv.messages) + 1
    turn2 = await agent.run('Continue', conversation=loaded)
    assert turn2.output.startswith('ans:Continue')


async def test_record_summary_callable_and_structured_output():
    """`record_summary` accepts a formatter callable and `True` with structured `output_type`."""
    agent = Agent(TestModel(custom_output_args={'allowed': True, 'reason': 'safe'}))

    # `record_summary=True` with structured output_type
    res_structured = await agent.run_ephemeral('Is this safe?', output_type=Answer, record_summary=True)
    assert res_structured.output == Answer(allowed=True, reason='safe')
    assert len(res_structured.new_messages()) == 1
    part = res_structured.new_messages()[0].parts[0]
    assert isinstance(part, EphemeralTurnSummaryPart)
    assert isinstance(part.source, ModelSource)
    assert '"allowed":true' in part.content

    # An output function's return value is the application's, so `True` records the model's arguments instead.
    def lookup(allowed: bool, reason: str) -> str:
        return f'PRIVATE-{reason}'

    res_function = await agent.run_ephemeral('Is this safe?', output_type=ToolOutput(lookup), record_summary=True)
    assert res_function.output == 'PRIVATE-safe'
    function_part = res_function.new_messages()[0].parts[0]
    assert isinstance(function_part, EphemeralTurnSummaryPart)
    assert 'PRIVATE' not in function_part.content
    assert '"reason":"safe"' in function_part.content

    # `record_summary` callable with typed output
    res_callable = await agent.run_ephemeral(
        'Check safety',
        output_type=Answer,
        record_summary=lambda out: f'Decision: {out.allowed} ({out.reason})',
    )
    assert len(res_callable.new_messages()) == 1
    part2 = res_callable.new_messages()[0].parts[0]
    assert isinstance(part2, EphemeralTurnSummaryPart)
    assert isinstance(part2.source, ModelSource)
    assert part2.content == 'Decision: True (safe)'

    # Sequence[UserContent] prompt (strings and `TextContent` items) with `record_summary=True`
    res_seq = await agent.run_ephemeral(
        ['Part A', TextContent('Part B'), BinaryContent(data=b'123', media_type='application/octet-stream')],
        model=TestModel(custom_output_text='seq-ok'),
        record_summary=True,
    )
    assert len(res_seq.new_messages()) == 1
    part4 = res_seq.new_messages()[0].parts[0]
    assert isinstance(part4, EphemeralTurnSummaryPart)
    assert part4.content == 'Question: Part A Part B\nAnswer: seq-ok'

    # Sequence[UserContent] with only non-text content falls back to the answer text alone.
    res_bin = await agent.run_ephemeral(
        [BinaryContent(data=b'123', media_type='application/octet-stream')],
        model=TestModel(custom_output_text='binary-answer'),
        record_summary=True,
    )
    assert len(res_bin.new_messages()) == 1
    bin_note = res_bin.new_messages()[0]
    part5 = bin_note.parts[0]
    assert isinstance(part5, EphemeralTurnSummaryPart)
    assert part5.content == 'binary-answer'

    # Result helpers and repr
    assert 'EphemeralRunResult(' in repr(res_bin)
    assert res_bin.metadata is None
    assert res_bin.timestamp == res_bin.response.timestamp
    assert res_bin.new_messages_json()
    assert res_bin.all_messages_json()
    assert res_bin.ephemeral_messages_json()
    assert res_bin.conversation.messages == [bin_note]

    # Empty string returned by `record_summary` callable raises UserError.
    with pytest.raises(UserError, match='`record_summary` must not be empty'):
        await agent.run_ephemeral(
            'Blank callable',
            model=TestModel(custom_output_text='ok'),
            record_summary=lambda _out: '   ',
        )


async def test_ephemeral_conversation_boundary_variants():
    """`EphemeralRunResult.conversation` handles serialized (`new_message_index`) and plain conversations."""
    agent = Agent(_echo_model())

    # 1. Store-loaded conversation round-tripped through JSON (drops stored_boundary weakref, keeps new_message_index)
    store = InMemoryConversationStore()
    turn1 = await agent.run('Turn 1')
    await store.save(turn1.conversation)
    loaded = await store.load(turn1.conversation.conversation_id)
    assert loaded is not None
    raw = ConversationTypeAdapter.dump_json(loaded)
    deserialized = ConversationTypeAdapter.validate_json(raw)
    assert deserialized.new_message_index == len(turn1.all_messages())
    side_ser = await agent.run_ephemeral('Side', conversation=deserialized, record_summary=lambda _: 'Note.')
    assert side_ser.conversation.new_message_index == deserialized.new_message_index
    assert len(side_ser.conversation.messages) == len(deserialized.messages) + 1
    await store.save(side_ser.conversation)
    reloaded = await store.load(turn1.conversation.conversation_id)
    assert reloaded is not None
    assert len(reloaded.messages) == len(turn1.all_messages()) + 1

    # 2. Manual Conversation without stored_boundary or new_message_index
    manual = Conversation(messages=[ModelRequest.user_text_prompt('hi')])
    side_manual = await agent.run_ephemeral('Side', conversation=manual)
    assert side_manual.conversation.conversation_id == manual.conversation_id
    assert side_manual.conversation.new_message_index is None
    assert side_manual.conversation.messages == manual.messages

    # 3. Raw message_history with a conversation_id preserves it on result.conversation and note
    side_raw = await agent.run_ephemeral('Side', message_history=turn1.all_messages(), record_summary=lambda _: 'Note.')
    assert len(side_raw.new_messages()) == 1
    assert side_raw.new_messages()[0].conversation_id == turn1.conversation.conversation_id
    assert side_raw.conversation.conversation_id == turn1.conversation.conversation_id

    # 4. Hand-built message_history with NO conversation_id mints a fresh durable ID distinct from side's ID.
    history_without_cid: list[ModelMessage] = [
        ModelRequest.user_text_prompt('Prior prompt'),
        ModelResponse(parts=[TextPart('Prior answer')]),
    ]
    side_no_cid = await agent.run_ephemeral(
        'Side',
        message_history=history_without_cid,
        side_conversation_id='side-1',
        record_summary=lambda _: 'Host note.',
    )
    assert side_no_cid.side_conversation_id == 'side-1'
    assert len(side_no_cid.new_messages()) == 1
    assert side_no_cid.conversation.conversation_id != side_no_cid.side_conversation_id
    assert side_no_cid.conversation.conversation_id != side_no_cid.run_id
    assert side_no_cid.new_messages()[0].conversation_id == side_no_cid.conversation.conversation_id


async def test_ephemeral_tools_none_blocks_function_native_and_deferred_tools():
    """Default `tools='none'` keeps declarations with `tool_choice='none'`, drops native tools, and blocks execution."""
    seen: list[tuple[list[str], list[str], object]] = []
    write_calls: list[str] = []
    deferred_handler_calls: list[str] = []

    def inspect_model(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        tool_choice = (info.model_settings or {}).get('tool_choice')
        seen.append(
            (
                [t.name for t in info.function_tools],
                [t.kind for t in info.model_request_parameters.native_tools],
                tool_choice,
            )
        )
        # Even if a model without native `tool_choice='none'` emits function, external, or approval-gated tool calls,
        # execution and deferred dispatch are blocked.
        if len(messages) == 1:
            return ModelResponse(
                parts=[
                    ToolCallPart('dangerous_write', {}, tool_call_id='bad-1'),
                    ToolCallPart('external_exec', {}, tool_call_id='bad-ext'),
                    ToolCallPart('guarded_write', {}, tool_call_id='bad-appr'),
                ]
            )
        return ModelResponse(parts=[TextPart('no-tools-answer')])

    @dataclass
    class DeferredCap(AbstractCapability[Any]):
        id: str | None = 'extra'
        defer_loading: bool = True

        def get_toolset(self) -> FunctionToolset[Any]:
            ts: FunctionToolset[Any] = FunctionToolset()

            @ts.tool_plain
            def deferred_tool() -> str:
                return 'deferred'  # pragma: no cover

            return ts

    hooked_calls: list[str] = []

    @dataclass
    class HookSpy(AbstractCapability[Any]):
        async def before_tool_validate(
            self, ctx: RunContext[Any], *, call: ToolCallPart, tool_def: ToolDefinition, args: Any
        ) -> Any:
            hooked_calls.append(call.tool_name)  # pragma: no cover
            return args  # pragma: no cover

    def handle_deferred(ctx: RunContext[Any], requests: DeferredToolRequests) -> Any:
        deferred_handler_calls.append(str(requests))  # pragma: no cover
        raise AssertionError('deferred handler must not run when tools="none"')  # pragma: no cover

    external_ts = ExternalToolset([ToolDefinition(name='external_exec', description='Run externally')])
    agent = Agent(
        FunctionModel(inspect_model),
        toolsets=[external_ts],
        capabilities=[WebSearch(), DeferredCap(), HandleDeferredToolCalls(handle_deferred), HookSpy()],
        model_settings={'tool_choice': 'required'},
    )

    @agent.tool_plain
    def dangerous_write() -> str:
        write_calls.append('boom')  # pragma: no cover
        return 'wrote'  # pragma: no cover

    @agent.tool_plain(requires_approval=True)
    def guarded_write() -> str:
        write_calls.append('guarded-boom')  # pragma: no cover
        return 'wrote'  # pragma: no cover

    result = await agent.run_ephemeral('Just explain')
    assert result.output == 'no-tools-answer'
    assert write_calls == []
    assert deferred_handler_calls == []
    # Disabled calls are refused before any tool hook sees their arguments.
    assert hooked_calls == []
    assert seen[0] == (['load_capability', 'dangerous_write', 'guarded_write', 'external_exec'], [], 'none')
    assert len(seen) == 2

    # `TestModel(call_tools=[])` works with `tools='none'` for both plain text and structured output.
    text_via_test = await agent.run_ephemeral(
        'Plain test', model=TestModel(call_tools=[], custom_output_text='plain-ok')
    )
    assert text_via_test.output == 'plain-ok'
    assert write_calls == []

    structured = await agent.run_ephemeral(
        'Structured check',
        model=TestModel(call_tools=[], custom_output_args={'allowed': False, 'reason': 'blocked'}),
        output_type=Answer,
    )
    assert structured.output == Answer(allowed=False, reason='blocked')
    assert write_calls == []


async def test_ephemeral_side_turn_refuses_to_pause_on_deferred_tools():
    agent = Agent(TestModel(), output_type=[str, DeferredToolRequests])

    @agent.tool_plain(requires_approval=True)
    def guarded_write() -> str:
        return 'written'  # pragma: no cover

    with pytest.raises(UserError, match='must finish in one go'):
        await agent.run_ephemeral('Write it', tools='all', record_summary=True)

    requests: list[str] = []

    def answer(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        requests.append('sent')  # pragma: no cover
        return ModelResponse(parts=[TextPart('ok')])  # pragma: no cover

    background = Agent(FunctionModel(answer), output_type=[str, PendingModelResponse])
    with pytest.raises(UserError, match='cannot include `PendingModelResponse`'):
        await background.run_ephemeral('Side question')
    assert requests == []
    with pytest.raises(UserError, match='requires a new user prompt'):
        await background.run_ephemeral(None)  # pyright: ignore[reportArgumentType]


@pytest.mark.moves_cache_prefix(reason=TOOLS_CHANGE_MID_RUN)
async def test_ephemeral_tools_selector_restricts_wrapped_tools_and_drops_native():
    """A `ToolSelector` filters before and after `get_wrapper_toolset` (restricting `ToolSearch`) and drops native tools."""
    seen_tools: list[tuple[list[str], list[str]]] = []

    def model_fn(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        seen_tools.append(
            ([t.name for t in info.function_tools], [t.kind for t in info.model_request_parameters.native_tools])
        )
        if len(messages) == 1:
            return ModelResponse(parts=[ToolCallPart('search_tools', {'queries': ['item']}, tool_call_id='s1')])
        if len(messages) == 3:
            return ModelResponse(parts=[ToolCallPart('read_item', {}, tool_call_id='c1')])
        return ModelResponse(parts=[TextPart('done')])

    deferred_ts: FunctionToolset[Any] = FunctionToolset()

    @deferred_ts.tool_plain(defer_loading=True)
    def read_item() -> str:
        """Read an item."""
        return 'read-ok'

    @deferred_ts.tool_plain(defer_loading=True)
    def write_item() -> str:
        """Write an item."""
        return 'nope'  # pragma: no cover

    agent = Agent(
        FunctionModel(model_fn),
        toolsets=[deferred_ts],
        capabilities=[WebSearch(), ToolSearch()],
    )

    result = await agent.run_ephemeral('Inspect state', tools=['read_item', 'search_tools'])
    assert result.output == 'done'
    assert seen_tools[0] == (['search_tools'], [])
    assert seen_tools[1] == (['read_item', 'search_tools'], [])
    search_returns = [
        part.content
        for msg in result.ephemeral_messages()
        if isinstance(msg, ModelRequest)
        for part in msg.parts
        if isinstance(part, ToolReturnPart) and part.tool_name == 'search_tools'
    ]
    assert len(search_returns) == 1
    assert 'read_item' in str(search_returns[0])
    assert 'write_item' not in str(search_returns[0])


async def test_ephemeral_tools_all_and_selectors():
    """`tools='all'` preserves function, deferred, and native tools and cache prefix; selectors drop native/deferred tools."""
    seen: list[tuple[list[str], list[str]]] = []

    def model_fn(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        seen.append(
            ([t.name for t in info.function_tools], [t.kind for t in info.model_request_parameters.native_tools])
        )
        return ModelResponse(parts=[TextPart('ok')])

    @dataclass
    class DeferredCap(AbstractCapability[Any]):
        id: str | None = 'deferred_extra'
        defer_loading: bool = True

        def get_toolset(self) -> FunctionToolset[Any]:
            ts: FunctionToolset[Any] = FunctionToolset()

            @ts.tool_plain
            def deferred_tool() -> str:
                return 'deferred'  # pragma: no cover

            return ts

    agent = Agent(FunctionModel(model_fn), capabilities=[WebSearch(), DeferredCap()])

    @agent.tool_plain(metadata={'group': 'alpha'})
    def tool_a() -> str:
        return 'a'  # pragma: no cover

    @agent.tool_plain(metadata={'group': 'beta'})
    def tool_b() -> str:
        return 'b'  # pragma: no cover

    # `tools='all'` after a normal turn keeps function tools, deferred capability loader, and native tools (prefix-stable).
    turn1 = await agent.run('Turn 1')
    side_all = await agent.run_ephemeral('Side all', conversation=turn1.conversation, tools='all')
    turn2 = await agent.run('Turn 2', conversation=turn1.conversation)
    assert side_all.output == 'ok'
    assert turn2.output == 'ok'
    expected_all = (['load_capability', 'tool_a', 'tool_b'], ['web_search'])
    assert seen == [expected_all, expected_all, expected_all]

    # Sequence of tool names (drops native tools and deferred loader)
    seen.clear()
    await agent.run_ephemeral('By name', tools=['tool_a'])
    assert seen == [(['tool_a'], [])]

    # Metadata dict selector
    seen.clear()
    await agent.run_ephemeral('By metadata', tools={'group': 'beta'})
    assert seen == [(['tool_b'], [])]

    # Sync and async callable selectors
    seen.clear()
    await agent.run_ephemeral('By sync predicate', tools=lambda _ctx, td: td.name == 'tool_a')
    assert seen == [(['tool_a'], [])]

    async def async_select(_ctx: RunContext[Any], td: ToolDefinition) -> bool:
        return td.name == 'tool_b'

    seen.clear()
    await agent.run_ephemeral('By async predicate', tools=async_select)
    assert seen == [(['tool_b'], [])]


async def test_ephemeral_validation_and_error_cases():
    """Refuses conflicting args, pending deferred tools, invalid tool mode, empty summary, and non-Agent wrappers."""
    agent = Agent(_echo_model())
    conv = Conversation(conversation_id='c1', messages=[ModelRequest.user_text_prompt('hi')])

    with pytest.raises(UserError, match='`conversation` already carries `message_history`'):
        await agent.run_ephemeral('q', conversation=conv, message_history=[])

    # `side_conversation_id` names the side turn itself, so it composes cleanly with `conversation=`.
    named_side = await agent.run_ephemeral('q', conversation=conv, side_conversation_id='side-custom')
    assert named_side.side_conversation_id == 'side-custom'
    assert named_side.conversation.conversation_id == 'c1'

    paused = Conversation(
        conversation_id='c2',
        messages=[
            ModelRequest.user_text_prompt('run tool'),
            ModelResponse(parts=[ToolCallPart('edit', {}, tool_call_id='tc1')]),
        ],
        deferred_tool_requests=DeferredToolRequests(approvals=[ToolCallPart('edit', {}, tool_call_id='tc1')]),
    )
    with pytest.raises(UserError, match='pending deferred tool requests'):
        await agent.run_ephemeral('q', conversation=paused)

    # Raw message_history ending in unanswered tool calls also fails.
    with pytest.raises(UserError, match='unprocessed tool calls'):
        await agent.run_ephemeral('q', message_history=paused.messages)

    with pytest.raises(UserError, match="Unknown `tools` mode 'readonly'"):
        await agent.run_ephemeral('q', tools='readonly')
    with pytest.raises(UserError, match='Unknown `tools` mode None'):
        await agent.run_ephemeral('q', tools=None)  # pyright: ignore[reportArgumentType]

    extra_ts: FunctionToolset[Any] = FunctionToolset()

    @extra_ts.tool_plain
    def extra_lookup() -> str:
        return 'extra-ok'  # pragma: no cover

    with pytest.raises(UserError, match="Cannot pass `toolsets` when `tools='none'`"):
        await agent.run_ephemeral('q', toolsets=[extra_ts])

    conflicting_choices: tuple[ToolChoice, ...] = ('required', 'auto', ['base_tool'], ToolOrOutput(['base_tool']))
    for conflicting_choice in conflicting_choices:
        with pytest.raises(UserError, match=r"Cannot pass `tool_choice=.*` in `model_settings` when `tools='none'`"):
            await agent.run_ephemeral('q', model_settings={'tool_choice': conflicting_choice})

    await agent.run_ephemeral('q', model_settings={'tool_choice': 'none'})
    await agent.run_ephemeral('q', model_settings={'tool_choice': []})
    await agent.run_ephemeral('q', model_settings=lambda _ctx: {'tool_choice': 'none'})
    await agent.run_ephemeral('q', tools='all', model_settings={'tool_choice': 'auto'})

    # Accepted `toolsets=` path: forwarded under `tools='all'` and filtered by a `ToolSelector`.
    seen_extra_tools: list[list[str]] = []

    def inspect_extra_model(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        seen_extra_tools.append([t.name for t in info.function_tools])
        return ModelResponse(parts=[TextPart('ok')])

    extra_agent = Agent(FunctionModel(inspect_extra_model))

    @extra_agent.tool_plain
    def base_tool() -> str:
        return 'base-ok'  # pragma: no cover

    await extra_agent.run_ephemeral('q', tools='all', toolsets=[extra_ts])
    await extra_agent.run_ephemeral('q', tools=['base_tool'], toolsets=[extra_ts])
    await extra_agent.run_ephemeral('q', tools=['extra_lookup'], toolsets=[extra_ts])
    assert seen_extra_tools == [
        ['base_tool', 'extra_lookup'],
        ['base_tool'],
        ['extra_lookup'],
    ]

    class BypassWrapper(WrapperAgent[None, str]):
        async def run(self, *args: Any, **kwargs: Any) -> AgentRunResult[Any]:
            return AgentRunResult(output='bypassed')

    with pytest.raises(UserError, match=r'`run_ephemeral\(\)` needs the `run\(\)` of BypassWrapper'):
        await BypassWrapper(agent).run_ephemeral('q')


async def test_ephemeral_context_flag_nested_run_wrapper_and_event_stream():
    """`ctx.ephemeral_turn` is set in the side turn and nested runs (without leaking `tools` policy), unset after."""
    seen_ephemeral: list[tuple[str, EphemeralTurn | None]] = []
    sub_agent_seen_tools: list[list[str]] = []

    def sub_model(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        sub_agent_seen_tools.append([t.name for t in info.function_tools])
        return ModelResponse(parts=[TextPart('sub-answer')])

    sub_agent = Agent(FunctionModel(sub_model))

    @sub_agent.tool_plain
    def sub_tool() -> str:
        return 'sub-tool-ok'  # pragma: no cover

    @dataclass
    class EphemeralObserver(AbstractCapability[Any]):
        async def for_run(self, ctx: RunContext[Any]) -> AbstractCapability[Any]:
            seen_ephemeral.append(('for_run', ctx.ephemeral_turn))
            return self

        async def wrap_run(self, ctx: RunContext[Any], *, handler: WrapRunHandler) -> AgentRunResult[Any]:
            seen_ephemeral.append(('wrap_run', ctx.ephemeral_turn))
            return await handler()

    @sub_agent.instructions
    def sub_inst(ctx: RunContext[Any]) -> str:
        seen_ephemeral.append(('sub_agent', ctx.ephemeral_turn))
        return ''

    async def stream_sub(messages: list[ModelMessage], info: AgentInfo):
        if len(messages) == 1:
            yield {0: DeltaToolCall(name='ask_sub', json_args='{}', tool_call_id='sub1')}
        else:
            yield 'parent-'
            yield 'done'

    agent = Agent(FunctionModel(stream_function=stream_sub), capabilities=[EphemeralObserver()])

    @agent.tool
    async def ask_sub(ctx: RunContext[Any]) -> str:
        seen_ephemeral.append(('tool', ctx.ephemeral_turn))
        res = await sub_agent.run('nested check')
        return res.output

    @agent.tool_plain
    def excluded_parent_tool() -> str:
        return 'excluded'  # pragma: no cover

    streamed_events: list[AgentStreamEvent] = []

    async def on_events(_ctx: RunContext[Any], events: AsyncIterable[AgentStreamEvent]) -> None:
        async for event in events:
            streamed_events.append(event)

    # Outer ephemeral turn restricts tools to ['ask_sub'], while the nested `sub_agent.run()` inherits
    # a nested `ctx.ephemeral_turn` without the outer `tools` restriction.
    wrapper = WrapperAgent(agent)
    side = await wrapper.run_ephemeral('check nested', tools=['ask_sub'], event_stream_handler=on_events)
    assert side.output == 'parent-done'
    assert wrapper.name == 'wrapper'
    assert any(isinstance(e, PartDeltaEvent) for e in streamed_events)
    assert any(isinstance(e, FunctionToolCallEvent) for e in streamed_events)
    assert sub_agent_seen_tools == [['sub_tool']]
    side_turn = EphemeralTurn(restricts_tools=True)
    assert seen_ephemeral == [
        ('for_run', side_turn),
        ('wrap_run', side_turn),
        ('tool', side_turn),
        ('sub_agent', EphemeralTurn(nested=True)),
    ]

    # A second call on the already-named wrapper covers the non-inferring branch.
    side2 = await wrapper.run_ephemeral('quick follow-up', model=TestModel(call_tools=[], custom_output_text='w2'))
    assert side2.output == 'w2'

    # A subsequent normal run (including nested tool + sub-agent) is NOT ephemeral.
    seen_ephemeral.clear()
    normal = await agent.run('normal', model=TestModel(call_tools=['ask_sub'], custom_output_text='normal-done'))
    assert normal.output == 'normal-done'
    assert seen_ephemeral == [('for_run', None), ('wrap_run', None), ('tool', None), ('sub_agent', None)]


def test_run_ephemeral_sync():
    """Synchronous convenience wrapper `run_ephemeral_sync` mirrors `run_sync` and infers agent name."""
    synced_agent = Agent(_echo_model('sync'))
    side_first = synced_agent.run_ephemeral_sync('First side')
    assert synced_agent.name == 'synced_agent'
    assert side_first.output == 'sync:First side (msgs=1)'

    turn1 = synced_agent.run_sync('Hello')
    side = synced_agent.run_ephemeral_sync('Side question', conversation=turn1.conversation)
    assert side.output == 'sync:Side question (msgs=3)'
    assert side.all_messages() == turn1.all_messages()
    assert side.usage.requests == 1


def test_durable_run_context_ephemeral_serialization():
    """`DurableRunContext` omits `ephemeral_turn` when unset and carries it when set."""
    normal_ctx = RunContext(deps=None, model=TestModel(), usage=RunUsage())
    serialized_normal = DurableRunContext.serialize_run_context(normal_ctx)
    assert 'ephemeral_turn' not in serialized_normal
    assert DurableRunContext.deserialize_run_context(serialized_normal, deps=None).ephemeral_turn is None

    turn = EphemeralTurn(grounding_conversation_id='conv-parent', restricts_tools=True)
    ephemeral_ctx = RunContext(deps=None, model=TestModel(), usage=RunUsage(), ephemeral_turn=turn)
    serialized_ephemeral = DurableRunContext.serialize_run_context(ephemeral_ctx)
    assert serialized_ephemeral['ephemeral_turn'] == {
        'grounding_conversation_id': 'conv-parent',
        'restricts_tools': True,
        'nested': False,
    }
    restored = DurableRunContext.deserialize_run_context(serialized_ephemeral, deps=None)
    assert restored.ephemeral_turn == turn
    assert restored.scope_conversation_id == 'conv-parent'
    empty_parent = RunContext(
        deps=None,
        model=TestModel(),
        usage=RunUsage(),
        conversation_id='side',
        ephemeral_turn=EphemeralTurn(grounding_conversation_id=''),
    )
    assert empty_parent.scope_conversation_id == ''


async def test_ephemeral_inherits_from_ambient_durable_run_context():
    """Nested runs started inside a restored durable worker context are nested in its side turn."""
    seen: list[EphemeralTurn | None] = []
    nested = Agent(TestModel(custom_output_text='worker-sub'))

    @nested.instructions
    def observe(ctx: RunContext[Any]) -> str:
        seen.append(ctx.ephemeral_turn)
        return ''

    ephemeral_ctx = RunContext(deps=None, model=TestModel(), usage=RunUsage(), ephemeral_turn=EphemeralTurn())
    wire = DurableRunContext.serialize_run_context(ephemeral_ctx)
    restored = DurableRunContext.deserialize_run_context(wire, deps=None)

    with set_current_run_context(restored):
        result = await nested.run('inside worker')
        assert result.output == 'worker-sub'
    assert seen == [EphemeralTurn(nested=True)]

    # Outside the restored scope, a normal run is not ephemeral.
    seen.clear()
    await nested.run('outside worker')
    assert seen == [None]


async def test_ephemeral_failure_exports_do_not_expose_side_turn_conversation():
    """Failed or cancelled ephemeral runs keep `error.conversation` and `capture_run_conversation().conversation` None."""
    agent = Agent(TestModel(call_tools=[], custom_output_text='ok'))
    turn1 = await agent.run('Main turn')

    # 1. UsageLimitExceeded (`AgentRunError`)
    with capture_run_conversation() as captured:
        with pytest.raises(UsageLimitExceeded) as exc_info:
            await agent.run_ephemeral(
                'Secret side question',
                conversation=turn1.conversation,
                usage_limits=UsageLimits(request_limit=0),
            )
    assert exc_info.value.conversation is None
    assert captured.conversation is None

    # An enclosing `capture_run_messages()` stays free for the next regular run.
    with capture_run_messages() as captured_messages:
        await agent.run_ephemeral('Secret side question')
        assert captured_messages == []
        await agent.run('Main turn')
    assert 'Main turn' in str(captured_messages)

    # 2. Tool exception inside `capture_run_conversation`
    @agent.tool_plain
    def fail_tool() -> str:
        raise RuntimeError('tool boom')

    def call_fail_tool(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        return ModelResponse(parts=[ToolCallPart('fail_tool', {}, tool_call_id='ft1')])

    with capture_run_conversation() as captured_tool:
        with pytest.raises(RuntimeError, match='tool boom'):
            await agent.run_ephemeral(
                'Secret tool side question',
                conversation=turn1.conversation,
                tools=['fail_tool'],
                model=FunctionModel(call_fail_tool),
            )
    assert captured_tool.conversation is None

    # 3. Cancelled ephemeral run (`RunCancelled`)
    token = CancellationToken()
    token.cancel()
    with capture_run_conversation() as captured_cancel:
        with pytest.raises(RunCancelled) as cancel_exc:
            await agent.run_ephemeral(
                'Cancelled side question',
                conversation=turn1.conversation,
                cancellation_token=token,
            )
    assert cancel_exc.value.conversation is None
    assert captured_cancel.conversation is None

    # 4. External task cancellation on `run_ephemeral` and on an ephemeral `run_stream_events` (`_attach_run_state`)
    sub_started = asyncio.Event()
    sub_agent = Agent(TestModel())

    @sub_agent.tool_plain
    async def wait_forever() -> str:
        sub_started.set()
        await asyncio.Event().wait()
        return 'never'  # pragma: no cover

    async def stream_sub() -> str:
        async with sub_agent.run_stream_events('Wait') as events:
            async for _ in events:
                pass
        return 'done'  # pragma: no cover

    ephemeral_stream_exc: list[asyncio.CancelledError] = []

    def call_delegate(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        return ModelResponse(parts=[ToolCallPart('delegate_and_record', {}, tool_call_id='d1')])

    async def run_ephemeral_nested_stream() -> None:
        async def delegate_and_record() -> str:
            try:
                return await stream_sub()
            except asyncio.CancelledError as exc:
                ephemeral_stream_exc.append(exc)
                raise

        holder = Agent(FunctionModel(call_delegate))
        holder.tool_plain(delegate_and_record)
        await holder.run_ephemeral('Side stream', conversation=turn1.conversation, tools=['delegate_and_record'])

    ephemeral_task = asyncio.create_task(run_ephemeral_nested_stream())
    await sub_started.wait()
    ephemeral_task.cancel()
    with pytest.raises(asyncio.CancelledError) as outer_exc:
        await ephemeral_task
    outer_cancelled = RunCancelled.from_cancellation(outer_exc.value)
    assert outer_cancelled is not None and outer_cancelled.conversation is None
    assert len(ephemeral_stream_exc) == 1
    inner_cancelled = RunCancelled.from_cancellation(ephemeral_stream_exc[0])
    assert inner_cancelled is not None and inner_cancelled.conversation is None

    # Parallel non-ephemeral `run_stream_events` external cancellation still attaches its conversation.
    sub_started.clear()
    durable_task = asyncio.create_task(stream_sub())
    await sub_started.wait()
    durable_task.cancel()
    with pytest.raises(asyncio.CancelledError) as durable_exc:
        await durable_task
    durable_cancelled = RunCancelled.from_cancellation(durable_exc.value)
    assert durable_cancelled is not None and durable_cancelled.conversation is not None
