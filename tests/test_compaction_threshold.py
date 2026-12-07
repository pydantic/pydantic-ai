"""`CompactionThreshold`: requesting compaction once the history fills a share of the context window.

These run `Agent`s on `FunctionModel`s whose responses report the usage the threshold measures, with a handler that
compacts like `NativeCompaction` or a summary of the application's own.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass, field
from typing import Any

import pytest

from pydantic_ai import (
    Agent,
    CompactionPart,
    ModelMessage,
    ModelMessagesTypeAdapter,
    ModelRequest,
    ModelResponse,
    RunContext,
    TextPart,
    ToolCallPart,
    ToolReturnPart,
    UserPromptPart,
)
from pydantic_ai.capabilities import (
    AbstractCapability,
    CompactionRequest,
    CompactionResult,
    CompactionThreshold,
    ModelFallback,
    NativeCompaction,
)
from pydantic_ai.conversation import Conversation
from pydantic_ai.conversation_store import InMemoryConversationStore
from pydantic_ai.exceptions import ModelAPIError, ModelContextWindowExceededError, UserError
from pydantic_ai.models import ModelRequestContext
from pydantic_ai.models.function import AgentInfo, FunctionDef, FunctionModel
from pydantic_ai.profiles import ModelProfile
from pydantic_ai.usage import RequestUsage

from ._inline_snapshot import snapshot

WINDOW = 1000
"""The context window of the models below: the default threshold, 85% of it, is 850 tokens."""


def usage(input_tokens: int) -> RequestUsage:
    return RequestUsage(input_tokens=input_tokens, output_tokens=10)


def tool_then_text(input_tokens: int, window: int | None = WINDOW) -> FunctionModel:
    """A model that calls `lookup` once, reporting `input_tokens`, then answers with little usage."""

    def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        if not any(isinstance(part, ToolReturnPart) for message in messages for part in message.parts):
            return ModelResponse(parts=[ToolCallPart('lookup', {})], usage=usage(input_tokens))
        return ModelResponse(parts=[TextPart('done')], usage=usage(20))

    profile = ModelProfile() if window is None else ModelProfile(context_window=window)
    return FunctionModel(respond, model_name='primary', profile=profile)


@dataclass
class KeepLatestTurn(AbstractCapability[Any]):
    """Compacts into a summary followed by the turn being answered: its request and the tool calls it answers."""

    keep: int | None = None
    """Keep this many of the last messages instead."""
    calls: list[CompactionRequest] = field(default_factory=list[CompactionRequest])

    async def compact_history(self, ctx: RunContext[Any], request: CompactionRequest) -> CompactionResult | None:
        self.calls.append(request)
        start = len(request.messages) - (self.keep or 1)
        if (
            self.keep is None
            and isinstance(previous := request.messages[start - 1], ModelResponse)
            and previous.tool_calls
        ):
            start -= 1
        part = CompactionPart(content=f'summary for {request.conversation_request.model.model_name}')
        return CompactionResult(
            messages=[ModelRequest(parts=[part]), *request.messages[start:]], part=part, handler='keep_latest_turn'
        )


def agent_with(model: FunctionModel, threshold: CompactionThreshold, handler: AbstractCapability[Any]) -> Agent[None]:
    agent = Agent(model, capabilities=[threshold, handler])

    @agent.tool_plain
    def lookup() -> str:
        return 'found'

    return agent


@pytest.mark.parametrize(('input_tokens', 'compacted'), [(900, True), (800, False)])
async def test_compacts_past_the_default_share_of_the_window(input_tokens: int, compacted: bool):
    """With no arguments it compacts past 85% of the serving model's window, and not under it."""
    handler = KeepLatestTurn()
    result = await agent_with(tool_then_text(input_tokens), CompactionThreshold(), handler).run('hi')

    assert result.output == 'done'
    assert [(record.reason, record.handler) for record in result.compactions] == (
        [('threshold', 'keep_latest_turn')] if compacted else []
    )
    assert len(handler.calls) == compacted


@pytest.mark.parametrize(
    ('threshold', 'compacted'),
    [
        (CompactionThreshold(fraction=0.5), True),
        (CompactionThreshold(fraction=0.95), False),
        (CompactionThreshold(tokens=600), True),
        # An absolute number of tokens, whatever the window: 900 is under it on a model with a 1000-token window.
        (CompactionThreshold(tokens=2000), False),
        (CompactionThreshold(fraction=0.5, context_window=3000), False),
    ],
)
async def test_fraction_and_tokens(threshold: CompactionThreshold, compacted: bool):
    """`fraction` is of the window, or of `context_window` in its place; `tokens` is absolute."""
    result = await agent_with(tool_then_text(700), threshold, KeepLatestTurn()).run('hi')

    assert [record.reason for record in result.compactions] == (['threshold'] if compacted else [])


async def test_unknown_window_warns_once_and_doesnt_compact():
    """Without a known window a `fraction` can't be measured: it warns once, and the run doesn't compact."""
    threshold = CompactionThreshold()
    agent = agent_with(tool_then_text(5000, window=None), threshold, KeepLatestTurn())

    with pytest.warns(UserWarning, match='has no known `context_window`') as warned:
        result = await agent.run('hi')
        second = await agent.run('again')

    assert [str(warning.message) for warning in warned] == snapshot(
        [
            "`CompactionThreshold` measures a `fraction` of the context window, which model 'primary' has no known "
            '`context_window` for, so it does not compact. Set `context_window` or `tokens` on `CompactionThreshold`, '
            "or `context_window` on the model's profile."
        ]
    )
    assert result.compactions == second.compactions == []


@pytest.mark.parametrize('threshold', [CompactionThreshold(tokens=600), CompactionThreshold(context_window=WINDOW)])
async def test_tokens_or_a_given_window_need_no_known_window(threshold: CompactionThreshold):
    """`tokens`, or a `context_window` given for `fraction`, compact on a model with no known window, silently."""
    with warnings.catch_warnings():
        warnings.simplefilter('error')
        result = await agent_with(tool_then_text(900, window=None), threshold, KeepLatestTurn()).run('hi')

    assert [record.reason for record in result.compactions] == ['threshold']


@pytest.mark.parametrize(('recorded_for', 'compacted'), [('primary', True), ('another', False)])
async def test_a_recorded_window_wins_over_the_live_one(recorded_for: str, compacted: bool):
    """A window a model request recorded for the serving model is used in place of the one it reports now."""
    history: list[ModelMessage] = [
        ModelRequest(parts=[UserPromptPart('hi')]),
        ModelResponse(
            parts=[TextPart('hello')],
            usage=usage(900),
            metadata={'__pydantic_ai__': {'context_window': {'model_name': recorded_for, 'tokens': WINDOW}}},
        ),
    ]
    # 900 tokens is past 85% of the recorded window, and under that of the window the model reports now.
    agent = agent_with(tool_then_text(20, window=100_000), CompactionThreshold(), KeepLatestTurn())

    with warnings.catch_warnings():
        warnings.simplefilter('error')
        result = await agent.run('next', message_history=history)

    assert [record.reason for record in result.compactions] == (['threshold'] if compacted else [])


async def test_a_run_without_durable_execution_records_no_window():
    """Outside durable execution there's no replay to decide the same on, so responses aren't stamped."""
    result = await agent_with(tool_then_text(100), CompactionThreshold(), KeepLatestTurn()).run('hi')

    assert [message.metadata for message in result.all_messages() if isinstance(message, ModelResponse)] == [
        None,
        None,
    ]


@pytest.mark.parametrize(
    ('kwargs', 'message'),
    [
        ({'fraction': 0.5, 'tokens': 100}, 'Set at most one of `fraction` or `tokens` on `CompactionThreshold`.'),
        ({'fraction': 0}, '`CompactionThreshold.fraction` must be greater than 0 and at most 1.'),
        ({'fraction': 1.5}, '`CompactionThreshold.fraction` must be greater than 0 and at most 1.'),
        ({'tokens': 0}, '`CompactionThreshold.tokens` must be positive.'),
        ({'context_window': 0}, '`CompactionThreshold.context_window` must be positive.'),
        (
            {'tokens': 100, 'context_window': 1000},
            '`CompactionThreshold.context_window` only applies to `fraction`, not `tokens`.',
        ),
    ],
)
def test_invalid_configuration(kwargs: dict[str, Any], message: str):
    with pytest.raises(UserError) as exc_info:
        CompactionThreshold(**kwargs)
    assert str(exc_info.value) == message


async def test_merges_with_a_pending_manual_request():
    """Past the threshold while a `/compact` is pending, the one compaction keeps `'manual'` and its focus."""
    history: list[ModelMessage] = [
        ModelRequest(parts=[UserPromptPart('hi')]),
        ModelResponse(parts=[TextPart('hello')], usage=usage(900)),
    ]
    handler = KeepLatestTurn()
    agent = agent_with(tool_then_text(20), CompactionThreshold(), handler)

    result = await agent.run('next', message_history=history, compact={'focus': 'the decisions'})

    [request] = handler.calls
    assert (request.reason, request.focus) == ('manual', 'the decisions')
    assert [record.reason for record in result.compactions] == ['manual']


async def test_no_second_compaction_with_the_overflow_retry():
    """An attempt the threshold compacted that still overflows is compacted once more, for the retry only."""
    attempts: list[list[ModelMessage]] = []

    def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        attempts.append(messages)
        if not any(isinstance(part, ToolReturnPart) for message in messages for part in message.parts):
            return ModelResponse(parts=[ToolCallPart('lookup', {})], usage=usage(900))
        if len(attempts) == 2:
            raise ModelContextWindowExceededError('primary', 'context_length_exceeded')
        return ModelResponse(parts=[TextPart('done')], usage=usage(20))

    handler = KeepLatestTurn()
    agent = agent_with(
        FunctionModel(respond, model_name='primary', profile=ModelProfile(context_window=WINDOW)),
        CompactionThreshold(),
        handler,
    )

    result = await agent.run('hi')

    assert result.output == 'done'
    # The threshold's compaction, then the overflow's, which replaced it; the threshold isn't asked again in between.
    assert [request.reason for request in handler.calls] == ['threshold', 'context_overflow']
    assert [record.reason for record in result.compactions] == ['context_overflow']
    assert len(attempts) == 3


async def test_measures_each_fallback_candidate_against_its_own_window():
    """Under `ModelFallback`, the candidate that serves the attempt is measured with its own window."""
    calls = 0

    def large(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        nonlocal calls
        calls += 1
        if calls == 1:
            return ModelResponse(parts=[ToolCallPart('lookup', {})], usage=usage(900))
        raise ModelAPIError(model_name='large', message='rate limited')

    def small(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        return ModelResponse(parts=[TextPart('done')], usage=usage(20))

    handler = KeepLatestTurn()
    agent = Agent(
        FunctionModel(large, model_name='large', profile=ModelProfile(context_window=100_000)),
        capabilities=[
            CompactionThreshold(),
            handler,
            ModelFallback(FunctionModel(small, model_name='small', profile=ModelProfile(context_window=WINDOW))),
        ],
    )

    @agent.tool_plain
    def lookup() -> str:
        return 'found'

    result = await agent.run('hi')

    assert result.output == 'done'
    # 900 tokens is under 85% of the large model's window, so its attempt isn't compacted, and over the small one's.
    assert [request.conversation_request.model.model_name for request in handler.calls] == ['small']
    assert [(record.reason, record.model_name) for record in result.compactions] == [('threshold', 'small')]


class CompactingModel(FunctionModel):
    """A `FunctionModel` that compacts on demand like a provider's `compact_messages`, reporting the usage it read."""

    def __init__(self, respond: FunctionDef) -> None:
        super().__init__(
            respond,
            model_name='native',
            profile=ModelProfile(
                context_window=WINDOW, supports_compaction_on_demand=True, compaction_instructions='replaces_prompt'
            ),
        )
        self.compactions = 0

    async def compact_messages(
        self, request_context: ModelRequestContext, *, instructions: str | None = None
    ) -> ModelResponse:
        self.compactions += 1
        return ModelResponse(
            parts=[CompactionPart(content='native summary', provider_name=self.system)],
            usage=RequestUsage(input_tokens=900, output_tokens=30),
            model_name=self.model_name,
        )


def answer(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
    return ModelResponse(parts=[TextPart('done')], usage=usage(20))


ANSWERED_TOOL_CALL: list[ModelMessage] = [
    ModelRequest(parts=[UserPromptPart('hi')]),
    ModelResponse(parts=[ToolCallPart('lookup', {}, tool_call_id='call_1')], usage=usage(900)),
    ModelRequest(parts=[ToolReturnPart('lookup', 'found', tool_call_id='call_1')]),
]
"""A history whose last turn answers a tool call the model made with 900 tokens of context."""


async def round_trip(messages: list[ModelMessage], via: str) -> list[ModelMessage]:
    if via == 'json':
        return ModelMessagesTypeAdapter.validate_json(ModelMessagesTypeAdapter.dump_json(messages))
    if via == 'store':
        store = InMemoryConversationStore()
        await store.save(Conversation(messages=messages, conversation_id='c'))
        loaded = await store.load('c')
        assert loaded is not None
        return loaded.messages
    return messages


@pytest.mark.parametrize('via', ['memory', 'json', 'store'])
@pytest.mark.parametrize('native', [True, False], ids=['native', 'request_summary'])
async def test_no_retrigger_after_compact_history(native: bool, via: str):
    """A run continuing a compacted history doesn't compact again on the usage of a response the compaction kept.

    The kept response that made the tool call reported the 900 tokens of context from before the compaction: core
    records on the message holding the compaction's part how many responses after it were kept, which survives
    serializing the history and storing it, and the estimate doesn't anchor on them.
    """
    model = CompactingModel(answer)
    handler: AbstractCapability[Any] = NativeCompaction() if native else KeepLatestTurn()
    agent = Agent(model, capabilities=[CompactionThreshold(), handler])

    compacted = await agent.compact_history(ANSWERED_TOOL_CALL)
    [record] = compacted.compactions
    assert record.handler == ('native' if native else 'keep_latest_turn')
    messages = compacted.all_messages()
    # The history it stands for, the part's message, then the tool call it kept and its result.
    assert [type(message).__name__ for message in messages] == [
        'ModelRequest',
        'ModelResponse' if native else 'ModelRequest',
        'ModelResponse',
        'ModelRequest',
    ]
    marks: dict[str, int | bool] = {'compaction_kept_responses': 1}
    if native:
        # A response that's only a compaction leaves behind just its summary.
        marks = {'context_input_tokens': 0, **marks}
    else:
        marks = {'compaction_marker': True, **marks}
    assert messages[1].metadata == {'__pydantic_ai__': marks}

    result = await agent.run(message_history=await round_trip(messages, via))

    assert result.output == 'done'
    assert result.compactions == []
    assert model.compactions == (1 if native else 0)


async def test_a_fresh_response_after_a_kept_tail_that_starts_with_a_request_is_an_anchor():
    """The kept responses are counted, not the kept messages, as requests are merged for sending.

    The summary's request and the kept user prompt after it are sent as one request. Had the count been of messages,
    it would reach one past the kept tail there, and the fresh response that went over the threshold again would be
    skipped.
    """
    calls = 0

    def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        nonlocal calls
        calls += 1
        if calls == 1:
            return ModelResponse(parts=[ToolCallPart('lookup', {})], usage=usage(950))
        return ModelResponse(parts=[TextPart('done')], usage=usage(20))

    history: list[ModelMessage] = [
        ModelRequest(parts=[UserPromptPart('hi')]),
        ModelResponse(parts=[TextPart('hello')], usage=usage(900)),
        ModelRequest(parts=[UserPromptPart('next')]),
    ]
    model = FunctionModel(respond, model_name='primary', profile=ModelProfile(context_window=WINDOW))
    agent = agent_with(model, CompactionThreshold(), KeepLatestTurn(keep=3))
    compacted = (await agent.compact_history(history)).all_messages()
    assert [type(message).__name__ for message in compacted] == [
        'ModelRequest',
        'ModelRequest',
        'ModelResponse',
        'ModelRequest',
    ]

    result = await agent.run(message_history=compacted)

    assert result.output == 'done'
    # Not on the kept response's 900 tokens, but on the fresh response's 950.
    assert [record.reason for record in result.compactions] == ['threshold']


async def test_no_retrigger_after_compact_history_kept_the_last_answer():
    """The request `compact_history()` adds to compact with is removed afterwards, and so isn't counted as kept."""
    history: list[ModelMessage] = [
        ModelRequest(parts=[UserPromptPart('hi')]),
        ModelResponse(parts=[TextPart('hello')], usage=usage(900)),
    ]
    agent = Agent(CompactingModel(answer), capabilities=[CompactionThreshold(), KeepLatestTurn(keep=2)])

    messages = (await agent.compact_history(history)).all_messages()

    assert messages == [
        history[0],
        ModelRequest(
            parts=[CompactionPart(content='summary for native')],
            metadata={'__pydantic_ai__': {'compaction_marker': True, 'compaction_kept_responses': 1}},
        ),
        history[1],
    ]
    result = await agent.run('next', message_history=messages)
    assert result.output == 'done'
    assert result.compactions == []


async def test_no_retrigger_on_the_text_of_the_history_a_summary_stands_for():
    """Without a response to anchor on, the estimate counts the messages from the summary on, not the ones it kept ahead.

    The compaction keeps the history it stands for ahead of its summary, which is over the threshold on its text alone.
    The only response after the summary is the one it kept, which measured the history before it, so there's no anchor.
    """
    history: list[ModelMessage] = [
        ModelRequest(parts=[UserPromptPart('x' * 4 * WINDOW)]),
        *ANSWERED_TOOL_CALL[1:],
    ]
    handler = KeepLatestTurn()
    agent = Agent(CompactingModel(answer), capabilities=[CompactionThreshold(), handler])
    compacted = (await agent.compact_history(history)).all_messages()
    assert compacted[0] == history[0]

    result = await agent.run(message_history=compacted)

    assert result.output == 'done'
    assert result.compactions == []
    assert len(handler.calls) == 1


async def test_kept_response_measures_the_history_before_the_compaction():
    """Without the record of what it kept, the kept response's usage would be read as the compacted history's size."""
    model = CompactingModel(answer)
    agent = Agent(model, capabilities=[CompactionThreshold(), KeepLatestTurn()])
    compacted = (await agent.compact_history(ANSWERED_TOOL_CALL)).all_messages()
    # Keep the marker, drop only the record of the responses it kept.
    compacted[1].metadata = {'__pydantic_ai__': {'compaction_marker': True}}

    result = await agent.run(message_history=compacted)

    assert [record.reason for record in result.compactions] == ['threshold']


async def test_a_response_before_the_latest_compaction_is_no_anchor():
    """A response before the latest compaction measured the history it replaced, so the estimate doesn't start there."""
    history: list[ModelMessage] = [
        ModelRequest(parts=[UserPromptPart('hi')]),
        ModelResponse(parts=[TextPart('hello')], usage=usage(900)),
        ModelRequest(parts=[CompactionPart(content='summary'), UserPromptPart('next')]),
    ]
    handler = KeepLatestTurn()
    result = await agent_with(tool_then_text(20), CompactionThreshold(), handler).run(message_history=history)

    assert result.compactions == []
    assert handler.calls == []
