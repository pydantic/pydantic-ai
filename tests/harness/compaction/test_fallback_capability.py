"""`FallbackCompaction` as a chain of `compact_history` handlers, through real agent requests."""

from dataclasses import dataclass, field

import pytest

from pydantic_ai import Agent, RunContext
from pydantic_ai.capabilities import AbstractCapability, CompactionRequest, CompactionResult, CompactionThreshold
from pydantic_ai.exceptions import ModelAPIError, UnexpectedModelBehavior
from pydantic_ai.messages import (
    CompactionPart,
    ModelMessage,
    ModelRequest,
    ModelRequestPart,
    ModelResponse,
    TextPart,
    UserPromptPart,
)
from pydantic_ai.models import Model
from pydantic_ai.models.test import TestModel
from pydantic_ai_harness.compaction import FallbackCompaction, SummarizingCompaction, compact_now, pin


def history() -> list[ModelMessage]:
    return [ModelRequest.user_text_prompt('old ' * 100), ModelResponse(parts=[TextPart('reply')])]


@dataclass
class Tail(AbstractCapability[None]):
    """Keeps the request being answered after a note, recording each request's model and focus."""

    calls: list[tuple[Model, str | None]] = field(default_factory=list[tuple[Model, str | None]])

    async def compact_history(self, ctx: RunContext[None], request: CompactionRequest) -> CompactionResult | None:
        self.calls.append((request.conversation_request.model, request.focus))
        part = CompactionPart(content='Earlier messages were left out.')
        return CompactionResult(
            messages=[ModelRequest(parts=[part]), request.messages[-1]], part=part, handler='tail', kept_from=1
        )


@dataclass
class Decline(AbstractCapability[None]):
    calls: int = 0

    async def compact_history(self, ctx: RunContext[None], request: CompactionRequest) -> CompactionResult | None:
        self.calls += 1
        return None


@dataclass
class Fail(AbstractCapability[None]):
    error: Exception

    async def compact_history(self, ctx: RunContext[None], request: CompactionRequest) -> CompactionResult | None:
        raise self.error


async def test_compacts_only_when_asked() -> None:
    tail = Tail()
    agent = Agent(TestModel(), deps_type=type(None), capabilities=[FallbackCompaction(fallback_chain=[tail])])
    result = await agent.run('new', message_history=history())
    assert tail.calls == []
    assert len(result.all_messages()) == 4

    result = await agent.run('new', message_history=history(), compact={'focus': 'the plan'})
    [(model, focus)] = tail.calls
    assert focus == 'the plan'
    assert model.model_name == 'test'
    assert [record.handler for record in result.compactions] == ['tail']


async def test_a_declining_strategy_leaves_the_request_to_the_next() -> None:
    decline, tail = Decline(), Tail()
    agent = Agent(
        TestModel(),
        deps_type=type(None),
        capabilities=[CompactionThreshold(tokens=1), FallbackCompaction(fallback_chain=[decline, tail])],
    )
    result = await agent.run('new', message_history=history())
    assert decline.calls == 1
    assert len(tail.calls) == 1
    assert len(result.all_messages()) == 3


async def test_a_failing_strategy_falls_back_and_the_last_error_is_raised() -> None:
    tail = Tail()
    chain = FallbackCompaction(fallback_chain=[Fail(ModelAPIError('test', 'unavailable')), tail])
    result = await Agent(TestModel(), deps_type=type(None), capabilities=[CompactionThreshold(tokens=1), chain]).run(
        'new', message_history=history()
    )
    assert len(tail.calls) == 1
    assert [record.handler for record in result.compactions] == ['tail']

    failing = FallbackCompaction(
        fallback_chain=[Fail(ModelAPIError('test', 'first')), Fail(UnexpectedModelBehavior('second'))]
    )
    with pytest.raises(UnexpectedModelBehavior, match='second'):
        await compact_now(failing, history(), model=TestModel())


async def test_a_manual_summary_failure_falls_back_to_the_next_strategy() -> None:
    """A `'manual'` compaction raises the summary's failure, which `fallback_on` catches by default."""
    tail = Tail()
    summarizer = SummarizingCompaction(TestModel(custom_output_text='   '), keep_messages=1, retries=0)
    compacted = await compact_now(FallbackCompaction(fallback_chain=[summarizer, tail]), history(), model=TestModel())
    assert len(tail.calls) == 1
    assert isinstance(compacted[0].parts[0], CompactionPart)


async def test_pins_survive_and_compacted_history_persists() -> None:
    pinned = pin('durable state')
    messages = [ModelRequest(parts=[pinned]), *history()]
    summarizer = SummarizingCompaction(TestModel(custom_output_text='summary'), keep_messages=1)
    agent = Agent(TestModel(), capabilities=[CompactionThreshold(tokens=1), FallbackCompaction([summarizer])])
    result = await agent.run('new', message_history=messages)
    persisted = result.all_messages()
    # The summary is where the compacted history starts, and the pin follows it, once.
    assert _pinned_layout(persisted, pinned) == ['summary', 'pin', 'new', 'response']
    assert all(message not in persisted for message in history())
    next_result = await agent.run('next', message_history=persisted)
    assert _pinned_layout(next_result.all_messages(), pinned) == ['summary', 'pin', 'next', 'response']


def _pinned_layout(messages: list[ModelMessage], pinned: ModelRequestPart) -> list[str]:
    """What each message is: the summary, the pin alone, a prompt, or a response."""
    layout: list[str] = []
    for message in messages:
        if isinstance(message, ModelResponse):
            layout.append('response')
        elif message.parts == [pinned]:
            layout.append('pin')
        elif [type(part) for part in message.parts] == [CompactionPart]:
            layout.append('summary')
        else:
            assert pinned not in message.parts, 'the pin is in its own request, once'
            [prompt] = message.parts
            assert isinstance(prompt, UserPromptPart)
            layout.append(str(prompt.content))
    return layout


@pytest.mark.parametrize(
    'tokens,fraction,window,fallback',
    [
        (0, None, None, 100),
        (1, 0.5, None, 100),
        (None, 0.0, None, 100),
        (None, 1.1, None, 100),
        (None, float('nan'), None, 100),
        (None, None, 0, 100),
        (None, None, None, 0),
    ],
)
def test_invalid_background_triggers(
    tokens: int | None, fraction: float | None, window: int | None, fallback: int
) -> None:
    with pytest.raises(ValueError):
        FallbackCompaction(
            fallback_chain=[Tail()],
            max_tokens=tokens,
            max_fraction=fraction,
            context_window=window,
            fallback_context_window=fallback,
            background_start=0.5,
        )
