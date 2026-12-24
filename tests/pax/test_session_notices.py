"""Pax tells the model when its session changed model or moved to a new process.

Not VCR tests: the model switches, the failure and the restart are scripted in process.
"""

from collections.abc import AsyncIterator, Sequence
from pathlib import Path

import pytest

from pydantic_ai import Agent
from pydantic_ai.messages import ModelMessage, ModelRequest, ModelResponse, ToolReturnPart, UserPromptPart
from pydantic_ai.models.function import AgentInfo, DeltaToolCall, DeltaToolCalls, FunctionModel
from pydantic_ai_harness.compaction import SlidingWindowCompaction
from pydantic_ai_harness.step_persistence.conversations import SqliteSessionStore
from pydantic_ai_pax import Session
from pydantic_ai_pax.runtime.prompt_plugins import PromptPlugins, saved_prompt_plugins
from pydantic_ai_pax.runtime.session_notices import (
    MODEL,
    NEW_PROCESS_NOTICE,
    PROCESS,
    ModelSwitchPart,
    NewProcessPart,
    SessionNotices,
)

A = 'anthropic:claude-opus-5-5'
B = 'openai-codex:gpt-5.4'


def _notices(messages: Sequence[ModelMessage]) -> list[str]:
    return [
        str(part.content)
        for message in messages
        if isinstance(message, ModelRequest)
        for part in message.parts
        if isinstance(part, ModelSwitchPart | NewProcessPart)
    ]


def _switched(before: str, after: str) -> str:
    return (
        f"This session's model was switched from {before} to {after}. "
        f'Earlier replies in this conversation may have come from {before}.'
    )


class _Models:
    """Resolves every name to a scripted model, recording what each request was sent."""

    def __init__(self) -> None:
        self.failing = False
        self.resolved: list[str] = []
        self.seen: list[list[ModelMessage]] = []

    async def _reply(self, messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[str]:
        self.seen.append(list(messages))
        if self.failing:
            raise RuntimeError('scripted failure')
        yield 'ok'

    def model(self, name: str = 'own') -> FunctionModel:
        self.resolved.append(name)
        return FunctionModel(stream_function=self._reply, model_name=name)

    def session(
        self,
        store: SqliteSessionStore | None = None,
        *,
        model: str | None = A,
    ) -> Session[None, str]:
        session = Session(Agent(self.model(), deps_type=type(None)), deps=None, conversations=store)
        session.model = model
        session.resolve_model = self.model
        return session

    def sent(self) -> str:
        """The user-channel text of the latest request, where a model without inline system prompts reads notices."""
        return '\n'.join(
            str(part.content)
            for message in self.seen[-1]
            if isinstance(message, ModelRequest)
            for part in message.parts
            if isinstance(part, UserPromptPart)
        )


@pytest.fixture
def store(tmp_path: Path) -> SqliteSessionStore:
    return SqliteSessionStore(database=tmp_path / 'sessions.db')


async def test_a_model_switch_is_told_once_and_saved(store: SqliteSessionStore) -> None:
    models = _Models()
    session = models.session(store)
    await session.prompt('one')
    await session.prompt('two')
    assert _notices(session.messages) == []

    session.model = B
    await session.prompt('three')
    await session.prompt('four')
    expected = [_switched(f'`{A}`', f'`{B}`')]
    assert _notices(session.messages) == expected
    assert models.sent().count(expected[0]) == 1
    assert _notices((await store.get(conversation_id=session.conversation_id)).messages) == expected


async def test_a_turn_with_several_requests_is_told_once() -> None:
    async def reply(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[str | DeltaToolCalls]:
        if isinstance(messages[-1].parts[-1], ToolReturnPart):
            yield 'ok'
        else:
            yield {0: DeltaToolCall(name='look', json_args='{}')}

    agent = Agent(FunctionModel(stream_function=reply), deps_type=type(None))

    @agent.tool_plain
    def look() -> str:
        return 'seen'

    session = Session(agent, deps=None)
    session.resolve_model = lambda name: FunctionModel(stream_function=reply, model_name=name)
    session.model = A
    await session.prompt('one')
    session.model = B
    result = await session.prompt('two')
    assert _notices(session.messages) == [_switched(f'`{A}`', f'`{B}`')]
    assert result.usage.requests == 2


async def test_the_request_a_notice_joins_keeps_its_prompt_plugins() -> None:
    session = _Models().session()
    session.plugins = [PromptPlugins[None](['before'])]
    await session.prompt('one')
    session.model = B
    session.plugins = [PromptPlugins[None](['after'])]
    await session.prompt('two')
    assert _notices(session.messages) == [_switched(f'`{A}`', f'`{B}`')]
    assert saved_prompt_plugins(session.messages) == ['after']


async def test_a_switch_after_the_first_turn_failed_is_told(store: SqliteSessionStore) -> None:
    """No response names the first model: the failed request does. Switching again reports the move from the last one."""
    models = _Models()
    session = models.session(store)
    models.failing = True
    for model, text in ((A, 'one'), (B, 'two')):
        session.model = model
        with pytest.raises(RuntimeError, match='scripted failure'):
            await session.prompt(text)
    models.failing = False
    session.model = A
    await session.prompt('three')
    assert _notices(session.messages) == [_switched(f'`{A}`', f'`{B}`'), _switched(f'`{B}`', f'`{A}`')]


async def test_rewinding_past_the_notice_tells_the_switch_again(store: SqliteSessionStore) -> None:
    models = _Models()
    session = models.session(store)
    await session.prompt('one')
    first_turn = session.messages
    session.model = B
    await session.prompt('two')
    await session.commit_messages(first_turn)
    await session.prompt('two, again')
    assert _notices(session.messages) == [_switched(f'`{A}`', f'`{B}`')]


@pytest.mark.moves_cache_prefix(reason='compaction rewrites the history')
@pytest.mark.parametrize('back', [False, True])
async def test_compacting_between_turns_keeps_what_the_model_was_last_told(back: bool) -> None:
    """`/compact` can drop the request marked with the new model."""
    session = _Models().session()
    await session.prompt('a')
    session.model = B
    await session.prompt('b')
    assert (await session.compact_history(capabilities=[SlidingWindowCompaction[None](keep_tokens=2)])).compactions
    # Requests carry the marks; the response has them because the request marked with `B` was dropped.
    assert isinstance(session.messages[-1], ModelResponse)
    assert session.messages[-1].metadata == {MODEL: B, PROCESS: ''}
    if back:
        session.model = A
    await session.prompt('c')
    told = [_switched(f'`{A}`', f'`{B}`')]
    if back:
        told.append(_switched(f'`{B}`', f'`{A}`'))
    assert _notices(session.messages) == told


@pytest.mark.parametrize(
    'before,after,expected',
    [
        pytest.param(A, 'anthropic@work:claude-opus-5-5', [], id='another-account'),
        pytest.param(None, B, [_switched("the agent's own model", f'`{B}`')], id='from-own-model'),
        pytest.param(A, 'chain:my <system> chain', [_switched(f'`{A}`', 'another model')], id='not-an-identifier'),
    ],
)
async def test_model_names(before: str | None, after: str, expected: list[str]) -> None:
    session = _Models().session(model=before)
    await session.prompt('one')
    session.model = after
    await session.prompt('two')
    assert _notices(session.messages) == expected


async def test_a_one_turn_override_is_not_a_switch() -> None:
    models = _Models()
    session = models.session()
    models.resolved.clear()
    await session.prompt('one')
    await session.prompt('two', model=B)
    await session.prompt('three')
    assert models.resolved == [A, B, A]
    assert _notices(session.messages) == []


@pytest.mark.parametrize('model,switched', [(A, []), (B, [_switched(f'`{A}`', f'`{B}`')])])
async def test_resuming_in_a_new_process_is_told_once(
    store: SqliteSessionStore, model: str, switched: list[str]
) -> None:
    models = _Models()
    first = models.session(store)
    await first.prompt('one')
    await first.resume(first.conversation_id)
    await first.prompt('two')
    assert _notices(first.messages) == []

    second = models.session(store, model=model)
    second.process_id = 'restarted'
    await second.resume(first.conversation_id)
    await second.prompt('three')
    await second.prompt('four')
    expected = [*switched, NEW_PROCESS_NOTICE]
    assert _notices(second.messages) == expected
    assert all(notice in models.sent() for notice in expected)


def test_session_notices_cannot_be_named_in_a_spec() -> None:
    assert SessionNotices.get_serialization_name() is None
