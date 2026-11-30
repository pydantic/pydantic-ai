"""`SummarizingCompaction` on a history from a `ConversationStore`, which keeps every message a summary replaced."""

from __future__ import annotations

import re
from dataclasses import replace
from typing import Any

import pytest
from inline_snapshot import snapshot

from pydantic_ai import Agent, Conversation
from pydantic_ai.conversation_store import InMemoryConversationStore
from pydantic_ai.messages import (
    CompactionPart,
    ModelMessage,
    ModelRequest,
    ModelResponse,
    SystemPromptPart,
    TextPart,
    ToolCallPart,
    ToolReturnPart,
    UserPromptPart,
)
from pydantic_ai.models.function import AgentInfo, FunctionModel
from pydantic_ai_harness.compaction import SummarizingCompaction
from pydantic_ai_harness.compaction._stored_summaries import REPLAY_METADATA_KEY


def _label(message: ModelMessage) -> str:
    """A short label for each part of *message*, to compare what the model was sent."""
    labels: list[str] = []
    for part in message.parts:
        if isinstance(part, CompactionPart):
            labels.append(f'summary:{part.content}')
        elif isinstance(part, UserPromptPart | SystemPromptPart | TextPart):
            labels.append(f'{part.part_kind}:{part.content}')
        else:
            labels.append(part.part_kind)
    return f'{message.kind}({", ".join(labels)})'


class _Chat:
    """An agent and a summarizer, both `FunctionModel`s, recording every summary prompt and what the agent was sent."""

    def __init__(self, *, tools: bool = False, system_prompt: str | None = None, **compaction: Any) -> None:
        self.tools = tools
        self.prompts: list[str] = []
        self.sent: list[list[str]] = []
        compaction = {'max_messages': 6, 'keep_messages': 2, **compaction}
        self.agent = Agent(
            FunctionModel(self._reply),
            system_prompt=system_prompt or (),
            capabilities=[SummarizingCompaction(FunctionModel(self._summarize), **compaction)],
        )

        @self.agent.tool_plain
        def look_up(query: str) -> str:
            return f'the result for {query}'

    def _summarize(self, messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        request = messages[-1]
        assert isinstance(request, ModelRequest)
        prompt = request.parts[-1]
        assert isinstance(prompt, UserPromptPart) and isinstance(prompt.content, str)
        self.prompts.append(prompt.content)
        return ModelResponse(parts=[TextPart(f'summary {len(self.prompts)}')])

    def _reply(self, messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        self.sent.append([_label(message) for message in messages])
        last = messages[-1]
        if self.tools and not any(isinstance(part, ToolReturnPart) for part in last.parts):
            return ModelResponse(parts=[ToolCallPart('look_up', {'query': f'step {len(self.sent)}'})])
        return ModelResponse(parts=[TextPart(f'answer {len(self.sent)}')])

    async def run_with_store(self, turns: int) -> list[list[str]]:
        """Load, run and save each turn with a store; the summary prompts of each run."""
        store = InMemoryConversationStore()
        per_run: list[list[str]] = []
        for turn in range(turns):
            conversation = await store.load('chat') or Conversation(conversation_id='chat')
            before = len(self.prompts)
            result = await self.agent.run(f'question {turn}', conversation=conversation)
            await store.save(result)
            per_run.append(self.prompts[before:])
        return per_run

    async def run_with_all_messages(self, turns: int) -> list[list[str]]:
        """Pass each run's `all_messages()` into the next; the summary prompts of each run."""
        history: list[ModelMessage] = []
        per_run: list[list[str]] = []
        for turn in range(turns):
            before = len(self.prompts)
            result = await self.agent.run(f'question {turn}', message_history=history)
            history = result.all_messages()
            per_run.append(self.prompts[before:])
        return per_run


def _read(prompts: list[str]) -> list[int]:
    """How many transcript messages each summary prompt reads."""
    return [prompt.count('<message role=') for prompt in prompts]


@pytest.mark.parametrize(
    'options',
    [
        pytest.param({}, id='incremental'),
        pytest.param({'incremental': False}, id='not-incremental'),
        pytest.param({'system_prompt': 'Be brief.', 'receipts': True}, id='system-prompt-and-receipts'),
        pytest.param({'tools': True, 'system_prompt': 'Be brief.'}, id='tools'),
        pytest.param({'tools': True, 'keep_tokens': 60}, id='twice-in-a-run'),
    ],
)
async def test_a_store_summarizes_no_more_than_passing_all_messages_back(options: dict[str, Any]) -> None:
    """A stored conversation is read from its newest summary on, as the history it left, not summarized again.

    Every run makes the summary requests a run given the previous one's `all_messages()` makes, with the same
    prompts, and the agent is sent the same history.
    """
    stored, passed = _Chat(**options), _Chat(**options)

    with_store = await stored.run_with_store(8)
    with_all_messages = await passed.run_with_all_messages(8)

    assert with_store == with_all_messages
    assert stored.sent == passed.sent


async def test_a_store_summary_reads_as_many_messages_each_time() -> None:
    """Each summary reads the turns since the last one, not every turn the conversation had."""
    chat = _Chat()

    per_run = await chat.run_with_store(8)

    assert [_read(prompts) for prompts in per_run] == snapshot([[], [], [], [5], [], [5], [], [5]])


async def _stored_history(chat: _Chat, turns: int) -> list[ModelMessage]:
    store = InMemoryConversationStore()
    for turn in range(turns):
        conversation = await store.load('chat') or Conversation(conversation_id='chat')
        await store.save(await chat.agent.run(f'question {turn}', conversation=conversation))
    conversation = await store.load('chat')
    assert conversation is not None
    return conversation.messages


def _summary_index(messages: list[ModelMessage]) -> int:
    return next(
        index
        for index, message in enumerate(messages)
        if any(isinstance(part, CompactionPart) for part in message.parts)
    )


def _edited(messages: list[ModelMessage]) -> list[ModelMessage]:
    """An answer before the summary changed."""
    index = next(index for index, message in enumerate(messages) if isinstance(message, ModelResponse))
    return [*messages[:index], ModelResponse(parts=[TextPart('a different answer')]), *messages[index + 1 :]]


def _dropped(messages: list[ModelMessage]) -> list[ModelMessage]:
    """A question before the summary removed, with its answer."""
    return [*messages[:2], *messages[4:]]


def _inserted(messages: list[ModelMessage]) -> list[ModelMessage]:
    """A turn the summary didn't replace inserted before it."""
    index = _summary_index(messages)
    turn = [ModelRequest(parts=[UserPromptPart('an inserted question')]), ModelResponse(parts=[TextPart('ok')])]
    return [*messages[:index], *turn, *messages[index:]]


def _unrecorded(messages: list[ModelMessage]) -> list[ModelMessage]:
    """The summary as a release before this one wrote it, without the record of what it replaced."""
    out: list[ModelMessage] = []
    for message in messages:
        parts = [
            replace(part, metadata={k: v for k, v in part.metadata.items() if k != REPLAY_METADATA_KEY})
            if isinstance(part, CompactionPart) and part.metadata
            else part
            for part in message.parts
        ]
        out.append(replace(message, parts=parts))  # pyright: ignore[reportArgumentType]
    return out


async def test_an_unchanged_stored_history_is_read_from_its_summary() -> None:
    chat = _Chat()
    history = await _stored_history(chat, 4)
    before = len(chat.prompts)

    await chat.agent.run('question 4', message_history=history)

    # The history the summary left is under the trigger, so no summary is written, and the agent isn't sent the
    # messages the summary replaced.
    assert chat.prompts[before:] == []
    assert not any('question 1' in label for label in chat.sent[-1])


def _cut(messages: list[ModelMessage]) -> list[ModelMessage]:
    """The messages after the summary that its compaction kept removed."""
    return messages[: _summary_index(messages) + 1]


def _with_record(change: Any) -> Any:
    """A change to the newest summary's record, as an application or a later release could have stored it."""

    def changed(messages: list[ModelMessage]) -> list[ModelMessage]:
        index = max(
            index
            for index, message in enumerate(messages)
            if any(isinstance(part, CompactionPart) for part in message.parts)
        )
        message = messages[index]
        parts = [
            replace(part, metadata={**part.metadata, REPLAY_METADATA_KEY: change(part.metadata[REPLAY_METADATA_KEY])})
            if isinstance(part, CompactionPart) and part.metadata
            else part
            for part in message.parts
        ]
        return [*messages[:index], replace(message, parts=parts), *messages[index + 1 :]]  # pyright: ignore[reportArgumentType]

    return changed


_UNREADABLE_RECORDS = {
    'not-a-dict': lambda record: 'record',
    'given-not-a-list': lambda record: {**record, 'given': 'digests'},
    'given-not-digests': lambda record: {**record, 'given': [1, *record['given'][1:]]},
    'size-not-a-number': lambda record: {**record, 'size': 'many'},
    'size-too-small': lambda record: {**record, 'size': 0},
    'size-too-large': lambda record: {**record, 'size': record['size'] + 1},
    'base-not-a-digest': lambda record: {**record, 'base': 1},
    'base-not-stored': lambda record: {**record, 'base': '0' * 32},
    'left-not-a-list': lambda record: {**record, 'left': 'parts'},
    'left-not-dicts': lambda record: {**record, 'left': ['part', *record['left']]},
    'left-unknown-kind': lambda record: {**record, 'left': [{'kind': 'other'}, *record['left']]},
    'left-without-digest': lambda record: {**record, 'left': [{'kind': 'added'}, *record['left']]},
    'left-index-out-of-range': lambda record: {
        **record,
        'left': [{'kind': 'given', 'index': record['size'], 'digest': '0' * 32}, *record['left']],
    },
    'left-without-summary': lambda record: {
        **record,
        'left': [item for item in record['left'] if item['kind'] != 'summary'],
    },
}


@pytest.mark.parametrize(
    'change',
    [
        _edited,
        _dropped,
        _inserted,
        _cut,
        _unrecorded,
        *(pytest.param(_with_record(change), id=name) for name, change in _UNREADABLE_RECORDS.items()),
    ],
)
async def test_a_history_that_doesnt_match_its_summary_is_compacted_as_it_is(change: Any) -> None:
    """A stored history that isn't exactly what the summary records is summarized whole, as before."""
    chat = _Chat()
    history = change(await _stored_history(chat, 4))
    before = len(chat.prompts)

    await chat.agent.run('question 4', message_history=history)

    [prompt] = chat.prompts[before:]
    # The messages before the summary are read again, so none is left out.
    assert re.search(r'question 2', prompt)
    if change is _inserted:
        assert 'an inserted question' in prompt
