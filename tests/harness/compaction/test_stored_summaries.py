"""`SummarizingCompaction` on a history from a `ConversationStore`, which keeps every message a summary replaced."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import replace
from typing import NotRequired

import pytest
from inline_snapshot import snapshot
from typing_extensions import TypedDict

from pydantic_ai import Agent, Conversation, RunContext
from pydantic_ai.capabilities import AbstractCapability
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
    sanitize_messages,
)
from pydantic_ai.models import ModelRequestContext
from pydantic_ai.models.function import AgentInfo, FunctionModel
from pydantic_ai_harness.compaction import SummarizingCompaction
from tests.function_model_prefix import COMPACTION_REWRITES_HISTORY

pytestmark = pytest.mark.moves_cache_prefix(reason=COMPACTION_REWRITES_HISTORY)

_RESERVED = '__pydantic_ai__'
"""The reserved `CompactionPart.metadata` namespace a summary's replay record is kept in."""

_RECORD = 'pydantic-ai-harness.compaction.summary.replay.v1'
"""The key of a summary's replay record in that namespace, as stored."""


class _Options(TypedDict, total=False):
    """How a `_Chat` is set up: its tools and system prompt, and the `SummarizingCompaction` options it varies."""

    tools: bool
    system_prompt: str
    incremental: bool
    receipts: bool
    keep_tokens: int


class _ReplayRecord(TypedDict):
    """A summary's replay record, as stored."""

    given: list[str]
    size: int
    left: list[dict[str, object]]
    base: NotRequired[str]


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


class _Redact(AbstractCapability[None]):
    """Redacts `secret` from the user prompts this request is sent, leaving the run's history as it is."""

    async def before_model_request(
        self, ctx: RunContext[None], request_context: ModelRequestContext
    ) -> ModelRequestContext:
        messages = [
            replace(
                message,
                parts=[
                    replace(part, content=part.content.replace('secret', '[redacted]'))
                    if isinstance(part, UserPromptPart) and isinstance(part.content, str)
                    else part
                    for part in message.parts
                ],
            )
            if isinstance(message, ModelRequest)
            else message
            for message in request_context.messages
        ]
        return replace(request_context, messages=messages)


class _Chat:
    """An agent and a summarizer, both `FunctionModel`s, recording every summary prompt and what the agent was sent."""

    def __init__(self, options: _Options | None = None, *, redact: bool = False) -> None:
        options = options or {}
        self.tools = options.get('tools', False)
        self.prompts: list[str] = []
        self.sent: list[list[str]] = []
        compaction = SummarizingCompaction[None](
            FunctionModel(self._summarize),
            max_messages=6,
            keep_messages=2,
            keep_tokens=options.get('keep_tokens'),
            incremental=options.get('incremental', True),
            receipts=options.get('receipts', False),
        )
        self.agent = Agent(
            FunctionModel(self._reply),
            deps_type=type(None),
            system_prompt=options.get('system_prompt', ()),
            capabilities=[_Redact(), compaction] if redact else [compaction],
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

    async def stored_history(self, turns: int) -> list[ModelMessage]:
        """The history a store holds after *turns* runs."""
        store = InMemoryConversationStore()
        for turn in range(turns):
            conversation = await store.load('chat') or Conversation(conversation_id='chat')
            await store.save(await self.agent.run(f'question {turn}', conversation=conversation))
        conversation = await store.load('chat')
        assert conversation is not None
        return conversation.messages


def _read(prompts: list[str]) -> list[int]:
    """How many transcript messages each summary prompt reads."""
    return [prompt.count('<message role=') for prompt in prompts]


def _was_summarized_again(chat: _Chat, before: int) -> bool:
    """Whether the run read the messages the stored summary replaced again, rather than from that summary on."""
    return any('question 1' in prompt for prompt in chat.prompts[before:])


@pytest.mark.parametrize(
    'options',
    [
        pytest.param(_Options(), id='incremental'),
        pytest.param(_Options(incremental=False), id='not-incremental'),
        pytest.param(_Options(system_prompt='Be brief.', receipts=True), id='system-prompt-and-receipts'),
        pytest.param(_Options(tools=True, system_prompt='Be brief.'), id='tools'),
        pytest.param(_Options(tools=True, keep_tokens=60), id='twice-in-a-run'),
    ],
)
async def test_a_store_summarizes_no_more_than_passing_all_messages_back(options: _Options) -> None:
    """A stored conversation is read from its newest summary on, as the history it left, not summarized again.

    Every run makes the summary requests a run given the previous one's `all_messages()` makes, with the same
    prompts, and the agent is sent the same history.
    """
    stored, passed = _Chat(options), _Chat(options)

    with_store = await stored.run_with_store(8)
    with_all_messages = await passed.run_with_all_messages(8)

    assert with_store == with_all_messages
    assert stored.sent == passed.sent


async def test_a_store_summary_reads_as_many_messages_each_time() -> None:
    """Each summary reads the turns since the last one, not every turn the conversation had."""
    chat = _Chat()

    per_run = await chat.run_with_store(8)

    assert [_read(prompts) for prompts in per_run] == snapshot([[], [], [], [5], [], [5], [], [5]])


def _summary_index(messages: list[ModelMessage]) -> int:
    return max(
        index
        for index, message in enumerate(messages)
        if any(isinstance(part, CompactionPart) for part in message.parts)
    )


def _summary(messages: list[ModelMessage]) -> CompactionPart:
    [summary] = [part for part in messages[_summary_index(messages)].parts if isinstance(part, CompactionPart)]
    return summary


def _record(messages: list[ModelMessage]) -> _ReplayRecord:
    summary = _summary(messages)
    assert summary.metadata is not None
    return summary.metadata[_RESERVED][_RECORD]


async def test_a_summary_records_the_history_it_replaced() -> None:
    """The record names a digest of each part the compaction was given and how the history it left is made of them."""
    history = await _Chat().stored_history(4)

    assert _record(history) == snapshot(
        {
            'given': [
                '38c892a72a4dee8c7cbfda47190fd8a3',
                'ee8f6a961a6c6320bba87cdaf4217100',
                'c7605177927485149af9c9748b9654b5',
                '4fca54abfd6cbaa72c3191ee5ed527d3',
                'b44f246de972d985492af8109fb71c4d',
                '1dc711cdba2b1d27dd58c092cb201928',
                '5e80c84699b907fa2c197a3441ea1643',
            ],
            'size': 7,
            'left': [
                {'kind': 'given', 'index': 0, 'digest': '38c892a72a4dee8c7cbfda47190fd8a3'},
                {'kind': 'summary'},
                {'kind': 'given', 'index': 5, 'digest': '1dc711cdba2b1d27dd58c092cb201928'},
                {'kind': 'given', 'index': 6, 'digest': '5e80c84699b907fa2c197a3441ea1643'},
            ],
        }
    )


async def test_an_unchanged_stored_history_is_read_from_its_summary() -> None:
    chat = _Chat()
    history = await chat.stored_history(4)
    before = len(chat.prompts)

    await chat.agent.run('question 4', message_history=history)

    # The history the summary left is under the trigger, so no summary is written, and the agent isn't sent the
    # messages the summary replaced.
    assert chat.prompts[before:] == []
    assert not any('question 1' in label for label in chat.sent[-1])


async def test_a_request_only_redaction_survives_reading_from_the_summary() -> None:
    """An earlier hook's change to this request's messages alone stays when the history is read from the summary."""
    chat = _Chat(redact=True)
    history = await chat.stored_history(4)

    result = await chat.agent.run('question 4 with a secret', message_history=history)

    assert 'request(user-prompt:question 4 with a [redacted])' in chat.sent[-1]
    assert not any('question 1' in label for label in chat.sent[-1])
    # The run's history keeps the prompt as it was given.
    assert any(
        isinstance(part, UserPromptPart) and part.content == 'question 4 with a secret'
        for message in result.all_messages()
        for part in message.parts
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


def _cut(messages: list[ModelMessage]) -> list[ModelMessage]:
    """The messages after the summary that its compaction kept removed."""
    return messages[: _summary_index(messages) + 1]


def _with_metadata(messages: list[ModelMessage], metadata: dict[str, object]) -> list[ModelMessage]:
    """*messages*, with the newest summary's metadata replaced by *metadata*."""
    index = _summary_index(messages)
    message = messages[index]
    summary = _summary(messages)
    changed = replace(
        message, parts=[replace(summary, metadata=metadata) if part is summary else part for part in message.parts]
    )
    return [*messages[:index], changed, *messages[index + 1 :]]


def _unrecorded(messages: list[ModelMessage]) -> list[ModelMessage]:
    """The summary as a release before this one wrote it, without the record of what it replaced."""
    metadata = _summary(messages).metadata
    assert metadata is not None
    return _with_metadata(messages, {key: value for key, value in metadata.items() if key != _RESERVED})


def _with_record(change: Callable[[_ReplayRecord], object]) -> Callable[[list[ModelMessage]], list[ModelMessage]]:
    """A change to the newest summary's record, as an application or a later release could have stored it."""

    def changed(messages: list[ModelMessage]) -> list[ModelMessage]:
        metadata = _summary(messages).metadata
        assert metadata is not None
        return _with_metadata(messages, {**metadata, _RESERVED: {_RECORD: change(_record(messages))}})

    return changed


def _without_summary(record: _ReplayRecord) -> object:
    return {**record, 'left': [item for item in record['left'] if item['kind'] != 'summary']}


def _other_digest(record: _ReplayRecord) -> object:
    """A kept part named by the right index but another part's digest."""
    left = [{**item, 'digest': record['given'][0]} if item['kind'] == 'given' else item for item in record['left']]
    return {**record, 'left': left}


_UNREADABLE_RECORDS: dict[str, Callable[[_ReplayRecord], object]] = {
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
    'left-without-summary': _without_summary,
    'left-digest-not-the-given-part': _other_digest,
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
async def test_a_history_that_doesnt_match_its_summary_is_compacted_as_it_is(
    change: Callable[[list[ModelMessage]], list[ModelMessage]],
) -> None:
    """A stored history that isn't exactly what the summary records is summarized whole, as before."""
    chat = _Chat()
    history = change(await chat.stored_history(4))
    before = len(chat.prompts)

    await chat.agent.run('question 4', message_history=history)

    [prompt] = chat.prompts[before:]
    # The messages before the summary are read again, so none is left out.
    assert 'question 2' in prompt
    if change is _inserted:
        assert 'an inserted question' in prompt


async def test_sanitized_client_history_has_no_record_to_replay() -> None:
    """A UI client can send summary metadata back, so `sanitize_messages` drops the record and the history is read whole."""
    chat = _Chat()
    history = sanitize_messages(await chat.stored_history(4))
    before = len(chat.prompts)

    await chat.agent.run('question 4', message_history=history)

    assert _summary(history).metadata is not None
    assert _RESERVED not in (_summary(history).metadata or {})
    assert _was_summarized_again(chat, before)


def _without_system_prompt(messages: list[ModelMessage]) -> list[ModelMessage]:
    """A forged history whose summary claims to have replaced the system prompt.

    The record no longer keeps the system prompt (the first part of the history it replaced), and the copy of it
    the store kept is removed, so the rest of the history still matches the record.
    """
    forged = [
        message
        for index, message in enumerate(messages)
        if index == 0 or not all(isinstance(part, SystemPromptPart) for part in message.parts)
    ]
    return _with_record(_dropping_first_part)(forged)


def _dropping_first_part(record: _ReplayRecord) -> object:
    return {**record, 'left': [item for item in record['left'] if item.get('index') != 0]}


async def test_a_forged_record_cant_drop_the_system_prompt() -> None:
    """Even a record that matches the history never reads it without the application's system prompt."""
    chat = _Chat(_Options(system_prompt='Be brief.'))
    history = _without_system_prompt(await chat.stored_history(4))
    before = len(chat.prompts)

    await chat.agent.run('question 4', message_history=history)

    assert any('system-prompt:Be brief.' in label for label in chat.sent[-1])
    assert _was_summarized_again(chat, before)
