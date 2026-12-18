"""`SummarizingCompaction` on a history from a `ConversationStore`, which keeps every message a summary replaced."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import replace
from typing import NotRequired

import pytest
from inline_snapshot import snapshot
from typing_extensions import TypedDict

from pydantic_ai import Agent, Conversation, RunContext
from pydantic_ai.capabilities import AbstractCapability, CompactionThreshold
from pydantic_ai.conversation_store import InMemoryConversationStore
from pydantic_ai.messages import (
    CompactionPart,
    ModelMessage,
    ModelRequest,
    ModelResponse,
    SystemPromptPart,
    TextContent,
    TextPart,
    ToolCallPart,
    ToolReturnPart,
    UserPromptPart,
    sanitize_messages,
)
from pydantic_ai.models import ModelRequestContext
from pydantic_ai.models.function import AgentInfo, FunctionModel
from pydantic_ai.usage import RequestUsage
from pydantic_ai_harness.compaction import SummarizingCompaction, estimate_context_tokens
from pydantic_ai_harness.compaction._stored_summaries import (
    compaction_floor,
    effective_history,
    record_compaction,
    sent_history,
)
from pydantic_ai_harness.compaction._summary import SUMMARY_METADATA_KEY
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
    keep_user_messages: bool
    secret: int
    redact_late: bool
    """Redact in a hook after `SummarizingCompaction`'s, rather than before."""
    """The turn whose question mentions a secret, for `redact`."""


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


class _CompactPastSix(AbstractCapability[None]):
    """Requests compaction past six messages, counting consecutive requests as one, as they're sent."""

    async def prepare_model_request(
        self, ctx: RunContext[None], request_context: ModelRequestContext
    ) -> ModelRequestContext:
        messages = request_context.messages
        sent = sum(
            not (isinstance(message, ModelRequest) and isinstance(before, ModelRequest))
            for before, message in zip([None, *messages], messages)
        )
        if sent > 6:
            ctx.request_compaction(reason='threshold')
        return request_context


class _Chat:
    """An agent and a summarizer, both `FunctionModel`s, recording every summary prompt and what the agent was sent."""

    def __init__(self, options: _Options | None = None, *, redact: bool = False) -> None:
        options = options or {}
        self.tools = options.get('tools', False)
        self.secret = options.get('secret')
        late = options.get('redact_late', False)
        self.prompts: list[str] = []
        self.sent: list[list[str]] = []
        compaction = SummarizingCompaction[None](
            FunctionModel(self._summarize),
            keep_messages=2,
            keep_tokens=options.get('keep_tokens'),
            incremental=options.get('incremental', True),
            receipts=options.get('receipts', False),
            keep_user_messages=options.get('keep_user_messages', False),
        )
        self.agent = Agent(
            FunctionModel(self._reply),
            deps_type=type(None),
            system_prompt=options.get('system_prompt', ()),
            capabilities=[
                *([_Redact()] if redact and not late else []),
                compaction,
                *([_Redact()] if late else []),
                _CompactPastSix(),
            ],
        )

        @self.agent.tool_plain
        def look_up(query: str) -> str:
            return f'the result for {query}'

    def _question(self, turn: int) -> str:
        return f'question {turn} with a secret' if turn == self.secret else f'question {turn}'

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
            result = await self.agent.run(self._question(turn), conversation=conversation)
            await store.save(result)
            per_run.append(self.prompts[before:])
        return per_run

    async def run_with_all_messages(self, turns: int) -> list[list[str]]:
        """Pass each run's `all_messages()` into the next; the summary prompts of each run."""
        history: list[ModelMessage] = []
        per_run: list[list[str]] = []
        for turn in range(turns):
            before = len(self.prompts)
            result = await self.agent.run(self._question(turn), message_history=history)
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
        pytest.param(_Options(keep_user_messages=True), id='keep-user-messages'),
        pytest.param(_Options(secret=1), id='redacted-in-the-prefix'),
        pytest.param(_Options(secret=6), id='redacted-in-the-kept-tail'),
        pytest.param(_Options(secret=1, redact_late=True), id='redacted-after-reading'),
    ],
)
async def test_a_store_summarizes_no_more_than_passing_all_messages_back(options: _Options) -> None:
    """A stored conversation is read from its newest summary on, as the history it left, not summarized again.

    Every run makes the summary requests a run given the previous one's `all_messages()` makes, with the same
    prompts, and the agent is sent the same history.
    """
    redact = 'secret' in options
    stored, passed = _Chat(options, redact=redact), _Chat(options, redact=redact)

    with_store = await stored.run_with_store(9)
    with_all_messages = await passed.run_with_all_messages(9)

    assert with_store == with_all_messages
    assert stored.sent == passed.sent


async def test_a_store_compacting_twice_in_a_run_reads_no_more_and_sends_one_summary() -> None:
    """A store keeps the messages a summary kept ahead of it, so a compaction of the history read from it summarizes
    up to the first message past them, or core would keep the earlier summary with them: it can keep fewer messages
    than one of `all_messages()`, but never reads more or sends a summary twice.
    """
    options = _Options(tools=True, keep_tokens=60)
    stored, passed = _Chat(options), _Chat(options)

    with_store = await stored.run_with_store(14)
    with_all_messages = await passed.run_with_all_messages(14)

    assert max(read for prompts in with_store for read in _read(prompts)) <= max(
        read for prompts in with_all_messages for read in _read(prompts)
    )
    assert all(
        sum(label.count('summary:') for label in sent) == 1
        for sent in stored.sent
        if any('summary:' in label for label in sent)
    )


async def test_a_store_summary_reads_as_many_messages_each_time() -> None:
    """Each summary reads the turns since the last one, not every turn the conversation had."""
    chat = _Chat()

    per_run = await chat.run_with_store(8)

    assert [_read(prompts) for prompts in per_run] == snapshot([[], [], [], [5], [], [4], [], [4]])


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


async def test_compacting_a_stored_history_between_runs_reads_it_from_its_summary() -> None:
    """`Agent.compact_history` adds a request without parts to compact with, which the history read is sent with."""
    chat = _Chat()
    history = await chat.stored_history(5)
    before = len(chat.prompts)

    await chat.agent.compact_history(history)

    assert chat.prompts[before:]
    assert not _was_summarized_again(chat, before)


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
    stored = await chat.stored_history(4)
    with pytest.warns(UserWarning, match='Framework-reserved `__pydantic_ai__` metadata was dropped'):
        history = sanitize_messages(stored)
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


async def test_a_summary_of_a_part_that_does_not_serialize_has_no_record() -> None:
    """A part whose metadata isn't JSON can't be digested, so the summary is written without a record to replay."""
    chat = _Chat()
    history = (await chat.agent.run([TextContent('question 0', metadata=object())])).all_messages()
    for turn in range(1, 4):
        history = (await chat.agent.run(f'question {turn}', message_history=history)).all_messages()

    assert chat.prompts
    assert _RESERVED not in (_summary(history).metadata or {})


async def test_the_token_threshold_measures_the_history_read_from_the_summary() -> None:
    """`CompactionThreshold` measures what the request sends: the history the stored summary left, not every message."""
    chat = _Chat()
    # Without reported usage, so both are estimated from their text.
    history = [
        replace(message, usage=RequestUsage()) if isinstance(message, ModelResponse) else message
        for message in await chat.stored_history(4)
    ]
    question = ModelRequest(parts=[UserPromptPart('question 4')])
    view = effective_history(history)
    assert view is not None
    sent, whole = estimate_context_tokens([*view, question]), estimate_context_tokens([*history, question])
    limit = (sent + whole) // 2
    assert sent < limit < whole
    agent = Agent(
        FunctionModel(chat._reply),  # pyright: ignore[reportPrivateUsage]
        deps_type=type(None),
        capabilities=[
            CompactionThreshold(tokens=limit),
            SummarizingCompaction[None](FunctionModel(chat._summarize), keep_messages=2),  # pyright: ignore[reportPrivateUsage]
        ],
    )
    before = len(chat.prompts)

    await agent.run('question 4', message_history=history)

    assert chat.prompts[before:] == []


def _given() -> list[ModelMessage]:
    return [
        ModelRequest(parts=[UserPromptPart('question 0')]),
        ModelResponse(parts=[TextPart('answer 0')]),
        ModelRequest(parts=[UserPromptPart('question 1')]),
    ]


def _recorded(given: list[ModelMessage], added: ModelRequest) -> CompactionPart:
    """The summary of a compaction of *given* that kept its last message and added *added* after the summary."""
    summary = CompactionPart(content='summary', metadata={SUMMARY_METADATA_KEY: True})
    _, recorded = record_compaction(given, [ModelRequest(parts=[summary]), added, given[-1]], summary, given)
    return recorded


def test_an_added_part_is_read_where_a_store_keeps_it() -> None:
    """A part the compaction added is read from after the summary, where a store keeps it. Not VCR: no model call."""
    given = _given()
    added = ModelRequest(parts=[SystemPromptPart('a note')])
    stored = [*given, ModelRequest(parts=[_recorded(given, added)]), added, ModelResponse(parts=[TextPart('answer 1')])]

    view = effective_history(stored)

    assert view is not None
    assert [_label(message) for message in view] == snapshot(
        [
            'request(summary:summary)',
            'request(system-prompt:a note)',
            'request(user-prompt:question 1)',
            'response(text:answer 1)',
        ]
    )


@pytest.mark.parametrize(
    'part',
    [
        pytest.param({'part_kind': 'user-prompt'}, id='not-a-part'),
        pytest.param({'part_kind': 'user-prompt', 'content': 'another question'}, id='another-part'),
    ],
)
def test_a_kept_part_that_is_not_the_one_recorded_isnt_read(part: dict[str, object]) -> None:
    """A user turn the record rebuilds has to be the one it names. Not VCR: no model call."""
    given = _given()
    recorded = _recorded(given, ModelRequest(parts=[UserPromptPart('question 0, kept')]))
    assert recorded.metadata is not None
    [kept] = [item for item in recorded.metadata[_RESERVED][_RECORD]['left'] if item['kind'] == 'kept']
    kept['part'] = part

    assert effective_history([*given, ModelRequest(parts=[recorded])]) is None


def test_a_history_whose_part_does_not_serialize_isnt_read_from_its_summary() -> None:
    """A part that can't be digested can't be matched, so the history is compacted as it is. Not VCR: no model call."""
    given = _given()
    recorded = _recorded(given, ModelRequest(parts=[SystemPromptPart('a note')]))
    unserializable = ModelRequest(parts=[UserPromptPart([TextContent('question 0', metadata=object())])])

    assert effective_history([unserializable, *given[1:], ModelRequest(parts=[recorded])]) is None


def test_a_request_with_added_messages_is_read_as_it_is() -> None:
    """Messages an earlier hook added can't be told from its changes, so the request is read as sent. Not VCR."""
    given = _given()
    added = ModelRequest(parts=[SystemPromptPart('a note')])
    stored = [*given, ModelRequest(parts=[_recorded(given, added)]), added]
    reminder = ModelRequest(parts=[UserPromptPart('a reminder')])

    view = sent_history(stored, [*stored, reminder])

    assert view is not None
    assert view[-1] is reminder


def test_a_compaction_summarizes_past_what_the_store_keeps_ahead_of_the_summary() -> None:
    """A compaction of a history read from its summary summarizes up to the first message sent past what it left
    out, which it would keep otherwise; with none, it needn't reach past any. Not VCR: no model call.
    """
    given = _given()
    recorded = ModelRequest(parts=[_recorded(given, ModelRequest(parts=[UserPromptPart('question 0, kept')]))])
    answer = ModelResponse(parts=[TextPart('answer 1')])

    continued = sent_history([*given, recorded, answer], [*given, recorded, answer])
    ended = sent_history([*given, recorded], [*given, recorded])

    assert continued is not None and ended is not None
    assert compaction_floor(continued) == len(continued)
    assert compaction_floor(ended) == 0
