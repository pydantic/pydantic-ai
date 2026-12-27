"""What every Harness `ConversationStore` backend must do, run against each by a subclass.

A subclass provides the `backend` fixture: the store under test plus counts of the entries and
message bodies it keeps, and a way to delete one of either to simulate a damaged store.
"""

from __future__ import annotations

import dataclasses
from collections.abc import Awaitable, Callable, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from typing import Literal

import anyio
import pytest

from pydantic_ai import (
    Agent,
    BinaryImage,
    Conversation,
    ConversationTypeAdapter,
    DeferredToolRequests,
    ModelMessage,
    ModelMessagesTypeAdapter,
    ModelRequest,
    ModelResponse,
    StatePart,
    TextPart,
    ToolCallPart,
    UserPromptPart,
)
from pydantic_ai.conversation_store import (
    ConversationConflict,
    ConversationEntry,
    ConversationRecord,
    ConversationStore,
)
from pydantic_ai.models.test import TestModel
from tests._timeouts import READINESS_WAIT_TIMEOUT


@dataclass
class Backend:
    store: ConversationStore
    count_entries: Callable[[], Awaitable[int]]
    count_messages: Callable[[], Awaitable[int]]
    delete_entry: Callable[[str], Awaitable[None]]
    delete_messages: Callable[[], Awaitable[None]]
    edit_messages: Callable[[str, str], Awaitable[None]]
    """Replace text inside the stored messages, leaving their keys, as a hand edit would."""
    stored_message_bytes: Callable[[], Awaitable[int]]
    collects_garbage: bool = True
    """Whether deleting a conversation deletes the entries and messages nothing else uses."""
    atomic: bool = True
    """Whether a record write that conflicts leaves none of its entries behind."""


def _answer(text: str) -> ModelResponse:
    return ModelResponse(parts=[TextPart(text)])


def _prompt(text: str) -> ModelRequest:
    return ModelRequest(parts=[UserPromptPart(text)])


async def _saved(
    store: ConversationStore, conversation: Conversation, *, scope: str | None = None
) -> ConversationRecord:
    await store.save(conversation, scope=scope)
    record = await store.read_record(conversation.conversation_id)
    assert record is not None
    return record


def _hold_writes_until_both_read(store: ConversationStore, monkeypatch: pytest.MonkeyPatch) -> None:
    """Make `write_record` wait for a second writer, so two saves both read the store before either writes."""
    both_read = anyio.Event()
    waiting = 0
    write_record = store.write_record

    async def write_after_both_read(
        record: ConversationRecord,
        *,
        new_entries: Sequence[ConversationEntry] = (),
        expected_revision: str | None,
    ) -> None:
        nonlocal waiting
        waiting += 1
        if waiting == 2:
            both_read.set()
        with anyio.fail_after(READINESS_WAIT_TIMEOUT):
            await both_read.wait()
        await write_record(record, new_entries=new_entries, expected_revision=expected_revision)

    monkeypatch.setattr(store, 'write_record', write_after_both_read)


Operation = Literal['branch', 'fork']
DeleteTiming = Literal['before the read', 'after the read']

delete_race_cases = pytest.mark.parametrize(
    'operation, delete, named_suffix',
    [
        ('branch', 'before the read', ''),
        ('branch', 'after the read', ''),
        ('fork', 'before the read', ''),
        # The fork read its history before the delete, so writing the new conversation conflicts.
        ('fork', 'after the read', '-fork'),
    ],
)
"""Each way a delete can race a return to a left branch. The conflict names the conversation id plus `named_suffix`."""


async def _save_left_branch(store: ConversationStore) -> tuple[Conversation, str]:
    """A saved conversation that has left a branch, and that branch's tip."""
    original = Conversation(messages=[_prompt('first'), _prompt('old branch')])
    tip = (await store.save(original))[-1].id
    current = await store.branch(original.conversation_id, at=1, expected_revision=original.revision)
    current.messages.append(_prompt('current branch'))
    await store.save(current)
    return current, tip


async def _return_to_left_branch(
    store: ConversationStore, operation: Operation, current: Conversation, tip: str, *, fork_id: str | None = None
) -> Conversation:
    if operation == 'branch':
        return await store.branch(current.conversation_id, from_entry=tip, expected_revision=current.revision)
    return await store.fork(current.conversation_id, from_entry=tip, new_conversation_id=fork_id)


def _delete_around_tip_read(
    monkeypatch: pytest.MonkeyPatch, store: ConversationStore, conversation_id: str, tip: str, delete: DeleteTiming
) -> None:
    """Delete the conversation just before or just after the history ending in `tip` is read."""
    read_history = store.read_history

    async def read_around_delete(head_id: str | None, *, limit: int | None = None) -> list[ConversationEntry]:
        if head_id == tip and delete == 'before the read':
            await store.delete(conversation_id)
        history = await read_history(head_id, limit=limit)
        if head_id == tip and delete == 'after the read':
            await store.delete(conversation_id)
        return history

    monkeypatch.setattr(store, 'read_history', read_around_delete)


def _read_a_missing_entry_for_tip(monkeypatch: pytest.MonkeyPatch, store: ConversationStore, tip: str) -> None:
    """Make reading the history ending in `tip` miss an entry, while the conversation stays unchanged."""
    read_history = store.read_history

    async def read_a_missing_entry(head_id: str | None, *, limit: int | None = None) -> list[ConversationEntry]:
        return await read_history('missing-entry' if head_id == tip else head_id, limit=limit)

    monkeypatch.setattr(store, 'read_history', read_a_missing_entry)


def _user_prompts(conversation: Conversation) -> list[object]:
    return [
        part.content for message in conversation.messages for part in message.parts if isinstance(part, UserPromptPart)
    ]


def _state_parts(conversation: Conversation) -> list[StatePart]:
    return [part for message in conversation.messages for part in message.parts if isinstance(part, StatePart)]


class ConversationStoreContract:
    @pytest.fixture
    def backend(self) -> Backend:
        raise NotImplementedError

    async def test_an_edited_message_fails_its_digest(self, backend: Backend) -> None:
        conversation = Conversation(messages=[_prompt('keep the files')])
        await backend.store.save(conversation)
        record = await backend.store.read_record(conversation.conversation_id)
        assert record is not None and record.head_id is not None
        await backend.edit_messages('keep the files', 'delete the files')

        with pytest.raises(ValueError, match='stored message digest mismatch'):
            await backend.store.load(conversation.conversation_id)
        with pytest.raises(ValueError, match='stored message digest mismatch'):
            await backend.store.read_entry(record.head_id)

        # Forking reads the whole history first, so it can't start before the edited message either.
        with pytest.raises(ValueError, match='stored message digest mismatch'):
            await backend.store.fork(conversation.conversation_id, at=0)
        with pytest.raises(ValueError, match='stored message digest mismatch'):
            await backend.store.branch(conversation.conversation_id, at=0, expected_revision=conversation.revision)

        # A save that has to compare with the stored history, as after the conversation was serialized, keeps working.
        compared = Conversation(
            messages=[*conversation.messages, _prompt('once more')],
            conversation_id=conversation.conversation_id,
            revision=conversation.revision,
        )
        assert await backend.store.save(compared)
        with pytest.raises(ValueError, match='stored message digest mismatch'):
            await backend.store.load(conversation.conversation_id)
        conversation.revision = compared.revision

        # A save that only appends doesn't read the older rows, so the next load is what raises.
        conversation.messages.append(_prompt('and then?'))
        assert len(await backend.store.save(conversation)) == 1
        with pytest.raises(ValueError, match='stored message digest mismatch'):
            await backend.store.load(conversation.conversation_id)

        # Saving the same message again keeps the stored row.
        again = Conversation(messages=conversation.messages[:1])
        await backend.store.save(again)
        with pytest.raises(ValueError, match='stored message digest mismatch'):
            await backend.store.load(again.conversation_id)

    async def test_a_save_that_reads_further_back_compares_without_checking(self, backend: Backend) -> None:
        request, follow_up = _prompt('keep the files'), _prompt('and the logs')
        stored = Conversation(messages=[request, follow_up, _answer('done')])
        await backend.store.save(stored)
        # A space changes the stored text and leaves the message it loads as, so the comparison still matches.
        await backend.edit_messages('"content":"keep the files"', '"content": "keep the files"')

        # A run merges the two adjacent requests, so comparing its history reads back past the last two entries,
        # which is a second read, to the edited one. This pins the override of core's private method: a save that
        # no longer goes through it raises here.
        merged = ModelRequest(parts=[*request.parts, *follow_up.parts])
        sent = Conversation(
            messages=[merged, stored.messages[2], _prompt('once more')],
            conversation_id=stored.conversation_id,
            revision=stored.revision,
            new_message_index=2,
        )
        assert len(await backend.store.save(sent)) == 1
        with pytest.raises(ValueError, match='stored message digest mismatch'):
            await backend.store.load(stored.conversation_id)

    async def test_a_conversation_round_trips_and_continuing_stores_only_new_messages(self, backend: Backend) -> None:
        store = backend.store
        agent = Agent(TestModel())
        first = (await agent.run('Hello')).conversation
        await store.save(first)
        loaded = await store.load(first.conversation_id)
        assert loaded == first

        second = (await agent.run('Again', conversation=loaded)).conversation
        await store.save(second)

        assert await store.load(first.conversation_id) == second
        assert await backend.count_entries() == len(second.messages)
        assert await store.load('unknown') is None

    async def test_a_record_written_over_a_stale_revision_conflicts(self, backend: Backend) -> None:
        store = backend.store
        conversation = Conversation(messages=[_prompt('one')])
        record = await _saved(store, conversation)

        for expected_revision in (None, 'stale'):
            entry = ConversationEntry(parent_id=record.head_id, message=_prompt('two'))
            stale = dataclasses.replace(record, head_id=entry.id, revision='new')
            with pytest.raises(ConversationConflict):
                await store.write_record(stale, new_entries=[entry], expected_revision=expected_revision)

        assert await store.load(conversation.conversation_id) == conversation
        assert await backend.count_entries() == (1 if backend.atomic else 3)

    async def test_a_title_set_since_a_save_read_the_conversation_survives_the_save(self, backend: Backend) -> None:
        store = backend.store
        conversation = Conversation(messages=[_prompt('one')])
        read = await _saved(store, conversation)

        await store.update(conversation.conversation_id, title='Trip', expected_title=None)
        updated = await store.update(conversation.conversation_id, metadata={'days': 3, 'from': 'Oslo'})
        assert updated == await store.read_record(conversation.conversation_id)
        entry = ConversationEntry(parent_id=read.head_id, message=ModelResponse(parts=[TextPart('two')]))
        await store.write_record(
            dataclasses.replace(read, head_id=entry.id, revision='new'),
            new_entries=[entry],
            expected_revision=read.revision,
        )
        saved = await store.read_record(conversation.conversation_id)
        assert saved is not None

        assert (saved.head_id, saved.title, saved.metadata) == (entry.id, 'Trip', {'days': 3, 'from': 'Oslo'})
        with pytest.raises(ConversationConflict):
            await store.write_details(conversation.conversation_id, {'title': 'Oslo'}, expected_revision='stale')
        with pytest.raises(ConversationConflict):
            await store.update(conversation.conversation_id, metadata=None, expected_title=None)
        renamed = await store.write_details(
            conversation.conversation_id,
            {'title': 'Oslo'},
            expected_revision=saved.revision,
            expected={'metadata': {'from': 'Oslo', 'days': 3}},
        )
        assert renamed.title == 'Oslo'

    async def test_conversations_list_newest_first_by_scope_and_limit(self, backend: Backend) -> None:
        store = backend.store
        saved_at = datetime(2026, 1, 1, tzinfo=UTC)
        for minute, (conversation_id, scope) in enumerate(
            [('a', 'user-1'), ('b', 'user-2'), ('c', 'user-1'), ('d', 'user-1')]
        ):
            record = ConversationRecord(
                conversation_id=conversation_id,
                head_id=None,
                scope=scope,
                updated_at=saved_at + timedelta(minutes=minute),
            )
            await store.write_record(record, expected_revision=None)

        async def listed(*, scope: str | None = None, limit: int | None = None) -> list[str]:
            return [record.conversation_id for record in await store.list_conversations(scope=scope, limit=limit)]

        assert await listed() == ['d', 'c', 'b', 'a']
        assert await listed(scope='user-1') == ['d', 'c', 'a']
        assert await listed(scope='user-1', limit=2) == ['d', 'c']
        assert await listed(limit=1) == ['d']
        assert await listed(limit=0) == []

    async def test_a_fork_shares_entries_and_deleting_keeps_what_it_uses(self, backend: Backend) -> None:
        store = backend.store
        original = Conversation(messages=[_prompt('one'), ModelResponse(parts=[TextPart('two')])])
        await store.save(original)
        fork = await store.fork(original.conversation_id, at=1)
        assert await backend.count_entries() == 2

        await store.delete(original.conversation_id)

        assert await store.load(original.conversation_id) is None
        assert await store.load(fork.conversation_id) == fork
        if backend.collects_garbage:
            assert (await backend.count_entries(), await backend.count_messages()) == (1, 1)
        await store.delete(fork.conversation_id)
        if backend.collects_garbage:
            assert (await backend.count_entries(), await backend.count_messages()) == (0, 0)
        else:
            assert (await backend.count_entries(), await backend.count_messages()) == (2, 2)

    async def test_a_shared_message_is_stored_once_and_kept_while_an_entry_holds_it(self, backend: Backend) -> None:
        shared = _prompt('the same')
        first = Conversation(messages=[shared])
        await backend.store.save(first)
        await backend.store.save(Conversation(messages=[shared]))
        assert (await backend.count_entries(), await backend.count_messages()) == (2, 1)

        await backend.store.delete(first.conversation_id)

        expected = (1, 1) if backend.collects_garbage else (2, 1)
        assert (await backend.count_entries(), await backend.count_messages()) == expected

    async def test_a_message_repeated_in_one_history_keeps_an_entry_per_position(self, backend: Backend) -> None:
        again, ok = _prompt('again'), ModelResponse(parts=[TextPart('ok')])
        conversation = Conversation(messages=[again, ok, again, ok])
        record = await _saved(backend.store, conversation)

        history = await backend.store.read_history(record.head_id)

        assert [entry.message for entry in history] == conversation.messages
        assert len({entry.id for entry in history}) == 4
        assert await backend.store.load(conversation.conversation_id) == conversation
        assert (await backend.count_entries(), await backend.count_messages()) == (4, 2)

    async def test_state_parts_round_trip_and_continuing_does_not_branch(self, backend: Backend) -> None:
        """`save` matches messages with `==`, so a `StatePart` that came back different would branch on every save.

        Each run continues from a copy passed through `ConversationTypeAdapter`, which drops what `load` remembers about
        the stored messages, so every `save` compares the loaded `StatePart`s with the stored ones instead of appending.
        """
        store = backend.store
        items = [f'item {i}: a long product description' for i in range(10)]
        cart: dict[str, list[str]] | None = {'items': items}
        page = 'Checkout, step one of three, entering the delivery address.'
        agent = Agent(TestModel())
        agent.state(authority='user', key='cart')(lambda: cart)
        agent.state(authority='operator', key='page')(lambda: page)

        conversation = (await agent.run('One')).conversation
        for next_cart in ({'items': [*items, 'eggs']}, None):
            await store.save(conversation)
            loaded = await store.load(conversation.conversation_id)
            assert loaded is not None
            assert loaded == conversation
            assert [type(part) for part in _state_parts(loaded)] == [type(part) for part in _state_parts(conversation)]
            assert ModelMessagesTypeAdapter.dump_json(loaded.messages) == ModelMessagesTypeAdapter.dump_json(
                conversation.messages
            )
            cart = next_cart
            page = 'Checkout, step two of three, entering the delivery address.'
            unmarked = ConversationTypeAdapter.validate_json(ConversationTypeAdapter.dump_json(loaded))
            conversation = (await agent.run('Next', conversation=unmarked)).conversation

        await store.save(conversation)
        assert await store.load(conversation.conversation_id) == conversation
        assert await backend.count_entries() == len(conversation.messages)
        record = await store.read_record(conversation.conversation_id)
        assert record is not None and record.branches == []
        assert [(part.key, part.statement_type) for part in _state_parts(conversation)] == [
            ('cart', 'baseline'),
            ('page', 'baseline'),
            ('cart', 'delta'),
            ('page', 'delta'),
            ('cart', 'withdrawal'),
        ]

    async def test_an_entry_reads_back_alone(self, backend: Backend) -> None:
        conversation = Conversation(messages=[_prompt('one'), ModelResponse(parts=[TextPart('two')])])
        record = await _saved(backend.store, conversation)
        assert record.head_id is not None

        entry = await backend.store.read_entry(record.head_id)

        assert entry.message == conversation.messages[1]
        assert entry.parent_id is not None
        assert (await backend.store.read_entry(entry.parent_id)).parent_id is None
        with pytest.raises(KeyError):
            await backend.store.read_entry('unknown')

    async def test_large_parts_are_stored_as_media(self, backend: Backend) -> None:
        image = BinaryImage(data=b'\x89PNG' + b'\0' * 200_000, media_type='image/png')
        conversation = Conversation(messages=[ModelRequest(parts=[UserPromptPart(['Look', image])])])

        await backend.store.save(conversation)

        assert await backend.store.load(conversation.conversation_id) == conversation
        assert await backend.stored_message_bytes() < 10_000

    async def test_a_history_with_a_missing_entry_fails_to_load(self, backend: Backend) -> None:
        conversation = Conversation(messages=[_prompt('one'), _prompt('two')])
        record = await _saved(backend.store, conversation)
        assert record.head_id is not None
        root = (await backend.store.read_entry(record.head_id)).parent_id
        assert root is not None

        await backend.delete_entry(root)

        with pytest.raises(LookupError, match='references entries or messages that are missing'):
            await backend.store.load(conversation.conversation_id)
        await backend.delete_entry(record.head_id)
        with pytest.raises(LookupError, match='references entries or messages that are missing'):
            await backend.store.load(conversation.conversation_id)

    async def test_a_history_with_a_missing_message_fails_to_load(self, backend: Backend) -> None:
        conversation = Conversation(messages=[_prompt('one')])
        record = await _saved(backend.store, conversation)
        assert record.head_id is not None

        await backend.delete_messages()

        with pytest.raises(LookupError, match='references entries or messages that are missing'):
            await backend.store.load(conversation.conversation_id)
        with pytest.raises(LookupError):
            await backend.store.read_entry(record.head_id)

    async def test_a_write_continuing_from_a_released_entry_conflicts(self, backend: Backend) -> None:
        if not backend.atomic:
            pytest.skip('A store without transactions never releases entries.')
        entry = ConversationEntry(parent_id='released', message=_prompt('one'))

        with pytest.raises(ConversationConflict):
            await backend.store.write_record(
                ConversationRecord(conversation_id='c', head_id=entry.id), new_entries=[entry], expected_revision=None
            )

    async def test_a_record_pointing_at_a_released_history_conflicts(self, backend: Backend) -> None:
        """A fork racing a delete of the conversation it forks can't point at entries the delete removed."""
        if not backend.atomic:
            pytest.skip('A store without transactions never releases entries.')
        store = backend.store
        record = await _saved(store, Conversation(messages=[_prompt('one')]))
        await store.delete(record.conversation_id)

        with pytest.raises(ConversationConflict):
            await store.write_record(
                ConversationRecord(conversation_id='fork', head_id=record.head_id), expected_revision=None
            )
        assert await store.read_record('fork') is None

    async def test_deleting_a_conversation_saved_since_it_was_read_conflicts(self, backend: Backend) -> None:
        store = backend.store
        conversation = Conversation(messages=[_prompt('one')])
        stale = await _saved(store, conversation)
        await store.save(conversation)

        with pytest.raises(ConversationConflict):
            await store.delete_record(conversation.conversation_id, expected_revision=stale.revision)

        assert await store.load(conversation.conversation_id) == conversation

    async def test_a_history_reads_back_its_last_entries(self, backend: Backend) -> None:
        messages = [_prompt('one'), ModelResponse(parts=[TextPart('two')]), _prompt('three')]
        record = await _saved(backend.store, Conversation(messages=messages))

        async def last(limit: int | None) -> list[ModelMessage]:
            return [entry.message for entry in await backend.store.read_history(record.head_id, limit=limit)]

        assert await last(None) == messages
        assert await last(4) == messages
        assert await last(2) == messages[1:]
        assert await last(1) == messages[2:]
        assert await last(0) == []

    @pytest.mark.parametrize('operation', ['branch', 'fork'])
    async def test_returning_to_a_left_branch_restores_it(self, backend: Backend, operation: Operation) -> None:
        store = backend.store
        current, tip = await _save_left_branch(store)

        returned = await _return_to_left_branch(store, operation, current, tip)

        assert _user_prompts(returned) == ['first', 'old branch']

    async def test_returning_to_a_left_paused_branch_waits_on_its_calls_again(self, backend: Backend) -> None:
        store = backend.store
        requests = DeferredToolRequests(
            approvals=[ToolCallPart('delete_file', {'path': 'x'}, tool_call_id='call')],
            metadata={'call': {'reason': 'approval'}},
        )
        paused = Conversation(messages=[_prompt('first'), _prompt('paused')], deferred_tool_requests=requests)
        tip = (await store.save(paused))[-1].id
        current = await store.branch(paused.conversation_id, at=1, expected_revision=paused.revision)
        current.messages.append(_prompt('current branch'))
        await store.save(current)

        returned = await store.branch(current.conversation_id, from_entry=tip, expected_revision=current.revision)

        assert returned.deferred_tool_requests == requests
        record = await store.read_record(current.conversation_id)
        assert record is not None
        assert (record.deferred_tool_requests, record.branch_deferred_tool_requests) == (requests, {})

    @delete_race_cases
    async def test_returning_to_a_left_branch_while_the_conversation_is_deleted(
        self,
        backend: Backend,
        operation: Operation,
        delete: DeleteTiming,
        named_suffix: str,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        store = backend.store
        current, tip = await _save_left_branch(store)
        _delete_around_tip_read(monkeypatch, store, current.conversation_id, tip, delete)

        returned = _return_to_left_branch(store, operation, current, tip, fork_id=f'{current.conversation_id}-fork')

        # A fork needs only the history, which a backend that keeps a deleted conversation's entries still has.
        if operation == 'fork' and not backend.collects_garbage:
            assert _user_prompts(await returned) == ['first', 'old branch']
            return
        with pytest.raises(ConversationConflict) as raised:
            await returned
        assert raised.value.conversation_id == current.conversation_id + named_suffix

    @pytest.mark.parametrize('operation', ['branch', 'fork'])
    async def test_an_entry_missing_from_a_left_branch_of_an_unchanged_conversation_is_a_storage_error(
        self, backend: Backend, operation: Operation, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        store = backend.store
        current, tip = await _save_left_branch(store)
        _read_a_missing_entry_for_tip(monkeypatch, store, tip)

        with pytest.raises(LookupError, match='missing-entry'):
            await _return_to_left_branch(store, operation, current, tip)

    async def test_deleting_a_conversation_keeps_a_branch_a_fork_left(self, backend: Backend) -> None:
        store = backend.store
        original = Conversation(messages=[_prompt('one'), ModelResponse(parts=[TextPart('two')])])
        await store.save(original)
        fork = await store.fork(original.conversation_id)
        tip = (await _saved(store, fork)).head_id
        assert tip is not None
        fork = await store.branch(fork.conversation_id, at=1, expected_revision=fork.revision)

        await store.delete(original.conversation_id)

        back = await store.branch(fork.conversation_id, from_entry=tip, expected_revision=fork.revision)
        assert back.messages == original.messages
        assert await backend.count_entries() == 2

    async def test_deleting_a_conversation_deletes_the_branches_it_left(self, backend: Backend) -> None:
        store = backend.store
        conversation = Conversation(messages=[_prompt('one'), ModelResponse(parts=[TextPart('two')])])
        await store.save(conversation)
        await store.branch(conversation.conversation_id, at=1, expected_revision=conversation.revision)

        await store.delete(conversation.conversation_id)

        expected = (0, 0) if backend.collects_garbage else (2, 2)
        assert (await backend.count_entries(), await backend.count_messages()) == expected

    async def test_deleting_the_conversation_a_longer_fork_continues_keeps_the_fork_whole(
        self, backend: Backend
    ) -> None:
        store = backend.store
        original = Conversation(messages=[_prompt('one'), ModelResponse(parts=[TextPart('two')])])
        await store.save(original)
        fork = await store.fork(original.conversation_id)
        fork.messages.extend([_prompt('three'), ModelResponse(parts=[TextPart('four')])])
        await store.save(fork)

        await store.delete(original.conversation_id)

        assert await store.load(original.conversation_id) is None
        assert await store.load(fork.conversation_id) == fork
        assert await backend.count_entries() == 4

    async def test_deleting_a_conversation_keeps_the_prefix_a_fork_branched_off(self, backend: Backend) -> None:
        store = backend.store
        original = Conversation(messages=[_prompt('one'), ModelResponse(parts=[TextPart('two')]), _prompt('three')])
        await store.save(original)
        fork = await store.fork(original.conversation_id, at=2)
        fork.messages.append(_prompt('the fork'))
        await store.save(fork)

        await store.delete(original.conversation_id)

        assert await store.load(fork.conversation_id) == fork
        if backend.collects_garbage:
            assert await backend.count_entries() == 3

    async def test_two_copies_saved_at_once_let_exactly_one_win(
        self, backend: Backend, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Both writers read the stored revision before either writes, as two app workers would."""
        store = backend.store
        original = Conversation(messages=[_prompt('one')])
        await store.save(original)
        copies = [await store.load(original.conversation_id) for _ in range(2)]

        _hold_writes_until_both_read(store, monkeypatch)
        outcomes: dict[int, str] = {}

        async def save(writer: int, copy: Conversation | None) -> None:
            assert copy is not None
            copy.messages.append(ModelResponse(parts=[TextPart(f'writer {writer}')]))
            try:
                await store.save(copy)
            except ConversationConflict:
                outcomes[writer] = 'conflict'
            else:
                outcomes[writer] = 'saved'

        async with anyio.create_task_group() as tg:
            for writer, copy in enumerate(copies):
                tg.start_soon(save, writer, copy)

        assert sorted(outcomes.values()) == ['conflict', 'saved']
        (winner,) = [writer for writer, outcome in outcomes.items() if outcome == 'saved']
        assert await store.load(original.conversation_id) == copies[winner]
        assert await backend.count_entries() == (2 if backend.atomic else 3)

    async def test_two_new_conversations_created_at_once_under_one_id_let_exactly_one_win(
        self, backend: Backend, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Both writers find no record before either inserts, so the backend's insert decides the winner."""
        store = backend.store
        candidates = [Conversation(messages=[_prompt(f'writer {i}')], conversation_id='same') for i in range(2)]
        _hold_writes_until_both_read(store, monkeypatch)
        outcomes: dict[int, str] = {}

        async def save(writer: int) -> None:
            try:
                await store.save(candidates[writer])
            except ConversationConflict:
                outcomes[writer] = 'conflict'
            else:
                outcomes[writer] = 'saved'

        async with anyio.create_task_group() as tg:
            for writer in range(2):
                tg.start_soon(save, writer)

        assert sorted(outcomes.values()) == ['conflict', 'saved']
        (winner,) = [writer for writer, outcome in outcomes.items() if outcome == 'saved']
        assert await store.load('same') == candidates[winner]
