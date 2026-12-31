"""Storing conversations as a log of messages, each stored once.

A [`ConversationStore`][pydantic_ai.conversation_store.ConversationStore] keeps a conversation as a
chain of [`ConversationEntry`][pydantic_ai.conversation_store.ConversationEntry]s, each holding one
message and pointing at the entry before it, plus a
[`ConversationRecord`][pydantic_ai.conversation_store.ConversationRecord] that points at the newest
entry and carries what the messages can't: usage, the deferred tool requests a paused run is
waiting on, and the scope the conversation belongs to.

Saving a conversation appends only the messages the store doesn't have yet. When the history was
rewritten instead of extended, by compaction for instance, the new messages branch off the last one
both histories share. A fork points at an existing entry rather than copying the history before it.
"""

from __future__ import annotations as _annotations

import bisect
import dataclasses
import functools
from abc import ABC, abstractmethod
from collections.abc import Sequence
from copy import deepcopy
from dataclasses import KW_ONLY
from datetime import datetime
from typing import Any, Literal

from typing_extensions import TypedDict

from . import messages as _messages, usage as _usage
from ._conversation_marks import mark_stored, stored_boundary
from ._deferred import DeferredToolRequests
from ._utils import UNSET, Unset, now_utc
from ._uuid import uuid7
from .conversation import Conversation
from .exceptions import UserError
from .run import AgentRunResult

__all__ = (
    'ConversationDetails',
    'ConversationEntry',
    'ConversationRecord',
    'ConversationConflict',
    'ConversationStore',
    'InMemoryConversationStore',
)


class ConversationDetails(TypedDict, total=False):
    """The fields of a [`ConversationRecord`][pydantic_ai.conversation_store.ConversationRecord] an update changes, or expects.

    A key that's missing leaves that field as it is, and `None` clears it.
    """

    title: str | None
    """The conversation's title."""

    metadata: dict[str, Any] | None
    """The conversation's metadata, which replaces the old."""


@dataclasses.dataclass(frozen=True)
class ConversationEntry:
    """One message in a conversation's log, linked to the entry before it."""

    _: KW_ONLY

    id: str = dataclasses.field(default_factory=lambda: str(uuid7()))
    """The entry's identifier, minted when it is stored.

    Not derived from the message: the same message can legitimately appear at two points in a
    history, and the entry before it is part of what makes an entry what it is.
    """

    parent_id: str | None
    """The entry before this one, or `None` for the first entry in a history."""

    message: _messages.ModelMessage
    """The message this entry holds."""

    kind: Literal['message'] = 'message'
    """What the entry holds, so other kinds of entries can join the log without a migration."""


@dataclasses.dataclass
class ConversationRecord:
    """What a store keeps for a conversation besides its log: where its history ends, and what it carries."""

    _: KW_ONLY

    conversation_id: str
    """The conversation this record is for."""

    head_id: str | None
    """The newest entry in the conversation's history, or `None` while it has no messages."""

    usage: _usage.RunUsage = dataclasses.field(default_factory=_usage.RunUsage)
    """Usage accumulated across every run in the conversation."""

    deferred_tool_requests: DeferredToolRequests | None = None
    """The tool calls the conversation is waiting on, if its last run paused for them."""

    scope: str | None = None
    """Whose or where the conversation is, such as a user or a channel, to list conversations by.

    Separate from `conversation_id`, which names the dialogue but says nothing about who it belongs to.
    """

    forked_from: str | None = None
    """The `conversation_id` of the conversation a [`fork`][pydantic_ai.conversation_store.ConversationStore.fork] copied this one from."""

    forked_at: str | None = None
    """The last entry of the history the fork kept, or `None` if it kept none or this conversation isn't a fork."""

    title: str | None = None
    """What the conversation is about, for a list of conversations to show.

    Set with [`update`][pydantic_ai.conversation_store.ConversationStore.update], by the user or by an
    agent that titles the conversation after its first turn. A save never changes it.
    """

    metadata: dict[str, Any] | None = None
    """Anything else the app keeps about the conversation, such as the model the user picked for it.

    Set with [`update`][pydantic_ai.conversation_store.ConversationStore.update], which replaces it
    whole. A save never changes it.
    """

    branches: list[str] = dataclasses.field(default_factory=list[str])
    """The last entries of the branches this conversation has left, oldest first.

    [`branch`][pydantic_ai.conversation_store.ConversationStore.branch] adds the history it leaves, as
    does a save that rewrites the history, so an app can list them and
    [`branch`][pydantic_ai.conversation_store.ConversationStore.branch] back to one with `from_entry`.
    """

    branch_deferred_tool_requests: dict[str, DeferredToolRequests] = dataclasses.field(
        default_factory=dict[str, DeferredToolRequests]
    )
    """The tool calls each branch in `branches` was waiting on when the conversation left it, by the branch's last entry.

    [`branch`][pydantic_ai.conversation_store.ConversationStore.branch] back to that entry with
    `from_entry` restores them, and [`fork`][pydantic_ai.conversation_store.ConversationStore.fork] from it
    copies them to the new conversation, so it waits on those calls again.
    """

    revision: str = dataclasses.field(default_factory=lambda: str(uuid7()))
    """A token that changes on every save, so concurrent writers can't overwrite each other unnoticed.

    Opaque: compare it for equality only. A conversation deleted and created again under the same
    ID gets a new one, so a copy loaded before the delete can't be saved over it.
    """

    updated_at: datetime = dataclasses.field(default_factory=now_utc)
    """When the conversation was last saved."""

    format_version: Literal[1] = 1
    """The storage format the record and its entries were written in."""


class ConversationConflict(UserError):
    """Raised when a conversation changed in the store since it was read, so writing it would lose those changes.

    It's an expected outcome when more than one writer changes the same conversation. Load it again
    and decide what to do: after a save, run the turn again only if repeating its tool calls is safe;
    after an [`update`][pydantic_ai.conversation_store.ConversationStore.update] whose
    `expected_title` no longer matched, don't retry. It subclasses
    [`UserError`][pydantic_ai.exceptions.UserError], so a broad `except UserError` catches it too.
    """

    conversation_id: str
    """The conversation that changed."""

    def __init__(self, conversation_id: str, *, message: str | None = None):
        self.conversation_id = conversation_id
        super().__init__(
            message
            or f'Conversation {conversation_id!r} was saved or deleted since it was loaded, '
            'or already exists in the store. Load it again before saving.'
        )


def _in_scope(record: ConversationRecord | None, scope: str | None) -> bool:
    """Whether `record`, if there is one, may be read or changed by a caller that names `scope`."""
    return record is None or scope is None or record.scope == scope


def _left(branches: list[str], tip: str) -> list[str]:
    """`branches` with `tip`, the last entry of a history a conversation left, recorded as the newest."""
    return [*(entry for entry in branches if entry != tip), tip]


def _keep_left_requests(paused: dict[str, DeferredToolRequests], record: ConversationRecord) -> None:
    """Record what `record`'s head waits on under that entry, as the conversation leaves it for another branch."""
    if record.head_id is not None and record.deferred_tool_requests is not None:
        paused[record.head_id] = record.deferred_tool_requests


def _part_count(messages: Sequence[_messages.ModelMessage]) -> int:
    return sum(len(message.parts) for message in messages)


class ConversationStore(ABC):
    """A store for conversations, keeping each one's messages as a log in which each message is stored once.

    [`load`][pydantic_ai.conversation_store.ConversationStore.load] and
    [`save`][pydantic_ai.conversation_store.ConversationStore.save] a
    [`Conversation`][pydantic_ai.conversation.Conversation] around each run:

    ```python {test="skip" lint="skip"}
    conversation = await store.load(conversation_id) or Conversation(conversation_id=conversation_id)
    result = await agent.run(prompt, conversation=conversation)
    await store.save(result)
    ```

    The stored conversation only ever grows: a save appends the messages a run added, even when a
    capability trimmed or rewrote the history that run was sent. To regenerate or edit an earlier
    turn, [`branch`][pydantic_ai.conversation_store.ConversationStore.branch] it from an earlier
    message: the history it leaves stays stored, so it can branch back. To explore from a point
    without moving the conversation, [`fork`][pydantic_ai.conversation_store.ConversationStore.fork]
    a new one from it.

    Pass `scope=` to the methods that read or change a stored conversation to keep it to its owner: a
    conversation saved with another scope is treated as one the store doesn't have.
    [`fork`][pydantic_ai.conversation_store.ConversationStore.fork] also checks the owner: its `scope=`
    is the scope of the new conversation, and it only forks a conversation saved with that scope,
    unless you pass `source_scope=` for a different owner or `source_scope=None` for any.

    A backend implements the five storage primitives below, plus the optional
    [`write_details`][pydantic_ai.conversation_store.ConversationStore.write_details] to support
    [`update`][pydantic_ai.conversation_store.ConversationStore.update]; the store works out which
    messages are new, where a history branches, and what a fork shares.
    """

    async def load(
        self, conversation_id: str, *, limit: int | None = None, scope: str | None = None
    ) -> Conversation | None:
        """Load a conversation, or `None` if the store doesn't have it.

        Args:
            conversation_id: The conversation to load.
            scope: Only load it if it was saved with this scope.
            limit: Load only its last `limit` messages, for a run that only needs the recent turns.
                Saving the result still appends to the whole stored conversation. The window can
                start in the middle of a turn, say with a tool result whose call it left out; a
                request repairs such a history before it's sent.

        Raises:
            UserError: If `limit` is negative.
        """
        loaded = await self._read(conversation_id, limit=limit, scope=scope)
        if loaded is None:
            return None
        record, history = loaded
        conversation = Conversation(
            messages=[entry.message for entry in history],
            usage=record.usage,
            conversation_id=record.conversation_id,
            deferred_tool_requests=record.deferred_tool_requests,
            revision=record.revision,
        )
        mark_stored(conversation, conversation.messages)
        return conversation

    async def load_entries(
        self, conversation_id: str, *, limit: int | None = None, scope: str | None = None
    ) -> list[ConversationEntry] | None:
        """Load a conversation's history with each message's entry, or `None` if the store doesn't have it.

        An entry's [`id`][pydantic_ai.conversation_store.ConversationEntry.id] identifies its message
        in the store, so it's what to tie a rating or a billing row to. `save` returns the entries it
        stored.

        Args:
            conversation_id: The conversation to load.
            limit: Load only its last `limit` messages.
            scope: Only load it if it was saved with this scope.

        Raises:
            UserError: If `limit` is negative.
        """
        loaded = await self._read(conversation_id, limit=limit, scope=scope)
        return None if loaded is None else loaded[1]

    async def _read(
        self, conversation_id: str, *, limit: int | None = None, scope: str | None = None
    ) -> tuple[ConversationRecord, list[ConversationEntry]] | None:
        if limit is not None and limit < 0:
            raise UserError('`limit` must not be negative.')
        while True:
            record = await self._read_record(conversation_id, scope=scope)
            if record is None:
                return None
            history = await self._history_of(record, limit=limit)
            if history is not None:
                return record, history

    async def save(
        self, conversation: Conversation | AgentRunResult[Any], *, scope: str | None = None
    ) -> list[ConversationEntry]:
        """Save a conversation, storing only the messages the store doesn't have yet.

        When the conversation knows its
        [`new_message_index`][pydantic_ai.conversation.Conversation.new_message_index], as one that
        was loaded, or a run's result from one, does, the messages from that index on are appended
        to the stored conversation. The messages before it aren't compared while they're the ones it
        was set after, so a history a capability trimmed or rewrote doesn't change what's stored.

        Otherwise the messages are compared with the stored history: with the same number of stored
        messages, up to the last one, as `new_message_index` says it holds, say after the
        conversation was serialized, or with all of them when it's `None`. Those that extend it are
        appended, and if it was rewritten, the messages from the first difference on branch off the
        last message both share, keeping the old branch stored. A run cleans the history it's sent
        before it sets that index, merging a stored output tool result with its new prompt, say, so
        the messages before the index can also match the stored ones they were cleaned from, not only
        as many stored ones. Messages are matched with `==`, so a change only to a field message
        equality ignores, like a file's `media_type` or `identifier`, isn't stored.

        The save is checked against the conversation's
        [`revision`][pydantic_ai.conversation.Conversation.revision]: it must be the stored one, or
        `None` for a conversation the store doesn't have yet. On success, `revision` is advanced on
        the conversation passed in, so it can be saved again after another run, and so is its
        `new_message_index`.

        Args:
            conversation: The conversation to save, or a run's result to save its
                [`conversation`][pydantic_ai.agent.AgentRunResult.conversation]. A saved result's
                `conversation` then carries the new revision, so it can be continued or saved again.
            scope: Whose or where the conversation is, to list it by. A conversation the store has
                must have been saved with it, and one it doesn't have is saved with it. Defaults to
                the scope it was saved with before.

        Returns:
            The entries this save stored, in order, so their
            [`id`][pydantic_ai.conversation_store.ConversationEntry.id]s can be recorded next to the
            messages, say with a billing row or a rating. Empty when there was nothing new.

        Raises:
            ConversationConflict: If the conversation was saved or deleted since it was loaded, one
                with its `conversation_id` already exists when it wasn't loaded from the store, or
                it was saved with another `scope`.
        """
        result: AgentRunResult[Any] | None
        if isinstance(conversation, AgentRunResult):
            result, conversation = conversation, conversation.conversation
        else:
            result = None
        conversation_id = conversation.conversation_id
        # Read once: a concurrent save of the same object advances it, and messages can be added to
        # it, while this one awaits the store.
        expected_revision = conversation.revision
        messages = list(conversation.messages)
        record = await self.read_record(conversation_id)
        if (record.revision if record is not None else None) != expected_revision or not _in_scope(record, scope):
            raise ConversationConflict(conversation_id)
        branches = list(record.branches) if record is not None else []
        paused = dict(record.branch_deferred_tool_requests) if record is not None else {}
        boundary = stored_boundary(conversation)
        if record is not None and boundary is not None:
            parent_id = record.head_id
            unsaved = messages[boundary:]
        else:
            # Compare only the stored messages the conversation says it holds, so a window isn't
            # taken for a history rewritten from its first message.
            parent_id, unsaved, branches = await self._unsaved_after_history(
                record, conversation_id, messages, branches, window=conversation.new_message_index
            )
        if record is not None and record.head_id in branches:
            _keep_left_requests(paused, record)
        new_entries: list[ConversationEntry] = []
        for message in unsaved:
            entry = ConversationEntry(parent_id=parent_id, message=message)
            new_entries.append(entry)
            parent_id = entry.id
        updated = ConversationRecord(
            conversation_id=conversation_id,
            head_id=parent_id,
            usage=conversation.usage,
            deferred_tool_requests=conversation.deferred_tool_requests,
            scope=scope if scope is not None else record.scope if record is not None else None,
            forked_from=record.forked_from if record is not None else None,
            forked_at=record.forked_at if record is not None else None,
            title=record.title if record is not None else None,
            metadata=record.metadata if record is not None else None,
            branches=branches,
            branch_deferred_tool_requests=paused,
        )
        await self.write_record(updated, new_entries=new_entries, expected_revision=expected_revision)
        conversation.revision = updated.revision
        mark_stored(conversation, messages)
        if result is not None:
            result._conversation_saved(updated.revision)  # pyright: ignore[reportPrivateUsage]
        return new_entries

    async def _unsaved_after_history(
        self,
        record: ConversationRecord | None,
        conversation_id: str,
        messages: list[_messages.ModelMessage],
        branches: list[str],
        *,
        window: int | None,
    ) -> tuple[str | None, list[_messages.ModelMessage], list[str]]:
        """Compare `messages` with the last `window` stored ones: the entry the rest follow, the rest, and the branches left."""
        history = await self._history_of(record, limit=window) if record is not None else []
        if history is None:
            raise ConversationConflict(conversation_id)
        shared = 0
        for entry, message in zip(history, messages):
            if entry.message != message:
                break
            shared += 1
        if (
            record is not None
            and window is not None
            and shared < len(history)
            # A run's conversation holds at least as many messages as its index says, so fewer are a cut, not cleaning.
            and len(messages) >= window
            and await self._sent_as_cleaned(record, history, messages[:window])
        ):
            return record.head_id, messages[window:], branches
        parent_id = history[shared - 1].id if shared else history[0].parent_id if history else None
        if shared < len(history):
            # A rewritten history leaves the stored one as a branch.
            branches = _left(branches, history[-1].id)
        return parent_id, messages[shared:], branches

    async def _sent_as_cleaned(
        self, record: ConversationRecord, history: list[ConversationEntry], sent: list[_messages.ModelMessage]
    ) -> bool:
        """Whether `sent` is the last stored messages as a run cleans the history it's sent, say merging adjacent requests.

        `history` is the last `len(sent)` stored entries, as the save already read them. A history
        that starts earlier never cleans to fewer messages or parts, so the entries before them are
        read only until the stored ones clean to as many parts as `sent`, or to more messages, not the
        whole history. Cleaning can also add a message, like a result for a tool call nothing
        answered, so the history `sent` came from can be shorter than `sent`.

        That holds because `repair_messages` drops a tool result only when no earlier message holds
        its call, and otherwise only adds parts or merges adjacent messages. If a change to it broke
        that, the search could miss the history `sent` came from, and the save would branch as if
        `sent` had been edited.
        """
        parts = _part_count(sent)
        stored = [entry.message for entry in history]
        first, step, read = history[0], 0, len(stored)
        cleaned = _messages.repair_messages(stored, repair_last_response=False)
        while _part_count(cleaned) < parts and len(cleaned) <= len(sent) and first.parent_id is not None:
            # A request that merges into the next one adds no message, so an entry read back can add none:
            # read at least as many as are missing, and twice as many as last time.
            step = max(len(sent) - len(cleaned), 2 * step, 1)
            earlier = await self._history_of(record, up_to=first.parent_id, limit=step)
            if earlier is None:
                raise ConversationConflict(record.conversation_id)
            if not earlier:
                # A `read_history` that returns nothing for an entry it has can't be read further back.
                return False
            first, read = earlier[0], len(earlier)
            stored = [*(entry.message for entry in earlier), *stored]
            cleaned = _messages.repair_messages(stored, repair_last_response=False)
        if _part_count(cleaned) < parts:
            return False
        if cleaned == sent:
            return True

        @functools.cache
        def cleaned_from(start: int) -> list[_messages.ModelMessage]:
            return _messages.repair_messages(stored[start:], repair_last_response=False)

        def cleans_to_fewer_parts(start: int) -> bool:
            return _part_count(cleaned_from(start)) < parts

        # Starting a history one entry earlier adds a part for each entry cleaning keeps a part of, so
        # only the latest start that cleans to as many parts as `sent` is compared: those before it
        # differ only by messages cleaning keeps no part of, like a request of tool results whose calls
        # came before it. It's among the entries read last, and usually near the first, as a stored
        # history edited before it was sent cleans to about as many parts, so the search doubles its
        # distance from the first before it bisects.
        bound = 1
        while bound < read and not cleans_to_fewer_parts(bound):
            bound *= 2
        latest = bisect.bisect_left(range(min(bound, read)), True, lo=bound // 2 + 1, key=cleans_to_fewer_parts)
        return latest > 1 and cleaned_from(latest - 1) == sent

    async def branch(
        self,
        conversation_id: str,
        *,
        at: int | None = None,
        from_entry: str | None = None,
        expected_revision: str | None,
        scope: str | None = None,
    ) -> Conversation:
        """Continue a conversation from an earlier point, to regenerate or edit what came after it, or switch branches.

        The history it leaves stays stored, and is added to the record's
        [`branches`][pydantic_ai.conversation_store.ConversationRecord.branches], so the conversation can
        branch back to it with `from_entry`. Continue the returned conversation and save it as usual: the
        new turn goes on the branch.

        Args:
            conversation_id: The conversation to branch.
            at: How many of its current messages to keep.
            from_entry: The entry to continue from instead: one in its current history, or in a branch it left.
            expected_revision: The [`revision`][pydantic_ai.conversation.Conversation.revision] the
                conversation was loaded with, so a branch can't undo a turn someone else saved since.
            scope: Only branch it if it was saved with this scope.

        Raises:
            UserError: If the store doesn't have the conversation, `at` is out of range, `from_entry`
                isn't in its history or a branch it left, or not exactly one of `at` and `from_entry` is given.
            ConversationConflict: If the conversation was saved or deleted since it was loaded.
        """
        loaded = await self._read(conversation_id, scope=scope)
        if loaded is None:
            raise UserError(f'Conversation {conversation_id!r} is not in the store.')
        record, history = loaded
        if record.revision != expected_revision:
            raise ConversationConflict(conversation_id)
        kept = await self._kept_history(record, history, at=at, from_entry=from_entry)
        branches = list(record.branches)
        paused = dict(record.branch_deferred_tool_requests)
        if history and history[-1].id not in {entry.id for entry in kept}:
            branches = _left(branches, history[-1].id)
            _keep_left_requests(paused, record)
        head_id = kept[-1].id if kept else None
        if head_id == record.head_id:
            deferred_tool_requests = record.deferred_tool_requests
        else:
            # Back on a branch's last entry, the conversation waits on what it waited on when it left.
            deferred_tool_requests = paused.pop(head_id, None) if head_id is not None else None
        branched = dataclasses.replace(
            record,
            head_id=head_id,
            deferred_tool_requests=deferred_tool_requests,
            branches=[tip for tip in branches if tip != head_id],
            branch_deferred_tool_requests=paused,
            revision=str(uuid7()),
            updated_at=now_utc(),
        )
        await self.write_record(branched, expected_revision=expected_revision)
        conversation = Conversation(
            messages=[entry.message for entry in kept],
            usage=branched.usage,
            conversation_id=conversation_id,
            deferred_tool_requests=branched.deferred_tool_requests,
            revision=branched.revision,
        )
        mark_stored(conversation, conversation.messages)
        return conversation

    async def _kept_history(
        self,
        record: ConversationRecord,
        history: list[ConversationEntry],
        *,
        at: int | None,
        from_entry: str | None,
        default_all: bool = False,
    ) -> list[ConversationEntry]:
        """The history up to `at` messages of `history`, or up to `from_entry` in it or a branch `record` left."""
        if at is not None and from_entry is not None or at is None and from_entry is None and not default_all:
            raise UserError('Pass exactly one of `at` and `from_entry`.')
        if from_entry is None:
            keep = len(history) if at is None else at
            if not 0 <= keep <= len(history):
                raise UserError(
                    f'`at` must be between 0 and {len(history)}, the number of messages in the conversation.'
                )
            return history[:keep]
        return await self._history_to_entry(record, history, from_entry)

    async def _history_to_entry(
        self, record: ConversationRecord, history: list[ConversationEntry], from_entry: str
    ) -> list[ConversationEntry]:
        for tip in [None, *reversed(record.branches)]:
            line = history if tip is None else await self._history_of(record, up_to=tip)
            if line is None:
                raise ConversationConflict(record.conversation_id)
            for index, entry in enumerate(line):
                if entry.id == from_entry:
                    return line[: index + 1]
        raise UserError(
            f'Entry {from_entry!r} is not in the history of conversation {record.conversation_id!r} or a branch it left.'
        )

    async def fork(
        self,
        conversation_id: str,
        *,
        at: int | None = None,
        from_entry: str | None = None,
        new_conversation_id: str | None = None,
        scope: str | None = None,
        source_scope: str | None | Unset = UNSET,
    ) -> Conversation:
        """Start a new conversation from a stored one's history, sharing its entries rather than copying them.

        Fork the same point more than once to explore alternatives side by side, while the original
        conversation carries on.

        Args:
            conversation_id: The conversation to fork.
            at: How many of its messages the fork keeps. Defaults to all of them.
            from_entry: The entry to fork from instead: one in its history, or in a branch it left.
            new_conversation_id: The fork's identifier. Defaults to a new one.
            scope: The fork's scope. Defaults to the forked conversation's.
            source_scope: Only fork the conversation if it was saved with this scope. Defaults to `scope`,
                so a fork for an owner only copies that owner's conversation. Pass `None` to fork a
                conversation saved with any scope, such as to copy one into another owner's scope.

        Raises:
            UserError: If the store doesn't have the conversation, `at` is out of range, `from_entry`
                isn't in its history or a branch it left, or both `at` and `from_entry` are given.
            ConversationConflict: If a conversation with `new_conversation_id` is already stored, or the source
                was deleted while it was forked and the history to keep went with it.
        """
        loaded = await self._read(conversation_id, scope=scope if isinstance(source_scope, Unset) else source_scope)
        if loaded is None:
            raise UserError(f'Conversation {conversation_id!r} is not in the store.')
        record, history = loaded
        kept = await self._kept_history(record, history, at=at, from_entry=from_entry, default_all=True)
        head_id = kept[-1].id if kept else None
        whole = head_id == record.head_id
        if whole:
            deferred_tool_requests = record.deferred_tool_requests
        else:
            deferred_tool_requests = record.branch_deferred_tool_requests.get(head_id) if head_id is not None else None
        fork = ConversationRecord(
            conversation_id=new_conversation_id if new_conversation_id is not None else str(uuid7()),
            head_id=head_id,
            usage=dataclasses.replace(record.usage) if whole else _usage.RunUsage(),
            deferred_tool_requests=deferred_tool_requests,
            scope=scope if scope is not None else record.scope,
            forked_from=record.conversation_id,
            forked_at=head_id,
        )
        await self.write_record(fork, expected_revision=None)
        forked = Conversation(
            messages=[entry.message for entry in kept],
            usage=fork.usage,
            conversation_id=fork.conversation_id,
            deferred_tool_requests=fork.deferred_tool_requests,
            revision=fork.revision,
        )
        mark_stored(forked, forked.messages)
        return forked

    async def list_conversations(
        self, *, scope: str | None = None, limit: int | None = None
    ) -> list[ConversationRecord]:
        """The stored conversations, most recently saved first.

        Args:
            scope: Only list the conversations saved with this `scope`.
            limit: List at most this many, the most recently saved.

        Raises:
            UserError: If `limit` is negative.
        """
        if limit is not None and limit < 0:
            raise UserError('`limit` must not be negative.')
        return list(await self.read_records(scope=scope, limit=limit))

    async def update(
        self,
        conversation_id: str,
        *,
        title: str | None | Unset = UNSET,
        metadata: dict[str, Any] | None | Unset = UNSET,
        expected_title: str | None | Unset = UNSET,
        scope: str | None = None,
    ) -> ConversationRecord:
        """Change a conversation's title or metadata.

        These are its record's [`title`][pydantic_ai.conversation_store.ConversationRecord.title] and
        [`metadata`][pydantic_ai.conversation_store.ConversationRecord.metadata]. Only what's passed
        changes, and `None` clears it. An update doesn't change the conversation's
        [`revision`][pydantic_ai.conversation.Conversation.revision], so it never makes a save of the
        conversation conflict, and a save never undoes it. Of two updates to the same field at once,
        the last one written wins.

        Pass `expected_title` to change it only if the title is still that one, or with `None`, only
        if it has none. An agent that titles conversations passes `expected_title=None`, so a title
        the user set is never replaced.

        Args:
            conversation_id: The conversation to update.
            title: Its new title.
            metadata: Its new metadata, which replaces the old.
            expected_title: The title it must still have for the update to be written.
            scope: Only update it if it was saved with this scope.

        Returns:
            The record as stored after the update.

        Raises:
            UserError: If the store doesn't have the conversation.
            ConversationConflict: If its title isn't `expected_title`. Nothing is written. Don't
                retry with the title read back: that would replace the one set since.
            NotImplementedError: If the backend doesn't implement
                [`write_details`][pydantic_ai.conversation_store.ConversationStore.write_details].
        """
        details: ConversationDetails = {}
        if not isinstance(title, Unset):
            details['title'] = title
        if not isinstance(metadata, Unset):
            details['metadata'] = metadata
        expected: ConversationDetails = {}
        if not isinstance(expected_title, Unset):
            expected['title'] = expected_title
        while (record := await self._read_record(conversation_id, scope=scope)) is not None:
            if 'title' in expected and record.title != expected['title']:
                raise ConversationConflict(
                    conversation_id,
                    message=f'Conversation {conversation_id!r} is titled {record.title!r}, '
                    f'not {expected_title!r}, so it was not updated.',
                )
            if not details:
                return record
            try:
                return await self.write_details(
                    conversation_id, details, expected_revision=record.revision, expected=expected
                )
            except ConversationConflict:
                continue  # Saved, replaced or retitled since it was read: check it again.
        raise UserError(f'Conversation {conversation_id!r} is not in the store.')

    async def move(
        self,
        conversation_id: str,
        *,
        scope: str | None,
        source_scope: str | None,
    ) -> ConversationRecord:
        """Move a conversation from `source_scope` to `scope`.

        Only a conversation whose stored [`scope`][pydantic_ai.conversation_store.ConversationRecord.scope]
        equals `source_scope` is moved. A missing conversation and one with another scope raise the same
        `UserError`. Unlike [`fork`][pydantic_ai.conversation_store.ConversationStore.fork], `source_scope=None`
        matches only unscoped conversations rather than any scope, and `scope=None` clears the scope.

        Moving advances the conversation's [`revision`][pydantic_ai.conversation.Conversation.revision] so a
        concurrent `save` loaded under the old scope conflicts instead of writing back into it, while leaving
        `updated_at`, `title`, `metadata`, `branches`, and the stored history unchanged. Reload the
        conversation with [`load`][pydantic_ai.conversation_store.ConversationStore.load] under the new
        `scope` before the next run so it carries the updated revision. If `scope` already equals
        `source_scope`, the stored record is returned unchanged without advancing its revision. Move
        conversations between runs rather than mid-run so an in-progress run's final `save` doesn't conflict.

        Both `source_scope` and `scope` must come from your application's authenticated session or authorization
        policy, never from untrusted request input.

        Args:
            conversation_id: The conversation to move.
            scope: The new scope to assign (`None` clears the scope).
            source_scope: The exact scope the conversation must currently have (`None` matches only unscoped
                conversations, unlike `fork`).

        Returns:
            The record this call wrote, with stored `title` and `metadata` reloaded when its revision still
            matches (or the unchanged record when `scope == source_scope`).

        Raises:
            UserError: If the store doesn't have the conversation or its stored scope isn't `source_scope`.
        """
        while (record := await self.read_record(conversation_id)) is not None and record.scope == source_scope:
            if scope == source_scope:
                return record
            moved = dataclasses.replace(record, scope=scope, revision=str(uuid7()))
            try:
                await self.write_record(moved, expected_revision=record.revision)
            except ConversationConflict:
                continue  # Saved, moved or deleted since it was read: check `source_scope` again.
            reloaded = await self.read_record(conversation_id)
            return reloaded if reloaded is not None and reloaded.revision == moved.revision else moved
        raise UserError(f'Conversation {conversation_id!r} is not in the store.')

    async def delete(self, conversation_id: str, *, scope: str | None = None) -> None:
        """Delete a conversation, so it no longer loads or lists.

        With `scope`, a conversation saved with another scope is left as it is.

        Whether the entries no other conversation's history uses are deleted with it depends on the
        backend: [`InMemoryConversationStore`][pydantic_ai.conversation_store.InMemoryConversationStore]
        deletes them, and each backend documents what it does. Don't rely on `delete` alone to
        erase a conversation's messages unless your backend says it does.
        """
        while (record := await self._read_record(conversation_id, scope=scope)) is not None:
            try:
                await self.delete_record(conversation_id, expected_revision=record.revision)
            except ConversationConflict:
                continue  # Saved or replaced since it was read: check its scope again.
            return

    async def _read_record(self, conversation_id: str, *, scope: str | None) -> ConversationRecord | None:
        record = await self.read_record(conversation_id)
        return record if _in_scope(record, scope) else None

    async def _history_of(
        self, record: ConversationRecord, *, limit: int | None = None, up_to: str | None = None
    ) -> list[ConversationEntry] | None:
        """`record`'s history, or `None` if another writer replaced or deleted the record while it was read.

        With `up_to`, the history up to that entry instead, on any branch the record keeps.

        A backend that reads the record and its history separately can find entries gone that a
        concurrent save or delete released. That is only an error when the record is unchanged.
        """
        try:
            return await self.read_history(record.head_id if up_to is None else up_to, limit=limit)
        except LookupError:
            current = await self.read_record(record.conversation_id)
            if current is not None and current.revision == record.revision:
                raise
            return None

    async def read_history(self, head_id: str | None, *, limit: int | None = None) -> list[ConversationEntry]:
        """The entries from the first one up to `head_id`, in order, or only the last `limit` of them."""
        entries: list[ConversationEntry] = []
        entry_id = head_id
        while entry_id is not None and (limit is None or len(entries) < limit):
            entry = await self.read_entry(entry_id)
            entries.append(entry)
            entry_id = entry.parent_id
        entries.reverse()
        return entries

    @abstractmethod
    async def read_record(self, conversation_id: str) -> ConversationRecord | None:
        """The record for a conversation, or `None` if the store doesn't have it."""
        raise NotImplementedError

    @abstractmethod
    async def read_records(self, *, scope: str | None = None, limit: int | None = None) -> Sequence[ConversationRecord]:
        """The stored records, or those with the given `scope`, newest `updated_at` first, and at most `limit` of them."""
        raise NotImplementedError

    @abstractmethod
    async def write_record(
        self,
        record: ConversationRecord,
        *,
        new_entries: Sequence[ConversationEntry] = (),
        expected_revision: str | None,
    ) -> None:
        """Store a record and the new entries its history adds, replacing the record with `expected_revision`.

        `new_entries` are in order, each after the one it points at. A backend that can should
        store them and the record together, so a conflict leaves neither behind. A backend that
        implements [`write_details`][pydantic_ai.conversation_store.ConversationStore.write_details]
        keeps the replaced record's `title` and `metadata`. A backend that indexes `record.scope`
        must update that index whenever `write_record` changes `scope`, so
        [`move`][pydantic_ai.conversation_store.ConversationStore.move] takes effect immediately in
        [`read_records`][pydantic_ai.conversation_store.ConversationStore.read_records] and search indexes.

        Raises:
            ConversationConflict: If the stored record's revision isn't `expected_revision`, a record
                exists when `expected_revision` is `None`, or `record.head_id` names an entry that
                neither the store nor `new_entries` has, because a concurrent delete or rewrite of
                the conversation a fork points into released it.
        """
        raise NotImplementedError

    async def write_details(
        self,
        conversation_id: str,
        details: ConversationDetails,
        *,
        expected_revision: str,
        expected: ConversationDetails | None = None,
    ) -> ConversationRecord:
        """Replace the record's `title` or `metadata`, or both, keeping its `revision` and `updated_at`.

        Only the keys in `details` are written, so a concurrent update of the other field isn't undone.
        The write is made only if the stored record has `expected_revision` and, for each key in
        `expected`, that value, checked and written in one step, such as one `UPDATE ... WHERE`. A
        backend raises `NotImplementedError` for a key in `details` or `expected` it doesn't store.

        A backend that implements this keeps a stored record's `title` and `metadata` when
        [`write_record`][pydantic_ai.conversation_store.ConversationStore.write_record] replaces it, so a
        save that read the record before an update doesn't undo it. The default raises
        `NotImplementedError`, for backends written before conversations had titles.

        Returns:
            The record as stored after the write.

        Raises:
            ConversationConflict: If no record with `expected_revision` and the `expected` values is
                stored, because the conversation was saved, replaced, deleted or updated since it was read.
        """
        raise NotImplementedError(
            f"{type(self).__name__} doesn't implement `write_details`, which `update` needs to change a "
            "conversation's title or metadata."
        )

    @abstractmethod
    async def delete_record(self, conversation_id: str, *, expected_revision: str) -> None:
        """Delete a conversation's record, and, where the backend can do so safely, the entries no remaining record's history reaches.

        A backend that keeps those entries, say because it can't tell them from ones a concurrent
        save is about to use, should say so in its documentation.

        Raises:
            ConversationConflict: If no record with `expected_revision` is stored, because the
                conversation was saved, replaced or deleted since it was read.
        """
        raise NotImplementedError

    @abstractmethod
    async def read_entry(self, entry_id: str) -> ConversationEntry:
        """The entry with this identifier.

        Backends that can read a whole history in one query should override
        [`read_history`][pydantic_ai.conversation_store.ConversationStore.read_history] instead of
        relying on one call per entry.
        """
        raise NotImplementedError


class InMemoryConversationStore(ConversationStore):
    """A [`ConversationStore`][pydantic_ai.conversation_store.ConversationStore] that keeps everything in memory, for tests and examples.

    It keeps its own copy of each record and message, as a store that serializes them would, so
    changing the conversation or record it was given or returned doesn't change what was saved.
    """

    def __init__(self) -> None:
        self._records: dict[str, ConversationRecord] = {}
        self._entries: dict[str, ConversationEntry] = {}

    async def read_record(self, conversation_id: str) -> ConversationRecord | None:
        record = self._records.get(conversation_id)
        return deepcopy(record)

    async def read_records(self, *, scope: str | None = None, limit: int | None = None) -> Sequence[ConversationRecord]:
        records = [record for record in self._records.values() if scope is None or record.scope == scope]
        records.sort(key=lambda record: record.updated_at, reverse=True)
        return [deepcopy(record) for record in records[:limit]]

    async def write_record(
        self,
        record: ConversationRecord,
        *,
        new_entries: Sequence[ConversationEntry] = (),
        expected_revision: str | None,
    ) -> None:
        stored = self._records.get(record.conversation_id)
        if (stored.revision if stored is not None else None) != expected_revision:
            raise ConversationConflict(record.conversation_id)
        new_ids = {entry.id for entry in new_entries}
        if record.head_id is not None and record.head_id not in self._entries and record.head_id not in new_ids:
            raise ConversationConflict(record.conversation_id)
        for entry in new_entries:
            self._entries[entry.id] = deepcopy(entry)
        if stored is not None:
            record = dataclasses.replace(record, title=stored.title, metadata=stored.metadata)
        self._records[record.conversation_id] = deepcopy(record)

    async def write_details(
        self,
        conversation_id: str,
        details: ConversationDetails,
        *,
        expected_revision: str,
        expected: ConversationDetails | None = None,
    ) -> ConversationRecord:
        stored = self._records.get(conversation_id)
        if stored is None or stored.revision != expected_revision:
            raise ConversationConflict(conversation_id)
        if expected and any(getattr(stored, key) != value for key, value in expected.items()):
            raise ConversationConflict(conversation_id)
        if 'title' in details:
            stored.title = details['title']
        if 'metadata' in details:
            stored.metadata = deepcopy(details['metadata'])
        return deepcopy(stored)

    async def delete_record(self, conversation_id: str, *, expected_revision: str) -> None:
        stored = self._records.get(conversation_id)
        if stored is None or stored.revision != expected_revision:
            raise ConversationConflict(conversation_id)
        del self._records[conversation_id]
        reachable: set[str] = set()
        for record in self._records.values():
            for entry_id in [record.head_id, *record.branches]:
                while entry_id is not None and entry_id not in reachable:
                    reachable.add(entry_id)
                    entry_id = self._entries[entry_id].parent_id
        self._entries = {entry_id: entry for entry_id, entry in self._entries.items() if entry_id in reachable}

    async def read_entry(self, entry_id: str) -> ConversationEntry:
        return deepcopy(self._entries[entry_id])
