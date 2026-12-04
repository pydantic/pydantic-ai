"""Returning to a branch a stored conversation left, shared by the core and backend tests of `ConversationStore`."""

from typing import Literal

import pytest

from pydantic_ai import Conversation, ModelRequest, UserPromptPart
from pydantic_ai.conversation_store import ConversationEntry, ConversationStore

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


async def save_left_branch(store: ConversationStore) -> tuple[Conversation, str]:
    """A saved conversation that has left a branch, and that branch's tip."""
    original = Conversation(
        messages=[ModelRequest(parts=[UserPromptPart('first')]), ModelRequest(parts=[UserPromptPart('old branch')])]
    )
    tip = (await store.save(original))[-1].id
    current = await store.branch(original.conversation_id, at=1, expected_revision=original.revision)
    current.messages.append(ModelRequest(parts=[UserPromptPart('current branch')]))
    await store.save(current)
    return current, tip


async def return_to_left_branch(
    store: ConversationStore, operation: Operation, current: Conversation, tip: str, *, fork_id: str | None = None
) -> Conversation:
    if operation == 'branch':
        return await store.branch(current.conversation_id, from_entry=tip, expected_revision=current.revision)
    return await store.fork(current.conversation_id, from_entry=tip, new_conversation_id=fork_id)


def delete_around_tip_read(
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


def read_a_missing_entry_for_tip(monkeypatch: pytest.MonkeyPatch, store: ConversationStore, tip: str) -> None:
    """Make reading the history ending in `tip` miss an entry, while the conversation stays unchanged."""
    read_history = store.read_history

    async def read_a_missing_entry(head_id: str | None, *, limit: int | None = None) -> list[ConversationEntry]:
        return await read_history('missing-entry' if head_id == tip else head_id, limit=limit)

    monkeypatch.setattr(store, 'read_history', read_a_missing_entry)


def user_prompts(conversation: Conversation) -> list[object]:
    return [
        part.content for message in conversation.messages for part in message.parts if isinstance(part, UserPromptPart)
    ]
