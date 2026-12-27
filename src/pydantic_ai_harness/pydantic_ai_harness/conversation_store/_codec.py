"""Turning conversation records and entries into the rows and documents the conversation stores keep."""

from __future__ import annotations

import dataclasses
import hashlib
import json
from collections.abc import Generator, Sequence
from contextlib import contextmanager
from contextvars import ContextVar
from typing import Any

from pydantic import TypeAdapter

from pydantic_ai.conversation_store import ConversationDetails, ConversationEntry, ConversationRecord, ConversationStore
from pydantic_ai.messages import ModelMessage, ModelMessagesTypeAdapter
from pydantic_ai_harness.media import MediaStore, externalize_media, restore_media
from pydantic_ai_harness.step_persistence._messages import keyed_messages
from pydantic_ai_harness.step_persistence._store import _OBJECT_LIST_ADAPTER  # pyright: ignore[reportPrivateUsage]

_RECORD_ADAPTER: TypeAdapter[ConversationRecord] = TypeAdapter(ConversationRecord)
_METADATA_ADAPTER: TypeAdapter[dict[str, Any] | None] = TypeAdapter(dict[str, Any] | None)
_MESSAGE_ADAPTER: TypeAdapter[ModelMessage] = TypeAdapter(ModelMessage)


def dump_record(record: ConversationRecord) -> str:
    """The record's JSON, without the `title` and `metadata` the stores keep beside it.

    Keeping them apart lets a save replace the record without writing them, so it keeps what
    `update` set since the save read the record.
    """
    return _RECORD_ADAPTER.dump_json(record, exclude={'title', 'metadata'}).decode()


def dump_metadata(metadata: dict[str, Any] | None) -> str | None:
    """The metadata's JSON with its keys sorted, so `write_details` can compare it with what's stored."""
    return (
        None if metadata is None else json.dumps(_METADATA_ADAPTER.dump_python(metadata, mode='json'), sort_keys=True)
    )


def load_record(record: object, title: object, metadata: object) -> ConversationRecord:
    """The record `dump_record` stored as `record`, with the `title` and `metadata` stored beside it."""
    return dataclasses.replace(
        _RECORD_ADAPTER.validate_json(str(record)),
        title=None if title is None else str(title),
        metadata=None if metadata is None else _METADATA_ADAPTER.validate_json(str(metadata)),
    )


def detail_columns(details: ConversationDetails) -> dict[str, str | None]:
    """The column, or field, each key of `details` sets or `write_details` compares, with its stored value."""
    columns: dict[str, str | None] = {}
    if 'title' in details:
        columns['title'] = details['title']
    if 'metadata' in details:
        columns['metadata'] = dump_metadata(details['metadata'])
    return columns


async def keyed_entry_messages(
    entries: Sequence[ConversationEntry], *, media_store: MediaStore | None, threshold_bytes: int
) -> list[tuple[str, str]]:
    """Each entry's message SHA-256 and JSON, with large parts externalized to `media_store`."""
    payload: object = ModelMessagesTypeAdapter.dump_python([entry.message for entry in entries], mode='json')
    if media_store is not None:
        payload = await externalize_media(payload, media_store=media_store, threshold_bytes=threshold_bytes)
    return keyed_messages(_OBJECT_LIST_ADAPTER.validate_python(payload))


class MessageDigestMismatch(ValueError):
    """A stored message that no longer matches the SHA-256 key it is stored under."""


_comparing: ContextVar[bool] = ContextVar('pydantic_ai_harness_conversation_save', default=False)


class DigestCheckedStore(ConversationStore):
    """The digest check on stored messages.

    Checks each stored message a read returns against its key, but not the reads `save` compares with, or a
    subclass's own reads during them.
    """

    # Overrides a private method of core's `ConversationStore`: `save` makes all its comparison reads inside it.
    async def _unsaved_after_history(
        self,
        record: ConversationRecord | None,
        conversation_id: str,
        messages: list[ModelMessage],
        branches: list[str],
        *,
        window: int | None,
    ) -> tuple[str | None, list[ModelMessage], list[str]]:
        token = _comparing.set(True)
        try:
            return await super()._unsaved_after_history(record, conversation_id, messages, branches, window=window)
        finally:
            _comparing.reset(token)


@contextmanager
def history_check() -> Generator[bool]:
    """Whether this `read_history` checks digests: not when it is one `save` compares with.

    The switch is off while the read runs, so user code it reaches, like `MediaStore.get`, reads checked.
    """
    check = not _comparing.get()
    token = _comparing.set(False)
    try:
        yield check
    finally:
        _comparing.reset(token)


async def load_message(
    text: str | bytes, *, sha256: str, media_store: MediaStore | None, check: bool = True
) -> ModelMessage:
    """The message stored as `text` under `sha256`, with externalized parts read back from `media_store`.

    Raises `MessageDigestMismatch` when `check` is set and `text` doesn't match `sha256`.
    """
    # SQLite returns a row written as a BLOB as `bytes`, which `json.loads` takes as it does `str`.
    if check and hashlib.sha256(text.encode() if isinstance(text, str) else text).hexdigest() != sha256:
        raise MessageDigestMismatch(f'stored message digest mismatch for {sha256}')
    payload: object = json.loads(text)
    if media_store is not None:
        payload = await restore_media(payload, media_store=media_store)
    return _MESSAGE_ADAPTER.validate_python(payload)


def missing_entries_error(head_id: str) -> LookupError:
    """The error for a history whose chain of entries is broken, by a concurrent delete or a store modified by hand."""
    return LookupError(f'The history ending in entry {head_id!r} references entries or messages that are missing.')
