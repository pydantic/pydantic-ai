"""Storing each snapshot message once, shared by the step stores."""

from __future__ import annotations

import hashlib
import json
from typing import cast

from pydantic import TypeAdapter
from typing_extensions import TypedDict

from pydantic_ai_harness.media import MediaContext, MediaStore, externalize_media, restore_media

# Every request repeats the run's instructions, so any this long are stored once in the media store.
_INSTRUCTIONS_THRESHOLD_BYTES = 1024
_INSTRUCTIONS_URI = '__harness_instructions_uri__'
_INSTRUCTIONS_CONTEXT = MediaContext(media_type='text/plain')


def _requests(tree: object) -> list[dict[str, object]]:
    """The serialized `ModelRequest`s of a history tree, a list of message dicts."""
    return [m for m in cast('list[dict[str, object]]', tree) if m.get('kind') == 'request']


async def externalize_history(tree: object, *, media_store: MediaStore, threshold_bytes: int) -> object:
    """`externalize_media`, and each request's long `instructions` replaced by a reference to one stored copy."""
    tree = await externalize_media(tree, media_store=media_store, threshold_bytes=threshold_bytes)
    uris: dict[str, str] = {}
    for request in _requests(tree):
        instructions = request.get('instructions')
        if not isinstance(instructions, str):
            continue
        raw = instructions.encode('utf-8', errors='surrogatepass')
        if len(raw) < _INSTRUCTIONS_THRESHOLD_BYTES:
            continue
        if (uri := uris.get(instructions)) is None:
            uri = uris[instructions] = await media_store.put(raw, context=_INSTRUCTIONS_CONTEXT)
        # `ModelRequest.instructions` is a string, so a mapping here can only be this reference.
        request['instructions'] = {_INSTRUCTIONS_URI: uri}
    return tree


async def restore_history(tree: object, *, media_store: MediaStore) -> object:
    """Inverse of `externalize_history`."""
    tree = await restore_media(tree, media_store=media_store)
    texts: dict[str, str] = {}
    for request in _requests(tree):
        reference = request.get('instructions')
        if not isinstance(reference, dict):
            continue
        uri = cast('dict[str, str]', reference)[_INSTRUCTIONS_URI]
        if (text := texts.get(uri)) is None:
            text = texts[uri] = (await media_store.get(uri, context=_INSTRUCTIONS_CONTEXT)).decode(
                'utf-8', errors='surrogatepass'
            )
        request['instructions'] = text
    return tree


def keyed_messages(messages: list[object]) -> list[tuple[str, str]]:
    """Each message's SHA-256 and the JSON it hashes, in history order."""
    keyed: list[tuple[str, str]] = []
    for message in messages:
        text = json.dumps(message, separators=(',', ':'))
        keyed.append((hashlib.sha256(text.encode()).hexdigest(), text))
    return keyed


class MessageRefs(TypedDict):
    """What a `PostgresStepStore` or `MongoStepStore` snapshot holds in place of its history."""

    message_refs: list[str]


_MESSAGE_REFS_ADAPTER: TypeAdapter[MessageRefs] = TypeAdapter(MessageRefs)


def message_refs(messages_text: str) -> list[str] | None:
    """The message keys a snapshot references, or `None` for one written with its history inline."""
    # Inline histories are JSON lists, so only a referencing snapshot starts with `{`.
    if not messages_text.startswith('{'):
        return None
    return _MESSAGE_REFS_ADAPTER.validate_json(messages_text)['message_refs']


def referenced_history_json(refs: list[str], stored: dict[str, str]) -> str:
    """The JSON list of the referenced messages; raises `ValueError` when one is missing."""
    missing = len({ref for ref in refs if ref not in stored})
    if missing:
        raise ValueError(f'snapshot references {missing} stored message(s) that are missing')
    return '[' + ','.join(stored[ref] for ref in refs) + ']'
