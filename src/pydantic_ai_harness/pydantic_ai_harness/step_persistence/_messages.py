"""Storing each snapshot message and long `instructions` once, shared by the step stores."""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Iterable, Mapping
from typing import NotRequired

from pydantic import TypeAdapter, ValidationError
from typing_extensions import TypedDict

from pydantic_ai_harness._typeguards import is_object_dict, is_object_list

# Every request repeats the run's instructions, so any this long are stored once by SHA-256.
INSTRUCTIONS_THRESHOLD_BYTES = 1024
_INSTRUCTIONS_SHA256 = '__harness_instructions_sha256__'
_SHA256_RE = re.compile(r'^[0-9a-f]{64}$')


def instruction_ref(message: object) -> str | None:
    """The stored-instructions SHA-256 on a serialized `ModelRequest`, or `None`."""
    if not is_object_dict(message) or message.get('kind') != 'request':
        return None
    ref = message.get('instructions')
    if not is_object_dict(ref):
        return None
    sha256 = ref.get(_INSTRUCTIONS_SHA256)
    if ref.keys() != {_INSTRUCTIONS_SHA256} or not isinstance(sha256, str) or not _SHA256_RE.fullmatch(sha256):
        raise ValueError(f'invalid stored instructions reference: {ref!r}')
    return sha256


def instruction_refs(messages: object) -> set[str]:
    """The distinct instructions SHA-256 keys referenced by a serialized history."""
    if not is_object_list(messages):
        return set()
    refs: set[str] = set()
    for message in messages:
        if (sha256 := instruction_ref(message)) is not None:
            refs.add(sha256)
    return refs


def extract_instructions(messages: list[object]) -> tuple[list[object], dict[str, str]]:
    """Replace each request's long `instructions` with a SHA-256 reference and return the stored payloads."""
    hashes: dict[str, str] = {}
    stored: dict[str, str] = {}
    out: list[object] = []
    changed = False
    for message in messages:
        if not is_object_dict(message) or message.get('kind') != 'request':
            out.append(message)
            continue
        instructions = message.get('instructions')
        if not isinstance(instructions, str):
            out.append(message)
            continue
        if (sha256 := hashes.get(instructions)) is None:
            if len(instructions.encode('utf-8', errors='surrogatepass')) < INSTRUCTIONS_THRESHOLD_BYTES:
                out.append(message)
                continue
            dumped = json.dumps(instructions)
            sha256 = hashes[instructions] = hashlib.sha256(dumped.encode('utf-8')).hexdigest()
            stored[sha256] = dumped
        # `ModelRequest.instructions` is a string, so a mapping here can only be this reference.
        out.append({**message, 'instructions': {_INSTRUCTIONS_SHA256: sha256}})
        changed = True
    return (out if changed else messages), stored


def _decode_instructions(sha256: str, stored: Mapping[str, str]) -> str:
    raw = stored.get(sha256)
    if raw is None:
        raise ValueError(f'snapshot references missing stored instructions: {sha256}')
    if hashlib.sha256(raw.encode('utf-8')).hexdigest() != sha256:
        raise ValueError(f'stored instructions digest mismatch for {sha256}')
    decoded: object = json.loads(raw)
    if not isinstance(decoded, str):
        raise ValueError(f'stored instructions payload is not a string for {sha256}')
    return decoded


def restore_instructions(messages: object, stored: Mapping[str, str]) -> object:
    """Restore extracted `instructions` references from `stored`, verifying each SHA-256 digest."""
    if not is_object_list(messages):
        return messages
    verified: dict[str, str] = {}
    out: list[object] = []
    changed = False
    for message in messages:
        sha256 = instruction_ref(message)
        if sha256 is None:
            out.append(message)
            continue
        if (text := verified.get(sha256)) is None:
            text = verified[sha256] = _decode_instructions(sha256, stored)
        assert is_object_dict(message)
        out.append({**message, 'instructions': text})
        changed = True
    return out if changed else messages


def keyed_messages(messages: list[object]) -> list[tuple[str, str]]:
    """Each message's SHA-256 and the JSON it hashes, in history order."""
    keyed: list[tuple[str, str]] = []
    for message in messages:
        text = json.dumps(message, separators=(',', ':'))
        keyed.append((hashlib.sha256(text.encode()).hexdigest(), text))
    return keyed


def verify_message(sha256: str, text: str) -> None:
    """Raise `ValueError` unless `text` is the stored message JSON that `sha256` is the key of."""
    if hashlib.sha256(text.encode()).hexdigest() != sha256:
        raise ValueError(f'stored message digest mismatch for {sha256}')


def unreadable_reason(error: ValueError) -> str:
    """`error` as a log line can show it: a validation error quotes the stored message, so only its type is named."""
    return type(error).__name__ if isinstance(error, ValidationError) else str(error)


class MessageRefs(TypedDict):
    """What a `PostgresStepStore` or `MongoStepStore` snapshot holds in place of its history."""

    message_refs: list[str]
    instruction_refs: NotRequired[list[str]]


_MESSAGE_REFS_ADAPTER: TypeAdapter[MessageRefs] = TypeAdapter(MessageRefs)


def dump_message_refs(message_keys: list[str], instruction_keys: Iterable[str]) -> str:
    """Serialize a snapshot's message and instruction SHA-256 references."""
    refs: MessageRefs = {'message_refs': message_keys}
    sorted_instructions = sorted(instruction_keys)
    if sorted_instructions:
        refs['instruction_refs'] = sorted_instructions
    return json.dumps(refs)


def snapshot_refs(messages_text: str) -> MessageRefs | None:
    """The message and instruction keys a snapshot references, or `None` for one written with its history inline."""
    # Inline histories are JSON lists, so only a referencing snapshot starts with `{`.
    if not messages_text.startswith('{'):
        return None
    return _MESSAGE_REFS_ADAPTER.validate_json(messages_text)


def collect_snapshot_refs(messages_texts: Iterable[object]) -> tuple[set[str], set[str]]:
    """Collect the distinct message and instruction SHA-256 keys referenced across serialized snapshots."""
    message_refs: set[str] = set()
    instruction_refs: set[str] = set()
    for text in messages_texts:
        if not isinstance(text, str):
            continue
        try:
            parsed = snapshot_refs(text)
        except ValueError:
            continue
        if parsed is not None:
            message_refs.update(parsed['message_refs'])
            instruction_refs.update(parsed.get('instruction_refs', ()))
    return message_refs, instruction_refs


def referenced_history_json(refs: list[str], stored: dict[str, str]) -> str:
    """The JSON list of the referenced messages; raises `ValueError` when one is missing or fails its digest."""
    missing = len({ref for ref in refs if ref not in stored})
    if missing:
        raise ValueError(f'snapshot references {missing} stored message(s) that are missing')
    for ref in dict.fromkeys(refs):
        verify_message(ref, stored[ref])
    return '[' + ','.join(stored[ref] for ref in refs) + ']'
