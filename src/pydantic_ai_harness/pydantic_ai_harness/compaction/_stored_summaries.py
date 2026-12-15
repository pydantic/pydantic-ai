"""Reading a history that kept every message a summary replaced as the history that summary left.

A `ConversationStore` keeps every message a run was given or added, so a conversation loaded from one still holds
the messages `SummarizingCompaction` summarized, with each summary stored after them. Compacting that history
again would summarize all of them once more on every run.

Instead, each summary records, in its model-invisible metadata, a digest of each part of the full history its
compaction stood for and how the history it left is made of those parts. A history whose parts up to its newest
summary are exactly that full history is read as the history the compaction left, followed by everything after
it: what a run that passed its result's `all_messages()` back has.
"""

from __future__ import annotations

import hashlib
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass, field, replace
from typing import Literal
from weakref import WeakValueDictionary

from pydantic import TypeAdapter, ValidationError
from pydantic_core import PydanticSerializationError

from pydantic_ai._capability_parts import effective_authority
from pydantic_ai._utils import is_str_dict
from pydantic_ai.messages import (
    _PYDANTIC_AI_METADATA_KEY,  # pyright: ignore[reportPrivateUsage]
    CompactionPart,
    ModelMessage,
    ModelRequest,
    ModelRequestPart,
    ModelResponsePart,
    UserPromptPart,
)
from pydantic_ai_harness.compaction._receipts import CompactionReceiptPart, is_receipt_part
from pydantic_ai_harness.compaction._summary import is_summary_part

REPLAY_METADATA_KEY = 'pydantic-ai-harness.compaction.summary.replay.v1'
"""Key, in the reserved `__pydantic_ai__` namespace of `CompactionPart.metadata`, recording the full history a summary's
compaction stood for and the one it left.

Its value is a dict:

- `given`: a digest of each part of the full history the compaction was given, in order. When that history
  starts with what an earlier stored summary left, `base` holds the earlier summary's digest, and `given` only the
  parts after the ones that summary recorded: the full history is that summary's, then these.
- `size`: the number of parts in the full history.
- `left`: each part of the history the compaction left, in order: `{'kind': 'summary'}` for the summary itself,
  `{'kind': 'given', 'index': i, 'digest': d}` for part `i` of the full history in its own message,
  `{'kind': 'copy', ...}` for one in a new message, which a store can keep again as a message of its own, and
  `{'kind': 'added', 'digest': d}` for a part the compaction added, such as a receipt, and
  `{'kind': 'kept', 'digest': d, 'part': p, 'message': m}` for a user prompt it added, such as a turn
  `keep_user_messages` keeps: a store doesn't keep it, so it's rebuilt from `p`, in the `m`th message left.

Metadata never reaches the model. A summary written before this was recorded doesn't have it, so the history it is
in is compacted as it is.
"""

_DIGEST_CHARS = 32
"""Hex characters kept of a part's SHA-256 digest: 128 bits, so two different parts don't share one."""

_MAX_BASES = 1_000
"""The most earlier summaries a record's chain of bases can go back through before the history is compacted as it is."""

_RESERVED_METADATA_KEY = _PYDANTIC_AI_METADATA_KEY
"""The framework-reserved `CompactionPart.metadata` namespace the record is kept in.

`sanitize_messages` and the UI adapters drop it from client-supplied messages, so only server-side history can claim
a record.
"""

_UNDIGESTED = {'timestamp'}
"""Part fields a digest leaves out: see `_digest`."""

_REQUEST_PART = TypeAdapter[ModelRequestPart](ModelRequestPart)
_RESPONSE_PART = TypeAdapter[ModelResponsePart](ModelResponsePart)

_written: WeakValueDictionary[int, CompactionPart] = WeakValueDictionary()
"""The summaries this process recorded, by `id`, while it still holds them.

A summary found by identity was written in this process and may never be stored, as when a run compacts twice and
the second summary replaces the first. A later summary's full history then includes the parts it recorded, rather
than naming it as its `base`. A summary loaded from a store is a different object, so it is named.
"""


@dataclass(frozen=True)
class _Entry:
    """A part of a history and the message holding it."""

    part: ModelRequestPart | ModelResponsePart
    message: ModelMessage


@dataclass(frozen=True)
class _Left:
    """A part of the history a compaction left, as its summary records it."""

    kind: Literal['summary', 'given', 'copy', 'added', 'kept']
    index: int = 0
    """Its position in the full history, for `given` and `copy`; the message it's in among those left, for `kept`."""
    digest: str = ''
    """Its digest, for every kind but `summary`."""
    part: UserPromptPart | None = None
    """The part itself, for `kept`."""


@dataclass(frozen=True)
class _Record:
    """What a summary records: see `REPLAY_METADATA_KEY`."""

    base: str | None
    given: list[str]
    size: int
    left: list[_Left]

    def extras(self) -> list[str]:
        """The digests of the parts a store can keep of the left history besides the full one: copies and added."""
        return [item.digest for item in self.left if item.kind in ('copy', 'added', 'kept')]


def _entries(messages: Sequence[ModelMessage]) -> list[_Entry]:
    return [_Entry(part, message) for message in messages for part in message.parts]


def _digest(entry: _Entry) -> str:
    """A digest of the part's content and of whether a request or a response holds it, the same for a loaded copy.

    A part's `timestamp` is left out: it says when the part was made, which a retried durable run makes again, so a
    history built again on a retry, with the same content, gets the same digests and the summary the same record.
    """
    if isinstance(entry.message, ModelRequest):
        data = b'request:' + _REQUEST_PART.dump_json(entry.part, exclude=_UNDIGESTED)  # pyright: ignore[reportArgumentType]
    else:
        data = b'response:' + _RESPONSE_PART.dump_json(entry.part, exclude=_UNDIGESTED)  # pyright: ignore[reportArgumentType]
    return hashlib.sha256(data).hexdigest()[:_DIGEST_CHARS]


def record_compaction(
    given: Sequence[ModelMessage], left: list[ModelMessage], summary: CompactionPart, history: Sequence[ModelMessage]
) -> tuple[list[ModelMessage], CompactionPart]:
    """*left* and *summary*, recording the full history its compaction stood for and *left*, for `effective_history`.

    *given* is a request's version of *history*, the run's: a part it changed is recorded as *history* holds it,
    which is what a store keeps.
    """
    originals = _originals(history, given)
    entries = [_Entry(originals.get(id(entry.part), entry.part), entry.message) for entry in _entries(given)]
    given_messages = {id(message) for message in given}
    groups = {id(message): index for index, message in enumerate(left)}
    try:
        base, tail, size, positions = _full_history(entries, [_digest(entry) for entry in entries])
        layout = [
            _left_item(
                _Entry(originals.get(id(entry.part), entry.part), entry.message),
                summary,
                positions,
                given_messages,
                groups,
            )
            for entry in _entries(left)
        ]
    except PydanticSerializationError:
        # A part that doesn't serialize, like one whose metadata isn't JSON, can't be digested: no record is kept.
        return left, summary
    record: dict[str, object] = {'given': tail, 'size': size, 'left': layout}
    if base is not None:
        record['base'] = base
    metadata = dict(summary.metadata or {})
    namespace = metadata.get(_RESERVED_METADATA_KEY)
    metadata[_RESERVED_METADATA_KEY] = {**(namespace if is_str_dict(namespace) else {}), REPLAY_METADATA_KEY: record}
    recorded = replace(summary, metadata=metadata)
    _written[id(recorded)] = recorded
    return [_with_part(message, summary, recorded) for message in left], recorded


def _originals(
    history: Sequence[ModelMessage], given: Sequence[ModelMessage]
) -> dict[int, ModelRequestPart | ModelResponsePart]:
    """The part of *history*, read as `effective_history` reads it, that each part *given*, its request version, changed."""
    read = effective_history(history) or list(history)
    if len(read) != len(given):
        return {}
    return {
        id(changed): original
        for kept, sent in zip(read, given)
        if len(kept.parts) == len(sent.parts)
        for original, changed in zip(kept.parts, sent.parts)
        if original is not changed
    }


def _left_item(
    entry: _Entry, summary: CompactionPart, positions: dict[int, int], given_messages: set[int], groups: dict[int, int]
) -> dict[str, object]:
    """How the record names *entry*, a part of the history the compaction left: see `REPLAY_METADATA_KEY`."""
    if entry.part is summary:
        return {'kind': 'summary'}
    if (position := positions.get(id(entry.part))) is None:
        if isinstance(entry.part, UserPromptPart) and not is_receipt_part(entry.part):
            part = _REQUEST_PART.dump_python(entry.part, mode='json')
            return {'kind': 'kept', 'digest': _digest(entry), 'part': part, 'message': groups[id(entry.message)]}
        return {'kind': 'added', 'digest': _digest(entry)}
    kind = 'given' if id(entry.message) in given_messages else 'copy'
    return {'kind': kind, 'index': position, 'digest': _digest(entry)}


def _with_part(message: ModelMessage, old: CompactionPart, new: CompactionPart) -> ModelMessage:
    """*message*, with *new* in place of *old* if it holds it."""
    if not any(part is old for part in message.parts):
        return message
    return replace(message, parts=[new if part is old else part for part in message.parts])


def _full_history(entries: list[_Entry], digests: list[str]) -> tuple[str | None, list[str], int, dict[int, int]]:
    """The full history *entries* stand for: its base, the digests after it, its size, and each entry's position in it.

    A history starting with what an earlier summary's compaction left stands for the full history that summary
    records, followed by the rest. The parts that compaction added, and the summary itself, have no position: a
    store doesn't keep them as part of the full history. Any other history stands for itself.
    """
    found = next(
        ((index, record) for index, entry in enumerate(entries) if (record := _record(entry.part)) is not None), None
    )
    if found is None or not _starts_with_left(*found, digests):
        return None, digests, len(digests), {id(entry.part): index for index, entry in enumerate(entries)}
    summary, record = found
    count = len(record.left)
    positions = _left_positions(record, entries[:count], digests[:count])
    for index, entry in enumerate(entries[count:]):
        positions[id(entry.part)] = record.size + index
    rest = digests[count:]
    part = entries[summary].part
    if _written.get(id(part)) is part:
        # Written in this process, so maybe never stored: its full history goes in this one instead.
        return record.base, [*record.given, *rest], record.size + len(rest), positions
    return digests[summary], rest, record.size + len(rest), positions


def _starts_with_left(summary: int, record: _Record, digests: list[str]) -> bool:
    """Whether the history with *digests* starts with what *record*'s compaction left, its summary at *summary*."""
    count = len(record.left)
    if count > len(digests) or summary >= count:
        return False
    expected = [digests[summary] if item.kind == 'summary' else item.digest for item in record.left]
    # Merging the requests of the history it left can reorder the parts within one, so they're compared as a whole.
    return Counter(expected) == Counter(digests[:count])


def _left_positions(record: _Record, entries: list[_Entry], digests: list[str]) -> dict[int, int]:
    """The position in *record*'s full history of each of *entries*, the history it left, that has one."""
    available: dict[str, list[int]] = {}
    for item in record.left:
        if item.kind in ('given', 'copy'):
            available.setdefault(item.digest, []).append(item.index)
    positions: dict[int, int] = {}
    for entry, digest in zip(entries, digests):
        if indices := available.get(digest):
            positions[id(entry.part)] = indices.pop(0)
    return positions


def _record(part: ModelRequestPart | ModelResponsePart) -> _Record | None:
    """What a summary records, or `None` for any other part or a record this release can't read."""
    if not is_summary_part(part):
        return None
    assert part.metadata is not None
    namespace = part.metadata.get(_RESERVED_METADATA_KEY)
    record = namespace.get(REPLAY_METADATA_KEY) if is_str_dict(namespace) else None
    return _parse_record(record) if is_str_dict(record) else None


def _parse_record(record: dict[str, object]) -> _Record | None:
    """*record* as stored, read, or `None` if it isn't one this release wrote."""
    base, given, size, left = record.get('base'), record.get('given'), record.get('size'), record.get('left')
    if not (base is None or isinstance(base, str)) or not isinstance(size, int):
        return None
    if not isinstance(given, list) or not isinstance(left, list):
        return None
    digests = [digest for digest in given if isinstance(digest, str)]  # pyright: ignore[reportUnknownVariableType]
    layout = [_parse_left(item, size) for item in left]  # pyright: ignore[reportUnknownVariableType,reportUnknownArgumentType]
    parsed = [item for item in layout if item is not None]
    if len(digests) != len(given) or len(parsed) != len(layout) or len(digests) > size:  # pyright: ignore[reportUnknownArgumentType]
        return None
    if [item.kind for item in parsed].count('summary') != 1:
        return None
    return _Record(base, digests, size, parsed)


def _parse_left(item: object, size: int) -> _Left | None:
    if not is_str_dict(item):
        return None
    kind, index, digest = item.get('kind'), item.get('index'), item.get('digest')
    if kind == 'summary':
        return _Left('summary')
    if not isinstance(digest, str):
        return None
    if kind == 'added':
        return _Left('added', digest=digest)
    if kind == 'kept' and isinstance(message := item.get('message'), int) and is_str_dict(stored := item.get('part')):
        try:
            part = _REQUEST_PART.validate_python(stored)
        except ValidationError:
            return None
        if isinstance(part, UserPromptPart) and _digest(_Entry(part, ModelRequest(parts=[part]))) == digest:
            return _Left('kept', index=message, digest=digest, part=part)
        return None
    if kind in ('given', 'copy') and isinstance(index, int) and 0 <= index < size:
        return _Left('given' if kind == 'given' else 'copy', index=index, digest=digest)
    return None


def _resolve(record: _Record, records: dict[str, _Record]) -> list[str] | None:
    """Every digest of the full history *record* stands for, its bases' from *records*, or `None` if it can't be read.

    That is when a base is missing, the chain of bases is longer than `_MAX_BASES`, or a record's `size` doesn't
    match the parts it and its bases name. The chain is walked in a loop and each record's digests are copied once,
    so the work is linear in the records' size.
    """
    chain = [record]
    while (base := chain[-1].base) is not None:
        if len(chain) > _MAX_BASES or (found := records.get(base)) is None:
            return None
        chain.append(found)
    full: list[str] = []
    for link in reversed(chain):
        full.extend(link.given)
        if len(full) != link.size:
            return None
    if any(item.kind in ('given', 'copy') and full[item.index] != item.digest for item in record.left):
        # The record names a part of the history it left as a given part that isn't that part.
        return None
    return full


_must_compact: WeakValueDictionary[int, ModelRequestPart | ModelResponsePart] = WeakValueDictionary()
"""A part of the last message of each history `sent_history` sent that a compaction of it has to summarize, by `id`.

A part rather than the message: a request's attempt may hold a copy of the message, with the same parts.
"""


def sent_history(history: Sequence[ModelMessage], sent: Sequence[ModelMessage]) -> list[ModelMessage] | None:
    """What a request sends instead of *sent*, its version of *history*, when *history* kept what a summary replaced.

    That is `effective_history(history)`, matched as a store keeps it, with the request's changes to what it keeps,
    such as a redaction. A request an earlier hook added messages to is read as it is.

    The history it reads keeps messages of the one it sends ahead of the summary they follow, which the sent history
    leaves out. A compaction keeps what a request left out right before the messages it keeps, so it has to summarize
    every message up to the first one past those, or one would come back into the history (see `compaction_floor`).
    """
    if len(sent) != len(history):
        history = sent
    if (view := effective_history(history)) is None:
        return None
    result = _with_changes(history, sent, view)
    _note_floor(history, view, result)
    return result


def _with_changes(
    history: Sequence[ModelMessage], sent: Sequence[ModelMessage], view: list[ModelMessage]
) -> list[ModelMessage]:
    """*view*, read from *history*, with the changes *sent*, a request's version of *history*, made to what it keeps."""
    changed = {id(original): version for original, version in zip(history, sent) if original is not version}
    parts = {
        id(original): version
        for message in history
        if (request := changed.get(id(message))) is not None and len(request.parts) == len(message.parts)
        for original, version in zip(message.parts, request.parts)
    }
    return [
        changed[id(message)]
        if id(message) in changed
        else replace(message, parts=[parts.get(id(part), part) for part in message.parts])
        if any(id(part) in parts for part in message.parts)
        else message
        for message in view
    ]


def _note_floor(history: Sequence[ModelMessage], view: list[ModelMessage], sent: list[ModelMessage]) -> None:
    """Note the last message of *sent*, *view* as a request sends it, that a compaction of it has to summarize."""
    positions = {id(message): index for index, message in enumerate(history)}
    shown = {id(message) for message in view}
    last_left_out = max(index for index, message in enumerate(history) if id(message) not in shown)
    after = next((index for index, message in enumerate(view) if positions.get(id(message), -1) > last_left_out), None)
    if after is not None and after > 0:
        # A message sent as it is ends at its own position, so the one past the left-out messages is summarized too.
        last = sent[after if id(view[after - 1]) in positions else after - 1]
        _must_compact[id(last.parts[0])] = last.parts[0]


def compaction_floor(messages: Sequence[ModelMessage]) -> int:
    """How many of *messages*, a history `sent_history` sent, a compaction of them has to summarize; 0 for any other."""
    return next(
        (
            index + 1
            for index, message in enumerate(messages)
            for part in message.parts
            if _must_compact.get(id(part)) is part
        ),
        0,
    )


def history_to_compact(messages: list[ModelMessage]) -> list[ModelMessage]:
    """`sent_history(messages, messages)`, or *messages* when they don't stand for another history."""
    return sent_history(messages, messages) or messages


def effective_history(messages: Sequence[ModelMessage]) -> list[ModelMessage] | None:
    """The history *messages* stand for when they kept every message their newest summary replaced, or `None`.

    That summary's record names each part of the full history its compaction stood for. The parts before the
    summary, and after it until the last of those, must be exactly those parts in order, apart from what a store
    keeps of earlier compactions and copies of given parts the compaction moved into new messages; the parts the
    compaction added must follow, in order. The result is the history the compaction left, followed by every
    part after those.

    Anything else returns `None`, so the history is compacted as it is and no message a summary didn't replace is
    left out. That includes a history that is already compacted, as a run's `all_messages()` is.
    """
    try:
        return _effective_history(messages)
    except PydanticSerializationError:
        # A part that doesn't serialize, like one whose metadata isn't JSON, can't be matched against a record.
        return None


def _effective_history(messages: Sequence[ModelMessage]) -> list[ModelMessage] | None:
    entries = _entries(messages)
    recorded = [(index, record) for index, entry in enumerate(entries) if (record := _record(entry.part)) is not None]
    if not recorded:
        return None
    summary_index, record = recorded[-1]
    records = {_digest(entries[index]): older for index, older in recorded[:-1]}
    if (full := _resolve(record, records)) is None:
        return None
    # What earlier compactions left besides the full history: their summaries, copies and added parts.
    earlier = Counter([*records, *(extra for older in records.values() for extra in older.extras())])
    candidates = [entry for index, entry in enumerate(entries) if index != summary_index]
    matched = _match(record, full, candidates, earlier)
    if matched is None or matched.end < summary_index:
        return None
    summary = entries[summary_index]
    left = _left_entries(record, summary, matched)
    if _drops_operator_text(candidates[: matched.end], left):
        return None
    # The summary's request is sent as a copy: the history holds it after parts this view sends after it, so a request
    # that held the original would show core those parts out of order, and core would leave them out of a compaction.
    fresh = replace(summary.message, parts=[replace(part) for part in summary.message.parts])
    copies = {id(part): copy for part, copy in zip(summary.message.parts, fresh.parts)}
    left = [_Entry(copies[id(entry.part)], fresh) if entry.message is summary.message else entry for entry in left]
    # A message without parts, like the request `Agent.compact_history` compacts with, holds no entry, so it's kept.
    empty = len(messages) - next(index for index in range(len(messages), 0, -1) if messages[index - 1].parts)
    return [*_messages([*left, *candidates[matched.end :]]), *messages[len(messages) - empty :]]


def _left_entries(record: _Record, summary: _Entry, matched: _Matched) -> list[_Entry]:
    """The history the compaction that wrote *summary* left, from the parts *matched* found for its *record*."""
    added = iter(matched.added)
    kept: dict[int, ModelRequest] = {}
    for item in record.left:
        if item.part is not None:
            kept[item.index] = ModelRequest(parts=[*(kept[item.index].parts if item.index in kept else ()), item.part])
    entries: list[_Entry] = []
    for item in record.left:
        if item.kind == 'summary':
            entries.append(summary)
        elif item.kind == 'added':
            entries.append(next(added))
        elif item.part is not None:
            message = kept[item.index]
            entries.append(_Entry(message.parts[sum(entry.message is message for entry in entries)], message))
        else:
            entries.append(matched.given[item.index])
    return entries


def _drops_operator_text(replaced: list[_Entry], left: list[_Entry]) -> bool:
    """Whether reading the history as *left* would leave out text in the application's voice that *replaced* holds.

    That is a system prompt, an instruction, or any other part with operator authority that *left* doesn't hold,
    itself or an identical copy: a store keeps a copy of the standing system prompt each compaction keeps, and only
    one of them is sent. A compaction receipt is the one exception: it only describes an earlier compaction, which
    the newer summary's own receipt supersedes.

    Summaries never leave such a part out, so this only stops a record that doesn't describe the history, such as
    one a client forged, from taking the application's text out of what the model is sent.
    """
    kept = {id(entry.part) for entry in left}
    kept_digests = {_digest(entry) for entry in left}
    return any(
        isinstance(entry.message, ModelRequest)
        and id(entry.part) not in kept
        and not isinstance(entry.part, CompactionReceiptPart)
        and effective_authority(entry.part) == 'operator'  # pyright: ignore[reportArgumentType]
        and _digest(entry) not in kept_digests
        for entry in replaced
    )


@dataclass
class _Matched:
    """The entries a summary's record matched so far: its full history's and the added ones, and where the rest start."""

    full: list[str]
    copies: Counter[str]
    """Copies a store can keep of given parts the compaction moved into new messages, which may be missing."""
    earlier: Counter[str]
    pending_added: list[str]
    given: list[_Entry] = field(default_factory=list[_Entry])
    added: list[_Entry] = field(default_factory=list[_Entry])
    end: int = 0

    @property
    def done(self) -> bool:
        return len(self.given) == len(self.full) and not self.pending_added

    def take(self, entry: _Entry) -> bool:
        """Take *entry* as the next given part, the next added part, or a copy a store kept; `False` if it is none."""
        digest = _digest(entry)
        needs_given = len(self.given) < len(self.full)
        if needs_given and digest == self.full[len(self.given)]:
            self.given.append(entry)
        elif self.pending_added and digest == self.pending_added[0]:
            self.added.append(entry)
            self.pending_added.pop(0)
        elif needs_given and self.copies[digest] > 0:
            self.copies[digest] -= 1
        elif needs_given and self.earlier[digest] > 0:
            self.earlier[digest] -= 1
        else:
            return False
        return True


def _match(record: _Record, full: list[str], candidates: list[_Entry], earlier: Counter[str]) -> _Matched | None:
    """Match *candidates*, the history without the summary, against *record*, whose full history is *full*.

    Each part is digested only once it is reached, so a history that doesn't match, as an already compacted one
    doesn't, is told apart from its first parts.
    """
    matched = _Matched(
        full,
        Counter(item.digest for item in record.left if item.kind in ('copy', 'kept')),
        earlier,
        [item.digest for item in record.left if item.kind == 'added'],
    )
    while matched.end < len(candidates) and not matched.done:
        if not matched.take(candidates[matched.end]):
            return None
        matched.end += 1
    return matched if matched.done else None


def _messages(entries: list[_Entry]) -> list[ModelMessage]:
    """Messages holding *entries*: each run of parts of one message is that message, or a copy of it with just them."""
    messages: list[ModelMessage] = []
    run: list[_Entry] = []
    for entry in [*entries, None]:
        if run and (entry is None or entry.message is not run[0].message):
            source = run[0].message
            parts = [item.part for item in run]
            if len(parts) == len(source.parts) and all(a is b for a, b in zip(parts, source.parts)):
                messages.append(source)
            else:
                messages.append(replace(source, parts=parts))
            run = []
        if entry is not None:
            run.append(entry)
    return messages
