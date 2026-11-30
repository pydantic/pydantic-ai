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

from pydantic import TypeAdapter

from pydantic_ai._utils import is_str_dict
from pydantic_ai.messages import (
    CompactionPart,
    ModelMessage,
    ModelRequest,
    ModelRequestPart,
    ModelResponsePart,
    _merge_consecutive_messages,  # pyright: ignore[reportPrivateUsage]
)
from pydantic_ai_harness.compaction._summary import is_summary_part

REPLAY_METADATA_KEY = 'pydantic-ai-harness.compaction.summary.replay.v1'
"""`CompactionPart.metadata` key recording the full history a summary's compaction stood for and the one it left.

Its value is a dict:

- `given`: a digest of each part of the full history the compaction was given, in order. When that history
  starts with what an earlier stored summary left, `base` holds the earlier summary's digest, and `given` only the
  parts after the ones that summary recorded: the full history is that summary's, then these.
- `size`: the number of parts in the full history.
- `left`: each part of the history the compaction left, in order: `{'kind': 'summary'}` for the summary itself,
  `{'kind': 'given', 'index': i, 'digest': d}` for part `i` of the full history in its own message,
  `{'kind': 'copy', ...}` for one in a new message, which a store can keep again as a message of its own, and
  `{'kind': 'added', 'digest': d}` for a part the compaction added, such as a receipt.

Metadata never reaches the model. A summary written before this was recorded doesn't have it, so the history it is
in is compacted as it is.
"""

_DIGEST_CHARS = 32
"""Hex characters kept of a part's SHA-256 digest: 128 bits, so two different parts don't share one."""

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

    kind: Literal['summary', 'given', 'copy', 'added']
    index: int = 0
    """Its position in the full history, for `given` and `copy`."""
    digest: str = ''
    """Its digest, for every kind but `summary`."""


@dataclass(frozen=True)
class _Record:
    """What a summary records: see `REPLAY_METADATA_KEY`."""

    base: str | None
    given: list[str]
    size: int
    left: list[_Left]

    def extras(self) -> list[str]:
        """The digests of the parts a store can keep of the left history besides the full one: copies and added."""
        return [item.digest for item in self.left if item.kind in ('copy', 'added')]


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
    given: Sequence[ModelMessage], left: list[ModelMessage], summary: CompactionPart
) -> list[ModelMessage]:
    """*left*, with *summary* recording the full history its compaction stood for and *left*, for `effective_history`."""
    entries = _entries(given)
    base, tail, size, positions = _full_history(entries, [_digest(entry) for entry in entries])
    given_messages = {id(message) for message in given}
    record: dict[str, object] = {
        'given': tail,
        'size': size,
        'left': [_left_item(entry, summary, positions, given_messages) for entry in _entries(left)],
    }
    if base is not None:
        record['base'] = base
    recorded = replace(summary, metadata={**(summary.metadata or {}), REPLAY_METADATA_KEY: record})
    _written[id(recorded)] = recorded
    return [_with_part(message, summary, recorded) for message in left]


def _left_item(
    entry: _Entry, summary: CompactionPart, positions: dict[int, int], given_messages: set[int]
) -> dict[str, object]:
    """How the record names *entry*, a part of the history the compaction left: see `REPLAY_METADATA_KEY`."""
    if entry.part is summary:
        return {'kind': 'summary'}
    if (position := positions.get(id(entry.part))) is None:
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
    record = part.metadata.get(REPLAY_METADATA_KEY)
    if not is_str_dict(record):
        return None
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
    if kind in ('given', 'copy') and isinstance(index, int) and 0 <= index < size:
        return _Left('given' if kind == 'given' else 'copy', index=index, digest=digest)
    return None


def _resolve(record: _Record, records: dict[str, _Record]) -> list[str] | None:
    """Every digest of the full history *record* stands for, its base's from *records*, or `None` if one is missing.

    A base is named by its digest, which covers its own record, so a chain of bases can't loop.
    """
    full = record.given
    if record.base is not None:
        base = records.get(record.base)
        base_full = None if base is None else _resolve(base, records)
        if base_full is None:
            return None
        full = [*base_full, *record.given]
    return full if len(full) == record.size else None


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
    added = iter(matched.added)
    left = [
        entries[summary_index]
        if item.kind == 'summary'
        else next(added)
        if item.kind == 'added'
        else matched.given[item.index]
        for item in record.left
    ]
    return _merge_consecutive_messages(_messages([*left, *candidates[matched.end :]]))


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
        Counter(item.digest for item in record.left if item.kind == 'copy'),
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
