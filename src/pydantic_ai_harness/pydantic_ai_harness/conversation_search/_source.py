"""History sources: where the search corpus comes from.

The search layer never persists anything itself. It consumes a `HistorySource` --
"enumerate persisted runs, yield each run's durable message record" -- and ships
`SnapshotHistorySource`, an adapter that recovers that record from the snapshots a
`pydantic_ai_harness.step_persistence.StepPersistence` capability already writes.

The adapter exists because today's step-persistence substrate stores per-boundary
full-history snapshots, and compaction strategies that persist their edits (e.g.
`SummarizingCompaction`) carry those edits into later snapshots: the latest snapshot
is then post-compaction, but earlier snapshots of the same run still hold the
originals, so reconciling what each snapshot carries forward against the
accumulated history and excluding compaction artifacts recovers the durable record.
Each snapshot is lined up with the messages that end the accumulated history, so
byte-identical messages at distinct positions remain in the record, except where a
snapshot that dropped messages also repeats an earlier reply that has no response ID.
A substrate that keeps an append-only entry log (the session-tree direction of
pydantic/pydantic-ai#9001) can implement `HistorySource` directly via replay and
replace the adapter without touching the search layer.

A `SearchableHistorySource` is the alternative: it searches its own index and returns
`HistoryMatch`es, so the search layer loads and ranks nothing.
"""

from __future__ import annotations

import hashlib
import json
from collections import Counter
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, replace
from datetime import UTC, datetime
from itertools import chain, takewhile
from typing import Any, Protocol, runtime_checkable

import anyio

from pydantic_ai import RunContext
from pydantic_ai._utils import is_str_dict
from pydantic_ai.messages import (
    CompactionPart,
    InstructionBaselinePart,
    InstructionDeltaPart,
    ModelMessage,
    ModelMessagesTypeAdapter,
    ModelRequest,
    ModelRequestPart,
    SystemPromptPart,
)
from pydantic_ai_harness.compaction._receipts import is_receipt_part
from pydantic_ai_harness.compaction._reset_compaction import is_reset_part
from pydantic_ai_harness.compaction._summary import is_legacy_summary, is_summary_part
from pydantic_ai_harness.step_persistence import ContinuableSnapshot, RunRecord


@runtime_checkable
class HistorySource(Protocol):
    """A source of persisted conversation history for the search corpus.

    This is the seam between the search layer and whatever substrate persists
    history. `SnapshotHistorySource` implements it over step-persistence
    snapshot stores; an event-sourced substrate can implement it via replay.
    """

    async def list_runs(self) -> list[RunRecord]:
        """Return all persisted runs, sorted by `started_at` ascending."""
        ...  # pragma: no cover

    async def run_history(self, *, run_id: str) -> list[ModelMessage]:
        """Return one run's durable message record, in message order.

        The record contains the original messages, including any that compaction
        later dropped from the live context, and excludes derived compaction
        artifacts (e.g. summary messages and reset notices). An unknown `run_id` yields `[]`.
        """
        ...  # pragma: no cover


@dataclass(frozen=True, kw_only=True)
class HistoryMatch:
    """One result of `SearchableHistorySource.search`: a match and the messages around it."""

    messages: Sequence[ModelMessage]
    """The matching message with its surrounding messages, in message order."""

    conversation_id: str | None
    """The conversation the match was found in.

    Under `scope='conversation'` the search drops a match whose value is not the calling run's
    conversation. For history that two conversations share, such as a fork's, use the conversation being searched.
    """

    run_id: str | None = None
    """The run that persisted the match, if the source knows it. The model can pass it back as `run_id`."""

    first_index: int | None = None
    """The position of `messages[0]` in its history, to number the excerpt. `None` leaves it unnumbered."""

    timestamp: datetime | None = None
    """When the matched message (or, for `LogfireHistorySource`, the run span that added it) was recorded, if known.
    Shown in the excerpt header in UTC."""

    title: str | None = None
    """The conversation's title, if the source knows it. Sanitized and shown at the end of the excerpt header."""


class HistoryMatches(list[HistoryMatch]):
    """The matches of a search that may have left messages out, such as one bounded to the newest messages.

    `SearchableHistorySource.search` can return one in place of a plain list. When `searched_messages` is below
    `total_messages`, or `total_messages` is `None`, the tool result says that older messages were not searched.
    """

    def __init__(
        self, matches: Iterable[HistoryMatch] = (), *, searched_messages: int, total_messages: int | None
    ) -> None:
        super().__init__(matches)
        self.searched_messages = searched_messages
        """How many of the newest in-scope messages the search covered."""
        self.total_messages = total_messages
        """How many messages are in scope, or `None` when the search stopped before it reached them all, as one
        bounded in time does."""


@runtime_checkable
class SearchableHistorySource(Protocol):
    """A history source that searches and ranks its own index.

    Pass one where a `HistorySource` goes: the search then calls `search` instead of loading and ranking
    every run. A source counts as searchable when it has a `search` method, even if it also implements
    `HistorySource`.

    The source is what keeps conversations apart: search only the history `conversation_id` and `run_id`
    allow, surrounding messages included. Like `HistorySource.run_history`, match the original messages, not compaction summaries.
    `search` is awaited on the event loop, so run blocking index queries in a thread.
    """

    async def search(
        self,
        query: str,
        *,
        conversation_id: str | None,
        run_id: str | None,
        limit: int,
        context_lines: int,
    ) -> Sequence[HistoryMatch]:
        """Return up to `limit` matches for `query`, best first, without repeating a message across matches.

        Args:
            query: The model's query, at most 1,000 characters and 32 unique terms.
            conversation_id: Search only this conversation. `None` only under `scope='all'`.
            run_id: Search only this run, when not `None`.
            limit: The most matches to return.
            context_lines: How many messages to include before and after each matching message.
        """
        ...  # pragma: no cover


@dataclass(frozen=True)
class RunScope:
    """What a `RunScopedHistorySource` returns for one search: the source to search, and a note for the model."""

    source: HistorySource | SearchableHistorySource
    """The source narrowed to the searching run, such as to its agent's own history.

    It must be the same kind of source as the one `for_run` is called on: searchable if that one is, a plain
    `HistorySource` if not. The tool's description and its scan options are chosen from the outer source when the
    toolset is built.
    """

    notice: str | None = None
    """Shown at the top of the search result, such as that this run's history is not being recorded."""


@runtime_checkable
class RunScopedHistorySource(Protocol):
    """A history source that narrows itself to the run that searches it.

    Conversation search awaits `for_run` before each search and searches the source it returns, so a source can
    scope by what the run context knows (its agent, its tracing settings, a lookup by its deps) without the
    application passing it. `for_run` must be an `async def`.
    """

    async def for_run(self, ctx: RunContext[Any]) -> RunScope:
        """Return the source to search for this run, and an optional notice for the model."""
        ...  # pragma: no cover


@runtime_checkable
class SnapshotStore(Protocol):
    """The narrow read surface `SnapshotHistorySource` needs from a snapshot store.

    A structural subset of the step-persistence stores: `InMemoryStepStore`,
    `FileStepStore`, `SqliteStepStore`, `MongoStepStore`, and `PostgresStepStore` all
    satisfy it.
    `list_snapshots` is not part of the `StepStore` protocol yet -- the shipped
    stores implement it as a plain method; promoting it into the protocol is
    proposed alongside the session-tree evolution (pydantic/pydantic-ai#9001).
    """

    async def list_runs(
        self,
        *,
        parent_run_id: str | None = None,
        conversation_id: str | None = None,
    ) -> list[RunRecord]: ...  # pragma: no cover

    async def list_snapshots(self, *, run_id: str) -> list[ContinuableSnapshot]: ...  # pragma: no cover


def _canonical_message(message: ModelMessage) -> ModelMessage:
    """Return a copy of `message` with framework-stamped fields cleared.

    pydantic-ai stamps `timestamp`, `run_id`, and `conversation_id` onto a
    message (and fills `instructions` on requests) after the boundary snapshot
    that first carries it is serialized, so the same logical message has
    different bytes before and after stamping. It likewise appends instruction
    bookkeeping to a request that an earlier snapshot already holds: an
    `InstructionDeltaPart` when an `on_change='append'` block changes, an
    `InstructionBaselinePart` when an instruction window opens or closes.
    A run given `message_history` also generates each dynamic system prompt in it again, in a part with a new
    `timestamp`, so that timestamp is overwritten too. An `InputGuardrail` records the lowered system prompts it
    screened on a request an earlier snapshot may already hold, in the reserved `__pydantic_ai__.input_guardrail`
    metadata, so that record is dropped too, leaving the request's other metadata. Changing exactly those makes the
    dedup key stable; every other field keeps participating in the key, so two genuinely distinct messages sharing
    parts stay distinct.
    """
    if isinstance(message, ModelRequest):
        parts = [
            replace(part, timestamp=datetime.min.replace(tzinfo=UTC))
            if isinstance(part, SystemPromptPart) and part.dynamic_ref
            else part
            for part in message.parts
            if not is_bookkeeping(part)
        ]
        return replace(
            message,
            parts=parts,
            timestamp=None,
            run_id=None,
            conversation_id=None,
            instructions=None,
            metadata=_canonical_metadata(message.metadata),
        )
    # `ModelMessage` is exactly the `ModelRequest | ModelResponse` union, so any
    # other message is a `ModelResponse`.
    return replace(message, timestamp=None, run_id=None, conversation_id=None)


_FRAMEWORK_METADATA_KEY = '__pydantic_ai__'
_SCREENING_RECORD_KEY = 'input_guardrail'
"""Where `InputGuardrail` records the lowered system prompts it screened, under the reserved framework key."""


def _canonical_metadata(metadata: dict[str, Any] | None) -> dict[str, Any] | None:
    """A request's `metadata` for its dedup key: without `InputGuardrail`'s screening record.

    `InputGuardrail` writes its record in place, keeping the order of the other keys and adding the reserved namespace
    last when it wasn't there, so taking the record out gives back the metadata as it was before the guard wrote it.
    Metadata without a record is left exactly as it is, so the key of every other request, which
    `SqliteIndexedHistorySource` stores, doesn't change.
    """
    framework = (metadata or {}).get(_FRAMEWORK_METADATA_KEY)
    if not is_str_dict(framework) or _SCREENING_RECORD_KEY not in framework:
        return metadata
    assert metadata is not None
    rest = {key: value for key, value in framework.items() if key != _SCREENING_RECORD_KEY}
    kept = {
        key: rest if key == _FRAMEWORK_METADATA_KEY else value
        for key, value in metadata.items()
        if key != _FRAMEWORK_METADATA_KEY or rest
    }
    return kept or None


def message_hash(message: ModelMessage) -> str:
    """Return a stable content hash of a single message.

    Dedup keys off serialized content, not object identity: consecutive snapshots
    re-serialize the same growing history, and durable executors (Temporal, DBOS)
    re-instantiate messages between steps, so identity-based dedup would re-append.
    The hash is computed over `ModelMessagesTypeAdapter` bytes, so it is stable
    across snapshot round-trips and replay. Framework-stamped metadata is cleared
    first, see `_canonical_message`, so the overlap survives the stamping that
    pydantic-ai applies after the boundary snapshot is saved.
    """
    return hashlib.sha256(ModelMessagesTypeAdapter.dump_json([_canonical_message(message)])).hexdigest()


def kept_tail(record: Sequence[str], snapshot: Sequence[str]) -> tuple[int, int, int]:
    """Return where the newest messages of `record` still in `snapshot` end in each, and how many there are.

    They are the messages a compaction left alone: it edits, drops and adds messages ahead of the newest ones. Where
    it edited the newest ones too, those are skipped. Where `snapshot` holds them more than once, the first place
    counts, so a repeat that follows is new.
    """
    held = set(snapshot)
    record_end = len(record)
    while record_end and record[record_end - 1] not in held:
        record_end -= 1
    # How far the record matches backwards from each end in `snapshot`, from the Z-algorithm over both reversed, in
    # linear time: comparing from every end afresh is quadratic in a history of repeated messages.
    reversed_keys: list[str | None] = [*reversed(record[:record_end]), None, *reversed(snapshot)]
    matched = [0] * len(reversed_keys)
    left = right = 0
    for i in range(1, len(reversed_keys)):
        if i < right:
            matched[i] = min(right - i, matched[i - left])
        while i + matched[i] < len(reversed_keys) and reversed_keys[matched[i]] == reversed_keys[i + matched[i]]:
            matched[i] += 1
        if i + matched[i] > right:
            left, right = i, i + matched[i]
    snapshot_end = length = 0
    for end in range(1, len(snapshot) + 1):
        if (run := matched[len(reversed_keys) - end]) > length:
            snapshot_end, length = end, run
    return record_end, snapshot_end, length


def part_hashes(message: ModelMessage) -> list[str]:
    """Hash each part of `message`, to recognize its content in another message.

    A response's part is hashed with the rest of its response, such as the response ID, which tells two replies with
    the same text apart. A request's part is hashed alone, since compaction can move it to another request. The parts
    `message_hash` leaves out have no hash here either, and a message with no others has its own `message_hash`.
    """
    hashes = [hash_ for index in range(len(message.parts)) if (hash_ := part_hash(message, index)) is not None]
    return hashes or [message_hash(message)]


def part_hash(message: ModelMessage, index: int) -> str | None:
    """The `part_hashes` entry of `message`'s part `index`, or `None` for instruction bookkeeping.

    `SqliteIndexedHistorySource` hashes the parts of stored messages one at a time through this, so its keys match
    the ones `part_hashes` gives the same message.
    """
    if isinstance(message, ModelRequest):
        part = message.parts[index]
        return None if is_bookkeeping(part) else message_hash(ModelRequest(parts=[part]))
    return message_hash(replace(message, parts=[message.parts[index]]))


def is_bookkeeping(part: object) -> bool:
    """Whether `part` is instruction bookkeeping, which message and part hashes leave out."""
    return isinstance(part, InstructionDeltaPart | InstructionBaselinePart)


def delta_keys(message: ModelMessage) -> list[str]:
    """Keys of the instruction changes `message` carries, which `part_hashes` leaves out.

    Built from the fields that define a change, not its `repr`: `SqliteIndexedHistorySource` stores these keys, so
    they must match the ones a later pydantic-ai release computes for the same change.
    """
    if not isinstance(message, ModelRequest):
        return []
    return [
        hashlib.sha256(json.dumps([str(part.id), part.content, part.base_hash, part.authority]).encode()).hexdigest()
        for part in message.parts
        if isinstance(part, InstructionDeltaPart)
    ]


def inherited_count(message_keys: Sequence[Sequence[str]], seen: set[str]) -> int:
    """How many of a run's leading messages hold nothing that earlier runs don't, adding the run's keys to `seen`.

    A run started with `message_history` persists that history again as the head of its own record. `message_keys` are
    the `part_hashes` and `delta_keys` of each message of the run, and `seen` those of the runs before it: compared by
    part, since continuing a compacted history merges the requests it kept. Everything from the first message holding
    something new is the run's own, repeats included.
    """
    inherited = sum(1 for _ in takewhile(seen.issuperset, message_keys))
    seen.update(chain.from_iterable(message_keys))
    return inherited


def _without_held_parts(messages: Sequence[ModelMessage], held: Counter[str]) -> list[ModelMessage]:
    """*messages* without the parts `held` counts, and without the messages that leaves empty.

    Compared by part, since compaction regroups the parts of requests and edits one part next to others. A part that
    `messages` repeats more often than `held` counts stays.
    """
    unmatched = Counter(held)

    def is_new(key: str) -> bool:
        unmatched[key] -= 1
        return unmatched[key] < 0

    out: list[ModelMessage] = []
    for message in messages:
        # `part_hashes` skips the instruction bookkeeping, so its hashes line up with the other parts.
        keys = iter(part_hashes(message))
        if isinstance(message, ModelRequest):
            kept = [part for part in message.parts if is_bookkeeping(part) or is_new(next(keys))]
            if not all(is_bookkeeping(part) for part in kept):
                out.append(replace(message, parts=kept))
        elif kept := [part for part in message.parts if is_new(next(keys))]:
            out.append(replace(message, parts=kept))
    return out


def without_compaction_artifacts(messages: Sequence[ModelMessage]) -> list[ModelMessage]:
    """*messages* without what compaction wrote into them, which is never indexed.

    That is the summary `SummarizingCompaction` marks as its own, the notice and current state `ResetCompaction`
    leaves, and any strategy's receipt or truncation note, an application's included: each compaction writes a new one
    in place of the last. A summary an application wrote itself stays searchable. In a history saved before
    `SummarizingCompaction` wrote one, the summary is a system prompt opening with `SUMMARY_PREFIX`. Only these parts
    are removed, since continuing a history merges their requests with the real turns next to them; a request left with
    nothing else is dropped.

    `SqliteIndexedHistorySource` keeps what this finds per stored message. Its format fingerprint covers a probe of
    each part named here; a new kind of artifact needs a probe there, in `_fts._keys_fingerprint`.
    """
    out: list[ModelMessage] = []
    for message in messages:
        if isinstance(message, ModelRequest) and any(_is_compaction_artifact(part) for part in message.parts):
            parts = [part for part in message.parts if not _is_compaction_artifact(part)]
            if not parts:
                continue
            message = replace(message, parts=parts)
        out.append(message)
    return out


def _is_compaction_artifact(part: ModelRequestPart) -> bool:
    """Whether *part* is one of the parts `without_compaction_artifacts` removes.

    A `CompactionPart` of kind `'summary'` counts only when `SummarizingCompaction` marked it, since an application
    writes summaries too.
    """
    if isinstance(part, CompactionPart):
        return part.kind == 'truncation' or is_summary_part(part)
    return is_legacy_summary(part) or is_reset_part(part) or is_receipt_part(part)


class SnapshotHistorySource:
    """Recover each run's durable message record from its persisted snapshots.

    Reads the same store instance a `StepPersistence` capability writes to. Each
    snapshot holds the full live history at one step boundary; compaction edits
    persist forward, so later snapshots may have dropped early originals or replaced
    them with a summary. Iterating snapshots in write order, skipping compaction
    artifacts, and adding only what each snapshot holds beyond the accumulated history
    yields the originals plus everything compaction never touched. A message that
    compaction keeps, such as the conversation's first request, is in the record once.
    Repeated byte-identical messages at distinct sequence positions are preserved, unless
    a snapshot that dropped messages also repeats an earlier reply that has no response
    ID: the repeat can then be taken for the reply it repeats.

    The shipped stores' `list_snapshots` defaults to `complete` snapshots only
    (mirroring `latest_snapshot`), so `interrupted` captures -- which can carry
    unsettled tool work and synthesized tool returns -- stay out of the corpus.
    """

    def __init__(self, store: SnapshotStore) -> None:
        # Fail at construction, not mid-search, when a store lacks the read seam.
        # `list_snapshots` is not part of the `StepStore` protocol, so a
        # third-party store can satisfy `StepStore` without it; without this
        # check the missing seam surfaces as an obscure `AttributeError` deep
        # inside a tool call.
        if not isinstance(store, SnapshotStore):
            raise TypeError(
                f'{type(store).__name__} is not a supported search substrate: SnapshotHistorySource '
                'needs a store providing both `list_runs` and `list_snapshots`. The shipped '
                'InMemoryStepStore, FileStepStore, SqliteStepStore, MongoStepStore, and '
                'PostgresStepStore satisfy this.'
            )
        self._store = store

    async def list_runs(self) -> list[RunRecord]:
        """Return all persisted runs, sorted by `started_at` ascending."""
        return await self._store.list_runs()

    async def run_history(self, *, run_id: str) -> list[ModelMessage]:
        """Union one run's snapshots into its durable message record.

        The snapshots are merged in a worker thread, abandoned on cancellation, so a search deadline ends the wait for
        a long run instead of waiting for its merge.
        """
        snapshots = await self._store.list_snapshots(run_id=run_id)
        return await anyio.to_thread.run_sync(_merged_snapshots, snapshots, abandon_on_cancel=True)


def _merged_snapshots(snapshots: Sequence[ContinuableSnapshot]) -> list[ModelMessage]:
    """A run's durable message record, merged from its snapshots in write order.

    `_fts._Record` repeats these steps for `SqliteIndexedHistorySource`: a change here needs the same change there,
    and `_fts._RECORD_VERSION` bumped so existing indexes rebuild their runs.
    """
    record: list[ModelMessage] = []
    record_hashes: list[str] = []
    recorded_parts: Counter[str] = Counter()
    for snapshot in snapshots:
        messages = without_compaction_artifacts(snapshot.messages)
        hashes = [message_hash(message) for message in messages]
        record_end, snapshot_end, length = kept_tail(record_hashes, hashes)
        record_start, snapshot_start = record_end - length, snapshot_end - length
        # Ahead of the tail, a snapshot only holds what a compaction kept or wrote, so a part
        # the record already has is the same one, not a repeat.
        added = _without_held_parts(messages[:snapshot_start], recorded_parts)
        new, new_hashes = messages[snapshot_end:], hashes[snapshot_end:]
        # A compaction edited or dropped these, so `new` can open with edited copies of them.
        if replaced := record[record_end:]:
            new = _without_held_parts(new, Counter(chain.from_iterable(map(part_hashes, replaced))))
            new_hashes = [message_hash(message) for message in new]
        # Keep the later copies of the tail: they carry what core added after the
        # earlier snapshot, such as an instruction change, which the hash leaves out.
        record[record_start:record_end] = [*added, *messages[snapshot_start:snapshot_end]]
        record_hashes[record_start:record_start] = [message_hash(message) for message in added]
        record.extend(new)
        record_hashes.extend(new_hashes)
        recorded_parts.update(chain.from_iterable(map(part_hashes, [*added, *new])))
    return record
