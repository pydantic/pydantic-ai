"""Pin contract: mark message content that every shipped compaction strategy must preserve.

A *pin* is a lightweight, harness-side convention that compaction treats as load-bearing: a user
pin is content marked with model-invisible `TextContent.metadata`, and a tool or model pin is a
`PinnedPart`, identified by its type. A pin is never summarized away or dropped, and if a strategy
would have discarded it, the strategy re-injects it verbatim.
Planning's plan does not need pinning because it is re-injected ephemerally every request in
`wrap_model_request`; the motivating consumers here are durable task state and a scratchpad the
model wants guaranteed to ride along.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal, overload

from pydantic_ai._capability_loads import surviving_parts
from pydantic_ai.framing import register_tag
from pydantic_ai.messages import (
    CapabilityPart,
    CompactionPart,
    DataCapabilityPart,
    ModelMessage,
    ModelRequest,
    ModelRequestPart,
    ModelSource,
    SystemPromptPart,
    TextContent,
    ToolResultSource,
    UserPromptPart,
    post_compaction_window,
)
from pydantic_ai_harness._provenance import harness_origin
from pydantic_ai_harness.memory._capability import MemorySnapshotPart

_PIN_METADATA = 'pydantic-ai-harness.compaction.pin.v1'
"""Model-invisible metadata identifying a user pin (or a legacy tool/model pin via `origin`)."""

PinSource = Literal['user', 'tool', 'model']
"""Who wrote pinned content: the user, a tool, or the model."""

_PINNED_TAG = register_tag('pinned')
"""Kept registered so a `<pinned>` lookalike in another capability's body is escaped, as core does for every registered tag."""


@dataclass(kw_only=True)
class PinnedPart(DataCapabilityPart[str], namespace='compaction', name='pinned', tag='pinned'):
    """A tool- or model-sourced pin, preserved verbatim across compaction.

    Reaches the model as `<pyai:data kind="compaction.pinned">` data on the user channel with a note in the application's
    voice naming who wrote it (`ToolResultSource` or `ModelSource`), never attributed to the user.
    Find pins in history with [`is_pinned`][pydantic_ai_harness.compaction.is_pinned] or this type.
    """


@overload
def pin(content: str, *, source: Literal['user'] = 'user') -> UserPromptPart: ...
@overload
def pin(content: str, *, source: Literal['tool', 'model']) -> PinnedPart: ...
@overload
def pin(content: str, *, source: PinSource) -> UserPromptPart | PinnedPart: ...
def pin(content: str, *, source: PinSource = 'user') -> UserPromptPart | PinnedPart:
    """Mark *content* so every shipped compaction strategy preserves it.

    Place the returned part in a `ModelRequest` in the run's message history (e.g. by a capability
    or by the user); compaction keeps it verbatim. A `'user'` pin returns a `UserPromptPart` in
    the user's voice. A `'tool'` or `'model'` pin returns a `PinnedPart` whose source matches who
    wrote it, so its `<pinned>` framing and body are never attributed to the user.
    """
    if source == 'user':
        return UserPromptPart(content=[TextContent(content, metadata=_PIN_METADATA)])
    # A pin doesn't know which tool wrote it, so `''` stands for an unnamed tool, which renders as "a tool".
    part_source = ToolResultSource(tool_name='') if source == 'tool' else ModelSource('model')
    return PinnedPart(content=content, source=part_source)


def is_pinned(part: object) -> bool:
    """Return True if *part* is a `PinnedPart`, carries the pin metadata marker, or is a capability part that survives compaction.

    That's a part whose kind declares `compaction_survival`, such as a `Memory` snapshot: the harness strategies keep
    the latest one of each key as they keep a pin, where core would add it again after any other compaction that drops
    it. A `Memory` snapshot an earlier release stored has no such policy, and is still kept.
    """
    if isinstance(part, PinnedPart | MemorySnapshotPart) or _keeps_latest(part):
        return True
    return (
        isinstance(part, UserPromptPart)
        and not isinstance(part.content, str)
        and any(
            isinstance(item, TextContent)
            and (item.metadata == _PIN_METADATA or harness_origin(item.metadata) == _PIN_METADATA)
            for item in part.content
        )
    )


def collect_pinned(messages: Sequence[ModelMessage]) -> list[ModelRequestPart]:
    """Return every pinned part found across *messages*, in order.

    Of the capability parts that survive compaction, only the latest of each key since the latest compaction, the one
    core would add again: it supersedes the earlier ones, and one before a compaction is no longer seen by the model.
    For each `Memory` scope and capability without a policy-bearing snapshot in that window, keep the last snapshot
    stored by an earlier release.
    """
    parts = [
        part for message in messages if isinstance(message, ModelRequest) for part in message.parts if is_pinned(part)
    ]
    survivors = surviving_parts(messages)
    latest = {id(part) for part in survivors}
    latest.update(_legacy_snapshot_ids(messages, survivors))
    return [
        part
        for part in parts
        if id(part) in latest or not (_keeps_latest(part) or isinstance(part, MemorySnapshotPart))
    ]


def _legacy_snapshot_ids(messages: Sequence[ModelMessage], survivors: Sequence[CapabilityPart]) -> set[int]:
    """Fall back to the last stored snapshot only for keys core didn't already select."""
    current = {(part.scope_hash, part.memory_id) for part in survivors if isinstance(part, MemorySnapshotPart)}
    # Core can restore a current snapshot ahead of a legacy one, so position alone cannot decide between them.
    stored = {
        (part.scope_hash, part.memory_id): id(part)
        for message in post_compaction_window(messages)
        for part in message.parts
        if isinstance(part, MemorySnapshotPart) and not _keeps_latest(part)
    }
    return {stored[key] for key in stored.keys() - current}


def _keeps_latest(part: object) -> bool:
    """Whether *part* is a capability part whose stored `compaction_survival` keeps the latest part of its key."""
    return isinstance(part, CapabilityPart) and part.compaction_survival is not None


def _leading_context_len(messages: Sequence[ModelMessage]) -> int:
    """Count the leading run of requests made up only of system prompts and compaction parts."""
    count = 0
    for message in messages:
        if (
            isinstance(message, ModelRequest)
            and message.parts
            and all(isinstance(p, SystemPromptPart | CompactionPart) for p in message.parts)
        ):
            count += 1
        else:
            break
    return count


def reinject_pinned(
    original: Sequence[ModelMessage],
    compacted: list[ModelMessage],
    *,
    protected_tail: int = 0,
    insert_at: int | None = None,
) -> list[ModelMessage]:
    """Re-inject any pinned parts from *original* that *compacted* dropped.

    Pinned parts already present in *compacted* are left where they are; missing ones are
    gathered into a single `ModelRequest` placed right after any leading system prompt and
    compaction-part messages, so they sit near the top of the surviving history. A no-op when *original* has
    no pins or all pins survived, so it is always safe to call. `protected_tail` bounds
    insertion to the prefix before that many unchanged trailing messages. `insert_at` places the
    recovered pins at that index instead, for a strategy whose leading messages must stay as they were.
    """
    pinned = collect_pinned(original)
    if not pinned:
        return compacted
    surviving = collect_pinned(compacted)
    missing: list[ModelRequestPart] = []
    for part in pinned:
        for index, survivor in enumerate(surviving):
            if part == survivor:
                del surviving[index]
                break
        else:
            missing.append(part)
    if not missing:
        return compacted
    leading = _leading_context_len(compacted) if insert_at is None else insert_at
    index = min(leading, len(compacted) - protected_tail)
    pin_message = ModelRequest(parts=list(missing))
    return [*compacted[:index], pin_message, *compacted[index:]]
