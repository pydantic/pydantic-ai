"""Keep deferred capabilities loaded and discovered tools discovered across compaction.

Core counts a deferred capability as loaded while the record of its load is in the
[`post_compaction_window`][pydantic_ai.messages.post_compaction_window], the same rule as tool search's
discoveries: the model's `load_capability` exchange, or else a `CapabilityLoadDeltaPart`, which a load from
code leaves. A strategy that summarizes or drops the record therefore unloads the capability: its tools
leave the request and its instructions stop being delivered, while a summary of the same turns may still
say it is loaded. So each such load is recorded again after what replaced it, as a `CapabilityLoadDeltaPart`
rather than an exchange the model never made, and core then states the capability's instructions again, on the
request that offers its tools again.

Core's compaction step calls `keep_loaded_state` once per attempt, after whichever `compact_history` hook
compacted, a provider's included. A provider compacting inside a model request runs no hook, so preparing the next
request calls it too. It's a no-op on a history it already recorded the loads in, and a plain function of messages
and capability ids, so it runs workflow-side in a durable run.

The same steps call `keep_surviving_parts`, which adds again the capability parts whose kind declares a survival
policy (see `CompactionSurvival`) that the compaction dropped, in the same place.
"""

from __future__ import annotations

from collections.abc import Collection, Iterator, Sequence
from dataclasses import dataclass, field, replace
from datetime import UTC, datetime
from itertools import groupby

from pydantic_ai._deferred_capabilities import (
    LoadExchanges,
    _holds_client_loads,  # pyright: ignore[reportPrivateUsage]
    code_unloaded_capability_ids,
    code_unloaded_prepared_tools,
)
from pydantic_ai._instructions import loaded_instruction_id, restated_lowered_instructions
from pydantic_ai.messages import (
    _PYDANTIC_AI_METADATA_KEY,  # pyright: ignore[reportPrivateUsage]
    _UNSTATED_LOADS_KEY,  # pyright: ignore[reportPrivateUsage]
    CapabilityLoadDeltaPart,
    CapabilityPart,
    CompactionPart,
    InstructionDeltaPart,
    InstructionId,
    LoadCapabilityCallPart,
    LoadCapabilityReturnPart,
    ModelMessage,
    ModelRequest,
    ModelRequestPart,
    ModelResponse,
    ModelResponsePart,
    ToolAvailabilityDeltaPart,
    _names_client_tools,  # pyright: ignore[reportPrivateUsage]
    _sanitized_request_metadata,  # pyright: ignore[reportPrivateUsage]
    post_compaction_window,
)
from pydantic_ai.tools import AgentDepsT, RunContext
from pydantic_ai.toolsets._tool_search import discovered_tool_names_in_order, parse_discovered_tools, removed_tool_names


@dataclass(frozen=True)
class _Load:
    capability_id: str
    tools: list[str] | None
    """The tools the load revealed, if any."""
    from_client: bool = False
    """Whether the load is in a client's history, as `sanitize_messages` marked it."""
    unconfirmed: bool = False
    """Whether it's a `load_capability` exchange read without knowing which capabilities only application code can load.

    Recorded again, the load is marked as a client's is, so a run drops it for such a capability, as it would the
    exchange. The reveal is the model's own, so it isn't marked as a client's: a run counts its tools as given.
    """

    private_tools: list[str] = field(default_factory=lambda: [])
    """Which of `tools` a client is never sent, as the load's reveal recorded them."""


def _loads(messages: Sequence[ModelMessage], host_only: Collection[str] | None = ()) -> dict[str, _Load]:
    """The capabilities loaded in the post-compaction window of *messages*, in load order, with the tools each revealed.

    A load is the model's `load_capability` exchange or a `CapabilityLoadDeltaPart`, and one that a later
    `CapabilityLoadDeltaPart` unloads is left out. An exchange for a capability in *host_only*, one only application
    code can load, isn't a load (see `LoadExchanges`). When *host_only* is `None`, unknown, every exchange is a load,
    one that's `unconfirmed`: a run drops it, as it would the exchange, if only application code can load the
    capability. A model's load reveals its
    tools in a `ToolAvailabilityDeltaPart` with its call's `tool_call_id`, and a load from code in the one right
    after its delta with the same `tool_call_id`: that of the tool call it was made in, or `None`. A load
    without tools leaves no reveal, so adjacency alone would credit it with someone else's. A load or reveal in a
    client's history, which `sanitize_messages` marks, is one from a client.
    """
    exchanges = LoadExchanges(host_only=host_only or ())
    loads: dict[str, _Load] = {}
    calls: dict[str, str] = {}
    """The capability each completed `load_capability` call loaded, by its `tool_call_id`."""
    for part, previous, from_client in _parts_with_previous(post_compaction_window(messages)):
        if isinstance(part, ToolAvailabilityDeltaPart) and (owner := _reveal_owner(part, previous, calls)):
            load = loads.get(owner)
            loads[owner] = _Load(
                owner,
                part.tools_added,
                from_client=from_client or (load is not None and load.from_client),
                unconfirmed=load is not None and load.unconfirmed,
                private_tools=list(part._private_tools),  # pyright: ignore[reportPrivateUsage]
            )
        for capability_id in exchanges.unloads(part):
            loads.pop(capability_id)
        for capability_id in exchanges.loads(part):
            # Moved to the end, so a capability loaded again keeps its latest place in the load order.
            loads.pop(capability_id, None)
            exchange = isinstance(part, LoadCapabilityReturnPart)
            loads[capability_id] = _Load(
                capability_id, None, from_client=from_client, unconfirmed=exchange and host_only is None
            )
            if exchange:
                calls[part.tool_call_id] = capability_id
    return loads


def _parts_with_previous(
    messages: Sequence[ModelMessage],
) -> Iterator[tuple[ModelRequestPart | ModelResponsePart, ModelRequestPart | ModelResponsePart | None, bool]]:
    """Each part of *messages* with the one before it in its message, if any, and whether a client's history holds it."""
    for message in messages:
        from_client = _holds_client_loads(message)
        previous: ModelRequestPart | ModelResponsePart | None = None
        for part in message.parts:
            yield part, previous, from_client
            previous = part


def _reveal_owner(
    reveal: ToolAvailabilityDeltaPart, previous: ModelRequestPart | ModelResponsePart | None, calls: dict[str, str]
) -> str | None:
    """The capability whose load *reveal* belongs to, by `tool_call_id`: a load from code in *previous*, or a model's load."""
    if (
        isinstance(previous, CapabilityLoadDeltaPart)
        and previous.loaded
        and reveal.tool_call_id == previous.tool_call_id
    ):
        return previous.loaded[-1]
    return calls.get(reveal.tool_call_id) if reveal.tool_call_id is not None else None


def deferred_capability_ids(ctx: RunContext[AgentDepsT]) -> set[str] | None:
    """The ids of the run's deferred capabilities, whose loads mean something to it, or `None` outside a run.

    Outside a run, as with `compact_now`, there is no registry to ask; core ignores a load of a capability
    the next run doesn't register. A stand-in context without a registry at all counts as outside a run.
    """
    capabilities = getattr(ctx, 'capabilities', None)
    if not capabilities:
        return None
    return {capability_id for capability_id, capability in capabilities.items() if capability.defer_loading}


def latest_compaction_index(messages: Sequence[ModelMessage]) -> int | None:
    """The index of the latest message holding a `CompactionPart`, or `None` when none does."""
    for index in range(len(messages) - 1, -1, -1):
        if any(isinstance(part, CompactionPart) for part in messages[index].parts):
            return index
    return None


def _insert_index(compacted: Sequence[ModelMessage], kept_from: int) -> int:
    """Where records go so they are inside the post-compaction window, without splitting a tool call from its result.

    That's right after the latest compaction part, which a summarizing strategy writes into a request of its
    own. A provider's compaction part is in a response, which may also hold tool calls (or, like Anthropic's
    signed block, must stay first), so there they go after it and the requests that follow it. Without one the
    whole history is the window, and they go after the leading requests and ahead of the kept messages, which
    start at *kept_from*. Either way the newest message stays last.

    TODO(#7449): a sliding-window truncation marker will be a `CompactionPart` too, and then counts as a
    boundary here like a summary does.
    """
    last = len(compacted) - 1
    if (index := latest_compaction_index(compacted)) is not None:
        after = index + 1
        if isinstance(compacted[index], ModelResponse):
            while after < last and isinstance(compacted[after], ModelRequest):
                after += 1
        return after
    leading = next((i for i, message in enumerate(compacted) if isinstance(message, ModelResponse)), len(compacted))
    return min(leading, kept_from, last)


def _recorded_loads(loads: Sequence[_Load]) -> list[ModelRequest]:
    """The deltas recording *loads* again: per load, a `CapabilityLoadDeltaPart` and the reveal of its tools, if any.

    The records a load from code leaves, without a tool call: the model made no exchange after the compaction. The
    loads from a client's history go in requests marked as `sanitize_messages` marks a client's, so a compaction
    doesn't make them loads from code, nor their reveals the server's: a run still drops such a load of a capability
    only application code can load, and doesn't count the tools it reveals as given. An `unconfirmed` load, an
    exchange a compaction that doesn't know which capabilities only application code can load records again (see
    `_loads`), goes in a request whose load alone is marked so: its reveal is the model's own.
    """
    requests: list[ModelRequest] = []
    for (from_client, unconfirmed), group in groupby(
        loads, key=lambda load: (load.from_client, load.unconfirmed and not load.from_client)
    ):
        parts: list[ModelRequestPart] = []
        for load in group:
            parts.append(CapabilityLoadDeltaPart(loaded=[load.capability_id]))
            if load.tools:
                parts.append(
                    ToolAvailabilityDeltaPart(tools_added=list(load.tools), _private_tools=list(load.private_tools))
                )
        request = ModelRequest(parts=parts)
        if from_client:
            request = replace(request, metadata=_sanitized_request_metadata(request, parts, []))
        elif unconfirmed:
            request = replace(request, metadata={_PYDANTIC_AI_METADATA_KEY: {_UNSTATED_LOADS_KEY: True}})
        requests.append(request)
    return requests


def keep_capability_loads(
    original: Sequence[ModelMessage],
    compacted: list[ModelMessage],
    *,
    kept_from: int,
    deferred_ids: Collection[str] | None,
    host_only: Collection[str] | None = None,
) -> list[ModelMessage]:
    """Record again each deferred capability load *compacted* lost from *original*.

    A load is lost when its record, the model's `load_capability` exchange or a `CapabilityLoadDeltaPart`, is
    in *original*'s post-compaction window but not in *compacted*'s, and its capability is in *deferred_ids*,
    the capabilities the run still registers as deferred (`None` when that's unknown, which keeps every load).
    An exchange for a capability in *host_only*, one only application code can load, isn't a load, so it isn't
    recorded again as a `CapabilityLoadDeltaPart`, which would load it. When *host_only* is `None`, as outside a run,
    which capabilities those are is unknown, so an exchange is recorded again with its load marked as a client's
    would be: one the next run drops if only application code can load the capability. Its reveal isn't marked.
    Each is recorded again after the compaction that replaced it, in load order, as a `CapabilityLoadDeltaPart`
    followed by the `ToolAvailabilityDeltaPart` revealing its tools, if the load revealed any, so core keeps the
    capability loaded and delivers its current instructions again.
    *kept_from* is the index in *compacted* where the kept messages start, which records go ahead of when
    there is no compaction part.

    It depends only on the two histories, not on how one became the other: the latest compaction part may
    be a summary a strategy wrote into a request or a provider's in a response. A no-op when nothing was
    lost, including on its own result, so calling it again on what it returned changes nothing.
    """
    after = _loads(compacted, host_only)
    lost = [
        load
        for capability_id, load in _loads(original, host_only).items()
        if capability_id not in after and (deferred_ids is None or capability_id in deferred_ids)
    ]
    if not lost:
        return compacted
    index = _insert_index(compacted, kept_from)
    return [*compacted[:index], *_recorded_loads(lost), *compacted[index:]]


def _load_reveals(messages: Sequence[ModelMessage]) -> set[str]:
    """The tools a capability load in the post-compaction window of *messages* revealed, a load from code's included."""
    return {name for load in _loads(messages).values() for name in load.tools or ()}


def _revealed_in_window(messages: Sequence[ModelMessage]) -> set[str]:
    """The tools a reveal in *messages*' post-compaction window names, which ends an earlier removal of them.

    A reveal in a message `sanitize_messages` marked as the client's doesn't count, as in `removed_tool_names`.
    """
    return {
        name
        for message in post_compaction_window(messages)
        if not _names_client_tools(message)
        for part in message.parts
        if isinstance(part, ToolAvailabilityDeltaPart)
        for name in part.tools_added
    }


def _reveal_again(original: Sequence[ModelMessage], lost: list[str]) -> ToolAvailabilityDeltaPart:
    """A reveal of the *lost* tools, keeping which of them *original*'s reveals recorded as `'private'`."""
    private = {
        name
        for message in post_compaction_window(original)
        if isinstance(message, ModelRequest)
        for part in message.parts
        if isinstance(part, ToolAvailabilityDeltaPart)
        for name in part._private_tools  # pyright: ignore[reportPrivateUsage]
    }
    return ToolAvailabilityDeltaPart(tools_added=lost, _private_tools=[name for name in lost if name in private])


def keep_tool_discoveries(
    original: Sequence[ModelMessage], compacted: list[ModelMessage], *, index: int
) -> list[ModelMessage]:
    """Record again at *index* each tool discovery and removal *compacted* lost from *original*.

    A discovery is lost when *original*'s post-compaction window records it and *compacted*'s doesn't, whether
    it was a local `search_tools` exchange, a provider's native search result or a tool's `ToolReturn(tools=...)`.
    The reveal names the lost tools in the order they were discovered. A tool a capability load revealed is left
    to that load: it is recorded with it, or unloaded with it. A lost tool an earlier reveal recorded as `'private'`
    is recorded so again, so no client is sent its name. A removal is lost the same way, as when an unload from code
    keeps its capability's reveal counted as discovered: it is recorded again in a part after the reveal, so the tool
    stays withdrawn, unless a reveal *compacted* kept has ended it since. A no-op when nothing was lost, including on
    its own result.
    """
    # Every reveal counts, a plain tool's cache-safe addition included: each records what the model was shown.
    # Tools the run no longer registers aren't filtered out, as adapters drop names a request doesn't declare.
    after = parse_discovered_tools(compacted)
    by_loads = _load_reveals(original)
    lost = [name for name in discovered_tool_names_in_order(original) if name not in after and name not in by_loads]
    removals = sorted(removed_tool_names(original) - removed_tool_names(compacted) - _revealed_in_window(compacted))
    parts: list[ModelRequestPart] = [_reveal_again(original, lost)] if lost else []
    if removals:
        # A part of its own: a removal and a reveal of the same tool in one part leave it revealed.
        parts.append(ToolAvailabilityDeltaPart(tools_removed=removals))
    if not parts:
        return compacted
    return [*compacted[:index], ModelRequest(parts=parts), *compacted[index:]]


def keep_loaded_state(
    original: Sequence[ModelMessage],
    compacted: list[ModelMessage],
    *,
    kept_from: int,
    deferred_ids: Collection[str] | None,
    host_only: Collection[str] | None = None,
) -> list[ModelMessage]:
    """Keep the capability loads, revocations and tool discoveries *compacted* lost from *original*.

    See `keep_capability_loads`, `keep_capability_revocations` and `keep_tool_discoveries`; *kept_from* is the index in *compacted* where the
    kept messages start, and *host_only* the capabilities only application code can load, `None` when that's unknown,
    as outside a run. The reveal goes ahead of
    the load records wherever they go: consecutive requests merge when a run starts, and right after a
    `CapabilityLoadDeltaPart` it would pass for what that load revealed.
    """
    index = _insert_index(compacted, kept_from)
    result = keep_capability_loads(
        original, compacted, kept_from=kept_from, deferred_ids=deferred_ids, host_only=host_only
    )
    # After the load records, so a load recorded again can't read as ending a revocation.
    result = keep_capability_revocations(
        original, result, index=index + len(result) - len(compacted), deferred_ids=deferred_ids
    )
    return keep_tool_discoveries(original, result, index=index)


def keep_capability_revocations(
    original: Sequence[ModelMessage],
    compacted: list[ModelMessage],
    *,
    index: int,
    deferred_ids: Collection[str] | None,
) -> list[ModelMessage]:
    """Record again at *index*, or after the last load or withdrawal of its capability *compacted* kept, each revocation it lost.

    A revocation is an application's unload with `reloadable=False`, which only the application can end, so it
    outlives the history that recorded it: a compaction that drops its record must not let the model load the
    capability again. Each is recorded again as a `CapabilityLoadDeltaPart(unloaded=[...], reloadable=False)` of its
    own, with the `_prepared_tools` its latest unload recorded, for a capability in *deferred_ids* (`None` keeps
    every one). A compaction can keep a load and drop the revocation that ended it, so the record goes after that
    load if it's past *index*: ahead of it, the history would read as revoked and then loaded again. It also goes
    after the withdrawal of the capability's instructions its unload recorded, which the original record came after:
    ahead of it, the instructions would read as out of scope already, so the withdrawal wouldn't be rendered and the
    model would read them as still in effect. Where the compaction left an empty request in that place, as one that
    strips the record from the request it was in does, the record fills it, as `keep_revocations_after_processing`
    does. A no-op when nothing was lost, including on its own result.
    """
    revocations = _lost_revocations(original, compacted, deferred_ids=deferred_ids)
    if not revocations:
        return compacted
    return _record_revocations(compacted, revocations, index=index, fill_empty=True)


def _lost_revocations(
    original: Sequence[ModelMessage], compacted: Sequence[ModelMessage], *, deferred_ids: Collection[str] | None
) -> list[CapabilityLoadDeltaPart]:
    """The records of each revocation *compacted* lost from *original*, one per capability."""
    after = code_unloaded_capability_ids(compacted)
    lost = [
        capability_id
        for capability_id, reloadable in code_unloaded_capability_ids(original).items()
        if not reloadable
        and after.get(capability_id) is not False
        and (deferred_ids is None or capability_id in deferred_ids)
    ]
    if not lost:
        return []
    # One record per capability, carrying what the latest unload recorded of its tools, so the request keeps offering
    # them as it did, and the cached prefix holds.
    prepared = code_unloaded_prepared_tools(original)
    return [
        CapabilityLoadDeltaPart(unloaded=[capability_id], reloadable=False, _prepared_tools=prepared.get(capability_id))
        for capability_id in lost
    ]


def keep_revocations_after_processing(
    original: Sequence[ModelMessage], processed: list[ModelMessage], *, deferred_ids: Collection[str] | None
) -> list[ModelMessage]:
    """Record again each revocation a history processor dropped from *original*, as compaction does.

    A processor that trims or rewrites the history is the application's choice, but a revocation must outlive it like
    it outlives a compaction, or the model could load the capability again. The record goes right after the message
    holding the latest compaction part, or else at the start, and in any case after the last load of a revoked
    capability the processor kept, or the withdrawal of its instructions, as `keep_capability_revocations` places
    it. Unlike compaction's records, it doesn't skip the requests after a provider's compaction in a response: the
    processor runs on every request, and the record would go ahead of the new prompt while that is the last message
    and after it once the model answered, moving the cached prefix. Sending the history merges it into the request
    after it, tool results first, so it doesn't come between a tool call in that response and its result.

    Where the processor left an empty request in that place, as one that strips the record from the request it
    recorded it in before does, the record fills it rather than going ahead of it, so such a processor doesn't leave
    another empty request behind on every step. It doesn't join a request holding anything else, which would tie the
    record to what the processor does with that request: one that drops each request holding a revocation would
    drop that request's load or withdrawal with it. A no-op when nothing was dropped, including on its own result,
    so a processor that keeps dropping it gets it back in the same place on every request.
    """
    revocations = _lost_revocations(original, processed, deferred_ids=deferred_ids)
    if not revocations:
        return processed
    processed = _without_records_of(
        processed, {capability_id for part in revocations for capability_id in part.unloaded}
    )
    compaction = latest_compaction_index(processed)
    return _record_revocations(
        processed, revocations, index=0 if compaction is None else compaction + 1, fill_empty=True
    )


def _without_records_of(messages: list[ModelMessage], capability_ids: set[str]) -> list[ModelMessage]:
    """*messages* without the records of a revocation of one of *capability_ids* ahead of its first load or withdrawal.

    Those are the ones a processor moved ahead of the load they ended, which no longer revoke anything: the record
    placed after the load replaces them, or the processor would move that one too on the next step, and one more
    record would be kept on each. A record after a load or withdrawal of its capability stays, as the run recorded
    it there, even when a later load ended it: the application's earlier revocation, which the model was told of.
    A request left empty without them goes too.
    """
    first: dict[str, tuple[int, int]] = {}
    for position, capability_id in _anchors(messages, capability_ids):
        first.setdefault(capability_id, position)

    def moved(position: tuple[int, int], part: ModelRequestPart) -> bool:
        return (
            isinstance(part, CapabilityLoadDeltaPart)
            and not part.loaded
            and part.reloadable is False
            and len(part.unloaded) == 1
            and part.unloaded[0] in first
            and position < first[part.unloaded[0]]
        )

    kept: list[ModelMessage] = []
    for index, message in enumerate(messages):
        if not isinstance(message, ModelRequest):
            kept.append(message)
            continue
        parts = [part for position, part in enumerate(message.parts) if not moved((index, position), part)]
        if len(parts) == len(message.parts):
            kept.append(message)
        elif parts:
            kept.append(replace(message, parts=parts))
    return kept


def _record_revocations(
    messages: list[ModelMessage], revocations: list[CapabilityLoadDeltaPart], *, index: int, fill_empty: bool = False
) -> list[ModelMessage]:
    """*messages* with *revocations* recorded at *index*, or later, after the last load or withdrawal of a revoked capability.

    When that load or withdrawal is in the last message, the request being sent, which stays last, the records join
    it after it. With *fill_empty*, an empty request where they go is filled with them rather than kept ahead of them.
    """
    revoked = {capability_id for part in revocations for capability_id in part.unloaded}
    index = max(index, _after_last_anchor(messages, revoked))
    if index == len(messages) and messages and isinstance(last := messages[-1], ModelRequest):
        return [*messages[:-1], replace(last, parts=[*last.parts, *revocations])]
    if fill_empty and index < len(messages) and isinstance(empty := messages[index], ModelRequest) and not empty.parts:
        return [*messages[:index], replace(empty, parts=[*revocations]), *messages[index + 1 :]]
    return [*messages[:index], ModelRequest(parts=[*revocations]), *messages[index:]]


def _after_last_anchor(messages: Sequence[ModelMessage], capability_ids: set[str]) -> int:
    """The index right after the last message recording a load or withdrawal of one of *capability_ids*, or `0`.

    A load is a `load_capability` return for a call naming one, or a `CapabilityLoadDeltaPart` loading one, counted
    whether or not it loaded anything then: once a revocation goes ahead of it, it would. A withdrawal is the
    `InstructionDeltaPart` withdrawing one's instructions, which its unload recorded ahead of the revocation: after
    a revocation, the instructions are out of scope already, and the withdrawal isn't rendered, so the model would
    read them as still in effect.
    """
    return max((index + 1 for (index, _), _ in _anchors(messages, capability_ids)), default=0)


def _anchors(messages: Sequence[ModelMessage], capability_ids: set[str]) -> Iterator[tuple[tuple[int, int], str]]:
    """Each load or withdrawal of one of *capability_ids* in *messages*, as `_after_last_anchor` counts them, in order.

    Yields the message index and part index of the part recording it, with the capability it loads or withdraws.
    """
    calls: dict[str, str | None] = {}
    blocks = {loaded_instruction_id(capability_id): capability_id for capability_id in capability_ids}
    for index, message in enumerate(messages):
        for position, part in enumerate(message.parts):
            if isinstance(part, LoadCapabilityCallPart):
                calls[part.tool_call_id] = part.capability_id
            for capability_id in _anchored(part, calls, blocks):
                if capability_id is not None and capability_id in capability_ids:
                    yield (index, position), capability_id


def _anchored(
    part: ModelRequestPart | ModelResponsePart, calls: dict[str, str | None], blocks: dict[InstructionId, str]
) -> Sequence[str | None]:
    """The capabilities *part* loads or withdraws the instructions of, by the `load_capability` *calls* before it."""
    if isinstance(part, LoadCapabilityReturnPart):
        return [calls.get(part.tool_call_id)]
    if isinstance(part, CapabilityLoadDeltaPart):
        return part.loaded
    if isinstance(part, InstructionDeltaPart) and part.content is None and part.id is not None:
        return [blocks.get(part.id)]
    return []


def _created_order(part: CapabilityPart) -> tuple[datetime, str]:
    """When *part* was created, for finding the latest: a naive `timestamp` a caller passed counts as UTC.

    So a part with a naive one next to one with the default aware `now_utc()` compares, rather than raising.
    """
    timestamp = part.timestamp if part.timestamp.tzinfo is not None else part.timestamp.replace(tzinfo=UTC)
    return timestamp, part.record_id


def surviving_parts(messages: Sequence[ModelMessage]) -> list[CapabilityPart]:
    """The latest part per key of each capability part kind with `compaction_survival`, in the order they were found.

    Only the parts in the post-compaction window of *messages* count: one before it is no longer seen by the model.
    The latest is the one created last: by `timestamp`, then by `record_id`, a UUIDv7 that orders the parts a process
    created within one clock tick, and then the one found last. Not by position first: a part added again after a
    compaction that kept an older one of its key goes ahead of that one.
    """
    latest: dict[tuple[str, tuple[object, ...]], CapabilityPart] = {}
    for message in post_compaction_window(messages):
        for part in message.parts:
            if not isinstance(part, CapabilityPart) or (key := part._compaction_survival_key()) is None:  # pyright: ignore[reportPrivateUsage]
                continue
            if (found := latest.get(key)) is None or _created_order(part) >= _created_order(found):
                # Moved to the end, so the parts keep the order their latest ones were found in.
                latest.pop(key, None)
                latest[key] = part
    return list(latest.values())


def keep_surviving_parts(
    original: Sequence[ModelMessage],
    compacted: list[ModelMessage],
    *,
    kept_from: int,
    run_id: str | None,
    upcoming: Sequence[ModelMessage] = (),
) -> list[ModelMessage]:
    """Add again each capability part that must survive compaction that *compacted* dropped from *original*.

    Such a part is the latest of its kind for its key, as its kind's `keep_latest_by` policy says, in *original*'s
    post-compaction window. It's dropped when no capability part with its `record_id` is in *compacted*'s, and then
    it's added again as stored, in a request of its own where the load records go. Unless *compacted*'s window already
    holds a part of its key created as late or later, such as a fresher state or a redacted replacement a
    `compact_history` hook wrote: that one supersedes it. So does one in *upcoming*, the messages on their way into
    that window, such as what a tool enqueued for the request being prepared. A no-op when nothing was dropped,
    including on its own result.

    A part of a kind whose `lifetime` is `'run'` is added again only while its run, *run_id*, is the one recording
    it: its `origin_run_id`, or else the `run_id` of the message it's in. A part added again carries its run as its
    `origin_run_id`, so it keeps it wherever it ends up. Any other part is added again as the same object.
    """
    origins = _origin_run_ids(original)
    window = post_compaction_window(compacted)
    kept = {part.record_id for message in window for part in message.parts if isinstance(part, CapabilityPart)}
    newest = {part._compaction_survival_key(): part for part in surviving_parts([*window, *upcoming])}  # pyright: ignore[reportPrivateUsage]
    dropped = [
        part
        for part in surviving_parts(original)
        if part.record_id not in kept
        and _lives_on(part, origins.get(part.record_id), run_id)
        and not (
            (superseding := newest.get(part._compaction_survival_key())) is not None  # pyright: ignore[reportPrivateUsage]
            and _created_order(superseding) >= _created_order(part)
        )
    ]
    if not dropped:
        return compacted
    restored = [_with_origin_run_id(part, origins.get(part.record_id)) for part in dropped]
    index = _insert_index(compacted, kept_from)
    return [*compacted[:index], ModelRequest(parts=[*restored]), *compacted[index:]]


def _with_origin_run_id(part: CapabilityPart, origin_run_id: str | None) -> CapabilityPart:
    """*part* carrying the run that recorded it, if its kind is kept only for that run and it doesn't carry it yet."""
    survival = part.compaction_survival
    if survival is None or survival.lifetime == 'conversation' or part.origin_run_id is not None:
        return part
    return replace(part, origin_run_id=origin_run_id)


def _origin_run_ids(messages: Sequence[ModelMessage]) -> dict[str, str | None]:
    """The run that recorded each capability part in *messages*, by `record_id`: see `CapabilityPart.origin_run_id`."""
    return {
        part.record_id: part.origin_run_id or message.run_id
        for message in messages
        for part in message.parts
        if isinstance(part, CapabilityPart)
    }


def _lives_on(part: CapabilityPart, origin_run_id: str | None, run_id: str | None) -> bool:
    """Whether *part* is still kept across compaction in the run *run_id*, given the run that recorded it.

    A kind whose `lifetime` is `'run'` is kept only in the run that recorded it. A part with no known run is one a
    caller built into the history passed to the run, so not this run's.
    """
    survival = part.compaction_survival
    if survival is None or survival.lifetime == 'conversation':
        return True
    return origin_run_id is not None and origin_run_id == run_id


def keep_lowered_instructions(
    original: Sequence[ModelMessage], compacted: list[ModelMessage], *, kept_from: int
) -> list[ModelMessage]:
    """State again in *compacted* the instructions below `'operator'` authority its compaction of *original* dropped.

    See `restated_lowered_instructions`. They go where the load records go, in a request of their own. A no-op when
    nothing was dropped, including on its own result.
    """
    statements = restated_lowered_instructions(original, compacted)
    if not statements:
        return compacted
    index = _insert_index(compacted, kept_from)
    return [*compacted[:index], ModelRequest(parts=[*statements]), *compacted[index:]]


def is_load_part(part: ModelRequestPart | ModelResponsePart) -> bool:
    """Whether *part* records which capabilities are loaded: a `load_capability` call or return, a load from code, or a tool reveal.

    The summarizer leaves these out: load state is carried by the exchanges themselves, recorded again after
    each compaction, never by the summary.
    """
    return isinstance(
        part,
        LoadCapabilityCallPart | LoadCapabilityReturnPart | CapabilityLoadDeltaPart | ToolAvailabilityDeltaPart,
    )
