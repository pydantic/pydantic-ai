"""Typed message parts for deferred capability loading."""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Collection, Mapping, Sequence
from dataclasses import KW_ONLY, dataclass, field, replace
from functools import cache
from typing import TYPE_CHECKING, Annotated, Any, Literal, NotRequired

import pydantic
from typing_extensions import TypedDict

# Imported late by `messages.py`; avoid imports that would re-enter it.
from ._framing import neutralize_tags
from ._utils import is_str_dict
from .messages import (
    _LOWERED_CATALOG_BLOCK_PREFIX,  # pyright: ignore[reportPrivateUsage]
    _LOWERED_CATALOG_HASHED_BLOCK_PREFIX,  # pyright: ignore[reportPrivateUsage]
    _TYPED_PART_TAGS,  # pyright: ignore[reportPrivateUsage]
    _TYPED_PART_TAGS_BY_TYPE,  # pyright: ignore[reportPrivateUsage]
    CapabilityLoadDeltaPart,
    ModelRequest,
    ToolAvailabilityDeltaPart,
    ToolCallPart,
    ToolKind,
    ToolReturnPart,
    _PreparedToolsRecord,  # pyright: ignore[reportPrivateUsage]
)

if TYPE_CHECKING:
    from ._run_context import RunContext
    from .capabilities.abstract import AbstractCapability
    from .messages import ModelMessage, ModelRequestPart, ModelResponsePart
    from .tools import ToolDefinition


@pydantic.with_config(extra='allow')
class LoadCapabilityArgs(TypedDict):
    """Typed arguments for a `load_capability` tool call."""

    id: Annotated[
        str,
        pydantic.Field(
            description='The id of the capability to load.',
        ),
    ]
    """ID of the capability to load."""


@pydantic.with_config(extra='allow')
class LoadCapabilityReturn(TypedDict):
    """Typed return value for the `load_capability` tool."""

    message: NotRequired[str]
    """Confirms the load to the model, and says whether the capability's instructions follow.

    Absent from histories recorded by earlier versions.
    """

    instructions: NotRequired[str]
    """Instructions for the loaded capability, as they were when it loaded, in a realtime session only.

    Elsewhere the load returns only its `message`, and the instructions are recorded as
    [`InstructionDeltaPart`][pydantic_ai.messages.InstructionDeltaPart]s for the capability's block,
    `capability:<id>`, on the request after the load. Histories from earlier versions carry them here, and
    those still seed the block's value without being sent again.
    """


DEFERRED_CAPABILITY_CATALOG_ID = 'deferred_capabilities'
"""The source key of the deferred capability catalog's instruction block, whose id is `capability:deferred_capabilities`."""


def catalog_lists(catalog: str, capability_id: str) -> bool:
    """Whether the catalog's text `catalog`, as the model received it, lists `capability_id` in the operator's voice.

    The catalog is the framework's own block, rendered from the capabilities' ids and descriptions, never stored from
    a client: `sanitize_messages` drops every instruction record. Each entry is a line of its own after the catalog's
    first line, `- <id>: <description>` or `- <id>`, and an id can't contain `:`. Only the operator's own description,
    spanning lines, could hold a line that reads as another entry.
    """
    entry = f'- {capability_id}'
    return any(line == entry or line.startswith(f'{entry}: ') for line in catalog.splitlines()[1:])


_BLOCK_ID_SAFE = re.compile(r'[A-Za-z0-9_.-]{1,64}')
_BLOCK_ID_UNSAFE = re.compile(r'[^A-Za-z0-9_.-]')


def lowered_catalog_block_id(capability_id: str) -> str:
    """The id of the block that states a lowered deferred capability's catalog entry.

    A capability id of no more than 64 letters, digits, `_`, `.` or `-` is used as is. Any other id (the
    capability-id rule only forbids `:`) has its other characters replaced with `_` and is cut to 48 characters, with
    a hash of the whole id appended, so two ids that differ only in what was replaced or cut still get distinct blocks.
    The two kinds take different prefixes, so an id used as is never collides with another id's hashed form.
    """
    if _BLOCK_ID_SAFE.fullmatch(capability_id):
        return f'{_LOWERED_CATALOG_BLOCK_PREFIX}{capability_id}'
    digest = hashlib.sha256(capability_id.encode()).hexdigest()[:12]
    return f'{_LOWERED_CATALOG_HASHED_BLOCK_PREFIX}{_BLOCK_ID_UNSAFE.sub("_", capability_id)[:48]}-{digest}'


def hashed_catalog_entry_capability_id(block_id: str, entry: str) -> str | None:
    """The capability a lowered catalog entry keyed by a hash of its id is for, or `None` when `block_id` isn't one.

    The entry's text, `<id>: <description>` or `<id>`, starts with the capability's id, which can't contain `:`. It's
    only taken for the id when it hashes to `block_id` too, so text a hook changed names no capability.
    """
    if not block_id.startswith(_LOWERED_CATALOG_HASHED_BLOCK_PREFIX):
        return None
    capability_id = entry.partition(':')[0]
    return capability_id if lowered_catalog_block_id(capability_id) == block_id else None


CAPABILITY_LOAD_KIND = ToolKind._core(  # pyright: ignore[reportPrivateUsage]
    'capability-load', args=LoadCapabilityArgs, content=LoadCapabilityReturn
)
"""The kind of the `load_capability` tool."""


@dataclass(repr=False)
class LoadCapabilityCallPart(ToolCallPart[LoadCapabilityArgs], kind=CAPABILITY_LOAD_KIND):
    """Typed `ToolCallPart` for the `load_capability` tool."""

    _: KW_ONLY

    tool_name: Literal['load_capability'] = 'load_capability'  # pyright: ignore[reportIncompatibleVariableOverride]
    """Tool name for the typed subclass."""

    args: str | LoadCapabilityArgs | None = None  # pyright: ignore[reportIncompatibleVariableOverride]
    """Load-capability call payload."""

    tool_kind: Literal['capability-load'] = 'capability-load'  # pyright: ignore[reportIncompatibleVariableOverride]
    """Discriminator for the typed subclass."""

    @property
    def capability_id(self) -> str | None:
        """Capability id from the parsed args, if available."""
        typed = self.typed_args
        if typed is None:
            return None
        return typed.get('id')


@dataclass(repr=False)
class LoadCapabilityReturnPart(ToolReturnPart[LoadCapabilityReturn], kind=CAPABILITY_LOAD_KIND):
    """Typed `ToolReturnPart` for the `load_capability` tool."""

    _: KW_ONLY

    content: LoadCapabilityReturn
    """Load-capability return payload.

    Narrows the parent's `ToolReturnContent` to a typed `LoadCapabilityReturn`.
    """

    tool_name: Literal['load_capability'] = 'load_capability'  # pyright: ignore[reportIncompatibleVariableOverride]
    """Tool name for the typed subclass."""

    tool_kind: Literal['capability-load'] = 'capability-load'  # pyright: ignore[reportIncompatibleVariableOverride]
    """Discriminator for the typed subclass."""

    @property
    def instructions(self) -> str | None:
        """Loaded capability instructions, if any."""
        return self.content.get('instructions')


_TYPED_PART_TAGS[('tool-call', 'capability-load')] = 'capability-load-call'
_TYPED_PART_TAGS[('tool-return', 'capability-load')] = 'capability-load-return'

_TYPED_PART_TAGS_BY_TYPE[LoadCapabilityCallPart] = 'capability-load-call'
_TYPED_PART_TAGS_BY_TYPE[LoadCapabilityReturnPart] = 'capability-load-return'


def is_host_only(capability: AbstractCapability[Any]) -> bool:
    """Whether only application code can load `capability`: it's deferred, and the model can't load it.

    The one place that reads [`model_loadable`][pydantic_ai.capabilities.AbstractCapability.model_loadable] outside
    the capability classes, so a host-only capability is told apart the same way everywhere.
    """
    return capability.defer_loading is True and not capability.model_loadable


def host_only_capability_ids(capabilities: Mapping[str, AbstractCapability[Any]]) -> frozenset[str]:
    """The ids of the capabilities in `capabilities` that only application code can load (see `is_host_only`).

    That includes a capability that isn't deferred itself but is part of deferred groups that all are: it loads only
    with them, so a load of its own id that a client's history holds doesn't load it either.
    """
    host_only = {capability_id for capability_id, capability in capabilities.items() if is_host_only(capability)}
    if not host_only:
        # The common case, with every capability loadable by the model: no group walk.
        return frozenset()
    beneath_host_only = {id(inner) for group_id in host_only for inner in registered_beneath(capabilities[group_id])}
    return frozenset(
        host_only
        | {
            capability_id
            for capability_id, capability in capabilities.items()
            if capability.defer_loading is not True
            and id(capability) in beneath_host_only
            and all(
                is_host_only(capabilities[group_id]) for group_id in deferred_groups_holding(capabilities, capability)
            )
        }
    )


def deferred_groups_holding(
    capabilities: Mapping[str, AbstractCapability[Any]], capability: AbstractCapability[Any]
) -> list[str]:
    """The ids of the deferred capabilities in `capabilities` that `capability` is registered beneath, and loads with."""
    return [
        group_id
        for group_id, group in capabilities.items()
        if group.defer_loading is True and any(inner is capability for inner in registered_beneath(group))
    ]


def registered_beneath(capability: AbstractCapability[Any]) -> list[AbstractCapability[Any]]:
    """What `capability` registers beneath itself: `apply` visits the capability first."""
    visited: list[AbstractCapability[Any]] = []
    capability.apply(visited.append)
    return visited[1:]


def parse_loaded_capabilities(messages: Sequence[ModelMessage], *, host_only: Collection[str] = ()) -> set[str]:
    """Parse visible history to find capabilities loaded via `load_capability`.

    Every [`CompactionPart`][pydantic_ai.messages.CompactionPart] resets the derived
    state at its exact position in a response. This is deliberately provider-agnostic:
    over-counting can expose tools whose load evidence is no longer visible, while
    under-counting once only permitted a redundant, idempotent load. Now that availability
    gates execution, an under-count also *refuses* the call — see
    [`post_compaction_window`][pydantic_ai.messages.post_compaction_window] for when that
    is wrong and what is tracked to fix it.

    Only the [`post_compaction_window`][pydantic_ai.messages.post_compaction_window] is scanned —
    the one definition of the boundary — so only pairs entirely after the boundary count.

    A `load_capability` exchange for a capability in `host_only` loads nothing (see `LoadExchanges`).
    """
    # This module loads while `messages` is still mid-import (see the module-level import note),
    # and `post_compaction_window` is defined after that point, so it can only be imported at call time.
    from .messages import post_compaction_window

    return _parse_loaded_capabilities(post_compaction_window(messages), host_only=host_only)


def registered_loaded_capability_ids(
    messages: Sequence[ModelMessage], capabilities: Mapping[str, AbstractCapability[Any]]
) -> set[str]:
    """`parse_loaded_capabilities`, narrowed to capabilities this run actually registered.

    A capability only application code can load counts as loaded only by a `CapabilityLoadDeltaPart`: a
    `load_capability` exchange for it, which the run would have answered as an unknown id, loads nothing.

    History outlives configuration: a conversation resumed against a smaller capability set still
    carries the load records of capabilities that are no longer configured, and without this
    `RunContext.loaded_capability_ids` — and the `active_capability_ids` that unions it — would
    name a capability the run has no way to act on. Every consumer today starts from a real
    capability or a real `ToolDefinition`, so nothing observes the difference yet; the sets are
    public, though, and should not promise something that isn't there.

    Leans on the registry being seeded once at run start. Capabilities registered mid-run would make
    this a moving target and would need the narrowing reapplied wherever they land.
    """
    return parse_loaded_capabilities(messages, host_only=host_only_capability_ids(capabilities)) & capabilities.keys()


def _parse_loaded_capabilities(messages: Sequence[ModelMessage], *, host_only: Collection[str] = ()) -> set[str]:
    """Parse capability-load evidence from an already-selected message window."""
    exchanges = LoadExchanges(host_only=host_only)
    for message in messages:
        for part in message.parts:
            exchanges.loads(part)
    return exchanges.loaded


@dataclass
class LoadExchanges:
    """The one rule for which capabilities a part of history loads.

    A capability is loaded by a `load_capability` return completing its call, the model's load, or by a
    [`CapabilityLoadDeltaPart`][pydantic_ai.messages.CapabilityLoadDeltaPart] naming it, which
    [`RunContext.load_capability`][pydantic_ai.tools.RunContext.load_capability] records without a call. A return
    loads the capability its call named, when the call was seen first and its arguments parsed. A failed load is a
    plain `ToolReturnPart`, so it loads nothing.

    A `CapabilityLoadDeltaPart` can also unload a capability, in its `unloaded`, after which a load of it counts as
    a load again.

    A capability loads once: a later load of a capability an earlier part already loaded loads nothing. The
    no-op return for an already-active capability still confirms the load to the model, but counting it as a
    load again would state the capability's instructions a second time and reset what later changes are
    diffed against.

    A `load_capability` exchange for a capability in `host_only`, one only application code can load, loads
    nothing: the model's call for it is answered as an unknown id, so such an exchange in history was made up, or
    recorded before the capability was host-only. Only a `CapabilityLoadDeltaPart` loads it.
    """

    host_only: Collection[str] = frozenset()
    """The capabilities only application code can load, whose `load_capability` exchanges load nothing."""

    _calls: dict[str, str] = field(default_factory=dict[str, str])

    _loaded: set[str] = field(default_factory=set[str])

    def observe(self, part: ModelRequestPart | ModelResponsePart) -> str | None:
        """Fold in `part`, returning the capability it loads if it's a `load_capability` return completing a load.

        Only the call/return pairing: `loads` also counts a capability loaded without a `load_capability` call.
        """
        if isinstance(part, LoadCapabilityCallPart):
            if part.capability_id in self.host_only:
                # The call takes over its id, so a return for it doesn't load what an earlier call with that id named.
                self._calls.pop(part.tool_call_id, None)
            elif part.capability_id is not None:
                self._calls[part.tool_call_id] = part.capability_id
        elif isinstance(part, LoadCapabilityReturnPart):
            capability_id = self._calls.get(part.tool_call_id)
            if capability_id is not None and capability_id not in self._loaded:
                self._loaded.add(capability_id)
                return capability_id
        return None

    @property
    def loaded(self) -> set[str]:
        """The capabilities loaded by the parts folded in so far."""
        return set(self._loaded)

    def unloads(self, part: ModelRequestPart | ModelResponsePart) -> list[str]:
        """Fold in the unloads `part` records, returning the loaded capabilities it unloads, in order.

        `loads` folds them in too, so a caller that needs to know which capabilities `part` unloads calls this first.
        """
        if not isinstance(part, CapabilityLoadDeltaPart):
            return []
        unloaded = [capability_id for capability_id in dict.fromkeys(part.unloaded) if capability_id in self._loaded]
        self._loaded.difference_update(unloaded)
        return unloaded

    def loads(self, part: ModelRequestPart | ModelResponsePart) -> list[str]:
        """Fold in `part`, returning the capabilities it loads, in order."""
        if isinstance(part, CapabilityLoadDeltaPart):
            self.unloads(part)
            fresh = [capability_id for capability_id in part.loaded if capability_id not in self._loaded]
            self._loaded.update(fresh)
            return fresh
        return [capability_id] if (capability_id := self.observe(part)) is not None else []

    def forget(self, capability_id: str) -> None:
        """Stop counting `capability_id` as loaded, so a later load of it counts as a load again."""
        self._loaded.discard(capability_id)


def unloaded_reveals(messages: Sequence[ModelMessage]) -> set[int]:
    """The `id()`s of the reveals in `messages` that an unload has since ended.

    A load's reveal is the `ToolAvailabilityDeltaPart` it leaves: after a model's load, the one carrying its
    `load_capability` call's ID, and after a load from code, the one right after its `CapabilityLoadDeltaPart`.
    A [`CapabilityLoadDeltaPart`][pydantic_ai.messages.CapabilityLoadDeltaPart] that unloads the capability ends
    the reveals of its loads before it, so its tools are no longer revealed or announced, and a later load
    reveals them afresh, unless the application unloaded it (`reloadable` is set): its tools stay revealed, though calls to them are
    refused.
    """
    if not any(
        isinstance(part, CapabilityLoadDeltaPart) and part.unloaded for message in messages for part in message.parts
    ):
        # Only a per-step capability that left records an unload, so most histories skip the fold.
        return set()
    reveals = _LoadReveals()
    for message in messages:
        for part in message.parts:
            reveals.fold(part)
    return reveals.ended


@dataclass
class _LoadReveals:
    """The reveals each capability's loads left, and those an unload has ended, for `unloaded_reveals`."""

    ended: set[int] = field(default_factory=set[int])

    _exchanges: LoadExchanges = field(default_factory=LoadExchanges)

    _by_capability: dict[str, list[int]] = field(default_factory=dict[str, list[int]])

    _owner_by_call_id: dict[str, str] = field(default_factory=dict[str, str])

    _code_loads: list[str] = field(default_factory=list[str])
    """The capabilities the previous part loaded from code, which the reveal right after it belongs to."""

    _code_load_call_id: str | None = None

    def fold(self, part: ModelRequestPart | ModelResponsePart) -> None:
        """Fold in `part`: the reveals its unloads end, the reveal it is of a load, and the load it is."""
        for capability_id in self._exchanges.unloads(part):
            if isinstance(part, CapabilityLoadDeltaPart) and part.reloadable is not None:
                continue
            self.ended.update(self._by_capability.pop(capability_id, []))
        if isinstance(part, ToolAvailabilityDeltaPart):
            for capability_id in self._owners(part):
                self._by_capability.setdefault(capability_id, []).append(id(part))
        loaded = self._exchanges.loads(part)
        self._code_loads, self._code_load_call_id = [], None
        if isinstance(part, CapabilityLoadDeltaPart):
            self._code_loads, self._code_load_call_id = loaded, part.tool_call_id
        elif loaded and isinstance(part, LoadCapabilityReturnPart):
            self._owner_by_call_id[part.tool_call_id] = loaded[0]

    def _owners(self, part: ToolAvailabilityDeltaPart) -> list[str]:
        """The capabilities whose load left `part` as its reveal."""
        if self._code_loads and part.tool_call_id == self._code_load_call_id:
            return self._code_loads
        if part.tool_call_id is not None and (owner := self._owner_by_call_id.pop(part.tool_call_id, None)):
            return [owner]
        return []


def code_unloaded_capability_ids(messages: Sequence[ModelMessage]) -> dict[str, bool]:
    """The capabilities [`RunContext.unload_capability`][pydantic_ai.tools.RunContext.unload_capability] unloaded in `messages`, and nothing has loaded again, each with whether the model can load it.

    Their tools stay in what the model was given, so the cached prefix holds, and calls to them are refused until the
    capability is loaded again. A load, by the model for a reloadable capability or by the application for any, ends
    this and makes it reloadable again. A capability a `DynamicCapability` stopped returning isn't one.

    Read from the whole history rather than the [`post_compaction_window`][pydantic_ai.messages.post_compaction_window]:
    compaction ends a reloadable unload along with everything else loaded, but not one the application made
    non-reloadable, which is a revocation the model must not be able to undo by compacting.
    """
    # Imported here for the reason `parse_loaded_capabilities` does.
    from .messages import (
        _post_compaction_window_start,  # pyright: ignore[reportPrivateUsage]
        post_compaction_window,
    )

    # Read on every refused tool call and `load_capability` call, so the history without an unload from code, the
    # common case, is a single scan.
    if not any(
        isinstance(part, CapabilityLoadDeltaPart) and part.reloadable is not None
        for message in messages
        for part in message.parts
    ):
        return {}
    start_message, start_part = _post_compaction_window_start(messages)
    history = list(messages)
    # Compaction resets what was loaded, so a reloadable unload before it ended with it: the capability is simply
    # unloaded, and the model may load it. One the application made non-reloadable is a revocation, which outlives
    # the history that carried it, so only an application load can end it.
    before: list[ModelMessage] = []
    if (start_message, start_part) != (0, 0):
        before = [
            *history[:start_message],
            replace(history[start_message], parts=history[start_message].parts[:start_part]),
        ]
    revoked = {
        capability_id: False for capability_id, reloadable in _fold_unloads(before, {}).items() if not reloadable
    }
    return _fold_unloads(post_compaction_window(messages), revoked)


@dataclass
class CodeUnloadedCache:
    """`code_unloaded_capability_ids` of a `RunContext`'s history, folded once rather than on every read.

    Read on every refused tool call, every `load_capability` call and every deferred capability's tool preparation,
    so a step that refuses many calls would otherwise scan the whole history for each. Held by one step's
    `RunContext` and the copies made from it, and folded again when `messages` is another list, or the same one
    grown or with a different last message. A hook that replaces an earlier message of the same list in place within
    the step isn't seen until the next step, whose `RunContext` starts a new cache: history processors hand the step
    a new list, and an unload record is only ever appended.
    """

    carried: dict[str, bool] | None = None
    """What a durable unit's context was given at dispatch in place of `messages`, which it doesn't carry."""

    _key: tuple[int, ...] | None = None
    _value: dict[str, bool] = field(default_factory=dict[str, bool])

    def get(self, messages: Sequence[ModelMessage]) -> dict[str, bool]:
        key = (id(messages), len(messages), *((id(messages[-1]), len(messages[-1].parts)) if messages else ()))
        if key != self._key:
            self._value, self._key = code_unloaded_capability_ids(messages), key
        return self._value


def context_code_unloaded_capability_ids(ctx: RunContext[Any]) -> dict[str, bool]:
    """`code_unloaded_capability_ids(ctx.messages)`, folded once per history for the step `ctx` belongs to."""
    cache = ctx._code_unloaded_cache  # pyright: ignore[reportPrivateUsage]
    if cache.carried is not None:
        return cache.carried
    return cache.get(ctx.messages)


def code_unloaded_prepared_tools(messages: Sequence[ModelMessage]) -> dict[str, _PreparedToolsRecord | None]:
    """What the latest unload of each capability `code_unloaded_capability_ids` finds recorded of its tools.

    That's the internal reconstruction record: what the capability's
    `prepare_tools`, which no longer runs, last made of them, which `rebuild_prepared_tools` applies. An unload from
    code names a single capability.
    """
    unloaded = code_unloaded_capability_ids(messages)
    if not unloaded:
        return {}
    # The latest unload of each capability is the one in effect.
    return {
        capability_id: part._prepared_tools  # pyright: ignore[reportPrivateUsage]
        for message in messages
        for part in message.parts
        if isinstance(part, CapabilityLoadDeltaPart) and part.reloadable is not None
        for capability_id in part.unloaded
        if capability_id in unloaded
    }


def prepared_tools_record(
    raw: Sequence[ToolDefinition], prepared: Sequence[ToolDefinition], *, store_definitions: bool = False
) -> _PreparedToolsRecord | None:
    """What a capability's `prepare_tools` made of its tools' `raw` definitions to give the model `prepared`.

    `None` if it has no tools. The fields of each tool it changed, the tools it hid, and a hash of `prepared`, which
    `rebuild_prepared_tools` checks what it rebuilds against. With `store_definitions`, for a toolset that has to be
    entered to list its tools, `prepared` itself instead of what changed.
    """
    if not raw and not prepared:
        return None
    private = [tool_def.name for tool_def in prepared if tool_def.ui_visibility == 'private']
    if store_definitions:
        return _PreparedToolsRecord(
            definitions=[_tool_def_json(tool_def) for tool_def in prepared],
            private=private,
            hash=_tool_defs_hash(prepared),
        )
    raw_by_name = {tool_def.name: _tool_def_json(tool_def) for tool_def in raw}
    changed: dict[str, dict[str, pydantic.JsonValue]] = {}
    for tool_def in prepared:
        before = raw_by_name.get(tool_def.name, {})
        if fields := {key: value for key, value in _tool_def_json(tool_def).items() if before.get(key) != value}:
            changed[tool_def.name] = fields
    kept = {tool_def.name for tool_def in prepared}
    return _PreparedToolsRecord(
        changed=changed,
        hidden=[name for name in raw_by_name if name not in kept],
        private=private,
        hash=_tool_defs_hash(prepared),
    )


def rebuild_prepared_tools(raw: Sequence[ToolDefinition], record: _PreparedToolsRecord) -> list[ToolDefinition] | None:
    """The definitions `record` was made from, rebuilt from the tools' `raw` definitions now, or `None` if they differ.

    They differ if the tools changed since, as when a deploy changed one, or if the change the record holds can't
    express what `prepare_tools` did, as when it reordered them. A record that holds the definitions themselves gives
    those, with the `metadata` of the tool of the same name in `raw`, if any.
    """
    if record.definitions:
        if (stored := stored_tool_definitions(record)) is None:
            return None
        metadata = {tool_def.name: tool_def.metadata for tool_def in raw}
        return [replace(tool_def, metadata=metadata.get(tool_def.name, tool_def.metadata)) for tool_def in stored]
    hidden = set(record.hidden)
    rebuilt = [
        tool_def if (fields := record.changed.get(tool_def.name)) is None else _with_fields(tool_def, fields)
        for tool_def in raw
        if tool_def.name not in hidden
    ]
    return rebuilt if _tool_defs_hash(rebuilt) == record.hash else None


def stored_tool_definitions(record: _PreparedToolsRecord) -> list[ToolDefinition] | None:
    """The definitions `record` holds, or `None` if it holds none, or ones that don't hash to its `hash`."""
    if not record.definitions:
        return None
    adapter = _tool_def_adapter()
    tool_defs = [adapter.validate_python(definition) for definition in record.definitions]
    return tool_defs if _tool_defs_hash(tool_defs) == record.hash else None


@cache
def _tool_def_adapter() -> pydantic.TypeAdapter[ToolDefinition]:
    # Imported here: `tools` imports `messages`, which imports this module.
    from .tools import ToolDefinition

    return pydantic.TypeAdapter(ToolDefinition)


def _tool_def_json(tool_def: ToolDefinition) -> dict[str, pydantic.JsonValue]:
    # `metadata` is server-side and never sent to the model, and needn't be JSON: an engine config object with a
    # callable, for one. It stays out of the record and its hash, so a metadata-only change keeps the tools.
    return _tool_def_adapter().dump_python(tool_def, mode='json', exclude={'metadata'})


def _with_fields(tool_def: ToolDefinition, fields: dict[str, pydantic.JsonValue]) -> ToolDefinition:
    rebuilt = _tool_def_adapter().validate_python({**_tool_def_json(tool_def), **fields})
    # The tool's own metadata objects, not a copy rebuilt from JSON.
    return replace(rebuilt, metadata=tool_def.metadata)


def _tool_defs_hash(tool_defs: Sequence[ToolDefinition]) -> str:
    dumped = json.dumps([_tool_def_json(tool_def) for tool_def in tool_defs], sort_keys=True, separators=(',', ':'))
    return hashlib.sha256(dumped.encode()).hexdigest()[:16]


def without_tool_removals(part: ModelRequestPart) -> ModelRequestPart:
    """`part` without the tools a `ToolAvailabilityDeltaPart` records as removed, for a part a client supplied.

    Only the server records a removal, as part of an unload it made, and it renders to the model as a system-voice
    notice naming the tools. The part keeps its reveals.
    """
    if isinstance(part, ToolAvailabilityDeltaPart) and part.tools_removed:
        return replace(part, tools_removed=[])
    return part


def _fold_unloads(messages: Sequence[ModelMessage], unloaded: dict[str, bool]) -> dict[str, bool]:
    """Fold the unloads and loads in `messages` into `unloaded`, as `code_unloaded_capability_ids` does for the history."""
    exchanges = LoadExchanges()
    for message in messages:
        from_client = _holds_client_loads(message)
        for part in message.parts:
            _fold_unload_part(exchanges, part, unloaded, from_client=from_client)
    return unloaded


def _fold_unload_part(
    exchanges: LoadExchanges,
    part: ModelRequestPart | ModelResponsePart,
    unloaded: dict[str, bool],
    *,
    from_client: bool,
) -> None:
    """Fold one part into `unloaded`; a load in a client's history (`from_client`) doesn't end a revocation."""
    ended = exchanges.unloads(part)
    if isinstance(part, CapabilityLoadDeltaPart) and part.reloadable is not None:
        unloaded.update(dict.fromkeys(ended, part.reloadable))
        # A revocation holds even if the load it ended is no longer in these messages (compacted away or
        # trimmed by a history processor), where `exchanges` never saw the capability loaded.
        if not part.reloadable:
            unloaded.update(dict.fromkeys(part.unloaded, False))
    for capability_id in exchanges.loads(part):
        # Only the application ends a revocation, never a load a client's history holds.
        if not (from_client and unloaded.get(capability_id) is False):
            unloaded.pop(capability_id, None)


def without_client_loads_of_revoked(messages: Sequence[ModelMessage] | None) -> list[ModelMessage] | None:
    """`messages` without the loads a client's history holds of capabilities the application revoked.

    A revocation, an unload from code with `reloadable=False`, can only be ended by the application. A client's
    history passed through [`sanitize_messages`][pydantic_ai.messages.sanitize_messages] can still hold a load of the
    capability, a `CapabilityLoadDeltaPart` or a `load_capability` exchange, so a run drops those before it reads
    which capabilities are loaded, as the UI adapters already do.

    Returns a list, read from `messages` once, so the run's later reads of its history don't traverse the caller's
    sequence again.
    """
    if messages is None:
        return None
    messages = list(messages)
    if not any(_holds_client_loads(message) for message in messages):
        return messages
    revoked = {
        capability_id for capability_id, reloadable in code_unloaded_capability_ids(messages).items() if not reloadable
    }
    if not revoked:
        return messages
    return filter_revoked_loads(messages, revoked)


def without_client_loads_of_host_only(
    messages: list[ModelMessage],
    capabilities: Mapping[str, AbstractCapability[Any]],
    *,
    keep_positions: bool = False,
) -> list[ModelMessage]:
    """`messages` without the loads a client's history holds of capabilities only application code can load.

    A client's history passed through [`sanitize_messages`][pydantic_ai.messages.sanitize_messages] can hold a
    `CapabilityLoadDeltaPart` or a `load_capability` exchange naming any capability, so a run drops those of a
    host-only capability (see `is_host_only`) once its capabilities are resolved, before it reads which are loaded,
    as it drops those of a revoked one. Returns `messages` itself when there is nothing to drop, so a run that checks
    again on each step (see `refresh_per_step_capabilities`) doesn't replace its messages when nothing changed.

    With `keep_positions`, for a run that has already started, every message keeps its place: one left with nothing
    is kept empty rather than dropped, since the run has noted positions in its history, like where its new messages
    start.
    """
    host_only = host_only_capability_ids(capabilities)
    if not host_only or not any(_holds_client_loads(message) for message in messages):
        return messages
    filtered = filter_revoked_loads(messages, set(host_only), keep_emptied_responses=keep_positions)
    unchanged = len(filtered) == len(messages) and all(
        len(new.parts) == len(old.parts) and all(kept is part for kept, part in zip(new.parts, old.parts))
        for new, old in zip(filtered, messages)
    )
    return messages if unchanged else filtered


def filter_revoked_loads(
    messages: Sequence[ModelMessage],
    revoked: set[str],
    *,
    client_start: int | None = None,
    keep_emptied_responses: bool = False,
) -> list[ModelMessage]:
    """Filter sanitized history, or return just the client suffix for a UI adapter before sanitization.

    Observe calls in order, like `LoadExchanges.observe`. An id can be reused, so each return belongs to the
    most recent parseable call with that id. A trusted call can disallow a client's return, never the reverse.
    With `keep_emptied_responses`, a sanitized response left with no parts is kept empty instead of dropped, so the
    history keeps its length, as an emptied request does.
    """
    blocked: set[str] = set()
    start = client_start or 0
    result: list[ModelMessage] = []
    for index, message in enumerate(messages):
        client = _holds_client_loads(message) if client_start is None else index >= client_start
        parts = [kept for part in message.parts if (kept := _without_load_of(part, revoked, blocked, client))]
        if index < start:
            continue
        if not client:
            result.append(message)
        elif parts:
            result.append(replace(message, parts=parts))
        elif client_start is None and (emptied := _emptied(message, keep_emptied_responses)) is not None:
            result.append(emptied)
    return result


def _emptied(message: ModelMessage, keep_emptied_responses: bool) -> ModelMessage | None:
    """What stands in for a sanitized message `filter_revoked_loads` left with no parts, if anything."""
    if isinstance(message, ModelRequest):
        # After sanitization, dropping a request could expose an earlier tool call to promptless resume.
        return replace(message, parts=[CapabilityLoadDeltaPart(loaded=[])])
    return replace(message, parts=[]) if keep_emptied_responses else None


def _without_load_of(
    part: ModelRequestPart | ModelResponsePart, revoked: set[str], blocked: set[str], client: bool
) -> ModelRequestPart | ModelResponsePart | None:
    """Track each call until another takes its id. Duplicate returns must not revive a revoked load."""
    if isinstance(part, LoadCapabilityCallPart) and (name := part.capability_id) is not None:
        if name in revoked:
            blocked.add(part.tool_call_id)
            return None if client else part
        blocked.discard(part.tool_call_id)
    return _filter_client_part(part, revoked, blocked) if client else part


def _filter_client_part(
    part: ModelRequestPart | ModelResponsePart, revoked: set[str], blocked: set[str]
) -> ModelRequestPart | ModelResponsePart | None:
    if isinstance(part, LoadCapabilityReturnPart) and part.tool_call_id in blocked:
        return None
    if not isinstance(part, CapabilityLoadDeltaPart) or revoked.isdisjoint(part.loaded):
        return part
    loaded = [capability_id for capability_id in part.loaded if capability_id not in revoked]
    return replace(part, loaded=loaded) if loaded or part.unloaded else None


def _holds_client_loads(message: ModelMessage) -> bool:
    """Whether `message` holds loads from a client's history, as `sanitize_messages` marked it."""
    # Imported here for the reason `parse_loaded_capabilities` does: `messages` imports this module.
    from .messages import (
        _PYDANTIC_AI_METADATA_KEY,  # pyright: ignore[reportPrivateUsage]
        _UNSTATED_LOADS_KEY,  # pyright: ignore[reportPrivateUsage]
    )

    namespace = (message.metadata or {}).get(_PYDANTIC_AI_METADATA_KEY)
    return is_str_dict(namespace) and namespace.get(_UNSTATED_LOADS_KEY) is True


_NOTE_CAPABILITY_ID = re.compile(r'[A-Za-z0-9_.:<>/-]{1,128}')
CAPABILITY_UNLOADED_NOTE = "Capability {capability_id!r} was unloaded; it's available again via `load_capability`."
CAPABILITY_UNLOADED_UNAVAILABLE_NOTE = 'Capability {capability_id!r} was unloaded and is no longer available.'


def capability_unload_notes(part: CapabilityLoadDeltaPart) -> list[str]:
    """What the model is told about each capability `part` unloads from application code, one note per capability.

    Appended where the record sits, since the catalog it was offered in is never rewritten. Empty for a capability a
    `DynamicCapability` stopped returning, which has no note yet.
    """
    if part.reloadable is None:
        return []
    template = CAPABILITY_UNLOADED_NOTE if part.reloadable else CAPABILITY_UNLOADED_UNAVAILABLE_NOTE
    # The note is a system-role message built from a record a UI client can supply, so it carries nothing but the
    # fixed wording and an id shaped like one, never free text.
    return [
        template.format(capability_id=capability_id)
        for capability_id in dict.fromkeys(part.unloaded)
        if _NOTE_CAPABILITY_ID.fullmatch(capability_id) and neutralize_tags(capability_id) == capability_id
    ]
