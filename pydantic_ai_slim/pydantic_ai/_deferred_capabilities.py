"""Typed message parts for deferred capability loading."""

from __future__ import annotations

from collections.abc import Collection, Sequence
from dataclasses import KW_ONLY, dataclass, field
from typing import TYPE_CHECKING, Annotated, Literal, NotRequired

import pydantic
from typing_extensions import TypedDict

# Imported late by `messages.py`; avoid imports that would re-enter it.
from .messages import (
    _TYPED_PART_TAGS,  # pyright: ignore[reportPrivateUsage]
    _TYPED_PART_TAGS_BY_TYPE,  # pyright: ignore[reportPrivateUsage]
    CapabilityLoadDeltaPart,
    ToolCallPart,
    ToolKind,
    ToolReturnPart,
)

if TYPE_CHECKING:
    from .messages import ModelMessage, ModelRequestPart, ModelResponsePart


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


class CapabilityNoun(TypedDict):
    """What the model-facing text of the [capability loader](../capabilities/on-demand.md#renaming-the-loader-tool) calls a capability.

    A plain string noun, such as `'playbook'`, is the singular, and its plural adds an `s`. Pass this
    when the plural isn't regular: `{'singular': 'story', 'plural': 'stories'}`.
    """

    singular: str
    """The noun for one capability, such as `'playbook'`."""

    plural: str
    """The noun for several capabilities, such as `'playbooks'`."""


DEFAULT_CAPABILITY_NOUN = CapabilityNoun(singular='capability', plural='capabilities')


def resolve_capability_noun(noun: str | CapabilityNoun) -> CapabilityNoun:
    """The singular and plural of `noun`: a string adds an `s`, except the default `'capability'`."""
    if isinstance(noun, str):
        return DEFAULT_CAPABILITY_NOUN if noun == 'capability' else CapabilityNoun(singular=noun, plural=f'{noun}s')
    return noun


def _capitalized(text: str) -> str:
    return text[:1].upper() + text[1:]


def capability_noun_fields(noun: CapabilityNoun) -> dict[str, str]:
    """The `str.format` fields the loader's text templates take for `noun`.

    `singular` and `plural` as given, `Singular` and `Plural` with a capital first letter for the start of
    a sentence, and `A_singular` for the singular with its indefinite article, `A capability` or `An agent`.
    """
    singular = noun['singular']
    article = 'An' if singular[:1].lower() in ('a', 'e', 'i', 'o', 'u') else 'A'
    return {
        'singular': singular,
        'plural': noun['plural'],
        'Singular': _capitalized(singular),
        'Plural': _capitalized(noun['plural']),
        'A_singular': f'{article} {singular}',
    }


LOAD_CAPABILITY_NOT_AVAILABLE_MESSAGE_TEMPLATE = (
    'Tool {tool_name!r} is not available yet: it belongs to {singular} {capability_id!r}. '
    "Call `{load_tool_name}` for it first, then call the tool again once you've read the {singular}'s instructions."
)


def render_loader_text(template: str, noun: CapabilityNoun, **fields: object) -> str:
    """Render a loader text template for `noun`, with the template's own `fields`."""
    return template.format(**capability_noun_fields(noun), **fields)


DEFERRED_CAPABILITY_CATALOG_ID = 'deferred_capabilities'
"""The source key of the deferred capability catalog's instruction block, whose id is `capability:deferred_capabilities`."""

CAPABILITY_LOAD_KIND = ToolKind._core(  # pyright: ignore[reportPrivateUsage]
    'capability-load', args=LoadCapabilityArgs, content=LoadCapabilityReturn
)
"""The kind of the capability-load tool (`load_capability` by default)."""


@dataclass(repr=False)
class LoadCapabilityCallPart(ToolCallPart[LoadCapabilityArgs], kind=CAPABILITY_LOAD_KIND):
    """Typed `ToolCallPart` for the capability-load tool (`load_capability` by default)."""

    _: KW_ONLY

    tool_name: str = 'load_capability'
    """Name of the capability-load tool: `load_capability` unless the application renamed it."""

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
    """Typed `ToolReturnPart` for the capability-load tool (`load_capability` by default)."""

    _: KW_ONLY

    content: LoadCapabilityReturn
    """Load-capability return payload.

    Narrows the parent's `ToolReturnContent` to a typed `LoadCapabilityReturn`.
    """

    tool_name: str = 'load_capability'
    """Name of the capability-load tool: `load_capability` unless the application renamed it."""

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


def parse_loaded_capabilities(messages: Sequence[ModelMessage]) -> set[str]:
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
    """
    # This module loads while `messages` is still mid-import (see the module-level import note),
    # and `post_compaction_window` is defined after that point, so it can only be imported at call time.
    from .messages import post_compaction_window

    return _parse_loaded_capabilities(post_compaction_window(messages))


def registered_loaded_capability_ids(messages: Sequence[ModelMessage], capability_ids: Collection[str]) -> set[str]:
    """`parse_loaded_capabilities`, narrowed to capabilities this run actually registered.

    History outlives configuration: a conversation resumed against a smaller capability set still
    carries the load records of capabilities that are no longer configured, and without this
    `RunContext.loaded_capability_ids` — and the `active_capability_ids` that unions it — would
    name a capability the run has no way to act on. Every consumer today starts from a real
    capability or a real `ToolDefinition`, so nothing observes the difference yet; the sets are
    public, though, and should not promise something that isn't there.

    Leans on the registry being seeded once at run start. Capabilities registered mid-run would make
    this a moving target and would need the narrowing reapplied wherever they land.
    """
    return parse_loaded_capabilities(messages) & set(capability_ids)


def _parse_loaded_capabilities(messages: Sequence[ModelMessage]) -> set[str]:
    """Parse capability-load evidence from an already-selected message window."""
    exchanges = LoadExchanges()
    return {capability_id for message in messages for part in message.parts for capability_id in exchanges.loads(part)}


@dataclass
class LoadExchanges:
    """The one rule for which capabilities a part of history loads.

    A capability is loaded by a `load_capability` return completing its call, the model's load, or by a
    [`CapabilityLoadDeltaPart`][pydantic_ai.messages.CapabilityLoadDeltaPart] naming it, which
    [`RunContext.load_capability`][pydantic_ai.tools.RunContext.load_capability] records without a call. A return
    loads the capability its call named, when the call was seen first and its arguments parsed. A failed load is a
    plain `ToolReturnPart`, so it loads nothing.

    A capability loads once: a later load of a capability an earlier part already loaded loads nothing. The
    no-op return for an already-active capability still confirms the load to the model, but counting it as a
    load again would state the capability's instructions a second time and reset what later changes are
    diffed against.
    """

    _calls: dict[str, str] = field(default_factory=dict[str, str])

    _loaded: set[str] = field(default_factory=set[str])

    def observe(self, part: ModelRequestPart | ModelResponsePart) -> str | None:
        """Fold in `part`, returning the capability it loads if it's a `load_capability` return completing a load.

        Only the call/return pairing: `loads` also counts a capability loaded without a `load_capability` call.
        """
        if isinstance(part, LoadCapabilityCallPart):
            if part.capability_id is not None:
                self._calls[part.tool_call_id] = part.capability_id
        elif isinstance(part, LoadCapabilityReturnPart):
            capability_id = self._calls.get(part.tool_call_id)
            if capability_id is not None and capability_id not in self._loaded:
                self._loaded.add(capability_id)
                return capability_id
        return None

    def loads(self, part: ModelRequestPart | ModelResponsePart) -> list[str]:
        """Fold in `part`, returning the capabilities it loads, in order."""
        if isinstance(part, CapabilityLoadDeltaPart):
            fresh = [capability_id for capability_id in part.loaded if capability_id not in self._loaded]
            self._loaded.update(fresh)
            return fresh
        return [capability_id] if (capability_id := self.observe(part)) is not None else []

    def forget(self, capability_id: str) -> None:
        """Stop counting `capability_id` as loaded, so a later load of it counts as a load again."""
        self._loaded.discard(capability_id)
