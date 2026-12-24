from __future__ import annotations

import warnings
from collections import Counter
from collections.abc import Collection, Iterable, Iterator, Mapping, Sequence
from dataclasses import KW_ONLY, dataclass, field, replace
from typing import TYPE_CHECKING, Any, Generic, TypeGuard

from pydantic.alias_generators import to_snake

from pydantic_ai._deferred_capabilities import (
    DEFERRED_CAPABILITY_CATALOG_ID,
    LoadCapabilityReturnPart,
    LoadExchanges,
    catalog_lists,
    hashed_catalog_entry_capability_id,
)
from pydantic_ai._run_context import AgentDepsT, RunContext
from pydantic_ai._utils import dataclasses_no_defaults_repr, is_str_dict
from pydantic_ai.exceptions import UserError
from pydantic_ai.messages import (
    _PYDANTIC_AI_METADATA_KEY,  # pyright: ignore[reportPrivateUsage]
    _UNSTATED_LOADS_KEY,  # pyright: ignore[reportPrivateUsage]
    Authority,
    CapabilityInstructionSource,
    CompactionPart,
    InstructionBaselinePart,
    InstructionChangePolicy,
    InstructionDeltaPart,
    InstructionDigest,
    InstructionId,
    InstructionPart,
    InstructionSource,
    ModelMessage,
    ModelRequest,
    ModelRequestPart,
    ModelResponsePart,
    ModelSettingsDeltaPart,
    ToolsetInstructionSource,
    _delta_source_for_authority,  # pyright: ignore[reportPrivateUsage]
    _lowered_capability_id,  # pyright: ignore[reportPrivateUsage]
    _post_compaction_window_start,  # pyright: ignore[reportPrivateUsage]
)
from pydantic_ai.template import TemplateStr

from . import _state, _system_prompt

if TYPE_CHECKING:
    from .capabilities.abstract import AbstractCapability

InstructionFunc = _system_prompt.PromptFunc[AgentDepsT, str | InstructionPart]
"""A function computing an instruction: it may or may not take `RunContext`, may or may not be async,
and returns text, an [`InstructionPart`][pydantic_ai.messages.InstructionPart], or `None`.

A returned `InstructionPart` declares its [`name`][pydantic_ai.messages.InstructionPart.name] and
[`on_change`][pydantic_ai.messages.InstructionPart.on_change] policy from inside the function, the way
a registering decorator would. Whatever it says about `dynamic`, a computed part counts as dynamic."""

AgentInstruction = TemplateStr[AgentDepsT] | str | InstructionPart | InstructionFunc[AgentDepsT]
"""One instruction: literal text, a function computing it, or an `InstructionPart` declaring both the
text and how it should be treated — its [`name`][pydantic_ai.messages.InstructionPart.name] (qualified
into an id against whatever source contributes it), its
[`on_change`][pydantic_ai.messages.InstructionPart.on_change] policy, and whether it counts as
[`dynamic`][pydantic_ai.messages.InstructionPart.dynamic] for prompt caching. A function can return an
`InstructionPart` to declare the same from inside it."""

AgentInstructions = AgentInstruction[AgentDepsT] | Sequence[AgentInstruction[AgentDepsT]] | None
"""Instructions as `Agent(instructions=...)` and `Agent.override(instructions=...)` take them and
[`get_instructions()`][pydantic_ai.capabilities.AbstractCapability.get_instructions] returns them: one
instruction, a sequence of them, or `None`."""


def validate_instruction_id_segment(id: str, *, kind: str) -> None:
    """Reject values that cannot be represented unambiguously in an instruction id."""
    if ':' in id:
        raise UserError(f'{kind} {id!r} cannot contain a colon because `:` is reserved as an instruction ID delimiter.')


def validate_instruction_name(name: str) -> None:
    """Reject names an author cannot declare on an instruction part.

    A name is one segment of the id built around it, so it must not be able to spell a key by itself.
    `'agent'` is the only one it could reach: every other key is namespaced, and a colon is rejected
    above.
    """
    validate_instruction_id_segment(name, kind='Instruction name')
    if name == 'agent':
        raise UserError(
            "Instruction name 'agent' is reserved for the agent's own instructions; choose a different name."
        )


@dataclass(frozen=True, repr=False)
class SourcedInstruction(Generic[AgentDepsT]):
    """An instruction as the agent collects it: a lazy recipe with the name and key its content is addressed by.

    Capabilities don't build these to contribute instructions. They return instructions from
    [`get_instructions()`][pydantic_ai.capabilities.AbstractCapability.get_instructions], and the agent
    wraps each one with where it came from; `instruction` holds what the capability returned.
    """

    instruction: AgentInstruction[AgentDepsT]

    _: KW_ONLY

    name: str | None = None
    id: InstructionId | None = None
    source: InstructionSource | None = None
    """The source a name the instruction declares when it's evaluated is qualified against.

    Set even where `id` is `None` because the recipe is unnamed, so a function that names the part it
    returns is addressed the same as one named where it was registered.
    """
    dynamic: bool = False
    on_change: InstructionChangePolicy = 'rewrite'
    owner: AbstractCapability[AgentDepsT] | None = field(default=None, compare=False)
    """The capability whose code a function instruction is, which the context it's called with is attributed to."""

    __repr__ = dataclasses_no_defaults_repr


def append_on_change_by_default(
    instructions: Sequence[SourcedInstruction[AgentDepsT]], *, key: str
) -> list[SourcedInstruction[AgentDepsT]]:
    """Make the computed blocks of a framework-owned capability append their changes.

    Built-in and harness capabilities whose instructions change between requests or runs use this, so
    their changes extend the cached prompt rather than rewriting it. A block with no id of its own,
    because its capability has no `id`, is keyed `capability:<key>`. Literal text, which can't change,
    and a block whose author chose a policy are left as they are.
    """
    return [
        replace(
            sourced,
            id=sourced.id or InstructionId(CapabilityInstructionSource(key), name=sourced.name),
            on_change='append',
        )
        if sourced.dynamic and sourced.on_change == 'rewrite'
        else sourced
        for sourced in instructions
    ]


def sourced_instruction(
    instruction: AgentInstruction[AgentDepsT],
    source: InstructionSource | None,
    *,
    name_source: InstructionSource | None = None,
) -> SourcedInstruction[AgentDepsT]:
    """Attribute one instruction recipe to the source that authored it.

    The single place a declared name meets its source, so every author applies the same rule: with a
    source the name is qualified into an [`InstructionId`][pydantic_ai.messages.InstructionId] beneath
    it, and without one there is no key to qualify against, so the name stays a name and the part
    stays unaddressable.

    A caller passes `None` for a recipe its source does not speak for -- a callable the agent was
    built with, or instructions belonging to a single run rather than to the agent. `name_source`,
    which defaults to `source`, is what a function that names the part it returns is qualified
    against: the agent's callables speak for nobody until they do.
    """
    name = instruction.name if isinstance(instruction, InstructionPart) else None
    if name is not None:
        validate_instruction_name(name)
    return SourcedInstruction(
        instruction,
        name=name,
        id=InstructionId(source, name=name) if source is not None else None,
        source=name_source or source,
        dynamic=not isinstance(instruction, (str, InstructionPart)),
    )


async def resolve_instruction_function(
    sourced: SourcedInstruction[AgentDepsT],
    function: TemplateStr[AgentDepsT] | InstructionFunc[AgentDepsT],
    run_context: RunContext[AgentDepsT],
) -> InstructionPart | None:
    """Run the instruction function `sourced` was registered as, returning the part it contributes, if any.

    An append-mode part is kept when empty so its withdrawal can be recorded. So is an empty part with an id that
    the function returned itself, which removes its block without a withdrawal: see
    `resolve_sourced_instructions_and_removals`.
    """
    result = await _system_prompt.SystemPromptRunner[AgentDepsT, str | InstructionPart](function).run(run_context)
    if isinstance(result, InstructionPart):
        part = _computed_part(sourced, result)
    else:
        part = InstructionPart(
            content=result or '',
            name=sourced.name,
            id=sourced.id,
            dynamic=sourced.dynamic,
            on_change=sourced.on_change,
        )
    if part.content or part.on_change == 'append':
        return part
    return part if isinstance(result, InstructionPart) and part.id is not None else None


def _computed_part(sourced: SourcedInstruction[AgentDepsT], result: InstructionPart) -> InstructionPart:
    """Resolve a part an instruction function returned against the recipe it was registered as.

    The part's `name` and `on_change` apply as if the function had been registered with them: a name is
    qualified against the recipe's source, and either side asking to append wins over the `'rewrite'`
    default. A name the registration already declared can't be renamed from inside the function.
    """
    name = sourced.name
    instruction_id = sourced.id
    if result.name is not None and result.name != sourced.name:
        validate_instruction_name(result.name)
        if sourced.name is not None:
            raise UserError(
                f'An instruction function registered with name {sourced.name!r} returned a part named '
                f'{result.name!r}; leave the returned part unnamed or use the same name.'
            )
        name = result.name
        instruction_id = InstructionId(sourced.source, name=name) if sourced.source is not None else None
    return InstructionPart(
        content=result.content,
        name=name,
        id=instruction_id,
        # Every function an author registers is dynamic; the framework registers one as static only when its text
        # can't change without the model changing, as `ModelInstructions` does for a mapping.
        dynamic=sourced.dynamic,
        on_change=sourced.on_change if sourced.on_change == 'append' else result.on_change,
    )


async def resolve_sourced_instructions(
    instructions: Sequence[SourcedInstruction[AgentDepsT]], run_context: RunContext[AgentDepsT]
) -> list[InstructionPart]:
    """Resolve authored instructions into the parts sent to the model.

    Literal strings with the same source key form one addressable part. An
    [`InstructionPart`][pydantic_ai.messages.InstructionPart] always remains independent so its
    cache treatment applies only to its own text, while callable instructions are resolved lazily
    against the current `RunContext`.
    """
    parts, _ = await resolve_sourced_instructions_and_removals(instructions, run_context)
    return parts


async def resolve_sourced_instructions_and_removals(
    instructions: Sequence[SourcedInstruction[AgentDepsT]], run_context: RunContext[AgentDepsT]
) -> tuple[list[InstructionPart], frozenset[InstructionId]]:
    """Resolve authored instructions like `resolve_sourced_instructions`, with the ids of the blocks they remove.

    An instruction function that returns an empty rewrite-mode part with an id removes its block (see
    `update_instruction_history`). The part itself is left out, as any empty rewrite-mode part is, so hooks and models
    only ever see parts with content or append-mode ones.
    """
    context = _ResolveInstructionsContext()
    removed: set[InstructionId] = set()
    for sourced in instructions:
        instruction = sourced.instruction
        if isinstance(instruction, InstructionPart):
            _add_instruction_part(context, instruction, sourced.id)
        elif isinstance(instruction, str):
            _add_instruction_text(context, instruction, sourced.id)
        elif (
            part := await resolve_instruction_function(
                sourced,
                instruction,
                # What a capability's instruction function enqueues is held to that capability's authority.
                run_context if sourced.owner is None else run_context._attributed_to(sourced.owner),  # pyright: ignore[reportPrivateUsage]
            )
        ) is not None:
            if part.id is not None and part.on_change != 'append' and not part.content:
                removed.add(part.id)
                continue
            if context.group:
                context.pending_parts.append(part)
            else:
                context.parts.append(part)
    _flush_instruction_group(context)
    return context.parts, frozenset(removed)


@dataclass
class _ResolveInstructionsContext:
    """The parts `resolve_sourced_instructions` has resolved so far, and the run of literal strings it is joining."""

    parts: list[InstructionPart] = field(default_factory=list[InstructionPart])
    group: list[InstructionPart] = field(default_factory=list[InstructionPart])
    pending_parts: list[InstructionPart] = field(default_factory=list[InstructionPart])
    """Function results resolved while `group` is open, which follow it."""
    group_key: InstructionId | None = None


def _add_instruction_part(
    context: _ResolveInstructionsContext, instruction: InstructionPart, instruction_id: InstructionId | None
) -> None:
    if not (content := instruction.content.strip()) and instruction.on_change != 'append':
        return
    _flush_instruction_group(context)
    context.group_key = None
    context.parts.append(replace(instruction, content=content, id=instruction_id))


def _add_instruction_text(
    context: _ResolveInstructionsContext, text: str, instruction_id: InstructionId | None
) -> None:
    if not (content := text.strip()):
        return
    if context.group and (instruction_id is None or context.group_key != instruction_id):
        _flush_instruction_group(context)
    context.group_key = instruction_id
    context.group.append(InstructionPart(content=content, id=instruction_id))


def _flush_instruction_group(context: _ResolveInstructionsContext) -> None:
    if content := InstructionPart.join(context.group):
        context.parts.append(InstructionPart(content=content, id=context.group[0].id))
    context.group.clear()
    context.parts.extend(context.pending_parts)
    context.pending_parts.clear()


def normalize_instructions(
    instructions: AgentInstructions[AgentDepsT],
) -> list[AgentInstruction[AgentDepsT]]:
    if instructions is None:
        return []
    # Note: TemplateStr is callable (__call__) so it's handled by the callable branch
    if isinstance(instructions, (str, InstructionPart)) or callable(instructions):
        return [instructions]
    return list(instructions)


def normalize_toolset_instruction_parts(
    result: str | InstructionPart | Sequence[str | InstructionPart] | None,
) -> list[InstructionPart]:
    """Normalize a toolset `get_instructions` result into non-empty parts, ids untouched.

    A toolset may return a single `str` or `InstructionPart`, a sequence of either, or `None`. Plain
    strings are treated as dynamic (they come from an external/changeable source) and whitespace-only
    content is dropped. Ids are left exactly as the author wrote them, so whoever interprets them can
    still tell a key issued below from a segment declared here.
    """
    if not result:
        return []
    items = [result] if isinstance(result, (str, InstructionPart)) else result
    parts: list[InstructionPart] = []
    for item in items:
        part = item if isinstance(item, InstructionPart) else InstructionPart(content=item, dynamic=True)
        if part.content.strip() or part.on_change == 'append':
            parts.append(part)
    return parts


def _normalize_append_parts(current: list[InstructionPart]) -> list[InstructionPart]:
    """Downgrade append-mode blocks without a unique identity to `'rewrite'`, and strip the others.

    Append-mode blocks are kept when empty so a withdrawal can be recorded; a downgraded one is dropped then,
    like any rewrite-mode block with no content.
    """
    counts = Counter(part.id for part in current)
    normalized: list[InstructionPart] = []
    for part in current:
        if part.on_change == 'append' and (part.id is None or counts[part.id] > 1):
            warnings.warn(f'{_unaddressable_reason(part)}; rewriting its prefix instead.', UserWarning, stacklevel=2)
            if not part.content.strip():
                continue
            part = replace(part, on_change='rewrite')
        normalized.append(replace(part, content=part.content.strip()) if part.on_change == 'append' else part)
    return normalized


def _unaddressable_reason(part: InstructionPart) -> str:
    """Why an `on_change='append'` block can't be addressed, and how to fix it."""
    if part.id is not None:
        return (
            f"Instruction blocks share the id {str(part.id)!r} and use `on_change='append'`, so changes can't say "
            'which one they replace. Give each a different `name`'
        )
    if part.name is None:
        return (
            "An instruction block without a `name` uses `on_change='append'`, so its changes can't say what they "
            'replace. Pass `name=` to the instructions decorator or `InstructionPart`'
        )
    return (
        f"Instruction block {part.name!r} uses `on_change='append'`, but its capability or toolset has no `id` to "
        'qualify the name with. Give it an `id`'
    )


def _opens_instruction_window(message: ModelMessage) -> bool:
    """Whether the instruction window changes at `message`: a request recording a baseline, or a compaction."""
    return any(is_window_boundary(part) for part in message.parts)


def is_window_boundary(part: ModelRequestPart | ModelResponsePart) -> bool:
    """Whether `part` ends the instruction window before it: a baseline, or a compaction on either side."""
    return isinstance(part, (InstructionBaselinePart, CompactionPart))


def window_boundary_index(message: ModelMessage) -> int:
    """The index of the last part of `message` that ends the instruction window before it, or `-1` for none.

    In the request a window opens at, only the changes after this part belong to it: a merged request can
    hold an earlier window's changes ahead of a summary or a baseline.
    """
    return max((index for index, part in enumerate(message.parts) if is_window_boundary(part)), default=-1)


def advance_instruction_window(
    window: InstructionBaselinePart | None, message: ModelMessage
) -> InstructionBaselinePart | None:
    """The baseline of the instruction window in force after `message`, given the one in force before it.

    A request recording an [`InstructionBaselinePart`][pydantic_ai.messages.InstructionBaselinePart] opens a
    window; an empty one ends the previous window and opens one with no blocks, whose append-mode blocks are
    then delivered as changes rather than in the prefix. A compaction ends the window, as it does for all
    state derived from history (see [`post_compaction_window`][pydantic_ai.messages.post_compaction_window]),
    whether a provider returned it in a response or the application stored its own summary in a request.
    Parts are read in order, so a merged request holding a summary and then a baseline ends in the baseline's
    window, and one holding a baseline and then a summary ends in none.
    """
    for part in message.parts:
        if isinstance(part, InstructionBaselinePart):
            window = part
        elif isinstance(part, CompactionPart):
            window = None
    return window


def instruction_window(messages: Sequence[ModelMessage]) -> InstructionBaselinePart | None:
    """The baseline of the instruction window `messages` end in, or `None` if they aren't in one."""
    window: InstructionBaselinePart | None = None
    for message in messages:
        window = advance_instruction_window(window, message)
    return window


def instruction_window_start(messages: Sequence[ModelMessage]) -> int:
    """The index of the message the current instruction window began at, or 0 if none has.

    Changes recorded before it belong to an earlier window, which the prefix moved away from.
    """
    return max((index for index, message in enumerate(messages) if _opens_instruction_window(message)), default=0)


def window_prefix(baseline: InstructionBaselinePart, current: Sequence[InstructionPart]) -> list[InstructionPart]:
    """The instruction parts a request continuing `baseline`'s window is sent.

    The append-mode blocks at their baseline values, in their baseline positions, minus empty ones, with the
    rewrite-mode blocks from `current`, which [`continues_window`][pydantic_ai._instructions.continues_window]
    has checked are the ones the baseline records. Where it let the dynamic rewrite-mode blocks change, because the
    model reads them outside the cached prefix, they follow the other blocks.
    """
    rewritten = [part for part in current if part.on_change != 'append']
    digests = [block for block in baseline.instructions if isinstance(block, InstructionDigest)]
    if _digests_match(digests, rewritten):
        return _fill_digests(baseline.instructions, rewritten)
    kept = [block for block in baseline.instructions if isinstance(block, InstructionPart) or not block.dynamic]
    literal = [part for part in rewritten if not part.dynamic]
    return [*_fill_digests(kept, literal), *(part for part in rewritten if part.dynamic)]


def _fill_digests(
    blocks: Sequence[InstructionPart | InstructionDigest], rewritten: Sequence[InstructionPart]
) -> list[InstructionPart]:
    """`blocks` without their empty append-mode blocks, each digest replaced by the next part of `rewritten`."""
    parts = iter(rewritten)
    return [
        block if isinstance(block, InstructionPart) else next(parts)
        for block in blocks
        if not isinstance(block, InstructionPart) or block.content
    ]


def _digests_match(digests: Sequence[InstructionDigest], parts: Sequence[InstructionPart]) -> bool:
    """Whether `parts` are the rewrite-mode blocks `digests` record, unchanged and in the same order."""
    return len(digests) == len(parts) and all(map(InstructionDigest.matches, digests, parts))


@dataclass
class InstructionValues:
    """Each append-mode block's value as the model last received it, folded forward through a window's changes."""

    values: dict[InstructionId, str | None]

    @classmethod
    def at(cls, baseline: InstructionBaselinePart | None) -> InstructionValues:
        """The values at the start of `baseline`'s window."""
        return cls(
            {
                part.id: part.content or None
                for part in (baseline.instructions if baseline is not None else [])
                if isinstance(part, InstructionPart) and part.id is not None
            }
        )

    def apply(self, change: InstructionDeltaPart) -> str | None:
        """Fold in `change`, returning the value it replaces."""
        assert change.id is not None
        previous = self.values.get(change.id)
        self.values[change.id] = change.content
        return previous


def loaded_instruction_id(capability_id: str) -> InstructionId:
    """The id of the block a loaded capability's instructions are delivered as: `capability:<id>`."""
    return InstructionId(CapabilityInstructionSource(capability_id))


@dataclass
class LoadedInstructionValues:
    """Each loaded capability's instructions as the model last received them, in the order they were loaded.

    A capability's block, `capability:<id>`, comes into scope when it loads (see `LoadExchanges`), and its
    statements are recorded as [`InstructionDeltaPart`][pydantic_ai.messages.InstructionDeltaPart]s with that id:
    the first one on the request after the load, and one for each change since. A load return from an earlier
    version, which carried the instructions itself, seeds the block with them. Only the parts in the
    [`post_compaction_window`][pydantic_ai.messages.post_compaction_window] are folded, as for loaded tools, so a
    compaction ends every load.

    Unlike the prefix's blocks, a loaded block is not recorded in an
    [`InstructionBaselinePart`][pydantic_ai.messages.InstructionBaselinePart], so a new instruction window
    doesn't restate it and its changes stay in effect across windows.
    """

    _fold: _state.KeyedValues[str] = field(default_factory=_state.KeyedValues[str])
    """Each loaded capability's last statement, keyed by its registry id: a load's, or an instruction change's."""

    _loads: LoadExchanges = field(default_factory=LoadExchanges, repr=False)

    _changed: set[str] = field(default_factory=set[str], repr=False)
    """The capabilities whose value an instruction change delivered, rather than their load return."""

    _unstated: dict[str, int] = field(default_factory=dict[str, int], repr=False)
    """The index of the message holding each load whose instructions nothing has stated since, as `of` folds them."""

    @property
    def values(self) -> dict[str, str | None]:
        """Each loaded capability's block text, keyed by its registry id, in the order they were loaded."""
        return {capability_id: statement.text for capability_id, statement in self._fold.statements.items()}

    @property
    def stated_in_history(self) -> list[str]:
        """The loaded capabilities whose instructions an instruction change in history states, in load order.

        The others are stated, if at all, by their load return, as a realtime session's loads and those from
        earlier versions are.
        """
        return [capability_id for capability_id in self._fold.statements if capability_id in self._changed]

    @classmethod
    def of(cls, messages: Sequence[ModelMessage], *, host_only: Collection[str] = ()) -> LoadedInstructionValues:
        """The values at the end of `messages`.

        A `load_capability` exchange for a capability in `host_only`, one only application code can load, doesn't
        bring its block into scope (see `LoadExchanges`).
        """
        loaded = cls(_loads=LoadExchanges(host_only=host_only))
        for index, part in loaded_window_parts(messages):
            if loaded.tracks(part):
                loaded.apply(part)
            else:
                for capability_id in loaded.observe(part):
                    # A load is stated on the request holding it. Only a client's history, which `sanitize_messages`
                    # marks, can have lost that statement: server-held history is never rewritten, even for a load
                    # whose instructions were empty. A load return from an earlier version states them itself.
                    if loaded._fold.text(capability_id) is None and _holds_unstated_loads(messages[index]):
                        loaded._unstated[capability_id] = index
        return loaded

    def authority_of(self, capability_id: str) -> Authority:
        """The authority `capability_id`'s block was last stated with, `'operator'` if no instruction change stated it."""
        statement = self._fold.statements.get(capability_id)
        return statement.authority if statement is not None and capability_id in self._changed else 'operator'

    def unstated_load_index(self, capability_id: str) -> int | None:
        """The index of the message holding `capability_id`'s load, if nothing has stated its instructions since.

        That message is where they're stated: the request holding the load's return or its
        `CapabilityLoadDeltaPart`. Only a request from a client's history, which `sanitize_messages` marks, has one.
        """
        return self._unstated.get(capability_id)

    def observe(self, part: ModelRequestPart | ModelResponsePart) -> list[str]:
        """Fold in `part`, which may load capabilities, returning the capabilities it loads.

        An instruction baseline recording a loaded capability's block as an append-mode block of the prefix, because
        the capability is eager now, ends the load's ownership of the block: its later changes are the prefix's.
        """
        if isinstance(part, InstructionBaselinePart):
            for block in part.instructions:
                if isinstance(block, InstructionPart) and (capability_id := _loaded_block_capability_id(block.id)):
                    self._fold.forget(capability_id)
                    self._changed.discard(capability_id)
                    self._unstated.pop(capability_id, None)
                    # The load no longer owns the block, so a later load of the capability counts again.
                    self._loads.forget(capability_id)
        for capability_id in self._loads.unloads(part):
            # The block leaves scope with the load, its withdrawal recorded ahead of the unload, so a later load of
            # the capability states its instructions afresh.
            self._fold.forget(capability_id)
            self._changed.discard(capability_id)
            self._unstated.pop(capability_id, None)
        loaded = self._loads.loads(part)
        for capability_id in loaded:
            # Moved to the end, so the values stay in load order.
            self._fold.forget(capability_id)
            # Only a load return from an earlier version, or in a realtime session, carries the instructions.
            self._fold.apply(
                capability_id, part.instructions if isinstance(part, LoadCapabilityReturnPart) else None, 'operator'
            )
            self._changed.discard(capability_id)
            self._unstated.pop(capability_id, None)
        return loaded

    def tracks(self, part: ModelRequestPart | ModelResponsePart) -> TypeGuard[InstructionDeltaPart]:
        """Whether `part` is a change to a loaded capability's block."""
        return isinstance(part, InstructionDeltaPart) and _loaded_block_capability_id(part.id) in self._fold.statements

    def apply(self, change: InstructionDeltaPart) -> str | None:
        """Fold in a change `tracks` accepted, returning the value it replaces if an earlier change delivered it.

        That's the only text the change may be rendered as a diff against. A load return is tool output, which
        a UI client can edit and sanitization keeps, so a diff against it could quote the client's text in the
        system voice: the first change after a load is rendered in full.
        """
        capability_id = _changed_capability_id(change)
        replaced = self._fold.apply(capability_id, change.content, change.authority)
        previous = replaced.text if replaced is not None and capability_id in self._changed else None
        self._changed.add(capability_id)
        self._unstated.pop(capability_id, None)
        return previous

    def supersede(self, change: InstructionDeltaPart) -> bool:
        """Fold in a statement below `'operator'` that `tracks` accepted, returning whether it replaces operator text.

        That's text an instruction change or a load return stated in the application's voice. The next change at
        `'operator'` is rendered in full, never as a diff against the text below it.
        """
        capability_id = _changed_capability_id(change)
        replaced = self._fold.apply(capability_id, change.content, change.authority)
        self._changed.discard(capability_id)
        self._unstated.pop(capability_id, None)
        return replaced is not None and replaced.text is not None and replaced.authority == 'operator'


def loaded_window_parts(
    messages: Sequence[ModelMessage],
) -> Iterator[tuple[int, ModelRequestPart | ModelResponsePart]]:
    """The parts of `messages` in the post-compaction window, each with the index of the message it's in.

    Loaded capabilities are folded over these alone: `post_compaction_window`'s boundary, with the positions of
    the messages being walked.
    """
    start_message, start_part = _post_compaction_window_start(messages)
    for index, message in enumerate(messages):
        if index < start_message:
            continue
        for part in message.parts[start_part if index == start_message else 0 :]:
            yield index, part


def _changed_capability_id(change: InstructionDeltaPart) -> str:
    """The capability a change `LoadedInstructionValues.tracks` accepted is to."""
    capability_id = _loaded_block_capability_id(change.id)
    assert capability_id is not None
    return capability_id


def loaded_part_capability_id(part: InstructionPart) -> str | None:
    """The loaded capability an instruction part belongs to, as `resolve_loaded_capability_instructions` keys it."""
    source = part.id.source if part.id is not None else None
    return source.id if isinstance(source, CapabilityInstructionSource) else None


def is_loaded_block(instruction_id: InstructionId | None) -> bool:
    """Whether `instruction_id` is a loaded capability's block, whose statements outlive instruction windows."""
    return _loaded_block_capability_id(instruction_id) is not None


def _loaded_block_capability_id(instruction_id: InstructionId | None) -> str | None:
    """The capability `instruction_id` is the loaded block of, if it is one."""
    if instruction_id is None or instruction_id.name is not None:
        return None
    source = instruction_id.source
    return source.id if isinstance(source, CapabilityInstructionSource) else None


def _loaded_texts(parts: Sequence[InstructionPart]) -> dict[str, str | None]:
    """Each loaded capability's joined text, from its parts as `resolve_loaded_capability_instructions` keys them.

    Every part belongs to a loaded capability: the agent only delivers those through history.
    """
    grouped: dict[str, list[InstructionPart]] = {}
    for part in parts:
        capability_id = loaded_part_capability_id(part)
        assert capability_id is not None
        grouped.setdefault(capability_id, []).append(part)
    return {
        capability_id: InstructionPart.join([part for part in group if part.content])
        for capability_id, group in grouped.items()
    }


def update_loaded_instruction_history(
    messages: list[ModelMessage],
    parts: Sequence[InstructionPart],
    targets: Sequence[ModelRequest],
    *,
    history: list[ModelMessage],
    keep_without_parts: Collection[str] = (),
    authorities: Mapping[str, Authority] | None = None,
) -> None:
    """Record changes to loaded capabilities' instructions in history.

    `parts` are the loaded capabilities' instruction parts this request resolved, each addressed beneath its
    capability's block, after the `before_model_request` hooks. A loaded block whose joined text differs from
    what the model last received is recorded on `targets` as an
    [`InstructionDeltaPart`][pydantic_ai.messages.InstructionDeltaPart], in load order, and one whose parts
    are all empty is withdrawn.

    A block is first stated on the request holding its load. When that's an earlier request from a client's
    history, which doesn't keep instruction records and which `sanitize_messages` marks, the statement is
    restored there, in both `messages` and the persisted `history`, rather than added after the latest message:
    every request then states it at the same place, as one keeping its history on the server does. Its text is
    the capability's current instructions; only the place comes from the history. Server-held history is never
    rewritten: a change to a load's instructions, even one that was empty at the load, is added after the latest
    message.

    A loaded block with no parts at all is withdrawn too, because the capability's instructions resolved to
    nothing or it is no longer configured, unless it's in `keep_without_parts`: a capability that's eager
    again, whose instructions are back in the prefix.

    Each change carries its capability's authority from `authorities`, `'operator'` for one it doesn't list: below
    `'operator'`, the block is rendered as framed data, as an eager capability's below it is (`LoweredInstructions`).
    """
    changes, restored = _loaded_instruction_changes(
        messages, _loaded_texts(parts), targets, keep_without_parts=keep_without_parts, authorities=authorities or {}
    )
    for index, statements in restored.items():
        _restore_statements(messages, history, index, statements)
    _state.record_on(targets, changes)


def _loaded_instruction_changes(
    messages: Sequence[ModelMessage],
    current: dict[str, str | None],
    targets: Sequence[ModelRequest],
    *,
    keep_without_parts: Collection[str],
    authorities: Mapping[str, Authority],
) -> tuple[list[InstructionDeltaPart], dict[int, list[InstructionDeltaPart]]]:
    """What `update_loaded_instruction_history` records, given each loaded block's `current` text.

    The changes for `targets`, and the statements to restore on earlier requests by their index in `messages`.
    """
    loaded = LoadedInstructionValues.of(messages)
    changes: list[InstructionDeltaPart] = []
    restored: dict[int, list[InstructionDeltaPart]] = {}
    for capability_id, previous in loaded.values.items():
        index = loaded.unstated_load_index(capability_id)
        on_target = index is not None and any(messages[index] is target for target in targets)
        if capability_id not in current and capability_id in keep_without_parts:
            continue
        authority = authorities.get(capability_id, 'operator')
        content = current.get(capability_id)
        # Stated again when only its authority changed, so the model reads it at the authority it has now.
        if not _state.differs(_state.Statement(previous, loaded.authority_of(capability_id)), content, authority):
            continue
        change = _instruction_change(loaded_instruction_id(capability_id), previous, content, authority=authority)
        if index is not None and not on_target:
            restored.setdefault(index, []).append(change)
        else:
            changes.append(change)
    return changes, restored


def restate_loaded_instructions(original: Sequence[ModelMessage], compacted: list[ModelMessage]) -> list[ModelMessage]:
    """State again in `compacted` the loaded capabilities' instructions a compaction of `original` dropped.

    A load the compaction recorded again, or kept without the statement after it, is stated with the text the
    model last received in `original`, on the request holding the load in `compacted`, as the request after a load
    states it. The request then carries the instructions along with the tools, and the next one finds nothing to
    state. A request is replaced with a copy, so a message the compaction kept isn't changed.

    Only text an instruction change in `original` stated is restated: those are the framework's own records, which
    `sanitize_messages` strips from a client's history. A legacy load result's `instructions` is tool data a client
    can forge, so a load it alone states is left to the next request, which resolves the capability's instructions.
    A load whose instructions an instruction change in `compacted` states, a withdrawal included, is left as the
    compaction left it. Only those decide it: a legacy load result's `instructions` in `compacted` is ignored here.

    It reads a `load_capability` exchange as a load whatever capability it names, as `_loaded_instruction_changes`
    does: a host-only capability's exchange left in history has its block withdrawn by the step's instruction records,
    which a run writes before it compacts, so `original` holds no text for it to state again.
    """
    before = LoadedInstructionValues.of(original)
    before_values = before.values
    trusted = set(before.stated_in_history)
    after = LoadedInstructionValues()
    holders: dict[str, int] = {}
    for index, part in loaded_window_parts(compacted):
        if after.tracks(part):
            after.apply(part)
        else:
            holders.update(dict.fromkeys(after.observe(part), index))
    stated = set(after.stated_in_history)
    statements: dict[int, list[InstructionDeltaPart]] = {}
    for capability_id in after.values:
        if (
            capability_id not in stated
            and capability_id in trusted
            and (text := before_values[capability_id]) is not None
        ):
            statements.setdefault(holders[capability_id], []).append(
                _instruction_change(
                    loaded_instruction_id(capability_id), None, text, authority=before.authority_of(capability_id)
                )
            )
    if not statements:
        return compacted
    messages = list(compacted)
    for index, restated in statements.items():
        _restore_statements(messages, [], index, restated)
    return messages


def loaded_instruction_withdrawal(messages: Sequence[ModelMessage], capability_id: str) -> InstructionDeltaPart | None:
    """The change withdrawing `capability_id`'s loaded block, at the authority it was stated with, if it states anything.

    Recorded ahead of an unload of the capability, which takes the block out of scope: after it, nothing could
    withdraw it, and the model would keep following what it had been told.
    """
    loaded = LoadedInstructionValues.of(messages)
    if loaded.values.get(capability_id) is None:
        return None
    return _instruction_change(
        loaded_instruction_id(capability_id),
        loaded.values[capability_id],
        None,
        authority=loaded.authority_of(capability_id),
    )


def _holds_unstated_loads(message: ModelMessage) -> bool:
    """Whether `message` holds loads from a client's history, as `sanitize_messages` marked it."""
    namespace = (message.metadata or {}).get(_PYDANTIC_AI_METADATA_KEY)
    return is_str_dict(namespace) and namespace.get(_UNSTATED_LOADS_KEY) is True


def _restore_statements(
    messages: list[ModelMessage], history: list[ModelMessage], index: int, statements: list[InstructionDeltaPart]
) -> None:
    """Restore `statements` on the request at `index` in `messages`, and on the same request in `history`.

    They go where that request recorded them when it was sent: after its other parts, ahead of the model settings
    change recorded after the instructions. The request is replaced with a copy, so a caller's message isn't
    changed.
    """
    request = messages[index]
    assert isinstance(request, ModelRequest)
    at = len(request.parts)
    while at and isinstance(request.parts[at - 1], ModelSettingsDeltaPart):
        at -= 1
    restored = replace(request, parts=[*request.parts[:at], *statements, *request.parts[at:]])
    messages[index] = restored
    for position, message in enumerate(history):
        if message is request:
            history[position] = restored


@dataclass
class LoweredInstructions:
    """Each lowered capability's instructions as the model last received them, and the authority they carried.

    A capability whose authority is below `'operator'`, lowered by
    [`with_authority`][pydantic_ai.capabilities.AbstractCapability.with_authority] or its class's `authority`, has its
    instructions, its own and its toolsets', delivered as one block, `capability:<id>`, that never enters the prefix.
    Like a loaded capability's block (see `LoadedInstructionValues`), every statement of it is an
    [`InstructionDeltaPart`][pydantic_ai.messages.InstructionDeltaPart] in history, carrying the block's authority:
    the first on the request it first applies to, and one for each change since. Only the parts in the
    [`post_compaction_window`][pydantic_ai.messages.post_compaction_window] are folded, so a compaction ends every
    block, and the next request states it again.
    """

    fold: _state.KeyedValues[InstructionId] = field(default_factory=_state.KeyedValues[InstructionId])
    """Each lowered block's last statement in the window, keyed by its id."""

    @classmethod
    def of(cls, messages: Sequence[ModelMessage]) -> LoweredInstructions:
        """The values at the end of `messages`."""
        lowered = cls()
        for _, part in loaded_window_parts(messages):
            if is_lowered_statement(part):
                lowered.apply(part)
        return lowered

    def apply(self, change: InstructionDeltaPart) -> bool:
        """Fold in a statement `is_lowered_statement` accepted, returning whether an earlier one was in effect."""
        assert change.id is not None
        restated = self.fold.forget(change.id) is not None
        if change.content is not None:
            self.fold.apply(change.id, change.content, change.authority)
        return restated


def restated_lowered_instructions(
    original: Sequence[ModelMessage], compacted: Sequence[ModelMessage]
) -> list[InstructionDeltaPart]:
    """Statements of the blocks below `'operator'` authority a compaction of `original` dropped, for `compacted`.

    Each with the text and authority the model last received in `original`, so the compacted request carries
    them, and `update_lowered_instruction_history` then finds nothing to state. A block a load owns is left to
    `restate_loaded_instructions`. Every statement comes from an instruction change, the framework's own record,
    which `sanitize_messages` strips from a client's history. A block `compacted` states is left as the compaction
    left it, and so is one it withdraws, whatever authority the withdrawal carries.
    """
    loaded = {*LoadedInstructionValues.of(original).values, *LoadedInstructionValues.of(compacted).values}
    kept = {
        part.id
        for _, part in loaded_window_parts(compacted)
        if is_lowered_statement(part) or (isinstance(part, InstructionDeltaPart) and part.content is None)
    }
    return [
        InstructionDeltaPart(
            id=instruction_id,
            content=statement.text,
            source=_delta_source_for_authority(instruction_id, statement.authority),
        )
        for instruction_id, statement in LoweredInstructions.of(original).fold.statements.items()
        if instruction_id not in kept and _loaded_block_capability_id(instruction_id) not in loaded
    ]


def lowered_block_id(capability: AbstractCapability[Any]) -> str:
    """The key a capability below `'operator'` authority states its instructions under; see `lowered_instruction_id`.

    Its `id`, or for a capability without one, its class's name in snake case after a `:`, which no `id` can contain:
    stable across runs, unlike the key a run registers such a capability under, and never the key of a capability with
    an `id`, loaded or lowered. Capabilities of one class without an `id` share the block, unless the class names each
    one itself, as the one `@agent.state` builds names itself after the key it states.
    """
    if capability.id is not None:
        return capability.id
    return capability._unnamed_id or f':{to_snake(type(capability).__name__)}'  # pyright: ignore[reportPrivateUsage]


def lowered_instruction_id(block_id: str) -> InstructionId:
    """The id of the block a capability below `'operator'` authority states its instructions as.

    `capability:<id>` for a capability with an `id`, and `capability::<snake_class_name>` for one without, which renders
    and loads back as the same id.
    """
    if block_id.startswith(':'):
        return InstructionId(CapabilityInstructionSource(''), name=block_id[1:])
    return loaded_instruction_id(block_id)


def is_lowered_statement(part: ModelRequestPart | ModelResponsePart) -> TypeGuard[InstructionDeltaPart]:
    """Whether `part` states a block of instructions below `'operator'` authority, which never enters the prefix."""
    return isinstance(part, InstructionDeltaPart) and part.authority != 'operator' and part.id is not None


_CATALOG_INSTRUCTION_ID = InstructionId(CapabilityInstructionSource(DEFERRED_CAPABILITY_CATALOG_ID))


def named_capability_id(instruction_id: InstructionId | None) -> str | None:
    """The capability whose text the lowered block `instruction_id` states, if it names one.

    A capability's own block, `capability:<id>`, and its entry in the deferred capability catalog, stated as data while
    it's lowered, both name it. A catalog entry keyed by a hash of the id, a block of a capability without an `id` and
    a tool gate's catalog name none.
    """
    capability_id = _lowered_capability_id(instruction_id)
    return capability_id if capability_id and not capability_id.startswith(':') else None


def statement_capability_id(part: InstructionDeltaPart) -> str | None:
    """The capability whose text the lowered statement `part` states, if it names one.

    What `named_capability_id` says, and for a deferred capability's catalog entry keyed by a hash of its id, such as an
    MCP server's `@scope/server`, the capability the entry's text names (see `hashed_catalog_entry_capability_id`).
    """
    if (capability_id := named_capability_id(part.id)) is not None:
        return capability_id
    id_text = str(part.id) if part.id is not None else ''
    if part.content is None or not id_text.startswith('capability:'):
        return None
    return hashed_catalog_entry_capability_id(id_text.removeprefix('capability:'), part.content)


def lowered_capability_ids(block_ids: Iterable[str]) -> set[str]:
    """The capabilities the blocks below `'operator'` authority, by the id `lowered_instruction_id` takes, name."""
    return {
        capability_id
        for block_id in block_ids
        if (capability_id := named_capability_id(lowered_instruction_id(block_id))) is not None
    }


LoweredCapabilities = Mapping[str, Collection[ToolsetInstructionSource]]
"""The capabilities below `'operator'` authority, by id, each with the sources of the toolsets it owns.

A toolset's instructions are keyed by the toolset's own `id`, `toolset:<id>`, which needn't be its capability's.
"""


def _carried_at_operator(values: Mapping[InstructionId, str | None], capabilities: LoweredCapabilities) -> set[str]:
    """The capabilities in `capabilities` whose text one of the prefix's append-mode blocks, `values`, carries.

    One of the capability's own blocks, one of its toolsets', or its entry in the deferred capability catalog. These
    blocks are the operator's: a block below it never enters the prefix.
    """
    owners = {source: capability_id for capability_id, sources in capabilities.items() for source in sources}
    carried: set[str] = set()
    for instruction_id, text in values.items():
        if text is None:
            continue
        source = instruction_id.source
        if instruction_id == _CATALOG_INSTRUCTION_ID:
            carried.update(capability_id for capability_id in capabilities if catalog_lists(text, capability_id))
        elif isinstance(source, CapabilityInstructionSource) and source.id in capabilities:
            carried.add(source.id)
        elif isinstance(source, ToolsetInstructionSource) and source in owners:
            carried.add(owners[source])
    return carried


def lowered_from_operator(
    recorded: Mapping[InstructionId, str | None],
    current: Mapping[InstructionId, str | None],
    lowered: LoweredCapabilities,
) -> set[str]:
    """The capabilities in `lowered`, now below `'operator'`, whose text the window's blocks carried and no longer do.

    `recorded` are the append-mode blocks as the window last sent them, and `current` as the request has them. Each of
    these capabilities had its authority lowered, and its text, which the prefix carried in the operator's voice, is
    now stated as data: `update_instruction_history` opens a new window for it, so the earlier text isn't sent again.
    """
    return _carried_at_operator(recorded, lowered) - _carried_at_operator(current, lowered)


def superseded_at(messages: Sequence[ModelMessage], index: int) -> set[str]:
    """The capabilities whose operator text the instruction window opened at `messages[index]` left out, lowered.

    Each one's statement below `'operator'`, after the request's baseline, replaces text the window before carried in
    the operator's voice (see `lowered_from_operator`), so it's rendered with a note saying so. History alone decides
    it, so every later request, and a restart, renders it the same. The window is the request's first baseline's: a
    request resumed in a window with no blocks records another empty baseline after the statements. A compaction in
    the request supersedes nothing: it already took the earlier text out.

    History doesn't say which capability owns a toolset's block, `toolset:<id>`: the block is the capability's when
    its statement holds the text the window before sent for it, as a lowered capability's block holds its toolsets'.
    A toolset whose text changes in the request that lowers its capability isn't recognized as the capability's: the
    window still leaves out its earlier text, but the capability's statement goes without the note unless its own
    block was carried too.
    """
    message = messages[index]
    boundary = next((position for position, part in enumerate(message.parts) if is_window_boundary(part)), -1)
    if boundary < 0 or any(isinstance(part, CompactionPart) for part in message.parts):
        return set()
    baseline = message.parts[boundary]
    assert isinstance(baseline, InstructionBaselinePart)
    stated: dict[str, list[str]] = {}
    for part in message.parts[boundary + 1 :]:
        if (
            is_lowered_statement(part)
            and part.content is not None
            and (capability_id := statement_capability_id(part)) is not None
        ):
            stated.setdefault(capability_id, []).append(part.content)
    if not stated:
        return set()
    earlier = [*messages[:index], replace(message, parts=message.parts[:boundary])]
    if (window := instruction_window(earlier)) is None:
        return set()
    recorded = _recorded_instruction_values(earlier, window) or {}
    lowered = {capability_id: _toolsets_stated(recorded, contents) for capability_id, contents in stated.items()}
    return lowered_from_operator(recorded, InstructionValues.at(baseline).values, lowered)


def _toolsets_stated(
    recorded: Mapping[InstructionId, str | None], contents: Sequence[str]
) -> set[ToolsetInstructionSource]:
    """The toolsets whose block, as `recorded` has it, a lowered capability's statements, `contents`, hold."""
    return {
        instruction_id.source
        for instruction_id, text in recorded.items()
        if isinstance(instruction_id.source, ToolsetInstructionSource)
        and text
        and any(text in content for content in contents)
    }


def update_lowered_instruction_history(
    messages: Sequence[ModelMessage],
    parts: Sequence[InstructionPart],
    authorities: Mapping[str, Authority],
    targets: Sequence[ModelRequest],
    *,
    loaded: Collection[str] = (),
) -> None:
    """Record changes to the instructions of capabilities below `'operator'` authority on `targets`.

    `authorities` are those capabilities, by the id their block is keyed beneath, and `parts` the instruction parts
    this request resolved, after the `before_model_request` hooks; parts of other blocks are ignored. A block whose
    joined text or authority differs from what the model last received is stated again, at the authority it has now,
    and one in history that resolved to nothing, or whose capability is no longer lowered or configured, is withdrawn.
    A block a load in history owns, `loaded`, is left to `update_loaded_instruction_history`, which records it at its
    capability's authority too.
    """
    owned: dict[str, Authority] = {
        capability_id: authority for capability_id, authority in authorities.items() if capability_id not in loaded
    }
    current: dict[InstructionId, tuple[str, Authority]] = {
        lowered_instruction_id(capability_id): (text, owned[capability_id])
        for capability_id, text in _loaded_texts(
            [part for part in parts if loaded_part_capability_id(part) in owned]
        ).items()
        if text is not None
    }
    recorded = {
        instruction_id: statement
        for instruction_id, statement in LoweredInstructions.of(messages).fold.statements.items()
        if _loaded_block_capability_id(instruction_id) not in loaded
    }
    changes = [
        InstructionDeltaPart(
            id=instruction_id, content=content, source=_delta_source_for_authority(instruction_id, authority)
        )
        for instruction_id, (content, authority) in current.items()
        if _state.differs(recorded.get(instruction_id), content, authority)
    ]
    changes.extend(
        InstructionDeltaPart(
            id=instruction_id, content=None, source=_delta_source_for_authority(instruction_id, statement.authority)
        )
        for instruction_id, statement in recorded.items()
        if instruction_id not in current
    )
    _state.record_on(targets, changes)


def _recorded_instruction_values(
    messages: Sequence[ModelMessage], baseline: InstructionBaselinePart
) -> dict[InstructionId, str | None] | None:
    """Each append-mode block's value as the model last received it in `baseline`'s window.

    `None` if the window has a change this version can't address, written by a newer one.
    """
    values = InstructionValues.at(baseline)
    loaded = LoadedInstructionValues()
    in_window = False
    # A baseline opens after the latest compaction, which ends the window before it.
    for _, part in loaded_window_parts(messages):
        if part is baseline:
            in_window = True
            loaded.observe(part)
        elif loaded.tracks(part):
            # A loaded capability's block is delivered through history, not the prefix: its changes are no part of
            # this window, and leaving it out of `current` is no withdrawal.
            loaded.apply(part)
        elif in_window and isinstance(part, InstructionDeltaPart) and part.authority == 'operator':
            # A block below operator authority is delivered through history, never the prefix (`LoweredInstructions`).
            if part.id is None:
                return None
            values.apply(part)
        else:
            loaded.observe(part)
    return values.values


def continues_window(
    baseline: InstructionBaselinePart, current: Sequence[InstructionPart], *, rewrites_outside_prefix: bool = False
) -> bool:
    """Whether `current` can be sent with `baseline`'s prefix, appending changes to its append-mode blocks.

    Rewrite-mode blocks are sent as they are, so they must be unchanged, in the same order, per the baseline's
    digests; a block whose policy changed is one of them. An append-mode block whose id didn't survive
    deserialization (a source namespace this version doesn't know) can't be tagged, so it can't anchor a
    window either.

    With `rewrites_outside_prefix`, the model reads the dynamic rewrite-mode blocks outside the cached prefix, so
    they may change, appear or disappear. The literal ones must still be unchanged, and a change of policy still
    ends the window.
    """
    if any(isinstance(block, InstructionPart) and block.id is None for block in baseline.instructions):
        return False
    digests = [block for block in baseline.instructions if isinstance(block, InstructionDigest)]
    rewritten = [part for part in current if part.on_change != 'append']
    if not rewrites_outside_prefix:
        return _digests_match(digests, rewritten)
    return not _policy_changed(baseline, current) and _digests_match(
        [digest for digest in digests if not digest.dynamic], [part for part in rewritten if not part.dynamic]
    )


def _policy_changed(baseline: InstructionBaselinePart, current: Sequence[InstructionPart]) -> bool:
    """Whether a block `baseline` records now has the other `on_change` policy."""
    appends: dict[InstructionId | None, bool] = {
        block.id: isinstance(block, InstructionPart) for block in baseline.instructions if block.id is not None
    }
    return any(appends.get(part.id, part.on_change == 'append') != (part.on_change == 'append') for part in current)


def update_instruction_history(
    messages: Sequence[ModelMessage],
    instructions: list[InstructionPart] | None,
    targets: Sequence[ModelRequest],
    *,
    removed: Collection[InstructionId] = (),
    rewrites_outside_prefix: bool = False,
    lowered: LoweredCapabilities | None = None,
) -> list[InstructionPart] | None:
    """Preserve the instruction prefix and append changed instruction blocks to the outgoing request.

    Run after history processing: only a baseline that survived processing can anchor the prefix. While
    the rewrite-mode blocks stay the same, every request is sent the prefix its window opened with, and
    each append-mode block's changes are recorded on `targets` as
    [`InstructionDeltaPart`][pydantic_ai.messages.InstructionDeltaPart]s. When the prefix has to change
    anyway, the request opens a new window with the current values, which costs no more cache than the
    change itself. `targets` are the requests that both this request and the persisted history carry.

    With `rewrites_outside_prefix`, for a model that reads the dynamic rewrite-mode blocks outside the cached
    prefix, a change to one of them doesn't move the prefix, so the window continues.

    `removed` are the ids of the blocks taken out of the instructions rather than withdrawn, as
    `resolve_sourced_instructions_and_removals` returns them: the model reads what a fresh run would send it rather
    than the block's earlier text and a withdrawal. `ModelInstructions` removes its block for a model it has no text
    for. A block that's left out without being removed is withdrawn instead.

    `lowered` are the capabilities below `'operator'` authority, by id, with the toolsets they own. One whose text the
    window's blocks carry in the operator's voice, its own block, a toolset's or its catalog entry, had its authority
    lowered: the request opens a new window
    without that text, so it's never sent again, and its statement as data replaces it (see `superseded_at`). A raised
    authority needs nothing of the kind: its text is appended as any change is.
    """
    normalized = _normalize_append_parts(instructions or [])
    baseline = instruction_window(messages)

    recorded = _recorded_instruction_values(messages, baseline) if baseline is not None else None
    if instructions is None:
        # Unset parts preserve the recorded request text and end the window, so its old changes stop applying. A
        # window with no blocks and no changes has nothing to end.
        if baseline is not None and (baseline.instructions or recorded != {}):
            _record_baseline(targets, [])
        return None
    loaded = LoadedInstructionValues.of(messages).values
    if (
        baseline is not None
        and recorded is not None
        and _stays_in_window(
            baseline,
            normalized,
            loaded,
            removed=removed,
            recorded=recorded,
            rewrites_outside_prefix=rewrites_outside_prefix,
            lowered=lowered,
        )
    ):
        _record_window_changes(targets, recorded, normalized)
    elif any(part.on_change == 'append' for part in normalized):
        baseline = _open_window(targets, normalized, loaded)
    else:
        if baseline is not None:
            # Nothing appends any more, so only end the window its blocks' old changes belong to.
            _record_baseline(targets, [])
        return normalized

    # Parts keep only their content: each model renders the append-mode ones in `Model.prepare_request`.
    prefix = window_prefix(baseline, normalized)
    for target in targets:
        target.instructions = InstructionPart.join(prefix)
    return prefix


def _stays_in_window(
    baseline: InstructionBaselinePart,
    normalized: Sequence[InstructionPart],
    loaded: Mapping[str, str | None],
    *,
    removed: Collection[InstructionId],
    recorded: Mapping[InstructionId, str | None],
    rewrites_outside_prefix: bool,
    lowered: LoweredCapabilities | None,
) -> bool:
    """Whether the request can be sent with `baseline`'s prefix, as `continues_window` decides.

    A removed block the model still reads, per `recorded`, opens a window without it rather than being withdrawn, and
    so does text of a capability whose authority was lowered (see `lowered_from_operator`).

    A block a loaded capability holds that the prefix now carries, because the capability is eager, changes owner
    at a new window's baseline, so its changes from then on are the prefix's.
    """
    present = {part.id for part in normalized}
    if any(recorded.get(block_id) is not None for block_id in removed if block_id not in present):
        return False
    if lowered and lowered_from_operator(recorded, _append_values(normalized), lowered):
        return False
    takes_over = any(
        part.on_change == 'append' and _loaded_block_capability_id(part.id) in loaded for part in normalized
    )
    return not takes_over and continues_window(baseline, normalized, rewrites_outside_prefix=rewrites_outside_prefix)


def _open_window(
    targets: Sequence[ModelRequest], normalized: list[InstructionPart], loaded: Mapping[str, str | None]
) -> InstructionBaselinePart:
    """Open a window with the current values at this request."""
    baseline = _record_baseline(targets, normalized)
    # A block that was a loaded capability's is now the prefix's. The capability's statements in history come
    # after the prefix, so the block is stated once more after them, where it supersedes them.
    takeovers = [
        InstructionDeltaPart(id=part.id, content=part.content or None)
        for part in baseline.instructions
        if isinstance(part, InstructionPart) and _loaded_block_capability_id(part.id) in loaded
    ]
    if takeovers:
        for target in targets:
            target.parts = [*target.parts, *takeovers]
    return baseline


def _record_window_changes(
    targets: Sequence[ModelRequest], recorded: Mapping[InstructionId, str | None], normalized: list[InstructionPart]
) -> None:
    """Record each append-mode block whose value differs from `recorded`, the one its window last sent."""
    current = _append_values(normalized)
    changes = [
        _instruction_change(instruction_id, recorded.get(instruction_id), current.get(instruction_id))
        for instruction_id in dict.fromkeys([*recorded, *current])
        if recorded.get(instruction_id) != current.get(instruction_id)
    ]
    if changes:
        for target in targets:
            target.parts = [*target.parts, *changes]


def _append_values(normalized: Sequence[InstructionPart]) -> dict[InstructionId, str | None]:
    """Each append-mode block's current value, by id."""
    return {part.id: part.content or None for part in normalized if part.on_change == 'append' and part.id}


def recorded_prefix(
    baseline: InstructionBaselinePart, instructions: str, *, rewrites_outside_prefix: bool = False
) -> list[InstructionPart] | None:
    """The instruction parts a request in `baseline`'s window was sent, rebuilt from its recorded `instructions`.

    The joined text is split into the baseline's blocks at the blank lines that join them: an append-mode block
    must match its recorded content, and a rewrite-mode block must match its digest's hash, so the parts are
    exactly the ones the request was sent. `None` if the text isn't made of the baseline's blocks.

    With `rewrites_outside_prefix`, a request whose dynamic rewrite-mode blocks changed within the window sent them
    after the other blocks (see `window_prefix`), so the text after those is one dynamic part.
    """
    blocks = [block for block in baseline.instructions if not isinstance(block, InstructionPart) or block.content]
    parts = _split_recorded_prefix(blocks, instructions, 0, 0)
    if parts is not None or not rewrites_outside_prefix:
        return parts
    kept = [block for block in blocks if isinstance(block, InstructionPart) or not block.dynamic]
    return _split_recorded_prefix(kept, instructions, 0, 0, dynamic_tail=True)


def _split_recorded_prefix(
    blocks: Sequence[InstructionPart | InstructionDigest],
    instructions: str,
    start: int,
    index: int,
    *,
    dynamic_tail: bool = False,
) -> list[InstructionPart] | None:
    """Split `instructions[start:]` into `blocks[index:]`, as `recorded_prefix` describes.

    With `dynamic_tail`, text after the last block is returned as one dynamic part.
    """
    if index == len(blocks):
        if start == len(instructions):
            return []
        return [InstructionPart(content=instructions[start:], dynamic=True)] if dynamic_tail else None
    block = blocks[index]
    last = index == len(blocks) - 1
    for end in _recorded_block_ends(block, instructions, start):
        if not _can_end_recorded_block(instructions, end, last=last, dynamic_tail=dynamic_tail):
            continue
        if (part := _recorded_block_part(block, instructions[start:end])) is None:
            continue
        rest = _split_recorded_prefix(
            blocks, instructions, end if end == len(instructions) else end + 2, index + 1, dynamic_tail=dynamic_tail
        )
        if rest is not None:
            return [part, *rest]
    return None


def _can_end_recorded_block(instructions: str, end: int, *, last: bool, dynamic_tail: bool) -> bool:
    """Whether a block can end at `end`.

    Blocks are joined with a blank line, and the last one ends the text unless a dynamic tail follows it.
    """
    if end == len(instructions):
        return last
    return instructions.startswith('\n\n', end) and (dynamic_tail or not last)


def _recorded_block_part(block: InstructionPart | InstructionDigest, text: str) -> InstructionPart | None:
    """The part `block` records for `text`, or `None` if `text` doesn't match its digest."""
    if isinstance(block, InstructionPart):
        return block
    if _state.text_hash(text) != block.content_hash:
        return None
    return InstructionPart(content=text, id=block.id, dynamic=block.dynamic)


def _recorded_block_ends(block: InstructionPart | InstructionDigest, instructions: str, start: int) -> Sequence[int]:
    """Where `block` can end if it starts at `start`: right after its content, or anywhere for a digest."""
    if isinstance(block, InstructionPart):
        return [start + len(block.content)] if instructions.startswith(block.content, start) else []
    return range(start, len(instructions) + 1)


def _record_baseline(targets: Sequence[ModelRequest], instructions: list[InstructionPart]) -> InstructionBaselinePart:
    """Open a window at this request, or close the current one when `instructions` is empty."""
    baseline = InstructionBaselinePart(
        instructions=[
            replace(part) if part.on_change == 'append' else InstructionDigest.of(part) for part in instructions
        ]
    )
    for target in targets:
        target.parts = [*target.parts, baseline]
    return baseline


def _instruction_change(
    instruction_id: InstructionId, previous: str | None, content: str | None, *, authority: Authority = 'operator'
) -> InstructionDeltaPart:
    """Record a block's change, with the hash of the text it replaces so a model can send it as a diff.

    A change below `'operator'` is rendered as framed data, never as a diff, so it records no hash.
    """
    if authority != 'operator':
        return InstructionDeltaPart(
            id=instruction_id, content=content, source=_delta_source_for_authority(instruction_id, authority)
        )
    base_hash = _state.text_hash(previous) if previous is not None and content is not None else None
    return InstructionDeltaPart(id=instruction_id, content=content, base_hash=base_hash)


# Realtime sessions. A session can't rewrite the instructions it was opened with, so every change is delivered as an
# append: its window opens at connect with the prefix below, and each later change is recorded on a request of the
# session's own. All of a session's instruction state is derived here, from that prefix and the session's history.


def session_instruction_parts(
    parts: Sequence[InstructionPart], loaded: Sequence[InstructionPart] = ()
) -> list[InstructionPart]:
    """The instruction parts a realtime session is opened with, every block that can change appending its changes.

    A dynamic block with an id of its own becomes an append-mode block, sent tagged as the append-mode prefix of a
    standard run is, so a later change can name it. A block that can't be addressed, because it has no id or shares
    it, is sent as it is, and an author's `on_change='append'` on one is dropped, as in a standard run. Empty parts
    are left out.

    `loaded` are the parts of the deferred capabilities a seeded history loaded, which a standard run states after
    their load returns: each capability's are joined into its block, `capability:<id>`, after the rest.
    """
    parts = [part for part in parts if part.content.strip()]
    counts = Counter(part.id for part in parts)
    session_parts = InstructionPart.sorted(
        [
            replace(part, content=part.content.strip(), on_change='append')
            if part.id is not None and counts[part.id] == 1 and (part.dynamic or part.on_change == 'append')
            else replace(part, on_change='rewrite')
            for part in parts
        ]
    )
    session_parts.extend(
        InstructionPart(content=content, id=loaded_instruction_id(capability_id), dynamic=True, on_change='append')
        for capability_id, content in _loaded_texts(loaded).items()
        if content
    )
    return session_parts


@dataclass
class SessionInstructionUpdate:
    """What changed in a realtime session's instructions since the model last received them."""

    parts: list[ModelRequestPart]
    """The parts to record on the request that delivers the changes: the session's instruction window, if this is its
    first change, then an [`InstructionDeltaPart`][pydantic_ai.messages.InstructionDeltaPart] per changed block."""

    unaddressable_changed: bool
    """Whether a block that can't be addressed changed too, which no change can say it replaces."""


def session_instruction_update(
    prefix: Sequence[InstructionPart],
    session_messages: Sequence[ModelMessage],
    current: Sequence[InstructionPart],
) -> SessionInstructionUpdate:
    """The changes to deliver to a realtime session whose instructions now resolve to `current`.

    `prefix` is what [`session_instruction_parts`][pydantic_ai._instructions.session_instruction_parts] resolved at
    connect, and `session_messages` the messages the session recorded since, whose changes are folded onto it. The
    session's first change opens its window with an
    [`InstructionBaselinePart`][pydantic_ai.messages.InstructionBaselinePart] recording `prefix`, so a standard run
    continuing the conversation knows which changes are superseded by its own prefix. A loaded capability's block is
    left out of it, as a standard run delivers those through history rather than its prefix.
    """
    values: dict[InstructionId, str | None] = {
        part.id: part.content for part in prefix if part.on_change == 'append' and part.id is not None
    }
    parts = [part for message in session_messages for part in message.parts]
    for part in parts:
        if isinstance(part, InstructionDeltaPart) and part.id is not None:
            values[part.id] = part.content
    now: dict[InstructionId, str | None] = {
        part.id: part.content for part in current if part.on_change == 'append' and part.id is not None
    }
    changes: list[ModelRequestPart] = [
        _instruction_change(instruction_id, values.get(instruction_id), now.get(instruction_id))
        for instruction_id in dict.fromkeys([*values, *now])
        if values.get(instruction_id) != now.get(instruction_id)
    ]
    if changes and not any(isinstance(part, InstructionBaselinePart) for part in parts):
        baseline = InstructionBaselinePart(
            instructions=[
                replace(part) if part.on_change == 'append' else InstructionDigest.of(part)
                for part in prefix
                if not is_loaded_block(part.id)
            ]
        )
        changes.insert(0, baseline)
    rewritten = [part.content for part in prefix if part.on_change != 'append']
    return SessionInstructionUpdate(
        parts=changes,
        unaddressable_changed=rewritten != [part.content for part in current if part.on_change != 'append'],
    )
