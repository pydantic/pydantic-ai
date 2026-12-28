"""Instructions of a plugin that joined the conversation late, delivered as changes appended to it.

A plugin loaded mid-conversation adds instruction blocks the earlier requests were sent
without. Bound as they are, core rewrites the instructions, which moves the cached prompt prefix. Wrapped
in `AppendedInstructions`, each block is an addressable `on_change='append'` block, so core keeps the
earlier requests' instructions as the prefix and appends the new block where it first applies.
"""

import inspect
from dataclasses import dataclass, field, replace
from typing import cast

from typing_extensions import TypeIs

from pydantic_ai.capabilities import (
    AbstractCapability,
    AgentCapability,
    Capability,
    CombinedCapability,
    SourcedInstruction,
    WrapperCapability,
)
from pydantic_ai.messages import CapabilityInstructionSource, InstructionId, InstructionPart
from pydantic_ai_pax.plugins import DepsT
from pydantic_ai_pax.plugins.compatibility import parts

PLAIN = frozenset(
    {'get_toolset', 'get_instructions', 'get_description', 'get_ordering', 'get_serialization_name', 'from_spec'}
)
"""The `AbstractCapability` methods a plain capability may override."""

HOOKS = frozenset(
    name
    for name in dir(AbstractCapability)
    if not name.startswith('_')
    and name not in PLAIN
    and (
        inspect.isfunction(member := inspect.getattr_static(AbstractCapability, name))
        or isinstance(member, (classmethod, property))
    )
)
"""Every other public `AbstractCapability` method, so one core adds counts as a hook until listed in `PLAIN`."""


def is_plain(capability: AgentCapability[DepsT]) -> TypeIs[AbstractCapability[DepsT]]:
    """Whether `capability` only contributes tools and instructions: no `HOOKS` override or event listener in any part.

    A capability function builds its real capability per run, so it isn't plain. A core container counts only for
    what a subclass changes, as does a `Capability`, whose `get_state` only relays its `@capability.state` functions.
    """
    if not isinstance(capability, AbstractCapability):
        return False
    for part in parts(cast('AbstractCapability[DepsT]', capability)):
        base = next(
            (kind for kind in (WrapperCapability, CombinedCapability, Capability) if isinstance(part, kind)),
            AbstractCapability,
        )
        if part.has_on_event or any(
            inspect.getattr_static(type(part), hook) is not inspect.getattr_static(base, hook) for hook in HOOKS
        ):
            return False
    return True


@dataclass
class AppendedInstructions(WrapperCapability[DepsT]):
    """The capability it wraps, whose instruction blocks append their changes instead of rewriting the prompt.

    A block without an id of its own is keyed under `key`, numbered when the capability has several.
    """

    key: str = field(kw_only=True)

    def _collect_instructions(self) -> list[SourcedInstruction[DepsT]]:
        return [self._appending(sourced, index) for index, sourced in enumerate(super()._collect_instructions())]

    def _appending(self, sourced: SourcedInstruction[DepsT], index: int) -> SourcedInstruction[DepsT]:
        # Core takes a literal's policy from the part it builds, and a function's from the recipe.
        instruction = sourced.instruction
        if isinstance(instruction, str):
            instruction = InstructionPart(instruction, dynamic=True, on_change='append')
        elif isinstance(instruction, InstructionPart):
            instruction = replace(instruction, dynamic=True, on_change='append')
        return replace(
            sourced,
            instruction=instruction,
            source=sourced.source or CapabilityInstructionSource(self.key),
            id=sourced.id or InstructionId(CapabilityInstructionSource(self.key), name=sourced.name or str(index)),
            dynamic=True,
            on_change='append',
        )
