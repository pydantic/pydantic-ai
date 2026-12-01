"""Instructions of a plugin that joined the conversation late, delivered as changes appended to it.

A plugin loaded mid-conversation adds instruction blocks the earlier requests were sent without. Bound as
they are, core rewrites the instructions, which moves the cached prompt prefix. Wrapped in
`AppendedInstructions`, each block is an addressable `on_change='append'` block, so core keeps the earlier
requests' instructions as the prefix and appends the new block where it first applies. Core can only append
into an instruction window the first request opened, which takes an append-mode block: `AppendAnchor` is that
block.
"""

from dataclasses import dataclass, field, replace

from pydantic_ai._instructions import SourcedInstruction
from pydantic_ai.capabilities import AbstractCapability, WrapperCapability
from pydantic_ai.messages import CapabilityInstructionSource, InstructionId, InstructionPart
from pydantic_ai_pax.plugins import DepsT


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
            id=sourced.id or InstructionId(CapabilityInstructionSource(self.key), name=sourced.name or str(index)),
            dynamic=True,
            on_change='append',
        )


@dataclass
class AppendAnchor(AbstractCapability[DepsT]):
    """An empty append-mode block, so the first request opens the window later plugins' blocks append into.

    It adds no text to the instructions, only the window a plugin loaded after the first request needs.
    """

    def __post_init__(self) -> None:
        self.id = self.id or 'pax_plugins'

    def get_instructions(self) -> InstructionPart:
        return InstructionPart('', name='anchor', dynamic=True, on_change='append')
