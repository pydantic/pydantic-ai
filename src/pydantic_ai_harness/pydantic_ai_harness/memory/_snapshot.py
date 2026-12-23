"""The memory snapshot `Memory` records in the conversation, apart from the capability and its tools."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Final

from pydantic_ai.messages import CompactionSurvival, DataCapabilityPart, ModelSource

MEMORY_SOURCE: Final = ModelSource('agent in an earlier run')
"""Who wrote a memory snapshot: the agent, through its memory tools, in earlier runs: another model's text, with no
authority. Stores don't record which entries a user edited."""


# The slash is inside the optional group so the two `\s*` never compete for one run of spaces.
@dataclass(kw_only=True)
class MemorySnapshotPart(
    DataCapabilityPart[str],
    namespace='memory',
    name='snapshot',
    tag='memory',
    compaction_survival=CompactionSurvival(keep_latest_by=('scope_hash', 'memory_id')),
):
    """A snapshot of stored memory, as `Memory` records it in the conversation at the start of a run.

    Memory is data the agent wrote in earlier runs, so it goes on the user channel in a
    `<pyai:data kind="memory.snapshot">` frame, never in the application's voice, with a note saying who wrote it: the
    agent, or, for a `FileMemoryStore` whose `MEMORY.md` is below `'operator'`
    [authority][pydantic_ai.workspaces.Workspace.authority_of], that file's author. It goes in as stored: text in it
    that looks like a framework frame, or opens or closes `<pyai:data>`, gets a note naming that author, not the
    application. Find snapshots in history by this type.

    The latest snapshot of each scope and capability survives any compaction, a provider's included: Pydantic AI adds
    it again after a compaction that dropped it.
    """

    scope_hash: str
    """A hash of the memory scope the snapshot shows. Never sent to the model."""

    memory_id: str
    """The `id` of the `Memory` capability that recorded it, or `''`. Never sent to the model."""


SNAPSHOT_FRAME_OVERHEAD: Final = MemorySnapshotPart(
    content='\n', source=MEMORY_SOURCE, scope_hash='', memory_id=''
).frame_overhead()
"""The characters a snapshot's frame adds around its multi-line body, as core renders it."""
