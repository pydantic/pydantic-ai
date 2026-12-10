"""`WriteDiffs` keeps each announced write's diff keyed by call id and `Session` stamps it onto the saved history at turn-save time, so a reloaded web transcript shows the same diff as the live card without the diff ever travelling on the tool result other capabilities and instrumentation observe, and without sending it to the model."""

from dataclasses import dataclass, field

from typing_extensions import TypeIs

from pydantic_ai import RunContext
from pydantic_ai.capabilities import AbstractCapability, CapabilityOrdering
from pydantic_ai.messages import AgentStreamEvent, ModelMessage, ModelRequest, ToolReturnPart
from pydantic_ai.tools import AgentDepsT
from pydantic_ai_harness.file_system import FileChangeRequestedEvent

WRITE_DIFF = 'pax_write_diff'
"""`ToolReturnPart.metadata` key holding a write's `{'path', 'diff', 'truncated'}` for transcript reloads."""


def _is_dict(value: object) -> TypeIs[dict[object, object]]:
    return isinstance(value, dict)


def saved_write_diff(metadata: object) -> tuple[str, str, bool] | None:
    """Read `(path, diff, truncated)` persisted by `WriteDiffs` from `ToolReturnPart.metadata`."""
    if not _is_dict(metadata):
        return None
    saved = metadata.get(WRITE_DIFF)
    if not _is_dict(saved):
        return None
    path = saved.get('path')
    diff = saved.get('diff')
    truncated = saved.get('truncated', False)
    if not isinstance(path, str) or not isinstance(diff, str) or not isinstance(truncated, bool):
        return None
    return path, diff, truncated


@dataclass
class WriteDiffs(AbstractCapability[AgentDepsT]):
    """Record each announced `write_file` diff by call id for `Session` to stamp on its saved history.

    `FileSystem` announces a write's diff in `FileChangeRequestedEvent` (size-bounded with `truncated`)
    before writing, then discards the previous file content. Stamping that diff on the return part's
    metadata when `Session` saves the turn lets a reloaded web transcript show the same diff as the
    live card, without the diff ever travelling on the tool result that other capabilities and
    instrumentation observe, and without sending it to the model.
    """

    _writes: dict[str, FileChangeRequestedEvent] = field(
        default_factory=dict[str, FileChangeRequestedEvent], init=False, repr=False
    )
    """Announced writes not yet resolved at save time, keyed by `tool_call_id`."""

    def get_ordering(self) -> CapabilityOrdering:
        return CapabilityOrdering(position='outermost')

    async def on_event(self, ctx: RunContext[AgentDepsT], *, event: AgentStreamEvent) -> None:
        if (
            isinstance(event, FileChangeRequestedEvent)
            and event.operation == 'write'
            and event.tool_call_id is not None
        ):
            self._writes[event.tool_call_id] = event

    def stamp(self, messages: list[ModelMessage]) -> None:
        """Persist each committed write's recorded diff in its return part's metadata, in place.

        A write a later listener cancelled still returns the refusal as a normal success, so `cancelled` is only settled once every listener has run and is checked here. Entries whose call never reaches `messages` (a retry, or a turn ended without a result) are dropped, so cancelled or failed writes never gain a diff.
        """
        if not self._writes:
            return
        present: set[str] = set()
        for message in messages:
            if not isinstance(message, ModelRequest):
                continue
            for part in message.parts:
                if not isinstance(part, ToolReturnPart) or part.tool_call_id not in self._writes:
                    continue
                present.add(part.tool_call_id)
                self._stamp_part(part)
        for tool_call_id in set(self._writes) - present:
            self._writes.pop(tool_call_id, None)

    def _stamp_part(self, part: ToolReturnPart) -> None:
        request = self._writes.pop(part.tool_call_id)
        if part.outcome != 'success' or request.cancelled:
            return
        saved: dict[str, str | bool] = {'path': request.path, 'diff': request.diff, 'truncated': request.truncated}
        existing: object = part.metadata
        if existing is None:
            part.metadata = {WRITE_DIFF: saved}
        elif _is_dict(existing):
            part.metadata = {**existing, WRITE_DIFF: saved}
