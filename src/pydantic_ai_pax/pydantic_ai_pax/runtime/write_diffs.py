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

    _writes: dict[str, dict[str, str | bool]] = field(
        default_factory=dict[str, dict[str, str | bool]], init=False, repr=False
    )
    """Calls not yet stamped when the turn is saved, keyed by `tool_call_id`."""

    def get_ordering(self) -> CapabilityOrdering:
        return CapabilityOrdering(position='outermost')

    async def on_event(self, ctx: RunContext[AgentDepsT], *, event: AgentStreamEvent) -> None:
        if (
            isinstance(event, FileChangeRequestedEvent)
            and event.operation == 'write'
            and event.tool_call_id is not None
            and not event.cancelled
        ):
            self._writes[event.tool_call_id] = {
                'path': event.path,
                'diff': event.diff,
                'truncated': event.truncated,
            }

    def stamp(self, messages: list[ModelMessage]) -> list[ModelMessage]:
        """Persist each successful write's recorded diff in its return part's metadata, in place.

        Successful calls the turn never saved (a failed save, then a resume from elsewhere) keep
        their entry for a later save; anything else is dropped, so a cancelled or failed write
        never gains a diff.
        """
        if not self._writes:
            return messages
        stamped: set[str] = set()
        for message in messages:
            if not isinstance(message, ModelRequest):
                continue
            for part in message.parts:
                if not isinstance(part, ToolReturnPart) or part.tool_call_id not in self._writes:
                    continue
                stamped.add(part.tool_call_id)
                self._stamp_part(part)
        for tool_call_id in stamped:
            self._writes.pop(tool_call_id, None)
        return messages

    def _stamp_part(self, part: ToolReturnPart) -> None:
        if part.outcome != 'success':
            return
        existing: object = part.metadata
        if existing is None:
            part.metadata = {WRITE_DIFF: self._writes[part.tool_call_id]}
        elif _is_dict(existing):
            part.metadata = {**existing, WRITE_DIFF: self._writes[part.tool_call_id]}
