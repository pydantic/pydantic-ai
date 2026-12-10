"""Persist each successful `write_file` call's unified diff in its return metadata for web reloads."""

from dataclasses import dataclass, field, replace

from typing_extensions import TypeIs

from pydantic_ai import RunContext
from pydantic_ai.capabilities import (
    AbstractCapability,
    CapabilityOrdering,
    Instrumentation,
    ValidatedToolArgs,
    WrapToolExecuteHandler,
)
from pydantic_ai.messages import AgentStreamEvent, ToolCallPart, ToolReturn
from pydantic_ai.tools import AgentDepsT, ToolDefinition
from pydantic_ai_harness.file_system import FileChangeRequestedEvent

WRITE_DIFF = 'pax_write_diff'
"""`ToolReturnPart.metadata` key holding a write's `{'path', 'diff', 'truncated'}` for transcript reloads."""


def _is_dict(value: object) -> TypeIs[dict[object, object]]:
    return isinstance(value, dict)


def _is_tool_return(value: object) -> TypeIs[ToolReturn[object]]:
    return isinstance(value, ToolReturn)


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
    """Keep each successful file write's proposed diff on its `ToolReturn` metadata.

    `FileSystem` announces a write's diff in `FileChangeRequestedEvent` (size-bounded with `truncated`)
    before writing, then discards the previous file content. Recording that diff on the return part's
    metadata lets a reloaded web transcript show the same diff as the live card without sending it to
    the model.
    """

    _writes: dict[str, FileChangeRequestedEvent] = field(
        default_factory=dict[str, FileChangeRequestedEvent], init=False, repr=False
    )

    def get_ordering(self) -> CapabilityOrdering:
        return CapabilityOrdering(position='outermost', wraps=(Instrumentation,))

    async def for_run(self, ctx: RunContext[AgentDepsT]) -> 'WriteDiffs[AgentDepsT]':
        return WriteDiffs()

    async def on_event(self, ctx: RunContext[AgentDepsT], *, event: AgentStreamEvent) -> None:
        if (
            isinstance(event, FileChangeRequestedEvent)
            and event.operation == 'write'
            and event.tool_call_id is not None
        ):
            self._writes[event.tool_call_id] = event

    async def after_tool_execute(
        self,
        ctx: RunContext[AgentDepsT],
        *,
        call: ToolCallPart,
        tool_def: ToolDefinition,
        args: ValidatedToolArgs,
        result: object,
    ) -> object:
        """Attach the recorded diff to a successful write's result, after every other `after_tool_execute` hook has seen the raw result."""
        request = self._writes.pop(call.tool_call_id, None)
        if request is None or request.cancelled:
            return result
        saved: dict[str, str | bool] = {'path': request.path, 'diff': request.diff, 'truncated': request.truncated}
        if _is_tool_return(result):
            existing: object = result.metadata
            if existing is None:
                return replace(result, metadata={WRITE_DIFF: saved})
            if _is_dict(existing):
                return replace(result, metadata={**existing, WRITE_DIFF: saved})
            return result
        return ToolReturn(return_value=result, metadata={WRITE_DIFF: saved})

    async def on_tool_execute_error(
        self,
        ctx: RunContext[AgentDepsT],
        *,
        call: ToolCallPart,
        tool_def: ToolDefinition,
        args: ValidatedToolArgs,
        error: Exception,
    ) -> object:
        self._writes.pop(call.tool_call_id, None)
        raise error

    async def wrap_tool_execute(
        self,
        ctx: RunContext[AgentDepsT],
        *,
        call: ToolCallPart,
        tool_def: ToolDefinition,
        args: ValidatedToolArgs,
        handler: WrapToolExecuteHandler,
    ) -> object:
        """Drop the recorded request if the call exits without `after_tool_execute` or `on_tool_execute_error` (retry, failure, deferral)."""
        try:
            return await handler(args)
        finally:
            self._writes.pop(call.tool_call_id, None)
