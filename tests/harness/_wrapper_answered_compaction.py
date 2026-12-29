"""`compact_context` calls where an inner capability answers the call `first` itself, for any durable engine."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

from pydantic_ai import RunContext
from pydantic_ai.capabilities import (
    AbstractCapability,
    CompactionRequest,
    CompactionResult,
    ValidatedToolArgs,
    WrapToolExecuteHandler,
)
from pydantic_ai.messages import (
    CompactionPart,
    ModelMessage,
    ModelRequest,
    ModelResponse,
    TextPart,
    ToolCallPart,
    ToolReturnPart,
)
from pydantic_ai.models.function import AgentInfo, FunctionModel
from pydantic_ai.tools import ToolDefinition
from pydantic_ai_harness.compaction import CompactOnRequest

SCHEDULED = 'Compaction scheduled: older history will be compacted before your next turn.'


@dataclass
class _Compactor(AbstractCapability[None]):
    focuses: list[str | None] = field(default_factory=list[str | None])

    async def compact_history(self, ctx: RunContext[None], request: CompactionRequest) -> CompactionResult:
        self.focuses.append(request.focus)
        part = CompactionPart(content='summary')
        return CompactionResult(
            messages=[ModelRequest(parts=[part]), *request.messages[-2:]], part=part, handler='drop', kept_from=1
        )


@dataclass
class _AnswersFirstCall(AbstractCapability[None]):
    async def wrap_tool_execute(
        self,
        ctx: RunContext[None],
        *,
        call: ToolCallPart,
        tool_def: ToolDefinition,
        args: ValidatedToolArgs,
        handler: WrapToolExecuteHandler,
    ) -> Any:
        if call.tool_call_id == 'first':
            return 'cached'
        return await handler(args)


class WrapperAnsweredCompaction:
    """One response calling `compact_context` once per ID, and what the run compacted and the model then saw."""

    def __init__(self, call_ids: Sequence[str], *, max_per_run: int | None) -> None:
        self._call_ids = call_ids
        self._compactor = _Compactor()
        self.compacted = self._compactor.focuses
        """The focus of each compaction."""
        self.returns: dict[str, str] = {}
        """The `compact_context` returns the model saw, by call ID."""
        self.model = FunctionModel(self._respond)
        self.capabilities: list[AbstractCapability[None]] = [
            self._compactor,
            CompactOnRequest[None](max_per_run=max_per_run),
            _AnswersFirstCall(),
        ]

    def _respond(self, messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        returns = {
            part.tool_call_id: str(part.content)
            for message in messages
            for part in message.parts
            if isinstance(part, ToolReturnPart)
        }
        if returns:
            self.returns.update(returns)
            return ModelResponse(parts=[TextPart('done')])
        return ModelResponse(
            parts=[
                ToolCallPart('compact_context', {'focus': call_id}, tool_call_id=call_id) for call_id in self._call_ids
            ]
        )
