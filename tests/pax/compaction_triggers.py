"""Where a compaction trigger Pax builds asks for compaction, observed through a run rather than its type."""

from __future__ import annotations

import warnings
from dataclasses import dataclass, field

from pydantic_ai import Agent, RunContext
from pydantic_ai.capabilities import AbstractCapability, AgentCapability, CompactionRequest, CompactionResult
from pydantic_ai.messages import ModelMessage, ModelResponse, TextPart, ToolCallPart, ToolReturnPart
from pydantic_ai.models.function import AgentInfo, FunctionModel
from pydantic_ai.profiles import ModelProfile
from pydantic_ai.usage import RequestUsage

_MARGIN = 2_000
"""Tokens either side of a limit: the request after the reported usage adds a few of its own."""


@dataclass
class _Asked(AbstractCapability[None]):
    asked: list[str] = field(default_factory=list[str])

    async def compact_history(self, ctx: RunContext[None], request: CompactionRequest) -> CompactionResult | None:
        self.asked.append(request.reason)
        return None


async def compacts_at(trigger: AgentCapability[None], *, input_tokens: int, window: int | None) -> bool:
    """Whether `trigger` asks for compaction once a response reported `input_tokens`, on a model with `window`."""

    def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        if not any(isinstance(part, ToolReturnPart) for message in messages for part in message.parts):
            return ModelResponse(parts=[ToolCallPart('lookup', {})], usage=RequestUsage(input_tokens=input_tokens))
        return ModelResponse(parts=[TextPart('done')])

    recorder = _Asked()
    agent = Agent(
        FunctionModel(respond, profile=ModelProfile(context_window=window)),
        deps_type=type(None),
        capabilities=[recorder, trigger],
    )

    @agent.tool_plain
    def lookup() -> str:
        return 'found'

    with warnings.catch_warnings():
        # A fraction of a window the model doesn't know warns once, and doesn't compact.
        warnings.simplefilter('ignore', UserWarning)
        await agent.run('go')
    return bool(recorder.asked)


async def compacts_past_share(trigger: AgentCapability[None], share: float) -> bool:
    """Whether `trigger` compacts past `share` of the model's window, and of 200k for a model without one.

    That's the threshold Pax builds from a `threshold` setting when no `context_window` is set.
    """
    sides = [
        (
            await compacts_at(trigger, input_tokens=int(size * share) + _MARGIN, window=window),
            await compacts_at(trigger, input_tokens=int(size * share) - _MARGIN, window=window),
        )
        for window, size in ((100_000, 100_000), (None, 200_000))
    ]
    return all(above and not below for above, below in sides)
