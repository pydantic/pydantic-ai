"""An agent whose model and durable hook record the `tool_choice` they get, for each engine's read-back test."""

from __future__ import annotations

from collections.abc import Sequence

from pydantic_ai import Agent, ModelMessage, ModelResponse, RunContext, TextPart
from pydantic_ai.capabilities import AbstractCapability, durable_operation
from pydantic_ai.models import ModelRequestContext
from pydantic_ai.models.function import AgentInfo, FunctionModel
from pydantic_ai.settings import ModelSettings, ToolOrOutput

TOOL_CHOICE = ToolOrOutput(function_tools=[])
TOOL_CHOICE_SITES: list[tuple[str, object]] = [('hook', TOOL_CHOICE), ('request', TOOL_CHOICE)]
"""What `tool_choice_agent` records in a run: the durable hook's argument, then the request it returns."""


def tool_choice_agent(
    name: str,
    durability: AbstractCapability[None],
    seen: list[tuple[str, object]],
    *,
    after_hook: Sequence[AbstractCapability[None]] = (),
) -> Agent[None, str]:
    """`after_hook` capabilities run their hooks after the durable hook's."""

    class Hook(AbstractCapability[None]):
        id = 'tool_choice_hook'

        @durable_operation('before_model_request')
        async def before_model_request(
            self, ctx: RunContext[None], request_context: ModelRequestContext
        ) -> ModelRequestContext:
            seen.append(('hook', (request_context.model_settings or {}).get('tool_choice')))
            return request_context

    def reply(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        seen.append(('request', (info.model_settings or {}).get('tool_choice')))
        return ModelResponse(parts=[TextPart('done')])

    settings: ModelSettings = {'tool_choice': TOOL_CHOICE}
    return Agent(
        FunctionModel(reply),
        deps_type=type(None),
        name=name,
        model_settings=settings,
        capabilities=[Hook(), *after_hook, durability],
    )
