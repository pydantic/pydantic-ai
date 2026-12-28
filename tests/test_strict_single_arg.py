"""A strict single model argument given as a JSON string is refused, and the model is asked to retry."""

from __future__ import annotations

import json
from datetime import date

from pydantic import BaseModel, ConfigDict

from pydantic_ai import Agent
from pydantic_ai.messages import ModelMessage, ModelResponse, TextPart, ToolCallPart, ToolReturnPart
from pydantic_ai.models.function import AgentInfo, FunctionModel


class Launch(BaseModel):
    model_config = ConfigDict(strict=True)

    when: date


calls: list[date] = []


# The call is always refused, so the body never runs.
def record_launch(launch: Launch) -> str:  # pragma: no cover
    calls.append(launch.when)
    return 'ran'


def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
    last = messages[-1].parts[-1]
    if isinstance(last, ToolReturnPart):
        return ModelResponse(parts=[TextPart(str(last.content))])
    return ModelResponse(parts=[ToolCallPart(info.function_tools[0].name, json.dumps({'when': '2026-11-03'}))])


async def test_strict_single_model_argument_refuses_a_date_given_as_a_string():
    """Refusing it keeps `on_tool_validate_error` hooks seeing the refusal, and keeps recorded durable runs replaying as they recorded.

    Not a VCR test: the refusal happens while the tool arguments are validated, and no provider response affects it.
    """
    calls.clear()
    result = await Agent(FunctionModel(respond), tools=[record_launch]).run('go')

    assert calls == []
    assert 'date_type' in result.output
    assert "'input': '2026-11-03'" in result.output
