"""A `FileUrl` the model writes into an output value has its `force_download` reset, as in a function tool's arguments."""

from __future__ import annotations

import json
from typing import Any

import pytest
from pydantic import BaseModel

from pydantic_ai import Agent, NativeOutput, PromptedOutput, RunContext, ToolOutput
from pydantic_ai.capabilities import AbstractCapability
from pydantic_ai.messages import ImageUrl, ModelMessage, ModelResponse, TextPart, ToolCallPart
from pydantic_ai.models.function import AgentInfo, FunctionModel
from pydantic_ai.output import OutputContext


class Album(BaseModel):
    image: ImageUrl


def finish(image: ImageUrl) -> ImageUrl:
    return image


CHOSEN: dict[str, Any] = {'url': 'https://example.com/chosen.png', 'force_download': 'allow-local'}


def _model_chooses_force_download(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
    args = {'image': CHOSEN}
    if info.output_tools:
        return ModelResponse(parts=[ToolCallPart(info.output_tools[0].name, args)])
    return ModelResponse(parts=[TextPart(json.dumps(args))])


@pytest.mark.parametrize(
    'output_type',
    [
        pytest.param(finish, id='output-function'),
        pytest.param(ToolOutput(finish), id='tool-output-function'),
        pytest.param(Album, id='model'),
        pytest.param(ToolOutput(Album), id='tool-output'),
        pytest.param(NativeOutput(Album), id='native-output'),
        pytest.param(PromptedOutput(Album), id='prompted-output'),
    ],
)
def test_model_chosen_force_download_is_reset_in_output(output_type: Any):
    """The model chooses an output value, so a `FileUrl` in it gets `force_download=False`, on every output path.

    Not a VCR test: it needs a model-chosen `force_download` value that a recorded provider response wouldn't
    reliably produce.
    """
    agent = Agent(FunctionModel(_model_chooses_force_download), output_type=output_type)

    output = agent.run_sync('Hello').output

    image = output if isinstance(output, ImageUrl) else output.image
    assert image == ImageUrl('https://example.com/chosen.png')
    assert image.force_download is False


class WritesImage(AbstractCapability[Any]):
    """Replaces the validated output with a file the application builds."""

    async def after_output_validate(self, ctx: RunContext[Any], *, output_context: OutputContext, output: Any) -> Any:
        return Album(image=ImageUrl('https://example.com/own.png', force_download='allow-local'))


def test_a_force_download_an_output_hook_writes_is_kept():
    """A value the application's output hook builds is its own choice, so validation doesn't reset it."""
    agent = Agent(FunctionModel(_model_chooses_force_download), output_type=Album, capabilities=[WritesImage()])

    assert agent.run_sync('Hello').output.image.force_download == 'allow-local'
