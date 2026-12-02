"""Tests for the `toolChoice` Bedrock Converse sends to OpenAI GPT models.

Their profile enables forced tool choice for GPT-5.6 Sol, GPT-6 Sol and Astra, and GPT-6.1 Sol and Terra, and leaves it
off for GPT-5.6 Terra, GPT-5.6 Luna and GPT-6 Luna.
"""

from __future__ import annotations as _annotations

import os

import pytest
from pydantic import BaseModel

from pydantic_ai import ModelRequest, ToolCallPart
from pydantic_ai.agent import Agent
from pydantic_ai.models import ModelRequestParameters
from pydantic_ai.output import ToolOutput
from pydantic_ai.providers.gateway import gateway_provider
from pydantic_ai.settings import ModelSettings
from pydantic_ai.tools import ToolDefinition

from ..._inline_snapshot import snapshot
from ...conftest import try_import
from ..conftest import capture_bedrock_request_bodies

with try_import() as imports_successful:
    from pydantic_ai.models.bedrock import BedrockConverseModel, BedrockModelSettings

pytestmark = [
    pytest.mark.skipif(not imports_successful(), reason='bedrock not installed'),
    pytest.mark.vcr,
]


async def test_gateway_bedrock_openai_forces_tool_output_while_thinking(
    allow_model_requests: None, gateway_api_key: str | None
) -> None:
    """GPT-6 Sol's profile enables forced tool choice, so the output tool is forced while the model reasons."""

    class DigitCount(BaseModel):
        count: int

    provider = gateway_provider(
        'bedrock',
        api_key=gateway_api_key or 'test-api-key',
        base_url=os.getenv('PYDANTIC_AI_GATEWAY_BASE_URL', 'https://gateway.pydantic.info/proxy'),
    )
    model = BedrockConverseModel('global.openai.gpt-6-sol', provider=provider)
    agent = Agent(model, output_type=ToolOutput(DigitCount), model_settings=ModelSettings(thinking='low'))
    with capture_bedrock_request_bodies(model) as sent_requests:
        result = await agent.run('How many positive integers below 10000 have a digit sum of exactly 20?')

    assert result.output == snapshot(DigitCount(count=633))
    assert [
        (
            sent['additionalModelRequestFields'],
            [tool['toolSpec']['name'] for tool in sent['toolConfig']['tools']],
            sent['toolConfig'].get('toolChoice'),
        )
        for sent in sent_requests
    ] == snapshot([({'reasoning': {'effort': 'low'}}, ['final_result'], {'any': {}})])


async def test_gateway_bedrock_openai_tool_choice_required(
    allow_model_requests: None, gateway_api_key: str | None
) -> None:
    """GPT-6.1 Terra's profile enables forced tool choice, so `tool_choice='required'` is sent instead of raising."""
    provider = gateway_provider(
        'bedrock',
        api_key=gateway_api_key or 'test-api-key',
        base_url=os.getenv('PYDANTIC_AI_GATEWAY_BASE_URL', 'https://gateway.pydantic.info/proxy'),
    )
    model = BedrockConverseModel('global.openai.gpt-6.1-terra', provider=provider)
    weather = ToolDefinition(
        name='get_weather', parameters_json_schema={'type': 'object', 'properties': {'city': {'type': 'string'}}}
    )
    with capture_bedrock_request_bodies(model) as sent_requests:
        response = await model.request(
            [ModelRequest.user_text_prompt('Say hello.')],
            BedrockModelSettings(tool_choice='required'),
            ModelRequestParameters(function_tools=[weather]),
        )

    assert [sent['toolConfig'].get('toolChoice') for sent in sent_requests] == snapshot([{'any': {}}])
    assert response.parts[-1] == snapshot(
        ToolCallPart(tool_name='get_weather', args={}, tool_call_id='call_ed8f445d2e81525b9d3637e2d9defec9')
    )


@pytest.mark.parametrize(
    ('model_name', 'tool_choice'),
    [
        pytest.param('global.openai.gpt-6-sol', {'auto': {}}, id='gpt-6-sol'),
        pytest.param('global.openai.gpt-6-luna', None, id='gpt-6-luna'),
    ],
)
async def test_gateway_bedrock_openai_function_tools_tool_choice(
    allow_model_requests: None,
    gateway_api_key: str | None,
    model_name: str,
    tool_choice: dict[str, dict[str, str]] | None,
) -> None:
    """Function tools in a run that can end with text go out under `toolChoice: auto` where the profile enables forcing.

    GPT-6 Luna's profile leaves forcing off, so its requests carry no `toolChoice`.
    """
    provider = gateway_provider(
        'bedrock',
        api_key=gateway_api_key or 'test-api-key',
        base_url=os.getenv('PYDANTIC_AI_GATEWAY_BASE_URL', 'https://gateway.pydantic.info/proxy'),
    )
    model = BedrockConverseModel(model_name, provider=provider)
    agent = Agent(model)

    @agent.tool_plain
    def get_weather(city: str) -> str:
        return f'{city}: 21C'

    with capture_bedrock_request_bodies(model) as sent_requests:
        result = await agent.run('What is the weather in Paris? Use get_weather.')

    assert '21' in result.output
    assert [sent['toolConfig'].get('toolChoice') for sent in sent_requests] == [tool_choice, tool_choice]


async def test_gateway_bedrock_openai_single_forced_tool(
    allow_model_requests: None, gateway_api_key: str | None
) -> None:
    """GPT-6.1 Terra's profile enables forced tool choice, so a single forced tool is sent as Converse's `tool` choice."""
    provider = gateway_provider(
        'bedrock',
        api_key=gateway_api_key or 'test-api-key',
        base_url=os.getenv('PYDANTIC_AI_GATEWAY_BASE_URL', 'https://gateway.pydantic.info/proxy'),
    )
    model = BedrockConverseModel('global.openai.gpt-6.1-terra', provider=provider)
    weather = ToolDefinition(
        name='get_weather', parameters_json_schema={'type': 'object', 'properties': {'city': {'type': 'string'}}}
    )
    clock = ToolDefinition(
        name='get_time', parameters_json_schema={'type': 'object', 'properties': {'city': {'type': 'string'}}}
    )
    with capture_bedrock_request_bodies(model) as sent_requests:
        response = await model.request(
            [ModelRequest.user_text_prompt('What time is it in Paris?')],
            BedrockModelSettings(tool_choice=['get_weather']),
            ModelRequestParameters(function_tools=[weather, clock]),
        )

    assert [
        ([tool['toolSpec']['name'] for tool in sent['toolConfig']['tools']], sent['toolConfig'].get('toolChoice'))
        for sent in sent_requests
    ] == snapshot([(['get_weather', 'get_time'], {'tool': {'name': 'get_weather'}})])
    assert response.parts[-1] == snapshot(
        ToolCallPart(
            tool_name='get_weather', args={'city': 'Paris'}, tool_call_id='call_40cdd46e838355428e9c65205816978e'
        )
    )
