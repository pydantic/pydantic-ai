"""Whether a Mistral request sends an assistant `'OK'` separator between a `tool` message and a following `user` message.

Driven by `MistralModelProfile.mistral_supports_user_message_after_tool_message`, which defaults from the host.
"""

from __future__ import annotations as _annotations

import json
from typing import Any, cast

import httpx2
import pytest

from pydantic_ai import ModelMessage, ModelRequest, ModelResponse, ToolCallPart, ToolReturnPart, UserPromptPart
from pydantic_ai.agent import Agent

from .._inline_snapshot import snapshot
from ..conftest import RequestCapture, try_import

with try_import() as imports_successful:
    from pydantic_ai.models.mistral import MistralModel
    from pydantic_ai.profiles import ModelProfile, merge_profile
    from pydantic_ai.profiles.mistral import MistralModelProfile
    from pydantic_ai.providers.mistral import MistralProvider

pytestmark = [
    pytest.mark.skipif(not imports_successful(), reason='mistral not installed'),
]


def _tool_then_user_history() -> list[ModelMessage]:
    return [
        ModelRequest(parts=[UserPromptPart(content='What is the weather in Paris and London?')]),
        ModelResponse(
            parts=[
                ToolCallPart('get_weather', {'city': 'Paris'}, tool_call_id='aB3dE5gH9'),
                ToolCallPart('get_weather', {'city': 'London'}, tool_call_id='kL7mN2pQ4'),
            ]
        ),
        ModelRequest(
            parts=[
                ToolReturnPart('get_weather', 'Sunny, 21C', tool_call_id='aB3dE5gH9'),
                ToolReturnPart('get_weather', 'Rainy, 12C', tool_call_id='kL7mN2pQ4'),
            ]
        ),
    ]


def _roles_on_the_wire(body: dict[str, Any]) -> list[str]:
    return [message['role'] for message in cast(list[dict[str, Any]], body['messages'])]


@pytest.mark.vcr()
async def test_mistral_api_accepts_user_message_after_tool_message(
    allow_model_requests: None, mistral_api_key: str, request_capture: RequestCapture
):
    """Mistral's own API takes a `user` message right after a `tool` message, so no assistant separator is sent."""
    provider = MistralProvider(api_key=mistral_api_key, http_client=request_capture.client)
    agent = Agent(MistralModel('mistral-small-latest', provider=provider))

    result = await agent.run(
        'Now answer in one word: should I bring a jacket?', message_history=_tool_then_user_history()
    )

    assert result.output
    assert _roles_on_the_wire(request_capture.body('/chat/completions')) == snapshot(
        ['user', 'assistant', 'tool', 'tool', 'user', 'system']
    )


_SEPARATED_ROLES = ['user', 'assistant', 'tool', 'tool', 'assistant', 'user']
_ADJACENT_ROLES = ['user', 'assistant', 'tool', 'tool', 'user']


@pytest.mark.parametrize(
    ('base_url', 'supports_user_after_tool', 'expected_roles'),
    [
        pytest.param('https://api.mistral.ai', None, _ADJACENT_ROLES, id='mistral-api'),
        pytest.param('https://mistral.example.com/v1', None, _SEPARATED_ROLES, id='custom-base-url'),
        pytest.param('https://api.mistral.ai', False, _SEPARATED_ROLES, id='mistral-api-profile-off'),
        pytest.param('https://mistral.example.com/v1', True, _ADJACENT_ROLES, id='custom-base-url-profile-on'),
    ],
)
async def test_user_message_after_tool_message_separator(
    allow_model_requests: None, base_url: str, supports_user_after_tool: bool | None, expected_roles: list[str]
):
    """Any host but Mistral's own API keeps the `'OK'` separator, and an explicit profile value wins either way.

    Not a VCR test: the custom base URL has no real endpoint to record against, and the cassette matchers don't key on
    the request body, so a recording wouldn't catch a change to the outbound message roles this asserts.
    """
    bodies: list[dict[str, Any]] = []

    def handler(request: httpx2.Request) -> httpx2.Response:
        bodies.append(json.loads(request.content))
        return httpx2.Response(
            200,
            json={
                'id': '1',
                'object': 'chat.completion',
                'created': 0,
                'model': 'mistral-small-latest',
                'choices': [{'index': 0, 'message': {'role': 'assistant', 'content': 'Yes.'}, 'finish_reason': 'stop'}],
                'usage': {'prompt_tokens': 1, 'completion_tokens': 1, 'total_tokens': 2},
            },
        )

    async with httpx2.AsyncClient(transport=httpx2.MockTransport(handler)) as http_client:
        provider = MistralProvider(api_key='test-key', http_client=http_client, base_url=base_url)
        profile = (
            None
            if supports_user_after_tool is None
            else MistralModelProfile(mistral_supports_user_message_after_tool_message=supports_user_after_tool)
        )
        agent = Agent(MistralModel('mistral-small-latest', provider=provider, profile=profile))
        await agent.run('Should I bring a jacket?', message_history=_tool_then_user_history())

    messages = cast(list[dict[str, Any]], bodies[0]['messages'])
    # The note that the history's tools, which this agent doesn't define, are no longer available comes last.
    assert [message['role'] for message in messages] == [*expected_roles, 'system']
    separators = [
        message['content'] for message in messages if message['role'] == 'assistant' and not message.get('tool_calls')
    ]
    assert separators == ([[{'type': 'text', 'text': 'OK'}]] if expected_roles == _SEPARATED_ROLES else [])


def test_provider_profile_sets_user_message_after_tool_message():
    """A provider whose profile sets the flag decides it, whatever the host.

    Not a VCR test: profile precedence is resolved when the model is built, before any request, so a cassette can't
    observe it.
    """

    class StrictMistralProvider(MistralProvider):
        @staticmethod
        def model_profile(model_name: str) -> ModelProfile:
            return merge_profile(
                MistralProvider.model_profile(model_name),
                MistralModelProfile(mistral_supports_user_message_after_tool_message=False),
            )

    model = MistralModel('mistral-small-latest', provider=StrictMistralProvider(api_key='test-key'))
    assert model.base_url == 'https://api.mistral.ai'
    assert model.profile.get('mistral_supports_user_message_after_tool_message') is False
