"""A model request's whole input is `messages`, `model_settings` and `model_request_parameters`.

Durable execution ships exactly these three, serialized, to wherever the request is made. This test pins that
dumping and reloading them the way the Temporal transport does changes nothing a provider receives: the request
body is the same byte for byte.

A unit test rather than a VCR test: what it compares is the request body before it leaves the process, so a mock
transport captures both bodies and no provider response is involved.
"""

from __future__ import annotations as _annotations

import json
from collections.abc import Callable
from datetime import UTC, datetime
from typing import Any

import httpx2
import pytest
from pydantic import TypeAdapter

from pydantic_ai import (
    BinaryContent,
    ModelMessage,
    ModelRequest,
    ModelResponse,
    SystemPromptPart,
    TextPart,
    ThinkingPart,
    ToolCallPart,
    ToolReturnPart,
    UserPromptPart,
)
from pydantic_ai.exceptions import ModelHTTPError
from pydantic_ai.messages import ModelMessagesTypeAdapter
from pydantic_ai.models import Model, ModelRequestParameters
from pydantic_ai.tools import ToolDefinition

from ..conftest import try_import

with try_import() as openai_available:
    from pydantic_ai.models.openai import OpenAIChatModel, OpenAIResponsesModel
    from pydantic_ai.providers.openai import OpenAIProvider

with try_import() as anthropic_available:
    from pydantic_ai.models.anthropic import AnthropicModel
    from pydantic_ai.providers.anthropic import AnthropicProvider

with try_import() as google_available:
    from pydantic_ai.models.google import GoogleModel
    from pydantic_ai.providers.google import GoogleProvider

with try_import() as mistral_available:
    from pydantic_ai.models.mistral import MistralModel
    from pydantic_ai.providers.mistral import MistralProvider

NOW = datetime(2026, 1, 2, 3, 4, 5, tzinfo=UTC)


def history(provider_name: str) -> list[ModelMessage]:
    return [
        ModelRequest(
            parts=[
                SystemPromptPart('You are a careful assistant.'),
                UserPromptPart(
                    ['What is on this picture?', BinaryContent(b'\x89PNG\r\n\x1a\n-cat', media_type='image/png')],
                    timestamp=NOW,
                ),
            ],
            instructions='Answer briefly.',
        ),
        ModelResponse(
            parts=[
                ThinkingPart(
                    'I should look the picture up.', id='rs_1', signature='sig-1', provider_name=provider_name
                ),
                TextPart('Let me check.'),
                ToolCallPart('lookup', {'query': 'cat', 'limit': 3}, tool_call_id='call_1'),
            ],
            timestamp=NOW,
        ),
        ModelRequest(
            parts=[
                ToolReturnPart('lookup', {'matches': ['tabby', 'siamese']}, tool_call_id='call_1', timestamp=NOW),
                UserPromptPart('Which one is it?', timestamp=NOW),
            ]
        ),
        ModelResponse(parts=[ToolCallPart('lookup', {'query': 'tabby'}, tool_call_id='call_2')], timestamp=NOW),
        ModelRequest(
            parts=[
                ToolReturnPart('lookup', 'limit is required', tool_call_id='call_2', outcome='retried', timestamp=NOW),
            ]
        ),
    ]


def request_parameters() -> ModelRequestParameters:
    return ModelRequestParameters(
        function_tools=[
            ToolDefinition(
                name='lookup',
                description='Look something up.',
                parameters_json_schema={
                    'type': 'object',
                    'properties': {'query': {'type': 'string'}, 'limit': {'type': 'integer', 'minimum': 1}},
                    'required': ['query', 'limit'],
                    'additionalProperties': False,
                },
                strict=True,
            )
        ],
        output_mode='tool',
        output_tools=[
            ToolDefinition(
                name='final_result',
                description='The final answer.',
                parameters_json_schema={
                    'type': 'object',
                    'properties': {'answer': {'type': 'string'}},
                    'required': ['answer'],
                    'additionalProperties': False,
                },
                kind='output',
            )
        ],
        allow_text_output=False,
    )


GENERIC_SETTINGS: dict[str, Any] = {'max_tokens': 512}

ModelFactory = Callable[[httpx2.AsyncClient], Model]


def openai_chat(client: httpx2.AsyncClient) -> Model:
    return OpenAIChatModel('gpt-6.1-terra', provider=OpenAIProvider(api_key='test', http_client=client))


def openai_responses(client: httpx2.AsyncClient) -> Model:
    return OpenAIResponsesModel('gpt-6.1-terra', provider=OpenAIProvider(api_key='test', http_client=client))


def anthropic(client: httpx2.AsyncClient) -> Model:
    return AnthropicModel('claude-sonnet-5-5', provider=AnthropicProvider(api_key='test', http_client=client))


def google(client: httpx2.AsyncClient) -> Model:
    return GoogleModel('gemini-4-argon', provider=GoogleProvider(api_key='test', http_client=client))


def mistral(client: httpx2.AsyncClient) -> Model:
    return MistralModel('mistral-large-latest', provider=MistralProvider(api_key='test', http_client=client))


@pytest.mark.parametrize(
    'make_model, provider_name, provider_settings',
    [
        pytest.param(
            openai_chat,
            'openai',
            {'thinking': False, 'temperature': 0.25, 'openai_user': 'user-1', 'openai_logprobs': True},
            id='openai-chat',
            marks=pytest.mark.skipif(not openai_available(), reason='openai'),
        ),
        pytest.param(
            openai_responses,
            'openai',
            {'thinking': False, 'temperature': 0.25, 'openai_user': 'user-1', 'openai_logprobs': True},
            id='openai-responses',
            marks=pytest.mark.skipif(not openai_available(), reason='openai'),
        ),
        pytest.param(
            anthropic,
            'anthropic',
            {
                'anthropic_thinking': {'type': 'adaptive'},
                'anthropic_effort': 'low',
                'anthropic_metadata': {'user_id': 'u1'},
            },
            id='anthropic',
            marks=pytest.mark.skipif(not anthropic_available(), reason='anthropic'),
        ),
        pytest.param(
            google,
            'google-gla',
            {'temperature': 0.25, 'google_labels': {'team': 'a'}, 'google_thinking_config': {'thinking_budget': 128}},
            id='google',
            marks=pytest.mark.skipif(not google_available(), reason='google'),
        ),
        pytest.param(
            mistral,
            'mistral',
            {'temperature': 0.25, 'mistral_prompt_cache_key': 'key-1'},
            id='mistral',
            marks=pytest.mark.skipif(not mistral_available(), reason='mistral'),
        ),
    ],
)
async def test_request_inputs_round_trip_without_changing_the_provider_request(
    allow_model_requests: None, make_model: ModelFactory, provider_name: str, provider_settings: dict[str, Any]
):
    """Dumping and reloading the three inputs as Temporal does leaves the request body unchanged.

    The mock transport answers 400, which isn't retried, so each `request` sends exactly one body.
    """
    bodies: list[bytes] = []

    def handler(request: httpx2.Request) -> httpx2.Response:
        bodies.append(request.read())
        return httpx2.Response(400, json={'error': {'message': 'captured'}})

    messages = history(provider_name)
    settings: dict[str, Any] = {**GENERIC_SETTINGS, **provider_settings}
    parameters = request_parameters()

    # The same wire shapes as `_RequestParams`: messages as `list[ModelMessage]`, settings as a plain dict
    # (a typed `ModelSettings` would drop fields only defined on provider subclasses) and the parameters as is.
    parameters_adapter = TypeAdapter(ModelRequestParameters)
    reloaded_messages = ModelMessagesTypeAdapter.validate_json(ModelMessagesTypeAdapter.dump_json(messages))
    reloaded_settings: dict[str, Any] = json.loads(json.dumps(settings))
    reloaded_parameters = parameters_adapter.validate_json(parameters_adapter.dump_json(parameters))

    async with httpx2.AsyncClient(transport=httpx2.MockTransport(handler)) as client:
        model = make_model(client)
        for inputs in ((messages, settings, parameters), (reloaded_messages, reloaded_settings, reloaded_parameters)):
            with pytest.raises(ModelHTTPError):
                await model.request(inputs[0], inputs[1], inputs[2])  # pyright: ignore[reportArgumentType]

    original, reloaded = bodies
    assert b'tabby' in original
    assert json.loads(reloaded) == json.loads(original)
    assert reloaded == original
