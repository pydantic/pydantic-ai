"""Tests for `cheap_model`."""

from __future__ import annotations

import json
from pathlib import Path

import httpx2
import pytest
from anthropic import AsyncAnthropicBedrock
from openai import AsyncAzureOpenAI, AsyncOpenAI

from pydantic_ai import Agent, DeferredToolRequests
from pydantic_ai.exceptions import UserError
from pydantic_ai.messages import ModelMessage, ModelRequest, ModelResponse, TextPart, ToolCallPart, ToolReturnPart
from pydantic_ai.models import AbstractModel, override_allow_model_requests
from pydantic_ai.models.anthropic import AnthropicModel
from pydantic_ai.models.concurrency import ConcurrencyLimitedModel
from pydantic_ai.models.fallback import FallbackModel
from pydantic_ai.models.function import AgentInfo, FunctionModel
from pydantic_ai.models.google import GoogleModel
from pydantic_ai.models.instrumented import InstrumentedModel
from pydantic_ai.models.openai import OpenAIChatModel, OpenAIResponsesModel, OpenAIResponsesModelSettings
from pydantic_ai.models.test import TestModel
from pydantic_ai.providers.anthropic import AnthropicProvider
from pydantic_ai.providers.deepseek import DeepSeekProvider
from pydantic_ai.providers.gateway import gateway_provider
from pydantic_ai.providers.google import GoogleProvider
from pydantic_ai.providers.openai import OpenAIProvider
from pydantic_ai.realtime.openai import OpenAIRealtimeModel
from pydantic_ai.tools import RunContext
from pydantic_ai.usage import RunUsage
from pydantic_ai_harness.approval_reviewer import ApprovalReviewer
from pydantic_ai_harness.cheap_model import CHEAP_MODELS, cheap_model


def _ctx(model: AbstractModel) -> RunContext[None]:
    return RunContext(deps=None, model=model, usage=RunUsage())


class TestCheapModel:
    def test_table_keys_are_provider_systems(self) -> None:
        assert dict(CHEAP_MODELS) == {
            'anthropic': 'claude-haiku-5-5',
            'openai': 'gpt-6-luna',
            'google': 'gemini-3.1-flash-lite',
        }

    def test_anthropic_gets_haiku_on_the_same_provider(self) -> None:
        provider = AnthropicProvider(api_key='key')
        run_model = AnthropicModel('claude-opus-5-5', provider=provider)
        cheap = cheap_model(_ctx(run_model))
        assert isinstance(cheap, AnthropicModel)
        assert cheap.model_name == 'claude-haiku-5-5'
        assert cheap.provider is provider

    def test_openai_keeps_the_model_class_and_gets_the_mini(self) -> None:
        provider = OpenAIProvider(api_key='key')
        responses = cheap_model(_ctx(OpenAIResponsesModel('gpt-6.2-sol', provider=provider)))
        assert isinstance(responses, OpenAIResponsesModel)
        assert responses.model_name == 'gpt-6-luna'
        assert responses.provider is provider
        chat = cheap_model(_ctx(OpenAIChatModel('gpt-6.2-sol', provider=provider)))
        assert isinstance(chat, OpenAIChatModel)
        assert chat.model_name == 'gpt-6-luna'

    def test_google_gets_flash_lite(self) -> None:
        provider = GoogleProvider(api_key='key')
        cheap = cheap_model(_ctx(GoogleModel('gemini-4-argon', provider=provider)))
        assert isinstance(cheap, GoogleModel)
        assert cheap.model_name == 'gemini-3.1-flash-lite'
        assert cheap.provider is provider

    def test_gateway_route_is_kept(self) -> None:
        provider = gateway_provider('anthropic', api_key='key', base_url='https://gateway.example.com/proxy')
        cheap = cheap_model(_ctx(AnthropicModel('claude-opus-5-5', provider=provider)))
        assert cheap.model_name == 'claude-haiku-5-5'
        assert cheap.provider is provider
        assert cheap.base_url == 'https://gateway.example.com/proxy/anthropic/'

    def test_the_run_models_settings_are_kept(self) -> None:
        run_model = OpenAIResponsesModel(
            'gpt-6.2-sol',
            provider=OpenAIProvider(api_key='key'),
            settings=OpenAIResponsesModelSettings(openai_store=False),
        )
        assert cheap_model(_ctx(run_model)).settings == {'openai_store': False}

    def test_a_server_other_than_the_providers_own_api_returns_the_run_model(self) -> None:
        ollama = OpenAIChatModel('llama4', provider=OpenAIProvider(base_url='http://localhost:11434/v1', api_key='k'))
        assert cheap_model(_ctx(ollama)) is ollama

    def test_a_wrapper_other_than_instrumentation_returns_the_run_model(self) -> None:
        limited = ConcurrencyLimitedModel(
            AnthropicModel('claude-opus-5-5', provider=AnthropicProvider(api_key='key')), limiter=1
        )
        assert cheap_model(_ctx(limited)) is limited

    def test_wrapper_models_are_looked_through(self) -> None:
        provider = AnthropicProvider(api_key='key')
        wrapped = InstrumentedModel(InstrumentedModel(AnthropicModel('claude-opus-5-5', provider=provider)))
        cheap = cheap_model(_ctx(wrapped))
        assert isinstance(cheap, AnthropicModel)
        assert cheap.model_name == 'claude-haiku-5-5'
        assert cheap.provider is provider

    def test_the_run_model_is_returned_when_it_is_already_the_small_one(self) -> None:
        run_model = AnthropicModel('claude-haiku-5-5', provider=AnthropicProvider(api_key='key'))
        assert cheap_model(_ctx(run_model)) is run_model

    def test_models_without_a_provider_are_returned(self) -> None:
        for run_model in (TestModel(), FunctionModel(lambda messages, info: NotImplemented)):
            assert cheap_model(_ctx(run_model)) is run_model

    def test_a_fallback_model_is_returned(self) -> None:
        run_model = FallbackModel(
            AnthropicModel('claude-opus-5-5', provider=AnthropicProvider(api_key='key')),
            OpenAIChatModel('gpt-6.2-sol', provider=OpenAIProvider(api_key='key')),
        )
        assert cheap_model(_ctx(run_model)) is run_model

    def test_unknown_providers_return_the_run_model(self) -> None:
        deepseek = OpenAIChatModel('deepseek-chat', provider=DeepSeekProvider(api_key='key'))
        assert cheap_model(_ctx(deepseek)) is deepseek

    def test_clients_with_their_own_model_ids_return_the_run_model(self) -> None:
        bedrock = AnthropicModel(
            'global.anthropic.claude-opus-5-5',
            provider=AnthropicProvider(
                anthropic_client=AsyncAnthropicBedrock(aws_region='us-east-1', aws_access_key='a', aws_secret_key='b')
            ),
        )
        assert cheap_model(_ctx(bedrock)) is bedrock
        azure = OpenAIResponsesModel(
            'gpt-6.2-sol',
            provider=OpenAIProvider(
                openai_client=AsyncAzureOpenAI(
                    api_key='key', api_version='2025-01-01', azure_endpoint='https://a.example'
                )
            ),
        )
        assert cheap_model(_ctx(azure)) is azure

    def test_a_realtime_model_is_rejected(self) -> None:
        realtime = OpenAIRealtimeModel('gpt-realtime-2.1', provider=OpenAIProvider(api_key='key'))
        with pytest.raises(UserError, match='request-response model'):
            cheap_model(_ctx(realtime))


class TestApprovalReviewerCheapModel:
    async def test_no_model_reviews_on_the_small_sibling_of_the_run_model(self) -> None:
        seen: list[str] = []

        def handler(request: httpx2.Request) -> httpx2.Response:
            body = json.loads(request.content)
            seen.append(body['model'])
            if body['model'] == 'gpt-6-luna':
                return _response(body['model'], _call('final_result', {'response': 'no'}))
            if any(item.get('type') == 'function_call_output' for item in body['input']):
                return _response(
                    body['model'],
                    {
                        'type': 'message',
                        'id': 'msg_1',
                        'role': 'assistant',
                        'status': 'completed',
                        'content': [{'type': 'output_text', 'text': 'done', 'annotations': []}],
                    },
                )
            return _response(body['model'], _call('danger', {'x': 1}))

        client = AsyncOpenAI(api_key='key', http_client=httpx2.AsyncClient(transport=httpx2.MockTransport(handler)))
        outer = OpenAIResponsesModel('gpt-6.2-sol', provider=OpenAIProvider(openai_client=client))
        agent = Agent(
            outer,
            capabilities=[ApprovalReviewer(question='Could this cause harm?')],
            output_type=[str, DeferredToolRequests],
        )
        ran: list[int] = []

        @agent.tool_plain(requires_approval=True)
        def danger(x: int) -> str:
            ran.append(x)
            return 'ran'

        with override_allow_model_requests(True):
            result = await agent.run('go')
        assert result.output == 'done'
        assert ran == [1]
        assert seen == ['gpt-6.2-sol', 'gpt-6-luna', 'gpt-6.2-sol']

    async def test_no_model_reviews_on_the_run_model_without_a_small_sibling(self) -> None:
        reviews: list[str] = []

        def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
            if info.output_tools:
                reviews.append('reviewed')
                return ModelResponse(parts=[ToolCallPart(info.output_tools[0].name, {'response': 'no'})])
            if any(isinstance(m, ModelRequest) and isinstance(m.parts[0], ToolReturnPart) for m in messages):
                return ModelResponse(parts=[TextPart('done')])
            return ModelResponse(parts=[ToolCallPart('danger', {'x': 1})])

        agent = Agent(
            FunctionModel(respond),
            capabilities=[ApprovalReviewer(question='Could this cause harm?')],
            output_type=[str, DeferredToolRequests],
        )

        @agent.tool_plain(requires_approval=True)
        def danger(x: int) -> str:
            return 'ran'

        result = await agent.run('go')
        assert result.output == 'done'
        assert reviews == ['reviewed']

    def test_from_spec_model_is_optional(self) -> None:
        reviewer = ApprovalReviewer[None].from_spec(question='Could this cause harm?')
        assert reviewer.model is None


def _call(name: str, args: dict[str, object]) -> dict[str, object]:
    return {
        'type': 'function_call',
        'id': 'fc_1',
        'call_id': 'call-1',
        'name': name,
        'arguments': json.dumps(args),
        'status': 'completed',
    }


def _response(model: str, item: dict[str, object]) -> httpx2.Response:
    return httpx2.Response(
        200,
        json={
            'id': 'resp_1',
            'object': 'response',
            'created_at': 0,
            'model': model,
            'status': 'completed',
            'output': [item],
            'parallel_tool_calls': True,
            'tool_choice': 'auto',
            'tools': [],
            'usage': {
                'input_tokens': 1,
                'output_tokens': 1,
                'total_tokens': 2,
                'input_tokens_details': {'cached_tokens': 0},
                'output_tokens_details': {'reasoning_tokens': 0},
            },
        },
    )


def test_table_matches_the_small_model_aliases() -> None:
    aliases = json.loads((Path(__file__).parents[2] / 'docs' / 'model_aliases' / 'aliases.json').read_text())
    for provider, model_name in CHEAP_MODELS.items():
        assert aliases[f'{provider}:small'] == f'{provider}:{model_name}'
