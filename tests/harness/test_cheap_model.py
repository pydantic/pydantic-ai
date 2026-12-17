"""Tests for `cheap_model`.

Not VCR tests: `cheap_model` only picks a model object and sends no request, so there is no exchange to record.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from anthropic import AsyncAnthropicBedrock
from openai import AsyncAzureOpenAI

from pydantic_ai.exceptions import UserError
from pydantic_ai.models import AbstractModel
from pydantic_ai.models.anthropic import AnthropicModel
from pydantic_ai.models.concurrency import ConcurrencyLimitedModel
from pydantic_ai.models.fallback import FallbackModel
from pydantic_ai.models.function import FunctionModel
from pydantic_ai.models.google import GoogleModel
from pydantic_ai.models.google_decisions import GoogleDecisionsModel
from pydantic_ai.models.instrumented import InstrumentedModel
from pydantic_ai.models.openai import OpenAIChatModel, OpenAIResponsesModel
from pydantic_ai.models.test import TestModel
from pydantic_ai.providers.anthropic import AnthropicProvider
from pydantic_ai.providers.deepseek import DeepSeekProvider
from pydantic_ai.providers.gateway import gateway_provider
from pydantic_ai.providers.google import GoogleProvider
from pydantic_ai.providers.openai import OpenAIProvider
from pydantic_ai.realtime.openai import OpenAIRealtimeModel
from pydantic_ai.settings import ModelSettings
from pydantic_ai.tools import RunContext
from pydantic_ai.usage import RunUsage
from pydantic_ai_harness.cheap_model import CHEAP_MODELS, cheap_model


def _ctx(model: AbstractModel) -> RunContext[None]:
    return RunContext(deps=None, model=model, usage=RunUsage())


class TestCheapModel:
    """Not VCR tests: each builds a model and checks which one `cheap_model` picks, without a request."""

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

    def test_the_run_models_settings_are_not_copied(self) -> None:
        run_model = AnthropicModel(
            'claude-opus-5-5', provider=AnthropicProvider(api_key='key'), settings=ModelSettings(max_tokens=100_000)
        )
        assert cheap_model(_ctx(run_model)).settings is None

    def test_a_server_other_than_the_providers_own_api_returns_the_run_model(self) -> None:
        ollama = OpenAIChatModel('llama4', provider=OpenAIProvider(base_url='http://localhost:11434/v1', api_key='k'))
        assert cheap_model(_ctx(ollama)) is ollama

    def test_a_wrapper_other_than_instrumentation_returns_the_run_model(self) -> None:
        limited = ConcurrencyLimitedModel(
            AnthropicModel('claude-opus-5-5', provider=AnthropicProvider(api_key='key')), limiter=1
        )
        assert cheap_model(_ctx(limited)) is limited

    def test_a_decision_model_returns_the_run_model(self) -> None:
        decisions = GoogleDecisionsModel('gemini-decision-1', provider=GoogleProvider(api_key='key'))
        assert cheap_model(_ctx(decisions)) is decisions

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


def test_table_matches_the_small_model_aliases() -> None:
    """Not a VCR test: it compares `CHEAP_MODELS` with `aliases.json`, with no provider exchange."""
    aliases = json.loads((Path(__file__).parents[2] / 'docs' / 'model_aliases' / 'aliases.json').read_text())
    for provider, model_name in CHEAP_MODELS.items():
        assert aliases[f'{provider}:small'] == f'{provider}:{model_name}'
