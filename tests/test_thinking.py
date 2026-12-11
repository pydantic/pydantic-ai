"""Tests for the unified thinking/reasoning feature.

Tests the base Model.prepare_request() thinking resolution, per-provider translation,
the Thinking capability, and end-to-end integration via FunctionModel.
"""

# pyright: reportPrivateUsage=false, reportArgumentType=false
from __future__ import annotations

import json
import warnings
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, Literal, get_args
from unittest.mock import MagicMock

import httpx2
import pytest
from pydantic import JsonValue

from pydantic_ai import Agent, DeprecatedModelWarning, ModelHTTPError, ModelRetry, RunContext
from pydantic_ai._warnings import PydanticAIDeprecationWarning
from pydantic_ai.capabilities import CAPABILITY_TYPES, AbstractCapability, SelectModel, Thinking
from pydantic_ai.direct import model_request
from pydantic_ai.exceptions import UserError
from pydantic_ai.messages import ModelMessage, ModelRequest, ModelResponse, TextPart
from pydantic_ai.models import Model, ModelRequestParameters
from pydantic_ai.models.fallback import FallbackModel
from pydantic_ai.models.function import AgentInfo, FunctionModel
from pydantic_ai.models.wrapper import WrapperModel
from pydantic_ai.profiles import ModelProfile
from pydantic_ai.profiles.anthropic import resolve_anthropic_effort
from pydantic_ai.profiles.cohere import cohere_model_profile
from pydantic_ai.profiles.google import GoogleModelProfile, google_model_profile
from pydantic_ai.profiles.grok import GrokModelProfile, grok_model_profile
from pydantic_ai.profiles.groq import GROQ_GPT_OSS_REASONING_EFFORT_MAP, groq_model_profile
from pydantic_ai.profiles.mistral import mistral_model_profile
from pydantic_ai.profiles.openai import openai_model_profile
from pydantic_ai.settings import ModelSettings, ThinkingEffort, ThinkingLevel
from pydantic_ai.tools import ToolDefinition

from ._inline_snapshot import snapshot
from .conftest import RequestCapture, try_import
from .models.test_model_settings_support import (
    PROBE_KEY,
    Probe,
    botocore_probe,
    http_probe,
    legacy_http_probe,
    xai_sdk_probe,
)

with try_import() as anthropic_imports:
    from pydantic_ai.models.anthropic import AnthropicModel, AnthropicModelSettings
    from pydantic_ai.providers.anthropic import AnthropicProvider

with try_import() as openai_imports:
    from openai import AsyncOpenAI
    from openai.types.chat import ChatCompletionMessage

    from pydantic_ai.models.cerebras import CerebrasModel, CerebrasModelSettings
    from pydantic_ai.models.ollama import OllamaModel
    from pydantic_ai.models.openai import (
        OpenAIChatModel,
        OpenAIChatModelSettings,
        OpenAIResponsesModel,
        OpenAIResponsesModelSettings,
    )
    from pydantic_ai.models.openrouter import OpenRouterModel, OpenRouterModelSettings
    from pydantic_ai.models.snowflake import SnowflakeModel, SnowflakeModelSettings
    from pydantic_ai.models.zai import ZaiModel
    from pydantic_ai.providers.cerebras import CerebrasProvider
    from pydantic_ai.providers.deepseek import DeepSeekProvider
    from pydantic_ai.providers.ollama import OllamaProvider
    from pydantic_ai.providers.openai import OpenAIProvider
    from pydantic_ai.providers.openrouter import OpenRouterProvider
    from pydantic_ai.providers.snowflake import SnowflakeProvider
    from pydantic_ai.providers.vllm import VLLMProvider
    from pydantic_ai.providers.zai import ZaiProvider

    from .models.mock_openai import MockOpenAI, completion_message, get_mock_chat_completion_kwargs

with try_import() as google_imports:
    from pydantic_ai.models.google import GoogleModel, GoogleModelSettings
    from pydantic_ai.models.google_interactions import GoogleInteractionsModel
    from pydantic_ai.providers.google import GoogleProvider

with try_import() as groq_imports:
    from groq import NOT_GIVEN as groq_NOT_GIVEN

    from pydantic_ai.models.groq import GroqModel, GroqModelSettings
    from pydantic_ai.providers.groq import GroqProvider

with try_import() as bedrock_imports:
    from pydantic_ai.models.bedrock import BedrockConverseModel, BedrockModelSettings
    from pydantic_ai.providers.bedrock import BedrockModelProfile, BedrockProvider

with try_import() as xai_imports:
    from pydantic_ai.models.xai import XaiModel, XaiModelSettings, _map_reasoning_effort
    from pydantic_ai.providers.xai import XaiProvider

with try_import() as mistral_imports:
    from pydantic_ai.models.mistral import _MISTRAL_REASONING_EFFORT_MAP

with try_import() as cohere_imports:
    from pydantic_ai.models.cohere import _THINKING_TOKEN_BUDGETS

pytestmark = []

_SKIP_WITHOUT_OPENAI = pytest.mark.skipif(not openai_imports(), reason='openai not installed')


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _echo(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
    """Shared echo function for FunctionModel instances."""
    return ModelResponse(parts=[TextPart(content='ok')])


def _make_model(
    *,
    supports_thinking: bool = False,
    thinking_always_enabled: bool = False,
) -> FunctionModel:
    """Create a FunctionModel with a specific thinking profile."""
    return FunctionModel(
        _echo,
        profile=ModelProfile(
            supports_thinking=supports_thinking,
            thinking_always_enabled=thinking_always_enabled,
        ),
    )


def _resolve_thinking(
    model: FunctionModel,
    thinking: ThinkingLevel | None = None,
) -> ThinkingLevel | None:
    """Call prepare_request and return the resolved params.thinking value."""
    settings: ModelSettings | None = ModelSettings(thinking=thinking) if thinking is not None else None
    params = ModelRequestParameters()
    _settings, resolved = model.prepare_request(settings, params)
    return resolved.thinking


# ---------------------------------------------------------------------------
# 1. Base class thinking resolution tests (in prepare_request())
# ---------------------------------------------------------------------------


class TestPrepareRequestThinkingResolution:
    def test_thinking_true_with_supports_thinking(self):
        model = _make_model(supports_thinking=True)
        assert _resolve_thinking(model, thinking=True) is True

    def test_thinking_effort_level_with_supports_thinking(self):
        model = _make_model(supports_thinking=True)
        assert _resolve_thinking(model, thinking='high') == 'high'

    def test_thinking_true_without_supports_thinking(self):
        """Models that don't support thinking silently ignore the setting."""
        model = _make_model(supports_thinking=False)
        assert _resolve_thinking(model, thinking=True) is None

    def test_thinking_false_with_always_enabled(self):
        """`False` reaches the adapter on always-on models, which sends the least thinking the model accepts."""
        model = _make_model(thinking_always_enabled=True)
        assert _resolve_thinking(model, thinking=False) is False

    def test_thinking_effort_with_always_enabled(self):
        """Effort levels pass through even on always-on models."""
        model = _make_model(thinking_always_enabled=True)
        assert _resolve_thinking(model, thinking='medium') == 'medium'

    def test_no_thinking_in_settings(self):
        """When thinking is not set in settings, params.thinking stays None."""
        model = _make_model(supports_thinking=True)
        assert _resolve_thinking(model, thinking=None) is None

    @pytest.mark.parametrize('effort', ['low', 'medium', 'high'])
    def test_all_effort_levels_pass_through(self, effort: Literal['low', 'medium', 'high']):
        model = _make_model(supports_thinking=True)
        assert _resolve_thinking(model, thinking=effort) == effort

    def test_thinking_true_with_always_enabled(self):
        """thinking=True also passes through on always-on models."""
        model = _make_model(thinking_always_enabled=True)
        assert _resolve_thinking(model, thinking=True) is True

    def test_thinking_false_without_supports_thinking(self):
        """thinking=False on unsupported model -> silently ignored."""
        model = _make_model(supports_thinking=False)
        assert _resolve_thinking(model, thinking=False) is None


# ---------------------------------------------------------------------------
# 2. Per-provider translation tests
# ---------------------------------------------------------------------------


_THINKING_SETTINGS: dict[str, ModelSettings] = {
    'unset': ModelSettings(),
    **{repr(level): ModelSettings(thinking=level) for level in (False, True, *get_args(ThinkingEffort))},
}
"""Every unified `thinking` value, `'unset'` included: iterating `ThinkingEffort` catches a level a mapping skips."""


def _rejecting_client(capture: RequestCapture) -> httpx2.AsyncClient:
    """Answers every request with an error, for tests that only read the request.

    Not VCR tests: cassettes match on method and URI only, so a request body that changed would still replay. These
    assert on the request the code builds, which is decided before any response.
    """
    reject = httpx2.MockTransport(lambda _: httpx2.Response(400, json={'error': {'message': 'no'}}))
    return capture.http_client(transport=reject)


def _request_fields(body: dict[str, JsonValue]) -> dict[str, JsonValue]:
    """Everything but the conversation, so that a field no test expects fails it too."""
    return {k: v for k, v in body.items() if k not in ('messages', 'model', 'stream')}


async def _sent(capture: RequestCapture, model: Model, settings: ModelSettings) -> dict[str, JsonValue]:
    with pytest.raises(ModelHTTPError):
        await Agent(model).run('hi', model_settings=settings)
    return capture.bodies()[-1]


@_SKIP_WITHOUT_OPENAI
@pytest.mark.filterwarnings("ignore:Model 'openai.gpt-5.3-chat-latest' is deprecated")
async def test_openai_chat_reasoning_effort(allow_model_requests: None, request_capture: RequestCapture):
    """The `reasoning_effort` each unified `thinking` value sends over Chat Completions, per model profile."""
    client = _rejecting_client(request_capture)
    openai = OpenAIProvider(api_key='key', http_client=client)
    vllm = VLLMProvider(base_url='http://localhost:8000/v1', api_key='key', http_client=client)
    models: dict[str, Model] = {
        # No accepted efforts known: levels map one to one, `'max'` to `'xhigh'`.
        'vllm-qwen3': OpenAIChatModel('Qwen/Qwen3-32B', provider=vllm),
        # Always on with no accepted efforts known: `thinking=False` keeps the model's default.
        'vllm-qwen3-thinking': OpenAIChatModel('Qwen/Qwen3-235B-A22B-Thinking-2507', provider=vllm),
        # Chat Completions takes `'max'`.
        'deepseek-flash': OpenAIChatModel(
            'deepseek-flash', provider=DeepSeekProvider(api_key='key', http_client=client)
        ),
        # Built through `openai_client=`, the other way to hand the provider a client.
        'ollama-gemma4': OllamaModel(
            'gemma4:31b',
            provider=OllamaProvider(
                openai_client=AsyncOpenAI(base_url='http://localhost:11434/v1', api_key='key', http_client=client)
            ),
        ),
        # `minimal` unsupported, no accepted efforts pinned.
        'gpt-5.6-sol': OpenAIChatModel('gpt-5.6-sol', provider=openai),
        'gpt-6.1-terra': OpenAIChatModel('gpt-6.1-terra', provider=openai),
        # Accepted efforts pinned.
        'o3': OpenAIChatModel('o3', provider=openai),
        'gpt-5': OpenAIChatModel('gpt-5', provider=openai),
        'gpt-5-pro': OpenAIChatModel('gpt-5-pro', provider=openai),
        'gpt-5.5-pro': OpenAIChatModel('gpt-5.5-pro', provider=openai),
        'gpt-6-astra': OpenAIChatModel('gpt-6-astra', provider=openai),
        'gpt-5.3-chat-latest': OpenAIChatModel('gpt-5.3-chat-latest', provider=openai),
        # No effort knob at all.
        'gpt-5-search-api': OpenAIChatModel('gpt-5-search-api', provider=openai),
    }

    sent: dict[str, JsonValue] = {}
    for name, model in models.items():
        for label, settings in _THINKING_SETTINGS.items():
            sent[f'{name} {label}'] = (await _sent(request_capture, model, settings)).get('reasoning_effort')

    assert sent == snapshot(
        {
            'vllm-qwen3 unset': None,
            'vllm-qwen3 False': 'none',
            'vllm-qwen3 True': 'medium',
            "vllm-qwen3 'minimal'": 'minimal',
            "vllm-qwen3 'low'": 'low',
            "vllm-qwen3 'medium'": 'medium',
            "vllm-qwen3 'high'": 'high',
            "vllm-qwen3 'xhigh'": 'xhigh',
            "vllm-qwen3 'max'": 'xhigh',
            'vllm-qwen3-thinking unset': None,
            'vllm-qwen3-thinking False': None,
            'vllm-qwen3-thinking True': 'medium',
            "vllm-qwen3-thinking 'minimal'": 'minimal',
            "vllm-qwen3-thinking 'low'": 'low',
            "vllm-qwen3-thinking 'medium'": 'medium',
            "vllm-qwen3-thinking 'high'": 'high',
            "vllm-qwen3-thinking 'xhigh'": 'xhigh',
            "vllm-qwen3-thinking 'max'": 'xhigh',
            'deepseek-flash unset': None,
            'deepseek-flash False': 'none',
            'deepseek-flash True': 'medium',
            "deepseek-flash 'minimal'": 'minimal',
            "deepseek-flash 'low'": 'low',
            "deepseek-flash 'medium'": 'medium',
            "deepseek-flash 'high'": 'high',
            "deepseek-flash 'xhigh'": 'xhigh',
            "deepseek-flash 'max'": 'max',
            'ollama-gemma4 unset': None,
            'ollama-gemma4 False': 'none',
            'ollama-gemma4 True': 'medium',
            "ollama-gemma4 'minimal'": 'minimal',
            "ollama-gemma4 'low'": 'low',
            "ollama-gemma4 'medium'": 'medium',
            "ollama-gemma4 'high'": 'high',
            "ollama-gemma4 'xhigh'": 'xhigh',
            "ollama-gemma4 'max'": 'xhigh',
            'gpt-5.6-sol unset': None,
            'gpt-5.6-sol False': 'none',
            'gpt-5.6-sol True': 'medium',
            "gpt-5.6-sol 'minimal'": 'low',
            "gpt-5.6-sol 'low'": 'low',
            "gpt-5.6-sol 'medium'": 'medium',
            "gpt-5.6-sol 'high'": 'high',
            "gpt-5.6-sol 'xhigh'": 'xhigh',
            "gpt-5.6-sol 'max'": 'xhigh',
            'gpt-6.1-terra unset': None,
            'gpt-6.1-terra False': 'none',
            'gpt-6.1-terra True': 'medium',
            "gpt-6.1-terra 'minimal'": 'low',
            "gpt-6.1-terra 'low'": 'low',
            "gpt-6.1-terra 'medium'": 'medium',
            "gpt-6.1-terra 'high'": 'high',
            "gpt-6.1-terra 'xhigh'": 'xhigh',
            "gpt-6.1-terra 'max'": 'xhigh',
            'o3 unset': None,
            'o3 False': 'low',
            'o3 True': 'medium',
            "o3 'minimal'": 'low',
            "o3 'low'": 'low',
            "o3 'medium'": 'medium',
            "o3 'high'": 'high',
            "o3 'xhigh'": 'high',
            "o3 'max'": 'high',
            'gpt-5 unset': None,
            'gpt-5 False': 'minimal',
            'gpt-5 True': 'medium',
            "gpt-5 'minimal'": 'minimal',
            "gpt-5 'low'": 'low',
            "gpt-5 'medium'": 'medium',
            "gpt-5 'high'": 'high',
            "gpt-5 'xhigh'": 'high',
            "gpt-5 'max'": 'high',
            'gpt-5-pro unset': None,
            'gpt-5-pro False': 'high',
            'gpt-5-pro True': 'high',
            "gpt-5-pro 'minimal'": 'high',
            "gpt-5-pro 'low'": 'high',
            "gpt-5-pro 'medium'": 'high',
            "gpt-5-pro 'high'": 'high',
            "gpt-5-pro 'xhigh'": 'high',
            "gpt-5-pro 'max'": 'high',
            'gpt-5.5-pro unset': None,
            'gpt-5.5-pro False': 'medium',
            'gpt-5.5-pro True': 'medium',
            "gpt-5.5-pro 'minimal'": 'medium',
            "gpt-5.5-pro 'low'": 'medium',
            "gpt-5.5-pro 'medium'": 'medium',
            "gpt-5.5-pro 'high'": 'high',
            "gpt-5.5-pro 'xhigh'": 'xhigh',
            "gpt-5.5-pro 'max'": 'xhigh',
            'gpt-6-astra unset': None,
            'gpt-6-astra False': 'low',
            'gpt-6-astra True': 'medium',
            "gpt-6-astra 'minimal'": 'low',
            "gpt-6-astra 'low'": 'low',
            "gpt-6-astra 'medium'": 'medium',
            "gpt-6-astra 'high'": 'high',
            "gpt-6-astra 'xhigh'": 'xhigh',
            "gpt-6-astra 'max'": 'xhigh',
            'gpt-5.3-chat-latest unset': None,
            'gpt-5.3-chat-latest False': 'medium',
            'gpt-5.3-chat-latest True': 'medium',
            "gpt-5.3-chat-latest 'minimal'": 'medium',
            "gpt-5.3-chat-latest 'low'": 'medium',
            "gpt-5.3-chat-latest 'medium'": 'medium',
            "gpt-5.3-chat-latest 'high'": 'medium',
            "gpt-5.3-chat-latest 'xhigh'": 'medium',
            "gpt-5.3-chat-latest 'max'": 'medium',
            'gpt-5-search-api unset': None,
            'gpt-5-search-api False': None,
            'gpt-5-search-api True': None,
            "gpt-5-search-api 'minimal'": None,
            "gpt-5-search-api 'low'": None,
            "gpt-5-search-api 'medium'": None,
            "gpt-5-search-api 'high'": None,
            "gpt-5-search-api 'xhigh'": None,
            "gpt-5-search-api 'max'": None,
        }
    )


@_SKIP_WITHOUT_OPENAI
async def test_openai_chat_explicit_effort_and_sampling(allow_model_requests: None, request_capture: RequestCapture):
    """An explicit `openai_reasoning_effort` goes out as given, and `thinking=False` keeps sampling parameters only
    where it turns reasoning off."""
    provider = OpenAIProvider(api_key='key', http_client=_rejecting_client(request_capture))
    sol = OpenAIChatModel('gpt-5.6-sol', provider=provider)
    o3 = OpenAIChatModel('o3', provider=provider)

    explicit_low = await _sent(
        request_capture, sol, OpenAIChatModelSettings(thinking=True, openai_reasoning_effort='low')
    )
    explicit_minimal = await _sent(
        request_capture, sol, OpenAIChatModelSettings(thinking=True, openai_reasoning_effort='minimal')
    )
    disabled = await _sent(request_capture, sol, ModelSettings(thinking=False, temperature=0.5))
    with pytest.warns(UserWarning, match='Sampling parameters'):
        always_on = await _sent(request_capture, o3, ModelSettings(thinking=False, temperature=0.5))

    assert [_request_fields(b) for b in (explicit_low, explicit_minimal, disabled, always_on)] == snapshot(
        [
            {'reasoning_effort': 'low'},
            {'reasoning_effort': 'minimal'},
            {'reasoning_effort': 'none', 'temperature': 0.5},
            {'reasoning_effort': 'low'},
        ]
    )


@_SKIP_WITHOUT_OPENAI
async def test_openai_responses_reasoning(allow_model_requests: None, request_capture: RequestCapture):
    """The Responses API's `reasoning`: effort per unified level, `context`, `'max'`, and `thinking_summary`."""
    client = _rejecting_client(request_capture)
    openai = OpenAIProvider(api_key='key', http_client=client)
    vllm = VLLMProvider(base_url='http://localhost:8000/v1', api_key='key', http_client=client)
    by_level: dict[str, Model] = {
        'vllm-qwen3': OpenAIResponsesModel('Qwen/Qwen3-32B', provider=vllm),
        'gpt-5.6-sol': OpenAIResponsesModel('gpt-5.6-sol', provider=openai),
        'gpt-5': OpenAIResponsesModel('gpt-5', provider=openai),
    }
    sent: dict[str, JsonValue] = {}
    for name, model in by_level.items():
        for label, settings in _THINKING_SETTINGS.items():
            sent[f'{name} {label}'] = (await _sent(request_capture, model, settings)).get('reasoning')

    sol_61 = OpenAIResponsesModel('gpt-6.1-sol', provider=openai)
    gpt_56 = OpenAIResponsesModel('gpt-5.6', provider=openai)
    cases: dict[str, tuple[Model, ModelSettings]] = {
        'explicit effort wins': (
            by_level['gpt-5'],
            OpenAIResponsesModelSettings(thinking=True, openai_reasoning_effort='high'),
        ),
        'explicit minimal not clamped': (
            by_level['gpt-5.6-sol'],
            OpenAIResponsesModelSettings(thinking=True, openai_reasoning_effort='minimal'),
        ),
        'summary with thinking': (sol_61, ModelSettings(thinking='high', thinking_summary=True)),
        'summary, reasons by default': (sol_61, ModelSettings(thinking_summary=True)),
        'summary, reasoning off': (gpt_56, ModelSettings(thinking=False, thinking_summary=True)),
        'summary, cannot stop reasoning': (sol_61, ModelSettings(thinking=False, thinking_summary=True)),
        'summary unset': (sol_61, ModelSettings(thinking=True)),
        'summary false': (sol_61, ModelSettings(thinking=True, thinking_summary=False)),
        'openai_reasoning_summary wins': (
            sol_61,
            OpenAIResponsesModelSettings(thinking=True, thinking_summary=True, openai_reasoning_summary='detailed'),
        ),
    }
    for label, (model, settings) in cases.items():
        sent[label] = (await _sent(request_capture, model, settings)).get('reasoning')

    assert sent == snapshot(
        {
            'vllm-qwen3 unset': None,
            'vllm-qwen3 False': {'effort': 'none'},
            'vllm-qwen3 True': {'effort': 'medium'},
            "vllm-qwen3 'minimal'": {'effort': 'minimal'},
            "vllm-qwen3 'low'": {'effort': 'low'},
            "vllm-qwen3 'medium'": {'effort': 'medium'},
            "vllm-qwen3 'high'": {'effort': 'high'},
            "vllm-qwen3 'xhigh'": {'effort': 'xhigh'},
            "vllm-qwen3 'max'": {'effort': 'xhigh'},
            'gpt-5.6-sol unset': {'context': 'all_turns'},
            'gpt-5.6-sol False': {'effort': 'none', 'context': 'all_turns'},
            'gpt-5.6-sol True': {'effort': 'medium', 'context': 'all_turns'},
            "gpt-5.6-sol 'minimal'": {'effort': 'low', 'context': 'all_turns'},
            "gpt-5.6-sol 'low'": {'effort': 'low', 'context': 'all_turns'},
            "gpt-5.6-sol 'medium'": {'effort': 'medium', 'context': 'all_turns'},
            "gpt-5.6-sol 'high'": {'effort': 'high', 'context': 'all_turns'},
            "gpt-5.6-sol 'xhigh'": {'effort': 'xhigh', 'context': 'all_turns'},
            "gpt-5.6-sol 'max'": {'effort': 'max', 'context': 'all_turns'},
            'gpt-5 unset': None,
            'gpt-5 False': {'effort': 'minimal'},
            'gpt-5 True': {'effort': 'medium'},
            "gpt-5 'minimal'": {'effort': 'minimal'},
            "gpt-5 'low'": {'effort': 'low'},
            "gpt-5 'medium'": {'effort': 'medium'},
            "gpt-5 'high'": {'effort': 'high'},
            "gpt-5 'xhigh'": {'effort': 'high'},
            "gpt-5 'max'": {'effort': 'high'},
            'explicit effort wins': {'effort': 'high'},
            'explicit minimal not clamped': {'effort': 'minimal', 'context': 'all_turns'},
            'summary with thinking': {'effort': 'high', 'context': 'all_turns', 'summary': 'auto'},
            'summary, reasons by default': {'context': 'all_turns', 'summary': 'auto'},
            'summary, reasoning off': {'effort': 'none', 'context': 'all_turns'},
            'summary, cannot stop reasoning': {'effort': 'low', 'context': 'all_turns', 'summary': 'auto'},
            'summary unset': {'effort': 'medium', 'context': 'all_turns'},
            'summary false': {'effort': 'medium', 'context': 'all_turns'},
            'openai_reasoning_summary wins': {'effort': 'medium', 'context': 'all_turns', 'summary': 'detailed'},
        }
    )


@_SKIP_WITHOUT_OPENAI
async def test_openrouter_reasoning(allow_model_requests: None, request_capture: RequestCapture):
    """OpenRouter's `reasoning` body field from `thinking`, `thinking_summary` and `openrouter_reasoning`."""
    provider = OpenRouterProvider(api_key='key', http_client=_rejecting_client(request_capture))
    hybrid = OpenRouterModel('anthropic/claude-sonnet-5', provider=provider)

    sent: dict[str, JsonValue] = {}
    for label, settings in _THINKING_SETTINGS.items():
        sent[f'claude-sonnet-5 {label}'] = _request_fields(await _sent(request_capture, hybrid, settings))
    routes = [
        'moonshotai/kimi-k2.6',
        'qwen/qwen3-235b-a22b',
        'z-ai/glm-4.6',
        'anthropic/claude-sonnet-4.5',
        'x-ai/grok-3-mini',
        'openai/o3',
        'openai/gpt-5',
        'mistralai/magistral-medium-2509',
        'deepseek/deepseek-r1',
        'openai/gpt-oss-120b',
    ]
    for route in routes:
        body = await _sent(request_capture, OpenRouterModel(route, provider=provider), ModelSettings(thinking=False))
        sent[f'{route} False'] = _request_fields(body)

    cases: dict[str, ModelSettings] = {
        'summary false, no thinking': ModelSettings(thinking_summary=False),
        'summary false, high': ModelSettings(thinking='high', thinking_summary=False),
        'summary true': ModelSettings(thinking_summary=True),
        'openrouter_reasoning wins over summary': OpenRouterModelSettings(
            thinking_summary=False, openrouter_reasoning={'effort': 'low'}
        ),
    }
    for label, settings in cases.items():
        sent[label] = _request_fields(await _sent(request_capture, hybrid, settings))
    body = await _sent(request_capture, hybrid, OpenAIChatModelSettings(thinking='high', openai_reasoning_effort='low'))
    sent['openai_reasoning_effort beside thinking'] = _request_fields(body)

    assert sent == snapshot(
        {
            'claude-sonnet-5 unset': {},
            'claude-sonnet-5 False': {'reasoning': {'effort': 'none'}},
            'claude-sonnet-5 True': {'reasoning': {'effort': 'medium', 'enabled': True}},
            "claude-sonnet-5 'minimal'": {'reasoning': {'effort': 'low', 'enabled': True}},
            "claude-sonnet-5 'low'": {'reasoning': {'effort': 'low', 'enabled': True}},
            "claude-sonnet-5 'medium'": {'reasoning': {'effort': 'medium', 'enabled': True}},
            "claude-sonnet-5 'high'": {'reasoning': {'effort': 'high', 'enabled': True}},
            "claude-sonnet-5 'xhigh'": {'reasoning': {'effort': 'high', 'enabled': True}},
            "claude-sonnet-5 'max'": {'reasoning': {'effort': 'max', 'enabled': True}},
            'moonshotai/kimi-k2.6 False': {'reasoning': {'effort': 'none'}},
            'qwen/qwen3-235b-a22b False': {'reasoning': {'effort': 'none'}},
            'z-ai/glm-4.6 False': {'reasoning': {'effort': 'none'}},
            'anthropic/claude-sonnet-4.5 False': {'reasoning': {'effort': 'none'}},
            'x-ai/grok-3-mini False': {'reasoning': {'effort': 'none'}},
            'openai/o3 False': {'reasoning': {'effort': 'low'}},
            'openai/gpt-5 False': {'reasoning': {'effort': 'low'}},
            'mistralai/magistral-medium-2509 False': {'reasoning': {'effort': 'low'}},
            'deepseek/deepseek-r1 False': {'reasoning': {'effort': 'low'}},
            'openai/gpt-oss-120b False': {'reasoning': {'effort': 'minimal'}},
            'summary false, no thinking': {'reasoning': {'exclude': True}},
            'summary false, high': {'reasoning': {'effort': 'high', 'enabled': True, 'exclude': True}},
            'summary true': {},
            'openrouter_reasoning wins over summary': {'reasoning': {'effort': 'low'}},
            'openai_reasoning_effort beside thinking': {
                'reasoning': {'effort': 'high', 'enabled': True},
                'reasoning_effort': 'low',
            },
        }
    )


@_SKIP_WITHOUT_OPENAI
async def test_cerebras_reasoning_effort_overrides(allow_model_requests: None, request_capture: RequestCapture):
    """What wins on Cerebras: an explicit effort on a model that always reasons, and the deprecated disable."""
    client = _rejecting_client(request_capture)
    # Built through `openai_client=`, the other way to hand the provider a client.
    provider = CerebrasProvider(
        openai_client=AsyncOpenAI(base_url='https://api.cerebras.ai/v1', api_key='key', http_client=client)
    )
    gpt_oss = CerebrasModel('gpt-oss-120b', provider=provider)
    glm = CerebrasModel('zai-glm-4.7', provider=provider)
    by_level: dict[str, JsonValue] = {}
    other_fields: dict[str, dict[str, JsonValue]] = {}
    for model in (gpt_oss, glm, CerebrasModel('zai-glm-5.3', provider=provider)):
        for label, settings in _THINKING_SETTINGS.items():
            fields = _request_fields(await _sent(request_capture, model, settings))
            by_level[f'{model.model_name} {label}'] = fields.pop('reasoning_effort', None)
            # `thinking` changes the effort alone: every other field matches the `'unset'` request, which comes first.
            assert fields == other_fields.setdefault(model.model_name, fields), label
    assert other_fields == snapshot(
        {'gpt-oss-120b': {}, 'zai-glm-4.7': {'clear_thinking': False}, 'zai-glm-5.3': {'clear_thinking': False}}
    )
    assert by_level == snapshot(
        {
            'gpt-oss-120b unset': None,
            'gpt-oss-120b False': 'low',
            'gpt-oss-120b True': None,
            "gpt-oss-120b 'minimal'": None,
            "gpt-oss-120b 'low'": None,
            "gpt-oss-120b 'medium'": None,
            "gpt-oss-120b 'high'": None,
            "gpt-oss-120b 'xhigh'": None,
            "gpt-oss-120b 'max'": None,
            'zai-glm-4.7 unset': None,
            'zai-glm-4.7 False': 'none',
            'zai-glm-4.7 True': None,
            "zai-glm-4.7 'minimal'": None,
            "zai-glm-4.7 'low'": None,
            "zai-glm-4.7 'medium'": None,
            "zai-glm-4.7 'high'": None,
            "zai-glm-4.7 'xhigh'": None,
            "zai-glm-4.7 'max'": None,
            'zai-glm-5.3 unset': None,
            'zai-glm-5.3 False': 'low',
            'zai-glm-5.3 True': 'high',
            "zai-glm-5.3 'minimal'": 'low',
            "zai-glm-5.3 'low'": 'low',
            "zai-glm-5.3 'medium'": 'high',
            "zai-glm-5.3 'high'": 'high',
            "zai-glm-5.3 'xhigh'": 'max',
            "zai-glm-5.3 'max'": 'max',
        }
    )

    explicit = await _sent(
        request_capture, gpt_oss, OpenAIChatModelSettings(thinking=False, openai_reasoning_effort='high')
    )
    with pytest.warns(PydanticAIDeprecationWarning, match='`cerebras_disable_reasoning` is deprecated'):
        disable_over_thinking = await _sent(
            request_capture, glm, CerebrasModelSettings(thinking=True, cerebras_disable_reasoning=True)
        )
    with pytest.warns(PydanticAIDeprecationWarning, match='`cerebras_disable_reasoning` is deprecated'):
        disable_over_effort = await _sent(
            request_capture, glm, {'cerebras_disable_reasoning': True, 'openai_reasoning_effort': 'low'}
        )

    assert [_request_fields(b) for b in (explicit, disable_over_thinking, disable_over_effort)] == snapshot(
        [
            {'reasoning_effort': 'high'},
            {'reasoning_effort': 'none', 'clear_thinking': False},
            {'reasoning_effort': 'none', 'clear_thinking': False},
        ]
    )


@_SKIP_WITHOUT_OPENAI
async def test_cerebras_model_settings_survive_repeated_requests(
    allow_model_requests: None, request_capture: RequestCapture
):
    """The model's own `cerebras_*` settings reach every request, not only the first.

    Through `direct.model_request`, which hands the model its own settings dict, so an in-place pop shows on the
    second request. `Agent.run` hands it a copy, which hides that.
    """
    model = CerebrasModel(
        'zai-glm-4.7',
        provider=CerebrasProvider(api_key='key', http_client=_rejecting_client(request_capture)),
        settings=CerebrasModelSettings(cerebras_clear_thinking=True, cerebras_disable_reasoning=True),
    )
    for _ in range(2):
        with pytest.warns(PydanticAIDeprecationWarning, match='`cerebras_disable_reasoning` is deprecated'):
            with pytest.raises(ModelHTTPError):
                await model_request(model, [ModelRequest.user_text_prompt('hi')])
    sent = [_request_fields(b) for b in request_capture.bodies()]
    assert sent == snapshot(
        [{'clear_thinking': True, 'reasoning_effort': 'none'}, {'clear_thinking': True, 'reasoning_effort': 'none'}]
    )


@_SKIP_WITHOUT_OPENAI
async def test_snowflake_and_zai_thinking(allow_model_requests: None, request_capture: RequestCapture):
    """Snowflake's Claude `reasoning` and Z.AI's `thinking`/`reasoning_effort`, per unified level."""
    client = _rejecting_client(request_capture)
    snowflake = SnowflakeModel(
        'claude-sonnet-4-5', provider=SnowflakeProvider(account='probe', token='key', http_client=client)
    )
    zai = ZaiProvider(api_key='key', http_client=client)
    sent: dict[str, JsonValue] = {}
    for label, settings in _THINKING_SETTINGS.items():
        sent[f'snowflake-claude {label}'] = _request_fields(await _sent(request_capture, snowflake, settings))
    for name in ('glm-5.2', 'glm-5.3'):
        model = ZaiModel(name, provider=zai)
        for label, settings in _THINKING_SETTINGS.items():
            body = await _sent(request_capture, model, settings)
            sent[f'{name} {label}'] = _request_fields(body)
    body = await _sent(request_capture, ZaiModel('glm-4-32b-0414-128k', provider=zai), ModelSettings(thinking=True))
    sent['glm-4-32b (no thinking) True'] = _request_fields(body)
    snowflake_gpt = SnowflakeModel(
        'openai-gpt-5', provider=SnowflakeProvider(account='probe', token='key', http_client=client)
    )
    body = await _sent(request_capture, snowflake_gpt, ModelSettings(thinking='high'))
    sent['snowflake-gpt-5 high'] = _request_fields(body)
    assert sent == snapshot(
        {
            'snowflake-claude unset': {},
            'snowflake-claude False': {},
            'snowflake-claude True': {'temperature': 1, 'reasoning': {'effort': 'medium'}},
            "snowflake-claude 'minimal'": {'temperature': 1, 'reasoning': {'effort': 'low'}},
            "snowflake-claude 'low'": {'temperature': 1, 'reasoning': {'effort': 'low'}},
            "snowflake-claude 'medium'": {'temperature': 1, 'reasoning': {'effort': 'medium'}},
            "snowflake-claude 'high'": {'temperature': 1, 'reasoning': {'effort': 'high'}},
            "snowflake-claude 'xhigh'": {'temperature': 1, 'reasoning': {'effort': 'high'}},
            "snowflake-claude 'max'": {'temperature': 1, 'reasoning': {'effort': 'high'}},
            'glm-5.2 unset': {'thinking': {'clear_thinking': False}},
            'glm-5.2 False': {'thinking': {'type': 'disabled', 'clear_thinking': False}},
            'glm-5.2 True': {'thinking': {'type': 'enabled', 'clear_thinking': False}},
            "glm-5.2 'minimal'": {
                'thinking': {'type': 'enabled', 'clear_thinking': False},
                'reasoning_effort': 'minimal',
            },
            "glm-5.2 'low'": {'thinking': {'type': 'enabled', 'clear_thinking': False}, 'reasoning_effort': 'low'},
            "glm-5.2 'medium'": {
                'thinking': {'type': 'enabled', 'clear_thinking': False},
                'reasoning_effort': 'medium',
            },
            "glm-5.2 'high'": {'thinking': {'type': 'enabled', 'clear_thinking': False}, 'reasoning_effort': 'high'},
            "glm-5.2 'xhigh'": {'thinking': {'type': 'enabled', 'clear_thinking': False}, 'reasoning_effort': 'xhigh'},
            "glm-5.2 'max'": {'thinking': {'type': 'enabled', 'clear_thinking': False}, 'reasoning_effort': 'max'},
            'glm-5.3 unset': {'thinking': {'clear_thinking': False}},
            'glm-5.3 False': {'thinking': {'type': 'enabled', 'clear_thinking': False}, 'reasoning_effort': 'low'},
            'glm-5.3 True': {'thinking': {'type': 'enabled', 'clear_thinking': False}},
            "glm-5.3 'minimal'": {'thinking': {'type': 'enabled', 'clear_thinking': False}, 'reasoning_effort': 'low'},
            "glm-5.3 'low'": {'thinking': {'type': 'enabled', 'clear_thinking': False}, 'reasoning_effort': 'low'},
            "glm-5.3 'medium'": {'thinking': {'type': 'enabled', 'clear_thinking': False}, 'reasoning_effort': 'high'},
            "glm-5.3 'high'": {'thinking': {'type': 'enabled', 'clear_thinking': False}, 'reasoning_effort': 'high'},
            "glm-5.3 'xhigh'": {'thinking': {'type': 'enabled', 'clear_thinking': False}, 'reasoning_effort': 'max'},
            "glm-5.3 'max'": {'thinking': {'type': 'enabled', 'clear_thinking': False}, 'reasoning_effort': 'max'},
            'glm-4-32b (no thinking) True': {},
            'snowflake-gpt-5 high': {'reasoning_effort': 'high'},
        }
    )


@_SKIP_WITHOUT_OPENAI
async def test_chat_thinking_summary_body_fields(allow_model_requests: None, request_capture: RequestCapture):
    """`thinking_summary=False` on Chat Completions hosts that declare a switch, and what an explicit body wins."""
    client = _rejecting_client(request_capture)
    vllm = OpenAIChatModel(
        'Qwen/Qwen3-32B', provider=VLLMProvider(base_url='http://localhost:8000/v1', api_key='key', http_client=client)
    )
    cerebras = CerebrasProvider(api_key='key', http_client=client)
    cases: dict[str, tuple[Model, ModelSettings]] = {
        'vllm false': (vllm, ModelSettings(thinking_summary=False)),
        'vllm explicit extra_body wins': (
            vllm,
            ModelSettings(thinking_summary=False, extra_body={'include_reasoning': True, 'top_k': 5}),
        ),
        'vllm unset': (vllm, ModelSettings()),
        'vllm true': (vllm, ModelSettings(thinking_summary=True)),
        'openai false': (
            OpenAIChatModel('gpt-6.1-sol', provider=OpenAIProvider(api_key='key', http_client=client)),
            ModelSettings(thinking_summary=False),
        ),
        'cerebras gpt-oss false': (
            CerebrasModel('gpt-oss-120b', provider=cerebras),
            ModelSettings(thinking_summary=False),
        ),
        'cerebras glm false': (CerebrasModel('zai-glm-4.7', provider=cerebras), ModelSettings(thinking_summary=False)),
    }
    sent: dict[str, JsonValue] = {}
    for label, (model, settings) in cases.items():
        body = await _sent(request_capture, model, settings)
        sent[label] = _request_fields(body)
    assert sent == snapshot(
        {
            'vllm false': {'include_reasoning': False},
            'vllm explicit extra_body wins': {'include_reasoning': True, 'top_k': 5},
            'vllm unset': {},
            'vllm true': {},
            'openai false': {},
            'cerebras gpt-oss false': {'reasoning_format': 'hidden'},
            'cerebras glm false': {'clear_thinking': False},
        }
    )


@_SKIP_WITHOUT_OPENAI
async def test_vllm_leaves_an_extra_body_it_cannot_merge_alone(allow_model_requests: None):
    """A non-dict `extra_body` reaches the SDK as given. A mocked client, as the SDK can't send it."""
    client = MockOpenAI.create_mock(completion_message(ChatCompletionMessage(content='ok', role='assistant')))
    model = OpenAIChatModel('Qwen/Qwen3-32B', provider=VLLMProvider(openai_client=client))
    await Agent(model).run('hello', model_settings=ModelSettings(thinking_summary=False, extra_body=['opaque']))
    assert get_mock_chat_completion_kwargs(client)[0]['extra_body'] == ['opaque']


@_SKIP_WITHOUT_OPENAI
async def test_openrouter_summary_false_does_not_read_as_reasoning(
    allow_model_requests: None, request_capture: RequestCapture
):
    """`thinking_summary=False` alone keeps an explicit forcing `tool_choice` on a Claude route."""
    model = OpenRouterModel(
        'anthropic/claude-opus-5',
        provider=OpenRouterProvider(api_key='key', http_client=_rejecting_client(request_capture)),
    )
    tool = ToolDefinition(name='get_weather')
    output_tool = ToolDefinition(name='final_result', kind='output')
    with pytest.raises(ModelHTTPError):
        await model_request(
            model,
            [ModelRequest.user_text_prompt('hi')],
            model_settings=OpenRouterModelSettings(thinking_summary=False, tool_choice='required'),
            model_request_parameters=ModelRequestParameters(function_tools=[tool], output_tools=[output_tool]),
        )
    body = request_capture.body()
    assert {k: body.get(k) for k in ('tool_choice', 'reasoning')} == snapshot(
        {'tool_choice': 'required', 'reasoning': {'exclude': True}}
    )


@pytest.mark.skipif(not google_imports(), reason='google-genai not installed')
class TestGoogleThinkingTranslation:
    """Test Google model _translate_thinking translation.

    Unit-pinned because cassette matchers aren't sensitive to the request body — asserting the
    translated config directly is what catches resolution drift; wire-level cases live in
    `tests/test_thinking_wire_contract.py`.
    """

    @pytest.fixture
    def default_google_model(self):
        """A model with unspecified thinking_level support (should default to Gemini 3+ behaviour)."""
        return FunctionModel(
            _echo,
            profile=GoogleModelProfile(
                supports_thinking=True,
            ),
        )

    def test_thinking_default_uses_thinking_level(self, default_google_model: FunctionModel):
        params = ModelRequestParameters(thinking='high')
        settings: ModelSettings = {}
        result = GoogleModel._translate_thinking(default_google_model, settings, params)
        assert result == {'include_thoughts': True, 'thinking_level': 'HIGH'}

    def test_thinking_false_default_uses_minimal_level(self, default_google_model: FunctionModel):
        params = ModelRequestParameters(thinking=False)
        settings: ModelSettings = {}
        result = GoogleModel._translate_thinking(default_google_model, settings, params)
        assert result == {'thinking_level': 'MINIMAL'}

    @pytest.fixture
    def gemini_3_model(self):
        """A model with thinking_level support (Gemini 3+)."""
        return FunctionModel(
            _echo,
            profile=GoogleModelProfile(
                supports_thinking=True,
                google_supports_thinking_level=True,
            ),
        )

    @pytest.fixture
    def gemini_25_model(self):
        """A model with thinking_budget support (Gemini 2.5)."""
        return FunctionModel(
            _echo,
            profile=GoogleModelProfile(
                supports_thinking=True,
                google_supports_thinking_level=False,
            ),
        )

    @pytest.fixture
    def gemini_3_no_minimal_model(self):
        """A Gemini 3+ model without `minimal` thinking-level support (e.g. `gemini-3.7-flash`)."""
        return FunctionModel(
            _echo,
            profile=GoogleModelProfile(
                supports_thinking=True,
                google_supports_thinking_level=True,
                google_supports_minimal_thinking_level=False,
            ),
        )

    @pytest.fixture
    def flash_lite_image_model(self):
        """`gemini-3.1-flash-lite-image`: documented levels are only `minimal` and `high`."""
        return FunctionModel(
            _echo,
            profile=GoogleModelProfile(
                supports_thinking=True,
                google_supports_thinking_level=True,
                google_thinking_levels=frozenset({'MINIMAL', 'HIGH'}),
            ),
        )

    @pytest.fixture
    def low_high_model(self):
        """A model with a non-contiguous level set that skips `medium` (e.g. `gemini-3-pro-preview`)."""
        return FunctionModel(
            _echo,
            profile=GoogleModelProfile(
                supports_thinking=True,
                google_supports_thinking_level=True,
                google_thinking_levels=frozenset({'LOW', 'HIGH'}),
            ),
        )

    def test_thinking_true_gemini_3(self, gemini_3_model: FunctionModel):
        params = ModelRequestParameters(thinking=True)
        settings: ModelSettings = {}
        result = GoogleModel._translate_thinking(gemini_3_model, settings, params)
        assert result == snapshot({'include_thoughts': True})

    def test_thinking_high_gemini_3(self, gemini_3_model: FunctionModel):
        params = ModelRequestParameters(thinking='high')
        settings: ModelSettings = {}
        result = GoogleModel._translate_thinking(gemini_3_model, settings, params)
        assert result == snapshot({'include_thoughts': True, 'thinking_level': 'HIGH'})

    def test_thinking_low_gemini_3(self, gemini_3_model: FunctionModel):
        params = ModelRequestParameters(thinking='low')
        settings: ModelSettings = {}
        result = GoogleModel._translate_thinking(gemini_3_model, settings, params)
        assert result == snapshot({'include_thoughts': True, 'thinking_level': 'LOW'})

    def test_thinking_minimal_gemini_3(self, gemini_3_model: FunctionModel):
        params = ModelRequestParameters(thinking='minimal')
        settings: ModelSettings = {}
        result = GoogleModel._translate_thinking(gemini_3_model, settings, params)
        assert result == snapshot({'include_thoughts': True, 'thinking_level': 'MINIMAL'})

    def test_thinking_minimal_maps_to_low_when_unsupported(self, gemini_3_no_minimal_model: FunctionModel):
        params = ModelRequestParameters(thinking='minimal')
        settings: ModelSettings = {}
        result = GoogleModel._translate_thinking(gemini_3_no_minimal_model, settings, params)
        assert result is not None
        assert result.get('thinking_level') == 'LOW'

    def test_thinking_true_gemini_25(self, gemini_25_model: FunctionModel):
        params = ModelRequestParameters(thinking=True)
        settings: ModelSettings = {}
        result = GoogleModel._translate_thinking(gemini_25_model, settings, params)
        assert result == snapshot({'include_thoughts': True})

    def test_thinking_high_gemini_25(self, gemini_25_model: FunctionModel):
        params = ModelRequestParameters(thinking='high')
        settings: ModelSettings = {}
        result = GoogleModel._translate_thinking(gemini_25_model, settings, params)
        assert result == snapshot({'include_thoughts': True, 'thinking_budget': 24576})

    def test_thinking_low_gemini_25(self, gemini_25_model: FunctionModel):
        params = ModelRequestParameters(thinking='low')
        settings: ModelSettings = {}
        result = GoogleModel._translate_thinking(gemini_25_model, settings, params)
        assert result == snapshot({'include_thoughts': True, 'thinking_budget': 2048})

    def test_thinking_false(self, gemini_3_model: FunctionModel):
        params = ModelRequestParameters(thinking=False)
        settings: ModelSettings = {}
        result = GoogleModel._translate_thinking(gemini_3_model, settings, params)
        assert result == snapshot({'thinking_level': 'MINIMAL'})

    def test_thinking_false_maps_to_low_when_minimal_unsupported(self, gemini_3_no_minimal_model: FunctionModel):
        params = ModelRequestParameters(thinking=False)
        settings: ModelSettings = {}
        result = GoogleModel._translate_thinking(gemini_3_no_minimal_model, settings, params)
        assert result == snapshot({'thinking_level': 'LOW'})

    def test_thinking_low_snaps_to_minimal(self, flash_lite_image_model: FunctionModel):
        """`gemini-3.1-flash-lite-image` documents only `minimal`/`high`, so `low` snaps down."""
        params = ModelRequestParameters(thinking='low')
        settings: ModelSettings = {}
        result = GoogleModel._translate_thinking(flash_lite_image_model, settings, params)
        assert result == snapshot({'include_thoughts': True, 'thinking_level': 'MINIMAL'})

    def test_thinking_medium_snaps_to_high(self, flash_lite_image_model: FunctionModel):
        """`medium` is unsupported on `gemini-3.1-flash-lite-image` and snaps up to `high`."""
        params = ModelRequestParameters(thinking='medium')
        settings: ModelSettings = {}
        result = GoogleModel._translate_thinking(flash_lite_image_model, settings, params)
        assert result == snapshot({'include_thoughts': True, 'thinking_level': 'HIGH'})

    def test_thinking_xhigh_snaps_to_high(self, flash_lite_image_model: FunctionModel):
        params = ModelRequestParameters(thinking='xhigh')
        settings: ModelSettings = {}
        result = GoogleModel._translate_thinking(flash_lite_image_model, settings, params)
        assert result == snapshot({'include_thoughts': True, 'thinking_level': 'HIGH'})

    @pytest.mark.parametrize(
        ('model_name', 'effort', 'expected'),
        [
            ('gemini-3-flash-preview', 'xhigh', 'HIGH'),
            ('gemini-3-flash-preview', 'max', 'HIGH'),
            ('gemini-4-hydrogen', 'high', 'HIGH'),
            ('gemini-4-hydrogen', 'xhigh', 'XHIGH'),
            ('gemini-4-hydrogen', 'max', 'XHIGH'),
            ('gemini-4-neon', 'high', 'HIGH'),
            ('gemini-4-neon', 'xhigh', 'XHIGH'),
            ('gemini-4-neon', 'max', 'XHIGH'),
        ],
    )
    def test_thinking_xhigh_reaches_only_models_that_list_it(
        self, model_name: str, effort: ThinkingEffort, expected: str
    ):
        """Only a model that lists `XHIGH` gets it: Gemini 3 models reject it, so they snap to `HIGH`."""
        model = FunctionModel(_echo, profile=google_model_profile(model_name))
        params = ModelRequestParameters(thinking=effort)
        settings: ModelSettings = {}
        result = GoogleModel._translate_thinking(model, settings, params)
        assert result == {'include_thoughts': True, 'thinking_level': expected}

    def test_thinking_false_maps_to_lowest_supported_level(self, flash_lite_image_model: FunctionModel):
        """`thinking=False` resolves through the lowest supported level, here `MINIMAL`."""
        params = ModelRequestParameters(thinking=False)
        settings: ModelSettings = {}
        result = GoogleModel._translate_thinking(flash_lite_image_model, settings, params)
        assert result == snapshot({'thinking_level': 'MINIMAL'})

    def test_thinking_medium_tie_rounds_down(self, low_high_model: FunctionModel):
        """Equidistant supported levels round down to the cheaper one."""
        params = ModelRequestParameters(thinking='medium')
        settings: ModelSettings = {}
        result = GoogleModel._translate_thinking(low_high_model, settings, params)
        assert result == snapshot({'include_thoughts': True, 'thinking_level': 'LOW'})

    def test_thinking_empty_levels_rejected(self):
        """An explicitly empty `google_thinking_levels` is malformed config, not 'no levels'."""
        model = FunctionModel(
            _echo,
            profile=GoogleModelProfile(
                supports_thinking=True,
                google_supports_thinking_level=True,
                google_thinking_levels=frozenset(),
            ),
        )
        params = ModelRequestParameters(thinking='low')
        settings: ModelSettings = {}
        with pytest.raises(UserError, match='must contain at least one level'):
            GoogleModel._translate_thinking(model, settings, params)

    def test_thinking_snaps_table_derived_levels(self):
        """The snap applies to a level set derived by `google_model_profile`, not just hand-built ones."""
        model = FunctionModel(_echo, profile=google_model_profile('gemini-3.7-flash'))
        params = ModelRequestParameters(thinking='minimal')
        settings: ModelSettings = {}
        result = GoogleModel._translate_thinking(model, settings, params)
        assert result == snapshot({'include_thoughts': True, 'thinking_level': 'LOW'})

        params_false = ModelRequestParameters(thinking=False)
        assert GoogleModel._translate_thinking(model, settings, params_false) == snapshot({'thinking_level': 'LOW'})

    def test_thinking_unknown_levels_rejected(self):
        """Levels the resolver can't order (e.g. lowercase misspellings) are rejected as config errors."""
        model = FunctionModel(
            _echo,
            profile=GoogleModelProfile(
                supports_thinking=True,
                google_supports_thinking_level=True,
                google_thinking_levels=frozenset({'minimal'}),
            ),
        )
        params = ModelRequestParameters(thinking='low')
        settings: ModelSettings = {}
        with pytest.raises(UserError, match='unknown levels'):
            GoogleModel._translate_thinking(model, settings, params)

    def test_thinking_false_gemini_25(self, gemini_25_model: FunctionModel):
        """thinking=False on Gemini 2.5 uses thinking_budget=0."""
        params = ModelRequestParameters(thinking=False)
        settings: ModelSettings = {}
        result = GoogleModel._translate_thinking(gemini_25_model, settings, params)
        assert result == snapshot({'thinking_budget': 0})

    def test_thinking_false_gemini_25_pro_uses_min_budget(self):
        """Gemini 2.5 Pro rejects `thinking_budget=0`, so `thinking=False` sends its minimum budget, without
        asking for the thoughts back so it stays distinct from `'minimal'`."""
        model = FunctionModel(_echo, profile=google_model_profile('gemini-2.5-pro'))
        params = ModelRequestParameters(thinking=False)
        result = GoogleModel._translate_thinking(model, {}, params)
        assert result == snapshot({'thinking_budget': 128})

    def test_thinking_false_always_on_gemini_3_uses_lowest_level(self):
        """Gemini 3.1 Pro can't turn thinking off and rejects `MINIMAL`, so `thinking=False` sends `LOW`."""
        model = FunctionModel(_echo, profile=google_model_profile('gemini-3.1-pro-preview'))
        params = ModelRequestParameters(thinking=False)
        result = GoogleModel._translate_thinking(model, {}, params)
        assert result == snapshot({'thinking_level': 'LOW'})

    def test_thinking_none(self, gemini_3_model: FunctionModel):
        params = ModelRequestParameters(thinking=None)
        settings: ModelSettings = {}
        result = GoogleModel._translate_thinking(gemini_3_model, settings, params)
        assert result is None

    def test_provider_specific_takes_precedence(self, gemini_3_model: FunctionModel):
        params = ModelRequestParameters(thinking=True)
        settings = {'google_thinking_config': {'include_thoughts': False}}
        result = GoogleModel._translate_thinking(gemini_3_model, settings, params)
        assert result == snapshot({'include_thoughts': False})


@pytest.mark.skipif(not groq_imports(), reason='groq not installed')
class TestGroqThinkingTranslation:
    """Test Groq model _translate_thinking translation."""

    def test_thinking_true(self):
        params = ModelRequestParameters(thinking=True)
        settings: ModelSettings = {}

        model = FunctionModel(_echo)
        result = GroqModel._translate_thinking(model, settings, params, False)
        assert result == 'parsed'

    def test_thinking_high(self):
        """Effort levels also translate to 'parsed' for Groq."""
        params = ModelRequestParameters(thinking='high')
        settings: ModelSettings = {}

        model = FunctionModel(_echo)
        result = GroqModel._translate_thinking(model, settings, params, False)
        assert result == 'parsed'

    def test_thinking_false(self):
        """thinking=False -> 'hidden' (Groq has no true disable; 'hidden' suppresses output)."""
        params = ModelRequestParameters(thinking=False)
        settings: ModelSettings = {}

        model = FunctionModel(_echo)
        result = GroqModel._translate_thinking(model, settings, params, False)
        assert result == 'hidden'

    def test_thinking_false_always_on_without_effort_sends_nothing(self):
        """An always-on model with no effort knob (e.g. the legacy `deepseek-r1-distill`) has nothing to turn down."""
        params = ModelRequestParameters(thinking=False)
        model = FunctionModel(_echo, profile=groq_model_profile('deepseek-r1-distill-llama-70b'))
        result = GroqModel._translate_thinking(model, {}, params, False)
        assert result is groq_NOT_GIVEN

    def test_thinking_false_gpt_oss_hides_reasoning(self):
        """gpt-oss reasons at its lowest effort for `thinking=False`, with the reasoning kept out of the response."""
        params = ModelRequestParameters(thinking=False)
        model = FunctionModel(_echo, profile=groq_model_profile('openai/gpt-oss-120b'))
        result = GroqModel._translate_thinking(model, {}, params, False)
        assert result == 'hidden'

    def test_thinking_none(self):
        params = ModelRequestParameters(thinking=None)
        settings: ModelSettings = {}

        model = FunctionModel(_echo)
        result = GroqModel._translate_thinking(model, settings, params, False)
        assert result is groq_NOT_GIVEN

    def test_provider_specific_takes_precedence(self):
        params = ModelRequestParameters(thinking=True)
        settings = {'groq_reasoning_format': 'raw'}

        model = FunctionModel(_echo)
        result = GroqModel._translate_thinking(model, settings, params, False)
        assert result == 'raw'


def _bedrock_model(profile: ModelProfile) -> BedrockConverseModel:
    client = MagicMock()
    client.meta.endpoint_url = 'https://bedrock-runtime.us-east-1.amazonaws.com'
    return BedrockConverseModel('test-model', provider=BedrockProvider(bedrock_client=client), profile=profile)


@pytest.mark.skipif(not xai_imports(), reason='xai_sdk not installed')
class TestXaiThinkingTranslation:
    """Test xAI unified thinking fallback."""

    def test_thinking_high(self):
        model = XaiModel(
            'grok-4', provider=XaiProvider(api_key='mock-api-key'), profile=ModelProfile(supports_thinking=True)
        )

        settings = XaiModelSettings()
        params = ModelRequestParameters(thinking='high')
        # We can't call _create_chat directly, but we can verify prepare_request resolves
        _, resolved_params = model.prepare_request(settings, params)
        assert resolved_params.thinking == 'high'

    def test_thinking_true(self):
        model = XaiModel(
            'grok-4', provider=XaiProvider(api_key='mock-api-key'), profile=ModelProfile(supports_thinking=True)
        )

        settings = XaiModelSettings()
        params = ModelRequestParameters(thinking=True)
        _, resolved_params = model.prepare_request(settings, params)
        assert resolved_params.thinking is True

    @pytest.mark.parametrize('model_name', ['grok-3-mini', 'grok-4.5'])
    def test_thinking_false_reaches_the_adapter(self, model_name: str):
        """`thinking=False` survives the gate on both a model that can turn reasoning off (grok-3-mini) and
        one that can't (grok-4.5), where the adapter sends its lowest effort instead."""
        model = XaiModel(
            model_name, provider=XaiProvider(api_key='mock-api-key'), profile=grok_model_profile(model_name)
        )
        _, resolved = model.prepare_request(XaiModelSettings(thinking=False), ModelRequestParameters())
        assert resolved.thinking is False


# ---------------------------------------------------------------------------
# 3. Thinking capability tests
# ---------------------------------------------------------------------------


class TestThinkingCapability:
    def test_default_effort(self):
        cap = Thinking()
        assert cap.effort is True

    def test_get_model_settings_default(self):
        cap = Thinking()
        assert cap.get_model_settings() == snapshot(ModelSettings(thinking=True))

    def test_get_model_settings_high(self):
        cap = Thinking(effort='high')
        assert cap.get_model_settings() == snapshot(ModelSettings(thinking='high'))

    def test_get_model_settings_false(self):
        cap = Thinking(effort=False)
        assert cap.get_model_settings() == snapshot(ModelSettings(thinking=False))

    def test_get_model_settings_low(self):
        cap = Thinking(effort='low')
        assert cap.get_model_settings() == snapshot(ModelSettings(thinking='low'))

    @pytest.mark.parametrize('summary', [True, False])
    def test_get_model_settings_summary(self, summary: bool):
        cap = Thinking(effort='high', summary=summary)
        assert cap.get_model_settings() == ModelSettings(thinking='high', thinking_summary=summary)

    def test_summary_unset_leaves_thinking_summary_out(self):
        assert 'thinking_summary' not in (Thinking().get_model_settings() or {})

    def test_from_spec_with_summary(self):
        cap = Thinking.from_spec(summary=True)
        assert isinstance(cap, Thinking)
        assert cap.summary is True

    def test_serialization_name(self):
        assert Thinking.get_serialization_name() == 'Thinking'

    def test_in_capability_types(self):
        assert 'Thinking' in CAPABILITY_TYPES
        assert CAPABILITY_TYPES['Thinking'] is Thinking

    def test_from_spec_default(self):
        cap = Thinking.from_spec()
        assert isinstance(cap, Thinking)
        assert cap.effort is True

    def test_from_spec_with_effort(self):
        cap = Thinking.from_spec(effort='high')
        assert isinstance(cap, Thinking)
        assert cap.effort == 'high'

    def test_agent_from_spec_with_thinking(self):
        agent = Agent.from_spec(
            {
                'model': 'test',
                'capabilities': [
                    {'Thinking': {'effort': 'high'}},
                ],
            }
        )
        assert agent.model is not None

    def test_agent_from_spec_with_thinking_shorthand(self):
        """Thinking with no args can be specified as a bare string."""
        agent = Agent.from_spec(
            {
                'model': 'test',
                'capabilities': ['Thinking'],
            }
        )
        assert agent.model is not None


# ---------------------------------------------------------------------------
# 4. Integration tests
# ---------------------------------------------------------------------------


class TestThinkingIntegration:
    async def test_thinking_setting_produces_output(self):
        """Basic smoke test: agent with thinking=True runs successfully."""
        model = _make_model(supports_thinking=True)
        agent = Agent(model, model_settings=ModelSettings(thinking=True))
        result = await agent.run('test')
        assert result.output == 'ok'

    async def test_capability_flows_through_to_model(self):
        """Thinking capability's model settings flow through to resolved params."""
        captured_params: list[ModelRequestParameters] = []

        def _capture(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
            captured_params.append(info.model_request_parameters)
            return ModelResponse(parts=[TextPart(content='done')])

        model = FunctionModel(
            _capture,
            profile=ModelProfile(supports_thinking=True),
        )
        agent = Agent(model, capabilities=[Thinking(effort='high')])
        result = await agent.run('test')
        assert result.output == 'done'
        assert len(captured_params) == 1
        assert captured_params[0].thinking == 'high'

    async def test_capability_default_effort_flows_through(self):
        """Thinking() with default effort=True flows through."""
        captured_params: list[ModelRequestParameters] = []

        def _capture(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
            captured_params.append(info.model_request_parameters)
            return ModelResponse(parts=[TextPart(content='done')])

        model = FunctionModel(
            _capture,
            profile=ModelProfile(supports_thinking=True),
        )
        agent = Agent(model, capabilities=[Thinking()])
        result = await agent.run('test')
        assert result.output == 'done'
        assert captured_params[0].thinking is True

    async def test_capability_silently_ignored_on_unsupported_model(self):
        """Thinking capability on unsupported model -> params.thinking stays None."""
        captured_params: list[ModelRequestParameters] = []

        def _capture(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
            captured_params.append(info.model_request_parameters)
            return ModelResponse(parts=[TextPart(content='done')])

        model = FunctionModel(
            _capture,
            profile=ModelProfile(supports_thinking=False),
        )
        agent = Agent(model, capabilities=[Thinking(effort='high')])
        result = await agent.run('test')
        assert result.output == 'done'
        assert captured_params[0].thinking is None

    async def test_model_settings_override_with_thinking(self):
        """run-level model_settings with thinking override agent-level capability."""
        captured_params: list[ModelRequestParameters] = []
        captured_settings: list[ModelSettings | None] = []

        def _capture(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
            captured_params.append(info.model_request_parameters)
            captured_settings.append(info.model_settings)
            return ModelResponse(parts=[TextPart(content='done')])

        model = FunctionModel(
            _capture,
            profile=ModelProfile(supports_thinking=True),
        )
        agent = Agent(model, capabilities=[Thinking(effort='low')])
        result = await agent.run('test', model_settings=ModelSettings(thinking='high'))
        assert result.output == 'done'
        # Run-level settings override capability settings via merge_model_settings
        assert captured_params[0].thinking == 'high'

    async def test_thinking_false_capability_on_always_enabled(self):
        """Thinking(effort=False) on always-on model -> passed to the adapter, which maps it to its lowest setting."""
        captured_params: list[ModelRequestParameters] = []

        def _capture(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
            captured_params.append(info.model_request_parameters)
            return ModelResponse(parts=[TextPart(content='done')])

        model = FunctionModel(
            _capture,
            profile=ModelProfile(thinking_always_enabled=True),
        )
        agent = Agent(model, capabilities=[Thinking(effort=False)])
        result = await agent.run('test')
        assert result.output == 'done'
        assert captured_params[0].thinking is False

    async def test_prepare_request_does_not_mutate_model_settings(self):
        """Regression: prepare_request() must not mutate the original model_settings dict."""
        model = _make_model(supports_thinking=True)
        settings = ModelSettings(thinking='high')
        original_keys = set(settings.keys())
        params = ModelRequestParameters()
        model.prepare_request(settings, params)
        assert set(settings.keys()) == original_keys
        assert 'thinking' in settings

    async def test_thinking_stripped_from_model_settings(self):
        """After prepare_request(), returned model_settings should not contain 'thinking'."""
        model = _make_model(supports_thinking=True)
        settings: ModelSettings = {'thinking': 'high', 'max_tokens': 500}
        returned_settings, resolved_params = model.prepare_request(settings, ModelRequestParameters())
        assert returned_settings is not None
        assert 'thinking' not in returned_settings
        assert returned_settings.get('max_tokens') == 500
        assert resolved_params.thinking == 'high'

    async def test_thinking_only_setting_returns_none(self):
        """When thinking is the only model setting, stripping it should return None."""
        model = _make_model(supports_thinking=True)
        settings: ModelSettings = {'thinking': 'high'}
        returned_settings, resolved_params = model.prepare_request(settings, ModelRequestParameters())
        assert returned_settings is None
        assert resolved_params.thinking == 'high'


@pytest.mark.skipif(not google_imports(), reason='google-genai not installed')
class TestGoogleBudgetApiConstraints:
    """Budget values respect the Google API's documented limits."""

    def test_all_budgets_within_flash_range(self):
        """Every effort budget must be within Gemini 2.5 Flash's [0, 24576] range."""
        model = FunctionModel(
            _echo, profile=GoogleModelProfile(supports_thinking=True, google_supports_thinking_level=False)
        )
        for effort in ('minimal', 'low', 'medium', 'high', 'xhigh'):
            params = ModelRequestParameters(thinking=effort)
            result = GoogleModel._translate_thinking(model, {}, params)
            assert result is not None
            budget = result.get('thinking_budget')
            assert budget is not None, f"effort='{effort}' should produce a thinking_budget"
            assert 0 <= budget <= 24576, f"effort='{effort}' budget={budget} exceeds Flash max 24576"

    def test_all_budgets_within_pro_range(self):
        """Every effort budget must be within Gemini 2.5 Pro's [128, 32768] range."""
        model = FunctionModel(
            _echo, profile=GoogleModelProfile(supports_thinking=True, google_supports_thinking_level=False)
        )
        for effort in ('minimal', 'low', 'medium', 'high', 'xhigh'):
            params = ModelRequestParameters(thinking=effort)
            result = GoogleModel._translate_thinking(model, {}, params)
            assert result is not None
            budget = result.get('thinking_budget')
            assert budget is not None, f"effort='{effort}' should produce a thinking_budget"
            assert 128 <= budget <= 32768, f"effort='{effort}' budget={budget} outside Pro range [128, 32768]"

    def test_budgets_are_monotonically_increasing(self):
        """low < medium < high — effort levels should map to increasing budgets."""
        model = FunctionModel(
            _echo, profile=GoogleModelProfile(supports_thinking=True, google_supports_thinking_level=False)
        )
        budgets = {}
        for effort in ('low', 'medium', 'high'):
            params = ModelRequestParameters(thinking=effort)
            result = GoogleModel._translate_thinking(model, {}, params)
            assert result is not None
            budgets[effort] = result.get('thinking_budget')

        assert budgets['low'] is not None
        assert budgets['medium'] is not None
        assert budgets['high'] is not None
        assert budgets['low'] < budgets['medium'] < budgets['high']


class TestProfileThinkingCapabilities:
    """Model profiles correctly detect thinking-capable models."""

    def test_anthropic_profile_thinking_support(self):
        from pydantic_ai.profiles.anthropic import anthropic_model_profile

        # All Anthropic models support thinking in our implementation
        profile = anthropic_model_profile('claude-3-7-sonnet')
        assert profile is not None
        assert profile.get('supports_thinking', False) is True

        profile = anthropic_model_profile('claude-sonnet-4-5')
        assert profile is not None
        assert profile.get('supports_thinking', False) is True

        # Newer models support adaptive thinking
        profile = anthropic_model_profile('claude-sonnet-4-6')
        assert profile is not None
        assert isinstance(profile, dict)
        assert profile.get('anthropic_supports_adaptive_thinking', False) is True

    @pytest.mark.parametrize('model_name', ['claude-opus-4-7', 'claude-opus-4-8'])
    def test_anthropic_profile_thinking_support_opus_47_plus(self, model_name: str):
        from pydantic_ai.profiles.anthropic import anthropic_model_profile

        profile = anthropic_model_profile(model_name)
        assert profile is not None
        assert isinstance(profile, dict)
        assert profile.get('anthropic_supports_adaptive_thinking', False) is True
        assert profile.get('anthropic_supports_xhigh_effort', False) is True
        assert profile.get('anthropic_disallows_budget_thinking', False) is True
        assert profile.get('anthropic_supports_task_budgets', False) is True

    def test_google_profile_thinking_support(self):
        profile = google_model_profile('gemini-2.5-flash')
        assert profile is not None
        assert profile.get('supports_thinking', False) is True
        assert profile.get('thinking_always_enabled', False) is False
        assert profile.get('google_supports_thinking_level') is False

        profile = google_model_profile('gemini-2.5-pro')
        assert profile is not None
        assert profile.get('supports_thinking', False) is True
        assert profile.get('thinking_always_enabled', False) is True
        assert profile.get('google_supports_thinking_level') is False

        profile = google_model_profile('gemini-2.0-flash')
        assert profile is not None
        assert profile.get('supports_thinking', False) is False
        assert profile.get('google_supports_thinking_level') is False

        profile = google_model_profile('gemini-1.5-flash')
        assert profile is not None
        assert profile.get('supports_thinking', False) is False
        assert profile.get('google_supports_thinking_level') is False

        profile = google_model_profile('gemini-3.0-pro')
        assert profile is not None
        assert profile.get('supports_thinking', False) is True
        assert profile.get('thinking_always_enabled', False) is True
        assert profile.get('google_supports_thinking_level') is True

        profile = google_model_profile('gemini-3-flash-preview')
        assert profile is not None
        assert profile.get('supports_thinking', False) is True
        assert profile.get('google_supports_thinking_level') is True

        # Future/unversioned and -latest alias models default to Gemini 3 behaviour
        for name in ('gemini-9-flash', 'gemini-flash-latest', 'gemini-pro-latest'):
            profile = google_model_profile(name)
            assert profile is not None
            assert profile.get('supports_thinking', False) is True
            assert profile.get('google_supports_thinking_level') is True

    def test_openai_profile_thinking_support(self):
        profile = openai_model_profile('o3')
        assert profile is not None
        assert profile.get('supports_thinking', False) is True
        assert profile.get('thinking_always_enabled', False) is True

        profile = openai_model_profile('gpt-4o')
        assert profile is not None
        assert profile.get('supports_thinking', False) is False

    def test_groq_profile_thinking_support(self):
        profile = groq_model_profile('deepseek-r1-distill-llama-70b')
        assert profile is not None
        assert profile.get('supports_thinking', False) is True

        profile = groq_model_profile('llama-3.1-8b-instant')
        assert profile is not None
        assert profile.get('supports_thinking', False) is False

    @pytest.mark.parametrize(
        'model_name',
        [
            'grok-4.3',
            'grok-4.3-latest',
            # Floating alias for the newest Grok, currently 4.3.
            'grok-latest',
            'grok-4-1-fast-reasoning',
            'grok-4-fast-non-reasoning',
            'grok-3',
        ],
    )
    def test_grok_43_profile_thinking_support(self, model_name: str):
        profile = grok_model_profile(model_name)
        assert profile is not None
        assert isinstance(profile, dict)
        assert profile.get('supports_thinking', False) is True
        assert profile.get('grok_reasoning_efforts') == frozenset({'none', 'low', 'medium', 'high'})

    def test_grok_3_mini_profile_thinking_support(self):
        profile = grok_model_profile('grok-3-mini')
        assert profile is not None
        assert isinstance(profile, dict)
        assert profile.get('supports_thinking', False) is True
        assert profile.get('grok_reasoning_efforts') == frozenset({'none', 'low', 'high'})
        assert profile.get('thinking_enabled_by_default', False) is True

    def test_grok_3_mini_latest_profile_keeps_basic_efforts(self):
        """Only the `grok-3-mini` ids verified to take Grok 4.3's efforts get them; other ids keep `low`/`high`."""
        profile = grok_model_profile('grok-3-mini-fast-latest')
        assert profile is not None
        assert profile.get('grok_reasoning_efforts') == frozenset({'low', 'high'})
        assert profile.get('thinking_always_enabled', False) is True

    def test_grok_3_fast_profile_thinking_support(self):
        profile = grok_model_profile('grok-3-fast')
        assert profile is not None
        assert isinstance(profile, dict)
        assert profile.get('supports_thinking', False) is False
        assert profile.get('grok_reasoning_efforts') == frozenset()

    def test_cohere_profile_thinking_support(self):
        profile = cohere_model_profile('command-a-reasoning')
        assert profile is not None
        assert profile.get('supports_thinking', False) is True

    def test_mistral_profile_thinking_support(self):
        profile = mistral_model_profile('magistral-medium')
        assert profile is not None
        assert profile.get('supports_thinking', False) is True
        assert profile.get('thinking_always_enabled', False) is True

    def test_grok_profile_thinking_always_enabled(self):
        """grok-4.5's `reasoning_effort` has no `'none'` value, so the profile is marked always-on and
        `thinking=False` sends its lowest effort; grok-3-mini accepts `'none'`, so it isn't."""
        profile = grok_model_profile('grok-4.5')
        assert profile is not None
        assert profile.get('supports_thinking', False) is True
        assert profile.get('thinking_always_enabled', False) is True

        profile = grok_model_profile('grok-3-mini')
        assert profile is not None
        assert profile.get('thinking_always_enabled', False) is False

        # grok-4 reasoning models reject `reasoning_effort` outright, so the profile
        # leaves thinking unsupported — guarding against accidental promotion to always-on.
        profile = grok_model_profile('grok-4')
        assert profile is not None
        assert profile.get('supports_thinking', False) is False
        assert profile.get('thinking_always_enabled', False) is False

    @pytest.mark.skipif(not bedrock_imports(), reason='bedrock not installed')
    def test_bedrock_openai_variant_thinking_always_enabled(self):
        """Bedrock-Converse rejects `reasoning_effort='none'` for gpt-oss; marked always-on."""
        from pydantic_ai.providers.bedrock import BedrockProvider

        profile = BedrockProvider.model_profile('openai.gpt-oss-120b-1:0')
        assert profile is not None
        assert profile.get('supports_thinking', False) is True
        assert profile.get('thinking_always_enabled', False) is True

    @pytest.mark.skipif(not bedrock_imports(), reason='bedrock not installed')
    @pytest.mark.parametrize(
        ('model_name', 'supports_thinking'),
        [
            ('qwen.qwen3-32b-v1:0', True),
            ('qwen.qwen3-next-80b-a3b', True),
            ('qwen.qwen3-vl-235b-a22b', True),
            ('qwen.qwen3-coder-30b-a3b-v1:0', False),
            ('qwen.qwen3-coder-next', False),
        ],
    )
    def test_bedrock_qwen_variant_thinking_support(self, model_name: str, supports_thinking: bool):
        """Qwen3 on Bedrock-Converse reasons only when asked to and accepts `reasoning_config='none'`, so it can turn
        thinking off. Qwen3-Coder returns no reasoning at any level. Verified live."""
        from pydantic_ai.providers.bedrock import BedrockProvider

        profile = BedrockProvider.model_profile(model_name)
        assert profile is not None
        assert profile.get('supports_thinking', False) is supports_thinking
        assert profile.get('thinking_always_enabled', False) is False


class TestCrossProviderPortability:
    """Same unified settings produce sensible results across providers."""

    @pytest.mark.skipif(
        not (anthropic_imports() and openai_imports() and groq_imports()),
        reason='anthropic, openai, and groq must all be installed',
    )
    def test_same_settings_all_main_providers(self):
        """The same thinking=True + effort='high' should produce non-None results
        on supported models across all providers."""
        thinking_profile = ModelProfile(supports_thinking=True)
        params = ModelRequestParameters(thinking='high')
        settings: ModelSettings = {}

        # Anthropic: budget-based
        result = AnthropicModel._translate_thinking(FunctionModel(_echo, profile=thinking_profile), settings, params)
        assert result is not None

        # OpenAI Chat: direct effort mapping
        result = OpenAIChatModel._translate_thinking(FunctionModel(_echo, profile=thinking_profile), settings, params)
        assert result == 'high'

        # Groq: effort silently ignored, just enables
        result = GroqModel._translate_thinking(FunctionModel(_echo, profile=thinking_profile), settings, params, False)
        assert result == 'parsed'

    def test_unsupported_models_silently_dropped_via_prepare_request(self):
        """thinking settings on unsupported models → not resolved by prepare_request."""
        model = _make_model(supports_thinking=False)
        settings: ModelSettings = {'thinking': 'high'}
        _merged, params = model.prepare_request(settings, ModelRequestParameters())
        assert params.thinking is None

    def test_thinking_false_reaches_adapter_on_always_enabled_models(self):
        """`thinking=False` stays on the params of always-on profiles, so the adapter can send the least thinking
        the model accepts rather than ignoring it. Other values flow through unchanged."""
        model = _make_model(supports_thinking=True, thinking_always_enabled=True)
        _merged, params = model.prepare_request({'thinking': False}, ModelRequestParameters())
        assert params.thinking is False

        _merged, params = model.prepare_request({'thinking': 'high'}, ModelRequestParameters())
        assert params.thinking == 'high'

    @pytest.mark.parametrize(
        'model_name',
        [
            'openai/o3',
            'openai/gpt-5',
            'mistralai/magistral-medium-2509',
            'deepseek/deepseek-r1',
        ],
    )
    def test_thinking_false_sends_lowest_effort_on_always_on_openrouter_routes(self, model_name: str):
        """Aggregator-route consistency: OpenRouter routes to always-on upstream models send their lowest
        effort for `thinking=False`, as the direct route to the same model does, since OpenRouter rejects
        `effort='none'` on them ("Reasoning is mandatory"). `thinking_always_enabled` propagates from the
        sub-profile, no aggregator-specific override required."""
        model = OpenRouterModel(model_name, provider=OpenRouterProvider(api_key='mock-api-key'))
        settings, _params = model.prepare_request({'thinking': False}, ModelRequestParameters())
        extra_body: dict[str, Any] = (settings or {}).get('extra_body') or {}  # type: ignore[assignment]
        assert extra_body.get('reasoning') == {'effort': 'low'}

        settings, _params = model.prepare_request({'thinking': 'high'}, ModelRequestParameters())
        extra_body = (settings or {}).get('extra_body') or {}  # type: ignore[assignment]
        assert extra_body.get('reasoning') == {'effort': 'high', 'enabled': True}


class TestPrepareRequestNoMutationDetailed:
    """prepare_request doesn't leak state across sequential calls."""

    def test_sequential_calls_no_leakage(self):
        """Sequential prepare_request calls don't leak thinking into model._settings."""
        model = _make_model(supports_thinking=True)

        # First call with thinking
        settings1: ModelSettings = {'thinking': True}
        _merged1, params1 = model.prepare_request(settings1, ModelRequestParameters())
        assert params1.thinking is True

        # Second call with False should not see True
        settings2: ModelSettings = {'thinking': False}
        _merged2, params2 = model.prepare_request(settings2, ModelRequestParameters())
        assert params2.thinking is False

    def test_no_settings_after_thinking_call(self):
        """Calling without settings after a thinking call should not carry state."""
        model = _make_model(supports_thinking=True)

        settings1: ModelSettings = {'thinking': 'high'}
        _merged1, params1 = model.prepare_request(settings1, ModelRequestParameters())
        assert params1.thinking == 'high'

        _merged2, params2 = model.prepare_request(None, ModelRequestParameters())
        assert params2.thinking is None


# ---------------------------------------------------------------------------
# Unified `thinking_summary`
# ---------------------------------------------------------------------------
# Unit-pinned like the translation tests above: the cassette matchers don't read the body, so asserting the
# translated field directly is what catches drift. The headline paths are recorded in
# `tests/test_thinking_summary.py`.


@pytest.mark.skipif(not google_imports(), reason='google-genai not installed')
class TestGoogleThinkingSummary:
    """`thinking_summary` as Gemini's `include_thoughts`."""

    @staticmethod
    def _model(**profile: Any) -> FunctionModel:
        return FunctionModel(_echo, profile=GoogleModelProfile(supports_thinking=True, **profile))

    @pytest.mark.parametrize(
        ('profile', 'thinking_summary', 'expected'),
        [
            pytest.param(
                {'google_supports_thinking_level': False, 'thinking_always_enabled': True},
                True,
                {'include_thoughts': True, 'thinking_budget': 128},
                id='2.5-pro-min-budget-true',
            ),
            pytest.param(
                {'google_supports_thinking_level': False, 'thinking_always_enabled': True},
                None,
                {'thinking_budget': 128},
                id='2.5-pro-min-budget-unset',
            ),
            pytest.param(
                {'google_supports_thinking_level': False}, True, {'thinking_budget': 0}, id='2.5-zero-budget-true'
            ),
            pytest.param({}, True, {'include_thoughts': True, 'thinking_level': 'MINIMAL'}, id='3-lowest-level-true'),
            pytest.param({}, None, {'thinking_level': 'MINIMAL'}, id='3-lowest-level-unset'),
            pytest.param(
                {'google_disables_thinking_with_zero_budget': True},
                True,
                {'thinking_budget': 0},
                id='3-zero-budget-true',
            ),
        ],
    )
    def test_thinking_false(self, profile: dict[str, Any], thinking_summary: bool | None, expected: dict[str, Any]):
        """`thinking=False` configs that leave the model thinking include thoughts when asked; a zero budget doesn't."""
        settings: dict[str, Any] = {} if thinking_summary is None else {'thinking_summary': thinking_summary}
        result = GoogleModel._translate_thinking(
            self._model(**profile), settings, ModelRequestParameters(thinking=False)
        )
        assert result == expected

    def test_false_keeps_the_level(self):
        result = GoogleModel._translate_thinking(
            self._model(), {'thinking_summary': False}, ModelRequestParameters(thinking='high')
        )
        assert result == {'include_thoughts': False, 'thinking_level': 'HIGH'}

    def test_false_keeps_the_budget(self):
        result = GoogleModel._translate_thinking(
            self._model(google_supports_thinking_level=False),
            {'thinking_summary': False},
            ModelRequestParameters(thinking='high'),
        )
        assert result == {'include_thoughts': False, 'thinking_budget': 24576}

    def test_false_with_bare_thinking(self):
        result = GoogleModel._translate_thinking(
            self._model(), {'thinking_summary': False}, ModelRequestParameters(thinking=True)
        )
        assert result == {'include_thoughts': False}

    def test_true_on_a_model_that_thinks_by_default(self):
        result = GoogleModel._translate_thinking(
            self._model(thinking_enabled_by_default=True), {'thinking_summary': True}, ModelRequestParameters()
        )
        assert result == {'include_thoughts': True}

    def test_true_on_a_model_that_does_not_think_by_default(self):
        """`gemini-2.5-flash-image` 400s on any thinking config, so nothing is sent where the model doesn't think."""
        result = GoogleModel._translate_thinking(self._model(), {'thinking_summary': True}, ModelRequestParameters())
        assert result is None

    def test_false_without_thinking_sends_nothing(self):
        """Thoughts are left out by default, so there is nothing to ask for."""
        result = GoogleModel._translate_thinking(
            self._model(thinking_enabled_by_default=True), {'thinking_summary': False}, ModelRequestParameters()
        )
        assert result is None

    def test_google_thinking_config_wins(self):
        settings: dict[str, Any] = {'thinking_summary': False, 'google_thinking_config': {'include_thoughts': True}}
        result = GoogleModel._translate_thinking(self._model(), settings, ModelRequestParameters(thinking=True))
        assert result == {'include_thoughts': True}

    @pytest.mark.parametrize(
        ('model_name', 'thinks_by_default'),
        [
            ('gemini-2.5-flash', True),
            ('gemini-2.5-pro', True),
            ('gemini-3.8-flash', True),
            ('gemini-3-pro-image-preview', True),
            ('gemini-2.5-flash-lite', False),
            ('gemini-3.1-flash-lite', False),
            ('gemini-2.5-flash-image', False),
            ('gemini-3.1-flash-image', False),
            ('gemini-2.0-flash', False),
        ],
    )
    def test_profile_thinks_by_default(self, model_name: str, thinks_by_default: bool):
        """Verified live by the thinking tokens a request without a thinking config reports."""
        profile = google_model_profile(model_name)
        assert profile is not None
        assert profile.get('thinking_enabled_by_default', False) is thinks_by_default


@pytest.mark.skipif(not groq_imports(), reason='groq not installed')
class TestGroqThinkingSummary:
    """`thinking_summary` as Groq's `reasoning_format`."""

    @pytest.fixture
    def reasoning_model(self):
        return FunctionModel(_echo, profile=ModelProfile(supports_thinking=True, thinking_always_enabled=True))

    @pytest.mark.parametrize(('thinking_summary', 'fmt'), [(True, 'parsed'), (False, 'hidden')], ids=['true', 'false'])
    def test_without_thinking(self, reasoning_model: FunctionModel, thinking_summary: bool, fmt: str):
        """Groq's reasoning models all reason by default."""
        result = GroqModel._translate_thinking(
            reasoning_model, {'thinking_summary': thinking_summary}, ModelRequestParameters(), False
        )
        assert result == fmt

    def test_false_with_thinking(self, reasoning_model: FunctionModel):
        result = GroqModel._translate_thinking(
            reasoning_model, {'thinking_summary': False}, ModelRequestParameters(thinking='high'), False
        )
        assert result == 'hidden'

    def test_non_reasoning_model_sends_nothing(self):
        """Groq rejects `reasoning_format` on models that don't reason."""
        result = GroqModel._translate_thinking(
            FunctionModel(_echo), {'thinking_summary': False}, ModelRequestParameters(), False
        )
        assert result is groq_NOT_GIVEN

    def test_disabled_reasoning_sends_nothing(self, reasoning_model: FunctionModel):
        result = GroqModel._translate_thinking(
            reasoning_model, {'thinking_summary': True}, ModelRequestParameters(thinking=False), True
        )
        assert result is groq_NOT_GIVEN

    def test_groq_reasoning_format_wins(self, reasoning_model: FunctionModel):
        settings: dict[str, Any] = {'thinking_summary': False, 'groq_reasoning_format': 'raw'}
        assert GroqModel._translate_thinking(reasoning_model, settings, ModelRequestParameters(), False) == 'raw'


# ---------------------------------------------------------------------------
# Every effort level through every provider mapping
# ---------------------------------------------------------------------------

_SKIP_WITHOUT_ANTHROPIC = pytest.mark.skipif(not anthropic_imports(), reason='anthropic not installed')
_SKIP_WITHOUT_GOOGLE = pytest.mark.skipif(not google_imports(), reason='google-genai not installed')
_SKIP_WITHOUT_BEDROCK = pytest.mark.skipif(not bedrock_imports(), reason='boto3 not installed')


@dataclass(frozen=True)
class EffortMapping:
    """How one provider maps each unified effort level, and the value it should produce for each."""

    resolve: Callable[[ThinkingEffort], object]
    expected: dict[str, object]


EFFORT_MAPPINGS = [
    pytest.param(
        EffortMapping(
            lambda level: resolve_anthropic_effort(level, supports_xhigh=True, supports_max=True),
            {'minimal': 'low', 'low': 'low', 'medium': 'medium', 'high': 'high', 'xhigh': 'xhigh', 'max': 'max'},
        ),
        id='anthropic-effort',
    ),
    pytest.param(
        EffortMapping(
            lambda level: resolve_anthropic_effort(level, supports_xhigh=False, supports_max=True),
            {'minimal': 'low', 'low': 'low', 'medium': 'medium', 'high': 'high', 'xhigh': 'max', 'max': 'max'},
        ),
        id='anthropic-effort-without-xhigh',
    ),
    pytest.param(
        EffortMapping(
            lambda level: resolve_anthropic_effort(level, supports_xhigh=False, supports_max=False),
            {'minimal': 'low', 'low': 'low', 'medium': 'medium', 'high': 'high', 'xhigh': 'high', 'max': 'high'},
        ),
        id='anthropic-effort-without-xhigh-or-max',
    ),
    pytest.param(
        EffortMapping(
            lambda level: resolve_anthropic_effort(level, supports_xhigh=True, supports_max=False),
            {'minimal': 'low', 'low': 'low', 'medium': 'medium', 'high': 'high', 'xhigh': 'xhigh', 'max': 'xhigh'},
        ),
        id='anthropic-effort-without-max',
    ),
    pytest.param(
        EffortMapping(
            lambda level: GoogleModel._translate_thinking(
                FunctionModel(_echo, profile=GoogleModelProfile(supports_thinking=True)),
                {},
                ModelRequestParameters(thinking=level),
            ),
            {
                'minimal': {'include_thoughts': True, 'thinking_level': 'MINIMAL'},
                'low': {'include_thoughts': True, 'thinking_level': 'LOW'},
                'medium': {'include_thoughts': True, 'thinking_level': 'MEDIUM'},
                'high': {'include_thoughts': True, 'thinking_level': 'HIGH'},
                'xhigh': {'include_thoughts': True, 'thinking_level': 'HIGH'},
                'max': {'include_thoughts': True, 'thinking_level': 'HIGH'},
            },
        ),
        id='google',
        marks=_SKIP_WITHOUT_GOOGLE,
    ),
    pytest.param(
        EffortMapping(
            lambda level: GoogleModel._translate_thinking(
                FunctionModel(
                    _echo, profile=GoogleModelProfile(supports_thinking=True, google_supports_thinking_level=False)
                ),
                {},
                ModelRequestParameters(thinking=level),
            ),
            {
                'minimal': {'include_thoughts': True, 'thinking_budget': 128},
                'low': {'include_thoughts': True, 'thinking_budget': 2048},
                'medium': {'include_thoughts': True, 'thinking_budget': 8192},
                'high': {'include_thoughts': True, 'thinking_budget': 24576},
                'xhigh': {'include_thoughts': True, 'thinking_budget': 24576},
                'max': {'include_thoughts': True, 'thinking_budget': 24576},
            },
        ),
        id='google-budget',
        marks=_SKIP_WITHOUT_GOOGLE,
    ),
    pytest.param(
        EffortMapping(
            lambda level: GROQ_GPT_OSS_REASONING_EFFORT_MAP[level],
            {'minimal': 'low', 'low': 'low', 'medium': 'medium', 'high': 'high', 'xhigh': 'high', 'max': 'high'},
        ),
        id='groq-gpt-oss',
    ),
    pytest.param(
        EffortMapping(
            lambda level: _MISTRAL_REASONING_EFFORT_MAP[level],
            {'minimal': 'high', 'low': 'high', 'medium': 'high', 'high': 'high', 'xhigh': 'high', 'max': 'high'},
        ),
        id='mistral',
        marks=pytest.mark.skipif(not mistral_imports(), reason='mistral not installed'),
    ),
    pytest.param(
        EffortMapping(
            lambda level: _THINKING_TOKEN_BUDGETS[level],
            {'minimal': 512, 'low': 2048, 'medium': 8192, 'high': 16384, 'xhigh': 31000, 'max': 31000},
        ),
        id='cohere',
        marks=pytest.mark.skipif(not cohere_imports(), reason='cohere not installed'),
    ),
    pytest.param(
        EffortMapping(
            lambda level: _map_reasoning_effort(
                level, GrokModelProfile(grok_reasoning_efforts=frozenset({'low', 'medium', 'high'}))
            ),
            {'minimal': 'low', 'low': 'low', 'medium': 'medium', 'high': 'high', 'xhigh': 'high', 'max': 'high'},
        ),
        id='xai',
        marks=pytest.mark.skipif(not xai_imports(), reason='xai_sdk not installed'),
    ),
    pytest.param(
        EffortMapping(
            lambda level: GoogleInteractionsModel(
                'gemini-3.8-flash', provider=GoogleProvider(api_key=PROBE_KEY)
            )._generation_config({}, ModelRequestParameters(thinking=level)),
            {
                level: {
                    'thinking_level': 'high' if level in ('xhigh', 'max') else 'low' if level == 'minimal' else level,
                    'thinking_summaries': 'auto',
                }
                for level in get_args(ThinkingEffort)
            },
        ),
        id='google-interactions',
        marks=_SKIP_WITHOUT_GOOGLE,
    ),
]


@pytest.mark.parametrize('mapping', EFFORT_MAPPINGS)
def test_every_effort_level_resolves(mapping: EffortMapping):
    """Each provider's mapping of every unified effort level, `'max'` included.

    Not a VCR test: a level-keyed mapping that misses a level still type-checks and only raises `KeyError`
    once a request uses that level, so iterating `ThinkingEffort` here catches a mapping a new level skips.
    """
    assert {level: mapping.resolve(level) for level in get_args(ThinkingEffort)} == mapping.expected


# ---------------------------------------------------------------------------
# 5. Cross-scope precedence warnings
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class _CrossScopeCase:
    """A provider-specific thinking setting probed against unified `thinking` at one scope and across two."""

    id: str
    probe: Callable[[ModelSettings | None], Probe]
    """Builds a probe whose model carries the given `settings=`, sending the settings each probe call passes."""
    setting: Callable[[], ModelSettings]
    """Builds the provider-specific setting: its settings class is imported behind `try_import`, so it can't be built
    at collection time on a shard that lacks the SDK."""
    thinking: ThinkingLevel
    sent: Callable[[dict[str, Any]], object]
    """The part of a probed request that both the setting and `thinking` control."""
    overrides: bool
    marks: pytest.MarkDecorator


_SKIP_WITHOUT_GROQ = pytest.mark.skipif(not groq_imports(), reason='groq not installed')
_SKIP_WITHOUT_XAI = pytest.mark.skipif(not xai_imports(), reason='xai_sdk not installed')


def _bedrock_probe(model_name: str) -> Callable[[ModelSettings | None], Probe]:
    return lambda settings: botocore_probe(
        lambda: BedrockConverseModel(
            model_name,
            provider=BedrockProvider(
                aws_access_key_id=PROBE_KEY, aws_secret_access_key=PROBE_KEY, region_name='us-east-1'
            ),
            settings=settings,
        )
    )


def _bedrock_sent(payload: dict[str, Any]) -> object:
    return json.loads(payload['body']).get('additionalModelRequestFields')


_CROSS_SCOPE_CASES = [
    _CrossScopeCase(
        'openai-chat-reasoning-effort',
        lambda s: http_probe(
            lambda c: OpenAIChatModel('gpt-5', provider=OpenAIProvider(api_key=PROBE_KEY, http_client=c), settings=s)
        ),
        lambda: OpenAIChatModelSettings(openai_reasoning_effort='high'),
        'low',
        lambda p: p['body'].get('reasoning_effort'),
        overrides=True,
        marks=_SKIP_WITHOUT_OPENAI,
    ),
    _CrossScopeCase(
        'openai-responses-reasoning-effort',
        lambda s: http_probe(
            lambda c: OpenAIResponsesModel(
                'gpt-5', provider=OpenAIProvider(api_key=PROBE_KEY, http_client=c), settings=s
            )
        ),
        lambda: OpenAIResponsesModelSettings(openai_reasoning_effort='high'),
        'low',
        lambda p: p['body'].get('reasoning'),
        overrides=True,
        marks=_SKIP_WITHOUT_OPENAI,
    ),
    _CrossScopeCase(
        'anthropic-thinking',
        lambda s: http_probe(
            lambda c: AnthropicModel(
                'claude-sonnet-4-5', provider=AnthropicProvider(api_key=PROBE_KEY, http_client=c), settings=s
            )
        ),
        lambda: AnthropicModelSettings(anthropic_thinking={'type': 'enabled', 'budget_tokens': 5000}),
        'low',
        lambda p: p['body'].get('thinking'),
        overrides=True,
        marks=_SKIP_WITHOUT_ANTHROPIC,
    ),
    _CrossScopeCase(
        # Only the effort is replaced: the thinking budget still follows `thinking`.
        'anthropic-effort',
        lambda s: http_probe(
            lambda c: AnthropicModel(
                'claude-opus-4-5', provider=AnthropicProvider(api_key=PROBE_KEY, http_client=c), settings=s
            )
        ),
        lambda: AnthropicModelSettings(anthropic_effort='high'),
        'low',
        lambda p: p['body']['output_config']['effort'],
        overrides=True,
        marks=_SKIP_WITHOUT_ANTHROPIC,
    ),
    _CrossScopeCase(
        # Without effort support `thinking` maps to a budget alone, which an explicit effort leaves in place.
        'anthropic-effort-unsupported',
        lambda s: http_probe(
            lambda c: AnthropicModel(
                'claude-sonnet-4-5', provider=AnthropicProvider(api_key=PROBE_KEY, http_client=c), settings=s
            )
        ),
        lambda: AnthropicModelSettings(anthropic_effort='high'),
        'low',
        lambda p: p['body'].get('thinking'),
        overrides=False,
        marks=_SKIP_WITHOUT_ANTHROPIC,
    ),
    _CrossScopeCase(
        'google-thinking-config',
        lambda s: http_probe(
            lambda c: GoogleModel(
                'gemini-2.5-flash', provider=GoogleProvider(api_key=PROBE_KEY, http_client=c), settings=s
            )
        ),
        lambda: GoogleModelSettings(google_thinking_config={'thinking_budget': 1000}),
        'low',
        lambda p: p['body']['generationConfig'].get('thinkingConfig'),
        overrides=True,
        marks=_SKIP_WITHOUT_GOOGLE,
    ),
    _CrossScopeCase(
        'groq-reasoning-format',
        lambda s: legacy_http_probe(
            lambda c: GroqModel('qwen/qwen3-32b', provider=GroqProvider(api_key=PROBE_KEY, http_client=c), settings=s)
        ),
        lambda: GroqModelSettings(groq_reasoning_format='raw'),
        'low',
        lambda p: p['body'].get('reasoning_format'),
        overrides=True,
        marks=_SKIP_WITHOUT_GROQ,
    ),
    _CrossScopeCase(
        # qwen3 disables reasoning through `reasoning_effort='none'`, which Groq lets win over any format.
        'groq-reasoning-format-qwen3-disabled',
        lambda s: legacy_http_probe(
            lambda c: GroqModel('qwen/qwen3-32b', provider=GroqProvider(api_key=PROBE_KEY, http_client=c), settings=s)
        ),
        lambda: GroqModelSettings(groq_reasoning_format='raw'),
        False,
        lambda p: p['body'].get('reasoning_effort'),
        overrides=False,
        marks=_SKIP_WITHOUT_GROQ,
    ),
    _CrossScopeCase(
        # Only the effort is replaced: the reasoning format still follows `thinking`.
        'groq-reasoning-effort',
        lambda s: legacy_http_probe(
            lambda c: GroqModel(
                'openai/gpt-oss-120b', provider=GroqProvider(api_key=PROBE_KEY, http_client=c), settings=s
            )
        ),
        lambda: GroqModelSettings(groq_reasoning_effort='high'),
        'low',
        lambda p: p['body'].get('reasoning_effort'),
        overrides=True,
        marks=_SKIP_WITHOUT_GROQ,
    ),
    _CrossScopeCase(
        # qwen3 has no graded effort, but an explicit `'none'` disables the reasoning `thinking` enables.
        'groq-qwen3-reasoning-effort-none',
        lambda s: legacy_http_probe(
            lambda c: GroqModel('qwen/qwen3-32b', provider=GroqProvider(api_key=PROBE_KEY, http_client=c), settings=s)
        ),
        lambda: GroqModelSettings(groq_reasoning_effort='none'),
        'high',
        lambda p: p['body'].get('reasoning_effort'),
        overrides=True,
        marks=_SKIP_WITHOUT_GROQ,
    ),
    _CrossScopeCase(
        # Any other qwen3 effort keeps the reasoning `thinking` enables.
        'groq-qwen3-reasoning-effort-default',
        lambda s: legacy_http_probe(
            lambda c: GroqModel('qwen/qwen3-32b', provider=GroqProvider(api_key=PROBE_KEY, http_client=c), settings=s)
        ),
        lambda: GroqModelSettings(groq_reasoning_effort='default'),
        'high',
        lambda p: p['body'].get('reasoning_effort') == 'none',
        overrides=False,
        marks=_SKIP_WITHOUT_GROQ,
    ),
    _CrossScopeCase(
        'bedrock-anthropic-thinking',
        _bedrock_probe('anthropic.claude-sonnet-4-5-20250929-v1:0'),
        lambda: BedrockModelSettings(
            bedrock_additional_model_requests_fields={'thinking': {'type': 'enabled', 'budget_tokens': 5000}}
        ),
        'low',
        _bedrock_sent,
        overrides=True,
        marks=_SKIP_WITHOUT_BEDROCK,
    ),
    _CrossScopeCase(
        # Adaptive Claude takes the effort an effort-level `thinking` maps to from `output_config`.
        'bedrock-anthropic-output-config',
        _bedrock_probe('us.anthropic.claude-sonnet-4-6'),
        lambda: BedrockModelSettings(bedrock_additional_model_requests_fields={'output_config': {'effort': 'low'}}),
        'high',
        lambda p: json.loads(p['body'])['additionalModelRequestFields']['output_config'],
        overrides=True,
        marks=_SKIP_WITHOUT_BEDROCK,
    ),
    _CrossScopeCase(
        # Budget-based Claude maps `thinking` to `thinking` alone, which an explicit `output_config` leaves in place.
        'bedrock-anthropic-output-config-without-effort',
        _bedrock_probe('anthropic.claude-sonnet-4-5-20250929-v1:0'),
        lambda: BedrockModelSettings(bedrock_additional_model_requests_fields={'output_config': {'effort': 'low'}}),
        'high',
        lambda p: json.loads(p['body'])['additionalModelRequestFields']['thinking'],
        overrides=False,
        marks=_SKIP_WITHOUT_BEDROCK,
    ),
    _CrossScopeCase(
        'bedrock-openai-reasoning-effort',
        _bedrock_probe('openai.gpt-oss-120b-1:0'),
        lambda: BedrockModelSettings(bedrock_additional_model_requests_fields={'reasoning_effort': 'high'}),
        'low',
        _bedrock_sent,
        overrides=True,
        marks=_SKIP_WITHOUT_BEDROCK,
    ),
    _CrossScopeCase(
        'bedrock-openai-responses-reasoning',
        _bedrock_probe('us.openai.gpt-5.6-luna'),
        lambda: BedrockModelSettings(bedrock_additional_model_requests_fields={'reasoning': {'effort': 'high'}}),
        'low',
        _bedrock_sent,
        overrides=True,
        marks=_SKIP_WITHOUT_BEDROCK,
    ),
    _CrossScopeCase(
        'bedrock-qwen-reasoning-config',
        _bedrock_probe('qwen.qwen3-32b-v1:0'),
        lambda: BedrockModelSettings(bedrock_additional_model_requests_fields={'reasoning_config': 'high'}),
        'low',
        _bedrock_sent,
        overrides=True,
        marks=_SKIP_WITHOUT_BEDROCK,
    ),
    _CrossScopeCase(
        'bedrock-xai-reasoning',
        _bedrock_probe('us.xai.grok-4.7'),
        lambda: BedrockModelSettings(bedrock_additional_model_requests_fields={'reasoning': {'effort': 'high'}}),
        'low',
        _bedrock_sent,
        overrides=True,
        marks=_SKIP_WITHOUT_BEDROCK,
    ),
    _CrossScopeCase(
        'bedrock-zai-reasoning-effort',
        _bedrock_probe('zai.glm-5'),
        lambda: BedrockModelSettings(bedrock_additional_model_requests_fields={'reasoning_effort': 'low'}),
        'high',
        _bedrock_sent,
        overrides=True,
        marks=_SKIP_WITHOUT_BEDROCK,
    ),
    _CrossScopeCase(
        'bedrock-deepseek-reasoning-effort',
        _bedrock_probe('deepseek.v3.2'),
        lambda: BedrockModelSettings(bedrock_additional_model_requests_fields={'reasoning_effort': 'low'}),
        'high',
        _bedrock_sent,
        overrides=True,
        marks=_SKIP_WITHOUT_BEDROCK,
    ),
    _CrossScopeCase(
        'openrouter-reasoning',
        lambda s: http_probe(
            lambda c: OpenRouterModel(
                'openai/gpt-5', provider=OpenRouterProvider(api_key=PROBE_KEY, http_client=c), settings=s
            )
        ),
        lambda: OpenRouterModelSettings(openrouter_reasoning={'effort': 'high'}),
        'low',
        lambda p: p['body'].get('reasoning'),
        overrides=True,
        marks=_SKIP_WITHOUT_OPENAI,
    ),
    _CrossScopeCase(
        # Sent beside the unified mapping, which still goes out unchanged.
        'openrouter-openai-reasoning-effort',
        lambda s: http_probe(
            lambda c: OpenRouterModel(
                'openai/gpt-5', provider=OpenRouterProvider(api_key=PROBE_KEY, http_client=c), settings=s
            )
        ),
        lambda: OpenAIChatModelSettings(openai_reasoning_effort='high'),
        'low',
        lambda p: p['body'].get('reasoning'),
        overrides=False,
        marks=_SKIP_WITHOUT_OPENAI,
    ),
    _CrossScopeCase(
        'xai-reasoning-effort',
        lambda s: xai_sdk_probe(
            lambda client: XaiModel('grok-3-mini', provider=XaiProvider(xai_client=client), settings=s)
        ),
        lambda: XaiModelSettings(xai_reasoning_effort='high'),
        'low',
        lambda p: p.get('reasoning_effort'),
        overrides=True,
        marks=_SKIP_WITHOUT_XAI,
    ),
    _CrossScopeCase(
        # Cerebras reasons by default and sends no effort for an enabled `thinking`, so an explicit one wins.
        'cerebras-reasoning-effort',
        lambda s: http_probe(
            lambda c: CerebrasModel(
                'zai-glm-4.7', provider=CerebrasProvider(api_key=PROBE_KEY, http_client=c), settings=s
            )
        ),
        lambda: OpenAIChatModelSettings(openai_reasoning_effort='low'),
        'high',
        lambda p: p['body'].get('reasoning_effort'),
        overrides=True,
        marks=_SKIP_WITHOUT_OPENAI,
    ),
    _CrossScopeCase(
        # `thinking=False` is sent as `reasoning_effort='none'`, replacing the explicit effort.
        'cerebras-thinking-disabled',
        lambda s: http_probe(
            lambda c: CerebrasModel(
                'zai-glm-4.7', provider=CerebrasProvider(api_key=PROBE_KEY, http_client=c), settings=s
            )
        ),
        lambda: OpenAIChatModelSettings(openai_reasoning_effort='high'),
        False,
        lambda p: p['body'].get('reasoning_effort'),
        overrides=False,
        marks=_SKIP_WITHOUT_OPENAI,
    ),
    _CrossScopeCase(
        'snowflake-claude-reasoning',
        lambda s: http_probe(
            lambda c: SnowflakeModel(
                'claude-sonnet-4-5',
                provider=SnowflakeProvider(account='probe', token=PROBE_KEY, http_client=c),
                settings=s,
            )
        ),
        lambda: SnowflakeModelSettings(snowflake_reasoning={'effort': 'high'}),
        'low',
        lambda p: p['body'].get('reasoning'),
        overrides=True,
        marks=_SKIP_WITHOUT_OPENAI,
    ),
    _CrossScopeCase(
        'snowflake-openai-reasoning-effort',
        lambda s: http_probe(
            lambda c: SnowflakeModel(
                'openai-gpt-5', provider=SnowflakeProvider(account='probe', token=PROBE_KEY, http_client=c), settings=s
            )
        ),
        lambda: OpenAIChatModelSettings(openai_reasoning_effort='high'),
        'low',
        lambda p: p['body'].get('reasoning_effort'),
        overrides=True,
        marks=_SKIP_WITHOUT_OPENAI,
    ),
    _CrossScopeCase(
        # Z.AI maps `thinking` to `extra_body.thinking` and never sends `openai_reasoning_effort`.
        'zai-openai-reasoning-effort',
        lambda s: http_probe(
            lambda c: ZaiModel('glm-4.6', provider=ZaiProvider(api_key=PROBE_KEY, http_client=c), settings=s)
        ),
        lambda: OpenAIChatModelSettings(openai_reasoning_effort='high'),
        'low',
        lambda p: (p['body'].get('thinking'), p['body'].get('reasoning_effort')),
        overrides=False,
        marks=_SKIP_WITHOUT_OPENAI,
    ),
]


async def _send(probe: Probe, settings: ModelSettings) -> tuple[dict[str, Any], list[str]]:
    """The probed request, and any cross-scope precedence warnings it raised."""
    # The probe records the warnings its request raises; `always` keeps the suite's `error` filter from aborting it.
    with warnings.catch_warnings():
        warnings.simplefilter('always')
        result = await probe(settings)
    assert result.payload is not None
    return json.loads(result.payload), [
        m for m in result.observed.warning_messages if 'takes precedence over `thinking' in m
    ]


@pytest.mark.parametrize('case', [pytest.param(c, id=c.id, marks=c.marks) for c in _CROSS_SCOPE_CASES])
async def test_cross_scope_thinking_override_warning_matches_the_wire(
    case: _CrossScopeCase, allow_model_requests: None
):
    """A model's setting warns over a request's `thinking` exactly when, at one scope, it changes what `thinking` sends.

    Not a VCR test, for the reason `tests/models/test_model_settings_support.py` gives: a frozen recording keeps
    matching after an adapter changes what it sends, and this pins each adapter's precedence against its own wire.
    """
    setting = case.setting()
    key = next(iter(setting))
    thinking = ModelSettings(thinking=case.thinking)
    same_scope = case.probe(None)
    sent_thinking, _ = await _send(same_scope, thinking)
    sent_setting, _ = await _send(same_scope, setting)
    sent_both, same_scope_warnings = await _send(same_scope, {**setting, **thinking})
    _, cross_scope_warnings = await _send(case.probe(setting), thinking)

    assert same_scope_warnings == []
    if case.overrides:
        assert case.sent(sent_both) == case.sent(sent_setting) != case.sent(sent_thinking)
        assert cross_scope_warnings == [
            f"`{key}` from the model's `settings` takes precedence over `thinking={case.thinking!r}` from the "
            f"request's `model_settings`. Set `{key}` in the request's `model_settings` instead of `thinking`, or "
            "remove it from the model's `settings`."
        ]
    else:
        assert case.sent(sent_both) == case.sent(sent_thinking)
        assert cross_scope_warnings == []


def _vllm_probe(settings: ModelSettings | None) -> Probe:
    return http_probe(
        lambda c: OpenAIChatModel(
            'qwen3',
            provider=VLLMProvider(base_url='http://localhost:8000/v1', api_key=PROBE_KEY, http_client=c),
            settings=settings,
        )
    )


_CROSS_SCOPE_SUMMARY_CASES = [
    _CrossScopeCase(
        'anthropic-thinking-display',
        lambda s: http_probe(
            lambda c: AnthropicModel(
                'claude-opus-5-5', provider=AnthropicProvider(api_key=PROBE_KEY, http_client=c), settings=s
            )
        ),
        lambda: AnthropicModelSettings(anthropic_thinking_display='omitted'),
        True,
        lambda p: p['body'].get('thinking'),
        overrides=True,
        marks=_SKIP_WITHOUT_ANTHROPIC,
    ),
    _CrossScopeCase(
        'anthropic-thinking',
        lambda s: http_probe(
            lambda c: AnthropicModel(
                'claude-opus-5-5', provider=AnthropicProvider(api_key=PROBE_KEY, http_client=c), settings=s
            )
        ),
        lambda: AnthropicModelSettings(anthropic_thinking={'type': 'adaptive'}),
        True,
        lambda p: p['body'].get('thinking'),
        overrides=True,
        marks=_SKIP_WITHOUT_ANTHROPIC,
    ),
    _CrossScopeCase(
        'google-thinking-config',
        lambda s: http_probe(
            lambda c: GoogleModel(
                'gemini-2.5-flash', provider=GoogleProvider(api_key=PROBE_KEY, http_client=c), settings=s
            )
        ),
        lambda: GoogleModelSettings(google_thinking_config={'thinking_budget': 1000}),
        True,
        lambda p: p['body']['generationConfig'].get('thinkingConfig'),
        overrides=True,
        marks=_SKIP_WITHOUT_GOOGLE,
    ),
    _CrossScopeCase(
        'groq-reasoning-format',
        lambda s: legacy_http_probe(
            lambda c: GroqModel(
                'openai/gpt-oss-20b', provider=GroqProvider(api_key=PROBE_KEY, http_client=c), settings=s
            )
        ),
        lambda: GroqModelSettings(groq_reasoning_format='hidden'),
        True,
        lambda p: p['body'].get('reasoning_format'),
        overrides=True,
        marks=_SKIP_WITHOUT_GROQ,
    ),
    _CrossScopeCase(
        'openai-responses-reasoning-summary',
        lambda s: http_probe(
            lambda c: OpenAIResponsesModel(
                'gpt-5', provider=OpenAIProvider(api_key=PROBE_KEY, http_client=c), settings=s
            )
        ),
        lambda: OpenAIResponsesModelSettings(openai_reasoning_summary='detailed'),
        True,
        lambda p: p['body'].get('reasoning', {}).get('summary'),
        overrides=True,
        marks=_SKIP_WITHOUT_OPENAI,
    ),
    _CrossScopeCase(
        # The effort sits beside the summary, so it doesn't replace what `thinking_summary` sends.
        'openai-responses-reasoning-effort',
        lambda s: http_probe(
            lambda c: OpenAIResponsesModel(
                'gpt-5', provider=OpenAIProvider(api_key=PROBE_KEY, http_client=c), settings=s
            )
        ),
        lambda: OpenAIResponsesModelSettings(openai_reasoning_effort='high'),
        True,
        lambda p: p['body'].get('reasoning', {}).get('summary'),
        overrides=False,
        marks=_SKIP_WITHOUT_OPENAI,
    ),
    _CrossScopeCase(
        'openrouter-reasoning',
        lambda s: http_probe(
            lambda c: OpenRouterModel(
                'openai/gpt-5', provider=OpenRouterProvider(api_key=PROBE_KEY, http_client=c), settings=s
            )
        ),
        lambda: OpenRouterModelSettings(openrouter_reasoning={'effort': 'low'}),
        False,
        lambda p: p['body'].get('reasoning'),
        overrides=True,
        marks=_SKIP_WITHOUT_OPENAI,
    ),
    _CrossScopeCase(
        # `thinking_summary=True` isn't translated on OpenRouter, so there's nothing to replace.
        'openrouter-reasoning-true',
        lambda s: http_probe(
            lambda c: OpenRouterModel(
                'openai/gpt-5', provider=OpenRouterProvider(api_key=PROBE_KEY, http_client=c), settings=s
            )
        ),
        lambda: OpenRouterModelSettings(openrouter_reasoning={'effort': 'low'}),
        True,
        lambda p: p['body'].get('reasoning', {}).get('exclude'),
        overrides=False,
        marks=_SKIP_WITHOUT_OPENAI,
    ),
    _CrossScopeCase(
        'vllm-include-reasoning',
        _vllm_probe,
        lambda: ModelSettings(extra_body={'include_reasoning': True}),
        False,
        lambda p: p['body'].get('include_reasoning') is False,
        overrides=True,
        marks=_SKIP_WITHOUT_OPENAI,
    ),
    _CrossScopeCase(
        # Only `False` is translated, so a `True` has nothing to be replaced.
        'vllm-include-reasoning-true',
        _vllm_probe,
        lambda: ModelSettings(extra_body={'include_reasoning': True}),
        True,
        lambda p: p['body'].get('include_reasoning') is False,
        overrides=False,
        marks=_SKIP_WITHOUT_OPENAI,
    ),
    _CrossScopeCase(
        'vllm-unrelated-extra-body',
        _vllm_probe,
        lambda: ModelSettings(extra_body={'top_k': 5}),
        False,
        lambda p: p['body'].get('include_reasoning') is False,
        overrides=False,
        marks=_SKIP_WITHOUT_OPENAI,
    ),
    _CrossScopeCase(
        'bedrock-anthropic-thinking-display',
        _bedrock_probe('us.anthropic.claude-opus-5-5'),
        lambda: BedrockModelSettings(bedrock_thinking_display='omitted'),
        True,
        _bedrock_sent,
        overrides=True,
        marks=_SKIP_WITHOUT_BEDROCK,
    ),
    _CrossScopeCase(
        'bedrock-anthropic-thinking',
        _bedrock_probe('us.anthropic.claude-opus-5-5'),
        lambda: BedrockModelSettings(bedrock_additional_model_requests_fields={'thinking': {'type': 'adaptive'}}),
        True,
        _bedrock_sent,
        overrides=True,
        marks=_SKIP_WITHOUT_BEDROCK,
    ),
    _CrossScopeCase(
        'bedrock-openai-include-reasoning',
        _bedrock_probe('openai.gpt-oss-120b-1:0'),
        lambda: BedrockModelSettings(bedrock_additional_model_requests_fields={'include_reasoning': True}),
        False,
        _bedrock_sent,
        overrides=True,
        marks=_SKIP_WITHOUT_BEDROCK,
    ),
    _CrossScopeCase(
        'bedrock-openai-responses-reasoning',
        _bedrock_probe('us.openai.gpt-5.6-luna'),
        lambda: BedrockModelSettings(bedrock_additional_model_requests_fields={'reasoning': {'effort': 'low'}}),
        True,
        _bedrock_sent,
        overrides=True,
        marks=_SKIP_WITHOUT_BEDROCK,
    ),
    _CrossScopeCase(
        # GPT-5.6 and GPT-6 only take `True`, so a `False` has nothing to be replaced.
        'bedrock-openai-responses-reasoning-false',
        _bedrock_probe('us.openai.gpt-5.6-luna'),
        lambda: BedrockModelSettings(bedrock_additional_model_requests_fields={'reasoning': {'effort': 'low'}}),
        False,
        lambda p: json.loads(p['body']).get('additionalModelRequestFields', {}).get('reasoning', {}).get('summary'),
        overrides=False,
        marks=_SKIP_WITHOUT_BEDROCK,
    ),
]


@pytest.mark.parametrize('case', [pytest.param(c, id=c.id, marks=c.marks) for c in _CROSS_SCOPE_SUMMARY_CASES])
async def test_cross_scope_thinking_summary_override_warning_matches_the_wire(
    case: _CrossScopeCase, allow_model_requests: None
):
    """A model's setting warns over a request's `thinking_summary` exactly when, at one scope, it changes what's sent.

    The `thinking_summary` counterpart of `test_cross_scope_thinking_override_warning_matches_the_wire`.
    """
    setting = case.setting()
    key = next(iter(setting))
    summary = ModelSettings(thinking_summary=bool(case.thinking))
    same_scope = case.probe(None)
    sent_summary, _ = await _send(same_scope, summary)
    sent_setting, _ = await _send(same_scope, setting)
    sent_both, same_scope_warnings = await _send(same_scope, {**setting, **summary})
    _, cross_scope_warnings = await _send(case.probe(setting), summary)

    assert same_scope_warnings == []
    if case.overrides:
        assert case.sent(sent_both) == case.sent(sent_setting) != case.sent(sent_summary)
        assert cross_scope_warnings == [
            f"`{key}` from the model's `settings` takes precedence over `thinking_summary={bool(case.thinking)!r}` "
            f"from the request's `model_settings`. Set `{key}` in the request's `model_settings` instead of "
            "`thinking_summary`, or remove it from the model's `settings`."
        ]
    else:
        assert case.sent(sent_both) == case.sent(sent_summary)
        assert cross_scope_warnings == []


@pytest.mark.skipif(not bedrock_imports(), reason='boto3 not installed')
@pytest.mark.parametrize(
    ('variant', 'settings'),
    [
        # gpt-oss only takes `False`, so a `True` has nothing to be replaced.
        ('openai', {'thinking_summary': True, 'bedrock_additional_model_requests_fields': {'include_reasoning': True}}),
        ('openai', {'bedrock_thinking_display': 'omitted'}),
        ('qwen', {'bedrock_additional_model_requests_fields': {'reasoning_config': 'high'}}),
    ],
)
def test_bedrock_settings_not_overriding_thinking_summary(variant: Any, settings: dict[str, Any]):
    """The Bedrock settings that leave `thinking_summary` alone, so nothing warns.

    Not a wire test: on these variants `thinking_summary` sends nothing, so there's no field for
    `test_cross_scope_thinking_summary_override_warning_matches_the_wire` to compare. The overriding cases are there.
    """
    model = _bedrock_model(BedrockModelProfile(bedrock_thinking_variant=variant, supports_thinking=True))
    assert model._settings_overriding_thinking_summary(settings) == ()


async def test_thinking_summary_on_a_model_without_a_switch_is_silent(allow_model_requests: None):
    """A model class with no readable-thinking switch names no setting, so nothing warns."""
    model = FunctionModel(_echo, settings=ModelSettings(extra_body={'include_reasoning': True}))
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        await Agent(model).run('Hi', model_settings=ModelSettings(thinking_summary=False))
    assert [str(w.message) for w in caught if issubclass(w.category, UserWarning)] == []


def _mock_openai_chat(model_name: str, settings: ModelSettings) -> tuple[OpenAIChatModel, AsyncOpenAI]:
    client = MockOpenAI.create_mock(completion_message(ChatCompletionMessage(content='4', role='assistant')))
    return OpenAIChatModel(model_name, provider=OpenAIProvider(openai_client=client), settings=settings), client


def override_warnings(caught: list[warnings.WarningMessage]) -> list[str]:
    """The `UserWarning`s a run emitted, except the `DeprecatedModelWarning` for `gpt-5`."""
    return [
        str(w.message)
        for w in caught
        if issubclass(w.category, UserWarning) and w.category is not DeprecatedModelWarning
    ]


@pytest.mark.skipif(not openai_imports(), reason='openai not installed')
class TestCrossScopeThinkingOverrideWarning:
    """Which agent layers the warning names. The per-adapter precedence is pinned against the wire above.

    A mocked client stands in for recordings: the warning is decided before any request goes out, and the recorded
    runs in `tests/test_thinking_wire_contract.py` already pin the model, agent and direct-request scopes. Assertions
    keep only `UserWarning`s, since `simplefilter('always')` also records a `ResourceWarning` for any socket another
    test left for the garbage collector, and leave out the `DeprecatedModelWarning` for `gpt-5`, which
    `replay_deprecated_models` otherwise ignores.
    """

    async def test_agent_thinking_overridden_by_model_setting(self, allow_model_requests: None):
        model, client = _mock_openai_chat('gpt-5', OpenAIChatModelSettings(openai_reasoning_effort='low'))
        agent = Agent(model, model_settings=ModelSettings(thinking='high'))
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter('always')
            await agent.run('What is 2+2?')
        assert override_warnings(caught) == [
            "`openai_reasoning_effort` from the model's `settings` takes precedence over `thinking='high'` "
            "from the agent's `model_settings`. Set `openai_reasoning_effort` in the agent's `model_settings` "
            "instead of `thinking`, or remove it from the model's `settings`."
        ]
        assert get_mock_chat_completion_kwargs(client)[0]['reasoning_effort'] == 'low'

    async def test_wrapped_model_setting_overriding_run_thinking(self, allow_model_requests: None):
        model, _ = _mock_openai_chat('gpt-5', OpenAIChatModelSettings(openai_reasoning_effort='low'))
        agent = Agent(WrapperModel(model))
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter('always')
            await agent.run('What is 2+2?', model_settings=ModelSettings(thinking='high'))
        assert override_warnings(caught) == [
            "`openai_reasoning_effort` from the model's `settings` takes precedence over `thinking='high'` "
            "from the run's `model_settings`. Set `openai_reasoning_effort` in the run's `model_settings` "
            "instead of `thinking`, or remove it from the model's `settings`."
        ]

    async def test_fallback_child_setting_overriding_run_thinking(self, allow_model_requests: None):
        """A `FallbackModel` has no settings of its own, so its child checks its own as for a direct request."""
        model, client = _mock_openai_chat('gpt-5', OpenAIChatModelSettings(openai_reasoning_effort='low'))
        agent = Agent(FallbackModel(model))
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter('always')
            await agent.run('What is 2+2?', model_settings=ModelSettings(thinking='high'))
        assert override_warnings(caught) == [
            "`openai_reasoning_effort` from the model's `settings` takes precedence over `thinking='high'` "
            "from the request's `model_settings`. Set `openai_reasoning_effort` in the request's `model_settings` "
            "instead of `thinking`, or remove it from the model's `settings`."
        ]
        assert get_mock_chat_completion_kwargs(client)[0]['reasoning_effort'] == 'low'

    async def test_fallback_child_setting_overriding_run_thinking_summary(self, allow_model_requests: None):
        """As for `thinking`: the child warns once, not again from `FallbackModel`'s dry-run `prepare_request`."""
        client = MockOpenAI.create_mock(completion_message(ChatCompletionMessage(content='4', role='assistant')))
        model = OpenAIChatModel(
            'qwen3',
            provider=VLLMProvider(openai_client=client),
            settings=OpenAIChatModelSettings(extra_body={'include_reasoning': True}),
        )
        agent = Agent(FallbackModel(model))
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter('always')
            await agent.run('What is 2+2?', model_settings=ModelSettings(thinking_summary=False))
        assert [str(w.message) for w in caught if issubclass(w.category, UserWarning)] == [
            "`extra_body` from the model's `settings` takes precedence over `thinking_summary=False` "
            "from the request's `model_settings`. Set `extra_body` in the request's `model_settings` "
            "instead of `thinking_summary`, or remove it from the model's `settings`."
        ]
        assert get_mock_chat_completion_kwargs(client)[0]['extra_body'] == {'include_reasoning': True}

    async def test_fallback_agent_setting_overriding_run_thinking(self, allow_model_requests: None):
        """The agent's layers reach each model a `FallbackModel` may use."""
        model, client = _mock_openai_chat('gpt-5', ModelSettings())
        agent = Agent(FallbackModel(model), model_settings=OpenAIChatModelSettings(openai_reasoning_effort='low'))
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter('always')
            await agent.run('What is 2+2?', model_settings=ModelSettings(thinking='high'))
        assert override_warnings(caught) == [
            "`openai_reasoning_effort` from the agent's `model_settings` takes precedence over `thinking='high'` "
            "from the run's `model_settings`. Set `openai_reasoning_effort` in the run's `model_settings` "
            "instead of `thinking`, or remove it from the agent's `model_settings`."
        ]
        assert get_mock_chat_completion_kwargs(client)[0]['reasoning_effort'] == 'low'

    async def test_override_thinking_overridden_by_model_setting(self, allow_model_requests: None):
        model, _ = _mock_openai_chat('gpt-5', OpenAIChatModelSettings(openai_reasoning_effort='low'))
        agent = Agent(model)
        with (
            agent.override(model_settings=ModelSettings(thinking='high')),
            warnings.catch_warnings(record=True) as caught,
        ):
            warnings.simplefilter('always')
            await agent.run('What is 2+2?')
        assert override_warnings(caught) == [
            "`openai_reasoning_effort` from the model's `settings` takes precedence over `thinking='high'` "
            'from `override(model_settings=...)`. Set `openai_reasoning_effort` in `override(model_settings=...)` '
            "instead of `thinking`, or remove it from the model's `settings`."
        ]

    async def test_thinking_capability_overridden_by_model_setting(self, allow_model_requests: None):
        model, client = _mock_openai_chat('gpt-5', OpenAIChatModelSettings(openai_reasoning_effort='low'))
        agent = Agent(model, capabilities=[Thinking(effort='high')])
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter('always')
            await agent.run('What is 2+2?')
        assert override_warnings(caught) == [
            "`openai_reasoning_effort` from the model's `settings` takes precedence over `thinking='high'` "
            "from a capability. Remove `openai_reasoning_effort` from the model's `settings` to apply `thinking`."
        ]
        assert get_mock_chat_completion_kwargs(client)[0]['reasoning_effort'] == 'low'

    async def test_each_model_a_step_selects_is_checked_once(self, allow_model_requests: None):
        """`SelectModel` can switch models between steps, so each model is checked when a step first uses it."""
        plain, plain_client = _mock_openai_chat('gpt-5', ModelSettings())
        tuned_client = MockOpenAI.create_mock(
            [completion_message(ChatCompletionMessage(content='4', role='assistant'))] * 2
        )
        tuned = OpenAIChatModel(
            'gpt-5',
            provider=OpenAIProvider(openai_client=tuned_client),
            settings=OpenAIChatModelSettings(openai_reasoning_effort='low'),
        )
        agent = Agent(capabilities=[SelectModel(lambda ctx: plain if ctx.run_step == 1 else tuned)], retries=2)
        attempts = 0

        @agent.output_validator
        def retry_twice(output: str) -> str:
            nonlocal attempts
            attempts += 1
            if attempts < 3:
                raise ModelRetry('Try again.')
            return output

        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter('always')
            await agent.run('What is 2+2?', model_settings=ModelSettings(thinking='high'))
        assert override_warnings(caught) == [
            "`openai_reasoning_effort` from the model's `settings` takes precedence over `thinking='high'` "
            "from the run's `model_settings`. Set `openai_reasoning_effort` in the run's `model_settings` "
            "instead of `thinking`, or remove it from the model's `settings`."
        ]
        assert [kwargs['reasoning_effort'] for kwargs in get_mock_chat_completion_kwargs(plain_client)] == ['high']
        assert [kwargs['reasoning_effort'] for kwargs in get_mock_chat_completion_kwargs(tuned_client)] == [
            'low',
            'low',
        ]

    async def test_model_replaced_in_for_run_is_silent(self, allow_model_requests: None):
        """A model that a capability's `for_run` replaces sends no request, so its settings override nothing."""
        replaced, _ = _mock_openai_chat('gpt-5', OpenAIChatModelSettings(openai_reasoning_effort='low'))
        replacement, client = _mock_openai_chat('gpt-5', ModelSettings())

        @dataclass
        class ReplaceModel(AbstractCapability[None]):
            replacement_model: Model | None = None

            def get_model(self) -> Model | None:
                return self.replacement_model

            async def for_run(self, ctx: RunContext[None]) -> AbstractCapability[None]:
                return ReplaceModel(replacement)

        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter('always')
            await Agent(replaced, capabilities=[ReplaceModel()], deps_type=type(None)).run(
                'What is 2+2?', model_settings=ModelSettings(thinking='high')
            )
        assert override_warnings(caught) == []
        assert get_mock_chat_completion_kwargs(client)[0]['reasoning_effort'] == 'high'

    async def test_narrower_setting_over_broader_thinking_is_silent(self, allow_model_requests: None):
        """A provider-specific setting narrower than `thinking` is the caller's explicit choice, so nothing warns."""
        model, client = _mock_openai_chat('gpt-5', ModelSettings(thinking='high'))
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter('always')
            await Agent(model).run(
                'What is 2+2?', model_settings=OpenAIChatModelSettings(openai_reasoning_effort='low')
            )
        assert override_warnings(caught) == []
        assert get_mock_chat_completion_kwargs(client)[0]['reasoning_effort'] == 'low'

    async def test_thinking_the_model_ignores_is_silent(self, allow_model_requests: None):
        """`gpt-4o` drops `thinking` whatever else is set, so no setting took precedence over it."""
        model, _ = _mock_openai_chat('gpt-4o', OpenAIChatModelSettings(openai_reasoning_effort='low'))
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter('always')
            await Agent(model).run('What is 2+2?', model_settings=ModelSettings(thinking='high'))
        assert override_warnings(caught) == []

    async def test_disabling_thinking_on_an_always_on_model_is_overridden_too(self, allow_model_requests: None):
        """`gpt-5` always reasons, but `thinking=False` still asks for its lowest effort, which a broader setting replaces."""
        model, client = _mock_openai_chat('gpt-5', OpenAIChatModelSettings(openai_reasoning_effort='low'))
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter('always')
            await Agent(model).run('What is 2+2?', model_settings=ModelSettings(thinking=False))
        assert override_warnings(caught) == [
            "`openai_reasoning_effort` from the model's `settings` takes precedence over `thinking=False` "
            "from the run's `model_settings`. Set `openai_reasoning_effort` in the run's `model_settings` "
            "instead of `thinking`, or remove it from the model's `settings`."
        ]
        assert get_mock_chat_completion_kwargs(client)[0]['reasoning_effort'] == 'low'
