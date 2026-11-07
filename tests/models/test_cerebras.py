from __future__ import annotations as _annotations

from typing import Any, cast, get_args

import pytest
from cassetter import Cassette
from inline_snapshot import snapshot

from pydantic_ai import Agent, ModelRequest, ModelResponse, TextPart, ThinkingPart
from pydantic_ai._warnings import PydanticAIDeprecationWarning
from pydantic_ai.direct import model_request
from pydantic_ai.models import ModelRequestParameters
from pydantic_ai.profiles import DEFAULT_THINKING_TAGS
from pydantic_ai.settings import ServiceTier
from pydantic_ai.tools import ToolDefinition

from ..cassette_utils import request_json
from ..conftest import RequestCapture, iter_message_parts, try_import

with try_import() as imports_successful:
    from openai.types.chat.chat_completion_message import ChatCompletionMessage

    from pydantic_ai.models.cerebras import (
        CerebrasModel,
        CerebrasModelSettings,
        _cerebras_settings_to_openai_settings,  # pyright: ignore[reportPrivateUsage]
    )
    from pydantic_ai.models.openai import OpenAIChatModelSettings
    from pydantic_ai.providers.cerebras import CerebrasProvider

    from .mock_openai import MockOpenAI, completion_message, get_mock_chat_completion_kwargs


pytestmark = [
    pytest.mark.skipif(not imports_successful(), reason='openai not installed'),
    pytest.mark.vcr,
]


async def test_cerebras_model_simple(allow_model_requests: None, cerebras_api_key: str):
    """Test basic Cerebras model functionality."""
    provider = CerebrasProvider(api_key=cerebras_api_key)
    model = CerebrasModel('llama-3.3-70b', provider=provider)
    agent = Agent(model=model)
    result = await agent.run('What is 2 + 2?')
    assert '4' in result.output


WEATHER_TOOL = ToolDefinition(
    name='get_weather',
    description='Get the current weather in a city.',
    parameters_json_schema={'type': 'object', 'properties': {'city': {'type': 'string'}}, 'required': ['city']},
)
"""`parallel_tool_calls` only reaches the wire when the request carries tools."""

TRACKED_SETTINGS = ('frequency_penalty', 'presence_penalty', 'parallel_tool_calls', 'service_tier', 'logit_bias')
"""The settings the Cerebras profile chooses between forwarding and stripping."""


async def test_cerebras_forwards_settings_the_api_honors(
    allow_model_requests: None, cerebras_api_key: str, request_capture: RequestCapture
):
    """Settings Cerebras honors reach the wire; `logit_bias` is stripped because Cerebras ignores it.

    Cerebras accepts and validates `logit_bias` — a map over 100 entries is a 400 — but never applies it:
    biasing a token by 100 in either direction leaves the returned logprobs bit-identical. Forwarding it
    would buy a hard error on large bias maps in exchange for a no-op, so the profile drops it.

    The drop happens while the request is built, not in `prepare_request`, so the outgoing body is the only
    place it is observable — hence `request_capture` rather than an assertion about the profile.
    """
    provider = CerebrasProvider(api_key=cerebras_api_key, http_client=request_capture.client)
    model = CerebrasModel('gemma-4-31b', provider=provider)
    params = ModelRequestParameters(function_tools=[WEATHER_TOOL])
    prompt = [ModelRequest.user_text_prompt('What is the weather in Paris?')]

    settings = CerebrasModelSettings(
        frequency_penalty=0.5,
        presence_penalty=0.25,
        parallel_tool_calls=False,
        service_tier='flex',
        logit_bias={'424243': 7},
    )
    await model_request(model, prompt, model_settings=settings, model_request_parameters=params)

    body = request_capture.body('/chat/completions')
    assert {name: body.get(name, '<stripped>') for name in TRACKED_SETTINGS} == snapshot(
        {
            'frequency_penalty': 0.5,
            'presence_penalty': 0.25,
            'parallel_tool_calls': False,
            'service_tier': 'flex',
            'logit_bias': '<stripped>',
        }
    )

    # `openai_service_tier` is forwarded too, and takes precedence over the unified `service_tier`.
    # It lives on `OpenAIChatModelSettings` rather than `CerebrasModelSettings`, which extends `ModelSettings`.
    tier_settings = OpenAIChatModelSettings(service_tier='default', openai_service_tier='priority')
    await model_request(model, prompt, model_settings=tier_settings, model_request_parameters=params)

    assert request_capture.body('/chat/completions', index=1)['service_tier'] == snapshot('priority')


async def test_cerebras_accepts_every_service_tier(
    allow_model_requests: None, cerebras_api_key: str, vcr: Cassette, request_capture: RequestCapture
):
    """Every `ServiceTier` value is HTTP 200 on an ordinary Cerebras key.

    Tiers are in Private Preview, so whether a request *gets* that tier is gated. Acceptance is
    not: `auto` / `default` / `flex` / `priority` all 200 rather than 400.

    `request_capture` pins the four values on the live outgoing body; the cassette's interactions pin
    the recorded HTTP 200s. Cassette matching ignores the body, so asserting on `vcr.requests` would
    keep passing after the code stopped sending `service_tier`.
    """
    provider = CerebrasProvider(api_key=cerebras_api_key, http_client=request_capture.client)
    model = CerebrasModel('gemma-4-31b', provider=provider)
    prompt = [ModelRequest.user_text_prompt('Reply with the single word ok.')]
    tiers = get_args(ServiceTier)

    for tier in tiers:
        await model_request(model, prompt, model_settings=CerebrasModelSettings(service_tier=tier))

    sent = [body.get('service_tier') for body in request_capture.bodies('/chat/completions')]
    assert sent == list(tiers)
    assert [interaction.response.status for interaction in vcr.interactions] == [200] * len(tiers)


async def test_cerebras_disable_reasoning_setting(allow_model_requests: None, cerebras_api_key: str, vcr: Cassette):
    """The deprecated `cerebras_disable_reasoning` still disables reasoning, now via `reasoning_effort='none'`.

    Cerebras deprecated `extra_body['disable_reasoning']` in favor of the standard `reasoning_effort='none'`.
    """
    provider = CerebrasProvider(api_key=cerebras_api_key)
    model = CerebrasModel('zai-glm-4.7', provider=provider)

    settings = CerebrasModelSettings(cerebras_disable_reasoning=True)
    with pytest.warns(PydanticAIDeprecationWarning, match=r'`cerebras_disable_reasoning` is deprecated'):
        response = await model_request(
            model, [ModelRequest.user_text_prompt('What is 2 + 2?')], model_settings=settings
        )

    text_part = cast(TextPart, response.parts[0])
    assert '4' in text_part.content

    body = request_json(vcr.requests[0])
    assert body.get('reasoning_effort') == 'none'
    assert 'disable_reasoning' not in body
    # zai replays prior reasoning as `<think>` tags, so `clear_thinking=false` is injected by default.
    assert body.get('clear_thinking') is False


async def test_cerebras_thinking_part_survives_multiturn(
    allow_model_requests: None, cerebras_api_key: str, vcr: Cassette
):
    """A reasoning model's `ThinkingPart` survives a 2-turn round-trip on Cerebras.

    Cerebras surfaces reasoning as a decorative `ThinkingPart` (parsed from the `reasoning` field, not a
    structured item the API consumes). This locks that the turn-1 part is preserved verbatim in the message
    history across turns and replayed on the second request's wire body as the assistant `reasoning` field.
    """
    provider = CerebrasProvider(api_key=cerebras_api_key)
    model = CerebrasModel('gpt-oss-120b', provider=provider)
    agent = Agent(model=model)

    result1 = await agent.run('What is 2 + 2? Think briefly first.')
    turn1_response = next(m for m in reversed(result1.all_messages()) if isinstance(m, ModelResponse))
    turn1_thinking = [p for p in turn1_response.parts if isinstance(p, ThinkingPart)]
    assert turn1_thinking, 'expected a ThinkingPart on turn 1'

    result2 = await agent.run('Now add 3 to that.', message_history=result1.all_messages())

    # The turn-1 ThinkingPart is preserved verbatim across the round-trip.
    preserved = list(iter_message_parts(result2.all_messages(), ModelResponse, ThinkingPart))
    assert any(p.content == turn1_thinking[0].content for p in preserved)

    # On the wire, the decorative thinking is replayed as the assistant message's `reasoning` field.
    turn2_body = request_json(vcr.requests[1])
    assistant_messages = [m for m in turn2_body['messages'] if m.get('role') == 'assistant']
    assert any(m.get('reasoning') == turn1_thinking[0].content for m in assistant_messages)


async def test_cerebras_zai_reasoning_replayed_as_think_tags(
    allow_model_requests: None, cerebras_api_key: str, vcr: Cassette
):
    """GLM replays prior reasoning inside `<think>...</think>` tags in the assistant `content`, not a `reasoning` field.

    Unlike gpt-oss (Harmony, replayed in the `reasoning` field), Cerebras GLM/Qwen require previous reasoning to
    be wrapped in `<think>` tags inside the assistant message content, so `CerebrasProvider.model_profile()` sets
    `openai_chat_send_back_thinking_parts='tags'` for `zai`. See https://inference-docs.cerebras.ai/capabilities/reasoning.
    """
    provider = CerebrasProvider(api_key=cerebras_api_key)
    model = CerebrasModel('zai-glm-4.7', provider=provider)
    agent = Agent(model=model)

    result1 = await agent.run('What is 25 * 4? Think briefly first.')
    turn1_response = next(m for m in reversed(result1.all_messages()) if isinstance(m, ModelResponse))
    turn1_thinking = [p for p in turn1_response.parts if isinstance(p, ThinkingPart)]
    assert turn1_thinking, 'expected a ThinkingPart on turn 1'

    await agent.run('Now divide that by 2.', message_history=result1.all_messages())

    turn2_body = request_json(vcr.requests[1])
    assistant_messages = [m for m in turn2_body['messages'] if m.get('role') == 'assistant']
    start_tag, end_tag = model.profile.get('thinking_tags', DEFAULT_THINKING_TAGS)
    assert any(
        start_tag in (m.get('content') or '') and end_tag in (m.get('content') or '') for m in assistant_messages
    ), 'expected prior reasoning wrapped in think tags in the assistant content'
    assert all('reasoning' not in m for m in assistant_messages), 'reasoning must not be replayed in a separate field'


async def test_cerebras_settings_transformation():
    """`CerebrasModelSettings` are transformed to `OpenAIChatModelSettings` without the deprecated `disable_reasoning`."""
    from pydantic_ai.models import ModelRequestParameters

    params = ModelRequestParameters()

    # The deprecated `cerebras_disable_reasoning=True` maps onto `reasoning_effort='none'`.
    settings = CerebrasModelSettings(cerebras_disable_reasoning=True)
    with pytest.warns(PydanticAIDeprecationWarning, match=r'`cerebras_disable_reasoning` is deprecated'):
        transformed = _cerebras_settings_to_openai_settings(settings, params)
    assert transformed.get('openai_reasoning_effort') == 'none'

    # An empty settings object stays empty.
    settings_empty = CerebrasModelSettings()
    transformed_empty = _cerebras_settings_to_openai_settings(settings_empty, params)
    assert 'openai_reasoning_effort' not in transformed_empty
    assert transformed_empty.get('extra_body') is None

    # `cerebras_disable_reasoning=False` is an explicit opt-out, so no disable signal is emitted.
    settings_false = CerebrasModelSettings(cerebras_disable_reasoning=False)
    with pytest.warns(PydanticAIDeprecationWarning, match=r'`cerebras_disable_reasoning` is deprecated'):
        transformed_false = _cerebras_settings_to_openai_settings(settings_false, params)
    assert 'openai_reasoning_effort' not in transformed_false

    # `cerebras_clear_thinking` is written to `extra_body['clear_thinking']` only when explicitly set.
    settings_clear = CerebrasModelSettings(cerebras_clear_thinking=False)
    transformed_clear = _cerebras_settings_to_openai_settings(settings_clear, params)
    extra_body_clear = cast(dict[str, Any], transformed_clear.get('extra_body', {}))
    assert extra_body_clear.get('clear_thinking') is False

    transformed_no_clear = _cerebras_settings_to_openai_settings(CerebrasModelSettings(), params)
    assert transformed_no_clear.get('extra_body') is None

    # `extra_body=None` is handled safely without raising TypeError
    transformed_none = _cerebras_settings_to_openai_settings(CerebrasModelSettings(extra_body=None), params)
    assert transformed_none.get('extra_body') is None


async def test_cerebras_clear_thinking_default_for_tags_path():
    """`clear_thinking=False` is injected by default for `zai`/GLM (the `<think>`-replay path) so Cerebras
    doesn't strip replayed reasoning; non-GLM models don't get it, and an explicit setting always wins."""
    from pydantic_ai.models import ModelRequestParameters

    params = ModelRequestParameters()

    # zai/GLM replays prior reasoning as `<think>` tags → `clear_thinking=False` injected by default.
    zai = CerebrasModel('zai-glm-4.7', provider=CerebrasProvider(api_key='mock-api-key'))
    zai_settings, _ = zai.prepare_request(CerebrasModelSettings(), params)
    assert zai_settings is not None
    assert cast(dict[str, Any], zai_settings.get('extra_body', {})).get('clear_thinking') is False

    # gpt-oss doesn't replay as tags → `clear_thinking` is not sent at all (GLM-specific param).
    gpt_oss = CerebrasModel('gpt-oss-120b', provider=CerebrasProvider(api_key='mock-api-key'))
    gpt_oss_settings, _ = gpt_oss.prepare_request(CerebrasModelSettings(), params)
    assert gpt_oss_settings is not None
    assert gpt_oss_settings.get('extra_body') is None

    # An explicit `cerebras_clear_thinking` overrides the zai default.
    zai_override, _ = zai.prepare_request(CerebrasModelSettings(cerebras_clear_thinking=True), params)
    assert zai_override is not None
    assert cast(dict[str, Any], zai_override.get('extra_body', {})).get('clear_thinking') is True


@pytest.mark.parametrize(
    ('model_name', 'expected'),
    [
        # Hybrid: `none` turns reasoning off; other levels are omitted, as Cerebras reasons by default.
        ('qwen-3.8-27b', {False: 'none', 'minimal': None, 'medium': None, 'xhigh': None}),
        # Always on, accepting only `low`, `high` and `max`.
        ('kimi-k3', {False: 'low', 'minimal': 'low', 'medium': 'high', 'xhigh': 'max'}),
        ('zai-glm-5.3', {False: 'low', 'minimal': 'low', 'medium': 'high', 'xhigh': 'max'}),
        ('zai-glm-5.3-flash', {False: 'low', 'minimal': 'low', 'medium': 'high', 'xhigh': 'max'}),
        # Can still disable.
        ('zai-glm-4.7', {False: 'none', 'minimal': None, 'medium': None, 'xhigh': None}),
        # Always on, documenting `low`/`medium`/`high`.
        ('gpt-oss-120b', {False: 'low', 'minimal': None, 'medium': None, 'xhigh': None}),
    ],
)
async def test_cerebras_reasoning_effort_by_model(
    allow_model_requests: None, model_name: str, expected: dict[Any, str | None]
):
    """The `reasoning_effort` each unified `thinking` level sends. Not recorded (no Cerebras key at hand): the
    accepted efforts come from https://inference-docs.cerebras.ai/capabilities/reasoning."""
    sent: dict[Any, str | None] = {}
    for thinking in expected:
        mock_client = MockOpenAI.create_mock(completion_message(ChatCompletionMessage(content='OK', role='assistant')))
        model = CerebrasModel(model_name, provider=CerebrasProvider(openai_client=mock_client))
        await model_request(
            model, [ModelRequest.user_text_prompt('hello')], model_settings=CerebrasModelSettings(thinking=thinking)
        )
        [kwargs] = get_mock_chat_completion_kwargs(mock_client)
        effort = kwargs.get('reasoning_effort')
        sent[thinking] = effort if isinstance(effort, str) else None
    assert sent == expected
