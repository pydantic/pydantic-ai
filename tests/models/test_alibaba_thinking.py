"""Unified `thinking` on DashScope (Alibaba) models, sent as `enable_thinking` in the request body.

These tests use a mocked transport, not VCR: there's no DashScope API key at hand to record with. The wire
shapes come from DashScope's docs and haven't been run live.
"""

from __future__ import annotations as _annotations

from dataclasses import dataclass

import httpx2
import pytest
from pydantic import JsonValue, TypeAdapter

from pydantic_ai import Agent
from pydantic_ai.settings import ModelSettings

from ..conftest import try_import

with try_import() as imports_successful:
    from pydantic_ai.models.openai import OpenAIChatModel, OpenAIChatModelSettings
    from pydantic_ai.providers.alibaba import AlibabaProvider

pytestmark = [
    pytest.mark.skipif(not imports_successful(), reason='openai not installed'),
]

_COMPLETION = {
    'id': 'chatcmpl-1',
    'object': 'chat.completion',
    'created': 0,
    'model': 'qwen',
    'choices': [{'index': 0, 'message': {'role': 'assistant', 'content': '4'}, 'finish_reason': 'stop'}],
    'usage': {'prompt_tokens': 1, 'completion_tokens': 1, 'total_tokens': 2},
}

_REQUEST_BODY = TypeAdapter(dict[str, JsonValue])

_THINKING_KEYS = ('enable_thinking', 'thinking_budget', 'reasoning_effort')


async def _thinking_fields(model_name: str, model_settings: ModelSettings) -> dict[str, JsonValue]:
    """The thinking-related fields of the one request body an agent run sends."""
    bodies: list[dict[str, JsonValue]] = []

    def handler(request: httpx2.Request) -> httpx2.Response:
        bodies.append(_REQUEST_BODY.validate_json(request.content))
        return httpx2.Response(200, json=_COMPLETION)

    async with httpx2.AsyncClient(transport=httpx2.MockTransport(handler)) as http_client:
        provider = AlibabaProvider(api_key='api-key', http_client=http_client)
        agent = Agent(OpenAIChatModel(model_name, provider=provider), model_settings=model_settings)
        await agent.run('What is 2+2?')
    [body] = bodies
    return {key: body[key] for key in _THINKING_KEYS if key in body}


@pytest.mark.parametrize(
    ('model_name', 'by_default', 'always_on'),
    [
        pytest.param('qwen3.5-plus', True, False, id='qwen3.5-plus'),
        pytest.param('qwen3.6-flash', True, False, id='qwen3.6-flash'),
        pytest.param('qwen3.7-max', True, False, id='qwen3.7-max'),
        pytest.param('qwen3.8-plus-2026-01-01', True, False, id='qwen3.8-plus-dated'),
        pytest.param('qwen-plus', False, False, id='qwen-plus'),
        pytest.param('qwen-flash', False, False, id='qwen-flash'),
        pytest.param('qwen3-235b-a22b-thinking-2507', True, True, id='thinking'),
    ],
)
def test_alibaba_thinking_profile(model_name: str, by_default: bool, always_on: bool):
    """`model_profile()` is a pure function and sends no request, so there is no wire to record."""
    profile = AlibabaProvider.model_profile(model_name)
    assert isinstance(profile, dict)
    assert profile.get('supports_thinking') is True
    assert profile.get('thinking_enabled_by_default') is by_default
    assert profile.get('thinking_always_enabled', False) is always_on
    assert profile.get('openai_chat_thinking_on_body') == {'enable_thinking': True}
    if always_on:
        assert 'openai_chat_thinking_false_body' not in profile
    else:
        assert profile.get('openai_chat_thinking_false_body') == {'enable_thinking': False}


@pytest.mark.parametrize('model_name', ['qwen-max', 'qwen3-coder-plus', 'qwen-omni-turbo'])
def test_alibaba_other_models_have_no_thinking_body(model_name: str):
    """`model_profile()` is a pure function and sends no request, so there is no wire to record."""
    profile = AlibabaProvider.model_profile(model_name)
    assert isinstance(profile, dict)
    assert not profile.get('supports_thinking', False)
    assert 'openai_chat_thinking_on_body' not in profile
    assert 'openai_chat_thinking_false_body' not in profile


@dataclass
class Case:
    id: str
    model_name: str
    model_settings: ModelSettings
    expected_fields: dict[str, JsonValue]


HYBRID = 'qwen3.7-flash'
ALWAYS_ON = 'qwen3-235b-a22b-thinking-2507'

CASES = [
    Case('hybrid-true', HYBRID, ModelSettings(thinking=True), {'enable_thinking': True}),
    Case('hybrid-false', HYBRID, ModelSettings(thinking=False), {'enable_thinking': False}),
    Case('hybrid-level', HYBRID, ModelSettings(thinking='high'), {'enable_thinking': True}),
    Case('qwen-plus-true', 'qwen-plus', ModelSettings(thinking=True), {'enable_thinking': True}),
    Case('qwen-plus-false', 'qwen-plus', ModelSettings(thinking=False), {'enable_thinking': False}),
    Case('qwen-flash-level', 'qwen-flash', ModelSettings(thinking='low'), {'enable_thinking': True}),
    Case('always-on-true', ALWAYS_ON, ModelSettings(thinking=True), {'enable_thinking': True}),
    Case('always-on-level', ALWAYS_ON, ModelSettings(thinking='high'), {'enable_thinking': True}),
    # An always-on model has no off body, so `thinking=False` sends nothing.
    Case('always-on-false', ALWAYS_ON, ModelSettings(thinking=False), {}),
    # No thinking setting sends nothing.
    Case('unset', HYBRID, ModelSettings(), {}),
    # `thinking_budget` from the caller's `extra_body` reaches the request next to the body.
    Case(
        'extra-body-budget',
        HYBRID,
        ModelSettings(thinking=True, extra_body={'thinking_budget': 512}),
        {'enable_thinking': True, 'thinking_budget': 512},
    ),
    # A key the caller sets in `extra_body` wins over the profile's body.
    Case(
        'extra-body-wins',
        HYBRID,
        ModelSettings(thinking=True, extra_body={'enable_thinking': False}),
        {'enable_thinking': False},
    ),
    # Models without the flags keep dropping `thinking`.
    Case('other-model', 'qwen-max', ModelSettings(thinking=True), {}),
]


@pytest.mark.parametrize('case', [pytest.param(case, id=case.id) for case in CASES])
async def test_alibaba_thinking_request_fields(allow_model_requests: None, case: Case):
    assert await _thinking_fields(case.model_name, case.model_settings) == case.expected_fields


async def test_alibaba_explicit_reasoning_effort_wins_over_thinking_body(allow_model_requests: None):
    """An explicit `openai_reasoning_effort` wins over the profile's body."""
    model_settings = OpenAIChatModelSettings(thinking=True, openai_reasoning_effort='low')
    assert await _thinking_fields(HYBRID, model_settings) == {'reasoning_effort': 'low'}
