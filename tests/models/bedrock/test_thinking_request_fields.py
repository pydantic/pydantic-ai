"""Which `additionalModelRequestFields` unified `thinking` and `thinking_summary` produce.

Not VCR tests: cassettes don't match on the body, so these assert on the request itself, read from botocore's
`before-send` event. The handler then raises, so no response is needed from either `Converse` or `ConverseStream`.
"""

from __future__ import annotations as _annotations

import json
from typing import Protocol, get_args

import pytest
from inline_snapshot import snapshot
from pydantic import JsonValue

from pydantic_ai import Agent
from pydantic_ai.profiles import ModelProfile
from pydantic_ai.settings import ThinkingEffort

from ...conftest import try_import

with try_import() as imports_successful:
    from botocore.awsrequest import AWSPreparedRequest

    from pydantic_ai.models.bedrock import BedrockConverseModel, BedrockModelSettings
    from pydantic_ai.profiles.anthropic import AnthropicModelProfile
    from pydantic_ai.providers.bedrock import BedrockProvider

pytestmark = pytest.mark.skipif(not imports_successful(), reason='boto3 not installed')


class _Sent(Exception):
    pass


class Send(Protocol):
    async def __call__(
        self, model_name: str, settings: BedrockModelSettings, profile: ModelProfile | None = None
    ) -> JsonValue: ...


@pytest.fixture
def send(allow_model_requests: None) -> Send:
    """Run an agent and return the `additionalModelRequestFields` it sent."""
    provider = BedrockProvider(aws_access_key_id='key', aws_secret_access_key='secret', region_name='us-east-1')
    bodies: list[dict[str, JsonValue]] = []

    def capture(request: AWSPreparedRequest, **_: object) -> None:
        assert isinstance(request.body, bytes)
        bodies.append(json.loads(request.body))
        raise _Sent

    for operation in ('Converse', 'ConverseStream'):
        provider.client.meta.events.register_last(f'before-send.bedrock-runtime.{operation}', capture)

    async def send(model_name: str, settings: BedrockModelSettings, profile: ModelProfile | None = None) -> JsonValue:
        model = BedrockConverseModel(model_name, provider=provider, profile=profile)
        with pytest.raises(_Sent):
            await Agent(model).run('Hello', model_settings=settings)
        return bodies[-1].get('additionalModelRequestFields')

    return send


async def test_bedrock_thinking_request_fields(send: Send):
    """Every row goes through one thinking-field build, which switches on the profile's thinking variant."""
    sonnet_4_5 = 'anthropic.claude-sonnet-4-5-20250929-v1:0'
    sonnet_4_6 = 'us.anthropic.claude-sonnet-4-6'
    opus_5 = 'us.anthropic.claude-opus-5'
    gpt_oss = 'openai.gpt-oss-120b-1:0'
    qwen = 'qwen.qwen3-32b-v1:0'
    gpt = 'us.openai.gpt-5.6-luna'
    cases: dict[str, tuple[str, BedrockModelSettings]] = {
        'no thinking variant': ('moonshotai.kimi-k2-thinking', {'thinking': 'high'}),
        'claude unset': (sonnet_4_5, {}),
        'claude budget': (sonnet_4_5, {'thinking': True}),
        'claude budget off': (sonnet_4_5, {'thinking': False}),
        'claude budget display': (sonnet_4_5, {'thinking': 'high', 'bedrock_thinking_display': 'omitted'}),
        'claude budget off display': (sonnet_4_5, {'thinking': False, 'bedrock_thinking_display': 'omitted'}),
        'claude adaptive': (sonnet_4_6, {'thinking': True}),
        'claude adaptive off': (sonnet_4_6, {'thinking': False}),
        'claude adaptive xhigh supported': ('us.anthropic.claude-opus-4-7', {'thinking': 'xhigh'}),
        'claude adaptive without effort': ('us.anthropic.claude-mythos-preview', {'thinking': 'high'}),
        'claude display with effort': (sonnet_4_6, {'thinking': 'high', 'bedrock_thinking_display': 'omitted'}),
        'claude summary off': (sonnet_4_6, {'thinking': True, 'thinking_summary': False}),
        'claude thinks only when asked, summary on': (sonnet_4_6, {'thinking_summary': True}),
        'claude thinks by default, off': (opus_5, {'thinking': False}),
        'claude thinks by default, unset': (opus_5, {}),
        'claude thinks by default, summary on': (opus_5, {'thinking_summary': True}),
        'claude thinks by default, summary off': (opus_5, {'thinking_summary': False}),
        'claude disabled takes no display': (opus_5, {'thinking': False, 'thinking_summary': True}),
        'claude between tools, off': ('us.anthropic.claude-sonnet-5-5', {'thinking': False}),
        'claude always on, off': ('us.anthropic.claude-opus-5-5', {'thinking': False}),
        'claude always on, off, summary on': (
            'us.anthropic.claude-opus-5-5',
            {'thinking': False, 'thinking_summary': True},
        ),
        'claude always on without effort, off': ('us.anthropic.claude-mythos-preview', {'thinking': False}),
        'claude always on without effort, off, summary on': (
            'us.anthropic.claude-mythos-preview',
            {'thinking': False, 'thinking_summary': True},
        ),
        'gpt-oss on': (gpt_oss, {'thinking': True}),
        'gpt-oss off': (gpt_oss, {'thinking': False}),
        'gpt-oss display ignored': (gpt_oss, {'thinking': 'high', 'bedrock_thinking_display': 'summarized'}),
        'gpt-oss summary off': (gpt_oss, {'thinking': 'high', 'thinking_summary': False}),
        'gpt-oss summary on': (gpt_oss, {'thinking_summary': True}),
        'qwen on': (qwen, {'thinking': True}),
        'qwen off': (qwen, {'thinking': False}),
        'qwen display ignored': (qwen, {'thinking': 'high', 'bedrock_thinking_display': 'summarized'}),
        'qwen summary off': (qwen, {'thinking_summary': False}),
        'gpt effort': (gpt, {'thinking': 'high'}),
        'gpt summary alone': (gpt, {'thinking_summary': True}),
        'gpt summary on': (gpt, {'thinking': 'high', 'thinking_summary': True}),
        'gpt summary off': (gpt, {'thinking': 'high', 'thinking_summary': False}),
        'gpt off, summary on': (gpt, {'thinking': False, 'thinking_summary': True}),
        'gpt always on, off': ('global.openai.gpt-6-astra', {'thinking': False}),
        'gpt always on, off, summary on': (
            'global.openai.gpt-6-astra',
            {'thinking': False, 'thinking_summary': True},
        ),
        'grok on': ('us.xai.grok-4.6', {'thinking': True}),
        'grok off': ('us.xai.grok-4.6', {'thinking': False}),
        'grok default effort': ('us.xai.grok-4.7', {'thinking': True}),
        'glm-5 on': ('zai.glm-5', {'thinking': True}),
        'glm-5 low': ('zai.glm-5', {'thinking': 'low'}),
        'glm-5 off': ('zai.glm-5', {'thinking': False}),
        'deepseek v3.2 low': ('deepseek.v3.2', {'thinking': 'low'}),
        'deepseek v3.2 off': ('deepseek.v3.2', {'thinking': False}),
        'glm-5.3 on': ('us.zai.glm-5.3', {'thinking': True}),
        'glm-5.3 minimal': ('us.zai.glm-5.3', {'thinking': 'minimal'}),
        'glm-5.3 medium': ('us.zai.glm-5.3', {'thinking': 'medium'}),
        'glm-5.3 xhigh': ('us.zai.glm-5.3', {'thinking': 'xhigh'}),
        'glm-5.3 off': ('us.zai.glm-5.3', {'thinking': False}),
        'deepseek r1': ('us.deepseek.r1-v1:0', {'thinking': True}),
    }

    sent = {name: await send(model_name, settings) for name, (model_name, settings) in cases.items()}

    assert sent == snapshot(
        {
            'no thinking variant': None,
            'claude unset': None,
            'claude budget': {'thinking': {'type': 'enabled', 'budget_tokens': 10000, 'display': 'summarized'}},
            'claude budget off': {'thinking': {'type': 'disabled'}},
            'claude budget display': {'thinking': {'type': 'enabled', 'budget_tokens': 16384, 'display': 'omitted'}},
            'claude budget off display': {'thinking': {'type': 'disabled'}},
            'claude adaptive': {'thinking': {'type': 'adaptive', 'display': 'summarized'}},
            'claude adaptive off': None,
            'claude adaptive xhigh supported': {
                'thinking': {'type': 'adaptive', 'display': 'summarized'},
                'output_config': {'effort': 'xhigh'},
            },
            'claude adaptive without effort': {'thinking': {'type': 'adaptive', 'display': 'summarized'}},
            'claude display with effort': {
                'thinking': {'type': 'adaptive', 'display': 'omitted'},
                'output_config': {'effort': 'high'},
            },
            'claude summary off': {'thinking': {'type': 'adaptive', 'display': 'omitted'}},
            'claude thinks only when asked, summary on': None,
            'claude thinks by default, off': {'thinking': {'type': 'disabled'}},
            'claude thinks by default, unset': None,
            'claude thinks by default, summary on': {'thinking': {'type': 'adaptive', 'display': 'summarized'}},
            'claude thinks by default, summary off': {'thinking': {'type': 'adaptive', 'display': 'omitted'}},
            'claude disabled takes no display': {'thinking': {'type': 'disabled'}},
            'claude between tools, off': {'thinking': {'type': 'between_tools'}},
            'claude always on, off': {'thinking': {'type': 'adaptive'}, 'output_config': {'effort': 'low'}},
            'claude always on, off, summary on': {
                'thinking': {'type': 'adaptive', 'display': 'summarized'},
                'output_config': {'effort': 'low'},
            },
            'claude always on without effort, off': None,
            'claude always on without effort, off, summary on': {
                'thinking': {'type': 'adaptive', 'display': 'summarized'}
            },
            'gpt-oss on': {'reasoning_effort': 'medium'},
            'gpt-oss off': {'reasoning_effort': 'low'},
            'gpt-oss display ignored': {'reasoning_effort': 'high'},
            'gpt-oss summary off': {'reasoning_effort': 'high', 'include_reasoning': False},
            'gpt-oss summary on': None,
            'qwen on': {'reasoning_config': 'high'},
            'qwen off': {'reasoning_config': 'none'},
            'qwen display ignored': {'reasoning_config': 'high'},
            'qwen summary off': None,
            'gpt effort': {'reasoning': {'effort': 'high'}},
            'gpt summary alone': {'reasoning': {'summary': 'auto'}},
            'gpt summary on': {'reasoning': {'effort': 'high', 'summary': 'auto'}},
            'gpt summary off': {'reasoning': {'effort': 'high'}},
            'gpt off, summary on': {'reasoning': {'effort': 'none'}},
            'gpt always on, off': {'reasoning': {'effort': 'low'}},
            'gpt always on, off, summary on': {'reasoning': {'effort': 'low', 'summary': 'auto'}},
            'grok on': {'reasoning': {'effort': 'medium'}},
            'grok off': {'reasoning': {'effort': 'low'}},
            'grok default effort': None,
            'glm-5 on': {'reasoning_effort': 'high'},
            'glm-5 low': {'reasoning_effort': 'high'},
            'glm-5 off': {'reasoning_effort': 'none'},
            'deepseek v3.2 low': {'reasoning_effort': 'high'},
            'deepseek v3.2 off': {'reasoning_effort': 'none'},
            'glm-5.3 on': {'reasoning_effort': 'max'},
            'glm-5.3 minimal': {'reasoning_effort': 'low'},
            'glm-5.3 medium': {'reasoning_effort': 'medium'},
            'glm-5.3 xhigh': {'reasoning_effort': 'xhigh'},
            'glm-5.3 off': {'reasoning_effort': 'low'},
            'deepseek r1': None,
        }
    )


async def test_bedrock_every_effort_level(send: Send):
    """Every unified level through each thinking variant, so a level a mapping misses fails here."""
    without_max = AnthropicModelProfile(anthropic_supports_max_effort=False)
    cases: dict[str, tuple[str, ModelProfile | None]] = {
        'claude': ('us.anthropic.claude-sonnet-4-6', None),
        'claude without max': ('us.anthropic.claude-sonnet-4-6', without_max),
        'gpt-oss': ('openai.gpt-oss-120b-1:0', None),
        'gpt': ('us.openai.gpt-5.6-luna', None),
        'qwen': ('qwen.qwen3-32b-v1:0', None),
        'grok': ('us.xai.grok-4.6', None),
    }

    sent = {
        name: {level: await send(model_name, {'thinking': level}, profile) for level in get_args(ThinkingEffort)}
        for name, (model_name, profile) in cases.items()
    }

    assert sent == snapshot(
        {
            'claude': {
                'minimal': {
                    'thinking': {'type': 'adaptive', 'display': 'summarized'},
                    'output_config': {'effort': 'low'},
                },
                'low': {'thinking': {'type': 'adaptive', 'display': 'summarized'}, 'output_config': {'effort': 'low'}},
                'medium': {
                    'thinking': {'type': 'adaptive', 'display': 'summarized'},
                    'output_config': {'effort': 'medium'},
                },
                'high': {
                    'thinking': {'type': 'adaptive', 'display': 'summarized'},
                    'output_config': {'effort': 'high'},
                },
                'xhigh': {
                    'thinking': {'type': 'adaptive', 'display': 'summarized'},
                    'output_config': {'effort': 'max'},
                },
                'max': {'thinking': {'type': 'adaptive', 'display': 'summarized'}, 'output_config': {'effort': 'max'}},
            },
            'claude without max': {
                'minimal': {
                    'thinking': {'type': 'adaptive', 'display': 'summarized'},
                    'output_config': {'effort': 'low'},
                },
                'low': {'thinking': {'type': 'adaptive', 'display': 'summarized'}, 'output_config': {'effort': 'low'}},
                'medium': {
                    'thinking': {'type': 'adaptive', 'display': 'summarized'},
                    'output_config': {'effort': 'medium'},
                },
                'high': {
                    'thinking': {'type': 'adaptive', 'display': 'summarized'},
                    'output_config': {'effort': 'high'},
                },
                'xhigh': {
                    'thinking': {'type': 'adaptive', 'display': 'summarized'},
                    'output_config': {'effort': 'high'},
                },
                'max': {'thinking': {'type': 'adaptive', 'display': 'summarized'}, 'output_config': {'effort': 'high'}},
            },
            'gpt-oss': {
                'minimal': {'reasoning_effort': 'low'},
                'low': {'reasoning_effort': 'low'},
                'medium': {'reasoning_effort': 'medium'},
                'high': {'reasoning_effort': 'high'},
                'xhigh': {'reasoning_effort': 'high'},
                'max': {'reasoning_effort': 'high'},
            },
            'gpt': {
                'minimal': {'reasoning': {'effort': 'low'}},
                'low': {'reasoning': {'effort': 'low'}},
                'medium': {'reasoning': {'effort': 'medium'}},
                'high': {'reasoning': {'effort': 'high'}},
                'xhigh': {'reasoning': {'effort': 'xhigh'}},
                'max': {'reasoning': {'effort': 'xhigh'}},
            },
            'qwen': {
                'minimal': {'reasoning_config': 'low'},
                'low': {'reasoning_config': 'low'},
                'medium': {'reasoning_config': 'high'},
                'high': {'reasoning_config': 'high'},
                'xhigh': {'reasoning_config': 'high'},
                'max': {'reasoning_config': 'high'},
            },
            'grok': {
                'minimal': {'reasoning': {'effort': 'low'}},
                'low': {'reasoning': {'effort': 'low'}},
                'medium': {'reasoning': {'effort': 'medium'}},
                'high': {'reasoning': {'effort': 'high'}},
                'xhigh': {'reasoning': {'effort': 'xhigh'}},
                'max': {'reasoning': {'effort': 'xhigh'}},
            },
        }
    )
