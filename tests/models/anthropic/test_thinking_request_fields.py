"""Which `thinking` and `output_config` unified `thinking` and `thinking_summary` produce.

Not VCR tests: cassettes match on method and URI only, so these assert on the request itself and answer it with an
error.
"""

from __future__ import annotations as _annotations

from typing import get_args

import httpx2
import pytest
from inline_snapshot import snapshot
from pydantic import JsonValue

from pydantic_ai import Agent, ModelHTTPError
from pydantic_ai.settings import ThinkingEffort

from ...conftest import RequestCapture, try_import

with try_import() as imports_successful:
    from pydantic_ai.models.anthropic import AnthropicModel, AnthropicModelSettings
    from pydantic_ai.providers.anthropic import AnthropicProvider

pytestmark = pytest.mark.skipif(not imports_successful(), reason='anthropic not installed')


def _reject(request: httpx2.Request) -> httpx2.Response:
    """Only the request is under test, so no response has to be built."""
    return httpx2.Response(400, json={'type': 'error', 'error': {'type': 'invalid_request_error', 'message': 'no'}})


@pytest.fixture
def provider(request_capture: RequestCapture) -> AnthropicProvider:
    client = request_capture.http_client(transport=httpx2.MockTransport(_reject))
    return AnthropicProvider(api_key='key', http_client=client)


async def _thinking_fields(
    provider: AnthropicProvider, capture: RequestCapture, model_name: str, settings: AnthropicModelSettings
) -> dict[str, JsonValue]:
    with pytest.raises(ModelHTTPError):
        await Agent(AnthropicModel(model_name, provider=provider), model_settings=settings).run('Hello')
    body = capture.body('/v1/messages', index=-1)
    return {key: body[key] for key in ('thinking', 'output_config') if key in body}


async def test_anthropic_thinking_request_fields(
    allow_model_requests: None, provider: AnthropicProvider, request_capture: RequestCapture
):
    """One request build, so one table: the rows differ in the model's profile flags and in the settings."""
    cases: dict[str, tuple[str, AnthropicModelSettings]] = {
        'unset': ('claude-opus-4-6', {}),
        'adaptive': ('claude-opus-4-6', {'thinking': True}),
        'budget': ('claude-sonnet-4-5', {'thinking': True}),
        'budget with effort': ('claude-opus-4-5', {'thinking': 'high'}),
        'off, thinks only when asked': ('claude-opus-4-6', {'thinking': False}),
        'off, thinks by default': ('claude-opus-5', {'thinking': False}),
        'off, between tools': ('claude-sonnet-5-5', {'thinking': False}),
        'off, always on': ('claude-opus-5-5', {'thinking': False}),
        'off, always on without effort': ('claude-mythos-preview', {'thinking': False}),
        'task budget': (
            'claude-opus-5-5',
            {'thinking': 'high', 'anthropic_task_budget': {'type': 'tokens', 'total': 2_000}},
        ),
        'summary on': ('claude-opus-4-6', {'thinking': 'high', 'thinking_summary': True}),
        'summary off': ('claude-opus-4-6', {'thinking': 'high', 'thinking_summary': False}),
        'thinks by default, summary unset': ('claude-opus-5', {}),
        'thinks by default, summary on': ('claude-opus-5', {'thinking_summary': True}),
        'thinks by default, summary off': ('claude-opus-5', {'thinking_summary': False}),
        'thinks only when asked, summary on': ('claude-opus-4-6', {'thinking_summary': True}),
        'disabled takes no display': ('claude-opus-5', {'thinking': False, 'thinking_summary': True}),
        'off and thinks only when asked, summary on': (
            'claude-opus-4-6',
            {'thinking': False, 'thinking_summary': True},
        ),
        'display alone, thinks by default': ('claude-opus-5', {'anthropic_thinking_display': 'summarized'}),
        'display alone, thinks only when asked': ('claude-opus-4-6', {'anthropic_thinking_display': 'summarized'}),
        'display on budget': ('claude-sonnet-4-5', {'thinking': 'high', 'anthropic_thinking_display': 'omitted'}),
        'always on, off, summary on': ('claude-opus-5-5', {'thinking': False, 'thinking_summary': True}),
        'always on, off, summary off': ('claude-opus-5-5', {'thinking': False, 'thinking_summary': False}),
        'always on without effort, off, summary on': (
            'claude-mythos-preview',
            {'thinking': False, 'thinking_summary': True},
        ),
        'between tools, off, summary on': ('claude-sonnet-5-5', {'thinking': False, 'thinking_summary': True}),
    }

    sent = {
        name: await _thinking_fields(provider, request_capture, model_name, settings)
        for name, (model_name, settings) in cases.items()
    }

    assert sent == snapshot(
        {
            'unset': {},
            'adaptive': {'thinking': {'type': 'adaptive', 'display': 'summarized'}},
            'budget': {'thinking': {'type': 'enabled', 'budget_tokens': 10000, 'display': 'summarized'}},
            'budget with effort': {
                'thinking': {'type': 'enabled', 'budget_tokens': 16384, 'display': 'summarized'},
                'output_config': {'effort': 'high'},
            },
            'off, thinks only when asked': {},
            'off, thinks by default': {'thinking': {'type': 'disabled'}},
            'off, between tools': {'thinking': {'type': 'between_tools'}},
            'off, always on': {'thinking': {'type': 'adaptive'}, 'output_config': {'effort': 'low'}},
            'off, always on without effort': {},
            'task budget': {
                'thinking': {'type': 'adaptive', 'display': 'summarized'},
                'output_config': {'effort': 'high', 'task_budget': {'type': 'tokens', 'total': 2000}},
            },
            'summary on': {
                'thinking': {'type': 'adaptive', 'display': 'summarized'},
                'output_config': {'effort': 'high'},
            },
            'summary off': {
                'thinking': {'type': 'adaptive', 'display': 'omitted'},
                'output_config': {'effort': 'high'},
            },
            'thinks by default, summary unset': {},
            'thinks by default, summary on': {'thinking': {'type': 'adaptive', 'display': 'summarized'}},
            'thinks by default, summary off': {'thinking': {'type': 'adaptive', 'display': 'omitted'}},
            'thinks only when asked, summary on': {},
            'disabled takes no display': {'thinking': {'type': 'disabled'}},
            'off and thinks only when asked, summary on': {},
            'display alone, thinks by default': {'thinking': {'type': 'adaptive', 'display': 'summarized'}},
            'display alone, thinks only when asked': {},
            'display on budget': {'thinking': {'type': 'enabled', 'budget_tokens': 16384, 'display': 'omitted'}},
            'always on, off, summary on': {
                'thinking': {'type': 'adaptive', 'display': 'summarized'},
                'output_config': {'effort': 'low'},
            },
            'always on, off, summary off': {
                'thinking': {'type': 'adaptive', 'display': 'omitted'},
                'output_config': {'effort': 'low'},
            },
            'always on without effort, off, summary on': {'thinking': {'type': 'adaptive', 'display': 'summarized'}},
            'between tools, off, summary on': {'thinking': {'type': 'between_tools'}},
        }
    )


async def test_anthropic_every_effort_level(
    allow_model_requests: None, provider: AnthropicProvider, request_capture: RequestCapture
):
    """Every unified level on an adaptive and a budget model, so a level a mapping misses fails here."""
    sent = {
        model_name: {
            level: await _thinking_fields(provider, request_capture, model_name, {'thinking': level})
            for level in get_args(ThinkingEffort)
        }
        for model_name in ('claude-opus-4-6', 'claude-sonnet-4-5')
    }

    assert sent == snapshot(
        {
            'claude-opus-4-6': {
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
            'claude-sonnet-4-5': {
                'minimal': {'thinking': {'type': 'enabled', 'budget_tokens': 1024, 'display': 'summarized'}},
                'low': {'thinking': {'type': 'enabled', 'budget_tokens': 2048, 'display': 'summarized'}},
                'medium': {'thinking': {'type': 'enabled', 'budget_tokens': 10000, 'display': 'summarized'}},
                'high': {'thinking': {'type': 'enabled', 'budget_tokens': 16384, 'display': 'summarized'}},
                'xhigh': {'thinking': {'type': 'enabled', 'budget_tokens': 32768, 'display': 'summarized'}},
                'max': {'thinking': {'type': 'enabled', 'budget_tokens': 32768, 'display': 'summarized'}},
            },
        }
    )
