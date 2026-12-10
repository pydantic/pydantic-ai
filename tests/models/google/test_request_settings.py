"""Which request each `GoogleModelSettings` field produces.

Not VCR tests: cassettes match on method and URI only, so these assert on the request itself and answer it with a
canned response.
"""

from __future__ import annotations as _annotations

import json
from typing import Any

import httpx2
import pytest
from inline_snapshot import snapshot

from pydantic_ai import Agent

from ...conftest import try_import

with try_import() as imports_successful:
    from pydantic_ai.models.google import GoogleModel, GoogleModelSettings
    from pydantic_ai.providers.google import GoogleProvider
    from pydantic_ai.providers.google_cloud import GoogleCloudProvider

pytestmark = pytest.mark.skipif(not imports_successful(), reason='google-genai not installed')

_ROUTING_HEADERS = {'x-vertex-ai-llm-request-type': 'request', 'x-vertex-ai-llm-shared-request-type': 'shared'}


async def _send(settings: GoogleModelSettings, *, cloud: bool = False) -> httpx2.Request:
    sent: list[httpx2.Request] = []

    def handler(request: httpx2.Request) -> httpx2.Response:
        sent.append(request)
        return httpx2.Response(200, json={'candidates': [{'content': {'role': 'model', 'parts': [{'text': 'ok'}]}}]})

    async with httpx2.AsyncClient(transport=httpx2.MockTransport(handler), timeout=600) as client:
        provider_class = GoogleCloudProvider if cloud else GoogleProvider
        model = GoogleModel('gemini-3-flash-preview', provider=provider_class(api_key='key', http_client=client))
        await Agent(model, model_settings=settings).run('Hello')
    return sent[0]


async def test_google_request_settings(allow_model_requests: None):
    """Settings that don't depend on each other, sent in one request."""
    request = await _send(
        GoogleModelSettings(
            top_k=40, timeout=10, extra_headers={'x-extra': 'value'}, google_labels={'team': 'analytics'}
        )
    )

    body: dict[str, Any] = json.loads(request.content)
    assert body['generationConfig'] == snapshot({'topK': 40.0, 'responseModalities': ['TEXT']})
    assert body['labels'] == snapshot({'team': 'analytics'})
    assert 'serviceTier' not in body
    assert not _ROUTING_HEADERS.keys() & request.headers.keys()
    assert request.extensions['timeout'] == snapshot({'connect': 10.0, 'read': 10.0, 'write': 10.0, 'pool': 10.0})
    assert request.headers['x-extra'] == 'value'
    assert request.headers['content-type'] == 'application/json'


async def test_google_gemini_api_service_tier(allow_model_requests: None):
    """The Gemini API takes the tier in the body and never in a Google Cloud routing header."""
    sent: dict[str, object] = {}
    for tier in ('default', 'flex', 'priority', 'auto'):
        request = await _send(GoogleModelSettings(service_tier=tier))
        assert not _ROUTING_HEADERS.keys() & request.headers.keys()
        sent[tier] = json.loads(request.content).get('serviceTier')

    assert sent == snapshot({'default': 'standard', 'flex': 'flex', 'priority': 'priority', 'auto': None})


async def test_google_cloud_service_tier(allow_model_requests: None):
    """Google Cloud takes the tier in routing headers and never in the body."""
    cases: dict[str, GoogleModelSettings] = {
        'unset': {},
        'auto': {'service_tier': 'auto'},
        'default': {'service_tier': 'default'},
        'flex': {'service_tier': 'flex'},
        'priority': {'service_tier': 'priority'},
        'pt_then_on_demand': {'google_cloud_service_tier': 'pt_then_on_demand'},
        'pt_only': {'google_cloud_service_tier': 'pt_only'},
        'on_demand': {'google_cloud_service_tier': 'on_demand'},
        'pt_then_flex': {'google_cloud_service_tier': 'pt_then_flex'},
        'pt_then_priority': {'google_cloud_service_tier': 'pt_then_priority'},
        'flex_only': {'google_cloud_service_tier': 'flex_only'},
        'priority_only': {'google_cloud_service_tier': 'priority_only'},
        'both': {'service_tier': 'flex', 'google_cloud_service_tier': 'pt_only'},
    }
    sent: dict[str, dict[str, str]] = {}
    for name, settings in cases.items():
        request = await _send(settings, cloud=True)
        assert 'serviceTier' not in json.loads(request.content)
        sent[name] = {
            short: request.headers[header] for header, short in _ROUTING_HEADERS.items() if header in request.headers
        }

    assert sent == snapshot(
        {
            'unset': {},
            'auto': {},
            'default': {},
            'flex': {'shared': 'flex'},
            'priority': {'shared': 'priority'},
            'pt_then_on_demand': {},
            'pt_only': {'request': 'dedicated'},
            'on_demand': {'request': 'shared'},
            'pt_then_flex': {'shared': 'flex'},
            'pt_then_priority': {'shared': 'priority'},
            'flex_only': {'request': 'shared', 'shared': 'flex'},
            'priority_only': {'request': 'shared', 'shared': 'priority'},
            'both': {'request': 'dedicated'},
        }
    )
