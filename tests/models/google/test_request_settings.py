"""Which request each `GoogleModelSettings` field produces.

Not VCR tests: cassettes match on method and URI only, so these assert on the request itself and answer it with a
canned response.
"""

from __future__ import annotations as _annotations

import httpx2
import pytest
from inline_snapshot import snapshot

from pydantic_ai import Agent
from pydantic_ai.exceptions import ModelHTTPError

from ...conftest import RequestCapture, try_import

with try_import() as imports_successful:
    from pydantic_ai.models.google import GoogleModel, GoogleModelSettings
    from pydantic_ai.models.google_decisions import GoogleDecisionsModel
    from pydantic_ai.providers.google import GoogleProvider
    from pydantic_ai.providers.google_cloud import GoogleCloudProvider

pytestmark = pytest.mark.skipif(not imports_successful(), reason='google-genai not installed')

_ROUTING_HEADERS = {'x-vertex-ai-llm-request-type': 'request', 'x-vertex-ai-llm-shared-request-type': 'shared'}


def _answer(request: httpx2.Request) -> httpx2.Response:
    return httpx2.Response(200, json={'candidates': [{'content': {'role': 'model', 'parts': [{'text': 'ok'}]}}]})


def _model(capture: RequestCapture, *, cloud: bool = False) -> GoogleModel:
    client = capture.http_client(timeout=600, transport=httpx2.MockTransport(_answer))
    provider_class = GoogleCloudProvider if cloud else GoogleProvider
    return GoogleModel('gemini-3-flash-preview', provider=provider_class(api_key='key', http_client=client))


async def test_google_request_settings(allow_model_requests: None, request_capture: RequestCapture):
    """Settings that don't depend on each other, sent in one request."""
    settings = GoogleModelSettings(
        top_k=40, timeout=10, extra_headers={'x-extra': 'value'}, google_labels={'team': 'analytics'}
    )

    await Agent(_model(request_capture), model_settings=settings).run('Hello')

    body, headers = request_capture.body(), request_capture.headers[0]
    assert body['generationConfig'] == snapshot({'topK': 40.0, 'responseModalities': ['TEXT']})
    assert body['labels'] == snapshot({'team': 'analytics'})
    assert 'serviceTier' not in body
    assert not _ROUTING_HEADERS.keys() & headers.keys()
    assert request_capture.extensions[0]['timeout'] == snapshot(
        {'connect': 10.0, 'read': 10.0, 'write': 10.0, 'pool': 10.0}
    )
    assert headers['x-extra'] == 'value'
    assert headers['content-type'] == 'application/json'


@pytest.mark.parametrize('decisions', [False, True])
@pytest.mark.parametrize('timeout,sent', [(0, 0.001), (0.0005, 0.001), (0.001, 0.001), (1.5, 1.5)])
async def test_google_timeout_sent_to_httpx(
    allow_model_requests: None, request_capture: RequestCapture, decisions: bool, timeout: float, sent: float
):
    """The SDK takes whole milliseconds and reads `0` as no timeout, so a shorter one is sent as 1 ms.

    The 1 ms and 1.5 s cases check that those are sent unchanged.
    """
    transport = httpx2.MockTransport(lambda request: httpx2.Response(400, json={}))
    client = request_capture.http_client(timeout=600, transport=transport)
    model_class = GoogleDecisionsModel if decisions else GoogleModel
    model = model_class('gemini-3-flash-preview', provider=GoogleProvider(api_key='key', http_client=client))
    agent = Agent(model, instructions='Is this a greeting?', output_type=bool)

    with pytest.raises(ModelHTTPError):
        await agent.run('Hello', model_settings={'timeout': timeout})

    assert request_capture.extensions[0]['timeout'] == {'connect': sent, 'read': sent, 'write': sent, 'pool': sent}


async def test_google_gemini_api_service_tier(allow_model_requests: None, request_capture: RequestCapture):
    """The Gemini API takes the tier in the body and never in a Google Cloud routing header."""
    model = _model(request_capture)
    sent: dict[str, object] = {}
    for tier in ('default', 'flex', 'priority', 'auto'):
        await Agent(model, model_settings=GoogleModelSettings(service_tier=tier)).run('Hello')
        assert not _ROUTING_HEADERS.keys() & request_capture.headers[-1].keys()
        sent[tier] = request_capture.body(index=-1).get('serviceTier')

    assert sent == snapshot({'default': 'standard', 'flex': 'flex', 'priority': 'priority', 'auto': None})


async def test_google_cloud_service_tier(allow_model_requests: None, request_capture: RequestCapture):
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
    model = _model(request_capture, cloud=True)
    sent: dict[str, dict[str, str]] = {}
    for name, settings in cases.items():
        await Agent(model, model_settings=settings).run('Hello')
        assert 'serviceTier' not in request_capture.body(index=-1)
        headers = request_capture.headers[-1]
        sent[name] = {short: headers[header] for header, short in _ROUTING_HEADERS.items() if header in headers}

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
