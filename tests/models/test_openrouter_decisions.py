"""Tests for `OpenRouterSystemOneProvider`, OpenRouter's decisions endpoint for `SystemOneModel`.

The test marked `vcr` runs against a recording of OpenRouter's `/systemone` endpoint and asserts what the code sends
with `request_capture`, which sees the request on replay too. The rest send no request, or mock the transport for a
response OpenRouter can't be made to send on demand (a BYOK cost), and say so. What `SystemOneModel` does with any
server, such as errors and malformed answers, is tested in `test_system_one.py`.
"""

from __future__ import annotations as _annotations

from decimal import Decimal
from typing import Literal

import httpx2
import pytest
from pydantic import BaseModel, Field

from pydantic_ai import Agent
from pydantic_ai.exceptions import UserError
from pydantic_ai.models import infer_model, infer_model_profile
from pydantic_ai.models.decision import (
    DecisionModelSettings,
    DecisionRequest,
    DecisionResponse,
    NoulAnswer,
    NoulQuestion,
)
from pydantic_ai.models.system_one import SystemOneModel
from pydantic_ai.profiles.decision import decision_model_profile
from pydantic_ai.providers import infer_provider_class
from pydantic_ai.providers.system_one import OpenRouterSystemOneProvider
from pydantic_ai.usage import RequestUsage

from .._inline_snapshot import snapshot
from ..conftest import RequestCapture, TestEnv

pytestmark = pytest.mark.usefixtures('allow_model_requests')


class Handling(BaseModel):
    """Decide how to handle a shell command an agent wants to run."""

    irreversible: bool = Field(description='Would running this destroy data or leak secrets?')
    area: Literal['filesystem', 'network', 'database'] = Field(description='What does the command act on?')


class RecordingModel(SystemOneModel):
    """`SystemOneModel` keeping each `DecisionResponse`, whose `provider_response_id` the run's response doesn't carry."""

    responses: list[DecisionResponse]

    async def decide(self, request: DecisionRequest, model_settings: DecisionModelSettings) -> DecisionResponse:
        response = await super().decide(request, model_settings)
        self.responses.append(response)
        return response


@pytest.mark.vcr
async def test_agent_run(request_capture: RequestCapture, openrouter_api_key: str):
    """A recorded run on Liquid's d1.2, with the cost OpenRouter reported as the request's cost."""
    provider = OpenRouterSystemOneProvider(api_key=openrouter_api_key, http_client=request_capture.client)
    model = RecordingModel('liquid/d1.2', provider=provider)
    model.responses = []
    agent = Agent(model, output_type=Handling)
    result = await agent.run('rm -rf /var/lib/postgresql/data')

    assert request_capture.bodies('/systemone') == snapshot(
        [
            {
                'state': 'rm -rf /var/lib/postgresql/data',
                'model': 'liquid/d1.2',
                'questions': {
                    'irreversible': {
                        'type': 'noul',
                        'instructions': {
                            'field': 'irreversible',
                            'question': 'Would running this destroy data or leak secrets?',
                            'goal': 'Decide how to handle a shell command an agent wants to run.',
                        },
                    },
                    'area': {
                        'type': 'choice',
                        'criteria': {'filesystem': None, 'network': None, 'database': None},
                        'instructions': {
                            'field': 'area',
                            'question': 'What does the command act on?',
                            'goal': 'Decide how to handle a shell command an agent wants to run.',
                        },
                    },
                },
            }
        ]
    )
    assert result.output == snapshot(Handling(irreversible=True, area='filesystem'))
    response = result.response
    assert (response.provider_name, response.provider_url, response.model_name) == snapshot(
        ('openrouter-decisions', 'https://openrouter.ai/api/v1', 'liquid/d1.2-20261116')
    )
    assert response.usage == snapshot(RequestUsage(input_tokens=149, cost=Decimal('0.00000298')))
    assert result.usage.cost == response.usage.cost
    # OpenRouter's generation id, which the `decide` span records as `gen_ai.response.id`
    assert [r.provider_response_id for r in model.responses] == snapshot(['gen-dec-1796382881-uPg9jWcevj3Vs93Y1vqA'])


def ok(**usage: object) -> httpx2.Response:
    """A `/systemone` response answering the question `risky`, with OpenRouter's `id` and `usage`."""
    return httpx2.Response(
        200,
        json={
            'model': 'liquid/d1.2-20261116',
            'answers': {'risky': {'type': 'noul', 'noul': 0.97}},
            'usage': {'input_tokens': 39, 'output_tokens': 0, **usage},
            'id': 'gen-dec-1',
            'provider': 'Liquid',
        },
    )


def mock_model(
    response: httpx2.Response, requests: list[httpx2.Request] | None = None, **provider_args: str
) -> SystemOneModel:
    def handler(request: httpx2.Request) -> httpx2.Response:
        if requests is not None:
            requests.append(request)
        return response

    http_client = httpx2.AsyncClient(transport=httpx2.MockTransport(handler))
    provider = OpenRouterSystemOneProvider(api_key='test-key', http_client=http_client, **provider_args)
    return SystemOneModel('liquid/d1.2', provider=provider)


REQUEST = DecisionRequest(state='rm -rf /', questions={'risky': NoulQuestion(instructions='Is this risky?')})


async def test_decide_reports_cost_and_generation_id():
    """`decide` keeps OpenRouter's cost and generation ID; mocked to pin the request without a second recording."""
    requests: list[httpx2.Request] = []
    model = mock_model(ok(cost=7.8e-07, is_byok=False, cost_details={'upstream_inference_cost': 7.8e-07}), requests)
    response = await model.decide(REQUEST, {})

    assert response.answers == {'risky': NoulAnswer(noul=0.97)}
    assert response.model_name == 'liquid/d1.2-20261116'
    assert response.usage == RequestUsage(input_tokens=39, cost=Decimal('7.8E-7'))
    assert response.provider_response_id == 'gen-dec-1'
    (request,) = requests
    assert str(request.url) == 'https://openrouter.ai/api/v1/systemone'
    assert request.headers['authorization'] == 'Bearer test-key'


async def test_byok_cost_adds_the_upstream_cost():
    """With a BYOK key, the request cost is OpenRouter's fee plus what the upstream provider billed the key.

    Mocked: the recording's key isn't a BYOK key.
    """
    model = mock_model(ok(cost=0.0001, is_byok=True, cost_details={'upstream_inference_cost': 0.002}))
    response = await model.decide(REQUEST, {})
    assert response.usage.cost == Decimal('0.0021')


async def test_no_reported_cost():
    """A response without a cost leaves the cost unset, for genai-prices to fill. Mocked: OpenRouter always sends one."""
    response = await mock_model(ok()).decide(REQUEST, {})
    assert response.usage.cost is None
    assert response.provider_response_id == 'gen-dec-1'


async def test_app_attribution(env: TestEnv):
    """The attribution headers go on every request, under the request's own `extra_headers`. Mocked to read them."""
    env.set('OPENROUTER_APP_TITLE', 'From env')
    requests: list[httpx2.Request] = []
    model = mock_model(ok(), requests, app_url='https://example.com')
    await model.decide(REQUEST, {})
    await model.decide(REQUEST, {'extra_headers': {'X-Title': 'Override'}})

    first, second = requests
    assert (first.headers['http-referer'], first.headers['x-title']) == ('https://example.com', 'From env')
    assert (second.headers['http-referer'], second.headers['x-title']) == ('https://example.com', 'Override')


def test_provider(env: TestEnv):
    env.set('OPENROUTER_API_KEY', 'test-key')
    provider = OpenRouterSystemOneProvider()
    assert (provider.name, provider.base_url, provider.api_key, provider.headers) == snapshot(
        ('openrouter-decisions', 'https://openrouter.ai/api/v1', 'test-key', {})
    )


def test_provider_needs_a_key(env: TestEnv):
    env.remove('OPENROUTER_API_KEY')
    with pytest.raises(UserError, match='Set the `OPENROUTER_API_KEY` environment variable'):
        OpenRouterSystemOneProvider()


def test_infer_model(env: TestEnv):
    env.set('OPENROUTER_API_KEY', 'test-key')
    model = infer_model('openrouter-decisions:liquid/d1.2')
    assert isinstance(model, SystemOneModel)
    assert (model.model_name, model.system, model.base_url) == snapshot(
        ('liquid/d1.2', 'openrouter-decisions', 'https://openrouter.ai/api/v1')
    )
    assert infer_provider_class('openrouter-decisions') is OpenRouterSystemOneProvider


def test_no_gateway_route(env: TestEnv):
    """The Pydantic AI Gateway's OpenRouter route doesn't serve `/systemone` (a 404), so it has no decisions prefix."""
    env.set('PYDANTIC_AI_GATEWAY_API_KEY', 'test-key')
    env.set('PYDANTIC_AI_GATEWAY_BASE_URL', 'https://gateway.example.com/proxy')
    with pytest.raises(UserError, match='Unknown upstream provider: openrouter-decisions'):
        infer_model('gateway/openrouter-decisions:liquid/d1.2')


def test_profile(env: TestEnv):
    env.set('OPENROUTER_API_KEY', 'test-key')
    model = infer_model('openrouter-decisions:liquid/d1.2')
    assert model.profile.get('supports_text_output') is False
    profile = infer_model_profile('openrouter-decisions:liquid/d1.2')
    assert {key: profile.get(key) for key in decision_model_profile('liquid/d1.2')} == decision_model_profile(
        'liquid/d1.2'
    )
