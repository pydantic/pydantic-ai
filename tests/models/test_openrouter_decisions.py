"""Tests for `OpenRouterDecisionsModel`.

The test marked `vcr` runs against a recording of OpenRouter's `/systemone` endpoint and asserts what the code sends
with `request_capture`, which sees the request on replay too. The rest send no request, or mock the transport for a
response OpenRouter can't be made to send on demand (a BYOK cost, an error status, a malformed body), and say so.
"""

from __future__ import annotations as _annotations

import json
import re
from decimal import Decimal
from typing import Literal

import httpx2
import pytest
from pydantic import BaseModel, Field

from pydantic_ai import Agent, BinaryContent
from pydantic_ai.exceptions import (
    ContentFilterError,
    ModelHTTPError,
    ModelNotFoundError,
    ModelServerError,
    UnexpectedModelBehavior,
    UserError,
)
from pydantic_ai.models import infer_model, infer_model_profile
from pydantic_ai.models.decision import (
    DecisionModelSettings,
    DecisionRequest,
    DecisionResponse,
    NoulQuestion,
)
from pydantic_ai.profiles.decision import decision_model_profile
from pydantic_ai.providers import infer_provider_class
from pydantic_ai.usage import RequestUsage

from .._inline_snapshot import snapshot
from ..conftest import RequestCapture, TestEnv, try_import

with try_import() as imports_successful:
    from openai import AsyncOpenAI

    from pydantic_ai.models.openrouter_decisions import OpenRouterDecisionsModel, OpenRouterDecisionsModelSettings
    from pydantic_ai.providers.openrouter import OpenRouterProvider
    from pydantic_ai.providers.system_one import SystemOneProvider

pytestmark = [
    pytest.mark.skipif(not imports_successful(), reason='openai not installed'),
    pytest.mark.usefixtures('allow_model_requests'),
]


class Handling(BaseModel):
    """Decide how to handle a shell command an agent wants to run."""

    irreversible: bool = Field(description='Would running this destroy data or leak secrets?')
    area: Literal['filesystem', 'network', 'database'] = Field(description='What does the command act on?')


@pytest.mark.vcr
async def test_agent_run(request_capture: RequestCapture, openrouter_api_key: str):
    """A recorded run on Liquid's d1.2, with OpenRouter's reported cost and generation id."""

    class RecordingModel(OpenRouterDecisionsModel):
        """`OpenRouterDecisionsModel` keeping each `DecisionResponse`, whose `provider_response_id` the run's response doesn't carry."""

        responses: list[DecisionResponse]

        async def decide(self, request: DecisionRequest, model_settings: DecisionModelSettings) -> DecisionResponse:
            response = await super().decide(request, model_settings)
            self.responses.append(response)
            return response

    provider = OpenRouterProvider(api_key=openrouter_api_key, http_client=request_capture.client)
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
    assert request_capture.headers[0]['authorization'] == f'Bearer {openrouter_api_key}'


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
    response: httpx2.Response,
    requests: list[httpx2.Request] | None = None,
    *,
    app_url: str | None = None,
    app_title: str | None = None,
) -> OpenRouterDecisionsModel:
    def handler(request: httpx2.Request) -> httpx2.Response:
        if requests is not None:
            requests.append(request)
        return response

    http_client = httpx2.AsyncClient(transport=httpx2.MockTransport(handler))
    provider = OpenRouterProvider(api_key='test-key', http_client=http_client, app_url=app_url, app_title=app_title)
    return OpenRouterDecisionsModel('liquid/d1.2', provider=provider)


REQUEST = DecisionRequest(state='rm -rf /', questions={'risky': NoulQuestion(instructions='Is this risky?')})


class Risky(BaseModel):
    """Single-question model matching `ok()`'s `risky` answer."""

    risky: bool = Field(description='Is this risky?')


async def test_cached_tokens_reported():
    """`usage.input_tokens_details.cached_tokens` maps to `RequestUsage.cache_read_tokens`.

    Mocked: a small prompt doesn't hit OpenRouter's prompt-cache threshold on demand.
    """
    response = await mock_model(ok(input_tokens_details={'cached_tokens': 25})).decide(REQUEST, {})
    assert response.usage == RequestUsage(input_tokens=39, cache_read_tokens=25)


async def test_refusal_raises_content_filter_error():
    """A `refusal` answer from OpenRouter raises `ContentFilterError`, matching `OpenAIDecisionsModel`.

    Mocked: OpenRouter cannot be made to return a refusal on demand.
    """
    body = {
        'model': 'liquid/d1.2-20261116',
        'answers': {'risky': {'type': 'refusal'}},
        'usage': {'input_tokens': 39, 'output_tokens': 0},
    }
    with pytest.raises(
        ContentFilterError, match=re.escape("Content filter triggered. OpenRouter declined to answer: 'risky'")
    ):
        await mock_model(httpx2.Response(200, json=body)).decide(REQUEST, {})

    extra_body = {
        'model': 'liquid/d1.2-20261116',
        'answers': {'risky': {'type': 'noul', 'noul': 0.97}, 'other': {'type': 'refusal'}},
        'usage': {'input_tokens': 39, 'output_tokens': 0},
    }
    with pytest.raises(
        UnexpectedModelBehavior, match='Invalid response from OpenRouter: answer names do not match the questions'
    ):
        await mock_model(httpx2.Response(200, json=extra_body)).decide(REQUEST, {})


async def test_byok_cost_adds_the_upstream_cost():
    """With a BYOK key, the request cost is OpenRouter's fee plus what the upstream provider billed the key.

    Mocked: the recording's key isn't a BYOK key.
    """
    model = mock_model(ok(cost=0.0001, is_byok=True, cost_details={'upstream_inference_cost': 0.002}))
    response = await model.decide(REQUEST, {})
    assert response.usage.cost == Decimal('0.0021')


async def test_byok_cost_without_upstream_cost():
    """With a BYOK key and no `cost_details`, the reported cost stays OpenRouter's own fee.

    Mocked: the recording's key isn't a BYOK key.
    """
    model = mock_model(ok(cost=0.0001, is_byok=True))
    response = await model.decide(REQUEST, {})
    assert response.usage.cost == Decimal('0.0001')


async def test_no_reported_cost():
    """A response without a cost leaves the cost unset, for genai-prices to fill. Mocked: OpenRouter always sends one."""
    response = await mock_model(ok()).decide(REQUEST, {})
    assert response.usage.cost is None
    assert response.provider_response_id == 'gen-dec-1'


async def test_app_attribution(env: TestEnv):
    """The attribution headers go on every request, under the request's own `extra_headers`.

    Mocked to check `OPENROUTER_APP_TITLE` vs `extra_headers` precedence across two requests without extra live
    recordings.
    """
    env.set('OPENROUTER_APP_TITLE', 'From env')
    requests: list[httpx2.Request] = []
    model = mock_model(ok(), requests, app_url='https://example.com')
    agent = Agent(model, output_type=Risky, instructions='Decide.')
    await agent.run('rm -rf /')
    await agent.run('rm -rf /', model_settings={'extra_headers': {'X-Title': 'Override'}})

    first, second = requests
    assert (first.headers['http-referer'], first.headers['x-title']) == ('https://example.com', 'From env')
    assert (second.headers['http-referer'], second.headers['x-title']) == ('https://example.com', 'Override')


@pytest.mark.vcr
async def test_settings_are_forwarded(request_capture: RequestCapture, openrouter_api_key: str):
    """`extra_body` and `extra_headers` reach OpenRouter's `/systemone` request, while `temperature` is dropped."""
    provider = OpenRouterProvider(api_key=openrouter_api_key, http_client=request_capture.client)
    model = OpenRouterDecisionsModel('liquid/d1.2', provider=provider)
    agent = Agent(model, output_type=Handling)
    settings: OpenRouterDecisionsModelSettings = {
        'temperature': 0.5,
        'extra_body': {'provider': {'order': ['liquid']}},
        'extra_headers': {'X-Title': 'Decisions'},
    }
    result = await agent.run('rm -rf /var/lib/postgresql/data', model_settings=settings)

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
                'provider': {'order': ['liquid']},
            }
        ]
    )
    (headers,) = request_capture.headers
    assert headers['x-title'] == 'Decisions'
    assert headers['user-agent'].startswith('pydantic-ai/')
    assert result.output == snapshot(Handling(irreversible=True, area='filesystem'))


async def test_extra_body_question_override():
    """Validate answers against the questions actually sent when `extra_body` changes them.

    Mocked: verifies the override path and answer-name check without an extra live recording.
    """
    requests: list[httpx2.Request] = []
    model = mock_model(
        httpx2.Response(
            200,
            json={
                'model': 'liquid/d1.2-20261116',
                'answers': {
                    'risky': {'type': 'noul', 'noul': 0.97},
                    'extra': {'type': 'noul', 'noul': 0.5},
                },
                'usage': {'input_tokens': 39, 'output_tokens': 0},
                'id': 'gen-dec-override',
            },
        ),
        requests,
    )
    questions: dict[str, object] = {
        'risky': {'type': 'noul', 'instructions': 'Is this risky?'},
        'extra': {'type': 'noul', 'instructions': 'Extra?'},
    }
    result = await Agent(model, output_type=Risky).run(
        'rm -rf /', model_settings={'extra_body': {'questions': questions}}
    )
    assert result.output == Risky(risky=True)
    assert json.loads(requests[0].content)['questions'] == questions


async def test_unencodable_extra_body():
    """An `extra_body` that won't encode as JSON is the caller's to fix, before any request is sent."""
    with pytest.raises(UserError, match='Could not send this request to OpenRouter: Object of type object'):
        await mock_model(ok()).decide(REQUEST, {'extra_body': {'x': object()}})

    circular: dict[str, object] = {}
    circular['self'] = circular
    with pytest.raises(UserError, match='Could not send this request to OpenRouter: Circular reference detected'):
        await mock_model(ok()).decide(REQUEST, {'extra_body': circular})


async def test_non_mapping_extra_body():
    """A non-mapping `extra_body` is rejected naming OpenRouter before any request is sent."""
    with pytest.raises(UserError, match='`extra_body` must be a mapping to send it to OpenRouter'):
        await mock_model(ok()).decide(REQUEST, {'extra_body': ['not-a-mapping']})  # pyright: ignore[reportArgumentType]


async def test_images_are_refused():
    """Image input is not yet supported by `OpenRouterDecisionsModel`, so `decide` refuses it before a request is sent."""
    request = DecisionRequest(
        state='screenshot',
        questions={'risky': NoulQuestion(instructions='Is this risky?')},
        images=(BinaryContent(b'\x89PNG', media_type='image/png'),),
    )
    with pytest.raises(UserError, match='OpenRouterDecisionsModel does not yet support image input'):
        await mock_model(ok()).decide(request, {})


async def test_unknown_model():
    """OpenRouter's 404 for a model with no endpoints, as `perplexity/pplx-decider-v1.3` answered on 4 December 2026.

    Mocked: a recording of an error status adds nothing over its body.
    """
    response = httpx2.Response(
        404, json={'error': {'message': 'No endpoints found for perplexity/pplx-decider-v1.3.', 'code': 404}}
    )
    with pytest.raises(ModelHTTPError) as exc_info:
        await mock_model(response).decide(REQUEST, {})
    assert isinstance(exc_info.value, ModelNotFoundError)
    assert exc_info.value.status_code == 404


async def test_server_error():
    """A 5xx is a `ModelServerError`, so a `FallbackModel` can take over. Mocked: OpenRouter can't be made to fail."""
    response = httpx2.Response(500, json={'error': {'message': 'Internal Server Error', 'code': 500}})
    with pytest.raises(ModelServerError):
        await mock_model(response).decide(REQUEST, {'max_retries': 0})


async def test_invalid_response_schema():
    """A body that fails schema validation is unexpected model behavior naming OpenRouter. Mocked: OpenRouter sends valid ones."""
    with pytest.raises(UnexpectedModelBehavior, match='Invalid response from OpenRouter: 1 validation error'):
        await mock_model(httpx2.Response(200, json={'model': 'liquid/d1.2', 'answers': {}})).decide(REQUEST, {})


async def test_invalid_answer_value():
    """An answer that fails question-fit validation is unexpected model behavior naming OpenRouter. Mocked: OpenRouter sends valid ones."""
    body = {'model': 'liquid/d1.2', 'answers': {'risky': {'type': 'noul', 'noul': 2}}, 'usage': {}}
    with pytest.raises(
        UnexpectedModelBehavior, match="Invalid response from OpenRouter: answer 'risky' does not match"
    ):
        await mock_model(httpx2.Response(200, json=body)).decide(REQUEST, {})


async def test_answer_names_must_match():
    """An answer to a question that wasn't asked is refused, naming OpenRouter. Mocked: OpenRouter answers what it was asked."""
    response = httpx2.Response(
        200,
        json={'model': 'liquid/d1.2', 'answers': {'other': {'type': 'noul', 'noul': 0.5}}, 'usage': {}},
    )
    with pytest.raises(
        UnexpectedModelBehavior, match='Invalid response from OpenRouter: answer names do not match the questions'
    ):
        await mock_model(response).decide(REQUEST, {})


def test_init():
    model = OpenRouterDecisionsModel('liquid/d1.2', provider=OpenRouterProvider(api_key='test-key'))
    assert (model.model_name, model.system, model.base_url) == snapshot(
        ('liquid/d1.2', 'openrouter-decisions', 'https://openrouter.ai/api/v1')
    )
    assert isinstance(model.client, AsyncOpenAI)


@pytest.mark.parametrize('provider', ['openrouter', 'openrouter-decisions'])
def test_provider_by_name(env: TestEnv, provider: Literal['openrouter', 'openrouter-decisions']):
    env.set('OPENROUTER_API_KEY', 'test-key')
    model = OpenRouterDecisionsModel('liquid/d1.2', provider=provider)
    assert model.base_url == 'https://openrouter.ai/api/v1'


def test_infer_model(env: TestEnv):
    env.set('OPENROUTER_API_KEY', 'test-key')
    model = infer_model('openrouter-decisions:liquid/d1.2')
    assert isinstance(model, OpenRouterDecisionsModel)
    assert (model.model_name, model.system, model.base_url) == snapshot(
        ('liquid/d1.2', 'openrouter-decisions', 'https://openrouter.ai/api/v1')
    )
    assert infer_provider_class('openrouter-decisions') is OpenRouterProvider


def test_no_gateway_route(env: TestEnv):
    """The Pydantic AI Gateway's OpenRouter route doesn't serve `/systemone` (a 404), so it has no decisions prefix."""
    env.set('PYDANTIC_AI_GATEWAY_API_KEY', 'test-key')
    env.set('PYDANTIC_AI_GATEWAY_BASE_URL', 'https://gateway.example.com/proxy')
    with pytest.raises(UserError, match='Unknown upstream provider: openrouter-decisions'):
        infer_model('gateway/openrouter-decisions:liquid/d1.2')


def test_infer_model_refuses_another_provider():
    provider = SystemOneProvider(base_url='http://localhost:8700')
    with pytest.raises(UserError, match='OpenRouter Decisions models require an `OpenRouterProvider`'):
        infer_model('openrouter-decisions:liquid/d1.2', provider_factory=lambda _: provider)


def test_profile_is_the_decision_endpoints_not_the_providers():
    """`OpenRouterProvider` profiles a model ID as a chat model; the model and `infer_model_profile` don't use it."""
    model = OpenRouterDecisionsModel('liquid/d1.2', provider=OpenRouterProvider(api_key='test-key'))
    assert model.profile.get('supports_text_output') is False
    assert model.profile.get('default_structured_output_mode') == 'tool'
    profile = infer_model_profile('openrouter-decisions:liquid/d1.2')
    assert {key: profile.get(key) for key in decision_model_profile('liquid/d1.2')} == decision_model_profile(
        'liquid/d1.2'
    )
