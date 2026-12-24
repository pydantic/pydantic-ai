"""What a harness capability's nested request on the run's own model sends to the provider."""

from __future__ import annotations

import json
from dataclasses import dataclass, field

import httpx2
import pytest

from pydantic_ai import Agent, RunContext
from pydantic_ai.capabilities import AbstractCapability, ModelFallback
from pydantic_ai.messages import ModelRequest, ModelResponse, TextPart, UserPromptPart
from pydantic_ai.settings import ModelSettings
from pydantic_ai_harness.approval_reviewer import ApprovalReviewer
from pydantic_ai_harness.compaction import SummarizingCompaction
from tests.conftest import try_import

with try_import() as imports_successful:
    from pydantic_ai.models.openai import OpenAIResponsesModel, OpenAIResponsesModelSettings
    from pydantic_ai.providers.openai import OpenAIProvider

pytestmark = [
    pytest.mark.anyio,
    pytest.mark.skipif(not imports_successful(), reason='openai not installed'),
    pytest.mark.usefixtures('allow_model_requests'),
]


@dataclass
class _Request:
    host: str
    tenant_key: str | None
    body: dict[str, object]

    @property
    def is_nested(self) -> bool:
        return 'delete_all' not in json.dumps(self.body.get('tools', []))


@dataclass
class _ResponsesAPI:
    """An OpenAI Responses endpoint at each host, where the hosts in `down` fail the run's own requests."""

    down: frozenset[str] = frozenset()
    requests: list[_Request] = field(default_factory=list[_Request])

    def model(self, host: str, settings: ModelSettings | None = None) -> OpenAIResponsesModel:
        client = httpx2.AsyncClient(transport=httpx2.MockTransport(self._respond))
        provider = OpenAIProvider(base_url=f'https://{host}/v1', api_key='test', http_client=client)
        return OpenAIResponsesModel('gpt-5', provider=provider, settings=settings)

    @property
    def nested(self) -> list[_Request]:
        return [request for request in self.requests if request.is_nested]

    def _respond(self, http_request: httpx2.Request) -> httpx2.Response:
        request = _Request(
            http_request.url.host, http_request.headers.get('x-tenant-key'), json.loads(http_request.content)
        )
        self.requests.append(request)
        if not request.is_nested and request.host in self.down:
            return httpx2.Response(400, json={'error': {'message': 'down', 'type': 'invalid_request_error'}})
        output: dict[str, object]
        if 'final_result' in json.dumps(request.body.get('tools', [])):
            output = _call('final_result', '{"response": "no"}')
        elif request.is_nested or 'function_call_output' in json.dumps(request.body['input']):
            output = {
                'id': 'msg_1',
                'type': 'message',
                'role': 'assistant',
                'status': 'completed',
                'content': [{'type': 'output_text', 'text': 'done', 'annotations': []}],
            }
        else:
            output = _call('delete_all', '{}')
        return httpx2.Response(
            200,
            json={
                'id': 'resp_1',
                'object': 'response',
                'created_at': 1,
                'model': 'gpt-5',
                'status': 'completed',
                'output': [output],
                'parallel_tool_calls': True,
                'tool_choice': 'auto',
                'tools': [],
            },
        )


def _call(name: str, arguments: str) -> dict[str, object]:
    return {
        'id': f'fc_{name}',
        'call_id': f'call_{name}',
        'type': 'function_call',
        'name': name,
        'arguments': arguments,
        'status': 'completed',
    }


def _agent(model: OpenAIResponsesModel, *capabilities: AbstractCapability[None]) -> Agent[None, str]:
    agent = Agent(model, deps_type=type(None), capabilities=capabilities)

    @agent.tool_plain(requires_approval=True)
    def delete_all() -> str:
        return 'deleted'

    return agent


def _endpoint_key(ctx: RunContext[None]) -> ModelSettings:
    """A credential for the endpoint of the model the settings are resolved for."""
    return {'extra_headers': {'x-tenant-key': f'key for {ctx.model.base_url}'}}


@pytest.mark.parametrize('primary_down', [False, True], ids=['primary-answers', 'fallback-answers'])
async def test_a_review_never_sends_a_fallbacks_headers_to_the_primary_endpoint(primary_down: bool) -> None:
    """The fallback is the same model on another endpoint, so only the endpoint tells them apart."""
    api = _ResponsesAPI(down=frozenset({'primary.test'}) if primary_down else frozenset())
    agent = _agent(
        api.model('primary.test'),
        ApprovalReviewer(question='Could this cause harm?'),
        ModelFallback(api.model('fallback.test')),
    )

    result = await agent.run('go', model_settings=_endpoint_key)

    assert result.output == 'done'
    [review] = api.nested
    assert review.host == 'primary.test'
    assert review.tenant_key == (None if primary_down else 'key for https://primary.test/v1/')
    answered_by = 'fallback.test' if primary_down else 'primary.test'
    assert (api.requests[-1].host, api.requests[-1].tenant_key) == (answered_by, f'key for https://{answered_by}/v1/')


async def test_a_nested_request_stays_out_of_the_models_conversation_and_native_tools() -> None:
    """The model's own settings continue a stored conversation and add web search, which the run overrides."""
    api = _ResponsesAPI()
    model = api.model(
        'primary.test',
        OpenAIResponsesModelSettings(
            openai_conversation_id='conv_model', openai_native_tools=[{'type': 'web_search'}], openai_store=False
        ),
    )
    agent = _agent(model, ApprovalReviewer(question='Could this cause harm?'), SummarizingCompaction(keep_messages=1))

    await agent.run(
        'go',
        compact=True,
        message_history=[
            ModelRequest(parts=[UserPromptPart('first ' * 100)]),
            ModelResponse(parts=[TextPart('answer ' * 100)]),
        ],
        model_settings=OpenAIResponsesModelSettings(openai_conversation_id='conv_run', openai_native_tools=[]),
    )

    summary, review = api.nested
    for request in (summary, review):
        assert 'conversation' not in request.body
        assert 'web_search' not in json.dumps(request.body.get('tools', []))
        assert request.body['store'] is False
