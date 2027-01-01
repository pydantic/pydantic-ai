"""What a harness capability's nested request on the run's own model sends to the provider.

These aren't VCR tests: a recording can't make one host refuse the run's request yet answer the review, and a stored
conversation, response or container ID only exists in the account it was made in.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field

import httpx2
import pytest

from pydantic_ai import Agent, RunContext
from pydantic_ai.capabilities import AbstractCapability, ModelFallback
from pydantic_ai.exceptions import FallbackExceptionGroup, ModelAPIError, SkipModelRequest
from pydantic_ai.messages import ModelMessage, ModelRequest, ModelResponse, TextPart, ToolCallPart, UserPromptPart
from pydantic_ai.models import Model, ModelRequestContext
from pydantic_ai.models.concurrency import ConcurrencyLimitedModel
from pydantic_ai.models.fallback import FallbackModel
from pydantic_ai.models.function import AgentInfo, FunctionModel
from pydantic_ai.settings import ModelSettings
from pydantic_ai_harness.approval_reviewer import ApprovalReviewer
from pydantic_ai_harness.compaction import SummarizingCompaction, compact_now
from tests.conftest import try_import

with try_import() as openai_imports:
    from pydantic_ai.models.openai import OpenAIResponsesModel, OpenAIResponsesModelSettings
    from pydantic_ai.providers.openai import OpenAIProvider

with try_import() as anthropic_imports:
    from anthropic.types.beta import BetaTextBlock, BetaUsage

    from pydantic_ai.models.anthropic import AnthropicModel, AnthropicModelSettings
    from pydantic_ai.providers.anthropic import AnthropicProvider
    from tests.models.mock_anthropic import MockAnthropic, completion_message, get_mock_chat_completion_kwargs

with try_import() as google_imports:
    from pydantic_ai.models.google_interactions import GoogleInteractionsModel, GoogleInteractionsModelSettings
    from pydantic_ai.providers.google import GoogleProvider

with try_import() as xai_imports:
    from pydantic_ai.models.xai import XaiModel, XaiModelSettings
    from pydantic_ai.providers.xai import XaiProvider
    from tests.models.mock_xai import MockXai, create_response, create_tool_call, get_mock_chat_create_kwargs

with try_import() as claude_agent_imports:
    from pydantic_ai.models.claude_agent import ClaudeAgentModel, ClaudeAgentModelSettings
    from pydantic_ai.providers.claude_agent import ClaudeAgentProvider
    from tests.models.claude_code_fake import FakeClaudeCode, FakeResponse, text

pytestmark = pytest.mark.usefixtures('allow_model_requests')

_HISTORY: list[ModelMessage] = [
    ModelRequest(parts=[UserPromptPart('first ' * 100)]),
    ModelResponse(parts=[TextPart('answer ' * 100)]),
    ModelRequest(parts=[UserPromptPart('second')]),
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


def _agent(model: Model, *capabilities: AbstractCapability[None]) -> Agent[None, str]:
    agent = Agent(model, deps_type=type(None), capabilities=capabilities)

    @agent.tool_plain(requires_approval=True)
    def delete_all() -> str:
        return 'deleted'

    return agent


def _endpoint_key(ctx: RunContext[None]) -> ModelSettings:
    """A credential for the endpoint of the model the settings are resolved for."""
    return {'extra_headers': {'x-tenant-key': f'key for {ctx.model.base_url}'}}


@pytest.mark.skipif(not openai_imports(), reason='openai not installed')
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


@pytest.mark.skipif(not openai_imports(), reason='openai not installed')
async def test_a_review_keeps_the_headers_when_a_fallback_models_own_candidate_answers() -> None:
    """Every candidate is already sent the run's headers."""
    api = _ResponsesAPI(down=frozenset({'first.test'}))
    model = FallbackModel(api.model('first.test'), api.model('second.test'))
    agent = _agent(ConcurrencyLimitedModel(model, limiter=1), ApprovalReviewer(question='Could this cause harm?'))

    await agent.run('go', model_settings={'extra_headers': {'x-tenant-key': 'acme'}})

    assert api.requests[1].host == 'second.test'
    [review] = api.nested
    assert review.tenant_key == 'acme'


@pytest.mark.skipif(not openai_imports(), reason='openai not installed')
async def test_a_review_keeps_the_headers_after_a_response_a_hook_built() -> None:
    class AnswerFirstStep(AbstractCapability[None]):
        async def before_model_request(
            self, ctx: RunContext[None], request_context: ModelRequestContext
        ) -> ModelRequestContext:
            if ctx.run_step == 1:
                raise SkipModelRequest(ModelResponse(parts=[ToolCallPart('delete_all', {})]))
            return request_context

    api = _ResponsesAPI()
    agent = _agent(api.model('primary.test'), ApprovalReviewer(question='Could this cause harm?'), AnswerFirstStep())

    await agent.run('go', model_settings=_endpoint_key)

    [review] = api.nested
    assert review.tenant_key == 'key for https://primary.test/v1/'


@pytest.mark.skipif(not (openai_imports() and xai_imports()), reason='openai or xai-sdk not installed')
@pytest.mark.filterwarnings(
    'ignore:The `extra_headers` setting is not supported:pydantic_ai.exceptions.UnsupportedSettingWarning'
)
async def test_a_review_keeps_the_headers_when_an_xai_candidate_answers() -> None:
    """An xAI response records a URL that `XaiModel.base_url` doesn't give; xAI itself takes no headers."""
    client = MockXai.create_mock(
        [
            create_response(tool_calls=[create_tool_call('call_1', 'delete_all', {})], finish_reason='tool_call'),
            ModelAPIError('grok-4-1-fast-non-reasoning', 'down'),
        ]
    )
    xai = XaiModel('grok-4-1-fast-non-reasoning', provider=XaiProvider(xai_client=client))
    api = _ResponsesAPI()
    agent = _agent(FallbackModel(xai, api.model('second.test')), ApprovalReviewer(question='Could this cause harm?'))

    result = await agent.run('go', model_settings={'extra_headers': {'x-tenant-key': 'acme'}})

    assert result.output == 'done'
    [review] = api.nested
    assert review.tenant_key == 'acme'


@pytest.mark.skipif(not openai_imports(), reason='openai not installed')
async def test_a_review_on_a_fallback_model_drops_the_headers_of_a_model_past_it() -> None:
    api = _ResponsesAPI(down=frozenset({'first.test', 'second.test'}))
    agent = _agent(
        FallbackModel(api.model('first.test'), api.model('second.test')),
        ApprovalReviewer(question='Could this cause harm?'),
        ModelFallback(api.model('third.test'), fallback_on=FallbackExceptionGroup),
    )

    await agent.run('go', model_settings=_endpoint_key)

    assert api.requests[-1].tenant_key == 'key for https://third.test/v1/'
    [review] = api.nested
    assert (review.host, review.tenant_key) == ('first.test', None)


async def test_a_review_never_sends_a_fallbacks_headers_to_a_primary_without_a_url() -> None:
    """Models without a URL are told apart by their ID."""
    reviews: list[ModelSettings | None] = []

    def primary(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        if not info.output_tools:
            raise ModelAPIError('primary', 'down')
        reviews.append(info.model_settings)
        return ModelResponse(parts=[ToolCallPart(info.output_tools[0].name, {'response': 'no'})])

    def fallback(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        if len(messages) > 1:
            return ModelResponse(parts=[TextPart('done')])
        return ModelResponse(parts=[ToolCallPart('delete_all', {})])

    agent = _agent(
        FunctionModel(primary, model_name='primary'),
        ApprovalReviewer(question='Could this cause harm?'),
        ModelFallback(FunctionModel(fallback, model_name='fallback')),
    )

    result = await agent.run('go', model_settings=_endpoint_key)

    assert result.output == 'done'
    [review] = reviews
    assert review is not None
    assert 'extra_headers' not in review


@pytest.mark.skipif(not openai_imports(), reason='openai not installed')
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
        message_history=_HISTORY[:2],
        model_settings=OpenAIResponsesModelSettings(openai_conversation_id='conv_run', openai_native_tools=[]),
    )

    summary, review = api.nested
    for request in (summary, review):
        assert 'conversation' not in request.body
        assert 'web_search' not in json.dumps(request.body.get('tools', []))
        assert request.body['store'] is False


@pytest.mark.skipif(not openai_imports(), reason='openai not installed')
async def test_a_summary_leaves_the_models_previous_openai_response() -> None:
    api = _ResponsesAPI()
    model = api.model('primary.test', OpenAIResponsesModelSettings(openai_previous_response_id='resp_model'))

    await compact_now(SummarizingCompaction[None](keep_messages=1), _HISTORY, model=model)

    [request] = api.requests
    assert 'previous_response_id' not in request.body


@pytest.mark.skipif(not anthropic_imports(), reason='anthropic not installed')
async def test_a_summary_leaves_the_models_anthropic_container() -> None:
    client = MockAnthropic.create_mock(
        completion_message([BetaTextBlock(text='Summary.', type='text')], BetaUsage(input_tokens=5, output_tokens=5))
    )
    model = AnthropicModel(
        'claude-sonnet-4-5',
        provider=AnthropicProvider(anthropic_client=client),
        settings=AnthropicModelSettings(anthropic_container='container_model'),
    )

    await compact_now(SummarizingCompaction[None](keep_messages=1), _HISTORY, model=model)

    [request] = get_mock_chat_completion_kwargs(client)
    assert not request.get('container')


@pytest.mark.skipif(not xai_imports(), reason='xai-sdk not installed')
async def test_a_summary_leaves_the_models_previous_xai_response() -> None:
    client = MockXai.create_mock([create_response('Summary.')])
    model = XaiModel(
        'grok-4-1-fast-non-reasoning',
        provider=XaiProvider(xai_client=client),
        settings=XaiModelSettings(xai_previous_response_id='resp_model'),
    )

    await compact_now(SummarizingCompaction[None](keep_messages=1), _HISTORY, model=model)

    [request] = get_mock_chat_create_kwargs(client)
    assert request.get('previous_response_id') is None


@pytest.mark.skipif(not google_imports(), reason='google-genai not installed')
async def test_a_summary_leaves_the_models_google_native_tools() -> None:
    bodies: list[dict[str, object]] = []

    def respond(request: httpx2.Request) -> httpx2.Response:
        bodies.append(json.loads(request.content))
        output = {'type': 'model_output', 'content': [{'type': 'text', 'text': 'Summary.'}]}
        return httpx2.Response(200, json={'status': 'completed', 'steps': [output]})

    client = httpx2.AsyncClient(transport=httpx2.MockTransport(respond))
    model = GoogleInteractionsModel(
        'gemini-3.8-flash',
        provider=GoogleProvider(api_key='test', http_client=client),
        settings=GoogleInteractionsModelSettings(google_interactions_native_tools=[{'type': 'google_search'}]),
    )

    await compact_now(SummarizingCompaction[None](keep_messages=1), _HISTORY, model=model)

    [body] = bodies
    assert 'tools' not in body


@pytest.mark.skipif(not claude_agent_imports(), reason='claude-agent-sdk not installed')
async def test_a_summary_leaves_the_users_claude_code_mcp_servers() -> None:
    provider = ClaudeAgentProvider()
    fake = FakeClaudeCode([FakeResponse([text('Summary.')])])
    provider._sessions.transport_factory = fake  # pyright: ignore[reportPrivateUsage]
    model = ClaudeAgentModel(
        'claude-sonnet-5-5',
        provider=provider,
        settings=ClaudeAgentModelSettings(claude_agent_inherit_mcp_servers=True),
    )

    await compact_now(SummarizingCompaction[None](keep_messages=1), _HISTORY, model=model)

    [session] = fake.sessions
    assert session.options.strict_mcp_config
