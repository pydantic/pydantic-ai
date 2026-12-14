"""`AbstractCapability.resolve_model_settings`: settings added to each model request where it's sent, never recorded.

The HTTP tests answer the requests with an `httpx2.MockTransport` rather than a cassette: the claim is about the headers
the request goes out with, which `request_capture` reads off the wire, not about a provider's answer. The others use a
`FunctionModel`, which reports the settings it was called with.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any

import httpx2
import pytest
from inline_snapshot import snapshot

from pydantic_ai import Agent, ModelMessage, ModelResponse, RunContext, TextPart, ToolCallPart
from pydantic_ai.capabilities import AbstractCapability, Instrumentation, WrapperCapability
from pydantic_ai.models import Model, ModelRequestContext, ModelResolutionContext
from pydantic_ai.models.function import AgentInfo, FunctionModel
from pydantic_ai.settings import ModelSettings

from .conftest import RequestCapture, try_import

with try_import() as imports_successful:
    from logfire.testing import CaptureLogfire

    from pydantic_ai.models.openai import OpenAIChatModel
    from pydantic_ai.providers.openai import OpenAIProvider

pytestmark = pytest.mark.skipif(not imports_successful(), reason='openai or logfire not installed')

SECRET = 's3cret-acme'
_SECRETS = {'acme': f'Bearer {SECRET}'}


@dataclass
class TenantCredentials(AbstractCapability[str]):
    """Looks the tenant's credential up where the request is sent: only the tenant's name is in `deps`."""

    async def resolve_model_settings(self, ctx: ModelResolutionContext[str], *, model: Model) -> ModelSettings | None:
        return {'extra_headers': {'Authorization': _SECRETS[ctx.deps]}}


@dataclass
class Resolved(AbstractCapability[Any]):
    """Adds `settings` to every request, and notes the model each request goes to."""

    settings: ModelSettings | None
    models: list[str] | None = None

    async def resolve_model_settings(self, ctx: ModelResolutionContext[Any], *, model: Model) -> ModelSettings | None:
        if self.models is not None:
            self.models.append(model.model_name)
        return self.settings


@dataclass
class RecordedSettings(AbstractCapability[Any]):
    """Records `ctx.model_settings` as each request finishes."""

    seen: list[object]

    async def after_model_request(
        self, ctx: RunContext[Any], *, request_context: ModelRequestContext, response: ModelResponse
    ) -> ModelResponse:
        self.seen.append(ctx.model_settings)
        return response


def _chat_completion(request: httpx2.Request) -> httpx2.Response:
    if json.loads(request.content).get('stream'):
        choices: list[dict[str, Any]] = [
            {'index': 0, 'delta': {'role': 'assistant', 'content': 'done'}, 'finish_reason': None},
            {'index': 0, 'delta': {}, 'finish_reason': 'stop'},
        ]
        chunks: list[dict[str, Any]] = [
            {'id': 'c', 'object': 'chat.completion.chunk', 'created': 0, 'model': 'gpt-5', 'choices': [choice]}
            for choice in choices
        ]
        body = ''.join(f'data: {json.dumps(chunk)}\n\n' for chunk in chunks) + 'data: [DONE]\n\n'
        return httpx2.Response(200, content=body.encode(), headers={'content-type': 'text/event-stream'})
    return httpx2.Response(
        200,
        json={
            'id': 'c',
            'object': 'chat.completion',
            'created': 0,
            'model': 'gpt-5',
            'choices': [{'index': 0, 'finish_reason': 'stop', 'message': {'role': 'assistant', 'content': 'done'}}],
        },
    )


@pytest.mark.parametrize('stream', [False, True])
async def test_resolved_headers_reach_the_request_but_not_the_run(
    allow_model_requests: None, request_capture: RequestCapture, capfire: CaptureLogfire, stream: bool
) -> None:
    """The header goes out with the request, replacing a static one of the same name, but `ctx.model_settings` and the
    spans never see it."""
    client = request_capture.http_client(transport=httpx2.MockTransport(_chat_completion))
    model = OpenAIChatModel('gpt-5', provider=OpenAIProvider(api_key='key', http_client=client))
    seen: list[object] = []
    agent = Agent(model, deps_type=str, capabilities=[TenantCredentials(), RecordedSettings(seen), Instrumentation()])
    settings: ModelSettings = {'extra_headers': {'authorization': 'Bearer static', 'X-Request-Id': 'r1'}}

    if stream:
        async with agent.run_stream('go', deps='acme', model_settings=settings) as result:
            assert await result.get_output() == 'done'
    else:
        assert (await agent.run('go', deps='acme', model_settings=settings)).output == 'done'

    (headers,) = request_capture.headers
    assert headers.get_list('authorization') == [f'Bearer {SECRET}']
    assert headers['x-request-id'] == 'r1'
    assert seen == [settings]
    assert SECRET not in json.dumps(capfire.exporter.exported_spans_as_dict(), default=str)


async def test_later_capabilities_win_and_headers_merge_per_header() -> None:
    """Every capability is asked in order: `extra_headers` merge header by header, a later one wins any other key.

    A deferred capability isn't asked, and a `WrapperCapability` asks the capability it wraps.
    """
    sent: list[ModelSettings | None] = []

    def reply(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        sent.append(info.model_settings)
        return ModelResponse(parts=[TextPart('done')])

    models: list[str] = []
    agent = Agent(
        FunctionModel(reply, model_name='main'),
        capabilities=[
            Resolved({'extra_headers': {'X-A': '1', 'X-Both': 'first'}, 'temperature': 0.1}, models),
            WrapperCapability(Resolved(None)),
            Resolved({'extra_headers': {'x-both': 'second'}, 'temperature': 0.2}),
            Resolved(
                {'extra_headers': {'X-Deferred': '1'}}, id='deferred', description='Never loaded.', defer_loading=True
            ),
        ],
    )

    await agent.run('go', model_settings={'max_tokens': 10, 'extra_headers': {'X-Run': '1'}})

    assert sent == snapshot(
        [{'max_tokens': 10, 'extra_headers': {'X-Run': '1', 'X-A': '1', 'x-both': 'second'}, 'temperature': 0.2}]
    )
    assert models == ['main']


async def test_a_run_started_in_another_is_asked_about_by_both() -> None:
    """A capability's own agent run, like a review, gets the enclosing run's settings, with its own winning a conflict.

    The enclosing run's capability is told the model the nested request goes to.
    """
    sent: dict[str, list[ModelSettings | None]] = {'outer': [], 'reviewer': []}

    def reviewer_reply(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        sent['reviewer'].append(info.model_settings)
        return ModelResponse(parts=[TextPart('approved')])

    reviewer = Agent(
        FunctionModel(reviewer_reply, model_name='reviewer'),
        capabilities=[Resolved({'extra_headers': {'X-Agent': 'reviewer'}})],
    )

    def outer_reply(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        sent['outer'].append(info.model_settings)
        if len(sent['outer']) == 1:
            return ModelResponse(parts=[ToolCallPart('review', {})])
        return ModelResponse(parts=[TextPart('done')])

    models: list[str] = []
    agent = Agent(
        FunctionModel(outer_reply, model_name='outer'),
        deps_type=str,
        capabilities=[TenantCredentials(), Resolved({'extra_headers': {'X-Agent': 'outer'}}, models)],
    )

    @agent.tool_plain
    async def review() -> str:
        return (await reviewer.run('review this')).output

    assert (await agent.run('go', deps='acme')).output == 'done'
    outer: ModelSettings = {'extra_headers': {'Authorization': f'Bearer {SECRET}', 'X-Agent': 'outer'}}
    assert sent == {
        'outer': [outer, outer],
        'reviewer': [{'extra_headers': {'Authorization': f'Bearer {SECRET}', 'X-Agent': 'reviewer'}}],
    }
    assert models == ['outer', 'reviewer', 'outer']
