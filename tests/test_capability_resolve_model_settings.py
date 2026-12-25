"""`AbstractCapability.resolve_model_settings`: settings added to each model request where it's sent, never recorded.

The HTTP tests answer the requests with an `httpx2.MockTransport` rather than a cassette: the claim is about the headers
the request goes out with, which `request_capture` reads off the wire, not about a provider's answer. The others use a
`FunctionModel`, which reports the settings it was called with.
"""

from __future__ import annotations

import asyncio
import json
from collections.abc import AsyncIterator
from dataclasses import dataclass
from typing import Any

import httpx2
import pytest
from inline_snapshot import snapshot

from pydantic_ai import (
    Agent,
    ModelMessage,
    ModelRequest,
    ModelResponse,
    RunContext,
    TextPart,
    ToolCallPart,
    ToolOutput,
    UsageLimits,
)
from pydantic_ai.capabilities import AbstractCapability, Instrumentation, NativeCompaction, WrapperCapability
from pydantic_ai.models import Model, ModelRequestContext, ModelResolutionContext
from pydantic_ai.models.function import AgentInfo, FunctionModel
from pydantic_ai.settings import ModelSettings
from pydantic_ai.toolsets import FunctionToolset, ToolsetTool

from .conftest import RequestCapture, try_import

with try_import() as imports_successful:
    from logfire.testing import CaptureLogfire

    from pydantic_ai.models.anthropic import AnthropicModel
    from pydantic_ai.models.openai import OpenAIChatModel, OpenAIResponsesModel
    from pydantic_ai.providers.anthropic import AnthropicProvider
    from pydantic_ai.providers.openai import OpenAIProvider

pytestmark = pytest.mark.skipif(not imports_successful(), reason='anthropic, openai or logfire not installed')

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


def _openai_responses(request: httpx2.Request) -> httpx2.Response:
    if request.url.path.endswith('/input_tokens'):
        return httpx2.Response(200, json={'object': 'response.input_tokens', 'input_tokens': 5})
    if request.url.path.endswith('/compact'):
        item: dict[str, object] = {'id': 'cmp_1', 'type': 'compaction', 'encrypted_content': 'opaque'}
        response: dict[str, object] = {'id': 'c', 'object': 'response.compaction'}
    else:
        content: list[dict[str, object]] = [{'type': 'output_text', 'text': 'done', 'annotations': []}]
        item = {'id': 'm', 'type': 'message', 'role': 'assistant', 'status': 'completed', 'content': content}
        response = {'id': 'r', 'object': 'response', 'model': 'gpt-5', 'status': 'completed'}
        response |= {'parallel_tool_calls': True, 'tool_choice': 'auto', 'tools': []}
    usage = {'input_tokens': 1, 'output_tokens': 1, 'total_tokens': 2}
    usage |= {'input_tokens_details': {'cached_tokens': 0}, 'output_tokens_details': {'reasoning_tokens': 0}}
    return httpx2.Response(200, json={**response, 'created_at': 0, 'output': [item], 'usage': usage})


def _anthropic_messages(request: httpx2.Request) -> httpx2.Response:
    if request.url.path.endswith('/count_tokens'):
        return httpx2.Response(200, json={'input_tokens': 5})
    compacting = 'compaction' in json.loads(request.content)
    content = (
        {'type': 'compaction', 'content': 'a summary', 'signature': 's'}
        if compacting
        else {'type': 'text', 'text': 'done'}
    )
    return httpx2.Response(
        200,
        json={
            'id': 'm',
            'type': 'message',
            'role': 'assistant',
            'model': 'claude-haiku-5-5',
            'content': [content],
            'stop_reason': 'compaction' if compacting else 'end_turn',
            'usage': {'input_tokens': 1, 'output_tokens': 1},
        },
    )


@pytest.mark.parametrize(
    ('provider', 'paths'),
    [
        ('openai', ['/v1/responses/compact', '/v1/responses/input_tokens', '/v1/responses']),
        ('anthropic', ['/v1/messages', '/v1/messages/count_tokens', '/v1/messages']),
    ],
)
async def test_resolved_headers_reach_the_token_count_and_native_compaction(
    allow_model_requests: None,
    request_capture: RequestCapture,
    capfire: CaptureLogfire,
    provider: str,
    paths: list[str],
) -> None:
    """The requests that compact the history and count its tokens get the header like the request they come before."""
    if provider == 'openai':
        client = request_capture.http_client(transport=httpx2.MockTransport(_openai_responses))
        model = OpenAIResponsesModel('gpt-5', provider=OpenAIProvider(api_key='key', http_client=client))
    else:
        client = request_capture.http_client(transport=httpx2.MockTransport(_anthropic_messages))
        model = AnthropicModel('claude-haiku-5-5', provider=AnthropicProvider(api_key='key', http_client=client))
    seen: list[object] = []
    agent = Agent(
        model,
        deps_type=str,
        capabilities=[TenantCredentials(), RecordedSettings(seen), NativeCompaction(), Instrumentation()],
    )
    settings: ModelSettings = {'max_tokens': 1000, 'timeout': 7, 'extra_headers': {'X-Request-Id': 'r1'}}

    result = await agent.run(
        'go',
        deps='acme',
        message_history=[ModelRequest.user_text_prompt('hi'), ModelResponse(parts=[TextPart('hello')])],
        model_settings=settings,
        compact=True,
        usage_limits=UsageLimits(input_tokens_limit=100, count_tokens_before_request=True),
    )

    assert result.output == 'done'
    assert request_capture.paths == paths
    assert [headers.get_list('authorization') for headers in request_capture.headers] == [[f'Bearer {SECRET}']] * 3
    assert [headers['x-request-id'] for headers in request_capture.headers] == ['r1'] * 3
    timeout = {'connect': 7, 'read': 7, 'write': 7, 'pool': 7}
    assert [extensions['timeout'] for extensions in request_capture.extensions] == [timeout] * 3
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
            WrapperCapability(Resolved({'extra_headers': {'X-Wrapped': '1'}})),
            Resolved({'extra_headers': {'x-both': 'second'}, 'temperature': 0.2}),
            Resolved(
                {'extra_headers': {'X-Deferred': '1'}}, id='deferred', description='Never loaded.', defer_loading=True
            ),
        ],
    )

    await agent.run('go', model_settings={'max_tokens': 10, 'extra_headers': {'X-Run': '1'}})

    assert sent == snapshot(
        [
            {
                'max_tokens': 10,
                'extra_headers': {'X-Run': '1', 'X-A': '1', 'X-Wrapped': '1', 'x-both': 'second'},
                'temperature': 0.2,
            }
        ]
    )
    assert models == ['main']


def _settings_recording_agent(
    name: str, sent: list[ModelSettings | None], *capabilities: AbstractCapability[Any]
) -> Agent[None, str]:
    def reply(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        sent.append(info.model_settings)
        return ModelResponse(parts=[TextPart('approved')])

    return Agent(
        FunctionModel(reply, model_name=name),
        capabilities=[Resolved({'extra_headers': {'X-Agent': name}}), *capabilities],
    )


@dataclass
class Reviews(AbstractCapability[Any]):
    """Has `reviewer` review the conversation before each model request, as a capability's own run."""

    reviewer: Agent[None, str]
    reviews: list[str]

    async def before_model_request(
        self, ctx: RunContext[Any], request_context: ModelRequestContext
    ) -> ModelRequestContext:
        self.reviews.append((await self.reviewer.run('review this')).output)
        return request_context


async def test_a_capabilitys_own_run_is_asked_about_by_both() -> None:
    """A capability's own agent run, like a review, gets the enclosing run's settings, with its own winning a conflict.

    The enclosing run's capability is told the model the nested request goes to.
    """
    reviewer_sent: list[ModelSettings | None] = []
    reviewer = _settings_recording_agent('reviewer', reviewer_sent)
    outer_sent: list[ModelSettings | None] = []

    def outer_reply(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        outer_sent.append(info.model_settings)
        return ModelResponse(parts=[TextPart('done')])

    models: list[str] = []
    reviews: list[str] = []
    agent = Agent(
        FunctionModel(outer_reply, model_name='outer'),
        deps_type=str,
        capabilities=[
            TenantCredentials(),
            Resolved({'extra_headers': {'X-Agent': 'outer'}}, models),
            Reviews(reviewer, reviews),
        ],
    )

    assert (await agent.run('go', deps='acme')).output == 'done'
    assert reviews == ['approved']
    assert outer_sent == [{'extra_headers': {'Authorization': f'Bearer {SECRET}', 'X-Agent': 'outer'}}]
    assert reviewer_sent == [{'extra_headers': {'Authorization': f'Bearer {SECRET}', 'X-Agent': 'reviewer'}}]
    assert models == ['reviewer', 'outer']


async def test_a_sub_agent_run_from_a_tool_is_not_asked_about_by_the_outer_run() -> None:
    """A sub-agent a tool delegates to may send to another model or provider, so the outer run's credential stays out.

    A run its own capability starts from inside the sub-agent is still asked about by the sub-agent's capabilities.
    """
    sub_sent: list[ModelSettings | None] = []
    reviewer_sent: list[ModelSettings | None] = []
    reviews: list[str] = []
    sub_agent = _settings_recording_agent(
        'sub',
        sub_sent,
        Resolved({'extra_headers': {'X-Tenant': 'sub'}}),
        Reviews(_settings_recording_agent('reviewer', reviewer_sent), reviews),
    )
    outer_sent: list[ModelSettings | None] = []

    def outer_reply(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        outer_sent.append(info.model_settings)
        if len(outer_sent) == 1:
            return ModelResponse(parts=[ToolCallPart('delegate', {})])
        return ModelResponse(parts=[TextPart('done')])

    models: list[str] = []
    agent = Agent(
        FunctionModel(outer_reply, model_name='outer'),
        deps_type=str,
        capabilities=[TenantCredentials(), Resolved(None, models)],
    )

    @agent.tool_plain
    async def delegate() -> str:
        return (await sub_agent.run('do this')).output

    assert (await agent.run('go', deps='acme')).output == 'done'
    outer: ModelSettings = {'extra_headers': {'Authorization': f'Bearer {SECRET}'}}
    assert outer_sent == [outer, outer]
    assert sub_sent == [{'extra_headers': {'X-Agent': 'sub', 'X-Tenant': 'sub'}}]
    assert reviews == ['approved']
    assert reviewer_sent == [{'extra_headers': {'X-Tenant': 'sub', 'X-Agent': 'reviewer'}}]
    assert models == ['outer', 'outer']


async def test_a_sub_agent_run_from_any_toolset_or_output_function_is_not_asked_about_by_the_outer_run() -> None:
    """The boundary is the tool call, whichever toolset runs it, and an output function handing off to another agent."""
    sub_sent: list[ModelSettings | None] = []
    sub_agent = _settings_recording_agent('sub', sub_sent)

    class Delegating(FunctionToolset[str]):
        """Runs the sub-agent itself rather than through `FunctionToolset.call_tool`, like a custom toolset."""

        async def call_tool(
            self, name: str, tool_args: dict[str, Any], ctx: RunContext[str], tool: ToolsetTool[str]
        ) -> Any:
            return (await sub_agent.run('do this')).output

    toolset = Delegating()

    @toolset.tool_plain
    def delegate() -> str:  # pragma: no cover
        raise AssertionError('Delegating runs the sub-agent itself')

    async def handoff(task: str) -> str:
        return (await sub_agent.run(task)).output

    def outer_reply(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        if len(messages) == 1:
            return ModelResponse(parts=[ToolCallPart('delegate', {})])
        return ModelResponse(parts=[ToolCallPart(info.output_tools[0].name, {'task': 'finish this'})])

    agent = Agent(
        FunctionModel(outer_reply, model_name='outer'),
        deps_type=str,
        toolsets=[toolset],
        output_type=ToolOutput(handoff),
        capabilities=[TenantCredentials()],
    )

    assert (await agent.run('go', deps='acme')).output == 'approved'
    assert sub_sent == [{'extra_headers': {'X-Agent': 'sub'}}] * 2


async def test_a_run_the_application_starts_in_the_callers_block_is_not_asked_about_by_the_outer_run() -> None:
    """The caller's block of `iter()` or `run_stream()` is not a step of the run, so its credential stays out.

    That holds for a run started in the block, in a task created there that runs after the outer run ended, and in a
    later sibling run opened from the same task.
    """
    other_sent: list[ModelSettings | None] = []
    other = _settings_recording_agent('other', other_sent)
    outer_sent: list[ModelSettings | None] = []

    def outer_reply(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        outer_sent.append(info.model_settings)
        return ModelResponse(parts=[TextPart('done')])

    async def outer_stream(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[str]:
        outer_sent.append(info.model_settings)
        yield 'done'

    agent = Agent(
        FunctionModel(outer_reply, stream_function=outer_stream, model_name='outer'),
        deps_type=str,
        capabilities=[TenantCredentials()],
    )
    expected: ModelSettings = {'extra_headers': {'X-Agent': 'other'}}

    gate = asyncio.Event()

    async def later() -> None:
        await gate.wait()
        await other.run('in a task created in the block')

    async with agent.run_stream('go', deps='acme') as result:
        await other.run('in the block')
        task = asyncio.create_task(later())
        await result.get_output()
    assert other_sent == [expected]
    gate.set()
    await task
    assert other_sent == [expected] * 2

    async with agent.iter('go', deps='acme') as run_a, other.iter('sibling') as run_b:
        async for _ in run_b:
            pass
        async for _ in run_a:
            pass
    async with agent.iter('go', deps='acme') as run_c:
        await other.run('between steps')
        async for _ in run_c:
            pass
    assert other_sent == [expected] * 4
    assert outer_sent == [{'extra_headers': {'Authorization': f'Bearer {SECRET}'}}] * 3


async def test_a_run_started_by_a_hook_of_the_run_is_still_asked_about_by_it_after_the_callers_block_ran() -> None:
    """A step's hooks are inside the run even while the caller's block, which is not, holds the same run's context."""
    reviewer_sent: list[ModelSettings | None] = []
    reviews: list[str] = []
    agent = Agent(
        FunctionModel(lambda messages, info: ModelResponse(parts=[TextPart('done')]), model_name='outer'),
        deps_type=str,
        capabilities=[TenantCredentials(), Reviews(_settings_recording_agent('reviewer', reviewer_sent), reviews)],
    )

    async with agent.iter('go', deps='acme') as run:
        async for _ in run:
            pass
    assert reviews == ['approved']
    assert reviewer_sent == [{'extra_headers': {'Authorization': f'Bearer {SECRET}', 'X-Agent': 'reviewer'}}]


@dataclass
class ReviewsOnDeactivate(AbstractCapability[Any]):
    """Has `reviewer` review the conversation as the run ends, from `on_deactivate`."""

    reviewer: Agent[None, str]
    reviews: list[str]

    async def on_deactivate(self, ctx: RunContext[Any]) -> None:
        self.reviews.append((await self.reviewer.run('review this')).output)


async def test_a_run_started_as_the_run_ends_is_still_asked_about_by_it() -> None:
    """The run's own teardown is a step of the run, as its other hooks are, though it holds the run's own context."""
    reviewer_sent: list[ModelSettings | None] = []
    reviews: list[str] = []
    agent = Agent(
        FunctionModel(lambda messages, info: ModelResponse(parts=[TextPart('done')]), model_name='outer'),
        deps_type=str,
        capabilities=[
            TenantCredentials(),
            ReviewsOnDeactivate(_settings_recording_agent('reviewer', reviewer_sent), reviews),
        ],
    )

    await agent.run('go', deps='acme')
    assert reviews == ['approved']
    assert reviewer_sent == [{'extra_headers': {'Authorization': f'Bearer {SECRET}', 'X-Agent': 'reviewer'}}]


@dataclass
class ReviewsInABlock(AbstractCapability[Any]):
    """Has `reviewer` review the conversation from inside the caller's block of a run of `inner`."""

    inner: Agent[None, str]
    reviewer: Agent[None, str]

    async def before_model_request(
        self, ctx: RunContext[Any], request_context: ModelRequestContext
    ) -> ModelRequestContext:
        async with self.inner.iter('review') as run:
            await self.reviewer.run('review this')
            async for _ in run:
                pass
        return request_context


async def test_a_run_started_in_the_block_of_a_run_a_hook_started_is_asked_about_by_the_hooks_run() -> None:
    """The caller's block of a run that a hook started belongs to that hook's run, so the outer run is asked."""
    reviewer_sent: list[ModelSettings | None] = []
    inner = Agent(FunctionModel(lambda messages, info: ModelResponse(parts=[TextPart('ok')]), model_name='inner'))
    agent = Agent(
        FunctionModel(lambda messages, info: ModelResponse(parts=[TextPart('done')]), model_name='outer'),
        deps_type=str,
        capabilities=[
            TenantCredentials(),
            ReviewsInABlock(inner, _settings_recording_agent('reviewer', reviewer_sent)),
        ],
    )

    await agent.run('go', deps='acme')
    assert reviewer_sent == [{'extra_headers': {'Authorization': f'Bearer {SECRET}', 'X-Agent': 'reviewer'}}]
