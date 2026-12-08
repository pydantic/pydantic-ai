"""Provider-specific `AbstractAgent.run_ephemeral()` wire and pre-request behavior.

Offline unit tests rather than VCR recordings:
- `test_openai_conversation_id_rejected_during_run_ephemeral` pins a pre-request guard that rejects before I/O.
- `test_openai_codex_session_affinity_preserved_during_run_ephemeral` pins the exact rendered headers and
  `prompt_cache_key` sent to Codex, which cassette matching does not verify.
- `test_openai_native_tools_stripped_during_restricted_run_ephemeral` pins the rendered Responses API `tools`
  and `tool_choice` payload across model defaults, static/callable settings, capabilities, wrapper/fallback models,
  and nested sub-agent runs.
- `test_google_interactions_native_tools_stripped_during_restricted_run_ephemeral` pins the rendered Interactions
  API request body for `google_interactions_native_tools` across restricted and unrestricted ephemeral runs.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import httpx2
import pytest
from pydantic import JsonValue, TypeAdapter

from pydantic_ai import Agent, ModelRequestContext, RunContext, UserError
from pydantic_ai.capabilities import AbstractCapability
from pydantic_ai.models import ModelRequestParameters
from pydantic_ai.models.fallback import FallbackModel
from pydantic_ai.models.test import TestModel
from pydantic_ai.models.wrapper import WrapperModel
from pydantic_ai.settings import ModelSettings

from ..conftest import try_import

with try_import() as openai_imports_successful:
    from openai import AsyncOpenAI
    from openai.types import responses as resp

    from pydantic_ai.models.openai import OpenAIResponsesModel, OpenAIResponsesModelSettings
    from pydantic_ai.models.openai_codex import OpenAICodexModel
    from pydantic_ai.providers.openai import OpenAIProvider
    from pydantic_ai.providers.openai_codex import OpenAICodexProvider

    from .mock_openai import MockOpenAIResponses, get_mock_responses_kwargs

with try_import() as google_imports_successful:
    from pydantic_ai.models.google_interactions import GoogleInteractionsModel, GoogleInteractionsModelSettings
    from pydantic_ai.providers.google import GoogleProvider


_MINIMAL_CODEX_RESPONSE: dict[str, Any] = {
    'id': 'resp_123',
    'object': 'response',
    'created_at': 0,
    'status': 'completed',
    'model': 'gpt-5.6-luna',
    'parallel_tool_calls': True,
    'tool_choice': 'auto',
    'tools': [],
    'output': [
        {
            'type': 'message',
            'id': 'm1',
            'status': 'completed',
            'role': 'assistant',
            'content': [{'type': 'output_text', 'text': 'hi there', 'annotations': []}],
        }
    ],
    'usage': {
        'input_tokens': 3,
        'input_tokens_details': {'cached_tokens': 0, 'cache_write_tokens': 0},
        'output_tokens': 2,
        'output_tokens_details': {'reasoning_tokens': 0},
        'total_tokens': 5,
    },
}


def _codex_stream() -> list[resp.ResponseStreamEvent]:
    completed = resp.Response.model_validate(_MINIMAL_CODEX_RESPONSE)
    in_progress = completed.model_copy(update={'status': 'in_progress', 'usage': None, 'output': []})
    completed = completed.model_copy(update={'output': []})
    message_done = resp.ResponseOutputMessage(
        id='m1',
        type='message',
        role='assistant',
        status='completed',
        content=[resp.ResponseOutputText(type='output_text', text='hi there', annotations=[])],
    )
    return [
        resp.ResponseCreatedEvent(type='response.created', response=in_progress, sequence_number=0),
        resp.ResponseInProgressEvent(type='response.in_progress', response=in_progress, sequence_number=1),
        resp.ResponseOutputItemAddedEvent(
            type='response.output_item.added',
            item=message_done.model_copy(update={'status': 'in_progress', 'content': []}),
            output_index=0,
            sequence_number=2,
        ),
        resp.ResponseContentPartAddedEvent(
            type='response.content_part.added',
            part=resp.ResponseOutputText(type='output_text', text='', annotations=[]),
            item_id='m1',
            output_index=0,
            content_index=0,
            sequence_number=3,
        ),
        resp.ResponseTextDeltaEvent(
            type='response.output_text.delta',
            delta='hi there',
            item_id='m1',
            output_index=0,
            content_index=0,
            logprobs=[],
            sequence_number=4,
        ),
        resp.ResponseContentPartDoneEvent(
            type='response.content_part.done',
            part=resp.ResponseOutputText(type='output_text', text='hi there', annotations=[]),
            item_id='m1',
            output_index=0,
            content_index=0,
            sequence_number=5,
        ),
        resp.ResponseOutputItemDoneEvent(
            type='response.output_item.done', item=message_done, output_index=0, sequence_number=6
        ),
        resp.ResponseCompletedEvent(type='response.completed', response=completed, sequence_number=7),
    ]


@pytest.mark.skipif(not openai_imports_successful(), reason='openai not installed')
async def test_openai_conversation_id_rejected_during_run_ephemeral(allow_model_requests: None) -> None:
    """`OpenAIResponsesModel` rejects `openai_conversation_id` during `run_ephemeral()`."""
    mock_client = MockOpenAIResponses.create_mock([])
    model = OpenAIResponsesModel('gpt-5', provider=OpenAIProvider(openai_client=mock_client))
    agent = Agent(model, model_settings=OpenAIResponsesModelSettings(openai_conversation_id='conv_server'))

    with pytest.raises(UserError, match=r'`openai_conversation_id` cannot be used during `run_ephemeral\(\)`'):
        await agent.run_ephemeral('Side question')

    auto_agent = Agent(model, model_settings=OpenAIResponsesModelSettings(openai_conversation_id='auto'))
    with pytest.raises(UserError, match=r'`openai_conversation_id` cannot be used during `run_ephemeral\(\)`'):
        await auto_agent.run_ephemeral('Side question')

    # A sub-agent a selected tool runs inside the side turn can't write to a provider-side conversation either.
    sub_client = MockOpenAIResponses.create_mock([])
    sub_agent = Agent(
        OpenAIResponsesModel('gpt-5', provider=OpenAIProvider(openai_client=sub_client)),
        model_settings=OpenAIResponsesModelSettings(openai_conversation_id='conv_sub'),
    )
    host = Agent(TestModel(call_tools=['ask_sub']))

    @host.tool_plain
    async def ask_sub() -> str:
        return (await sub_agent.run('Nested question')).output

    with pytest.raises(UserError, match=r'`openai_conversation_id` cannot be used during `run_ephemeral\(\)`'):
        await host.run_ephemeral('Side question', tools=['ask_sub'])

    # A model whose `customize_request_parameters` returns fresh parameters keeps the side-turn marker.
    class FreshParamsModel(OpenAIResponsesModel):
        def customize_request_parameters(
            self, model_request_parameters: ModelRequestParameters
        ) -> ModelRequestParameters:
            return ModelRequestParameters(output_mode=model_request_parameters.output_mode)

    fresh = FreshParamsModel('gpt-5', provider=OpenAIProvider(openai_client=MockOpenAIResponses.create_mock([])))
    fresh_agent = Agent(fresh, model_settings=OpenAIResponsesModelSettings(openai_conversation_id='conv_server'))
    with pytest.raises(UserError, match=r'`openai_conversation_id` cannot be used during `run_ephemeral\(\)`'):
        await fresh_agent.run_ephemeral('Side question')


@pytest.mark.skipif(not openai_imports_successful(), reason='openai not installed')
async def test_openai_codex_session_affinity_preserved_during_run_ephemeral(allow_model_requests: None) -> None:
    """Grounded ephemeral side turns keep the parent conversation's Codex session headers and prompt cache key."""
    events = [_codex_stream() for _ in range(3)]
    mock_client = MockOpenAIResponses.create_mock_stream(events)
    model = OpenAICodexModel('gpt-5.6-luna', provider=OpenAICodexProvider(openai_client=mock_client))
    agent = Agent(model)

    turn1 = await agent.run('main prompt', conversation_id='conv-1')
    side = await agent.run_ephemeral('side check', conversation=turn1.conversation, tools='all')
    standalone = await agent.run_ephemeral('standalone', tools='all')

    assert side.side_conversation_id != 'conv-1'
    main_kwargs, side_kwargs, standalone_kwargs = get_mock_responses_kwargs(mock_client)
    for kwargs in (main_kwargs, side_kwargs):
        assert kwargs['extra_headers']['session-id'] == 'conv-1'
        assert kwargs['extra_headers']['thread-id'] == 'conv-1'
        assert kwargs['extra_headers']['x-client-request-id'] == 'conv-1'
        assert kwargs['prompt_cache_key'] == 'conv-1'

    assert standalone_kwargs['extra_headers']['session-id'] == standalone.side_conversation_id
    assert standalone_kwargs['prompt_cache_key'] == standalone.side_conversation_id
    assert standalone_kwargs['prompt_cache_key'] != 'conv-1'


@pytest.mark.skipif(not openai_imports_successful(), reason='openai not installed')
async def test_openai_native_tools_stripped_during_restricted_run_ephemeral(allow_model_requests: None) -> None:
    """Restricted ephemeral runs strip `openai_native_tools` across every settings layer while `tools='all'` keeps them."""
    file_search: resp.FileSearchToolParam = {'type': 'file_search', 'vector_store_ids': ['vs_secret']}
    native_settings = OpenAIResponsesModelSettings(openai_native_tools=[file_search])

    def make_responses_model(count: int, *, with_default: bool = False) -> tuple[OpenAIResponsesModel, AsyncOpenAI]:
        payloads = [resp.Response.model_validate(_MINIMAL_CODEX_RESPONSE) for _ in range(count)]
        mock_client = MockOpenAIResponses.create_mock(payloads)
        model = OpenAIResponsesModel(
            'gpt-6.1-sol',
            provider=OpenAIProvider(openai_client=mock_client),
            settings=native_settings if with_default else None,
        )
        return model, mock_client

    # 1. Model default `settings`: stripped for `tools=[]` and `tools='none'`, preserved for `tools='all'`.
    default_model, default_client = make_responses_model(3, with_default=True)
    default_agent = Agent(default_model)
    await default_agent.run_ephemeral('Empty selector', tools=[])
    await default_agent.run_ephemeral('Default none')
    await default_agent.run_ephemeral('All tools', tools='all')

    empty_kwargs, none_kwargs, all_kwargs = get_mock_responses_kwargs(default_client)
    assert 'tools' not in empty_kwargs
    assert 'tool_choice' not in empty_kwargs
    assert 'tools' not in none_kwargs
    assert all_kwargs['tools'] == [file_search]

    # 2. Static agent settings, callable run settings, capability `get_model_settings`, and `before_model_request`.
    @dataclass
    class InjectNativeToolsCap(AbstractCapability[Any]):
        def get_model_settings(self) -> ModelSettings:
            return native_settings

        async def before_model_request(
            self, ctx: RunContext[Any], request_context: ModelRequestContext
        ) -> ModelRequestContext:
            request_context.model_settings = native_settings
            return request_context

    layered_model, layered_client = make_responses_model(2)
    layered_agent = Agent(layered_model, model_settings=native_settings, capabilities=[InjectNativeToolsCap()])
    await layered_agent.run_ephemeral('Layered empty', tools=[], model_settings=lambda _ctx: native_settings)
    await layered_agent.run_ephemeral('Layered none')

    for sent in get_mock_responses_kwargs(layered_client):
        assert 'tools' not in sent
        assert 'tool_choice' not in sent

    # 3. `WrapperModel` and `FallbackModel` child defaults are also stripped under restricted ephemeral runs.
    wrapped_inner, wrapped_client = make_responses_model(1, with_default=True)
    wrapped_agent = Agent(WrapperModel(wrapped_inner))
    await wrapped_agent.run_ephemeral('Wrapped empty', tools=[])
    wrapped_sent = get_mock_responses_kwargs(wrapped_client)[0]
    assert 'tools' not in wrapped_sent
    assert 'tool_choice' not in wrapped_sent

    fallback_child, fallback_client = make_responses_model(1, with_default=True)
    fallback_agent = Agent(FallbackModel(fallback_child))
    await fallback_agent.run_ephemeral('Fallback empty', tools=[])
    fallback_sent = get_mock_responses_kwargs(fallback_client)[0]
    assert 'tools' not in fallback_sent
    assert 'tool_choice' not in fallback_sent

    # 4. A nested `sub_agent.run()` inside a selected tool keeps its own `openai_native_tools`, while
    # the outer restricted ephemeral run drops its own `openai_native_tools` on every step.
    sub_model, sub_client = make_responses_model(1, with_default=True)
    sub_agent = Agent(sub_model)

    call_payload = resp.Response.model_validate(
        {
            **_MINIMAL_CODEX_RESPONSE,
            'output': [
                {
                    'type': 'function_call',
                    'id': 'fc_1',
                    'call_id': 'call_1',
                    'name': 'delegate',
                    'arguments': '{}',
                    'status': 'completed',
                }
            ],
        }
    )
    final_payload = resp.Response.model_validate(_MINIMAL_CODEX_RESPONSE)
    parent_client = MockOpenAIResponses.create_mock([call_payload, final_payload])
    parent_model = OpenAIResponsesModel(
        'gpt-6.1-sol', provider=OpenAIProvider(openai_client=parent_client), settings=native_settings
    )
    parent_agent = Agent(parent_model)

    @parent_agent.tool_plain
    async def delegate() -> str:
        return (await sub_agent.run('nested')).output

    await parent_agent.run_ephemeral('Delegate question', tools=['delegate'])

    parent_step1, parent_step2 = get_mock_responses_kwargs(parent_client)
    assert [t['type'] for t in parent_step1['tools']] == ['function']
    assert [t['type'] for t in parent_step2['tools']] == ['function']
    assert get_mock_responses_kwargs(sub_client)[0]['tools'] == [file_search]


@pytest.mark.skipif(not google_imports_successful(), reason='google-genai not installed')
async def test_google_interactions_native_tools_stripped_during_restricted_run_ephemeral(
    allow_model_requests: None,
) -> None:
    """`GoogleInteractionsModel` drops `google_interactions_native_tools` on restricted ephemeral runs and keeps them on `tools='all'`."""
    json_adapter = TypeAdapter(dict[str, JsonValue])
    sent_bodies: list[dict[str, JsonValue]] = []

    def handle(request: httpx2.Request) -> httpx2.Response:
        sent_bodies.append(json_adapter.validate_json(request.read()))
        return httpx2.Response(
            200,
            json={
                'status': 'completed',
                'steps': [{'type': 'model_output', 'content': [{'type': 'text', 'text': 'ok'}]}],
            },
        )

    native_settings: GoogleInteractionsModelSettings = {'google_interactions_native_tools': [{'type': 'google_maps'}]}
    provider = GoogleProvider(
        api_key='test-key', http_client=httpx2.AsyncClient(transport=httpx2.MockTransport(handle))
    )
    model = GoogleInteractionsModel('gemini-3.8-flash', provider=provider, settings=native_settings)
    agent = Agent(model)

    await agent.run_ephemeral('Empty selector', tools=[])
    await agent.run_ephemeral('Default none')
    await agent.run_ephemeral('All tools', tools='all')

    empty_body, none_body, all_body = sent_bodies
    assert 'tools' not in empty_body
    assert 'tools' not in none_body
    assert all_body['tools'] == [{'type': 'google_maps'}]
