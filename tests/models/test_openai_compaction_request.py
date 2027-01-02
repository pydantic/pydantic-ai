"""The body of the OpenAI `/responses/compact` request (#20701).

Not VCR tests: they pin which fields the request omits and requests no recording can be made for (other endpoints,
settings the API refuses), and cassette matching doesn't reliably compare bodies.
"""

from __future__ import annotations as _annotations

import json
import warnings
from dataclasses import replace
from typing import Literal

import httpx2
import pytest
from pydantic import JsonValue

from pydantic_ai import Agent
from pydantic_ai.capabilities import NativeCompaction, NativeTool
from pydantic_ai.computer_use import COMPUTER_KIND
from pydantic_ai.messages import (
    CompactionPart,
    ModelMessage,
    ModelRequest,
    ModelResponse,
    ModelSettingsDeltaPart,
    TextPart,
    ToolAvailabilityDeltaPart,
    ToolCallPart,
    ToolReturnPart,
    UserPromptPart,
)
from pydantic_ai.models import ModelRequestContext, ModelRequestParameters
from pydantic_ai.models.test import TestModel
from pydantic_ai.native_tools import FileSearchTool, MCPServerTool, WebSearchTool
from pydantic_ai.native_tools._tool_search import ToolSearchTool
from pydantic_ai.output import OutputObjectDefinition
from pydantic_ai.settings import ToolOrOutput
from pydantic_ai.tools import ToolDefinition

from ..computer_fakes import FAKE_SCREENSHOT
from ..conftest import RequestCapture, try_import
from .mock_openai import with_history_digests

with try_import() as imports_successful:
    from openai import AsyncAzureOpenAI, AsyncOpenAI

    from pydantic_ai.models.openai import OpenAIResponsesModel, OpenAIResponsesModelSettings
    from pydantic_ai.profiles.openai import OpenAIModelProfile
    from pydantic_ai.providers.azure import AzureProvider
    from pydantic_ai.providers.openai import OpenAIProvider
    from pydantic_ai.providers.openrouter import OpenRouterProvider

with try_import() as mcp_imports_successful:
    from fastmcp.server import FastMCP

    from pydantic_ai.mcp import MCPToolset

pytestmark = [
    pytest.mark.skipif(not imports_successful(), reason='openai not installed'),
]

_OPENAI = 'https://api.openai.com/v1'
_LOOKUP = ToolDefinition(name='lookup', parameters_json_schema={'type': 'object', 'properties': {}})
_OTHER = ToolDefinition(name='other', parameters_json_schema={'type': 'object', 'properties': {}})
_HISTORY: list[ModelMessage] = [
    ModelRequest.user_text_prompt('Hello'),
    ModelResponse(parts=[TextPart('Hi')]),
]
_HISTORY_INPUT: list[JsonValue] = [{'role': 'user', 'content': 'Hello'}, {'role': 'assistant', 'content': 'Hi'}]


class _ListKeys(dict[str, object]):
    """A mapping whose `keys()` isn't a set view."""

    # Never called: compaction asks for membership only, as this class's test shows.
    def keys(self) -> list[str]:  # pragma: no cover  # pyright: ignore[reportIncompatibleMethodOverride]
        return list(super().keys())


async def _compaction_body(
    model_name: str = 'gpt-6.1-sol',
    *,
    settings: OpenAIResponsesModelSettings | None = None,
    params: ModelRequestParameters | None = None,
    messages: list[ModelMessage] | None = None,
    endpoint: str = 'openai',
    profile: OpenAIModelProfile | None = None,
    focus: str | None = None,
) -> dict[str, JsonValue]:
    """The JSON body the compaction request puts on the wire."""
    bodies: list[dict[str, JsonValue]] = []

    def handle(request: httpx2.Request) -> httpx2.Response:
        bodies.append(json.loads(request.content))
        return httpx2.Response(
            200,
            json={
                'id': 'resp_compact',
                'object': 'response.compaction',
                'created_at': 0,
                'output': [{'type': 'compaction', 'id': 'cmp_1', 'encrypted_content': 'x'}],
                'usage': {
                    'input_tokens': 1,
                    'output_tokens': 1,
                    'total_tokens': 2,
                    'input_tokens_details': {'cached_tokens': 0, 'cache_write_tokens': 0},
                    'output_tokens_details': {'reasoning_tokens': 0},
                },
            },
        )

    http_client = httpx2.AsyncClient(transport=httpx2.MockTransport(handle))
    if endpoint == 'azure':
        provider = AzureProvider(
            openai_client=AsyncAzureOpenAI(
                azure_endpoint='https://example.openai.azure.com',
                api_version='2025-04-01-preview',
                api_key='test',
                http_client=http_client,
            )
        )
    elif endpoint == 'openrouter':
        provider = OpenRouterProvider(api_key='test', http_client=http_client)
    else:
        base_url = _OPENAI if endpoint == 'openai' else endpoint
        provider = OpenAIProvider(openai_client=AsyncOpenAI(api_key='test', base_url=base_url, http_client=http_client))
    model = OpenAIResponsesModel(model_name, provider=provider, profile=profile)
    await model.compact_messages(
        ModelRequestContext(
            model=model,
            messages=_HISTORY if messages is None else messages,
            model_settings=settings,
            model_request_parameters=params or ModelRequestParameters(function_tools=[_LOOKUP]),
        ),
        instructions=focus,
    )
    (body,) = bodies
    return body


def _settings(extra: OpenAIResponsesModelSettings | None = None) -> OpenAIResponsesModelSettings:
    """Settings that put something in each of the four fields, and in others compaction doesn't repeat."""
    settings = OpenAIResponsesModelSettings(
        openai_reasoning_effort='low',
        openai_text_verbosity='low',
        parallel_tool_calls=False,
        openai_prompt_cache_key='conversation-1',
        openai_prompt_cache_retention='24h',
        openai_service_tier='priority',
    )
    return {**settings, **(extra or {})}


def _names(tools: JsonValue) -> list[JsonValue]:
    assert isinstance(tools, list)
    return [tool.get('name', tool['type']) for tool in tools if isinstance(tool, dict)]


async def test_compaction_repeats_the_conversation_fields_on_openai(allow_model_requests: None):
    """Not a VCR test: it pins the whole body, including what is left out."""
    body = await _compaction_body(settings=_settings())

    assert body == {
        'model': 'gpt-6.1-sol',
        'input': _HISTORY_INPUT,
        'tools': [
            {
                'type': 'function',
                'name': 'lookup',
                'description': None,
                'parameters': {'type': 'object', 'properties': {}, 'additionalProperties': False},
                'strict': False,
            }
        ],
        'reasoning': {'effort': 'low', 'context': 'all_turns'},
        'text': {'verbosity': 'low'},
        'parallel_tool_calls': False,
    }


@pytest.mark.parametrize('endpoint', ['azure', 'openrouter', 'https://proxy.example.com/v1'])
async def test_compaction_is_unchanged_elsewhere(allow_model_requests: None, endpoint: str):
    """Not a VCR test: these endpoints aren't known to accept the fields, so there is nothing to record."""
    model_name = 'openai/gpt-6.1-sol' if endpoint == 'openrouter' else 'gpt-6.1-sol'

    body = await _compaction_body(model_name, settings=_settings(), endpoint=endpoint)

    assert body == {'model': model_name, 'input': _HISTORY_INPUT}


@pytest.mark.parametrize(
    'flag,endpoint,sends_fields',
    [
        (True, 'https://proxy.example.com/v1', True),
        (False, 'openai', False),
        (None, 'openai', True),
        (None, 'https://proxy.example.com/v1', False),
    ],
    ids=['on-elsewhere', 'off-on-openai', 'unset-on-openai', 'unset-elsewhere'],
)
async def test_compaction_profile_flag_overrides_the_host(
    allow_model_requests: None, flag: bool | None, endpoint: str, sends_fields: bool
):
    """Not a VCR test: it pins which fields are omitted, and no endpoint but OpenAI's can be recorded."""
    profile = OpenAIModelProfile(openai_responses_compact_supports_conversation_fields=flag)

    body = await _compaction_body(settings=_settings(), endpoint=endpoint, profile=profile)

    fields = {'tools', 'reasoning', 'text', 'parallel_tool_calls'} if sends_fields else set[str]()
    assert body.keys() == {'model', 'input', *fields}


@pytest.mark.parametrize(
    'settings,params',
    [
        ({'tool_choice': 'required'}, ModelRequestParameters()),
        ({'tool_choice': ['missing']}, None),
        ({'tool_choice': ['lookup', 'missing']}, None),
        ({'tool_choice': 'none'}, None),
        ({'tool_choice': ToolOrOutput(function_tools=['lookup'])}, None),
        (
            {},
            ModelRequestParameters(function_tools=[_LOOKUP], native_tools=[ToolSearchTool(strategy='bm25')]),
        ),
        ({'openai_reasoning_deadline': '24h'}, None),
        ({'openai_reasoning_deadline': '24h', 'openai_send_reasoning_ids': False}, None),
        ({'extra_body': {'text': {'format': {'type': 'json_object'}}}}, None),
        ({'extra_body': _ListKeys(tools=[])}, None),
    ],
    ids=[
        'required-without-tools',
        'unknown-tool',
        'partly-unknown-tools',
        'no-tools-allowed',
        'tool-or-output',
        'bm25-tool-search',
        'deadline-with-effort',
        'deadline-without-reasoning-ids',
        'extra-body',
        'extra-body-with-a-keys-list',
    ],
)
async def test_compaction_is_unchanged_for_a_tool_setting(
    allow_model_requests: None, settings: OpenAIResponsesModelSettings, params: ModelRequestParameters | None
):
    """Not a VCR test: several of these configurations are ones the conversation's own request refuses."""
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        body = await _compaction_body(settings=_settings(settings), params=params)

    assert body == {'model': 'gpt-6.1-sol', 'input': _HISTORY_INPUT}
    assert [str(warning.message) for warning in caught if 'tool' in str(warning.message)] == []


@pytest.mark.parametrize('output_mode', ['native', 'prompted'])
async def test_compaction_is_unchanged_for_a_structured_output_format(
    allow_model_requests: None, output_mode: Literal['native', 'prompted']
):
    """Not a VCR test: the endpoint isn't known to accept `text.format`, and no request with it is recorded."""
    params = ModelRequestParameters(
        function_tools=[_LOOKUP],
        output_mode=output_mode,
        output_object=OutputObjectDefinition(json_schema={'type': 'object', 'properties': {}}),
    )

    body = await _compaction_body(settings=_settings(), params=params)

    assert body.keys() <= {'model', 'input', 'instructions'}


@pytest.mark.parametrize(
    'params,settings,profile',
    [
        (None, OpenAIResponsesModelSettings(extra_body={'metadata': {'source': 'test'}}), None),
        (
            ModelRequestParameters(
                function_tools=[_LOOKUP],
                output_mode='prompted',
                output_object=OutputObjectDefinition(json_schema={'type': 'object', 'properties': {}}),
            ),
            None,
            OpenAIModelProfile(
                supports_json_object_output=False, openai_responses_compact_supports_conversation_fields=True
            ),
        ),
    ],
    ids=['unrelated-extra-body', 'prompted-output-without-json-object'],
)
async def test_compaction_keeps_the_conversation_fields(
    allow_model_requests: None,
    params: ModelRequestParameters | None,
    settings: OpenAIResponsesModelSettings | None,
    profile: OpenAIModelProfile | None,
):
    """Not a VCR test: it pins which fields go with settings close to ones that leave them out."""
    body = await _compaction_body(settings=_settings(settings), params=params, profile=profile)

    assert {'tools', 'reasoning', 'text', 'parallel_tool_calls'} <= body.keys()


async def test_compaction_of_computer_output_without_the_computer_tool_sends_only_that_tool(
    allow_model_requests: None,
):
    """Not a VCR test: it pins the body of a run that stopped declaring the computer tool."""
    messages: list[ModelMessage] = [
        ModelRequest.user_text_prompt('Look'),
        ModelResponse(
            parts=[
                ToolCallPart(
                    'computer',
                    {'actions': [{'type': 'screenshot'}]},
                    tool_call_id='call_1',
                    provider_name='openai',
                    provider_details={
                        'computer_call': {
                            'type': 'computer_call',
                            'id': 'cu_1',
                            'call_id': 'call_1',
                            'status': 'completed',
                        }
                    },
                    tool_kind=COMPUTER_KIND.id,
                )
            ],
            provider_name='openai',
            provider_response_id='resp_1',
        ),
        ModelRequest(
            parts=[ToolReturnPart('computer', [FAKE_SCREENSHOT], tool_call_id='call_1', tool_kind=COMPUTER_KIND.id)]
        ),
    ]

    # The server holds the call, so its output goes as a `computer_call_output`, whatever tool is declared.
    body = await _compaction_body(
        'gpt-5.5',
        settings=_settings(OpenAIResponsesModelSettings(openai_previous_response_id='auto')),
        messages=with_history_digests(messages),
    )

    assert any(isinstance(item, dict) and item.get('type') == 'computer_call_output' for item in _items(body))
    assert body.keys() == {'model', 'input', 'previous_response_id', 'tools'}
    assert body['tools'] == [{'type': 'computer'}]


def _items(body: dict[str, JsonValue]) -> list[JsonValue]:
    items = body['input']
    assert isinstance(items, list)
    return items


@pytest.mark.parametrize('tool_choice', [None, ['lookup']], ids=['auto', 'named'])
@pytest.mark.parametrize('model_name', ['gpt-5.4-mini', 'gpt-5.6-sol'])
async def test_compaction_declares_a_revealed_tool_once(
    allow_model_requests: None, model_name: str, tool_choice: list[str] | None
):
    """Not a VCR test: it counts declarations across `tools` and the history."""
    settings = (
        OpenAIResponsesModelSettings()
        if tool_choice is None
        else _settings(OpenAIResponsesModelSettings(tool_choice=tool_choice))
    )

    body = await _compaction_body(
        model_name,
        settings=settings,
        params=ModelRequestParameters(
            function_tools=[replace(_LOOKUP, defer_loading=True), _OTHER], revealed_tool_names={'lookup'}
        ),
        messages=[ModelRequest(parts=[ToolAvailabilityDeltaPart(tools_added=['lookup'])]), *_HISTORY],
        profile=OpenAIModelProfile(openai_responses_compact_supports_conversation_fields=True),
    )

    # A named `tool_choice` leaves the conversation's fields out.
    assert ('tools' in body) is (tool_choice is None)
    declared = _names(body.get('tools', []))
    for item in _items(body):
        if isinstance(item, dict) and item.get('type') == 'additional_tools':
            declared += _names(item['tools'])
    assert declared.count('lookup') == 1


async def test_compaction_never_sends_the_opening_effort_after_a_change(allow_model_requests: None):
    """Not a VCR test: it pins the effort of a body whose history changed it mid-conversation."""
    messages: list[ModelMessage] = [
        ModelRequest(
            parts=[ModelSettingsDeltaPart(settings={'thinking': 'low'}, top_level=True), UserPromptPart('Hello')]
        ),
        ModelResponse(parts=[TextPart('Hi')]),
        ModelRequest(parts=[ModelSettingsDeltaPart(settings={'thinking': 'high'}), UserPromptPart('Think harder')]),
        ModelResponse(parts=[TextPart('Done')]),
    ]

    body = await _compaction_body(settings=OpenAIResponsesModelSettings(thinking='high'), messages=messages)

    reasoning = body['reasoning']
    assert isinstance(reasoning, dict)
    assert reasoning['effort'] == 'high'
    assert not any(isinstance(item, dict) and item.get('type') == 'configuration_update' for item in _items(body))


@pytest.mark.parametrize(
    'settings',
    [
        {'cache': {'messages': False, 'retention': '12h'}},
        {'cache': {'retention': '12h'}},
        {'openai_cache_instructions': True, 'openai_prompt_cache_options': {'mode': 'explicit', 'ttl': '30m'}},
        {'openai_service_tier': 'priority', 'openai_prompt_cache_key': 'conversation-1'},
    ],
    ids=['prefix-only', 'whole-12h', 'explicit-with-instructions', 'tier-and-key'],
)
async def test_compaction_sends_no_cache_option_or_service_tier(
    allow_model_requests: None, settings: OpenAIResponsesModelSettings
):
    """Not a VCR test: it pins omitted fields."""
    body = await _compaction_body(settings=settings)

    assert body.keys().isdisjoint(
        {'prompt_cache_options', 'prompt_cache_retention', 'prompt_cache_key', 'service_tier', 'tool_choice'}
    )


@pytest.mark.parametrize(
    'settings,params',
    [
        (None, ModelRequestParameters(function_tools=[_LOOKUP], native_tools=[WebSearchTool()])),
        (None, ModelRequestParameters(function_tools=[_LOOKUP], native_tools=[ToolSearchTool()])),
        (
            None,
            ModelRequestParameters(
                function_tools=[_LOOKUP], native_tools=[MCPServerTool(id='docs', url='https://example.com/mcp')]
            ),
        ),
        (None, ModelRequestParameters(function_tools=[_LOOKUP], allow_image_output=True)),
        ({'openai_native_tools': [{'type': 'web_search'}]}, None),
        (None, ModelRequestParameters(function_tools=[replace(_LOOKUP, tool_kind='tool-search')])),
    ],
    ids=['web-search', 'tool-search', 'mcp-server', 'image-output', 'native-tools-setting', 'local-tool-search'],
)
async def test_compaction_is_unchanged_with_a_tool_that_is_not_a_function(
    allow_model_requests: None, settings: OpenAIResponsesModelSettings | None, params: ModelRequestParameters | None
):
    """Not a VCR test: the endpoint isn't known to accept these tools, so there is nothing to record."""
    body = await _compaction_body(settings=_settings(settings), params=params)

    assert body == {'model': 'gpt-6.1-sol', 'input': _HISTORY_INPUT}


@pytest.mark.skipif(not mcp_imports_successful(), reason='mcp not installed')
async def test_compaction_repeats_the_tools_of_an_mcp_toolset(allow_model_requests: None):
    """Not a VCR test: it checks the fields sent for the definitions `MCPToolset` really produces."""
    server = FastMCP()

    @server.tool()
    def ping() -> str:
        return 'pong'

    test_model = TestModel(call_tools=[])
    await Agent(test_model, toolsets=[MCPToolset(server)]).run('Hello')
    params = test_model.last_model_request_parameters
    assert params is not None and [tool.name for tool in params.function_tools] == ['ping']

    body = await _compaction_body(settings=_settings(), params=params)

    assert body == {
        'model': 'gpt-6.1-sol',
        'input': _HISTORY_INPUT,
        'tools': [
            {
                'type': 'function',
                'name': 'ping',
                'description': None,
                'parameters': {'type': 'object', 'properties': {}, 'additionalProperties': False},
                'strict': False,
            }
        ],
        'reasoning': {'effort': 'low', 'context': 'all_turns'},
        'text': {'verbosity': 'low'},
        'parallel_tool_calls': False,
    }


@pytest.mark.parametrize(
    'messages',
    [
        [
            ModelRequest(parts=[ToolAvailabilityDeltaPart(tools_added=['lookup'])]),
            ModelResponse(
                parts=[CompactionPart(content='Said hello.', provider_name='anthropic')], provider_name='anthropic'
            ),
            *_HISTORY,
        ],
        _HISTORY,
    ],
    ids=['before-a-foreign-compaction', 'in-the-kept-turn'],
)
async def test_compaction_does_not_redeclare_a_revealed_tool(allow_model_requests: None, messages: list[ModelMessage]):
    """Not a VCR test: it pins the fields omitted for a history shape."""
    body = await _compaction_body(
        'gpt-5.4-mini',
        profile={'openai_responses_compact_supports_conversation_fields': True},
        settings=_settings(),
        params=ModelRequestParameters(
            function_tools=[replace(_LOOKUP, defer_loading=True)], revealed_tool_names={'lookup'}
        ),
        messages=messages,
    )

    assert body.keys() == {'model', 'input'}


async def test_compaction_with_a_focus_is_unchanged(allow_model_requests: None):
    """Not a VCR test: it pins the omitted fields."""
    body = await _compaction_body(settings=_settings(), focus='Keep the room number.')

    assert body == {'model': 'gpt-6.1-sol', 'input': _HISTORY_INPUT, 'instructions': 'Keep the room number.'}


def _deep_tool() -> dict[str, object]:
    parameters: dict[str, object] = {}
    inner = parameters
    for _ in range(100_000):
        child: dict[str, object] = {}
        inner['x'] = child
        inner = child
    return {'type': 'function', 'name': 'deep', 'parameters': parameters}


@pytest.mark.parametrize(
    'settings,params',
    [
        ({'openai_native_tools': None}, None),
        ({'openai_native_tools': [{'name': 'untyped'}]}, None),
        (
            None,
            ModelRequestParameters(
                function_tools=[replace(_LOOKUP, parameters_json_schema={'type': 'object', 'default': object()})]
            ),
        ),
        ({'openai_native_tools': [_deep_tool()]}, None),
    ],
    ids=['native-tools-none', 'native-tool-without-type', 'unserializable-schema', 'deeply-nested-tool'],
)
async def test_compaction_tolerates_values_it_never_sent(
    allow_model_requests: None, settings: OpenAIResponsesModelSettings | None, params: ModelRequestParameters | None
):
    """Not a VCR test: no request can be recorded for a value of the wrong type."""
    body = await _compaction_body(settings=_settings(settings), params=params)

    assert body == {'model': 'gpt-6.1-sol', 'input': _HISTORY_INPUT}


async def test_compaction_of_a_non_reasoning_model_sends_no_reasoning_or_text(allow_model_requests: None):
    """Not a VCR test: it pins the omitted fields."""
    body = await _compaction_body(
        'gpt-4.1',
        settings=OpenAIResponsesModelSettings(thinking='low'),
        profile={'openai_responses_compact_supports_conversation_fields': True},
    )

    assert body.keys() == {'model', 'input', 'tools'}


async def test_compaction_in_an_agent_run_repeats_the_request_fields(allow_model_requests: None):
    """Not a VCR test: it compares the two bodies of one run, which cassette matching doesn't."""
    bodies: dict[str, dict[str, JsonValue]] = {}

    def handle(request: httpx2.Request) -> httpx2.Response:
        kind = request.url.path.rsplit('/', 1)[-1]
        bodies[kind] = json.loads(request.content)
        message: dict[str, object] = {
            'id': 'msg_1',
            'type': 'message',
            'role': 'assistant',
            'status': 'completed',
            'content': [{'type': 'output_text', 'text': 'Yes.', 'annotations': []}],
        }
        item: dict[str, object] = {'type': 'compaction', 'id': 'cmp_1', 'encrypted_content': 'x'}
        return httpx2.Response(
            200,
            json={
                'id': 'resp_1',
                'object': 'response.compaction' if kind == 'compact' else 'response',
                'created_at': 0,
                'model': 'gpt-6.1-sol',
                'status': 'completed',
                'output': [item if kind == 'compact' else message],
                'parallel_tool_calls': True,
                'tool_choice': 'auto',
                'tools': [],
                'usage': {
                    'input_tokens': 1,
                    'output_tokens': 1,
                    'total_tokens': 2,
                    'input_tokens_details': {'cached_tokens': 0, 'cache_write_tokens': 0},
                    'output_tokens_details': {'reasoning_tokens': 0},
                },
            },
        )

    client = AsyncOpenAI(api_key='test', http_client=httpx2.AsyncClient(transport=httpx2.MockTransport(handle)))
    agent = Agent(
        OpenAIResponsesModel('gpt-6.1-sol', provider=OpenAIProvider(openai_client=client)),
        capabilities=[NativeCompaction()],
        model_settings=_settings(),
    )

    @agent.tool_plain
    def room_rate(room: int) -> int:
        return 100  # pragma: no cover

    await agent.run('And parking?', message_history=_HISTORY, compact=True)

    fields = ('tools', 'reasoning', 'text', 'parallel_tool_calls')
    assert {name: bodies['compact'].get(name) for name in fields} == {
        name: bodies['responses'][name] for name in fields
    }


@pytest.mark.parametrize(
    'model_name,sends_fields',
    [
        ('gpt-6.1-sol', True),
        ('gpt-6.1-sol-2026-12-01', True),
        ('gpt-6.1', False),
        ('gpt-6.1-sol-pro', False),
        ('gpt-6.2-sol', False),
        ('gpt-5.4-mini', False),
    ],
)
async def test_compaction_sends_the_fields_by_default_for_one_model(
    allow_model_requests: None, model_name: str, sends_fields: bool
):
    """Not a VCR test: it pins which models get the fields."""
    body = await _compaction_body(model_name, settings=_settings())

    fields = {'tools', 'reasoning', 'text', 'parallel_tool_calls'} if sends_fields else set[str]()
    assert body.keys() == {'model', 'input', *fields}


async def test_compaction_does_not_declare_a_tool_the_history_has_not_added(allow_model_requests: None):
    """Not a VCR test: it pins the fields omitted while a tool is joining the run."""
    params = ModelRequestParameters(function_tools=[_LOOKUP, _OTHER], introduced_tool_names={'other'})

    body = await _compaction_body(settings=_settings(), params=params)

    assert body == {'model': 'gpt-6.1-sol', 'input': _HISTORY_INPUT}


@pytest.mark.parametrize(
    'settings,native_tool,description',
    [
        (None, None, 'bad \ud800'),
        ({'openai_text_verbosity': '\ud800'}, None, None),
        ({'thinking': 'bogus'}, None, None),
        (None, WebSearchTool(user_location={'type': 'approximate', 'city': 'Bogota'}), None),  # pyright: ignore[reportArgumentType]
        (None, FileSearchTool(file_store_ids=None), None),  # pyright: ignore[reportArgumentType]
        (None, MCPServerTool(id='docs', url=None), None),  # pyright: ignore[reportArgumentType]
    ],
    ids=[
        'surrogate-description',
        'surrogate-verbosity',
        'unknown-thinking',
        'web-search-location',
        'file-search-ids',
        'mcp-server-url',
    ],
)
async def test_compact_history_does_not_raise_on_values_it_never_sent(
    allow_model_requests: None,
    settings: OpenAIResponsesModelSettings | None,
    native_tool: WebSearchTool | FileSearchTool | MCPServerTool | None,
    description: str | None,
):
    """Not a VCR test: no request can be recorded for a value that can't be sent."""
    bodies: list[dict[str, JsonValue]] = []

    def handle(request: httpx2.Request) -> httpx2.Response:
        bodies.append(json.loads(request.content))
        return httpx2.Response(
            200,
            json={
                'id': 'resp_compact',
                'object': 'response.compaction',
                'created_at': 0,
                'output': [{'type': 'compaction', 'id': 'cmp_1', 'encrypted_content': 'x'}],
                'usage': {
                    'input_tokens': 1,
                    'output_tokens': 1,
                    'total_tokens': 2,
                    'input_tokens_details': {'cached_tokens': 0, 'cache_write_tokens': 0},
                    'output_tokens_details': {'reasoning_tokens': 0},
                },
            },
        )

    client = AsyncOpenAI(api_key='test', http_client=httpx2.AsyncClient(transport=httpx2.MockTransport(handle)))
    agent = Agent(
        OpenAIResponsesModel('gpt-6.1-sol', provider=OpenAIProvider(openai_client=client)),
        capabilities=[NativeCompaction(), *([] if native_tool is None else [NativeTool(native_tool)])],
        model_settings=settings,
    )

    @agent.tool_plain(description=description)
    def lookup() -> str:
        return 'x'  # pragma: no cover

    await agent.compact_history(_HISTORY)

    (body,) = bodies
    assert body.keys() == {'model', 'input'}


@pytest.mark.vcr
async def test_compaction_after_a_run_against_the_api(
    allow_model_requests: None, openai_api_key: str, request_capture: RequestCapture
):
    model = OpenAIResponsesModel(
        'gpt-6.1-sol', provider=OpenAIProvider(api_key=openai_api_key, http_client=request_capture.client)
    )
    agent = Agent(
        model,
        # Over the 1,024 input tokens the API needs before it caches a prefix.
        instructions='You are the concierge of a hotel. Answer in one short sentence.\n'
        + '\n'.join(f'Room {room} is cleaned at {room % 12 + 1} and seats {room % 3 + 2}.' for room in range(100, 300)),
        capabilities=[NativeCompaction()],
        model_settings=OpenAIResponsesModelSettings(
            thinking='low', openai_text_verbosity='low', parallel_tool_calls=False
        ),
    )

    @agent.tool_plain
    def room_rate(room: int) -> int:
        """The nightly rate of a room."""
        return 100  # pragma: no cover

    result = await agent.run('Is breakfast included?')
    compacted = await agent.compact_history(result.all_messages())

    (run,) = request_capture.bodies('/responses')
    (compaction,) = request_capture.bodies('/responses/compact')
    fields = ('tools', 'reasoning', 'text', 'parallel_tool_calls')
    assert {name: compaction.get(name) for name in fields} == {name: run[name] for name in fields}
    assert compacted.usage.cache_read_tokens == 2668
