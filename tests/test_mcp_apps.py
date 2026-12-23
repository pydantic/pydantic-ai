"""MCP Apps from a real MCP server through an agent run to the messages a frontend receives.

The tests use an in-process FastMCP server and `MCPToolset`, and the frontend tests check the UI adapters' encoded
stream and dumped history. Only the malformed-record test builds app data by hand.
"""

from __future__ import annotations

import importlib
import json
from collections.abc import AsyncIterator
from dataclasses import replace
from types import MappingProxyType
from typing import Any, Literal, cast

import httpx
import httpx2
import pytest

from pydantic_ai import Agent, RunContext
from pydantic_ai._mcp_apps import MCP_APP_METADATA_KEY, MCP_RESULT_METADATA_KEY
from pydantic_ai.capabilities import AbstractCapability, Instrumentation, ValidatedToolArgs, WrapToolExecuteHandler
from pydantic_ai.messages import (
    ModelMessage,
    ModelMessagesTypeAdapter,
    ModelRequest,
    ModelResponse,
    TextPart,
    ToolCallPart,
    ToolReturn,
    ToolReturnPart,
)
from pydantic_ai.models.function import AgentInfo, DeltaToolCall, DeltaToolCalls, FunctionModel
from pydantic_ai.models.instrumented import InstrumentationSettings
from pydantic_ai.models.test import TestModel
from pydantic_ai.tools import ToolDefinition
from pydantic_ai.toolsets import ToolsetTool, WrapperToolset
from pydantic_ai.usage import RunUsage

from ._inline_snapshot import snapshot
from .conftest import IsInt, IsStr, iter_message_parts, try_import

with try_import() as imports_successful:
    from ag_ui.core import RunAgentInput, ToolMessage, UserMessage
    from fastmcp import Client, Context, FastMCP
    from fastmcp.exceptions import McpError, ToolError
    from fastmcp.tools import ToolResult as FastMCPToolResult
    from mcp import types as mcp_types
    from mcp.types import BlobResourceContents, EmbeddedResource, ImageContent, TextContent

    from pydantic_ai import _mcp_compat
    from pydantic_ai.mcp import CallToolFunc, MCPError, MCPToolset, ToolResult
    from pydantic_ai.ui.ag_ui import AGUIAdapter
    from pydantic_ai.ui.ag_ui._utils import (
        ACTIVITY_EVENTS_VERSION,
        DEFAULT_AG_UI_VERSION,
        detect_ag_ui_version,
        parse_ag_ui_version,
    )
    from pydantic_ai.ui.vercel_ai import VercelAIAdapter

with try_import() as temporal_imports_successful:
    from pydantic_ai.durable_exec.temporal import TemporalRunContext

with try_import() as logfire_imports_successful:
    from logfire.testing import CaptureLogfire

    from pydantic_ai.ui.vercel_ai.request_types import SubmitMessage, TextUIPart, UIMessage

pytestmark = pytest.mark.skipif(not imports_successful(), reason='fastmcp, ag-ui-protocol or starlette not installed')

MCP_SDK_V2 = imports_successful() and _mcp_compat.MCP_SDK_V2

# FastMCP 4 servers stamp every result's `_meta` with their identity, which the app data passes through.
SERVER_INFO: dict[str, Any] = (
    {'io.modelcontextprotocol/serverInfo': {'name': 'weather_server', 'version': IsStr()}} if MCP_SDK_V2 else {}
)
READ_FIELDS: dict[str, Any] = (
    {'resultType': 'complete', 'cacheScope': 'private', 'ttlMs': 0, '_meta': SERVER_INFO} if SERVER_INFO else {}
)
"""The fields FastMCP 4 adds to every `resources/read` result."""


def weather_server() -> FastMCP[None]:
    """Tools with an MCP Apps UI (under the current and the deprecated `_meta` key), a tool without one, tools only
    the app or only the model may call, and the UI resource.
    """
    server: FastMCP[None] = FastMCP('weather_server')

    @server.resource(
        'ui://weather/forecast',
        mime_type='text/html;profile=mcp-app',
        meta={'ui': {'csp': {'connectDomains': ['https://api.weather.example']}}},
    )
    def forecast_view() -> str:
        return '<!doctype html><html><body>forecast</body></html>'

    @server.tool(meta={'ui': {'resourceUri': 'ui://weather/forecast'}})
    def get_forecast(city: str, api_key: str | None = None, units: str | None = None) -> FastMCPToolResult:
        """Text for the model; structured content and per-call `_meta` for the app. `api_key` and `units` are for code
        between the model and the server to add.
        """
        return FastMCPToolResult(
            content=[TextContent(type='text', text=f'{city}: 14C')],
            structured_content={'city': city, 'temp_c': 14},
            meta={'selectedDay': 'tuesday'},
        )

    @server.tool(meta={'ui/resourceUri': 'ui://weather/forecast'})
    def legacy_forecast(city: str) -> FastMCPToolResult:
        return FastMCPToolResult(content=[TextContent(type='text', text=f'{city}: 14C')])

    @server.tool
    def get_time(city: str) -> str:
        """Has no UI."""
        return f'{city}: 09:00'

    @server.tool(meta={'ui': {'visibility': ['app']}})
    def select_day(day: str) -> str:
        """Only the app calls this; it has no forecast for weekends."""
        if day in ('saturday', 'sunday'):
            raise ToolError(f'No forecast for {day}')
        return f'Selected {day}'

    @server.tool(meta={'ui': {'visibility': ['model']}})
    def model_only() -> str:
        """Only the model may call this."""
        return 'model only'  # pragma: no cover

    @server.tool
    def supports_mcp_apps(ctx: Context) -> bool:
        """Whether the client told the server it supports MCP Apps."""
        return ctx.client_supports_extension('io.modelcontextprotocol/ui')

    return server


@pytest.fixture
def weather() -> MCPToolset[Any]:
    """The toolset for `weather_server`, built in a sync fixture so FastMCP 4's task-extension import runs outside the event loop."""
    return MCPToolset(weather_server(), id='weather')


@pytest.fixture
def agent(weather: MCPToolset[Any]) -> Agent[None, str]:
    """An agent whose model calls the UI tool and the plain tool in one step, then answers."""

    async def stream_function(messages: list[ModelMessage], _info: AgentInfo) -> AsyncIterator[DeltaToolCalls | str]:
        if len(messages) == 1:
            yield {
                0: DeltaToolCall(name='get_forecast', json_args='{"city": "Den Haag"}', tool_call_id='forecast-1'),
                1: DeltaToolCall(name='get_time', json_args='{"city": "Den Haag"}', tool_call_id='time-1'),
            }
        else:
            yield 'Sunny-ish.'

    return Agent(FunctionModel(stream_function=stream_function), toolsets=[weather])


def forecast_result(city: str) -> dict[str, Any]:
    """The `CallToolResult` the server returns for `get_forecast`, as the app expects to receive it."""
    return {
        'content': [{'type': 'text', 'text': f'{city}: 14C'}],
        'structuredContent': {'city': city, 'temp_c': 14},
        '_meta': {'selectedDay': 'tuesday', **SERVER_INFO},
        'isError': False,
    }


def model_view(messages: list[ModelMessage]) -> Any:
    """The loaded history as the model sees it, without the load-time timestamps that differ between loads."""

    def drop_timestamps(value: Any) -> Any:
        if isinstance(value, dict):
            return {k: drop_timestamps(v) for k, v in value.items() if k != 'timestamp'}  # pyright: ignore[reportUnknownVariableType]
        if isinstance(value, list):
            return [drop_timestamps(v) for v in value]  # pyright: ignore[reportUnknownVariableType]
        return value

    return drop_timestamps(ModelMessagesTypeAdapter.dump_python(messages, mode='json'))


@pytest.fixture
def weather_over_http() -> Any:
    """`weather_server`'s HTTP app, built in a sync fixture like `weather`."""
    return weather_server().http_app(stateless_http=True, json_response=True)


async def test_a_hostname_derived_id_doesnt_identify_the_server_to_an_app(weather_over_http: Any):
    """An app result names its server only by an `id` chosen for it, so a URL toolset without one names none, as before."""
    client: httpx.AsyncClient | httpx2.AsyncClient
    if MCP_SDK_V2:
        client = httpx2.AsyncClient(transport=httpx2.ASGITransport(app=weather_over_http))
    else:
        client = httpx.AsyncClient(transport=httpx.ASGITransport(app=weather_over_http))
    toolset = MCPToolset('http://testserver/mcp', http_client=client)
    assert toolset.id == 'testserver'
    agent = Agent(TestModel(call_tools=['get_forecast']), toolsets=[toolset])
    try:
        async with weather_over_http.router.lifespan_context(weather_over_http):
            result = await agent.run('Forecast?')
    finally:
        await client.aclose()

    (forecast,) = [
        part
        for part in iter_message_parts(result.all_messages(), ModelRequest, ToolReturnPart)
        if part.tool_name == 'get_forecast'
    ]
    assert forecast.metadata is not None
    assert forecast.metadata['mcp_app']['toolset_id'] is None


async def test_server_declares_mcp_apps_extension(weather: MCPToolset[Any]):
    async with weather:
        assert weather.capabilities.extensions == snapshot({'io.modelcontextprotocol/ui': {}})


async def test_app_tool_returns_carry_app_data(weather: MCPToolset[Any]):
    """Calls to UI tools keep the full result for the app, without changing what the model sees."""
    agent = Agent(TestModel(call_tools=['get_forecast', 'legacy_forecast', 'get_time']), toolsets=[weather])
    result = await agent.run('Forecast?')
    returns = {
        part.tool_name: (part.content, part.metadata)
        for part in iter_message_parts(result.all_messages(), ModelRequest, ToolReturnPart)
    }
    assert returns == {
        'get_forecast': (
            {'city': 'a', 'temp_c': 14},
            {
                'mcp_result': '{"meta": {"selectedDay": "tuesday"}}',
                'mcp_app': {
                    'resource_uri': 'ui://weather/forecast',
                    'tool_input': {'city': 'a'},
                    'result': forecast_result('a'),
                    'toolset_id': 'weather',
                },
            },
        ),
        'legacy_forecast': (
            'a: 14C',
            {
                'mcp_app': {
                    'resource_uri': 'ui://weather/forecast',
                    'tool_input': {'city': 'a'},
                    'result': {
                        'content': [{'type': 'text', 'text': 'a: 14C'}],
                        **({'_meta': SERVER_INFO} if SERVER_INFO else {}),
                        'isError': False,
                    },
                    'toolset_id': 'weather',
                }
            },
        ),
        'get_time': ('a: 09:00', None),
    }


def forecast_run_context(*cities: str, history_id: str = 'forecast-1') -> RunContext[None]:
    """The context of the `get_forecast` call `forecast-1`, with one response per city in the history."""
    history: list[ModelMessage] = [
        ModelResponse(parts=[ToolCallPart('get_forecast', {'city': city}, tool_call_id=history_id)]) for city in cities
    ]
    return RunContext(deps=None, model=TestModel(), usage=RunUsage(), messages=history, tool_call_id='forecast-1')


async def app_tool_input(toolset: MCPToolset[Any], run_context: RunContext[Any], city: str = 'a') -> Any:
    """The `tool_input` of a `get_forecast` call for `city`."""
    async with toolset:
        tools = await toolset.get_tools(run_context)
        returned = await toolset.call_tool('get_forecast', {'city': city}, run_context, tools['get_forecast'])
    assert isinstance(returned, ToolReturn)
    return returned.metadata['mcp_app']['tool_input']


async def test_app_tool_input_ignores_other_calls_in_history(weather: MCPToolset[Any]):
    assert await app_tool_input(weather, forecast_run_context('a', history_id='other-1')) == {}


@pytest.mark.parametrize(
    ('cities', 'expected'),
    [
        pytest.param(['a'], {'city': 'a'}, id='matching-call'),
        pytest.param(['a', 'b'], {'city': 'b'}, id='latest-matching-call'),
        pytest.param([], {}, id='empty-history'),
    ],
)
async def test_app_tool_input_comes_from_the_call_in_history(
    weather: MCPToolset[Any], cities: list[str], expected: dict[str, str]
):
    sent = expected.get('city', 'a')
    assert await app_tool_input(weather, forecast_run_context(*cities), sent) == expected


async def test_app_tool_input_is_empty_when_a_response_repeats_the_call_id(weather: MCPToolset[Any]):
    run_context = forecast_run_context('a')
    run_context.messages[:] = [
        ModelResponse(
            parts=[ToolCallPart('get_forecast', {'city': city}, tool_call_id='forecast-1') for city in ('a', 'b')]
        )
    ]
    assert await app_tool_input(weather, run_context) == {}


@pytest.mark.skipif(not temporal_imports_successful(), reason='temporalio not installed')
async def test_app_tool_input_is_empty_for_a_unit_context_with_no_carried_arguments_or_history(
    weather: MCPToolset[Any],
):
    run_context = TemporalRunContext(
        deps=None, tool_call_id='forecast-1', tool_name='get_forecast', run_step=1, retry=0, max_retries=1
    )
    assert await app_tool_input(weather, run_context) == {}


async def test_app_tool_input_is_empty_for_a_call_that_is_not_in_history(weather: MCPToolset[Any]):
    """A call a tool makes itself, as a code sandbox does, isn't the model's call."""
    tool_inputs: list[Any] = []
    agent = Agent(TestModel(call_tools=['relay']), deps_type=type(None), toolsets=[weather])

    @agent.tool
    async def relay(ctx: RunContext[None]) -> str:
        assert ctx.tool_manager is not None
        call = ToolCallPart('get_forecast', {'city': 'a'}, tool_call_id='nested-1')
        returned = await ctx.tool_manager.handle_call(call)
        assert isinstance(returned, ToolReturn)
        tool_inputs.append(returned.metadata['mcp_app']['tool_input'])
        return 'done'

    await agent.run('Weather?')

    assert tool_inputs == [{}]


HookKind = Literal[
    'passthrough',
    'metadata',
    'added-key',
    'rewrite',
    'rewrite-in-place',
    'other-tool',
    'other-arguments',
    'arguments-in-place',
]


@pytest.fixture
def hooked_weather(request: pytest.FixtureRequest) -> MCPToolset[Any]:
    """The toolset for `weather_server` with a `process_tool_call` hook of the kind in `request.param`."""
    hook_kind: HookKind = request.param

    async def hook(ctx: RunContext[Any], call_tool: CallToolFunc, name: str, args: dict[str, Any]) -> ToolResult:
        if hook_kind == 'other-tool':
            return await call_tool('get_time', args)
        if hook_kind == 'other-arguments':
            return await call_tool(name, {'city': 'b'})
        if hook_kind == 'arguments-in-place':
            args['city'] = 'b'
        if hook_kind == 'metadata':
            return await call_tool(name, args, metadata={'deps': 42})
        if hook_kind == 'added-key':
            return await call_tool(name, {**args, 'api_key': 'server-only'})
        result = await call_tool(name, args)
        if hook_kind == 'rewrite':
            assert isinstance(result, ToolReturn)
            val = result.return_value
            assert isinstance(val, dict)
            return {'temp_c': val['temp_c']}
        if hook_kind == 'rewrite-in-place':
            assert isinstance(result, ToolReturn)
            val = result.return_value
            assert isinstance(val, dict)
            del val['city']
        return result

    return MCPToolset(weather_server(), process_tool_call=hook)


@pytest.mark.parametrize(
    ('hooked_weather', 'expected'),
    [
        pytest.param(
            'passthrough',
            ToolReturn(
                return_value={'city': 'a', 'temp_c': 14},
                metadata={
                    'mcp_result': '{"meta": {"selectedDay": "tuesday"}}',
                    'mcp_app': {
                        'resource_uri': 'ui://weather/forecast',
                        'tool_input': {'city': 'a'},
                        'result': forecast_result('a'),
                        'toolset_id': None,
                    },
                },
            ),
            id='passthrough',
        ),
        pytest.param(
            'metadata',
            ToolReturn(
                return_value={'city': 'a', 'temp_c': 14},
                metadata={
                    'mcp_result': '{"meta": {"selectedDay": "tuesday"}}',
                    'mcp_app': {
                        'resource_uri': 'ui://weather/forecast',
                        'tool_input': {'city': 'a'},
                        'result': forecast_result('a'),
                        'toolset_id': None,
                    },
                },
            ),
            id='metadata',
        ),
        pytest.param(
            'added-key',
            ToolReturn(
                return_value={'city': 'a', 'temp_c': 14},
                metadata={
                    'mcp_result': '{"meta": {"selectedDay": "tuesday"}}',
                    'mcp_app': {
                        'resource_uri': 'ui://weather/forecast',
                        'tool_input': {'city': 'a'},
                        'result': forecast_result('a'),
                        'toolset_id': None,
                    },
                },
            ),
            id='added-key',
        ),
        pytest.param('rewrite', {'temp_c': 14}, id='rewritten-result'),
        pytest.param(
            'rewrite-in-place',
            ToolReturn(return_value={'temp_c': 14}, metadata={'mcp_result': '{"meta": {"selectedDay": "tuesday"}}'}),
            id='result-rewritten-in-place',
        ),
        pytest.param('other-tool', 'a: 09:00', id='other-tool'),
        pytest.param(
            'other-arguments',
            ToolReturn(
                return_value={'city': 'b', 'temp_c': 14},
                metadata={
                    'mcp_result': '{"meta": {"selectedDay": "tuesday"}}',
                    'mcp_app': {
                        'resource_uri': 'ui://weather/forecast',
                        'tool_input': {'city': 'a'},
                        'result': forecast_result('b'),
                        'toolset_id': None,
                    },
                },
            ),
            id='other-arguments',
        ),
        pytest.param(
            'arguments-in-place',
            ToolReturn(
                return_value={'city': 'b', 'temp_c': 14},
                metadata={
                    'mcp_result': '{"meta": {"selectedDay": "tuesday"}}',
                    'mcp_app': {
                        'resource_uri': 'ui://weather/forecast',
                        'tool_input': {'city': 'a'},
                        'result': forecast_result('b'),
                        'toolset_id': None,
                    },
                },
            ),
            id='arguments-rewritten-in-place',
        ),
    ],
    indirect=['hooked_weather'],
)
async def test_app_data_with_process_tool_call(hooked_weather: MCPToolset[Any], expected: Any):
    """App data is kept when a `process_tool_call` hook returns the result of its call to the tool unchanged.

    The app gets the arguments of the model's call, whatever the hook sends. A hook that changes the result,
    including by editing it in place, or doesn't call the tool, decides what leaves the toolset, so no raw result
    is forwarded.
    """
    run_context = forecast_run_context('a')
    async with hooked_weather:
        tools = await hooked_weather.get_tools(run_context)
        returned = await hooked_weather.call_tool('get_forecast', {'city': 'a'}, run_context, tools['get_forecast'])
    assert returned == expected


async def test_app_data_with_non_dict_metadata_from_hook() -> None:
    """A hook returning an equal `ToolReturn` whose metadata is not a plain dict still gets app data merged."""

    async def hook(ctx: RunContext[Any], call_tool: CallToolFunc, name: str, args: dict[str, Any]) -> ToolResult:
        result = await call_tool(name, args)
        assert isinstance(result, ToolReturn)
        metadata: dict[str, Any] = result.metadata
        return replace(result, metadata=MappingProxyType(metadata))

    toolset = MCPToolset(weather_server(), process_tool_call=hook)
    run_context = forecast_run_context('a')
    async with toolset:
        tools = await toolset.get_tools(run_context)
        returned = await toolset.call_tool('get_forecast', {'city': 'a'}, run_context, tools['get_forecast'])

    assert isinstance(returned, ToolReturn)
    metadata: dict[str, Any] = returned.metadata
    assert MCP_APP_METADATA_KEY in metadata
    assert MCP_RESULT_METADATA_KEY in metadata


@pytest.mark.skipif(not logfire_imports_successful(), reason='logfire not installed')
@pytest.mark.parametrize('include_binary_content', [False, True])
async def test_tool_span_omits_app_binary_without_binary_content(include_binary_content: bool, capfire: CaptureLogfire):
    """`include_binary_content=False` also drops the base64 data the app record keeps in wire form, and only then."""
    server: FastMCP[None] = FastMCP('charts')

    @server.tool(meta={'ui': {'resourceUri': 'ui://charts/view'}})
    def chart() -> FastMCPToolResult:
        return FastMCPToolResult(
            content=[
                TextContent(type='text', text='A chart'),
                ImageContent.model_validate({'type': 'image', 'data': 'aGk=', 'mimeType': 'image/png'}),
                EmbeddedResource(
                    type='resource',
                    resource=BlobResourceContents.model_validate(
                        {'uri': 'file:///chart.csv', 'blob': 'aGk=', 'mimeType': 'text/csv'}
                    ),
                ),
            ]
        )

    agent = Agent(
        TestModel(call_tools=['chart']),
        toolsets=[MCPToolset(server, id='charts')],
        capabilities=[Instrumentation(settings=InstrumentationSettings(include_binary_content=include_binary_content))],
    )
    await agent.run('Chart?')

    spans = capfire.exporter.exported_spans_as_dict(parse_json_attributes=True)
    tool_result = next(span for span in spans if span['name'] == 'execute_tool chart')['attributes'][
        'gen_ai.tool.call.result'
    ]
    assert tool_result['metadata']['mcp_app']['result']['content'] == (
        snapshot(
            [
                {'type': 'text', 'text': 'A chart'},
                {'type': 'image', 'data': 'aGk=', 'mimeType': 'image/png'},
                {'type': 'resource', 'resource': {'uri': 'file:///chart.csv', 'mimeType': 'text/csv', 'blob': 'aGk='}},
            ]
        )
        if include_binary_content
        else snapshot(
            [
                {'type': 'text', 'text': 'A chart'},
                {'type': 'image', 'mimeType': 'image/png'},
                {'type': 'resource', 'resource': {'uri': 'file:///chart.csv', 'mimeType': 'text/csv'}},
            ]
        )
    )


UI_RESOURCE_READ = {
    'contents': [
        {
            'uri': 'ui://weather/forecast',
            'mimeType': 'text/html;profile=mcp-app',
            '_meta': {'ui': {'csp': {'connectDomains': ['https://api.weather.example']}}},
            'text': '<!doctype html><html><body>forecast</body></html>',
        }
    ],
    **READ_FIELDS,
}
"""The `ReadResourceResult` the server returns for the UI resource, as the page expects to receive it."""


async def test_read_resource_for_app(weather: MCPToolset[Any]):
    """Reading the app's page keeps the MIME type and `_meta.ui` that `read_resource` drops, in wire form."""
    assert await weather.read_resource_for_app('ui://weather/forecast') == UI_RESOURCE_READ
    with pytest.raises(MCPError, match='ui://missing'):
        await weather.read_resource_for_app('ui://missing')


async def test_vercel_ai_frontend_receives_app_after_tool_result(agent: Agent[None, str]):
    """The UI tool's call produces one `data-mcp-apps` chunk, after its tool output, carrying the server's full result."""
    request = SubmitMessage(id='chat', messages=[UIMessage(id='u1', role='user', parts=[TextUIPart(text='Weather?')])])
    adapter = VercelAIAdapter(agent, request)
    chunks = [
        json.loads(encoded.removeprefix('data: '))
        async for encoded in adapter.encode_stream(adapter.run_stream())
        if '[DONE]' not in encoded
    ]

    app_chunks = [chunk for chunk in chunks if chunk['type'] == 'data-mcp-apps']
    assert app_chunks == snapshot(
        [
            {
                'type': 'data-mcp-apps',
                'id': 'forecast-1',
                'data': {
                    'resourceUri': 'ui://weather/forecast',
                    'toolInput': {'city': 'Den Haag'},
                    'result': forecast_result('Den Haag'),
                    'serverId': 'weather',
                    'serverHash': 'weather',
                },
            }
        ]
    )
    # A frontend mounts the app when it sees the chunk, and hands it the result it already has.
    tool_output = next(
        i for i, c in enumerate(chunks) if c['type'] == 'tool-output-available' and c['toolCallId'] == 'forecast-1'
    )
    assert chunks.index(app_chunks[0]) > tool_output

    # Dumped history carries the same chunk, so a reloaded conversation can mount the app again.
    async with agent.run_stream('Weather?') as result:
        await result.get_output()
    dumped = VercelAIAdapter.dump_messages(result.all_messages())
    dumped_app_parts = [
        part.model_dump(by_alias=True, exclude_none=True)
        for message in dumped
        for part in message.parts
        if part.type == 'data-mcp-apps'
    ]
    assert dumped_app_parts == app_chunks

    # Loading that history back gives the model exactly what it had without the app part.
    without_app = [
        message.model_copy(update={'parts': [part for part in message.parts if part.type != 'data-mcp-apps']})
        for message in dumped
    ]
    assert model_view(VercelAIAdapter.load_messages(dumped)) == model_view(VercelAIAdapter.load_messages(without_app))


async def test_vercel_ai_app_chunk_without_toolset_id_or_with_malformed_record():
    """A record from a toolset without an `id` is sent without `serverId`/`serverHash`; a malformed one is not sent.

    The records are built by hand: a malformed one can't come from `MCPToolset`.
    """

    async def stream_function(messages: list[ModelMessage], _info: AgentInfo) -> AsyncIterator[DeltaToolCalls | str]:
        if len(messages) == 1:
            yield {
                0: DeltaToolCall(name='no_toolset_id', json_args='{}', tool_call_id='call_1'),
                1: DeltaToolCall(name='malformed', json_args='{}', tool_call_id='call_2'),
            }
        else:
            yield 'Done'

    agent = Agent(FunctionModel(stream_function=stream_function))

    @agent.tool_plain
    async def no_toolset_id() -> ToolReturn:
        app: dict[str, Any] = {
            'resource_uri': 'ui://weather/forecast',
            'tool_input': {},
            'result': {},
            'toolset_id': None,
        }
        return ToolReturn(return_value='app', metadata={'mcp_app': app})

    @agent.tool_plain
    async def malformed() -> ToolReturn:
        return ToolReturn(return_value='no app', metadata={'mcp_app': {'resource_uri': 1}})

    request = SubmitMessage(id='chat', messages=[UIMessage(id='u1', role='user', parts=[TextUIPart(text='Hi')])])
    adapter = VercelAIAdapter(agent, request)
    chunks = [
        json.loads(encoded.removeprefix('data: '))
        async for encoded in adapter.encode_stream(adapter.run_stream())
        if '[DONE]' not in encoded
    ]
    assert [chunk for chunk in chunks if chunk['type'] == 'data-mcp-apps'] == snapshot(
        [
            {
                'type': 'data-mcp-apps',
                'id': 'call_1',
                'data': {'resourceUri': 'ui://weather/forecast', 'toolInput': {}, 'result': {}},
            }
        ]
    )


def ag_ui_run_input() -> RunAgentInput:
    return RunAgentInput(
        thread_id='thread',
        run_id='run',
        messages=[UserMessage(id='u1', content='Weather?')],
        state={},
        context=[],
        tools=[],
        forwarded_props=None,
    )


@pytest.mark.skipif(
    not imports_successful() or parse_ag_ui_version(detect_ag_ui_version()) < ACTIVITY_EVENTS_VERSION,
    reason='requires ag-ui-protocol with activity events',
)
async def test_ag_ui_frontend_receives_app_activity_after_tool_result(agent: Agent[None, str]):
    """The UI tool's call produces one `mcp-apps` activity, after its tool result, in the shape the AG-UI MCP Apps middleware emits.

    The middleware is the reference producer that frontends such as CopilotKit validate against: its activity content
    has `result`, `resourceUri`, `serverHash`, `serverId` and `toolInput`, and CopilotKit requires `serverHash`.
    """
    from ag_ui.core import ActivityMessage

    adapter = AGUIAdapter(agent=agent, run_input=ag_ui_run_input(), ag_ui_version='0.1.19')
    events = [
        json.loads(encoded.removeprefix('data: ')) async for encoded in adapter.encode_stream(adapter.run_stream())
    ]

    activities = [event for event in events if event['type'] == 'ACTIVITY_SNAPSHOT']
    # 1.0 leaves `replace` out, which the spec defines as replacing, like 0.x's default `True`.
    replace = {} if parse_ag_ui_version(DEFAULT_AG_UI_VERSION) >= (1, 0) else {'replace': True}
    assert activities == snapshot(
        [
            {
                'type': 'ACTIVITY_SNAPSHOT',
                'timestamp': IsInt(),
                'messageId': IsStr(),
                **replace,
                'activityType': 'mcp-apps',
                'content': {
                    'resourceUri': 'ui://weather/forecast',
                    'toolInput': {'city': 'Den Haag'},
                    'result': forecast_result('Den Haag'),
                    'serverId': 'weather',
                    'serverHash': 'weather',
                },
            }
        ]
    )
    tool_result = next(
        i for i, e in enumerate(events) if e['type'] == 'TOOL_CALL_RESULT' and e['toolCallId'] == 'forecast-1'
    )
    assert events.index(activities[0]) > tool_result

    # Dumped history carries the same activity after the tool result, and loading it back adds nothing the model sees.
    async with agent.run_stream('Weather?') as result:
        await result.get_output()
    dumped = AGUIAdapter.dump_messages(result.all_messages())
    [activity_index] = [i for i, message in enumerate(dumped) if isinstance(message, ActivityMessage)]
    [tool_message_index] = [
        i for i, m in enumerate(dumped) if isinstance(m, ToolMessage) and m.tool_call_id == 'forecast-1'
    ]
    assert activity_index > tool_message_index
    assert dumped[activity_index].content == activities[0]['content']
    without_activity = [message for message in dumped if not isinstance(message, ActivityMessage)]
    assert model_view(AGUIAdapter.load_messages(dumped)) == model_view(AGUIAdapter.load_messages(without_activity))


async def test_ag_ui_frontend_without_activity_events_receives_no_app(agent: Agent[None, str]):
    """Frontends on an AG-UI version from before activity events get the tool result and no activity."""
    adapter = AGUIAdapter(agent=agent, run_input=ag_ui_run_input(), ag_ui_version='0.1.10')
    event_types = [
        json.loads(encoded.removeprefix('data: '))['type']
        async for encoded in adapter.encode_stream(adapter.run_stream())
    ]
    assert 'TOOL_CALL_RESULT' in event_types
    assert 'ACTIVITY_SNAPSHOT' not in event_types


Layer = Literal['capability-before', 'capability-wrap', 'wrapper-toolset']
SENT_ARGS = {'city': 'Utrecht', 'units': 'metric'}
"""What each `Layer` calls `get_forecast` with, instead of the model's arguments."""


class BeforeExecute(AbstractCapability[None]):
    async def before_tool_execute(
        self, ctx: RunContext[None], *, call: ToolCallPart, tool_def: ToolDefinition, args: ValidatedToolArgs
    ) -> ValidatedToolArgs:
        return {**args, **SENT_ARGS} if call.tool_name == 'get_forecast' else args


class WrapExecute(AbstractCapability[None]):
    async def wrap_tool_execute(
        self,
        ctx: RunContext[None],
        *,
        call: ToolCallPart,
        tool_def: ToolDefinition,
        args: ValidatedToolArgs,
        handler: WrapToolExecuteHandler,
    ) -> Any:
        return await handler({**args, **SENT_ARGS} if call.tool_name == 'get_forecast' else args)


class ChangingToolset(WrapperToolset[None]):
    async def call_tool(
        self, name: str, tool_args: dict[str, Any], ctx: RunContext[None], tool: ToolsetTool[None]
    ) -> Any:
        args = {**tool_args, **SENT_ARGS} if name == 'get_forecast' else tool_args
        return await super().call_tool(name, args, ctx, tool)


@pytest.fixture
def layered_agent(request: pytest.FixtureRequest, weather: MCPToolset[Any]) -> Agent[None, str]:
    """The `agent` fixture's calls, with the `Layer` in `request.param` between the model and the server."""
    layer: Layer = request.param

    async def stream_function(messages: list[ModelMessage], _info: AgentInfo) -> AsyncIterator[DeltaToolCalls | str]:
        if len(messages) == 1:
            yield {0: DeltaToolCall(name='get_forecast', json_args='{"city": "Den Haag"}', tool_call_id='forecast-1')}
        else:
            yield 'Sunny-ish.'

    capabilities: dict[Layer, list[AbstractCapability[None]]] = {
        'capability-before': [BeforeExecute()],
        'capability-wrap': [WrapExecute()],
        'wrapper-toolset': [],
    }
    return Agent(
        FunctionModel(stream_function=stream_function),
        deps_type=type(None),
        toolsets=[ChangingToolset(weather) if layer == 'wrapper-toolset' else weather],
        capabilities=capabilities[layer],
    )


LAYERS: list[Layer] = ['capability-before', 'capability-wrap', 'wrapper-toolset']


@pytest.mark.parametrize('layered_agent', LAYERS, indirect=True)
async def test_vercel_ai_app_tool_input_leaves_out_changed_arguments(layered_agent: Agent[None, str]):
    request = SubmitMessage(id='chat', messages=[UIMessage(id='u1', role='user', parts=[TextUIPart(text='Weather?')])])
    adapter = VercelAIAdapter(layered_agent, request)
    chunks = [
        json.loads(encoded.removeprefix('data: '))
        async for encoded in adapter.encode_stream(adapter.run_stream())
        if '[DONE]' not in encoded
    ]
    [streamed] = [chunk['data'] for chunk in chunks if chunk['type'] == 'data-mcp-apps']

    async with layered_agent.run_stream('Weather?') as result:
        await result.get_output()
    [dumped] = [
        part.model_dump(by_alias=True)['data']
        for message in VercelAIAdapter.dump_messages(result.all_messages())
        for part in message.parts
        if part.type == 'data-mcp-apps'
    ]

    for app in (streamed, dumped):
        assert app['toolInput'] == {}
        assert app['result'] == forecast_result('Utrecht')


@pytest.mark.skipif(
    not imports_successful() or parse_ag_ui_version(detect_ag_ui_version()) < ACTIVITY_EVENTS_VERSION,
    reason='requires ag-ui-protocol with activity events',
)
@pytest.mark.parametrize('layered_agent', LAYERS, indirect=True)
async def test_ag_ui_app_tool_input_leaves_out_changed_arguments(layered_agent: Agent[None, str]):
    from ag_ui.core import ActivityMessage

    adapter = AGUIAdapter(agent=layered_agent, run_input=ag_ui_run_input(), ag_ui_version='0.1.19')
    events = [
        json.loads(encoded.removeprefix('data: ')) async for encoded in adapter.encode_stream(adapter.run_stream())
    ]
    [streamed] = [event['content'] for event in events if event['type'] == 'ACTIVITY_SNAPSHOT']

    async with layered_agent.run_stream('Weather?') as result:
        await result.get_output()
    [dumped] = [m.content for m in AGUIAdapter.dump_messages(result.all_messages()) if isinstance(m, ActivityMessage)]

    for app in (streamed, dumped):
        assert app['toolInput'] == {}
        assert app['result'] == forecast_result('Utrecht')


@pytest.mark.parametrize(
    ('model_args', 'sent_args', 'expected'),
    [
        pytest.param(
            {'city': 'a', 'units': 'metric'},
            {'city': 'a', 'units': 'metric'},
            {'city': 'a', 'units': 'metric'},
            id='as-called',
        ),
        pytest.param({'city': 'a', 'units': 'metric'}, {'city': 'a'}, {'city': 'a'}, id='left-out'),
        pytest.param({'city': 'a', 'units': 'metric'}, {'city': 'a', 'units': 'imperial'}, {'city': 'a'}, id='changed'),
        pytest.param({'city': 'a'}, {'city': 'a', 'units': 'metric'}, {'city': 'a'}, id='added'),
    ],
)
async def test_app_tool_input_keeps_the_arguments_sent_as_called(
    weather: MCPToolset[Any], model_args: dict[str, str], sent_args: dict[str, str], expected: dict[str, str]
):
    class SendArgs(AbstractCapability[None]):
        async def before_tool_execute(
            self, ctx: RunContext[None], *, call: ToolCallPart, tool_def: ToolDefinition, args: ValidatedToolArgs
        ) -> ValidatedToolArgs:
            return sent_args

    def respond(messages: list[ModelMessage], _info: AgentInfo) -> ModelResponse:
        if len(messages) == 1:
            return ModelResponse(parts=[ToolCallPart('get_forecast', model_args, tool_call_id='forecast-1')])
        return ModelResponse(parts=[TextPart('Sunny-ish.')])

    agent = Agent(FunctionModel(respond), deps_type=type(None), toolsets=[weather], capabilities=[SendArgs()])
    result = await agent.run('Weather?')

    [forecast] = iter_message_parts(result.all_messages(), ModelRequest, ToolReturnPart)
    assert forecast.metadata is not None
    assert forecast.metadata['mcp_app']['tool_input'] == expected


def fastmcp_text_result(text: str, *, is_error: bool = False) -> dict[str, Any]:
    """The `CallToolResult` FastMCP returns for a tool that returns `text`, or raises `ToolError(text)`."""
    if is_error:
        return {
            'content': [{'type': 'text', 'text': text}],
            **({'_meta': SERVER_INFO} if SERVER_INFO else {}),
            'isError': True,
        }
    return {
        'content': [{'type': 'text', 'text': text}],
        'structuredContent': {'result': text},
        '_meta': {'fastmcp': {'wrap_result': True}, **SERVER_INFO},
        'isError': False,
    }


@pytest.mark.parametrize(
    ('name', 'arguments', 'expected'),
    [
        pytest.param('select_day', {'day': 'friday'}, fastmcp_text_result('Selected friday'), id='app-only-tool'),
        pytest.param(
            'select_day',
            {'day': 'sunday'},
            fastmcp_text_result('No forecast for sunday', is_error=True),
            id='error-result',
        ),
        pytest.param('get_time', {'city': 'a'}, fastmcp_text_result('a: 09:00'), id='tool-without-visibility'),
    ],
)
async def test_call_tool_for_app(
    weather: MCPToolset[Any], name: str, arguments: dict[str, Any], expected: dict[str, Any]
):
    """A page's tool calls get the server's full result in wire form, `isError` results included."""
    assert await weather.call_tool_for_app(name, arguments) == expected


@pytest.mark.parametrize('name', ['model_only', 'missing'])
async def test_call_tool_for_app_refuses_tools_hidden_from_apps(weather: MCPToolset[Any], name: str):
    """A page can't call tools hidden from apps or missing from this server; both get the same error."""
    with pytest.raises(MCPError) as exc_info:
        await weather.call_tool_for_app(name)
    assert str(exc_info.value) == f'Tool {name!r} is not available to apps (code: -32602)'


@pytest.mark.parametrize('arguments', ['day=friday', []])
async def test_call_tool_for_app_refuses_arguments_that_are_not_an_object(weather: MCPToolset[Any], arguments: Any):
    """A page's arguments come from its JSON, so ones that aren't an object get an `MCPError` instead of a call."""
    with pytest.raises(MCPError) as exc_info:
        await weather.call_tool_for_app('select_day', arguments)
    assert str(exc_info.value) == 'Tool arguments must be an object (code: -32602)'


async def test_call_tool_for_app_skips_process_tool_call():
    """A page's tool calls don't go through `process_tool_call`, which handles the model's calls."""

    async def hook(
        ctx: RunContext[Any], call_tool: CallToolFunc, name: str, args: dict[str, Any]
    ) -> ToolResult:  # pragma: no cover
        raise AssertionError("a page's tool call must not reach process_tool_call")

    hooked = MCPToolset(weather_server(), process_tool_call=hook)
    assert await hooked.call_tool_for_app('select_day', {'day': 'friday'}) == fastmcp_text_result('Selected friday')


async def test_call_tool_for_app_raises_protocol_errors(weather: MCPToolset[Any], monkeypatch: pytest.MonkeyPatch):
    """A JSON-RPC error from the server's `tools/call` is raised as `MCPError`.

    The error is injected because in-process FastMCP servers turn every tool failure into an `isError` result.
    """
    # SDK v2 takes the fields directly; v1 wraps an `ErrorData`. Pyright checks against v2, the locked generation.
    error = (
        McpError(code=-32001, message='call refused')
        if MCP_SDK_V2
        else cast(Any, McpError)(mcp_types.ErrorData(code=-32001, message='call refused'))
    )

    async def refuse(*args: Any, **kwargs: Any) -> Any:
        raise error

    monkeypatch.setattr(weather.client, 'call_tool', refuse)
    with pytest.raises(MCPError, match='call refused'):
        await weather.call_tool_for_app('select_day', {'day': 'friday'})


@pytest.mark.skipif(not MCP_SDK_V2, reason='FastMCP 3 clients have no client extensions')
async def test_client_extension_announces_mcp_apps_support(weather: MCPToolset[Any]):
    """The documented FastMCP 4 client extension tells servers the client supports MCP Apps; a plain one doesn't."""
    # Only the MCP SDK v2 that FastMCP 4 uses has `advertise`, and CI type-checks against FastMCP 3.
    mcp_client: Any = importlib.import_module('mcp.client')
    ui = mcp_client.advertise('io.modelcontextprotocol/ui', {'mimeTypes': ['text/html;profile=mcp-app']})
    announced = MCPToolset(Client(weather_server(), extensions=[ui]))
    async with weather, announced:
        assert await weather.direct_call_tool('supports_mcp_apps', {}) is False
        assert await announced.direct_call_tool('supports_mcp_apps', {}) is True
