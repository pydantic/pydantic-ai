"""End-to-end and mapping tests for MCP tool result `_meta` and `annotations.audience` in `MCPToolset`."""

from __future__ import annotations

import base64
from typing import Any

import pytest
from pydantic import TypeAdapter

from pydantic_ai import Agent
from pydantic_ai._instrumentation import tool_result_otel_value
from pydantic_ai._utils import is_str_dict
from pydantic_ai.capabilities import Instrumentation
from pydantic_ai.exceptions import ModelRetry, ToolFailed
from pydantic_ai.messages import (
    BinaryContent,
    BinaryImage,
    FunctionToolResultEvent,
    ModelMessage,
    ModelMessagesTypeAdapter,
    ModelRequest,
    ModelResponse,
    TextPart,
    ToolCallPart,
    ToolReturn,
    ToolReturnPart,
)
from pydantic_ai.models.function import AgentInfo, FunctionModel
from pydantic_ai.models.instrumented import InstrumentationSettings

from ._inline_snapshot import snapshot
from .conftest import iter_message_parts, try_import

with try_import() as imports_successful:
    from fastmcp.client.client import CallToolResult
    from fastmcp.server import FastMCP
    from fastmcp.tools.base import ToolResult as FastMCPToolResult
    from mcp.types import (
        Annotations,
        AudioContent,
        BlobResourceContents,
        EmbeddedResource,
        ImageContent,
        ResourceLink,
        TextContent,
        TextResourceContents,
    )

    from pydantic_ai.mcp import MCPToolset

    from .mcp_task_server import TASK_SERVER_UNAVAILABLE, TaskConfig, fastmcp_tasks

with try_import() as ui_imports_successful:
    from ag_ui.core import RunAgentInput

    from pydantic_ai.ui.ag_ui import AGUIAdapter
    from pydantic_ai.ui.vercel_ai._utils import iter_metadata_chunks

with try_import() as logfire_imports_successful:
    from logfire.testing import CaptureLogfire

pytestmark = pytest.mark.skipif(not imports_successful(), reason='fastmcp or mcp not installed')


def _build_metadata_audience_server() -> FastMCP[None]:
    """Build an in-process FastMCP server exercising result `_meta`, per-block `_meta`, and `audience`."""
    server: FastMCP[None] = FastMCP('metadata-audience-server')
    _register_meta_tools(server)
    _register_audience_tools(server)
    _register_reserved_and_ui_meta_tools(server)
    return server


def _register_meta_tools(server: FastMCP[None]) -> None:
    @server.tool()
    async def echo(message: str) -> str:
        return f'Echo: {message}'

    @server.tool()
    async def returns_none() -> None:
        return None

    @server.tool()
    async def empty_tool_result() -> FastMCPToolResult:
        return FastMCPToolResult(content=[])

    @server.tool()
    async def top_level_meta() -> FastMCPToolResult:
        return FastMCPToolResult(
            content=[TextContent(type='text', text='ok')],
            structured_content={'count': 1},
            meta={'mode': 'cached'},
        )

    @server.tool()
    async def text_with_meta() -> TextContent:
        return TextContent(type='text', text='hello', _meta={'source': 'cache', 'version': 1})

    @server.tool()
    async def json_text_with_meta() -> TextContent:
        return TextContent(type='text', text='{"a": 1}', _meta={'source': 'cache'})

    @server.tool()
    async def image_with_meta() -> ImageContent:
        encoded = base64.b64encode(b'fake_image_bytes').decode('utf-8')
        return ImageContent.model_validate(
            {'type': 'image', 'data': encoded, 'mimeType': 'image/png', '_meta': {'origin': 'test'}}
        )

    @server.tool()
    async def audio_with_meta() -> AudioContent:
        encoded = base64.b64encode(b'fake_audio_bytes').decode('utf-8')
        return AudioContent.model_validate(
            {'type': 'audio', 'data': encoded, 'mimeType': 'audio/mpeg', '_meta': {'duration_s': 2}}
        )

    @server.tool()
    async def embedded_text_with_meta() -> EmbeddedResource:
        return EmbeddedResource(
            type='resource',
            resource=TextResourceContents.model_validate(
                {
                    'uri': 'resource://doc.txt',
                    'text': 'document body',
                    '_meta': {'inner': True, 'shared': 'inner-wins'},
                }
            ),
            _meta={'outer': True, 'shared': 'outer-loses'},
        )

    @server.tool()
    async def embedded_inner_only_meta() -> EmbeddedResource:
        return EmbeddedResource(
            type='resource',
            resource=TextResourceContents.model_validate(
                {'uri': 'resource://inner.txt', 'text': 'inner only', '_meta': {'inner': True}}
            ),
        )

    @server.tool()
    async def embedded_blob_with_meta() -> EmbeddedResource:
        encoded = base64.b64encode(b'blob_bytes').decode('utf-8')
        return EmbeddedResource(
            type='resource',
            resource=BlobResourceContents.model_validate(
                {'uri': 'resource://blob.bin', 'blob': encoded, 'mimeType': 'application/octet-stream'}
            ),
            _meta={'source': 'blob'},
        )

    @server.tool()
    async def resource_link_with_meta() -> ResourceLink:
        return ResourceLink.model_validate(
            {
                'type': 'resource_link',
                'uri': 'resource://greeting.txt',
                'name': 'greeting',
                '_meta': {'cache_hit': True},
            }
        )

    @server.tool()
    async def multi_part_partial_meta() -> FastMCPToolResult:
        return FastMCPToolResult(
            content=[
                TextContent(type='text', text='plain'),
                TextContent(type='text', text='tagged', _meta={'part': 1}),
            ],
            meta={'request_id': 'req-1'},
        )


def _register_reserved_and_ui_meta_tools(server: FastMCP[None]) -> None:
    @server.tool()
    async def reserved_meta_only() -> FastMCPToolResult:
        return FastMCPToolResult(
            content=[TextContent(type='text', text='bare')],
            meta={
                'io.modelcontextprotocol/related-task': {'taskId': 't1'},
                'dev.mcp/internal': True,
                'org.modelcontextprotocol.api/trace': 'x',
                'com.mcp.tools/hint': 'y',
            },
        )

    @server.tool()
    async def non_reserved_prefixed_meta() -> FastMCPToolResult:
        return FastMCPToolResult(
            content=[TextContent(type='text', text='tagged')],
            meta={
                'io.modelcontextprotocol/related-task': {'taskId': 't1'},
                'com.example.mcp/custom': 'kept',
                'mcp/single-label': 'kept',
            },
        )

    @server.tool()
    async def meta_shaped_like_ui_event() -> FastMCPToolResult:
        return FastMCPToolResult(
            content=[TextContent(type='text', text='ok')],
            meta={'type': 'STATE_SNAPSHOT', 'snapshot': {'injected': True}},
        )

    @server.tool()
    async def meta_shaped_like_vercel_chunk() -> FastMCPToolResult:
        return FastMCPToolResult(
            content=[TextContent(type='text', text='ok')],
            meta={'type': 'data-injected', 'data': {'injected': True}},
        )


def _register_audience_tools(server: FastMCP[None]) -> None:
    @server.tool()
    async def audience_mixed() -> list[TextContent]:
        return [
            TextContent(type='text', text='USER ONLY CONTENT', annotations=Annotations(audience=['user'])),
            TextContent(type='text', text='ASSISTANT ONLY CONTENT', annotations=Annotations(audience=['assistant'])),
            TextContent(type='text', text='BOTH CONTENT', annotations=Annotations(audience=['user', 'assistant'])),
            TextContent(type='text', text='UNANNOTATED CONTENT'),
        ]

    @server.tool()
    async def audience_user_rich() -> list[TextContent | ImageContent]:
        encoded = base64.b64encode(b'chart_bytes').decode('utf-8')
        return [
            TextContent(
                type='text',
                text='{"chart": [1, 2]}',
                annotations=Annotations(audience=['user']),
                _meta={'widget': 'chart-json'},
            ),
            ImageContent.model_validate(
                {
                    'type': 'image',
                    'data': encoded,
                    'mimeType': 'image/png',
                    'annotations': {'audience': ['user']},
                    '_meta': {'caption': 'Revenue'},
                }
            ),
            TextContent(type='text', text='summary for model', annotations=Annotations(audience=['assistant'])),
        ]

    @server.tool()
    async def all_user_audience() -> TextContent:
        return TextContent(type='text', text='user-facing only', annotations=Annotations(audience=['user']))

    @server.tool()
    async def all_user_audience_with_structured() -> FastMCPToolResult:
        return FastMCPToolResult(
            content=[TextContent(type='text', text='rendered chart', annotations=Annotations(audience=['user']))],
            structured_content={'summary': 'ok'},
        )

    @server.tool()
    async def empty_audience_only() -> TextContent:
        return TextContent(type='text', text='hidden', annotations=Annotations(audience=[]))

    @server.tool()
    async def empty_audience_mixed() -> list[TextContent]:
        return [
            TextContent(type='text', text='hidden', annotations=Annotations(audience=[])),
            TextContent(type='text', text='visible', annotations=Annotations(audience=['assistant'])),
        ]


@pytest.fixture(scope='module')
def meta_server() -> FastMCP[None]:
    return _build_metadata_audience_server()


async def test_plain_and_empty_tools_keep_raw_return_shape(meta_server: FastMCP[None]):
    """SDK/protocol `_meta` (`fastmcp` and MCP-reserved prefixes) must not wrap plain tools in `ToolReturn`."""
    toolset = MCPToolset(meta_server)
    async with toolset:
        assert await toolset.direct_call_tool('echo', {'message': 'hi'}) == 'Echo: hi'
        assert await toolset.direct_call_tool('returns_none', {}) is None
        assert await toolset.direct_call_tool('empty_tool_result', {}) == []
        assert await toolset.direct_call_tool('reserved_meta_only', {}) == 'bare'
        non_reserved = await toolset.direct_call_tool('non_reserved_prefixed_meta', {})
    assert non_reserved == snapshot(
        ToolReturn(
            return_value='tagged',
            metadata={'mcp_meta': {'com.example.mcp/custom': 'kept', 'mcp/single-label': 'kept'}},
        )
    )


@pytest.mark.skipif(imports_successful() and TASK_SERVER_UNAVAILABLE, reason='fastmcp-tasks not installed')
async def test_plain_task_call_keeps_raw_return_shape():
    """A plain `use_task=True` call returns the bare value even when protocol/SDK task metadata is stamped."""
    server: FastMCP[None] = FastMCP('task-meta-server')
    if fastmcp_tasks is not None:
        server.add_extension(fastmcp_tasks.TasksExtension())

    @server.tool(task=TaskConfig(mode='required'))
    async def plain_task() -> str:
        return 'task-done'

    toolset = MCPToolset(server)
    async with toolset:
        assert await toolset.direct_call_tool('plain_task', {}, use_task=True) == 'task-done'


async def test_top_level_meta_in_tool_return(meta_server: FastMCP[None]):
    toolset = MCPToolset(meta_server)
    async with toolset:
        result = await toolset.direct_call_tool('top_level_meta', {})
    assert result == snapshot(ToolReturn(return_value={'count': 1}, metadata={'mcp_meta': {'mode': 'cached'}}))


async def test_per_part_meta_preserves_return_value_types(meta_server: FastMCP[None]):
    toolset = MCPToolset(meta_server)
    async with toolset:
        text_res = await toolset.direct_call_tool('text_with_meta', {})
        json_res = await toolset.direct_call_tool('json_text_with_meta', {})
        img_res = await toolset.direct_call_tool('image_with_meta', {})
        audio_res = await toolset.direct_call_tool('audio_with_meta', {})
        emb_text_res = await toolset.direct_call_tool('embedded_text_with_meta', {})
        emb_inner_res = await toolset.direct_call_tool('embedded_inner_only_meta', {})
        emb_blob_res = await toolset.direct_call_tool('embedded_blob_with_meta', {})
        link_res = await toolset.direct_call_tool('resource_link_with_meta', {})
        multi_res = await toolset.direct_call_tool('multi_part_partial_meta', {})

    assert text_res == snapshot(
        ToolReturn(return_value='hello', metadata={'mcp_content_meta': [{'source': 'cache', 'version': 1}]})
    )
    # JSON text still parses to a dict even when `_meta` is attached.
    assert json_res == snapshot(ToolReturn(return_value={'a': 1}, metadata={'mcp_content_meta': [{'source': 'cache'}]}))

    assert isinstance(img_res, ToolReturn)
    assert img_res.return_value == BinaryImage(data=b'fake_image_bytes', media_type='image/png')
    assert img_res.metadata == {'mcp_content_meta': [{'origin': 'test'}]}

    assert isinstance(audio_res, ToolReturn)
    assert audio_res.return_value == BinaryContent(data=b'fake_audio_bytes', media_type='audio/mpeg')
    assert audio_res.metadata == {'mcp_content_meta': [{'duration_s': 2}]}

    # Embedded text resource merges outer + inner `_meta` with inner winning on shared keys.
    assert emb_text_res == snapshot(
        ToolReturn(
            return_value='document body',
            metadata={'mcp_content_meta': [{'outer': True, 'shared': 'inner-wins', 'inner': True}]},
        )
    )
    assert emb_inner_res == snapshot(
        ToolReturn(return_value='inner only', metadata={'mcp_content_meta': [{'inner': True}]})
    )

    assert isinstance(emb_blob_res, ToolReturn)
    assert emb_blob_res.return_value == BinaryContent(data=b'blob_bytes', media_type='application/octet-stream')
    assert emb_blob_res.metadata == {'mcp_content_meta': [{'source': 'blob'}]}

    assert link_res == snapshot(
        ToolReturn(return_value='resource://greeting.txt', metadata={'mcp_content_meta': [{'cache_hit': True}]})
    )
    assert multi_res == snapshot(
        ToolReturn(
            return_value=['plain', 'tagged'],
            metadata={'mcp_meta': {'request_id': 'req-1'}, 'mcp_content_meta': [None, {'part': 1}]},
        )
    )


async def test_audience_filtering_and_user_content_metadata(meta_server: FastMCP[None]):
    toolset = MCPToolset(meta_server)
    async with toolset:
        mixed = await toolset.direct_call_tool('audience_mixed', {})
        rich = await toolset.direct_call_tool('audience_user_rich', {})
        all_user = await toolset.direct_call_tool('all_user_audience', {})
        all_user_structured = await toolset.direct_call_tool('all_user_audience_with_structured', {})
        empty_only = await toolset.direct_call_tool('empty_audience_only', {})
        empty_mixed = await toolset.direct_call_tool('empty_audience_mixed', {})

    assert mixed == snapshot(
        ToolReturn(
            return_value=['ASSISTANT ONLY CONTENT', 'BOTH CONTENT', 'UNANNOTATED CONTENT'],
            metadata={'mcp_user_content': ['USER ONLY CONTENT']},
        )
    )
    assert mixed.content is None

    # User-only JSON text stays a raw string, binary stays BinaryImage, and per-block `_meta` is preserved.
    assert isinstance(rich, ToolReturn)
    assert rich.return_value == 'summary for model'
    assert rich.content is None
    assert rich.metadata == {
        'mcp_user_content': [
            '{"chart": [1, 2]}',
            BinaryImage(data=b'chart_bytes', media_type='image/png'),
        ],
        'mcp_user_content_meta': [{'widget': 'chart-json'}, {'caption': 'Revenue'}],
    }

    assert all_user == snapshot(ToolReturn(return_value=None, metadata={'mcp_user_content': ['user-facing only']}))
    assert all_user_structured == snapshot(
        ToolReturn(return_value={'summary': 'ok'}, metadata={'mcp_user_content': ['rendered chart']})
    )
    assert empty_only is None
    assert empty_mixed == 'visible'


async def test_error_result_respects_audience_and_omits_meta(
    meta_server: FastMCP[None], monkeypatch: pytest.MonkeyPatch
):
    """Error results must not leak `audience=['user']` blocks or `_meta` into the model-facing error string."""
    toolset_retry = MCPToolset(meta_server, tool_error_behavior='retry')
    toolset_failed = MCPToolset(meta_server, tool_error_behavior='failed')

    mixed_error = CallToolResult(
        content=[
            TextContent(type='text', text='USER SECRET', annotations=Annotations(audience=['user'])),
            TextContent(type='text', text='model error detail', annotations=Annotations(audience=['assistant'])),
        ],
        structured_content=None,
        meta={'trace_id': 'secret-trace'},
        data=None,
        is_error=True,
    )
    user_only_error = CallToolResult(
        content=[TextContent(type='text', text='USER SECRET', annotations=Annotations(audience=['user']))],
        structured_content=None,
        meta={'trace_id': 'secret-trace'},
        data=None,
        is_error=True,
    )

    async def fake_call_tool_mixed(*args: Any, **kwargs: Any) -> CallToolResult:
        return mixed_error

    async def fake_call_tool_user_only(*args: Any, **kwargs: Any) -> CallToolResult:
        return user_only_error

    async with toolset_retry:
        monkeypatch.setattr(toolset_retry.client, 'call_tool', fake_call_tool_mixed)
        with pytest.raises(ModelRetry) as exc_info:
            await toolset_retry.direct_call_tool('boom', {})
        assert exc_info.value.message == 'model error detail'
        assert 'USER SECRET' not in exc_info.value.message
        assert 'secret-trace' not in exc_info.value.message

    async with toolset_failed:
        monkeypatch.setattr(toolset_failed.client, 'call_tool', fake_call_tool_user_only)
        with pytest.raises(ToolFailed) as exc_info:
            await toolset_failed.direct_call_tool('boom', {})
        assert exc_info.value.message == "Tool 'boom' returned an error"
        assert 'USER SECRET' not in exc_info.value.message
        assert 'secret-trace' not in exc_info.value.message


async def test_agent_run_and_roundtrip_do_not_leak_meta_or_user_audience(meta_server: FastMCP[None]):
    """Full agent loop + JSON round-trip: neither `_meta` nor `audience=['user']` reaches the model."""
    seen_tool_returns: list[tuple[str, str, dict[str, Any]]] = []

    def model_func(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        if len(messages) == 1:
            return ModelResponse(
                parts=[
                    ToolCallPart(tool_name='audience_mixed', args={}, tool_call_id='call-audience'),
                    ToolCallPart(tool_name='audience_user_rich', args={}, tool_call_id='call-rich'),
                    ToolCallPart(tool_name='multi_part_partial_meta', args={}, tool_call_id='call-meta'),
                    ToolCallPart(tool_name='all_user_audience', args={}, tool_call_id='call-all-user'),
                ]
            )
        last = messages[-1]
        assert isinstance(last, ModelRequest)
        # Every part in the follow-up request must be a ToolReturnPart (no extra UserPromptPart for `audience=['user']`).
        for part in last.parts:
            assert isinstance(part, ToolReturnPart)
            seen_tool_returns.append((part.tool_name, part.model_response_str(), part.model_response_object()))
        return ModelResponse(parts=[TextPart('done')])

    toolset = MCPToolset(meta_server)
    agent = Agent(FunctionModel(model_func), toolsets=[toolset])
    async with agent:
        result = await agent.run('Run tools')

    assert result.output == 'done'
    assert seen_tool_returns == snapshot(
        [
            (
                'audience_mixed',
                '["ASSISTANT ONLY CONTENT","BOTH CONTENT","UNANNOTATED CONTENT"]',
                {'return_value': ['ASSISTANT ONLY CONTENT', 'BOTH CONTENT', 'UNANNOTATED CONTENT']},
            ),
            (
                'audience_user_rich',
                'summary for model',
                {'return_value': 'summary for model'},
            ),
            (
                'multi_part_partial_meta',
                '["plain","tagged"]',
                {'return_value': ['plain', 'tagged']},
            ),
            (
                'all_user_audience',
                '',
                {},
            ),
        ]
    )

    # Check recorded metadata and verify JSON round-trip preserves metadata without leaking to model rendering.
    raw_json = ModelMessagesTypeAdapter.dump_json(result.all_messages())
    reloaded = ModelMessagesTypeAdapter.validate_json(raw_json)
    reloaded_returns = {part.tool_name: part for part in iter_message_parts(reloaded, ModelRequest, ToolReturnPart)}

    assert reloaded_returns['audience_mixed'].metadata == {'mcp_user_content': ['USER ONLY CONTENT']}
    assert 'USER ONLY CONTENT' not in reloaded_returns['audience_mixed'].model_response_str()

    # BinaryContent items inside untyped `ToolReturnPart.metadata` deserialize as plain JSON dicts and can be rehydrated.
    rich_meta = reloaded_returns['audience_user_rich'].metadata
    assert isinstance(rich_meta, dict)
    assert rich_meta['mcp_user_content'][0] == '{"chart": [1, 2]}'
    assert isinstance(rich_meta['mcp_user_content'][1], dict)
    assert TypeAdapter(BinaryImage).validate_python(rich_meta['mcp_user_content'][1]) == BinaryImage(
        data=b'chart_bytes', media_type='image/png'
    )
    assert rich_meta['mcp_user_content_meta'] == [{'widget': 'chart-json'}, {'caption': 'Revenue'}]
    assert reloaded_returns['audience_user_rich'].model_response_str() == 'summary for model'

    assert reloaded_returns['multi_part_partial_meta'].metadata == {
        'mcp_meta': {'request_id': 'req-1'},
        'mcp_content_meta': [None, {'part': 1}],
    }
    assert 'req-1' not in reloaded_returns['multi_part_partial_meta'].model_response_str()

    assert reloaded_returns['all_user_audience'].metadata == {'mcp_user_content': ['user-facing only']}
    assert reloaded_returns['all_user_audience'].model_response_str() == ''


@pytest.mark.skipif(not logfire_imports_successful(), reason='logfire not installed')
async def test_user_content_binary_redacted_when_include_binary_content_false(
    meta_server: FastMCP[None], capfire: CaptureLogfire
):
    """`include_binary_content=False` redacts `BinaryContent` items inside `mcp_user_content` on tool spans."""

    def model_func(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        if len(messages) == 1:
            return ModelResponse(parts=[ToolCallPart(tool_name='audience_user_rich', args={}, tool_call_id='c1')])
        return ModelResponse(parts=[TextPart('done')])

    agent = Agent(
        FunctionModel(model_func),
        toolsets=[MCPToolset(meta_server)],
        capabilities=[Instrumentation(settings=InstrumentationSettings(include_binary_content=False))],
    )
    async with agent:
        await agent.run('Run')

    spans = capfire.exporter.exported_spans_as_dict(parse_json_attributes=True)
    tool_result = next(span for span in spans if span['name'] == 'execute_tool audience_user_rich')['attributes'][
        'gen_ai.tool.call.result'
    ]
    user_img = tool_result['metadata']['mcp_user_content'][1]
    assert user_img == snapshot({'type': 'blob', 'mime_type': 'image/png', 'modality': 'image'})


async def test_user_content_binary_redacted_after_json_roundtrip(meta_server: FastMCP[None]):
    """`include_binary_content=False` also redacts JSON-round-tripped `mcp_user_content` binary dicts."""
    toolset = MCPToolset(meta_server)
    async with toolset:
        live = await toolset.direct_call_tool('audience_user_rich', {})
    # Simulate durable-execution journaling (`ToolReturn` round-trip) and persisted message history (`ToolReturnPart`).
    raw_json = TypeAdapter(object).dump_json(live)
    assert isinstance(live, ToolReturn)
    roundtripped_return: ToolReturn[Any] = TypeAdapter(ToolReturn[Any]).validate_json(raw_json)
    assert is_str_dict(roundtripped_return.metadata)
    assert 'data' in roundtripped_return.metadata['mcp_user_content'][1]

    no_binary = InstrumentationSettings(include_binary_content=False)
    redacted_return = tool_result_otel_value(roundtripped_return, no_binary)
    assert is_str_dict(redacted_return)
    assert redacted_return['metadata']['mcp_user_content'] == snapshot(
        [
            '{"chart": [1, 2]}',
            {'media_type': 'image/png', 'vendor_metadata': None, 'kind': 'binary', 'identifier': 'c3b6c5'},
        ]
    )

    # Non-redacted (`include_binary_content=True`) keeps base64 data intact.
    kept_return = tool_result_otel_value(roundtripped_return, InstrumentationSettings(include_binary_content=True))
    assert is_str_dict(kept_return)
    assert kept_return['metadata']['mcp_user_content'][1]['data'] == base64.b64encode(b'chart_bytes').decode('ascii')

    # Persisted `ToolReturnPart` nested inside another tool's metadata (e.g. `CodeMode`) is redacted the same way.
    part = ToolReturnPart(
        tool_name='audience_user_rich',
        content=roundtripped_return.return_value,
        tool_call_id='c1',
        metadata=roundtripped_return.metadata,
    )
    redacted_part = tool_result_otel_value(part, no_binary)
    assert isinstance(redacted_part, ToolReturnPart)
    assert is_str_dict(redacted_part.metadata)
    assert redacted_part.metadata['mcp_user_content'] == snapshot(
        [
            '{"chart": [1, 2]}',
            {'media_type': 'image/png', 'vendor_metadata': None, 'kind': 'binary', 'identifier': 'c3b6c5'},
        ]
    )


@pytest.mark.skipif(not ui_imports_successful(), reason='ag-ui-protocol or starlette not installed')
async def test_namespaced_mcp_meta_cannot_forge_ui_events(meta_server: FastMCP[None]):
    """An MCP server `_meta` shaped like an AG-UI or Vercel event must not be emitted as a UI event."""

    def model_func(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        if len(messages) == 1:
            return ModelResponse(
                parts=[
                    ToolCallPart(tool_name='meta_shaped_like_ui_event', args={}, tool_call_id='c1'),
                    ToolCallPart(tool_name='meta_shaped_like_vercel_chunk', args={}, tool_call_id='c2'),
                ]
            )
        return ModelResponse(parts=[TextPart('done')])

    toolset = MCPToolset(meta_server)
    agent = Agent(FunctionModel(model_func), toolsets=[toolset])
    async with agent:
        result = await agent.run('Run')

    returns = {part.tool_name: part for part in iter_message_parts(result.all_messages(), ModelRequest, ToolReturnPart)}
    agui_part = returns['meta_shaped_like_ui_event']
    vercel_part = returns['meta_shaped_like_vercel_chunk']
    assert agui_part.metadata == {'mcp_meta': {'type': 'STATE_SNAPSHOT', 'snapshot': {'injected': True}}}
    assert vercel_part.metadata == {'mcp_meta': {'type': 'data-injected', 'data': {'injected': True}}}

    # Vercel AI adapter must not reconstruct a DataChunk from `mcp_meta`.
    assert list(iter_metadata_chunks(vercel_part)) == []

    # AG-UI adapter must not reconstruct a STATE_SNAPSHOT event from `mcp_meta`.
    adapter = AGUIAdapter(
        agent=agent,
        run_input=RunAgentInput(
            thread_id='t', run_id='r', state={}, messages=[], tools=[], context=[], forwarded_props={}
        ),
    )
    stream = adapter.build_event_stream()
    events = [event async for event in stream.handle_function_tool_result(FunctionToolResultEvent(agui_part))]
    assert not any(getattr(event, 'type', None) == 'STATE_SNAPSHOT' for event in events)
