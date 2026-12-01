"""What the model sees of each tool result `ClaudeAgentModel` sends, for every tool type and output type.

Our tools reach Claude Code over MCP, which carries text and base64 images. A document, or an image by URL, is
delivered by a `PostToolUse` hook that replaces the MCP result with the full Anthropic blocks, so the request still
continues the same Claude Code process.
"""

from __future__ import annotations

from typing import Any

import pytest
from inline_snapshot import snapshot
from pydantic import BaseModel

from pydantic_ai import (
    Agent,
    BinaryContent,
    BinaryImage,
    DocumentUrl,
    FunctionToolset,
    ImageUrl,
    ModelRetry,
    ToolReturn,
)
from pydantic_ai.messages import FileUrl

from ..conftest import try_import

with try_import() as imports_successful:
    from claude_agent_sdk import ClaudeAgentOptions  # noqa: F401
    from fastmcp.server import FastMCP
    from mcp.types import BlobResourceContents, EmbeddedResource

    from pydantic_ai.mcp import MCPToolset
    from pydantic_ai.models.claude_agent import ClaudeAgentModel
    from pydantic_ai.providers.claude_agent import ClaudeAgentProvider

    from .claude_code_fake import FakeClaudeCode, FakeResponse, FakeSession, text as reply, tool_use

pytestmark = [
    pytest.mark.skipif(not imports_successful(), reason='claude-agent-sdk or fastmcp not installed'),
    pytest.mark.usefixtures('allow_model_requests'),
]


@pytest.fixture(autouse=True)
def downloads(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """`ClaudeAgentModel` downloads the files a tool gives by URL; here, without the network."""
    downloaded: list[str] = []

    async def download_item(item: FileUrl, data_format: str, type_format: str = 'mime') -> dict[str, Any]:
        downloaded.append(item.url)
        data = b'%PDF-1.4 memo' if item.url.endswith('.pdf') else b'\x89PNG'
        return {'data': data, 'data_type': item.media_type}

    monkeypatch.setattr('pydantic_ai.models.anthropic.download_item', download_item)
    return downloaded


PDF = BinaryContent(data=b'%PDF-1.4 memo', media_type='application/pdf')


class Weather(BaseModel):
    city: str
    sunny: bool


def claude_agent(*responses: FakeResponse, **script: Any) -> tuple[ClaudeAgentModel, FakeClaudeCode]:
    fake = FakeClaudeCode(list(responses), **script)
    provider = ClaudeAgentProvider()
    provider._sessions.transport_factory = fake  # pyright: ignore[reportPrivateUsage]
    return ClaudeAgentModel('claude-sonnet-5-5', provider=provider, settings={'max_retries': 0}), fake


async def run_tool(returns: Any, **script: Any) -> tuple[FakeClaudeCode, str]:
    """Run an agent whose `result_of` tool returns `returns`, and return the fake and the final output."""
    model, fake = claude_agent(
        FakeResponse([tool_use('toolu_1', 'result_of', {})], stop_reason='tool_use'),
        FakeResponse([reply('Done.')]),
        **script,
    )
    agent = Agent(model)

    @agent.tool_plain
    def result_of() -> Any:
        if isinstance(returns, Exception):
            raise returns
        return returns

    result = await agent.run('Go.')
    return fake, result.output


def seen(session: FakeSession) -> Any:
    return session.tool_outputs['toolu_1']


def pdf_document(**extra: Any) -> dict[str, Any]:
    return {
        'type': 'document',
        'source': {'type': 'base64', 'media_type': 'application/pdf', 'data': 'JVBERi0xLjQgbWVtbw=='},
        **extra,
    }


@pytest.mark.parametrize(
    'returns, expected',
    [
        pytest.param('Sunny.', snapshot([{'type': 'text', 'text': 'Sunny.'}]), id='str'),
        pytest.param({'city': 'Lisbon'}, snapshot([{'type': 'text', 'text': '{"city":"Lisbon"}'}]), id='dict'),
        pytest.param(
            Weather(city='Lisbon', sunny=True),
            snapshot([{'type': 'text', 'text': '{"city":"Lisbon","sunny":true}'}]),
            id='model',
        ),
        pytest.param(
            BinaryImage(data=b'\x89PNG', media_type='image/png'),
            snapshot([{'type': 'image', 'data': 'iVBORw==', 'mimeType': 'image/png'}]),
            id='image',
        ),
    ],
)
async def test_text_and_images_are_carried_by_mcp(returns: Any, expected: Any):
    fake, output = await run_tool(returns)

    assert output == 'Done.'
    [session] = fake.sessions
    assert seen(session) == expected
    assert session.tool_results[0]['isError'] is False


@pytest.mark.parametrize(
    'returns, carried, delivered',
    [
        pytest.param(
            PDF,
            snapshot([{'text': '[document]', 'type': 'text'}]),
            snapshot(
                [
                    {
                        'source': {'data': 'JVBERi0xLjQgbWVtbw==', 'media_type': 'application/pdf', 'type': 'base64'},
                        'type': 'document',
                    }
                ]
            ),
            id='pdf',
        ),
        pytest.param(
            BinaryContent(data=b'Plain memo.', media_type='text/plain'),
            snapshot([{'text': '[document]', 'type': 'text'}]),
            snapshot(
                [
                    {
                        'source': {'data': 'Plain memo.', 'media_type': 'text/plain', 'type': 'text'},
                        'type': 'document',
                    }
                ]
            ),
            id='text-document',
        ),
        pytest.param(
            ImageUrl(url='https://example.com/kiwi.png'),
            snapshot([{'data': 'iVBORw==', 'mimeType': 'image/png', 'type': 'image'}]),
            snapshot([{'data': 'iVBORw==', 'mimeType': 'image/png', 'type': 'image'}]),
            id='image-url',
        ),
        pytest.param(
            DocumentUrl(url='https://example.com/memo.pdf'),
            snapshot([{'text': '[document]', 'type': 'text'}]),
            snapshot(
                [
                    {
                        'source': {'data': 'JVBERi0xLjQgbWVtbw==', 'media_type': 'application/pdf', 'type': 'base64'},
                        'type': 'document',
                    }
                ]
            ),
            id='document-url',
        ),
        pytest.param(
            ['Memo:', BinaryImage(data=b'\x89PNG', media_type='image/png'), PDF],
            snapshot(
                [
                    {'text': 'Memo:', 'type': 'text'},
                    {'data': 'iVBORw==', 'mimeType': 'image/png', 'type': 'image'},
                    {'text': '[document]', 'type': 'text'},
                ]
            ),
            snapshot(
                [
                    {'text': 'Memo:', 'type': 'text'},
                    {'source': {'data': 'iVBORw==', 'media_type': 'image/png', 'type': 'base64'}, 'type': 'image'},
                    {
                        'source': {'data': 'JVBERi0xLjQgbWVtbw==', 'media_type': 'application/pdf', 'type': 'base64'},
                        'type': 'document',
                    },
                ]
            ),
            id='mixed',
        ),
    ],
)
async def test_documents_and_url_images_are_delivered_by_the_hook(returns: Any, carried: Any, delivered: Any):
    """MCP carries a note in the document's place and the hook replaces the result with the full blocks."""
    fake, output = await run_tool(returns)

    assert output == 'Done.'
    [session] = fake.sessions  # The same Claude Code process continues: no replay into a new one.
    assert session.tool_results[0]['content'] == carried
    assert seen(session) == delivered


@pytest.mark.parametrize(
    'returns, expected',
    [
        pytest.param(
            BinaryContent(data=b'ID3', media_type='audio/mpeg'),
            snapshot(
                [
                    {
                        'text': 'File 98900d (audio/mpeg, 3 bytes) was not sent: this model cannot read audio files.',
                        'type': 'text',
                    }
                ]
            ),
            id='audio',
        ),
        pytest.param(
            BinaryContent(data=b'mp4', media_type='video/mp4'),
            snapshot(
                [
                    {
                        'text': 'File e84c77 (video/mp4, 3 bytes) was not sent: this model cannot read video.',
                        'type': 'text',
                    }
                ]
            ),
            id='video',
        ),
    ],
)
async def test_audio_and_video_are_replaced_by_the_frameworks_note(returns: Any, expected: Any):
    """Claude reads neither, so the framework's note stands in for the file, as on `anthropic:`."""
    fake, _ = await run_tool(returns)

    [session] = fake.sessions
    assert seen(session) == expected
    assert seen(session) == session.tool_results[0]['content']


async def test_a_retry_is_an_error_text():
    fake, _ = await run_tool(ModelRetry('Unknown city.'))

    [session] = fake.sessions
    assert session.tool_results[0]['isError'] is True
    assert seen(session) == snapshot([{'text': 'Unknown city.', 'type': 'text'}])


async def test_tool_return_content_replays_into_a_new_process():
    """A document in `ToolReturn.content` is a user part beside the `tool_result`, so the history is replayed."""
    fake, output = await run_tool(ToolReturn(return_value='Filed.', content=[PDF]))

    assert output == 'Done.'
    assert len(fake.sessions) == 2
    documents = [
        block['type']
        for frame in fake.sessions[1].frames
        for block in frame['message']['content']
        if block['type'] == 'document'
    ]
    assert documents == ['document']


async def test_the_note_is_what_mcp_carries_when_the_hook_output_is_ignored():
    fake, _ = await run_tool(PDF, ignore_hook_output=True)

    [session] = fake.sessions
    assert seen(session) == session.tool_results[0]['content'] == snapshot([{'text': '[document]', 'type': 'text'}])


def memo_server() -> FastMCP[None]:
    server: FastMCP[None] = FastMCP('memos')

    @server.tool()
    def memo() -> EmbeddedResource:
        """The memo."""
        contents = BlobResourceContents(uri='file:///memo.pdf', mimeType='application/pdf', blob='JVBERi0xLjQgbWVtbw==')
        return EmbeddedResource(type='resource', resource=contents)

    return server


@pytest.mark.parametrize('kind', ['tool_plain', 'function_toolset', 'mcp_toolset'])
async def test_every_tool_type_reaches_claude_code_as_our_mcp_tool(kind: str):
    model, fake = claude_agent(
        FakeResponse([tool_use('toolu_1', 'memo', {})], stop_reason='tool_use'), FakeResponse([reply('Done.')])
    )
    agent = Agent(model)
    if kind == 'tool_plain':

        @agent.tool_plain
        def memo() -> BinaryContent:
            return PDF

    elif kind == 'function_toolset':
        toolset = FunctionToolset[None]()
        toolset.add_function(lambda: PDF, name='memo')
        agent = Agent(model, toolsets=[toolset])
    else:
        agent = Agent(model, toolsets=[MCPToolset(memo_server())])

    result = await agent.run('Go.')

    assert result.output == 'Done.'
    [session] = fake.sessions
    assert session.tool_names == ['memo']
    assert seen(session) == snapshot(
        [
            {
                'source': {'data': 'JVBERi0xLjQgbWVtbw==', 'media_type': 'application/pdf', 'type': 'base64'},
                'type': 'document',
            }
        ]
    )
