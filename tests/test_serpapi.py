"""Tests for the SerpApi search tool."""

from __future__ import annotations

from collections.abc import Callable
from traceback import format_exception
from typing import Any
from urllib.parse import parse_qs, quote_plus

import httpx2
import pytest

from pydantic_ai import Agent
from pydantic_ai._run_context import RunContext
from pydantic_ai.common_tools import serpapi
from pydantic_ai.common_tools.serpapi import serpapi_search_tool
from pydantic_ai.messages import ModelMessage, ModelResponse, TextPart, ToolCallPart, ToolReturnPart
from pydantic_ai.models.function import AgentInfo, FunctionModel
from pydantic_ai.models.test import TestModel
from pydantic_ai.tools import Tool
from pydantic_ai.usage import RunUsage

_TEST_TOKEN = 'not-a-real-token &?='
_SearchHandler = Callable[[httpx2.Request], httpx2.Response]
_MockSerpApi = Callable[[_SearchHandler], None]


@pytest.fixture
def mock_serpapi(monkeypatch: pytest.MonkeyPatch) -> _MockSerpApi:
    def configure(handler: _SearchHandler) -> None:
        def create_client(*, timeout: float) -> httpx2.AsyncClient:
            return httpx2.AsyncClient(transport=httpx2.MockTransport(handler), timeout=timeout)

        monkeypatch.setattr(serpapi, 'create_async_httpx2_client', create_client)

    return configure


async def _run_search(tool: Tool[Any]) -> Any:
    ctx = RunContext(deps=None, model=TestModel(), usage=RunUsage())
    return await tool.function_schema.call({'query': 'example'}, ctx)


async def test_serpapi_search(
    mock_serpapi: _MockSerpApi,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
):
    query = 'Pydantic AI & tools'

    def search(request: httpx2.Request) -> httpx2.Response:
        assert request.method == 'GET'
        assert request.url.copy_with(query=None) == 'https://serpapi.com/search'
        params = parse_qs(request.url.raw_path.decode('ascii').partition('?')[2])
        assert params.pop('api_key') == [_TEST_TOKEN]
        assert params == {'engine': ['google'], 'q': [query], 'num': ['5'], 'source': ['pydantic-ai']}
        return httpx2.Response(
            200,
            json={
                'organic_results': [
                    {
                        'title': 'Pydantic AI',
                        'link': 'https://ai.pydantic.dev/',
                        'snippet': 'An agent framework.',
                        'position': 1,
                        'displayed_link': 'ai.pydantic.dev',
                    }
                ],
            },
        )

    def model(messages: list[ModelMessage], _: AgentInfo) -> ModelResponse:
        if any(isinstance(part, ToolReturnPart) for part in messages[-1].parts):
            return ModelResponse(parts=[TextPart('Done')])
        return ModelResponse(parts=[ToolCallPart('serpapi_search', {'query': query})])

    mock_serpapi(search)
    monkeypatch.setenv('SERPAPI_API_KEY', 'unused-environment-value')
    caplog.set_level('INFO', logger='httpx2')
    agent = Agent(FunctionModel(model), tools=[serpapi_search_tool(_TEST_TOKEN)])
    result = await agent.run('Find the Pydantic AI documentation.')
    assert [p.content for m in result.all_messages() for p in m.parts if isinstance(p, ToolReturnPart)] == [
        [{'title': 'Pydantic AI', 'url': 'https://ai.pydantic.dev/', 'snippet': 'An agent framework.', 'position': 1}]
    ]
    assert 'HTTP Request: GET https://serpapi.com/search?' in caplog.text
    assert 'api_key=' not in caplog.text


async def test_serpapi_search_custom_engine(mock_serpapi: _MockSerpApi, monkeypatch: pytest.MonkeyPatch):
    def search(request: httpx2.Request) -> httpx2.Response:
        assert request.url.copy_with(query=None) == 'https://search.example.com/serpapi'
        params = parse_qs(request.url.raw_path.decode('ascii').partition('?')[2])
        assert params.pop('api_key') == [_TEST_TOKEN]
        assert params['engine'] == ['duckduckgo']
        assert params['num'] == ['1']
        return httpx2.Response(
            200,
            json={
                'organic_results': [
                    {'title': 'First', 'link': 'https://example.com/first', 'position': 1},
                    {'title': 'Second', 'link': 'https://example.com/second', 'position': 2},
                ],
            },
        )

    mock_serpapi(search)
    monkeypatch.setenv('SERPAPI_API_KEY', _TEST_TOKEN)
    tool = serpapi_search_tool(engine='duckduckgo', max_results=1, base_url='https://search.example.com/serpapi')
    assert await _run_search(tool) == [
        {'title': 'First', 'url': 'https://example.com/first', 'snippet': '', 'position': 1}
    ]


@pytest.mark.parametrize('body', [b'', b'{}', b'{"organic_results": []}', b'{"error": ""}'])
async def test_serpapi_search_empty(mock_serpapi: _MockSerpApi, body: bytes):
    mock_serpapi(lambda _: httpx2.Response(200, content=body))
    assert await _run_search(serpapi_search_tool(_TEST_TOKEN)) == []


async def test_serpapi_search_successful_no_results(mock_serpapi: _MockSerpApi):
    mock_serpapi(
        lambda _: httpx2.Response(
            200,
            json={
                'search_metadata': {'status': 'Success'},
                'search_information': {'organic_results_state': 'Fully empty'},
                'error': "Google hasn't returned any results for this query.",
            },
        )
    )
    assert await _run_search(serpapi_search_tool(_TEST_TOKEN)) == []


@pytest.mark.parametrize(
    ('status', 'message'),
    [(401, r'failed \(HTTP 401\)'), (429, r'failed \(HTTP 429\)'), (200, 'returned a search error')],
)
async def test_serpapi_search_redacts_errors(mock_serpapi: _MockSerpApi, status: int, message: str):
    mock_serpapi(lambda _: httpx2.Response(status, json={'error': f'Rejected {_TEST_TOKEN}'}))
    with pytest.raises(RuntimeError, match=message) as exc:
        await _run_search(serpapi_search_tool(_TEST_TOKEN))
    traceback = ''.join(format_exception(exc.value))
    assert _TEST_TOKEN not in traceback
    assert quote_plus(_TEST_TOKEN) not in traceback
    assert 'api_key=' not in traceback


async def test_serpapi_search_redacts_transport_error(mock_serpapi: _MockSerpApi):
    def search(request: httpx2.Request) -> httpx2.Response:
        raise httpx2.ConnectError(request.url.raw_path.decode('ascii'), request=request)

    mock_serpapi(search)
    with pytest.raises(RuntimeError, match='SerpApi search request failed') as exc:
        await _run_search(serpapi_search_tool(_TEST_TOKEN))
    assert exc.value.__context__ is None


@pytest.mark.parametrize('body', [b'not JSON', b'{"organic_results": [{}]}', b'{"organic_results": "x"}'])
async def test_serpapi_search_invalid_response(mock_serpapi: _MockSerpApi, body: bytes):
    mock_serpapi(lambda _: httpx2.Response(200, content=body))
    with pytest.raises(RuntimeError, match='SerpApi returned an invalid search response'):
        await _run_search(serpapi_search_tool(_TEST_TOKEN))


def test_serpapi_search_missing_api_key(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.delenv('SERPAPI_API_KEY', raising=False)
    with pytest.raises(ValueError, match='SERPAPI_API_KEY'):
        serpapi_search_tool()


def test_serpapi_search_invalid_max_results():
    with pytest.raises(ValueError, match='max_results must be positive'):
        serpapi_search_tool('k', max_results=0)
