"""Tests for the DuckDuckGo search tool."""

from __future__ import annotations

from collections.abc import Callable

import pytest

from pydantic_ai import Agent
from pydantic_ai.messages import ToolReturnPart
from pydantic_ai.models.test import TestModel

from .conftest import try_import

with try_import() as imports_successful:
    from ddgs.ddgs import DDGS
    from ddgs.exceptions import DDGSException, TimeoutException
    from ddgs.http_client import HttpClient
    from ddgs.http_client2 import HttpClient2

    from pydantic_ai.common_tools.duckduckgo import duckduckgo_search_tool

pytestmark = pytest.mark.skipif(not imports_successful(), reason='ddgs not installed')


async def search(client: DDGS) -> list[object]:
    """Run an agent that searches once, and return what the search tool gave the model."""
    agent = Agent(TestModel(), tools=[duckduckgo_search_tool(client)])
    result = await agent.run('Search for something')
    return [
        part.content for message in result.all_messages() for part in message.parts if isinstance(part, ToolReturnPart)
    ]


def stub_client(outcome: list[dict[str, str]] | Exception) -> DDGS:
    class StubDDGS(DDGS):
        def text(self, query: str, **kwargs: object) -> list[dict[str, str]]:
            if isinstance(outcome, Exception):
                raise outcome
            return outcome

    return StubDDGS()


@pytest.mark.parametrize(
    'results',
    [[], [{'title': 'Title', 'href': 'https://example.com', 'body': 'Body'}]],
    ids=['empty', 'one_result'],
)
async def test_client_results_are_returned(results: list[dict[str, str]]):
    """Not a VCR test: the search client is a stub."""
    assert await search(stub_client(results)) == [results]


async def test_no_results_error_returns_empty_list():
    """Not a VCR test: the search client is a stub."""
    assert await search(stub_client(DDGSException('No results found.'))) == [[]]


@pytest.mark.parametrize(
    'make_error',
    [
        lambda: TimeoutException('operation timed out'),
        lambda: DDGSException(ConnectionError('connection refused')),
        lambda: DDGSException(Exception('No results found.')),
        lambda: ConnectionError('No results found.'),
    ],
    ids=['timeout', 'connection_error', 'backend_error_with_same_text', 'other_class_with_same_text'],
)
async def test_other_errors_propagate(make_error: Callable[[], Exception]):
    """Not a VCR test: the search client is a stub."""
    error = make_error()
    with pytest.raises(type(error)) as exc_info:
        await search(stub_client(error))
    assert exc_info.value is error


async def test_installed_ddgs_reports_no_results_with_the_matched_message(monkeypatch: pytest.MonkeyPatch):
    """Not a VCR test: every HTTP reply is stubbed inside `ddgs`, whose main client `cassetter` can't intercept.

    The tool matches on the exception message, so an upgrade of `ddgs` that changes it must fail here.
    """

    class RefusedResponse:
        status_code = 429
        text = ''
        content = b''

    def refuse(*args: object, **kwargs: object) -> RefusedResponse:
        return RefusedResponse()

    monkeypatch.setattr(HttpClient, 'request', refuse)
    monkeypatch.setattr(HttpClient2, 'request', refuse)

    with pytest.raises(DDGSException) as exc_info:
        DDGS().text('query')
    assert exc_info.value.args == ('No results found.',)
    assert await search(DDGS()) == [[]]
