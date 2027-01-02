"""Tests for the DuckDuckGo search tool."""

from __future__ import annotations

import sys
from collections.abc import Callable
from importlib.machinery import ModuleSpec
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest.mock import Mock
from urllib.parse import urlsplit

import pytest

from pydantic_ai import Agent, common_tools
from pydantic_ai.messages import ToolReturnPart
from pydantic_ai.models.test import TestModel

from .conftest import try_import

with try_import() as imports_successful:
    from ddgs.ddgs import DDGS
    from ddgs.exceptions import DDGSException, TimeoutException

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


async def test_installed_ddgs_search_without_hits_returns_empty_list(monkeypatch: pytest.MonkeyPatch):
    """Not a VCR test: `cassetter` can't intercept `primp`, so every reply is stubbed in the HTTP clients.

    Each reply is a successful one with no hits, not a refusal. The installed `ddgs` may report that by raising,
    which the tool recognizes by the message, so an upgrade of `ddgs` that changes the message must fail here.
    """
    import socket

    import httpx
    import primp

    # Some engines read JSON, and an HTML page would make them fail rather than find nothing.
    json_replies = {
        'en.wikipedia.org': '["query", [], [], []]',
        'grokipedia.com': '{"results": []}',
        'leta.mullvad.net': '{"nodes": [null, null, {"data": [{"items": 1}, []]}]}',
    }

    def reply(method: str, url: str, **kwargs: object) -> SimpleNamespace:
        text = json_replies.get(urlsplit(url).netloc, '<html><body></body></html>')
        return SimpleNamespace(status_code=200, url=url, text=text, content=text.encode())

    primp_client = Mock()
    primp_client.request.side_effect = reply
    connect = Mock(side_effect=AssertionError('`ddgs` sent a request past the stubbed HTTP clients'))

    monkeypatch.setattr(primp, 'Client', Mock(return_value=primp_client))
    monkeypatch.setattr(httpx.Client, 'request', Mock(side_effect=reply))
    monkeypatch.setattr(socket, 'getaddrinfo', connect)
    monkeypatch.setattr(socket.socket, 'connect', connect)

    assert await search(DDGS()) == [[]]
    # Some `ddgs` versions swallow a failed request, so the result alone can't show that one was attempted.
    connect.assert_not_called()


def test_imports_with_legacy_package_without_exceptions_module(monkeypatch: pytest.MonkeyPatch):
    """Not a VCR test: it checks what the tool module imports, and sends no request.

    `duckduckgo_search` releases before 3.9.8 have no `exceptions` module, so the fallback must not need one.
    """

    class LegacyDDGS:
        """A class, as the module's annotations need `DDGS | None` to work."""

    legacy = ModuleType('duckduckgo_search')
    # A traceback through an import of this module reads its spec.
    legacy.__spec__ = ModuleSpec('duckduckgo_search', None)
    monkeypatch.setattr(legacy, 'DDGS', LegacyDDGS, raising=False)
    monkeypatch.setitem(sys.modules, 'ddgs.ddgs', None)
    monkeypatch.setitem(sys.modules, 'duckduckgo_search', legacy)
    monkeypatch.setitem(sys.modules, 'duckduckgo_search.exceptions', None)

    # Run a fresh copy of the module, so the imported one that other tests use stays as it is.
    spec = spec_from_file_location('legacy_duckduckgo', Path(common_tools.__file__).with_name('duckduckgo.py'))
    assert spec is not None and spec.loader is not None
    module = module_from_spec(spec)
    spec.loader.exec_module(module)

    assert module.DDGS is LegacyDDGS
