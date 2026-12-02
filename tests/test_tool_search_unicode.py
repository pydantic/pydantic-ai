"""Regression tests for Unicode word matching in local keyword tool search (#15835).

The keyword tokenizer used to match `[a-z0-9]+` only, so queries in Cyrillic, Greek,
Turkish or other non-ASCII scripts tokenized to nothing and deferred tools described in
those languages were never discoverable, while accented Latin words were split into single
letters that could cross-match unrelated words. These tests also pin that non-blank
zero-token queries return normally instead of spending a retry; the core ASCII behavior
(word-bounded matching, blank-query retry policy) stays tested in `test_tool_search.py`.
"""

from __future__ import annotations

from typing import Any

import pytest
from inline_snapshot import snapshot

from pydantic_ai import RunContext
from pydantic_ai.capabilities import ToolSearch
from pydantic_ai.models.test import TestModel
from pydantic_ai.toolsets import FunctionToolset
from pydantic_ai.toolsets._tool_search import ToolSearchToolset
from pydantic_ai.usage import RunUsage

_SEARCH_TOOLS_NAME = ToolSearch.function_tool_name


def _build_run_context() -> RunContext[Any]:
    """Build a `RunContext` for unit tests using `TestModel`."""
    return RunContext(
        deps=None,
        model=TestModel(),
        usage=RunUsage(),
        prompt=None,
        messages=[],
        run_step=0,
        capabilities={},
        discovered_tool_names=set(),
    )


@pytest.mark.parametrize(
    ('query', 'description'),
    [
        ('прогноз погоды', 'Получить прогноз погоды для города.'),
        ('ını hava durumu', 'Şehir için hava durumu tahmini.'),
        ('πρόγνωση καιρού', 'Λήψη πρόγνωσης καιρού για μια πόλη.'),
    ],
)
async def test_tool_search_toolset_search_non_ascii_query_finds_deferred_tool(query: str, description: str) -> None:
    """A query in the same non-ASCII language as a deferred tool's description finds it.

    Regression: letters outside ASCII were dropped by the tokenizer, so such queries
    produced no tokens at all and the tool was never discoverable.
    """
    toolset = FunctionToolset()

    @toolset.tool_plain(defer_loading=True, description=description)
    def tool_func() -> str:  # pragma: no cover
        return 'result'

    searchable = ToolSearchToolset(wrapped=toolset)
    ctx = _build_run_context()

    tools = await searchable.get_tools(ctx)
    search_tool = tools[_SEARCH_TOOLS_NAME]

    result = await searchable.call_tool(_SEARCH_TOOLS_NAME, {'queries': [query]}, ctx, search_tool)
    assert result == snapshot({'discovered_tools': [{'name': 'tool_func'}]})


@pytest.mark.parametrize('query', ['---', '!!!', '...'])
async def test_tool_search_toolset_search_no_match_returns_normally_without_retry(query: str) -> None:
    """A non-blank query that tokenizes to nothing is a normal miss, not a retry.

    The docs promise a search that finds no matches returns normally and never spends a
    retry. Only blank (whitespace-only) queries are malformed arguments and still retry.
    """
    toolset = FunctionToolset()

    @toolset.tool_plain(defer_loading=True)
    def get_weather(city: str) -> str:  # pragma: no cover
        """Get the current weather for a city."""
        return 'sunny'

    searchable = ToolSearchToolset(wrapped=toolset)
    ctx = _build_run_context()

    tools = await searchable.get_tools(ctx)
    search_tool = tools[_SEARCH_TOOLS_NAME]

    result = await searchable.call_tool(_SEARCH_TOOLS_NAME, {'queries': [query]}, ctx, search_tool)
    assert result == snapshot(
        {'discovered_tools': [], 'message': 'No matching tools found. The tools you need may not be available.'}
    )


@pytest.mark.parametrize(
    ('query', 'expected_name'),
    [
        ('météo', 'get_weather_meteo'),
        ('été', None),
    ],
)
async def test_tool_search_toolset_search_accented_latin_whole_word_match(
    query: str, expected_name: str | None
) -> None:
    """Accented Latin words stay whole: `météo` matches its own description, while `été`
    no longer reduces to the single letter `t` and cross-matches `météo`."""
    toolset = FunctionToolset()

    @toolset.tool_plain(defer_loading=True)
    def get_weather_meteo() -> str:  # pragma: no cover
        """La météo du jour."""
        return 'météo'

    @toolset.tool_plain(defer_loading=True)
    def get_forecast_pogoda() -> str:  # pragma: no cover
        """Получить прогноз погоды."""
        return 'прогноз'

    searchable = ToolSearchToolset(wrapped=toolset)
    ctx = _build_run_context()

    tools = await searchable.get_tools(ctx)
    search_tool = tools[_SEARCH_TOOLS_NAME]

    result = await searchable.call_tool(_SEARCH_TOOLS_NAME, {'queries': [query]}, ctx, search_tool)
    if expected_name is None:
        assert result == snapshot(
            {'discovered_tools': [], 'message': 'No matching tools found. The tools you need may not be available.'}
        )
    else:
        assert result == snapshot({'discovered_tools': [{'name': expected_name}]})


async def test_tool_search_toolset_search_casefolded_non_ascii_match() -> None:
    """Matching casefolds: an uppercase Cyrillic query matches a lowercase description."""
    toolset = FunctionToolset()

    @toolset.tool_plain(defer_loading=True)
    def get_forecast_pogoda() -> str:  # pragma: no cover
        """Получить прогноз погоды."""
        return 'прогноз'

    searchable = ToolSearchToolset(wrapped=toolset)
    ctx = _build_run_context()

    tools = await searchable.get_tools(ctx)
    search_tool = tools[_SEARCH_TOOLS_NAME]

    result = await searchable.call_tool(_SEARCH_TOOLS_NAME, {'queries': ['ПРОГНОЗ']}, ctx, search_tool)
    assert result == snapshot({'discovered_tools': [{'name': 'get_forecast_pogoda'}]})
