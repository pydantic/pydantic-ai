import functools
from dataclasses import KW_ONLY, dataclass
from typing import Any

import anyio.to_thread
from pydantic import TypeAdapter
from typing_extensions import TypedDict

from pydantic_ai.tools import Tool

# Empty with the legacy package, so the search then catches nothing.
_ddgs_exceptions: tuple[type[Exception], ...] = ()

try:
    try:
        from ddgs.ddgs import DDGS
        from ddgs.exceptions import DDGSException

        _ddgs_exceptions = (DDGSException,)
    except ImportError:  # Fallback for the legacy `duckduckgo_search` package, which `ddgs` was renamed from.
        from duckduckgo_search import DDGS
except ImportError as _import_error:
    raise ImportError(
        'Please install `ddgs` to use the DuckDuckGo search tool, '
        'you can use the `duckduckgo` optional group — `pip install "pydantic-ai-slim[duckduckgo]"`'
    ) from _import_error

__all__ = ('duckduckgo_search_tool',)


class DuckDuckGoResult(TypedDict):
    """A DuckDuckGo search result."""

    title: str
    """The title of the search result."""
    href: str
    """The URL of the search result."""
    body: str
    """The body of the search result."""


duckduckgo_ta = TypeAdapter(list[DuckDuckGoResult])


@dataclass
class DuckDuckGoSearchTool:
    """The DuckDuckGo search tool."""

    client: DDGS
    """The DuckDuckGo search client."""

    _: KW_ONLY

    max_results: int | None
    """The maximum number of results. If None, returns results only from the first response."""

    async def __call__(self, query: str) -> list[DuckDuckGoResult]:
        """Searches DuckDuckGo for the given query and returns the results.

        Args:
            query: The query to search for.

        Returns:
            The search results. An empty list can also mean that the search engines refused the request.
        """
        search = functools.partial(self.client.text, max_results=self.max_results)
        try:
            results = await anyio.to_thread.run_sync(search, query)
        except _ddgs_exceptions as e:
            # `ddgs` 9.3.0 and later raises when a search finds nothing, with no exception class of its own for it,
            # so match the arguments. A backend's error is wrapped as an exception object, not as this string.
            if e.args != ('No results found.',):
                raise
            return []
        return duckduckgo_ta.validate_python(results)


def duckduckgo_search_tool(duckduckgo_client: DDGS | None = None, max_results: int | None = None):
    """Creates a DuckDuckGo search tool.

    Args:
        duckduckgo_client: The DuckDuckGo search client.
        max_results: The maximum number of results. If None, returns results only from the first response.
    """
    return Tool[Any](
        DuckDuckGoSearchTool(client=duckduckgo_client or DDGS(), max_results=max_results).__call__,
        name='duckduckgo_search',
        description='Searches DuckDuckGo for the given query and returns the results.',
    )
