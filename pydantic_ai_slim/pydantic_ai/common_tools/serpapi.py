import os
from dataclasses import KW_ONLY, dataclass
from itertools import islice
from typing import Any

import httpx2
from pydantic import SecretStr, TypeAdapter, ValidationError
from typing_extensions import TypedDict

from pydantic_ai._http import create_async_httpx2_client
from pydantic_ai.tools import Tool

__all__ = ('serpapi_search_tool',)


class SerpApiSearchResult(TypedDict):
    """A SerpApi organic search result."""

    title: str
    """The title of the search result."""
    url: str
    """The URL of the search result."""
    snippet: str
    """A short description of the search result, or an empty string if unavailable."""
    position: int
    """The position of the result in the organic search results."""


serpapi_search_ta = TypeAdapter(list[SerpApiSearchResult])


class _SerpApiURL(httpx2.URL):
    def __init__(self, url: httpx2.URL, api_key: SecretStr) -> None:
        super().__init__(url)
        self._api_key = api_key

    @property
    def raw_path(self) -> bytes:
        # Only the transport's request target carries the key; HTTPX2 logs the printable URL.
        return self.copy_set_param('api_key', self._api_key.get_secret_value()).raw_path


@dataclass
class SerpApiSearchTool:
    """The SerpApi search tool."""

    api_key: SecretStr
    """The SerpApi API key."""

    _: KW_ONLY

    engine: str
    """The SerpApi search engine."""
    max_results: int
    """The maximum number of results to return."""
    base_url: str
    """The SerpApi search endpoint."""

    async def __call__(self, query: str) -> list[SerpApiSearchResult]:
        """Searches SerpApi for the given query and returns the organic results.

        Args:
            query: The search query to execute with SerpApi.

        Returns:
            The organic search results.
        """
        response = await self._search(query)
        if not response.is_success:
            raise RuntimeError(f'SerpApi search failed (HTTP {response.status_code}).')
        if not response.content:
            return []

        try:
            payload: dict[str, Any] | None = response.json()
        except ValueError:
            payload = None
        if isinstance(payload, dict):
            if payload.get('error'):
                metadata: dict[str, Any] = payload.get('search_metadata', {})
                information: dict[str, Any] = payload.get('search_information', {})
                # SerpApi also sets `error` when a search succeeds but finds no results.
                if (
                    isinstance(metadata, dict)
                    and metadata.get('status') == 'Success'
                    and isinstance(information, dict)
                    and information.get('organic_results_state') == 'Fully empty'
                ):
                    return []
                raise RuntimeError('SerpApi returned a search error.')
            results: list[dict[str, Any]] = payload.get('organic_results', [])
            if isinstance(results, list):
                try:
                    return serpapi_search_ta.validate_python(
                        {
                            'title': result['title'],
                            'url': result['link'],
                            'snippet': result.get('snippet') or '',
                            'position': result['position'],
                        }
                        for result in islice(results, self.max_results)
                    )
                except (KeyError, TypeError, ValidationError):
                    pass
        raise RuntimeError('SerpApi returned an invalid search response.')

    async def _search(self, query: str) -> httpx2.Response:
        try:
            async with create_async_httpx2_client(timeout=30) as client:
                request = client.build_request(
                    'GET',
                    self.base_url,
                    params={'engine': self.engine, 'q': query, 'num': self.max_results, 'source': 'pydantic-ai'},
                )
                request.url = _SerpApiURL(request.url, self.api_key)
                return await client.send(request, follow_redirects=False)
        except (httpx2.HTTPError, httpx2.InvalidURL):
            pass
        # Do not attach the original exception, which can contain the raw request target.
        raise RuntimeError('SerpApi search request failed.')


def serpapi_search_tool(
    api_key: str | None = None,
    *,
    engine: str = 'google',
    max_results: int = 5,
    base_url: str = 'https://serpapi.com/search',
) -> Tool[Any]:
    """Creates a SerpApi search tool.

    Args:
        api_key: The SerpApi API key. If not provided, the `SERPAPI_API_KEY` environment variable is used.
        engine: The SerpApi search engine. Defaults to Google.
        max_results: The maximum number of results to return. Must be positive.
        base_url: The SerpApi search endpoint. Only set this to a trusted URL, as it receives the API key.
    """
    if api_key is None:
        api_key = os.getenv('SERPAPI_API_KEY')
    if not api_key:
        raise ValueError('A SerpApi API key must be provided or set in SERPAPI_API_KEY.')
    if max_results < 1:
        raise ValueError('max_results must be positive.')

    return Tool[Any](
        SerpApiSearchTool(
            api_key=SecretStr(api_key), engine=engine, max_results=max_results, base_url=base_url
        ).__call__,
        name='serpapi_search',
        description='Searches SerpApi for the given query and returns the organic results.',
    )
