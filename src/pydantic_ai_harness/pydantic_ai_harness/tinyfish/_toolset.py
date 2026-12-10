"""TinyFish toolset -- gives agents web search and page retrieval backed by the TinyFish API."""

from __future__ import annotations

import os
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Protocol

import httpx2
from typing_extensions import TypedDict

from pydantic_ai.exceptions import ModelRetry, UserError
from pydantic_ai.messages import ToolReturn
from pydantic_ai.tools import AgentDepsT
from pydantic_ai.toolsets import FunctionToolset
from pydantic_ai_harness._durable import ToolOperation, raise_retry
from pydantic_ai_harness._json_api import JsonApiClient, MalformedResponse, recoverable
from pydantic_ai_harness._output import one_line, truncate_head_within, validated_budget
from pydantic_ai_harness._typeguards import is_mapping, is_object_list

TINYFISH_DEFAULT_MAX_RESULTS = 5
"""Number of results `web_search` returns per query unless configured."""

TINYFISH_MAX_RESULTS = 10
"""The most results one TinyFish search returns: a page of results holds at most 10."""


class TinyFishSource(TypedDict):
    """One source behind a tool result, carried in `ToolReturn.metadata['sources']`."""

    url: str
    title: str | None


class TinyFishClient(Protocol):
    """The subset of the TinyFish API that `TinyFishSearchToolset` calls.

    Any object with these two methods can back the toolset. Pass one via
    `TinyFishSearch.client` to configure authentication or the base URLs
    explicitly, or to substitute a fake in tests.
    """

    async def search(self, query: str) -> Sequence[Mapping[str, object]]:
        """Search the web and return the raw result objects of the first page."""
        ...  # pragma: no cover

    async def fetch(self, url: str) -> Mapping[str, object]:
        """Read one page and return the raw response payload, with its `results` and `errors` lists."""
        ...  # pragma: no cover


class _FetchApi(JsonApiClient):
    _DEFAULT_BASE_URL = 'https://api.fetch.tinyfish.ai'
    _BASE_URL_ENV = 'TINYFISH_FETCH_API_URL'
    _TIMEOUT_SECONDS = 60.0


class HttpTinyFishClient(JsonApiClient):
    """The default `TinyFishClient`, talking to the TinyFish Search and Fetch APIs over `httpx2`.

    TinyFish needs an API key, sent in the `X-API-Key` header of every request.
    Search and Fetch are separate services with their own hosts, so each has
    its own base URL.
    """

    _DEFAULT_BASE_URL = 'https://api.search.tinyfish.ai'
    _BASE_URL_ENV = 'TINYFISH_SEARCH_API_URL'
    # Fetch renders each page in a browser, so the deadline leaves room for a slow page.
    _TIMEOUT_SECONDS = 60.0
    _API_KEY_ENV = 'TINYFISH_API_KEY'
    _CLIENT_NAME = 'pydantic-ai-harness'

    def __init__(
        self,
        *,
        api_key: str | None = None,
        base_url: str | None = None,
        fetch_base_url: str | None = None,
        http_client: httpx2.AsyncClient | None = None,
    ) -> None:
        """Configure the client.

        Args:
            api_key: The TinyFish API key. Defaults to the `TINYFISH_API_KEY`
                environment variable. Create one at
                https://agent.tinyfish.ai/api-keys.
            base_url: The Search API base URL. Defaults to the
                `TINYFISH_SEARCH_API_URL` environment variable, then to the
                hosted API.
            fetch_base_url: The Fetch API base URL. Defaults to the
                `TINYFISH_FETCH_API_URL` environment variable, then to the
                hosted API. Both base URLs must be `https`, or plain `http`
                against loopback, with no query, fragment, or credentials.
            http_client: The `httpx2.AsyncClient` to send every request through,
                to reuse connections or to configure a proxy, TLS, or a retrying
                transport. Its own timeouts apply, alongside the 60-second
                deadline on each request. It stays open; closing it is up to
                you. Defaults to a new client for each request, closed when the
                request ends.

        Raises:
            UserError: If there is no API key, or it contains whitespace or
                control characters, or a base URL is not acceptable.
        """
        key = (api_key if api_key is not None else os.environ.get(self._API_KEY_ENV, '')).strip()
        if not key:
            raise UserError(
                f'Set `{self._API_KEY_ENV}` or pass `api_key` to use TinyFish; '
                'create a key at https://agent.tinyfish.ai/api-keys'
            )
        # HTTPX echoes a header value it can't send in its error, which would carry the key into a retry prompt.
        if any(char.isspace() or not char.isprintable() for char in key):
            source = '`api_key`' if api_key is not None else f'`{self._API_KEY_ENV}`'
            raise UserError(f'{source} must not contain whitespace or control characters')
        headers = {'X-API-Key': key, 'X-TF-Client-Name': self._CLIENT_NAME}
        super().__init__(base_url=base_url, http_client=http_client, headers=headers)
        self._fetch_api = _FetchApi(base_url=fetch_base_url, http_client=http_client, headers=headers)

    async def search(self, query: str) -> list[dict[str, object]]:
        """Search the web via `GET /?query=...` on the Search API."""
        found = await self._request('GET', '/', params={'query': query})
        results = self._string_keyed(found).get('results')
        if not is_object_list(results):
            # TinyFish always sends `results` with a 2xx, so a body without the
            # list is a gateway or proxy answering, not an empty search.
            raise MalformedResponse('`results` is missing or not a list')
        # `_string_keyed` maps anything that is not an object to `{}`, so filtering
        # on the result drops non-object entries without a second check.
        return [mapped for mapped in (self._string_keyed(entry) for entry in results) if mapped]

    async def fetch(self, url: str) -> dict[str, object]:
        """Read one page as markdown via `POST /` on the Fetch API."""
        page = await self._fetch_api._request('POST', '/', payload={'urls': [url], 'format': 'markdown'})
        payload = self._string_keyed(page)
        if not is_object_list(payload.get('results')) and not is_object_list(payload.get('errors')):
            # Fetch answers every URL in `results` or `errors`, so a 2xx with
            # neither list is not Fetch's answer.
            raise MalformedResponse('`results` and `errors` are missing or not lists')
        return payload


@dataclass(frozen=True)
class TinyFishSearchOperations:
    """The durable operations a `TinyFishSearch` capability runs its toolset's TinyFish requests through."""

    web_search: ToolOperation
    get_page: ToolOperation


class TinyFishSearchToolset(FunctionToolset[AgentDepsT]):
    """Gives an agent web research tools backed by the TinyFish API.

    `web_search` surveys the web and returns results with a short excerpt of
    each page, and `get_page` reads one specific URL in a browser and returns
    it as markdown.

    Each tool returns a `ToolReturn` whose `return_value` is the text the model
    sees and whose `metadata['sources']` lists the result URLs and titles
    (`TinyFishSource` dicts), so applications can render citations from
    `ToolReturnPart.metadata` without parsing the text.

    `web_search` keeps the first `max_results` results and trims each excerpt
    to `max_snippet_chars`, and `get_page` truncates at `max_page_chars` with a
    marker so the model knows the page continued; a budget too small to hold
    the marker ends the page with `…` instead. All three bounds are validated
    here as well as by `TinyFishSearch`.

    `TinyFishSearch` passes `operations` so that each tool's TinyFish request
    runs as one of its durable operations, whose result durable execution
    records instead of making the request again on recovery.
    """

    # Titles and URLs come from third-party pages, so they are bounded like
    # excerpts. A cut URL would name a different page, and one with its inner
    # whitespace collapsed names none, so a result whose URL is longer or has
    # whitespace inside is dropped instead.
    _MAX_TITLE_CHARS = 300
    _MAX_URL_CHARS = 2048

    def __init__(
        self,
        *,
        client: TinyFishClient | None,
        max_results: int = TINYFISH_DEFAULT_MAX_RESULTS,
        max_snippet_chars: int,
        max_page_chars: int,
        id: str | None = None,
        operations: TinyFishSearchOperations | None = None,
    ) -> None:
        """Configure the tools.

        Args:
            client: The TinyFish client the tools call. `None` uses an
                `HttpTinyFishClient` configured from the `TINYFISH_API_KEY`,
                `TINYFISH_SEARCH_API_URL` and `TINYFISH_FETCH_API_URL`
                environment variables.
            max_results: Number of results `web_search` returns, from 1 to 10.
            max_snippet_chars: Maximum characters of excerpt `web_search`
                returns per result.
            max_page_chars: Maximum characters of page text `get_page` returns,
                truncation marker included.
            id: An optional unique ID for the toolset, which durable execution
                needs to identify it.
            operations: The durable operations each tool's TinyFish request
                runs through. `None` makes the request directly.

        Raises:
            ValueError: If a budget is not a positive integer, or
                `max_results` is above 10.
            UserError: If `client` is `None` and no API key is configured.
        """
        super().__init__(id=id)
        # `TinyFishSearch` validates these at construction, but the toolset is
        # public too, so a direct caller gets the same guarantee. Validated
        # before the client is built, so a bad budget fails on its own terms.
        self._max_results = validated_budget('max_results', max_results, limit=TINYFISH_MAX_RESULTS)
        self._max_snippet_chars = validated_budget('max_snippet_chars', max_snippet_chars)
        self._max_page_chars = validated_budget('max_page_chars', max_page_chars)
        self._client: TinyFishClient = client if client is not None else HttpTinyFishClient()
        self._operations = operations
        self.add_function(self.web_search, name='web_search')
        self.add_function(self.get_page, name='get_page')

    @staticmethod
    def _source_list(sources: Mapping[str, str | None]) -> list[TinyFishSource]:
        """Convert a `url -> title` mapping into the metadata `sources` list."""
        return [{'url': url, 'title': title} for url, title in sources.items()]

    @recoverable('TinyFish')
    async def web_search(self, query: str) -> ToolReturn[str]:
        """Search the web and return matching pages, each with a short excerpt.

        Args:
            query: The search query. Natural-language questions and keyword
                queries both work.

        Returns:
            The matching pages, each with title, URL, and an excerpt.
        """
        if self._operations is not None:
            return raise_retry(await self._operations.web_search(query))
        found = await self._client.search(query)
        results = [
            (url, result)
            for result in found
            if (url := str(result.get('url') or '').strip())
            and len(url) <= self._MAX_URL_CHARS
            and not any(char.isspace() for char in url)
        ]
        results = results[: self._max_results]
        if not results:
            return ToolReturn(f'No results found for {query!r}.', metadata={'sources': []})

        lines: list[str] = []
        sources: dict[str, str | None] = {}
        for index, (url, result) in enumerate(results, start=1):
            title = one_line(str(result.get('title') or ''))[: self._MAX_TITLE_CHARS] or None
            sources[url] = title
            lines.append(f'{index}. {title or url}\n   {url}')
            excerpt = one_line(str(result.get('snippet') or ''))[: self._max_snippet_chars]
            if excerpt:
                lines.append(f'   {excerpt}')

        return ToolReturn('\n'.join(lines), metadata={'sources': self._source_list(sources)})

    @recoverable('TinyFish')
    async def get_page(self, url: str) -> ToolReturn[str]:
        """Read one web page in a browser and return its content as markdown.

        Args:
            url: The absolute URL of the page to read.

        Returns:
            The page content as markdown, truncated to the configured budget.
        """
        if self._operations is not None:
            return raise_retry(await self._operations.get_page(url))
        payload = await self._client.fetch(url)
        page = _first_mapping(payload.get('results'))
        content = str(page.get('text') or '')
        if not content:
            error = _first_mapping(payload.get('errors'))
            if reason := one_line(str(error.get('error') or ''))[:200]:
                status = error.get('status')
                suffix = f' (HTTP {status})' if isinstance(status, int) else ''
                raise ModelRetry(f'TinyFish could not read {url!r}: {reason}{suffix}. Try a different URL.')
            raise ModelRetry(f'No readable content at {url!r}. Try a different URL.')

        page_text = truncate_head_within(content, self._max_page_chars)
        title = page.get('title') or None
        resolved = str(page.get('final_url') or page.get('url') or url)
        return ToolReturn(page_text, metadata={'sources': self._source_list({resolved: str(title) if title else None})})


def _first_mapping(entries: object) -> Mapping[object, object]:
    """The first entry of a Fetch `results` or `errors` list when it is an object, else an empty mapping."""
    if is_object_list(entries) and entries and is_mapping(first := entries[0]):
        return first
    return {}
