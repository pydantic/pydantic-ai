"""Exa search capability that gives an agent web research tools."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import KW_ONLY, dataclass, field
from functools import cached_property
from typing import TYPE_CHECKING

from pydantic_ai.capabilities import AbstractCapability, durable_operation
from pydantic_ai.capabilities.abstract import DeferLoading
from pydantic_ai.messages import ToolReturn
from pydantic_ai.native_tools import AbstractNativeTool
from pydantic_ai.tools import AgentDepsT, Tool
from pydantic_ai_harness._combine import one_per_id
from pydantic_ai_harness._durable import RetryRequest, retry_as_result
from pydantic_ai_harness._warn import positional_args_deprecated, warn_argument_renamed
from pydantic_ai_harness._web_search import native_web_search
from pydantic_ai_harness.exa._toolset import (
    EXA_DEFAULT_MAX_RESULTS,
    EXA_DEFAULT_TOOLS,
    EXA_MAX_NUM_RESULTS,
    EXA_MAX_PAGE_TEXT_CHARS,
    ExaClient,
    ExaSearchOperations,
    ExaSearchToolset,
    default_client,
    exa_tools,
)

if TYPE_CHECKING:
    from pydantic_ai._instructions import AgentInstructions

_INSTRUCTIONS = (
    'You have web research tools backed by the Exa search API. Start broad: use `web_search` '
    'to survey several sources on a topic, then use `get_page` to read the most promising '
    'URLs in full before drawing conclusions. Prefer primary sources, and cite the URLs of '
    'the pages you relied on in your answer.'
)

_DEEP_INSTRUCTIONS_SUFFIX = (
    ' For questions that need synthesis across many sources, escalate to `deep_search`: it runs '
    'a full research pass in a single call, so save it for the questions that deserve that depth.'
)


@positional_args_deprecated(
    'max_results',
    'max_text_chars',
    'text_summary',
    'include_deep_search',
    'include_domains',
    'exclude_domains',
    'guidance',
    'client',
    'native',
)
@dataclass
class ExaSearch(AbstractCapability[AgentDepsT]):
    """Web research for agents, backed by the [Exa](https://exa.ai) search API.

    Adds two tools: `web_search`, which returns search results with their most
    relevant excerpts, and `get_page`, which retrieves the full text of a
    specific URL. Set `text_summary` to have `web_search` also return a
    synthesized text summary with the results. Name `deep_search` in `tools`
    to also expose it: it runs Exa's multi-step deep search and
    returns a synthesized, cited answer in one tool call.

    ```python
    from pydantic_ai import Agent
    from pydantic_ai_harness.exa import ExaSearch

    agent = Agent('anthropic:claude-sonnet-4-6', capabilities=[ExaSearch()])
    ```

    Authentication comes from the `EXA_API_KEY` environment variable by
    default; pass `client` to configure it explicitly.

    Each tool's Exa request runs as a durable operation, so under durable
    execution a recovered run reuses the recorded result instead of making the
    request again.
    """

    _: KW_ONLY
    max_results: int = EXA_DEFAULT_MAX_RESULTS
    """Number of results `web_search` returns per query (1 to 100, the Exa API range)."""

    max_text_chars: int = 10_000
    """Maximum characters of page text `get_page` returns (1 to 10,000, the Exa API range).

    One character of headroom above the cap is requested from Exa so local
    truncation can detect a longer page and append a truncation marker. At the
    API ceiling of 10,000 no headroom exists, so the marker cannot fire there.
    """

    text_summary: bool | str = False
    """Have `web_search` also return a synthesized text summary above the results.

    When enabled, each `web_search` call requests Exa's plain-text output
    schema, so the response carries a short summary synthesized from the
    results in addition to the result list. Pass a string to describe the
    desired summary format (it is sent as the schema's `description`), or
    `True` for an unconstrained summary. The tool's return shape is unchanged:
    the summary is prepended as a `Summary:` line when Exa returns one.
    """

    tools: Sequence[str] = EXA_DEFAULT_TOOLS
    """The tools to register: `'web_search'` and `'get_page'`, and optionally `'deep_search'`.

    Deep search (Exa search `type='deep'`) runs a multi-step agentic search
    and synthesizes a cited answer in one call. Each call invests more time
    and search depth than `web_search`, and the
    model decides when to invoke tools, so that investment is opt-in rather
    than the default.
    """

    include_deep_search: bool | None = None
    """Deprecated: name `'deep_search'` in `tools` instead."""

    include_domains: Sequence[str] = field(default_factory=list[str])
    """If non-empty, search results only come from these domains (allowlist).

    Applies to `web_search` and `deep_search`, not `get_page`, which reads any
    URL the model passes. Mutually exclusive with `exclude_domains`.
    """

    exclude_domains: Sequence[str] = field(default_factory=list[str])
    """Search results never come from these domains (denylist).

    Applies to `web_search` and `deep_search`, not `get_page`. Mutually
    exclusive with `include_domains`.
    """

    guidance: str | None = None
    """Custom research guidance for the system prompt.

    Leave as `None` for the default guidance (which adapts to
    `deep_search` being in `tools`), or set `''` to contribute no instructions at all.
    """

    client: ExaClient | None = None
    """Exa client to use; when `None`, a default client wrapping `exa_py.AsyncExa` is built from `EXA_API_KEY`.

    Any object satisfying the `ExaClient` protocol works: use it to pass an API
    key explicitly, point at a different base URL, or substitute a fake in tests.
    """

    native: bool = False
    """Use the model's native web search where it has one, with Exa's `web_search` as the fallback.

    When enabled, the capability also adds the provider's native web search
    tool, and Exa's `web_search` is only sent to models that do not support it,
    so the two never share a request. `get_page` and `deep_search` stay Exa's
    on every model. `include_domains` and `exclude_domains` are passed to the
    native tool as `allowed_domains` and `blocked_domains`, and a model whose
    native search can't apply them (such as Gemini) gets Exa's `web_search`
    instead. `max_results` and `text_summary` only apply to Exa's search.

    To use Exa as the fallback of a core `WebSearch` instead, with its native
    options and no `get_page`, pass `WebSearch(local=ExaSearch().web_search_tool())`.
    """

    id: str | None = 'exa_search'
    """Stable identity for durable execution, which records each Exa request under it."""

    num_results: int | None = None
    """Deprecated: renamed to `max_results`."""

    def __post_init__(self) -> None:
        """Validate configuration against the Exa API's documented bounds."""
        if self.num_results is not None:
            if self.max_results != EXA_DEFAULT_MAX_RESULTS:
                raise TypeError('Pass `max_results` only: `num_results` is its deprecated name.')
            warn_argument_renamed('ExaSearch', 'num_results', 'max_results', stacklevel=4)
            self.max_results, self.num_results = self.num_results, None
        self.tools = exa_tools('ExaSearch', self.include_deep_search, self.tools, stacklevel=4)
        self.include_deep_search = None
        if not 1 <= self.max_results <= EXA_MAX_NUM_RESULTS:
            raise ValueError(f'max_results must be between 1 and {EXA_MAX_NUM_RESULTS}, got {self.max_results}')
        if not 1 <= self.max_text_chars <= EXA_MAX_PAGE_TEXT_CHARS:
            raise ValueError(
                f'max_text_chars must be between 1 and {EXA_MAX_PAGE_TEXT_CHARS}, got {self.max_text_chars}'
            )
        if self.include_domains and self.exclude_domains:
            raise ValueError('Specify include_domains or exclude_domains, not both.')

    def get_instructions(self) -> AgentInstructions[AgentDepsT] | None:
        """Static research guidance: search wide, read the promising pages in full, cite URLs.

        When `tools` names `deep_search`, the default guidance also covers
        when to escalate to `deep_search`. A non-`None` `guidance` replaces the
        default; `''` disables instructions entirely.
        """
        if self.guidance is not None:
            return self.guidance or None
        instructions = _INSTRUCTIONS
        if 'deep_search' in self.tools:
            instructions += _DEEP_INSTRUCTIONS_SUFFIX
        return instructions

    @classmethod
    def combine(cls, capabilities: Sequence[AbstractCapability[AgentDepsT]]) -> AbstractCapability[AgentDepsT]:
        """Two under one `id` are one configuration stated twice; two that disagree raise rather than merge."""
        return one_per_id(capabilities)

    def get_toolset(self) -> ExaSearchToolset[AgentDepsT]:
        """Build the toolset providing `web_search`, `get_page`, and the optional `deep_search` tool."""
        return self._build_toolset(
            id=self.id,
            operations=ExaSearchOperations(
                web_search=self._web_search, get_page=self._get_page, deep_search=self._deep_search
            ),
        )

    @durable_operation('web_search')
    async def _web_search(self, query: str) -> ToolReturn[str] | RetryRequest:
        return await retry_as_result(self._requests.web_search(query))

    @durable_operation('get_page')
    async def _get_page(self, url: str) -> ToolReturn[str] | RetryRequest:
        return await retry_as_result(self._requests.get_page(url))

    @durable_operation('deep_search')
    async def _deep_search(self, question: str) -> ToolReturn[str] | RetryRequest:
        return await retry_as_result(self._requests.deep_search(question))

    @cached_property
    def _client(self) -> ExaClient:
        return self.client if self.client is not None else default_client()

    @cached_property
    def _requests(self) -> ExaSearchToolset[AgentDepsT]:
        """The toolset whose tools make the Exa requests that the durable operations run."""
        return self._build_toolset()

    def _build_toolset(
        self, *, id: str | None = None, operations: ExaSearchOperations | None = None
    ) -> ExaSearchToolset[AgentDepsT]:
        return ExaSearchToolset[AgentDepsT](
            client=self._client,
            max_results=self.max_results,
            max_text_chars=self.max_text_chars,
            tools=self.tools,
            include_domains=self.include_domains,
            exclude_domains=self.exclude_domains,
            text_summary=self.text_summary,
            defer_to_native=self.native,
            id=id,
            operations=operations,
        )

    def get_native_tools(self) -> Sequence[AbstractNativeTool]:
        """The native web search tool, when `native` is set."""
        return [native_web_search(self.include_domains, self.exclude_domains)] if self.native else []

    def web_search_tool(self) -> Tool[AgentDepsT]:
        """Exa's `web_search` on its own, configured from this capability, to pass as `WebSearch(local=...)`."""
        return Tool[AgentDepsT](self.get_toolset().web_search, name='web_search')

    def web_fetch_tool(self) -> Tool[AgentDepsT]:
        """Exa's `get_page` as a `web_fetch` tool, configured from this capability, to pass as `WebFetch(local=...)`."""
        return Tool[AgentDepsT](self.get_toolset().get_page, name='web_fetch')

    @classmethod
    def from_spec(
        cls,
        *,
        max_results: int = EXA_DEFAULT_MAX_RESULTS,
        max_text_chars: int = 10_000,
        text_summary: bool | str = False,
        tools: Sequence[str] = EXA_DEFAULT_TOOLS,
        include_domains: Sequence[str] = (),
        exclude_domains: Sequence[str] = (),
        guidance: str | None = None,
        native: bool = False,
        id: str | None = 'exa_search',
        description: str | None = None,
        defer_loading: DeferLoading = False,
        num_results: int | None = None,
        include_deep_search: bool | None = None,
    ) -> ExaSearch[AgentDepsT]:
        """Construct the capability from serializable spec options.

        The `client` field is not spec-serializable, so spec-loaded instances
        always build the default client, which wraps `exa_py.AsyncExa`, from `EXA_API_KEY`.
        """
        return cls(
            max_results=max_results,
            max_text_chars=max_text_chars,
            text_summary=text_summary,
            tools=tools,
            include_domains=list(include_domains),
            exclude_domains=list(exclude_domains),
            guidance=guidance,
            native=native,
            id=id,
            description=description,
            defer_loading=defer_loading,
            num_results=num_results,
            include_deep_search=include_deep_search,
        )
