"""Tool search toolset and strategy types.

`ToolSearchToolset` wraps another toolset to support discovery of tools marked with
`defer_loading=True`. It settles the one question that doesn't depend on which model
serves the request — is this tool *searchable*? — and leaves the rest to
[`Model.prepare_request`][pydantic_ai.models.Model.prepare_request], which can't be
decided here because the model isn't known yet (think `FallbackModel`).

The two questions a deferred tool raises are kept apart:

* **Hidden until revealed** — true of every deferred tool. Carried by the authored
  `defer_loading` value, which stays set for the whole run, with current visibility
  travelling separately on `ModelRequestParameters.revealed_tool_names`.
* **Member of the searchable corpus** — carried by `with_native='tool_search'`, and set
  only on deferred tools no on-demand capability gates. A capability-gated tool becomes
  available by loading its capability, never by querying for it.

`Model.prepare_request` then decides, per model, how each hidden tool reaches the wire:

* Where the provider can declare a tool but withhold its schema, hidden tools stay in
  `tools` behind the provider's deferral flag (Anthropic `defer_loading`, OpenAI
  Responses `defer_loading`) and a reveal unlocks them in place, leaving `tools`
  byte-identical across the reveal.
* Otherwise hidden tools are kept off the wire entirely and arrive when they're revealed
  — as a full declaration on providers with a mid-conversation reveal item, or simply as
  a new `tools` entry where there's no such item.

`search_tools`, the local discovery function, carries `unless_native='tool_search'`
and is dropped by the adapter when the builtin is supported. When the capability commits
to a named-native strategy with no local equivalent (`'bm25'`/`'regex'`) the toolset is
constructed with `enable_fallback=False` and `search_tools` is not emitted at all — that
way `_resolve_request_tools` raises on providers that can't honor the builtin, and
the wire stays clean (just the native tool) on those that can.
"""

from __future__ import annotations

import inspect
import re
from bisect import bisect_left, insort
from collections import Counter
from collections.abc import Iterator, Sequence
from copy import deepcopy
from dataclasses import dataclass, field
from functools import cache
from heapq import nlargest
from typing import Annotated, Any, assert_never

from pydantic import Field, TypeAdapter, ValidationError
from typing_extensions import TypedDict

from .._deferred_capabilities import CAPABILITY_LOAD_KIND, unloaded_reveals
from .._run_context import AgentDepsT, RunContext
from .._tool_search import _NO_MATCHES_MESSAGE, TOOL_SEARCH_KIND  # pyright: ignore[reportPrivateUsage]
from ..exceptions import ModelRetry, UserError
from ..messages import (
    ModelMessage,
    ModelRequest,
    ModelResponse,
    NativeToolSearchReturnPart,
    ToolAvailabilityDeltaPart,
    ToolReturnPart,
    ToolSearchReturnPart,
    _names_client_tools,  # pyright: ignore[reportPrivateUsage]
    post_compaction_window,
)
from ..native_tools._tool_search import (
    TOOL_SEARCH_FUNCTION_TOOL_NAME,
    ToolSearchFunc,
    ToolSearchMatch,
    ToolSearchReturnContent,
    ToolSearchTool,
)
from ..tools import (
    Tool,
    ToolAnnotations,
    ToolDefinition,
    ToolSelector,
    _copy_tool_def_with,  # pyright: ignore[reportPrivateUsage]
    _copy_tool_def_with_native,  # pyright: ignore[reportPrivateUsage]
    matches_tool_selector,
)
from ._capability_owned import is_gated_by_deferred_capability
from .abstract import ToolsetTool, _copy_tool_with_def  # pyright: ignore[reportPrivateUsage]
from .combined import _CombinedToolsetTool, _new_combined_toolset_tool  # pyright: ignore[reportPrivateUsage]
from .wrapper import WrapperToolset

_SEARCH_TOOLS_NAME = TOOL_SEARCH_FUNCTION_TOOL_NAME
_TOOL_SEARCH_BUILTIN_ID = ToolSearchTool.kind

_LEGACY_DISCOVERED_TOOLS_METADATA_KEY = 'discovered_tools'

# The framework's own discovery tools; `ToolSearch(tools=...)` never defers them.
_FRAMEWORK_TOOL_KINDS = frozenset({TOOL_SEARCH_KIND.id, CAPABILITY_LOAD_KIND.id})


class _LegacyDiscoveryMetadata(TypedDict):
    """Pre-typed-content metadata sideband shape.

    Earlier versions stashed discovered tool names on
    `ToolReturnPart.metadata['discovered_tools']` instead of on the typed `content`.
    Validating against this shape via Pydantic keeps the legacy reader honest about
    what it accepts; new writes always go through the typed content.
    """

    discovered_tools: list[str]


_LEGACY_METADATA_TA = TypeAdapter(_LegacyDiscoveryMetadata)


_MAX_SEARCH_RESULTS = 10
# Latin letters and ASCII digits form one class and all other word characters the other, so a Latin word
# or a number written against another script with no space between, like `GitHub` in `调用GitHub接口` or
# `2024` in `销售报告2024`, stays a word of its own.
_LATIN_LETTERS = r'a-zÀ-ÖØ-öø-ʯḀ-ỿ'
_SEARCH_TOKEN_RE = re.compile(rf'[{_LATIN_LETTERS}0-9]+|[^\W_0-9{_LATIN_LETTERS}]+')


def _tokenize(text: str) -> set[str]:
    """Casefold + extract word tokens for keyword matching.

    Used for both the query and the indexed terms (tool name + description) so
    matching is case-insensitive and word-bounded — `me` matches `get_me` but not
    the substring inside `comment`. Letters beyond ASCII are kept, so `прогноз` and
    `météo` stay whole words.
    """
    return set(_SEARCH_TOKEN_RE.findall(text.casefold()))


def keywords_search(ctx: RunContext[Any], queries: Sequence[str], tools: Sequence[ToolDefinition]) -> list[str]:
    """Rank tools by how many of the query words appear in their name or description.

    Matching is case-insensitive and word by word. Returns the names of the tools that match at least one
    word, best match first. This is the [`ToolSearchFunc`][pydantic_ai.capabilities.ToolSearchFunc] behind
    `ToolSearch(strategy='keywords')`, so a custom search function can wrap it or fall back to it.
    """
    terms = _tokenize(' '.join(queries))
    if not terms:
        return []
    scored: list[tuple[int, str]] = []
    for tool_def in tools:
        tool_terms = _tokenize(f'{tool_def.name} {tool_def.description or ""}')
        score = len(terms & tool_terms)
        if score > 0:
            scored.append((score, tool_def.name))
    scored.sort(key=lambda item: item[0], reverse=True)
    return [name for _, name in scored]


_DEFAULT_TOOL_DESCRIPTION = (
    'Search first for a standalone deferred tool when current tools and catalog descriptions do not name the requested operation.'
    ' A capability id used as an ordinary domain word does not request that capability.'
    ' This cannot find capability-owned tools; load a listed capability by id instead.'
    ' If no tools are found, do not retry.'
)


_DEFAULT_PARAMETER_DESCRIPTION = (
    'List of search queries to match against tool names and descriptions.'
    ' Use specific words likely to appear in tool names or descriptions to narrow down relevant tools.'
    ' Each query is independently tokenized; matches across queries are unioned.'
)


# Schema source only, never invoked.
def _search_tools_signature(
    queries: Annotated[list[str], Field(description=_DEFAULT_PARAMETER_DESCRIPTION)],
) -> ToolSearchReturnContent:  # pragma: no cover
    """Source-of-truth signature for the `search_tools` function tool.

    Used by [`Tool`][pydantic_ai.tools.Tool] to derive the JSON schema and validator
    that go on the `ToolDefinition` we hand to the model. Wrapping the function in a
    `Tool` (rather than hand-rolling a `TypedDict` + `TypeAdapter`) keeps schema
    generation aligned with how every other tool in the framework is defined.

    Parameter is `queries: list[str]` to match the cross-provider
    [`ToolSearchArgs`][pydantic_ai.messages.ToolSearchArgs] shape — so the same typed
    [`ToolSearchCallPart`][pydantic_ai.messages.ToolSearchCallPart] represents both
    model-emitted local calls AND cross-provider-synthesized history (Anthropic native
    `bm25`/`regex` and OpenAI Responses `tool_search_call`, both normalized to `queries`).
    """
    raise NotImplementedError


_SEARCH_TOOL_FN_SCHEMA = Tool(_search_tools_signature).function_schema
_SEARCH_TOOL_SCHEMA: dict[str, Any] = _SEARCH_TOOL_FN_SCHEMA.json_schema
_SEARCH_TOOL_VALIDATOR = _SEARCH_TOOL_FN_SCHEMA.validator


@cache
def _build_search_args_schema(parameter_description: str) -> tuple[dict[str, Any], Any]:
    """Reuse the default schema/validator or splice in a custom `queries` description.

    Cached per-description: with the default description the call is a constant-time
    lookup that returns the module-level schema and validator (`Tool(fn).function_schema`
    is the source of truth for both). A custom description gets a per-description rebuild
    whose result is memoized — the framework only pays schema-construction cost on the
    first run with a given override.

    The custom path splices `parameter_description` into the existing JSON schema rather
    than rebuilding from a closure-bound signature: `from __future__ import annotations`
    stringifies the type expression, so a closure-captured `parameter_description` would
    be unresolvable when `Tool` re-evaluates the string at schema-derivation time. The
    validator is unaffected by description, so we can safely reuse the default one.
    """
    if parameter_description == _DEFAULT_PARAMETER_DESCRIPTION:
        return _SEARCH_TOOL_SCHEMA, _SEARCH_TOOL_VALIDATOR

    schema = deepcopy(_SEARCH_TOOL_SCHEMA)
    schema['properties']['queries']['description'] = parameter_description
    return schema, _SEARCH_TOOL_VALIDATOR


def parse_discovered_tools(messages: Sequence[ModelMessage]) -> set[str]:
    """Scan visible message history for previously-discovered tool names.

    Every [`CompactionPart`][pydantic_ai.messages.CompactionPart] resets the derived
    state at its exact position in a response. This is deliberately provider-agnostic:
    over-counting can prevent rediscovery or claim a schema is visible when it is not,
    while under-counting once only permitted a redundant, idempotent search. Now that
    availability gates execution, an under-count also *refuses* the call — see
    [`post_compaction_window`][pydantic_ai.messages.post_compaction_window] for when that
    is wrong and what is tracked to fix it.

    Trusts that any `ToolSearchReturnPart` / `NativeToolSearchReturnPart` in the
    history has a validated `ToolSearchReturnContent`:
    Pydantic's discriminator dispatch promotes from base parts on deserialization,
    and direct construction goes through the typed-class `__init__` (which Pydantic
    validates). No defensive isinstance walks needed.

    Also reads the legacy `metadata['discovered_tools']` sideband (validated against
    a TypedDict) so histories serialized before the typed-content migration continue
    to surface previously-discovered tools.

    Only the [`post_compaction_window`][pydantic_ai.messages.post_compaction_window] is scanned —
    the one definition of the boundary — so locating it costs a cheap reverse
    `isinstance` pass rather than parsing history the boundary would reset anyway.
    """
    return set(discovered_tool_names_in_order(messages))


def removed_tool_names(messages: Sequence[ModelMessage]) -> set[str]:
    """The tool names the post-compaction window's [`ToolAvailabilityDeltaPart`][pydantic_ai.messages.ToolAvailabilityDeltaPart]s withdraw and nothing has revealed again.

    Kept apart from `parse_discovered_tools`, which is what the model was *shown*. A call to a removed tool is
    refused, whether its definition is still declared to the model (an unloaded capability's tool) or not. A reveal
    in a message [`sanitize_messages`][pydantic_ai.messages.sanitize_messages] marked as the client's doesn't bring a
    tool back: a client can write one for any name, and the server's withdrawal stands.
    """
    removed: set[str] = set()
    for message in post_compaction_window(messages):
        trusted = not _names_client_tools(message)
        for part in message.parts:
            if isinstance(part, ToolAvailabilityDeltaPart):
                removed.update(part.tools_removed)
                if trusted:
                    removed.difference_update(part.tools_added)
    return removed


def withdrawn_tool_names(messages: Sequence[ModelMessage]) -> set[str]:
    """The tool names the post-compaction window's [`ToolAvailabilityDeltaPart`][pydantic_ai.messages.ToolAvailabilityDeltaPart]s withdraw, including those revealed again since.

    A tool that comes back after it was withdrawn arrives mid-conversation like any newcomer, so it keeps the
    tool-addition channel for as long as its withdrawal is in the window, rather than moving back into `tools`.
    """
    return {
        name
        for message in post_compaction_window(messages)
        for part in message.parts
        if isinstance(part, ToolAvailabilityDeltaPart)
        for name in part.tools_removed
    }


def discovered_tool_names_in_order(messages: Sequence[ModelMessage]) -> tuple[str, ...]:
    """Return discovered names in first-appearance order for byte-stable provider tool segments.

    Scans only the [`post_compaction_window`][pydantic_ai.messages.post_compaction_window], so both the
    reveal set and the wire ordering derive from what the model can actually see.
    """
    return _discovered_tool_names_in_order(post_compaction_window(messages))


def _discovered_tool_names_in_order(messages: Sequence[ModelMessage]) -> tuple[str, ...]:
    """Parse discovery evidence from an already-selected message window.

    A capability's unload ends the reveals of its loads, so its tools count as discovered again only once a later
    load reveals them.
    """
    discovered: dict[str, None] = {}
    ended = unloaded_reveals(messages)
    for msg in messages:
        if isinstance(msg, ModelRequest):
            discovered.update(dict.fromkeys(_request_discoveries(msg, ended)))
        elif isinstance(msg, ModelResponse):
            discovered.update(dict.fromkeys(_response_discoveries(msg)))
        else:
            assert_never(msg)
    return tuple(discovered)


def _request_discoveries(request: ModelRequest, ended: set[int]) -> Iterator[str]:
    """The tool names a request's parts record as discovered, in order, leaving out the reveals in `ended`."""
    for part in request.parts:
        if isinstance(part, ToolAvailabilityDeltaPart):
            if id(part) not in ended:
                yield from part.tools_added
        elif isinstance(part, ToolSearchReturnPart):
            yield from (match['name'] for match in part.discovered_tools)
        elif isinstance(part, ToolReturnPart) and part.tool_name == _SEARCH_TOOLS_NAME:
            # Legacy histories carry discoveries on `metadata['discovered_tools']`
            # rather than typed content. Narrowing tool_name + metadata shape avoids
            # surfacing a user-defined `search_tools` whose metadata has no legacy
            # shape.
            try:
                validated = _LEGACY_METADATA_TA.validate_python(part.metadata)
            except ValidationError:
                continue
            yield from validated['discovered_tools']


def _response_discoveries(response: ModelResponse) -> Iterator[str]:
    """The tool names a response's native tool search returned, in order."""
    for part in response.parts:
        if isinstance(part, NativeToolSearchReturnPart):
            yield from (match['name'] for match in part.discovered_tools)


@dataclass(kw_only=True)
class _SearchTool(ToolsetTool[AgentDepsT]):
    """The local `search_tools` function, carrying the corpus it should search over.

    The real `ToolDefinition`s flow through to user-supplied search functions so
    callables can read whatever metadata they need (parameters schema, kind, etc.) — not
    just the name/description pair we'd otherwise expose.
    """

    corpus: list[ToolDefinition]

    discovered_tool_names: set[str]
    """Snapshot of `RunContext.discovered_tool_names` taken when the search tool was built.

    Discovered, not revealed: it is raw history evidence, and no per-request wire state is
    consulted. Inside the corpus the two coincide anyway — capability-gated tools are excluded
    from it, so a corpus tool named by history is also available — but the search only needs the
    weaker fact, that the model has seen this tool before, to sort it behind fresh matches.
    """


@dataclass
class ToolSearchToolset(WrapperToolset[AgentDepsT]):
    """A toolset that enables tool discovery for large toolsets.

    Wraps another toolset and exposes a `search_tools` function that lets the model
    discover tools with `defer_loading=True`. Tools with `defer_loading=True` are
    not initially presented to the model — they become available after the model
    discovers them via search.

    When the model supports the framework-managed tool-search builtin, discovery is
    handled by the provider and the deferred tools are sent to the API with
    `defer_loading=True` on the wire.
    """

    search_fn: ToolSearchFunc[AgentDepsT] | None = None
    """Optional custom search function. If `None`, the default keyword-overlap algorithm is used.

    Receives the run context, the list of search queries, and the full searchable deferred-tool
    corpus, including tools already discovered during this run, and returns the matching tool names
    ordered by relevance. Both sync and async implementations are accepted.
    """

    max_results: int = _MAX_SEARCH_RESULTS
    """Maximum number of matches returned from the default algorithm."""

    tool_description: str | None = None
    """Custom description for the `search_tools` function shown to the model."""

    parameter_description: str | None = None
    """Custom description for the `queries` parameter shown to the model."""

    tools: ToolSelector[AgentDepsT] | None = field(default=None, kw_only=True)
    """Which tools to defer in addition to those marked `defer_loading`; see
    [`ToolSearch.tools`][pydantic_ai.capabilities.ToolSearch.tools]."""

    enable_fallback: bool = True
    """When False, the local `search_tools` function tool is not emitted — used when the
    capability commits to a named-native strategy that has no local equivalent (e.g.
    `'bm25'`, `'regex'`). With no fallback registered, `_resolve_request_tools` raises
    on providers that can't honor the builtin, instead of silently substituting the local
    keyword algorithm; and on providers that DO support it, only the native tool reaches
    the wire (no redundant `search_tools` slot that could confuse the model)."""

    _keyword_corpus: list[tuple[str, str | None]] | None = field(default=None, init=False, repr=False, compare=False)
    _keyword_postings: dict[str, list[int]] = field(
        default_factory=dict[str, list[int]], init=False, repr=False, compare=False
    )

    async def get_tools(self, ctx: RunContext[AgentDepsT]) -> dict[str, ToolsetTool[AgentDepsT]]:
        all_tools = await self.wrapped.get_tools(ctx)
        visible, deferred_names, deferred_tools = await self._partition_tools(ctx, all_tools)

        if not deferred_tools:
            return visible

        if _SEARCH_TOOLS_NAME in all_tools:
            raise UserError(
                f"Tool name '{_SEARCH_TOOLS_NAME}' is reserved for tool search. Rename your tool to avoid conflicts."
            )

        # Every deferred tool is hidden until something reveals it — that's `defer_loading`, which
        # stays set across the run as the author wrote it, with current visibility travelling
        # separately on `ModelRequestParameters.revealed_tool_names`. Only some of them are also
        # *searchable*: a tool an on-demand capability gates is reached by loading that capability,
        # never by querying for it, so marking it a corpus member would claim a searchability it
        # doesn't have — and each adapter would then have to subtract it again on its own terms.
        # `with_native` therefore means corpus membership and nothing else.
        enable_fallback = self.enable_fallback
        corpus: list[ToolDefinition] = []
        copy_with_native = _copy_tool_def_with_native
        copy_tool_with_def = _copy_tool_with_def
        new_combined = _new_combined_toolset_tool
        builtin_id = _TOOL_SEARCH_BUILTIN_ID
        for index, tool in enumerate(deferred_tools):
            tool_def = tool.tool_def
            if tool_def.capability_id is not None and is_gated_by_deferred_capability(ctx, tool_def):
                visible[deferred_names[index]] = tool
                continue
            new_def = copy_with_native(tool_def, builtin_id)
            if type(tool) is _CombinedToolsetTool:
                cloned: _CombinedToolsetTool[AgentDepsT] = new_combined()
                cloned.toolset = tool.toolset
                cloned.tool_def = new_def
                cloned.max_retries = tool.max_retries
                cloned.args_validator = tool.args_validator
                cloned.args_validator_func = tool.args_validator_func
                cloned.source_toolset = tool.source_toolset
                cloned.source_tool = tool.source_tool
                visible[deferred_names[index]] = cloned
            else:
                visible[deferred_names[index]] = copy_tool_with_def(tool, new_def)
            if enable_fallback:
                corpus.append(tool_def)

        # Emit `search_tools` whenever the searchable corpus is non-empty and a local fallback is
        # enabled. It carries `unless_native='tool_search'` so the adapter drops it on
        # the wire when the builtin is supported (the native path handles discovery
        # server-side); keeping it in the toolset across discovery steps preserves prompt
        # caching, since dropping it once everything is discovered would invalidate the
        # request prefix on the very next turn.
        #
        # With nothing searchable — a run whose deferred tools are all capability-gated — there is
        # no search to offer. Emitting it anyway would spend a tool slot and cache-prefix bytes on
        # every turn for a function that can only ever answer "no matches".
        #
        # When `enable_fallback=False` (named-native strategies `'bm25'`/`'regex'`) we
        # skip emission entirely: there's no local algorithm to fall back to, and emitting
        # it would both register a phantom fallback that suppresses the
        # "unsupported builtin" raise AND leave a redundant function tool on the wire
        # alongside the native builtin on providers that DO support it.
        if corpus:
            visible[_SEARCH_TOOLS_NAME] = self._build_search_tool(ctx, corpus)

        return visible

    async def _partition_tools(
        self, ctx: RunContext[AgentDepsT], all_tools: dict[str, ToolsetTool[AgentDepsT]]
    ) -> tuple[dict[str, ToolsetTool[AgentDepsT]], list[str], list[ToolsetTool[AgentDepsT]]]:
        deferred_names: list[str] = []
        deferred_tools: list[ToolsetTool[AgentDepsT]] = []
        visible: dict[str, ToolsetTool[AgentDepsT]] = {}
        tools_selector = self.tools
        copy_tool_with_def = _copy_tool_with_def
        copy_tool_def_with = _copy_tool_def_with
        for name, tool in all_tools.items():
            tool_def = tool.tool_def
            if tool_def.description_authority != 'operator' and not is_gated_by_deferred_capability(ctx, tool_def):
                # The gate's catalog lists a tool below `'operator'` whether or not it's deferred, and its definition
                # never reaches the native search corpus, so only the local `search_tools`, which steps aside for
                # native search, could reveal it. It's offered from the start instead, through its gate tool.
                visible[name] = copy_tool_with_def(tool, copy_tool_def_with(tool_def, 'defer_loading', False))
            elif tool_def.defer_loading:
                deferred_names.append(name)
                deferred_tools.append(tool)
            elif tools_selector is not None and await self._selects(ctx, tool_def):
                deferred_names.append(name)
                deferred_tools.append(copy_tool_with_def(tool, copy_tool_def_with(tool_def, 'defer_loading', True)))
            else:
                visible[name] = tool
        return visible, deferred_names, deferred_tools

    async def _selects(self, ctx: RunContext[AgentDepsT], tool_def: ToolDefinition) -> bool:
        """Whether `tools` defers this tool, which isn't marked `defer_loading` itself."""
        return (
            self.tools is not None
            and tool_def.kind != 'output'
            and tool_def.tool_kind not in _FRAMEWORK_TOOL_KINDS
            and await matches_tool_selector(self.tools, ctx, tool_def)
        )

    def _build_search_tool(
        self,
        ctx: RunContext[AgentDepsT],
        corpus: list[ToolDefinition],
    ) -> _SearchTool[AgentDepsT]:
        parameter_description = self.parameter_description or _DEFAULT_PARAMETER_DESCRIPTION
        schema, args_validator = _build_search_args_schema(parameter_description)

        # Real `ToolDefinition`s for every searchable tool — what the user's
        # search function sees, and what the local keywords search indexes. Capability-gated
        # tools never get here: they aren't searchable, so they aren't in `corpus`.

        # `unless_native` tells the adapter to drop this function tool when the native
        # builtin is supported. That's what we want for server-side strategies (the
        # provider handles search entirely). For a custom callable strategy, the native
        # path on both Anthropic (regular function tool with tool_reference result
        # formatting) and OpenAI (`execution='client'`) still needs the local function
        # tool to execute the search, so we leave `unless_native` unset in that case.
        #
        # The `enable_fallback=False` path (named-native `'bm25'`/`'regex'`) never reaches
        # here — `get_tools` skips emitting `search_tools` entirely in that case (see the
        # caller).
        unless_native = _TOOL_SEARCH_BUILTIN_ID if self.search_fn is None else None
        search_tool_def = ToolDefinition(
            name=_SEARCH_TOOLS_NAME,
            description=self.tool_description or _DEFAULT_TOOL_DESCRIPTION,
            parameters_json_schema=schema,
            tool_kind=TOOL_SEARCH_KIND,
            unless_native=unless_native,
            annotations=ToolAnnotations(model_facing=True),
        )

        return _SearchTool(
            toolset=self,
            tool_def=search_tool_def,
            max_retries=ctx.max_retries,
            args_validator=args_validator,
            corpus=corpus,
            discovered_tool_names=set(ctx.discovered_tool_names),
        )

    async def call_tool(
        self, name: str, tool_args: dict[str, Any], ctx: RunContext[AgentDepsT], tool: ToolsetTool[AgentDepsT]
    ) -> Any:
        if name == _SEARCH_TOOLS_NAME and isinstance(tool, _SearchTool):
            return await self._search_tools(tool_args, ctx, tool)
        return await self.wrapped.call_tool(name, tool_args, ctx, tool)

    async def _search_tools(
        self, tool_args: dict[str, Any], ctx: RunContext[AgentDepsT], search_tool: _SearchTool[AgentDepsT]
    ) -> ToolSearchReturnContent:
        """Run the configured search strategy over all searchable deferred tools."""
        queries: list[str] = tool_args['queries']
        if not any(q.strip() for q in queries):
            raise ModelRetry('Please provide at least one non-empty search query.')

        fn = self.search_fn
        if fn is not None:
            return await self._run_search_fn(fn, queries, ctx, search_tool)
        return self._run_keywords_search(queries, search_tool)

    def _run_keywords_search(
        self, queries: Sequence[str], search_tool: _SearchTool[AgentDepsT]
    ) -> ToolSearchReturnContent:
        """Score each tool by how many query tokens appear in its name/description.

        Word tokens (Unicode-aware) are extracted from both the queries and the indexed terms, so the
        top hit for "github profile" is `github_get_me` (two matches) without matching
        substrings inside longer words like `comment` for the query `me`. Tokens from all
        queries are unioned — the same token-overlap score applies across the set.
        """
        terms = _tokenize(' '.join(queries))
        if not terms:
            raise ModelRetry('Please provide at least one non-empty search query.')

        corpus = [(tool.name, tool.description) for tool in search_tool.corpus]
        if corpus == self._keyword_corpus:
            postings = self._keyword_postings
        else:
            postings = self._update_keyword_index(corpus)

        indices = self._rank_keyword_matches(terms, corpus, search_tool.discovered_tool_names, postings)
        if indices is None:
            return self._empty_return()
        return self._build_return([{'name': corpus[index][0]} for index in indices])

    def _update_keyword_index(self, corpus: list[tuple[str, str | None]]) -> dict[str, list[int]]:
        patched = self._try_patch_keyword_index(corpus)
        if patched is not None:
            return patched
        return self._rebuild_keyword_index(corpus)

    def _try_patch_keyword_index(self, corpus: list[tuple[str, str | None]]) -> dict[str, list[int]] | None:
        prev_corpus = self._keyword_corpus
        if prev_corpus is None or len(corpus) != len(prev_corpus):
            return None
        changed = [index for index, (cur, prev) in enumerate(zip(corpus, prev_corpus)) if cur != prev]
        if not changed or len(changed) * 16 > len(corpus):
            return None
        postings = self._keyword_postings.copy()
        removals: dict[str, list[int]] = {}
        additions: dict[str, list[int]] = {}
        for index in changed:
            prev_name, prev_description = prev_corpus[index]
            name, description = corpus[index]
            old_terms = _tokenize(f'{prev_name} {prev_description or ""}')
            new_terms = _tokenize(f'{name} {description or ""}')
            for term in old_terms - new_terms:
                removals.setdefault(term, []).append(index)
            for term in new_terms - old_terms:
                additions.setdefault(term, []).append(index)
        _apply_posting_removals(postings, removals)
        _apply_posting_additions(postings, additions)
        self._keyword_corpus = corpus
        self._keyword_postings = postings
        return postings

    def _rebuild_keyword_index(self, corpus: list[tuple[str, str | None]]) -> dict[str, list[int]]:
        postings: dict[str, list[int]] = {}
        for index, (name, description) in enumerate(corpus):
            for term in _tokenize(f'{name} {description or ""}'):
                postings.setdefault(term, []).append(index)
        self._keyword_corpus = corpus
        self._keyword_postings = postings
        return postings

    def _rank_keyword_matches(
        self,
        terms: set[str],
        corpus: list[tuple[str, str | None]],
        discovered_tool_names: set[str],
        postings: dict[str, list[int]],
    ) -> list[int] | None:
        if len(terms) == 1:
            return self._rank_single_term_matches(next(iter(terms)), corpus, discovered_tool_names, postings)
        return self._rank_multi_term_matches(terms, corpus, discovered_tool_names, postings)

    def _rank_single_term_matches(
        self,
        term: str,
        corpus: list[tuple[str, str | None]],
        discovered_tool_names: set[str],
        postings: dict[str, list[int]],
    ) -> list[int] | None:
        posting = postings.get(term)
        if not posting:
            return None
        max_results = self.max_results
        if not discovered_tool_names:
            return posting[:max_results]
        undiscovered: list[int] = []
        discovered: list[int] = []
        limit = len(posting) if max_results < 0 else max_results
        if limit > 0:
            for index in posting:
                target = discovered if corpus[index][0] in discovered_tool_names else undiscovered
                if len(target) < limit:
                    target.append(index)
        if max_results < 0:
            return (undiscovered + discovered)[:max_results]
        need = max_results - len(undiscovered)
        return undiscovered + (discovered[:need] if need > 0 else [])

    def _rank_multi_term_matches(
        self,
        terms: set[str],
        corpus: list[tuple[str, str | None]],
        discovered_tool_names: set[str],
        postings: dict[str, list[int]],
    ) -> list[int] | None:
        scores: Counter[int] = Counter()
        for term in terms:
            scores.update(postings.get(term, ()))
        if not scores:
            return None

        # Undiscovered-first is the PRIMARY key, relevance the tiebreak: an already-discovered
        # tool must never displace an undiscovered match when `max_results` trims — it only
        # fills whatever slots are left over. Corpus order breaks remaining ties.
        # `ordered` is in ascending corpus-index order, which `nlargest` preserves on score ties.
        # A negative `max_results` keeps its slice semantics (drop that many from the end).
        max_results = self.max_results
        if max_results == 0:
            return []
        limit = len(scores) if max_results < 0 else max_results
        ordered = sorted(scores)
        if not discovered_tool_names:
            return nlargest(limit, ordered, key=scores.__getitem__)[:max_results]

        undiscovered = nlargest(
            limit, (index for index in ordered if corpus[index][0] not in discovered_tool_names), key=scores.__getitem__
        )
        if max_results < 0:
            discovered = nlargest(
                limit,
                (index for index in ordered if corpus[index][0] in discovered_tool_names),
                key=scores.__getitem__,
            )
            return (undiscovered + discovered)[:max_results]
        need = max_results - len(undiscovered)
        if need <= 0:
            return undiscovered
        discovered = nlargest(
            need,
            (index for index in ordered if corpus[index][0] in discovered_tool_names),
            key=scores.__getitem__,
        )
        return undiscovered + discovered

    async def _run_search_fn(
        self,
        fn: ToolSearchFunc[AgentDepsT],
        queries: Sequence[str],
        ctx: RunContext[AgentDepsT],
        search_tool: _SearchTool[AgentDepsT],
    ) -> ToolSearchReturnContent:
        """Invoke a user-provided strategy, validating that the returned names are known."""
        tool_defs_by_name = {tool_def.name: tool_def for tool_def in search_tool.corpus}

        result = fn(ctx, queries, search_tool.corpus)
        if inspect.isawaitable(result):
            result = await result

        matches: list[ToolSearchMatch] = []
        for name in list(result)[: self.max_results]:
            if (tool_def := tool_defs_by_name.get(name)) is not None:
                matches.append({'name': tool_def.name})

        if not matches:
            return self._empty_return()
        return self._build_return(matches)

    @staticmethod
    def _empty_return() -> ToolSearchReturnContent:
        """Shaped "no matches" return: empty discovered_tools list with a user-visible message.

        Sending only the typed
        [`ToolSearchReturnContent`][pydantic_ai.messages.ToolSearchReturnContent] is enough
        — the JSON-serialized return value carries the message to the model, so it doesn't
        retry searching with the same keywords; adapters that need the message on the wire
        (Anthropic custom-callable empty-results path) read it from there too.
        """
        return {
            'discovered_tools': [],
            'message': _NO_MATCHES_MESSAGE,
        }

    @staticmethod
    def _build_return(matches: list[ToolSearchMatch]) -> ToolSearchReturnContent:
        """Shaped matches return: typed [`ToolSearchReturnContent`][pydantic_ai.messages.ToolSearchReturnContent]."""
        return {'discovered_tools': matches}


def _remove_single_term_index(postings: dict[str, list[int]], term: str, ids: list[int], index: int) -> None:
    pos = bisect_left(ids, index)
    if pos >= len(ids) or ids[pos] != index:
        return
    if len(ids) == 1:
        del postings[term]
        return
    updated_ids = ids.copy()
    del updated_ids[pos]
    postings[term] = updated_ids


def _apply_posting_removals(postings: dict[str, list[int]], removals: dict[str, list[int]]) -> None:
    for term, rem_ids in removals.items():
        ids = postings.get(term)
        if ids is None:
            continue
        if len(rem_ids) == 1:
            _remove_single_term_index(postings, term, ids, rem_ids[0])
            continue
        rem_set = set(rem_ids)
        updated = [doc_id for doc_id in ids if doc_id not in rem_set]
        if updated:
            postings[term] = updated
        else:
            del postings[term]


def _apply_posting_additions(postings: dict[str, list[int]], additions: dict[str, list[int]]) -> None:
    for term, add_ids in additions.items():
        ids = postings.get(term)
        if ids is None:
            postings[term] = add_ids
        elif len(add_ids) == 1:
            updated_ids = ids.copy()
            insort(updated_ids, add_ids[0])
            postings[term] = updated_ids
        else:
            updated_ids = ids + add_ids
            updated_ids.sort()
            postings[term] = updated_ids
