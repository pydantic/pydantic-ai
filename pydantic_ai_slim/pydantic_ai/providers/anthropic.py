from __future__ import annotations as _annotations

import os
import warnings
from collections.abc import Iterator, Mapping
from contextlib import suppress
from copy import deepcopy
from dataclasses import dataclass, field
from datetime import timedelta
from typing import TypeAlias, cast, overload

from pydantic import JsonValue, SecretStr

from pydantic_ai import ModelProfile
from pydantic_ai._http import AsyncHTTPClient, create_async_httpx2_client
from pydantic_ai._utils import secret_value
from pydantic_ai.native_tools import ComputerTool
from pydantic_ai.profiles import merge_profile
from pydantic_ai.profiles.anthropic import (
    _COUNTING_STRICT_SCHEMAS,  # pyright: ignore[reportPrivateUsage]
    _INLINE_SYSTEM_PROMPT_MODEL_PREFIXES,  # pyright: ignore[reportPrivateUsage]
    _RAISED_MAX_STRICT_TOOLS,  # pyright: ignore[reportPrivateUsage]
    _RAISED_STRICT_SCHEMA_LIMIT_MODEL_PREFIXES,  # pyright: ignore[reportPrivateUsage]
    _STANDARD_MAX_STRICT_OPTIONAL_PARAMETERS,  # pyright: ignore[reportPrivateUsage]
    _STANDARD_MAX_STRICT_TOOLS,  # pyright: ignore[reportPrivateUsage]
    _STANDARD_MAX_STRICT_UNION_PARAMETERS,  # pyright: ignore[reportPrivateUsage]
    AnthropicComputerToolVersion,
    AnthropicModelProfile,
    anthropic_model_profile,
)
from pydantic_ai.providers import Provider, missing_api_key_error
from pydantic_ai.providers._bedrock_model_names import split_bedrock_model_id
from pydantic_ai.providers._model_deprecations import ANTHROPIC_MODEL_DEPRECATIONS

from .._json_schema import JsonSchema, JsonSchemaTransformer
from .._json_schema_keywords import SUBSCHEMA_KEYWORDS, Subschema, iter_subschemas
from .._utils import is_str_dict
from ..exceptions import UserError

try:
    from anthropic import (
        AsyncAnthropic,
        AsyncAnthropicBedrock,  # pyright: ignore[reportPrivateImportUsage]
        AsyncAnthropicBedrockMantle,  # pyright: ignore[reportPrivateImportUsage]
        AsyncAnthropicFoundry,
        AsyncAnthropicVertex,  # pyright: ignore[reportPrivateImportUsage]
        omit,
    )
except ImportError as _import_error:
    raise ImportError(
        'Please install the `anthropic` package to use the Anthropic provider, '
        'you can use the `anthropic` optional group — `pip install "pydantic-ai-slim[anthropic]"`'
    ) from _import_error

# Below the guard on purpose: `anthropic` requires `httpx2`, so without the extra the error above
# is what users should see, not `ModuleNotFoundError: httpx2`.
import httpx2

AsyncAnthropicClient: TypeAlias = (
    AsyncAnthropic | AsyncAnthropicBedrock | AsyncAnthropicBedrockMantle | AsyncAnthropicFoundry | AsyncAnthropicVertex
)

_TOOL_AVAILABILITY_DELTA_MODEL_PREFIXES = (
    'claude-fable-5',
    'claude-mythos-5',
    'claude-opus-4-8',
    'claude-opus-5',
    'claude-sonnet-5-5',
    'claude-sonnet-5-6',
    'claude-haiku-5-5',
)
"""Models that accept `tool_addition` / `tool_removal` blocks on a `{'role': 'system'}` entry.

The list Anthropic publishes for the `mid-conversation-tool-changes-2026-07-01` beta. It matches the published list
for `{'role': 'system'}` entries, but not `_INLINE_SYSTEM_PROMPT_MODEL_PREFIXES`, which leaves out `claude-haiku-5-5`
for its sealed `<system>` rendering: the two are separate features, one GA and one beta. Haiku 5.5 keeps these
blocks, which were measured alongside that rendering. Models predating the beta reject
the blocks with `requires a model that supports ...`, and `claude-sonnet-5` rejects them outright
(`tool_addition/tool_removal is not supported on this model`) rather than accepting and ignoring them
the way it does a plain system entry. Verified live per model, including `claude-haiku-5-5`, except
`claude-mythos-5`, which isn't reachable with our credentials and is included on the strength of the published list.
"""


_REQUEST_SCOPED_SYSTEM_PROMPT_MODEL_PREFIXES = (
    'claude-fable-5',
    'claude-mythos-5',
    'claude-opus-4-8',
    'claude-opus-5',
    'claude-sonnet-5-5',
    'claude-sonnet-5-6',
    'claude-haiku-5-5',
)
"""Models that take a request-scoped `{'role': 'system'}` entry with `clear_at`.

The list Anthropic publishes for the `mid-conversation-system-clear-at-2026-08-21` beta. It's separate from
`_INLINE_SYSTEM_PROMPT_MODEL_PREFIXES`, which leaves out `claude-sonnet-5-5` and `claude-haiku-5-5` for their sealed
`<system>` rendering of lasting system messages. Both bind thinking blocks, and a block that's gone from the next
request invalidates every thinking block after it, while a cleared entry left in place doesn't. So these two get the
entry, with the sealed block inside it. `claude-sonnet-5` accepts and clears these entries too (verified live), but it's
left out because it ignores the role: see `_INLINE_SYSTEM_PROMPT_MODEL_PREFIXES`.
"""


_MID_CONVERSATION_EFFORT_MODEL_PREFIXES = (
    'claude-fable-5-1',
    'claude-fable-5-2',
    'claude-mythos-5-1',
    'claude-mythos-5-2',
    'claude-opus-5',
    'claude-sonnet-5-5',
    'claude-sonnet-5-6',
    'claude-haiku-5-5',
)
"""Models that accept an effort-only `{'role': 'system'}` entry with a per-message `output_config`.

The list Anthropic publishes for the `mid-conversation-output-config-2026-07-01` beta on the Claude API and
Google Cloud: Claude Fable 5.1 and 5.2, Mythos 5.1 and 5.2, Opus 5.5, Opus 5, Sonnet 5.5 and Haiku 5.5, and
Claude Sonnet 5.6, verified live alongside Opus 5.6, which matches `claude-opus-5`. `claude-fable-5`
(5.0) rejects it with `requires a model that supports per-turn effort`. Amazon Bedrock serves fewer, which
`AnthropicModel.profile` narrows per client. https://platform.claude.com/docs/en/build-with-claude/effort
"""

_ON_DEMAND_COMPACTION_MODEL_PREFIXES = (
    'claude-fable-5',
    'claude-mythos-5',
    'claude-mythos-preview',
    'claude-opus-4-6',
    'claude-opus-4-7',
    'claude-opus-4-8',
    'claude-opus-5',
    'claude-sonnet-4-6',
    'claude-sonnet-5',
    'claude-haiku-5-5',
)
"""Models that accept the `compaction` request parameter of the `compact-2026-09-04` beta, and the block it returns.

The models whose `capabilities.compaction.summarize.supported` is true on Anthropic's Models API, which is `false` for
Claude Opus 4.5, Sonnet 4.5 and Haiku 4.5. The Mythos models aren't reachable with our credentials; Anthropic's
on-demand compaction docs list them. https://platform.claude.com/docs/en/build-with-claude/compaction-on-demand

No client narrows it. Besides the Claude API, the legacy Bedrock InvokeModel API and the Bedrock Messages API
(`AsyncAnthropicBedrockMantle`) compact and accept the block back live, although the docs don't list Bedrock. Vertex AI
and Microsoft Foundry are documented as supported, but weren't reachable with our credentials.
"""


_COMPUTER_TOOLSET_MODEL_PREFIXES = (
    'claude-fable-5',
    'claude-mythos-5',
    'claude-opus-5',
    'claude-sonnet-5',
    'claude-haiku-5',
    'claude-opus-4-8',
)
"""The models that take Anthropic's `computer_toolset_20260801`."""


def _computer_tool_version(model_name: str) -> AnthropicComputerToolVersion | None:
    """The model's computer use tool from Anthropic's compatibility table, or `None` if it gets the function tool.

    Claude 5.5 and later take only the toolset. Retired and retiring models (Opus 4 and 4.1, Sonnet 4 and 4.5) get the
    function tool.
    https://platform.claude.com/docs/en/agents-and-tools/tool-use/computer-use-tool#earlier-tool-versions
    """
    if model_name.startswith(_COMPUTER_TOOLSET_MODEL_PREFIXES):
        return 'computer_toolset_20260801'
    if model_name.startswith(('claude-opus-4-7', 'claude-opus-4-6', 'claude-sonnet-4-6', 'claude-opus-4-5')):
        return 'computer_20251124'
    if model_name.startswith('claude-haiku-4-5'):
        return 'computer_20250124'
    return None


def _computer_use_profile(model_name: str, profile: ModelProfile | None) -> AnthropicModelProfile:
    """The computer use facts to merge onto `profile`, the model's profile from `anthropic_model_profile()`.

    Only `AnthropicProvider` adds these, since the tool is part of Anthropic's own request format. The Bedrock Converse
    API and OpenAI-compatible gateways that share `anthropic_model_profile()` get the `computer` function tool.
    """
    computer_tool_version = _computer_tool_version(model_name)
    if computer_tool_version is None:
        return AnthropicModelProfile()
    # `anthropic_model_profile()` always sets `supported_native_tools`, so the empty fallback is never used.
    supported_native_tools = (profile or {}).get('supported_native_tools', frozenset())
    return AnthropicModelProfile(
        supported_native_tools=supported_native_tools | {ComputerTool},
        anthropic_computer_tool_version=computer_tool_version,
    )


_SDK_PROTOCOL_HEADERS = frozenset({'accept', 'anthropic-version', 'content-type', 'user-agent'})
"""Headers the SDK sets itself that carry no credential, so an `ANTHROPIC_CUSTOM_HEADERS` override of them is kept."""


def _without_env_custom_headers(auth: Mapping[str, str]) -> dict[str, str]:
    """`default_headers` that drop the `ANTHROPIC_CUSTOM_HEADERS` the SDK adds, other than protocol headers.

    Those headers are meant for Anthropic and may hold its or another service's token, so a client pointed elsewhere
    must not send them. Each is replaced under its own name, as the SDK's header layering is case-insensitive, and one
    that names a header in the client's own `auth_headers` (`X-Api-Key` on SDK 1.x, `Authorization` on 2.x) gets it back.

    The parse mirrors `AsyncAnthropic.__init__` in the SDK's `anthropic/_client.py` (checked against 1.15.0 and 2.21.0),
    which merges these headers under the caller's `default_headers`; keep the two in step on an SDK bump.
    """
    env = os.environ.get('ANTHROPIC_CUSTOM_HEADERS', '')
    names = [line.partition(':')[0].strip() for line in env.split('\n') if ':' in line]
    own = {name.lower(): value for name, value in auth.items()}
    # The SDK types `default_headers` as `str` values, but `build_headers` in `anthropic/_base_client.py` drops `omit`.
    headers = {
        name: own.get(name.lower(), omit)
        for name in names
        if name.lower() not in _SDK_PROTOCOL_HEADERS and not name.lower().startswith('x-stainless-')
    }
    return cast(dict[str, str], headers)


def _is_anthropic_origin(base_url: str) -> bool:
    url = httpx2.URL(base_url)
    return (url.scheme, url.host, url.port) == ('https', 'api.anthropic.com', None)


class AnthropicProvider(Provider[AsyncAnthropicClient]):
    """Provider for Anthropic API."""

    credential_env_vars = ('ANTHROPIC_API_KEY',)

    @property
    def name(self) -> str:
        return 'anthropic'

    @property
    def canonical_system(self) -> str:
        # Fixed, so a subclass that only renames itself keeps sharing thinking signatures. Every client (the
        # Anthropic API, Bedrock, Claude Platform on AWS, Vertex AI and Foundry) verifies the same ones.
        return 'anthropic'

    @property
    def base_url(self) -> str:
        return str(self._client.base_url)

    @property
    def client(self) -> AsyncAnthropicClient:
        return self._client

    @staticmethod
    def model_profile(model_name: str) -> ModelProfile | None:
        # The Claude API's deprecations are looked up by the unstripped name, so a Bedrock id never matches one.
        deprecation = ANTHROPIC_MODEL_DEPRECATIONS.get(model_name)
        # When the underlying client is `AsyncAnthropicBedrock`/`AsyncAnthropicBedrockMantle`, the model
        # name carries a Bedrock `anthropic.` provider segment (and, on the legacy InvokeModel API, a
        # `-v<n>(:<m>)?` version suffix and optional cross-region geo prefix), e.g.
        # `us.anthropic.claude-haiku-4-5-20251001-v1:0`. Strip it so `anthropic_model_profile`'s
        # `claude-...` prefix checks match; the full model name still goes on the wire via `AnthropicModel._model_name`.
        bedrock_provider, base_model_name = split_bedrock_model_id(model_name)
        if bedrock_provider == 'anthropic':
            model_name = base_model_name
        profile = anthropic_model_profile(model_name)
        raised_strict_schema_limits = model_name.startswith(_RAISED_STRICT_SCHEMA_LIMIT_MODEL_PREFIXES)
        return merge_profile(
            AnthropicModelProfile(json_schema_transformer=AnthropicJsonSchemaTransformer),
            profile,
            # Accepting a `{'role': 'system'}` entry is a fact about the Messages API, not about the
            # model family, so it's set here rather than in `anthropic_model_profile()`, which is
            # shared with the Bedrock Converse API and the OpenAI-compatible gateways that route the
            # same models. Only the transport verified to serve the role opts in; everywhere else the
            # flag stays `False` and `Model.prepare_messages` keeps applying the `<system>`-tagged
            # rendering, as it did before this was supported anywhere.
            # Claude 5.6's raised strict-schema limits are a fact about Anthropic's hosted Messages API
            # (https://platform.claude.com/docs/en/build-with-claude/structured-outputs/schema-rules#explicit-limits),
            # so they are set here rather than in the shared profile. `AnthropicModel` resets the limits to
            # the standard values per client, keeping the raised ones only on the plain `AsyncAnthropic`
            # client the recording verified; the Google Cloud, Bedrock, Bedrock Mantle, Vertex, Foundry, and
            # Claude Platform on AWS clients keep the standard limits, as does Bedrock Converse.
            AnthropicModelProfile(
                anthropic_max_strict_tools=_RAISED_MAX_STRICT_TOOLS
                if raised_strict_schema_limits
                else _STANDARD_MAX_STRICT_TOOLS,
                anthropic_max_strict_optional_parameters=None
                if raised_strict_schema_limits
                else _STANDARD_MAX_STRICT_OPTIONAL_PARAMETERS,
                anthropic_max_strict_union_parameters=None
                if raised_strict_schema_limits
                else _STANDARD_MAX_STRICT_UNION_PARAMETERS,
                supports_inline_system_prompts=model_name.startswith(_INLINE_SYSTEM_PROMPT_MODEL_PREFIXES),
                supports_request_scoped_system_prompts=model_name.startswith(
                    _REQUEST_SCOPED_SYSTEM_PROMPT_MODEL_PREFIXES
                ),
            ),
            # Prompt caching is likewise a fact about the Messages API rather than the model family.
            # `AnthropicModel` narrows `supports_auto_cache` per client and model (the legacy Bedrock SDK client only
            # takes the top-level automatic caching parameter on some models), before the user's `profile=` so an
            # explicit value still wins, and `supported_cache_retentions` on Bedrock, which
            # grants the 1-hour TTL to only a subset of Claude models. Anthropic documents the 1-hour TTL on Vertex
            # for all active models: https://platform.claude.com/docs/en/build-with-claude/prompt-caching
            AnthropicModelProfile(
                supports_cache=True,
                supported_cache_retentions=('5m', '1h'),
                supports_auto_cache=True,
            ),
            AnthropicModelProfile(tool_addition_mode='by_reference')
            if model_name.startswith(_TOOL_AVAILABILITY_DELTA_MODEL_PREFIXES)
            else AnthropicModelProfile(),
            AnthropicModelProfile(
                supports_mid_conversation_effort=model_name.startswith(_MID_CONVERSATION_EFFORT_MODEL_PREFIXES)
            ),
            # Verified live on the Messages API and both Bedrock transports; `AnthropicModel` narrows it per client.
            AnthropicModelProfile(anthropic_enforces_strict_schema_limits=True),
            # On-demand compaction is likewise a Messages API feature, so the Bedrock Converse API and the
            # OpenAI-compatible gateways that share `anthropic_model_profile()` don't get it. Its `instructions`
            # replace Anthropic's summarization prompt.
            AnthropicModelProfile(
                supports_compaction_on_demand=True,
                compaction_instructions='replaces_prompt',
            )
            if model_name.startswith(_ON_DEMAND_COMPACTION_MODEL_PREFIXES)
            else AnthropicModelProfile(supports_compaction_on_demand=False),
            _computer_use_profile(model_name, profile),
            AnthropicModelProfile(
                # Anthropic-managed caches have a 5-minute minimum TTL refreshed on use across the direct,
                # Bedrock, and Vertex SDK paths. Paid 1-hour cache points are handled by `prompt_cache_outlook`.
                # https://platform.claude.com/docs/en/docs/build-with-claude/prompt-caching#cache-lifetime
                default_cache_retention=timedelta(minutes=5)
            ),
            # `AnthropicModel` drops it for the clients of platforms that retire Claude models on their own schedule.
            AnthropicModelProfile() if deprecation is None else AnthropicModelProfile(deprecation=deprecation),
        )

    @overload
    def __init__(self, *, anthropic_client: AsyncAnthropicClient | None = None) -> None: ...

    @overload
    def __init__(
        self,
        *,
        api_key: str | SecretStr | None = None,
        base_url: str | None = None,
        http_client: httpx2.AsyncClient | None = None,
    ) -> None: ...

    def __init__(
        self,
        *,
        api_key: str | SecretStr | None = None,
        base_url: str | None = None,
        anthropic_client: AsyncAnthropicClient | None = None,
        http_client: httpx2.AsyncClient | None = None,
    ) -> None:
        """Create a new Anthropic provider.

        Args:
            api_key: The API key to use for authentication, if not provided, the `ANTHROPIC_API_KEY` environment variable
                will be used if available.
            base_url: The base URL to use for the Anthropic API. One that isn't Anthropic's doesn't get the headers in the
                `ANTHROPIC_CUSTOM_HEADERS` environment variable.
            anthropic_client: An existing Anthropic client to use. Accepts
                [`AsyncAnthropic`](https://github.com/anthropics/anthropic-sdk-python),
                [`AsyncAnthropicBedrock`](https://platform.claude.com/docs/en/build-with-claude/claude-on-amazon-bedrock-legacy),
                [`AsyncAnthropicBedrockMantle`](https://platform.claude.com/docs/en/build-with-claude/claude-in-amazon-bedrock),
                [`AsyncAnthropicFoundry`](https://platform.claude.com/docs/en/build-with-claude/claude-in-microsoft-foundry), or
                [`AsyncAnthropicVertex`](https://docs.anthropic.com/en/api/claude-on-vertex-ai).
                If provided, the `api_key` and `http_client` arguments will be ignored.
            http_client: An existing `httpx2.AsyncClient` to use for making HTTP requests.
        """
        api_key = secret_value(api_key)
        if anthropic_client is not None:
            assert http_client is None, 'Cannot provide both `anthropic_client` and `http_client`'
            assert api_key is None, 'Cannot provide both `anthropic_client` and `api_key`'
            self._client = anthropic_client
        else:
            api_key = api_key or self.credential_from_env()
            if not api_key:
                raise missing_api_key_error(
                    'Set the `ANTHROPIC_API_KEY` environment variable or pass it via `AnthropicProvider(api_key=...)`'
                    ' to use the Anthropic provider.'
                )
            if http_client is None:
                http_client = create_async_httpx2_client()
                self._own_http_client = http_client
                self._http_client_factory = create_async_httpx2_client
            self._client = AsyncAnthropic(api_key=api_key, base_url=base_url, http_client=http_client)
            if base_url is not None and not _is_anthropic_origin(base_url):
                if default_headers := _without_env_custom_headers(self._client.auth_headers):
                    self._client = self._client.with_options(default_headers=default_headers)

    def _set_http_client(self, http_client: AsyncHTTPClient) -> None:
        assert isinstance(http_client, httpx2.AsyncClient)
        self._client._client = http_client  # pyright: ignore[reportPrivateUsage]


def _removed_keywords(before: JsonValue, after: JsonValue, keyword: str, *, name_map: bool = False) -> set[str]:
    """The schema keywords whose information `after` lost from `before`.

    Mirrors the rewrites of the SDK's `transform_schema()` (`anthropic/lib/_parse/_transform.py`, checked against
    1.15.0 and 2.21.0): `oneOf` becomes `anyOf`, an object's `additionalProperties` becomes `false`, a `$ref` drops its
    siblings, 2.x drops a `type` beside a primitive `enum` or `const`, and unsupported keywords fold into the
    description. Compare against that file when an SDK bump changes them.

    `keyword` names the keyword `before` is the value of, and `name_map` marks a map of names to schemas, like
    `properties`.
    """
    if isinstance(before, dict):
        return {keyword} if not isinstance(after, dict) else _removed_dict_keywords(before, after, keyword, name_map)
    if isinstance(before, list):
        return {keyword} if not isinstance(after, list) else _removed_list_keywords(before, after, keyword)
    return set() if before == after else {keyword}


_NON_CONSTRAINT_KEYWORDS = frozenset({'default', 'deprecated', 'description', 'examples', 'discriminator'})
"""Keywords whose loss isn't a lost constraint.

`default`, `deprecated`, `description`, `examples` and `discriminator` annotate a schema without restricting what
validates against it. The SDK drops the `description` beside a `$ref`.
"""


def _is_unconstraining_keyword(key: str, before: dict[str, JsonValue], after: dict[str, JsonValue]) -> bool:
    """Whether the SDK's removal of `key` from the schema `before`, which became `after`, loses no constraint."""
    return (
        key in _NON_CONSTRAINT_KEYWORDS
        # The SDK replaces the `additionalProperties` of an object, and `AnthropicJsonSchemaTransformer` warns
        # about a `dict` field's own.
        or (key == 'additionalProperties' and before.get('type') == 'object')
        # A `type` dropped beside a primitive `enum` or `const`: 1.x drops it beside an `anyOf` or `allOf`, and 2.x
        # everywhere. `AnthropicJsonSchemaTransformer` puts the second back, and a warning about either would leave the
        # user nothing to change.
        or (key == 'type' and ('enum' in after or 'const' in after))
    )


def _removed_dict_keywords(
    before: dict[str, JsonValue], after: dict[str, JsonValue], keyword: str, name_map: bool
) -> set[str]:
    removed: set[str] = set()
    for key, value in before.items():
        # In a map of names to schemas, these are a property or definition name, and its schema still counts.
        if not name_map and _is_unconstraining_keyword(key, before, after):
            continue
        child_keyword = keyword if name_map else key
        # The SDK rewrites `oneOf` as `anyOf` with the same members, unless the schema has an `anyOf` already.
        remapped = key == 'oneOf' and 'anyOf' not in before and 'anyOf' in after and not name_map
        after_key = 'anyOf' if remapped else key
        if after_key in after:
            child_name_map = not name_map and SUBSCHEMA_KEYWORDS.get(key) == 'schema_map'
            removed |= _removed_keywords(value, after[after_key], child_keyword, name_map=child_name_map)
        else:
            removed.add(child_keyword)
    return removed


def _removed_list_keywords(before: list[JsonValue], after: list[JsonValue], keyword: str) -> set[str]:
    if len(before) > len(after):
        return {keyword}
    removed: set[str] = set()
    # `transform_schema()` keeps list order, so each item is compared with the one at its own position. A client can
    # submit a list of any length, so the comparison stays linear.
    for before_item, after_item in zip(before, after):
        removed |= _removed_keywords(before_item, after_item, keyword)
    return removed


_PRIMITIVE_SCHEMA_TYPES = frozenset({'string', 'integer', 'number', 'boolean', 'null'})


def _restore_literal_types(before: JsonValue, after: JsonValue, *, name_map: bool = False) -> None:
    """Put back in `after`, in place, the `type` the SDK's `transform_schema()` dropped beside an `enum` or `const`.

    From 2.x, `transform_schema()` drops the `type` of a schema with a primitive `enum` or `const` (`has_literals` in
    `anthropic/lib/_parse/_transform.py`). The literals don't keep the value's JSON type: given
    `{'enum': ['1', '2', '3']}`, `claude-haiku-5-5` answers `2`, not `'2'`, which fails validation and costs a retry.
    With the `type` beside the `enum`, it answers `'2'`. https://github.com/pydantic/pydantic-ai/issues/18884
    `AnthropicJsonSchemaTransformer` runs this for all Anthropic clients so 2.x matches locked 1.x behavior.

    The `type` goes back only where 1.x keeps it: 1.x drops it from a schema with an `anyOf`, `oneOf` or `allOf`, which
    `transform_schema()` writes as an `anyOf` or `allOf`. Only single primitive string types (`_PRIMITIVE_SCHEMA_TYPES`)
    are restored: Anthropic's strict schema API accepts `{'const': None, 'type': 'null'}` (both strict tools and
    `output_config.format`, HTTP 200 on `claude-haiku-5-5`), and rejects `type: None`, `type: 'object'`, and list
    `type` values (including `['string', 'null']`, `['string', 'integer']`, and `['string']`) beside `enum` with HTTP
    400. SDK 2.x also skips adding `additionalProperties: false` / `items` for `'object'` / `'array'` when
    `has_literals` clears `type_`. `after` mirrors `before` as `_removed_keywords` describes, so each schema is
    compared with its counterpart, and `name_map` marks a map of names to schemas.
    """
    if (
        not name_map
        and isinstance(before, dict)
        and isinstance(after, dict)
        and ('enum' in after or 'const' in after)
        and isinstance(type_ := before.get('type'), str)
        and type_ in _PRIMITIVE_SCHEMA_TYPES
        and not any(key in after for key in ('type', 'anyOf', 'allOf'))
    ):
        after['type'] = type_
    for before_child, after_child, child_name_map in _counterparts(before, after, name_map):
        _restore_literal_types(before_child, after_child, name_map=child_name_map)


def _counterparts(before: JsonValue, after: JsonValue, name_map: bool) -> Iterator[tuple[JsonValue, JsonValue, bool]]:
    """Each value inside `before`, the one `transform_schema()` made of it in `after`, and whether it maps names.

    A map of names to schemas, like `properties`, has names for keys, so a key there is never a keyword.
    """
    if isinstance(before, dict) and isinstance(after, dict):
        for key, value in before.items():
            # The SDK rewrites `oneOf` as `anyOf` with the same members, unless `anyOf` is a list already. In a map of
            # names to schemas, `oneOf` is a name.
            remapped = key == 'oneOf' and not isinstance(before.get('anyOf'), list) and not name_map
            after_key = 'anyOf' if remapped else key
            if after_key in after:
                yield value, after[after_key], not name_map and SUBSCHEMA_KEYWORDS.get(key) == 'schema_map'
    elif isinstance(before, list) and isinstance(after, list):
        for before_item, after_item in zip(before, after):
            yield before_item, after_item, False


@dataclass(init=False)
class AnthropicJsonSchemaTransformer(JsonSchemaTransformer):
    """Transforms schemas to the subset supported by Anthropic structured outputs.

    Transformation is applied when:
    - `NativeOutput` is used as the `output_type` of the Agent
    - `strict=True` is set on the `Tool`

    The behavior of this transformer differs from the OpenAI one in that it sets `Tool.strict=False` by default when not explicitly set to True.

    Example:
        ```python
        from pydantic_ai import Agent

        agent = Agent('anthropic:claude-sonnet-4-6')

        @agent.tool_plain  # -> defaults to strict=False
        def my_tool(x: str) -> dict[str, int]:
            ...
        ```

    Anthropic's SDK `transform_schema()` automatically:
    - Adds `additionalProperties: false` to all objects (required by API)
    - Removes unsupported constraints (minLength, pattern, etc.)
    - Moves removed constraints to description field
    - Removes title and $schema fields
    """

    _lost_keywords: tuple[str, ...] = field(default=(), init=False, repr=False, compare=False)
    """The schema keywords whose information `transform_schema()` removed in the last `strict=True` walk, sorted."""

    def walk(self) -> JsonSchema:
        schema = super().walk()

        # The caller (pydantic_ai.models._customize_tool_def or _customize_output_object) coalesces
        # - output_object.strict = self.is_strict_compatible
        # - tool_def.strict = self.is_strict_compatible
        # the reason we don't default to `strict=True` is that the transformation could be lossy
        # so in order to change the behavior (default to True), we need to come up with logic that will check for lossiness
        # https://github.com/pydantic/pydantic-ai/issues/3541
        self.is_strict_compatible = self.strict is True  # not compatible when strict is False/None

        if self.strict is True:
            from anthropic import transform_schema

            transformed_schema = transform_schema(schema)
            _restore_literal_types(schema, transformed_schema)
            self._lost_keywords = tuple(sorted(_removed_keywords(schema, transformed_schema, 'schema')))
            return transformed_schema
        else:
            return schema

    def _handle_object(self, schema: JsonSchema) -> JsonSchema:
        schema = super()._handle_object(schema)
        if self.strict is True and not _COUNTING_STRICT_SCHEMAS.get():
            additional_properties = schema.get('additionalProperties')
            if isinstance(additional_properties, dict) or additional_properties is True:
                warnings.warn(
                    '`dict` fields are not supported by Anthropic in strict mode '
                    '(including `NativeOutput`, which is automatically selected when thinking is enabled). '
                    "Anthropic's schema transformation sets `additionalProperties` to `false`, "
                    'which forces the model to return `{}`. '
                    'Use a `list` of `tuple[str, str]`, or a `TypedDict` or `dataclass` '
                    'with explicit `key` and `value` fields, '
                    'or set `output_type=PromptedOutput(...)`.',
                    UserWarning,
                )
        return schema

    def transform(self, schema: JsonSchema) -> JsonSchema:
        schema.pop('title', None)
        schema.pop('$schema', None)
        if self.strict is True:
            _const_to_typed_enum(schema)
        return schema


class _ClaudeAPIJsonSchemaTransformer(AnthropicJsonSchemaTransformer):  # pyright: ignore[reportUnusedClass]
    """Moves a root draft-07 `definitions` under `$defs` in strict schemas, for plain `AsyncAnthropic` clients.

    Anthropic's SDK `transform_schema()` keeps only `$defs`, so with `strict=True`, once a `$ref` outside `definitions`
    points into one of its entries, every entry is moved under `$defs` first. If the moved schema fails, the schema is
    transformed as written.

    The move is verified on the Claude API only, so `AnthropicModel` gives it to plain `AsyncAnthropic` clients alone,
    proxies and the Pydantic AI Gateway included.
    """

    def walk(self) -> JsonSchema:
        # `transform_schema()` keeps only `$defs`: it moves draft-07 `definitions`, where zod v4 and `pydantic.v1` put
        # subschemas, into the description, leaving the `$ref`s into them pointing at nothing. Anthropic also rejects a
        # strict schema that has both keys. So once a `$ref` outside `definitions` points into one of its entries,
        # every entry goes under `$defs`, as if the schema had been written with `$defs`, and an entry whose name
        # `$defs` already uses gets a fresh `<name>_<n>`. A `definitions` that nothing outside points into is left to
        # `transform_schema()`, which Anthropic accepts, while an untyped entry under `$defs` would make it raise.
        # What Anthropic accepts and rejects, here and below, is from live requests to `claude-haiku-4-5`:
        # https://github.com/pydantic/pydantic-ai/pull/15392
        definitions = self.schema.get('definitions')
        outside = {key: value for key, value in self.schema.items() if key != 'definitions'}
        defs = outside.get('$defs', {})
        if (
            self.strict is True
            and is_str_dict(definitions)
            and is_str_dict(defs)
            and any(self._refs_into_definitions(outside, definitions))
        ):
            defs = dict(defs)
            targets: dict[str, str] = {}
            for name, definition in definitions.items():
                target, suffix = name, 1
                while target in defs or (target != name and target in definitions):
                    target, suffix = f'{name}_{suffix}', suffix + 1
                defs[target] = definition
                targets[name] = target
            moved: JsonSchema = deepcopy({**outside, '$defs': defs})
            for node, name, rest in self._refs_into_definitions(moved, definitions):
                escaped = targets[name].replace('~', '~0').replace('/', '~1')
                node['$ref'] = f'#/$defs/{escaped}{rest}'
            # The move is best effort. When the moved schema fails, because a moved entry isn't a schema the walk can
            # take or one `transform_schema()` can type (such as `{}`), or a subclass takes other constructor
            # arguments, the schema is transformed as written instead: `definitions` folds into the description and its
            # `$ref`s dangle, which Anthropic accepts in a tool sent without `strict` and rejects with a 400 in a tool
            # sent with it. The moved schema has no `definitions` left, so its own walk moves nothing. Its first walk is
            # a trial, so that a moved schema that fails doesn't warn about the `dict` fields of a schema that isn't
            # sent. A walk changes its transformer's definitions in place, so the second one has its own transformer.
            with suppress(UserError, ValueError, TypeError):
                trial, final = (
                    type(self)(
                        moved,
                        strict=True,
                        prefer_inlined_defs=self.prefer_inlined_defs,
                        simplify_nullable_unions=self.simplify_nullable_unions,
                    )
                    for _ in range(2)
                )
                token = _COUNTING_STRICT_SCHEMAS.set(True)
                try:
                    trial.walk()
                finally:
                    _COUNTING_STRICT_SCHEMAS.reset(token)
                transformed = final.walk()
                self._lost_keywords = final._lost_keywords
                return transformed

        return super().walk()

    @staticmethod
    def _refs_into_definitions(
        schema: Subschema, definitions: Mapping[str, object]
    ) -> Iterator[tuple[dict[str, object], str, str]]:
        """Each node under `schema` whose `$ref` points into an entry of root `definitions`.

        Yields the node, the entry's name, and the rest of the `$ref`'s JSON pointer past the entry. A `$ref` in data
        like `examples` is skipped, and so is one to a name `definitions` doesn't have, which would otherwise bind to a
        `$defs` entry of that name.
        """
        pending: list[Subschema] = [schema]
        while pending:
            node = pending.pop()
            if isinstance(node, dict):
                if isinstance(ref := node.get('$ref'), str) and ref.startswith('#/definitions/'):
                    token, slash, rest = ref.removeprefix('#/definitions/').partition('/')
                    if (name := token.replace('~1', '/').replace('~0', '~')) in definitions:
                        yield node, name, f'{slash}{rest}'
                pending.extend(iter_subschemas(node))


def _const_to_typed_enum(schema: JsonSchema) -> None:
    """Rewrite a scalar `const` as a typed one-value `enum`, which Anthropic's `transform_schema()` keeps.

    Before SDK 2.7.0, `transform_schema()` moves a `const` into the description, leaving the value unconstrained,
    while it keeps an `enum`. Pydantic emits a typed `const` for a single-value `Literal`, such as a discriminator
    field. A described `Enum`, `Choices()` and `BoolCriteria` render their options as `anyOf` of untyped `const`s,
    which get the type of their value, as older SDKs reject a node without a `type`. SDK 2.7.0 and later keep
    the `enum` and drop its redundant `type`; retain this conversion for supported older SDKs.
    """
    const = schema.get('const')
    # `bool` before `int`, which it subclasses.
    if isinstance(const, bool):
        type_ = 'boolean'
    elif isinstance(const, str):
        type_ = 'string'
    elif isinstance(const, int):
        type_ = 'integer'
    elif isinstance(const, float):
        type_ = 'number'
    else:
        return
    del schema['const']
    schema.setdefault('type', type_)
    schema['enum'] = [const]
