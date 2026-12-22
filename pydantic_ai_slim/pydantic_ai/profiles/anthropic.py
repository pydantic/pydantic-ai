from __future__ import annotations as _annotations

from contextvars import ContextVar
from typing import Literal, TypeAlias

from .._file_input import KNOWN_IMAGE_MEDIA_TYPES
from ..native_tools import (
    AdvisorTool,
    CodeExecutionTool,
    MCPServerTool,
    MemoryTool,
    WebFetchTool,
    WebSearchTool,
)
from ..native_tools._tool_search import ToolSearchTool
from ..settings import ThinkingEffort, ThinkingLevel
from . import ModelProfile

_ANTHROPIC_BASE_BUILTINS = frozenset({WebSearchTool, CodeExecutionTool, WebFetchTool, MemoryTool, MCPServerTool})
"""Native tool types Anthropic generally supports across the model line. Mirrors
`AnthropicModel.supported_native_tools()` minus `ToolSearchTool`, which is gated per model in the profile below,
and `ComputerTool`, which `AnthropicProvider` adds per model."""

_INLINE_SYSTEM_PROMPT_MODEL_PREFIXES = (
    'claude-fable-5',
    'claude-mythos-5',
    'claude-opus-4-8',
    'claude-opus-5',
    'claude-sonnet-5-6',
)
"""Models that honor a `{'role': 'system'}` entry inside the Messages API's `messages` array.

This is the list Anthropic publishes for the feature, and accepting the entry is not the same as
honoring it. Older models reject it outright (`role 'system' is not supported on this model`), but
`claude-sonnet-5` returns 200 and then ignores it — the docs say the feature "is not available on
Claude Sonnet 5; use the top-level `system` field instead", and measuring agrees: asked to lift a
restriction the top-level prompt set, it refuses every time where Opus 5 complies every time, and on
a plain formatting instruction the `<system>`-tagged fallback actually lands more often than the
entry does. So Sonnet 5 is deliberately absent, and a 200 is not evidence for adding a model here.

`claude-sonnet-5-5` is published as supported but is deliberately absent: it credited the native entry to the user
when asked who said what, and with the sealed `<system>` rendering (`needs_sealed_system_blocks`) it attributed the
application's instructions correctly and followed steering after a tool result more reliably.

`claude-sonnet-5-6` honoured the native entry on 6 of 6 live runs where its top-level prompt set the opposite
instruction, where Claude Sonnet 5 and Sonnet 5.5 honoured it on none, so it is listed.

`claude-mythos-5` is published as supported but isn't reachable with our credentials.

`claude-haiku-5-5` is published as supported and honors the entry, but is deliberately absent: it gets the sealed
`<system>` rendering instead (`needs_sealed_system_blocks`), which measured equal or better on every cell
(instruction changes, a genuine change next to a lookalike, request-scoped prompts), at +1.4% cost per cached
conversation with the prefix unchanged. The unsealed fallback was worse than the entry on instruction history, so
it's the sealed one or neither. Request-scoped entries have their own list:
`_REQUEST_SCOPED_SYSTEM_PROMPT_MODEL_PREFIXES` in `providers/anthropic.py`.

It lives here rather than beside `AnthropicProvider` so `OpenRouterProvider` can share it without the `anthropic`
SDK. It's a fact about Anthropic's API, not the model family, so `anthropic_model_profile()` doesn't apply it: the
Bedrock Converse API and other OpenAI-compatible gateways share that profile.
"""

ANTHROPIC_SAMPLING_PARAMS = ('temperature', 'top_p', 'top_k')
"""The unified sampling settings gated by `anthropic_disallows_sampling_settings`.

Models whose profile sets that flag reject these settings outright with a 400, so every provider
serving them has to drop and warn rather than forward. It lives here rather than beside either
model because `models/bedrock.py` cannot import from `models/anthropic/` without pulling the
`anthropic` SDK into the `bedrock` extra.
"""

_COUNTING_STRICT_SCHEMAS: ContextVar[bool] = ContextVar('pydantic_ai_counting_strict_schemas', default=False)
"""Set while schemas are transformed on trial, or only to count them against Anthropic's strict schema limits.

The transformer then doesn't warn about a strict schema that may not be sent. It lives here, rather than beside either
model, because `models/bedrock.py` cannot import from `models/anthropic/` without the `anthropic` SDK.
"""

# The standard strict-schema limits, and the Claude 5.6 models whose raised limits `AnthropicProvider` sets on the
# Claude API (verified live, 2026-12-21: 256 strict tools accepted, and no optional- or union-parameter limits).
# The standard values are the single source for `anthropic_model_profile()`, the provider's non-5.6 values, the
# per-client resets in `AnthropicModel`, and the fallbacks in `models._anthropic_schema_limits`.
_STANDARD_MAX_STRICT_TOOLS = 20
_STANDARD_MAX_STRICT_OPTIONAL_PARAMETERS = 24
_STANDARD_MAX_STRICT_UNION_PARAMETERS = 16
_RAISED_MAX_STRICT_TOOLS = 256
_RAISED_STRICT_SCHEMA_LIMIT_MODEL_PREFIXES = ('claude-opus-5-6', 'claude-sonnet-5-6')

AnthropicCodeExecutionToolVersion: TypeAlias = Literal['20250825', '20260120']
"""Concrete Anthropic code execution tool version to send for `CodeExecutionTool`."""

AnthropicComputerToolVersion: TypeAlias = Literal['computer_toolset_20260801', 'computer_20251124', 'computer_20250124']
"""Anthropic computer use tool version to send for `ComputerTool`."""

_ANTHROPIC_CODE_EXECUTION_20260120_MODEL_PREFIXES = (
    'claude-fable-5',
    'claude-mythos-5',
    'claude-opus-4-5',
    'claude-opus-4-6',
    'claude-opus-4-7',
    'claude-opus-4-8',
    'claude-opus-5',
    'claude-sonnet-4-5',
    'claude-sonnet-4-6',
    'claude-sonnet-5',
    'claude-haiku-5-5',
)


class AnthropicModelProfile(ModelProfile, total=False):
    """Profile for models used with `AnthropicModel`.

    ALL FIELDS MUST BE `anthropic_` PREFIXED SO YOU CAN MERGE THEM WITH OTHER MODELS.
    """

    anthropic_supports_fast_speed: bool
    """Whether the model supports fast inference speed (`anthropic_speed='fast'`). Default: `False`.

    Currently Claude Opus 4.6, 4.7, 4.8, 5, and 5.5, Fable 5.2, and Mythos 5.2 support fast mode. Claude Opus
    5.6 is excluded: the Claude API rejects `speed: 'fast'` on it (verified live), and Anthropic documents
    fast mode for it on Claude Models on Google Cloud first, where the Google Cloud client enables it.
    The Bedrock, Bedrock Mantle, Vertex AI, and Foundry clients never send `speed` for any model, Opus 5.5 included,
    whatever this flag says. See the Anthropic docs for the latest list.
    """

    anthropic_supports_adaptive_thinking: bool
    """Whether the model supports adaptive thinking (Sonnet 4.6+, Opus 4.6+, Haiku 5.5). Default: `False`.

    When True, unified `thinking` translates to `{'type': 'adaptive'}`.
    When False, it translates to `{'type': 'enabled', 'budget_tokens': N}`.

    Adaptive thinking, unlike extended thinking, accepts a forced `tool_choice`, so this also decides whether
    an explicit forcing `tool_choice` raises alongside unified `thinking`.
    """

    anthropic_supports_effort: bool
    """Whether the model supports the `effort` parameter in `output_config` (Opus 4.5+, Sonnet 4.6+, Haiku 5.5). Default: `False`.

    When True and the unified thinking level is a string (e.g. 'high'), it is also
    mapped to `output_config.effort`.
    """

    anthropic_supports_dynamic_filtering: bool
    """Whether the model supports Anthropic-managed dynamic filtering for web search/fetch. Default: `False`.

    When enabled, Pydantic AI selects the `web_search_20260209` / `web_fetch_20260209` tool versions,
    which let Claude filter web results via code execution before they enter context. Anthropic web tool
    `provider_settings` can select the `20260318` versions instead, which also support dynamic filtering.
    """

    anthropic_supports_xhigh_effort: bool
    """Whether the model supports the `xhigh` effort value in `output_config`. Default: `False`.

    Claude Opus 4.7, 4.8, and 5, Sonnet 5, Fable 5, Mythos 5, and Haiku 5.5 accept `xhigh`;
    on other models, unified `thinking='xhigh'` uses `max` instead, or `high` where `max` isn't supported either.
    """

    anthropic_supports_max_effort: bool
    """Whether the model supports the `max` effort value in `output_config`. Default: `True`.

    Disabled for Claude Opus 4.5, which accepts only `low`, `medium`, and `high`. When disabled, unified
    `thinking='max'` falls back to the highest effort the model accepts (`high` on Claude Opus 4.5), and so
    does `thinking='xhigh'` where it would otherwise map to `max`. Explicit `anthropic_effort='max'` settings
    are still passed through unchanged.
    """

    anthropic_disallows_budget_thinking: bool
    """Whether the model rejects budget-based thinking settings. Default: `False`.

    Claude Opus 4.7, 4.8, 5, and Haiku 5.5 require adaptive thinking and return a 400 for
    `{'type': 'enabled', 'budget_tokens': ...}`.
    """

    anthropic_disallows_sampling_settings: bool
    """Whether the model rejects sampling settings like `temperature` and `top_p`. Default: `False`.

    Claude Opus 4.7, 4.8, 5, and 5.5, plus Haiku 5.5, require these settings to be omitted from
    request payloads.
    """

    anthropic_restricts_sampling_with_thinking: bool
    """Whether the model takes `temperature` only at `1`, `top_p` only from `0.95`, and no `top_k` while it thinks.
    Default: `False`.

    Set for every Claude model, which rejects any other `temperature`, a lower `top_p`, or a `top_k` with a 400
    while thinking. See
    [Anthropic's docs](https://platform.claude.com/docs/en/build-with-claude/extended-thinking#feature-compatibility).
    """

    anthropic_disallows_temperature_with_top_p: bool
    """Whether the model rejects `temperature` and `top_p` set together. Default: `False`.

    Claude Haiku 4.5, Sonnet 4.5 and 4.6, and Opus 4.5 and 4.6 accept one or the other, and return a 400 for both.
    """

    anthropic_disallows_top_effort_when_thinking_disabled: bool
    """Whether the model rejects `xhigh`/`max` effort while thinking is explicitly disabled. Default: `False`.

    Claude Opus 5 and Haiku 5.5 cap effort at `high` when `anthropic_thinking={'type': 'disabled'}` and return a
    400 for `xhigh` or `max`, as does Claude Sonnet 5.5 with `{'type': 'between_tools'}`; Claude Opus 4.8 accepts the
    same combination. Claude Opus 5.5 and 5.6 and Claude Sonnet 5.6 can't disable thinking at any effort level, so
    the flag doesn't apply to them.
    """

    anthropic_disables_thinking_with_between_tools: bool
    """Whether `thinking=False` sends `{'type': 'between_tools'}` rather than `{'type': 'disabled'}`. Default: `False`.

    Claude Sonnet 5.5 rejects `{'type': 'disabled'}` and turns thinking off with `{'type': 'between_tools'}` instead:
    the model doesn't think before responding, and the short updates it writes between tool calls come back as
    thinking blocks.
    """

    anthropic_default_code_execution_tool_version: AnthropicCodeExecutionToolVersion
    """The Anthropic code execution tool version used when `anthropic_code_execution_tool_version='auto'`. Default: `'20250825'`."""

    anthropic_supported_code_execution_tool_versions: tuple[AnthropicCodeExecutionToolVersion, ...]
    """The Anthropic code execution tool versions supported by the model. Default: `('20250825',)`."""

    anthropic_supports_task_budgets: bool
    """Whether the model supports `output_config.task_budget`. Default: `False`.

    Anthropic currently documents task budgets as a Claude Opus 4.7 / 4.8 / 5 / 5.5 and Haiku 5.5 beta feature.
    """

    anthropic_computer_tool_version: AnthropicComputerToolVersion
    """Which Anthropic computer use tool or toolset is sent for a [`ComputerTool`][pydantic_ai.native_tools.ComputerTool]. Default: `'computer_20250124'`.

    Whether `ComputerTool` is sent at all depends on `supported_native_tools`.
    """

    anthropic_supports_on_demand_compaction: bool
    """Deprecated: use [`supports_compaction_on_demand`][pydantic_ai.profiles.ModelProfile.supports_compaction_on_demand] instead.

    Translated (with a deprecation warning) whenever profiles are merged.
    """

    anthropic_supports_forced_tool_choice: bool
    """Deprecated: use [`supports_forced_tool_choice`][pydantic_ai.profiles.ModelProfile.supports_forced_tool_choice] instead.

    Translated (with a deprecation warning) whenever profiles are merged.
    """

    anthropic_max_output_tokens: int | None
    """The most output tokens the model can generate in one response, thinking included. Default: `None` (unknown).

    `AnthropicModel` sends it as `max_tokens` when the request doesn't set one, so responses are only cut off at the
    model's limit, like on APIs where the output limit is optional, and lowers a `max_tokens` above it to it, as
    Anthropic rejects that with a 400. `BedrockConverseModel` does the same for Claude.
    """

    anthropic_rejects_max_tokens_beyond_context_window: bool
    """Whether the model rejects a request whose input plus `max_tokens` exceeds its context window. Default: `False`.

    Claude models older than Claude Sonnet 4.5 answer such a request with a 400, where later models accept it and stop
    at the context window. When True, a request that doesn't set `max_tokens` gets the lower default of 4096, so a
    conversation close to the context window still fits. It's also set for Claude 3 and 3.5, whose maximum output
    (4,096 or 8,192 tokens) is below the higher default.
    """

    anthropic_binds_thinking_blocks: bool
    """Whether the model binds each thinking block to the conversation prefix that produced it. Default: `False`.

    Claude Fable 5.1 and 5.2, Claude Mythos 5.2, Claude Opus 5.5 and 5.6, Claude Sonnet 5.5 and 5.6, and Claude
    Haiku 5.5 bind replayed thinking blocks to the conversation prefix. Anthropic documents a 400 after `system`,
    `tools`, or earlier `messages` change; on Fable 5.1, Opus 5.5, Sonnet 5.5, and Haiku 5.5, for accounts created
    before 31 August 2026, the error requires `thinking.block_binding.prefix_mismatch_behavior`. Fable 5.2,
    Mythos 5.2, and both 5.6 models return it on every account (verified live).
    When True, Pydantic AI preserves the account's default behavior on the first request; if Anthropic
    rejects a stale block, it retries once with `thinking.block_binding.prefix_mismatch_behavior='drop_block'`
    and warns after the retry succeeds. See [Anthropic's thinking troubleshooting
    guide](https://platform.claude.com/docs/en/build-with-claude/thinking-troubleshooting).
    """

    anthropic_distrusts_system_after_tool_result: bool
    """Whether the model can read a mid-conversation `system` entry that directly follows a tool result as part of the tool output. Default: `False`.

    Claude Haiku 5.5 can read a `{'role': 'system'}` entry that directly follows a `tool_result` as part of the tool
    output, and so not follow it, as [Anthropic's
    docs](https://platform.claude.com/docs/en/build-with-claude/mid-conversation-system-messages#placement-after-tool-results)
    note. That's where a loaded on-demand capability's instructions and an instruction change during a tool loop
    land. When True, `AnthropicModel` ends that user turn with a short text block saying the tool results end
    there and the system message comes from the application. Measured live, that block took Haiku 5.5 from 12 to
    64 of 64 runs following a rule change; Sonnet 5.5 and Opus 5.5 followed it without the block.

    It only applies when a native entry is used. Haiku 5.5's default profile sends its lasting system messages as
    sealed `<system>` blocks instead (`needs_sealed_system_blocks`), so that leaves its request-scoped entries.
    """

    anthropic_accepts_file_and_container_ids: bool
    """Whether the API accepts Anthropic Files API file IDs and code execution container IDs. Default: `True`.

    `AnthropicModel` sets it to `False` on the Bedrock, Vertex AI and Foundry clients. There, an
    [`UploadedFile`][pydantic_ai.messages.UploadedFile] from Anthropic raises a `UserError`, a
    [`CodeExecutionTool`][pydantic_ai.native_tools.CodeExecutionTool]'s Anthropic files aren't uploaded to its
    container, and no container from earlier in the history, including a paused turn's, is sent.
    """

    anthropic_enforces_strict_schema_limits: bool
    """Whether the API rejects a request whose strict schemas exceed Anthropic's explicit complexity limits. Default: `False`.

    Anthropic counts strict tools, optional parameters and union-typed parameters across all strict schemas in a
    request, and rejects recursive schemas, as described under [schema complexity
    limits](https://platform.claude.com/docs/en/build-with-claude/structured-outputs#schema-complexity-limits). When
    True, an `output_type` that doesn't pick an output mode uses non-strict Tool Output instead of Native Output where
    the Native Output schema wouldn't fit, and a request that explicitly asks for strict schemas over a limit raises a
    [`ModelRequestRejectedError`][pydantic_ai.exceptions.ModelRequestRejectedError] before it's sent.
    """

    anthropic_max_strict_tools: int
    """The most strict tools (`strict=True`, plus a Native Output schema) one request may carry. Default: `20`.

    `AnthropicModel` rejects a request over it before sending, where `anthropic_enforces_strict_schema_limits`
    is on. On Claude Opus 5.6 and Sonnet 5.6 the Claude API allows 256; `AnthropicProvider` sets that for the
    5.6 models, and `AnthropicModel` resets it to the standard value on the Google Cloud, Bedrock, Bedrock
    Mantle, and Claude Platform on AWS clients, whose 5.6 limits are unverified.
    """

    anthropic_max_strict_optional_parameters: int | None
    """The most optional parameters across a request's strict schemas. Default: `24`; `None` means no limit.

    On Claude Opus 5.6 and Sonnet 5.6 the Claude API applies no optional-parameter limit (verified live);
    `AnthropicProvider` sets `None` for the 5.6 models, and `AnthropicModel` resets it to the standard value
    on the unverified clients named under `anthropic_max_strict_tools`.
    """

    anthropic_max_strict_union_parameters: int | None
    """The most union-typed parameters across a request's strict schemas. Default: `16`; `None` means no limit.

    On Claude Opus 5.6 and Sonnet 5.6 the Claude API applies no union-parameter limit; `AnthropicProvider`
    sets `None` for the 5.6 models, and `AnthropicModel` resets it to the standard value on the unverified
    clients named under `anthropic_max_strict_tools`. Recursive schemas are refused before sending at any of these
    limits: the API rejects recursion through `$defs` or `definitions` with a 400, and accepts a reference to the
    root schema (`{'$ref': '#'}`) but ends the response with `schema_enforcement_failed`.
    """

    anthropic_supports_strict_tool_definition: bool
    """Whether a tool can be sent with `strict`, where `supports_json_schema_output` is on. Default: `True`.

    When False, a tool with `strict=True` is sent without it, as on a model without structured outputs, and Pydantic AI
    still validates the model's arguments. Native output is unaffected.
    """

    anthropic_supports_message_batches: bool
    """Whether the endpoint serves the Claude API's
    [Message Batches](https://platform.claude.com/docs/en/build-with-claude/batch-processing). Default: `False`.

    [`BatchModelRequests`][pydantic_ai.capabilities.BatchModelRequests] and
    [`model_request_batch`][pydantic_ai.direct.model_request_batch] use it. `AnthropicModel` sets it for an
    `AsyncAnthropic` client, and not for the Bedrock, Vertex AI and Microsoft Foundry clients, whose platforms batch
    through jobs of their own. Message Batches are sent through an `AsyncAnthropic` client, so setting this for another
    client class raises a `UserError` when a request is batched.
    """

    anthropic_count_tokens_accepts_server_tools: bool
    """Whether the `count_tokens` endpoint accepts the web search, web fetch, code execution, tool search and advisor
    tools. Default: `False`.

    When True, `AnthropicModel.count_tokens` sends those tools, and the advisor's history blocks, as the real request
    does, so the count matches its `input_tokens`. Without them, the count leaves out their definitions, and the
    Anthropic API rejects a count whose function tools are all deferred with a 400. When the provider's profile doesn't
    set it, `AnthropicModel` turns it on for the `AsyncAnthropic` client and leaves it off for the Bedrock, Vertex AI
    and Foundry clients, whose count endpoints haven't been verified to accept them. Of the endpoints an
    `AsyncAnthropic` client reaches, the Anthropic API's and Pydantic AI Gateway's are verified: set it to `False` if
    your client's `base_url` points at a proxy whose count endpoint rejects server tools.
    """

    anthropic_calls_cited_web_tools_directly: bool
    """Whether a request that asks for citations sends the `20260209` or `20260318` web tools it cites with
    `allowed_callers=['direct']`, so their results are cited. Default: `False`.

    See [Web Tool Callers](../models/anthropic.md#web-tool-callers) for the requests that keep the default callers.
    When the provider's profile doesn't set it, `AnthropicModel` turns it on for the `AsyncAnthropic` client and leaves
    it off for every other client. Of those, Claude Platform on AWS (`AsyncAnthropicAWS`) and Microsoft Foundry also
    send those versions, but haven't been verified to accept `allowed_callers` with citations.
    """

    anthropic_fits_thinking_budget_to_max_tokens: bool
    """Whether to lower the `budget_tokens` that unified `thinking` maps to when an explicit `max_tokens` is at or below
    it, which the Claude API rejects. Default: `False`.

    The budget becomes `max_tokens - 4096`, at least 1024. It isn't changed when `max_tokens` is 1024 or less, when the
    request has the `interleaved-thinking-2025-05-14` beta, or when `anthropic_thinking` sets the budget. When the
    provider's profile doesn't set it, `AnthropicModel` turns it on for Claude models on the `AsyncAnthropic` client,
    and leaves it off for the other clients, where it's unverified.
    """

    anthropic_supports_inference_geo: bool
    """Whether the endpoint takes the `inference_geo` request parameter for
    [data residency](https://platform.claude.com/docs/en/manage-claude/data-residency). Default: `False`.

    When False, [`anthropic_inference_geo`][pydantic_ai.models.anthropic.AnthropicModelSettings.anthropic_inference_geo]
    is ignored with a `UserWarning`. When the provider's profile doesn't set it, `AnthropicModel` turns it on for the
    `AsyncAnthropic` client, which also serves Claude Platform on AWS and Claude on Google Cloud (Anthropic managed),
    and leaves it off for the Bedrock, Vertex AI and Foundry clients, where the endpoint or deployment decides the
    inference region. Set it in the provider's profile or with `profile=` for a client that forwards the parameter to
    the Claude API. It doesn't depend on the model: models that don't support data residency reject the parameter
    with a 400.
    """

    anthropic_supports_message_threads: bool
    """Whether the endpoint serves Anthropic
    [message threads](https://platform.claude.com/docs/en/build-with-claude/message-threads). Default: `False`.

    When False,
    [`anthropic_previous_message_id`][pydantic_ai.models.anthropic.AnthropicModelSettings.anthropic_previous_message_id]
    is ignored with a `UserWarning`. When the provider's profile doesn't set it, `AnthropicModel` turns it on for the
    `AsyncAnthropic` client, which also serves Claude Platform on AWS and Claude on Google Cloud (Anthropic managed),
    and for the Foundry client, and leaves it off for the Bedrock and Vertex AI clients, where Anthropic doesn't offer
    threads. Set it in the provider's profile or with `profile=` for a client that forwards threads to the Claude API.
    """


ANTHROPIC_THINKING_BUDGET_MAP: dict[ThinkingLevel, int] = {
    True: 10000,
    'minimal': 1024,
    'low': 2048,
    'medium': 10000,
    'high': 16384,
    'xhigh': 32768,
    'max': 32768,
}
"""Maps unified thinking values to Anthropic budget_tokens for non-adaptive models."""


AnthropicEffort: TypeAlias = Literal['low', 'medium', 'high', 'xhigh', 'max']
"""Effort values Anthropic accepts at `output_config.effort`."""


ANTHROPIC_THINKING_EFFORT_MAP: dict[ThinkingEffort, AnthropicEffort] = {
    'minimal': 'low',
    'low': 'low',
    'medium': 'medium',
    'high': 'high',
    'xhigh': 'max',
    'max': 'max',
}
"""Maps unified thinking effort levels to Anthropic `output_config.effort`.

`xhigh` maps to `'max'` by default; callers that target a model with
`anthropic_supports_xhigh_effort` should pass `supports_xhigh=True` to
[`resolve_anthropic_effort`][pydantic_ai.profiles.anthropic.resolve_anthropic_effort]
to preserve `xhigh` instead of upshifting, and `supports_max=False` for a model without
`anthropic_supports_max_effort`, where `'max'` falls back to the highest level it accepts.
"""


def resolve_anthropic_effort(
    level: ThinkingEffort, *, supports_xhigh: bool, supports_max: bool = True
) -> AnthropicEffort:
    """Resolve a unified thinking effort level to the Anthropic `output_config.effort` value.

    Shared between the direct Anthropic path and any provider that translates to the
    Anthropic `output_config` wire shape (e.g. Bedrock Converse for Anthropic models).
    Keeps `ANTHROPIC_THINKING_EFFORT_MAP` as the single source of truth for the
    base mapping, while letting the `xhigh` and `max` support decisions live in one place.
    """
    if level == 'xhigh' and supports_xhigh:
        return 'xhigh'
    effort = ANTHROPIC_THINKING_EFFORT_MAP[level]
    if effort == 'max' and not supports_max:
        return 'xhigh' if supports_xhigh else 'high'
    return effort


AnthropicThinkingDisplay: TypeAlias = Literal['summarized', 'omitted']
"""Values Pydantic AI sends at `thinking.display`: a summary of the model's thinking, or only its signature."""


def resolve_anthropic_thinking_display(
    display: AnthropicThinkingDisplay | None, thinking_summary: bool | None
) -> AnthropicThinkingDisplay | None:
    """Resolve the `thinking.display` the settings ask for, or `None` when they leave it unset.

    A provider-specific `display` setting wins over the unified `thinking_summary`. A thinking block built from the
    unified `thinking` setting falls back to `'summarized'` when this returns `None`, since the newer Claude models
    default to `'omitted'` and would otherwise return empty thinking.

    Shared between the direct Anthropic path and Bedrock Converse for Claude models, like
    [`resolve_anthropic_effort`][pydantic_ai.profiles.anthropic.resolve_anthropic_effort].
    """
    if display is not None or thinking_summary is None:
        return display
    return 'summarized' if thinking_summary else 'omitted'


def anthropic_model_profile(model_name: str) -> ModelProfile | None:
    """Get the model profile for an Anthropic model."""
    models_that_support_json_schema_output = (
        'claude-fable-5',
        'claude-mythos-5',
        'claude-haiku-4-5',
        'claude-sonnet-4-5',
        'claude-sonnet-4-6',
        'claude-opus-4-1',
        'claude-opus-4-5',
        'claude-opus-4-6',
        'claude-opus-4-7',
        'claude-opus-4-8',
        'claude-opus-5',
        'claude-sonnet-5',
        'claude-haiku-5-5',
    )
    """These models support both structured outputs and strict tool calling."""
    # TODO update when new models are released that support structured outputs
    # https://docs.claude.com/en/docs/build-with-claude/structured-outputs#example-usage

    supports_json_schema_output = model_name.startswith(models_that_support_json_schema_output)
    # Claude Opus 5.6 is excluded from the `claude-opus-5` prefix: the Claude API rejects `speed: 'fast'`
    # on it (verified live, with and without the `fast-mode-2026-02-01` beta), where Anthropic documents
    # fast mode for it on Claude Models on Google Cloud first; the Google Cloud client opts it back in.
    # https://platform.claude.com/docs/en/build-with-claude/fast-mode
    anthropic_supports_fast_speed = model_name.startswith(
        (
            'claude-opus-4-6',
            'claude-opus-4-7',
            'claude-opus-4-8',
            'claude-opus-5',
            'claude-fable-5-2',
            'claude-mythos-5-2',
        )
    ) and not model_name.startswith('claude-opus-5-6')

    # Sonnet 4.6+, Opus 4.6+, and Haiku 5.5 support adaptive thinking; older models use budget-based.
    supports_adaptive = model_name.startswith(
        (
            'claude-fable-5',
            'claude-mythos-5',
            'claude-mythos-preview',
            'claude-sonnet-4-6',
            'claude-sonnet-5',
            'claude-opus-4-6',
            'claude-opus-4-7',
            'claude-opus-4-8',
            'claude-opus-5',
            'claude-haiku-5-5',
        )
    )

    supports_effort = model_name.startswith(
        (
            'claude-fable-5',
            'claude-mythos-5',
            'claude-opus-4-5',
            'claude-opus-4-6',
            'claude-opus-4-7',
            'claude-opus-4-8',
            'claude-opus-5',
            'claude-sonnet-4-6',
            'claude-sonnet-5',
            'claude-haiku-5-5',
        )
    )
    supports_xhigh_effort = model_name.startswith(
        (
            'claude-fable-5',
            'claude-mythos-5',
            'claude-opus-4-7',
            'claude-opus-4-8',
            'claude-opus-5',
            'claude-sonnet-5',
            'claude-haiku-5-5',
        )
    )
    disallows_budget_thinking = model_name.startswith(
        (
            'claude-fable-5',
            'claude-mythos-5',
            'claude-opus-4-7',
            'claude-opus-4-8',
            'claude-opus-5',
            'claude-sonnet-5',
            'claude-haiku-5-5',
        )
    )
    disallows_sampling_settings = model_name.startswith(
        (
            'claude-fable-5',
            'claude-mythos-5',
            'claude-opus-4-7',
            'claude-opus-4-8',
            'claude-opus-5',
            'claude-sonnet-5',
            'claude-haiku-5-5',
        )
    )
    # Verified live 2026-11-04. The models that set `disallows_sampling_settings` take neither.
    disallows_temperature_with_top_p = model_name.startswith(
        ('claude-haiku-4-5', 'claude-sonnet-4-5', 'claude-sonnet-4-6', 'claude-opus-4-5', 'claude-opus-4-6')
    )
    # Opus 5, Sonnet 5.5, and Haiku 5.5 cap effort at `high` while thinking is disabled; Opus 4.8 and earlier accept
    # every level. Opus 5.5 and 5.6 reject disabled thinking outright, so the effort-specific error would mislead.
    disallows_top_effort_when_thinking_disabled = (
        model_name.startswith('claude-opus-5') and not model_name.startswith(('claude-opus-5-5', 'claude-opus-5-6'))
    ) or model_name.startswith(('claude-sonnet-5-5', 'claude-haiku-5-5'))
    default_code_execution_tool_version, supported_code_execution_tool_versions = _code_execution_tool_versions(
        model_name
    )
    supports_task_budgets = model_name.startswith(
        (
            'claude-fable-5',
            'claude-mythos-5',
            'claude-opus-4-7',
            'claude-opus-4-8',
            'claude-opus-5',
            'claude-sonnet-5',
            'claude-haiku-5-5',
        )
    )

    # The `max_tokens` Anthropic's Models API reports for each model. Mythos 5 isn't reachable with our credentials;
    # Anthropic documents Mythos 5.1 as having Fable 5.1's capabilities.
    if model_name.startswith(
        (
            'claude-fable-5',
            'claude-mythos-5',
            'claude-opus-4-6',
            'claude-opus-4-7',
            'claude-opus-4-8',
            'claude-opus-5',
            'claude-sonnet-4-6',
            'claude-sonnet-5',
            'claude-haiku-5-5',
        )
    ):
        max_output_tokens: int | None = 128_000
    elif model_name.startswith(('claude-haiku-4-5', 'claude-opus-4-5', 'claude-sonnet-4-5')):
        max_output_tokens = 64_000
    else:
        max_output_tokens = None

    # Before Claude Sonnet 4.5, Anthropic rejects a request whose input plus `max_tokens` exceeds the context window:
    # Bedrock's `claude-sonnet-4-20250514` answers 192K input tokens plus 16384 with a 400 (`Input is too long for
    # requested model.`) and accepts 192K plus 4096, where Haiku 4.5 accepts 192K plus 16384. Claude 3 and 3.5 also
    # need the lower default, since their maximum output is 4,096 or 8,192 tokens.
    rejects_max_tokens_beyond_context_window = model_name in (
        'claude-opus-4',
        'claude-sonnet-4',
    ) or model_name.startswith(
        (
            'claude-3',
            'claude-4-',
            'claude-opus-4-0',
            'claude-opus-4-1',
            'claude-opus-4-2',
            'claude-opus-4@',
            'claude-sonnet-4-0',
            'claude-sonnet-4-2',
            'claude-sonnet-4@',
        )
    )

    # Anthropic documents these models as thinking when the request omits `thinking`; Fable 5, Fable 5.1, Opus 5,
    # Opus 5.5, and Sonnet 5 return thinking tokens live with no thinking parameter, where Opus 4.8 and Sonnet 4.6
    # return none. Haiku 5.5's adaptive default was verified live with `anthropic_effort='high'` and no `thinking`
    # parameter; it returned signed thinking blocks and positive thinking-token usage.
    thinking_enabled_by_default = model_name.startswith(
        (
            'claude-fable-5',
            'claude-mythos-5',
            'claude-mythos-preview',
            'claude-opus-5',
            'claude-sonnet-5',
            'claude-haiku-5-5',
        )
    )
    # Of those, Fable, Mythos, Opus 5.5 and 5.6, and Sonnet 5.6 reject both `thinking={'type': 'disabled'}` and
    # `{'type': 'between_tools'}` with a 400, so thinking can't be turned off.
    thinking_always_enabled = model_name.startswith(
        (
            'claude-fable-5',
            'claude-mythos-5',
            'claude-mythos-preview',
            'claude-opus-5-5',
            'claude-opus-5-6',
            'claude-sonnet-5-6',
        )
    )
    # Sonnet 5.5 rejects `{'type': 'disabled'}` with a 400 that names `{'type': 'between_tools'}` as the way to turn
    # thinking off, and accepts it live on the Anthropic API and Bedrock.
    disables_thinking_with_between_tools = model_name.startswith('claude-sonnet-5-5')
    distrusts_system_after_tool_result = model_name.startswith('claude-haiku-5-5')
    # Measured on the Anthropic API, where none gets a mid-conversation system role (Sonnet 5.5 and Haiku 5.5 are left
    # out of `_INLINE_SYSTEM_PROMPT_MODEL_PREFIXES` for this): see the field's docstring.
    needs_sealed_system_blocks = model_name.startswith(('claude-sonnet-4-6', 'claude-sonnet-5-5', 'claude-haiku-5-5'))

    # The 5.1 and 5.2 generations, Opus 5.5 and 5.6, and Sonnet 5.5 and 5.6 reject a forced `tool_choice`
    # (`any`/`tool`) outright, unlike other Anthropic models which only reject forcing alongside extended
    # thinking. Anthropic's forcing-tool-use table names Claude Fable 5.1 and 5.2 and Claude Mythos 5.1 and 5.2,
    # and `claude-fable-5` accepts both forcing shapes live (200 on `any` and `tool`, GA and beta endpoints), so
    # Fable 5, Mythos 5, and Mythos Preview no longer belong here. `claude-opus-5-5` and `claude-opus-5-6` return
    # a 400 for both shapes where `claude-opus-5` returns 200, and likewise `claude-sonnet-5-5` and
    # `claude-sonnet-5-6` where `claude-sonnet-5` returns 200 (all verified live).
    supports_forced_tool_choice = not model_name.startswith(
        (
            'claude-fable-5-1',
            'claude-fable-5-2',
            'claude-mythos-5-1',
            'claude-mythos-5-2',
            'claude-opus-5-5',
            'claude-opus-5-6',
            'claude-sonnet-5-5',
            'claude-sonnet-5-6',
        )
    )

    # Claude Fable 5.1 and 5.2, Mythos 5.2, Opus 5.5 and 5.6, Sonnet 5.5 and 5.6, and Haiku 5.5 bind thinking blocks to the
    # conversation prefix. Anthropic documents this behavior for Haiku 5.5; a live `drop_block` probe returned the
    # expected transformation after a prefix change, but the explicit `error` behavior was not probed. Claude Fable 5,
    # Opus 5, and Sonnet 5 return 200 for a replayed block under explicit `prefix_mismatch_behavior='error'` where
    # Opus 5.5 and Sonnet 5.5 return a 400 after the `system` prompt changes, as do both 5.6 models (verified live,
    # with the behavior unset as well as explicit). `claude-fable-5-2` returns that 400 with
    # `prefix_mismatch_behavior` unset on an account created before 31 August 2026, where `claude-fable-5-1` returns
    # 200; Anthropic documents Mythos 5.2 as enforcing the check on every account, as Fable 5.2 does. Anthropic
    # documents that Claude Mythos 5.1 "doesn't run this check" — the one capability on which it is not Fable 5.1's
    # mirror.
    binds_thinking_blocks = model_name.startswith(
        (
            'claude-fable-5-1',
            'claude-fable-5-2',
            'claude-mythos-5-2',
            'claude-opus-5-5',
            'claude-opus-5-6',
            'claude-sonnet-5-5',
            'claude-sonnet-5-6',
            'claude-haiku-5-5',
        )
    )

    supports_dynamic_filtering = model_name.startswith(
        (
            'claude-fable-5',
            'claude-mythos-5',
            'claude-mythos-preview',
            'claude-sonnet-4-6',
            'claude-sonnet-5',
            'claude-opus-4-6',
            'claude-opus-4-7',
            'claude-opus-4-8',
            'claude-opus-5',
            'claude-haiku-5-5',
        )
    )
    # Native tool search requires the `tool_search_tool_bm25_20251119` /
    # `tool_search_tool_regex_20251119` API types, which post-date Claude 4.0. In
    # practice, Anthropic enables it for Sonnet 4.5+, Opus 4.5+, and Haiku 4.5+.
    supports_tool_search = model_name.startswith(
        (
            'claude-fable-5',
            'claude-mythos-5',
            'claude-sonnet-4-5',
            'claude-sonnet-4-6',
            'claude-sonnet-5',
            'claude-opus-4-5',
            'claude-opus-4-6',
            'claude-opus-4-7',
            'claude-opus-4-8',
            'claude-opus-5',
            'claude-haiku-4-5',
            'claude-haiku-5-5',
        )
    )
    # The advisor tool's valid *executors* (the model driving generation) are Fable/Mythos 5, Opus
    # 4.6-4.8 and 5, Sonnet 4.6/5, and Haiku 4.5/5.5. The executor/advisor pairing itself is validated API-side.
    supports_advisor = model_name.startswith(
        (
            'claude-fable-5',
            'claude-mythos-5',
            'claude-opus-4-6',
            'claude-opus-4-7',
            'claude-opus-4-8',
            'claude-opus-5',
            'claude-sonnet-4-6',
            'claude-sonnet-5',
            'claude-haiku-4-5',
            'claude-haiku-5-5',
        )
    )
    supported_native_tools = _ANTHROPIC_BASE_BUILTINS
    if supports_tool_search:
        supported_native_tools = supported_native_tools | {ToolSearchTool}
    if supports_advisor:
        supported_native_tools = supported_native_tools | {AdvisorTool}

    profile = AnthropicModelProfile(
        # The Anthropic API answers HEIC, AVIF, BMP and TIFF images with a 400, and so does Claude through
        # OpenRouter (checked live with `claude-haiku-5-5` and `anthropic/claude-haiku-4.5`, 2026-11-04).
        supported_image_media_types=KNOWN_IMAGE_MEDIA_TYPES,
        # Read by `OpenAIChatModel`, not by `AnthropicModel`: litellm, vercel, heroku, snowflake and
        # openrouter serve Claude through that adapter and map it onto this profile, so these tags are
        # how it splits thinking out of a Claude response. Both adapters only render them for the
        # `mimics_assistant_message_formatting` opt-out, and `AnthropicModel` parses no tags at all.
        thinking_tags=('<thinking>', '</thinking>'),
        # Measured live on the six-turn history from https://github.com/pydantic/pydantic-ai/issues/5869:
        # `claude-opus-4-5` and `claude-opus-4-8` reproduce replayed `<thinking>` tags in their visible
        # answers on essentially every run, `claude-sonnet-4-6` on 6 of 9. The 5-series showed none in 12
        # runs each, which only rules out a rate above roughly 22% — not the behavior — so this stays on
        # for the whole family rather than gating on model name: a false positive costs an inaccurate
        # authorship answer, a false negative leaks reasoning into what the user reads.
        mimics_assistant_message_formatting=True,
        # Claude refuses another provider's carried reasoning: as `reasoning_extraction` on the Anthropic API
        # (https://github.com/pydantic/pydantic-ai/issues/18793) and `content_filtered` on Bedrock
        # (https://github.com/pydantic/pydantic-ai/issues/13233, with an A/B on the same histories). Set for the whole
        # family because the refusal is Claude's; Vertex and the OpenAI-compatible gateways weren't checked directly.
        drops_carried_thinking=True,
        supports_json_schema_output=supports_json_schema_output,
        anthropic_supports_fast_speed=anthropic_supports_fast_speed,
        supports_thinking=True,
        thinking_always_enabled=thinking_always_enabled,
        thinking_enabled_by_default=thinking_enabled_by_default,
        # A forced `tool_choice` prefills the tool call, so the model answers it without thinking: Opus 5, Sonnet
        # 4.6 and Sonnet 5 return a thinking block for `auto` but none for `any` or `tool`, with adaptive thinking
        # on. Extended thinking rejects forcing outright, which `AnthropicModel` handles itself.
        forced_tool_choice_disables_thinking=True,
        anthropic_supports_adaptive_thinking=supports_adaptive,
        anthropic_supports_effort=supports_effort,
        anthropic_supports_dynamic_filtering=supports_dynamic_filtering,
        anthropic_supports_xhigh_effort=supports_xhigh_effort,
        anthropic_supports_max_effort=not model_name.startswith('claude-opus-4-5'),
        anthropic_disallows_budget_thinking=disallows_budget_thinking,
        anthropic_disallows_sampling_settings=disallows_sampling_settings,
        anthropic_disallows_temperature_with_top_p=disallows_temperature_with_top_p,
        anthropic_restricts_sampling_with_thinking=model_name.startswith('claude-'),
        anthropic_disallows_top_effort_when_thinking_disabled=disallows_top_effort_when_thinking_disabled,
        anthropic_disables_thinking_with_between_tools=disables_thinking_with_between_tools,
        anthropic_distrusts_system_after_tool_result=distrusts_system_after_tool_result,
        needs_sealed_system_blocks=needs_sealed_system_blocks,
        anthropic_default_code_execution_tool_version=default_code_execution_tool_version,
        anthropic_supported_code_execution_tool_versions=supported_code_execution_tool_versions,
        anthropic_supports_task_budgets=supports_task_budgets,
        supports_forced_tool_choice=supports_forced_tool_choice,
        anthropic_binds_thinking_blocks=binds_thinking_blocks,
        anthropic_max_output_tokens=max_output_tokens,
        anthropic_max_strict_tools=_STANDARD_MAX_STRICT_TOOLS,
        anthropic_max_strict_optional_parameters=_STANDARD_MAX_STRICT_OPTIONAL_PARAMETERS,
        anthropic_max_strict_union_parameters=_STANDARD_MAX_STRICT_UNION_PARAMETERS,
        anthropic_rejects_max_tokens_beyond_context_window=rejects_max_tokens_beyond_context_window,
        supported_native_tools=supported_native_tools,
    )
    if supports_tool_search:
        profile['tool_deferral_mode'] = 'standalone'
    if model_name.startswith('claude-sonnet-4-6'):
        # Sonnet 4.6 follows the application's `<system verified>` blocks and its own reminder tags only once told
        # what they mean, so it gets the announcement from the first request (see the field's docstring). It has no
        # native mid-conversation system role on any transport, where the announcement would be a system message.
        profile['default_framing_announcement'] = 'always'
    return profile


def _code_execution_tool_versions(
    model_name: str,
) -> tuple[AnthropicCodeExecutionToolVersion, tuple[AnthropicCodeExecutionToolVersion, ...]]:
    versions: tuple[AnthropicCodeExecutionToolVersion, ...] = ('20250825',)
    default_version: AnthropicCodeExecutionToolVersion = '20250825'
    if model_name.startswith(_ANTHROPIC_CODE_EXECUTION_20260120_MODEL_PREFIXES):
        default_version = '20260120'
        versions = (*versions, default_version)
    return default_version, versions
