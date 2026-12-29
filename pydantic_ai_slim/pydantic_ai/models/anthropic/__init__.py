from __future__ import annotations as _annotations

import base64
import warnings
from collections.abc import AsyncGenerator, Awaitable, Callable, Iterator, Mapping, Sequence
from contextlib import asynccontextmanager
from dataclasses import dataclass, field, replace
from functools import cache, cached_property, partial
from itertools import chain
from typing import TYPE_CHECKING, Any, Literal, TypeAlias, TypeVar, assert_never, cast, overload

from ... import UnexpectedModelBehavior, _utils, usage
from ..._context_size import mark_context_input_tokens
from ..._file_input import file_input_feature, registered_media_type
from ..._http import to_httpx2_timeout
from ..._instrumentation import current_model_request_span
from ..._media_types import guess_media_type
from ..._run_context import RunContext
from ..._thinking_part import REDACTED_THINKING_PART_IDS, render_replayed_thinking
from ..._tool_search import _NO_MATCHES_MESSAGE  # pyright: ignore[reportPrivateUsage]
from ..._unsupported_settings import PREPARE_WARNINGS_SUPPRESSED
from ..._utils import guard_tool_call_id as _guard_tool_call_id, is_body_mapping, is_str_dict, is_str_mapping
from ..._warnings import PydanticAIDeprecationWarning
from ...capabilities.abstract import AbstractCapability
from ...computer_use import COMPUTER_KIND
from ...exceptions import (
    ModelEmptyResponseError,
    ModelFeatureUnsupportedError,
    UserError,
    _FeatureUnsupportedNotImplementedError,  # pyright: ignore[reportPrivateUsage]
)
from ...images._media_type import image_media_type_from_bytes
from ...messages import (
    ERROR_OUTCOMES,
    AudioUrl,
    BinaryContent,
    CachePoint,
    CompactionPart,
    DocumentUrl,
    FilePart,
    ImageUrl,
    InstructionBaselinePart,
    InstructionDeltaPart,
    ModelMessage,
    ModelRequest,
    ModelRequestPart,
    ModelResponse,
    ModelResponsePart,
    ModelSettingsDeltaPart,
    NativeToolCallPart,
    NativeToolReturnPart,
    NativeToolSearchReturnPart,
    SpeechPart,
    SystemPromptPart,
    TextContent,
    TextPart,
    ThinkingPart,
    ToolAvailabilityDeltaPart,
    ToolCallPart,
    ToolReturnPart,
    UploadedFile,
    UserPromptPart,
    VideoUrl,
    _is_request_scoped,  # pyright: ignore[reportPrivateUsage]
    is_multi_modal_content,
)
from ...native_tools import (
    SUPPORTED_NATIVE_TOOLS,
    AbstractNativeTool,
    AdvisorTool,
    CodeExecutionTool,
    ComputerTool,
    MCPServerTool,
    MemoryTool,
    WebFetchTool,
    WebSearchTool,
)
from ...native_tools._tool_search import ToolSearchTool
from ...output import StructuredOutputMode
from ...profiles import ModelProfile, ModelProfileSpec, merge_profile
from ...profiles.anthropic import (
    _COUNTING_STRICT_SCHEMAS,  # pyright: ignore[reportPrivateUsage]
    _STANDARD_MAX_STRICT_OPTIONAL_PARAMETERS,  # pyright: ignore[reportPrivateUsage]
    _STANDARD_MAX_STRICT_TOOLS,  # pyright: ignore[reportPrivateUsage]
    _STANDARD_MAX_STRICT_UNION_PARAMETERS,  # pyright: ignore[reportPrivateUsage]
    ANTHROPIC_SAMPLING_PARAMS,
    ANTHROPIC_THINKING_BUDGET_MAP,
    AnthropicCodeExecutionToolVersion,
    AnthropicEffort,
    AnthropicModelProfile,
    AnthropicThinkingDisplay,
    resolve_anthropic_effort,
    resolve_anthropic_thinking_display,
)
from ...providers import Provider, infer_provider
from ...providers._bedrock_model_names import (
    bedrock_claude_cache_retentions,
    bedrock_claude_supports_automatic_caching,
    bedrock_claude_supports_mid_conversation_effort,
    bedrock_lacks_claude_structured_output,
)
from ...providers.anthropic import (
    AnthropicJsonSchemaTransformer,
    AsyncAnthropicClient,
    _ClaudeAPIJsonSchemaTransformer,  # pyright: ignore[reportPrivateUsage]
)
from ...providers.gateway import is_gateway_provider
from ...settings import CacheConfig, CacheRetention, CacheSetting, ModelSettings, merge_model_settings
from ...tools import AgentDepsT, ToolDefinition
from .. import (
    Model,
    ModelRequestContext,
    ModelRequestParameters,
    StreamedResponse,
    ToolVisibility,
    _declare_lone_newcomers,  # pyright: ignore[reportPrivateUsage]
    _download_item,  # pyright: ignore[reportPrivateUsage]
    _effort_window_baseline,  # pyright: ignore[reportPrivateUsage]
    _fit_tool_call_ids,  # pyright: ignore[reportPrivateUsage]
    _request_scoped_tail_texts,  # pyright: ignore[reportPrivateUsage]
    _sendable_request_parts,  # pyright: ignore[reportPrivateUsage]
    _standing_system_prompt_count,  # pyright: ignore[reportPrivateUsage]
    _unconverted_speech_part_error,  # pyright: ignore[reportPrivateUsage]
    _unprepared_part_error,  # pyright: ignore[reportPrivateUsage]
    _UnpreparedPart,  # pyright: ignore[reportPrivateUsage]
    _unprojected_instruction_delta_error,  # pyright: ignore[reportPrivateUsage]
    _with_default_user_agent,  # pyright: ignore[reportPrivateUsage]
    _without_model_settings_deltas,  # pyright: ignore[reportPrivateUsage]
    check_allow_model_requests,
)
from .._anthropic_max_tokens import cap_max_tokens
from .._anthropic_sampling import drop_conflicting_sampling_settings
from .._anthropic_schema_limits import default_output_mode_within_limits, limit_exceeded_error, model_exceeded_limit
from .._decode_errors import check_json_response, map_decode_errors
from .._history_digest import history_hasher
from .._prompt_cache import (
    excess_cache_points,
    instruction_cache_boundaries,
    previous_tail_needing_breakpoint,
    split_cache_setting,
    split_instruction_cache_points,
)
from .._tool_choice import resolve_tool_choice

try:
    from anthropic import (
        DEFAULT_TIMEOUT,
        NOT_GIVEN,
        APIConnectionError,
        APIStatusError,
        AsyncAnthropic,
        AsyncAnthropicAWS,
        AsyncAnthropicBedrock,  # pyright: ignore[reportPrivateImportUsage]
        AsyncAnthropicBedrockMantle,  # pyright: ignore[reportPrivateImportUsage]
        AsyncAnthropicFoundry,
        AsyncAnthropicGoogleCloud,
        AsyncAnthropicVertex,  # pyright: ignore[reportPrivateImportUsage]
        AsyncStream,
        Omit,
        omit as OMIT,
    )
    from anthropic.types.anthropic_beta_param import AnthropicBetaParam
    from anthropic.types.beta import (
        BetaAdvisorToolResultBlock,
        BetaAdvisorToolResultBlockParam,
        BetaBase64PDFSourceParam,
        BetaBashCodeExecutionToolResultBlock,
        BetaBashCodeExecutionToolResultBlockParam,
        BetaCacheControlEphemeralParam,
        BetaCitationsConfigParamParam,
        BetaCodeExecutionToolResultBlock,
        BetaCodeExecutionToolResultBlockParam,
        BetaCompactionBlock,
        BetaCompactionBlockParam,
        BetaCompactionConfigParam,
        BetaContainerParams,
        BetaContainerUploadBlockParam,
        BetaContentBlockParam,
        BetaContextManagementConfigParam,
        BetaDiagnosticsParam,
        BetaFallbackBlock,
        BetaFileDocumentSourceParam,
        BetaFileImageSourceParam,
        BetaImageBlockParam,
        BetaJSONOutputFormatParam,
        BetaMCPToolResultBlock,
        BetaMCPToolUseBlock,
        BetaMCPToolUseBlockParam,
        BetaMessage,
        BetaMessageParam,
        BetaMessageTokensCount,
        BetaMetadataParam,
        BetaOutputConfigParam,
        BetaPlainTextSourceParam,
        BetaRawMessageStartEvent,
        BetaRawMessageStreamEvent,
        BetaRedactedThinkingBlock,
        BetaRedactedThinkingBlockParam,
        BetaRequestDocumentBlockParam,
        BetaRequestMCPServerURLDefinitionParam,
        BetaRequestMCPToolResultBlockParam,
        BetaServerToolUseBlock,
        BetaServerToolUseBlockParam,
        BetaTextBlock,
        BetaTextBlockParam,
        BetaTextEditorCodeExecutionToolResultBlock,
        BetaTextEditorCodeExecutionToolResultBlockParam,
        BetaThinkingBlock,
        BetaThinkingBlockParam,
        BetaThinkingConfigParam,
        BetaTokenTaskBudgetParam,
        BetaToolChoiceParam,
        BetaToolParam,
        BetaToolSearchToolBm25_20251119Param,
        BetaToolSearchToolRegex20251119Param,
        BetaToolSearchToolResultBlock,
        BetaToolSearchToolResultBlockParam,
        BetaToolUnionParam,
        BetaToolUseBlock,
        BetaToolUseBlockParam,
        BetaWebFetchTool20250910Param,
        BetaWebFetchTool20260209Param,
        BetaWebFetchTool20260318Param,
        BetaWebFetchToolResultBlock,
        BetaWebFetchToolResultBlockParam,
        BetaWebSearchTool20250305Param,
        BetaWebSearchTool20260209Param,
        BetaWebSearchTool20260318Param,
        BetaWebSearchToolResultBlock,
        BetaWebSearchToolResultBlockParam,
        BetaWebSearchToolResultBlockParamContentParam,
        beta_tool_result_block_param,
    )
    from anthropic.types.beta.beta_advisor_tool_result_block_param import Content as AdvisorToolResultBlockParamContent
    from anthropic.types.beta.beta_user_location_param import BetaUserLocationParam
    from anthropic.types.beta.beta_web_fetch_tool_result_block_param import (
        Content as WebFetchToolResultBlockParamContent,
    )

    from . import _batch, _computer
    from ._bedrock_count_tokens import count_tokens_via_bedrock
    from ._betas import extends_max_output
    from ._cache_control import (
        ANTHROPIC_CACHEABLE_PARAM_TYPES,
        add_cache_control_param,
        last_cacheable_block_has_cache_control,
        last_message_content,
        lasting_blocks_at_end,
        lasting_messages,
        raise_earlier_breakpoint_ttls,
        record_cache_breakpoints,
    )
    from ._citations import (
        check_citations_tool_choice,
        citations_fit_text,
        citations_included,
        citations_provider_details,
        fetched_page,
        fetched_pages_from_history,
        map_citation_for_replay,
        map_citations,
        route_cited_web_tools_direct,
        with_document_citations,
    )
    from ._compaction import (
        ON_DEMAND_COMPACTION_BETA,
        compaction_instructions,
        is_signed_compaction,
        settle_output_config,
        settle_tool_choice,
        without_unanswered_tool_calls,
    )
    from ._containers import is_tool_result_only
    from ._deferred_loading import (
        append_revealed_tool_params,
        declare_deferred_tools_placeholder,
        revealed_deferred_tool_order,
        validate_wire_tools_not_all_deferred,
    )
    from ._errors import (
        is_expired_container_error,
        is_thread_replay_error,
        is_thread_unsupported_error,
        map_api_errors,
        status_and_body,
        thread_error_code,
    )
    from ._message_passes import (
        THINKING_BLOCK_TYPES,
        anchor_system_messages,
        drop_unpaired_native_tool_calls,
        end_tool_results_before_system_messages,
        place_system_messages_before_generation,
    )
    from ._native_tools import (
        add_anthropic_caller_param,
        advisor_tool_result_content_ta,
        bash_code_execution_tool_result_content_ta,
        build_code_execution_tool_result_block,
        build_custom_tool_search_replay_blocks,
        build_tool_search_replay_block,
        code_execution_may_call_web_tools,
        code_execution_tool_result_content_ta,
        get_anthropic_code_execution_tool_name,
        map_advisor_tool,
        map_advisor_tool_result_block,
        map_bash_code_execution_tool_result_block,
        map_code_execution_tool,
        map_code_execution_tool_result_block,
        map_mcp_server_result_block,
        map_mcp_server_tool,
        map_mcp_server_use_block,
        map_server_tool_use_block,
        map_text_editor_code_execution_tool_result_block,
        map_tool_search_tool_result_block,
        map_web_fetch_tool_result_block,
        map_web_search_tool_result_block,
        native_tool_is_a_tools_entry,
        open_turn_has_code_execution,
        provisions_code_execution,
        text_editor_code_execution_tool_result_content_ta,
        web_search_tool_result_content_ta,
        with_native_memory_tool,
    )
    from ._request_params import (
        MAX_NON_STREAMING_TOKENS,
        MIN_TOKENS_AFTER_THINKING_BUDGET as _MIN_TOKENS_AFTER_THINKING_BUDGET,
        CountTokensArgs,
        MessagesCreateArgs,
        PreparedMessagesCreate,
        build_extra_body,
        default_max_tokens,
        extra_body_thinking,
        resolve_anthropic_service_tier,
        resolve_effective_thinking,
        with_max_retries_keeping_aws_profile,
    )
    from ._response import (
        FINISH_REASON_MAP,
        compaction_provider_details,
        discard_schema_enforcement_failed_parts,
        last_pass_input_tokens,
        map_usage,
        mark_continuation_context_input_tokens,
        report_inference_geo,
        response_provider_details,
    )
    from ._streaming import AnthropicEventStream, AnthropicStreamedResponse
    from ._strict_schema_warning import AnthropicLossyStrictSchemaWarning, warn_lossy_strict_tool
    from ._thinking_binding import (
        ANTHROPIC_THINKING_BINDING_BETA,
        AnthropicStaleThinkingBlockWarning,
        drop_stale_thinking_blocks,
        is_stale_thinking_block_error,
        mark_history_to_drop_stale_thinking_blocks_for_count_tokens,
        thinking_with_stale_block_history,
        warn_stale_thinking_block_recovery,
    )
    from ._thinking_type import request_allows_tool_forcing, request_thinking_type
    from ._threads import (
        MESSAGE_THREADS_BETA,
        Thread,
        ThreadRecord,
        may_use_thread,
        served_by_fallback_model,
        thread_continuation,
        thread_fingerprint,
        thread_unsupported,
        with_thread,
    )
except ImportError as _import_error:
    raise ImportError(
        'Please install `anthropic` to use the Anthropic model, '
        'you can use the `anthropic` optional group — `pip install "pydantic-ai-slim[anthropic]"`'
    ) from _import_error

if TYPE_CHECKING:
    from ..batch import Batch, BatchRequest, BatchResult, EncodedBatchRequest

__all__ = (
    'AnthropicCompaction',
    'AnthropicLossyStrictSchemaWarning',
    'AnthropicModel',
    'AnthropicModelName',
    'AnthropicModelSettings',
    'AnthropicStaleThinkingBlockWarning',
    'AnthropicStreamedResponse',
    'AnthropicTaskBudget',
    'AnthropicWebToolCaller',
    'LatestAnthropicModelNames',
    'advisor_tool_result_content_ta',
    'bash_code_execution_tool_result_content_ta',
    'code_execution_tool_result_content_ta',
    'text_editor_code_execution_tool_result_content_ta',
    'web_search_tool_result_content_ta',
)

_CACHE_SETTINGS_KEYS = (
    'anthropic_cache',
    'anthropic_cache_instructions',
    'anthropic_cache_tool_definitions',
    'anthropic_cache_messages',
)
# Fast mode is not available on any Bedrock transport, so both Bedrock clients are listed.
_FAST_MODE_UNSUPPORTED_CLIENTS = (
    AsyncAnthropicBedrock,
    AsyncAnthropicBedrockMantle,
    AsyncAnthropicFoundry,
    AsyncAnthropicVertex,
)
# The Message Batches API is the Claude API's own. Bedrock and Vertex batch through their platforms' batch inference
# jobs instead, which take files in cloud storage rather than a request list.
_BATCH_UNSUPPORTED_CLIENTS = (
    AsyncAnthropicBedrock,
    AsyncAnthropicBedrockMantle,
    AsyncAnthropicFoundry,
    AsyncAnthropicVertex,
)
# Anthropic's deprecation dates apply to the platforms it operates, including Microsoft Foundry, Claude Platform on AWS
# and Claude Models on Google Cloud (Anthropic managed, `AsyncAnthropicGoogleCloud`). Amazon Bedrock and Claude Models
# on Google Cloud (Google managed, Vertex AI's `AsyncAnthropicVertex`) set their own:
# https://platform.claude.com/docs/en/about-claude/model-deprecations#overview
_OWN_DEPRECATION_SCHEDULE_CLIENTS = (AsyncAnthropicBedrock, AsyncAnthropicBedrockMantle, AsyncAnthropicVertex)
_SAMPLING_REJECTED_API_VERSION = '2026-10-21'
"""The first Messages API version that rejects `temperature`, `top_p` and `top_k` on every model:
https://platform.claude.com/docs/en/api/migration-2026-10-21"""
# `_THINKING_BINDING_UNSUPPORTED_CLIENTS` is a client-class boundary, not a base-URL one: a plain
# `AsyncAnthropic` carrying a proxy or Pydantic AI Gateway base URL keeps the flag. Anthropic documents
# the binding beta for Amazon Bedrock and Google Cloud, and the SDK carries it through the legacy
# Bedrock `anthropic_beta` body field and Vertex beta routes. Verified live on the Bedrock Messages API
# (`AsyncAnthropicBedrockMantle`) with `anthropic.claude-opus-5-5`: it takes `block_binding` under this beta in
# the `anthropic-beta` header, and rejects a stale block or drops it as the Claude API does
# (https://github.com/pydantic/pydantic-ai/issues/11481). Foundry has no published support for this beta, so it
# stays excluded until the provider contract changes or a live request verifies it.
_THINKING_BINDING_UNSUPPORTED_CLIENTS = (AsyncAnthropicFoundry,)
# The legacy Bedrock InvokeModel API (`AsyncAnthropicBedrock`) accepts the `bm25` tool-search variant wherever it
# accepts `regex`, but an unset strategy resolves to `regex` there: it was the only variant Bedrock accepted,
# and resolving to `bm25` would change the search algorithm for every request that doesn't set one. For the same
# reason, recorded `bm25` calls replay as `regex` there unless the request asks for `bm25`. The other transports
# (Vertex, Foundry, and the Bedrock Messages API's `AsyncAnthropicBedrockMantle`) default to `bm25`.
_REGEX_DEFAULT_TOOL_SEARCH_CLIENTS = (AsyncAnthropicBedrock,)
# Anthropic web-tool availability is client/platform-specific:
# * `AsyncAnthropicBedrock` is the legacy Amazon Bedrock InvokeModel client, where web search/fetch
#   are unavailable.
# * `AsyncAnthropicBedrockMantle` is the Bedrock Messages API. Verified live, it rejects `web_search_20250305`,
#   `web_search_20260209`, `web_fetch_20250910` and `web_fetch_20260209` with a 400 ("tool type ... is not
#   supported for this model") on every Claude model it serves. https://github.com/pydantic/pydantic-ai/issues/11481
# * Vertex AI supports basic web search only. Checked live in November 2026: it rejected `web_search_20260209`,
#   `web_search_20260318` and every web fetch version. The `20260318` versions that web tool `provider_settings`
#   select are still sent there, so Vertex's API decides as soon as it accepts them.
# * Direct Anthropic API, Claude Platform on AWS (`AsyncAnthropicAWS`, an `AsyncAnthropic` subclass), and
#   Microsoft Foundry support dynamic-filtering web tools on supported model profiles.
_WEB_SEARCH_UNSUPPORTED_CLIENTS = (AsyncAnthropicBedrock, AsyncAnthropicBedrockMantle)
_WEB_FETCH_UNSUPPORTED_CLIENTS = (AsyncAnthropicBedrock, AsyncAnthropicBedrockMantle, AsyncAnthropicVertex)
_WEB_TOOLS_20260209_UNSUPPORTED_CLIENTS = (AsyncAnthropicBedrock, AsyncAnthropicBedrockMantle, AsyncAnthropicVertex)
# Anthropic Files API file IDs and code execution container IDs aren't sent through the Bedrock, Vertex AI and Foundry
# clients. See `AnthropicModelProfile.anthropic_accepts_file_and_container_ids`.
_FILE_AND_CONTAINER_IDS_UNSUPPORTED_CLIENTS = (AsyncAnthropicBedrock, AsyncAnthropicVertex, AsyncAnthropicFoundry)
# Server-side tools whose results carry their state inline, so they replay to any client that accepts the
# response's stateless data; see `AnthropicModel._replays_native_tool_part`. `web_search_tool_result` is the
# kind older histories recorded web search results under.
_STATELESS_NATIVE_TOOL_KINDS = frozenset(
    {WebSearchTool.kind, 'web_search_tool_result', WebFetchTool.kind, ToolSearchTool.kind, AdvisorTool.kind}
)
# The advisor tool is documented for the direct Anthropic API and Claude Platform on AWS only. Claude Platform on AWS
# is `AsyncAnthropicAWS`, an `AsyncAnthropic` subclass, so it keeps the tool. The Bedrock Messages API
# (`AsyncAnthropicBedrockMantle`, which isn't an `AsyncAnthropicBedrock` subclass) is listed explicitly: verified
# live, it rejects `advisor_20260301` with a 400 ("tool type ... is not supported for this model") on Claude Opus
# 5.5, Sonnet 5 and Haiku 4.5. https://github.com/pydantic/pydantic-ai/issues/11481
_ADVISOR_UNSUPPORTED_CLIENTS = (
    AsyncAnthropicBedrock,
    AsyncAnthropicBedrockMantle,
    AsyncAnthropicVertex,
    AsyncAnthropicFoundry,
)
# Neither Bedrock API serves Anthropic's code execution tool. Verified live on every Claude model tried, with both
# `code_execution_20250825` and `code_execution_20260120`: the legacy InvokeModel API (`AsyncAnthropicBedrock`) rejects
# them with a 400 ("tool type ... is not supported for this model", or on older models "Input tag ... does not match
# any of the expected tags"), and the Bedrock Messages API (`AsyncAnthropicBedrockMantle`) with a 400 ("tool type ...
# is not supported for this model"). Claude Platform on AWS (`AsyncAnthropicAWS`, an `AsyncAnthropic` subclass) is a
# separate transport and keeps the tool. https://github.com/pydantic/pydantic-ai/issues/11513
_CODE_EXECUTION_UNSUPPORTED_CLIENTS = (AsyncAnthropicBedrock, AsyncAnthropicBedrockMantle)
# The computer use tool has recorded runs only on the Claude API and both Bedrock APIs
# (`tests/harness/computer_use/test_anthropic_live.py`), so these clients get the function tool.
_COMPUTER_UNSUPPORTED_CLIENTS = (AsyncAnthropicVertex, AsyncAnthropicFoundry, AsyncAnthropicAWS)
# Per-message effort (`mid-conversation-output-config-2026-07-01`) is documented for the Claude API, Google Cloud
# and Amazon Bedrock. Foundry isn't listed, so it sends effort changes as the request-level setting. Both Bedrock
# APIs serve a narrower model list, which `AnthropicModel.profile` applies. The Bedrock Messages API
# (`AsyncAnthropicBedrockMantle`) accepts the beta on `anthropic.claude-opus-5-5` but rejects a per-message
# `output_config` on `anthropic.claude-opus-5` ("Extra inputs are not permitted"), as the legacy InvokeModel
# API does. https://github.com/pydantic/pydantic-ai/issues/11481
# https://platform.claude.com/docs/en/build-with-claude/effort#per-message-effort-beta
_MID_CONVERSATION_EFFORT_UNSUPPORTED_CLIENTS = (AsyncAnthropicFoundry,)
_MID_CONVERSATION_EFFORT_BETA = 'mid-conversation-output-config-2026-07-01'
# Cache diagnostics are documented as Claude API only. Verified live: the Bedrock InvokeModel and Messages APIs
# both reject the `diagnostics` field with a 400 ("Extra inputs are not permitted").
_CACHE_DIAGNOSTICS_UNSUPPORTED_CLIENTS = (
    AsyncAnthropicBedrock,
    AsyncAnthropicBedrockMantle,
    AsyncAnthropicFoundry,
    AsyncAnthropicVertex,
)
# The direct API's `count_tokens` accepts the web search, web fetch, code execution, tool search and advisor tools,
# verified live 2026-10-27 on the Claude 5.5 models. These clients' count endpoints aren't verified to accept them, so
# `anthropic_count_tokens_accepts_server_tools` stays off for them. The legacy Bedrock one rejects `defer_loading`
# with a 400 whether or not the search tool is sent. Claude Platform on AWS (`AsyncAnthropicAWS`, an `AsyncAnthropic`
# subclass) is documented to serve the Claude API's own endpoints, so it keeps the flag on, unverified.
_COUNT_TOKENS_SERVER_TOOLS_UNVERIFIED_CLIENTS = (
    AsyncAnthropicBedrock,
    AsyncAnthropicBedrockMantle,
    AsyncAnthropicFoundry,
    AsyncAnthropicVertex,
)
# Anthropic's explicit strict-schema limits were verified live on the Messages API and on both Bedrock clients. Vertex
# and Foundry weren't reachable with our credentials, so they keep sending such requests for the API to judge.
_STRICT_SCHEMA_LIMITS_UNVERIFIED_CLIENTS = (AsyncAnthropicFoundry, AsyncAnthropicVertex)
# Claude 5.6's raised strict-schema limits were verified live only on the plain `AsyncAnthropic` client (the
# Claude API, the Pydantic AI Gateway's proxied plain client included). The Google Cloud, Bedrock, Bedrock
# Mantle, and Claude Platform on AWS (`AsyncAnthropicAWS`, an `AsyncAnthropic` subclass) clients keep the
# standard limits until theirs are verified.
_RAISED_STRICT_SCHEMA_LIMITS_UNVERIFIED_CLIENTS = (
    AsyncAnthropicAWS,
    AsyncAnthropicBedrock,
    AsyncAnthropicBedrockMantle,
    AsyncAnthropicGoogleCloud,
)
# Fast mode is documented for these models on Claude Models on Google Cloud but not on the Claude API, where
# the API rejects `speed: 'fast'`; the Google Cloud client opts them back in.
# https://platform.claude.com/docs/en/build-with-claude/fast-mode
_GOOGLE_CLOUD_ONLY_FAST_SPEED_MODELS = ('claude-opus-5-6',)


def _google_cloud_supports_fast_speed(model_name: str) -> bool:
    """Whether fast mode is documented for `model_name` on Claude Models on Google Cloud."""
    return model_name.startswith(_GOOGLE_CLOUD_ONLY_FAST_SPEED_MODELS)


# Citations route the `20260209` and `20260318` web tools to direct calls on the direct API, where uncited sandbox
# results were reproduced and the direct calls recorded. Foundry and Claude Platform on AWS (`AsyncAnthropicAWS`, an
# `AsyncAnthropic` subclass) also send those versions but aren't verified to accept `allowed_callers` with citations,
# so `anthropic_calls_cited_web_tools_directly` stays off for them. The other clients don't send those versions.
_CITED_WEB_TOOLS_DIRECT_UNVERIFIED_CLIENTS = (
    AsyncAnthropicAWS,
    AsyncAnthropicBedrock,
    AsyncAnthropicBedrockMantle,
    AsyncAnthropicFoundry,
    AsyncAnthropicVertex,
)
# The Claude API rejects a `tool_use` with no `tool_result`, and a `tool_result` whose `tool_use_id` names no
# `tool_use` (https://github.com/pydantic/pydantic-ai/issues/13404). The platform clients aren't verified to, so
# `rejects_unpaired_tool_calls` stays off for them and their requests keep the history as translated.
_UNPAIRED_TOOL_CALLS_UNVERIFIED_CLIENTS = (
    AsyncAnthropicBedrock,
    AsyncAnthropicBedrockMantle,
    AsyncAnthropicFoundry,
    AsyncAnthropicVertex,
)
# Anthropic documents `inference_geo` as not applicable on Bedrock, Vertex AI (Google managed) and Foundry, where the
# endpoint or deployment decides the inference region. Claude Platform on AWS and Claude on Google Cloud (Anthropic
# managed) take it, and their clients are `AsyncAnthropic` subclasses.
_INFERENCE_GEO_UNSUPPORTED_CLIENTS = (
    AsyncAnthropicBedrock,
    AsyncAnthropicBedrockMantle,
    AsyncAnthropicFoundry,
    AsyncAnthropicVertex,
)
# Anthropic offers message threads on the Claude API, Claude Platform on AWS, Claude on Google Cloud (Anthropic
# managed) and Microsoft Foundry, not on Bedrock or Vertex AI (Google managed).
_MESSAGE_THREADS_UNSUPPORTED_CLIENTS = (AsyncAnthropicBedrock, AsyncAnthropicBedrockMantle, AsyncAnthropicVertex)

# The smallest `budget_tokens`, `max_tokens > budget_tokens`, and the interleaved thinking exception to it:
# https://platform.claude.com/docs/en/build-with-claude/extended-thinking#budget-rules-and-tuning
_MIN_THINKING_BUDGET = 1024
_INTERLEAVED_THINKING_BETA = 'interleaved-thinking-2025-05-14'
_ANTHROPIC_TASK_BUDGETS_BETA = 'task-budgets-2026-03-13'
_ANTHROPIC_TURN_SCOPED_SYSTEM_BETA = 'mid-conversation-system-clear-at-2026-08-21'
_ANTHROPIC_FILES_API_BETA = 'files-api-2025-04-14'
_ANTHROPIC_COMPACT_EDIT_TYPE = 'compact_20260112'


LatestAnthropicModelNames = Literal[
    'claude-fable-5-2',
    'claude-opus-5-6',
    'claude-opus-5-5',
    'claude-sonnet-5-6',
    'claude-sonnet-5-5',
    'claude-haiku-5-5',
    'claude-opus-4-8',
    'claude-sonnet-4-6',
    'claude-haiku-4-5',
]
"""Latest Anthropic models: per line, the newest model of the newest generation and of the previous one."""

AnthropicModelName = str | LatestAnthropicModelNames
"""Possible Anthropic model names.

The `Literal` lists the models to pick from, for autocomplete. Any other model id the API accepts works too, as a `str`.
See [the Anthropic docs](https://docs.anthropic.com/en/docs/about-claude/models) for a full list.
"""

if TYPE_CHECKING:
    # TODO(v3): remove this deprecated constant and the `__getattr__` at the bottom of this module.
    DEPRECATED_ANTHROPIC_MODELS: frozenset[str]
    """Deprecated, to be removed in v3: a partial list of Claude API model ids that Anthropic has retired."""

_AssistantContentBlockParam: TypeAlias = (
    BetaTextBlockParam
    | BetaToolUseBlockParam
    | BetaServerToolUseBlockParam
    | BetaWebSearchToolResultBlockParam
    | BetaCodeExecutionToolResultBlockParam
    | BetaBashCodeExecutionToolResultBlockParam
    | BetaTextEditorCodeExecutionToolResultBlockParam
    | BetaWebFetchToolResultBlockParam
    | BetaToolSearchToolResultBlockParam
    | BetaAdvisorToolResultBlockParam
    | BetaThinkingBlockParam
    | BetaRedactedThinkingBlockParam
    | BetaMCPToolUseBlockParam
    | BetaRequestMCPToolResultBlockParam
    | BetaCompactionBlockParam
)

AnthropicTaskBudget: TypeAlias = BetaTokenTaskBudgetParam
"""Anthropic task budget payload for `output_config.task_budget`."""

AnthropicWebToolCaller: TypeAlias = Literal[
    'direct', 'code_execution_20250825', 'code_execution_20260120', 'code_execution_20260521'
]
"""Who may invoke Anthropic's web search and web fetch tools, as sent in their `allowed_callers` field."""


class AnthropicModelSettings(ModelSettings, total=False):
    """Settings used for an Anthropic model request."""

    # ALL FIELDS MUST BE `anthropic_` PREFIXED SO YOU CAN MERGE THEM WITH OTHER MODELS.

    anthropic_metadata: BetaMetadataParam
    """An object describing metadata about the request.

    Contains `user_id`, an external identifier for the user who is associated with the request.
    """

    anthropic_thinking: BetaThinkingConfigParam
    """Determine whether the model should generate a thinking block.

    See [the Anthropic docs](https://docs.anthropic.com/en/docs/build-with-claude/extended-thinking) for more information.
    """

    anthropic_thinking_display: AnthropicThinkingDisplay
    """Whether to receive a summary of the model's thinking or only thinking signatures.

    Takes precedence over the unified [`thinking_summary`][pydantic_ai.settings.ModelSettings.thinking_summary]
    setting, which covers the same choice portably and is what most code should set. Applied to the thinking
    block built from the unified `thinking` setting (or, on models that think without one, to an explicit
    adaptive block); ignored when `anthropic_thinking` is set explicitly (the raw dict wins).

    The model still thinks (and is billed for) the same number of tokens either way.

    See [the Anthropic docs](https://platform.claude.com/docs/en/build-with-claude/extended-thinking#summarized-thinking) for more information.
    """

    anthropic_cache_tool_definitions: bool | Literal['5m', '1h']
    """Whether to add `cache_control` to the last tool definition.

    When enabled, the last tool in the `tools` array will have `cache_control` set,
    allowing Anthropic to cache tool definitions and reduce costs.
    If `True`, uses TTL='5m'. You can also specify '5m' or '1h' directly.
    See https://docs.anthropic.com/en/docs/build-with-claude/prompt-caching for more information.
    """

    anthropic_service_tier: Literal['auto', 'standard_only']
    """The service tier to use for the model request.

    See https://docs.anthropic.com/en/docs/build-with-claude/latency-and-throughput for more information.
    """

    anthropic_cache_instructions: bool | Literal['5m', '1h']
    """Whether to add `cache_control` to the last system prompt block.

    When enabled, the last system prompt will have `cache_control` set,
    allowing Anthropic to cache system instructions and reduce costs.
    If `True`, uses TTL='5m'. You can also specify '5m' or '1h' directly.
    See https://docs.anthropic.com/en/docs/build-with-claude/prompt-caching for more information.
    """

    anthropic_cache_messages: bool | Literal['5m', '1h']
    """Whether to add `cache_control` to the last message content block.

    This is an alternative to `anthropic_cache` for Anthropic-compatible gateways and
    proxies that accept the Anthropic message format but don't support the top-level
    automatic caching parameter.

    If `True`, uses TTL='5m'. You can also specify '5m' or '1h' directly.
    Cannot be combined with `anthropic_cache`.
    """

    anthropic_cache: bool | Literal['5m', '1h']
    """Enable prompt caching for multi-turn conversations.

    Passes a top-level `cache_control` parameter so the server automatically applies a
    cache breakpoint to the last cacheable block and moves it forward as conversations grow.

    Where the model profile's `supports_auto_cache` is `False`, such as on the legacy `AsyncAnthropicBedrock`
    client with models not documented to support it, this falls back to per-block caching on the last user message.
    If the last content block already has `cache_control` from an explicit `CachePoint`, it is preserved.

    If `True`, uses TTL='5m'. You can also specify '5m' or '1h' directly.

    This can be combined with explicit cache breakpoints (`anthropic_cache_instructions`,
    `anthropic_cache_tool_definitions`, `CachePoint`). The automatic breakpoint counts as
    1 of Anthropic's 4 cache point slots; we automatically trim excess explicit breakpoints.
    See https://docs.anthropic.com/en/docs/build-with-claude/prompt-caching#automatic-caching
    for more information.
    """

    anthropic_cache_diagnostics: bool
    """Request [cache diagnostics](https://platform.claude.com/docs/en/build-with-claude/cache-diagnostics) on every request.

    When enabled, each request carries a `diagnostics` object naming the most recent Anthropic response in the
    message history as `previous_message_id` (or `null` when there is none, which opts the request in so the next
    one can be compared against it). Anthropic compares the two requests and reports where the prompt prefix
    first diverged. The result is available in
    [`ModelResponse.provider_details`][pydantic_ai.messages.ModelResponse.provider_details] under the
    `'cache_diagnostics'` key, as Anthropic's `diagnostics` object: `{'cache_miss_reason': {'type': ...,
    'cache_missed_input_tokens': ...}}`, or `{'cache_miss_reason': None}` when the comparison was still running.
    The key is absent when Anthropic found no divergence.

    Diagnostics are free and don't affect caching, but Anthropic retains a short-lived fingerprint (hashes and
    token counts, never prompt content) for each request that carries them, and HIPAA-enabled organizations have
    requests using them rejected. They are only available on the Claude API, so the setting is ignored on Amazon
    Bedrock, Google Cloud Vertex AI and Microsoft Foundry. Defaults to `False`. The ID comes from the message
    history, which [`sanitize_messages`][pydantic_ai.messages.sanitize_messages] keeps as sent, so leave this off
    with history from a client; see [Loading untrusted history](../../message-history.md#loading-untrusted-history).
    """

    anthropic_previous_message_id: Literal['auto']
    """Continue the conversation in an Anthropic [message thread](https://platform.claude.com/docs/en/build-with-claude/message-threads), omitting the messages the thread holds.

    - `'auto'`: continue the thread of the most recent usable `provider_response_id` in the message history, as
      the thread's `previous_message_id`. If the history contains no such response, the request creates a thread
      with the full history.

    Only `'auto'` is supported for now. A concrete message ID to continue from, like the response ID
    [`openai_previous_response_id`][pydantic_ai.models.openai.OpenAIResponsesModelSettings.openai_previous_response_id]
    takes, may come later.

    A continue request leaves out the messages before the chosen response, and `system` and `tools`, which the
    thread keeps. A response records the thread's fixed fields under `'thread_fingerprint'` in
    [`ModelResponse.provider_details`][pydantic_ai.messages.ModelResponse.provider_details], and its
    [`history_digest`][pydantic_ai.messages.ModelResponse.history_digest] covers it and the history before it. A
    response is only chosen while both still match, so changed instructions, tools, betas or other fixed fields, an
    edited history, a refusal, or a response from another model start a new thread with the full history. So does a
    thread Anthropic can no longer continue, and the response to that replay records `'thread_replayed': True`. A
    request using something threads don't support is sent without one, with a warning, and its response records
    `'thread_unsupported': True`. So is a continue from a replayed response that fails because the thread can't be
    found either, as Anthropic may be unable to store that conversation. See
    [Message threads](../../models/anthropic.md#message-threads-beta) for every case.

    The response ID comes from the message history, which
    [`sanitize_messages`][pydantic_ai.messages.sanitize_messages] keeps as sent. With history from a client, pass
    a `history_digest_key` to [`AnthropicModel`][pydantic_ai.models.anthropic.AnthropicModel], so the client can't
    swap in another conversation's response ID, or another configuration's fingerprint, to continue a thread, or
    leave this off; see
    [Loading untrusted history](../../message-history.md#loading-untrusted-history).

    Threads are available on the Claude API, Claude Platform on AWS, Claude on Google Cloud (Anthropic managed) and
    Microsoft Foundry. On Bedrock and Vertex AI, the setting is ignored with a `UserWarning`; see
    [`anthropic_supports_message_threads`][pydantic_ai.profiles.anthropic.AnthropicModelProfile.anthropic_supports_message_threads].
    Threads aren't eligible for Zero Data Retention. By default, no thread is used.
    """

    anthropic_effort: AnthropicEffort | None
    """The effort level for the model to use when generating a response.

    See [the Anthropic docs](https://docs.anthropic.com/en/docs/build-with-claude/effort) for more information.
    """

    anthropic_task_budget: AnthropicTaskBudget
    """Task budget configuration for Anthropic beta requests.

    Maps to `output_config.task_budget`. Supported models are gated by the
    [`anthropic_supports_task_budgets`][pydantic_ai.profiles.anthropic.AnthropicModelProfile.anthropic_supports_task_budgets]
    profile flag, and Pydantic AI automatically enables Anthropic's required task-budget beta when
    this setting is present.

    Omit `remaining` unless you are intentionally carrying a budget across compaction
    or other rewritten context.
    """

    anthropic_container: BetaContainerParams | str | Literal[False]
    """Container configuration for multi-turn conversations.

    By default, if previous messages contain a container_id (from a prior response),
    it will be reused automatically on requests that have code execution: `CodeExecutionTool`,
    or `WebSearchTool` or `WebFetchTool` where code execution may call them: on Anthropic's
    `20260209` and `20260318` versions by default, unless citations route them to direct calls, which only happens
    on the Anthropic API, and on any version when `anthropic_web_tools_allowed_callers` names a code
    execution caller. The Anthropic API rejects a container on any other request, so
    Pydantic AI doesn't send it there. Tools passed in `extra_body['tools']` aren't read, so a
    request that carries them still sends it. An id recovered from history is the only container
    Pydantic AI may replace on its own: if a request carrying both that id and `CodeExecutionTool`
    uploads comes back `500`, the id is dropped and the request is sent once more so the upload
    lands in a fresh container. Nothing else is replaced — not a container you set here, and not
    the id used to reconnect a paused turn — so a request pinning a container the API will not
    accept raises instead.

    Set to `False` to force a fresh container (ignore any `container_id` from history).
    Set to a container id string (e.g. `'container_xxx'`) to explicitly reuse a container,
    or to a `BetaContainerParams` dict (e.g. `{'skills': [...]}` or
    `{'id': 'container_xxx', 'skills': [...]}`) when passing Skills to the Anthropic
    Skills beta.

    Reuse from history trusts the message history for the `container_id`, which
    [`sanitize_messages`][pydantic_ai.messages.sanitize_messages] keeps as sent. With history from a client, set a
    container id you saved on your server, or `False`; see
    [Loading untrusted history](../../message-history.md#loading-untrusted-history).
    """

    anthropic_code_execution_tool_version: AnthropicCodeExecutionToolVersion | Literal['auto']
    """Which Anthropic code execution tool version to send for `CodeExecutionTool`.

    Defaults to `'auto'`, which uses the default version from the model profile:
    `'20260120'` for Sonnet 4.5+ and Opus 4.5+, otherwise `'20250825'`.
    Set a concrete version to force that tool version; a `UserError` is raised if
    the selected model profile does not support that version.
    """

    anthropic_web_tools_allowed_callers: list[AnthropicWebToolCaller]
    """Who may invoke [`WebSearchTool`][pydantic_ai.native_tools.WebSearchTool] and
    [`WebFetchTool`][pydantic_ai.native_tools.WebFetchTool], sent as their `allowed_callers`.

    By default the field is omitted and Anthropic picks the caller from the tool version. The
    `20260209` and `20260318` versions of web search and web fetch let the model call the tools from code
    execution, which gives it a server-side code execution sandbox to filter results in ("dynamic
    filtering") even when [`CodeExecutionTool`][pydantic_ai.native_tools.CodeExecutionTool] is not
    enabled. Results the model reads from code execution come back without citations, so when a request
    asks for citations, with [`Citations`][pydantic_ai.capabilities.Citations] and text output or, for
    web fetch, [`enable_citations`][pydantic_ai.native_tools.AnthropicWebFetchToolSettings.enable_citations],
    Pydantic AI sends `['direct']` on those versions of the cited tools on the Anthropic API, unless the
    request needs code execution. See [Web Tool Callers](../../models/anthropic.md#web-tool-callers).

    Set `['direct']` to have the model always call the web tools itself with no sandbox, which turns off
    dynamic filtering and makes the tools eligible for Zero Data Retention. A value set here is sent
    on whichever web tool version the model uses, and takes precedence over the citations default. A
    code execution caller gives the model the sandbox on any version. Anthropic rejects an empty list,
    `code_execution_20250825`, and a code execution caller on models without programmatic tool calling,
    such as Claude Haiku 4.5.
    See [the Anthropic docs](https://platform.claude.com/docs/en/agents-and-tools/tool-use/server-tools#zdr-and-allowed-callers).

    Tools passed as `extra_body['tools']` replace the ones Pydantic AI builds, so the setting isn't
    applied to a request that has them.
    """

    anthropic_eager_input_streaming: bool
    """Whether to enable eager input streaming on tool definitions.

    When enabled, all tool definitions will have `eager_input_streaming` set to `True`,
    allowing Anthropic to stream tool call arguments incrementally instead of buffering
    the entire JSON before streaming. This reduces latency for tool calls with large inputs.
    See https://platform.claude.com/docs/en/agents-and-tools/tool-use/fine-grained-tool-streaming for more information.
    """

    anthropic_betas: list[AnthropicBetaParam]
    """List of Anthropic beta features to enable for API requests.

    Each item can be a known beta name (e.g. 'interleaved-thinking-2025-05-14') or a custom string.
    Merged with auto-added betas (e.g. builtin tools), any betas from an `anthropic-beta` header in
    `extra_headers`, however its name is capitalized, and those in the client's `default_headers`, except on
    `AsyncAnthropicBedrock`, where Bedrock ignores them. See the Anthropic docs for available beta features.
    """

    anthropic_speed: Literal['standard', 'fast']
    """The inference speed mode for this request.

    `'fast'` enables high output-tokens-per-second inference for supported models (currently Claude Opus 4.6, 4.7, 4.8,
    5, and 5.5, Fable 5.2, and Mythos 5.2).
    On unsupported models or clients, `anthropic_speed='fast'` is ignored with a `UserWarning`.
    Fast mode is only available on the direct Anthropic API (not Bedrock, Vertex, or Foundry);
    see [Fast mode](../../models/anthropic.md#fast-mode) for each model's availability.
    A response that ran in fast mode records `'speed': 'fast'` in `provider_details`, which prices it at fast mode rates.
    Note: switching between `'fast'` and `'standard'` invalidates the prompt cache.
    """

    anthropic_inference_geo: Literal['us', 'global'] | str
    """Where model inference runs for this request, sent as Anthropic's `inference_geo` parameter.

    `'us'` keeps inference on US-based infrastructure, at 1.1x the standard price, which Pydantic AI's computed cost
    ([`ModelResponse.cost()`][pydantic_ai.messages.ModelResponse.cost]) doesn't include yet; `'global'` lets it run in
    any available geography. Other values are sent as given, for the API to accept or reject. When unset, the
    workspace's default inference geo applies. Where the request ran is reported
    in [`ModelResponse.provider_details`][pydantic_ai.messages.ModelResponse.provider_details] under `'inference_geo'`.

    It's sent on the Claude API, Claude Platform on AWS, Claude on Google Cloud (Anthropic managed), and in
    Message Batches. Models that don't support data residency (Claude Opus 4.5, Sonnet 4.5, Haiku 4.5 and older)
    reject it with a 400. On the Bedrock, Vertex AI and Foundry clients, where the endpoint or deployment decides the
    inference region, it's ignored with a `UserWarning`. See
    [the Anthropic docs](https://platform.claude.com/docs/en/manage-claude/data-residency) for details.
    """

    anthropic_context_management: BetaContextManagementConfigParam
    """Context management configuration for automatic compaction.

    When configured, Anthropic will automatically compact older context when the
    input token count exceeds the configured threshold. The compaction produces
    a summary that replaces the compacted messages.

    See [the Anthropic docs](https://docs.anthropic.com/en/docs/build-with-claude/compaction) for more details.
    """


_ResponseT = TypeVar('_ResponseT')


def _thinking_off_config(
    profile: AnthropicModelProfile, display: AnthropicThinkingDisplay | None, *, thinks_by_default: bool
) -> BetaThinkingConfigParam | Omit:
    """The `thinking` parameter for unified `thinking=False`."""
    if profile.get('thinking_always_enabled', False):
        # A model that can't turn thinking off thinks as little as it can: adaptively at the lowest effort,
        # which `_build_output_config` adds. A model without an effort setting is left at its default.
        # Summaries are only asked for here when requested, since `thinking=False` asked for no thinking.
        if display is not None:
            return {'type': 'adaptive', 'display': display}
        if profile.get('anthropic_supports_effort', False):
            return {'type': 'adaptive'}
        return OMIT
    # `display` is rejected on the `between_tools` and `disabled` blocks.
    if profile.get('anthropic_disables_thinking_with_between_tools', False):
        return {'type': 'between_tools'}
    if thinks_by_default:
        # Omitting `thinking` leaves it on for these models.
        return {'type': 'disabled'}
    return OMIT


@cache
def _bedrock_moves_default_header_betas() -> bool:
    """Whether the installed `anthropic` SDK moves a Bedrock client's `default_headers` betas into the request body.

    `anthropic` 2.23 started passing the client's custom headers into Bedrock option preparation, so
    `default_headers['anthropic-beta']` is moved into `anthropic_beta` in the body unless a per-request header
    replaces it. Earlier SDK versions ignore `default_headers['anthropic-beta']` on Bedrock.
    """
    try:
        from anthropic._models import FinalRequestOptions

        client = AsyncAnthropicBedrock(
            aws_access_key='x',
            aws_secret_key='x',
            aws_region='us-east-1',
            default_headers={'anthropic-beta': '_probe'},
        )
        prepare = getattr(client, '_prepare_bedrock_options', None)
        if prepare is None:
            return False
        options = prepare(
            FinalRequestOptions.construct(method='post', url='/v1/messages', json_data={'model': 'claude'})
        )
        return isinstance(options.json_data, dict) and options.json_data.get('anthropic_beta') == ['_probe']
    except Exception:
        return False


@dataclass(init=False)
class AnthropicModel(Model[AsyncAnthropicClient]):
    """A model that uses the Anthropic API.

    Internally, this uses the [Anthropic Python client](https://github.com/anthropics/anthropic-sdk-python) to interact with the API.

    Apart from `__init__`, all methods are private or match those of the base class.
    """

    unsupported_settings = frozenset({'frequency_penalty', 'logit_bias', 'presence_penalty', 'seed'})

    supported_tool_deferral_modes = frozenset({'standalone'})
    supported_tool_addition_modes = frozenset({'by_reference'})
    _renders_effort_deltas = True
    # The API ignores (and doesn't bill) blocks before a compaction block, so the trim only saves
    # request size here — but it also keeps a `tool_result` whose `tool_use` was trimmed away from
    # 400ing, since validation runs even on ignored content.
    #
    # Matches the inherited default, restated because it's what makes this adapter's trim correct
    # rather than an accident: the standing prompt travels in the top-level `system` parameter,
    # rebuilt from the opening `SystemPromptPart`s on every request, so the trim has to re-insert them.
    compaction_retains_standing_prompt = False
    _honors_compaction_boundaries = True
    # The Messages API has no audio or video block, and its document block takes a PDF or plain text.
    _unsupported_file_inputs = frozenset({'audio', 'video'})
    _supported_media_types = {'document': frozenset({'application/pdf', 'text/plain'})}
    # The Messages API takes `tool_use` and `tool_result` blocks on a request without `tools`, so a history's tool
    # calls, including another provider's native tool calls sent as function tool calls, need no stubs, unlike on
    # Converse.
    # Recorded in `test_claude_toolset_calls_go_back_to_a_request_without_the_computer_tool` (harness computer use) and
    # `test_gemini_web_search_continued_on_claude_without_tools` (`tests/models/test_native_tool_history_live.py`).

    _model_name: AnthropicModelName = field(repr=False)
    _provider: Provider[AsyncAnthropicClient] = field(repr=False)
    _history_digest_key: bytes | None = field(default=None, repr=False)

    def __init__(
        self,
        model_name: AnthropicModelName,
        *,
        provider: Literal['anthropic', 'gateway'] | Provider[AsyncAnthropicClient] = 'anthropic',
        profile: ModelProfileSpec | None = None,
        settings: ModelSettings | None = None,
        history_digest_key: bytes | None = None,
    ):
        """Initialize an Anthropic model.

        Args:
            model_name: The name of the Anthropic model to use. List of model names available
                [here](https://docs.anthropic.com/en/docs/about-claude/models).
            provider: The provider to use for the Anthropic API. Can be either the string 'anthropic' or an
                instance of `Provider[AsyncAnthropicClient]`. Defaults to 'anthropic'.
            profile: The model profile to use. Defaults to a profile picked by the provider based on the model name.
                The default 'anthropic' provider will use the default `..profiles.anthropic.anthropic_model_profile`.
            settings: Default model settings for this model instance.
            history_digest_key: A secret to key each thread response's
                [`history_digest`][pydantic_ai.messages.ModelResponse.history_digest] and `'thread_fingerprint'`
                with (an HMAC-SHA256), so stored history can't be used to test guesses at content redacted from
                it later, and a client sending the history can't swap in another conversation's response ID, or
                another configuration's fingerprint, to continue a thread. Every model continuing the same
                conversations needs the same key; a response recorded with another key, or none, starts a new
                thread rather than being continued.
        """
        self._model_name = model_name
        self._history_digest_key = history_digest_key

        if isinstance(provider, str):
            provider = infer_provider('gateway/anthropic' if provider == 'gateway' else provider)
        self._provider = provider

        super().__init__(settings=settings, profile=profile)

    @property
    def client(self) -> AsyncAnthropicClient:
        return self._provider.client

    @property
    def base_url(self) -> str:
        return str(self.client.base_url)

    @property
    def batch_max_requests(self) -> int | None:
        return 100_000 if self.profile.get('anthropic_supports_message_batches', False) else None

    @property
    def batch_max_bytes(self) -> int | None:
        return None if self.batch_max_requests is None else _batch.MAX_BATCH_BYTES

    def _no_batch_api_message(self) -> str:
        if is_gateway_provider(self._provider):
            return f'`AnthropicModel` {self.model_name!r} has no batch API through the Pydantic AI Gateway yet.'
        if isinstance(self.client, _BATCH_UNSUPPORTED_CLIENTS):
            return (
                f'`AnthropicModel` {self.model_name!r} has no batch API on this platform: Message Batches are served '
                'by the Claude API, with the `anthropic:` provider.'
            )
        return super()._no_batch_api_message()

    def batch_request_size(self, request: EncodedBatchRequest) -> int:
        return _batch.request_size(request)

    def _batch_credential(self) -> str:
        return _batch.batch_credential(self)

    async def batch_encode(self, request: BatchRequest) -> EncodedBatchRequest:
        return await _batch.batch_encode(self, request)

    async def batch_create(self, requests: Sequence[EncodedBatchRequest]) -> Batch:
        with map_api_errors(self.model_name):
            return await _batch.batch_create(self, requests)

    async def batch_status(self, batch: Batch) -> Batch:
        with map_api_errors(self.model_name):
            return await _batch.batch_status(self, batch)

    async def batch_results(self, batch: Batch) -> list[BatchResult]:
        with map_api_errors(self.model_name):
            return await _batch.batch_results(self, batch)

    async def batch_cancel(self, batch: Batch) -> Batch:
        with map_api_errors(self.model_name):
            return await _batch.batch_cancel(self, batch)

    def batch_decode(self, result: BatchResult, request: BatchRequest) -> ModelResponse:
        return _batch.batch_decode(self, result, request)

    @property
    def model_name(self) -> AnthropicModelName:
        """The model name."""
        return self._model_name

    def _has_provider_cache_settings(self, merged_settings: ModelSettings) -> bool:
        return any(key in merged_settings for key in _CACHE_SETTINGS_KEYS)

    def _effective_cache_settings(self, merged_settings: ModelSettings) -> tuple[CacheSetting | None, ...]:
        # Mirrors `prepare_request` precedence: when any explicit `anthropic_cache*` setting is present, the
        # unified value contributes nothing, since it also adds nothing to the request.
        if self._has_provider_cache_settings(merged_settings):
            settings = cast(AnthropicModelSettings, merged_settings)
            return (
                settings.get('anthropic_cache'),
                settings.get('anthropic_cache_instructions'),
                settings.get('anthropic_cache_tool_definitions'),
                settings.get('anthropic_cache_messages'),
            )
        return super()._effective_cache_settings(merged_settings)

    @property
    def system(self) -> str:
        """The model provider."""
        return self._provider.name

    @property
    def _system_entries_follow_user_turn(self) -> bool:
        # A request's mid-conversation system messages go in a `system` entry after its user turn.
        return True

    @cached_property
    def profile(self) -> AnthropicModelProfile:
        """The model profile.

        Anthropic web-tool availability depends on both model support and the client/platform, so the
        profile's `supported_native_tools` and `anthropic_supports_dynamic_filtering` are narrowed here
        for clients that don't support them (e.g. Bedrock, Vertex). Thinking-block binding is likewise narrowed, but
        by client class rather than by base URL: its beta and drop-block retry are verified against
        Anthropic's Messages API, which a proxied or gateway `AsyncAnthropic` still reaches.

        A `json_schema_transformer` from `_instance_profile_defaults` that moves a strict schema's draft-07
        `definitions` is dropped when the resolved `supports_json_schema_output` is off, since tools then go out
        without `strict`.
        """
        _profile = super().profile
        client = self._provider.client
        supported_native_tools = _profile.get('supported_native_tools', SUPPORTED_NATIVE_TOOLS)
        if isinstance(client, _WEB_SEARCH_UNSUPPORTED_CLIENTS):
            supported_native_tools = supported_native_tools - {WebSearchTool}
        if isinstance(client, _WEB_FETCH_UNSUPPORTED_CLIENTS):
            supported_native_tools = supported_native_tools - {WebFetchTool}
        if isinstance(client, _ADVISOR_UNSUPPORTED_CLIENTS):
            supported_native_tools = supported_native_tools - {AdvisorTool}
        if isinstance(client, _CODE_EXECUTION_UNSUPPORTED_CLIENTS):
            supported_native_tools = supported_native_tools - {CodeExecutionTool}
        supports_dynamic_filtering = _profile.get('anthropic_supports_dynamic_filtering', False) and not isinstance(
            client, _WEB_TOOLS_20260209_UNSUPPORTED_CLIENTS
        )
        supports_mid_conversation_effort = (
            _profile.get('supports_mid_conversation_effort', False)
            and not isinstance(client, _MID_CONVERSATION_EFFORT_UNSUPPORTED_CLIENTS)
            and (
                not isinstance(client, AsyncAnthropicBedrock | AsyncAnthropicBedrockMantle)
                or bedrock_claude_supports_mid_conversation_effort(self._model_name)
            )
        )
        _profile = merge_profile(
            _profile,
            AnthropicModelProfile(
                supported_native_tools=supported_native_tools,
                anthropic_supports_dynamic_filtering=supports_dynamic_filtering,
                supports_mid_conversation_effort=supports_mid_conversation_effort,
                anthropic_binds_thinking_blocks=_profile.get('anthropic_binds_thinking_blocks', False)
                and not isinstance(client, _THINKING_BINDING_UNSUPPORTED_CLIENTS),
                anthropic_accepts_file_and_container_ids=_profile.get('anthropic_accepts_file_and_container_ids', True)
                and not isinstance(client, _FILE_AND_CONTAINER_IDS_UNSUPPORTED_CLIENTS),
            ),
        )
        if isinstance(client, AsyncAnthropicBedrock):
            # AWS grants the 1-hour cache TTL to only a subset of Claude models, and withholds structured output
            # from some that have it on the direct API, matching `BedrockConverseModel`.
            _profile = merge_profile(
                _profile,
                AnthropicModelProfile(
                    supported_cache_retentions=bedrock_claude_cache_retentions(self._model_name),
                    supports_json_schema_output=_profile.get('supports_json_schema_output', False)
                    and not bedrock_lacks_claude_structured_output(self._model_name),
                ),
            )
        if _profile.get('json_schema_transformer') is _ClaudeAPIJsonSchemaTransformer and not _profile.get(
            'supports_json_schema_output', False
        ):
            # `_map_tool_definition` then sends a strict tool without `strict`, where the `$ref`s may dangle, and a
            # moved `dict` entry would be closed to `{}`.
            _profile = merge_profile(
                _profile, AnthropicModelProfile(json_schema_transformer=AnthropicJsonSchemaTransformer)
            )
        return cast(AnthropicModelProfile, _profile)

    def _instance_profile_defaults(self, profile: ModelProfile) -> ModelProfile:
        """Set the defaults that depend on the client, before the user's `profile=` applies.

        `anthropic_supports_message_batches` follows the client class: only the Claude API's own client serves
        Message Batches, and not through the Pydantic AI Gateway, which doesn't serve them yet.

        `anthropic_count_tokens_accepts_server_tools` is on for `AsyncAnthropic` clients and off for the platform
        clients whose count endpoints aren't verified to accept server tools, unless the provider's profile already
        sets it.

        `anthropic_supports_inference_geo` is on for `AsyncAnthropic` clients and off for the Bedrock, Vertex AI and
        Foundry clients, where the endpoint decides the inference region, unless the provider's profile already sets it.

        `anthropic_supports_message_threads` is on for the `AsyncAnthropic` and Foundry clients and off for the Bedrock
        and Vertex AI clients, where Anthropic doesn't offer threads, unless the provider's profile already sets it.

        The legacy InvokeModel API rejects top-level automatic caching with a 400 on the models it doesn't serve
        from the Messages API infrastructure, so `supports_auto_cache` is narrowed by model on the legacy Bedrock
        client, and `anthropic_cache` and the unified `cache` setting place a breakpoint on the last block there
        instead. Narrowing the default rather than the resolved profile lets a `supports_auto_cache` the user sets
        explicitly win, for models this list doesn't know yet.

        Anthropic's strict-schema limits are only checked on the clients they were verified on, and a user whose
        Vertex or Foundry deployment is known to enforce them can opt in with `anthropic_enforces_strict_schema_limits`.
        Claude 5.6's raised limits are likewise only kept on the plain `AsyncAnthropic` client they were verified
        on; the Google Cloud, Bedrock, Bedrock Mantle, and Claude Platform on AWS clients keep the standard limits.

        `ComputerTool` is left out of `supported_native_tools` on the Vertex AI, Foundry and Claude Platform on AWS
        clients, where it is unverified. A user who has checked it there can add it to `supported_native_tools`.

        `anthropic_calls_cited_web_tools_directly` is on for `AsyncAnthropic` clients and off for every client in
        `_CITED_WEB_TOOLS_DIRECT_UNVERIFIED_CLIENTS`, Claude Platform on AWS included, unless the provider's profile
        already sets it.

        `rejects_unpaired_tool_calls` is on for `AsyncAnthropic` clients and off for the Bedrock, Bedrock Mantle,
        Vertex AI and Foundry clients, which aren't verified to reject an unpaired tool call, unless the provider's
        profile already sets it.

        `anthropic_fits_thinking_budget_to_max_tokens` is on for Claude models on the `AsyncAnthropic` client itself,
        where the rejection it avoids is verified, and off for every other client, its subclasses included, and for
        other models served over the same API, unless the provider's profile already sets it.

        `restricts_tool_call_id_characters` is on for the `AsyncAnthropic` client itself, where the rejection it avoids
        is verified, and off for every other client, its subclasses included, unless the provider's profile already
        sets it.

        `deprecation` is dropped for the Bedrock, Bedrock Mantle and Vertex AI clients, whose platforms retire Claude
        models on their own schedules.

        `json_schema_transformer` moves a strict schema's draft-07 `definitions` under `$defs` on plain `AsyncAnthropic`
        clients, proxies and the Pydantic AI Gateway included. The move is verified on the Claude API only, so every
        other client class, the `AsyncAnthropic` subclasses included, keeps `AnthropicJsonSchemaTransformer`, and so
        does a provider whose profile sets another transformer. `profile` drops it again when the resolved
        `supports_json_schema_output` is off.

        `anthropic_supports_fast_speed` is off for Claude Opus 5.6 in the shared profile, because the Claude
        API rejects `speed: 'fast'` on it (400, verified live, with and without the `fast-mode-2026-02-01`
        beta), where Opus 5.5 accepts it; the Pydantic AI Gateway relays the same rejection (verified live).
        Anthropic documents fast mode for Opus 5.6 on Claude Models on Google Cloud first, so the Google
        Cloud client opts the models listed there back in; every other client keeps the profile's value.
        """
        client = self._provider.client
        if 'deprecation' in profile and isinstance(client, _OWN_DEPRECATION_SCHEDULE_CLIENTS):
            profile = merge_profile(profile, AnthropicModelProfile(deprecation=None))
        profile = merge_profile(
            profile,
            AnthropicModelProfile(
                anthropic_supports_message_batches=not isinstance(client, _BATCH_UNSUPPORTED_CLIENTS)
                and not is_gateway_provider(self._provider)
            ),
        )
        profile = self._with_google_cloud_fast_speed(profile)
        if 'anthropic_count_tokens_accepts_server_tools' not in profile:
            profile = merge_profile(
                profile,
                AnthropicModelProfile(
                    anthropic_count_tokens_accepts_server_tools=not isinstance(
                        client, _COUNT_TOKENS_SERVER_TOOLS_UNVERIFIED_CLIENTS
                    )
                ),
            )
        if isinstance(client, AsyncAnthropicBedrock) and not bedrock_claude_supports_automatic_caching(
            self._model_name
        ):
            profile = merge_profile(profile, AnthropicModelProfile(supports_auto_cache=False))
        if 'anthropic_supports_inference_geo' not in profile:
            profile = merge_profile(
                profile,
                AnthropicModelProfile(
                    anthropic_supports_inference_geo=not isinstance(client, _INFERENCE_GEO_UNSUPPORTED_CLIENTS)
                ),
            )
        if 'anthropic_supports_message_threads' not in profile:
            profile = merge_profile(
                profile,
                AnthropicModelProfile(
                    anthropic_supports_message_threads=not isinstance(client, _MESSAGE_THREADS_UNSUPPORTED_CLIENTS)
                ),
            )
        profile = self._strict_schema_limits_profile_defaults(profile, client)
        if isinstance(client, _COMPUTER_UNSUPPORTED_CLIENTS):
            profile = merge_profile(
                profile,
                AnthropicModelProfile(
                    supported_native_tools=profile.get('supported_native_tools', SUPPORTED_NATIVE_TOOLS)
                    - {ComputerTool}
                ),
            )
        if 'anthropic_calls_cited_web_tools_directly' not in profile:
            profile = merge_profile(
                profile,
                AnthropicModelProfile(
                    anthropic_calls_cited_web_tools_directly=not isinstance(
                        client, _CITED_WEB_TOOLS_DIRECT_UNVERIFIED_CLIENTS
                    )
                ),
            )
        if 'rejects_unpaired_tool_calls' not in profile:
            profile = merge_profile(
                profile,
                AnthropicModelProfile(
                    rejects_unpaired_tool_calls=not isinstance(client, _UNPAIRED_TOOL_CALLS_UNVERIFIED_CLIENTS)
                ),
            )
        if 'anthropic_fits_thinking_budget_to_max_tokens' not in profile:
            # The rejection of `max_tokens <= budget_tokens` was reproduced on the Claude API, directly and through
            # the gateway, and not on the other clients: https://platform.claude.com/docs/en/build-with-claude/extended-thinking
            profile = merge_profile(
                profile,
                AnthropicModelProfile(
                    anthropic_fits_thinking_budget_to_max_tokens=type(client) is AsyncAnthropic
                    and self._model_name.startswith('claude-')
                ),
            )
        if type(client) is AsyncAnthropic and profile.get('json_schema_transformer') is AnthropicJsonSchemaTransformer:
            profile = merge_profile(
                profile, AnthropicModelProfile(json_schema_transformer=_ClaudeAPIJsonSchemaTransformer)
            )

        if 'restricts_tool_call_id_characters' not in profile:
            profile = merge_profile(
                profile,
                # Absent from `DEFAULT_PROFILE` on purpose: the `not in profile` check above needs it unset.
                # The rejection of a `tool_use.id` outside `^[a-zA-Z0-9_-]+$` was reproduced on the Claude API,
                # directly and through the Gateway, and not on the other clients:
                # https://github.com/pydantic/pydantic-ai/issues/14062
                AnthropicModelProfile(restricts_tool_call_id_characters=type(client) is AsyncAnthropic),
            )
        return profile

    def _strict_schema_limits_profile_defaults(
        self, profile: ModelProfile, client: AsyncAnthropicClient
    ) -> ModelProfile:
        """Turn the strict-schema limit checks off on the clients they were not verified on.

        Vertex and Foundry keep the standard limits unchecked; the Google Cloud, Bedrock, Bedrock Mantle, and
        Claude Platform on AWS clients keep the standard limits checked, because Claude 5.6's raised limits
        were verified live only on the plain `AsyncAnthropic` client.
        """
        if isinstance(client, _STRICT_SCHEMA_LIMITS_UNVERIFIED_CLIENTS):
            profile = merge_profile(profile, AnthropicModelProfile(anthropic_enforces_strict_schema_limits=False))
        if isinstance(client, _RAISED_STRICT_SCHEMA_LIMITS_UNVERIFIED_CLIENTS):
            profile = merge_profile(
                profile,
                AnthropicModelProfile(
                    anthropic_max_strict_tools=_STANDARD_MAX_STRICT_TOOLS,
                    anthropic_max_strict_optional_parameters=_STANDARD_MAX_STRICT_OPTIONAL_PARAMETERS,
                    anthropic_max_strict_union_parameters=_STANDARD_MAX_STRICT_UNION_PARAMETERS,
                ),
            )
        return profile

    def _with_google_cloud_fast_speed(self, profile: ModelProfile) -> ModelProfile:
        """Opt fast mode back in for the models Anthropic documents it for on Claude Models on Google Cloud.

        The shared profile excludes Claude Opus 5.6 because the Claude API rejects `speed: 'fast'` on it;
        Anthropic documents fast mode for it on Claude Models on Google Cloud first, so the Google Cloud
        client enables it for the listed models. Every other client keeps the profile's value.
        """
        if isinstance(self.client, AsyncAnthropicGoogleCloud) and _google_cloud_supports_fast_speed(self._model_name):
            return merge_profile(profile, AnthropicModelProfile(anthropic_supports_fast_speed=True))
        return profile

    def _classifies_schema_too_complex(self) -> bool:
        return True

    @classmethod
    def supported_native_tools(cls) -> frozenset[type[AbstractNativeTool]]:
        """The set of builtin tool types this model can handle."""
        return frozenset(
            {
                WebSearchTool,
                CodeExecutionTool,
                WebFetchTool,
                MemoryTool,
                MCPServerTool,
                ToolSearchTool,
                AdvisorTool,
                ComputerTool,
            }
        )

    def unsupported_native_tool_settings(self, native_tool: AbstractNativeTool) -> frozenset[str]:
        """Return `native_tool`'s restricting settings that Anthropic's web tools don't take: `external_web_access=False`."""
        if isinstance(native_tool, WebSearchTool | WebFetchTool):
            return native_tool.restricting_settings - {'allowed_domains', 'blocked_domains', 'max_uses'}
        return frozenset()

    async def request(
        self,
        messages: list[ModelMessage],
        model_settings: ModelSettings | None,
        model_request_parameters: ModelRequestParameters,
    ) -> ModelResponse:
        check_allow_model_requests()
        model_settings, model_request_parameters = self.prepare_request(
            model_settings,
            model_request_parameters,
        )
        model_settings = cast(AnthropicModelSettings, model_settings or {})
        thread_record = ThreadRecord()
        response = await self._messages_create(
            messages, False, model_settings, model_request_parameters, thread_record=thread_record
        )
        model_response = await self._finish_response(
            response, messages, model_settings, model_request_parameters, thread_record=thread_record
        )
        mark_continuation_context_input_tokens(messages, model_response)
        return model_response

    async def _finish_response(
        self,
        response: BetaMessage | AnthropicEventStream,
        messages: list[ModelMessage],
        model_settings: AnthropicModelSettings,
        model_request_parameters: ModelRequestParameters,
        *,
        thread_record: ThreadRecord | None = None,
    ) -> ModelResponse:
        """Turn the response to a non-streaming `_messages_create` call into a `ModelResponse`.

        With `thread_record`, the response records the message thread its request was sent in, if any.
        """
        response = check_json_response(self.model_name, response)
        code_execution_in_open_turn = open_turn_has_code_execution(messages, self.system)
        if isinstance(response, BetaMessage):
            model_response = self._process_response(
                response,
                model_request_parameters,
                model_settings,
                fetched_pages_from_history(messages),
                code_execution_in_open_turn=code_execution_in_open_turn,
            )
            if thread_record is None:
                return model_response
            return thread_record.stamp(model_response, from_fallback_model=served_by_fallback_model(response.usage))
        # The request was streamed behind the scenes, see `_messages_create`. `map_api_errors` maps a transport
        # error that breaks the stream off, both while it opens and while it's read.
        async with response.source:
            streamed_response = await self._process_streamed_response(
                response,
                model_request_parameters,
                model_settings,
                fetched_pages_from_history(messages),
                code_execution_in_open_turn=code_execution_in_open_turn,
                thread_record=thread_record,
            )
            async for _ in streamed_response:
                pass
        return streamed_response.get()

    async def compact_messages(
        self,
        request_context: ModelRequestContext,
        *,
        instructions: str | None = None,
    ) -> ModelResponse:
        """Compact messages with Anthropic's on-demand compaction.

        This sends the conversation to the Messages API with the `compaction` parameter, which summarizes it instead
        of replying. It reads the conversation's prompt cache, like any other request with the same prefix. The
        returned `ModelResponse` holds a single `CompactionPart` with the readable summary, and its signature in
        `provider_details`. Keep it in the message history: later requests send it back in place of the messages
        before it, with the `compact-2026-09-04` beta that it needs. Only Claude models that support on-demand
        compaction accept the block.

        The parameters Anthropic rejects on a compaction request are left out of it: `stop_sequences`, structured
        output's `output_config.format`, the `remaining` task budget and `anthropic_context_management`. A forcing
        `tool_choice` is relaxed to `auto`, and the calls of a trailing response that has no tool results yet are
        dropped. Images and documents in the summarized messages don't survive compaction.

        Args:
            request_context: The model request context containing messages, settings, and parameters.
            instructions: Optional focus for the summary, such as what to keep. Anthropic replaces its whole
                summarization prompt with the instructions it's given, so the focus is sent inside a full
                summarization prompt rather than on its own. On OpenAI, `instructions` replaces the agent's
                instructions for the compaction request instead.

        Returns:
            A `ModelResponse` with a single `CompactionPart` containing the summary.

        Raises:
            UserError: If the model doesn't support on-demand compaction, according to its
                [`supports_compaction_on_demand`][pydantic_ai.profiles.ModelProfile.supports_compaction_on_demand]
                profile flag.
            UnexpectedModelBehavior: If Anthropic returns no summary, for example when `max_tokens` cuts it off.
        """
        check_allow_model_requests()
        if not self.profile.get('supports_compaction_on_demand', False):
            raise UserError(
                f'{self.model_name!r} does not support on-demand compaction. '
                'See https://platform.claude.com/docs/en/build-with-claude/compaction-on-demand for the supported models.'
            )
        model_settings, model_request_parameters = self.prepare_request(
            request_context.model_settings,
            request_context.model_request_parameters,
        )
        model_settings = cast(AnthropicModelSettings, model_settings or {})
        compaction = BetaCompactionConfigParam(type='summarize')
        if instructions and (focus := instructions.strip()):
            compaction['instructions'] = compaction_instructions(focus)
        messages = without_unanswered_tool_calls(list(request_context.messages))
        response = await self._messages_create(
            messages, False, model_settings, model_request_parameters, compaction=compaction
        )
        model_response = await self._finish_response(response, messages, model_settings, model_request_parameters)

        # A summary that's missing or empty is no compaction boundary, so the history it would replace can't be dropped.
        match model_response.parts:
            case [CompactionPart(content=str(content))] if content:
                # The usage is the conversation that was summarized, but the context the response leaves behind
                # is the summary alone, its output: a size trigger mustn't read the old conversation back.
                mark_context_input_tokens(model_response, 0)
                return model_response
            case _:
                stop_reason = (model_response.provider_details or {}).get('finish_reason')
                raise UnexpectedModelBehavior(
                    f'Anthropic returned no compaction summary (stop reason {stop_reason!r}).'
                    + (' Raise `max_tokens` to leave room for the summary.' if stop_reason == 'max_tokens' else '')
                )

    async def count_tokens(
        self,
        messages: list[ModelMessage],
        model_settings: ModelSettings | None,
        model_request_parameters: ModelRequestParameters,
    ) -> usage.RequestUsage:
        check_allow_model_requests()
        model_settings, model_request_parameters = self.prepare_request(
            model_settings,
            model_request_parameters,
        )

        response = await self._messages_count_tokens(
            messages, cast(AnthropicModelSettings, model_settings or {}), model_request_parameters
        )

        return usage.RequestUsage(input_tokens=check_json_response(self.model_name, response).input_tokens)

    @asynccontextmanager
    async def request_stream(
        self,
        messages: list[ModelMessage],
        model_settings: ModelSettings | None,
        model_request_parameters: ModelRequestParameters,
        run_context: RunContext[Any] | None = None,
    ) -> AsyncGenerator[StreamedResponse]:
        check_allow_model_requests()
        model_settings, model_request_parameters = self.prepare_request(
            model_settings,
            model_request_parameters,
        )
        model_settings = cast(AnthropicModelSettings, model_settings or {})
        thread_record = ThreadRecord()
        response = await self._messages_create(
            messages, True, model_settings, model_request_parameters, thread_record=thread_record
        )
        async with response.source:
            streamed_response = await self._process_streamed_response(
                response,
                model_request_parameters,
                model_settings,
                fetched_pages_from_history(messages),
                code_execution_in_open_turn=open_turn_has_code_execution(messages, self.system),
                thread_record=thread_record,
            )
            yield streamed_response
            mark_continuation_context_input_tokens(messages, streamed_response)

    def _request_thinks(
        self, model_settings: ModelSettings | None, model_request_parameters: ModelRequestParameters
    ) -> bool:
        return request_thinking_type(self.profile, model_settings, model_request_parameters) is not None

    def _overrides_unified_effort(self, model_settings: Mapping[str, object]) -> bool:
        return model_settings.get('anthropic_effort') is not None

    def _settings_overriding_thinking(self, model_settings: Mapping[str, object]) -> tuple[str, ...]:
        overriding: list[str] = []
        # `_translate_thinking` sends an explicit thinking config instead of the unified one.
        if model_settings.get('anthropic_thinking'):
            overriding.append('anthropic_thinking')
        # `_build_output_config` sends an explicit effort instead of the one an effort-level `thinking` maps to.
        if (
            model_settings.get('anthropic_effort') is not None
            and isinstance(model_settings.get('thinking'), str)
            and self.profile.get('anthropic_supports_effort', False)
        ):
            overriding.append('anthropic_effort')
        return tuple(overriding)

    def _settings_overriding_thinking_summary(self, model_settings: Mapping[str, object]) -> tuple[str, ...]:
        # `_translate_thinking` sends an explicit thinking config as is, and an explicit `display` wins over the
        # unified one.
        overriding = [key for key in ('anthropic_thinking', 'anthropic_thinking_display') if model_settings.get(key)]
        return tuple(overriding)

    def _default_structured_output_mode(
        self, model_settings: ModelSettings | None, model_request_parameters: ModelRequestParameters
    ) -> StructuredOutputMode:
        # Extended thinking rejects the forced tool choice Tool Output relies on.
        if (
            model_request_parameters.output_tools
            and request_thinking_type(self.profile, model_settings, model_request_parameters) == 'enabled'
        ):
            mode: StructuredOutputMode = (
                'native' if self.profile.get('supports_json_schema_output', False) else 'prompted'
            )
        else:
            mode = super()._default_structured_output_mode(model_settings, model_request_parameters)
        return default_output_mode_within_limits(
            self, mode, model_settings, model_request_parameters, self._strict_schema_limit_exceeded
        )

    def _strict_schema_limit_exceeded(
        self, model_settings: ModelSettings | None, model_request_parameters: ModelRequestParameters
    ) -> str | None:
        """The limit the request's strict schemas exceed, where the API enforces Anthropic's limits."""
        return model_exceeded_limit(
            self,
            model_settings,
            model_request_parameters,
            supports_strict_tools=self._sends_strict_tools,
            sent_tools=lambda settings, params: self._tool_choice_declarations(
                cast(AnthropicModelSettings, settings or {}), params
            )[0].values(),
        )

    def _sends_strict_tools(self) -> bool:
        """Whether a tool with `strict=True` is sent with `strict`."""
        return self.profile.get('supports_json_schema_output', False) and self.profile.get(
            'anthropic_supports_strict_tool_definition', True
        )

    def _warn_lossy_strict_tools(
        self,
        model_settings: AnthropicModelSettings,
        requested: ModelRequestParameters,
        prepared: ModelRequestParameters,
    ) -> None:
        """Warn about each tool whose strict schema loses constraints in Anthropic's transformation.

        A function or output tool the request sends, which `requested` marks with an explicit `strict=True`, warns when
        `transform_schema()` removes or moves into the description a keyword the model could have been constrained by,
        naming the tool and the keywords. Only the tools that remain after a `tool_choice` restriction warn. Native
        output is always sent strict, and strictness the profile chose isn't the user's, so neither warns.
        `suppress_warnings()` silences it for requests that are prepared and not sent.
        """
        transformer = self.profile.get('json_schema_transformer')
        if (
            PREPARE_WARNINGS_SUPPRESSED.get()
            or not self._sends_strict_tools()
            or transformer is None
            or not issubclass(transformer, AnthropicJsonSchemaTransformer)
        ):
            return
        strict_tools = [tool for tool in requested.declared_tool_defs.values() if tool.strict is True]
        if not strict_tools:
            return
        sent = self._tool_choice_declarations(model_settings, prepared)[0]
        for tool in strict_tools:
            if tool.name not in sent:
                continue
            # A second walk of the schema the request just walked, with schema counting on so that it doesn't repeat
            # that walk's other warnings.
            schema_transformer = transformer(tool.parameters_json_schema, strict=True)
            token = _COUNTING_STRICT_SCHEMAS.set(True)
            try:
                schema_transformer.walk()
            finally:
                _COUNTING_STRICT_SCHEMAS.reset(token)
            if removed := schema_transformer._lost_keywords:  # pyright: ignore[reportPrivateUsage]
                warn_lossy_strict_tool(tool.name, removed)

    def prepare_request(
        self, model_settings: ModelSettings | None, model_request_parameters: ModelRequestParameters
    ) -> tuple[ModelSettings | None, ModelRequestParameters]:
        profile = self.profile
        merged = merge_model_settings(self.settings, model_settings) or {}

        # Typed budget thinking fails here with a `UserError`, kept for backward compatibility. Budget thinking in
        # `extra_body['thinking']` is sent as is: the API rejects it with a 400, which `FallbackModel`, `ModelFallback`
        # and `model_request_batch` handle as a failure of that one request, and a check before sending would turn it
        # into a hard failure for them.
        if (
            profile.get('anthropic_disallows_budget_thinking', False)
            and (anthropic_thinking := merged.get('anthropic_thinking'))
            and anthropic_thinking.get('type') == 'enabled'
        ):
            raise UserError(
                f'{self.model_name!r} does not support '
                "`anthropic_thinking={'type': 'enabled', 'budget_tokens': ...}`. "
                "Use `anthropic_thinking={'type': 'adaptive'}` and `anthropic_effort=...` instead."
            )

        # Resolve 'auto' here so the strict-forcing check below also applies when native mode is reached
        # via the default rather than an explicit `NativeOutput(...)`; `super().prepare_request()` would
        # otherwise only resolve it after `customize_request_parameters()` has already transformed the schema.
        model_request_parameters = model_request_parameters.with_default_output_mode(
            self._default_structured_output_mode(merged, model_request_parameters)
        )

        if model_request_parameters.output_mode == 'native':
            assert model_request_parameters.output_object is not None
            if model_request_parameters.output_object.strict is False:
                raise UserError(
                    'Setting `strict=False` on `output_type=NativeOutput(...)` is not allowed for Anthropic models.'
                )
            model_request_parameters = replace(
                model_request_parameters, output_object=replace(model_request_parameters.output_object, strict=True)
            )

        requested = model_request_parameters
        prepared_settings, model_request_parameters = super().prepare_request(model_settings, model_request_parameters)
        anthropic_settings = cast(AnthropicModelSettings, prepared_settings or {})
        model_request_parameters = self._drop_native_tools_beside_forced_computer(
            anthropic_settings, model_request_parameters
        )
        if exceeded := self._strict_schema_limit_exceeded(prepared_settings, model_request_parameters):
            raise limit_exceeded_error(exceeded, self.model_name)
        self._warn_lossy_strict_tools(anthropic_settings, requested, model_request_parameters)
        if not extends_max_output(self._request_betas(anthropic_settings)):
            prepared_settings = cap_max_tokens(prepared_settings, profile.get('anthropic_max_output_tokens'))
        if prepared_settings:
            prepared_settings = self._drop_rejected_sampling_settings(prepared_settings, model_request_parameters)
        # Explicit `anthropic_cache*` settings take precedence over the unified `cache` setting.
        if (cache := model_request_parameters.cache) and not any(
            key in (prepared_settings or {}) for key in _CACHE_SETTINGS_KEYS
        ):
            prepared_settings = self._translate_cache(cast(AnthropicModelSettings, prepared_settings or {}), cache)
        return prepared_settings, model_request_parameters

    def _drop_rejected_sampling_settings(
        self, model_settings: ModelSettings, model_request_parameters: ModelRequestParameters
    ) -> ModelSettings | None:
        """Drop the sampling settings the model rejects alone or with the rest of the request."""
        profile = self.profile
        model_rejects = profile.get('anthropic_disallows_sampling_settings', False)
        api_version = None if model_rejects else self._sampling_rejecting_api_version(model_settings)
        if model_rejects or api_version:
            filtered: ModelSettings = {**model_settings}
            self._drop_unsupported_sampling_settings(filtered, api_version=api_version)
            return filtered or None
        return self._drop_sampling_settings_rejected_on_wire(model_settings, model_request_parameters)

    def _drop_sampling_settings_rejected_on_wire(
        self, model_settings: ModelSettings, model_request_parameters: ModelRequestParameters
    ) -> ModelSettings | None:
        """Drop the sampling settings the model rejects with the rest of the request, as the request goes out.

        An `extra_body` entry wins over the setting of the same name on the wire, so a `thinking` or sampling
        setting there is the one judged, and a dropped one is removed from `extra_body` too.
        """
        if (caller_thinking := extra_body_thinking(cast(AnthropicModelSettings, model_settings))) is not None:
            thinking = caller_thinking.get('type') in ('enabled', 'adaptive')
        else:
            thinking = request_thinking_type(self.profile, model_settings, model_request_parameters) is not None
        extra_body = model_settings.get('extra_body')
        body: dict[str, Any] = dict(extra_body) if is_str_mapping(extra_body) else {}
        wire_settings: ModelSettings = {**model_settings}
        for setting in ANTHROPIC_SAMPLING_PARAMS:
            if setting in body:
                wire_settings[setting] = body[setting]
        kept = drop_conflicting_sampling_settings(wire_settings, self.profile, thinking=thinking)
        dropped = {setting for setting in ANTHROPIC_SAMPLING_PARAMS if setting in wire_settings and setting not in kept}
        filtered: ModelSettings = {**model_settings}
        for setting in dropped:
            filtered.pop(setting, None)
        if dropped & body.keys():
            filtered['extra_body'] = {key: value for key, value in body.items() if key not in dropped}
        return filtered or None

    def _sampling_rejecting_api_version(self, model_settings: ModelSettings) -> str | None:
        """The request's API version, if it rejects `temperature`, `top_p` and `top_k` on every model.

        `anthropic>=2` sends `anthropic-version: 2026-10-21` by default, which rejects them even at their defaults.
        The version is the client's `default_headers` entry, unless the request's `extra_headers` sets its own.
        The legacy Bedrock client pins its own version in the request body instead.
        """
        if isinstance(self.client, AsyncAnthropicBedrock):
            return None
        version = ''
        headers = [*self.client.default_headers.items(), *(model_settings.get('extra_headers') or {}).items()]
        for name, value in headers:
            # The SDK folds header names case-insensitively, the last one winning, and drops one set to `omit`.
            if name.lower() == 'anthropic-version':
                version = value if isinstance(value, str) else ''
        return version if version >= _SAMPLING_REJECTED_API_VERSION else None

    def _sampling_rejection_reason(self, api_version: str | None) -> str:
        if api_version is None:
            return f'are not supported by {self.model_name!r}'
        return (
            f'are rejected by Anthropic API version {api_version!r}; send `anthropic-version: 2023-06-01` '
            "via the client's `default_headers` or the `extra_headers` model setting to keep them"
        )

    def _drop_unsupported_sampling_settings(
        self, model_settings: ModelSettings, *, api_version: str | None = None
    ) -> None:
        """Drop the sampling settings, warning that the model, or the API version if given, rejects them."""
        dropped = {setting for setting in ANTHROPIC_SAMPLING_PARAMS if setting in model_settings}
        extra_body = model_settings.get('extra_body')
        if is_body_mapping(extra_body):
            dropped |= {setting for setting in ANTHROPIC_SAMPLING_PARAMS if setting in extra_body}
            model_settings['extra_body'] = {
                key: value for key, value in extra_body.items() if key not in ANTHROPIC_SAMPLING_PARAMS
            }

        for setting in ANTHROPIC_SAMPLING_PARAMS:
            model_settings.pop(setting, None)

        if dropped:
            ordered = [setting for setting in ANTHROPIC_SAMPLING_PARAMS if setting in dropped]
            warnings.warn(
                f'Sampling parameters {ordered} {self._sampling_rejection_reason(api_version)}. '
                'These settings will be ignored.',
                UserWarning,
                stacklevel=2,
            )

    def _translate_thinking(
        self,
        model_settings: AnthropicModelSettings,
        model_request_parameters: ModelRequestParameters,
    ) -> BetaThinkingConfigParam | Omit:
        """Get the thinking parameter, falling back to unified thinking."""
        if anthropic_thinking := model_settings.get('anthropic_thinking'):
            return anthropic_thinking
        thinking = model_request_parameters.thinking
        thinks_by_default = self.profile.get('thinking_enabled_by_default', False)
        display = resolve_anthropic_thinking_display(
            model_settings.get('anthropic_thinking_display'), model_settings.get('thinking_summary')
        )
        if thinking is False:
            return _thinking_off_config(self.profile, display, thinks_by_default=thinks_by_default)
        if thinking is None:
            if display is not None and thinks_by_default:
                # These models think without a `thinking` parameter, so choosing what they return takes the
                # adaptive block they'd use anyway.
                return {'type': 'adaptive', 'display': display}
            return OMIT
        result: BetaThinkingConfigParam
        if self.profile.get('anthropic_supports_adaptive_thinking', False):
            result = {'type': 'adaptive'}
        else:
            result = {'type': 'enabled', 'budget_tokens': ANTHROPIC_THINKING_BUDGET_MAP[thinking]}
        # Unified `thinking` asks for summaries unless told otherwise: newer models default to `'omitted'`, which
        # returns the thinking blocks empty.
        result['display'] = display or 'summarized'
        return result

    @overload
    async def _messages_create(
        self,
        messages: list[ModelMessage],
        stream: Literal[True],
        model_settings: AnthropicModelSettings,
        model_request_parameters: ModelRequestParameters,
        *,
        compaction: BetaCompactionConfigParam | None = None,
        thread_record: ThreadRecord | None = None,
    ) -> AnthropicEventStream:
        pass

    @overload
    async def _messages_create(
        self,
        messages: list[ModelMessage],
        stream: Literal[False],
        model_settings: AnthropicModelSettings,
        model_request_parameters: ModelRequestParameters,
        *,
        compaction: BetaCompactionConfigParam | None = None,
        thread_record: ThreadRecord | None = None,
    ) -> BetaMessage | AnthropicEventStream:
        pass

    async def _messages_create(
        self,
        messages: list[ModelMessage],
        stream: bool,
        model_settings: AnthropicModelSettings,
        model_request_parameters: ModelRequestParameters,
        *,
        compaction: BetaCompactionConfigParam | None = None,
        thread_record: ThreadRecord | None = None,
    ) -> BetaMessage | AnthropicEventStream:
        """Calls the Anthropic API to create a message.

        This is the last step before sending the request to the API.
        Most preprocessing has happened in `prepare_request()`.

        A non-streaming request is streamed anyway when the SDK requires it for its `max_tokens`, so its response
        can be a stream too.

        With `compaction`, this is a compaction request, which samples no reply: the parameters Anthropic rejects
        on one are settled here, on the request as it would otherwise be sent, so the rest of the request (and the
        prompt cache it reads) stays the same.

        With `thread_record`, the request uses a message thread when `anthropic_previous_message_id` applies (see
        `may_use_thread` and `_first_attempt`), and the record gets the fingerprint to stamp on the response when it
        did, or when threads don't support the request.
        """
        if thread_record is not None and not may_use_thread(self, model_settings, compaction):
            thread_record = None
        prepared = await self._prepare_messages_create(
            messages,
            model_settings,
            model_request_parameters,
            compaction=compaction,
            record_cache_breakpoints_on_send=thread_record is not None,
        )
        anthropic_profile = self.profile
        client = with_max_retries_keeping_aws_profile(self.client, model_settings)
        create = partial(self._create_message, client, messages, model_settings, prepared, stream)

        initial_thinking = prepared.initial_thinking
        initial_betas = prepared.initial_betas
        initial_thinking_override = prepared.initial_thinking_override
        retry_container = prepared.container
        with (
            map_api_errors(
                self.model_name,
                self._provider.model_id_namespace,
                tool_defs=model_request_parameters.tool_defs,
                url_derived_toolset_ids=model_request_parameters._telemetry_mcp_url_toolset_ids,  # pyright: ignore[reportPrivateUsage]
            ),
            map_decode_errors(self.model_name),
        ):
            try:
                return await self._first_attempt(
                    messages,
                    model_settings,
                    model_request_parameters,
                    prepared,
                    lambda thread: create(
                        prepared.container, initial_thinking, initial_betas, initial_thinking_override, thread
                    ),
                    thread_record,
                )
            except (APIStatusError, APIConnectionError) as error:
                # `status_and_body` also reads a status a retrying transport gave up on, which `anthropic` wraps in
                # `APIConnectionError`, so the recoveries below run for it as for the SDK's own error.
                response = status_and_body(error)
                if (
                    response is not None
                    and is_expired_container_error(*response)
                    and prepared.container_from_history
                    and any(
                        is_str_dict(block) and block['type'] == 'container_upload'
                        for message in prepared.anthropic_messages
                        for block in message['content']
                    )
                ):
                    try:
                        return await create(None, initial_thinking, initial_betas, initial_thinking_override)
                    except (APIStatusError, APIConnectionError) as fallback_error:
                        # Classify what the fallback hit, not the 500 that caused it, so a stale
                        # thinking block rejected only on this attempt still reaches the retry
                        # below. The history-resolved container is gone, so it stays dropped there.
                        error, response = fallback_error, status_and_body(fallback_error)
                        retry_container = None
                if response is None or not is_stale_thinking_block_error(
                    anthropic_profile, prepared.initial_effective_thinking, *response
                ):
                    raise error
            return await self._retry_dropping_stale_thinking_blocks(
                prepared,
                lambda thinking, betas, thinking_override: create(retry_container, thinking, betas, thinking_override),
            )

    async def _retry_dropping_stale_thinking_blocks(
        self,
        prepared: PreparedMessagesCreate,
        send: Callable[[BetaThinkingConfigParam | Omit, set[str], dict[str, object] | None], Awaitable[_ResponseT]],
        *,
        count_tokens_history: list[ModelMessage] | None = None,
    ) -> _ResponseT:
        """Send a request Anthropic rejected for a stale thinking block again, asking it to drop the block, and warn.

        With `count_tokens_history`, it's a count of that history, which is marked so later counts of it drop the
        block too. The mark comes before the warning, so it stays when warnings are errors.
        """
        result = await send(
            OMIT,
            prepared.betas | {ANTHROPIC_THINKING_BINDING_BETA},
            drop_stale_thinking_blocks(prepared.effective_thinking),
        )
        if count_tokens_history is not None:
            mark_history_to_drop_stale_thinking_blocks_for_count_tokens(count_tokens_history)
        # The warning points at the line that called this method.
        warn_stale_thinking_block_recovery(self.model_name, stacklevel=3)
        return result

    async def _first_attempt(
        self,
        messages: list[ModelMessage],
        model_settings: AnthropicModelSettings,
        model_request_parameters: ModelRequestParameters,
        prepared: PreparedMessagesCreate,
        send: Callable[[Thread | None], Awaitable[BetaMessage | AnthropicEventStream]],
        thread_record: ThreadRecord | None,
    ) -> BetaMessage | AnthropicEventStream:
        """Send the first attempt of a request, in a message thread when it has a `thread_record`.

        In a thread it's a continue request when possible, else a create. A continue request needs the most recent
        response in the history to have been stored in a thread whose fixed fields match this request's. A continue
        request that the API can't serve is replayed as a create request with the full conversation. If the API
        can't find the thread of a replayed response either, it may be unable to store the conversation, so the
        request is sent without a thread. So is a create request that threads don't support, sent again without one.
        Either way the response records it, so the next request with the same fingerprint is sent without a thread
        straight away. The recovery retries in `_messages_create` send no thread, as they change fixed fields, so a
        response is only stamped with the fingerprint of a thread request that succeeded, or of a request sent
        without a thread as above (see `ThreadRecord`).
        """
        if thread_record is None:
            return await send(None)
        params = self._messages_create_params(
            messages,
            model_settings,
            prepared,
            prepared.container,
            prepared.initial_thinking,
            prepared.initial_thinking_override,
        )
        fingerprint = thread_fingerprint(
            params, prepared.initial_betas | {MESSAGE_THREADS_BETA}, self._history_digest_key
        )
        if thread_unsupported(messages, fingerprint):
            thread_record.fingerprint = fingerprint
            return await send(None)
        thread = await self._continue_thread(messages, model_settings, model_request_parameters, fingerprint)
        if (
            thread is not None
            and (response := await self._send_continue(messages, send, thread, thread_record, fingerprint)) is not None
        ):
            return response
        try:
            response = await send(Thread(cache_breakpoints=prepared.cache_breakpoints))
        except (APIStatusError, APIConnectionError) as error:
            failure = status_and_body(error)
            if failure is None or not is_thread_unsupported_error(failure[1]):
                raise
            # The request uses something threads don't support, like context management: send it without one.
            warnings.warn(
                f"Threads don't support this request to {self.model_name!r}, so it's sent without a thread, "
                'and so are later requests in this conversation with the same instructions, tools and other fixed '
                f'fields: {error.message}',
                UserWarning,
                stacklevel=2,
            )
            thread_record.fingerprint = fingerprint
            return await send(None)
        thread_record.fingerprint = fingerprint
        thread_record.history = history_hasher(messages, self._history_digest_key)
        thread_record.replayed = thread is not None
        return response

    async def _send_continue(
        self,
        messages: list[ModelMessage],
        send: Callable[[Thread | None], Awaitable[BetaMessage | AnthropicEventStream]],
        thread: Thread,
        thread_record: ThreadRecord,
        fingerprint: str,
    ) -> BetaMessage | AnthropicEventStream | None:
        """Send the continue request `thread`, or return `None` when the API can't serve it, so the caller replays.

        If the API can't find the thread of a replayed response either, it may be unable to store the conversation,
        so the request is sent without a thread instead, and the response records that (see `_first_attempt`).
        """
        try:
            response = await send(thread)
        except (APIStatusError, APIConnectionError) as error:
            # Like the recoveries in `_messages_create`, this reads a status a retrying transport gave up on too.
            failure = status_and_body(error)
            if failure is None or not is_thread_replay_error(failure[1]):
                raise
            if not thread.continues_replay or thread_error_code(failure[1]) != 'thread_not_found':
                return None
            warnings.warn(
                f"The thread of this conversation with {self.model_name!r} can't be continued right after it was "
                "replayed, so Anthropic may be unable to store it. It's sent without a thread, and so are later "
                'requests in this conversation with the same instructions, tools and other fixed fields.',
                UserWarning,
                stacklevel=3,
            )
            thread_record.fingerprint = fingerprint
            return await send(None)
        thread_record.fingerprint = fingerprint
        thread_record.history = history_hasher(messages, self._history_digest_key)
        return response

    async def _continue_thread(
        self,
        messages: list[ModelMessage],
        model_settings: AnthropicModelSettings,
        model_request_parameters: ModelRequestParameters,
        fingerprint: str,
    ) -> Thread | None:
        """The continue request of a thread, if the history allows one and its new messages can be sent on their own."""
        continuation = thread_continuation(self, messages, fingerprint, self._history_digest_key)
        if continuation is None:
            return None
        previous_message_id, new_messages, continues_replay = continuation
        # This maps the new messages a second time, so a file URL that mapping downloads (a text `DocumentUrl`, or
        # one with `force_download`) is downloaded twice. A slice of `prepared.anthropic_messages` would avoid that
        # once the mapping can say where each history message starts (#13804). `continues_thread` keeps their
        # `SystemPromptPart`s where the full mapping puts them: none of them opens the conversation, so none is
        # hoisted into `system`, which a continue request doesn't send.
        try:
            new_prepared = await self._prepare_messages_create(
                new_messages,
                model_settings,
                model_request_parameters,
                continues_thread=True,
                thread_history=messages[: len(messages) - len(new_messages)],
                record_cache_breakpoints_on_send=True,
            )
        except UserError:
            # The full history mapped, so the new messages need what came before them: a `CachePoint` with nothing
            # before it in them marks the end of the previous response, which a continue request can't send again.
            # A create request with the full history keeps the boundary where it was put.
            return None
        # A continue request leaves out `system` and `tools`, so their breakpoints aren't in it.
        requested, applied = (
            [path for path in paths if not path.startswith(('system[', 'tools['))]
            for paths in new_prepared.cache_breakpoints or ([], [])
        )
        return Thread(
            continuation=(previous_message_id, new_prepared.anthropic_messages),
            cache_breakpoints=(requested, applied) if requested else None,
            continues_replay=continues_replay,
        )

    async def _create_message(
        self,
        client: AsyncAnthropicClient,
        messages: list[ModelMessage],
        model_settings: AnthropicModelSettings,
        prepared: PreparedMessagesCreate,
        stream: bool,
        container_param: BetaContainerParams | str | None,
        thinking: BetaThinkingConfigParam | Omit,
        betas: set[str],
        thinking_override: dict[str, object] | None,
        thread: Thread | None = None,
    ) -> BetaMessage | AnthropicEventStream:
        """Send one attempt of `_messages_create`, with the container, thinking object and thread this attempt uses."""
        max_tokens = prepared.max_tokens
        anthropic_profile = self.profile
        record_cache_breakpoints(prepared.cache_breakpoints if thread is None else thread.cache_breakpoints)
        params, betas = with_thread(
            self._messages_create_params(
                messages, model_settings, prepared, container_param, thinking, thinking_override
            ),
            betas,
            thread,
        )

        async def send(stream: bool) -> BetaMessage | AsyncStream[BetaRawMessageStreamEvent]:
            return await client.beta.messages.create(
                **params,
                betas=sorted(betas) or OMIT,
                stream=stream,
                timeout=to_httpx2_timeout(model_settings.get('timeout', NOT_GIVEN)),
                speed=self._effective_speed(model_settings, anthropic_profile),
                extra_headers=prepared.extra_headers,
            )

        async def open_stream() -> AnthropicEventStream:
            raw_stream = cast(AsyncStream[BetaRawMessageStreamEvent], await send(True))
            event_stream: AnthropicEventStream = _utils.PeekableAsyncStream(raw_stream)
            try:
                # An error that stops the response, like an expired container, arrives as the first event,
                # so peek it here to reach the retries in `_messages_create`.
                await event_stream.peek()
            except BaseException:
                await raw_stream.close()
                raise
            return event_stream

        if stream:
            return await open_stream()
        # The SDK refuses a non-streaming request it expects to take over 10 minutes, but only with its default
        # timeout. A default `max_tokens` above that limit is the model's maximum output, so stream it when a
        # custom timeout is set too, rather than hold one connection open for the whole response.
        if (
            'max_tokens' not in model_settings
            and max_tokens > MAX_NON_STREAMING_TOKENS
            and ('timeout' in model_settings or self.client.timeout != DEFAULT_TIMEOUT)
        ):
            return await open_stream()
        try:
            return cast(BetaMessage, await send(False))
        except ValueError as e:
            if 'Streaming is required' not in str(e):
                raise
            return await open_stream()

    def _messages_create_params(
        self,
        messages: list[ModelMessage],
        model_settings: AnthropicModelSettings,
        prepared: PreparedMessagesCreate,
        container: BetaContainerParams | str | None,
        thinking: BetaThinkingConfigParam | Omit,
        thinking_override: dict[str, object] | None,
    ) -> MessagesCreateArgs:
        return {
            'max_tokens': prepared.max_tokens,
            'system': prepared.system_prompt or OMIT,
            'messages': prepared.anthropic_messages,
            'model': self._model_name,
            'tools': prepared.tools or OMIT,
            'tool_choice': prepared.tool_choice or OMIT,
            'mcp_servers': prepared.mcp_servers or OMIT,
            'output_config': prepared.output_config or OMIT,
            'cache_control': prepared.auto_cache_control or OMIT,
            'thinking': thinking,
            'stop_sequences': prepared.stop_sequences,
            'metadata': model_settings.get('anthropic_metadata', OMIT),
            'context_management': prepared.context_management or OMIT,
            'compaction': prepared.compaction or OMIT,
            'container': container or OMIT,
            'service_tier': resolve_anthropic_service_tier(model_settings),
            'inference_geo': prepared.inference_geo,
            'diagnostics': self._cache_diagnostics(messages, model_settings),
            'extra_body': build_extra_body(
                model_settings, thinking_override, bedrock=isinstance(self.client, AsyncAnthropicBedrock)
            ),
        }

    async def _prepare_messages_create(
        self,
        messages: list[ModelMessage],
        model_settings: AnthropicModelSettings,
        model_request_parameters: ModelRequestParameters,
        *,
        compaction: BetaCompactionConfigParam | None = None,
        continues_thread: bool = False,
        thread_history: Sequence[ModelMessage] = (),
        record_cache_breakpoints_on_send: bool = False,
        count_tokens: bool = False,
    ) -> PreparedMessagesCreate:
        """The `messages.create` parameters of a request.

        With `record_cache_breakpoints_on_send`, the request's cache breakpoints are left for each attempt to record
        as it's sent, rather than recorded here: in a message thread, a continue request leaves some of them out.

        With `count_tokens`, these are the parameters of the `count_tokens` request that counts it, which differ where
        the comments below say.
        """
        model_request_parameters = self._declare_newcomers_left_alone(model_settings, model_request_parameters)
        map_parameters = native_tool_parameters = model_request_parameters
        if count_tokens:
            # Anthropic docs: https://platform.claude.com/docs/en/api/messages/count_tokens
            # The count's `tools` list keeps client-side tools like `MemoryTool`, which contribute real tokens, and
            # the server tools where `anthropic_count_tokens_accepts_server_tools` says the endpoint takes them.
            # Verified 2026-10-27 on the Claude 5.5 models: with tool search, the advisor tool and its replayed
            # history, or any web search, web fetch or code execution version the SDK lists, the count equals the
            # real request's `input_tokens`, though
            # https://platform.claude.com/docs/en/build-with-claude/token-counting says the endpoint rejects every
            # server tool but the advisor. Where the flag is off, server tools are dropped, as the endpoint once
            # rejected them (https://github.com/pydantic/pydantic-ai/issues/5702), which undercounts the prompt by
            # their definitions.
            # TODO: Send `mcp_servers` once the endpoint accepts it. Rechecked 2026-10-27, it rejects the param with
            # a 400: "The mcp_servers parameter is not supported on the count_tokens endpoint".
            counted_native_tools: tuple[type[AbstractNativeTool], ...] = (
                (MemoryTool, ToolSearchTool, WebSearchTool, WebFetchTool, CodeExecutionTool, AdvisorTool)
                if self.profile.get('anthropic_count_tokens_accepts_server_tools', False)
                else (MemoryTool,)
            )
            native_tool_parameters = replace(
                model_request_parameters,
                native_tools=[
                    tool for tool in model_request_parameters.native_tools if isinstance(tool, counted_native_tools)
                ],
            )
            # The rest of the count keeps `ToolSearchTool`, so it describes the request we'd really send, deferred
            # tools and all: `function_tools` keep their `defer_loading` and the tool-search replay still renders
            # the same `tool_reference` wire shape as `/v1/messages`. The endpoint honors the flag rather than
            # ignoring it — one deferred 30-field tool counts 440 tokens with it and 1761 without on
            # `claude-opus-4-8` — so this is the difference between counting the prompt and counting the hidden
            # schemas too.
            # Where the count drops advisor, dropping it here too makes `advisor_active` False so its call/result
            # history blocks are stripped during replay: replaying them without the tool definition would 400.
            # A `CodeExecutionTool`'s files are cleared here, so the count carries none of the `container_upload`
            # blocks that upload them: verified 2026-11-18 on `claude-fable-5-2`, the endpoint rejects one with a
            # 400, "File sources are not supported in the token counting endpoint." (`req_011ChBEaMpfgxJrL826uzmt2`).
            # They're dropped on every client: the others that send them serve the Claude API's endpoints, or, like
            # Bedrock Mantle, aren't verified to accept them. The count leaves out the uploaded files' tokens.
            map_parameters = replace(
                model_request_parameters,
                native_tools=[
                    replace(tool, files=None) if isinstance(tool, CodeExecutionTool) else tool
                    for tool in model_request_parameters.native_tools
                    if not isinstance(tool, AdvisorTool) or isinstance(tool, counted_native_tools)
                ],
            )
        # Native search remains in the stable segment when a reveal lands. Revealed non-corpus deferred
        # entries are then appended in history order; Anthropic excludes them from its cache key.
        messages, effort_request_parameters = self._effort_delta_request(
            messages, model_settings, model_request_parameters
        )
        revealed_tool_order = revealed_deferred_tool_order(messages, map_parameters)
        tools, tool_choice = self._prepare_tools_and_tool_choice(model_settings, map_parameters)
        tools, mcp_servers, native_tool_betas = self._add_native_tools(
            tools,
            native_tool_parameters,
            model_settings,
            code_execution_in_open_turn=open_turn_has_code_execution(messages, self.system),
        )
        declare_deferred_tools_placeholder(
            tools, model_request_parameters, standalone=self.tool_deferral_mode == 'standalone'
        )
        append_revealed_tool_params(tools, revealed_tool_order)
        # Without a server tool, a request whose function tools are all deferred can't be counted either: the endpoint
        # rejects a `tools` list in which every tool is deferred. A count is judged on the request's `tools`, which also
        # hold any server tool the count leaves off. A native tool entry is never deferred, and without one the
        # request's `tools` equal the count's.
        if not count_tokens or not any(
            native_tool_is_a_tools_entry(tool) for tool in model_request_parameters.native_tools
        ):
            validate_wire_tools_not_all_deferred(tools)

        auto_cache_control, resolved_cache_ttl = self._build_automatic_cache_control(model_settings)
        system_prompt, anthropic_messages = await self._map_message(
            messages,
            map_parameters,
            model_settings,
            continues_thread=continues_thread,
            thread_history=thread_history,
        )
        request_scoped_texts = _request_scoped_tail_texts(messages)
        self._apply_per_block_caching_fallback(resolved_cache_ttl, anthropic_messages, request_scoped_texts)
        self._apply_explicit_message_caching(model_settings, anthropic_messages, request_scoped_texts)
        # The API rejects automatic caching when the last block's explicit breakpoint has a different TTL, and
        # ignores it when the TTL is the same, since both mark the same breakpoint. The explicit one wins.
        auto_cache_control = None if last_cacheable_block_has_cache_control(anthropic_messages) else auto_cache_control
        # Only the request records its breakpoints, not a count of it.
        cache_breakpoints = self._limit_cache_points(
            system_prompt,
            anthropic_messages,
            tools,
            automatic_caching=auto_cache_control is not None,
            return_breakpoints=not count_tokens and current_model_request_span() is not None,
        )
        if not record_cache_breakpoints_on_send:
            record_cache_breakpoints(cache_breakpoints)
        raise_earlier_breakpoint_ttls(system_prompt, anthropic_messages, tools, auto_cache_control)
        output_config = self._build_output_config(effort_request_parameters, model_settings)
        anthropic_profile = self.profile
        thinking = self._translate_thinking(model_settings, model_request_parameters)
        effective_thinking = resolve_effective_thinking(model_settings, thinking)
        betas, extra_headers = self._get_betas_and_extra_headers(
            model_settings, anthropic_profile, messages, map_parameters, effective_thinking
        )
        betas.update(native_tool_betas)
        context_management = self._add_compaction_params(messages, betas, model_settings)
        # Only a budget unified `thinking` picked is lowered, and only when Anthropic would reject it and a valid one
        # exists. The new budget leaves the answer the same room the default `max_tokens` does, down to the minimum.
        if (
            anthropic_profile.get('anthropic_fits_thinking_budget_to_max_tokens', False)
            and (explicit_max_tokens := model_settings.get('max_tokens')) is not None
            and not model_settings.get('anthropic_thinking')
            and not isinstance(thinking, Omit)
            and thinking['type'] == 'enabled'
            and _MIN_THINKING_BUDGET < explicit_max_tokens <= thinking['budget_tokens']
            and _INTERLEAVED_THINKING_BETA not in betas
        ):
            thinking = thinking.copy()
            thinking['budget_tokens'] = max(
                _MIN_THINKING_BUDGET, explicit_max_tokens - _MIN_TOKENS_AFTER_THINKING_BUDGET
            )
            effective_thinking = resolve_effective_thinking(model_settings, thinking)
        stop_sequences = model_settings.get('stop_sequences', OMIT)
        if compaction is not None:
            betas.add(ON_DEMAND_COMPACTION_BETA)
            context_management = None
            stop_sequences = OMIT
            tool_choice = settle_tool_choice(tool_choice)
            output_config = settle_output_config(output_config)
        self._validate_task_budget_vs_context_management(model_settings, context_management)
        container, container_from_history = self._get_container(messages, model_settings, tools)
        recovery_messages, compaction_boundary = self._stale_thinking_block_recovery_history(messages)
        initial_thinking, initial_betas, initial_thinking_override, initial_effective_thinking = (
            thinking_with_stale_block_history(
                anthropic_profile,
                recovery_messages,
                thinking,
                effective_thinking,
                betas,
                compaction_boundary=compaction_boundary,
                # A count also keeps dropping blocks after an earlier count of this conversation dropped them.
                include_count_tokens_recovery=count_tokens,
            )
        )
        return PreparedMessagesCreate(
            system_prompt=system_prompt,
            anthropic_messages=anthropic_messages,
            tools=tools,
            tool_choice=tool_choice,
            mcp_servers=mcp_servers,
            output_config=output_config,
            auto_cache_control=auto_cache_control,
            cache_breakpoints=cache_breakpoints if record_cache_breakpoints_on_send else None,
            max_tokens=model_settings.get('max_tokens', default_max_tokens(effective_thinking, anthropic_profile)),
            stop_sequences=stop_sequences,
            effective_thinking=effective_thinking,
            betas=betas,
            extra_headers=extra_headers,
            context_management=context_management,
            compaction=compaction,
            container=container,
            container_from_history=container_from_history,
            initial_thinking=initial_thinking,
            initial_betas=initial_betas,
            initial_thinking_override=initial_thinking_override,
            initial_effective_thinking=initial_effective_thinking,
            # `count_tokens` takes no `inference_geo`, so a count doesn't resolve it or warn that it's ignored.
            inference_geo=OMIT if count_tokens else self._effective_inference_geo(model_settings, anthropic_profile),
        )

    def _durable_unit_messages(
        self, messages: list[ModelMessage], model_settings: ModelSettings | None
    ) -> list[ModelMessage]:
        # A message thread is resolved from, and recorded with a digest of, the whole history.
        merged = cast(AnthropicModelSettings, merge_model_settings(self.settings, model_settings) or {})
        if merged.get('anthropic_previous_message_id') is not None:
            return messages
        return self._trim_plain_history_before_compaction(messages)

    def _stale_thinking_block_recovery_history(
        self, messages: list[ModelMessage]
    ) -> tuple[list[ModelMessage], ModelResponse | None]:
        """The wire-visible history and response whose metadata describes the compacted-away request."""
        trimmed_messages = self._trim_before_compaction(messages)
        if trimmed_messages is messages:
            return messages, None

        # The shared trim may re-insert a standing-prompt request before the boundary response, but it
        # removes every earlier response. `input_transformations` on the boundary response describes
        # the request that produced the compaction block, not the next post-compaction request.
        boundary = next(message for message in trimmed_messages if isinstance(message, ModelResponse))
        return trimmed_messages, boundary

    @staticmethod
    def _add_compaction_params(
        messages: list[ModelMessage],
        betas: set[str],
        model_settings: AnthropicModelSettings,
    ) -> BetaContextManagementConfigParam | None:
        """Add the compaction betas, and default context_management, that the messages' CompactionParts need.

        This ensures CompactionParts can be round-tripped even without AnthropicCompaction active. A part
        without `provider_name` is a summary the application wrote, sent as text, so it turns nothing on.
        A signed block from [`compact_messages`][pydantic_ai.models.anthropic.AnthropicModel.compact_messages]
        needs its own beta, and Anthropic rejects it alongside the threshold compaction edit, so it gets no default.
        """
        compaction_parts = [
            part
            for msg in messages
            if isinstance(msg, ModelResponse)
            for part in msg.parts
            if isinstance(part, CompactionPart) and part.provider_name is not None
        ]
        has_signed_compaction = any(is_signed_compaction(part) for part in compaction_parts)
        if has_signed_compaction:
            betas.add(ON_DEMAND_COMPACTION_BETA)
        has_compaction_parts = any(not is_signed_compaction(part) for part in compaction_parts)
        if has_compaction_parts:
            betas.add('compact-2026-01-12')
        context_management = model_settings.get('anthropic_context_management')
        if has_compaction_parts and not has_signed_compaction and context_management is None:
            context_management = cast(
                BetaContextManagementConfigParam, {'edits': [{'type': _ANTHROPIC_COMPACT_EDIT_TYPE}]}
            )
        return context_management

    @staticmethod
    def _split_betas(header: str) -> set[str]:
        """The betas a comma-separated `anthropic-beta` header value lists."""
        return {stripped_beta for beta in header.split(',') if (stripped_beta := beta.strip())}

    @staticmethod
    def _pop_beta_headers(extra_headers: dict[str, str]) -> set[str]:
        """Remove the `anthropic-beta` header from `extra_headers`, in any spelling, and return the betas it lists.

        The SDK folds header names case-insensitively, so one left in `extra_headers` would replace the header it
        builds from `betas`.
        """
        names = [name for name in extra_headers if name.lower() == 'anthropic-beta']
        return {
            beta
            for name in names
            # A falsy value, such as `None` from an unset environment variable or the SDK's `omit`, names no betas.
            if (header := extra_headers.pop(name))
            for beta in AnthropicModel._split_betas(header)
        }

    def _request_betas(self, model_settings: AnthropicModelSettings) -> set[str]:
        """The betas a request sends regardless of its messages: the client's, `anthropic_betas` and `anthropic-beta`.

        `_get_betas_and_extra_headers` starts from them, so the `max_tokens` cap sees the betas the request sends.
        """
        betas = self._client_default_betas()
        betas.update(str(beta) for beta in model_settings.get('anthropic_betas') or ())
        betas.update(self._pop_beta_headers(dict(model_settings.get('extra_headers', {}))))
        return betas

    def _get_betas_and_extra_headers(
        self,
        model_settings: AnthropicModelSettings,
        anthropic_profile: AnthropicModelProfile,
        messages: list[ModelMessage],
        model_request_parameters: ModelRequestParameters,
        thinking: dict[str, object] | Omit,
    ) -> tuple[set[str], dict[str, str]]:
        """Prepare beta features list and extra headers for API request.

        Starts from `_request_betas`: the client's `default_headers` betas, `anthropic_betas` and a custom
        `anthropic-beta` header from `extra_headers`. Then it auto-attaches the Files API beta when messages contain an
        Anthropic `UploadedFile`, and ensures `User-Agent` is set.
        """
        extra_headers = _with_default_user_agent(model_settings.get('extra_headers', {}))
        # Its betas are already in `_request_betas`; the header is removed so it doesn't replace the one built from them.
        self._pop_beta_headers(extra_headers)

        betas = self._request_betas(model_settings)

        if model_settings.get('anthropic_context_management'):
            betas.add('compact-2026-01-12')
        if self._get_task_budget(model_settings) is not None:
            betas.add(_ANTHROPIC_TASK_BUDGETS_BETA)

        # `thinking.block_binding` is a 400 (`Extra inputs are not permitted`) without its beta,
        # so the beta follows the field rather than the profile flag — a user who sets
        # `block_binding` through `anthropic_thinking` gets it too.
        # Membership, not truthiness: `block_binding: {}` is a valid request meaning "every binding
        # default", and it needs the beta exactly as much as a populated one does.
        if not isinstance(thinking, Omit) and 'block_binding' in thinking:
            betas.add(ANTHROPIC_THINKING_BINDING_BETA)

        if model_settings.get('anthropic_speed') == 'fast' and self._client_supports_fast_speed(anthropic_profile):
            betas.add('fast-mode-2026-02-01')

        betas.update(self._message_betas(model_settings, anthropic_profile, messages, model_request_parameters))
        return betas, extra_headers

    def _client_default_betas(self) -> set[str]:
        """The betas in the client's `default_headers`, which a request's own `anthropic-beta` header replaces.

        The legacy Bedrock API reads betas from the request body alone. `anthropic` 2.23 started moving a Bedrock
        client's `default_headers` betas into the body unless a per-request header replaces them, so on those SDK
        versions we merge them like `AsyncAnthropic`. Earlier SDK versions ignore a Bedrock client's `default_headers`
        betas, so we leave them out there.
        """
        if isinstance(self.client, AsyncAnthropicBedrock) and not _bedrock_moves_default_header_betas():
            return set()
        beta_header = ''
        for name, value in self.client.default_headers.items():
            # The SDK folds header names case-insensitively, the last one winning, and drops one set to `omit`.
            if name.lower() == 'anthropic-beta':
                beta_header = value if isinstance(value, str) else ''
        return self._split_betas(beta_header)

    def _message_betas(
        self,
        model_settings: AnthropicModelSettings,
        anthropic_profile: AnthropicModelProfile,
        messages: list[ModelMessage],
        model_request_parameters: ModelRequestParameters,
    ) -> set[str]:
        """The betas that the parts of `messages` need to render."""
        betas: set[str] = set()
        if self._messages_use_anthropic_uploaded_file(messages):
            betas.add(_ANTHROPIC_FILES_API_BETA)
        if (native_computer := self._sent_native_computer(model_settings, model_request_parameters)) and (
            beta := _computer.COMPUTER_TOOL_BETAS.get(native_computer.version)
        ):
            betas.add(beta)
        # `prepare_messages` converts local search returns into availability deltas before this
        # scan. Native search returns replay under the tool-search beta, so delta parts are the
        # complete trigger set for the mid-conversation-tool-changes beta.
        # Function tools only, to stay co-extensive with the `tool_addition` renderer: output
        # tools are never revealed, so a (forged or replayed) delta naming one renders nothing
        # and must not add the beta either.
        function_tool_defs = {tool_def.name: tool_def for tool_def in model_request_parameters.function_tools}
        declared_tool_defs, _ = self._tool_choice_declarations(model_settings, model_request_parameters)
        if self.tool_addition_mode == 'by_reference' and any(
            name in declared_tool_defs
            and name in function_tool_defs
            and model_request_parameters.visibility_of(name) != 'visible'
            for part in self._request_parts(messages)
            if isinstance(part, ToolAvailabilityDeltaPart)
            for name in part.tools_added
        ):
            betas.add('mid-conversation-tool-changes-2026-07-01')
        # Co-extensive with the renderer in `_map_system_prompt_part`: `clear_at` is a 400 without the beta. A user
        # who can't use the beta opts out by setting the profile flag to `False`, which falls back to
        # leaving finished request-scoped prompts out of the request.
        if anthropic_profile.get('supports_request_scoped_system_prompts', False) and any(
            _is_request_scoped(part) for part in self._request_parts(messages)
        ):
            betas.add(_ANTHROPIC_TURN_SCOPED_SYSTEM_BETA)
        # Co-extensive with the renderer in `_map_message`: the messages here are the ones
        # `_effort_delta_request` left, which hold a mid-conversation change only when it renders.
        if any(
            isinstance(part, ModelSettingsDeltaPart)
            and not part.top_level
            and part.settings.get('thinking') is not None
            for part in self._request_parts(messages)
        ):
            betas.add(_MID_CONVERSATION_EFFORT_BETA)
        return betas

    @staticmethod
    def _request_parts(messages: Sequence[ModelMessage]) -> Iterator[ModelRequestPart]:
        """The parts of each `ModelRequest` in `messages`, in order."""
        for message in messages:
            if isinstance(message, ModelRequest):
                yield from message.parts

    def _messages_use_anthropic_uploaded_file(self, messages: list[ModelMessage]) -> bool:
        """Whether any normalized message contains an Anthropic-hosted `UploadedFile`.

        Used to gate auto-attachment of the `files-api-2025-04-14` beta header.
        Mirrors the per-item `provider_name == self.system` check the request
        mappers (`_map_user_prompt`, `_map_tool_return_part`)
        already perform — so the beta is added exactly when the wire shape
        requires it. `UploadedFile`s for other providers are intentionally
        ignored here; they will raise the existing `UserError` later in the
        request-mapping path, as will Anthropic ones on a client without the Files API.
        """
        if not self.profile.get('anthropic_accepts_file_and_container_ids', True):
            return False
        for part in self._request_parts(messages):
            items: Sequence[object]
            match part:
                case UserPromptPart() if not isinstance(part.content, str):
                    items = part.content
                case ToolReturnPart():
                    items = part.content_items(mode='raw')
                case _:
                    continue
            if any(isinstance(item, UploadedFile) and item.provider_name == self.system for item in items):
                return True
        return False

    def _effective_speed(
        self, model_settings: AnthropicModelSettings, anthropic_profile: AnthropicModelProfile
    ) -> Literal['standard', 'fast'] | Omit:
        """Speed to send to the API, or OMIT when the model or client does not support the `speed` parameter."""
        s = model_settings.get('anthropic_speed')
        if s in ('standard', 'fast') and self._client_supports_fast_speed(anthropic_profile):
            return s
        if s == 'fast':
            warnings.warn(
                f"anthropic_speed='fast' is not supported by {self.model_name} on this client; the setting will be ignored.",
                UserWarning,
                stacklevel=2,
            )
        return OMIT

    def _effective_inference_geo(
        self, model_settings: AnthropicModelSettings, anthropic_profile: AnthropicModelProfile
    ) -> str | Omit:
        """The `inference_geo` to send, or OMIT when it's unset or the client doesn't take it."""
        inference_geo = model_settings.get('anthropic_inference_geo')
        if inference_geo is None:
            return OMIT
        if self._sends_inference_geo(model_settings, anthropic_profile):
            return inference_geo
        warnings.warn(
            f'`anthropic_inference_geo` is not supported on `{type(self.client).__name__}`, where the endpoint decides '
            f'the inference region; the setting {inference_geo!r} will be ignored.',
            UserWarning,
            stacklevel=2,
        )
        return OMIT

    @staticmethod
    def _sends_inference_geo(model_settings: AnthropicModelSettings, anthropic_profile: AnthropicModelProfile) -> bool:
        """Whether the request carries `inference_geo`, so where it ran is reported in `provider_details`."""
        return model_settings.get('anthropic_inference_geo') is not None and anthropic_profile.get(
            'anthropic_supports_inference_geo', False
        )

    def _client_supports_fast_speed(self, anthropic_profile: AnthropicModelProfile) -> bool:
        """Fast mode is only available on the direct Anthropic API (not Bedrock, Vertex, or Foundry)."""
        return anthropic_profile.get('anthropic_supports_fast_speed', False) and not isinstance(
            self.client, _FAST_MODE_UNSUPPORTED_CLIENTS
        )

    def _cache_diagnostics(
        self, messages: list[ModelMessage], model_settings: AnthropicModelSettings
    ) -> BetaDiagnosticsParam | Omit:
        """Build the `diagnostics` request field when `anthropic_cache_diagnostics` is enabled.

        The comparison baseline is the most recent response from this provider. Anthropic rejects an id that
        doesn't start with `msg_` with a 400, so a response from an Anthropic-compatible endpoint that issues other
        ids (OpenRouter's `gen-...`, for example) opts in without a baseline instead.
        """
        if not model_settings.get('anthropic_cache_diagnostics') or isinstance(
            self.client, _CACHE_DIAGNOSTICS_UNSUPPORTED_CLIENTS
        ):
            return OMIT
        previous_message_id: str | None = None
        for message in reversed(messages):
            if isinstance(message, ModelResponse) and self.accepts_server_state(message):
                if (response_id := message.provider_response_id) and response_id.startswith('msg_'):
                    previous_message_id = response_id
                break
        return BetaDiagnosticsParam(previous_message_id=previous_message_id)

    def _get_container(
        self, messages: list[ModelMessage], model_settings: AnthropicModelSettings, tools: list[BetaToolUnionParam]
    ) -> tuple[BetaContainerParams | str | None, bool]:
        """Resolve the `container` request parameter, and whether we resolved it from history.

        The second element is `True` only for an id recovered by the history scan below. That is the
        one container the caller never chose, so it is the only one we may drop and re-resolve when
        the API rejects it. A user-set `anthropic_container` and a `pause_turn` reconnect id are
        both deliberate and stay on the wire even when they fail.

        The Anthropic SDK types `container` as `BetaContainerParams | str`, and the
        live API accepts both forms *except* for one specific shape: a dict carrying
        only `id` and nothing else, which is rejected with
        `container: Input should be a valid string`. `{"skills": [...]}`,
        `{"id": x, "skills": [...]}`, and the raw `"x"` string all work — only
        `{"id": x}` alone is broken server-side.

        So when the user passes that only-broken shape, we transparently unwrap it to
        the string the server wants. Every other shape is passed through untouched so
        the Skills path (`{"skills": ...}` / `{"id": ..., "skills": ...}`) keeps
        working. History-based reuse is always sent as the raw id string since we
        never have skills to attach there.

        An id from history, including a `pause_turn` reconnect id, isn't sent on a request without code execution,
        such as a follow-up with no tools, since the API rejects it there. `extra_body['tools']` replaces `tools` on
        the wire but isn't read: a request that carries it keeps the container.
        """
        match model_settings.get('anthropic_container'):
            case None:
                pass
            case False:
                return None, False
            case container if isinstance(container, dict) and set(container) == {'id'} and (cid := container.get('id')):
                return cid, False
            case container:
                return container, False
        if not self.profile.get('anthropic_accepts_file_and_container_ids', True):
            return None, False
        extra_body = model_settings.get('extra_body')
        if not (is_str_mapping(extra_body) and 'tools' in extra_body) and not provisions_code_execution(tools):
            return None, False
        # On pause_turn continuation, pass just the container ID string to reconnect.
        # Re-passing BetaContainerParams triggers a prefill rejection on some models
        # (e.g. Sonnet 4-6) even though plain string ID works fine.
        if messages and isinstance(messages[-1], ModelResponse) and messages[-1].state == 'suspended':
            return (messages[-1].provider_details or {}).get('container_id'), False

        for m in reversed(messages):
            if (
                isinstance(m, ModelResponse)
                and self.accepts_server_state(m)
                and m.provider_details
                and (cid := m.provider_details.get('container_id'))
            ):
                return cid, True
        return None, False

    async def _messages_count_tokens(
        self,
        messages: list[ModelMessage],
        model_settings: AnthropicModelSettings,
        model_request_parameters: ModelRequestParameters,
    ) -> BetaMessageTokensCount:
        prepared = await self._prepare_messages_create(
            messages, model_settings, model_request_parameters, count_tokens=True
        )
        count = partial(
            self._count_message_tokens,
            with_max_retries_keeping_aws_profile(self.client, model_settings),
            model_settings,
            prepared,
        )
        with map_api_errors(self.model_name, self._provider.model_id_namespace), map_decode_errors(self.model_name):
            try:
                return await count(
                    prepared.initial_thinking, prepared.initial_betas, prepared.initial_thinking_override
                )
            except (APIStatusError, APIConnectionError) as error:
                # As in `_messages_create`, a status a retrying transport gave up on is recovered from too.
                if (response := status_and_body(error)) is None or not is_stale_thinking_block_error(
                    self.profile, prepared.initial_effective_thinking, *response
                ):
                    raise
            return await self._retry_dropping_stale_thinking_blocks(prepared, count, count_tokens_history=messages)

    async def _count_message_tokens(
        self,
        client: AsyncAnthropicClient,
        model_settings: AnthropicModelSettings,
        prepared: PreparedMessagesCreate,
        thinking: BetaThinkingConfigParam | Omit,
        betas: set[str],
        thinking_override: dict[str, object] | None,
    ) -> BetaMessageTokensCount:
        """Send one attempt of `_messages_count_tokens`, with the thinking object and betas this attempt uses."""
        params: CountTokensArgs = {
            'system': prepared.system_prompt or OMIT,
            'messages': prepared.anthropic_messages,
            'model': self._model_name,
            'tools': prepared.tools or OMIT,
            'tool_choice': prepared.tool_choice or OMIT,
            'mcp_servers': prepared.mcp_servers or OMIT,
            'betas': sorted(betas) or OMIT,
            'output_config': prepared.output_config or OMIT,
            'cache_control': prepared.auto_cache_control or OMIT,
            'thinking': thinking,
            'context_management': prepared.context_management or OMIT,
            'timeout': to_httpx2_timeout(model_settings.get('timeout', NOT_GIVEN)),
            'speed': self._effective_speed(model_settings, self.profile),
            'extra_headers': prepared.extra_headers,
            'extra_body': build_extra_body(model_settings, thinking_override)
            if thinking_override is not None
            else model_settings.get('extra_body'),
        }
        if isinstance(client, AsyncAnthropicBedrock):
            return await count_tokens_via_bedrock(client, max_tokens=prepared.max_tokens, **params)
        return await client.beta.messages.count_tokens(**params)

    def _process_response(  # noqa: C901
        self,
        response: BetaMessage,
        model_request_parameters: ModelRequestParameters,
        model_settings: AnthropicModelSettings,
        history_fetched_pages: Sequence[tuple[str, str]] = (),
        *,
        code_execution_in_open_turn: bool = False,
    ) -> ModelResponse:
        """Process a non-streamed response, and prepare a message to return."""
        items: list[ModelResponsePart] = []
        builtin_tool_calls: dict[str, NativeToolCallPart] = {}
        enabled_server_tool_names = self._get_enabled_server_tool_names(
            model_request_parameters, model_settings, code_execution_in_open_turn
        )
        server_tool_result_ids = {
            item.tool_use_id
            for item in response.content
            if isinstance(
                item,
                BetaWebSearchToolResultBlock
                | BetaWebFetchToolResultBlock
                | BetaCodeExecutionToolResultBlock
                | BetaBashCodeExecutionToolResultBlock
                | BetaTextEditorCodeExecutionToolResultBlock
                | BetaToolSearchToolResultBlock
                | BetaAdvisorToolResultBlock,
            )
        }
        fetched_pages = [
            *history_fetched_pages,
            *(
                page
                for item in response.content
                if isinstance(item, BetaWebFetchToolResultBlock) and (page := fetched_page(item))
            ),
        ]
        sent_native_computer = self._sent_native_computer(model_settings, model_request_parameters)
        for item in response.content:
            match item:
                # The SDK builds a block type it doesn't know as a `BetaTextBlock` carrying that type.
                case BetaTextBlock() if item.type != 'text':
                    warnings.warn(
                        f'Handling of this content block type is not yet implemented, so it was skipped. Please report on our GitHub: {item.type!r}',
                        UserWarning,
                    )
                case BetaFallbackBlock():
                    warnings.warn(
                        f'Handling of this content block type is not yet implemented, so it was skipped. Please report on our GitHub: {item.type!r}',
                        UserWarning,
                    )
                case BetaTextBlock():
                    items.append(self._map_text_block(item, fetched_pages))
                case BetaServerToolUseBlock():
                    if item.name not in enabled_server_tool_names and item.id not in server_tool_result_ids:
                        continue
                    call_part = map_server_tool_use_block(item, self.system)
                    builtin_tool_calls[call_part.tool_call_id] = call_part
                    items.append(call_part)
                case BetaWebSearchToolResultBlock():
                    items.append(map_web_search_tool_result_block(item, self.system))
                case BetaToolSearchToolResultBlock():
                    items.append(map_tool_search_tool_result_block(item, self.system))
                case BetaCodeExecutionToolResultBlock():
                    items.append(map_code_execution_tool_result_block(item, self.system))
                case BetaBashCodeExecutionToolResultBlock():
                    items.append(map_bash_code_execution_tool_result_block(item, self.system))
                case BetaTextEditorCodeExecutionToolResultBlock():
                    items.append(map_text_editor_code_execution_tool_result_block(item, self.system))
                case BetaWebFetchToolResultBlock():
                    items.append(map_web_fetch_tool_result_block(item, self.system))
                case BetaAdvisorToolResultBlock():
                    items.append(map_advisor_tool_result_block(item, self.system))
                case BetaRedactedThinkingBlock():
                    items.append(
                        ThinkingPart(id='redacted_thinking', content='', signature=item.data, provider_name=self.system)
                    )
                case BetaThinkingBlock():
                    items.append(
                        ThinkingPart(content=item.thinking, signature=item.signature, provider_name=self.system)
                    )
                case BetaMCPToolUseBlock():
                    call_part = map_mcp_server_use_block(item, self.system)
                    builtin_tool_calls[call_part.tool_call_id] = call_part
                    items.append(call_part)
                case BetaMCPToolResultBlock():
                    items.append(
                        map_mcp_server_result_block(item, builtin_tool_calls.get(item.tool_use_id), self.system)
                    )
                case BetaCompactionBlock():
                    items.append(
                        CompactionPart(
                            content=item.content,
                            encrypted_content=item.encrypted_content,
                            provider_name=self.system,
                            provider_details=compaction_provider_details(item.signature),
                        )
                    )
                case _:
                    assert isinstance(item, BetaToolUseBlock), f'unexpected item type {type(item)}'
                    if sent_native_computer and sent_native_computer.is_computer_call(item):
                        block = _computer.ComputerBlock(id=item.id, name=item.name, input=item.input)
                        items.append(sent_native_computer.map_computer_call(block, self.system))
                        continue
                    items.append(
                        ToolCallPart(
                            tool_name=item.name,
                            args=cast(dict[str, Any], item.input),
                            tool_call_id=item.id,
                        )
                    )

        raw_finish_reason = response.stop_reason
        finish_reason = FINISH_REASON_MAP.get(raw_finish_reason) if raw_finish_reason else None
        model_response = ModelResponse(
            parts=discard_schema_enforcement_failed_parts(items, raw_finish_reason),
            usage=map_usage(response, self._provider.name, self._provider.base_url, self._model_name),
            model_name=response.model,
            provider_response_id=response.id,
            provider_name=self._provider.name,
            provider_url=self._provider.base_url,
            canonical_system=self._canonical_system_stamp,
            finish_reason=finish_reason,
            state='suspended' if response.stop_reason == 'pause_turn' else 'complete',
            provider_details=report_inference_geo(
                response_provider_details(response),
                response.usage.inference_geo,
                report=self._sends_inference_geo(model_settings, self.profile),
            ),
        )
        if (context_input_tokens := last_pass_input_tokens(response.usage)) is not None:
            mark_context_input_tokens(model_response, context_input_tokens)
        return model_response

    def _map_text_block(self, item: BetaTextBlock, fetched_pages: Sequence[tuple[str, str]]) -> TextPart:
        if citations := map_citations(item.citations or [], item.text, fetched_pages):
            return TextPart(
                content=item.text,
                provider_name=self.system,
                provider_details=citations_provider_details(item.citations or []),
                citations=citations,
            )
        return TextPart(content=item.text)

    def _get_enabled_server_tool_names(
        self,
        model_request_parameters: ModelRequestParameters,
        model_settings: AnthropicModelSettings,
        code_execution_in_open_turn: bool,
    ) -> frozenset[str]:
        """Wire names that may legitimately appear in a `server_tool_use` block for this request.

        Derived from the same `_add_native_tools` call that builds the request payload, so the
        filter can't drift from what is actually sent to the API.
        """
        native_tools, _, _ = self._add_native_tools(
            [], model_request_parameters, model_settings, code_execution_in_open_turn=code_execution_in_open_turn
        )
        # `BetaMCPToolsetParam` is the only union member without a `name`, and `_add_native_tools`
        # never emits it into `tools` (MCP servers are returned separately).
        enabled_server_tool_names = {tool['name'] for tool in native_tools if 'name' in tool}  # pragma: no branch
        # The native memory tool is client-executed and surfaces as a regular `tool_use` block.
        enabled_server_tool_names.discard('memory')

        if provisions_code_execution(native_tools):
            enabled_server_tool_names.update({'code_execution', 'bash_code_execution', 'text_editor_code_execution'})
        return frozenset(enabled_server_tool_names)

    async def _process_streamed_response(
        self,
        response: AnthropicEventStream,
        model_request_parameters: ModelRequestParameters,
        model_settings: AnthropicModelSettings,
        history_fetched_pages: Sequence[tuple[str, str]] = (),
        *,
        code_execution_in_open_turn: bool = False,
        thread_record: ThreadRecord | None = None,
    ) -> AnthropicStreamedResponse:
        first_chunk = await response.peek()
        if isinstance(first_chunk, _utils.Unset):
            raise ModelEmptyResponseError(self.model_name, 'Streamed response ended without content or tool calls')

        assert isinstance(first_chunk, BetaRawMessageStartEvent)

        # On Bedrock the SDK drops SSE event types, so a leading Bedrock-only chunk
        # (e.g. `amazon-bedrock-invocationMetrics`) is non-validating `construct_type`d
        # into `BetaRawMessageStartEvent(message=None)`. Fall back to the configured model
        # name rather than dereference `first_chunk.message.model` (https://github.com/pydantic/pydantic-ai/issues/5774). The
        # iterator below skips these `message=None` events.
        model_name = first_chunk.message.model if first_chunk.message is not None else self.model_name  # pyright: ignore[reportUnnecessaryComparison]

        streamed_response = AnthropicStreamedResponse(
            model_request_parameters=model_request_parameters,
            _model_name=model_name,
            _response=response,
            _provider_name=self._provider.name,
            _model_id_namespace=self._provider.model_id_namespace,
            _provider_url=self._provider.base_url,
            _enabled_server_tool_names=self._get_enabled_server_tool_names(
                model_request_parameters, model_settings, code_execution_in_open_turn
            ),
            _history_fetched_pages=history_fetched_pages,
            _native_computer=self._sent_native_computer(model_settings, model_request_parameters),
            _report_inference_geo=self._sends_inference_geo(model_settings, self.profile),
            _thread_record=thread_record,
        )
        streamed_response.canonical_system = self._canonical_system_stamp
        return streamed_response

    def _get_code_execution_tool_version(
        self, model_settings: AnthropicModelSettings
    ) -> AnthropicCodeExecutionToolVersion:
        version = model_settings.get('anthropic_code_execution_tool_version', 'auto')
        profile = self.profile
        if version == 'auto':
            return profile.get('anthropic_default_code_execution_tool_version', '20250825')
        if version not in profile.get('anthropic_supported_code_execution_tool_versions', ('20250825',)):
            supported_versions = ', '.join(
                f'{supported_version!r}'
                for supported_version in profile.get('anthropic_supported_code_execution_tool_versions', ('20250825',))
            )
            raise UserError(
                f'`anthropic_code_execution_tool_version={version!r}` is not supported by model '
                f'{self.model_name!r}. Supported versions are: {supported_versions}.'
            )
        return version

    def _resolve_tool_search_strategy(self, strategy: Literal['bm25', 'regex'] | None) -> Literal['bm25', 'regex']:
        """Resolve which native tool-search variant to send.

        An explicit strategy is sent as given. An unset one resolves to `bm25`, except on the legacy
        Bedrock InvokeModel API, where it resolves to `regex`.
        """
        if strategy is None and isinstance(self.client, _REGEX_DEFAULT_TOOL_SEARCH_CLIENTS):
            return 'regex'
        return strategy or 'bm25'

    @staticmethod
    def _map_web_search_tool(
        tool: WebSearchTool, supports_dynamic_filtering: bool, code_execution_may_call: bool
    ) -> BetaWebSearchTool20260318Param | BetaWebSearchTool20260209Param | BetaWebSearchTool20250305Param:
        user_location = BetaUserLocationParam(type='approximate', **tool.user_location) if tool.user_location else None
        settings = (tool.provider_settings or {}).get('anthropic', {})
        # `response_inclusion` only changes results consumed by code execution, so it selects the newer version only
        # when code execution may call the tool.
        if 'response_inclusion' in settings and code_execution_may_call:
            web_search_tool = BetaWebSearchTool20260318Param(
                name='web_search',
                type='web_search_20260318',
                max_uses=tool.max_uses,
                allowed_domains=tool.allowed_domains,
                blocked_domains=tool.blocked_domains,
                user_location=user_location,
                response_inclusion=settings['response_inclusion'],
            )
            if not supports_dynamic_filtering:
                web_search_tool['allowed_callers'] = ['direct']
            return web_search_tool
        if supports_dynamic_filtering:
            return BetaWebSearchTool20260209Param(
                name='web_search',
                type='web_search_20260209',
                max_uses=tool.max_uses,
                allowed_domains=tool.allowed_domains,
                blocked_domains=tool.blocked_domains,
                user_location=user_location,
            )
        return BetaWebSearchTool20250305Param(
            name='web_search',
            type='web_search_20250305',
            max_uses=tool.max_uses,
            allowed_domains=tool.allowed_domains,
            blocked_domains=tool.blocked_domains,
            user_location=user_location,
        )

    @staticmethod
    def _map_web_fetch_tool(
        tool: WebFetchTool, supports_dynamic_filtering: bool, code_execution_may_call: bool, include_citations: bool
    ) -> tuple[
        BetaWebFetchTool20260318Param | BetaWebFetchTool20260209Param | BetaWebFetchTool20250910Param,
        str | None,
    ]:
        settings = (tool.provider_settings or {}).get('anthropic', {})
        enable_citations = settings.get('enable_citations', tool.enable_citations) or include_citations
        citations = BetaCitationsConfigParamParam(enabled=True) if enable_citations else None
        max_content_tokens = settings.get('max_content_tokens', tool.max_content_tokens)
        # `use_cache` affects every call, but `response_inclusion` only matters when code execution may call the tool.
        if 'use_cache' in settings or ('response_inclusion' in settings and code_execution_may_call):
            web_fetch_tool = BetaWebFetchTool20260318Param(
                name='web_fetch',
                type='web_fetch_20260318',
                max_uses=tool.max_uses,
                allowed_domains=tool.allowed_domains,
                blocked_domains=tool.blocked_domains,
                citations=citations,
                max_content_tokens=max_content_tokens,
            )
            if 'use_cache' in settings:
                web_fetch_tool['use_cache'] = settings['use_cache']
            if 'response_inclusion' in settings:
                web_fetch_tool['response_inclusion'] = settings['response_inclusion']
            if not supports_dynamic_filtering:
                web_fetch_tool['allowed_callers'] = ['direct']
            return web_fetch_tool, None
        if supports_dynamic_filtering:
            return (
                BetaWebFetchTool20260209Param(
                    name='web_fetch',
                    type='web_fetch_20260209',
                    max_uses=tool.max_uses,
                    allowed_domains=tool.allowed_domains,
                    blocked_domains=tool.blocked_domains,
                    citations=citations,
                    max_content_tokens=max_content_tokens,
                ),
                None,
            )
        return (
            BetaWebFetchTool20250910Param(
                name='web_fetch',
                type='web_fetch_20250910',
                max_uses=tool.max_uses,
                allowed_domains=tool.allowed_domains,
                blocked_domains=tool.blocked_domains,
                citations=citations,
                max_content_tokens=max_content_tokens,
            ),
            'web-fetch-2025-09-10',
        )

    def _add_native_tools(
        self,
        tools: list[BetaToolUnionParam],
        model_request_parameters: ModelRequestParameters,
        model_settings: AnthropicModelSettings,
        *,
        code_execution_in_open_turn: bool = False,
    ) -> tuple[list[BetaToolUnionParam], list[BetaRequestMCPServerURLDefinitionParam], set[str]]:
        beta_features: set[str] = set()
        mcp_servers: list[BetaRequestMCPServerURLDefinitionParam] = []
        supports_dynamic_filtering = self.profile.get('anthropic_supports_dynamic_filtering', False)
        code_execution_may_call = code_execution_may_call_web_tools(supports_dynamic_filtering, model_settings)

        for tool in model_request_parameters.native_tools:
            match tool:
                case WebSearchTool():
                    tools.append(self._map_web_search_tool(tool, supports_dynamic_filtering, code_execution_may_call))
                case CodeExecutionTool():
                    tool_version = self._get_code_execution_tool_version(model_settings)
                    tools.append(map_code_execution_tool(tool_version))
                    # Cross-provider files are dropped silently here, not raised via
                    # `_validate_uploaded_file_provider`; intentional per https://github.com/pydantic/pydantic-ai/issues/4338 (ignore over raise).
                    if self._container_upload_file_ids(tool):
                        beta_features.add('files-api-2025-04-14')
                case WebFetchTool():
                    web_fetch_tool, beta_feature = self._map_web_fetch_tool(
                        tool,
                        supports_dynamic_filtering,
                        code_execution_may_call,
                        citations_included(model_settings, model_request_parameters),
                    )
                    tools.append(web_fetch_tool)
                    if beta_feature is not None:
                        beta_features.add(beta_feature)
                case MemoryTool():
                    tools = with_native_memory_tool(tools, model_request_parameters.declared_function_tools)
                    beta_features.add('context-management-2025-06-27')
                case ToolSearchTool():
                    # Custom-callable strategies go through the regular `search_tools` function tool
                    # (which is already in `function_tools`), so no server-side builtin is emitted.
                    if tool.strategy != 'custom':
                        tools.append(self._map_tool_search_tool(tool.strategy))
                    # No `beta_features.add(...)`: tool search is GA on Sonnet/Opus/Haiku 4.5+ and the
                    # provisional `tool-search-tool-2025-11-19` beta header is rejected by the API.
                case AdvisorTool():
                    tools.append(map_advisor_tool(tool))
                    beta_features.add('advisor-tool-2026-03-01')
                case MCPServerTool() if tool.url:
                    mcp_servers.append(map_mcp_server_tool(tool))
                    beta_features.add('mcp-client-2025-04-04')
                case ComputerTool():
                    pass  # sent with the function tools, in place of the `computer` tool
                case _:  # pragma: no cover
                    raise UserError(
                        f'`{tool.__class__.__name__}` is not supported by `AnthropicModel`. If it should be, please file an issue.'
                    )

        self._set_web_tool_callers(tools, model_request_parameters, model_settings, code_execution_in_open_turn)
        return tools, mcp_servers, beta_features

    def _map_tool_search_tool(self, strategy: Literal['bm25', 'regex'] | None) -> BetaToolUnionParam:
        if self._resolve_tool_search_strategy(strategy) == 'regex':
            return BetaToolSearchToolRegex20251119Param(
                type='tool_search_tool_regex_20251119',
                name='tool_search_tool_regex',
            )
        return BetaToolSearchToolBm25_20251119Param(
            type='tool_search_tool_bm25_20251119',
            name='tool_search_tool_bm25',
        )

    def _set_web_tool_callers(
        self,
        tools: list[BetaToolUnionParam],
        model_request_parameters: ModelRequestParameters,
        model_settings: AnthropicModelSettings,
        code_execution_in_open_turn: bool,
    ) -> None:
        """Set `allowed_callers` on the mapped web tools from `anthropic_web_tools_allowed_callers` or citations."""
        # `extra_body['tools']` replaces these tools on the wire, so neither the setting nor citations change their
        # callers. That keeps `_get_enabled_server_tool_names`, which rebuilds the tools through `_add_native_tools`,
        # filtering as if both were unset.
        extra_body = model_settings.get('extra_body')
        if is_str_mapping(extra_body) and 'tools' in extra_body:
            return
        if (allowed_callers := model_settings.get('anthropic_web_tools_allowed_callers')) is not None:
            for web_tool in tools:
                match web_tool:
                    case {
                        'type': 'web_search_20250305'
                        | 'web_search_20260209'
                        | 'web_search_20260318'
                        | 'web_fetch_20250910'
                        | 'web_fetch_20260209'
                        | 'web_fetch_20260318'
                    }:
                        web_tool['allowed_callers'] = allowed_callers
                    case _:
                        pass
        # A container set by the user is only accepted on a request with code execution.
        elif self.profile.get('anthropic_calls_cited_web_tools_directly', False) and not model_settings.get(
            'anthropic_container'
        ):
            route_cited_web_tools_direct(
                tools, citations_included(model_settings, model_request_parameters), code_execution_in_open_turn
            )

    def _tool_choice_declarations(
        self,
        model_settings: AnthropicModelSettings,
        model_request_parameters: ModelRequestParameters,
    ) -> tuple[dict[str, ToolDefinition], BetaToolChoiceParam]:
        """The tool definitions to declare, after any `tool_choice` restriction, and the API `tool_choice` value."""
        tool_defs = model_request_parameters.declared_tool_defs
        resolved_tool_choice = resolve_tool_choice(model_settings, model_request_parameters)
        native_computer = self._requested_native_computer(model_request_parameters)
        tool_choice: BetaToolChoiceParam
        match resolved_tool_choice:
            case 'auto':
                tool_choice = {'type': 'auto'}
            case 'none':
                tool_choice = {'type': 'none'}
            case 'required':
                supports = request_allows_tool_forcing(
                    self.model_name, self.profile, model_settings, model_request_parameters
                )
                tool_choice = {'type': 'any'} if supports else {'type': 'auto'}
            case (tool_choice_mode, tool_names):
                supports = request_allows_tool_forcing(
                    self.model_name, self.profile, model_settings, model_request_parameters
                )
                if (
                    tool_choice_mode == 'required'
                    and len(tool_names) == 1
                    and supports
                    and (forced_name := _forced_tool_name(next(iter(tool_names)), native_computer))
                ):
                    tool_choice = {'type': 'tool', 'name': forced_name}
                else:
                    # Breaks caching, but Anthropic doesn't support limiting tools via API arg. A single required
                    # tool lands here when forcing isn't supported (extended thinking, or a model that rejects it
                    # outright) or when it is the computer toolset, which has no name to force: the filter is what
                    # keeps the model to that tool, since `auto` alone wouldn't.
                    tool_defs = {k: v for k, v in tool_defs.items() if k in tool_names}
                    tool_choice = {'type': 'auto'} if tool_choice_mode == 'auto' or not supports else {'type': 'any'}
            case _:
                assert_never(resolved_tool_choice)
        return tool_defs, tool_choice

    def _declare_newcomers_left_alone(
        self, model_settings: AnthropicModelSettings, model_request_parameters: ModelRequestParameters
    ) -> ModelRequestParameters:
        """Declare mid-run newcomers plainly when `tool_choice` leaves no other plainly declared tool.

        Resolution keeps a newcomer deferred while another tool is plainly declared, but a `tool_choice`
        restriction can filter that tool out of the request, leaving only deferred declarations, which
        Anthropic rejects. Applied before the tools and messages are mapped, so the newcomer's reveal
        blocks are dropped along with its `defer_loading` flag.
        """
        tool_defs, _ = self._tool_choice_declarations(model_settings, model_request_parameters)
        return _declare_lone_newcomers(
            model_request_parameters,
            tool_defs.keys(),
            wire_native_tools=[
                tool for tool in model_request_parameters.native_tools if native_tool_is_a_tools_entry(tool)
            ],
        )

    def _prepare_tools_and_tool_choice(
        self,
        model_settings: AnthropicModelSettings,
        model_request_parameters: ModelRequestParameters,
    ) -> tuple[list[BetaToolUnionParam], BetaToolChoiceParam | None]:
        """Determine which tools to send and the API tool_choice value.

        Returns:
            A tuple of (filtered_tools, tool_choice).
        """
        tool_defs, tool_choice = self._tool_choice_declarations(model_settings, model_request_parameters)
        if not tool_defs:
            return [], None

        # `'deferred'` visibility means "withhold this tool's schema", which
        # `prepare_request` only leaves set on models that can unhide it again — so the flag goes on
        # the wire as it stands, with no second opinion from here. Anthropic unhides through a
        # `tool_reference` block, from a `tool_addition` or a tool-search result, and the tool keeps
        # the flag afterwards so an advertised entry never graduates into the cache-keyed segment.
        native_computer = self._requested_native_computer(model_request_parameters)
        # Anthropic's computer use tool replaces the `computer` tool and goes last, so the cache breakpoint below is
        # set on it.
        tools: list[BetaToolUnionParam] = [
            self._map_tool_definition(t, model_settings, visibility=model_request_parameters.visibility_of(t.name))
            for t in tool_defs.values()
            if native_computer is None or t.name != native_computer.name
        ]
        tools.extend(_computer_tool_params(native_computer, tool_defs))

        # Add cache_control to the last non-deferred tool if enabled. Anthropic rejects
        # `cache_control` on tools with `defer_loading=True` (`Tools with defer_loading
        # cannot use prompt caching`); they're hidden from the model until tool search
        # discovers them, so they aren't part of the cacheable prompt prefix anyway.
        if cache_tool_defs := model_settings.get('anthropic_cache_tool_definitions'):
            ttl: Literal['5m', '1h'] = '5m' if cache_tool_defs is True else cache_tool_defs
            for tool in reversed(tools):
                if tool.get('defer_loading') is not True:
                    tool['cache_control'] = self._build_cache_control(ttl)
                    break

        if 'parallel_tool_calls' in model_settings and tool_choice['type'] != 'none':
            tool_choice['disable_parallel_tool_use'] = not model_settings['parallel_tool_calls']

        return tools, tool_choice

    async def _map_message(
        self,
        messages: list[ModelMessage],
        model_request_parameters: ModelRequestParameters,
        model_settings: AnthropicModelSettings,
        *,
        continues_thread: bool = False,
        thread_history: Sequence[ModelMessage] = (),
    ) -> tuple[str | list[BetaTextBlockParam], list[BetaMessageParam]]:
        """Map `messages` to the request's `system` and `messages` parameters.

        With `continues_thread`, `messages` are the new messages of a thread continue request, which follow the
        thread's history, so their first request doesn't open the conversation and its system prompts aren't
        hoisted into the top-level `system`. The computer toolset calls in `thread_history` are read so that their
        results in `messages` name the toolset.
        """
        messages = self._trim_before_compaction(messages)
        # `Model.prepare_messages` fits the IDs and drops the reasoning first, and these passes then change nothing.
        # A request it didn't prepare, like the continuation of a suspended response or a direct `Model.request`, is
        # fitted here.
        messages = self._without_carried_thinking(_fit_tool_call_ids(messages, self.profile))
        declared_tools = self._tool_choice_declarations(model_settings, model_request_parameters)[0]
        sent_native_computer = self._sent_native_computer(model_settings, model_request_parameters)
        map_context = _MapMessagesContext(
            model_request_parameters=model_request_parameters,
            include_citations=citations_included(model_settings, model_request_parameters),
            # Whenever this request withholds a tool's schema, render any local-shape `search_tools`
            # history exchanges as Anthropic's "client-side" tool-search wire — `tool_use` paired with a
            # `tool_result` whose `content` is a `tool_reference` array. That block is the reveal: it
            # unlocks the withheld schemas server-side without forcing the model to re-search, and works
            # regardless of the current request's strategy (default native, named native, or custom
            # callable), covering the no-history single-turn custom callable case too (where the local
            # `search_tools` exchange is created on this turn).
            #
            # Reading the deferred tools rather than the presence of a `ToolSearchTool` is deliberate:
            # tool search is one thing that can trigger a reveal, not what makes a reveal legal. A run
            # whose deferred tools are all capability-gated sends no search tool at all and still needs
            # this, and Anthropic agrees — a `tool_reference` result with no tool-search tool in the
            # request returns 200 and the model calls the revealed tool (verified live on
            # `claude-sonnet-5` and `claude-opus-4-8`).
            # A `None` visibility means unresolved parameters from a direct `Model` call (every
            # production path resolves via `prepare_request` first); the authored flag is the stand-in.
            deferred_tools_active=any(
                model_request_parameters.visibility_of(t.name) == 'deferred'
                for t in model_request_parameters.function_tools
            ),
            # The API 400s if advisor blocks appear in history without the advisor tool in the current
            # request, so when it's absent we strip advisor call/result blocks during replay (per
            # Anthropic's docs). When present, blocks — including a dangling pause_turn call — round-trip
            # verbatim (no pairing logic needed).
            advisor_active=any(isinstance(t, AdvisorTool) for t in model_request_parameters.native_tools),
            bm25_requested=any(
                isinstance(t, ToolSearchTool) and t.strategy == 'bm25' for t in model_request_parameters.native_tools
            ),
            # Filter `tool_reference` entries during replay against the tools the current turn
            # will actually send: Anthropic rejects references to tools not in the wire `tools`
            # list (e.g. an MCP that failed to register this turn). The previously-discovered
            # name still lives in history; it just isn't worth replaying as a tool reference.
            #
            # `tool_defs` rather than `function_tools` so this matches what `_prepare_tools_and_tool_choice`
            # actually sends, which includes output tools. Nothing generates a reveal naming an output tool
            # today — the framework's only generator reads `function_tools`, and the UI adapters round-trip
            # names from it — so this changes no current behavior. It keeps the filter honest against the
            # wire regardless, rather than silently dropping a block whenever the two sets diverge.
            # Read after the `tool_choice` restriction, which leaves tools out of the request: a reveal naming
            # one of those would be just as unknown as one naming a tool that's gone.
            # The API refuses a `tool_addition` that names a toolset entry, which a loaded deferred `ComputerUse`
            # leaves in the history, so the computer use tool is left out.
            declared_tool_names=set(declared_tools) - ({sent_native_computer.name} if sent_native_computer else set()),
            tool_defs_by_name={tool.name: tool for tool in model_request_parameters.function_tools},
            sent_native_computer=sent_native_computer,
        )
        self._register_thread_computer_calls(thread_history, map_context)
        leading_request = None if continues_thread else next((m for m in messages if isinstance(m, ModelRequest)), None)
        for m in messages:
            if isinstance(m, ModelRequest):
                standing_prompt_count = _standing_system_prompt_count(m) if m is leading_request else 0
                await self._map_model_request(m, standing_prompt_count, map_context)
            elif isinstance(m, ModelResponse):
                self._map_model_response(m, map_context)
            else:
                assert_never(m)
        anthropic_messages = map_context.anthropic_messages

        drop_unpaired_native_tool_calls(anthropic_messages)
        place_system_messages_before_generation(anthropic_messages)
        anchor_system_messages(anthropic_messages)
        self._add_container_uploads(anthropic_messages, model_request_parameters)
        # After the container uploads, which skip turns of only tool results, so the block doesn't move them.
        if self.profile.get('anthropic_distrusts_system_after_tool_result', False):
            end_tool_results_before_system_messages(anthropic_messages)
        check_citations_tool_choice(
            model_settings, model_request_parameters, anthropic_messages, map_context.include_citations
        )
        system_prompt = self._build_system_prompt(
            map_context.system_prompt_parts, messages, model_request_parameters, model_settings
        )
        return system_prompt, anthropic_messages

    def _container_upload_file_ids(self, tool: CodeExecutionTool) -> list[str]:
        """The IDs of the Anthropic-hosted files to upload to the code execution container, where the API has one."""
        if not tool.files or not self.profile.get('anthropic_accepts_file_and_container_ids', True):
            return []
        return [file.file_id for file in tool.files if file.provider_name == self.system]

    def _validate_uploaded_file_provider(self, item: UploadedFile) -> None:
        super()._validate_uploaded_file_provider(item)
        if not self.profile.get('anthropic_accepts_file_and_container_ids', True):
            raise UserError(
                f'`UploadedFile` {item.file_id!r} is an Anthropic Files API file, which '
                f'`{type(self.client).__name__}` does not support. Send the file content instead.'
            )

    def _add_container_uploads(
        self, anthropic_messages: list[BetaMessageParam], model_request_parameters: ModelRequestParameters
    ) -> None:
        """Add each Anthropic-hosted `CodeExecutionTool` file to every user message that can carry a `container_upload`."""
        # Cross-provider files are dropped silently here, not raised via
        # `_validate_uploaded_file_provider`; intentional per https://github.com/pydantic/pydantic-ai/issues/4338 (ignore over raise).
        pending_container_uploads = [
            file_id
            for tool in model_request_parameters.native_tools
            if isinstance(tool, CodeExecutionTool)
            for file_id in self._container_upload_file_ids(tool)
        ]
        if not pending_container_uploads:
            return
        for message in anthropic_messages:
            if message['role'] == 'user':
                existing = message['content']
                assert isinstance(existing, list)
                if is_tool_result_only(existing):
                    continue
                extra: list[BetaContainerUploadBlockParam] = [
                    {'type': 'container_upload', 'file_id': file_id} for file_id in pending_container_uploads
                ]
                message['content'] = [*existing, *extra]

    def _build_system_prompt(
        self,
        system_prompt_parts: list[str],
        messages: list[ModelMessage],
        model_request_parameters: ModelRequestParameters,
        model_settings: AnthropicModelSettings,
    ) -> str | list[BetaTextBlockParam]:
        """The top-level `system` parameter: the hoisted system prompt, then one block per instruction part."""
        instruction_parts = self._get_instruction_parts(messages, model_request_parameters) or []
        system_prompt = '\n\n'.join(system_prompt_parts)
        cache_instructions = model_settings.get('anthropic_cache_instructions')
        if not instruction_parts and not (system_prompt and cache_instructions):
            return system_prompt

        # Each instruction part becomes a separate text block after the system prompt's.
        leading_texts = [system_prompt] if system_prompt else []
        system_prompt_blocks = [
            BetaTextBlockParam(type='text', text=text)
            for text in [*leading_texts, *(part.content for part in instruction_parts)]
        ]
        if cache_instructions:
            ttl: Literal['5m', '1h'] = '5m' if cache_instructions is True else cache_instructions
            # After the literal instructions (or the system prompt when there are none), and after the append
            # blocks; see `instruction_cache_boundaries`. `_limit_cache_points` drops the second first.
            static_parts, stable_parts = instruction_cache_boundaries(instruction_parts)
            static_count = len(leading_texts) + static_parts
            if static_count:
                system_prompt_blocks[static_count - 1]['cache_control'] = self._build_cache_control(ttl)
            stable_count = len(leading_texts) + stable_parts
            if stable_count > static_count:
                system_prompt_blocks[stable_count - 1]['cache_control'] = self._build_cache_control(ttl)
        return system_prompt_blocks

    async def _map_model_request(
        self, message: ModelRequest, standing_prompt_count: int, map_context: _MapMessagesContext
    ) -> None:
        """Append a `ModelRequest`'s user turn, then its `system` entries, to `map_context.anthropic_messages`."""
        request_context = _MapModelRequestContext()
        for part_index, request_part in enumerate(_sendable_request_parts(message.parts)):
            if isinstance(request_part, SystemPromptPart):
                self._map_system_prompt_part(
                    request_part, part_index < standing_prompt_count, request_context, map_context
                )
            elif isinstance(request_part, UserPromptPart):
                await self._map_user_prompt_part(request_part, request_context, map_context)
            elif isinstance(request_part, (InstructionBaselinePart, InstructionDeltaPart)):
                raise _unprojected_instruction_delta_error()
            elif isinstance(request_part, ModelSettingsDeltaPart):
                # Only the mid-conversation changes render: a window's opening effort went out as the request-level
                # `output_config.effort`. `_effort_delta_request` has already removed every part when this request
                # sends the current effort at request level instead.
                if not request_part.top_level and (effort := request_part.settings.get('thinking')) is not None:
                    request_context.effort_change = resolve_anthropic_effort(
                        effort,
                        supports_xhigh=self.profile.get('anthropic_supports_xhigh_effort', False),
                        supports_max=self.profile.get('anthropic_supports_max_effort', True),
                    )
            elif isinstance(request_part, ToolAvailabilityDeltaPart):
                self._map_tool_availability_delta_part(
                    request_part, request_context.tool_availability_blocks, map_context
                )
            elif isinstance(request_part, ToolReturnPart):
                request_context.user_content_params.append(await self._map_tool_result(request_part, map_context))
            elif isinstance(request_part, SpeechPart):
                # Unconverted realtime speech; `prepare_messages` turns these into `UserPromptPart`s.
                raise _unconverted_speech_part_error()
            elif isinstance(request_part, _UnpreparedPart):  # pragma: no cover
                raise _unprepared_part_error(request_part)
            else:
                assert_never(request_part)
        self._append_model_request_turns(request_context, map_context.anthropic_messages)

    async def _map_tool_result(
        self, part: ToolReturnPart, map_context: _MapMessagesContext
    ) -> beta_tool_result_block_param.BetaToolResultBlockParam:
        """Map a tool result. A result for a computer toolset call names the toolset."""
        result = await self._map_tool_return_part(part, map_context)
        if _guard_tool_call_id(t=part) in map_context.toolset_computer_call_ids:
            return _computer.map_computer_result(part, result)
        return result

    def _map_system_prompt_part(
        self,
        part: SystemPromptPart,
        standing: bool,
        request_context: _MapModelRequestContext,
        map_context: _MapMessagesContext,
    ) -> None:
        # Where this is `False`, `prepare_messages` has already left out every request-scoped part whose
        # request has been answered.
        if part.scope == 'request' and self.profile.get('supports_request_scoped_system_prompts', False):
            # Its own entry, so `clear_at` covers it alone. It needs no cache-point
            # bookkeeping: it's never inside a cached prefix, and `cache_control` on it
            # is a 400.
            request_context.request_scoped_prompts.append(part.content)
        # Only the opening `SystemPromptPart`s in the first request are the run's own system prompt and
        # hoist to the top-level `system` parameter. Later ones are mid-conversation operator instructions:
        # where we support them they reach us verbatim (rather than `<system>`-tagged by `prepare_messages`)
        # and it's on us to render them as a `{'role': 'system'}` entry, so adding an instruction leaves the
        # cached prefix the top-level `system` parameter sits in untouched. Where we don't,
        # `prepare_messages` has already rewritten them and none reach this branch — bar the adapter's
        # direct entry points, `count_tokens` and `request`, where hoisting them is the safe reading.
        elif standing or not self.profile.get('supports_inline_system_prompts', False):
            map_context.system_prompt_parts.append(part.content)
        else:
            # System-voice parts within one request all precede the same assistant
            # response. Rendering an interleaved entry after sibling user content is
            # deterministic and preserves the only ordering boundary that matters.
            request_context.mid_conversation_system_prompts.append(part.content)

    async def _map_user_prompt_part(
        self, part: UserPromptPart, request_context: _MapModelRequestContext, map_context: _MapMessagesContext
    ) -> None:
        user_content_params = request_context.user_content_params
        async for content in self._map_user_prompt(part, include_citations=map_context.include_citations):
            if not isinstance(content, CachePoint):
                user_content_params.append(content)
            elif request_context.mid_conversation_system_prompts or request_context.tool_availability_blocks:
                request_context.deferred_cache_points.append((len(user_content_params), content.ttl))
            else:
                # A `CachePoint` asks to cache everything up to that point, and it
                # normally attaches to the block before it in this same user message.
                # A mid-conversation instruction used to leave one there — it was
                # folded in as `<system>`-tagged text — and now goes to its own
                # `system` entry instead, so `[SystemPromptPart,
                # UserPromptPart([CachePoint(), ...])]` arrives here with nothing to
                # attach to and used to raise. The boundary is still well defined
                # whenever the conversation has a previous message: it's the end of
                # that message, which is everything the entry and this turn build on.
                # Only a `CachePoint` with no prior content anywhere still raises,
                # which is the case the error is actually about.
                self._add_cache_control_to_last_param(
                    user_content_params or last_message_content(map_context.anthropic_messages),
                    ttl=content.ttl,
                )

    def _append_model_request_turns(
        self, request_context: _MapModelRequestContext, anthropic_messages: list[BetaMessageParam]
    ) -> None:
        user_content_params = request_context.user_content_params
        # A marker that ends the request has the instruction authored before it and nothing
        # authored after it, so the `system` entry's final block is exactly its boundary. A
        # marker with content after it can't have both, and lands where it was authored: the
        # instruction then sits outside the boundary, which caches a prefix of what was asked
        # for rather than more than was asked for.
        system_entry_cache_ttl: Literal['5m', '1h'] | None = None
        for marked_at, ttl in request_context.deferred_cache_points:
            if marked_at == len(user_content_params):
                system_entry_cache_ttl = ttl
                continue
            self._add_cache_control_to_last_param(
                user_content_params[:marked_at] or last_message_content(anthropic_messages), ttl=ttl
            )
        if len(user_content_params) > 0:
            anthropic_messages.append({'role': 'user', 'content': user_content_params})
        if request_context.mid_conversation_system_prompts or request_context.tool_availability_blocks:
            system_content_params: list[BetaContentBlockParam] = [
                BetaTextBlockParam(text=content, type='text')
                for content in request_context.mid_conversation_system_prompts
            ]
            system_content_params.extend(cast('list[BetaContentBlockParam]', request_context.tool_availability_blocks))
            # The boundary covers the whole system entry, availability blocks included — a
            # terminal `CachePoint` lands on the entry's final block, never inside the entry.
            if system_entry_cache_ttl is not None:
                self._add_cache_control_to_last_param(system_content_params, ttl=system_entry_cache_ttl)
            anthropic_messages.append({'role': 'system', 'content': system_content_params})
        if request_context.effort_change is not None:
            # An effort-only entry carries no content, so the placement rules for mid-conversation system entries
            # don't apply to it, and it goes after the request's text entry, which has to follow the user turn
            # directly. After a turn with new input it sets the effort for the reply to that turn; after a turn of
            # only tool results, it takes effect from the next user turn with new input. It holds until a later
            # entry replaces it.
            anthropic_messages.append(
                {'role': 'system', 'content': [], 'output_config': {'effort': request_context.effort_change}}
            )
        if request_context.request_scoped_prompts:
            # Sent with every request, current or not: once a later user turn exists the API stops
            # rendering it, and leaving it in place is what keeps the cached prefix and the thinking
            # blocks bound to it valid. It goes after the request's other system entry so that one
            # can still carry the request's cache boundary.
            anthropic_messages.append(
                {
                    'role': 'system',
                    'content': [
                        BetaTextBlockParam(text=content, type='text')
                        for content in request_context.request_scoped_prompts
                    ],
                    'clear_at': 'next_user_message',
                }
            )

    def _map_tool_availability_delta_part(
        self,
        part: ToolAvailabilityDeltaPart,
        tool_availability_blocks: list[dict[str, Any]],
        map_context: _MapMessagesContext,
    ) -> None:
        # The same flag the beta header is added under.
        if self.tool_addition_mode != 'by_reference':
            # `prepare_messages` projects the delta onto the local tool-search exchange
            # for every model and transport that can't render it natively, so arriving
            # here means that projection didn't run — the same pipeline bug the other
            # adapters raise on, reachable by calling `Model.request` directly. Raising
            # matches them; rendering the blocks anyway would send them without the
            # `mid-conversation-tool-changes` beta header, which is added under this
            # same condition, and earn a 400 in place of an explanation.
            raise _unprepared_part_error(part)
        # Both block types carry a `tool_reference`, and the API rejects one naming a
        # tool this request doesn't declare: `tool_addition/tool_removal references
        # unknown tool '...'`. Replayed history routinely names tools that have since
        # gone — the turn announcing a removal is the last one that still declares it,
        # and a tool added then removed is absent from every turn after that. So a
        # block that can no longer be referenced is dropped, not asserted away: the
        # tool's absence from `tools` already tells the model what the block would.
        # `declared_tool_names` is the one shared with the tool-search replay filters —
        # same question, so it should be the same answer.
        for name in part.tools_added:
            tool_def = map_context.tool_defs_by_name.get(name)
            if (
                name in map_context.declared_tool_names
                and name not in map_context.rendered_tool_additions
                and tool_def is not None
                and map_context.model_request_parameters.visibility_of(name) != 'visible'
            ):
                tool_availability_blocks.append(
                    {'type': 'tool_addition', 'tool': {'type': 'tool_reference', 'name': name}}
                )
                map_context.rendered_tool_additions.add(name)

    async def _map_tool_return_part(
        self, part: ToolReturnPart, map_context: _MapMessagesContext
    ) -> beta_tool_result_block_param.BetaToolResultBlockParam:
        custom_tool_refs, custom_empty_message = build_custom_tool_search_replay_blocks(
            part, map_context.deferred_tools_active, map_context.declared_tool_names
        )
        if custom_tool_refs:
            return beta_tool_result_block_param.BetaToolResultBlockParam(
                tool_use_id=_guard_tool_call_id(t=part),
                type='tool_result',
                content=custom_tool_refs,
                is_error=False,
            )
        if custom_tool_refs is not None:
            # No reference to send on the custom-callable strategy. Anthropic rejects an
            # empty `tool_result.content` list, so we send the helper's text as a single
            # text block instead: the typed return's own no-matches message, or a line
            # naming matches this request no longer declares.
            return beta_tool_result_block_param.BetaToolResultBlockParam(
                tool_use_id=_guard_tool_call_id(t=part),
                type='tool_result',
                content=[BetaTextBlockParam(text=custom_empty_message or _NO_MATCHES_MESSAGE, type='text')],
                is_error=False,
            )

        tool_result_content: list[beta_tool_result_block_param.Content] = []
        for item in part.content_items(mode='str', wrap_if_error=False):
            if isinstance(item, UploadedFile):
                tool_result_content.append(
                    self._map_uploaded_file(item, include_citations=map_context.include_citations)
                )
            elif is_multi_modal_content(item):
                tool_result_content.append(
                    await self._map_file_to_content_block(
                        item,  # pyright: ignore[reportArgumentType]
                        'tool returns',
                        include_citations=map_context.include_citations,
                    )
                )
            elif isinstance(item, str):  # pragma: no branch
                tool_result_content.append(BetaTextBlockParam(text=item, type='text'))

        return beta_tool_result_block_param.BetaToolResultBlockParam(
            tool_use_id=_guard_tool_call_id(t=part),
            type='tool_result',
            content=tool_result_content or '',
            is_error=part.outcome in ERROR_OUTCOMES,
        )

    def _map_model_response(self, message: ModelResponse, map_context: _MapMessagesContext) -> None:
        """Append a `ModelResponse`'s assistant turn to `map_context.anthropic_messages`."""
        assistant_content_params: list[_AssistantContentBlockParam] = []
        carried_thinking_params: list[BetaTextBlockParam] = []
        late_return_ids = self._late_native_tool_return_ids(message)
        # How much of the content runs up to and including the last result of a native call made in an
        # earlier response, when there is one.
        late_results = 0
        # Whether an advisor block was left out since the last block that was sent.
        advisor_gap = False
        for response_part in message.parts:
            emitted = len(assistant_content_params)
            match response_part:
                case TextPart():
                    self._map_text_part(message, response_part, assistant_content_params)
                case ToolCallPart():
                    self._map_tool_call_part(response_part, assistant_content_params, map_context)
                case ThinkingPart():
                    self._map_thinking_part(message, response_part, assistant_content_params, carried_thinking_params)
                case NativeToolCallPart():
                    if self._replays_native_tool_part(message, response_part):
                        self._map_native_tool_call_part(response_part, assistant_content_params, map_context)
                case NativeToolReturnPart():
                    if self._replays_native_tool_part(message, response_part):
                        self._map_native_tool_return_part(response_part, assistant_content_params, map_context)
                case CompactionPart():
                    self._map_compaction_part(message, response_part, assistant_content_params)
                case FilePart():  # pragma: no cover
                    # Files generated by models are not sent back to models that don't themselves generate files.
                    pass
                case SpeechPart():  # pragma: no cover
                    # Unconverted realtime speech; `prepare_messages` turns these into `TextPart`s in `Model.prepare_messages`.
                    raise _unconverted_speech_part_error()
                case _:
                    assert_never(response_part)
            advisor_gap = self._leave_out_joined_thinking(
                response_part, assistant_content_params, emitted, advisor_gap, map_context
            )
            if (
                isinstance(response_part, NativeToolReturnPart)
                and response_part.tool_call_id in late_return_ids
                and len(assistant_content_params) > emitted
            ):
                late_results = len(assistant_content_params)
        self._append_model_response_turns(
            assistant_content_params, carried_thinking_params, late_results, map_context.anthropic_messages
        )

    @staticmethod
    def _leave_out_joined_thinking(
        part: ModelResponsePart,
        assistant_content_params: list[_AssistantContentBlockParam],
        emitted: int,
        advisor_gap: bool,
        map_context: _MapMessagesContext,
    ) -> bool:
        """Take back a thinking block that leaving out advisor blocks put directly after another one.

        `part` was just mapped, onto the `emitted` blocks before it. Returns whether an advisor block has been left
        out since the last block that is sent.

        Anthropic rejects signed thinking blocks that end up side by side after the blocks between them are removed:
        "`thinking` or `redacted_thinking` blocks in the latest assistant message cannot be modified" (verified live
        on Claude Haiku 5.5 and Sonnet 4.6). Leaving the later ones out is accepted:
        https://platform.claude.com/docs/en/build-with-claude/preserved-thinking/change-tools-or-instructions
        """
        if (
            not map_context.advisor_active
            and isinstance(part, (NativeToolCallPart, NativeToolReturnPart))
            and part.tool_name == AdvisorTool.kind
        ):
            return True
        if not advisor_gap or len(assistant_content_params) == emitted:
            return advisor_gap
        last_two = assistant_content_params[-2:]
        if len(last_two) == 2 and all(block['type'] in THINKING_BLOCK_TYPES for block in last_two):
            assistant_content_params.pop()
            return True
        return False

    @staticmethod
    def _append_model_response_turns(
        assistant_content_params: list[_AssistantContentBlockParam],
        carried_thinking_params: list[BetaTextBlockParam],
        late_results: int,
        anthropic_messages: list[BetaMessageParam],
    ) -> None:
        if carried_thinking_params:
            # Reasoning replayed in an assistant turn teaches a model that imitates assistant
            # formatting to write `<thinking>` tags into its visible answers
            # (https://github.com/pydantic/pydantic-ai/issues/5869), so it gets a user turn of its
            # own, built here so its position is fixed while mapping. It goes *ahead* of any
            # `system` entry this request emitted, so that entry has no user turn to hop and keeps
            # the cache boundary it was authored with (see `place_system_messages_before_generation`).
            insert_at = len(anthropic_messages)
            while insert_at > 0 and anthropic_messages[insert_at - 1]['role'] == 'system':
                insert_at -= 1
            if late_results:
                # A response with a result for a native call made in an earlier response
                # (e.g. a late `tool_search_tool_result`, leading or after other content) can't
                # have the carried thinking turn between that call and its result: Anthropic
                # rejects the request (https://github.com/pydantic/pydantic-ai/issues/13239,
                # https://github.com/pydantic/pydantic-ai/issues/16040). Send everything up to
                # and including the last such result as its own assistant turn ahead of the
                # carried-thinking user turn, so no user turn with text sits between the call
                # and its result and the thinking is still sent. The rest follows as today.
                anthropic_messages.insert(
                    insert_at, {'role': 'assistant', 'content': assistant_content_params[:late_results]}
                )
                anthropic_messages.insert(insert_at + 1, {'role': 'user', 'content': carried_thinking_params})
                assistant_content_params = assistant_content_params[late_results:]
            else:
                anthropic_messages.insert(insert_at, {'role': 'user', 'content': carried_thinking_params})
        if len(assistant_content_params) > 0:
            anthropic_messages.append({'role': 'assistant', 'content': assistant_content_params})

    def _late_native_tool_return_ids(self, message: ModelResponse) -> set[str]:
        """The ids of the native tool returns in `message` whose call isn't a replayed native tool call in `message`."""
        call_ids = {
            part.tool_call_id
            for part in message.parts
            if isinstance(part, NativeToolCallPart) and self._replays_native_tool_part(message, part)
        }
        return {
            part.tool_call_id
            for part in message.parts
            if isinstance(part, NativeToolReturnPart) and part.tool_call_id not in call_ids
        }

    def _register_thread_computer_calls(
        self, thread_history: Sequence[ModelMessage], map_context: _MapMessagesContext
    ) -> None:
        """Note the thread's computer toolset calls, so a result in the new messages names the toolset."""
        sent = map_context.sent_native_computer
        for message in thread_history:
            if isinstance(message, ModelResponse):
                for part in message.parts:
                    if isinstance(part, ToolCallPart) and self._is_toolset_computer_call(part, sent):
                        map_context.toolset_computer_call_ids.add(_guard_tool_call_id(t=part))

    def _is_toolset_computer_call(self, part: ToolCallPart, sent: _computer.NativeComputer | None) -> bool:
        """Whether `part` goes back as Claude's call to the computer toolset, so its result names the toolset."""
        return (
            sent is not None and sent.is_toolset and _computer.stored_computer_call(part, self.system, sent) is not None
        )

    def _map_tool_call_part(
        self,
        part: ToolCallPart,
        assistant_content_params: list[_AssistantContentBlockParam],
        map_context: _MapMessagesContext,
    ) -> None:
        part_id = _guard_tool_call_id(t=part)
        sent = map_context.sent_native_computer
        if sent is None or (block := _computer.stored_computer_call(part, self.system, sent)) is None:
            assistant_content_params.append(
                BetaToolUseBlockParam(id=part_id, type='tool_use', name=part.tool_name, input=part.args_as_dict())
            )
            return
        # The call goes back under the part's ID as adjusted for this request, as its result does.
        call = BetaToolUseBlockParam(id=part_id, type='tool_use', name=block['name'], input=block['input'])
        if sent.is_toolset:
            call['toolset_name'] = 'computer'
            map_context.toolset_computer_call_ids.add(part_id)
        assistant_content_params.append(call)

    def _map_text_part(
        self,
        message: ModelResponse,
        part: TextPart,
        assistant_content_params: list[_AssistantContentBlockParam],
    ) -> None:
        if not part.content:
            return
        text_block = BetaTextBlockParam(text=part.content, type='text')
        raw_citations = (part.provider_details or {}).get('citations')
        if (
            # Web search citations point into the search results by an encrypted index, so they go
            # wherever those results do; see `_replays_native_tool_part`.
            self.accepts_stateless_artifacts(message, part)
            and isinstance(raw_citations, list)
            and citations_fit_text(part)
            # Only web search citations are sent back, and clients without web search, such as Bedrock,
            # reject them.
            and WebSearchTool in self.profile.get('supported_native_tools', SUPPORTED_NATIVE_TOOLS)
            and (
                citations := [
                    param
                    for citation in cast(list[object], raw_citations)
                    if _utils.is_str_dict(citation) and (param := map_citation_for_replay(citation))
                ]
            )
        ):
            text_block['citations'] = citations
        assistant_content_params.append(text_block)

    def _map_compaction_part(
        self,
        message: ModelResponse,
        part: CompactionPart,
        assistant_content_params: list[_AssistantContentBlockParam],
    ) -> None:
        # The same predicate `_trim_before_compaction` drops history before a compaction part by.
        if self.accepts_stateless_artifacts(message, part):  # pragma: no branch
            compaction_block = BetaCompactionBlockParam(content=part.content, type='compaction')
            if part.encrypted_content is not None:
                compaction_block['encrypted_content'] = part.encrypted_content
            if (signature := (part.provider_details or {}).get('signature')) is not None:
                compaction_block['signature'] = signature
            assistant_content_params.append(compaction_block)

    def _map_thinking_part(
        self,
        message: ModelResponse,
        part: ThinkingPart,
        assistant_content_params: list[_AssistantContentBlockParam],
        carried_thinking_params: list[BetaTextBlockParam],
    ) -> None:
        # An empty signature (e.g. from an interrupted stream) is never valid,
        # so fall back to tagged text rather than triggering a 400 from the API.
        if part.signature and self.accepts_stateless_artifacts(message, part):
            # `BedrockConverseModel` records redacted thinking as `redacted_content`, with the same data.
            if part.id in REDACTED_THINKING_PART_IDS:
                assistant_content_params.append(
                    BetaRedactedThinkingBlockParam(data=part.signature, type='redacted_thinking')
                )
            else:
                assistant_content_params.append(
                    BetaThinkingBlockParam(thinking=part.content, signature=part.signature, type='thinking')
                )
        elif part.content:  # pragma: no branch
            thinking_text, carry_in_user_turn = render_replayed_thinking(part.content, self.profile)
            thinking_param = BetaTextBlockParam(text=thinking_text, type='text')
            if carry_in_user_turn:
                carried_thinking_params.append(thinking_param)
            else:
                assistant_content_params.append(thinking_param)

    def _replays_native_tool_part(
        self, response: ModelResponse, part: NativeToolCallPart | NativeToolReturnPart
    ) -> bool:
        """Whether a server-side tool call or result in history is sent back.

        Search, fetch and advisor results carry their state inline, encrypted where it's sensitive, so they're
        sent to any client that accepts the response's stateless data. Code execution and MCP results refer to
        state kept by the account that ran them, such as a container, so they only go back to the same provider.
        They're judged by `provider_name` alone, not by `accepts_server_state`, until a live check against two
        endpoints shows whether an endpoint rejects blocks from another: the one exception to judging server-side
        state by endpoint. The container itself is judged by endpoint in `_get_container`. A part that isn't
        this model's own (`Model._owns_native_tool_part`) and isn't sent back goes as a function tool call
        (`Model._native_tool_parts_as_tool_calls`).
        """
        if part.tool_name in _STATELESS_NATIVE_TOOL_KINDS:
            return self.accepts_stateless_artifacts(response, part)
        return part.provider_name == self.system

    def _map_native_tool_call_part(
        self,
        part: NativeToolCallPart,
        assistant_content_params: list[_AssistantContentBlockParam],
        map_context: _MapMessagesContext,
    ) -> None:
        tool_use_id = _guard_tool_call_id(t=part)
        if part.tool_name == WebSearchTool.kind:
            name, tool_input = 'web_search', part.args_as_dict()
        elif part.tool_name in (
            CodeExecutionTool.kind,
            'bash_code_execution',
            'text_editor_code_execution',
        ):
            name, tool_input = get_anthropic_code_execution_tool_name(part), part.args_as_dict()
        elif part.tool_name == WebFetchTool.kind:
            name, tool_input = 'web_fetch', part.args_as_dict()
        elif part.tool_name == AdvisorTool.kind:
            if not map_context.advisor_active:
                return
            name, tool_input = 'advisor', part.args_as_dict()
        elif part.tool_name == ToolSearchTool.kind:
            name, tool_input = self._map_tool_search_call_input(part, map_context.bm25_requested)
        else:
            if (
                part.tool_name.startswith(MCPServerTool.kind)
                and (server_id := part.tool_name.split(':', 1)[1])
                and (args := part.args_as_dict())
                and (tool_name := args.get('tool_name'))
                and (tool_args := args.get('tool_args')) is not None
            ):  # pragma: no branch
                mcp_tool_use_block_param = BetaMCPToolUseBlockParam(
                    id=tool_use_id,
                    type='mcp_tool_use',
                    server_name=server_id,
                    name=tool_name,
                    input=tool_args,
                )
                assistant_content_params.append(mcp_tool_use_block_param)
            return
        server_tool_use_block_param = BetaServerToolUseBlockParam(
            id=tool_use_id,
            type='server_tool_use',
            name=name,
            input=tool_input,
        )
        add_anthropic_caller_param(server_tool_use_block_param, part)
        assistant_content_params.append(server_tool_use_block_param)

    def _map_tool_search_call_input(
        self, part: NativeToolCallPart, bm25_requested: bool
    ) -> tuple[Literal['tool_search_tool_regex', 'tool_search_tool_bm25'], dict[str, Any]]:
        # Round-trip the native variant (bm25/regex) so we don't
        # silently rewrite the algorithm. `map_server_tool_use_block`
        # stashes it in `provider_details['strategy']`. On the legacy Bedrock
        # InvokeModel API, `bm25` calls replay as `regex` unless this request
        # asks for `bm25` (see `_REGEX_DEFAULT_TOOL_SEARCH_CLIENTS`).
        details = part.provider_details or {}
        strategy: Literal['bm25', 'regex'] = (
            'regex'
            if details.get('strategy') == 'regex'
            or (isinstance(self.client, _REGEX_DEFAULT_TOOL_SEARCH_CLIENTS) and not bm25_requested)
            else 'bm25'
        )
        native_name = 'tool_search_tool_regex' if strategy == 'regex' else 'tool_search_tool_bm25'
        # Rebuild the variant-specific wire shape from the
        # cross-provider `queries` slot. bm25 expects `{"query": "..."}`,
        # regex expects `{"pattern": "..."}`. Joining with a space
        # matches Anthropic's single-string input on either variant.
        args_dict = part.args_as_dict()
        if 'queries' not in args_dict:
            return native_name, args_dict
        raw_queries = args_dict.get('queries')
        queries: list[str] = (
            [q for q in cast('list[Any]', raw_queries) if isinstance(q, str)] if isinstance(raw_queries, list) else []
        )
        wire_key = 'pattern' if strategy == 'regex' else 'query'
        # Input fields beyond the query (e.g. `limit`) go back as the model sent them.
        extra_input: dict[str, Any] = details.get('extra_input') or {}
        return native_name, {wire_key: ' '.join(queries), **extra_input}

    def _map_native_tool_return_part(
        self,
        part: NativeToolReturnPart,
        assistant_content_params: list[_AssistantContentBlockParam],
        map_context: _MapMessagesContext,
    ) -> None:
        tool_use_id = _guard_tool_call_id(t=part)
        if part.tool_name in (
            WebSearchTool.kind,
            'web_search_tool_result',  # Backward compatibility
        ) and isinstance(part.content, dict | list):
            block = BetaWebSearchToolResultBlockParam(
                tool_use_id=tool_use_id,
                type='web_search_tool_result',
                content=cast(
                    BetaWebSearchToolResultBlockParamContentParam,
                    part.content,  # pyright: ignore[reportUnknownMemberType]
                ),
            )
            add_anthropic_caller_param(block, part)
            assistant_content_params.append(block)
        elif part.tool_name in (
            CodeExecutionTool.kind,
            'code_execution_tool_result',  # Backward compatibility
            'bash_code_execution',
            'text_editor_code_execution',
        ) and isinstance(part.content, dict | list):
            assistant_content_params.append(build_code_execution_tool_result_block(part, tool_use_id))
        elif part.tool_name == WebFetchTool.kind and isinstance(part.content, dict):
            block = BetaWebFetchToolResultBlockParam(
                tool_use_id=tool_use_id,
                type='web_fetch_tool_result',
                content=cast(
                    WebFetchToolResultBlockParamContent,
                    part.content,  # pyright: ignore[reportUnknownMemberType]
                ),
            )
            add_anthropic_caller_param(block, part)
            assistant_content_params.append(block)
        elif part.tool_name == AdvisorTool.kind:
            # Drop advisor result blocks when continuing without the advisor tool: the
            # API 400s if they appear in history without the tool in the request, and
            # Anthropic's docs prescribe stripping them (mirrors the orphan tool-search
            # drop above). When kept, the discriminated content dict round-trips verbatim
            # so the server can decrypt a redacted advisor result on the next turn.
            if map_context.advisor_active and isinstance(part.content, dict):
                assistant_content_params.append(
                    BetaAdvisorToolResultBlockParam(
                        tool_use_id=tool_use_id,
                        type='advisor_tool_result',
                        content=cast(
                            AdvisorToolResultBlockParamContent,
                            part.content,  # pyright: ignore[reportUnknownMemberType]
                        ),
                    )
                )
        elif isinstance(part, NativeToolSearchReturnPart):
            assistant_content_params.append(
                build_tool_search_replay_block(part, tool_use_id, map_context.declared_tool_names)
            )
        elif part.tool_name.startswith(MCPServerTool.kind) and isinstance(part.content, dict):  # pragma: no branch
            mcp_content = cast(
                'dict[str, Any]',
                part.content,  # pyright: ignore[reportUnknownMemberType]
            )
            assistant_content_params.append(
                BetaRequestMCPToolResultBlockParam(
                    content=mcp_content['content'],
                    is_error=mcp_content['is_error'],
                    tool_use_id=tool_use_id,
                    type='mcp_tool_result',
                )
            )

    @staticmethod
    def _limit_cache_points(
        system_prompt: str | list[BetaTextBlockParam],
        anthropic_messages: list[BetaMessageParam],
        tools: list[BetaToolUnionParam],
        *,
        automatic_caching: bool = False,
        return_breakpoints: bool = False,
    ) -> tuple[list[str], list[str]] | None:
        """Limit the number of cache points in the request to Anthropic's maximum.

        Tool definition cache points and the first instruction cache point always take priority; excess
        message cache points are removed oldest-first, after the instruction cache point behind the
        `on_change='append'` blocks (see `split_instruction_cache_points`). When automatic caching
        is enabled, the server-applied breakpoint uses 1 of the available slots, reducing the budget for
        explicit breakpoints by one.

        With `return_breakpoints`, returns the breakpoints the request asked for and the ones it kept, if it asked
        for any.

        Raises:
            UserError: If system_prompt and tools combined already exceed the budget.
                      This indicates a configuration error that cannot be auto-fixed.
        """
        requested = (
            AnthropicModel._cache_breakpoints(
                system_prompt, anthropic_messages, tools, automatic_caching=automatic_caching
            )
            if return_breakpoints
            else None
        )
        # Anthropic enforces a maximum of 4 cache points per request.
        max_points = 4 - (1 if automatic_caching else 0)
        system_points = (
            [cast('dict[str, Any]', block) for block in system_prompt if 'cache_control' in block]
            if isinstance(system_prompt, list)
            else []
        )
        reserved, optional_points = split_instruction_cache_points(system_points)
        # cache_control can be in the middle of the tools list if builtin tools are added after.
        reserved += sum(1 for tool in tools if 'cache_control' in tool)

        message_blocks = (
            cast('dict[str, Any]', block)
            for message in reversed(anthropic_messages)
            if not isinstance(message['content'], str)
            for block in reversed(cast('list[BetaContentBlockParam]', message['content']))
        )
        for block_dict in excess_cache_points(
            chain(message_blocks, optional_points),
            max_points=max_points,
            reserved=reserved,
            is_cache_point=lambda block: 'cache_control' in block,
            description='Anthropic request',
        ):
            del block_dict['cache_control']
        if not requested:
            return None
        return requested, AnthropicModel._cache_breakpoints(
            system_prompt, anthropic_messages, tools, automatic_caching=automatic_caching
        )

    @staticmethod
    def _cache_breakpoints(
        system_prompt: str | list[BetaTextBlockParam],
        anthropic_messages: list[BetaMessageParam],
        tools: list[BetaToolUnionParam],
        *,
        automatic_caching: bool,
    ) -> list[str]:
        """Where the request's cache breakpoints are, as `system[i]`, `tools[i]` and `messages[i].content[j]` paths.

        The paths index the request as sent to Anthropic, after consecutive request parts are merged into one
        message, so they don't line up with the message history; a `CachePoint` is marked on the block before it. The
        breakpoint Anthropic places itself under automatic caching is listed as `automatic`.
        """
        # A plain-string system prompt can't carry a breakpoint.
        system_blocks = system_prompt if isinstance(system_prompt, list) else []
        breakpoints = [f'system[{index}]' for index, block in enumerate(system_blocks) if 'cache_control' in block]
        breakpoints += [f'tools[{index}]' for index, tool in enumerate(tools) if 'cache_control' in tool]
        breakpoints += [
            f'messages[{message_index}].content[{block_index}]'
            for message_index, message in enumerate(anthropic_messages)
            if not isinstance(message['content'], str)
            for block_index, block in enumerate(message['content'])
            if isinstance(block, dict) and 'cache_control' in block
        ]
        if automatic_caching:
            breakpoints.append('automatic')
        return breakpoints

    def _build_cache_control(self, ttl: Literal['5m', '1h'] = '5m') -> BetaCacheControlEphemeralParam:
        """Build a cache control dict with the given TTL.

        Args:
            ttl: The cache time-to-live ('5m' or '1h').

        Returns:
            A cache control dict with the specified TTL.
        """
        return BetaCacheControlEphemeralParam(type='ephemeral', ttl=ttl)

    def _translate_cache(
        self, model_settings: AnthropicModelSettings, cache: Literal[True] | CacheRetention | CacheConfig
    ) -> AnthropicModelSettings:
        """Map the unified `cache` setting onto Anthropic cache settings.

        Only called when no explicit `anthropic_cache*` setting is present (those take
        precedence in `prepare_request`). The static instructions and tool definitions always get
        breakpoints, since Anthropic only reads cache entries written at a breakpoint and a new
        conversation can only share that prefix. The conversation is cached with automatic caching
        where the client supports it, and with a breakpoint on its last block on the legacy Bedrock client.
        """
        retention, messages = split_cache_setting(cache)
        ttl: Literal['5m', '1h'] = retention if retention in ('5m', '1h') else '5m'
        translated = model_settings.copy()
        translated['anthropic_cache_instructions'] = ttl
        translated['anthropic_cache_tool_definitions'] = ttl
        if messages:
            if self.profile.get('supports_auto_cache', False):
                translated['anthropic_cache'] = ttl
            else:
                translated['anthropic_cache_messages'] = ttl
        return translated

    def _build_automatic_cache_control(
        self, model_settings: AnthropicModelSettings
    ) -> tuple[BetaCacheControlEphemeralParam | None, Literal['5m', '1h'] | None]:
        """Resolve cache settings and build the top-level cache_control parameter.

        Returns:
            A tuple of (top_level_param, resolved_ttl).
            top_level_param is the cache_control for the API (None on unsupported clients).
            resolved_ttl is the effective TTL (None if caching is not enabled), used by
            _apply_per_block_caching_fallback on clients that don't support automatic caching.
        """
        auto_cache = model_settings.get('anthropic_cache')
        cache_messages = model_settings.get('anthropic_cache_messages')

        if auto_cache and cache_messages:
            raise UserError('`anthropic_cache` and `anthropic_cache_messages` cannot both be enabled.')

        if not auto_cache:
            return None, None

        ttl: Literal['5m', '1h'] = '5m' if auto_cache is True else auto_cache
        # Where the profile disclaims automatic caching (such as the legacy Bedrock client on older models),
        # the per-block fallback is handled by _apply_per_block_caching_fallback.
        if not self.profile.get('supports_auto_cache', False):
            return None, ttl
        return self._build_cache_control(ttl), ttl

    def _apply_per_block_caching_fallback(
        self,
        resolved_ttl: Literal['5m', '1h'] | None,
        anthropic_messages: list[BetaMessageParam],
        request_scoped_texts: tuple[str, ...] = (),
    ) -> None:
        """Apply per-block message caching where `anthropic_cache`'s automatic breakpoint can't be relied on.

        Where the model profile's `supports_auto_cache` is `False` (such as on the legacy Bedrock client with models
        that don't take the top-level `cache_control` parameter), this applies per-block
        `cache_control` to the last content block of the last message.

        It's also applied, on every client, when the request ends with request-scoped text the next request
        won't send (see `_request_scoped_tail_texts`). The automatic breakpoint lands on that text, writing a
        cache entry no later request can read, so an explicit one goes on the last block before it. A
        native request-scoped entry needs none of this: automatic caching already skips it.

        Args:
            resolved_ttl: The resolved TTL from `_build_automatic_cache_control`, or None
                if caching is not enabled.
            anthropic_messages: The list of Anthropic message params to apply fallback to.
            request_scoped_texts: The texts of the request's trailing request-scoped blocks.
        """
        if resolved_ttl and (not self.profile.get('supports_auto_cache', False) or request_scoped_texts):
            self._apply_message_cache_control(anthropic_messages, resolved_ttl, request_scoped_texts)

    def _apply_explicit_message_caching(
        self,
        model_settings: AnthropicModelSettings,
        anthropic_messages: list[BetaMessageParam],
        request_scoped_texts: tuple[str, ...] = (),
    ) -> None:
        """Apply per-block message caching when `anthropic_cache_messages` is enabled.

        Mutually exclusive with `anthropic_cache` (enforced by `_build_automatic_cache_control`).
        """
        if cache_messages := model_settings.get('anthropic_cache_messages'):
            ttl: Literal['5m', '1h'] = '5m' if cache_messages is True else cache_messages
            self._apply_message_cache_control(anthropic_messages, ttl, request_scoped_texts)

    def _apply_message_cache_control(
        self,
        anthropic_messages: list[BetaMessageParam],
        ttl: Literal['5m', '1h'],
        request_scoped_texts: tuple[str, ...] = (),
    ) -> None:
        """Apply per-block `cache_control` to the last content block the next request will still send.

        That's the last block of the last message, skipping request-scoped content: a native request-scoped
        entry (`cache_control` on one is a 400) and trailing text blocks rendering a request-scoped prompt
        on a model that can't clear it or a downgraded request-scoped capability part. A breakpoint on either
        would write a cache entry the next request can't read, since the content is cleared or no longer sent by
        then. Nor can it go on a `system` entry behind such a block, whose position the next request changes.

        If the chosen block already has `cache_control` (e.g. from an explicit `CachePoint`),
        it is left unchanged to preserve the user's chosen TTL. On Bedrock, when the previous
        request's breakpoint is further back than the lookback reaches (a wide fan-out of parallel
        tool calls), the end of that request gets a breakpoint too. The Claude API collapses runs
        of tool blocks into one position, so it doesn't need one.
        """
        if isinstance(self.client, AsyncAnthropicBedrock):
            lasting, block_counts = lasting_messages(anthropic_messages)
            previous_tail = previous_tail_needing_breakpoint([message['role'] for message in lasting], block_counts)
            if previous_tail is not None:
                self._add_message_cache_control(lasting[previous_tail], ttl)
        if blocks := lasting_blocks_at_end(anthropic_messages, request_scoped_texts):
            self._add_cache_control_to_last_cacheable_param(blocks, ttl)

    def _add_message_cache_control(self, message: BetaMessageParam, ttl: Literal['5m', '1h']) -> None:
        """Add `cache_control` to the last cacheable content block of `message`, unless it already has one."""
        content = message['content']
        if isinstance(content, str):  # pragma: no cover
            message['content'] = [
                BetaTextBlockParam(
                    type='text',
                    text=content,
                    cache_control=self._build_cache_control(ttl),
                )
            ]
        else:
            content_blocks = cast(list[BetaContentBlockParam], content)
            self._add_cache_control_to_last_cacheable_param(content_blocks, ttl)

    def _add_cache_control_to_last_cacheable_param(
        self, params: list[BetaContentBlockParam], ttl: Literal['5m', '1h'] = '5m'
    ) -> None:
        for param in reversed(params):
            if not is_str_dict(param):  # pragma: no cover
                continue
            if 'cache_control' in param:
                return
            if param['type'] in ANTHROPIC_CACHEABLE_PARAM_TYPES:
                param['cache_control'] = self._build_cache_control(ttl)
                return

    def _add_cache_control_to_last_param(
        self, params: list[BetaContentBlockParam], ttl: Literal['5m', '1h'] = '5m'
    ) -> None:
        """Add cache control to the last content block param.

        See https://docs.anthropic.com/en/docs/build-with-claude/prompt-caching for more information.

        Args:
            params: List of content block params to modify.
            ttl: The cache time-to-live ('5m' or '1h').
        """
        add_cache_control_param(params, self._build_cache_control(ttl))

    def _map_binary_data(
        self, data: bytes, media_type: str, *, include_citations: bool = False
    ) -> BetaImageBlockParam | BetaRequestDocumentBlockParam:
        if media_type.startswith('image/'):
            return BetaImageBlockParam(
                source={
                    'data': base64.b64encode(data).decode(),
                    'media_type': registered_media_type(media_type),
                    'type': 'base64',
                },  # pyright: ignore[reportArgumentType]
                type='image',
            )
        elif media_type == 'application/pdf':
            return with_document_citations(
                BetaRequestDocumentBlockParam(
                    source=BetaBase64PDFSourceParam(
                        data=base64.b64encode(data).decode(),
                        media_type='application/pdf',
                        type='base64',
                    ),
                    type='document',
                ),
                include_citations,
            )
        elif media_type == 'text/plain':
            return with_document_citations(
                BetaRequestDocumentBlockParam(
                    source=BetaPlainTextSourceParam(data=data.decode('utf-8'), media_type=media_type, type='text'),
                    type='document',
                ),
                include_citations,
            )
        else:
            raise ModelFeatureUnsupportedError(
                self.model_name, 'document_input', f'Unsupported binary content media type for Anthropic: {media_type}'
            )

    async def _map_image_url(self, item: ImageUrl, *, include_citations: bool = False) -> BetaImageBlockParam:
        if item.force_download:
            downloaded = await _download_item(item, data_format='bytes')
            # A media type the caller passed that the URL doesn't imply wins, as in `download_item`'s override check.
            media_type = item._media_type  # pyright: ignore[reportPrivateUsage]
            if media_type == guess_media_type(item.url):
                media_type = None
            # Otherwise label the bytes with the type they sniff to, which covers the four types Claude reads
            # (`BetaBase64ImageSourceParam.media_type` in the SDK). The shared sniffer doesn't know GIF. Bytes Claude
            # can't read are rejected whatever the label, so they keep the type the URL implies.
            data = downloaded['data']
            media_type = (
                media_type
                or image_media_type_from_bytes(data)
                or ('image/gif' if data[:6] in (b'GIF87a', b'GIF89a') else None)
                or item.media_type
            )
            return self._map_binary_data(  # pyright: ignore[reportReturnType]
                downloaded['data'], media_type, include_citations=include_citations
            )
        return BetaImageBlockParam(source={'type': 'url', 'url': item.url}, type='image')

    async def _map_document_url(
        self, item: DocumentUrl, *, include_citations: bool = False
    ) -> BetaRequestDocumentBlockParam:
        if item.media_type == 'application/pdf':
            if item.force_download:
                downloaded = await _download_item(item, data_format='bytes')
                return self._map_binary_data(  # pyright: ignore[reportReturnType]
                    downloaded['data'], item.media_type, include_citations=include_citations
                )
            return with_document_citations(
                BetaRequestDocumentBlockParam(source={'url': item.url, 'type': 'url'}, type='document'),
                include_citations,
            )
        elif item.media_type == 'text/plain':
            downloaded_item = await _download_item(item, data_format='text')
            return with_document_citations(
                BetaRequestDocumentBlockParam(
                    source=BetaPlainTextSourceParam(
                        data=downloaded_item['data'], media_type=item.media_type, type='text'
                    ),
                    type='document',
                ),
                include_citations,
            )
        else:
            raise ModelFeatureUnsupportedError(
                self.model_name, 'document_input', f'Unsupported document media type: {item.media_type}'
            )

    async def _map_file_to_content_block(
        self,
        item: BinaryContent | ImageUrl | DocumentUrl | AudioUrl | VideoUrl,
        context: str,
        *,
        include_citations: bool = False,
    ) -> BetaImageBlockParam | BetaRequestDocumentBlockParam:
        """Map a multimodal file item to its Anthropic API content block."""
        if isinstance(item, BinaryContent):
            if item.is_image or item.is_document:
                return self._map_binary_data(item.data, item.media_type, include_citations=include_citations)
            raise _FeatureUnsupportedNotImplementedError(
                self.model_name,
                file_input_feature(item),
                f'Unsupported binary content type in Anthropic {context}: {item.media_type}',
            )
        elif isinstance(item, ImageUrl):
            return await self._map_image_url(item, include_citations=include_citations)
        elif isinstance(item, DocumentUrl):
            return await self._map_document_url(item, include_citations=include_citations)
        elif isinstance(item, AudioUrl):
            raise _FeatureUnsupportedNotImplementedError(
                self.model_name, 'audio_input', f'AudioUrl is not supported in Anthropic {context}'
            )
        else:
            raise _FeatureUnsupportedNotImplementedError(
                self.model_name, 'video_input', f'VideoUrl is not supported in Anthropic {context}'
            )

    async def _map_user_prompt(
        self,
        part: UserPromptPart,
        *,
        include_citations: bool = False,
    ) -> AsyncGenerator[BetaContentBlockParam | CachePoint]:
        if isinstance(part.content, str):
            if part.content:  # Only yield non-empty text
                yield BetaTextBlockParam(text=part.content, type='text')
            return
        for item in part.content:
            match item:
                case str() | TextContent():
                    text = item if isinstance(item, str) else item.content
                    if text:  # Only yield non-empty text
                        yield BetaTextBlockParam(text=text, type='text')
                case CachePoint():
                    yield item
                case UploadedFile():
                    yield self._map_uploaded_file(item, include_citations=include_citations)
                case _ if is_multi_modal_content(item):
                    yield await self._map_file_to_content_block(
                        item,  # pyright: ignore[reportArgumentType]
                        'user prompts',
                        include_citations=include_citations,
                    )
                case _:  # pragma: no cover
                    raise RuntimeError(f'Unsupported content type: {type(item)}')

    def _map_uploaded_file(
        self, item: UploadedFile, *, include_citations: bool
    ) -> BetaImageBlockParam | BetaRequestDocumentBlockParam:
        """Map an `UploadedFile` from a user prompt or tool return to the block that references it by its file ID."""
        self._validate_uploaded_file_provider(item)
        if item.media_type.startswith('image/'):
            return BetaImageBlockParam(
                source=BetaFileImageSourceParam(file_id=item.file_id, type='file'),
                type='image',
            )
        if item.media_type.startswith(('text/', 'application/')):
            return with_document_citations(
                BetaRequestDocumentBlockParam(
                    source=BetaFileDocumentSourceParam(file_id=item.file_id, type='file'),
                    type='document',
                ),
                include_citations,
            )
        raise UserError(
            f'Unsupported media type {item.media_type!r} for Anthropic file upload. '
            'Only image and document (text/application) types are supported.'
        )

    def _requested_native_computer(
        self, model_request_parameters: ModelRequestParameters
    ) -> _computer.NativeComputer | None:
        """For a `ComputerTool`, the `computer` tool's name and the Anthropic computer use tool sent in its place."""
        computer = next((t for t in model_request_parameters.native_tools if isinstance(t, ComputerTool)), None)
        if computer is None:
            return None
        version = self.profile.get('anthropic_computer_tool_version', 'computer_20250124')
        name = next(iter(model_request_parameters.available_tool_names_for_kind(COMPUTER_KIND)), None)
        return _computer.NativeComputer(name, version, computer.display_size) if name is not None else None

    def _sent_native_computer(
        self, model_settings: AnthropicModelSettings, model_request_parameters: ModelRequestParameters
    ) -> _computer.NativeComputer | None:
        """The Anthropic computer use tool, if this request sends it.

        It isn't sent when `tool_choice` leaves out the `computer` tool.
        """
        native_computer = self._requested_native_computer(model_request_parameters)
        if native_computer is None:
            return None
        declared = self._tool_choice_declarations(model_settings, model_request_parameters)[0]
        return native_computer if native_computer.name in declared else None

    def _drop_native_tools_beside_forced_computer(
        self, model_settings: AnthropicModelSettings, model_request_parameters: ModelRequestParameters
    ) -> ModelRequestParameters:
        """Drop the other native tools when the request requires a tool call and offers only the computer use tool.

        Otherwise Claude could meet the requirement with another native tool, such as web search. They are dropped
        while the request is prepared, so history replay and token counting see the tools actually sent.
        """
        native_computer = self._requested_native_computer(model_request_parameters)
        if native_computer is None:
            return model_request_parameters
        tool_defs, tool_choice = self._tool_choice_declarations(model_settings, model_request_parameters)
        if tool_choice['type'] != 'any' or tool_defs.keys() != {native_computer.name}:
            return model_request_parameters
        native_tools = [tool for tool in model_request_parameters.native_tools if isinstance(tool, ComputerTool)]
        return replace(model_request_parameters, native_tools=native_tools)

    def _map_tool_definition(
        self,
        f: ToolDefinition,
        model_settings: AnthropicModelSettings,
        *,
        visibility: ToolVisibility,
    ) -> BetaToolParam:
        """Maps a `ToolDefinition` dataclass to an Anthropic `BetaToolParam` dictionary."""
        tool_param: BetaToolParam = {
            'name': f.name,
            'description': f.description or '',
            'input_schema': f.parameters_json_schema,
        }
        if f.strict and self._sends_strict_tools():
            tool_param['strict'] = f.strict
        if model_settings.get('anthropic_eager_input_streaming'):
            tool_param['eager_input_streaming'] = True
        if visibility == 'deferred':
            tool_param['defer_loading'] = True
        return tool_param

    def _effort_delta_request(
        self,
        messages: list[ModelMessage],
        model_settings: AnthropicModelSettings,
        model_request_parameters: ModelRequestParameters,
    ) -> tuple[list[ModelMessage], ModelRequestParameters]:
        """Decide whether this request sends effort changes as per-message `output_config` entries.

        It does when the history holds a mid-conversation change (a `ModelSettingsDeltaPart` that
        `prepare_messages` kept for this model) and nothing rules the entry out: an explicit `anthropic_effort`,
        which is sent as is, and thinking other than adaptive, under which the API rejects a per-message effort
        that differs from the level in effect (`between_tools` on Claude Sonnet 5.5, `disabled` on Claude Haiku
        5.5). The request then keeps the window's opening effort as its `output_config.effort`, so its prefix
        matches the earlier requests'. Otherwise the parts are removed and the current effort goes out as
        `output_config.effort`, as it would without them.
        """
        baseline, has_changes = _effort_window_baseline(messages)
        thinking = resolve_effective_thinking(
            model_settings, self._translate_thinking(model_settings, model_request_parameters)
        )
        if (
            has_changes
            # `prepare_messages` already dropped the parts on a model without the channel, but a direct `request`
            # call with stored history doesn't run it.
            and self.profile.get('supports_mid_conversation_effort', False)
            and not self._overrides_unified_effort(model_settings)
            and not isinstance(thinking, Omit)
            and thinking.get('type') == 'adaptive'
        ):
            if baseline is not None and isinstance(model_request_parameters.thinking, str):
                model_request_parameters = replace(model_request_parameters, thinking=baseline)
            return messages, model_request_parameters
        return _without_model_settings_deltas(messages), model_request_parameters

    def _build_output_config(
        self, model_request_parameters: ModelRequestParameters, model_settings: AnthropicModelSettings
    ) -> BetaOutputConfigParam | None:
        output_format: BetaJSONOutputFormatParam | None = None
        if model_request_parameters.output_mode == 'native':
            assert model_request_parameters.output_object is not None
            output_format = {'type': 'json_schema', 'schema': model_request_parameters.output_object.json_schema}

        effort: AnthropicEffort | None = model_settings.get('anthropic_effort')
        # Fall back to unified thinking effort level when anthropic_effort is not set
        # Only map effort level strings; bare True just enables thinking without a specific effort
        thinking = model_request_parameters.thinking
        if effort is None and self.profile.get('anthropic_supports_effort', False):
            if isinstance(thinking, str):
                effort = resolve_anthropic_effort(
                    thinking,
                    supports_xhigh=self.profile.get('anthropic_supports_xhigh_effort', False),
                    supports_max=self.profile.get('anthropic_supports_max_effort', True),
                )
            elif thinking is False and self.profile.get('thinking_always_enabled', False):
                # The least thinking a model that can't turn it off accepts.
                effort = 'low'

        if effort is not None:
            # Validate what reaches the wire, where a caller's `extra_body` thinking wins.
            self._validate_effort_vs_disabled_thinking(
                effort,
                resolve_effective_thinking(
                    model_settings, self._translate_thinking(model_settings, model_request_parameters)
                ),
            )

        task_budget = self._get_task_budget(model_settings)

        if output_format is None and effort is None and task_budget is None:
            return None

        config: BetaOutputConfigParam = {}
        if output_format is not None:
            config['format'] = output_format
        if effort is not None:
            config['effort'] = effort
        if task_budget is not None:
            config['task_budget'] = task_budget
        return config

    def _validate_effort_vs_disabled_thinking(
        self, effort: AnthropicEffort, thinking: dict[str, object] | Omit
    ) -> None:
        """Reject `xhigh`/`max` effort combined with explicitly disabled thinking.

        Claude Opus 5 and Haiku 5.5 cap effort at `high` once thinking is disabled, as does Claude Sonnet 5.5 with
        `between_tools`, while Claude Opus 4.8 accepts every effort level in that combination. Fail fast with a
        helpful message rather than letting the API return an opaque 400.
        """
        if effort not in ('xhigh', 'max'):
            return
        if not self.profile.get('anthropic_disallows_top_effort_when_thinking_disabled', False):
            return
        if isinstance(thinking, Omit) or (thinking_type := thinking.get('type')) not in ('disabled', 'between_tools'):
            return
        raise UserError(
            f'Model {self.model_name!r} does not support `anthropic_effort={effort!r}` while thinking is '
            f"disabled (`thinking=False` or `anthropic_thinking={{'type': {thinking_type!r}}}`). "
            "Use an effort of 'high' or below, or enable thinking."
        )

    def _get_task_budget(self, model_settings: AnthropicModelSettings) -> AnthropicTaskBudget | None:
        task_budget = model_settings.get('anthropic_task_budget')
        if task_budget is None:
            return None

        if not self.profile.get('anthropic_supports_task_budgets', False):
            raise UserError(
                f'Model {self.model_name!r} does not support `anthropic_task_budget`. '
                'See https://platform.claude.com/docs/en/build-with-claude/task-budgets for the supported models.'
            )

        return task_budget

    @staticmethod
    def _validate_task_budget_vs_context_management(
        model_settings: AnthropicModelSettings,
        context_management: BetaContextManagementConfigParam | None,
    ) -> None:
        # Anthropic rejects requests that combine `task_budget.remaining` with a
        # server-side compaction edit (the API tracks the budget itself). Fail fast with a
        # helpful message rather than letting the API return an opaque 400.
        task_budget = model_settings.get('anthropic_task_budget')
        if task_budget is None or 'remaining' not in task_budget:
            return
        if not isinstance(context_management, dict):
            return
        edits = context_management.get('edits') or ()
        if any(isinstance(e, dict) and e.get('type') == _ANTHROPIC_COMPACT_EDIT_TYPE for e in edits):
            raise UserError(
                '`anthropic_task_budget.remaining` cannot be combined with `AnthropicCompaction`: '
                'Anthropic rejects this combination because server-side compaction tracks the budget itself. '
                'Use `remaining` for client-side budget tracking, or `AnthropicCompaction` '
                'for server-side compaction — not both.'
            )


@dataclass(init=False)
class AnthropicCompaction(AbstractCapability[AgentDepsT]):
    """Compaction capability for Anthropic models.

    Configures automatic context management via Anthropic's `context_management`
    API parameter. Compaction triggers server-side when input tokens exceed
    the configured threshold.

    Example usage:

    ```python {test="skip"}
    from pydantic_ai import Agent
    from pydantic_ai.models.anthropic import AnthropicCompaction

    agent = Agent(
        'anthropic:claude-sonnet-4-6',
        capabilities=[AnthropicCompaction(token_threshold=100_000)],
    )
    ```
    """

    def __init__(
        self,
        *,
        token_threshold: int = 150_000,
        instructions: str | None = None,
        pause_after_compaction: bool = False,
    ) -> None:
        """Initialize the Anthropic compaction capability.

        Args:
            token_threshold: Compact when input tokens exceed this threshold. Minimum 50,000.
            instructions: Custom instructions for the compaction summarization.
            pause_after_compaction: If `True`, the response will stop after the compaction block
                with `stop_reason='compaction'`, allowing explicit handling.
        """
        self.token_threshold = token_threshold
        self.instructions = instructions
        self.pause_after_compaction = pause_after_compaction

    def get_model_settings(self) -> Callable[[RunContext[AgentDepsT]], ModelSettings]:
        edit: dict[str, Any] = {
            'type': _ANTHROPIC_COMPACT_EDIT_TYPE,
            'trigger': {'type': 'input_tokens', 'value': self.token_threshold},
        }
        if self.pause_after_compaction:
            edit['pause_after_compaction'] = True
        if self.instructions is not None:
            edit['instructions'] = self.instructions

        def resolve(ctx: RunContext[AgentDepsT]) -> ModelSettings:
            # Append our edit to any existing context_management the user may have configured,
            # preserving other fields (not just edits).
            existing_cm: dict[str, Any] = {}
            if ctx.model_settings:
                raw_cm = cast(dict[str, Any], ctx.model_settings).get('anthropic_context_management')
                if isinstance(raw_cm, dict):  # pragma: no branch
                    existing_cm = {**cast(dict[str, Any], raw_cm)}
            existing_edits = cast(list[dict[str, Any]], existing_cm.get('edits', []))
            existing_cm['edits'] = [*existing_edits, edit]
            return cast(ModelSettings, {'anthropic_context_management': existing_cm})

        return resolve

    @classmethod
    def get_serialization_name(cls) -> str | None:
        return 'AnthropicCompaction'


@dataclass
class _MapMessagesContext:
    """The request-wide facts `AnthropicModel._map_message` maps each message against, and what it builds across them."""

    model_request_parameters: ModelRequestParameters
    # Anthropic requires citations on all of a request's documents or none.
    include_citations: bool
    deferred_tools_active: bool
    advisor_active: bool
    bm25_requested: bool
    declared_tool_names: set[str]
    tool_defs_by_name: dict[str, ToolDefinition]
    # If this request doesn't send the same computer use tool, its past calls are sent back as plain `computer` calls.
    sent_native_computer: _computer.NativeComputer | None
    system_prompt_parts: list[str] = field(default_factory=list[str])
    anthropic_messages: list[BetaMessageParam] = field(default_factory=list[BetaMessageParam])
    rendered_tool_additions: set[str] = field(default_factory=set[str])
    # The IDs of calls sent back as toolset calls, whose results name the toolset.
    toolset_computer_call_ids: set[str] = field(default_factory=set[str])


@dataclass
class _MapModelRequestContext:
    """What `AnthropicModel._map_model_request` collects from one `ModelRequest`'s parts before it emits the turns."""

    user_content_params: list[BetaContentBlockParam] = field(default_factory=list[BetaContentBlockParam])
    mid_conversation_system_prompts: list[str] = field(default_factory=list[str])
    request_scoped_prompts: list[str] = field(default_factory=list[str])
    tool_availability_blocks: list[dict[str, Any]] = field(default_factory=list[dict[str, Any]])
    effort_change: AnthropicEffort | None = None
    """The effort a mid-conversation `ModelSettingsDeltaPart` changes to, sent as an effort-only `system` entry."""
    # `CachePoint`s authored after a mid-conversation instruction or a tool availability
    # change, as the number of user blocks that preceded each one. They can't be placed
    # while mapping: both render after this request's user blocks in the `system` entry
    # despite being authored before the marker, so whether they fall inside the boundary
    # depends on whether anything else follows the marker.
    deferred_cache_points: list[tuple[int, Literal['5m', '1h']]] = field(
        default_factory=list[tuple[int, Literal['5m', '1h']]]
    )


def _forced_tool_name(name: str, native_computer: _computer.NativeComputer | None) -> str | None:
    """The name `tool_choice` uses to force a tool, or `None` for the computer toolset, which has no such name."""
    if native_computer is None or name != native_computer.name:
        return name
    return None if native_computer.is_toolset else 'computer'


def _computer_tool_params(
    native_computer: _computer.NativeComputer | None, tool_defs: Mapping[str, ToolDefinition]
) -> list[BetaToolUnionParam]:
    """Anthropic's computer use tool, sent in place of the `computer` tool when that tool is declared."""
    if native_computer is None or native_computer.name not in tool_defs:
        return []
    return [native_computer.tool_param()]


def __getattr__(name: str) -> object:
    if name == 'DEPRECATED_ANTHROPIC_MODELS':
        warnings.warn(
            '`DEPRECATED_ANTHROPIC_MODELS` is deprecated and will be removed in v3, as Pydantic AI no longer uses it. '
            'Keep your own list of retired model ids, from '
            'https://platform.claude.com/docs/en/about-claude/model-deprecations.',
            PydanticAIDeprecationWarning,
            stacklevel=2,
        )
        return frozenset(
            {
                # Retired 2026-04-20
                'claude-3-haiku-20240307',
                # Retired 2026-06-15
                'claude-opus-4-0',
                'claude-opus-4-20250514',
                'claude-sonnet-4-0',
                'claude-sonnet-4-20250514',
            }
        )
    raise AttributeError(f'module {__name__!r} has no attribute {name!r}')
