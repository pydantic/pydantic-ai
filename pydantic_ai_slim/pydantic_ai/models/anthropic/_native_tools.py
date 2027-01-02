"""Mapping native tool blocks between Pydantic AI parts and the Anthropic wire format."""

from __future__ import annotations as _annotations

from collections.abc import Sequence
from dataclasses import replace
from typing import TYPE_CHECKING, Any, Literal, TypeAlias, assert_never, cast, get_args

import pydantic_core
from anthropic.types.beta import (
    BetaAdvisorTool20260301Param,
    BetaAdvisorToolResultBlock,
    BetaBashCodeExecutionToolResultBlock,
    BetaBashCodeExecutionToolResultBlockParam,
    BetaCacheControlEphemeralParam,
    BetaCodeExecutionTool20250825Param,
    BetaCodeExecutionTool20260120Param,
    BetaCodeExecutionToolResultBlock,
    BetaCodeExecutionToolResultBlockContent,
    BetaCodeExecutionToolResultBlockParam,
    BetaCodeExecutionToolResultBlockParamContentParam,
    BetaDirectCaller,
    BetaMCPToolResultBlock,
    BetaMCPToolUseBlock,
    BetaMemoryTool20250818Param,
    BetaRequestMCPServerToolConfigurationParam,
    BetaRequestMCPServerURLDefinitionParam,
    BetaServerToolCaller,
    BetaServerToolCaller20260120,
    BetaServerToolUseBlock,
    BetaServerToolUseBlockParam,
    BetaTextEditorCodeExecutionToolResultBlock,
    BetaTextEditorCodeExecutionToolResultBlockParam,
    BetaToolReferenceBlockParam,
    BetaToolSearchToolResultBlock,
    BetaToolSearchToolResultBlockParam,
    BetaToolSearchToolResultErrorParam,
    BetaToolSearchToolSearchResultBlockParam,
    BetaToolUnionParam,
    BetaWebFetchToolResultBlock,
    BetaWebFetchToolResultBlockParam,
    BetaWebSearchToolResultBlock,
    BetaWebSearchToolResultBlockContent,
    BetaWebSearchToolResultBlockParam,
)
from anthropic.types.beta.beta_advisor_tool_result_block import Content as AdvisorToolResultBlockContent
from anthropic.types.beta.beta_bash_code_execution_tool_result_block import (
    Content as BashCodeExecutionToolResultBlockContent,
)
from anthropic.types.beta.beta_bash_code_execution_tool_result_block_param import (
    Content as BashCodeExecutionToolResultBlockParamContent,
)
from anthropic.types.beta.beta_text_editor_code_execution_tool_result_block import (
    Content as TextEditorCodeExecutionToolResultBlockContent,
)
from anthropic.types.beta.beta_text_editor_code_execution_tool_result_block_param import (
    Content as TextEditorCodeExecutionToolResultBlockParamContent,
)
from pydantic import TypeAdapter

from ... import _utils
from ..._tool_search import TOOL_SEARCH_KIND
from ...exceptions import UserError
from ...messages import (
    ModelMessage,
    ModelRequest,
    NativeToolCallPart,
    NativeToolReturnPart,
    NativeToolSearchCallPart,
    NativeToolSearchReturnPart,
    ToolReturnPart,
    ToolSearchReturnPart,
    UserPromptPart,
)
from ...native_tools import (
    AbstractNativeTool,
    AdvisorTool,
    CodeExecutionTool,
    ComputerTool,
    MCPServerTool,
    WebFetchTool,
    WebSearchTool,
)
from ...native_tools._tool_search import ToolSearchArgs, ToolSearchMatch, ToolSearchTool
from ...profiles.anthropic import AnthropicCodeExecutionToolVersion
from ...tools import ToolDefinition

if TYPE_CHECKING:
    from . import AnthropicModelSettings

_AnthropicCodeExecutionToolName: TypeAlias = Literal[
    'code_execution', 'bash_code_execution', 'text_editor_code_execution'
]


_AnthropicCodeExecutionProviderDetailToolName: TypeAlias = Literal['bash_code_execution', 'text_editor_code_execution']


_ANTHROPIC_CODE_EXECUTION_TOOL_NAMES: tuple[_AnthropicCodeExecutionToolName, ...] = (
    'code_execution',
    'bash_code_execution',
    'text_editor_code_execution',
)


_ANTHROPIC_CODE_EXECUTION_TOOL_NAME_DETAIL = 'anthropic_tool_name'


_ANTHROPIC_SERVER_TOOL_CALLER_DETAIL = 'anthropic_caller'


_CODE_EXECUTING_WEB_TOOL_TYPES = frozenset(
    {'web_search_20260209', 'web_fetch_20260209', 'web_search_20260318', 'web_fetch_20260318'}
)
"""Web tool versions whose `allowed_callers` defaults to code execution, which Anthropic provisions server-side."""

_CODE_EXECUTION_TOOL_TYPES = frozenset(
    f'code_execution_{version}' for version in get_args(AnthropicCodeExecutionToolVersion)
)


def provisions_code_execution(tools: Sequence[BetaToolUnionParam]) -> bool:
    """Whether Anthropic gives a request with these tools a code execution container.

    `CodeExecutionTool` does, and so does a tool that code execution may call: one whose `allowed_callers` names a
    code execution caller, on any version, or one of `_CODE_EXECUTING_WEB_TOOL_TYPES` sent without `allowed_callers`.
    Tools are matched by wire type, since a function tool can have any name.
    """
    return any(
        tool.get('type') in _CODE_EXECUTION_TOOL_TYPES
        or (
            any(caller != 'direct' for caller in tool['allowed_callers'])
            if 'allowed_callers' in tool
            else tool.get('type') in _CODE_EXECUTING_WEB_TOOL_TYPES
        )
        for tool in tools
    )


def open_turn_has_code_execution(messages: Sequence[ModelMessage], provider_name: str) -> bool:
    """Whether the open user turn has already used code execution on this provider.

    The open turn is everything after the last request with a user prompt: the responses to it, and the tool results
    sent back in between. A response used code execution when it has a code execution call, under any of its tool
    names, or a container. Its container and pending calls stay in the turn until the next user prompt.
    """
    for message in reversed(messages):
        if isinstance(message, ModelRequest):
            if any(isinstance(part, UserPromptPart) for part in message.parts):
                return False
        elif message.provider_name == provider_name and (
            (message.provider_details is not None and message.provider_details.get('container_id'))
            or any(
                isinstance(part, NativeToolCallPart) and part.tool_name in _ANTHROPIC_CODE_EXECUTION_TOOL_NAMES
                for part in message.parts
            )
        ):
            return True
    return False


def build_custom_tool_search_replay_blocks(
    request_part: ToolReturnPart, deferred_tools_active: bool, declared_tool_names: set[str]
) -> tuple[list[BetaToolReferenceBlockParam] | None, str | None]:
    """Tool-search replay payload for the Anthropic `tool_result` block.

    Reads the typed [`ToolSearchReturnContent`][pydantic_ai.messages.ToolSearchReturnContent]
    off `part.content` (the local `search_tools` return shape) and unpacks it into:

    * `tool_references`: matched tools, ready to be wrapped in `BetaToolReferenceBlockParam`s.
    * `empty_message`: fallback text to send when there is no reference to send (Anthropic
      rejects an empty `tool_result` content list): the typed return's own message when the
      search matched nothing, or a line naming the matches when none of them is declared on
      this request.

    Returns `(None, None)` when the current request withholds no tool schemas — nothing for a
    reference to unhide — or when this isn't a typed `search_tools` return; the caller then falls
    through to the default text-formatting path. Fires for any active tool-search strategy (default
    native, named native, or custom callable), so cross-provider history (e.g. a prior local turn on
    Google) gets re-shaped into Anthropic's "client-side" tool_search wire when the current turn runs
    on Anthropic. Both flavors live in one helper because the wire shape is the same: `tool_use` +
    `tool_result` with `tool_reference` content blocks.

    `declared_tool_names` filters the references against the tools currently in
    `function_tools` on the wire — Anthropic rejects `tool_reference` entries for
    tools not in the request's `tools` list (e.g. an MCP server that failed to
    register this turn).
    """
    if not deferred_tools_active:
        return None, None
    if not isinstance(request_part, ToolSearchReturnPart):
        return None, None
    refs = [
        BetaToolReferenceBlockParam(tool_name=match['name'], type='tool_reference')
        for match in request_part.discovered_tools
        if match['name'] in declared_tool_names
    ]
    if refs or not request_part.discovered_tools:
        return refs, request_part.message
    # The search matched, but none of its matches is declared on this request: the tool was folded
    # into a code-execution tool, or its toolset failed to produce it this turn. The toolset's
    # no-matches text would tell the model the search found nothing, so name what it found instead.
    names = ', '.join(match['name'] for match in request_part.discovered_tools)
    return refs, f'Discovered tools: {names}. None is declared as a top-level tool in this request.'


def build_code_execution_tool_result_block(
    part: NativeToolReturnPart, tool_use_id: str
) -> (
    BetaCodeExecutionToolResultBlockParam
    | BetaBashCodeExecutionToolResultBlockParam
    | BetaTextEditorCodeExecutionToolResultBlockParam
):
    match get_anthropic_code_execution_tool_name(part):
        case 'code_execution':
            return BetaCodeExecutionToolResultBlockParam(
                tool_use_id=tool_use_id,
                type='code_execution_tool_result',
                content=cast(BetaCodeExecutionToolResultBlockParamContentParam, part.content),
            )
        case 'bash_code_execution':
            return BetaBashCodeExecutionToolResultBlockParam(
                tool_use_id=tool_use_id,
                type='bash_code_execution_tool_result',
                content=cast(BashCodeExecutionToolResultBlockParamContent, part.content),
            )
        case 'text_editor_code_execution':  # pragma: no branch
            return BetaTextEditorCodeExecutionToolResultBlockParam(
                tool_use_id=tool_use_id,
                type='text_editor_code_execution_tool_result',
                content=cast(TextEditorCodeExecutionToolResultBlockParamContent, part.content),
            )


def build_tool_search_replay_block(
    response_part: NativeToolReturnPart, tool_use_id: str, declared_tool_names: set[str]
) -> BetaToolSearchToolResultBlockParam | None:
    """Reconstruct an Anthropic tool-search result block for history replay.

    Reads the cross-provider
    [`ToolSearchReturnContent`][pydantic_ai.messages.ToolSearchReturnContent] off
    `content`, and a search error off `provider_details`, or off a failed return's `content`.
    Returns `None` for a failed return without an error code, which leaves its call unpaired.

    `declared_tool_names` filters references against the tools currently in
    `function_tools` on the wire — Anthropic rejects `tool_reference` entries for
    tools not in the request's `tools` list (e.g. an MCP server that failed to
    register this turn).
    """
    err = response_part.provider_details or {}
    # A failed return also holds the error as its `content`, which is what's left after `UIAdapter.load_messages`
    # reads back AG-UI messages, since those don't carry `provider_details`.
    if response_part.outcome == 'failed' and 'error_code' not in err and _utils.is_str_dict(response_part.content):
        err = response_part.content
    inner: BetaToolSearchToolResultErrorParam | BetaToolSearchToolSearchResultBlockParam
    if err.get('error_code') is not None:
        # `BetaToolSearchToolResultErrorParam` only carries `error_code` (no
        # `error_message`); the parse-time mapper stashes the message for
        # observability but it doesn't make it back onto the wire.
        inner = BetaToolSearchToolResultErrorParam(
            type='tool_search_tool_result_error',
            error_code=err['error_code'],
        )
    elif isinstance(response_part, NativeToolSearchReturnPart):
        tool_refs = [
            BetaToolReferenceBlockParam(tool_name=match['name'], type='tool_reference')
            for match in response_part.discovered_tools
            if match['name'] in declared_tool_names
        ]
        inner = BetaToolSearchToolSearchResultBlockParam(
            type='tool_search_tool_search_result',
            tool_references=tool_refs,
        )
    else:
        return None
    return BetaToolSearchToolResultBlockParam(
        tool_use_id=tool_use_id,
        type='tool_search_tool_result',
        content=inner,
    )


_BUILTIN_TOOL_KIND_BY_SERVER_TOOL_USE_NAME: dict[str, str] = {
    'web_search': WebSearchTool.kind,
    'code_execution': CodeExecutionTool.kind,
    'web_fetch': WebFetchTool.kind,
}


def anthropic_code_execution_tool_provider_details(
    tool_name: _AnthropicCodeExecutionProviderDetailToolName,
) -> dict[str, _AnthropicCodeExecutionProviderDetailToolName]:
    return {_ANTHROPIC_CODE_EXECUTION_TOOL_NAME_DETAIL: tool_name}


def anthropic_caller_provider_details(
    caller: BetaDirectCaller | BetaServerToolCaller | BetaServerToolCaller20260120 | None,
) -> dict[str, Any]:
    # A `direct` caller is the implicit default (the server tool was invoked directly, not from within a
    # code execution tool), so it carries no state worth round-tripping; only non-direct callers (e.g.
    # `code_execution_*`) need to be preserved and re-emitted on replay.
    if caller is None or caller.type == 'direct':
        return {}
    return {_ANTHROPIC_SERVER_TOOL_CALLER_DETAIL: caller.model_dump(mode='json')}


def add_anthropic_caller_param(
    block: BetaServerToolUseBlockParam | BetaWebSearchToolResultBlockParam | BetaWebFetchToolResultBlockParam,
    part: NativeToolCallPart | NativeToolReturnPart,
) -> None:
    if part.provider_details is None:
        return

    caller = part.provider_details.get(_ANTHROPIC_SERVER_TOOL_CALLER_DETAIL)
    if not _utils.is_str_dict(caller):
        return

    # Re-emit whatever caller `anthropic_caller_provider_details` stored. That producer only stores
    # genuine SDK callers, so replaying the stored value as-is keeps the read/write paths symmetric and
    # forward-compatible with new caller types, rather than dropping any not in a hardcoded allow-list.
    block['caller'] = caller  # pyright: ignore[reportGeneralTypeIssues]


def get_anthropic_code_execution_tool_name(
    part: NativeToolCallPart | NativeToolReturnPart,
) -> _AnthropicCodeExecutionToolName:
    if part.provider_details:
        tool_name = part.provider_details.get(_ANTHROPIC_CODE_EXECUTION_TOOL_NAME_DETAIL)
        if isinstance(tool_name, str) and tool_name in _ANTHROPIC_CODE_EXECUTION_TOOL_NAMES:
            return tool_name

    if part.tool_name in ('bash_code_execution', 'text_editor_code_execution'):
        return cast(_AnthropicCodeExecutionToolName, part.tool_name)

    if isinstance(part, NativeToolReturnPart) and _utils.is_str_dict(part.content):
        content_type = part.content.get('type')
        if isinstance(content_type, str):
            if content_type.startswith('bash_code_execution'):
                return 'bash_code_execution'
            elif content_type.startswith('text_editor_code_execution'):
                return 'text_editor_code_execution'

    return 'code_execution'


def map_code_execution_tool(version: AnthropicCodeExecutionToolVersion) -> BetaToolUnionParam:
    match version:
        case '20250825':
            return BetaCodeExecutionTool20250825Param(name='code_execution', type='code_execution_20250825')
        case '20260120':
            return BetaCodeExecutionTool20260120Param(name='code_execution', type='code_execution_20260120')
        case _:
            assert_never(version)


def with_native_memory_tool(
    tools: list[BetaToolUnionParam], declared_function_tools: Sequence[ToolDefinition]
) -> list[BetaToolUnionParam]:
    """Replace the `memory` function tool's definition in `tools` with Anthropic's native memory tool."""
    if 'memory' not in {tool.name for tool in declared_function_tools}:
        raise UserError("Native `MemoryTool` requires a 'memory' tool to be defined.")
    tools = [tool for tool in tools if tool.get('name') != 'memory']
    tools.append(BetaMemoryTool20250818Param(name='memory', type='memory_20250818'))
    return tools


def map_mcp_server_tool(tool: MCPServerTool) -> BetaRequestMCPServerURLDefinitionParam:
    mcp_server_url_definition_param = BetaRequestMCPServerURLDefinitionParam(
        type='url',
        name=tool.id,
        url=tool.url,
    )
    if tool.allowed_tools is not None:  # pragma: no branch
        mcp_server_url_definition_param['tool_configuration'] = BetaRequestMCPServerToolConfigurationParam(
            enabled=bool(tool.allowed_tools),
            allowed_tools=tool.allowed_tools,
        )
    if tool.authorization_token:
        mcp_server_url_definition_param['authorization_token'] = tool.authorization_token
    return mcp_server_url_definition_param


def map_advisor_tool(tool: AdvisorTool) -> BetaAdvisorTool20260301Param:
    param = BetaAdvisorTool20260301Param(type='advisor_20260301', name='advisor', model=tool.model)
    if tool.max_uses is not None:
        param['max_uses'] = tool.max_uses
    if tool.max_tokens is not None:
        param['max_tokens'] = tool.max_tokens
    caching = (tool.provider_settings or {}).get('anthropic', {}).get('caching', tool.caching)
    if caching is not None:
        param['caching'] = BetaCacheControlEphemeralParam(type='ephemeral', ttl=caching)
    return param


def map_server_tool_use_block(item: BetaServerToolUseBlock, provider_name: str) -> NativeToolCallPart:
    tool_args = cast(dict[str, Any], item.input) or None
    if item.name in ('web_search', 'code_execution', 'web_fetch'):
        kind = _BUILTIN_TOOL_KIND_BY_SERVER_TOOL_USE_NAME[item.name]
        part = NativeToolCallPart(
            provider_name=provider_name,
            tool_name=kind,
            args=tool_args,
            tool_call_id=item.id,
            provider_details=anthropic_caller_provider_details(item.caller) or None,
        )
        if item.name == 'code_execution':
            part.otel_metadata = {'code_arg_name': 'code', 'code_arg_language': 'python'}
        return part
    if item.name in ('tool_search_tool_regex', 'tool_search_tool_bm25'):
        # Normalize the wire payload into the cross-provider `{"queries": [...]}` shape
        # carried on the typed call part. bm25 emits `{"query": "..."}`, regex emits
        # `{"pattern": "..."}`. The variant goes on `provider_details` so same-provider
        # replay can pick the original tool name back out.
        normalized_args = normalize_tool_search_args(tool_args, item.name)
        provider_details: dict[str, Any] = {
            'strategy': 'regex' if item.name == 'tool_search_tool_regex' else 'bm25',
            **anthropic_caller_provider_details(item.caller),
            **tool_search_extra_input_provider_details(tool_args, item.name),
        }
        return NativeToolSearchCallPart(
            provider_name=provider_name,
            args=normalized_args,
            tool_call_id=item.id,
            provider_details=provider_details,
        )
    if item.name == 'bash_code_execution':
        return NativeToolCallPart(
            provider_name=provider_name,
            tool_name=CodeExecutionTool.kind,
            args=tool_args,
            tool_call_id=item.id,
            provider_details={
                **anthropic_code_execution_tool_provider_details('bash_code_execution'),
                **anthropic_caller_provider_details(item.caller),
            },
        )
    if item.name == 'text_editor_code_execution':
        return NativeToolCallPart(
            provider_name=provider_name,
            tool_name=CodeExecutionTool.kind,
            args=tool_args,
            tool_call_id=item.id,
            provider_details={
                **anthropic_code_execution_tool_provider_details('text_editor_code_execution'),
                **anthropic_caller_provider_details(item.caller),
            },
        )
    if item.name == 'advisor':
        # The advisor `server_tool_use` block always carries an empty `input` ({}), so `tool_args`
        # is None and `args` stays None on the round-tripped call part.
        return NativeToolCallPart(
            provider_name=provider_name,
            tool_name=AdvisorTool.kind,
            args=tool_args,
            tool_call_id=item.id,
            provider_details=anthropic_caller_provider_details(item.caller) or None,
        )
    assert_never(item.name)


def normalize_tool_search_args(tool_args: dict[str, Any] | None, tool_name: str) -> ToolSearchArgs:
    """Normalize an Anthropic `tool_search_tool_*.input` payload into `ToolSearchArgs`.

    Wire keys differ by variant: bm25 emits `{"query": "..."}`, regex emits
    `{"pattern": "..."}`. Both map to the cross-provider canonical
    `{"queries": [...]}` shape. Used by both the non-streaming `_process_response` path
    (which has the full input at once) and the streaming finalizer (which has only
    accumulated JSON-string deltas to reparse at content_block_stop time).
    """
    wire_key = 'pattern' if tool_name == 'tool_search_tool_regex' else 'query'
    raw = (tool_args or {}).get(wire_key, '')
    queries = [raw] if isinstance(raw, str) else []
    return {'queries': queries}


def tool_search_extra_input_provider_details(tool_args: dict[str, Any] | None, tool_name: str) -> dict[str, Any]:
    """Keep the input fields that `ToolSearchArgs` has no slot for, such as `limit`, for replay.

    Replay has to send the exact input the model gave: a thinking block that follows the search is bound
    to it, and Anthropic rejects the thinking signature if a field is missing.
    """
    wire_key = 'pattern' if tool_name == 'tool_search_tool_regex' else 'query'
    extra_input = {key: value for key, value in (tool_args or {}).items() if key != wire_key}
    return {'extra_input': extra_input} if extra_input else {}


def finalize_streamed_tool_search_call_part(part: NativeToolSearchCallPart) -> NativeToolSearchCallPart:
    """Finalize a streamed tool-search call's args.

    Converts a `NativeToolSearchCallPart` whose `args` accumulated as a JSON string
    (via `BetaInputJSONDelta`) into the canonical dict shape produced by the
    non-streaming path. Already-canonical dict args (typed `ToolSearchArgs`) pass
    through unchanged; `None` finalizes to an empty `queries` list.
    """
    if isinstance(part.args, dict):
        return part
    if isinstance(part.args, str):
        try:
            parsed: dict[str, Any] | None = cast(dict[str, Any], pydantic_core.from_json(part.args))
        except ValueError:  # pragma: no cover
            # Malformed partial args.
            parsed = None
    else:
        parsed = None
    # `map_server_tool_use_block` stashes the variant on `provider_details['strategy']`
    # at content_block_start; map it back to the wire-shape tool name so the variant's
    # input key (`pattern` vs `query`) is honored.
    strategy = (part.provider_details or {}).get('strategy')
    tool_name = 'tool_search_tool_regex' if strategy == 'regex' else 'tool_search_tool_bm25'
    return replace(
        part,
        args=normalize_tool_search_args(parsed, tool_name),
        provider_details={
            **(part.provider_details or {}),
            **tool_search_extra_input_provider_details(parsed, tool_name),
        },
    )


def map_tool_search_tool_result_block(item: BetaToolSearchToolResultBlock, provider_name: str) -> NativeToolReturnPart:
    """Map a tool-search result block into a return part, a [`NativeToolSearchReturnPart`][pydantic_ai.messages.NativeToolSearchReturnPart] on success.

    Writes a cross-provider [`ToolSearchReturnContent`][pydantic_ai.messages.ToolSearchReturnContent] to `content` (no
    provider-shape smuggling). A search error instead becomes a failed
    [`NativeToolReturnPart`][pydantic_ai.messages.NativeToolReturnPart] with the error as `content`. The error
    fields also go on `provider_details`, which keeps them when a Vercel AI round trip turns `content` into text.
    """
    block = item.content
    if block.type == 'tool_search_tool_result_error':
        error = {'error_code': block.error_code, 'error_message': block.error_message}
        return NativeToolReturnPart(
            tool_name=ToolSearchTool.kind,
            content=error,
            tool_call_id=item.tool_use_id,
            tool_kind=TOOL_SEARCH_KIND.id,
            outcome='failed',
            provider_name=provider_name,
            provider_details={**error},
        )
    matches: list[ToolSearchMatch] = [{'name': ref.tool_name} for ref in block.tool_references]
    return NativeToolSearchReturnPart(
        provider_name=provider_name,
        content={'discovered_tools': matches},
        tool_call_id=item.tool_use_id,
    )


web_search_tool_result_content_ta: TypeAdapter[BetaWebSearchToolResultBlockContent] = TypeAdapter(
    BetaWebSearchToolResultBlockContent
)


def map_web_search_tool_result_block(item: BetaWebSearchToolResultBlock, provider_name: str) -> NativeToolReturnPart:
    return NativeToolReturnPart(
        provider_name=provider_name,
        tool_name=WebSearchTool.kind,
        content=web_search_tool_result_content_ta.dump_python(item.content, mode='json'),
        tool_call_id=item.tool_use_id,
        provider_details=anthropic_caller_provider_details(item.caller) or None,
    )


code_execution_tool_result_content_ta: TypeAdapter[BetaCodeExecutionToolResultBlockContent] = TypeAdapter(
    BetaCodeExecutionToolResultBlockContent
)


def map_code_execution_tool_result_block(
    item: BetaCodeExecutionToolResultBlock, provider_name: str
) -> NativeToolReturnPart:
    return NativeToolReturnPart(
        provider_name=provider_name,
        tool_name=CodeExecutionTool.kind,
        content=code_execution_tool_result_content_ta.dump_python(item.content, mode='json'),
        tool_call_id=item.tool_use_id,
    )


bash_code_execution_tool_result_content_ta: TypeAdapter[BashCodeExecutionToolResultBlockContent] = TypeAdapter(
    BashCodeExecutionToolResultBlockContent
)


def map_bash_code_execution_tool_result_block(
    item: BetaBashCodeExecutionToolResultBlock, provider_name: str
) -> NativeToolReturnPart:
    return NativeToolReturnPart(
        provider_name=provider_name,
        tool_name=CodeExecutionTool.kind,
        content=bash_code_execution_tool_result_content_ta.dump_python(item.content, mode='json'),
        tool_call_id=item.tool_use_id,
        provider_details=anthropic_code_execution_tool_provider_details('bash_code_execution'),
    )


text_editor_code_execution_tool_result_content_ta: TypeAdapter[TextEditorCodeExecutionToolResultBlockContent] = (
    TypeAdapter(TextEditorCodeExecutionToolResultBlockContent)
)


def map_text_editor_code_execution_tool_result_block(
    item: BetaTextEditorCodeExecutionToolResultBlock, provider_name: str
) -> NativeToolReturnPart:
    return NativeToolReturnPart(
        provider_name=provider_name,
        tool_name=CodeExecutionTool.kind,
        content=text_editor_code_execution_tool_result_content_ta.dump_python(item.content, mode='json'),
        tool_call_id=item.tool_use_id,
        provider_details=anthropic_code_execution_tool_provider_details('text_editor_code_execution'),
    )


def map_web_fetch_tool_result_block(item: BetaWebFetchToolResultBlock, provider_name: str) -> NativeToolReturnPart:
    return NativeToolReturnPart(
        provider_name=provider_name,
        tool_name=WebFetchTool.kind,
        # Store just the content field (BetaWebFetchBlock) which has {content, type, url, retrieved_at}
        content=item.content.model_dump(mode='json'),
        tool_call_id=item.tool_use_id,
        provider_details=anthropic_caller_provider_details(item.caller) or None,
    )


advisor_tool_result_content_ta: TypeAdapter[AdvisorToolResultBlockContent] = TypeAdapter(AdvisorToolResultBlockContent)


def map_advisor_tool_result_block(item: BetaAdvisorToolResultBlock, provider_name: str) -> NativeToolReturnPart:
    # Store the discriminated content dict verbatim (plaintext, redacted, or error). Round-tripping it
    # unchanged is what lets the server decrypt a redacted advisor result on the next turn — the client
    # can't read it, and no variant needs special-casing.
    return NativeToolReturnPart(
        provider_name=provider_name,
        tool_name=AdvisorTool.kind,
        content=advisor_tool_result_content_ta.dump_python(item.content, mode='json'),
        tool_call_id=item.tool_use_id,
    )


def map_mcp_server_use_block(item: BetaMCPToolUseBlock, provider_name: str) -> NativeToolCallPart:
    return NativeToolCallPart(
        provider_name=provider_name,
        tool_name=':'.join([MCPServerTool.kind, item.server_name]),
        args={
            'action': 'call_tool',
            'tool_name': item.name,
            'tool_args': cast(dict[str, Any], item.input),
        },
        tool_call_id=item.id,
    )


def map_mcp_server_result_block(
    item: BetaMCPToolResultBlock, call_part: NativeToolCallPart | None, provider_name: str
) -> NativeToolReturnPart:
    return NativeToolReturnPart(
        provider_name=provider_name,
        tool_name=call_part.tool_name if call_part else MCPServerTool.kind,
        content=item.model_dump(mode='json', include={'content', 'is_error'}),
        tool_call_id=item.tool_use_id,
    )


def native_tool_is_a_tools_entry(tool: AbstractNativeTool) -> bool:
    """Whether `_add_native_tools` sends this native tool as an entry in the request's `tools`.

    An MCP server goes in `mcp_servers` instead, and a custom tool search strategy is served by the
    `search_tools` function tool, which `function_tools` already carries. A `ComputerTool` replaces the
    `computer` function tool, so it is added to `tools` only when that function tool is declared.
    """
    if isinstance(tool, MCPServerTool | ComputerTool):
        return False
    return not (isinstance(tool, ToolSearchTool) and tool.strategy == 'custom')


def code_execution_may_call_web_tools(supports_dynamic_filtering: bool, model_settings: AnthropicModelSettings) -> bool:
    """Whether code execution may call the web tools.

    Models with dynamic filtering allow it by default. Without it, the web tools are called directly unless
    `anthropic_web_tools_allowed_callers` names a code execution caller.
    """
    allowed_callers = model_settings.get('anthropic_web_tools_allowed_callers') or []
    return supports_dynamic_filtering or any(caller != 'direct' for caller in allowed_callers)
