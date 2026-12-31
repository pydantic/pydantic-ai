"""The live Claude Code sessions behind `ClaudeAgentProvider`'s in-memory Messages API transport.

`AnthropicModel` builds each request as usual and sends it to an `httpx2` transport that never opens a socket. The
transport hands the request to a Claude Code process, started through the Claude Agent SDK with the user's own,
unmodified `claude` login, and turns the raw Messages API stream events the SDK reports back into the
server-sent events `AnthropicModel` decodes.

Each conversation keeps one session while a lease is held (an agent run, or an outer `async with` on the model,
provider or agent), so Claude Code's prompt cache stays warm: a request that continues the session's history only
sends what's new. A request with any other history, instructions, tools or settings starts a new session and replays
the history into it, so correctness never depends on the session that's kept.

The model's function tools reach Claude Code as tools of an in-process MCP server. Claude Code calls them one at a
time after the model's response ends; each call waits until the next request carries its result, so the turn
continues in the same process. Claude Code's own tools, settings files, skills, MCP servers and connectors are off,
except its `WebSearch` tool for a request with a `WebSearchTool`.
"""

from __future__ import annotations as _annotations

import asyncio
import hashlib
import json
import logging
import math
import os
import tempfile
import time
from collections.abc import AsyncGenerator, AsyncIterator, Callable, Collection, Iterator, Mapping, Sequence
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Annotated, Literal, NotRequired, cast

import anyio
import httpx2
from pydantic import BaseModel, ConfigDict, Field, JsonValue, StringConstraints, TypeAdapter, ValidationError
from typing_extensions import TypedDict

from .. import __version__
from ._claude_agent_mcp import (
    CLAUDE_CODE_WEB_SEARCH,
    MCP_PREFIX,
    ResponseEvents,
    replay_blocks,
    server_and_tool,
    tool_name_server,
)

try:
    from anthropic.types.beta import (
        BetaContentBlockParam,
        BetaInputJSONDelta,
        BetaMessageParam,
        BetaRawContentBlockDelta,
        BetaRawContentBlockDeltaEvent,
        BetaRawContentBlockStartEvent,
        BetaRawContentBlockStopEvent,
        BetaRawMessageDeltaEvent,
        BetaRawMessageStreamEvent,
        BetaSignatureDelta,
        BetaTextDelta,
        BetaThinkingDelta,
    )
    from claude_agent_sdk import (
        AssistantMessage,
        ClaudeAgentOptions,
        ClaudeSDKClient,
        ClaudeSDKError,
        HookContext,
        HookInput,
        HookJSONOutput,
        HookMatcher,
        McpSdkServerConfig,
        Message,
        RateLimitEvent,
        ResultError,
        ResultMessage,
        StreamEvent,
        ToolResultBlock,
        Transport,
        UserMessage,
    )
    from claude_agent_sdk.types import EffortLevel, SystemPromptFile
    from mcp.server import Server, ServerRequestContext
    from mcp.types import CallToolRequestParams, CallToolResult, ListToolsResult, PaginatedRequestParams, Tool

    from ..models.anthropic._message_passes import drop_unpaired_native_tool_calls
except ImportError as _import_error:
    raise ImportError(
        'Please install `claude-agent-sdk` to use the Claude Agent provider, '
        'you can use the `claude-agent` optional group — `pip install "pydantic-ai-slim[claude-agent]"`'
    ) from _import_error

__all__ = (
    'ClaudeCodeSessions',
    'ClaudeCodeTransport',
    'BETAS_HEADER',
    'CONFIG_DIR_HEADER',
    'CONVERSATION_HEADER',
    'INHERIT_MCP_SERVERS_HEADER',
    'KEEP_TRANSCRIPTS_HEADER',
    'MIDTURN_SYSTEM_TEXT_HEADER',
)

CONFIG_DIR_HEADER = 'x-pydantic-ai-claude-agent-config-dir'

CONVERSATION_HEADER = 'x-pydantic-ai-conversation-id'
"""Carries the request's `conversation_id` from `ClaudeAgentModel` to the transport. It never leaves the process."""

INHERIT_MCP_SERVERS_HEADER = 'x-pydantic-ai-claude-agent-inherit-mcp-servers'
"""Carries `claude_agent_inherit_mcp_servers`, as JSON, from `ClaudeAgentModel` to the transport, like the above."""

KEEP_TRANSCRIPTS_HEADER = 'x-pydantic-ai-claude-agent-keep-transcripts'
"""Carries `claude_agent_keep_transcripts` from `ClaudeAgentModel` to the transport, like the above."""

MIDTURN_SYSTEM_TEXT_HEADER = 'x-pydantic-ai-claude-agent-midturn-system-text'
"""Carries the exact count of system-voice text blocks (`_SystemTextPart` and framework-added `UserPromptPart`s)
beside tool returns in the trailing request(s), so the session attaches only those blocks via `PostToolUse` /
`PostToolUseFailure` `additionalContext` without escalating user or tool text to system authority. Never leaves the
process."""

BETAS_HEADER = 'x-pydantic-ai-claude-agent-betas'
"""Carries `anthropic_betas`, comma-separated, from `ClaudeAgentModel` to the transport, like the above."""

_MCP_SERVER = 'pydantic_ai'
_TOOL_PREFIX = f'mcp__{_MCP_SERVER}__'

_logger = logging.getLogger('pydantic_ai')


def _log_stderr(line: str) -> None:
    """Log a line Claude Code wrote to stderr."""
    _logger.debug('Claude Code: %s', line)


_MAX_SESSIONS = 8
"""Live sessions kept per provider; the least recently used idle one is closed to make room for another."""

_MAX_FORK_POINTS = 256
"""Finished answers a provider remembers the transcript entry of, so a new session can fork from one."""

# Claude Code's inline cap for hook `additionalContext` in JS UTF-16 code units
# (https://code.claude.com/docs/en/hooks, verified on Claude Code 2.1.328: 10,000 UTF-16 code units are sent
# verbatim; 10,001 — including 5,002-char astral strings — are truncated to a `<persisted-output>` preview pointing
# to a file that this provider's disabled tools cannot read).
_MAX_ADDITIONAL_CONTEXT_UTF16_UNITS = 10_000

PROMPT_CACHE_TTL_MINUTES = 5

_ENV = {
    # Claude Code prefers an API key, a replacement for the Anthropic API or a cloud provider from the environment over
    # the user's login. Those are usually set for other providers, and would bill the API, or send the login's token to
    # the replacement, instead. Network proxies (`HTTPS_PROXY` and the like) are used as by any other program.
    **dict.fromkeys(
        (
            'ANTHROPIC_API_KEY',
            'ANTHROPIC_AUTH_TOKEN',
            'ANTHROPIC_BASE_URL',
            # Headers set for another Anthropic API client, which may carry its credentials.
            'ANTHROPIC_CUSTOM_HEADERS',
            # A Unix socket Claude Code would send its API traffic through instead of the network.
            'ANTHROPIC_UNIX_SOCKET',
            'CLAUDE_CODE_API_KEY_FILE_DESCRIPTOR',
            # A profile or workload identity of the `ant` CLI's, which Claude Code also prefers over the login.
            'ANTHROPIC_PROFILE',
            'ANTHROPIC_IDENTITY_TOKEN',
            'ANTHROPIC_IDENTITY_TOKEN_FILE',
            'ANTHROPIC_FEDERATION_RULE_ID',
            'CLAUDE_CODE_USE_BEDROCK',
            'CLAUDE_CODE_USE_VERTEX',
            'CLAUDE_CODE_USE_FOUNDRY',
            'CLAUDE_CODE_USE_GATEWAY',
            'CLAUDE_CODE_USE_MANTLE',
            'CLAUDE_CODE_USE_ANTHROPIC_AWS',
            'CLAUDE_CODE_USE_ANTHROPIC_GOOGLE_CLOUD',
        ),
        '',
    ),
    # No session titles or other side requests that draw on the user's plan.
    'CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC': '1',
    # No `@file` expansion, turn-start attachments, CLAUDE.md files, memory, or compaction of the history we sent.
    # Verified for the Claude Code the SDK bundles; an older one may ignore this, and then expand `@file` mentions.
    'CLAUDE_CODE_DISABLE_ATTACHMENTS': '1',
    'CLAUDE_CODE_DISABLE_CLAUDE_MDS': '1',
    'CLAUDE_CODE_DISABLE_AUTO_MEMORY': '1',
    # No transcript under `~/.claude/projects/` unless `claude_agent_keep_transcripts` asks for one: a session is sent
    # its history, so nothing reads it back (verified: with this, Claude Code writes none).
    'CLAUDE_CODE_SKIP_PROMPT_HISTORY': '1',
    # No telemetry. `CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC` turns it off too; this is its documented opt-out.
    'DISABLE_TELEMETRY': '1',
    'DISABLE_AUTO_COMPACT': '1',
    'DISABLE_COMPACT': '1',
    # Pydantic AI retries a failed request itself, as `max_retries` says (verified: with this, a 529 is sent once).
    'CLAUDE_CODE_MAX_RETRIES': '0',
    # Claude Code writes 1-hour cache entries on a plan by default, which cost more than they save when an agent's
    # requests come minutes apart; 5 minutes matches what the `anthropic` provider asks for.
    'CLAUDE_CODE_PROMPT_CACHE_TTL': f'{PROMPT_CACHE_TTL_MINUTES}m',
    # Never switch to another model or a non-streaming request behind the model's back.
    'CLAUDE_CODE_DISABLE_REFUSAL_FALLBACK': '1',
    'CLAUDE_CODE_DISABLE_NONSTREAMING_FALLBACK': '1',
    # A tool call waits for the next request, which can take as long as the tool runs; results aren't truncated.
    'MCP_TOOL_TIMEOUT': str(24 * 60 * 60 * 1000),
    'MAX_MCP_OUTPUT_TOKENS': str(10_000_000),
}

_RUN_ENDED: dict[str, JsonValue] = {
    'content': [{'type': 'text', 'text': 'The run ended before this tool call got a result.'}],
    'is_error': True,
}
"""What a tool call still waiting for its result gets when its session closes, such as the output tool's last call."""

_ERROR_STATUS: Mapping[str, tuple[int, str]] = {
    'authentication_failed': (401, 'authentication_error'),
    'billing_error': (402, 'billing_error'),
    'rate_limit': (429, 'rate_limit_error'),
    'invalid_request': (400, 'invalid_request_error'),
    'server_error': (500, 'api_error'),
    'unknown': (500, 'api_error'),
}


class ClaudeCodeMcpServerNotFound(Exception):
    """`claude_agent_inherit_mcp_servers` names an MCP server Claude Code doesn't have."""

    def __init__(self, unknown: list[str], known: list[str]) -> None:
        self.unknown, self.known = unknown, known


class ClaudeCodeExited(Exception):
    """Claude Code's process ended while a session was waiting on it."""


class _Tool(BaseModel):
    model_config = ConfigDict(extra='ignore')

    name: str
    description: str = ''
    input_schema: dict[str, JsonValue]
    # Claude Code offers function tools over MCP, which has no strict mode. `ClaudeAgentModel` leaves `strict` out; a
    # request from another model that sets it is refused rather than run without it.
    strict: Literal[False] | None = None


class _WebSearchTool(BaseModel):
    """Anthropic's web search tool, which `AnthropicModel` declares for a `WebSearchTool`.

    Claude Code's own replaces it.
    """

    model_config = ConfigDict(extra='ignore')

    type: Annotated[str, StringConstraints(pattern=r'^web_search_')]
    # Claude Code's `WebSearch` can't apply these, so a request that sets one is refused rather than run unrestricted.
    allowed_domains: None = None
    blocked_domains: None = None
    max_uses: None = None
    # Claude Code's `WebSearch` is called by the model directly, so a request that lets only code execution call it is
    # refused.
    allowed_callers: list[Literal['direct']] | None = None


class _TextBlock(BaseModel):
    model_config = ConfigDict(extra='ignore')

    text: str


class _TaskBudget(BaseModel):
    model_config = ConfigDict(extra='ignore')

    total: int
    """Claude Code takes only the total; `ClaudeAgentModel` warns about a `remaining`."""


class _OutputFormat(BaseModel):
    model_config = ConfigDict(extra='ignore')

    schema_: dict[str, JsonValue] = Field(alias='schema')


class _OutputConfig(BaseModel):
    model_config = ConfigDict(extra='ignore')

    effort: EffortLevel | None = None
    task_budget: _TaskBudget | None = None
    format: _OutputFormat | None = None
    """The JSON schema of native output, which Claude Code takes as a flag when it starts."""


class _Message(BaseModel):
    model_config = ConfigDict(extra='ignore')

    role: Literal['user', 'assistant']
    content: list[dict[str, JsonValue]]

    def blocks(self) -> list[dict[str, JsonValue]]:
        """The content blocks, without the cache breakpoints Claude Code places itself."""
        return [_without_cache_control(block) for block in self.content]


class _ThinkingAdaptive(TypedDict):
    type: Literal['adaptive']
    display: NotRequired[Literal['summarized', 'omitted']]


class _ThinkingEnabled(TypedDict):
    type: Literal['enabled']
    budget_tokens: int
    display: NotRequired[Literal['summarized', 'omitted']]


class _ThinkingDisabled(TypedDict):
    type: Literal['disabled']


_ThinkingConfig = _ThinkingAdaptive | _ThinkingEnabled | _ThinkingDisabled
"""The SDK's `ThinkingConfig`, as `typing_extensions` TypedDicts, which Pydantic validates on Python 3.11."""


class _ToolChoice(BaseModel):
    model_config = ConfigDict(extra='ignore')

    type: str


class _MessagesRequest(BaseModel):
    """The parts of a Messages API request body that a Claude Code session can honor.

    Any other field is refused rather than ignored, so a setting Claude Code can't apply is never dropped silently.
    The refusal names the fields but not their values, which can hold the conversation.
    """

    model_config = ConfigDict(extra='forbid', hide_input_in_errors=True)

    model: str
    max_tokens: int
    messages: list[_Message]
    system: str | list[_TextBlock] | None = None
    tools: list[_Tool | _WebSearchTool] = []
    tool_choice: _ToolChoice | None = None
    thinking: _ThinkingConfig | None = None
    """Claude Code takes only the thinking configs it has a CLI flag for: a request with another can't be served."""
    output_config: _OutputConfig | None = None
    stream: bool = False
    inherit_mcp_servers: bool | list[str] = False
    """`claude_agent_inherit_mcp_servers`, from its header: the user's own MCP servers Claude Code may bring."""
    config_dir: str | None = None
    """`claude_agent_config_dir`, from its header."""
    keep_transcripts: bool = False
    """`claude_agent_keep_transcripts`, from its header."""
    betas: tuple[str, ...] = ()
    """`anthropic_betas`, from its header."""

    @property
    def output_schema(self) -> dict[str, JsonValue] | None:
        """The JSON schema of native output, if the request asks for it."""
        return self.output_config.format.schema_ if self.output_config and self.output_config.format else None

    @property
    def calls_tools(self) -> bool:
        """Whether the model may call tools: not when `tool_choice` says so, as Claude Code has no such setting."""
        return self.tool_choice is None or self.tool_choice.type != 'none'

    @property
    def callable_tools(self) -> list[_Tool]:
        return [tool for tool in self.tools if isinstance(tool, _Tool)] if self.calls_tools else []

    @property
    def searches_web(self) -> bool:
        """Whether the model may search the web, with Claude Code's own `WebSearch` tool."""
        return self.calls_tools and any(isinstance(tool, _WebSearchTool) for tool in self.tools)

    @property
    def inherited_servers(self) -> bool | list[str]:
        """The user's own MCP servers the session brings: none when the model may call no tools."""
        return self.inherit_mcp_servers if self.calls_tools else False


_HEADER_FIELDS = frozenset({'inherit_mcp_servers', 'keep_transcripts', 'betas', 'config_dir'})
SERVED_REQUEST_FIELDS = frozenset(_MessagesRequest.model_fields) - _HEADER_FIELDS
"""The request body fields a Claude Code session honors; the others on `_MessagesRequest` come from headers."""


_stream_event_ta: TypeAdapter[BetaRawMessageStreamEvent] = TypeAdapter(BetaRawMessageStreamEvent)
_inherit_ta: TypeAdapter[bool | list[str]] = TypeAdapter(bool | list[str])
_tool_result_content_ta: TypeAdapter[str | list[dict[str, JsonValue]]] = TypeAdapter(str | list[dict[str, JsonValue]])


def _without_cache_control(block: dict[str, JsonValue]) -> dict[str, JsonValue]:
    block = {key: value for key, value in block.items() if key != 'cache_control'}
    content = block.get('content')
    if isinstance(content, list):
        block['content'] = [_without_cache_control(item) if isinstance(item, dict) else item for item in content]
    return block


@dataclass(frozen=True)
class _SessionConfig:
    """What a Claude Code process fixes when it starts: a request that differs needs a new session."""

    model: str
    system_prompt: str
    tools: str
    thinking: str
    effort: EffortLevel | None
    task_budget: int | None
    max_tokens: int
    inherit_mcp_servers: str
    keep_transcripts: bool
    config_dir: str | None
    betas: tuple[str, ...]
    output_schema: str | None
    web_search: bool

    @classmethod
    def of(cls, request: _MessagesRequest) -> _SessionConfig:
        system = request.system
        system_prompt = system if isinstance(system, str) else '\n\n'.join(block.text for block in system or [])
        return cls(
            model=request.model,
            system_prompt=system_prompt,
            tools=json.dumps([tool.model_dump() for tool in request.callable_tools], sort_keys=True),
            thinking=json.dumps(request.thinking, sort_keys=True),
            effort=request.output_config.effort if request.output_config else None,
            task_budget=request.output_config.task_budget.total
            if request.output_config and request.output_config.task_budget
            else None,
            max_tokens=request.max_tokens,
            inherit_mcp_servers=json.dumps(request.inherited_servers),
            keep_transcripts=request.keep_transcripts,
            config_dir=request.config_dir,
            betas=request.betas,
            output_schema=json.dumps(request.output_schema, sort_keys=True) if request.output_schema else None,
            web_search=request.searches_web,
        )


@dataclass(frozen=True)
class ClaudeCodeOptions:
    """How `ClaudeAgentProvider` starts Claude Code."""

    cli_path: str | Path | None = None
    cwd: str | Path | None = None


_PROJECTED_FIELDS = frozenset(
    {'type', 'text', 'thinking', 'data', 'id', 'name', 'input', 'server_name', 'tool_use_id', 'is_error', 'content'}
)


def _response_projection(blocks: Sequence[Mapping[str, JsonValue]]) -> list[dict[str, JsonValue]]:
    """What has to match for a response in the request's history to be the one the session produced.

    Signatures and citations are left out, and so are empty text blocks, which a stored response may drop.
    """
    return [
        {
            key: _content_projection(value) if key == 'content' else value
            for key, value in block.items()
            if key in _PROJECTED_FIELDS
        }
        for block in blocks
        if block.get('type') != 'text' or block.get('text')
    ]


def _content_projection(content: JsonValue) -> JsonValue:
    """A result's content, compared by its text and its links: an edited or redacted result is a different history."""
    blocks = content if isinstance(content, list) else [content]
    return [
        {key: block.get(key) for key in ('type', 'text', 'url', 'title', 'error_code')}
        if isinstance(block, dict)
        else block
        for block in blocks
    ]


def _mcp_content(content: JsonValue) -> list[JsonValue] | None:
    """A `tool_result` block's content as MCP tool content, or `None` when MCP can't carry it."""
    items = _tool_result_content_ta.validate_python(content)
    if isinstance(items, str):
        return [{'type': 'text', 'text': items}]
    result: list[JsonValue] = []
    for item in items:
        source = item.get('source')
        if item.get('type') == 'text':
            result.append({'type': 'text', 'text': item.get('text')})
        elif item.get('type') == 'image' and isinstance(source, dict) and source.get('type') == 'base64':
            result.append({'type': 'image', 'data': source.get('data'), 'mimeType': source.get('media_type')})
        else:  # pragma: no cover
            # Such as an image by URL, which MCP has no form for. `ClaudeAgentModel` downloads a tool's image or sends a
            # note in its place, and only it keeps a session to continue, so this guards against a new kind of block.
            return None
    return result


def _sse(event: Mapping[str, JsonValue]) -> bytes:
    return f'event: {event["type"]}\ndata: {json.dumps(event)}\n\n'.encode()


def _stream_error(message: str, error_type: str = 'api_error') -> bytes:
    return _sse({'type': 'error', 'error': {'type': error_type, 'message': message}})


def _error_response(
    status: int, error_type: str, message: str, retry_after: float | None = None, *, retry: bool = True
) -> httpx2.Response:
    headers = {'retry-after': str(math.ceil(retry_after))} if retry_after is not None else {}
    if not retry:
        headers['x-should-retry'] = 'false'
    body = {'type': 'error', 'error': {'type': error_type, 'message': message}}
    return httpx2.Response(status, json=body, headers=headers)


@dataclass(eq=False)
class _Turn:
    """What the session saw of the response it's streaming, for the next request to continue from."""

    blocks: list[dict[str, JsonValue]] = field(default_factory=list[dict[str, JsonValue]])
    pieces: dict[tuple[int, str], list[str]] = field(default_factory=dict[tuple[int, str], list[str]])
    """The streamed text of each block's field, joined once the block stops."""
    stop_reason: str | None = None
    hookable_tool_use_ids: set[str] = field(default_factory=set[str])
    """IDs of tool calls whose raw Claude Code tool name starts with `_TOOL_PREFIX` and can trigger our post-tool hook."""
    fork_point: _ForkPoint | None = None
    """The transcript entry of the turn's last message, which Claude Code reports as each message ends."""
    complete: bool = True
    """Whether every event was understood, so the blocks are what the next request continues from."""

    def record(self, raw_event: dict[str, JsonValue]) -> None:
        if not self.complete:
            # The block indexes no longer line up with what was recorded.
            return
        try:
            event = _stream_event_ta.validate_python(raw_event)
        except ValidationError:
            # An event from a newer Claude Code than the `anthropic` package knows; `AnthropicModel` still reads it,
            # but the next request is replayed into a new session rather than continued from a partial record.
            self.complete = False
            return
        if isinstance(event, BetaRawContentBlockStartEvent):
            self.blocks.append(event.content_block.model_dump(mode='json', exclude_none=True))
        elif isinstance(event, BetaRawContentBlockDeltaEvent):
            self._apply_delta(self.blocks[event.index], event.index, event.delta)
        elif isinstance(event, BetaRawContentBlockStopEvent):
            self._finish_block(event.index)
        elif isinstance(event, BetaRawMessageDeltaEvent):
            self.stop_reason = event.delta.stop_reason

    def _finish_block(self, index: int) -> None:
        block = self.blocks[index]
        for key in ('text', 'thinking'):
            if (pieces := self.pieces.pop((index, key), None)) is not None:
                block[key] = f'{block.get(key, "")}{"".join(pieces)}'
        if (raw := self.pieces.pop((index, 'input'), None)) is not None:
            joined = ''.join(raw)
            block['input'] = json.loads(joined) if joined else {}

    def _apply_delta(self, block: dict[str, JsonValue], index: int, delta: BetaRawContentBlockDelta) -> None:
        if isinstance(delta, BetaTextDelta):
            self.pieces.setdefault((index, 'text'), []).append(delta.text)
        elif isinstance(delta, BetaThinkingDelta):
            self.pieces.setdefault((index, 'thinking'), []).append(delta.thinking)
        elif isinstance(delta, BetaSignatureDelta):
            block['signature'] = delta.signature
        elif isinstance(delta, BetaInputJSONDelta):  # pragma: no branch
            # Citation deltas don't reach the blocks the next request continues from: Claude Code's tools are off.
            self.pieces.setdefault((index, 'input'), []).append(delta.partial_json)

    @property
    def tool_use_ids(self) -> list[str]:
        return [str(block['id']) for block in self.blocks if block.get('type') == 'tool_use']


@dataclass(eq=False)
class _Session:
    """One Claude Code process and what it has seen of one conversation."""

    config: _SessionConfig
    loop: asyncio.AbstractEventLoop
    client: ClaudeSDKClient = field(init=False)
    messages: AsyncIterator[Message] = field(init=False)
    seen: list[_Message] = field(default_factory=list[_Message])
    """The history of the request the session last answered, followed by its answer once that has ended."""
    conversation_id: str | None = None
    """The conversation of the request the session last answered."""
    awaiting_results: list[str] = field(default_factory=list[str])
    """The tool calls of the last response, which wait for their results in the next request."""
    hookable_results: set[str] = field(default_factory=set[str])
    """Awaiting tool calls whose raw tool name matches `^mcp__pydantic_ai__` and can trigger `post_tool_use`."""
    results: dict[str, asyncio.Future[dict[str, JsonValue]]] = field(
        default_factory=dict[str, 'asyncio.Future[dict[str, JsonValue]]']
    )
    claims: dict[str, list[str]] = field(default_factory=dict[str, list[str]])
    """The IDs of the tool calls Claude Code is about to make, by tool name and arguments."""
    busy: bool = False
    broken: bool = False
    last_used: float = field(default_factory=time.monotonic)
    allowed_servers: frozenset[str] | None = None
    """The user's own MCP servers whose tools Claude Code may run, by their names in its tool names; `None` for all."""
    server_names: dict[str, str] = field(default_factory=dict[str, str])
    """The configured name of each of the user's own MCP servers, by its name in Claude Code's tool names."""
    external_calls: set[str] = field(default_factory=set[str])
    """The IDs of the tool calls Claude Code ran itself."""
    web_searches: set[str] = field(default_factory=set[str])
    """The IDs of those that are web searches."""
    offered_servers: list[str] = field(default_factory=list[str])
    """The configured names of the user's own MCP servers the session offers."""
    pending_results: list[ToolResultBlock] = field(default_factory=list[ToolResultBlock])
    """Results of Claude Code's own tool calls that came after the response with the call had ended."""
    pending_additional_context: str | None = None
    """`<system>`-framed mid-turn text to attach via the next `PostToolUse` / `PostToolUseFailure` hook."""
    pending_context_tool_ids: set[str] = field(default_factory=set[str])
    """Tool call IDs in the current batch eligible to consume `pending_additional_context`."""
    system_prompt_file: str = field(init=False)
    """The file Claude Code reads the system prompt from, which is removed when the session closes."""

    def result(self, tool_use_id: str) -> asyncio.Future[dict[str, JsonValue]]:
        if (future := self.results.get(tool_use_id)) is None:
            future = self.results[tool_use_id] = self.loop.create_future()
        return future

    async def pre_tool_use(
        self, input_data: HookInput, tool_use_id: str | None, context: HookContext
    ) -> HookJSONOutput:
        """Remember which call the MCP handler about to run belongs to, as MCP doesn't tell it."""
        # The SDK calls this hook for `PreToolUse` only, and Claude Code's `PreToolUse` input always has the call's ID.
        assert tool_use_id is not None and input_data['hook_event_name'] == 'PreToolUse'
        key = _claim_key(input_data['tool_name'], input_data['tool_input'])
        self.claims.setdefault(key, []).append(tool_use_id)
        return {'hookSpecificOutput': {'hookEventName': 'PreToolUse', 'permissionDecision': 'allow'}}

    async def post_tool_use(
        self, input_data: HookInput, tool_use_id: str | None, context: HookContext
    ) -> HookJSONOutput:
        """Attach pending `<system>`-framed mid-turn text to the running turn via `additionalContext`.

        Claude Code (`PostToolUse` / `PostToolUseFailure` hooks,
        https://code.claude.com/docs/en/hooks#posttooluse) sends `additionalContext` in a `role: "system"` message
        right after the batch's `tool_result` blocks (`"PostToolUse:<tool> hook additional context: ..."`, verified
        against Claude Code 2.1.328), keeping the live session and prompt cache prefix intact without attributing the
        text to the user.
        """
        hook_event = input_data['hook_event_name']
        assert hook_event in ('PostToolUse', 'PostToolUseFailure')
        if (additional := self.pending_additional_context) is None or tool_use_id not in self.pending_context_tool_ids:
            return {}
        self.pending_additional_context = None
        self.pending_context_tool_ids = set()
        if hook_event == 'PostToolUse':
            return {'hookSpecificOutput': {'hookEventName': 'PostToolUse', 'additionalContext': additional}}
        return {'hookSpecificOutput': {'hookEventName': 'PostToolUseFailure', 'additionalContext': additional}}

    async def pre_external_tool_use(
        self, input_data: HookInput, tool_use_id: str | None, context: HookContext
    ) -> HookJSONOutput:
        """Let Claude Code run a tool of one of the user's own MCP servers that the model may use."""
        assert input_data['hook_event_name'] == 'PreToolUse'
        if (external := server_and_tool(input_data['tool_name'], _TOOL_PREFIX)) is None:
            return {}
        if self.allowed_servers is not None and external[0] not in self.allowed_servers:
            reason = 'This MCP server is not one of `claude_agent_inherit_mcp_servers`.'
            return {
                'hookSpecificOutput': {
                    'hookEventName': 'PreToolUse',
                    'permissionDecision': 'deny',
                    'permissionDecisionReason': reason,
                }
            }
        return {'hookSpecificOutput': {'hookEventName': 'PreToolUse', 'permissionDecision': 'allow'}}

    def external_result(self, message: Message) -> list[ToolResultBlock]:
        """The results in `message` of tool calls Claude Code ran itself."""
        if not isinstance(message, UserMessage) or not isinstance(message.content, list):
            return []
        return [
            block
            for block in message.content
            if isinstance(block, ToolResultBlock) and block.tool_use_id in self.external_calls
        ]

    def server(self, tools: list[_Tool]) -> McpSdkServerConfig:
        """The agent's tools as an MCP server, which hands each call to the agent to run and validate.

        Not the Agent SDK's `create_sdk_mcp_server`, which validates arguments itself with `jsonschema`: that
        fetches a schema's remote references, and a `pattern` can take it exponential time.
        """
        listed = ListToolsResult(
            tools=[Tool(name=tool.name, description=tool.description, input_schema=tool.input_schema) for tool in tools]
        )

        async def list_tools(ctx: ServerRequestContext, params: PaginatedRequestParams | None) -> ListToolsResult:
            return listed

        async def call_tool(ctx: ServerRequestContext, params: CallToolRequestParams) -> CallToolResult:
            arguments = params.arguments or {}
            tool_use_id = self.claims[_claim_key(f'{_TOOL_PREFIX}{params.name}', arguments)].pop(0)
            return CallToolResult.model_validate(await self.result(tool_use_id))

        server = Server(_MCP_SERVER, on_list_tools=list_tools, on_call_tool=call_tool)
        return McpSdkServerConfig(type='sdk', name=_MCP_SERVER, instance=server)

    def continuation(self, messages: list[_Message]) -> _Message | None:
        """The new user message, when `messages` is the session's history followed by one; otherwise `None`."""
        seen = self.seen
        if len(messages) != len(seen) + 1 or messages[-1].role != 'user':
            return None
        for sent, now in zip(seen[:-1], messages[: len(seen) - 1]):
            if sent.role != now.role or sent.blocks() != now.blocks():
                return None
        answer, now = seen[-1], messages[len(seen) - 1]
        if now.role != 'assistant' or _response_projection(answer.blocks()) != _response_projection(now.blocks()):
            return None
        return messages[-1]

    async def send(self, message: _Message, *, midturn_system_text_count: int) -> bool:
        """Continue the session with a new user message. Returns `False` when it can't be sent incrementally."""
        blocks = message.blocks()
        if self.awaiting_results:
            return await self._send_tool_results(blocks, midturn_system_text_count=midturn_system_text_count)
        # Claude Code reports the end of a turn after its response ends.
        self.pending_additional_context = None
        self.pending_context_tool_ids = set()
        await self.read_result()
        await self.client.query(_one_frame(_frame('user', blocks)))
        return True

    async def _send_tool_results(self, blocks: list[dict[str, JsonValue]], *, midturn_system_text_count: int) -> bool:
        split = _split_tool_result_blocks(blocks, allow_text=bool(midturn_system_text_count))
        if split is None:
            return False
        results, extra = split
        hookable = set(results) & self.hookable_results
        if (
            len(results) + len(extra) != len(blocks)
            or set(results) != set(self.awaiting_results)
            or len(extra) != midturn_system_text_count
            or (extra and set(results) != hookable)
        ):
            return False
        additional_context = '\n'.join(str(block.get('text', '')) for block in extra) if extra else None
        if (
            additional_context is not None
            and len(additional_context.encode('utf-16-le')) > _MAX_ADDITIONAL_CONTEXT_UTF16_UNITS * 2
        ):
            return False
        mcp_results: dict[str, dict[str, JsonValue]] = {}
        for tool_use_id, block in results.items():
            if (content := _mcp_content(block.get('content', ''))) is None:  # pragma: no cover
                return False
            mcp_results[tool_use_id] = {'content': content, 'is_error': bool(block.get('is_error'))}
        self.pending_additional_context = additional_context
        self.pending_context_tool_ids = hookable if additional_context is not None else set()
        for tool_use_id, mcp_result in mcp_results.items():
            self.result(tool_use_id).set_result(mcp_result)
        self.awaiting_results = []
        self.hookable_results = set()
        return True

    async def replay(self, messages: list[_Message]) -> None:
        """Send a new session the request's history, all of it but the last message without querying the model."""
        # Only the session that made a native call can still deliver its result. `seen` keeps the call, so the
        # conversation's next request, which has it too, continues this session.
        history = [
            BetaMessageParam(role=message.role, content=cast(list[BetaContentBlockParam], message.blocks()))
            for message in messages
        ]
        drop_unpaired_native_tool_calls(history)
        frames = [
            frame
            for message in map(_Message.model_validate, history)
            for frame in replay_blocks(message.role, message.content, _TOOL_PREFIX)
        ]
        for index, (role, blocks) in enumerate(frames):
            frame = _frame(role, blocks)
            last = index == len(frames) - 1
            if role == 'user' and not last:
                frame['shouldQuery'] = False
            await self.client.query(_one_frame(frame))
            if role == 'user' and not last:
                # Claude Code acknowledges a message it doesn't query the model for with a result of zero turns.
                await self.read_result()

    async def read_result(self) -> None:
        async for message in self.messages:
            if isinstance(message, ResultMessage):
                return
        raise ClaudeCodeExited()

    async def write_system_prompt(self) -> SystemPromptFile:
        """The system prompt in a file only the user can read, not in Claude Code's arguments.

        Other users can read a process's arguments, and Linux limits one argument to 128 KiB.
        """
        self.system_prompt_file = path = await anyio.to_thread.run_sync(_write_private_file, self.config.system_prompt)
        return SystemPromptFile(type='file', path=path)

    async def close(self) -> None:
        self.broken = True
        self.pending_additional_context = None
        self.pending_context_tool_ids = set()
        # Answered rather than cancelled: a tool handler that raises `CancelledError` inside mcp's dispatcher can make
        # the Agent SDK's MCP bridge fail and log a `BrokenResourceError` as the session shuts down.
        for future in self.results.values():
            if not future.done():
                future.set_result(_RUN_ENDED)
        try:
            await self.client.disconnect()
        finally:
            await self.remove_system_prompt()

    async def remove_system_prompt(self) -> None:
        # Shielded, so a cancelled scope, like Prefect's task timeout, doesn't leave the prompt on disk.
        with anyio.CancelScope(shield=True):
            await anyio.Path(self.system_prompt_file).unlink(missing_ok=True)


def _split_tool_result_blocks(
    blocks: list[dict[str, JsonValue]], *, allow_text: bool
) -> tuple[dict[str, dict[str, JsonValue]], list[dict[str, JsonValue]]] | None:
    """Split a mid-turn user message's blocks into `tool_result`s and vouched `text` blocks, or `None` if ineligible."""
    results: dict[str, dict[str, JsonValue]] = {}
    extra: list[dict[str, JsonValue]] = []
    for block in blocks:
        match block.get('type'):
            case 'tool_result':
                results[str(block.get('tool_use_id'))] = block
            case 'text' if allow_text:
                extra.append(block)
            case _:
                # Only Pydantic AI's own `<system>`-framed text blocks (counted by `MIDTURN_SYSTEM_TEXT_HEADER`)
                # may be attached via `PostToolUse` / `PostToolUseFailure` `additionalContext`: Claude Code
                # delivers hook `additionalContext` in a `role: "system"` message (verified against Claude Code
                # 2.1.328), so user prompts and tool-controlled `ToolReturn.content` text must replay into a new
                # session to stay on the user channel and prevent prompt-injection escalation, and non-text blocks
                # (`document`, `image`) cannot be carried by `additionalContext`.
                return None
    return results, extra


def _base_env(config_dir: str | None) -> dict[str, str]:
    return {**_ENV, 'CLAUDE_CONFIG_DIR': config_dir} if config_dir is not None else _ENV.copy()


def _session_env(config: _SessionConfig) -> dict[str, str]:
    env = _base_env(config.config_dir)
    env['CLAUDE_CODE_MAX_OUTPUT_TOKENS'] = str(config.max_tokens)
    if config.keep_transcripts:
        del env['CLAUDE_CODE_SKIP_PROMPT_HISTORY']
    if config.betas:
        env['ANTHROPIC_BETAS'] = ','.join(config.betas)
    return env


def _write_private_file(text: str) -> str:
    # `mkstemp` creates the file readable and writable by the user alone.
    fd, path = tempfile.mkstemp(prefix='pydantic-ai-claude-agent-', suffix='.txt')
    with os.fdopen(fd, 'w', encoding='utf-8') as file:
        file.write(text)
    return path


def _claim_key(tool_name: str, arguments: Mapping[str, object]) -> str:
    return f'{tool_name}\0{json.dumps(arguments, sort_keys=True)}'


def _frame(role: Literal['user', 'assistant'], blocks: list[dict[str, JsonValue]]) -> dict[str, JsonValue]:
    content: list[JsonValue] = list(blocks)
    message: dict[str, JsonValue] = {'role': role, 'content': content}
    return {'type': role, 'message': message, 'parent_tool_use_id': None}


async def _one_frame(frame: dict[str, JsonValue]) -> AsyncIterator[dict[str, JsonValue]]:
    yield frame


@dataclass(frozen=True)
class _ForkPoint:
    """Where a session's transcript ends with an answer: a new session forked there starts with its history cached."""

    session_id: str
    message_uuid: str


_ForkKey = tuple[str | None, _SessionConfig, str]


def _answer_digests(messages: Sequence[_Message]) -> list[tuple[int, str]]:
    """Identifies each prefix of `messages` that ends with an answer, with its length, the way `continuation` compares.

    The messages before the answer must match exactly; the answer itself, only in what a stored response keeps.
    """
    prefix = hashlib.sha256()
    digests: list[tuple[int, str]] = []
    for length, message in enumerate(messages, start=1):
        if message.role == 'assistant':
            answer = json.dumps(_response_projection(message.blocks()), sort_keys=True).encode()
            digests.append((length, hashlib.sha256(prefix.digest() + answer).hexdigest()))
        prefix.update(json.dumps([message.role, message.blocks()], sort_keys=True).encode() + b'\n')
    return digests


@dataclass(eq=False)
class ClaudeCodeSessions:
    """The live Claude Code sessions of one provider, by conversation."""

    options: ClaudeCodeOptions
    sessions: dict[str, _Session] = field(default_factory=dict[str, _Session])
    leases: int = 0
    transport_factory: Callable[[ClaudeAgentOptions], Transport] | None = None
    """Replaces the Claude Code process, for tests."""
    user_mcp_servers: tuple[str | None, dict[str, str]] | None = None
    """The user's own MCP servers and claude.ai connectors, by their names in Claude Code's tool names, once found."""
    _discovery: anyio.Lock = field(default_factory=anyio.Lock, repr=False)
    """Held while the user's servers are found, so concurrent first requests share one discovery."""
    fork_points: dict[_ForkKey, _ForkPoint] = field(default_factory=dict[_ForkKey, _ForkPoint])
    """Where this provider's sessions ended an answer, oldest first, by the conversation, the session's config and the
    digest of the history up to it.

    Only sessions this provider started are forked: a fork point read from the history itself could name any of the
    user's Claude Code sessions. A fork is of the same conversation, so another one that sends the same history can't
    read what Claude Code kept beyond it, and of the same config, as a forked session keeps the system prompt its
    transcript recorded.
    """

    def remember_fork_point(self, session: _Session, point: _ForkPoint) -> None:
        """Remember where a session's transcript ends with the last message it has seen, an answer."""
        [*_, (_, digest)] = _answer_digests(session.seen)
        key = (session.conversation_id, session.config, digest)
        self.fork_points.pop(key, None)
        self.fork_points[key] = point
        while len(self.fork_points) > _MAX_FORK_POINTS:
            del self.fork_points[next(iter(self.fork_points))]

    def _fork_point(self, conversation_id: str | None, request: _MessagesRequest) -> tuple[_ForkPoint, int] | None:
        """The latest answer of the history one of this provider's sessions ended, and the history's length to it."""
        # Without a conversation, nothing says the history is the one whose transcript holds more than was sent.
        if not conversation_id:
            return None
        config = _SessionConfig.of(request)
        for length, digest in reversed(_answer_digests(request.messages)):
            if (point := self.fork_points.get((conversation_id, config, digest))) is not None:
                return point, length
        return None

    def acquire(self) -> None:
        """Keep each conversation's session alive until the matching `release_lease`."""
        self.leases += 1

    async def release_lease(self) -> None:
        """End a lease. The last one closes every idle session; a busy one closes once its response ends."""
        self.leases -= 1
        if self.leases:
            return
        idle = [session for session in self.sessions.values() if not session.busy]
        self.sessions = {key: session for key, session in self.sessions.items() if session.busy}
        # Each idle session is closed even when closing another fails, so none is left running.
        failure: BaseException | None = None
        for session in idle:
            try:
                await session.close()
            except BaseException as error:
                failure = failure or error
        if failure is not None:
            raise failure

    @asynccontextmanager
    async def lease(self) -> AsyncGenerator[None]:
        self.acquire()
        try:
            yield
        finally:
            await self.release_lease()

    def _client_options(
        self,
        session: _Session,
        request: _MessagesRequest,
        disallowed_tools: list[str],
        system_prompt: SystemPromptFile,
        fork: _ForkPoint | None = None,
    ) -> ClaudeAgentOptions:
        config = session.config
        server = session.server(request.callable_tools)
        hooks = [HookMatcher(matcher=f'^{_TOOL_PREFIX}', hooks=[session.pre_tool_use])]
        if request.inherited_servers:
            hooks.append(HookMatcher(matcher=f'^{MCP_PREFIX}', hooks=[session.pre_external_tool_use]))
        post_hooks = [HookMatcher(matcher=f'^{_TOOL_PREFIX}', hooks=[session.post_tool_use])]
        return ClaudeAgentOptions(
            model=config.model,
            system_prompt=system_prompt,
            # Claude Code's own tools are off, except its `WebSearch` when the request has a `WebSearchTool`.
            tools=[CLAUDE_CODE_WEB_SEARCH] if config.web_search else [],
            allowed_tools=[CLAUDE_CODE_WEB_SEARCH] if config.web_search else [],
            mcp_servers={_MCP_SERVER: server},
            # Only `claude_agent_inherit_mcp_servers` lets Claude Code bring the user's own MCP servers and connectors.
            strict_mcp_config=not request.inherited_servers,
            disallowed_tools=disallowed_tools,
            setting_sources=[],
            skills=[],
            verbatim_prompts=True,
            include_partial_messages=True,
            hooks={'PreToolUse': hooks, 'PostToolUse': post_hooks, 'PostToolUseFailure': post_hooks},
            thinking=request.thinking,
            effort=config.effort,
            task_budget={'total': config.task_budget} if config.task_budget is not None else None,
            output_format={'type': 'json_schema', 'schema': request.output_schema} if request.output_schema else None,
            cli_path=self.options.cli_path,
            cwd=self.options.cwd,
            client_app=f'pydantic-ai/{__version__}',
            env=_session_env(config),
            stderr=_log_stderr,
            # The longest line the SDK reads from Claude Code, in characters, 1 MiB by default (see the SDK's
            # `_internal/transport/subprocess_cli.py`). Claude Code writes a tool's result twice in one line
            # (https://code.claude.com/docs/en/agent-sdk/troubleshooting#large-tool-calls-and-results), and this is at
            # least twice the 128 MB a Messages API request can hold, whether MB means 10**6 or 2**20 bytes
            # (https://platform.claude.com/docs/en/api/overview#request-size-limits).
            max_buffer_size=256 * 1024 * 1024,
            resume=fork.session_id if fork is not None else None,
            fork_session=fork is not None,
            resume_session_at=fork.message_uuid if fork is not None else None,
        )

    async def _find_user_mcp_servers(self, config_dir: str | None) -> dict[str, str]:
        """Cache only the most recent directory's servers, never another configuration's connectors."""
        async with self._discovery:
            if self.user_mcp_servers is None or self.user_mcp_servers[0] != config_dir:
                self.user_mcp_servers = config_dir, await self._discover_user_mcp_servers(config_dir)
            return self.user_mcp_servers[1]

    async def _discover_user_mcp_servers(self, config_dir: str | None) -> dict[str, str]:
        options = ClaudeAgentOptions(
            tools=[],
            strict_mcp_config=False,
            setting_sources=[],
            skills=[],
            cli_path=self.options.cli_path,
            cwd=self.options.cwd,
            client_app=f'pydantic-ai/{__version__}',
            env=_base_env(config_dir),
            stderr=_log_stderr,
        )
        transport = self.transport_factory(options) if self.transport_factory is not None else None
        client = ClaudeSDKClient(options=options, transport=transport)
        await client.connect()
        try:
            servers = await _settled_mcp_servers(client)
        finally:
            await client.disconnect()
        return {tool_name_server(name): name for name in servers}

    async def _inherited_servers(self, session: _Session, inherit: bool | list[str]) -> list[str]:
        """Set which of the user's own MCP servers the session offers. Returns the tools to disallow for the rest."""
        if not inherit:
            return []
        session.server_names = servers = await self._find_user_mcp_servers(session.config.config_dir)
        if inherit is True:
            session.offered_servers = list(servers.values())
            return []
        allowed = {tool_name_server(name) for name in inherit}
        if unknown := sorted(name for name in inherit if tool_name_server(name) not in servers):
            raise ClaudeCodeMcpServerNotFound(unknown, sorted(servers.values()))
        session.allowed_servers = frozenset(allowed)
        session.offered_servers = [servers[server] for server in allowed]
        return [f'{MCP_PREFIX}{server}' for server in servers if server not in allowed]

    async def _start(self, conversation_id: str | None, request: _MessagesRequest) -> _Session:
        """A new session that has been sent the request: forked from an earlier one's transcript when it can be."""
        if (found := self._fork_point(conversation_id, request)) is not None:
            point, length = found
            try:
                return await self._start_session(request, request.messages[length:], fork=point)
            except ResultError:
                # Claude Code no longer has the transcript, as when it was deleted: the history is replayed instead.
                self.fork_points = {key: other for key, other in self.fork_points.items() if other != point}
            except (ClaudeCodeExited, ClaudeSDKError):
                # The forked process failed for another reason; a new one is sent the whole history.
                pass
        return await self._start_session(request, request.messages)

    async def _start_session(
        self, request: _MessagesRequest, messages: list[_Message], fork: _ForkPoint | None = None
    ) -> _Session:
        session = _Session(config=_SessionConfig.of(request), loop=asyncio.get_running_loop())
        disallowed_tools = await self._inherited_servers(session, request.inherited_servers)
        system_prompt = await session.write_system_prompt()
        try:
            options = self._client_options(session, request, disallowed_tools, system_prompt, fork)
            transport = self.transport_factory(options) if self.transport_factory is not None else None
            session.client = ClaudeSDKClient(options=options, transport=transport)
        except BaseException:
            await session.remove_system_prompt()
            raise
        try:
            await session.client.connect()
            if session.offered_servers:
                # Claude Code loads the user's servers and connectors in the background: without them, its first
                # request would offer the model none of their tools. With none to offer, there's nothing to wait for.
                await _settled_mcp_servers(session.client, expected=session.offered_servers)
            session.messages = aiter(session.client.receive_messages())
            await session.replay(messages)
        except BaseException:
            await session.close()
            raise
        return session

    async def _reusable(
        self, conversation_id: str | None, request: _MessagesRequest, *, midturn_system_text_count: int
    ) -> _Session | None:
        if conversation_id is None or (session := self.sessions.get(conversation_id)) is None:
            return None
        if session.busy:
            # Another request of the conversation is still running, so this one gets a session of its own.
            return None
        # Claimed before the first `await`, so a concurrent request of the conversation can't take it too.
        session.busy = True
        reused = False
        try:
            reused = (
                session.config == _SessionConfig.of(request)
                and session.loop is asyncio.get_running_loop()
                and (message := session.continuation(request.messages)) is not None
                and await session.send(message, midturn_system_text_count=midturn_system_text_count)
            )
        except (ClaudeCodeExited, ClaudeSDKError):
            # The process ended or failed between requests; a new one takes over the conversation.
            pass
        finally:
            if not reused:
                del self.sessions[conversation_id]
                await session.close()
        return session if reused else None

    async def open(
        self, conversation_id: str | None, request: _MessagesRequest, *, midturn_system_text_count: int
    ) -> tuple[_Session, bool]:
        """A session that has just been sent the request. Returns it, and whether it's kept after the response."""
        session = await self._reusable(conversation_id, request, midturn_system_text_count=midturn_system_text_count)
        if session is None:
            session = await self._start(conversation_id, request)
        # Claimed before the session is kept, so a concurrent request of the conversation can't take it.
        session.busy = True
        session.seen = list(request.messages)
        session.conversation_id = conversation_id
        if conversation_id is not None and self.leases and conversation_id not in self.sessions:
            await self._keep(conversation_id, session)
        return session, session in self.sessions.values()

    async def _keep(self, conversation_id: str, session: _Session) -> None:
        """Keep the session, closing the least recently used idle one if that's needed to make room."""
        evicted: _Session | None = None
        if len(self.sessions) >= _MAX_SESSIONS:
            idle = [other for other in self.sessions.values() if not other.busy]
            if not idle:
                return
            evicted = min(idle, key=lambda other: other.last_used)
            self.sessions = {key: other for key, other in self.sessions.items() if other is not evicted}
        # Stored before the first `await`, so a concurrent request can't take the room too.
        self.sessions[conversation_id] = session
        if evicted is not None:
            try:
                await evicted.close()
            except ClaudeSDKError as e:
                # The evicted process is closed either way; its failing to shut down is no concern of this request.
                _logger.debug('Claude Code failed to shut down: %s', e)

    async def release(self, session: _Session, *, kept: bool) -> None:
        session.busy = False
        session.last_used = time.monotonic()
        if kept and self.leases and not session.broken and session in self.sessions.values():
            return
        self.sessions = {key: other for key, other in self.sessions.items() if other is not session}
        await session.close()


_MCP_STATUS_POLL = 0.25
_MCP_STATUS_WAIT = 10.0


async def _settled_mcp_servers(client: ClaudeSDKClient, expected: Collection[str] = ()) -> list[str]:
    """The names of the user's own MCP servers, once they've loaded: claude.ai connectors take a few seconds.

    Waits for at least one server, and for each of `expected`, to be listed and no longer pending.
    """
    servers: list[str] = []
    with anyio.move_on_after(_MCP_STATUS_WAIT):
        while True:
            status = [
                server for server in (await client.get_mcp_status())['mcpServers'] if server['name'] != _MCP_SERVER
            ]
            servers = [server['name'] for server in status]
            if (
                servers
                and set(expected) <= set(servers)
                and not any(server['status'] == 'pending' for server in status)
            ):
                break
            await anyio.sleep(_MCP_STATUS_POLL)
    return servers


class _TurnStream(httpx2.AsyncByteStream):
    """The server-sent events of one response, read from the session as `AnthropicModel` decodes them."""

    def __init__(
        self, sessions: ClaudeCodeSessions, session: _Session, kept: bool, first: list[dict[str, JsonValue]]
    ) -> None:
        self._sessions = sessions
        self._session = session
        self._kept = kept
        self._first = first
        self._turn = _Turn()
        self._done = False
        self._ended = False
        self._rate_limited = False
        self._structured = _StructuredOutput()
        self._events = ResponseEvents(
            own_prefix=_TOOL_PREFIX,
            server_names=session.server_names,
            external_calls=session.external_calls,
            web_searches=session.web_searches,
            web_search=session.config.web_search,
        )

    async def __aiter__(self) -> AsyncIterator[bytes]:
        for chunk in self._opening():
            yield chunk
        try:
            async for message in self._session.messages:
                for chunk in self._message(message):
                    yield chunk
                if self._done or self._ended:
                    return
        except ClaudeSDKError as e:
            yield _stream_error(f'Claude Code failed: {e}')
        else:
            yield _stream_error('Claude Code exited before the response ended.')

    def _opening(self) -> Iterator[bytes]:
        """The events read before the response was returned, then the results left over from an earlier response."""
        session = self._session
        for event in self._first:
            yield from self._event(event)
        # Results of Claude Code's own calls from an earlier response, which ended with a call of ours.
        pending, session.pending_results = session.pending_results, []
        for block in pending:
            yield from self._result(block)

    def _message(self, message: Message) -> Iterator[bytes]:
        if isinstance(message, StreamEvent) and message.parent_tool_use_id is None:
            yield from self._event(message.event)
        elif isinstance(message, AssistantMessage):
            # Claude Code reports each message, with its transcript entry, before the response's `message_stop`, which
            # ends this stream: the last one before it is where the turn's answer ends.
            if message.parent_tool_use_id is None and message.session_id and message.uuid:
                self._turn.fork_point = _ForkPoint(message.session_id, message.uuid)
            else:
                # A message without its entry, or a subagent's (none come with Claude Code's tools off), leaves none.
                self._turn.fork_point = None
        elif isinstance(message, RateLimitEvent):
            # An API request Claude Code makes after running its own tools can hit the plan's usage limit.
            self._rate_limited |= message.rate_limit_info.status == 'rejected'
        elif results := self._session.external_result(message):
            for block in results:
                yield from self._result(block)
        elif isinstance(message, ResultMessage):
            # The turn ended before the response did, as when the API request fails partway.
            self._ended = True
            error_type = 'rate_limit_error' if self._rate_limited else 'api_error'
            yield _stream_error(message.result or f'Claude Code ended with `{message.subtype}`.', error_type)

    def _event(self, event: dict[str, JsonValue]) -> Iterator[bytes]:
        # Calls are sorted by their full names before the prefix goes, so Claude Code's own `StructuredOutput` and a
        # function tool named like another server's tool (`mcp__foo__bar`) are each told apart from the agent's tools.
        for out in self._events.stream_event(self._structured.as_text(event)):
            if own_tool_id := _own_tool_use_id(out):
                self._turn.hookable_tool_use_ids.add(own_tool_id)
            out = _with_pydantic_ai_tool_name(out)
            self._turn.record(out)
            if out.get('type') == 'message_stop':
                self._finish()
            yield _sse(out)

    def _result(self, block: ToolResultBlock) -> Iterator[bytes]:
        for out in self._events.tool_result(block.tool_use_id, block.content, block.is_error):
            self._turn.record(out)
            yield _sse(out)

    def _finish(self) -> None:
        self._done = True
        session, turn = self._session, self._turn
        session.seen = [*session.seen, _Message(role='assistant', content=turn.blocks)]
        session.awaiting_results = turn.tool_use_ids if turn.stop_reason == 'tool_use' else []
        session.hookable_results = set(turn.hookable_tool_use_ids) if turn.stop_reason == 'tool_use' else set()
        session.broken |= not turn.complete
        if (
            turn.complete
            and turn.fork_point is not None
            and not session.awaiting_results
            and session.config.keep_transcripts
        ):
            # A later request that goes on from this answer can fork from it, after this session has gone: only when
            # Claude Code kept the transcript to fork.
            self._sessions.remember_fork_point(session, turn.fork_point)

    async def aclose(self) -> None:
        # A response that didn't end leaves the session mid-turn.
        self._session.broken |= not self._done
        await self._sessions.release(self._session, kept=self._kept)


_STRUCTURED_OUTPUT_TOOL = 'StructuredOutput'
"""The tool Claude Code gives the model for the answer in the schema it was started with."""


@dataclass(eq=False)
class _StructuredOutput:
    """Turns the model's call of Claude Code's `StructuredOutput` tool into the text of its JSON, as native output is.

    Claude Code ends the turn once that tool is called, so the call has no result to wait for.
    """

    indexes: set[int] = field(default_factory=set[int])
    """The blocks of the response being streamed that are such a call."""
    other_tools: bool = False
    """Whether the response also calls other tools, so it doesn't end the turn."""

    def as_text(self, event: dict[str, JsonValue]) -> dict[str, JsonValue]:
        index = event.get('index')
        delta, block = event.get('delta'), event.get('content_block')
        match event.get('type'):
            case 'message_start':
                self.indexes, self.other_tools = set(), False
            case 'content_block_start' if isinstance(block, dict) and block.get('type') == 'tool_use':
                if block.get('name') != _STRUCTURED_OUTPUT_TOOL:
                    self.other_tools = True
                    return event
                assert isinstance(index, int)
                self.indexes.add(index)
                return {**event, 'content_block': {'type': 'text', 'text': ''}}
            case 'content_block_delta' if index in self.indexes and isinstance(delta, dict):
                return {**event, 'delta': {'type': 'text_delta', 'text': delta.get('partial_json')}}
            case 'message_delta' if self.indexes and not self.other_tools and isinstance(delta, dict):
                return {**event, 'delta': {**delta, 'stop_reason': 'end_turn'}}
            case _:
                pass
        return event


def _own_tool_use_id(event: dict[str, JsonValue]) -> str | None:
    block = event.get('content_block')
    if (
        event.get('type') == 'content_block_start'
        and isinstance(block, dict)
        and block.get('type') == 'tool_use'
        and isinstance(name := block.get('name'), str)
        and name.startswith(_TOOL_PREFIX)
        and isinstance(tool_id := block.get('id'), str)
    ):
        return tool_id
    return None


def _with_pydantic_ai_tool_name(event: dict[str, JsonValue]) -> dict[str, JsonValue]:
    block = event.get('content_block')
    if (
        event.get('type') != 'content_block_start'
        or not isinstance(block, dict)
        or block.get('type') != 'tool_use'
        or not isinstance(name := block.get('name'), str)
    ):
        return event
    return {**event, 'content_block': {**block, 'name': name.removeprefix(_TOOL_PREFIX)}}


class ClaudeCodeTransport(httpx2.AsyncBaseTransport):
    """Serves `AnthropicModel`'s Messages API requests from Claude Code sessions, without opening a socket."""

    def __init__(self, sessions: ClaudeCodeSessions) -> None:
        self.sessions = sessions

    async def handle_async_request(self, request: httpx2.Request) -> httpx2.Response:
        if request.url.path != '/v1/messages':
            return _error_response(404, 'not_found_error', f'Claude Code serves no `{request.url.path}` endpoint.')
        try:
            body = _MessagesRequest.model_validate_json(await request.aread())
        except ValidationError as e:
            return _error_response(
                400, 'invalid_request_error', f"Claude Code can't serve this request: {e}", retry=False
            )
        if not body.stream:
            # Only `ClaudeAgentModel` streams every request, so this is another model given a `ClaudeAgentProvider`.
            message = 'Claude Code only streams: use `ClaudeAgentModel` with a `ClaudeAgentProvider`.'
            return _error_response(400, 'invalid_request_error', message, retry=False)
        # A request's history ends with the user's turn.
        assert body.messages[-1].role == 'user'
        if (inherit := request.headers.get(INHERIT_MCP_SERVERS_HEADER)) is not None:
            body.inherit_mcp_servers = _inherit_ta.validate_json(inherit)
        body.keep_transcripts = KEEP_TRANSCRIPTS_HEADER in request.headers
        midturn_system_text_count = int(request.headers.get(MIDTURN_SYSTEM_TEXT_HEADER, '0'))
        body.config_dir = json.loads(request.headers.get(CONFIG_DIR_HEADER, 'null'))
        if betas := request.headers.get(BETAS_HEADER):
            body.betas = tuple(betas.split(','))

        try:
            started = await self._start_turn(
                request.headers.get(CONVERSATION_HEADER), body, midturn_system_text_count=midturn_system_text_count
            )
        except ClaudeCodeExited:
            return _error_response(500, 'api_error', 'Claude Code exited while it was sent the history.')
        except ClaudeCodeMcpServerNotFound as e:
            message = f'Claude Code has no MCP server named {", ".join(map(repr, e.unknown))}; it has: {", ".join(map(repr, e.known)) or "none"}.'
            return _error_response(400, 'invalid_request_error', message, retry=False)
        except ClaudeSDKError as e:
            return _error_response(500, 'api_error', f'Claude Code failed: {e}')
        if isinstance(started, httpx2.Response):
            return started
        session, kept, first = started
        stream = _TurnStream(self.sessions, session, kept, first)
        return httpx2.Response(200, headers={'content-type': 'text/event-stream'}, stream=stream)

    async def _start_turn(
        self, conversation_id: str | None, body: _MessagesRequest, *, midturn_system_text_count: int
    ) -> tuple[_Session, bool, list[dict[str, JsonValue]]] | httpx2.Response:
        session, kept = await self.sessions.open(
            conversation_id, body, midturn_system_text_count=midturn_system_text_count
        )
        try:
            first, error = await _first_events(session)
        except ClaudeSDKError as e:
            first, error = [], _error_response(500, 'api_error', f'Claude Code failed: {e}')
        except BaseException:
            session.broken = True
            await self.sessions.release(session, kept=kept)
            raise
        if error is not None:
            session.broken = True
            await self.sessions.release(session, kept=kept)
            return error
        if session.pending_additional_context is not None:
            # The post-tool hook never consumed the pending context (for example, a hook timeout or an older
            # Claude Code binary without `PostToolUseFailure`). Discard this response before streaming it and
            # replay into a fresh session so the instruction is never silently dropped.
            # Any `session.pending_results` go with it: the replay leaves out the calls they answer.
            session.broken = True
            await self.sessions.release(session, kept=kept)
            return await self._start_turn(conversation_id, body, midturn_system_text_count=0)
        return session, kept, first


async def _first_events(session: _Session) -> tuple[list[dict[str, JsonValue]], httpx2.Response | None]:
    """The response's events up to its first, so an error that comes instead becomes an HTTP error status."""
    error_kind: str | None = None
    rate_limit: RateLimitEvent | None = None
    async for message in session.messages:
        if isinstance(message, StreamEvent) and message.parent_tool_use_id is None:
            return [message.event], None
        session.pending_results.extend(session.external_result(message))
        if isinstance(message, AssistantMessage) and message.error is not None:
            error_kind = message.error
        elif isinstance(message, RateLimitEvent) and message.rate_limit_info.status == 'rejected':
            rate_limit = message
        elif isinstance(message, ResultMessage):
            return [], _result_error(message, error_kind, rate_limit)
    return [], _error_response(500, 'api_error', 'Claude Code exited without a response.')


def _result_error(result: ResultMessage, error_kind: str | None, rate_limit: RateLimitEvent | None) -> httpx2.Response:
    if rate_limit is not None:
        error_kind = 'rate_limit'
    status, error_type = _ERROR_STATUS.get(error_kind or 'unknown', _ERROR_STATUS['unknown'])
    status = result.api_error_status or status
    retry_after = None
    if rate_limit is not None and (resets_at := rate_limit.rate_limit_info.resets_at) is not None:
        retry_after = max(resets_at - time.time(), 0)
    message = result.result or ', '.join(result.errors or ()) or f'Claude Code ended with `{result.subtype}`.'
    # A plan's usage limit resets hours later, so the Anthropic client shouldn't wait for it.
    return _error_response(status, error_type, message, retry_after, retry=rate_limit is None)
