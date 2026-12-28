from __future__ import annotations as _annotations

import json
import warnings
from collections.abc import Sequence
from contextlib import AbstractAsyncContextManager
from dataclasses import dataclass, replace
from datetime import timedelta
from pathlib import Path
from typing import Literal, cast

from typing_extensions import override

from .. import usage
from .._framing import noting_transport_tags
from ..exceptions import UnsupportedSettingWarning, UserError
from ..messages import (
    BinaryContent,
    CapabilityLoadDeltaPart,
    DocumentUrl,
    ImageUrl,
    InstructionDeltaPart,
    ModelMessage,
    ModelRequest,
    ModelRequestPart,
    ModelResponse,
    ModelSettingsDeltaPart,
    MultiModalContent,
    SystemPromptPart,
    ToolAvailabilityDeltaPart,
    ToolReturnPart,
    UserContent,
    UserPromptPart,
)
from ..native_tools import AbstractNativeTool
from ..profiles import ModelProfileSpec
from ..settings import ModelSettings
from . import ModelRequestParameters, _is_framework_added  # pyright: ignore[reportPrivateUsage]
from ._tool_choice import resolve_tool_choice

try:
    from anthropic import Omit
    from anthropic.types.beta import (
        BetaCompactionConfigParam,
        BetaContainerParams,
        BetaMessageParam,
        BetaThinkingConfigParam,
    )

    from ..providers._claude_agent_sessions import (
        BETAS_HEADER,
        CONFIG_DIR_HEADER,
        CONVERSATION_HEADER,
        INHERIT_MCP_SERVERS_HEADER,
        KEEP_TRANSCRIPTS_HEADER,
        MIDTURN_SYSTEM_TEXT_HEADER,
        PROMPT_CACHE_TTL_MINUTES,
        SERVED_REQUEST_FIELDS,
    )
    from ..providers.claude_agent import ClaudeAgentProvider
    from .anthropic import AnthropicModel, AnthropicModelName, AnthropicModelSettings
    from .anthropic._request_params import MessagesCreateArgs, PreparedMessagesCreate
except ImportError as _import_error:
    raise ImportError(
        'Please install the `anthropic` and `claude-agent-sdk` packages to use the Claude Agent model, '
        'you can use the `claude-agent` optional group — `pip install "pydantic-ai-slim[claude-agent]"`'
    ) from _import_error

__all__ = ('ClaudeAgentModel',)


_WARNED_ANTHROPIC_SETTINGS = frozenset({'anthropic_metadata', 'anthropic_service_tier'})
"""The `anthropic_*` settings whose loss changes what the request guarantees, like `extra_headers` and `extra_body`.

Claude Code builds the request itself and drops the other `anthropic_*` settings it doesn't take silently, as tuning
knobs, apart from those `AnthropicModel` already reports or rejects because the Claude Code profile turns them off
(`anthropic_inference_geo` and `anthropic_speed`).
"""


_IGNORED_ANTHROPIC_SETTINGS = frozenset({'anthropic_cache_diagnostics'})
"""The tuning `anthropic_*` settings that would add a request field, left out silently like the others."""


_CLAUDE_CODE_TAGS = ('system-reminder',)
"""The tags Claude Code adds to a request in its own voice: copies in text from a user, a tool or a file get a note."""


class ClaudeAgentModelSettings(AnthropicModelSettings, total=False):
    """Settings used for a Claude Agent model request."""

    # ALL FIELDS MUST BE `claude_agent_` PREFIXED SO YOU CAN MERGE THEM WITH OTHER MODELS.

    claude_agent_config_dir: str | Path
    """The Claude Code configuration directory to use, as an absolute path, passed to Claude Code as `CLAUDE_CONFIG_DIR`.

    Choose it in trusted application code: Claude Code trusts the directory's contents and the targets of its symlinks,
    including the MCP servers it discovers there.
    """

    claude_agent_inherit_mcp_servers: bool | list[str]
    """Let Claude Code offer the model the MCP servers and claude.ai connectors the user set up for it.

    `True` brings all of them, and a list of names, as `claude mcp list` shows them, brings those alone. Claude Code
    runs their tools itself, and each call and its result come back as a
    [`NativeToolCallPart`][pydantic_ai.messages.NativeToolCallPart] and a
    [`NativeToolReturnPart`][pydantic_ai.messages.NativeToolReturnPart], as with Anthropic's own MCP connector.
    Defaults to `False`: Claude Code offers only the agent's own tools.
    """

    claude_agent_keep_transcripts: bool
    """Let Claude Code keep each session's transcript, as it does for any Claude Code session.

    Claude Code then writes it in its configuration directory, where it shows up in `claude --resume`. Defaults to
    `False`: Pydantic AI sends each session the history it needs, so nothing reads the transcript back, and an agent
    that makes many requests leaves no files behind.
    """


class ClaudeAgentModel(AnthropicModel):
    """A model that runs on the user's logged-in Claude account, on any Claude subscription that includes Claude Code.

    Each request goes to a process of Anthropic's official Claude Code, started through the Claude Agent SDK, which
    signs it with the login the user set up with `claude auth login`; this process never sees the credentials, and
    this model has no Claude sign-in flow of its own. The agent's instructions replace Claude Code's own coding-agent
    system prompt, after the client metadata for billing and the Agent SDK identity line Claude Code always puts
    first. Its function tools reach Claude Code as tools that Pydantic AI runs, and Claude Code's own tools, settings
    files, skills and MCP servers are turned off.

    A conversation keeps its Claude Code process for the length of an agent run, or for as long as the model,
    provider or agent is entered with `async with`, so Claude Code's prompt cache carries over between requests.

    Claude Code doesn't take sampling settings, so `temperature`, `top_p`, `top_k`, `seed`, the penalties and
    `logit_bias` are ignored, as are `stop_sequences`, `parallel_tool_calls=False`, `extra_headers`, `extra_body`,
    `service_tier` and `timeout`. Claude Code always caches, placing its own cache breakpoints, so `cache` has no
    effect. `max_tokens`, `max_retries`, `thinking`, `tool_choice` (`'none'` and `'auto'`), `anthropic_thinking`,
    `anthropic_effort`, `anthropic_task_budget` (its `total`) and `anthropic_betas` are applied.

    Apart from `__init__`, all methods are private or match those of the base class.
    """

    unsupported_settings = frozenset(
        {
            'temperature',
            'top_p',
            'top_k',
            'seed',
            'presence_penalty',
            'frequency_penalty',
            'logit_bias',
            'stop_sequences',
            'parallel_tool_calls',
            'extra_headers',
            'extra_body',
            'service_tier',
            'timeout',
        }
    )

    def __init__(
        self,
        model_name: AnthropicModelName,
        *,
        provider: Literal['claude-agent'] | ClaudeAgentProvider = 'claude-agent',
        profile: ModelProfileSpec | None = None,
        settings: ModelSettings | None = None,
    ):
        """Initialize a Claude Agent model.

        Args:
            model_name: The name of the Claude model to use, such as `claude-sonnet-5-5`, or one of Claude Code's
                aliases, such as `sonnet`.
            provider: The provider to use. Defaults to `'claude-agent'`.
            profile: The model profile to use. Defaults to a profile picked by the provider based on the model name.
            settings: Default model settings for this model instance.
        """
        if provider == 'claude-agent':
            provider = ClaudeAgentProvider()
        super().__init__(model_name, provider=provider, profile=profile, settings=settings)

    @override
    def resolve_cache_retention(self, model_settings: ModelSettings | None) -> timedelta:
        """Report the TTL set at Claude Code startup. Request settings don't control its prompt cache."""
        return timedelta(minutes=PROMPT_CACHE_TTL_MINUTES)

    @override
    def _moves_tool_files(self, part: ModelRequestPart) -> bool:
        return isinstance(part, ToolReturnPart) and _has_document(part)

    @override
    def _tool_files_named_by_identifier(self, part: ToolReturnPart) -> Sequence[MultiModalContent]:
        if _has_document(part):
            return part.files
        # URL substitution also writes the identifier into the tool result.
        return [
            file
            for file in part.files
            if isinstance(file, DocumentUrl) or (isinstance(file, ImageUrl) and not file.force_download)
        ]

    @override
    def prepare_messages(
        self,
        messages: list[ModelMessage],
        model_request_parameters: ModelRequestParameters | None = None,
    ) -> list[ModelMessage]:
        # Claude Code adds `<system-reminder>` blocks of its own after the request leaves us, and Claude reads them as
        # the client's. A copy in text from a user, a tool or a file gets the standard lookalike note naming its author.
        trailing_count = _trailing_request_count(messages)
        system_only_midturn = 0 < trailing_count < len(messages) and _unprepared_trailing_is_tool_returns_and_system(
            messages
        )
        with noting_transport_tags(_CLAUDE_CODE_TAGS):
            prepared = super().prepare_messages(messages, model_request_parameters)
        prepared = [_with_tool_files(message) for message in prepared]
        if (
            system_only_midturn
            and _trailing_request_count(prepared) == trailing_count
            and trailing_count < len(prepared)
        ):
            prepared = _mark_trailing_system_text(prepared, trailing_count)
        return prepared

    @override
    def prepare_request(
        self, model_settings: ModelSettings | None, model_request_parameters: ModelRequestParameters
    ) -> tuple[ModelSettings | None, ModelRequestParameters]:
        model_settings, model_request_parameters = super().prepare_request(model_settings, model_request_parameters)
        # Ignored, with a warning or silently, so they're left out of the request rather than refused by the check in
        # `_messages_create_params`.
        ignored = self.unsupported_settings | _WARNED_ANTHROPIC_SETTINGS | _IGNORED_ANTHROPIC_SETTINGS
        if resolve_tool_choice(model_settings, model_request_parameters) == 'none':
            # With no function tools, the request carries no `tool_choice` to say so, and Claude Code would search,
            # or offer the user's own MCP servers.
            model_request_parameters = replace(model_request_parameters, native_tools=[])
            ignored |= {'claude_agent_inherit_mcp_servers'}
        settings = {name: value for name, value in (model_settings or {}).items() if name not in ignored}
        return cast(ModelSettings, settings), model_request_parameters

    @override
    def _messages_create_params(
        self,
        messages: list[ModelMessage],
        model_settings: AnthropicModelSettings,
        prepared: PreparedMessagesCreate,
        container: BetaContainerParams | str | None,
        thinking: BetaThinkingConfigParam | Omit,
        thinking_override: dict[str, object] | None,
    ) -> MessagesCreateArgs:
        params = super()._messages_create_params(
            messages, model_settings, prepared, container, thinking, thinking_override
        )
        # A field Claude Code doesn't take would be dropped on the way to it, and with it what the request asked for.
        # `extra_body` is always empty here, as this model ignores that setting, so anything in it is such a field.
        sent = {
            name
            for name, value in params.items()
            if not isinstance(value, Omit) and not (name == 'extra_body' and value is None)
        }
        if unserved := sorted(sent - SERVED_REQUEST_FIELDS):
            raise UserError(
                f'Model {self.model_id!r} would send Claude Code the request field(s) {", ".join(map(repr, unserved))}, '
                "which it doesn't apply: Claude Code builds the request itself."
            )
        return params

    @override
    def _drop_unpaired_native_tool_calls(self, anthropic_messages: list[BetaMessageParam]) -> None:
        """Keep the calls: a live session still runs them, and continues only from the history it holds.

        A replay into a new session drops them.
        """

    @override
    def _warn_unsupported_settings(
        self, model_settings: ModelSettings | None, model_request_parameters: ModelRequestParameters
    ) -> None:
        super()._warn_unsupported_settings(model_settings, model_request_parameters)
        # `cache` is left alone: Claude Code always caches, placing its own cache breakpoints.
        for name in sorted(_WARNED_ANTHROPIC_SETTINGS.intersection(model_settings or {})):
            warnings.warn(
                f'The `{name}` setting is not supported by model {self.model_id!r} and will be ignored: '
                'Claude Code builds the request itself.',
                UnsupportedSettingWarning,
                stacklevel=3,
            )
        if 'remaining' in cast('AnthropicModelSettings', model_settings or {}).get('anthropic_task_budget', {}):
            warnings.warn(
                f'The `remaining` of `anthropic_task_budget` is not supported by model {self.model_id!r} and will be '
                'ignored: Claude Code takes only the `total`.',
                UnsupportedSettingWarning,
                stacklevel=3,
            )

    @override
    def unsupported_native_tool_settings(self, native_tool: AbstractNativeTool) -> frozenset[str]:
        # Claude Code's `WebSearch` takes no domain filter or usage limit from us.
        return native_tool.restricting_settings

    @override
    def _run_scope(self) -> AbstractAsyncContextManager[None]:
        provider = self._provider
        assert isinstance(provider, ClaudeAgentProvider)
        return provider._sessions.lease()  # pyright: ignore[reportPrivateUsage]

    @override
    async def request(
        self,
        messages: list[ModelMessage],
        model_settings: ModelSettings | None,
        model_request_parameters: ModelRequestParameters,
    ) -> ModelResponse:
        # Claude Code only streams.
        async with self.request_stream(messages, model_settings, model_request_parameters) as response:
            async for _ in response:
                pass
        return response.get()

    @override
    async def count_tokens(
        self,
        messages: list[ModelMessage],
        model_settings: ModelSettings | None,
        model_request_parameters: ModelRequestParameters,
    ) -> usage.RequestUsage:
        raise NotImplementedError('Claude Code does not count tokens ahead of a request.')

    @override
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
        prepared = await super()._prepare_messages_create(
            messages,
            model_settings,
            model_request_parameters,
            compaction=compaction,
            continues_thread=continues_thread,
            thread_history=thread_history,
            record_cache_breakpoints_on_send=record_cache_breakpoints_on_send,
            count_tokens=count_tokens,
        )
        # The conversation picks the Claude Code session that continues it. The header only reaches the provider's
        # in-memory transport.
        if conversation_id := next((m.conversation_id for m in reversed(messages) if m.conversation_id), None):
            prepared.extra_headers = {**prepared.extra_headers, CONVERSATION_HEADER: conversation_id}
        claude_agent_settings = cast(ClaudeAgentModelSettings, model_settings)
        if (config_dir := claude_agent_settings.get('claude_agent_config_dir')) is not None:
            directory = str(config_dir)
            if '\x00' in directory or not Path(directory).is_absolute():
                raise UserError(f'`claude_agent_config_dir` must be an absolute path, not {directory!r}.')
            # JSON keeps a non-ASCII path within the ASCII a header value can hold.
            prepared.extra_headers = {**prepared.extra_headers, CONFIG_DIR_HEADER: json.dumps(directory)}
        if inherit := claude_agent_settings.get('claude_agent_inherit_mcp_servers'):
            prepared.extra_headers = {**prepared.extra_headers, INHERIT_MCP_SERVERS_HEADER: json.dumps(inherit)}
        if claude_agent_settings.get('claude_agent_keep_transcripts'):
            prepared.extra_headers = {**prepared.extra_headers, KEEP_TRANSCRIPTS_HEADER: '1'}
        # Always set (even `'0'`) so an `ANTHROPIC_CUSTOM_HEADERS` env var cannot override the trusted count.
        prepared.extra_headers = {
            **prepared.extra_headers,
            MIDTURN_SYSTEM_TEXT_HEADER: str(_midturn_system_text_count(messages)),
        }
        if betas := claude_agent_settings.get('anthropic_betas'):
            prepared.extra_headers = {**prepared.extra_headers, BETAS_HEADER: ','.join(betas)}
        return prepared


@dataclass(repr=False)
class _SystemTextPart(UserPromptPart):
    """A plain wrapped mid-conversation `SystemPromptPart` beside tool returns (framework notes keep `_FrameworkAdded`)."""


def _trailing_request_count(messages: Sequence[ModelMessage]) -> int:
    """Number of trailing `ModelRequest`s after the last `ModelResponse`."""
    count = 0
    for message in reversed(messages):
        if isinstance(message, ModelResponse):
            break
        count += 1
    return count


def _trailing_request_parts(messages: Sequence[ModelMessage]) -> list[ModelRequestPart]:
    """Parts of the trailing `ModelRequest`(s) after the last `ModelResponse`."""
    parts: list[ModelRequestPart] = []
    for message in reversed(messages):
        if isinstance(message, ModelResponse):
            break
        parts.extend(message.parts)
    return parts


def _is_system_text_part(part: ModelRequestPart) -> bool:
    return isinstance(part, _SystemTextPart) or (isinstance(part, UserPromptPart) and _is_framework_added(part))


def _unprepared_trailing_is_tool_returns_and_system(messages: Sequence[ModelMessage]) -> bool:
    """Whether the unprepared trailing `ModelRequest`(s) contain only tool returns, framework deltas, and system parts.

    `CapabilityLoadDeltaPart`, `ModelSettingsDeltaPart`, and `ToolAvailabilityDeltaPart` are framework-only parts
    dropped or rendered in operator system voice during `prepare_messages`.
    """
    parts = _trailing_request_parts(messages)
    return any(isinstance(part, ToolReturnPart) for part in parts) and all(
        (
            isinstance(
                part,
                ToolReturnPart
                | SystemPromptPart
                | CapabilityLoadDeltaPart
                | ModelSettingsDeltaPart
                | ToolAvailabilityDeltaPart,
            )
            or (isinstance(part, InstructionDeltaPart) and part.authority == 'operator')
            or _is_system_text_part(part)
        )
        for part in parts
    )


def _mark_trailing_system_text(messages: list[ModelMessage], count: int) -> list[ModelMessage]:
    """Tag plain wrapped string `UserPromptPart`s in the trailing `count` `ModelRequest`s, preserving `_FrameworkAdded`."""
    result = list(messages)
    for index in range(len(result) - count, len(result)):
        message = result[index]
        assert isinstance(message, ModelRequest)
        result[index] = replace(
            message,
            parts=[
                _SystemTextPart(content=part.content, timestamp=part.timestamp)
                if type(part) is UserPromptPart and isinstance(part.content, str)
                else part
                for part in message.parts
            ],
        )
    return result


def _midturn_system_text_count(messages: Sequence[ModelMessage]) -> int:
    """Count of system-voice text blocks when the trailing `ModelRequest`(s) carry only tool returns and them."""
    parts = _trailing_request_parts(messages)
    if not any(isinstance(part, ToolReturnPart) for part in parts) or not all(
        isinstance(part, ToolReturnPart) or _is_system_text_part(part) for part in parts
    ):
        return 0
    return sum(_is_system_text_part(part) for part in parts)


def _has_document(part: ToolReturnPart) -> bool:
    return any(isinstance(file, BinaryContent) and file.is_document for file in part.files)


def _with_tool_files(message: ModelMessage) -> ModelMessage:
    """Keep image-only results on MCP. Send documents after all results with their tool provenance."""
    if not isinstance(message, ModelRequest):
        return message
    parts = list(message.parts)
    attachments: list[UserContent] = []
    for index, part in enumerate(parts):
        if isinstance(part, ToolReturnPart):
            result = _tool_return_noted(part)
            if _has_document(result):
                text, files = result.model_response_str_and_user_content(wrap_if_error=False)
                result = replace(result, content=text)
                attachments.extend(files)
            parts[index] = result
    if attachments:
        parts.append(UserPromptPart(content=attachments))
    return replace(message, parts=parts)


def _tool_return_noted(part: ToolReturnPart) -> ToolReturnPart:
    content = part.content
    if ToolReturnPart._is_item_sequence(content):  # pyright: ignore[reportPrivateUsage]
        # A list, since a tuple whose files were all noted would become a single value.
        return replace(part, content=[_noted(item) for item in content])
    return replace(part, content=_noted(content))


def _noted(item: object) -> object:
    if isinstance(item, DocumentUrl):
        return f'File {item.identifier} was not sent: return document bytes instead of a URL.'
    if isinstance(item, ImageUrl) and not item.force_download:
        return (
            f'File {item.identifier} was not sent: this model reads an image a tool returns only as data, not by URL.'
        )
    return item
