"""xAI model implementation using [xAI SDK](https://github.com/xai-org/xai-sdk-python)."""

import copy
import hashlib
import hmac
import json
from collections import defaultdict
from collections.abc import AsyncGenerator, AsyncIterator, Generator, Iterable, Iterator, Mapping, Sequence
from contextlib import asynccontextmanager, contextmanager
from dataclasses import dataclass, field, replace
from datetime import datetime
from functools import cached_property
from typing import Any, Literal, assert_never, cast

from .. import _model_errors, _utils
from .._run_context import RunContext
from ..capabilities.x_search import XSearch as XSearch  # re-export for backward compat
from ..exceptions import (
    ModelAPIError,
    ModelConnectionError,
    ModelContextWindowExceededError,
    ModelEmptyResponseError,
    ModelHTTPError,
    ModelTimeoutError,
    TransportPhase,
    UserError,
    _FeatureUnsupportedNotImplementedError,  # pyright: ignore[reportPrivateUsage]
)
from ..messages import (
    AudioUrl,
    BinaryContent,
    CachePoint,
    Citation,
    CompactionPart,
    DocumentCitationSource,
    DocumentUrl,
    FilePart,
    FinishReason,
    ImageUrl,
    InstructionBaselinePart,
    InstructionDeltaPart,
    InstructionPart,
    MarkerCitationAnchor,
    ModelMessage,
    ModelRequest,
    ModelRequestPart,
    ModelResponse,
    ModelResponsePart,
    ModelResponseStreamEvent,
    MultiModalContent,
    NativeToolCallPart,
    NativeToolReturnPart,
    SpeechPart,
    SystemPromptPart,
    TextContent,
    TextPart,
    ThinkingPart,
    ToolCallPart,
    ToolReturnPart,
    UploadedFile,
    UserContent,
    UserPromptPart,
    VideoUrl,
    WebCitationSource,
    _document_format,  # pyright: ignore[reportPrivateUsage]
)
from ..models import (
    Model,
    ModelRequestParameters,
    StreamedResponse,
    _download_item,  # pyright: ignore[reportPrivateUsage]
    _sendable_request_parts,  # pyright: ignore[reportPrivateUsage]
    _unconverted_speech_part_error,  # pyright: ignore[reportPrivateUsage]
    _unprepared_part_error,  # pyright: ignore[reportPrivateUsage]
    _UnpreparedPart,  # pyright: ignore[reportPrivateUsage]
    _unprojected_instruction_delta_error,  # pyright: ignore[reportPrivateUsage]
    check_allow_model_requests,
)
from ..native_tools import (
    AbstractNativeTool,
    CodeExecutionTool,
    FileSearchTool,
    MCPServerTool,
    WebSearchTool,
    XSearchTool,
)
from ..output import OutputObjectDefinition
from ..profiles import DEFAULT_THINKING_TAGS, ModelProfileSpec
from ..profiles.grok import GrokModelProfile, GrokReasoningEffort
from ..providers import Provider, infer_provider
from ..settings import ModelSettings, ThinkingLevel
from ..tools import ToolDefinition
from ..usage import RequestUsage
from ._history_digest import Hasher, continuation_digest, history_hasher, with_history_digest
from ._tool_choice import resolve_tool_choice, support_tool_forcing, tool_forcing_unavailable_reason

try:
    import grpc
    import xai_sdk.chat as chat_types
    from xai_sdk import AsyncClient
    from xai_sdk.chat import assistant, file, image, required_tool, system, tool, tool_result, user
    from xai_sdk.proto import chat_pb2, sample_pb2, usage_pb2
    from xai_sdk.tools import code_execution, collections_search, get_tool_call_type, mcp, web_search, x_search
except ImportError as _import_error:
    raise ImportError(
        'Please install `xai-sdk` to use the xAI model, '
        'you can use the `xai` optional group — `pip install "pydantic-ai-slim[xai]"`'
    ) from _import_error


_GRPC_STATUS_TO_HTTP: dict[grpc.StatusCode, int] = {
    grpc.StatusCode.UNAUTHENTICATED: 401,
    grpc.StatusCode.PERMISSION_DENIED: 403,
    grpc.StatusCode.INVALID_ARGUMENT: 400,
    grpc.StatusCode.NOT_FOUND: 404,
    grpc.StatusCode.RESOURCE_EXHAUSTED: 429,
    grpc.StatusCode.INTERNAL: 500,
    grpc.StatusCode.UNAVAILABLE: 503,
    # The client's own deadline is a `ModelTimeoutError` (see `_grpc_transport_error`), so this one is the server's.
    grpc.StatusCode.DEADLINE_EXCEEDED: 504,
}
"""The HTTP status for a gRPC status code sent by the server, which also decides its error category."""


@contextmanager
def _map_api_errors(model_name: str, *, in_stream: bool = False) -> Generator[None]:
    """Turn a gRPC error into the framework's errors.

    An error the server sent becomes an HTTP-shaped error, its status code mapped to the HTTP equivalent; the client's
    own transport failures become a `ModelConnectionError` or `ModelTimeoutError` instead.

    `in_stream` marks an error that ended a stream after it had started sending responses.
    """
    try:
        yield
    except grpc.RpcError as e:
        grpc_status = e.code()
        details = e.details() or str(e)
        if (
            transport_error := _grpc_transport_error(model_name, grpc_status, details, in_stream=in_stream)
        ) is not None:
            raise transport_error from e
        if (status_code := _GRPC_STATUS_TO_HTTP.get(grpc_status)) is not None:
            category = (
                ModelContextWindowExceededError
                if grpc_status == grpc.StatusCode.INVALID_ARGUMENT and 'maximum prompt length' in details.lower()
                else _model_errors.http_status_category(status_code, details)
            )
            raise ModelHTTPError.for_category(
                category,
                status_code=status_code,
                model_name=model_name,
                body=details,
                provider_error_code=grpc_status.name,
                in_stream=in_stream,
            ) from e
        # Every status with a category also has an HTTP equivalent, so this one is unclassified.
        raise ModelAPIError(
            model_name=model_name,
            message=details,
            body=details,
            provider_error_code=grpc_status.name,
            in_stream=in_stream,
        ) from e


# The gRPC client reports its own transport failures with the same status codes a server sends, `UNAVAILABLE` and
# `DEADLINE_EXCEEDED`, so they're told apart by how grpc-core words them in `details`, as of grpcio 1.72 to 1.84.
_GRPC_CONNECT_FAILURES = ('failed to connect to all addresses', 'DNS resolution failed', 'errors resolving ')
"""No connection could be made, so the request wasn't sent: refused, reset or closed, a failed TLS handshake, or DNS."""
_GRPC_CONNECTION_LOST = ('Stream removed', 'Socket closed', 'recvmsg:Connection reset by peer')
"""The connection was closed or reset while the call was in progress."""
_GRPC_CLIENT_DEADLINE = ('Deadline Exceeded', 'Stream removed (Deadline Exceeded)')
"""The client's deadline, set by the `xai_sdk` client's `timeout`, passed."""


def _grpc_transport_error(
    model_name: str, grpc_status: grpc.StatusCode, details: str, *, in_stream: bool
) -> ModelConnectionError | None:
    """A `ModelConnectionError` or `ModelTimeoutError` for a gRPC error the client raised because the transport failed.

    `None` for an error the server sent. A failure after the stream started sending responses happened while reading;
    otherwise the phase isn't known, as gRPC doesn't say whether the request had been sent.
    """
    error_class: type[ModelConnectionError]
    phase: TransportPhase | None
    match grpc_status:
        case grpc.StatusCode.UNAVAILABLE if details.startswith(_GRPC_CONNECT_FAILURES):
            error_class, phase = ModelConnectionError, 'connect'
        case grpc.StatusCode.UNAVAILABLE if details.startswith(_GRPC_CONNECTION_LOST):
            error_class, phase = ModelConnectionError, 'read' if in_stream else None
        case grpc.StatusCode.DEADLINE_EXCEEDED if details in _GRPC_CLIENT_DEADLINE:
            error_class, phase = ModelTimeoutError, 'read' if in_stream else None
        case _:
            return None
    return error_class(
        model_name, details, phase=phase, body=details, provider_error_code=grpc_status.name, in_stream=in_stream
    )


XaiModelName = (
    str
    | Literal[
        'grok-4.7',
        'grok-4.3',
        'grok-3',
        'grok-3-mini',
        'grok-4-1-fast-reasoning',
        'grok-4-1-fast-non-reasoning',
        'grok-4.20-multi-agent',
        'grok-build-0.1',
    ]
)
"""Possible xAI model names.

The `Literal` lists the models to pick from, for autocomplete: per line, the newest model of the newest
generation and of the previous one. Any other model id the API accepts works too, as a `str`.
See [the xAI docs](https://docs.x.ai/docs/models) for a full list.
"""

_ATTACHMENT_SEARCH_TOOL_NAME = 'attachment_search'


def _map_reasoning_effort(thinking: ThinkingLevel, profile: GrokModelProfile) -> GrokReasoningEffort | None:
    """Map unified thinking values to the xAI `reasoning_effort` values a model accepts."""
    supported_efforts = profile.get('grok_reasoning_efforts', frozenset())
    if not supported_efforts:
        return None

    if thinking is False:
        if 'none' in supported_efforts:
            return 'none'
        # A model that can't turn reasoning off (e.g. Grok 4.5, which 400s on `'none'`) reasons as little as it can.
        thinking = 'minimal'
    if thinking is True:
        # `True` requests reasoning at the model's default level rather than a specific effort. Grok 4.3's and
        # Grok 4.7's profiles record that their default applies when `reasoning_effort` is omitted. Other models
        # fall back to `'medium'` (consistent with OpenAI), normalized to the nearest supported value below.
        if profile.get('grok_default_effort_omitted', False):
            return None
        thinking = 'medium'

    if thinking in ('minimal', 'low'):
        return 'low'
    elif thinking == 'medium':
        return 'medium' if 'medium' in supported_efforts else 'high'
    elif thinking in ('high', 'xhigh', 'max'):
        return 'high'
    else:
        assert_never(thinking)


# Keyed on the proto enum ints from `outputs[*].finish_reason`, not the enum names (e.g. 'REASON_STOP')
# that the `Response.finish_reason` string property returns. `REASON_INVALID`, the proto default meaning
# "not finished yet", is deliberately unmapped so intermediate streaming chunks map to `None`.
_FINISH_REASON_PROTO_MAP: dict[int, FinishReason] = {
    sample_pb2.FinishReason.REASON_STOP: 'stop',
    sample_pb2.FinishReason.REASON_MAX_LEN: 'length',
    sample_pb2.FinishReason.REASON_MAX_CONTEXT: 'length',
    sample_pb2.FinishReason.REASON_TOOL_CALLS: 'tool_call',
    sample_pb2.FinishReason.REASON_TIME_LIMIT: 'error',
}


def _map_finish_reason(response: chat_types.Response) -> FinishReason | None:
    """Map the final output's finish reason, `None` if unfinished (`REASON_INVALID`) or unknown."""
    outputs = response.proto.outputs
    return _FINISH_REASON_PROTO_MAP.get(outputs[-1].finish_reason) if outputs else None


class XaiModelSettings(ModelSettings, total=False):
    """Settings specific to xAI models.

    See [xAI SDK documentation](https://docs.x.ai/docs) for more details on these parameters.
    """

    xai_logprobs: bool
    """Whether to return log probabilities of the output tokens or not."""

    xai_top_logprobs: int
    """An integer between 0 and 20 specifying the number of most likely tokens to return at each position."""

    xai_user: str
    """A unique identifier representing your end-user, which can help xAI to monitor and detect abuse."""

    xai_store_messages: bool
    """Whether to store messages on xAI's servers for conversation continuity.

    A response stored this way records a digest of what it was created from
    ([`history_digest`][pydantic_ai.messages.ModelResponse.history_digest]), so a later request can continue from it
    with `xai_previous_response_id`.
    """

    xai_previous_response_id: str
    """The ID of a stored response to continue the conversation from, such as an earlier response's
    [`provider_response_id`][pydantic_ai.messages.ModelResponse.provider_response_id].

    The stored response holds the messages it was created from, the instructions included. When the response is in the
    `message_history`, only the messages after it are sent, without the instructions. If the instructions or the
    history before it have changed since, or the response was stored without a digest (by an earlier release), the
    request starts over instead: it sends the whole history and the instructions, and doesn't continue from the
    response. Without the response in the `message_history`, the request
    sends what it's given, the instructions included, so the model may see the instructions twice. A conversation
    started from an id with no stored response in the history should keep passing that id on later turns: the response
    it produced is unsigned, so naming that response instead starts over and drops the earlier context.
    """

    xai_include_encrypted_content: bool
    """Whether to include the encrypted content in the response.

    Corresponds to the `use_encrypted_content` value of the model settings in the Responses API.
    """

    xai_include_code_execution_output: bool
    """Whether to include the code execution results in the response.

    Corresponds to the `code_interpreter_call.outputs` value of the `include` parameter in the Responses API.
    """

    xai_include_web_search_output: bool
    """Whether to include the web search results in the response.

    Corresponds to the `web_search_call.action.sources` value of the `include` parameter in the Responses API.
    """

    xai_include_inline_citations: bool
    """Whether to include inline citations in the response.

    Corresponds to the `inline_citations` option in the xAI `include` parameter.
    Defaults to the value of `citations` for text output, and takes precedence over it when set.
    """

    xai_include_mcp_output: bool
    """Whether to include the MCP results in the response.

    Corresponds to the `mcp_call.outputs` value of the `include` parameter in the Responses API.
    """

    xai_include_x_search_output: bool
    """Whether to include the X search results in the response.

    Corresponds to the `x_search_call.outputs` value of the `include` parameter in the Responses API.
    """

    xai_include_collections_search_output: bool
    """Whether to include the collections search results in the response.

    Corresponds to the `collections_search_call.outputs` value of the `include` parameter in the Responses API.
    """

    xai_include_attachment_search_output: bool
    """Whether to include the attachment search results in the response.

    Defaults to `False`.

    Corresponds to `INCLUDE_OPTION_ATTACHMENT_SEARCH_CALL_OUTPUT` in the xAI SDK.
    """

    xai_reasoning_effort: GrokReasoningEffort
    """Reasoning effort level for Grok reasoning models.

    See https://docs.x.ai for details.
    """

    xai_max_turns: int
    """Maximum number of agentic turns xAI's server-side tool loop may take.

    Only affects requests that use xAI's server-side native tools (e.g. web search, code
    execution, X search): xAI iterates up to this many turns — calling those server-side tools
    and processing their results — before returning a final response. It has no effect on ordinary
    client-side tools or on Pydantic AI's own agent loop; use [`UsageLimits`][pydantic_ai.usage.UsageLimits]
    to bound those.

    With parallel tool calls enabled, multiple tool calls can occur within a single turn, so
    `xai_max_turns` does not necessarily equal the total number of tool calls made.
    """

    xai_agent_count: int
    """Number of agents for xAI multi-agent models (e.g. `grok-4.20-multi-agent`).

    Forwarded to `chat.create(agent_count=...)`. Documented values are `4` and `16`; more
    agents increase token usage and latency. Only affects multi-agent models; other models
    ignore it. The multi-agent API is in beta, so the accepted values may change.
    """


# Mapping of XaiModelSettings keys to xAI SDK parameter names.
# Most keys are the same, but some differ (e.g., 'stop_sequences' -> 'stop').
_XAI_MODEL_SETTINGS_MAPPING: dict[str, str] = {
    'temperature': 'temperature',
    'top_p': 'top_p',
    'max_tokens': 'max_tokens',
    'stop_sequences': 'stop',
    'parallel_tool_calls': 'parallel_tool_calls',
    'seed': 'seed',
    'xai_logprobs': 'logprobs',
    'xai_top_logprobs': 'top_logprobs',
    'xai_user': 'user',
    'xai_store_messages': 'store_messages',
    'xai_previous_response_id': 'previous_response_id',
    'xai_reasoning_effort': 'reasoning_effort',
    'xai_max_turns': 'max_turns',
    'xai_agent_count': 'agent_count',
}


class XaiModel(Model[AsyncClient]):
    """A model that uses the xAI SDK to interact with xAI models."""

    # The xAI SDK has no audio or video content.
    _unsupported_file_inputs = frozenset({'audio', 'video'})
    # Tool results are text-only here, so a tool's files go on the user channel, framed.
    _relocates_tool_files = True
    _names_every_tool_file = True

    # Every Grok model rejects `presence_penalty` and `frequency_penalty` with a 400 (verified live 2026-11-04).
    unsupported_settings = frozenset(
        {
            'extra_body',
            'extra_headers',
            'frequency_penalty',
            'logit_bias',
            'max_retries',
            'presence_penalty',
            'timeout',
            'top_k',
        }
    )

    _model_name: str
    _provider: Provider[AsyncClient]
    _history_digest_key: bytes | None

    def __init__(
        self,
        model_name: XaiModelName,
        *,
        provider: Literal['xai'] | Provider[AsyncClient] = 'xai',
        profile: ModelProfileSpec | None = None,
        settings: ModelSettings | None = None,
        history_digest_key: bytes | None = None,
    ):
        """Initialize the xAI model.

        Args:
            model_name: The name of the xAI model to use (e.g., "grok-4.3")
            provider: The provider to use for API calls. Defaults to `'xai'`.
            profile: Optional model profile specification. Defaults to a profile picked by the provider based on the model name.
            settings: Optional model settings.
            history_digest_key: A secret to key each stored response's
                [`history_digest`][pydantic_ai.messages.ModelResponse.history_digest] with (an HMAC-SHA256), so
                stored history can't be used to test guesses at content redacted from it later. Every model
                continuing the same conversations needs the same key; a response recorded with another key, or
                none, is resent rather than continued from.
        """
        self._model_name = model_name
        self._history_digest_key = history_digest_key

        if isinstance(provider, str):
            provider = infer_provider(provider)
        self._provider = provider

        super().__init__(settings=settings, profile=profile)

        # Uploaded document file IDs, keyed by a SHA-256 hash of the uploaded bytes,
        # so the same document is uploaded only once per model instance.
        self._uploaded_document_ids: dict[str, str] = {}

    @property
    def client(self) -> 'AsyncClient':
        return self._provider.client

    @property
    def model_name(self) -> str:
        """The model name."""
        return self._model_name

    @property
    def system(self) -> str:
        """The model provider."""
        return 'xai'

    @cached_property
    def profile(self) -> GrokModelProfile:
        return cast(GrokModelProfile, super().profile)

    def _unsupported_settings(self) -> frozenset[str]:
        if self.profile.get('grok_supports_stop_sequences', True):
            return self.unsupported_settings
        return self.unsupported_settings | {'stop_sequences'}

    @classmethod
    def supported_native_tools(cls) -> frozenset[type[AbstractNativeTool]]:
        """Return the set of builtin tool types this model can handle."""
        return frozenset({WebSearchTool, CodeExecutionTool, MCPServerTool, XSearchTool, FileSearchTool})

    def unsupported_native_tool_settings(self, native_tool: AbstractNativeTool) -> frozenset[str]:
        """Return `native_tool`'s restricting settings other than the domain filters xAI's web search applies."""
        if isinstance(native_tool, WebSearchTool):
            return native_tool.restricting_settings - {'allowed_domains', 'blocked_domains'}
        return frozenset()

    async def _map_messages(
        self,
        messages: list[ModelMessage],
        model_request_parameters: ModelRequestParameters,
        *,
        continued: ModelResponse | None,
        instruction_parts: list[InstructionPart] | None,
    ) -> list[chat_types.chat_pb2.Message]:
        """Convert pydantic_ai messages to xAI SDK messages.

        `continued` is the stored response a request continues from, which `messages` follow: the server holds it and
        what it was created from, the instructions included, so they aren't sent.
        """
        xai_messages: list[chat_types.chat_pb2.Message] = []
        # xAI expects tool results in the same order as tool calls.
        #
        # Pydantic AI doesn't guarantee tool-result part ordering, so we track
        # tool call order as we walk message history and reorder tool results.
        pending_tool_call_ids: list[str] = []
        if continued is not None:
            pending_tool_call_ids.extend(_tool_call_ids(continued))

        for message in messages:
            match message:
                case ModelRequest():
                    mapped_request_parts = await self._map_request_parts(
                        message.parts,
                        pending_tool_call_ids,
                    )
                    xai_messages.extend(mapped_request_parts)
                case ModelResponse():
                    xai_messages.extend(self._map_response_parts(message))
                    pending_tool_call_ids.extend(_tool_call_ids(message))
                case _:
                    assert_never(message)

        # Insert instructions as system messages after existing system messages if present
        if continued is None and instruction_parts:
            system_prompt_count = next(
                (i for i, m in enumerate(xai_messages) if m.role != chat_types.chat_pb2.MessageRole.ROLE_SYSTEM),
                len(xai_messages),
            )
            xai_messages[system_prompt_count:system_prompt_count] = [system(part.content) for part in instruction_parts]

        return xai_messages

    async def _map_request_parts(
        self,
        parts: Sequence[ModelRequestPart],
        pending_tool_call_ids: list[str],
    ) -> list[chat_types.chat_pb2.Message]:
        """Map ModelRequest parts to xAI messages."""
        xai_messages: list[chat_types.chat_pb2.Message] = []
        tool_results: list[ToolReturnPart] = []
        # Where each tool result sits among the mapped messages; the first is where they all go.
        tool_result_positions: list[int] = []

        for part in _sendable_request_parts(parts):
            if isinstance(part, SystemPromptPart):
                xai_messages.append(system(part.content))
            elif isinstance(part, UserPromptPart):
                if user_msg := await self._map_user_prompt(part):
                    xai_messages.append(user_msg)
            elif isinstance(part, ToolReturnPart):
                tool_result_positions.append(len(xai_messages))
                tool_results.append(part)
            elif isinstance(part, (InstructionBaselinePart, InstructionDeltaPart)):
                raise _unprojected_instruction_delta_error()
            elif isinstance(part, _UnpreparedPart):  # pragma: no cover
                raise _unprepared_part_error(part)
            elif isinstance(part, SpeechPart):  # pragma: no cover
                # Unconverted realtime speech; `prepare_messages` turns these into `UserPromptPart`s in `Model.prepare_messages`.
                raise _unconverted_speech_part_error()
            else:
                assert_never(part)

        if tool_results:
            # Not after the other parts: one that follows them (such as a lookalike note about the preceding tool
            # result) would come between the tool call and its result. The results' files stay last: a lookalike
            # note about one says "following".
            results, files = await self._map_tool_results(tool_results, pending_tool_call_ids)
            xai_messages[tool_result_positions[0] : tool_result_positions[0]] = results
            xai_messages.extend(files)

        return xai_messages

    async def _map_tool_results(
        self, tool_results: list[ToolReturnPart], pending_tool_call_ids: list[str]
    ) -> tuple[list[chat_types.chat_pb2.Message], list[chat_types.chat_pb2.Message]]:
        """Map a request's tool results to xAI messages, in the order their calls were made.

        Returns the tool messages and the message holding their files, when they have any.
        """
        xai_messages: list[chat_types.chat_pb2.Message] = []
        # Sort tool results by requested order, then emit
        order = {id: i for i, id in enumerate(pending_tool_call_ids)}
        tool_results.sort(key=lambda p: order.get(p.tool_call_id, float('inf')))
        file_content: list[UserContent] = []
        for part in tool_results:
            text, files = part.model_response_str_and_user_content()
            xai_messages.append(tool_result(text, tool_call_id=part.tool_call_id))
            file_content.extend(files)
        file_messages: list[chat_types.chat_pb2.Message] = []
        if file_content and (
            user_msg := await self._map_user_prompt(UserPromptPart(content=file_content))
        ):  # pragma: no branch
            file_messages.append(user_msg)
        return xai_messages, file_messages

    def _user_files_named_by_identifier(self, part: UserPromptPart) -> Sequence[MultiModalContent]:
        """The documents of user prompt `part`, which `_map_user_prompt` uploads under their identifier."""
        if isinstance(part.content, str):
            return ()
        return [
            item
            for item in part.content
            if isinstance(item, DocumentUrl) or (isinstance(item, BinaryContent) and item.is_document)
        ]

    def _map_response_parts(self, response: ModelResponse) -> list[chat_types.chat_pb2.Message]:
        """Map ModelResponse parts to xAI assistant messages (one message per part).

        Thinking and server-side tool parts are sent natively when this model accepts their encrypted data,
        which includes history recorded under the pre-v2 `grok` name: see `Model.accepts_stateless_artifacts`.
        """
        messages: list[chat_types.chat_pb2.Message] = []

        # Track builtin tool calls by tool_call_id to update their status with return parts
        builtin_calls: dict[str, chat_types.chat_pb2.ToolCall] = {}

        for item in response.parts:
            match item:
                case TextPart():
                    messages.append(assistant(item.content))
                case ThinkingPart():
                    if (
                        thinking_msg := self._map_thinking_part(item, self.accepts_stateless_artifacts(response, item))
                    ) is not None:
                        messages.append(thinking_msg)
                case ToolCallPart():
                    client_side_tool_call = self._map_tool_call(item)
                    self._append_tool_call(messages, client_side_tool_call)
                case NativeToolCallPart():
                    self._append_builtin_tool_call_part(item, response, messages, builtin_calls)
                case NativeToolReturnPart():
                    if self.accepts_stateless_artifacts(response, item) and (
                        tool_msg := self._map_builtin_tool_return_part(item, builtin_calls)
                    ):
                        messages.append(tool_msg)
                case FilePart():
                    # Files generated by models (e.g., from CodeExecutionTool) are not sent back
                    pass
                case CompactionPart():  # pragma: no cover
                    # Compaction parts are not sent back to models that don't support compaction.
                    pass
                case SpeechPart():  # pragma: no cover
                    # Unconverted realtime speech; `prepare_messages` turns these into `TextPart`s in `Model.prepare_messages`.
                    raise _unconverted_speech_part_error()
                case _:
                    assert_never(item)

        return messages

    def _replays_native_tool_part(
        self, response: ModelResponse, part: NativeToolCallPart | NativeToolReturnPart
    ) -> bool:
        # The rule `_map_response_parts` sends native tool parts back by: a call that maps to an xAI tool call, and a
        # result with its call, which carries the result's status.
        if not self.accepts_stateless_artifacts(response, part):
            return False
        if isinstance(part, NativeToolCallPart):
            return self._map_builtin_tool_call_part(part) is not None
        return any(
            isinstance(call, NativeToolCallPart)
            and call.tool_call_id == part.tool_call_id
            and self._replays_native_tool_part(response, call)
            for call in response.parts
        )

    def _append_builtin_tool_call_part(
        self,
        item: NativeToolCallPart,
        response: ModelResponse,
        messages: list[chat_types.chat_pb2.Message],
        builtin_calls: dict[str, chat_types.chat_pb2.ToolCall],
    ) -> None:
        """Append a `NativeToolCallPart` this model accepts as a tool call, and track it for its return part."""
        builtin_call = self._map_builtin_tool_call_part(item)
        if builtin_call and self.accepts_stateless_artifacts(response, item):
            self._append_tool_call(messages, builtin_call)
            # Track specific tool calls for status updates
            # Note: tool_call_id is always truthy here since _map_builtin_tool_call_part
            # returns None when tool_call_id is empty
            if item.tool_call_id:  # pragma: no branch
                builtin_calls[item.tool_call_id] = builtin_call

    @staticmethod
    def _map_builtin_tool_return_part(
        item: NativeToolReturnPart, builtin_calls: dict[str, chat_types.chat_pb2.ToolCall]
    ) -> chat_types.chat_pb2.Message | None:
        """Apply a return part to its call, and map its encrypted result to a tool message if it has one.

        A failed return marks its call as failed. An encrypted result is replayed as the tool turn it came in as,
        paired with its call by `tool_call_id`, matching `xai_sdk`'s `Chat.append`.
        """
        if not item.tool_call_id or (call := builtin_calls.get(item.tool_call_id)) is None:
            return None
        details = item.provider_details or {}
        if details.get('status') == 'failed':
            call.status = chat_types.chat_pb2.TOOL_CALL_STATUS_FAILED
            if error_msg := details.get('error'):
                call.error_message = str(error_msg)
        if not (encrypted_content := details.get('encrypted_content')):
            return None
        return chat_types.chat_pb2.Message(
            role=chat_types.chat_pb2.MessageRole.ROLE_TOOL,
            content=[chat_types.text('')],
            encrypted_content=encrypted_content,
            tool_calls=[call],
            tool_call_id=item.tool_call_id,
        )

    @staticmethod
    def _append_tool_call(messages: list[chat_types.chat_pb2.Message], tool_call: chat_types.chat_pb2.ToolCall) -> None:
        """Attach a tool call to the most recent assistant message, or create a new one.

        Attaching to the preceding assistant message keeps an encrypted reasoning trace grouped with
        the tool calls it produced, matching `xai_sdk`'s `Chat.append`. A replayed server-side tool
        result is a tool message, which a following call must not be attached to.
        """
        if messages and messages[-1].role == chat_types.chat_pb2.MessageRole.ROLE_ASSISTANT:
            messages[-1].tool_calls.append(tool_call)
        else:
            msg = assistant('')
            msg.tool_calls.append(tool_call)
            messages.append(msg)

    def _map_thinking_part(self, item: ThinkingPart, native: bool) -> chat_types.chat_pb2.Message | None:
        """Map a `ThinkingPart` into a single xAI assistant message.

        - Native xAI thinking (with optional signature), which `native` says this model accepts, is sent via
          `reasoning_content`/`encrypted_content`
        - Non-xAI (or non-native) thinking is preserved by wrapping in the model profile's thinking tags
        """
        if native and (item.content or item.signature):
            msg = assistant('')
            if item.content:
                msg.reasoning_content = item.content
            if item.signature:
                msg.encrypted_content = item.signature
            return msg
        elif item.content:
            start_tag, end_tag = self.profile.get('thinking_tags', DEFAULT_THINKING_TAGS)
            return assistant('\n'.join([start_tag, item.content, end_tag]))
        else:
            return None

    def _map_tool_call(self, tool_call_part: ToolCallPart) -> chat_types.chat_pb2.ToolCall:
        """Map a ToolCallPart to an xAI SDK ToolCall."""
        return chat_types.chat_pb2.ToolCall(
            id=tool_call_part.tool_call_id,
            type=chat_types.chat_pb2.TOOL_CALL_TYPE_CLIENT_SIDE_TOOL,
            status=chat_types.chat_pb2.TOOL_CALL_STATUS_COMPLETED,
            function=chat_types.chat_pb2.FunctionCall(
                name=tool_call_part.tool_name,
                arguments=tool_call_part.args_as_json_str(),
            ),
        )

    def _map_builtin_tool_call_part(self, item: NativeToolCallPart) -> chat_types.chat_pb2.ToolCall | None:
        """Map a NativeToolCallPart to an xAI SDK ToolCall with appropriate type and status."""
        if not item.tool_call_id:
            return None

        if item.tool_name == CodeExecutionTool.kind:
            return chat_types.chat_pb2.ToolCall(
                id=item.tool_call_id,
                type=chat_types.chat_pb2.TOOL_CALL_TYPE_CODE_EXECUTION_TOOL,
                status=chat_types.chat_pb2.TOOL_CALL_STATUS_COMPLETED,
                function=chat_types.chat_pb2.FunctionCall(
                    name=CodeExecutionTool.kind,
                    arguments=item.args_as_json_str(),
                ),
            )
        elif item.tool_name == WebSearchTool.kind:
            function_name = (item.provider_details or {}).get('function_name', WebSearchTool.kind)
            return chat_types.chat_pb2.ToolCall(
                id=item.tool_call_id,
                type=chat_types.chat_pb2.TOOL_CALL_TYPE_WEB_SEARCH_TOOL,
                status=chat_types.chat_pb2.TOOL_CALL_STATUS_COMPLETED,
                function=chat_types.chat_pb2.FunctionCall(
                    name=function_name,
                    arguments=item.args_as_json_str(),
                ),
            )
        elif item.tool_name == XSearchTool.kind:
            function_name = (item.provider_details or {}).get('function_name', XSearchTool.kind)
            return chat_types.chat_pb2.ToolCall(
                id=item.tool_call_id,
                type=chat_types.chat_pb2.TOOL_CALL_TYPE_X_SEARCH_TOOL,
                status=chat_types.chat_pb2.TOOL_CALL_STATUS_COMPLETED,
                function=chat_types.chat_pb2.FunctionCall(
                    name=function_name,
                    arguments=item.args_as_json_str(),
                ),
            )
        elif item.tool_name.startswith(MCPServerTool.kind):
            # Extract server label from tool_name (format: 'mcp_server:server_label')
            server_label = item.tool_name.split(':', 1)[1] if ':' in item.tool_name else item.tool_name
            args_dict = item.args_as_dict() or {}
            # Extract tool_name and tool_args from the structured args (matches OpenAI/Anthropic pattern)
            actual_tool_name = args_dict.get('tool_name', '')
            tool_args = args_dict.get('tool_args', {})
            # Construct the full function name in xAI's format: 'server_label.tool_name'
            function_name = f'{server_label}.{actual_tool_name}' if actual_tool_name else server_label
            return chat_types.chat_pb2.ToolCall(
                id=item.tool_call_id,
                type=chat_types.chat_pb2.TOOL_CALL_TYPE_MCP_TOOL,
                status=chat_types.chat_pb2.TOOL_CALL_STATUS_COMPLETED,
                function=chat_types.chat_pb2.FunctionCall(
                    name=function_name,
                    arguments=json.dumps(tool_args),
                ),
            )
        elif item.tool_name == FileSearchTool.kind:
            function_name = (item.provider_details or {}).get('function_name', FileSearchTool.kind)
            return chat_types.chat_pb2.ToolCall(
                id=item.tool_call_id,
                type=chat_types.chat_pb2.TOOL_CALL_TYPE_COLLECTIONS_SEARCH_TOOL,
                status=chat_types.chat_pb2.TOOL_CALL_STATUS_COMPLETED,
                function=chat_types.chat_pb2.FunctionCall(
                    name=function_name,
                    arguments=item.args_as_json_str(),
                ),
            )
        elif item.tool_name == _ATTACHMENT_SEARCH_TOOL_NAME:
            function_name = (item.provider_details or {}).get('function_name', _ATTACHMENT_SEARCH_TOOL_NAME)
            return chat_types.chat_pb2.ToolCall(
                id=item.tool_call_id,
                type=chat_types.chat_pb2.TOOL_CALL_TYPE_ATTACHMENT_SEARCH_TOOL,
                status=chat_types.chat_pb2.TOOL_CALL_STATUS_COMPLETED,
                function=chat_types.chat_pb2.FunctionCall(
                    name=function_name,
                    arguments=item.args_as_json_str(),
                ),
            )
        return None

    async def _upload_file_to_xai(self, data: bytes, filename: str) -> str:
        """Upload a file to xAI files API and return the file ID.

        Bytes this model instance already uploaded reuse the earlier file ID instead of uploading again,
        so the file keeps the name it was first uploaded with.

        Args:
            data: The file content as bytes
            filename: The filename to use for the upload

        Returns:
            The file ID from xAI
        """
        cache_key = hashlib.sha256(data).hexdigest()
        if (file_id := self._uploaded_document_ids.get(cache_key)) is not None:
            return file_id
        with _map_api_errors(self.model_name):
            uploaded_file = await self._provider.client.files.upload(data, filename=filename)
        self._uploaded_document_ids[cache_key] = uploaded_file.id
        return uploaded_file.id

    async def _map_user_prompt(self, part: UserPromptPart) -> chat_types.chat_pb2.Message | None:
        """Map a UserPromptPart to an xAI user message."""
        if isinstance(part.content, str):
            return user(part.content)

        # Handle complex content (images, text, etc.)
        content_items: list[chat_types.Content] = []

        for item in part.content:
            if (content_item := await self._map_user_content(item)) is not None:
                content_items.append(content_item)

        if content_items:
            return user(*content_items)

        return None

    async def _map_user_content(self, item: UserContent) -> chat_types.Content | None:
        """Map one item of user prompt content to xAI content, or `None` for an item xAI doesn't take."""
        match item:
            case str():
                return item
            case TextContent():
                return item.content
            case ImageUrl():
                return await self._map_image_url(item)
            case BinaryContent():
                return await self._map_binary_content(item)
            case AudioUrl():
                raise _FeatureUnsupportedNotImplementedError(
                    self.model_name, 'audio_input', 'AudioUrl is not supported in xAI user prompts'
                )
            case DocumentUrl():
                return await self._map_document_url(item)
            case VideoUrl():
                raise _FeatureUnsupportedNotImplementedError(
                    self.model_name, 'video_input', 'VideoUrl is not supported in xAI user prompts'
                )
            case UploadedFile():
                self._validate_uploaded_file_provider(item)
                return file(item.file_id)
            case CachePoint():
                # xAI doesn't support prompt caching via CachePoint, so we filter it out
                return None
            case _:
                assert_never(item)

    @staticmethod
    async def _map_image_url(item: ImageUrl) -> chat_types.Content:
        # Get detail from vendor_metadata if available
        detail: chat_types.ImageDetail = 'auto'
        if item.vendor_metadata and 'detail' in item.vendor_metadata:
            detail = item.vendor_metadata['detail']
        image_url = item.url
        if item.force_download:
            downloaded = await _download_item(item, data_format='base64_uri', type_format='extension')
            image_url = downloaded['data']
        return image(image_url, detail=detail)

    async def _map_binary_content(self, item: BinaryContent) -> chat_types.Content:
        if item.is_image:
            # Convert binary content to data URI and use image()
            image_detail: chat_types.ImageDetail = 'auto'
            if item.vendor_metadata and 'detail' in item.vendor_metadata:
                image_detail = item.vendor_metadata['detail']
            return image(item.data_uri, detail=image_detail)
        elif item.is_audio:
            raise _FeatureUnsupportedNotImplementedError(
                self.model_name, 'audio_input', 'BinaryContent with audio is not supported in xAI user prompts'
            )
        elif item.is_document:
            # Upload document to xAI files API and reference it
            filename = item.identifier or f'document.{item.format}'
            file_id = await self._upload_file_to_xai(item.data, filename)
            return file(file_id)
        elif item.is_video:
            raise _FeatureUnsupportedNotImplementedError(
                self.model_name, 'video_input', 'BinaryContent with video is not supported in xAI user prompts'
            )
        else:  # pragma: no cover
            raise RuntimeError(f'Unsupported binary content type: {item.media_type}')

    async def _map_document_url(self, item: DocumentUrl) -> chat_types.Content:
        # Download on every request, so each one is checked against its own `force_download` permission,
        # then upload to xAI files API (skipped when these bytes were uploaded before)
        downloaded = await _download_item(item, data_format='bytes')
        filename = item.identifier or 'document'
        # Add the document extension for the downloaded media type, when one is known and the identifier lacks it
        extension = _document_format(downloaded['data_type'])
        if extension and not filename.lower().endswith(f'.{extension}'):
            filename = f'{filename}.{extension}'

        file_id = await self._upload_file_to_xai(downloaded['data'], filename)
        return file(file_id)

    def _request_thinks(
        self, model_settings: ModelSettings | None, model_request_parameters: ModelRequestParameters
    ) -> bool:
        # `xai_reasoning_effort` takes precedence over unified thinking, as in `_create_chat`.
        reasoning_effort = cast(XaiModelSettings, model_settings or {}).get('xai_reasoning_effort')
        if reasoning_effort is not None:
            return reasoning_effort != 'none'
        return super()._request_thinks(model_settings, model_request_parameters)

    def _settings_overriding_thinking(self, model_settings: Mapping[str, object]) -> tuple[str, ...]:
        # A set `xai_reasoning_effort` replaces the unified mapping in `_create_chat`.
        return ('xai_reasoning_effort',) if 'xai_reasoning_effort' in model_settings else ()

    def _get_tool_choice(
        self,
        model_settings: XaiModelSettings,
        model_request_parameters: ModelRequestParameters,
    ) -> tuple[dict[str, ToolDefinition], Literal['none', 'required', 'auto'] | chat_pb2.ToolChoice | None]:
        """Determine which tools to send and the API tool_choice value.

        Returns:
            A tuple of (filtered_tool_defs, tool_choice).
        """
        resolved_tool_choice = resolve_tool_choice(model_settings, model_request_parameters)
        tool_defs = model_request_parameters.declared_tool_defs

        forcing = resolved_tool_choice == 'required' or (
            isinstance(resolved_tool_choice, tuple) and resolved_tool_choice[0] == 'required'
        )
        supports_forcing = forcing and support_tool_forcing(
            self.model_name,
            model_settings,
            tool_forcing_unavailable_reason(
                self.profile,
                thinking=self._request_thinks(model_settings, model_request_parameters),
                thinking_remedy="Disable thinking with `thinking=False` or `xai_reasoning_effort='none'`",
            ),
            disables_thinking=self._forced_tool_choice_disables_thinking(model_settings, model_request_parameters),
        )

        tool_choice: Literal['none', 'required', 'auto'] | chat_pb2.ToolChoice
        match resolved_tool_choice:
            case 'auto' | 'none':
                tool_choice = resolved_tool_choice
            case 'required':
                tool_choice = 'required' if supports_forcing else 'auto'
            case ('required', tool_names) if len(tool_names) == 1 and supports_forcing:
                tool_choice = required_tool(next(iter(tool_names)))
            case (tool_choice_mode, tool_names):
                # xAI's tool choice names at most one tool, and xAI doesn't support limiting tools via API arg, so any
                # other choice is sent by filtering so the model can only see the requested tools. Breaks caching.
                tool_defs = {k: v for k, v in tool_defs.items() if k in tool_names}
                tool_choice = 'required' if tool_choice_mode == 'required' and supports_forcing else 'auto'
            case _:
                assert_never(resolved_tool_choice)

        if not tool_defs:
            return tool_defs, None

        return tool_defs, tool_choice

    async def _create_chat(
        self,
        messages: list[ModelMessage],
        model_settings: XaiModelSettings,
        model_request_parameters: ModelRequestParameters,
    ) -> Any:
        """Create an xAI chat instance with common setup for both request and stream.

        Returns:
            The xAI SDK chat object, ready to call .sample() or .stream() on.
        """
        # Convert messages to xAI format
        instruction_parts = self._get_instruction_parts(messages, model_request_parameters)
        continued, messages, model_settings = _continuation(
            messages, model_settings, instruction_parts, self._history_digest_key
        )
        xai_messages = await self._map_messages(
            messages, model_request_parameters, continued=continued, instruction_parts=instruction_parts
        )

        # Resolve tool_choice and filter function tools
        filtered_tool_defs, resolved_tool_choice = self._get_tool_choice(model_settings, model_request_parameters)

        # Convert tools: combine built-in (server-side) tools and custom (client-side) tools
        tools: list[chat_types.chat_pb2.Tool] = []
        if model_request_parameters.native_tools:
            tools.extend(_get_native_tools(model_request_parameters))
        if filtered_tool_defs:
            tools.extend(_map_tools(filtered_tool_defs))
        tools_param = tools if tools else None

        # Determine final tool_choice
        tool_choice: Literal['none', 'required', 'auto'] | chat_pb2.ToolChoice | None
        if resolved_tool_choice is not None:
            tool_choice = resolved_tool_choice
        elif tools_param:
            tool_choice = 'auto'
        else:
            tool_choice = None

        # Set response_format based on the output_mode
        profile = self.profile
        response_format: chat_pb2.ResponseFormat | None = None
        if model_request_parameters.output_mode == 'native':
            output_object = model_request_parameters.output_object
            assert output_object is not None
            response_format = _map_json_schema(output_object)
        elif (
            model_request_parameters.output_mode == 'prompted'
            and not tools_param
            and profile.get('supports_json_object_output', False)
        ):  # pragma: no branch
            response_format = _map_json_object()

        # Map model settings to xAI SDK parameters
        xai_settings = _map_model_settings(model_settings, self._unsupported_settings())

        # Fall back to unified thinking when xai_reasoning_effort is not set.
        if 'reasoning_effort' not in xai_settings and model_request_parameters.thinking is not None:
            reasoning_effort = _map_reasoning_effort(model_request_parameters.thinking, profile)
            if reasoning_effort is not None:
                xai_settings['reasoning_effort'] = reasoning_effort

        # Populate use_encrypted_content and include based on model settings
        use_encrypted_content = model_settings.get('xai_include_encrypted_content') or False
        include = self._map_include_options(model_settings, model_request_parameters)

        # Create and return chat instance
        return self._provider.client.chat.create(
            model=self._model_name,
            messages=xai_messages,
            tools=tools_param,
            tool_choice=tool_choice,
            response_format=response_format,
            use_encrypted_content=use_encrypted_content,
            include=include,
            **xai_settings,
        )

    @staticmethod
    def _map_include_options(
        model_settings: XaiModelSettings, model_request_parameters: ModelRequestParameters
    ) -> list[chat_pb2.IncludeOption]:
        """Map the `xai_include_*` settings, and what turns them on implicitly, to the request's `include` options."""
        include: list[chat_pb2.IncludeOption] = []
        if model_settings.get('xai_include_code_execution_output'):
            include.append(chat_pb2.IncludeOption.INCLUDE_OPTION_CODE_EXECUTION_CALL_OUTPUT)
        if model_settings.get('xai_include_web_search_output'):
            include.append(chat_pb2.IncludeOption.INCLUDE_OPTION_WEB_SEARCH_CALL_OUTPUT)
        # With inline citations on, the model answers in cited text instead of calling the output tool, and writes its
        # citation markers into native output, so `citations` only turns them on for text output.
        if model_settings.get(
            'xai_include_inline_citations',
            model_settings.get('citations', False) and model_request_parameters.output_mode == 'text',
        ):
            include.append(chat_pb2.IncludeOption.INCLUDE_OPTION_INLINE_CITATIONS)
        if model_settings.get('xai_include_x_search_output') or any(
            isinstance(tool, XSearchTool) and tool.include_output for tool in model_request_parameters.native_tools
        ):
            include.append(chat_pb2.IncludeOption.INCLUDE_OPTION_X_SEARCH_CALL_OUTPUT)
        if model_settings.get('xai_include_collections_search_output'):
            include.append(chat_pb2.IncludeOption.INCLUDE_OPTION_COLLECTIONS_SEARCH_CALL_OUTPUT)
        if model_settings.get('xai_include_attachment_search_output'):
            include.append(chat_pb2.IncludeOption.INCLUDE_OPTION_ATTACHMENT_SEARCH_CALL_OUTPUT)
        if model_settings.get('xai_include_mcp_output'):
            include.append(chat_pb2.IncludeOption.INCLUDE_OPTION_MCP_CALL_OUTPUT)
        return include

    async def request(
        self,
        messages: list[ModelMessage],
        model_settings: ModelSettings | None,
        model_request_parameters: ModelRequestParameters,
    ) -> ModelResponse:
        """Make a request to the xAI model."""
        check_allow_model_requests()
        model_settings, model_request_parameters = self.prepare_request(
            model_settings,
            model_request_parameters,
        )

        settings = cast(XaiModelSettings, model_settings or {})
        # What the digest covers is taken before the request goes out, so redacting the shared history while it is
        # pending can't change what a response is signed over from what xAI was sent.
        history = self._history_to_record(messages, settings, model_request_parameters)
        chat = await self._create_chat(messages, settings, model_request_parameters)
        with _map_api_errors(self.model_name):
            response = await chat.sample()
        return with_history_digest(self._process_response(response), history, bind_response_id=True)

    @asynccontextmanager
    async def request_stream(
        self,
        messages: list[ModelMessage],
        model_settings: ModelSettings | None,
        model_request_parameters: ModelRequestParameters,
        run_context: RunContext[Any] | None = None,
    ) -> AsyncGenerator[StreamedResponse]:
        """Make a streaming request to the xAI model."""
        check_allow_model_requests()
        model_settings, model_request_parameters = self.prepare_request(
            model_settings,
            model_request_parameters,
        )

        settings = cast(XaiModelSettings, model_settings or {})
        history = self._history_to_record(messages, settings, model_request_parameters)
        chat = await self._create_chat(messages, settings, model_request_parameters)
        response_stream = chat.stream()
        try:
            streamed_response = await self._process_streamed_response(
                response_stream, model_request_parameters, history=history
            )
            yield streamed_response
        finally:
            aclose = getattr(response_stream, 'aclose', None)
            if aclose is not None:  # pragma: no branch
                await aclose()

    def _history_to_record(
        self,
        messages: Sequence[ModelMessage],
        settings: XaiModelSettings,
        model_request_parameters: ModelRequestParameters,
    ) -> Hasher | None:
        """What a stored response is created from, to digest with it, so a later request can continue from it.

        `messages` is the whole history, also when the request continued from an earlier response, since the server
        holds that one and what it was created from too. The instructions go first, as the server holds them. `None`
        when the request started from a response it can't verify, or the messages aren't stored.
        """
        if not settings.get('xai_store_messages'):
            return None
        instruction_parts = self._get_instruction_parts(messages, model_request_parameters)
        continued, _, sent = _continuation(list(messages), settings, instruction_parts, self._history_digest_key)
        if continued is None and sent.get('xai_previous_response_id'):
            # Started from a response this request can't verify (an id of the application's own): xAI holds a history
            # the digest wouldn't cover, so a response of it is not signed, and only continues by id.
            return None
        return _history_hasher(messages, instruction_parts, self._history_digest_key)

    def _process_response(self, response: chat_types.Response) -> ModelResponse:
        """Convert xAI SDK response to pydantic_ai ModelResponse.

        Processes response.proto.outputs to extract (in order):
        - ThinkingPart: For reasoning/thinking content
        - TextPart: For text content
        - ToolCallPart: For client-side tool calls
        - NativeToolCallPart + NativeToolReturnPart: For server-side (builtin) tool calls
        """
        parts: list[ModelResponsePart] = []
        outputs = response.proto.outputs

        for output in outputs:
            message = output.message

            # A server-side tool's result comes encrypted on its `ROLE_TOOL` output. It belongs on the return part
            # so it can be replayed as a tool turn paired with its call, not as reasoning.
            encrypted_result = (
                message.encrypted_content if message.role == chat_types.chat_pb2.MessageRole.ROLE_TOOL else ''
            )
            encrypted_reasoning = '' if encrypted_result else message.encrypted_content

            # Add reasoning/thinking content if present
            if message.reasoning_content or encrypted_reasoning:
                signature = encrypted_reasoning or None
                parts.append(
                    ThinkingPart(
                        content=message.reasoning_content or '',
                        signature=signature,
                        provider_name=self.system if signature else None,
                    )
                )

            # Add text content from assistant messages
            if message.content and message.role == chat_types.chat_pb2.MessageRole.ROLE_ASSISTANT:
                parts.append(self._map_text_output(output))

            # Process tool calls in this output
            parts.extend(self._map_output_tool_calls(message, encrypted_result))

        # xAI returns x_search results as top-level `response.citations` (URL strings) rather than
        # on the ROLE_TOOL message's `content`. Surface them on the corresponding return part so
        # users who set `include_output=True` can actually see the citations.
        _attach_x_search_citations(
            (p for p in parts if isinstance(p, NativeToolReturnPart) and p.tool_name == XSearchTool.kind),
            response.citations,
        )

        # Convert usage with detailed token information
        usage = _extract_usage(response, self._model_name, self._provider.name, self._provider.base_url)

        return ModelResponse(
            parts=parts,
            usage=usage,
            model_name=self._model_name,
            timestamp=response.created,
            provider_name=self.system,
            provider_url=self._provider.base_url,
            canonical_system=self._canonical_system_stamp,
            provider_response_id=response.id,
            finish_reason=_map_finish_reason(response),
            provider_details=_service_tier_details(response),
        )

    def _map_text_output(self, output: chat_pb2.CompletionOutput) -> TextPart:
        """Map an assistant output's text, with its logprobs and inline citations, to a `TextPart`."""
        message = output.message
        part_provider_details: dict[str, Any] | None = None
        if output.logprobs and output.logprobs.content:
            part_provider_details = {'logprobs': _map_logprobs(output.logprobs)}
        citations = _map_citations(message.citations, message.content)
        if citations:
            part_provider_details = {
                **(part_provider_details or {}),
                **_citations_provider_details(message.citations),
            }
        return TextPart(
            content=message.content,
            provider_name=self.system if citations else None,
            provider_details=part_provider_details,
            citations=citations,
        )

    def _map_output_tool_calls(
        self, message: chat_pb2.CompletionMessage, encrypted_result: str
    ) -> Iterator[ModelResponsePart]:
        """Map an output's tool calls to parts, attaching the output's encrypted tool result to the first return part."""
        for tool_call in message.tool_calls:
            tool_result_content = _get_tool_result_content(message.content)
            _, part = _create_tool_call_part(
                tool_call,
                tool_result_content,
                self.system,
                message_role=message.role,
            )
            if encrypted_result and isinstance(part, NativeToolReturnPart):
                # `xai_sdk` pairs a tool output with its first call, so only that return part carries the result.
                _attach_encrypted_result(part, encrypted_result)
                encrypted_result = ''
            yield part

    async def _process_streamed_response(
        self,
        response: AsyncIterator[tuple[chat_types.Response, Any]],
        model_request_parameters: ModelRequestParameters,
        *,
        history: Hasher | None = None,
    ) -> 'XaiStreamedResponse':
        """Process a streamed response, and prepare a streaming response to return."""
        peekable_response: _utils.PeekableAsyncStream[
            tuple[chat_types.Response, chat_types.Chunk],
            AsyncIterator[tuple[chat_types.Response, Any]],
        ] = _utils.PeekableAsyncStream(response)
        with _map_api_errors(self.model_name):
            first_item = await peekable_response.peek()
        if isinstance(first_item, _utils.Unset):
            raise ModelEmptyResponseError(self.model_name, 'Streamed response ended without content or tool calls')

        first_response, _ = first_item

        streamed_response = XaiStreamedResponse(
            model_request_parameters=model_request_parameters,
            _model_name=self._model_name,
            _response=peekable_response,
            _timestamp=first_response.created,
            _provider=self._provider,
            _history=history,
        )
        streamed_response.canonical_system = self._canonical_system_stamp
        return streamed_response


@dataclass
class XaiStreamedResponse(StreamedResponse):
    """Implementation of `StreamedResponse` for xAI SDK."""

    _model_name: str
    _response: _utils.PeekableAsyncStream[
        tuple[chat_types.Response, chat_types.Chunk],
        AsyncIterator[tuple[chat_types.Response, Any]],
    ]
    _timestamp: datetime
    _provider: Provider[AsyncClient]
    _history: Hasher | None = None
    """What this response was created from, digested with its parts as `ModelResponse.history_digest`."""
    # State to avoid re-emitting duplicate events.
    _encrypted_contents: dict[int, str] = field(default_factory=dict[int, str], init=False)
    _seen_tool_call_ids: set[str] = field(default_factory=set[str], init=False)
    _seen_tool_return_ids: set[str] = field(default_factory=set[str], init=False)
    _last_tool_return_content: dict[str, dict[str, Any] | str | None] = field(
        default_factory=dict[str, dict[str, Any] | str | None], init=False
    )
    # Track previous tool call args to compute deltas from the accumulated response.
    _prev_tool_call_args: dict[str, str] = field(default_factory=dict[str, str], init=False)
    # xAI exposes x_search results as top-level `response.citations` that only arrive with the
    # final chunk. Track the emitted x_search return parts so we can backfill their content
    # once the stream completes.
    _x_search_return_parts: dict[str, NativeToolReturnPart] = field(
        default_factory=dict[str, NativeToolReturnPart], init=False
    )
    # A server-side tool's encrypted result arrives on its `ROLE_TOOL` output, possibly in pieces. Track
    # those outputs, the call each one answers, and that call's latest return part, which carries the result
    # received so far.
    _tool_output_indices: set[int] = field(default_factory=set[int], init=False)
    _tool_output_calls: dict[int, str] = field(default_factory=dict[int, str], init=False)
    _tool_return_parts: dict[str, NativeToolReturnPart] = field(
        default_factory=dict[str, NativeToolReturnPart], init=False
    )

    def get(self) -> ModelResponse:
        response = super().get()
        if self._history is None:
            return response
        # The stream keeps building on the parts it hands out, so a caller editing one snapshot's parts would change what
        # a later snapshot is signed over: each snapshot gets its own copy.
        response = replace(response, parts=copy.deepcopy(response.parts))
        # A snapshot taken mid-stream already carries the provider's response id, so signing it would let a client keep
        # it, and have the id restore the full response after xAI finishes.
        if response.state != 'complete' or response.finish_reason is None:
            return response
        return with_history_digest(response, self._history, bind_response_id=True)

    def get_stream_cancel_errors(self) -> tuple[type[BaseException], ...]:
        return (grpc.RpcError,)

    async def close_stream(self) -> None:
        await self._response.aclose()

    @property
    def system(self) -> str:
        """The model provider system name."""
        return self._provider.name

    @property
    def provider_url(self) -> str:
        """Get the provider base URL."""
        return self._provider.base_url

    def _update_response_state(self, response: chat_types.Response) -> None:
        """Update response state including usage, response ID, and finish reason."""
        # Update usage (SDK Response always provides a usage object)
        self._usage = _extract_usage(response, self._model_name, self._provider.name, self._provider.base_url)

        # Set provider response ID (only set once)
        if response.id and self.provider_response_id is None:
            self.provider_response_id = response.id

        # Only assign when a real reason is present. Intermediate chunks carry REASON_INVALID (-> None),
        # and a trailing chunk can regress the accumulated proto back to REASON_INVALID after the real
        # reason arrived, so the guard also preserves the last real value.
        if (finish_reason := _map_finish_reason(response)) is not None:
            self.finish_reason = finish_reason

        if details := _service_tier_details(response):
            self.provider_details = {**(self.provider_details or {}), **details}

    def _collect_reasoning_events(self, chunk: chat_types.Chunk) -> Iterator[ModelResponseStreamEvent]:
        """Collect thinking events from this chunk's output deltas, one thinking part per output.

        With server-side tools, one response has several outputs (e.g. reasoning and a tool call, the tool result,
        then more reasoning and the answer), each with its own reasoning and encrypted content, like
        `XaiModel._process_response` builds one `ThinkingPart` per output. `_encrypted_contents` accumulates each
        output's encrypted content, which can arrive in pieces, as the signature replaces the previous one.

        A `ROLE_TOOL` output's encrypted content is the tool's result, not reasoning: it goes on the return part of
        the call it answers, kept up to date as pieces arrive so a stream cut short still records what it got.
        """
        encrypted_contents = self._encrypted_contents
        for output in chunk.proto.outputs:
            delta = output.delta
            if delta.role == chat_pb2.MessageRole.ROLE_TOOL:
                self._tool_output_indices.add(output.index)
            if not delta.reasoning_content and not delta.encrypted_content:
                continue
            if delta.encrypted_content:
                encrypted_contents[output.index] = encrypted_contents.get(output.index, '') + delta.encrypted_content
            if output.index in self._tool_output_indices:
                if delta.encrypted_content and (tool_call_id := self._tool_output_calls.get(output.index)):
                    _attach_encrypted_result(self._tool_return_parts[tool_call_id], encrypted_contents[output.index])
                continue
            signature = encrypted_contents.get(output.index)
            yield from self._parts_manager.handle_thinking_delta(
                vendor_part_id=f'reasoning-{output.index}',
                content=delta.reasoning_content or None,
                signature=signature if delta.encrypted_content else None,
                # Only set provider_name when we have an encrypted signature to send back.
                provider_name=self.system if signature else None,
            )

    def _handle_server_side_tool_call(
        self, tool_call: chat_pb2.ToolCall, delta: chat_pb2.Delta, output_index: int
    ) -> Iterator[ModelResponseStreamEvent]:
        """Handle a single server-side tool call delta, yielding stream events."""
        builtin_tool_name = _get_builtin_tool_name(tool_call)

        if delta.role == chat_pb2.MessageRole.ROLE_ASSISTANT:
            yield from self._handle_server_side_tool_call_part(tool_call, builtin_tool_name)
        elif delta.role == chat_pb2.MessageRole.ROLE_TOOL:
            yield from self._handle_server_side_tool_return_part(tool_call, builtin_tool_name, delta, output_index)

    def _handle_server_side_tool_call_part(
        self, tool_call: chat_pb2.ToolCall, builtin_tool_name: str
    ) -> Iterator[ModelResponseStreamEvent]:
        # Emit the call part once per tool_call_id.
        if tool_call.id in self._seen_tool_call_ids:
            return
        self._seen_tool_call_ids.add(tool_call.id)

        if builtin_tool_name.startswith(MCPServerTool.kind):
            parsed_args = _build_mcp_tool_call_args(tool_call)
        else:
            parsed_args = _parse_tool_args(tool_call.function.arguments)
        call_part = NativeToolCallPart(
            tool_name=builtin_tool_name,
            args=parsed_args,
            tool_call_id=tool_call.id,
            provider_name=self.system,
            provider_details={'function_name': tool_call.function.name},
        )
        if builtin_tool_name == CodeExecutionTool.kind:
            call_part.otel_metadata = {'code_arg_name': 'code', 'code_arg_language': 'python'}
        yield self._parts_manager.handle_part(vendor_part_id=tool_call.id, part=call_part)

    def _handle_server_side_tool_return_part(
        self, tool_call: chat_pb2.ToolCall, builtin_tool_name: str, delta: chat_pb2.Delta, output_index: int
    ) -> Iterator[ModelResponseStreamEvent]:
        # Emit the return part once per tool_call_id.
        return_vendor_id = f'{tool_call.id}_return'
        tool_result_content = _get_tool_result_content(delta.content)
        if return_vendor_id in self._seen_tool_return_ids and tool_result_content == self._last_tool_return_content.get(
            return_vendor_id
        ):
            return
        self._seen_tool_return_ids.add(return_vendor_id)
        self._last_tool_return_content[return_vendor_id] = tool_result_content
        return_part = NativeToolReturnPart(
            tool_name=builtin_tool_name,
            content=tool_result_content,
            tool_call_id=tool_call.id,
            provider_name=self.system,
            provider_details=_failed_tool_call_details(tool_call),
        )
        if builtin_tool_name == XSearchTool.kind:
            self._x_search_return_parts[return_vendor_id] = return_part
        # `xai_sdk` pairs a tool output with its first call, so only that return part carries the result.
        first_call_id = self._tool_output_calls.setdefault(output_index, tool_call.id)
        self._tool_return_parts[tool_call.id] = return_part
        if first_call_id == tool_call.id and (encrypted_result := self._encrypted_contents.get(output_index)):
            _attach_encrypted_result(return_part, encrypted_result)
        yield self._parts_manager.handle_part(vendor_part_id=return_vendor_id, part=return_part)

    def _handle_client_side_tool_call(
        self, response: chat_types.Response, tool_call: chat_pb2.ToolCall
    ) -> Iterator[ModelResponseStreamEvent]:
        # Client-side tools: emit args as deltas so UI adapters receive PartDeltaEvents
        # (not repeated PartStartEvents). Use accumulated args from response.tool_calls
        # and compute the delta.
        accumulated = next((tc for tc in response.tool_calls if tc.id == tool_call.id), None)
        accumulated_args = (
            accumulated.function.arguments
            if accumulated is not None and accumulated.function.arguments
            else tool_call.function.arguments
        )
        prev_args = self._prev_tool_call_args.get(tool_call.id, '')
        is_new_tool_call = tool_call.id not in self._prev_tool_call_args
        args_changed = accumulated_args != prev_args

        if is_new_tool_call or args_changed:
            # Compute delta: if accumulated starts with prev, extract the new portion.
            if accumulated_args.startswith(prev_args):
                args_delta = accumulated_args[len(prev_args) :] or None
            else:
                args_delta = accumulated_args or None
            self._prev_tool_call_args[tool_call.id] = accumulated_args
            yield from self._parts_manager.handle_tool_call_delta_events(
                vendor_part_id=tool_call.id,
                # Only pass tool_name on the first call; it would be appended otherwise.
                tool_name=tool_call.function.name if is_new_tool_call else None,
                args=args_delta,
                tool_call_id=tool_call.id,
            )

    def _map_chunk(self, response: chat_types.Response, chunk: chat_types.Chunk) -> Iterator[ModelResponseStreamEvent]:
        yield from self._collect_reasoning_events(chunk)

        # Handle text content (property filters for ROLE_ASSISTANT)
        if chunk.content:
            yield from self._parts_manager.handle_text_delta(
                vendor_part_id=None,
                content=chunk.content,
            )

        # Handle tool calls/tool results from *this chunk*.
        #
        # Important: xAI SDK `Response` is an accumulated view; `response.tool_calls` includes tool calls from
        # previous chunks. Iterating over it would re-emit tool calls repeatedly. Instead, we read tool calls
        # from the chunk's deltas which represent what changed in this frame.
        for output_chunk in chunk.proto.outputs:
            delta = output_chunk.delta
            if not delta.tool_calls:
                continue
            for tool_call in delta.tool_calls:
                if not tool_call.function.name:
                    continue

                if tool_call.type != chat_pb2.ToolCallType.TOOL_CALL_TYPE_CLIENT_SIDE_TOOL:
                    yield from self._handle_server_side_tool_call(tool_call, delta, output_chunk.index)
                else:
                    yield from self._handle_client_side_tool_call(response, tool_call)

    async def _get_event_iterator(self) -> AsyncIterator[ModelResponseStreamEvent]:
        with _map_api_errors(self._model_name, in_stream=True):
            last_citations: Sequence[str] = ()
            last_response: chat_types.Response | None = None

            async for response, chunk in self._response:
                self._update_response_state(response)
                last_citations = response.citations
                last_response = response

                for event in self._map_chunk(response, chunk):
                    yield event

            # Backfill x_search return parts with the top-level response citations, which xAI only
            # populates alongside the final chunk. We mutate the existing part in place rather than
            # re-emitting via `handle_part`: the parts manager holds the same object reference we
            # tracked in `_x_search_return_parts`, so the mutation is reflected in the final
            # `ModelResponse` without emitting a duplicate `PartStartEvent` at the same index.
            _attach_x_search_citations(self._x_search_return_parts.values(), last_citations)

            # `_process_streamed_response` peeks the first item before creating this response.
            if last_response is not None:  # pragma: no branch
                for event in self._attach_inline_citations(last_response):
                    yield event

    def _attach_inline_citations(self, response: chat_types.Response) -> Iterator[ModelResponseStreamEvent]:
        """Attach the final response's inline citations to the last streamed text part.

        xAI citation offsets address one assistant output's full text, so citations are only attached when the last text
        part holds exactly that text.
        """
        parts = self._parts_manager.get_parts()
        if not parts or not isinstance(text_part := parts[-1], TextPart):
            return
        messages = [
            output.message
            for output in response.proto.outputs
            if output.message.role == chat_pb2.MessageRole.ROLE_ASSISTANT and output.message.citations
        ]
        if len(messages) != 1 or messages[0].content != text_part.content:
            return
        if citations := _map_citations(messages[0].citations, text_part.content):
            yield from self._parts_manager.handle_text_delta(
                vendor_part_id=None,
                content='',
                provider_name=self.provider_name,
                provider_details=_citations_provider_details(messages[0].citations),
                citations=citations,
            )

    @property
    def model_name(self) -> str:
        """Get the model name of the response."""
        return self._model_name

    @property
    def provider_name(self) -> str:
        """The model provider."""
        return self.system

    @property
    def timestamp(self) -> datetime:
        """Get the timestamp of the response."""
        return self._timestamp


def _map_json_schema(o: OutputObjectDefinition) -> chat_pb2.ResponseFormat:
    """Convert OutputObjectDefinition to xAI ResponseFormat protobuf object."""
    return chat_pb2.ResponseFormat(
        format_type=chat_pb2.FORMAT_TYPE_JSON_SCHEMA,
        schema=json.dumps(o.json_schema),
    )


def _map_json_object() -> chat_pb2.ResponseFormat:
    """Create a ResponseFormat for JSON object mode (prompted output)."""
    return chat_pb2.ResponseFormat(format_type=chat_pb2.FORMAT_TYPE_JSON_OBJECT)


def _map_model_settings(model_settings: XaiModelSettings, unsupported: frozenset[str]) -> dict[str, Any]:
    """Map pydantic_ai ModelSettings to xAI SDK parameters, leaving out the ones the model doesn't support."""
    xai_settings = {
        _XAI_MODEL_SETTINGS_MAPPING[key]: value
        for key, value in model_settings.items()
        if key in _XAI_MODEL_SETTINGS_MAPPING and key not in unsupported
    }
    # xAI has only a standard and a priority tier: `'auto'` and `'flex'` are omitted.
    if (service_tier := model_settings.get('service_tier')) in ('default', 'priority'):
        xai_settings['service_tier'] = service_tier
    return xai_settings


def _service_tier_details(response: chat_types.Response) -> dict[str, str] | None:
    """The `provider_details` naming the tier xAI served `response` at, or `None` if xAI didn't report one.

    The SDK reads an unset tier as `'default'`, so only a tier set on the proto is recorded.
    """
    return {'service_tier': response.service_tier} if response.proto.service_tier else None


def _map_tools(tool_defs: dict[str, ToolDefinition]) -> list[chat_types.chat_pb2.Tool]:
    """Convert pydantic_ai tool definitions to xAI SDK tools."""
    return [
        tool(
            name=tool_def.name,
            description=tool_def.description or '',
            parameters=tool_def.parameters_json_schema,
        )
        for tool_def in tool_defs.values()
    ]


def _get_native_tools(model_request_parameters: ModelRequestParameters) -> list[chat_types.chat_pb2.Tool]:
    """Convert pydantic_ai built-in tools to xAI SDK server-side tools."""
    tools: list[chat_types.chat_pb2.Tool] = []
    for builtin_tool in model_request_parameters.native_tools:
        if isinstance(builtin_tool, WebSearchTool):
            # Note: `search_context_size` is not supported by xAI.
            user_location = builtin_tool.user_location or {}
            tools.append(
                web_search(
                    excluded_domains=builtin_tool.blocked_domains,
                    allowed_domains=builtin_tool.allowed_domains,
                    enable_image_understanding=False,
                    user_location_country=user_location.get('country'),
                    user_location_city=user_location.get('city'),
                    user_location_region=user_location.get('region'),
                    user_location_timezone=user_location.get('timezone'),
                )
            )
        elif isinstance(builtin_tool, CodeExecutionTool):
            tools.append(code_execution())
        elif isinstance(builtin_tool, MCPServerTool):
            tools.append(
                mcp(
                    server_url=builtin_tool.url,
                    server_label=builtin_tool.id,
                    server_description=builtin_tool.description,
                    allowed_tool_names=builtin_tool.allowed_tools,
                    authorization=builtin_tool.authorization_token,
                    extra_headers=builtin_tool.headers,
                )
            )
        elif isinstance(builtin_tool, XSearchTool):
            tools.append(
                x_search(
                    from_date=builtin_tool.from_date,
                    to_date=builtin_tool.to_date,
                    allowed_x_handles=builtin_tool.allowed_x_handles,
                    excluded_x_handles=builtin_tool.excluded_x_handles,
                    enable_image_understanding=builtin_tool.enable_image_understanding,
                    enable_video_understanding=builtin_tool.enable_video_understanding,
                )
            )
        elif isinstance(builtin_tool, FileSearchTool):
            provider_settings = (builtin_tool.provider_settings or {}).get('xai', {})
            tools.append(
                collections_search(
                    collection_ids=list(builtin_tool.file_store_ids),
                    limit=builtin_tool.max_num_results,
                    instructions=provider_settings.get('instructions', builtin_tool.instructions),
                    retrieval_mode=provider_settings.get('retrieval_mode', builtin_tool.retrieval_mode),
                )
            )
        else:  # pragma: no cover
            supported = ', '.join(sorted(t.__name__ for t in XaiModel.supported_native_tools()))
            raise UserError(
                f'`{builtin_tool.__class__.__name__}` is not supported by `XaiModel`. '
                f'Supported built-in tools: {supported}.'
            )
    return tools


def _get_builtin_tool_name(tool_call: chat_types.chat_pb2.ToolCall) -> str:
    """Get the PydanticAI tool name for an xAI builtin tool call.

    Maps xAI SDK tool call types to PydanticAI builtin tool names.

    Args:
        tool_call: The xAI SDK tool call.

    Returns:
        The PydanticAI tool name (e.g., 'web_search', 'code_execution').
    """
    tool_type = get_tool_call_type(tool_call)

    if tool_type == 'web_search_tool':
        return WebSearchTool.kind
    elif tool_type == 'code_execution_tool':
        return CodeExecutionTool.kind
    elif tool_type == 'mcp_tool':
        # Extract server label from "server_label.tool_name" format
        function_name = tool_call.function.name
        server_label = function_name.split('.', 1)[0] if '.' in function_name else function_name
        return f'{MCPServerTool.kind}:{server_label}'
    elif tool_type == 'x_search_tool':
        return XSearchTool.kind
    elif tool_type == 'collections_search_tool':
        return FileSearchTool.kind
    elif tool_type == 'attachment_search_tool':
        return _ATTACHMENT_SEARCH_TOOL_NAME
    else:
        # Unknown tool type - use function name
        return tool_call.function.name


def _map_server_side_tools_used_to_name(server_side_tool: usage_pb2.ServerSideTool) -> str:
    """Map xAI SDK ServerSideTool enum from usage.server_side_tools_used to a tool name.

    Args:
        server_side_tool: The ServerSideTool enum value from usage.server_side_tools_used.

    Returns:
        The tool name (e.g., 'web_search', 'code_execution').
    """
    mapping = {
        usage_pb2.SERVER_SIDE_TOOL_WEB_SEARCH: WebSearchTool.kind,
        usage_pb2.SERVER_SIDE_TOOL_CODE_EXECUTION: CodeExecutionTool.kind,
        usage_pb2.SERVER_SIDE_TOOL_MCP: MCPServerTool.kind,
        usage_pb2.SERVER_SIDE_TOOL_X_SEARCH: XSearchTool.kind,
        usage_pb2.SERVER_SIDE_TOOL_COLLECTIONS_SEARCH: FileSearchTool.kind,
        usage_pb2.SERVER_SIDE_TOOL_ATTACHMENT_SEARCH: _ATTACHMENT_SEARCH_TOOL_NAME,
        usage_pb2.SERVER_SIDE_TOOL_VIEW_IMAGE: 'view_image',
        usage_pb2.SERVER_SIDE_TOOL_VIEW_X_VIDEO: 'view_x_video',
    }
    return mapping.get(server_side_tool, 'unknown')


def _extract_usage(
    response: chat_types.Response,
    model: str,
    provider: str,
    provider_url: str,
) -> RequestUsage:
    """Extract usage information from xAI SDK response.

    Extracts token counts and additional usage details including:
    - reasoning_tokens: Tokens used for model reasoning/thinking
    - cache_read_tokens: Tokens read from prompt cache
    - server_side_tools_used: Count of server-side (built-in) tools executed
    """
    usage_obj = response.usage

    # Build usage data dict with all integer fields for genai-prices extraction
    usage_data: dict[str, int] = {
        'prompt_tokens': usage_obj.prompt_tokens or 0,
        'completion_tokens': usage_obj.completion_tokens or 0,
    }

    # Add reasoning tokens if available (optional attribute)
    if usage_obj.reasoning_tokens:
        usage_data['reasoning_tokens'] = usage_obj.reasoning_tokens

    # Add cached prompt tokens if available (optional attribute)
    if usage_obj.cached_prompt_text_tokens:
        usage_data['cached_prompt_text_tokens'] = usage_obj.cached_prompt_text_tokens

    # Aggregate server-side tools used by PydanticAI builtin tool name
    if usage_obj.server_side_tools_used:
        tool_counts: dict[str, int] = defaultdict(int)
        for server_side_tool in usage_obj.server_side_tools_used:
            tool_name = _map_server_side_tools_used_to_name(server_side_tool)
            tool_counts[tool_name] += 1
        # Add each tool as a separate details entry (server_side_tools must be flattened to comply with details being dict[str, int])
        for tool_name, count in tool_counts.items():
            usage_data[f'server_side_tools_{tool_name}'] = count

    # Build details from non-standard fields
    details = {
        k: v
        for k, v in usage_data.items()
        if k not in {'prompt_tokens', 'completion_tokens', 'cached_prompt_text_tokens'}
    }

    extracted = RequestUsage.extract(
        dict(model=model, usage=usage_data),
        provider=provider,
        provider_url=provider_url,
        provider_fallback='x-ai',  # genai-prices provider ID is 'x-ai'
        details=details or None,
    )

    # Ensure token counts are set even if genai-prices extraction failed
    if extracted.input_tokens == 0 and usage_data['prompt_tokens']:
        extracted.input_tokens = usage_data['prompt_tokens']
    if extracted.output_tokens == 0 and usage_data['completion_tokens']:
        extracted.output_tokens = usage_data['completion_tokens']

    return extracted


def _attach_encrypted_result(part: NativeToolReturnPart, encrypted_result: str) -> None:
    """Store a server-side tool's encrypted result on its return part, for `_map_response_parts` to replay."""
    part.provider_details = {**(part.provider_details or {}), 'encrypted_content': encrypted_result}


def _attach_x_search_citations(
    x_search_return_parts: Iterable[NativeToolReturnPart],
    citations: Sequence[str],
) -> None:
    """Populate x_search return parts' content with the top-level response citations.

    xAI's API returns X search results as a flat list of URL strings on `response.citations`,
    never on the ROLE_TOOL message's `content`, so this unconditionally overwrites each part's
    `content`. Used by both the non-streaming and streaming paths after filtering upstream so
    callers only pass `NativeToolReturnPart`s belonging to `XSearchTool`.
    """
    if not citations:
        return
    citations_list = list(citations)
    for part in x_search_return_parts:
        part.content = {'citations': citations_list}


def _map_citations(inline_citations: Sequence[chat_pb2.InlineCitation], text: str) -> list[Citation] | None:
    citations: list[Citation] = []
    for inline_citation in inline_citations:
        match inline_citation.WhichOneof('citation'):
            case 'web_citation':
                if not (url := inline_citation.web_citation.url):
                    continue
                source = WebCitationSource(url=url)
            case 'x_citation':
                if not (url := inline_citation.x_citation.url):
                    continue
                source = WebCitationSource(url=url)
            case 'collections_citation':
                # The chunk and collection IDs stay in the raw citation data.
                collection = inline_citation.collections_citation
                if not (collection.file_id or collection.chunk_content):
                    continue
                source = DocumentCitationSource(
                    document_id=collection.file_id or None,
                    excerpts=[collection.chunk_content] if collection.chunk_content else [],
                )
            case _:
                continue

        start, end = inline_citation.start_index, inline_citation.end_index
        citations.append(
            Citation(
                sources=[source],
                anchor=MarkerCitationAnchor(start=start, end=end) if 0 <= start < end <= len(text) else None,
            )
        )
    return citations or None


def _citations_provider_details(inline_citations: Sequence[chat_pb2.InlineCitation]) -> dict[str, Any]:
    """Map xAI inline citations to a dictionary format."""
    citations: list[dict[str, Any]] = []
    for inline_citation in inline_citations:
        citation: dict[str, Any] = {
            'id': inline_citation.id,
            'start_index': inline_citation.start_index,
            'end_index': inline_citation.end_index,
        }
        if inline_citation.HasField('web_citation'):
            citation['web_citation'] = {'url': inline_citation.web_citation.url}
        elif inline_citation.HasField('x_citation'):
            citation['x_citation'] = {'url': inline_citation.x_citation.url}
        elif inline_citation.HasField('collections_citation'):
            collection = inline_citation.collections_citation
            citation['collections_citation'] = {
                'file_id': collection.file_id,
                'chunk_id': collection.chunk_id,
                'chunk_content': collection.chunk_content,
                'score': collection.score,
                'collection_ids': list(collection.collection_ids),
            }
        citations.append(citation)
    return {'citations': citations}


def _get_tool_result_content(content: str) -> dict[str, Any] | str | None:
    """Extract tool result content from a content string.

    Args:
        content: The content string (may be JSON or plain text)

    Returns:
        Tool result content as dict (if JSON), string, or None if no content
    """
    if content:
        try:
            return json.loads(content)
        except (ValueError, RecursionError, TypeError):  # also integers past the digit limit, and deeply nested JSON
            return content
    return None


def _parse_tool_args(arguments: str) -> dict[str, Any]:
    """Parse tool call arguments from JSON string to dict.

    Args:
        arguments: JSON string of tool arguments

    Returns:
        Parsed arguments as dict, or empty dict if parsing fails
    """
    try:
        return json.loads(arguments)
    except (ValueError, RecursionError, TypeError):  # also integers past the digit limit, and deeply nested JSON
        return {}


def _build_mcp_tool_call_args(tool_call: chat_pb2.ToolCall) -> dict[str, Any]:
    """Build args dict for MCP server tool calls.

    Follows the same pattern as OpenAI and Anthropic for MCP tool calls,
    including the actual tool name in the args dict.

    Args:
        tool_call: The xAI SDK tool call.

    Returns:
        Args dict with action, tool_name, and tool_args.
    """
    # xAI provides function name in "server_label.tool_name" format
    function_name = tool_call.function.name
    actual_tool_name = function_name.split('.', 1)[1] if '.' in function_name else function_name
    return {
        'action': 'call_tool',
        'tool_name': actual_tool_name,
        'tool_args': _parse_tool_args(tool_call.function.arguments),
    }


def _failed_tool_call_details(tool_call: chat_pb2.ToolCall) -> dict[str, Any] | None:
    """The `provider_details` that mark a server-side tool call's return part as failed, or `None` if it didn't fail.

    `XaiModel._map_builtin_tool_return_part` reads them to replay the call as failed.
    """
    if tool_call.status == chat_pb2.ToolCallStatus.TOOL_CALL_STATUS_FAILED:
        return {'status': 'failed', 'error': tool_call.error_message}
    return None


def _create_tool_call_part(
    tool_call: chat_pb2.ToolCall,
    tool_result_content: dict[str, Any] | str | None,
    provider_name: str,
    message_role: chat_pb2.MessageRole | None = None,
) -> tuple[str, ModelResponsePart]:
    """Create a part for a tool call, returning (vendor_part_id, part).

    Handles both server-side (builtin) and client-side tool calls.

    Args:
        tool_call: The tool call from the xAI response.
        tool_result_content: The content for the tool result (extracted by caller).
        provider_name: The provider name for builtin tools.
        message_role: The role of the message containing the tool call, if available. For server-side tools in
            non-streamed responses, xAI emits tool *calls* on `ROLE_ASSISTANT` messages and tool *results* on
            `ROLE_TOOL` messages, so for a server-side tool `ROLE_TOOL` gives the return part and any other role the
            call part.

    Returns:
        Tuple of (vendor_part_id, part).
    """
    is_server_side_tool = tool_call.type != chat_pb2.ToolCallType.TOOL_CALL_TYPE_CLIENT_SIDE_TOOL

    if is_server_side_tool:
        builtin_tool_name = _get_builtin_tool_name(tool_call)

        # A failed call is marked `FAILED` on its assistant output as well as on its `ROLE_TOOL` output, so only the
        # role tells the call from the return.
        if message_role == chat_pb2.MessageRole.ROLE_TOOL:
            return (
                f'{tool_call.id}_return',
                NativeToolReturnPart(
                    tool_name=builtin_tool_name,
                    content=tool_result_content,
                    tool_call_id=tool_call.id,
                    provider_name=provider_name,
                    provider_details=_failed_tool_call_details(tool_call),
                ),
            )
        else:
            if builtin_tool_name.startswith(MCPServerTool.kind):
                args = _build_mcp_tool_call_args(tool_call)
            else:
                args = _parse_tool_args(tool_call.function.arguments)
            call_part = NativeToolCallPart(
                tool_name=builtin_tool_name,
                args=args,
                tool_call_id=tool_call.id,
                provider_name=provider_name,
                provider_details={'function_name': tool_call.function.name},
            )
            if builtin_tool_name == CodeExecutionTool.kind:
                call_part.otel_metadata = {'code_arg_name': 'code', 'code_arg_language': 'python'}
            return (tool_call.id, call_part)
    else:
        # Client-side tool call
        return (
            tool_call.id,
            ToolCallPart(
                tool_name=tool_call.function.name,
                args=tool_call.function.arguments,
                tool_call_id=tool_call.id,
            ),
        )


def _map_logprobs(logprobs: chat_types.chat_pb2.LogProbs) -> dict[str, Any]:
    """Map xAI logprobs to a dictionary format."""
    return {
        'content': [
            {
                'token': lp.token,
                'bytes': list(lp.bytes) if lp.bytes else None,
                'logprob': lp.logprob,
                'top_logprobs': [
                    {
                        'token': tlp.token,
                        'bytes': list(tlp.bytes) if tlp.bytes else None,
                        'logprob': tlp.logprob,
                    }
                    for tlp in lp.top_logprobs
                ],
            }
            for lp in logprobs.content
        ]
    }


def _tool_call_ids(response: ModelResponse) -> list[str]:
    return [part.tool_call_id for part in response.parts if isinstance(part, ToolCallPart) and part.tool_call_id]


def _history_hasher(
    messages: Sequence[ModelMessage], instruction_parts: Sequence[InstructionPart] | None, key: bytes | None
) -> Hasher:
    """The history a stored response is created from: the instructions it was sent with, then the messages.

    It's an HMAC with `key`, the model's `history_digest_key`, when there is one.
    """
    return history_hasher(messages, key, leading_instructions=[part.content for part in instruction_parts or ()])


def _continuation(
    messages: list[ModelMessage],
    settings: XaiModelSettings,
    instruction_parts: list[InstructionPart] | None,
    history_digest_key: bytes | None,
) -> tuple[ModelResponse | None, list[ModelMessage], XaiModelSettings]:
    """The stored response a request continues from, the messages it sends, and its settings.

    With `xai_previous_response_id` naming a response in `messages` whose digest still matches the history before it
    and the instructions, only the messages after it go out: the server holds the rest. When they don't match, the
    request starts over: it sends everything and drops the setting, since the server would otherwise continue from
    its own copy of what changed. Without the response in `messages`, the request is sent as given.
    """
    previous_response_id = settings.get('xai_previous_response_id')
    if not previous_response_id:
        return None, messages, settings
    for index in range(len(messages) - 1, -1, -1):
        response = messages[index]
        if isinstance(response, ModelResponse) and response.provider_response_id == previous_response_id:
            # Compared as bytes in constant time: the digest can come from client-held history, and a non-ASCII `str`
            # makes `hmac.compare_digest` raise.
            if response.history_digest is not None and hmac.compare_digest(
                response.history_digest.encode(),
                continuation_digest(
                    _history_hasher(messages[:index], instruction_parts, history_digest_key),
                    response.parts,
                    previous_response_id,
                ).encode(),
            ):
                return response, messages[index + 1 :], settings
            restarted = {key: value for key, value in settings.items() if key != 'xai_previous_response_id'}
            return None, messages, cast(XaiModelSettings, restarted)
    return None, messages, settings
