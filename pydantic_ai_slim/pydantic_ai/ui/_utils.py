"""Helpers shared by the UI protocol adapters."""

from __future__ import annotations

import warnings
from collections.abc import Mapping, Sequence
from dataclasses import replace
from typing import Any, Final, TypeVar, assert_never, overload

from pydantic import ValidationError
from pydantic_core import PydanticCustomError

from pydantic_ai import messages as _messages
from pydantic_ai._mcp_apps import MCP_APP_METADATA_KEY, MCP_RESULT_METADATA_KEY, MCPAppToolResult
from pydantic_ai._utils import is_str_dict
from pydantic_ai.messages import (
    BaseToolReturnPart,
    BinaryContent,
    CapabilityLoadDeltaPart,
    FileUrl,
    ModelMessage,
    ModelRequest,
    ModelRequestPart,
    ModelResponse,
    ModelResponsePart,
    NativeToolCallPart,
    NativeToolReturnPart,
    RetryPromptPart,  # pyright: ignore[reportDeprecated]
    TextContent,
    ToolAvailabilityDeltaPart,
    ToolCallPart,
    ToolReturnContent,
    ToolReturnPart,
    ToolUIVisibility,
    _multi_modal_content_identifier,  # pyright: ignore[reportPrivateUsage]
    _translate_legacy_retry_part,  # pyright: ignore[reportPrivateUsage]
)

INTERNAL_METADATA_KEY = _messages._PYDANTIC_AI_METADATA_KEY  # pyright: ignore[reportPrivateUsage]
"""Reserved key in UI message metadata for state the adapters own; never read from client-controlled metadata."""
_UI_MESSAGE_ID_KEY = _messages._UI_MESSAGE_ID_KEY  # pyright: ignore[reportPrivateUsage]
_UI_MESSAGE_IDS_KEY = _messages._UI_MESSAGE_IDS_KEY  # pyright: ignore[reportPrivateUsage]

MCP_APPS_UI_TYPE: Final = 'mcp-apps'
"""Name of the UI event that carries an MCP Apps record: the AG-UI activity type and the Vercel AI `data-*` suffix.

The AG-UI MCP Apps middleware fixes this name, and renderers such as CopilotKit's only render activities of this
type. Vercel AI reuses it so both protocols send the same event.
"""

TOOL_INTERRUPTED_BY_ERROR: Final = 'Tool execution was interrupted by an error.'
"""The synthetic result content that closes a pending tool call a run error interrupted."""


def load_provider_details(value: object) -> dict[str, Any] | None:
    """A part's `provider_details` from client-sent metadata, or `None` if it isn't a dict.

    Models read `provider_details` as a dict, so anything else would fail the run.
    """
    return value if is_str_dict(value) else None


def client_file_error(message: str, value: object) -> ValidationError:
    """The `ValidationError` for a client file that can't be decoded.

    [`dispatch_request`][pydantic_ai.ui.UIAdapter.dispatch_request] answers a `ValidationError` from loading
    client-held history with a 422, where a bare `ValueError` would be a 500.
    """
    return ValidationError.from_exception_data(
        'ClientFile',
        [{'type': PydanticCustomError('invalid_client_file', '{message}', {'message': message}), 'input': value}],
    )


def set_ui_message_id(message: ModelMessage, ui_message_id: str) -> None:
    """Keep the UI message id that `message` was loaded from, for `get_ui_message_id` to restore.

    It lives under the reserved `__pydantic_ai__` namespace, which the UI adapters never write to or
    read from client-controlled message metadata.
    """
    set_ui_message_ids(message, (ui_message_id,))


def set_ui_message_ids(message: ModelMessage, ui_message_ids: Sequence[str]) -> None:
    """Keep one or more UI message ids that `message` was loaded from, in order.

    A single id is stored under `ui_message_id` alone; multiple ids also populate `ui_message_ids`
    so `get_ui_message_id` still returns the latest id while `get_ui_message_ids` returns all of them.
    """
    ids = list(dict.fromkeys(ui_message_ids))
    if not ids:
        return
    metadata = message.metadata or {}
    existing_namespace = metadata.get(INTERNAL_METADATA_KEY)
    namespace = dict(existing_namespace) if is_str_dict(existing_namespace) else {}
    namespace[_UI_MESSAGE_ID_KEY] = ids[-1]
    if len(ids) > 1:
        namespace[_UI_MESSAGE_IDS_KEY] = ids
    else:
        namespace.pop(_UI_MESSAGE_IDS_KEY, None)
    message.metadata = {**metadata, INTERNAL_METADATA_KEY: namespace}


def add_ui_message_id(message: ModelMessage, ui_message_id: str) -> None:
    """Record an additional UI message id on `message`, keeping earlier merged ids in order."""
    existing = get_ui_message_ids(message)
    ids = [uid for uid in existing if uid != ui_message_id]
    ids.append(ui_message_id)
    set_ui_message_ids(message, ids)


class UIMessageIdRecorder:
    """Records UI message ids on loaded `ModelMessage`s in linear time across merged user messages."""

    def __init__(self) -> None:
        self._user_target: ModelRequest | None = None
        self._user_ids: dict[str, None] = {}

    def record(self, target: ModelMessage, ui_message_id: str, *, is_user_message: bool) -> None:
        """Record `ui_message_id` on `target`, buffering consecutive user ids for one linear flush."""
        if is_user_message and isinstance(target, ModelRequest):
            if target is not self._user_target:
                self.flush()
                self._user_target = target
                self._user_ids = {}
            self._user_ids.pop(ui_message_id, None)
            self._user_ids[ui_message_id] = None
        else:
            if target is self._user_target:
                self._user_target = None
                self._user_ids = {}
            set_ui_message_id(target, ui_message_id)

    def flush(self) -> None:
        """Write any buffered user message ids to the current user-message target."""
        if self._user_target is not None and self._user_ids:
            set_ui_message_ids(self._user_target, list(self._user_ids))
        self._user_target = None
        self._user_ids = {}


def get_ui_message_id(message: ModelMessage) -> str | None:
    """Return the latest UI message id kept on `message`, if any."""
    ids = get_ui_message_ids(message)
    return ids[-1] if ids else None


def get_ui_message_ids(message: ModelMessage) -> tuple[str, ...]:
    """Return all UI message ids kept on `message`, in order."""
    namespace = (message.metadata or {}).get(INTERNAL_METADATA_KEY)
    return tuple(_messages._extract_ui_message_ids(namespace))  # pyright: ignore[reportPrivateUsage]


def without_ui_message_id(message: ModelMessage) -> ModelMessage:
    """Return a copy of `message` without the UI message id(s) kept by `set_ui_message_id`/`add_ui_message_id`.

    Leaves out the reserved namespace, and then `metadata` itself, if nothing else is left in them.
    """
    metadata = message.metadata
    namespace = (metadata or {}).get(INTERNAL_METADATA_KEY)
    if (
        metadata is None
        or not is_str_dict(namespace)
        or (_UI_MESSAGE_ID_KEY not in namespace and _UI_MESSAGE_IDS_KEY not in namespace)
    ):
        return message
    rest = {key: value for key, value in namespace.items() if key not in (_UI_MESSAGE_ID_KEY, _UI_MESSAGE_IDS_KEY)}
    new_metadata = {key: value for key, value in metadata.items() if key != INTERNAL_METADATA_KEY}
    if rest:
        new_metadata[INTERNAL_METADATA_KEY] = rest
    return replace(message, metadata=new_metadata or None)


def without_internal_text_metadata(content: ToolReturnContent) -> ToolReturnContent:
    """Tool return `content` with the reserved namespace left out of the metadata of each `TextContent` in it.

    For dumping to a client: the framework keeps state there, such as the mark an earlier version put on a frame a capability wrote, and it
    stays server-side like the reserved namespace of message metadata. Sequences and mappings are rebuilt as lists and
    dicts, which dump the same.
    """
    if isinstance(content, TextContent):
        return _messages._text_without_internal_metadata(content)  # pyright: ignore[reportPrivateUsage]
    # `ToolReturnContent` resolves to `Any` at type-check time, so pyright can't infer the element types.
    if isinstance(content, Mapping):
        mapping: Mapping[str, ToolReturnContent] = content  # pyright: ignore[reportUnknownVariableType]
        return {key: without_internal_text_metadata(value) for key, value in mapping.items()}
    if isinstance(content, Sequence) and not isinstance(content, str | bytes | bytearray):
        sequence: Sequence[ToolReturnContent] = content  # pyright: ignore[reportUnknownVariableType]
        return [without_internal_text_metadata(item) for item in sequence]
    return content


def client_error_text(part: BaseToolReturnPart[Any]) -> str:
    """The unwrapped error text of an errored or denied tool return, for sending to a client.

    Like `without_internal_text_metadata`, it leaves the reserved namespace out of the metadata of each
    `TextContent`, which the text otherwise includes as JSON.
    """
    return replace(part, content=without_internal_text_metadata(part.content)).model_response_str(wrap_if_error=False)


def custom_file_identifier(item: BinaryContent | FileUrl) -> str | None:
    """The identifier `load_messages` could not compute again from the file's content, if any.

    `_identifier` alone doesn't say for a `FileUrl`, which keeps the computed hash there after a reload from JSON.
    `BinaryContent` clears a hash-equal identifier itself, so for it the comparison only confirms a custom one.
    """
    identifier = item._identifier  # pyright: ignore[reportPrivateUsage]
    if not identifier:
        return None
    content = item.data if isinstance(item, BinaryContent) else item.url
    return None if identifier == _multi_modal_content_identifier(content) else identifier


def mcp_app_ui_payload(app: MCPAppToolResult) -> dict[str, Any]:
    """Build the payload UI adapters send for an MCP App tool call.

    The keys match the `mcp-apps` activity content of the AG-UI MCP Apps middleware, so frontends can
    share one renderer across protocols. The middleware identifies the server by both `serverId` and
    `serverHash` (a digest of its connection config), and renderers such as CopilotKit's require
    `serverHash`, so the toolset ID fills both.
    """
    payload: dict[str, Any] = {
        'resourceUri': app['resource_uri'],
        'toolInput': app['tool_input'],
        'result': app['result'],
    }
    if app['toolset_id'] is not None:
        payload['serverId'] = payload['serverHash'] = app['toolset_id']
    return payload


_ReturnPartT = TypeVar('_ReturnPartT', ToolReturnPart[Any], NativeToolReturnPart[Any])


def ui_visibility_of(
    part: ToolCallPart | NativeToolCallPart | BaseToolReturnPart[Any],
    *,
    call_visibility: ToolUIVisibility | None,
    default: ToolUIVisibility,
) -> ToolUIVisibility:
    """What a client is sent for `part`: its own stamp, else its call's (for a return), else the adapter's default.

    A value outside `ToolUIVisibility` raises rather than reading as `'public'`.
    """
    visibility = part.ui_visibility or call_visibility or default
    match visibility:
        case 'public' | 'redacted' | 'private':
            return visibility
        case _:
            assert_never(visibility)


def client_tool_return(part: _ReturnPartT, visibility: ToolUIVisibility) -> _ReturnPartT | None:
    """`part` as a client is sent it under `visibility`: `None` when it is `'private'`.

    A `'redacted'` return's content becomes the placeholder, a retry loses the feedback it carries, a native return
    loses the provider's details, and the MCP Apps and MCP result records, which hold raw tool output, leave the
    metadata. The rest of the metadata stays: the events a tool puts there are the channel it chose for the client.
    """
    match visibility:
        case 'public':
            return part
        case 'private':
            return None
        case 'redacted':
            placeholder = '[REDACTED]'
            metadata = part.metadata
            if is_str_dict(metadata) and (MCP_APP_METADATA_KEY in metadata or MCP_RESULT_METADATA_KEY in metadata):
                metadata = {
                    key: value
                    for key, value in metadata.items()
                    if key not in (MCP_APP_METADATA_KEY, MCP_RESULT_METADATA_KEY)
                } or None
            match part:
                case ToolReturnPart():
                    return replace(part, content=placeholder, metadata=metadata, retry=None)
                case NativeToolReturnPart():
                    return replace(part, content=placeholder, metadata=metadata, provider_details=None)
                case _:
                    assert_never(part)
        case _:
            assert_never(visibility)


def warn_client_held_history_with_hidden_tools(*, stacklevel: int) -> None:
    """Warn that a client holding the history sends back what it was sent of a non-public tool as the tool's result."""
    warnings.warn(
        "A tool's `ui_visibility` keeps its result from the client, but the client holds the history, so it sends "
        'back the placeholder (or nothing) as the result and the model loses the real one. '
        "Keep the history on the server with `manage_message_history='server'` or a `conversation_store`.",
        UserWarning,
        stacklevel=stacklevel,
    )


def return_ui_visibility(
    part: BaseToolReturnPart[Any],
    visibility_by_call_id: Mapping[str, ToolUIVisibility],
    default_ui_visibility: ToolUIVisibility,
) -> ToolUIVisibility:
    """What a client is sent for return `part`, by its stamp, else its call's visibility in `visibility_by_call_id`."""
    return ui_visibility_of(
        part, call_visibility=visibility_by_call_id.get(part.tool_call_id), default=default_ui_visibility
    )


@overload
def message_with_parts(message: ModelResponse, parts: list[ModelResponsePart]) -> ModelResponse | None: ...
@overload
def message_with_parts(message: ModelRequest, parts: list[ModelRequestPart]) -> ModelRequest | None: ...
def message_with_parts(
    message: ModelMessage, parts: list[ModelResponsePart] | list[ModelRequestPart]
) -> ModelMessage | None:
    """`message` with the parts `client_view` shows: itself if they are its own, `None` if there are none left."""
    if len(parts) == len(message.parts) and all(new is old for new, old in zip(parts, message.parts)):
        return message
    return replace(message, parts=parts) if parts else None


def client_response_part(
    part: ModelResponsePart, visibility_by_call_id: dict[str, ToolUIVisibility], default_ui_visibility: ToolUIVisibility
) -> ModelResponsePart | None:
    """`part` as a client is sent it; `None` for nothing.

    Each tool call's visibility is recorded in `visibility_by_call_id`, for its return.
    """
    if isinstance(part, (ToolCallPart, NativeToolCallPart)):
        visibility = visibility_by_call_id[part.tool_call_id] = ui_visibility_of(
            part, call_visibility=None, default=default_ui_visibility
        )
        return None if visibility == 'private' else part
    if isinstance(part, NativeToolReturnPart):
        return client_tool_return(part, return_ui_visibility(part, visibility_by_call_id, default_ui_visibility))
    return part


def client_request_part(
    part: ModelRequestPart,
    visibility_by_call_id: Mapping[str, ToolUIVisibility],
    default_ui_visibility: ToolUIVisibility,
) -> ModelRequestPart | None:
    """`part` as `client_view` shows it.

    A legacy retry bound to a tool call is that call's return, as the dumps translate it, so it takes the call's
    visibility; a shown one is left for the dumps to translate.
    """
    if isinstance(part, RetryPromptPart):  # pyright: ignore[reportDeprecated]
        translated = _translate_legacy_retry_part(part)
        if not isinstance(translated, ToolReturnPart):
            return part
        shown = client_tool_return(
            translated, return_ui_visibility(translated, visibility_by_call_id, default_ui_visibility)
        )
        return part if shown is translated else shown
    if isinstance(part, ToolReturnPart):
        return client_tool_return(part, return_ui_visibility(part, visibility_by_call_id, default_ui_visibility))
    return part


def record_tool_ui_visibility(
    visibility_by_tool_name: dict[str, ToolUIVisibility], tool_name: str, visibility: ToolUIVisibility | None
) -> None:
    """Record a `ui_visibility` stamp for `tool_name`: a `'private'` one stands, so a tool once private stays hidden."""
    if visibility is not None and visibility_by_tool_name.get(tool_name) != 'private':
        visibility_by_tool_name[tool_name] = visibility


def record_unloaded_tool_ui_visibilities(
    visibility_by_tool_name: dict[str, ToolUIVisibility], part: CapabilityLoadDeltaPart
) -> None:
    """Record the tools an unload's record keeps as `'private'`, so no reveal of one goes to a client after the unload."""
    if (record := part._prepared_tools) is not None:  # pyright: ignore[reportPrivateUsage]
        for name in record.private:
            record_tool_ui_visibility(visibility_by_tool_name, name, 'private')


def tool_ui_visibilities(messages: Sequence[ModelMessage]) -> dict[str, ToolUIVisibility]:
    """The `ui_visibility` stamps `messages` hold for each function tool, by name.

    Read from its calls and returns, from what an unloaded capability's record keeps of its tools, and from the tools
    a reveal records as `'private'`. A tool stamped `'private'` anywhere is `'private'`, so every availability record
    naming it is hidden alike.
    """
    visibility_by_tool_name: dict[str, ToolUIVisibility] = {}
    for message in messages:
        for part in message.parts:
            if isinstance(part, (ToolCallPart, ToolReturnPart)):
                record_tool_ui_visibility(visibility_by_tool_name, part.tool_name, part.ui_visibility)
            elif isinstance(part, CapabilityLoadDeltaPart):
                record_unloaded_tool_ui_visibilities(visibility_by_tool_name, part)
            elif isinstance(part, ToolAvailabilityDeltaPart):
                for name in part._private_tools:  # pyright: ignore[reportPrivateUsage]
                    record_tool_ui_visibility(visibility_by_tool_name, name, 'private')
    return visibility_by_tool_name


def client_tool_availability_delta(
    part: ToolAvailabilityDeltaPart,
    visibility_by_tool_name: Mapping[str, ToolUIVisibility],
    default_ui_visibility: ToolUIVisibility,
) -> ToolAvailabilityDeltaPart | None:
    """`part` as a client is sent it: its reveals of tools that aren't `'private'`, and `None` if there are none.

    A tool the part records as `'private'` is `'private'`; any other tool's visibility is its stamp in
    `visibility_by_tool_name`, else `default_ui_visibility`. A removal is the
    server's record, which a client is never sent, so a record of removals alone sends nothing.
    """
    private = set(part._private_tools)  # pyright: ignore[reportPrivateUsage]
    added = [
        name
        for name in part.tools_added
        if name not in private and visibility_by_tool_name.get(name, default_ui_visibility) != 'private'
    ]
    if not added:
        return None
    if len(added) == len(part.tools_added) and not part.tools_removed:
        return part
    return replace(part, tools_added=added, tools_removed=[], _private_tools=[])


def client_view(messages: Sequence[ModelMessage], default_ui_visibility: ToolUIVisibility) -> list[ModelMessage]:
    """`messages` as a client is sent them, by each tool part's `ui_visibility` stamp.

    A `'private'` call and its return are left out, a `'redacted'` return gets the placeholder, and a message
    left with no parts is dropped. A part with no stamp takes its call's, then `default_ui_visibility`. A
    `'private'` tool's name is left out of the tool availability records too (see `client_tool_availability_delta`),
    by the stamps anywhere in `messages`. The messages themselves are not changed.
    """
    visibility_by_call_id: dict[str, ToolUIVisibility] = {}
    visibility_by_tool_name = tool_ui_visibilities(messages)
    view: list[ModelMessage] = []
    for message in messages:
        if isinstance(message, ModelResponse):
            response_parts = [
                shown
                for part in message.parts
                if (shown := client_response_part(part, visibility_by_call_id, default_ui_visibility)) is not None
            ]
            projected: ModelMessage | None = message_with_parts(message, response_parts)
        else:
            request_parts = [
                shown
                for part in message.parts
                if (
                    shown := client_tool_availability_delta(part, visibility_by_tool_name, default_ui_visibility)
                    if isinstance(part, ToolAvailabilityDeltaPart)
                    else client_request_part(part, visibility_by_call_id, default_ui_visibility)
                )
                is not None
            ]
            projected = message_with_parts(message, request_parts)
        if projected is not None:
            view.append(projected)
    return view
