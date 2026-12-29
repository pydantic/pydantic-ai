"""MCP metadata records (`'mcp_app'` and `'mcp_result'`) `MCPToolset` attaches to tool returns.

This module has no `mcp` dependency, so instrumentation and UI adapters can read and redact
these records without the `mcp` extra.
"""

from __future__ import annotations

import json
from typing import TYPE_CHECKING, Any, Final, Literal, NotRequired, TypeAlias, cast

from pydantic import TypeAdapter, ValidationError
from typing_extensions import TypedDict

from ._utils import is_list, is_str_dict

if TYPE_CHECKING:
    from .tools import ToolDefinition

MCP_APP_METADATA_KEY: Final = 'mcp_app'
"""Key under which the MCP Apps record sits in `ToolReturnPart.metadata`."""

MCP_RESULT_METADATA_KEY: Final = 'mcp_result'
"""Key under which `MCPToolset` stores tool-result `_meta` and `audience=['user']` blocks in `ToolReturnPart.metadata`.

The value is an `MCPResultMetadataWire` encoded as one JSON string: a server controls how deep its `_meta` nests,
and a string keeps that nesting out of every serializer and parser message history goes through.
"""

MCPContentBlockType: TypeAlias = Literal['text', 'image', 'audio', 'resource', 'resource_link']


class MCPContentMetaWire(TypedDict):
    """Wire entry for an assistant-visible MCP content block carrying `_meta` (JSON-encoded with the record)."""

    index: int
    """Zero-based index of the block in `CallToolResult.content`."""

    assistant_index: int
    """Zero-based index of the block among assistant-visible content blocks."""

    type: MCPContentBlockType
    """MCP content block discriminator (`'text'`, `'image'`, `'audio'`, `'resource'`, or `'resource_link'`)."""

    meta: NotRequired[dict[str, Any]]
    """Outer `_meta` on the content block."""

    resource_meta: NotRequired[dict[str, Any]]
    """Inner `resource._meta` when `type == 'resource'` (`EmbeddedResource`)."""

    uri: NotRequired[str]
    """Resource URI when `type` is `'resource'` or `'resource_link'`."""


class MCPUserBlockWire(TypedDict):
    """Wire entry for an `annotations.audience == ['user']` MCP content block (JSON-encoded with the record)."""

    index: int
    """Zero-based index of the block in `CallToolResult.content`."""

    block: dict[str, Any]
    """MCP `ContentBlock` in wire format (`model_dump(by_alias=True, exclude_none=True)`, JSON-encoded with the record)."""


class MCPResultMetadataWire(TypedDict, total=False):
    """Record stored, JSON-encoded as a string, under `ToolReturnPart.metadata['mcp_result']`."""

    meta: dict[str, Any]
    """Cleaned top-level `CallToolResult._meta`."""

    content_meta: list[MCPContentMetaWire]
    """Self-describing per-block `_meta` entries for assistant-visible blocks that carry `_meta`."""

    user_content: list[MCPUserBlockWire]
    """`annotations.audience == ['user']` blocks in MCP wire format."""


class MCPAppToolResult(TypedDict):
    """What a UI needs to render an [MCP App](https://modelcontextprotocol.io/extensions/apps/overview) for one tool call.

    [`MCPToolset`][pydantic_ai.mcp.MCPToolset] attaches this to calls to tools that name a UI resource, under the `'mcp_app'`
    key of [`ToolReturnPart.metadata`][pydantic_ai.messages.ToolReturnPart.metadata], and the UI adapters forward
    it to the frontend. It is never sent to the model.
    """

    resource_uri: str
    """The `ui://` URI of the app's HTML resource, read with
    [`MCPToolset.read_resource_for_app`][pydantic_ai.mcp.MCPToolset.read_resource_for_app]."""

    tool_input: dict[str, Any]
    """The model's arguments that reached the toolset unchanged."""

    result: dict[str, Any]
    """The full MCP `CallToolResult` in wire format (camelCase keys), including `structuredContent`, `_meta` and `isError`."""

    toolset_id: str | None
    """The [`id`][pydantic_ai.mcp.MCPToolset.id] of the toolset that ran the tool, to route resource reads."""


_MCP_APP_TOOL_RESULT_ADAPTER: TypeAdapter[MCPAppToolResult] = TypeAdapter(MCPAppToolResult)


def get_mcp_app_tool_result(metadata: Any) -> MCPAppToolResult | None:
    """Return the MCP Apps record from a tool return's metadata, or `None` if there is no valid one."""
    if not is_str_dict(metadata) or (value := metadata.get(MCP_APP_METADATA_KEY)) is None:
        return None
    try:
        return _MCP_APP_TOOL_RESULT_ADAPTER.validate_python(value)
    except ValidationError:
        return None


def redact_mcp_app_binary(metadata: Any) -> Any:
    """Return tool return metadata with the binary data in its MCP Apps record's result dropped.

    The record keeps the result in wire form, so image, audio and blob data are base64 strings that
    instrumentation's `include_binary_content=False` can't recognize as binary on its own.
    """
    if not (
        is_str_dict(metadata)
        and is_str_dict(app := metadata.get(MCP_APP_METADATA_KEY))
        and is_str_dict(result := app.get('result'))
        and isinstance(content := result.get('content'), list)
    ):
        return metadata
    blocks = [_redact_wire_block(block) for block in cast(list[Any], content)]
    return {**metadata, MCP_APP_METADATA_KEY: {**app, 'result': {**result, 'content': blocks}}}


def redact_mcp_metadata_binary(metadata: Any) -> Any:
    """Return tool return metadata with binary payloads in MCP Apps and MCP result wire blocks dropped.

    An MCP result record that can't be decoded is dropped whole, as it can't be shown to hold no binary data.
    """
    metadata = redact_mcp_app_binary(metadata)
    if not (is_str_dict(metadata) and isinstance(encoded := metadata.get(MCP_RESULT_METADATA_KEY), str)):
        return metadata
    try:
        mcp_result = json.loads(encoded)
        if not (is_str_dict(mcp_result) and is_list(user_content := mcp_result.get('user_content'))):
            return metadata
        redacted: list[Any] = [
            {**entry, 'block': _redact_wire_block(entry['block'])} if is_str_dict(entry) and 'block' in entry else entry
            for entry in user_content
        ]
        encoded = json.dumps({**mcp_result, 'user_content': redacted})
    except (ValueError, RecursionError):
        return {key: value for key, value in metadata.items() if key != MCP_RESULT_METADATA_KEY}
    return {**metadata, MCP_RESULT_METADATA_KEY: encoded}


def _redact_wire_block(block: Any) -> Any:
    match block:
        case {'type': 'image' | 'audio'}:
            return {key: value for key, value in block.items() if key != 'data'}
        case {'type': 'resource', 'resource': {'blob': _} as resource}:
            return {**block, 'resource': {key: value for key, value in resource.items() if key != 'blob'}}
        case _:
            return block


def app_resource_uri(tool_def: ToolDefinition) -> str | None:
    """Return the MCP Apps UI resource a tool renders with, from `_meta.ui.resourceUri` or the deprecated flat key."""
    match (tool_def.metadata or {}).get('meta'):
        case {'ui': {'resourceUri': str(uri)}} | {'ui/resourceUri': str(uri)}:
            return uri
        case _:
            return None
