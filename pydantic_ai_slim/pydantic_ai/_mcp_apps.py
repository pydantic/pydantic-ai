"""The MCP Apps (SEP-1865) record `MCPToolset` attaches to a tool return.

This module has no `mcp` dependency, so the UI adapters can read the record without the `mcp` extra.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Final, cast

from pydantic import TypeAdapter, ValidationError
from typing_extensions import TypedDict

from ._utils import is_str_dict
from .exceptions import UserError
from .messages import ModelResponse, ToolCallPart

if TYPE_CHECKING:
    from .tools import RunContext, ToolDefinition

MCP_APP_METADATA_KEY: Final = 'mcp_app'
"""Key under which the record sits in `ToolReturnPart.metadata`."""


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


def model_call_args(ctx: RunContext[Any]) -> dict[str, Any]:
    """The arguments of the model's call being run, or `{}` when the message history doesn't identify that call."""
    # A durable unit gets no history, so its context carries what this returned at dispatch.
    if (carried := ctx.__dict__.get('_model_call_args')) is not None:
        return carried
    try:
        history = ctx.messages
    except UserError:  # A durable unit's context may carry no history.
        history = []
    # The call is in the latest response with its ID, as an ID may repeat across responses. If that response
    # repeats it too, the call can't be told apart.
    calls = next(
        (
            matches
            for message in reversed(history)
            if isinstance(message, ModelResponse)
            and (matches := [part for part in message.tool_calls if part.tool_call_id == ctx.tool_call_id])
        ),
        list[ToolCallPart](),
    )
    return calls[0].args_as_dict() if len(calls) == 1 else {}
