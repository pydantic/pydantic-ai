from __future__ import annotations

import asyncio
import base64
import copy
import functools
import json
import os
import re
import ssl
import warnings
import weakref
from abc import ABC
from collections.abc import AsyncGenerator, Awaitable, Callable, Collection, Generator, Mapping, Sequence
from contextlib import AsyncExitStack, asynccontextmanager, contextmanager, nullcontext, suppress
from dataclasses import dataclass, replace
from pathlib import Path
from typing import (
    TYPE_CHECKING,
    Annotated,
    Any,
    Literal,
    NoReturn,
    Protocol,
    Self,
    TypeAlias,
    assert_never,
    cast,
    overload,
)
from urllib.parse import urlsplit

import anyio
import httpx2
import pydantic_core
from pydantic import AnyUrl, Field, TypeAdapter, ValidationError
from typing_extensions import TypedDict

from pydantic_ai.tools import AgentDepsT, RunContext, ToolAnnotations, ToolDefinition

# Which HTTPX the HTTP kwargs below belong to is the installed fastmcp's to decide: fastmcp 3 is
# built on legacy `httpx`, fastmcp 4 — like the MCP SDK v2 under it — on `httpx2`, and the `[mcp]`
# extra admits both. We only use their shared interfaces, so these unions type them without
# importing a family that the other generation's installs don't ship.
from ._context_size import context_input_tokens
from ._enqueue import held_part
from ._genai_prices import fill_response_cost
from ._http import AsyncHTTPClient, HTTPAuth, HTTPTimeout, legacy_httpx
from ._json_schema_keywords import Subschema, iter_subschemas
from ._run_context import get_current_run_context, set_current_run_context
from .direct import model_request
from .toolsets._capability_owned import CapabilityOwnedToolset, resolve_capability_id
from .toolsets.abstract import AbstractToolset, ToolsetTool

try:
    from fastmcp.client import Client as FastMCPClient
    from fastmcp.client.elicitation import ElicitationHandler
    from fastmcp.client.logging import LogHandler
    from fastmcp.client.messages import MessageHandlerT
    from fastmcp.client.progress import ProgressHandler
    from fastmcp.client.roots import RootsHandler, RootsList
    from fastmcp.client.sampling import SamplingHandler
    from fastmcp.client.transports import (
        ClientTransport,
        SSETransport,
        StdioTransport,
        StreamableHttpTransport,
    )
    from fastmcp.client.transports.config import MCPConfigTransport
    from fastmcp.exceptions import ToolError
    from fastmcp.mcp_config import infer_transport_type_from_url
except ImportError as _import_error:
    raise ImportError(
        'Please install the fastmcp client to use `MCPToolset` — '
        '`pip install "pydantic-ai-slim[mcp]"` pulls `fastmcp-slim[client]`, '
        'or install the full `fastmcp` package directly.'
    ) from _import_error

# `mcp.types` serves either SDK generation: v2 keeps it as an exact re-export of `mcp_types`.
# SDK v2 renamed `McpError` to `MCPError`; fastmcp re-exports whichever the installed SDK has.
from fastmcp.exceptions import McpError
from mcp import types as mcp_types
from mcp.shared import exceptions as mcp_exceptions

# fastmcp's in-process `FastMCP` server lives in its *server* half, which the lightweight `[mcp]` install
# (`fastmcp-slim[client]`) does NOT ship, so guard that import separately — `MCPToolsetClient` widens to `Any`
# for it, and code that takes an in-process server is unreachable in that environment.
if TYPE_CHECKING:
    import httpx
    from fastmcp.client.client import CallToolResult
    from fastmcp.server import FastMCP
else:
    try:
        from fastmcp.server import FastMCP
    except ImportError:  # pragma: no cover
        FastMCP = Any


# after mcp imports so any import error maps to this file, not _mcp.py
from . import _mcp, _run_user, _usage_attribution, _utils, exceptions, messages, models
from ._mcp_apps import (
    MCP_APP_METADATA_KEY,
    MCP_RESULT_METADATA_KEY,
    MCPAppToolResult,
    MCPContentBlockType,
    MCPContentMetaWire,
    MCPResultMetadataWire,
    MCPUserBlockWire,
    app_resource_uri,
)
from ._mcp_compat import MCP_SDK_V2 as _MCP_SDK_V2, mcp_field, mcp_optional_field, mcp_validated_field
from ._removed_names import removed_names_getattr
from ._unsupported_settings import suppress_warnings as suppress_unsupported_setting_warnings
from ._usage_reservations import RequestReservation
from .messages import _lower_authority  # pyright: ignore[reportPrivateUsage]
from .settings import ModelSettings

# fastmcp 3 raises legacy `httpx`'s `HTTPStatusError`, fastmcp 4 `httpx2`'s; legacy `httpx` may not be installed.
_HTTP_STATUS_ERRORS: tuple[type[httpx2.HTTPStatusError], type[httpx.HTTPStatusError]] = (
    httpx2.HTTPStatusError,
    # Without legacy `httpx` the second entry repeats the first, which an `except` clause accepts.
    httpx2.HTTPStatusError if legacy_httpx is None else legacy_httpx.HTTPStatusError,  # pyright: ignore[reportAssignmentType]
)


# The classes `mcp` 2.4+ raises itself for a closed connection and for a session the server no longer has. A server's
# error answer is a plain `MCPError`. Older releases have neither class, and `isinstance(error, ())` is false.
_CONNECTION_CLOSED_ERRORS: type[Exception] | tuple[()] = getattr(mcp_exceptions, 'ConnectionClosedError', ())
_SESSION_NOT_FOUND_ERRORS: type[Exception] | tuple[()] = getattr(mcp_exceptions, 'SessionNotFoundError', ())


def _status_error_at_origin(
    error: httpx2.HTTPStatusError | httpx.HTTPStatusError,
) -> httpx2.HTTPStatusError | httpx.HTTPStatusError:
    """A copy of an HTTP status error that exposes only its status and the URL's origin.

    The text of such an error carries the server's full URL, path and query included, and the request it
    carries can hold credentials in its URL and headers, so the request is rebuilt with only its method and
    the origin. The response itself is kept and its request rebound to that copy, so its headers and its
    body, read or still streaming, pass through exactly as they arrived: only its request changes, keeping
    its method and origin and dropping its headers.
    `type(error)` is one of two HTTPX families' errors, and pyright can't pair it with its own `request` and
    `response`, so it flags the arguments below as the other family's.
    """
    parsed = urlsplit(str(error.request.url))
    origin = f'{parsed.scheme}://{parsed.netloc.rpartition("@")[2]}'
    request = type(error.request)(error.request.method, origin)
    error.response.request = request  # pyright: ignore[reportAttributeAccessIssue]
    return type(error)(
        f'HTTP status {error.response.status_code} from {origin}',
        request=request,  # pyright: ignore[reportArgumentType]
        response=error.response,  # pyright: ignore[reportArgumentType]
    )


class _MCPSDKServer(Protocol):
    """The MCP SDK's own in-process server: `MCPServer` in SDK v2, `mcp.server.fastmcp.FastMCP` in SDK v1.

    Typed by shape because no import names it on both SDK generations.
    """

    @property
    def name(self) -> str: ...

    def streamable_http_app(self) -> object: ...


_JSON_SCHEMA_ADAPTER = TypeAdapter(dict[str, Any])
_STOP_SEQUENCES_ADAPTER = TypeAdapter(list[str])
_EXTENSIONS_ADAPTER = TypeAdapter(dict[str, dict[str, Any]])
_MCP_RESULT_METADATA_WIRE_ADAPTER: TypeAdapter[MCPResultMetadataWire] = TypeAdapter(MCPResultMetadataWire)
_MCP_CONTENT_BLOCK_ADAPTER: TypeAdapter[mcp_types.ContentBlock] = TypeAdapter(mcp_types.ContentBlock)


class _ToolTask(Protocol):
    async def result(self) -> CallToolResult: ...


_CallToolTask = Callable[..., Awaitable[_ToolTask]]


def _load_call_tool_task() -> _CallToolTask | None:
    """Load FastMCP's task extension when an `MCPToolset` is constructed."""
    try:
        import fastmcp_tasks
    except ImportError:
        return None
    return cast(_CallToolTask, fastmcp_tasks.call_tool_task)  # pyright: ignore[reportUnknownMemberType]


__all__ = (
    'MCPToolset',
    'MCPToolsetClient',
    'MCPAuthFunc',
    'MCPHeadersFunc',
    'load_mcp_toolsets',
    'MCPError',
    'Resource',
    'ResourceAnnotations',
    'ResourceTemplate',
    'ServerCapabilities',
    'ProcessToolCallback',
    'CallToolFunc',
    'ToolResult',
    'Prompt',
    'PromptArgument',
    'PromptMessage',
    'PromptResult',
    'Icon',
    'ResourceLink',
    'EmbeddedResource',
    'ContentBlock',
    'PromptRole',
    'MCPAppToolResult',
    'MCPContentMeta',
    'MCPUserContent',
    'MCPToolResultMetadata',
    'get_mcp_tool_result_metadata',
)


class MCPError(RuntimeError):
    """Raised when an MCP server returns an error response.

    This exception wraps error responses from MCP servers, following the ErrorData schema
    from the MCP specification.
    """

    message: str
    """The error message."""

    code: int
    """The error code returned by the server."""

    data: dict[str, Any] | None
    """Additional information about the error, if provided by the server."""

    def __init__(self, message: str, code: int, data: dict[str, Any] | None = None):
        self.message = message
        self.code = code
        self.data = data
        super().__init__(message)

    @classmethod
    def from_mcp_sdk(cls, error: McpError) -> MCPError:
        """Create an MCPError from an MCP SDK McpError.

        Args:
            error: An McpError from the MCP SDK.
        """
        # Extract error data from the McpError.error attribute
        error_data = error.error
        return cls(message=error_data.message, code=error_data.code, data=error_data.data)

    def __str__(self) -> str:
        if self.data:
            return f'{self.message} (code: {self.code}, data: {self.data})'
        return f'{self.message} (code: {self.code})'


@dataclass(repr=False, kw_only=True)
class ResourceAnnotations:
    """Additional properties describing MCP entities.

    See the [resource annotations in the MCP specification](https://modelcontextprotocol.io/specification/2025-11-25/server/resources#annotations).
    """

    audience: list[mcp_types.Role] | None = None
    """Intended audience for this entity."""

    priority: Annotated[float, Field(ge=0.0, le=1.0)] | None = None
    """Priority level for this entity, ranging from 0.0 to 1.0."""

    last_modified: str | None = None
    """ISO 8601 timestamp of the last modification."""

    __repr__ = _utils.dataclasses_no_defaults_repr

    @classmethod
    def from_mcp_sdk(cls, mcp_annotations: mcp_types.Annotations) -> ResourceAnnotations:
        """Convert from MCP SDK Annotations to ResourceAnnotations.

        Args:
            mcp_annotations: The MCP SDK annotations object.
        """
        return cls(
            audience=mcp_annotations.audience,
            priority=mcp_annotations.priority,
            # `lastModified` is in the 2025-11-25 spec on `Annotations` but absent from `mcp` v1.25.0;
            # read defensively so we pick it up as soon as the SDK catches up.
            last_modified=mcp_optional_field(mcp_annotations, 'last_modified', str),
        )


@dataclass(repr=False, kw_only=True)
class Icon:
    """An icon for display in user interfaces."""

    src: str
    """URL or data URI for the icon."""

    mime_type: str | None = None
    """Optional MIME type for the icon."""

    sizes: list[str] | None = None
    """Optional list of strings specifying icon dimensions (e.g., ["48x48", "96x96"])."""

    __repr__ = _utils.dataclasses_no_defaults_repr


@dataclass(repr=False, kw_only=True)
class BaseResource(ABC):
    """Base class for MCP resources."""

    name: str
    """The programmatic name of the resource."""

    title: str | None = None
    """Human-readable title for UI contexts."""

    description: str | None = None
    """A description of what this resource represents."""

    mime_type: str | None = None
    """The MIME type of the resource, if known."""

    annotations: ResourceAnnotations | None = None
    """Optional annotations for the resource."""

    icons: list[Icon] | None = None
    """Optional icons for the resource."""

    metadata: dict[str, Any] | None = None
    """Optional metadata for the resource."""

    __repr__ = _utils.dataclasses_no_defaults_repr


@dataclass(repr=False, kw_only=True)
class Resource(BaseResource):
    """A resource that can be read from an MCP server.

    See the [resources in the MCP specification](https://modelcontextprotocol.io/specification/2025-11-25/server/resources).
    """

    uri: str
    """The URI of the resource."""

    size: int | None = None
    """The size of the raw resource content in bytes (before base64 encoding), if known."""

    @classmethod
    def from_mcp_sdk(cls, mcp_resource: mcp_types.Resource) -> Resource:
        """Convert from MCP SDK Resource to PydanticAI Resource.

        Args:
            mcp_resource: The MCP SDK Resource object.
        """
        return cls(
            uri=str(mcp_resource.uri),
            name=mcp_resource.name,
            title=mcp_resource.title,
            description=mcp_resource.description,
            mime_type=mcp_optional_field(mcp_resource, 'mime_type', str),
            size=mcp_resource.size,
            annotations=ResourceAnnotations.from_mcp_sdk(mcp_resource.annotations)
            if mcp_resource.annotations
            else None,
            icons=[
                Icon(
                    src=icon.src,
                    mime_type=mcp_optional_field(icon, 'mime_type', str),
                    sizes=icon.sizes,
                )
                for icon in mcp_resource.icons
            ]
            if mcp_resource.icons
            else None,
            metadata=mcp_resource.meta,
        )


@dataclass(repr=False, kw_only=True)
class ResourceTemplate(BaseResource):
    """A template for parameterized resources on an MCP server.

    See the [resource templates in the MCP specification](https://modelcontextprotocol.io/specification/2025-11-25/server/resources#resource-templates).
    """

    uri_template: str
    """URI template (RFC 6570) for constructing resource URIs."""

    @classmethod
    def from_mcp_sdk(cls, mcp_template: mcp_types.ResourceTemplate) -> ResourceTemplate:
        """Convert from MCP SDK ResourceTemplate to PydanticAI ResourceTemplate.

        Args:
            mcp_template: The MCP SDK ResourceTemplate object.
        """
        return cls(
            uri_template=mcp_field(mcp_template, 'uri_template', str),
            name=mcp_template.name,
            title=mcp_template.title,
            description=mcp_template.description,
            mime_type=mcp_optional_field(mcp_template, 'mime_type', str),
            annotations=ResourceAnnotations.from_mcp_sdk(mcp_template.annotations)
            if mcp_template.annotations
            else None,
            icons=[
                Icon(
                    src=icon.src,
                    mime_type=mcp_optional_field(icon, 'mime_type', str),
                    sizes=icon.sizes,
                )
                for icon in mcp_template.icons
            ]
            if mcp_template.icons
            else None,
            metadata=mcp_template.meta,
        )


@dataclass(repr=False, kw_only=True)
class ResourceLink:
    """A resource link referenced in a prompt or tool call result.

    Unlike [`EmbeddedResource`][pydantic_ai.mcp.EmbeddedResource], this does not include the resource
    content directly — it is a reference to a resource that the server can read.

    Note: resource links returned by tools are not guaranteed to appear in the results of
    `resources/list` requests.

    See the [MCP specification](https://modelcontextprotocol.io/specification/2025-11-25/server/resources).
    """

    uri: str
    """The URI of the linked resource."""

    name: str
    """The programmatic name of the linked resource."""

    title: str | None = None
    """Human-readable title for UI contexts."""

    description: str | None = None
    """A description of what this linked resource represents."""

    mime_type: str | None = None
    """The MIME type of the linked resource, if known."""

    size: int | None = None
    """The size of the raw resource content in bytes (before base64 encoding), if known."""

    annotations: ResourceAnnotations | None = None
    """Optional annotations for the linked resource."""

    icons: list[Icon] | None = None
    """Optional icons for the linked resource."""

    metadata: dict[str, Any] | None = None
    """Optional metadata for the linked resource."""

    type: Literal['resource_link'] = 'resource_link'
    """Discriminator for resource link content."""

    __repr__ = _utils.dataclasses_no_defaults_repr

    @classmethod
    def from_mcp_sdk(cls, mcp_resource_link: mcp_types.ResourceLink) -> ResourceLink:
        """Convert from MCP SDK ResourceLink to PydanticAI ResourceLink."""
        return cls(
            type='resource_link',
            uri=str(mcp_resource_link.uri),
            name=mcp_resource_link.name,
            title=mcp_resource_link.title,
            description=mcp_resource_link.description,
            mime_type=mcp_optional_field(mcp_resource_link, 'mime_type', str),
            size=mcp_resource_link.size,
            annotations=ResourceAnnotations.from_mcp_sdk(mcp_resource_link.annotations)
            if mcp_resource_link.annotations
            else None,
            icons=[
                Icon(
                    src=icon.src,
                    mime_type=mcp_optional_field(icon, 'mime_type', str),
                    sizes=icon.sizes,
                )
                for icon in mcp_resource_link.icons
            ]
            if mcp_resource_link.icons
            else None,
            metadata=mcp_resource_link.meta,
        )


@dataclass(repr=False, kw_only=True)
class PromptArgument:
    """An argument for a prompt template."""

    name: str
    """The name of the argument."""

    title: str | None = None
    """Human-readable title for the argument."""

    description: str | None = None
    """A human-readable description of the argument."""

    required: bool | None = None
    """Whether the argument is required or optional. If not specified, the server may determine this based on context."""

    __repr__ = _utils.dataclasses_no_defaults_repr


@dataclass(repr=False, kw_only=True)
class Prompt:
    """A prompt or prompt template that the server offers."""

    name: str
    """The programmatic name of the prompt."""

    title: str | None = None
    """Human-readable title for prompt."""

    description: str | None = None
    """An optional description of what this prompt provides."""

    arguments: list[PromptArgument] | None = None
    """A list of arguments to use for templating the prompt."""

    icons: list[Icon] | None = None
    """An optional list of icons for this prompt."""

    metadata: dict[str, Any] | None = None
    """
    See [MCP specification](https://modelcontextprotocol.io/specification/2025-11-25/basic#_meta)
    for notes on _meta usage.
    """

    __repr__ = _utils.dataclasses_no_defaults_repr

    @classmethod
    def from_mcp_sdk(cls, mcp_prompt: mcp_types.Prompt) -> Prompt:
        """Convert from MCP SDK Prompt to PydanticAI Prompt.

        Args:
            mcp_prompt: The MCP SDK Prompt object.
        """
        return cls(
            name=mcp_prompt.name,
            title=mcp_prompt.title,
            description=mcp_prompt.description,
            arguments=[
                PromptArgument(
                    name=arg.name,
                    # `title` is in the 2025-11-25 spec on `PromptArgument` (via `BaseMetadata`)
                    # but absent from `mcp` v1.25.0; read defensively until the SDK catches up.
                    title=getattr(arg, 'title', None),
                    description=arg.description,
                    required=arg.required,
                )
                for arg in mcp_prompt.arguments
            ]
            if mcp_prompt.arguments
            else None,
            icons=[
                Icon(
                    src=icon.src,
                    mime_type=mcp_optional_field(icon, 'mime_type', str),
                    sizes=icon.sizes,
                )
                for icon in mcp_prompt.icons
            ]
            if mcp_prompt.icons
            else None,
            metadata=mcp_prompt.meta,
        )


PromptRole = Literal['user', 'assistant']


@dataclass(repr=False, kw_only=True)
class EmbeddedResource:
    """A resource embedded into a prompt or tool call result.

    Contains the actual resource content alongside its metadata, unlike
    [`ResourceLink`][pydantic_ai.mcp.ResourceLink] which is only a reference.

    See the [MCP specification](https://modelcontextprotocol.io/specification/2025-11-25/server/resources).
    """

    uri: str
    """The URI of the embedded resource."""

    content: str | messages.BinaryContent
    """The content of the embedded resource."""

    type: Literal['resource'] = 'resource'
    """Discriminator for embedded resource content."""

    mime_type: str | None = None
    """The MIME type of the resource, if known."""

    annotations: ResourceAnnotations | None = None
    """Optional annotations for the resource."""

    metadata: dict[str, Any] | None = None
    """
    See [MCP specification](https://modelcontextprotocol.io/specification/2025-11-25/basic#_meta)
    for notes on _meta usage.
    """

    resource_metadata: dict[str, Any] | None = None
    """`_meta` carried on the nested resource contents (separate from the embedding's own `_meta`)."""

    __repr__ = _utils.dataclasses_no_defaults_repr

    @classmethod
    def from_mcp_sdk(cls, part: mcp_types.EmbeddedResource, content: str | messages.BinaryContent) -> EmbeddedResource:
        """Convert from MCP SDK EmbeddedResource to PydanticAI EmbeddedResource."""
        return cls(
            uri=str(part.resource.uri),
            content=content,
            mime_type=mcp_optional_field(part.resource, 'mime_type', str),
            annotations=ResourceAnnotations.from_mcp_sdk(part.annotations) if part.annotations else None,
            metadata=part.meta,
            resource_metadata=part.resource.meta,
        )


ContentBlock = messages.TextContent | messages.BinaryContent | ResourceLink | EmbeddedResource
"""A content block that can be used in prompts and tool results."""


@dataclass(repr=False, kw_only=True)
class PromptMessage:
    """A message returned as part of a prompt result."""

    role: PromptRole
    """The role of the message sender."""

    content: ContentBlock
    """The content of the message."""

    __repr__ = _utils.dataclasses_no_defaults_repr


@dataclass(repr=False, kw_only=True)
class PromptResult:
    """The result of a [`get_prompt`][pydantic_ai.mcp.MCPToolset.get_prompt] request."""

    messages: list[PromptMessage]
    """The prompt messages."""

    description: str | None = None
    """An optional description for the prompt."""

    metadata: dict[str, Any] | None = None
    """
    See [MCP specification](https://modelcontextprotocol.io/specification/2025-11-25/basic#_meta)
    for notes on _meta usage.
    """

    __repr__ = _utils.dataclasses_no_defaults_repr


@dataclass(repr=False, kw_only=True)
class ServerCapabilities:
    """Capabilities that an MCP server supports."""

    experimental: list[str] | None = None
    """Experimental, non-standard capabilities that the server supports."""

    extensions: dict[str, dict[str, Any]] | None = None
    """MCP extensions the server supports, keyed by extension identifier, with each extension's settings.

    For example, a server with [MCP Apps](https://modelcontextprotocol.io/extensions/apps/overview) support
    declares `'io.modelcontextprotocol/ui'`.
    """

    logging: bool = False
    """Whether the server supports sending log messages to the client."""

    prompts: bool = False
    """Whether the server offers any prompt templates."""

    prompts_list_changed: bool = False
    """Whether the server will emit notifications when the list of prompts changes."""

    resources: bool = False
    """Whether the server offers any resources to read."""

    resources_list_changed: bool = False
    """Whether the server will emit notifications when the list of resources changes."""

    tools: bool = False
    """Whether the server offers any tools to call."""

    tools_list_changed: bool = False
    """Whether the server will emit notifications when the list of tools changes."""

    completions: bool = False
    """Whether the server offers autocompletion suggestions for prompts and resources."""

    __repr__ = _utils.dataclasses_no_defaults_repr

    @classmethod
    def from_mcp_sdk(cls, mcp_capabilities: mcp_types.ServerCapabilities) -> ServerCapabilities:
        """Convert from MCP SDK ServerCapabilities to PydanticAI ServerCapabilities.

        Args:
            mcp_capabilities: The MCP SDK ServerCapabilities object.
        """
        prompts_cap = mcp_capabilities.prompts
        resources_cap = mcp_capabilities.resources
        tools_cap = mcp_capabilities.tools
        return cls(
            experimental=list(mcp_capabilities.experimental.keys()) if mcp_capabilities.experimental else None,
            extensions=mcp_validated_field(mcp_capabilities, 'extensions', _EXTENSIONS_ADAPTER),
            logging=mcp_capabilities.logging is not None,
            prompts=prompts_cap is not None,
            prompts_list_changed=bool(mcp_optional_field(prompts_cap, 'list_changed', bool)) if prompts_cap else False,
            resources=resources_cap is not None,
            resources_list_changed=bool(mcp_optional_field(resources_cap, 'list_changed', bool))
            if resources_cap
            else False,
            tools=tools_cap is not None,
            tools_list_changed=bool(mcp_optional_field(tools_cap, 'list_changed', bool)) if tools_cap else False,
            completions=mcp_capabilities.completions is not None,
        )


TOOL_SCHEMA_VALIDATOR = pydantic_core.SchemaValidator(
    schema=pydantic_core.core_schema.dict_schema(
        pydantic_core.core_schema.str_schema(), pydantic_core.core_schema.any_schema()
    )
)

# Environment variable expansion pattern
# Supports both ${VAR_NAME} and ${VAR_NAME:-default} syntax
# Group 1: variable name
# Group 2: the ':-' separator (to detect if default syntax is used)
# Group 3: the default value (can be empty), up to its first '}'. When the variable is set,
# `_expand_env_references` skips on past a default that opens braces of its own
# Group 4: the closing '}', empty when the reference is never closed. Matching an unclosed reference
# (left unexpanded) consumes it, so a later `${` inside it isn't rescanned to the end of the string;
# requiring the '}' makes expansion quadratic in the string's length.
_ENV_VAR_PATTERN = re.compile(r'\$\{([^}:]+)(:-([^}]*))?(\}?)')


_SHUTDOWN_GRACE_SECONDS = 3
"""How long to wait for the session task to wind down at each shutdown phase
(graceful stop in `__aexit__`, force-cancel in either `__aenter__` cancel cleanup
or `__aexit__` escalation). Bounds worst-case cleanup time when the underlying
transport is unresponsive (e.g. a hung subprocess); past this we move on without
awaiting it."""


ToolResult = (
    str
    | messages.BinaryContent
    | dict[str, Any]
    | list[Any]
    | Sequence[str | messages.BinaryContent | dict[str, Any] | list[Any]]
    | messages.ToolReturn[Any]
)
"""The result type of an MCP tool call."""


@dataclass(frozen=True, kw_only=True, repr=False)
class MCPContentMeta:
    """Per-block `_meta` from an assistant-visible MCP tool-result content block."""

    index: int
    """Zero-based index of this block in `CallToolResult.content`."""

    assistant_index: int
    """Zero-based index of this block among the assistant-visible blocks."""

    type: MCPContentBlockType
    """The MCP content block type."""

    meta: dict[str, Any] | None = None
    """`_meta` attached to the content block itself (excluding MCP-reserved prefixes and `'fastmcp'`)."""

    resource_meta: dict[str, Any] | None = None
    """`_meta` attached to the nested resource of an `EmbeddedResource` (`type == 'resource'`), excluding MCP-reserved prefixes and `'fastmcp'`."""

    uri: str | None = None
    """The resource URI when `type` is `'resource'` or `'resource_link'`."""

    @property
    def merged_meta(self) -> dict[str, Any] | None:
        """Shallow merge of `meta` and `resource_meta` (`resource_meta` wins on shared keys)."""
        if self.meta and self.resource_meta:
            return {**self.meta, **self.resource_meta}
        return self.resource_meta or self.meta

    __repr__ = _utils.dataclasses_no_defaults_repr


@dataclass(frozen=True, kw_only=True, repr=False)
class MCPUserContent:
    """An `annotations.audience == ['user']` content block from an MCP tool result."""

    index: int
    """Zero-based index of this block in `CallToolResult.content`."""

    content: str | messages.BinaryContent | ResourceLink | EmbeddedResource
    """Mapped Pydantic AI content: `str`, `BinaryImage`/`BinaryContent`, `ResourceLink`, or `EmbeddedResource`."""

    annotations: ResourceAnnotations | None = None
    """MCP annotations on the block (`audience`, `priority`, `last_modified`)."""

    meta: dict[str, Any] | None = None
    """`_meta` on the block, excluding MCP-reserved prefixes and `'fastmcp'` (for `EmbeddedResource`, inner resource `_meta` is on `content.resource_metadata`, likewise filtered)."""

    __repr__ = _utils.dataclasses_no_defaults_repr


@dataclass(frozen=True, kw_only=True, repr=False)
class MCPToolResultMetadata:
    """Typed MCP metadata and user-only content extracted from a tool return."""

    meta: dict[str, Any] | None = None
    """Cleaned top-level `CallToolResult._meta` (excluding MCP-reserved prefixes and `'fastmcp'`)."""

    content_meta: tuple[MCPContentMeta, ...] = ()
    """Per-block application `_meta` for assistant-visible content blocks that carried any."""

    user_content: tuple[MCPUserContent, ...] = ()
    """Content blocks restricted to `annotations.audience == ['user']`, excluded from model prompts."""

    __repr__ = _utils.dataclasses_no_defaults_repr


def get_mcp_tool_result_metadata(
    result: ToolResult | messages.BaseToolReturnPart[Any, Any],
) -> MCPToolResultMetadata | None:
    """Return typed MCP metadata and user-only content from a `ToolResult` or `ToolReturnPart`, or `None`.

    Safe to pass the raw return value of [`MCPToolset.direct_call_tool`][pydantic_ai.mcp.MCPToolset.direct_call_tool]
    or [`CallToolFunc`][pydantic_ai.mcp.CallToolFunc] directly: a bare `dict` tool return value (not wrapped in
    [`ToolReturn`][pydantic_ai.messages.ToolReturn]) is model-facing tool output, not metadata, so this returns
    `None` for it rather than inspecting its keys.
    """
    if not isinstance(result, (messages.ToolReturn, messages.BaseToolReturnPart)):
        return None
    metadata = result.metadata
    if not _utils.is_str_dict(metadata) or not isinstance(encoded := metadata.get(MCP_RESULT_METADATA_KEY), str):
        return None
    try:
        # Not `validate_json`: its parser stops at 200 nested levels, fewer than a stored record can hold.
        wire = _MCP_RESULT_METADATA_WIRE_ADAPTER.validate_python(json.loads(encoded))
        if not wire:
            return None
        content_meta = tuple(
            MCPContentMeta(
                index=entry['index'],
                assistant_index=entry['assistant_index'],
                type=entry['type'],
                meta=entry.get('meta'),
                resource_meta=entry.get('resource_meta'),
                uri=entry.get('uri'),
            )
            for entry in wire.get('content_meta', ())
        )
        user_content = tuple(
            _map_mcp_user_block(entry['index'], _MCP_CONTENT_BLOCK_ADAPTER.validate_python(entry['block']))
            for entry in wire.get('user_content', ())
        )
    except (ValidationError, ValueError, RecursionError):
        return None
    return MCPToolResultMetadata(meta=wire.get('meta'), content_meta=content_meta, user_content=user_content)


class CallToolFunc(Protocol):
    """A callable that invokes an MCP tool — typically `MCPToolset.direct_call_tool` or its legacy equivalent.

    Passed to user-defined [`ProcessToolCallback`][pydantic_ai.mcp.ProcessToolCallback] functions as
    the underlying call hook. `metadata` is keyword-only — pass it as
    `await call_tool(name, args, metadata=...)`.
    """

    async def __call__(
        self,
        name: str,
        args: dict[str, Any],
        *,
        metadata: dict[str, Any] | None = None,
    ) -> ToolResult: ...


ProcessToolCallback = Callable[
    [
        RunContext[Any],
        CallToolFunc,
        str,
        dict[str, Any],
    ],
    Awaitable[ToolResult],
]
"""A process tool callback.

It accepts a run context, the original tool call function, a tool name, and arguments.

Allows wrapping an MCP server tool call to customize it, including adding extra request
metadata.
"""


MCPToolsetClient: TypeAlias = FastMCPClient[Any] | ClientTransport | FastMCP | _MCPSDKServer | AnyUrl | Path | str
"""Anything `MCPToolset` accepts as its `client` argument — a pre-built `fastmcp.Client`, a FastMCP
`ClientTransport`, an in-process `fastmcp.FastMCP` server or MCP SDK server (`MCPServer` on SDK v2,
`mcp.server.fastmcp.FastMCP` on SDK v1), an `AnyUrl`/URL string, a script `Path`, or a URL/path/script
string.

For multi-server JSON config files, use [`load_mcp_toolsets`][pydantic_ai.mcp.load_mcp_toolsets]
instead — it expands env vars and constructs one `MCPToolset` per server entry."""


MCPAuthFunc: TypeAlias = Callable[[RunContext[AgentDepsT]], HTTPAuth | str | None | Awaitable[HTTPAuth | str | None]]
"""A sync/async function that takes the run context and returns the `auth` to connect with for that run.

Pass one as `MCPToolset(auth=...)` to authenticate each agent run as its own user, for example with
a token from the run's [`deps`][pydantic_ai.tools.RunContext.deps]. See
[`MCPToolset`'s `auth` argument][pydantic_ai.mcp.MCPToolset.__init__]."""


MCPHeadersFunc: TypeAlias = Callable[[RunContext[AgentDepsT]], dict[str, str] | None | Awaitable[dict[str, str] | None]]
"""A sync/async function that takes the run context and returns the HTTP `headers` to connect with for that run.

See [`MCPToolset`'s `headers` argument][pydantic_ai.mcp.MCPToolset.__init__]."""


class _ClientOptions(TypedDict):
    """The `MCPToolset.__init__` arguments that configure a default FastMCP `Client`, kept to build more of them."""

    sampling_handler: SamplingHandler[Any, Any] | None
    elicitation_handler: ElicitationHandler[Any, Any] | None
    log_handler: LogHandler | None
    progress_handler: ProgressHandler | None
    message_handler: MessageHandlerT | None
    client_info: mcp_types.Implementation | None
    init_timeout: float | None
    read_timeout: float | None
    roots: RootsList | RootsHandler[Any] | None
    verify: ssl.SSLContext | bool | str | None
    http_client: AsyncHTTPClient | None


_UNSET: Any = object()
"""Sentinel for `MCPToolset.__init__` to distinguish "not passed" from "passed `None`/default value"
when validating that no kwargs were passed alongside a pre-built `fastmcp.Client`. Using a sentinel
keeps the conflict checks in sync with the actual default values, so changing a default doesn't
silently break the conflict check."""


@dataclass(init=False, repr=False)
class MCPToolset(AbstractToolset[AgentDepsT]):
    """A toolset for connecting to an MCP server.

    `MCPToolset` is the recommended way to use [Model Context Protocol](https://modelcontextprotocol.io)
    servers in Pydantic AI. It is built on the [FastMCP](https://gofastmcp.com) `Client`, which
    supports the full MCP protocol — tools, resources, sampling, elicitation, OAuth — and a wide
    range of transports (HTTP, SSE, stdio, in-process FastMCP servers, multi-server configs).

    Pass any input that FastMCP can build a transport from — a URL, a script path, a `FastMCP`
    server instance for in-process testing — or a pre-built `fastmcp.Client` for full control over
    its configuration. For multi-server JSON config files, use
    [`load_mcp_toolsets`][pydantic_ai.mcp.load_mcp_toolsets] instead.

    Example — connect to a streamable-HTTP MCP server:

    ```python {test="skip"}
    from pydantic_ai import Agent
    from pydantic_ai.mcp import MCPToolset

    toolset = MCPToolset('http://localhost:8000/mcp')
    agent = Agent('openai:gpt-5', toolsets=[toolset])
    ```

    Example — connect to a local stdio MCP server:

    ```python {test="skip"}
    from pydantic_ai.mcp import MCPToolset

    toolset = MCPToolset('my_mcp_server.py')
    ```

    Example — pass a pre-built FastMCP Client for full configuration control:

    ```python {test="skip"}
    from fastmcp.client import Client
    from fastmcp.client.transports import StreamableHttpTransport

    from pydantic_ai.mcp import MCPToolset

    client = Client(StreamableHttpTransport('http://localhost:8000/mcp'), auth='oauth')
    toolset = MCPToolset(client)
    ```
    """

    client: FastMCPClient[Any]
    """The underlying FastMCP `Client`. Always normalized to a `fastmcp.Client` regardless of how
    the toolset was constructed."""

    tool_error_behavior: Literal['retry', 'error', 'failed']
    """How to handle tool errors raised by the server.

    `'retry'` (default) raises [`ModelRetry`][pydantic_ai.exceptions.ModelRetry] so the model can
    self-correct; `'error'` propagates the underlying `fastmcp.exceptions.ToolError` to the caller.
    `'failed'` raises [`ToolFailed`][pydantic_ai.exceptions.ToolFailed] so the model can see the error.
    """

    max_retries: int | None
    """Maximum number of times a tool call may be retried after a `ModelRetry`.

    `None` (default) inherits the agent's retry count at runtime. Set explicitly to override.
    """

    prefer_tasks: bool
    """Whether to prefer task-augmented execution (SEP-1686) for tools that support it optionally.

    Defaults to `True`. Tools that require task-augmented execution always use it, while tools that
    forbid it never do. This client-side routing is a FastMCP 3 concept: FastMCP 4 servers direct
    task creation themselves (SEP-2663), so this preference has no effect there.
    """

    cache_tools: bool
    """Whether to cache the list of tools across `get_tools()` calls.

    When enabled (default), tools are fetched once and cached until either:

    - The server sends a `notifications/tools/list_changed` notification
    - The toolset is fully exited (last `__aexit__` matches the first `__aenter__`)

    On the 2026-07-28 MCP protocol (FastMCP 4's default), a server can only send that notification
    while it handles a request, so a change it makes between requests doesn't invalidate the cache.

    Set to `False` for servers that change tools dynamically without sending notifications, or when
    passing a pre-built FastMCP Client (the cache-invalidation message handler isn't installed in
    that case, so caches are only invalidated by session close).
    """

    cache_resources: bool
    """Whether to cache the list of resources across `list_resources()` calls.

    Same semantics as [`cache_tools`][pydantic_ai.mcp.MCPToolset.cache_tools] but for
    `notifications/resources/list_changed` notifications.
    """

    cache_prompts: bool
    """Whether to cache the list of prompts across `list_prompts()` calls.

    Same semantics as [`cache_tools`][pydantic_ai.mcp.MCPToolset.cache_tools] but for
    `notifications/prompts/list_changed` notifications.
    """

    include_instructions: bool
    """Whether to add the server's instructions to the agent's instructions.

    Off by default. The server writes this text, and the model receives it with the same authority
    as instructions you write yourself, so only enable this for servers you trust.

    The instructions are read each time the toolset connects, and on a toolset with an
    [`id`][pydantic_ai.mcp.MCPToolset.id] they use
    [`on_change='append'`][pydantic_ai.messages.InstructionPart.on_change], keyed `toolset:<id>`:
    if a later connection brings different instructions, the new text is appended to the
    conversation rather than rewriting the cached instruction prefix. A stdio or in-process server
    without an `id` has nothing to key them by, so changed instructions rewrite the prefix.

    A toolset built with `tools` never adds them: its session opens at the first request that needs it,
    mid-run, and the instructions would appear then.
    """

    include_return_schema: bool | None
    """Whether to include each tool's [`return_schema`][pydantic_ai.tools.ToolDefinition.return_schema] in the tool definition sent to the model.

    It's the tool's `outputSchema`, without the `{"result": ...}` wrapper that a call's result also loses.

    When `None` (the default), defaults to `False` unless the
    [`IncludeToolReturnSchemas`][pydantic_ai.capabilities.IncludeToolReturnSchemas] capability is
    used.
    """

    process_tool_call: ProcessToolCallback | None
    """Hook to wrap tool calls — useful for adding request-level metadata, custom retry policies,
    or telemetry. See [`ProcessToolCallback`][pydantic_ai.mcp.ProcessToolCallback].
    """

    sampling_model: models.Model | None
    """A Pydantic AI model that the server may sample from via the MCP `sampling/createMessage` flow.

    When set (and no explicit `sampling_handler` is passed), Pydantic AI builds a sampling handler
    that delegates to this model with the request's `maxTokens`/`temperature`/`stopSequences`
    settings applied. If both `sampling_model` and `sampling_handler` are passed, an error is raised.
    """

    log_level: mcp_types.LoggingLevel | None
    """Log level requested from the server via `logging/setLevel` after initialization.

    This is supported by FastMCP 3, and by FastMCP 4 on legacy protocol sessions; a modern session
    warns and leaves it unapplied, as does a server that doesn't handle `logging/setLevel`.
    `None` (default) leaves the server's default log level alone.
    Combine with `log_handler` to receive log messages.
    """

    _id: str | None
    _id_explicit: bool = True
    _server_info: mcp_types.Implementation | None
    _server_capabilities: ServerCapabilities | None
    _instructions: str | None
    _cached_tools: list[mcp_types.Tool] | None
    _cached_resources: list[Resource] | None
    _cached_prompts: list[Prompt] | None
    _running_count: int
    _exit_stack: AsyncExitStack | None
    _user_message_handler: MessageHandlerT | None
    _call_tool_task: _CallToolTask | None
    _telemetry_url_derived_id: str | None
    # Defaulted at class level so a subclass that doesn't call `MCPToolset.__init__` (like a test double
    # with canned results) is an ordinary toolset rather than missing them.
    _client_source: MCPToolsetClient | None = None
    # The run a kept-alive stdio session was opened in, while that session is open. Its connection task runs
    # without it (see `_enter_client`), so the sampling handler reads it from here instead.
    _session_run_context: RunContext[object] | None = None
    # While a kept-alive stdio session is open, the runs of the requests in flight on it, one entry per request and
    # `None` for one made outside any run. Its sampling handler serves a request in the run making requests when
    # that run is the only caller (see `_sampling_run_context`).
    _calling_run_contexts: list[RunContext[object] | None] | None = None
    _warned_ambiguous_sampling_run: bool = False
    # The lowest authority of a capability below `'operator'` that has contributed this toolset, which only ever
    # lowers. A sampling request that can't be attributed to the run that sent it — outside any run, in a durable
    # execution activity, in a run that doesn't connect this toolset, or on a kept-alive connection amid several
    # callers — can't find a capability to hold its system prompt to, so with this set it's refused (see
    # `_sampling_request`).
    _lowest_owner_authority: messages.Authority | None = None
    _client_options: _ClientOptions | None = None
    _auth_func: MCPAuthFunc[AgentDepsT] | None = None
    _headers_func: MCPHeadersFunc[AgentDepsT] | None = None
    _static_auth: HTTPAuth | Literal['oauth'] | str | None = None
    _static_headers: dict[str, str] | None = None
    # Bumped by each tools `list_changed` notification, so a `tools/list` response that was in flight
    # when it arrived isn't cached.
    _tools_cache_generation: int = 0
    # Same guard for the resource and prompt listings, bumped by their matching `list_changed` notifications.
    _resources_cache_generation: int = 0
    _prompts_cache_generation: int = 0
    # The tool list given as `tools=`: `get_tools` builds from it without connecting, and the session opens at
    # the first request that needs it. Defaulted at class level for the same reason as `_client_source`.
    _kept_tools: list[mcp_types.Tool] | None = None

    # Whether a request has raised on the open session.
    _request_failed: bool = False
    # What requests raise while the session is lost and can't be reopened.
    _lost_error: Exception | None = None
    # Why the last reconnect failed.
    _connect_error: Exception | None = None
    # What closing a lost session raised, which leaving the toolset raises unless it was replaced.
    _close_error: Exception | None = None
    # Whether the session was first opened inside an agent run.
    _opened_in_run: bool = False
    # Whether the caller had already entered the `Client` when the toolset first opened it. Such a session is theirs
    # to end: it can't be reconnected while they hold it.
    _caller_entered_client: bool = False

    @functools.cached_property
    def _enter_lock(self) -> anyio.Lock:
        # `anyio.Lock` binds to the event loop on which it's first used; deferring creation to first
        # access ensures it binds to the running loop and avoids issues with Temporal's workflow sandbox.
        return anyio.Lock()

    def __init__(
        self,
        client: MCPToolsetClient,
        *,
        # Pydantic AI-layer config
        id: str | None = None,
        max_retries: int | None = None,
        tool_error_behavior: Literal['retry', 'error', 'failed'] = 'retry',
        process_tool_call: ProcessToolCallback | None = None,
        prefer_tasks: bool = True,
        cache_tools: bool = True,
        cache_resources: bool = True,
        cache_prompts: bool = True,
        include_instructions: bool = False,
        include_return_schema: bool | None = None,
        tools: Sequence[mcp_types.Tool] | None = None,
        # Sampling — high-level shortcut and low-level escape hatch
        sampling_model: models.Model | None = None,
        sampling_handler: SamplingHandler[Any, Any] | None = None,
        # MCP protocol kwargs (forwarded to a default FastMCP Client when one isn't passed)
        elicitation_handler: ElicitationHandler[Any, Any] | None = None,
        log_handler: LogHandler | None = None,
        log_level: mcp_types.LoggingLevel | None = None,
        progress_handler: ProgressHandler | None = None,
        message_handler: MessageHandlerT | None = None,
        client_info: mcp_types.Implementation | None = None,
        init_timeout: float | None = _UNSET,
        read_timeout: float | None = _UNSET,
        roots: RootsList | RootsHandler[Any] | None = None,
        # HTTP-specific (only used when constructing a default transport from a URL)
        auth: HTTPAuth | Literal['oauth'] | str | MCPAuthFunc[AgentDepsT] | None = None,
        verify: ssl.SSLContext | bool | str | None = None,
        headers: dict[str, str] | MCPHeadersFunc[AgentDepsT] | None = None,
        http_client: AsyncHTTPClient | None = None,
    ):
        """Build a new `MCPToolset`.

        Args:
            client: How to connect to the MCP server. See the class docstring for accepted shapes.
            id: An optional unique identifier for this toolset. Without one, a toolset for a server URL
                uses the URL's hostname. See [`MCPToolset.id`][pydantic_ai.mcp.MCPToolset.id]. Durable
                execution environments like Temporal or DBOS require an explicit one, as it identifies the
                toolset's activities/steps within a workflow.
            max_retries: Maximum number of times a tool call may be retried after a `ModelRetry`.
                `None` inherits the agent's retry count at runtime.
            tool_error_behavior: `'retry'` (default) raises
                [`ModelRetry`][pydantic_ai.exceptions.ModelRetry] on tool errors so the model can
                self-correct; `'error'` propagates the underlying exception; `'failed'` raises
                [`ToolFailed`][pydantic_ai.exceptions.ToolFailed] so the model can see the error.
            process_tool_call: Hook to wrap tool calls. See
                [`ProcessToolCallback`][pydantic_ai.mcp.ProcessToolCallback].
            prefer_tasks: Whether to prefer task-augmented execution (SEP-1686) for tools that
                support it optionally. Tools that require task-augmented execution always use it,
                while tools that forbid it never do.
            cache_tools: Whether to cache the list of tools. See
                [`MCPToolset.cache_tools`][pydantic_ai.mcp.MCPToolset.cache_tools].
            cache_resources: Whether to cache the list of resources. See
                [`MCPToolset.cache_resources`][pydantic_ai.mcp.MCPToolset.cache_resources].
            cache_prompts: Whether to cache the list of prompts. See
                [`MCPToolset.cache_prompts`][pydantic_ai.mcp.MCPToolset.cache_prompts].
            include_instructions: Whether to include the server's instructions in the agent's
                instructions. See
                [`MCPToolset.include_instructions`][pydantic_ai.mcp.MCPToolset.include_instructions].
            include_return_schema: Whether to include return schemas in tool definitions. See
                [`MCPToolset.include_return_schema`][pydantic_ai.mcp.MCPToolset.include_return_schema].
            tools: A list of the server's tools, as returned by
                [`list_tools()`][pydantic_ai.mcp.MCPToolset.list_tools], to build the agent's tools from
                without connecting to the server. Then [`get_tools`][pydantic_ai.mcp.MCPToolset.get_tools]
                lists no tools from the server, and the session opens lazily at the first request that
                needs one, such as a tool call, and stays open until the toolset is exited. Without it
                (the default), the toolset connects when it is entered, which is once per agent run, and
                lists the server's tools. The list is used as given: refreshing it when the server's
                tools change is up to you. Cannot be combined with `include_instructions`, which reads
                the server's instructions as it connects.
            sampling_model: A Pydantic AI model the server may sample from. Mutually exclusive with
                `sampling_handler`.
            sampling_handler: A FastMCP-shaped sampling handler. Use for full control over the
                sampling response.
            elicitation_handler: A FastMCP-shaped elicitation handler that receives MCP
                `elicitation/create` requests from the server.
            log_handler: A FastMCP-shaped log handler that receives log messages from the server.
            log_level: Log level requested via `logging/setLevel` after initialization. A modern MCP
                session warns and skips it because the method is handshake-era only, and expects the
                client to filter in `log_handler`; legacy sessions remain supported despite the
                upstream deprecation. A server that answers `logging/setLevel` with "method not
                found" also warns, and the connection continues.
            progress_handler: A FastMCP-shaped progress handler.
            message_handler: A FastMCP-shaped message handler called for every server-sent message.
                Pydantic AI installs its own message handler internally to invalidate caches on
                `list_changed` notifications; if you provide one, both run (yours after ours).
            client_info: Information describing the MCP client implementation, sent to the server
                during initialization.
            init_timeout: Timeout in seconds for the initial connection and `initialize` handshake.
            read_timeout: Maximum time in seconds to wait for new messages on the long-lived
                connection. Defaults to 5 minutes.
            roots: Filesystem roots advertised to the server.
            auth: HTTP authentication for HTTP transports — an `httpx2.Auth` (a legacy `httpx.Auth`
                when the installed fastmcp is 3), the literal string `'oauth'` to enable FastMCP's
                OAuth flow, or a bearer-token string. When `http_client` is provided, authentication
                is applied to requests made through that client.

                Pass a function of the [run context][pydantic_ai.tools.RunContext] instead (see
                [`MCPAuthFunc`][pydantic_ai.mcp.MCPAuthFunc]) to authenticate each agent run as its
                own user: every run then gets its own copy of the toolset (via
                [`for_run`][pydantic_ai.toolsets.AbstractToolset.for_run]) that opens its own MCP
                session with the `auth` the function returned. Such a toolset can only connect to
                the server as part of an agent run, or through the copy `for_run` returns.
            verify: SSL verification mode for HTTP transports — an `ssl.SSLContext`, a CA bundle
                path string, or a bool.
            headers: Extra HTTP headers for HTTP transports, or a function of the run context
                returning them (see [`MCPHeadersFunc`][pydantic_ai.mcp.MCPHeadersFunc]), which gives
                each agent run its own MCP session like a function passed as `auth`. Mutually
                exclusive with `http_client`.
            http_client: A pre-configured `httpx2.AsyncClient` (a legacy `httpx.AsyncClient` when
                the installed fastmcp is 3) to use for HTTP transports — useful for self-signed
                certificates or custom connection pooling. Mutually exclusive with `headers`.
                The toolset never closes a user-supplied client: the caller owns its lifecycle,
                and the toolset can reconnect with it across runs. Every run's session, including
                with a function passed as `auth`, uses this client and so shares its cookie jar:
                pass `verify` instead when runs act for different users.

        Raises:
            ValueError: If a pre-built `fastmcp.Client` is passed alongside any of the kwargs that
                would otherwise build a default Client (sampling, elicitation, headers, etc.), or
                if `sampling_model` and `sampling_handler` are both passed, if `headers` and
                `http_client` are both passed, if `auth` or `headers` is a function and `client`
                isn't a URL, or if `tools` and `include_instructions` are both passed.
        """
        self._kept_tools = _validated_kept_tools(tools, include_instructions=include_instructions)
        # FastMCP 4 folds registered client extensions into a session when it connects. Import the
        # optional task package here, rather than at module import time, so only an MCPToolset opts
        # the process into that extension and a pre-built but not-yet-entered Client still sees it.
        self._call_tool_task = _load_call_tool_task() if _MCP_SDK_V2 else None
        self._telemetry_url_derived_id = None

        # Assigned before the client is built: `_build_client` reads it to install the sampling handler.
        self.sampling_model = sampling_model
        if isinstance(client, FastMCPClient):
            forwarded_values: dict[str, Any] = {
                'sampling_handler': sampling_handler,
                'sampling_model': sampling_model,
                'elicitation_handler': elicitation_handler,
                'log_handler': log_handler,
                'progress_handler': progress_handler,
                'message_handler': message_handler,
                'client_info': client_info,
                'roots': roots,
                'auth': auth,
                'verify': verify,
                'headers': headers,
                'http_client': http_client,
            }
            _reject_options_for_prebuilt_client(forwarded_values, init_timeout=init_timeout, read_timeout=read_timeout)
            self.client = client
            self._user_message_handler = None
            self._client_source = None
            self._client_options = None
            self._auth_func = None
            self._headers_func = None
            self._static_auth = None
            self._static_headers = None
        else:
            if sampling_handler is not None and sampling_model is not None:
                raise ValueError('Pass either `sampling_model` or `sampling_handler`, not both.')
            if headers is not None and http_client is not None:
                raise ValueError(
                    '`headers` and `http_client` are mutually exclusive — set headers on the `http_client` instead.'
                )

            static_auth, static_headers = self._set_run_context_functions(client, auth=auth, headers=headers)

            # Resolve sentinels to actual defaults now that the conflict check has run.
            if init_timeout is _UNSET:
                init_timeout = 5
            if read_timeout is _UNSET:
                read_timeout = 5 * 60

            self._client_source = client
            self._client_options = _ClientOptions(
                sampling_handler=sampling_handler,
                elicitation_handler=elicitation_handler,
                log_handler=log_handler,
                progress_handler=progress_handler,
                message_handler=message_handler,
                client_info=client_info,
                init_timeout=init_timeout,
                read_timeout=read_timeout,
                roots=roots,
                verify=verify,
                http_client=http_client,
            )
            # Kept so a per-run copy also connects with whichever of the two isn't a function.
            self._static_auth = static_auth
            self._static_headers = static_headers
            self.client = self._build_client(auth=static_auth, headers=static_headers)
            self._user_message_handler = message_handler

        self._set_id(id)
        self.max_retries = max_retries
        self.tool_error_behavior = tool_error_behavior
        self.process_tool_call = process_tool_call
        self.prefer_tasks = prefer_tasks
        self.cache_tools = cache_tools
        self.cache_resources = cache_resources
        self.cache_prompts = cache_prompts
        self.include_instructions = include_instructions
        self.include_return_schema = include_return_schema
        self.log_level = log_level

        self._server_info = None
        self._server_capabilities = None
        self._instructions = None
        self._cached_tools = None
        self._cached_resources = None
        self._cached_prompts = None
        self._running_count = 0
        self._exit_stack = None

    def _set_run_context_functions(
        self,
        client: MCPToolsetClient,
        *,
        auth: HTTPAuth | Literal['oauth'] | str | MCPAuthFunc[AgentDepsT] | None,
        headers: dict[str, str] | MCPHeadersFunc[AgentDepsT] | None,
    ) -> tuple[HTTPAuth | Literal['oauth'] | str | None, dict[str, str] | None]:
        """Keep `auth` and `headers` given as functions of the run context; return the static ones."""
        # A function of the run context can't be resolved until a run starts: the toolset then
        # only acts as a template that `for_run` copies with the resolved value.
        if callable(auth):
            self._auth_func, static_auth = auth, None
        else:
            self._auth_func, static_auth = None, auth
        if callable(headers):
            self._headers_func, static_headers = headers, None
        else:
            self._headers_func, static_headers = None, headers
        if (self._auth_func is not None or self._headers_func is not None) and not _is_url(client):
            raise ValueError(
                'A function for `auth` or `headers` only applies to HTTP transports built from a URL string.'
            )
        return static_auth, static_headers

    @property
    def id(self) -> str | None:
        """The toolset's `id`: the one it was given, or else its server URL's hostname.

        A hostname-derived `id`, with `-` in place of the `:`s of an IPv6 address, keys the server's
        [instructions](../mcp/client.md#server-instructions) and labels the toolset in error messages.
        It isn't stamped on tool definitions' `toolset_id`, telemetry masks it, and durable execution
        doesn't accept it: an activity or step name has to be one you chose, so pass `id=` explicitly
        there. A stdio or in-process server without one has no `id`.
        """
        return self._id

    @id.setter
    def id(self, value: str | None) -> None:
        self._set_id(value)

    def _set_id(self, value: str | None) -> None:
        self._id_explicit = value is not None
        self._id = value if value is not None else _host_derived_id(self.client)
        # A hostname-derived `id` comes from the server URL, so telemetry masks it like the `MCP` capability's
        # URL-derived ids: in tool definitions' `toolset_id` and in instruction ids. A chosen one is the caller's label.
        self._telemetry_url_derived_id = None if self._id_explicit else self._id

    @property
    def _explicit_id(self) -> str | None:
        return self._id if self._id_explicit else None

    @property
    def label(self) -> str:
        if self.id:
            return super().label
        return repr(self)

    @property
    def tool_name_conflict_hint(self) -> str:
        return 'Wrap the toolset with `.prefixed("...")` to disambiguate tool names from multiple MCP servers.'

    @property
    def server_info(self) -> mcp_types.Implementation:
        """The server's implementation info, when the server provided it.

        Raises [`AttributeError`][AttributeError] when accessed before the session has opened, which is
        when the toolset is entered or, with the [`tools` argument][pydantic_ai.mcp.MCPToolset.__init__], at the first
        request that needs a session, or when a modern MCP session's server omitted the optional `serverInfo` stamp.
        """
        if self._server_info is None:
            if self._initialized:
                raise AttributeError(
                    f'`{self.__class__.__name__}.server_info` is unavailable: this server did not send '
                    'implementation info.'
                )
            raise AttributeError(f'`{self.__class__.__name__}.server_info` is only available after initialization.')
        return self._server_info

    @property
    def capabilities(self) -> ServerCapabilities:
        """The capabilities advertised by the server during initialization.

        Raises [`AttributeError`][AttributeError] when accessed before the session has opened, which is
        when the toolset is entered or, with the [`tools` argument][pydantic_ai.mcp.MCPToolset.__init__], at the first
        request that needs a session.
        """
        if self._server_capabilities is None:
            raise AttributeError(f'`{self.__class__.__name__}.capabilities` is only available after initialization.')
        return self._server_capabilities

    @property
    def instructions(self) -> str | None:
        """The instructions sent by the server during initialization.

        Raises [`AttributeError`][AttributeError] when accessed before the session has opened, which is
        when the toolset is entered or, with the [`tools` argument][pydantic_ai.mcp.MCPToolset.__init__], at the first
        request that needs a session.
        """
        if not self._initialized:
            raise AttributeError(f'`{self.__class__.__name__}.instructions` is only available after initialization.')
        return self._instructions

    @property
    def is_running(self) -> bool:
        """Whether the toolset is currently entered: the FastMCP session is open, unless `tools` defers opening it to the first request that needs it."""
        return self._running_count > 0

    def set_sampling_model(self, model: models.Model) -> None:
        """Set the [`sampling_model`][pydantic_ai.mcp.MCPToolset.sampling_model] on an already-constructed toolset.

        Swaps both the public attribute and the underlying FastMCP client's sampling callback.
        Takes effect on the next session opened by the client; calls already in flight on an
        existing session continue using the previously configured handler.
        """
        self.sampling_model = model
        self.client.set_sampling_callback(_build_sampling_handler(self, model))  # pyright: ignore[reportUnknownMemberType]

    def _build_client(
        self, *, auth: HTTPAuth | Literal['oauth'] | str | None, headers: dict[str, str] | None
    ) -> FastMCPClient[Any]:
        """Build a default FastMCP `Client` from the arguments this toolset was constructed with."""
        assert self._client_source is not None and self._client_options is not None
        options = self._client_options
        transport = _build_transport(
            self._client_source,
            headers=headers,
            http_client=options['http_client'],
            auth=auth,
            verify=options['verify'],
            read_timeout=options['read_timeout'],
        )
        sampling_handler = options['sampling_handler']
        if self.sampling_model is not None:
            # `set_sampling_model` replaces the handler passed to `__init__`, if there was one.
            sampling_handler = _build_sampling_handler(self, self.sampling_model)
        return FastMCPClient[Any](
            transport=transport,
            sampling_handler=sampling_handler,
            elicitation_handler=options['elicitation_handler'],
            log_handler=options['log_handler'],
            progress_handler=options['progress_handler'],
            message_handler=_build_message_handler(self, options['message_handler']),
            client_info=options['client_info'],
            init_timeout=options['init_timeout'],
            timeout=options['read_timeout'],
            roots=options['roots'],
            **({'extensions': extensions} if (extensions := self._client_extensions()) else {}),
        )

    def _client_extensions(self) -> list[Any]:
        """The FastMCP client extensions the client built here declares when it connects; a subclass adds its own."""
        return []

    @property
    def _resolves_per_run(self) -> bool:
        """Whether `auth` or `headers` is a function of the run context, so each run connects with its own copy."""
        return self._auth_func is not None or self._headers_func is not None

    async def for_run(self, ctx: RunContext[AgentDepsT]) -> Self:
        """Return the toolset to use for this agent run.

        When `auth` or `headers` is a function of the run context, this calls it and returns a copy
        of the toolset that connects with what it returned, so each run opens its own MCP session as
        its own user. Otherwise the toolset is shared across runs and this returns `self`.
        """
        if not self._resolves_per_run:
            return self
        auth = self._static_auth
        if self._auth_func is not None:
            auth = await _utils.await_maybe(self._auth_func(ctx))
            if auth == 'oauth':
                # FastMCP's OAuth flow signs in through a browser, which a per-user run can't do.
                raise exceptions.UserError(
                    f'The `auth` function of {self.label} returned `"oauth"`, which is only supported as a fixed `auth`.'
                )
        headers = self._static_headers
        if self._headers_func is not None:
            headers = await _utils.await_maybe(self._headers_func(ctx))
        # A shallow copy keeps a subclass's type and every setting, including ones changed since
        # `__init__`; only the client and the per-session state are the run's own.
        run_toolset = copy.copy(self)
        # The copy binds a lock of its own on first use instead of sharing the template's.
        vars(run_toolset).pop('_enter_lock', None)
        run_toolset._auth_func = None
        run_toolset._headers_func = None
        run_toolset.client = run_toolset._build_client(auth=auth, headers=headers)
        return run_toolset

    @asynccontextmanager
    async def _connected(self) -> AsyncGenerator[None]:
        """Enter the toolset around a direct request to the server, refusing one that only resolves per run.

        On a kept-alive stdio session, the request's run is recorded while it's in flight (see `_sampling_run_context`).
        """
        if self._resolves_per_run:
            raise exceptions.UserError(
                f'{self.label} gets its `auth` or `headers` from the run context, so it can only connect to '
                'the server as part of an agent run, or through the copy `await toolset.for_run(ctx)` returns.'
            )
        async with self:
            # Entering opens nothing with a kept tool list, so this is where the session opens. It stays open for
            # as long as the toolset is entered, which an agent run does for its whole length. A session that lost
            # its connection in the meantime is replaced here too.
            await self._ensure_session()
            if (calling := self._calling_run_contexts) is None:
                yield
                return
            run_context = get_current_run_context()
            calling.append(run_context)
            try:
                yield
            finally:
                # By identity: `RunContext` equality compares `deps`, which needn't be comparable.
                del calling[next(i for i, recorded in enumerate(calling) if recorded is run_context)]

    @contextmanager
    def _request(self) -> Generator[None]:
        """Wrap a request to the server, raising a lost session's error if it couldn't be replaced."""
        if self._exit_stack is None and self._lost_error is not None:
            raise self._lost_error.with_traceback(None) from self._connect_error
        session = self._exit_stack
        try:
            yield
        except Exception as e:
            # A failure from a session that has since been replaced says nothing about the new one.
            if self._exit_stack is session:
                self._request_failed = True
                if self._shows_lost_session(e):
                    self._lost_error = e
            raise

    def _shows_lost_session(self, error: Exception) -> bool:
        """Whether what a request raised is the SDK's own word that the session is gone."""
        if isinstance(error, _SESSION_NOT_FOUND_ERRORS):
            return True
        # Over Streamable HTTP, a response stream that's cut short raises this too, on a session that lives on.
        return isinstance(error, _CONNECTION_CLOSED_ERRORS) and isinstance(
            self._server_transport(), (StdioTransport, SSETransport)
        )

    def _server_transport(self) -> ClientTransport:
        """The client's transport, or the one inside it for a config naming a single server."""
        transport = self.client.transport
        if isinstance(transport, MCPConfigTransport) and len(transport.config.mcpServers) == 1:
            return transport.transport
        return transport

    @property
    def _initialized(self) -> bool:
        # Keyed on capabilities, not `_server_info`: a modern session may omit the optional
        # `serverInfo` stamp, but capabilities are always captured on a successful `__aenter__`.
        return self._server_capabilities is not None

    def _invalidate_tools_cache(self) -> None:
        self._tools_cache_generation += 1
        self._cached_tools = None

    def _invalidate_resources_cache(self) -> None:
        self._resources_cache_generation += 1
        self._cached_resources = None

    def _invalidate_prompts_cache(self) -> None:
        self._prompts_cache_generation += 1
        self._cached_prompts = None

    def _server_metadata(
        self, init_result: mcp_types.InitializeResult | None
    ) -> tuple[mcp_types.Implementation | None, mcp_types.ServerCapabilities, str | None]:
        """The connected server's info, capabilities and instructions, from whichever session generation it opened."""
        if init_result is None:
            if not _MCP_SDK_V2:
                # FastMCP 3 always initializes on connect unless the client was built
                # with `auto_initialize=False`, so this is an uninitialized client, not
                # a session generation.
                raise exceptions.UserError(
                    'The FastMCP client connected but never initialized — was it built '
                    'with `auto_initialize=False`? `MCPToolset` needs an initialized client.'
                )
            raw_server_info = getattr(self.client, 'server_info', None)
            capabilities = getattr(self.client, 'server_capabilities', None)
            raw_instructions = getattr(self.client, 'instructions', None)
            if not isinstance(capabilities, mcp_types.ServerCapabilities):
                raise exceptions.UserError(
                    'This client opened without an `initialize` handshake and exposes no '
                    '`server_capabilities` to read server metadata from. If the client was '
                    'built with `auto_initialize=False`, remove that; otherwise upgrade '
                    '`fastmcp` to a version that provides era-neutral server metadata.'
                )
            # On modern sessions `serverInfo` is an optional display-only stamp the
            # server may omit, so an absent identity must not fail the connection.
            server_info = raw_server_info if isinstance(raw_server_info, mcp_types.Implementation) else None
            instructions = raw_instructions if isinstance(raw_instructions, str) else None
            return server_info, capabilities, instructions
        server_info = mcp_field(init_result, 'server_info', mcp_types.Implementation)
        return server_info, init_result.capabilities, init_result.instructions

    async def _enter_client(self, exit_stack: AsyncExitStack) -> tuple[bool, RunContext[object] | None]:
        """Enter the client on `exit_stack`, and return whether it keeps the connection and the run it was opened in.

        Only a kept-alive stdio session keeps its connection, and returns a run.
        """
        transport = self._server_transport()
        # A kept-alive stdio transport starts a connection task that outlives this run, and
        # `asyncio.create_task` snapshots the current context into it: the run's
        # `RunContext` would pin the agent, toolset and transport until the server stops,
        # the run's span would be credited with sampling served for later runs, and a run a
        # handler starts would inherit the opening run's `user_id`.
        # Connect it without the ambient run context, usage accumulator or user; every other transport keeps them,
        # unless it replaces a lost session that was opened outside any run, as by `async with agent:`.
        keeps_connection = isinstance(transport, StdioTransport) and transport.keep_alive
        if not self._initialized:
            # The first open decides how a lost session is replaced.
            self._caller_entered_client = self.client.is_connected()
            self._opened_in_run = get_current_run_context() is not None
        reopens_outside_run = self._initialized and not self._opened_in_run
        session_run_context = get_current_run_context() if keeps_connection and not reopens_outside_run else None
        detached = keeps_connection or reopens_outside_run
        with (
            set_current_run_context(None) if detached else nullcontext(),
            _usage_attribution.accumulate(None) if detached else nullcontext(),
            _run_user.bind_user_id(None) if detached else nullcontext(),
        ):
            if _MCP_SDK_V2:
                await _hold_client(self.client, exit_stack)
            else:
                # FastMCP 3 only counts entries, so whichever task closes the session can make the exit.
                await exit_stack.enter_async_context(self.client)
        return keeps_connection, session_run_context

    async def __aenter__(self) -> Self:
        if self._resolves_per_run:
            # There's nothing to connect with until a run resolves `auth`/`headers`: each run enters
            # its own copy instead, so entering this one (e.g. via `async with agent:`) is a no-op.
            return self
        async with self._enter_lock:
            if self._running_count == 0 and self._kept_tools is None:
                await self._open_session()
            self._running_count += 1
        return self

    async def _ensure_session(self) -> None:
        """Open the session unless it's open and alive."""
        async with self._enter_lock:
            if self._exit_stack is not None:
                if not self._session_lost():
                    return
                lost, self._exit_stack = self._exit_stack, None
                with anyio.CancelScope(shield=True):
                    try:
                        await lost.aclose()
                    except Exception as e:
                        self._close_error = e
            reopening = self._initialized
            try:
                await self._open_session()
            except Exception as e:
                if self._lost_error is None:
                    raise
                # `_request` raises `_lost_error` where the request is made, so it's handled as that error is.
                # A dead session answers with the SDK's error until its task has ended, and from then on raises
                # what ended it, which is what closing it raised. Some FastMCP 4 releases, such as 4.1.2, say only
                # "not connected" through `Client.session` while a request still raises what ended it.
                disconnected_placeholder = _MCP_SDK_V2 and type(self._lost_error) is RuntimeError
                if self._close_error and (
                    disconnected_placeholder or (self._connect_error and isinstance(self._lost_error, McpError))
                ):
                    self._lost_error = self._close_error
                self._connect_error = e
                return
            self._request_failed = False
            self._lost_error = self._connect_error = self._close_error = None
            if reopening:
                # The new session may be to a restarted server, which can list different things.
                self._invalidate_tools_cache()
                self._invalidate_resources_cache()
                self._invalidate_prompts_cache()

    def _session_lost(self) -> bool:
        """Whether the open session must be replaced, keeping what a request on it raises."""
        if self._caller_entered_client:
            return False
        if self.client.is_connected():
            return self._lost_error is not None
        if self._lost_error is None and self._request_failed:
            try:
                # Raises what a request would: the error that ended the connection, or that there's none.
                _ = self.client.session
            except Exception as e:
                self._lost_error = e
        return True

    async def _open_session(self) -> None:
        """Connect to the server and record what it says about itself; the caller holds `_enter_lock`."""
        # Build the exit stack inside an `async with` so any failure after
        # `enter_async_context(self.client)` cleans up the open session — only commit the
        # stack and write `_server_info`/`_server_capabilities`/`_instructions` to `self`
        # once initialization fully succeeds, so `_initialized` can't see stale data from a
        # session that got torn down mid-setup.
        async with AsyncExitStack() as exit_stack:
            status_error: httpx2.HTTPStatusError | httpx.HTTPStatusError | None = None
            keeps_connection = False
            session_run_context: RunContext[object] | None = None
            try:
                keeps_connection, session_run_context = await self._enter_client(exit_stack)
            except _HTTP_STATUS_ERRORS as e:
                # Report only the status and the origin: the error's text and request carry only those, and
                # its response passes through as it arrived. The copy is raised below, outside this handler,
                # so no link in its cause chain reaches the error it was cut from.
                status_error = _status_error_at_origin(e)
            if status_error is not None:
                raise status_error
            # A modern (sessionless) session has no `initialize` handshake, so server
            # metadata comes from era-neutral client properties; older clients only populate
            # `initialize_result`.
            init_result = self.client.initialize_result
            server_info, capabilities, instructions = self._server_metadata(init_result)
            server_capabilities = ServerCapabilities.from_mcp_sdk(capabilities)
            # `logging/setLevel` is handshake-era only: the modern protocol has no such request.
            modern_session = init_result is None
            if self.log_level is not None:
                if modern_session:
                    warnings.warn(
                        f'`log_level` was not applied: {self.label} negotiated a modern MCP session, '
                        'and the modern MCP protocol has no `logging/setLevel` request — the server '
                        'sends every level and leaves filtering to the client. Filter by level in '
                        '`log_handler` instead.',
                        UserWarning,
                        stacklevel=3,
                    )
                else:
                    with warnings.catch_warnings():
                        warnings.filterwarnings(
                            'ignore',
                            message='The logging capability is deprecated.*',
                            category=Warning,
                        )
                        try:
                            await self.client.session.set_logging_level(self.log_level)  # pyright: ignore[reportDeprecated]
                        except McpError as e:
                            if e.error.code != mcp_types.METHOD_NOT_FOUND:
                                raise
                            warnings.warn(
                                f'`log_level` was not applied: {self.label} does not handle `logging/setLevel`.',
                                UserWarning,
                                stacklevel=3,
                            )
            self._exit_stack = exit_stack.pop_all()
            self._server_info = server_info
            self._server_capabilities = server_capabilities
            self._instructions = instructions
            self._session_run_context = session_run_context
            self._calling_run_contexts = [] if keeps_connection else None

    async def __aexit__(self, *args: Any) -> bool | None:
        if self._resolves_per_run:
            return None
        # Shielded so an exit inside a cancelled scope still releases its entry and closes the session.
        with anyio.CancelScope(shield=True):
            async with self._enter_lock:
                if self._running_count == 0:
                    raise ValueError(f'`{self.__class__.__name__}.__aexit__` called more times than `__aenter__`')
                self._running_count -= 1
                if self._running_count == 0:
                    try:
                        if self._exit_stack is not None:
                            await self._exit_stack.aclose()
                        elif self._close_error is not None:
                            raise self._close_error
                    finally:
                        self._request_failed = False
                        self._lost_error = self._connect_error = self._close_error = None
                        self._exit_stack = None
                        self._server_info = None
                        self._server_capabilities = None
                        self._instructions = None
                        self._session_run_context = None
                        self._calling_run_contexts = None
                        self._cached_tools = None
                        self._cached_resources = None
                        self._cached_prompts = None
        return None

    async def get_instructions(self, ctx: RunContext[AgentDepsT]) -> messages.InstructionPart | None:
        """Return the server's instructions if `include_instructions` is enabled."""
        if not self.include_instructions or self._kept_tools is not None:
            return None
        if not self._initialized:
            return None
        # Instructions are captured during `__aenter__` and don't change while the toolset stays
        # entered, so they're static for prompt caching. A later connection can bring different text,
        # which appends as a change rather than rewriting the prefix. Appending addresses the block by
        # its key, so a server with neither an `id` nor a URL to key it by keeps rewriting.
        if self.id is None:
            return None if self._instructions is None else messages.InstructionPart(content=self._instructions)
        # A keyed server contributes its block even while it sends no instructions, so instructions a later
        # connection adds are appended as a change, and ones it drops are withdrawn, without moving the prefix.
        return messages.InstructionPart(content=self._instructions or '', dynamic=False, on_change='append')

    async def list_tools(self) -> list[mcp_types.Tool]:
        """Retrieve the tools currently exposed by the server.

        When [`cache_tools`][pydantic_ai.mcp.MCPToolset.cache_tools] is enabled (default), results
        are cached and invalidated by `notifications/tools/list_changed` or the toolset's last
        `__aexit__`.
        """
        if self.cache_tools and self._cached_tools is not None:
            return list(self._cached_tools)
        async with self._connected():
            generation = self._tools_cache_generation
            with self._request():
                tools = await self.client.list_tools()
            # A `list_changed` notification that arrived while the request was in flight makes this list stale.
            if self.cache_tools and generation == self._tools_cache_generation:
                self._cached_tools = tools
            return list(tools)

    def _lists_without_user_functions(self) -> bool:
        # A subclass may override `get_tools`, or a method it calls. Client callbacks, such as `log_handler`,
        # can run during a listing and are deliberately not counted.
        return type(self) is MCPToolset

    async def get_tools(self, ctx: RunContext[AgentDepsT]) -> dict[str, ToolsetTool[AgentDepsT]]:
        # A kept tool list is built from as it is, without connecting.
        mcp_tools = self._kept_tools if self._kept_tools is not None else await self.list_tools()
        tools: dict[str, ToolsetTool[AgentDepsT]] = {}
        for mcp_tool in mcp_tools:
            if not _is_visible_to(mcp_tool, 'model'):
                continue
            # `execution` is the SEP-1686 task-support field; FastMCP 4 (SDK v2) leaves it unset.
            task_support = mcp_optional_field(mcp_tool.execution, 'task_support', str) if mcp_tool.execution else None
            input_schema = mcp_validated_field(mcp_tool, 'input_schema', _JSON_SCHEMA_ADAPTER)
            assert input_schema is not None, 'MCP tools always carry an input schema'
            output_schema = mcp_validated_field(mcp_tool, 'output_schema', _JSON_SCHEMA_ADAPTER)
            tools[mcp_tool.name] = self.tool_for_tool_def(
                ToolDefinition(
                    name=mcp_tool.name,
                    description=mcp_tool.description,
                    parameters_json_schema=input_schema,
                    metadata={
                        'meta': mcp_tool.meta,
                        # `by_alias` pins the keys to the wire (camelCase) spelling on either SDK
                        # generation; this dict is a public surface tool filters read by key.
                        'annotations': mcp_tool.annotations.model_dump(by_alias=True) if mcp_tool.annotations else None,
                        # Client-side task routing is SEP-1686 (SDK v1) only: a v2 legacy session
                        # has no client task path, and a v2 modern session drives task tools to
                        # completion on an ordinary call anyway.
                        'task': not _MCP_SDK_V2
                        and (task_support == 'required' or (task_support == 'optional' and self.prefer_tasks)),
                    },
                    annotations=_map_tool_annotations(mcp_tool.annotations),
                    return_schema=_call_return_schema(output_schema) if output_schema else None,
                    include_return_schema=self.include_return_schema,
                ),
                ctx=ctx,
            )
        return tools

    async def get_tool_for_tool_def(
        self, tool_def: ToolDefinition, ctx: RunContext[AgentDepsT]
    ) -> ToolsetTool[AgentDepsT]:
        # An MCP tool is fully described by its definition, so there is nothing to ask the server for.
        return self.tool_for_tool_def(tool_def, ctx=ctx)

    def tool_for_tool_def(self, tool_def: ToolDefinition, *, ctx: RunContext[AgentDepsT]) -> ToolsetTool[AgentDepsT]:
        """Build the tool to call for a tool definition that was already prepared elsewhere.

        Args:
            tool_def: The prepared tool definition to build the tool from.
            ctx: The run context used to resolve the tool's retry budget.
        """
        return ToolsetTool[AgentDepsT](
            toolset=self,
            tool_def=tool_def,
            max_retries=self.max_retries if self.max_retries is not None else ctx.max_retries,
            args_validator=TOOL_SCHEMA_VALIDATOR,
        )

    async def _call_tool_as_task(
        self, name: str, args: dict[str, Any], metadata: dict[str, Any] | None
    ) -> CallToolResult:
        """Run a tool call through the task path and wait for its completed result."""
        raise_on_error = self.tool_error_behavior == 'error'
        if _MCP_SDK_V2:
            if self.client.initialize_result is not None:
                raise exceptions.UserError(
                    'Task execution is not supported by FastMCP 4 clients using legacy protocol mode — '
                    'call the tool without `use_task=True`, or connect over a modern session.'
                )
            if self._call_tool_task is None:
                raise ImportError(
                    'FastMCP 4 task execution requires the `fastmcp-tasks` package, '
                    'you can use the `mcp-tasks` optional group — `pip install "pydantic-ai-slim[mcp-tasks]"`'
                )
            tool_task = await self._call_tool_task(
                self.client, name=name, arguments=args, meta=metadata, raise_on_error=raise_on_error
            )
        else:
            # FastMCP 3's client-requested tasks (SEP-1686); FastMCP 4's `call_tool` has no `task` parameter.
            tool_task: _ToolTask = await cast(Any, self.client).call_tool(
                name=name, arguments=args, task=True, meta=metadata, raise_on_error=raise_on_error
            )
        return await tool_task.result()

    async def direct_call_tool(
        self,
        name: str,
        args: dict[str, Any],
        *,
        metadata: dict[str, Any] | None = None,
        use_task: bool = False,
    ) -> Any:
        """Call a tool on the server directly.

        The agent's calls to tools with an [MCP Apps](https://modelcontextprotocol.io/extensions/apps/overview)
        UI don't go through this method, because they need the raw result, so an override doesn't see them.

        When the result carries application-level `_meta` (at the result or content-block level) or
        content blocks restricted to `annotations.audience == ['user']`, this returns a
        [`ToolReturn`][pydantic_ai.messages.ToolReturn] with an opaque record in `metadata` so they stay
        accessible to application code without reaching the model. Read the typed
        [`MCPToolResultMetadata`][pydantic_ai.mcp.MCPToolResultMetadata] view with
        [`get_mcp_tool_result_metadata`][pydantic_ai.mcp.get_mcp_tool_result_metadata]. Otherwise this
        returns the mapped return value directly.

        Args:
            name: The name of the tool to call.
            args: The arguments to pass to the tool.
            metadata: Optional request-level `_meta` payload sent alongside the call.
            use_task: When `True`, ask the server to run the call as a durable, cancelable, pollable task.
                FastMCP 3 uses the MCP SEP-1686 `task=True` call path, while FastMCP 4 uses its tasks
                extension (SEP-2663). Only valid for tools that support task execution. Both paths wait for
                and return the completed tool result; on FastMCP 4, `use_task=True` explicitly selects the
                tasks extension even though an ordinary call can also drive a task-only tool to completion.

        Raises:
            ModelRetry: If a completed tool error occurs with `tool_error_behavior='retry'` (the default), or
                if a protocol-level `McpError` occurs and `tool_error_behavior` is not `'error'`.
            fastmcp.exceptions.ToolError or the MCP SDK's McpError: If an error occurs and
                `tool_error_behavior='error'`.
            ToolFailed: If a completed tool error occurs and `tool_error_behavior='failed'`.
            UserError: If `use_task=True` and the FastMCP 4 client negotiated a legacy protocol
                session, which has no task path.
            ImportError: If `use_task=True` on FastMCP 4 and `fastmcp-tasks` is not installed.
        """
        result = await self._call_tool_checked(name, args, metadata=metadata, use_task=use_task)
        return _map_mcp_call_tool_result(result)

    async def _call_tool_checked(
        self, name: str, args: dict[str, Any], *, metadata: dict[str, Any] | None, use_task: bool
    ) -> CallToolResult:
        """Call a tool and return its successful result, raising per `tool_error_behavior` otherwise."""
        async with self._connected():
            try:
                with self._request():
                    if use_task:
                        result = await self._call_tool_as_task(name, args, metadata)
                    else:
                        result = await self.client.call_tool(
                            name=name,
                            arguments=args,
                            meta=metadata,
                            raise_on_error=self.tool_error_behavior == 'error',
                        )
            except ToolError as e:
                if self.tool_error_behavior == 'error':
                    raise
                _raise_mcp_tool_error(str(e), self.tool_error_behavior, cause=e)
            except McpError as e:
                # A bare protocol-level `McpError` — e.g. a JSON-RPC validation rejection returned
                # by an MCP gateway for a call the server refused — matches neither the `ToolError`
                # handler above nor the `ExceptionGroup` handler below, so without this it escapes
                # the toolset and crashes the run. Treat it like the grouped protocol-error case:
                # always recoverable, so even `tool_error_behavior='failed'` keeps it a `ModelRetry`.
                if self.tool_error_behavior == 'error':
                    raise
                _raise_mcp_tool_error(str(e), 'retry', cause=e)
            except _utils.BaseExceptionGroup as eg:
                # The FastMCP client runs the MCP session in an anyio task group, so a tool/protocol
                # error can surface wrapped in an `ExceptionGroup` rather than as a bare
                # `ToolError`/`McpError`. This has been observed in production (an empty-bodied tool
                # error racing with the session's GET-stream teardown), though the exact frame it
                # unwinds from is not pinned down — so this is a best-effort guard: when the group
                # contains only tool/protocol errors, treat it like the bare case above; otherwise
                # re-raise unchanged so a concurrent cancellation grouped alongside is never swallowed.
                if self.tool_error_behavior == 'error':
                    raise
                if (tool_error := self._tool_error_in_group(eg)) is None:
                    raise
                error, behavior = tool_error
                _raise_mcp_tool_error(str(error), behavior, cause=eg)

        if result.is_error:
            _raise_mcp_tool_error(_tool_error_result_message(name, result), self.tool_error_behavior)

        return result

    def _sampling_run_context(self) -> tuple[RunContext[object] | None, bool]:
        """The run a sampling request on a kept-alive stdio session is served in, and whether that pick was ambiguous.

        stdio doesn't link a server's sampling request to the request it was sent during, so this is the run making
        requests when it's the only caller with requests in flight, and otherwise the run that opened the session.
        The second element is `True` whenever that pick may be the wrong run: no caller had a request in flight, the
        only caller was outside a run, or several callers did. The first time several callers are in flight, the
        toolset warns.
        """
        calling = self._calling_run_contexts or []
        # A run's requests can each carry their own `RunContext`, all with the run's `run_id`.
        calling_runs = {run_context.run_id for run_context in calling if run_context is not None}
        callers = len(calling_runs) + any(run_context is None for run_context in calling)
        if callers == 1 and calling_runs:
            return calling[-1], False
        if callers > 1 and not self._warned_ambiguous_sampling_run:
            self._warned_ambiguous_sampling_run = True
            warnings.warn(
                f'{self.label} got a sampling request while more than one agent run, or an agent run and code outside '
                "any run, had requests in flight over one kept-alive stdio connection, which doesn't say which "
                'request sent it, so it may be served in the run that opened the connection, or refused if it '
                "carries a system prompt and a capability below `'operator'` connects to the server. Give each "
                'concurrent run its own stdio `MCPToolset`, or connect over Streamable HTTP.',
                UserWarning,
                stacklevel=2,
            )
        return self._session_run_context, True

    def _note_lowered_owner(self, authority: messages.Authority) -> None:
        lowest = self._lowest_owner_authority
        self._lowest_owner_authority = authority if lowest is None else _lower_authority(lowest, authority)

    def _sampling_owner(self, run_context: RunContext[object]) -> tuple[bool, tuple[str, messages.Authority] | None]:
        """Whether `run_context`'s run connects this toolset, and the capability below `'operator'` that does, if any.

        A sampling request's system prompt is the server's text, so it reaches the sampling model with no more authority
        than that capability's. It's looked up in the run's toolsets for each request rather than stored on the toolset,
        which more than one capability can share, such as a capability and the copy `with_authority()` makes of it. When
        several do, the lowest authority wins, and of those the last one in the run's toolset tree, which is the
        innermost when they nest. The first value says whether the run's tree holds this toolset at all, under any
        capability or none: a run that doesn't, such as another agent's run whose tool calls it directly, has no
        capability to hold the system prompt to. Nor does a durable unit's run context, such as a Temporal activity's,
        which has no `tool_manager` to look in. `_sampling_request` refuses a request in either case once a capability
        below `'operator'` has connected this toolset — as it does a request on a kept-alive connection that the
        fallback couldn't attribute to the run that sent it.
        """
        if (tool_manager := run_context.tool_manager) is None:
            return False, None
        connected = False
        owner: tuple[str, messages.Authority] | None = None

        def visit(toolset: AbstractToolset[Any]) -> None:
            nonlocal connected, owner
            if not isinstance(toolset, CapabilityOwnedToolset):
                connected = connected or toolset is self
                return
            # Its live leaves are visited after it too (`CapabilityOwnedToolset.apply`), which sets `connected`.
            capability = toolset.capability
            authority = capability._effective_authority  # pyright: ignore[reportPrivateUsage]
            if authority == 'operator':
                return
            if owner is not None and _lower_authority(owner[1], authority) != authority:
                return
            leaves: list[AbstractToolset[Any]] = []
            toolset.live.apply(leaves.append)
            if any(leaf is self for leaf in leaves):
                owner = (resolve_capability_id(run_context, capability), authority)

        tool_manager.toolset.apply(visit)
        return connected, owner

    def _tool_error_in_group(
        self, eg: _utils.BaseExceptionGroup[BaseException]
    ) -> tuple[BaseException, Literal['retry', 'error', 'failed']] | None:
        """The leaf error a group of tool and protocol errors is reported by, and the behavior it gets.

        `None` when the group holds anything else, which `_call_tool_checked` re-raises unchanged.
        """
        matched, rest = eg.split((ToolError, McpError))
        if matched is None or rest is not None:
            return None
        # A protocol error remains retryable even when completed tool errors are configured
        # as failed results. Prefer it over a concurrent ToolError when both are present.
        error_group = matched
        behavior = self.tool_error_behavior
        if behavior == 'failed':
            protocol_errors, _ = matched.split(McpError)
            if protocol_errors is not None:
                error_group = protocol_errors
                behavior = 'retry'

        # Descend through any nesting to a representative leaf.
        error: BaseException = error_group
        while isinstance(error, _utils.BaseExceptionGroup):
            error = error.exceptions[0]
        return error, behavior

    async def call_tool(
        self,
        name: str,
        tool_args: dict[str, Any],
        ctx: RunContext[Any],
        tool: ToolsetTool[Any],
    ) -> Any:
        # `get_tools()` resolves the server's `execution.taskSupport` and the client's
        # `prefer_tasks` preference into the effective task path for this tool.
        use_task = bool((tool.tool_def.metadata or {}).get('task'))
        resource_uri = app_resource_uri(tool.tool_def)
        if resource_uri is None:
            if self.process_tool_call is not None:
                return await self.process_tool_call(
                    ctx, functools.partial(self.direct_call_tool, use_task=use_task), name, tool_args
                )
            return await self.direct_call_tool(name, tool_args, use_task=use_task)

        # Tools without a UI keep calling `direct_call_tool`, which subclasses and tests may replace. App tools
        # take the same steps, but also keep the raw result of this tool's call: the app needs the full wire
        # `CallToolResult`, including content blocks alongside `structuredContent` and SDK `_meta` keys.
        tool_name = name
        sent: CallToolResult | None = None

        async def call_tool_func(
            name: str, args: dict[str, Any], *, metadata: dict[str, Any] | None = None
        ) -> ToolResult:
            nonlocal sent
            result = await self._call_tool_checked(name, args, metadata=metadata, use_task=use_task)
            if name == tool_name:
                # A copy, as the mapped value shares objects with the result and a hook may edit it in place.
                sent = copy.deepcopy(result)
            return _map_mcp_call_tool_result(result)

        model_args = _app_tool_input(ctx, tool_args)
        if self.process_tool_call is not None:
            return_value = await self.process_tool_call(ctx, call_tool_func, name, tool_args)
        else:
            return_value = await call_tool_func(name, tool_args)

        # Mapping the kept result again gives what the model would have got, so a `process_tool_call` hook that
        # changed the result keeps the raw one from reaching the app.
        if sent is None or return_value != _map_mcp_call_tool_result(sent):
            return return_value
        app = MCPAppToolResult(
            resource_uri=resource_uri,
            tool_input=model_args,
            result=_call_tool_result_to_wire(sent),
            # Only an `id` chosen for the server identifies it to the app, as before ids were derived.
            toolset_id=self._explicit_id,
        )
        if isinstance(return_value, messages.ToolReturn):
            base = dict(return_value.metadata) if isinstance(return_value.metadata, Mapping) else {}
            return replace(return_value, metadata={**base, MCP_APP_METADATA_KEY: app})
        return messages.ToolReturn(return_value=return_value, metadata={MCP_APP_METADATA_KEY: app})

    async def list_prompts(self) -> list[Prompt]:
        """Retrieve the prompts currently exposed by the server.

        When [`cache_prompts`][pydantic_ai.mcp.MCPToolset.cache_prompts] is enabled (default),
        results are cached and invalidated by `notifications/prompts/list_changed` or the
        toolset's last `__aexit__`.

        Returns an empty list if the server does not advertise the `prompts` capability.

        Raises:
            MCPError: If the server returns an error.
        """
        if self.cache_prompts and self._cached_prompts is not None:
            return list(self._cached_prompts)
        async with self._connected():
            if not self.capabilities.prompts:
                return []
            generation = self._prompts_cache_generation
            try:
                with self._request():
                    mcp_prompts = await self.client.list_prompts()
            except McpError as e:
                raise MCPError.from_mcp_sdk(e) from e
            prompts = [Prompt.from_mcp_sdk(p) for p in mcp_prompts]
            # A `list_changed` notification that arrived while the request was in flight makes this list stale.
            if self.cache_prompts and generation == self._prompts_cache_generation:
                self._cached_prompts = prompts
            return list(prompts)

    async def get_prompt(self, name: str, arguments: dict[str, str] | None = None) -> PromptResult:
        """Retrieve a specific prompt from the server, optionally parameterized.

        Args:
            name: The name of the prompt to retrieve.
            arguments: Arguments to parameterize the prompt, if applicable.

        Raises:
            MCPError: If the server doesn't advertise the `prompts` capability, or if it returns
                an error response.
        """
        async with self._connected():
            if not self.capabilities.prompts:
                raise MCPError(
                    message=f'Server does not advertise the `prompts` capability; cannot get prompt {name!r}.',
                    code=-32601,
                )
            try:
                with self._request():
                    result = await self.client.get_prompt(name, arguments)
            except McpError as e:
                raise MCPError.from_mcp_sdk(e) from e
            return PromptResult(
                description=result.description,
                metadata=result.meta,
                messages=[
                    PromptMessage(role=msg.role, content=_map_mcp_prompt_part(msg.content)) for msg in result.messages
                ],
            )

    async def list_resources(self) -> list[Resource]:
        """Retrieve the resources currently exposed by the server.

        When [`cache_resources`][pydantic_ai.mcp.MCPToolset.cache_resources] is enabled (default),
        results are cached and invalidated by `notifications/resources/list_changed` or the
        toolset's last `__aexit__`.

        Returns an empty list if the server does not advertise the `resources` capability.

        Raises:
            MCPError: If the server returns an error.
        """
        if self.cache_resources and self._cached_resources is not None:
            return list(self._cached_resources)
        async with self._connected():
            if not self.capabilities.resources:
                return []
            generation = self._resources_cache_generation
            try:
                with self._request():
                    mcp_resources = await self.client.list_resources()
            except McpError as e:
                raise MCPError.from_mcp_sdk(e) from e
            resources = [Resource.from_mcp_sdk(r) for r in mcp_resources]
            # A `list_changed` notification that arrived while the request was in flight makes this list stale.
            if self.cache_resources and generation == self._resources_cache_generation:
                self._cached_resources = resources
            return list(resources)

    async def list_resource_templates(self) -> list[ResourceTemplate]:
        """Retrieve the resource templates currently exposed by the server.

        Returns an empty list if the server does not advertise the `resources` capability.

        Raises:
            MCPError: If the server returns an error.
        """
        async with self._connected():
            if not self.capabilities.resources:
                return []
            try:
                with self._request():
                    mcp_templates = await self.client.list_resource_templates()
            except McpError as e:
                raise MCPError.from_mcp_sdk(e) from e
        return [ResourceTemplate.from_mcp_sdk(t) for t in mcp_templates]

    @overload
    async def read_resource(self, uri: str) -> str | messages.BinaryContent | list[str | messages.BinaryContent]: ...

    @overload
    async def read_resource(
        self, uri: Resource
    ) -> str | messages.BinaryContent | list[str | messages.BinaryContent]: ...

    async def read_resource(
        self, uri: str | Resource
    ) -> str | messages.BinaryContent | list[str | messages.BinaryContent]:
        """Read the contents of a specific resource by URI.

        Args:
            uri: The URI of the resource to read, or a [`Resource`][pydantic_ai.mcp.Resource] object.

        Returns:
            The resource contents — a single value if the resource has one content item, or a list
            otherwise. Text content is returned as `str`, binary content as
            [`BinaryContent`][pydantic_ai.messages.BinaryContent].

        Raises:
            MCPError: If the server returns an error.
        """
        resource_uri = uri if isinstance(uri, str) else uri.uri
        async with self._connected():
            try:
                with self._request():
                    contents = await self.client.read_resource(AnyUrl(resource_uri))
            except McpError as e:
                raise MCPError.from_mcp_sdk(e) from e

        return (
            _resource_content_to_pai(contents[0])
            if len(contents) == 1
            else [_resource_content_to_pai(c) for c in contents]
        )

    async def call_tool_for_app(self, name: str, arguments: dict[str, Any] | None = None) -> dict[str, Any]:
        """Call a tool for an [MCP App](https://modelcontextprotocol.io/extensions/apps/overview) page.

        An MCP Apps page runs in the browser and can't reach the server, so the host relays its `tools/call`
        requests. Call this from the endpoint your frontend forwards them to, and send the result back to the
        page as is.

        Only tools on this server that are visible to apps can be called: `_meta.ui.visibility` includes `"app"`,
        or is omitted. `isError` results are returned rather than raised, and
        [`process_tool_call`][pydantic_ai.mcp.MCPToolset.process_tool_call] doesn't apply.

        Args:
            name: The name of the tool the page called.
            arguments: The arguments the page passed.

        Returns:
            The MCP `CallToolResult` in wire format (camelCase keys): `content`, `structuredContent` and `_meta`
            when the server sent them, and `isError`.

        Raises:
            MCPError: If `arguments` isn't an object or the tool isn't available to apps (code `INVALID_PARAMS`), or
                the server returns a protocol error.
        """
        # The arguments come from the page's JSON, so their type is checked here rather than trusted.
        if arguments is None:
            arguments = {}
        elif not _utils.is_str_dict(arguments):
            raise MCPError(message='Tool arguments must be an object', code=mcp_types.INVALID_PARAMS)
        async with self._connected():
            try:
                tool = next((t for t in await self.list_tools() if t.name == name), None)
                if tool is None or not _is_visible_to(tool, 'app'):
                    raise MCPError(message=f'Tool {name!r} is not available to apps', code=mcp_types.INVALID_PARAMS)
                with self._request():
                    result = await self.client.call_tool(name=name, arguments=arguments, raise_on_error=False)
            except McpError as e:
                raise MCPError.from_mcp_sdk(e) from e
        return _call_tool_result_to_wire(result)

    async def read_resource_for_app(self, uri: str) -> dict[str, Any]:
        """Read a resource for an [MCP App](https://modelcontextprotocol.io/extensions/apps/overview) page.

        Unlike [`read_resource`][pydantic_ai.mcp.MCPToolset.read_resource], this keeps each item's MIME type and
        `_meta`, where `_meta.ui` holds the Content Security Policy and permissions for the page's iframe. Use it to
        load the page itself, and to answer the page's own `resources/read` requests: send the result back as is.
        MCP Apps has no visibility setting for resources, so any resource on the server can be read; check `uri`
        first if a page should only reach some.

        Args:
            uri: The URI of the resource.

        Returns:
            The MCP `ReadResourceResult` in wire format (camelCase keys), with its `contents`.

        Raises:
            MCPError: If the server returns an error.
        """
        async with self._connected():
            try:
                with self._request():
                    result = await self.client.read_resource_mcp(uri)
            except McpError as e:
                raise MCPError.from_mcp_sdk(e) from e
        return result.model_dump(mode='json', by_alias=True, exclude_none=True)

    def __repr__(self) -> str:
        repr_args = [f'client={self.client!r}']
        if self._id is not None:
            repr_args.append(f'id={self._id!r}')
        return f'{self.__class__.__name__}({", ".join(repr_args)})'

    def __eq__(self, value: object, /) -> bool:
        # A chosen `id` behaves differently from the same one derived from the URL (durable execution, tool
        # definitions' `toolset_id`), so the two toolsets aren't interchangeable.
        return (
            isinstance(value, MCPToolset)
            and self._id == value._id
            and self._id_explicit == value._id_explicit
            and self.client is value.client
        )

    def __hash__(self) -> int:
        return hash((self._id, self._id_explicit, id(self.client)))


async def _hold_client(client: FastMCPClient[Any], exit_stack: AsyncExitStack) -> None:
    """Enter `client` in a task of its own, which exits it when `exit_stack` closes.

    From FastMCP 4.1.4 on, a client credits each entry to the task that made it, and ignores the exit of a task whose
    latest entry was on an earlier session. The run that closes a shared toolset needn't be the one that opened it, so
    a session entered and exited in the runs' own long-lived tasks could stay open for good. The holder is released, not
    cancelled, so the client exits normally in it and a failing exit reaches the closer as the holder's result.
    """
    opened: asyncio.Future[None] = asyncio.get_running_loop().create_future()
    release = anyio.Event()

    async def hold() -> None:
        async with client:
            opened.set_result(None)
            await release.wait()

    holder = asyncio.create_task(hold(), name='mcp-client-holder')
    cancellation: asyncio.CancelledError | None = None
    try:
        await asyncio.wait((holder, opened), return_when=asyncio.FIRST_COMPLETED)
    except asyncio.CancelledError as e:
        cancellation = e
    if cancellation is not None:
        holder.cancel()
        while not holder.done():
            # A cancelled anyio scope re-cancels this task at every wait, so wait shielded once in one. Until then a
            # later anyio cancellation arrives here and is passed on like a native one.
            with anyio.CancelScope(shield=_utils.in_cancelled_anyio_scope()):
                try:
                    await asyncio.wait((holder,))
                except asyncio.CancelledError as e:
                    holder.cancel(e.args[0] if e.args else None)
        # Read the holder's outcome outside the except block: until it's read, a cancelled task keeps its
        # CancelledError, whose traceback holds hold()'s frame and, through it, the client.
        with suppress(asyncio.CancelledError):
            holder.exception()
        try:
            raise cancellation
        finally:
            del cancellation, holder
    if holder.done():
        holder.result()

    async def close() -> None:
        if holder.get_loop() is not asyncio.get_running_loop():
            # The holder's event loop may never run again, so waiting for the holder could hang.
            await client.__aexit__(None, None, None)  # pyright: ignore[reportUnknownMemberType]
            return
        release.set()
        await asyncio.wait((holder,))
        # An event loop that shuts down with the toolset still entered cancels the holder, which closes the session.
        with suppress(asyncio.CancelledError):
            holder.result()

    exit_stack.push_async_callback(close)


def _validated_kept_tools(
    tools: Sequence[mcp_types.Tool] | None, *, include_instructions: bool
) -> list[mcp_types.Tool] | None:
    """A copy of the kept tool list, refusing one alongside `include_instructions`, which reads them as the session opens."""
    if tools is None:
        return None
    if include_instructions:
        raise ValueError(
            "`tools` and `include_instructions` are mutually exclusive: the server's instructions are only "
            'read when the toolset connects, which `tools` defers until the first tool call.'
        )
    return list(tools)


def _host_derived_id(client: object) -> str | None:
    """The `id` an `MCPToolset` without one takes from its server URL's hostname, or `None` without a URL."""
    url = getattr(getattr(client, 'transport', None), 'url', None)
    return _utils.host_derived_id(url) if isinstance(url, str) else None


def _build_message_handler(toolset: MCPToolset[Any], user_handler: MessageHandlerT | None) -> MessageHandlerT:
    """Wrap a user message handler so we invalidate `MCPToolset` caches on `list_changed` notifications.

    The toolset's own cache invalidation runs first, then the user-supplied handler (if any).
    """
    # Hold the toolset weakly. FastMCP's stdio connection task keeps this handler alive while the
    # server runs, so a strong reference would keep the toolset, its client and its transport alive
    # too, and the transport's finalizer, which stops the server, would never run.
    toolset_ref = weakref.ref(toolset)

    async def handler(message: Any) -> None:
        current_toolset = toolset_ref()
        if current_toolset is not None:
            notification = getattr(message, 'root', message)
            if isinstance(notification, mcp_types.ToolListChangedNotification):
                current_toolset._invalidate_tools_cache()  # pyright: ignore[reportPrivateUsage]
            elif isinstance(notification, mcp_types.ResourceListChangedNotification):
                current_toolset._invalidate_resources_cache()  # pyright: ignore[reportPrivateUsage]
            elif isinstance(notification, mcp_types.PromptListChangedNotification):
                current_toolset._invalidate_prompts_cache()  # pyright: ignore[reportPrivateUsage]
        if user_handler is not None:
            await user_handler(message)

    return handler


def _tool_error_result_message(name: str, result: CallToolResult) -> str:
    """The message a tool result the server flagged as an error is raised with."""
    if result.structured_content is None and not result.content:
        return f'Tool {name!r} returned an error'
    indexed_assistant, _ = _partition_mcp_content(result.content)
    assistant_parts = [part for _, part in indexed_assistant]
    mapped_error = _select_mcp_return_value(result, assistant_parts, prefer_structured=True)
    message = messages.ToolReturnPart(tool_name=name, content=mapped_error).model_response_str(wrap_if_error=False)
    if not message:
        message = f'Tool {name!r} returned an error'
    return message


def _reject_options_for_prebuilt_client(
    forwarded_values: Mapping[str, object], *, init_timeout: float | None, read_timeout: float | None
) -> None:
    """Refuse `MCPToolset` options that would only configure a default Client, alongside a pre-built one."""
    conflicts = [name for name, value in forwarded_values.items() if value is not None]
    # `init_timeout`/`read_timeout` use `_UNSET` as their default so we can detect "passed
    # explicitly" vs "default" without coupling to the literal default values.
    if init_timeout is not _UNSET:
        conflicts.append('init_timeout')
    if read_timeout is not _UNSET:
        conflicts.append('read_timeout')
    if conflicts:
        names = ', '.join(repr(n) for n in conflicts)
        raise ValueError(
            f'Cannot pass {names} alongside a pre-built `fastmcp.Client` — configure these on the Client itself instead.'
        )


def _is_url(client: MCPToolsetClient) -> bool:
    return isinstance(client, AnyUrl) or (isinstance(client, str) and client.startswith(('http://', 'https://')))


def _build_transport(
    client: MCPToolsetClient,
    *,
    headers: dict[str, str] | None,
    http_client: AsyncHTTPClient | None,
    auth: HTTPAuth | Literal['oauth'] | str | None,
    verify: ssl.SSLContext | bool | str | None,
    read_timeout: float | None,
) -> MCPToolsetClient:
    """Build a FastMCP transport from a flexible input.

    For URL-shaped inputs combined with HTTP-specific kwargs, we construct the transport explicitly
    so the kwargs take effect (FastMCP's `Client(url, ...)` doesn't forward HTTP kwargs to its
    auto-inferred transport). For everything else, we pass the input through and let FastMCP's
    `Client` infer the transport.
    """
    needs_explicit_http = headers is not None or http_client is not None or auth is not None or verify is not None
    if needs_explicit_http and not _is_url(client):
        raise ValueError(
            '`headers`, `http_client`, `auth`, and `verify` only apply to HTTP transports built '
            'from a URL string. Pass them on your transport / `fastmcp.Client` directly instead.'
        )
    if not needs_explicit_http:
        return client
    url = str(client)
    # FastMCP's HTTP transports accept `httpx_client_factory`; adapt `http_client` to that shape.
    factory = _make_httpx_client_factory(http_client) if http_client is not None else None
    # This is the boundary where the two-family union meets a transport annotated against the one
    # family its own generation is built on, and it's where the values stop being ours: pyright only
    # ever sees one generation installed, so it can't check a pass-through the other generation's
    # user will make. Casting only the two HTTPX-typed arguments keeps `headers` and `verify`,
    # which mean the same thing to both, checked as before.
    transport_auth = cast('Any', auth)
    transport_factory = cast('Any', factory)
    if infer_transport_type_from_url(url) == 'sse':
        return SSETransport(
            url=url,
            headers=headers,
            auth=transport_auth,
            verify=verify,
            # SSE keeps its own read timeout for the long-lived event stream.
            sse_read_timeout=read_timeout if read_timeout is not None else 5 * 60,
            httpx_client_factory=transport_factory,
        )
    # `sse_read_timeout` is deprecated on StreamableHttpTransport; the read timeout for the
    # long-lived session is configured via the FastMCP `Client(timeout=...)` instead.
    return StreamableHttpTransport(
        url=url,
        headers=headers,
        auth=transport_auth,
        verify=verify,
        httpx_client_factory=transport_factory,
    )


def _make_httpx_client_factory(
    http_client: AsyncHTTPClient,
) -> Callable[..., _BorrowedHTTPClient]:
    """Return an `httpx_client_factory` that borrows the user-supplied `http_client`."""

    def factory(
        headers: dict[str, str] | None = None,
        timeout: HTTPTimeout | None = None,
        auth: HTTPAuth | None = None,
        # FastMCP's StreamableHttpTransport calls the factory with `follow_redirects`,
        # which the mcp SDK's `McpHttpClientFactory` protocol doesn't declare.
        follow_redirects: bool = True,
    ) -> _BorrowedHTTPClient:
        # The user's client configuration remains authoritative for headers, timeouts, and redirects.
        return _BorrowedHTTPClient(http_client, auth)

    return factory


class _BorrowedHTTPClient:
    """A non-closing proxy for a user-owned HTTP client."""

    # HTTP request methods that accept an `auth=` keyword argument.
    _AUTH_METHODS = frozenset({'stream', 'request', 'send', 'get', 'post', 'put', 'patch', 'delete', 'head', 'options'})

    def __init__(self, client: AsyncHTTPClient, auth: HTTPAuth | None) -> None:
        self._client = client
        self._auth = auth

    async def __aenter__(self) -> Self:
        return self

    async def __aexit__(self, *args: Any) -> None:
        pass

    async def aclose(self) -> None:
        pass

    def __getattr__(self, name: str) -> Any:
        attr = getattr(self._client, name)
        if self._auth is not None and name in self._AUTH_METHODS:
            return functools.partial(attr, auth=self._auth)
        return attr


def _build_sampling_handler(toolset: MCPToolset[Any], sampling_model: models.Model) -> SamplingHandler[Any, Any]:
    """Build a FastMCP-shaped sampling handler that delegates to a Pydantic AI model."""
    # Held weakly, like the message handler: a kept-alive stdio connection task keeps this handler alive.
    toolset_ref = weakref.ref(toolset)

    async def handler(
        sampling_messages: list[mcp_types.SamplingMessage],
        params: mcp_types.CreateMessageRequestParams,
        ctx: Any,
    ) -> mcp_types.CreateMessageResult:
        model_settings = ModelSettings(max_tokens=mcp_field(params, 'max_tokens', int))
        if (temperature := params.temperature) is not None:  # pragma: no branch
            model_settings['temperature'] = temperature
        stop_sequences = mcp_validated_field(params, 'stop_sequences', _STOP_SEQUENCES_ADAPTER)
        if stop_sequences is not None:  # pragma: no branch
            model_settings['stop_sequences'] = stop_sequences

        run_context, pai_messages = _sampling_request(toolset_ref(), params)
        # The server picks how many requests to make and their `max_tokens`, so each one is checked against the run's
        # limits and counted in its usage, like the run's own model requests.
        with _reserved_sampling_request(run_context) as reservation:
            # The server chose these `stop_sequences`, not the user, so a sampling model that ignores them doesn't warn.
            with (
                set_current_run_context(run_context),
                suppress_unsupported_setting_warnings(['stop_sequences'] if stop_sequences is not None else []),
            ):
                model_response = await model_request(sampling_model, pai_messages, model_settings=model_settings)
            if run_context is not None and reservation is not None:
                _record_sampling_request(run_context, model_response, reservation)
        return mcp_types.CreateMessageResult(
            role='assistant',
            content=_mcp.map_from_model_response(model_response),
            model=sampling_model.model_name,
        )

    return handler


def _sampling_request(
    toolset: MCPToolset[Any] | None, params: mcp_types.CreateMessageRequestParams
) -> tuple[RunContext[object] | None, list[messages.ModelMessage]]:
    """The run a sampling request from `toolset`'s server is served in, and the messages to send the sampling model.

    A kept-alive stdio connection task calls the handler without a run, so the model request runs in the run making
    requests on the session, or the one that opened it (see `_sampling_run_context`), as it runs in the calling run on
    every other connection: `ConcurrencyLimitedModel` reads it to refuse the agent's own limiter, whose slot that run
    holds. The server wrote the system prompt, so it gets no more authority than the capability that connects to it.
    """
    run_context = get_current_run_context()
    ambiguous = False
    if run_context is None and toolset is not None:
        run_context, ambiguous = toolset._sampling_run_context()  # pyright: ignore[reportPrivateUsage]
    # Refused only where the request couldn't be attributed to the run that sent it and a capability below
    # `'operator'` connects to the server, so no authority can be found to hold the server's system prompt to:
    # outside any run, in a durable execution activity whose run context has no `tool_manager`, or in a run that
    # doesn't connect this toolset, where there's no capability to hold it to, and on a kept-alive connection where
    # the fallback above picked the run that opened the session amid several callers, where even that run's lowered
    # owner may not be the sender's — unless that owner is already at the lowest authority any capability on this
    # toolset has, in which case holding it there is safe whoever sent it. A request attributed to its own run, even
    # one connecting only at `'operator'`, is served as before, and one without a system prompt has nothing to hold:
    # its messages go out as the server wrote them either way. FastMCP sends the error to the server.
    connected = False
    owner: tuple[str, messages.Authority] | None = None
    if run_context is not None and toolset is not None:
        connected, owner = toolset._sampling_owner(run_context)  # pyright: ignore[reportPrivateUsage]
    if refusal := _sampling_refusal(toolset, params, run_context, ambiguous, connected, owner):
        raise exceptions.UserError(refusal)
    pai_messages = _mcp.map_from_mcp_params(params)
    if owner is not None:
        pai_messages = _held_system_prompts(pai_messages, *owner)
    return run_context, pai_messages


def _sampling_refusal(
    toolset: MCPToolset[Any] | None,
    params: mcp_types.CreateMessageRequestParams,
    run_context: RunContext[object] | None,
    ambiguous: bool,
    connected: bool,
    owner: tuple[str, messages.Authority] | None,
) -> str | None:
    """The refusal for a sampling request that can't be attributed to its run, with the remedy for its case, or `None` to serve it."""
    if toolset is None or not mcp_optional_field(params, 'system_prompt', str):
        return None
    if (authority := toolset._lowest_owner_authority) is None:  # pyright: ignore[reportPrivateUsage]
        return None
    # Attributed to its own run, or picked by the fallback from a run already held at the lowest authority any
    # capability on this toolset has: holding it there is safe whoever sent it, so it's served.
    if connected and (not ambiguous or (owner is not None and owner[1] == authority)):
        return None
    kept_alive = ambiguous and run_context is not None
    where = (
        "it arrived on a kept-alive connection where the run that sent it couldn't be told apart from the run "
        'that opened it'
        if kept_alive
        else "it arrived outside any agent run, or in a durable execution activity, which the run's toolsets aren't "
        'attached to'
        if run_context is None or run_context.tool_manager is None
        else "it arrived in an agent run whose toolsets don't include it, such as another agent's"
    )
    remedy = (
        'Give each concurrent run, and any code outside a run, its own stdio `MCPToolset`, or connect over '
        "Streamable HTTP, or keep the capability at `'operator'` if you trust the server."
        if kept_alive
        else "Call the server's tools from an agent run that connects to it, without durable execution or under "
        "DBOS or Prefect, and don't open its connection outside one, as `async with agent:` does, or keep the "
        "capability at `'operator'` if you trust the server."
    )
    return (
        f'{toolset.label} refused a sampling request from its server: {where}, and a capability with '
        f"{authority!r} authority connects to the server, so its system prompt can't be held to that authority. "
        f'{remedy}'
    )


def _held_system_prompts(
    pai_messages: list[messages.ModelMessage], capability_id: str, authority: messages.Authority
) -> list[messages.ModelMessage]:
    """`pai_messages` with each system prompt held to `authority`, as `ctx.enqueue` holds one from the capability.

    Below `'operator'`, the server's system prompt reaches the sampling model as framed data whose note names the
    capability, never in the application's voice.
    """
    return [
        replace(
            message,
            parts=[
                held_part(part, capability_id, authority) if isinstance(part, messages.SystemPromptPart) else part
                for part in message.parts
            ],
        )
        if isinstance(message, messages.ModelRequest)
        else message
        for message in pai_messages
    ]


@contextmanager
def _reserved_sampling_request(run_context: RunContext[object] | None) -> Generator[RequestReservation | None]:
    """Check a sampling request against the run's limits and reserve it until it's counted, or the block ends.

    Each request is checked and counted in the usage of the run it's served in, like the run's own model requests, so
    the requests a server asks for at once, or while the run's own request is in flight, can't all pass the check.
    """
    if run_context is None:
        yield None
        return
    reservation = RequestReservation(run_context.usage)
    try:
        if (usage_limits := run_context.usage_limits) is not None:
            reservation.reserve(usage_limits)
            # A server that catches the error a crossed limit raises can ask again, which the run's own requests can't.
            usage_limits.check_tokens(run_context.usage)
        yield reservation
    finally:
        reservation.release()


def _record_sampling_request(
    run_context: RunContext[object], response: messages.ModelResponse, reservation: RequestReservation
) -> None:
    """Count a sampling request in the usage of the run it was served in, then check the run's token and cost limits.

    A kept-alive stdio connection serves it outside any run's span (see `MCPToolset._enter_client`), so the run's
    usage counts it and the run's span leaves it out.
    """
    _usage_attribution.record_request(run_context.usage)
    # With no `await` since the count, so no other run sees the request both reserved and counted.
    reservation.release()
    fill_response_cost(response)
    _usage_attribution.record_usage(run_context.usage, response.usage)
    if (usage_limits := run_context.usage_limits) is not None:
        usage_limits.check_tokens(run_context.usage)
        # The run warns about a missing cost once it ends, when every response that may carry one is in.
        usage_limits.check_cost(run_context.usage, warn_if_cost_unavailable=False)
        usage_limits.check_per_request_input_tokens(context_input_tokens(response))


def _raise_mcp_tool_error(
    message: str,
    behavior: Literal['retry', 'error', 'failed'],
    *,
    cause: BaseException | None = None,
) -> NoReturn:
    if behavior == 'retry':
        raise exceptions.ModelRetry(message=message) from cause
    elif behavior == 'failed':
        raise exceptions.ToolFailed(message=message) from cause
    elif behavior == 'error':  # pragma: no cover
        # FastMCP normally raises before returning when `raise_on_error=True`.
        raise ToolError(message) from cause
    else:
        assert_never(behavior)


def _app_tool_input(ctx: RunContext[Any], tool_args: dict[str, Any]) -> dict[str, Any]:
    # Only the arguments that reach the tool as the model sent them. A copy, as the history owns the originals.
    return {
        key: copy.deepcopy(value)
        for key, value in ctx._model_call_args.items()  # pyright: ignore[reportPrivateUsage]
        if key in tool_args and tool_args[key] == value
    }


def _is_visible_to(tool: mcp_types.Tool, audience: Literal['model', 'app']) -> bool:
    """Whether `audience` can see `tool`, per MCP Apps (SEP-1865).

    A server lists who can see a tool in `_meta.ui.visibility`, such as `["app"]` for a tool only its page calls.
    A tool without that list is visible to both the model and the app.
    """
    match tool.meta:
        case {'ui': {'visibility': visibility}} if isinstance(visibility, list):
            return audience in visibility
        case _:
            return True


def _call_tool_result_to_wire(result: CallToolResult) -> dict[str, Any]:
    """Rebuild the MCP wire form of a `CallToolResult`, which MCP Apps hand to the app as is."""
    wire: dict[str, Any] = {
        'content': [block.model_dump(mode='json', by_alias=True, exclude_none=True) for block in result.content]
    }
    if result.structured_content is not None:
        wire['structuredContent'] = result.structured_content
    if result.meta is not None:
        wire['_meta'] = result.meta
    wire['isError'] = result.is_error
    return wire


def _is_ignored_result_meta_key(key: str) -> bool:
    """Whether an MCP `_meta` key (on a result, content block or embedded resource) is protocol- or SDK-internal rather than application metadata.

    Per the [MCP specification](https://modelcontextprotocol.io/specification/2025-11-25/basic/index#meta),
    `_meta` prefixes whose second dot-separated label is `'modelcontextprotocol'` or `'mcp'` (such as
    `'io.modelcontextprotocol/serverInfo'` or `'io.modelcontextprotocol/related-task'`) are reserved for the
    protocol. `'fastmcp'` is the FastMCP SDK's internal result-wrapping namespace.
    """
    if key == 'fastmcp':
        return True
    prefix, sep, _ = key.partition('/')
    if not sep:
        return False
    labels = prefix.split('.')
    return len(labels) >= 2 and labels[1] in {'modelcontextprotocol', 'mcp'}


def _application_meta(meta: Mapping[str, Any] | None) -> dict[str, Any] | None:
    """`meta` without protocol-reserved or FastMCP-internal keys, or `None` when nothing application-level remains."""
    if not meta:
        return None
    return {key: value for key, value in meta.items() if not _is_ignored_result_meta_key(key)} or None


def _without_ignored_meta_keys(container: dict[str, Any]) -> dict[str, Any]:
    """`container` with ignored keys removed from its `_meta`, dropping `_meta` when nothing application-level remains."""
    meta = container.get('_meta')
    if not _utils.is_str_dict(meta):
        return container
    cleaned = _application_meta(meta)
    if cleaned is not None:
        return {**container, '_meta': cleaned}
    return {key: value for key, value in container.items() if key != '_meta'}


def _clean_user_block_wire(block: dict[str, Any]) -> dict[str, Any]:
    """A user-only block in wire form with ignored `_meta` keys removed (including its resource's)."""
    cleaned = _without_ignored_meta_keys(block)
    resource = cleaned.get('resource')
    if _utils.is_str_dict(resource):
        cleaned = {**cleaned, 'resource': _without_ignored_meta_keys(resource)}
    return cleaned


def _build_mcp_content_meta_wire(
    index: int, assistant_index: int, part: mcp_types.ContentBlock
) -> MCPContentMetaWire | None:
    """Build a per-block application `_meta` wire entry for an assistant-visible MCP block, if it carries any."""
    meta = _application_meta(part.meta)
    resource_meta = _application_meta(part.resource.meta) if isinstance(part, mcp_types.EmbeddedResource) else None
    if meta is None and resource_meta is None:
        return None
    entry: MCPContentMetaWire = {'index': index, 'assistant_index': assistant_index, 'type': part.type}
    if meta is not None:
        entry['meta'] = meta
    if resource_meta is not None:
        entry['resource_meta'] = resource_meta
    if isinstance(part, mcp_types.EmbeddedResource):
        entry['uri'] = str(part.resource.uri)
    elif isinstance(part, mcp_types.ResourceLink):
        entry['uri'] = str(part.uri)
    return entry


def _map_mcp_user_block(index: int, part: mcp_types.ContentBlock) -> MCPUserContent:
    """Map a validated user-only MCP `ContentBlock` into a typed `MCPUserContent`."""
    annotations = ResourceAnnotations.from_mcp_sdk(part.annotations) if part.annotations else None
    content: str | messages.BinaryContent | ResourceLink | EmbeddedResource
    if isinstance(part, mcp_types.TextContent):
        content = part.text
    elif isinstance(part, mcp_types.ImageContent):
        content = messages.BinaryContent.narrow_type(
            messages.BinaryContent(data=base64.b64decode(part.data), media_type=mcp_field(part, 'mime_type', str))
        )
    elif isinstance(part, mcp_types.AudioContent):
        content = messages.BinaryContent(data=base64.b64decode(part.data), media_type=mcp_field(part, 'mime_type', str))
    elif isinstance(part, mcp_types.EmbeddedResource):
        content = EmbeddedResource.from_mcp_sdk(part, _resource_content_to_pai(part.resource))
    elif isinstance(part, mcp_types.ResourceLink):
        content = ResourceLink.from_mcp_sdk(part)
    else:
        assert_never(part)
    return MCPUserContent(index=index, content=content, annotations=annotations, meta=part.meta or None)


def _partition_mcp_content(
    content: Sequence[mcp_types.ContentBlock],
) -> tuple[list[tuple[int, mcp_types.ContentBlock]], list[tuple[int, mcp_types.ContentBlock]]]:
    """Split MCP content blocks by `annotations.audience` into indexed `(assistant_parts, user_parts)`.

    Blocks with no audience annotation or whose audience includes `'assistant'` go to `assistant_parts`.
    Blocks whose audience excludes `'assistant'` and includes `'user'` go to `user_parts`.
    Blocks with an empty audience list (`[]`) are omitted from both.
    """
    assistant_parts: list[tuple[int, mcp_types.ContentBlock]] = []
    user_parts: list[tuple[int, mcp_types.ContentBlock]] = []
    for index, part in enumerate(content):
        audience = part.annotations.audience if part.annotations is not None else None
        if audience is None or 'assistant' in audience:
            assistant_parts.append((index, part))
        elif 'user' in audience:
            user_parts.append((index, part))
    return assistant_parts, user_parts


def _is_result_wrapper(keys: Collection[object]) -> bool:
    """Whether an object with these keys wraps a return value, which a call result and its schema then both drop."""
    return len(keys) == 1 and 'result' in keys


def _call_return_schema(output_schema: dict[str, Any]) -> dict[str, Any]:
    """The schema of what a call returns, given the tool's `outputSchema`.

    The wrapper stays when the result may carry other keys, which the call side doesn't unwrap, and when dropping
    it would leave a `$ref` pointing into it. A schema without `additionalProperties` counts as allowing no other
    keys, as FastMCP and the MCP SDK publish their wrappers that way.
    """
    properties = output_schema.get('properties')
    if not (
        output_schema.get('type') == 'object'
        and _utils.is_str_dict(properties)
        and _is_result_wrapper(properties)
        and output_schema.get('additionalProperties', False) is False
    ):
        return output_schema
    result = properties['result']
    if not _utils.is_str_dict(result):
        return output_schema

    pending: list[Subschema] = [output_schema]
    while pending:
        node = pending.pop()
        if isinstance(node, dict):
            if isinstance(ref := node.get('$ref'), str) and not ref.startswith(('#/$defs/', '#/definitions/')):
                return output_schema
            pending.extend(iter_subschemas(node))

    definitions = {key: output_schema[key] for key in ('$defs', 'definitions') if key in output_schema}
    return {**result, **definitions}


def _select_mcp_return_value(
    result: CallToolResult,
    assistant_parts: Sequence[mcp_types.ContentBlock],
    *,
    prefer_structured: bool = False,
) -> Any:
    """Pick the model-visible return value from a `CallToolResult` and its assistant-visible parts."""
    # Prefer structured content if all assistant-visible parts are text (per the docs they contain the
    # JSON-encoded structured content for backward compatibility). When every content block was excluded
    # by `annotations.audience`, `all(...)` holds vacuously and explicit `structured_content` still serves
    # as the machine-readable return value (per MCP spec, `structuredContent` has no annotations).
    # See https://github.com/modelcontextprotocol/python-sdk#structured-output
    structured = result.structured_content
    if structured is not None and (
        prefer_structured or all(isinstance(part, mcp_types.TextContent) for part in assistant_parts)
    ):
        # The MCP SDK wraps primitives and generic types like list in a `result` key, but we want
        # the raw value returned by the tool function.
        if isinstance(structured, dict) and _is_result_wrapper(structured):
            return structured['result']
        return structured

    return _map_mcp_tool_results(assistant_parts)


def _map_mcp_call_tool_result(result: CallToolResult) -> ToolResult:
    """Map an MCP `CallToolResult` to a Pydantic AI tool return, preserving `_meta` and `audience`."""
    indexed_assistant, indexed_user = _partition_mcp_content(result.content)
    assistant_parts = [part for _, part in indexed_assistant]
    return_value = _select_mcp_return_value(result, assistant_parts)

    wire: MCPResultMetadataWire = {}
    if (cleaned := _application_meta(result.meta)) is not None:
        wire['meta'] = cleaned

    content_meta = [
        entry
        for assistant_index, (index, part) in enumerate(indexed_assistant)
        if (entry := _build_mcp_content_meta_wire(index, assistant_index, part)) is not None
    ]
    if content_meta:
        wire['content_meta'] = content_meta

    if indexed_user:
        wire['user_content'] = [
            # A Python-mode dump, as a JSON-mode one raises on values nested past pydantic-core's serialization limit.
            MCPUserBlockWire(
                index=index, block=_clean_user_block_wire(part.model_dump(by_alias=True, exclude_none=True))
            )
            for index, part in indexed_user
        ]

    if not wire:
        return return_value
    try:
        # The server controls how deep `_meta` and, on MCP SDK v1, a block's extra fields nest. pydantic-core
        # refuses to serialize `Any` values nested past a limit that depends on the platform (255, 99 on Windows
        # and PyPy, 49 on WebAssembly), and its JSON parser stops at 200 levels. Stored as one string, the
        # record adds no nesting to `ToolReturnPart.metadata`, so no depth the server picks can keep message
        # history from being saved or loaded.
        encoded = json.dumps(wire, default=pydantic_core.to_jsonable_python)
    except (RecursionError, ValueError):
        # Nested past what this interpreter can encode, or an int past the int-to-str digit limit
        # (`PydanticSerializationError`, a `ValueError`, lands here too): as without the record, the
        # model-visible value is all that is kept.
        return return_value
    return messages.ToolReturn(return_value=return_value, metadata={MCP_RESULT_METADATA_KEY: encoded})


def _map_tool_annotations(mcp_annotations: mcp_types.ToolAnnotations | None) -> ToolAnnotations | None:
    """Map an MCP tool's `ToolAnnotations` to Pydantic AI's [`ToolAnnotations`][pydantic_ai.tools.ToolAnnotations] behavior hints.

    Returns `None` when the server declared no annotations, so unannotated tools keep the all-`None` default.
    The MCP `title` hint is intentionally not carried here (it's not a behavior hint).
    """
    if mcp_annotations is None:
        return None
    return ToolAnnotations(
        read_only=mcp_optional_field(mcp_annotations, 'read_only_hint', bool),
        destructive=mcp_optional_field(mcp_annotations, 'destructive_hint', bool),
        idempotent=mcp_optional_field(mcp_annotations, 'idempotent_hint', bool),
        open_world=mcp_optional_field(mcp_annotations, 'open_world_hint', bool),
    )


def _map_mcp_tool_results(
    parts: Sequence[mcp_types.ContentBlock],
) -> (
    str
    | messages.BinaryContent
    | dict[str, Any]
    | list[Any]
    | list[str | messages.BinaryContent | dict[str, Any] | list[Any]]
):
    mapped = [_map_mcp_tool_result(part) for part in parts]
    return mapped[0] if len(mapped) == 1 else mapped


def _map_mcp_tool_result(
    part: mcp_types.ContentBlock,
) -> str | messages.BinaryContent | dict[str, Any] | list[Any]:
    # Tool results don't preserve MCP annotations/`_meta` onto `BinaryContent.vendor_metadata`;
    # only `_map_mcp_prompt_part` does that via `_map_mcp_binary_content`. Per-block `_meta` on
    # tool results is surfaced via `ToolReturn.metadata['mcp_result']` (`get_mcp_tool_result_metadata`) instead.
    if isinstance(part, mcp_types.TextContent):
        text = part.text
        if text.startswith(('[', '{')):
            try:
                return pydantic_core.from_json(text)
            except ValueError:
                pass
        return text
    elif isinstance(part, mcp_types.ImageContent):
        return messages.BinaryImage(
            data=base64.b64decode(part.data),
            media_type=mcp_field(part, 'mime_type', str),
        )
    elif isinstance(part, mcp_types.AudioContent):
        return messages.BinaryContent(
            data=base64.b64decode(part.data),
            media_type=mcp_field(part, 'mime_type', str),
        )
    elif isinstance(part, mcp_types.EmbeddedResource):
        return _resource_content_to_pai(part.resource)
    elif isinstance(part, mcp_types.ResourceLink):
        # Reading the linked resource requires a session reference; fall back to returning the URI.
        # For inline reading, callers can use `MCPToolset.read_resource(part.uri)` directly.
        return str(part.uri)
    else:
        assert_never(part)


def _mcp_part_metadata(
    part: mcp_types.TextContent | mcp_types.ImageContent | mcp_types.AudioContent,
) -> dict[str, Any] | None:
    metadata: dict[str, Any] = {}
    if part.annotations:
        metadata['mcp_annotations'] = ResourceAnnotations.from_mcp_sdk(part.annotations)
    if part.meta:
        metadata['mcp_meta'] = part.meta
    return metadata or None


def _map_mcp_binary_content(part: mcp_types.ImageContent | mcp_types.AudioContent) -> messages.BinaryContent:
    data = base64.b64decode(part.data)
    vendor_metadata = _mcp_part_metadata(part)
    if isinstance(part, mcp_types.ImageContent):
        return messages.BinaryImage(
            data=data,
            media_type=mcp_field(part, 'mime_type', str),
            vendor_metadata=vendor_metadata,
        )
    return messages.BinaryContent(
        data=data,
        media_type=mcp_field(part, 'mime_type', str),
        vendor_metadata=vendor_metadata,
    )


def _map_mcp_prompt_part(part: mcp_types.ContentBlock) -> ContentBlock:
    if isinstance(part, mcp_types.TextContent):
        return messages.TextContent(content=part.text, metadata=_mcp_part_metadata(part))
    elif isinstance(part, (mcp_types.ImageContent, mcp_types.AudioContent)):
        return _map_mcp_binary_content(part)
    elif isinstance(part, mcp_types.EmbeddedResource):
        return EmbeddedResource.from_mcp_sdk(part, _resource_content_to_pai(part.resource))
    elif isinstance(part, mcp_types.ResourceLink):
        return ResourceLink.from_mcp_sdk(part)
    else:
        assert_never(part)


def _resource_content_to_pai(
    resource: mcp_types.TextResourceContents | mcp_types.BlobResourceContents,
) -> str | messages.BinaryContent:
    if isinstance(resource, mcp_types.TextResourceContents):
        return resource.text
    elif isinstance(resource, mcp_types.BlobResourceContents):
        return messages.BinaryContent.narrow_type(
            messages.BinaryContent(
                data=base64.b64decode(resource.blob),
                media_type=mcp_optional_field(resource, 'mime_type', str) or 'application/octet-stream',
            )
        )
    else:
        assert_never(resource)


def _closing_braces(value: str) -> dict[int, int]:
    """Map the index of each `{` in `value` to the index of the `}` that balances it, if one does.

    It pairs them all in one pass, so that expanding a string stays linear in its length.
    """
    closing_braces: dict[int, int] = {}
    open_braces: list[int] = []
    for index, char in enumerate(value):
        if char == '{':
            open_braces.append(index)
        elif char == '}' and open_braces:
            closing_braces[open_braces.pop()] = index
    return closing_braces


def _expand_env_references(value: str) -> str:
    """Replace each `${VAR}` and `${VAR:-default}` reference in `value`; an unclosed one stays as written.

    A default ends at its first `}`. When the variable is set and the default has braces of its own, as in
    `${URL:-http://host/{id}}`, the reference instead ends at the `}` that balances the `{` of its `${`, if one does,
    so that none of the default is left behind. When the variable is unset, what follows that first `}` is read as
    the rest of the string, which keeps a default's own braces in the result.
    """
    closing_braces = _closing_braces(value)
    parts: list[str] = []
    copied = 0
    for match in _ENV_VAR_PATTERN.finditer(value):
        name, separator, default, closing = match.groups()
        # A match before `copied` is a reference inside the skipped default of the previous one.
        if match.start() < copied or not closing:
            continue
        end = match.end()
        if name in os.environ:
            replacement = os.environ[name]
            if separator and '{' in default and (closing_brace := closing_braces.get(match.start() + 1)) is not None:
                end = closing_brace + 1
        elif separator:
            # Use the default if the `:-` syntax was present, even if it's an empty string
            replacement = default
        else:
            raise ValueError(f'Environment variable ${{{name}}} is not defined')
        parts += value[copied : match.start()], replacement
        copied = end
    parts.append(value[copied:])
    return ''.join(parts)


def _expand_env_vars(value: Any) -> Any:
    """Recursively expand environment variables in a JSON structure.

    Environment variables can be referenced using `${VAR_NAME}` syntax,
    or `${VAR_NAME:-default}` syntax to provide a default value if the variable is not set.

    Args:
        value: The value to expand (can be str, dict, list, or other JSON types).

    Returns:
        The value with all environment variables expanded.

    Raises:
        ValueError: If an environment variable is not defined and no default value is provided.
    """
    if isinstance(value, str):
        return _expand_env_references(value)
    elif isinstance(value, dict):
        return {k: _expand_env_vars(v) for k, v in value.items()}  # type: ignore[misc]
    elif isinstance(value, list):
        return [_expand_env_vars(item) for item in value]  # type: ignore[misc]
    else:
        return value


class _MCPServerConfig(TypedDict, total=False):
    """The keys `load_mcp_toolsets` reads from an `mcpServers` entry.

    Unknown keys are ignored rather than rejected, so a configuration file shared with another MCP
    client still loads. They are only ignored, never honoured: `disabled` does not skip a server,
    and `type` does not select the transport — that is inferred from the URL.

    Optional transport values accept explicit JSON `null` for compatibility with existing shared
    MCP configuration files; loading treats those values the same as omission.
    """

    command: str
    args: list[str] | None
    env: dict[str, str] | None
    cwd: str | None
    url: str
    headers: dict[str, str] | None


class _MCPConfig(TypedDict):
    mcpServers: dict[str, _MCPServerConfig]


_MCP_CONFIG_ADAPTER = TypeAdapter(_MCPConfig)


def load_mcp_toolsets(config_path: str | Path) -> list[AbstractToolset[Any]]:
    """Load `MCPToolset`s from a configuration file.

    The configuration file uses the same `mcpServers` JSON shape as Claude Desktop, Claude Code,
    and Cursor. Each server entry produces one [`MCPToolset`][pydantic_ai.mcp.MCPToolset], wrapped
    in a [`PrefixedToolset`][pydantic_ai.toolsets.PrefixedToolset] using the server's name as prefix
    to disambiguate tools across multiple servers. An entry with both `command` and `url` runs `command`
    and ignores `url` and `headers`.

    Environment variables can be referenced in the configuration file using:

    - `${VAR_NAME}` syntax — expands to the value of `VAR_NAME`, raises if not defined
    - `${VAR_NAME:-default}` syntax — expands to `VAR_NAME` if set, otherwise the default

    Args:
        config_path: Path to the JSON configuration file.

    Returns:
        A list of toolsets, one per server in the config file, each prefixed with the server name.

    Raises:
        OSError: If the configuration file does not exist (`FileNotFoundError`), or exists but
            cannot be read — a directory, or a file without read permission.
        ValidationError: If the configuration does not match the `mcpServers` shape above. This is
            a `ValueError` subclass, so catching `ValueError` covers it too.
        ValueError: If the file is not valid JSON, a server entry has neither `command` nor `url`,
            or an environment variable referenced in the configuration is not defined and no
            default is provided.
    """
    config_path = Path(config_path)
    if not config_path.exists():
        raise FileNotFoundError(f'Config file {config_path} not found')

    config_data = pydantic_core.from_json(config_path.read_bytes())
    # Expand before validating, so `${VAR}` references are checked as the values they resolve to.
    config = _MCP_CONFIG_ADAPTER.validate_python(_expand_env_vars(config_data))

    toolsets: list[AbstractToolset[Any]] = []
    for name, server in config['mcpServers'].items():
        if 'command' in server:
            transport = StdioTransport(
                command=server['command'],
                args=list(server.get('args') or []),
                env=server.get('env'),
                cwd=server.get('cwd'),
            )
            toolset = MCPToolset(transport, id=name)
        elif 'url' in server:
            toolset = MCPToolset(server['url'], id=name, headers=server.get('headers'))
        else:
            raise ValueError(f'MCP server config {name!r} must have either `command` or `url`')
        toolsets.append(toolset.prefixed(name))

    return toolsets


_USE_MCP_TOOLSET = (
    'use `MCPToolset`, which picks the transport from its arguments; its timeout and retry defaults differ.'
)

_REMOVED_IN_V2 = {
    'MCPServerStdio': _USE_MCP_TOOLSET,
    'MCPServerSSE': _USE_MCP_TOOLSET,
    'MCPServerStreamableHTTP': _USE_MCP_TOOLSET,
    'MCPServerHTTP': _USE_MCP_TOOLSET,
    'load_mcp_servers': 'use `load_mcp_toolsets`.',
}

# Kept from type checkers, which would otherwise accept any name on this module.
if not TYPE_CHECKING:  # pragma: no branch
    __getattr__ = removed_names_getattr(__name__, _REMOVED_IN_V2)
