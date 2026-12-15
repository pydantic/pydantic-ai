"""Translation between ACP v2 content/capability/presentation models and Pydantic AI types."""

from __future__ import annotations

import base64
import binascii
import difflib
import json
from collections.abc import Iterator, Sequence
from pathlib import PureWindowsPath
from typing import TypeAlias

import acp
from acp import schema as v1_schema
from acp.experimental.v2 import schema as v2_schema
from pydantic import AnyUrl

from pydantic_ai.messages import BinaryContent, ImageUrl, UserContent
from pydantic_ai_harness.experimental.acp._presentation import ToolCallContent
from pydantic_ai_harness.experimental.acp._serialize import MAX_TEXT_UPDATE_BYTES
from pydantic_ai_harness.experimental.acp._session import McpServer
from pydantic_ai_harness.experimental.acp._v2_session import V2McpServer

V2PromptContentBlock: TypeAlias = (
    v2_schema.TextContentBlock
    | v2_schema.ImageContentBlock
    | v2_schema.AudioContentBlock
    | v2_schema.ResourceContentBlock
    | v2_schema.EmbeddedResourceContentBlock
    | v2_schema.SkillContentBlock
    | v2_schema.OtherContentBlock
)

V2ToolCallContent: TypeAlias = (
    v2_schema.ContentToolCallContent
    | v2_schema.DiffToolCallContent
    | v2_schema.TerminalToolCallContent
    | v2_schema.SessionToolCallContent
    | v2_schema.OtherToolCallContent
)

_DEFAULT_BINARY_MEDIA_TYPE = 'application/octet-stream'


def v2_prompt_blocks_to_user_content(blocks: Sequence[V2PromptContentBlock]) -> list[UserContent]:
    """Convert ACP v2 prompt content blocks into Pydantic AI user content."""
    content: list[UserContent] = []
    for block in blocks:
        match block:
            case v2_schema.TextContentBlock():
                content.append(block.text)
            case v2_schema.ImageContentBlock():
                content.append(_v2_image_content(block))
            case v2_schema.AudioContentBlock():
                content.append(BinaryContent(data=binascii.a2b_base64(block.data), media_type=block.mime_type))
            case v2_schema.EmbeddedResourceContentBlock():
                content.append(_v2_embedded_resource_content(block.resource))
            case v2_schema.ResourceContentBlock():
                content.append(_v2_resource_link_text(block))
            case v2_schema.SkillContentBlock():
                content.append(f'/{block.name}')
            case _:
                content.append(json.dumps(block.model_dump(mode='json', by_alias=True, exclude_none=True)))
    return content


def _v2_image_content(block: v2_schema.ImageContentBlock) -> UserContent:
    if not block.data and block.uri is not None:
        return ImageUrl(url=str(block.uri))
    return BinaryContent(data=binascii.a2b_base64(block.data), media_type=block.mime_type)


def _v2_embedded_resource_content(
    resource: v2_schema.TextResourceContents | v2_schema.BlobResourceContents,
) -> UserContent:
    if isinstance(resource, v2_schema.TextResourceContents):
        return resource.text
    media_type = resource.mime_type or _DEFAULT_BINARY_MEDIA_TYPE
    return BinaryContent(data=binascii.a2b_base64(resource.blob), media_type=media_type)


def _v2_resource_link_text(block: v2_schema.ResourceContentBlock) -> str:
    label = block.title or block.name
    uri = str(block.uri)
    return f'{label} ({uri})' if label else uri


def _relative_patch_path(path: str, cwd: str) -> str | None:
    """Derive a POSIX-style path relative to `cwd` for git patch headers, without touching the filesystem.

    `None` for an absolute path outside `cwd`, which a patch applied at the session root would misplace.
    """
    norm_path = path.replace('\\', '/')
    norm_cwd = cwd.replace('\\', '/').rstrip('/')
    if norm_cwd and norm_path.startswith(norm_cwd + '/'):
        return norm_path[len(norm_cwd) + 1 :]
    if norm_path.startswith('/') or PureWindowsPath(norm_path).drive:
        return None
    return norm_path


_MAX_PATCH_LINE_PAIRS = 65_536


def _git_patch_path(prefix: str, rel: str) -> str:
    """Format a git patch path, C-quoting it when it contains characters that could break patch headers."""
    path = f'{prefix}/{rel}'
    if any(ch in path for ch in ('"', '\\')) or any(ord(ch) < 0x20 for ch in path):
        return json.dumps(path, ensure_ascii=False)
    return path


def _split_lf_lines(text: str) -> list[str]:
    """Split on LF only while keeping line terminators so form feeds and Unicode separators stay intact."""
    parts = text.split('\n')
    last = parts.pop()
    return [f'{part}\n' for part in parts] + ([last] if last else [])


def _build_git_patch(path: str, old_text: str | None, new_text: str, cwd: str) -> str | None:
    """Build a unified `git_patch` string for an add or modify file diff.

    `None` when bounds are exceeded or the file is outside `cwd`.
    """
    old_len = 0 if old_text is None else len(old_text)
    old_line_count = 0 if old_text is None else old_text.count('\n') + 1
    new_line_count = new_text.count('\n') + 1
    rel = _relative_patch_path(path, cwd)
    if (
        rel is None
        or old_len > MAX_TEXT_UPDATE_BYTES
        or len(new_text) > MAX_TEXT_UPDATE_BYTES
        or old_line_count * new_line_count > _MAX_PATCH_LINE_PAIRS
    ):
        return None
    old_lines = [] if old_text is None else _split_lf_lines(old_text)
    new_lines = _split_lf_lines(new_text)
    a_path = _git_patch_path('a', rel)
    b_path = _git_patch_path('b', rel)
    fromfile = '/dev/null' if old_text is None else a_path
    tofile = b_path
    formatted_lines: list[str] = []
    for line in difflib.unified_diff(old_lines, new_lines, fromfile=fromfile, tofile=tofile):
        if line.endswith('\n'):
            formatted_lines.append(line)
        else:
            formatted_lines.append(line + '\n\\ No newline at end of file\n')
    header = f'diff --git {a_path} {b_path}\n'
    if old_text is None:
        header += 'new file mode 100644\n'
    patch_text = header + ''.join(formatted_lines)
    if len(patch_text.encode('utf-8')) > MAX_TEXT_UPDATE_BYTES:
        return None
    return patch_text


def _v1_content_block_to_v2(
    block: (
        v1_schema.TextContentBlock
        | v1_schema.ImageContentBlock
        | v1_schema.AudioContentBlock
        | v1_schema.ResourceContentBlock
        | v1_schema.EmbeddedResourceContentBlock
    ),
) -> V2PromptContentBlock:
    match block:
        case v1_schema.TextContentBlock():
            return v2_schema.TextContentBlock(text=block.text)
        case v1_schema.ImageContentBlock():
            if block.uri is not None:
                return v2_schema.ImageContentBlock(data=block.data, mime_type=block.mime_type, uri=AnyUrl(block.uri))
            return v2_schema.ImageContentBlock(data=block.data, mime_type=block.mime_type)
        case v1_schema.AudioContentBlock():
            return v2_schema.AudioContentBlock(data=block.data, mime_type=block.mime_type)
        case v1_schema.ResourceContentBlock():
            if block.title is not None:
                return v2_schema.ResourceContentBlock(name=block.name, uri=AnyUrl(block.uri), title=block.title)
            return v2_schema.ResourceContentBlock(name=block.name, uri=AnyUrl(block.uri))
        case _:
            resource = block.resource
            if isinstance(resource, v1_schema.TextResourceContents):
                v2_res: v2_schema.TextResourceContents | v2_schema.BlobResourceContents = (
                    v2_schema.TextResourceContents(uri=AnyUrl(resource.uri), text=resource.text)
                )
            else:
                v2_res = v2_schema.BlobResourceContents(
                    uri=AnyUrl(resource.uri), blob=resource.blob, mime_type=resource.mime_type
                )
            return v2_schema.EmbeddedResourceContentBlock(resource=v2_res)


def v1_presentation_to_v2_content(content: Sequence[ToolCallContent], cwd: str) -> list[V2ToolCallContent]:
    """Convert v1 `ToolCallPresentation.content` items into ACP v2 tool-call content items."""
    out: list[V2ToolCallContent] = []
    for item in content:
        match item:
            case v1_schema.ContentToolCallContent():
                out.append(v2_schema.ContentToolCallContent(content=_v1_content_block_to_v2(item.content)))
            case v1_schema.FileEditToolCallContent():
                change: v2_schema.AddDiffChange | v2_schema.ModifyDiffChange = (
                    v2_schema.AddDiffChange(path=item.path, file_type='text')
                    if item.old_text is None
                    else v2_schema.ModifyDiffChange(path=item.path, file_type='text')
                )
                patch_text = _build_git_patch(item.path, item.old_text, item.new_text, cwd)
                if patch_text is not None:
                    diff_item = v2_schema.DiffToolCallContent(
                        changes=[change],
                        patch=v2_schema.DiffPatch(format='git_patch', text=patch_text),
                    )
                else:
                    diff_item = v2_schema.DiffToolCallContent(changes=[change])
                out.append(diff_item)
            case v1_schema.TerminalToolCallContent():
                out.append(v2_schema.TerminalToolCallContent(terminal_id=item.terminal_id))
            case _:
                out.append(v2_schema.SessionToolCallContent(session_id=item.session_id))
    return out


def v1_locations_to_v2(locations: Sequence[v1_schema.ToolCallLocation]) -> list[v2_schema.ToolCallLocation]:
    """Convert v1 `ToolCallLocation` items into ACP v2 locations, omitting unset line numbers."""
    result: list[v2_schema.ToolCallLocation] = []
    for loc in locations:
        if loc.line is not None:
            result.append(v2_schema.ToolCallLocation(path=loc.path, line=loc.line))
        else:
            result.append(v2_schema.ToolCallLocation(path=loc.path))
    return result


def chunk_terminal_bytes_base64(text: str, budget: int = MAX_TEXT_UPDATE_BYTES) -> Iterator[str]:
    """Encode `text` as UTF-8 and yield independently base64-encoded chunks bounded by `budget` bytes."""
    raw = text.encode('utf-8')
    max_raw_bytes = max(3, (budget // 4) * 3)
    for start in range(0, len(raw), max_raw_bytes):
        yield base64.b64encode(raw[start : start + max_raw_bytes]).decode('ascii')


def to_v2_prompt_capabilities(
    caps: v1_schema.PromptCapabilities | v2_schema.PromptCapabilities | None,
) -> v2_schema.PromptCapabilities | None:
    """Convert v1 or v2 prompt capabilities into ACP v2's object-flagged `PromptCapabilities`."""
    if caps is None or isinstance(caps, v2_schema.PromptCapabilities):
        return caps
    image = v2_schema.PromptImageCapabilities() if caps.image else None
    audio = v2_schema.PromptAudioCapabilities() if caps.audio else None
    embedded = v2_schema.PromptEmbeddedContextCapabilities() if caps.embedded_context else None
    if image is None and audio is None and embedded is None:
        return None
    result = v2_schema.PromptCapabilities()
    if image is not None:
        result.image = image
    if audio is not None:
        result.audio = audio
    if embedded is not None:
        result.embedded_context = embedded
    return result


def to_v2_mcp_capabilities(
    caps: v1_schema.McpCapabilities | v2_schema.McpCapabilities | None,
    *,
    has_session_config: bool = False,
) -> v2_schema.McpCapabilities | None:
    """Convert v1 or v2 MCP capabilities into ACP v2's object-flagged `McpCapabilities`.

    In ACP v1, stdio MCP servers are implicitly supported whenever a `session_config` is installed,
    whereas ACP v2 requires advertising `session.mcp.stdio` explicitly. Explicit v2 `McpCapabilities`
    are returned unchanged; v1 or `None` capabilities advertise `stdio` when `has_session_config`
    is set so dual-stack servers behave consistently across negotiated protocol versions.
    """
    if isinstance(caps, v2_schema.McpCapabilities):
        return caps
    if not has_session_config:
        return None
    result = v2_schema.McpCapabilities(stdio=v2_schema.McpStdioCapabilities())
    if caps is not None and caps.http:
        result.http = v2_schema.McpHttpCapabilities()
    return result


def v2_mcp_servers_to_v1(servers: Sequence[V2McpServer]) -> list[McpServer]:
    """Convert ACP v2 MCP server definitions into v1 `McpServer` objects for shared `session_config` factories."""
    converted: list[McpServer] = []
    for server in servers:
        match server:
            case v2_schema.StdioMcpServer():
                converted.append(
                    v1_schema.McpServerStdio(
                        name=server.name,
                        command=server.command,
                        args=list(server.args or ()),
                        env=[v1_schema.EnvVariable(name=e.name, value=e.value) for e in server.env or ()],
                    )
                )
            case v2_schema.HttpMcpServer():
                converted.append(
                    v1_schema.HttpMcpServer(
                        type='http',
                        name=server.name,
                        url=str(server.url),
                        headers=[v1_schema.HttpHeader(name=h.name, value=h.value) for h in server.headers or ()],
                    )
                )
            case v2_schema.AcpMcpServer():
                converted.append(v1_schema.AcpMcpServer(type='acp', name=server.name, server_id=server.server_id))
            case _:
                raise acp.RequestError.invalid_params({'reason': f'unsupported MCP server transport {server.type!r}'})
    return converted
