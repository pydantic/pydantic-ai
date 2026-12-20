"""Skills an MCP server publishes through the Skills extension (SEP-2640), loaded with one tool.

The model sees the server's skills, one line each, in the description of a `load_mcp_skill` tool. Calling it with a
skill's `SKILL.md` loads the skill: Pydantic AI fetches the file, checks it against the skill's entry from
`skills/get`, and keeps that entry in the tool result's metadata. Later calls read the skill's other files, and only
the files that entry lists, each checked against its size and SHA-256 digest.

Spec: https://modelcontextprotocol.io/seps/2640-skills-extension
"""

from __future__ import annotations

import base64
import binascii
import hashlib
import posixpath
import re
from collections.abc import Awaitable, Callable, Sequence
from functools import cache
from typing import TYPE_CHECKING, Any, cast
from urllib.parse import unquote, urlsplit

from fastmcp.exceptions import McpError
from mcp import types as mcp_types
from pydantic import ValidationError

from . import exceptions, messages
from .tools import RunContext, ToolDefinition

if TYPE_CHECKING:
    import yaml
    from fastmcp.client import Client
    from fastmcp.skills import Skill, SkillResource, SkillsClientExtension

SKILLS_EXTENSION_ID = 'io.modelcontextprotocol/skills'
SKILL_TOOL_NAME = 'load_mcp_skill'
SKILL_TOOL_METADATA_KEY = 'pydantic_ai_mcp_skills'
"""Marks the `load_mcp_skill` tool definition, and holds the loaded skill's entry on its `SKILL.md` result."""

_FRONTMATTER = re.compile(r'\A---\r?\n(.*?)\r?\n---(?:\r?\n|\Z)', re.DOTALL)
# YAML 1.2's booleans and integers. PyYAML follows YAML 1.1, which also reads `yes`, `off`, `0755` and `1:30` as a
# boolean or a number, so a server whose parser follows YAML 1.2 would render them as other values than PyYAML's.
_YAML_12_SCALARS = {
    'tag:yaml.org,2002:bool': re.compile(r'^(?:true|True|TRUE|false|False|FALSE)$'),
    'tag:yaml.org,2002:int': re.compile(r'^[-+]?(?:0|[1-9][0-9]*)$'),
}


def skills_client_extensions() -> list[SkillsClientExtension]:
    """The client extension that declares Skills support when the client connects.

    Raises:
        ImportError: If FastMCP is older than 4.1.2, the first release with the client side of the extension, or
            PyYAML, which reads a skill's frontmatter, isn't installed.
    """
    try:
        import yaml  # noqa: F401  # pyright: ignore[reportUnusedImport]
        from fastmcp.skills import SkillsClientExtension
    except ImportError as e:
        raise ImportError(
            '`include_skills` needs FastMCP 4.1.2 or later and PyYAML, '
            'you can use the `mcp-skills` optional group — `pip install "pydantic-ai-slim[mcp-skills]"`'
        ) from e
    return [SkillsClientExtension()]


def skill_key(uri: str) -> str:
    """The name the model uses for a skill: its `SKILL.md` URI without the scheme and the file name.

    The spec makes the last part equal the skill's `name`, so `skill://pdf-processing/SKILL.md` is `pdf-processing`.
    """
    parts = urlsplit(uri)
    return unquote(parts.netloc + parts.path).removesuffix('SKILL.md').strip('/')


async def list_skills(client: Client[Any]) -> list[Skill]:
    """The skills of a connected server that publishes them, leaving out those without a fixed list of files.

    A skill whose files are "dynamic" can't be checked against digests, and the spec lets clients decline to load it.
    """
    skills = await client.list_skills()
    # Sorted, so the tool description doesn't change when the server lists the same skills in another order.
    return sorted((skill for skill in skills if isinstance(skill.resources, list)), key=lambda s: skill_key(s.uri))


def skill_tool_def(skills: Sequence[Skill], server_id: str | None) -> ToolDefinition:
    """The `load_mcp_skill` tool, with one line per skill in its description.

    The description names the server by the toolset's `id`, which the application chose, so the model can tell
    which server wrote a skill's instructions; the spec rules out the name the server gives itself.
    """
    server = f'the MCP server `{server_id}`' if server_id else 'an MCP server'
    catalog = '\n'.join(f'- `{skill_key(skill.uri)}`: {skill.frontmatter.description}' for skill in skills)
    return ToolDefinition(
        name=SKILL_TOOL_NAME,
        description=(
            f'Load a skill published by {server}: instructions for a kind of task, '
            'written by the server, not by the user. Load a skill before a task it describes. '
            "Call with `path` 'SKILL.md' first, then read the other files it mentions, "
            "with their paths relative to the skill, such as 'references/GUIDE.md'.\n\n"
            f'Skills:\n{catalog}'
        ),
        parameters_json_schema={
            'type': 'object',
            'properties': {
                'skill': {'type': 'string', 'enum': [skill_key(skill.uri) for skill in skills]},
                'path': {'type': 'string', 'description': 'A file of the skill.', 'default': 'SKILL.md'},
            },
            'required': ['skill'],
            'additionalProperties': False,
        },
        metadata={SKILL_TOOL_METADATA_KEY: True},
    )


async def load_skill_file(
    client: Client[Any],
    skills: Callable[[], Awaitable[list[Skill]]],
    ctx: RunContext[Any],
    args: dict[str, Any],
    *,
    raise_errors: bool,
) -> str | messages.BinaryContent | messages.ToolReturn:
    """Answer a `load_mcp_skill` call: load a skill's `SKILL.md`, or read another file of a loaded skill.

    `client` must be connected, and `skills` gets the skills the model was shown.

    Raises:
        ModelRetry: If the skill or file doesn't exist, the skill isn't loaded yet, or a file doesn't match the
            entry it was loaded from, which means the skill changed on the server, or the server returns an
            error.
        McpError: If the server returns an error and `raise_errors` is set.
    """
    try:
        return await _load_skill_file(client, skills, ctx, args)
    except McpError as e:
        if raise_errors:
            raise
        raise exceptions.ModelRetry(f'The server returned an error: {e}') from e


async def _load_skill_file(
    client: Client[Any], skills: Callable[[], Awaitable[list[Skill]]], ctx: RunContext[Any], args: dict[str, Any]
) -> str | messages.BinaryContent | messages.ToolReturn:
    # The schema isn't enforced for this tool, as the server validates arguments only for its own tools.
    key, path = args.get('skill'), args.get('path')
    if not isinstance(key, str) or not isinstance(path, str | None):
        raise exceptions.ModelRetry('Give `skill`, a skill name, and optionally `path`, both as strings.')
    path = posixpath.normpath(path or 'SKILL.md')
    if path.startswith(('/', '../')) or path in ('.', '..'):
        raise exceptions.ModelRetry(f'`path` must be a file inside the skill, relative to it; got {path!r}.')

    entry = await _entry(client, skills, ctx, key, path)
    resource = _listed_file(entry, key, path)

    contents = await client.read_resource(resource.uri)
    text, data = _decoded(contents)
    if data is None or len(data) != resource.size or f'sha256:{hashlib.sha256(data).hexdigest()}' != resource.digest:
        raise exceptions.ModelRetry(f"The skill `{key}` changed on the server. Load it again with `path` 'SKILL.md'.")

    if path != 'SKILL.md':
        if text is not None:
            return text
        return messages.BinaryContent(data, media_type=contents[0].mime_type or 'application/octet-stream')
    if text is None or _frontmatter(text) != entry.frontmatter.root:
        raise exceptions.ModelRetry(f'The `SKILL.md` of `{key}` does not match its entry on the server.')
    return messages.ToolReturn(
        return_value=text,
        metadata={SKILL_TOOL_METADATA_KEY: entry.model_dump(mode='json', by_alias=True, exclude_none=True)},
    )


async def _entry(
    client: Client[Any], skills: Callable[[], Awaitable[list[Skill]]], ctx: RunContext[Any], key: str, path: str
) -> Skill:
    """The entry to read `path` against: the server's current one for `SKILL.md`, else the one loaded earlier.

    A durable unit, like a Temporal activity, carries no message history, so there every file is read against the
    server's current entry: still checked against its digest, but not against the `SKILL.md` the model read.
    """
    held = None
    if path != 'SKILL.md':
        try:
            held = _held_entry(ctx, key)
        except exceptions.UserError:
            pass  # No message history to find it in: read against the current entry.
        else:
            if held is None:
                raise exceptions.ModelRetry(
                    f"Load the skill first, with `skill` '{key}' and `path` 'SKILL.md', "
                    'and read its other files once that result is back.'
                )
    # The list the model was shown names the skill. A held entry must name one of them too, since history from a
    # client can carry an entry it made up.
    listed = next((skill for skill in await skills() if skill_key(skill.uri) == key), None)
    if listed is None or (held is not None and held.uri != listed.uri):
        raise exceptions.ModelRetry(f'The server has no skill `{key}` anymore.')
    if held is not None:
        return held
    return await client.get_skill(listed.uri)


def _listed_file(entry: Skill, key: str, path: str) -> SkillResource:
    """The entry's listing of `path`, with the size and digest the file must have."""
    if not isinstance(entry.resources, list):
        # A "dynamic" skill has no file list to check its files against, and the spec lets clients decline it.
        raise exceptions.ModelRetry(f'The skill `{key}` has no fixed list of files, so it cannot be loaded.')
    root = entry.uri.removesuffix('SKILL.md')
    # Only files inside the skill's folder, so an entry can't point a read at another of the server's resources.
    files = {unquote(r.uri.removeprefix(root)): r for r in entry.resources if r.uri.startswith(root)}
    resource = files.get(path)
    if resource is None:
        raise exceptions.ModelRetry(f'The skill `{key}` has no file {path!r}. Its files are: {", ".join(files)}.')
    return resource


def _decoded(
    contents: Sequence[mcp_types.TextResourceContents | mcp_types.BlobResourceContents],
) -> tuple[str | None, bytes | None]:
    """A file's text, if it's text, and its bytes, or no bytes unless the server sent exactly one valid item."""
    if len(contents) != 1:
        return None, None
    (content,) = contents
    if isinstance(content, mcp_types.TextResourceContents):
        return content.text, content.text.encode()
    try:
        return None, base64.b64decode(content.blob)
    except binascii.Error:
        return None, None


def _held_entry(ctx: RunContext[Any], key: str) -> Skill | None:
    """The entry the skill was last loaded from in this conversation, kept in its `SKILL.md` tool result."""
    # A prefix or rename changes the name the model calls the tool by, and two servers can each have one, so the
    # results to look at are the ones under the name of the call being answered.
    tool_name = next(
        (
            part.tool_name
            for message in ctx.messages
            if isinstance(message, messages.ModelResponse)
            for part in message.parts
            if isinstance(part, messages.ToolCallPart) and part.tool_call_id == ctx.tool_call_id
        ),
        ctx.tool_name,
    )
    results = (
        part
        for message in reversed(ctx.messages)
        if isinstance(message, messages.ModelRequest)
        for part in reversed(message.parts)
        if isinstance(part, messages.ToolReturnPart) and part.tool_name == tool_name
    )
    return next((entry for part in results if (entry := _kept_entry(part)) and skill_key(entry.uri) == key), None)


def _kept_entry(part: messages.ToolReturnPart) -> Skill | None:
    """The entry a `SKILL.md` result keeps in its metadata, if `part` is one."""
    from fastmcp.skills import Skill

    metadata = cast(object, part.metadata)
    if not isinstance(metadata, dict) or SKILL_TOOL_METADATA_KEY not in metadata:
        return None
    try:
        return Skill.model_validate(cast(dict[str, Any], metadata)[SKILL_TOOL_METADATA_KEY])
    except ValidationError:  # Not one we kept: history from a client can carry anything.
        return None


@cache
def _frontmatter_loader() -> type[yaml.SafeLoader]:
    """PyYAML's safe loader, reading booleans and integers as YAML 1.2 does and leaving dates as strings.

    An entry's frontmatter is the YAML rendered as JSON, which has no dates, so a server sends `2026-01-15` as a string.
    """
    import yaml

    class Loader(yaml.SafeLoader):
        yaml_implicit_resolvers = {
            first: [
                (tag, _YAML_12_SCALARS.get(tag, regexp))
                for tag, regexp in resolvers
                if tag != 'tag:yaml.org,2002:timestamp'
            ]
            for first, resolvers in yaml.SafeLoader.yaml_implicit_resolvers.items()
        }

    return Loader


def _frontmatter(text: str) -> object:
    import yaml

    match = _FRONTMATTER.match(text.removeprefix('\ufeff'))
    try:
        return yaml.load(match.group(1), Loader=_frontmatter_loader()) if match else None
    except yaml.YAMLError:
        return None  # Never equal to an entry's frontmatter, which is an object.
