"""Skills an MCP server publishes through the Skills extension (SEP-2640), each offered as a deferred capability.

At the start of each run, the server's skills are listed with `skills/list`. Each becomes a deferred capability: the
model sees its id and description in the `load_capability` catalog, and loading it reads its `SKILL.md`, checked
against the skill's listing, into the capability's instructions. One tool reads the other files of a loaded skill,
and only the files its listing names, each checked against its size and SHA-256 digest.

Spec: https://modelcontextprotocol.io/seps/2640-skills-extension
"""

from __future__ import annotations

import base64
import binascii
import hashlib
import posixpath
import re
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from functools import cache
from typing import TYPE_CHECKING, Any
from urllib.parse import quote, unquote, urlsplit

from fastmcp.exceptions import McpError
from mcp import types as mcp_types
from typing_extensions import TypeIs

from . import exceptions, messages
from .capabilities.abstract import AbstractCapability
from .mcp import MCPToolset
from .tools import AgentDepsT, RunContext, Tool
from .toolsets import AbstractToolset, FunctionToolset

if TYPE_CHECKING:
    import yaml
    from fastmcp.skills import Skill, SkillResource, SkillsClientExtension

    from .messages import Authority


SKILLS_EXTENSION_ID = 'io.modelcontextprotocol/skills'
READ_FILE_TOOL_NAME = 'read_mcp_skill_file'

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


class SkillsMCPToolset(MCPToolset[AgentDepsT]):
    """An `MCPToolset` whose client declares the Skills extension, which a FastMCP client needs to list skills."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        skills_client_extensions()  # Raises the `ImportError` naming the `mcp-skills` group now, not at connect.
        super().__init__(*args, **kwargs)

    def _client_extensions(self) -> list[Any]:
        return [*super()._client_extensions(), *skills_client_extensions()]


def is_skills_toolset(toolset: object) -> TypeIs[SkillsMCPToolset[Any]]:
    return isinstance(toolset, SkillsMCPToolset)


def skill_key(uri: str) -> str:
    """A skill's path: its `SKILL.md` URI without the scheme and the file name, as the URI spells it.

    The spec makes the last part equal the skill's `name`, so `skill://pdf-processing/SKILL.md` is `pdf-processing`,
    and leaves the parts before it to the server. A `:`, which a URI allows there but a capability id doesn't, is
    written `%3A`, so every skill gets an id and two URIs never share one.
    """
    parts = urlsplit(uri)
    return (parts.netloc + parts.path).removesuffix('SKILL.md').strip('/').replace(':', '%3A')


async def skill_capabilities(
    toolset: MCPToolset[Any],
    *,
    server_id: str,
    tool_prefix: str | None,
    authority: Authority,
    allow_dynamic: bool,
) -> list[AbstractCapability[Any]]:
    """The skills one MCP server lists for a run, each a deferred capability, and the tool that reads their files.

    `toolset` is the run's own copy, the one its tools use, so the skills read over the run's session.
    """
    async with toolset:
        published = SKILLS_EXTENSION_ID in (toolset.capabilities.extensions or {})
        listed = await toolset.client.list_skills() if published else []
    # A skill whose files are "dynamic" can't be checked against digests, so it's offered only when the caller asks.
    # Sorted, so the catalog doesn't change when the server lists the same skills in another order.
    skills = sorted(
        (s for s in listed if allow_dynamic or isinstance(s.resources, list)), key=lambda s: skill_key(s.uri)
    )
    if not skills:
        return []
    server = _Server(server_id, toolset, {f'{server_id}/{skill_key(skill.uri)}': skill for skill in skills})
    name = f'{tool_prefix}_{READ_FILE_TOOL_NAME}' if tool_prefix else READ_FILE_TOOL_NAME
    children: list[AbstractCapability[Any]] = [
        _SkillFiles(server, server_id=server_id, tool_name=name),
        *(_MCPSkill(server, capability_id) for capability_id in server.skills),
    ]
    # New objects, so they're lowered here to the authority of the `MCP` capability they come from.
    return [child.with_authority(authority) for child in children]


@dataclass
class _Server:
    """A run's connection to the server, and the skills it listed for the run, by capability id."""

    id: str
    """The `MCP` capability's id, which tells the model which server a skill came from, as SEP-2640 requires."""
    toolset: MCPToolset[Any]
    skills: dict[str, Skill]

    async def read(self, capability_id: str, path: str) -> str | messages.BinaryContent:
        """A file of a listed skill, checked against the skill's listing.

        A "dynamic" skill lists no files, so its files are read from its folder unchecked, except for the frontmatter.

        Raises:
            _Unreadable: If the skill has no such file, the file doesn't match its listing, or the server returns an
                error.
        """
        skill = self.skills[capability_id]
        resource = None if skill.resources == 'dynamic' else _listed_file(skill, path)
        uri = resource.uri if resource else skill.uri.removesuffix('SKILL.md') + quote(path)
        try:
            # Joins the session the run holds for its tools, so a read doesn't connect again.
            async with self.toolset:
                contents = await self.toolset.client.read_resource(uri)
        except McpError as e:
            raise _Unreadable(f'The server returned an error: {e}') from e
        text, data = _decoded(contents)
        if resource is not None and (
            data is None
            or len(data) != resource.size
            or f'sha256:{hashlib.sha256(data).hexdigest()}' != resource.digest
        ):
            raise _Unreadable(f'The file {path!r} does not match its listing on the server: the skill changed.')
        if data is None:
            raise _Unreadable(f'The server sent the file {path!r} as something other than one text or binary item.')
        if path == 'SKILL.md' and (text is None or _frontmatter(text) != skill.frontmatter.root):
            raise _Unreadable('Its `SKILL.md` does not match its listing on the server.')
        if text is not None:
            return text
        return messages.BinaryContent(data, media_type=contents[0].mime_type or 'application/octet-stream')


class _Unreadable(Exception):
    """A skill file the client won't give the model, with the reason, which is for the model to read."""


class _MCPSkill(AbstractCapability[Any]):
    """One skill, which the model loads with `load_capability` for its `SKILL.md` as instructions."""

    def __init__(self, server: _Server, capability_id: str) -> None:
        self.server = server
        self.capability_id = capability_id  # `id`, typed as the string it always is here.
        self.id = capability_id
        # Continuation lines are indented so a multiline description doesn't read as separate catalog entries.
        description = server.skills[capability_id].frontmatter.description.replace('\n', '\n  ')
        self.description = f'From the MCP server `{server.id}`: {description}'
        self.defer_loading = True
        self.instructions = ''

    def _id_is_content(self) -> bool:
        return True  # It names a skill of the server.

    async def on_activate(self, ctx: RunContext[Any]) -> None:
        # Read at the load, and again when a run resumes a history that loaded it. The text stays on this run's copy.
        try:
            text = await self.server.read(self.capability_id, 'SKILL.md')
        except _Unreadable as e:
            self.instructions = f"The skill `{self.capability_id}` couldn't be read from the MCP server. {e}"
        else:
            # `read` only returns a `SKILL.md` that is text, as it checks its frontmatter.
            assert isinstance(text, str)
            self.instructions = f'This skill comes from the MCP server `{self.server.id}`.\n\n{text}'

    def get_instructions(self) -> Callable[[], str]:
        return lambda: self.instructions


class _SkillFiles(AbstractCapability[Any]):
    """The tool that reads the other files of a loaded skill."""

    def __init__(self, server: _Server, *, server_id: str, tool_name: str) -> None:
        self.server = server
        # A stable id, so a restarted run names the tool's capability as the original run did. A skill's id has a
        # `/` after the server's, so this one can't be a skill's.
        self.id = f'{server_id}.skill_files'
        self._toolset = FunctionToolset[Any](
            [
                Tool(
                    self._read_file,
                    name=tool_name,
                    description=(
                        'Read a file of an MCP server skill you loaded with `load_capability`, such as one its '
                        "instructions mention. Give the skill's id and the file's path relative to the skill, "
                        "such as 'references/GUIDE.md'."
                    ),
                )
            ]
        )

    def get_toolset(self) -> AbstractToolset[Any]:
        return self._toolset

    async def _read_file(self, ctx: RunContext[Any], skill: str, path: str) -> str | messages.BinaryContent:
        """Read a file of a loaded skill.

        Args:
            ctx: The run context.
            skill: The id of the skill, as loaded with `load_capability`.
            path: The file's path relative to the skill.
        """
        if skill not in self.server.skills:
            raise exceptions.ModelRetry(
                f'There is no MCP skill `{skill}`. The skills are: {", ".join(self.server.skills)}.'
            )
        if skill not in ctx.loaded_capability_ids:
            raise exceptions.ModelRetry(f'Load the skill `{skill}` with `load_capability` before reading its files.')
        path = posixpath.normpath(path)
        if path.startswith(('/', '../')) or path in ('.', '..'):
            raise exceptions.ModelRetry(f'`path` must be a file inside the skill, relative to it; got {path!r}.')
        try:
            return await self.server.read(skill, path)
        except _Unreadable as e:
            raise exceptions.ModelRetry(str(e)) from e


def _listed_file(skill: Skill, path: str) -> SkillResource:
    """The skill's listing of `path`, with the size and digest the file must have."""
    assert isinstance(skill.resources, list)  # `_Server.read` asks only for a skill that lists its files.
    root = skill.uri.removesuffix('SKILL.md')
    # Only files inside the skill's folder, so a listing can't point a read at another of the server's resources.
    files = {unquote(r.uri.removeprefix(root)): r for r in skill.resources if r.uri.startswith(root)}
    resource = files.get(path)
    if resource is None:
        raise _Unreadable(f'The skill has no file {path!r}. Its files are: {", ".join(files)}.')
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


@cache
def _frontmatter_loader() -> type[yaml.SafeLoader]:
    """PyYAML's safe loader, reading booleans and integers as YAML 1.2 does and leaving dates as strings.

    A listing's frontmatter is the YAML rendered as JSON, which has no dates, so a server sends `2026-01-15` as a
    string.
    """
    import yaml

    class Loader(yaml.SafeLoader):
        def compose_node(self, parent: yaml.Node | None, index: object) -> yaml.Node | None:
            # A listing's frontmatter is JSON, which has no aliases, and expanding them can take memory exponential in
            # the frontmatter's length.
            if self.check_event(yaml.AliasEvent):  # pyright: ignore[reportUnknownMemberType]
                raise yaml.YAMLError('aliases are not allowed')
            return super().compose_node(parent, index)  # pyright: ignore[reportArgumentType]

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
        return None  # Never equal to a listing's frontmatter, which is an object.
