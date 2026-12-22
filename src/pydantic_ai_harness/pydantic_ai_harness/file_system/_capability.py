"""Filesystem capability that provides bounded file system access to the run's workspace."""

from __future__ import annotations

from collections.abc import Awaitable, Callable, Sequence
from dataclasses import KW_ONLY, dataclass, field
from pathlib import Path
from typing import Any, ClassVar

from pydantic_ai.agent import AbstractAgent
from pydantic_ai.capabilities import AbstractCapability, CapabilityState, CombinedCapability
from pydantic_ai.tools import AgentDepsT, RunContext
from pydantic_ai.toolsets import FilteredToolset
from pydantic_ai_harness._warn import (
    PASS_WORKING_DIR,
    positional_args_deprecated,
    warn_argument_ignored,
    warn_argument_renamed,
)
from pydantic_ai_harness._workspace import WorkingDirWorkspace, require_workspace, working_dir_workspace
from pydantic_ai_harness.announce_working_directory import AnnounceWorkingDirectory
from pydantic_ai_harness.announce_working_directory._capability import LoadedWorkingDirectory
from pydantic_ai_harness.file_system._content import MAX_MEDIA_BYTES, require_pillow
from pydantic_ai_harness.file_system._long_lines import MAX_LINE_CHARS
from pydantic_ai_harness.file_system._toolset import (
    DEFAULT_TOOL_NAMES,
    READ_ONLY_TOOL_NAMES,
    FileSystemToolset,
    root_spelling,
)

_DEFAULT_READ_CHARS = 50_000

_DEFAULT_READ_ONLY: tuple[str, ...] = (
    '**/.git',
    '**/.env',
    '**/.env.*',
    '*.pem',
    '*.key',
    '**/secrets*',
    '**/.pydantic-ai-harness/**',
)


@positional_args_deprecated(
    'root_dir',
    'cwd',
    'allowed_patterns',
    'denied_patterns',
    'read_only_patterns',
    'max_read_lines',
    'max_read_chars',
    'max_list_results',
    'max_search_results',
    'max_find_results',
    'read_only',
    'content_hashes',
    'tools',
)
@dataclass
class FileSystem(AbstractCapability[AgentDepsT]):
    """File system access to the run's workspace, scoped to a root directory.

    Every operation goes through `ctx.workspace`: pass `working_dir` for a local
    directory, or attach a workspace to the run, such as a sandbox provider's
    capability. A run without one fails at its start. Relative paths resolve
    from the workspace's working directory.

    `root_dir` bounds the model's file tools: before each operation, the target
    must be inside it both as written and once the workspace has resolved its
    symlinks, and `read_only_patterns` guard what may be written. This is a
    guardrail checked before each operation, not isolation: a symlink swapped in
    between the check and the use is not caught, and `Shell` commands are not
    bounded at all. Isolation depends on the configured workspace backend;
    `LocalWorkspace` provides none. Walks do not descend into a directory whose
    real path is outside `root_dir`.
    """

    root_dir: str | Path | None = None
    """The containment boundary for all file operations, as a workspace path.

    `None` (the default) is the workspace's working directory; a relative path
    resolves against it. Set it higher to let the model reach beyond the
    working directory, e.g. a parent holding sibling projects. The working
    directory must be inside it: a relative path below it (e.g. `'src'`) is
    rejected here, and an absolute one that does not contain it fails the run on
    its first file operation. `'/'` turns the containment checks off, while any
    access patterns still match a symlink's target.
    """

    _: KW_ONLY
    working_dir: str | Path | None = None
    """A directory on this machine to work in, through a `LocalWorkspace` (`WindowsWorkspace` on Windows) of its own.

    For when the agent has no other workspace: a run that also has one fails at its start.
    """

    cwd: str | Path | None = None
    """Deprecated and ignored: relative paths resolve from the workspace's working directory.

    Pass `working_dir='./repo'` instead, or set it on the workspace, e.g. `LocalWorkspace('./repo')`.
    """

    allowed_patterns: Sequence[str] = field(default_factory=list[str])
    """If non-empty, only paths matching at least one glob pattern are accessible."""

    denied_patterns: Sequence[str] = field(default_factory=list[str])
    """Paths matching any of these glob patterns are rejected, even if `allowed_patterns` matches them.

    Matching ignores case, so a differently cased spelling cannot reach a denied file on a
    case-insensitive filesystem.
    """

    read_only_patterns: Sequence[str] = _DEFAULT_READ_ONLY
    """Paths matching these patterns are read-only (writes are rejected).

    Defaults to protecting `.git` (the directory, or the file a worktree or
    submodule has), `.env` files, key files, secrets, and `.pydantic-ai-harness/`
    at any depth. Protected paths stay readable; use `denied_patterns` to block
    reads too. Set to an empty list to make every path writable. Like
    `denied_patterns`, these match regardless of case.
    """

    max_read_lines: int = 2000
    """Most lines one `read_file` call returns, and the number it returns when it passes no `limit`."""

    max_read_chars: int | None = _DEFAULT_READ_CHARS
    """Maximum characters in a single `read_file` result, header and hint included.

    The window ends on the last complete line that fits, and the continuation
    hint names the first line not shown, so a caller paging by `offset` cannot
    skip content. Defaults to 50,000 characters. Set this at or below any
    downstream tool-output cap; a cap applied after the fact cuts mid-line and
    drops or strands the hint. `None` leaves only `max_read_lines` in force. A cap
    smaller than the header and hint themselves cannot be met; the result still carries them.
    """

    max_line_chars: int | None = field(default=MAX_LINE_CHARS, kw_only=True)
    """Longest line, in characters, that `read_file`, `search_files` and `grep` show whole.

    A longer line is cut, with a note giving its full length. `read_file` keeps the
    line's start and points the model at a search; `search_files` and `grep` keep a
    window of this many characters centred on the line's first match, and a context
    line's start. Lines at or under the cap are unchanged. Defaults to 2,000 characters;
    `None` shows every line whole.
    """

    max_image_side: int | None = field(default=None, kw_only=True)
    """Longest side, in pixels, of an image `read_file` returns; a larger one is downscaled to fit.

    The copy keeps the aspect ratio and the file's format, and is never upscaled.
    `None` (the default) sends images at their full size; `Coder` sets 1024.
    Downscaling needs Pillow, which the `coder` extra installs: setting this
    without it raises an `ImportError`.
    """

    max_media_bytes: int = field(default=MAX_MEDIA_BYTES, kw_only=True)
    """Largest image, PDF or video `read_file` returns as the file itself; a larger one is described instead.

    Defaults to 5 MB, the strictest per-image limit among mainstream providers, so the file
    doesn't fail the next model request. Raise it for a model that takes larger files, such as
    long videos. A file is sent after any `max_image_side` downscaling, and one over the 64 MiB
    `read_file` reads at most is described by its size whatever this is set to.
    """

    max_list_results: int = 1000
    """Maximum number of entries returned by `list_directory`."""

    max_search_results: int = 1000
    """Maximum number of matches returned by `search_files` and `grep`."""

    max_find_results: int = 1000
    """Maximum number of matches returned by `find_files` and `list_files`."""

    read_only: bool = False
    """Whether to expose only the tools in `READ_ONLY_TOOL_NAMES`.

    A read-only workspace (`Workspace.read_only`) narrows the tools the same way for that run.
    """

    content_hashes: bool = True
    """Whether tool results report content hashes and `write_file`/`edit_file` accept `expected_hash`.

    The hashes give a model optimistic concurrency control over a workspace
    that something else may also be editing. Turn them off for a single-writer
    coding agent, where they only add tokens to every read and write.
    """

    tools: Sequence[str] = DEFAULT_TOOL_NAMES
    """Which tools to register, from `FILE_SYSTEM_TOOL_NAMES`.

    The default is every tool that needs only the workspace's filesystem. Name
    `list_files` and `grep` to add the ripgrep-backed listing and search tools,
    which run the `rg` executable inside the workspace (the `coder` extra
    installs it for a local workspace) and respect `.gitignore`.
    `read_only` further narrows the selection to `READ_ONLY_TOOL_NAMES`.
    """

    max_retries: int | None = field(default=None, kw_only=True)
    """How many consecutive retries each file tool allows before the run fails.

    A denied path, a missing parent, or an edit whose `old_text` no longer matches asks the model
    to retry; a success resets the count. `None` (the default) uses the agent's tool retry budget.
    """

    protected_patterns: Sequence[str] | None = field(default=None, kw_only=True)
    """Deprecated: renamed to `read_only_patterns`."""

    _toolset: FileSystemToolset[AgentDepsT] | None = field(default=None, init=False, repr=False, compare=False)
    """The one toolset, built on first use; it resolves the boundary per workspace on its first operation there."""

    _workspace: WorkingDirWorkspace[AgentDepsT] | None = field(default=None, init=False, repr=False, compare=False)

    # A deferred one's working-directory line, worked out once per run. Only its instructions read and change it, in
    # the run's own code, which a durable engine replays, so the default `tool_access='refuse'` keeps it out of every
    # durable unit's payload.
    _loaded_working_directory: ClassVar[CapabilityState[LoadedWorkingDirectory]] = CapabilityState(
        LoadedWorkingDirectory
    )

    def __post_init__(self) -> None:
        if self.cwd is not None:
            warn_argument_ignored('FileSystem', 'cwd', PASS_WORKING_DIR)
        if self.protected_patterns is not None:
            if self.read_only_patterns is not _DEFAULT_READ_ONLY:
                raise TypeError('Pass `read_only_patterns` only: `protected_patterns` is its deprecated name.')
            warn_argument_renamed('FileSystem', 'protected_patterns', 'read_only_patterns', stacklevel=4)
            self.read_only_patterns, self.protected_patterns = self.protected_patterns, None
        root_spelling(None if self.root_dir is None else Path(self.root_dir))
        self._workspace, self.working_dir = working_dir_workspace('FileSystem', self.working_dir)
        # Runtime validation: dataclass field annotations are advisory, not enforced.
        # A config-driven caller could pass a string that would otherwise propagate.
        values: dict[str, object] = {
            'max_read_lines': self.max_read_lines,
            'max_list_results': self.max_list_results,
            'max_search_results': self.max_search_results,
            'max_find_results': self.max_find_results,
            'max_media_bytes': self.max_media_bytes,
        }
        optional = {
            'max_read_chars': self.max_read_chars,
            'max_line_chars': self.max_line_chars,
            'max_image_side': self.max_image_side,
        }
        values.update({name: value for name, value in optional.items() if value is not None})
        for name, value in values.items():
            if not isinstance(value, int) or isinstance(value, bool) or value <= 0:
                raise ValueError(f'{name} must be a positive integer, got {value!r}')
        if self.max_image_side is not None:
            require_pillow()
        retries: object = self.max_retries
        if retries is not None and (not isinstance(retries, int) or isinstance(retries, bool) or retries < 0):
            raise ValueError(f'max_retries must be a non-negative integer, got {self.max_retries!r}')

    def for_agent(self, agent: AbstractAgent[AgentDepsT, Any]) -> AbstractCapability[AgentDepsT]:
        """Bring the `working_dir` workspace along, if one was given."""
        return self if self._workspace is None else CombinedCapability([self._workspace, self])

    async def before_run(self, ctx: RunContext[AgentDepsT]) -> None:
        """Fail without a workspace, without touching it: the boundary waits for the first file operation."""
        require_workspace(ctx.workspace, 'FileSystem', ctx.messages)

    async def for_run(self, ctx: RunContext[AgentDepsT]) -> AbstractCapability[AgentDepsT]:
        """Bring `AnnounceWorkingDirectory` along; copies from other capabilities merge into one line.

        A deferred one doesn't: naming the directory starts a sandbox the model may never load this capability for.
        It names the directory in its own instructions instead, which are resolved when it loads.
        """
        if self.defer_loading:
            # Its working-directory line is per-run capability state, so the run needs no copy of its own.
            return self
        return CombinedCapability([self, await AnnounceWorkingDirectory[AgentDepsT]().for_run(ctx)])

    def get_instructions(self) -> Callable[[RunContext[AgentDepsT]], Awaitable[str | None]] | None:
        """Name the working directory in the loaded block, unless an always-on announcer already does.

        Only a deferred capability does: an eager one brings `AnnounceWorkingDirectory` instead.
        """
        return self._loaded_working_directory_line if self.defer_loading else None

    async def _loaded_working_directory_line(self, ctx: RunContext[AgentDepsT]) -> str | None:
        return await self._loaded_working_directory(ctx)(ctx)

    def get_toolset(self) -> FileSystemToolset[AgentDepsT] | FilteredToolset[AgentDepsT]:
        """The filesystem toolset, the same one for every run, so durable execution sees the leaf it registered."""
        toolset = self._file_system_toolset()
        if self.read_only:
            return FilteredToolset(toolset, lambda ctx, tool: tool.name in READ_ONLY_TOOL_NAMES)
        return toolset

    def _file_system_toolset(self) -> FileSystemToolset[AgentDepsT]:
        if self._toolset is None:
            self._toolset = FileSystemToolset[AgentDepsT](
                root_dir=None if self.root_dir is None else Path(self.root_dir),
                allowed_patterns=self.allowed_patterns,
                denied_patterns=self.denied_patterns,
                read_only_patterns=self.read_only_patterns,
                max_read_lines=self.max_read_lines,
                max_read_chars=self.max_read_chars,
                max_line_chars=self.max_line_chars,
                max_list_results=self.max_list_results,
                max_search_results=self.max_search_results,
                max_find_results=self.max_find_results,
                id=self.id or 'file_system',
                content_hashes=self.content_hashes,
                tools=self.tools,
                max_retries=self.max_retries,
                max_image_side=self.max_image_side,
                max_media_bytes=self.max_media_bytes,
            )
        return self._toolset
