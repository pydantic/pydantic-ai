"""Filesystem capability that provides bounded file system access to the run's workspace."""

from __future__ import annotations

import ntpath
import posixpath
import re
from collections.abc import Callable, Sequence
from dataclasses import KW_ONLY, dataclass, field, fields
from pathlib import Path, PureWindowsPath
from typing import Any, ClassVar

from pydantic_ai.agent import AbstractAgent
from pydantic_ai.capabilities import AbstractCapability, CombinedCapability
from pydantic_ai.exceptions import UserError
from pydantic_ai.tools import AgentDepsT, RunContext
from pydantic_ai.toolsets import FilteredToolset
from pydantic_ai_harness._conjoin import RecordsStated, agreed, union
from pydantic_ai_harness._warn import (
    PASS_WORKING_DIR,
    positional_args_deprecated,
    warn_argument_ignored,
    warn_argument_renamed,
)
from pydantic_ai_harness._workspace import WorkingDirWorkspace, require_workspace, working_dir_workspace, workspace_path
from pydantic_ai_harness.announce_working_directory import AnnounceWorkingDirectory
from pydantic_ai_harness.file_system._access import AccessPatterns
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
class FileSystem(RecordsStated, AbstractCapability[AgentDepsT]):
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

    An agent has one `FileSystem` per `id`, `'file_system'` by default. Two that share it, such as a
    `FileSystem` added beside `Coder()`, are combined so that every restriction either states applies
    (see `combine`), so adding one only ever narrows. Give each its own `id` to keep two apart.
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

    id: str | None = field(default='file_system', kw_only=True)
    """The capability id, `'file_system'` by default. Two `FileSystem`s with one id are combined into one."""

    _toolset: FileSystemToolset[AgentDepsT] | None = field(default=None, init=False, repr=False, compare=False)
    """The one toolset, built on first use; it resolves the boundary per workspace on its first operation there."""

    _also_within: ClassVar[tuple[tuple[str, AccessPatterns], ...]] = ()
    """The root and patterns of each combined instance whose root is not this one's: none, as only `combine` sets them.

    `combine` returns a `_ConjoinedFileSystem`, which carries them as a field, so they stay off `FileSystem`'s
    signature and spec schema.
    """

    _workspace: WorkingDirWorkspace[AgentDepsT] | None = field(default=None, init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        if self.cwd is not None:
            warn_argument_ignored('FileSystem', 'cwd', PASS_WORKING_DIR)
        if self.protected_patterns is not None:
            if self.read_only_patterns is not _DEFAULT_READ_ONLY:
                raise TypeError('Pass `read_only_patterns` only: `protected_patterns` is its deprecated name.')
            warn_argument_renamed('FileSystem', 'protected_patterns', 'read_only_patterns', stacklevel=4)
            self.read_only_patterns, self.protected_patterns = self.protected_patterns, None
            self._stated |= {'read_only_patterns'}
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
        super().__post_init__()

    @classmethod
    def combine(cls, capabilities: Sequence[AbstractCapability[AgentDepsT]]) -> AbstractCapability[AgentDepsT]:
        """Combine `FileSystem`s sharing an id so that every restriction any of them states applies.

        Denied and read-only patterns add up; the smaller limits win; `read_only` from any holds,
        `content_hashes` needs all; only tools every instance registers are kept; `max_retries` must agree.
        `root_dir`: `/` gives way to any other root, and among the working directory (`None`, `.`) and `..`
        chains the innermost wins. Two different `allowed_patterns` lists raise, since one `FileSystem` holds
        one list, and so do roots only the workspace can compare (two different absolute ones, or an absolute
        one beside a relative one) and patterns written for a root other than the combined one.

        Patterns that add up count as each instance applies them, defaults included, so `FileSystem()` beside
        `FileSystem(read_only_patterns=['docs/**'])` still protects `.git` and `.env`. The allowlist, the tools
        and the limits count only when an instance was constructed with them, so a
        `FileSystem(allowed_patterns=[...])` added beside `Coder()` keeps `Coder`'s limits and tools. A copy made
        with `dataclasses.replace()` counts every field as passed.

        `working_dir` says where the run's workspace is rather than restricting it: the one directory any instance
        states is kept, and two different ones raise.
        """
        file_systems = [capability for capability in capabilities if isinstance(capability, FileSystem)]
        assert len(file_systems) == len(capabilities)
        allowed = [list(fs.allowed_patterns) for fs in file_systems if fs.allowed_patterns]
        if len({tuple(patterns) for patterns in allowed}) > 1:
            # Glob lists can't be intersected as text, and `FileSystem` holds one list.
            raise UserError(
                'These `FileSystem` capabilities share an id, so both of their `allowed_patterns` lists would '
                f'have to apply, but one `FileSystem` holds one list: {", ".join(map(repr, allowed))}. State one '
                'list, or give each `FileSystem` its own `id` to keep them apart.'
            )
        tools = cls._stated_or_own_tools(file_systems, lambda fs: fs.tools, owner='FileSystem')
        root_dir = _innermost_root([fs.root_dir for fs in file_systems])
        # The default read-only patterns match at any depth, so only stated ones are tied to their root.
        patterned = [
            fs.root_dir
            for fs in file_systems
            if fs.allowed_patterns
            or fs.denied_patterns
            or any(cls._stated_values([fs], 'read_only_patterns', lambda stated: stated.read_only_patterns))
        ]
        _require_patterns_on_their_root(patterned, root_dir)
        merged = _conjoined(
            file_systems[-1],
            cwd=None,
            root_dir=root_dir,
            allowed_patterns=allowed[0] if allowed else [],
            denied_patterns=union(fs.denied_patterns for fs in file_systems),
            read_only_patterns=union(fs.read_only_patterns for fs in file_systems),
            max_read_lines=cls._smallest(file_systems, 'max_read_lines', lambda fs: fs.max_read_lines),
            max_read_chars=cls._smallest(file_systems, 'max_read_chars', lambda fs: fs.max_read_chars),
            max_image_side=cls._smallest(file_systems, 'max_image_side', lambda fs: fs.max_image_side),
            max_media_bytes=cls._smallest(file_systems, 'max_media_bytes', lambda fs: fs.max_media_bytes),
            max_list_results=cls._smallest(file_systems, 'max_list_results', lambda fs: fs.max_list_results),
            max_search_results=cls._smallest(file_systems, 'max_search_results', lambda fs: fs.max_search_results),
            max_find_results=cls._smallest(file_systems, 'max_find_results', lambda fs: fs.max_find_results),
            max_line_chars=cls._smallest(file_systems, 'max_line_chars', lambda fs: fs.max_line_chars),
            read_only=any(fs.read_only for fs in file_systems),
            content_hashes=all(fs.content_hashes for fs in file_systems),
            tools=tools,
            max_retries=agreed([fs.max_retries for fs in file_systems], owner='FileSystem', field='max_retries'),
            working_dir=agreed([fs.working_dir for fs in file_systems], owner='FileSystem', field='working_dir'),
            _also_within=_also_within(file_systems, root_dir),
        )
        # `replace` resets the `init=False` authority ceiling; lowering authority is a restriction, so all apply.
        for fs in file_systems:
            if fs._authority_ceiling is not None:
                merged = merged.with_authority(fs._authority_ceiling)
        return merged

    def for_agent(self, agent: AbstractAgent[AgentDepsT, Any]) -> AbstractCapability[AgentDepsT]:
        """Bring the `working_dir` workspace along, if one was given."""
        return self if self._workspace is None else CombinedCapability([self._workspace, self])

    async def before_run(self, ctx: RunContext[AgentDepsT]) -> None:
        """Fail without a workspace, without touching it: the boundary waits for the first file operation."""
        require_workspace(ctx.workspace, 'FileSystem', ctx.messages)

    async def for_run(self, ctx: RunContext[AgentDepsT]) -> AbstractCapability[AgentDepsT]:
        """Bring `AnnounceWorkingDirectory` along; copies from other capabilities merge into one line.

        A deferred one doesn't: naming the directory starts a sandbox the model may never load this capability for.
        """
        if self.defer_loading:
            return self
        return CombinedCapability([self, AnnounceWorkingDirectory()])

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
            self._toolset._also_within = self._also_within  # pyright: ignore[reportPrivateUsage]
        return self._toolset


@dataclass
class _ConjoinedFileSystem(FileSystem[AgentDepsT]):
    """A `FileSystem` that `combine` made, carrying the roots and patterns of the instances it combined.

    A private subclass, so this state stays off `FileSystem`'s signature and spec schema; `dataclasses.replace` keeps
    both the class and the field. It's still a `FileSystem` to `combine` and to capability ids.
    """

    _also_within: tuple[tuple[str, AccessPatterns], ...] = field(  # pyright: ignore[reportIncompatibleVariableOverride]
        default=(), kw_only=True, repr=False, compare=False
    )
    """The root and patterns of each combined instance whose root is not this one's.

    Every root here must also contain the working directory. Patterns match paths relative to their own root, so a
    protection written for a wider root (the default `**/.git`, say) can match a path that the narrower combined root
    sees under another name.
    """

    @classmethod
    def _combines_as(cls) -> type[AbstractCapability[Any]]:
        return FileSystem


def _conjoined(file_system: FileSystem[AgentDepsT], **changes: Any) -> _ConjoinedFileSystem[AgentDepsT]:
    """`dataclasses.replace(file_system, **changes)`, as a `_ConjoinedFileSystem`, which `replace` can't make."""
    stated = {f.name: getattr(file_system, f.name) for f in fields(file_system) if f.init and f.name != '_also_within'}
    return _ConjoinedFileSystem(**{**stated, **changes})


_DRIVE_LETTER = re.compile(r'^[A-Za-z]:')
"""A Windows drive letter, which is what makes a root Windows-spelled rather than POSIX."""


def _spelling(root: str | Path | None) -> str:
    """`root` as the workspace spells it, normalized; `None`, the working directory, as `.`."""
    if root is None:
        return '.'
    spelling = workspace_path(Path(root))
    # `C:/` is the drive's root and `C:` its working directory, which POSIX normalization would equate, and so would
    # `Path`, which drops the trailing `/`: a drive written out in `root` is normalized as written. The workspace
    # gets `spelling`, though, where `Path` has dropped the `./` of `./C:/..`, leaving the root of drive `C:`.
    # Only a letter drive is Windows: `ntpath` reads POSIX `//srv/repo/..` as a UNC drive and keeps it.
    for written in (str(root), spelling):
        if _DRIVE_LETTER.match(PureWindowsPath(written).drive):
            return ntpath.normpath(written).replace('\\', '/')
    return posixpath.normpath(spelling)


def _nt_spelling(root: str | Path | None) -> str:
    """`_spelling` as a Windows workspace normalizes it, where `//srv/share/..` is still inside the share."""
    if root is None:
        return '.'
    return ntpath.normpath(workspace_path(Path(root))).replace('\\', '/')


def _posix_spelling(root: str | Path | None) -> str:
    """`root` as a POSIX workspace normalizes it, where `C:/..` is a relative path that is the working directory."""
    return '.' if root is None else posixpath.normpath(workspace_path(Path(root)))


_ROOTS_NOT_COMPARABLE = (
    'These `FileSystem` capabilities share an id, so every `root_dir` applies, but '
    '{roots} can only be compared once the workspace resolves them. '
    'Give them one `root_dir`, or give each `FileSystem` its own `id` to keep them apart.'
)


def _innermost_root(roots: Sequence[str | Path | None]) -> str | Path | None:
    """The root inside every one of `roots`, `None` being the working directory.

    Every root must contain the working directory. `/` contains every directory, and `..` chains are
    ancestors of the working directory, so those compare before the workspace resolves anything. Any other
    absolute root can only be compared once the workspace has resolved it, symlinks included, so a different
    root beside it is refused rather than guessed at.
    """
    if any(
        (_spelling(a) == _spelling(b)) != (_nt_spelling(a) == _nt_spelling(b))
        or (_posix_spelling(a) == _posix_spelling(b)) != (_nt_spelling(a) == _nt_spelling(b))
        for a in roots
        for b in roots
    ):
        # A POSIX and a Windows workspace disagree on whether two of these are one directory.
        raise UserError(_ROOTS_NOT_COMPARABLE.format(roots=', '.join(map(repr, roots))))
    innermost = _innermost_as(roots, _spelling)
    for spell in (_posix_spelling, _nt_spelling):
        # A POSIX and a Windows workspace can also disagree on which root is innermost, as on `..\../..`.
        if spell(_innermost_as(roots, spell)) != spell(innermost):
            raise UserError(_ROOTS_NOT_COMPARABLE.format(roots=', '.join(map(repr, roots))))
    return innermost


def _innermost_as(roots: Sequence[str | Path | None], spell: Callable[[str | Path | None], str]) -> str | Path | None:
    """The root of `roots` that is innermost when each is spelled with `spell`; see `_innermost_root`."""
    distinct = {spell(root): root for root in reversed(roots) if spell(root) != '/'}
    if not distinct:
        return roots[-1]
    if len(distinct) == 1:
        return next(iter(distinct.values()))
    # A Windows path such as `C:/repo` is absolute too, as `root_spelling` reads it.
    absolute = [spelling for spelling in distinct if posixpath.isabs(spelling) or _DRIVE_LETTER.match(spelling)]
    if absolute:
        raise UserError(_ROOTS_NOT_COMPARABLE.format(roots=', '.join(map(repr, distinct))))
    # Only `.` and `..` chains are left: the fewest `..` is innermost.
    return distinct[min(distinct, key=lambda spelling: spelling.count('..'))]


def _also_within(
    file_systems: Sequence[FileSystem[AgentDepsT]], root_dir: str | Path | None
) -> tuple[tuple[str, AccessPatterns], ...]:
    r"""The root and patterns of each combined instance whose root is not `root_dir`, so each still applies.

    Patterns match paths relative to their own root, so the combined root's patterns cannot stand in for them:
    the default `**/.git` of `root_dir='..'` matches `.git/config` from `/repo`, which `.` calls `config`.

    Each root keeps the spelling the workspace gets, which resolves it on its own platform: normalized for POSIX,
    `..\../..` would be `.`, though Windows resolves it two levels up. Only the comparison is normalized.
    """
    combined_root = _spelling(root_dir)
    pairs = [
        (
            '.' if fs.root_dir is None else workspace_path(Path(fs.root_dir)),
            AccessPatterns(*map(tuple, (fs.allowed_patterns, fs.denied_patterns, fs.read_only_patterns))),
        )
        for fs in file_systems
    ]
    pairs += [pair for fs in file_systems for pair in fs._also_within]  # pyright: ignore[reportPrivateUsage]
    return tuple(dict.fromkeys(pair for pair in pairs if _spelling(pair[0]) != combined_root))


def _require_patterns_on_their_root(roots: Sequence[str | Path | None], root_dir: str | Path | None) -> None:
    """Refuse a combination that would check patterns against a root other than the one they were written for.

    `roots` are the roots of the instances that state patterns. Patterns match paths relative to the root, so
    `project/private` under `/repo` would match nothing under `/repo/project`.
    """
    for root in roots:
        if _spelling(root) != _spelling(root_dir):
            raise UserError(
                'These `FileSystem` capabilities share an id, so every one of their patterns applies, but patterns '
                f'match paths relative to their own `root_dir`, and {root!r} is not the combined root {root_dir!r}. '
                'Give them one `root_dir`, or give each `FileSystem` its own `id` to keep them apart.'
            )
