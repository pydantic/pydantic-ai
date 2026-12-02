"""RepoContext: discover and load a repo's accumulated context engineering."""

from __future__ import annotations

import warnings
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass, field
from fnmatch import fnmatchcase
from pathlib import Path
from typing import Any, Literal

from pydantic_ai._instructions import SourcedInstruction, append_on_change_by_default
from pydantic_ai._utils import is_str_dict, replace_no_init
from pydantic_ai.capabilities import AbstractCapability, CapabilityOrdering, WrapperCapability, on_event
from pydantic_ai.exceptions import UserError
from pydantic_ai.messages import (
    _AUTHORITY_RANK,  # pyright: ignore[reportPrivateUsage]
    Authority,
    CompactionPart,
    DataCapabilityPart,
    ModelMessage,
    ModelRequest,
    ModelRequestPart,
    TextContent,
    ToolCallPart,
    UserPromptPart,
    WorkspaceSource,
    post_compaction_window,
)
from pydantic_ai.models import ModelRequestContext
from pydantic_ai.tools import AgentDepsT, RunContext, ToolDefinition
from pydantic_ai.toolsets import AgentToolset
from pydantic_ai.workspaces import (
    AuthorityWorkspace,
    SupportsCommands,
    SupportsRealpath,
    Workspace,
    lowest_authority_under,
)
from pydantic_ai_harness._warn import SET_WORKING_DIR_ON_THE_WORKSPACE, HarnessDeprecationWarning, warn_argument_ignored
from pydantic_ai_harness._workspace import in_working_dir, innermost_backend, require_workspace, workspace_path
from pydantic_ai_harness.file_system import DirectoryListedEvent, FileEditedEvent, FileReadEvent, FileWrittenEvent
from pydantic_ai_harness.file_system._tool_kinds import step_aside_for_read_file
from pydantic_ai_harness.repo_context._loader import (
    ContextFile,
    ContextSource,
    LoadedContextFile,
    coerce_context_source,
    context_file_label,
    context_file_part_content,
    dir_context_file_path,
    directories_up_to,
    discover_autoload_files,
    find_dir_context_file,
    find_root,
    render_context_files,
    resolve_extra_sources,
)
from pydantic_ai_harness.repo_context._toolset import RepoContextToolset

_INVENTORY_HINT = (
    'Call `{tool_name}` to map where this repo keeps its coding-assistant setup '
    '(instruction dirs, skills, sub-agents, and hooks) so you can inspect it.'
)
_ASSET_ROOTS_HINT = (
    'This repo may keep its coding-assistant setup in {roots}: `skills/*/SKILL.md`, '
    '`agents/*.md` (sub-agents), and `settings.json` (hooks). Inspect it with your file tools, '
    'or call `{tool_name}` to map it when that tool is offered.'
)
_POINTER_NOTE = (
    'A directory you just accessed has an instruction file, not loaded here. Its path is in the accompanying '
    '{frame}. Read the file if it is relevant to your task.'
)
_UNLOADED_NOTE = (
    "The working directory has an instruction file that is not loaded here, because it isn't from the operator: "
    '`{label}`. Read it with your file tools if it is relevant to your task.'
)
_NESTED_PRECEDENCE = (
    'Instruction files ({names}) apply to the directory they are in and everything below it. Where instruction '
    "files conflict, the more deeply nested one takes precedence, and the user's direct instructions take "
    'precedence over all of them.'
)
_NESTED_NOTE_ORIGIN = 'pydantic-ai-harness.repo_context.nested_note.v1'
"""The `origin` in the `metadata` of the user-channel text an earlier version enqueued as a nested note, next to the
surfaced `directory`; still recognized in a saved history, so a note in it isn't surfaced again."""


@dataclass(kw_only=True)
class ContextFilePart(
    DataCapabilityPart[str], namespace='repo_context', name='context_file', tag='context_file', attributes=('path',)
):
    """An instruction file's contents, sent as repository data rather than as instructions.

    `RepoContext(nested_inject='contents')` surfaces nested files this way, and the walk-up sends an ancestor's file
    this way when it's below `'operator'` [authority][pydantic_ai.workspaces.Workspace.authority_of]. Repository data
    on the user channel, in a `<context_file>` tag naming the file. Find them in history by this type.
    """

    path: str
    """The file's label: its path relative to the working directory, with `..` steps for an ancestor's file."""

    directory: str
    """The directory the file applies to: one the traversal surfaced, or one the walk-up scanned. Never sent to the model."""


@dataclass(kw_only=True)
class ContextFilePathPart(
    DataCapabilityPart[str],
    namespace='repo_context',
    name='context_file_path',
    tag='context_file_path',
    note=_POINTER_NOTE,
):
    """A pointer to a nested instruction file, as `RepoContext(nested_inject='pointer')` surfaces it.

    Its content is the file's label, with a note in the application's voice asking the model to read the file if it
    is relevant. Find them in history by this type.
    """

    directory: str
    """The directory the file applies to, which the traversal surfaced. Never sent to the model."""


_DEFAULT_TRAVERSAL_TOOL_NAMES = frozenset({'list_directory', 'read_file'})
_DEFAULT_TRAVERSAL_PATH_ARG = 'path'
_TRAVERSAL_DEPRECATION = (
    '`RepoContext.traversal_tool_names` and `RepoContext.traversal_path_arg` are deprecated. '
    'Traversal detection now reacts to `FileReadEvent`, `DirectoryListedEvent` and `FileWrittenEvent`. '
    'Hosts can emit these events by importing them from `pydantic_ai_harness.file_system`. '
    'The customized tool-sniffing fallback remains active for this configuration.'
)


@dataclass
class RepoContext(AbstractCapability[AgentDepsT]):
    """Discover and load a repo's accumulated coding-assistant context engineering.

    Everything is read through the run's workspace, anchored at its working
    directory; a run without a workspace fails at its start.

    Three strategies, each independently toggleable:

    1. Instruction autoload (`autoload_instructions`, on by default): load the
       working directory's instruction file, one per directory: the first of
       `filenames` (`AGENTS.md`, then `CLAUDE.md`) that exists. `walk_up` adds the
       ancestors up to the repository root (`'repo_root'`) or the filesystem root
       (`'all'`); files are deduped by content, broadest first. These are read once at run start
       and injected as system instructions via `get_instructions`, so they stay in
       the cached prefix, stable within a run; a change between runs of a
       conversation is appended rather than rewritten. A file below `'operator'`
       [authority][pydantic_ai.workspaces.Workspace.authority_of] is never put in the
       instructions: the working directory's own file is named there for the model
       to read with its file tools, and an ancestor's file, which those tools can't
       reach, is sent as repository data, a `ContextFilePart`.

    2. Asset inventory (`expose_inventory_tool`, off by default): a tool that
       reports where the repo's coding-assistant assets live (`.claude`/`.agents`/`.codex`/
       `.grok` and their `skills/`, `agents/`, `settings.json`). It locates
       assets; it does not parse them. It steps aside for `FileSystem`'s
       `read_file` when the asset roots are inside the working directory, and
       the instructions then point at the roots instead.

    3. Nested-on-traversal (`nested_traversal`, on by default): when the model
       lists a directory, reads a file in it, or writes or edits a file in it,
       through a filesystem capability event, surface the instruction file of
       that directory and of every directory between it and the working
       directory, shallowest first. The working directory's own files are not
       repeated when Strategy 1 loaded them. The note is enqueued in the message
       tail, not added to system instructions, so it does not invalidate the
       cached prefix. `nested_inject='contents'` (default) inlines the file body;
       `'pointer'` enqueues a one-line pointer. With it on, the instructions also
       gain one static sentence on how instruction files relate: each applies to
       its subtree, the deeper one wins, and the user's direct instructions win
       over all of them.

    ```python
    from pydantic_ai import Agent
    from pydantic_ai.capabilities import LocalWorkspace
    from pydantic_ai_harness.repo_context import RepoContext

    agent = Agent(
        'anthropic:claude-sonnet-4-6',
        capabilities=[LocalWorkspace('.'), RepoContext(walk_up='repo_root')],
    )
    ```
    """

    workspace_dir: Path | None = None
    """Deprecated and ignored: the walk-up and asset scan are anchored at the workspace's working directory.

    Set the working directory on the workspace instead, e.g. `LocalWorkspace('./repo')`.
    """

    home_dir: str | Path | None = None
    """The shallowest workspace directory to stop the walk-up at, inclusive, as a workspace path.

    A relative path resolves against the working directory. Symlinks in it are followed, as they are in the
    working directory, so a linked spelling stops the walk-up at the directory it leads to. Setting it walks
    up to it even with `walk_up=None`, and with `walk_up='all'` it stops the walk there. It cannot be
    combined with `walk_up='repo_root'`.
    """

    filenames: Sequence[str] = ('AGENTS.md', 'CLAUDE.md')
    """Instruction filenames to look for. Each directory contributes only the first one that exists there."""

    autoload_instructions: bool = True
    """Strategy 1: load instruction files into the system prompt."""

    autoload_symlink_roots: Sequence[str | Path] = field(default=(), kw_only=True)
    """Authorize external autoload targets beneath these workspace paths, empty by default.

    Roots and targets are resolved through the workspace. Requires a backend implementing
    `SupportsRealpath` or command execution for workspace symlink resolution. External files
    retain their scanned entry's label. Nested traversal and inventory are unaffected.
    """

    extra_sources: Sequence[str | Path | ContextSource] = field(default=(), kw_only=True)
    """Extra instruction files or directories Strategy 1 loads alongside the walk-up.

    Each entry is a workspace path (relative paths resolve against the working directory; `~` is not expanded)
    or a `ContextSource`. A file path loads that file; a directory path loads the first of `filenames` in it
    with no walk-up, and Strategy 3 does not repeat a loaded directory. Missing paths are skipped. Plain paths
    load `'before'` the walk-up so repository instructions take precedence over them; pass
    `ContextSource(path, position='after')` to load `'after'` the walk-up. Each file is read at its own
    [authority][pydantic_ai.workspaces.Workspace.authority_of] level.
    """

    expose_inventory_tool: bool = False
    """Strategy 2: expose the asset-inventory tool."""

    inventory_tool_name: str = 'inventory_agent_context'
    """Name of the inventory tool exposed to the model."""

    nested_traversal: bool = True
    """Strategy 3: surface the instruction files between the working directory and
    a directory the model lists, or reads, writes or edits a file in, through `FileSystem` events (or the
    same events emitted by another file tool). With it on, the instructions also state
    how instruction files relate."""

    nested_inject: Literal['pointer', 'contents'] = 'contents'
    """For Strategy 3: inline the file `contents`, or append a one-line `pointer` the model can follow."""

    traversal_tool_names: frozenset[str] = _DEFAULT_TRAVERSAL_TOOL_NAMES
    """Deprecated tool names used by the compatibility traversal detector."""

    traversal_path_arg: str = _DEFAULT_TRAVERSAL_PATH_ARG
    """Deprecated path argument used by the compatibility traversal detector."""

    asset_roots: Sequence[str] = ('.claude', '.agents', '.codex', '.grok')
    """Root directories the inventory tool scans, relative to the working directory."""

    walk_up: Literal['repo_root', 'all'] | None = None
    """How far above the working directory Strategy 1 looks for instruction files.

    `None` (the default) scans only the working directory, unless `home_dir` is set. `'repo_root'`
    walks up to the nearest directory holding one of `root_markers`, as Codex does, and scans only the
    working directory when there is none. `'all'` walks every ancestor up to the filesystem root (or
    `home_dir`), as Claude Code does.
    """

    root_markers: Sequence[str] = ('.git',)
    """Entry names that mark the repository root for `walk_up='repo_root'`.

    An entry of any kind counts, so a linked worktree's `.git` file marks its root like a `.git` directory.
    """

    nested_exclude: Sequence[str] = field(default=('node_modules', '.venv', 'venv', 'site-packages'), kw_only=True)
    """For Strategy 3: `fnmatch` patterns for directory names whose instruction files are never surfaced.

    A directory is skipped when any component of its path below the working directory matches, either as written
    or after resolving symlinks, so everything beneath a match is skipped too, while the directories above it are
    still surfaced. The default covers directories package managers install into, whose instruction files are
    written for the package's own contributors and would otherwise take precedence over the project's. Matching
    is case-sensitive.
    """

    nested_max_chars: int | None = 32_000
    """For Strategy 3 with `nested_inject='contents'`: the total characters of nested file contents to inline per conversation.

    The total counts every inlined note still in the history the model sees, from earlier runs of the conversation
    too, so it drops when a compaction summarizes earlier notes away. A file that would take the total past it is
    surfaced as a pointer instead. `None` inlines every file. It has no effect with `nested_inject='pointer'`,
    which inlines nothing.
    """

    _context_files: list[ContextFile] | None = field(default=None, init=False, repr=False, compare=False)
    """Autoloaded files with `'operator'` authority for this run, loaded once in `before_run` via `ctx.workspace`."""

    _unloaded_file: ContextFile | None = field(default=None, init=False, repr=False, compare=False)
    """The working directory's own walk-up file when it's below `'operator'` authority, named in the instructions."""

    _data_parts: list[ContextFilePart] = field(
        default_factory=list[ContextFilePart], init=False, repr=False, compare=False
    )
    """Autoloaded ancestor and extra-source files below `'operator'` authority, sent as repository data."""

    _pending_data: set[tuple[str, str]] = field(
        default_factory=set[tuple[str, str]], init=False, repr=False, compare=False
    )
    """`(directory, path)` keys whose `_data_parts` entry is enqueued but not yet in history."""

    _data_compaction: CompactionPart | None = field(default=None, init=False, repr=False, compare=False)
    """The latest compaction in history when `_pending_data` was last checked; a new one clears them."""

    _lowered: bool = field(default=False, init=False, repr=False, compare=False)
    """Whether this run reads instruction files below `'operator'` authority, which leaves out `_NESTED_PRECEDENCE`."""

    _pending_dirs: set[str] = field(default_factory=set[str], init=False, repr=False, compare=False)
    """Directories whose Strategy 3 note is enqueued but not yet in history."""

    _loaded_dirs: set[str] = field(default_factory=set[str], init=False, repr=False, compare=False)
    """Directories whose instruction files Strategy 1 put in the instructions, which Strategy 3 never repeats."""

    _checked_dirs: set[str] = field(default_factory=set[str], init=False, repr=False, compare=False)
    """Directories Strategy 3 probed for an instruction file this run, so a note in history isn't compared with it again."""

    _pending_inlined: dict[str, str] = field(default_factory=dict[str, str], init=False, repr=False, compare=False)
    """The contents each pending note inlined, counted against `nested_max_chars` until it's in history."""

    _window_chars: int = field(default=0, init=False, repr=False, compare=False)
    """Characters the inlined notes in the history window hold, as of the latest `_sync_surfaced_dirs`."""

    _latest_compaction: CompactionPart | None = field(default=None, init=False, repr=False, compare=False)
    """The latest compaction in history when `_pending_dirs` was last checked; a new one clears them."""

    _cached_working_dir: Path | None = field(default=None, init=False, repr=False, compare=False)
    """The workspace's working directory for this run."""

    _toolset: RepoContextToolset[AgentDepsT] | None = field(default=None, init=False, repr=False, compare=False)
    """The one inventory toolset, shared with every per-run copy so durable execution sees the leaf it registered."""

    _extra_sources: tuple[ContextSource, ...] = field(default=(), init=False, repr=False, compare=False)
    """`extra_sources` coerced once in `__post_init__`, also stored back onto `extra_sources`."""

    _loaded_file_labels: tuple[str, ...] | None = field(default=None, init=False, repr=False, compare=False)
    """Labels of files autoloaded during `before_run` (excluding the unloaded working-dir file), for inventory."""

    _resolved_extra_sources: tuple[tuple[ContextSource, Authority], ...] | None = field(
        default=None, init=False, repr=False, compare=False
    )
    """Parent-resolved `extra_sources` accepted during `before_run` and their file authorities, carried into children."""

    _resolved_symlink_roots: tuple[Path, ...] | None = field(default=None, init=False, repr=False, compare=False)
    """Parent-resolved `autoload_symlink_roots` from `before_run`, carried into child runs unchanged by cwd."""

    _sniff_traversal_tools: bool = field(default=False, init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        if isinstance(self.root_markers, str):
            raise UserError(f'`RepoContext.root_markers` takes a sequence of names, e.g. `({self.root_markers!r},)`.')
        if isinstance(self.nested_exclude, str):
            raise UserError(
                f'`RepoContext.nested_exclude` takes a sequence of patterns, e.g. `({self.nested_exclude!r},)`.'
            )
        if isinstance(self.extra_sources, (str, Path, ContextSource)):
            raise UserError(
                f'`RepoContext.extra_sources` takes a sequence of paths or `ContextSource`s, '
                f'e.g. `({self.extra_sources!r},)`.'
            )
        normalized = tuple(coerce_context_source(source) for source in self.extra_sources)
        self.extra_sources = normalized
        self._extra_sources = normalized
        if self.nested_max_chars is not None and self.nested_max_chars < 0:
            raise UserError('`RepoContext.nested_max_chars` must not be negative.')
        if self.home_dir is not None and self.walk_up == 'repo_root':
            raise UserError(
                "`RepoContext` takes either `home_dir` or `walk_up='repo_root'` to stop the walk-up, not both."
            )
        if self.workspace_dir is not None:
            warn_argument_ignored('RepoContext', 'workspace_dir', SET_WORKING_DIR_ON_THE_WORKSPACE)
        self._sniff_traversal_tools = (
            self.traversal_tool_names != _DEFAULT_TRAVERSAL_TOOL_NAMES
            or self.traversal_path_arg != _DEFAULT_TRAVERSAL_PATH_ARG
        )
        if self._sniff_traversal_tools:
            warnings.warn(_TRAVERSAL_DEPRECATION, HarnessDeprecationWarning, stacklevel=2)

    async def for_run(self, ctx: RunContext[AgentDepsT]) -> RepoContext[AgentDepsT]:
        """Return a fresh per-run instance with isolated traversal/cache state.

        The copy skips `__post_init__`, so deprecated arguments warned about at construction are not warned again.
        """
        run = replace_no_init(self)
        run._context_files = None
        run._unloaded_file = None
        run._data_parts = []
        run._pending_data = set()
        run._data_compaction = None
        run._pending_dirs = set()
        run._loaded_dirs = set()
        run._checked_dirs = set()
        run._pending_inlined = {}
        run._window_chars = 0
        run._latest_compaction = None
        run._cached_working_dir = None
        run._loaded_file_labels = None
        run._resolved_extra_sources = None
        run._resolved_symlink_roots = None
        # Known before `get_instructions`, which runs before `before_run`, without I/O: `for_run` mustn't reach the
        # workspace. `before_run` also looks for a `path_authority` entry lowering files where nested traversal reads.
        run._lowered = ctx.workspace.authority != 'operator'
        return run

    async def before_run(self, ctx: RunContext[AgentDepsT]) -> None:
        """Fail without a workspace, and load autoload instruction files so `get_instructions` is sync."""
        require_workspace(ctx.workspace, 'RepoContext', ctx.messages)
        workspace = ctx.workspace
        if self.nested_traversal and not self._lowered:
            # With any file below `'operator'` where nested traversal reads, the precedence sentence mustn't rank its
            # files over the operator's.
            root = str(await self._working_dir(workspace))
            self._lowered = await lowest_authority_under(workspace, root) != 'operator'
        if not self.autoload_instructions:
            self._loaded_file_labels = ()
            return
        working_dir = await self._working_dir(workspace)
        discovered, loaded_extra_dirs, autoload_view, accepted_extras, symlink_roots = await self._discover_autoload(
            workspace, working_dir
        )
        self._resolved_extra_sources = tuple(accepted_extras)
        self._resolved_symlink_roots = tuple(symlink_roots)
        self._context_files = []
        loaded_labels: list[str] = []
        for item in discovered:
            context_file = item.file
            if item.authority == 'operator':
                self._context_files.append(context_file)
                loaded_labels.append(context_file_label(context_file.path, working_dir))
            elif item.from_walk_up and context_file.directory == working_dir:
                self._unloaded_file = context_file
                self._lowered = True
            else:
                self._lowered = True
                label = context_file_label(context_file.path, working_dir)
                loaded_labels.append(label)
                self._data_parts.append(
                    ContextFilePart(
                        content=context_file_part_content(context_file),
                        source=await WorkspaceSource.from_workspace(autoload_view, context_file.path.as_posix()),
                        path=label,
                        directory=str(context_file.directory),
                    )
                )
        self._loaded_file_labels = tuple(loaded_labels)
        # Strategy 1 already loaded these directories (or an identical copy at the same level), so nested traversal has
        # nothing to add there. A file that appears in `working_dir` later in the run is still surfaced.
        if self.nested_traversal:
            self._loaded_dirs.update(loaded_extra_dirs)
            if await dir_context_file_path(workspace, working_dir, self.filenames) is not None:
                self._loaded_dirs.add(str(working_dir))

    async def _discover_autoload(
        self, workspace: Workspace, working_dir: Path
    ) -> tuple[list[LoadedContextFile], set[str], Workspace, list[tuple[ContextSource, Authority]], list[Path]]:
        top: Path | None = None
        if self.home_dir is not None:
            # The working directory has its symlinks resolved, so `home_dir` needs them resolved too to contain it.
            top = Path(await workspace.realpath(workspace_path(Path(self.home_dir))))
        elif self.walk_up == 'repo_root':
            top = await find_root(workspace, working_dir, self.root_markers)
        elif self.walk_up == 'all':
            top = Path(working_dir.anchor)
        symlink_roots = await _resolve_symlink_roots(workspace, self.autoload_symlink_roots)
        resolved_extras = await resolve_extra_sources(
            workspace, working_dir, self._extra_sources, self.filenames, autoload_symlink_roots=symlink_roots
        )
        extra_paths = [
            extra.source_path for extra in resolved_extras if not extra.source_path.is_relative_to(working_dir)
        ]
        autoload_view = _autoload_view(workspace, working_dir, top, symlink_roots, extra_paths)

        async def authority_of(path: Path) -> Authority:
            return await autoload_view.authority_of(path.as_posix())

        discovered, loaded_extra_dirs, accepted_sources = await discover_autoload_files(
            workspace,
            working_dir,
            top,
            self.filenames,
            resolved_extras=resolved_extras,
            autoload_symlink_roots=symlink_roots,
            authority_of=authority_of,
        )
        return discovered, loaded_extra_dirs, autoload_view, accepted_sources, symlink_roots

    def _live_loaded_files(self, ctx: RunContext[AgentDepsT]) -> list[str] | None:
        if ctx.root_capability is None:
            return None
        own_labels: tuple[str, ...] | None = None
        before_labels: list[str] = []
        after_labels: list[str] = []
        for capability, _ in _unwrapped_capabilities(ctx.root_capability):
            if isinstance(capability, RepoContext) and capability._toolset is self._toolset:
                own_labels = capability._loaded_file_labels
            elif isinstance(capability, _InheritedExtraSources) and capability._loaded_file_labels:  # pyright: ignore[reportPrivateUsage]
                target = before_labels if capability.position == 'before' else after_labels
                target.extend(capability._loaded_file_labels)  # pyright: ignore[reportPrivateUsage]
        if own_labels is None:
            return None
        return list(dict.fromkeys((*before_labels, *own_labels, *after_labels)))

    async def _inventory_loaded_files(self, ctx: RunContext[AgentDepsT]) -> list[str]:
        live = self._live_loaded_files(ctx)
        if live is not None:
            return live
        if not self.autoload_instructions:
            return []
        working_dir = Path(await ctx.workspace.working_dir())
        discovered, _, _, _, _ = await self._discover_autoload(ctx.workspace, working_dir)
        return [
            context_file_label(item.file.path, working_dir)
            for item in discovered
            if not (item.authority != 'operator' and item.from_walk_up and item.file.directory == working_dir)
        ]

    def get_instructions(self) -> str | Callable[[RunContext[AgentDepsT]], str | None] | None:
        """Cache-stable instructions resolved after `before_run` loads workspace files."""
        if not self.autoload_instructions and not self.nested_traversal:
            # Nothing depends on the run, so it stays static and inside the cached prefix. The precedence sentence
            # nested traversal adds depends on the levels `before_run` finds, after this is called.
            return '\n\n'.join(self._static_instructions()) or None

        def instructions(_ctx: RunContext[AgentDepsT]) -> str | None:
            return self._render_instructions()

        return instructions

    def _collect_instructions(self) -> list[SourcedInstruction[AgentDepsT]]:
        # The context files are read each run, so an edit to one between runs is appended as a change (a
        # diff, when that's shorter) rather than rewriting the cached prompt.
        return append_on_change_by_default(super()._collect_instructions(), key='repo_context')

    def _render_instructions(self) -> str | None:
        parts: list[str] = []
        if self._context_files:
            assert self._cached_working_dir is not None, '`before_run` resolves it before loading files'
            parts.append(render_context_files(self._context_files, relative_to=self._cached_working_dir))
        if self._unloaded_file is not None:
            assert self._cached_working_dir is not None, '`before_run` resolves it before loading files'
            # The label is built from the working directory and a configured filename, never from the repository's
            # text, so it can go in the instructions.
            label = context_file_label(self._unloaded_file.path, self._cached_working_dir)
            parts.append(_UNLOADED_NOTE.format(label=label))
        parts.extend(self._static_instructions())
        return '\n\n'.join(parts) or None

    def _static_instructions(self) -> list[str]:
        parts: list[str] = []
        if self.expose_inventory_tool:
            parts.append(self._inventory_hint())
        if self.nested_traversal and not self._lowered:
            # In operator voice, it would rank repository files nested deeper over the operator's own.
            parts.append(_NESTED_PRECEDENCE.format(names=', '.join(f'`{name}`' for name in self.filenames)))
        return parts

    def _inventory_hint(self) -> str:
        """Point at the inventory tool, and at the asset roots when a file reader can replace it.

        It names no reader, so it is the same whether or not `FileSystem` is on the agent.
        """
        if self._asset_roots_in_working_dir:
            roots = ', '.join(f'`{root}/`' for root in self.asset_roots)
            return _ASSET_ROOTS_HINT.format(roots=roots, tool_name=self.inventory_tool_name)
        return _INVENTORY_HINT.format(tool_name=self.inventory_tool_name)

    @property
    def _asset_roots_in_working_dir(self) -> bool:
        """Whether every asset root is inside the working directory, which `FileSystem`'s root contains.

        The inventory reads the run's workspace, so this is all it takes for `read_file` to reach the same files.
        """
        return bool(self.asset_roots) and all(in_working_dir(root) for root in self.asset_roots)

    async def before_model_request(
        self, ctx: RunContext[AgentDepsT], request_context: ModelRequestContext
    ) -> ModelRequestContext:
        """Send autoloaded ancestor and extra-source files below `'operator'` authority as repository data.

        Each goes in unless the history the model sees already holds it with the same text, checked on every request:
        a conversation records a file again when it changed, and a run puts back one a compaction dropped, at the end
        of the request being sent. A run that resumes from tool results sends a changed file after them too: unlike
        user text, the part's frame and note say it's the repository's file, not a new message from the user.
        """
        if not self._data_parts:
            return request_context
        self._data_compaction = _sync_and_enqueue_data_parts(
            ctx, self._data_parts, self._pending_data, self._data_compaction
        )
        return request_context

    def get_toolset(self) -> AgentToolset[AgentDepsT] | None:
        """The asset-inventory toolset, or `None` when the tool is disabled."""
        if not self.expose_inventory_tool:
            return None
        if self._toolset is None:
            toolset = RepoContextToolset[AgentDepsT](
                self.asset_roots,
                self.inventory_tool_name,
                id=self.id or 'repo_context',
                loaded_files=self._inventory_loaded_files,
            )
            if self._asset_roots_in_working_dir:
                toolset.tools[self.inventory_tool_name].prepare = step_aside_for_read_file
            self._toolset = toolset
        return self._toolset

    async def after_tool_execute(
        self,
        ctx: RunContext[AgentDepsT],
        *,
        call: ToolCallPart,
        tool_def: ToolDefinition,
        args: dict[str, Any],
        result: Any,
    ) -> Any:
        """Support customized legacy traversal tool and argument names."""
        if (
            not self.nested_traversal
            or not self._sniff_traversal_tools
            or call.tool_name not in self.traversal_tool_names
        ):
            return result
        raw_path = args.get(self.traversal_path_arg)
        if not isinstance(raw_path, str):
            return result
        # The deprecated sniffer can name a directory outside the working directory on purpose, so only the
        # directories between it and the working directory are confined.
        await self._enqueue_context(ctx, await self._resolve_directory(ctx.workspace, raw_path), confine_target=False)
        return result

    @on_event(FileReadEvent, DirectoryListedEvent, FileWrittenEvent)
    async def _on_file_traversal(
        self, ctx: RunContext[AgentDepsT], event: FileReadEvent | DirectoryListedEvent | FileWrittenEvent
    ) -> None:
        """Enqueue nested context after an authorized filesystem traversal, write or edit."""
        if not self.nested_traversal:
            return
        working_dir = await self._working_dir(ctx.workspace)
        path = Path(await ctx.workspace.resolve(event.path, base=event.root_dir))
        directory = path if isinstance(event, DirectoryListedEvent) else path.parent
        # Only a full write shows the model a whole file: a read can return a window of it, and an edit changes part.
        full_write = isinstance(event, FileWrittenEvent) and not isinstance(event, FileEditedEvent)
        written_file = path if full_write else None
        try:
            directory.relative_to(working_dir)
        except ValueError:
            return
        await self._enqueue_context(ctx, directory, written_file=written_file)

    async def _enqueue_context(
        self,
        ctx: RunContext[AgentDepsT],
        directory: Path,
        *,
        confine_target: bool = True,
        written_file: Path | None = None,
    ) -> None:
        """Surface the instruction file of `directory` and of each directory between it and the working directory.

        Files are enqueued shallowest first, so the most specific file is the latest one the model reads.
        """
        working_dir = await self._working_dir(ctx.workspace)
        real_working_dir: Path | None = None
        in_history = self._sync_surfaced_dirs(ctx.messages)
        for current in self._chain_until_excluded(directory, working_dir):
            # Already surfaced, so it passed the check below then; skipping it first saves a `realpath`, which is a
            # command round trip on shell-backed sandboxes.
            if self._surfaced(str(current), in_history):
                continue
            # The tool authorized the file or directory it touched, not every directory in its lexical path: a
            # symlinked directory there can take one of them, or the file's own parent, outside the project. So
            # each must resolve inside the working directory too. The deprecated sniffer may name a directory
            # outside the working directory on purpose; only that one is exempt.
            if confine_target or current != directory or current.is_relative_to(working_dir):
                if real_working_dir is None:
                    real_working_dir = Path(await ctx.workspace.realpath(str(working_dir)))
                verdict = await self._resolved_verdict(ctx.workspace, current, real_working_dir)
                if verdict == 'stop':
                    break
                if verdict == 'skip':
                    continue
            # Only the target directory can hold the file just written, so the others skip `_same_file`'s `realpath`s.
            await self._enqueue_directory(
                ctx, current, in_history, written_file=written_file if current == directory else None
            )

    def _chain_until_excluded(self, directory: Path, working_dir: Path) -> list[Path]:
        """The directories from the working directory down to `directory`, up to the first `nested_exclude` match.

        The chain runs shallowest first, so once one directory is excluded, every deeper one is too.
        """
        chain = directories_up_to(directory, working_dir)
        for index, current in enumerate(chain):
            if self._nested_excluded(current, working_dir):
                return chain[:index]
        return chain

    async def _resolved_verdict(
        self, workspace: Workspace, directory: Path, real_working_dir: Path
    ) -> Literal['surface', 'skip', 'stop']:
        """Whether `directory`, after symlinks, is surfaced, skipped as outside the working directory, or excluded.

        Exclusion stops the chain, since every deeper directory is beneath the excluded one.
        """
        real = Path(await workspace.realpath(str(directory)))
        if not real.is_relative_to(real_working_dir):
            return 'skip'
        # A symlink such as `libs/dep -> node_modules/dep` reaches an excluded directory under another name.
        return 'stop' if self._nested_excluded(real, real_working_dir) else 'surface'

    def _nested_excluded(self, directory: Path, working_dir: Path) -> bool:
        try:
            parts = directory.relative_to(working_dir).parts
        except ValueError:
            return False
        return any(fnmatchcase(part, pattern) for part in parts for pattern in self.nested_exclude)

    async def _enqueue_directory(
        self,
        ctx: RunContext[AgentDepsT],
        directory: Path,
        in_history: dict[str, str | None],
        *,
        written_file: Path | None = None,
    ) -> None:
        key = str(directory)
        context_file = await find_dir_context_file(ctx.workspace, directory, self.filenames)
        # `_enqueue_context` skipped it if it was already surfaced, but parallel traversals can probe the same
        # directory concurrently, so check again after the await.
        if self._surfaced(key, in_history):
            return
        self._checked_dirs.add(key)
        if context_file is None:
            return
        content = context_file_part_content(context_file)
        if in_history.get(key) == content:
            return
        self._pending_dirs.add(key)
        # The model just wrote the instruction file itself, so a note would repeat what it wrote. The directory counts
        # as surfaced for the rest of this run, or until a compaction summarizes the write away; a later run, which
        # finds no note holding what it wrote, may surface it once more.
        if written_file is not None and await self._same_file(ctx.workspace, written_file, context_file.path):
            return
        used = self._window_chars + sum(len(pending) for pending in self._pending_inlined.values())
        inline = self.nested_inject == 'contents' and (
            self.nested_max_chars is None or used + len(content) <= self.nested_max_chars
        )
        if inline:
            self._pending_inlined[key] = content
        ctx.enqueue(await self._note(ctx.workspace, context_file, key, content=content if inline else None))

    def _surfaced(self, key: str, in_history: dict[str, str | None]) -> bool:
        if key in self._loaded_dirs or key in self._pending_dirs:
            return True
        # A note that inlined the file goes stale when the file changes, so the run's first traversal compares them.
        return key in in_history and (in_history[key] is None or key in self._checked_dirs)

    def _sync_surfaced_dirs(self, messages: Sequence[ModelMessage]) -> dict[str, str | None]:
        """Update the pending notes against history, and return the directories whose note is in the window.

        Each maps to the contents its latest note inlined, or `None` for a pointer or a note an earlier version saved.

        Call it once per traversal, before any `_surfaced` check.

        A note survives in history until compaction summarizes it away, so this is derived from the window
        rather than remembered, and it covers notes from earlier runs of the conversation. The same goes for the
        characters inlined notes hold, which `nested_max_chars` bounds. Notes enqueued but not yet in history are
        tracked until they appear there, or until a new compaction replaces the history they would have been in.
        """
        latest = _latest_compaction(messages)
        if latest is not self._latest_compaction:
            self._latest_compaction = latest
            self._pending_dirs.clear()
            self._pending_inlined.clear()
        # Autoload data parts share the type, but they aren't nested notes: they don't count against the budget.
        preloaded = {(part.directory, part.path) for part in self._data_parts}
        notes = [
            (directory, content)
            for directory, path, content in _notes_in_window(messages)
            if (directory, path) not in preloaded
        ]
        in_history = dict(notes)
        self._window_chars = sum(len(content) for _, content in notes if content is not None)
        self._pending_dirs -= in_history.keys()
        # A note sent over a stale one is in the window once the latest note for its directory holds its contents.
        self._pending_inlined = {
            key: content for key, content in self._pending_inlined.items() if in_history.get(key) != content
        }
        return in_history

    async def _same_file(self, workspace: Workspace, written_file: Path, context_file: Path) -> bool:
        if written_file.name not in self.filenames:
            return False
        return await workspace.realpath(str(written_file)) == await workspace.realpath(str(context_file))

    async def _resolve_directory(self, workspace: Workspace, raw_path: str) -> Path:
        working_dir = await self._working_dir(workspace)
        text = await workspace.resolve(raw_path, base=working_dir.as_posix())
        candidate = Path(text)
        try:
            entry = await workspace.stat(text)
        except (FileNotFoundError, NotADirectoryError):
            return candidate
        return candidate.parent if not entry.is_dir else candidate

    async def _note(
        self, workspace: Workspace, context_file: ContextFile, directory: str, *, content: str | None
    ) -> ContextFilePart | ContextFilePathPart:
        """The file's `content` inlined, or a pointer to it when there's none, as repository data read from `workspace`.

        The contents and the path are the repository's, not the operator's or the framework's, so they are data on
        the user channel. Only the pointer's note, Pydantic AI's rendering of the part's class, speaks in the
        application's voice, followed by who wrote the file when the operator doesn't control the workspace.
        """
        assert self._cached_working_dir is not None, 'a note is only rendered once the directory is resolved'
        label = context_file_label(context_file.path, self._cached_working_dir)
        source = await WorkspaceSource.from_workspace(workspace, context_file.path.as_posix())
        if content is not None:
            return ContextFilePart(content=content, source=source, path=label, directory=directory)
        return ContextFilePathPart(content=label, source=source, directory=directory)

    async def _working_dir(self, workspace: Workspace) -> Path:
        if self._cached_working_dir is None:
            self._cached_working_dir = Path(await workspace.working_dir())
        return self._cached_working_dir

    @classmethod
    def get_serialization_name(cls) -> str | None:
        """Serialization name for agent-spec support."""
        return 'RepoContext'


@dataclass
class _InheritedExtraSources(AbstractCapability[AgentDepsT]):
    """Carries a parent `RepoContext`'s `extra_sources` into a child run when the child doesn't load them itself.

    Interim: a general hook for capabilities to pass themselves on to child runs (#13135) replaces this.
    """

    sources: tuple[ContextSource, ...]
    position: Literal['before', 'after']
    filenames: tuple[str, ...]
    autoload_symlink_roots: tuple[str | Path, ...]
    slot: int = 0
    source_authorities: tuple[tuple[str, Authority], ...] = ()

    _context_files: list[ContextFile] | None = field(default=None, init=False, repr=False, compare=False)
    _data_parts: list[ContextFilePart] = field(
        default_factory=list[ContextFilePart], init=False, repr=False, compare=False
    )
    _pending_data: set[tuple[str, str]] = field(
        default_factory=set[tuple[str, str]], init=False, repr=False, compare=False
    )
    _data_compaction: CompactionPart | None = field(default=None, init=False, repr=False, compare=False)
    _cached_working_dir: Path | None = field(default=None, init=False, repr=False, compare=False)
    _resolved_sources: tuple[tuple[ContextSource, Authority], ...] | None = field(
        default=None, init=False, repr=False, compare=False
    )
    _loaded_file_labels: tuple[str, ...] = field(default=(), init=False, repr=False, compare=False)

    def get_ordering(self) -> CapabilityOrdering:
        if self.position == 'before':
            return CapabilityOrdering(wraps=[RepoContext])
        return CapabilityOrdering(wrapped_by=[RepoContext])

    async def for_run(self, ctx: RunContext[AgentDepsT]) -> _InheritedExtraSources[AgentDepsT]:
        run = replace_no_init(self)
        run._context_files = None
        run._data_parts = []
        run._pending_data = set()
        run._data_compaction = None
        run._cached_working_dir = None
        run._resolved_sources = None
        run._loaded_file_labels = ()
        return run

    async def before_run(self, ctx: RunContext[AgentDepsT]) -> None:
        if not ctx.workspace.attached:
            return
        workspace = ctx.workspace
        working_dir = Path(await workspace.working_dir())
        self._cached_working_dir = working_dir
        symlink_roots = await _resolve_symlink_roots(workspace, self.autoload_symlink_roots)
        resolved_extras = await resolve_extra_sources(
            workspace, working_dir, self.sources, self.filenames, autoload_symlink_roots=symlink_roots
        )
        extra_paths = [
            extra.source_path for extra in resolved_extras if not extra.source_path.is_relative_to(working_dir)
        ]
        autoload_view = _autoload_view(workspace, working_dir, None, symlink_roots, extra_paths)
        if self.source_authorities:
            autoload_view = AuthorityWorkspace(
                autoload_view, authority='operator', path_authority=dict(self.source_authorities)
            )
        covered = await _covered_extra_sources(ctx.root_capability, workspace, working_dir)
        cap_rank = _AUTHORITY_RANK[self._effective_authority]
        uncovered = [
            extra
            for extra in resolved_extras
            if covered.get((extra.target, extra.position), -1)
            < min(cap_rank, _AUTHORITY_RANK[await autoload_view.authority_of(extra.label.as_posix())])
        ]
        if not uncovered:
            return

        async def authority_of(path: Path) -> Authority:
            return await autoload_view.authority_of(path.as_posix())

        discovered, _, accepted = await discover_autoload_files(
            workspace,
            working_dir,
            None,
            self.filenames,
            resolved_extras=uncovered,
            include_walk_up=False,
            autoload_symlink_roots=symlink_roots,
            authority_of=authority_of,
        )
        self._resolved_sources = tuple(accepted)
        self._loaded_file_labels = tuple(context_file_label(item.file.path, working_dir) for item in discovered)
        self._context_files = []
        for item in discovered:
            context_file = item.file
            if item.authority == 'operator':
                self._context_files.append(context_file)
            else:
                self._data_parts.append(
                    ContextFilePart(
                        content=context_file_part_content(context_file),
                        source=await WorkspaceSource.from_workspace(autoload_view, context_file.path.as_posix()),
                        path=context_file_label(context_file.path, working_dir),
                        directory=str(context_file.directory),
                    )
                )

    def get_instructions(self) -> Callable[[RunContext[AgentDepsT]], str | None]:
        def instructions(_ctx: RunContext[AgentDepsT]) -> str | None:
            if not self._context_files:
                return None
            assert self._cached_working_dir is not None, '`before_run` resolves it before loading files'
            return render_context_files(self._context_files, relative_to=self._cached_working_dir)

        return instructions

    def _collect_instructions(self) -> list[SourcedInstruction[AgentDepsT]]:
        suffix = '' if self.slot == 0 else f'_{self.slot}'
        return append_on_change_by_default(
            super()._collect_instructions(), key=f'repo_context_inherited_{self.position}{suffix}'
        )

    async def before_model_request(
        self, ctx: RunContext[AgentDepsT], request_context: ModelRequestContext
    ) -> ModelRequestContext:
        if not self._data_parts:
            return request_context
        self._data_compaction = _sync_and_enqueue_data_parts(
            ctx, self._data_parts, self._pending_data, self._data_compaction
        )
        return request_context

    @classmethod
    def get_serialization_name(cls) -> str | None:
        return None


def _unwrapped_capabilities(root: AbstractCapability[Any]) -> list[tuple[AbstractCapability[Any], Authority]]:
    raw: list[AbstractCapability[Any]] = []
    root.apply(raw.append)
    unwrapped: list[tuple[AbstractCapability[Any], Authority]] = []
    for capability in raw:
        # `WrapperCapability._effective_authority` already lowers across the whole wrapper chain.
        authority = capability._effective_authority  # pyright: ignore[reportPrivateUsage]
        # `WrapperCapability.apply` stands in for a single wrapped leaf (including `ResolvedDynamicCapability`).
        while isinstance(capability, WrapperCapability):
            capability = capability.wrapped
        unwrapped.append((capability, authority))
    return unwrapped


def _repo_context_inheritance(
    capability: RepoContext[Any],
) -> tuple[tuple[tuple[ContextSource, Authority], ...], tuple[str | Path, ...]]:
    resolved_sources = capability._resolved_extra_sources  # pyright: ignore[reportPrivateUsage]
    resolved_roots = capability._resolved_symlink_roots  # pyright: ignore[reportPrivateUsage]
    sources: tuple[tuple[ContextSource, Authority], ...] = (
        resolved_sources
        if resolved_sources is not None
        else tuple((source, 'operator') for source in capability._extra_sources)  # pyright: ignore[reportPrivateUsage]
    )
    roots: tuple[str | Path, ...] = (
        resolved_roots if resolved_roots is not None else tuple(capability.autoload_symlink_roots)
    )
    return sources, roots


def _carrier_sources(capability: _InheritedExtraSources[Any]) -> tuple[tuple[ContextSource, Authority], ...]:
    resolved = capability._resolved_sources  # pyright: ignore[reportPrivateUsage]
    if resolved is not None:
        return resolved
    caps: dict[str, Authority] = dict(capability.source_authorities)
    return tuple((source, caps.get(workspace_path(Path(source.path)), 'operator')) for source in capability.sources)


def _merge_source_caps(
    entries: Sequence[tuple[ContextSource, Authority]],
) -> tuple[tuple[ContextSource, ...], tuple[tuple[str, Authority], ...]]:
    sources = tuple(dict.fromkeys(source for source, _ in entries))
    caps: dict[str, Authority] = {}
    for source, level in entries:
        if level != 'operator':
            key = workspace_path(Path(source.path))
            caps[key] = min(caps.get(key, level), level, key=_AUTHORITY_RANK.__getitem__)
    return sources, tuple(caps.items())


def inherited_extra_sources(ctx: RunContext[AgentDepsT]) -> list[AbstractCapability[AgentDepsT]]:
    """Return capabilities carrying the parent run's `RepoContext.extra_sources` into a child run.

    Interim: a general hook for capabilities to pass themselves on to child runs (#13135) replaces this.
    """
    root = ctx.root_capability
    if root is None:
        return []
    by_bucket: dict[
        tuple[Literal['before', 'after'], Authority, tuple[str, ...], tuple[str | Path, ...]],
        list[tuple[ContextSource, Authority]],
    ] = {}
    for capability, authority in _unwrapped_capabilities(root):
        if isinstance(capability, RepoContext) and capability.autoload_instructions and capability.extra_sources:
            sources, roots = _repo_context_inheritance(capability)
            cap_filenames = tuple(capability.filenames)
            for source, level in sources:
                by_bucket.setdefault((source.position, authority, cap_filenames, roots), []).append((source, level))
        elif isinstance(capability, _InheritedExtraSources):
            key = (capability.position, authority, capability.filenames, capability.autoload_symlink_roots)
            by_bucket.setdefault(key, []).extend(_carrier_sources(capability))
    inherited: list[AbstractCapability[AgentDepsT]] = []
    slots: dict[Literal['before', 'after'], int] = {'before': 0, 'after': 0}
    for (position, authority, filenames, symlink_roots), entries in by_bucket.items():
        slot = slots[position]
        slots[position] = slot + 1
        sources, source_authorities = _merge_source_caps(entries)
        carrier = _InheritedExtraSources[AgentDepsT](
            sources=sources,
            position=position,
            filenames=filenames,
            autoload_symlink_roots=symlink_roots,
            slot=slot,
            source_authorities=source_authorities,
        )
        inherited.append(carrier if authority == 'operator' else carrier.with_authority(authority))
    return inherited


async def _record_covered_sources(
    capability: RepoContext[Any],
    cap_authority: Authority,
    workspace: Workspace,
    working_dir: Path,
    covered: dict[tuple[Path, Literal['before', 'after']], int],
) -> None:
    symlink_roots = await _resolve_symlink_roots(workspace, capability.autoload_symlink_roots)
    resolved = await resolve_extra_sources(
        workspace,
        working_dir,
        capability._extra_sources,  # pyright: ignore[reportPrivateUsage]
        capability.filenames,
        autoload_symlink_roots=symlink_roots,
    )
    extra_paths = [extra.source_path for extra in resolved if not extra.source_path.is_relative_to(working_dir)]
    autoload_view = _autoload_view(workspace, working_dir, None, symlink_roots, extra_paths)
    cap_rank = _AUTHORITY_RANK[cap_authority]
    for extra in resolved:
        level = await autoload_view.authority_of(extra.label.as_posix())
        if extra.requires_operator_authority and level != 'operator':
            continue
        key = (extra.target, extra.position)
        covered[key] = max(covered.get(key, -1), min(cap_rank, _AUTHORITY_RANK[level]))


async def _covered_extra_sources(
    root: AbstractCapability[Any] | None, workspace: Workspace, working_dir: Path
) -> dict[tuple[Path, Literal['before', 'after']], int]:
    if root is None:
        return {}
    covered: dict[tuple[Path, Literal['before', 'after']], int] = {}
    for capability, cap_authority in _unwrapped_capabilities(root):
        if isinstance(capability, RepoContext) and capability.autoload_instructions and capability.extra_sources:
            await _record_covered_sources(capability, cap_authority, workspace, working_dir, covered)
    return covered


async def _resolve_symlink_roots(workspace: Workspace, roots: Sequence[str | Path]) -> list[Path]:
    if not roots:
        return []
    if not isinstance(innermost_backend(workspace), (SupportsRealpath, SupportsCommands)):
        raise UserError(
            '`RepoContext.autoload_symlink_roots` requires a workspace backend implementing '
            '`SupportsRealpath` or `SupportsCommands` to resolve symlinks safely.'
        )
    return [Path(await workspace.realpath(workspace_path(Path(root)))) for root in roots]


def _autoload_view(
    workspace: Workspace,
    working_dir: Path,
    top: Path | None,
    symlink_roots: Sequence[Path],
    extra_paths: Sequence[Path] = (),
) -> Workspace:
    """`workspace` as autoload reads it, with walk-up ancestors, authorized link roots, and extra sources inside it.

    `authority_of` puts a path outside the working directory at `'none'` unless a `path_authority` entry covers it.
    Autoload reads an ancestor's file, a link's target in an authorized root, or an extra source outside the working
    directory at the level of the entry covering it, if any, and otherwise at the workspace's own level, so a plain
    workspace loads them as before, and one lowered with `authority='none'` lowers them too. Naming those paths at
    `'operator'` in a wrapper does that: the wrapper never raises a level, so every path keeps the lowest level any
    of the workspace's own layers gives it.
    """
    paths = [root.as_posix() for root in symlink_roots]
    if top is not None and top != working_dir and working_dir.is_relative_to(top):
        paths.append(top.as_posix())
    paths.extend(path.as_posix() for path in extra_paths)
    if not paths:
        return workspace
    return AuthorityWorkspace(workspace, authority='operator', path_authority=dict.fromkeys(paths, 'operator'))


def _sync_and_enqueue_data_parts(
    ctx: RunContext[Any],
    parts: Sequence[ContextFilePart],
    pending: set[tuple[str, str]],
    last_compaction: CompactionPart | None,
) -> CompactionPart | None:
    compaction = _latest_compaction(ctx.messages)
    if compaction is not last_compaction:
        # Whatever was enqueued before this compaction may not survive it.
        pending.clear()
    latest = _latest_context_files(ctx.messages)
    for part in parts:
        key = (part.directory, part.path)
        if latest.get(key) == part.content:
            pending.discard(key)
        # Enqueued parts land in the request being sent, so one is only still pending when this hook runs
        # again for that same request, as after an earlier hook's retry.
        elif key not in pending:  # pragma: no branch
            pending.add(key)
            ctx.enqueue(part)
    return compaction


def _latest_context_files(messages: Sequence[ModelMessage]) -> dict[tuple[str, str], str]:
    """The text of the latest `ContextFilePart` for each `(directory, path)` in the post-compaction window."""
    return {
        (part.directory, part.path): part.content
        for message in post_compaction_window(messages)
        if isinstance(message, ModelRequest)
        for part in message.parts
        if isinstance(part, ContextFilePart)
    }


def _latest_compaction(messages: Sequence[ModelMessage]) -> CompactionPart | None:
    for message in reversed(messages):
        for part in reversed(message.parts):
            if isinstance(part, CompactionPart):
                return part
    return None


def _notes_in_window(messages: Sequence[ModelMessage]) -> list[tuple[str, str | None, str | None]]:
    """The directory, path, and inlined contents of each note in the post-compaction window, oldest first."""
    return [
        note
        for message in post_compaction_window(messages)
        if isinstance(message, ModelRequest)
        for part in message.parts
        for note in _notes(part)
    ]


def _notes(part: ModelRequestPart) -> Iterator[tuple[str, str | None, str | None]]:
    """The directory, path, and inlined contents of each note in `part`, if `part` holds one.

    A note is a `ContextFilePart`, which inlines its content, or a `ContextFilePathPart`, or, in a history an earlier
    version saved, user-channel text carrying the nested-note `origin` metadata, counted as inlining nothing.
    """
    if isinstance(part, ContextFilePart):
        yield part.directory, part.path, part.content
    elif isinstance(part, ContextFilePathPart):
        yield part.directory, None, None
    elif isinstance(part, UserPromptPart) and not isinstance(part.content, str):
        for item in part.content:
            if isinstance(item, TextContent) and (directory := _legacy_note_directory(item.metadata)) is not None:
                yield directory, None, None


def _legacy_note_directory(metadata: object) -> str | None:
    if not is_str_dict(metadata) or metadata.get('origin') != _NESTED_NOTE_ORIGIN:
        return None
    directory = metadata.get('directory')
    return directory if isinstance(directory, str) else None
