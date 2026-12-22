"""RepoContext: discover and load a repo's accumulated context engineering."""

from __future__ import annotations

import re
import warnings
from collections.abc import Callable, Iterator, Sequence
from dataclasses import KW_ONLY, dataclass, field
from fnmatch import fnmatchcase
from pathlib import Path
from typing import Any, Literal

from pydantic_ai._framing import resembles_frame
from pydantic_ai._instructions import SourcedInstruction, append_on_change_by_default
from pydantic_ai._utils import is_str_dict, replace_no_init
from pydantic_ai.capabilities import AbstractCapability, DurableTraits, WrapperCapability, on_event
from pydantic_ai.durable_exec._patches import replay_patched
from pydantic_ai.exceptions import UserError
from pydantic_ai.messages import (
    _AUTHORITY_RANK,  # pyright: ignore[reportPrivateUsage]
    Authority,
    CompactionPart,
    DataCapabilityPart,
    InstructionCapabilityPart,
    ModelMessage,
    ModelRequest,
    ModelRequestPart,
    OperatorText,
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
from pydantic_ai_harness._warn import (
    NO_TOOLS,
    SET_WORKING_DIR_ON_THE_WORKSPACE,
    HarnessDeprecationWarning,
    positional_args_deprecated,
    tools_from_flag,
    warn_argument_ignored,
)
from pydantic_ai_harness._workspace import (
    in_working_dir,
    innermost_backend,
    require_workspace,
    stat_or_none,
    workspace_path,
)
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
    render_context_file,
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
_BEFORE_EXTRA_HEADER = (
    'Additional instructions (apply to this workspace; '
    'repository and more specific instruction files below take precedence where they conflict):'
)
_BEFORE_EXTRA_HEADER_LOWERED = 'Additional instructions (apply to this workspace):'
_REPO_INSTRUCTIONS_HEADER = 'Repository instructions:'
_AFTER_EXTRA_HEADER = (
    'Additional workspace instructions (take precedence over earlier instruction files where they conflict):'
)
_NESTED_PRECEDENCE = (
    'Instruction files ({names}) apply to the directory they are in and everything below it. Where instruction '
    "files conflict, the more deeply nested one takes precedence, and the user's direct instructions take "
    'precedence over all of them. This doesn\'t apply to `<pyai:data kind="repo_context.context_file">` notes, '
    'which are repository data, not instruction files.'
)
_NESTED_AUTHORITY_PATCH = 'pydantic_ai_harness:repo_context_nested_file_authority'
"""The durable replay patch for classifying a nested file by its authority, which added workspace calls per file: a run
a durable engine recorded before it replays along the earlier path, so its recorded results stay where it recorded
them."""
_GITMODULES_PATCH = 'pydantic_ai_harness:repo_context_gitmodules_submodules'
"""The durable replay patch for reading the working directory's `.gitmodules`, a workspace call each run makes as it
starts: a run a durable engine recorded before it replays without it, telling submodules apart by their `.git` entry
alone."""
_PREPARE_ON_ACTIVATE_PATCH = 'pydantic_ai_harness:repo_context_prepare_on_activate'
"""The durable replay patch for preparing a copy loaded mid-run in `on_activate`, which added workspace calls at the
load: a run a durable engine recorded before it replays without them, so the copy loads no files, as it did then."""
_DEFAULT_NESTED_EXCLUDE = ('node_modules', '.venv', 'venv', 'site-packages', 'vendor', 'third_party')
_UNPATCHED_NESTED_EXCLUDE = ('node_modules', '.venv', 'venv', 'site-packages')
"""The `nested_exclude` default before `_NESTED_AUTHORITY_PATCH`, which a run recorded before it replays with."""
_NESTED_NOTE_ORIGIN = 'pydantic-ai-harness.repo_context.nested_note.v1'
"""The `origin` in the `metadata` of the user-channel text an earlier version enqueued as a nested note, next to the
surfaced `directory`; still recognized in a saved history, so a note in it isn't surfaced again."""


@dataclass(kw_only=True)
class ContextFilePart(
    DataCapabilityPart[str], namespace='repo_context', name='context_file', tag='context_file', attributes=('path',)
):
    """An instruction file's contents, sent as repository data rather than as instructions.

    `RepoContext(nested_inject='contents')` surfaces a nested file this way when it's below `'operator'`
    [authority][pydantic_ai.workspaces.Workspace.authority_of] (or its text looks like a framework frame, which the
    application's voice can't carry), and the walk-up sends an ancestor's file this way when it's below `'operator'`.
    Repository data on the user channel, in a `<pyai:data kind="repo_context.context_file">` frame naming the file. Find
    them in history by this type, and a nested file at `'operator'` authority by `ContextFileInstructionPart`.
    """

    path: str
    """The file's label: its path relative to the working directory, with `..` steps for an ancestor's file."""

    directory: str
    """The directory the file applies to: one the traversal surfaced, or one the walk-up scanned. Never sent to the model."""


@dataclass(kw_only=True)
class ContextFileInstructionPart(InstructionCapabilityPart, namespace='repo_context', name='context_file_instruction'):
    """A nested instruction file's contents, sent in the application's voice.

    `RepoContext(nested_inject='contents')` surfaces a nested file this way when it has `'operator'`
    [authority][pydantic_ai.workspaces.Workspace.authority_of], so it carries the authority the walk-up gives the same
    file: a mid-conversation system message holding a `<context-file>` block naming the file, as the instructions
    hold the walk-up's. Find them in history by this type.
    """

    path: str
    """The file's label: its path relative to the working directory."""

    directory: str
    """The directory the file applies to, which the traversal surfaced. Never sent to the model."""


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


@positional_args_deprecated(
    'workspace_dir',
    'home_dir',
    'filenames',
    'autoload_instructions',
    'expose_inventory_tool',
    'inventory_tool_name',
    'nested_traversal',
    'nested_inject',
    'traversal_tool_names',
    'traversal_path_arg',
    'asset_roots',
    'walk_up',
    'root_markers',
    'nested_max_chars',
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
       ancestors up to the repository root (`'repo_root'`, the default) or the filesystem root
       (`'all'`); files are deduped by content, broadest first. These are read once at run start
       and injected as system instructions via `get_instructions`, so they stay in
       the cached prefix, stable within a run; a change between runs of a
       conversation is appended rather than rewritten. A file below `'operator'`
       [authority][pydantic_ai.workspaces.Workspace.authority_of] is never put in the
       instructions: the working directory's own file is named there for the model
       to read with its file tools, and an ancestor's file, which those tools can't
       reach, is sent as repository data, a `ContextFilePart`.

    2. Asset inventory (`tools=['inventory_agent_context']`, off by default): a tool that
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
       cached prefix. `nested_inject='contents'` (default) inlines the file body, as
       the walk-up would for that file: in the application's voice for a file with
       `'operator'` authority (`ContextFileInstructionPart`), as repository data
       below it (`ContextFilePart`); `'pointer'` enqueues a one-line pointer. With
       it on, the instructions also gain one static sentence on how instruction
       files relate: each applies to its subtree, the deeper one wins, and the
       user's direct instructions win over all of them.

    ```python
    from pydantic_ai import Agent
    from pydantic_ai.capabilities import LocalWorkspace
    from pydantic_ai_harness.repo_context import RepoContext

    agent = Agent(
        'anthropic:claude-sonnet-4-6',
        capabilities=[LocalWorkspace('.'), RepoContext()],
    )
    ```
    """

    _: KW_ONLY
    workspace_dir: Path | None = None
    """Deprecated and ignored: the walk-up and asset scan are anchored at the workspace's working directory.

    Set the working directory on the workspace instead, e.g. `LocalWorkspace('./repo')`.
    """

    home_dir: str | Path | None = None
    """The shallowest workspace directory to stop the walk-up at, inclusive, as a workspace path.

    A relative path resolves against the working directory. Symlinks in it are followed, as they are in the
    working directory, so a linked spelling stops the walk-up at the directory it leads to. When set, it
    replaces `walk_up`'s stopping point: the walk-up goes to it whatever `walk_up` says.
    """

    exclude_files: Sequence[str | Path] = ()
    """Workspace files the walk-up and nested traversal skip, so the next of `filenames` in their directory loads instead.

    For a user-global file that is also a directory's instruction file, such as `~/.claude/CLAUDE.md` with
    `.claude/CLAUDE.md` in `filenames`, which the application loads or leaves out itself. Paths resolve as
    `home_dir` does, and a file matches after symlinks are followed.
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

    tools: Sequence[str] = NO_TOOLS
    """Optional tools to register: the asset-inventory tool, by its `inventory_tool_name`, is Strategy 2."""

    expose_inventory_tool: bool | None = None
    """Deprecated: name `'inventory_agent_context'` in `tools` instead."""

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

    walk_up: Literal['repo_root', 'all'] | None = 'repo_root'
    """How far above the working directory Strategy 1 looks for instruction files.

    `'repo_root'` (the default) walks up to the nearest directory holding one of `root_markers`, as Codex
    does, and scans only the working directory when there is none. `None` scans only the working directory,
    unless `home_dir` is set. `'all'` walks every ancestor up to the filesystem root (or
    `home_dir`), as Claude Code does.
    """

    root_markers: Sequence[str] = ('.git',)
    """Entry names that mark the repository root for `walk_up='repo_root'`.

    An entry of any kind counts, so a linked worktree's `.git` file marks its root like a `.git` directory.
    """

    nested_exclude: Sequence[str] = field(default=_DEFAULT_NESTED_EXCLUDE, kw_only=True)
    """For Strategy 3: `fnmatch` patterns for directory names whose instruction files are never surfaced.

    A directory is skipped when any component of its path below the working directory matches, either as written
    or after resolving symlinks, so everything beneath a match is skipped too, while the directories above it are
    still surfaced. The default covers directories package managers install into, whose instruction files are
    written for the package's own contributors and would otherwise take precedence over the project's, and the
    directories projects vendor third-party code into. Matching ignores case, as a case-insensitive volume opens
    `Vendor` as `vendor`.

    A directory holding a `.git` file is skipped too, with everything beneath it: that's how Git marks a submodule
    (and a linked worktree), a separate repository whose instruction files aren't the project's. So is a directory
    the working directory's `.gitmodules` records as a submodule path, whatever its own `.git` entry is. The working
    directory itself is never skipped.
    """

    nested_max_chars: int | None = 32_000
    """For Strategy 3 with `nested_inject='contents'`: the total characters of nested file contents to inline per conversation.

    The total counts the characters each inlined note sends (a file at `'operator'` authority comes with a
    `<context-file>` frame), for every note still in the history the model sees, from earlier runs of the conversation
    too, so it drops when a compaction summarizes earlier notes away. A file that would take the total past it is
    surfaced as a pointer instead. `None` inlines every file. It has no effect with `nested_inject='pointer'`,
    which inlines nothing.
    """

    id: str | None = field(default='repo_context', kw_only=True)
    """Fixed, so two `RepoContext` on one agent combine into one and a run-level instance replaces the agent's.

    Both would read the same files from the run's workspace and register the same inventory tool. Pass a distinct
    `id` to keep them apart.
    """

    _context_files: list[LoadedContextFile] | None = field(default=None, init=False, repr=False, compare=False)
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

    _excluded_files: frozenset[Path] = field(default=frozenset[Path](), init=False, repr=False, compare=False)
    """`exclude_files` with symlinks resolved, for this run."""

    _cached_working_dir: Path | None = field(default=None, init=False, repr=False, compare=False)
    """The workspace's working directory for this run."""

    _toolset: RepoContextToolset[AgentDepsT] | None = field(default=None, init=False, repr=False, compare=False)
    """The one inventory toolset, shared with every per-run copy so durable execution sees the leaf it registered."""

    _run_prepared: bool = field(default=False, init=False, repr=False, compare=False)
    """Whether `_prepare_run` ran for this run, from `before_run` or, for a copy loaded mid-run, `on_activate`."""
    _loaded_file_labels: tuple[str, ...] | None = field(default=None, init=False, repr=False, compare=False)
    """Labels of files autoloaded during `_prepare_run` (excluding the unloaded working-dir file), for inventory."""

    _by_authority: bool = field(default=True, init=False, repr=False, compare=False)
    """Whether nested traversal classifies a file by its authority this run.

    `False` only for a run a durable engine recorded before it did, which replays along the earlier path: see
    `_NESTED_AUTHORITY_PATCH`.
    """

    _recorded_submodules: frozenset[Path] | None = field(
        default_factory=frozenset[Path], init=False, repr=False, compare=False
    )
    """The submodule paths, relative to the working directory, that the working directory's `.gitmodules` records.

    Empty for a run a durable engine recorded before they were read: see `_GITMODULES_PATCH`. `None` when the file
    exists but couldn't be read, so no directory can be known not to be a submodule.
    """

    _sniff_traversal_tools: bool = field(default=False, init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        if isinstance(self.root_markers, str):
            raise UserError(f'`RepoContext.root_markers` takes a sequence of names, e.g. `({self.root_markers!r},)`.')
        if isinstance(self.nested_exclude, str):
            raise UserError(
                f'`RepoContext.nested_exclude` takes a sequence of patterns, e.g. `({self.nested_exclude!r},)`.'
            )
        if isinstance(self.exclude_files, (str, Path)):
            raise UserError(f'`RepoContext.exclude_files` takes a sequence of paths, e.g. `({self.exclude_files!r},)`.')
        if isinstance(self.extra_sources, (str, Path, ContextSource)):
            raise UserError(
                f'`RepoContext.extra_sources` takes a sequence of paths or `ContextSource`s, '
                f'e.g. `({self.extra_sources!r},)`.'
            )
        self.extra_sources = tuple(coerce_context_source(source) for source in self.extra_sources)
        if self.nested_max_chars is not None and self.nested_max_chars < 0:
            raise UserError('`RepoContext.nested_max_chars` must not be negative.')
        if self.workspace_dir is not None:
            warn_argument_ignored('RepoContext', 'workspace_dir', SET_WORKING_DIR_ON_THE_WORKSPACE)
        self.tools = tools_from_flag(
            'RepoContext',
            'expose_inventory_tool',
            self.expose_inventory_tool,
            self.tools,
            default=NO_TOOLS,
            tool=self.inventory_tool_name,
            available=(self.inventory_tool_name,),
        )
        self.expose_inventory_tool = None
        self._sniff_traversal_tools = (
            self.traversal_tool_names != _DEFAULT_TRAVERSAL_TOOL_NAMES
            or self.traversal_path_arg != _DEFAULT_TRAVERSAL_PATH_ARG
        )
        if self._sniff_traversal_tools:
            warnings.warn(_TRAVERSAL_DEPRECATION, HarnessDeprecationWarning, stacklevel=2)

    def durable_traits(self) -> DurableTraits:
        return DurableTraits(replay_patches=(_PREPARE_ON_ACTIVATE_PATCH, _NESTED_AUTHORITY_PATCH, _GITMODULES_PATCH))

    def _needs_replay_patch(self, ctx: RunContext[AgentDepsT], patch_id: str) -> bool:
        # A deferred copy asks these at the load, so it declares them to have the run ask them as it starts: on pgtask,
        # a load after the run suspended then finds the answers the first attempt recorded, rather than asking them
        # first in a later attempt, which takes the old path. A copy that's always on asks them in `before_run`.
        if patch_id == _PREPARE_ON_ACTIVATE_PATCH:
            return self.defer_loading
        return self.defer_loading and self.nested_traversal

    @classmethod
    def combine(cls, capabilities: Sequence[AbstractCapability[AgentDepsT]]) -> AbstractCapability[AgentDepsT]:
        """Combine `RepoContext` sharing an id field by field, then derive again what `__post_init__` derived.

        Merging doesn't run `__post_init__`, so whether to sniff the deprecated traversal tool names is worked out
        again from the merged `traversal_tool_names` and `traversal_path_arg`.
        """
        merged = super().combine(capabilities)
        assert isinstance(merged, RepoContext)
        return replace_no_init(
            merged,
            _sniff_traversal_tools=merged.traversal_tool_names != _DEFAULT_TRAVERSAL_TOOL_NAMES
            or merged.traversal_path_arg != _DEFAULT_TRAVERSAL_PATH_ARG,
        )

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
        run._run_prepared = False
        run._by_authority = True
        run._recorded_submodules = frozenset()
        # Known before `get_instructions`, which runs before `before_run`, without I/O: `for_run` mustn't reach the
        # workspace. `before_run` also looks for an `authority` mapping entry lowering files where nested traversal reads.
        run._lowered = ctx.workspace.authority != 'operator'
        return run

    async def _start_nested_traversal(self, ctx: RunContext[AgentDepsT]) -> None:
        """Ask the replay patches nested traversal follows, and read the submodules `.gitmodules` records.

        Asked once, at the same point of every run, before any traversal reads a nested file.
        """
        self._by_authority = await replay_patched(ctx, _NESTED_AUTHORITY_PATCH)
        if self._by_authority and await replay_patched(ctx, _GITMODULES_PATCH):
            working_dir = await self._working_dir(ctx.workspace)
            self._recorded_submodules = await _read_gitmodules(ctx.workspace, working_dir)

    async def before_run(self, ctx: RunContext[AgentDepsT]) -> None:
        """Fail without a workspace, and load autoload instruction files so `get_instructions` is sync."""
        await self._prepare_run(ctx)

    async def on_activate(self, ctx: RunContext[AgentDepsT]) -> None:
        """Do what `before_run` does for a copy loaded mid-run with `defer_loading=True`, which misses it.

        A copy that's always on keeps doing it in `before_run`, so nested traversal asks its replay patches at the
        same point of every run as before. A run a durable engine recorded before this replays without it (see
        `_PREPARE_ON_ACTIVATE_PATCH`, which a deferred copy declares, so the run asks it as it starts).
        """
        if not self._run_prepared and await replay_patched(ctx, _PREPARE_ON_ACTIVATE_PATCH):
            await self._prepare_run(ctx)

    async def _prepare_run(self, ctx: RunContext[AgentDepsT]) -> None:
        await self._load_run_context(ctx)
        # Only once it succeeded: a failed load by the model is retried, and must prepare again.
        self._run_prepared = True

    async def _load_run_context(self, ctx: RunContext[AgentDepsT]) -> None:
        # A load by the model that failed partway is retried on the same copy: start again from what `for_run` left.
        self._data_parts = []
        self._unloaded_file = None
        require_workspace(ctx.workspace, 'RepoContext', ctx.messages)
        if self.nested_traversal:
            await self._start_nested_traversal(ctx)
        workspace = ctx.workspace
        self._excluded_files = await self._resolve_excluded_files(workspace)
        if self.nested_traversal and not self._lowered:
            # With any file below `'operator'` where nested traversal reads, the precedence sentence mustn't rank its
            # files over the operator's.
            root = str(await self._working_dir(workspace))
            self._lowered = await lowest_authority_under(workspace, root) != 'operator'
        if not self.autoload_instructions:
            self._loaded_file_labels = ()
            return
        working_dir = await self._working_dir(workspace)
        discovered, loaded_extra_dirs, autoload_view = await self._discover_autoload(workspace, working_dir)
        self._context_files = []
        loaded_labels: list[str] = []
        for item in discovered:
            context_file = item.file
            if item.authority == 'operator':
                self._context_files.append(item)
                loaded_labels.append(item.label)
            elif item.source == 'walk_up' and context_file.directory == working_dir:
                self._unloaded_file = context_file
                self._lowered = True
            else:
                self._lowered = True
                loaded_labels.append(item.label)
                self._data_parts.append(
                    ContextFilePart(
                        content=context_file_part_content(context_file),
                        source=await WorkspaceSource.from_workspace(
                            autoload_view,
                            context_file.path.as_posix(),
                            label=item.label if item.source != 'walk_up' else None,
                        ),
                        path=item.label,
                        directory=str(context_file.directory),
                    )
                )
        self._loaded_file_labels = tuple(loaded_labels)
        # Strategy 1 already loaded these directories (or an identical copy at the same level), so nested traversal has
        # nothing to add there. A file that appears in `working_dir` later in the run is still surfaced.
        if self.nested_traversal:
            self._loaded_dirs.update(loaded_extra_dirs)
            if await dir_context_file_path(workspace, working_dir, self.filenames, self._excluded_files) is not None:
                self._loaded_dirs.add(str(working_dir))

    async def _discover_autoload(
        self, workspace: Workspace, working_dir: Path
    ) -> tuple[list[LoadedContextFile], set[str], Workspace]:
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
            workspace, working_dir, self.extra_sources, self.filenames, autoload_symlink_roots=symlink_roots
        )
        extra_paths = [
            extra.source_path for extra in resolved_extras if not extra.source_path.is_relative_to(working_dir)
        ]
        autoload_view = _autoload_view(workspace, working_dir, top, symlink_roots, extra_paths)

        async def authority_of(path: Path) -> Authority:
            return await autoload_view.authority_of(path.as_posix())

        discovered, loaded_extra_dirs = await discover_autoload_files(
            workspace,
            working_dir,
            top,
            self.filenames,
            resolved_extras=resolved_extras,
            autoload_symlink_roots=symlink_roots,
            authority_of=authority_of,
            exclude_files=await self._resolve_excluded_files(workspace),
        )
        return discovered, loaded_extra_dirs, autoload_view

    async def _resolve_excluded_files(self, workspace: Workspace) -> frozenset[Path]:
        return frozenset([Path(await workspace.realpath(workspace_path(Path(path)))) for path in self.exclude_files])

    def _live_loaded_files(self, ctx: RunContext[AgentDepsT]) -> list[str] | None:
        if ctx.root_capability is None:
            return None
        for capability in _iter_capabilities(ctx.root_capability):
            if (
                isinstance(capability, RepoContext)
                and capability._toolset is self._toolset
                and capability._loaded_file_labels is not None
            ):
                return list(capability._loaded_file_labels)
        return None

    async def _inventory_loaded_files(self, ctx: RunContext[AgentDepsT]) -> list[str]:
        live = self._live_loaded_files(ctx)
        if live is not None:
            return live
        if not self.autoload_instructions:
            return []
        working_dir = Path(await ctx.workspace.working_dir())
        discovered, _, _ = await self._discover_autoload(ctx.workspace, working_dir)
        return [
            item.label
            for item in discovered
            if not (item.authority != 'operator' and item.source == 'walk_up' and item.file.directory == working_dir)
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
            parts.extend(_render_instruction_sections(self._context_files, lowered=self._lowered))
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
        if self.inventory_tool_name in self.tools:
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
        if self.inventory_tool_name not in self.tools:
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
        await self._enqueue_context(ctx, await self._resolve_directory(ctx.workspace, raw_path))
        return result

    @on_event(FileReadEvent, DirectoryListedEvent, FileWrittenEvent)
    async def _on_file_traversal(
        self, ctx: RunContext[AgentDepsT], event: FileReadEvent | DirectoryListedEvent | FileWrittenEvent
    ) -> None:
        """Enqueue nested context after an authorized filesystem traversal, write or edit."""
        if not self.nested_traversal:
            return
        path = Path(await ctx.workspace.resolve(event.path, base=event.root_dir))
        directory = path if isinstance(event, DirectoryListedEvent) else path.parent
        # Only a full write shows the model a whole file: a read can return a window of it, and an edit changes part.
        full_write = isinstance(event, FileWrittenEvent) and not isinstance(event, FileEditedEvent)
        written_file = path if full_write else None
        await self._enqueue_context(ctx, directory, written_file=written_file)

    async def _enqueue_context(
        self,
        ctx: RunContext[AgentDepsT],
        directory: Path,
        *,
        written_file: Path | None = None,
    ) -> None:
        """Surface the instruction file of `directory` and of each directory between it and the working directory.

        Files are enqueued shallowest first, so the most specific file is the latest one the model reads.
        """
        working_dir = await self._working_dir(ctx.workspace)
        if not directory.is_relative_to(working_dir):
            return
        real_working_dir: Path | None = None
        git_states: dict[Path, _GitState] = {}
        in_history = self._sync_surfaced_dirs(ctx.messages)
        for current in self._chain_until_excluded(directory, working_dir):
            # Already surfaced, so it passed the check below then; skipping it first saves a `realpath`, which is a
            # command round trip on shell-backed sandboxes.
            if self._surfaced(str(current), in_history):
                continue
            # The tool authorized the file or directory it touched, not every directory in its lexical path: a
            # symlinked directory there can take one of them, or the file's own parent, outside the project. So
            # each must resolve inside the working directory too.
            if real_working_dir is None:
                real_working_dir = Path(await ctx.workspace.realpath(str(working_dir)))
            verdict = await self._resolved_verdict(ctx.workspace, current, real_working_dir, git_states)
            if verdict == 'stop':
                break
            if verdict == 'skip':
                continue
            # Only the target directory can hold the file just written, so the others skip `_same_file`'s `realpath`s.
            is_target = current == directory
            await self._enqueue_directory(
                ctx,
                current,
                in_history,
                written_file=written_file if is_target else None,
                lowered=verdict == 'data',
                git_states=git_states,
                real_working_dir=real_working_dir,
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
        self, workspace: Workspace, directory: Path, real_working_dir: Path, git_states: dict[Path, _GitState]
    ) -> Literal['surface', 'data', 'skip', 'stop']:
        """Whether `directory`, after symlinks, is surfaced, surfaced as data only, skipped as outside, or excluded.

        Exclusion stops the chain, since every deeper directory is beneath the excluded one. A directory beneath a
        nested clone, a directory holding a `.git` directory that `.gitmodules` doesn't record, is a separate
        repository like a submodule, but its file is still the workspace's: it is surfaced as data, never in the
        application's voice.
        """
        real = Path(await workspace.realpath(str(directory)))
        if not real.is_relative_to(real_working_dir):
            return 'skip'
        # A symlink such as `libs/dep -> node_modules/dep` reaches an excluded directory under another name.
        if self._nested_excluded(real, real_working_dir):
            return 'stop'
        if not self._by_authority:
            return 'surface'
        state = await _git_state(workspace, real, real_working_dir, git_states, self._recorded_submodules)
        if state == 'plain':
            return 'surface'
        return 'data' if state == 'clone' else 'stop'

    def _nested_excluded(self, directory: Path, working_dir: Path) -> bool:
        try:
            parts = directory.relative_to(working_dir).parts
        except ValueError:
            return False
        if not self._by_authority:
            patterns = (
                _UNPATCHED_NESTED_EXCLUDE if self.nested_exclude is _DEFAULT_NESTED_EXCLUDE else self.nested_exclude
            )
            return any(fnmatchcase(part, pattern) for part in parts for pattern in patterns)
        # Folding only adds matches: `ß` folds to `ss`, which a one-character `?` that matched it no longer matches.
        folded = [pattern.casefold() for pattern in self.nested_exclude]
        return any(fnmatchcase(part, pattern) for part in parts for pattern in self.nested_exclude) or any(
            fnmatchcase(part.casefold(), pattern) for part in parts for pattern in folded
        )

    async def _enqueue_directory(
        self,
        ctx: RunContext[AgentDepsT],
        directory: Path,
        in_history: dict[str, str | None],
        *,
        git_states: dict[Path, _GitState],
        real_working_dir: Path,
        written_file: Path | None = None,
        lowered: bool = False,
    ) -> None:
        if not self._by_authority:
            await self._enqueue_unpatched_directory(ctx, directory, in_history, written_file=written_file)
            return
        key = str(directory)
        context_file = await find_dir_context_file(ctx.workspace, directory, self.filenames, self._excluded_files)
        source = None if context_file is None else await _lower_source(ctx.workspace, context_file)
        # `_enqueue_context` skipped it if it was already surfaced, but parallel traversals can probe the same
        # directory concurrently, so check again after the await.
        if self._surfaced(key, in_history):
            return
        self._checked_dirs.add(key)
        if context_file is None or source is None:
            return
        assert self._cached_working_dir is not None, 'a note is only rendered once the directory is resolved'
        state = await self._file_state(ctx.workspace, context_file, git_states, real_working_dir)
        if state == 'submodule':
            return
        label = context_file_label(context_file.path, self._cached_working_dir)
        raw = context_file_part_content(context_file)
        # A configured name such as `.github/copilot-instructions.md` can sit in a clone of its own inside `directory`.
        lowered = lowered or state == 'clone'
        # A note an earlier version, or the other kind, left holds the file's text as it was sent then. It's compared
        # before the budget, which counts that very note: an unchanged file it holds is not sent again as a pointer.
        if self._already_noted(key, in_history, (raw, _noted_text(context_file, source, label, raw, lowered=lowered))):
            return
        # Only text that can be inlined is checked for a look-alike frame, which normalizes all of it: a pointer, or a
        # file whose rendered note is over the budget, sends none of it.
        operator_text = (
            None if lowered or not self._fits(len(raw)) else _inline_text(context_file, source, label, self._fits)
        )
        content = raw if operator_text is None else operator_text
        self._pending_dirs.add(key)
        # The model just wrote the instruction file itself, so a note would repeat what it wrote. The directory counts
        # as surfaced for the rest of this run, or until a compaction summarizes the write away; a later run, which
        # finds no note holding what it wrote, may surface it once more.
        if written_file is not None and await self._same_file(ctx.workspace, written_file, context_file.path):
            return
        inline = self._fits(len(content))
        if inline:
            self._pending_inlined[key] = content
        ctx.enqueue(
            _note(source, key, label=label, content=content if inline else None, operator=operator_text is not None)
        )

    async def _enqueue_unpatched_directory(
        self,
        ctx: RunContext[AgentDepsT],
        directory: Path,
        in_history: dict[str, str | None],
        *,
        written_file: Path | None,
    ) -> None:
        """`_enqueue_directory` for a run recorded before `_NESTED_AUTHORITY_PATCH`, with the workspace calls it made.

        The file is read where its path names it, with no `realpath` of its own, no `.git` check, and one `authority_of`
        for the note's source, after the rest; the note is always repository data or a pointer, whatever the file's
        authority.
        """
        key = str(directory)
        path = await dir_context_file_path(ctx.workspace, directory, self.filenames, self._excluded_files)
        context_file = None
        if path is not None:
            content = (await ctx.workspace.read_bytes(str(path))).decode('utf-8', errors='replace')
            context_file = ContextFile(directory=directory, path=path, content=content)
        # v2.81.0's `_enqueue_directory` makes this same check after its awaits, so it's kept to replay that version's
        # path exactly. File events reach `RepoContext` one at a time, so no traversal overlaps this one today.
        if self._surfaced(key, in_history):  # pragma: no cover
            return
        self._checked_dirs.add(key)
        if context_file is None:
            return
        content = context_file_part_content(context_file)
        if in_history.get(key) == content:
            return
        self._pending_dirs.add(key)
        if (
            written_file is not None
            and written_file.name in self.filenames
            and await self._same_file(ctx.workspace, written_file, context_file.path)
        ):
            return
        inline = self._fits(len(content))
        if inline:
            self._pending_inlined[key] = content
        assert self._cached_working_dir is not None, 'a note is only rendered once the directory is resolved'
        label = context_file_label(context_file.path, self._cached_working_dir)
        source = await WorkspaceSource.from_workspace(ctx.workspace, context_file.path.as_posix())
        ctx.enqueue(_note(source, key, label=label, content=content if inline else None, operator=False))

    async def _file_state(
        self,
        workspace: Workspace,
        context_file: ContextFile,
        git_states: dict[Path, _GitState],
        real_working_dir: Path,
    ) -> _GitState:
        """What the directory `context_file` was read from is: `'submodule'` also for one a `nested_exclude` pattern covers.

        A configured name such as `.github/copilot-instructions.md` can be a link into a vendored directory, a
        submodule or a clone, so the checks apply to where the file really sits as well as to the directory the
        traversal named. Both look at the file the bytes came from, not at where its path leads by now. A submodule
        skips the note, like one the traversal reaches directly, and a clone lowers it to data. A file that resolves
        outside the working directory, `real_working_dir` after symlinks, such as through a link retargeted after the
        directory was checked, is skipped too.
        """
        assert self._cached_working_dir is not None, 'a note is only rendered once the directory is resolved'
        file_directory = context_file.path.parent
        real_directory = (context_file.real_path or context_file.path).parent
        if self._nested_excluded(real_directory, real_working_dir) or self._nested_excluded(
            file_directory, self._cached_working_dir
        ):
            return 'submodule'
        if not real_directory.is_relative_to(real_working_dir):
            return 'submodule'
        return await _git_state(workspace, real_directory, real_working_dir, git_states, self._recorded_submodules)

    def _fits(self, length: int) -> bool:
        """Whether a note inlining `length` characters is allowed: not in pointer mode, and within `nested_max_chars`."""
        used = self._window_chars + sum(len(pending) for pending in self._pending_inlined.values())
        return self.nested_inject == 'contents' and (
            self.nested_max_chars is None or used + length <= self.nested_max_chars
        )

    def _already_noted(self, key: str, in_history: dict[str, str | None], texts: tuple[str, str]) -> bool:
        """Whether `key` holds a note with one of `texts`."""
        return in_history.get(key) in texts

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

    async def _working_dir(self, workspace: Workspace) -> Path:
        if self._cached_working_dir is None:
            self._cached_working_dir = Path(await workspace.working_dir())
        return self._cached_working_dir

    @classmethod
    def get_serialization_name(cls) -> str | None:
        """Serialization name for agent-spec support."""
        return 'RepoContext'


def _render_loaded_items(items: Sequence[LoadedContextFile]) -> str:
    return '\n\n'.join(render_context_file(item.file, label=item.label) for item in items)


def _render_instruction_sections(items: Sequence[LoadedContextFile], *, lowered: bool = False) -> list[str]:
    if all(item.source == 'walk_up' for item in items):
        return [_render_loaded_items(items)]
    before_header = _BEFORE_EXTRA_HEADER_LOWERED if lowered else _BEFORE_EXTRA_HEADER
    headers: tuple[tuple[Literal['before', 'walk_up', 'after'], str], ...] = (
        ('before', before_header),
        ('walk_up', _REPO_INSTRUCTIONS_HEADER),
        ('after', _AFTER_EXTRA_HEADER),
    )
    sections: list[str] = []
    for source, header in headers:
        if group := [item for item in items if item.source == source]:
            sections.extend((header, _render_loaded_items(group)))
    return sections


def _iter_capabilities(root: AbstractCapability[Any]) -> Iterator[AbstractCapability[Any]]:
    raw: list[AbstractCapability[Any]] = []
    root.apply(raw.append)
    for capability in raw:
        # `WrapperCapability.apply` stands in for a single wrapped leaf (including `ResolvedDynamicCapability`).
        while isinstance(capability, WrapperCapability):
            capability = capability.wrapped
        yield capability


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

    `authority_of` puts a path outside the working directory at `'none'` unless an `authority` mapping entry covers it.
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
    return AuthorityWorkspace(workspace, authority=dict.fromkeys(paths, 'operator'))


def _note(
    source: WorkspaceSource, directory: str, *, label: str, content: str | None, operator: bool
) -> ContextFilePart | ContextFileInstructionPart | ContextFilePathPart:
    """The file's `content` inlined, or a pointer to it when there's none, read from the file `source` names.

    The contents and the path are the repository's, so they are data on the user channel, unless the file has
    `'operator'` authority, which the walk-up would load into the instructions: then `operator` is set and the
    contents go in the application's voice. Only the pointer's note, Pydantic AI's rendering of the part's class,
    speaks in the application's voice either way, followed by who wrote the file when the operator doesn't control
    the workspace.
    """
    if content is None:
        return ContextFilePathPart(content=label, source=source, directory=directory)
    if operator:
        return ContextFileInstructionPart(content=OperatorText(content), source=source, path=label, directory=directory)
    return ContextFilePart(content=content, source=source, path=label, directory=directory)


# What the `.git` entries from a directory up to the working directory, and the working directory's `.gitmodules`,
# say about it. A submodule has a `.git` file pointing at its repository's git directory, which Git keeps elsewhere,
# or is a path `.gitmodules` records, whatever its own `.git` entry is: an old-form submodule keeps its repository in
# a `.git` directory, and one checked out without its marker has none. A clone has a `.git` directory, which lowers
# every directory beneath it. A submodule above a directory wins over a clone.
_GitState = Literal['plain', 'clone', 'submodule']


async def _git_state(
    workspace: Workspace,
    directory: Path,
    real_working_dir: Path,
    states: dict[Path, _GitState],
    recorded_submodules: frozenset[Path] | None,
) -> _GitState:
    """The `_GitState` of `directory`, which is inside `real_working_dir`, memoized in `states`.

    A symlink can land below a submodule, so every directory between `directory` and the working directory counts,
    not only its own. Each is checked once per traversal, however many of its descendants the chain visits, since the
    chain's directories are each other's ancestors: a traversal costs one `stat` per directory, not one per ancestor
    of each. A directory in `recorded_submodules`, paths relative to the working directory, is a submodule without one;
    with `recorded_submodules` unknown (`None`), a directory without a `.git` entry counts as a clone, so its files
    go out as data.
    """
    unchecked: list[Path] = []
    node = directory
    while node != real_working_dir and node not in states:
        unchecked.append(node)
        node = node.parent
    state = states.get(node, 'plain')
    for node in reversed(unchecked):
        if state != 'submodule':
            state = await _own_git_state(workspace, node, real_working_dir, recorded_submodules) or state
        states[node] = state
    return state


async def _own_git_state(
    workspace: Workspace, node: Path, real_working_dir: Path, recorded_submodules: frozenset[Path] | None
) -> _GitState | None:
    """What `node` itself is, from `.gitmodules` or its `.git` entry, or `None` for a directory with neither.

    With `.gitmodules` unreadable (`recorded_submodules` is `None`), a directory without a `.git` entry may be a
    submodule checked out without its marker, so it counts as a clone: its files are sent as data, not in the
    application's voice.
    """
    if recorded_submodules is not None and node.relative_to(real_working_dir) in recorded_submodules:
        return 'submodule'
    marker = await stat_or_none(workspace, str(node / '.git'))
    if marker is None:
        return 'clone' if recorded_submodules is None else None
    return 'clone' if marker.is_dir else 'submodule'


async def _read_gitmodules(workspace: Workspace, working_dir: Path) -> frozenset[Path] | None:
    """The submodule paths the `.gitmodules` in `working_dir` records, relative to it.

    The parent repository's record stands whatever the submodule's own `.git` entry says. Only the working directory's
    file is read, as the root of the repository nested traversal covers: one below it belongs to a nested clone, whose
    directories are data already, or to a submodule, which is skipped. A working directory below its repository's root
    has no `.gitmodules` of its own, so its submodules are told apart by their `.git` entry alone. A missing file, or a
    directory in its place, records none. Any other read error returns `None` with a warning: recording none would send
    a markerless submodule's files in the application's voice, so nested files are sent as data for that run instead.
    """
    path = working_dir / '.gitmodules'
    try:
        text = (await workspace.read_bytes(str(path))).decode('utf-8', errors='replace')
    except (FileNotFoundError, IsADirectoryError, NotADirectoryError):
        return frozenset()
    except OSError as error:
        warnings.warn(
            f'`RepoContext` could not read {path}: {error}. Nested instruction files are sent as data this run, not in'
            " the application's voice.",
            UserWarning,
            stacklevel=2,
        )
        return None
    paths: set[Path] = set()
    in_submodule = False
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if line.startswith('['):
            section = _SECTION_NAME.match(line)
            in_submodule = section is not None and section.group(1).lower() == 'submodule'
            continue
        key, separator, value = line.partition('=')
        if in_submodule and separator and key.strip().lower() == 'path':
            paths.add(Path(_config_value(value)))
    return frozenset(paths)


def _config_value(raw: str) -> str:
    """A Git config value, with its quotes removed, its escapes decoded and an unquoted `#` or `;` comment cut off.

    Whitespace outside the quotes is trimmed; inside them, or escaped, it is kept, as Git keeps it.
    """
    chars: list[tuple[str, bool]] = []
    quoted = False
    index = 0
    while index < len(raw):
        char = raw[index]
        index += 1
        if char == '\\' and index < len(raw):
            chars.append((_CONFIG_ESCAPES.get(raw[index], raw[index]), True))
            index += 1
        elif char == '"':
            quoted = not quoted
        elif char in '#;' and not quoted:
            break
        else:
            chars.append((char, quoted))
    start, end = 0, len(chars)
    while start < end and not chars[start][1] and chars[start][0].isspace():
        start += 1
    while end > start and not chars[end - 1][1] and chars[end - 1][0].isspace():
        end -= 1
    return ''.join(char for char, _ in chars[start:end])


_CONFIG_ESCAPES = {'n': '\n', 't': '\t', 'b': '\b'}
"""The escapes Git decodes in a config value besides `\\\\` and `\\"`, which stand for themselves."""
_SECTION_NAME = re.compile(r'\[\s*([A-Za-z0-9.-]*?)(?=[\s".\]]|$)')
"""A Git config section header's name, before a subsection in quotes or after a `.`."""


async def _lower_source(workspace: Workspace, context_file: ContextFile) -> WorkspaceSource:
    """Where `context_file` came from, at the lower authority of the path it was found by and the file it was read from.

    A link someone can create in a capped directory must not lift the file it points at, nor take the cap off the
    path it appears under.
    """
    by_link = await WorkspaceSource.from_workspace(workspace, context_file.path.as_posix())
    target = context_file.real_path or context_file.path
    by_target = await WorkspaceSource.from_workspace(workspace, target.as_posix())
    return min((by_link, by_target), key=lambda source: _AUTHORITY_RANK[source.authority])


def _noted_text(context_file: ContextFile, source: WorkspaceSource, label: str, raw: str, *, lowered: bool) -> str:
    """The text an earlier note holds for an unchanged file: the walk-up's rendering at `'operator'`, else `raw`."""
    if lowered or source.authority != 'operator':
        return raw
    return render_context_file(context_file, label=label)


def _inline_text(
    context_file: ContextFile, source: WorkspaceSource, label: str, fits: Callable[[int], bool]
) -> str | None:
    """What a nested file at `'operator'` authority sends in the application's voice, or `None` to send it as data.

    The walk-up's rendering of the file, so the model reads the same text whichever way RepoContext found it. Text
    that still looks like a framework frame after it (an escaped `<system>` tag is still one to the model) can't be in
    the application's voice, so that file is data, which a lower authority always allows. A rendering that doesn't
    `fit` the budget is sent as a pointer, with none of its text, so it isn't checked.
    """
    if source.authority != 'operator':
        return None
    text = render_context_file(context_file, label=label)
    return text if not fits(len(text)) or not resembles_frame(text) else None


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

    A note is a `ContextFilePart` or `ContextFileInstructionPart`, which inline their content, or a
    `ContextFilePathPart`, or, in a history an earlier version saved, user-channel text carrying the nested-note
    `origin` metadata, counted as inlining nothing.
    """
    if isinstance(part, ContextFilePart | ContextFileInstructionPart):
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
