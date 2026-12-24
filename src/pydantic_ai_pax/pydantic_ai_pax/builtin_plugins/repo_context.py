"""Give the model your repository's instruction files, such as AGENTS.md.

The built-in `repo_context` plugin: the workspace's instruction files, through harness `RepoContext`.
"""

from collections.abc import Sequence
from contextlib import suppress
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Literal

import anyio
from pydantic import BaseModel, ConfigDict, Field, TypeAdapter

from pydantic_ai.capabilities import AbstractCapability, AgentCapability
from pydantic_ai.messages import CapabilityInstructionSource, InstructionDeltaPart, InstructionId, InstructionPart
from pydantic_ai.tools import RunContext
from pydantic_ai_harness.coder._instructions import repo_context_sentences
from pydantic_ai_harness.repo_context import ContextFilePart, ContextFileState, ContextSource, RepoContext
from pydantic_ai_pax.config import CLAUDE_GLOBAL_FILE, DEFAULT_GLOBAL_INSTRUCTION_FILES, INSTRUCTION_FILENAMES
from pydantic_ai_pax.plugins import ConversationChanged, DepsT, Plugin, PluginHost, TurnEnd, TurnStart
from pydantic_ai_pax.runtime import codex_sessions
from pydantic_ai_pax.runtime.session import supports_local_workspace
from pydantic_ai_pax.ui.rendering.status import StatusSegment

_PATHS = TypeAdapter(list[str])


def _file_key(part: ContextFilePart | ContextFileState) -> tuple[str, ...]:
    """What identifies the file `part` sends: one an earlier version sent as data by directory and path, else by key."""
    return (part.key,) if isinstance(part, ContextFileState) else (part.directory, part.path)


def _file_text(part: ContextFilePart | ContextFileState) -> str | None:
    """The text of the file `part` sends, or `None` for a file it withdraws."""
    return part.text if isinstance(part, ContextFileState) else part.content


def _changes_a_file(part: ContextFilePart | ContextFileState, sent: dict[tuple[str, ...], str | None]) -> bool:
    """Whether `part` sends a file with other text than `sent` last held for it, which it records in `sent`.

    A file's first statement isn't a reload, but one after a withdrawal, as of a file deleted and recreated, is.
    """
    key, text = _file_key(part), _file_text(part)
    stated_before = key in sent
    earlier = sent.get(key)
    sent[key] = text
    return text is not None and stated_before and earlier != text


_CODEX_GLOBAL_FILE = '~/.codex/AGENTS.md'
"""The setting's name for Codex's global instruction file, which `with_codex_override` finds in Codex's home."""
GLOBAL_FILES_FEATURE = 'repo-context-global-files'
"""Builds without it would reject a saved `global_files`, so they drop the setting instead."""


class RepoContextSettings(BaseModel):
    """The JSON a `repo_context` declaration may carry. Filenames are `INSTRUCTION_FILENAMES`."""

    model_config = ConfigDict(extra='forbid', frozen=True, strict=True)
    walk_up: bool = Field(
        default=True,
        description=(
            'Also load instruction files from the directories above the workspace: up to the nearest '
            '`repo_context.walk_up_roots` entry (home by default), or up to the repository root when no entry '
            'contains the workspace.'
        ),
    )
    inventory_tool: bool = Field(
        default=False, description="Expose `inventory_agent_context`, which maps the repo's coding-assistant assets."
    )
    nested_traversal: bool = Field(
        default=True,
        description=(
            'Surface the instruction files of a directory the agent reads, lists, writes or edits in, and of every '
            'directory between it and the workspace.'
        ),
    )
    nested_inject: Literal['pointer', 'contents'] = Field(
        default='contents', description='What nested traversal adds: the file contents or a one-line pointer.'
    )
    global_files: bool = Field(
        default=True,
        description=(
            'Also load user-global instruction files from `repo_context.global_file_paths` '
            '(`~/.claude/CLAUDE.md`, `~/.agents/AGENTS.md`, `~/.codex/AGENTS.md` by default) before repository '
            'instructions.'
        ),
    )


@dataclass
class _InstructionFileSentences(AbstractCapability[DepsT]):
    """Tells the model what `RepoContext` loads, as `Coder` does for the `RepoContext` it bundles.

    `coder` is declared with `repo_context: false` so instruction files load once, which also drops these sentences.
    """

    text: str
    id: str | None = field(default='instruction_file_sentences', kw_only=True)

    async def for_run(self, ctx: RunContext[DepsT]) -> AbstractCapability[DepsT]:
        # Below `'operator'` authority, `RepoContext` withholds the working directory's file or sends files as data.
        return self if ctx.workspace.authority == 'operator' else replace(self, text='')

    def get_instructions(self) -> InstructionPart:
        """An append-mode block from the first request on, so `/trust` appends or withdraws it."""
        return InstructionPart(self.text, name='sentences', on_change='append')


class RepoContextPlugin(Plugin[RepoContextSettings, DepsT]):
    """`RepoContext`, anchored at the run workspace's working directory like the `coder` plugin."""

    requires = {'global_files': [GLOBAL_FILES_FEATURE]}

    def __init__(self, host: PluginHost[DepsT], settings: RepoContextSettings) -> None:
        super().__init__(host, settings)
        self._reloaded_in: str | None = None
        """The conversation whose latest turn sent a changed instruction file, which the status row says."""

    def get_capabilities(self) -> Sequence[AgentCapability[DepsT]]:
        if not supports_local_workspace():
            return ()
        sentences = repo_context_sentences(self._repo_context())
        return (_RunRepoContext[DepsT](self), _InstructionFileSentences[DepsT]('\n'.join(sentences)))

    def get_status_segments(self) -> Sequence[StatusSegment]:
        return (lambda: 'AGENTS.md updated' if self._reloaded_in is not None else '',)

    async def on_turn_start(self, event: TurnStart) -> None:
        self._reloaded_in = None

    async def on_turn_end(self, event: TurnEnd) -> None:
        """Note whether the turn sent the model an instruction file whose text differs from what it had sent.

        A walk-up change is appended to the `RepoContext` block. A file stated as a `ContextFileState`, as a nested
        file is and an ancestor's below `'operator'` authority, or sent as a `ContextFilePart`, as an earlier version
        sent them, counts when its text differs from the file's earlier one; a file's first statement, one stated again
        unchanged, as after a compaction or when its authority changed its voice, and a withdrawal change nothing.
        """
        if event.result is None:
            return
        messages = event.result.all_messages()
        new = event.result.new_messages()
        block = InstructionId(CapabilityInstructionSource('repo_context'))
        sent = {
            _file_key(part): _file_text(part)
            for message in messages[: len(messages) - len(new)]
            for part in message.parts
            if isinstance(part, ContextFilePart | ContextFileState)
        }
        for part in (part for message in new for part in message.parts):
            if isinstance(part, InstructionDeltaPart) and part.id == block and part.authority == 'operator':
                self._reloaded_in = self.host.conversation.conversation_id
                return
            if isinstance(part, ContextFilePart | ContextFileState) and _changes_a_file(part, sent):
                self._reloaded_in = self.host.conversation.conversation_id
                return

    async def on_conversation_changed(self, event: ConversationChanged) -> None:
        # A retitle keeps the conversation, and its notice with it.
        if event.conversation_id != self._reloaded_in:
            self._reloaded_in = None

    def global_file_paths(self) -> tuple[str, ...]:
        """Configured user-global instruction paths when `global_files` is on, or empty when off.

        Codex's file is preceded by the `AGENTS.override.md` beside it, which Codex reads instead when it exists.
        """
        return with_codex_override(self._configured_global_file_paths())

    def _configured_global_file_paths(self) -> Sequence[str]:
        if not self.settings.global_files:
            return ()
        paths: Sequence[str] = DEFAULT_GLOBAL_INSTRUCTION_FILES
        with suppress(KeyError):
            paths = _PATHS.validate_python(self.host.setting('repo_context.global_file_paths'), strict=True)
        return paths

    async def run_repo_context(self) -> RepoContext[DepsT]:
        """The `RepoContext` for the next run, from the settings at its start."""
        # Read once per run: settings edits apply to the next run, not its cached instructions.
        walk_up_roots = ['~']
        symlink_roots: list[str] = []
        # The store validates path policy; narrow the host's JSON values without depending on unrelated settings.
        with suppress(KeyError):
            walk_up_roots = _PATHS.validate_python(self.host.setting('repo_context.walk_up_roots'), strict=True)
        with suppress(KeyError):
            symlink_roots = _PATHS.validate_python(
                self.host.setting('repo_context.autoload_symlink_roots'), strict=True
            )
        settings = self.settings
        home_dir = await self._nearest_root(walk_up_roots) if settings.walk_up else None
        home = Path.home()
        paths = self.global_file_paths()
        override = codex_global_override_file()
        if await anyio.Path(override).is_file():
            # Codex reads one file per directory, the override when it exists.
            paths = tuple(path for path in paths if path != str(override.with_name('AGENTS.md')))
        extra_sources = tuple(_global_source(path, home) for path in paths)
        return replace(
            self._repo_context(),
            home_dir=home_dir,
            exclude_files=(Path(CLAUDE_GLOBAL_FILE).expanduser(),),
            # Outside every listed root, still load the repository's own instruction files, without reading above it.
            walk_up='repo_root' if settings.walk_up and home_dir is None else None,
            autoload_symlink_roots=[Path(root).expanduser() for root in symlink_roots],
            extra_sources=extra_sources,
            tools=('inventory_agent_context',) if settings.inventory_tool else (),
        )

    def _repo_context(self) -> RepoContext[DepsT]:
        """The `RepoContext` base for these settings, shared with the instruction-file sentences so they match it."""
        return RepoContext[DepsT](
            filenames=INSTRUCTION_FILENAMES,
            nested_traversal=self.settings.nested_traversal,
            nested_inject=self.settings.nested_inject,
        )

    async def _nearest_root(self, walk_up_roots: Sequence[str]) -> Path | None:
        """The deepest of `walk_up_roots` that contains the workspace, or `None`."""
        # Compare resolved paths, so a root spelled through a symlink still contains the workspace.
        working_dir = Path(await anyio.Path(self.host.directory).resolve())
        roots: list[Path] = []
        for root in walk_up_roots:
            # Before Python 3.13, resolving a symlink loop raises; such a root cannot contain the workspace.
            with suppress(RuntimeError):
                roots.append(Path(await anyio.Path(Path(root).expanduser()).resolve()))
        return max(
            (root for root in roots if working_dir.is_relative_to(root)),
            key=lambda root: len(root.parts),
            default=None,
        )


@dataclass
class _RunRepoContext(AbstractCapability[DepsT]):
    """`RepoContextPlugin.run_repo_context` for each run.

    Code mode can't see what this builds before the run and trusts it, so it must bind no `FileSystem`,
    `Permissions` or tool guard.
    """

    plugin: RepoContextPlugin[DepsT]

    async def for_run(self, ctx: RunContext[DepsT]) -> AbstractCapability[DepsT]:
        return await (await self.plugin.run_repo_context()).for_run(ctx)


def codex_global_override_file() -> Path:
    """The `AGENTS.override.md` Codex reads in place of its global `AGENTS.md`."""
    return codex_sessions.home() / 'AGENTS.override.md'


def with_codex_override(paths: Sequence[str]) -> tuple[str, ...]:
    """`paths` with Codex's global file in its home, after the `AGENTS.override.md` Codex reads instead when it exists.

    A path names Codex's file however it's written: `~/.codex/AGENTS.md`, the same in full, or the file in `CODEX_HOME`.
    """
    override = codex_global_override_file()
    codex = override.with_name('AGENTS.md')
    names = (Path(_CODEX_GLOBAL_FILE).expanduser(), codex)
    return tuple(
        dict.fromkeys(
            entry
            for path in paths
            for entry in ((str(override), str(codex)) if Path(path).expanduser() in names else (path,))
        )
    )


def _global_source(raw: str, home: Path) -> ContextSource:
    expanded = Path(raw).expanduser()
    if not expanded.is_relative_to(home):
        return ContextSource(expanded)
    rel = expanded.relative_to(home).as_posix()
    return ContextSource(expanded, label='~' if rel == '.' else f'~/{rel}')


def active_global_file_paths(plugins: Sequence[Plugin[BaseModel, DepsT]]) -> tuple[str, ...]:
    """Configured user-global instruction paths across every loaded `RepoContextPlugin` with `global_files` on."""
    return tuple(
        dict.fromkeys(
            path for plugin in plugins if isinstance(plugin, RepoContextPlugin) for path in plugin.global_file_paths()
        )
    )
