"""Give the model your repository's instruction files, such as AGENTS.md.

The built-in `repo_context` plugin: the workspace's instruction files, through harness `RepoContext`.
"""

from collections.abc import Sequence
from contextlib import suppress
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import anyio
from pydantic import BaseModel, ConfigDict, Field, TypeAdapter

from pydantic_ai.capabilities import AbstractCapability, AgentCapability
from pydantic_ai.messages import CapabilityInstructionSource, InstructionDeltaPart, InstructionId
from pydantic_ai.tools import RunContext
from pydantic_ai_harness.coder._instructions import repo_context_sentences
from pydantic_ai_harness.repo_context import ContextFilePart, RepoContext
from pydantic_ai_pax.plugins import ConversationChanged, DepsT, Plugin, PluginHost, TurnEnd, TurnStart
from pydantic_ai_pax.runtime.session import supports_local_workspace
from pydantic_ai_pax.ui.rendering.status import StatusSegment

_PATHS = TypeAdapter(list[str])


class RepoContextSettings(BaseModel):
    """The JSON a `repo_context` declaration may carry. Filenames stay `RepoContext`'s own defaults."""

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


@dataclass
class _InstructionFileSentences(AbstractCapability[DepsT]):
    """Tells the model what `RepoContext` loads, as `Coder` does for the `RepoContext` it bundles.

    `coder` is declared with `repo_context: false` so instruction files load once, which also drops these sentences.
    """

    text: str
    """Static, so it stays in the cached prompt prefix."""

    def get_instructions(self) -> str:
        return self.text


class RepoContextPlugin(Plugin[RepoContextSettings, DepsT]):
    """`RepoContext`, anchored at the run workspace's working directory like the `coder` plugin."""

    def __init__(self, host: PluginHost[DepsT], settings: RepoContextSettings) -> None:
        super().__init__(host, settings)
        self._reloaded_in: str | None = None
        """The conversation whose latest turn sent a changed instruction file, which the status row says."""

    def get_capabilities(self) -> Sequence[AgentCapability[DepsT]]:
        if not supports_local_workspace():
            return ()
        settings = self.settings
        sentences = repo_context_sentences(
            RepoContext[DepsT](nested_traversal=settings.nested_traversal, nested_inject=settings.nested_inject)
        )
        return (self._for_run, _InstructionFileSentences[DepsT]('\n'.join(sentences)))

    def get_status_segments(self) -> Sequence[StatusSegment]:
        return (lambda: 'AGENTS.md updated' if self._reloaded_in is not None else '',)

    async def on_turn_start(self, event: TurnStart) -> None:
        self._reloaded_in = None

    async def on_turn_end(self, event: TurnEnd) -> None:
        """Note whether the turn sent the model an instruction file whose text differs from what it had sent.

        A walk-up change is appended to the `RepoContext` block. A file sent as a `ContextFilePart`, as an ancestor's
        below `'operator'` authority is, counts when its text differs from the directory's earlier one; a
        directory's first file, and one sent again unchanged, as after a compaction, change nothing.
        """
        if event.result is None:
            return
        messages = event.result.all_messages()
        new = event.result.new_messages()
        block = InstructionId(CapabilityInstructionSource('repo_context'))
        sent = {
            part.directory: part.content
            for message in messages[: len(messages) - len(new)]
            for part in message.parts
            if isinstance(part, ContextFilePart)
        }
        for part in (part for message in new for part in message.parts):
            if isinstance(part, InstructionDeltaPart) and part.id == block and part.authority == 'operator':
                self._reloaded_in = self.host.conversation.conversation_id
                return
            if isinstance(part, ContextFilePart):
                if sent.get(part.directory, part.content) != part.content:
                    self._reloaded_in = self.host.conversation.conversation_id
                    return
                sent[part.directory] = part.content

    async def on_conversation_changed(self, event: ConversationChanged) -> None:
        # A retitle keeps the conversation, and its notice with it.
        if event.conversation_id != self._reloaded_in:
            self._reloaded_in = None

    async def _for_run(self, _ctx: RunContext[DepsT]) -> RepoContext[DepsT]:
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
        return RepoContext[DepsT](
            home_dir=home_dir,
            # Outside every listed root, still load the repository's own instruction files, without reading above it.
            walk_up='repo_root' if settings.walk_up and home_dir is None else None,
            autoload_symlink_roots=[Path(root).expanduser() for root in symlink_roots],
            expose_inventory_tool=settings.inventory_tool,
            nested_traversal=settings.nested_traversal,
            nested_inject=settings.nested_inject,
        )

    async def _nearest_root(self, walk_up_roots: Sequence[str]) -> Path | None:
        """The deepest of `walk_up_roots` that contains the workspace, or `None`."""
        # Compare resolved paths, so a root spelled through a symlink still contains the workspace.
        working_dir = Path(await anyio.Path(self.host.workspace).resolve())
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
