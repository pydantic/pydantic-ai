"""`ReportStaleFiles`: tell the model when files it read have changed in the workspace."""

from __future__ import annotations

from collections import OrderedDict
from collections.abc import Mapping
from dataclasses import dataclass, field, replace
from typing import Literal

from pydantic import TypeAdapter, ValidationError
from typing_extensions import TypedDict

from pydantic_ai._framing import resembles_frame
from pydantic_ai.capabilities import AbstractCapability, on_event
from pydantic_ai.exceptions import UserError
from pydantic_ai.messages import (
    _AUTHORITY_RANK,  # pyright: ignore[reportPrivateUsage]
    InstructionCapabilityPart,
    ModelMessage,
    ModelResponse,
    StatePart,
    StructuredContent,
    WorkspaceSource,
)
from pydantic_ai.tools import AgentDepsT, RunContext
from pydantic_ai.workspaces import Workspace, WorkspaceError, WorkspacePaths, WorkspaceRef
from pydantic_ai_harness.file_system import FileReadEvent, FileWrittenEvent
from pydantic_ai_harness.file_system._content import bytes_hash

_CHANGED = 'Changed:'
_DELETED = 'Deleted:'

_CONVERSATIONS_KEPT = 1024
"""How many conversations' observations an instance keeps, most recently used first."""

_KEY = 'stale_files'
"""The key `ReportStaleFiles` states its `StaleFilesState` under."""


class _Stated(TypedDict):
    """The `value` of a `StaleFilesState`'s content."""

    changed: list[str]
    deleted: list[str]


_STATED = TypeAdapter(_Stated)


class StaleFilesState(
    StatePart,
    namespace='report_stale_files',
    name='state',
    description=(
        'Files you read or wrote that changed or were deleted in the workspace since, so what you saw of them is out '
        'of date. Read a changed file again before relying on it or editing it.'
    ),
):
    """The files `ReportStaleFiles` currently reports as changed or deleted, as a statement of state.

    Its `content` is a [`StructuredContent`][pydantic_ai.messages.StructuredContent] whose `value` holds every
    changed and deleted file found, named as the file tools take them, as `{'changed': [...], 'deleted': [...]}`; its
    text lists them under `Changed:` and `Deleted:`, naming at most `max_reported_files`. The kind's `description`,
    which the model is told in the application's voice with each full statement, says what the files are and what to
    do about them. Its source is the workspace the files are in, so a workspace with less than `'operator'` authority
    gets the files as data rather than in the application's voice. Read the current one with
    `StaleFilesState.current(messages, 'stale_files')`.
    """


@dataclass(kw_only=True)
class StaleFilesPart(InstructionCapabilityPart, namespace='report_stale_files', name='stale_files'):
    """The request-scoped notice `ReportStaleFiles` enqueued before it stated a `StaleFilesState` instead.

    Deprecated: no longer sent, and kept registered so histories that hold one still load. Importing it from
    `pydantic_ai_harness.report_stale_files` warns; read the current stale files with `StaleFilesState` instead.
    """

    changed: tuple[str, ...] = ()
    """Every changed file found, named as the file tools take them; the text names at most `max_reported_files`."""

    deleted: tuple[str, ...] = ()
    """Every deleted file found, named as the file tools take them; the text names at most `max_reported_files`."""


@dataclass(frozen=True)
class _Observation:
    content_hash: str
    realpath: str
    """Where the path led when the file was read; a check doesn't follow it anywhere else."""
    workspace: WorkspaceRef | None
    """The workspace the file was read in; a run in another workspace of the conversation doesn't check it."""
    reported: Literal['changed', 'deleted'] | None = None
    """How the file was last found stale, kept while a check can't tell, so the stated value doesn't flicker."""


_Observations = OrderedDict[str, _Observation]
"""Observations by absolute workspace path, least recently observed first."""


@dataclass
class ReportStaleFiles(AbstractCapability[AgentDepsT]):
    """Tell the model when files it read or wrote have since changed or been deleted in the workspace.

    It records the content hash of every file a `FileSystem` tool reads or writes, from `FileReadEvent` and
    `FileWrittenEvent`. Before each model request it reads the recorded files through the run's workspace,
    and states the ones that no longer match as a `StaleFilesState`: the model is told when the set of stale files
    changes, not on every request, and the statement is withdrawn once none is stale. A changed or deleted file stays
    stale until the model reads or writes it again, or it's back to the content the model saw. A file that can't be
    read for another reason, such as a permission error or a workspace failure, or that doesn't fit in
    `max_checked_bytes`, keeps how it was last found and is checked again on the next request.

    Observations are kept per conversation, in memory on the instance the agent was built with, so a run
    continued from an earlier run's `message_history` hears about changes made between the runs. A run without
    records of the files its history states as stale, such as one in a new process, keeps them stated until the
    model reads or writes them again.

    ```python
    from pydantic_ai import Agent
    from pydantic_ai.capabilities import LocalWorkspace
    from pydantic_ai_harness import FileSystem, ReportStaleFiles

    agent = Agent(
        'anthropic:claude-sonnet-4-6',
        capabilities=[LocalWorkspace('.'), FileSystem(), ReportStaleFiles()],
    )
    ```
    """

    max_tracked_files: int = 100
    """How many files to record per conversation; past it, the least recently read or written is dropped.

    Also how many one statement keeps: files the history states that aren't recorded fill only what is left.
    """

    max_reported_files: int = 20
    """How many paths one statement names; the rest are counted."""

    max_checked_bytes: int = 8 << 20
    """How many bytes of recorded files to read before each request, most recently read or written first.

    A file that doesn't fit in what is left is not checked on that request.
    """

    id: str | None = field(default='report_stale_files', kw_only=True)
    """Fixed, so two `ReportStaleFiles` on one agent combine into one instead of each stating the same key.

    A run-level instance replaces the agent's. Pass a distinct `id` to keep them apart.
    """

    _conversations: OrderedDict[str, _Observations] = field(
        default_factory=OrderedDict[str, _Observations], init=False, repr=False, compare=False
    )
    _observations: _Observations = field(default_factory=_Observations, init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        if self.max_tracked_files < 1:
            raise ValueError('`max_tracked_files` must be at least 1.')
        if self.max_reported_files < 1:
            raise ValueError('`max_reported_files` must be at least 1.')
        if self.max_checked_bytes < 1:
            raise ValueError('`max_checked_bytes` must be at least 1.')

    async def for_run(self, ctx: RunContext[AgentDepsT]) -> ReportStaleFiles[AgentDepsT]:
        """Bind the run to its conversation's observations; a run without a conversation id keeps its own."""
        run = replace(self)
        run._conversations = self._conversations
        if ctx.conversation_id is not None:
            run._observations = self._conversations.setdefault(ctx.conversation_id, _Observations())
            self._conversations.move_to_end(ctx.conversation_id)
            while len(self._conversations) > _CONVERSATIONS_KEPT:
                self._conversations.popitem(last=False)
        return run

    async def before_run(self, ctx: RunContext[AgentDepsT]) -> None:
        """Refuse durable execution, whose replays and workers don't share this process's records."""
        if ctx.durability.active:
            raise UserError(
                '`ReportStaleFiles` cannot run under durable execution: its records of the files the model read are '
                'in process memory, which a replay or another worker does not have.'
            )

    @on_event(FileReadEvent, FileWrittenEvent)
    async def _observe(self, ctx: RunContext[AgentDepsT], event: FileReadEvent | FileWrittenEvent) -> None:
        path = await ctx.workspace.resolve(event.path, base=event.root_dir)
        try:
            realpath = await ctx.workspace.realpath(path)
        except (OSError, WorkspaceError):
            # Untracked until it's read again, rather than failing the tool call that read it.
            self._observations.pop(path, None)
            return
        self._observations[path] = _Observation(event.content_hash, realpath, ctx.workspace.ref)
        self._observations.move_to_end(path)
        while len(self._observations) > self.max_tracked_files:
            self._observations.popitem(last=False)

    async def get_state(self, ctx: RunContext[AgentDepsT]) -> Mapping[str, StaleFilesState | None]:
        """State the recorded files that changed or were deleted, or withdraw the statement when none is stale.

        The framework records the statement only when it differs from what the model last received. A run with no
        workspace attached can't check anything, so it keeps the history's statement as it is.
        """
        if not ctx.workspace.attached:
            previous = StaleFilesState.current(ctx.messages, _KEY)
            kept = None if previous is None else StaleFilesState(content=previous.content, source=previous.source)
            return {_KEY: kept}
        changed: list[str] = []
        deleted: list[str] = []
        budget = self.max_checked_bytes
        # Taken before checking, so a file a check drops is still one this instance has a record of.
        workspace = ctx.workspace
        recorded = {path for path, observation in self._observations.items() if observation.workspace == workspace.ref}
        for path, observation in reversed(list(self._observations.items())):
            if observation.workspace != ctx.workspace.ref:
                continue
            reported, budget = await self._check(ctx.workspace, path, observation, budget)
            if reported == 'changed':
                changed.append(path)
            elif reported == 'deleted':
                deleted.append(path)
        carried_changed, carried_deleted = await self._unrecorded_stated(ctx, recorded)
        # Bounded like the records, so names carried from one statement to the next can't pile up past it.
        room = max(self.max_tracked_files - len(changed) - len(deleted), 0)
        changed += carried_changed[:room]
        deleted += carried_deleted[: max(room - len(carried_changed), 0)]
        if not (changed or deleted):
            return {_KEY: None}
        return {_KEY: await self._statement(ctx.workspace, changed, deleted)}

    async def _unrecorded_stated(self, ctx: RunContext[AgentDepsT], recorded: set[str]) -> tuple[list[str], list[str]]:
        """The changed and deleted files the history states as stale that this instance has no record of.

        A run in a new process or instance, or one whose records were evicted, keeps them stated rather than telling
        the model they're fresh: only a file this instance checked or saw read or written again is withdrawn. The
        history's statement is about the workspace the conversation last ran in, so a run in another one doesn't keep
        it: its names would lead to other files there.
        """
        previous = StaleFilesState.current(ctx.messages, _KEY)
        if previous is None or _last_workspace(ctx.messages) != ctx.workspace.ref:
            return [], []
        content = previous.content
        # A history processor may have rewritten it, as a redaction step replacing the value with text: withdraw it.
        if not isinstance(content, StructuredContent):
            return [], []
        try:
            stated = _STATED.validate_python(content.value)
        except ValidationError:
            return [], []
        changed = await _unrecorded(ctx.workspace, stated['changed'], recorded)
        return changed, await _unrecorded(ctx.workspace, stated['deleted'], recorded)

    async def _check(
        self, workspace: Workspace, path: str, observation: _Observation, budget: int
    ) -> tuple[Literal['changed', 'deleted'] | None, int]:
        """How the file at `path` is stale now, recorded on its observation, and the budget left after checking it.

        Past the budget, or when a check can't tell, a file keeps how it was last found.
        """
        if budget <= 0:
            return observation.reported, budget
        state, read = await _state(workspace, path, observation, budget)
        if state == 'dropped':
            self._observations.pop(path, None)
            return None, budget - read
        if state == 'unknown':
            return observation.reported, budget - read
        reported = None if state == 'fresh' else state
        self._observations[path] = replace(observation, reported=reported)
        return reported, budget - read

    async def _statement(self, workspace: Workspace, changed: list[str], deleted: list[str]) -> StaleFilesState:
        """A statement naming the files, whose source is the least trusted of their workspace sources."""
        working_dir = await workspace.working_dir()
        shown_changed = tuple(_shown(path, working_dir, workspace.paths) for path in changed)
        shown_deleted = tuple(_shown(path, working_dir, workspace.paths) for path in deleted)
        sources = [
            await WorkspaceSource.from_workspace(workspace, path, label=shown)
            for path, shown in zip((*changed, *deleted), (*shown_changed, *shown_deleted), strict=True)
        ]
        return StaleFilesState(
            key=_KEY,
            content=StructuredContent(
                value={'changed': list(shown_changed), 'deleted': list(shown_deleted)},
                content=_render(shown_changed, shown_deleted, self.max_reported_files),
            ),
            source=min(sources, key=lambda source: _AUTHORITY_RANK[source.authority]),
        )


def _last_workspace(messages: list[ModelMessage]) -> WorkspaceRef | None:
    """The workspace the conversation's latest response was made in, or `None` when that isn't known."""
    return next((message.workspace_ref for message in reversed(messages) if isinstance(message, ModelResponse)), None)


async def _unrecorded(workspace: Workspace, names: list[str], recorded: set[str]) -> list[str]:
    """The paths named by `names`, as the file tools take them in `workspace`, that aren't in `recorded`."""
    paths = [await workspace.resolve(name) for name in names]
    return [path for path in paths if path not in recorded]


async def _state(
    workspace: Workspace, path: str, observation: _Observation, budget: int
) -> tuple[Literal['fresh', 'changed', 'deleted', 'unknown', 'dropped'], int]:
    """Whether the file at `path` still has the observed content, and how many bytes were read to tell.

    `'deleted'` also when a directory replaced it. `'dropped'`, so it isn't checked again until it's read again, when
    it now leads somewhere else (such as through a link to a file the file tools would refuse to read) or grew past
    `budget` between its `stat` and its read. `'unknown'`, to check again on the next request, when it can't be read
    now, or its size isn't known or is larger than `budget`.
    """
    try:
        resolved = await workspace.realpath(path)
        if resolved != observation.realpath:
            parent, name = workspace.paths.dirname(path), workspace.paths.basename(path)
            if resolved != workspace.paths.join(await workspace.realpath(parent), name):
                return 'dropped', 0
            # No longer a link: only report `'deleted'` if the entry itself is gone.
            await workspace.stat(path)
            return 'dropped', 0
        entry = await workspace.stat(path)
        if entry.is_dir:
            return 'deleted', 0
        if entry.size is None or entry.size > budget:
            return 'unknown', 0
        content = await workspace.read_bytes(path)
    except (FileNotFoundError, NotADirectoryError):
        return 'deleted', 0
    except (OSError, WorkspaceError):
        return 'unknown', 0
    if len(content) > budget:
        return 'dropped', len(content)
    return ('fresh' if bytes_hash(content) == observation.content_hash else 'changed'), len(content)


def _contains(paths: WorkspacePaths, root: str, path: str) -> bool:
    return paths.normcase(path).startswith(paths.normcase(paths.join(root, '')))


def _shown(path: str, working_dir: str, paths: WorkspacePaths) -> str:
    """`path` as the file tools take it: relative to the working directory when inside it, else absolute."""
    if _contains(paths, working_dir, path):
        path = paths.relpath(path, working_dir)
    return path.replace(paths.sep, '/')


def _render(changed: tuple[str, ...], deleted: tuple[str, ...], limit: int) -> str:
    sections: list[str] = []
    for heading, paths in ((_CHANGED, changed), (_DELETED, deleted)):
        if not paths:
            continue
        # A path that looks like a framework frame can't go in the application's voice, so it's only counted.
        shown = [path for path in paths if not resembles_frame(path)][:limit]
        limit -= len(shown)
        lines = [heading, *(f'- `{path}`' for path in shown)]
        if hidden := len(paths) - len(shown):
            lines.append(f'- and {hidden} more')
        sections.append('\n'.join(lines))
    return '\n\n'.join(sections)
