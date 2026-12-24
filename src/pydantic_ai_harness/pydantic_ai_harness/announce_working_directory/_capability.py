"""`AnnounceWorkingDirectory`: tell the model the workspace's working directory."""

from __future__ import annotations

import json
import unicodedata
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from typing import ClassVar

from pydantic_ai.capabilities import AbstractCapability, CapabilityState
from pydantic_ai.tools import AgentDepsT, RunContext
from pydantic_ai.workspaces import WorkspaceError, WorkspaceUnavailableError

_ID = 'announce_working_directory'


async def _ask_working_directory(ctx: RunContext[AgentDepsT]) -> str | None:
    """The line naming the workspace's working directory, or `None` when there is no workspace to ask."""
    try:
        return f'The working directory is {_quoted(await ctx.workspace.working_dir())}.'
    except WorkspaceUnavailableError:
        # No workspace, or one that is gone: the first tool call reports why.
        return None


@dataclass
class LoadedWorkingDirectory:
    """What a deferred `FileSystem` or `Shell` says about the working directory in its own loaded instructions.

    It's resolved when the capability loads, which is when the workspace starts, and once per run like
    `AnnounceWorkingDirectory`'s line: the capability keeps one as per-run `CapabilityState`, so each run starts from a
    fresh one. An active `AnnounceWorkingDirectory` (one of yours, or one an always-on `FileSystem` or `Shell` brought)
    already states the line, so there's none here.

    Nor is there one below `'operator'` workspace authority: the workspace reports the path, and these are the
    capability's own instructions, which can't be stated at the workspace's lower authority as
    `AnnounceWorkingDirectory`'s line is. Add `AnnounceWorkingDirectory()` to state it as data then.
    """

    _line: str | None = field(default=None, init=False, repr=False)
    _asked: bool = field(default=False, init=False, repr=False)

    async def __call__(self, ctx: RunContext[AgentDepsT]) -> str | None:
        # Decided once per run: a workspace that goes away, or an announcer loaded later, mustn't rewrite the block.
        if not self._asked:
            self._asked = True
            if ctx.workspace.authority != 'operator' or any(
                isinstance(capability, AnnounceWorkingDirectory) and capability_id in ctx.active_capability_ids
                for capability_id, capability in ctx.capabilities.items()
            ):
                return None
            try:
                self._line = await _ask_working_directory(ctx)
            except WorkspaceError:
                # A failed probe (a Docker command's output, say) is left out rather than raised from instructions,
                # which stream to the client: the announcement is optional, and the first tool call reports what's wrong.
                self._line = None
        return self._line


@dataclass
class _Announced:
    """A run's line, once the workspace has been asked."""

    asked: bool = False
    line: str | None = None


@dataclass(kw_only=True)
class AnnounceWorkingDirectory(AbstractCapability[AgentDepsT]):
    """Tell the model the workspace's working directory, so it uses relative paths instead of guessing absolute ones.

    `Shell` and `FileSystem` add it themselves. Add it to an agent whose own tools work in `ctx.workspace`.
    """

    id: str | None = _ID
    """One-off: two of them would state the same line, so they share a fixed id and merge into one.

    `None` or `''` means the default, `announce_working_directory`.
    """

    # Only the instructions read and change it, in the run's own code, which a durable engine replays, so the default
    # `tool_access='refuse'` keeps it out of every durable unit's payload.
    _announced: ClassVar[CapabilityState[_Announced]] = CapabilityState(_Announced)

    def __post_init__(self) -> None:
        self.id = self.id or _ID

    async def for_run(self, ctx: RunContext[AgentDepsT]) -> AbstractCapability[AgentDepsT]:
        """Lower this capability to the workspace's authority for this run.

        The workspace reports the path itself, so the line has no more authority than the workspace: below
        `'operator'`, it's stated as data from this capability instead of in the instructions. The workspace's level is
        read without I/O, as `for_run` mustn't start a sandbox. A workspace selected only after `for_run`, such as one a
        capability's `for_run` returns, isn't known yet here: the line is checked against it again when it's stated.

        The line itself is per-run capability state, worked out once and the same on every request of the run.
        """
        authority = ctx.workspace.authority
        return self if authority == 'operator' else self.with_authority(authority)

    def get_instructions(self) -> Callable[[RunContext[AgentDepsT]], Awaitable[str | None]]:
        """Name the working directory, asking the workspace, which starts a sandbox that isn't running."""
        return self._working_directory

    async def _working_directory(self, ctx: RunContext[AgentDepsT]) -> str | None:
        # Asked once per run: a workspace that goes away partway through mustn't rewrite the prompt's prefix.
        announced = self._announced(ctx)
        if not announced.asked:
            announced.asked = True
            if self._effective_authority == 'operator' and ctx.workspace.authority != 'operator':
                # The run's workspace was selected after `for_run` and is below `'operator'`, so this capability wasn't
                # lowered for it: leave the path out rather than state it in the application's voice.
                announced.line = None
            else:
                announced.line = await _ask_working_directory(ctx)
        return announced.line


def _quoted(path: str) -> str:
    """`path` in double quotes, so a backtick, quote or line break in it can't end the value or add a line.

    A path with no quote or `_must_escape` character is quoted as written, so the model copies it exactly, a Windows
    path's backslashes and a non-ASCII name included. Any other path is a JSON string with those characters escaped,
    which `json.dumps` leaves as they are past U+001F when it keeps non-ASCII text.
    """
    if '"' not in path and not any(_must_escape(char) for char in path):
        return f'"{path}"'
    quoted = json.dumps(path, ensure_ascii=False)
    return ''.join(f'\\u{ord(char):04x}' if _must_escape(char) else char for char in quoted)


def _must_escape(char: str) -> bool:
    """Whether `char` can't go in the line as it is.

    A control character or a line or paragraph separator can start a line. A lone surrogate, which a directory name
    that isn't valid UTF-8 decodes to, can't be encoded to send the request.
    """
    return unicodedata.category(char) in {'Cc', 'Zl', 'Zp', 'Cs'}
