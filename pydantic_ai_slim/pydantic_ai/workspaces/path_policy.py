"""A policy wrapper that limits which workspace paths can be seen, read and written.

Draft: this holds the public shape for review. No file method enforces the patterns yet, and the class is not
exported from `pydantic_ai.workspaces`; the pull request lists what is left.
"""

from __future__ import annotations

from collections.abc import Sequence

from ..exceptions import UserError
from .workspace import Workspace, WrapperWorkspace

__all__ = ('PathPolicyWorkspace',)


class PathPolicyWorkspace(WrapperWorkspace):
    """A [`Workspace`][pydantic_ai.workspaces.Workspace] that hides denied paths and refuses writes to read-only ones.

    Every reader of `ctx.workspace` gets the same rules, whether it's the harness `FileSystem` tools, `RepoContext`'s
    inventory, `Shell`'s file helpers, Code Mode, or a capability that calls `ctx.workspace.read_*` itself.

    Patterns are globs over paths relative to the working directory, with the semantics of `FileSystem`'s
    `denied_patterns`, `allowed_patterns` and `read_only_patterns`: matching ignores case, a pattern that matches a
    directory covers everything below it, a leading `**/` also matches at the root, and a path is checked both as
    written and as it resolves, so a symlink can't reach a denied path.

    - `denied`: matching paths are hidden from [`list_dir`][pydantic_ai.workspaces.Workspace.list_dir],
      [`stat`][pydantic_ai.workspaces.Workspace.stat] and [`exists`][pydantic_ai.workspaces.Workspace.exists], and
      reading, writing, moving, copying or removing them raises.
    - `allowed`: when given, every path that matches none of them is treated as denied. Directories on the way to an
      allowed path stay listable.
    - `read_only`: matching paths can be read, but writing, moving, copying or removing them raises.

    Commands are not limited: a command can read any file its process can, so use a sandbox for that, as with
    [`ReadOnlyWorkspace`][pydantic_ai.workspaces.ReadOnlyWorkspace]. This restricts the workspace API; it is not
    isolation.
    """

    def __init__(
        self,
        wrapped: Workspace,
        *,
        denied: Sequence[str] = (),
        allowed: Sequence[str] = (),
        read_only: Sequence[str] = (),
    ):
        super().__init__(wrapped)
        self._denied = tuple(denied)
        self._allowed = tuple(allowed)
        self._read_only = tuple(read_only)
        for pattern in (*self._denied, *self._allowed, *self._read_only):
            if not pattern or pattern.startswith('~'):
                raise UserError(
                    f'Path patterns are globs relative to the working directory, so they cannot be empty or start '
                    f'with `~`: got {pattern!r}.'
                )

    def durable_policy(self) -> tuple[object, ...]:
        return (self._denied, self._allowed, self._read_only)
