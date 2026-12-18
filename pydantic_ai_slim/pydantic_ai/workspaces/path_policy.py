"""A policy wrapper that limits which workspace paths can be seen, read and written."""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence

from ..exceptions import UserError
from ._authority_paths import is_within
from ._path_patterns import AccessPatterns, first_matching_pattern
from .protocol import CommandResult, FileEntry, WorkspaceCommand, WorkspaceReadOnlyError
from .workspace import Workspace, WrapperWorkspace

__all__ = ('PathPolicyWorkspace',)


class PathPolicyWorkspace(WrapperWorkspace):
    """A [`Workspace`][pydantic_ai.workspaces.Workspace] that hides denied paths and refuses writes to read-only ones.

    The patterns apply to the file methods of `Workspace`, so every reader of them through `ctx.workspace` gets
    the same rules, whether it's the harness `FileSystem` tools, `RepoContext`'s inventory, `Shell`'s file
    helpers, Code Mode, or a capability that calls `ctx.workspace.read_*` itself.

    Patterns are globs over paths relative to the working directory, with the semantics of the arguments of the
    same names on `FileSystem`: matching ignores case for `denied_patterns` and `read_only_patterns`, a pattern
    that matches a directory covers everything below it, and a leading `**/` also matches at the root. A path is
    checked both as written and as it resolves when the call is made. A path outside the working directory is
    checked as its absolute path with `/` separators, keeping its leading `/` or drive, so only a pattern that
    starts with `**/` or `*` can match it: `**/.env` covers `/etc/app/.env`, but `src/**` doesn't cover
    `/src/x.py`. So `allowed_patterns` like `**/*.py` also allow `/opt/tool/x.py`, while `src/**` keeps
    reads inside the working directory's `src`. An absolute pattern, such as `/secrets` or `C:/data`, raises
    `UserError`, as it would never match inside the working directory.

    - `denied_patterns`: listing leaves out entries whose names match,
      [`exists`][pydantic_ai.workspaces.Workspace.exists] says `False`, and every other file method raises
      `PermissionError`, whether or not the path exists.
    - `allowed_patterns`: when given, a file that matches none of them is treated as denied. Reading a directory
      isn't checked against them, so the directories on the way to an allowed file stay listable; making,
      removing or moving one is.
    - `read_only_patterns`: matching paths can be read, but writing, moving, copying onto or removing them raises
      [`WorkspaceReadOnlyError`][pydantic_ai.workspaces.WorkspaceReadOnlyError].

    Removing, moving or copying a directory checks every path under it, at its old and its new place, before
    anything changes. Removing or moving a symlink also checks where it leads, though only the link changes, and
    for a link to a directory that means every path under the directory it leads to.
    [`realpath`][pydantic_ai.workspaces.Workspace.realpath] answers for any path, as it reads
    no file, so it can show where a link to a denied path leads.

    While any pattern is set, [`run`][pydantic_ai.workspaces.Workspace.run] raises `PermissionError`, since a
    command can read and change any file its process can, so the harness `Shell` and `ComputerUse` tools are left
    out. This restricts the workspace API; it is not isolation. It doesn't cover `ctx.workspace.backend`, which skips
    every wrapper, workspaces built for other agents such as a `SubAgents` delegation with its own working directory,
    or symlinks on a backend that can neither resolve paths nor run commands, where
    [`realpath`][pydantic_ai.workspaces.Workspace.realpath] only normalizes the text.
    """

    def __init__(
        self,
        wrapped: Workspace,
        *,
        denied_patterns: Sequence[str] = (),
        allowed_patterns: Sequence[str] = (),
        read_only_patterns: Sequence[str] = (),
    ):
        super().__init__(wrapped)
        self._patterns = AccessPatterns(
            allowed=tuple(allowed_patterns), denied=tuple(denied_patterns), read_only=tuple(read_only_patterns)
        )
        for pattern in (*self._patterns.denied, *self._patterns.allowed, *self._patterns.read_only):
            if not pattern or re.match(r'~|[/\\]|[A-Za-z]:', pattern):
                raise UserError(
                    f'Path patterns are globs relative to the working directory, so they cannot be empty, absolute, '
                    f'or start with `~`: got {pattern!r}. Use `**/` to match outside the working directory.'
                )

    def durable_policy(self) -> tuple[object, ...]:
        return (self._patterns.denied, self._patterns.allowed, self._patterns.read_only)

    @property
    def refuses_commands(self) -> bool:
        return bool(self._patterns) or super().refuses_commands

    # Each method opens the call's one span around its checks, so the lookups they make add none, and a refusal is
    # recorded on it.

    async def read_bytes(self, path: str) -> bytes:
        resolved = await self.resolve(path)
        with self._span('read_bytes', content={'file.path': resolved}) as span:
            self._check(await self._locations(resolved))
            data = await self.wrapped.read_bytes(resolved)
            span.set_attribute('file.size', len(data))
            return data

    async def write_bytes(self, path: str, data: bytes) -> None:
        resolved = await self.resolve(path)
        with self._span('write_bytes', content={'file.path': resolved}) as span:
            span.set_attribute('file.size', len(data))
            self._check(await self._locations(resolved), write=True)
            await self.wrapped.write_bytes(resolved, data)

    async def stat(self, path: str) -> FileEntry:
        resolved = await self.resolve(path)
        with self._span('stat', content={'file.path': resolved}):
            locations = await self._locations(resolved)
            self._check(locations, is_dir=True)
            try:
                entry = await self.wrapped.stat(resolved)
            except FileNotFoundError:
                # Answer a missing file the policy would refuse as a refusal, so `stat` doesn't tell which exist.
                self._check(locations)
                raise
            if not entry.is_dir:
                self._check(locations)
            return entry

    async def exists(self, path: str) -> bool:
        resolved = await self.resolve(path)
        with self._span('exists', content={'file.path': resolved}):
            locations = await self._locations(resolved)
            if any(self._patterns.denied_by(location) for location in locations):
                return False
            if not await self.wrapped.exists(resolved):
                return False
            return (
                all(self._patterns.readable(location) for location in locations)
                or (await self.wrapped.stat(resolved)).is_dir
            )

    async def list_dir(self, path: str) -> Sequence[FileEntry]:
        resolved = await self.resolve(path)
        with self._span('list_dir', content={'file.path': resolved}):
            locations = await self._locations(resolved)
            self._check(locations, is_dir=True)
            try:
                entries = await self.wrapped.list_dir(resolved)
            except (FileNotFoundError, NotADirectoryError):
                # As in `stat`: a refusal, not which error, for a file the policy would refuse.
                self._check(locations)
                raise
            return [
                entry
                for entry in entries
                if all(
                    self._patterns.denied_by(child) is None if entry.is_dir else self._patterns.readable(child)
                    for child in (_child(location, entry.name) for location in locations)
                )
            ]

    async def make_dir(self, path: str) -> None:
        resolved = await self.resolve(path)
        with self._span('make_dir', content={'file.path': resolved}):
            self._check(await self._locations(resolved), write=True)
            await self.wrapped.make_dir(resolved)

    async def remove(self, path: str) -> None:
        resolved = await self.resolve(path)
        with self._span('remove', content={'file.path': resolved}):
            locations = await self._locations(resolved)
            self._check(locations, write=True)
            for suffix, is_dir, targets in await self._tree(resolved):
                self._check([_child(location, suffix) for location in locations], write=True, is_dir=is_dir)
                # As for a link removed on its own, where a link under the directory leads is checked too.
                self._check(targets, write=True, is_dir=is_dir)
            await self.wrapped.remove(resolved)

    async def move(self, src: str, dst: str) -> None:
        with self._span('move', content={'file.path': await self.resolve(src)}):
            source, destination = await self._check_transfer_policy(src, dst, write_source=True)
            await self.wrapped.move(source, destination)

    async def copy(self, src: str, dst: str) -> None:
        with self._span('copy', content={'file.path': await self.resolve(src)}):
            source, destination = await self._check_transfer_policy(src, dst, write_source=False)
            await self.wrapped.copy(source, destination)

    async def run(
        self,
        command: WorkspaceCommand,
        *,
        shell: bool = False,
        env: Mapping[str, str] | None = None,
        timeout: float | None = None,
        cwd: str | None = None,
    ) -> CommandResult:
        if self._patterns:
            raise PermissionError(
                'This workspace limits which paths can be read and written, so it runs no commands: '
                'a command could read or change any file.'
            )
        return await self.wrapped.run(command, shell=shell, env=env, timeout=timeout, cwd=cwd)

    async def _check_transfer_policy(self, src: str, dst: str, *, write_source: bool) -> tuple[str, str]:
        """Check both ends of a move or copy, and every path under a directory at both its places."""
        source, destination = await self.resolve(src), await self.resolve(dst)
        source_locations, destination_locations = await self._locations(source), await self._locations(destination)
        source_is_dir = (await self.stat(source)).is_dir
        self._check(source_locations, write=write_source, is_dir=source_is_dir)
        self._check(destination_locations, write=True, is_dir=source_is_dir)
        if source_is_dir:
            for suffix, is_dir, targets in await self._tree(source):
                self._check(
                    [_child(location, suffix) for location in source_locations], write=write_source, is_dir=is_dir
                )
                # A backend without its own copy reads what a symlink leads to, so the target must be readable too,
                # and as for a link moved on its own, a move checks it as a change.
                self._check(targets, write=write_source, is_dir=is_dir)
                self._check([_child(location, suffix) for location in destination_locations], write=True, is_dir=is_dir)
        return source, destination

    async def _is_dir(self, resolved: str) -> bool:
        """Whether `resolved` is a directory or a link to one.

        A link to a directory is walked too: telling it apart takes comparing spellings, which a case-insensitive
        or Windows filesystem can make differ for the same directory, and walking a link only checks more.
        """
        try:
            return (await self.wrapped.stat(resolved)).is_dir
        except OSError:
            return False

    def _check(self, locations: Sequence[str], *, write: bool = False, is_dir: bool = False) -> None:
        """Raise unless the patterns permit this access to each spelling of a path.

        Reading a directory is checked against `denied` only: the walk to an allowed file passes through
        directories that `allowed` names none of. A change is checked against `allowed` too, directory or not.
        """
        for location in locations:
            self._patterns.check(location, check_allowed=write or not is_dir)
            if write and (matched := first_matching_pattern(location, self._patterns.read_only)):
                raise WorkspaceReadOnlyError(f'Path {location!r} is read-only (matches {matched!r}).')

    async def _locations(self, resolved: str) -> list[str]:
        """The path relative to the working directory as written and as it resolves, with `/` separators."""
        root = await self.working_dir()
        real, real_root = await self.wrapped.realpath(resolved), await self.wrapped.realpath(root)
        return list(dict.fromkeys([*self._relative(resolved, root), *self._relative(real, real_root)]))

    def _relative(self, location: str, root: str) -> list[str]:
        """The spellings of `location` to check: relative to `root` when it's under it, else absolute.

        On a case-insensitive filesystem (macOS by default) `/Users/me/Project/secrets` is `/Users/me/project/secrets`,
        and `realpath` doesn't fix the case, so a path under `root` ignoring case is also checked relative to it. Every
        spelling must pass, so on a case-sensitive filesystem the extra one can only refuse more.
        """
        paths = self.paths
        if is_within(paths.normcase(location), paths.normcase(root), sep=paths.sep):
            spellings = [paths.relpath(location, root)]
        else:
            # Kept absolute, leading `/` or drive included, so patterns for the working directory miss it.
            spellings = [location]
            parts, root_parts = location.split(paths.sep), root.rstrip(paths.sep).split(paths.sep)
            if len(parts) >= len(root_parts) and all(
                part.casefold() == root_part.casefold() for part, root_part in zip(parts, root_parts)
            ):
                spellings.append(paths.sep.join(parts[len(root_parts) :]) or '.')
        return [spelling.replace(paths.sep, '/') for spelling in spellings]

    async def _tree(self, directory: str) -> list[tuple[str, bool, list[str]]]:
        """Every path under `directory`: relative to it, whether it is a directory, and where it leads.

        Where it leads is relative to the working directory, in the spellings `_locations` gives. A link to a directory
        at the top is walked, as `_is_dir` explains; one below it is listed but not followed, as removing, moving or
        copying the tree treats it as a link. Reads the wrapped workspace, so paths this policy hides are included.
        """
        if not await self._is_dir(directory):
            return []
        paths = self.paths
        real_root = await self.wrapped.realpath(await self.working_dir())
        found: list[tuple[str, bool, list[str]]] = []
        pending = [(directory, await self.wrapped.realpath(directory), '')]
        while pending:
            current, real_current, prefix = pending.pop()
            for entry in await self.wrapped.list_dir(current):
                suffix = f'{prefix}{entry.name}'
                child = paths.join(current, entry.name)
                real_child = await self.wrapped.realpath(child)
                found.append((suffix, entry.is_dir, self._relative(real_child, real_root)))
                if entry.is_dir and paths.normcase(real_child) == paths.normcase(paths.join(real_current, entry.name)):
                    pending.append((child, real_child, f'{suffix}/'))
        return found


def _child(location: str, suffix: str) -> str:
    return suffix if location == '.' else f'{location}/{suffix}'
