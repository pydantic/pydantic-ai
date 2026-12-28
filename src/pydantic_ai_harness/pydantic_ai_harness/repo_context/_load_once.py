"""A workspace that answers each question `RepoContext` asks while it loads a run's files once."""

from __future__ import annotations

from pydantic_ai.workspaces import FileEntry, Workspace, WrapperWorkspace


class LoadOnceWorkspace(WrapperWorkspace):
    """`wrapped`, keeping the answer to each path lookup, for one load of a run's instruction files.

    The load asks about the same paths while it resolves extra sources, walks up, and classifies each file by its
    authority, and each lookup is a round trip to a remote sandbox. Build one per load: it never forgets an answer, so
    it would miss a later change. File contents aren't kept.
    """

    # A kept answer makes no call, so only the wrapped workspace opens spans.
    _traces_own_calls = False

    def __init__(self, wrapped: Workspace) -> None:
        super().__init__(wrapped)
        self._working_dir: str | None = None
        self._entries: dict[str, FileEntry | FileNotFoundError | NotADirectoryError] = {}
        self._exists: dict[str, bool] = {}
        self._real_paths: dict[str, str] = {}

    async def working_dir(self) -> str:
        if self._working_dir is None:
            self._working_dir = await self.wrapped.working_dir()
        return self._working_dir

    async def stat(self, path: str) -> FileEntry:
        if path not in self._entries:
            try:
                self._entries[path] = await self.wrapped.stat(path)
            except (FileNotFoundError, NotADirectoryError) as error:
                self._entries[path] = error
                raise
        entry = self._entries[path]
        if isinstance(entry, OSError):
            # Each raise adds to the kept error's traceback, so a repeat starts it afresh.
            raise entry.with_traceback(None)
        return entry

    async def exists(self, path: str) -> bool:
        if path not in self._exists:
            self._exists[path] = await self.wrapped.exists(path)
        return self._exists[path]

    async def realpath(self, path: str) -> str:
        if path not in self._real_paths:
            self._real_paths[path] = await self.wrapped.realpath(path)
        return self._real_paths[path]
