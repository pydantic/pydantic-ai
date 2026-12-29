"""A workspace that answers each question `RepoContext` asks while it loads a run's files once."""

from __future__ import annotations

from collections.abc import Awaitable, Callable, Iterable
from dataclasses import dataclass
from types import TracebackType
from typing import Generic, Literal, TypeAlias, TypeVar

from pydantic_ai._utils import gather
from pydantic_ai.workspaces import FileEntry, Workspace, WrapperWorkspace

_AnswerT = TypeVar('_AnswerT')

_Method: TypeAlias = Literal['exists', 'read_bytes', 'realpath', 'stat']

Question: TypeAlias = tuple[_Method, str]
"""A workspace call that changes nothing, and the path it's about."""

_MOST_AT_ONCE = 8
"""How many calls run side by side: by default an SSH server refuses more than 10 sessions on a connection, and drops
connections past 10 that are still logging in."""


@dataclass
class _Failure:
    error: Exception
    traceback: TracebackType | None


class _Answers(Generic[_AnswerT]):
    """What one workspace method answered for each path: what it returned, or the error it raised."""

    def __init__(self, method: Callable[[str], Awaitable[_AnswerT]], ends_run: Callable[[Exception], bool]) -> None:
        self._method = method
        self._ends_run = ends_run
        self.results: dict[str, _AnswerT] = {}
        self.failures: dict[str, _Failure] = {}

    def __contains__(self, path: str) -> bool:
        return path in self.results or path in self.failures

    async def ask(self, path: str) -> None:
        try:
            self.results[path] = await self._method(path)
        except Exception as error:
            if self._ends_run(error):
                raise
            self.failures[path] = _Failure(error, error.__traceback__)

    def get(self, path: str) -> _AnswerT:
        failure = self.failures.get(path)
        if failure is not None:
            # Each raise adds to the error's traceback, so a repeat starts from where the call raised it.
            raise failure.error.with_traceback(failure.traceback)
        return self.results[path]


class LoadOnceWorkspace(WrapperWorkspace):
    """`wrapped`, keeping the answer to each path lookup, for one load of a run's instruction files.

    The load asks about the same paths while it resolves extra sources, walks up, and classifies each file by its
    authority, and each lookup is a round trip to a remote sandbox. Build one per load: it never forgets an answer, so
    it would miss a later change. File contents and `exists` are kept only when asked with `ask_together`.

    With `looks_ahead`, the load also asks what it's about to need side by side. It stays sequential itself and finds
    those answers kept, so it takes the same decisions in the same order. A failed call raises only where the load gets
    to it, so the load fails with the error it meets first, whichever call failed first. An error `ends_run` says yes to
    is a durable engine's signal rather than an answer, so it's never kept and ends the load at once.
    """

    # A kept answer makes no call, so only the wrapped workspace opens spans. An operation that isn't overridden would
    # open its own, also while a durable run replays, so each one a load calls is overridden, kept or not.
    _traces_own_calls = False

    def __init__(self, wrapped: Workspace, *, looks_ahead: bool, ends_run: Callable[[Exception], bool]) -> None:
        super().__init__(wrapped)
        self.looks_ahead = looks_ahead
        self.ends_run = ends_run
        self._working_dir: str | None = None
        self._exists = _Answers(wrapped.exists, ends_run)
        self._contents = _Answers(wrapped.read_bytes, ends_run)
        self._real_paths = _Answers(wrapped.realpath, ends_run)
        self._entries = _Answers(wrapped.stat, ends_run)
        self._answers: dict[_Method, _Answers[bool] | _Answers[bytes] | _Answers[str] | _Answers[FileEntry]] = {
            'exists': self._exists,
            'read_bytes': self._contents,
            'realpath': self._real_paths,
            'stat': self._entries,
        }

    async def ask_together(self, questions: Iterable[Question]) -> None:
        """Ask those of `questions` that have no answer yet side by side, and return once each has one.

        Durable engines record each call as a step, and most tell steps apart by the order they start in. So each
        question is a single call, the calls start in the order given, a batch starts once the one before it ended, and
        a call that fails doesn't stop the others: a replay starts the same steps in the same order, whichever ends
        first.
        """
        asked = [(self._answers[method], path) for method, path in dict.fromkeys(questions)]
        pending = [(answers, path) for answers, path in asked if path not in answers]
        for start in range(0, len(pending), _MOST_AT_ONCE):
            try:
                await gather(*(answers.ask(path) for answers, path in pending[start : start + _MOST_AT_ONCE]))
            except BaseExceptionGroup as signals:
                # What gets here ends the run, whichever call raised it: a failure is kept as an answer instead. An
                # engine doesn't look for its signal inside a group, so one goes on alone.
                raise signals.exceptions[0] from None

    def lacks_file(self, path: str) -> bool:
        """Whether the kept `stat` answer for `path` says there is no file at it."""
        if (failure := self._entries.failures.get(path)) is not None:
            return isinstance(failure.error, (FileNotFoundError, NotADirectoryError))
        return self.has_dir(path)

    def has_dir(self, path: str) -> bool:
        """Whether the kept `stat` answer for `path` says there is a directory at it."""
        entry = self._entries.results.get(path)
        return entry is not None and entry.is_dir

    async def working_dir(self) -> str:
        if self._working_dir is None:
            self._working_dir = await self.wrapped.working_dir()
        return self._working_dir

    async def exists(self, path: str) -> bool:
        return self._exists.get(path) if path in self._exists else await self.wrapped.exists(path)

    async def read_bytes(self, path: str) -> bytes:
        return self._contents.get(path) if path in self._contents else await self.wrapped.read_bytes(path)

    async def stat(self, path: str) -> FileEntry:
        if path not in self._entries:
            await self._entries.ask(path)
        return self._entries.get(path)

    async def realpath(self, path: str) -> str:
        if path not in self._real_paths:
            await self._real_paths.ask(path)
        return self._real_paths.get(path)
