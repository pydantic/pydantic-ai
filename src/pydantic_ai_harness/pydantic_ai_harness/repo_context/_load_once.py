"""A workspace that answers each question `RepoContext` asks while it loads a run's files once."""

from __future__ import annotations

from collections.abc import Awaitable, Callable, Iterable
from dataclasses import dataclass
from functools import partial
from types import TracebackType
from typing import Generic, Literal, TypeAlias, TypeVar

from pydantic import TypeAdapter

from pydantic_ai._utils import gather
from pydantic_ai.durable_exec import UnitRunner
from pydantic_ai.durable_exec._workspace import WorkspaceCall, WorkspaceCallResult, execute_call, raise_error
from pydantic_ai.workspaces import FileEntry, Workspace, WrapperWorkspace

_AnswerT = TypeVar('_AnswerT')

_Method: TypeAlias = Literal['exists', 'read_bytes', 'realpath', 'stat']

Question: TypeAlias = tuple[_Method, str]
"""A workspace call that changes nothing, and the path it's about."""

_MOST_AT_ONCE = 8
"""How many calls run side by side: a conservative default rather than a property of `RepoContext`. By default an SSH
server refuses more than 10 sessions on a connection, and drops connections past 10 that are still logging in."""


ReserveUnit: TypeAlias = Callable[[], Awaitable[UnitRunner | None]]
"""Reserves the durable unit of the next call made alongside others, or returns `None` where a call needs none."""

_CALL_RESULT = TypeAdapter(WorkspaceCallResult)


@dataclass
class _Failure:
    error: Exception
    traceback: TracebackType | None


class _Answers(Generic[_AnswerT]):
    """What one workspace method answered for each path: what it returned, or the error it raised."""

    def __init__(
        self,
        method: Callable[[str], Awaitable[_AnswerT]],
        from_unit: Callable[[WorkspaceCallResult], _AnswerT],
        ends_run: Callable[[Exception], bool],
    ) -> None:
        self._method = method
        self._from_unit = from_unit
        self._ends_run = ends_run
        self.results: dict[str, _AnswerT] = {}
        self.failures: dict[str, _Failure] = {}

    def __contains__(self, path: str) -> bool:
        return path in self.results or path in self.failures

    async def ask(self, path: str, in_unit: Callable[[], Awaitable[WorkspaceCallResult]] | None = None) -> None:
        """Ask about `path`, with `in_unit` making the call when it has a durable unit of its own."""
        try:
            self.results[path] = await self._method(path) if in_unit is None else self._from_unit(await in_unit())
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

    `reserve_unit` is for a durable engine that tells steps apart by the order they start in: each call made alongside
    others runs in the unit it returns.
    """

    # A kept answer makes no call, so only the wrapped workspace opens spans. An operation that isn't overridden would
    # open its own, also while a durable run replays, so each one a load calls is overridden, kept or not.
    _traces_own_calls = False

    def __init__(
        self,
        wrapped: Workspace,
        *,
        looks_ahead: bool,
        ends_run: Callable[[Exception], bool],
        reserve_unit: ReserveUnit | None = None,
    ) -> None:
        super().__init__(wrapped)
        self.looks_ahead = looks_ahead
        self.ends_run = ends_run
        self._reserve_unit = reserve_unit
        self._working_dir: str | None = None
        self._exists = _Answers(wrapped.exists, lambda result: result.flag, ends_run)
        self._contents = _Answers(wrapped.read_bytes, lambda result: result.data, ends_run)
        self._real_paths = _Answers(wrapped.realpath, lambda result: result.text, ends_run)
        self._entries = _Answers(wrapped.stat, lambda result: result.entries[0], ends_run)
        self._answers: dict[_Method, _Answers[bool] | _Answers[bytes] | _Answers[str] | _Answers[FileEntry]] = {
            'exists': self._exists,
            'read_bytes': self._contents,
            'realpath': self._real_paths,
            'stat': self._entries,
        }

    async def ask_together(self, questions: Iterable[Question]) -> None:
        """Ask those of `questions` that have no answer yet side by side, and return once each has one.

        A batch starts once the one before it ended, and a call that fails doesn't stop the others, so a replay of a
        durable run makes the same calls whichever ends first. The units of a batch are reserved in the order given
        before any of its calls starts, so each finds its own recorded answer. A call on its own needs none.
        """
        asked: Iterable[Question] = dict.fromkeys(questions)
        pending: list[Question] = [(method, path) for method, path in asked if path not in self._answers[method]]
        for start in range(0, len(pending), _MOST_AT_ONCE):
            batch = pending[start : start + _MOST_AT_ONCE]
            reserve = self._reserve_unit if len(batch) > 1 else None
            units = [await reserve() if reserve is not None else None for _ in batch]
            try:
                await gather(
                    *(
                        self._answers[method].ask(
                            path, None if unit is None else partial(self._call_in_unit, unit, method, path)
                        )
                        for (method, path), unit in zip(batch, units)
                    )
                )
            except BaseExceptionGroup as signals:
                # What gets here ends the run, whichever call raised it: a failure is kept as an answer instead. An
                # engine doesn't look for its signal inside a group, so one goes on alone.
                raise signals.exceptions[0] from None

    async def _call_in_unit(self, run_unit: UnitRunner, method: _Method, path: str) -> WorkspaceCallResult:
        """Make one call in its unit, which records what a workspace is expected to raise as data, as a step does.

        So the error keeps its type, whichever serializer the engine records a unit's own error with.
        """

        async def call() -> str:
            result = await execute_call(self.wrapped, WorkspaceCall(method=method, path=path))
            return _CALL_RESULT.dump_json(result).decode()

        result = _CALL_RESULT.validate_json(await run_unit(call))
        if result.error is not None:
            raise_error(result.error)
        return result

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
