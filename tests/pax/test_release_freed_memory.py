"""Pax returns the heap that a turn's whole-history saves freed, once the turn settles or a conversation loads."""

import asyncio
from collections.abc import AsyncIterator, Callable
from pathlib import Path
from unittest.mock import Mock

import anyio
import pytest

from pydantic_ai import Agent
from pydantic_ai.messages import ModelMessage
from pydantic_ai.models.function import AgentInfo, FunctionModel, StreamFunctionDef
from pydantic_ai.models.test import TestModel
from pydantic_ai_harness.step_persistence.conversations import SqliteSessionStore
from pydantic_ai_pax.runtime import memory
from pydantic_ai_pax.runtime.session import Session
from tests._timeouts import READINESS_WAIT_TIMEOUT


class Glibc:
    """Stands in for libc: counts `malloc_trim` calls and wakes whoever is waiting for the next one."""

    def __init__(self, loop: asyncio.AbstractEventLoop) -> None:
        self._loop = loop
        self.trims: list[int] = []
        self._trimmed = anyio.Event()

    def malloc_trim(self, pad: int) -> int:
        self._loop.call_soon_threadsafe(self._record, pad)
        return 1

    def _record(self, pad: int) -> None:
        self.trims.append(pad)
        self._trimmed.set()

    async def settled(self) -> int:
        """The number of trims once the background trim of the last action has run."""
        with anyio.fail_after(READINESS_WAIT_TIMEOUT):
            await self._trimmed.wait()
        self._trimmed = anyio.Event()
        return len(self.trims)


@pytest.fixture
async def glibc(monkeypatch: pytest.MonkeyPatch) -> Glibc:
    libc = Glibc(asyncio.get_running_loop())

    def load(name: str | None) -> Glibc:
        return libc

    monkeypatch.setattr(memory.ctypes, 'CDLL', load)
    monkeypatch.setattr(memory.sys, 'platform', 'linux')
    return libc


async def failing(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[str]:
    raise RuntimeError('model failed')
    yield ''


async def cancelled(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[str]:
    raise anyio.get_cancelled_exc_class()()
    yield ''


async def test_each_settled_turn_and_each_resume_trims_once(tmp_path: Path, glibc: Glibc) -> None:
    store = SqliteSessionStore(database=tmp_path / 'sessions.db')
    session = Session(Agent(TestModel()), deps=None, conversations=store, workspace=tmp_path)
    first = session.conversation_id
    await session.prompt('hello')
    assert await glibc.settled() == 1
    await session.prompt('again')
    assert await glibc.settled() == 2
    await session.clear()
    await session.resume(first)
    assert await glibc.settled() == 3
    assert glibc.trims == [0, 0, 0]


@pytest.mark.parametrize(
    ('model', 'expected'),
    [
        pytest.param(failing, RuntimeError, id='failed'),
        pytest.param(cancelled, asyncio.CancelledError, id='cancelled'),
    ],
)
async def test_a_failed_or_cancelled_turn_trims_too(
    tmp_path: Path, glibc: Glibc, model: StreamFunctionDef, expected: type[BaseException]
) -> None:
    store = SqliteSessionStore(database=tmp_path / 'sessions.db')
    session = Session(Agent(FunctionModel(stream_function=model)), deps=None, conversations=store, workspace=tmp_path)
    with pytest.raises(expected):
        await session.prompt('hello')
    assert await glibc.settled() == 1


def _no_malloc_trim(name: str | None) -> object:
    return object()  # No `malloc_trim`, as in musl.


def _missing_libc(name: str | None) -> object:
    raise OSError('no libc')


@pytest.mark.parametrize(
    ('platform', 'loader', 'expected_loads'),
    [
        pytest.param('linux', _no_malloc_trim, [None], id='musl-no-malloc-trim'),
        pytest.param('linux', _missing_libc, [None], id='libc-load-oserror'),
        pytest.param('darwin', _no_malloc_trim, [], id='non-linux'),
    ],
)
def test_releasing_memory_does_nothing_where_it_cannot(
    platform: str,
    loader: Callable[[str | None], object],
    expected_loads: list[str | None],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    loaded: list[str | None] = []

    def load(name: str | None) -> object:
        loaded.append(name)
        return loader(name)

    monkeypatch.setattr(memory.ctypes, 'CDLL', load)
    monkeypatch.setattr(memory.sys, 'platform', platform)
    memory.release_freed_memory()
    assert loaded == expected_loads


@pytest.mark.parametrize(('platform', 'started'), [('linux', True), ('darwin', False)])
def test_releasing_memory_soon_starts_a_thread_only_on_linux(
    platform: str, started: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Not a VCR test: it pins which platforms start a local trimming thread, which no model request shows."""
    thread = Mock()
    monkeypatch.setattr(memory.threading, 'Thread', thread)
    monkeypatch.setattr(memory.sys, 'platform', platform)
    memory.release_freed_memory_soon()
    assert thread.return_value.start.called is started
