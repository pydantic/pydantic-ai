"""Pax returns the heap that a turn's whole-history saves freed, once the turn settles or a conversation loads."""

import threading
from collections.abc import AsyncIterator
from pathlib import Path

import anyio
import pytest

from pydantic_ai import Agent
from pydantic_ai.messages import ModelMessage
from pydantic_ai.models.function import AgentInfo, FunctionModel, StreamFunctionDef
from pydantic_ai.models.test import TestModel
from pydantic_ai_harness.step_persistence.conversations import SqliteSessionStore
from pydantic_ai_pax.runtime import memory
from pydantic_ai_pax.runtime.session import Session


class Glibc:
    """Stands in for libc: counts `malloc_trim` calls and wakes whoever is waiting for the next one."""

    def __init__(self) -> None:
        self.trims: list[int] = []
        self.trimmed = threading.Event()

    def malloc_trim(self, pad: int) -> int:
        self.trims.append(pad)
        self.trimmed.set()
        return 1

    async def settled(self) -> int:
        """The number of trims once the background trim of the last action has run."""
        assert await anyio.to_thread.run_sync(self.trimmed.wait, 5)
        self.trimmed.clear()
        return len(self.trims)


@pytest.fixture
def glibc(monkeypatch: pytest.MonkeyPatch) -> Glibc:
    libc = Glibc()
    monkeypatch.setattr(memory.ctypes, 'CDLL', lambda name: libc)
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


@pytest.mark.parametrize('model', [failing, cancelled])
async def test_a_failed_or_cancelled_turn_trims_too(tmp_path: Path, glibc: Glibc, model: StreamFunctionDef) -> None:
    store = SqliteSessionStore(database=tmp_path / 'sessions.db')
    session = Session(Agent(FunctionModel(stream_function=model)), deps=None, conversations=store, workspace=tmp_path)
    with pytest.raises((RuntimeError, anyio.get_cancelled_exc_class())):
        await session.prompt('hello')
    assert await glibc.settled() == 1


def test_releasing_memory_does_nothing_where_it_cannot(monkeypatch: pytest.MonkeyPatch) -> None:
    loaded: list[str | None] = []

    def load(name: str | None) -> object:
        loaded.append(name)
        return object()  # No `malloc_trim`, as in musl.

    monkeypatch.setattr(memory.ctypes, 'CDLL', load)
    monkeypatch.setattr(memory.sys, 'platform', 'linux')
    memory.release_freed_memory()
    assert loaded == [None]

    def refuse(name: str | None) -> object:
        raise OSError('no libc')

    monkeypatch.setattr(memory.ctypes, 'CDLL', refuse)
    memory.release_freed_memory()

    loaded.clear()
    monkeypatch.setattr(memory.ctypes, 'CDLL', load)
    monkeypatch.setattr(memory.sys, 'platform', 'darwin')
    memory.release_freed_memory()
    assert loaded == []
