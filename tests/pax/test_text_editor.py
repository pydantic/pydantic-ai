"""Editors close when the menu worker that opened them is cancelled."""

import shlex
import sys
import threading
import time
from asyncio import Future
from collections.abc import Callable
from functools import partial
from pathlib import Path

import anyio
import pytest
from prompt_toolkit.application import create_app_session
from prompt_toolkit.input import create_pipe_input
from prompt_toolkit.output import DummyOutput

from pydantic_ai_pax.ui.menus import text_editor
from pydantic_ai_pax.ui.menus.menu_worker import run_worker
from pydantic_ai_pax.ui.menus.text_editor import build_text_area, cancel_on_stop, edit_text, launch_editor
from tests._timeouts import READINESS_WAIT_TIMEOUT


async def _seconds_to_cancel(operation: Callable[[], object]) -> float:
    """How long `run_worker(operation)` takes to return when its owner cancels it as it starts."""
    started = threading.Event()

    def start() -> object:
        started.set()
        return operation()

    begin = time.monotonic()
    async with anyio.create_task_group() as tasks:
        tasks.start_soon(run_worker, start)
        await anyio.to_thread.run_sync(started.wait, READINESS_WAIT_TIMEOUT)
        tasks.cancel_scope.cancel()
    return time.monotonic() - begin


@pytest.mark.subprocess(reason='runs a Python script as `$EDITOR`')
async def test_cancelling_the_worker_stops_an_external_editor(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(sys, 'platform', 'linux')
    monkeypatch.delenv('VISUAL', raising=False)
    monkeypatch.setenv(
        'EDITOR', shlex.join([sys.executable, '-c', f'import time; time.sleep({READINESS_WAIT_TIMEOUT})'])
    )
    assert await _seconds_to_cancel(partial(edit_text, 'text', title='Edit')) < READINESS_WAIT_TIMEOUT


@pytest.mark.subprocess(reason='runs a Python script as the editor')
def test_an_editor_that_ignores_terminate_is_killed(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    ready = tmp_path / 'ready'
    monkeypatch.setattr(text_editor, 'worker_stopping', ready.exists)
    monkeypatch.setattr(text_editor, 'TERMINATE_GRACE_SECONDS', 0.01)
    script = (
        'import pathlib, signal, sys, time; signal.signal(signal.SIGTERM, signal.SIG_IGN); '
        f'pathlib.Path(sys.argv[1]).touch(); time.sleep({READINESS_WAIT_TIMEOUT})'
    )
    assert launch_editor([sys.executable, '-c', script, str(ready)]) != 0


async def test_cancelling_the_worker_closes_the_built_in_editor(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv('VISUAL', raising=False)
    monkeypatch.delenv('EDITOR', raising=False)
    with create_pipe_input() as pipe, create_app_session(input=pipe, output=DummyOutput()):
        release = threading.Timer(READINESS_WAIT_TIMEOUT, pipe.send_text, ['\x1b'])
        release.start()
        try:
            await _seconds_to_cancel(partial(edit_text, 'text', title='Edit'))
            assert not release.finished.is_set(), 'the fallback Esc, not cancellation, closed the editor'
        finally:
            release.cancel()


async def test_stopping_leaves_a_built_in_editor_the_user_already_closed(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(text_editor, 'worker_stopping', lambda: True)
    with create_pipe_input() as pipe, create_app_session(input=pipe, output=DummyOutput()):
        app = build_text_area(title='Edit', text='text')
        app.future = Future()
        app.future.set_result('saved')
        await cancel_on_stop(app)
        assert app.future.result() == 'saved'
