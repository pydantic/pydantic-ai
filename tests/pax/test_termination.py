"""`SIGTERM`, `SIGHUP` and a closed terminal end `chat` as `/exit` does, saving what the turn made so far.

Not VCR tests: the signals land in local `FunctionModel` turns with no provider request.
"""

import asyncio
import errno
import os
import signal
import subprocess
import sys
import threading
from collections.abc import AsyncIterator
from io import StringIO
from pathlib import Path
from queue import SimpleQueue
from types import FrameType

import anyio
import anyio.lowlevel
import anyio.to_thread
import pytest
from prompt_toolkit.application import create_app_session
from prompt_toolkit.history import InMemoryHistory
from prompt_toolkit.input import create_pipe_input
from prompt_toolkit.output import DummyOutput
from rich.console import Console

from pydantic_ai import Agent
from pydantic_ai.messages import ModelMessage
from pydantic_ai.models.function import AgentInfo, FunctionModel
from pydantic_ai_harness.step_persistence.conversations import SqliteSessionStore
from pydantic_ai_pax import app, chat
from pydantic_ai_pax.cli.self_update import Updates
from pydantic_ai_pax.commands import Commands
from pydantic_ai_pax.config import PluginSettings
from pydantic_ai_pax.config.settings_store import SettingsStore
from pydantic_ai_pax.plugins import Plugin, SessionEnd
from pydantic_ai_pax.runtime import session_runtime, termination
from pydantic_ai_pax.runtime.interrupt_note import INTERRUPT_NOTE
from pydantic_ai_pax.runtime.process import PaxProcess
from pydantic_ai_pax.runtime.termination import end_on_signals
from pydantic_ai_pax.ui.prompt import interrupts as interrupts_module
from pydantic_ai_pax.ui.prompt.image_input import ImageInput
from pydantic_ai_pax.ui.prompt.interrupts import SHUTDOWN_LIMIT, Interrupts
from pydantic_ai_pax.ui.prompt.live_prompt import LivePrompt
from tests._timeouts import READINESS_WAIT_TIMEOUT
from tests.pax.test_app_edges import inputs
from tests.pax.test_session_runtime import runtime_over

if sys.platform != 'win32':  # pragma: no branch
    import termios

if sys.platform == 'win32':  # pragma: no cover
    pytest.skip('Pax handles neither signal on Windows', allow_module_level=True)

ENDED: list[str] = []
"""What `Ends` saw, since the loader builds the plugin itself."""


class Ends(Plugin):
    """Records the session's end, during which another signal comes."""

    async def on_session_end(self, event: SessionEnd) -> None:
        if signal.getsignal(signal.SIGTERM) is signal.SIG_DFL:
            ENDED.append('a second SIGTERM kills')
            signal.raise_signal(signal.SIGHUP)
        else:
            ENDED.append('no signal yet')
            signal.raise_signal(signal.SIGTERM)
        await anyio.lowlevel.checkpoint()
        ENDED.append(event.reason)


class Installs(Updates):
    """Has `/update` install a build at once."""

    async def command(self, args: list[str]) -> str:
        self.restart_required = True
        self.relaunch = '/tools/pax'
        return 'Installed.'


@pytest.fixture
def limits(monkeypatch: pytest.MonkeyPatch) -> SimpleQueue[tuple[float, int]]:
    """The time limits set, each from a thread of its own, which would otherwise end the test process."""
    ENDED.clear()
    limits: SimpleQueue[tuple[float, int]] = SimpleQueue()

    def record(seconds: float, status: int) -> None:
        limits.put((seconds, status))

    monkeypatch.setattr(termination, '_exit_after', record)
    return limits


async def run_chat(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    *,
    signum: signal.Signals | None = None,
    idle: bool = False,
    plugins: bool = True,
    last: str = '/exit',
) -> None:
    """`chat` through one turn, which `signum` interrupts after part of its reply, or if `idle` at the next prompt.

    With no `signum`, `last` is typed after the turn.
    """

    async def reply(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[str]:
        yield 'partial reply'
        if signum is not None and not idle:
            signal.raise_signal(signum)
            await anyio.sleep_forever()

    lines = ['go']

    async def wait_at_the_prompt(prompt: object, label: str, **kwargs: object) -> str:
        if lines:
            return lines.pop()
        assert signum is not None
        signal.raise_signal(signum)
        await anyio.sleep_forever()
        raise AssertionError('the signal ends the wait')  # pragma: no cover

    inputs(monkeypatch, ['go', last])
    if idle:
        monkeypatch.setattr('pydantic_ai_pax.ui.prompt.terminal.PromptSession.prompt_async', wait_at_the_prompt)
    resumable: list[str] = []
    try:
        await chat(
            Agent(FunctionModel(stream_function=reply)),
            deps=None,
            console=Console(file=StringIO()),
            store=SettingsStore(tmp_path / 'config.db'),
            builtin_plugins=[PluginSettings(id='ends', factory='tests.pax.test_termination:Ends')] if plugins else [],
            on_resumable_exit=lambda session_id, folder: resumable.append(session_id),
        )
    finally:
        assert len(resumable) == 1


async def saved(folder: Path) -> str:
    """The messages of the one conversation saved."""
    store = SqliteSessionStore(database=folder / 'sessions.db')
    [summary] = await store.listing()
    return str((await store.get(conversation_id=summary.id)).messages)


@pytest.mark.parametrize('signum', [signal.SIGTERM, signal.SIGHUP])
async def test_a_signal_during_a_turn_saves_the_reply_and_ends_the_session(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, limits: SimpleQueue[tuple[float, int]], signum: signal.Signals
) -> None:
    """The `SIGHUP` that comes as the plugin ends neither kills the process nor gives it more time."""
    with pytest.raises(SystemExit) as exited:
        await run_chat(tmp_path, monkeypatch, signum=signum)
    assert exited.value.code == 128 + signum
    assert ENDED == ['a second SIGTERM kills', 'exit']
    assert 'partial reply' in await saved(tmp_path)
    limit = await anyio.to_thread.run_sync(limits.get, True, READINESS_WAIT_TIMEOUT)
    assert limit == (SHUTDOWN_LIMIT, 128 + signum)
    assert limits.empty()
    assert signal.getsignal(signal.SIGTERM) is signal.getsignal(signal.SIGHUP) is signal.SIG_DFL


@pytest.mark.parametrize('signum', [signal.SIGTERM, signal.SIGHUP])
async def test_a_signal_at_the_prompt_ends_the_session(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, limits: SimpleQueue[tuple[float, int]], signum: signal.Signals
) -> None:
    with pytest.raises(SystemExit) as exited:
        await run_chat(tmp_path, monkeypatch, signum=signum, idle=True)
    assert exited.value.code == 128 + signum
    assert ENDED == ['a second SIGTERM kills', 'exit']
    assert 'partial reply' in await saved(tmp_path)


@pytest.mark.parametrize('last', ['/exit', '/reload', '/update now'])
async def test_a_signal_while_the_session_closes_lets_it_finish(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, limits: SimpleQueue[tuple[float, int]], last: str
) -> None:
    """After `/reload` or `/update`, Pax ends instead of restarting, so `chat` still reports the session to resume."""
    reloads: list[object] = []
    monkeypatch.setattr(app, 'reload_pax', reloads.append)
    monkeypatch.setattr(session_runtime, 'Updates', Installs)
    with pytest.raises(SystemExit) as exited:
        await run_chat(tmp_path, monkeypatch, last=last)
    assert exited.value.code == 128 + signal.SIGTERM
    assert ENDED == ['no signal yet', 'exit']
    assert reloads == []


async def test_ignored_and_handled_signals_stay_as_they_are(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, limits: SimpleQueue[tuple[float, int]]
) -> None:
    """`nohup` ignores `SIGHUP`, and an application that embeds `chat` may handle `SIGTERM` itself."""
    handled: list[int] = []

    def handle(signum: int, frame: FrameType | None) -> None:
        handled.append(signum)

    before = signal.signal(signal.SIGHUP, signal.SIG_IGN), signal.signal(signal.SIGTERM, handle)
    try:
        with end_on_signals():
            signal.raise_signal(signal.SIGHUP)
            signal.raise_signal(signal.SIGTERM)
        assert handled == [signal.SIGTERM]
        assert limits.empty()
        await run_chat(tmp_path, monkeypatch, plugins=False)
        assert (signal.getsignal(signal.SIGHUP), signal.getsignal(signal.SIGTERM)) == (signal.SIG_IGN, handle)
    finally:
        signal.signal(signal.SIGHUP, before[0])
        signal.signal(signal.SIGTERM, before[1])


async def test_a_handled_sigterm_stays_handled_after_a_sighup(limits: SimpleQueue[tuple[float, int]]) -> None:
    def handle(signum: int, frame: FrameType | None) -> None:
        raise AssertionError('no SIGTERM comes')  # pragma: no cover

    before = signal.signal(signal.SIGTERM, handle)
    try:
        with pytest.raises(SystemExit), end_on_signals():
            signal.raise_signal(signal.SIGHUP)
            assert signal.getsignal(signal.SIGTERM) is handle
    finally:
        signal.signal(signal.SIGTERM, before)


async def test_a_signal_before_the_session_starts_cancels_its_start(limits: SimpleQueue[tuple[float, int]]) -> None:
    with pytest.raises(SystemExit), end_on_signals() as ending:
        signal.raise_signal(signal.SIGTERM)
        await anyio.lowlevel.checkpoint()
        with anyio.CancelScope() as scope:
            ending.cancels(scope)
            await anyio.sleep_forever()


@pytest.mark.parametrize(('signalled', 'code'), [(True, 128 + signal.SIGTERM), (False, 0)])
async def test_a_signal_overrides_a_restart(limits: SimpleQueue[tuple[float, int]], signalled: bool, code: int) -> None:
    """`/update` ends `chat` with a `SystemExit` that restarts Pax."""
    with pytest.raises(SystemExit) as exited, end_on_signals():
        if signalled:
            signal.raise_signal(signal.SIGTERM)
        raise SystemExit(0)
    assert exited.value.code == code


def test_outside_the_main_thread_the_signals_are_left_alone() -> None:
    seen: list[bool] = []

    async def main() -> None:
        with end_on_signals():
            seen.append(signal.getsignal(signal.SIGTERM) is signal.SIG_DFL)

    thread = threading.Thread(target=anyio.run, args=(main,))
    thread.start()
    thread.join()
    assert seen == [True]


async def test_output_goes_nowhere_only_once_its_terminal_is_gone(limits: SimpleQueue[tuple[float, int]]) -> None:
    leader, follower = os.openpty()
    stderr = os.dup(2)
    try:
        os.dup2(follower, 2)
        with pytest.raises(SystemExit), end_on_signals():
            signal.raise_signal(signal.SIGHUP)
            assert os.isatty(2)
            os.close(leader)
            with pytest.raises(OSError):
                os.write(2, b'lost')
            signal.raise_signal(signal.SIGHUP)
            assert os.write(2, b'nowhere') == 7
    finally:
        os.dup2(stderr, 2)
        os.close(stderr)
        os.close(follower)


def closed_terminal() -> OSError:
    return OSError(errno.EIO, 'Input/output error')


@pytest.mark.parametrize(
    'error',
    [closed_terminal(), ExceptionGroup('', [closed_terminal(), ExceptionGroup('', [closed_terminal()])])],
    ids=['alone', 'grouped'],
)
async def test_a_closed_terminal_error_after_sighup_exits_with_the_signal(
    limits: SimpleQueue[tuple[float, int]], error: Exception
) -> None:
    """Not a VCR test: it raises in the body of `end_on_signals` with no provider request."""
    with pytest.raises(SystemExit) as exited, end_on_signals():
        signal.raise_signal(signal.SIGHUP)
        raise error
    assert exited.value.code == 128 + signal.SIGHUP


@pytest.mark.parametrize(
    ('error', 'signum'),
    [
        (ExceptionGroup('', [closed_terminal(), ValueError()]), signal.SIGHUP),
        (OSError(errno.ENOSPC, 'No space left on device'), signal.SIGHUP),
        (closed_terminal(), signal.SIGTERM),
        (closed_terminal(), None),
    ],
    ids=['mixed', 'other-errno', 'after-sigterm', 'no-signal'],
)
async def test_other_errors_leave_the_body_as_they_are(
    limits: SimpleQueue[tuple[float, int]], error: Exception, signum: signal.Signals | None
) -> None:
    """Not a VCR test: it raises in the body of `end_on_signals` with no provider request."""
    with pytest.raises(type(error)) as raised, end_on_signals():
        if signum is not None:
            signal.raise_signal(signum)
        raise error
    assert raised.value is error


async def test_the_time_limit_ends_the_process(monkeypatch: pytest.MonkeyPatch) -> None:
    exits: list[int] = []
    exited = threading.Event()

    def end(status: int) -> None:
        exits.append(status)
        exited.set()

    monkeypatch.setattr(os, '_exit', end)
    monkeypatch.setattr(termination, 'SHUTDOWN_LIMIT', 0)
    with pytest.raises(SystemExit), end_on_signals():
        signal.raise_signal(signal.SIGTERM)
        # The body still runs when the limit ends the process.
        assert await anyio.to_thread.run_sync(exited.wait, READINESS_WAIT_TIMEOUT)
    assert exits == [128 + signal.SIGTERM]


async def close_the_terminal_during_a_turn(tmp_path: Path, *args: str) -> tuple[int, str]:
    """Run `termination_script` with `args`, close its terminal during a turn, and return its status and `stderr`."""
    leader, follower = os.openpty()
    termios.tcsetwinsize(follower, (40, 120))
    with (tmp_path / 'stderr').open('w+') as stderr:
        process = subprocess.Popen(
            [sys.executable, '-m', 'tests.pax.termination_script', str(tmp_path), *args],
            stdin=follower,
            stdout=follower,
            stderr=stderr,
            start_new_session=True,
            cwd=tmp_path,
            env={
                **{name: value for name, value in os.environ.items() if not name.startswith('COVERAGE_')},
                'PYTHONPATH': str(Path(__file__).parents[2]),
                'TERM': 'xterm-256color',
            },
        )
        os.close(follower)
        screen = b''

        def read_until(text: bytes) -> None:
            nonlocal screen
            while text not in screen:
                screen += os.read(leader, 65536)

        async def shows(text: str) -> None:
            await anyio.to_thread.run_sync(read_until, text.encode(), abandon_on_cancel=True)

        try:
            with anyio.fail_after(READINESS_WAIT_TIMEOUT):
                await shows('ready')
                os.write(leader, b'!until [ -e release ]; do sleep 0.01; done; echo line-$((1+1))')
                # Pax draws `ready` just before it takes the terminal, which until then turns Enter into a newline.
                await shows('shell mode')
                os.write(leader, b'\r')
                await shows('Ctrl+B')
                os.write(leader, b'\x02')
                await shows('to background')
                os.write(leader, b'go\r')
                await shows('partial reply')
                (tmp_path / 'release').touch()
                # `line-2` alone also shows in the panel while the command still runs.
                await shows('Ran in the background')
                os.close(leader)
                status = await anyio.to_thread.run_sync(process.wait, abandon_on_cancel=True)
        finally:
            process.kill()
            process.wait()
        stderr.seek(0)
        return status, stderr.read()


@pytest.mark.subprocess(reason='only a process with a controlling terminal gets `SIGHUP` as that terminal closes')
@pytest.mark.slow(reason='starts a real session in a fresh interpreter and waits for it to shut down')
@pytest.mark.parametrize('args', [[], ['repaint-first']], ids=['as-it-comes', 'repaint-first'])
async def test_closing_the_terminal_during_a_turn_saves_the_reply_and_the_finished_line(
    tmp_path: Path, args: list[str]
) -> None:
    """The kernel sends the signal, and every later write to the terminal fails with `EIO`.

    With `repaint-first`, a repaint fails before the signal is handled.

    Not a VCR test: the turn is a local `FunctionModel` one with no provider request.
    """
    status, errors = await close_the_terminal_during_a_turn(tmp_path, *args)
    assert (tmp_path / 'repaint-failed').exists() == bool(args), errors
    assert status == 128 + signal.SIGHUP, errors
    messages = await saved(tmp_path)
    assert 'partial reply' in messages
    assert 'line-2' in messages
    assert (tmp_path / 'ended').read_text() == 'exit'


@pytest.mark.subprocess(reason='only a process with a controlling terminal gets `SIGHUP` as that terminal closes')
@pytest.mark.slow(reason='starts a real session in a fresh interpreter and waits for it to shut down')
async def test_a_failed_repaint_ends_the_session_when_sighup_is_ignored(tmp_path: Path) -> None:
    """As under `nohup`, no signal ends the session, so the failure has to.

    Not a VCR test: the turn is a local `FunctionModel` one with no provider request.
    """
    _, errors = await close_the_terminal_during_a_turn(tmp_path, 'sighup-ignored')
    assert (tmp_path / 'repaint-failed').exists(), errors


@pytest.mark.subprocess(reason='only a process with a controlling terminal gets `SIGHUP` as that terminal closes')
@pytest.mark.slow(reason='starts a real session in a fresh interpreter and waits for it to shut down')
async def test_a_failed_repaint_saves_the_reply_when_sighup_is_ignored(tmp_path: Path) -> None:
    """With no signal, the failed repaint ends the session, once the cancelled turn is saved.

    Not a VCR test: the turn is a local `FunctionModel` one with no provider request.
    """
    status, errors = await close_the_terminal_during_a_turn(tmp_path, 'sighup-ignored')
    assert (tmp_path / 'repaint-failed').exists(), errors
    messages = await saved(tmp_path)
    assert 'partial reply' in messages, errors
    assert INTERRUPT_NOTE in messages, errors
    # The status is the interpreter's own, for a standard output it cannot flush.
    assert status == 120, errors
    assert (tmp_path / 'ended').read_text() == 'error'


@pytest.mark.subprocess(reason='only a process with a controlling terminal gets `SIGHUP` as that terminal closes')
@pytest.mark.slow(reason='starts a real session in a fresh interpreter and waits for it to shut down')
async def test_a_stuck_cleanup_does_not_keep_the_session_once_the_terminal_is_gone(tmp_path: Path) -> None:
    """No key can cancel the cleanup again, so the wait for it ends.

    Not a VCR test: the turn is a local `FunctionModel` one with no provider request.
    """
    status, errors = await close_the_terminal_during_a_turn(tmp_path, 'sighup-ignored', 'stuck-cleanup')
    assert (tmp_path / 'repaint-failed').exists(), errors
    assert status == 120, errors
    assert (tmp_path / 'ended').read_text() == 'error'


@pytest.mark.parametrize('code', [errno.EIO, errno.ENOSPC], ids=['closed-terminal', 'other'])
async def test_only_a_closed_terminal_is_ignored_by_the_interrupt_repaint(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, code: int
) -> None:
    """Not a VCR test: the repaint raises with no provider request."""
    runtime, _ = runtime_over(PaxProcess.open(SettingsStore(tmp_path / 'config.db')), tmp_path / 'project')
    with create_pipe_input() as pipe, create_app_session(input=pipe, output=DummyOutput()):
        editor = LivePrompt(
            console=Console(file=StringIO()),
            commands=Commands(),
            history=InMemoryHistory(),
            images=ImageInput(),
            interrupts=runtime.interrupts,
            toolbar=lambda: [('', 'ready')],
        )

    def paint() -> None:
        raise OSError(code, os.strerror(code))

    monkeypatch.setattr(editor, 'paint', paint)
    runtime.editor = editor
    repaint = runtime.interrupts.on_change
    assert repaint is not None
    if code == errno.EIO:
        repaint()
    else:
        with pytest.raises(OSError):
            repaint()
    assert runtime.interrupts.terminal_gone.is_set() is (code == errno.EIO)


async def test_the_wait_for_a_cancelled_operation_ends_once_the_terminal_is_gone(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A second `Task.cancel` does not end the wait, which still ends once the terminal is gone.

    Not a VCR test: the operation is local, with no provider request.
    """
    monkeypatch.setattr(interrupts_module, 'SHUTDOWN_LIMIT', 0.05)
    interrupts = Interrupts(signals=False)
    started, cancelled, release, finished = anyio.Event(), anyio.Event(), anyio.Event(), anyio.Event()

    async def operation() -> None:
        try:
            started.set()
            await anyio.sleep_forever()
        finally:
            cancelled.set()
            with anyio.CancelScope(shield=True):
                await release.wait()
            finished.set()

    running = asyncio.create_task(interrupts.run(operation()))
    await started.wait()
    running.cancel()
    await cancelled.wait()
    running.cancel()
    # The terminal still works, so there is no limit that could end the wait here instead.
    await anyio.wait_all_tasks_blocked()
    absorbed = not running.done()
    interrupts.terminal_gone.set()
    # Not `await running`: a timeout there would only cancel it again, which it absorbs.
    done, _ = await asyncio.wait({running}, timeout=READINESS_WAIT_TIMEOUT)
    ended_while_stuck = bool(done) and not finished.is_set()
    release.set()
    with anyio.fail_after(READINESS_WAIT_TIMEOUT):
        await finished.wait()
    with pytest.raises(asyncio.CancelledError):
        await running
    assert absorbed
    assert ended_while_stuck


async def test_a_terminal_lost_during_the_cleanup_ends_the_wait(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The terminal closes after the wait has begun, and a later stage repaint finds it gone.

    Not a VCR test: the operation is local, with no provider request.
    """
    monkeypatch.setattr(interrupts_module, 'SHUTDOWN_LIMIT', 0.05)
    runtime, _ = runtime_over(PaxProcess.open(SettingsStore(tmp_path / 'config.db')), tmp_path / 'project')
    with create_pipe_input() as pipe, create_app_session(input=pipe, output=DummyOutput()):
        editor = LivePrompt(
            console=Console(file=StringIO()),
            commands=Commands(),
            history=InMemoryHistory(),
            images=ImageInput(),
            interrupts=runtime.interrupts,
            toolbar=lambda: [('', 'ready')],
        )
    started, cleaning, lose, release, finished = (anyio.Event() for _ in range(5))

    def paint() -> None:
        if lose.is_set():
            raise OSError(errno.EIO, os.strerror(errno.EIO))

    monkeypatch.setattr(editor, 'paint', paint)
    runtime.editor = editor

    async def operation() -> None:
        try:
            started.set()
            await anyio.sleep_forever()
        finally:
            with anyio.CancelScope(shield=True):
                cleaning.set()
                await lose.wait()
                runtime.interrupts.set_stage('closing model')
                await release.wait()
                finished.set()

    running = asyncio.create_task(runtime.interrupts.run(operation()))
    await started.wait()
    running.cancel()
    await cleaning.wait()
    lose.set()
    # Not `await running`: a timeout there would only cancel it again, which it absorbs.
    done, _ = await asyncio.wait({running}, timeout=READINESS_WAIT_TIMEOUT)
    ended_while_stuck = bool(done) and not finished.is_set()
    release.set()
    with anyio.fail_after(READINESS_WAIT_TIMEOUT):
        await finished.wait()
    with pytest.raises(asyncio.CancelledError):
        await running
    assert ended_while_stuck
