"""SIGINT cancels operations without cancelling the interactive application.

Not VCR tests: they drive `Interrupts`, `Status`, and local `FunctionModel` turns directly with no provider request.
"""

import asyncio
import signal
import socket
import sys
import threading
from collections.abc import AsyncIterator
from io import StringIO
from pathlib import Path
from typing import Literal

import anyio
import pytest
from rich.console import Console
from rich.text import Text

from pydantic_ai import (
    Agent,
    FunctionToolCallEvent,
    FunctionToolResultEvent,
    ModelMessage,
    ModelRequest,
    PartStartEvent,
    TextPart,
    ToolCallPart,
    ToolReturnPart,
    UserError,
)
from pydantic_ai.models.function import AgentInfo, FunctionModel
from pydantic_ai_harness.peers import PeerMessagePart
from pydantic_ai_pax.config import PluginSettings, Settings
from pydantic_ai_pax.config.project_settings import ProjectSettings
from pydantic_ai_pax.config.settings_store import SettingsStore
from pydantic_ai_pax.plugins import Plugin, TurnEnd, TurnStart
from pydantic_ai_pax.runtime.session_runtime import SessionRuntime, create_shell
from pydantic_ai_pax.ui.prompt.interrupts import (
    CancelStage,
    Interrupts,
    InterruptStage,
    _drain,  # pyright: ignore[reportPrivateUsage]
)
from pydantic_ai_pax.ui.rendering.status import Status
from tests._timeouts import READINESS_WAIT_TIMEOUT
from tests.pax.test_live_prompt import editor
from tests.pax.test_tasks import task
from tests.pax.test_timers import _wait_until_idle  # pyright: ignore[reportPrivateUsage]

_TURN_END_HOOK_STATE: list[tuple[anyio.Event, anyio.Event, SessionRuntime[None, str], list[str]]] = []


class _SlowTurnEndPlugin(Plugin):
    async def on_turn_end(self, event: TurnEnd) -> None:
        entered, release, shell, frames = _TURN_END_HOOK_STATE[0]
        entered.set()
        assert shell.editor is not None
        frames.extend(Text.from_ansi(row).plain for row in shell.editor.frame())
        await release.wait()


_TURN_START_SENDS: list[tuple[SessionRuntime[None, str], list[str]]] = []


class _SendOnTurnStartPlugin(Plugin):
    async def on_turn_start(self, event: TurnStart) -> None:
        shell, deliveries = _TURN_START_SENDS[0]
        deliveries.append(shell.send_message('peer hello', sender='bob'))


def wakeup_fd() -> int:
    """The process's signal wakeup fd, which only setting it reads."""
    fd = signal.set_wakeup_fd(-1)
    signal.set_wakeup_fd(fd, warn_on_full_buffer=False)
    return fd


async def test_worker_thread_does_not_install_signals() -> None:
    completed: list[bool] = []

    async def operation() -> None:
        completed.append(True)

    def worker() -> bool:
        return asyncio.run(Interrupts().run(operation()))

    original = signal.getsignal(signal.SIGINT)
    assert await asyncio.to_thread(worker)
    assert completed == [True]
    assert signal.getsignal(signal.SIGINT) == original


async def test_interruption_is_about_its_owner_s_operation_not_the_newest() -> None:
    """`interruption` reports the cancel of the operation run for its owner, even while a newer one runs."""
    interrupts = Interrupts(signals=False)
    owner = object()
    turn_started, command_started, finish_turn = asyncio.Event(), asyncio.Event(), asyncio.Event()

    async def turn() -> None:
        turn_started.set()
        try:
            await finish_turn.wait()
        finally:
            # A cancel of its own may come after one that doesn't hold, as when the user presses Esc.
            assert interrupts.interruption(owner) is False
            interrupts.cancel(exit_on_repeat=False, hold=True)
            assert interrupts.interruption(owner) is True

    async def command() -> None:
        command_started.set()
        await anyio.sleep_forever()

    turn_run = asyncio.create_task(interrupts.run(turn(), owner=owner))
    await turn_started.wait()
    assert interrupts.interruption(owner) is None
    command_run = asyncio.create_task(interrupts.run(command()))
    await command_started.wait()
    # Cancelling the newer operation, even to hold, is not a cancel of the owner's.
    interrupts.cancel(exit_on_repeat=False)
    assert interrupts.interrupting
    assert interrupts.interruption(owner) is None
    assert interrupts.interruption(object()) is None, 'none runs for another owner'
    assert not await command_run
    interrupts.cancel(exit_on_repeat=False, hold=False)
    assert not await turn_run
    assert interrupts.last_hold
    assert interrupts.interruption(owner) is None, 'no operation runs for it any more'


async def test_overlapping_runs_give_ctrl_c_back_whichever_ends_first() -> None:
    """Three runs take Ctrl+C in turn and the first ends first: Ctrl+C ends where it started, not with a finished run."""
    original = signal.getsignal(signal.SIGINT)
    original_wakeup_fd = wakeup_fd()
    interrupts = Interrupts()
    started = [asyncio.Event() for _ in range(3)]
    finish = [asyncio.Event() for _ in range(3)]

    async def operation(index: int) -> None:
        started[index].set()
        await finish[index].wait()

    async def run(index: int) -> bool:
        if index:
            await started[index - 1].wait()
        return await interrupts.run(operation(index))

    runs = [asyncio.create_task(run(index)) for index in range(3)]
    await started[2].wait()
    for index in (0, 2, 1):
        # A run still holding Ctrl+C keeps the loop waking for it.
        assert wakeup_fd() != -1
        finish[index].set()
        assert await runs[index]
        # Ctrl+C cancels whichever run is still going, as long as one is.
        assert interrupts.active == (index != 1)
    assert signal.getsignal(signal.SIGINT) is original
    assert wakeup_fd() == original_wakeup_fd


async def test_a_replaced_run_takes_ctrl_c_again_on_focus() -> None:
    """The terminal moves back to a session whose Ctrl+C another took meanwhile: each gives it back once."""
    original = signal.getsignal(signal.SIGINT)
    first, second = Interrupts(), Interrupts()
    started = [asyncio.Event(), asyncio.Event()]
    finish = [asyncio.Event(), asyncio.Event()]

    async def operation(index: int) -> None:
        started[index].set()
        await finish[index].wait()

    one = asyncio.create_task(first.run(operation(0)))
    await started[0].wait()
    two = asyncio.create_task(second.run(operation(1)))
    await started[1].wait()
    first.focus(signals=True)
    finish[0].set()
    assert await one
    finish[1].set()
    assert await two
    assert signal.getsignal(signal.SIGINT) is original


@pytest.mark.parametrize('double', [False, True])
async def test_interrupt_cleans_up_and_preserves_parent(double: bool) -> None:
    interrupts = Interrupts()
    cleaned = asyncio.Event()
    original = signal.getsignal(signal.SIGINT)
    original_wakeup_fd = wakeup_fd()

    async def operation() -> None:
        try:
            signal.raise_signal(signal.SIGINT)
            await asyncio.Event().wait()
        finally:
            if double:
                signal.raise_signal(signal.SIGINT)
            await asyncio.sleep(0)
            cleaned.set()

    assert not await interrupts.run(operation())
    assert cleaned.is_set()
    assert interrupts.exit_requested == double
    assert signal.getsignal(signal.SIGINT) == original
    assert wakeup_fd() == original_wakeup_fd
    current = asyncio.current_task()
    assert current is not None
    assert current.cancelling() == 0

    async def next_operation() -> None:
        return

    assert await interrupts.run(next_operation())


async def test_signal_cancels_from_the_loop() -> None:
    """Ctrl+C can land inside an asyncio callback, such as `asyncio.shield` settling its result, which must finish first."""

    async def operation() -> None:
        current = asyncio.current_task()
        assert current is not None
        signal.raise_signal(signal.SIGINT)
        assert current.cancelling() == 0
        await asyncio.Event().wait()

    assert not await Interrupts().run(operation())


@pytest.mark.skipif(sys.platform == 'win32', reason='`signal.pthread_kill` is POSIX-only')
async def test_signal_wakes_an_idle_loop() -> None:
    """Ctrl+C must wake a loop with nothing else to do, as while a quiet `!command` runs.

    Python runs a signal handler on the main thread between bytecodes, so a signal that does not
    interrupt the selector, such as one handled on another thread or just before the loop blocks,
    waits for the loop's next event.
    """
    idle = threading.Event()

    def send() -> None:
        idle.wait()
        # This thread, not the main one, handles it, as the kernel may choose: the selector goes on waiting.
        signal.pthread_kill(threading.get_ident(), signal.SIGINT)

    sender = threading.Thread(target=send)
    loop = asyncio.get_running_loop()
    next_event = asyncio.Event()

    async def operation() -> None:
        sender.start()
        loop.call_soon(idle.set)
        await asyncio.Event().wait()

    timer = loop.call_later(5, next_event.set)
    try:
        assert not await Interrupts().run(operation())
    finally:
        timer.cancel()
        sender.join()
    assert not next_event.is_set()


@pytest.mark.skipif(sys.platform == 'win32', reason='the proactor loop has no `add_signal_handler`')
@pytest.mark.parametrize('added', ['before', 'during'])
async def test_asyncio_signal_handling_keeps_working(added: str) -> None:
    """`add_signal_handler` sets a wakeup fd of its own, which a run neither replaces nor clears."""
    loop = asyncio.get_running_loop()
    received = asyncio.Event()

    async def operation() -> None:
        if added == 'during':
            loop.add_signal_handler(signal.SIGUSR1, received.set)
        signal.raise_signal(signal.SIGINT)
        await asyncio.Event().wait()

    if added == 'before':
        loop.add_signal_handler(signal.SIGUSR1, received.set)
    try:
        assert not await Interrupts().run(operation())
        signal.raise_signal(signal.SIGUSR1)
        with anyio.fail_after(5):
            await received.wait()
    finally:
        loop.remove_signal_handler(signal.SIGUSR1)


async def test_external_cancellation_propagates() -> None:
    started = asyncio.Event()
    cleaned = asyncio.Event()

    async def operation() -> None:
        try:
            started.set()
            await asyncio.Event().wait()
        finally:
            cleaned.set()

    task = asyncio.create_task(Interrupts().run(operation()))
    await started.wait()
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert cleaned.is_set()


async def test_repeated_external_cancellation_waits_for_cleanup() -> None:
    """A further cancellation, as anyio delivers on every await, neither ends `run` early nor pierces a shielded cleanup."""
    started, cleaning, release = asyncio.Event(), asyncio.Event(), asyncio.Event()
    cleaned: list[bool] = []

    async def operation() -> None:
        try:
            started.set()
            await asyncio.Event().wait()
        finally:
            cleaning.set()
            with anyio.CancelScope(shield=True):
                await release.wait()
            cleaned.append(True)

    task = asyncio.create_task(Interrupts().run(operation()))
    ended_cleaned: list[bool] = []
    task.add_done_callback(lambda _: ended_cleaned.append(bool(cleaned)))
    await started.wait()
    task.cancel()
    await cleaning.wait()
    task.cancel()
    await asyncio.sleep(0)
    await asyncio.sleep(0)
    release.set()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert ended_cleaned == [True]


async def test_an_anyio_cancel_scope_waits_for_cleanup_without_spinning(monkeypatch: pytest.MonkeyPatch) -> None:
    """A cancelled anyio scope re-cancels on every await; `run` waits out the cleanup once rather than in a loop."""
    started, cleaning, release = asyncio.Event(), asyncio.Event(), asyncio.Event()
    cleaned: list[bool] = []
    waits: list[set[asyncio.Task[None]]] = []
    wait = asyncio.wait

    async def counted(
        tasks: set[asyncio.Task[None]], *, return_when: str = asyncio.ALL_COMPLETED, timeout: float | None = None
    ) -> tuple[set[asyncio.Task[None]], set[asyncio.Task[None]]]:
        waits.append(tasks)
        return await wait(tasks, return_when=return_when, timeout=timeout)

    async def operation() -> None:
        try:
            started.set()
            await asyncio.Event().wait()
        finally:
            cleaning.set()
            await release.wait()
            cleaned.append(True)

    monkeypatch.setattr(asyncio, 'wait', counted)
    async with anyio.create_task_group() as group:
        group.start_soon(Interrupts().run, operation())
        await started.wait()
        group.cancel_scope.cancel()
        with anyio.CancelScope(shield=True):
            await cleaning.wait()
            await asyncio.sleep(0)
            await asyncio.sleep(0)
            release.set()
    assert cleaned == [True]
    assert len(waits) == 2, 'one wait for the operation, one for its cleanup'


async def test_external_cancellation_after_an_interrupt_cancels_once() -> None:
    """Cancelled from outside while its interrupted operation cleans up, `run` does not cancel the cleanup again."""
    interrupts = Interrupts(signals=False)
    started, cleaning, release = asyncio.Event(), asyncio.Event(), asyncio.Event()
    cleaned: list[bool] = []

    async def operation() -> None:
        try:
            started.set()
            await asyncio.Event().wait()
        finally:
            cleaning.set()
            with anyio.CancelScope(shield=True):
                await release.wait()
            cleaned.append(True)

    task = asyncio.create_task(interrupts.run(operation()))
    await started.wait()
    assert interrupts.cancel(exit_on_repeat=False)
    await cleaning.wait()
    task.cancel()
    await asyncio.sleep(0)
    release.set()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert cleaned == [True]


async def test_a_nested_run_leaves_the_outer_one_cancellable() -> None:
    now = 0.0
    interrupts = Interrupts(clock=lambda: now)

    async def inner() -> None:
        assert interrupts.elapsed == 0

    async def outer() -> None:
        nonlocal now
        now = 1.0
        assert await interrupts.run(inner())
        now = 3.0
        assert interrupts.active
        assert interrupts.elapsed == 3
        assert interrupts.cancel(exit_on_repeat=False)
        await asyncio.Event().wait()

    assert not await interrupts.run(outer())
    assert not interrupts.active
    assert interrupts.elapsed == 0


@pytest.mark.parametrize(
    ('holds', 'held'),
    [((True,), True), ((False,), False), ((False, True), True), ((True, False), True)],
)
async def test_a_cancel_holds_unless_every_cancel_says_not_to(holds: tuple[bool, ...], held: bool) -> None:
    """`cancel(hold=False)` makes `last_hold` `False`, unless another cancel of the operation, such as Esc, holds."""
    interrupts = Interrupts(signals=False)

    async def operation() -> None:
        for hold in holds:
            assert interrupts.cancel(exit_on_repeat=False, hold=hold)
        await asyncio.Event().wait()

    assert not await interrupts.run(operation())
    assert interrupts.last_hold is held


async def test_a_wakeup_reader_that_cannot_be_added_restores_the_wakeup_fd(monkeypatch: pytest.MonkeyPatch) -> None:
    original = wakeup_fd()
    made: list[socket.socket] = []
    pair = socket.socketpair

    def recording() -> tuple[socket.socket, socket.socket]:
        sockets = pair()
        made.extend(sockets)
        return sockets

    def refuse(*args: object) -> None:
        raise RuntimeError('no reader')

    monkeypatch.setattr(socket, 'socketpair', recording)
    monkeypatch.setattr(asyncio.get_running_loop(), 'add_reader', refuse)

    async def operation() -> None:
        return

    with pytest.raises(RuntimeError, match='no reader'):
        await Interrupts().run(operation())
    assert wakeup_fd() == original
    assert [sock.fileno() for sock in made] == [-1, -1]


def test_a_spurious_wakeup_finds_the_wakeup_socket_empty() -> None:
    reader, writer = socket.socketpair()
    reader.setblocking(False)
    with reader, writer:
        _drain(reader)


async def test_an_overlapping_run_that_ends_first_leaves_the_other_in_charge() -> None:
    """Run A starts, then B; A ends first: B is the one cancelled and timed, and once it ends `focus` takes nothing."""
    original = signal.getsignal(signal.SIGINT)
    original_wakeup_fd = wakeup_fd()
    now = 0.0
    interrupts = Interrupts(clock=lambda: now)
    started = [asyncio.Event(), asyncio.Event()]
    finish = asyncio.Event()

    async def first() -> None:
        started[0].set()
        await finish.wait()

    async def second() -> None:
        started[1].set()
        await asyncio.Event().wait()

    one = asyncio.create_task(interrupts.run(first()))
    await started[0].wait()
    now = 1.0
    two = asyncio.create_task(interrupts.run(second()))
    await started[1].wait()
    finish.set()
    assert await one
    now = 3.0
    assert interrupts.active
    assert interrupts.elapsed == 2
    assert interrupts.cancel(exit_on_repeat=False)
    assert not await two
    interrupts.focus(signals=True)
    assert signal.getsignal(signal.SIGINT) is original
    assert wakeup_fd() == original_wakeup_fd


def test_double_press_window() -> None:
    now = 0.0
    interrupts = Interrupts(clock=lambda: now)
    assert not interrupts.press()
    now = 3.0
    assert not interrupts.press()
    now = 4.0
    assert interrupts.press()


async def test_direct_cancellation_in_worker_thread() -> None:
    async def scenario() -> None:
        interrupts = Interrupts()
        cleaned = asyncio.Event()

        async def operation() -> None:
            try:
                assert interrupts.cancel()
                await asyncio.Event().wait()
            finally:
                cleaned.set()

        assert not await interrupts.run(operation())
        assert cleaned.is_set()
        assert not interrupts.cancel()

    original = signal.getsignal(signal.SIGINT)
    await asyncio.to_thread(asyncio.run, scenario())
    assert signal.getsignal(signal.SIGINT) == original


async def test_escape_cancellation_does_not_arm_exit() -> None:
    interrupts = Interrupts(clock=lambda: 0.0)
    assert not interrupts.active

    async def operation() -> None:
        assert interrupts.active
        assert interrupts.cancel(exit_on_repeat=False)
        assert interrupts.cancel(exit_on_repeat=False)
        await asyncio.Event().wait()

    assert not await interrupts.run(operation())
    assert not interrupts.active
    assert not interrupts.exit_requested
    assert not interrupts.press()


async def test_interrupt_tracks_interrupting_state_stage_and_visibility() -> None:
    now = 10.0
    changes: list[tuple[bool, str]] = []
    interrupts = Interrupts(clock=lambda: now)
    interrupts.on_change = lambda: changes.append((interrupts.interrupting, interrupts.stage))
    started, release_cleanup = asyncio.Event(), asyncio.Event()

    async def operation() -> None:
        started.set()
        try:
            await asyncio.Event().wait()
        except asyncio.CancelledError:
            with anyio.CancelScope(shield=True):
                interrupts.set_stage('saving turn')
                await release_cleanup.wait()
            raise

    task = asyncio.create_task(interrupts.run(operation()))
    await started.wait()
    assert interrupts.active and interrupts.visible and not interrupts.interrupting
    assert interrupts.interrupted_elapsed == 0

    now = 12.0
    assert interrupts.cancel(exit_on_repeat=False)
    assert interrupts.interrupting
    assert interrupts.interrupted_elapsed == 0
    await anyio.lowlevel.checkpoint()
    now = 13.5
    assert interrupts.stage == 'saving turn'
    assert interrupts.interrupted_elapsed == 1.5
    assert changes == [(True, ''), (True, 'saving turn')]

    release_cleanup.set()
    assert not await task
    assert not interrupts.active and not interrupts.visible and not interrupts.interrupting
    assert interrupts.stage == ''
    assert changes[-1] == (False, '')

    hidden_started, hidden_done = asyncio.Event(), asyncio.Event()

    async def hidden() -> None:
        hidden_started.set()
        await hidden_done.wait()

    hidden_task = asyncio.create_task(interrupts.run(hidden(), visible=False))
    await hidden_started.wait()
    assert interrupts.active
    assert not interrupts.visible
    # Redundant or inactive set_stage calls are no-ops.
    before = len(changes)
    interrupts.set_stage('')
    assert len(changes) == before
    hidden_done.set()
    assert await hidden_task
    interrupts.set_stage('closing model')
    assert interrupts.stage == ''


async def test_session_interrupt_updates_status_activity_and_hides_turn_end_working_rule(tmp_path: Path) -> None:
    """Esc switches `status.activity` to `interrupting` immediately and `TurnEnd` does not flash `Working`."""
    streaming = anyio.Event()
    turn_end_entered = anyio.Event()
    release_turn_end = anyio.Event()
    observed_activities: list[str] = []
    stopping: list[str] = []
    """What the session published while its turn was stopping, which must all say so."""
    turn_end_frames: list[str] = []

    async def stream(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[str]:
        yield 'working...'
        streaming.set()
        await anyio.sleep_forever()

    transcript = StringIO()
    shell = create_shell(
        Agent(FunctionModel(stream_function=stream)),
        deps=None,
        plugins=(),
        usage_limits=None,
        console=Console(file=transcript, force_terminal=True, width=120),
        settings=Settings(model=None, permissions='full'),
        store=SettingsStore(tmp_path / 'config.db'),
        builtin_plugins=(PluginSettings(id='slow-turn-end', factory=f'{__name__}:{_SlowTurnEndPlugin.__name__}'),),
        project=ProjectSettings(),
    )
    _TURN_END_HOOK_STATE[:] = [(turn_end_entered, release_turn_end, shell, turn_end_frames)]
    await shell.loader.load_all()

    def record_activity() -> None:
        observed_activities.append(shell.status.activity)
        if shell.interrupts.interrupting:
            stopping.append(shell.status.activity)

    unsub = shell.process.live.subscribe(record_activity)
    try:
        async with editor(key_wait_limit=READINESS_WAIT_TIMEOUT) as (live, _, _):
            live.interrupts = shell.interrupts
            live.images = shell.images
            live.commands = shell.commands
            shell.bind(live)
            try:
                async with anyio.create_task_group() as tasks:
                    tasks.start_soon(shell.loop)
                    live.buffer.replace('go')
                    live.feed('enter')
                    with anyio.fail_after(READINESS_WAIT_TIMEOUT):
                        await streaming.wait()
                    live.feed('escape')
                    live.feed('escape')
                    assert live.notice == 'Still interrupting...'
                    # Status immediately reflects interrupting before cleanup finishes.
                    assert shell.status.activity.startswith('interrupting')
                    # Late stream events must not overwrite `interrupting`.
                    shell.status.observe(PartStartEvent(index=0, part=TextPart('late')))
                    assert shell.status.activity.startswith('interrupting')
                    with anyio.fail_after(READINESS_WAIT_TIMEOUT):
                        await turn_end_entered.wait()
                    assert shell.interrupts.active
                    assert not shell.interrupts.visible
                    assert live.notice == ''
                    assert not any('Working' in row for row in turn_end_frames)
                    release_turn_end.set()
                    live.submit(EOFError())
            finally:
                shell.bind(None)
    finally:
        unsub()
        _TURN_END_HOOK_STATE.clear()
    await shell.close('eof')

    assert any(activity == 'interrupting' for activity in observed_activities)
    assert any(activity == 'interrupting: saving turn' for activity in observed_activities)
    assert any(activity == 'interrupting: closing model' for activity in observed_activities)
    assert stopping and all(activity.startswith('interrupting') for activity in stopping)
    assert shell.status.activity == 'ready'

    # Cancelling an operation outside `_run_prompt` (which has no `finally` resetting activity) still resets to `ready`.
    started = anyio.Event()

    async def plain_op() -> None:
        started.set()
        await anyio.sleep_forever()

    async with anyio.create_task_group() as tasks:
        tasks.start_soon(shell.interrupts.run, plain_op())
        await started.wait()
        # A stage reported while nothing is stopping, as when a session closes mid-turn, leaves activity alone.
        shell.interrupts.set_stage('saving turn')
        assert shell.status.activity == 'ready'
        shell.interrupts.set_stage('')
        shell.interrupts.cancel(exit_on_repeat=False)
        assert shell.status.activity == 'interrupting'
    assert shell.status.activity == 'ready'


@pytest.mark.parametrize(('stage', 'activity'), [('', 'interrupting'), ('saving turn', 'interrupting: saving turn')])
def test_status_observe_preserves_interrupting_activity(stage: InterruptStage, activity: str) -> None:
    status = Status()
    status.set_interrupting(stage)
    call = ToolCallPart('shell', {}, tool_call_id='c')
    for event in (
        PartStartEvent(index=0, part=TextPart('chunk')),
        PartStartEvent(index=1, part=call),
        FunctionToolCallEvent(part=call),
        FunctionToolResultEvent(part=ToolReturnPart('shell', 'ok', tool_call_id='c')),
    ):
        status.observe(event)
        assert status.activity == activity
    status.set_interrupting(None)
    status.observe(PartStartEvent(index=2, part=TextPart('more')))
    assert status.activity == 'responding'


def test_footer_shows_the_interrupt_over_a_settling_sub_agent() -> None:
    child = Status(activity='running: shell')
    status = Status(sub_agent=lambda: child)
    assert 'running: shell' in ''.join(status.segments())
    status.set_interrupting('closing model')
    assert 'interrupting: closing model' in ''.join(status.segments())


async def test_empty_enter_continues_held_wakes_and_peer_messages_after_interrupt(tmp_path: Path) -> None:
    """Wake-ups and peer messages wait after Esc, running background tasks are listed, and empty Enter resumes them.

    A held task report reaching the model is `test_tasks.py::test_cancelling_a_turn_leaves_its_background_child_running`.

    Not a VCR test: drives local `FunctionModel` turns and shell/editor events with no provider request.
    """
    streaming = anyio.Event()
    resumed_report = anyio.Event()
    streaming_two = anyio.Event()
    resumed_peer = anyio.Event()
    calls = 0

    async def stream(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[str]:
        nonlocal calls
        calls += 1
        if calls == 1:
            yield 'working '
            streaming.set()
            await anyio.sleep_forever()
        if calls == 2:
            yield 'handled report'
            resumed_report.set()
            return
        if calls == 3:
            yield 'working again '
            streaming_two.set()
            await anyio.sleep_forever()
        yield 'handled peer'
        resumed_peer.set()

    output = StringIO()
    shell = create_shell(
        Agent(FunctionModel(stream_function=stream), deps_type=type(None)),
        deps=None,
        plugins=(),
        usage_limits=None,
        console=Console(file=output, force_terminal=True, width=200),
        settings=Settings(model=None),
        store=SettingsStore(tmp_path / 'settings.db'),
        builtin_plugins=(),
        project=ProjectSettings(),
        workspace=tmp_path,
        signals=False,
    )
    await shell.loader.load_all()
    cid = shell.session.summary.id
    running_bg = task(task_id='a' * 32, conversation_id=cid)
    running_bg.background = True
    shell.tasks.owner.records[running_bg.id] = running_bg

    async with editor(key_wait_limit=READINESS_WAIT_TIMEOUT) as (live, _, _):
        live.interrupts = shell.interrupts
        live.images = shell.images
        live.commands = shell.commands
        shell.bind(live)
        try:
            async with anyio.create_task_group() as tg:
                tg.start_soon(shell.loop)
                live.buffer.replace('start')
                live.feed('enter')
                with anyio.fail_after(READINESS_WAIT_TIMEOUT):
                    await streaming.wait()
                live.feed('escape')
                with anyio.fail_after(READINESS_WAIT_TIMEOUT):
                    await _wait_until_idle(shell)
                shell.wake()
                for _ in range(200):
                    await anyio.lowlevel.checkpoint()
                assert calls == 1
                assert 'Still running in background:' in output.getvalue()
                assert 'automated wake-up' in live.notice
                # Empty Enter resumes the held wake-up.
                live.feed('enter')
                with anyio.fail_after(READINESS_WAIT_TIMEOUT):
                    await resumed_report.wait()
                await _wait_until_idle(shell)
                # Empty Enter when nothing is held does not start another turn.
                live.feed('enter')
                for _ in range(50):
                    await anyio.lowlevel.checkpoint()
                assert calls == 2

                # Interrupt a second turn with no waiting tasks, then deliver a peer message via empty Enter.
                live.buffer.replace('second')
                live.feed('enter')
                with anyio.fail_after(READINESS_WAIT_TIMEOUT):
                    await streaming_two.wait()
                live.feed('escape')
                with anyio.fail_after(READINESS_WAIT_TIMEOUT):
                    await _wait_until_idle(shell)
                # Empty Enter while paused with nothing waiting is a no-op.
                live.feed('enter')
                for _ in range(50):
                    await anyio.lowlevel.checkpoint()
                assert calls == 3
                # Peer message arriving while paused is queued and waits for empty Enter.
                assert shell.send_message('peer hello', sender='bob') == 'queued'
                for _ in range(100):
                    await anyio.lowlevel.checkpoint()
                assert calls == 3
                assert 'peer message' in live.notice
                live.feed('enter')
                with anyio.fail_after(READINESS_WAIT_TIMEOUT):
                    await resumed_peer.wait()
                await _wait_until_idle(shell)
                live.submit(EOFError())
        finally:
            shell.bind(None)
    await shell.close('eof')

    assert calls == 4
    peers = [
        (part.sender, part.content)
        for message in shell.session.messages
        if isinstance(message, ModelRequest)
        for part in message.parts
        if isinstance(part, PeerMessagePart)
    ]
    assert ('bob', 'peer hello') in peers


async def test_empty_enter_delivers_held_peer_message_through_failure_hold(tmp_path: Path) -> None:
    """Under a failure hold, empty Enter after Esc runs a held peer message but not a held wake-up."""
    streaming = anyio.Event()
    resumed_peer = anyio.Event()
    calls = 0

    async def stream(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[str]:
        nonlocal calls
        calls += 1
        if calls == 1:
            raise UserError('bad setup')
        if calls == 2:
            yield 'working '
            streaming.set()
            await anyio.sleep_forever()
        yield 'handled peer'
        resumed_peer.set()

    output = StringIO()
    shell = create_shell(
        Agent(FunctionModel(stream_function=stream), deps_type=type(None)),
        deps=None,
        plugins=(),
        usage_limits=None,
        console=Console(file=output, force_terminal=True, width=200),
        settings=Settings(model=None),
        store=SettingsStore(tmp_path / 'settings.db'),
        builtin_plugins=(),
        project=ProjectSettings(),
        workspace=tmp_path,
        signals=False,
    )
    await shell.loader.load_all()

    async with editor(key_wait_limit=READINESS_WAIT_TIMEOUT) as (live, _, _):
        live.interrupts = shell.interrupts
        live.images = shell.images
        live.commands = shell.commands
        shell.bind(live)
        try:
            async with anyio.create_task_group() as tg:
                tg.start_soon(shell.loop)
                live.buffer.replace('fails')
                live.feed('enter')
                with anyio.fail_after(READINESS_WAIT_TIMEOUT):
                    while calls < 1:
                        await anyio.lowlevel.checkpoint()
                    await _wait_until_idle(shell)
                assert 'bad setup' in output.getvalue()
                assert 'Automatic wake-ups are paused' in output.getvalue()
                live.buffer.replace('second')
                live.feed('enter')
                with anyio.fail_after(READINESS_WAIT_TIMEOUT):
                    await streaming.wait()
                live.feed('escape')
                with anyio.fail_after(READINESS_WAIT_TIMEOUT):
                    await _wait_until_idle(shell)
                # Under the failure hold, a held wake-up waits for a prompt: Enter is not offered and does nothing.
                shell.wake()
                with anyio.fail_after(READINESS_WAIT_TIMEOUT):
                    while 'automated wake-up' not in live.notice:
                        await anyio.lowlevel.checkpoint()
                assert live.notice.endswith('Send a prompt to continue.')
                live.feed('enter')
                for _ in range(100):
                    await anyio.lowlevel.checkpoint()
                assert calls == 2
                assert shell.send_message('peer hello', sender='bob') == 'queued'
                assert not shell.idle, 'a held peer message keeps the session from closing as idle'
                with anyio.fail_after(READINESS_WAIT_TIMEOUT):
                    while 'peer message' not in live.notice:
                        await anyio.lowlevel.checkpoint()
                assert live.notice.endswith('Enter continues.')
                live.feed('enter')
                with anyio.fail_after(READINESS_WAIT_TIMEOUT):
                    await resumed_peer.wait()
                    await _wait_until_idle(shell)
                live.submit(EOFError())
        finally:
            shell.bind(None)
    await shell.close('eof')
    assert calls == 3
    peers = [
        (part.sender, part.content)
        for message in shell.session.messages
        if isinstance(message, ModelRequest)
        for part in message.parts
        if isinstance(part, PeerMessagePart)
    ]
    assert peers == [('bob', 'peer hello')]


@pytest.mark.parametrize('hold', [False, True])
@pytest.mark.parametrize('stage', ['cleanup', 'saving turn', 'closing model'])
async def test_a_peer_message_arriving_as_a_cancelled_turn_ends_starts_the_next_turn(
    tmp_path: Path, stage: CancelStage | Literal['cleanup'], hold: bool
) -> None:
    """A peer message that arrives once a turn is being cancelled starts the next turn, as when idle.

    It used to wait for a prompt as the cancelled turn's unread input, its sender told it was queued (#19610,
    #19861). It arrives while the run unwinds its cancellation, its steering still open, while the session saves the
    turn, its steering closed, or after the session's prompt returned, before the turn marks its run ended. A cancel
    that holds the session's wake-ups, as Esc does, holds it too, and its sender is told it is queued.
    """
    streaming = anyio.Event()
    handled = anyio.Event()
    calls = 0

    async def stream(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[str]:
        nonlocal calls
        calls += 1
        if calls == 1:
            yield 'working '
            streaming.set()
            try:
                await anyio.sleep_forever()
            except anyio.get_cancelled_exc_class():
                if stage == 'cleanup':
                    assert not shell.session.steering_closed
                    deliveries.append(shell.send_message('peer hello', sender='bob'))
                raise
        yield 'handled peer'
        handled.set()

    shell = create_shell(
        Agent(FunctionModel(stream_function=stream), deps_type=type(None)),
        deps=None,
        plugins=(),
        usage_limits=None,
        console=Console(file=StringIO(), force_terminal=True, width=200),
        settings=Settings(model=None),
        store=SettingsStore(tmp_path / 'settings.db'),
        builtin_plugins=(),
        project=ProjectSettings(),
        workspace=tmp_path,
        signals=False,
    )
    await shell.loader.load_all()
    deliveries: list[str] = []
    set_stage = shell.session.on_cancel_stage
    assert set_stage is not None

    def report_stage(name: CancelStage) -> None:
        set_stage(name)
        if name == stage:
            deliveries.append(shell.send_message('peer hello', sender='bob'))

    shell.session.on_cancel_stage = report_stage

    async with editor(key_wait_limit=READINESS_WAIT_TIMEOUT) as (live, _, _):
        live.interrupts = shell.interrupts
        live.images = shell.images
        live.commands = shell.commands
        shell.bind(live)
        try:
            async with anyio.create_task_group() as tg:
                tg.start_soon(shell.loop)
                live.buffer.replace('start')
                live.feed('enter')
                with anyio.fail_after(READINESS_WAIT_TIMEOUT):
                    await streaming.wait()
                shell.interrupts.cancel(exit_on_repeat=False, hold=hold)
                if hold:
                    with anyio.fail_after(READINESS_WAIT_TIMEOUT):
                        while 'peer message' not in live.notice:
                            await anyio.lowlevel.checkpoint()
                    assert calls == 1, 'held until the user continues'
                    live.feed('enter')
                with anyio.fail_after(READINESS_WAIT_TIMEOUT):
                    await handled.wait()
                    await _wait_until_idle(shell)
                live.submit(EOFError())
        finally:
            shell.bind(None)
    await shell.close('eof')
    assert deliveries == ['queued' if hold else 'started']
    assert calls == 2
    peers = [
        (part.sender, part.content)
        for message in shell.session.messages
        if isinstance(message, ModelRequest)
        for part in message.parts
        if isinstance(part, PeerMessagePart)
    ]
    assert peers == [('bob', 'peer hello')]


async def test_a_peer_message_sent_as_a_turn_starts_is_its_run_s_to_read(tmp_path: Path) -> None:
    """A peer message that arrives as a turn starts, before its run does, is queued for that run and starts no turn.

    The run reads it in its first request (#19610 treats only a run that began and is over as reading no more).
    """
    calls = 0

    async def stream(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[str]:
        nonlocal calls
        calls += 1
        yield 'done'

    shell = create_shell(
        Agent(FunctionModel(stream_function=stream), deps_type=type(None)),
        deps=None,
        plugins=(),
        usage_limits=None,
        console=Console(file=StringIO(), force_terminal=True, width=200),
        settings=Settings(model=None),
        store=SettingsStore(tmp_path / 'settings.db'),
        builtin_plugins=(
            PluginSettings(id='send-on-turn-start', factory=f'{__name__}:{_SendOnTurnStartPlugin.__name__}'),
        ),
        project=ProjectSettings(),
        workspace=tmp_path,
        signals=False,
    )
    deliveries: list[str] = []
    _TURN_START_SENDS[:] = [(shell, deliveries)]
    await shell.loader.load_all()

    async with editor(key_wait_limit=READINESS_WAIT_TIMEOUT) as (live, _, _):
        live.interrupts = shell.interrupts
        live.images = shell.images
        live.commands = shell.commands
        shell.bind(live)
        try:
            async with anyio.create_task_group() as tg:
                tg.start_soon(shell.loop)
                live.buffer.replace('start')
                live.feed('enter')
                with anyio.fail_after(READINESS_WAIT_TIMEOUT):
                    while not calls:
                        await anyio.lowlevel.checkpoint()
                    await _wait_until_idle(shell)
                for _ in range(100):
                    await anyio.lowlevel.checkpoint()
                live.submit(EOFError())
        finally:
            shell.bind(None)
    await shell.close('eof')
    assert deliveries == ['queued']
    # The model sees a rendered peer frame; the history keeps the typed part, which only a delivered message leaves.
    peers = [
        (part.sender, part.content)
        for message in shell.session.messages
        if isinstance(message, ModelRequest)
        for part in message.parts
        if isinstance(part, PeerMessagePart)
    ]
    assert (calls, peers) == (1, [('bob', 'peer hello')]), 'read by the starting run, with no turn of its own'


async def test_held_wake_stays_with_its_conversation_after_new(tmp_path: Path) -> None:
    """The hold after Esc belongs to its conversation: after `/new`, empty Enter starts no turn and peers start one.

    Not a VCR test: drives local `FunctionModel` turns and shell/editor events with no provider request.
    """
    streaming = anyio.Event()
    calls = 0

    async def stream(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[str]:
        nonlocal calls
        calls += 1
        yield 'working '
        streaming.set()
        await anyio.sleep_forever()

    shell = create_shell(
        Agent(FunctionModel(stream_function=stream), deps_type=type(None)),
        deps=None,
        plugins=(),
        usage_limits=None,
        console=Console(file=StringIO(), force_terminal=True, width=200),
        settings=Settings(model=None),
        store=SettingsStore(tmp_path / 'settings.db'),
        builtin_plugins=(),
        project=ProjectSettings(),
        workspace=tmp_path,
        signals=False,
    )
    await shell.loader.load_all()

    async with editor(key_wait_limit=READINESS_WAIT_TIMEOUT) as (live, _, _):
        live.interrupts = shell.interrupts
        live.images = shell.images
        live.commands = shell.commands
        shell.bind(live)
        try:
            async with anyio.create_task_group() as tg:
                tg.start_soon(shell.loop)
                live.buffer.replace('start')
                live.feed('enter')
                with anyio.fail_after(READINESS_WAIT_TIMEOUT):
                    await streaming.wait()
                live.feed('escape')
                with anyio.fail_after(READINESS_WAIT_TIMEOUT):
                    await _wait_until_idle(shell)
                shell.wake()
                with anyio.fail_after(READINESS_WAIT_TIMEOUT):
                    while 'automated wake-up' not in live.notice:
                        await anyio.lowlevel.checkpoint()
                held_for = shell.session.summary.id
                live.buffer.replace('/new')
                live.feed('enter')
                with anyio.fail_after(READINESS_WAIT_TIMEOUT):
                    while shell.session.summary.id == held_for:  # pragma: lax no cover
                        await anyio.lowlevel.checkpoint()
                    await _wait_until_idle(shell)
                assert 'automated wake-up' not in live.notice
                turns: list[bool] = []
                unsubscribe = shell.process.live.subscribe(lambda: turns.append(shell.turning))
                live.feed('enter')
                for _ in range(100):
                    await anyio.lowlevel.checkpoint()
                unsubscribe()
                assert not any(turns) and calls == 1
                # The hold was the interrupted conversation's: this one, once it has history, takes a peer at once.
                live.buffer.replace('!true')
                live.feed('enter')
                with anyio.fail_after(READINESS_WAIT_TIMEOUT):
                    while not shell.session.messages:  # pragma: lax no cover
                        await anyio.lowlevel.checkpoint()
                    await _wait_until_idle(shell)
                assert shell.send_message('hello', sender='bob') == 'started'
                with anyio.fail_after(READINESS_WAIT_TIMEOUT):
                    while calls < 2:  # pragma: lax no cover
                        await anyio.lowlevel.checkpoint()
                assert shell.interrupts.cancel(exit_on_repeat=False)
                with anyio.fail_after(READINESS_WAIT_TIMEOUT):
                    await _wait_until_idle(shell)
                live.submit(EOFError())
        finally:
            shell.bind(None)
    await shell.close('eof')
