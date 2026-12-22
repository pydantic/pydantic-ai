"""Exercise native editor state and ownership without a prompt-toolkit renderer."""

import asyncio
import io
import signal
import sys
from collections.abc import AsyncGenerator, Callable, Iterator, Sequence
from contextlib import asynccontextmanager
from pathlib import Path
from threading import Event as ThreadEvent
from typing import get_args

import anyio
import pytest
from anyio.to_thread import run_sync as in_worker
from PIL import Image
from prompt_toolkit.application import create_app_session
from prompt_toolkit.history import InMemoryHistory
from prompt_toolkit.input import PipeInput, create_pipe_input
from prompt_toolkit.output import DummyOutput
from rich.console import Console
from rich.text import Text
from termflow.ansi import make_clipboard_copy
from termflow.ansi.utils import visible_length
from termflow.tui.completion import Completion

from pydantic_ai import (
    FunctionToolCallEvent,
    FunctionToolResultEvent,
    PartDeltaEvent,
    PartStartEvent,
    TextPart,
    TextPartDelta,
    ThinkingPart,
)
from pydantic_ai.messages import BinaryContent, ToolCallPart, ToolReturnPart
from pydantic_ai_harness.ask_user import AskUserRequest, Question, QuestionOption
from pydantic_ai_harness.shell import CommandFinishedEvent
from pydantic_ai_pax import StreamRenderer
from pydantic_ai_pax.commands import Command, Commands
from pydantic_ai_pax.config.input_bindings import (
    KEYBOARD_LABELS,
    InputAction,
    InputBindings,
    KeyboardLabels,
)
from pydantic_ai_pax.ui.prompt.image_input import ImageInput
from pydantic_ai_pax.ui.prompt.input_setup import KeyTest
from pydantic_ai_pax.ui.prompt.interrupts import Interrupts
from pydantic_ai_pax.ui.prompt.live_prompt import IDLE_REPAINT, LivePrompt, PromptWakeup
from pydantic_ai_pax.ui.prompt.prompt_completion import CompletionWorker
from pydantic_ai_pax.ui.prompt.prompt_selection import LINK_END, LINK_START, hyperlink
from pydantic_ai_pax.ui.prompt.prompt_surface import ENTER, KEYS_ON, LEAVE, MODES_OFF, WHEEL_ROWS
from pydantic_ai_pax.ui.rendering import theme
from pydantic_ai_pax.ui.rendering.status import Status, StatusLink
from tests._timeouts import READINESS_WAIT_TIMEOUT
from tests.conftest import no_leaked_tasks
from tests.pax.surface_terminal import SurfaceTerminal


@asynccontextmanager
async def editor(
    *,
    output: io.StringIO | None = None,
    toolbar: Callable[[], list[tuple[str, str]]] = lambda: [('', 'ready')],
    clock: Callable[[], float] = lambda: 0,
    panel: Callable[[str], Sequence[str]] = lambda _: (),
    key_wait_limit: float = 5,
    inline: bool = False,
    width: int = 80,
) -> AsyncGenerator[tuple[LivePrompt, PipeInput, io.StringIO]]:
    """An opened editor on a pipe; `key_wait_limit` fails a test left waiting for keys that never come.

    The panel is full screen, as `display.full_screen` makes it, so frames have fixed rows, unless `inline`.

    A test that feeds no keys and writes to a real store passes a limit no stall reaches: a slow disk is no hang.
    """
    output = output if output is not None else io.StringIO()
    console = Console(file=output, force_terminal=True, width=width, height=24)
    commands = Commands()
    commands.register(Command(name='help', description='Help', handler=lambda args: 'help'))
    with (
        create_pipe_input() as pipe,
        create_app_session(input=pipe, output=DummyOutput()),
        anyio.fail_after(key_wait_limit),
    ):
        live = LivePrompt(
            console=console,
            commands=commands,
            history=InMemoryHistory(),
            images=ImageInput(),
            interrupts=Interrupts(),
            toolbar=toolbar,
            clock=clock,
            panel=panel,
            full_screen=not inline,
        )
        async with live.opened():
            yield live, pipe, output
        assert console.file is output
        value = output.getvalue()
        if not inline:
            assert value.rindex(LEAVE) > value.rindex(ENTER), 'the editor returns the main screen'
        assert value.rindex(MODES_OFF) > value.rindex(KEYS_ON)


async def test_long_paste_submission_and_history() -> None:
    async with editor() as (live, pipe, _):
        text = '\n'.join(f'line {index}' for index in range(5))
        live.feed('paste', text)
        frame = Text.from_ansi('\n'.join(live.frame())).plain
        assert '[paste 5 lines]' in frame
        assert 'line 4' not in frame
        pipe.send_text('\r')
        assert await live.read() == text
        assert live.history.get_strings() == [text]
        assert live.buffer.display() == ('', 0)
        live.feed('up')
        assert live.buffer.text == text
        live.feed('ctrl-c')
        with pytest.raises(KeyboardInterrupt):
            await live.read()
        assert live.buffer.display() == ('', 0)


@pytest.mark.parametrize('keyboard', KEYBOARD_LABELS)
@pytest.mark.parametrize('windows', [False, True])
async def test_advertised_composer_bindings_dispatch(keyboard: KeyboardLabels, windows: bool) -> None:
    bindings = InputBindings(send='ctrl-s', steer='alt-s', newline='super-enter', question='alt-a', queue='ctrl-t')
    async with editor() as (live, _, _):
        live.bindings = lambda: bindings
        live.keyboard_labels = lambda: keyboard
        live.ctrl_enter_steers = windows
        expected_labels: dict[InputAction, str] = {
            'send': 'Ctrl+S',
            'steer': (
                ('Ctrl+Return' if keyboard == 'mac' else 'Ctrl+Enter')
                if windows
                else ('Option+S' if keyboard == 'mac' else 'Alt+S')
            ),
            'newline': (
                ('Cmd+Return' if keyboard == 'mac' else 'Win+Enter' if keyboard == 'pc' else 'Super+Enter')
                if windows
                else 'Ctrl+J'
            ),
            'question': 'Option+A' if keyboard == 'mac' else 'Alt+A',
            'queue': 'Ctrl+T',
        }
        for action in get_args(InputAction):
            hint = live.control_hints().hint(action)
            assert hint.label == expected_labels[action]
            for key in hint.keys:
                assert bindings.action(live.effective_key(key)) == action
        live.feed('paste', 'send this')
        live.feed(live.control_hints().hint('newline').keys[0])
        assert live.buffer.text == 'send this\n'
        live.feed(live.control_hints().hint('send').keys[0])
        assert await live.read() == 'send this'


async def test_input_queue_and_controls() -> None:
    async with editor() as (live, pipe, _):
        pipe.send_text('  \rfirst\rsecond\r')
        assert await live.read() == 'first'
        assert await live.read() == 'second'
        pipe.send_text('discard\x03')
        with pytest.raises(KeyboardInterrupt):
            await live.read()
        assert live.buffer.text == ''
        pipe.send_text('keep\x01\x04\r')
        assert await live.read() == 'eep'
        pipe.send_text('\x04')
        with pytest.raises(EOFError):
            await live.read()


@pytest.mark.parametrize(
    'sequence',
    ['\x1b\x7f', '\x1b\x08', '\x1b[27;3;127~', '\x1b[27;3;8~', '\x1b[127;3u', '\x1b[8;3u'],
)
async def test_option_backspace_deletes_word_before_cursor(sequence: str) -> None:
    async with editor() as (live, pipe, _):
        pipe.send_text('one two three' + '\x1b[D' * 6 + sequence + '\r')
        assert await live.read() == 'one  three'
        pipe.send_text('one\x1b[13;2utwo' + sequence + 'three\r')
        assert await live.read() == 'one\nthree'


async def test_completed_and_partial_output_never_repaint_editor() -> None:
    terminal = SurfaceTerminal(width=80, height=24)
    async with editor(output=terminal) as (live, _, _):
        live.buffer.replace('retained draft')
        live.paint()
        editor_rows = terminal.lines()[-4:]
        start = len(terminal.getvalue())
        for chunk in ('streaming ', 'partial', '\n', 'next line\n'):
            live.console.file.write(chunk)
            live.console.file.flush()
        live.output.refresh()
        update = terminal.getvalue()[start:]
        assert 'retained draft' not in update and '\x1b[2J' not in update
        assert terminal.lines()[:2] == ['streaming partial', 'next line']
        assert terminal.lines()[-4:] == editor_rows
        assert live.buffer.text == 'retained draft'
        start = len(terminal.getvalue())
        live.paint()
        assert terminal.getvalue()[start:] == ''


@pytest.mark.parametrize('thinking', [False, True])
async def test_real_termflow_writes_do_not_clear_input(thinking: bool) -> None:
    terminal = SurfaceTerminal(width=80, height=24)
    async with editor(output=terminal) as (live, _, output):
        live.buffer.replace('retained draft')
        live.paint()
        start = len(output.getvalue())
        renderer = StreamRenderer(live.console, stop_loading=lambda: None)
        part = ThinkingPart(content='A thinking burst') if thinking else TextPart(content='A response burst\n')
        await renderer.on_stream_event(PartStartEvent(index=0, part=part))
        await renderer.finish()
        live.output.refresh()
        assert live.buffer.text == 'retained draft'
        text = output.getvalue()[start:]
        # Only changed cells are sent, so read the screen rather than the bytes.
        assert ('Thinking A thinking burst' if thinking else 'A response burst') in terminal.lines()[0]
        assert 'retained draft' not in text
        for forbidden in ('\x1b[J', '\x1b[2K', '\x1b[?25h', '┌', '└'):
            assert forbidden not in text


async def test_menu_suspension_preserves_draft_and_output() -> None:
    async with editor() as (live, _, output):
        live.buffer.replace('draft')
        live.paint()
        live.output.write('partial')
        async with live.suspended():
            start = len(output.getvalue())
            live.paint()
            assert output.getvalue()[start:] == ''
            async with live.suspended():
                live.console.print('menu output')
                live.output.refresh()
                assert 'menu output' in output.getvalue()
            assert live.buffer.text == 'draft'
        assert 'draft' in Text.from_ansi(output.getvalue()).plain


@pytest.mark.parametrize('menu', [False, True])
async def test_outer_cancellation_releases_terminal_and_tasks(menu: bool) -> None:
    with no_leaked_tasks():
        with anyio.CancelScope() as scope:
            async with editor() as (live, _, _):
                if menu:
                    async with live.suspended():
                        scope.cancel()
                        await anyio.sleep_forever()
                else:
                    scope.cancel()
                    await anyio.sleep_forever()
        assert scope.cancelled_caught


@pytest.mark.parametrize('key', ['\x03', '\x1b'])
async def test_interrupt_targets_work_and_preserves_draft(key: str) -> None:
    async with editor() as (live, pipe, _):
        started, done = anyio.Event(), anyio.Event()

        async def operation() -> None:
            started.set()
            await anyio.sleep_forever()

        async def run() -> None:
            assert not await live.interrupts.run(operation())
            done.set()

        live.buffer.replace('retained draft')
        async with anyio.create_task_group() as tasks:
            tasks.start_soon(run)
            await started.wait()
            assert any('Working ⠋' in Text.from_ansi(row).plain for row in live.frame())
            pipe.send_text(key)
            await done.wait()
        assert not any('Working' in row for row in live.frame())
        assert live.buffer.text == 'retained draft'


async def test_working_rule_counts_the_turn_and_names_esc() -> None:
    now = [100.0]
    async with editor() as (live, pipe, _):
        live.interrupts = Interrupts(clock=lambda: now[0])
        live.ctrl_enter_steers = False
        started, done = anyio.Event(), anyio.Event()

        async def operation() -> None:
            started.set()
            await anyio.sleep_forever()

        async def run() -> None:
            assert not await live.interrupts.run(operation())
            done.set()

        async with anyio.create_task_group() as tasks:
            tasks.start_soon(run)
            await started.wait()
            now[0] += 72
            rule = next(Text.from_ansi(row).plain for row in live.frame() if 'Working' in row)
            assert rule.startswith('─ Working ⠋ 1m 12s · Esc to interrupt ─')
            # Too narrow for every hint: a draft's own keys outrank the Esc hint.
            live.buffer.replace('typed')
            live.console.width = 60
            rule = next(Text.from_ansi(row).plain for row in live.frame() if 'Working' in row)
            assert rule == '─ Working ⠋ 1m 12s · Enter to queue · Alt+Enter to steer ───'
            live.console.width = 50
            rule = next(Text.from_ansi(row).plain for row in live.frame() if 'Working' in row)
            assert rule == '─ Working ⠋ Enter to queue · Alt+Enter to steer ──'
            live.buffer.replace('')
            live.console.width = 30
            rule = next(Text.from_ansi(row).plain for row in live.frame() if 'Working' in row)
            assert rule == '─ Working ⠋ Esc to interrupt ─'
            # A queued prompt keeps the hints with an empty draft: it can still be steered in.
            live.submit('follow-up')
            live.console.width = 50
            rule = next(Text.from_ansi(row).plain for row in live.frame() if 'Working' in row)
            assert rule == '─ Working ⠋ Enter to queue · Alt+Enter to steer ──'
            # With room, a queued prompt adds Ctrl+N, the first hint to give way when the row is full.
            live.console.width = 100
            rule = next(Text.from_ansi(row).plain for row in live.frame() if 'Working' in row)
            assert (
                rule
                == '─ Working ⠋ 1m 12s · Esc to interrupt · Enter to queue · Alt+Enter to steer · Ctrl+N to steer next ─'
            )
            live.console.width = 90
            rule = next(Text.from_ansi(row).plain for row in live.frame() if 'Working' in row)
            # One hint too many for the row: Ctrl+N gives way and the rest of the row is unchanged.
            assert rule == '─ Working ⠋ 1m 12s · Esc to interrupt · Enter to queue · Alt+Enter to steer ──────────────'
            pipe.send_text('\x1b')
            await done.wait()
        assert not live.interrupts.exit_requested
        assert live.interrupts.elapsed == 0


async def test_ctrl_l_clears_the_screen_but_keeps_the_draft_and_queue() -> None:
    terminal = SurfaceTerminal(width=80, height=24)
    async with editor(output=terminal) as (live, pipe, _):
        live.console.print('earlier output')
        live.submit('queued')
        live.buffer.replace('draft')
        live.paint()
        assert 'earlier output' in terminal.lines()
        pipe.send_text('\x0c!\r')
        assert await live.read() == 'queued'
        assert await live.read() == 'draft!'
        live.output.refresh()
        assert 'earlier output' not in terminal.lines()
        assert not live.output.transcript.printed(width=80)


async def test_ctrl_l_during_a_turn_keeps_the_streaming_response() -> None:
    terminal = SurfaceTerminal(width=80, height=24)
    async with editor(output=terminal) as (live, _, _):
        started, release = anyio.Event(), anyio.Event()

        async def operation() -> None:
            renderer = StreamRenderer(live.console, stop_loading=lambda: None)
            await renderer.on_stream_event(PartStartEvent(index=0, part=TextPart(content='first half')))
            started.set()
            await release.wait()
            await renderer.on_stream_event(PartDeltaEvent(index=0, delta=TextPartDelta(content_delta=' second half')))
            await renderer.finish()

        live.console.print('earlier output')
        async with anyio.create_task_group() as tasks:
            tasks.start_soon(live.interrupts.run, operation())
            await started.wait()
            live.feed('ctrl-l')
            release.set()
        live.output.refresh()
        assert 'earlier output' not in terminal.lines()
        assert terminal.lines()[0] == 'first half second half'


async def test_closed_input_reports_eof() -> None:
    async with editor() as (live, pipe, _):
        pipe.close()
        with pytest.raises(EOFError):
            await live.read()


async def test_paste_is_atomic_and_alt_word_editing_works() -> None:
    async with editor() as (live, pipe, _):
        pipe.send_text('\x1b[200~one\ntwo\x1b[201~\x1bbX\r')
        assert await live.read() == 'one\nXtwo'
        assert live.buffer.text == ''


async def pasted(live: LivePrompt) -> None:
    """Wait for a key fed now: keys typed while a pasted image is read wait for it."""
    fed = anyio.Event()

    def mark() -> str:
        fed.set()
        return ''

    live.chords['f24'] = mark
    live.feed('f24')
    await fed.wait()
    del live.chords['f24']


async def test_image_paste_and_failure_notice(monkeypatch: pytest.MonkeyPatch) -> None:
    async with editor() as (live, _, _):
        image = BinaryContent(data=b'png', media_type='image/png')
        monkeypatch.setattr('pydantic_ai_pax.ui.prompt.live_prompt.clipboard_images', lambda: [image])
        live.feed('alt-v')
        await pasted(live)
        assert live.images.resolve(live.buffer.text) == ('', [image])

        def fail() -> list[BinaryContent]:
            raise ValueError('clipboard unavailable')

        monkeypatch.setattr('pydantic_ai_pax.ui.prompt.live_prompt.clipboard_images', fail)
        live.feed('ctrl-v')
        await pasted(live)
        assert 'clipboard unavailable' in live.images.notice
        live.feed('paste', 'plain\r\ntext')
        assert live.buffer.text.endswith('plain\ntext')


async def test_clipboard_images_are_read_off_the_event_loop(monkeypatch: pytest.MonkeyPatch) -> None:
    """A clipboard command can take seconds, as WSL's PowerShell does: keys keep arriving meanwhile."""
    async with editor() as (live, _, _):
        image = BinaryContent(data=b'png', media_type='image/png')
        reading, release = ThreadEvent(), ThreadEvent()

        def slow() -> list[BinaryContent]:
            reading.set()
            assert release.wait(READINESS_WAIT_TIMEOUT), 'the event loop waited for the clipboard'
            return [image]

        monkeypatch.setattr('pydantic_ai_pax.ui.prompt.live_prompt.clipboard_images', slow)
        live.feed('ctrl-v')
        for key in 'ab':
            live.feed(key, key)
        live.feed('enter')
        # Released from the event loop only once the read has started, so a read on the loop never ends.
        await in_worker(reading.wait)
        release.set()
        # Keys typed meanwhile follow the image, in order, so Enter sends it.
        sent = await live.read()
        assert sent.startswith('[image:') and sent.endswith('] ab')
        assert live.images.resolve(sent) == ('ab', [image])


def _slow_clipboard(monkeypatch: pytest.MonkeyPatch, image: BinaryContent) -> ThreadEvent:
    """Make the clipboard read wait for the returned event."""
    release = ThreadEvent()

    def slow() -> list[BinaryContent]:
        assert release.wait(READINESS_WAIT_TIMEOUT), 'the event loop waited for the clipboard'
        return [image]

    monkeypatch.setattr('pydantic_ai_pax.ui.prompt.live_prompt.clipboard_images', slow)
    return release


@pytest.mark.parametrize('key', ['ctrl-c', 'escape'])
async def test_interrupt_and_transcript_keys_pass_a_pending_image_paste(
    monkeypatch: pytest.MonkeyPatch, key: str
) -> None:
    """A slow clipboard read leaves the turn interruptible and the transcript scrollable, and the image still attaches.

    Not a VCR test: key handling during a paste is local and sends no model request.
    """
    async with editor() as (live, _, _):
        image = BinaryContent(data=b'png', media_type='image/png')
        release = _slow_clipboard(monkeypatch, image)
        scrolled: list[str] = []

        def transcript_key(key: str, data: str = '') -> None:
            scrolled.append(key)

        monkeypatch.setattr(live.output, 'transcript_key', transcript_key)
        started, done = anyio.Event(), anyio.Event()

        async def operation() -> None:
            started.set()
            await anyio.sleep_forever()

        async def run() -> None:
            assert not await live.interrupts.run(operation())
            done.set()

        try:
            async with anyio.create_task_group() as tasks:
                tasks.start_soon(run)
                await started.wait()
                for typed in ('ctrl-v', 'a', 'b', 'backspace', 'mouse'):
                    live.feed(typed, typed)
                assert scrolled == ['mouse']
                live.feed(key)
                await done.wait()
                assert live.buffer.text == ''
        finally:
            release.set()
        await pasted(live)
        assert live.images.resolve(live.buffer.text) == ('a', [image])


async def test_escape_on_an_edited_queued_prompt_waits_for_a_pending_image_paste(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Esc on a queued prompt being edited ends the edit, not the turn: it waits, so the image skips the draft it restores.

    Not a VCR test: key handling during a paste is local and sends no model request.
    """
    async with editor() as (live, _, _):
        image = BinaryContent(data=b'png', media_type='image/png')
        release = _slow_clipboard(monkeypatch, image)
        started = anyio.Event()

        async def operation() -> None:
            started.set()
            await anyio.sleep_forever()

        try:
            async with anyio.create_task_group() as tasks:
                tasks.start_soon(live.interrupts.run, operation())
                await started.wait()
                live.submit('queued')
                live.buffer.replace('draft')
                live.edit_queue_entry(live.queued_prompts()[0])
                live.feed('ctrl-v')
                live.feed('escape')
                release.set()
                await pasted(live)
                assert live.queued_messages == ('queued',)
                assert live.buffer.text == 'draft'
                assert live.interrupts.active
                tasks.cancel_scope.cancel()
        finally:
            release.set()


async def test_escape_stays_behind_a_held_key_that_may_take_it(monkeypatch: pytest.MonkeyPatch) -> None:
    """Up held by a pending paste may open an edit of a queued prompt, which takes Esc, so Esc keeps its place.

    Not a VCR test: key handling during a paste is local and sends no model request.
    """
    async with editor() as (live, _, _):
        release = _slow_clipboard(monkeypatch, BinaryContent(data=b'png', media_type='image/png'))
        started = anyio.Event()

        async def operation() -> None:
            started.set()
            await anyio.sleep_forever()

        try:
            async with anyio.create_task_group() as tasks:
                tasks.start_soon(live.interrupts.run, operation())
                await started.wait()
                live.submit('queued')
                for key in ('ctrl-v', 'up', 'escape'):
                    live.feed(key)
                release.set()
                await pasted(live)
                assert live.interrupts.active, 'Esc cancelled the turn'
                tasks.cancel_scope.cancel()
        finally:
            release.set()


@pytest.mark.parametrize('key', ['ctrl-c', 'escape'])
@pytest.mark.parametrize('overlay', ['key setup', 'queue panel', 'question'])
async def test_interrupt_keys_wait_for_a_pending_paste_behind_an_open_overlay(
    monkeypatch: pytest.MonkeyPatch, overlay: str, key: str
) -> None:
    """An open overlay takes Ctrl+C and Esc before the turn does, so they wait for the paste and then reach it.

    Not a VCR test: key handling during a paste is local and sends no model request.
    """
    async with editor() as (live, _, _):
        image = BinaryContent(data=b'png', media_type='image/png')
        release = _slow_clipboard(monkeypatch, image)
        owner, attribute, value = {
            'key setup': (live.calibration, 'test', KeyTest()),
            'queue panel': (live.queue_panel, 'open', True),
            'question': (live.questions, 'focused', True),
        }[overlay]
        started, taken = anyio.Event(), anyio.Event()

        def take(key: str, data: str, **_: object) -> bool:
            taken.set()
            return True

        async def operation() -> None:
            started.set()
            await anyio.sleep_forever()

        monkeypatch.setattr(live, 'paint', lambda: None)
        try:
            async with anyio.create_task_group() as tasks:
                tasks.start_soon(live.interrupts.run, operation())
                await started.wait()
                live.feed('ctrl-v')
                monkeypatch.setattr(owner, attribute, value)
                monkeypatch.setattr(owner, 'feed', take)
                live.feed(key)
                await anyio.wait_all_tasks_blocked()
                assert not taken.is_set(), 'the key passed the paste'
                release.set()
                await taken.wait()
                assert live.images.resolve(live.buffer.text) == ('', [image])
                assert live.interrupts.active
                tasks.cancel_scope.cancel()
        finally:
            release.set()


async def test_idle_interrupt_keys_wait_for_a_pending_image_paste(monkeypatch: pytest.MonkeyPatch) -> None:
    """With no turn to interrupt, Esc and Ctrl+C keep their place after the paste, as they did before.

    Not a VCR test: key handling during a paste is local and sends no model request.
    """
    async with editor() as (live, _, _):
        image = BinaryContent(data=b'png', media_type='image/png')
        release = _slow_clipboard(monkeypatch, image)
        live.feed('ctrl-v')
        live.feed('escape')
        assert live.notice == '', 'Esc acted before the paste'
        release.set()
        await pasted(live)
        assert live.images.resolve(live.buffer.text) == ('', [image])

        # Ctrl+C after the paste clears the draft, image included; before it, the image would survive.
        release = _slow_clipboard(monkeypatch, image)
        live.feed('ctrl-v')
        live.feed('ctrl-c')
        release.set()
        await pasted(live)
        assert live.buffer.text == ''
        with pytest.raises(KeyboardInterrupt):
            await live.read()


async def test_empty_paste_reads_the_clipboard_image(monkeypatch: pytest.MonkeyPatch) -> None:
    """Windows Terminal sends an empty bracketed paste when its clipboard holds only an image."""
    async with editor() as (live, _, _):
        image = BinaryContent(data=b'png', media_type='image/png')
        monkeypatch.setattr('pydantic_ai_pax.ui.prompt.live_prompt.clipboard_images', lambda: [image])
        live.feed('paste', '')
        await pasted(live)
        assert live.images.resolve(live.buffer.text) == ('', [image])

        def fail() -> list[BinaryContent]:
            raise ValueError('No image in the clipboard')

        live.buffer.replace('')
        monkeypatch.setattr('pydantic_ai_pax.ui.prompt.live_prompt.clipboard_images', fail)
        live.feed('paste', '')
        await pasted(live)
        assert live.buffer.text == ''
        assert 'No image in the clipboard' in live.images.notice


@pytest.mark.parametrize('replacement', ['none', 'error', 'success', 'unrelated'])
async def test_paste_error_expires_without_input_or_state_loss(
    monkeypatch: pytest.MonkeyPatch, replacement: str
) -> None:
    clock = FrameClock()
    terminal = SurfaceTerminal(width=80, height=24)
    async with editor(output=terminal, clock=clock) as (live, _, _):
        image = BinaryContent(data=b'png', media_type='image/png')
        marker = live.images.attach([image])
        live.submit(marker + 'queued caption')
        live.buffer.replace(marker + 'draft caption')
        original = live.buffer.display()

        def fail() -> list[BinaryContent]:
            raise ValueError('No image in the clipboard')

        monkeypatch.setattr('pydantic_ai_pax.ui.prompt.live_prompt.clipboard_images', fail)
        live.feed('ctrl-v')
        await pasted(live)
        assert 'No image in the clipboard' in terminal.lines()[-1]
        assert 'Linux' not in live.images.notice
        clock.now = 29.999
        live.tick()
        assert 'Image paste failed' in terminal.lines()[-1]
        assert live.tick() == pytest.approx(0.001), 'the next wake cannot pass the deadline'
        if replacement == 'error':
            live.feed('ctrl-v')
            await pasted(live)
        elif replacement == 'success':
            monkeypatch.setattr('pydantic_ai_pax.ui.prompt.live_prompt.clipboard_images', lambda: [image])
            live.feed('alt-v')
            await pasted(live)
        elif replacement == 'unrelated':
            live.images.notice = 'An unrelated image notice'
        clock.now = 30
        live.tick()
        if replacement == 'none':
            assert live.images.notice == ''
            assert terminal.lines()[-1].strip() == 'ready | queued: 1'
        elif replacement == 'error':
            assert 'Image paste failed' in live.images.notice
            clock.now = 59.999
            live.tick()
            assert live.images.notice == ''
        elif replacement == 'success':
            assert live.images.notice.startswith('Image attached')
        else:
            assert live.images.notice == 'An unrelated image notice'
        if replacement != 'success':
            assert live.buffer.display() == original
        assert live.queued_messages == (marker + 'queued caption',)
        assert live.images.resolve(marker) == ('', [image])
        live.notice = 'A separate editor notice'
        clock.now = 100
        live.tick()
        assert live.notice == 'A separate editor notice'


async def test_queue_labels_and_small_terminal() -> None:
    async with editor() as (live, _, _):
        for text in ('/tmp/shot.png', '/help'):
            live.buffer.replace(text)
            live.accept()
        frame = '\n'.join(Text.from_ansi(row).plain for row in live.frame())
        assert 'Follow-up: /tmp/shot.png' in frame
        assert 'Command: /help' in frame
        assert await live.read() == '/tmp/shot.png'
        assert await live.read() == '/help'
        live.console.size = (3, 3)
        assert len(live.frame()) == 1


async def test_draft_rows_follow_a_prompt_marker() -> None:
    async with editor() as (live, _, _):
        live.buffer.replace('a' * 79 + '\nxy')
        frame = live.frame()
        # The title rule, three draft rows, the bottom rule, and the footer.
        draft = frame[1:-2]
        assert [Text.from_ansi(row).plain for row in draft] == ['❯ ' + 'a' * 78, '  a', '  xy ']
        # The cursor paints after the indent, not at the left edge.
        assert draft[-1].endswith('  xy\x1b[7m \x1b[27m')
        live.buffer.cursor = 0
        first = live.frame()[1]
        assert Text.from_ansi(first).plain == '❯ ' + 'a' * 78
        assert first.index('❯') < first.index('\x1b[7ma\x1b[27m')
        # A draft taller than its rows scrolls to the cursor, and the marker stays on the top row shown.
        live.buffer.replace('\n'.join(f'line {index}' for index in range(20)))
        plain = [Text.from_ansi(row).plain for row in live.frame()[1:-2]]
        assert plain == ['❯ line 12', *(f'  line {index}' for index in range(13, 19)), '  line 19 ']


async def test_one_backspace_at_a_shell_draft_s_start_leaves_or_steps_down_the_mode() -> None:
    """Hidden whitespace after the bangs goes with the bang before it; Ctrl+U stops at the bangs, not after them."""
    async with editor() as (live, _, _):
        for text, after in (('! ls', 'ls'), ('!   ls', 'ls'), ('!! ls', '!ls'), ('!ls', 'ls')):
            live.buffer.replace(text)
            live.feed('home')
            live.feed('backspace')
            assert live.buffer.text == after, text
        live.buffer.replace('! ls')
        live.feed('ctrl-u')
        assert live.buffer.text == '!'


async def test_shell_draft_shows_bang_prompt_marker() -> None:
    async with editor() as (live, _, _):
        live.shell_workspace = lambda: ('demo-repo', True)
        accent = theme.sgr(theme.ACCENT)
        shell = theme.sgr(theme.SHELL)
        assert shell != accent
        cases = [
            ('', '❯', accent, ''),
            ('hello', '❯', accent, 'hello'),
            ('/help', '❯', accent, '/help'),
            ('!', '!', shell, ''),
            ('!!', '!!', shell, ''),
            ('!ls', '!', shell, 'ls'),
            ('!!ls', '!!', shell, 'ls'),
            ('! ls', '!', shell, 'ls'),
            ('!! ls', '!!', shell, 'ls'),
            ('! ', '!', shell, ' '),
            ('  !ls', '!', shell, 'ls'),
            (' !!ls', '!!', shell, 'ls'),
            ('! !ls', '!!', shell, 'ls'),
        ]
        for text, marker, color, visible_body in cases:
            live.buffer.replace(text)
            frame = live.frame()
            row = frame[1]
            assert row.startswith(f'{color}{marker}\x1b[0m '), f'draft {text!r}: got {row!r}'
            assert Text.from_ansi(row).plain == f'{marker} {visible_body} '
            is_shell = color == shell
            rule = shell if is_shell else theme.sgr(theme.MUTED)
            assert frame[0].startswith(rule)
            assert frame[2].startswith(rule)
            bottom = Text.from_ansi(frame[2]).plain
            if marker == '!!':
                assert 'shell mode (terminal)' in bottom
                assert 'runs on this machine' in bottom
                assert 'output not saved' in bottom
            elif is_shell:
                assert 'shell mode' in bottom
                assert 'runs in demo-repo' in bottom
            else:
                assert 'shell mode' not in bottom

        # The working-title top rule takes the shell colour during a turn too.
        release = anyio.Event()
        async with anyio.create_task_group() as tasks:
            tasks.start_soon(live.interrupts.run, release.wait())
            await anyio.wait_all_tasks_blocked()
            assert live.interrupts.active
            live.buffer.replace('!ls')
            assert live.frame()[0].startswith(shell)
            live.buffer.replace('ls')
            assert live.frame()[0].startswith(theme.sgr(theme.MUTED))
            release.set()

        # Non-local workspaces tell the user `!!` is unavailable there while `!` names the workspace.
        live.shell_workspace = lambda: ('the Fake sandbox', False)
        live.buffer.replace('!ls')
        assert 'runs in the Fake sandbox' in Text.from_ansi(live.frame()[2]).plain
        live.buffer.replace('!!ls')
        sandbox_bottom = Text.from_ansi(live.frame()[2]).plain
        assert 'shell mode (terminal)' in sandbox_bottom
        assert 'not available in the Fake sandbox' in sandbox_bottom
        assert 'runs on this machine' not in sandbox_bottom
        live.shell_workspace = lambda: ('demo-repo', True)

        # Typing `!` enters shell mode at once; Backspace on the empty shell draft exits back to `❯`.
        live.buffer.replace('')
        for key, marker, color, visible_body in [
            ('!', '!', shell, ''),
            ('!', '!!', shell, ''),
            ('backspace', '!', shell, ''),
            ('l', '!', shell, 'l'),
            ('s', '!', shell, 'ls'),
            ('backspace', '!', shell, 'l'),
            ('backspace', '!', shell, ''),
            ('backspace', '❯', accent, ''),
        ]:
            live.feed(key)
            row = live.frame()[1]
            assert row.startswith(f'{color}{marker}\x1b[0m ')
            assert Text.from_ansi(row).plain == f'{marker} {visible_body} '

        # Pasting text that starts with `!` enters shell mode without duplicating `!`.
        live.buffer.replace('')
        live.feed('paste', '!git status')
        assert live.buffer.text == '!git status'
        assert Text.from_ansi(live.frame()[1]).plain == '! git status '

        # Cursor movement stays after the hidden `!`; Backspace at the start exits shell mode.
        live.feed('home')
        assert live.buffer.cursor == 1
        live.feed('left')
        assert live.buffer.cursor == 1
        live.feed('backspace')
        assert live.buffer.text == 'git status'
        assert live.frame()[1].startswith(f'{accent}❯\x1b[0m ')

        # Up/Down across multiline shell drafts respects the hidden `!` prefix and aligns visual columns.
        live.buffer.replace('!echo a\nxy')
        live.feed('home')
        live.feed('up')
        assert live.buffer.cursor == 1
        live.feed('x')
        assert live.buffer.text == '!xecho a\nxy'
        live.feed('down')
        assert live.buffer.cursor == len('!xecho a\n') + 1
        live.feed('right')
        live.feed('up')
        assert live.buffer.cursor == 3
        live.feed('down')
        assert live.buffer.cursor == len('!xecho a\n') + 2

        # A leading newline before `!` still keeps Home and Up at or after the hidden `!` prefix.
        live.buffer.replace('\n!abc\nxyz')
        live.feed('home')
        assert live.buffer.cursor == len('\n!abc\n')
        live.feed('up')
        assert live.buffer.cursor == 2
        live.feed('right')
        live.feed('home')
        assert live.buffer.cursor == 2
        live.feed('x')
        assert live.buffer.text == '\n!xabc\nxyz'

        # A folded paste that ends at or before `skip` is not emitted as a phantom paste label.
        live.buffer.replace('')
        live.feed('paste', '\n\n\n\n\n!')
        live.feed('l')
        live.feed('s')
        assert Text.from_ansi(live.frame()[1]).plain == '! ls '

        # Ctrl+W and Ctrl+U delete inside shell mode without stripping the `!` prefix, even at `cursor == floor`.
        live.buffer.replace('!git status')
        live.feed('ctrl-w')
        assert live.buffer.text == '!git '
        live.feed('ctrl-w')
        assert live.buffer.text == '!'
        live.feed('ctrl-w')
        assert live.buffer.text == '!'
        live.buffer.replace('!rm file')
        live.feed('ctrl-u')
        assert live.buffer.text == '!'
        live.buffer.replace('!rm file')
        live.feed('home')
        live.feed('ctrl-w')
        assert live.buffer.text == '!rm file'
        assert live.frame()[1].startswith(f'{shell}!\x1b[0m ')

        # Pressing Enter on bare `!` or `!!` still submits it as a plain prompt.
        for bare in ('!', '!!'):
            live.buffer.replace(bare)
            live.feed('enter')
            assert await live.read() == bare

        # Multi-line and wrapped shell drafts indent continuation rows under the marker.
        live.buffer.replace('!' + 'a' * 79 + '\nxy')
        draft = live.frame()[1:-2]
        assert draft[0].startswith(f'{shell}!\x1b[0m ')
        assert [Text.from_ansi(row).plain for row in draft] == ['! ' + 'a' * 78, '  a', '  xy ']

        live.buffer.replace('!!' + 'a' * 78 + '\nxy')
        draft = live.frame()[1:-2]
        assert draft[0].startswith(f'{shell}!!\x1b[0m ')
        assert [Text.from_ansi(row).plain for row in draft] == ['!! ' + 'a' * 77, '   a', '   xy ']

        # Narrow shell-mode bottom rule falls back cleanly without overflowing.
        for narrow_width in (24, 10):
            live.console.size = (narrow_width, 24)
            live.buffer.replace('!ls')
            narrow_shell = live.frame()
            assert all(visible_length(line) <= narrow_width for line in narrow_shell)
            if narrow_width >= 20:
                assert 'shell mode' in Text.from_ansi(narrow_shell[2]).plain

        # Very narrow terminals keep the markerless single-row fallback.
        live.console.size = (5, 24)
        narrow = live.frame()
        assert len(narrow) == 1
        assert not Text.from_ansi(narrow[0]).plain.startswith('! ')


async def test_completion_acceptance_and_cycling() -> None:
    ready = anyio.Event()

    class Output(io.StringIO):
        def write(self, text: str) -> int:
            if 'Hello command' in text:
                ready.set()
            return super().write(text)

    async with editor(output=Output()) as (live, pipe, _):
        live.commands.register(Command(name='hello', description='Hello command', handler=lambda args: 'hi'))
        pipe.send_text('/he')
        await ready.wait()
        # `/help` starts highlighted, so one Tab moves to `/hello`.
        pipe.send_text('\t\r\r')
        assert await live.read() == '/hello'
        ready = anyio.Event()
        pipe.send_text('/ell')
        await ready.wait()
        pipe.send_text('\t\r')
        assert await live.read() == '/hello'
        live.feed('tab')
        live.feed('backtab')
        live.feed('escape')


async def test_literal_paths_attach_images_and_queue_is_bounded(tmp_path: Path) -> None:
    path = tmp_path / 'shot.png'
    Image.new('RGB', (2, 2)).save(path)
    async with editor() as (live, _, _):
        live.feed('paste', str(path))
        await pasted(live)
        caption, images = live.images.resolve(live.buffer.text)
        assert caption == '' and len(images) == 1
        for i in range(10):
            live.submit(f'message {i}')
        rows = '\n'.join(Text.from_ansi(row).plain for row in live.frame())
        assert '+6 more queued' in rows
        assert 'queued: 10' in rows


async def test_history_search_and_multiline_submission() -> None:
    async with editor() as (live, pipe, _):
        pipe.send_text('history entry\r')
        assert await live.read() == 'history entry'
        pipe.send_text('\x12history\r\r')
        assert await live.read() == 'history entry'
        pipe.send_text('first\x1b[13;2usecond\r')
        assert await live.read() == 'first\nsecond'


async def test_footer_warning_and_control_bytes_are_safe() -> None:
    async with editor() as (live, _, _):
        live.toolbar = lambda: [(theme.WARNING, 'warning\x1b[2J')]
        footer = live.frame()[-1]
        assert theme.sgr(theme.WARNING) in footer
        assert '\x1b[2J' not in footer
        assert r'\x1b[2J' in footer


@pytest.mark.parametrize('colorterm', ['', 'truecolor'])
@pytest.mark.parametrize('width', [10, 80])
async def test_spinner_uses_tool_accent_without_coloring_border(
    monkeypatch: pytest.MonkeyPatch, colorterm: str, width: int
) -> None:
    monkeypatch.setenv('COLORTERM', colorterm)
    async with editor() as (live, _, _):
        live.console.size = (width, 24)

        async def operation() -> None:
            top = live.frame()[0]
            plain = Text.from_ansi(top).plain
            assert len(plain) == width
            if '⠋' in plain:
                assert f'{theme.sgr(theme.ACCENT)}⠋\x1b[0m{theme.sgr(theme.MUTED)}' in top
            else:
                assert theme.sgr(theme.ACCENT) not in top
            border_style = Text.from_ansi(top).get_style_at_offset(live.console, len(plain) - 1)
            assert not border_style.bold

        assert await live.interrupts.run(operation())
        assert theme.sgr(theme.ACCENT) not in live.frame()[0]


@pytest.mark.parametrize('dismiss', [False, True])
async def test_completion_refresh_keeps_popup_without_selecting_stale_results(
    monkeypatch: pytest.MonkeyPatch, dismiss: bool
) -> None:
    held = False
    started, release, finished = anyio.Event(), anyio.Event(), anyio.Event()

    async def compute(self: CompletionWorker, operation: Callable[[], list[Completion]]) -> list[Completion]:
        if held:
            started.set()
            await release.wait()
        result = operation()
        finished.set()
        return result

    monkeypatch.setattr(CompletionWorker, 'run', compute)
    terminal = SurfaceTerminal(width=80, height=24)
    async with editor(output=terminal) as (live, pipe, _):
        live.commands.register(Command(name='hello', description='Hello', handler=lambda args: 'hello'))
        live.output.write('transcript tail\n')
        pipe.send_text('/')
        await finished.wait()
        assert any('/help' in row for row in live.frame())
        height = len(live.frame())
        history = terminal.history.copy()
        held = True
        finished = anyio.Event()
        pipe.send_text('h')
        await started.wait()
        assert len(live.frame()) == height
        assert any('/help' in row for row in live.frame())
        live.feed('tab')
        live.feed('down')
        assert live.buffer.text == '/h'
        assert highlighted(live) == []
        if dismiss:
            live.feed('escape')
        release.set()
        await finished.wait()
        assert terminal.history == history
        if dismiss:
            assert not any('/help' in row for row in live.frame())
        else:
            assert len(live.frame()) == height
            live.feed('enter')
            assert live.buffer.text == '/help'


async def test_suggestions_expand_the_prompt_box() -> None:
    ready = anyio.Event()

    class Output(io.StringIO):
        def write(self, text: str) -> int:
            if 'Hello command' in text:
                ready.set()
            return super().write(text)

    async with editor(output=Output()) as (live, pipe, _):
        live.commands.register(Command(name='hello', description='Hello command', handler=lambda args: 'hi'))
        pipe.send_text('/he')
        await ready.wait()
        plain = [Text.from_ansi(row).plain for row in live.frame()]
        dashes = [index for index, row in enumerate(plain) if row and set(row) == {'─'}]
        top, bottom = dashes[0], dashes[-1]
        inside = plain[top + 1 : bottom]
        assert inside[0].startswith('❯ /he')
        assert inside[1].startswith('/help Help')
        assert inside[2].startswith('/hello Hello command')
        assert all('│' not in row and not row.startswith('>') for row in inside)
        assert all('help' not in row for row in plain[bottom + 1 :])
        assert highlighted(live) == ['/help Help']
        live.feed('down')
        assert highlighted(live) == ['/hello Hello command']


async def test_completion_iteration_is_bounded_before_materializing() -> None:
    ready = anyio.Event()
    produced: list[int] = []

    class Output(io.StringIO):
        def write(self, text: str) -> int:
            if 'candidate0' in text:
                ready.set()
            return super().write(text)

    def candidates(args: list[str]) -> Iterator[str]:
        for index in range(100):
            produced.append(index)
            yield f'candidate{index}'
        raise AssertionError('completion consumed beyond its bound')  # pragma: no cover

    async with editor(output=Output()) as (live, pipe, _):
        live.commands.register(
            Command(name='many', description='Many candidates', handler=lambda args: '', complete=candidates)
        )
        pipe.send_text('/many ')
        await ready.wait()
        assert produced == list(range(100))
        async with live.suspended():
            assert live.buffer.text == '/many '


async def test_recalled_completion_preserves_the_nonempty_draft_and_is_undoable() -> None:
    ready = anyio.Event()

    class Output(io.StringIO):
        def write(self, text: str) -> int:
            if '/help' in text:
                ready.set()
            return super().write(text)

    async with editor(output=Output()) as (live, pipe, _):
        live.buffer.history = ['/he']
        live.buffer.replace('original draft')
        pipe.send_text('\x1b[A')
        await ready.wait()
        live.feed('tab')
        assert live.buffer.text == '/help'
        live.feed('escape')
        live.feed('down')
        assert live.buffer.text == 'original draft'
        live.feed('ctrl-z')
        assert live.buffer.text == '/help'
        live.feed('ctrl-y')
        assert live.buffer.text == 'original draft'


async def popup_shows(live: LivePrompt, text: str) -> None:
    """Wait for the completion worker to publish a popup row containing `text`."""
    while text not in Text.from_ansi('\n'.join(live.frame())).plain:
        await anyio.sleep(0.01)


def _suggestion_rows(live: LivePrompt) -> tuple[str, ...]:
    """The completion popup rows between the draft and the bottom rule."""
    frame = live.frame()
    prompt = f'{theme.sgr(theme.ACCENT)}❯\x1b[0m '
    bottom = next(
        index
        for index in range(len(frame) - 1, -1, -1)
        if (plain := Text.from_ansi(frame[index]).plain) and set(plain) == {'─'}
    )
    prompt_index = next(index for index in range(bottom - 1, -1, -1) if frame[index].startswith(prompt))
    return frame[prompt_index + 1 : bottom]


@pytest.mark.parametrize(
    ('theme_name', 'background'),
    [
        ('default', None),
        ('default', '#FFFFFF'),
        ('tokyo_night', None),
        ('github_light', None),
    ],
    ids=['default-dark', 'default-light', 'tokyo-night', 'github-light'],
)
@pytest.mark.parametrize('colorterm', ['', 'truecolor'])
async def test_selected_autocomplete_suggestion_uses_theme_accent_color(
    monkeypatch: pytest.MonkeyPatch, theme_name: str, background: str | None, colorterm: str
) -> None:
    monkeypatch.setenv('COLORTERM', colorterm)
    with theme.use(lambda: theme_name, background=background):
        async with editor() as (live, pipe, _):
            live.commands.register(Command(name='diff', description='Show diff', handler=lambda args: ''))
            live.commands.register(Command(name='debug', description='Show debug', handler=lambda args: ''))
            pipe.send_text('/d')
            await popup_shows(live, 'Show debug')
            accent, muted = theme.sgr(theme.ACCENT), theme.sgr(theme.MUTED)
            rows = _suggestion_rows(live)
            assert len(rows) == 2
            selected, unselected = rows
            selected_text, unselected_text = Text.from_ansi(selected), Text.from_ansi(unselected)
            assert selected_text.plain.startswith('/diff Show diff')
            assert unselected_text.plain.startswith('/debug Show debug')
            assert selected == f'{accent}{selected_text.plain}\x1b[0m'
            assert unselected == f'{muted}{unselected_text.plain}\x1b[0m'
            assert '\x1b[7m' not in selected
            selected_style = selected_text.get_style_at_offset(live.console, 0)
            unselected_style = unselected_text.get_style_at_offset(live.console, 0)
            assert not selected_style.reverse and selected_style.bgcolor is None
            assert selected_style.color is not None and selected_style != unselected_style
            assert not unselected_style.reverse and unselected_style.bgcolor is None

            live.feed('down')
            moved_first, moved_second = _suggestion_rows(live)
            assert moved_first == f'{muted}{selected_text.plain}\x1b[0m'
            assert moved_second == f'{accent}{unselected_text.plain}\x1b[0m'


def highlighted(live: LivePrompt) -> list[str]:
    """The plain text of highlighted suggestion rows."""
    accent = theme.sgr(theme.ACCENT)
    return [Text.from_ansi(row).plain.strip() for row in _suggestion_rows(live) if row.startswith(accent)]


async def best_match_shows(live: LivePrompt, text: str) -> None:
    """Wait for the completion worker to highlight the suggestion `text`."""
    while not any(row.startswith(text) for row in highlighted(live)):
        await anyio.sleep(0.01)


async def test_typing_a_command_name_highlights_its_best_match() -> None:
    async with editor() as (live, pipe, _):
        live.commands.register(
            Command(name='shelp', description='Substring', handler=lambda args: '', complete=lambda args: ('one',))
        )
        live.commands.register(Command(name='hello', description='Hello command', handler=lambda args: 'hi'))
        pipe.send_text('/hel')
        # Names starting with the fragment rank above a substring match registered earlier.
        await popup_shows(live, 'Substring')
        rows = [Text.from_ansi(row).plain for row in live.frame()]
        assert [row.split()[0] for row in rows if row.startswith(('/help', '/hello', '/shelp'))] == [
            '/help',
            '/hello',
            '/shelp',
        ]
        await best_match_shows(live, '/help ')
        # Enter takes the highlighted match without Tab; once it is typed in full, Enter runs it.
        live.feed('enter')
        assert live.buffer.text == '/help'
        await best_match_shows(live, '/help ')
        live.feed('enter')
        assert await live.read() == '/help'
        # Argument suggestions keep their provider's order, so none is highlighted and Enter submits.
        pipe.send_text('/shelp ')
        await popup_shows(live, 'one')
        assert highlighted(live) == []
        live.feed('enter')
        assert await live.read() == '/shelp'


async def test_history_walk_keeps_arrows_through_recalled_commands() -> None:
    async with editor() as (live, _, _):
        live.commands.register(Command(name='hello', description='Hello command', handler=lambda args: 'hi'))
        live.buffer.history = ['oldest', '/he', 'newest']
        live.buffer.replace('draft')
        live.feed('up')
        live.feed('up')
        assert live.buffer.text == '/he'
        await popup_shows(live, 'Hello command')
        live.feed('up')
        assert live.buffer.text == 'oldest'
        live.feed('down')
        await popup_shows(live, 'Hello command')
        live.feed('down')
        assert live.buffer.text == 'newest'
        live.feed('down')
        assert live.buffer.text == 'draft'


async def test_edited_recalled_command_keeps_history_arrows_until_tab_selects() -> None:
    async with editor() as (live, _, _):
        live.commands.register(Command(name='hello', description='Hello command', handler=lambda args: 'hi'))
        live.buffer.history = ['oldest', '/h']
        live.buffer.insert('draft')
        live.feed('up')
        live.feed('e')
        await popup_shows(live, 'Hello command')
        assert highlighted(live) == []
        live.feed('up')
        assert live.buffer.text == 'oldest'
        live.feed('down')
        live.feed('down')
        assert live.buffer.text == 'draft'

    async with editor() as (live, _, _):
        live.commands.register(Command(name='hello', description='Hello command', handler=lambda args: 'hi'))
        live.buffer.history = ['/h']
        live.buffer.insert('draft')
        live.feed('up')
        live.feed('e')
        await popup_shows(live, 'Hello command')
        live.feed('tab')
        assert highlighted(live)[0].startswith('/help ')
        live.feed('down')
        assert live.buffer.text == '/he'
        assert highlighted(live)[0].startswith('/hello ')
        live.feed('escape')
        live.feed('down')
        assert live.buffer.text == 'draft'
        live.feed('ctrl-z')
        assert live.buffer.text == '/he'


async def test_edited_multiline_recall_restores_draft_only_at_the_boundary() -> None:
    async with editor() as (live, _, _):
        live.buffer.history = ['first\nsecond']
        live.buffer.insert('draft')
        live.feed('up')
        live.feed('x')
        live.feed('up')
        assert (live.buffer.text, live.buffer.cursor) == ('first\nsecondx', 5)
        live.feed('down')
        assert live.buffer.text == 'first\nsecondx'
        live.feed('down')
        assert live.buffer.text == 'draft'
        live.feed('ctrl-z')
        assert live.buffer.text == 'first\nsecondx'
        live.feed('ctrl-y')
        live.feed('enter')
        assert await live.read() == 'draft'
        for key in ('ctrl-z', 'ctrl-y'):
            live.feed(key)
            assert live.buffer.text == ''
        live.feed('up')
        live.feed('x')
        live.feed('down')
        assert live.buffer.text == 'draftx'


async def test_tab_hands_arrows_to_popup_during_history_walk() -> None:
    async with editor() as (live, _, _):
        live.commands.register(Command(name='hello', description='Hello command', handler=lambda args: 'hi'))
        live.buffer.history = ['oldest', '/he']
        live.feed('up')
        await popup_shows(live, 'Hello command')
        # Escape closes the popup without ending the walk, and Tab looks the suggestions up again.
        live.feed('escape')
        live.feed('tab')
        await popup_shows(live, 'Hello command')
        live.feed('tab')
        live.feed('down')
        live.feed('up')
        live.feed('up')
        live.feed('enter')
        assert live.buffer.text == '/hello'
        live.feed('up')
        assert live.buffer.text == '/he'


async def test_typed_command_prefix_arrows_cycle_popup() -> None:
    async with editor() as (live, pipe, _):
        live.commands.register(Command(name='hello', description='Hello command', handler=lambda args: 'hi'))
        live.buffer.history = ['older']
        pipe.send_text('/he')
        await popup_shows(live, 'Hello command')
        live.feed('up')
        live.feed('enter')
        assert live.buffer.text == '/hello'
        live.feed('escape')
        live.feed('up')
        assert live.buffer.text == 'older'


@pytest.mark.parametrize('menu', [False, True])
async def test_blocked_completion_does_not_hold_terminal_ownership(menu: bool) -> None:
    started = anyio.Event()
    release, finished = ThreadEvent(), ThreadEvent()
    output = io.StringIO()
    loop = asyncio.get_running_loop()

    def blocked(args: list[str]) -> list[str]:
        loop.call_soon_threadsafe(started.set)
        try:
            assert release.wait(timeout=5)
            return ['late result']
        finally:
            finished.set()

    try:
        async with editor(output=output) as (live, pipe, _):
            live.commands.register(
                Command(name='blocked', description='Blocked', handler=lambda args: '', complete=blocked)
            )
            pipe.send_text('/blocked ')
            await started.wait()
            if menu:
                async with live.suspended():
                    assert not finished.is_set()
                    assert live.buffer.text == '/blocked '
                    live.commands.unregister(['blocked'])
        assert not finished.is_set()
        assert output.getvalue().endswith(LEAVE)
        before = output.getvalue()
    finally:
        release.set()
        assert await in_worker(finished.wait, 5)
    assert output.getvalue() == before


async def test_completion_exception_is_reported_without_ending_editor() -> None:
    failed, recovered = anyio.Event(), anyio.Event()

    class Output(io.StringIO):
        def write(self, text: str) -> int:
            if 'Completion unavailable' in text:
                failed.set()
            if '/help' in text:
                recovered.set()
            return super().write(text)

    def broken(args: list[str]) -> list[str]:
        raise RuntimeError('broken provider')

    async with editor(output=Output()) as (live, pipe, _):
        live.commands.register(Command(name='broken', description='Broken', handler=lambda args: '', complete=broken))
        pipe.send_text('/broken ')
        await failed.wait()
        assert live.buffer.text == '/broken '
        assert any('broken provider' in row for row in live.frame())
        pipe.send_text('\x15/he')
        await recovered.wait()
        live.feed('tab')
        assert live.buffer.text == '/help'
        assert not any('Completion unavailable' in row for row in live.frame())


@pytest.mark.skipif(sys.platform == 'win32', reason='SIGWINCH is POSIX-only')
async def test_live_resize_signal_schedules_viewport_clear_without_losing_draft() -> None:
    cleared = anyio.Event()

    class Output(io.StringIO):
        def write(self, text: str) -> int:
            if '\x1b[2J' in text:
                cleared.set()
            return super().write(text)

    async with editor(output=Output()) as (live, _, _):
        live.buffer.replace('retained during resize signal')
        live.paint()
        signal.raise_signal(signal.SIGWINCH)
        await cleared.wait()
        assert live.buffer.text == 'retained during resize signal'


@pytest.mark.skipif(sys.platform == 'win32', reason='SIGWINCH is POSIX-only')
async def test_resize_signal_notifies_the_surface_from_the_event_loop(monkeypatch: pytest.MonkeyPatch) -> None:
    """The handler can interrupt a paint or selection holding the surface's lock in the same thread."""
    async with editor() as (live, _, _):
        notices: list[bool] = []
        monkeypatch.setattr(live.output, 'resize_notice', lambda: notices.append(True))
        signal.raise_signal(signal.SIGWINCH)
        assert notices == []
        await asyncio.sleep(0)
        assert notices == [True]


async def test_automated_wake_preserves_draft_and_prioritizes_user_input() -> None:
    async with editor() as (live, _, _):
        live.buffer.replace('unfinished pirate hamster prompt')
        live.buffer.cursor = 9
        live.wake()
        live.wake()
        live.submit('user follow-up')
        assert await live.read() == 'user follow-up'
        with pytest.raises(PromptWakeup):
            await live.read()
        assert live.buffer.display() == ('unfinished pirate hamster prompt', 9)
        assert live.history.get_strings() == []
        assert live.queued_messages == ()
        with anyio.move_on_after(0) as waiting:
            await live.read()
        assert waiting.cancelled_caught
        live.submit(EOFError())
        with pytest.raises(EOFError):
            await live.read()


@pytest.mark.parametrize('wake', [False, True])
async def test_removing_queued_prompt_does_not_discard_pending_wake(wake: bool) -> None:
    async with editor() as (live, _, _):
        live.feed('paste', 'remove me')
        live.feed('enter')
        if wake:
            live.wake()
        live.feed('up')
        live.buffer.replace('')
        live.feed('enter')
        assert live.queued_messages == ()
        if wake:
            with pytest.raises(PromptWakeup):
                await live.read()
        else:
            with anyio.move_on_after(0) as waiting:
                await live.read()
            assert waiting.cancelled_caught


async def test_page_keys_and_wheel_scroll_the_transcript_without_touching_the_draft() -> None:
    terminal = SurfaceTerminal(width=80, height=24)
    async with editor(output=terminal) as (live, _pipe, _):
        for index in range(60):
            live.output.write(f'line {index}\n')
        live.buffer.replace('draft')
        live.notice = 'kept notice'
        live.paint()
        newest = terminal.lines()[0]
        live.feed('pageup')
        assert live.output.view.anchor is not None
        await anyio.sleep(0)  # Scrolling paints once the input callback returns.
        assert terminal.lines()[0] != newest
        assert live.buffer.text == 'draft' and live.notice == 'kept notice'
        paged = terminal.lines()[0]
        live.feed('mouse', '\x1b[<0;10;5M')  # A click scrolls nothing.
        assert terminal.lines()[0] == paged
        live.feed('mouse', '\x1b[<68;10;5M')  # Shift+wheel up.
        await anyio.sleep(0)
        assert terminal.lines()[0] == f'line {int(paged.split()[1]) - WHEEL_ROWS}'
        live.feed('mouse', 'not a mouse report')
        live.feed('pagedown')
        live.feed('pagedown')
        assert live.output.view.anchor is None
        live.feed('pageup')
        live.feed('enter')
        assert await live.read() == 'draft'
        assert live.output.view.anchor is None, 'submitting returns to the newest output'


async def test_wheel_reports_arrive_through_the_decoder() -> None:
    terminal = SurfaceTerminal(width=80, height=24)
    async with editor(output=terminal) as (live, pipe, _):
        for index in range(60):
            live.output.write(f'line {index}\n')
        live.paint()
        pipe.send_text('\x1b[<64;10;5M')
        with anyio.fail_after(2):
            while live.output.view.anchor is None:
                await anyio.sleep(0.01)
        pipe.send_text('\x1b[6~')
        with anyio.fail_after(2):
            while live.output.view.anchor is not None:  # pyright: ignore[reportUnnecessaryComparison] -- changed by input
                await anyio.sleep(0.01)


@pytest.mark.parametrize('inline', [False, True])
async def test_clicking_a_status_row_link_opens_it(inline: bool) -> None:
    """Full screen, a click opens it; inline, the mouse is the terminal's, so the row carries an OSC 8 hyperlink."""
    url = 'https://desktop.example/vnc.html?token=t'
    status = Status(
        model='m',
        fields=lambda: ('plugins',),
        status_segments=(lambda: 'docker sandbox', lambda: StatusLink(text='watch live', url=url)),
    )
    terminal = SurfaceTerminal(width=80, height=24)
    async with editor(output=terminal, toolbar=status.toolbar, inline=inline) as (live, _, _):
        opened: list[str] = []
        live.output.open_url = opened.append
        live.paint()
        if inline:
            assert hyperlink('watch live ↗', url=url) in terminal.getvalue()
            return
        footer = terminal.lines()[-1]
        assert footer.strip() == 'docker sandbox | watch live ↗'
        column = footer.index('watch') + 1
        live.feed('mouse', f'\x1b[<0;{column};24M')
        live.feed('mouse', f'\x1b[<0;{column};24m')
        assert opened == [url]


async def test_a_footer_cut_inside_a_link_closes_it() -> None:
    """Otherwise the terminal would link everything printed after the footer."""
    url = 'https://desktop.example/vnc.html'
    status = Status(
        model='m',
        fields=lambda: ('plugins',),
        status_segments=(lambda: 'docker sandbox', lambda: StatusLink(text='watch live', url=url)),
    )
    terminal = SurfaceTerminal(width=24, height=24)
    async with editor(output=terminal, toolbar=status.toolbar, inline=True, width=24) as (live, _, _):
        live.paint()
    cut = terminal.getvalue().rpartition(f'{LINK_START};{url}\x1b\\')[2]
    row = cut.partition('\r')[0]
    assert row.startswith('watch …') and LINK_END in row


async def test_a_mouse_drag_copies_the_transcript_without_touching_the_draft() -> None:
    terminal = SurfaceTerminal(width=80, height=24)
    async with editor(output=terminal) as (live, pipe, _):
        live.output.write('copy this line\n')
        live.buffer.replace('draft')
        live.paint()
        pipe.send_text('\x1b[<0;1;1M\x1b[<32;9;1M\x1b[<0;9;1m')
        with anyio.fail_after(2):
            while not live.notice:
                await anyio.sleep(0.01)
        assert live.notice == 'Copied the selection to the clipboard.'
        assert make_clipboard_copy('copy this') in terminal.getvalue()
        assert live.buffer.text == 'draft'
        live.feed('x')
        assert live.notice == '', 'the next key clears the notice'


@pytest.mark.parametrize(
    ('key', 'windows'), [('alt-enter', False), ('ctrl-enter', True), ('alt-m', False), ('alt-m', True)]
)
async def test_steering_returns_the_transcript_to_the_newest_output(key: str, windows: bool) -> None:
    steered: list[str] = []

    def steer(text: str) -> bool:
        steered.append(text)
        return True

    async with editor() as (live, _, _):
        live.steer = steer
        live.ctrl_enter_steers = windows
        for index in range(60):
            live.output.write(f'line {index}\n')
        live.paint()
        # The draft steers.
        live.feed('pageup')
        assert live.output.view.anchor is not None
        live.buffer.replace('steer the draft')
        live.feed(key)
        assert live.output.view.anchor is None
        # A queued prompt steers.
        live.buffer.replace('steer the queue')
        live.feed('enter')
        live.feed('pageup')
        live.feed(key)
        assert live.output.view.anchor is None
        # A command never steers, so the view stays where the user scrolled.
        live.buffer.replace('/help')
        live.feed('enter')
        live.feed('pageup')
        live.feed(key)
        assert live.output.view.anchor is not None
        assert await live.read() == '/help'
    assert steered == ['steer the draft', 'steer the queue']


async def test_ctrl_enter_enters_outside_windows() -> None:
    steered: list[str] = []

    def steer(text: str) -> bool:
        steered.append(text)
        return True

    async with editor() as (live, _, _):
        live.steer = steer
        live.ctrl_enter_steers = False
        live.buffer.replace('queued')
        live.feed('ctrl-enter')
        live.buffer.replace('steered')
        live.feed('alt-enter')
        assert await live.read() == 'queued'
    assert steered == ['steered']


@pytest.mark.parametrize('shift_enter', ['\x1b[13;2u', '\x1b[27;2;13~'])
@pytest.mark.parametrize('windows', [True, False])
async def test_windows_ctrl_enter_steers_and_shift_enter_inserts_a_newline(shift_enter: str, windows: bool) -> None:
    """Windows Terminal sends Ctrl+Enter as LF unless it reports modified keys (#13907)."""
    steered: list[str] = []

    def steer(text: str) -> bool:
        steered.append(text)
        return True

    async with editor() as (live, pipe, _):
        live.steer = steer
        live.ctrl_enter_steers = windows
        pipe.send_text(f'steer\x1b[13;5uLF\none{shift_enter}two\r')
        if windows:
            assert await live.read() == 'one\ntwo'
        else:
            # Ctrl+Enter is Enter and Ctrl+J a newline, as before.
            assert await live.read() == 'steer'
            assert await live.read() == 'LF\none\ntwo'
    assert steered == (['steer', 'LF'] if windows else [])


class FrameClock:
    """A settable clock that records the times at which the editor built a frame."""

    def __init__(self) -> None:
        self.now = 0.0
        self.built: list[float] = []

    def __call__(self) -> float:
        return self.now

    def watch(self, live: LivePrompt, monkeypatch: pytest.MonkeyPatch) -> None:
        frame = live.frame

        def recorded() -> tuple[str, ...]:
            self.built.append(self.now)
            return frame()

        monkeypatch.setattr(live, 'frame', recorded)

    def run(self, live: LivePrompt, *, until: float, step: float = 0.25) -> list[float]:
        """Tick the editor every `step` seconds of simulated time and return the frames it built meanwhile."""
        self.built.clear()
        while self.now < until:
            self.now += step
            live.tick()
        return self.built


async def test_an_idle_editor_rebuilds_its_frame_once_a_second_not_ten_times(monkeypatch: pytest.MonkeyPatch) -> None:
    clock = FrameClock()
    async with editor(clock=clock) as (live, _, _):
        clock.watch(live, monkeypatch)
        assert IDLE_REPAINT == 1
        assert clock.run(live, until=3) == [1.0, 2.0, 3.0]
        live.feed('x')
        assert clock.built[-1] == 3.0, 'a key paints at once'
        assert clock.run(live, until=5) == [4.0, 5.0], 'and the idle count restarts from it'
        live.console.size = (60, 20)
        assert clock.run(live, until=5.25) == [5.25], 'a resize without SIGWINCH paints on the next tick'
        async with live.suspended():
            assert clock.run(live, until=7) == [], 'a menu owns the screen'


async def test_an_idle_editor_sleeps_until_its_next_repaint_is_due() -> None:
    clock = FrameClock()
    forks: list[str] = []
    async with editor(clock=clock, panel=lambda _: forks) as (live, _, _):
        clock.now = 5
        assert live.tick() == IDLE_REPAINT, 'it just repainted'
        clock.now += 0.25
        assert live.tick() == 0.75
        live.feed('x')
        assert live.tick() == IDLE_REPAINT, 'a key paints, which restarts the wait'
        async with live.suspended():
            clock.now += 3
            assert live.tick() == IDLE_REPAINT, 'a menu owns the screen'
        forks.append('FORK #1 running')
        clock.now += IDLE_REPAINT
        assert live.tick() == 0.1, 'forks animate'


async def test_a_read_wakes_the_timed_repaint_to_animate_the_work_it_starts(monkeypatch: pytest.MonkeyPatch) -> None:
    clock = FrameClock()
    async with editor(clock=clock) as (live, _, _):
        await anyio.wait_all_tasks_blocked()
        delays: list[float] = []
        tick = live.tick

        def recorded() -> float:
            delays.append(tick())
            return delays[-1]

        monkeypatch.setattr(live, 'tick', recorded)
        live.submit('hi')
        assert await live.read() == 'hi'
        await anyio.wait_all_tasks_blocked()
        assert delays == [0.1], 'the turn it starts shows its spinner at once'


async def test_running_forks_animate_every_tick_until_a_second_after_they_settle(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    clock = FrameClock()
    forks = ['FORK #1 running']
    async with editor(clock=clock, panel=lambda _: forks) as (live, _, _):
        clock.watch(live, monkeypatch)
        assert clock.run(live, until=1) == [0.25, 0.5, 0.75, 1.0]
        forks.clear()
        assert clock.run(live, until=3) == [1.25, 1.5, 1.75, 2.0, 3.0]


async def test_a_panel_too_small_to_show_stops_animating(monkeypatch: pytest.MonkeyPatch) -> None:
    clock = FrameClock()
    async with editor(clock=clock, panel=lambda _: ['FORK #1 running']) as (live, _, _):
        clock.watch(live, monkeypatch)
        live.console.size = (5, 5)
        assert clock.run(live, until=3) == [0.25, 0.5, 0.75, 1.0, 2.0, 3.0]


async def test_idle_output_too_soon_after_a_frame_paints_on_the_next_tick() -> None:
    clock = FrameClock()
    terminal = SurfaceTerminal(width=80, height=24)
    async with editor(output=terminal, clock=clock) as (live, _, _):
        live.output.clock = clock
        live.feed('x')
        live.console.print('Input cleared.')
        assert 'Input cleared.' not in terminal.lines(), 'within a frame of the key'
        clock.now += 0.1
        live.tick()
        assert 'Input cleared.' in terminal.lines()


async def test_reading_shows_the_status_the_shell_set_before_it() -> None:
    model = ['old-model']
    terminal = SurfaceTerminal(width=80, height=24)
    async with editor(output=terminal, toolbar=lambda: [('', model[0])]) as (live, _, _):
        model[0] = 'new-model'
        live.wake()
        with pytest.raises(PromptWakeup):
            await live.read()
        assert terminal.lines()[-1].strip() == 'new-model'


async def test_the_editor_opens_compact_below_the_shell() -> None:
    terminal = SurfaceTerminal(width=80, height=24)
    terminal.write('$ clai2\r\n')
    async with editor(output=terminal, inline=True) as (live, _, _):
        live.buffer.replace('draft')
        live.paint()
        assert not terminal.alternate
        lines = terminal.lines()
        assert lines[0] == '$ clai2' and lines[1] == ''
        assert any(line.startswith('❯ draft') for line in lines[2:6])
        assert lines[-1] == '', 'the panel takes only the rows it needs'


async def test_the_full_screen_editor_takes_the_terminal_from_the_start() -> None:
    terminal = SurfaceTerminal(width=80, height=24)
    terminal.write('$ clai2\r\n')
    async with editor(output=terminal) as (live, _, _):
        live.buffer.replace('draft')
        live.paint()
        assert terminal.alternate
        assert terminal.lines()[0] == ''
        assert terminal.lines()[-1].strip() == 'ready', 'the editor sits at the bottom of the terminal'


async def run_command(renderer: StreamRenderer, *, call_id: str, command: str, output: str) -> None:
    """Stream a finished foreground command and its tool result, whose output ends with the harness's handles."""
    await renderer.on_stream_event(
        FunctionToolCallEvent(part=ToolCallPart('shell', {'command': command}, tool_call_id=call_id))
    )
    lines = output.count('\n')
    await renderer.on_stream_event(
        CommandFinishedEvent(
            tool_call_id=call_id,
            pid=7,
            output_path='/tmp/out',
            status_path='/tmp/status',
            exit_code=0,
            truncated=False,
            line_count=lines,
        )
    )
    result = f'{output}PID: 7 (supervisor; use `kill` to stop)\nOutput: /tmp/out\nStatus: /tmp/status'
    await renderer.on_stream_event(FunctionToolResultEvent(part=ToolReturnPart('shell', result, tool_call_id=call_id)))
    await renderer.finish()


@pytest.mark.parametrize('inline', [False, True])
async def test_ctrl_o_expands_command_output_in_place_and_keeps_it_across_a_resize(inline: bool) -> None:
    terminal = SurfaceTerminal(width=80, height=24)
    async with editor(output=terminal, inline=inline) as (live, _, _):
        renderer = StreamRenderer(live.console, stop_loading=lambda: None)
        await run_command(renderer, call_id='s', command='make test', output='passed one\npassed two\n')

        def shown() -> list[str]:
            live.output.refresh()
            live.paint()
            return [line for line in terminal.lines() if line][:8]

        assert shown()[:2] == ['● shell make test', '  ⎿ exit 0 · 2 lines · ctrl+o to expand']
        live.feed('ctrl-o')
        assert live.notice == 'Showing command output.'
        expanded = ['● shell make test', '  ⎿ exit 0 · 2 lines', '    passed one', '    passed two']
        assert shown()[:4] == expanded
        assert live.output.full_screen is not inline, 'inline output that still fits stays inline'
        # A result that arrives while output is shown opens expanded.
        await run_command(renderer, call_id='l', command='ls', output='app.py\n')
        assert shown()[4:7] == ['● shell ls', '  ⎿ exit 0 · 1 line', '    app.py']
        terminal.resize(width=30, height=24)
        live.console.size = (30, 24)
        live.output.resize_notice()
        assert shown()[:4] == expanded
        live.feed('ctrl-o')
        assert live.notice == 'Hiding command output.'
        # The hint is left out where it does not fit.
        assert shown()[:3] == ['● shell make test', '  ⎿ exit 0 · 2 lines', '● shell ls']


async def test_ctrl_o_shows_output_already_printed_to_scrollback_on_the_alternate_screen() -> None:
    terminal = SurfaceTerminal(width=80, height=24)
    async with editor(output=terminal, inline=True) as (live, _, _):
        renderer = StreamRenderer(live.console, stop_loading=lambda: None)
        await run_command(renderer, call_id='l', command='ls src', output='src/app.py\nsrc/util.py\n')
        # A menu or command between turns prints the inline rows into the terminal's scrollback.
        live.output.release()
        live.paint()
        assert not live.output.full_screen
        live.feed('ctrl-o')
        assert live.output.full_screen
        assert '    src/util.py' in terminal.lines()


async def test_idle_descriptions_and_queue_actions_without_a_turn() -> None:
    async with editor() as (live, _, _):
        assert [live.calibration.input_action(key) for key in ('ctrl-l', 'ctrl-v', 'ctrl-r')] == [
            'clear transcript',
            'paste image',
            'search history',
        ]
        assert live.calibration.input_action(live.bindings().key('steer')) == 'no active steering target'
        live.calibration.unrecognized('\x1b[99~')  # No key test open: nothing to report.
        live.busy_delivery = lambda: 'next-checkpoint'
        live.submit('first')
        live.submit('second')
        # Idle: there is no run to steer into, so Send just sends, whatever is queued.
        live.buffer.replace('steer me')
        assert live.send_route() == 'send'
        first, second = live.queued_prompts()
        live.edit_queue_entry(first)
        assert live.send_route() == 'save'
        live.edit_queue_entry(second)  # Editing another ends the first edit.
        live.stop_editing()
        # Keys typed before the queue panel arms go to the composer, not to its actions.
        live.buffer.reset()
        live.feed('f4')
        live.feed('x')
        live.feed('paste', 'y')
        live.feed('up')
        assert live.buffer.text == 'xy'
        await anyio.lowlevel.checkpoint()
        live.feed('s')  # No turn runs, so nothing steers.
        assert live.notice == 'Cannot steer this input now. Commands and shell lines never steer.'
        # The draft stays through a wakeup.
        for entry in live.queued_prompts():
            live.discard(entry)
        live.wake()
        with pytest.raises(PromptWakeup):
            await live.read()
        assert live.buffer.text == 'xy'


async def test_send_describes_answering_a_question_and_a_checkpoint_delivery() -> None:
    async with editor() as (live, _, _):
        release = anyio.Event()
        question = Question(
            header='Pick', question='Which?', options=(QuestionOption(label='A'), QuestionOption(label='B'))
        )
        async with anyio.create_task_group() as tasks:
            tasks.start_soon(live.questions.ask, AskUserRequest(id='request', questions=(question,)))
            await anyio.wait_all_tasks_blocked()
            assert live.send_route() == 'question'
            live.questions.submit(None)
        async with anyio.create_task_group() as tasks:
            tasks.start_soon(live.interrupts.run, release.wait())
            await anyio.wait_all_tasks_blocked()
            live.busy_delivery = lambda: 'next-checkpoint'
            live.buffer.replace('steer me')
            assert live.send_route() == 'next-checkpoint'
            release.set()


async def test_escape_switches_working_rule_to_interrupting_and_second_escape_reports_notice() -> None:
    """Not a VCR test: the Interrupting rule, its stage timing and the Esc notice are local editor state."""
    now = [100.0]
    async with editor() as (live, _, _):
        live.interrupts = Interrupts(clock=lambda: now[0])
        started, release_cleanup, done = anyio.Event(), anyio.Event(), anyio.Event()

        async def operation() -> None:
            started.set()
            try:
                await anyio.sleep_forever()
            finally:
                with anyio.CancelScope(shield=True):
                    await release_cleanup.wait()

        async def run() -> None:
            assert not await live.interrupts.run(operation())
            done.set()

        async with anyio.create_task_group() as tasks:
            tasks.start_soon(run)
            await started.wait()
            now[0] = 105.0
            assert any('─ Working ' in Text.from_ansi(row).plain for row in live.frame())

            live.feed('escape')
            rule = next(Text.from_ansi(row).plain for row in live.frame() if 'Interrupting' in row)
            assert '─ Interrupting ' in rule
            assert 'Esc to interrupt' not in rule
            assert live.notice == ''

            live.feed('escape')
            assert live.notice == 'Still interrupting...'

            live.interrupts.set_stage('saving turn')
            now[0] = 105.5
            rule = next(Text.from_ansi(row).plain for row in live.frame() if 'Interrupting' in row)
            assert 'saving turn' not in rule
            now[0] = 106.5
            rule = next(Text.from_ansi(row).plain for row in live.frame() if 'Interrupting' in row)
            assert 'saving turn' in rule
            live.feed('escape')
            assert live.notice == 'Still interrupting (saving turn)...'

            # Draft and edit states keep their keys in the Interrupting rule as well.
            live.buffer.replace('next')
            rule = next(Text.from_ansi(row).plain for row in live.frame() if 'Interrupting' in row)
            assert 'Interrupting' in rule and 'to queue' in rule
            live.submit('queued')
            live.edit_queue_entry(live.queued_prompts()[0])
            rule = next(Text.from_ansi(row).plain for row in live.frame() if 'Interrupting' in row)
            assert 'Interrupting' in rule and 'to save' in rule
            live.stop_editing()
            live.buffer.reset()

            release_cleanup.set()
            await done.wait()

        # Hidden runs (such as TurnEnd hooks) draw no Working rule; Esc still cancels them, without a notice.
        hidden_started = anyio.Event()
        user_cancelled: list[bool] = []

        async def hidden() -> None:
            hidden_started.set()
            await anyio.sleep_forever()

        async def run_hidden() -> None:
            user_cancelled.append(not await live.interrupts.run(hidden(), visible=False))

        with anyio.fail_after(READINESS_WAIT_TIMEOUT):
            async with anyio.create_task_group() as tasks:
                tasks.start_soon(run_hidden)
                await hidden_started.wait()
                assert not any('Working' in Text.from_ansi(row).plain for row in live.frame())
                live.notice = ''
                live.feed('escape')
                assert live.interrupts.interrupting
                live.feed('escape')
                assert live.notice == ''
        # The group ended by itself: only Esc could have stopped the run, and `run` says it was the user.
        assert user_cancelled == [True]
        assert not live.interrupts.active
