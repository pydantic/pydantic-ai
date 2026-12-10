"""Draft selection through editing state, terminal decoding, and the live surface."""

from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor

import anyio
import pytest
from termflow.ansi import make_clipboard_copy
from termflow.tui.completion import Completion

from pydantic_ai_harness.ask_user import AskUserResponse
from pydantic_ai_pax.ui.prompt.prompt_buffer import PromptBuffer
from pydantic_ai_pax.ui.prompt.prompt_completion import CompletionWorker
from tests._timeouts import READINESS_WAIT_TIMEOUT
from tests.pax.surface_terminal import SurfaceTerminal
from tests.pax.test_input_ergonomics import question_request
from tests.pax.test_live_prompt import editor
from tests.pax.test_prompt_surface import highlighted


@pytest.mark.parametrize(
    ('keys', 'selected'),
    [
        (('shift-left', 'shift-left'), 'wo'),
        (('ctrl-shift-left',), 'two'),
        (('shift-home',), 'one two'),
        (('ctrl-shift-home',), 'one two'),
        (('ctrl-home', 'shift-right', 'shift-right'), 'on'),
        (('ctrl-home', 'ctrl-shift-right'), 'one'),
        (('ctrl-home', 'shift-end'), 'one two'),
        (('ctrl-home', 'ctrl-shift-end'), 'one two'),
        (('ctrl-shift-a',), 'one two'),
        (('super-a',), 'one two'),
    ],
)
def test_shift_navigation_selects_draft(keys: tuple[str, ...], selected: str) -> None:
    buffer = PromptBuffer(text='one two', cursor=7)
    for key in keys:
        assert buffer.edit(key)
    assert buffer.selected_text == selected
    assert buffer.text == 'one two'


@pytest.mark.parametrize('reverse', [False, True])
@pytest.mark.parametrize('action', ['type', 'paste', 'backspace', 'delete'])
def test_selection_replacement_and_undo(action: str, reverse: bool) -> None:
    buffer = PromptBuffer(text='one two three', cursor=13)
    buffer.select(*(7, 4) if reverse else (4, 7))
    if action in ('type', 'paste'):
        buffer.insert('x' if action == 'type' else 'pasted\ntext', paste=action == 'paste')
        replacement = 'x' if action == 'type' else 'pasted\ntext'
    else:
        buffer.edit(action)
        replacement = ''
    assert buffer.text == f'one {replacement} three'
    assert buffer.selection is None
    buffer.undo()
    assert buffer.text == 'one two three'
    assert buffer.selected_text == 'two'
    assert buffer.cursor == (4 if reverse else 7)
    buffer.redo()
    assert buffer.text == f'one {replacement} three'
    assert buffer.selection is None


def test_selection_reversal_collapse_and_vertical_edges() -> None:
    buffer = PromptBuffer(text='ab\ncd', cursor=5, history=['history'])
    buffer.edit('shift-up')
    assert buffer.selected_text == '\ncd'
    buffer.edit('shift-up')
    assert buffer.selected_text == 'ab\ncd'
    buffer.edit('shift-down')
    assert buffer.selected_text == 'cd'
    buffer.edit('shift-down')
    assert buffer.selection is None
    assert buffer.history_index is None
    buffer.select(1, 4)
    buffer.edit('left')
    assert buffer.cursor == 1 and buffer.selection is None
    buffer.select(4, 1)
    buffer.edit('right')
    assert buffer.cursor == 4 and buffer.selection is None
    buffer.select(1, 4)
    buffer.edit('home')
    assert buffer.cursor == 3 and buffer.selection is None
    buffer.select(1, 4)
    buffer.vertical(backwards=False)
    assert buffer.selection is None
    buffer.select(0, 1)
    buffer.replace('new draft')
    assert buffer.selection is None
    assert not buffer.clear_selection()


def test_selected_folded_paste_copies_source_and_restores_on_undo() -> None:
    buffer = PromptBuffer()
    pasted = 'one\ntwo\nthree\nfour\nfive\n'
    buffer.insert(pasted, paste=True)
    buffer.rows(width=40, limit=4)
    assert buffer.cell_span(0, 3) == (0, len(pasted))
    buffer.select(*buffer.cell_span(0, 3))
    assert buffer.selected_text == pasted
    buffer.insert('replacement')
    buffer.undo()
    assert buffer.selected_text == pasted
    assert buffer.display()[0] == '[paste 5 lines]'
    buffer.reset()
    assert buffer.selection is None


def test_draft_cell_mapping_wrap_tabs_wide_combining_and_newlines() -> None:
    buffer = PromptBuffer(text='a 界e\u0301\tword\nlast', cursor=0)
    buffer.rows(width=10, limit=10)
    assert buffer.cell_span(0, 2) == (2, 3)
    assert buffer.cell_span(0, 3) == (2, 3)
    assert buffer.cell_span(0, 4) == (3, 5)
    assert buffer.cell_span(0, 7) == (5, 6)
    assert buffer.cell_span(1, 0, unit='word') == (6, 10)
    assert buffer.cell_span(1, 0, unit='line') == (0, 11)
    assert buffer.cell_span(2, 2, unit='line') == (11, 15)
    assert buffer.cell_span(2, 50) == (15, 15)
    assert buffer.cell_span(-1, -10) == (0, 1)
    assert buffer.cell_span(50, 50) == (15, 15)
    empty = PromptBuffer()
    assert empty.cell_span(0, 0) == (0, 0)


@pytest.mark.parametrize('inline', [False, True])
async def test_decoder_selection_copy_escape_and_existing_interrupt(inline: bool) -> None:
    async with editor(inline=inline) as (live, pipe, output):
        live.buffer.replace('draft')
        pipe.send_text('\x1b[1;2D\x1b[1;2D')
        live.keys.read()
        assert live.buffer.selected_text == 'ft'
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
            live.feed('ctrl-c')
            assert live.notice == 'Copied the selection to the clipboard. Esc clears the selection.'
            assert make_clipboard_copy('ft') in output.getvalue()
            assert live.buffer.selected_text == 'ft' and not done.is_set()
            live.feed('escape')
            assert live.buffer.selection is None and not done.is_set()
            live.feed('escape')
            await done.wait()
        live.feed('ctrl-c')
        assert live.buffer.text == ''


@pytest.mark.parametrize('query', ['', 'z'])
async def test_escape_exits_history_search_started_with_selection(query: str) -> None:
    async with editor() as (live, _, _):
        live.buffer.replace('draft')
        live.buffer.select(1, 4)
        live.feed('ctrl-r')
        for key in query:
            live.feed(key)
        assert live.buffer.search == query
        live.feed('escape')
        assert live.buffer.search is None
        assert live.buffer.text == 'draft'
        assert live.buffer.selection is None


@pytest.mark.parametrize('query', ['', 'z'])
async def test_interrupt_exits_history_search_started_with_selection(query: str) -> None:
    async with editor() as (live, _, output):
        live.buffer.replace('draft')
        live.buffer.select(1, 4)
        live.feed('ctrl-r')
        for key in query:
            live.feed(key)
        assert live.buffer.search == query
        live.feed('ctrl-c')
        assert live.buffer.search is None
        assert live.buffer.text == ''
        assert make_clipboard_copy('raf') not in output.getvalue()
        with pytest.raises(KeyboardInterrupt):
            await live.read()


@pytest.mark.parametrize('key', ['escape', 'ctrl-c'])
async def test_focused_question_keeps_draft_selection(key: str) -> None:
    async with editor() as (live, _, output):
        live.buffer.replace('draft')
        live.buffer.select(1, 4)
        responses: list[AskUserResponse] = []

        async def ask() -> None:
            responses.append(await live.questions.ask(question_request()))

        async with anyio.create_task_group() as tasks:
            tasks.start_soon(ask)
            await anyio.wait_all_tasks_blocked()
            live.feed('f2')
            await anyio.lowlevel.checkpoint()
            assert live.questions.focused
            live.feed(key)
            await anyio.wait_all_tasks_blocked()
            assert not live.questions.focused
            assert live.buffer.selected_text == 'raf'
            assert make_clipboard_copy('raf') not in output.getvalue()
            if key == 'ctrl-c':
                assert responses and responses[0].cancelled
            else:
                assert live.questions.menu is not None and responses == []
                tasks.cancel_scope.cancel()


@pytest.mark.parametrize('key', ['escape', 'ctrl-c'])
async def test_queue_close_keeps_draft_selection(key: str) -> None:
    async with editor() as (live, _, output):
        live.submit('queued')
        live.buffer.replace('draft')
        live.buffer.select(1, 4)
        live.feed('f4')
        await anyio.lowlevel.checkpoint()
        assert 'e Edit - d Remove - s Steer' in '\n'.join(live.frame())
        live.feed(key)
        assert 'e Edit - d Remove - s Steer' not in '\n'.join(live.frame())
        assert live.queued_messages == ('queued',)
        assert live.buffer.selected_text == 'raf'
        assert make_clipboard_copy('raf') not in output.getvalue()


async def test_draft_mouse_drag_copy_replace_and_undo_while_output_streams() -> None:
    terminal = SurfaceTerminal(width=80, height=24)
    async with editor(output=terminal) as (live, pipe, _):
        live.buffer.replace('one two three')
        live.paint()
        row = next(index + 1 for index, line in enumerate(terminal.lines()) if line.startswith('❯ '))
        pipe.send_text(f'\x1b[<0;7;{row}M\x1b[<32;9;{row}M\x1b[<0;9;{row}m')
        live.keys.read()
        await anyio.sleep(0)
        assert live.buffer.selected_text == 'two'
        assert make_clipboard_copy('two') in terminal.getvalue()
        live.output.write('streamed answer\n')
        live.paint()
        assert live.buffer.selected_text == 'two'
        live.feed('x')
        assert live.buffer.text == 'one x three'
        live.feed('ctrl-z')
        assert live.buffer.text == 'one two three'
        assert live.buffer.selected_text == 'two'


async def test_inline_mouse_stays_native_then_draft_mouse_works_after_transition() -> None:
    terminal = SurfaceTerminal(width=80, height=24)
    async with editor(output=terminal, inline=True) as (live, _, _):
        live.buffer.replace('draft')
        live.paint()
        live.feed('mouse', '\x1b[<0;3;3M')
        live.feed('mouse', '\x1b[<32;5;3M')
        live.feed('mouse', '\x1b[<0;5;3m')
        assert live.buffer.selection is None
        assert '\x1b[?1002h' not in terminal.getvalue()
        live.output.write('line\n' * 30)
        live.paint()
        assert '\x1b[?1002h' in terminal.getvalue()
        row = next(index + 1 for index, line in enumerate(terminal.lines()) if line.startswith('❯ '))
        for report in (f'\x1b[<0;3;{row}M', f'\x1b[<32;5;{row}M', f'\x1b[<0;5;{row}m'):
            live.feed('mouse', report)
        await anyio.sleep(0)
        assert live.buffer.selected_text == 'dra'


def test_selection_highlight_newline_and_empty_paste() -> None:
    buffer = PromptBuffer(text='abc\ndef', cursor=0)
    buffer.select(1, 5)
    rows = buffer.rows(width=8, limit=4)
    assert '\x1b[7mb\x1b[27m\x1b[7mc\x1b[27m\x1b[7m \x1b[27m' in rows[0]
    assert rows[1].startswith('\x1b[7md\x1b[27m')
    buffer.insert('\x00\x1b', paste=True)
    assert buffer.selected_text == 'bc\nd'
    buffer.clear_selection()
    rows = buffer.rows(width=8, limit=4)
    assert rows[0] == 'abc'
    buffer.select(0, 4)
    buffer.edit('ctrl-k')
    assert buffer.selection is None


async def test_mouse_word_line_reverse_drag_and_chord_preservation() -> None:
    terminal = SurfaceTerminal(width=80, height=24)
    async with editor(output=terminal) as (live, _, _):
        live.buffer.replace('one two three')
        live.paint()
        row = next(index + 1 for index, line in enumerate(terminal.lines()) if line.startswith('❯ '))
        press, release = f'\x1b[<0;8;{row}M', f'\x1b[<0;8;{row}m'
        for _ in range(2):
            live.feed('mouse', press)
            live.feed('mouse', release)
        await anyio.sleep(0)
        assert live.buffer.selected_text == 'two'
        live.feed('mouse', press)
        live.feed('mouse', release)
        await anyio.sleep(0)
        assert live.buffer.selected_text == 'one two three'
        live.feed('escape')
        for report in (f'\x1b[<0;9;{row}M', f'\x1b[<32;7;{row}M', f'\x1b[<0;7;{row}m'):
            live.feed('mouse', report)
        await anyio.sleep(0)
        assert live.buffer.selected_text == 'two'
        live.feed('escape')
        live.chords['ctrl-x ctrl-s'] = lambda: 'chord reached'
        live.feed('ctrl-x')
        live.feed('ctrl-s')
        assert live.notice == 'chord reached'
        assert live.buffer.text == 'one two three'


def test_typing_a_word_over_selection_is_one_undo_step() -> None:
    buffer = PromptBuffer(text='old words', cursor=9)
    buffer.select(0, 3)
    for char in 'replacement':
        buffer.edit(char)
    assert buffer.text == 'replacement words'
    buffer.undo()
    assert buffer.text == 'old words' and buffer.selected_text == 'old'


async def test_transcript_mouse_owns_a_gesture_that_moves_into_the_draft() -> None:
    terminal = SurfaceTerminal(width=80, height=24)
    async with editor(output=terminal) as (live, _, _):
        live.output.write('transcript\n')
        live.buffer.replace('draft')
        live.buffer.select(0, 5)
        live.paint()
        row = next(index + 1 for index, line in enumerate(terminal.lines()) if line.startswith('❯ '))
        live.feed('mouse', '\x1b[<0;1;1M')
        assert live.buffer.selection is None
        live.feed('mouse', f'\x1b[<32;7;{row}M')
        live.feed('mouse', f'\x1b[<0;7;{row}m')
        await anyio.sleep(0)
        assert live.buffer.selection is None
        assert make_clipboard_copy('transcript') in terminal.getvalue()


@pytest.mark.parametrize('key', ['ctrl-shift-a', 'super-a'])
@pytest.mark.parametrize('cursor', [0, 5, 13])
def test_select_all_from_any_line(key: str, cursor: int) -> None:
    buffer = PromptBuffer(text='one\ntwo\nthree', cursor=cursor)
    buffer.edit(key)
    assert buffer.selected_text == 'one\ntwo\nthree'


async def test_triple_click_on_newline_stops_at_that_line() -> None:
    terminal = SurfaceTerminal(width=80, height=24)
    async with editor(output=terminal) as (live, _, _):
        live.buffer.replace('a\nb')
        live.buffer.cursor = 1
        live.paint()
        row = next(index + 1 for index, line in enumerate(terminal.lines()) if line.startswith('❯ '))
        for _ in range(3):
            live.feed('mouse', f'\x1b[<0;4;{row}M')
            live.feed('mouse', f'\x1b[<0;4;{row}m')
        await anyio.sleep(0)
        assert live.buffer.selected_text == 'a\n'
        assert make_clipboard_copy('a\n') in terminal.getvalue()


async def test_mouse_cursor_movement_does_not_accept_a_stale_completion(monkeypatch: pytest.MonkeyPatch) -> None:
    computed = anyio.Event()

    async def compute(self: CompletionWorker, operation: Callable[[], list[Completion]]) -> list[Completion]:
        result = operation()
        computed.set()
        return result

    monkeypatch.setattr(CompletionWorker, 'run', compute)
    terminal = SurfaceTerminal(width=80, height=24)
    async with editor(output=terminal) as (live, _, _):
        live.buffer.replace('/he')
        live.refresh_completions()
        await computed.wait()
        row = next(index + 1 for index, line in enumerate(terminal.lines()) if line.startswith('❯ '))
        live.feed('mouse', f'\x1b[<0;3;{row}M')
        live.feed('mouse', f'\x1b[<0;3;{row}m')
        live.feed('enter')
        assert live.buffer.text == ''
        assert await live.read() == '/he'


def test_selection_highlight_excludes_the_cursor_character() -> None:
    buffer = PromptBuffer(text='one', cursor=0)
    buffer.select(0, 2)
    row = buffer.rows(width=20, limit=1)[0]
    assert row.startswith('\x1b[7mo\x1b[27m\x1b[7mn\x1b[27m')
    assert '\x1b[7me' not in row


@pytest.mark.parametrize(
    ('cursor', 'key', 'selected'),
    [
        (7, 'shift-home', 'two'),
        (7, 'ctrl-shift-home', 'one\ntwo'),
        (0, 'shift-end', 'one'),
        (0, 'ctrl-shift-end', 'one\ntwo'),
    ],
)
def test_shift_line_boundaries_differ_from_draft_boundaries(cursor: int, key: str, selected: str) -> None:
    buffer = PromptBuffer(text='one\ntwo', cursor=cursor)
    buffer.edit(key)
    assert buffer.selected_text == selected


@pytest.mark.parametrize(('key', 'data'), [('pageup', ''), ('pagedown', ''), ('mouse', '\x1b[<68;10;5M')])
async def test_transcript_scrolling_keeps_draft_selection(key: str, data: str) -> None:
    terminal = SurfaceTerminal(width=80, height=24)
    async with editor(output=terminal) as (live, _, _):
        live.output.write('line\n' * 40)
        live.buffer.replace('draft')
        live.buffer.select(1, 4)
        live.paint()
        if key == 'pagedown':
            live.feed('pageup')
            assert live.output.view.anchor is not None
        anchor = live.output.view.anchor
        live.feed(key, data)
        await anyio.sleep(0)
        assert live.output.view.anchor != anchor
        assert live.buffer.selected_text == 'raf'


async def test_draft_click_at_existing_cursor_removes_painted_transcript_selection() -> None:
    terminal = SurfaceTerminal(width=80, height=24)
    async with editor(output=terminal) as (live, _, _):
        live.output.write('copy this line\n')
        live.buffer.replace('draft')
        live.paint()
        for report in ('\x1b[<0;1;1M', '\x1b[<32;9;1M', '\x1b[<0;9;1m'):
            live.feed('mouse', report)
        await anyio.sleep(0)
        assert 'copy this' in highlighted(live.output)
        row = next(index + 1 for index, line in enumerate(terminal.lines()) if line.startswith('❯ '))
        live.feed('mouse', f'\x1b[<0;8;{row}M')
        live.feed('mouse', f'\x1b[<0;8;{row}m')
        await anyio.sleep(0)
        assert live.buffer.cursor == 5
        assert live.buffer.text == 'draft'
        assert 'copy this' not in highlighted(live.output)


async def test_draft_clipboard_write_is_serialized_with_surface_output(monkeypatch: pytest.MonkeyPatch) -> None:
    terminal = SurfaceTerminal(width=80, height=24)
    async with editor(output=terminal) as (live, _, _):
        live.buffer.replace('draft')
        live.buffer.select(1, 4)
        lock = live.output._lock  # pyright: ignore[reportPrivateUsage]
        original_write = terminal.write
        with ThreadPoolExecutor(max_workers=1) as executor:

            def probe_lock() -> bool:
                acquired = lock.acquire(blocking=False)
                if acquired:
                    lock.release()
                return acquired

            assert executor.submit(probe_lock).result(timeout=READINESS_WAIT_TIMEOUT)

            def write(text: str) -> int:
                if text == make_clipboard_copy('raf'):
                    assert not executor.submit(probe_lock).result(timeout=READINESS_WAIT_TIMEOUT)
                return original_write(text)

            monkeypatch.setattr(terminal, 'write', write)
            await anyio.to_thread.run_sync(live.copy_draft_selection)
            assert make_clipboard_copy('raf') in terminal.getvalue()
