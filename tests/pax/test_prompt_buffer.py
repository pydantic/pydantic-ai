"""Pure editing state, independent of terminal timing or ownership."""

import pytest
from termflow.ansi.utils import visible_length

from pydantic_ai_pax.ui.prompt.prompt_buffer import UNDO_LIMIT, PromptBuffer


@pytest.mark.parametrize(
    ('keys', 'expected', 'cursor'),
    [
        (['left', 'left', 'backspace'], 'one wo', 4),
        (['ctrl-a', 'delete'], 'ne two', 0),
        (['home', 'right', 'end'], 'one two', 7),
        (['ctrl-w'], 'one ', 4),
        (['ctrl-u'], '', 0),
        (['alt-b', 'ctrl-k'], 'one ', 4),
        (['ctrl-a', 'alt-f'], 'one two', 3),
        (['ctrl-a', 'ctrl-right', 'ctrl-right'], 'one two', 7),
        (['ctrl-left', 'ctrl-left'], 'one two', 0),
        (['ctrl-e', '!'], 'one two!', 8),
    ],
)
def test_editing(keys: list[str], expected: str, cursor: int) -> None:
    buffer = PromptBuffer()
    buffer.replace('one two')
    for key in keys:
        assert buffer.edit(key)
    assert buffer.text == expected
    assert buffer.cursor == cursor
    assert not buffer.edit('unknown-key')


def test_empty_edges_and_single_word_deletion() -> None:
    buffer = PromptBuffer()
    for key in ('backspace', 'delete', 'left', 'right', 'home', 'end', 'ctrl-k', 'alt-f'):
        assert buffer.edit(key)
    assert buffer.text == '' and buffer.cursor == 0
    buffer.replace('word')
    buffer.edit('ctrl-w')
    assert buffer.text == ''


@pytest.mark.parametrize('key', ['ctrl-w', 'alt-backspace'])
@pytest.mark.parametrize(
    ('text', 'cursor', 'expected', 'expected_cursor'),
    [
        ('one two', 7, 'one ', 4),
        ('one two   ', 10, 'one ', 4),
        ('one two three', 7, 'one  three', 4),
        ('one two', 6, 'one o', 4),
        ('word', 4, '', 0),
        ('', 0, '', 0),
        ('one two', 0, 'one two', 0),
        ('   ', 3, '', 0),
        ('hello 世界', 8, 'hello ', 6),
        ('one\ntwo', 7, 'one\n', 4),
        ('one\ttwo', 7, 'one\t', 4),
        ('one\u2003two', 7, 'one\u2003', 4),
        ('one\n\t two \t\n', 12, 'one\n\t ', 6),
        ('one\ntwo three', 7, 'one\n three', 4),
        ('one\ntwo', 6, 'one\no', 4),
        ('\n\t', 2, '', 0),
    ],
)
def test_delete_previous_word(key: str, text: str, cursor: int, expected: str, expected_cursor: int) -> None:
    buffer = PromptBuffer(text=text, cursor=cursor)
    assert buffer.edit(key)
    assert buffer.text == expected
    assert buffer.cursor == expected_cursor


def test_multiline_navigation_and_history_restore_draft() -> None:
    buffer = PromptBuffer(history=['first', 'second'])
    buffer.replace('one\ntwo')
    buffer.edit('up')
    assert buffer.cursor == 3
    buffer.edit('down')
    assert buffer.cursor == 7
    buffer.edit('home')
    assert buffer.cursor == 4
    buffer.edit('ctrl-a')
    buffer.edit('up')
    buffer.edit('up')
    assert buffer.text == 'second'
    buffer.edit('up')
    assert buffer.text == 'first'
    buffer.edit('down')
    buffer.edit('down')
    assert buffer.text == 'one\ntwo'


def test_reverse_search_accept_cancel_backspace_and_repeat() -> None:
    buffer = PromptBuffer(history=['alpha', 'beta', 'alphabet'])
    buffer.replace('draft')
    buffer.edit('ctrl-r')
    for key in 'alph':
        buffer.edit(key)
    assert buffer.text == 'alphabet'
    buffer.edit('ctrl-r')
    assert buffer.text == 'alpha'
    buffer.edit('backspace')
    buffer.edit('enter')
    assert buffer.search is None and buffer.text == 'alphabet'
    buffer.edit('ctrl-r')
    buffer.edit('Z')
    buffer.edit('ctrl-g')
    assert buffer.text == 'alphabet'
    buffer.edit('ctrl-r')
    buffer.edit('escape')
    assert buffer.search is None


def test_unicode_wrapping_and_nonblinking_cursor() -> None:
    buffer = PromptBuffer()
    buffer.insert('界界\r\nhello\x1b\tworld')
    assert '\r' not in buffer.text and '\x1b' not in buffer.text
    rows = buffer.rows(width=8, limit=2)
    assert len(rows) == 2
    assert all(visible_length(row) <= 8 for row in rows)
    assert any('\x1b[7m' in row for row in rows)
    buffer.replace('abcd\nef')
    assert len(buffer.rows(width=4, limit=5)) == 2
    buffer.cursor = 4
    assert any('\x1b[7m' in row for row in buffer.rows(width=4, limit=5))
    buffer.cursor = 0
    assert len(buffer.rows(width=4, limit=5)) == 2


def test_empty_history_and_line_end_movement() -> None:
    buffer = PromptBuffer()
    buffer.recall(backwards=True)
    assert buffer.text == ''
    buffer.replace('a\nb')
    buffer.cursor = 0
    buffer.edit('end')
    assert buffer.cursor == 1
    buffer.replace('    word')
    buffer.cursor = 0
    buffer.edit('alt-f')
    assert buffer.cursor == len(buffer.text)


def test_rows_wrap_at_word_boundaries_with_character_fallback() -> None:
    """A word that does not fit moves whole to the next row; only overlong words split."""
    text = 'Best pick for persistence layer in a multi-agent app'
    rows = PromptBuffer(text=text, cursor=len(text)).rows(width=40, limit=8)
    assert rows == ['Best pick for persistence layer in a ', 'multi-agent app\x1b[7m \x1b[27m']

    overlong = PromptBuffer(text='x' * 45, cursor=45)
    assert overlong.rows(width=40, limit=8) == ['x' * 40, 'x' * 5 + '\x1b[7m \x1b[27m']

    moved = PromptBuffer(text=text, cursor=text.index('multi'))
    assert moved.rows(width=40, limit=8)[1] == '\x1b[7mm\x1b[27multi-agent app'

    # A tab is four cells: the word it would push along doesn't fit with it, so only the tab moves.
    tabbed = PromptBuffer(text='a abcdefg\t', cursor=10).rows(width=10, limit=4)
    assert tabbed == ['a abcdefg', '    \x1b[7m \x1b[27m']
    assert all(visible_length(row) <= 10 for row in tabbed)

    # A word that fits keeps its row when the space or the cursor's blank after it overflows.
    assert PromptBuffer(text='one two three', cursor=13).rows(width=7, limit=4) == [
        'one two',
        ' three\x1b[7m \x1b[27m',
    ]
    assert PromptBuffer(text='one two', cursor=7).rows(width=7, limit=4) == ['one two', '\x1b[7m \x1b[27m']


@pytest.mark.parametrize('key', ['backspace', 'ctrl-w', 'x'])
def test_any_edit_to_recalled_history_becomes_the_restored_draft(key: str) -> None:
    buffer = PromptBuffer(history=['older', 'recalled word'])
    buffer.edit('up')
    buffer.edit(key)
    edited = buffer.text
    assert edited != 'recalled word'
    buffer.edit('up')
    assert buffer.text == 'recalled word'
    buffer.edit('down')
    assert buffer.text == edited


@pytest.mark.parametrize(
    ('keys', 'edited'),
    [
        (['x'], 'recalled wordx'),
        (['backspace'], 'recalled wor'),
        (['ctrl-w'], 'recalled '),
        (['ctrl-u'], ''),
    ],
)
def test_editing_recalled_history_preserves_a_nonempty_draft(keys: list[str], edited: str) -> None:
    buffer = PromptBuffer(history=['older', 'recalled word'])
    buffer.insert('draft')
    buffer.edit('up')
    for key in keys:
        buffer.edit(key)
    assert buffer.text == edited
    buffer.edit('down')
    assert buffer.text == 'draft'
    buffer.undo()
    assert buffer.text == edited and buffer.history_index is None
    buffer.redo()
    assert buffer.text == 'draft' and buffer.history_index is None


def test_edits_remain_undoable_across_multiple_recalled_entries() -> None:
    buffer = PromptBuffer(history=['first', 'second', 'third'])
    buffer.insert('draft')
    for key in ('up', 'x', 'up', 'y', 'up', 'down', 'down', 'down'):
        buffer.edit(key)
    assert buffer.text == 'draft'
    buffer.undo()
    assert buffer.text == 'secondy'
    buffer.undo()
    assert buffer.text == 'second'
    buffer.undo()
    assert buffer.text == 'thirdx'
    buffer.redo()
    assert buffer.text == 'second'
    buffer.redo()
    assert buffer.text == 'secondy'
    buffer.redo()
    assert buffer.text == 'draft'
    assert buffer.history == ['first', 'second', 'third']


def test_editing_the_restored_draft_starts_a_fresh_walk() -> None:
    buffer = PromptBuffer(history=['history'])
    buffer.insert('draft')
    for key in ('up', 'x', 'down', '!'):
        buffer.edit(key)
    assert buffer.text == 'draft!'
    assert buffer.history_index is None
    for key in ('up', 'backspace', 'down'):
        buffer.edit(key)
    assert buffer.text == 'draft!'


@pytest.mark.parametrize('draft', ['', 'draft'])
@pytest.mark.parametrize('keys', [('delete',), ('ctrl-k',), ('home', 'backspace'), ('home', 'ctrl-u')])
def test_noop_deletions_keep_the_recall_walk(draft: str, keys: tuple[str, ...]) -> None:
    buffer = PromptBuffer(history=['history'])
    buffer.insert(draft)
    buffer.edit('up')
    for key in keys:
        buffer.edit(key)
    assert buffer.recall_offset == -1
    buffer.edit('down')
    assert buffer.text == draft


def test_undo_ends_an_edited_walk_and_fresh_walks_ignore_saved_drafts() -> None:
    buffer = PromptBuffer(history=['history'])
    buffer.insert('draft')
    for key in ('up', 'x', 'ctrl-z'):
        buffer.edit(key)
    assert buffer.text == 'history' and buffer.history_index is None
    buffer.edit('ctrl-u')
    for key in ('up', 'x', 'up', 'down'):
        buffer.edit(key)
    assert buffer.text == 'historyx'
    assert buffer.saved_draft == 'historyx'


def test_history_control_bytes_are_not_terminal_instructions() -> None:
    buffer = PromptBuffer()
    buffer.replace('bad\x1b[2J')
    rows = buffer.rows(width=40, limit=3)
    assert not any('\x1b[2J' in row for row in rows)
    assert 'bad?[2J' in rows[0]


def typed(buffer: PromptBuffer, text: str) -> None:
    for key in text:
        assert buffer.edit(key)


@pytest.mark.parametrize(
    ('keys', 'edited'),
    [
        (['backspace'], 'one tw'),
        (['ctrl-a', 'delete'], 'ne two'),
        (['ctrl-w'], 'one '),
        (['alt-backspace'], 'one '),
        (['ctrl-u'], ''),
        (['alt-b', 'ctrl-k'], 'one '),
    ],
)
@pytest.mark.parametrize(
    ('undo', 'redo'), [('ctrl-z', 'ctrl-y'), ('super-z', 'super-shift-z'), ('ctrl-z', 'ctrl-shift-z')]
)
def test_undo_restores_deleted_text_and_redo_deletes_it_again(
    keys: list[str], edited: str, undo: str, redo: str
) -> None:
    buffer = PromptBuffer()
    typed(buffer, 'one two')
    for key in keys:
        buffer.edit(key)
    assert buffer.text == edited
    cursor = buffer.cursor
    before = {'ctrl-k': 4, 'delete': 0}.get(keys[-1], 7)
    assert buffer.edit(undo)
    assert (buffer.text, buffer.cursor) == ('one two', before)
    assert buffer.edit(redo)
    assert (buffer.text, buffer.cursor) == (edited, cursor)


def test_shell_prefix_skip_and_floor_preserve_buffer_and_folded_paste() -> None:
    buffer = PromptBuffer()
    buffer.insert('!line1\nline2\nline3\nline4\nline5', paste=True)
    displayed, cursor = buffer.display(skip=1)
    assert displayed == '[paste 5 lines]'
    assert cursor == len('[paste 5 lines]')
    assert buffer.text.startswith('!line1')

    buffer.replace('!git status')
    buffer.edit('home', floor=1)
    assert buffer.cursor == 1
    buffer.edit('left', floor=1)
    assert buffer.cursor == 1
    buffer.edit('end', floor=1)
    buffer.edit('alt-b', floor=1)
    assert buffer.cursor == 5
    buffer.edit('alt-b', floor=1)
    assert buffer.cursor == 1
    buffer.edit('end', floor=1)
    buffer.edit('ctrl-w', floor=1)
    assert buffer.text == '!git '
    buffer.edit('ctrl-w', floor=1)
    assert buffer.text == '!'
    buffer.edit('backspace', floor=1)
    assert buffer.text == ''
    # Cursor already before floor stays clamped to 0.
    buffer.replace('!ls')
    buffer.cursor = 0
    buffer.edit('left', floor=1)
    assert buffer.cursor == 0
    buffer.edit('ctrl-u', floor=1)
    assert (buffer.text, buffer.cursor) == ('!ls', 0)


def test_undo_steps_group_words_and_runs_of_deletion() -> None:
    buffer = PromptBuffer()
    typed(buffer, 'hello world')
    for key in ('backspace', 'backspace', 'backspace', 'ctrl-w'):
        buffer.edit(key)
    assert buffer.text == 'hello '
    undone: list[str] = []
    for _ in range(5):
        buffer.undo()
        undone.append(buffer.text)
    assert undone == ['hello wo', 'hello world', 'hello ', '', '']
    redone: list[str] = []
    for _ in range(5):
        buffer.redo()
        redone.append(buffer.text)
    assert redone == ['hello ', 'hello world', 'hello wo', 'hello ', 'hello ']


def test_moving_the_cursor_or_switching_direction_starts_a_new_step() -> None:
    buffer = PromptBuffer()
    typed(buffer, 'abc')
    buffer.edit('left')
    typed(buffer, 'X')
    buffer.edit('backspace')
    buffer.edit('delete')
    assert buffer.text == 'ab'
    steps: list[str] = []
    while buffer.text:
        buffer.undo()
        steps.append(buffer.text)
    assert steps == ['abc', 'abXc', 'abc', '']
    typed(buffer, 'new')
    buffer.redo()
    assert buffer.text == 'new', 'a new change discards the redo steps'


def test_undo_with_nothing_to_undo_or_redo_is_a_no_op() -> None:
    buffer = PromptBuffer(text='kept', cursor=2)
    for key in ('ctrl-z', 'super-z', 'ctrl-y', 'super-shift-z', 'ctrl-shift-z'):
        assert buffer.edit(key)
        assert (buffer.text, buffer.cursor) == ('kept', 2)
    buffer.edit('backspace')
    buffer.edit('left')
    buffer.edit('backspace')
    assert (buffer.text, buffer.cursor) == ('kpt', 0)
    buffer.undo()
    assert (buffer.text, buffer.cursor) == ('kept', 2)
    buffer.undo()
    assert (buffer.text, buffer.cursor) == ('kept', 2), 'the text it started with is the oldest step'


def test_undo_restores_a_folded_paste_and_inserted_strings_are_steps() -> None:
    buffer = PromptBuffer()
    pasted = '\n'.join(f'line {index}' for index in range(5))
    buffer.insert('before ')
    buffer.insert(pasted, paste=True)
    buffer.edit('ctrl-u')
    assert buffer.text == ''
    buffer.undo()
    assert buffer.display() == ('before [paste 5 lines]', 22)
    buffer.undo()
    assert buffer.text == 'before '
    buffer.redo()
    assert buffer.display()[0] == 'before [paste 5 lines]'


def test_undo_keeps_only_the_newest_steps() -> None:
    buffer = PromptBuffer()
    for index in range(UNDO_LIMIT + 20):
        buffer.insert(f'<{index}>')
    while True:
        text = buffer.text
        buffer.undo()
        if buffer.text == text:
            break
    assert buffer.text == ''.join(f'<{index}>' for index in range(20))


def test_history_walks_and_searches_are_single_steps_that_end_on_undo() -> None:
    buffer = PromptBuffer(history=['first', 'second', 'third'])
    typed(buffer, 'draft')
    for key in ('up', 'up', 'up'):
        buffer.edit(key)
    assert buffer.text == 'first'
    buffer.undo()
    assert buffer.text == 'draft' and buffer.history_index is None
    buffer.edit('up')
    buffer.edit('down')
    assert buffer.text == 'draft'
    buffer.undo()
    assert buffer.text == '', 'returning to the draft leaves no step to undo'
    buffer.redo()
    buffer.edit('ctrl-r')
    typed(buffer, 'sec')
    buffer.edit('enter')
    assert buffer.text == 'second'
    buffer.undo()
    assert buffer.text == 'draft'


def test_reset_forgets_the_submitted_draft() -> None:
    buffer = PromptBuffer()
    typed(buffer, 'sent')
    buffer.edit('backspace')
    buffer.reset()
    for key in ('ctrl-z', 'ctrl-y'):
        buffer.edit(key)
        assert buffer.text == ''


def test_moving_away_and_back_still_ends_the_typing_step() -> None:
    buffer = PromptBuffer()
    typed(buffer, 'abc')
    buffer.edit('left')
    buffer.edit('right')
    typed(buffer, 'X')
    buffer.undo()
    assert buffer.text == 'abc'
    buffer.replace('one\ntwo')
    buffer.edit('backspace')
    buffer.edit('up')
    buffer.edit('down')
    buffer.edit('backspace')
    buffer.undo()
    assert buffer.text == 'one\ntw', 'moving between lines also ends the step'


def test_each_reverse_search_is_its_own_step() -> None:
    buffer = PromptBuffer(history=['alpha', 'beta'])
    for query in ('alp', 'bet'):
        buffer.edit('ctrl-r')
        typed(buffer, query)
        buffer.edit('enter')
    assert buffer.text == 'beta'
    buffer.undo()
    assert buffer.text == 'alpha'
    buffer.undo()
    assert buffer.text == ''


def test_a_history_walk_after_an_empty_undo_can_still_be_undone() -> None:
    buffer = PromptBuffer(text='kept', cursor=4, history=['older'])
    buffer.edit('up')
    buffer.edit('down')
    assert buffer.text == 'kept'
    buffer.undo()
    assert buffer.text == 'kept'
    buffer.edit('up')
    assert buffer.text == 'older'
    buffer.undo()
    assert buffer.text == 'kept'


def test_rows_keep_unpainted_end_and_cursor_newline_structure() -> None:
    """The trailing blank only paints under the cursor, and a newline under it still ends its row."""
    away = PromptBuffer(text='one abcdef', cursor=0)
    assert away.rows(width=10, limit=1) == ['\x1b[7mo\x1b[27mne abcdef']

    on_newline = PromptBuffer(text='ab\ncd', cursor=2)
    assert on_newline.rows(width=10, limit=4) == ['ab\x1b[7m \x1b[27m', 'cd']


@pytest.mark.parametrize(('key', 'start', 'cursor'), [('alt-b', 7, 4), ('alt-f', 0, 3)])
def test_word_moves_stop_at_newlines(key: str, start: int, cursor: int) -> None:
    buffer = PromptBuffer()
    buffer.replace('one\ntwo')
    buffer.cursor = start
    buffer.edit(key)
    assert buffer.cursor == cursor


@pytest.mark.parametrize(('text', 'width', 'painted'), [('\u754c', 1, '\u754c'), ('\t', 2, '    ')])
def test_rows_put_a_char_wider_than_the_row_on_the_first_row(text: str, width: int, painted: str) -> None:
    buffer = PromptBuffer()
    buffer.replace(text)
    assert buffer.rows(width=width, limit=5)[0] == painted


def test_cursor_on_a_combining_mark_is_visible() -> None:
    buffer = PromptBuffer()
    buffer.replace('e\u0301')
    buffer.edit('left')
    (row,) = buffer.rows(width=10, limit=1)
    assert visible_length(row.split('\x1b[7m', 1)[1].split('\x1b[27m', 1)[0]) == 1


def test_reset_ends_a_recall_walk() -> None:
    buffer = PromptBuffer(history=['earlier'])
    buffer.recall(backwards=True)
    buffer.reset()
    assert buffer.history_index is None
