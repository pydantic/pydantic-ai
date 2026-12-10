"""Draft editing, undo, history navigation, and wrapped cell layout for the pinned prompt."""

from collections import deque
from contextlib import suppress
from dataclasses import dataclass, field
from typing import Literal

from termflow.ansi.utils import visible_length

from pydantic_ai_pax.ui.prompt.prompt_selection import WORD_BOUNDARIES

UNDO_KEYS = ('ctrl-z', 'super-z')
"""Ctrl+Z on every platform, since the editor's raw mode receives it instead of suspending; Cmd+Z when reported."""
REDO_KEYS = ('ctrl-y', 'ctrl-shift-z', 'super-shift-z')
UNDO_LIMIT = 100
"""Undo steps kept per draft; the oldest is forgotten first."""
_MOVES = ('left', 'right', 'home', 'ctrl-a', 'end', 'ctrl-e', 'alt-b', 'ctrl-left', 'alt-f', 'ctrl-right')


@dataclass(frozen=True, kw_only=True)
class _Snapshot:
    """A draft as one undo or redo step restores it."""

    text: str
    cursor: int
    pastes: tuple[tuple[int, int], ...]
    anchor: int | None


def _steps() -> deque[_Snapshot]:
    return deque(maxlen=UNDO_LIMIT)


@dataclass(kw_only=True)
class PromptBuffer:
    """Draft edits, history, undo, and source offsets for the latest wrapped layout."""

    text: str = ''
    cursor: int = 0
    anchor: int | None = None
    """The fixed end of a draft selection; the cursor is its moving end."""
    history: list[str] = field(default_factory=list[str])
    history_index: int | None = None
    saved_draft: str = ''
    search: str | None = None
    search_original: str = ''
    _pastes: list[tuple[int, int]] = field(default_factory=list[tuple[int, int]], init=False, repr=False)
    _cells: list[list[tuple[int, int]]] = field(default_factory=list[list[tuple[int, int]]], init=False, repr=False)
    _ends: list[int] = field(default_factory=list[int], init=False, repr=False)
    _entries: list[str] = field(default_factory=list[str], init=False, repr=False)
    _undo: deque[_Snapshot] = field(default_factory=_steps, init=False, repr=False)
    _redo: deque[_Snapshot] = field(default_factory=_steps, init=False, repr=False)
    _group: tuple[str, int] | None = field(default=None, init=False, repr=False)
    """The kind of the last change and the cursor after it, while further changes extend its undo step."""

    @property
    def selection(self) -> tuple[int, int] | None:
        """The selected half-open draft range, independent of wrapping or folded paste labels."""
        if self.anchor is None or self.anchor == self.cursor:
            return None
        return min(self.anchor, self.cursor), max(self.anchor, self.cursor)

    @property
    def selected_text(self) -> str:
        """Original text, including the content behind selected paste labels."""
        span = self.selection
        return '' if span is None else self.text[span[0] : span[1]]

    def clear_selection(self) -> bool:
        """Clear the anchor without moving the cursor; report whether text was selected."""
        selected = self.selection is not None
        self.anchor = None
        self._group = None
        return selected

    def select(self, anchor: int, cursor: int) -> None:
        """Set a draft range and end the current undo group."""
        self.anchor = max(0, min(len(self.text), anchor))
        self.cursor = max(0, min(len(self.text), cursor))
        self._group = None

    def replace(self, text: str, *, group: str | None = None) -> None:
        """Set a draft and put its cursor at the end.

        A change is one undo step; consecutive changes in the same `group`, such as a history walk, share one.
        """
        if text != self.text:
            self._checkpoint(group)
        self.text, self.cursor = text, len(text)
        self.anchor = None
        self._pastes.clear()
        self._group = None if group is None else (group, self.cursor)

    def reset(self) -> None:
        """Empty the draft after it was submitted; its edits can no longer be undone."""
        self.replace('')
        self._undo.clear()
        self._redo.clear()
        self._group = None

    def replace_range(self, start: int, end: int, text: str, *, group: str | None = None) -> None:
        """Replace an editing range, revealing overlapping pastes.

        Editing a recalled entry keeps the walk when it protects a nonempty original draft;
        Down past the newest entry restores that draft, and undo can recover the edited entry.
        Otherwise an edit ends the walk, making the edited text the next walk's draft.
        A no-op deletion at either end keeps the walk going. Consecutive
        edits in the same `group` that continue where the last one left the cursor share an
        undo step; any other change is a step of its own.
        """
        if text or start != end:
            if not (self.saved_draft and self.history_index is not None and self.history_index < len(self._entries)):
                self.history_index = None
            self._checkpoint(group)
        self.anchor = None
        shift = len(text) - (end - start)
        self._pastes = [
            (left, right) if right <= start else (left + shift, right + shift)
            for left, right in self._pastes
            if right <= start or left >= end
        ]
        self.text = self.text[:start] + text + self.text[end:]
        self.cursor = start + len(text)
        if text or start != end:
            self._group = None if group is None else (group, self.cursor)

    def _checkpoint(self, group: str | None) -> None:
        """Save the draft before a change, unless the change extends the last one's undo step."""
        if group is None or self._group != (group, self.cursor):
            self._undo.append(self._snapshot())
        self._redo.clear()

    def _snapshot(self) -> _Snapshot:
        return _Snapshot(text=self.text, cursor=self.cursor, pastes=tuple(self._pastes), anchor=self.anchor)

    def undo(self) -> None:
        """Restore the draft before the latest change, keeping the current one for redo."""
        self._step(self._undo, self._redo)

    def redo(self) -> None:
        """Reapply the change the latest undo reverted, until a new change discards it."""
        self._step(self._redo, self._undo)

    def _step(self, source: deque[_Snapshot], target: deque[_Snapshot]) -> None:
        # Even an undo with nothing to restore ends the current step, so the next change saves the draft.
        self._group = None
        # A history walk that came back to the draft leaves a step with nothing to change.
        while source and source[-1].text == self.text:
            source.pop()
        if not source:
            return
        target.append(self._snapshot())
        snapshot = source.pop()
        self.text, self.cursor, self._pastes = snapshot.text, snapshot.cursor, list(snapshot.pastes)
        self.anchor = snapshot.anchor
        # Restored text is an edit: it ends a recall walk, and the next change starts its own step.
        self.history_index = None

    def insert(self, text: str, *, paste: bool = False) -> None:
        """Insert literal text; terminal control bytes do not become escape output.

        Typed characters share an undo step per word, so undo removes the last word typed.
        Newlines, pastes, and inserted strings are steps of their own.
        """
        text = text.replace('\r\n', '\n').replace('\r', '\n')
        text = ''.join(char for char in text if char.isprintable() or char in ('\n', '\t'))
        if not text:
            return
        start, end = self.selection or (self.cursor, self.cursor)
        typed = not paste and len(text) == 1 and text != '\n'
        if typed and not text.isspace() and self.text[:start][-1:].isspace():
            self._group = None
        self.replace_range(start, end, text, group='type' if typed else None)
        if paste and (len(text.splitlines()) >= 5 or len(text) >= 1000):
            self._pastes.append((start, self.cursor))
            self._pastes.sort()

    @property
    def recall_offset(self) -> int | None:
        """Steps back from the draft during a recall walk: 0 is the draft, -1 the newest entry."""
        return None if self.history_index is None else self.history_index - len(self._entries)

    def recall(self, *, backwards: bool, queued: tuple[str, ...] = (), recorded: tuple[str, ...] = ()) -> None:
        """Walk chronological history, preserving the draft beyond its newest entry.

        `queued` prompts are newer than any history, so a walk that starts here visits them
        between the draft and history. `recorded` holds the raw history copies made when they
        were queued; the newest match of each is skipped, so older identical history stays.
        """
        if self.history_index is None:
            self.saved_draft = self.text
            newest_first = self.history[::-1]
            for text in recorded:
                with suppress(ValueError):
                    newest_first.remove(text)
            self._entries = newest_first[::-1] + list(queued)
            self.history_index = len(self._entries)
        self.history_index = min(len(self._entries), max(0, self.history_index + (-1 if backwards else 1)))
        self.replace(
            self.saved_draft if self.history_index == len(self._entries) else self._entries[self.history_index],
            group='recall',
        )

    def vertical(
        self, *, backwards: bool, selecting: bool = False, queued: tuple[str, ...] = (), recorded: tuple[str, ...] = ()
    ) -> None:
        """Move within multiline text before falling back to history recall."""
        if selecting:
            self._group = None
            if self.anchor is None:
                self.anchor = self.cursor
        else:
            self.anchor = None
        lines = self.text.split('\n')
        before = self.text[: self.cursor]
        row, column = before.count('\n'), len(before.rsplit('\n', 1)[-1])
        target = row + (-1 if backwards else 1)
        if len(lines) > 1 and 0 <= target < len(lines):
            self._group = None
            self.cursor = sum(len(line) + 1 for line in lines[:target]) + min(column, len(lines[target]))
        elif selecting:
            self.cursor = 0 if backwards else len(self.text)
        else:
            self.recall(backwards=backwards, queued=queued, recorded=recorded)

    def search_key(self, key: str) -> None:
        """Search backwards without submitting the selected history entry."""
        assert self.search is not None
        if key in ('enter', 'escape'):
            self.search = None
            return
        if key == 'ctrl-g':
            self.replace(self.search_original, group='search')
            self.search = None
            return
        if key == 'backspace':
            self.search = self.search[:-1]
        elif len(key) == 1 and key.isprintable():
            self.search += key
        matches = [entry for entry in reversed(self.history) if self.search in entry]
        if matches:
            index = (matches.index(self.text) + 1) % len(matches) if key == 'ctrl-r' and self.text in matches else 0
            self.replace(matches[index], group='search')
            self.history_index = None

    def edit(self, key: str) -> bool:
        """Apply an editing key; return false when the owner should handle it."""
        if self.search is not None:
            self.search_key(key)
            return True
        before = self.text[: self.cursor]
        if self._select_key(key):
            return True
        if key in ('backspace', 'delete') and self.selection is not None:
            self.replace_range(*self.selection, '')
        elif key == 'ctrl-r':
            # Each search is its own undo step, even when it picks the same entry as the last.
            self._group = None
            self.anchor = None
            self.search_original, self.search = self.text, ''
        elif key in (*_MOVES, 'ctrl-home', 'ctrl-end'):
            self._navigate(key)
        elif key in UNDO_KEYS:
            self.undo()
        elif key in REDO_KEYS:
            self.redo()
        elif key == 'backspace':
            self.replace_range(len(before[:-1]), self.cursor, '', group='backspace')
        elif key == 'delete':
            self.replace_range(self.cursor, min(len(self.text), self.cursor + 1), '', group='delete')
        elif key in ('ctrl-u', 'ctrl-k', 'ctrl-w', 'alt-backspace'):
            self._kill(key)
        elif key in ('up', 'down'):
            self.vertical(backwards=key == 'up')
        elif len(key) == 1 and key.isprintable():
            self.insert(key)
        else:
            return False
        return True

    def _navigate(self, key: str) -> None:
        """Unshifted arrows collapse a selection; other movement starts from its cursor."""
        span = self.selection
        self.anchor = None
        if span is not None and key in ('left', 'right'):
            self.cursor = span[key == 'right']
            self._group = None
        else:
            self._move(key)

    def _select_key(self, key: str) -> bool:
        """Selection movement is an editing action, separate from ordinary navigation."""
        move = key.replace('shift-', '')
        if key in ('ctrl-shift-a', 'super-a'):
            self.select(0, len(self.text))
        elif 'shift-' in key and move in (*_MOVES, 'ctrl-home', 'ctrl-end'):
            if self.anchor is None:
                self.anchor = self.cursor
            self._move(move)
        elif key in ('shift-up', 'shift-down'):
            self.vertical(backwards=key == 'shift-up', selecting=True)
        else:
            return False
        return True

    def _move(self, key: str) -> None:
        """Move the cursor; the next change starts a new undo step, even back where the last one ended."""
        self._group = None
        before, after = self.text[: self.cursor], self.text[self.cursor :]
        if key in ('ctrl-home', 'ctrl-end'):
            self.cursor = 0 if key == 'ctrl-home' else len(self.text)
        elif key in ('left', 'right'):
            self.cursor = max(0, min(len(self.text), self.cursor + (-1 if key == 'left' else 1)))
        elif key in ('home', 'ctrl-a'):
            self.cursor = before.rfind('\n') + 1
        elif key in ('end', 'ctrl-e'):
            self.cursor += after.find('\n') if '\n' in after else len(after)
        elif key in ('alt-b', 'ctrl-left'):
            self.cursor = len(before.rstrip().rsplit(' ', 1)[0]) + 1 if ' ' in before.rstrip() else 0
        else:
            self.cursor += len(after) - len(after.lstrip())
            tail = self.text[self.cursor :]
            self.cursor += tail.find(' ') if ' ' in tail else len(tail)

    def _kill(self, key: str) -> None:
        """Delete everything before the cursor (`ctrl-u`), after it (`ctrl-k`), or the word before it."""
        if key == 'ctrl-k':
            self.replace_range(self.cursor, len(self.text), '')
            return
        start = 0
        if key in ('ctrl-w', 'alt-backspace'):
            stripped = self.text[: self.cursor].rstrip()
            words = stripped.rsplit(maxsplit=1)
            start = len(stripped) - len(words[-1]) if words else 0
        self.replace_range(start, self.cursor, '')

    def display(self) -> tuple[str, int]:
        """Fold pasted ranges unless the cursor has entered them to edit."""
        self._pastes = [(start, end) for start, end in self._pastes if not start < self.cursor < end]
        parts: list[str] = []
        previous, cursor = 0, self.cursor
        for start, end in self._pastes:
            label = _paste_label(self.text[start:end])
            parts.extend((self.text[previous:start], label))
            previous = end
            if self.cursor >= end:
                cursor += len(label) - (end - start)
        parts.append(self.text[previous:])
        return ''.join(parts), cursor

    def rows(self, *, width: int, limit: int) -> list[str]:
        """Wrap into terminal cells at word boundaries and keep the cursor and selection in view."""
        text, cursor = self.display()
        positions = self._display_positions()
        selection = self.selection
        layout = _DraftLayout(width=max(1, width), show_cursor=selection is None)
        for index, char in enumerate(text + ' '):
            if index == len(text) and index != cursor:
                break
            span = positions[index]
            selected = selection is not None and span[0] < selection[1] and span[1] > selection[0]
            layout.append(char, span=span, is_cursor=index == cursor, selected=selected)
        start = max(0, layout.cursor_pos[0] - limit + 1)
        self._cells = layout.cells[start : start + limit]
        self._ends = layout.ends[start : start + limit]
        return layout.rows[start : start + limit]

    def _display_positions(self) -> list[tuple[int, int]]:
        """Map each displayed codepoint to its source range after the folding pass."""
        positions: list[tuple[int, int]] = []
        previous = 0
        for start, end in self._pastes:
            positions.extend((index, index + 1) for index in range(previous, start))
            positions.extend([(start, end)] * len(_paste_label(self.text[start:end])))
            previous = end
        positions.extend((index, index + 1) for index in range(previous, len(self.text)))
        positions.append((len(self.text), len(self.text)))
        return positions

    def cell_span(
        self, row: int, column: int, *, unit: Literal['character', 'word', 'line'] = 'character'
    ) -> tuple[int, int]:
        """Map a painted draft cell to its original character, word, or logical line.

        Tabs, wide characters and paste labels map every cell to the complete source range.
        Use the layout from the latest `rows` call. Blank space after a row maps to its end;
        drags outside the viewport clamp to its edges.
        """
        if not self._cells:
            return self.cursor, self.cursor
        row = max(0, min(len(self._cells) - 1, row))
        cells = self._cells[row]
        start, end = cells[max(0, column)] if cells and column < len(cells) else (self._ends[row], self._ends[row])
        if unit == 'line':
            start = self.text.rfind('\n', 0, start) + 1
            newline = self.text.find('\n', max(start, end - 1))
            end = len(self.text) if newline < 0 else newline + 1
        elif (
            unit == 'word'
            and start < len(self.text)
            and (start, end) not in self._pastes
            and not self.text[start].isspace()
            and self.text[start] not in WORD_BOUNDARIES
        ):
            while start > 0 and not self.text[start - 1].isspace() and self.text[start - 1] not in WORD_BOUNDARIES:
                start -= 1
            while end < len(self.text) and not self.text[end].isspace() and self.text[end] not in WORD_BOUNDARIES:
                end += 1
        return start, end


@dataclass(kw_only=True)
class _DraftLayout:
    """Parallel painted rows and source ranges for each terminal cell."""

    width: int
    show_cursor: bool
    rows: list[str] = field(default_factory=lambda: [''])
    cells: list[list[tuple[int, int]]] = field(default_factory=lambda: [[]])
    ends: list[int] = field(default_factory=lambda: [0])
    count: int = 0
    break_at: tuple[int, int] | None = None
    cursor_pos: tuple[int, int] = (0, 0)

    def append(self, char: str, *, span: tuple[int, int], is_cursor: bool, selected: bool) -> None:
        display = _painted(char, is_cursor=is_cursor or selected)
        size = visible_length(display)
        if self.count + size > self.width:
            self.wrap(char, size=size, start=span[0])
        if is_cursor:
            self.cursor_pos = len(self.rows) - 1, len(self.rows[-1])
        if selected or (is_cursor and self.show_cursor):
            display = f'\x1b[7m{display}\x1b[27m'
        self.rows[-1] += display
        self.cells[-1].extend([span] * size)
        if size == 0 and char != '\n':
            self.combine(span)
        self.ends[-1] = span[0] if char == '\n' else span[1]
        self.count += size
        if char in (' ', '\t'):
            self.break_at = len(self.rows[-1]), self.count
        if char == '\n':
            self.rows.append('')
            self.cells.append([])
            self.ends.append(span[1])
            self.count, self.break_at = 0, None

    def combine(self, span: tuple[int, int]) -> None:
        """A combining mark belongs to the preceding character, including its wide tail."""
        if not self.cells[-1]:
            return
        base = self.cells[-1][-1][0]
        for column in range(len(self.cells[-1]) - 1, -1, -1):
            if self.cells[-1][column][0] != base:
                break
            self.cells[-1][column] = base, span[1]

    def wrap(self, char: str, *, size: int, start: int) -> None:
        """Move a word whole when it fits, keeping cells and the cursor beside their painted text."""
        count = 0
        if (
            char not in (' ', '\t', '\n')
            and self.break_at is not None
            and self.count - self.break_at[1] + size <= self.width
        ):
            cut, before = self.break_at
            self.rows.append(self.rows[-1][cut:])
            self.rows[-2] = self.rows[-2][:cut]
            row, offset = self.cursor_pos
            if row == len(self.rows) - 2 and offset >= cut:
                self.cursor_pos = row + 1, offset - cut
            count = self.count - before
        else:
            self.rows.append('')
        cut = len(self.cells[-1]) - count
        moved = self.cells[-1][cut:]
        del self.cells[-1][cut:]
        self.cells.append(moved)
        last = self.ends[-1]
        self.ends[-1] = moved[0][0] if moved else start
        self.ends.append(last)
        self.count, self.break_at = count, None


def _painted(char: str, *, is_cursor: bool) -> str:
    """What a character paints as: a tab as four spaces, a newline as a blank under the cursor and nothing elsewhere."""
    if char == '\n':
        return ' ' if is_cursor else ''
    return '    ' if char == '\t' else char if char.isprintable() else '?'


def _paste_label(text: str) -> str:
    return f'[paste {max(1, len(text.splitlines()))} lines]'
