"""Cutting a line longer than `FileSystem.max_line_chars` down to a window, with a note saying what was cut."""

from __future__ import annotations

from collections.abc import Callable

MAX_LINE_CHARS = 2000
"""Default for `FileSystem.max_line_chars`."""

_CUT = '…'
"""Marks the side of a line where characters were cut."""


def cut_read_line(line: str, number: int, max_chars: int, hint: str) -> str:
    """`line`, cut to its first `max_chars` characters when it is longer, with a note naming its length.

    The line ending is kept. `hint` ends the note, saying how to see the rest.
    """
    text = line.rstrip('\r\n')
    if len(text) <= max_chars:
        return line
    ending = line[len(text) :]
    return f'{text[:max_chars]}{_CUT} [line {number} is {len(text):,} chars; first {max_chars:,} shown{hint}]{ending}'


def cut_match_line(text: str, number: int, max_chars: int, focus: int | None, *, longer: bool = False) -> str:
    """`text`, longer than `max_chars`, cut to that many characters centred on `focus`, the offset of its match.

    Without a `focus`, such as for a context line, the line is cut from its start. A `focus` past the end of `text`
    means the match is in a part of the line that never reached the host. `longer` says the line was already cut
    before it got here, so its full length is unknown.
    """
    length = f'over {len(text):,}' if longer else f'{len(text):,}'
    if focus is None:
        return f'{text[:max_chars]}{_CUT} [line {number} is {length} chars; first {max_chars:,} shown]'
    shown = f'{max_chars:,} shown around the match'
    if focus > len(text):
        shown = f'last {max_chars:,} shown; the match is past char {len(text):,}'
    start = min(max(focus - max_chars // 2, 0), len(text) - max_chars)
    end = start + max_chars
    window = f'{_CUT if start else ""}{text[start:end]}{_CUT if end < len(text) else ""}'
    return f'{window} [line {number} is {length} chars; {shown}]'


def match_start(line: str, search: Callable[[str], bool]) -> int:
    """Where the first match of `search` in `line` starts, found with `search`, which only says whether there is one.

    The match ends where the shortest prefix of `line` that `search` matches ends, and starts where the shortest
    end of that prefix it still matches starts. `search` runs in linear time, so this takes O(n log n) for a line
    of n characters. A line it doesn't match gives 0.
    """
    low, high = 0, len(line)
    while low < high:
        middle = (low + high) // 2
        if search(line[:middle]):
            high = middle
        else:
            low = middle + 1
    end, low = low, 0
    while low < high:
        middle = (low + high + 1) // 2
        if search(line[middle:end]):
            low = middle
        else:
            high = middle - 1
    return low
