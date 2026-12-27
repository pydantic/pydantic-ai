"""Cutting a line longer than `FileSystem.max_line_chars` down to a window, with a note saying what was cut."""

from __future__ import annotations

from collections.abc import Callable

MAX_LINE_CHARS = 2000
"""Default for `FileSystem.max_line_chars`."""

FOCUS_SEARCH_CHARS = 16_384
"""Fewest characters at the start of a line `cut_around_search` looks for a match in.

Each probe re-runs the search, so the bound caps the work per cut line at about
`2 * log2(bound) * bound` characters scanned, however long the line is.
"""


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
    start = _window_start(focus, len(text), max_chars)
    end = start + max_chars
    window = f'{_CUT if start else ""}{text[start:end]}{_CUT if end < len(text) else ""}'
    return f'{window} [line {number} is {length} chars; {shown}]'


def cut_around_search(
    text: str, number: int, max_chars: int, search: Callable[[str], bool], *, longer: bool = False
) -> str:
    """`text`, longer than `max_chars`, cut around the first match of `search`, which only says whether there is one.

    The match is looked for in the line's first `max(8 * max_chars, FOCUS_SEARCH_CHARS)` characters only, and the
    window around it must itself match. Otherwise the line keeps its start, as a context line does: a match past
    that bound, or one `search` only finds at the end of a prefix, as an end anchor like `$` does. `longer` is
    as for `cut_match_line`.
    """
    focus = _match_start(text[: max(8 * max_chars, FOCUS_SEARCH_CHARS)], search, max_chars)
    if focus is not None:
        start = _window_start(focus, len(text), max_chars)
        if not search(text[start : start + max_chars]):
            focus = None
    return cut_match_line(text, number, max_chars, focus, longer=longer)


def _window_start(focus: int, length: int, max_chars: int) -> int:
    return min(max(focus - max_chars // 2, 0), length - max_chars)


def _match_start(head: str, search: Callable[[str], bool], max_chars: int) -> int | None:
    """Where the first match of `search` in `head` starts, to within `max_chars`, or `None` when there is none.

    The match ends where the shortest prefix of `head` that `search` matches ends; it starts at the latest point
    in the `max_chars` before that end from which `search` still matches. Both are binary searches.
    """
    if not search(head):
        return None
    low, high = 0, len(head)
    while low < high:
        middle = (low + high) // 2
        if search(head[:middle]):
            high = middle
        else:
            low = middle + 1
    end = low
    low = max(end - max_chars, 0)
    while low < high:
        middle = (low + high + 1) // 2
        if search(head[middle:end]):
            low = middle
        else:
            high = middle - 1
    return low
