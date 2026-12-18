"""Text as a reader sees it, for patterns that invisible or compatibility characters must not dodge."""

from __future__ import annotations

import re
import unicodedata
from array import array
from bisect import bisect_left, bisect_right
from functools import cache, lru_cache
from itertools import pairwise

from pydantic_ai.exceptions import UserError

HIDDEN = re.compile(
    '[\u00ad\u034f\u061c\u115f\u1160\u17b4\u17b5\u180b-\u180f\u200b-\u200f\u202a-\u202e\u2060-\u206f\u3164'
    '\ufe00-\ufe0f\ufeff\uffa0\ufff0-\ufff8\U0001bca0-\U0001bca3\U0001d173-\U0001d17a\U000e0000-\U000e0fff]'
)
"""Unicode's default-ignorable code points, which render as nothing, removed by `fold` before matching.

The `Default_Ignorable_Code_Point` property in Unicode 16's `DerivedCoreProperties.txt`
(<https://www.unicode.org/Public/16.0.0/ucd/DerivedCoreProperties.txt>, verified 2026-10). Python's `re`
cannot match a property, so the ranges are written out; re-check them against a newer version of that file.
"""
FILLERS = re.compile('[\u115f\u1160\u3164\uffa0]')
"""Hangul fillers, which fonts draw as blank space, so between two words they read as one."""

_NON_ASCII = re.compile(r'[^\x00-\x7f]+')

_MAX_NON_STARTERS = 30

MAX_ADDED_CHARS = 1_000_000
"""The default `max_added_chars`: how many characters NFKC may add to text the detectors and `ArtifactScanner` match.

NFKC can make text 18 times longer (U+FDFA), so matching over the fold could cost far more than the text's length.
"""


def check_max_added_chars(max_added_chars: int) -> None:
    """Raise `UserError` unless `max_added_chars` is positive."""
    if max_added_chars < 1:
        raise UserError(f'max_added_chars must be positive, got {max_added_chars!r}.')


def adds_past(text: str, max_added_chars: int) -> bool:
    """Whether NFKC adds more than `max_added_chars` characters to `text`, normalizing no further than that.

    The NFKC form of each 4,096-character slice is measured as `fold` takes it, in the Stream-Safe Text Format.
    It stops early only once the rest of the text could not take the excess back: each composition removes at most
    one of its characters. Characters cannot compose across a slice edge, so the count can come out a few
    characters high per edge; never low.
    """
    if text.isascii():
        return False
    added = 0
    for start in range(0, len(text), 4096):
        piece = text[start : start + 4096]
        caps = _caps(piece)
        added += len(unicodedata.normalize('NFKC', _capped(piece, 0, len(piece), caps))) - len(piece) - len(caps)
        if added - (len(text) - start - len(piece)) > max_added_chars:
            return True
    return added > max_added_chars


def fold(text: str) -> str:
    """NFKC-normalize `text`, read Hangul fillers as spaces, and remove default-ignorable characters.

    NFKC orders and composes a run of non-starters, such as combining marks, in quadratic time, so the text is put
    in Unicode's Stream-Safe Text Format first (<https://www.unicode.org/reports/tr15/#Stream_Safe_Text_Format>):
    U+034F, removed again as a hidden character, goes before a mark that would make more than 30 non-starters in a
    row after decomposition, so that mark does not compose with the base before it.
    """
    return HIDDEN.sub('', FILLERS.sub(' ', unicodedata.normalize('NFKC', _stream_safe(text))))


def _stream_safe(text: str) -> str:
    """`text` with U+034F before each non-starter that would make a run of more than 30."""
    return _capped(text, 0, len(text), _caps(text))


def _capped(text: str, start: int, stop: int, caps: list[int]) -> str:
    """`text[start:stop]` with U+034F at each of `caps` inside it."""
    inside = caps[bisect_left(caps, start) : bisect_left(caps, stop)]
    if not inside:
        return text[start:stop]
    return '\u034f'.join(text[begin:end] for begin, end in pairwise([start, *inside, stop]))


def _caps(text: str) -> list[int]:
    """Where the Stream-Safe Text Format puts U+034F in `text`."""
    if text.isascii():
        return []
    return [i for run in _decomposing_runs().finditer(text) for i in _run_caps(text, *run.span())]


@cache
def _decomposing_runs() -> re.Pattern[str]:
    """Runs of two or more characters that may have a non-starter in their NFKD decomposition.

    Only such a run can hold more than 30 non-starters in a row: one character decomposes to at most 18. Every
    astral character is included, as `re` tests a class listing astral characters one by one, far more slowly.
    """
    bmp = ''.join(filter(_has_non_starter, map(chr, range(0x80, 0x10000))))
    return re.compile(f'[{bmp}\U00010000-\U0010ffff]{{2,}}')


def _has_non_starter(char: str) -> bool:
    return bool(
        unicodedata.combining(char)
        or (unicodedata.decomposition(char) and any(map(unicodedata.combining, unicodedata.normalize('NFKD', char))))
    )


def _run_caps(text: str, start: int, stop: int) -> list[int]:
    """Where the Stream-Safe Text Format puts U+034F in `text[start:stop]`, after a character without non-starters."""
    caps: list[int] = []
    run = 0
    for i in range(start, stop):
        leading, trailing, size = _non_starters(text[i])
        if run + leading > _MAX_NON_STARTERS:
            caps.append(i)
            run = 0
        run = run + size if leading == size else trailing
    return caps


@lru_cache(maxsize=4096)
def _non_starters(char: str) -> tuple[int, int, int]:
    """The leading and trailing non-starters of `char`'s NFKD decomposition, and its length."""
    decomposed = unicodedata.normalize('NFKD', char)
    starters = [i for i, c in enumerate(decomposed) if not unicodedata.combining(c)]
    if not starters:
        return len(decomposed), len(decomposed), len(decomposed)
    return starters[0], len(decomposed) - 1 - starters[-1], len(decomposed)


class FoldMap:
    """Where a fold's characters came from in the text, kept per segment so its size follows the text's."""

    def __init__(self) -> None:
        self._at = array('q')
        self._starts = array('q')
        self._ends = array('q')
        self._identity = bytearray()
        self._length = 0

    def add(self, start: int, end: int, length: int, *, identity: bool) -> None:
        """Map the next `length` folded characters to `text[start:end]`, one to one when `identity`."""
        if length:
            self._at.append(self._length)
            self._starts.append(start)
            self._ends.append(end)
            self._identity.append(identity)
            self._length += length

    def absorb(self, end: int) -> None:
        """Extend the last folded character's source to `end`, over characters the fold removed."""
        if self._ends:
            self._ends[-1] = end

    def source(self, start: int, end: int) -> tuple[int, int]:
        """The span of the text that the folded span `[start, end)` came from."""
        first, last = bisect_right(self._at, start) - 1, bisect_right(self._at, end - 1) - 1
        source_start = self._starts[first] + (start - self._at[first] if self._identity[first] else 0)
        segment_end = self._at[last + 1] if last + 1 < len(self._at) else self._length
        if self._identity[last] and end < segment_end:
            return source_start, self._starts[last] + end - self._at[last]
        return source_start, self._ends[last]


_fold_piece = lru_cache(maxsize=4096)(fold)
"""`fold` for one base character and its marks; text repeats few distinct ones, so most calls are hits."""


def fold_spans(text: str) -> tuple[str, FoldMap]:
    """`text` folded, with the map from each folded character back to the text.

    ASCII and already-folded runs are their own fold, so only the other non-ASCII runs, each with the base
    character its marks attach to, fold per base character and its combining marks. A removed character
    joins the span of the one before it, so replacing a match also removes the hidden characters inside it.
    """
    spans = FoldMap()
    if text.isascii():
        spans.add(0, len(text), len(text), identity=True)
        return text, spans
    caps = _caps(text)
    pieces: list[str] = []
    done = 0
    for run in _NON_ASCII.finditer(text):
        i, stop = run.span()
        if i > done and unicodedata.combining(text[i]):
            i -= 1
        if unicodedata.is_normalized('NFKC', _capped(text, i, stop, caps)) and not HIDDEN.search(text, i, stop):
            continue
        pieces.append(text[done:i])
        spans.add(done, i, i - done, identity=True)
        _fold_run(text, i, stop, caps, pieces, spans)
        done = stop
    pieces.append(text[done:])
    spans.add(done, len(text), len(text) - done, identity=True)
    return ''.join(pieces), spans


def _fold_run(text: str, i: int, stop: int, caps: list[int], pieces: list[str], spans: FoldMap) -> None:
    """Fold `text[i:stop]` per base character and its combining marks, capped at `caps`, appending to the outputs."""
    while i < stop:
        j = i + 1
        while j < stop and unicodedata.combining(text[j]):
            j += 1
        if piece := _fold_piece(_capped(text, i, j, caps)):
            pieces.append(piece)
            spans.add(i, j, len(piece), identity=False)
        else:
            spans.absorb(j)
        i = j
