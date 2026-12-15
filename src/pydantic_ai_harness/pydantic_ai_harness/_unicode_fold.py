"""Text as a reader sees it, for patterns that invisible or compatibility characters must not dodge."""

from __future__ import annotations

import re
import unicodedata
from array import array
from bisect import bisect_right
from functools import lru_cache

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

MAX_CHARS = 1_000_000
"""The default `max_chars`: the longest text, or fold of it, that the detectors and `ArtifactScanner` match.

NFKC can make text 18 times longer (U+FDFA), so the fold is bounded as well as the text.
"""


def check_max_chars(max_chars: int) -> None:
    """Raise `UserError` unless `max_chars` is positive."""
    if max_chars < 1:
        raise UserError(f'max_chars must be positive, got {max_chars!r}.')


def longer_than(text: str, max_chars: int) -> bool:
    """Whether `text`, or its NFKC form, is longer than `max_chars`, normalizing no further than that bound.

    The NFKC form is measured in slices of about 4,096 characters, each starting at a character with no combining
    class so marks stay with their base. A starter that composes with the one before it, as Hangul jamo do, is
    counted apart at a slice start, so the length can be over by at most one per slice.
    """
    if len(text) > max_chars:
        return True
    if text.isascii():
        return False
    length = start = 0
    while start < len(text):
        end = min(start + 4096, len(text))
        while end < len(text) and unicodedata.combining(text[end]):
            end += 1
        length += len(unicodedata.normalize('NFKC', text[start:end]))
        if length > max_chars:
            return True
        start = end
    return False


def fold(text: str) -> str:
    """NFKC-normalize `text`, read Hangul fillers as spaces, and remove default-ignorable characters."""
    return HIDDEN.sub('', FILLERS.sub(' ', unicodedata.normalize('NFKC', text)))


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
    pieces: list[str] = []
    done = 0
    for run in _NON_ASCII.finditer(text):
        i, stop = run.span()
        if i > done and unicodedata.combining(text[i]):
            i -= 1
        if unicodedata.is_normalized('NFKC', text[i:stop]) and not HIDDEN.search(text, i, stop):
            continue
        pieces.append(text[done:i])
        spans.add(done, i, i - done, identity=True)
        _fold_run(text, i, stop, pieces, spans)
        done = stop
    pieces.append(text[done:])
    spans.add(done, len(text), len(text) - done, identity=True)
    return ''.join(pieces), spans


def _fold_run(text: str, i: int, stop: int, pieces: list[str], spans: FoldMap) -> None:
    """Fold `text[i:stop]` per base character and its combining marks, appending to the outputs."""
    while i < stop:
        j = i + 1
        while j < stop and unicodedata.combining(text[j]):
            j += 1
        if piece := _fold_piece(text[i:j]):
            pieces.append(piece)
            spans.add(i, j, len(piece), identity=False)
        else:
            spans.absorb(j)
        i = j
