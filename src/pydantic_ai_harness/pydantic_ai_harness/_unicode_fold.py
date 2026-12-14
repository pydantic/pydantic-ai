"""Text as a reader sees it, for patterns that invisible or compatibility characters must not dodge."""

from __future__ import annotations

import re
import unicodedata
from collections.abc import Sequence

HIDDEN = re.compile(
    '[\u00ad\u034f\u061c\u115f\u1160\u17b4\u17b5\u180b-\u180f\u200b-\u200f\u202a-\u202e\u2060-\u206f\u3164'
    '\ufe00-\ufe0f\ufeff\uffa0\ufff0-\ufff8\U0001bca0-\U0001bca3\U0001d173-\U0001d17a\U000e0000-\U000e0fff]'
)
"""Unicode's default-ignorable code points, which render as nothing, removed before the phrase patterns run.

The `Default_Ignorable_Code_Point` property in Unicode 16's `DerivedCoreProperties.txt`
(<https://www.unicode.org/Public/16.0.0/ucd/DerivedCoreProperties.txt>, verified 2026-10). Python's `re`
cannot match a property, so the ranges are written out; re-check them against a newer version of that file.
"""
FILLERS = re.compile('[\u115f\u1160\u3164\uffa0]')
"""Hangul fillers, which fonts draw as blank space, so between two words they read as one."""

_NON_ASCII = re.compile(r'[^\x00-\x7f]+')


def fold(text: str) -> str:
    """NFKC-normalize `text`, read Hangul fillers as spaces, and remove default-ignorable characters."""
    return HIDDEN.sub('', FILLERS.sub(' ', unicodedata.normalize('NFKC', text)))


def fold_spans(text: str) -> tuple[str, Sequence[int], Sequence[int]]:
    """`text` folded, with the start and end in `text` of each folded character.

    ASCII is its own fold, so only non-ASCII runs, each with the base character its marks attach to, fold
    per base character and its combining marks. A removed character joins the span of the one before it,
    so replacing a match also removes the hidden characters inside it.
    """
    if text.isascii():
        return text, range(len(text)), range(1, len(text) + 1)
    pieces: list[str] = []
    starts: list[int] = []
    ends: list[int] = []
    done = 0
    for run in _NON_ASCII.finditer(text):
        i, stop = run.span()
        if i > done and unicodedata.combining(text[i]):
            i -= 1
        pieces.append(text[done:i])
        starts += range(done, i)
        ends += range(done + 1, i + 1)
        while i < stop:
            j = i + 1
            while j < stop and unicodedata.combining(text[j]):
                j += 1
            if piece := fold(text[i:j]):
                pieces.append(piece)
                starts += [i] * len(piece)
                ends += [j] * len(piece)
            elif ends:
                ends[-1] = j
            i = j
        done = stop
    pieces.append(text[done:])
    starts += range(done, len(text))
    ends += range(done + 1, len(text) + 1)
    return ''.join(pieces), starts, ends
