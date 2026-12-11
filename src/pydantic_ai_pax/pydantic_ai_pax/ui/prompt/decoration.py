"""What a plugin draws on an assistant text block already in the transcript."""

import re
from collections.abc import Iterable
from dataclasses import dataclass
from difflib import SequenceMatcher

from rich.text import Text

_WORD = re.compile(r'\w+')


@dataclass(frozen=True, kw_only=True)
class Decoration:
    """Highlights and notes on one assistant text part; see `PluginHost.decorate`."""

    highlights: tuple[tuple[int, int], ...] = ()
    """Ranges of the part's `content` to underline, as `TranscriptSelection.start` and `end` give them."""
    notes: tuple[str, ...] = ()
    """Short lines shown dimmed under the part."""


def underline(lines: list[Text], *, source: str, ranges: Iterable[tuple[int, int]]) -> list[Text]:
    """`lines`, the rendering of `source`, with the words of `ranges` underlined where they can be found."""
    source_words = list(_WORD.finditer(source))
    shown = [(row, match) for row, line in enumerate(lines) for match in _WORD.finditer(line.plain)]
    where = _aligned(source_words, [match for _, match in shown])
    marked = [line.copy() for line in lines]
    for start, end in ranges:
        found = [
            where[index]
            for index, match in enumerate(source_words)
            if match.start() < end and match.end() > start and index in where
        ]
        if found:
            _stylize(marked, first=shown[found[0]], last=shown[found[-1]])
    return marked


def _aligned(source: list[re.Match[str]], shown: list[re.Match[str]]) -> dict[int, int]:
    """For each source word the rendering shows, the index of the word showing it."""
    matcher = SequenceMatcher(None, [match[0] for match in source], [match[0] for match in shown], autojunk=False)
    return {
        block.a + offset: block.b + offset for block in matcher.get_matching_blocks() for offset in range(block.size)
    }


def _stylize(lines: list[Text], *, first: tuple[int, re.Match[str]], last: tuple[int, re.Match[str]]) -> None:
    """Underline from the word `first` to the word `last`, each given with its line."""
    for row in range(first[0], last[0] + 1):
        lines[row].stylize(
            'underline',
            first[1].start() if row == first[0] else 0,
            last[1].end() if row == last[0] else len(lines[row]),
        )
