"""Find the Markdown source behind words selected in its rendering."""

import re
from collections.abc import Sequence

_WORD = re.compile(r'\w+')
_MAX_HIDDEN_WORDS = 20
"""Source words the rendering may hide inside a selection, such as those of a link's URL."""


def flow_rows(rows: Sequence[str], continued: Sequence[bool]) -> str:
    """The rendering's rows as text: a row that wraps on mid-word joins the row above without a break."""
    text = ''
    for row, wraps in zip(rows, continued):
        if text and wraps and not text[-1:].isspace() and not row[:1].isspace():
            text += row
        else:
            text += ('\n' if text else '') + row
    return text


def source_span(source: str, *, selected: str, preceding: str) -> tuple[int, int] | None:
    """The range of `source` whose words show as `selected`, or `None` when they are not in it.

    `preceding` is the rendering above the selection, which tells repeated phrases apart. The range
    snaps to whole words.
    """
    words = _WORD.findall(selected)
    if not words:
        return None
    above = _WORD.findall(preceding)
    rendered = [*above, *words]
    occurrence = sum(
        rendered[start : start + len(words)] == words for start in range(len(above)) if above[start] == words[0]
    )
    matches = list(_WORD.finditer(source))
    texts = [match[0] for match in matches]
    found = {
        (matches[start].start(), matches[start + len(words) - 1].end())
        for start, text in enumerate(texts)
        if text == words[0] and texts[start : start + len(words)] == words
    }
    # An exact match and a match across hidden words can both start at one word; the exact one wins.
    hidden = {span for span in _across_hidden_words(matches, words=words) if span[0] not in {s for s, _ in found}}
    ranked = sorted(found | hidden)
    return ranked[min(occurrence, len(ranked) - 1)] if ranked else None


def _across_hidden_words(matches: list[re.Match[str]], *, words: list[str]) -> list[tuple[int, int]]:
    """Ranges holding `words` in order with a few other source words between them."""
    found: list[tuple[int, int]] = []
    for start, first in enumerate(matches):
        if first[0] != words[0]:
            continue
        wanted = iter(words[1:])
        word = next(wanted, None)
        end = first.end()
        for match in matches[start + 1 : start + len(words) + _MAX_HIDDEN_WORDS]:
            if match[0] == word:
                end = match.end()
                word = next(wanted, None)
        if word is None:
            found.append((first.start(), end))
    return found
