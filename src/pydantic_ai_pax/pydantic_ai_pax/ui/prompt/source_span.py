"""Find the Markdown source behind words selected in its rendering."""

import re

_WORD = re.compile(r'\w+')
_MAX_HIDDEN_WORDS = 20
"""Source words the rendering may hide inside a selection, such as those of a link's URL."""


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
    occurrence = sum(rendered[start : start + len(words)] == words for start in range(len(above)))
    matches = list(_WORD.finditer(source))
    found = [
        (matches[start].start(), matches[start + len(words) - 1].end())
        for start in range(len(matches) - len(words) + 1)
        if [match[0] for match in matches[start : start + len(words)]] == words
    ]
    if not found:
        found = _across_hidden_words(matches, words=words)
    return found[min(occurrence, len(found) - 1)] if found else None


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
