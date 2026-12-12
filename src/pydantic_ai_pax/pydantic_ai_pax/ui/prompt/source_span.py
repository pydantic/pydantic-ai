"""Find the Markdown source behind words selected in its rendering."""

import re

from pydantic_ai.messages import TextPart
from pydantic_ai_pax.markdown_code import mask_code_spans

SelectedSpan = tuple[TextPart, int, int]
"""An assistant text part and the range of its Markdown source that the user selected."""
_WORD = re.compile(r'\w+')
_ESCAPED_BRACKET = re.compile(r'\\[\[\]]')
_BRACKET = re.compile(r'[\[\]]')


def _hidden_ranges(source: str) -> list[range]:
    """Where `source` holds a link's destination, `](...)`, or label, `][...]`, in order.

    Code is shown as written, and a backslash-escaped bracket or a `]` with no `[` before it is literal, so
    none of them opens a link.
    """
    scan = _ESCAPED_BRACKET.sub('  ', mask_code_spans(source))
    hidden: list[range] = []
    open_brackets = skip_to = 0
    closers: dict[str, str] = {'(': ')', '[': ']'}
    absent: set[str] = set()
    for bracket in _BRACKET.finditer(scan):
        at = bracket.start()
        if at < skip_to:
            continue
        if bracket[0] == '[':
            open_brackets += 1
        elif open_brackets:
            open_brackets -= 1
            closer = closers.get(scan[at + 1 : at + 2])
            end = -1 if closer is None or closer in absent else scan.find(closer, at + 2)
            if end != -1:
                hidden.append(range(at + 2, end))
                skip_to = end
            elif closer is not None:
                absent.add(closer)  # nothing later closes it either, so later openers skip the search
    return hidden


def source_span(source: str, *, selected: str, preceding: str) -> tuple[int, int] | None:
    """The range of `source` whose words show as `selected`, or `None` when they are not in it.

    `preceding` is the rendering above the selection, which tells repeated phrases apart. The range
    snaps to whole words, and spans a link's hidden destination when the selection spans the link.
    """
    words = _WORD.findall(selected)
    if not words:
        return None
    above = _WORD.findall(preceding)
    rendered: list[str] = [*above, *words]
    occurrence = sum(
        rendered[start : start + len(words)] == words for start in range(len(above)) if above[start] == words[0]
    )
    pending = iter(_hidden_ranges(source))
    hidden = next(pending, None)
    matches: list[re.Match[str]] = []
    for match in _WORD.finditer(source):
        while hidden is not None and match.start() >= hidden.stop:
            hidden = next(pending, None)
        if hidden is None or match.start() < hidden.start:
            matches.append(match)
    texts = [match[0] for match in matches]
    found = [
        (matches[start].start(), matches[start + len(words) - 1].end())
        for start, text in enumerate(texts)
        if text == words[0] and texts[start : start + len(words)] == words
    ]
    return found[min(occurrence, len(found) - 1)] if found else None
