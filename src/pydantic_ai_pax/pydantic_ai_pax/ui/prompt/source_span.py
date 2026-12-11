"""Find the Markdown source behind words selected in its rendering."""

import re
from collections.abc import Sequence

from pydantic_ai.messages import TextPart
from pydantic_ai_pax.markdown_code import mask_code_spans

SelectedSpan = tuple[TextPart, int, int]
"""An assistant text part and the range of its Markdown source that the user selected."""
_WORD = re.compile(r'\w+')
_ESCAPED_BRACKET = re.compile(r'\\[\[\]]')
_BRACKET = re.compile(r'[\[\]]')


def flow_rows(rows: Sequence[str], continued: Sequence[bool]) -> str:
    """The rendering's rows as text: a row that wraps on mid-word joins the row above without a break."""
    text = ''
    for row, wraps in zip(rows, continued):
        if text and wraps and not text[-1:].isspace() and not row[:1].isspace():
            text += row
        else:
            text += ('\n' if text else '') + row
    return text


def _hidden_ranges(source: str) -> list[range]:
    """Where `source` holds a link's destination, `](...)`, or label, `][...]`, in order.

    Code is shown as written, and a backslash-escaped bracket or a `]` with no `[` before it is literal, so
    none of them opens a link.
    """
    scan = _ESCAPED_BRACKET.sub('  ', mask_code_spans(source))
    hidden: list[range] = []
    open_brackets = skip_to = 0
    closers = {'(': ')', '[': ']'}
    for bracket in _BRACKET.finditer(scan):
        at = bracket.start()
        if at < skip_to:
            continue
        if bracket[0] == '[':
            open_brackets += 1
        elif open_brackets:
            open_brackets -= 1
            closer = closers.get(scan[at + 1 : at + 2])
            end = -1 if closer is None else scan.find(closer, at + 2)
            if end != -1:
                hidden.append(range(at + 2, end))
                skip_to = end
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
    rendered = [*above, *words]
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
