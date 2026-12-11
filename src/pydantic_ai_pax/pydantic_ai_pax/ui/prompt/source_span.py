"""Find the Markdown source behind words selected in its rendering."""

import re
from bisect import bisect_right
from collections.abc import Sequence

from pydantic_ai.messages import TextPart

SelectedSpan = tuple[TextPart, int, int]
"""An assistant text part and the range of its Markdown source that the user selected."""
_WORD = re.compile(r'\w+')
_INLINE_CODE = re.compile(r'`[^`\n]+`')


def flow_rows(rows: Sequence[str], continued: Sequence[bool]) -> str:
    """The rendering's rows as text: a row that wraps on mid-word joins the row above without a break."""
    text = ''
    for row, wraps in zip(rows, continued):
        if text and wraps and not text[-1:].isspace() and not row[:1].isspace():
            text += row
        else:
            text += ('\n' if text else '') + row
    return text


def _code_ranges(source: str) -> list[range]:
    """Where `source` holds fenced code or inline code, which the rendering shows as written, in order."""
    ranges: list[range] = []
    fence: int | None = None
    offset = 0
    for line in source.splitlines(keepends=True):
        if line.lstrip().startswith(('```', '~~~')):
            if fence is None:
                fence = offset
            else:
                ranges.append(range(fence, offset + len(line)))
                fence = None
        elif fence is None:
            ranges.extend(range(offset + code.start(), offset + code.end()) for code in _INLINE_CODE.finditer(line))
        offset += len(line)
    if fence is not None:
        ranges.append(range(fence, len(source)))
    return ranges


def _hidden_ranges(source: str) -> list[range]:
    """Where `source` holds a link's destination, `](...)`, or label, `][...]`, outside code, in order."""
    code = _code_ranges(source)
    starts = [found.start for found in code]
    hidden: list[range] = []
    for opener, closer in (('](', ')'), ('][', ']')):
        at = source.find(opener)
        while at != -1 and (close := source.find(closer, at + 2)) != -1:
            within = bisect_right(starts, at) - 1
            if within < 0 or at >= code[within].stop:
                hidden.append(range(at + 2, close))
            at = source.find(opener, close)
    return sorted(hidden, key=lambda found: found.start)


def _visible_words(source: str) -> list[re.Match[str]]:
    """The words of `source` the rendering shows: those outside a link's destination or label.

    Link syntax inside code is shown as written, so it hides nothing.
    """
    hidden = _hidden_ranges(source)
    words: list[re.Match[str]] = []
    pending = iter(hidden)
    current = next(pending, None)
    for match in _WORD.finditer(source):
        while current is not None and match.start() >= current.stop:
            current = next(pending, None)
        if current is None or match.start() < current.start:
            words.append(match)
    return words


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
    matches = _visible_words(source)
    texts = [match[0] for match in matches]
    found = [
        (matches[start].start(), matches[start + len(words) - 1].end())
        for start, text in enumerate(texts)
        if text == words[0] and texts[start : start + len(words)] == words
    ]
    return found[min(occurrence, len(found) - 1)] if found else None
