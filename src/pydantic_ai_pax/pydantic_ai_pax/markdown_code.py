"""Find the code in Markdown text: fenced blocks and inline backtick runs."""

import re

_FENCE_LINE = re.compile(r'^[ \t]{0,3}(```+|~~~+)')


def mask_code_spans(text: str) -> str:
    """Blank chars inside fenced blocks and inline backtick runs, keeping length and newlines."""
    chars = list(text)
    pos = 0
    in_fence: str | None = None
    while pos < len(text):
        line_end = text.find('\n', pos)
        line_end = len(text) if line_end == -1 else line_end
        line = text[pos:line_end]
        fence = _FENCE_LINE.match(line)
        if fence is not None and (in_fence is None or line.lstrip().startswith(in_fence)):
            in_fence = fence.group(1) if in_fence is None else None
            _blank(chars, pos, line_end)
        elif in_fence is not None:
            _blank(chars, pos, line_end)
        else:
            _mask_inline(chars, text, pos, line_end)
        pos = line_end + 1
    return ''.join(chars)


def _blank(chars: list[str], start: int, end: int) -> None:
    # Callers bound `_blank` to a single line, so the span holds no newline to preserve.
    chars[start:end] = ' ' * (end - start)


def _mask_inline(chars: list[str], text: str, start: int, end: int) -> None:
    index = start
    while index < end:
        if text[index] != '`':
            index += 1
            continue
        run_end = index
        while run_end < end and text[run_end] == '`':
            run_end += 1
        closer = text.find('`' * (run_end - index), run_end, end)
        if closer == -1:
            index = run_end
            continue
        span_end = closer + (run_end - index)
        _blank(chars, index, span_end)
        index = span_end
