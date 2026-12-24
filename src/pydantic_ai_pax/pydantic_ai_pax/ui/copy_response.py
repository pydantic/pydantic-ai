"""`/copy`: the Markdown source of a model response, put on the clipboard."""

import unicodedata
from collections.abc import Callable, Sequence

from pydantic_ai.messages import ModelMessage, ModelResponse
from pydantic_ai_pax.ui.rendering.tool_output import escaped_char

USAGE = 'Usage: /copy [N]'

_BIDI_CONTROLS = frozenset('\u202a\u202b\u202c\u202d\u202e\u2066\u2067\u2068\u2069')
"""The bidi embeddings, overrides and isolates, which reorder whole spans of pasted text out of sight."""


def clipboard_text(text: str) -> str:
    """`text` with control characters other than newline and tab, and bidi controls, as `escaped_char` escapes.

    These could end a bracketed paste or hide what a paste runs. Every other character, separators like a no-break
    space included, is copied as it is.
    """
    return ''.join(
        escaped_char(char)
        if (unicodedata.category(char) == 'Cc' and char not in '\n\t') or char in _BIDI_CONTROLS
        else char
        for char in text
    )


def response_texts(messages: Sequence[ModelMessage]) -> list[str]:
    """The text of each response that has any, latest first, without thinking or tool calls."""
    return [
        text
        for message in reversed(messages)
        if isinstance(message, ModelResponse) and (text := message.text) is not None and text.strip()
    ]


NO_CLIPBOARD = 'Pax found no clipboard command here, and no terminal to ask to copy over OSC 52'


def run_copy_command(args: list[str], *, messages: Sequence[ModelMessage], copy: Callable[[str], bool]) -> str:
    """`/copy [N]`: copy the `N`th-latest response's text, by default the last one, and say what was copied.

    Control characters are escaped (`clipboard_text`), so pasting the copy can't end a bracketed paste or hide text.
    `copy` returns whether anything could take the text.
    """
    if len(args) > 1 or (args and not (args[0].isdecimal() and int(args[0]) > 0)):
        raise ValueError(USAGE)
    nth = int(args[0]) if args else 1
    texts = response_texts(messages)
    if not texts:
        return 'No response to copy yet.'
    if nth > len(texts):
        return f'There {"is" if len(texts) == 1 else "are"} only {_count(len(texts), "response")} to copy.'
    text = clipboard_text(texts[nth - 1])
    which = 'the last response' if nth == 1 else f'response {nth} from the end'
    if not copy(text):
        return f"Couldn't copy {which}: {NO_CLIPBOARD}."
    return f'Copied {which} ({_count(len(text), "character")}).'


def _count(number: int, noun: str) -> str:
    return f'{number:,} {noun}{"" if number == 1 else "s"}'
