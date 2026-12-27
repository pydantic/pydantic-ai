"""The one way core code builds new system-voice text for the model."""

from __future__ import annotations as _annotations

from datetime import datetime
from typing import Literal, LiteralString

from ._utils import now_utc
from .messages import OperatorText, SystemPromptPart

__all__ = ('system_voice',)


def system_voice(
    content: LiteralString | OperatorText,
    *,
    timestamp: datetime | None = None,
    scope: Literal['conversation', 'request'] = 'conversation',
) -> SystemPromptPart:
    """A `SystemPromptPart` speaking in the application's voice with `content`.

    Python strings can't carry who wrote them, so the type does: a string literal, or `OperatorText` that the caller
    wraps where it vouches for the text, typically right after the check that makes it safe (an identifier-shaped tool
    name, an instruction at operator authority). Text built from a tool name, a capability id, a server's or a file's
    words is a plain `str` and doesn't type-check here, so a renderer that would splice it into system voice has to
    frame it as data or say why it may speak for the application (#19228).

    `tests/test_system_voice.py` keeps the renderers `prepare_messages` runs, and MCP sampling, on this function.
    """
    return SystemPromptPart(content, timestamp=timestamp or now_utc(), scope=scope)
