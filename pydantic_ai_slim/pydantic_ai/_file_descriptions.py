"""Where `FileUnderstanding` records what it described in the message history, and how a reader finds it again."""

from __future__ import annotations as _annotations

import hashlib
from collections.abc import Sequence

from pydantic import TypeAdapter, ValidationError

from ._file_input import SendableFile
from ._utils import is_str_dict
from .messages import BinaryContent, ModelMessage, ModelRequest

_DESCRIPTIONS_ADAPTER = TypeAdapter(dict[str, str])

FRAMEWORK_METADATA_KEY = '__pydantic_ai__'
"""The namespace in `metadata` reserved for framework state, which the UI adapters never send to or read from a client."""

NAMESPACE_KEY = 'file_understanding'
"""`FileUnderstanding`'s key in the framework namespace."""


def own_namespace(metadata: dict[str, object]) -> dict[str, object]:
    """`FileUnderstanding`'s part of the framework namespace in a request's `metadata`."""
    framework = metadata.get(FRAMEWORK_METADATA_KEY)
    own = framework.get(NAMESPACE_KEY) if is_str_dict(framework) else None
    return own if is_str_dict(own) else {}


def str_dict(value: object) -> dict[str, str]:
    """`value` as recorded descriptions, or none: `metadata` belongs to the application too and holds any JSON."""
    try:
        return _DESCRIPTIONS_ADAPTER.validate_python(value)
    except ValidationError:
        return {}


def recorded_file_descriptions(messages: Sequence[ModelMessage]) -> dict[str, str]:
    """Every description or text any `FileUnderstanding` recorded in `messages`, by file identity.

    For a reader of the history, such as `render_history_as_data`, which shows them in place of the files.
    """
    recorded: dict[str, str] = {}
    for message in messages:
        if isinstance(message, ModelRequest) and message.metadata:
            for by_identity in own_namespace(message.metadata).values():
                recorded.update(str_dict(by_identity))
    return recorded


def file_identity(item: SendableFile) -> str:
    """What makes two items one file: a URL is identified by itself, bytes by their content and media type.

    The media type is part of the identity, not a label on it: the same bytes are described when they are an
    image and decoded when they are a CSV, so hashing the bytes alone returns the wrong one.
    """
    if isinstance(item, BinaryContent):
        return hashlib.sha256(item.media_type.encode() + b'\0' + item.data).hexdigest()
    return f'url:{item.url}'
