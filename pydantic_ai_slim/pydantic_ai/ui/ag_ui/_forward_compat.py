"""Forward compatibility for inbound AG-UI run input.

Our `ag-ui-protocol` floor is `>=0.1.10` and the policy (see `pydantic_ai/ui/AGENTS.md`) is that an
older install skips new functionality rather than erroring on it. AG-UI's models set `extra='allow'`,
so a *field* added to an existing type already parses and is ignored, but `Message` (discriminated on
`role`), `InputContent` (discriminated on `type`) and a media part's `source` (also on `type`) are
tagged unions: a tag the installed models don't know is rejected outright, which fails validation for
the whole request. `ReasoningMessage` (0.1.11), typed multimodal input content (0.1.15) and the `file`
source (1.0) all sit above the floor, so a client that is merely newer than the server trips this.

This module reduces such a body to the items the installed models *can* dispatch, so the rest of the
run still parses. It deliberately removes nothing else: an item whose tag is known stays untouched
and keeps failing validation, so a genuinely malformed payload is still rejected rather than silently
reinterpreted. An unknown tag alone isn't enough either — an item only qualifies as new functionality
if it also satisfies the contract every member of its union shares, so a client bug can't ride in
under a tag we don't recognize.

The one tag that is unknown because the SDK *retired* it, `binary` on 1.0, is translated to its typed
replacement instead of skipped. A part with no payload at all stays in and fails validation, as 0.x's own
validator rejects it. The translation rewrites the raw JSON rather than going through the SDK's deprecated
`BinaryInputContent` class.
"""

from __future__ import annotations

import json
import re
from typing import get_args

from ag_ui.core import InputContent, Message
from pydantic import BaseModel, JsonValue

from ..._utils import get_union_args
from ...messages import BinaryContent

__all__ = ['HAS_BINARY_INPUT_PART', 'adapt_unsupported_items']


def _known_tags(tagged_union: object, discriminator: str) -> frozenset[str]:
    """Discriminator values declared by the installed `ag-ui-protocol`'s members of a tagged union.

    Read off the union rather than hardcoded, so the known set tracks whatever version is installed —
    which is the whole point, since what counts as "new functionality" depends on the install.
    """
    members: tuple[type[BaseModel], ...] = get_union_args(tagged_union)
    return frozenset(
        tag
        for member in members
        for tag in get_args(member.model_fields[discriminator].annotation)
        if isinstance(tag, str)
    )


def _known_source_tags(tagged_union: object) -> dict[str, frozenset[str]]:
    """The `source.type` tags each media member of `tagged_union` knows, keyed by the member's own `type` tag.

    Empty below 0.1.15, where no member carries a `source`.
    """
    members: tuple[type[BaseModel], ...] = get_union_args(tagged_union)
    return {
        tag: _known_tags(member.model_fields['source'].annotation, 'type')
        for member in members
        if 'source' in member.model_fields
        for tag in get_args(member.model_fields['type'].annotation)
        if isinstance(tag, str)
    }


# The discriminator names themselves are AG-UI wire constants, stable across every version in range.
_KNOWN_MESSAGE_ROLES = _known_tags(Message, 'role')
_KNOWN_INPUT_CONTENT_TYPES = _known_tags(InputContent, 'type')
_KNOWN_SOURCE_TYPES_BY_CONTENT_TYPE = _known_source_tags(InputContent)

HAS_BINARY_INPUT_PART = 'binary' in _KNOWN_INPUT_CONTENT_TYPES
"""Whether the installed SDK still accepts the `binary` input part, which 1.0 retired."""

_SURROGATE = re.compile('[\ud800-\udfff]')


def _unknown_tag(item: dict[str, JsonValue], discriminator: str, known: frozenset[str]) -> str | None:
    """A `"role='reasoning'"`-style label when `item`'s discriminator value is one the installed models don't know.

    `None` for an item that carries no string tag: that isn't new functionality, it's malformed, and
    validation should still report it.
    """
    tag = item.get(discriminator)
    if isinstance(tag, str) and tag not in known:
        return f'{discriminator}={tag!r}'
    return None


def _unknown_source_tag(item: dict[str, JsonValue]) -> str | None:
    """A `"source.type='file'"` label when a media part's source is one the installed models don't know."""
    content_type = item.get('type')
    if not isinstance(content_type, str):
        return None
    known_sources = _KNOWN_SOURCE_TYPES_BY_CONTENT_TYPE.get(content_type)
    source = item.get('source')
    if known_sources is None or not isinstance(source, dict):
        return None
    unknown = _unknown_tag(source, 'type', known_sources)
    return f'source.{unknown}' if unknown is not None else None


def _translate_binary_part(item: dict[str, JsonValue]) -> dict[str, JsonValue] | None:
    """The typed media part for a retired `binary` part, or `None` when it has no MIME type or payload.

    `url` wins over `data`, and `data` over `id`, as in the legacy loader. A base64 data URI is inlined as data,
    keeping its own media type; an `id` becomes a provider-less `file` source, which `load_messages` drops.
    """
    mime_type = item.get('mimeType', item.get('mime_type'))  # AG-UI models accept the alias or the field name
    if not isinstance(mime_type, str):
        return None
    url = item.get('url')
    source: dict[str, JsonValue]
    if isinstance(url, str) and url:
        try:
            inlined = BinaryContent.from_data_uri(url)
        except ValueError:  # not a base64 data URI, so it stays a URL, as in the legacy loader
            source = {'type': 'url', 'value': url, 'mimeType': mime_type}
        else:
            mime_type = inlined.media_type or mime_type
            source = {'type': 'data', 'value': inlined.base64, 'mimeType': mime_type}
    elif isinstance(data := item.get('data'), str) and data:
        source = {'type': 'data', 'value': data, 'mimeType': mime_type}
    elif isinstance(file_id := item.get('id'), str) and file_id:
        source = {'type': 'file', 'value': file_id, 'mimeType': mime_type}
    else:
        return None
    prefix = mime_type.split('/', 1)[0]
    return {'type': prefix if prefix in ('image', 'audio', 'video') else 'document', 'source': source}


def _read_payload(body: bytes) -> tuple[dict[str, JsonValue], list[JsonValue]] | None:
    """The JSON object `body` holds and its `messages` list, or `None` when it holds no such list or a lone surrogate."""
    try:
        payload: JsonValue = json.loads(body)
    except (ValueError, RecursionError):
        # Re-reading the body is best effort on input that already failed validation, so every way
        # `json.loads` can reject it means there is nothing to skip and the caller's original
        # `ValidationError` (and the 422 it maps to) must stand. Invalid JSON and invalid UTF-8 both
        # arrive as `ValueError` subclasses — `UnicodeDecodeError` is not a `JSONDecodeError` — and
        # input nested past the interpreter's limit arrives as `RecursionError`.
        return None
    if not isinstance(payload, dict):
        return None
    messages = payload.get('messages')
    if not isinstance(messages, list):
        return None
    # `json.loads` decodes an escape such as `\udce9` into a lone surrogate, which the caller's parse
    # rejected as invalid JSON, so a body holding one keeps that rejection whatever else it carries. The
    # walk covers skipped items too, and uses a stack because from Python 3.12 `json.loads` loads nesting
    # past the recursion limit.
    pending: list[JsonValue] = [payload]
    while pending:
        value = pending.pop()
        if isinstance(value, dict):
            pending.extend(value)
            pending.extend(value.values())
        elif isinstance(value, list):
            pending.extend(value)
        elif isinstance(value, str) and _SURROGATE.search(value):
            return None
    return payload, messages


def _adapt_content(
    message: dict[str, JsonValue], content: list[JsonValue], skipped: set[str]
) -> tuple[list[JsonValue], bool]:
    """`message`'s `content` without its unsupported tagged items, and whether a retired one was translated.

    Adds the label of each skipped item to `skipped`.
    """
    translated = False
    kept_content: list[JsonValue] = []
    for item in content:
        if isinstance(item, dict) and (
            (unknown_type := _unknown_tag(item, 'type', _KNOWN_INPUT_CONTENT_TYPES)) is not None
        ):
            if item.get('type') != 'binary':
                skipped.add(unknown_type)
                continue
            # `binary` was only ever a user-message part, so elsewhere it stays in and fails validation.
            if message.get('role') == 'user' and (media_part := _translate_binary_part(item)) is not None:
                translated = True
                kept_content.append(media_part)
                continue
            # No payload at all: kept so validation rejects it, as 0.x's validator does.
        elif isinstance(item, dict) and (unknown_source := _unknown_source_tag(item)) is not None:
            skipped.add(unknown_source)
            continue
        kept_content.append(item)
    return kept_content, translated


def adapt_unsupported_items(body: bytes) -> tuple[JsonValue, frozenset[str]] | None:
    """Re-read a rejected request, skipping unsupported tagged items and translating retired ones.

    Returns the adapted payload and labels for the skipped tags, or `None` when nothing was skipped
    or translated, in which case the caller should let the original `ValidationError` stand.
    """
    if (read := _read_payload(body)) is None:
        return None
    payload, messages = read

    skipped: set[str] = set()
    translated = False
    kept_messages: list[JsonValue] = []
    for message in messages:
        if isinstance(message, dict):
            if (unknown_role := _unknown_tag(message, 'role', _KNOWN_MESSAGE_ROLES)) is not None:
                # A string `id` is the entire contract the `Message` union shares: it is the only
                # field every member requires in every version from our floor on, and `BaseMessage`
                # is not a common base (`ActivityMessage`, `ReasoningMessage` and `ToolMessage` don't
                # derive from it, and `ActivityMessage.content` is an object where
                # `BaseMessage.content` is a string). A message that fails it is malformed whatever
                # its role, so it stays in and keeps failing validation instead of being skipped.
                if isinstance(message.get('id'), str):
                    skipped.add(unknown_role)
                    continue
            elif isinstance(content := message.get('content'), list):
                # No such contract exists for content: the `InputContent` members share no field
                # beyond the discriminator, so a string `type` is all an unknown one can be held to.
                kept_content, content_translated = _adapt_content(message, content, skipped)
                translated |= content_translated
                message['content'] = kept_content
        kept_messages.append(message)

    if not skipped and not translated:
        return None
    payload['messages'] = kept_messages
    return payload, frozenset(skipped)
