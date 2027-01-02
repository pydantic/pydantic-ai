r"""Decode JSON strings a model sent where a tool's schema expects an object or array.

Some models, and some hosts' tool-call parsers, send an object or array argument as a string holding that JSON, like
`{"group": "{\"name\": \"x\"}"}` for a `group` parameter typed as a model, or send the whole arguments as one JSON
string. The tool manager tries this decoding only once the arguments as sent have failed validation, and keeps the
result only if it then validates, so a call that validates is never changed.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any, cast

from pydantic_core import from_json, to_json

from ._utils import is_str_dict
from .messages import ToolCallPart

__all__ = ('decode_json_string_args', 'record_repaired_args')

_OPENERS = {dict: '{', list: '['}


def decode_json_string_args(args: str | dict[str, Any], schema: dict[str, Any]) -> str | dict[str, Any] | None:
    """*args* with JSON strings decoded where *schema* expects an object or array, or `None` if none are.

    A string is decoded only when it starts with `{` or `[` and holds JSON of the kind its schema expects. Arguments
    sent as a string are returned as a string, so they keep the form they arrived in.
    """
    parsed = _load(args)
    whole = parsed
    if isinstance(whole, str):  # the whole arguments sent as one JSON string holding the object
        whole = _load_kind(whole, dict)
    if not is_str_dict(whole):
        return None
    try:
        decoded = _decode(whole, schema, _Schemas(schema.get('$defs', {})))
        if decoded is parsed:
            return None
        text = _serialized(decoded)
    # Left as they are: arguments nested deeper than the decoder can walk, decoded arguments history can't carry,
    # and a client-supplied schema whose nodes aren't the shapes JSON Schema gives them, like `"properties": null`.
    except (ValueError, RecursionError, TypeError, AttributeError):
        return None
    return text if isinstance(args, str) else decoded


def record_repaired_args(call: ToolCallPart, *, original: str | dict[str, Any], repaired: str | dict[str, Any]) -> None:
    """Record *repaired* as the arguments of *call* in history, keeping the original where possible.

    The original arguments and provider item ID are kept in `call.provider_details` when the call has a
    `provider_name`. The item ID is dropped from the call: OpenAI Responses replays its own stored copy of a call that
    keeps its item ID, so the repaired arguments would never reach the model.
    """
    if call.provider_name is not None:
        details: dict[str, Any] = {'original_args': original}
        if call.id is not None:
            details['original_id'] = call.id
        call.provider_details = {**(call.provider_details or {}), **details}
    call.args = repaired
    call.id = None


def _load(args: str | dict[str, Any]) -> object:
    """Parse *args* if it is a JSON string, or `None` if it isn't valid JSON."""
    if not isinstance(args, str):
        return args
    try:
        return from_json(args)  # unlike `json.loads`, rejects lone surrogates, which `json.dumps` couldn't write back
    except ValueError:
        return None


def _serialized(decoded: object) -> str:
    """*decoded* as the JSON text of the arguments, raising `ValueError` if history couldn't carry it.

    `to_json` checks the nesting depth that `from_json` parses back, and `json.dumps` refuses values JSON can't hold,
    like `NaN`, keeping the text the same as what the tool runs with.
    """
    to_json(decoded)
    return json.dumps(decoded, ensure_ascii=False, allow_nan=False)


@dataclass
class _Schemas:
    """The tool schema's `$defs`, and the effective schema of each schema node, resolved at most once per call.

    The same node describes every item of an array, and unions can reach the same definition along many paths, so
    each node is resolved once, keeping the walk linear in the size of the schema.
    """

    defs: dict[str, Any]
    resolved: dict[int, dict[str, Any] | None] = field(default_factory=dict[int, 'dict[str, Any] | None'])

    def effective(self, schema: dict[str, Any]) -> dict[str, Any] | None:
        """Resolve local `$ref`s and unions to the one schema a string may be decoded for, or `None` if unsure.

        A node is marked `None` while it's being resolved, so a schema that refers back to itself, directly or
        through a union, is left alone rather than followed forever.
        """
        chain: list[int] = []
        node = schema
        while (key := id(node)) not in self.resolved:
            self.resolved[key] = None
            chain.append(key)
            ref = node.get('$ref')
            if ref is None:
                result = self._union(node)
                break
            target = self.defs.get(str(ref).removeprefix('#/$defs/'))
            if not is_str_dict(target):
                result = None
                break
            node = target
        else:
            result = self.resolved[key]
        for key in chain:
            self.resolved[key] = result
        return result

    def _union(self, schema: dict[str, Any]) -> dict[str, Any] | None:
        """*schema* itself, or the one object or array branch of a union no branch of which could take a string.

        `null` branches are ignored; a branch typed `string`, untyped or with several types makes the union unsure.
        """
        branches = schema.get('anyOf', schema.get('oneOf'))
        if branches is None:
            return schema
        members = [self.effective(branch) if is_str_dict(branch) else None for branch in branches]
        if any(m is None or m.get('type') in (None, 'string') or isinstance(m['type'], list) for m in members):
            return None
        candidates = [m for m in members if m is not None and m['type'] in ('object', 'array')]
        return candidates[0] if len(candidates) == 1 else None


def _decode(value: Any, schema: Any, schemas: _Schemas) -> Any:
    """Decode JSON strings where *schema* expects an object or array, returning *value* itself if nothing changed.

    A *schema* that isn't an object, such as the boolean `true` JSON Schema allows, constrains nothing here.
    """
    node = schemas.effective(schema) if is_str_dict(schema) else None
    if node is None:
        return value
    kind = node.get('type')
    if isinstance(value, str) and kind in ('object', 'array'):
        value = _load_kind(value, dict if kind == 'object' else list)
    if is_str_dict(value) and kind == 'object':
        return _decode_properties(value, node.get('properties', {}), schemas)
    items_schema = node.get('items')
    if isinstance(value, list) and kind == 'array' and is_str_dict(items_schema):
        return _decode_items(cast(list[Any], value), items_schema, schemas)
    return cast(Any, value)


def _decode_items(value: list[Any], items_schema: dict[str, Any], schemas: _Schemas) -> list[Any]:
    """Decode the items of an array *value* that *items_schema* describes."""
    items = [_decode(item, items_schema, schemas) for item in value]
    return items if any(new is not old for new, old in zip(items, value)) else value


def _load_kind(value: str, kind: type[dict[str, Any]] | type[list[Any]]) -> Any:
    """Parse the JSON string *value* if it starts with *kind*'s opening bracket and holds a *kind*, else return it."""
    if not value.lstrip().startswith(_OPENERS[kind]):
        return value
    try:
        decoded = from_json(value)  # rejects lone surrogates: left as they are, the call fails validation and retries
    except ValueError:
        return value
    return cast(Any, decoded) if isinstance(decoded, kind) else value


def _decode_properties(value: dict[str, Any], properties: dict[str, Any], schemas: _Schemas) -> dict[str, Any]:
    """Decode the fields of an object *value* that *properties* describes."""
    # Looking up the keys the *value* has keeps the work linear in the arguments, however large the schema is.
    changes = {
        key: new
        for key, item in value.items()
        if (sub := properties.get(key)) is not None and (new := _decode(item, sub, schemas)) is not item
    }
    return {**value, **changes} if changes else value
