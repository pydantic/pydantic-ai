"""Repair malformed JSON before tool schema validation."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any, cast

try:
    import json_repair
except ImportError as _import_error:
    raise ImportError(
        '`json-repair` is required for `RepairToolArguments`. Install `pydantic-ai-harness[coder]` to use `Coder`, '
        'or `pydantic-ai-harness[repair-tool-arguments]` to use `RepairToolArguments` on its own.'
    ) from _import_error

from pydantic_ai import RunContext
from pydantic_ai.capabilities import AbstractCapability, RawToolArgs
from pydantic_ai.messages import ToolCallPart
from pydantic_ai.tools import AgentDepsT, ToolDefinition


class RepairToolArguments(AbstractCapability[AgentDepsT]):
    """Repair malformed tool arguments before schema validation.

    Two repairs apply, both on by default and with no options:

    - Malformed JSON is repaired with `json-repair`.
    - A string argument whose schema expects an object or array is decoded when it holds JSON of that
      kind, as some models and hosts send an object-typed `group` argument as a string of JSON.
      Nested fields are decoded through the schema's `properties`, `items` and local `$ref`s. Fields
      typed `string`, untyped fields, and `anyOf`/`oneOf` unions where any branch could take a string
      are left alone. Such a call could never validate, so decoding it cannot break a valid call.

    Valid arguments pass through unchanged. Repairs are heuristic; normal schema validation and
    retries still apply after a repair attempt.
    """

    async def before_tool_validate(
        self,
        ctx: RunContext[AgentDepsT],
        *,
        call: ToolCallPart,
        tool_def: ToolDefinition,
        args: RawToolArgs,
    ) -> RawToolArgs:
        """Repair malformed JSON and JSON-string objects or arrays before normal tool schema validation.

        A repair is also written back to `call`, the part in the run's message history, so later
        requests replay the arguments that ran rather than the malformed ones. The model's original
        arguments and provider item ID are kept in `call.provider_details` when the call has a
        `provider_name`.
        """
        current = _repair_syntax(ctx, args) if isinstance(args, str) else args
        parsed = _load(current)
        if isinstance(parsed, dict):
            schema = tool_def.parameters_json_schema
            try:
                decoded = _decode(parsed, schema, _Schemas(schema.get('$defs', {})))
            except RecursionError:
                decoded = parsed  # Nested deeper than the decoder can walk: validation reports it as it is.
            if decoded is not parsed:
                with ctx.tracer.start_as_current_span('repair_tool_arguments'):
                    current = json.dumps(decoded, ensure_ascii=False) if isinstance(args, str) else decoded
        if current is not args:
            _write_back(call, original=args, repaired=current)
        return current


def _load(args: RawToolArgs) -> object:
    """Parse *args* if it is a JSON string, or `None` if it isn't valid JSON."""
    if not isinstance(args, str):
        return args
    try:
        return json.loads(args)
    except (ValueError, RecursionError):
        return None


def _repair_syntax(ctx: RunContext[Any], args: str) -> str:
    """Repair malformed JSON with `json-repair`, or return *args* if it is valid or can't be repaired."""
    try:
        json.loads(args)
    except (json.JSONDecodeError, RecursionError):
        with ctx.tracer.start_as_current_span('repair_tool_arguments'):
            try:
                return json_repair.repair_json(args, skip_json_loads=True, ensure_ascii=False)
            except (ValueError, RecursionError):
                return args
    return args


@dataclass
class _Schemas:
    """The tool schema's `$defs`, and the effective schema of each schema node, resolved once per call.

    The same node describes every item of an array, so resolving it once keeps a long `$ref` chain from being
    walked again for each item.
    """

    defs: dict[str, Any]
    resolved: dict[int, dict[str, Any] | None] = field(default_factory=dict)

    def effective(self, schema: dict[str, Any]) -> dict[str, Any] | None:
        """The schema that *schema* resolves to, as `_effective_schema` gives it."""
        key = id(schema)
        if key not in self.resolved:
            self.resolved[key] = _effective_schema(schema, self.defs)
        return self.resolved[key]


def _decode(value: Any, schema: dict[str, Any], schemas: _Schemas) -> Any:
    """Decode JSON strings where *schema* expects an object or array, returning *value* itself if nothing changed."""
    node = schemas.effective(schema)
    if node is None:
        return value
    kind = node.get('type')
    if isinstance(value, str) and kind in ('object', 'array'):
        value = _load_kind(value, dict if kind == 'object' else list)
    if isinstance(value, dict) and kind == 'object':
        return _decode_properties(value, node.get('properties', {}), schemas)
    if isinstance(value, list) and kind == 'array' and isinstance(node.get('items'), dict):
        return _decode_items(value, node['items'], schemas)
    return value


def _decode_items(value: list[Any], items_schema: dict[str, Any], schemas: _Schemas) -> list[Any]:
    """Decode the items of an array *value* that *items_schema* describes."""
    items = [_decode(item, items_schema, schemas) for item in value]
    return items if any(new is not old for new, old in zip(items, value)) else value


def _load_kind(value: str, kind: type[dict[str, Any]] | type[list[Any]]) -> Any:
    """Parse the JSON string *value* if it holds a *kind*, else return it as it is."""
    try:
        decoded = json.loads(value)
    except (ValueError, RecursionError):
        return value
    return decoded if isinstance(decoded, kind) else value


def _decode_properties(value: dict[str, Any], properties: dict[str, Any], schemas: _Schemas) -> dict[str, Any]:
    """Decode the fields of an object *value* that *properties* describes."""
    changes = {
        key: new
        for key, sub in properties.items()
        if key in value and (new := _decode(value[key], sub, schemas)) is not value[key]
    }
    return {**value, **changes} if changes else value


def _effective_schema(
    schema: dict[str, Any], defs: dict[str, Any], seen: frozenset[str] = frozenset()
) -> dict[str, Any] | None:
    """Resolve local `$ref`s and unions to the one schema a string may be decoded for, or `None` if unsure.

    A union resolves only when no branch could take a string (typed `string`, or untyped) and exactly
    one branch is an object or array; `null` branches are ignored. *seen* holds the `$ref`s followed on
    the way here, so a schema that refers back to itself is left alone rather than followed forever.
    """
    resolved = _resolve_ref(schema, defs, seen)
    if resolved is None:
        return None
    resolved, seen = resolved
    branches = resolved.get('anyOf', resolved.get('oneOf'))
    if branches is None:
        return resolved
    members = [_effective_schema(branch, defs, seen) if isinstance(branch, dict) else None for branch in branches]
    if any(m is None or m.get('type') in (None, 'string') or isinstance(m['type'], list) for m in members):
        return None
    candidates = [m for m in members if m is not None and m['type'] in ('object', 'array')]
    return candidates[0] if len(candidates) == 1 else None


def _resolve_ref(
    schema: dict[str, Any], defs: dict[str, Any], seen: frozenset[str]
) -> tuple[dict[str, Any], frozenset[str]] | None:
    """Follow local `$ref`s into `$defs`, or return `None` for an unresolvable or cyclic reference.

    Returns the schema reached and *seen* extended with the `$ref`s followed.
    """
    followed = set(seen)
    while (ref := schema.get('$ref')) is not None:
        if ref in followed or not isinstance(target := defs.get(str(ref).removeprefix('#/$defs/')), dict):
            return None
        followed.add(ref)
        schema = cast(dict[str, Any], target)
    return schema, frozenset(followed)


def _write_back(call: ToolCallPart, *, original: RawToolArgs, repaired: RawToolArgs) -> None:
    """Record *repaired* as the arguments of *call* in history, keeping the original where possible.

    The provider item ID is dropped too: OpenAI Responses replays its own stored copy of a call
    that keeps its item ID, so the repaired arguments would never reach the model.
    """
    if call.provider_name is not None:
        details: dict[str, Any] = {'original_args': original}
        if call.id is not None:
            details['original_id'] = call.id
        call.provider_details = {**(call.provider_details or {}), **details}
    call.args = repaired
    call.id = None
