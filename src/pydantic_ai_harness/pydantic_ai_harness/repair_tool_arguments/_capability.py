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

from pydantic import ValidationError
from pydantic_core import from_json, to_json

from pydantic_ai import RunContext
from pydantic_ai._utils import is_str_dict
from pydantic_ai.capabilities import AbstractCapability, RawToolArgs, ValidatedToolArgs, WrapToolValidateHandler
from pydantic_ai.messages import ToolCallPart
from pydantic_ai.tools import AgentDepsT, ToolDefinition


@dataclass
class RepairToolArguments(AbstractCapability[AgentDepsT]):
    """Repair malformed tool arguments before schema validation.

    Two repairs apply, both on by default and with no options:

    - Malformed JSON is repaired with `json-repair`.
    - A string argument whose schema expects an object or array is decoded when it holds JSON of that
      kind, as some models and hosts send an object-typed `group` argument as a string of JSON.
      Nested fields are decoded through the schema's `properties`, `items` and local `$ref`s. Fields
      typed `string`, untyped fields, and `anyOf`/`oneOf` unions where any branch could take a string
      are left alone. This runs only once the arguments as sent fail validation, so a call that validates is
      never changed, including one to a tool that doesn't check its schema.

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
        """Repair malformed JSON before normal tool schema validation.

        A repair is also written back to `call`, the part in the run's message history, so later
        requests replay the arguments that ran rather than the malformed ones. The model's original
        arguments and provider item ID are kept in `call.provider_details` when the call has a
        `provider_name`.
        """
        if not isinstance(args, str):
            return args
        repaired = _repair_syntax(ctx, args)
        if repaired is not args:
            _write_back(call, original=args, repaired=repaired)
        return repaired

    async def wrap_tool_validate(
        self,
        ctx: RunContext[AgentDepsT],
        *,
        call: ToolCallPart,
        tool_def: ToolDefinition,
        args: RawToolArgs,
        handler: WrapToolValidateHandler,
    ) -> ValidatedToolArgs:
        """Validate again with JSON-string objects and arrays decoded, only when the arguments as sent fail.

        A call that validates is never changed, whatever its tool checks. The decoded arguments are written back to
        `call` once they validate, unless an outer hook supplied *args*, which then aren't the model's to rewrite.
        """
        # Each stage gets its own copy of the arguments, so equal content, not identity, says they're the model's.
        model_args = call.args if call.args is not None and args == call.args else None
        try:
            return await handler(args)
        except ValidationError as error:
            # The lifecycle wrote the model's own arguments back with any syntax repair, so decode those rather than
            # repair the same text again.
            source = call.args if model_args is not None and call.args is not None else args
            decoded = _decoded(ctx, tool_def, source)
            if decoded is None:
                raise
            try:
                validated = await handler(decoded)
            except ValidationError:
                raise error from None
            if model_args is not None:
                _write_back(call, original=model_args, repaired=decoded)
            return validated


def _serialized(decoded: object) -> str:
    """*decoded* as the JSON text of the arguments, raising `ValueError` if history couldn't carry it.

    History is serialized by Pydantic, whose depth limit is lower than the decoder's: an object and a JSON string
    inside it can each be shallow enough while together they aren't. `1e400` decodes to `inf`, which JSON can't carry.
    A value JSON has no type for, like `bytes` an earlier hook put in the arguments, raises `TypeError`.
    """
    to_json(decoded)
    return json.dumps(decoded, ensure_ascii=False, allow_nan=False)


def _decoded(ctx: RunContext[Any], tool_def: ToolDefinition, args: RawToolArgs) -> RawToolArgs | None:
    """*args* with JSON-string objects and arrays decoded where the schema expects them, or `None` if none are."""
    parsed = _load(_repair_syntax(ctx, args) if isinstance(args, str) else args)
    if not is_str_dict(parsed):
        return None
    schema = tool_def.parameters_json_schema
    try:
        decoded = _decode(parsed, schema, _Schemas(schema.get('$defs', {})))
        if decoded is parsed:
            return None
        text = _serialized(decoded)
    # Left as they are: arguments nested deeper than the decoder can walk, decoded arguments history can't carry,
    # and a client-supplied schema whose nodes aren't the shapes JSON Schema gives them, like `"properties": null`.
    except (ValueError, RecursionError, TypeError, AttributeError):
        return None
    with ctx.tracer.start_as_current_span('repair_tool_arguments'):
        return text if isinstance(args, str) else decoded


def _load(args: RawToolArgs) -> object:
    """Parse *args* if it is a JSON string, or `None` if it isn't valid JSON."""
    if not isinstance(args, str):
        return args
    try:
        return from_json(args)  # unlike `json.loads`, rejects lone surrogates, which `json.dumps` couldn't write back
    except ValueError:
        return None


def _repair_syntax(ctx: RunContext[Any], args: str) -> str:
    """Repair malformed JSON with `json-repair`, or return *args* if it is valid or can't be repaired."""
    try:
        json.loads(args)
    except (ValueError, RecursionError):  # also integers past the digit limit
        with ctx.tracer.start_as_current_span('repair_tool_arguments'):
            try:
                return json_repair.repair_json(args, skip_json_loads=True, ensure_ascii=False)
            except (ValueError, RecursionError):
                return args
    return args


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
    """Parse the JSON string *value* if it holds a *kind*, else return it as it is."""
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
