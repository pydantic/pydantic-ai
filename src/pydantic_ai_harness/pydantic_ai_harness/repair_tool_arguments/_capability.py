"""Repair malformed JSON before tool schema validation."""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any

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


@dataclass
class RepairToolArguments(AbstractCapability[AgentDepsT]):
    """Repair malformed JSON tool arguments with `json-repair`.

    Valid JSON and parsed arguments pass through unchanged, except that a field whose
    schema expects an object or array and whose value is a string containing JSON of
    that type is decoded, since some models and hosts send object arguments that way.
    Repairs are heuristic; normal schema validation and retries still apply after a
    repair attempt.
    """

    async def before_tool_validate(
        self,
        ctx: RunContext[AgentDepsT],
        *,
        call: ToolCallPart,
        tool_def: ToolDefinition,
        args: RawToolArgs,
    ) -> RawToolArgs:
        """Repair malformed JSON arguments before normal tool schema validation.

        A repair is also written back to `call`, the part in the run's message history, so later
        requests replay the arguments that ran rather than the malformed ones. The model's original
        arguments and provider item ID are kept in `call.provider_details` when the call has a
        `provider_name`.
        """
        schema = tool_def.parameters_json_schema
        if isinstance(args, dict):
            decoded = _decode_json_strings(args, schema, schema)
            if decoded is args:
                return args
            original = json.dumps(args, ensure_ascii=False)
            _write_back(call, original=original, repaired=decoded)
            return decoded
        try:
            parsed: Any = json.loads(args)
        except (ValueError, RecursionError):  # also integers past the digit limit
            with ctx.tracer.start_as_current_span('repair_tool_arguments'):
                try:
                    repaired = json_repair.repair_json(args, skip_json_loads=True, ensure_ascii=False)
                except (ValueError, RecursionError):
                    return args
            try:
                parsed = json.loads(repaired)
            except ValueError:  # pragma: no cover - repair_json returns valid JSON
                parsed = None
            decoded = _decode_json_strings(parsed, schema, schema)
            if decoded is not parsed:
                repaired = json.dumps(decoded, ensure_ascii=False)
            _write_back(call, original=args, repaired=repaired)
            return repaired
        decoded = _decode_json_strings(parsed, schema, schema)
        if decoded is parsed:
            return args
        repaired = json.dumps(decoded, ensure_ascii=False)
        _write_back(call, original=args, repaired=repaired)
        return repaired


def _decode_json_strings(value: Any, schema: Any, root: dict[str, Any]) -> Any:
    """Decode string values that hold JSON where *schema* expects an object or array.

    Returns *value* itself when nothing changed, so callers can tell a repair from a
    pass-through by identity. A schema that also allows a string (`anyOf` with a
    `string` branch, or a `type` list containing `'string'`) leaves the value alone,
    since the string may be intended.
    """
    if not isinstance(schema, dict):
        return value
    if isinstance(schema.get('$ref'), str):
        return _decode_json_strings(value, _resolve_ref(schema['$ref'], root), root)
    branches = schema.get('anyOf') or schema.get('oneOf')
    if isinstance(branches, list):
        return _decode_against_branches(value, branches, root)
    types = schema.get('type')
    types = types if isinstance(types, list) else [types]
    if isinstance(value, str):
        return _decode_json_string(value, types, schema, root)
    if isinstance(value, dict):
        properties = schema.get('properties')
        properties = properties if isinstance(properties, dict) else {}
        additional = schema.get('additionalProperties')
        changed: dict[str, Any] | None = None
        for key, item in value.items():
            item_schema = properties.get(key, additional)
            decoded_item = _decode_json_strings(item, item_schema, root)
            if decoded_item is not item:
                changed = changed if changed is not None else dict(value)
                changed[key] = decoded_item
        return changed if changed is not None else value
    if isinstance(value, list):
        item_schema = schema.get('items')
        changed_items: list[Any] | None = None
        for index, item in enumerate(value):
            decoded_item = _decode_json_strings(item, item_schema, root)
            if decoded_item is not item:
                if changed_items is None:
                    changed_items = list(value)
                changed_items[index] = decoded_item
        return changed_items if changed_items is not None else value
    return value


def _decode_json_string(
    value: str,
    types: list[Any],
    schema: dict[str, Any],
    root: dict[str, Any],
) -> Any:
    if 'string' in types:
        return value
    for expected, python_type in (('object', dict), ('array', list)):
        if expected in types:
            try:
                decoded: Any = json.loads(value)
            except (ValueError, RecursionError):
                return value
            if isinstance(decoded, python_type):
                return _decode_json_strings(decoded, schema, root)
            return value
    return value


def _decode_against_branches(
    value: Any,
    branches: list[Any],
    root: dict[str, Any],
) -> Any:
    """Decode *value* against the one branch that expects an object or array, if any.

    A `string` branch means the string may be intended, so the value is left alone.
    """
    resolved = [
        _resolve_ref(branch['$ref'], root)
        if isinstance(branch, dict) and isinstance(branch.get('$ref'), str)
        else branch
        for branch in branches
    ]
    branch_types: list[Any] = []
    for branch in resolved:
        branch_types.append(branch.get('type') if isinstance(branch, dict) else None)
    if 'string' in branch_types:
        return value
    for branch, branch_type in zip(resolved, branch_types):
        if branch_type in ('object', 'array'):
            return _decode_json_strings(value, branch, root)
    return value


def _resolve_ref(ref: str, root: dict[str, Any]) -> Any:
    """Resolve a local `#/$defs/...` or `#/definitions/...` reference against *root*."""
    node: Any = root
    for part in ref.removeprefix('#/').split('/'):
        if not isinstance(node, dict) or part not in node:
            return None
        node = node[part]
    return node


def _write_back(
    call: ToolCallPart,
    *,
    original: str,
    repaired: str | dict[str, Any],
) -> None:
    """Record *repaired* as the arguments of *call* in history, keeping the original where possible.

    The provider item ID is dropped too: OpenAI Responses replays its own stored copy of a call
    that keeps its item ID, so the repaired arguments would never reach the model.
    """
    if call.provider_name is not None:
        details = {'original_args': original}
        if call.id is not None:
            details['original_id'] = call.id
        call.provider_details = {**(call.provider_details or {}), **details}
    call.args = repaired
    call.id = None
