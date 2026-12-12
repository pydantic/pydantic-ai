"""Which of a tool call's arguments the capability hooks changed, for the `execute_tool` span.

Every comparison is between two values in the same representation: the raw arguments before and after the
`before_tool_validate` hooks, and the validated arguments as plain validation produced them and as the hooks
left them. The model's JSON is never compared with a validated value, so a value validation converts, a
datetime it re-serializes or a field it ignores is not a change.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any, Final

from pydantic import JsonValue
from pydantic_core import from_json

from ._instrumentation import safe_to_json, serialize_any
from .messages import ToolCallPart

REDACTED: Final = '[REDACTED]'


class _Changed:
    pass


_CHANGED: Final = _Changed()
_Diff = _Changed | dict[str | int, '_Diff'] | None


def _snapshot(args: Mapping[str, Any] | None) -> JsonValue:
    """The arguments as JSON values, with one a JSON encoder cannot take as its text, without encoding and parsing."""
    return {str(key): serialize_any(value) for key, value in (args or {}).items()}


def _raw_snapshot(args: str | dict[str, Any] | None) -> JsonValue | _Changed:
    """The raw arguments as a JSON value, or `_CHANGED` when they are not JSON."""
    if isinstance(args, str):
        try:
            return from_json(args or '{}')
        except ValueError:
            return _CHANGED
    return _snapshot(args)


def _same_json_value(before: JsonValue, after: JsonValue) -> bool:
    return isinstance(before, bool) == isinstance(after, bool) and before == after


def _diff(before: JsonValue, after: JsonValue) -> _Diff:
    """What changed from `before` to `after`. A key only `after` has is not a change to anything in `before`."""
    if isinstance(before, dict) and isinstance(after, dict):
        keyed = {k: _CHANGED if k not in after else _diff(v, after[k]) for k, v in before.items()}
        return {k: d for k, d in keyed.items() if d is not None} or None
    if isinstance(before, list) and isinstance(after, list) and len(before) == len(after):
        indexed = {i: _diff(b, a) for i, (b, a) in enumerate(zip(before, after))}
        return {i: d for i, d in indexed.items() if d is not None} or None
    return None if _same_json_value(before, after) else _CHANGED


def _project_mapping(
    model: dict[str, JsonValue], diff: dict[str | int, _Diff], baseline: dict[str, JsonValue]
) -> JsonValue:
    """Mark each changed key, and every model key the baseline lacks: it may be the one a changed key came from."""
    return {
        k: _project(v, diff[k], baseline.get(k)) if k in diff else (v if k in baseline else REDACTED)
        for k, v in model.items()
    }


def _project(model: JsonValue, diff: _Diff, baseline: JsonValue) -> JsonValue:
    """The model's value with `'[REDACTED]'` wherever `diff`, a change to `baseline`, touches it.

    `baseline` is in the validated representation and `model` is what the model sent, so their keys can differ
    (an alias, an ignored field), so in a mapping with a change the model's keys that `baseline` does not have are
    marked too: a changed key the model did not send may have come from any of them.
    """
    if diff is None:
        return model
    if isinstance(diff, _Changed):
        return REDACTED
    if isinstance(model, dict) and isinstance(baseline, dict):
        return _project_mapping(model, diff, baseline)
    if isinstance(model, list) and isinstance(baseline, list) and len(model) == len(baseline):
        return [_project(m, diff.get(i), b) for i, (m, b) in enumerate(zip(model, baseline))]
    return REDACTED


def _unwrap_single_parameter(masked: JsonValue, baseline: JsonValue, diff: _Diff) -> tuple[JsonValue, _Diff]:
    """A tool with a single model parameter receives the model's arguments under its name: look inside it."""
    if isinstance(baseline, dict) and isinstance(masked, dict) and len(baseline) == 1:
        [(key, value)] = baseline.items()
        if isinstance(value, dict) and key not in masked:
            return value, diff.get(key) if isinstance(diff, dict) else diff
    return baseline, diff


class ToolArgsTrace:
    """One tool call's arguments at each point `ToolManager` hands them to, or gets them back from, the hooks."""

    def __init__(self, *, validation_hooks: bool) -> None:
        self._validation_hooks = validation_hooks
        self._raw: JsonValue | _Changed | None = None
        self._baseline: JsonValue | None = None
        self._left: JsonValue | None = None
        self._live: dict[str, Any] | None = None
        self._handed_over = False

    def raw_validated(self, raw_args: str | dict[str, Any]) -> None:
        """`raw_args` is what the `before_tool_validate` hooks left for validation."""
        self._raw = _raw_snapshot(raw_args)
        self._baseline = None

    def validated(self, args: dict[str, Any]) -> None:
        """`args` is what plain validation produced, before any hook saw it."""
        self._baseline = _snapshot(args)

    def hooks_validated(self, args: dict[str, Any] | None) -> None:
        """`args` is what the validation hooks left."""
        self._left = _snapshot(args)

    def executing(self, args: dict[str, Any], *, handed_over: bool = False) -> None:
        """`args` is what the execute hooks have left so far; `handed_over` once the tool is about to get them."""
        if not self._validation_hooks and self._baseline is None:
            self._baseline = _snapshot(args)
        self._live = args
        if handed_over:
            # Serialized now: the tool can mutate a list or dict it received.
            self._left, self._handed_over = _snapshot(args), True

    def _raw_diff(self, model: JsonValue | _Changed) -> _Diff:
        """What the `before_tool_validate` hooks changed in `call.args` as it is now, so a change a hook wrote back counts."""
        if not self._validation_hooks:
            return None
        if isinstance(model, _Changed) or isinstance(self._raw, _Changed) or self._raw is None:
            return None if self._raw == model else _CHANGED
        return _diff(model, self._raw)

    def masked_arguments(self, call: ToolCallPart) -> str:
        """The model's arguments as JSON, with `'[REDACTED]'` for each value a hook changed or removed."""
        model = _raw_snapshot(call.args)
        raw_diff = self._raw_diff(model)
        left = self._left if self._handed_over or self._live is None else _snapshot(self._live)
        validated_diff = _CHANGED if self._baseline is None or left is None else _diff(self._baseline, left)
        if raw_diff is None and validated_diff is None:
            return call.args_as_json_str()
        if isinstance(model, _Changed):
            return safe_to_json(REDACTED).decode()
        masked = _project(model, raw_diff, model)
        baseline, validated_diff = _unwrap_single_parameter(masked, self._baseline, validated_diff)
        return safe_to_json(_project(masked, validated_diff, baseline)).decode()
