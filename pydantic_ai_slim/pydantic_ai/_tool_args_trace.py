"""Which of a tool call's arguments the capability hooks changed, for the `execute_tool` span.

Every comparison is between two values in the same representation: the raw arguments before and after the
`before_tool_validate` hooks, and the validated arguments as plain validation produced them and as the hooks
left them. The model's JSON is never compared with a validated value, so a value validation converts, a
datetime it re-serializes or a field it ignores is not a change.
"""

from __future__ import annotations

import dataclasses
from collections import deque
from collections.abc import Iterator, Mapping
from typing import Any, Final

from pydantic import BaseModel, JsonValue
from pydantic_core import from_json

from ._instrumentation import safe_to_json, serialize_any
from .messages import ToolCallPart

REDACTED: Final = '[REDACTED]'


class _Changed:
    pass


_CHANGED: Final = _Changed()
_Diff = _Changed | dict[str | int, '_Diff'] | None


class _Opaque:
    """An argument value that is not plain JSON data, kept beside its JSON form.

    The JSON form can be the same for two different values (`SecretStr('a')` and `SecretStr('b')` both serialize
    to `'**********'`, a model's excluded field is left out), so two are the same only when they are one object
    that still serializes the same.
    """

    def __init__(self, value: object, as_json: JsonValue) -> None:
        self._value = value
        self._json = as_json

    def same_as(self, other: _Opaque) -> bool:
        return self._value is other._value and self._json == other._json


class _Struct:
    """A pydantic model or dataclass instance, by type and field values, so an in-place edit of any field shows."""

    def __init__(self, cls: type, fields: dict[str, _Comparable]) -> None:
        self.cls = cls
        self.fields = fields


_Comparable = str | int | float | bool | None | _Opaque | _Struct | list['_Comparable'] | dict[str, '_Comparable']


def _struct_fields(value: Any) -> dict[str, Any] | None:
    """The values a model or dataclass instance holds, including an excluded field and a private attribute."""
    if isinstance(value, BaseModel):
        return {
            **value.__dict__,
            **{f'_extra.{key}': item for key, item in (value.__pydantic_extra__ or {}).items()},
            **(value.__pydantic_private__ or {}),
        }
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        return {field.name: getattr(value, field.name, None) for field in dataclasses.fields(value)}
    return None


def _comparable(value: Any, path: set[int] | None = None) -> _Comparable:
    """`value` as plain data where it is plain data, a `_Struct` for a model or dataclass, else an `_Opaque`.

    A value that changes type counts as changed even when it holds the same text: `'abc'` and `b'abc'` serialize
    alike, but `bytes` is not plain data, so it is an `_Opaque` and never the same as the `str`.

    Two more over-marks are accepted, both in the safe direction: reading a `cached_property` on a model fills
    its `__dict__`, which marks it, and a new but equal `datetime` or `SecretStr` is a different object.
    """
    if value.__class__ in (str, int, float, bool, type(None)):
        return value
    if path is None:
        path = set()
    if id(value) in path:
        return _Opaque(value, '[cycle]')
    path.add(id(value))
    try:
        return _comparable_container(value, path)
    finally:
        path.discard(id(value))


def _comparable_container(value: Any, path: set[int]) -> _Comparable:
    cls = value.__class__
    if cls is dict:
        return {str(key): _comparable(item, path) for key, item in value.items()}
    if cls in (list, tuple):
        return [_comparable(item, path) for item in value]
    if cls in (set, frozenset):
        return [_comparable(item, path) for item in sorted(value, key=repr)]
    if cls is bytes:
        # Immutable, so the object and its length stand for it: encoding a large payload on every snapshot costs milliseconds.
        return _Opaque(value, f'[{len(value)} bytes]')
    items = _struct_fields(value)
    items = _subclass_items(value) if items is None else items
    if items is not None:
        return _Struct(cls, {str(key): _comparable(item, path) for key, item in items.items()})
    if issubclass(cls, Iterator):
        # Serializing a one-shot iterator, such as pydantic's `Iterable[int]` argument, would drain it before the tool runs.
        return _Opaque(value, '[iterator]')
    return _Opaque(value, serialize_any(value))


def _subclass_items(value: Any) -> dict[str, Any] | None:
    """The items of a subclass of a builtin container, such as a `deque`, an `OrderedDict` or a `NamedTuple`.

    Only the builtin containers, never a `str`, a `bytes` or a lazy sequence such as a `range`.
    """
    cls = value.__class__
    if issubclass(cls, Mapping):
        return {str(key): item for key, item in value.items()}
    if issubclass(cls, (list, tuple, deque)):
        return {str(index): item for index, item in enumerate(value)}
    if issubclass(cls, (set, frozenset)):
        return {str(index): item for index, item in enumerate(sorted(value, key=repr))}
    return None


def _snapshot(args: Mapping[str, Any] | None) -> _Comparable:
    """The arguments for comparing. Taking it never raises and never warns, so a call runs as it does without a trace."""
    snapshot: dict[str, _Comparable] = {}
    for key, value in (args or {}).items():
        try:
            snapshot[str(key)] = _comparable(value)
        except Exception:
            # Reading the value failed (a `__repr__` or `Mapping.items` that raises, nesting deeper than the stack),
            # so it stands as a value equal to no other, which marks its key.
            snapshot[str(key)] = _Opaque(object(), None)
    return snapshot


def _json_snapshot(args: Mapping[str, Any] | None) -> JsonValue:
    """The arguments as JSON values, with a string a JSON encoder cannot take left as it is."""
    return {str(key): serialize_any(value) for key, value in (args or {}).items()}


def _model_json(call: ToolCallPart) -> JsonValue:
    """The model's arguments as JSON values: only for a call whose arguments parse."""
    return from_json(call.args or '{}') if isinstance(call.args, str) else _json_snapshot(call.args)


def _raw_snapshot(args: str | dict[str, Any] | None) -> _Comparable | _Changed:
    """The raw arguments for comparing, or `_CHANGED` when they are not JSON."""
    if isinstance(args, str):
        try:
            return _comparable(from_json(args or '{}'))
        except ValueError:
            return _CHANGED
    return _snapshot(args)


def _same_leaf(before: _Comparable, after: _Comparable) -> bool:
    """Equal in type and value, floats by `repr` so `1.0` and `1`, `0.0` and `-0.0`, `inf` and `None` differ."""
    if isinstance(before, _Opaque) or isinstance(after, _Opaque):
        return isinstance(before, _Opaque) and isinstance(after, _Opaque) and before.same_as(after)
    if before.__class__ is not after.__class__:
        return False
    return repr(before) == repr(after) if isinstance(before, float) else before == after


def _diff(before: _Comparable, after: _Comparable) -> _Diff:
    """What changed from `before` to `after`. A key only `after` has is not a change to anything in `before`."""
    if isinstance(before, dict) and isinstance(after, dict):
        return _diff_mapping(before, after)
    if isinstance(before, _Struct) and isinstance(after, _Struct) and before.cls is after.cls:
        return _diff_mapping(before.fields, after.fields) if before.fields.keys() == after.fields.keys() else _CHANGED
    if isinstance(before, list) and isinstance(after, list) and len(before) == len(after):
        indexed = {i: _diff(b, a) for i, (b, a) in enumerate(zip(before, after))}
        return {i: d for i, d in indexed.items() if d is not None} or None
    return None if _same_leaf(before, after) else _CHANGED


def _diff_mapping(before: dict[str, _Comparable], after: dict[str, _Comparable]) -> _Diff:
    keyed = {k: _CHANGED if k not in after else _diff(v, after[k]) for k, v in before.items()}
    return {k: d for k, d in keyed.items() if d is not None} or None


def _lines_up(model: JsonValue, baseline: _Comparable) -> bool:
    """Whether `baseline` has every value `model` shows at the same place, so a position in one names it in the other."""
    if model == REDACTED:
        return True
    if isinstance(baseline, _Struct):
        baseline = baseline.fields
    if isinstance(model, dict):
        return isinstance(baseline, dict) and all(
            v == REDACTED or (k in baseline and _lines_up(v, baseline[k])) for k, v in model.items()
        )
    if isinstance(model, list):
        return isinstance(baseline, list) and len(model) == len(baseline) and all(map(_lines_up, model, baseline))
    return _same_leaf(model, baseline)


def _project_mapping(
    model: dict[str, JsonValue],
    diff: dict[str | int, _Diff],
    baseline: dict[str, _Comparable],
    *,
    parameters: bool,
    lined_up: bool,
) -> JsonValue:
    """Mark each changed key, and each other key that may be where a changed value came from.

    That is a key the baseline lacks, and, except among the tool's own `parameters`, one whose sent value is not the
    baseline's, as when a model validator moves it to the changed key. Parameters are left out so a converted one,
    such as a date, is not marked whenever a hook changes another.
    """
    return {
        k: _project(v, diff[k], baseline.get(k), lined_up=lined_up)
        if k in diff
        else (v if k in baseline and (parameters or lined_up or _lines_up(v, baseline[k])) else REDACTED)
        for k, v in model.items()
    }


def _project(
    model: JsonValue, diff: _Diff, baseline: _Comparable, *, parameters: bool = False, lined_up: bool = False
) -> JsonValue:
    """The model's value with `'[REDACTED]'` wherever `diff`, a change to `baseline`, touches it.

    `baseline` is in the validated representation and `model` is what the model sent, so their keys and values can
    differ (an alias, an ignored or moved field, a conversion), which `_project_mapping` marks beside a change.

    A change inside a list is found by position. A set, or a validator that sorts, moves the items, so unless they
    line up with the model's, the whole list is marked. `lined_up` says an enclosing list already checked that.
    """
    if diff is None:
        return model
    if isinstance(diff, _Changed):
        return REDACTED
    if isinstance(model, dict) and isinstance(baseline, dict):
        return _project_mapping(model, diff, baseline, parameters=parameters, lined_up=lined_up)
    if isinstance(model, list) and isinstance(baseline, list) and (lined_up or _lines_up(model, baseline)):
        return [_project(m, diff.get(i), b, lined_up=True) for i, (m, b) in enumerate(zip(model, baseline))]
    return REDACTED


def _unwrap_single_parameter(masked: JsonValue, baseline: _Comparable, diff: _Diff) -> tuple[_Comparable, _Diff]:
    """A tool with a single model parameter receives the model's arguments under its name: look inside it."""
    if isinstance(baseline, dict) and isinstance(masked, dict) and len(baseline) == 1:
        [(key, value)] = baseline.items()
        fields = value.fields if isinstance(value, _Struct) else value
        if isinstance(fields, dict) and key not in masked:
            return fields, diff.get(key) if isinstance(diff, dict) else diff
    return baseline, diff


class ToolArgsTrace:
    """One tool call's arguments at each point `ToolManager` hands them to, or gets them back from, the hooks."""

    def __init__(self, *, validation_hooks: bool) -> None:
        self._validation_hooks = validation_hooks
        self._raw: _Comparable | _Changed | None = None
        self._baseline: _Comparable | None = None
        self._left: _Comparable | None = None
        self._live: dict[str, Any] | None = None
        self._handed_over = False

    def raw_validated(self, raw_args: str | dict[str, Any]) -> None:
        """`raw_args` is what the `before_tool_validate` hooks left for validation."""
        self._baseline = None
        if not self._validation_hooks:
            # `_raw_diff` returns None without reading `_raw` in this case, so the snapshot would be thrown away.
            return
        self._raw = _raw_snapshot(raw_args)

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

    def _raw_diff(self, model: _Comparable | _Changed) -> _Diff:
        """What the `before_tool_validate` hooks changed in `call.args` as it is now, so a change a hook wrote back counts."""
        if not self._validation_hooks:
            return None
        if isinstance(model, _Changed) or isinstance(self._raw, _Changed) or self._raw is None:
            return None if self._raw == model else _CHANGED
        return _diff(model, self._raw)

    def masked_rejected_arguments(self, call: ToolCallPart) -> str:
        """The model's arguments as JSON for a call validation rejected, marking what a `before_tool_validate` hook changed.

        Validation gave no arguments to compare, so only the raw comparison applies.
        """
        if not self._validation_hooks:
            return call.args_as_json_str()
        model = _raw_snapshot(call.args)
        raw_diff = self._raw_diff(model)
        if raw_diff is None:
            return call.args_as_json_str()
        if isinstance(model, _Changed):
            return safe_to_json(REDACTED).decode()
        return safe_to_json(_project(_model_json(call), raw_diff, model, parameters=True)).decode()

    def masked_arguments(self, call: ToolCallPart) -> str:
        """The model's arguments as JSON, with `'[REDACTED]'` for each value a hook changed or removed."""
        left = self._left if self._handed_over or self._live is None else _snapshot(self._live)
        validated_diff = _CHANGED if self._baseline is None or left is None else _diff(self._baseline, left)
        if not self._validation_hooks and validated_diff is None:
            return call.args_as_json_str()
        model = _raw_snapshot(call.args)
        raw_diff = self._raw_diff(model)
        if raw_diff is None and validated_diff is None:
            return call.args_as_json_str()
        if isinstance(model, _Changed):
            return safe_to_json(REDACTED).decode()
        masked = _project(_model_json(call), raw_diff, model, parameters=True)
        baseline, validated_diff = _unwrap_single_parameter(masked, self._baseline, validated_diff)
        # Unwrapping a single model parameter leaves its fields, which are not the tool's parameters.
        parameters = baseline is self._baseline
        return safe_to_json(_project(masked, validated_diff, baseline, parameters=parameters)).decode()
