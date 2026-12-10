"""Classification of tool-call argument validation failures.

When a model emits a tool call whose arguments fail Pydantic validation, the shape of the failure is a useful
signal: a payload that is correct except for invented extra keys is a different problem from a wrong value.
[`classify_tool_args_validation_failure`][pydantic_ai._tool_validation.classify_tool_args_validation_failure]
buckets a `ValidationError` into a coarse `kind`, which instrumentation records on the failed call's span.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal

from pydantic import ValidationError

ToolArgsValidationFailureKind = Literal[
    'not_json',
    'unknown_keys_only',
    'type_mismatch_only',
    'missing_required_only',
    'mixed',
]
"""Coarse classification of why a tool call's arguments failed validation.

- `not_json`: the raw arguments string could not be parsed as JSON at all.
- `unknown_keys_only`: every error is an unexpected/extra key: a payload that is otherwise correct but has keys
  the schema doesn't define.
- `type_mismatch_only`: every error is a type/coercion error (no missing or extra keys).
- `missing_required_only`: every error is a missing required field.
- `mixed`: any other combination of the above.
"""


@dataclass(frozen=True)
class ToolArgsValidationFailure:
    """The classified shape of a tool-call argument validation failure."""

    kind: ToolArgsValidationFailureKind
    """The coarse failure category."""

    unknown_keys: tuple[str, ...] = field(default=())
    """The names of the unexpected keys, for a `unknown_keys_only` failure (bounded, deduplicated,
    in first-seen order). Empty for every other `kind`."""


def classify_tool_args_validation_failure(error: ValidationError) -> ToolArgsValidationFailure:
    """Classify a Pydantic `ValidationError` raised while validating tool-call arguments.

    Pure and side-effect-free: it only reads `error.errors()`.
    """
    errors = error.errors(include_url=False, include_context=False)
    if any(err['type'] == 'json_invalid' for err in errors):
        # The whole arguments string was unparsable; no field-level errors are meaningful.
        return ToolArgsValidationFailure(kind='not_json')

    # Anything that isn't an extra or missing key (int_parsing, string_type, list_type, ...) is a type mismatch.
    kind_by_error_type: dict[str, ToolArgsValidationFailureKind] = {
        'extra_forbidden': 'unknown_keys_only',
        'missing': 'missing_required_only',
    }
    kinds: set[ToolArgsValidationFailureKind] = {
        kind_by_error_type.get(err['type'], 'type_mismatch_only') for err in errors
    }
    if len(kinds) != 1:
        return ToolArgsValidationFailure(kind='mixed')
    [kind] = kinds
    if kind != 'unknown_keys_only':
        return ToolArgsValidationFailure(kind=kind)

    # Bounded to keep the telemetry small: the first few invented keys identify the pattern.
    max_unknown_keys = 5
    unknown_keys = tuple(dict.fromkeys(str(err['loc'][-1]) for err in errors if err['loc']))
    return ToolArgsValidationFailure(kind=kind, unknown_keys=unknown_keys[:max_unknown_keys])
