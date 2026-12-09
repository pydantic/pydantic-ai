"""Unit tests for the tool-call argument validation-failure classifier.

These are unit tests rather than VCR/public-API tests: the classifier is a small pure
function whose branches (unknown keys / type mismatch / missing / mixed / unparsable JSON)
can't be reliably or exhaustively provoked through a real provider, and its output is
definitory internal behavior that the instrumentation layer depends on, so it's worth
pinning directly against drift.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import pytest
from pydantic import BaseModel, ConfigDict, TypeAdapter, ValidationError

from pydantic_ai._tool_validation import (
    ToolArgsValidationFailure,
    classify_tool_args_validation_failure,
)


class _Args(BaseModel):
    model_config = ConfigDict(extra='forbid')

    a: int
    b: str


_args_ta = TypeAdapter(_Args)
_nested_ta = TypeAdapter(dict[str, _Args])


def _validation_error(validate: Callable[[Any], object], value: Any) -> ValidationError:
    with pytest.raises(ValidationError) as exc_info:
        validate(value)
    return exc_info.value


def test_unknown_keys_only():
    error = _validation_error(_args_ta.validate_python, {'a': 1, 'b': 'x', 'bogus': 2, 'other': 3})
    assert classify_tool_args_validation_failure(error) == ToolArgsValidationFailure(
        kind='unknown_keys_only', unknown_keys=('bogus', 'other')
    )


def test_unknown_keys_are_bounded():
    # Nine distinct extra keys; only the first five are recorded, in first-seen order.
    payload = {'a': 1, 'b': 'x', **{f'k{i}': i for i in range(9)}}
    error = _validation_error(_args_ta.validate_python, payload)
    failure = classify_tool_args_validation_failure(error)
    assert failure.kind == 'unknown_keys_only'
    assert failure.unknown_keys == ('k0', 'k1', 'k2', 'k3', 'k4')


def test_nested_unknown_key_uses_leaf_name():
    error = _validation_error(_nested_ta.validate_python, {'entry': {'a': 1, 'b': 'x', 'bogus': 2}})
    assert classify_tool_args_validation_failure(error) == ToolArgsValidationFailure(
        kind='unknown_keys_only', unknown_keys=('bogus',)
    )


def test_repeated_leaf_key_across_nested_objects_is_deduplicated():
    # Two sibling objects each carry an extra key with the same leaf name; it's recorded once.
    error = _validation_error(
        _nested_ta.validate_python, {'e1': {'a': 1, 'b': 'x', 'bogus': 2}, 'e2': {'a': 1, 'b': 'x', 'bogus': 3}}
    )
    assert classify_tool_args_validation_failure(error) == ToolArgsValidationFailure(
        kind='unknown_keys_only', unknown_keys=('bogus',)
    )


def test_type_mismatch_only():
    error = _validation_error(_args_ta.validate_python, {'a': 'not-an-int', 'b': 'x'})
    assert classify_tool_args_validation_failure(error) == ToolArgsValidationFailure(kind='type_mismatch_only')


def test_missing_required():
    error = _validation_error(_args_ta.validate_python, {'a': 1})
    assert classify_tool_args_validation_failure(error) == ToolArgsValidationFailure(kind='missing_required')


def test_mixed_missing_and_unknown():
    error = _validation_error(_args_ta.validate_python, {'bogus': 2})
    assert classify_tool_args_validation_failure(error) == ToolArgsValidationFailure(kind='mixed')


def test_mixed_type_and_unknown():
    error = _validation_error(_args_ta.validate_python, {'a': 'not-an-int', 'b': 'x', 'bogus': 2})
    assert classify_tool_args_validation_failure(error) == ToolArgsValidationFailure(kind='mixed')


@pytest.mark.parametrize('raw', ['{not valid json', '', 'null-ish {'])
def test_not_json(raw: str):
    error = _validation_error(_args_ta.validate_json, raw)
    assert classify_tool_args_validation_failure(error) == ToolArgsValidationFailure(kind='not_json')


def test_unknown_key_error_without_a_location():
    """An args validator can raise a hand-built `extra_forbidden` error with no `loc`; it still classifies."""
    error = ValidationError.from_exception_data('args', [{'type': 'extra_forbidden', 'loc': (), 'input': 1}])
    assert classify_tool_args_validation_failure(error) == ToolArgsValidationFailure(kind='unknown_keys_only')
