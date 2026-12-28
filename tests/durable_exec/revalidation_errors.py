"""Shared by the tests of the errors raised when arguments are validated again in a durable unit."""

from __future__ import annotations

import re

from pydantic import ValidationError


def text_without_url_version(error: ValidationError) -> str:
    """`str(error)`, whose documentation links name the installed Pydantic version."""
    return re.sub(r'(errors\.pydantic\.dev)/[\d.]+/', r'\1/VERSION/', str(error))


def upper_once(value: str) -> str:
    """A validator that rejects its own output, so a value fails the second time it's validated."""
    if value.isupper():
        raise ValueError('already normalized')
    return value.upper()


def assert_holds_no_input(error: ValidationError) -> None:
    assert 'input_value' not in str(error)
    assert 'secret' not in str(error).lower().replace('secret_key', '')
    assert [detail['input'] for detail in error.errors()] == ['[not shown]'] * error.error_count()
    assert (error.__cause__, error.__context__) == (None, None)
