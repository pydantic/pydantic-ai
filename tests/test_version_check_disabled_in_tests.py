"""Ensure the test suite never calls the live version-check endpoint by default."""

from __future__ import annotations

import os
from typing import Any

import pytest

import pydantic_ai._version_check as _version_check


def test_version_check_disabled_by_default_in_tests(monkeypatch: pytest.MonkeyPatch) -> None:
    def fail_if_called(*args: Any, **kwargs: Any) -> Any:
        raise AssertionError(f'Unexpected request to live version-check endpoint: {args!r}, {kwargs!r}')

    monkeypatch.setattr(_version_check.httpx2, 'get', fail_if_called)

    assert os.environ.get('PYDANTIC_AI_NO_VERSION_CHECK') == '1'
    assert _version_check.version_check_enabled() is False
    assert _version_check.read_cache() is None
    assert _version_check.start_version_check({'checked_at': 0.0, 'latest': {}}) is None
    assert _version_check.claim_due_check() is None
