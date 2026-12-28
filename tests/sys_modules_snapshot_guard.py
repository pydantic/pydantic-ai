"""Lets `pytester` restore `sys.modules` while another thread imports.

Registered by `tests/conftest.py`.

`pytester` restores `sys.modules` after each test that uses it, and after each in-process run. To keep the modules
it preserves, `SysModulesSnapshot.restore` iterates the live dict, so an import landing in another thread mid-scan
fails the test with `RuntimeError: dictionary keys changed during iteration`, or `dictionary changed size`. Such a
thread can outlive the test that started it: Prefect's log worker imports lazily when it logs (#19477).
"""

from __future__ import annotations as _annotations

import sys
from collections.abc import Callable

import pytest
from _pytest import pytester

PLUGIN_NAME = 'pydantic_ai_sys_modules_snapshot_guard'

_PATCH_KEY = pytest.StashKey[pytest.MonkeyPatch]()


class _CopyingSnapshot(pytester.SysModulesSnapshot):
    """A `SysModulesSnapshot` that looks for the modules to preserve in a copy of `sys.modules`."""

    def __init__(self, preserve: Callable[[str], bool] | None = None) -> None:
        # Without a `preserve` of its own, the base `restore` never iterates `sys.modules`.
        super().__init__()
        self._preserve_module = preserve

    def restore(self) -> None:
        preserve = self._preserve_module
        # `dict.copy` takes the whole dict at once, so no import can change it part way.
        preserved = {name: module for name, module in sys.modules.copy().items() if preserve and preserve(name)}
        super().restore()
        sys.modules.update(preserved)


def pytest_configure(config: pytest.Config) -> None:
    config.stash[_PATCH_KEY] = patch = pytest.MonkeyPatch()
    patch.setattr(pytester, 'SysModulesSnapshot', _CopyingSnapshot)


def pytest_unconfigure(config: pytest.Config) -> None:
    config.stash[_PATCH_KEY].undo()
