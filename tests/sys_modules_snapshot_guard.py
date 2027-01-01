"""Restores `sys.modules` for `pytester` in place, so other threads keep finding the loaded modules.

Registered by `tests/conftest.py`.

`pytester` restores `sys.modules` after each test that uses it, and after each in-process run.
`SysModulesSnapshot.restore` iterates the live dict to keep the modules it preserves, then empties it and refills it.
A thread that imports in the empty window loads already-loaded modules again, and changes the dict under the next
scan: `RuntimeError: dictionary keys changed during iteration`. Such a thread can outlive the test that started it,
such as Prefect's log worker, which imports when it logs (#19477). The guard therefore updates `sys.modules` from
the saved copy, then removes the rest, and never empties it.
"""

from __future__ import annotations as _annotations

import sys
from collections.abc import Callable

import pytest
from _pytest import pytester

PLUGIN_NAME = 'pydantic_ai_sys_modules_snapshot_guard'

_PATCH_KEY = pytest.StashKey[pytest.MonkeyPatch]()


class _InPlaceSnapshot(pytester.SysModulesSnapshot):
    """A `SysModulesSnapshot` whose restore never removes a module it keeps, nor iterates the live `sys.modules`.

    A module imported after `restore` has copied `sys.modules` stays loaded.
    """

    def __init__(self, preserve: Callable[[str], bool] | None = None) -> None:
        super().__init__()
        self._preserve_module = preserve
        self._saved_modules = sys.modules.copy()

    def restore(self) -> None:
        preserve = self._preserve_module
        # `dict.copy` takes the whole dict at once, so no import can change it part way.
        current = sys.modules.copy()
        preserved = {name: module for name, module in current.items() if preserve and preserve(name)}
        restored = self._saved_modules | preserved
        stale = current.keys() - restored.keys()
        # Drop the copy before the pops, so it can't keep a removed module alive past `restore`. Otherwise
        # `test_restore_never_empties_sys_modules` would pass even if `restore` emptied `sys.modules`.
        del current
        sys.modules.update(restored)
        for name in stale:
            sys.modules.pop(name, None)


def pytest_configure(config: pytest.Config) -> None:
    config.stash[_PATCH_KEY] = patch = pytest.MonkeyPatch()
    patch.setattr(pytester, 'SysModulesSnapshot', _InPlaceSnapshot)


def pytest_unconfigure(config: pytest.Config) -> None:
    config.stash[_PATCH_KEY].undo()
