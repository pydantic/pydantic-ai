"""Tests for `tests/sys_modules_snapshot_guard.py`."""

from __future__ import annotations as _annotations

import importlib
import sys
import threading
from pathlib import Path

import pytest
from _pytest import pytester

from . import sys_modules_snapshot_guard


def test_the_suite_runs_with_the_plugin(request: pytest.FixtureRequest) -> None:
    assert request.config.pluginmanager.has_plugin(sys_modules_snapshot_guard.PLUGIN_NAME)


def test_an_import_in_another_thread_does_not_break_the_restore(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A thread an earlier test left running can import while `pytester` scans `sys.modules` (#19477).

    `preserve` runs inside the scan, so importing from it puts the other thread's import there every time.
    """
    (tmp_path / 'imported_mid_scan.py').write_text('', encoding='utf-8')
    monkeypatch.syspath_prepend(tmp_path)  # pyright: ignore[reportUnknownMemberType]

    def preserve(name: str) -> bool:
        if 'imported_mid_scan' not in sys.modules:
            thread = threading.Thread(target=importlib.import_module, args=('imported_mid_scan',))
            thread.start()
            thread.join()
        return name == 'kept_by_preserve'

    snapshot = pytester.SysModulesSnapshot(preserve=preserve)
    kept = sys.modules['kept_by_preserve'] = type(sys)('kept_by_preserve')
    monkeypatch.setitem(sys.modules, 'dropped_by_restore', type(sys)('dropped_by_restore'))

    snapshot.restore()

    assert sys.modules.pop('kept_by_preserve') is kept
    assert 'dropped_by_restore' not in sys.modules
