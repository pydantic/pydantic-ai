"""Tests for `tests/import_writer_probe.py`.

They install the probe against a fresh `pytester` config, so the suite's own finder never records these tests'
imports as cross-test ones.
"""

from __future__ import annotations as _annotations

import _thread
import importlib
import importlib.util
import os
import shutil
import sys
import threading
import traceback
from collections import deque
from collections.abc import Callable
from io import StringIO
from pathlib import Path
from types import FrameType, ModuleType

import pytest
from _pytest.pytester import SysModulesSnapshot

from tests._timeouts import READINESS_WAIT_TIMEOUT

from . import import_writer_probe as probe

pytest_plugins = ['pytester']


def _unown(patch: pytest.MonkeyPatch) -> None:
    """Make `patch` leave no records directory set or owned, no finder installed and an empty load buffer.

    The suite's finder is filtered out of a replacement `sys.meta_path` list, never removed from the original
    list in place, so undoing the patch restores the suite's list with its finder still installed.
    """
    suite_finder = probe._finder  # pyright: ignore[reportPrivateUsage]
    patch.setattr(sys, 'meta_path', [finder for finder in sys.meta_path if finder is not suite_finder])
    patch.delenv(probe.RECORDS_ENV, raising=False)
    patch.setattr(probe._records_directory, '_owner', None)  # pyright: ignore[reportPrivateUsage]
    patch.setattr(probe._records_directory, '_directory', None)  # pyright: ignore[reportPrivateUsage]
    patch.setattr(probe, '_finder', None)
    patch.setattr(probe, '_loads', deque[probe._Load](maxlen=64))  # pyright: ignore[reportPrivateUsage]


@pytest.fixture
def unowned(monkeypatch: pytest.MonkeyPatch) -> None:
    _unown(monkeypatch)


def test_the_suite_runs_with_the_plugin(request: pytest.FixtureRequest) -> None:
    assert request.config.pluginmanager.has_plugin(probe.PLUGIN_NAME)
    assert probe._finder in sys.meta_path  # pyright: ignore[reportPrivateUsage]


def _generated_module(tmp_path: Path, name: str) -> None:
    (tmp_path / f'{name}.py').write_text('VALUE = 1\n', encoding='utf-8')


def _scan_raiser(tmp_path: Path) -> ModuleType:
    """A module at a `_pytest/pytester.py` path whose functions raise the scan errors, as `SysModulesSnapshot.restore` does."""
    directory = tmp_path / '_pytest'
    directory.mkdir(exist_ok=True)
    path = directory / 'pytester.py'
    path.write_text(
        'def raise_keys_changed():\n'
        "    raise RuntimeError('dictionary keys changed during iteration')\n"
        'def raise_size_changed():\n'
        "    raise RuntimeError('dictionary changed size during iteration')\n"
        'def raise_other():\n'
        "    raise RuntimeError('a different runtime error')\n"
        'def raise_value():\n'
        "    raise ValueError('dictionary keys changed during iteration')\n"
        'def runpytest_inprocess(importer):\n'
        '    return importer()\n',
        encoding='utf-8',
    )
    spec = importlib.util.spec_from_file_location('probe_scan_raiser', path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _report(node: pytest.Item, func: Callable[[], None]) -> None:
    call = pytest.CallInfo[None].from_call(func, when='teardown')
    probe.pytest_runtest_makereport(node, call)


@pytest.mark.usefixtures('unowned')
def test_the_finder_notes_only_off_main_thread_loads(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    finder = probe._LoadFinder()  # pyright: ignore[reportPrivateUsage]
    monkeypatch.setattr(sys, 'meta_path', [finder, *sys.meta_path])
    monkeypatch.setattr(sys, 'path', [str(tmp_path), *sys.path])
    _generated_module(tmp_path, 'probe_main_module')
    _generated_module(tmp_path, 'probe_thread_module')

    assert finder.find_spec('probe_main_module') is None
    importlib.import_module('probe_main_module')

    thread = threading.Thread(target=importlib.import_module, args=('probe_thread_module',), name='ProbeThread')
    thread.start()
    thread.join()
    entries = [entry for entry in probe._loads if entry[2] in {'probe_main_module', 'probe_thread_module'}]  # pyright: ignore[reportPrivateUsage]
    [(loaded_at, phase, module, thread_name, _calling)] = entries
    assert loaded_at > 0
    assert phase.startswith('tests/test_import_writer_probe.py::test_the_finder_notes_only_off_main_thread_loads')
    assert module == 'probe_thread_module'
    assert thread_name == 'ProbeThread'


@pytest.mark.usefixtures('unowned')
def test_the_finder_notes_main_thread_loads_under_pytester(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, request: pytest.FixtureRequest, pytester: pytest.Pytester
) -> None:
    """The real `SysModulesSnapshot.restore` scan, with a preserve callback that imports mid-scan, records the load.

    The callback's import inserts into `sys.modules` while `restore` iterates it, so `restore` raises the
    flake's own error before it clears anything. The main-thread load outside any `pytester` frame is covered
    by `test_the_finder_notes_only_off_main_thread_loads`.
    """
    config = pytester.parseconfig()
    probe.pytest_configure(config)
    monkeypatch.setattr(sys, 'path', [str(tmp_path), *sys.path])
    _generated_module(tmp_path, 'probe_main_guarded_module')

    def preserve_importing(key: str) -> bool:
        importlib.import_module('probe_main_guarded_module')
        return True

    try:
        snapshot = SysModulesSnapshot(preserve_importing)
        with pytest.raises(RuntimeError, match='dictionary changed size during iteration'):
            snapshot.restore()
        [entry] = [item for item in probe._loads if item[2] == 'probe_main_guarded_module']  # pyright: ignore[reportPrivateUsage]
        assert entry[3] == 'main thread'
        assert [frame[2] for frame in entry[4]] == ['preserve_importing', 'import_module']
        _report(request.node, _scan_raiser(tmp_path).raise_keys_changed)
        [record] = probe._records_directory.records(config)  # pyright: ignore[reportPrivateUsage]
        assert '`main thread` started loading `probe_main_guarded_module`' in record
        assert 'in preserve_importing' in record
    finally:
        sys.modules.pop('probe_main_guarded_module', None)
        probe.pytest_unconfigure(config)


@pytest.mark.usefixtures('unowned')
def test_the_finder_ignores_main_thread_loads_under_other_pytester_frames(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A main-thread load under a non-`restore` `pytester` frame is not buffered, so inner runs cannot dilute the buffer."""
    finder = probe._LoadFinder()  # pyright: ignore[reportPrivateUsage]
    monkeypatch.setattr(sys, 'meta_path', [finder, *sys.meta_path])
    monkeypatch.setattr(sys, 'path', [str(tmp_path), *sys.path])
    _generated_module(tmp_path, 'probe_inner_run_module')

    def import_as_finalizer() -> None:
        importlib.import_module('probe_inner_run_module')

    _scan_raiser(tmp_path).runpytest_inprocess(import_as_finalizer)
    assert [item for item in probe._loads if item[2] == 'probe_inner_run_module'] == []  # pyright: ignore[reportPrivateUsage]


@pytest.mark.usefixtures('unowned')
def test_the_finder_never_fails_the_import_when_noting_fails(monkeypatch: pytest.MonkeyPatch) -> None:
    def broken_enumerate() -> list[threading.Thread]:
        raise RuntimeError('noted badly')

    monkeypatch.setattr(probe, '_main_ident', -1)
    monkeypatch.setattr(threading, 'enumerate', broken_enumerate)
    assert probe._LoadFinder().find_spec('probe_anything') is None  # pyright: ignore[reportPrivateUsage]
    assert list(probe._loads) == []  # pyright: ignore[reportPrivateUsage]


@pytest.mark.usefixtures('unowned')
def test_makereport_ignores_every_failure_but_the_pytester_scan(
    tmp_path: Path, request: pytest.FixtureRequest, pytester: pytest.Pytester
) -> None:
    config = pytester.parseconfig()
    probe.pytest_configure(config)
    raiser = _scan_raiser(tmp_path)

    _report(request.node, lambda: None)
    _report(request.node, raiser.raise_value)
    _report(request.node, raiser.raise_other)

    def raise_keys_changed() -> None:
        raise RuntimeError('dictionary keys changed during iteration')

    # The same message from outside `pytester` is not the scan error, and records nothing.
    _report(request.node, raise_keys_changed)
    assert probe._records_directory.records(config) == []  # pyright: ignore[reportPrivateUsage]
    probe.pytest_unconfigure(config)


def _import_holding(holder: ModuleType) -> None:
    importlib.import_module('probe_slow_module')
    holder.DONE.set()


@pytest.mark.usefixtures('unowned')
def test_a_thread_held_mid_import_is_named_when_the_scan_error_fires(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, request: pytest.FixtureRequest, pytester: pytest.Pytester
) -> None:
    """Positive control: a thread started outside `threading` (so `threading` never names it) imports a slow module.

    The module's top level waits on an event, so the thread sits inside `importlib._bootstrap` loading it while
    the failure is reported, as it would be while `SysModulesSnapshot.restore` scans. The event that releases it
    is set by the importing call returning, so the import's own bookkeeping has finished before the test proceeds.
    """
    config = pytester.parseconfig()
    probe.pytest_configure(config)
    (tmp_path / 'probe_holder.py').write_text(
        'import threading\nSTARTED = threading.Event()\nRELEASE = threading.Event()\nDONE = threading.Event()\n',
        encoding='utf-8',
    )
    (tmp_path / 'probe_slow_module.py').write_text(
        'import probe_holder\nprobe_holder.STARTED.set()\nprobe_holder.RELEASE.wait()\n',
        encoding='utf-8',
    )
    monkeypatch.setattr(sys, 'path', [str(tmp_path), *sys.path])
    holder = importlib.import_module('probe_holder')
    ident = _thread.start_new_thread(_import_holding, (holder,))
    assert holder.STARTED.wait(READINESS_WAIT_TIMEOUT)
    try:
        _report(request.node, _scan_raiser(tmp_path).raise_keys_changed)
        [record] = probe._records_directory.records(config)  # pyright: ignore[reportPrivateUsage]
        assert (
            f'Thread `unknown origin` (ident {ident}) inside `importlib._bootstrap` loading `probe_slow_module`:'
            in record
        )
        assert '`unknown origin` started loading `probe_slow_module`' in record
        assert '_import_holding' in record
    finally:
        holder.RELEASE.set()
        assert holder.DONE.wait(READINESS_WAIT_TIMEOUT)
        probe.pytest_unconfigure(config)


@pytest.mark.usefixtures('unowned')
def test_a_thread_that_finished_importing_is_named_from_the_buffer(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, request: pytest.FixtureRequest, pytester: pytest.Pytester
) -> None:
    """The writer whose load finished during the scan is gone by the report, so the buffered calling frames name it."""
    config = pytester.parseconfig()
    probe.pytest_configure(config)
    monkeypatch.setattr(sys, 'path', [str(tmp_path), *sys.path])
    _generated_module(tmp_path, 'probe_finished_module')

    def import_finished() -> None:
        importlib.import_module('probe_finished_module')

    thread = threading.Thread(target=import_finished, name='FinishedProbeThread')
    thread.start()
    thread.join()
    try:
        _report(request.node, _scan_raiser(tmp_path).raise_keys_changed)
        [record] = probe._records_directory.records(config)  # pyright: ignore[reportPrivateUsage]
        assert '`FinishedProbeThread` started loading `probe_finished_module`' in record
        assert 'in import_finished' in record
    finally:
        probe.pytest_unconfigure(config)


@pytest.mark.usefixtures('unowned')
def test_an_idle_thread_is_named_without_an_importlib_suffix(
    tmp_path: Path, request: pytest.FixtureRequest, pytester: pytest.Pytester
) -> None:
    config = pytester.parseconfig()
    probe.pytest_configure(config)
    release = threading.Event()
    thread = threading.Thread(target=release.wait, name='IdleProbeThread')
    thread.start()
    try:
        _report(request.node, _scan_raiser(tmp_path).raise_size_changed)
        [record] = probe._records_directory.records(config)  # pyright: ignore[reportPrivateUsage]
        [line] = [entry for entry in record.splitlines() if 'IdleProbeThread' in entry]
        assert line == f'Thread `IdleProbeThread` (ident {thread.ident}):'
    finally:
        release.set()
        thread.join()
        probe.pytest_unconfigure(config)


@pytest.mark.usefixtures('unowned')
def test_a_failure_to_build_the_record_still_writes_one(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, request: pytest.FixtureRequest, pytester: pytest.Pytester
) -> None:
    config = pytester.parseconfig()
    probe.pytest_configure(config)

    def broken_text(nodeid: str, when: str, message: str) -> str:
        raise RuntimeError('text boom')

    monkeypatch.setattr(probe, '_failure_text', broken_text)
    try:
        _report(request.node, _scan_raiser(tmp_path).raise_keys_changed)
        [record] = probe._records_directory.records(config)  # pyright: ignore[reportPrivateUsage]
        assert 'failed to build its record' in record
        assert 'text boom' in record
    finally:
        probe.pytest_unconfigure(config)


def test_loading_module_outside_importlib() -> None:
    frame: FrameType = sys._getframe(0)  # pyright: ignore[reportPrivateUsage]
    assert probe._loading_module(list(traceback.walk_stack(frame))) is None  # pyright: ignore[reportPrivateUsage]


@pytest.mark.usefixtures('unowned')
def test_loading_module_from_a_finder_frame(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    captured: list[str | None] = []

    class _CapturingFinder:
        def find_spec(self, fullname: str, path: object = None, target: object = None) -> None:
            frames = list(traceback.walk_stack(sys._current_frames()[threading.get_ident()]))  # pyright: ignore[reportPrivateUsage]
            captured.append(probe._loading_module(frames))  # pyright: ignore[reportPrivateUsage]
            return None

    monkeypatch.setattr(sys, 'meta_path', [_CapturingFinder(), *sys.meta_path])
    monkeypatch.setattr(sys, 'path', [str(tmp_path), *sys.path])
    _generated_module(tmp_path, 'probe_finder_module')
    importlib.import_module('probe_finder_module')
    assert 'probe_finder_module' in captured


def test_the_finder_is_still_installed_after_the_meta_path_patches() -> None:
    with pytest.MonkeyPatch.context() as patch:
        _unown(patch)
        patch.setattr(sys, 'meta_path', [probe._LoadFinder(), *sys.meta_path])  # pyright: ignore[reportPrivateUsage]
    assert probe._finder in sys.meta_path  # pyright: ignore[reportPrivateUsage]


@pytest.mark.usefixtures('unowned')
def test_installs_the_finder_once_and_the_owner_removes_it(pytester: pytest.Pytester) -> None:
    config = pytester.parseconfig()
    probe.pytest_configure(config)
    probe.pytest_configure(config)

    finders = [finder for finder in sys.meta_path if isinstance(finder, probe._LoadFinder)]  # pyright: ignore[reportPrivateUsage]
    assert len(finders) == 1
    directory = Path(os.environ[probe.RECORDS_ENV])

    probe.pytest_unconfigure(config)
    assert not any(isinstance(finder, probe._LoadFinder) for finder in sys.meta_path)  # pyright: ignore[reportPrivateUsage]
    assert not directory.exists()
    assert probe.RECORDS_ENV not in os.environ


@pytest.mark.usefixtures('unowned')
def test_unconfigure_tolerates_a_finder_already_removed(
    pytester: pytest.Pytester, monkeypatch: pytest.MonkeyPatch
) -> None:
    config = pytester.parseconfig()
    probe.pytest_configure(config)
    finder = probe._finder  # pyright: ignore[reportPrivateUsage]
    assert finder is not None
    sys.meta_path.remove(finder)
    probe.pytest_unconfigure(config)

    config = pytester.parseconfig()
    probe.pytest_configure(config)
    monkeypatch.setattr(probe, '_finder', None)
    probe.pytest_unconfigure(config)


@pytest.mark.usefixtures('unowned')
def test_only_the_run_that_created_the_directory_lists_and_removes_it(pytester: pytest.Pytester) -> None:
    owner, nested = pytester.parseconfig(), pytester.parseconfig()
    probe.pytest_configure(owner)
    directory = Path(probe._records_directory.claim(nested))  # pyright: ignore[reportPrivateUsage]
    probe._records_directory.write('a record')  # pyright: ignore[reportPrivateUsage]

    assert probe._records_directory.records(owner) == ['a record']  # pyright: ignore[reportPrivateUsage]
    assert probe._records_directory.records(nested) == []  # pyright: ignore[reportPrivateUsage]

    output = StringIO()
    probe.pytest_terminal_summary(pytest.TerminalReporter(owner, output), owner)
    assert 'A background thread imported during a teardown (#19477)' in output.getvalue()
    assert 'a record' in output.getvalue()

    nested_output = StringIO()
    probe.pytest_terminal_summary(pytest.TerminalReporter(nested, nested_output), nested)
    assert nested_output.getvalue() == ''

    probe.pytest_unconfigure(nested)
    assert directory.exists()
    probe.pytest_unconfigure(owner)
    assert not directory.exists()
    assert probe.RECORDS_ENV not in os.environ


@pytest.mark.usefixtures('unowned')
def test_a_write_to_a_removed_directory_does_not_raise(pytester: pytest.Pytester) -> None:
    config = pytester.parseconfig()
    directory = Path(probe._records_directory.claim(config))  # pyright: ignore[reportPrivateUsage]
    shutil.rmtree(directory)
    probe._records_directory.write('lost')  # pyright: ignore[reportPrivateUsage]
    probe.pytest_unconfigure(config)
