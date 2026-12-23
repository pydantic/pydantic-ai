"""Reports which thread imports while a test's teardown scans `sys.modules`.

Registered by `tests/conftest.py`. Tracks https://github.com/pydantic/pydantic-ai/issues/19477 and
https://github.com/pydantic/pydantic-ai/issues/18347: a `pytester` test's teardown errors with
`dictionary keys changed during iteration` (or `dictionary changed size during iteration`) when an import lands
in another thread while pytester's `SysModulesSnapshot.restore` scans `sys.modules`.

A `sys.meta_path` finder at the front of the path notes every module load made off the main thread into a short
in-memory buffer (with the calling frames outside `importlib._bootstrap`), plus main-thread loads made under
`SysModulesSnapshot.restore`'s scan — a GC finalizer importing inline during the scan is the one main-thread
writer that can land mid-scan — then returns `None` so the next finder loads
the module as usual. When a test phase fails with either `RuntimeError` raised in `pytester`, the plugin writes
one record: every live non-main thread with its full stack, whether it is inside `importlib._bootstrap` and
which module it is loading, plus the buffered loads. The controller
lists records in a terminal-summary section; a run with no such failure prints nothing. It never fails a test
or warns, since the suite turns warnings into errors: the failures it explains are intermittent, and this makes
any CI run where one happens show what imported. Remove this plugin and its registration in `tests/conftest.py`
together with the fix for https://github.com/pydantic/pydantic-ai/issues/19477.
"""

from __future__ import annotations as _annotations

import os
import sys
import threading
import time
import traceback
from collections import deque
from collections.abc import Iterable, Sequence
from contextlib import suppress
from types import FrameType, ModuleType

import pytest

from .io_reinit_probe import RecordsDirectory

PLUGIN_NAME = 'pydantic_ai_import_writer_probe'

RECORDS_ENV = 'PYDANTIC_AI_IMPORT_WRITER_RECORDS'
"""The directory the records go to, set by the controller so the `pytest-xdist` workers it starts inherit it."""

_records_directory = RecordsDirectory(RECORDS_ENV, 'pydantic-ai-import-writer-')

_FAILURES = frozenset({'dictionary keys changed during iteration', 'dictionary changed size during iteration'})
"""The `RuntimeError` messages `SysModulesSnapshot.restore` raises when an import lands mid-scan."""

_Load = tuple[float, str, str, str, tuple[tuple[str, int, str], ...]]
"""One buffered load: (monotonic time, test phase, module, thread name, calling frames outside `importlib._bootstrap`)."""

_loads: deque[_Load] = deque(maxlen=64)

_finder: _LoadFinder | None = None
"""The installed finder, while it's at the front of `sys.meta_path`."""

_main_ident = threading.get_ident()


class _LoadFinder:
    """Notes each off-main-thread load, and each main-thread load under a `pytester` frame, then declines."""

    def find_spec(self, fullname: str, path: Sequence[str] | None = None, target: ModuleType | None = None) -> None:
        with suppress(Exception):
            ident = threading.get_ident()
            phase = os.environ.get('PYTEST_CURRENT_TEST', 'outside a test')
            if ident == _main_ident:
                # A GC finalizer importing inline during `SysModulesSnapshot.restore`'s scan lands mid-scan on
                # this thread, so note main-thread loads only under that scan. The scan iterates in a generator
                # expression under `restore`, so the first `pytester` frame on the stack is rarely `restore`
                # itself: walk the contiguous `pytester` run and buffer if any frame in it is a `restore` frame.
                # Loads under other `pytester` frames (every import inside an inner `runpytest_inprocess`
                # session) would fill the buffer and push out the off-main-thread loads.
                calling: list[tuple[str, int, str]] = []
                frame = sys._getframe(1)  # pyright: ignore[reportPrivateUsage]
                in_pytester_run = False
                under_restore = False
                while frame is not None:
                    filename = frame.f_code.co_filename.replace('\\', '/')
                    if filename.endswith('_pytest/pytester.py'):
                        in_pytester_run = True
                        under_restore = under_restore or frame.f_code.co_name == 'restore'
                    elif in_pytester_run:
                        break
                    elif not _is_bootstrap(frame):
                        calling.append((filename, frame.f_lineno, frame.f_code.co_name))
                    frame = frame.f_back
                if under_restore:
                    calling.reverse()
                    _loads.append((time.monotonic(), phase, fullname, 'main thread', tuple(calling)))
            else:
                names = {thread.ident: thread.name for thread in threading.enumerate()}
                calling = []
                frame = sys._getframe(1)  # pyright: ignore[reportPrivateUsage]
                while frame is not None:
                    if not _is_bootstrap(frame):
                        calling.append((frame.f_code.co_filename, frame.f_lineno, frame.f_code.co_name))
                    frame = frame.f_back
                calling.reverse()
                _loads.append((time.monotonic(), phase, fullname, names.get(ident, 'unknown origin'), tuple(calling)))
        return None


def _is_bootstrap(frame: FrameType) -> bool:
    filename = frame.f_code.co_filename.replace('\\', '/')
    return filename.endswith('importlib/_bootstrap.py') or filename == '<frozen importlib._bootstrap>'


def _loading_module(frames: Iterable[tuple[FrameType, int]]) -> str | None:
    """The module the innermost `importlib._bootstrap` frame in `frames` (innermost first) is loading, if any."""
    for frame, _ in frames:
        if not _is_bootstrap(frame):
            continue
        spec = frame.f_locals.get('spec')
        name = getattr(spec, 'name', None) if spec is not None else None
        if isinstance(name, str) and name:
            return name
        for key in ('fullname', 'name'):
            name = frame.f_locals.get(key)
            if isinstance(name, str) and name:
                return name
    return None


def _failure_text(nodeid: str, when: str, message: str) -> str:
    now = time.monotonic()
    names = {thread.ident: thread.name for thread in threading.enumerate()}
    lines = [f'`{message}` at {when} of {nodeid} (pid {os.getpid()}, t={now:.3f}):']
    for ident, frame in sorted(sys._current_frames().items()):  # pyright: ignore[reportPrivateUsage]
        if ident == _main_ident:
            continue
        module = _loading_module(list(traceback.walk_stack(frame)))
        label = names.get(ident, 'unknown origin')
        suffix = f' inside `importlib._bootstrap` loading `{module}`' if module else ''
        lines.append(f'Thread `{label}` (ident {ident}){suffix}:')
        lines.extend(entry.rstrip('\n') for entry in traceback.format_stack(frame))
    lines.append('Recent loads:')
    for loaded_at, phase, module, thread_name, calling in list(_loads):
        lines.append(f'- `{thread_name}` started loading `{module}` during {phase} ({now - loaded_at:.3f}s before):')
        lines.extend(f'  File "{filename}", line {lineno}, in {function}' for filename, lineno, function in calling)
    return '\n'.join(lines) + '\n'


def _is_pytester_failure(excinfo: pytest.ExceptionInfo[BaseException]) -> bool:
    """Whether `excinfo` was raised in `pytester`, where `SysModulesSnapshot.restore` scans `sys.modules`."""
    tb = excinfo.tb
    while tb.tb_next is not None:
        tb = tb.tb_next
    return tb.tb_frame.f_code.co_filename.replace('\\', '/').endswith('_pytest/pytester.py')


def pytest_configure(config: pytest.Config) -> None:
    """Put the load finder at the front of `sys.meta_path`, once per process."""
    global _finder
    if _finder is not None:
        return
    _records_directory.claim(config)
    _finder = _LoadFinder()
    sys.meta_path.insert(0, _finder)


def pytest_unconfigure(config: pytest.Config) -> None:
    global _finder
    if not _records_directory.release(config):
        return
    # A later run in this interpreter claims a directory of its own, and installs the finder again for it.
    if _finder is not None:
        with suppress(ValueError):
            sys.meta_path.remove(_finder)
        _finder = None


def pytest_runtest_makereport(item: pytest.Item, call: pytest.CallInfo[None]) -> None:
    with suppress(Exception):
        if call.excinfo is None:
            return
        value = call.excinfo.value
        if not isinstance(value, RuntimeError) or str(value) not in _FAILURES:
            return
        if not _is_pytester_failure(call.excinfo):
            return
        try:
            text = _failure_text(item.nodeid, call.when, str(value))
        except Exception as error:
            text = f'failed to build its record for {item.nodeid}: {error!r}\n'
        _records_directory.write(text)


def pytest_terminal_summary(terminalreporter: pytest.TerminalReporter, config: pytest.Config) -> None:
    if found := _records_directory.records(config):
        terminalreporter.section('A background thread imported during a teardown (#19477)', yellow=True)
        for record in found:
            terminalreporter.write_line(record)
