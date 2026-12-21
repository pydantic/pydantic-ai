"""Reports where the built-in `_io` module is created again during a test run, on Python 3.11.

Registered by `tests/conftest.py`. Tracks the flake in https://github.com/pydantic/pydantic-ai/issues/19269.

On Python 3.11, `_io` keeps its `UnsupportedOperation` class in interpreter-wide module state, and the import system
creates the module again whenever something imports `_io` while it's missing from the active `sys.modules`. The new
module's class replaces the old one for every existing `BytesIO`, so code that catches `io.UnsupportedOperation`, like
PIL saving an image to a `BytesIO`, misses what `fileno()` raises from then on: the error names the class
`importlib._bootstrap.UnsupportedOperation`. Python 3.12 made `_io` keep its state per module, so it isn't affected.

This plugin records the stack and the running test of every later creation of `_io`, and lists them in a section at the
end of the run. It never fails a test or warns, since the suite turns warnings into errors: the failure it explains is
intermittent, and this makes any CI run where it happens show what caused it. Each `pytest-xdist` worker writes its
records to a directory the controller creates, and the controller lists them.
"""

from __future__ import annotations as _annotations

import os
import shutil
import sys
import tempfile
import traceback
from contextlib import suppress
from itertools import count
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest

PLUGIN_NAME = 'pydantic_ai_io_reinit_probe'

_RECORDS_ENV = 'PYDANTIC_AI_IO_REINIT_RECORDS'
"""The directory the records go to, set by the controller so the `pytest-xdist` workers it starts inherit it."""

_record_numbers = count()

_owner: tuple[pytest.Config, str] | None = None
"""The run that created the records directory, and the directory: the controller, or a run without `pytest-xdist`."""

_installed = False


def _record(directory: str) -> None:  # pragma: lax no cover
    test = os.environ.get('PYTEST_CURRENT_TEST', 'outside a test')
    stack = ''.join(traceback.format_stack()[:-2])
    path = Path(directory) / f'{os.getpid()}-{next(_record_numbers)}.txt'
    path.write_text(f'`_io` created again during {test} (pid {os.getpid()}):\n{stack}', encoding='utf-8')


def _install(directory: str) -> None:  # pragma: lax no cover
    import _imp

    create_builtin = _imp.create_builtin

    def recording_create_builtin(spec: Any, /) -> ModuleType:
        if getattr(spec, 'name', None) == '_io':
            # A probe that can't write its record must not fail the import it observes.
            with suppress(Exception):
                _record(directory)
        return create_builtin(spec)

    _imp.create_builtin = recording_create_builtin


def pytest_configure(config: pytest.Config) -> None:
    global _owner, _installed
    if sys.version_info >= (3, 12):  # pragma: lax no cover
        return
    directory = os.environ.get(_RECORDS_ENV)  # pragma: lax no cover
    if directory is None:  # pragma: lax no cover
        # Only the process that creates the directory lists and removes it: a nested pytest run inherits the variable,
        # and removing the directory there would lose records its parent hasn't listed yet.
        directory = os.environ[_RECORDS_ENV] = tempfile.mkdtemp(prefix='pydantic-ai-io-reinit-')
        _owner = (config, directory)
    if not _installed:  # pragma: lax no cover
        _installed = True
        _install(directory)


def pytest_unconfigure(config: pytest.Config) -> None:
    if _owner is not None and _owner[0] is config:  # pragma: lax no cover
        shutil.rmtree(_owner[1], ignore_errors=True)


def pytest_terminal_summary(terminalreporter: pytest.TerminalReporter, config: pytest.Config) -> None:
    if _owner is None or _owner[0] is not config:
        return
    records = sorted(Path(_owner[1]).glob('*.txt'))  # pragma: lax no cover
    if records:  # pragma: lax no cover
        terminalreporter.section('`_io` was created again (#19269)', yellow=True)
        for record in records:
            terminalreporter.write_line(record.read_text(encoding='utf-8'))
