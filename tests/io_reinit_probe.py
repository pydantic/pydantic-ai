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
from collections.abc import Callable
from contextlib import suppress
from importlib.machinery import ModuleSpec
from itertools import count
from pathlib import Path
from types import ModuleType
from typing import Protocol

import pytest

PLUGIN_NAME = 'pydantic_ai_io_reinit_probe'

RECORDS_ENV = 'PYDANTIC_AI_IO_REINIT_RECORDS'
"""The directory the records go to, set by the controller so the `pytest-xdist` workers it starts inherit it."""

_record_numbers = count()

_owner: tuple[pytest.Config, str] | None = None
"""The run that created the records directory, and the directory: the controller, or a run without `pytest-xdist`."""

class CreatesBuiltins(Protocol):
    """What `install` patches: the `_imp` module, or a stand-in for it in the probe's own tests."""

    create_builtin: Callable[[ModuleSpec], ModuleType]


_installed: tuple[CreatesBuiltins, Callable[[ModuleSpec], ModuleType]] | None = None
"""Where the wrapper is installed and the `create_builtin` it replaced, while it's installed."""


def recording(
    create_builtin: Callable[[ModuleSpec], ModuleType], directory: str
) -> Callable[[ModuleSpec], ModuleType]:
    """Wrap `_imp.create_builtin` to write a record to `directory` whenever it creates `_io`."""

    def recording_create_builtin(spec: ModuleSpec, /) -> ModuleType:
        if spec.name == '_io':
            # A probe that can't write its record must not fail the import it observes.
            with suppress(Exception):
                test = os.environ.get('PYTEST_CURRENT_TEST', 'outside a test')
                stack = ''.join(traceback.format_stack()[:-1])
                path = Path(directory) / f'{os.getpid()}-{next(_record_numbers)}.txt'
                path.write_text(f'`_io` created again during {test} (pid {os.getpid()}):\n{stack}', encoding='utf-8')
        return create_builtin(spec)

    return recording_create_builtin


def claim_records_directory(config: pytest.Config) -> str:
    """The records directory, created and owned by `config`'s run unless an outer run already set one.

    Only the run that creates it lists and removes it: a nested pytest run inherits the variable, and removing the
    directory there would lose records its parent hasn't listed yet.
    """
    global _owner
    directory = os.environ.get(RECORDS_ENV)
    if directory is None:
        directory = os.environ[RECORDS_ENV] = tempfile.mkdtemp(prefix='pydantic-ai-io-reinit-')
        _owner = (config, directory)
    return directory


def records(config: pytest.Config) -> list[str]:
    """The records in the directory `config`'s run owns, or none when it doesn't own one."""
    if _owner is None or _owner[0] is not config:
        return []
    return [path.read_text(encoding='utf-8') for path in sorted(Path(_owner[1]).glob('*.txt'))]


def install(config: pytest.Config, imp: CreatesBuiltins) -> None:
    """Wrap `imp.create_builtin` to record `_io` creations for `config`'s run, once per process."""
    global _installed
    if _installed is not None:
        return
    original = imp.create_builtin
    _installed = (imp, original)
    imp.create_builtin = recording(original, claim_records_directory(config))


def pytest_configure(config: pytest.Config) -> None:
    if sys.version_info < (3, 12):  # pragma: lax no cover
        import _imp

        install(config, _imp)


def pytest_unconfigure(config: pytest.Config) -> None:
    global _installed
    if _owner is None or _owner[0] is not config:
        return
    shutil.rmtree(_owner[1], ignore_errors=True)
    # A later run in this interpreter creates a directory of its own, and installs the wrapper again for it.
    os.environ.pop(RECORDS_ENV, None)
    if _installed is not None:
        imp, original = _installed
        imp.create_builtin = original
        _installed = None


def pytest_terminal_summary(terminalreporter: pytest.TerminalReporter, config: pytest.Config) -> None:
    if found := records(config):
        terminalreporter.section('`_io` was created again (#19269)', yellow=True)
        for record in found:
            terminalreporter.write_line(record)
