"""Tests for `tests/io_reinit_probe.py`.

They call the probe's pieces with a stub in place of `_imp.create_builtin`: creating `_io` again for real would replace
the class `BytesIO` raises for the rest of this worker on Python 3.11, which is the failure the probe tracks.
"""

from __future__ import annotations as _annotations

import _imp
import os
import sys
from collections.abc import Callable
from dataclasses import dataclass
from importlib.machinery import ModuleSpec
from io import StringIO
from pathlib import Path
from types import ModuleType

import pytest

from . import io_reinit_probe

pytest_plugins = ['pytester']


@dataclass
class _Imp:
    """Stands in for the `_imp` module, so installing the probe in a test never touches the real one."""

    create_builtin: Callable[[ModuleSpec], ModuleType]


class _CreateBuiltin:
    """Stands in for `_imp.create_builtin`, recording the specs it's called with."""

    def __init__(self) -> None:
        self.specs: list[str] = []

    def __call__(self, spec: ModuleSpec, /) -> ModuleType:
        self.specs.append(spec.name)
        return ModuleType(spec.name)


@pytest.fixture
def unowned(monkeypatch: pytest.MonkeyPatch) -> None:
    """No records directory set or owned and no wrapper installed, as at the start of an outer run.

    Restored afterwards, so a test's `pytest_unconfigure` can't uninstall the probe this suite runs with.
    """
    monkeypatch.delenv(io_reinit_probe.RECORDS_ENV, raising=False)
    monkeypatch.setattr(io_reinit_probe._records_directory, '_owner', None)  # pyright: ignore[reportPrivateUsage]
    monkeypatch.setattr(io_reinit_probe._records_directory, '_directory', None)  # pyright: ignore[reportPrivateUsage]
    monkeypatch.setattr(io_reinit_probe, '_installed', None)


def test_the_suite_runs_with_the_plugin(request: pytest.FixtureRequest) -> None:
    assert request.config.pluginmanager.has_plugin(io_reinit_probe.PLUGIN_NAME)
    # Its `pytest_configure` installed the wrapper on the real `_imp`, on exactly the versions `_io` can be re-created.
    installed = io_reinit_probe._installed  # pyright: ignore[reportPrivateUsage]
    assert (installed is not None and installed[0] is _imp) == (sys.version_info < (3, 12))


@pytest.mark.usefixtures('unowned')
def test_installs_the_wrapper_once_and_the_owner_restores_it(pytester: pytest.Pytester) -> None:
    config = pytester.parseconfig()
    create_builtin = _CreateBuiltin()
    imp = _Imp(create_builtin)

    io_reinit_probe.install(config, imp)
    io_reinit_probe.install(config, imp)
    imp.create_builtin(ModuleSpec('_io', None))

    assert create_builtin.specs == ['_io']
    # Installed once, so one creation writes one record.
    assert len(io_reinit_probe._records_directory.records(config)) == 1  # pyright: ignore[reportPrivateUsage]
    io_reinit_probe.pytest_unconfigure(config)
    assert imp.create_builtin is create_builtin


def test_records_an_io_creation_with_the_running_test() -> None:
    create_builtin = _CreateBuiltin()
    written: list[str] = []

    module = io_reinit_probe.recording(create_builtin, written.append)(ModuleSpec('_io', None))

    assert module.__name__ == '_io'
    assert create_builtin.specs == ['_io']
    [text] = written
    assert text.startswith('`_io` created again during tests/test_io_reinit_probe.py::')
    assert 'test_records_an_io_creation_with_the_running_test' in text


def test_does_not_record_other_modules() -> None:
    create_builtin = _CreateBuiltin()
    written: list[str] = []

    io_reinit_probe.recording(create_builtin, written.append)(ModuleSpec('_json', None))

    assert create_builtin.specs == ['_json']
    assert written == []


def test_a_record_it_cannot_write_does_not_fail_the_import() -> None:
    create_builtin = _CreateBuiltin()

    def unwritable(text: str) -> None:
        raise OSError('missing directory')

    module = io_reinit_probe.recording(create_builtin, unwritable)(ModuleSpec('_io', None))

    assert module.__name__ == '_io'
    assert create_builtin.specs == ['_io']


@pytest.mark.usefixtures('unowned')
def test_only_the_run_that_created_the_directory_lists_and_removes_it(pytester: pytest.Pytester) -> None:
    owner, nested = pytester.parseconfig(), pytester.parseconfig()
    directory = Path(io_reinit_probe._records_directory.claim(owner))  # pyright: ignore[reportPrivateUsage]
    # A nested run inherits the directory, but doesn't own it.
    assert io_reinit_probe._records_directory.claim(nested) == str(directory)  # pyright: ignore[reportPrivateUsage]
    (directory / '1-0.txt').write_text('`_io` created again during a test', encoding='utf-8')

    assert io_reinit_probe._records_directory.records(owner) == ['`_io` created again during a test']  # pyright: ignore[reportPrivateUsage]
    assert io_reinit_probe._records_directory.records(nested) == []  # pyright: ignore[reportPrivateUsage]

    output = StringIO()
    io_reinit_probe.pytest_terminal_summary(pytest.TerminalReporter(owner, output), owner)
    assert '`_io` was created again (#19269)' in output.getvalue()
    assert '`_io` created again during a test' in output.getvalue()

    io_reinit_probe.pytest_unconfigure(nested)
    assert directory.exists()
    io_reinit_probe.pytest_unconfigure(owner)
    assert not directory.exists()
    assert io_reinit_probe.RECORDS_ENV not in os.environ


@pytest.mark.usefixtures('unowned')
def test_a_run_without_records_lists_nothing(pytester: pytest.Pytester) -> None:
    config = pytester.parseconfig()
    directory = Path(io_reinit_probe._records_directory.claim(config))  # pyright: ignore[reportPrivateUsage]

    output = StringIO()
    io_reinit_probe.pytest_terminal_summary(pytest.TerminalReporter(config, output), config)

    assert output.getvalue() == ''
    io_reinit_probe.pytest_unconfigure(config)
    assert not directory.exists()
