"""The guard in `tests/worker_coverage.py`, run against small `pytest-xdist` sessions."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest
import xdist.workermanage

from . import worker_coverage

pytest_plugins = ['pytester']

pytestmark = pytest.mark.subprocess(reason='checks what happens to the coverage of `pytest-xdist` worker processes')

CONFTEST = """
import os
import sqlite3
from pathlib import Path

import pytest
from tests import worker_coverage

def pytest_configure(config):
    config.pluginmanager.register(worker_coverage, worker_coverage.PLUGIN_NAME)

@pytest.hookimpl(tryfirst=True)
def pytest_sessionfinish(session):
    if DAMAGED and getattr(session.config, 'workerinput', {}).get('workerid') == 'gw5':
        os._exit(1)

def pytest_unconfigure(config):
    output = getattr(config, 'workeroutput', {})
    if not DAMAGED or 'coverage_data_file' not in output:
        return
    data_file = Path(output['coverage_data_file'])
    match config.workerinput['workerid']:
        case 'gw1':
            data_file.unlink()
        case 'gw2':
            data_file.write_bytes(b'not a database')
        case 'gw3':
            data_file.write_bytes(b'')
        case 'gw4':
            with sqlite3.connect(data_file) as db:
                db.execute('delete from arc')
                db.execute('delete from line_bits')
        case _:
            pass
"""


@pytest.mark.parametrize('damaged', [False, True])
def test_lost_worker_coverage_fails_the_session(
    pytester: pytest.Pytester, monkeypatch: pytest.MonkeyPatch, damaged: bool
):
    rcfile = pytester.path / 'coveragerc'
    rcfile.write_text('[run]\nbranch = true\nparallel = true\nsource = .\n', encoding='utf-8')
    monkeypatch.delenv('COVERAGE_PROCESS_CONFIG', raising=False)
    monkeypatch.setenv('COVERAGE_PROCESS_START', str(rcfile))
    monkeypatch.setenv('COVERAGE_FILE', str(pytester.path / 'data' / '.coverage'))
    monkeypatch.setenv('PYTEST_DISABLE_PLUGIN_AUTOLOAD', '1')
    # xdist replaces its workers' `sys.path` with the one this process started with, which only has the repo root when
    # an editable install adds it.
    monkeypatch.setattr(
        xdist.workermanage,
        '_sys_path',
        [str(Path(__file__).parent.parent), *xdist.workermanage._sys_path],  # pyright: ignore[reportPrivateUsage]
    )
    pytester.makeconftest(f'DAMAGED = {damaged}\n{CONFTEST}')
    pytester.makepyfile('import pytest\n\n@pytest.mark.parametrize("n", range(12))\ndef test_nothing(n):\n    pass\n')

    with monkeypatch.context() as controller:
        # The controller is this process, which isn't measured in a local run.
        controller.setattr(worker_coverage, 'Coverage', SimpleNamespace(current=object))
        result = pytester.runpytest_inprocess('-p', 'xdist', '-n6', '--max-worker-restart=0', '-p', 'no:cacheprovider')

    lost = [line.split(':')[0] for line in result.outlines if line.startswith('gw')]
    if damaged:
        assert result.ret == pytest.ExitCode.TESTS_FAILED
        result.stdout.fnmatch_lines(
            [
                '*lost worker coverage*',
                'gw1: * is gone',
                # `coverage`'s own error, whose wording depends on its version.
                'gw2: * file *.coverage.*',
                'gw3: * has no measured lines',
                'gw4: * has no measured lines',
                'gw5: it ended before it saved any',
            ]
        )
        assert 'gw0' not in lost
    else:
        result.assert_outcomes(passed=12)
        assert result.ret == pytest.ExitCode.OK
        assert lost == []
        # Each worker's exit left the file it reported as it was, under the same name.
        assert len(list((pytester.path / 'data').iterdir())) == 6
