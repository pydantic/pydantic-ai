"""The session telemetry in `tests/session_telemetry.py`, run against small pytest sessions."""

from __future__ import annotations

import gc
import re
import textwrap
from collections.abc import Callable
from pathlib import Path
from typing import TypeAlias

import pytest
import xdist.workermanage

from . import session_telemetry

pytest_plugins = ['pytester']

RunPytest: TypeAlias = Callable[..., pytest.RunResult]

PROCESSES = 'Memory (RSS plus swap) and time per process'
SHUTDOWN = 'From the last test to the end of the session'
COMMON_FIXTURES = 'Fixtures most tests set up'
OTHER_FIXTURES = 'Most expensive other fixtures'
MODULES = 'Test modules during which memory grew most, added up over the workers'

STATUS = 'Name:\tpytest\nVmHWM:\t  307200 kB\nVmRSS:\t  {rss} kB\nVmSwap:\t  51200 kB\n'


@pytest.fixture
def step_summary(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    path = tmp_path / 'summary.md'
    monkeypatch.setenv('GITHUB_STEP_SUMMARY', str(path))
    return path


@pytest.fixture
def run(pytester: pytest.Pytester, monkeypatch: pytest.MonkeyPatch, step_summary: Path) -> RunPytest:
    """Run a pytest session over `source` with only the telemetry loaded, on a `/proc/self` whose numbers are fixed.

    An inner test changes its process's memory by writing `STATUS`, which also makes these tests run off Linux.
    """
    monkeypatch.setenv('PYTEST_DISABLE_PLUGIN_AUTOLOAD', '1')
    proc_self = pytester.mkdir('proc_self')
    (proc_self / 'stat').write_text('1 (py (test)) S 0 0 0 0 0 0 0 0 7 0\n')
    (proc_self / 'status').write_text(STATUS.format(rss=102400))
    # In a conftest, because `pytest-xdist` workers import the telemetry themselves.
    pytester.makeconftest(
        f"""
        from tests import session_telemetry

        session_telemetry.PROC_SELF = {str(proc_self)!r}
        """
    )

    def run(source: str, *args: str) -> pytest.RunResult:
        pytester.makepyfile(test_measured=f'STATUS = {STATUS!r}\n{textwrap.dedent(source)}')
        # The inner session replaces these. In CI the telemetry also measures this test, teardown included, so they are
        # restored before the test ends.
        with monkeypatch.context() as restored:
            for name in ('PROC_SELF', 'perf_counter'):
                restored.setattr(session_telemetry, name, getattr(session_telemetry, name))
            return pytester.runpytest_inprocess('-p', 'tests.session_telemetry', '-p', 'no:cacheprovider', *args)

    return run


def cells(summary: Path, table: str, *first: str) -> list[str]:
    """The rest of the only row of `table` whose first cells are `first`."""
    rows = summary.read_text(encoding='utf-8').partition(f'**{table}**\n')[2].partition('\n**')[0].splitlines()
    split = [row.strip('| ').split(' | ') for row in rows]
    [row] = [row for row in split if row[: len(first)] == [*first]]
    return row[len(first) :]


def test_reports_memory_fixtures_and_modules(run: RunPytest, step_summary: Path):
    result = run(
        """
        import pathlib
        import pytest

        @pytest.fixture(scope='session')
        def shared():
            yield

        @pytest.fixture
        def inner():
            yield

        @pytest.fixture(autouse=True)
        def everywhere():
            yield

        @pytest.fixture
        def outer(request):
            request.getfixturevalue('inner')

        def test_grows(shared, outer):
            pathlib.Path('proc_self/status').write_text(STATUS.format(rss=204800))

        def test_nothing():
            pass

        def test_nothing_either():
            pass
        """
    )
    result.assert_outcomes(passed=3)
    assert cells(step_summary, PROCESSES, 'main')[:4] == ['3', '150 MB', '250 MB', '300 MB']
    assert cells(step_summary, MODULES, '`test_measured.py`') == ['100 MB']
    assert cells(step_summary, COMMON_FIXTURES, '`everywhere (test_measured.py)`')[:2] == ['function', '3']
    assert cells(step_summary, OTHER_FIXTURES, '`inner (test_measured.py)`')[:2] == ['function', '1']
    assert cells(step_summary, OTHER_FIXTURES, '`outer (test_measured.py)`')[:2] == ['function', '1']
    assert cells(step_summary, OTHER_FIXTURES, '`shared (test_measured.py)`')[:2] == ['session', '1']
    # The job log can be fetched where the step summary can't, so it has the same tables.
    result.stdout.fnmatch_lines(['*session telemetry*', '| main | 3 | 150 MB | 250 MB | 300 MB |*'])


CLOCK = """
import pytest
from tests import session_telemetry

now = 0.0
session_telemetry.perf_counter = lambda: now

def advance(seconds):
    global now
    now += seconds
"""


def test_a_fixture_is_not_charged_for_one_it_requests_during_its_setup(run: RunPytest, step_summary: Path):
    clock = session_telemetry.perf_counter
    result = run(
        CLOCK
        + textwrap.dedent("""

        @pytest.fixture
        def inner():
            advance(2)
            yield
            advance(3)

        @pytest.fixture
        def outer(request):
            advance(10)
            request.getfixturevalue('inner')
            yield
            advance(20)

        def test_uses_both(outer):
            pass
        """)
    )
    result.assert_outcomes(passed=1)
    assert session_telemetry.perf_counter is clock
    # Each is the only test's, so both are fixtures most tests set up.
    assert cells(step_summary, COMMON_FIXTURES, '`inner (test_measured.py)`')[2:4] == ['2.0s', '3.0s']
    assert cells(step_summary, COMMON_FIXTURES, '`outer (test_measured.py)`')[2:4] == ['10.0s', '20.0s']


def test_a_shared_fixture_torn_down_in_a_setup_is_not_charged_as_a_teardown(run: RunPytest, step_summary: Path):
    result = run(
        CLOCK
        + textwrap.dedent("""
        @pytest.fixture(scope='module', params=[1, 2])
        def shared(request):
            yield
            advance(request.param)

        def test_uses_it(shared):
            pass
        """)
    )
    result.assert_outcomes(passed=2)
    # Only the second value is torn down in a teardown, the last test's.
    assert cells(step_summary, COMMON_FIXTURES, '`shared (test_measured.py)`')[1:4] == ['2', '0.0s', '2.0s']


def shutdown_steps(stderr: str, process: str) -> list[str]:
    """The steps `process` logged, without how many objects a collection found."""
    return re.findall(rf'^\[session telemetry\] {process}: (.+?)(?: of \d+ objects)? took ', stderr, re.MULTILINE)


def test_every_shutdown_step_is_logged_as_it_ends(run: RunPytest, pytester: pytest.Pytester, step_summary: Path):
    callbacks = list(gc.callbacks)
    # `pytester` turns off the collections pytest does as it exits; the `pytest-xdist` test below covers those.
    conftest = pytester.path / 'conftest.py'
    conftest.write_text(
        f'{conftest.read_text(encoding="utf-8")}\ndef pytest_unconfigure():\n    gc = __import__("gc")\n    gc.collect(0)\n    gc.collect()\n',
        encoding='utf-8',
    )
    result = run('def test_nothing():\n    pass\n')
    assert shutdown_steps(result.stderr.str(), 'main') == [
        'teardown of the last test and the shared fixtures',
        'session finish hooks',
        'full collection',
        'rest of the unconfigure step',
    ]
    assert cells(step_summary, SHUTDOWN, 'main', 'session finish hooks')[2:6] == ['0', '100 MB', '100 MB', '50 MB']
    assert cells(step_summary, SHUTDOWN, 'main', 'teardown of the last test and the shared fixtures')[-1] == '0.0s'
    # The session ran in this process, where a callback left behind would report every later collection.
    assert gc.callbacks == callbacks


def test_shutdown_work_between_the_steps_is_reported_once(run: RunPytest, pytester: pytest.Pytester):
    conftest = pytester.path / 'conftest.py'
    hooks = """
@pytest.hookimpl(wrapper=True)
def pytest_runtestloop():
    try:
        return (yield)
    finally:
        advance(5)

def pytest_sessionfinish():
    advance(3)

def pytest_unconfigure():
    advance(7)
    __import__('gc').collect()
    advance(2)
"""
    conftest.write_text(f'{conftest.read_text(encoding="utf-8")}\n{CLOCK}\n{hooks}', encoding='utf-8')
    result = run('def test_nothing():\n    pass\n')
    assert re.findall(r'main: (.+?)(?: of \d+ objects)? took (\S+)s', result.stderr.str()) == [
        ('teardown of the last test and the shared fixtures', '0.0'),
        ('other work before the next step', '5.0'),
        ('session finish hooks', '3.0'),
        ('other work before the next step', '7.0'),
        ('full collection', '0.0'),
        ('rest of the unconfigure step', '2.0'),
    ]


@pytest.mark.parametrize('missing', ['step summary', 'proc'])
def test_nothing_is_measured_outside_ci(
    run: RunPytest, pytester: pytest.Pytester, monkeypatch: pytest.MonkeyPatch, missing: str
):
    if missing == 'step summary':
        monkeypatch.delenv('GITHUB_STEP_SUMMARY')
    else:
        (pytester.path / 'proc_self' / 'status').unlink()
    result = run('def test_nothing():\n    pass\n')
    result.assert_outcomes(passed=1)
    assert 'session telemetry' not in result.stdout.str() + result.stderr.str()


@pytest.mark.subprocess(reason='checks that `pytest-xdist` workers send what they measured to the controller')
def test_worker_reports_are_added_up(
    run: RunPytest, monkeypatch: pytest.MonkeyPatch, step_summary: Path, capfd: pytest.CaptureFixture[str]
):
    # xdist replaces its workers' `sys.path` with the one this process started with, which only has the repo root when
    # an editable install adds it.
    monkeypatch.setattr(
        xdist.workermanage,
        '_sys_path',
        [str(Path(__file__).parent.parent), *xdist.workermanage._sys_path],  # pyright: ignore[reportPrivateUsage]
    )
    result = run(
        """
        import pytest

        @pytest.fixture(autouse=True)
        def everywhere():
            pass

        @pytest.mark.parametrize('n', range(4))
        def test_nothing(n):
            pass
        """,
        '-p',
        'xdist',
        '-n',
        '2',
    )
    result.assert_outcomes(passed=4)
    assert sum(int(cells(step_summary, PROCESSES, f'gw{n}')[0]) for n in range(2)) == 4
    assert cells(step_summary, PROCESSES, 'main')[0] == '0'
    assert step_summary.read_text(encoding='utf-8').count('<details>') == 1
    assert cells(step_summary, COMMON_FIXTURES, '`everywhere (test_measured.py)`')[1] == '4'
    # pytest collects once in its `pytest_unconfigure`, and once more in the last of its cleanups.
    assert shutdown_steps(capfd.readouterr().err, 'gw0') == [
        'teardown of the last test and the shared fixtures',
        'session finish hooks',
        'full collection',
        'full collection',
        'rest of the unconfigure step',
    ]


def test_the_suite_runs_with_the_plugin(request: pytest.FixtureRequest) -> None:
    assert request.config.pluginmanager.has_plugin(session_telemetry.PLUGIN_NAME)
