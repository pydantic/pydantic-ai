"""Reports where a CI test run spends its time and memory.

Registered by `tests/conftest.py`; see "Reading the session telemetry" in `tests/AGENTS.md`. It only observes: it never
fails a test, and never collects garbage or walks the heap, which would change what it measures.

It's on when `$GITHUB_STEP_SUMMARY` is set, as in every GitHub Actions step, and `/proc` exists. Every process of the
run, meaning each `pytest-xdist` worker and the controller, measures itself:

- memory after collection, after the last test and at its peak, and which test modules it grew in;
- how long tests spent in setup, call and teardown, and which fixtures that went to;
- each step between the last test and the end of pytest's cleanup, written to stderr as it ends so that the job log
  timestamps it. A worker's exit after that is part of the controller's `session finish hooks`, which wait for it for
  up to 10 seconds. The controller's own exit isn't measured.

The controller adds the workers' numbers up in the terminal summary and the step summary.
"""

from __future__ import annotations as _annotations

import gc
import os
import sys
from collections.abc import Generator, Iterable
from dataclasses import asdict, dataclass, field

# Bound here so that a test that patches the `time` module doesn't change what this measures.
from time import perf_counter, process_time
from typing import Literal, Protocol

import pytest
from pydantic import TypeAdapter

PLUGIN_NAME = 'pydantic_ai_session_telemetry'
PROC_SELF = '/proc/self'

_WORKER_OUTPUT_KEY = 'session_telemetry'
_FIXTURES_SHOWN = 15
_MODULES_SHOWN = 10
_SHOWN_GAP_SECONDS = 0.1


@dataclass(frozen=True)
class _Snapshot:
    wall: float
    cpu: float
    major_faults: int
    """Page faults that had to read from disk, as reading swapped-out memory does."""
    rss_kb: int
    swap_kb: int
    peak_rss_kb: int

    @property
    def memory_kb(self) -> int:
        """What the process holds, whether or not the kernel swapped part of it out."""
        return self.rss_kb + self.swap_kb


def _snapshot() -> _Snapshot:
    with open(f'{PROC_SELF}/stat', encoding='utf-8') as file:
        # The second field is the program's name in parentheses, which can itself hold spaces and parentheses.
        stat = file.read().rpartition(')')[2].split()
    with open(f'{PROC_SELF}/status', encoding='utf-8') as file:
        status = dict(line.split(':', 1) for line in file)

    def kb(name: str) -> int:
        return int(status[name].split()[0])

    return _Snapshot(perf_counter(), process_time(), int(stat[9]), kb('VmRSS'), kb('VmSwap'), kb('VmHWM'))


@dataclass
class FixtureCost:
    scope: str
    setups: int = 0
    setup_seconds: float = 0
    teardown_seconds: float = 0

    @property
    def seconds(self) -> float:
        return self.setup_seconds + self.teardown_seconds


@dataclass
class Phase:
    """One step of a process's shutdown."""

    name: str
    ended_after: float
    """Seconds since the process's last test ended."""
    seconds: float
    cpu_seconds: float
    major_faults: int
    rss_before_kb: int
    rss_kb: int
    swap_kb: int


@dataclass
class ProcessReport:
    """What one process measured. Workers send it to the controller as plain dicts."""

    process: str
    tests: int = 0
    loop_seconds: float = 0
    """How long the test loop ran, including the time a worker waited to be handed a test."""
    test_seconds: float = 0
    phase_seconds: dict[str, float] = field(default_factory=lambda: dict.fromkeys(('setup', 'call', 'teardown'), 0.0))
    collected_kb: int = 0
    last_test_kb: int = 0
    peak_rss_kb: int = 0
    module_growth_kb: dict[str, int] = field(default_factory=dict[str, int])
    fixtures: dict[str, FixtureCost] = field(default_factory=dict[str, FixtureCost])
    shutdown: list[Phase] = field(default_factory=list[Phase])


_worker_output_adapter = TypeAdapter(list[ProcessReport])


class _WorkerNode(Protocol):
    """What this reads of `pytest-xdist`'s `WorkerController`. A worker that crashed has no `workeroutput`."""

    workeroutput: dict[str, object]


def pytest_configure(config: pytest.Config) -> None:
    if os.environ.get('GITHUB_STEP_SUMMARY') and os.path.exists(f'{PROC_SELF}/status'):
        config.pluginmanager.register(SessionTelemetry(config), f'{PLUGIN_NAME}_session')


class SessionTelemetry:
    def __init__(self, config: pytest.Config) -> None:
        workerinput: dict[str, str] | None = getattr(config, 'workerinput', None)  # set by `pytest-xdist` on workers
        self._worker_output: dict[str, object] | None = getattr(config, 'workeroutput', None)
        self._report = ProcessReport('main' if workerinput is None else workerinput['workerid'])
        self._worker_reports: list[ProcessReport] = []
        self._tests_ended = self._previous = _snapshot()
        self._module: str | None = None
        self._module_start = self._previous
        self._nested_setup_seconds: list[float] = []
        self._teardown_mark: float | None = None
        # pytest runs cleanups last registered first, and this plugin is configured before pytest's own, so this one
        # still sees the collection pytest does in its last cleanup.
        config.add_cleanup(self._finish)

    # --- Running tests ------------------------------------------------------------------------------------------------

    @pytest.hookimpl(wrapper=True, trylast=True)
    def pytest_runtestloop(self) -> Generator[None, object, object]:
        """Innermost, so the loop has ended here before `tests/gc_isolation.py` does its final collection."""
        start = _snapshot()
        self._report.collected_kb = start.memory_kb
        try:
            return (yield)
        finally:
            self._previous = end = _snapshot()
            # No test ran in this process, as in the `pytest-xdist` controller.
            if not self._report.shutdown:
                self._tests_ended = end
            self._charge_module(None, end)
            self._report.loop_seconds = end.wall - start.wall
            self._report.last_test_kb = end.memory_kb
            for phase in self._report.shutdown:
                self._announce(phase)
            gc.callbacks.append(self._on_collection)

    @pytest.hookimpl(wrapper=True, tryfirst=True)
    def pytest_runtest_protocol(self, item: pytest.Item) -> Generator[None, object, object]:
        module = item.nodeid.partition('::')[0]
        if module != self._module:
            self._charge_module(module, _snapshot())
        start = perf_counter()
        try:
            return (yield)
        finally:
            self._report.tests += 1
            self._report.test_seconds += perf_counter() - start

    def _charge_module(self, following: str | None, now: _Snapshot) -> None:
        """Charge what memory grew by to the module that was running, as `following` starts."""
        if self._module is not None:
            growth = self._report.module_growth_kb
            growth[self._module] = growth.get(self._module, 0) + now.memory_kb - self._module_start.memory_kb
        self._module = following
        self._module_start = now

    @pytest.hookimpl(tryfirst=True)
    def pytest_runtest_makereport(self, call: pytest.CallInfo[None]) -> None:
        self._report.phase_seconds[call.when] += call.duration

    # --- Fixtures -----------------------------------------------------------------------------------------------------

    def _fixture(self, fixturedef: pytest.FixtureDef[object]) -> FixtureCost:
        name = f'{fixturedef.argname} ({fixturedef.baseid or "plugin"})'
        return self._report.fixtures.setdefault(name, FixtureCost(fixturedef.scope))

    @pytest.hookimpl(wrapper=True, tryfirst=True)
    def pytest_fixture_setup(self, fixturedef: pytest.FixtureDef[object]) -> Generator[None, object, object]:
        """Outermost, so a fixture is charged for what other plugins do around its setup."""
        self._nested_setup_seconds.append(0)
        start = perf_counter()
        try:
            return (yield)
        finally:
            seconds = perf_counter() - start
            # A fixture that calls `request.getfixturevalue` sets that fixture up inside its own setup.
            nested = self._nested_setup_seconds.pop()
            if self._nested_setup_seconds:
                self._nested_setup_seconds[-1] += seconds
            cost = self._fixture(fixturedef)
            cost.setups += 1
            cost.setup_seconds += seconds - nested

    @pytest.hookimpl(wrapper=True, trylast=True)
    def pytest_runtest_teardown(self, nextitem: pytest.Item | None) -> Generator[None, object, object]:
        """Innermost, so that only finalizers run between here and the first fixture being done."""
        # With no test to follow, this also tears down every fixture shared between tests.
        start = _snapshot() if nextitem is None else None
        self._teardown_mark = perf_counter()
        try:
            return (yield)
        finally:
            self._teardown_mark = None
            if start is not None:
                self._tests_ended = _snapshot()
                # Announced once the loop has ended: during a test, pytest captures stderr.
                self._add_phase('teardown of the last test and the shared fixtures', start, self._tests_ended)

    def pytest_fixture_post_finalizer(self, fixturedef: pytest.FixtureDef[object]) -> None:
        """Fixtures are torn down one after another, so each took the time since the one before it was done."""
        # A parametrized shared fixture is torn down in the setup of the test that needs its next value. No hook marks
        # the start of that teardown, so it only counts towards the setup phase.
        if self._teardown_mark is None:
            return
        now = perf_counter()
        self._fixture(fixturedef).teardown_seconds += now - self._teardown_mark
        self._teardown_mark = now

    # --- Shutdown -----------------------------------------------------------------------------------------------------

    def _add_phase(self, name: str, start: _Snapshot, end: _Snapshot) -> Phase:
        phase = Phase(
            name=name,
            ended_after=end.wall - self._tests_ended.wall,
            seconds=end.wall - start.wall,
            cpu_seconds=end.cpu - start.cpu,
            major_faults=end.major_faults - start.major_faults,
            rss_before_kb=start.rss_kb,
            rss_kb=end.rss_kb,
            swap_kb=end.swap_kb,
        )
        self._report.shutdown.append(phase)
        self._previous = end
        return phase

    def _announce(self, phase: Phase) -> None:
        # Not `print`: `pytest-xdist` workers run unbuffered, where it writes the newline separately, so the lines of two
        # workers can run together.
        sys.stderr.write(
            f'[session telemetry] {self._report.process}: {phase.name} took {phase.seconds:.1f}s '
            f'(CPU {phase.cpu_seconds:.1f}s, {phase.major_faults} major faults), ending {phase.ended_after:.1f}s after '
            f'the last test; RSS {_mb(phase.rss_before_kb)} -> {_mb(phase.rss_kb)} MB, swap {_mb(phase.swap_kb)} MB\n'
        )
        sys.stderr.flush()

    def _start_phase(self) -> _Snapshot:
        now = _snapshot()
        if now.wall - self._previous.wall >= _SHOWN_GAP_SECONDS:
            self._announce(self._add_phase('other work before the next step', self._previous, now))
        self._previous = now
        return now

    def _on_collection(self, phase: Literal['start', 'stop'], info: dict[str, int]) -> None:
        """A `gc.callbacks` entry, there only from the last test on."""
        if info['generation'] != 2:
            return
        if phase == 'start':
            self._start_phase()
        else:
            name = f'full collection of {info["collected"]} objects'
            self._announce(self._add_phase(name, self._previous, _snapshot()))

    @pytest.hookimpl(wrapper=True, trylast=True)
    def pytest_sessionfinish(self) -> Generator[None, object, object]:
        """Outside only `tests/worker_coverage.py`, whose saving and checking this step times.

        So a worker's report is ready when `pytest-xdist` sends it, and the summary has the controller's.
        """
        start = self._start_phase()
        try:
            return (yield)
        finally:
            end = _snapshot()
            # Workers save their coverage here. The controller stops its workers here and waits for them, so its step
            # covers their exits.
            self._announce(self._add_phase('session finish hooks', start, end))
            self._report.peak_rss_kb = end.peak_rss_kb
            if self._worker_output is not None:
                # Only workers run this, after `tests/worker_coverage.py` stopped measuring them.
                self._worker_output[_WORKER_OUTPUT_KEY] = [asdict(self._report)]  # pragma: no cover

    def _finish(self) -> None:
        self._announce(self._add_phase('rest of the unconfigure step', self._previous, _snapshot()))
        # Not there when the test loop never ran, as after an error in collection.
        gc.callbacks[:] = [callback for callback in gc.callbacks if callback != self._on_collection]

    # --- Reporting ----------------------------------------------------------------------------------------------------

    @pytest.hookimpl(optionalhook=True)
    def pytest_testnodedown(self, node: _WorkerNode) -> None:
        output = getattr(node, 'workeroutput', {}).get(_WORKER_OUTPUT_KEY, [])
        self._worker_reports += _worker_output_adapter.validate_python(output)

    def pytest_terminal_summary(self, terminalreporter: pytest.TerminalReporter) -> None:
        if self._worker_output is not None:  # Workers have a terminal reporter too, which prints nowhere.
            # Workers are no longer measured here, see `tests/worker_coverage.py`.
            return  # pragma: no cover
        lines = list(_render([*sorted(self._worker_reports, key=lambda r: r.process), self._report]))
        terminalreporter.section('session telemetry')
        for line in lines:
            terminalreporter.write_line(line)
        with open(os.environ['GITHUB_STEP_SUMMARY'], 'a', encoding='utf-8') as file:
            file.write('<details><summary>pytest session telemetry</summary>\n\n')
            file.writelines(f'{line}\n' for line in lines)
            file.write('\n</details>\n\n')


def _mb(kb: int) -> int:
    return round(kb / 1024)


def _table(title: str, header: Iterable[str], rows: Iterable[Iterable[object]]) -> Generator[str]:
    header = list(header)
    yield f'**{title}**'
    yield ''
    yield f'| {" | ".join(header)} |'
    yield f'|{"---|" * len(header)}'
    for row in rows:
        yield f'| {" | ".join(map(str, row))} |'
    yield ''


def _render(reports: list[ProcessReport]) -> Generator[str]:
    yield from _table(
        'Memory (RSS plus swap) and time per process',
        ('process', 'tests', 'after collection', 'after the last test', 'peak RSS', 'in tests', 'between tests'),
        (
            (
                r.process,
                r.tests,
                f'{_mb(r.collected_kb)} MB',
                f'{_mb(r.last_test_kb)} MB',
                f'{_mb(r.peak_rss_kb)} MB',
                f'{r.test_seconds:.1f}s',
                f'{r.loop_seconds - r.test_seconds:.1f}s',
            )
            for r in reports
        ),
    )
    yield from _table(
        'From the last test to the end of the session',
        ('process', 'step', 'took', 'CPU', 'major faults', 'RSS before', 'RSS after', 'swap after', 'ended after'),
        (
            (
                r.process,
                p.name,
                f'{p.seconds:.1f}s',
                f'{p.cpu_seconds:.1f}s',
                p.major_faults,
                f'{_mb(p.rss_before_kb)} MB',
                f'{_mb(p.rss_kb)} MB',
                f'{_mb(p.swap_kb)} MB',
                f'{p.ended_after:.1f}s',
            )
            for r in reports
            for p in r.shutdown
        ),
    )

    # `or 1` for a run in which no test ran, where every total is zero.
    tests = sum(r.tests for r in reports) or 1
    fixtures: dict[str, FixtureCost] = {}
    growth: dict[str, int] = {}
    for report in reports:
        for name, cost in report.fixtures.items():
            total = fixtures.setdefault(name, FixtureCost(cost.scope))
            total.setups += cost.setups
            total.setup_seconds += cost.setup_seconds
            total.teardown_seconds += cost.teardown_seconds
        for module, kb in report.module_growth_kb.items():
            growth[module] = growth.get(module, 0) + kb

    phases = {name: sum(r.phase_seconds[name] for r in reports) for name in ('setup', 'call', 'teardown')}
    in_fixtures = {
        'setup': sum(cost.setup_seconds for cost in fixtures.values()),
        'teardown': sum(cost.teardown_seconds for cost in fixtures.values()),
    }
    phases['outside the three, such as reporting'] = sum(r.test_seconds for r in reports) - sum(phases.values())
    yield from _table(
        'Where the time in tests goes, added up over the workers',
        ('phase', 'total', 'per test', 'of the total, in fixtures'),
        (
            (
                name,
                f'{seconds:.1f}s',
                f'{seconds / tests * 1000:.2f}ms',
                f'{in_fixtures[name]:.1f}s' if name in in_fixtures else '',
            )
            for name, seconds in phases.items()
        ),
    )

    by_cost = sorted(fixtures.items(), key=lambda item: item[1].seconds, reverse=True)
    # A fixture most tests set up is part of what a test costs before it does anything; list all of those.
    common = [(name, cost) for name, cost in by_cost if cost.setups > tests / 2]
    others = [(name, cost) for name, cost in by_cost if cost.setups <= tests / 2][:_FIXTURES_SHOWN]
    for title, shown in (('Fixtures most tests set up', common), ('Most expensive other fixtures', others)):
        yield from _table(
            title,
            ('fixture', 'scope', 'setups', 'setup', 'teardown', 'per setup'),
            (
                (
                    f'`{name}`',
                    cost.scope,
                    cost.setups,
                    f'{cost.setup_seconds:.1f}s',
                    f'{cost.teardown_seconds:.1f}s',
                    f'{cost.seconds / cost.setups * 1000:.2f}ms',
                )
                for name, cost in shown
            ),
        )

    largest = sorted(growth.items(), key=lambda item: item[1], reverse=True)[:_MODULES_SHOWN]
    yield from _table(
        'Test modules during which memory grew most, added up over the workers',
        ('module', 'growth'),
        ((f'`{module}`', f'{_mb(kb)} MB') for module, kb in largest),
    )
