"""Saves each `pytest-xdist` worker's coverage before the worker is stopped, and fails a session that lost any of it.

Registered by `tests/conftest.py`. `pytest-xdist` kills a worker still alive 10 seconds after the controller asks it to
stop, and pytest's exit cleanup alone can take that long on a large heap. `coverage` normally saves as a process exits,
so a killed worker's data would be missing, or left damaged. `coverage combine` accepts that without an error, and the
coverage gate then blames lines at random, or passes when another job covers the same ones.

So a worker stops measuring and saves before it reports that it finished, which leaves nothing to save as it exits, and
the controller reads every worker's file once the workers are gone.
"""

from __future__ import annotations

from collections.abc import Generator
from pathlib import Path
from typing import TYPE_CHECKING

import pytest
from coverage import Coverage, CoverageData, CoverageException

if TYPE_CHECKING:
    from xdist.workermanage import WorkerController

PLUGIN_NAME = 'pydantic_ai_worker_coverage'

_WORKER_OUTPUT_KEY = 'coverage_data_file'
_data_files_key = pytest.StashKey[dict[str, str | None]]()
_lost_key = pytest.StashKey[dict[str, str]]()


def pytest_configure(config: pytest.Config) -> None:
    config.stash[_data_files_key] = {}
    config.stash[_lost_key] = {}


@pytest.hookimpl(optionalhook=True)
def pytest_testnodedown(node: WorkerController, error: object | None) -> None:
    # A worker that crashed has no output.
    data_file = getattr(node, 'workeroutput', {}).get(_WORKER_OUTPUT_KEY)
    node.config.stash[_data_files_key][node.gateway.id] = data_file  # pyright: ignore[reportUnknownMemberType]


@pytest.hookimpl(wrapper=True, trylast=True)
def pytest_sessionfinish(session: pytest.Session) -> Generator[None, object, object]:
    """Innermost, so it runs before `pytest-xdist` sends a worker's output, and after its controller stops the workers.

    The controller's own hook returns only once every worker process has exited or been killed.
    """
    try:
        return (yield)
    finally:
        config = session.config
        if (coverage := Coverage.current()) is not None:
            if hasattr(config, 'workerinput'):
                output: dict[str, object] = getattr(config, 'workeroutput')  # set by `pytest-xdist` on workers
                coverage.stop()
                # Nothing after the stop is measured.
                coverage.save()  # pragma: no cover
                output[_WORKER_OUTPUT_KEY] = coverage.get_data().data_filename()  # pragma: no cover
            else:
                lost = config.stash[_lost_key]
                for worker, data_file in config.stash[_data_files_key].items():
                    if problem := _problem(data_file):
                        lost[worker] = problem
                if lost and session.exitstatus == pytest.ExitCode.OK:
                    session.exitstatus = pytest.ExitCode.TESTS_FAILED


def _problem(data_file: str | None) -> str | None:
    if data_file is None:
        return 'it ended before it saved any'
    if not Path(data_file).exists():
        return f'{data_file} is gone'
    data = CoverageData(data_file)
    try:
        data.read()
        # A process killed as it saves can leave a file that reads fine and has nothing in it.
        if not any(data.lines(file) for file in data.measured_files()):
            return f'{data_file} has no measured lines'
    except CoverageException as error:
        return str(error)
    finally:
        data.close()
    return None


def pytest_terminal_summary(terminalreporter: pytest.TerminalReporter, config: pytest.Config) -> None:
    if lost := config.stash[_lost_key]:
        terminalreporter.section('lost worker coverage', red=True)
        for worker, problem in sorted(lost.items()):
            terminalreporter.write_line(f'{worker}: {problem}')
        terminalreporter.write_line(
            'The coverage of the tests these workers ran is incomplete, so the coverage gate can blame unrelated lines. '
            'Rerun the job; see `tests/worker_coverage.py`.'
        )
