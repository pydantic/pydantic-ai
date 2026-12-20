"""Logs a worker's memory around each run of a test module, to find what keeps memory in a long CI shard.

Registered by `tests/conftest.py`, and active only when `PYDANTIC_AI_RSS_LOG` names a directory, which
`test-lowest-versions` in `ci.yml` sets: its runners ran out of memory late in a shard
(https://github.com/pydantic/pydantic-ai/issues/18659).

Each worker writes one tab-separated file, named after its xdist worker id, with a row for every contiguous run of tests
from one module: the resident set size before its first test and after its last, and how many GC-tracked objects
`tests/gc_isolation.py` had frozen once the module was done, including its module-scoped fixtures' teardown. Growth in
`frozen_after` is either new live objects (imports, caches) or cyclic garbage that stays frozen until the session ends.
"""

from __future__ import annotations as _annotations

import gc
import os
from pathlib import Path
from typing import TextIO

import pytest

PLUGIN_NAME = 'pydantic_ai_rss_log'
ENV_VAR = 'PYDANTIC_AI_RSS_LOG'


def _rss_kib() -> int:
    for line in Path('/proc/self/status').read_text(encoding='utf-8').splitlines():
        if line.startswith('VmRSS:'):
            return int(line.split()[1])
    return 0


class ModuleMemoryLog:
    """The plugin: one row per contiguous run of a module's tests."""

    def __init__(self, directory: Path) -> None:
        directory.mkdir(parents=True, exist_ok=True)
        worker = os.environ.get('PYTEST_XDIST_WORKER', 'main')
        self._file: TextIO = (directory / f'{worker}.tsv').open('w', encoding='utf-8')
        self._file.write('module\ttests\trss_kib_before\trss_kib_after\tfrozen_after\n')
        self._module: str | None = None
        self._tests = 0
        self._rss_before = 0
        self._rss_after = 0
        self._frozen_after = 0

    def _write_row(self) -> None:
        if self._module is not None:
            row = (self._module, self._tests, self._rss_before, self._rss_after, self._frozen_after)
            self._file.write('\t'.join(map(str, row)) + '\n')
            self._file.flush()

    def pytest_runtest_logstart(self, nodeid: str) -> None:
        module = nodeid.split('::', 1)[0]
        if module != self._module:
            # `gc_isolation` has just frozen everything the previous module left, its module fixtures' teardown included.
            self._frozen_after = gc.get_freeze_count()
            self._write_row()
            self._module = module
            self._tests = 0
            self._rss_before = _rss_kib()
        self._tests += 1

    def pytest_runtest_logfinish(self) -> None:
        # For the session's last row: its last collection unfreezes everything before `pytest_sessionfinish`.
        self._rss_after = _rss_kib()
        self._frozen_after = gc.get_freeze_count()

    def pytest_sessionfinish(self) -> None:
        self._write_row()
        self._file.close()


def register(config: pytest.Config) -> None:
    """Register the plugin in each process that runs tests, when `PYDANTIC_AI_RSS_LOG` is set.

    Not in an xdist controller: it receives every worker's test reports but runs none of the tests itself.
    """
    directory = os.environ.get(ENV_VAR)
    is_controller = not os.environ.get('PYTEST_XDIST_WORKER') and getattr(config.option, 'numprocesses', None)
    if directory and not is_controller:
        config.pluginmanager.register(ModuleMemoryLog(Path(directory)), PLUGIN_NAME)
