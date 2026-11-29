"""Refuses a run that collects one directory as two nodes, whose tests would then miss that directory's `conftest.py`.

Registered by `tests/conftest.py`.

A file argument directly in a directory makes pytest collect that directory again, which builds a new node for each of
its subdirectories. pytest 9.1 attaches a subdirectory's `conftest.py` fixtures only to the first node it collected for
it: https://github.com/pytest-dev/pytest/issues/14635. So `tests/pax/a.py tests/test_b.py tests/pax/c.py` runs the tests
of `c.py` without `tests/pax/conftest.py`, and Pax then reads and moves the developer's real `HOME` folders.

TODO: Remove this guard once the suite can run on a pytest that keeps one node per directory:
https://github.com/pydantic/pydantic-ai/issues/15171
"""

from __future__ import annotations as _annotations

from pathlib import Path

import pytest

PLUGIN_NAME = 'pydantic_ai_collection_guard'

_COLLECTED = pytest.StashKey[dict[Path, set[pytest.Directory]]]()
"""Each directory pytest collected, with every node it collected it as."""


def pytest_configure(config: pytest.Config) -> None:
    config.stash[_COLLECTED] = {}


def pytest_collectstart(collector: pytest.Collector) -> None:
    # Recorded as collected, not from the items: the first node's tests may be deselected, or it may hold none.
    if isinstance(collector, pytest.Directory):
        collector.config.stash[_COLLECTED].setdefault(collector.path, set()).add(collector)


def pytest_collection_modifyitems(config: pytest.Config) -> None:
    duplicated = sorted(path for path, nodes in config.stash[_COLLECTED].items() if len(nodes) > 1)
    if duplicated:
        names = ', '.join(f'`{path.relative_to(config.rootpath)}`' for path in duplicated)
        raise pytest.UsageError(
            f'pytest collected {names} more than once, so some of its tests would run without its `conftest.py` '
            'fixtures (https://github.com/pytest-dev/pytest/issues/14635). Pass the files of each directory together, '
            'with no file from a parent directory between them.'
        )
