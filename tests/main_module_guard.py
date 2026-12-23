"""Fails a test that leaves `sys.modules['__main__']`, or its `__spec__`, other than it found them.

Registered by `tests/conftest.py`.

From Python 3.14, argparse names a program after `__main__.__spec__`: a spec named `__main__` makes it
`python <argv[0]>`. An xdist worker's `__main__` has no spec, so a test that leaves one behind changes what every later
argparse test in that worker prints (#19805). pytest-examples is one way to: it runs an example as a `__main__` module
built from a spec named `__main__`, and leaves it in `sys.modules`.

The check runs once every fixture of the test has been torn down, so a test that swaps `__main__` with
`monkeypatch.setitem` passes. On a change, the module and its spec are put back before the test fails, so the tests
after it run as before.
"""

from __future__ import annotations as _annotations

import sys
from collections.abc import Generator
from importlib.machinery import ModuleSpec
from types import ModuleType
from typing import NoReturn

import pytest

PLUGIN_NAME = 'pydantic_ai_main_module_guard'

_FOUND = pytest.StashKey[tuple[ModuleType | None, ModuleSpec | None]]()
"""The `__main__` module and its spec as the test's setup found them."""


@pytest.hookimpl(wrapper=True, tryfirst=True)
def pytest_runtest_setup(item: pytest.Item) -> Generator[None, object, object]:
    main = sys.modules.get('__main__')
    item.stash[_FOUND] = (main, getattr(main, '__spec__', None))
    return (yield)


@pytest.hookimpl(wrapper=True, tryfirst=True)
def pytest_runtest_teardown(item: pytest.Item) -> Generator[None, object, object]:
    result = yield
    main, spec = item.stash[_FOUND]
    after = sys.modules.get('__main__')
    if after is not main or getattr(after, '__spec__', None) is not spec:  # pragma: no branch
        _restore_and_fail(main, spec, after)
    return result


def _restore_and_fail(  # pragma: no cover
    main: ModuleType | None, spec: ModuleSpec | None, after: ModuleType | None
) -> NoReturn:
    """Put back the `__main__` module and spec the test found, then fail it, naming what it left behind."""
    left = getattr(after, '__spec__', None)
    if main is None:
        sys.modules.pop('__main__', None)
    else:
        sys.modules['__main__'] = main
        main.__spec__ = spec
    pytest.fail(
        f'The test left `sys.modules["__main__"]` changed: {after!r} with `__spec__` {left!r}, '
        f'where it found {main!r} with `__spec__` {spec!r}. Restore it, as `monkeypatch.setitem` would.'
    )
