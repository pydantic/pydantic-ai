"""Shared setup for every test that starts a Temporal dev server with `WorkflowEnvironment.start_local`.

Modules that define Temporal workflows import this at module level, so the workflow sandbox
re-imports it: keep its imports to the standard library.
"""

from __future__ import annotations

import sys
import typing
from collections.abc import Iterator
from pathlib import Path


def temporal_dev_server_cache_dir() -> str:
    """The directory to pass as `start_local(download_dest_dir=...)`.

    `start_local` downloads the dev-server binary to the system temp dir by default, which is empty on
    every CI run, so a CDN hiccup fails the test at setup (#5399). The `test-durable-exec` job restores
    this directory with `actions/cache`, and local runs reuse it across reboots. Resolved at call time
    rather than at module level, because the workflow sandbox restricts `Path.home()`.
    """
    path = Path.home() / '.cache' / 'temporal-dev-server'
    path.mkdir(parents=True, exist_ok=True)
    return str(path)


def release_workflow_references() -> Iterator[None]:
    """Fixture body that lets a Temporal test's objects be collected in its own teardown.

    The workflow sandbox re-imports a test module for each workflow run, and `typing`'s caches and the child-workflow
    classes that `TemporalDurability` writes to its module globals keep those copies alive past the test. Anything
    still alive then is frozen by `tests/gc_isolation.py`, and a frozen reference cycle is never collected during the
    session, which runs a full session out of memory.
    """
    # Not imported here. Temporal test modules import durability at collection, so it is loaded before any setup.
    backend = sys.modules.get('pydantic_ai.durable_exec.temporal._operation_backend')
    registered = dict(vars(backend)) if backend else {}
    yield
    # CPython's private list of `typing` cache-clearing hooks: no public API clears them. Reading it directly makes a
    # Python release that drops it fail here instead of retaining memory again.
    for clear in typing._cleanups:  # pyright: ignore[reportAttributeAccessIssue,reportUnknownMemberType,reportUnknownVariableType]
        clear()
    if backend:
        # A sandboxed re-import overwrites the entries made when the test module was first imported.
        vars(backend).update(registered)
        for name in vars(backend).keys() - registered.keys():
            delattr(backend, name)
