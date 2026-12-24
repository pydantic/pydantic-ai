from __future__ import annotations

import pytest

from ...conftest import try_import

with try_import():
    from .worker import InMemoryWorker


@pytest.fixture
def durable_worker() -> InMemoryWorker:
    return InMemoryWorker()


@pytest.fixture(autouse=True)
def _no_turn_limit_hit():  # TEMPORARY: find the test that hits the turn limit and still passes
    yield
    try:
        hits = list(InMemoryWorker.turn_limit_hits)
        InMemoryWorker.turn_limit_hits.clear()
    except NameError:
        return
    assert not hits, hits[0]
