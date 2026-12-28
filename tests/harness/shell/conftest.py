from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path

import pytest

from ._context import kill_jobs


@pytest.fixture(autouse=True)
def _stop_jobs(tmp_path: Path) -> Iterator[None]:
    # A job a test left waiting on a file would otherwise outlive it.
    yield
    kill_jobs(tmp_path)
