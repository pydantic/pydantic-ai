from __future__ import annotations

import uuid
from collections.abc import Iterator

import pytest


@pytest.fixture(scope='session', autouse=True)
def _start_pixeltable(pixeltable_catalog: None) -> None:
    """Start Pixeltable once for every test in this directory, including those that never request `root`."""


@pytest.fixture
def root() -> Iterator[str]:
    import pixeltable as pxt

    name = f'harness_pxt_{uuid.uuid4().hex[:8]}'
    pxt.create_dir(name)
    yield name
    pxt.drop_dir(name, force=True)
