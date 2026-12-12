from __future__ import annotations

import uuid
from collections.abc import Iterator

import pytest


@pytest.fixture(scope='session')
def pixeltable_catalog() -> None:
    """Start Pixeltable's embedded Postgres once, outside the per-test budget, which skips session-scoped setup.

    Otherwise whichever test first touches the catalog on an xdist worker pays the several-second start-up.
    """
    import pixeltable as pxt

    pxt.list_tables()


@pytest.fixture
def root(pixeltable_catalog: None) -> Iterator[str]:
    import pixeltable as pxt

    name = f'harness_pxt_{uuid.uuid4().hex[:8]}'
    pxt.create_dir(name)
    yield name
    pxt.drop_dir(name, force=True)
