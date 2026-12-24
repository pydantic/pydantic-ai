"""Counting the event-loop checkpoints a store's `list_snapshots` takes, one per snapshot it decodes."""

from __future__ import annotations

from collections.abc import Callable

import anyio.lowlevel
import pytest


def counting_checkpoints(monkeypatch: pytest.MonkeyPatch) -> Callable[[], int]:
    """Count the calls to `anyio.lowlevel.checkpoint` from now on, and return a function that reads the count."""
    checkpoint = anyio.lowlevel.checkpoint
    count = 0

    async def counting_checkpoint() -> None:
        nonlocal count
        count += 1
        await checkpoint()

    monkeypatch.setattr(anyio.lowlevel, 'checkpoint', counting_checkpoint)
    return lambda: count
