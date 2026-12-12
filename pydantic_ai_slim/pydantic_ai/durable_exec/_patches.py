"""Replay patches for code that changes what a durable run records.

Internal, not public API: it can change in any release. It's the entry point for Pydantic AI's own packages, like the
harness, that gate a change to the durable units a run records.
"""

from __future__ import annotations

from typing import Any

from .._run_context import RunContext

__all__ = ('replay_patched',)


async def replay_patched(ctx: RunContext[Any], patch_id: str) -> bool:
    """Whether the run takes the code path a change identified by `patch_id` introduced.

    `False` only when the run's durable engine replays a run it recorded before the change, which must keep its old
    path so its replay finds its recorded results where it recorded them. `True` outside a durable run, inside a
    durable unit, and on engines that can't tell such a run apart. The first call for a `patch_id` must come at the
    same point of the run every time, and not race other durable units: see `BaseDurabilityCapability._patched`.
    """
    return await ctx.durability._patched(patch_id)  # pyright: ignore[reportPrivateUsage]
