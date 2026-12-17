"""Replay compatibility helpers for code that changes what a durable run records.

Internal, not public API: it can change in any release. It's the entry point for Pydantic AI's own packages, like the
harness, that gate a change to the durable units a run records.
"""

from __future__ import annotations

import sys
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from .._run_context import RunContext

__all__ = ('default_sleep_records_timer', 'replay_patched')


def default_sleep_records_timer() -> bool:
    """Whether a default AnyIO sleep records a timer on the current event loop."""
    # The Temporal sandbox can expose workflow on the package without listing the submodule in sys.modules.
    if not hasattr(sys.modules.get('temporalio'), 'workflow'):
        return False
    from temporalio import workflow

    return workflow.in_workflow()


async def replay_patched(ctx: RunContext[Any], patch_id: str) -> bool:
    """Whether the run takes the code path a change identified by `patch_id` introduced.

    `False` only when the run's durable engine replays a run it recorded before the change, which must keep its old
    path so its replay finds its recorded results where it recorded them. `True` outside a durable run, inside a
    durable unit, and on engines that can't tell such a run apart. The first call for a `patch_id` must come at the
    same point of the run every time, and not race other durable units: see `BaseDurabilityCapability._patched`.
    """
    return await ctx.durability._patched(patch_id)  # pyright: ignore[reportPrivateUsage]
