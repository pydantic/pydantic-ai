"""Replay patches for code that changes what a durable run records.

Internal, not public API: it can change in any release. It's the entry point for Pydantic AI's own packages, like the
harness, that gate a change to the durable units a run records.
"""

from __future__ import annotations

import sys
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from .._run_context import RunContext

__all__ = (
    'LABELLED_UNION_SECRETS_PATCH',
    'WRAPPER_RELAYS_LOWERED_INSTRUCTIONS_PATCH',
    'default_sleep_records_timer',
    'replay_patched',
)

LABELLED_UNION_SECRETS_PATCH = 'pydantic_ai:labelled_union_secrets'
"""Patch ID marking durable histories in which a secret in a labelled union's choice is sent to a tool call unmasked.

That is a function tool argument whose parameter takes a secret only inside the choices of labelled unions. A history
recorded before sent `'**********'` for it, so that is what its tool call's recorded arguments hold. Asked only on an
engine that both dumps function tool arguments and checks them against the recorded ones on replay (Hatchet), and
only by a run of an agent that has such a tool, at the start of the run.
"""

WRAPPER_RELAYS_LOWERED_INSTRUCTIONS_PATCH = 'pydantic_ai:wrapper_relays_lowered_instructions'
"""Patch ID marking durable histories in which a wrapper states the lowered capabilities inside what it wraps.

A wrapper below operator authority, not lowered by its own `with_authority`, once stated only its own block, leaving
out those of the lowered capabilities it wraps, such as a lowered container's children; a deferred one, such as a
wrapper over a deferred container, stated none of them, even once loaded. Resolving those blocks runs
their toolsets' `get_instructions`, such as an MCP server's, in durable units a history recorded before doesn't have,
so a run recorded before replays without them: see `replay_patched`. Asked only when a wrapper would relay them.
"""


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
