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
    'ACCEPT_OMITTED_VAR_ARGS_PATCH',
    'WRAPPER_INSTRUCTIONS_IN_LOWERED_BLOCK_PATCH',
    'WRAPPER_RELAYS_LOWERED_INSTRUCTIONS_PATCH',
    'default_sleep_records_timer',
    'replay_patched',
)

WRAPPER_RELAYS_LOWERED_INSTRUCTIONS_PATCH = 'pydantic_ai:wrapper_relays_lowered_instructions'
"""Patch ID marking durable histories in which a wrapper states the lowered capabilities inside what it wraps.

A wrapper below operator authority, not lowered by its own `with_authority`, once stated only its own block, leaving
out those of the lowered capabilities it wraps, such as a lowered container's children; a deferred one, such as a
wrapper over a deferred container, stated none of them, even once loaded. Resolving those blocks runs
their toolsets' `get_instructions`, such as an MCP server's, in durable units a history recorded before doesn't have,
so a run recorded before replays without them: see `replay_patched`. Asked only when a wrapper would relay them.
"""

WRAPPER_INSTRUCTIONS_IN_LOWERED_BLOCK_PATCH = 'pydantic_ai:wrapper_instructions_in_lowered_block'
"""Patch ID marking durable histories in which a lowered capability's block carries what its wrapper toolset says.

The toolset a capability's `get_wrapper_toolset()` returns once put its instructions in the prefix, at operator
authority, whatever the capability's. Below `'operator'` they are now stated in the capability's block instead, and
resolving them runs `get_instructions` again, in durable units a history recorded before doesn't have. So a run recorded
before goes without them for the rest of the run, not only while it replays, since the engine keeps answering that the
patch wasn't taken, and the prefix leaves them out either way. Asked only for a capability below `'operator'` that has
such a wrapper.
"""


ACCEPT_OMITTED_VAR_ARGS_PATCH = 'pydantic_ai:accept_omitted_var_args'
"""Patch ID marking durable histories in which a call that leaves out `*args` runs the function.

Such a call once got a `Field required` retry, so the durable units that follow differ: a history recorded before has
another model request where the function's unit, or the end of the run, would now be. Asked when a complete call
leaves out `*args`, and ahead of output calls validated concurrently unless their arguments clearly hold it.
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
