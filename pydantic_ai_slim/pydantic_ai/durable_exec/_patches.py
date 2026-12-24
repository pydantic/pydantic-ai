"""Internal helpers for code that changes what a durable run records, gated through `RunDurability.replay_patched`."""

from __future__ import annotations

import sys

__all__ = ('WRAPPER_RELAYS_LOWERED_INSTRUCTIONS_PATCH', 'default_sleep_records_timer')

WRAPPER_RELAYS_LOWERED_INSTRUCTIONS_PATCH = 'pydantic_ai:wrapper_relays_lowered_instructions'
"""Patch ID marking durable histories in which a wrapper states the lowered capabilities inside what it wraps.

A wrapper below operator authority, not lowered by its own `with_authority`, once stated only its own block, leaving
out those of the lowered capabilities it wraps, such as a lowered container's children; a deferred one, such as a
wrapper over a deferred container, stated none of them, even once loaded. Resolving those blocks runs
their toolsets' `get_instructions`, such as an MCP server's, in durable units a history recorded before doesn't have,
so a run recorded before replays without them: see `RunDurability.replay_patched`. Asked only when a wrapper would
relay them.
"""


def default_sleep_records_timer() -> bool:
    """Whether a default AnyIO sleep records a timer on the current event loop."""
    # The Temporal sandbox can expose workflow on the package without listing the submodule in sys.modules.
    if not hasattr(sys.modules.get('temporalio'), 'workflow'):
        return False
    from temporalio import workflow

    return workflow.in_workflow()
