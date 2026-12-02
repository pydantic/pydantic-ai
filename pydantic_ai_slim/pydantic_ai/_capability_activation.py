"""Run-wide activation of capabilities: when `on_activate` and `on_deactivate` fire, and what guarantees the pairing.

A run records each capability it activated in `RunContext._activated_capabilities`, which `CombinedCapability` consults to
fire `on_activate` once per activation, and which run teardown reads to deactivate whatever is still active.
"""

from __future__ import annotations

from dataclasses import replace

import anyio

from ._run_context import AgentDepsT, RunContext
from .capabilities.abstract import AbstractCapability
from .capabilities.combined import CombinedCapability


def _dispatcher(ctx: RunContext[AgentDepsT]) -> CombinedCapability[AgentDepsT]:
    root = ctx.root_capability
    assert root is not None, 'activation needs the run`s root capability'
    root_capability: AbstractCapability[AgentDepsT] = root
    # A run with a single capability has no combination to dispatch through.
    return root_capability if isinstance(root_capability, CombinedCapability) else CombinedCapability([root_capability])


async def activate_capabilities(ctx: RunContext[AgentDepsT], *, loading: str | None = None) -> None:
    """Fire `on_activate` for each capability that is active and hasn't been activated in this run.

    `loading` is a deferred capability that's being loaded right now, which isn't in the message history yet:
    it counts as active, along with the capabilities inside it, while its hooks run.
    """
    if loading is not None:
        ctx = replace(ctx, loaded_capability_ids={*ctx.loaded_capability_ids, loading})
    await _dispatcher(ctx).on_activate(ctx)


async def deactivate_capabilities(ctx: RunContext[AgentDepsT]) -> None:
    """Fire `on_deactivate` for every capability the run activated, in reverse order, shielded from cancellation."""
    with anyio.CancelScope(shield=True):
        await _dispatcher(ctx).on_deactivate(ctx)
