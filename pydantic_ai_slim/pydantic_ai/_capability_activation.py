"""Run-wide activation of capabilities: when `on_activate` and `on_deactivate` fire, and what guarantees the pairing.

A run records each capability it activated in `RunContext._activated_capabilities`, which `CombinedCapability` consults to
fire `on_activate` once per activation, and which run teardown reads to deactivate whatever is still active.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import replace

import anyio

from ._deferred_capabilities import is_deferred
from ._run_context import AgentDepsT, RunContext
from .capabilities._deactivation import raise_deactivation_errors
from .capabilities.abstract import AbstractCapability
from .capabilities.combined import (
    CombinedCapability,
    _deactivate_in_order,  # pyright: ignore[reportPrivateUsage]
)


def _dispatcher(ctx: RunContext[AgentDepsT]) -> CombinedCapability[AgentDepsT]:
    root = ctx.root_capability
    assert root is not None, "activation needs the run's root capability"
    root_capability: AbstractCapability[AgentDepsT] = root
    # A run with a single capability has no combination to dispatch through.
    return root_capability if isinstance(root_capability, CombinedCapability) else CombinedCapability([root_capability])


async def activate_capabilities(
    ctx: RunContext[AgentDepsT], *, loading: str | None = None
) -> list[AbstractCapability[AgentDepsT]]:
    """Fire `on_activate` for each capability that is active and hasn't been activated in this run.

    `loading` is a deferred capability that's being loaded right now, which isn't in the message history yet:
    it counts as active, along with the capabilities inside it, while its hooks run.

    Returns the capabilities this call activated, in order of activation.
    """
    if loading is not None:
        ctx = replace(ctx, loaded_capability_ids={*ctx.loaded_capability_ids, loading})
    return await _dispatcher(ctx)._activate(ctx)  # pyright: ignore[reportPrivateUsage]


async def deactivate_unloaded(ctx: RunContext[AgentDepsT], unloaded: set[str]) -> None:
    """End only the activations named by this unload, leaving their toolsets entered until run teardown."""
    record = ctx._activated_capabilities  # pyright: ignore[reportPrivateUsage]
    selected = [cap for cap in record.values() if is_deferred(cap) and cap.id in unloaded]
    raise_deactivation_errors(await roll_back_activation(ctx, selected))


async def deactivate_capabilities(ctx: RunContext[AgentDepsT]) -> None:
    """Fire `on_deactivate` for every capability still active, in reverse order of activation, shielded from cancellation.

    Read straight off the activation record, so a capability activated inside a wrapper or a per-step
    `DynamicCapability` is deactivated at its own place in the order. Every one is deactivated before what they raised
    is raised.
    """
    record = ctx._activated_capabilities  # pyright: ignore[reportPrivateUsage]
    errors: list[Exception] = []
    with anyio.CancelScope(shield=True):
        for capability in list(reversed(record.values())):
            # A wrapper deactivated before it passes `on_deactivate` on to what it holds, which may have included this.
            if id(capability) in record:
                errors.extend(await _deactivate_in_order([capability], ctx))
    raise_deactivation_errors(errors)


async def roll_back_activation(
    ctx: RunContext[AgentDepsT], activated: Sequence[AbstractCapability[AgentDepsT]]
) -> list[Exception]:
    """Fire `on_deactivate`, shielded from cancellation, for the still-active ones of `activated`, in reverse order.

    `activated` is what one `activate_capabilities` call returned, so a load that fails undoes its own activation only,
    not that of a load of another capability running beside it. Returns what the hooks raised rather than raising it,
    so that none of them is skipped.
    """
    record = ctx._activated_capabilities  # pyright: ignore[reportPrivateUsage]
    errors: list[Exception] = []
    with anyio.CancelScope(shield=True):
        errors = await _deactivate_in_order(
            [capability for capability in reversed(activated) if id(capability) in record], ctx
        )
    return errors
