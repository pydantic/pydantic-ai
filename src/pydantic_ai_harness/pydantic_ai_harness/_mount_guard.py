"""Leaf protocol for capabilities that downgrade writable `CodeMode` mounts while active.

Kept separate from `plan_mode` so importing `code_mode` does not pull in `plan_mode`, `permissions`,
`planning`, `file_system`, or `sub_agents`.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any, Protocol, runtime_checkable

from pydantic_ai.capabilities import AbstractCapability, WrapperCapability
from pydantic_ai.tools import RunContext


@runtime_checkable
class ReadOnlyMountsGuard(Protocol):
    """Capability that downgrades `'read-write'` mounts to `'read-only'` while active."""

    def requires_read_only_mounts(self, ctx: RunContext[Any]) -> bool:
        """Whether `'read-write'` mounts must be downgraded to `'read-only'` for `ctx` right now."""
        ...


def requires_read_only_mounts(capabilities: Sequence[AbstractCapability[Any]], ctx: RunContext[Any]) -> bool:
    """Whether any capability in `capabilities` (walking wrappers and combinations) requires read-only mounts."""
    found: list[ReadOnlyMountsGuard] = []

    def visit(capability: AbstractCapability[Any]) -> None:
        if isinstance(capability, ReadOnlyMountsGuard):
            found.append(capability)
        elif isinstance(capability, WrapperCapability):
            capability.wrapped.apply(visit)

    for capability in capabilities:
        capability.apply(visit)
    return any(guard.requires_read_only_mounts(ctx) for guard in found)
