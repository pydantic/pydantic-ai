"""Leaf protocol for capabilities that downgrade writable `CodeMode` mounts while active.

Kept separate from `plan_mode` so importing `code_mode` does not pull in `plan_mode`, `permissions`,
`planning`, `file_system`, or `sub_agents`.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any, Protocol, runtime_checkable

from pydantic_ai.capabilities import AbstractCapability
from pydantic_ai.tools import RunContext
from pydantic_ai_harness._capability_tree import capabilities_of_type


@runtime_checkable
class ReadOnlyMountsGuard(Protocol):
    """Capability that downgrades `'read-write'` mounts to `'read-only'` while active."""

    def requires_read_only_mounts(self, ctx: RunContext[Any]) -> bool:
        """Whether `'read-write'` mounts must be downgraded to `'read-only'` for `ctx` right now."""
        ...


def requires_read_only_mounts(capabilities: Sequence[AbstractCapability[Any]], ctx: RunContext[Any]) -> bool:
    """Whether any capability in `capabilities` (walking wrappers and combinations) requires read-only mounts."""
    return any(
        guard.requires_read_only_mounts(ctx) for guard in capabilities_of_type(capabilities, ReadOnlyMountsGuard)
    )
