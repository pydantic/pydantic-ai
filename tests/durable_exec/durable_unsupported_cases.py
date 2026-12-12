"""A capability that can't run durably, and the per-run forms a durable run must refuse it in, written once.

Each engine's test module checks that its durability capability, or its deprecated wrapper agent, refuses
`DurableUnsupportedCapability` with the message `durable_unsupported_message` words from the engine's nouns.

This module must stay importable inside the Temporal workflow sandbox, which re-imports it: no engine imports.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from pydantic_ai.capabilities import AbstractCapability, AgentCapability, DynamicCapability
from pydantic_ai.capabilities.abstract import DeferLoading
from pydantic_ai.durable_exec import DurabilityEngineSpec
from pydantic_ai.tools import RunContext


@dataclass
class DurableUnsupportedCapability(AbstractCapability[Any]):
    """Refuses every durable engine, wording its reason with the engine's durable unit noun."""

    id: str | None = None
    defer_loading: DeferLoading = False

    def durable_unsupported_reason(self, spec: DurabilityEngineSpec) -> str | None:
        return f'it holds live state that {spec.durable_unit_noun} replay cannot restore'


def durable_unsupported_message(spec: DurabilityEngineSpec, *, wrapper: str | None = None) -> str:
    """The `UserError` message refusing `DurableUnsupportedCapability` under `spec`'s engine."""
    refused = f'`DurableUnsupportedCapability` does not support durable execution with {spec.engine_name}'
    if wrapper is not None:
        refused += f', so the deprecated `{wrapper}` cannot wrap an agent that uses it'
    return (
        f'{refused}: it holds live state that {spec.durable_unit_noun} replay cannot restore. '
        f'Use it on an agent that runs outside the {spec.durable_container_noun}.'
    )


def _resolve(ctx: RunContext[Any]) -> AbstractCapability[Any]:
    return DurableUnsupportedCapability()


RUN_CAPABILITY_CASES: dict[str, Callable[[], AgentCapability[Any]]] = {
    'instance': DurableUnsupportedCapability,
    'function': lambda: _resolve,
    'dynamic': lambda: DynamicCapability(_resolve),
}
"""The forms a run's `capabilities` can take, by test id: each must be refused once the run resolves it (#15737)."""
