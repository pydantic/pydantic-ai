"""Absurd durability capability: checkpoint an agent's I/O into Absurd steps for crash-resume."""

from pydantic_ai_harness.absurd._capability import AbsurdDurability, AbsurdParallelExecutionMode
from pydantic_ai_harness.absurd._external_events import fail_external_event, resolve_external_event

__all__ = ['AbsurdDurability', 'AbsurdParallelExecutionMode', 'fail_external_event', 'resolve_external_event']
