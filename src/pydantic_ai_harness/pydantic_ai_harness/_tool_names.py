"""Shared tool-name matching helpers for harness capabilities."""

from __future__ import annotations

import warnings
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any

from opentelemetry.trace import NoOpTracer, get_current_span

from pydantic_ai.tools import RunContext, ToolSelector


def tool_name_exposes(name: str, original: str) -> bool:
    """Whether `name` is `original`, or `original` with a prefix a wrapper added."""
    return name == original or name.endswith(f'_{original}')


@dataclass
class SelectorCoverage:
    """One run's tool names offered to the model and calls a capability's `tools` selector matched."""

    offered: set[str] = field(default_factory=set[str])
    matched: int = 0

    def report(self, ctx: RunContext[Any], selector: ToolSelector[Any], *, owner: str, prefix: str) -> None:
        """Warn about listed names no tool in the run had, and record `<prefix>.matched_calls` on the run span."""
        if selector != 'all' and not callable(selector) and not isinstance(selector, Mapping):
            listed = {selector} if isinstance(selector, str) else set(selector)
            if missing := sorted(listed - self.offered):
                warnings.warn(
                    f'`{owner}(tools=...)` names {", ".join(map(repr, missing))}, which no tool in this run had, '
                    'so it checked no call to it. Match the names the agent exposes, including any toolset prefix.',
                    stacklevel=2,
                )
        span = get_current_span()
        if not isinstance(ctx.tracer, NoOpTracer) and span.is_recording():
            span.set_attribute(f'{prefix}.matched_calls', self.matched)
