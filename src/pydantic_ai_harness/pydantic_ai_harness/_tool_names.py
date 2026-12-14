"""Shared tool-name matching helpers for harness capabilities."""

from __future__ import annotations

import warnings
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any

from pydantic_ai.tools import RunContext, ToolSelector


def tool_name_exposes(name: str, original: str) -> bool:
    """Whether `name` is `original`, or `original` with a prefix a wrapper added."""
    return name == original or name.endswith(f'_{original}')


@dataclass
class SelectorCoverage:
    """One run's tool names offered to the model and calls a capability's `tools` selector matched."""

    offered: set[str] = field(default_factory=set[str])
    matched: int = 0
    reported: bool = False

    def report(self, ctx: RunContext[Any], selector: ToolSelector[Any], *, owner: str, prefix: str) -> None:
        """Warn about listed names no tool in the run had, and record the matched count as a `<prefix> coverage` span.

        `prefix` is the capability's `telemetry_namespace`. Reports once, so a run that fails and is then
        recovered by another capability's `on_run_error` is not reported again from `after_run`.
        """
        if self.reported:
            return
        self.reported = True
        if selector != 'all' and not callable(selector) and not isinstance(selector, Mapping):
            listed = {selector} if isinstance(selector, str) else set(selector)
            if missing := sorted(listed - self.offered):
                warnings.warn(
                    f'`{owner}(tools=...)` names {", ".join(map(repr, missing))}, which no tool in this run had, '
                    'so it checked no call to it. Match the names the agent exposes, including any toolset prefix.',
                    stacklevel=2,
                )
        ctx.instrumentation.record_decision(
            f'{prefix} coverage', attributes={f'pydantic_ai.{prefix}.matched_calls': self.matched}
        )
