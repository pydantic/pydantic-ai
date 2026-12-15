"""How Temporal runs each capability case and scenario: the cells of its support table that aren't `supported`.

`tests/harness/test_durable_temporal_replay.py` checks every cell with `DurableEngineSuite`, and
`scripts/durable_exec_support.py` renders the docs table from it. Plain data: it imports nothing from Temporal.
"""

from __future__ import annotations

from collections.abc import Mapping

from .._support import Recovery, Support

__all__ = ('RECOVERY', 'SUPPORT')

RECOVERY = Recovery()
"""Temporal recovers a workflow by replaying its event history."""

SUPPORT: Mapping[str, Support] = {
    'Advisor': Support(
        'refused',
        'local consultations run in an activity, which drops their `RunUsage`; pass `local=False` with a supported provider',
        match='`Advisor` does not support durable execution with',
    ),
    'BrowserUse': Support(
        'refused',
        "without `llm`, it needs the run's model, which an activity doesn't carry",
        match='`BrowserUse` does not support durable execution with',
    ),
    'IPythonCodeMode': Support(
        'refused',
        "it refuses durable execution, as an engine can't replay a kernel's state",
        match='`IPythonCodeMode` does not support durable execution with',
        issue=14494,
    ),
    'Timers': Support(
        'refused',
        'in-process timers cannot survive replay or worker restart',
        match='`Timers` does not support durable execution with',
    ),
}
"""The cells that aren't `supported`, by case or scenario name."""
