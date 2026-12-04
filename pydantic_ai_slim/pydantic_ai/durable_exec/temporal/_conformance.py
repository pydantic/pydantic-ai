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
    'CompactOnRequest': Support(
        'broken',
        'its strategy runs in an activity, whose `RunContext` omits the `capabilities` it reads',
        match="'capabilities' is not available on 'TemporalRunContext'",
        issue=14403,
    ),
    'IPythonCodeMode': Support(
        'refused',
        "it refuses durable execution, as an engine can't replay a kernel's state",
        match='`IPythonCodeMode` does not support durable execution with',
        issue=14494,
    ),
    'PydanticAIDocs': Support(
        'broken',
        'its `for_run` copy builds a new toolset, which Temporal refuses as one added at run time',
        match='cannot be added at runtime with Temporal',
        issue=14403,
    ),
    'Timers': Support(
        'refused',
        'in-process timers cannot survive replay or worker restart',
        match='`Timers` does not support durable execution with',
    ),
}
"""The cells that aren't `supported`, by case or scenario name."""
