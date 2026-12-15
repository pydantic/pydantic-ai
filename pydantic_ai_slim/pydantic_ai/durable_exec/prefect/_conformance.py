"""How Prefect runs each capability case and scenario: the cells of its support table that aren't `supported`.

`tests/harness/test_durable_prefect.py` checks every cell with `DurableEngineSuite`, and
`scripts/durable_exec_support.py` renders the docs table from it. Plain data: it imports nothing from Prefect's SDK.
"""

from __future__ import annotations

from collections.abc import Mapping

from .._support import Recovery, Support

__all__ = ('RECOVERY', 'SUPPORT')

RECOVERY = Recovery()
"""Prefect recovers a flow run by retrying it: a task whose cache key the earlier attempt recorded returns its
result."""

SUPPORT: Mapping[str, Support] = {
    'Advisor': Support(
        'refused',
        'local consultations run in a task, which drops their `RunUsage`; pass `local=False` with a supported provider',
        match='`Advisor` does not support durable execution with',
    ),
    'IPythonCodeMode': Support(
        'refused',
        "it refuses durable execution, as an engine can't replay a kernel's state",
        match='`IPythonCodeMode` does not support durable execution with',
        issue=14494,
    ),
    'ModelFallback': Support(
        'broken',
        "recovery works: the fallback model's request is a task of its own, named after that model, which the suite "
        "can't count as the run's model request yet",
        match=r'^the run recorded 1 `Model Request: function:respond:stream_response` units, not one per call',
        issue=15912,
    ),
    'Timers': Support(
        'refused',
        'in-process timers cannot survive replay or worker restart',
        match='`Timers` does not support durable execution with',
    ),
}
"""The cells that aren't `supported`, by case or scenario name."""
