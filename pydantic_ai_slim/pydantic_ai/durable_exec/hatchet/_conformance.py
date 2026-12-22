"""How Hatchet runs each capability case and scenario: the cells of its support table that aren't `supported`.

`tests/harness/test_durable_hatchet.py` checks every cell with `DurableEngineSuite`, on an embedded Hatchet engine,
and `scripts/durable_exec_support.py` renders the docs table from it. Plain data: it imports nothing from the Hatchet
SDK.
"""

from __future__ import annotations

from collections.abc import Mapping

from pydantic_ai.durable_exec._support import Recovery, Support, fell_back

__all__ = ('RECOVERY', 'SUPPORT')

RECOVERY = Recovery()
"""Hatchet recovers a durable task by running it again, which replays its durable events from their record, serving
each recorded child task's result instead of running it again."""

SUPPORT: Mapping[str, Support] = {
    'IPythonCodeMode': Support(
        'refused',
        "it refuses durable execution, as an engine can't replay a kernel's state",
        match='`IPythonCodeMode` does not support durable execution with',
        issue=14494,
    ),
    'ModelFallback': Support(
        'limited',
        "the fallback model's request is a child task of its own, named after that model, in place of one of the "
        "step model's",
        check=fell_back('model.request', 'model.request.conformance:fallback'),
        issue=15912,
    ),
    'Timers': Support(
        'refused',
        'in-process timers cannot survive replay or worker restart',
        match='`Timers` does not support durable execution with',
    ),
}
"""The cells that aren't `supported`, by case or scenario name."""
