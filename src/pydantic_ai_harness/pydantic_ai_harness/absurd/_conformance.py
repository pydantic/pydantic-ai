"""How Absurd runs each capability case and scenario: the cells of its support table that aren't `supported`.

`tests/harness/test_durable_absurd.py` checks every cell with `DurableEngineSuite`, on a real Absurd schema in
PostgreSQL, and `scripts/durable_exec_support.py` renders the docs table from it. It also lists the two
`BackgroundTools` scenarios, which `DurableEngineSuite` doesn't run: the engine's own tests measure them. Plain data:
it imports nothing from Absurd's SDK.
"""

from __future__ import annotations

from collections.abc import Mapping

from pydantic_ai.durable_exec._support import Recovery, Support, fell_back, ran_in_foreground

__all__ = ('RECOVERY', 'SUPPORT')

_FOREGROUND = (
    'the engine runs tool calls sequentially, so the tool runs in the foreground and returns its result inline'
)
_SEQUENTIAL_DEFAULT = f"{_FOREGROUND}; `parallel_execution_mode='sequential'` is the default"

RECOVERY = Recovery()
"""Absurd recovers a task by retrying it, which runs its handler again from the checkpoints stored in PostgreSQL."""

SUPPORT: Mapping[str, Support] = {
    'BackgroundTools.runs_in_background': Support('limited', _SEQUENTIAL_DEFAULT, check=ran_in_foreground, issue=13206),
    'BackgroundTools.survives_approval_wait': Support(
        'limited',
        f'{_SEQUENTIAL_DEFAULT}, so no call is in flight across the wait',
        check=ran_in_foreground,
        issue=13206,
    ),
    'BackgroundTools.reports_in_call_order': Support(
        'limited', f'{_SEQUENTIAL_DEFAULT}, so the results arrive in call order', check=ran_in_foreground, issue=13206
    ),
    'IPythonCodeMode': Support(
        'refused',
        "it refuses durable execution, as an engine can't replay a kernel's state",
        match='`IPythonCodeMode` does not support durable execution with',
        issue=14494,
    ),
    'ModelFallback': Support(
        'limited',
        "the fallback model's request is a step of its own, named after that model, in place of one of the step "
        "model's",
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
