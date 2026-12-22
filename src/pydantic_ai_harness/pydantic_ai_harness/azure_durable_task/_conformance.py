"""How Azure Durable Task runs each capability case and scenario: its support table's cells that aren't `supported`.

`tests/harness/test_durable_azure_durable_task.py` checks every cell with `DurableEngineSuite`, on an in-memory worker
that replays real SDK histories, and `scripts/durable_exec_support.py` renders the docs table from it. It also lists
the `BackgroundTools` scenarios, which `DurableEngineSuite` doesn't run: the engine's own tests measure them. Plain
data: it imports nothing from the Durable Task SDK.
"""

from __future__ import annotations

from collections.abc import Mapping

from pydantic_ai.durable_exec._support import Recovery, Support, fell_back

__all__ = ('RECOVERY', 'SUPPORT')

_PLAIN_HANDLER = (
    "the scenario's handler is a plain callable, which orchestrator code can't run: a `HandleDeferredToolCalls` with an "
    '`id`, or `AskUser`, waits durably'
)
_PLAIN_HANDLER_REFUSED = 'needs `ask` to be a durable operation'

RECOVERY = Recovery()
"""Durable Task recovers an orchestration by replaying the orchestrator from its history, which serves each recorded
activity's result."""

SUPPORT: Mapping[str, Support] = {
    'BackgroundTools.runs_in_background': Support('supported'),
    'BackgroundTools.reports_in_call_order': Support('supported'),
    'BackgroundTools.survives_approval_wait': Support('refused', _PLAIN_HANDLER, match=_PLAIN_HANDLER_REFUSED),
    'IPythonCodeMode': Support(
        'refused',
        "it refuses durable execution, as an engine can't replay a kernel's state",
        match='`IPythonCodeMode` does not support durable execution with',
        issue=14494,
    ),
    'ModelFallback': Support(
        'limited',
        "the fallback model's request is an activity of its own, named after that model, in place of one of the "
        "agent model's",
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
