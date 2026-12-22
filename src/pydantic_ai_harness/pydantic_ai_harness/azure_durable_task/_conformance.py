"""How Azure Durable Task runs each capability case and scenario: the cells of its support table measured so far.

Azure Durable Task doesn't run `DurableEngineSuite` yet (#12291), so it lists every cell measured elsewhere, `supported`
ones included: `BackgroundTools`' scenarios and `FunctionToolset.returns_file_shaped_data`, which its own engine tests
measure, and `Timers`' refusal, which it makes under every engine. `scripts/durable_exec_support.py` renders the docs
table from it, showing every other cell as untested. Plain data: it imports nothing from the Durable Task SDK.
"""

from __future__ import annotations

from collections.abc import Mapping

from pydantic_ai.durable_exec._support import Recovery, Support

__all__ = ('RECOVERY', 'SUPPORT')

_PLAIN_HANDLER = (
    "the scenario's handler is a plain callable, which orchestrator code can't run: a `HandleDeferredToolCalls` with an "
    '`id`, or `AskUser`, waits durably'
)
_PLAIN_HANDLER_REFUSED = 'needs `ask` to be a durable operation'

RECOVERY = Recovery()

SUPPORT: Mapping[str, Support] = {
    'FunctionToolset.returns_file_shaped_data': Support('supported'),
    'BackgroundTools.runs_in_background': Support('supported'),
    'BackgroundTools.reports_in_call_order': Support('supported'),
    'BackgroundTools.survives_approval_wait': Support('refused', _PLAIN_HANDLER, match=_PLAIN_HANDLER_REFUSED),
    'Timers': Support(
        'refused',
        'in-process timers cannot survive replay or worker restart',
        match='`Timers` does not support durable execution with',
    ),
}
"""The cells measured so far, by case or scenario name."""
