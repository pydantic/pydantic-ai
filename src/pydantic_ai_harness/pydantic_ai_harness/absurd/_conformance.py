"""How Absurd runs each capability case and scenario: the cells of its support table measured so far.

Absurd doesn't run `DurableEngineSuite` yet (#12291), so it lists every cell measured elsewhere, `supported` ones
included: `BackgroundTools`' scenarios and `FunctionToolset.returns_file_shaped_data`, which its own engine tests
measure, and `Timers`' refusal, which it makes under every engine. `scripts/durable_exec_support.py` renders the docs
table from it, showing every other cell as untested. Plain data: it imports nothing from Absurd's SDK.
"""

from __future__ import annotations

from collections.abc import Mapping

from pydantic_ai.durable_exec._support import Recovery, Support, ran_in_foreground

__all__ = ('RECOVERY', 'SUPPORT')

_FOREGROUND = (
    'the engine runs tool calls sequentially, so the tool runs in the foreground and returns its result inline'
)
_SEQUENTIAL_DEFAULT = f"{_FOREGROUND}; `parallel_execution_mode='sequential'` is the default"

RECOVERY = Recovery()

SUPPORT: Mapping[str, Support] = {
    'Advisor': Support(
        'refused',
        'local consultations run in a step, which drops their `RunUsage`; pass `local=False` with a supported provider',
        match='`Advisor` does not support durable execution with',
    ),
    'FunctionToolset.returns_file_shaped_data': Support('supported'),
    'BackgroundTools.runs_in_background': Support('limited', _SEQUENTIAL_DEFAULT, check=ran_in_foreground, issue=13206),
    'BackgroundTools.survives_approval_wait': Support(
        'limited',
        f'{_SEQUENTIAL_DEFAULT}, so no call is in flight across the wait',
        check=ran_in_foreground,
        issue=13206,
    ),
    'Timers': Support(
        'refused',
        'in-process timers cannot survive replay or worker restart',
        match='`Timers` does not support durable execution with',
    ),
}
"""The cells measured so far, by case or scenario name."""
