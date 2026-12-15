"""How Hatchet runs each capability case and scenario: the cells of its support table measured so far.

Hatchet doesn't run `DurableEngineSuite` yet (#12291), so it lists only the cells measured elsewhere:
`FunctionToolset.returns_file_shaped_data`, which its own engine tests measure, and `Timers`' refusal, which it makes
under every engine. `scripts/durable_exec_support.py` renders the docs table from it, showing every other cell as
untested. Plain data: it imports nothing from the Hatchet SDK.
"""

from __future__ import annotations

from collections.abc import Mapping

from pydantic_ai.durable_exec._support import Recovery, Support

__all__ = ('RECOVERY', 'SUPPORT')

RECOVERY = Recovery()
"""Hatchet recovers a durable task by running it again, which replays its durable events from their record."""

SUPPORT: Mapping[str, Support] = {
    'Advisor': Support(
        'refused',
        'local consultations run in a task, which drops their `RunUsage`; pass `local=False` with a supported provider',
        match='`Advisor` does not support durable execution with',
    ),
    'FunctionToolset.returns_file_shaped_data': Support('supported'),
    'Timers': Support(
        'refused',
        'in-process timers cannot survive replay or worker restart',
        match='`Timers` does not support durable execution with',
    ),
}
"""The cells measured so far, by case or scenario name."""
