"""How Absurd runs each capability case and scenario: the cells of its support table that aren't `supported`.

`tests/harness/test_durable_absurd.py` checks every cell with `DurableEngineSuite`, on a real Absurd schema in
PostgreSQL, and `scripts/durable_exec_support.py` renders the docs table from it. It also lists the two
`BackgroundTools` scenarios, which `DurableEngineSuite` doesn't run: the engine's own tests measure them. Plain data:
it imports nothing from Absurd's SDK.
"""

from __future__ import annotations

from collections.abc import Mapping

from pydantic_ai.durable_exec._support import Recovery, Support, ran_in_foreground

__all__ = ('RECOVERY', 'SUPPORT')

_FOREGROUND = (
    'the engine runs tool calls sequentially, so the tool runs in the foreground and returns its result inline'
)
_SEQUENTIAL_DEFAULT = f"{_FOREGROUND}; `parallel_execution_mode='sequential'` is the default"
_NO_DURABLE_WAIT = 'the engine has no durable wait for an outside answer, so a mid-run approval wait raises `UserError`'
_WAIT_REFUSED = 'does not support waiting for external events yet'

_SIDE_EFFECTS_DROPPED = (
    "a tool call's checkpoint keeps only its return value, so a recovery doesn't emit or enqueue what the call did"
)
_RETRY_RERUNS = (
    "a tool call that ends in `ModelRetry` isn't checkpointed, so recovery runs it again, with the request it makes"
)

RECOVERY = Recovery()
"""Absurd recovers a task by retrying it, which runs its handler again from the checkpoints stored in PostgreSQL."""

SUPPORT: Mapping[str, Support] = {
    'BackgroundTools': Support(
        'broken',
        'the engine runs tool calls sequentially, so `BackgroundTools` runs the call in the foreground, and warns: no '
        "follow-up delivers its result, which the suite can't count yet",
        match=r'the run recorded 2 `model\.request` units',
        issue=15912,
    ),
    'BackgroundTools.runs_in_background': Support('limited', _SEQUENTIAL_DEFAULT, check=ran_in_foreground, issue=13206),
    'BackgroundTools.survives_approval_wait': Support('refused', _NO_DURABLE_WAIT, match=_WAIT_REFUSED),
    'ExaAgent': Support(
        'broken',
        "its `exa_agent` call isn't checkpointed, so recovery creates the Exa run again",
        match=r"the calls record \('capability__exa_agent\.resolve_run',\)",
        issue=15978,
    ),
    'IPythonCodeMode': Support(
        'refused',
        "it refuses durable execution, as an engine can't replay a kernel's state",
        match='`IPythonCodeMode` does not support durable execution with',
        issue=14494,
    ),
    'Memory': Support(
        'broken',
        _RETRY_RERUNS,
        match=(
            r"the calls record \('capability__memory\.load_snapshot', "
            r"'function_toolset__memory\.call_tool:write_memory', 'function_toolset__memory\.call_tool:search_memory'"
        ),
        issue=15978,
    ),
    'ModelFallback': Support(
        'broken',
        "the fallback model makes the call under its own `model.request` unit, which the suite can't count yet",
        match=r'the run recorded 1 `model\.request` units',
        issue=15912,
    ),
    'PydanticAIDocs': Support(
        'broken',
        'its `for_run` copy builds a new toolset, which Absurd refuses as one added at run time',
        match='cannot be added at runtime with Absurd',
        issue=14403,
    ),
    'RunContext.emit_from_tool': Support(
        'broken', _SIDE_EFFECTS_DROPPED, match=r"recovery lost \['event:tool'\]", issue=16204
    ),
    'RunContext.enqueue_from_tool': Support(
        'broken',
        _SIDE_EFFECTS_DROPPED,
        match=r"the run observed \[\], not \['enqueued:note from the tool'",
        issue=16204,
    ),
    'Timers': Support(
        'refused',
        'in-process timers cannot survive replay or worker restart',
        match='`Timers` does not support durable execution with',
    ),
    'WorkLog': Support(
        'broken',
        _RETRY_RERUNS,
        match=(
            r"the calls record \('function_toolset__work_log\.call_tool:search_work_log', "
            r"'capability__work_log\.append'\)"
        ),
        issue=15978,
    ),
    'YouResearch': Support(
        'broken',
        _RETRY_RERUNS,
        match=(
            r"the calls record \('function_toolset__you_research\.call_tool:answer', "
            r"'function_toolset__you_research\.call_tool:finance_research'\)"
        ),
        issue=15978,
    ),
}
"""The cells that aren't `supported`, by case or scenario name."""
