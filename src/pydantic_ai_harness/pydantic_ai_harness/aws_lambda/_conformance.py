"""How AWS Lambda runs each capability case and scenario: the cells of its support table that aren't `supported`.

`tests/harness/test_durable_aws_lambda.py` checks every cell with `DurableEngineSuite`, on the in-process fake of the
durable context, and `scripts/durable_exec_support.py` renders the docs table from it. It also lists the two
`BackgroundTools` scenarios, which `DurableEngineSuite` doesn't run: the engine's own tests measure them. Plain data:
it imports nothing from AWS Lambda's SDK.
"""

from __future__ import annotations

from collections.abc import Mapping

from pydantic_ai.durable_exec._support import Recovery, Support, ran_in_foreground

__all__ = ('RECOVERY', 'SUPPORT')

_FOREGROUND = (
    'the engine runs tool calls sequentially, so the tool runs in the foreground and returns its result inline'
)

RECOVERY = Recovery()
"""AWS Lambda recovers an execution by invoking its handler again, which serves each recorded step from its
checkpoint."""

SUPPORT: Mapping[str, Support] = {
    'BackgroundTools': Support(
        'broken',
        'the engine runs tool calls sequentially, so `BackgroundTools` runs the call in the foreground, and warns: no '
        "follow-up delivers its result, which the suite can't count yet",
        match=r'the run recorded 2 `model\.request` units',
        issue=15912,
    ),
    'IPythonCodeMode': Support(
        'refused',
        "it refuses durable execution, as an engine can't replay a kernel's state",
        match='`IPythonCodeMode` does not support durable execution with',
        issue=14494,
    ),
    'ModelFallback': Support(
        'broken',
        "the fallback model makes the call under its own `model.request` unit, which the suite can't count yet",
        match=r'the run recorded 1 `model\.request` units',
        issue=15912,
    ),
    'PydanticAIDocs': Support(
        'broken',
        'its `for_run` copy builds a new toolset, which AWS Lambda refuses as one added at run time',
        match='cannot be added at runtime with AWS Lambda',
        issue=14403,
    ),
    'Timers': Support(
        'refused',
        'in-process timers cannot survive replay or worker restart',
        match='`Timers` does not support durable execution with',
    ),
    'BackgroundTools.runs_in_background': Support('limited', _FOREGROUND, check=ran_in_foreground, issue=13206),
    'BackgroundTools.survives_approval_wait': Support(
        'limited', f'{_FOREGROUND}, so no call is in flight across the wait', check=ran_in_foreground, issue=13206
    ),
}
"""The cells that aren't `supported`, by case or scenario name."""
