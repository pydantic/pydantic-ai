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

_ENQUEUE_IN_UNIT_MATCH = r'`ctx\.enqueue\(\)` is not supported inside a durable'
_ENQUEUE_IN_UNIT = Support(
    'refused',
    'a durable step replays from its record without running the code again, so an enqueued message would be lost',
    match=_ENQUEUE_IN_UNIT_MATCH,
    issue=7971,
)
_ID_LESS = Support(
    'refused',
    'its toolset has no id, which AWS Lambda names the steps of a function tool after',
    match='need to have a unique `id` in order to be used with AWS Lambda',
    issue=9233,
)
_EVENT_LOST_IN_STEP = "an event emitted in a step is not emitted again when recovery returns the step's recorded result"
_LISTENER_LOST = Support(
    'broken',
    "a replay doesn't emit the file events its tools emitted in their steps, so the capability that reacts to them "
    "doesn't make its workspace calls again, and AWS Lambda detects the divergence",
    match=(
        r'NonDeterministicExecutionError: replay divergence at operation \d+: '
        r"recorded '[^']*capability__workspace\.call'"
    ),
    issue=7971,
)

RECOVERY = Recovery()
"""AWS Lambda recovers an execution by invoking its handler again, which serves each recorded step from its
checkpoint."""

SUPPORT: Mapping[str, Support] = {
    'BackgroundTools': Support(
        'broken',
        'the engine runs tool calls sequentially, so the call runs in the foreground and no later request delivers its '
        'result',
        match=r'the run recorded 2 `model\.request` units',
        issue=13206,
    ),
    'BrowserUse': _ID_LESS,
    'Coder': _LISTENER_LOST,
    'CompactOnRequest': Support(
        'broken',
        'its `for_run` copy builds a new toolset, which AWS Lambda refuses as one added at run time',
        match='cannot be added at runtime with AWS Lambda',
        issue=14403,
    ),
    'IPythonCodeMode': Support(
        'refused',
        "it refuses durable execution, as an engine can't replay a kernel's state",
        match='`IPythonCodeMode` is not supported under durable execution',
        issue=14494,
    ),
    'ModelFallback': Support(
        'broken',
        "a fallback model named by a string that `ResolveModelId` builds isn't carried across the boundary by name",
        match=r"The model instance '[^']+' was not registered with `AWSLambdaDurability`",
        issue=13249,
    ),
    'PydanticAIDocs': _ID_LESS,
    'RepoContext': _LISTENER_LOST,
    'RunContext.emit_from_tool': Support(
        'broken', _EVENT_LOST_IN_STEP, match=r"recovery lost \['event:tool'\]", issue=7971
    ),
    'RunContext.emit_in_unit': Support(
        'broken', _EVENT_LOST_IN_STEP, match=r"recovery lost \['event:unit'\]", issue=7971
    ),
    'RunContext.enqueue_from_tool': Support(
        'refused',
        'AWS Lambda runs a function tool in a step, which refuses an enqueued message',
        match=_ENQUEUE_IN_UNIT_MATCH,
        issue=7971,
    ),
    'RunContext.enqueue_in_unit': _ENQUEUE_IN_UNIT,
    'BackgroundTools.runs_in_background': Support('limited', _FOREGROUND, check=ran_in_foreground, issue=13206),
    'BackgroundTools.survives_approval_wait': Support(
        'limited', f'{_FOREGROUND}, so no call is in flight across the wait', check=ran_in_foreground, issue=13206
    ),
}
"""The cells that aren't `supported`, by case or scenario name."""
