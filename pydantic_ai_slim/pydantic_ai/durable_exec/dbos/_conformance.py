"""How DBOS runs each capability case and scenario: the cells of its support table that aren't `supported`.

`tests/harness/test_durable_tool_io.py` checks every cell with `DurableEngineSuite`, and
`scripts/durable_exec_support.py` renders the docs table from it. Plain data: it imports nothing from DBOS.
"""

from __future__ import annotations

from collections.abc import Mapping

from .._support import Recovery, Support, ran_in_foreground

__all__ = ('RECOVERY', 'SUPPORT')

_NO_IN_FLIGHT = (
    '`ctx.in_flight` is unavailable under DBOS, so `BackgroundTools` runs the tool in the foreground, with a '
    '`UserWarning`, and returns its result inline'
)

RECOVERY = Recovery()
"""DBOS recovers a workflow by replaying its recorded steps."""

SUPPORT: Mapping[str, Support] = {
    'BackgroundTools.runs_in_background': Support('limited', _NO_IN_FLIGHT, check=ran_in_foreground, issue=16537),
    'BackgroundTools.survives_approval_wait': Support(
        'limited', f'{_NO_IN_FLIGHT}, so no call is in flight across the wait', check=ran_in_foreground, issue=16537
    ),
    'BackgroundTools.reports_in_call_order': Support(
        'limited', f'{_NO_IN_FLIGHT}, so the results arrive in call order', check=ran_in_foreground, issue=16537
    ),
    'BrowserUse': Support(
        'broken',
        "its browser agent's model requests don't run in DBOS steps, so recovery sends them again",
        # Recovery repeats exactly the browser agent's two requests, so it counts as the third and fourth.
        match=(
            r'recovery made a request again: \{(.*)\} became '
            r"\{\1, 'model\.unprompted_request\.3': 1, 'model\.unprompted_request\.4': 1\}$"
        ),
        issue=14885,
    ),
    'Coder': Support(
        'broken',
        "its `shell` call streams the command's output by polling the workspace beside the launcher, so how many "
        'workspace steps it records depends on timing, and a replay makes other steps than the run recorded',
        # A replay finds another step where it expected one, or no recorded result for a workspace call (the bare
        # `assert result is not None` in `durable_exec/_workspace.py`, which has no message).
        match=r'^recovery returned (DBOSUnexpectedStepError: .* was recorded when \S+ was expected|AssertionError: , not )',
        issue=18452,
    ),
    'IPythonCodeMode': Support(
        'refused',
        "it refuses durable execution, as an engine can't replay a kernel's state",
        match='`IPythonCodeMode` does not support durable execution with',
        issue=14494,
    ),
    'SubAgents': Support(
        'broken',
        "a plain delegation runs inline in the workflow, so recovery sends the delegate's model requests again",
        # Recovery repeats exactly the delegate's one request.
        match=r"recovery made a request again: \{(.*)'sub_agents\.helper': 1(.*)\} became \{\1'sub_agents\.helper': 2\2\}$",
        issue=16919,
    ),
    'Timers': Support(
        'refused',
        'in-process timers cannot survive replay or worker restart',
        match='`Timers` does not support durable execution with',
    ),
}
"""The cells that aren't `supported`, by case or scenario name."""
