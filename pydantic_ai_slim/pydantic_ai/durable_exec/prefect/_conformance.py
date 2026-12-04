"""How Prefect runs each capability case and scenario: the cells of its support table that aren't `supported`.

`tests/harness/test_durable_prefect.py` checks every cell with `DurableEngineSuite`, and
`scripts/durable_exec_support.py` renders the docs table from it. Plain data: it imports nothing from Prefect's SDK.
"""

from __future__ import annotations

from collections.abc import Mapping

from .._support import Recovery, Support

__all__ = ('RECOVERY', 'SUPPORT')

_WAIT_REFUSED = 'does not support waiting for external events yet'
_NO_DURABLE_WAIT = 'the engine has no durable wait for an outside answer, so a mid-run approval wait raises `UserError`'
_PART_TIMESTAMP_IN_KEY = Support(
    'broken',
    "a retry runs again the tasks after a workspace read, as the read's tool part, defined outside `pydantic_ai`, "
    'keeps its timestamp in their cache keys',
    match=r'\(ran again\)',
    issue=15909,
)

RECOVERY = Recovery()
"""Prefect recovers a flow run by retrying it: a task whose cache key the earlier attempt recorded returns its
result."""

SUPPORT: Mapping[str, Support] = {
    'Coder': _PART_TIMESTAMP_IN_KEY,
    'DeduplicateFileReads': _PART_TIMESTAMP_IN_KEY,
    'FileSystem': _PART_TIMESTAMP_IN_KEY,
    'IPythonCodeMode': Support(
        'refused',
        "it refuses durable execution, as an engine can't replay a kernel's state",
        match='`IPythonCodeMode` does not support durable execution with',
        issue=14494,
    ),
    'ModelFallback': Support(
        'broken',
        "a retry runs the tool call after a failed attempt again, as the attempt's duration stays in its cache key",
        match=r'Call Tool: echo \(ran again\)',
        issue=15910,
    ),
    'PydanticAIDocs': Support(
        'broken',
        'its `for_run` copy builds a new toolset, which Prefect refuses as one added at run time',
        match='cannot be added at runtime with Prefect',
        issue=14403,
    ),
    'RepoContext': _PART_TIMESTAMP_IN_KEY,
    'Timers': Support(
        'refused',
        'in-process timers cannot survive replay or worker restart',
        match='`Timers` does not support durable execution with',
    ),
    'BackgroundTools.survives_approval_wait': Support('refused', _NO_DURABLE_WAIT, match=_WAIT_REFUSED),
}
"""The cells that aren't `supported`, by case or scenario name."""
