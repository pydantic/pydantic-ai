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
_ENQUEUE_IN_UNIT_MATCH = r'`ctx\.enqueue\(\)` is not supported inside a durable'
_ENQUEUE_IN_UNIT = Support(
    'refused',
    'a durable task replays from its record without running the code again, so an enqueued message would be lost',
    match=_ENQUEUE_IN_UNIT_MATCH,
    issue=7971,
)
_ID_LESS = Support(
    'refused',
    'its toolset has no id, which Prefect names the tasks of a function tool after',
    match='need to have a unique `id` in order to be used with Prefect',
    issue=9233,
)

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
    'BrowserUse': _ID_LESS,
    'Coder': _PART_TIMESTAMP_IN_KEY,
    'DeduplicateFileReads': _PART_TIMESTAMP_IN_KEY,
    'FileSystem': _PART_TIMESTAMP_IN_KEY,
    'IPythonCodeMode': Support(
        'refused',
        "it refuses durable execution, as an engine can't replay a kernel's state",
        match='`IPythonCodeMode` is not supported under durable execution',
        issue=14494,
    ),
    'ModelFallback': Support(
        'broken',
        "a retry runs the tool call after a failed attempt again, as the attempt's duration stays in its cache key",
        match=r'Call Tool: echo \(ran again\)',
        issue=15910,
    ),
    'PydanticAIDocs': _ID_LESS,
    'RepoContext': _PART_TIMESTAMP_IN_KEY,
    'RunContext.emit_from_tool': Support(
        'broken',
        "an event emitted in a task is not emitted again when recovery returns the task's recorded result",
        match=r"recovery lost \['event:tool'\]",
        issue=7971,
    ),
    'RunContext.emit_in_unit': Support(
        'broken',
        "an event emitted in a task is not emitted again when recovery returns the task's recorded result",
        match=r"recovery lost \['event:unit'\]",
        issue=7971,
    ),
    'RunContext.enqueue_from_tool': Support(
        'refused',
        'Prefect runs a function tool in a task, which refuses an enqueued message',
        match=_ENQUEUE_IN_UNIT_MATCH,
        issue=7971,
    ),
    'RunContext.enqueue_in_unit': _ENQUEUE_IN_UNIT,
    'BackgroundTools.survives_approval_wait': Support('refused', _NO_DURABLE_WAIT, match=_WAIT_REFUSED),
}
"""The cells that aren't `supported`, by case or scenario name."""
