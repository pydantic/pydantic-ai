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
_CACHE_KEY_DIFFERS = Support(
    'broken',
    'a retry runs again the tool calls and model requests of a capability without an `id`, as their cache keys differ '
    'every run',
    match=r'\(ran again\)',
    issue=13345,
)

RECOVERY = Recovery()
"""Prefect recovers a flow run by retrying it: a task whose cache key the earlier attempt recorded returns its
result."""

SUPPORT: Mapping[str, Support] = {
    'BackgroundTools': _CACHE_KEY_DIFFERS,
    'BrowserUse': _ID_LESS,
    'ClearToolResults': _CACHE_KEY_DIFFERS,
    'CodeMode': _CACHE_KEY_DIFFERS,
    'Coder': _CACHE_KEY_DIFFERS,
    'CompactOnRequest': Support(
        'broken',
        'its `for_run` copy builds a new toolset, which Prefect refuses as one added at run time',
        match='cannot be added at runtime with Prefect',
        issue=14403,
    ),
    'DeduplicateFileReads': _CACHE_KEY_DIFFERS,
    'FileSystem': _CACHE_KEY_DIFFERS,
    'IPythonCodeMode': Support(
        'refused',
        "it refuses durable execution, as an engine can't replay a kernel's state",
        match='`IPythonCodeMode` is not supported under durable execution',
        issue=14494,
    ),
    'IncludeToolReturnSchemas': _CACHE_KEY_DIFFERS,
    'Instrumentation': _CACHE_KEY_DIFFERS,
    'MCP': _CACHE_KEY_DIFFERS,
    'ModelFallback': Support(
        'broken',
        "a fallback model named by a string that `ResolveModelId` builds isn't carried across the boundary by name",
        match=r"The model instance '[^']+' was not registered with `PrefectDurability`",
        issue=13249,
    ),
    'Permissions': _CACHE_KEY_DIFFERS,
    'PrefixTools': _CACHE_KEY_DIFFERS,
    'PromptInjectionDefender': _CACHE_KEY_DIFFERS,
    'PydanticAIDocs': _ID_LESS,
    'RepairToolArguments': _CACHE_KEY_DIFFERS,
    'RepoContext': _CACHE_KEY_DIFFERS,
    'ReportToolErrors': _CACHE_KEY_DIFFERS,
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
    'SetToolMetadata': _CACHE_KEY_DIFFERS,
    'Shell': _CACHE_KEY_DIFFERS,
    'StepPersistence': _CACHE_KEY_DIFFERS,
    'SummarizingCompaction': _CACHE_KEY_DIFFERS,
    'SystemReminders': _CACHE_KEY_DIFFERS,
    'ToolBridge': _CACHE_KEY_DIFFERS,
    'ToolBudgets': _CACHE_KEY_DIFFERS,
    'ToolGuardrail': _CACHE_KEY_DIFFERS,
    'Toolset': _CACHE_KEY_DIFFERS,
    'TrajectoryJudge': _CACHE_KEY_DIFFERS,
    'WorkLog': Support(
        'broken',
        "a retry runs `append` again, as each record's timestamp, read from the clock in flow code, changes its "
        'cache key',
        match=r'work_log\.append \(ran again\)',
        issue=15573,
    ),
    'BackgroundTools.survives_approval_wait': Support('refused', _NO_DURABLE_WAIT, match=_WAIT_REFUSED),
}
"""The cells that aren't `supported`, by case or scenario name."""
