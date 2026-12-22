"""Tool kind of `PlanMode`'s `exit_plan_mode` tool, so other code can recognize it whatever it is named.

A leaf module: `_code_tools` keeps `exit_plan_mode` native in `CodeMode` and `IPythonCodeMode`, while
`plan_mode` imports `SubAgents` (which imports `_code_tools`), so keeping the kind here avoids a cycle.
"""

from __future__ import annotations

from typing_extensions import TypedDict

from pydantic_ai import ToolKind
from pydantic_ai.messages import ToolCallPart

EXIT_PLAN_MODE_TOOL_NAME = 'exit_plan_mode'
"""The tool an agent calls when its plan is ready for user approval."""


class ExitPlanModeArgs(TypedDict, total=False):
    """Arguments of an `exit_plan_mode` call."""

    summary: str
    """Concise summary of the proposed plan for the user to review."""


EXIT_PLAN_MODE_KIND = ToolKind('plan_mode', EXIT_PLAN_MODE_TOOL_NAME, args=ExitPlanModeArgs)
"""The kind of `PlanMode`'s `exit_plan_mode` tool, whatever it is named."""


class ExitPlanModeCallPart(ToolCallPart[ExitPlanModeArgs], kind=EXIT_PLAN_MODE_KIND):
    """A call to `PlanMode`'s `exit_plan_mode` tool, under whatever name it was offered."""
