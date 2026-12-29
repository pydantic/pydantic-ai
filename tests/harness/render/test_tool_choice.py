"""`ToolOrOutput` across Render Workflows' JSON boundary."""

from __future__ import annotations

from render.workflows import Workflows

from pydantic_ai_harness import RenderWorkflows
from tests.tool_choice_read_back import TOOL_CHOICE_SITES, tool_choice_agent

from .conftest import RecordingTaskContext, run_agent_in_task


async def test_tool_choice_is_read_back() -> None:
    """A `ToolOrOutput` in the settings reaches a durable hook and the model as one.

    Not a VCR test: what's under test is the type that crosses the task boundary, which no provider sees.
    """
    runtime = RenderWorkflows[None](Workflows(), deps_type=type(None))
    seen: list[tuple[str, object]] = []
    agent = tool_choice_agent('tool_choice_read_back', runtime, seen)

    assert await run_agent_in_task(agent, runtime, RecordingTaskContext()) == 'done'
    assert seen == TOOL_CHOICE_SITES
