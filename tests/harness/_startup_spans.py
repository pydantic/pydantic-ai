"""A test every harness sandbox backend runs through its conformance class: startup is timed apart from the call."""

from __future__ import annotations

from collections.abc import Callable

from pydantic_ai import Agent
from pydantic_ai.models.test import TestModel
from pydantic_ai.tools import RunContext
from pydantic_ai.workspaces import WorkspaceBackend
from tests.conftest import Instrumented


class StartupSpanCases:
    """Mixed into a backend's fake conformance class, next to `WorkspaceBackendSuite`, which supplies `fresh_backend`."""

    async def test_startup_is_a_span_that_ends_before_the_call_that_needed_it(
        self, fresh_backend: Callable[[], WorkspaceBackend], instrumented: Instrumented
    ) -> None:
        """The call's span times the call alone, with the sandbox's startup beside it under the same tool call.

        If the backend stopped getting ready before the call's span opened, startup would nest inside the call and
        stretch its duration.
        """
        instrumentation, exporter = instrumented(False)
        agent = Agent(TestModel(call_tools=['run_command']), deps_type=type(None), capabilities=[instrumentation])

        @agent.tool
        async def run_command(ctx: RunContext[None]) -> str:
            return (await ctx.workspace.run(['true'])).stdout

        await agent.run('go', workspace=fresh_backend())

        spans = sorted(exporter.get_finished_spans(), key=lambda span: span.start_time or 0)
        names = {span.context.span_id: span.name for span in spans if span.context is not None}
        shapes: list[tuple[str, str, str | None, bool]] = []
        for index, span in enumerate(spans):
            if span.name not in ('workspace create', 'workspace attach'):
                continue
            assert span.parent is not None
            after = next((later for later in spans[index + 1 :] if later.parent == span.parent), None)
            shapes.append(
                (
                    span.name,
                    names[span.parent.span_id],
                    after.name if after is not None else None,
                    # The call starts once startup has ended, so the call's duration leaves startup out.
                    after is not None and (span.end_time or 0) <= (after.start_time or 0),
                )
            )
        assert shapes == [('workspace create', 'execute_tool run_command', 'workspace run', True)]
