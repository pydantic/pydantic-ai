"""A test every harness sandbox backend runs through its conformance class: startup is timed apart from the call."""

from __future__ import annotations

from collections.abc import Callable
from typing import ClassVar

from pydantic_ai import Agent
from pydantic_ai.models.test import TestModel
from pydantic_ai.tools import RunContext
from pydantic_ai.workspaces import WorkspaceBackend, WorkspaceRef
from tests.conftest import Instrumented


class StartupSpanCases:
    """Mixed into a backend's fake conformance class, next to `WorkspaceBackendSuite`.

    The suite supplies `fresh_backend`, and `attach_backend` where the backend can reconnect to a `ref`.
    """

    attaching_is_traced: ClassVar[bool] = True
    """False for a backend whose `ref` names an environment that is already running, so there is no startup to time."""

    async def test_startup_is_a_span_that_ends_before_the_call_that_needed_it(
        self,
        fresh_backend: Callable[[], WorkspaceBackend],
        attach_backend: Callable[[WorkspaceRef], WorkspaceBackend] | None,
        instrumented: Instrumented,
    ) -> None:
        """The call's span times the call alone, with the sandbox's startup beside it under the same tool call.

        A run with no `ref` records `workspace create`, and a run given the `ref` it made records `workspace attach`,
        each naming the backend's own provider and id. If the backend stopped getting ready before the call's span
        opened, startup would nest inside the call and stretch its duration.
        """
        instrumentation, exporter = instrumented(False)
        agent = Agent(TestModel(call_tools=['run_command']), deps_type=type(None), capabilities=[instrumentation])

        @agent.tool
        async def run_command(ctx: RunContext[None]) -> str:
            return (await ctx.workspace.run(['true'])).stdout

        created = fresh_backend()
        await agent.run('go', workspace=created)
        ref = created.ref
        assert ref is not None
        expected = [('workspace create', 'execute_tool run_command', 'workspace run', True, ref.provider, ref.id)]
        if attach_backend is not None:
            await agent.run('go', workspace=attach_backend(ref))
        if attach_backend is not None and self.attaching_is_traced:
            expected.append(
                ('workspace attach', 'execute_tool run_command', 'workspace run', True, ref.provider, ref.id)
            )

        spans = sorted(exporter.get_finished_spans(), key=lambda span: span.start_time or 0)
        names = {span.context.span_id: span.name for span in spans if span.context is not None}
        shapes: list[tuple[str, str, str | None, bool, object, object]] = []
        for index, span in enumerate(spans):
            if span.name not in ('workspace create', 'workspace attach'):
                continue
            assert span.parent is not None
            after = next((later for later in spans[index + 1 :] if later.parent == span.parent), None)
            attributes = span.attributes or {}
            shapes.append(
                (
                    span.name,
                    names[span.parent.span_id],
                    after.name if after is not None else None,
                    # The call starts once startup has ended, so the call's duration leaves startup out.
                    after is not None and (span.end_time or 0) <= (after.start_time or 0),
                    attributes.get('pydantic_ai.workspace.provider'),
                    attributes.get('pydantic_ai.workspace.id'),
                )
            )
        assert shapes == expected
