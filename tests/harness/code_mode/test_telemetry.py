"""`CodeMode` says on the `run_code` call's `execute_tool` span why the call failed."""

from __future__ import annotations

import asyncio
import json
from collections.abc import AsyncIterator
from dataclasses import dataclass

import anyio.lowlevel
import pytest
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
from opentelemetry.util.types import AttributeValue

from pydantic_ai import Agent
from pydantic_ai.capabilities import AbstractCapability
from pydantic_ai.exceptions import UsageLimitExceeded
from pydantic_ai.messages import (
    ModelMessage,
    ModelResponse,
    TextPart,
    ToolCallPart,
)
from pydantic_ai.models.function import AgentInfo, DeltaToolCall, DeltaToolCalls, FunctionModel
from pydantic_ai.toolsets.function import FunctionToolset
from pydantic_ai.usage import UsageLimits
from pydantic_ai_harness.code_mode import CodeMode, CodeModeToolset
from tests._timeouts import READINESS_WAIT_TIMEOUT
from tests.harness.conftest import Instrumented

# Patched to make a feed fail outside the snippet the way a dead worker or a host-binding bug does.
MONTY_EXECUTOR_RUN = 'pydantic_ai_harness._monty_exec.MontyExecutor.run'


def code_mode_attributes(exporter: InMemorySpanExporter) -> list[tuple[str, dict[str, AttributeValue]]]:
    """Each span with `pydantic_ai.code_mode.*` attributes, as its name and those attributes, in the order the spans ended."""
    found = [
        (
            span.name,
            {key: value for key, value in (span.attributes or {}).items() if key.startswith('pydantic_ai.code_mode.')},
        )
        for span in exporter.get_finished_spans()
    ]
    return [(name, attributes) for name, attributes in found if attributes]


def run_code_snippets(*snippets: str) -> FunctionModel:
    """A model that sends each snippet to `run_code` in turn, then answers."""

    def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        sent = len(messages) // 2
        if sent == len(snippets):
            return ModelResponse(parts=[TextPart('done')])
        return ModelResponse(parts=[ToolCallPart(tool_name='run_code', args={'code': snippets[sent]})])

    return FunctionModel(respond)


async def failure_attributes(
    *snippets: str,
    capability: CodeMode[object] | None = None,
    instrumented: Instrumented,
) -> list[tuple[str, dict[str, AttributeValue]]]:
    instrumentation, exporter = instrumented(False)
    agent = Agent(
        run_code_snippets(*snippets),
        capabilities=[capability or CodeMode[object](), instrumentation],
    )

    @agent.tool_plain
    def add(a: int, b: int) -> int:
        return a + b

    await agent.run('go')
    return code_mode_attributes(exporter)


@dataclass
class CrashedError(Exception):
    """Stands in for `MontyCrashedError`, which Python cannot construct."""

    timed_out: bool


def run_code_span(*, budget_exhausted: bool = False, **failure: str | bool) -> tuple[str, dict[str, AttributeValue]]:
    """An `execute_tool run_code` span as `code_mode_attributes` lists it, with `failure` as `pydantic_ai.code_mode.*` keys."""
    attributes = {f'pydantic_ai.code_mode.{key}': value for key, value in failure.items()}
    return ('execute_tool run_code', {'pydantic_ai.code_mode.budget_exhausted': budget_exhausted, **attributes})


class TestRunCodeFailureTelemetry:
    async def test_a_successful_call_records_only_the_budget(self, instrumented: Instrumented):
        assert await failure_attributes('await add(a=1, b=2)', instrumented=instrumented) == [run_code_span()]

    @pytest.mark.parametrize(
        ('snippets', 'capability', 'expected'),
        [
            pytest.param(
                # Only the first snippet is type-checked, so a later one's syntax error comes from the parser.
                ('x = 1', 'def broken(:\n    pass'),
                None,
                [run_code_span(), run_code_span(error_kind='syntax')],
                id='syntax',
            ),
            pytest.param(
                ("await add(a='one', b=2)",),
                None,
                [run_code_span(error_kind='type_check')],
                id='type_check',
            ),
            pytest.param(
                ('1 / 0',),
                None,
                [run_code_span(error_kind='runtime')],
                id='runtime',
            ),
            pytest.param(
                ('x = [0] * 50_000_000',),
                CodeMode[object](resource_limits={'max_memory': 8 * 1024 * 1024}),
                [run_code_span(error_kind='resource_limit', limit='max_memory')],
                id='max_memory',
            ),
            pytest.param(
                ('x = 0\nwhile True:\n    x += 1',),
                CodeMode[object](resource_limits={'max_duration_seconds': 0.01}),
                [run_code_span(error_kind='resource_limit', limit='max_duration_seconds')],
                id='max_duration_seconds',
            ),
            pytest.param(
                ('await add(a=1, b=2)',),
                CodeMode[object](resource_limits={'max_suspensions': 1}),
                [run_code_span(error_kind='resource_limit', limit='max_suspensions')],
                id='max_suspensions',
            ),
            pytest.param(
                ('def f(n):\n    return f(n + 1)\nf(0)',),
                CodeMode[object](resource_limits={'max_recursion_depth': 10}),
                [run_code_span(error_kind='resource_limit', limit='max_recursion_depth')],
                id='max_recursion_depth',
            ),
            pytest.param(
                ('await add(a=1, b=2)\nawait add(a=3, b=4)',),
                CodeMode[object](max_tool_calls=1),
                [run_code_span(budget_exhausted=True, error_kind='runtime')],
                id='max_tool_calls',
            ),
            pytest.param(
                ('await add(a=1, b=2)\ntry:\n    await add(a=3, b=4)\nexcept RuntimeError:\n    pass',),
                CodeMode[object](max_tool_calls=1),
                [run_code_span(budget_exhausted=True)],
                id='max_tool_calls-caught',
            ),
        ],
    )
    async def test_a_sandbox_failure_is_recorded_by_kind(
        self,
        snippets: tuple[str, ...],
        capability: CodeMode[object] | None,
        expected: list[tuple[str, dict[str, AttributeValue]]],
        instrumented: Instrumented,
    ):
        assert await failure_attributes(*snippets, capability=capability, instrumented=instrumented) == expected

    @pytest.mark.parametrize(
        ('error', 'expected'),
        [
            pytest.param(CrashedError(timed_out=False), run_code_span(error_kind='crashed'), id='crashed'),
            pytest.param(RuntimeError('host binding failed'), run_code_span(error_kind='host'), id='host'),
        ],
    )
    async def test_a_failure_outside_the_snippet_is_recorded_by_kind(
        self,
        monkeypatch: pytest.MonkeyPatch,
        error: BaseException,
        expected: tuple[str, dict[str, AttributeValue]],
        instrumented: Instrumented,
    ):
        monkeypatch.setattr('pydantic_ai_harness._monty_turns.MontyCrashedError', CrashedError)

        async def fail(self: object, feed_start: object) -> object:
            raise error

        monkeypatch.setattr(MONTY_EXECUTOR_RUN, fail)

        assert await failure_attributes('1 + 1', instrumented=instrumented) == [expected]

    async def test_a_streamed_statement_that_failed_early_is_recorded_on_run_code(self, instrumented: Instrumented):
        """Eager execution runs statements before `run_code`'s span opens; the failure still lands on that span."""
        # The scanner holds the last full statement back, so `"held"` lets the failing one run eagerly.
        code = 'boom = await ready() // 0\n"held"\n"unused"'
        args = json.dumps({'code': code})
        fed = asyncio.Event()

        async def stream_once(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[DeltaToolCalls | str]:
            if len(messages) > 1:
                yield 'done'
                return
            yield {1: DeltaToolCall(name='run_code')}
            for offset in range(0, len(args), 8):
                yield {1: DeltaToolCall(json_args=args[offset : offset + 8])}
                await anyio.lowlevel.checkpoint()
            # Kept open until the statement runs, which only the eager feed can do before the stream ends.
            await asyncio.wait_for(fed.wait(), timeout=READINESS_WAIT_TIMEOUT)

        instrumentation, exporter = instrumented(False)
        agent = Agent(
            FunctionModel(stream_function=stream_once), capabilities=[CodeMode[object](eager=True), instrumentation]
        )

        @agent.tool_plain
        def ready() -> int:
            fed.set()
            return 1

        await agent.run('go')

        assert code_mode_attributes(exporter) == [run_code_span(error_kind='runtime')]

    async def test_a_call_ended_by_a_usage_limit_records_only_the_budget(self, instrumented: Instrumented):
        """Core's tool call limit ends the run inside a nested call, so `run_code` records no failure of its own."""
        instrumentation, exporter = instrumented(False)
        agent = Agent(
            run_code_snippets('await add(a=1, b=2)\nawait add(a=3, b=4)'),
            capabilities=[CodeMode[object](), instrumentation],
        )

        @agent.tool_plain
        def add(a: int, b: int) -> int:
            return a + b

        with pytest.raises(UsageLimitExceeded):
            await agent.run('go', usage_limits=UsageLimits(tool_calls_limit=2))

        assert code_mode_attributes(exporter) == [run_code_span()]


@dataclass
class ContributesCodeModeToolset(AbstractCapability[object]):
    """A user's capability that returns a `CodeModeToolset` from `get_toolset()`, so it owns `run_code`."""

    def get_toolset(self) -> CodeModeToolset[object]:
        def add(a: int, b: int) -> int:
            return a + b

        return CodeModeToolset(FunctionToolset[object](tools=[add]))


async def test_a_toolset_without_code_mode_still_records(instrumented: Instrumented) -> None:
    """Without `CodeMode` owning the call, the toolset records for its stand-in and the call doesn't fail."""
    instrumentation, exporter = instrumented(False)
    model = run_code_snippets('1 / 0', 'await add(a=1, b=2)')
    agent = Agent(model, capabilities=[ContributesCodeModeToolset(), instrumentation])

    result = await agent.run('go')

    assert result.output == 'done'
    assert code_mode_attributes(exporter) == [run_code_span(error_kind='runtime'), run_code_span()]
