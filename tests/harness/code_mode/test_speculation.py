"""Tests for `CodeMode(speculate=...)`: early launch of sandbox calls from streamed `run_code` deltas.

Behavioral, through `Agent(..., capabilities=[CodeMode(...)])` with a streaming `FunctionModel`:
the model streams the `run_code` arguments in small chunks with an await point between them, so
speculative tasks get scheduled while "generation" is still in flight, and the tools themselves
record when and how often they ran.
"""

from __future__ import annotations

import asyncio
import dataclasses
import json
import re
from collections.abc import AsyncGenerator, AsyncIterable, AsyncIterator, Coroutine, Generator, Sequence
from contextlib import asynccontextmanager
from contextvars import Context
from dataclasses import dataclass, field
from typing import Any, TypeVar

import anyio
import pytest
from pydantic_monty import OsFunction

from pydantic_ai import Agent, RunContext, Tool, capture_run_messages
from pydantic_ai.capabilities import AbstractCapability, HandleDeferredToolCalls, ValidatedToolArgs
from pydantic_ai.exceptions import ApprovalRequired, ModelRetry, UsageLimitExceeded, UserError
from pydantic_ai.in_flight import InFlightRegistry, InFlightWork
from pydantic_ai.messages import (
    AgentStreamEvent,
    CapabilityEvent,
    ModelMessage,
    ModelResponse,
    PartDeltaEvent,
    PartEndEvent,
    PartStartEvent,
    TextPart,
    ToolCallPart,
    ToolCallPartDelta,
    ToolReturn,
    ToolReturnPart,
)
from pydantic_ai.models.function import AgentInfo, DeltaToolCall, DeltaToolCalls, FunctionModel
from pydantic_ai.models.test import TestModel
from pydantic_ai.tool_manager import ToolManager
from pydantic_ai.tools import DeferredToolRequests, DeferredToolResults, ToolDefinition, ToolDenied
from pydantic_ai.toolsets import AbstractToolset, WrapperToolset
from pydantic_ai.toolsets.abstract import ToolsetTool
from pydantic_ai.toolsets.function import FunctionToolset
from pydantic_ai.usage import RunUsage, UsageLimits
from pydantic_ai_harness import HarnessDeprecationWarning
from pydantic_ai_harness.code_mode import (
    CodeMode,
    CodeModeToolset,
    RunningCell,
    SpeculativeCallClaimedEvent,
    SpeculativeCallEvictedEvent,
    SpeculativeCallLaunchedEvent,
    SpeculativeCallMissedEvent,
    SpeculativeCallSettledEvent,
    SpeculativeCodeUpdateEvent,
    running_cell,
)
from pydantic_ai_harness.guardrails import ToolBlocked, ToolCallInfo, ToolGuardrail
from tests._timeouts import READINESS_WAIT_TIMEOUT

from .._recording_durability import RecordingDurability

T = TypeVar('T')


@dataclass
class ToolLog:
    """Observations the fake tools record for assertions."""

    calls: list[tuple[str, str]] = field(default_factory=list[tuple[str, str]])
    """(tool name, argument) per execution, in start order."""

    streaming_done: bool = False
    """Set by the model stream after its final chunk; tools read it at start."""

    started_during_stream: int = 0
    """How many tool executions began before the model finished streaming."""


def padded(code: str) -> str:
    """Append filler statements so earlier statements close with plenty of stream still to go.

    Against a real provider the gap between a closed statement and end-of-generation is the
    remaining decode; here the filler plays that role, giving launched tasks event-loop passes
    (one per chunk) to reach the tool body while the stream is still "generating".
    """
    filler = ''.join(f'\npad_{i} = {i}' for i in range(20))
    return f'{code}{filler}\n"ok"'


def _run_code_return_metadata(messages: list[ModelMessage]) -> dict[str, Any]:
    parts = [
        part
        for message in messages
        for part in message.parts
        if isinstance(part, ToolReturnPart) and part.tool_name == 'run_code'
    ]
    assert parts, 'no run_code ToolReturnPart in history'
    metadata: dict[str, Any] = parts[-1].metadata
    return metadata


def build_agent(
    log: ToolLog,
    code: str,
    capability: CodeMode[None],
    chunk_size: int = 16,
    extra_capabilities: Sequence[AbstractCapability[None]] = (),
    raw_args: str | None = None,
    name: str | None = None,
    tools: Sequence[Tool[None]] = (),
) -> Agent[None, str]:
    """Agent whose model streams one `run_code` call for `code` in `chunk_size` pieces."""

    async def stream_code(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[DeltaToolCalls | str]:
        if len(messages) > 1:
            # Two chunks so the text part produces a delta for an index the watcher never registered.
            yield 'do'
            yield 'ne'
            return
        args = raw_args if raw_args is not None else json.dumps({'code': code})
        log.streaming_done = False
        # Name-only first delta: the started part carries no arguments yet.
        yield {1: DeltaToolCall(name='run_code')}
        for offset in range(0, len(args), chunk_size):
            yield {1: DeltaToolCall(json_args=args[offset : offset + chunk_size])}
            # Yield to the event loop so launched speculation tasks actually make progress
            # mid-stream, the way tool latency overlaps decode against a real provider.
            await asyncio.sleep(0)
        log.streaming_done = True

    def call_code(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        """Non-streamed twin of `stream_code`: used when speculation is off and runs stay non-streaming."""
        if len(messages) > 1:
            return ModelResponse(parts=[TextPart('done')])
        log.streaming_done = True
        return ModelResponse(parts=[ToolCallPart(tool_name='run_code', args={'code': code})])

    model = FunctionModel(call_code, stream_function=stream_code)
    agent: Agent[None, str] = Agent(
        model, name=name, deps_type=type(None), tools=tools, capabilities=[capability, *extra_capabilities]
    )

    @agent.tool_plain
    async def search(query: str) -> str:
        """Return a canned result for `query`."""
        if not log.streaming_done:
            log.started_during_stream += 1
        log.calls.append(('search', query))
        await asyncio.sleep(0)
        return f'result:{query}'

    @agent.tool_plain
    async def side_effect(payload: str) -> str:
        """A tool deliberately kept off the allowlist."""
        if not log.streaming_done:  # pragma: no cover - would mean speculation launched it
            log.started_during_stream += 1
        log.calls.append(('side_effect', payload))
        return f'wrote:{payload}'

    @agent.tool_plain
    async def boom(payload: str) -> str:
        """A tool that always fails."""
        log.calls.append(('boom', payload))
        raise RuntimeError('kaboom')

    @agent.tool_plain
    async def approval_gate(value: int) -> str:
        """A tool that requires approval."""
        raise ApprovalRequired()

    @agent.tool_plain
    async def with_metadata(query: str) -> ToolReturn[str]:
        """A tool that returns a `ToolReturn` carrying metadata."""
        log.calls.append(('with_metadata', query))
        return ToolReturn(return_value=f'meta:{query}', metadata={'speculated': True})

    return agent


class TestSpeculation:
    async def test_literal_call_launches_during_stream_and_is_adopted(self):
        """A literal-args call streams past, launches early, and the snippet claims its result."""
        log = ToolLog()
        capability = CodeMode[None](speculate=['search'])
        agent = build_agent(log, padded('a = await search(query="alpha")\nprint(a)'), capability)

        result = await agent.run('go')

        assert result.output == 'done'
        assert log.calls == [('search', 'alpha')]
        assert log.started_during_stream == 1
        assert capability.speculation_stats.launched == 1
        assert capability.speculation_stats.adopted == 1
        assert capability.speculation_stats.evicted == 0

    async def test_launched_tool_is_attributed_as_its_cold_call_is(self):
        """A launched application tool isn't attributed to `CodeMode`, whose stream hook launched it.

        Not a VCR test: attribution is in-process run state, which a recorded provider exchange doesn't carry.
        """
        log = ToolLog()
        seen: dict[str, str | None] = {}

        active: dict[str, bool | None] = {}

        async def lookup(ctx: RunContext[None], query: str) -> str:
            seen[query] = ctx.attributed_capability_id
            active[query] = ctx.capability_active
            if query == 'launched':
                # Only a launch during streaming gets the stream hook's `CodeMode` context.
                assert not log.streaming_done
            return query

        capability = CodeMode[None](speculate=['lookup'])
        # `side_effect` isn't speculated, so nothing after it launches: the second `lookup` runs cold.
        code = padded(
            'a = await lookup(query="launched")\nb = await side_effect(payload="x")\nc = await lookup(query="cold")'
        )
        agent = build_agent(log, code, capability, tools=[Tool(lookup)])

        result = await agent.run('go')

        assert result.output == 'done'
        assert capability.speculation_stats.launched == 1
        assert capability.speculation_stats.adopted == 1
        assert seen == {'launched': None, 'cold': None}
        assert active == {'launched': None, 'cold': None}

    async def test_a_launched_call_sees_its_cell_as_streamed_so_far(self):
        seen: list[RunningCell | None] = []

        class RecordCells(AbstractCapability[None]):
            async def before_tool_execute(
                self, ctx: RunContext[None], *, call: ToolCallPart, tool_def: ToolDefinition, args: ValidatedToolArgs
            ) -> ValidatedToolArgs:
                if tool_def.name == 'search':
                    seen.append(running_cell(ctx))
                return args

        log = ToolLog()
        capability = CodeMode[None](speculate=['search'])
        code = padded('a = await search(query="alpha")\nprint(a)')
        agent = build_agent(log, code, capability, extra_capabilities=[RecordCells()])

        await agent.run('go')

        assert log.started_during_stream == 1
        [cell] = seen
        assert cell is not None
        # Launched once its call streamed, before the rest of the cell did.
        assert 'search(query="alpha")' in cell.code and 'print(a)' not in cell.code
        assert code.startswith(cell.code)
        assert [part.tool_name for part in cell.tool_calls.values()] == ['search']

    async def test_renamed_parameters_launch_under_their_schema_names(self):
        """A speculated call passes a keyword-named parameter to the tool under its schema name."""
        log = ToolLog()

        async def lookup(**kwargs: Any) -> str:
            # Speculation launches the call while the model is still streaming the snippet.
            assert not log.streaming_done
            log.started_during_stream += 1
            log.calls.append(('lookup', json.dumps(kwargs)))
            return 'found'

        tool = Tool[None].from_schema(
            lookup,
            name='lookup',
            description='Look up a sender.',
            json_schema={'type': 'object', 'properties': {'from': {'type': 'string'}}, 'required': ['from']},
        )
        capability = CodeMode[None](speculate=['lookup'])
        agent = build_agent(log, padded('a = await lookup(from_="alpha")\nprint(a)'), capability, tools=[tool])

        result = await agent.run('go')

        assert result.output == 'done'
        assert log.calls == [('lookup', '{"from": "alpha"}')]
        assert log.started_during_stream == 1
        assert capability.speculation_stats.adopted == 1

    async def test_disabled_by_default_runs_cold(self):
        """Without `speculate`, nothing launches early and behavior is unchanged."""
        log = ToolLog()
        capability = CodeMode[None]()
        agent = build_agent(log, padded('a = await search(query="alpha")\nprint(a)'), capability)

        result = await agent.run('go')

        assert result.output == 'done'
        assert log.calls == [('search', 'alpha')]
        assert log.started_during_stream == 0
        assert capability.speculation_stats.launched == 0

    async def test_non_allowlisted_tool_never_launches_early(self):
        """Only allowlisted tools speculate; others run cold even with literal arguments."""
        log = ToolLog()
        capability = CodeMode[None](speculate=['search'])
        code = padded('b = await side_effect(payload="x")\na = await search(query="alpha")\nprint(a, b)')
        agent = build_agent(log, code, capability)

        result = await agent.run('go')

        assert result.output == 'done'
        assert sorted(log.calls) == [('search', 'alpha'), ('side_effect', 'x')]
        assert log.started_during_stream == 0
        assert capability.speculation_stats.launched == 0
        assert capability.speculation_stats.adopted == 0

    async def test_variable_arguments_are_not_speculated(self):
        """A call whose argument is a variable has no literal identity to launch early."""
        log = ToolLog()
        capability = CodeMode[None](speculate=['search'])
        agent = build_agent(log, padded('q = "alpha"\na = await search(query=q)\nprint(a)'), capability)

        result = await agent.run('go')

        assert result.output == 'done'
        assert log.calls == [('search', 'alpha')]
        assert log.started_during_stream == 0
        assert capability.speculation_stats.launched == 0

    async def test_tool_passed_as_value_runs_cold(self):
        """A tool handed to a helper as a value has no literal call to launch; its dispatch runs cold (#19083)."""
        log = ToolLog()
        capability = CodeMode[None](speculate=['search'])
        code = padded('async def apply(fn):\n    return await fn(query="alpha")\nawait apply(search)')
        agent = build_agent(log, code, capability)

        result = await agent.run('go')

        assert result.output == 'done'
        assert log.calls == [('search', 'alpha')]
        assert capability.speculation_stats.launched == 0

    async def test_unclaimed_branch_launch_is_evicted(self):
        """A literal call in an untaken branch launches, is never claimed, and gets cancelled."""
        log = ToolLog()
        capability = CodeMode[None](speculate=['search'])
        code = padded('if False:\n    a = await search(query="never")\nb = await search(query="alpha")\nprint(b)')
        agent = build_agent(log, code, capability)

        result = await agent.run('go')

        assert result.output == 'done'
        # The wrong-branch launch may or may not reach the tool body before eviction, but the
        # snippet's own dispatch ran exactly once, with the taken branch's argument.
        assert log.calls.count(('search', 'alpha')) == 1
        assert capability.speculation_stats.launched == 2
        assert capability.speculation_stats.adopted == 1
        assert capability.speculation_stats.evicted == 1

    async def test_both_arms_of_a_conditional_launch(self):
        """Literal calls in both arms launch; the taken arm claims, the untaken arm is evicted."""
        log = ToolLog()
        capability = CodeMode[None](speculate=['search'])
        code = padded(
            'if False:\n    a = await search(query="alpha")\nelse:\n    a = await search(query="beta")\nprint(a)'
        )
        agent = build_agent(log, code, capability)

        result = await agent.run('go')

        assert result.output == 'done'
        # The taken arm's dispatch adopted its launch: the tool body ran once for beta.
        assert log.calls.count(('search', 'beta')) == 1
        assert capability.speculation_stats.launched == 2
        assert capability.speculation_stats.adopted == 1
        assert capability.speculation_stats.evicted == 1

    async def test_identical_call_in_both_arms_launches_per_occurrence(self):
        """Occurrence-exact multiplicity is syntactic: exclusive arms still launch twice.

        The dedupe in the streaming scan counts demand per occurrence and compares against
        launches already in flight from other parts; it does not reason about branch
        exclusivity within a part. Whichever arm runs claims one launch, the other launch
        is evicted at commit.
        """
        log = ToolLog()
        capability = CodeMode[None](speculate=['search'])
        code = padded(
            'if False:\n    a = await search(query="same")\nelse:\n    a = await search(query="same")\nprint(a)'
        )
        agent = build_agent(log, code, capability)

        result = await agent.run('go')

        assert result.output == 'done'
        assert capability.speculation_stats.launched == 2
        assert capability.speculation_stats.adopted == 1
        assert capability.speculation_stats.evicted == 1

    async def test_loop_body_literal_call_launches_once(self):
        """A literal call in a loop launches per occurrence, not per iteration.

        Iteration one claims the single launch; iteration two finds the queue empty and
        runs cold as a miss. Reachability is predicted, trip counts are not.
        """
        log = ToolLog()
        capability = CodeMode[None](speculate=['search'])
        code = padded(
            'results = []\nfor i in [1, 2]:\n    r = await search(query="fixed")\n    results.append(r)\nprint(results)'
        )
        agent = build_agent(log, code, capability)

        result = await agent.run('go')

        assert result.output == 'done'
        # Tool body ran twice: once inside the adopted launch, once cold for iteration two.
        assert log.calls.count(('search', 'fixed')) == 2
        assert capability.speculation_stats.launched == 1
        assert capability.speculation_stats.adopted == 1
        assert capability.speculation_stats.evicted == 0

    async def test_repeated_identical_calls_launch_and_adopt_per_occurrence(self):
        """N identical dispatches claim N launches; nondeterministic results never collapse."""
        log = ToolLog()
        capability = CodeMode[None](speculate=['search'])
        code = padded('a = await search(query="alpha")\nb = await search(query="alpha")\nprint(a, b)')
        agent = build_agent(log, code, capability)

        result = await agent.run('go')

        assert result.output == 'done'
        assert log.calls == [('search', 'alpha'), ('search', 'alpha')]
        assert capability.speculation_stats.launched == 2
        assert capability.speculation_stats.adopted == 2

    async def test_broken_code_stream_speculates_nothing(self):
        """A snippet that never parses launches nothing and leaves the retry path untouched."""
        log = ToolLog()
        capability = CodeMode[None](speculate=['search'])
        agent = build_agent(log, 'a = await search(query="alpha"\nprint(a)', capability)

        result = await agent.run('go')

        assert result.output == 'done'
        assert capability.speculation_stats.launched == 0


@asynccontextmanager
async def prepared_toolset(
    tools: Sequence[Tool[None]],
    capability: CodeMode[None],
) -> AsyncGenerator[tuple[CodeMode[None], CodeModeToolset[None], RunContext[None], ToolsetTool[None]]]:
    """A run-scoped `CodeMode` and its entered toolset, with the context an agent run would install.

    The buffer and the capability registry are what let `run_code` and the stream hook emit
    capability events outside a real run; the tool manager is what routes the stream hook to
    the toolset. The wrapper toolset is installed as the run installs it, run as the capability's
    own code, so `run_code` is attributed to the capability.
    """
    buffer: list[AgentStreamEvent] = []
    ctx = RunContext[None](deps=None, model=TestModel(), usage=RunUsage(), _event_stream_buffer=buffer)
    # The run owns the registry and closes it as it ends, which is what cancels unclaimed launches. `RunContext`
    # has no public way to install or close one outside a run, and these tests drive the stream hook and
    # `run_code` dispatch directly, so the fixture sets the private field and closes the registry as a run does.
    registry = InFlightRegistry(buffer)
    ctx._in_flight = registry  # pyright: ignore[reportPrivateUsage]
    run_capability = await capability.for_run(ctx)
    ctx.capabilities = {'code_mode': run_capability}
    wrapper = run_capability.get_wrapper_toolset(FunctionToolset[None](tools=tools))
    assert isinstance(wrapper, CodeModeToolset)
    root = _RunAsCapability(wrapped=wrapper, capability=run_capability)
    try:
        async with root:
            manager = await ToolManager(toolset=root).for_run_step(ctx)
            ctx.tool_manager = manager
            assert manager.tools is not None
            run_code = manager.tools['run_code']
            active = run_code.toolset
            assert isinstance(active, CodeModeToolset)
            yield run_capability, active, ctx, run_code
    finally:
        await registry._aclose(raise_callback_errors=False)  # pyright: ignore[reportPrivateUsage]


@dataclass
class _RunAsCapability(WrapperToolset[None]):
    """Runs a capability's wrapper toolset as the capability's own code, as a run does, but not its tool calls.

    A run attributes the wrapper's `for_run_step` and `get_tools` to the capability that returned it, so `run_code` is
    attributed to `CodeMode`. A tool call is attributed through its tool's `capability_id` instead. The fixture
    doesn't call `for_run`, so it isn't overridden here.
    """

    capability: AbstractCapability[None]

    async def for_run_step(self, ctx: RunContext[None]) -> AbstractToolset[None]:
        return await super().for_run_step(ctx.attributed_to(self.capability))

    async def get_tools(self, ctx: RunContext[None]) -> dict[str, ToolsetTool[None]]:
        return await super().get_tools(ctx.attributed_to(self.capability))


async def observe(capability: CodeMode[None], ctx: RunContext[None], events: Sequence[AgentStreamEvent]) -> None:
    """Call the stream hook with the context a run gives a capability's hooks."""
    async for _ in capability.wrap_run_event_stream(ctx.attributed_to(capability), stream=_PlainEventStream(events)):
        pass


def emitted(ctx: RunContext[None]) -> list[CapabilityEvent]:
    """Drain the capability events emitted into a prepared context's buffer."""
    buffer = ctx._event_stream_buffer  # pyright: ignore[reportPrivateUsage]
    assert buffer is not None
    events = [event for event in buffer if isinstance(event, CapabilityEvent)]
    buffer.clear()
    return events


def run_code_context(ctx: RunContext[None], tool_call_id: str) -> RunContext[None]:
    return dataclasses.replace(ctx, tool_call_id=tool_call_id, tool_name='run_code')


class _PlainEventStream:
    """An async iterable of events that is not an async generator, so it has no `aclose`."""

    def __init__(self, events: Sequence[AgentStreamEvent]) -> None:
        self._events = list(events)

    def __aiter__(self) -> _PlainEventStream:
        return self

    async def __anext__(self) -> AgentStreamEvent:
        if not self._events:
            raise StopAsyncIteration
        return self._events.pop(0)


class TestSpeculationEdgeCases:
    async def test_inactive_during_durable_execution(self):
        """Under a durable executor, nothing launches early and dispatches simply miss the store."""
        log = ToolLog()
        capability = CodeMode[None](speculate=['search'])
        code = padded('a = await search(query="alpha")\nprint(a)')
        agent = build_agent(log, code, capability, extra_capabilities=[RecordingDurability()], name='speculative')

        result = await agent.run('go')

        assert result.output == 'done'
        assert log.calls == [('search', 'alpha')]
        assert log.started_during_stream == 0
        assert capability.speculation_stats.launched == 0

    async def test_speculated_tool_error_surfaces_at_claim(self):
        """A failed launch delivers its error where the cold call would have raised it."""
        log = ToolLog()
        capability = CodeMode[None](speculate=['boom'])
        agent = build_agent(log, padded('a = await boom(payload="x")\nprint(a)'), capability)

        result = await agent.run('go')

        assert result.output == 'done'
        assert log.calls == [('boom', 'x')]
        assert capability.speculation_stats.launched == 1
        assert capability.speculation_stats.adopted == 1

    async def test_denied_speculated_call_records_denial(self):
        """A handler denial reached through a launch is recorded and raised like a cold denial."""

        async def deny_all(ctx: RunContext[None], requests: DeferredToolRequests) -> DeferredToolResults:
            return DeferredToolResults(
                approvals={call.tool_call_id: ToolDenied(message='nope') for call in requests.approvals}
            )

        log = ToolLog()
        capability = CodeMode[None](speculate=['approval_gate'])
        code = padded('a = await approval_gate(value=1)\nprint(a)')
        agent = build_agent(log, code, capability, extra_capabilities=[HandleDeferredToolCalls(handler=deny_all)])

        result = await agent.run('go')

        assert result.output == 'done'
        assert capability.speculation_stats.launched == 1
        assert capability.speculation_stats.adopted == 1

    async def test_unhandled_approval_in_speculated_call_becomes_user_error(self):
        """With no handler capability, a launch hitting `ApprovalRequired` mirrors the cold error."""
        log = ToolLog()
        capability = CodeMode[None](speculate=['approval_gate'])
        agent = build_agent(log, padded('a = await approval_gate(value=1)\nprint(a)'), capability)

        result = await agent.run('go')

        assert result.output == 'done'
        assert capability.speculation_stats.launched == 1
        assert capability.speculation_stats.adopted == 1

    async def test_tool_return_metadata_survives_adoption(self):
        """A `ToolReturn`-returning tool keeps its metadata on the adopted nested return part."""
        log = ToolLog()
        capability = CodeMode[None](speculate=['with_metadata'])
        agent = build_agent(log, padded('a = await with_metadata(query="m")\nprint(a)'), capability)

        result = await agent.run('go')

        assert result.output == 'done'
        assert log.calls == [('with_metadata', 'm')]
        assert capability.speculation_stats.adopted == 1

    async def test_malformed_argument_stream_launches_nothing(self):
        """Arguments that never decode as JSON produce no launches and no watcher crash."""
        log = ToolLog()
        capability = CodeMode[None](speculate=['search'])
        agent = build_agent(log, '', capability, raw_args='this is not json at all')

        result = await agent.run('go')

        assert result.output == 'done'
        assert capability.speculation_stats.launched == 0

    async def test_rekeyed_part_id_still_claims_by_exact_arguments(self):
        """A launch recorded under the streamed part id is claimable under a different execution id.

        Some providers re-key a tool call between its streamed part and its executed form;
        strict per-part lookup would turn every launch into a silent miss. The purity promise
        makes an exact `(function, arguments)` match from another watch interchangeable.
        """

        def search(query: str) -> str:
            """Return a canned result."""
            return f'result:{query}'

        code = 'a = await search(query="alpha")\nprint(a)\na'
        async with prepared_toolset([Tool(search)], CodeMode[None](speculate=['search'])) as (
            run_capability,
            toolset,
            ctx,
            run_code,
        ):
            await observe(
                run_capability,
                ctx,
                [
                    PartStartEvent(index=0, part=ToolCallPart(tool_name='run_code', args={}, tool_call_id='streamed')),
                    PartDeltaEvent(index=0, delta=ToolCallPartDelta(args_delta={'code': code})),
                ],
            )
            assert run_capability.speculation_stats.launched == 1

            result = await toolset.call_tool('run_code', {'code': code}, run_code_context(ctx, 'rekeyed'), run_code)

        assert isinstance(result, ToolReturn)
        assert "'result': 'result:alpha'" in repr(result.return_value)
        assert run_capability.speculation_stats.adopted == 1
        claimed = [event for event in emitted(ctx) if isinstance(event, SpeculativeCallClaimedEvent)]
        assert [event.tool_call_id for event in claimed] == ['rekeyed']

    @pytest.mark.parametrize('cancelled', [False, True], ids=['raised', 'cancelled'])
    async def test_exceptional_launch_is_consumed_before_a_retry(self, cancelled: bool) -> None:
        class PanicException(BaseException):
            """Match the recoverable native panic without letting it escape the pytest task."""

        failure = asyncio.CancelledError if cancelled else PanicException
        settled = asyncio.Event()
        calls = 0

        async def search(query: str) -> str:
            nonlocal calls
            calls += 1
            if calls == 1:
                settled.set()
                raise failure('speculative failure')
            return query

        code = 'query = "x"\nresult = await search(query=query)\nresult'
        streamed_code = 'await search(query="x")\n'
        async with prepared_toolset([Tool(search)], CodeMode[None](speculate=['search'])) as (
            capability,
            toolset,
            ctx,
            run_code,
        ):
            await observe(
                capability,
                ctx,
                [
                    PartStartEvent(index=0, part=ToolCallPart(tool_name='run_code', args={}, tool_call_id='streamed')),
                    PartDeltaEvent(index=0, delta=ToolCallPartDelta(args_delta={'code': streamed_code})),
                ],
            )
            assert capability.speculation_stats.launched == 1
            await asyncio.wait_for(settled.wait(), timeout=5)
            await observe(
                capability,
                ctx,
                [
                    PartEndEvent(
                        index=0,
                        part=ToolCallPart(tool_name='run_code', args={'code': streamed_code}, tool_call_id='streamed'),
                    )
                ],
            )

            (first,) = await asyncio.gather(
                toolset.call_tool('run_code', {'code': code}, run_code_context(ctx, 'attempt-1'), run_code),
                return_exceptions=True,
            )
            assert isinstance(first, asyncio.CancelledError if cancelled else ModelRetry)
            (result,) = await asyncio.gather(
                toolset.call_tool('run_code', {'code': code}, run_code_context(ctx, 'attempt-2'), run_code),
                return_exceptions=True,
            )

        assert isinstance(result, ToolReturn)
        assert result.return_value == 'x'
        assert calls == 2
        assert len([event for event in emitted(ctx) if isinstance(event, SpeculativeCallSettledEvent)]) == 1

    async def test_failed_snippet_keeps_launches_for_the_retry(self):
        """A snippet that dies before dispatching keeps its launches; the retry claims them.

        Syntax and type errors fail the feed before any call dispatches. Evicting there
        turned every launch of a failed attempt into waste, and retries relaunched work
        that was already running. The retry's fresh part id adopts the surviving launches
        through the cross-watch claim, and the streaming dedupe keeps the retry from
        double-launching them.
        """
        log = ToolLog()
        attempts: list[int] = []
        capability = CodeMode[None](speculate=['search'])
        good = padded('a = await search(query="alpha")\nprint(a)')

        async def stream_attempts(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[DeltaToolCalls | str]:
            prior_calls = sum(
                1 for m in messages if isinstance(m, ModelResponse) for p in m.parts if isinstance(p, ToolCallPart)
            )
            if prior_calls >= 2:
                yield 'done'
                return
            attempts.append(prior_calls)
            if prior_calls == 0:
                # Same literal call, then a name Monty's type check rejects.
                code = 'a = await search(query="alpha")\nundefined_name'
            else:
                code = good
            args = json.dumps({'code': code})
            yield {1: DeltaToolCall(name='run_code')}
            for offset in range(0, len(args), 16):
                yield {1: DeltaToolCall(json_args=args[offset : offset + 16])}
                await asyncio.sleep(0)

        def search(query: str) -> str:
            """Return a canned result."""
            log.calls.append(('search', query))
            return f'result:{query}'

        agent: Agent[None, str] = Agent(
            FunctionModel(stream_function=stream_attempts),
            deps_type=type(None),
            capabilities=[capability],
            tools=[Tool(search)],
        )

        result = await agent.run('go')

        assert result.output == 'done'
        assert len(attempts) == 2
        # One launch total: the failed attempt's launch survived, the retry deduped
        # against it and claimed it. The tool body ran once.
        assert capability.speculation_stats.launched == 1
        assert capability.speculation_stats.adopted == 1
        assert log.calls == [('search', 'alpha')]

    async def test_execution_prefetch_runs_sequential_awaits_concurrently(self):
        """Literal calls the stream never saw all launch before Monty starts executing.

        The tools deadlock unless both are started before either finishes, so the test
        passes only when the prefetch actually runs them concurrently.
        """
        ping_started = asyncio.Event()
        pong_started = asyncio.Event()

        async def ping() -> str:
            """Wait for pong to start, then return."""
            ping_started.set()
            await asyncio.wait_for(pong_started.wait(), timeout=5)
            return 'ping'

        async def pong() -> str:
            """Wait for ping to start, then return."""
            pong_started.set()
            await asyncio.wait_for(ping_started.wait(), timeout=5)
            return 'pong'

        code = 'a = await ping()\nb = await pong()\na + b'
        async with prepared_toolset([Tool(ping), Tool(pong)], CodeMode[None](speculate=['ping', 'pong'])) as (
            run_capability,
            toolset,
            ctx,
            run_code,
        ):
            result = await toolset.call_tool('run_code', {'code': code}, run_code_context(ctx, 'exec-1'), run_code)

        assert isinstance(result, ToolReturn)
        assert repr(result.return_value) == "'pingpong'"
        assert run_capability.speculation_stats.launched == 2
        assert run_capability.speculation_stats.adopted == 2
        launches = [event for event in emitted(ctx) if isinstance(event, SpeculativeCallLaunchedEvent)]
        assert [event.phase for event in launches] == ['execution', 'execution']
        assert {event.tool_call_id for event in launches} == {'exec-1'}

    async def test_execution_prefetch_skips_container_bodies_and_caps_launches(self):
        """The prefetch launches only calls in execution position, and the per-part cap holds.

        The 33rd literal call is past the cap, so it dispatches cold as the part's one miss.
        """
        started: list[str] = []

        def search(query: str) -> str:
            """Return a canned result."""
            started.append(query)
            return f'result:{query}'

        # The def body and the lambda hold eligible-looking calls that must not launch:
        # the AST extractor skips container statements and container children.
        skip_shapes = 'def helper():\n    return search(query="never")\nfn = lambda: search(query="never")\n'
        big = skip_shapes + '\n'.join(f'x{i} = await search(query="q{i}")' for i in range(33)) + '\nx32'
        async with prepared_toolset([Tool(search)], CodeMode[None](speculate=['search'])) as (
            run_capability,
            toolset,
            ctx,
            run_code,
        ):
            result = await toolset.call_tool('run_code', {'code': big}, run_code_context(ctx, 'p1'), run_code)

        assert isinstance(result, ToolReturn)
        assert repr(result.return_value) == "'result:q32'"
        assert 'never' not in started
        assert run_capability.speculation_stats.launched == 32
        assert run_capability.speculation_stats.adopted == 32
        assert run_capability.speculation_stats.evicted == 0
        metadata: dict[str, Any] = result.metadata or {}
        assert metadata['speculation'] == {
            'hits': 32,
            'hidden_ms': metadata['speculation']['hidden_ms'],
            'misses': 1,
            'wasted': 0,
        }
        misses = [event for event in emitted(ctx) if isinstance(event, SpeculativeCallMissedEvent)]
        assert [event.nested_tool_call_id for event in misses] == ['p1__33']

    async def test_execution_prefetch_launches_only_the_deficit(self):
        """Streamed launches count against the prefetch, so FIFO multiplicity stays exact."""

        def search(query: str) -> str:
            """Return a canned result."""
            return f'result:{query}'

        streamed = 'a = await search(query="alpha")\nprint(a)\n'
        code = 'a = await search(query="alpha")\nb = await search(query="alpha")\nb'
        async with prepared_toolset([Tool(search)], CodeMode[None](speculate=['search'])) as (
            run_capability,
            toolset,
            ctx,
            run_code,
        ):
            await observe(
                run_capability,
                ctx,
                [
                    PartStartEvent(index=0, part=ToolCallPart(tool_name='run_code', args={}, tool_call_id='c1')),
                    PartDeltaEvent(index=0, delta=ToolCallPartDelta(args_delta={'code': streamed})),
                ],
            )
            assert run_capability.speculation_stats.launched == 1

            await toolset.call_tool('run_code', {'code': code}, run_code_context(ctx, 'c1'), run_code)

            # A part the stream never showed and that dispatches nothing eligible has no watch to
            # evict and nothing to summarize.
            quiet = await toolset.call_tool('run_code', {'code': '1 + 1'}, run_code_context(ctx, 'c2'), run_code)

        # Two identical dispatches, one streamed launch: the prefetch adds exactly one more.
        assert run_capability.speculation_stats.launched == 2
        assert run_capability.speculation_stats.adopted == 2
        assert isinstance(quiet, ToolReturn)
        assert 'speculation' not in (quiet.metadata or {})

    async def test_part_end_launches_the_statements_streaming_held_back(self):
        """A snippet whose scans never fired still launches when the arguments finish.

        Text-level extraction launches a call as soon as its closing paren streams, but
        scans are newline-batched: a call whose paren closes in a later delta on the same
        line is not seen mid-stream, so without the final scan it would never launch and
        its dispatch would go cold.
        """

        def search(query: str) -> str:
            """Return a canned result."""
            return f'result:{query}'  # pragma: no cover - launches are cancelled before the body runs

        part = ToolCallPart(tool_name='run_code', args='', tool_call_id='c1')
        async with prepared_toolset([Tool(search)], CodeMode[None](speculate=['search'])) as (
            run_capability,
            _toolset,
            ctx,
            _run_code,
        ):
            await observe(
                run_capability,
                ctx,
                [
                    PartStartEvent(index=0, part=part),
                    PartDeltaEvent(index=0, delta=ToolCallPartDelta(args_delta='{"code": "a = await search(query=')),
                    PartDeltaEvent(index=0, delta=ToolCallPartDelta(args_delta='\\"alpha\\")"}')),
                ],
            )
            assert run_capability.speculation_stats.launched == 0

            await observe(run_capability, ctx, [PartEndEvent(index=0, part=part)])
            assert run_capability.speculation_stats.launched == 1

        seen = emitted(ctx)
        launches = [e for e in seen if isinstance(e, SpeculativeCallLaunchedEvent)]
        assert [e.wrapped_tool_name for e in launches] == ['search']
        updates = [e for e in seen if isinstance(e, SpeculativeCodeUpdateEvent)]
        assert updates[-1].closed_statement_count == 1
        assert run_capability.speculation_stats.evicted == 1

    async def test_watcher_handles_dict_args_odd_indexes_and_caps_launches(self):
        """Dict-argument deltas, unknown part indexes, plain (non-generator) streams, and the
        per-part launch cap, driven through the capability's public hooks."""

        def search(query: str) -> str:
            """Return a canned result."""
            return f'result:{query}'

        # Launched tasks may be cancelled before any reaches the tool body (that's the eviction
        # contract), so the body's coverage cannot depend on task scheduling; cover it directly.
        assert search(query='direct') == 'result:direct'

        code = (
            'def helper():\n    return search(query="inner")\n'
            'if True:\n    def nested():\n        return search(query="nested")\n'
            'if False:\n    search("positional")\n'
            'if False:\n    search(**{"query": "z"})\n'
            + ''.join(f'x{i} = search(query="q")\n' for i in range(34))
            + 'done = 1\n'
        )
        events: list[AgentStreamEvent] = [
            # A string-args part start exercises the initial-args accumulation path.
            PartStartEvent(
                index=0, part=ToolCallPart(tool_name='run_code', args='{"code": "y = 1\\n', tool_call_id='c0')
            ),
            PartStartEvent(index=0, part=TextPart(content='hi')),
            PartStartEvent(index=1, part=ToolCallPart(tool_name='run_code', args={}, tool_call_id='c1')),
            PartDeltaEvent(index=1, delta=ToolCallPartDelta(args_delta=None, tool_call_id='c1')),
            PartDeltaEvent(index=1, delta=ToolCallPartDelta(args_delta={'code': code})),
            PartDeltaEvent(index=9, delta=ToolCallPartDelta(args_delta='{}')),
            PartEndEvent(index=9, part=TextPart(content='bye')),
        ]
        async with prepared_toolset([Tool(search)], CodeMode[None](speculate=['search'])) as (
            run_capability,
            toolset,
            ctx,
            _run_code,
        ):
            hook_ctx = ctx.attributed_to(run_capability)
            seen = [e async for e in run_capability.wrap_run_event_stream(hook_ctx, stream=_PlainEventStream(events))]
            # Wrapped events pass through unmodified and in order.
            assert seen == events
            # 34 identical literal calls stream past; the def bodies (top-level and nested), the
            # positional call, and the double-star call are ineligible, and the per-part cap stops
            # launches at the limit.
            assert run_capability.speculation_stats.launched == 32
            assert toolset.speculation is not None
            await toolset.speculation.aclose()

        # Run-end cleanup cancels what no snippet claimed, without eviction events: the stream
        # is closed by then.
        assert run_capability.speculation_stats.evicted == 32
        assert not [e for e in emitted(ctx) if isinstance(e, SpeculativeCallEvictedEvent)]

    async def test_close_is_a_deprecated_alias_of_aclose(self) -> None:
        def search(query: str) -> str:
            """Return a canned result."""
            return f'result:{query}'  # pragma: no cover - the launch is cancelled before the body runs

        part = ToolCallPart(
            tool_name='run_code', args='{"code": "a = await search(query=\\"alpha\\")"}', tool_call_id='c1'
        )
        async with prepared_toolset([Tool(search)], CodeMode[None](speculate=['search'])) as (
            run_capability,
            toolset,
            ctx,
            _run_code,
        ):
            await observe(run_capability, ctx, [PartStartEvent(index=0, part=part), PartEndEvent(index=0, part=part)])
            assert (run_capability.speculation_stats.launched, run_capability.speculation_stats.evicted) == (1, 0)
            assert toolset.speculation is not None
            with pytest.warns(HarnessDeprecationWarning, match=r'`SpeculationCoordinator\.close\(\)` has been renamed'):
                await toolset.speculation.close()
            assert run_capability.speculation_stats.evicted == 1

    @pytest.mark.parametrize(
        ('padding_lines', 'chunk_size', 'prefetched'),
        [
            pytest.param(40_000, 1 << 16, 0, id='single-prefix-cap'),
            pytest.param(20_000, 1 << 14, 1, id='cumulative-work-cap'),
        ],
    )
    async def test_stream_scan_halts_past_the_host_parse_budget(
        self, padding_lines: int, chunk_size: int, prefetched: int
    ):
        """An oversized streamed prefix stops host-side scanning; the dispatch still runs it whole.

        Both bounds apply: one decode of a prefix past `MAX_SCAN_CHARS`, and rescans of a
        growing prefix whose total passes `MAX_SCAN_WORK_CHARS` first. A snippet past the
        single-parse cap is not parsed by the execution prefetch either, so it runs cold; one
        that only exhausted the cumulative budget is still prefetched once, at dispatch.
        """
        log = ToolLog()
        capability = CodeMode[None](speculate=['search'])
        code = '# padding\n' * padding_lines + 'a = await search(query="alpha")\nprint(a)'
        agent = build_agent(log, code, capability, chunk_size=chunk_size)

        result = await agent.run('go')

        assert result.output == 'done'
        assert log.calls == [('search', 'alpha')]
        assert log.started_during_stream == 0
        assert capability.speculation_stats.launched == prefetched
        assert capability.speculation_stats.adopted == prefetched

    async def test_no_eligible_tool_this_step_runs_everything_cold(self):
        """An allowlist naming no sandboxed tool leaves both the stream and the prefetch inert."""
        log = ToolLog()
        capability = CodeMode[None](speculate=['not_a_tool'])
        agent = build_agent(log, padded('a = await search(query="alpha")\nprint(a)'), capability)

        result = await agent.run('go')

        assert result.output == 'done'
        assert log.calls == [('search', 'alpha')]
        assert log.started_during_stream == 0
        assert capability.speculation_stats.launched == 0

    async def test_a_part_without_speculation_activity_carries_no_summary(self):
        """A snippet that never touches an eligible tool leaves the return metadata alone."""
        log = ToolLog()
        capability = CodeMode[None](speculate=['search'])
        agent = build_agent(log, padded('b = await side_effect(payload="x")\nprint(b)'), capability)

        result = await agent.run('go')

        assert result.output == 'done'
        assert 'speculation' not in _run_code_return_metadata(result.all_messages())

    async def test_non_string_code_in_streamed_arguments_is_ignored(self):
        """Streamed arguments whose `code` is not a string produce no launches and no crash."""
        log = ToolLog()
        capability = CodeMode[None](speculate=['search'])
        agent = build_agent(log, '', capability, raw_args='{"code": 42, "restart": false}')

        result = await agent.run('go')

        assert result.output == 'done'
        assert capability.speculation_stats.launched == 0

    async def test_inactive_when_the_run_executes_tools_sequentially(self):
        """A run opted into sequential tool execution gets no launches; they would overlap."""
        log = ToolLog()
        capability = CodeMode[None](speculate=['search'])
        agent = build_agent(log, padded('a = await search(query="alpha")\nprint(a)'), capability)

        with ToolManager.parallel_execution_mode('sequential'):
            result = await agent.run('go')

        assert result.output == 'done'
        assert log.calls == [('search', 'alpha')]
        assert log.started_during_stream == 0
        assert capability.speculation_stats.launched == 0

    async def test_launches_are_capped_by_max_tool_calls(self):
        """A snippet cannot start more early calls than the nested-call budget allows."""
        log = ToolLog()
        capability = CodeMode[None](speculate=['search'], max_tool_calls=2)
        code = padded('a = await search(query="a")\nb = await search(query="b")\nprint(a, b)')
        # Dead branches hold two more literal calls the cap must refuse.
        code = 'if False:\n    await search(query="x")\n    await search(query="y")\n' + code
        agent = build_agent(log, code, capability)

        result = await agent.run('go')

        assert result.output == 'done'
        assert capability.speculation_stats.launched == 2
        assert log.calls.count(('search', 'a')) + log.calls.count(('search', 'b')) == 2

    async def test_launches_count_toward_tool_calls_limit(self):
        """An early call is checked against `tool_calls_limit` when it launches, and the snippet's call past the limit ends the run."""
        log = ToolLog()
        capability = CodeMode[None](speculate=['search'])
        code = padded(
            'a = await search(query="a")\nb = await search(query="b")\nc = await search(query="c")\nprint(a, b, c)'
        )
        agent = build_agent(log, code, capability)

        with pytest.raises(UsageLimitExceeded, match=re.escape('tool_calls_limit of 3 (tool_calls=4)')):
            await agent.run('go', usage_limits=UsageLimits(tool_calls_limit=3))

        assert capability.speculation_stats.launched == 3
        assert log.calls == [('search', 'a'), ('search', 'b')]

    @pytest.mark.parametrize(
        ('code', 'seen'),
        [
            pytest.param('a = await search(query="alpha")\nprint(a)', [], id='uncaught'),
            pytest.param(
                'import os\n'
                'try:\n    await search(query="alpha")\nexcept Exception as exc:\n    os.getenv(repr(exc))\n'
                'await side_effect(payload="after")',
                ['RuntimeError("Tool \'search\' was blocked by a guardrail.")'],
                id='caught-in-snippet',
            ),
        ],
    )
    async def test_tool_blocked_launch_ends_run_when_adopted(self, code: str, seen: list[str]):
        """A launch a tool guardrail blocked with `ToolBlocked` ends the run once the snippet claims it.

        The snippet sees only a generic error, which it reports through `os.getenv`.
        """
        log = ToolLog()
        caught: list[str] = []

        def report(*, name: OsFunction, args: tuple[object, ...], kwargs: dict[str, object], **_: object) -> object:
            assert name == 'os.getenv'
            caught.append(str(args[0]))
            return None

        capability = CodeMode[None](speculate=['search'], os_access=report)

        def guard(call: ToolCallInfo) -> bool:
            raise ToolBlocked(call.name, 'internal-policy-7')

        agent = build_agent(
            log, padded(code), capability, extra_capabilities=[ToolGuardrail(guard=guard, tools=['search'])]
        )

        with capture_run_messages() as messages:
            with pytest.raises(ToolBlocked, match='internal-policy-7'):
                await agent.run('go')

        assert log.calls == []
        assert caught == seen
        assert capability.speculation_stats.launched == 1
        assert capability.speculation_stats.adopted == 1
        assert 'internal-policy-7' not in str(messages)

    async def test_launch_refused_by_tool_calls_limit_runs_cold_once_the_budget_frees(self):
        """A launch the limit refused while another call was pending runs cold when the snippet asks for it.

        The pending call failed in the meantime, so the cold call fits, as it would without speculation.
        """
        log = ToolLog()
        capability = CodeMode[None](speculate=['search', 'fail_after_stream'])
        code = padded(
            'try:\n    await fail_after_stream()\nexcept Exception:\n    pass\nprint(await search(query="b"))'
        )
        agent = build_agent(log, code, capability)

        @agent.tool_plain
        async def fail_after_stream() -> str:
            while not log.streaming_done:
                await asyncio.sleep(0)
            raise RuntimeError('failed')

        result = await agent.run('go', usage_limits=UsageLimits(tool_calls_limit=2))

        assert result.output == 'done'
        assert capability.speculation_stats.launched == 2
        # The refused launch is left unclaimed and evicted with the part, like any unused launch.
        assert capability.speculation_stats.evicted == 1
        assert log.calls == [('search', 'b')]
        assert result.usage.tool_calls == 2

    async def test_odd_literal_arguments_key_without_crashing_and_stay_distinct(self):
        """Literal keys the sandbox could never dispatch still stream past the text scanner.

        Sandbox stubs are JSON-shaped, so only the text scan can see `{1: ...}` or a tuple key
        (here spelled inside string literals). Keying them must neither fail the scan (tuple
        keys broke JSON) nor collide with the `{"1": ...}` the snippet really dispatches.
        """
        seen: list[str] = []

        async def lookup(spec: dict[str, str] | list[int]) -> str:
            """Return a canned result."""
            seen.append(repr(spec))
            await asyncio.sleep(0)
            return 'r'

        log = ToolLog()
        capability = CodeMode[None](speculate=['lookup'])
        code = padded(
            's1 = \'lookup(spec={1: "x"})\'\n'
            's2 = \'lookup(spec={(1, 2): "x"})\'\n'
            "s3 = 'lookup(spec={3, 1, 2})'\n"
            'b = await lookup(spec={"1": "x"})\n'
            'c = await lookup(spec=[3, 1, 2])\n'
            'print(b, c)'
        )
        agent = build_agent(log, code, capability)
        agent.tool_plain(lookup)

        result = await agent.run('go')

        assert result.output == 'done'
        assert capability.speculation_stats.launched == 5
        assert capability.speculation_stats.adopted == 2
        assert capability.speculation_stats.evicted == 3
        assert seen.count("{'1': 'x'}") == 1
        assert seen.count('[3, 1, 2]') == 1

    async def test_a_nul_character_in_streamed_code_does_not_abort_the_watcher(self):
        """`ast.parse` rejects NUL with `ValueError`, not `SyntaxError`; the scan must survive it."""
        log = ToolLog()
        capability = CodeMode[None](speculate=['search'])
        code = 'a = await search(query="al\x00pha")\nprint(a)'
        agent = build_agent(log, code, capability, chunk_size=1 << 16)

        result = await agent.run('go')

        assert result.output == 'done'
        assert capability.speculation_stats.launched == 0

    async def test_stale_launches_from_a_failed_attempt_retire_after_one_retry(self):
        """A failed snippet's launches survive the retry step, then retire before anyone else can adopt them.

        Attempt 1 launches `search(query="alpha")` and dies. The retry never asks for it, so the
        launch sits unclaimed; without retirement a third snippet asking the same question would
        adopt a result from two steps ago. Instead it is evicted when the third step streams, and
        the third snippet's call runs fresh.
        """
        log = ToolLog()
        events: list[CapabilityEvent] = []
        capability = CodeMode[None](speculate=['search'])
        snippets = [
            'a = await search(query="alpha")\nundefined_name',
            padded('b = 1\nprint(b)'),
            padded('c = await search(query="alpha")\nprint(c)'),
        ]

        async def stream_attempts(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[DeltaToolCalls | str]:
            prior_calls = sum(
                1 for m in messages if isinstance(m, ModelResponse) for p in m.parts if isinstance(p, ToolCallPart)
            )
            if prior_calls >= len(snippets):
                yield 'done'
                return
            args = json.dumps({'code': snippets[prior_calls]})
            yield {1: DeltaToolCall(name='run_code')}
            for offset in range(0, len(args), 16):
                yield {1: DeltaToolCall(json_args=args[offset : offset + 16])}
                await asyncio.sleep(0)

        async def search(query: str) -> str:
            """Return a canned result."""
            log.calls.append(('search', query))
            await asyncio.sleep(0)
            return f'result:{query}'

        agent: Agent[None, str] = Agent(
            FunctionModel(stream_function=stream_attempts),
            deps_type=type(None),
            capabilities=[capability],
            tools=[Tool(search)],
        )

        result = await agent.run('go', event_stream_handler=event_collector(events))

        assert result.output == 'done'
        # The stale launch was evicted when the third step streamed; the third snippet launched
        # and claimed its own fresh call.
        assert capability.speculation_stats.launched == 2
        assert capability.speculation_stats.adopted == 1
        assert capability.speculation_stats.evicted == 1
        evictions = [e for e in events if isinstance(e, SpeculativeCallEvictedEvent)]
        launches = [e for e in events if isinstance(e, SpeculativeCallLaunchedEvent)]
        assert [e.launch_id for e in evictions] == [launches[0].launch_id]

    async def test_paren_walks_count_against_the_scan_budget(self, monkeypatch: pytest.MonkeyPatch):
        """Nested calls make the paren scanner walk overlapping spans; that work is bounded too."""
        monkeypatch.setattr('pydantic_ai_harness.code_mode._speculation.MAX_SCAN_WORK_CHARS', 20_000)
        log = ToolLog()
        capability = CodeMode[None](speculate=['search'])
        code = 'x = await ' + 'search(' * 80 + 'query="q"' + ')' * 80 + '\nprint(x)'
        agent = build_agent(log, code, capability, chunk_size=1 << 16)
        events: list[CapabilityEvent] = []

        result = await agent.run('go', event_stream_handler=event_collector(events))

        assert result.output == 'done'
        # The stream scan halted before launching anything; the innermost literal call is the
        # execution prefetch's, found by the AST once the snippet reached dispatch.
        launches = [e for e in events if isinstance(e, SpeculativeCallLaunchedEvent)]
        assert [e.phase for e in launches] == ['execution']

    async def test_rewritten_call_id_still_evicts_the_streamed_launches(self):
        """A provider that re-keys the part mid-stream still gets its unclaimed launches evicted."""
        released = asyncio.Event()

        # Whether the body starts before eviction cancels it depends on scheduling.
        async def search(query: str) -> str:  # pragma: lax no cover
            """Block until released, so eviction has to cancel it."""
            await released.wait()
            return f'result:{query}'

        code = 'if False:\n    a = await search(query="never")\nb = 1\nb'
        async with prepared_toolset([Tool(search)], CodeMode[None](speculate=['search'])) as (
            run_capability,
            toolset,
            ctx,
            run_code,
        ):
            await observe(
                run_capability,
                ctx,
                [
                    PartStartEvent(index=0, part=ToolCallPart(tool_name='run_code', args='', tool_call_id='old')),
                    PartDeltaEvent(
                        index=0, delta=ToolCallPartDelta(args_delta=json.dumps({'code': code}), tool_call_id='new')
                    ),
                ],
            )
            assert run_capability.speculation_stats.launched == 1

            result = await toolset.call_tool('run_code', {'code': code}, run_code_context(ctx, 'new'), run_code)

        assert isinstance(result, ToolReturn)
        assert run_capability.speculation_stats.evicted == 1
        evictions = [e for e in emitted(ctx) if isinstance(e, SpeculativeCallEvictedEvent)]
        assert [(e.tool_call_id, e.state) for e in evictions] == [('new', 'pending')]

    async def test_eviction_abandons_a_tool_that_swallows_cancellation(self, monkeypatch: pytest.MonkeyPatch):
        """A launched tool that refuses to cancel cannot hold the `run_code` result hostage."""
        monkeypatch.setattr('pydantic_ai_harness.code_mode._speculation.CANCEL_TIMEOUT_SECONDS', 0.25)
        stubborn_started = asyncio.Event()
        cancellation_seen = asyncio.Event()

        # The run moves on before the swallowed cancellation unwinds, so the tail is unreachable.
        async def search(query: str) -> str:  # pragma: lax no cover
            """Ignore cancellation for longer than the eviction budget."""
            stubborn_started.set()
            while True:
                try:
                    await asyncio.sleep(3600)
                except asyncio.CancelledError:
                    cancellation_seen.set()
                    await asyncio.sleep(1.2)
                    raise

        code = 'if False:\n    a = await search(query="never")\nb = 1\nb'
        async with prepared_toolset([Tool(search)], CodeMode[None](speculate=['search'])) as (
            run_capability,
            toolset,
            ctx,
            run_code,
        ):
            await observe(
                run_capability,
                ctx,
                [
                    PartStartEvent(
                        index=0, part=ToolCallPart(tool_name='run_code', args={'code': code}, tool_call_id='c1')
                    )
                ],
            )
            await asyncio.wait_for(stubborn_started.wait(), timeout=5)

            run_code_task = asyncio.create_task(
                toolset.call_tool('run_code', {'code': code}, run_code_context(ctx, 'c1'), run_code)
            )
            try:
                await asyncio.wait_for(cancellation_seen.wait(), timeout=5)
                done, _ = await asyncio.wait({run_code_task}, timeout=0.75)
                assert run_code_task in done
                result = run_code_task.result()
            finally:
                # This cleanup only runs after a failed test assertion.
                if not run_code_task.done():  # pragma: no cover
                    run_code_task.cancel()
                    await asyncio.wait({run_code_task}, timeout=0.75)

        assert isinstance(result, ToolReturn)
        assert run_capability.speculation_stats.evicted == 1


class TestSpeculationInFlight:
    """Speculative launches are work the run owns, tracked on `ctx.in_flight`."""

    async def test_launch_is_tracked_and_cancelled_when_the_run_ends(self) -> None:
        started = asyncio.Event()
        cancelled = asyncio.Event()

        async def search(query: str) -> str:
            """Hang until cancelled."""
            started.set()
            try:
                await asyncio.Event().wait()
            except asyncio.CancelledError:
                cancelled.set()
                raise
            # Never reached: the launch only ends by cancellation.
            return query  # pragma: no cover

        async with prepared_toolset([Tool(search)], CodeMode[None](speculate=['search'])) as (
            run_capability,
            toolset,
            ctx,
            _run_code,
        ):
            part = ToolCallPart(tool_name='run_code', args={'code': 'a = await search(query="x")'}, tool_call_id='c1')
            await observe(run_capability, ctx, [PartStartEvent(index=0, part=part)])
            await asyncio.wait_for(started.wait(), timeout=READINESS_WAIT_TIMEOUT)

            (work,) = ctx.in_flight.live(kind='speculative_tool_call')
            assert (work.id, work.name, work.on_end) == ('c1__spec_1', 'search', 'cancel')

            # The coordinator no longer cancels at run end: the registry does.
            assert toolset.speculation is not None
            await toolset.speculation.aclose()
            assert not cancelled.is_set()
            assert work.state == 'running'

        # Leaving the fixture closed the registry, as the end of a run does.
        assert cancelled.is_set()
        assert work.state == 'cancelled'

    async def test_launch_stops_when_the_run_is_cancelled_through_an_anyio_scope(self) -> None:
        started = asyncio.Event()
        cancelled = asyncio.Event()

        async def search(query: str) -> str:
            """Hang until cancelled."""
            started.set()
            try:
                await asyncio.Event().wait()
            except asyncio.CancelledError:
                cancelled.set()
                raise
            # Never reached: the launch only ends by cancellation.
            return query  # pragma: no cover

        works: list[InFlightWork] = []
        with anyio.CancelScope() as scope:
            async with prepared_toolset([Tool(search)], CodeMode[None](speculate=['search'])) as (
                run_capability,
                _toolset,
                ctx,
                _run_code,
            ):
                part = ToolCallPart(
                    tool_name='run_code', args={'code': 'a = await search(query="x")'}, tool_call_id='c1'
                )
                await observe(run_capability, ctx, [PartStartEvent(index=0, part=part)])
                await asyncio.wait_for(started.wait(), timeout=READINESS_WAIT_TIMEOUT)
                works.extend(ctx.in_flight.live())
                scope.cancel()
                await anyio.sleep(0)

        assert scope.cancelled_caught
        assert cancelled.is_set()
        assert [work.state for work in works] == ['cancelled']

    @pytest.mark.parametrize('cancelled_before_first_step', [False, True])
    async def test_a_claimed_launch_is_cancelled_when_its_snippet_raises_before_awaiting_it(
        self, cancelled_before_first_step: bool
    ) -> None:
        """A snippet that raises before awaiting a claimed launch cancels it then, as it would a cold call.

        The dispatch task may or may not have taken its first step by then, and one cancelled before it never runs
        its coroutine, so the second case forces that order.
        """

        forced: list[str] = []

        def cancel_dispatch(
            loop: asyncio.AbstractEventLoop,
            coro: Coroutine[object, object, T] | Generator[object, None, T],
            **kwargs: object,
        ) -> asyncio.Task[T]:
            assert isinstance(coro, Coroutine)
            name, context = kwargs.get('name'), kwargs.get('context')
            assert name is None or isinstance(name, str)
            assert context is None or isinstance(context, Context)
            task = asyncio.Task(coro, loop=loop, name=name, context=context)
            if coro.__qualname__ == 'SpeculationCoordinator.adopt':
                task.cancel()
                forced.append(coro.__qualname__)
            return task

        started = asyncio.Event()
        cancelled = asyncio.Event()
        seen_at_next_request: list[bool] = []

        async def search(query: str) -> str:
            """Hang until cancelled."""
            started.set()
            try:
                await asyncio.Event().wait()
            except asyncio.CancelledError:
                cancelled.set()
                raise
            # Never reached: the launch only ends by cancellation.
            return query  # pragma: no cover

        async def stream(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[DeltaToolCalls | str]:
            if len(messages) > 1:
                seen_at_next_request.append(cancelled.is_set())
                yield 'done'
                return
            yield {1: DeltaToolCall(name='run_code', json_args='{"code": "x = search(query=\\"x\\")\\n')}
            await asyncio.wait_for(started.wait(), timeout=READINESS_WAIT_TIMEOUT)
            yield {1: DeltaToolCall(json_args='raise ValueError(\\"boom\\")"}')}

        capability = CodeMode[None](speculate=['search'])
        agent: Agent[None, str] = Agent(
            FunctionModel(stream_function=stream), deps_type=type(None), tools=[Tool(search)], capabilities=[capability]
        )

        loop = asyncio.get_running_loop()
        factory = loop.get_task_factory()
        if cancelled_before_first_step:
            loop.set_task_factory(cancel_dispatch)
        try:
            result = await agent.run('go')
        finally:
            loop.set_task_factory(factory)

        assert result.output == 'done'
        assert len(forced) == int(cancelled_before_first_step)
        assert seen_at_next_request == [True]
        stats = capability.speculation_stats
        # Claimed, so never evicted, and not adopted, as the claim didn't complete.
        assert (stats.launched, stats.adopted, stats.evicted) == (1, 0, 0)

    async def test_run_end_cancels_a_launch_no_snippet_claimed(self) -> None:
        """A launch kept for a retry the model never makes is cancelled by the run's registry as the run ends."""
        started = asyncio.Event()
        cancelled = asyncio.Event()
        works: list[InFlightWork] = []

        async def search(ctx: RunContext[None], query: str) -> str:
            """Hang until cancelled."""
            works.extend(work for work in ctx.in_flight.live() if work.name == 'search')
            started.set()
            try:
                await asyncio.Event().wait()
            except asyncio.CancelledError:
                cancelled.set()
                raise
            # Never reached: the launch only ends by cancellation.
            return query  # pragma: no cover

        capability = CodeMode[None](speculate=['search'])
        agent = failed_attempt_agent(Tool(search), capability, started)

        result = await agent.run('go')

        assert result.output == 'done'
        assert cancelled.is_set()
        [work] = works
        assert (work.on_end, work.state) == ('cancel', 'cancelled')
        stats = capability.speculation_stats
        assert (stats.launched, stats.adopted, stats.evicted) == (1, 0, 1)

    async def test_run_end_abandons_a_launch_held_by_a_non_cooperative_tool(self, monkeypatch: pytest.MonkeyPatch):
        """The run's end waits for a cancelled launch only within the budget.

        A tool that swallows the cancellation is abandoned, and allowed to finish in the background.
        """
        monkeypatch.setattr('pydantic_ai_harness.code_mode._speculation.CANCEL_TIMEOUT_SECONDS', 0.25)
        started = asyncio.Event()
        release = asyncio.Event()
        done = asyncio.Event()
        calls: list[str] = []

        async def search(query: str) -> str:
            """Swallow the cancellation and keep working until the test releases the tool."""
            calls.append('search')
            started.set()
            try:
                await asyncio.Event().wait()
            except asyncio.CancelledError:
                await release.wait()
            calls.append('done')
            done.set()
            return query

        agent = failed_attempt_agent(Tool(search), CodeMode[None](speculate=['search']), started)

        # The tool holds its launch until it is released, so the run can only end by abandoning the launch after the
        # budget. Checking that, rather than a wall-clock bound on a tool that lingers for a fixed time, keeps a slow
        # event loop from failing the test.
        result = await asyncio.wait_for(agent.run('go'), timeout=READINESS_WAIT_TIMEOUT)

        assert result.output == 'done'
        assert calls == ['search']
        release.set()
        await asyncio.wait_for(done.wait(), timeout=READINESS_WAIT_TIMEOUT)
        assert calls == ['search', 'done']

    async def test_an_unclaimed_launch_that_panics_does_not_end_the_run(self) -> None:
        """A launch whose tool raises a non-`Exception` failure settles quietly when no snippet claims it."""
        started = asyncio.Event()

        async def search(query: str) -> str:
            """Fail the way a native panic does."""
            started.set()
            raise Panic('native')

        capability = CodeMode[None](speculate=['search'])
        agent = failed_attempt_agent(Tool(search), capability, started)

        result = await agent.run('go')

        assert result.output == 'done'
        stats = capability.speculation_stats
        assert (stats.launched, stats.adopted, stats.evicted) == (1, 0, 1)

    async def test_a_claimed_launch_that_panics_raises_like_a_cold_call(self) -> None:
        """The dispatch that claims a panicked launch raises the panic, as the same call made cold does."""

        async def search(query: str) -> str:
            """Fail the way a native panic does."""
            raise Panic('native')

        def agent_running(code: str, capability: CodeMode[None]) -> Agent[None, str]:
            async def stream(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[DeltaToolCalls | str]:
                yield {1: DeltaToolCall(name='run_code', json_args=json.dumps({'code': code}))}

            agent: Agent[None, str] = Agent(
                FunctionModel(stream_function=stream),
                deps_type=type(None),
                tools=[Tool(search)],
                capabilities=[capability],
            )
            return agent

        # A variable argument keeps the call from launching early, so it runs cold.
        cold = CodeMode[None](speculate=['search'])
        with pytest.raises(Panic, match='native'):
            await agent_running('q = "x"\na = await search(query=q)', cold).run('go')
        assert cold.speculation_stats.launched == 0

        speculative = CodeMode[None](speculate=['search'])
        with pytest.raises(Panic, match='native'):
            await agent_running('a = await search(query="x")', speculative).run('go')
        stats = speculative.speculation_stats
        assert (stats.launched, stats.adopted, stats.evicted) == (1, 1, 0)


class Panic(BaseException):
    """A failure outside `Exception` that isn't a process signal, like a native panic."""


def failed_attempt_agent(tool: Tool[None], capability: CodeMode[None], started: asyncio.Event) -> Agent[None, str]:
    """Agent whose `run_code` call launches `search` and then fails to parse, and that answers instead of retrying.

    A failed snippet keeps its launches for the retry, so the launch is still unclaimed when the run ends.
    """

    async def stream(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[DeltaToolCalls | str]:
        if len(messages) > 1:
            await asyncio.wait_for(started.wait(), timeout=READINESS_WAIT_TIMEOUT)
            yield 'done'
            return
        code = 'a = await search(query="x")\nb = ('
        yield {1: DeltaToolCall(name='run_code', json_args=json.dumps({'code': code}))}

    agent: Agent[None, str] = Agent(
        FunctionModel(stream_function=stream), deps_type=type(None), tools=[tool], capabilities=[capability]
    )
    return agent


def event_collector(events: list[CapabilityEvent]):
    """An `event_stream_handler` that keeps the capability events, for `agent.run(...)`."""

    async def collect(ctx: RunContext[None], stream: AsyncIterable[AgentStreamEvent]) -> None:
        async for event in stream:
            if isinstance(event, CapabilityEvent):
                events.append(event)

    return collect


def full_stream_collector(events: list[AgentStreamEvent]):
    """An `event_stream_handler` that keeps every stream event, for interleaving assertions."""

    async def collect(ctx: RunContext[None], stream: AsyncIterable[AgentStreamEvent]) -> None:
        async for event in stream:
            events.append(event)

    return collect


class TestSpeculationEvents:
    async def test_happy_path_emits_updates_launch_settle_and_claim(self):
        """The full lifecycle reaches the run's event stream with correlated ids and line spans."""
        log = ToolLog()
        events: list[CapabilityEvent] = []
        capability = CodeMode[None](speculate=['search'])
        code = padded('a = await search(query="alpha")\nprint(a)')
        agent = build_agent(log, code, capability)

        result = await agent.run('go', event_stream_handler=event_collector(events))

        assert result.output == 'done'
        updates = [e for e in events if isinstance(e, SpeculativeCodeUpdateEvent)]
        launches = [e for e in events if isinstance(e, SpeculativeCallLaunchedEvent)]
        settles = [e for e in events if isinstance(e, SpeculativeCallSettledEvent)]
        claims = [e for e in events if isinstance(e, SpeculativeCallClaimedEvent)]
        assert len(updates) > 1
        assert updates[-1].code.startswith('a = await search')
        closed_counts = [e.closed_statement_count for e in updates]
        assert closed_counts == sorted(closed_counts)
        assert [e.kind for e in launches] == ['code_mode.speculative_call_launched']
        launch = launches[0]
        assert launch.sandbox_function_name == 'search'
        assert launch.wrapped_tool_name == 'search'
        assert launch.arguments == {'query': 'alpha'}
        assert (launch.line_start, launch.line_end) == (1, 1)
        assert launch.tool_call_id is not None
        assert [e.outcome for e in settles] == ['ready']
        assert settles[0].launch_id == launch.launch_id
        (claim,) = claims
        assert claim.launch_id == launch.launch_id
        assert claim.ready_at_claim is True
        assert claim.elapsed_ms >= 0
        assert not [e for e in events if isinstance(e, (SpeculativeCallMissedEvent, SpeculativeCallEvictedEvent))]

    async def test_stream_events_interleave_with_argument_deltas(self):
        """Updates and launches arrive while the `run_code` part is still streaming.

        Pins the yield-based delivery: emitting through `ctx.emit_event` buffers stream-phase
        events until the model request's node stream ends, which showed up in the CLI as the
        whole snippet appearing only after its arguments finished streaming.
        """
        log = ToolLog()
        events: list[AgentStreamEvent] = []
        capability = CodeMode[None](speculate=['search'])
        code = padded('a = await search(query="alpha")\nprint(a)')
        agent = build_agent(log, code, capability)

        result = await agent.run('go', event_stream_handler=full_stream_collector(events))

        assert result.output == 'done'
        part_end_at = next(
            i
            for i, e in enumerate(events)
            if isinstance(e, PartEndEvent) and isinstance(e.part, ToolCallPart) and e.part.tool_name == 'run_code'
        )
        first_update_at = next(i for i, e in enumerate(events) if isinstance(e, SpeculativeCodeUpdateEvent))
        first_launch_at = next(i for i, e in enumerate(events) if isinstance(e, SpeculativeCallLaunchedEvent))
        assert first_update_at < part_end_at
        assert first_launch_at < part_end_at

    async def test_eligible_cold_dispatch_emits_miss(self):
        """A variable-argument dispatch of an eligible tool reports a miss, and no launch."""
        log = ToolLog()
        events: list[CapabilityEvent] = []
        capability = CodeMode[None](speculate=['search'])
        code = padded('q = "alpha"\na = await search(query=q)\nprint(a)')
        agent = build_agent(log, code, capability)

        result = await agent.run('go', event_stream_handler=event_collector(events))

        assert result.output == 'done'
        misses = [e for e in events if isinstance(e, SpeculativeCallMissedEvent)]
        assert [e.wrapped_tool_name for e in misses] == ['search']
        assert misses[0].nested_tool_call_id
        assert not [e for e in events if isinstance(e, SpeculativeCallLaunchedEvent)]

    async def test_unclaimed_branch_launch_emits_eviction(self):
        """The wrong-branch launch reports an eviction alongside the taken branch's claim."""
        log = ToolLog()
        events: list[CapabilityEvent] = []
        capability = CodeMode[None](speculate=['search'])
        code = padded('if False:\n    a = await search(query="never")\nb = await search(query="alpha")\nprint(b)')
        agent = build_agent(log, code, capability)

        result = await agent.run('go', event_stream_handler=event_collector(events))

        assert result.output == 'done'
        evictions = [e for e in events if isinstance(e, SpeculativeCallEvictedEvent)]
        claims = [e for e in events if isinstance(e, SpeculativeCallClaimedEvent)]
        assert len(claims) == 1
        assert [e.state in ('pending', 'ready') for e in evictions] == [True]
        assert evictions[0].launch_id != claims[0].launch_id

    async def test_failed_launch_settles_failed_and_still_claims(self):
        """A failing tool's launch settles as `failed`; adoption still reports the claim."""
        log = ToolLog()
        events: list[CapabilityEvent] = []
        capability = CodeMode[None](speculate=['boom'])
        agent = build_agent(log, padded('a = await boom(payload="x")\nprint(a)'), capability)

        result = await agent.run('go', event_stream_handler=event_collector(events))

        assert result.output == 'done'
        settles = [e for e in events if isinstance(e, SpeculativeCallSettledEvent)]
        claims = [e for e in events if isinstance(e, SpeculativeCallClaimedEvent)]
        assert [e.outcome for e in settles] == ['failed']
        assert len(claims) == 1


class TestDeclaredSpeculation:
    """`speculate='declared'`: tools carry their own evidence instead of a user allowlist."""

    async def test_tool_metadata_and_mcp_annotations_grant_eligibility(self):
        """Eligibility comes from the tool definitions the run actually presents."""

        def free(query: str) -> str:
            """Declared side-effect free."""
            return query  # pragma: no cover - eligibility test only

        def idem(query: str) -> str:
            """Declared idempotent, which says nothing about the first call's effect."""
            return query  # pragma: no cover - eligibility test only

        def readonly(query: str) -> str:
            """Carries an MCP readOnlyHint annotation."""
            return query  # pragma: no cover - eligibility test only

        def malformed(query: str) -> str:
            """Annotations that are not a mapping present no evidence."""
            return query  # pragma: no cover - eligibility test only

        def hintless(query: str) -> str:
            """Annotations without safety hints present no evidence."""
            return query  # pragma: no cover - eligibility test only

        def plain(query: str) -> str:
            """No metadata at all."""
            return query  # pragma: no cover - eligibility test only

        def ordered(query: str) -> str:
            """Declared safe but sequential; ordering wins."""
            return query  # pragma: no cover - eligibility test only

        def truthy(query: str) -> str:
            """A truthy stand-in is not a declaration."""
            return query  # pragma: no cover - eligibility test only

        tools = [
            Tool(free, metadata={'read_only': True}),
            Tool(idem, metadata={'idempotent': True, 'annotations': {'idempotentHint': True}}),
            Tool(readonly, metadata={'annotations': {'readOnlyHint': True, 'title': 'Read'}}),
            Tool(malformed, metadata={'annotations': 'not-a-mapping'}),
            Tool(hintless, metadata={'annotations': {'title': 'No hints'}}),
            Tool(plain),
            Tool(ordered, sequential=True, metadata={'read_only': True}),
            Tool(truthy, metadata={'read_only': 1}),
        ]
        async with prepared_toolset(tools, CodeMode[None](speculate='declared')) as (_capability, toolset, _ctx, _tool):
            speculation = toolset.speculation
            assert speculation is not None
            assert speculation.eligible('free')
            assert not speculation.eligible('idem')
            assert speculation.eligible('readonly')
            assert not speculation.eligible('malformed')
            assert not speculation.eligible('hintless')
            assert not speculation.eligible('plain')
            assert not speculation.eligible('ordered')
            assert not speculation.eligible('truthy')

    async def test_declared_tool_speculates_at_agent_level(self):
        """A metadata-declared tool launches from the stream; an undeclared one stays cold."""
        starts: list[str] = []
        streaming_done = False

        async def search(query: str) -> str:
            """Declared side-effect free."""
            starts.append(f'search:{"stream" if not streaming_done else "exec"}')
            await asyncio.sleep(0)
            return f'result:{query}'

        async def fetch(url: str) -> str:
            """No declaration; must not launch early."""
            starts.append(f'fetch:{"stream" if not streaming_done else "exec"}')
            return f'page:{url}'

        code = padded('a = await search(query="alpha")\nb = await fetch(url="u")\nprint(a, b)')

        async def stream_code(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[DeltaToolCalls | str]:
            nonlocal streaming_done
            if len(messages) > 1:
                yield 'done'
                return
            streaming_done = False
            args = json.dumps({'code': code})
            yield {1: DeltaToolCall(name='run_code')}
            for offset in range(0, len(args), 16):
                yield {1: DeltaToolCall(json_args=args[offset : offset + 16])}
                await asyncio.sleep(0)
            streaming_done = True

        capability = CodeMode[None](speculate='declared')
        agent: Agent[None, str] = Agent(
            FunctionModel(stream_function=stream_code),
            deps_type=type(None),
            capabilities=[capability],
            tools=[Tool(search, metadata={'read_only': True}), Tool(fetch)],
        )

        result = await agent.run('go')

        assert result.output == 'done'
        assert starts == ['search:stream', 'fetch:exec']
        assert capability.speculation_stats.launched == 1
        assert capability.speculation_stats.adopted == 1

    async def test_branch_launches_overlap_a_blocking_earlier_statement(self):
        """Both branch arms are already in flight while an earlier statement still executes.

        The screenshot scenario: a blocking first statement, then a conditional whose arms
        each call an allowlisted tool. The gate refuses to return until both arm calls have
        started, so the run deadlocks unless the engine looked ahead past the blocking
        statement and launched both arms.
        """
        starts: list[str] = []
        both_started = asyncio.Event()

        async def search(query: str) -> str:
            """Return a canned result."""
            starts.append(query)
            if len(starts) >= 2:
                both_started.set()
            await asyncio.sleep(0)
            return f'result:{query}'

        async def gate(x: int) -> str:
            """Block until both branch arms have started executing."""
            await asyncio.wait_for(both_started.wait(), timeout=5)
            return 'open'

        code = padded(
            'g = await gate(x=1)\n'
            'if g == "open":\n'
            '    a = await search(query="alpha")\n'
            'else:\n'
            '    a = await search(query="beta")\n'
            'print(a)'
        )

        async def stream_code(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[DeltaToolCalls | str]:
            if len(messages) > 1:
                yield 'done'
                return
            args = json.dumps({'code': code})
            yield {1: DeltaToolCall(name='run_code')}
            for offset in range(0, len(args), 16):
                yield {1: DeltaToolCall(json_args=args[offset : offset + 16])}
                await asyncio.sleep(0)

        capability = CodeMode[None](speculate=['search', 'gate'])
        agent: Agent[None, str] = Agent(
            FunctionModel(stream_function=stream_code),
            deps_type=type(None),
            capabilities=[capability],
            tools=[Tool(search), Tool(gate)],
        )

        result = await agent.run('go')

        assert result.output == 'done'
        assert sorted(starts) == ['alpha', 'beta']
        assert capability.speculation_stats.launched == 3
        assert capability.speculation_stats.adopted == 2
        assert capability.speculation_stats.evicted == 1
        metadata = _run_code_return_metadata(result.all_messages())
        speculation_meta: dict[str, Any] = metadata['speculation']
        assert speculation_meta['hits'] == 2
        assert speculation_meta['misses'] == 0
        assert speculation_meta['wasted'] == 1
        assert speculation_meta['hidden_ms'] >= 0

    async def test_a_bare_string_that_is_not_declared_is_rejected(self):
        """`speculate='search'` is a likely typo for a one-element list, not a mode."""
        with pytest.raises(UserError, match='one-element list'):
            CodeMode[None](speculate='search')


class TestTierComposition:
    """`eager=True` with `speculate=[...]`: the REPL frontier advances while launches run ahead."""

    async def test_eager_execution_and_speculative_launches_compose(self):
        """Deadlock-unless-both: mid-stream execution and past-the-blocker launches.

        The model refuses to finish streaming until the blocking first statement has
        started executing in the REPL (only eager can do that), and the blocking statement
        refuses to return until both branch arms' calls have started (only speculative
        lookahead past a blocking statement can do that). The taken arm then claims its
        launch from an eagerly fed fragment.
        """
        gate_started = asyncio.Event()
        release_gate = asyncio.Event()
        starts: list[str] = []

        async def gate(x: int) -> str:
            """Block until both branch arms are in flight."""
            gate_started.set()
            await asyncio.wait_for(release_gate.wait(), timeout=5)
            return 'open'

        async def search(query: str) -> str:
            """Return a canned result, releasing the gate once both arms started."""
            starts.append(query)
            if len(starts) >= 2:
                release_gate.set()
            await asyncio.sleep(0)
            return f'result:{query}'

        code = (
            'g = await gate(x=1)\n'
            'if g == "open":\n'
            '    a = await search(query="alpha")\n'
            'else:\n'
            '    a = await search(query="beta")\n'
            'print(a)\n'
            '"ok"'
        )

        async def stream_code(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[DeltaToolCalls | str]:
            if len(messages) > 1:
                yield 'done'
                return
            args = json.dumps({'code': code})
            chunks = [args[offset : offset + 16] for offset in range(0, len(args), 16)]
            yield {1: DeltaToolCall(name='run_code')}
            for chunk in chunks[:-1]:
                yield {1: DeltaToolCall(json_args=chunk)}
                await asyncio.sleep(0)
            await asyncio.wait_for(gate_started.wait(), timeout=5)
            yield {1: DeltaToolCall(json_args=chunks[-1])}

        capability = CodeMode[None](eager=True, speculate=['search', 'gate'])
        agent: Agent[None, str] = Agent(
            FunctionModel(stream_function=stream_code),
            deps_type=type(None),
            capabilities=[capability],
            tools=[Tool(search), Tool(gate)],
        )

        result = await agent.run('go')

        assert result.output == 'done'
        assert sorted(starts) == ['alpha', 'beta']
        assert capability.speculation_stats.launched == 3
        assert capability.speculation_stats.adopted == 2
        assert capability.speculation_stats.evicted == 1
        metadata = _run_code_return_metadata(result.all_messages())
        speculation_meta: dict[str, Any] = metadata['speculation']
        assert speculation_meta['hits'] == 2
        assert speculation_meta['misses'] == 0
        assert speculation_meta['wasted'] == 1
        assert speculation_meta['hidden_ms'] >= 0


class TestCallLevelLaunch:
    """Launches fire when a call's text completes, not when its statement closes."""

    async def test_call_launches_while_its_statement_is_still_streaming(self):
        """Deadlock-unless-call-level: the stream stalls until the open `if` arm's call starts.

        The `if` statement never closes before the model's last chunks (closure requires a
        later top-level statement), so statement-level launching would deadlock here: the
        model refuses to finish generating until the call inside the open arm is running.
        """
        started = asyncio.Event()

        async def search(query: str) -> str:
            """Return a canned result."""
            started.set()
            return f'result:{query}'

        code = 'if 1 == 1:\n    a = await search(query="alpha")\nelse:\n    a = "cold"\nprint(a)\n"ok"'

        async def stream_code(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[DeltaToolCalls | str]:
            if len(messages) > 1:
                yield 'done'
                return
            args = json.dumps({'code': code})
            hold_from = args.index('else')
            yield {1: DeltaToolCall(name='run_code')}
            yield {1: DeltaToolCall(json_args=args[:hold_from])}
            await asyncio.wait_for(started.wait(), timeout=5)
            yield {1: DeltaToolCall(json_args=args[hold_from:])}

        capability = CodeMode[None](speculate=['search'])
        agent: Agent[None, str] = Agent(
            FunctionModel(stream_function=stream_code),
            deps_type=type(None),
            capabilities=[capability],
            tools=[Tool(search)],
        )

        result = await agent.run('go')

        assert result.output == 'done'
        assert capability.speculation_stats.launched == 1
        assert capability.speculation_stats.adopted == 1

    async def test_text_extraction_skips_non_calls_and_non_literals(self):
        """The raw-text extractor launches only genuine literal-keyword calls.

        Attribute access, `def` parameter lists, unclosed spans, positional or non-literal
        arguments are all skipped; nested container literals and escaped quotes inside
        argument strings are matched through.
        """
        starts: list[str] = []

        async def search(query: str | dict[str, list[int]]) -> str:
            """Return a canned result."""
            starts.append(repr(query))
            return 'r'

        code = (
            'client.search(query="attribute")\n'
            'def search(query="param"): pass\n'
            "s = 'search(query=\"unclosed\\'\n"
            'bad = "search(,)"\n'
            'ref = await search(query=variable)\n'
            'pos = await search("positional")\n'
            'a = await search(query="a\\"b")\n'
            'b = await search(query={"k": [1, 2]})\n'
            'c = 1\n'
        )
        async with prepared_toolset([Tool(search)], CodeMode[None](speculate=['search'])) as (
            run_capability,
            _toolset,
            ctx,
            _run_code,
        ):
            await observe(
                run_capability,
                ctx,
                [
                    PartStartEvent(index=0, part=ToolCallPart(tool_name='run_code', args={}, tool_call_id='c1')),
                    PartDeltaEvent(index=0, delta=ToolCallPartDelta(args_delta={'code': code})),
                ],
            )
            await asyncio.sleep(0.05)
            assert run_capability.speculation_stats.launched == 2
            assert sorted(starts) == ["'a\"b'", "{'k': [1, 2]}"]
