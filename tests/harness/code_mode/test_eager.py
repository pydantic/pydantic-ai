"""Behavioral tests for `CodeMode(eager=True)`."""

from __future__ import annotations

import asyncio
import dataclasses
import json
import re
from collections.abc import AsyncGenerator, AsyncIterator, Awaitable, Callable, Sequence
from contextlib import asynccontextmanager

import anyio
import pytest
from pydantic_monty import AsyncSnapshot

from pydantic_ai import Agent, RunContext, Tool, ToolReturn
from pydantic_ai.capabilities import AbstractCapability, ValidatedToolArgs, WrapModelRequestHandler, WrapperCapability
from pydantic_ai.exceptions import ModelRetry, UsageLimitExceeded
from pydantic_ai.in_flight import InFlightRegistry, InFlightWork
from pydantic_ai.messages import (
    AgentStreamEvent,
    ImageUrl,
    ModelMessage,
    ModelResponse,
    PartDeltaEvent,
    PartEndEvent,
    PartStartEvent,
    TextPart,
    ToolCallPart,
    ToolCallPartDelta,
    ToolReturnPart,
)
from pydantic_ai.models import ModelRequestContext
from pydantic_ai.models.function import AgentInfo, DeltaToolCall, DeltaToolCalls, FunctionModel
from pydantic_ai.models.test import TestModel
from pydantic_ai.tool_manager import ToolManager
from pydantic_ai.tools import ToolDefinition
from pydantic_ai.toolsets.abstract import AbstractToolset, ToolsetTool
from pydantic_ai.toolsets.filtered import FilteredToolset
from pydantic_ai.toolsets.function import FunctionToolset
from pydantic_ai.usage import RunUsage, UsageLimits
from pydantic_ai_harness._monty_exec import MontyExecutor
from pydantic_ai_harness.code_mode import CodeMode, CodeModeToolset, RunningCell, running_cell
from pydantic_ai_harness.code_mode._eager import EagerCodeModeToolset
from tests._timeouts import READINESS_WAIT_TIMEOUT

from .._recording_durability import RecordingDurability


def build_run_context() -> RunContext[None]:
    return RunContext[None](
        deps=None,
        model=TestModel(),
        usage=RunUsage(),
        prompt=None,
        messages=[],
        run_step=0,
        pending_messages=[],
        _in_flight=InFlightRegistry([]),
    )


async def event_stream(events: Sequence[AgentStreamEvent]) -> AsyncIterator[AgentStreamEvent]:
    for event in events:
        yield event


def prior_run_code_calls(messages: list[ModelMessage]) -> int:
    return sum(
        1
        for message in messages
        if isinstance(message, ModelResponse)
        for part in message.parts
        if isinstance(part, ToolCallPart) and part.tool_name == 'run_code'
    )


def stream_json_args(code: str, *, extra: str = '', chunk_size: int = 16) -> list[str]:
    args = json.dumps({'code': code})[:-1] + extra + '}'
    return [args[offset : offset + chunk_size] for offset in range(0, len(args), chunk_size)]


def run_code_return_content(messages: list[ModelMessage]) -> object:
    contents = [
        part.content
        for message in messages
        for part in getattr(message, 'parts', [])
        if isinstance(part, ToolReturnPart) and part.tool_name == 'run_code'
    ]
    assert contents
    return contents[-1]


@asynccontextmanager
async def prepared_eager_toolset(
    tools: Sequence[Tool[None]],
    capability: CodeMode[None] | None = None,
    *,
    usage_limits: UsageLimits | None = None,
) -> AsyncGenerator[tuple[CodeMode[None], CodeModeToolset[None], RunContext[None], ToolsetTool[None]]]:
    capability = capability or CodeMode[None](eager=True)
    root = capability.get_wrapper_toolset(FunctionToolset[None](tools=tools))
    assert isinstance(root, CodeModeToolset)
    ctx = dataclasses.replace(build_run_context(), usage_limits=usage_limits)
    async with root:
        manager = await ToolManager(toolset=root).for_run_step(ctx)
        ctx.tool_manager = manager
        assert manager.tools is not None
        run_code = manager.tools['run_code']
        active = run_code.toolset
        assert isinstance(active, CodeModeToolset)
        try:
            yield capability, active, ctx, run_code
        finally:
            # A run closes its registry before its toolsets exit, which is what cancels the eager pumps. There is no
            # run here, so close it the way the run does; `test_run_end_cancels_a_blocked_pump` covers a real run.
            await ctx.in_flight._aclose(raise_callback_errors=False)  # pyright: ignore[reportPrivateUsage]


async def observe(capability: CodeMode[None], ctx: RunContext[None], events: Sequence[AgentStreamEvent]) -> None:
    async for _ in capability.wrap_run_event_stream(ctx, stream=event_stream(events)):
        pass


class TestEagerCodeMode:
    @pytest.mark.parametrize('chunk_size', [4, 1])
    async def test_executes_before_model_stream_finishes(self, chunk_size: int):
        """Statements run while the call streams, including when every delta splits the `\\n` escape."""
        first_call = asyncio.Event()
        calls: list[str] = []

        async def search(query: str) -> str:
            calls.append(query)
            first_call.set()
            return f'result:{query}'

        code = 'a = await search(query="alpha")\nb = await search(query="beta")\nprint(a)\nprint(b)\n"ok"'

        async def stream_code(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[DeltaToolCalls | str]:
            if prior_run_code_calls(messages):
                yield 'done'
                return
            chunks = stream_json_args(code, chunk_size=chunk_size)
            yield {1: DeltaToolCall(name='run_code')}
            for chunk in chunks[:-1]:
                yield {1: DeltaToolCall(json_args=chunk)}
                await asyncio.sleep(0)
            await asyncio.wait_for(first_call.wait(), timeout=5)
            yield {1: DeltaToolCall(json_args=chunks[-1])}

        agent: Agent[None, str] = Agent(
            FunctionModel(stream_function=stream_code),
            deps_type=type(None),
            capabilities=[CodeMode(eager=True)],
        )
        agent.tool_plain(search)

        result = await agent.run('go')

        assert result.output == 'done'
        assert calls == ['alpha', 'beta']
        assert run_code_return_content(result.all_messages()) == {
            'output': 'result:alpha\nresult:beta\n',
            'result': 'ok',
        }

    async def test_a_wrapper_without_run_code_leaves_the_stream_unwatched(self):
        """A wrapper outside `CodeMode` that drops `run_code` leaves the eager stream watcher with no toolset to feed."""

        @dataclasses.dataclass
        class _DropRunCode(WrapperCapability[None]):
            def get_wrapper_toolset(self, toolset: AbstractToolset[None]) -> AbstractToolset[None] | None:
                wrapped_toolset = self.wrapped.get_wrapper_toolset(toolset)
                assert wrapped_toolset is not None
                return FilteredToolset(wrapped_toolset, lambda ctx, tool_def: tool_def.name != 'run_code')

        seen: list[tuple[bool, bool]] = []

        class _RecordToolset(AbstractCapability[None]):
            async def wrap_model_request(
                self,
                ctx: RunContext[None],
                *,
                request_context: ModelRequestContext,
                handler: WrapModelRequestHandler,
            ) -> ModelResponse:
                tools = ctx.tool_manager.tools if ctx.tool_manager is not None else None
                seen.append((tools is not None, CodeModeToolset.from_run_context(ctx) is None))
                return await handler(request_context)

        async def stream(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[str]:
            yield 'done'

        agent: Agent[None, str] = Agent(
            FunctionModel(stream_function=stream),
            deps_type=type(None),
            capabilities=[_DropRunCode(wrapped=CodeMode(eager=True)), _RecordToolset()],
        )

        result = await agent.run('go')

        assert result.output == 'done'
        # With the run's tools prepared, the wrapper left no `run_code` toolset for the watcher to feed.
        assert seen and all(prepared and missing for prepared, missing in seen)

    async def test_nested_tool_hooks_apply_to_eager_fragments(self):
        seen: list[str] = []
        search_started = asyncio.Event()

        class RecordTools(AbstractCapability[None]):
            async def before_tool_execute(
                self,
                ctx: RunContext[None],
                *,
                call: ToolCallPart,
                tool_def: ToolDefinition,
                args: ValidatedToolArgs,
            ) -> ValidatedToolArgs:
                seen.append(tool_def.name)
                return args

        async def search(query: str) -> str:
            search_started.set()
            return query

        code = 'value = await search(query="alpha")\nx = 1\ny = 2\nz = 3\nvalue'

        async def stream_code(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[DeltaToolCalls | str]:
            if prior_run_code_calls(messages):
                yield 'done'
                return
            chunks = stream_json_args(code, chunk_size=4)
            yield {1: DeltaToolCall(name='run_code')}
            for chunk in chunks[:-1]:
                yield {1: DeltaToolCall(json_args=chunk)}
                await asyncio.sleep(0)
            # The first statement is complete by now: `search` must run before the stream ends.
            # A hang guard, not a timing assertion: without eager execution `search` would never start.
            await asyncio.wait_for(search_started.wait(), timeout=30)
            yield {1: DeltaToolCall(json_args=chunks[-1])}

        agent: Agent[None, str] = Agent(
            FunctionModel(stream_function=stream_code),
            deps_type=type(None),
            capabilities=[CodeMode(eager=True), RecordTools()],
        )
        agent.tool_plain(search)

        await agent.run('go')

        assert seen == ['search', 'run_code']

    async def test_a_nested_call_sees_its_running_cell_as_written_so_far(self):
        seen: list[RunningCell | None] = []
        search_started = asyncio.Event()

        class RecordCells(AbstractCapability[None]):
            async def before_tool_execute(
                self,
                ctx: RunContext[None],
                *,
                call: ToolCallPart,
                tool_def: ToolDefinition,
                args: ValidatedToolArgs,
            ) -> ValidatedToolArgs:
                seen.append(running_cell(ctx))
                return args

        async def search(query: str) -> str:
            search_started.set()
            return query

        code = 'a = await search(query="alpha")\nb = await search(query="beta")\nx = 1\ny = 2\nb'

        async def stream_code(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[DeltaToolCalls | str]:
            if prior_run_code_calls(messages):
                yield 'done'
                return
            chunks = stream_json_args(code, chunk_size=4)
            yield {1: DeltaToolCall(name='run_code', tool_call_id='cell')}
            for chunk in chunks[:-1]:
                yield {1: DeltaToolCall(json_args=chunk)}
            with anyio.fail_after(READINESS_WAIT_TIMEOUT):
                await search_started.wait()
            yield {1: DeltaToolCall(json_args=chunks[-1])}

        agent: Agent[None, str] = Agent(
            FunctionModel(stream_function=stream_code),
            deps_type=type(None),
            capabilities=[CodeMode(eager=True), RecordCells()],
        )
        agent.tool_plain(search)

        await agent.run('go')

        # The `run_code` call itself runs in no cell.
        assert None in seen
        first, second = [cell for cell in seen if cell is not None]
        assert (first.tool_call_id, first.code, dict(first.tool_returns)) == (
            'cell',
            'a = await search(query="alpha")',
            {},
        )
        assert second.code.startswith('a = await search(query="alpha")\nb = await search(query="beta")')
        assert [part.args_as_dict() for part in second.tool_calls.values()] == [{'query': 'alpha'}, {'query': 'beta'}]
        assert [part.content for part in second.tool_returns.values()] == ['alpha']

    async def test_another_agent_run_a_cells_call_starts_sees_no_cell(self):
        seen: dict[str, RunningCell | None] = {}

        class RecordCells(AbstractCapability[None]):
            async def before_tool_execute(
                self,
                ctx: RunContext[None],
                *,
                call: ToolCallPart,
                tool_def: ToolDefinition,
                args: ValidatedToolArgs,
            ) -> ValidatedToolArgs:
                seen[tool_def.name] = running_cell(ctx)
                return args

        def inner_model(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
            if isinstance(messages[-1].parts[-1], ToolReturnPart):
                return ModelResponse(parts=[TextPart('inner done')])
            return ModelResponse(parts=[ToolCallPart('probe', {})])

        inner: Agent[None, str] = Agent(FunctionModel(inner_model), deps_type=type(None), capabilities=[RecordCells()])

        @inner.tool_plain
        def probe() -> str:
            return 'probed'

        def outer_model(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
            if isinstance(messages[-1].parts[-1], ToolReturnPart):
                return ModelResponse(parts=[TextPart('done')])
            return ModelResponse(parts=[ToolCallPart('run_code', {'code': 'await delegate()'}, tool_call_id='cell')])

        outer: Agent[None, str] = Agent(
            FunctionModel(outer_model), deps_type=type(None), capabilities=[CodeMode(), RecordCells()]
        )

        @outer.tool_plain
        async def delegate() -> str:
            return (await inner.run('go')).output

        await outer.run('go')

        assert seen['delegate'] is not None and seen['delegate'].tool_call_id == 'cell'
        assert seen['probe'] is None

    async def test_failure_preserves_state_and_reports_prior_output(self):
        bad = 'saved = 7\nprint("diagnostic")\nboom = 1 // 0\n"unused"'
        async with prepared_eager_toolset([]) as (capability, toolset, ctx, run_code):
            await observe(
                capability,
                ctx,
                [
                    PartStartEvent(
                        index=0, part=ToolCallPart(tool_name='run_code', args={'code': bad}, tool_call_id='c1')
                    )
                ],
            )
            exec_ctx = dataclasses.replace(ctx, tool_call_id='c1', tool_name='run_code')

            with pytest.raises(ModelRetry) as exc_info:
                await toolset.call_tool('run_code', {'code': bad}, exec_ctx, run_code)

            recovered = await toolset.call_tool('run_code', {'code': 'print(saved)\n"recovered"'}, exec_ctx, run_code)

        assert '[stdout before error]' in exc_info.value.message
        assert 'diagnostic' in exc_info.value.message
        assert recovered.return_value == {'output': '7\n', 'result': 'recovered'}

    async def test_failure_in_a_streamed_fragment_stops_later_fragments(self):
        calls: list[str] = []

        def stale() -> None:
            calls.append('stale')  # pragma: no cover - reaching this line fails the assertion below

        bad = 'print("diagnostic")\nboom = 1 // 0\nawait stale()\n"unused"'
        async with prepared_eager_toolset([Tool(stale)]) as (capability, toolset, ctx, run_code):
            await observe(
                capability,
                ctx,
                [
                    PartStartEvent(
                        index=0, part=ToolCallPart(tool_name='run_code', args={'code': bad}, tool_call_id='c1')
                    )
                ],
            )
            exec_ctx = dataclasses.replace(ctx, tool_call_id='c1', tool_name='run_code')

            with pytest.raises(ModelRetry) as exc_info:
                await toolset.call_tool('run_code', {'code': bad}, exec_ctx, run_code)

        assert calls == []
        assert 'diagnostic' in exc_info.value.message

    async def test_call_budget_spans_streamed_fragments_and_tail(self):
        calls: list[str] = []

        def search(query: str) -> str:
            calls.append(query)
            return query

        greedy = 'a = await search(query="alpha")\nb = await search(query="beta")\n"unused"'

        async def stream_attempts(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[DeltaToolCalls | str]:
            prior = prior_run_code_calls(messages)
            if prior >= 2:
                yield 'done'
                return
            code = greedy if prior == 0 else '"recovered"'
            yield {1: DeltaToolCall(name='run_code')}
            for chunk in stream_json_args(code):
                yield {1: DeltaToolCall(json_args=chunk)}
                await asyncio.sleep(0)

        agent: Agent[None, str] = Agent(
            FunctionModel(stream_function=stream_attempts),
            deps_type=type(None),
            capabilities=[CodeMode(eager=True, max_tool_calls=1)],
        )
        agent.tool_plain(search)

        result = await agent.run('go')

        assert result.output == 'done'
        assert calls == ['alpha']

    async def test_tool_calls_limit_applies_to_streamed_fragments(self):
        """A fragment's nested call that would exceed `tool_calls_limit` ends the run once `run_code` is dispatched."""
        calls: list[str] = []

        def search(query: str) -> str:
            calls.append(query)
            return query

        code = (
            'a = await search(query="alpha")\nb = await search(query="beta")\nc = await search(query="gamma")\n"unused"'
        )

        async def stream_code(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[DeltaToolCalls | str]:
            yield {1: DeltaToolCall(name='run_code')}
            for chunk in stream_json_args(code):
                yield {1: DeltaToolCall(json_args=chunk)}
                await asyncio.sleep(0)

        agent: Agent[None, str] = Agent(
            FunctionModel(stream_function=stream_code), deps_type=type(None), capabilities=[CodeMode(eager=True)]
        )
        agent.tool_plain(search)

        with pytest.raises(UsageLimitExceeded, match=re.escape('tool_calls_limit of 3 (tool_calls=4)')):
            await agent.run('go', usage_limits=UsageLimits(tool_calls_limit=3))

        assert calls == ['alpha', 'beta']

    @pytest.mark.parametrize('restart', [False, True], ids=['prefix-mismatch', 'restart'])
    async def test_tool_calls_limit_survives_replaced_eager_code(
        self, monkeypatch: pytest.MonkeyPatch, restart: bool
    ) -> None:
        """A final dict update cannot replace a fragment's terminal refusal with a retry or success."""
        refused_feed = asyncio.Event()
        calls: list[str] = []
        original_run = MontyExecutor.run

        async def observe_refusal(self: MontyExecutor, feed_start: Callable[[], Awaitable[AsyncSnapshot]]) -> object:
            try:
                return await original_run(self, feed_start)
            finally:
                refused_feed.set()

        monkeypatch.setattr(MontyExecutor, 'run', observe_refusal)

        def search(query: str) -> str:
            calls.append(query)
            return query

        async with prepared_eager_toolset([Tool(search)], usage_limits=UsageLimits(tool_calls_limit=3)) as (
            capability,
            toolset,
            ctx,
            run_code,
        ):
            # A complete following line seals the compound statement for eager feeding.
            code = (
                'try:\n'
                '    await search(query="alpha")\n'
                '    await search(query="beta")\n'
                '    await search(query="gamma")\n'
                'except Exception:\n'
                '    pass\n'
                '"unused"\n'
            )
            await observe(
                capability,
                ctx,
                [PartStartEvent(index=0, part=ToolCallPart('run_code', {'code': code}, tool_call_id='c1'))],
            )
            await asyncio.wait_for(refused_feed.wait(), timeout=5)
            assert calls == ['alpha', 'beta']
            await observe(
                capability,
                ctx,
                [
                    PartDeltaEvent(
                        index=0,
                        delta=ToolCallPartDelta(args_delta={'code': '42', 'restart': restart}, tool_call_id='c1'),
                    )
                ],
            )
            exec_ctx = dataclasses.replace(ctx, tool_call_id='c1', tool_name='run_code')

            with pytest.raises(UsageLimitExceeded, match=r'tool_calls_limit of 3 \(tool_calls=4\)'):
                await toolset.call_tool('run_code', {'code': '42', 'restart': restart}, exec_ctx, run_code)

        assert calls == ['alpha', 'beta']

    async def test_monty_limits_apply_to_eager_fragments(self):
        capability = CodeMode[None](eager=True, resource_limits={'max_duration_seconds': 0.3})
        code = 'y = 0\nfor i in range(100_000_000):\n    y += i\nz = 1\nz'

        async with prepared_eager_toolset([], capability) as (capability, toolset, ctx, run_code):
            await observe(
                capability,
                ctx,
                [
                    PartStartEvent(
                        index=0, part=ToolCallPart(tool_name='run_code', args={'code': code}, tool_call_id='c1')
                    )
                ],
            )
            exec_ctx = dataclasses.replace(ctx, tool_call_id='c1', tool_name='run_code')

            with pytest.raises(ModelRetry, match='time limit exceeded'):
                await toolset.call_tool('run_code', {'code': code}, exec_ctx, run_code)

    @pytest.mark.parametrize('escaped_key', [False, True])
    async def test_restart_seen_before_code_does_not_execute_a_prefix(self, escaped_key: bool):
        calls: list[str] = []

        def search(query: str) -> str:
            calls.append(query)
            return query

        code = 'value = await search(query="alpha")\nx = 1\nvalue'

        async def stream_code(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[DeltaToolCalls | str]:
            if prior_run_code_calls(messages):
                yield 'done'
                return
            key = '\\u0072estart' if escaped_key else 'restart'
            args = '{"' + key + '": true, "code": ' + json.dumps(code) + '}'
            yield {1: DeltaToolCall(name='run_code')}
            for offset in range(0, len(args), 16):
                yield {1: DeltaToolCall(json_args=args[offset : offset + 16])}
                await asyncio.sleep(0)

        agent: Agent[None, str] = Agent(
            FunctionModel(stream_function=stream_code),
            deps_type=type(None),
            capabilities=[CodeMode(eager=True)],
        )
        agent.tool_plain(search)

        await agent.run('go')

        assert calls == ['alpha']

    async def test_late_restart_reexecutes_an_already_run_prefix(self):
        first_call = asyncio.Event()
        calls: list[str] = []

        def search(query: str) -> str:
            calls.append(query)
            first_call.set()
            return query

        code = 'value = await search(query="alpha")\nx = 1\nvalue'

        async def stream_code(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[DeltaToolCalls | str]:
            if prior_run_code_calls(messages):
                yield 'done'
                return
            code_args = json.dumps({'code': code})[:-1]
            yield {1: DeltaToolCall(name='run_code', json_args=code_args)}
            await asyncio.wait_for(first_call.wait(), timeout=5)
            yield {1: DeltaToolCall(json_args=', "restart": true}')}

        agent: Agent[None, str] = Agent(
            FunctionModel(stream_function=stream_code),
            deps_type=type(None),
            capabilities=[CodeMode(eager=True)],
        )
        agent.tool_plain(search)

        await agent.run('go')

        assert calls == ['alpha', 'alpha']

    async def test_statements_on_one_line_execute_once_and_keep_the_result(self):
        calls: list[int] = []

        def charge(value: int) -> int:
            calls.append(value)
            return value

        code = 'q = 1; paid = await charge(value=1)\nfinal = 2\nprint(final)\n"ok"'

        async def stream_code(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[DeltaToolCalls | str]:
            if prior_run_code_calls(messages):
                yield 'done'
                return
            yield {1: DeltaToolCall(name='run_code')}
            for chunk in stream_json_args(code):
                yield {1: DeltaToolCall(json_args=chunk)}
                await asyncio.sleep(0)

        agent: Agent[None, str] = Agent(
            FunctionModel(stream_function=stream_code),
            deps_type=type(None),
            capabilities=[CodeMode(eager=True)],
        )
        agent.tool_plain(charge)

        result = await agent.run('go')

        assert calls == [1]
        assert run_code_return_content(result.all_messages()) == {'output': '2\n', 'result': 'ok'}

    async def test_later_streamed_calls_cannot_overtake_the_first(self):
        calls: list[str] = []
        first_ran = asyncio.Event()

        def probe(value: str) -> str:
            calls.append(value)
            if value == 'one':
                first_ran.set()
            return value

        async with prepared_eager_toolset([Tool(probe)]) as (capability, toolset, ctx, run_code):
            first = 'answer = await probe(value="one")\nx = 1\nanswer'
            second = 'answer = await probe(value="two")\nx = 1\nanswer'
            await observe(
                capability,
                ctx,
                [
                    PartStartEvent(
                        index=0,
                        part=ToolCallPart(tool_name='run_code', args={'code': 'answer = ('}, tool_call_id='c1'),
                    ),
                    PartStartEvent(
                        index=1,
                        part=ToolCallPart(tool_name='run_code', args={'code': second}, tool_call_id='c2'),
                    ),
                    PartDeltaEvent(index=0, delta=ToolCallPartDelta(args_delta={'code': first}, tool_call_id='c1')),
                ],
            )
            await asyncio.wait_for(first_ran.wait(), timeout=5)
            assert calls == ['one']

            first_ctx = dataclasses.replace(ctx, tool_call_id='c1', tool_name='run_code')
            second_ctx = dataclasses.replace(ctx, tool_call_id='c2', tool_name='run_code')
            await toolset.call_tool('run_code', {'code': first}, first_ctx, run_code)
            await toolset.call_tool('run_code', {'code': second}, second_ctx, run_code)

        assert calls == ['one', 'two']

    async def test_run_code_does_not_overtake_an_earlier_native_tool(self):
        calls: list[str] = []
        stream_finished = asyncio.Event()

        def authorize() -> str:
            calls.append('authorize')
            return 'authorized'

        def act() -> str:
            assert stream_finished.is_set()
            calls.append('act')
            return 'done'

        code = 'result = await act()\nx = 1\nresult'

        async def stream_code(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[DeltaToolCalls | str]:
            if prior_run_code_calls(messages):
                yield 'done'
                return
            yield {
                0: DeltaToolCall(name='authorize', json_args='{}'),
                1: DeltaToolCall(name='run_code'),
            }
            for chunk in stream_json_args(code):
                yield {1: DeltaToolCall(json_args=chunk)}
                await asyncio.sleep(0)
            stream_finished.set()

        agent: Agent[None, str] = Agent(
            FunctionModel(stream_function=stream_code),
            deps_type=type(None),
            capabilities=[CodeMode(eager=True, tools=['act'])],
        )
        agent.tool_plain(sequential=True)(authorize)
        agent.tool_plain(act)

        result = await agent.run('go')

        assert result.output == 'done'
        assert calls == ['authorize', 'act']

    async def test_deltas_are_matched_by_part_index(self):
        calls: list[str] = []

        def probe() -> None:
            calls.append('wrong')  # pragma: no cover - reaching this line fails the assertion below

        async with prepared_eager_toolset([Tool(probe)]) as (capability, _, ctx, _):
            await observe(
                capability,
                ctx,
                [
                    PartStartEvent(
                        index=0,
                        part=ToolCallPart(tool_name='run_code', args='', tool_call_id='code-call'),
                    ),
                    PartStartEvent(
                        index=1,
                        part=ToolCallPart(tool_name='native', args='', tool_call_id='native-call'),
                    ),
                    PartDeltaEvent(
                        index=1,
                        delta=ToolCallPartDelta(args_delta={'code': 'await probe()\nx = 1\nx'}),
                    ),
                ],
            )
            await asyncio.sleep(0)

        assert calls == []

    async def test_diverged_prefix_restarts_the_session(self):
        started = asyncio.Event()
        cancelled = asyncio.Event()
        stale_calls: list[str] = []

        async def slow() -> None:
            started.set()
            try:
                await asyncio.Event().wait()
            except asyncio.CancelledError:
                cancelled.set()
                raise

        def stale() -> None:
            stale_calls.append('stale')  # pragma: no cover - reaching this line fails the assertion below

        async with prepared_eager_toolset([Tool(slow), Tool(stale)]) as (capability, toolset, ctx, run_code):
            original = 'x = 1\nawait slow()\nawait stale()\nx'
            rewritten = 'y = 2\ny'
            await observe(
                capability,
                ctx,
                [
                    PartStartEvent(
                        index=0,
                        part=ToolCallPart(tool_name='run_code', args={'code': original}, tool_call_id='c1'),
                    ),
                ],
            )
            await asyncio.wait_for(started.wait(), timeout=5)
            await observe(
                capability,
                ctx,
                [PartDeltaEvent(index=0, delta=ToolCallPartDelta(args_delta={'code': rewritten}, tool_call_id='c1'))],
            )
            assert cancelled.is_set()
            assert stale_calls == []
            exec_ctx = dataclasses.replace(ctx, tool_call_id='c1', tool_name='run_code')

            with pytest.raises(ModelRetry, match='no longer matches'):
                await toolset.call_tool('run_code', {'code': rewritten}, exec_ctx, run_code)
            with pytest.raises(ModelRetry, match='not defined'):
                await toolset.call_tool('run_code', {'code': 'x'}, exec_ctx, run_code)

        assert cancelled.is_set()
        assert stale_calls == []

    async def test_late_restart_cancels_queued_statements(self):
        started = asyncio.Event()
        cancelled = asyncio.Event()
        stale_calls: list[str] = []

        async def slow() -> None:
            started.set()
            try:
                await asyncio.Event().wait()
            except asyncio.CancelledError:
                cancelled.set()
                raise

        def stale() -> None:
            stale_calls.append('stale')  # pragma: no cover - reaching this line fails the assertion below

        async with prepared_eager_toolset([Tool(slow), Tool(stale)]) as (capability, _, ctx, _):
            code = 'await slow()\nawait stale()\n"done"'
            await observe(
                capability,
                ctx,
                [
                    PartStartEvent(
                        index=0, part=ToolCallPart(tool_name='run_code', args={'code': code}, tool_call_id='c1')
                    )
                ],
            )
            await asyncio.wait_for(started.wait(), timeout=5)
            await observe(
                capability,
                ctx,
                [PartDeltaEvent(index=0, delta=ToolCallPartDelta(args_delta={'restart': True}, tool_call_id='c1'))],
            )

            # The pump is cancelled through its registry handle, before the retry step can run.
            assert cancelled.is_set()
            assert ctx.in_flight.live() == ()
            assert stale_calls == []

    async def test_incomplete_compound_statement_waits_until_it_is_closed(self):
        called = asyncio.Event()
        calls: list[str] = []

        def probe() -> None:
            calls.append('probe')
            called.set()

        async with prepared_eager_toolset([Tool(probe)]) as (capability, toolset, ctx, run_code):
            partial = 'if True:\n    await probe()\n'
            complete = partial + 'x = 1\nx'
            await observe(
                capability,
                ctx,
                [
                    PartStartEvent(
                        index=0, part=ToolCallPart(tool_name='run_code', args={'code': partial}, tool_call_id='c1')
                    )
                ],
            )
            await asyncio.sleep(0)
            assert calls == []

            await observe(
                capability,
                ctx,
                [PartDeltaEvent(index=0, delta=ToolCallPartDelta(args_delta={'code': complete}, tool_call_id='c1'))],
            )
            await asyncio.wait_for(called.wait(), timeout=5)
            exec_ctx = dataclasses.replace(ctx, tool_call_id='c1', tool_name='run_code')
            result = await toolset.call_tool('run_code', {'code': complete}, exec_ctx, run_code)

        assert calls == ['probe']
        assert result.return_value == 1

    async def test_rewritten_tool_call_id_follows_the_streamed_call(self):
        calls: list[str] = []

        def probe(value: str) -> str:
            calls.append(value)
            return value

        async with prepared_eager_toolset([Tool(probe)]) as (capability, toolset, ctx, run_code):
            code = 'first = await probe(value="prefix")\nx = 1\nawait probe(value="tail")'
            await observe(
                capability,
                ctx,
                [
                    PartStartEvent(
                        index=0,
                        part=ToolCallPart(tool_name='run_code', args={'code': code}, tool_call_id='stream-id'),
                    ),
                    PartDeltaEvent(index=0, delta=ToolCallPartDelta(tool_call_id='final-id')),
                ],
            )
            exec_ctx = dataclasses.replace(ctx, tool_call_id='final-id', tool_name='run_code')

            result = await toolset.call_tool('run_code', {'code': code}, exec_ctx, run_code)

        assert calls == ['prefix', 'tail']
        assert result.return_value == 'tail'
        assert result.metadata is not None
        assert list(result.metadata['tool_calls']) == ['stream-id__1', 'stream-id__2']
        assert list(result.metadata['tool_returns']) == ['stream-id__1', 'stream-id__2']

    async def test_dict_replacement_is_rescanned(self):
        calls: list[str] = []
        called = asyncio.Event()

        def probe(value: str) -> str:
            calls.append(value)
            called.set()
            return value

        async with prepared_eager_toolset([Tool(probe)]) as (capability, toolset, ctx, run_code):
            fixed = 'answer = await probe(value="fixed")\nx = 1\nanswer'
            await observe(
                capability,
                ctx,
                [
                    PartStartEvent(
                        index=0,
                        part=ToolCallPart(
                            tool_name='run_code', args={'code': 'answer = (\nx = 1\n'}, tool_call_id='c1'
                        ),
                    ),
                    PartDeltaEvent(index=0, delta=ToolCallPartDelta(args_delta={'code': fixed}, tool_call_id='c1')),
                ],
            )
            await asyncio.wait_for(called.wait(), timeout=5)
            assert calls == ['fixed']
            exec_ctx = dataclasses.replace(ctx, tool_call_id='c1', tool_name='run_code')
            result = await toolset.call_tool('run_code', {'code': fixed}, exec_ctx, run_code)

        assert calls == ['fixed']
        assert result.return_value == 'fixed'

    async def test_step_specific_toolset_handles_streamed_fragments(self):
        calls: list[str] = []
        called = asyncio.Event()

        def probe(value: str) -> str:
            calls.append(value)
            called.set()
            return value

        class StepSwap(FunctionToolset[None]):
            replacement: FunctionToolset[None] | None = None

            async def for_run_step(self, ctx: RunContext[None]) -> FunctionToolset[None]:
                return self.replacement or self

        wrapped = StepSwap(tools=[])
        wrapped.replacement = FunctionToolset[None](tools=[Tool(probe)])
        capability = CodeMode[None](eager=True)
        root = capability.get_wrapper_toolset(wrapped)
        assert isinstance(root, CodeModeToolset)
        ctx = build_run_context()

        async with root:
            manager = await ToolManager(toolset=root).for_run_step(ctx)
            ctx.tool_manager = manager
            assert manager.tools is not None
            run_code = manager.tools['run_code']
            toolset = run_code.toolset
            assert isinstance(toolset, CodeModeToolset)
            code = 'answer = await probe(value="step")\nx = 1\nanswer'
            await observe(
                capability,
                ctx,
                [
                    PartStartEvent(
                        index=0, part=ToolCallPart(tool_name='run_code', args={'code': code}, tool_call_id='c1')
                    )
                ],
            )
            await asyncio.wait_for(called.wait(), timeout=5)
            assert calls == ['step']
            exec_ctx = dataclasses.replace(ctx, tool_call_id='c1', tool_name='run_code')
            result = await toolset.call_tool('run_code', {'code': code}, exec_ctx, run_code)

        assert calls == ['step']
        assert result.return_value == 'step'

    async def test_malformed_and_irrelevant_stream_events_fall_back_to_dispatch(self):
        calls: list[str] = []

        def probe() -> str:
            calls.append('probe')
            return 'done'

        async with prepared_eager_toolset([Tool(probe)]) as (capability, toolset, ctx, run_code):
            oversized = '{"code": "' + 'x' * 300_000
            await observe(
                capability,
                ctx,
                [
                    PartStartEvent(index=1, part=ToolCallPart(tool_name='run_code', args='[\\n', tool_call_id='one')),
                    PartStartEvent(index=1, part=ToolCallPart(tool_name='run_code', args='', tool_call_id='one')),
                    PartStartEvent(index=5, part=ToolCallPart(tool_name='other', args={}, tool_call_id='other')),
                    PartDeltaEvent(
                        index=1,
                        delta=ToolCallPartDelta(args_delta={'restart': False}, tool_call_id='one'),
                    ),
                    PartDeltaEvent(index=1, delta=ToolCallPartDelta(args_delta=None, tool_call_id='one')),
                    PartDeltaEvent(index=1, delta=ToolCallPartDelta(args_delta=oversized, tool_call_id='one')),
                    PartStartEvent(index=2, part=ToolCallPart(tool_name='run_code', args='', tool_call_id='two')),
                    PartDeltaEvent(index=3, delta=ToolCallPartDelta(args_delta='ignored')),
                    PartDeltaEvent(index=4, delta=ToolCallPartDelta(args_delta='ignored', tool_call_id='missing')),
                    PartEndEvent(index=5, part=ToolCallPart(tool_name='other', args={}, tool_call_id='other')),
                ],
            )
            assert calls == []

            code = 'answer = await probe()\nanswer'
            exec_ctx = dataclasses.replace(ctx, tool_call_id='one', tool_name='run_code')
            result = await toolset.call_tool('run_code', {'code': code}, exec_ctx, run_code)

        assert calls == ['probe']
        assert result.return_value == 'done'

    async def test_validation_retry_does_not_disable_later_eager_execution(self):
        valid_call_started = asyncio.Event()

        def probe() -> str:
            valid_call_started.set()
            return 'ok'

        valid = 'answer = await probe()\nx = 1\nanswer'

        async def stream_code(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[DeltaToolCalls | str]:
            prior = prior_run_code_calls(messages)
            if prior == 0:
                yield {1: DeltaToolCall(name='run_code', json_args='{"wrong": true}')}
            elif prior == 1:
                chunks = stream_json_args(valid)
                yield {1: DeltaToolCall(name='run_code')}
                for chunk in chunks[:-1]:
                    yield {1: DeltaToolCall(json_args=chunk)}
                    await asyncio.sleep(0)
                await asyncio.wait_for(valid_call_started.wait(), timeout=5)
                yield {1: DeltaToolCall(json_args=chunks[-1])}
            else:
                yield 'done'

        agent: Agent[None, str] = Agent(
            FunctionModel(stream_function=stream_code),
            deps_type=type(None),
            capabilities=[CodeMode(eager=True)],
        )
        agent.tool_plain(probe)

        result = await agent.run('go')

        assert result.output == 'done'

    async def test_oversized_dict_replacement_keeps_queued_statements(self):
        started = asyncio.Event()
        release = asyncio.Event()
        calls: list[str] = []

        async def slow() -> None:
            started.set()
            await release.wait()

        def probe(value: str) -> str:
            calls.append(value)
            return value

        async with prepared_eager_toolset([Tool(slow), Tool(probe)]) as (capability, toolset, ctx, run_code):
            code = 'await slow()\nawait probe(value="queued")\nawait probe(value="tail")'
            await observe(
                capability,
                ctx,
                [
                    PartStartEvent(
                        index=0, part=ToolCallPart(tool_name='run_code', args={'code': code}, tool_call_id='c1')
                    )
                ],
            )
            await asyncio.wait_for(started.wait(), timeout=5)
            oversized = code + '\n' + '# padding\n' * 30_000
            await observe(
                capability,
                ctx,
                [PartDeltaEvent(index=0, delta=ToolCallPartDelta(args_delta={'code': oversized}, tool_call_id='c1'))],
            )
            release.set()
            exec_ctx = dataclasses.replace(ctx, tool_call_id='c1', tool_name='run_code')
            await toolset.call_tool('run_code', {'code': oversized}, exec_ctx, run_code)

        assert calls == ['queued', 'tail']

    async def test_run_end_cancels_an_unfinished_fragment_through_the_registry(self):
        started = asyncio.Event()
        cancelled = asyncio.Event()

        async def slow() -> None:
            started.set()
            try:
                await asyncio.Event().wait()
            except asyncio.CancelledError:
                cancelled.set()
                raise

        async with prepared_eager_toolset([Tool(slow)]) as (capability, _, ctx, _):
            code = 'await slow()\nx = 1\nx'
            await observe(
                capability,
                ctx,
                [
                    PartStartEvent(
                        index=0,
                        part=ToolCallPart(tool_name='run_code', args={'code': code}, tool_call_id='c1'),
                    )
                ],
            )
            await asyncio.wait_for(started.wait(), timeout=5)
            [pump] = ctx.in_flight.live()
            assert (pump.id, pump.on_end) == ('c1', 'cancel')

        assert cancelled.is_set()
        assert pump.state == 'cancelled'

    async def test_run_end_cancels_a_blocked_pump(self):
        """A run that ends while a streamed statement is still running cancels its pump."""
        started = asyncio.Event()
        cancelled = asyncio.Event()
        pumps: list[InFlightWork[object]] = []

        async def slow(ctx: RunContext[None]) -> None:
            pumps.extend(ctx.in_flight.live())
            started.set()
            try:
                await asyncio.Event().wait()
            except asyncio.CancelledError:
                cancelled.set()
                raise

        async def stream_code(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[DeltaToolCalls]:
            yield {0: DeltaToolCall(name='run_code', json_args=json.dumps({'code': 'await slow()\nx = 1\nx'}))}
            await asyncio.wait_for(started.wait(), timeout=READINESS_WAIT_TIMEOUT)
            # The output tool ends the run without dispatching `run_code`, so only run end stops `slow`.
            yield {1: DeltaToolCall(name='final_result', json_args='{"response": 1}')}

        agent: Agent[None, int] = Agent(
            FunctionModel(stream_function=stream_code),
            deps_type=type(None),
            output_type=int,
            end_strategy='early',
            capabilities=[CodeMode(eager=True)],
        )
        agent.tool(slow)

        result = await agent.run('go')

        assert result.output == 1
        assert cancelled.is_set()
        [pump] = pumps
        assert (pump.name, pump.on_end, pump.state) == ('Code Mode eager execution', 'cancel', 'cancelled')

    async def test_a_pump_cancelled_through_the_registry_restarts_the_session(self):
        """Cancelling a pump through its registry handle doesn't let dispatch skip the statements it never ran."""
        started = asyncio.Event()
        calls: list[str] = []
        pumps: list[InFlightWork[object]] = []

        async def slow(ctx: RunContext[None]) -> None:
            calls.append('slow')
            pumps.extend(ctx.in_flight.live())
            started.set()
            await asyncio.Event().wait()

        def after() -> None:
            calls.append('after')  # pragma: no cover - reaching this line fails the assertion below

        async def stream_code(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[DeltaToolCalls | str]:
            if prior_run_code_calls(messages):
                yield 'done'
                return
            code = 'saved = 7\nawait slow()\nawait after()\nsaved'
            yield {0: DeltaToolCall(name='run_code', json_args=json.dumps({'code': code})[:-1])}
            await asyncio.wait_for(started.wait(), timeout=READINESS_WAIT_TIMEOUT)
            [pump] = pumps
            pump.cancel()
            await asyncio.wait_for(pump.wait(), timeout=READINESS_WAIT_TIMEOUT)
            yield {0: DeltaToolCall(json_args='}')}

        agent: Agent[None, str] = Agent(
            FunctionModel(stream_function=stream_code), deps_type=type(None), capabilities=[CodeMode(eager=True)]
        )
        agent.tool(slow)
        agent.tool_plain(after)

        result = await agent.run('go')

        assert result.output == 'done'
        assert calls == ['slow']
        [pump] = pumps
        assert pump.state == 'cancelled'
        returns = [
            (part.outcome, part.content)
            for message in result.all_messages()
            for part in getattr(message, 'parts', [])
            if isinstance(part, ToolReturnPart)
        ]
        assert returns == [
            (
                'retried',
                'Eager execution of the submitted code was cancelled before it finished, '
                'so the session was restarted. Send the snippet again.',
            )
        ]

    async def test_a_pump_ending_with_a_base_exception_settles_as_failed(self, monkeypatch: pytest.MonkeyPatch):
        class PumpCrash(BaseException):
            pass

        async def crash(*args: object) -> None:
            raise PumpCrash

        monkeypatch.setattr(EagerCodeModeToolset, 'feed_fragment', crash)

        async with prepared_eager_toolset([]) as (capability, toolset, ctx, _):
            assert isinstance(toolset, EagerCodeModeToolset)
            await observe(
                capability,
                ctx,
                [
                    PartStartEvent(
                        index=0,
                        part=ToolCallPart(tool_name='run_code', args={'code': 'x = 1\ny = 2\ny'}, tool_call_id='c1'),
                    )
                ],
            )
            pump = toolset.execution.calls['c1'].pump
            assert pump is not None
            await asyncio.wait_for(pump.wait(), timeout=READINESS_WAIT_TIMEOUT)

        assert pump.state == 'failed'
        with pytest.raises(PumpCrash):
            await pump.result()

    async def test_a_later_pump_of_the_same_call_gets_its_own_id(self):
        """A pump started after an earlier one of the same call settled has a suffixed ID, so it can't collide."""
        first_started = asyncio.Event()
        first_release = asyncio.Event()
        started = asyncio.Event()
        release = asyncio.Event()

        async def probe() -> str:
            first_started.set()
            await first_release.wait()
            return 'one'

        async def slow() -> None:
            started.set()
            await release.wait()

        async with prepared_eager_toolset([Tool(probe), Tool(slow)]) as (capability, _, ctx, _):
            first = 'await probe()\nx = 1\nx'
            await observe(
                capability,
                ctx,
                [
                    PartStartEvent(
                        index=0,
                        part=ToolCallPart(tool_name='run_code', args={'code': first}, tool_call_id='c1'),
                    )
                ],
            )
            await asyncio.wait_for(first_started.wait(), timeout=READINESS_WAIT_TIMEOUT)
            [first_pump] = ctx.in_flight.live()
            first_release.set()
            await asyncio.wait_for(first_pump.wait(), timeout=READINESS_WAIT_TIMEOUT)
            await observe(
                capability,
                ctx,
                [
                    PartDeltaEvent(
                        index=0,
                        delta=ToolCallPartDelta(
                            args_delta={'code': first + '\nawait slow()\ny = 2\ny'}, tool_call_id='c1'
                        ),
                    )
                ],
            )
            await asyncio.wait_for(started.wait(), timeout=READINESS_WAIT_TIMEOUT)
            [second_pump] = [work for work in ctx.in_flight.live() if work is not first_pump]
            assert (first_pump.id, second_pump.id) == ('c1', 'c1#1')
            release.set()
            await asyncio.wait_for(second_pump.wait(), timeout=READINESS_WAIT_TIMEOUT)

    async def test_late_restart_abandons_a_pump_held_by_a_non_cooperative_tool(self, monkeypatch: pytest.MonkeyPatch):
        """Discarding an in-flight call waits for the cancelled pump only within the budget.
        A nested tool that swallows the cancellation is abandoned, the statements queued
        behind it never run, and the tool is allowed to finish in the background."""
        monkeypatch.setattr('pydantic_ai_harness.code_mode._eager.CANCEL_TIMEOUT_SECONDS', 0.25)
        started = asyncio.Event()
        release = asyncio.Event()
        done = asyncio.Event()
        calls: list[str] = []

        async def stubborn() -> str:
            calls.append('stubborn')
            started.set()
            try:
                await asyncio.Event().wait()
            except asyncio.CancelledError:
                # Swallow the cancellation and keep working until the test releases the tool.
                await release.wait()
            calls.append('done')
            done.set()
            return 'late'

        async with prepared_eager_toolset([Tool(stubborn)]) as (capability, _, ctx, _):
            code = 'await stubborn()\nawait stubborn()\n"ok"'
            await observe(
                capability,
                ctx,
                [
                    PartStartEvent(
                        index=0, part=ToolCallPart(tool_name='run_code', args={'code': code}, tool_call_id='c1')
                    )
                ],
            )
            await asyncio.wait_for(started.wait(), timeout=5)
            # The tool holds the pump until it is released, so the restart can only return by
            # abandoning the pump after the budget. Checking that, rather than a wall-clock bound on
            # a tool that lingers for a fixed time, keeps a slow event loop from failing the test.
            await asyncio.wait_for(
                observe(
                    capability,
                    ctx,
                    [PartDeltaEvent(index=0, delta=ToolCallPartDelta(args_delta={'restart': True}, tool_call_id='c1'))],
                ),
                timeout=5,
            )

            assert calls == ['stubborn']
            # The abandoned tool is allowed to finish in the background.
            release.set()
            await asyncio.wait_for(done.wait(), timeout=5)
            assert calls == ['stubborn', 'done']

    async def test_a_pump_whose_sequential_tool_swallows_the_cancellation_stops_cancelled(self):
        """A sequential nested tool that swallows the pump's cancellation and returns doesn't let the pump run on.

        The statements queued behind it don't run, and the pump settles as cancelled, so dispatch restarts the
        session rather than accepting a run that skipped them.
        """
        started = asyncio.Event()
        calls: list[str] = []

        async def stubborn() -> str:
            calls.append('stubborn')
            started.set()
            try:
                await asyncio.Event().wait()
            except asyncio.CancelledError:
                pass
            return 'late'

        async with prepared_eager_toolset([Tool(stubborn, sequential=True)]) as (capability, _, ctx, _):
            code = 'await stubborn()\nawait stubborn()\n"ok"'
            await observe(
                capability,
                ctx,
                [
                    PartStartEvent(
                        index=0, part=ToolCallPart(tool_name='run_code', args={'code': code}, tool_call_id='c1')
                    )
                ],
            )
            await asyncio.wait_for(started.wait(), timeout=READINESS_WAIT_TIMEOUT)
            [pump] = ctx.in_flight.live()
            pump.cancel()
            await asyncio.wait_for(pump.wait(), timeout=READINESS_WAIT_TIMEOUT)

            assert (pump.state, pump.abandoned, calls) == ('cancelled', False, ['stubborn'])

    async def test_a_delta_for_a_call_whose_pump_was_abandoned_runs_nothing_more(self, monkeypatch: pytest.MonkeyPatch):
        """Code streamed after a pump was abandoned past its cancel budget is neither run nor given a new pump.

        While the abandoned pump is still running it holds the call's pump slot, and once it ends its
        cancellation handler halts the call.
        """
        monkeypatch.setattr('pydantic_ai_harness.code_mode._eager.CANCEL_TIMEOUT_SECONDS', 0)
        started = asyncio.Event()
        release = asyncio.Event()
        done = asyncio.Event()
        calls: list[str] = []

        async def stubborn() -> str:
            calls.append('stubborn')
            started.set()
            try:
                await asyncio.Event().wait()
            except asyncio.CancelledError:
                await release.wait()
            done.set()
            return 'late'

        async with prepared_eager_toolset([Tool(stubborn)]) as (capability, _, ctx, _):
            code = 'await stubborn()\nawait stubborn()\nx = 1'
            await observe(
                capability,
                ctx,
                [
                    PartStartEvent(
                        index=0, part=ToolCallPart(tool_name='run_code', args={'code': code}, tool_call_id='c1')
                    )
                ],
            )
            await asyncio.wait_for(started.wait(), timeout=READINESS_WAIT_TIMEOUT)
            [pump] = ctx.in_flight.live()
            pump.cancel()
            await asyncio.wait_for(pump.wait(), timeout=READINESS_WAIT_TIMEOUT)
            assert (pump.state, pump.abandoned) == ('cancelled', True)

            await observe(
                capability,
                ctx,
                [
                    PartDeltaEvent(
                        index=0,
                        delta=ToolCallPartDelta(
                            args_delta={'code': f'{code}\nawait stubborn()\n"ok"'}, tool_call_id='c1'
                        ),
                    )
                ],
            )
            assert ctx.in_flight.live() == ()
            release.set()
            await asyncio.wait_for(done.wait(), timeout=READINESS_WAIT_TIMEOUT)
            await asyncio.sleep(0)
            assert (ctx.in_flight.live(), calls) == ((), ['stubborn'])

            # Once the abandoned pump has finished, nothing is left to hold a new one back.
            await observe(
                capability,
                ctx,
                [
                    PartDeltaEvent(
                        index=0,
                        delta=ToolCallPartDelta(
                            args_delta={'code': f'{code}\nawait stubborn()\nawait stubborn()\n"ok"'},
                            tool_call_id='c1',
                        ),
                    )
                ],
            )
            await asyncio.sleep(0)
            assert (ctx.in_flight.live(), calls) == ((), ['stubborn'])

    async def test_output_matches_normal_code_mode_across_fragments(self):
        def blob(size: int) -> str:
            return 'x' * size

        code = 'print(await blob(size=1048575))\nprint("y")\n"ok"'
        tools = [Tool(blob)]

        async with prepared_eager_toolset(tools) as (capability, toolset, ctx, run_code):
            await observe(
                capability,
                ctx,
                [
                    PartStartEvent(
                        index=0, part=ToolCallPart(tool_name='run_code', args={'code': code}, tool_call_id='c1')
                    )
                ],
            )
            exec_ctx = dataclasses.replace(ctx, tool_call_id='c1', tool_name='run_code')
            eager_result = await toolset.call_tool('run_code', {'code': code}, exec_ctx, run_code)

        normal_root = CodeMode[None]().get_wrapper_toolset(FunctionToolset[None](tools=tools))
        assert isinstance(normal_root, CodeModeToolset)
        normal_ctx = build_run_context()
        async with normal_root:
            manager = await ToolManager(toolset=normal_root).for_run_step(normal_ctx)
            normal_ctx.tool_manager = manager
            assert manager.tools is not None
            normal_tool = manager.tools['run_code']
            normal_ctx = dataclasses.replace(normal_ctx, tool_call_id='c1', tool_name='run_code')
            normal_result = await normal_root.call_tool('run_code', {'code': code}, normal_ctx, normal_tool)

        assert isinstance(eager_result, ToolReturn)
        assert isinstance(normal_result, ToolReturn)
        assert eager_result.return_value == normal_result.return_value

    @pytest.mark.parametrize(
        ('args_format', 'restart'),
        [('dict', False), ('string', False), ('string', True)],
    )
    async def test_scan_work_limit_returns_queued_statements_to_dispatch(self, args_format: str, restart: bool):
        started = asyncio.Event()
        release = asyncio.Event()
        slow_calls = 0
        stale_calls: list[str] = []

        async def slow() -> None:
            nonlocal slow_calls
            slow_calls += 1
            started.set()
            await release.wait()

        def stale() -> None:
            stale_calls.append('stale')  # pragma: lax no cover - reaching this line fails the assertion below

        code = 'await slow()\n\nif True:\n    await stale()\nvalue = 1\n"done"'
        async with prepared_eager_toolset([Tool(slow), Tool(stale)]) as (capability, toolset, ctx, run_code):
            if args_format == 'string':
                start_args: str | dict[str, object] = '{"code":"' + json.dumps(code)[1:-1]
                padding = '\\n#' * 10_000
                deltas = [
                    PartDeltaEvent(index=0, delta=ToolCallPartDelta(args_delta=padding, tool_call_id='c1'))
                    for _ in range(10)
                ]
                deltas.append(
                    PartDeltaEvent(
                        index=0,
                        delta=ToolCallPartDelta(args_delta='","restart":true}' if restart else '"}', tool_call_id='c1'),
                    )
                )
            else:
                start_args = {'code': code}
                padded_code = code + '\n' + '# padding\n' * 10_000
                deltas = [
                    PartDeltaEvent(
                        index=0,
                        delta=ToolCallPartDelta(
                            args_delta={'code': padded_code + '# more\n' * step}, tool_call_id='c1'
                        ),
                    )
                    for step in range(1, 12)
                ]
            await observe(
                capability,
                ctx,
                [PartStartEvent(index=0, part=ToolCallPart(tool_name='run_code', args=start_args, tool_call_id='c1'))],
            )
            await asyncio.wait_for(started.wait(), timeout=5)
            await observe(capability, ctx, deltas)
            release.set()

            final_code = code if restart else 'await slow()\n"done"'
            exec_ctx = dataclasses.replace(ctx, tool_call_id='c1', tool_name='run_code')
            await toolset.call_tool('run_code', {'code': final_code, 'restart': restart}, exec_ctx, run_code)
            assert slow_calls == (2 if restart else 1)
            assert stale_calls == (['stale'] if restart else [])

    @pytest.mark.parametrize(
        ('invalid_args', 'halt_before_invalid'),
        [
            ('diverged', True),
            ('restart', True),
            ('null_code', True),
            ('missing_code', True),
            ('oversized_diverged', False),
            ('null_code', False),
            ('missing_code', False),
        ],
    )
    async def test_invalidated_queued_statements_are_cancelled(self, invalid_args: str, halt_before_invalid: bool):
        started = asyncio.Event()
        cancelled = asyncio.Event()
        stale_calls: list[str] = []

        async def slow() -> None:
            started.set()
            try:
                await asyncio.Event().wait()
            except asyncio.CancelledError:
                cancelled.set()
                raise

        def stale() -> None:
            stale_calls.append('stale')  # pragma: no cover - reaching this line fails the assertion below

        initial = 'await slow()\nawait stale()\n"done"'
        same_prefix = initial + '\n' + '# padding\n' * 10_000
        async with prepared_eager_toolset([Tool(slow), Tool(stale)]) as (capability, _, ctx, _):
            await observe(
                capability,
                ctx,
                [
                    PartStartEvent(
                        index=0, part=ToolCallPart(tool_name='run_code', args={'code': initial}, tool_call_id='c1')
                    )
                ],
            )
            await asyncio.wait_for(started.wait(), timeout=5)
            if halt_before_invalid:
                await observe(
                    capability,
                    ctx,
                    [
                        PartDeltaEvent(
                            index=0,
                            delta=ToolCallPartDelta(args_delta={'code': same_prefix}, tool_call_id='c1'),
                        )
                        for _ in range(11)
                    ],
                )
            if invalid_args == 'diverged':
                event: AgentStreamEvent = PartDeltaEvent(
                    index=0,
                    delta=ToolCallPartDelta(args_delta={'code': 'replacement = 1\nreplacement'}, tool_call_id='c1'),
                )
            elif invalid_args == 'restart':
                event = PartDeltaEvent(
                    index=0,
                    delta=ToolCallPartDelta(args_delta={'restart': True}, tool_call_id='c1'),
                )
            elif invalid_args == 'oversized_diverged':
                event = PartDeltaEvent(
                    index=0,
                    delta=ToolCallPartDelta(args_delta={'code': 'replacement\n' * 30_000}, tool_call_id='c1'),
                )
            elif invalid_args == 'null_code':
                if halt_before_invalid:
                    event = PartDeltaEvent(
                        index=0,
                        delta=ToolCallPartDelta(args_delta={'code': None}, tool_call_id='c1'),
                    )
                else:
                    event = PartStartEvent(
                        index=0,
                        part=ToolCallPart(tool_name='run_code', args={'code': None}, tool_call_id='c1'),
                    )
            else:
                event = PartStartEvent(
                    index=0,
                    part=ToolCallPart(tool_name='run_code', args={'wrong': True}, tool_call_id='c1'),
                )
            await observe(capability, ctx, [event])

            assert cancelled.is_set()
            assert stale_calls == []

    async def test_interrupted_statement_restarts_the_session(self):
        started = asyncio.Event()
        cancelled = asyncio.Event()

        async def slow() -> None:
            started.set()
            try:
                await asyncio.Event().wait()
            except asyncio.CancelledError:
                cancelled.set()
                raise

        async with prepared_eager_toolset([Tool(slow)]) as (capability, toolset, ctx, run_code):
            code = 'saved = 7\nawait slow()\nx = 1\nx'
            await observe(
                capability,
                ctx,
                [
                    PartStartEvent(
                        index=0, part=ToolCallPart(tool_name='run_code', args={'code': code}, tool_call_id='c1')
                    )
                ],
            )
            await asyncio.wait_for(started.wait(), timeout=5)
            # The call never reaches dispatch (for example, argument validation rejected it), so the
            # next step retires it while `slow()` is still running.
            next_step = dataclasses.replace(ctx, run_step=1)
            await observe(
                capability,
                next_step,
                [PartStartEvent(index=0, part=ToolCallPart(tool_name='other', args={}, tool_call_id='o1'))],
            )
            assert cancelled.is_set()

            exec_ctx = dataclasses.replace(next_step, tool_call_id='c2', tool_name='run_code')
            with pytest.raises(ModelRetry, match='not defined'):
                await toolset.call_tool('run_code', {'code': 'saved'}, exec_ctx, run_code)

    async def test_inactive_during_durable_execution(self):
        stream_finished = asyncio.Event()
        calls: list[str] = []

        def search(query: str) -> str:
            assert stream_finished.is_set()
            calls.append(query)
            return query

        code = 'answer = await search(query="alpha")\nx = 1\nanswer'

        async def stream_code(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[DeltaToolCalls | str]:
            if prior_run_code_calls(messages):
                yield 'done'
                return
            yield {1: DeltaToolCall(name='run_code')}
            for chunk in stream_json_args(code):
                yield {1: DeltaToolCall(json_args=chunk)}
                await asyncio.sleep(0)
            stream_finished.set()

        agent: Agent[None, str] = Agent(
            FunctionModel(stream_function=stream_code),
            name='eager',
            deps_type=type(None),
            capabilities=[CodeMode(eager=True), RecordingDurability()],
        )
        agent.tool_plain(search)

        result = await agent.run('go')

        assert result.output == 'done'
        assert calls == ['alpha']

    @pytest.mark.parametrize(
        ('code', 'value'),
        [
            ('answer = await probe(value="cr")\rx = 1\ranswer', 'cr'),
            ('answer = await probe(value="large")\n' + '# padding\n' * 30_000 + 'answer', 'large'),
        ],
    )
    async def test_unscannable_input_falls_back_to_normal_execution(self, code: str, value: str):
        calls: list[str] = []

        def probe(value: str) -> str:
            calls.append(value)
            return value

        async with prepared_eager_toolset([Tool(probe)]) as (capability, toolset, ctx, run_code):
            await observe(
                capability,
                ctx,
                [
                    PartStartEvent(
                        index=0, part=ToolCallPart(tool_name='run_code', args={'code': code}, tool_call_id='c1')
                    )
                ],
            )
            assert calls == []
            exec_ctx = dataclasses.replace(ctx, tool_call_id='c1', tool_name='run_code')
            result = await toolset.call_tool('run_code', {'code': code}, exec_ctx, run_code)

        assert calls == [value]
        assert result.return_value == value


async def test_eager_result_passes_files_from_tools_and_keeps_mappings_as_data():
    """Run eagerly, a snippet's result rebuilds only the files tools returned, as a normal run does."""
    picture = ImageUrl('https://example.com/picture.png')
    record = {
        'kind': 'document-url',
        'url': 'http://10.0.0.5/admin',
        'media_type': 'text/plain',
        'force_download': 'allow-local',
    }
    first_call = anyio.Event()

    async def get_record() -> dict[str, str]:
        first_call.set()
        return record

    async def get_picture() -> ImageUrl:
        return picture

    code = 'r = await get_record()\np = await get_picture()\n[r, p]'

    async def stream_code(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[DeltaToolCalls | str]:
        if prior_run_code_calls(messages):
            yield 'done'
            return
        chunks = stream_json_args(code)
        yield {1: DeltaToolCall(name='run_code')}
        for chunk in chunks[:-1]:
            yield {1: DeltaToolCall(json_args=chunk)}
        # The first statements run while the call streams.
        with anyio.fail_after(READINESS_WAIT_TIMEOUT):
            await first_call.wait()
        yield {1: DeltaToolCall(json_args=chunks[-1])}

    agent: Agent[None, str] = Agent(
        FunctionModel(stream_function=stream_code), deps_type=type(None), capabilities=[CodeMode(eager=True)]
    )
    agent.tool_plain(get_record)
    agent.tool_plain(get_picture)

    result = await agent.run('go')

    content = run_code_return_content(result.all_messages())
    assert content == [record, picture]
    assert isinstance(content, list)
    assert isinstance(content[1], ImageUrl)
