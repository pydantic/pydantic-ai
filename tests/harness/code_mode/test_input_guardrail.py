"""Streamed `CodeMode` execution composed with `InputGuardrail`.

Eager and speculative execution run code and nested tool calls while the model is still streaming
the `run_code` call. A parallel `InputGuardrail` decides during that same stream, so that work waits
for its verdict before running anything, the way normal tool dispatch waits for the model request
to finish.
"""

from __future__ import annotations

import asyncio
import json
import re
from collections.abc import AsyncIterator, Callable
from datetime import datetime
from pathlib import Path

import pytest
from pydantic_monty import ExternalModule, MountDir, OsFunction

from pydantic_ai import Agent, ModelRequestContext, ModelRetry, RunContext, ToolOutput
from pydantic_ai.capabilities import AgentCapability, Hooks, WrapModelRequestHandler
from pydantic_ai.exceptions import SkipModelRequest, UsageLimitExceeded
from pydantic_ai.messages import (
    AgentStreamEvent,
    ModelMessage,
    ModelRequest,
    ModelResponse,
    TextPart,
    ToolCallPart,
    ToolReturnPart,
)
from pydantic_ai.models.function import AgentInfo, DeltaToolCall, DeltaToolCalls, FunctionModel
from pydantic_ai.usage import UsageLimits
from pydantic_ai_harness import CodeMode, GuardrailResult, InputGuardrail
from pydantic_ai_harness.code_mode import CodeModeToolset
from pydantic_ai_harness.guardrails._capability import input_guardrails_allow
from tests._timeouts import READINESS_WAIT_TIMEOUT

from .._recording_durability import RecordingDurability
from .repl_store import MemoryReplStore

CODE = 'a = await ping(n=1)\nb = await ping(n=2)\n[a, b]'
_ARGS = json.dumps({'code': CODE})
_CUT = _ARGS.index('[a, b]')
FIRST_CHUNK, LAST_CHUNK = _ARGS[:_CUT], _ARGS[_CUT:]
"""The first chunk closes the first statement for eager execution and completes both calls for speculation."""

STREAMED_TIERS = [
    pytest.param(lambda: CodeMode[None](eager=True), id='eager'),
    pytest.param(lambda: CodeMode[None](speculate=['ping']), id='speculate'),
    pytest.param(lambda: CodeMode[None](eager=True, speculate=['ping']), id='eager-speculate'),
]


def guard_deciding_after_a_retried_first_response(
    result: GuardrailResult,
) -> tuple[InputGuardrail[None], Hooks[None]]:
    """A parallel guard returning `result`, and hooks that reject the first model response with `ModelRetry`.

    The guard decides once the rejected response's task has finished raising, which gives
    `wrap_model_request` the first chance to act on the retry.
    """
    response_task: asyncio.Future[asyncio.Task[object] | None] = asyncio.get_running_loop().create_future()
    hooks = Hooks[None]()

    @hooks.on.after_model_request
    async def retry_first_response(
        ctx: RunContext[None], request_context: ModelRequestContext, response: ModelResponse
    ) -> ModelResponse:
        if not response_task.done():
            response_task.set_result(asyncio.current_task())
            raise ModelRetry('try again')
        return response

    async def guard(prompt: str) -> GuardrailResult:
        task = await response_task
        assert task is not None
        await asyncio.wait({task})
        return result

    return InputGuardrail[None](guard=guard, parallel=True), hooks


def watch_verdict_wait(monkeypatch: pytest.MonkeyPatch, waiting: asyncio.Event) -> None:
    """Set `waiting` once streamed Code Mode work waits for the input guardrails' verdict."""

    async def allow(ctx: RunContext[object]) -> bool:
        waiting.set()
        return await input_guardrails_allow(ctx)

    for module in (
        'pydantic_ai_harness._code_tools',
        'pydantic_ai_harness.code_mode._eager',
        'pydantic_ai_harness.code_mode._toolset',
    ):
        monkeypatch.setattr(f'{module}.input_guardrails_allow', allow)


class GuardedRun:
    """A streamed `run_code` call whose last chunk waits for `ping(n=1)` to run.

    The stream sends its first chunk once `first_chunk_released` is set, which it is by default.
    It then waits for a nested call to start, records which calls ran by then, and lets a parallel
    guard decide. Holding the last chunk until `ping(n=1)` ran makes any call that runs at all run
    before the stream finished.
    """

    def __init__(self, first_chunk: str = FIRST_CHUNK) -> None:
        self.first_chunk = first_chunk
        self.calls: list[int] = []
        self.calls_at_verdict: list[int] | None = None
        self.call_started = asyncio.Event()
        self.verdict_due = asyncio.Event()
        self.first_call_ran = asyncio.Event()
        self.requested = asyncio.Event()
        self.first_chunk_released = asyncio.Event()
        self.first_chunk_released.set()

    def watch_verdict_wait(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """Count a call as started once it waits for the input guardrails' verdict, before `ping` runs.

        Eager execution waits before feeding the snippet, and a nested tool or module call, speculative
        or not, before dispatching it.
        """
        watch_verdict_wait(monkeypatch, self.call_started)

    async def ping(self, n: int) -> int:
        self.calls.append(n)
        if n == 1:
            self.call_started.set()
            self.first_call_ran.set()
        return n

    async def stream(self, messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[DeltaToolCalls | str]:
        last = messages[-1]
        if isinstance(last, ModelRequest) and any(isinstance(part, ToolReturnPart) for part in last.parts):
            yield 'done'
            return
        self.requested.set()
        await self.first_chunk_released.wait()
        yield {0: DeltaToolCall(name='run_code', json_args=self.first_chunk, tool_call_id='run_code_1')}
        await asyncio.wait_for(self.call_started.wait(), timeout=READINESS_WAIT_TIMEOUT)
        self.calls_at_verdict = list(self.calls)
        self.verdict_due.set()
        # A blocking verdict abandons the stream here, before the last chunk.
        await asyncio.wait_for(self.first_call_ran.wait(), timeout=READINESS_WAIT_TIMEOUT)
        yield {0: DeltaToolCall(json_args=LAST_CHUNK)}

    def agent(self, *capabilities: AgentCapability[None]) -> Agent[None, str]:
        agent = Agent(FunctionModel(stream_function=self.stream), deps_type=type(None), capabilities=capabilities)
        agent.tool_plain(self.ping)
        return agent


class TestCodeModeInputGuardrail:
    @pytest.mark.parametrize('code_mode', STREAMED_TIERS)
    async def test_parallel_guard_that_blocks_runs_no_nested_call(
        self, code_mode: Callable[[], CodeMode[None]], monkeypatch: pytest.MonkeyPatch
    ):
        run = GuardedRun()
        run.watch_verdict_wait(monkeypatch)

        async def guard(prompt: str) -> GuardrailResult:
            await run.verdict_due.wait()
            return GuardrailResult.block('blocked')

        result = await run.agent(code_mode(), InputGuardrail(guard=guard, parallel=True)).run('go')

        assert result.output == 'blocked'
        assert run.calls == []

    async def test_parallel_guard_that_blocks_runs_no_module_function(self, monkeypatch: pytest.MonkeyPatch):
        """A host module function is a side effect too, so an eager call to it waits for the verdict."""
        # The snippet calls the module function where the tool-call tests call the `ping` tool.
        run = GuardedRun(FIRST_CHUNK.replace('a = await ping', 'import hosted\\na = hosted.ping'))
        run.watch_verdict_wait(monkeypatch)

        async def guard(prompt: str) -> GuardrailResult:
            await run.verdict_due.wait()
            return GuardrailResult.block('blocked')

        # The blocked prompt must never reach it.
        def ping(n: int) -> int:  # pragma: no cover
            run.calls.append(n)
            run.first_call_ran.set()
            return n

        hosted = ExternalModule({'ping': ping}, stubs='def ping(n: int) -> int: ...')
        agent = Agent(
            FunctionModel(stream_function=run.stream),
            deps_type=type(None),
            capabilities=[
                CodeMode[None](eager=True, external_modules={'hosted': hosted}),
                InputGuardrail(guard=guard, parallel=True),
            ],
        )
        result = await agent.run('go')

        assert result.output == 'blocked'
        assert run.calls == []

    @pytest.mark.parametrize('wrapper', ['capability-func', 'prefix-tools'])
    async def test_parallel_guard_behind_a_wrapper_blocks_nested_calls(
        self, wrapper: str, monkeypatch: pytest.MonkeyPatch
    ):
        run = GuardedRun()
        run.watch_verdict_wait(monkeypatch)

        async def guard(prompt: str) -> GuardrailResult:
            await run.verdict_due.wait()
            return GuardrailResult.block('blocked')

        guardrail = InputGuardrail[None](guard=guard, parallel=True)
        wrapped: AgentCapability[None] = (
            guardrail.prefix_tools('guard') if wrapper == 'prefix-tools' else (lambda ctx: guardrail)
        )

        result = await run.agent(CodeMode[None](speculate=['ping']), wrapped).run('go')

        assert result.output == 'blocked'
        assert run.calls == []

    async def test_concurrent_run_allowed_first_does_not_release_another_runs_calls(
        self, monkeypatch: pytest.MonkeyPatch
    ):
        run = GuardedRun()
        run.watch_verdict_wait(monkeypatch)
        run.first_chunk_released.clear()

        async def guard(prompt: str) -> GuardrailResult:
            if prompt == 'allowed':
                return GuardrailResult.allow()
            await run.verdict_due.wait()
            return GuardrailResult.block('blocked')

        async def reply(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[str]:
            yield 'done'

        agent = run.agent(CodeMode[None](speculate=['ping']), InputGuardrail(guard=guard, parallel=True))
        blocked_run = asyncio.create_task(agent.run('blocked'))
        try:
            await asyncio.wait_for(run.requested.wait(), timeout=READINESS_WAIT_TIMEOUT)
            allowed = await agent.run('allowed', model=FunctionModel(stream_function=reply))
        finally:
            run.first_chunk_released.set()
        blocked = await blocked_run

        assert allowed.output == 'done'
        assert blocked.output == 'blocked'
        assert run.calls == []

    @pytest.mark.parametrize('code_mode', STREAMED_TIERS)
    async def test_parallel_guard_that_allows_releases_nested_calls_during_stream(
        self, code_mode: Callable[[], CodeMode[None]], monkeypatch: pytest.MonkeyPatch
    ):
        run = GuardedRun()
        run.watch_verdict_wait(monkeypatch)

        async def guard(prompt: str) -> GuardrailResult:
            await run.verdict_due.wait()
            return GuardrailResult.allow()

        result = await run.agent(code_mode(), InputGuardrail(guard=guard, parallel=True)).run('go')

        assert result.output == 'done'
        assert run.calls_at_verdict == []
        assert sorted(run.calls) == [1, 2]

    @pytest.mark.parametrize('code_mode', STREAMED_TIERS)
    async def test_call_over_tool_calls_limit_waits_for_a_parallel_guard_that_blocks(
        self, code_mode: Callable[[], CodeMode[None]], monkeypatch: pytest.MonkeyPatch
    ):
        """The verdict comes before the `tool_calls_limit` check, so the block ends the run, not the limit."""
        run = GuardedRun()
        run.watch_verdict_wait(monkeypatch)

        async def guard(prompt: str) -> GuardrailResult:
            await run.verdict_due.wait()
            return GuardrailResult.block('blocked')

        agent = run.agent(code_mode(), InputGuardrail(guard=guard, parallel=True))
        # `run_code` and `ping(n=1)` together already exceed the limit.
        result = await agent.run('go', usage_limits=UsageLimits(tool_calls_limit=1))

        assert result.output == 'blocked'
        assert run.calls == []

    @pytest.mark.parametrize('code_mode', STREAMED_TIERS)
    async def test_tool_calls_limit_counts_calls_a_parallel_guard_released(
        self, code_mode: Callable[[], CodeMode[None]], monkeypatch: pytest.MonkeyPatch
    ):
        """Calls that waited for the verdict together are checked against `tool_calls_limit` one at a time."""
        run = GuardedRun()
        run.watch_verdict_wait(monkeypatch)

        async def guard(prompt: str) -> GuardrailResult:
            await run.verdict_due.wait()
            return GuardrailResult.allow()

        agent = run.agent(code_mode(), InputGuardrail(guard=guard, parallel=True))
        # Room for `run_code` and one nested call.
        with pytest.raises(UsageLimitExceeded, match=re.escape('tool_calls_limit of 2 (tool_calls=3)')):
            await agent.run('go', usage_limits=UsageLimits(tool_calls_limit=2))

        assert run.calls_at_verdict == []
        assert run.calls == [1]

    @pytest.mark.parametrize('with_sequential_guard', [False, True], ids=['no-guard', 'sequential-guard'])
    @pytest.mark.parametrize('code_mode', STREAMED_TIERS)
    async def test_without_parallel_guard_runs_nested_calls_without_waiting(
        self, code_mode: Callable[[], CodeMode[None]], with_sequential_guard: bool
    ):
        run = GuardedRun()
        capabilities: list[AgentCapability[None]] = [code_mode()]
        if with_sequential_guard:
            capabilities.append(InputGuardrail[None](guard=lambda prompt: True))

        result = await run.agent(*capabilities).run('go')

        assert result.output == 'done'
        assert run.calls_at_verdict is not None and 1 in run.calls_at_verdict
        assert sorted(run.calls) == [1, 2]

    @pytest.mark.parametrize('code_mode', STREAMED_TIERS)
    async def test_stream_error_before_the_verdict_runs_no_nested_call(
        self, code_mode: Callable[[], CodeMode[None]], monkeypatch: pytest.MonkeyPatch
    ):
        run = GuardedRun()
        run.watch_verdict_wait(monkeypatch)

        async def undecided(prompt: str) -> GuardrailResult:
            return await asyncio.Future[GuardrailResult]()

        async def stream(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[DeltaToolCalls | str]:
            yield {0: DeltaToolCall(name='run_code', json_args=FIRST_CHUNK, tool_call_id='run_code_1')}
            await asyncio.wait_for(run.call_started.wait(), timeout=READINESS_WAIT_TIMEOUT)
            # The stream fails while a nested call waits, which cancels the undecided guard.
            raise RuntimeError('stream dropped')

        agent = Agent(
            FunctionModel(stream_function=stream),
            deps_type=type(None),
            capabilities=[code_mode(), InputGuardrail[None](guard=undecided, parallel=True)],
        )
        agent.tool_plain(run.ping)

        with pytest.raises(RuntimeError, match='stream dropped'):
            await agent.run('go')
        assert run.calls == []

    @pytest.mark.parametrize('code_mode', STREAMED_TIERS)
    async def test_sequential_guard_that_blocks_runs_no_code(self, code_mode: Callable[[], CodeMode[None]]):
        run = GuardedRun()

        result = await run.agent(
            code_mode(), InputGuardrail(guard=lambda prompt: GuardrailResult.block('blocked'))
        ).run('go')

        assert result.output == 'blocked'
        assert run.calls_at_verdict is None
        assert run.calls == []

    @pytest.mark.parametrize('blocks', [False, True], ids=['allow', 'block'])
    async def test_parallel_guard_deciding_after_a_retried_first_request(self, blocks: bool):
        run = GuardedRun()
        guard, retry_hooks = guard_deciding_after_a_retried_first_response(
            GuardrailResult.block('blocked') if blocks else GuardrailResult.allow()
        )

        def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
            # Request 1 is rejected by the hook; its retry (request 2) calls `run_code`.
            if len(messages) == 1:
                return ModelResponse(parts=[TextPart('first')])
            if len(messages) == 3:
                return ModelResponse(parts=[ToolCallPart('run_code', {'code': 'await ping(n=1)'})])
            return ModelResponse(parts=[TextPart('done')])

        agent = Agent(
            FunctionModel(respond),
            deps_type=type(None),
            capabilities=[CodeMode[None](), guard, retry_hooks],
        )
        agent.tool_plain(run.ping)

        result = await agent.run('go')

        assert (result.output, run.calls) == (('blocked', []) if blocks else ('done', [1]))

    @pytest.mark.parametrize('blocks', [False, True], ids=['allow', 'block'])
    async def test_launches_held_for_a_parallel_guard_across_a_retried_first_request(
        self, blocks: bool, monkeypatch: pytest.MonkeyPatch
    ):
        """A launch starts while the guard decides; `run_nested_call`'s own check holds its call until the verdict."""
        run = GuardedRun()
        run.watch_verdict_wait(monkeypatch)
        code_mode = CodeMode[None](speculate=['ping'])
        guard, retry_hooks = guard_deciding_after_a_retried_first_response(
            GuardrailResult.block('blocked') if blocks else GuardrailResult.allow()
        )

        async def stream(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[DeltaToolCalls | str]:
            # Request 1 launches both calls and is retried while they wait; request 2 repeats the snippet.
            if len(messages) not in (1, 3):
                yield 'done'
                return
            yield {0: DeltaToolCall(name='run_code', json_args=FIRST_CHUNK, tool_call_id=f'run_code_{len(messages)}')}
            if len(messages) == 1:
                await asyncio.wait_for(run.call_started.wait(), timeout=READINESS_WAIT_TIMEOUT)
                return
            yield {0: DeltaToolCall(json_args=LAST_CHUNK)}

        agent = Agent(
            FunctionModel(stream_function=stream),
            deps_type=type(None),
            capabilities=[code_mode, guard, retry_hooks],
        )
        agent.tool_plain(run.ping)

        if blocks:
            # A streamed run whose guard blocks after the whole response streamed raises the block.
            with pytest.raises(SkipModelRequest):
                await agent.run('go')
            assert run.calls == []
        else:
            result = await agent.run('go')
            assert result.output == 'done'
            assert sorted(run.calls) == [1, 2]
            assert (code_mode.speculation_stats.launched, code_mode.speculation_stats.adopted) == (2, 2)

    @pytest.mark.parametrize('blocks', [False, True], ids=['allow', 'block'])
    async def test_parallel_guard_under_durable_execution(self, blocks: bool):
        run = GuardedRun()

        async def guard(prompt: str) -> GuardrailResult:
            return GuardrailResult.block('blocked') if blocks else GuardrailResult.allow()

        def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
            if len(messages) == 1:
                return ModelResponse(parts=[ToolCallPart('run_code', {'code': 'await ping(n=1)'})])
            return ModelResponse(parts=[TextPart('done')])

        agent = Agent(
            FunctionModel(respond),
            name='guarded',
            deps_type=type(None),
            capabilities=[
                CodeMode[None](),
                InputGuardrail[None](guard=guard, parallel=True, id='guard'),
                RecordingDurability(),
            ],
        )
        agent.tool_plain(run.ping)

        result = await agent.run('go')

        assert (result.output, run.calls) == (('blocked', []) if blocks else ('done', [1]))

    @pytest.mark.parametrize('blocks', [False, True], ids=['allow', 'block'])
    async def test_eager_snippet_waits_for_a_parallel_guard_before_running(
        self, blocks: bool, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ):
        """Mount writes and `os_access` calls don't go through a tool, so eager execution waits before running any of it."""
        run = GuardedRun()
        waiting = asyncio.Event()
        watch_verdict_wait(monkeypatch, waiting)
        os_calls: list[OsFunction] = []

        def os_access(*, name: OsFunction, args: tuple[object, ...], kwargs: dict[str, object], **_: object) -> object:
            os_calls.append(name)
            return datetime(2026, 1, 15, 12, 0)

        code = (
            'from pathlib import Path\n'
            'import datetime\n'
            "Path('/work/out.txt').write_text('written')\n"
            'now = datetime.datetime.now()\n'
            'a = await ping(n=1)\n'
            'b = a\n'
            'b'
        )
        args = json.dumps({'code': code})
        # The first chunk closes every statement up to the `ping` call.
        cut = args.index('\\nb"') + len('\\nb')

        async def guard(prompt: str) -> GuardrailResult:
            await run.verdict_due.wait()
            return GuardrailResult.block('blocked') if blocks else GuardrailResult.allow()

        async def stream(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[DeltaToolCalls | str]:
            last = messages[-1]
            if isinstance(last, ModelRequest) and any(isinstance(part, ToolReturnPart) for part in last.parts):
                yield 'done'
                return
            yield {0: DeltaToolCall(name='run_code', json_args=args[:cut], tool_call_id='run_code_1')}
            await asyncio.wait_for(waiting.wait(), timeout=READINESS_WAIT_TIMEOUT)
            run.calls_at_verdict = list(run.calls)
            os_calls_at_verdict.extend(os_calls)
            run.verdict_due.set()
            # A blocking verdict abandons the stream here, before the last chunk.
            await asyncio.wait_for(run.first_call_ran.wait(), timeout=READINESS_WAIT_TIMEOUT)
            yield {0: DeltaToolCall(json_args=args[cut:])}

        os_calls_at_verdict: list[OsFunction] = []
        store = MemoryReplStore()
        agent = Agent(
            FunctionModel(stream_function=stream),
            deps_type=type(None),
            capabilities=[
                CodeMode[None](
                    eager=True,
                    mount=MountDir(virtual_path='/work', host_path=str(tmp_path), mode='read-write'),
                    os_access=os_access,
                    repl_store=store,
                ),
                InputGuardrail[None](guard=guard, parallel=True),
            ],
        )
        agent.tool_plain(run.ping)

        result = await agent.run('go', conversation_id='c1')

        assert (run.calls_at_verdict, os_calls_at_verdict) == ([], [])
        if blocks:
            assert result.output == 'blocked'
            assert (run.calls, os_calls, store.saves) == ([], [], [])
            assert list(tmp_path.iterdir()) == []
        else:
            assert result.output == 'done'
            assert (run.calls, os_calls, store.saves) == ([1], ['datetime.now'], [('c1', True)])
            assert (tmp_path / 'out.txt').read_text() == 'written'

    @pytest.mark.parametrize('blocks', [False, True], ids=['allow', 'block'])
    async def test_speculative_launch_waits_for_a_parallel_guard_before_running(
        self, blocks: bool, monkeypatch: pytest.MonkeyPatch
    ):
        run = GuardedRun()
        run.watch_verdict_wait(monkeypatch)
        code_mode = CodeMode[None](speculate=['ping'])

        async def guard(prompt: str) -> GuardrailResult:
            await run.verdict_due.wait()
            return GuardrailResult.block('blocked') if blocks else GuardrailResult.allow()

        result = await run.agent(code_mode, InputGuardrail(guard=guard, parallel=True)).run('go')

        assert run.calls_at_verdict == []
        assert code_mode.speculation_stats.launched == 2
        if blocks:
            assert (result.output, run.calls, code_mode.speculation_stats.adopted) == ('blocked', [], 0)
        else:
            assert (result.output, sorted(run.calls), code_mode.speculation_stats.adopted) == ('done', [1, 2], 2)

    @pytest.mark.parametrize(
        ('code', 'refusal'),
        [
            pytest.param('await ping(n=1)', "Tool 'ping' did not run", id='tool'),
            pytest.param('import hosted\nhosted.ping(1)', "'hosted.ping' did not run", id='module'),
            pytest.param("submit(answer='x')", "Output 'submit' was not submitted", id='output'),
        ],
    )
    async def test_snippet_run_during_the_stream_waits_per_call(
        self, code: str, refusal: str, monkeypatch: pytest.MonkeyPatch
    ):
        """Each tool, module and output call still waits for the verdict on its own.

        Eager and speculative execution wait before running anything, so this runs a snippet through the
        toolset directly while the model streams, to reach the check each call makes.
        """
        waiting = asyncio.Event()
        watch_verdict_wait(monkeypatch, waiting)
        snippet_done = asyncio.Event()
        snippet: list[asyncio.Task[ModelRetry]] = []

        # The blocked prompt must never reach these.
        async def ping(n: int) -> int:  # pragma: no cover
            raise AssertionError('ran')

        def hosted_ping(n: int) -> int:  # pragma: no cover
            raise AssertionError('ran')

        def submit(answer: str) -> str:  # pragma: no cover
            raise AssertionError('ran')

        hooks = Hooks[None]()

        @hooks.on.model_request
        async def finish_snippet_first(
            ctx: RunContext[None], *, request_context: ModelRequestContext, handler: WrapModelRequestHandler
        ) -> ModelResponse:
            # The block ends the run, which closes the REPL: keep the request open until the snippet has finished.
            try:
                return await handler(request_context)
            finally:
                await asyncio.wait(snippet)

        @hooks.on.event
        async def run_snippet(ctx: RunContext[None], event: AgentStreamEvent) -> AgentStreamEvent:
            toolset = CodeModeToolset[None].from_run_context(ctx)
            if not snippet and toolset is not None:
                tools = await toolset.get_tools(ctx)

                async def run() -> ModelRetry:
                    try:
                        with pytest.raises(ModelRetry) as exc_info:
                            await toolset.call_tool('run_code', {'code': code}, ctx, tools['run_code'])
                        return exc_info.value
                    finally:
                        snippet_done.set()

                snippet.append(asyncio.create_task(run()))
            return event

        async def guard(prompt: str) -> GuardrailResult:
            await waiting.wait()
            return GuardrailResult.block('blocked')

        async def stream(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[str]:
            yield 'thinking'
            # A blocking verdict abandons the stream here.
            await asyncio.wait_for(snippet_done.wait(), timeout=READINESS_WAIT_TIMEOUT)
            yield ' done'  # pragma: no cover

        hosted = ExternalModule({'ping': hosted_ping}, stubs='def ping(n: int) -> int: ...')
        agent = Agent(
            FunctionModel(stream_function=stream),
            deps_type=type(None),
            output_type=[ToolOutput(submit, name='submit'), str],
            capabilities=[
                # First, so its request hook waits outside the guard's.
                hooks,
                CodeMode[None](allow_final_output=True, external_modules={'hosted': hosted}),
                InputGuardrail[None](guard=guard, parallel=True),
            ],
        )
        agent.tool_plain(ping)

        result = await agent.run('go')

        assert result.output == 'blocked'
        assert snippet[0].done()
        retry = snippet[0].result()
        assert f'{refusal}: an input guardrail did not allow the prompt.' in str(retry)
