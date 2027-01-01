"""Run state should be released by reference counting once the application drops it.

In-process models isolate object lifetime; provider recordings add no ownership coverage.
"""

from __future__ import annotations

import asyncio
import datetime
import gc
import traceback
import weakref
from collections.abc import AsyncIterator, Callable, Generator, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, replace
from functools import partial
from types import AsyncGeneratorType
from typing import Any, Literal, Never

import anyio
import pytest

from pydantic_ai import Agent, DeferredToolRequests, DeferredToolResults, EndStrategy, RunContext, _utils
from pydantic_ai._utils import ScopedTask
from pydantic_ai.capabilities import WrapModelRequestHandler, WrapRunHandler
from pydantic_ai.capabilities.abstract import AbstractCapability, AgentNode, NodeResult, WrapNodeRunHandler
from pydantic_ai.exceptions import AgentRunError
from pydantic_ai.messages import (
    ModelMessage,
    ModelRequest,
    ModelResponse,
    TextPart,
    ToolCallPart,
    ToolReturnPart,
    UserPromptPart,
)
from pydantic_ai.models import ModelRequestContext
from pydantic_ai.models.function import AgentInfo, DeltaToolCall, DeltaToolCalls, FunctionModel
from pydantic_ai.models.test import TestModel
from pydantic_ai.run import AgentRun, AgentRunResult
from pydantic_ai.tool_manager import ToolManager
from pydantic_ai.tools import ToolDefinition
from pydantic_ai.usage import RequestUsage
from tests._timeouts import READINESS_WAIT_TIMEOUT

from ._inline_snapshot import snapshot
from .conftest import IsNow, IsStr


@dataclass
class Deps:
    pass


@pytest.fixture
def no_gc() -> Generator[None]:
    gc.disable()
    try:
        yield
    finally:
        gc.enable()


async def three_steps(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
    if sum(isinstance(message, ModelResponse) for message in messages) < 3:
        return ModelResponse(parts=[ToolCallPart('lookup', {})])
    return ModelResponse(parts=[TextPart('done')])


@pytest.mark.usefixtures('no_gc')
@pytest.mark.parametrize('complete', [False, True])
async def test_stream_releases_tool_context_cycles(complete: bool) -> None:
    managers: list[ToolManager[Deps]] = []

    async def three_streamed_steps(
        messages: list[ModelMessage], info: AgentInfo
    ) -> AsyncIterator[DeltaToolCalls | str]:
        if sum(isinstance(message, ModelResponse) for message in messages) < 3:
            yield {0: DeltaToolCall(name='lookup', json_args='{}')}
        else:
            yield 'done'

    agent = Agent(FunctionModel(stream_function=three_streamed_steps), deps_type=Deps)

    @agent.tool
    async def lookup(ctx: RunContext[Deps]) -> str:
        assert ctx.tool_manager is not None
        managers.append(ctx.tool_manager)
        return 'result'

    deps = Deps()
    ref = weakref.ref(deps)
    # Before Python 3.13, name inference snapshots the caller's locals and retains `deps` there.
    async with agent.run_stream('hello', deps=deps, infer_name=False) as result:
        if complete:
            assert await result.get_output() == 'done'
    assert managers
    assert all(manager.ctx is not None and manager.ctx.tool_manager is None for manager in managers)
    managers.clear()
    del deps, result
    if complete:
        assert ref() is None


@pytest.mark.usefixtures('no_gc')
async def test_stream_name_inference_releases_dependencies() -> None:
    async def stream_text(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[str]:
        yield 'done'

    # The agent is passed in a dict so the caller's frame never names it and every call infers again.
    # Streaming from a nested frame keeps the pre-3.13 snapshot of the caller's locals out of this one.
    async def stream_output(agents: dict[str, Agent[Deps, str]], deps: Deps) -> str:
        async with agents['agent'].run_stream('hello', deps=deps) as result:
            return await result.get_output()

    agent = Agent(FunctionModel(stream_function=stream_text), deps_type=Deps)
    deps = Deps()
    ref = weakref.ref(deps)
    assert await stream_output({'agent': agent}, deps) == 'done'
    assert agent.name is None
    del deps
    assert ref() is None


@pytest.mark.usefixtures('no_gc')
async def test_completed_run_releases_dependencies() -> None:
    agent = Agent(FunctionModel(three_steps), deps_type=Deps)

    @agent.tool
    async def lookup(ctx: RunContext[Deps]) -> str:
        return 'result'

    deps = Deps()
    ref = weakref.ref(deps)
    # Before Python 3.13, name inference snapshots the caller's locals and retains `deps` there.
    result = await agent.run('hello', deps=deps, infer_name=False)
    assert result.output == 'done'
    del deps, result
    assert ref() is None


@pytest.mark.usefixtures('no_gc')
async def test_deferred_resume_releases_dependencies() -> None:
    agent = Agent(TestModel(custom_output_text='done'), deps_type=Deps, output_type=[str, DeferredToolRequests])

    @agent.tool(requires_approval=True)
    async def lookup(ctx: RunContext[Deps]) -> str:
        return 'result'

    deps = Deps()
    ref = weakref.ref(deps)
    deferred = await agent.run('hello', deps=deps, infer_name=False)
    assert isinstance(deferred.output, DeferredToolRequests)
    resumed = await agent.run(
        deps=deps,
        infer_name=False,
        message_history=deferred.all_messages(),
        deferred_tool_results=DeferredToolResults(approvals={deferred.output.approvals[0].tool_call_id: True}),
    )
    assert resumed.output == 'done'
    del deps, deferred, resumed
    assert ref() is None


@pytest.mark.usefixtures('no_gc')
async def test_retained_run_keeps_result_and_messages() -> None:
    agent = Agent(FunctionModel(three_steps), deps_type=Deps)

    @agent.tool
    async def lookup(ctx: RunContext[Deps]) -> str:
        return 'result'

    deps = Deps()
    ref = weakref.ref(deps)
    async with agent.iter('hello', deps=deps, infer_name=False) as run:
        async for _ in run:
            pass
    del deps
    assert ref() is not None
    assert run.result is not None
    assert run.result.output == 'done'
    assert run.result.all_messages() == run.all_messages()
    assert run.all_messages() == snapshot(
        [
            ModelRequest(
                parts=[UserPromptPart(content='hello', timestamp=IsNow(tz=datetime.UTC))],
                timestamp=IsNow(tz=datetime.UTC),
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
            ModelResponse(
                parts=[ToolCallPart(tool_name='lookup', args={}, tool_call_id=IsStr())],
                usage=RequestUsage(input_tokens=51, output_tokens=2),
                model_name='function:three_steps:',
                model_id='function:function:three_steps:',
                timestamp=IsNow(tz=datetime.UTC),
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
            ModelRequest(
                parts=[
                    ToolReturnPart(
                        tool_name='lookup', content='result', timestamp=IsNow(tz=datetime.UTC), tool_call_id=IsStr()
                    )
                ],
                timestamp=IsNow(tz=datetime.UTC),
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
            ModelResponse(
                parts=[ToolCallPart(tool_name='lookup', args={}, tool_call_id=IsStr())],
                usage=RequestUsage(input_tokens=52, output_tokens=4),
                model_name='function:three_steps:',
                model_id='function:function:three_steps:',
                timestamp=IsNow(tz=datetime.UTC),
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
            ModelRequest(
                parts=[
                    ToolReturnPart(
                        tool_name='lookup', content='result', timestamp=IsNow(tz=datetime.UTC), tool_call_id=IsStr()
                    )
                ],
                timestamp=IsNow(tz=datetime.UTC),
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
            ModelResponse(
                parts=[ToolCallPart(tool_name='lookup', args={}, tool_call_id=IsStr())],
                usage=RequestUsage(input_tokens=53, output_tokens=6),
                model_name='function:three_steps:',
                model_id='function:function:three_steps:',
                timestamp=IsNow(tz=datetime.UTC),
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
            ModelRequest(
                parts=[
                    ToolReturnPart(
                        tool_name='lookup', content='result', timestamp=IsNow(tz=datetime.UTC), tool_call_id=IsStr()
                    )
                ],
                timestamp=IsNow(tz=datetime.UTC),
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
            ModelResponse(
                parts=[TextPart(content='done')],
                usage=RequestUsage(input_tokens=54, output_tokens=7),
                model_name='function:three_steps:',
                model_id='function:function:three_steps:',
                timestamp=IsNow(tz=datetime.UTC),
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
        ]
    )
    del run
    assert ref() is None


@pytest.mark.usefixtures('no_gc')
async def test_retained_contexts_keep_tools() -> None:
    contexts: list[tuple[RunContext[Deps], dict[str, ToolDefinition]]] = []
    agent = Agent(FunctionModel(three_steps), deps_type=Deps)

    @agent.instructions
    async def instructions(ctx: RunContext[Deps]) -> str:
        contexts.append((ctx, ctx.tools))
        return 'Use lookup'

    async def prepare(ctx: RunContext[Deps], tool: ToolDefinition) -> ToolDefinition:
        contexts.append((ctx, ctx.tools))
        return tool

    @agent.tool(prepare=prepare)
    async def lookup(ctx: RunContext[Deps]) -> str:
        contexts.append((ctx, ctx.tools))
        return 'result'

    deps = Deps()
    ref = weakref.ref(deps)
    result = await agent.run('hello', deps=deps, infer_name=False)
    del deps, result
    assert ref() is not None
    assert contexts
    assert all(ctx.tools == tools for ctx, tools in contexts)
    assert any('lookup' in tools for _, tools in contexts)
    assert all(ctx.deps is ref() for ctx, _ in contexts)
    contexts.clear()
    assert ref() is None


@pytest.mark.usefixtures('no_gc')
@pytest.mark.parametrize('exit_kind', ['break', 'error', 'cancel'])
async def test_interrupted_iteration_releases_dependencies(exit_kind: Literal['break', 'error', 'cancel']) -> None:
    contexts: list[RunContext[Deps]] = []
    agent = Agent(FunctionModel(three_steps), deps_type=Deps)

    @agent.tool
    async def lookup(ctx: RunContext[Deps]) -> str:
        contexts.append(ctx)
        return 'result'

    deps = Deps()
    ref = weakref.ref(deps)
    run = None
    try:
        async with agent.iter('hello', deps=deps, infer_name=False) as run:
            while not contexts:
                await anext(run)
            if exit_kind == 'error':
                raise ValueError('consumer failed')
            if exit_kind == 'cancel':
                run.cancel()
                try:
                    await anext(run)
                except asyncio.CancelledError:
                    pass
    except ValueError:
        pass
    assert run is not None
    assert run.result is None
    assert contexts[0].tools.keys() == {'lookup'}
    if exit_kind == 'error':
        assert run._graph_run._iterator_instance is None  # pyright: ignore[reportPrivateUsage]
        iterator = run._graph_run._iterator  # pyright: ignore[reportPrivateUsage]
        assert isinstance(iterator, AsyncGeneratorType)
        assert iterator.ag_frame is None
        manager = run.ctx.deps.tool_manager
        assert manager.ctx is not None
        assert manager.ctx.tool_manager is None
        del manager
    contexts.clear()
    del deps, run
    assert ref() is None


class RunDeadline(AbstractCapability[Deps]):
    """A `wrap_run` whose frame refers to the task running it, through the `asyncio.timeout()` it holds."""

    async def wrap_run(self, ctx: RunContext[Deps], *, handler: WrapRunHandler) -> AgentRunResult[Any]:
        deadline = asyncio.timeout(READINESS_WAIT_TIMEOUT)
        async with deadline:
            return await handler()


@pytest.mark.usefixtures('no_gc')
@pytest.mark.parametrize('exit_kind', ['break', 'cancel'])
async def test_interrupted_iteration_releases_dependencies_of_wrap_run_holding_its_task(
    exit_kind: Literal['break', 'cancel'],
) -> None:
    agent = Agent(TestModel(), deps_type=Deps, capabilities=[RunDeadline()])
    deps = Deps()
    ref = weakref.ref(deps)
    async with agent.iter('hello', deps=deps, infer_name=False) as run:
        await anext(run)
        if exit_kind == 'cancel':
            run.cancel()
            with pytest.raises(asyncio.CancelledError):
                await anext(run)
    del deps, run
    assert ref() is None


class FrameMarker:
    """Held only by a hook's frame, so a weak reference to it shows whether the frame was released."""


class WrapRunPendingCleanup(AbstractCapability[Deps]):
    """`RunDeadline` with cleanup after `handler()` that waits until it's cancelled."""

    def __init__(self) -> None:
        self.cleanup_started = anyio.Event()
        self.frame: weakref.ref[FrameMarker] | None = None

    async def wrap_run(self, ctx: RunContext[Deps], *, handler: WrapRunHandler) -> AgentRunResult[Any]:
        marker = FrameMarker()
        self.frame = weakref.ref(marker)
        deadline = asyncio.timeout(READINESS_WAIT_TIMEOUT)
        async with deadline:
            try:
                return await handler()
            finally:
                self.cleanup_started.set()
                await anyio.Event().wait()


class WrapModelRequestPendingCleanup(AbstractCapability[Deps]):
    """`WrapRunPendingCleanup` for `wrap_model_request`."""

    def __init__(self) -> None:
        self.cleanup_started = anyio.Event()
        self.frame: weakref.ref[FrameMarker] | None = None

    async def wrap_model_request(
        self, ctx: RunContext[Deps], *, request_context: ModelRequestContext, handler: WrapModelRequestHandler
    ) -> ModelResponse:
        marker = FrameMarker()
        self.frame = weakref.ref(marker)
        deadline = asyncio.timeout(READINESS_WAIT_TIMEOUT)
        async with deadline:
            try:
                return await handler(request_context)
            finally:
                self.cleanup_started.set()
                await anyio.Event().wait()


@pytest.mark.usefixtures('no_gc')
@pytest.mark.parametrize('cancel_until_done', [False, True])
@pytest.mark.parametrize('exit_kind', ['run', 'iter_break', 'run_stream'])
async def test_native_cancel_during_teardown_releases_hook_frame_holding_its_task(
    exit_kind: Literal['run', 'iter_break', 'run_stream'], cancel_until_done: bool
) -> None:
    # The cancellation propagates through the stdlib `AsyncExitStack.__aexit__`, whose frame cycles with it and keeps
    # `deps` alive until garbage collection on its own, so this checks that the hook's frame was released.
    capability = WrapModelRequestPendingCleanup() if exit_kind == 'run_stream' else WrapRunPendingCleanup()
    agent = Agent(TestModel(), deps_type=Deps, capabilities=[capability])

    async def drive() -> None:
        if exit_kind == 'run':
            await agent.run('hello', deps=Deps(), infer_name=False)
        elif exit_kind == 'iter_break':
            async with agent.iter('hello', deps=Deps(), infer_name=False) as run:
                await anext(run)
        else:
            async with agent.run_stream('hello', deps=Deps(), infer_name=False) as result:
                await result.get_output()

    task = asyncio.create_task(drive())
    await asyncio.wait_for(capability.cleanup_started.wait(), timeout=READINESS_WAIT_TIMEOUT)
    task.cancel()
    if cancel_until_done:
        # A supervisor that cancels until the task is done lands more cancels while the teardown waits for the hook's
        # task, including after that task has finished.
        async with asyncio.timeout(READINESS_WAIT_TIMEOUT):
            while not task.done():
                await asyncio.sleep(0)
                task.cancel()
    await asyncio.wait((task,), timeout=READINESS_WAIT_TIMEOUT)
    with pytest.raises(asyncio.CancelledError):
        task.result()
    del task
    assert capability.frame is not None
    assert capability.frame() is None


@pytest.mark.usefixtures('no_gc')
@pytest.mark.parametrize(
    ('method', 'cancellation', 'body_returns'),
    [
        ('wait', 'native', False),
        ('wait', 'anyio', False),
        ('result', 'native', False),
        ('result', 'anyio', False),
        ('result', 'native', True),
    ],
)
async def test_scoped_task_is_released_without_gc_after_its_awaiter_is_cancelled(
    method: Literal['wait', 'result'], cancellation: Literal['native', 'anyio'], body_returns: bool
) -> None:
    # Not through an agent run: there the cancellation already cycles with the stdlib `AsyncExitStack.__aexit__` frame,
    # which hides this one. `wait()` and `result()` delete their `cancellation` local before they raise or return; a
    # local left in that frame would cycle with the cancellation's traceback and keep the `ScopedTask` alive until GC.
    # The `body_returns` case fails without that `del` only on CPython versions whose traceback links the frame of
    # `wait_passing_on_cancellation()` back to `result()`'s, such as 3.12.15 and 3.13.3.
    refs: list[weakref.ref[ScopedTask[int]]] = []
    cancel_awaiter: Callable[[], object] | None = None

    async def body() -> int:
        assert cancel_awaiter is not None
        cancel_awaiter()
        try:
            await anyio.sleep_forever()
        except asyncio.CancelledError:
            if not body_returns:
                raise
        return 42

    async def await_scoped_task() -> int | None:
        scoped = ScopedTask(body())
        refs.append(weakref.ref(scoped))
        if method == 'wait':
            await scoped.wait()
        else:
            return await scoped.result()

    async with asyncio.timeout(READINESS_WAIT_TIMEOUT):
        if cancellation == 'native':
            awaiter = asyncio.create_task(await_scoped_task())
            cancel_awaiter = awaiter.cancel
            await asyncio.wait((awaiter,))
            if body_returns:
                assert awaiter.result() == 42
            else:
                with pytest.raises(asyncio.CancelledError):
                    awaiter.result()
            del awaiter
        else:
            with anyio.CancelScope() as scope:
                cancel_awaiter = scope.cancel
                await await_scoped_task()
            assert scope.cancelled_caught
    assert refs[0]() is None


@pytest.mark.usefixtures('no_gc')
async def test_outer_cancellation_releases_run_references() -> None:
    tool_started = anyio.Event()
    contexts: list[RunContext[Deps]] = []
    agent = Agent(FunctionModel(three_steps), deps_type=Deps)

    @agent.tool
    async def lookup(ctx: RunContext[Deps]) -> None:
        contexts.append(ctx)
        tool_started.set()
        await anyio.sleep_forever()

    async def cancel_when_tool_started(scope: anyio.CancelScope) -> None:
        await tool_started.wait()
        scope.cancel()

    run = None
    with anyio.fail_after(READINESS_WAIT_TIMEOUT), anyio.CancelScope() as scope:
        async with anyio.create_task_group() as tasks:
            tasks.start_soon(cancel_when_tool_started, scope)
            async with agent.iter('hello', deps=Deps(), infer_name=False) as run:
                async for _ in run:
                    pass

    assert scope.cancelled_caught
    assert run is not None
    assert run.result is None
    assert contexts[0].tools.keys() == {'lookup'}
    assert run._graph_run._iterator_instance is None  # pyright: ignore[reportPrivateUsage]
    iterator = run._graph_run._iterator  # pyright: ignore[reportPrivateUsage]
    assert isinstance(iterator, AsyncGeneratorType)
    assert iterator.ag_frame is None
    manager = run.ctx.deps.tool_manager
    assert manager.ctx is not None
    assert manager.ctx.tool_manager is None


def raise_failure(message: str, explicit_cause: bool) -> Never:
    try:
        raise ValueError('original cause')
    except ValueError as exc:
        if explicit_cause:
            raise RuntimeError(message) from exc
        raise RuntimeError(message)


class FailureNodeHook(AbstractCapability[Deps]):
    def __init__(self, *, replacement: bool = False) -> None:
        super().__init__()
        self.replacement = replacement

    async def before_node_run(self, ctx: RunContext[Deps], *, node: AgentNode[Deps]) -> AgentNode[Deps]:
        if self.replacement and Agent.is_call_tools_node(node):
            return replace(node)
        return node

    async def wrap_node_run(
        self, ctx: RunContext[Deps], *, node: AgentNode[Deps], handler: WrapNodeRunHandler[Deps]
    ) -> NodeResult[Deps]:
        return await handler(node)


class ModelErrorHook(AbstractCapability[Deps]):
    """Re-raise the model request error without keeping it, so only library frames can retain it."""

    async def on_model_request_error(
        self, ctx: RunContext[Deps], *, request_context: ModelRequestContext, error: Exception
    ) -> ModelResponse:
        try:
            raise error
        finally:
            del error


class NodeErrorHook(AbstractCapability[Deps]):
    """Fail the tool node in `wrap_node_run`, then re-raise from `on_node_run_error` without keeping the error."""

    async def wrap_node_run(
        self, ctx: RunContext[Deps], *, node: AgentNode[Deps], handler: WrapNodeRunHandler[Deps]
    ) -> NodeResult[Deps]:
        if Agent.is_call_tools_node(node):
            raise RuntimeError('node failed')
        return await handler(node)

    async def on_node_run_error(
        self, ctx: RunContext[Deps], *, node: AgentNode[Deps], error: Exception
    ) -> NodeResult[Deps]:
        try:
            raise error
        finally:
            del error


def failure_agent(
    explicit_cause: bool,
    capabilities: Sequence[AbstractCapability[Deps]],
    *,
    model_failure: bool = False,
    async_model: bool = False,
    async_tool: bool = False,
    end_strategy: EndStrategy = 'graceful',
) -> Agent[Deps, str]:
    def model(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        if model_failure:
            raise_failure('model failed', explicit_cause)
        return ModelResponse(parts=[ToolCallPart('lookup', {})])

    async def model_async(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        return model(messages, info)

    agent = Agent(
        FunctionModel(model_async if async_model else model),
        deps_type=Deps,
        capabilities=capabilities,
        end_strategy=end_strategy,
    )

    def lookup(ctx: RunContext[Deps]) -> str:
        raise_failure('tool failed', explicit_cause)

    async def async_lookup(ctx: RunContext[Deps]) -> str:
        return lookup(ctx)

    agent.tool(name='lookup')(async_lookup if async_tool else lookup)
    return agent


@dataclass(frozen=True)
class FailedRunCase:
    id: str
    agent_factory: Callable[[bool, Sequence[AbstractCapability[Deps]]], Agent[Deps, str]]
    origin: Literal['lookup', 'model', 'execute']
    drive: Literal['iter', 'run']
    hook: Callable[[], AbstractCapability[Deps]] | None = None
    drain_worker: bool = True
    consumer_error: bool = False


FAILED_RUN_CASES: list[FailedRunCase] = [
    FailedRunCase(id='sync_tool-iter-none', agent_factory=failure_agent, origin='lookup', drive='iter'),
    FailedRunCase(id='sync_tool-run-none', agent_factory=failure_agent, origin='lookup', drive='run'),
    FailedRunCase(
        id='async_tool-iter-none', agent_factory=partial(failure_agent, async_tool=True), origin='lookup', drive='iter'
    ),
    FailedRunCase(
        id='async_tool-run-none', agent_factory=partial(failure_agent, async_tool=True), origin='lookup', drive='run'
    ),
    FailedRunCase(
        id='async_tool-run-early',
        agent_factory=partial(failure_agent, async_tool=True, end_strategy='early'),
        origin='lookup',
        drive='run',
    ),
    FailedRunCase(
        id='sync_tool-run-exhaustive',
        agent_factory=partial(failure_agent, end_strategy='exhaustive'),
        origin='lookup',
        drive='run',
    ),
    FailedRunCase(
        id='async_tool-run-exhaustive',
        agent_factory=partial(failure_agent, async_tool=True, end_strategy='exhaustive'),
        origin='lookup',
        drive='run',
    ),
    FailedRunCase(
        id='async_tool-iter-passthrough',
        agent_factory=partial(failure_agent, async_tool=True),
        origin='lookup',
        drive='iter',
        hook=FailureNodeHook,
    ),
    FailedRunCase(
        id='async_tool-run-passthrough',
        agent_factory=partial(failure_agent, async_tool=True),
        origin='lookup',
        drive='run',
        hook=FailureNodeHook,
    ),
    FailedRunCase(
        id='async_tool-iter-replacement',
        agent_factory=partial(failure_agent, async_tool=True),
        origin='lookup',
        drive='iter',
        hook=partial(FailureNodeHook, replacement=True),
    ),
    FailedRunCase(
        id='async_tool-run-replacement',
        agent_factory=partial(failure_agent, async_tool=True),
        origin='lookup',
        drive='run',
        hook=partial(FailureNodeHook, replacement=True),
    ),
    FailedRunCase(
        id='sync_model-iter-none',
        agent_factory=partial(failure_agent, model_failure=True),
        origin='model',
        drive='iter',
    ),
    FailedRunCase(
        id='sync_model-run-none', agent_factory=partial(failure_agent, model_failure=True), origin='model', drive='run'
    ),
    FailedRunCase(
        id='async_model-iter-none',
        agent_factory=partial(failure_agent, model_failure=True, async_model=True),
        origin='model',
        drive='iter',
        drain_worker=False,
    ),
    FailedRunCase(
        id='async_model-run-none',
        agent_factory=partial(failure_agent, model_failure=True, async_model=True),
        origin='model',
        drive='run',
        drain_worker=False,
    ),
    FailedRunCase(
        id='sync_model-iter-error_hook',
        agent_factory=partial(failure_agent, model_failure=True),
        origin='model',
        drive='iter',
        hook=ModelErrorHook,
    ),
    FailedRunCase(
        id='sync_model-run-error_hook',
        agent_factory=partial(failure_agent, model_failure=True),
        origin='model',
        drive='run',
        hook=ModelErrorHook,
    ),
    FailedRunCase(
        id='consumer-iter-none', agent_factory=failure_agent, origin='execute', drive='iter', consumer_error=True
    ),
]


@pytest.mark.usefixtures('no_gc')
@pytest.mark.parametrize('explicit_cause', [False, True])
@pytest.mark.parametrize('case', [pytest.param(case, id=case.id) for case in FAILED_RUN_CASES])
async def test_failed_run_releases_dependencies(case: FailedRunCase, explicit_cause: bool) -> None:
    agent = case.agent_factory(explicit_cause, [] if case.hook is None else [case.hook()])
    errors: list[BaseException] = []
    runs: list[AgentRun[Deps, str]] = []

    async def execute() -> weakref.ReferenceType[Deps]:
        deps = Deps()
        ref = weakref.ref(deps)
        run = node = None
        try:
            if case.drive == 'run':
                await agent.run('hi', deps=deps, infer_name=False)
            else:
                async with agent.iter('hi', deps=deps, infer_name=False) as run:
                    runs.append(run)
                    async for node in run:
                        if case.consumer_error and Agent.is_call_tools_node(node):
                            raise_failure('consumer failed', explicit_cause)
        except RuntimeError as exc:
            errors.append(exc)
        del deps, run, node
        return ref

    ref = await execute()
    assert ref() is not None
    assert len(errors) == 1
    error = errors[0]
    if case.consumer_error:
        assert str(error) == 'consumer failed'
    # Keep only a boolean so the no-GC check below has no extra exception owner.
    original_context = isinstance(error.__context__, ValueError) and str(error.__context__) == 'original cause'
    assert original_context
    if explicit_cause:
        assert error.__cause__ is error.__context__
    else:
        assert error.__cause__ is None
    assert error.__traceback__ is not None
    names = [frame.name for frame in traceback.extract_tb(error.__traceback__)]
    assert case.origin in names
    if case.origin == 'lookup':
        tb = error.__traceback__
        while tb.tb_frame.f_code.co_name != 'lookup':
            assert tb.tb_next is not None
            tb = tb.tb_next
        # A debugger can still inspect the user tool's context and dependency.
        assert tb.tb_frame.f_locals['ctx'].deps is ref()
        del tb
    if runs:
        assert runs[0].ctx.deps.user_deps is ref()
        assert runs[0].result is None
        assert runs[0].all_messages()
    del error
    errors.clear()
    if runs:
        assert ref() is not None
    runs.clear()
    if case.drain_worker:
        # AnyIO can deliver a result before its worker drops the copied run context.
        # Reusing the worker guarantees its preceding work item has been released.
        await anyio.to_thread.run_sync(lambda: None)
    assert ref() is None


@pytest.mark.usefixtures('no_gc')
@pytest.mark.parametrize('stream_first', [False, True])
async def test_failed_tool_node_replays_during_manual_iteration(stream_first: bool) -> None:
    def model(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        return ModelResponse(parts=[ToolCallPart('lookup', {})])

    agent = Agent(FunctionModel(model), deps_type=Deps)
    tool_calls = 0

    @agent.tool
    async def lookup(ctx: RunContext[Deps]) -> str:
        nonlocal tool_calls
        tool_calls += 1
        raise_failure('tool failed', explicit_cause=True)

    async def execute() -> weakref.ReferenceType[Deps]:
        deps = Deps()
        ref = weakref.ref(deps)
        node = None
        async with agent.iter('hi', deps=deps, infer_name=False) as run:
            node = run.next_node
            assert Agent.is_user_prompt_node(node)
            node = await run.next(node)
            assert Agent.is_model_request_node(node)
            node = await run.next(node)
            assert Agent.is_call_tools_node(node)
            original_error: RuntimeError | None = None
            if stream_first:
                stream = None
                with pytest.raises(RuntimeError, match=r'^tool failed$') as streamed:
                    async with node.stream(run.ctx) as stream:
                        async for _ in stream:
                            pass
                original_error = streamed.value
                del streamed, stream
            for _ in range(2):
                with pytest.raises(RuntimeError, match=r'^tool failed$') as raised:
                    await run.next(node)
                if original_error is None:
                    original_error = raised.value
                assert raised.value is original_error
                assert raised.value.__cause__ is raised.value.__context__
                assert str(raised.value.__cause__) == 'original cause'
                assert run.all_messages()
                assert run.result is None
                del raised
            assert tool_calls == 1
            del original_error
        del deps, run, node
        return ref

    ref = await execute()
    await anyio.to_thread.run_sync(lambda: None)
    assert tool_calls == 1
    assert ref() is None


async def test_failed_tool_node_replays_during_run_error_recovery() -> None:
    original_error = RuntimeError('tool failed')
    run: AgentRun[Deps, str] | None = None
    failed_node: AgentNode[Deps] | None = None

    class Recover(AbstractCapability[Deps]):
        async def on_run_error(self, ctx: RunContext[Deps], *, error: BaseException) -> AgentRunResult[str]:
            assert error is original_error
            assert run is not None
            assert failed_node is not None
            assert ctx.deps is deps
            with pytest.raises(RuntimeError, match=r'^tool failed$') as replayed:
                await run.next(failed_node)
            assert replayed.value is original_error
            assert run.result is None
            assert run.all_messages()
            return AgentRunResult(output='recovered')

    def model(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        return ModelResponse(parts=[ToolCallPart('lookup', {})])

    agent = Agent(FunctionModel(model), deps_type=Deps, capabilities=[Recover()])
    tool_calls = 0

    @agent.tool
    async def lookup(ctx: RunContext[Deps]) -> str:
        nonlocal tool_calls
        tool_calls += 1
        raise original_error

    deps = Deps()
    async with agent.iter('hi', deps=deps, infer_name=False) as active_run:
        run = active_run
        node = active_run.next_node
        assert Agent.is_user_prompt_node(node)
        node = await active_run.next(node)
        assert Agent.is_model_request_node(node)
        node = await active_run.next(node)
        assert Agent.is_call_tools_node(node)
        failed_node = node
        await active_run.next(node)

    assert active_run.result is not None
    assert active_run.result.output == 'recovered'
    assert active_run.all_messages()
    assert tool_calls == 1


@pytest.mark.usefixtures('no_gc')
@pytest.mark.parametrize('cancellation', ['native', 'anyio'])
@pytest.mark.parametrize('during', ['model', 'tool'])
async def test_cancelled_run_releases_dependencies(
    cancellation: Literal['native', 'anyio'], during: Literal['model', 'tool']
) -> None:
    started = anyio.Event()
    errors: list[BaseException] = []

    async def model(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        if during == 'model':
            started.set()
            await anyio.Event().wait()
        return ModelResponse(parts=[ToolCallPart('lookup', {})])

    agent = Agent(FunctionModel(model), deps_type=Deps)

    @agent.tool
    async def lookup(ctx: RunContext[Deps]) -> None:
        started.set()
        await anyio.Event().wait()

    async def execute() -> weakref.ReferenceType[Deps]:
        deps = Deps()
        ref = weakref.ref(deps)
        run = node = None
        try:
            async with agent.iter('hi', deps=deps, infer_name=False) as run:
                async for node in run:
                    pass
        except asyncio.CancelledError as exc:
            errors.append(exc)
        del deps, run, node
        return ref

    async def cancel(task: asyncio.Task[weakref.ReferenceType[Deps]], scope: anyio.CancelScope) -> None:
        await started.wait()
        if cancellation == 'native':
            task.cancel('external cancellation')
        else:
            scope.cancel()

    ref = None
    task = None
    with anyio.fail_after(READINESS_WAIT_TIMEOUT), anyio.CancelScope() as scope:
        task = asyncio.create_task(execute())
        async with anyio.create_task_group() as tasks:
            tasks.start_soon(cancel, task, scope)
            ref = await task
    assert ref is not None
    assert task is not None
    assert ref() is not None
    assert len(errors) == 1
    assert isinstance(errors[0], asyncio.CancelledError)
    errors.clear()
    del task
    assert ref() is None


@pytest.mark.usefixtures('no_gc')
async def test_custom_executor_sync_tool_error_releases_dependencies() -> None:
    async def model(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        return ModelResponse(parts=[ToolCallPart('fail', {})])

    agent = Agent(FunctionModel(model), deps_type=Deps)

    @agent.tool
    def fail(ctx: RunContext[Deps]) -> str:
        raise RuntimeError('custom worker failed')

    async def execute() -> weakref.ReferenceType[Deps]:
        deps = Deps()
        ref = weakref.ref(deps)
        with pytest.raises(RuntimeError, match='custom worker failed'):
            await agent.run('hi', deps=deps, infer_name=False)
        del deps
        return ref

    with ThreadPoolExecutor() as pool, Agent.using_thread_executor(pool):
        ref = await execute()
    await anyio.lowlevel.checkpoint()
    assert ref() is None


@pytest.mark.usefixtures('no_gc')
async def test_inline_worker_error_releases_callback_dependencies() -> None:
    """Inline durable execution has no public Agent toggle, so exercise the internal worker path."""

    async def execute() -> weakref.ReferenceType[Deps]:
        deps = Deps()
        ref = weakref.ref(deps)

        def fail(dependency: Deps) -> None:
            raise RuntimeError(f'worker failed: {dependency}')

        with _utils.disable_threads(), pytest.raises(RuntimeError, match='worker failed'):
            await _utils.run_in_executor(fail, deps)
        del deps, fail
        return ref

    ref = await execute()
    assert ref() is None


async def test_worker_exception_value_is_a_result() -> None:
    """Agent serializes tool returns, so pin the worker's raw exception-as-value identity directly."""
    value = RuntimeError('returned as a value')
    assert await _utils.run_in_executor(lambda: value) is value


@pytest.mark.usefixtures('no_gc')
@pytest.mark.parametrize('tool_kind', ['async', 'sync'])
async def test_run_stream_tool_error_releases_dependencies(tool_kind: Literal['async', 'sync']) -> None:
    async def model(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[DeltaToolCalls | str]:
        calls: DeltaToolCalls = {0: DeltaToolCall(name='lookup', json_args='{}')}
        yield calls

    agent = Agent(FunctionModel(stream_function=model), deps_type=Deps)

    def lookup(ctx: RunContext[Deps]) -> str:
        raise_failure('streaming tool failed', explicit_cause=True)

    async def async_lookup(ctx: RunContext[Deps]) -> str:
        return lookup(ctx)

    agent.tool(name='lookup')(async_lookup if tool_kind == 'async' else lookup)
    errors: list[RuntimeError] = []

    async def execute() -> weakref.ReferenceType[Deps]:
        deps = Deps()
        ref = weakref.ref(deps)
        response = None
        try:
            async with agent.run_stream('hi', deps=deps, infer_name=False) as response:
                async for _ in response.stream_text():
                    pass
        except RuntimeError as exc:
            errors.append(exc)
        del deps, response
        return ref

    ref = await execute()
    assert ref() is not None
    assert len(errors) == 1
    assert str(errors[0]) == 'streaming tool failed'
    assert isinstance(errors[0].__cause__, ValueError)
    errors.clear()
    if tool_kind == 'sync':
        await anyio.to_thread.run_sync(lambda: None)
    assert ref() is None


@pytest.mark.usefixtures('no_gc')
async def test_run_stream_node_error_hook_releases_dependencies() -> None:
    async def model(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[DeltaToolCalls | str]:
        yield {0: DeltaToolCall(name='lookup', json_args='{}')}

    agent = Agent(FunctionModel(stream_function=model), deps_type=Deps, capabilities=[NodeErrorHook()])

    @agent.tool_plain
    async def lookup() -> str:
        return 'result'

    errors: list[RuntimeError] = []

    async def execute() -> weakref.ReferenceType[Deps]:
        deps = Deps()
        ref = weakref.ref(deps)
        try:
            async with agent.run_stream('hi', deps=deps, infer_name=False):
                pass
        except RuntimeError as exc:
            errors.append(exc)
        del deps
        return ref

    ref = await execute()
    assert ref() is not None
    assert [str(error) for error in errors] == ['node failed']
    errors.clear()
    assert ref() is None


class StopIterationNodeHook(AbstractCapability[Deps]):
    async def before_node_run(self, ctx: RunContext[Deps], *, node: AgentNode[Deps]) -> AgentNode[Deps]:
        raise StopAsyncIteration


class PassThroughRun(AbstractCapability[Deps]):
    async def wrap_run(self, ctx: RunContext[Deps], *, handler: WrapRunHandler) -> AgentRunResult[object]:
        return await handler()


@pytest.mark.usefixtures('no_gc')
@pytest.mark.parametrize('drive', ['anext', 'async for'])
@pytest.mark.parametrize('run_hook', [None, PassThroughRun])
async def test_node_hook_stop_async_iteration_releases_dependencies(
    run_hook: type[AbstractCapability[Deps]] | None, drive: Literal['anext', 'async for']
) -> None:
    capabilities = [StopIterationNodeHook()] if run_hook is None else [StopIterationNodeHook(), run_hook()]
    agent = Agent(TestModel(), deps_type=Deps, capabilities=capabilities)
    errors: list[AgentRunError] = []

    async def execute() -> weakref.ReferenceType[Deps]:
        deps = Deps()
        ref = weakref.ref(deps)
        run = None
        try:
            async with agent.iter('hi', deps=deps, infer_name=False) as run:
                if drive == 'anext':
                    await anext(run)
                    await anext(run)
                else:
                    async for _ in run:
                        pass
        except AgentRunError as exc:
            errors.append(exc)
        del deps, run
        return ref

    ref = await execute()
    assert isinstance(errors[0].__cause__, StopAsyncIteration)
    errors.clear()
    assert ref() is None
