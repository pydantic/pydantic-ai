"""`AbsurdDurability` against a real Absurd schema on PostgreSQL.

Each test enters a real task context (`_task.running_task_context`), and a replay fails the run
and re-claims the task (`_task.reenter_running_task`), so step naming, encounter-order
disambiguation and checkpoint storage are Absurd's own.
"""

from __future__ import annotations

import asyncio
import gc
import inspect
import weakref
from collections.abc import AsyncIterable, AsyncIterator, Awaitable, Callable
from contextlib import nullcontext
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from typing import Any, Literal, Self

import pytest

pytest.importorskip('absurd_sdk')
pytest.importorskip('fastmcp')

import absurd_sdk
from absurd_sdk import (
    AsyncAbsurd,
    AsyncTaskContext,
    JsonValue,
    RetryStrategy,
    SuspendTask,
    TaskContext,
    _current_task_context,  # pyright: ignore[reportPrivateUsage]
)
from fastmcp import FastMCP
from inline_snapshot import snapshot
from pydantic import TypeAdapter

from pydantic_ai import Agent, ImageUrl, ToolReturn, _model_request_attempts
from pydantic_ai.capabilities import (
    AbstractCapability,
    Capability,
    DurableTraits,
    DynamicCapability,
    ModelFallback,
    RetryOnModelErrors,
    Toolset,
    durable_operation,
)
from pydantic_ai.durable_exec import _patches as patches
from pydantic_ai.durable_exec._patches import replay_patched
from pydantic_ai.durable_exec._toolset import CallToolResult
from pydantic_ai.exceptions import (
    ModelHTTPError,
    ModelRateLimitError,
    ModelRetry,
    ModelUnavailableError,
    UserError,
)
from pydantic_ai.mcp import MCPToolset
from pydantic_ai.messages import (
    AgentStreamEvent,
    CustomEvent,
    EnqueuedMessagesEvent,
    FunctionToolCallEvent,
    ModelMessage,
    ModelRequest,
    ModelResponse,
    ModelResponseOrigin,
    PartDeltaEvent,
    PartStartEvent,
    TextPart,
    ToolCallPart,
    ToolReturnPart,
    UserPromptPart,
)
from pydantic_ai.models.function import AgentInfo, DeltaToolCall, DeltaToolCalls, FunctionModel
from pydantic_ai.tools import RunContext, ToolDefinition
from pydantic_ai.toolsets import AbstractToolset, DynamicToolset, ExternalToolset, FunctionToolset
from pydantic_ai_harness import BackgroundTools
from pydantic_ai_harness.absurd import AbsurdDurability, ReplayDivergenceError
from pydantic_ai_harness.absurd._operation_backend import (
    _CONTROL_FLOW_KINDS,  # pyright: ignore[reportPrivateUsage]
    _RAW_RESULT_KINDS,  # pyright: ignore[reportPrivateUsage]
    _UNCHECKPOINTED_KINDS,  # pyright: ignore[reportPrivateUsage]
)
from pydantic_ai_harness.guardrails import GuardrailResult, InputGuardrail
from tests.harness._rate_limited_model import rate_limited_once, streaming_then_failing_once
from tests.rejected_response_utils import ANNOUNCEMENT, ANSWER, always_announce, answer, is_announcement

from .._background_job import BackgroundJobModel
from .._replay_divergence_cases import FALLBACK_CODE, falling_back_toolset, lookup_agents, run_code_model
from .._tool_calls import StartSecondCallFirst
from ._task import checkpoints, reenter_running_task, running_task_context, tool_result, wake_sleeping_task


@dataclass(kw_only=True)
class _ToolProgress(CustomEvent, name='absurd_test_tool_progress'):
    label: str


_FILE_SHAPED: dict[str, JsonValue] = {
    'kind': 'image-url',
    'url': 'https://example.com/chart.png',
    'media_type': 'image/png',
}
"""Tool output that is data shaped like a serialized `ImageUrl`, not a file item."""


def _tool_return_contents(messages: list[ModelMessage]) -> list[object]:
    return [p.content for m in messages for p in m.parts if isinstance(p, ToolReturnPart)]


def _make_model(counter: dict[str, int] | None = None, text: str = 'ok') -> FunctionModel:
    tally = counter if counter is not None else {'calls': 0}

    def fn(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        tally['calls'] += 1
        return ModelResponse(parts=[TextPart(content=text)])

    async def stream_fn(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[str]:
        tally['calls'] += 1
        yield text

    return FunctionModel(fn, stream_function=stream_fn, model_name='fn')


def _tool_calling_model(*calls: ToolCallPart, counter: dict[str, int] | None = None) -> FunctionModel:
    """Makes `calls` in one response, then answers `'done'` once they have returned or asked to retry."""
    tally = counter if counter is not None else {'calls': 0}

    def fn(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        tally['calls'] += 1
        if any(isinstance(p, ToolReturnPart) for m in messages for p in m.parts):
            return ModelResponse(parts=[TextPart(content='done')])
        return ModelResponse(parts=list(calls))

    async def stream_fn(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[str | DeltaToolCalls]:
        tally['calls'] += 1
        if any(isinstance(p, ToolReturnPart) for m in messages for p in m.parts):
            yield 'done'
            return
        yield {
            i: DeltaToolCall(name=c.tool_name, json_args=c.args_as_json_str(), tool_call_id=c.tool_call_id)
            for i, c in enumerate(calls)
        }

    return FunctionModel(fn, stream_function=stream_fn, model_name='fn')


def _late_toolset(calls: dict[str, int]) -> FunctionToolset[object]:
    toolset = FunctionToolset[object](id='late')

    @toolset.tool_plain
    def late() -> str:
        calls['calls'] += 1
        return 'late result'

    return toolset


def _greet_toolset(tool_calls: dict[str, int]) -> FunctionToolset[object]:
    inner: FunctionToolset[object] = FunctionToolset(id='inner')

    @inner.tool_plain
    def greet(name: str) -> str:
        tool_calls['calls'] += 1
        return f'hi {name}'

    return inner


def _dynamic_toolset(tool_calls: dict[str, int], *, id: str | None) -> DynamicToolset[object]:
    return DynamicToolset(lambda ctx: _greet_toolset(tool_calls), id=id)


class _EnterCountingToolset(FunctionToolset[object]):
    """A toolset of one tool that counts how often a run enters it."""

    def __init__(self) -> None:
        super().__init__(id='billing-tools')
        self.enters = 0

        @self.tool_plain
        def invoice_status() -> str:
            return 'Invoice paid.'

    # The tests assert it's never entered.
    async def __aenter__(self) -> Self:  # pragma: no cover
        self.enters += 1
        return await super().__aenter__()


def _load_then_invoice_model(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
    """Loads `billing`, calls `invoice_status` once it's visible, then answers with its result."""
    returns = {
        part.tool_name: part.content
        for message in messages
        for part in message.parts
        if isinstance(part, ToolReturnPart)
    }
    if 'invoice_status' in returns:
        return ModelResponse(parts=[TextPart(str(returns['invoice_status']))])
    if 'invoice_status' in {tool.name for tool in info.function_tools}:
        return ModelResponse(parts=[ToolCallPart('invoice_status', {}, tool_call_id='invoice')])
    return ModelResponse(parts=[ToolCallPart('load_capability', {'id': 'billing'}, tool_call_id='load')])


def _billing_connecting_on_second_try() -> Capability[object]:
    """A deferred `billing` capability whose dynamic toolset fails to connect the first time it's built."""
    connects = {'attempts': 0}

    def build(ctx: RunContext[object]) -> FunctionToolset[object]:
        connects['attempts'] += 1
        if connects['attempts'] == 1:
            raise ConnectionError('All connection attempts failed')
        toolset: FunctionToolset[object] = FunctionToolset(id='billing-inner')

        @toolset.tool_plain
        def invoice_status() -> str:
            return 'Invoice paid.'

        return toolset

    return Capability[object](
        id='billing', description='Billing.', toolsets=[DynamicToolset(build, id='billing-tools')], defer_loading=True
    )


def _load_outcomes(messages: list[ModelMessage]) -> list[str]:
    return [
        part.outcome
        for message in messages
        for part in message.parts
        if isinstance(part, ToolReturnPart) and part.tool_name == 'load_capability'
    ]


_RUNTIME_TOOLSET_ERROR = 'cannot be added at runtime with Absurd'


class TestDurability:
    def test_engine_spec_declares_how_task_code_runs(self) -> None:
        """Task code replays against its checkpoints on an ordinary loop.

        Not a VCR test: the spec is a static declaration that involves no provider request for a cassette to cover.
        """
        spec = AbsurdDurability.engine_spec
        assert (spec.replays_orchestrator_code, spec.thread_wakeable_loop) == (True, True)
        assert spec._records_unit_failures is False  # pyright: ignore[reportPrivateUsage]

    async def test_requires_name(self) -> None:
        with pytest.raises(UserError, match='unique `name`'):
            Agent(_make_model(), capabilities=[AbsurdDurability()])

    async def test_requires_model(self) -> None:
        with pytest.raises(UserError, match='needs to have a `model`'):
            Agent(name='a', capabilities=[AbsurdDurability()])

    async def test_reserved_default_model_id_raises(self) -> None:
        with pytest.raises(UserError, match="'default' is reserved"):
            Agent(_make_model(), name='a', capabilities=[AbsurdDurability(models={'default': _make_model()})])

    @pytest.mark.parametrize('kind', ['function', 'mcp', 'dynamic'])
    async def test_leaf_toolset_without_id_raises(self, kind: str) -> None:
        toolsets: dict[str, AbstractToolset[object]] = {
            'function': FunctionToolset[object](),
            'mcp': MCPToolset[object](FastMCP(name='calc')),
            'dynamic': _dynamic_toolset({'calls': 0}, id=None),
        }
        toolset = toolsets[kind]
        with pytest.raises(UserError, match='need to have a unique `id`'):
            Agent(_make_model(), name='a', toolsets=[toolset], capabilities=[AbsurdDurability()])

    async def test_same_toolset_instance_in_two_places_is_wrapped_once(self, absurd: AsyncAbsurd) -> None:
        # Both mounts checkpoint through the one wrapper, so the two calls take the same step name in
        # encounter order.
        toolset = FunctionToolset[object](id='shared')

        @toolset.tool_plain
        def echo(value: str) -> str:
            return value

        agent = Agent(
            _tool_calling_model(ToolCallPart('a_echo', {'value': 'a'}), ToolCallPart('b_echo', {'value': 'b'})),
            name='a',
            toolsets=[toolset.prefixed('a'), toolset.prefixed('b')],
            capabilities=[AbsurdDurability()],
        )
        async with running_task_context(absurd) as ctx:
            await agent.run('hi')

        stored = await checkpoints(absurd, ctx.task_id)
        step = 'a__function_toolset__shared.call_tool:echo'
        assert {k: tool_result(v) for k, v in stored.items() if 'call_tool' in k} == {step: 'a', f'{step}#2': 'b'}

    async def test_duplicate_toolset_id_raises(self) -> None:
        toolsets = [FunctionToolset[object](id='tools'), FunctionToolset[object](id='tools')]
        with pytest.raises(UserError, match='same `id`'):
            Agent(_make_model(), name='a', toolsets=toolsets, capabilities=[AbsurdDurability()])

    async def test_name_from_capability(self) -> None:
        agent = Agent(_make_model(), capabilities=[AbsurdDurability(name='custom')])
        bound = AbsurdDurability.from_agent(agent)
        assert bound is not None
        assert bound.name == 'custom'

    async def test_from_agent_without_capability_returns_none(self) -> None:
        assert AbsurdDurability.from_agent(Agent(_make_model(), name='a')) is None

    async def test_a_second_engine_is_refused(self) -> None:
        with pytest.raises(UserError, match='can have only one durable execution engine'):
            Agent(_make_model(), name='a', capabilities=[AbsurdDurability(), AbsurdDurability()])

    async def test_run_outside_task_is_transparent(self) -> None:
        counter = {'calls': 0}
        agent = Agent(_make_model(counter), name='a', capabilities=[AbsurdDurability()])
        result = await agent.run('hi')
        assert result.output == 'ok'
        assert counter['calls'] == 1

    async def test_replay_serves_cached_model_response(self, absurd: AsyncAbsurd) -> None:
        counter = {'calls': 0}
        agent = Agent(_make_model(counter), name='crash', capabilities=[AbsurdDurability()])

        async with running_task_context(absurd, 'crash') as ctx:
            first = await agent.run('hi')
        async with reenter_running_task(absurd, ctx.task_id):
            replayed = await agent.run('hi')

        assert counter['calls'] == 1
        assert replayed.output == first.output == 'ok'

    async def test_replay_does_not_rerun_function_tool(self, absurd: AsyncAbsurd) -> None:
        tool_calls = {'calls': 0}
        toolset = FunctionToolset[object](id='tools')

        @toolset.tool_plain
        def charge_card(amount: int) -> str:
            tool_calls['calls'] += 1
            return f'charged {amount}'

        agent = Agent(
            _tool_calling_model(ToolCallPart('charge_card', {'amount': 42})),
            name='billing',
            toolsets=[toolset],
            capabilities=[AbsurdDurability()],
        )

        async with running_task_context(absurd, 'billing') as ctx:
            first = await agent.run('charge it')
        # The raw tool return value is stored under `checkpoint`, next to the hash of the call's arguments.
        stored = await checkpoints(absurd, ctx.task_id)
        assert tool_result(stored['billing__function_toolset__tools.call_tool:charge_card']) == 'charged 42'
        async with reenter_running_task(absurd, ctx.task_id):
            replayed = await agent.run('charge it')

        assert tool_calls['calls'] == 1
        assert replayed.output == first.output == 'done'

    async def test_run_identity_is_stable_across_reentry(self, absurd: AsyncAbsurd) -> None:
        seen: list[tuple[str | None, str | None]] = []
        crash = [True]
        toolset = FunctionToolset[object](id='tools')

        @toolset.tool
        def probe(ctx: RunContext[object]) -> str:
            seen.append((ctx.run_id, ctx.conversation_id))
            return 'probed'

        def fn(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
            if not any(isinstance(p, ToolReturnPart) for m in messages for p in m.parts):
                return ModelResponse(parts=[ToolCallPart('probe')])
            if crash:
                crash.pop()
                raise RuntimeError('crash')
            return ModelResponse(parts=[TextPart(content='done')])

        agent = Agent(
            FunctionModel(fn, model_name='fn'), name='a', toolsets=[toolset], capabilities=[AbsurdDurability()]
        )

        async with running_task_context(absurd) as ctx:
            with pytest.raises(RuntimeError, match='crash'):
                await agent.run('hi')
            other = await agent.run('hi')
        async with reenter_running_task(absurd, ctx.task_id):
            result = await agent.run('hi')
            replayed_other = await agent.run('hi')

        assert seen == [(result.run_id, result.conversation_id), (other.run_id, other.conversation_id)]
        assert (replayed_other.run_id, replayed_other.conversation_id) == (other.run_id, other.conversation_id)
        assert other.run_id != result.run_id

    async def test_run_inside_a_step_does_not_shift_later_run_ids(self, absurd: AsyncAbsurd) -> None:
        # The sub-agent run inside the tool step doesn't happen again when the step replays.
        sub_agent = Agent(_make_model(), name='sub', capabilities=[AbsurdDurability()])
        toolset = FunctionToolset[object](id='tools')

        @toolset.tool_plain
        async def delegate() -> str:
            return (await sub_agent.run('hi')).output

        agent = Agent(
            _tool_calling_model(ToolCallPart('delegate')),
            name='a',
            toolsets=[toolset],
            capabilities=[AbsurdDurability()],
        )

        async with running_task_context(absurd) as ctx:
            await agent.run('hi')
            first = await sub_agent.run('hi')
        async with reenter_running_task(absurd, ctx.task_id):
            await agent.run('hi')
            replayed = await sub_agent.run('hi')

        assert replayed.run_id == first.run_id

    async def test_registered_model_selected_per_run(self, absurd: AsyncAbsurd) -> None:
        # The selected model checkpoints under its own id-scoped step name, and a replay serves it.
        primary = {'calls': 0}
        cheap = {'calls': 0}
        agent = Agent(
            _make_model(primary, text='primary'),
            name='a',
            capabilities=[AbsurdDurability(models={'cheap': _make_model(cheap, text='cheap')})],
        )

        async with running_task_context(absurd) as ctx:
            default_result = await agent.run('hi')
            cheap_result = await agent.run('hi', model='cheap')
        async with reenter_running_task(absurd, ctx.task_id):
            await agent.run('hi')
            replayed = await agent.run('hi', model='cheap')

        assert default_result.output == 'primary'
        assert cheap_result.output == replayed.output == 'cheap'
        assert primary['calls'] == cheap['calls'] == 1
        assert list(await checkpoints(absurd, ctx.task_id)) == ['a__model.request', 'a__model.request.cheap']

    async def test_diverged_replay_fails_the_run(self, absurd: AsyncAbsurd) -> None:
        # The retry selects a model whose steps are not checkpointed, as after a deploy that changed it, and
        # that model calls the tool with its arguments in the opposite order, which the replay must not serve
        # each call the other call's checkpoint for.
        lookups = {'calls': 0}
        toolset = FunctionToolset[object](id='tools')

        @toolset.tool_plain
        def lookup(key: str) -> str:
            lookups['calls'] += 1
            return key.upper()

        a = ToolCallPart('lookup', {'key': 'a'}, 'lookup_a')
        b = ToolCallPart('lookup', {'key': 'b'}, 'lookup_b')
        agent = Agent(
            _tool_calling_model(a, b),
            name='diverge',
            toolsets=[toolset],
            capabilities=[AbsurdDurability(models={'v2': _tool_calling_model(b, a)})],
        )

        async with running_task_context(absurd, 'diverge') as ctx:
            first = await agent.run('go')
        assert {
            p.tool_call_id: p.content for m in first.all_messages() for p in m.parts if isinstance(p, ToolReturnPart)
        } == {
            'lookup_a': 'A',
            'lookup_b': 'B',
        }
        async with reenter_running_task(absurd, ctx.task_id):
            with pytest.raises(ReplayDivergenceError, match='call_tool:lookup'):
                await agent.run('go', model='v2')
        assert lookups['calls'] == 2

    async def test_replay_after_adding_a_defaulted_parameter_serves_the_checkpoint(self, absurd: AsyncAbsurd) -> None:
        first, second, calls = lookup_agents(
            'defaults', AbsurdDurability(), _tool_calling_model(ToolCallPart('lookup', {'key': 'a'}, 'lookup_a'))
        )

        async with running_task_context(absurd) as ctx:
            assert (await first.run('go')).output == 'done'
        async with reenter_running_task(absurd, ctx.task_id):
            assert (await second.run('go')).output == 'done'
        assert calls == ['a']

    @pytest.mark.parametrize('kind', ['function', 'dynamic'])
    async def test_runtime_toolset_rejected(self, absurd: AsyncAbsurd, kind: str) -> None:
        calls = {'calls': 0}
        late = _late_toolset(calls) if kind == 'function' else _dynamic_toolset(calls, id='late')
        agent: Agent[object, str] = Agent(_make_model(), name='a', capabilities=[AbsurdDurability()])
        async with running_task_context(absurd):
            with pytest.raises(UserError, match=_RUNTIME_TOOLSET_ERROR):
                await agent.run('hi', toolsets=[late])
        assert calls == {'calls': 0}

    async def test_realtime_session_rejected_inside_task(self, absurd: AsyncAbsurd) -> None:
        # Refused before the realtime model is resolved, so the provider is never contacted.
        agent: Agent[object, str] = Agent(_make_model(), name='a', capabilities=[AbsurdDurability()])
        async with running_task_context(absurd):
            with pytest.raises(UserError, match='Realtime sessions cannot run in Absurd task code'):
                async with agent.realtime('openai:gpt-realtime').session():
                    pass  # pragma: no cover

    async def test_override_toolsets_rejected_inside_task(self, absurd: AsyncAbsurd) -> None:
        calls = {'calls': 0}
        agent: Agent[object, str] = Agent(
            _tool_calling_model(ToolCallPart('late')), name='a', capabilities=[AbsurdDurability()]
        )
        async with running_task_context(absurd):
            with agent.override(toolsets=[_late_toolset(calls)]):
                with pytest.raises(UserError, match=_RUNTIME_TOOLSET_ERROR):
                    await agent.run('hi')
        assert calls['calls'] == 0

    async def test_override_toolsets_respected_outside_task(self) -> None:
        calls = {'calls': 0}
        agent: Agent[object, str] = Agent(
            _tool_calling_model(ToolCallPart('late')), name='a', capabilities=[AbsurdDurability()]
        )
        with agent.override(toolsets=[_late_toolset(calls)]):
            result = await agent.run('hi')
        assert result.output == 'done'
        assert calls['calls'] == 1

    async def test_override_tools_rejected_inside_task(self, absurd: AsyncAbsurd) -> None:
        calls = {'calls': 0}

        def late() -> str:  # pragma: no cover - rejected before it can run
            calls['calls'] += 1
            return 'late result'

        agent: Agent[object, str] = Agent(
            _tool_calling_model(ToolCallPart('late')), name='a', capabilities=[AbsurdDurability()]
        )
        async with running_task_context(absurd):
            with agent.override(tools=[late]):
                with pytest.raises(UserError, match=_RUNTIME_TOOLSET_ERROR):
                    await agent.run('hi')
        assert calls['calls'] == 0

    async def test_override_tools_respected_outside_task(self) -> None:
        # The overriding toolset shares the agent's own toolset id, and must not be swapped for its wrapper.
        calls = {'calls': 0}

        def late() -> str:
            calls['calls'] += 1
            return 'late result'

        agent: Agent[object, str] = Agent(
            _tool_calling_model(ToolCallPart('late')), name='a', capabilities=[AbsurdDurability()]
        )
        with agent.override(tools=[late]):
            result = await agent.run('hi')
        assert result.output == 'done'
        assert calls['calls'] == 1

    async def test_runtime_toolset_still_rejected_alongside_capability_toolset(self, absurd: AsyncAbsurd) -> None:
        # Skipping capability-owned wrappers must not let a genuine runtime toolset through.
        owned = FunctionToolset[object](id='owned')

        class DemoCapability(AbstractCapability[object]):
            def get_toolset(self) -> FunctionToolset[object]:
                return owned

        agent: Agent[object, str] = Agent(_make_model(), name='a', capabilities=[DemoCapability(), AbsurdDurability()])
        async with running_task_context(absurd):
            with pytest.raises(UserError, match=_RUNTIME_TOOLSET_ERROR):
                await agent.run('hi', toolsets=[_late_toolset({'calls': 0})])

    async def test_capability_owned_toolset_is_durable(self, absurd: AsyncAbsurd) -> None:
        tool_calls = {'calls': 0}
        toolset = FunctionToolset[object](id='owned')

        @toolset.tool_plain
        def charge_card(amount: int) -> str:
            tool_calls['calls'] += 1
            return f'charged {amount}'

        class DemoCapability(AbstractCapability[object]):
            def get_toolset(self) -> FunctionToolset[object]:
                return toolset

        agent: Agent[object, str] = Agent(
            _tool_calling_model(ToolCallPart('charge_card', {'amount': 5})),
            name='owner',
            capabilities=[DemoCapability(), AbsurdDurability()],
        )

        async with running_task_context(absurd, 'owner') as ctx:
            first = await agent.run('charge it')
        async with reenter_running_task(absurd, ctx.task_id):
            replayed = await agent.run('charge it')

        assert tool_calls['calls'] == 1
        assert replayed.output == first.output == 'done'

    async def test_a_deferred_capability_toolset_loads_and_is_never_entered(self, absurd: AsyncAbsurd) -> None:
        toolset = _EnterCountingToolset()
        billing = Capability[object](id='billing', description='Billing.', toolsets=[toolset], defer_loading=True)
        loading: Agent[object, str] = Agent(
            FunctionModel(_load_then_invoice_model), name='loading', capabilities=[billing, AbsurdDurability()]
        )

        async with running_task_context(absurd, 'loading'):
            assert (await loading.run('Was my invoice paid?')).output == 'Invoice paid.'
        # Absurd's lifecycle for a function toolset is `enter-never`: the load lists and calls it without entering it.
        assert toolset.enters == 0

    async def test_a_load_that_fails_to_connect_fails_the_attempt_and_the_retry_loads(
        self, absurd: AsyncAbsurd
    ) -> None:
        """Absurd records no failure a retry could fix, so a failed load can't reach the model as a retry.

        Otherwise the task's retry could connect and take the success branch against the model responses recorded
        for the failure.
        """
        billing = _billing_connecting_on_second_try()
        agent: Agent[object, str] = Agent(
            FunctionModel(_load_then_invoice_model), name='loading', capabilities=[billing, AbsurdDurability()]
        )

        async with running_task_context(absurd, 'loading') as ctx:
            with pytest.raises(RuntimeError, match="Couldn't load capability 'billing'"):
                await agent.run('Was my invoice paid?')
        async with reenter_running_task(absurd, ctx.task_id):
            result = await agent.run('Was my invoice paid?')

        assert result.output == 'Invoice paid.'
        assert _load_outcomes(result.all_messages()) == ['success']

    async def test_runtime_external_toolset_allowed(self, absurd: AsyncAbsurd) -> None:
        agent: Agent[object, str] = Agent(_make_model(), name='a', capabilities=[AbsurdDurability()])
        async with running_task_context(absurd):
            result = await agent.run('hi', toolsets=[ExternalToolset[object](tool_defs=[])])
        assert result.output == 'ok'

    async def test_construction_external_toolset_passes_through_unwrapped(self) -> None:
        external = ExternalToolset[object](tool_defs=[])
        agent = Agent(_make_model(), name='a', toolsets=[external], capabilities=[AbsurdDurability()])
        assert any(t is external for t in agent.toolsets)

    async def test_event_stream_handler_receives_events(self, absurd: AsyncAbsurd) -> None:
        events: list[AgentStreamEvent] = []

        async def handler(run_ctx: RunContext[object], stream: AsyncIterable[AgentStreamEvent]) -> None:
            async for event in stream:
                events.append(event)

        async def stream_fn(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[str | DeltaToolCalls]:
            if len(messages) == 1:
                yield {0: DeltaToolCall(name='greet', json_args='{}')}
            else:
                yield 'done'

        toolset = FunctionToolset[object](id='tools')

        @toolset.tool_plain
        def greet() -> str:
            return 'hello'

        agent = Agent(
            FunctionModel(stream_function=stream_fn, model_name='fn'),
            name='a',
            toolsets=[toolset],
            capabilities=[AbsurdDurability(event_stream_handler=handler)],
        )

        async with running_task_context(absurd) as ctx:
            result = await agent.run('hi')

        assert result.output == 'done'
        assert any(isinstance(e, PartStartEvent | PartDeltaEvent) for e in events)
        assert any(isinstance(e, FunctionToolCallEvent) for e in events)
        assert 'a__event_stream_handler' in await checkpoints(absurd, ctx.task_id)

    async def test_run_stream_events_inside_task(self, absurd: AsyncAbsurd) -> None:
        counter = {'calls': 0}
        agent = Agent(_make_model(counter), name='a', capabilities=[AbsurdDurability()])
        async with running_task_context(absurd) as ctx:
            async with agent.run_stream_events('hi') as stream:
                events = [event async for event in stream]
        async with reenter_running_task(absurd, ctx.task_id):
            async with agent.run_stream_events('hi') as stream:
                replayed = [event async for event in stream]
        assert any(isinstance(e, PartStartEvent) for e in events)
        assert replayed == events
        assert counter['calls'] == 1

    async def test_run_stream_inside_task_replays_buffered_stream(self, absurd: AsyncAbsurd) -> None:
        counter = {'calls': 0}
        agent = Agent(_make_model(counter), name='a', capabilities=[AbsurdDurability()])
        async with running_task_context(absurd) as ctx:
            async with agent.run_stream('hi') as result:
                assert await result.get_output() == 'ok'
        async with reenter_running_task(absurd, ctx.task_id):
            async with agent.run_stream('hi') as result:
                assert await result.get_output() == 'ok'
        assert counter['calls'] == 1

    async def test_iter_inside_task(self, absurd: AsyncAbsurd) -> None:
        agent = Agent(_make_model(), name='a', capabilities=[AbsurdDurability()])
        async with running_task_context(absurd) as ctx:
            async with agent.iter('hi') as run:
                async for _ in run:
                    pass
        assert run.result is not None
        assert run.result.output == 'ok'
        assert list(await checkpoints(absurd, ctx.task_id)) == ['a__model.request']

    async def test_cancel_suspended_response_is_checkpointed(self, absurd: AsyncAbsurd) -> None:
        # The model returns a `'suspended'` response, the continuation fails, and the graph tears the
        # suspended job down via `cancel_suspended_response`.
        cancelled: list[ModelResponse] = []

        class CancellableModel(FunctionModel):
            async def cancel_suspended_response(self, response: ModelResponse) -> None:
                cancelled.append(response)

        def fn(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
            if not any(isinstance(m, ModelResponse) and m.state == 'suspended' for m in messages):
                return ModelResponse(parts=[TextPart(content='partial')], state='suspended')
            raise RuntimeError('continuation failed')

        agent = Agent(CancellableModel(fn, model_name='fn'), name='a', capabilities=[AbsurdDurability()])
        async with running_task_context(absurd) as ctx:
            with pytest.raises(RuntimeError, match='continuation failed'):
                await agent.run('hi')

        assert [response.state for response in cancelled] == ['suspended']
        assert 'a__model.cancel_suspended_response' in await checkpoints(absurd, ctx.task_id)

    async def test_sync_context_raises(self) -> None:
        agent = Agent(_make_model(), name='a', capabilities=[AbsurdDurability()])
        sync_ctx: Any = object.__new__(TaskContext)
        token = _current_task_context.set(sync_ctx)
        try:
            with pytest.raises(UserError, match='requires an async Absurd task context'):
                await agent.run('hi')
        finally:
            _current_task_context.reset(token)


class TestCapabilityOperation:
    async def test_operation_is_checkpointed_and_replayed(self, absurd: AsyncAbsurd) -> None:
        calls: list[str] = []

        class Recorder(AbstractCapability[object]):
            id = 'recorder'

            async def before_run(self, ctx: RunContext[object]) -> None:
                await self.record(ctx, 'started')

            @durable_operation('record')
            async def record(self, ctx: RunContext[object], value: str) -> None:
                del ctx
                calls.append(value)

        agent = Agent(_make_model(), name='cap', capabilities=[Recorder(), AbsurdDurability()])

        async with running_task_context(absurd) as ctx:
            await agent.run('hi')
        assert 'cap__capability__recorder.record' in await checkpoints(absurd, ctx.task_id)
        async with reenter_running_task(absurd, ctx.task_id):
            await agent.run('hi')

        assert calls == ['started']

    async def test_per_run_operation_the_agent_did_not_bind_is_refused(self, absurd: AsyncAbsurd) -> None:
        class Recorder(AbstractCapability[object]):
            id = 'recorder'

            @durable_operation('record')
            async def record(self, ctx: RunContext[object]) -> None:  # pragma: no cover
                pass

        agent = Agent(_make_model(), name='cap', capabilities=[AbsurdDurability()])

        async with running_task_context(absurd):
            with pytest.raises(UserError, match=r'Absurd task are not supported when .* not bind: Recorder'):
                await agent.run('hi', capabilities=[Recorder()])


class TestToolResults:
    def test_every_core_result_kind_is_classified(self) -> None:
        # A result kind core adds must be sorted into checkpointed or not before it can reach a task.
        kinds = set(TypeAdapter(CallToolResult).json_schema()['discriminator']['mapping'])
        assert kinds == _RAW_RESULT_KINDS | _CONTROL_FLOW_KINDS | _UNCHECKPOINTED_KINDS

    async def test_model_retry_is_checkpointed_and_the_tool_does_not_rerun_on_replay(self, absurd: AsyncAbsurd) -> None:
        model_calls = {'calls': 0}
        tool_calls = {'calls': 0}
        toolset = FunctionToolset(id='tools')

        @toolset.tool_plain
        def flaky() -> str:
            tool_calls['calls'] += 1  # the side effect, before asking for a retry
            if tool_calls['calls'] == 1:
                raise ModelRetry('nope, try again')
            # Only a replay that runs the recorded call again reaches the line below.
            return 'fine'  # pragma: no cover

        model = _tool_calling_model(ToolCallPart('flaky'), counter=model_calls)
        agent = Agent(model, name='retry', toolsets=[toolset], capabilities=[AbsurdDurability()])

        async with running_task_context(absurd) as ctx:
            first = await agent.run('go')
        assert list(await checkpoints(absurd, ctx.task_id)) == [
            'retry__model.request',
            'retry__function_toolset__tools.call_tool:flaky',
            'retry__model.request#2',
        ]
        async with reenter_running_task(absurd, ctx.task_id):
            second = await agent.run('go')

        # Every step, including the retried tool call, is served from its checkpoint.
        def returned(messages: list[ModelMessage]) -> list[tuple[str, object, str]]:
            return [
                (p.tool_name, p.content, p.outcome) for m in messages for p in m.parts if isinstance(p, ToolReturnPart)
            ]

        assert first.output == second.output == 'done'
        assert (
            returned(second.all_messages())
            == returned(first.all_messages())
            == [('flaky', 'nope, try again', 'retried')]
        )
        assert tool_calls['calls'] == 1
        assert model_calls['calls'] == 2

    async def test_tool_return_with_non_user_content_is_not_checkpointed_and_the_tool_reruns_on_replay(
        self, absurd: AsyncAbsurd
    ) -> None:
        model_calls = {'calls': 0}
        tool_calls = {'calls': 0}
        toolset = FunctionToolset(id='tools')

        @toolset.tool_plain
        def lookup() -> ToolReturn:
            tool_calls['calls'] += 1
            return ToolReturn(
                return_value='value',
                # Deliberately not `UserContent`: this is the content whose call isn't checkpointed.
                content=[{'kind': 'image-url', 'url': 'https://example.com/a.png'}],  # pyright: ignore[reportArgumentType]
            )

        class RepairContent(AbstractCapability[object]):
            async def after_tool_execute(
                self,
                ctx: RunContext[object],
                *,
                call: ToolCallPart,
                tool_def: ToolDefinition,
                args: object,
                result: object,
            ) -> object:
                assert isinstance(result, ToolReturn)
                return ToolReturn(return_value='value', content=['repaired'])

        model = _tool_calling_model(ToolCallPart('lookup'), counter=model_calls)
        agent = Agent(model, name='raw', toolsets=[toolset], capabilities=[RepairContent(), AbsurdDurability()])

        async with running_task_context(absurd) as ctx:
            first = await agent.run('go')
        # Its `ToolReturn.content` holds an item that isn't `UserContent`, so the call's result is not stored.
        assert list(await checkpoints(absurd, ctx.task_id)) == ['raw__model.request', 'raw__model.request#2']
        async with reenter_running_task(absurd, ctx.task_id):
            second = await agent.run('go')

        # Both model responses come from their checkpoints; only the tool runs again.
        assert first.output == second.output == 'done'
        assert model_calls['calls'] == tool_calls['calls'] == 2

    async def test_tool_return_object_round_trips_through_replay(self, absurd: AsyncAbsurd) -> None:
        toolset = FunctionToolset(id='tools')

        @toolset.tool_plain
        def lookup() -> ToolReturn:
            return ToolReturn(return_value='value', content='extra context', metadata={'source': 'db'})

        agent = Agent(
            _tool_calling_model(ToolCallPart('lookup')),
            name='tr',
            toolsets=[toolset],
            capabilities=[AbsurdDurability()],
        )

        async with running_task_context(absurd) as ctx:
            first = await agent.run('go')
        # A `ToolReturn` has no raw form, so it is stored under a reserved key.
        stored = await checkpoints(absurd, ctx.task_id)
        assert tool_result(stored['tr__function_toolset__tools.call_tool:lookup']) == snapshot(
            {
                '__pydantic_ai_harness_absurd_tool_result__': {
                    'result': {
                        'return_value': 'value',
                        'content': 'extra context',
                        'metadata': {'source': 'db'},
                        'tools': None,
                        'kind': 'tool-return',
                    },
                    'kind': 'tool_return',
                    'content_file_digests': [],
                }
            }
        )
        async with reenter_running_task(absurd, ctx.task_id):
            second = await agent.run('go')

        def returned(messages: list[ModelMessage]) -> list[tuple[object, object]]:
            return [(p.content, p.metadata) for m in messages for p in m.parts if isinstance(p, ToolReturnPart)]

        assert returned(second.all_messages()) == returned(first.all_messages()) == [('value', {'source': 'db'})]

    @pytest.mark.parametrize(
        'value',
        [
            {'kind': 'tool-return', 'rows': 3},
            {'__pydantic_ai_harness_absurd_tool_result__': 'hello'},
            {
                '__pydantic_ai_harness_absurd_tool_result__': {
                    'kind': 'tool_return',
                    'result': {'kind': 'tool-return', 'return_value': 'x', 'content': 'y'},
                }
            },
            {'__pydantic_ai_harness_absurd_control_flow__': {'kind': 'model_retry', 'message': 'try again'}},
        ],
        ids=['tool-return-kind', 'reserved-key', 'envelope-shaped', 'control-flow-shaped'],
    )
    async def test_raw_dict_that_looks_encoded_round_trips(self, absurd: AsyncAbsurd, value: dict[str, object]) -> None:
        calls = {'calls': 0}
        toolset = FunctionToolset(id='tools')

        @toolset.tool_plain
        def query() -> dict[str, object]:
            calls['calls'] += 1
            return value

        agent = Agent(
            _tool_calling_model(ToolCallPart('query')),
            name='raw',
            toolsets=[toolset],
            capabilities=[AbsurdDurability()],
        )

        async with running_task_context(absurd) as ctx:
            first = await agent.run('go')
        async with reenter_running_task(absurd, ctx.task_id):
            second = await agent.run('go')

        def returned(messages: list[ModelMessage]) -> list[object]:
            return [p.content for m in messages for p in m.parts if isinstance(p, ToolReturnPart)]

        assert returned(second.all_messages()) == returned(first.all_messages()) == [value]
        assert calls['calls'] == 1

    async def test_tool_emit_and_enqueue_survive_replay(self, absurd: AsyncAbsurd) -> None:
        calls = {'calls': 0}
        toolset = FunctionToolset[object](id='tools')

        @toolset.tool
        async def notify(ctx: RunContext[object]) -> str:
            calls['calls'] += 1
            await ctx.emit(_ToolProgress(label='event:tool'))
            ctx.enqueue('note from the tool')
            return 'ok'

        agent = Agent(
            _tool_calling_model(ToolCallPart('notify')),
            name='fx',
            toolsets=[toolset],
            capabilities=[AbsurdDurability()],
        )

        async def observe() -> list[str]:
            seen: list[str] = []

            async def handler(ctx: RunContext[object], stream: AsyncIterable[AgentStreamEvent]) -> None:
                async for event in stream:
                    if isinstance(event, _ToolProgress):
                        seen.append(event.label)
                    elif isinstance(event, EnqueuedMessagesEvent):
                        seen.extend(
                            f'enqueued:{p.content}'
                            for m in event.messages
                            for p in m.parts
                            if isinstance(p, UserPromptPart)
                        )

            result = await agent.run('go', event_stream_handler=handler)
            seen.extend(
                f'message:{p.content}'
                for m in result.all_messages()
                for p in m.parts
                if isinstance(p, UserPromptPart) and p.content != 'go'
            )
            return seen

        async with running_task_context(absurd) as ctx:
            first = await observe()
        async with reenter_running_task(absurd, ctx.task_id):
            replayed = await observe()

        assert first == replayed == ['event:tool', 'enqueued:note from the tool', 'message:note from the tool']
        assert calls['calls'] == 1

    async def test_file_items_and_file_shaped_data_round_trip_through_replay(self, absurd: AsyncAbsurd) -> None:
        calls = {'calls': 0}
        toolset = FunctionToolset(id='tools')

        @toolset.tool_plain
        def lookup() -> list[object]:
            calls['calls'] += 1
            return [ImageUrl('https://example.com/cat.png'), dict(_FILE_SHAPED)]

        agent = Agent(
            _tool_calling_model(ToolCallPart('lookup')),
            name='files',
            toolsets=[toolset],
            capabilities=[AbsurdDurability()],
        )

        async with running_task_context(absurd) as ctx:
            first = await agent.run('go')
        [content] = _tool_return_contents(first.all_messages())
        # A file item never equals a dict, so comparing with the expected list also checks each item's type.
        assert content == [ImageUrl('https://example.com/cat.png'), _FILE_SHAPED]
        # The record of the file items goes with the result, so it is stored under the reserved key.
        stored = await checkpoints(absurd, ctx.task_id)
        assert tool_result(stored['files__function_toolset__tools.call_tool:lookup']) == snapshot(
            {
                '__pydantic_ai_harness_absurd_tool_result__': {
                    'result': [
                        {
                            'url': 'https://example.com/cat.png',
                            'force_download': False,
                            'vendor_metadata': None,
                            'kind': 'image-url',
                            'media_type': 'image/png',
                            'identifier': '750ff4',
                        },
                        {'kind': 'image-url', 'url': 'https://example.com/chart.png', 'media_type': 'image/png'},
                    ],
                    'kind': 'tool_return',
                    'content_file_digests': ['099f7312342c54fb6b8188c9bd203d651565113cbca9327543667cfb6f7f5672'],
                }
            }
        )
        async with reenter_running_task(absurd, ctx.task_id):
            second = await agent.run('go')

        [replayed] = _tool_return_contents(second.all_messages())
        assert replayed == content
        assert calls['calls'] == 1

    async def test_file_item_in_dict_with_tool_return_kind_round_trips_through_replay(
        self, absurd: AsyncAbsurd
    ) -> None:
        calls = {'calls': 0}
        toolset = FunctionToolset(id='tools')

        @toolset.tool_plain
        def lookup() -> dict[str, object]:
            calls['calls'] += 1
            return {'kind': 'tool-return', 'rows': [ImageUrl('https://example.com/cat.png')]}

        agent = Agent(
            _tool_calling_model(ToolCallPart('lookup')),
            name='files',
            toolsets=[toolset],
            capabilities=[AbsurdDurability()],
        )

        async with running_task_context(absurd) as ctx:
            first = await agent.run('go')
        async with reenter_running_task(absurd, ctx.task_id):
            second = await agent.run('go')

        expected = {'kind': 'tool-return', 'rows': [ImageUrl('https://example.com/cat.png')]}
        replayed = _tool_return_contents(second.all_messages())
        assert replayed == _tool_return_contents(first.all_messages()) == [expected]
        assert calls['calls'] == 1

    @pytest.mark.parametrize(
        'stored',
        [[_FILE_SHAPED], {'kind': 'tool-return', 'rows': [_FILE_SHAPED]}],
        ids=['list', 'tool-return-kind'],
    )
    async def test_raw_checkpoint_without_file_record_loads_file_shaped_data_as_data(
        self, absurd: AsyncAbsurd, stored: JsonValue
    ) -> None:
        calls = {'calls': 0}
        toolset = FunctionToolset(id='tools')

        # Served from the checkpoint, so the tool never runs.
        @toolset.tool_plain
        def lookup() -> object:  # pragma: no cover
            calls['calls'] += 1
            return []

        agent = Agent(
            _tool_calling_model(ToolCallPart('lookup')),
            name='files',
            toolsets=[toolset],
            capabilities=[AbsurdDurability()],
        )

        async def raw_checkpoint() -> JsonValue:
            # As an earlier version stored a tool result holding a file item: raw, without the record of its files,
            # so it can't be told apart from data shaped like a file item. A dict shaped like a serialized `ToolReturn`
            # loads through its own branch, so both are covered.
            return stored

        async with running_task_context(absurd) as ctx:
            await ctx.step('files__function_toolset__tools.call_tool:lookup', raw_checkpoint)
        async with reenter_running_task(absurd, ctx.task_id):
            result = await agent.run('go')

        [content] = _tool_return_contents(result.all_messages())
        assert content == stored
        assert calls['calls'] == 0


class TestCrashMidRun:
    async def test_model_step_served_from_checkpoint_while_failed_tool_reruns(self, absurd: AsyncAbsurd) -> None:
        # The model step completes and is checkpointed, then a tool raises a real (non-`ModelRetry`)
        # error that fails the attempt. On retry the model step is served from its checkpoint while
        # the tool re-runs.
        model_calls = {'calls': 0}
        tool_attempts = {'calls': 0}
        toolset = FunctionToolset(id='tools')

        @toolset.tool_plain
        def flaky() -> str:
            tool_attempts['calls'] += 1
            if tool_attempts['calls'] == 1:
                raise RuntimeError('worker died mid-tool')
            return 'recovered'

        model = _tool_calling_model(ToolCallPart('flaky'), counter=model_calls)
        agent = Agent(model, name='crash', toolsets=[toolset], capabilities=[AbsurdDurability()])

        async with running_task_context(absurd) as ctx:
            with pytest.raises(RuntimeError, match='worker died mid-tool'):
                await agent.run('go')
        assert list(await checkpoints(absurd, ctx.task_id)) == ['crash__model.request']
        async with reenter_running_task(absurd, ctx.task_id):
            result = await agent.run('go')

        assert result.output == 'done'
        assert model_calls['calls'] == tool_attempts['calls'] == 2
        assert list(await checkpoints(absurd, ctx.task_id)) == [
            'crash__model.request',
            'crash__function_toolset__tools.call_tool:flaky',
            'crash__model.request#2',
        ]


class TestStepNames:
    async def test_string_default_model_gets_unsuffixed_step_name(self, absurd: AsyncAbsurd) -> None:
        agent = Agent('test', name='strdef', capabilities=[AbsurdDurability()])
        async with running_task_context(absurd) as ctx:
            await agent.run('hi')
        assert list(await checkpoints(absurd, ctx.task_id)) == ['strdef__model.request']

    async def test_two_runs_in_one_task_disambiguate_by_encounter_order(self, absurd: AsyncAbsurd) -> None:
        counter = {'calls': 0}
        agent = Agent(_make_model(counter), name='a', capabilities=[AbsurdDurability()])

        async with running_task_context(absurd) as ctx:
            await agent.run('hi')
            await agent.run('hi again')
        assert list(await checkpoints(absurd, ctx.task_id)) == ['a__model.request', 'a__model.request#2']
        async with reenter_running_task(absurd, ctx.task_id):
            await agent.run('hi')
            await agent.run('hi again')

        assert counter['calls'] == 2


class TestParallelExecutionMode:
    async def test_concurrent_calls_keep_their_own_steps_whatever_order_they_start_in(
        self, absurd: AsyncAbsurd
    ) -> None:
        # Absurd numbers a step name's occurrences as they start. Here `r2` starts its step first, and on replay `r1`
        # does; each call's steps are named after it, so each still gets its own result
        # (https://github.com/pydantic/pydantic-ai/issues/14500).
        toolset = FunctionToolset(id='tools')

        @toolset.tool_plain
        async def record(marker: str) -> str:
            return marker

        order = StartSecondCallFirst()
        agent = Agent(
            _tool_calling_model(
                ToolCallPart('record', {'marker': 'first'}, 'r1'), ToolCallPart('record', {'marker': 'second'}, 'r2')
            ),
            name='par',
            toolsets=[toolset],
            capabilities=[order, AbsurdDurability(parallel_execution_mode='parallel_ordered_events')],
        )
        step = 'par__function_toolset__tools.call_tool:record'

        async with running_task_context(absurd) as ctx:
            first = await agent.run('go')
        stored = await checkpoints(absurd, ctx.task_id)
        # Each call's step is named after its own unit, so neither is the other's first occurrence.
        assert sorted(
            str(tool_result(state)) for name, state in stored.items() if name.startswith(f'{step}.unit-')
        ) == [
            'first',
            'second',
        ]
        order.delay = False
        async with reenter_running_task(absurd, ctx.task_id):
            second = await agent.run('go')

        def returned(messages: list[ModelMessage]) -> list[tuple[str, object]]:
            return [(p.tool_call_id, p.content) for m in messages for p in m.parts if isinstance(p, ToolReturnPart)]

        assert returned(second.all_messages()) == returned(first.all_messages()) == [('r1', 'first'), ('r2', 'second')]

    async def test_background_tools_are_refused_when_tools_run_concurrently(self, absurd: AsyncAbsurd) -> None:
        # Suspending ends the run, which would cancel a background task and lose its result
        # (https://github.com/pydantic/pydantic-ai/issues/14493), so the run refuses before its first request.
        requests = {'calls': 0}
        agent = Agent(
            _tool_calling_model(ToolCallPart('research', {}), counter=requests),
            name='bg',
            capabilities=[AbsurdDurability(parallel_execution_mode='parallel_ordered_events'), BackgroundTools()],
        )

        @agent.tool_plain(metadata={'background': True})
        async def research() -> str:
            return 'findings'  # pragma: no cover

        async with running_task_context(absurd) as ctx:
            with pytest.raises(UserError) as error:
                await agent.run('go')
        assert requests == {'calls': 0}
        assert await checkpoints(absurd, ctx.task_id) == {}
        assert str(error.value) == snapshot(
            "`BackgroundTools` cannot run 'research' in the background under Absurd with tools running concurrently: "
            'suspending the run ends it, which would cancel background tasks and lose their results. Use the '
            "engine's default `parallel_execution_mode='sequential'`, where background tools run in the foreground."
        )


class TestMcpSessions:
    async def test_replay_opens_no_mcp_session(self, absurd: AsyncAbsurd) -> None:
        # The wrapper does not enter the server itself, so a replay served entirely from checkpoints
        # never connects to it.
        from tests.durable_exec.counting_mcp import counting_mcp_server

        server, counts = counting_mcp_server(instructions='Echo things.')
        agent = Agent(
            _tool_calling_model(ToolCallPart('echo', {'text': 'hi'})),
            name='echo',
            toolsets=[MCPToolset[object](server, id='echo', include_instructions=True)],
            capabilities=[AbsurdDurability()],
        )
        async with running_task_context(absurd) as ctx:
            await agent.run('go')
        after_first_run = dict(counts)
        async with reenter_running_task(absurd, ctx.task_id):
            result = await agent.run('go')

        assert result.output == 'done'
        assert counts == after_first_run
        # The replayed run gets the server's instructions from their checkpoint.
        requests = [m for m in result.all_messages() if isinstance(m, ModelRequest)]
        assert requests[0].instructions is not None and 'Echo things.' in requests[0].instructions


class TestCheckpointFormat:
    async def test_stream_checkpoint_replays(self, absurd: AsyncAbsurd) -> None:
        counter = {'calls': 0}
        agent = Agent(_make_model(counter), name='gold', capabilities=[AbsurdDurability()])
        # Pins the `{response, events}` payload shape of a stream checkpoint.
        payload: JsonValue = {
            'response': {
                'parts': [{'content': 'from-checkpoint', 'part_kind': 'text'}],
                'model_name': 'fn',
                'kind': 'response',
            },
            'events': [
                {'index': 0, 'part': {'content': 'from-checkpoint', 'part_kind': 'text'}, 'event_kind': 'part_start'}
            ],
        }

        async def write() -> JsonValue:
            return payload

        async with running_task_context(absurd) as ctx:
            await ctx.step('gold__model.request_stream', write)
        async with reenter_running_task(absurd, ctx.task_id):
            async with agent.run_stream('hi') as result:
                assert await result.get_output() == 'from-checkpoint'

        assert counter['calls'] == 0


class TestDynamicToolset:
    async def test_tool_call_is_checkpointed(self, absurd: AsyncAbsurd) -> None:
        tool_calls = {'calls': 0}
        agent = Agent(
            _tool_calling_model(ToolCallPart('greet', {'name': 'ada'})),
            name='d',
            toolsets=[_dynamic_toolset(tool_calls, id='dyn')],
            capabilities=[AbsurdDurability()],
        )

        async with running_task_context(absurd) as ctx:
            first = await agent.run('greet ada')
        assert list(await checkpoints(absurd, ctx.task_id)) == snapshot(
            [
                'd__dynamic_toolset__dyn.get_tools',
                'd__model.request',
                'd__dynamic_toolset__dyn.call_tool:greet',
                'd__dynamic_toolset__dyn.get_tools#2',
                'd__model.request#2',
            ]
        )
        async with reenter_running_task(absurd, ctx.task_id):
            second = await agent.run('greet ada')

        assert first.output == second.output == 'done'
        assert tool_calls['calls'] == 1

    async def test_dynamic_capability_tool_call_is_checkpointed(self, absurd: AsyncAbsurd) -> None:
        # The capability's tools reach the run through a `DynamicToolset` the capability contributes.
        tool_calls = {'calls': 0}
        agent = Agent(
            _tool_calling_model(ToolCallPart('greet', {'name': 'ada'})),
            name='d',
            capabilities=[
                DynamicCapability(lambda ctx: Toolset(_greet_toolset(tool_calls)), id='greeter'),
                AbsurdDurability(),
            ],
        )

        async with running_task_context(absurd) as ctx:
            first = await agent.run('greet ada')
        assert list(await checkpoints(absurd, ctx.task_id)) == snapshot(
            [
                'd__dynamic_toolset__greeter.get_tools',
                'd__model.request',
                'd__dynamic_toolset__greeter.call_tool:greet',
                'd__dynamic_toolset__greeter.get_tools#2',
                'd__model.request#2',
            ]
        )
        async with reenter_running_task(absurd, ctx.task_id):
            second = await agent.run('greet ada')

        assert first.output == second.output == 'done'
        assert tool_calls['calls'] == 1

    async def test_toolset_decorated_after_construction_rejected_inside_task(self, absurd: AsyncAbsurd) -> None:
        agent = Agent(_make_model(), name='decorated', capabilities=[AbsurdDurability()])

        @agent.toolset(id='decorated-tools')
        def build(ctx: RunContext[object]) -> FunctionToolset[object]:  # pragma: no cover
            return FunctionToolset[object](id='inner')

        async with running_task_context(absurd):
            with pytest.raises(UserError, match=_RUNTIME_TOOLSET_ERROR):
                await agent.run('hi')


class TestCodeMode:
    async def test_tool_call_inside_run_code_is_checkpointed(self, absurd: AsyncAbsurd) -> None:
        pytest.importorskip('pydantic_monty')
        from pydantic_ai_harness import CodeMode

        calls = {'calls': 0}
        toolset = FunctionToolset(id='tools')

        @toolset.tool_plain
        def search(query: str) -> str:
            calls['calls'] += 1
            return f'results for {query}'

        def model_fn(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
            for part in (p for m in messages for p in m.parts):
                if isinstance(part, ToolReturnPart) and part.tool_name == 'run_code':
                    return ModelResponse(parts=[TextPart(content=f'done: {part.content}')])
            code = "result = await search(query='x')\nresult"
            return ModelResponse(parts=[ToolCallPart('run_code', {'code': code}, 'tc1')])

        agent = Agent(
            FunctionModel(model_fn), name='composed', toolsets=[toolset], capabilities=[CodeMode(), AbsurdDurability()]
        )

        async with running_task_context(absurd) as ctx:
            first = await agent.run('go')
        stored = await checkpoints(absurd, ctx.task_id)
        assert tool_result(stored['composed__function_toolset__tools.call_tool:search']) == 'results for x'
        async with reenter_running_task(absurd, ctx.task_id):
            second = await agent.run('go')

        # The `run_code` body re-runs on replay, but its `search` call is served from the checkpoint.
        assert first.output == second.output == 'done: results for x'
        assert calls['calls'] == 1

    async def test_diverged_call_inside_run_code_fails_the_run(self, absurd: AsyncAbsurd) -> None:
        """A snippet that falls back from a failed call reaches the next call with other arguments on replay (#17749)."""
        pytest.importorskip('pydantic_monty')
        from pydantic_ai_harness import CodeMode

        toolset, multiplied, attempts = falling_back_toolset()
        agent = Agent(
            run_code_model(FALLBACK_CODE),
            name='fallback',
            toolsets=[toolset],
            capabilities=[CodeMode(), AbsurdDurability()],
        )

        attempts.append(1)
        async with running_task_context(absurd) as ctx:
            assert (await agent.run('go')).output == 'done: [11, 110]'
        attempts.append(2)
        async with reenter_running_task(absurd, ctx.task_id):
            with pytest.raises(ReplayDivergenceError, match='call_tool:multiply'):
                await agent.run('go')
        assert multiplied == [11]


def _unavailable(calls: list[int], failures: int) -> FunctionModel:
    """Fails its first `failures` requests with a transient error, then answers with the request's number."""

    def fn(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        calls.append(len(calls) + 1)
        if len(calls) <= failures:
            raise ModelUnavailableError('fn', 'unavailable')
        return ModelResponse(parts=[TextPart(content=f'answer {len(calls)}')])

    return FunctionModel(fn, model_name='fn')


async def _run_through_waits(
    absurd: AsyncAbsurd, monkeypatch: pytest.MonkeyPatch, body: Callable[[], Awaitable[None]]
) -> str:
    """Run `body`, which suspends, in a task, waking it until `body` returns, and return the task's id."""
    async with running_task_context(absurd) as ctx:
        with pytest.raises(SuspendTask):
            await body()
    now = datetime.now(UTC)
    for hours in range(1, 10):
        later = now + timedelta(hours=hours)
        monkeypatch.setattr(absurd_sdk, '_get_current_time', lambda later=later: later)
        async with wake_sleeping_task(absurd, ctx.task_id, later):
            try:
                await body()
                return ctx.task_id
            except SuspendTask:
                pass
    raise AssertionError('the task never stopped suspending')  # pragma: no cover


class _AppUnavailable(ModelUnavailableError):
    """An application's own model error, which can't be saved: only Pydantic AI's own classes are rebuilt."""


class TestRetryOnModelErrors:
    """`RetryOnModelErrors` has one budget for the task: a failed request is saved, so no replay sends it again."""

    async def test_resumes_and_task_retries_share_one_budget(
        self, absurd: AsyncAbsurd, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        calls: list[int] = []
        agent = Agent(
            _unavailable(calls, failures=100),
            name='budget',
            capabilities=[AbsurdDurability(), RetryOnModelErrors(max_attempts=3, initial_delay=30)],
        )

        async def body() -> None:
            with pytest.raises(ModelUnavailableError):
                await agent.run('hi')

        task_id = await _run_through_waits(absurd, monkeypatch, body)
        async with reenter_running_task(absurd, task_id):
            await body()

        assert calls == [1, 2, 3]

    async def test_task_retry_after_the_run_replays_the_answer(
        self, absurd: AsyncAbsurd, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        calls: list[int] = []
        outputs: list[str] = []
        agent = Agent(
            _unavailable(calls, failures=2),
            name='answered',
            capabilities=[AbsurdDurability(), RetryOnModelErrors(max_attempts=3, initial_delay=30)],
        )

        async def body() -> None:
            outputs.append((await agent.run('hi')).output)

        task_id = await _run_through_waits(absurd, monkeypatch, body)
        async with reenter_running_task(absurd, task_id):
            await body()

        assert calls == [1, 2, 3]
        assert outputs == ['answer 3', 'answer 3']

    async def test_retry_after_is_waited_by_the_capability_alone(
        self, absurd: AsyncAbsurd, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """No `.retry_after` step is saved, so the model is requested `max_attempts` times in all."""
        calls: list[int] = []

        def fn(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
            calls.append(len(calls) + 1)
            raise ModelHTTPError.for_category(ModelRateLimitError, status_code=429, model_name='fn', retry_after=20.0)

        agent = Agent(
            FunctionModel(fn, model_name='fn'),
            name='limited',
            capabilities=[AbsurdDurability(), RetryOnModelErrors(max_attempts=3)],
        )

        async def body() -> None:
            with pytest.raises(ModelRateLimitError):
                await agent.run('hi')

        task_id = await _run_through_waits(absurd, monkeypatch, body)

        assert calls == [1, 2, 3]
        assert not [name for name in await checkpoints(absurd, task_id) if '.retry_after' in name]

    async def test_a_retry_after_past_max_delay_is_not_waited_or_sent_again(self, absurd: AsyncAbsurd) -> None:
        calls: list[int] = []

        def fn(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
            calls.append(len(calls) + 1)
            raise ModelHTTPError.for_category(ModelRateLimitError, status_code=429, model_name='fn', retry_after=60.0)

        agent = Agent(
            FunctionModel(fn, model_name='fn'),
            name='too_long',
            capabilities=[AbsurdDurability(), RetryOnModelErrors(max_attempts=3, max_delay=30)],
        )

        async def run() -> None:
            # A wait would suspend the task here instead of raising the error.
            with pytest.raises(ModelRateLimitError):
                await agent.run('hi')

        async with running_task_context(absurd) as ctx:
            await run()
        async with reenter_running_task(absurd, ctx.task_id):
            await run()

        assert calls == [1]
        assert not [name for name in await checkpoints(absurd, ctx.task_id) if '.retry_after' in name]

    async def test_without_the_capability_a_task_retry_sends_the_request_again(self, absurd: AsyncAbsurd) -> None:
        calls: list[int] = []
        agent = Agent(_unavailable(calls, failures=1), name='plain', capabilities=[AbsurdDurability()])

        async with running_task_context(absurd) as ctx:
            with pytest.raises(ModelUnavailableError):
                await agent.run('hi')
        async with reenter_running_task(absurd, ctx.task_id):
            assert (await agent.run('hi')).output == 'answer 2'

        assert calls == [1, 2]

    async def test_a_capability_added_for_the_run_shares_the_budget(self, absurd: AsyncAbsurd) -> None:
        calls: list[int] = []
        agent = Agent(_unavailable(calls, failures=100), name='per_run', capabilities=[AbsurdDurability()])

        async def run() -> None:
            with pytest.raises(ModelUnavailableError):
                await agent.run('hi', capabilities=[RetryOnModelErrors(max_attempts=2, initial_delay=0)])

        async with running_task_context(absurd) as ctx:
            await run()
        async with reenter_running_task(absurd, ctx.task_id):
            await run()

        assert calls == [1, 2]

    async def test_an_error_that_cannot_be_saved_is_sent_again(self, absurd: AsyncAbsurd) -> None:
        calls: list[int] = []

        def fn(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
            calls.append(len(calls) + 1)
            if len(calls) == 1:
                raise _AppUnavailable('fn', 'unavailable')
            return ModelResponse(parts=[TextPart(content='answered')])

        agent = Agent(
            FunctionModel(fn, model_name='fn'),
            name='unsaved',
            capabilities=[AbsurdDurability(), RetryOnModelErrors(max_attempts=1)],
        )

        async with running_task_context(absurd) as ctx:
            with pytest.raises(_AppUnavailable):
                await agent.run('hi')
        async with reenter_running_task(absurd, ctx.task_id):
            assert (await agent.run('hi')).output == 'answered'

        assert calls == [1, 2]

    async def test_failed_attempt_timing_survives_a_replay(
        self, absurd: AsyncAbsurd, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        offset = 0
        real_perf_counter_ns = _model_request_attempts.perf_counter_ns
        monkeypatch.setattr(_model_request_attempts, 'perf_counter_ns', lambda: real_perf_counter_ns() + offset)
        calls: list[int] = []

        async def fn(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
            nonlocal offset
            calls.append(len(calls) + 1)
            if len(calls) == 1:
                # The attempt takes time on its clock, which a replay that re-measured it wouldn't reproduce.
                offset += 50_000_000
                raise ModelUnavailableError('fn', 'unavailable')
            return ModelResponse(parts=[TextPart(content='answered')])

        agent = Agent(
            FunctionModel(fn, model_name='fn'),
            name='timed',
            capabilities=[AbsurdDurability(), RetryOnModelErrors(initial_delay=0)],
        )

        async def run() -> list[tuple[str, datetime, timedelta]]:
            result = await agent.run('hi')
            return [(a.kind, a.timestamp, a.duration) for a in result.response.failed_attempts or []]

        async with running_task_context(absurd) as ctx:
            first = await run()
        async with reenter_running_task(absurd, ctx.task_id):
            replayed = await run()

        assert [kind for kind, _, _ in first] == ['retry']
        assert first[0][2] >= timedelta(seconds=0.05)
        assert replayed == first
        assert calls == [1, 2]

    async def test_a_saved_retry_after_wait_still_replays(self, absurd: AsyncAbsurd) -> None:
        """A task saved before failed requests were holds a wait record, which the run reads as it did."""
        calls: list[int] = []
        agent = Agent(
            _unavailable(calls, failures=0), name='old', capabilities=[AbsurdDurability(), RetryOnModelErrors()]
        )

        async def waited() -> JsonValue:
            return {'__pydantic_ai_harness_retry_after__': 0.0}

        async with running_task_context(absurd) as ctx:
            await ctx.step('old__model.request', waited)
        async with reenter_running_task(absurd, ctx.task_id):
            assert (await agent.run('hi')).output == 'answer 1'

        assert calls == [1]


class TestDurableSleep:
    async def test_wait_suspends_the_task_and_recovery_does_not_wait_again(
        self, absurd: AsyncAbsurd, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Each wait between polls of a background job is an Absurd sleep, which suspends the task and keeps the job.

        Once Absurd's clock has passed the wake time, the woken run replays the requests from their checkpoints, passes
        the recorded sleeps straight away, and continues the same job, until it's ready.
        """
        model = BackgroundJobModel(delay=60, checks=2)
        agent = Agent(model, name='a', capabilities=[AbsurdDurability()])

        async with running_task_context(absurd) as ctx:
            with pytest.raises(SuspendTask):
                await agent.run('go')
        assert list(await checkpoints(absurd, ctx.task_id)) == ['a__model.request', 'a__sleep']
        assert (model.requests, model.cancelled) == (1, [])

        later = datetime.now(UTC) + timedelta(hours=1)
        monkeypatch.setattr(absurd_sdk, '_get_current_time', lambda: later)
        async with wake_sleeping_task(absurd, ctx.task_id, later):
            with pytest.raises(SuspendTask):
                await agent.run('go')
        assert list(await checkpoints(absurd, ctx.task_id)) == [
            'a__model.request',
            'a__sleep',
            'a__model.request#2',
            'a__sleep#2',
        ]
        assert (model.requests, model.cancelled) == (2, [])

        latest = later + timedelta(hours=1)
        monkeypatch.setattr(absurd_sdk, '_get_current_time', lambda: latest)
        async with wake_sleeping_task(absurd, ctx.task_id, latest):
            result = await agent.run('go')

        assert result.output == 'ready'
        assert (model.requests, model.cancelled) == (3, [])
        assert list(await checkpoints(absurd, ctx.task_id)) == [
            'a__model.request',
            'a__sleep',
            'a__model.request#2',
            'a__sleep#2',
            'a__model.request#3',
        ]


class TestRetryAfter:
    async def test_model_step_waits_retry_after_and_runs_again(self, absurd: AsyncAbsurd) -> None:
        """The failed attempt is checkpointed, the task sleeps the wait, and the model step runs again; a replay
        serves both from the checkpoints."""
        counter = {'calls': 0}
        # A wait that has already passed, so the sleep doesn't suspend the task.
        agent = Agent(rate_limited_once(counter, 0.0), name='limited', capabilities=[AbsurdDurability()])

        async with running_task_context(absurd, 'limited') as ctx:
            assert (await agent.run('hi')).output == 'ok'
        stored = await checkpoints(absurd, ctx.task_id)
        assert list(stored) == [
            'limited__model.request',
            'limited__model.request.retry_after',
            'limited__model.request#2',
        ]
        assert stored['limited__model.request'] == {'__pydantic_ai_harness_retry_after__': 0.0}

        async with reenter_running_task(absurd, ctx.task_id):
            assert (await agent.run('hi')).output == 'ok'
        assert counter['calls'] == 2

    @pytest.mark.parametrize(
        ('retry_after', 'wait'),
        [
            pytest.param(30.0, 30.0, id='retry-after'),
            # Without a `RetryStrategy`, the wait is capped at a minute.
            pytest.param(120.0, 60.0, id='capped-at-a-minute'),
        ],
    )
    async def test_model_step_wait_suspends_the_task(
        self, absurd: AsyncAbsurd, retry_after: float, wait: float
    ) -> None:
        counter = {'calls': 0}
        agent = Agent(rate_limited_once(counter, retry_after), name='suspended', capabilities=[AbsurdDurability()])

        async with running_task_context(absurd, 'suspended') as ctx:
            with pytest.raises(SuspendTask):
                await agent.run('hi')
        stored = await checkpoints(absurd, ctx.task_id)
        assert list(stored) == ['suspended__model.request', 'suspended__model.request.retry_after']
        assert stored['suspended__model.request'] == {'__pydantic_ai_harness_retry_after__': wait}
        assert counter['calls'] == 1

    @pytest.mark.parametrize(
        ('retry_strategy', 'retry_after', 'wait'),
        [
            # A strategy that waits five minutes, longer than a minute: a shorter `retry_after` is waited as asked...
            pytest.param({'kind': 'fixed', 'base_seconds': 300}, 200.0, 200.0, id='fixed-retry-after'),
            # ...and a longer one is capped at the strategy's own delay.
            pytest.param({'kind': 'fixed', 'base_seconds': 300}, 1000.0, 300.0, id='fixed-capped'),
            # Absurd's default `fixed` delay is a minute.
            pytest.param({'kind': 'fixed'}, 120.0, 60.0, id='fixed-default'),
            # A strategy that doesn't wait, or waits less than a minute, still lets the wait run to a minute.
            pytest.param({'kind': 'none'}, 120.0, 60.0, id='none'),
            pytest.param({'kind': 'exponential'}, 120.0, 60.0, id='exponential-default'),
            # The first attempt's exponential delay is `base_seconds`...
            pytest.param({'kind': 'exponential', 'base_seconds': 100, 'factor': 3}, 1000.0, 100.0, id='exponential'),
            # ...capped at `max_seconds`.
            pytest.param(
                {'kind': 'exponential', 'base_seconds': 1000, 'max_seconds': 200},
                1000.0,
                200.0,
                id='exponential-max-seconds',
            ),
        ],
    )
    async def test_model_step_wait_is_capped_at_the_retry_strategys_delay(
        self, absurd: AsyncAbsurd, retry_strategy: RetryStrategy, retry_after: float, wait: float
    ) -> None:
        """A wait is capped at the delay the task's strategy would wait before its next attempt, or a minute."""
        counter = {'calls': 0}
        agent = Agent(rate_limited_once(counter, retry_after), name='capped', capabilities=[AbsurdDurability()])

        async with running_task_context(absurd, 'capped', retry_strategy=retry_strategy) as ctx:
            with pytest.raises(SuspendTask):
                await agent.run('hi')
        stored = await checkpoints(absurd, ctx.task_id)
        assert stored['capped__model.request'] == {'__pydantic_ai_harness_retry_after__': wait}

    @pytest.mark.parametrize(
        ('retry_after', 'max_attempts'),
        [pytest.param(5.0, 1, id='no-attempts-left'), pytest.param(None, 2, id='no-retry-after')],
    )
    async def test_model_error_fails_the_run_without_a_wait(
        self, absurd: AsyncAbsurd, retry_after: float | None, max_attempts: int
    ) -> None:
        """A model error that asks for no wait, or comes with no attempts left, fails the run for Absurd's task retry."""

        def fn(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
            raise ModelHTTPError.for_category(
                ModelRateLimitError, status_code=429, model_name='fn', retry_after=retry_after
            )

        agent = Agent(FunctionModel(fn, model_name='fn'), name='failing', capabilities=[AbsurdDurability()])

        async with running_task_context(absurd, 'failing', max_attempts=max_attempts) as ctx:
            with pytest.raises(ModelRateLimitError):
                await agent.run('hi')
        assert await checkpoints(absurd, ctx.task_id) == {}

    async def test_task_without_an_attempt_limit_waits_as_often_as_asked(self, absurd: AsyncAbsurd) -> None:
        calls: list[int] = []

        def fn(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
            calls.append(len(calls))
            if len(calls) <= 2:
                raise ModelHTTPError.for_category(
                    ModelRateLimitError, status_code=429, model_name='fn', retry_after=0.0
                )
            return ModelResponse(parts=[TextPart(content='ok')])

        agent = Agent(FunctionModel(fn, model_name='fn'), name='unlimited', capabilities=[AbsurdDurability()])

        async with running_task_context(absurd, 'unlimited', max_attempts=None) as ctx:
            assert (await agent.run('hi')).output == 'ok'
        assert len(calls) == 3
        stored = await checkpoints(absurd, ctx.task_id)
        assert list(stored) == [
            'unlimited__model.request',
            'unlimited__model.request.retry_after',
            'unlimited__model.request#2',
            'unlimited__model.request.retry_after#2',
            'unlimited__model.request#3',
        ]


class TestExecutionAttempt:
    """A model request streamed again reports a higher `execution_attempt`.

    These run against real Absurd tasks. There is no provider traffic to record: a `FunctionModel` fails its stream
    on purpose, the one thing that makes the engine run the request again.
    """

    @staticmethod
    def _agent(model: FunctionModel, origins: list[ModelResponseOrigin | None]) -> Agent[None, str]:
        async def handler(run_ctx: RunContext[None], stream: AsyncIterable[AgentStreamEvent]) -> None:
            async for event in stream:
                if isinstance(event, PartStartEvent):
                    origins.append(event.origin)

        return Agent(
            model, name='attempts', deps_type=type(None), capabilities=[AbsurdDurability(event_stream_handler=handler)]
        )

    @staticmethod
    def _assert_later_execution(origins: list[ModelResponseOrigin | None]) -> None:
        first, second = origins
        assert first is not None and second is not None
        assert (first.execution_attempt, second.execution_attempt) == (1, 2)
        assert first.response_id == second.response_id
        assert second.supersedes(first)

    async def test_retried_task_streams_a_later_execution(self, absurd: AsyncAbsurd) -> None:
        origins: list[ModelResponseOrigin | None] = []
        agent = self._agent(streaming_then_failing_once(RuntimeError('connection lost')), origins)

        async with running_task_context(absurd, 'attempts') as ctx:
            with pytest.raises(RuntimeError, match='connection lost'):
                await agent.run('hi')
        async with reenter_running_task(absurd, ctx.task_id):
            assert (await agent.run('hi')).output == 'Hello'

        self._assert_later_execution(origins)

    async def test_retry_after_wait_streams_a_later_execution(self, absurd: AsyncAbsurd) -> None:
        origins: list[ModelResponseOrigin | None] = []
        error = ModelHTTPError.for_category(ModelRateLimitError, status_code=429, model_name='fn', retry_after=0.0)
        agent = self._agent(streaming_then_failing_once(error), origins)

        # A wait that has already passed, so the sleep doesn't suspend the task.
        async with running_task_context(absurd, 'attempts'):
            assert (await agent.run('hi')).output == 'Hello'

        self._assert_later_execution(origins)


@pytest.mark.parametrize('mode', ['sequential', 'parallel_ordered_events'])
async def test_in_flight_is_refused(
    absurd: AsyncAbsurd, mode: Literal['sequential', 'parallel_ordered_events']
) -> None:
    """Absurd identifies each step by the order it starts in, so either mode refuses."""
    errors: list[str] = []

    class StartsWork(AbstractCapability[None]):
        async def before_run(self, ctx: RunContext[None]) -> None:
            with pytest.raises(UserError) as exc_info:
                _ = ctx.in_flight
            errors.append(str(exc_info.value))

    agent = Agent(
        FunctionModel(lambda messages, info: ModelResponse(parts=[TextPart('done')])),
        name='in_flight',
        deps_type=type(None),
        capabilities=[StartsWork(), AbsurdDurability(parallel_execution_mode=mode)],
    )

    async with running_task_context(absurd):
        assert (await agent.run('go')).output == 'done'

    assert errors == [IN_FLIGHT_REFUSALS[mode]]


IN_FLIGHT_REFUSALS = {
    'sequential': '`ctx.in_flight` is not supported in Absurd runs yet: Absurd identifies each recorded step by the order it starts in, so on recovery work running alongside the run could start its steps in a different order and read the recorded result of another step (see https://github.com/pydantic/pydantic-ai/issues/16537). Run the work in the tool call itself instead.',
    'parallel_ordered_events': '`ctx.in_flight` is not supported in Absurd runs yet: Absurd identifies each recorded step by the order it starts in, so on recovery work running alongside the run could start its steps in a different order and read the recorded result of another step (see https://github.com/pydantic/pydantic-ai/issues/16537). Run the work in the tool call itself instead.',
}


async def test_a_parallel_input_guard_runs_in_a_unit_of_its_own(absurd: AsyncAbsurd) -> None:
    """A parallel input guard's steps are named after its unit, so they're numbered apart from the model request's."""

    async def allow(prompt: str) -> GuardrailResult:
        return GuardrailResult.allow()

    agent = Agent(
        _make_model(text='done'),
        name='guarded',
        capabilities=[InputGuardrail(guard=allow, parallel=True, id='guard'), AbsurdDurability()],
    )
    async with running_task_context(absurd) as ctx:
        assert (await agent.run('go')).output == 'done'
    guard, request = sorted(await checkpoints(absurd, ctx.task_id))
    assert guard.startswith('guarded__capability__guard.guard.unit-')
    assert request == 'guarded__model.request'


@dataclass
class _AsksReplayPatch(AbstractCapability[None]):
    """Asks whether the run takes a patched path as it starts, as code that adds steps behind a patch would.

    `asks=False` stands in for the code before the patch, which never asked. `declared=True` declares the patch in
    `replay_patches` and asks it in `for_run`, as `Coder`'s bundled `Skills` does.
    """

    asks: bool = True
    answers: list[bool] | None = None
    declared: bool = False

    def durable_traits(self) -> DurableTraits:
        return DurableTraits(replay_patches=('tests:replay_patch',) if self.asks and self.declared else ())

    async def before_run(self, ctx: RunContext[None]) -> None:
        if not self.declared:
            await self._ask(ctx)

    async def for_run(self, ctx: RunContext[None]) -> AbstractCapability[None]:
        if self.declared:
            await self._ask(ctx)
        return self

    async def _ask(self, ctx: RunContext[None]) -> None:
        if self.asks:
            assert self.answers is not None
            self.answers.append(await replay_patched(ctx, 'tests:replay_patch'))


async def _answer_done(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
    """Async, so the run calls it on the event loop.

    A sync function runs on an AnyIO worker thread, whose work item keeps the attempt's copied context until the
    thread gets round to dropping it. That's after the run has its result, so it can outlast the run (#19288).
    """
    return ModelResponse(parts=[TextPart('done')])


def _replay_patch_agent(capability: _AsksReplayPatch) -> Agent[None, str]:
    return Agent(
        FunctionModel(_answer_done, model_name='fn'),
        name='patched',
        deps_type=type(None),
        capabilities=[capability, AbsurdDurability()],
    )


@pytest.mark.parametrize('declared', [False, True], ids=['asked in before_run', 'declared in replay_patches'])
@pytest.mark.parametrize(
    'started_with_patch', [True, False], ids=['started with the patch', 'recorded before the patch']
)
async def test_replay_patch_answers_from_a_recorded_marker(
    absurd: AsyncAbsurd, started_with_patch: bool, declared: bool
) -> None:
    """A task recorded before the patch replays with `False`; one started with it records `True` and replays it.

    The task recorded before the patch has its model request checkpointed ahead of where the replay asks, so the
    replay keeps the old path. Either answer is recorded under the patch's own step name, which shifts no other step.
    """
    answers: list[bool] = []
    capability = _AsksReplayPatch(asks=started_with_patch, answers=answers, declared=declared)
    agent = _replay_patch_agent(capability)

    async with running_task_context(absurd, 'patched', max_attempts=3) as ctx:
        assert (await agent.run('go')).output == 'done'
    assert answers == ([True] if started_with_patch else [])

    capability.asks = True
    answers.clear()
    async with reenter_running_task(absurd, ctx.task_id):
        assert (await agent.run('go')).output == 'done'
    async with reenter_running_task(absurd, ctx.task_id):
        assert (await agent.run('go')).output == 'done'
    assert answers == [started_with_patch, started_with_patch]

    stored = await checkpoints(absurd, ctx.task_id)
    assert stored['pydantic_ai:patch:tests:replay_patch'] is started_with_patch
    assert 'pydantic_ai:patch:tests:replay_patch#2' not in stored


async def _drain_events(ctx: RunContext[None], stream: AsyncIterable[AgentStreamEvent]) -> None:
    async for _ in stream:
        pass


@pytest.mark.parametrize(
    'started_with_patch', [True, False], ids=['started with the patch', 'recorded before the patch']
)
async def test_model_fallback_judging_a_streamed_response_is_gated_by_a_patch(
    absurd: AsyncAbsurd, monkeypatch: pytest.MonkeyPatch, started_with_patch: bool
) -> None:
    """Only a task with the patch marker falls back from a streamed response `ModelFallback` rejected.

    A task recorded while `ModelFallback` accepted streamed responses as is has a later checkpoint behind its
    first model request, so the code after the upgrade must accept the response too, with the warning it gave then,
    and its replay must find no second attempt. A task with nothing recorded after the response takes the patch.
    Faking `replay_patched` off stands in for the code before the upgrade, which never asked it.
    """
    agent = Agent(
        FunctionModel(stream_function=always_announce, model_name='announcing'),
        name='fallback',
        deps_type=type(None),
        capabilities=[
            ModelFallback('answering', fallback_on=is_announcement),
            AbsurdDurability(
                event_stream_handler=_drain_events,
                models={'answering': FunctionModel(stream_function=answer, model_name='answering')},
            ),
        ],
    )
    expected = ANSWER if started_with_patch else ANNOUNCEMENT
    marker = 'pydantic_ai:patch:pydantic_ai:model_fallback_judges_streamed_responses'
    unjudged = nullcontext() if started_with_patch else pytest.warns(UserWarning, match='are not applied')

    async def before_the_patch(ctx: RunContext[None], patch_id: str) -> bool:
        return False

    async def two_runs() -> list[str]:
        # The second run checkpoints a step after the first's model request, where a replay of a task that
        # accepted the response finds it when it asks, as a tool call or a later request would be.
        return [(await agent.run('go')).output, (await agent.run('go')).output]

    async with running_task_context(absurd, 'patched', max_attempts=3) as ctx:
        with monkeypatch.context() as first_run:
            if not started_with_patch:
                first_run.setattr(patches, 'replay_patched', before_the_patch)
            with unjudged:
                assert await two_runs() == [expected, expected]
    recorded = await checkpoints(absurd, ctx.task_id)
    assert (marker in recorded) == started_with_patch

    async with reenter_running_task(absurd, ctx.task_id):
        with unjudged:
            assert await two_runs() == [expected, expected]
    stored = await checkpoints(absurd, ctx.task_id)
    assert list(stored)[: len(recorded)] == list(recorded)
    assert stored[marker] is started_with_patch


async def test_replay_patch_answer_is_shared_by_the_runs_in_an_attempt(absurd: AsyncAbsurd) -> None:
    """The first run to ask records the answer; later runs in the same attempt get it without another step."""
    answers: list[bool] = []
    agent = _replay_patch_agent(_AsksReplayPatch(answers=answers))

    async with running_task_context(absurd, 'patched') as ctx:
        assert (await agent.run('go')).output == 'done'
        assert (await agent.run('go')).output == 'done'

    assert answers == [True, True]
    assert [name for name in await checkpoints(absurd, ctx.task_id) if name.startswith('pydantic_ai:patch:')] == [
        'pydantic_ai:patch:tests:replay_patch'
    ]


async def test_replay_patch_is_applied_outside_a_task() -> None:
    """Outside a task nothing replays the run, so the patch applies without a marker."""
    answers: list[bool] = []
    assert (await _replay_patch_agent(_AsksReplayPatch(answers=answers)).run('go')).output == 'done'
    assert answers == [True]


async def test_replay_patch_reads_the_sdk_attributes_it_relies_on(absurd: AsyncAbsurd) -> None:
    """`AbsurdDurability._patched` reads two private attributes of `absurd_sdk.AsyncTaskContext`.

    If an `absurd_sdk` release renames them, this fails before a task in flight across an upgrade replays wrong.
    """
    async with running_task_context(absurd) as ctx:
        await ctx.step('first', _answer_one)
        cache: dict[str, JsonValue] = ctx._checkpoint_cache  # pyright: ignore[reportPrivateUsage]
        counter: dict[str, int] = ctx._step_name_counter  # pyright: ignore[reportPrivateUsage]
        assert (cache, counter) == ({'first': 1}, {'first': 1})


async def _answer_one() -> JsonValue:
    return 1


async def test_replay_patch_applies_after_steps_the_attempt_reached(absurd: AsyncAbsurd) -> None:
    """Checkpoints this attempt already reached, numbered ones included, aren't ahead of it, so the patch applies."""
    quiet = Agent(
        FunctionModel(lambda messages, info: ModelResponse(parts=[TextPart('done')]), model_name='fn'),
        name='quiet',
        capabilities=[AbsurdDurability()],
    )
    answers: list[bool] = []

    async with running_task_context(absurd, 'patched') as ctx:
        await quiet.run('go')
        await quiet.run('go')
        assert (await _replay_patch_agent(_AsksReplayPatch(answers=answers)).run('go')).output == 'done'

    assert answers == [True]
    assert list(await checkpoints(absurd, ctx.task_id))[:3] == [
        'quiet__model.request',
        'quiet__model.request#2',
        'pydantic_ai:patch:tests:replay_patch',
    ]


async def test_replay_patch_counts_a_step_named_like_an_occurrence_as_reached(absurd: AsyncAbsurd) -> None:
    """A step whose own name ends in `#<n>` that the attempt reached isn't ahead of it, so the patch applies."""
    answers: list[bool] = []

    async with running_task_context(absurd, 'patched') as ctx:
        await ctx.step('lookup#1', _answer_one)
        assert (await _replay_patch_agent(_AsksReplayPatch(answers=answers)).run('go')).output == 'done'

    assert answers == [True]


async def test_replay_patch_keeps_a_step_named_like_a_first_occurrence_pending(absurd: AsyncAbsurd) -> None:
    """Absurd never names a step `name#1`, so a recorded `lookup#1` is only reached by a step of that exact name."""
    answers: list[bool] = []
    async with running_task_context(absurd, 'patched') as ctx:
        await ctx.step('lookup#1', _answer_one)
        await ctx.step('lookup', _answer_one)
    async with reenter_running_task(absurd, ctx.task_id) as retry:
        await retry.step('lookup', _answer_one)
        assert (await _replay_patch_agent(_AsksReplayPatch(answers=answers)).run('go')).output == 'done'

    assert answers == [False]


async def test_replay_patch_asked_concurrently_records_one_marker(absurd: AsyncAbsurd) -> None:
    """Runs that ask at once in an attempt wait for one recorded answer, rather than recording a marker each."""
    answers: list[bool] = []
    agent = _replay_patch_agent(_AsksReplayPatch(answers=answers))
    async with running_task_context(absurd, 'patched') as ctx:
        await asyncio.gather(agent.run('go'), agent.run('go'))

    assert answers == [True, True]
    stored = await checkpoints(absurd, ctx.task_id)
    assert [name for name in stored if name.startswith('pydantic_ai:patch:')] == [
        'pydantic_ai:patch:tests:replay_patch'
    ]


def _who_holds(alive: weakref.ref[AsyncTaskContext]) -> str:  # pragma: no cover
    """What keeps the object `alive` points at alive, as chains of referrers six levels deep, for a failure message.

    `test_replay_patch_answer_lets_the_attempt_go` fails now and then with the attempt's task context still alive
    (#19288), and doesn't fail when repeated on its own, so the failure says what held it. The suite freezes the
    objects that existed before each test (`tests/gc_isolation.py`), and `gc.get_referrers()` doesn't see frozen
    objects, so only holders created during this test are reported. Six levels reach past the containers a context
    variable's value sits in (HAMT node, HAMT, `Context`) to the `Task` or `Handle` that holds them.
    """
    skipped: set[int] = set()
    lines: list[str] = []

    def describe(ref: object) -> str:
        if inspect.isframe(ref):
            return f'frame {ref.f_code.co_qualname} ({ref.f_code.co_filename}:{ref.f_lineno})'
        try:
            text = repr(ref)[:160]
        except Exception as error:
            # One bad `__repr__` mustn't replace the report with an unrelated traceback.
            text = f'<repr failed: {error!r}>'
        return f'{type(ref).__qualname__}: {text}'

    def walk(target: object, depth: int, indent: str) -> None:
        referrers = gc.get_referrers(target)
        skipped.add(id(referrers))
        for ref in referrers:
            if id(ref) in skipped or (inspect.isframe(ref) and ref.f_code.co_name in {'walk', '_who_holds'}):
                continue
            if len(lines) >= 200:
                # Deep enough to reach a `Task` behind a context, so bounded in breadth instead.
                return
            lines.append(f'{indent}{describe(ref)}')
            if depth > 1:
                skipped.add(id(ref))
                walk(ref, depth - 1, indent + '  ')

    # Dereferenced here rather than by the caller, so the test's own frame isn't one of the holders reported.
    if (target := alive()) is None:
        return "The attempt's task context was freed after the check, so it was released late rather than leaked"
    walk(target, 6, '')
    if len(lines) >= 200:
        lines.append('... (cut at 200 referrers)')
    if not lines:
        return (
            "The attempt's task context is still alive, with no referrer visible to `gc.get_referrers()`: its holder "
            'was created before this test and is frozen by tests/gc_isolation.py, or is not tracked by gc (see #19288)'
        )
    return "The attempt's task context is still alive, held by:\n" + '\n'.join(lines)


async def test_replay_patch_answer_lets_the_attempt_go(absurd: AsyncAbsurd) -> None:
    """Once recorded, the answer replaces the recording, which would keep the attempt's task context alive."""
    answers: list[bool] = []
    agent = _replay_patch_agent(_AsksReplayPatch(answers=answers))

    async def ask_in_an_attempt() -> weakref.ref[AsyncTaskContext]:
        async with running_task_context(absurd, 'patched') as ctx:
            await agent.run('go')
            return weakref.ref(ctx)

    attempt = await ask_in_an_attempt()
    await asyncio.sleep(0)
    gc.collect()
    assert answers == [True]
    if attempt() is not None:  # pragma: no cover
        pytest.fail(_who_holds(attempt))


async def test_replay_patch_recording_that_failed_fails_the_attempt(
    absurd: AsyncAbsurd, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A failed recording isn't recorded again in the attempt, where it could take a second marker's place.

    Later asks in the attempt fail too, and the task's next attempt records the answer under the marker's own name.
    """
    answers: list[bool] = []
    agent = _replay_patch_agent(_AsksReplayPatch(answers=answers))
    async with running_task_context(absurd, 'patched') as ctx:
        step = ctx.step

        async def unavailable(name: str, fn: Callable[[], Awaitable[JsonValue]]) -> JsonValue:
            raise ConnectionError('database unavailable')

        monkeypatch.setattr(ctx, 'step', unavailable)
        with pytest.raises(ConnectionError, match='database unavailable'):
            await agent.run('go')
        monkeypatch.setattr(ctx, 'step', step)
        with pytest.raises(RuntimeError, match="replay patch 'tests:replay_patch' failed earlier in this attempt"):
            await agent.run('go')
    async with reenter_running_task(absurd, ctx.task_id):
        assert (await agent.run('go')).output == 'done'

    assert answers == [True]
    assert [name for name in await checkpoints(absurd, ctx.task_id) if name.startswith('pydantic_ai:patch:')] == [
        'pydantic_ai:patch:tests:replay_patch'
    ]
