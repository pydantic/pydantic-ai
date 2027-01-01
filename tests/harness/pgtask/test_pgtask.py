"""`PGTaskDurability` against a real pgtask schema on PostgreSQL.

Each test runs its agent inside a task worked by a real pgtask `Worker` (`_task.run_in_task`); a
replay is pgtask's own retry after a simulated crash, so step naming, occurrence numbering and
checkpoint storage are pgtask's.
"""

from __future__ import annotations

import gc
import weakref
from collections.abc import AsyncIterable, AsyncIterator, Callable
from typing import Literal, Self

import pytest
from pydantic import BaseModel, Field, ValidationError

pytest.importorskip('pgtask')
pytest.importorskip('fastmcp')

from fastmcp import FastMCP
from inline_snapshot import snapshot
from logfire.testing import CaptureLogfire
from opentelemetry.trace import StatusCode
from pgtask import Task, get_current_task

from pydantic_ai import Agent, Tool, ToolReturn
from pydantic_ai.capabilities import (
    AbstractCapability,
    Capability,
    Instrumentation,
    ValidatedToolArgs,
    WrapToolExecuteHandler,
    durable_operation,
)
from pydantic_ai.exceptions import (
    ModelHTTPError,
    ModelRateLimitError,
    ModelRetry,
    PydanticAIDeprecationWarning,
    RunCancelled,
    ToolFailed,
    UserError,
)
from pydantic_ai.mcp import MCPToolset
from pydantic_ai.messages import (
    AgentStreamEvent,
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
)
from pydantic_ai.models.function import AgentInfo, DeltaToolCall, DeltaToolCalls, FunctionModel
from pydantic_ai.models.instrumented import InstrumentationSettings
from pydantic_ai.models.test import TestModel
from pydantic_ai.run import AgentRunResult, AgentRunResultEvent
from pydantic_ai.tools import RunContext, ToolDefinition
from pydantic_ai.toolsets import AbstractToolset, DynamicToolset, ExternalToolset, FunctionToolset
from pydantic_ai_harness import BackgroundTools
from pydantic_ai_harness.guardrails import GuardrailResult, InputGuardrail
from pydantic_ai_harness.pgtask import CheckpointDecodeError, PGTaskDurability, ReplayDivergenceError
from pydantic_ai_harness.pgtask._context import _occurrences  # pyright: ignore[reportPrivateUsage]
from tests.durable_exec.counting_mcp import counting_mcp_server
from tests.harness._rate_limited_model import rate_limited_once, streaming_then_failing_once
from tests.harness.dynamic_workflow._concurrent_sub_agents import EXPECTED, build_orchestrator, summarize_model

from ...conftest import try_import
from .._background_job import BackgroundJobModel, StreamedBackgroundJobModel
from .._replay_divergence_cases import FALLBACK_CODE, falling_back_toolset, lookup_agents, run_code_model
from .._tool_calls import StartSecondCallFirst
from ._task import PGTaskDatabase, checkpoints, run_in_task, tool_result

with try_import() as code_mode_available:
    from pydantic_ai_harness import CodeMode

# The error a pgtask run suspends with, through the public engine spec.
_TASK_SUSPENDED = PGTaskDurability().engine_spec.control_flow_error_types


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

    return FunctionModel(fn, model_name='fn')


class _Query(BaseModel):
    term: str


class _QueryWithDefaults(BaseModel):
    term: str
    limit: int = 10
    tags: list[str] = Field(default_factory=list[str])


def _with_query(query: _Query) -> str:
    return 'ok'


def _with_query_with_defaults(query: _QueryWithDefaults) -> str:  # pragma: no cover
    return 'ok'


def _with_limit(limit: int = 10) -> str:
    return 'ok'


def _with_higher_limit(limit: int = 20) -> str:  # pragma: no cover
    return 'ok'


def _search(**kwargs: object) -> str:
    return 'ok'


# A tool whose arguments aren't validated against a signature: they're what the caller sent.
_SCHEMA_ONLY: Tool[object] = Tool[object].from_schema(
    _search,
    name='lookup',
    description=None,
    json_schema={'type': 'object', 'properties': {'query': {'type': 'string'}, 'limit': {'type': 'integer'}}},
)


def _lookup(function: Callable[..., str]) -> Tool[object]:
    return Tool[object](function, name='lookup')


# A tool as one deploy and the next define it, the arguments each deploy's model calls it with, and whether the
# replay diverges from the recorded call.
_REPLAYS: dict[str, tuple[Tool[object], dict[str, object], Tool[object], dict[str, object] | None, bool]] = {
    'nested-default-added': (
        _lookup(_with_query),
        {'query': {'term': 'a'}},
        _lookup(_with_query_with_defaults),
        None,
        False,
    ),
    'default-changed': (_lookup(_with_limit), {}, _lookup(_with_higher_limit), None, False),
    'value-changed': (
        _lookup(_with_query),
        {'query': {'term': 'a'}},
        _lookup(_with_query),
        {'query': {'term': 'b'}},
        True,
    ),
    'zero-for-false': (_lookup(_with_limit), {'limit': False}, _lookup(_with_limit), {'limit': 0}, True),
    'schema-only-argument-added': (_SCHEMA_ONLY, {'query': 'x'}, _SCHEMA_ONLY, {'query': 'x', 'limit': 5}, True),
}


def _late_toolset(calls: dict[str, int]) -> FunctionToolset[object]:
    toolset = FunctionToolset[object](id='late')

    @toolset.tool_plain
    def late() -> str:
        calls['calls'] += 1
        return 'late result'

    return toolset


def _dynamic_toolset(tool_calls: dict[str, int], *, id: str | None) -> DynamicToolset[object]:
    def build(ctx: RunContext[object]) -> FunctionToolset[object]:
        inner: FunctionToolset[object] = FunctionToolset(id='inner')

        @inner.tool_plain
        def greet(name: str) -> str:
            tool_calls['calls'] += 1
            return f'hi {name}'

        return inner

    return DynamicToolset(build, id=id)


class _EnterCountingToolset(FunctionToolset[object]):
    """A toolset of one tool that counts how often a run enters it."""

    def __init__(self) -> None:
        super().__init__(id='billing-tools')
        self.enters = 0

        @self.tool_plain
        def invoice_status() -> str:
            return 'Invoice paid.'

    async def __aenter__(self) -> Self:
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


_RUNTIME_TOOLSET_ERROR = 'cannot be added at runtime with pgtask'


class TestConstruction:
    def test_engine_spec_declares_how_task_code_runs(self) -> None:
        """Task code replays against its checkpoints on an ordinary loop.

        Not a VCR test: the spec is a static declaration that involves no provider request for a cassette to cover.
        """
        spec = PGTaskDurability.engine_spec
        assert (spec.replays_orchestrator_code, spec.thread_wakeable_loop) == (True, True)
        assert spec._records_unit_failures is False  # pyright: ignore[reportPrivateUsage]
        assert spec._records_concurrent_units is False  # pyright: ignore[reportPrivateUsage]

    async def test_requires_name(self) -> None:
        with pytest.raises(UserError, match='unique `name`'):
            Agent(_make_model(), capabilities=[PGTaskDurability()])

    async def test_requires_model(self) -> None:
        with pytest.raises(UserError, match='needs to have a `model`'):
            Agent(name='a', capabilities=[PGTaskDurability()])

    async def test_reserved_default_model_id_raises(self) -> None:
        with pytest.raises(UserError, match="'default' is reserved"):
            Agent(_make_model(), name='a', capabilities=[PGTaskDurability(models={'default': _make_model()})])

    @pytest.mark.parametrize('kind', ['function', 'mcp', 'dynamic'])
    async def test_leaf_toolset_without_id_raises(self, kind: str) -> None:
        toolsets: dict[str, AbstractToolset[object]] = {
            'function': FunctionToolset[object](),
            'mcp': MCPToolset[object](FastMCP(name='calc')),
            'dynamic': _dynamic_toolset({'calls': 0}, id=None),
        }
        with pytest.raises(UserError, match='need to have a unique `id`'):
            Agent(_make_model(), name='a', toolsets=[toolsets[kind]], capabilities=[PGTaskDurability()])

    async def test_duplicate_toolset_id_raises(self) -> None:
        toolsets = [FunctionToolset[object](id='tools'), FunctionToolset[object](id='tools')]
        with pytest.raises(UserError, match='same `id`'):
            Agent(_make_model(), name='a', toolsets=toolsets, capabilities=[PGTaskDurability()])

    async def test_name_from_capability(self) -> None:
        agent = Agent(_make_model(), capabilities=[PGTaskDurability(name='custom')])
        bound = PGTaskDurability.from_agent(agent)
        assert bound is not None
        assert bound.name == 'custom'

    async def test_from_agent_without_capability_returns_none(self) -> None:
        assert PGTaskDurability.from_agent(Agent(_make_model(), name='a')) is None

    async def test_a_second_engine_is_refused(self) -> None:
        with pytest.raises(UserError, match='can have only one durable execution engine'):
            Agent(_make_model(), name='a', capabilities=[PGTaskDurability(), PGTaskDurability()])

    async def test_construction_external_toolset_passes_through_unwrapped(self) -> None:
        external = ExternalToolset[object](tool_defs=[])
        agent = Agent(_make_model(), name='a', toolsets=[external], capabilities=[PGTaskDurability()])
        assert any(t is external for t in agent.toolsets)


class TestOutsideTask:
    async def test_run_is_transparent(self) -> None:
        counter = {'calls': 0}
        agent = Agent(_make_model(counter), name='a', capabilities=[PGTaskDurability()])
        result = await agent.run('hi')
        assert result.output == 'ok'
        assert counter['calls'] == 1

    async def test_override_toolsets_respected(self) -> None:
        calls = {'calls': 0}
        agent: Agent[object, str] = Agent(
            _tool_calling_model(ToolCallPart('late')), name='a', capabilities=[PGTaskDurability()]
        )
        with agent.override(toolsets=[_late_toolset(calls)]):
            result = await agent.run('hi')
        assert result.output == 'done'
        assert calls['calls'] == 1

    async def test_override_tools_respected(self) -> None:
        # The overriding toolset shares the agent's own toolset id, and must not be swapped for its wrapper.
        calls = {'calls': 0}

        def late() -> str:
            calls['calls'] += 1
            return 'late result'

        agent: Agent[object, str] = Agent(
            _tool_calling_model(ToolCallPart('late')), name='a', capabilities=[PGTaskDurability()]
        )
        with agent.override(tools=[late]):
            result = await agent.run('hi')
        assert result.output == 'done'
        assert calls['calls'] == 1


class TestReplay:
    async def test_model_response_served_from_checkpoint(self, pgtask_db: PGTaskDatabase) -> None:
        counter = {'calls': 0}
        agent = Agent(_make_model(counter), name='crash', capabilities=[PGTaskDurability()])
        outputs: list[str] = []

        async def body(attempt: int) -> None:
            outputs.append((await agent.run('hi')).output)

        task_id = await run_in_task(pgtask_db, body, attempts=2)

        assert outputs == ['ok', 'ok']
        assert counter['calls'] == 1
        assert list(await checkpoints(pgtask_db, task_id)) == [('crash__model.request', 0)]

    async def test_run_identity_is_stable_across_attempts(self, pgtask_db: PGTaskDatabase) -> None:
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
            FunctionModel(fn, model_name='fn'), name='a', toolsets=[toolset], capabilities=[PGTaskDurability()]
        )
        results: list[AgentRunResult[str]] = []
        others: list[AgentRunResult[str]] = []

        async def body(attempt: int) -> None:
            try:
                results.append(await agent.run('hi'))
            except RuntimeError:
                assert attempt == 1
            others.append(await agent.run('hi'))

        await run_in_task(pgtask_db, body, attempts=2)

        [result] = results
        other, replayed_other = others
        assert seen == [(result.run_id, result.conversation_id), (other.run_id, other.conversation_id)]
        assert (replayed_other.run_id, replayed_other.conversation_id) == (other.run_id, other.conversation_id)
        assert other.run_id != result.run_id

    async def test_run_inside_a_step_does_not_shift_later_run_ids(self, pgtask_db: PGTaskDatabase) -> None:
        # The sub-agent run inside the tool step doesn't happen again when the step replays.
        sub_agent = Agent(_make_model(), name='sub', capabilities=[PGTaskDurability()])
        toolset = FunctionToolset[object](id='tools')

        @toolset.tool_plain
        async def delegate() -> str:
            return (await sub_agent.run('hi')).output

        agent = Agent(
            _tool_calling_model(ToolCallPart('delegate')),
            name='a',
            toolsets=[toolset],
            capabilities=[PGTaskDurability()],
        )
        run_ids: list[str] = []

        async def body(attempt: int) -> None:
            await agent.run('hi')
            run_ids.append((await sub_agent.run('hi')).run_id)

        await run_in_task(pgtask_db, body, attempts=2)

        first, replayed = run_ids
        assert replayed == first

    async def test_function_tool_runs_once(self, pgtask_db: PGTaskDatabase) -> None:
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
            capabilities=[PGTaskDurability()],
        )
        outputs: list[str] = []

        async def body(attempt: int) -> None:
            outputs.append((await agent.run('charge it')).output)

        task_id = await run_in_task(pgtask_db, body, attempts=2)

        assert outputs == ['done', 'done']
        assert tool_calls['calls'] == 1
        stored = await checkpoints(pgtask_db, task_id)
        assert tool_result(stored[('billing__function_toolset__tools.call_tool:charge_card', 0)]) == snapshot(
            {'result': 'charged 42', 'kind': 'tool_return'}
        )

    async def test_agent_level_tool_step_name_is_normalized(self, pgtask_db: PGTaskDatabase) -> None:
        # Tools registered with `@agent.tool_plain` live on the agent's own toolset, whose id is the
        # literal `<agent>`: a step name pgtask rejects unless it is normalized.
        tool_calls = {'calls': 0}
        agent: Agent[object, str] = Agent(
            _tool_calling_model(ToolCallPart('charge_card')), name='billing', capabilities=[PGTaskDurability()]
        )

        @agent.tool_plain
        def charge_card() -> str:
            tool_calls['calls'] += 1
            return 'charged'

        async def body(attempt: int) -> None:
            assert (await agent.run('charge it')).output == 'done'

        task_id = await run_in_task(pgtask_db, body, attempts=2)

        assert tool_calls['calls'] == 1
        assert ('billing__function_toolset___agent_.call_tool:charge_card', 0) in await checkpoints(pgtask_db, task_id)

    async def test_capability_owned_toolset_is_durable(self, pgtask_db: PGTaskDatabase) -> None:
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
            capabilities=[DemoCapability(), PGTaskDurability()],
        )

        async def body(attempt: int) -> None:
            assert (await agent.run('charge it')).output == 'done'

        await run_in_task(pgtask_db, body, attempts=2)
        assert tool_calls['calls'] == 1

    async def test_deferred_capability_toolset_is_entered_only_once_loaded(self, pgtask_db: PGTaskDatabase) -> None:
        toolset = _EnterCountingToolset()
        billing = Capability[object](id='billing', description='Billing.', toolsets=[toolset], defer_loading=True)
        quiet: Agent[object, str] = Agent(
            _make_model(text='Nothing to bill.'), name='quiet', capabilities=[billing, PGTaskDurability()]
        )
        loading: Agent[object, str] = Agent(
            FunctionModel(_load_then_invoice_model), name='loading', capabilities=[billing, PGTaskDurability()]
        )

        async def run_quiet(attempt: int) -> None:
            assert (await quiet.run('Was my invoice paid?')).output == 'Nothing to bill.'

        async def run_loading(attempt: int) -> None:
            assert (await loading.run('Was my invoice paid?')).output == 'Invoice paid.'

        await run_in_task(pgtask_db, run_quiet)
        assert toolset.enters == 0
        await run_in_task(pgtask_db, run_loading)
        assert toolset.enters == 1

    async def test_a_load_that_fails_to_connect_fails_the_attempt_and_the_retry_loads(
        self, pgtask_db: PGTaskDatabase
    ) -> None:
        """pgtask records no failure a retry could fix, so a failed load can't reach the model as a retry.

        Otherwise the task's retry could connect and take the success branch against the model responses recorded
        for the failure.
        """
        billing = _billing_connecting_on_second_try()
        agent: Agent[object, str] = Agent(
            FunctionModel(_load_then_invoice_model), name='loading', capabilities=[billing, PGTaskDurability()]
        )
        results: list[AgentRunResult[str]] = []

        async def body(attempt: int) -> None:
            if attempt == 1:
                with pytest.raises(RuntimeError, match="Couldn't load capability 'billing'") as exc_info:
                    await agent.run('Was my invoice paid?')
                raise exc_info.value
            results.append(await agent.run('Was my invoice paid?'))

        await run_in_task(pgtask_db, body, attempts=2)

        [result] = results
        assert result.output == 'Invoice paid.'
        assert _load_outcomes(result.all_messages()) == ['success']

    async def test_dynamic_toolset_is_durable(self, pgtask_db: PGTaskDatabase) -> None:
        tool_calls = {'calls': 0}
        agent = Agent(
            _tool_calling_model(ToolCallPart('greet', {'name': 'ada'})),
            name='d',
            toolsets=[_dynamic_toolset(tool_calls, id='dyn')],
            capabilities=[PGTaskDurability()],
        )

        async def body(attempt: int) -> None:
            assert (await agent.run('greet ada')).output == 'done'

        task_id = await run_in_task(pgtask_db, body, attempts=2)

        assert tool_calls['calls'] == 1
        assert list(await checkpoints(pgtask_db, task_id)) == snapshot(
            [
                ('d__dynamic_toolset__dyn.get_tools', 0),
                ('d__model.request', 0),
                ('d__dynamic_toolset__dyn.call_tool:greet', 0),
                ('d__dynamic_toolset__dyn.get_tools', 1),
                ('d__model.request', 1),
            ]
        )

    async def test_run_held_dynamic_toolset_is_entered_once_per_run(self, pgtask_db: PGTaskDatabase) -> None:
        # pgtask runs its steps in the worker's own process, so they reuse the `per_run_step=False` toolset the run
        # resolved and entered once, as on DBOS and Prefect, instead of each building and entering their own.
        counts = {'factory': 0, 'enter': 0}

        class CountingToolset(FunctionToolset[object]):
            async def __aenter__(self) -> Self:
                counts['enter'] += 1
                return await super().__aenter__()

        def build(ctx: RunContext[object]) -> FunctionToolset[object]:
            counts['factory'] += 1
            inner = CountingToolset(id='inner')

            @inner.tool_plain
            def greet(name: str) -> str:
                return f'hi {name}'

            return inner

        agent = Agent(
            _tool_calling_model(ToolCallPart('greet', {'name': 'ada'})),
            name='held',
            toolsets=[DynamicToolset(build, per_run_step=False, id='dyn')],
            capabilities=[PGTaskDurability()],
        )

        async def body(attempt: int) -> None:
            assert (await agent.run('greet ada')).output == 'done'

        await run_in_task(pgtask_db, body)
        assert counts == {'factory': 1, 'enter': 1}

    async def test_registered_model_selected_per_run(self, pgtask_db: PGTaskDatabase) -> None:
        # The selected model checkpoints under its own id-scoped step name, and a replay serves it.
        primary = {'calls': 0}
        cheap = {'calls': 0}
        agent = Agent(
            _make_model(primary, text='primary'),
            name='a',
            capabilities=[PGTaskDurability(models={'cheap': _make_model(cheap, text='cheap')})],
        )
        outputs: list[str] = []

        async def body(attempt: int) -> None:
            outputs.append((await agent.run('hi')).output)
            outputs.append((await agent.run('hi', model='cheap')).output)

        task_id = await run_in_task(pgtask_db, body, attempts=2)

        assert outputs == ['primary', 'cheap'] * 2
        assert primary['calls'] == cheap['calls'] == 1
        assert list(await checkpoints(pgtask_db, task_id)) == [('a__model.request', 0), ('a__model.request.cheap', 0)]

    async def test_diverged_replay_fails_the_run(self, pgtask_db: PGTaskDatabase) -> None:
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
            capabilities=[PGTaskDurability(models={'v2': _tool_calling_model(b, a)})],
        )

        async def body(attempt: int) -> None:
            if attempt == 1:
                first = await agent.run('go')
                assert {
                    p.tool_call_id: p.content
                    for m in first.all_messages()
                    for p in m.parts
                    if isinstance(p, ToolReturnPart)
                } == {
                    'lookup_a': 'A',
                    'lookup_b': 'B',
                }
                return
            with pytest.raises(ReplayDivergenceError, match='call_tool:lookup'):
                await agent.run('go', model='v2')

        await run_in_task(pgtask_db, body, attempts=2)
        assert lookups['calls'] == 2

    async def test_replay_after_adding_a_defaulted_parameter_serves_the_checkpoint(
        self, pgtask_db: PGTaskDatabase
    ) -> None:
        first, second, calls = lookup_agents(
            'defaults', PGTaskDurability(), _tool_calling_model(ToolCallPart('lookup', {'key': 'a'}, 'lookup_a'))
        )
        outputs: list[str] = []

        async def body(attempt: int) -> None:
            outputs.append((await (first if attempt == 1 else second).run('go')).output)

        await run_in_task(pgtask_db, body, attempts=2)
        assert outputs == ['done', 'done']
        assert calls == ['a']

    async def test_stored_arguments_are_hashed(self, pgtask_db: PGTaskDatabase) -> None:
        toolset = FunctionToolset[object](id='tools')

        @toolset.tool_plain
        def login(token: str) -> str:
            return 'ok'

        agent = Agent(
            _tool_calling_model(ToolCallPart('login', {'token': 'secret-value'}, 'c')),
            name='hashed',
            toolsets=[toolset],
            capabilities=[PGTaskDurability()],
        )

        async def body(attempt: int) -> None:
            await agent.run('go')

        stored = (await checkpoints(pgtask_db, await run_in_task(pgtask_db, body)))[
            ('hashed__function_toolset__tools.call_tool:login', 0)
        ]
        assert isinstance(stored, dict)
        assert stored['__pydantic_ai_harness_tool_args__'] == snapshot(
            '7a69915c03433dd16da96d18fa0f86760d6c4622a30575c4d2561a7e99e90910'
        )
        assert 'secret-value' not in repr(stored)

    @pytest.mark.parametrize('case', _REPLAYS)
    async def test_replay_compares_arguments_with_the_recorded_call(self, pgtask_db: PGTaskDatabase, case: str) -> None:
        """A replay diverges when the arguments as sent differ, not when the tool gains a field or changes a default."""
        before, before_args, after, after_args, diverges = _REPLAYS[case]
        tools = [FunctionToolset[object](id='tools'), FunctionToolset[object](id='tools')]
        for toolset, tool in zip(tools, (before, after)):
            toolset.add_tool(tool)
        replayed = _tool_calling_model(ToolCallPart('lookup', after_args or before_args, 'c'))
        agents = [
            Agent(
                _tool_calling_model(ToolCallPart('lookup', before_args, 'c')),
                name='schema',
                toolsets=[toolset],
                capabilities=[PGTaskDurability(models={'v2': replayed})],
            )
            for toolset in tools
        ]

        async def body(attempt: int) -> None:
            if attempt == 1:
                await agents[0].run('go')
            elif diverges:
                with pytest.raises(ReplayDivergenceError):
                    await agents[1].run('go', model='v2')
            else:
                await agents[1].run('go', model='v2')

        await run_in_task(pgtask_db, body, attempts=2)

    async def test_string_default_model_gets_unsuffixed_step_name(self, pgtask_db: PGTaskDatabase) -> None:
        agent = Agent('test', name='strdef', capabilities=[PGTaskDurability()])

        async def body(attempt: int) -> None:
            await agent.run('hi')

        task_id = await run_in_task(pgtask_db, body)
        assert list(await checkpoints(pgtask_db, task_id)) == [('strdef__model.request', 0)]

    async def test_two_runs_in_one_task_take_successive_occurrences(self, pgtask_db: PGTaskDatabase) -> None:
        counter = {'calls': 0}
        agent = Agent(_make_model(counter), name='a', capabilities=[PGTaskDurability()])

        async def body(attempt: int) -> None:
            await agent.run('hi')
            await agent.run('hi again')

        task_id = await run_in_task(pgtask_db, body, attempts=2)

        assert counter['calls'] == 2
        assert list(await checkpoints(pgtask_db, task_id)) == [('a__model.request', 0), ('a__model.request', 1)]

    async def test_same_toolset_instance_in_two_places_is_wrapped_once(self, pgtask_db: PGTaskDatabase) -> None:
        # Both mounts checkpoint through the one wrapper, so the two calls take successive occurrences
        # of the same step name.
        toolset = FunctionToolset[object](id='shared')

        @toolset.tool_plain
        def echo(value: str) -> str:
            return value

        agent = Agent(
            _tool_calling_model(ToolCallPart('a_echo', {'value': 'a'}), ToolCallPart('b_echo', {'value': 'b'})),
            name='a',
            toolsets=[toolset.prefixed('a'), toolset.prefixed('b')],
            capabilities=[PGTaskDurability()],
        )

        async def body(attempt: int) -> None:
            await agent.run('hi')

        task_id = await run_in_task(pgtask_db, body)

        step = 'a__function_toolset__shared.call_tool:echo'
        stored = await checkpoints(pgtask_db, task_id)
        assert [(tool_result(stored[(step, 0)]), tool_result(stored[(step, 1)]))] == [
            ({'result': 'a', 'kind': 'tool_return'}, {'result': 'b', 'kind': 'tool_return'})
        ]


class TestTaskLifetime:
    async def test_counters_are_dropped_with_their_task(self, pgtask_db: PGTaskDatabase) -> None:
        # Counters are keyed by `id(task)`, and Python reuses the id of a freed task for a later one, so
        # a counter left behind would make the later task's steps start past occurrence 0.
        agent = Agent(_make_model(), name='a', capabilities=[PGTaskDurability()])
        tasks: list[weakref.ref[Task]] = []
        keys: list[int] = []

        async def body(attempt: int) -> None:
            task = get_current_task()
            assert task is not None
            tasks.append(weakref.ref(task))
            await agent.run('hi')
            assert id(task) in _occurrences
            keys.append(id(task))

        await run_in_task(pgtask_db, body, attempts=2)
        gc.collect()

        assert len(tasks) == 2
        assert [ref() for ref in tasks] == [None, None]
        assert [key in _occurrences for key in keys] == [False, False]


class TestRuntimeToolsets:
    @pytest.mark.parametrize('kind', ['function', 'dynamic'])
    async def test_runtime_toolset_rejected(self, pgtask_db: PGTaskDatabase, kind: str) -> None:
        calls = {'calls': 0}
        late = _late_toolset(calls) if kind == 'function' else _dynamic_toolset(calls, id='late')
        agent: Agent[object, str] = Agent(_make_model(), name='a', capabilities=[PGTaskDurability()])

        async def body(attempt: int) -> None:
            with pytest.raises(UserError, match=_RUNTIME_TOOLSET_ERROR):
                await agent.run('hi', toolsets=[late])

        await run_in_task(pgtask_db, body)
        assert calls == {'calls': 0}

    async def test_realtime_session_rejected(self, pgtask_db: PGTaskDatabase) -> None:
        # Refused before the realtime model is resolved, so the provider is never contacted.
        agent: Agent[object, str] = Agent(_make_model(), name='a', capabilities=[PGTaskDurability()])

        async def body(attempt: int) -> None:
            with pytest.raises(UserError, match='Realtime sessions cannot run in pgtask task code'):
                async with agent.realtime('openai:gpt-realtime').session():
                    pass  # pragma: no cover

        await run_in_task(pgtask_db, body)

    async def test_override_toolsets_rejected(self, pgtask_db: PGTaskDatabase) -> None:
        calls = {'calls': 0}
        agent: Agent[object, str] = Agent(
            _tool_calling_model(ToolCallPart('late')), name='a', capabilities=[PGTaskDurability()]
        )

        async def body(attempt: int) -> None:
            with agent.override(toolsets=[_late_toolset(calls)]):
                with pytest.raises(UserError, match=_RUNTIME_TOOLSET_ERROR):
                    await agent.run('hi')

        await run_in_task(pgtask_db, body)
        assert calls['calls'] == 0

    async def test_override_tools_rejected(self, pgtask_db: PGTaskDatabase) -> None:
        # Rejected before it can run.
        def late() -> str:  # pragma: no cover
            return 'late result'

        agent: Agent[object, str] = Agent(
            _tool_calling_model(ToolCallPart('late')), name='a', capabilities=[PGTaskDurability()]
        )

        async def body(attempt: int) -> None:
            with agent.override(tools=[late]):
                with pytest.raises(UserError, match=_RUNTIME_TOOLSET_ERROR):
                    await agent.run('hi')

        await run_in_task(pgtask_db, body)

    async def test_still_rejected_alongside_capability_toolset(self, pgtask_db: PGTaskDatabase) -> None:
        # Skipping capability-owned wrappers must not let a genuine runtime toolset through.
        owned = FunctionToolset[object](id='owned')

        class DemoCapability(AbstractCapability[object]):
            def get_toolset(self) -> FunctionToolset[object]:
                return owned

        agent: Agent[object, str] = Agent(_make_model(), name='a', capabilities=[DemoCapability(), PGTaskDurability()])

        async def body(attempt: int) -> None:
            with pytest.raises(UserError, match=_RUNTIME_TOOLSET_ERROR):
                await agent.run('hi', toolsets=[_late_toolset({'calls': 0})])

        await run_in_task(pgtask_db, body)

    async def test_toolset_decorated_after_construction_rejected(self, pgtask_db: PGTaskDatabase) -> None:
        agent = Agent(_make_model(), name='decorated', capabilities=[PGTaskDurability()])

        @agent.toolset(id='decorated-tools')
        def build(ctx: RunContext[object]) -> FunctionToolset[object]:  # pragma: no cover
            return FunctionToolset[object](id='inner')

        async def body(attempt: int) -> None:
            with pytest.raises(UserError, match=_RUNTIME_TOOLSET_ERROR):
                await agent.run('hi')

        await run_in_task(pgtask_db, body)

    async def test_external_toolset_allowed(self, pgtask_db: PGTaskDatabase) -> None:
        agent: Agent[object, str] = Agent(_make_model(), name='a', capabilities=[PGTaskDurability()])

        async def body(attempt: int) -> None:
            assert (await agent.run('hi', toolsets=[ExternalToolset[object](tool_defs=[])])).output == 'ok'

        await run_in_task(pgtask_db, body)


class TestStreaming:
    async def test_event_stream_handler_receives_events(self, pgtask_db: PGTaskDatabase) -> None:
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
            capabilities=[PGTaskDurability(event_stream_handler=handler)],
        )

        async def body(attempt: int) -> None:
            assert (await agent.run('hi')).output == 'done'

        task_id = await run_in_task(pgtask_db, body)

        assert any(isinstance(e, PartStartEvent | PartDeltaEvent) for e in events)
        assert any(isinstance(e, FunctionToolCallEvent) for e in events)
        assert ('a__event_stream_handler', 0) in await checkpoints(pgtask_db, task_id)

    async def test_run_stream_events_replays(self, pgtask_db: PGTaskDatabase) -> None:
        counter = {'calls': 0}
        agent = Agent(_make_model(counter), name='a', capabilities=[PGTaskDurability()])
        runs: list[list[AgentStreamEvent | AgentRunResultEvent[str]]] = []

        async def body(attempt: int) -> None:
            async with agent.run_stream_events('hi') as stream:
                runs.append([event async for event in stream])

        await run_in_task(pgtask_db, body, attempts=2)

        first, replayed = runs
        assert any(isinstance(e, PartStartEvent) for e in first)
        assert replayed == first
        assert counter['calls'] == 1

    async def test_run_stream_replays_buffered_stream(self, pgtask_db: PGTaskDatabase) -> None:
        counter = {'calls': 0}
        agent = Agent(_make_model(counter), name='a', capabilities=[PGTaskDurability()])

        async def body(attempt: int) -> None:
            async with agent.run_stream('hi') as result:
                assert await result.get_output() == 'ok'

        task_id = await run_in_task(pgtask_db, body, attempts=2)

        assert counter['calls'] == 1
        assert list(await checkpoints(pgtask_db, task_id)) == [('a__model.request_stream', 0)]

    async def test_iter(self, pgtask_db: PGTaskDatabase) -> None:
        agent = Agent(_make_model(), name='a', capabilities=[PGTaskDurability()])

        async def body(attempt: int) -> None:
            async with agent.iter('hi') as run:
                async for _ in run:
                    pass
            assert run.result is not None
            assert run.result.output == 'ok'

        task_id = await run_in_task(pgtask_db, body)
        assert list(await checkpoints(pgtask_db, task_id)) == [('a__model.request', 0)]


class TestToolResults:
    @pytest.mark.parametrize(
        ('error', 'stored'),
        [
            (ModelRetry('nope, try again'), snapshot({'kind': 'model_retry', 'message': 'nope, try again'})),
            (ToolFailed('no such record'), snapshot({'kind': 'tool_failed', 'message': 'no such record'})),
            (
                RunCancelled('the sub-agent stopped'),
                snapshot({'kind': 'run_cancelled', 'message': 'the sub-agent stopped', 'timed_out': False}),
            ),
        ],
        ids=['model_retry', 'tool_failed', 'run_cancelled'],
    )
    async def test_failed_tool_result_is_checkpointed_and_replayed(
        self, pgtask_db: PGTaskDatabase, error: Exception, stored: object
    ) -> None:
        # A failure the model sees is stored like any other tool result, so a replay serves it
        # without running the tool again.
        model_calls = {'calls': 0}
        tool_calls = {'calls': 0}
        toolset = FunctionToolset[object](id='tools')

        @toolset.tool_plain
        def flaky() -> str:
            tool_calls['calls'] += 1
            raise error

        model = _tool_calling_model(ToolCallPart('flaky'), counter=model_calls)
        agent = Agent(model, name='retry', toolsets=[toolset], capabilities=[PGTaskDurability()])

        async def body(attempt: int) -> None:
            assert (await agent.run('go')).output == 'done'

        task_id = await run_in_task(pgtask_db, body, attempts=2)

        assert model_calls['calls'] == 2
        assert tool_calls['calls'] == 1
        step = ('retry__function_toolset__tools.call_tool:flaky', 0)
        assert tool_result((await checkpoints(pgtask_db, task_id))[step]) == stored

    async def test_tool_return_object_round_trips_through_replay(self, pgtask_db: PGTaskDatabase) -> None:
        toolset = FunctionToolset[object](id='tools')

        @toolset.tool_plain
        def lookup() -> ToolReturn:
            return ToolReturn(return_value='value', content='extra context', metadata={'source': 'db'})

        agent = Agent(
            _tool_calling_model(ToolCallPart('lookup')),
            name='tr',
            toolsets=[toolset],
            capabilities=[PGTaskDurability()],
        )
        returned: list[list[tuple[object, object]]] = []

        async def body(attempt: int) -> None:
            messages = (await agent.run('go')).all_messages()
            returned.append(
                [(p.content, p.metadata) for m in messages for p in m.parts if isinstance(p, ToolReturnPart)]
            )

        await run_in_task(pgtask_db, body, attempts=2)
        assert returned == [[('value', {'source': 'db'})]] * 2

    async def test_undecodable_tool_checkpoint_fails_the_run(self, pgtask_db: PGTaskDatabase) -> None:
        # A checkpoint that does not decode as a tool result must not read as bad model arguments:
        # the model would be asked to retry, and the retry would run the tool again.
        toolset = FunctionToolset[object](id='tools')

        @toolset.tool_plain
        # Never re-run: the stored checkpoint is used instead.
        def charge_card(amount: int) -> str:  # pragma: no cover
            return 'charged again'

        agent = Agent(
            _tool_calling_model(ToolCallPart('charge_card', {'amount': 42})),
            name='billing',
            toolsets=[toolset],
            capabilities=[PGTaskDurability()],
        )

        async def body(attempt: int) -> None:
            with pytest.raises(CheckpointDecodeError):
                await agent.run('charge it')

        await run_in_task(
            pgtask_db, body, seed={('billing__function_toolset__tools.call_tool:charge_card', 0): 'charged 42'}
        )


class TestCrashMidRun:
    async def test_model_step_served_from_checkpoint_while_failed_tool_reruns(self, pgtask_db: PGTaskDatabase) -> None:
        # The model step completes and is checkpointed, then a tool raises a real (non-`ModelRetry`)
        # error that fails the attempt. On retry the model step is served from its checkpoint while
        # the tool runs again.
        model_calls = {'calls': 0}
        tool_attempts = {'calls': 0}
        toolset = FunctionToolset[object](id='tools')

        @toolset.tool_plain
        def flaky() -> str:
            tool_attempts['calls'] += 1
            if tool_attempts['calls'] == 1:
                raise RuntimeError('worker died mid-tool')
            return 'recovered'

        model = _tool_calling_model(ToolCallPart('flaky'), counter=model_calls)
        agent = Agent(model, name='crash', toolsets=[toolset], capabilities=[PGTaskDurability()])

        async def body(attempt: int) -> None:
            if attempt == 1:
                with pytest.raises(RuntimeError, match='worker died mid-tool'):
                    await agent.run('go')
            else:
                assert (await agent.run('go')).output == 'done'

        task_id = await run_in_task(pgtask_db, body, attempts=2)

        assert model_calls['calls'] == tool_attempts['calls'] == 2
        assert list(await checkpoints(pgtask_db, task_id)) == [
            ('crash__model.request', 0),
            ('crash__function_toolset__tools.call_tool:flaky', 0),
            ('crash__model.request', 1),
        ]

    async def test_cancel_suspended_response_is_checkpointed(self, pgtask_db: PGTaskDatabase) -> None:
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

        agent = Agent(CancellableModel(fn, model_name='fn'), name='a', capabilities=[PGTaskDurability()])

        async def body(attempt: int) -> None:
            with pytest.raises(RuntimeError, match='continuation failed'):
                await agent.run('hi')

        task_id = await run_in_task(pgtask_db, body)

        assert [response.state for response in cancelled] == ['suspended']
        assert ('a__model.cancel_suspended_response', 0) in await checkpoints(pgtask_db, task_id)


class TestCapabilityOperation:
    async def test_undecodable_checkpoint_raises_decode_error(self, pgtask_db: PGTaskDatabase) -> None:
        class Reader(AbstractCapability[object]):
            id = 'reader'

            async def before_run(self, ctx: RunContext[object]) -> None:
                await self.read(ctx)

            @durable_operation('read')
            async def read(self, ctx: RunContext[object]) -> int:  # pragma: no cover
                pytest.fail('The checkpointed operation must not run again')

        agent = Agent(_make_model(), name='cap', capabilities=[Reader(), PGTaskDurability()])

        async def body(attempt: int) -> None:
            with pytest.raises(CheckpointDecodeError) as exc_info:
                await agent.run('hi')
            assert isinstance(exc_info.value.__cause__, ValidationError)

        await run_in_task(
            pgtask_db, body, seed={('cap__capability__reader.read', 0): {'value': 'invalid', 'usage_delta': {}}}
        )

    async def test_operation_is_checkpointed_and_replayed(self, pgtask_db: PGTaskDatabase) -> None:
        calls: list[str] = []

        class Recorder(AbstractCapability[object]):
            id = 'recorder'

            async def before_run(self, ctx: RunContext[object]) -> None:
                await self.record(ctx, 'started')

            @durable_operation('record')
            async def record(self, ctx: RunContext[object], value: str) -> None:
                del ctx
                calls.append(value)

        agent = Agent(_make_model(), name='cap', capabilities=[Recorder(), PGTaskDurability()])

        async def body(attempt: int) -> None:
            await agent.run('hi')

        task_id = await run_in_task(pgtask_db, body, attempts=2)

        assert calls == ['started']
        assert ('cap__capability__recorder.record', 0) in await checkpoints(pgtask_db, task_id)

    async def test_per_run_operation_the_agent_did_not_bind_is_refused(self, pgtask_db: PGTaskDatabase) -> None:
        class Recorder(AbstractCapability[object]):
            id = 'recorder'

            @durable_operation('record')
            async def record(self, ctx: RunContext[object]) -> None:  # pragma: no cover
                pass

        agent = Agent(_make_model(), name='cap', capabilities=[PGTaskDurability()])

        async def body(attempt: int) -> None:
            with pytest.raises(UserError, match=r'pgtask task are not supported when .* not bind: Recorder'):
                await agent.run('hi', capabilities=[Recorder()])

        await run_in_task(pgtask_db, body)


class TestParallelExecutionMode:
    async def test_concurrent_calls_keep_their_own_steps_whatever_order_they_start_in(
        self, pgtask_db: PGTaskDatabase
    ) -> None:
        # The occurrences of a step name are numbered as they start. Here `r2` starts its step first, and on the
        # retry `r1` does; each call's steps are named after it, so each still gets its own result
        # (https://github.com/pydantic/pydantic-ai/issues/14500).
        toolset = FunctionToolset[object](id='tools')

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
            capabilities=[order, PGTaskDurability(parallel_execution_mode='parallel_ordered_events')],
        )
        returned: list[list[tuple[str, object]]] = []

        async def body(attempt: int) -> None:
            messages = (await agent.run('go')).all_messages()
            order.delay = False
            returned.append(
                [(p.tool_call_id, p.content) for m in messages for p in m.parts if isinstance(p, ToolReturnPart)]
            )

        task_id = await run_in_task(pgtask_db, body, attempts=2)

        assert returned == [[('r1', 'first'), ('r2', 'second')]] * 2
        step = 'par__function_toolset__tools.call_tool:record'
        stored = await checkpoints(pgtask_db, task_id)
        # Each call's step is named after its own unit, so both are the first occurrence of their name.
        units = {
            (name, occurrence): tool_result(state)
            for (name, occurrence), state in stored.items()
            if name.startswith(f'{step}.unit-')
        }
        assert {occurrence for _, occurrence in units} == {0}
        assert list(units.values()) in (
            [{'result': 'first', 'kind': 'tool_return'}, {'result': 'second', 'kind': 'tool_return'}],
            [{'result': 'second', 'kind': 'tool_return'}, {'result': 'first', 'kind': 'tool_return'}],
        )

    async def test_background_tools_are_refused_when_tools_run_concurrently(self, pgtask_db: PGTaskDatabase) -> None:
        # Suspending ends the run, which would cancel a background task and lose its result
        # (https://github.com/pydantic/pydantic-ai/issues/14493), so the run refuses before its first request.
        requests = {'calls': 0}
        agent = Agent(
            _tool_calling_model(ToolCallPart('research', {}), counter=requests),
            name='bg',
            capabilities=[PGTaskDurability(parallel_execution_mode='parallel_ordered_events'), BackgroundTools()],
        )

        @agent.tool_plain(metadata={'background': True})
        async def research() -> str:
            return 'findings'  # pragma: no cover

        errors: list[UserError] = []

        async def body(attempt: int) -> None:
            with pytest.raises(UserError) as error:
                await agent.run('go')
            errors.append(error.value)

        task_id = await run_in_task(pgtask_db, body)
        assert requests == {'calls': 0}
        assert await checkpoints(pgtask_db, task_id) == {}
        assert [str(error) for error in errors] == snapshot(
            [
                "`BackgroundTools` cannot run 'research' in the background under pgtask with tools running concurrently: "
                'suspending the run ends it, which would cancel background tasks and lose their results. Use the '
                "engine's default `parallel_execution_mode='sequential'`, where background tools run in the foreground."
            ]
        )


class TestMcp:
    @pytest.mark.parametrize('kind', ['mcp', 'dynamic'])
    async def test_replay_with_an_added_argument_diverges(self, pgtask_db: PGTaskDatabase, kind: str) -> None:
        """An MCP tool's arguments are what the caller sent, defaults unfilled, so a new key isn't a new optional field."""
        server: FastMCP[None] = FastMCP(name='search')

        @server.tool
        def search(query: str, limit: int | None = None) -> str:
            return query

        agent = Agent(
            _tool_calling_model(ToolCallPart('search', {'query': 'x'}, 'c')),
            name='mcp_args',
            toolsets=[
                MCPToolset[object](server, id='search')
                if kind == 'mcp'
                else DynamicToolset[object](lambda ctx: MCPToolset[object](server, id='inner'), id='search')
            ],
            capabilities=[
                PGTaskDurability(
                    models={'v2': _tool_calling_model(ToolCallPart('search', {'query': 'x', 'limit': 5}, 'c'))}
                )
            ],
        )

        async def body(attempt: int) -> None:
            if attempt == 1:
                await agent.run('go')
                return
            with pytest.raises(ReplayDivergenceError, match='call_tool'):
                await agent.run('go', model='v2')

        await run_in_task(pgtask_db, body, attempts=2)

    async def test_step_names_and_replay_without_connecting(self, pgtask_db: PGTaskDatabase) -> None:
        server: FastMCP[None] = FastMCP(name='calc')

        @server.tool
        def add(a: int, b: int) -> int:
            return a + b

        def make_agent(toolset: MCPToolset[object]) -> Agent[object, str]:
            return Agent(
                _tool_calling_model(ToolCallPart('add', {'a': 2, 'b': 3})),
                name='calc',
                toolsets=[toolset],
                capabilities=[PGTaskDurability()],
            )

        live = make_agent(MCPToolset[object](server, id='calc'))
        # A replay served entirely from checkpoints does not connect, so an unreachable server is fine.
        unreachable = make_agent(MCPToolset[object]('http://127.0.0.1:9/mcp', id='calc'))

        async def body(attempt: int) -> None:
            assert (await (live if attempt == 1 else unreachable).run('add 2 and 3')).output == 'done'

        task_id = await run_in_task(pgtask_db, body, attempts=2)

        # Step names are what a replay looks checkpoints up by, so they must not drift across releases.
        assert list(await checkpoints(pgtask_db, task_id)) == [
            ('calc__mcp_server__calc.get_tools', 0),
            ('calc__model.request', 0),
            ('calc__mcp_server__calc.call_tool', 0),
            ('calc__model.request', 1),
        ]

    async def test_replay_opens_no_mcp_session(self, pgtask_db: PGTaskDatabase) -> None:
        server, counts = counting_mcp_server(instructions='Echo things.')
        agent = Agent(
            _tool_calling_model(ToolCallPart('echo', {'text': 'hi'})),
            name='echo',
            toolsets=[MCPToolset[object](server, id='echo', include_instructions=True)],
            capabilities=[PGTaskDurability()],
        )
        after_first_run: dict[str, int] = {}
        replayed: list[ModelMessage] = []

        async def body(attempt: int) -> None:
            result = await agent.run('go')
            if attempt == 1:
                after_first_run.update(counts)
            else:
                replayed.extend(result.all_messages())

        await run_in_task(pgtask_db, body, attempts=2)

        assert counts == after_first_run
        # The replayed run gets the server's instructions from their checkpoint.
        requests = [m for m in replayed if isinstance(m, ModelRequest)]
        assert requests[0].instructions is not None and 'Echo things.' in requests[0].instructions


@pytest.mark.skipif(not code_mode_available(), reason='pydantic-monty not installed')
class TestCodeMode:
    async def test_tool_call_inside_run_code_is_checkpointed(self, pgtask_db: PGTaskDatabase) -> None:
        calls = {'calls': 0}
        toolset = FunctionToolset[object](id='tools')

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
            FunctionModel(model_fn), name='composed', toolsets=[toolset], capabilities=[CodeMode(), PGTaskDurability()]
        )

        async def body(attempt: int) -> None:
            # The `run_code` body runs again on replay, but its `search` call is served from the checkpoint.
            assert (await agent.run('go')).output == 'done: results for x'

        await run_in_task(pgtask_db, body, attempts=2)
        assert calls['calls'] == 1

    async def test_diverged_call_inside_run_code_fails_the_run(self, pgtask_db: PGTaskDatabase) -> None:
        """A snippet that falls back from a failed call reaches the next call with other arguments on replay (#17749)."""
        toolset, multiplied, attempts = falling_back_toolset()
        agent = Agent(
            run_code_model(FALLBACK_CODE),
            name='fallback',
            toolsets=[toolset],
            capabilities=[CodeMode(), PGTaskDurability()],
        )

        async def body(attempt: int) -> None:
            attempts.append(attempt)
            if attempt == 1:
                assert (await agent.run('go')).output == 'done: [11, 110]'
                return
            with pytest.raises(ReplayDivergenceError, match='call_tool:multiply'):
                await agent.run('go')

        await run_in_task(pgtask_db, body, attempts=2)
        assert multiplied == [11]


class TestDurableSleep:
    @pytest.mark.parametrize(
        'version, status',
        [
            (2, StatusCode.UNSET),
            (3, StatusCode.UNSET),
            (4, StatusCode.UNSET),
            (5, StatusCode.UNSET),
            (6, StatusCode.UNSET),
        ],
    )
    async def test_a_suspending_attempt_is_not_an_error(
        self, pgtask_db: PGTaskDatabase, capfire: CaptureLogfire, version: Literal[2, 3, 4, 5, 6], status: StatusCode
    ) -> None:
        """A tool's `durable_sleep` suspends the task; that is control flow, not a failure.

        Neither span reports it, at any instrumentation version.
        """
        engine = PGTaskDurability()
        if version < 5:
            with pytest.warns(
                PydanticAIDeprecationWarning, match=r'Instrumentation format versions 2, 3, and 4 are deprecated'
            ):
                instrumentation: Instrumentation = Instrumentation(settings=InstrumentationSettings(version=version))
        else:
            instrumentation = Instrumentation(settings=InstrumentationSettings(version=version))
        agent = Agent(TestModel(), name='a', capabilities=[engine, instrumentation])

        @agent.tool_plain(durable=False)
        async def wait_once() -> str:
            await engine.durable_sleep(0.0)
            return 'awake'

        suspended: list[tuple[StatusCode, StatusCode]] = []
        resumed: list[tuple[StatusCode, StatusCode]] = []

        async def body(attempt: int) -> None:
            if attempt == 2:
                await agent.run('hi')
                spans = capfire.exporter.exported_spans
                run_spans = [s for s in spans if s.name.startswith(('invoke_agent', 'agent run')) and s.parent is None]
                run_span = run_spans[-1]
                run_span_id = run_span.context.span_id if run_span.context is not None else None
                tool_span = [
                    s
                    for s in spans
                    if s.name.startswith(('execute_tool', 'running tool'))
                    and s.parent is not None
                    and s.parent.span_id == run_span_id
                ][-1]
                assert not any(e.name == 'exception' for e in tool_span.events)
                assert not any(e.name == 'exception' for e in run_span.events)
                resumed.append((tool_span.status.status_code, run_span.status.status_code))
                return
            try:
                await agent.run('hi')
            except _TASK_SUSPENDED:
                spans = capfire.exporter.exported_spans
                run_span = next(
                    s for s in spans if s.name.startswith(('invoke_agent', 'agent run')) and s.parent is None
                )
                run_span_id = run_span.context.span_id if run_span.context is not None else None
                tool_span = next(
                    s
                    for s in spans
                    if s.name.startswith(('execute_tool', 'running tool'))
                    and s.parent is not None
                    and s.parent.span_id == run_span_id
                )
                assert not any(e.name == 'exception' for e in tool_span.events)
                assert not any(e.name == 'exception' for e in run_span.events)
                suspended.append((tool_span.status.status_code, run_span.status.status_code))
                raise

        await run_in_task(pgtask_db, body, attempts=2)

        assert suspended == [(status, status)]
        assert resumed == [(StatusCode.UNSET, StatusCode.UNSET)]

    async def test_wait_suspends_the_task_and_recovery_does_not_wait_again(self, pgtask_db: PGTaskDatabase) -> None:
        """Each wait between polls of a background job is a pgtask sleep, which suspends the task and keeps the job.

        The worker runs the task again once the wake time has passed: the run replays the requests from their
        checkpoints, passes the recorded sleeps straight away, and continues the same job, until it's ready.
        """
        model = BackgroundJobModel(delay=0.05, checks=2)
        agent = Agent(model, name='a', capabilities=[PGTaskDurability()])
        outputs: list[str] = []

        async def body(attempt: int) -> None:
            outputs.append((await agent.run('go')).output)

        # The first two runs suspend at a sleep, so only the third one finishes.
        task_id = await run_in_task(pgtask_db, body, attempts=3)

        assert outputs == ['ready']
        assert (model.requests, model.cancelled) == (3, [])
        assert list(await checkpoints(pgtask_db, task_id)) == [
            ('a__model.request', 0),
            ('a__sleep', 0),
            ('a__model.request', 1),
            ('a__sleep', 1),
            ('a__model.request', 2),
        ]

    async def test_the_chat_span_of_a_polling_wait_is_not_an_error(
        self, pgtask_db: PGTaskDatabase, capfire: CaptureLogfire
    ) -> None:
        """The wait between polls of a background job suspends the run during the model request.

        The `chat` span is control flow then, like its parent `invoke_agent` span: `UNSET`, with no
        exception recorded.
        """
        model = BackgroundJobModel(delay=0.001, checks=2)
        agent = Agent(model, name='a', capabilities=[PGTaskDurability(), Instrumentation()])

        suspended: list[tuple[StatusCode, StatusCode]] = []

        async def body(attempt: int) -> None:
            if attempt == 1:
                try:
                    await agent.run('go')
                except _TASK_SUSPENDED:
                    spans = capfire.exporter.exported_spans
                    # One `chat` span per poll; the suspending poll's span is among them.
                    chat_spans = [s for s in spans if s.name.startswith('chat')]
                    run_span = next(
                        s for s in spans if s.name.startswith(('invoke_agent', 'agent run')) and s.parent is None
                    )
                    assert chat_spans
                    assert all(s.status.status_code is StatusCode.UNSET for s in chat_spans)
                    assert not any(e.name == 'exception' for s in chat_spans for e in s.events)
                    assert run_span.status.status_code is StatusCode.UNSET
                    suspended.append((chat_spans[-1].status.status_code, run_span.status.status_code))
                    raise
            assert (await agent.run('go')).output == 'ready'

        await run_in_task(pgtask_db, body, attempts=3)

        assert suspended == [(StatusCode.UNSET, StatusCode.UNSET)]

    async def test_a_capability_span_around_a_suspending_tool_is_not_an_error(
        self, pgtask_db: PGTaskDatabase, capfire: CaptureLogfire
    ) -> None:
        """A capability's span around a tool call the engine suspends in is control flow, like `execute_tool`."""

        class TracedCall(AbstractCapability[object]):
            telemetry_namespace = 'example'

            async def wrap_tool_execute(
                self,
                ctx: RunContext[object],
                *,
                call: ToolCallPart,
                tool_def: ToolDefinition,
                args: ValidatedToolArgs,
                handler: WrapToolExecuteHandler,
            ) -> str:
                with ctx.instrumentation.open_span('example tool call'):
                    return await handler(args)

        engine = PGTaskDurability()
        agent = Agent(TestModel(), name='a', capabilities=[engine, TracedCall(), Instrumentation()])

        @agent.tool_plain(durable=False)
        async def wait_once() -> str:
            await engine.durable_sleep(0.0)
            return 'awake'

        suspended: list[StatusCode] = []

        async def body(attempt: int) -> None:
            if attempt == 1:
                try:
                    await agent.run('hi')
                except _TASK_SUSPENDED:
                    spans = capfire.exporter.exported_spans
                    capability_spans = [s for s in spans if s.name == 'example tool call']
                    assert capability_spans
                    assert all(s.status.status_code is StatusCode.UNSET for s in capability_spans)
                    assert not any(e.name == 'exception' for s in capability_spans for e in s.events)
                    # The suspending span names the suspension, alongside the capability's namespace.
                    attributes = capability_spans[-1].attributes or {}
                    assert attributes.get('pydantic_ai.control_flow') == 'TaskSuspended'
                    assert attributes.get('pydantic_ai.capability.namespace') == 'example'
                    suspended.append(capability_spans[-1].status.status_code)
                    raise
            await agent.run('hi')

        await run_in_task(pgtask_db, body, attempts=2)

        assert suspended == [StatusCode.UNSET]

    async def test_the_chat_span_of_a_streamed_polling_wait_is_not_an_error(
        self, pgtask_db: PGTaskDatabase, capfire: CaptureLogfire
    ) -> None:
        """A streamed request's polling wait suspends the run mid-stream.

        The `chat` span records a streamed failure outside `record_uncaught_errors`, so it takes the
        suspension check explicitly: `UNSET` with no exception, like its parent `invoke_agent` span.
        """

        model = StreamedBackgroundJobModel(delay=0.001)
        agent = Agent(model, name='a', capabilities=[PGTaskDurability(), Instrumentation()])

        suspended: list[tuple[StatusCode, StatusCode]] = []

        async def body(attempt: int) -> None:
            if attempt == 1:
                try:
                    async with agent.run_stream('go') as result:
                        await result.get_output()
                except _TASK_SUSPENDED:
                    spans = capfire.exporter.exported_spans
                    chat_spans = [s for s in spans if s.name.startswith('chat')]
                    run_span = next(
                        s for s in spans if s.name.startswith(('invoke_agent', 'agent run')) and s.parent is None
                    )
                    assert chat_spans
                    assert all(s.status.status_code is StatusCode.UNSET for s in chat_spans)
                    assert not any(e.name == 'exception' for s in chat_spans for e in s.events)
                    assert run_span.status.status_code is StatusCode.UNSET
                    suspended.append((chat_spans[-1].status.status_code, run_span.status.status_code))
                    raise
            async with agent.run_stream('go') as result:
                assert (await result.get_output()).endswith('done')

        await run_in_task(pgtask_db, body, attempts=3)

        assert suspended == [(StatusCode.UNSET, StatusCode.UNSET)]

    async def test_the_chat_span_of_a_streamed_retry_after_wait_is_not_an_error(
        self, pgtask_db: PGTaskDatabase, capfire: CaptureLogfire
    ) -> None:
        """A streamed request failing with a 429 waits out `Retry-After` by suspending the run mid-stream.

        The `chat` span is control flow then, like its parent `invoke_agent` span.
        """
        calls = {'n': 0}

        async def stream(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[str]:
            calls['n'] += 1
            if calls['n'] == 1:
                yield 'Hel'
                raise ModelHTTPError.for_category(
                    ModelRateLimitError, status_code=429, model_name='fn', retry_after=0.0
                )
            yield 'Hello'

        agent = Agent(
            FunctionModel(stream_function=stream, model_name='fn'),
            name='a',
            capabilities=[PGTaskDurability(), Instrumentation()],
        )

        suspended: list[tuple[StatusCode, StatusCode]] = []

        async def body(attempt: int) -> None:
            if attempt == 1:
                try:
                    # The suspension lands while entering the stream: `run_stream` drains the node stream in
                    # `_hand_events_to` before it yields, so this body line never runs on the suspending attempt.
                    async with agent.run_stream('go') as result:
                        await result.get_output()  # pragma: no cover
                except _TASK_SUSPENDED:
                    spans = capfire.exporter.exported_spans
                    chat_spans = [s for s in spans if s.name.startswith('chat')]
                    run_span = next(
                        s for s in spans if s.name.startswith(('invoke_agent', 'agent run')) and s.parent is None
                    )
                    assert chat_spans
                    assert all(s.status.status_code is StatusCode.UNSET for s in chat_spans)
                    assert not any(e.name == 'exception' for s in chat_spans for e in s.events)
                    assert run_span.status.status_code is StatusCode.UNSET
                    suspended.append((chat_spans[-1].status.status_code, run_span.status.status_code))
                    raise
            async with agent.run_stream('go') as result:
                assert (await result.get_output()).endswith('Hello')

        await run_in_task(pgtask_db, body, attempts=2)

        assert suspended == [(StatusCode.UNSET, StatusCode.UNSET)]


class TestRetryAfter:
    async def test_model_step_waits_retry_after_and_runs_again(self, pgtask_db: PGTaskDatabase) -> None:
        """The failed attempt is saved, the task sleeps the wait, and the model step runs again; a replay serves
        both from the saved steps."""
        counter = {'calls': 0}
        # A wait that has already passed.
        agent = Agent(rate_limited_once(counter, 0.0), name='limited', capabilities=[PGTaskDurability()])

        async def body(attempt: int) -> None:
            assert (await agent.run('hi')).output == 'ok'

        task_id = await run_in_task(pgtask_db, body, attempts=2)

        assert counter['calls'] == 2
        stored = await checkpoints(pgtask_db, task_id)
        assert stored[('limited__model.request', 0)] == {'__pydantic_ai_harness_retry_after__': 0.0}
        # The wait is a durable sleep step of its own, between the two attempts.
        assert ('limited__model.request.retry_after', 0) in stored
        assert ('limited__model.request', 1) in stored

    async def test_model_error_fails_the_attempt_without_a_wait_when_no_attempts_are_left(
        self, pgtask_db: PGTaskDatabase
    ) -> None:
        """On the task's last attempt there is no attempt left to run the request again in, so the model error fails
        the run rather than waiting."""
        counter = {'calls': 0}
        agent = Agent(rate_limited_once(counter, 5.0), name='last', capabilities=[PGTaskDurability()])

        async def body(attempt: int) -> None:
            # pgtask 0.4 raises the model error itself. Earlier versions raise a `RuntimeError` naming it.
            with pytest.raises(RuntimeError) as failure:
                await agent.run('hi')
            assert 'ModelRateLimitError' in repr(failure.value)

        task_id = await run_in_task(pgtask_db, body, attempts=1)

        assert counter['calls'] == 1
        assert await checkpoints(pgtask_db, task_id) == {}


class TestExecutionAttempt:
    """A model request streamed again reports a higher `execution_attempt`.

    These run in real pgtask tasks. There is no provider traffic to record: a `FunctionModel` fails its stream on
    purpose, the one thing that makes the engine run the request again.
    """

    @staticmethod
    def _agent(model: FunctionModel, origins: list[ModelResponseOrigin | None]) -> Agent[None, str]:
        async def handler(run_ctx: RunContext[None], stream: AsyncIterable[AgentStreamEvent]) -> None:
            async for event in stream:
                if isinstance(event, PartStartEvent):
                    origins.append(event.origin)

        return Agent(
            model, name='attempts', deps_type=type(None), capabilities=[PGTaskDurability(event_stream_handler=handler)]
        )

    @staticmethod
    def _assert_later_execution(origins: list[ModelResponseOrigin | None]) -> None:
        first, second = origins
        assert first is not None and second is not None
        assert first.execution_attempt < second.execution_attempt
        assert first.response_id == second.response_id
        assert second.supersedes(first)

    async def test_retried_task_streams_a_later_execution(self, pgtask_db: PGTaskDatabase) -> None:
        origins: list[ModelResponseOrigin | None] = []
        agent = self._agent(streaming_then_failing_once(RuntimeError('connection lost')), origins)

        async def body(attempt: int) -> None:
            if attempt == 1:
                with pytest.raises(RuntimeError, match='connection lost'):
                    await agent.run('hi')
                raise RuntimeError('retry the task')
            assert (await agent.run('hi')).output == 'Hello'

        await run_in_task(pgtask_db, body, attempts=2)

        self._assert_later_execution(origins)
        assert [origin.execution_attempt for origin in origins if origin] == [1, 2]

    async def test_retry_after_wait_streams_a_later_execution(self, pgtask_db: PGTaskDatabase) -> None:
        origins: list[ModelResponseOrigin | None] = []
        error = ModelHTTPError.for_category(ModelRateLimitError, status_code=429, model_name='fn', retry_after=0.0)
        agent = self._agent(streaming_then_failing_once(error), origins)

        async def body(attempt: int) -> None:
            assert (await agent.run('hi')).output == 'Hello'

        # A wait that has already passed, so the sleep doesn't suspend the task for long. The task needs an attempt
        # left after the current one for the model request to wait.
        await run_in_task(pgtask_db, body, attempts=2)

        self._assert_later_execution(origins)
        # The wait suspends the task, so the second run is claim 2 plus its one wait.
        assert [origin.execution_attempt for origin in origins if origin] == [1, 3]


@pytest.mark.parametrize('mode', ['sequential', 'parallel_ordered_events'])
async def test_in_flight_is_refused(
    pgtask_db: PGTaskDatabase, mode: Literal['sequential', 'parallel_ordered_events']
) -> None:
    """pgtask identifies each step by the order it starts in, so either mode refuses."""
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
        capabilities=[StartsWork(), PGTaskDurability(parallel_execution_mode=mode)],
    )

    outputs: list[str] = []

    async def body(attempt: int) -> None:
        outputs.append((await agent.run('go')).output)

    await run_in_task(pgtask_db, body)
    assert outputs == ['done']

    assert errors == [IN_FLIGHT_REFUSALS[mode]]


IN_FLIGHT_REFUSALS = {
    'sequential': '`ctx.in_flight` is not supported in pgtask runs yet: pgtask identifies each recorded step by the order it starts in, so on recovery work running alongside the run could start its steps in a different order and read the recorded result of another step (see https://github.com/pydantic/pydantic-ai/issues/16537). Run the work in the tool call itself instead.',
    'parallel_ordered_events': '`ctx.in_flight` is not supported in pgtask runs yet: pgtask identifies each recorded step by the order it starts in, so on recovery work running alongside the run could start its steps in a different order and read the recorded result of another step (see https://github.com/pydantic/pydantic-ai/issues/16537). Run the work in the tool call itself instead.',
}


async def test_a_parallel_input_guard_runs_in_a_unit_of_its_own(pgtask_db: PGTaskDatabase) -> None:
    """A parallel input guard's steps are named after its unit, so they're numbered apart from the model request's."""

    async def allow(prompt: str) -> GuardrailResult:
        return GuardrailResult.allow()

    agent = Agent(
        FunctionModel(lambda messages, info: ModelResponse(parts=[TextPart('done')])),
        name='guarded',
        capabilities=[InputGuardrail(guard=allow, parallel=True, id='guard'), PGTaskDurability()],
    )
    outputs: list[str] = []

    async def body(attempt: int) -> None:
        outputs.append((await agent.run('go')).output)

    task_id = await run_in_task(pgtask_db, body)
    assert outputs == ['done']
    guard, request = sorted(name for name, _ in await checkpoints(pgtask_db, task_id))
    assert guard.startswith('guarded__capability__guard.guard.unit-')
    assert request == 'guarded__model.request'


async def test_gathered_sub_agents_keep_their_own_steps_on_retry(pgtask_db: PGTaskDatabase) -> None:
    """Gathered `DynamicWorkflow` sub-agents name their steps after their units, so a retry replays each its own.

    Each call's steps are numbered within its unit, whatever order the calls' requests start in
    (https://github.com/pydantic/pydantic-ai/issues/14500).
    """
    model_calls: list[str] = []
    orchestrator = build_orchestrator(PGTaskDurability, summarize_model(model_calls))
    outputs: list[str] = []

    async def body(attempt: int) -> None:
        outputs.append((await orchestrator.run('Summarize alpha and beta')).output)

    task_id = await run_in_task(pgtask_db, body, attempts=2)
    assert outputs == [EXPECTED, EXPECTED]
    # The retry replayed every sub-agent request.
    assert sorted(model_calls) == ['alpha 1', 'alpha 3', 'beta 1', 'beta 3']
    scopes = {name.split('.unit-')[1] for name, _ in await checkpoints(pgtask_db, task_id) if '.unit-' in name}
    assert len(scopes) == 2
