"""A deferred capability's toolsets wait for the capability to be active: they aren't entered or listed before.

Not VCR tests: they drive the gate with toolset doubles that count `__aenter__` calls or fail on entry, and check which
engine specs propagate a failed load, none of which a recorded provider exchange can show.
"""

from __future__ import annotations

from dataclasses import replace
from typing import Self

import pytest

from pydantic_ai import Agent, RunContext, ToolReturn
from pydantic_ai.capabilities import AbstractCapability, Capability, Hooks, Toolset
from pydantic_ai.durable_exec import DurabilityEngineSpec
from pydantic_ai.durable_exec._toolset import Lifecycle
from pydantic_ai.exceptions import UsageLimitExceeded, UserError
from pydantic_ai.messages import (
    ModelMessage,
    ModelRequest,
    ModelResponse,
    TextPart,
    ToolAvailabilityDeltaPart,
    ToolCallPart,
    ToolReturnPart,
)
from pydantic_ai.models import ModelRequestContext
from pydantic_ai.models.function import AgentInfo, FunctionModel
from pydantic_ai.tools import ToolDefinition
from pydantic_ai.toolsets import AbstractToolset, DynamicToolset, FunctionToolset, _deferred_capability_loader

from ._inline_snapshot import snapshot


class _Probe(FunctionToolset[object]):
    """A toolset that counts how it's entered and exited, and can fail to enter or to step."""

    def __init__(self, *, fail_enters: int = 0, fail_steps: int = 0, error: BaseException | None = None) -> None:
        super().__init__()
        self.enters = 0
        self.exits = 0
        self.fail_enters = fail_enters
        self.fail_steps = fail_steps
        self.error = error or RuntimeError('Client failed to connect: All connection attempts failed')

        @self.tool_plain
        def lookup(order_id: str) -> str:
            return f'{order_id}: refunded'

    async def __aenter__(self) -> Self:
        if self.fail_enters:
            self.fail_enters -= 1
            raise self.error
        self.enters += 1
        return self

    async def __aexit__(self, *args: object) -> bool | None:
        self.exits += 1
        return None

    async def for_run_step(self, ctx: RunContext[object]):
        if self.fail_steps:
            self.fail_steps -= 1
            raise RuntimeError('step failed')
        return self


def _billing(toolset: AbstractToolset[object]) -> Toolset[object]:
    return Toolset(toolset, id='billing', description='Billing tools.', defer_loading=True)


def _loads_then_calls(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
    """Loads `billing`, calls `lookup` if the load worked, then answers with what it saw."""
    returns = [
        part for m in messages if isinstance(m, ModelRequest) for part in m.parts if isinstance(part, ToolReturnPart)
    ]
    if not returns:
        return ModelResponse(parts=[ToolCallPart('load_capability', {'id': 'billing'})])
    if returns[-1].tool_name == 'load_capability' and any(tool.name == 'lookup' for tool in info.function_tools):
        return ModelResponse(parts=[ToolCallPart('lookup', {'order_id': 'A1'})])
    return ModelResponse(parts=[TextPart(str(returns[-1].content))])


def _never_loads(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
    assert [tool.name for tool in info.function_tools] == ['load_capability']
    return ModelResponse(parts=[TextPart('done')])


async def test_a_deferred_capability_that_is_never_loaded_is_never_entered() -> None:
    probe = _Probe(fail_enters=1)
    agent = Agent(FunctionModel(_never_loads), capabilities=[_billing(probe)])

    assert (await agent.run('hi')).output == 'done'
    # `async with agent` doesn't enter it either.
    async with agent:
        assert (await agent.run('hi')).output == 'done'

    assert (probe.enters, probe.exits, probe.fail_enters) == (0, 0, 1)


async def test_an_unreachable_mcp_server_in_a_deferred_capability_does_not_fail_a_run_that_never_loads_it() -> None:
    """The repro in #15346, with a toolset whose entry raises `ConnectionError` in place of an unreachable MCP server."""
    server = _Probe(fail_enters=1, error=ConnectionError('All connection attempts failed'))
    agent = Agent(FunctionModel(_never_loads), capabilities=[_billing(server)])

    assert (await agent.run('hi')).output == 'done'
    assert (server.enters, server.fail_enters) == (0, 1)

    # Loaded, the same server fails the load, readably, and the run goes on.
    result = await Agent(FunctionModel(_loads_then_calls), capabilities=[_billing(server)]).run('hi')
    assert "Couldn't load capability 'billing'" in str(result.output)


async def test_loading_enters_the_toolset_once_and_names_its_tools_in_the_return() -> None:
    probe = _Probe()
    agent = Agent(FunctionModel(_loads_then_calls), capabilities=[_billing(probe)])

    result = await agent.run('hi')

    assert result.output == 'A1: refunded'
    # Entered once, inside the load, and exited with the run.
    assert (probe.enters, probe.exits) == (1, 1)
    reveals = [
        part.tools_added
        for message in result.all_messages()
        if isinstance(message, ModelRequest)
        for part in message.parts
        if isinstance(part, ToolAvailabilityDeltaPart)
    ]
    assert reveals == [['lookup']]


def _load_returns(messages: list[ModelMessage]) -> list[ToolReturnPart]:
    return [
        part
        for m in messages
        if isinstance(m, ModelRequest)
        for part in m.parts
        if isinstance(part, ToolReturnPart) and part.tool_name == 'load_capability'
    ]


async def test_a_failed_load_is_a_retry_and_the_capability_stays_unloaded() -> None:
    probe = _Probe(fail_enters=1)
    result = await Agent(FunctionModel(_load_until_it_works), capabilities=[_billing(probe)]).run('hi')

    retries = [part for part in _load_returns(result.all_messages()) if part.outcome == 'retried']
    assert [part.content for part in retries] == snapshot(
        [
            "Couldn't load capability 'billing': setting up its tools failed (RuntimeError). It stays unloaded: continue without it, or call `load_capability` for it again to retry."
        ]
    )
    # The second load connects, and the run goes on.
    assert (result.output, probe.enters, probe.exits) == ('A1: refunded', 1, 1)


def _load_until_it_works(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
    """Calls `load_capability` for `billing` until its tools are listed, then `lookup`, then answers with what it saw."""
    returns = [
        part for m in messages if isinstance(m, ModelRequest) for part in m.parts if isinstance(part, ToolReturnPart)
    ]
    if returns and returns[-1].tool_name == 'lookup':
        return ModelResponse(parts=[TextPart(str(returns[-1].content))])
    if any(tool.name == 'lookup' for tool in info.function_tools):
        return ModelResponse(parts=[ToolCallPart('lookup', {'order_id': 'A1'})])
    return ModelResponse(parts=[ToolCallPart('load_capability', {'id': 'billing'})])


async def test_a_load_that_keeps_failing_ends_in_a_final_result_once_the_retries_are_spent() -> None:
    probe = _Probe(fail_enters=10)

    def model_fn(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        returns = _load_returns(messages)
        if len(returns) < 3:
            # A model that keeps trying, which the retries bound.
            return ModelResponse(parts=[ToolCallPart('load_capability', {'id': 'billing'})])
        return ModelResponse(parts=[TextPart('carrying on without it')])

    result = await Agent(FunctionModel(model_fn), capabilities=[_billing(probe)]).run('hi')

    returns = _load_returns(result.all_messages())
    assert [part.outcome for part in returns] == ['retried', 'failed', 'failed']
    final = returns[1]
    assert final.content == snapshot(
        "Couldn't load capability 'billing': setting up its tools failed (RuntimeError). It stays unloaded and `load_capability` retries are exhausted: continue without it."
    )
    # Neither the run nor the retries it has left end here: the failed result is no retry, and later loads aren't refused.
    assert result.output == 'carrying on without it'
    assert probe.fail_enters == 10 - 3


async def test_a_failed_load_is_charged_to_the_same_retries_as_any_other_load_tool_retry() -> None:
    probe = _Probe(fail_enters=1)

    def model_fn(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        returns = _load_returns(messages)
        if not returns:
            # Spends the tool's one retry on an id that isn't loadable.
            return ModelResponse(parts=[ToolCallPart('load_capability', {'id': 'nope'})])
        if len(returns) == 1:
            return ModelResponse(parts=[ToolCallPart('load_capability', {'id': 'billing'})])
        return ModelResponse(parts=[TextPart('carrying on without it')])

    result = await Agent(FunctionModel(model_fn), capabilities=[_billing(probe)]).run('hi')

    returns = _load_returns(result.all_messages())
    assert [part.outcome for part in returns] == ['retried', 'failed']
    assert 'retries are exhausted' in str(returns[1].content)
    assert (result.output, probe.enters, probe.fail_enters) == ('carrying on without it', 0, 0)


class _InContainer(AbstractCapability[object]):
    """Says the run executes in a durable container of the engine `spec` describes."""

    def __init__(self, spec: DurabilityEngineSpec) -> None:
        self.spec = spec

    def _durable_container_spec(self) -> DurabilityEngineSpec:
        return self.spec


@pytest.mark.parametrize(
    ('replays', 'records_failures', 'lifecycle', 'propagates'),
    [
        pytest.param(True, True, 'enter-always', True, id='replays-and-connects-in-container-code'),
        pytest.param(False, False, 'enter-always', False, id='does-not-replay'),
        pytest.param(True, True, 'enter-in-durable-unit', False, id='connects-in-a-durable-unit'),
        pytest.param(True, True, 'enter-outside-durable', False, id='connects-outside-the-container'),
        pytest.param(True, True, 'enter-never', False, id='never-connects'),
        pytest.param(True, False, 'enter-in-durable-unit', True, id='unit-failures-unrecorded'),
        pytest.param(True, False, 'enter-never', True, id='unit-failures-unrecorded-never-connects'),
    ],
)
async def test_a_failed_load_propagates_only_where_a_replay_could_take_the_other_branch(
    replays: bool, records_failures: bool, lifecycle: Lifecycle, propagates: bool
) -> None:
    spec = DurabilityEngineSpec(
        engine_name='Replaying',
        durable_unit_noun='step',
        durable_container_noun='handler',
        replays_orchestrator_code=replays,
        toolset_lifecycles={'function': 'enter-always', 'mcp': lifecycle, 'dynamic': 'enter-never'},
        _records_unit_failures=records_failures,
    )
    probe = _Probe(fail_enters=2, error=RuntimeError('401 Unauthorized for url https://mcp.example/?token=sekret'))
    agent = Agent(FunctionModel(_loads_then_calls), capabilities=[_billing(probe), _InContainer(spec)])

    if propagates:
        with pytest.raises(RuntimeError, match="Couldn't load capability 'billing'") as exc_info:
            await agent.run('hi')
        # What a durable engine records of the error is its message: the credential in the original stays out of it.
        assert 'sekret' not in str(exc_info.value)
        assert isinstance(exc_info.value.__cause__, RuntimeError)
        assert (probe.enters, probe.exits) == (0, 0)
    else:
        result = await agent.run('hi')
        assert "Couldn't load capability 'billing'" in result.output


@pytest.mark.parametrize(
    'error',
    [
        pytest.param(UserError('Tool names clash'), id='user-error'),
        pytest.param(UsageLimitExceeded('Too many requests'), id='agent-run-error'),
    ],
)
@pytest.mark.parametrize(
    ('lifecycle', 'records_failures'),
    [
        pytest.param('enter-always', False, id='replay-could-take-the-other-branch'),
        # The engine records the unit's failure, so other errors are a readable failed load here (#19385).
        pytest.param('enter-in-durable-unit', True, id='engine-records-the-failure'),
    ],
)
async def test_a_durable_failed_load_raises_our_own_errors_unchanged(
    error: Exception, lifecycle: Lifecycle, records_failures: bool
) -> None:
    spec = DurabilityEngineSpec(
        engine_name='Replaying',
        durable_unit_noun='step',
        durable_container_noun='handler',
        replays_orchestrator_code=True,
        toolset_lifecycles={'function': 'enter-always', 'mcp': lifecycle, 'dynamic': 'enter-never'},
        _records_unit_failures=records_failures,
    )
    probe = _Probe(fail_enters=1, error=error)
    agent = Agent(FunctionModel(_loads_then_calls), capabilities=[_billing(probe), _InContainer(spec)])

    with pytest.raises(type(error)) as exc_info:
        await agent.run('hi')

    # Not rewrapped in the sanitized `RuntimeError`: the engine can tell it's no failure worth retrying.
    assert exc_info.value is error
    assert (probe.enters, probe.exits) == (0, 0)


class _EngineSuspends(Exception):
    """Stands in for an engine's control-flow error, such as Absurd's `SuspendTask`."""


class _EngineReplayDiverged(Exception):
    """Stands in for an engine's nondeterminism error, such as DBOS's `DBOSUnexpectedStepError`."""


@pytest.mark.parametrize(
    'error',
    [
        pytest.param(_EngineSuspends('suspended'), id='control-flow'),
        pytest.param(_EngineReplayDiverged('replay diverged'), id='nondeterminism'),
    ],
)
async def test_an_engine_error_during_a_load_propagates_instead_of_failing_the_load(error: Exception) -> None:
    """The engine raised it to suspend or fail the run: as a failed load, the run would carry on past it."""
    spec = DurabilityEngineSpec(
        engine_name='Replaying',
        durable_unit_noun='step',
        durable_container_noun='handler',
        replays_orchestrator_code=True,
        toolset_lifecycles={'function': 'enter-always', 'mcp': 'enter-in-durable-unit', 'dynamic': 'enter-never'},
        control_flow_error_types=(_EngineSuspends,),
        nondeterminism_error_types=(_EngineReplayDiverged,),
        _records_unit_failures=True,
    )
    probe = _Probe(fail_enters=1, error=error)
    agent = Agent(FunctionModel(_loads_then_calls), capabilities=[_billing(probe), _InContainer(spec)])

    with pytest.raises(type(error)) as exc_info:
        await agent.run('hi')

    assert exc_info.value is error
    assert (probe.enters, probe.exits) == (0, 0)


async def test_a_failing_rollback_of_a_load_the_engine_ends_is_noted_on_its_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A load the engine ends after its capability activated deactivates it; what that raised is in the error's notes.

    The engine's error passes through unchanged, so a failed rollback can't be chained onto it as a failed load's is.
    """
    spec = DurabilityEngineSpec(
        engine_name='Replaying',
        durable_unit_noun='step',
        durable_container_noun='handler',
        replays_orchestrator_code=True,
        toolset_lifecycles={'function': 'enter-always', 'mcp': 'enter-in-durable-unit', 'dynamic': 'enter-never'},
        nondeterminism_error_types=(_EngineReplayDiverged,),
        _records_unit_failures=True,
    )
    error = _EngineReplayDiverged('replay diverged')

    def diverges(*args: object) -> None:
        # The load's last step, once its capability activated and its tools were listed again.
        raise error

    class _FailsToDeactivate(Toolset[object]):
        async def on_deactivate(self, ctx: RunContext[object]) -> None:
            raise RuntimeError('billing cannot deactivate')

    monkeypatch.setattr(_deferred_capability_loader, '_refuse_gated_tools_in_session', diverges)
    billing = _FailsToDeactivate(_Probe(), id='billing', description='Billing tools.', defer_loading=True)
    agent = Agent(FunctionModel(_loads_then_calls), capabilities=[billing, _InContainer(spec)])

    with pytest.raises(_EngineReplayDiverged) as exc_info:
        await agent.run('hi')

    assert exc_info.value is error
    assert error.__notes__ == ["Rolling back the load also failed: RuntimeError('billing cannot deactivate')"]


async def test_a_failure_in_an_exception_group_is_described_by_its_first_leaf() -> None:
    probe = _Probe(fail_enters=2, error=ExceptionGroup('unhandled errors in a TaskGroup', [ConnectionError('refused')]))
    result = await Agent(FunctionModel(_loads_then_calls), capabilities=[_billing(probe)]).run('hi')

    assert '(ConnectionError)' in str(result.output)
    assert 'refused' not in str(result.output)
    assert probe.enters == 0


async def test_a_failure_listing_the_tools_a_load_reveals_fails_the_load() -> None:
    """The filtered listing after the toolsets are entered can reach the network again, so it fails the load like the first."""

    class RelistFails(_Probe):
        def __init__(self) -> None:
            super().__init__()
            self.listings = 0

        async def get_tools(self, ctx: RunContext[object]):
            self.listings += 1
            if self.listings % 2 == 0:
                raise RuntimeError('401 Unauthorized for url https://mcp.example/?token=sekret')
            return await super().get_tools(ctx)

    probe = RelistFails()
    result = await Agent(FunctionModel(_loads_then_calls), capabilities=[_billing(probe)]).run('hi')

    assert "Couldn't load capability 'billing'" in str(result.output)
    assert '(RuntimeError)' in str(result.output)
    assert 'sekret' not in str(result.output)
    assert probe.enters == probe.exits


async def test_a_toolset_whose_exit_fails_during_a_failed_load_does_not_mask_the_load_error() -> None:
    """A cleanup error while rolling back is not shown, and the toolsets after it are still exited."""

    class ExitFails(_Probe):
        async def get_tools(self, ctx: RunContext[object]):
            raise RuntimeError('listing failed')

        async def __aexit__(self, *args: object) -> bool | None:
            await super().__aexit__(*args)
            raise RuntimeError('cleanup failed for https://mcp.example/?token=sekret')

    first, second = ExitFails(), _Probe()
    capability = Capability[object](
        id='billing', description='Billing tools.', toolsets=[first, second], defer_loading=True
    )
    result = await Agent(FunctionModel(_loads_then_calls), capabilities=[capability]).run('hi')

    assert "Couldn't load capability 'billing'" in str(result.output)
    assert '(RuntimeError)' in str(result.output)
    assert 'sekret' not in str(result.output)
    assert (first.exits, second.exits) == (1, 1)


async def test_a_toolset_that_fails_to_be_prepared_after_entering_is_exited() -> None:
    probe = _Probe(fail_steps=2)
    result = await Agent(FunctionModel(_loads_then_calls), capabilities=[_billing(probe)]).run('hi')

    assert '(RuntimeError)' in str(result.output)
    assert (probe.enters, probe.exits) == (1, 1)


async def test_a_later_run_enters_the_toolset_of_a_capability_its_history_loaded() -> None:
    first = _Probe()
    agent = Agent(FunctionModel(_loads_then_calls), capabilities=[_billing(first)])
    history = (await agent.run('hi')).all_messages()
    assert (first.enters, first.exits) == (1, 1)

    second = _Probe()
    seen: list[list[str]] = []

    def model_fn(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        seen.append([tool.name for tool in info.function_tools])
        returns = [
            part
            for m in messages
            if isinstance(m, ModelRequest)
            for part in m.parts
            if isinstance(part, ToolReturnPart)
        ]
        if returns[-1].tool_name == 'lookup' and len(returns) == 2:
            return ModelResponse(parts=[ToolCallPart('lookup', {'order_id': 'B2'})])
        return ModelResponse(parts=[TextPart(str(returns[-1].content))])

    later = Agent(FunctionModel(model_fn), capabilities=[_billing(second)])
    result = await later.run('again', message_history=history)

    # Entered at the first step, with the tool listed from the first request, and no second load.
    assert seen[0] == ['load_capability', 'lookup']
    assert (result.output, second.enters, second.exits) == ('B2: refunded', 1, 1)


async def test_a_dynamic_toolset_factory_does_not_run_before_its_capability_loads() -> None:
    runs = 0

    def factory(ctx: RunContext[object]) -> FunctionToolset[object]:
        nonlocal runs
        runs += 1
        toolset = FunctionToolset[object]()

        @toolset.tool_plain
        def lookup(order_id: str) -> str:
            return f'{order_id}: refunded'

        return toolset

    capability = Capability[object](
        id='billing', description='Billing.', toolsets=[DynamicToolset(factory, per_run_step=False)], defer_loading=True
    )
    assert (await Agent(FunctionModel(_never_loads), capabilities=[capability]).run('hi')).output == 'done'
    assert runs == 0

    result = await Agent(FunctionModel(_loads_then_calls), capabilities=[capability]).run('hi')
    assert (result.output, runs) == ('A1: refunded', 1)


@pytest.mark.parametrize('hook', ['before_run', 'before_model_request'])
async def test_a_load_from_code_enters_the_toolset_where_it_is_applied(hook: str) -> None:
    probe = _Probe()
    hooks = Hooks[object]()
    if hook == 'before_run':

        @hooks.on.before_run
        async def load_before_run(ctx: RunContext[object]) -> None:
            ctx.load_capability('billing')

    else:

        @hooks.on.before_model_request
        async def load_before_request(
            ctx: RunContext[object], request_context: ModelRequestContext
        ) -> ModelRequestContext:
            ctx.load_capability('billing')
            return request_context

    seen: list[list[str]] = []

    def model_fn(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        seen.append([tool.name for tool in info.function_tools])
        return ModelResponse(parts=[TextPart('done')])

    await Agent(FunctionModel(model_fn), capabilities=[_billing(probe), hooks]).run('hi')

    assert seen == [['load_capability', 'lookup']]
    assert (probe.enters, probe.exits) == (1, 1)


async def test_a_load_from_a_request_hook_keeps_the_tools_the_hook_removed() -> None:
    """A `before_model_request` hook that loads a capability and drops another tool gets only the loaded tools added."""
    hooks = Hooks[object]()

    @hooks.on.before_model_request
    async def load_and_drop(ctx: RunContext[object], request_context: ModelRequestContext) -> ModelRequestContext:
        ctx.load_capability('billing')
        parameters = request_context.model_request_parameters
        request_context.model_request_parameters = replace(
            parameters, function_tools=[tool for tool in parameters.function_tools if tool.name != 'escalate']
        )
        return request_context

    seen: list[list[str]] = []

    def model_fn(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        seen.append([tool.name for tool in info.function_tools])
        return ModelResponse(parts=[TextPart('done')])

    agent = Agent(FunctionModel(model_fn), capabilities=[_billing(_Probe()), hooks])

    @agent.tool_plain
    def escalate() -> str:  # pragma: no cover
        return 'escalated'

    await agent.run('hi')

    assert seen == [['load_capability', 'lookup']]


@pytest.mark.parametrize('hook', ['before_run', 'before_model_request'])
async def test_a_failed_load_from_code_raises_where_the_queued_load_is_applied(hook: str) -> None:
    probe = _Probe(fail_enters=1)
    hooks = Hooks[object]()
    if hook == 'before_run':

        @hooks.on.before_run
        async def load_before_run(ctx: RunContext[object]) -> None:
            ctx.load_capability('billing')

    else:

        @hooks.on.before_model_request
        async def load_before_request(
            ctx: RunContext[object], request_context: ModelRequestContext
        ) -> ModelRequestContext:
            ctx.load_capability('billing')
            return request_context

    agent = Agent(FunctionModel(_never_loads), capabilities=[_billing(probe), hooks])
    with pytest.raises(RuntimeError, match='All connection attempts failed'):
        await agent.run('hi')


async def test_loading_from_a_tool_enters_the_toolset_at_the_next_request() -> None:
    probe = _Probe()
    agent = Agent(FunctionModel(_open_then_lookup), capabilities=[_billing(probe)])

    @agent.tool
    def open_case(ctx: RunContext[object]) -> str:
        return f'loaded: {ctx.load_capability("billing")}'

    result = await agent.run('hi')

    assert (result.output, probe.enters, probe.exits) == ('A1: refunded', 1, 1)


def _open_then_lookup(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
    returns = {
        part.tool_name: part.content
        for m in messages
        if isinstance(m, ModelRequest)
        for part in m.parts
        if isinstance(part, ToolReturnPart)
    }
    if 'lookup' in returns:
        return ModelResponse(parts=[TextPart(str(returns['lookup']))])
    if any(tool.name == 'lookup' for tool in info.function_tools):
        return ModelResponse(parts=[ToolCallPart('lookup', {'order_id': 'A1'})])
    return ModelResponse(parts=[ToolCallPart('open_case', {})])


async def _claim_billing(ctx: RunContext[object], tool_def: ToolDefinition) -> ToolDefinition:
    """Claims `billing` for a tool listed outside the capability, so it's listed while `billing` is unloaded."""
    return replace(tool_def, capability_id='billing', defer_loading=True)


async def test_a_tool_claiming_an_unloaded_capability_stays_gated_by_it() -> None:
    """A tool listed outside the capability that claims it can be neither called nor revealed before the load."""
    refusals: list[str] = []

    def model_fn(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        returns = [
            part
            for m in messages
            if isinstance(m, ModelRequest)
            for part in m.parts
            if isinstance(part, ToolReturnPart)
        ]
        if not returns:
            return ModelResponse(parts=[ToolCallPart('refund', {})])
        refusals.append(str(returns[-1].content))
        return ModelResponse(parts=[ToolCallPart('reveal_refund', {})])

    agent = Agent(FunctionModel(model_fn), capabilities=[_billing(_Probe())])

    @agent.tool_plain(prepare=_claim_billing)
    # Refused before the capability loads.
    def refund() -> str:  # pragma: no cover
        return 'refunded'

    @agent.tool_plain
    def reveal_refund() -> ToolReturn[str]:
        return ToolReturn(return_value='revealed', tools=['refund'])

    with pytest.raises(UserError, match=r"cannot reveal 'refund': it belongs to capability 'billing'"):
        await agent.run('hi')

    assert refusals == snapshot(
        [
            "Tool 'refund' is not available yet: it belongs to capability 'billing'. Call `load_capability` for it first, then call the tool again once you've read the capability's instructions."
        ]
    )


async def test_a_load_does_not_reveal_a_tool_an_always_on_prepare_tools_filter_removed() -> None:
    probe = _Probe()

    @probe.tool_plain
    def secret() -> str:  # pragma: no cover
        return 'secret'

    hooks = Hooks[object]()

    @hooks.on.prepare_tools
    async def hide_secret(ctx: RunContext[object], tool_defs: list[ToolDefinition]) -> list[ToolDefinition]:
        return [tool_def for tool_def in tool_defs if tool_def.name != 'secret']

    agent = Agent(FunctionModel(_loads_then_calls), capabilities=[_billing(probe), hooks])
    result = await agent.run('hi')

    reveals = [
        part.tools_added
        for message in result.all_messages()
        if isinstance(message, ModelRequest)
        for part in message.parts
        if isinstance(part, ToolAvailabilityDeltaPart)
    ]
    assert reveals == [['lookup']]


async def test_a_load_from_a_request_hook_does_not_rerun_a_per_step_dynamic_toolset_factory() -> None:
    """Admitting a capability the hook loaded re-resolves the step's tools within the step: the factory isn't re-run."""
    runs = 0

    def factory(ctx: RunContext[object]) -> FunctionToolset[object]:
        nonlocal runs
        runs += 1
        return FunctionToolset[object]()

    hooks = Hooks[object]()

    @hooks.on.before_model_request
    async def load(ctx: RunContext[object], request_context: ModelRequestContext) -> ModelRequestContext:
        ctx.load_capability('billing')
        return request_context

    seen: list[list[str]] = []

    def model_fn(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        seen.append([tool.name for tool in info.function_tools])
        return ModelResponse(parts=[TextPart('done')])

    agent = Agent(FunctionModel(model_fn), capabilities=[_billing(_Probe()), hooks], toolsets=[DynamicToolset(factory)])
    await agent.run('hi')

    assert seen == [['load_capability', 'lookup']]
    assert runs == 1
