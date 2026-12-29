"""`on_activate` and `on_deactivate` fire once per activation of a capability, including one loaded mid-run.

Network-free: these pin when the framework fires the hooks relative to toolset entry and exit and to model requests,
which no recorded provider exchange shows, so they drive `Agent.run` with a `FunctionModel`.
"""

from __future__ import annotations

import asyncio
from contextvars import ContextVar
from dataclasses import dataclass, field
from typing import NoReturn

import anyio
import anyio.lowlevel
import pytest

from pydantic_ai import Agent, AgentRunResult, RunContext
from pydantic_ai._run_context import get_current_run_context
from pydantic_ai.capabilities import (
    AbstractCapability,
    CombinedCapability,
    DurableTraits,
    DynamicCapability,
    Hooks,
    WrapperCapability,
)
from pydantic_ai.capabilities.abstract import AgentNode, WrapRunHandler
from pydantic_ai.durable_exec import DurabilityEngineSpec
from pydantic_ai.exceptions import AgentRunError, UsageLimitExceeded, UserError
from pydantic_ai.messages import ModelMessage, ModelRequest, ModelResponse, TextPart, ToolCallPart, ToolReturnPart
from pydantic_ai.models import ModelRequestContext
from pydantic_ai.models.function import AgentInfo, FunctionModel
from pydantic_ai.tools import DeferredToolRequests, DeferredToolResults, RunDurability, ToolDefinition
from pydantic_ai.toolsets import FunctionToolset, _deferred_capability_loader

from ._inline_snapshot import snapshot


class _Toolset(FunctionToolset[None]):
    """A toolset that writes when it's entered and exited, to the log it was given."""

    def __init__(self, log: list[str], name: str, *, fail_relisting: bool = False) -> None:
        super().__init__(id=f'{name}-tools')
        self.log = log
        self.name = name
        self.fail_relisting = fail_relisting
        self.listings = 0

        @self.tool_plain
        def lookup() -> str:
            # These tests activate the toolset; the model never calls it.
            return f'{name} looked up'  # pragma: no cover

    async def get_tools(self, ctx: RunContext[None]):
        self.listings += 1
        if self.fail_relisting and self.listings == 2:
            raise RuntimeError('listing failed')
        return await super().get_tools(ctx)

    async def __aenter__(self):
        self.log.append(f'{self.name}: toolset enter')
        return await super().__aenter__()

    async def __aexit__(self, *args: object) -> bool | None:
        self.log.append(f'{self.name}: toolset exit')
        return await super().__aexit__(*args)


@dataclass
class _Recorder(AbstractCapability[None]):
    """A capability that writes each lifecycle hook it receives to a shared log."""

    log: list[str] = field(default_factory=list[str])
    fail_activate: int = 0
    fail_deactivate: bool = False
    with_toolset: bool = True
    fail_relisting: bool = False
    cancel_activate: bool = False

    def __post_init__(self) -> None:
        self.toolset = (
            _Toolset(self.log, self.id or 'anon', fail_relisting=self.fail_relisting) if self.with_toolset else None
        )

    def get_toolset(self) -> _Toolset | None:
        return self.toolset

    async def before_run(self, ctx: RunContext[None]) -> None:
        self.log.append(f'{self.id}: before_run')

    async def on_activate(self, ctx: RunContext[None]) -> None:
        if self.cancel_activate:
            raise anyio.get_cancelled_exc_class()()
        if self.fail_activate:
            self.fail_activate -= 1
            raise RuntimeError(f'{self.id} cannot activate')
        self.log.append(f'{self.id}: activate (active={self.id in ctx.active_capability_ids})')

    async def on_deactivate(self, ctx: RunContext[None]) -> None:
        self.log.append(f'{self.id}: deactivate')
        if self.fail_deactivate:
            raise RuntimeError(f'{self.id} cannot deactivate')


def _recorder(
    name: str,
    log: list[str],
    *,
    deferred: bool = False,
    fail_activate: int = 0,
    fail_deactivate: bool = False,
    with_toolset: bool = True,
    fail_relisting: bool = False,
    cancel_activate: bool = False,
) -> _Recorder:
    return _Recorder(
        log=log,
        id=name,
        description=f'The {name}.' if deferred else None,
        defer_loading=deferred,
        fail_activate=fail_activate,
        fail_deactivate=fail_deactivate,
        with_toolset=with_toolset,
        fail_relisting=fail_relisting,
        cancel_activate=cancel_activate,
    )


def _answers(log: list[str]):
    def answer(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        log.append('model request')
        return ModelResponse(parts=[TextPart('done')])

    return answer


def _loads(log: list[str], *names: str):
    """Loads each of `names` in turn, one per response, then answers."""

    def model_fn(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        returns = [
            part
            for message in messages
            if isinstance(message, ModelRequest)
            for part in message.parts
            if isinstance(part, ToolReturnPart)
        ]
        log.append('model request')
        if len(returns) < len(names):
            return ModelResponse(parts=[ToolCallPart('load_capability', {'id': names[len(returns)]})])
        return ModelResponse(parts=[TextPart(str(returns[-1].content))])

    return model_fn


async def test_an_always_on_capability_activates_at_the_start_and_deactivates_at_the_end() -> None:
    log: list[str] = []

    class Audited(_Recorder):
        async def after_run(self, ctx: RunContext[None], *, result: AgentRunResult[str]) -> AgentRunResult[str]:
            log.append(f'{self.id}: after_run')
            return result

    agent = Agent(
        FunctionModel(_answers(log)),
        capabilities=[Audited(log=log, id='audit')],
        deps_type=type(None),
    )

    await agent.run('hi')

    assert log == snapshot(
        [
            'audit: before_run',
            'audit: toolset enter',
            'audit: activate (active=True)',
            'model request',
            'audit: deactivate',
            'audit: after_run',
            'audit: toolset exit',
        ]
    )


async def test_an_always_on_capability_activates_after_the_first_step_hooks_that_precede_the_request() -> None:
    """The first step's node hooks and tool preparation run before `on_activate`, which runs before the request.

    Not a VCR test: this pins the order of the framework's own hooks, which no provider exchange shows.
    """
    log: list[str] = []

    class Ordered(_Recorder):
        async def before_node_run(self, ctx: RunContext[None], *, node: AgentNode[None]) -> AgentNode[None]:
            log.append(f'before_node_run {type(node).__name__}')
            return node

        async def prepare_tools(self, ctx: RunContext[None], tool_defs: list[ToolDefinition]) -> list[ToolDefinition]:
            log.append('prepare_tools')
            return tool_defs

    agent = Agent(
        FunctionModel(_answers(log)),
        capabilities=[Ordered(log=log, id='ordered', with_toolset=False)],
        deps_type=type(None),
    )

    @agent.tool_plain
    def lookup() -> str:
        return 'unused'  # pragma: no cover

    await agent.run('hi')

    assert log[: log.index('model request') + 1] == snapshot(
        [
            'ordered: before_run',
            'before_node_run UserPromptNode',
            'before_node_run ModelRequestNode',
            'prepare_tools',
            'ordered: activate (active=True)',
            'model request',
        ]
    )


async def test_a_deferred_capability_that_is_never_loaded_is_never_activated() -> None:
    log: list[str] = []
    agent = Agent(
        FunctionModel(_answers(log)), capabilities=[_recorder('billing', log, deferred=True)], deps_type=type(None)
    )

    await agent.run('hi')

    assert log == ['model request']


async def test_a_capability_the_model_loads_activates_at_the_load_and_deactivates_at_the_end() -> None:
    log: list[str] = []
    agent = Agent(
        FunctionModel(_loads(log, 'billing')),
        capabilities=[_recorder('billing', log, deferred=True)],
        deps_type=type(None),
    )

    result = await agent.run('hi')

    # Activated inside the `load_capability` call, once its toolset is entered, so before the model's next request.
    # `before_run` isn't run late for it.
    assert log == snapshot(
        [
            'model request',
            'billing: toolset enter',
            'billing: activate (active=True)',
            'model request',
            'billing: deactivate',
            'billing: toolset exit',
        ]
    )
    assert "Capability 'billing' loaded" in str(result.output)


@pytest.mark.parametrize('where', ['before_run', 'before_model_request', 'tool'])
async def test_a_capability_loaded_from_code_activates_before_the_request_that_follows(where: str) -> None:
    log: list[str] = []
    hooks = Hooks[None]()

    @hooks.on.before_run
    def load_before_run(ctx: RunContext[None]) -> None:
        if where == 'before_run':
            ctx.load_capability('billing')

    @hooks.on.before_model_request
    def load_before_request(ctx: RunContext[None], request_context: ModelRequestContext) -> ModelRequestContext:
        if where == 'before_model_request':
            ctx.load_capability('billing')
        return request_context

    def model_fn(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        log.append('model request')
        if where == 'tool' and len(messages) == 1:
            return ModelResponse(parts=[ToolCallPart('open_case', {})])
        return ModelResponse(parts=[TextPart('done')])

    agent = Agent(
        FunctionModel(model_fn), capabilities=[_recorder('billing', log, deferred=True), hooks], deps_type=type(None)
    )

    @agent.tool
    def open_case(ctx: RunContext[None]) -> str:
        ctx.load_capability('billing')
        return 'opened'

    await agent.run('hi')

    # Not in the load's own step, which had no toolset to enter or hook to run for it yet, but where the request it
    # rides on is prepared, and once, however many requests follow. `before_run` isn't run late for it.
    assert (
        log
        == {
            'before_run': [
                'billing: toolset enter',
                'billing: activate (active=True)',
                'model request',
                'billing: deactivate',
                'billing: toolset exit',
            ],
            'before_model_request': [
                'billing: toolset enter',
                'billing: activate (active=True)',
                'model request',
                'billing: deactivate',
                'billing: toolset exit',
            ],
            'tool': [
                'model request',
                'billing: toolset enter',
                'billing: activate (active=True)',
                'model request',
                'billing: deactivate',
                'billing: toolset exit',
            ],
        }[where]
    )


async def test_a_capability_loaded_in_the_history_a_run_resumes_from_activates_at_its_start() -> None:
    log: list[str] = []
    capability = _recorder('billing', log, deferred=True)
    first = await Agent(FunctionModel(_loads(log, 'billing')), capabilities=[capability], deps_type=type(None)).run(
        'hi'
    )
    log.clear()

    await Agent(FunctionModel(_answers(log)), capabilities=[capability], deps_type=type(None)).run(
        'again', message_history=first.all_messages()
    )

    assert log == snapshot(
        [
            'billing: before_run',
            'billing: toolset enter',
            'billing: activate (active=True)',
            'model request',
            'billing: deactivate',
            'billing: toolset exit',
        ]
    )


async def test_capabilities_deactivate_in_reverse_order_of_activation() -> None:
    log: list[str] = []
    agent = Agent(
        FunctionModel(_loads(log, 'late')),
        capabilities=[
            _recorder('first', log, with_toolset=False),
            _recorder('late', log, deferred=True, with_toolset=False),
            _recorder('second', log, with_toolset=False),
        ],
        deps_type=type(None),
    )

    await agent.run('hi')

    assert [line for line in log if 'activate' in line or 'deactivate' in line] == snapshot(
        [
            'first: activate (active=True)',
            'second: activate (active=True)',
            'late: activate (active=True)',
            'late: deactivate',
            'second: deactivate',
            'first: deactivate',
        ]
    )


async def test_a_deferred_group_activates_and_deactivates_with_its_children() -> None:
    log: list[str] = []
    group = CombinedCapability[None](
        [_recorder('one', log, with_toolset=False), _recorder('two', log, with_toolset=False)],
        id='group',
        description='A group.',
        defer_loading=True,
    )
    agent = Agent(FunctionModel(_loads(log, 'group')), capabilities=[group], deps_type=type(None))

    await agent.run('hi')

    assert log == snapshot(
        [
            'model request',
            'one: activate (active=True)',
            'two: activate (active=True)',
            'model request',
            'two: deactivate',
            'one: deactivate',
        ]
    )


@pytest.mark.parametrize('with_capability', [False, True])
async def test_teardown_does_not_rebuild_validation_context(with_capability: bool) -> None:
    log: list[str] = []

    def metadata(ctx: RunContext[None]) -> dict[str, bool]:
        return {'final': bool(ctx.messages and isinstance(ctx.messages[-1], ModelResponse))}

    def validation_context(ctx: RunContext[None]) -> None:
        # Metadata is resolved once more at the end of a successful run. No validation follows it.
        assert not (ctx.metadata and ctx.metadata.get('final'))

    agent = Agent(
        FunctionModel(_answers(log)),
        capabilities=[_recorder('audit', log, with_toolset=False)] if with_capability else [],
        deps_type=type(None),
        metadata=metadata,
        validation_context=validation_context,
    )
    result = await agent.run('hi')
    assert result.output == 'done'
    assert result.metadata == {'final': True}
    assert log.count('audit: deactivate') == int(with_capability)


async def test_a_run_that_fails_still_deactivates() -> None:
    log: list[str] = []

    def fails(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        raise RuntimeError('model down')

    agent = Agent(FunctionModel(fails), capabilities=[_recorder('audit', log)], deps_type=type(None))

    with pytest.raises(RuntimeError, match='model down'):
        await agent.run('hi')

    assert log[-2:] == ['audit: deactivate', 'audit: toolset exit']


async def test_recovering_a_failed_run_does_not_hide_a_failing_on_deactivate() -> None:
    """`on_run_error` is handed the `on_deactivate` failure, not the node error it ran after, which it could recover."""
    log: list[str] = []
    seen: list[BaseException] = []

    def fails(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        raise RuntimeError('model down')

    @dataclass
    class _RecoversModelDown(AbstractCapability[None]):
        async def on_run_error(self, ctx: RunContext[None], *, error: BaseException) -> AgentRunResult[str]:
            seen.append(error)
            if str(error) == 'model down':  # pragma: no cover
                # Reached only if it were handed the node error, which this test pins it isn't.
                return AgentRunResult(output='recovered')
            raise error

    agent = Agent(
        FunctionModel(fails),
        capabilities=[_RecoversModelDown(), _recorder('audit', log, fail_deactivate=True)],
        deps_type=type(None),
    )

    with pytest.raises(RuntimeError, match='audit cannot deactivate') as exc_info:
        async with agent.iter('hi') as agent_run:
            async for _ in agent_run:
                pass

    assert [str(error) for error in seen] == ['audit cannot deactivate']
    assert str(exc_info.value.__context__) == 'model down'


async def test_a_run_whose_metadata_fails_to_resolve_still_deactivates() -> None:
    log: list[str] = []

    def metadata(ctx: RunContext[None]) -> dict[str, str]:
        # Resolves as the run starts, and fails once the model has answered.
        if any(isinstance(message, ModelResponse) for message in ctx.messages):
            raise RuntimeError('metadata unavailable')
        return {}

    agent = Agent(
        FunctionModel(_answers(log)), capabilities=[_recorder('audit', log)], metadata=metadata, deps_type=type(None)
    )

    with pytest.raises(RuntimeError, match='metadata unavailable'):
        await agent.run('hi')

    assert log[-2:] == ['audit: deactivate', 'audit: toolset exit']


async def test_a_run_that_is_cancelled_deactivates_shielded_from_the_cancellation() -> None:
    log: list[str] = []
    scope = anyio.CancelScope()

    @dataclass
    class Slow(_Recorder):
        async def on_deactivate(self, ctx: RunContext[None]) -> None:
            # A checkpoint in a cancelled scope raises, unless the teardown is shielded from it.
            await anyio.lowlevel.checkpoint()
            await super().on_deactivate(ctx)

    async def cancels(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        scope.cancel()
        await anyio.lowlevel.checkpoint()
        raise NotImplementedError  # pragma: no cover

    agent = Agent(
        FunctionModel(cancels), capabilities=[Slow(log=log, id='audit', with_toolset=False)], deps_type=type(None)
    )
    with scope:
        await agent.run('hi')

    assert scope.cancelled_caught
    assert log == ['audit: before_run', 'audit: activate (active=True)', 'audit: deactivate']


async def test_a_failing_on_deactivate_does_not_replace_the_cancellation_of_a_run() -> None:
    """The cancellation stays what the run leaves with, so the scope that cancelled it catches it, after every capability deactivated.

    What `on_deactivate` raised is in the cancellation's notes, so its traceback still shows it.
    """
    log: list[str] = []
    scope = anyio.CancelScope()
    cancelled: list[BaseException] = []

    async def cancels(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        scope.cancel()
        await anyio.lowlevel.checkpoint()
        raise NotImplementedError  # pragma: no cover

    agent = Agent(
        FunctionModel(cancels),
        capabilities=[
            _recorder('first', log, with_toolset=False),
            _recorder('second', log, fail_deactivate=True, with_toolset=False),
        ],
        deps_type=type(None),
    )
    with scope:
        try:
            await agent.run('hi')
        except anyio.get_cancelled_exc_class() as error:
            cancelled.append(error)
            raise

    assert scope.cancelled_caught
    assert log[-2:] == ['second: deactivate', 'first: deactivate']
    assert cancelled[0].__notes__ == [
        "Deactivating the capabilities also failed: RuntimeError('second cannot deactivate')"
    ]


@pytest.mark.parametrize('ending', ['ends', 'fails', 'is cancelled'])
async def test_in_flight_work_stops_before_capabilities_deactivate(ending: str) -> None:
    """Work started on `ctx.in_flight` may use what `on_deactivate` releases, so it stops first, with toolsets still open."""
    log: list[str] = []
    scope = anyio.CancelScope()
    started = anyio.Event()

    @dataclass
    class Leasing(_Recorder):
        async def on_activate(self, ctx: RunContext[None]) -> None:
            await super().on_activate(ctx)

            async def uses_the_lease() -> None:
                started.set()
                try:
                    await anyio.sleep_forever()
                finally:
                    log.append('in-flight work stopped')

            ctx.in_flight.start(uses_the_lease, kind='test', name='watcher', id='watcher', on_end='cancel')

        async def after_run(self, ctx: RunContext[None], *, result: AgentRunResult[str]) -> AgentRunResult[str]:
            log.append(f'{self.id}: after_run')
            return result

    async def model_fn(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        await started.wait()
        log.append('model request')
        if ending == 'fails':
            raise RuntimeError('model down')
        if ending == 'is cancelled':
            scope.cancel()
            await anyio.lowlevel.checkpoint()
        return ModelResponse(parts=[TextPart('done')])

    agent = Agent(FunctionModel(model_fn), capabilities=[Leasing(log=log, id='audit')], deps_type=type(None))

    with scope:
        if ending == 'fails':
            with pytest.raises(RuntimeError, match='model down'):
                await agent.run('hi')
        else:
            await agent.run('hi')

    assert scope.cancelled_caught == (ending == 'is cancelled')
    # Only a run that ends reaches `after_run`.
    after_run = ['audit: after_run'] if ending == 'ends' else []
    assert log == [
        'audit: before_run',
        'audit: toolset enter',
        'audit: activate (active=True)',
        'model request',
        'in-flight work stopped',
        'audit: deactivate',
        *after_run,
        'audit: toolset exit',
    ]


_WRAP_RUN_VAR: ContextVar[str | None] = ContextVar('test_capability_activation.wrap_run_var', default=None)


async def test_on_deactivate_sees_its_runs_context_with_two_runs_iterated_from_one_task() -> None:
    """`on_deactivate` is a step of its run, as the toolset's exit is: with two runs iterated from one task, each
    sees its own run as the current one, and the values its `wrap_run` set as its own steps last left them."""
    seen: list[tuple[str, bool, str | None]] = []

    @dataclass
    class Scoped(AbstractCapability[str]):
        async def wrap_run(self, ctx: RunContext[str], *, handler: WrapRunHandler) -> AgentRunResult[object]:
            token = _WRAP_RUN_VAR.set(ctx.deps)
            try:
                return await handler()
            finally:
                _WRAP_RUN_VAR.reset(token)

        async def before_node_run(self, ctx: RunContext[str], *, node: AgentNode[str]) -> AgentNode[str]:
            _WRAP_RUN_VAR.set(f'{ctx.deps} after a step')
            return node

        async def on_deactivate(self, ctx: RunContext[str]) -> None:
            current = get_current_run_context()
            seen.append((ctx.deps, current is not None and current.run_id == ctx.run_id, _WRAP_RUN_VAR.get()))

    agent = Agent(FunctionModel(_answers([])), capabilities=[Scoped()], deps_type=str)
    async with agent.iter('a', deps='A') as run_a:
        async with agent.iter('b', deps='B') as run_b:
            async for _ in run_b:
                pass
            async for _ in run_a:
                pass

    assert seen == [('B', True, 'B after a step'), ('A', True, 'A after a step')]


async def test_a_failing_on_activate_at_the_start_fails_the_run_and_deactivates_the_rest() -> None:
    log: list[str] = []
    agent = Agent(
        FunctionModel(_answers(log)),
        capabilities=[
            _recorder('first', log, with_toolset=False),
            _recorder('second', log, fail_activate=1, with_toolset=False),
        ],
        deps_type=type(None),
    )

    with pytest.raises(RuntimeError, match='second cannot activate'):
        await agent.run('hi')

    assert log == ['first: before_run', 'second: before_run', 'first: activate (active=True)', 'first: deactivate']


async def test_a_failing_on_activate_at_the_start_reaches_the_node_and_run_error_hooks() -> None:
    """It's raised from the first step's node, so `on_node_run_error` sees it and `on_run_error` can recover the run."""
    log: list[str] = []

    @dataclass
    class _Recovers(AbstractCapability[None]):
        async def on_node_run_error(
            self, ctx: RunContext[None], *, node: AgentNode[None], error: Exception
        ) -> NoReturn:
            log.append(f'{type(node).__name__} error: {error}')
            raise error

        async def on_run_error(self, ctx: RunContext[None], *, error: BaseException) -> AgentRunResult[str]:
            log.append(f'run error: {error}')
            return AgentRunResult(output='recovered')

    agent = Agent(
        FunctionModel(_answers(log)),
        capabilities=[_Recovers(), _recorder('audit', log, fail_activate=1, with_toolset=False)],
        deps_type=type(None),
    )

    result = await agent.run('hi')

    assert result.output == 'recovered'
    assert log == snapshot(
        [
            'audit: before_run',
            'ModelRequestNode error: audit cannot activate',
            'run error: audit cannot activate',
        ]
    )


async def test_a_failing_on_activate_for_a_load_by_the_model_is_a_readable_load_failure() -> None:
    log: list[str] = []
    capability = _recorder('billing', log, deferred=True, fail_activate=1)
    agent = Agent(FunctionModel(_loads(log, 'billing')), capabilities=[capability], deps_type=type(None))

    result = await agent.run('hi')

    # The model reads only the error's type, not its message.
    assert "Couldn't load capability 'billing'" in str(result.output)
    assert '(RuntimeError)' in str(result.output)
    assert 'billing cannot activate' not in str(result.output)
    # Its toolset is exited again, it stays unloaded, and it was never active to deactivate.
    assert log == snapshot(['model request', 'billing: toolset enter', 'billing: toolset exit', 'model request'])


@pytest.mark.parametrize(
    'error',
    [UserError('billing is misconfigured'), UsageLimitExceeded('billing is over its limit')],
    ids=['user_error', 'usage_limit'],
)
async def test_our_own_error_from_on_activate_for_a_load_by_the_model_fails_the_run(
    error: UserError | AgentRunError,
) -> None:
    """Our own errors, which the model can't fix, are raised as they are, as for an always-on capability (#19385)."""
    log: list[str] = []

    @dataclass
    class _Failing(_Recorder):
        async def on_activate(self, ctx: RunContext[None]) -> None:
            raise error

    capability = _Failing(log=log, id='billing', description='The billing.', defer_loading=True)
    agent = Agent(FunctionModel(_loads(log, 'billing')), capabilities=[capability], deps_type=type(None))

    with pytest.raises(type(error)) as raised:
        await agent.run('hi')

    assert raised.value is error

    # Its toolset is exited again, and it was never active to deactivate.
    assert log == snapshot(['model request', 'billing: toolset enter', 'billing: toolset exit'])


async def test_a_failed_activation_of_a_group_deactivates_the_children_it_had_activated() -> None:
    log: list[str] = []
    group = CombinedCapability[None](
        [_recorder('one', log, with_toolset=False), _recorder('two', log, fail_activate=1, with_toolset=False)],
        id='group',
        description='A group.',
        defer_loading=True,
    )
    agent = Agent(FunctionModel(_loads(log, 'group')), capabilities=[group], deps_type=type(None))

    result = await agent.run('hi')

    assert "Couldn't load capability 'group'" in str(result.output)
    assert log == ['model request', 'one: activate (active=True)', 'one: deactivate', 'model request']


async def test_a_failing_rollback_is_raised_with_the_failed_activation() -> None:
    log: list[str] = []
    group = CombinedCapability[None](
        [
            _recorder('one', log, fail_deactivate=True, with_toolset=False),
            _recorder('two', log, fail_activate=1, with_toolset=False),
        ],
        id='group',
        description='A group.',
        defer_loading=True,
    )
    hooks = Hooks[None]()

    @hooks.on.before_run
    def load(ctx: RunContext[None]) -> None:
        # Loaded from code, so the failure reaches the application rather than being reported to the model.
        ctx.load_capability('group')

    agent = Agent(FunctionModel(_answers(log)), capabilities=[group, hooks], deps_type=type(None))

    with pytest.raises(ExceptionGroup) as exc_info:
        await agent.run('hi')

    assert [str(error) for error in exc_info.value.exceptions] == ['two cannot activate', 'one cannot deactivate']
    assert log == ['one: activate (active=True)', 'one: deactivate']


async def test_every_on_deactivate_runs_and_its_failures_are_raised_afterwards() -> None:
    log: list[str] = []
    agent = Agent(
        FunctionModel(_answers(log)),
        capabilities=[
            _recorder('first', log, fail_deactivate=True, with_toolset=False),
            _recorder('second', log, with_toolset=False),
            _recorder('third', log, fail_deactivate=True, with_toolset=False),
        ],
        deps_type=type(None),
    )

    with pytest.raises(ExceptionGroup) as exc_info:
        await agent.run('hi')

    assert sorted(str(error) for error in exc_info.value.exceptions) == [
        'first cannot deactivate',
        'third cannot deactivate',
    ]
    assert log[-3:] == ['third: deactivate', 'second: deactivate', 'first: deactivate']

    single = Agent(
        FunctionModel(_answers([])),
        capabilities=[_recorder('only', [], fail_deactivate=True, with_toolset=False)],
        deps_type=type(None),
    )
    with pytest.raises(RuntimeError, match='only cannot deactivate'):
        await single.run('hi')


async def test_a_load_whose_tool_listing_fails_after_activation_deactivates_it_before_exiting_its_toolsets() -> None:
    log: list[str] = []
    capability = _recorder('billing', log, deferred=True, fail_relisting=True)
    agent = Agent(FunctionModel(_loads(log, 'billing')), capabilities=[capability], deps_type=type(None))

    result = await agent.run('hi')

    assert '(RuntimeError)' in str(result.output)
    # Not left active with a lease held: the hook's work is undone, then the toolset exits.
    assert log == snapshot(
        [
            'model request',
            'billing: toolset enter',
            'billing: activate (active=True)',
            'billing: deactivate',
            'billing: toolset exit',
            'model request',
        ]
    )


async def test_a_failed_load_does_not_deactivate_a_sibling_load_from_the_same_response() -> None:
    """A load that fails rolls back only what it activated, not a load of another capability running beside it."""
    log: list[str] = []
    audit_activated = anyio.Event()

    @dataclass
    class _Audit(_Recorder):
        async def on_activate(self, ctx: RunContext[None]) -> None:
            await super().on_activate(ctx)
            audit_activated.set()

    @dataclass
    class _Billing(_Recorder):
        async def on_activate(self, ctx: RunContext[None]) -> None:
            # Its listing fails only once the sibling load's activation has landed.
            await audit_activated.wait()
            await super().on_activate(ctx)

    def model_fn(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        log.append('model request')
        if len(messages) == 1:
            return ModelResponse(
                parts=[
                    ToolCallPart('load_capability', {'id': 'billing'}),
                    ToolCallPart('load_capability', {'id': 'audit'}),
                ]
            )
        return ModelResponse(parts=[TextPart('done')])

    agent = Agent(
        FunctionModel(model_fn),
        capabilities=[
            _Billing(log=log, id='billing', description='The billing.', defer_loading=True, fail_relisting=True),
            _Audit(log=log, id='audit', description='The audit.', defer_loading=True),
        ],
        deps_type=type(None),
    )

    result = await agent.run('hi')

    assert result.output == 'done'
    # The audit load succeeded, so it stays active until the run ends and is deactivated once, then.
    assert log.count('audit: activate (active=True)') == 1
    assert log.count('audit: deactivate') == 1
    assert log[-2:] == ['audit: deactivate', 'audit: toolset exit']


async def test_a_cancelled_activation_of_a_group_deactivates_the_children_it_had_activated() -> None:
    log: list[str] = []
    group = CombinedCapability[None](
        [_recorder('one', log, with_toolset=False), _recorder('two', log, cancel_activate=True, with_toolset=False)],
        id='group',
        description='A group.',
        defer_loading=True,
    )
    hooks = Hooks[None]()

    @hooks.on.before_run
    def load(ctx: RunContext[None]) -> None:
        ctx.load_capability('group')

    agent = Agent(FunctionModel(_answers(log)), capabilities=[group, hooks], deps_type=type(None))

    with pytest.raises(anyio.get_cancelled_exc_class()):
        await agent.run('hi')

    assert log == ['one: activate (active=True)', 'one: deactivate']


async def test_a_failing_rollback_of_a_cancelled_activation_of_a_group_is_noted_on_the_cancellation() -> None:
    """What rolling back the children raised isn't raised over the cancellation, but is in its notes."""
    log: list[str] = []
    raised: list[BaseException] = []

    @dataclass
    class _Cancels(_Recorder):
        async def on_activate(self, ctx: RunContext[None]) -> None:
            cancellation = anyio.get_cancelled_exc_class()()
            raised.append(cancellation)
            raise cancellation

    group = CombinedCapability[None](
        [
            _recorder('one', log, fail_deactivate=True, with_toolset=False),
            _Cancels(log=log, id='two', with_toolset=False),
        ],
        id='group',
        description='A group.',
        defer_loading=True,
    )
    hooks = Hooks[None]()

    @hooks.on.before_run
    def load(ctx: RunContext[None]) -> None:
        ctx.load_capability('group')

    agent = Agent(FunctionModel(_answers(log)), capabilities=[group, hooks], deps_type=type(None))

    with pytest.raises(anyio.get_cancelled_exc_class()):
        await agent.run('hi')

    assert log == ['one: activate (active=True)', 'one: deactivate']
    assert raised[0].__notes__ == ["Rolling back the activation also failed: RuntimeError('one cannot deactivate')"]


async def test_a_cancelled_load_by_the_model_exits_the_toolsets_it_entered() -> None:
    log: list[str] = []
    capability = _recorder('billing', log, deferred=True, cancel_activate=True)
    agent = Agent(FunctionModel(_loads(log, 'billing')), capabilities=[capability], deps_type=type(None))

    with pytest.raises(anyio.get_cancelled_exc_class()):
        await agent.run('hi')

    assert log == ['model request', 'billing: toolset enter', 'billing: toolset exit']


async def test_a_failing_rollback_of_a_cancelled_load_by_the_model_is_noted_on_the_cancellation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A load cancelled after its capability activated deactivates it; what that raised is in the cancellation's notes."""
    log: list[str] = []
    raised: list[BaseException] = []

    def cancels(*args: object) -> None:
        # The last step of the load, once the capability activated and its tools were listed again. Those listings
        # run in a task group, which drops a cancellation a task raises itself, so the load is cancelled here.
        cancellation = anyio.get_cancelled_exc_class()()
        raised.append(cancellation)
        raise cancellation

    monkeypatch.setattr(_deferred_capability_loader, '_refuse_gated_tools_in_session', cancels)
    capability = _recorder('billing', log, deferred=True, fail_deactivate=True)
    agent = Agent(FunctionModel(_loads(log, 'billing')), capabilities=[capability], deps_type=type(None))

    with pytest.raises(anyio.get_cancelled_exc_class()):
        await agent.run('hi')

    assert log == snapshot(
        [
            'model request',
            'billing: toolset enter',
            'billing: activate (active=True)',
            'billing: deactivate',
            'billing: toolset exit',
        ]
    )
    assert raised[0].__notes__ == ["Rolling back the load also failed: RuntimeError('billing cannot deactivate')"]


async def test_every_on_deactivate_callback_of_one_hooks_runs_when_one_fails() -> None:
    log: list[str] = []
    hooks = Hooks[None]()

    @hooks.on.deactivate
    def first(ctx: RunContext[None]) -> None:
        log.append('first')
        raise RuntimeError('first failed')

    @hooks.on.deactivate
    def second(ctx: RunContext[None]) -> None:
        log.append('second')

    with pytest.raises(RuntimeError, match='first failed'):
        await Agent(FunctionModel(_answers([])), capabilities=[hooks], deps_type=type(None)).run('hi')

    assert log == ['first', 'second']


async def test_several_failing_on_deactivate_callbacks_of_one_hooks_are_raised_together() -> None:
    hooks = Hooks[None]()

    @hooks.on.deactivate
    def first(ctx: RunContext[None]) -> None:
        raise RuntimeError('first failed')

    @hooks.on.deactivate
    def second(ctx: RunContext[None]) -> None:
        raise RuntimeError('second failed')

    with pytest.raises(ExceptionGroup) as exc_info:
        await Agent(FunctionModel(_answers([])), capabilities=[hooks], deps_type=type(None)).run('hi')

    assert sorted(str(error) for error in exc_info.value.exceptions) == ['first failed', 'second failed']


async def test_a_load_that_fails_and_cannot_deactivate_what_it_activated_reports_both_failures(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    log: list[str] = []
    raised: list[Exception] = []
    original = _deferred_capability_loader._raise_load_failure  # pyright: ignore[reportPrivateUsage]

    def record(
        ctx: RunContext[None], capability_id: str, error: Exception, spec: DurabilityEngineSpec | None
    ) -> NoReturn:
        raised.append(error)
        original(ctx, capability_id, error, spec)

    # The model is only told the first failure's type, so capture the full error the load fails with.
    monkeypatch.setattr(_deferred_capability_loader, '_raise_load_failure', record)
    capability = _recorder('billing', log, deferred=True, fail_relisting=True, fail_deactivate=True)
    agent = Agent(FunctionModel(_loads(log, 'billing')), capabilities=[capability], deps_type=type(None))

    result = await agent.run('hi')

    assert "Couldn't load capability 'billing'" in str(result.output)
    assert 'billing: deactivate' in log
    assert log.count('billing: toolset exit') == 1
    [error] = raised
    with pytest.raises(ExceptionGroup) as exc_info:  # types the group's exceptions, as the tests above do
        raise error
    assert [str(failure) for failure in exc_info.value.exceptions] == ['listing failed', 'billing cannot deactivate']


async def test_wrappers_and_hooks_receive_the_pair() -> None:
    log: list[str] = []
    hooks = Hooks[None]()

    @hooks.on.activate
    async def activate(ctx: RunContext[None]) -> None:
        log.append('hooks: activate')

    @hooks.on.deactivate(timeout=5)
    def deactivate(ctx: RunContext[None]) -> None:
        log.append('hooks: deactivate')

    agent = Agent(
        FunctionModel(_answers(log)),
        capabilities=[WrapperCapability(wrapped=_recorder('audit', log, with_toolset=False)), hooks],
        deps_type=type(None),
    )

    await agent.run('hi')

    assert [line for line in log if 'activate' in line] == [
        'audit: activate (active=True)',
        'hooks: activate',
        'hooks: deactivate',
        'audit: deactivate',
    ]


async def test_hooks_takes_the_pair_as_constructor_arguments() -> None:
    log: list[str] = []

    async def activate(ctx: RunContext[None]) -> None:
        log.append('activate')

    def deactivate(ctx: RunContext[None]) -> None:
        log.append('deactivate')

    agent = Agent(
        FunctionModel(_answers(log)),
        capabilities=[Hooks[None](activate=activate, deactivate=deactivate)],
        deps_type=type(None),
    )

    await agent.run('hi')

    assert log == ['activate', 'model request', 'deactivate']


async def test_a_hooks_instance_whose_activate_callback_fails_runs_none_of_its_deactivate_callbacks() -> None:
    """Callbacks don't come in pairs, so only a separate `Hooks` instance that activated is deactivated again."""
    log: list[str] = []
    paired = Hooks[None]()
    failing = Hooks[None]()

    @paired.on.activate
    def open_paired(ctx: RunContext[None]) -> None:
        log.append('paired: open')

    @paired.on.deactivate
    def close_paired(ctx: RunContext[None]) -> None:
        log.append('paired: close')

    @failing.on.activate
    def open_first(ctx: RunContext[None]) -> None:
        log.append('failing: open first')

    @failing.on.activate
    def open_second(ctx: RunContext[None]) -> None:
        raise RuntimeError('cannot open second')

    @failing.on.deactivate
    def close_failing(ctx: RunContext[None]) -> None:
        log.append('failing: close')  # pragma: no cover

    agent = Agent(FunctionModel(_answers(log)), capabilities=[paired, failing], deps_type=type(None))

    with pytest.raises(RuntimeError, match='cannot open second'):
        await agent.run('hi')

    assert log == ['paired: open', 'failing: open first', 'paired: close']


async def test_a_capability_loaded_from_a_per_step_dynamic_capability_activates_at_the_load() -> None:
    log: list[str] = []
    billing = _recorder('billing', log, deferred=True)
    agent = Agent(
        FunctionModel(_loads(log, 'billing')),
        capabilities=[DynamicCapability[None](lambda ctx: billing, per_run_step=True)],
        deps_type=type(None),
    )

    result = await agent.run('hi')

    # The per-step wrapper is activated at the first request, before `billing` is loaded: the load still activates it.
    assert log == snapshot(
        [
            'model request',
            'billing: toolset enter',
            'billing: activate (active=True)',
            'model request',
            'billing: deactivate',
            'billing: toolset exit',
        ]
    )
    assert "Capability 'billing' loaded" in str(result.output)


async def test_a_failing_on_activate_refuses_the_load_from_a_per_step_dynamic_capability() -> None:
    log: list[str] = []
    billing = _recorder('billing', log, deferred=True, fail_activate=1)
    agent = Agent(
        FunctionModel(_loads(log, 'billing')),
        capabilities=[DynamicCapability[None](lambda ctx: billing, per_run_step=True)],
        deps_type=type(None),
    )

    result = await agent.run('hi')

    assert "Couldn't load capability 'billing'" in str(result.output)
    assert 'billing: deactivate' not in log


def _until_step(capability: AbstractCapability[None], last_step: int, *, back_from: int | None = None):
    """A per-step factory that returns `capability` up to `last_step`, and again from `back_from` on."""

    def factory(ctx: RunContext[None]) -> AbstractCapability[None] | None:
        if ctx.run_step <= last_step or (back_from is not None and ctx.run_step >= back_from):
            return capability
        return None

    return factory


_LEAVES_MID_RUN = 'a loaded capability that leaves mid-run takes its tools out of the request'


@pytest.mark.moves_cache_prefix(reason=_LEAVES_MID_RUN)
async def test_a_capability_a_per_step_dynamic_capability_drops_deactivates_at_that_step() -> None:
    log: list[str] = []
    billing = _recorder('billing', log, deferred=True)
    agent = Agent(
        FunctionModel(_loads(log, 'billing')),
        capabilities=[DynamicCapability[None](_until_step(billing, 1), per_run_step=True)],
        deps_type=type(None),
    )

    await agent.run('hi')

    # Deactivated as the next step drops it, before that step's request, and before its toolset is exited.
    assert log == snapshot(
        [
            'model request',
            'billing: toolset enter',
            'billing: activate (active=True)',
            'billing: deactivate',
            'billing: toolset exit',
            'model request',
        ]
    )


@pytest.mark.moves_cache_prefix(reason=_LEAVES_MID_RUN)
async def test_dropping_a_wrapped_deferred_group_deactivates_each_child_once() -> None:
    log: list[str] = []
    group = CombinedCapability[None](
        [_recorder('one', log, with_toolset=False), _recorder('two', log, with_toolset=False)],
        id='group',
        description='A group.',
        defer_loading=True,
    )
    wrapper = WrapperCapability[None](wrapped=group)
    agent = Agent(
        FunctionModel(_loads(log, 'group')),
        capabilities=[DynamicCapability[None](_until_step(wrapper, 1), per_run_step=True)],
        deps_type=type(None),
    )
    await agent.run('hi')
    assert [line for line in log if line.endswith(': deactivate')] == ['two: deactivate', 'one: deactivate']


@pytest.mark.moves_cache_prefix(reason=_LEAVES_MID_RUN)
async def test_a_capability_loaded_again_after_a_per_step_drop_activates_again() -> None:
    log: list[str] = []
    billing = _recorder('billing', log, deferred=True, with_toolset=False)
    responses = iter(
        [
            ModelResponse(parts=[ToolCallPart('load_capability', {'id': 'billing'})]),
            ModelResponse(parts=[ToolCallPart('wait', {})]),
            ModelResponse(parts=[ToolCallPart('load_capability', {'id': 'billing'})]),
            ModelResponse(parts=[TextPart('done')]),
        ]
    )

    def model_fn(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        log.append('model request')
        return next(responses)

    agent = Agent(
        FunctionModel(model_fn),
        capabilities=[DynamicCapability[None](_until_step(billing, 1, back_from=3), per_run_step=True)],
        deps_type=type(None),
    )

    @agent.tool_plain
    def wait() -> str:
        return 'waited'

    await agent.run('hi')

    assert log == snapshot(
        [
            'model request',
            'billing: activate (active=True)',
            'billing: deactivate',
            'model request',
            'model request',
            'billing: activate (active=True)',
            'model request',
            'billing: deactivate',
        ]
    )


async def test_capabilities_activated_inside_a_per_step_dynamic_capability_deactivate_in_strict_reverse_order() -> None:
    log: list[str] = []
    billing = _recorder('billing', log, deferred=True, with_toolset=False)
    agent = Agent(
        FunctionModel(_loads(log, 'billing')),
        capabilities=[
            DynamicCapability[None](lambda ctx: billing, per_run_step=True),
            _recorder('audit', log, with_toolset=False),
        ],
        deps_type=type(None),
    )

    await agent.run('hi')

    # `billing` was loaded after `audit` was activated, so it's deactivated first.
    assert [line for line in log if 'activate' in line] == snapshot(
        ['audit: activate (active=True)', 'billing: activate (active=True)', 'billing: deactivate', 'audit: deactivate']
    )


@pytest.mark.moves_cache_prefix(reason=_LEAVES_MID_RUN)
async def test_a_failing_on_deactivate_at_a_per_step_drop_fails_the_run_once_and_the_rest_still_deactivate() -> None:
    log: list[str] = []
    billing = _recorder('billing', log, deferred=True, fail_deactivate=True, with_toolset=False)
    agent = Agent(
        FunctionModel(_loads(log, 'billing')),
        capabilities=[
            DynamicCapability[None](_until_step(billing, 1), per_run_step=True),
            _recorder('audit', log, with_toolset=False),
        ],
        deps_type=type(None),
    )

    with pytest.raises(RuntimeError, match='billing cannot deactivate'):
        await agent.run('hi')

    # Raised as at the end of the run; it's out of the activation record, so the end of the run doesn't call it again.
    assert [line for line in log if 'activate' in line] == snapshot(
        ['audit: activate (active=True)', 'billing: activate (active=True)', 'billing: deactivate', 'audit: deactivate']
    )


async def test_a_single_capability_without_a_combination_is_activated() -> None:
    log: list[str] = []
    capability = _recorder('audit', log, with_toolset=False)
    agent = Agent(FunctionModel(_answers(log)), capabilities=[capability], deps_type=type(None))

    await agent.run('hi')

    assert log == ['audit: before_run', 'audit: activate (active=True)', 'model request', 'audit: deactivate']


async def test_a_run_resumed_with_deferred_tool_results_activates_before_it_executes_the_tool() -> None:
    log: list[str] = []

    def calls_the_tool(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        if len(messages) == 1:
            return ModelResponse(parts=[ToolCallPart('refund', {}, tool_call_id='refund')])
        return ModelResponse(parts=[TextPart('refunded')])

    agent = Agent(
        FunctionModel(calls_the_tool),
        capabilities=[_recorder('audit', log, with_toolset=False)],
        output_type=[str, DeferredToolRequests],
        deps_type=type(None),
    )

    @agent.tool_plain(requires_approval=True)
    def refund() -> str:
        log.append('refund')
        return 'done'

    first = await agent.run('hi')
    assert isinstance(first.output, DeferredToolRequests)
    log.clear()

    await agent.run(
        message_history=first.all_messages(),
        deferred_tool_results=DeferredToolResults(approvals={'refund': True}),
    )

    assert log == ['audit: before_run', 'audit: activate (active=True)', 'refund', 'audit: deactivate']


async def test_a_run_resumed_from_a_suspended_response_activates_before_the_request_that_continues_it() -> None:
    log: list[str] = []
    suspended = ModelResponse(parts=[TextPart('working')], provider_response_id='job', state='suspended')

    await Agent(
        FunctionModel(_answers(log)), capabilities=[_recorder('audit', log, with_toolset=False)], deps_type=type(None)
    ).run(message_history=[ModelRequest.user_text_prompt('hi'), suspended])

    assert log == ['audit: before_run', 'audit: activate (active=True)', 'model request', 'audit: deactivate']


@pytest.mark.parametrize('deferred', [False, True])
async def test_the_instance_for_run_returns_receives_the_hooks(deferred: bool) -> None:
    """The hooks fire on the per-run copy `for_run` returns, not on the instance the agent was built with."""
    log: list[str] = []

    @dataclass
    class PerRun(_Recorder):
        copy: bool = False

        async def for_run(self, ctx: RunContext[None]) -> AbstractCapability[None]:
            return PerRun(
                log=self.log, id=self.id, description=self.description, defer_loading=self.defer_loading, copy=True
            )

        async def on_activate(self, ctx: RunContext[None]) -> None:
            self.log.append(f'activate (copy={self.copy})')

        async def on_deactivate(self, ctx: RunContext[None]) -> None:
            self.log.append(f'deactivate (copy={self.copy})')

    capability = PerRun(log=log, id='billing', description='The billing.' if deferred else None, defer_loading=deferred)
    model = FunctionModel(_loads(log, 'billing') if deferred else _answers(log))
    agent = Agent(model, capabilities=[capability], deps_type=type(None))

    await agent.run('hi')

    assert [line for line in log if 'activate' in line] == ['activate (copy=True)', 'deactivate (copy=True)']


async def test_a_capability_a_per_run_dynamic_capability_returns_activates_at_the_start_and_deactivates_at_the_end() -> (
    None
):
    log: list[str] = []
    agent = Agent(
        FunctionModel(_answers(log)),
        capabilities=[DynamicCapability[None](lambda ctx: _recorder('audit', log, with_toolset=False))],
        deps_type=type(None),
    )

    await agent.run('hi')

    assert log == ['audit: before_run', 'audit: activate (active=True)', 'model request', 'audit: deactivate']


async def test_the_children_of_a_combined_capability_activate_in_order_and_deactivate_in_reverse() -> None:
    log: list[str] = []
    group = CombinedCapability[None](
        [_recorder('one', log, with_toolset=False), _recorder('two', log, with_toolset=False)]
    )
    agent = Agent(
        FunctionModel(_answers(log)),
        capabilities=[group, _recorder('three', log, with_toolset=False)],
        deps_type=type(None),
    )

    await agent.run('hi')

    assert [line for line in log if 'activate' in line] == snapshot(
        [
            'one: activate (active=True)',
            'two: activate (active=True)',
            'three: activate (active=True)',
            'three: deactivate',
            'two: deactivate',
            'one: deactivate',
        ]
    )


@dataclass
class _SeesRunError(AbstractCapability[None]):
    """Records the `run_error` each `on_deactivate` sees."""

    seen: list[BaseException | None] = field(default_factory=list[BaseException | None])

    async def on_deactivate(self, ctx: RunContext[None]) -> None:
        self.seen.append(ctx.run_error)


@pytest.mark.parametrize('fails', [False, True], ids=['succeeds', 'fails'])
async def test_on_deactivate_sees_how_the_run_ended(fails: bool) -> None:
    """`ctx.run_error` is the error the run failed with, or `None` when it succeeded (#19527)."""

    def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        if fails:
            return ModelResponse(parts=[ToolCallPart('boom', {}, tool_call_id='boom')])
        return ModelResponse(parts=[TextPart('done')])

    capability = _SeesRunError()
    agent = Agent(FunctionModel(respond), capabilities=[capability], deps_type=type(None))

    @agent.tool_plain
    def boom() -> str:
        raise LookupError('boom')

    if fails:
        with pytest.raises(LookupError, match='boom'):
            await agent.run('hi')
        [error] = capability.seen
        assert isinstance(error, LookupError) and str(error) == 'boom'
    else:
        await agent.run('hi')
        assert capability.seen == [None]


async def test_on_deactivate_sees_the_node_error_not_what_the_caller_raised_instead() -> None:
    """Iterating the run, `on_deactivate` sees the node's own error, as `on_run_error` does, not the exit error.

    The run's exit re-raises the node's error over the one the caller raised in its place, and `on_deactivate` sees
    that error too, rather than the caller's.
    """

    def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        return ModelResponse(parts=[ToolCallPart('boom', {}, tool_call_id='boom')])

    capability = _SeesRunError()
    agent = Agent(FunctionModel(respond), capabilities=[capability], deps_type=type(None))

    @agent.tool_plain
    def boom() -> str:
        raise LookupError('boom')

    with pytest.raises(LookupError, match='boom'):
        async with agent.iter('hi') as agent_run:
            try:
                async for _ in agent_run:
                    pass
            except LookupError:
                raise RuntimeError('the caller gave up')
    [error] = capability.seen
    assert isinstance(error, LookupError) and str(error) == 'boom'


async def test_on_deactivate_sees_an_error_the_caller_raises_when_no_node_failed() -> None:
    """With no node error to prefer, `on_deactivate` sees the error the caller ends the run with."""

    def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        return ModelResponse(parts=[TextPart('done')])

    capability = _SeesRunError()
    agent = Agent(FunctionModel(respond), capabilities=[capability], deps_type=type(None))

    with pytest.raises(RuntimeError, match='the caller gave up'):
        async with agent.iter('hi') as agent_run:
            async for _ in agent_run:
                pass
            raise RuntimeError('the caller gave up')
    [error] = capability.seen
    assert isinstance(error, RuntimeError) and str(error) == 'the caller gave up'


async def test_on_deactivate_for_an_unload_mid_run_sees_no_run_error() -> None:
    """Unloaded mid-run, the capability is deactivated then, before the run fails, so it sees `None`."""
    calls = [
        ToolCallPart('load_capability', {'id': 'watcher'}, tool_call_id='load'),
        ToolCallPart('unload', {}, tool_call_id='unload'),
        ToolCallPart('boom', {}, tool_call_id='boom'),
    ]

    def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        return ModelResponse(parts=[calls[sum(isinstance(message, ModelResponse) for message in messages)]])

    capability = _SeesRunError(id='watcher', description='Watches.', defer_loading=True)
    agent = Agent(FunctionModel(respond), capabilities=[capability], deps_type=type(None))

    @agent.tool
    def unload(ctx: RunContext[None]) -> str:
        ctx.unload_capability('watcher')
        return 'unloaded'

    @agent.tool_plain
    def boom() -> str:
        raise LookupError('boom')

    with pytest.raises(LookupError, match='boom'):
        await agent.run('hi')
    assert capability.seen == [None]


async def test_on_deactivate_sees_an_error_raised_while_the_run_ends() -> None:
    """A `cancel` callback that fails while a successful run ends fails the run, and `on_deactivate` sees that error."""

    def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        if len(messages) == 1:
            return ModelResponse(parts=[ToolCallPart('start', {}, tool_call_id='start')])
        return ModelResponse(parts=[TextPart('done')])

    capability = _SeesRunError()
    agent = Agent(FunctionModel(respond), capabilities=[capability], deps_type=type(None))

    def fail_to_cancel() -> None:
        raise RuntimeError('process already gone')

    @agent.tool
    async def start(ctx: RunContext[None]) -> str:
        ctx.in_flight.register(kind='test', name='job', id='job', on_end='cancel', cancel=fail_to_cancel)
        return 'started'

    with pytest.raises(RuntimeError, match='process already gone'):
        await agent.run('hi')
    [error] = capability.seen
    assert isinstance(error, RuntimeError) and str(error) == 'process already gone'


async def test_on_deactivate_sees_the_cancellation_of_a_run() -> None:
    """A cancelled run's `on_deactivate` sees the cancellation as `ctx.run_error`."""
    scope = anyio.CancelScope()
    capability = _SeesRunError()

    async def cancels(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        scope.cancel()
        await anyio.lowlevel.checkpoint()
        raise NotImplementedError  # pragma: no cover

    agent = Agent(FunctionModel(cancels), capabilities=[capability], deps_type=type(None))
    with scope:
        await agent.run('hi')

    assert scope.cancelled_caught
    [error] = capability.seen
    assert isinstance(error, anyio.get_cancelled_exc_class())


async def test_a_cancellation_after_a_node_error_the_caller_caught_is_what_the_run_raises() -> None:
    """A node error the caller caught doesn't replace a later cancellation, which `on_deactivate` sees too (#20153)."""
    scope = anyio.CancelScope()
    capability = _SeesRunError()

    def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        return ModelResponse(parts=[ToolCallPart('boom', {}, tool_call_id='boom')])

    agent = Agent(FunctionModel(respond), capabilities=[capability], deps_type=type(None))

    @agent.tool_plain
    def boom() -> str:
        raise LookupError('boom')

    with scope:
        async with agent.iter('hi') as agent_run:
            with pytest.raises(LookupError, match='boom'):
                async for _ in agent_run:
                    pass
            scope.cancel()
            await anyio.lowlevel.checkpoint()

    assert scope.cancelled_caught
    [error] = capability.seen
    assert isinstance(error, anyio.get_cancelled_exc_class())


@dataclass
class _FailsToDeactivate(_SeesRunError):
    async def on_deactivate(self, ctx: RunContext[None]) -> None:
        await super().on_deactivate(ctx)
        raise RuntimeError('cannot deactivate')


@pytest.mark.parametrize('iterated', [False, True], ids=['run', 'iterated'])
async def test_a_cancellation_while_a_failed_run_ends_is_what_the_run_raises(iterated: bool) -> None:
    """Cancelled while it waits for its in-flight work to stop, a failed run raises the cancellation (#20153).

    Not the error the run failed with, nor what a failing `on_deactivate` raised: teardown judges the run by the
    cancellation, which `on_deactivate` sees.
    """
    capability = _FailsToDeactivate()
    run_task: asyncio.Task[None] | None = None

    def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        if len(messages) == 1:
            return ModelResponse(parts=[ToolCallPart('start', {}, tool_call_id='start')])
        raise RuntimeError('model down')

    agent = Agent(FunctionModel(respond), capabilities=[capability], deps_type=type(None))

    async def watches() -> None:
        try:
            await anyio.sleep_forever()
        finally:
            # The failed run cancels this work as it ends, and waits for it to stop: a direct cancel of the run's task,
            # as `asyncio.timeout` sends, arrives during that wait.
            assert run_task is not None
            run_task.cancel()

    @agent.tool
    async def start(ctx: RunContext[None]) -> str:
        ctx.in_flight.start(watches, kind='test', name='watcher', id='watcher', on_end='cancel')
        return 'started'

    async def drive() -> None:
        if iterated:
            async with agent.iter('hi') as agent_run:
                async for _ in agent_run:
                    pass
        else:
            await agent.run('hi')

    run_task = asyncio.create_task(drive())
    await asyncio.wait((run_task,))

    with pytest.raises(asyncio.CancelledError):
        run_task.result()
    [error] = capability.seen
    assert isinstance(error, asyncio.CancelledError)


@dataclass
class _DeclaresDeferredPatch(AbstractCapability[None]):
    """Declares a patch it first asks when it's loaded mid-run, as a port of `before_run` to `on_activate` does."""

    def durable_traits(self) -> DurableTraits:
        return DurableTraits(replay_patches=('tests:always',), deferred_replay_patches=('tests:when_deferred',))


@pytest.mark.parametrize('shape', ['always-on', 'deferred', 'wrapped', 'in-a-group', 'in-a-wrapped-group'])
async def test_deferred_replay_patches_are_asked_as_the_run_starts_only_for_a_deferred_capability(
    monkeypatch: pytest.MonkeyPatch, shape: str
) -> None:
    """A member of a deferred group isn't deferred itself, but the run still asks its patches up front (#19515)."""
    asked: list[str] = []

    async def _patched(self: RunDurability, patch_id: str) -> bool:
        asked.append(patch_id)
        return True

    monkeypatch.setattr(RunDurability, '_patched', _patched)
    asked_before_the_first_request: list[str] = []

    def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        asked_before_the_first_request.extend(asked)
        return ModelResponse(parts=[TextPart('done')])

    capabilities: dict[str, AbstractCapability[None]] = {
        'always-on': _DeclaresDeferredPatch(),
        'deferred': _DeclaresDeferredPatch(id='patched', description='Patched.', defer_loading=True),
        'wrapped': WrapperCapability[None](
            wrapped=_DeclaresDeferredPatch(), id='patched', description='Patched.', defer_loading=True
        ),
        'in-a-group': CombinedCapability[None](
            [_DeclaresDeferredPatch()], id='patched', description='Patched.', defer_loading=True
        ),
        'in-a-wrapped-group': WrapperCapability[None](
            wrapped=CombinedCapability[None](
                [_DeclaresDeferredPatch()], id='patched', description='Patched.', defer_loading=True
            )
        ),
    }
    agent = Agent(FunctionModel(respond), capabilities=[capabilities[shape]], deps_type=type(None))
    await agent.run('hi')

    expected = ['tests:always'] if shape == 'always-on' else ['tests:always', 'tests:when_deferred']
    assert asked == asked_before_the_first_request == expected
