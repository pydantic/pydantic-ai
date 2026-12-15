"""A delegated task is charged to the budgets of the run that started it."""

from __future__ import annotations

from datetime import UTC, datetime

import pytest

from pydantic_ai import Agent
from pydantic_ai.messages import ModelMessage, ModelResponse, TextPart, ToolCallPart
from pydantic_ai.models.function import AgentInfo, FunctionModel
from pydantic_ai.tools import RunContext
from pydantic_ai.usage import RequestUsage, UsageLimits
from pydantic_ai_harness import HarnessDeprecationWarning
from pydantic_ai_harness.code_mode import CodeMode
from pydantic_ai_harness.dynamic_workflow import DynamicWorkflow
from pydantic_ai_harness.spend_limits import (
    Budget,
    InMemorySpendStore,
    SpendLimitExceeded,
    SpendLimits,
    SpendSnapshot,
    Spent,
)
from pydantic_ai_harness.sub_agents import SubAgent, SubAgents
from tests.harness.sub_agents._sent import sent_texts

NOW = datetime(2026, 12, 15, tzinfo=UTC)


def _model(
    delegate_to: str, prompts: list[str] | None = None, offered: dict[str, list[str]] | None = None
) -> FunctionModel:
    """A run delegates once to `delegate_to` (`parent` to `child`, a `self` child to `grandchild`), then answers.

    Every response uses 10 tokens, each request's prompt is appended to `prompts`, and each run's tools go in `offered`.
    """
    tasks = {'parent': 'child', 'child': 'grandchild'} if delegate_to == 'self' else {'parent': 'child'}

    def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        prompt = sent_texts(messages[:1])[-1]
        if prompts is not None:
            prompts.append(prompt)
        if offered is not None:
            offered.setdefault(prompt, [tool.name for tool in info.function_tools])
        usage = RequestUsage(input_tokens=5, output_tokens=5)
        if prompt in tasks and len(messages) == 1:
            call = (
                ToolCallPart('run_workflow', {'code': f'await helper(task="{tasks[prompt]}")'})
                if delegate_to == 'workflow'
                else ToolCallPart('delegate_task', {'agent_name': delegate_to, 'task': tasks[prompt]})
            )
            return ModelResponse(parts=[call], usage=usage)
        return ModelResponse(parts=[TextPart('done')], usage=usage)

    return FunctionModel(respond)


def _agent(
    delegate_to: str,
    *limits: SpendLimits[object],
    prompts: list[str] | None = None,
    shared: SpendLimits[object] | None = None,
) -> Agent[object, str]:
    model = _model(delegate_to, prompts)
    if delegate_to == 'self':
        return Agent(
            model, capabilities=[*limits, SubAgents[object](include_self=True, max_depth=3, agent_folders=None)]
        )
    helper: Agent[object, str] = Agent(model, name='helper')
    if delegate_to == 'workflow':
        return Agent(model, capabilities=[*limits, CodeMode[object](), DynamicWorkflow[object](agents=[helper])])
    sub_agents = SubAgents[object](
        agents=[SubAgent(helper)], agent_folders=None, shared_capabilities=[shared] if shared is not None else []
    )
    return Agent(model, capabilities=[*limits, sub_agents])


def _counters(store: InMemorySpendStore, *windows: str, id: str = 'spend_limits') -> SpendLimits[object]:
    budgets = [Budget[object](window=window) for window in windows]  # pyright: ignore[reportArgumentType]
    return SpendLimits(budgets=budgets, store=store, clock=lambda: NOW, on_unpriced='zero', id=id)


def _spent(requests: int) -> Spent:
    return Spent(tokens=10 * requests, requests=requests, unpriced_requests=requests)


@pytest.mark.parametrize(
    ('delegate_to', 'requested'),
    [
        ('self', ['parent', 'child', 'grandchild', 'child', 'parent']),
        ('helper', ['parent', 'child', 'parent']),
        ('workflow', ['parent', 'child', 'parent']),
    ],
)
async def test_delegated_spend_is_charged_to_the_first_run_once(delegate_to: str, requested: list[str]) -> None:
    """A `self` delegate also delegates, so its child is charged to the first run too."""
    store = InMemorySpendStore()
    prompts: list[str] = []
    limits = _counters(store, 'run', 'conversation', 'day')
    await _agent(delegate_to, limits, prompts=prompts).run('parent', run_id='parent-run', conversation_id='parent-conv')

    assert prompts == requested
    keys = ['default|run|*|parent-run', 'default|conversation|*|parent-conv', 'default|day|*|2026-12-15']
    assert await store.get_many(keys) == dict.fromkeys(keys, _spent(len(requested)))


@pytest.mark.parametrize('delegate_to', ['self', 'helper', 'workflow'])
async def test_delegated_spend_counts_against_the_parent_run_ceiling(delegate_to: str) -> None:
    limits = SpendLimits(budgets=[Budget[object](tokens=15, window='run')], on_unpriced='zero')
    with pytest.raises(SpendLimitExceeded, match='used 20 of 15 tokens'):
        await _agent(delegate_to, limits).run('parent')


async def test_an_exhausted_parent_budget_refuses_the_delegate_first_request() -> None:
    prompts: list[str] = []
    limits = SpendLimits(budgets=[Budget[object](tokens=10, window='run')], on_unpriced='zero')
    with pytest.raises(SpendLimitExceeded, match='used 10 of 10 tokens'):
        await _agent('helper', limits, prompts=prompts).run('parent')
    assert prompts == ['parent']


async def test_every_spend_limits_of_the_parent_is_passed_on() -> None:
    first, second = InMemorySpendStore(), InMemorySpendStore()
    limits = [_counters(first, 'run'), _counters(second, 'run', id='second')]
    await _agent('helper', *limits).run('parent', run_id='parent-run')

    for store in (first, second):
        assert await store.get_many(['default|run|*|parent-run']) == {'default|run|*|parent-run': _spent(3)}


@pytest.mark.parametrize('where', ['agent', 'function', 'shared', 'shared-function'])
async def test_a_delegate_keeps_its_own_spend_limits(where: str) -> None:
    parent, child = InMemorySpendStore(), InMemorySpendStore()
    own = SpendLimits(budgets=[Budget[object](tokens=5, window='total')], store=child, on_unpriced='zero')

    def supply(ctx: RunContext[object]) -> SpendLimits[object]:
        return own

    held = {'agent': [own], 'function': [supply]}.get(where, [])
    shared = {'shared': [own], 'shared-function': [supply]}.get(where, [])
    helper: Agent[object, str] = Agent(_model('helper'), name='helper', capabilities=held)
    sub_agents = SubAgents[object](agents=[SubAgent(helper)], agent_folders=None, shared_capabilities=shared)
    agent = Agent(_model('helper'), capabilities=[_counters(parent, 'total'), sub_agents])

    await agent.run('parent')
    with pytest.raises(SpendLimitExceeded, match='used 10 of 5 tokens'):
        await agent.run('parent')

    # The parent's copy charged the delegate's request, and the delegate's own ceiling refused its second.
    assert await parent.get_many(['default|total|*|total']) == {'default|total|*|total': _spent(4)}
    assert await child.get_many(['default|total|*|total']) == {'default|total|*|total': _spent(1)}


async def test_a_spend_limits_without_an_id_is_not_passed_on() -> None:
    store = InMemorySpendStore()
    limits = SpendLimits(budgets=[Budget[object](window='run')], store=store, on_unpriced='zero', id=None)
    await _agent('helper', limits).run('parent', run_id='parent-run')

    assert await store.get_many(['default|run|*|parent-run']) == {'default|run|*|parent-run': _spent(2)}


def _chain(*limits: list[SpendLimits[object]]) -> Agent[object, str]:
    """Agents each delegating once to the next, the first with `limits[0]` and so on; every response uses 10 tokens."""

    def delegating(to: str | None) -> FunctionModel:
        def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
            usage = RequestUsage(input_tokens=5, output_tokens=5)
            if to is not None and len(messages) == 1:
                call = ToolCallPart('delegate_task', {'agent_name': to, 'task': 'go'})
                return ModelResponse(parts=[call], usage=usage)
            return ModelResponse(parts=[TextPart('done')], usage=usage)

        return FunctionModel(respond)

    agent: Agent[object, str] | None = None
    for depth in reversed(range(len(limits))):
        sub_agents = [SubAgents[object](agents=[SubAgent(agent)], agent_folders=None)] if agent is not None else []
        to = None if agent is None else agent.name
        agent = Agent(delegating(to), name=f'agent{depth}', capabilities=[*limits[depth], *sub_agents])
    assert agent is not None
    return agent


async def test_renamed_copies_do_not_collide_down_a_chain_of_delegates() -> None:
    """Each agent holds its own `SpendLimits` under the default id; the copies passed down take ids of their own."""
    stores = [InMemorySpendStore() for _ in range(3)]
    await _chain(*([_counters(store, 'total')] for store in stores)).run('go')

    key = 'default|total|*|total'
    assert [await store.get_many([key]) for store in stores] == [{key: _spent(n)} for n in (5, 3, 1)]


async def test_a_delegate_with_its_own_usage_limits_still_stops_the_parent() -> None:
    """The parent's first response exhausts the run budget, so the copy refuses the delegate's first request.

    With `usage_limits` set, `SubAgents` reads that refusal as the delegate's own budget running out, and the
    parent's next request is refused before its model is called.
    """
    prompts: list[str] = []
    model = _model('helper', prompts)
    helper: Agent[object, str] = Agent(model, name='helper')
    sub_agents = SubAgents[object](
        agents=[SubAgent(helper, usage_limits=UsageLimits(request_limit=5))], agent_folders=None
    )
    limits = SpendLimits(budgets=[Budget[object](tokens=10, window='run')], on_unpriced='zero')
    with pytest.raises(SpendLimitExceeded, match='used 10 of 10 tokens'):
        await Agent(model, capabilities=[limits, sub_agents]).run('parent')
    assert prompts == ['parent']


def _tooled() -> SpendLimits[object]:
    return SpendLimits(budgets=[Budget[object](window='run')], tools=['get_spend'], on_unpriced='zero')


@pytest.mark.parametrize('own', [True, False])
async def test_a_renamed_copy_brings_no_tools(own: bool) -> None:
    """The parent's `get_spend` neither clashes with the delegate's own nor appears on a delegate that has none."""
    offered: dict[str, list[str]] = {}
    model = _model('helper', offered=offered)
    helper: Agent[object, str] = Agent(model, name='helper', capabilities=[_tooled()] if own else [])
    sub_agents = SubAgents[object](agents=[SubAgent(helper)], agent_folders=None)
    await Agent(model, capabilities=[_tooled(), sub_agents]).run('parent')

    assert ('get_spend' in offered['child']) is own


async def test_a_self_delegate_keeps_its_own_get_spend() -> None:
    offered: dict[str, list[str]] = {}
    sub_agents = SubAgents[object](include_self=True, max_depth=3, agent_folders=None)
    await Agent(_model('self', offered=offered), capabilities=[_tooled(), sub_agents]).run('parent')

    assert 'get_spend' in offered['child']


@pytest.mark.parametrize('window', ['run', 'day'])
async def test_a_counter_the_delegate_own_spend_limits_writes_is_charged_once(window: str) -> None:
    """Each agent has its own `SpendLimits` on one store that applies every entry: the copy leaves shared keys alone."""
    store = InMemorySpendStore(dedup_retain=None)
    helper: Agent[object, str] = Agent(_model('helper'), name='helper', capabilities=[_counters(store, window)])
    sub_agents = SubAgents[object](agents=[SubAgent(helper)], agent_folders=None)
    agent = Agent(_model('helper'), capabilities=[_counters(store, window), sub_agents])
    await agent.run('parent', run_id='parent-run')

    if window == 'day':
        # Both write `default|day|*|<date>`: the helper's own records its request, the parent's copy does not.
        assert await store.get_many(['default|day|*|2026-12-15']) == {'default|day|*|2026-12-15': _spent(3)}
    else:
        # The copy's run counter is the parent's, which the helper's own does not write.
        assert await store.get_many(['default|run|*|parent-run']) == {'default|run|*|parent-run': _spent(3)}


async def test_a_shared_counter_is_charged_once_two_delegations_down() -> None:
    """The first and second agents share a store; the third has no `SpendLimits` and gets both copies."""
    store = InMemorySpendStore(dedup_retain=None)
    await _chain([_counters(store, 'day')], [_counters(store, 'day')], []).run('go')

    assert await store.get_many(['default|day|*|2026-12-15']) == {'default|day|*|2026-12-15': _spent(5)}


async def test_two_spend_limits_sharing_a_counter_still_write_it_for_a_delegate() -> None:
    """Each copy leaves the counter to the delegate's own instances, which write it as they do for the parent."""
    store = InMemorySpendStore(dedup_retain=None)
    limits = [_counters(store, 'day', id='first'), _counters(store, 'day', id='second')]
    prompts: list[str] = []
    await _agent('self', *limits, prompts=prompts).run('parent')

    key = 'default|day|*|2026-12-15'
    assert await store.get_many([key]) == {key: _spent(2 * len(prompts))}


async def test_a_copy_does_not_replace_the_delegate_override() -> None:
    """The delegate shares the parent's `SpendLimits`, and an override swaps in a tighter one, which still applies."""
    parent, child = InMemorySpendStore(), InMemorySpendStore()
    shared = _counters(parent, 'total')
    tighter = SpendLimits(budgets=[Budget[object](tokens=5, window='total')], store=child, on_unpriced='zero')
    helper: Agent[object, str] = Agent(_model('helper'), name='helper', capabilities=[shared])
    sub_agents = SubAgents[object](agents=[SubAgent(helper)], agent_folders=None)
    agent = Agent(_model('helper'), capabilities=[shared, sub_agents])

    with helper.override(capabilities=[tighter]):
        await agent.run('parent')
        with pytest.raises(SpendLimitExceeded, match='used 10 of 5 tokens'):
            await agent.run('parent')

    assert await child.get_many(['default|total|*|total']) == {'default|total|*|total': _spent(1)}


@pytest.mark.parametrize('delegate_to', ['self', 'helper'])
async def test_spend_is_reported_only_by_the_delegate_own_spend_limits(delegate_to: str) -> None:
    """A copy enforces and accrues but does not report: a `self` delegate reports each response once, a helper none.

    `on_spend` is called with each `SpendRecordedEvent`, so counting it counts the events.
    """
    prompts: list[str] = []
    reported: list[SpendSnapshot] = []
    with pytest.warns(HarnessDeprecationWarning, match='on_spend'):
        limits = SpendLimits(budgets=[Budget[object](window='run')], on_unpriced='zero', on_spend=reported.append)
    await _agent(delegate_to, limits, prompts=prompts).run('parent')

    assert len(reported) == (len(prompts) if delegate_to == 'self' else prompts.count('parent'))
