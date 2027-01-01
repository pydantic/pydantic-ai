"""Tests for `Agent.with_capabilities`."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import pytest
from pydantic import BaseModel

from pydantic_ai import (
    Agent,
    ConcurrencyLimiter,
    FunctionToolset,
    ModelRequest,
    ModelResponse,
    RunContext,
    TextPart,
    UserError,
)
from pydantic_ai.capabilities import AbstractCapability, ModelFallback, ResolveModelId, SelectModel, Thinking
from pydantic_ai.capabilities.abstract import CapabilityOrdering
from pydantic_ai.durable_exec._base import BaseDurabilityCapability
from pydantic_ai.models import Model, ModelRequestContext, ModelResolutionContext
from pydantic_ai.models.function import AgentInfo, FunctionModel
from pydantic_ai.models.test import TestModel
from pydantic_ai.models.wrapper import WrapperModel

from .conftest import try_import

with try_import() as dbos_imports_successful:
    from pydantic_ai.durable_exec.dbos import DBOSDurability

pytestmark = pytest.mark.anyio


@dataclass
class _TraceCap(AbstractCapability[Any]):
    label: str
    events: list[str]
    ordering: CapabilityOrdering | None = None
    bound_count: int = 0

    def get_ordering(self) -> CapabilityOrdering | None:
        return self.ordering

    def for_agent(self, agent: Any) -> _TraceCap:
        self.bound_count += 1
        return self

    async def before_model_request(
        self, ctx: RunContext[Any], request_context: ModelRequestContext
    ) -> ModelRequestContext:
        self.events.append(self.label)
        return request_context


@dataclass
class _MergeableCap(AbstractCapability[Any]):
    tags: tuple[str, ...] = ()
    id: str | None = 'mergeable'

    @classmethod
    def combine(cls, capabilities: Any) -> AbstractCapability[Any]:
        merged = tuple(tag for cap in capabilities for tag in cap.tags)
        return cls(tags=merged, id=capabilities[0].id)

    def get_instructions(self) -> str:
        return 'tags:' + ','.join(self.tags)


@dataclass
class _UnmergeableCap(AbstractCapability[Any]):
    tag: str = 'a'


async def test_derived_matches_single_constructor_dispatch_and_combine() -> None:
    derived_events: list[str] = []
    direct_events: list[str] = []

    a1 = _TraceCap('a', derived_events)
    b1 = _TraceCap('b', derived_events)
    c1 = _TraceCap('outer', derived_events, ordering=CapabilityOrdering(position='outermost'))

    a2 = _TraceCap('a', direct_events)
    b2 = _TraceCap('b', direct_events)
    c2 = _TraceCap('outer', direct_events, ordering=CapabilityOrdering(position='outermost'))

    base = Agent(TestModel(), capabilities=[a1, _MergeableCap(tags=('one',))])
    mid = base.with_capabilities([b1])
    derived = mid.with_capabilities([c1, _MergeableCap(tags=('two',))])
    direct = Agent(
        TestModel(),
        capabilities=[a2, _MergeableCap(tags=('one',)), b2, c2, _MergeableCap(tags=('two',))],
    )

    seen_derived: list[str | None] = []
    seen_direct: list[str | None] = []

    def capture(target: list[str | None]) -> FunctionModel:
        def respond(_msgs: list[ModelRequest | ModelResponse], info: AgentInfo) -> ModelResponse:
            target.append(info.instructions)
            return ModelResponse(parts=[TextPart('ok')])

        return FunctionModel(respond)

    await derived.run('hi', model=capture(seen_derived))
    await direct.run('hi', model=capture(seen_direct))

    assert derived_events == direct_events == ['outer', 'a', 'b']
    assert seen_derived == seen_direct == ['tags:one,two']


async def test_capability_func_and_unmergeable_duplicate_ids() -> None:
    events: list[str] = []

    def dynamic_cap(_ctx: RunContext[Any]) -> AbstractCapability[Any]:
        return _TraceCap('dyn', events)

    derived = Agent(TestModel()).with_capabilities([dynamic_cap])
    await derived.run('hi')
    assert events == ['dyn']

    base = Agent(TestModel(), capabilities=[_UnmergeableCap(tag='a', id='dup')])
    with pytest.raises(UserError, match='dup'):
        base.with_capabilities([_UnmergeableCap(tag='b', id='dup')])


async def test_structured_output_validators_do_not_leak_across_derived_and_source() -> None:
    class Answer(BaseModel):
        value: str

    source = Agent(TestModel(), output_type=Answer)
    derived = source.with_capabilities([])

    validator_calls: list[str] = []

    @derived.output_validator
    def mark_derived(ans: Answer) -> Answer:
        validator_calls.append(ans.value)
        return Answer(value=f'validated:{ans.value}')

    # Run derived first so any shared OutputToolset mutation would poison source.
    res_drv = await derived.run('hi')
    res_src = await source.run('hi')

    assert res_drv.output.value.startswith('validated:')
    assert not res_src.output.value.startswith('validated:')
    assert len(validator_calls) == 1


async def test_tools_toolsets_instructions_and_system_prompts_are_isolated() -> None:
    source = Agent(TestModel(), name='source', instructions='base', system_prompt='sys-base')

    @source.tool_plain
    def base_tool() -> str:
        return 'base'

    @source.instructions
    def base_instr() -> str:
        return 'from-source'

    @source.system_prompt
    def base_sys() -> str:
        return 'sys-fn-base'

    derived = source.with_capabilities([])

    @source.tool_plain
    def only_on_source() -> str:
        return 'only-source'

    @source.toolset(id='src-ts')
    def src_toolset(_ctx: RunContext[Any]) -> FunctionToolset[Any]:
        ts: FunctionToolset[Any] = FunctionToolset()
        ts.add_function(lambda: 'from-src-ts', name='src_ts_tool')
        return ts

    @source.instructions
    def only_source_instr() -> str:
        return 'only-source-instr'

    @source.system_prompt(dynamic=True)
    def only_source_sys() -> str:
        return 'sys-only-src'

    @derived.tool_plain
    def only_on_derived() -> str:
        return 'only-derived'

    @derived.toolset(id='drv-ts')
    def drv_toolset(_ctx: RunContext[Any]) -> FunctionToolset[Any]:
        ts: FunctionToolset[Any] = FunctionToolset()
        ts.add_function(lambda: 'from-drv-ts', name='drv_ts_tool')
        return ts

    @derived.instructions
    def only_derived_instr() -> str:
        return 'only-derived-instr'

    @derived.system_prompt(dynamic=True)
    def only_derived_sys() -> str:
        return 'sys-only-drv'

    seen: dict[str, tuple[str | None, set[str], list[str]]] = {}

    def capture(label: str) -> FunctionModel:
        def respond(msgs: list[ModelRequest | ModelResponse], info: AgentInfo) -> ModelResponse:
            sys_parts = [
                p.content
                for m in msgs
                if isinstance(m, ModelRequest)
                for p in m.parts
                if p.part_kind == 'system-prompt'
            ]
            seen[label] = (info.instructions, {t.name for t in info.function_tools}, sys_parts)
            return ModelResponse(parts=[TextPart('ok')])

        return FunctionModel(respond)

    await source.run('hi', model=capture('src'))
    await derived.run('hi', model=capture('drv'))
    await source.run('hi', model=TestModel())
    await derived.run('hi', model=TestModel())

    src_instr, src_tools, src_sys = seen['src']
    drv_instr, drv_tools, drv_sys = seen['drv']

    assert src_instr is not None and 'only-source-instr' in src_instr and 'only-derived-instr' not in src_instr
    assert drv_instr is not None and 'only-derived-instr' in drv_instr and 'only-source-instr' not in drv_instr
    assert src_tools == {'base_tool', 'only_on_source', 'src_ts_tool'}
    assert drv_tools == {'base_tool', 'only_on_derived', 'drv_ts_tool'}
    assert 'sys-only-src' in src_sys and 'sys-only-drv' not in src_sys
    assert 'sys-only-drv' in drv_sys and 'sys-only-src' not in drv_sys


async def test_events_state_and_setters_are_isolated() -> None:
    source = Agent(TestModel(), name='source', description='orig')
    seen_inherited: list[str] = []

    @source.on_event
    def on_src(_ctx: RunContext[Any], _event: Any) -> None:
        seen_inherited.append('inherited')

    @source.state(authority='operator')
    def counter() -> int:
        return 1

    derived = source.with_capabilities([])

    source.name = 'source-mutated'
    source.description = 'source-desc'
    source.instrument = True
    only_src_events: list[str] = []

    @source.on_event
    def only_source_event(_ctx: RunContext[Any], _event: Any) -> None:
        only_src_events.append('only-src')

    @source.state(authority='operator')
    def src_only() -> int:
        return 2

    derived.name = 'derived-mutated'
    derived.description = 'derived-desc'
    only_drv_events: list[str] = []

    @derived.on_event
    def only_derived_event(_ctx: RunContext[Any], _event: Any) -> None:
        only_drv_events.append('only-drv')

    @derived.state(authority='operator')
    def drv_only() -> int:
        return 3

    assert (source.name, derived.name) == ('source-mutated', 'derived-mutated')
    assert (source.description, derived.description) == ('source-desc', 'derived-desc')
    assert (source.instrument, derived.instrument) == (True, None)
    assert set(source._state) == {'counter', 'src_only'}  # pyright: ignore[reportPrivateUsage]
    assert set(derived._state) == {'counter', 'drv_only'}  # pyright: ignore[reportPrivateUsage]

    seen_inherited.clear()
    await derived.run('hi')
    assert seen_inherited and only_drv_events and not only_src_events

    seen_inherited.clear()
    only_drv_events.clear()
    await source.run('hi')
    assert seen_inherited and only_src_events and not only_drv_events


async def test_resolve_model_id_and_model_setter_without_defer_model_check() -> None:
    resolved_ids: list[str] = []

    def resolve(_ctx: ModelResolutionContext[Any], model_id: str) -> Model | None:
        resolved_ids.append(model_id)
        return TestModel(custom_output_text=f'resolved:{model_id}')

    # Agent('test') inferred its string model eagerly; adding ResolveModelId restores the original string.
    eager = Agent('test', name='eager')
    assert isinstance(eager.model, TestModel)
    derived = eager.with_capabilities([ResolveModelId(resolve)])
    res = await derived.run('hi')
    assert res.output == 'resolved:test'
    assert resolved_ids == ['test']

    # Model string assigned via setter must not be eagerly inferred by with_capabilities([]).
    by_setter = Agent(TestModel(), name='by-setter')
    by_setter.model = 'unregistered:custom-model'
    cloned = by_setter.with_capabilities([])
    assert cloned.model == 'unregistered:custom-model'


async def test_for_agent_sees_raw_model_string() -> None:
    seen_in_for_agent: list[Any] = []

    @dataclass
    class _ModelSpy(AbstractCapability[Any]):
        def for_agent(self, agent: Any) -> _ModelSpy:
            seen_in_for_agent.append(agent.model)
            return self

    direct = Agent('test', name='spy-direct', capabilities=[_ModelSpy()])
    base = Agent('test', name='spy-derived')
    derived = base.with_capabilities([_ModelSpy()])
    assert seen_in_for_agent == ['test', 'test']
    assert isinstance(direct.model, TestModel)
    assert isinstance(derived.model, TestModel)


@pytest.mark.skipif(not dbos_imports_successful(), reason='dbos not installed')
async def test_durability_default_model_id_matches_direct_construction() -> None:
    d_direct = Agent('test', name='dur-direct', capabilities=[DBOSDurability()])
    d_derived = Agent('test', name='dur-derived').with_capabilities([DBOSDurability()])

    dur_direct = BaseDurabilityCapability.from_agent(d_direct)
    dur_derived = BaseDurabilityCapability.from_agent(d_derived)
    assert dur_direct is not None and dur_derived is not None
    assert dur_derived._default_model_id == dur_direct._default_model_id == 'test'  # pyright: ignore[reportPrivateUsage]


async def test_max_concurrency_is_isolated_for_int_and_shared_for_explicit_limiter() -> None:
    source = Agent(TestModel(custom_output_text='inner'), max_concurrency=1)
    derived = source.with_capabilities([])

    @derived.tool_plain
    async def call_source() -> str:
        return (await source.run('nested')).output

    # Would raise "already holds a slot" if max_concurrency=1 shared one limiter.
    res = await derived.run('go')
    assert 'inner' in res.output

    shared = ConcurrencyLimiter(max_running=2)
    s2 = Agent(TestModel(), max_concurrency=shared)
    d2 = s2.with_capabilities([])
    assert d2._concurrency_limiter is shared  # pyright: ignore[reportPrivateUsage]


async def test_override_and_entered_state_are_not_carried_over_while_active() -> None:
    base = Agent(TestModel(custom_output_text='base'), name='base-name')

    async with base:
        with base.override(name='temp-override', model=TestModel(custom_output_text='overridden')):
            derived = base.with_capabilities([])
            # Assert WHILE the override and async-with on `base` are still active!
            assert derived.name == 'base-name'
            assert derived._entered_count == 0  # pyright: ignore[reportPrivateUsage]
            assert derived._exit_stack is None  # pyright: ignore[reportPrivateUsage]
            res = await derived.run('hi')
            assert res.output == 'base'


@pytest.mark.skipif(not dbos_imports_successful(), reason='dbos not installed')
async def test_dbos_durability_rules_and_decorator_toolset() -> None:
    events: list[str] = []
    extra = _TraceCap('extra', events)
    durable_agent = Agent(TestModel(), name='durable-src-2', capabilities=[DBOSDurability()])

    with pytest.raises(UserError, match='DBOSDurability'):
        durable_agent.with_capabilities([extra])
    assert extra.bound_count == 0

    with pytest.raises(UserError, match='DBOSDurability'):
        durable_agent.with_capabilities([])

    with pytest.raises(UserError, match='Configure the model'):
        durable_agent.with_capabilities(model=TestModel())

    # Decorator toolset without id raises when durability binds; with id succeeds.
    unnamed = Agent(TestModel(), name='unnamed-ts-durable')

    @unnamed.toolset
    def no_id_ts(_ctx: RunContext[Any]) -> FunctionToolset[Any]:
        return FunctionToolset()

    with pytest.raises(UserError, match='unique `id`'):
        unnamed.with_capabilities([DBOSDurability()])

    named = Agent(TestModel(), name='named-ts-durable')

    @named.tool_plain
    def ping() -> str:
        return 'pong'

    @named.toolset(id='extra-ts')
    def with_id_ts(_ctx: RunContext[Any]) -> FunctionToolset[Any]:
        ts: FunctionToolset[Any] = FunctionToolset()
        ts.add_function(lambda: 'ok', name='extra_tool')
        return ts

    derived = named.with_capabilities([DBOSDurability()])
    assert 'ping' in derived._function_toolset.tools  # pyright: ignore[reportPrivateUsage]
    res = await derived.run('call ping')
    assert 'pong' in res.output

    # Durability passed via `outer=` still sorts to the innermost tier and binds cleanly.
    outer_dur = Agent(TestModel(custom_output_text='outer-dur'), name='outer-dur-agent').with_capabilities(
        outer=[DBOSDurability()]
    )
    assert BaseDurabilityCapability.from_agent(outer_dur) is not None
    assert (await outer_dur.run('hi')).output == 'outer-dur'

    # Passing a durability capability in both `outer=` and `capabilities=` is rejected before either binds.
    with pytest.raises(UserError, match='only one durable execution engine'):
        Agent(TestModel(), name='two-dur-agent').with_capabilities([DBOSDurability()], outer=[DBOSDurability()])


async def test_peers_with_static_address_cannot_rebind_and_works_in_final_derivation() -> None:
    peers_mod = pytest.importorskip('pydantic_ai_harness.peers')
    Peers = peers_mod.Peers
    InMemoryPeerNetwork = peers_mod.InMemoryPeerNetwork

    net = InMemoryPeerNetwork()
    with_peers = Agent(TestModel(), name='peer-a', capabilities=[Peers(network=net, address='peer-a')])
    with pytest.raises(UserError, match='already'):
        with_peers.with_capabilities([])

    net2 = InMemoryPeerNetwork()
    plain = Agent(TestModel(), name='peer-b')
    final = plain.with_capabilities([Peers(network=net2, address='peer-b')])
    assert final.name == 'peer-b'


async def test_outer_capabilities_ordering_tiers_and_shared_id_combine() -> None:
    events: list[str] = []

    # Default tier: `outer` runs before base capabilities, `capabilities` runs after.
    base = Agent(TestModel(custom_output_text='ok'), capabilities=[_TraceCap('mid', events)])
    wrapped = base.with_capabilities([_TraceCap('inner', events)], outer=[_TraceCap('outer', events)])
    await wrapped.run('hi')
    assert events == ['outer', 'mid', 'inner']

    # `outer=` is list placement, not a tier override: an explicit `position='outermost'` on base still sorts ahead.
    events.clear()
    base_outermost = Agent(
        TestModel(custom_output_text='ok'),
        capabilities=[_TraceCap('user_outermost', events, ordering=CapabilityOrdering(position='outermost'))],
    )
    wrapped_tier = base_outermost.with_capabilities(outer=[_TraceCap('server_default_tier', events)])
    await wrapped_tier.run('hi')
    assert events == ['user_outermost', 'server_default_tier']

    # Within the same `outermost` tier, `outer=` sorts ahead of the source agent's `outermost` capability.
    events.clear()
    wrapped_same_tier = base_outermost.with_capabilities(
        outer=[_TraceCap('server_outermost', events, ordering=CapabilityOrdering(position='outermost'))]
    )
    await wrapped_same_tier.run('hi')
    assert events == ['server_outermost', 'user_outermost']

    # Shared `id` between `outer` and base meets in `combine`: merged capability takes the *last*
    # occurrence's position and later scalar values (base) win.
    @dataclass(kw_only=True)
    class _OrderedMergeCap(AbstractCapability[Any]):
        value: str
        trace: list[str]
        id: str | None = 'shared-policy'

        @classmethod
        def combine(cls, capabilities: Any) -> AbstractCapability[Any]:
            return cls(value=capabilities[-1].value, trace=capabilities[-1].trace, id=capabilities[0].id)

        async def before_model_request(
            self, ctx: RunContext[Any], request_context: ModelRequestContext
        ) -> ModelRequestContext:
            self.trace.append(f'merged:{self.value}')
            return request_context

    events.clear()
    base_with_collision = Agent(
        TestModel(custom_output_text='ok'),
        capabilities=[_TraceCap('middle', events), _OrderedMergeCap(value='from-base', trace=events)],
    )
    merged_pos = base_with_collision.with_capabilities(outer=[_OrderedMergeCap(value='from-outer', trace=events)])
    await merged_pos.run('hi')
    assert events == ['middle', 'merged:from-base']

    base_think = Agent(TestModel(), capabilities=[Thinking(effort='low')])
    merged = base_think.with_capabilities(outer=[Thinking(effort='high')])
    assert [c for c in merged.root_capability.capabilities if isinstance(c, Thinking)][0].effort == 'low'


async def test_model_replacement_precedence_setter_and_failure_isolation() -> None:
    class _Wrapped(WrapperModel):
        pass

    base_model = TestModel(custom_output_text='base')
    base = Agent(base_model, name='model-swap-src')

    wrapped = _Wrapped(TestModel(custom_output_text='wrapped'))
    derived = base.with_capabilities(model=wrapped)
    assert base.model is base_model
    assert derived.model is wrapped
    assert (await base.run('hi')).output == 'base'
    assert (await derived.run('hi')).output == 'wrapped'

    # `model=` only replaces the default model: `SelectModel` and `run(model=...)` still take precedence.
    selected = TestModel(custom_output_text='selected')
    with_select = base.with_capabilities([SelectModel(lambda _ctx: selected)], model=wrapped)
    assert (await with_select.run('hi')).output == 'selected'
    assert (await derived.run('hi', model=TestModel(custom_output_text='per-run'))).output == 'per-run'

    # Passing `model=None` explicitly clears the derived model without mutating source.
    cleared = base.with_capabilities(model=None)
    assert cleared.model is None
    assert base.model is base_model

    # Passing a string model infers when `defer_model_check=False` and no `ResolveModelId` is installed.
    inferred = base.with_capabilities(model='test')
    assert isinstance(inferred.model, TestModel)

    # With `ResolveModelId`, a passed `Model` wrapper stays intact, and a passed string model is resolved at run time.
    resolved_ids: list[str] = []

    def resolve(_ctx: ModelResolutionContext[Any], model_id: str) -> Model | None:
        resolved_ids.append(model_id)
        return TestModel(custom_output_text=f'resolved:{model_id}')

    with_resolver = base.with_capabilities([ResolveModelId(resolve)], model=wrapped)
    assert with_resolver.model is wrapped
    with_resolver_str = base.with_capabilities([ResolveModelId(resolve)], model='unregistered:custom')
    assert with_resolver_str.model == 'unregistered:custom'
    assert (await with_resolver_str.run('hi')).output == 'resolved:unregistered:custom'
    assert resolved_ids == ['unregistered:custom']

    # Respects `defer_model_check=True` when passing a string model.
    deferred = Agent('test', defer_model_check=True).with_capabilities(model='unregistered:deferred')
    assert deferred.model == 'unregistered:deferred'

    # Model setter followed by `outer=` preserves the setter's model; followed by `model=` replaces it.
    setter_src = Agent(TestModel(custom_output_text='orig'), name='setter-src')
    setter_model = TestModel(custom_output_text='from-setter')
    setter_src.model = setter_model
    via_outer = setter_src.with_capabilities(outer=[_TraceCap('o', [])])
    assert via_outer.model is setter_model
    assert (await via_outer.run('hi')).output == 'from-setter'
    via_model = setter_src.with_capabilities(model=wrapped)
    assert via_model.model is wrapped
    assert setter_src.model is setter_model

    # `ModelFallback` re-binds against the replaced default model: deriving from `Agent(None, capabilities=[ModelFallback(b)])`
    # with `model=a` tries `a` first instead of `b`.
    fallback_base = Agent(None, capabilities=[ModelFallback(TestModel(custom_output_text='fallback'))])
    fallback_with_primary = fallback_base.with_capabilities(model=TestModel(custom_output_text='primary'))
    assert (await fallback_with_primary.run('hi')).output == 'primary'

    # Chaining another `with_capabilities` preserves the replaced `model`.
    chained = derived.with_capabilities([])
    assert chained.model is wrapped


async def test_failed_derivation_leaves_source_agent_intact() -> None:
    @dataclass
    class _FailingBindCap(AbstractCapability[Any]):
        def for_agent(self, agent: Any) -> AbstractCapability[Any]:
            raise RuntimeError('bind failed')

    replacement = TestModel(custom_output_text='replacement')
    src_events: list[str] = []
    intact_src = Agent(TestModel(custom_output_text='still-ok'), capabilities=[_TraceCap('src', src_events)])
    with pytest.raises(UserError, match='distinct'):
        intact_src.with_capabilities(
            [_UnmergeableCap('a', id='dup'), _UnmergeableCap('b', id='dup')], model=replacement
        )
    with pytest.raises(RuntimeError, match='bind failed'):
        intact_src.with_capabilities([_FailingBindCap()], model=replacement)
    assert intact_src.model is not replacement
    assert (await intact_src.run('hi')).output == 'still-ok'
    assert src_events == ['src']


@pytest.mark.skipif(not dbos_imports_successful(), reason='dbos not installed')
async def test_model_replacement_binds_before_durability() -> None:
    class _Wrapped(WrapperModel):
        pass

    base_model = TestModel(custom_output_text='base')
    wrapped = _Wrapped(TestModel(custom_output_text='wrapped-durable'))
    base = Agent(base_model, name='durable-model-swap')

    derived = base.with_capabilities([DBOSDurability()], model=wrapped)
    dur = BaseDurabilityCapability.from_agent(derived)
    assert dur is not None
    assert dur._models_by_id['default'] is wrapped  # pyright: ignore[reportPrivateUsage]
    assert (await derived.run('hi')).output == 'wrapped-durable'
    assert base.model is base_model

    # Passing a string model with durability matches direct construction (`_default_model_id == 'test'`).
    str_direct = Agent('test', name='durable-model-str-direct', capabilities=[DBOSDurability()])
    str_derived = Agent(base_model, name='durable-model-str').with_capabilities([DBOSDurability()], model='test')
    str_dur = BaseDurabilityCapability.from_agent(str_derived)
    assert str_dur is not None
    assert str_dur._default_model_id == 'test'  # pyright: ignore[reportPrivateUsage]
    assert str_derived.model == str_direct.model
    assert (await str_derived.run('hi')).output == 'success (no tool calls)'
