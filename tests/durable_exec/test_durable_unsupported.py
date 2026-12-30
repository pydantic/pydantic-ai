"""`AbstractCapability.durable_unsupported_reason`, checked before a durable agent's capabilities bind and per durable run.

Runs on an in-process journal engine. The Temporal and deprecated wrapper cases live in each engine's own test module,
with the shared capability and run forms in `durable_unsupported_cases`.
"""

from __future__ import annotations

from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field, replace
from typing import Any

import pytest
from inline_snapshot import snapshot

from pydantic_ai import Agent
from pydantic_ai.agent import AbstractAgent
from pydantic_ai.capabilities import (
    AbstractCapability,
    AgentCapability,
    CombinedCapability,
    DynamicCapability,
    ModelFromCredentials,
    PrefixTools,
    WrapperCapability,
)
from pydantic_ai.durable_exec import (
    JSON_CODEC,
    BaseDurabilityCapability,
    CallableOperationBackend,
    DurabilityEngineSpec,
    DurableOperationId,
    JournalOperationNamer,
    OperationConfigRole,
)
from pydantic_ai.exceptions import UserError
from pydantic_ai.models.test import TestModel

from .durable_unsupported_cases import (
    RUN_CAPABILITY_CASES,
    DurableUnsupportedCapability,
    durable_unsupported_message,
)


class _Config:
    def base(self, role: OperationConfigRole, *, operation_id: DurableOperationId) -> None:
        return None

    def for_tool(
        self, role: OperationConfigRole, *, operation_id: DurableOperationId, tool: object | None, tool_name: str
    ) -> None:
        return None  # pragma: no cover


class _InlineBackend(CallableOperationBackend[None]):
    async def execute(
        self,
        *,
        operation_id: DurableOperationId,
        name: str,
        body: Callable[[], Awaitable[object]],
        cache_key: tuple[object, ...],
        config: None,
    ) -> object:
        return await body()


class JournalDurability(BaseDurabilityCapability[Any]):
    """An in-process journal engine whose container the test enters and leaves with `in_container`."""

    engine_spec = DurabilityEngineSpec(
        engine_name='Journal',
        durable_unit_noun='step',
        durable_container_noun='journal',
        codec=JSON_CODEC,
        wrapped_toolset_kinds=frozenset(),
    )

    def __init__(self, *, in_container: bool = True) -> None:
        super().__init__()
        self.in_container = in_container

    @property
    def in_durable_context(self) -> bool:
        return self.in_container

    def get_durable_operation_backend(self) -> _InlineBackend:
        return _InlineBackend(namer=JournalOperationNamer(self.name), config=_Config())


class FunctionInlineDurability(JournalDurability):
    """Runs function tools inline in its container, as DBOS does."""

    engine_spec = replace(JournalDurability.engine_spec, engine_name='Inline journal')


class FunctionWrappingDurability(JournalDurability):
    """Runs every function tool in a durable unit of its own, as Temporal does."""

    engine_spec = replace(
        JournalDurability.engine_spec,
        engine_name='Wrapping journal',
        wrapped_toolset_kinds=frozenset({'function'}),
        toolset_lifecycles={'function': 'enter-always'},
    )


class NeedsFunctionUnits(AbstractCapability[Any]):
    """Can only run durably on an engine that records each function tool call, deciding from the spec's fields."""

    def durable_unsupported_reason(self, spec: DurabilityEngineSpec) -> str | None:
        if 'function' in spec.wrapped_toolset_kinds:
            return None
        return f'its tools must each run in a durable {spec.durable_unit_noun} of their own'


class PlainCapability(AbstractCapability[Any]):
    """A capability that doesn't override `durable_unsupported_reason`."""


@dataclass
class JoinsOnBind(DurableUnsupportedCapability):
    """Has a side effect in `for_agent`, like joining a peer network, that a refused agent mustn't leave behind."""

    joined: list[str] = field(default_factory=list[str])

    def for_agent(self, agent: AbstractAgent[Any, Any]) -> AbstractCapability[Any]:
        self.joined.append(agent.name or '')  # pragma: no cover
        return self  # pragma: no cover


MESSAGE = durable_unsupported_message(JournalDurability.engine_spec)


def test_the_message_names_the_capability_and_the_engine() -> None:
    assert MESSAGE == snapshot(
        '`DurableUnsupportedCapability` does not support durable execution with Journal: it holds live state that '
        'step replay cannot restore. Use it on an agent that runs outside the journal.'
    )
    with pytest.raises(UserError) as exc_info:
        Agent(TestModel(), name='refused', capabilities=[DurableUnsupportedCapability(), JournalDurability()])
    assert str(exc_info.value) == MESSAGE


@pytest.mark.parametrize(
    'capability',
    [
        pytest.param(DurableUnsupportedCapability(), id='leaf'),
        pytest.param(DurableUnsupportedCapability(id='live', defer_loading=True), id='deferred'),
        pytest.param(CombinedCapability([PlainCapability(), DurableUnsupportedCapability()]), id='combined'),
        pytest.param(PrefixTools(DurableUnsupportedCapability(), prefix='live'), id='wrapped'),
        pytest.param(
            WrapperCapability(wrapped=PrefixTools(DurableUnsupportedCapability(), prefix='live')), id='wrapped_twice'
        ),
    ],
)
def test_binding_refuses_a_capability_anywhere_in_the_tree(capability: AbstractCapability[Any]) -> None:
    """Checked before anything binds, deferred capabilities included, naming the one that refuses."""
    with pytest.raises(UserError) as exc_info:
        Agent(TestModel(), name='refused', capabilities=[capability, JournalDurability()])
    assert str(exc_info.value) == MESSAGE


async def test_a_refused_capability_is_never_bound() -> None:
    capability = JoinsOnBind()
    with pytest.raises(UserError):
        Agent(TestModel(), name='refused', capabilities=[capability, JournalDurability()])

    agent = Agent(TestModel(), name='per_run', capabilities=[JournalDurability()])
    with pytest.raises(UserError):
        await agent.run('hi', capabilities=[capability])
    assert capability.joined == []


async def test_an_engine_added_later_refuses_the_agent_capabilities() -> None:
    """A durability capability a run or an override adds checks the agent's own capabilities before it binds."""
    agent = Agent(TestModel(), name='late_engine', capabilities=[DurableUnsupportedCapability()])
    with pytest.raises(UserError) as exc_info:
        await agent.run('hi', capabilities=[JournalDurability(in_container=False)])
    assert str(exc_info.value) == MESSAGE

    with pytest.raises(UserError) as exc_info:
        with agent.override(capabilities=[*agent.root_capability.capabilities, JournalDurability(in_container=False)]):
            pass  # pragma: no cover
    assert str(exc_info.value) == MESSAGE


def test_a_wrapper_answers_for_what_it_wraps() -> None:
    spec = JournalDurability.engine_spec
    assert PlainCapability().durable_unsupported_reason(spec) is None
    assert WrapperCapability(wrapped=PlainCapability()).durable_unsupported_reason(spec) is None
    assert WrapperCapability(wrapped=DurableUnsupportedCapability()).durable_unsupported_reason(spec) == (
        'it holds live state that step replay cannot restore'
    )


def test_the_reason_can_depend_on_the_engine_spec() -> None:
    Agent(TestModel(), name='wrapping', capabilities=[NeedsFunctionUnits(), FunctionWrappingDurability()])
    with pytest.raises(UserError) as exc_info:
        Agent(TestModel(), name='inline', capabilities=[NeedsFunctionUnits(), FunctionInlineDurability()])
    assert str(exc_info.value) == snapshot(
        '`NeedsFunctionUnits` does not support durable execution with Inline journal: its tools must each run in a '
        'durable step of their own. Use it on an agent that runs outside the journal.'
    )


async def test_a_third_party_capability_without_the_method_is_unaffected() -> None:
    agent = Agent(TestModel(), name='third_party', capabilities=[PlainCapability(), JournalDurability()])
    result = await agent.run('hi', capabilities=[PlainCapability(), lambda ctx: PlainCapability()])
    assert result.output == 'success (no tool calls)'


@pytest.mark.parametrize('case', list(RUN_CAPABILITY_CASES))
async def test_a_run_inside_the_container_refuses_what_it_adds(case: str) -> None:
    agent = Agent(TestModel(), name='per_run', capabilities=[JournalDurability()])
    capabilities: list[AgentCapability[Any]] = [RUN_CAPABILITY_CASES[case]()]
    with pytest.raises(UserError) as exc_info:
        await agent.run('hi', capabilities=capabilities)
    assert str(exc_info.value) == MESSAGE


async def test_a_run_inside_the_container_refuses_an_override_addition() -> None:
    agent = Agent(TestModel(), name='override', capabilities=[JournalDurability()])
    with agent.override(capabilities=[*agent.root_capability.capabilities, DurableUnsupportedCapability()]):
        with pytest.raises(UserError) as exc_info:
            await agent.run('hi')
    assert str(exc_info.value) == MESSAGE


async def test_a_run_refuses_what_an_agent_dynamic_capability_resolves_to() -> None:
    """A `DynamicCapability` the agent is built with passes binding, as its factory hasn't run yet."""
    agent = Agent(
        TestModel(),
        name='dynamic',
        capabilities=[DynamicCapability(lambda ctx: DurableUnsupportedCapability(), id='live'), JournalDurability()],
    )
    with pytest.raises(UserError) as exc_info:
        await agent.run('hi')
    assert str(exc_info.value) == MESSAGE


@pytest.mark.parametrize('case', list(RUN_CAPABILITY_CASES))
async def test_a_run_outside_the_container_takes_what_it_adds(case: str) -> None:
    """Outside its container the durability capability is transparent, so the run doesn't ask."""
    agent = Agent(TestModel(), name='outside', capabilities=[JournalDurability(in_container=False)])
    capabilities: list[AgentCapability[Any]] = [RUN_CAPABILITY_CASES[case]()]
    result = await agent.run('hi', capabilities=capabilities)
    assert result.output == 'success (no tool calls)'


def test_model_from_credentials_is_refused() -> None:
    """Its candidates are read from the environment in workflow code, which a replay on another worker can change."""
    with pytest.raises(UserError) as exc_info:
        Agent(name='refused', capabilities=[ModelFromCredentials(TestModel()), JournalDurability()])
    assert str(exc_info.value) == snapshot(
        '`ModelFromCredentials` does not support durable execution with Journal: which models are usable is read '
        'from the worker environment, which can differ on step replay. Use it on an agent that runs outside the '
        'journal.'
    )
