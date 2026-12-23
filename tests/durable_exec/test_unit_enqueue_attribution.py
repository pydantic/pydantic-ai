"""Who a durable unit's enqueue is attributed to, when its run context was rebuilt from what the dispatch carried.

A unit on a worker gets a run context without the run's `capabilities` registry. It attributes what it enqueues by
what it does carry: the capability its durable operation runs as, or its tool's capability. Without either, it
can't tell a capability's code from the application's, so it refuses instead of taking it for the application's.

Not VCR tests: they pin how a rebuilt run context attributes an enqueue, with no model API involved.
"""

from __future__ import annotations

from dataclasses import replace
from typing import Any

import pytest

from pydantic_ai import RunContext
from pydantic_ai._enqueue import recording_unit_side_effects
from pydantic_ai.capabilities import AbstractCapability
from pydantic_ai.durable_exec import JSON_CODEC, DurabilityEngineSpec, DurableRunContext
from pydantic_ai.exceptions import UserError
from pydantic_ai.messages import ModelRequest, StatePart
from pydantic_ai.models.test import TestModel
from pydantic_ai.usage import RunUsage

SPEC = DurabilityEngineSpec(engine_name='Example', durable_unit_noun='activity', durable_container_noun='workflow')


class _Reporter(AbstractCapability[None]):
    id = 'reporter'


def _unit_context(**carried: object) -> RunContext[None]:
    """A unit's run context rebuilt from a serialized one, as a worker rebuilds it, with `carried` added."""
    ctx = RunContext(deps=None, model=TestModel(), usage=RunUsage())
    dumped = JSON_CODEC.dump(dict[str, Any], DurableRunContext.serialize_run_context(ctx))
    serialized = JSON_CODEC.load(dict[str, Any], dumped)
    return DurableRunContext.restore({**serialized, **carried}, deps=None, agent=None, engine_spec=SPEC)


def _recorded_statements(ctx: RunContext[None]) -> list[StatePart]:
    """What enqueuing an unsourced statement in `ctx` records for the unit's result."""
    with recording_unit_side_effects() as effects:
        ctx.enqueue(StatePart(key='status', content='Ready.'))
    return [
        part
        for pending in effects.enqueued
        for message in pending.messages
        if isinstance(message, ModelRequest)
        for part in message.parts
        if isinstance(part, StatePart)
    ]


def test_a_capability_operations_context_enqueues_a_statement():
    """A durable operation's context names the capability it runs as, as `call_declaration` builds it, so it can state
    a key: the container attributes the statement when it applies the unit's result."""
    # How `call_declaration` names the capability on the operation's context.
    ctx = replace(_unit_context(), _capability=_Reporter().with_authority('none'))
    [statement] = _recorded_statements(ctx)
    assert (statement.key, statement.content) == ('status', 'Ready.')


def test_an_application_tools_context_needs_a_source_for_a_statement():
    """A tool the dispatch names as no capability's is the application's: as in-process, no capability's authority
    stands behind its statement, so it must say where the value came from."""
    with pytest.raises(UserError, match='has no `source`, and no capability is enqueueing it'):
        _recorded_statements(_unit_context(_tool_capability_id=None))


def test_a_context_that_names_no_caller_refuses_to_attribute_an_enqueue():
    """Neither the capability nor the tool it runs for: what it enqueues isn't taken for the application's."""
    with pytest.raises(UserError, match="what it enqueues can't be attributed"):
        _recorded_statements(_unit_context())
