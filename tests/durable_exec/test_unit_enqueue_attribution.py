"""Who a durable unit's enqueue is attributed to, when its run context was rebuilt from what the dispatch carried.

A unit on a worker gets a run context without the run's `capabilities` registry. It attributes what it enqueues by
what it does carry: the capability its durable operation runs as, or its tool's capability. Without either, it
can't tell a capability's code from the application's, so it refuses instead of taking it for the application's.

Not VCR tests: they pin how a rebuilt run context attributes an enqueue, with no model API involved.
"""

from __future__ import annotations

from typing import Any

import pytest

from pydantic_ai import RunContext
from pydantic_ai.capabilities import AbstractCapability
from pydantic_ai.durable_exec import JSON_CODEC, DurabilityEngineSpec, DurableRunContext
from pydantic_ai.exceptions import UserError
from pydantic_ai.messages import StatePart
from pydantic_ai.models.test import TestModel
from pydantic_ai.usage import RunUsage

SPEC = DurabilityEngineSpec(engine_name='Example', durable_unit_noun='activity', durable_container_noun='workflow')


class _Reporter(AbstractCapability[Any]):
    id = 'reporter'


def _unit_context(**carried: Any) -> RunContext[Any]:
    """A unit's run context rebuilt from a serialized one, as a worker rebuilds it, with `carried` added."""
    ctx = RunContext(deps=None, model=TestModel(), usage=RunUsage())
    dumped = JSON_CODEC.dump(dict[str, Any], DurableRunContext.serialize_run_context(ctx))
    serialized = JSON_CODEC.load(dict[str, Any], dumped)
    return DurableRunContext.restore({**serialized, **carried}, deps=None, agent=None, engine_spec=SPEC)


def test_a_capability_operations_context_attributes_to_the_capability_it_runs_as():
    """The operation runs as its capability (`call_declaration` names it on the context), so that's who enqueues."""
    ctx = _unit_context()
    ctx.__dict__['_capability'] = _Reporter().with_authority('none')
    assert ctx._enqueue_attribution() == ('reporter', 'none')  # pyright: ignore[reportPrivateUsage]


def test_an_application_tools_context_attributes_to_the_application():
    """A tool the dispatch names as no capability's is the application's."""
    ctx = _unit_context(_tool_capability_id=None)
    assert ctx._enqueue_attribution() == (None, 'operator')  # pyright: ignore[reportPrivateUsage]


def test_a_context_that_names_no_caller_refuses_to_attribute_an_enqueue():
    """Neither the capability nor the tool it runs for: what it enqueues isn't taken for the application's."""
    ctx = _unit_context()
    with pytest.raises(UserError, match="what it enqueues can't be attributed"):
        ctx.enqueue(StatePart(key='status', content='Ready.'))
