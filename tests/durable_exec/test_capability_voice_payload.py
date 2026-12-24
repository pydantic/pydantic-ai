"""The voice a lowered capability's code dispatched a durable unit with, carried in the unit's serialized run context.

A unit that runs on a worker, such as a Temporal activity, gets its run context from a payload the dispatching side
serialized. The payload carries which capability's code dispatched the unit and whose conversation the run is, and
the unit restores both around its body (`carried_capability_voice`, which the unit scopes enter). A payload written before it was carried, by a
worker on an older version, still loads, and the unit then runs as it did before: as the application's code, in the
application's conversation.

Not VCR tests: they pin what a serialized run context carries and what a unit rebuilt from it runs with, with no
model API involved.
"""

from __future__ import annotations

from collections.abc import Generator
from contextlib import contextmanager
from dataclasses import replace
from typing import Any

import pytest

from pydantic_ai import Agent, ModelMessage, ModelRequest, ModelResponse, RunContext, SystemPromptPart, TextPart
from pydantic_ai._capability_code import conversation_owner, running_capability
from pydantic_ai._capability_parts import system_prompts_below_operator_as_data
from pydantic_ai.capabilities import AbstractCapability
from pydantic_ai.durable_exec import JSON_CODEC, DurabilityEngineSpec, DurableRunContext
from pydantic_ai.messages import CapabilitySource, OperatorSource
from pydantic_ai.models.function import AgentInfo, FunctionModel
from pydantic_ai.models.test import TestModel
from pydantic_ai.toolsets import AbstractToolset, FunctionToolset
from pydantic_ai.usage import RunUsage

from ..gated_calls import gated_call

SPEC = DurabilityEngineSpec(engine_name='Example', durable_unit_noun='activity', durable_container_noun='workflow')


_payloads: list[dict[str, Any]] = []


class _Lookup(AbstractCapability[Any]):
    """A lowered capability whose tool records the run context it's dispatched with, as the JSON a worker receives."""

    id = 'lookup'
    authority = 'none'

    def get_toolset(self) -> AbstractToolset[Any]:
        toolset = FunctionToolset[Any](id='lookup_tools')

        @toolset.tool
        def look_up(ctx: RunContext[Any], city: str) -> str:
            serialized = DurableRunContext.serialize_run_context(ctx)
            _payloads.append(JSON_CODEC.load(dict[str, Any], JSON_CODEC.dump(dict[str, Any], serialized)))
            return f'{city}: sunny'

        return toolset


def _respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
    if not any(isinstance(message, ModelResponse) for message in messages):
        # A lowered capability's tools are offered through its gate tool.
        return ModelResponse(parts=[gated_call('lookup', 'look_up', {'city': 'Paris'}, tool_call_id='look')])
    return ModelResponse(parts=[TextPart('done')])


async def _payload() -> tuple[Agent[None, str], dict[str, Any]]:
    """An agent with a lowered capability, and the payload its tool call is dispatched with."""
    _payloads.clear()
    agent = Agent(FunctionModel(_respond), capabilities=[_Lookup()])
    assert (await agent.run('Weather in Paris?')).output == 'done'
    (payload,) = _payloads
    return agent, payload


@contextmanager
def _unit_scope(unit_ctx: RunContext[Any]) -> Generator[None]:
    """The scope a unit rebuilt on a worker runs its tool in, as a recovered DBOS child workflow or a Hatchet task does.

    The shared `_durable_run_context_scope`, through the `_tool_run_context_scope` engines without their own use.
    """
    pytest.importorskip('dbos')
    from pydantic_ai.durable_exec.dbos import DBOSDurability

    with DBOSDurability()._tool_run_context_scope(unit_ctx):  # pyright: ignore[reportPrivateUsage]
        yield


def _own_prompt_framed() -> bool:
    """Whether a system prompt `lookup` built is framed as data in a request made now."""
    own = SystemPromptPart('You look things up.', source=CapabilitySource('lookup', authority='none'))
    [request] = system_prompts_below_operator_as_data([ModelRequest(parts=[own])], conversation_owner())
    assert isinstance(request, ModelRequest)
    return not any(isinstance(part, SystemPromptPart) for part in request.parts)


async def test_a_unit_runs_with_the_voice_its_lowered_capabilitys_code_dispatched_it_with():
    """Restored from its payload, the unit runs as the capability's code, in the capability's conversation."""
    agent, payload = await _payload()
    # The tool is dispatched from the capability's code, before a request of its own sets whose conversation it is:
    # the unit takes that from the code that's running, as in-process.
    assert payload['_capability_voice'] == [['lookup', 'none'], None]
    unit_ctx = DurableRunContext.restore(payload, deps=None, agent=agent, engine_spec=SPEC)
    # A copy made inside the unit, such as a tool's `prepare` context, keeps it.
    unit_ctx = replace(unit_ctx, retry=1)

    with _unit_scope(unit_ctx):
        assert (running_capability(), conversation_owner()) == (('lookup', 'none'), ('lookup', 'none'))
        assert SystemPromptPart('Built in the unit.').source == CapabilitySource('lookup', authority='none')
        assert not _own_prompt_framed()
    assert (running_capability(), conversation_owner()) == (None, None)


async def test_a_unit_whose_payload_predates_the_voice_runs_as_before():
    """A payload from a worker that predates it loads, and the unit runs as the application's code, as before.

    That's the upgrade window, in both directions: a system prompt the capability's code builds in the unit carries no
    capability source, and a request it makes there frames the capability's own system prompt.
    """
    agent, payload = await _payload()
    del payload['_capability_voice']
    unit_ctx = DurableRunContext.restore(payload, deps=None, agent=agent, engine_spec=SPEC)

    with _unit_scope(unit_ctx):
        assert (running_capability(), conversation_owner()) == (None, None)
        assert SystemPromptPart('Built in the unit.').source == OperatorSource()
        assert _own_prompt_framed()


def test_a_unit_the_applications_code_dispatches_carries_no_voice():
    """Outside any capability's code, nothing is carried, so the application's payloads are unchanged."""
    ctx = RunContext(deps=None, model=TestModel(), usage=RunUsage())
    assert '_capability_voice' not in DurableRunContext.serialize_run_context(ctx)
