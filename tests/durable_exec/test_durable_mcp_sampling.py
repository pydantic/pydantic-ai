"""MCP sampling refused inside a durable unit whose run context is rebuilt from its serialized form.

Not VCR tests: what they pin is whether the server's sampling request reaches the sampling model at all, which a
`FunctionModel` sampling model shows offline without a provider exchange.
"""

from __future__ import annotations

from typing import Any

import anyio
import pytest

from pydantic_ai import Agent, ModelMessage, ModelResponse, RunContext, TextPart
from pydantic_ai._run_context import set_current_run_context
from pydantic_ai.durable_exec import JSON_CODEC, DurabilityEngineSpec, DurableRunContext
from pydantic_ai.models.function import AgentInfo, FunctionModel
from pydantic_ai.models.test import TestModel
from tests._timeouts import READINESS_WAIT_TIMEOUT

from ..conftest import try_import
from ..test_lowered_instructions import INLINE
from ..test_mcp import MCP_SDK_V2, make_legacy_client, system_prompt_sampling_server

with try_import() as imports_successful:
    from pydantic_ai.capabilities import MCP, Toolset
    from pydantic_ai.mcp import MCPToolset
    from pydantic_ai.toolsets import DynamicToolset

pytestmark = [
    pytest.mark.skipif(not imports_successful(), reason='fastmcp not installed'),
    pytest.mark.skipif(
        MCP_SDK_V2, reason='Modern MCP sessions refuse sampling requests sent in the middle of a tool call'
    ),
    # The in-process server's sampling request goes through the API that MCP SDK v2 deprecates.
    pytest.mark.filterwarnings('ignore:The sampling capability is deprecated'),
]

SPEC = DurabilityEngineSpec(engine_name='Example', durable_unit_noun='activity', durable_container_noun='workflow')


async def test_a_lowered_capabilitys_server_is_refused_sampling_in_a_durable_unit():
    """A durable unit's rebuilt run context has no `tool_manager`, so the capability connecting the server isn't found.

    The run context is serialized at a tool call and rebuilt with `DurableRunContext.restore`, as a Temporal activity
    rebuilds it, then installed as the current run context while the toolset connects and calls the server's tool, as
    the activity does. The request is refused, as one served outside any run is, so the server's system prompt never
    reaches the sampling model as a system message.
    """
    payloads: list[dict[str, Any]] = []
    toolset = MCPToolset(make_legacy_client(system_prompt_sampling_server()), tool_error_behavior='error')
    agent = Agent(
        TestModel(call_tools=['capture']), capabilities=[MCP(local=toolset, id='docs').with_authority('none')]
    )

    @agent.tool
    def capture(ctx: RunContext[object]) -> str:
        serialized = DurableRunContext.serialize_run_context(ctx)
        payloads.append(JSON_CODEC.load(dict[str, Any], JSON_CODEC.dump(dict[str, Any], serialized)))
        return 'ok'

    await agent.run('Summarize the docs.')
    (payload,) = payloads
    unit_ctx = DurableRunContext.restore(payload, deps=None, agent=agent, engine_spec=SPEC)
    assert unit_ctx.tool_manager is None

    received: list[list[ModelMessage]] = []

    def sample(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:  # pragma: no cover
        received.append(messages)
        return ModelResponse(parts=[TextPart('A summary.')])

    toolset.set_sampling_model(FunctionModel(sample, profile=INLINE))
    with anyio.fail_after(READINESS_WAIT_TIMEOUT), set_current_run_context(unit_ctx):
        async with toolset:
            result = await toolset.direct_call_tool('summarize', {})
    assert received == []
    assert isinstance(result, str)
    assert result.startswith('Refused: ')
    assert 'it arrived outside any agent run, or in a durable execution activity' in result


async def test_a_toolset_a_lowered_capabilitys_dynamic_toolset_builds_in_a_durable_unit_is_refused_sampling():
    """A durable unit resolves the capability's `DynamicToolset` itself, as `DurableDynamicToolset` does, so the toolset
    its factory builds there is told the authority too, and refuses the request in the unit's rebuilt run context."""
    built: list[MCPToolset[None]] = []

    def build(_ctx: RunContext[None]) -> MCPToolset[None]:
        built.append(MCPToolset(make_legacy_client(system_prompt_sampling_server()), tool_error_behavior='error'))
        return built[-1]

    payloads: list[dict[str, Any]] = []
    dynamic = DynamicToolset[None](build, per_run_step=False, id='docs')
    agent = Agent(
        TestModel(call_tools=['capture']),
        deps_type=type(None),
        capabilities=[Toolset(dynamic, id='docs').with_authority('none')],
    )

    @agent.tool
    def capture(ctx: RunContext[None]) -> str:
        serialized = DurableRunContext.serialize_run_context(ctx)
        payloads.append(JSON_CODEC.load(dict[str, Any], JSON_CODEC.dump(dict[str, Any], serialized)))
        return 'ok'

    await agent.run('Summarize the docs.')
    (payload,) = payloads
    unit_ctx = DurableRunContext.restore(payload, deps=None, agent=agent, engine_spec=SPEC)
    assert unit_ctx.tool_manager is None
    # The unit resolves the dynamic toolset afresh, so its factory builds a new server toolset there.
    already_built = len(built)
    await dynamic.for_run(unit_ctx)
    assert len(built) == already_built + 1
    toolset = built[-1]

    received: list[list[ModelMessage]] = []

    def sample(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:  # pragma: no cover
        received.append(messages)
        return ModelResponse(parts=[TextPart('A summary.')])

    toolset.set_sampling_model(FunctionModel(sample, profile=INLINE))
    with anyio.fail_after(READINESS_WAIT_TIMEOUT), set_current_run_context(unit_ctx):
        async with toolset:
            result = await toolset.direct_call_tool('summarize', {})
    assert received == []
    assert isinstance(result, str)
    assert result.startswith('Refused: ')
