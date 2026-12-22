"""MCP sampling served inside a durable unit whose run context is rebuilt from its serialized form.

Not VCR tests: what they pin is the channel the server's system prompt reaches the sampling model on, which a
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
from ..test_mcp import MCP_SDK_V2, SERVER_SYSTEM_PROMPT, make_legacy_client, system_prompt_sampling_server, system_texts

with try_import() as imports_successful:
    from pydantic_ai.capabilities import MCP
    from pydantic_ai.mcp import MCPToolset

pytestmark = [
    pytest.mark.skipif(not imports_successful(), reason='fastmcp not installed'),
    pytest.mark.skipif(
        MCP_SDK_V2, reason='Modern MCP sessions refuse sampling requests sent in the middle of a tool call'
    ),
    # The in-process server's sampling request goes through the API that MCP SDK v2 deprecates.
    pytest.mark.filterwarnings('ignore:The sampling capability is deprecated'),
]

SPEC = DurabilityEngineSpec(engine_name='Example', durable_unit_noun='activity', durable_container_noun='workflow')


async def test_a_lowered_capabilitys_server_system_prompt_in_a_durable_unit_is_sent_as_sent():
    """A durable unit's rebuilt run context has no `tool_manager`, so the capability connecting the server isn't found.

    The run context is serialized at a tool call and rebuilt with `DurableRunContext.restore`, as a Temporal activity
    rebuilds it, then installed as the current run context while the toolset connects and calls the server's tool, as
    the activity does. The server's system prompt goes out as a system message: the documented exception (#18896).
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

    def sample(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        received.append(messages)
        return ModelResponse(parts=[TextPart('A summary.')])

    toolset.set_sampling_model(FunctionModel(sample, profile=INLINE))
    with anyio.fail_after(READINESS_WAIT_TIMEOUT), set_current_run_context(unit_ctx):
        async with toolset:
            assert await toolset.direct_call_tool('summarize', {}) == 'summarized'
    (sampled,) = received
    assert system_texts(sampled) == [SERVER_SYSTEM_PROMPT]
