"""`CodeMode` under a journaling engine: a recovery rebuilds the in-flight announcements over the journaled steps."""

from __future__ import annotations

import pytest

from pydantic_ai import Agent, Tool
from pydantic_ai.capabilities import ToolSearch
from pydantic_ai.messages import ModelMessage, ModelRequest, ModelResponse, TextPart, ToolCallPart, ToolReturnPart
from pydantic_ai.models.function import AgentInfo, FunctionModel
from pydantic_ai_harness import CodeMode
from pydantic_ai_harness.code_mode import DiscoveryAnnouncementPart
from tests.durable_exec.test_durable_unit_side_effects import JournalDurability


def _announced(messages: list[ModelMessage]) -> list[tuple[str, ...]]:
    return [
        part.tools
        for message in messages
        if isinstance(message, ModelRequest)
        for part in message.parts
        if isinstance(part, DiscoveryAnnouncementPart)
    ]


async def test_recovery_after_tool_units_announces_the_same_way() -> None:
    """Two searches in one step announce a found tool once, across a durable tool unit and a recovery.

    The first search's hook puts its announcement in the run's state, where it stays in flight until the next model
    request. The `sequential` `look` call runs as a durable unit between the two searches, and the second search's hook
    still finds the announcement in flight, so it doesn't repeat it. The worker then crashes, and the recovery takes
    `look`, `run_code`'s nested call and the first two responses from the journal, while the hooks, which run in the
    run's own code, rebuild the in-flight announcements over them.
    """
    journal: dict[tuple[str, int], object] = {}
    requests: list[int] = []
    tool_runs: list[str] = []
    crash = True
    # One instance for both attempts, as a worker's agent would hold: the recovery must not see the first attempt's
    # in-flight announcements.
    # `look` stays native, so it's a tool unit of its own, and runs alone, after the first search.
    code_mode = CodeMode[None](tools=['weather'], dynamic_catalog=True)

    def model(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        answered = sum(isinstance(message, ModelResponse) for message in messages)
        requests.append(answered)
        if answered == 0:
            return ModelResponse(
                parts=[
                    ToolCallPart('search_tools', {'queries': ['weather']}, tool_call_id='search-1'),
                    ToolCallPart('look', {}, tool_call_id='look-1'),
                    ToolCallPart('search_tools', {'queries': ['weather']}, tool_call_id='search-2'),
                ]
            )
        if answered == 1:
            return ModelResponse(
                parts=[ToolCallPart('run_code', {'code': "await weather(city='Paris')"}, tool_call_id='code')]
            )
        if crash:
            raise RuntimeError('worker crashed')
        [code_return] = [
            part
            for message in messages
            if isinstance(message, ModelRequest)
            for part in message.parts
            if isinstance(part, ToolReturnPart) and part.tool_name == 'run_code'
        ]
        return ModelResponse(parts=[TextPart(f'done: {code_return.content}')])

    def look() -> str:
        """Look around."""
        tool_runs.append('look')
        return 'seen'

    def weather(city: str) -> str:
        """Get the weather forecast for a city."""
        tool_runs.append('weather')
        return f'Sunny in {city}.'

    def build() -> Agent[None, str]:
        return Agent(
            FunctionModel(model),
            name='code_mode_journal',
            deps_type=type(None),
            tools=[Tool(look, sequential=True), Tool(weather, defer_loading=True)],
            capabilities=[ToolSearch[None](), code_mode, JournalDurability(journal)],
        )

    # The worker crashes on the request after `run_code`, once the announcement and both tool calls were recorded.
    with pytest.raises(RuntimeError, match='worker crashed'):
        await build().run('What is the weather in Paris?')
    assert tool_runs == ['look', 'weather']

    crash = False
    result = await build().run('What is the weather in Paris?')

    assert result.output == 'done: Sunny in Paris.'
    assert _announced(result.all_messages()) == [('weather',)]
    # Only the request that crashed was sent again, and neither tool ran again.
    assert tool_runs == ['look', 'weather']
    assert requests == [0, 1, 2, 2]
