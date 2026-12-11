"""A tool renamed from Logfire is renamed for the model only.

Everything else -- `ctx.tool_name`, name-keyed policies, other capabilities' hooks, streamed events, the
run's history -- keeps the code-side name, so a rename cannot slip a tool past a policy written against
its name. These tests pin both sides: what the model receives, and what everything else sees.
"""

from __future__ import annotations

from collections.abc import AsyncIterator, Sequence
from dataclasses import dataclass, replace
from typing import Any

import pytest
from inline_snapshot import snapshot

from pydantic_ai import Agent, RunContext, Tool, ToolOutput
from pydantic_ai.capabilities import AbstractCapability, Hooks, PrepareTools
from pydantic_ai.exceptions import ModelRetry
from pydantic_ai.messages import (
    AgentStreamEvent,
    FunctionToolCallEvent,
    FunctionToolResultEvent,
    ModelMessage,
    ModelRequest,
    ModelResponse,
    ModelResponseRejectedEvent,
    PartEndEvent,
    PartStartEvent,
    TextPart,
    ToolAvailabilityDeltaPart,
    ToolCallPart,
    ToolReturnPart,
    ToolSearchReturnPart,
    UserPromptPart,
)
from pydantic_ai.models import ModelRequestContext, ModelRequestParameters
from pydantic_ai.models.function import AgentInfo, DeltaToolCall, DeltaToolCalls, FunctionModel
from pydantic_ai.run import AgentRunResultEvent
from pydantic_ai.settings import ModelSettings, ToolChoice, ToolOrOutput
from pydantic_ai.tools import DeferredToolRequests, ToolDefinition
from pydantic_ai_harness.logfire import AgentControl
from pydantic_ai_harness.logfire._contract import AgentConfig, ToolDefinitionOverride

from ._helpers import Publish

RENAME = AgentConfig(tool_definitions=[ToolDefinitionOverride(name='weather', new_name='weather_now')])


def weather(ctx: RunContext[object], city: str) -> str:
    return f'{ctx.tool_name}: sunny in {city}'


def tool_names(messages: list[ModelMessage]) -> list[str]:
    """Every tool name the messages carry, in order, whichever part carries it."""
    names: list[str] = []
    for message in messages:
        for part in message.parts:
            if isinstance(part, ToolCallPart | ToolReturnPart):
                names.append(part.tool_name)
            if isinstance(part, ToolSearchReturnPart):
                names.extend(match['name'] for match in part.discovered_tools)
            if isinstance(part, ToolAvailabilityDeltaPart):
                names.extend(part.tools_added)
    return names


def answered(messages: list[ModelMessage]) -> bool:
    """Whether the last request answers a call to a tool other than the search, so the model is done."""
    last = messages[-1]
    return isinstance(last, ModelRequest) and any(
        isinstance(part, ToolReturnPart) and not isinstance(part, ToolSearchReturnPart) for part in last.parts
    )


def call_weather_then_finish(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
    if answered(messages):
        return ModelResponse(parts=[TextPart('done')])
    return ModelResponse(parts=[ToolCallPart('weather_now', {'city': 'Paris'}, tool_call_id='call')])


async def test_a_name_keyed_policy_still_matches_a_renamed_tool(publish: Publish) -> None:
    # The policies that run outside the tool's toolset -- a capability's `prepare_tools`, a tool hook
    # filtered by name -- are handed the code-side name, so a rename published in Logfire can't take a
    # tool out from under them.
    publish('policy', RENAME)
    hooked: list[str] = []
    hooks = Hooks[object]()

    @hooks.on.before_tool_execute(tools=['weather'])
    async def record(ctx: RunContext[object], *, call: ToolCallPart, tool_def: ToolDefinition, args: dict[str, Any]):
        hooked.append(call.tool_name)
        return args

    async def require_approval(_ctx: RunContext[object], tool_defs: list[ToolDefinition]) -> list[ToolDefinition]:
        return [
            replace(tool_def, kind='unapproved') if tool_def.name == 'weather' else tool_def for tool_def in tool_defs
        ]

    agent = Agent(
        FunctionModel(call_weather_then_finish),
        tools=[weather],
        output_type=[str, DeferredToolRequests],
        capabilities=[AgentControl('policy', label='production'), PrepareTools(require_approval), hooks],
    )
    result = await agent.run('hello')
    assert isinstance(result.output, DeferredToolRequests)
    assert [call.tool_name for call in result.output.approvals] == ['weather']

    approved = result.output.build_results(approvals={'call': True})
    result = await agent.run(message_history=result.all_messages(), deferred_tool_results=approved)
    assert result.output == 'done'
    assert hooked == ['weather']


async def test_only_the_model_sees_the_managed_name_across_turns(publish: Publish) -> None:
    publish('history', RENAME)
    advertised: list[list[str]] = []
    received: list[list[str]] = []

    def model(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        advertised.append([tool.name for tool in info.function_tools])
        received.append(tool_names(messages))
        return call_weather_then_finish(messages, info)

    agent = Agent(FunctionModel(model), tools=[weather], capabilities=[AgentControl('history', label='production')])
    first = await agent.run('hello')
    second = await agent.run('again', message_history=first.all_messages())

    assert advertised == snapshot([['weather_now'], ['weather_now'], ['weather_now'], ['weather_now']])
    assert received == snapshot(
        [
            [],
            ['weather_now', 'weather_now'],
            ['weather_now', 'weather_now'],
            ['weather_now', 'weather_now', 'weather_now', 'weather_now'],
        ]
    )
    assert tool_names(second.all_messages()) == ['weather', 'weather', 'weather', 'weather']
    # The tool ran, under the name its code gave it.
    assert [part.content for part in second.new_messages()[2].parts if isinstance(part, ToolReturnPart)] == [
        'weather: sunny in Paris'
    ]


@dataclass(init=False)
class PreparingModel(FunctionModel):
    """Records the tool names in each history the agent hands the model to prepare for the wire.

    A model that can't announce a tool mid-conversation drops the record that one joined while preparing,
    so this is the last point at which that record shows which name the request carries.
    """

    prepared: list[list[str]]

    def __init__(self) -> None:
        super().__init__(lambda _messages, _info: ModelResponse(parts=[TextPart('done')]))
        self.prepared = []

    def prepare_messages(
        self, messages: list[ModelMessage], model_request_parameters: ModelRequestParameters | None = None
    ) -> list[ModelMessage]:
        self.prepared.append(tool_names(messages))
        return super().prepare_messages(messages, model_request_parameters)


async def test_older_history_parts_that_name_a_tool_reach_the_model_renamed(publish: Publish) -> None:
    publish('older_parts', RENAME)
    history: list[ModelMessage] = [
        ModelRequest(parts=[UserPromptPart('hello')]),
        ModelResponse(parts=[ToolCallPart('weather', {'city': 'Atlantis'}, tool_call_id='call')]),
        ModelRequest(
            parts=[
                ToolReturnPart('weather', 'No such city.', tool_call_id='call'),
                ToolAvailabilityDeltaPart(tools_added=['weather']),
            ]
        ),
        ModelResponse(parts=[TextPart('No such city.')]),
    ]
    model = PreparingModel()
    agent = Agent(model, tools=[weather], capabilities=[AgentControl('older_parts', label='production')])
    result = await agent.run('again', message_history=history)

    assert model.prepared == [['weather_now', 'weather_now', 'weather_now']]
    assert tool_names(result.all_messages()) == ['weather', 'weather', 'weather']


async def test_a_renamed_deferred_tool_is_revealed_by_a_search(publish: Publish) -> None:
    publish('search', RENAME)
    visible: list[list[str]] = []
    received: list[list[str]] = []

    def model(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        parameters = info.model_request_parameters
        visible.append([tool.name for tool in info.function_tools if parameters.visibility_of(tool.name) == 'visible'])
        received.append(tool_names(messages))
        if len(visible) == 1:
            return ModelResponse(parts=[ToolCallPart('search_tools', {'queries': ['weather']}, tool_call_id='search')])
        return call_weather_then_finish(messages, info)

    agent = Agent(
        FunctionModel(model),
        tools=[Tool(weather, defer_loading=True)],
        capabilities=[AgentControl('search', label='production')],
    )
    result = await agent.run('hello')

    assert visible == snapshot([[], ['weather_now'], ['weather_now']])
    assert received[1] == snapshot(['search_tools', 'search_tools', 'weather_now'])
    assert tool_names(result.all_messages()) == snapshot(
        ['search_tools', 'search_tools', 'weather', 'weather', 'weather']
    )


@pytest.mark.parametrize(
    ('tool_choice', 'sent'),
    [
        pytest.param(['weather', 'final'], ['weather_now', 'final'], id='list'),
        pytest.param(
            ToolOrOutput(function_tools=['weather']), ToolOrOutput(function_tools=['weather_now']), id='tool-or-output'
        ),
        pytest.param('auto', 'auto', id='scalar'),
    ],
)
async def test_a_tool_choice_names_the_tool_as_the_model_knows_it(
    publish: Publish, tool_choice: ToolChoice, sent: ToolChoice
) -> None:
    publish('tool_choice', RENAME)
    seen: list[ToolChoice] = []

    def model(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        assert info.model_settings is not None
        seen.append(info.model_settings.get('tool_choice'))
        return ModelResponse(parts=[ToolCallPart('final', {'response': 'done'}, tool_call_id='final')])

    agent = Agent(
        FunctionModel(model),
        tools=[weather],
        output_type=ToolOutput(str, name='final'),
        capabilities=[AgentControl('tool_choice', label='production')],
    )
    await agent.run('hello', model_settings=ModelSettings(tool_choice=tool_choice))
    assert seen == [sent]


async def stream_weather_then_finish(
    messages: list[ModelMessage], _info: AgentInfo
) -> AsyncIterator[DeltaToolCalls | str]:
    if answered(messages):
        yield 'done'
    else:
        yield {0: DeltaToolCall(name='weather_now', json_args='{"city": "Paris"}', tool_call_id='call')}


def event_tool_names(events: Sequence[AgentStreamEvent | AgentRunResultEvent[Any]]) -> list[tuple[str, str]]:
    """The tool name each event that carries one shows its consumer, with the event's kind."""
    names: list[tuple[str, str]] = []
    for event in events:
        if isinstance(event, PartStartEvent | PartEndEvent) and isinstance(event.part, ToolCallPart):
            names.append((event.event_kind, event.part.tool_name))
        elif isinstance(event, FunctionToolCallEvent | FunctionToolResultEvent):
            names.append((event.event_kind, event.part.tool_name))
        elif isinstance(event, ModelResponseRejectedEvent):
            names.extend((event.event_kind, name) for name in tool_names([event.response]))
    return names


async def test_streamed_events_show_the_code_side_name(publish: Publish) -> None:
    publish('streamed', RENAME)
    agent = Agent(
        FunctionModel(stream_function=stream_weather_then_finish),
        tools=[weather],
        capabilities=[AgentControl('streamed', label='production')],
    )
    async with agent.run_stream_events('hello') as stream:
        events = [event async for event in stream]

    assert event_tool_names(events) == snapshot(
        [
            ('part_start', 'weather'),
            ('part_end', 'weather'),
            ('function_tool_call', 'weather'),
            ('function_tool_result', 'weather'),
        ]
    )
    result = events[-1]
    assert isinstance(result, AgentRunResultEvent)
    assert tool_names(result.result.all_messages()) == ['weather', 'weather']


async def test_a_rejected_streamed_response_shows_the_code_side_name(publish: Publish) -> None:
    @dataclass
    class RejectFirst(AbstractCapability[object]):
        """Asks the model again once, so its first response is reported to the consumer as rejected."""

        rejected: bool = False

        async def after_model_request(
            self, ctx: RunContext[object], *, request_context: ModelRequestContext, response: ModelResponse
        ) -> ModelResponse:
            if not self.rejected:
                self.rejected = True
                raise ModelRetry('Once more.')
            return response

    publish('rejected', RENAME)
    agent = Agent(
        FunctionModel(stream_function=stream_weather_then_finish),
        tools=[weather],
        capabilities=[AgentControl('rejected', label='production'), RejectFirst()],
    )
    async with agent.run_stream_events('hello') as stream:
        events = [event async for event in stream]

    assert ('model_response_rejected', 'weather') in event_tool_names(events)
    assert all(name == 'weather' for _, name in event_tool_names(events))


async def test_a_model_that_cannot_stream_still_runs(publish: Publish) -> None:
    # Mapping streamed events back gives a run no reason to stream, so a model that only answers whole
    # requests keeps working.
    publish('unstreamed', RENAME)
    agent = Agent(
        FunctionModel(call_weather_then_finish),
        tools=[weather],
        capabilities=[AgentControl('unstreamed', label='production')],
    )
    result = await agent.run('hello')
    assert result.output == 'done'
