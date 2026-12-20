"""The per-step tool population diff: every mid-run newcomer enters history as a `ToolAvailabilityDeltaPart`.

https://github.com/pydantic/pydantic-ai/issues/7251
"""

from __future__ import annotations

import json
from collections.abc import Callable
from dataclasses import replace
from typing import Any

import pytest
from inline_snapshot import snapshot

from pydantic_ai import Agent, ModelRetry, RunContext, ToolOrOutput
from pydantic_ai.capabilities import AbstractCapability, NativeTool, PrepareTools, ProcessHistory
from pydantic_ai.messages import (
    CapabilityLoadDeltaPart,
    CompactionPart,
    ModelMessage,
    ModelRequest,
    ModelResponse,
    NativeToolSearchCallPart,
    NativeToolSearchReturnPart,
    SystemPromptPart,
    TextPart,
    ToolAvailabilityDeltaPart,
    ToolCallPart,
    ToolReturnPart,
    UserPromptPart,
)
from pydantic_ai.models import ModelRequestContext, ModelRequestParameters
from pydantic_ai.models.function import AgentInfo, FunctionModel
from pydantic_ai.native_tools import AbstractNativeTool, MCPServerTool, WebSearchTool, XSearchTool
from pydantic_ai.profiles import ModelProfile, ToolAdditionMode, ToolDeferralMode
from pydantic_ai.settings import ModelSettings, merge_model_settings
from pydantic_ai.tools import ToolDefinition, ToolPrepareFunc
from pydantic_ai.toolsets import AbstractToolset, FunctionToolset
from pydantic_ai.usage import RequestUsage, UsageLimits
from tests.function_model_prefix import HOOK_REWRITES_REQUEST, TOOLS_CHANGE_MID_RUN

from .conftest import IsDatetime, IsStr, RequestCapture, try_import

with try_import() as imports_successful:
    from anthropic.types.beta import BetaTextBlock, BetaToolUseBlock, BetaUsage
    from fastmcp.server import Context, FastMCP
    from mcp import types as mcp_types
    from openai.types.responses import ResponseFunctionToolCall, ResponseOutputMessage, ResponseOutputText

    from pydantic_ai.mcp import MCPToolset
    from pydantic_ai.models.anthropic import AnthropicModel, AnthropicModelSettings
    from pydantic_ai.models.openai import OpenAIResponsesModel
    from pydantic_ai.providers.anthropic import AnthropicProvider
    from pydantic_ai.providers.openai import OpenAIProvider

    from .models.conftest import json_objects, message_shape
    from .models.mock_openai import MockOpenAIResponses, get_mock_responses_kwargs, response_message
    from .models.test_anthropic import MockAnthropic, completion_message, get_mock_chat_completion_kwargs

pytestmark = pytest.mark.skipif(not imports_successful(), reason='anthropic, openai or fastmcp not installed')


def _delta_parts(messages: list[ModelMessage]) -> list[ToolAvailabilityDeltaPart]:
    return [
        part
        for message in messages
        if isinstance(message, ModelRequest)
        for part in message.parts
        if isinstance(part, ToolAvailabilityDeltaPart)
    ]


def _unlock_then_call_later(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
    """Call `unlock`, then `later` once it is advertised, then finish."""
    names = [tool.name for tool in info.function_tools]
    returned = {part.tool_name for message in messages for part in message.parts if isinstance(part, ToolReturnPart)}
    if 'unlock' not in returned:
        return ModelResponse(parts=[ToolCallPart('unlock', {}, tool_call_id='c1')])
    if 'later' in names and 'later' not in returned:
        return ModelResponse(parts=[ToolCallPart('later', {}, tool_call_id='c2')])
    return ModelResponse(parts=[TextPart('done')])


def _unlock_later_done(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
    """Call `unlock`, then `later`, then finish, whatever `info.function_tools` lists (it omits a `via_history` tool)."""
    returned = {part.tool_name for message in messages for part in message.parts if isinstance(part, ToolReturnPart)}
    if 'unlock' not in returned:
        return ModelResponse(parts=[ToolCallPart('unlock', {}, tool_call_id='c1')])
    if 'later' not in returned:
        return ModelResponse(parts=[ToolCallPart('later', {}, tool_call_id='c2')])
    return ModelResponse(parts=[TextPart('done')])


def _later() -> str:
    return 'later ran'


def _add_function_agent(model: Any, *capabilities: AbstractCapability[Any]) -> Agent[Any, str]:
    """Cause 1: `FunctionToolset.add_function()` called from inside a tool."""
    toolset = FunctionToolset[Any]()

    @toolset.tool_plain
    def unlock() -> str:
        toolset.add_function(_later, name='later')
        return 'unlocked'

    return Agent(model, toolsets=[toolset], capabilities=list(capabilities))


def _dynamic_toolset_agent(model: Any) -> Agent[Any, str]:
    """Cause 2: a dynamic toolset returning a different set on re-evaluation."""
    state = {'unlocked': False}
    base = FunctionToolset[Any]()

    @base.tool_plain
    def unlock() -> str:
        state['unlocked'] = True
        return 'unlocked'

    extra = FunctionToolset[Any]()
    extra.add_function(_later, name='later')
    agent = Agent(model, toolsets=[base])

    @agent.toolset
    def dynamic(ctx: RunContext[Any]) -> AbstractToolset[Any] | None:
        return extra if state['unlocked'] else None

    return agent


def _mcp_list_changed_agent(model: Any) -> Agent[Any, str]:
    """Cause 3: an MCP server adding a tool and sending `notifications/tools/list_changed`."""
    server: FastMCP[None] = FastMCP('probe')

    async def later() -> str:
        """Appears mid-run."""
        return 'later ran'

    @server.tool()
    async def unlock(ctx: Context) -> str:
        """Add a tool and tell the client its list changed."""
        server.add_tool(later)
        # Through the FastMCP context: on FastMCP 4, `ctx.session.send_tool_list_changed()` sends nothing.
        await ctx.send_notification(mcp_types.ToolListChangedNotification())
        return 'unlocked'

    return Agent(model, toolsets=[MCPToolset(server)])


def _prepare_tools_agent(model: Any) -> Agent[Any, str]:
    """Cause 4: `prepare_tools` letting a tool through only from the second step on."""

    async def prepare(ctx: RunContext[Any], tool_defs: list[ToolDefinition]) -> list[ToolDefinition]:
        return [tool_def for tool_def in tool_defs if tool_def.name != 'later' or ctx.run_step > 1]

    agent = Agent(model, capabilities=[PrepareTools(prepare)])
    agent.tool_plain(name='unlock')(lambda: 'unlocked')
    agent.tool_plain(name='later')(_later)
    return agent


def _tool_prepare_agent(model: Any) -> Agent[Any, str]:
    """A per-tool `prepare` returning `None` on the first step (not in the issue's list; same shape as cause 4)."""

    async def only_after_first_step(ctx: RunContext[Any], tool_def: ToolDefinition) -> ToolDefinition | None:
        return tool_def if ctx.run_step > 1 else None

    agent = Agent(model)
    agent.tool_plain(name='unlock')(lambda: 'unlocked')
    agent.tool_plain(name='later', prepare=only_after_first_step)(_later)
    return agent


CAUSES: list[Any] = [
    pytest.param(_add_function_agent, id='add_function-from-tool'),
    pytest.param(_dynamic_toolset_agent, id='dynamic-toolset'),
    pytest.param(_mcp_list_changed_agent, id='mcp-list-changed'),
    pytest.param(_prepare_tools_agent, id='prepare-tools'),
    pytest.param(_tool_prepare_agent, id='per-tool-prepare'),
]


@pytest.mark.parametrize('make_agent', CAUSES)
async def test_newcomer_is_recorded_once_where_it_appears(make_agent: Callable[[Any], Agent[Any, str]]):
    """Each cause records exactly one delta, in the request carrying the tool result that preceded it."""
    agent = make_agent(FunctionModel(_unlock_then_call_later))
    async with agent:
        result = await agent.run('go')

    assert result.output == 'done'
    assert _delta_parts(result.all_messages()) == [ToolAvailabilityDeltaPart(tools_added=['later'])]
    delta_request = result.all_messages()[2]
    assert isinstance(delta_request, ModelRequest)
    assert [type(part).__name__ for part in delta_request.parts] == ['ToolReturnPart', 'ToolAvailabilityDeltaPart']


async def test_newcomer_history_shape():
    agent = _add_function_agent(FunctionModel(_unlock_then_call_later))
    result = await agent.run('go')

    assert result.all_messages() == snapshot(
        [
            ModelRequest(
                parts=[UserPromptPart(content='go', timestamp=IsDatetime())],
                timestamp=IsDatetime(),
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
            ModelResponse(
                parts=[ToolCallPart(tool_name='unlock', args={}, tool_call_id='c1')],
                usage=RequestUsage(input_tokens=51, output_tokens=2),
                model_name='function:_unlock_then_call_later:',
                model_id='function:function:_unlock_then_call_later:',
                timestamp=IsDatetime(),
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
            ModelRequest(
                parts=[
                    ToolReturnPart(tool_name='unlock', content='unlocked', tool_call_id='c1', timestamp=IsDatetime()),
                    ToolAvailabilityDeltaPart(tools_added=['later']),
                ],
                timestamp=IsDatetime(),
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
            ModelResponse(
                parts=[ToolCallPart(tool_name='later', args={}, tool_call_id='c2')],
                usage=RequestUsage(input_tokens=59, output_tokens=4),
                model_name='function:_unlock_then_call_later:',
                model_id='function:function:_unlock_then_call_later:',
                timestamp=IsDatetime(),
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
            ModelRequest(
                parts=[
                    ToolReturnPart(tool_name='later', content='later ran', tool_call_id='c2', timestamp=IsDatetime())
                ],
                timestamp=IsDatetime(),
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
            ModelResponse(
                parts=[TextPart(content='done')],
                usage=RequestUsage(input_tokens=61, output_tokens=5),
                model_name='function:_unlock_then_call_later:',
                model_id='function:function:_unlock_then_call_later:',
                timestamp=IsDatetime(),
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
        ]
    )


def _recording(
    model_fn: Callable[[list[ModelMessage], AgentInfo], ModelResponse], seen: list[ModelRequestParameters]
) -> Callable[[list[ModelMessage], AgentInfo], ModelResponse]:
    def recorded(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        seen.append(info.model_request_parameters)
        return model_fn(messages, info)

    return recorded


async def test_nothing_changes_means_no_delta_and_no_rebuild():
    """The conservative direction: a stable population records nothing and resolves every tool as before."""
    seen: list[ModelRequestParameters] = []
    agent = Agent(FunctionModel(_recording(_unlock_then_call_later, seen)))
    agent.tool_plain(name='unlock')(lambda: 'unlocked')
    agent.tool_plain(name='later')(_later)

    result = await agent.run('go')

    assert _delta_parts(result.all_messages()) == []
    assert [params.introduced_tool_names for params in seen] == [set(), set(), set()]
    assert [params.tool_visibility for params in seen] == [{'unlock': 'visible', 'later': 'visible'}] * 3


async def test_newcomer_is_not_re_announced_on_a_later_run_over_the_same_history():
    """Replaying persisted history: the delta is found, not re-recorded, and the tool keeps its channel."""
    first = await _add_function_agent(FunctionModel(_unlock_then_call_later)).run('go')

    seen: list[ModelRequestParameters] = []
    # A fresh process: `later` is in the population from the first request of this run.
    toolset = FunctionToolset[Any]()
    toolset.add_function(lambda: 'unlocked', name='unlock')
    toolset.add_function(_later, name='later')
    agent = Agent(
        FunctionModel(_recording(lambda messages, info: ModelResponse(parts=[TextPart('again')]), seen)),
        toolsets=[toolset],
    )
    second = await agent.run('once more', message_history=first.all_messages())

    assert _delta_parts(second.all_messages()) == [ToolAvailabilityDeltaPart(tools_added=['later'])]
    assert seen[0].introduced_tool_names == {'later'}
    assert seen[0].revealed_tool_names == {'later'}


async def test_newcomer_is_not_re_announced_on_retry():
    """A retried step finds the delta it already recorded."""
    attempts = 0
    agent = _add_function_agent(FunctionModel(_unlock_then_call_later))

    @agent.output_validator
    def fail_once(output: str) -> str:
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            raise ModelRetry('try again')
        return output

    result = await agent.run('go')

    assert attempts == 2
    assert _delta_parts(result.all_messages()) == [ToolAvailabilityDeltaPart(tools_added=['later'])]


def _with_request_only_reminder(messages: list[ModelMessage]) -> list[ModelMessage]:
    return [*messages, ModelRequest(parts=[UserPromptPart('reminder')])]


def _with_copied_tail(messages: list[ModelMessage]) -> list[ModelMessage]:
    *head, tail = messages
    assert isinstance(tail, ModelRequest)
    return [*head, replace(tail, parts=[*tail.parts, UserPromptPart('reminder')])]


@pytest.mark.parametrize(
    'rewrite',
    [
        pytest.param(_with_request_only_reminder, id='request-only-trailing-request'),
        pytest.param(_with_copied_tail, id='request-only-copy-of-tail'),
    ],
)
@pytest.mark.moves_cache_prefix(reason=HOOK_REWRITES_REQUEST)
async def test_newcomer_is_persisted_when_a_hook_ends_the_request_in_a_request_only_message(
    rewrite: Callable[[list[ModelMessage]], list[ModelMessage]],
):
    """A delta recorded only on a request-only tail would never reach history, and be re-announced at the end of every later request."""
    sent: list[list[tuple[int, list[str]]]] = []

    def model_fn(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        sent.append(
            [
                (index, part.tools_added)
                for index, message in enumerate(messages)
                if isinstance(message, ModelRequest)
                for part in message.parts
                if isinstance(part, ToolAvailabilityDeltaPart)
            ]
        )
        return _unlock_later_done(messages, info)

    class Reminder(AbstractCapability[Any]):
        async def before_model_request(
            self, ctx: RunContext[Any], request_context: ModelRequestContext
        ) -> ModelRequestContext:
            request_context.messages = rewrite(request_context.messages)
            return request_context

    toolset = FunctionToolset[Any]()

    @toolset.tool_plain
    def unlock() -> str:
        toolset.add_function(_later, name='later')
        return 'unlocked'

    agent = Agent(
        FunctionModel(model_fn, profile={'tool_addition_mode': 'with_definitions'}),
        toolsets=[toolset],
        capabilities=[Reminder()],
    )
    result = await agent.run('go')

    # The delta stays where it was first sent, so the prefix the next request extends is unchanged.
    assert sent == [[], [(2, ['later'])], [(2, ['later'])]]
    assert _delta_parts(result.all_messages()) == [ToolAvailabilityDeltaPart(tools_added=['later'])]


@pytest.mark.moves_cache_prefix(reason=HOOK_REWRITES_REQUEST)
async def test_newcomer_is_recorded_inside_a_compaction_a_hook_adds_to_the_request():
    """A hook that compacts the request without persisting it leaves the persisted tail before the boundary.

    A delta recorded only there would be outside what the model works from, so the newcomer would go into
    `tools`. It is recorded on the outgoing tail too, and stays on the addition channel.
    """
    seen: list[ModelRequestParameters] = []

    class CompactRequest(AbstractCapability[Any]):
        async def before_model_request(
            self, ctx: RunContext[Any], request_context: ModelRequestContext
        ) -> ModelRequestContext:
            request_context.messages = [
                *request_context.messages,
                ModelResponse(parts=[CompactionPart(content='summary')]),
                ModelRequest(parts=[UserPromptPart('continue')]),
            ]
            return request_context

    toolset = FunctionToolset[Any]()

    @toolset.tool_plain
    def unlock() -> str:
        toolset.add_function(_later, name='later')
        return 'unlocked'

    agent = Agent(
        FunctionModel(_recording(_unlock_later_done, seen), profile={'tool_addition_mode': 'with_definitions'}),
        toolsets=[toolset],
        capabilities=[CompactRequest()],
    )
    result = await agent.run('go')

    assert result.output == 'done'
    assert [params.tool_visibility for params in seen] == [
        {'unlock': 'visible'},
        {'unlock': 'visible', 'later': 'via_history'},
        {'unlock': 'visible', 'later': 'via_history'},
    ]


async def test_newcomer_is_re_announced_after_compaction_drops_its_delta():
    """Announcements are scoped to the post-compaction window: once the summary replaces the delta, it is recorded again."""
    returned: list[str] = []

    def compact_after_later(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        returned[:] = [
            part.tool_name for message in messages for part in message.parts if isinstance(part, ToolReturnPart)
        ]
        if returned == ['unlock']:
            return ModelResponse(parts=[ToolCallPart('later', {}, tool_call_id='c2')])
        if returned == ['unlock', 'later']:
            # Compact, then call the tool again: the next request's window starts at the summary.
            return ModelResponse(
                parts=[CompactionPart(content='summary'), ToolCallPart('later', {}, tool_call_id='c3')]
            )
        if 'unlock' not in returned:
            return ModelResponse(parts=[ToolCallPart('unlock', {}, tool_call_id='c1')])
        return ModelResponse(parts=[TextPart('done')])

    result = await _add_function_agent(FunctionModel(compact_after_later)).run('go')

    assert result.output == 'done'
    assert _delta_parts(result.all_messages()) == [
        ToolAvailabilityDeltaPart(tools_added=['later']),
        ToolAvailabilityDeltaPart(tools_added=['later']),
    ]


def _strip_deltas(messages: list[ModelMessage]) -> list[ModelMessage]:
    for message in messages:
        if isinstance(message, ModelRequest):
            message.parts = [part for part in message.parts if not isinstance(part, ToolAvailabilityDeltaPart)]
    return messages


def _strip_deltas_once(at_request: int) -> Callable[[list[ModelMessage]], list[ModelMessage]]:
    """Strip the deltas on one request only, as a history-compacting hook would."""
    calls = 0

    def strip(messages: list[ModelMessage]) -> list[ModelMessage]:
        nonlocal calls
        calls += 1
        return _strip_deltas(messages) if calls == at_request else messages

    return strip


@pytest.mark.parametrize(
    'make_processor',
    [
        pytest.param(lambda: _strip_deltas, id='every-request'),
        pytest.param(lambda: _strip_deltas_once(3), id='once-after-recording'),
    ],
)
@pytest.mark.moves_cache_prefix(reason=HOOK_REWRITES_REQUEST)
async def test_delta_removed_by_a_hook_is_recorded_again(
    make_processor: Callable[[], Callable[[list[ModelMessage]], list[ModelMessage]]],
):
    """A newcomer whose delta a history hook removed is recorded again, so it stays on its channel.

    Deduplication reads the history the hooks return. Reading the history from before them would see the
    removed delta and record nothing, sending the tool in `tools` for that request and taking it back out on
    the next, which moves the cached prefix twice.
    """
    seen: list[ModelRequestParameters] = []
    toolset = FunctionToolset[Any]()

    @toolset.tool_plain
    def unlock() -> str:
        toolset.add_function(_later, name='later')
        return 'unlocked'

    def unlock_then_later_twice(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        if len(seen) == 1:
            return ModelResponse(parts=[ToolCallPart('unlock', {}, tool_call_id='c1')])
        if len(seen) in (2, 3):
            return ModelResponse(parts=[ToolCallPart('later', {}, tool_call_id=f'c{len(seen)}')])
        return ModelResponse(parts=[TextPart('done')])

    model = FunctionModel(_recording(unlock_then_later_twice, seen), profile={'tool_addition_mode': 'with_definitions'})
    result = await Agent(model, toolsets=[toolset], capabilities=[ProcessHistory(make_processor())]).run('go')

    assert result.output == 'done'
    assert [params.tool_visibility for params in seen] == [
        {'unlock': 'visible'},
        {'unlock': 'visible', 'later': 'via_history'},
        {'unlock': 'visible', 'later': 'via_history'},
        {'unlock': 'visible', 'later': 'via_history'},
    ]


@pytest.mark.parametrize(
    ('tool_addition_mode', 'tool_deferral_mode', 'visibility'),
    [
        ('with_definitions', None, 'via_history'),
        ('by_reference', 'standalone', 'deferred'),
        (None, 'standalone', 'deferred'),
        (None, None, 'visible'),
    ],
)
async def test_newcomer_visibility_follows_the_addition_channel(
    tool_addition_mode: ToolAdditionMode | None, tool_deferral_mode: ToolDeferralMode | None, visibility: str
):
    """The newcomer takes whatever channel a revealed deferred tool would, down to plain `tools` where there is none."""
    seen: list[ModelRequestParameters] = []
    model = FunctionModel(
        _recording(_unlock_then_call_later, seen),
        profile=ModelProfile(tool_addition_mode=tool_addition_mode, tool_deferral_mode=tool_deferral_mode),
    )
    await _add_function_agent(model).run('go')

    assert seen[1].introduced_tool_names == {'later'}
    assert seen[1].tool_visibility == {'unlock': 'visible', 'later': visibility}


async def test_hook_filtered_tool_is_diffed_as_sent():
    """The diff runs on what `before_model_request` returns, so a tool a hook withheld from the first request is a newcomer when it appears."""
    seen: list[ModelRequestParameters] = []

    class HideLaterOnFirstStep(AbstractCapability[Any]):
        async def before_model_request(
            self, ctx: RunContext[Any], request_context: ModelRequestContext
        ) -> ModelRequestContext:
            if ctx.run_step == 1:
                params = request_context.model_request_parameters
                request_context.model_request_parameters = replace(
                    params, function_tools=[tool for tool in params.function_tools if tool.name != 'later']
                )
            return request_context

    agent = Agent(
        FunctionModel(_recording(_unlock_then_call_later, seen), profile={'tool_addition_mode': 'with_definitions'}),
        capabilities=[HideLaterOnFirstStep()],
    )
    agent.tool_plain(name='unlock')(lambda: 'unlocked')
    agent.tool_plain(name='later')(_later)

    result = await agent.run('go')

    assert _delta_parts(result.all_messages()) == [ToolAvailabilityDeltaPart(tools_added=['later'])]
    assert seen[1].tool_visibility == {'unlock': 'visible', 'later': 'via_history'}


def _unlock_then_done(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
    if len(messages) == 1:
        return ModelResponse(parts=[ToolCallPart('unlock', {}, tool_call_id='c1')])
    return ModelResponse(parts=[TextPart('done')])


async def _deferred_from_second_step(ctx: RunContext[object], tool_def: ToolDefinition) -> ToolDefinition | None:
    return replace(tool_def, defer_loading=True) if ctx.run_step > 1 else None


async def _deferred_on_first_step_only(ctx: RunContext[object], tool_def: ToolDefinition) -> ToolDefinition | None:
    return replace(tool_def, defer_loading=ctx.run_step == 1)


@pytest.mark.parametrize(
    ('prepare', 'expected_deltas', 'expected_introduced'),
    [
        pytest.param(
            _deferred_from_second_step,
            snapshot([ToolAvailabilityDeltaPart(tools_added=['search_tools'])]),
            snapshot([set(), {'search_tools'}]),
            id='deferred-newcomer-left-to-tool-search',
        ),
        pytest.param(
            _deferred_on_first_step_only,
            # `search_tools`, offered while `later` was deferred, leaves with it and is recorded as removed.
            snapshot([ToolAvailabilityDeltaPart(tools_added=['later'], tools_removed=['search_tools'])]),
            snapshot([set(), {'later'}]),
            id='deferred-tool-made-immediate',
        ),
    ],
)
@pytest.mark.moves_cache_prefix(reason=TOOLS_CHANGE_MID_RUN)
async def test_deferred_status_decides_what_is_a_newcomer(
    prepare: ToolPrepareFunc[object],
    expected_deltas: list[ToolAvailabilityDeltaPart],
    expected_introduced: list[set[str]],
):
    """Only immediately available tools count: a deferred tool appearing mid-run is left to tool search, and a deferred tool that becomes immediate is a newcomer."""
    seen: list[ModelRequestParameters] = []
    agent = Agent(FunctionModel(_recording(_unlock_then_done, seen)))
    agent.tool_plain(name='unlock')(lambda: 'unlocked')
    agent.tool_plain(name='later', prepare=prepare)(_later)

    result = await agent.run('go')

    assert _delta_parts(result.all_messages()) == expected_deltas
    assert [params.introduced_tool_names for params in seen] == expected_introduced


async def test_continuation_establishes_fresh_tools_and_keeps_announced_ones_on_their_channel():
    """A continuation is its run's first request and can't grow, so it establishes the tools it finds.

    A tool an earlier delta named keeps its addition channel; one that appeared since the turn was
    suspended joins `tools` and stays there on later steps, rather than moving to the addition channel.
    """
    seen: list[ModelRequestParameters] = []

    def model_fn(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        seen.append(info.model_request_parameters)
        if len(seen) == 1:
            return ModelResponse(parts=[ToolCallPart('fresh', {}, tool_call_id='c2')])
        return ModelResponse(parts=[TextPart('done')])

    history: list[ModelMessage] = [
        ModelRequest(parts=[UserPromptPart('go')]),
        ModelResponse(parts=[ToolCallPart('unlock', {}, tool_call_id='c1')]),
        ModelRequest(
            parts=[
                ToolReturnPart('unlock', 'unlocked', tool_call_id='c1'),
                ToolAvailabilityDeltaPart(tools_added=['later']),
            ]
        ),
        ModelResponse(parts=[TextPart('paused')], state='suspended'),
    ]
    agent = Agent(FunctionModel(model_fn, profile={'tool_addition_mode': 'with_definitions'}))
    agent.tool_plain(name='unlock')(lambda: 'unlocked')
    agent.tool_plain(name='later')(_later)
    agent.tool_plain(name='fresh')(lambda: 'fresh ran')

    result = await agent.run(message_history=history)

    assert result.output == 'done'
    assert _delta_parts(result.all_messages()) == [ToolAvailabilityDeltaPart(tools_added=['later'])]
    assert [params.introduced_tool_names for params in seen] == [{'later'}, {'later'}]
    assert [params.tool_visibility for params in seen] == [
        {'unlock': 'visible', 'later': 'via_history', 'fresh': 'visible'}
    ] * 2


@pytest.mark.parametrize(
    ('native_tools', 'expected_deltas'),
    [
        pytest.param([], [ToolAvailabilityDeltaPart(tools_removed=['unlock'])], id='no-native-tools'),
        # Anthropic doesn't support X search, so the optional tool is left out of the request: it must not
        # count as the plainly declared tool that would let the newcomer go deferred. The agent graph can't
        # tell it apart from a supported one, so it records the newcomer, which is harmless: the record
        # names a tool the request declares anyway.
        pytest.param(
            [XSearchTool(optional=True)],
            [ToolAvailabilityDeltaPart(tools_added=['later'], tools_removed=['unlock'])],
            id='unsupported-optional-native-tool',
        ),
    ],
)
async def test_rotating_out_every_visible_tool_establishes_the_newcomers(
    allow_model_requests: None, native_tools: list[AbstractNativeTool], expected_deltas: list[ToolAvailabilityDeltaPart]
):
    """When every established tool leaves, the tools present establish a new `tools` section instead of all going deferred.

    Otherwise a revealed newcomer on Anthropic would be the request's only tool, with `defer_loading=True`,
    which Anthropic rejects. The tool that left is still recorded as withdrawn.
    """
    usage = BetaUsage(input_tokens=1, output_tokens=1)
    client = MockAnthropic.create_mock(
        [
            completion_message([BetaToolUseBlock(id='c1', input={}, name='unlock', type='tool_use')], usage),
            completion_message([BetaToolUseBlock(id='c2', input={}, name='later', type='tool_use')], usage),
            completion_message([BetaTextBlock(text='done', type='text')], usage),
        ]
    )
    model = AnthropicModel('claude-opus-4-8', provider=AnthropicProvider(anthropic_client=client))
    state = {'unlocked': False}
    before = FunctionToolset[Any]()

    @before.tool_plain
    def unlock() -> str:
        state['unlocked'] = True
        return 'unlocked'

    after = FunctionToolset[Any]()
    after.add_function(_later, name='later')
    agent = Agent(model, capabilities=[NativeTool(tool) for tool in native_tools])

    @agent.toolset
    def rotating(ctx: RunContext[Any]) -> AbstractToolset[Any]:
        return after if state['unlocked'] else before

    result = await agent.run('go')

    assert result.output == 'done'
    assert _delta_parts(result.all_messages()) == expected_deltas
    assert [
        [(tool['name'], tool.get('defer_loading', False)) for tool in kwargs['tools']]
        for kwargs in get_mock_chat_completion_kwargs(client)
    ] == [[('unlock', False)], [('later', False)], [('later', False)]]


class _RestrictToLater(AbstractCapability[Any]):
    """Restrict `tool_choice` to the `later` newcomer once it is present."""

    async def before_model_request(
        self, ctx: RunContext[Any], request_context: ModelRequestContext
    ) -> ModelRequestContext:
        if any(tool.name == 'later' for tool in request_context.model_request_parameters.function_tools):
            request_context.model_settings = merge_model_settings(
                request_context.model_settings, ModelSettings(tool_choice=ToolOrOutput(function_tools=['later']))
            )
        return request_context


@pytest.mark.parametrize(
    'native_tools',
    [
        pytest.param([], id='no-native-tools'),
        # Anthropic sends an MCP server in `mcp_servers`, not `tools`, so it doesn't keep the newcomer company.
        pytest.param([MCPServerTool(id='deepwiki', url='https://mcp.deepwiki.com/mcp')], id='native-mcp-server'),
    ],
)
async def test_anthropic_tool_choice_restricted_to_a_newcomer_declares_it_plainly(
    allow_model_requests: None, native_tools: list[AbstractNativeTool]
):
    """A `tool_choice` naming only the newcomer filters out the tool that kept it deferred, so it is declared plainly.

    Anthropic restricts tools by leaving the others out of the request, which would leave the newcomer as
    the only tool, with `defer_loading=True`, and Anthropic rejects that.
    """
    usage = BetaUsage(input_tokens=1, output_tokens=1)
    client = MockAnthropic.create_mock(
        [
            completion_message([BetaToolUseBlock(id='c1', input={}, name='unlock', type='tool_use')], usage),
            completion_message([BetaToolUseBlock(id='c2', input={}, name='later', type='tool_use')], usage),
            completion_message([BetaTextBlock(text='done', type='text')], usage),
        ]
    )
    model = AnthropicModel('claude-opus-4-8', provider=AnthropicProvider(anthropic_client=client))

    result = await _add_function_agent(model, _RestrictToLater(), *(NativeTool(tool) for tool in native_tools)).run(
        'go'
    )

    assert result.output == 'done'
    assert [
        [(tool['name'], tool.get('defer_loading', False)) for tool in kwargs['tools']]
        for kwargs in get_mock_chat_completion_kwargs(client)
    ] == [[('unlock', False)], [('later', False)], [('later', False)]]


_NO_BETAS: list[list[str]] = [[], [], []]
# The request before `unlock` runs has no newcomer to reveal.
_TOOL_ADDITION_BETAS: list[list[str]] = [
    [],
    ['mid-conversation-tool-changes-2026-07-01'],
    ['mid-conversation-tool-changes-2026-07-01'],
]


@pytest.mark.parametrize(
    ('restrict', 'native_tools', 'count_betas', 'request_betas'),
    [
        pytest.param(False, [], _TOOL_ADDITION_BETAS, _TOOL_ADDITION_BETAS, id='newcomer-deferred'),
        pytest.param(True, [], _NO_BETAS, _NO_BETAS, id='newcomer-declared-plainly'),
        pytest.param(
            True,
            [MCPServerTool(id='deepwiki', url='https://mcp.deepwiki.com/mcp')],
            _NO_BETAS,
            [['mcp-client-2025-04-04']] * 3,
            id='newcomer-declared-plainly-native-mcp-server',
        ),
    ],
)
async def test_anthropic_count_tokens_sends_the_tool_addition_beta_its_request_sends(
    allow_model_requests: None,
    restrict: bool,
    native_tools: list[AbstractNativeTool],
    count_betas: list[list[str]],
    request_betas: list[list[str]],
):
    """`count_tokens` sends the `tool_addition` beta exactly when the request it precedes does.

    A deferred newcomer is revealed through a `tool_addition`, which needs the beta on both. A `tool_choice` naming
    only the newcomer declares it plainly instead, so neither sends it. The count leaves out `mcp_servers`, which the
    endpoint rejects, so it leaves out the MCP beta as well.
    """
    usage = BetaUsage(input_tokens=1, output_tokens=1)
    client = MockAnthropic.create_mock(
        [
            completion_message([BetaToolUseBlock(id='c1', input={}, name='unlock', type='tool_use')], usage),
            completion_message([BetaToolUseBlock(id='c2', input={}, name='later', type='tool_use')], usage),
            completion_message([BetaTextBlock(text='done', type='text')], usage),
        ]
    )
    model = AnthropicModel('claude-opus-4-8', provider=AnthropicProvider(anthropic_client=client))
    capabilities: list[AbstractCapability[Any]] = [NativeTool(tool) for tool in native_tools]
    if restrict:
        capabilities.append(_RestrictToLater())

    result = await _add_function_agent(model, *capabilities).run(
        'go', usage_limits=UsageLimits(count_tokens_before_request=True)
    )

    assert result.output == 'done'
    requests = get_mock_chat_completion_kwargs(client)
    counts, creates = requests[::2], requests[1::2]
    assert [kwargs['tools'] for kwargs in counts] == [kwargs['tools'] for kwargs in creates]
    # An empty `betas` list goes out as `omit`.
    assert [kwargs['betas'] or [] for kwargs in creates] == request_betas
    assert [kwargs['betas'] or [] for kwargs in counts] == count_betas


async def test_anthropic_tool_choice_excluding_a_newcomer_does_not_reveal_it(allow_model_requests: None):
    """A `tool_choice` that leaves the newcomer out of the request leaves its reveal out too.

    Anthropic rejects a `tool_addition` naming a tool the request doesn't declare.
    """
    usage = BetaUsage(input_tokens=1, output_tokens=1)
    client = MockAnthropic.create_mock(
        [
            completion_message([BetaToolUseBlock(id='c1', input={}, name='unlock', type='tool_use')], usage),
            completion_message([BetaTextBlock(text='done', type='text')], usage),
        ]
    )
    model = AnthropicModel('claude-opus-4-8', provider=AnthropicProvider(anthropic_client=client))

    class RestrictToUnlock(AbstractCapability[Any]):
        async def before_model_request(
            self, ctx: RunContext[Any], request_context: ModelRequestContext
        ) -> ModelRequestContext:
            request_context.model_settings = merge_model_settings(
                request_context.model_settings, ModelSettings(tool_choice=ToolOrOutput(function_tools=['unlock']))
            )
            return request_context

    result = await _add_function_agent(model, RestrictToUnlock()).run('go')

    assert result.output == 'done'
    assert _delta_parts(result.all_messages()) == [ToolAvailabilityDeltaPart(tools_added=['later'])]
    requests = get_mock_chat_completion_kwargs(client)
    assert [[tool['name'] for tool in kwargs['tools']] for kwargs in requests] == [['unlock'], ['unlock']]
    assert not [node for node in _walk(requests[1]['messages']) if node.get('type') == 'tool_addition']


def _responses_text() -> Any:
    return response_message(
        [
            ResponseOutputMessage(
                id='m',
                content=[ResponseOutputText(text='done', type='output_text', annotations=[])],
                role='assistant',
                status='completed',
                type='message',
            )
        ]
    )


def _responses_call(name: str, call_id: str) -> Any:
    return response_message(
        [ResponseFunctionToolCall(type='function_call', name=name, arguments='{}', call_id=call_id, id=f'fc_{call_id}')]
    )


def _walk(node: Any) -> list[dict[str, Any]]:
    if isinstance(node, dict):
        return [node, *(found for value in node.values() for found in _walk(value))]  # pyright: ignore[reportUnknownVariableType]
    if isinstance(node, list):
        return [found for value in node for found in _walk(value)]  # pyright: ignore[reportUnknownVariableType]
    return []


@pytest.mark.parametrize('make_agent', CAUSES)
async def test_openai_responses_keeps_tools_byte_identical(allow_model_requests: None, make_agent: Any):
    """On OpenAI Responses the newcomer arrives as an `additional_tools` item and `tools` never changes."""
    client = MockOpenAIResponses.create_mock(
        [_responses_call('unlock', 'c1'), _responses_call('later', 'c2'), _responses_text()]
    )
    model = OpenAIResponsesModel('gpt-5.6', provider=OpenAIProvider(openai_client=client))
    agent = make_agent(model)
    async with agent:
        await agent.run('go')

    requests = get_mock_responses_kwargs(client)
    tools = [json.dumps(kwargs['tools'], sort_keys=True) for kwargs in requests]
    assert tools[1] == tools[0] and tools[2] == tools[0]
    additional = [node for node in _walk(requests[1]['input']) if node.get('type') == 'additional_tools']
    assert [tool['name'] for item in additional for tool in item['tools']] == ['later']
    # The item stays where it was recorded on the next request, so the message prefix doesn't move either.
    assert requests[2]['input'][: len(requests[1]['input'])] == requests[1]['input']


async def test_openai_responses_newcomer_before_a_compaction_is_added_again_after_it(allow_model_requests: None):
    """Once a compaction summarizes the newcomer's delta away, the next run records the delta again after it.

    The Responses trim drops the history before the compaction, including the `additional_tools` item
    that carried the newcomer, so the next run restores it on its first request: a new `additional_tools`
    item after the compaction, while `tools` stays as it was. The hand-built compaction response has no
    `run_id`, so it's restored by what the history records, not by which run produced it (#17183).
    """
    client = MockOpenAIResponses.create_mock(
        [_responses_call('unlock', 'c1'), _responses_call('later', 'c2'), _responses_text(), _responses_text()]
    )
    model = OpenAIResponsesModel('gpt-5.6', provider=OpenAIProvider(openai_client=client))
    agent = _add_function_agent(model)
    first = await agent.run('go')
    assert _delta_parts(first.all_messages()) == [ToolAvailabilityDeltaPart(tools_added=['later'])]

    compaction = ModelResponse(
        parts=[
            CompactionPart(content=None, provider_name='openai', provider_details={'encrypted_content': 'encrypted'})
        ],
        provider_name='openai',
    )
    second = await agent.run('again', message_history=[*first.all_messages(), compaction])

    assert _delta_parts(second.new_messages()) == [ToolAvailabilityDeltaPart(tools_added=['later'])]
    request = get_mock_responses_kwargs(client)[-1]
    assert [tool['name'] for tool in request['tools']] == ['unlock']
    assert [item.get('type') or item.get('role') for item in request['input']] == snapshot(
        ['compaction', 'user', 'additional_tools']
    )
    additional = [node for node in _walk(request['input']) if node.get('type') == 'additional_tools']
    assert [tool['name'] for item in additional for tool in item['tools']] == ['later']


class _ForceLaterUntilCalled(AbstractCapability[Any]):
    """Force the newcomer `later` by name from the request that first offers it until it has been called."""

    async def before_model_request(
        self, ctx: RunContext[Any], request_context: ModelRequestContext
    ) -> ModelRequestContext:
        offered = any(tool.name == 'later' for tool in request_context.model_request_parameters.function_tools)
        called = any(
            isinstance(part, ToolReturnPart) and part.tool_name == 'later'
            for message in request_context.messages
            for part in message.parts
        )
        if offered and not called:
            request_context.model_settings = merge_model_settings(
                request_context.model_settings, ModelSettings(tool_choice=['later'])
            )
        return request_context


@pytest.mark.parametrize('model_name', ['gpt-5.4-mini', 'gpt-5.6'])
async def test_openai_responses_tool_choice_naming_a_newcomer(allow_model_requests: None, model_name: str):
    """A `tool_choice` naming a newcomer that only an `additional_tools` item declares.

    Models before GPT-5.6 reject such a choice with a 400, so on those the forcing request declares the
    newcomer in `tools` and leaves it out of the item, and the next request goes back to the item. GPT-5.6
    accepts the item-only name, so `tools` never changes.
    """
    client = MockOpenAIResponses.create_mock(
        [_responses_call('unlock', 'c1'), _responses_call('later', 'c2'), _responses_text()]
    )
    model = OpenAIResponsesModel(model_name, provider=OpenAIProvider(openai_client=client))
    result = await _add_function_agent(model, _ForceLaterUntilCalled()).run('go')

    assert result.output == 'done'
    assert _delta_parts(result.all_messages()) == [ToolAvailabilityDeltaPart(tools_added=['later'])]
    assert [
        {
            'tool_choice': kwargs.get('tool_choice'),
            'tools': [tool['name'] for tool in kwargs['tools']],
            'additional_tools': [
                [tool['name'] for tool in item['tools']]
                for item in _walk(kwargs['input'])
                if item.get('type') == 'additional_tools'
            ],
        }
        for kwargs in get_mock_responses_kwargs(client)
    ] == snapshot(
        {
            'gpt-5.4-mini': [
                {'tool_choice': 'auto', 'tools': ['unlock'], 'additional_tools': []},
                {
                    'tool_choice': {'type': 'function', 'name': 'later'},
                    'tools': ['unlock', 'later'],
                    'additional_tools': [],
                },
                {'tool_choice': 'auto', 'tools': ['unlock'], 'additional_tools': [['later']]},
            ],
            'gpt-5.6': [
                {'tool_choice': 'auto', 'tools': ['unlock'], 'additional_tools': []},
                {
                    'tool_choice': {'type': 'function', 'name': 'later'},
                    'tools': ['unlock'],
                    'additional_tools': [['later']],
                },
                {'tool_choice': 'auto', 'tools': ['unlock'], 'additional_tools': [['later']]},
            ],
        }
    )[model_name]


@pytest.mark.parametrize('make_agent', CAUSES)
@pytest.mark.parametrize(
    ('model_name', 'reveal'),
    [('claude-opus-4-8', 'tool_addition'), ('claude-sonnet-4-6', 'tool_reference')],
)
async def test_anthropic_keeps_the_cached_tools_section(
    allow_model_requests: None, make_agent: Any, model_name: str, reveal: str
):
    """On Anthropic the newcomer is a deferred declaration plus a reveal.

    Deferred declarations are outside Anthropic's cache key, so the cached section is the non-deferred
    entries, which stay byte-identical; the newcomer's declaration is appended after them. Measured live,
    one caveat this can't see: on some models (`claude-opus-4-8`) the first deferred declaration in a run
    adds a one-time preamble, so a run with no deferred tool before the newcomer still moves its prefix
    once. `main` moves it on that request too, by appending the tool to `tools`. Models with
    mid-conversation tool changes reveal it with a `tool_addition` block, the rest with the
    `tool_reference` result of a synthesized search exchange, as for any other revealed deferred tool.
    """
    usage = BetaUsage(input_tokens=1, output_tokens=1)
    client = MockAnthropic.create_mock(
        [
            completion_message([BetaToolUseBlock(id='c1', input={}, name='unlock', type='tool_use')], usage),
            completion_message([BetaToolUseBlock(id='c2', input={}, name='later', type='tool_use')], usage),
            completion_message([BetaTextBlock(text='done', type='text')], usage),
        ]
    )
    model = AnthropicModel(model_name, provider=AnthropicProvider(anthropic_client=client))
    agent = make_agent(model)
    async with agent:
        await agent.run('go')

    requests = get_mock_chat_completion_kwargs(client)
    cached = [
        json.dumps([tool for tool in kwargs['tools'] if not tool.get('defer_loading')], sort_keys=True)
        for kwargs in requests
    ]
    assert cached[1] == cached[0] and cached[2] == cached[0]
    assert [tool['name'] for tool in requests[1]['tools'] if tool.get('defer_loading')] == ['later']
    reveals = [node for node in _walk(requests[1]['messages']) if node.get('type') == reveal]
    if reveal == 'tool_addition':
        assert reveals == [{'type': 'tool_addition', 'tool': {'type': 'tool_reference', 'name': 'later'}}]
    else:
        assert reveals == [{'type': 'tool_reference', 'tool_name': 'later'}]
    # The reveal stays where it was recorded on the next request, so the message prefix doesn't move.
    assert requests[2]['messages'][: len(requests[1]['messages'])] == requests[1]['messages']


_LIVE_PROMPT = 'Call the `unlock` tool. Once it has returned, call the `later` tool. Then reply with just "done".'


def _non_deferred_tools(body: dict[str, Any]) -> str:
    return json.dumps([tool for tool in body['tools'] if not tool.get('defer_loading')], sort_keys=True)


@pytest.mark.vcr
@pytest.mark.parametrize(
    ('model_name', 'reveal', 'shapes'),
    [
        pytest.param(
            'claude-opus-5-5',
            'tool_addition',
            snapshot(
                [
                    [('user', ['text'])],
                    [
                        ('user', ['text']),
                        ('assistant', ['thinking', 'tool_use']),
                        ('user', ['tool_result']),
                        ('system', ['tool_addition']),
                    ],
                    [
                        ('user', ['text']),
                        ('assistant', ['thinking', 'tool_use']),
                        ('user', ['tool_result']),
                        ('system', ['tool_addition']),
                        ('assistant', ['tool_use']),
                        ('user', ['tool_result']),
                    ],
                ]
            ),
            id='claude-opus-5-5-tool_addition',
        ),
        pytest.param(
            'claude-sonnet-5',
            'tool_reference',
            snapshot(
                [
                    [('user', ['text'])],
                    [
                        ('user', ['text']),
                        ('assistant', ['thinking', 'tool_use']),
                        ('user', ['tool_result']),
                        ('assistant', ['tool_use']),
                        ('user', ['tool_result']),
                    ],
                    [
                        ('user', ['text']),
                        ('assistant', ['thinking', 'tool_use']),
                        ('user', ['tool_result']),
                        ('assistant', ['tool_use']),
                        ('user', ['tool_result']),
                        ('assistant', ['tool_use']),
                        ('user', ['tool_result']),
                    ],
                ]
            ),
            id='claude-sonnet-5-tool_reference',
        ),
    ],
)
async def test_anthropic_accepts_the_newcomer_live(
    allow_model_requests: None,
    anthropic_api_key: str,
    request_capture: RequestCapture,
    model_name: str,
    reveal: str,
    shapes: list[list[tuple[str, list[str]]]],
):
    """Anthropic accepts a deferred declaration plus a reveal for a tool that was never authored as deferred."""
    model = AnthropicModel(
        model_name, provider=AnthropicProvider(api_key=anthropic_api_key, http_client=request_capture.client)
    )
    result = await _add_function_agent(model).run(_LIVE_PROMPT)

    assert _delta_parts(result.all_messages()) == [ToolAvailabilityDeltaPart(tools_added=['later'])]
    assert [part.tool_name for part in result.all_messages()[-2].parts if isinstance(part, ToolReturnPart)] == ['later']
    bodies = request_capture.bodies('/v1/messages')
    assert len(bodies) == 3
    assert _non_deferred_tools(bodies[1]) == _non_deferred_tools(bodies[0])
    assert _non_deferred_tools(bodies[2]) == _non_deferred_tools(bodies[0])
    assert [tool['name'] for tool in json_objects(bodies[1]['tools']) if tool.get('defer_loading')] == ['later']
    reveals = [node for node in _walk(bodies[1]['messages']) if node.get('type') == reveal]
    assert len(reveals) == 1
    assert [message_shape(body) for body in bodies] == shapes


@pytest.mark.vcr
async def test_openai_responses_accepts_the_newcomer_live(
    allow_model_requests: None, openai_api_key: str, request_capture: RequestCapture
):
    """OpenAI Responses accepts an `additional_tools` item for a tool that was never authored as deferred."""
    model = OpenAIResponsesModel(
        'gpt-5.6', provider=OpenAIProvider(api_key=openai_api_key, http_client=request_capture.client)
    )
    result = await _add_function_agent(model).run(_LIVE_PROMPT)

    assert _delta_parts(result.all_messages()) == [ToolAvailabilityDeltaPart(tools_added=['later'])]
    assert [part.tool_name for part in result.all_messages()[-2].parts if isinstance(part, ToolReturnPart)] == ['later']
    bodies = request_capture.bodies('/responses')
    assert len(bodies) == 3
    tools = [json.dumps(body['tools'], sort_keys=True) for body in bodies]
    assert tools[1] == tools[0] and tools[2] == tools[0]
    additional = [node for node in _walk(bodies[1]['input']) if node.get('type') == 'additional_tools']
    assert [tool['name'] for item in additional for tool in item['tools']] == ['later']


async def test_no_channel_announces_the_newcomer():
    """A model with no addition channel sends the newcomer in `tools` (unavoidably) and says when it arrived."""
    seen: list[list[ModelMessage]] = []

    def record(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        seen.append(messages)
        return _unlock_then_call_later(messages, info)

    await _add_function_agent(FunctionModel(record, profile={'supports_inline_system_prompts': True})).run('go')

    last_part = seen[1][-1].parts[-1]
    assert isinstance(last_part, SystemPromptPart)
    assert last_part.content == 'The following tool(s) are now available: `later`'


@pytest.mark.parametrize(
    ('supported_native_tools', 'announced'),
    [
        pytest.param(frozenset({WebSearchTool}), [], id='native-tool-supported'),
        pytest.param(
            frozenset[type[AbstractNativeTool]](),
            ['The following tool(s) are now available: `local_search`'],
            id='native-tool-unsupported',
        ),
    ],
)
async def test_newcomer_left_out_for_its_native_tool_is_not_announced(
    supported_native_tools: frozenset[type[AbstractNativeTool]], announced: list[str]
):
    """A newcomer that only stands in for a native tool is announced only where the native tool isn't sent.

    Where the model supports the native tool, the local fallback is left out of the request, so naming it
    would tell the model about a tool it never receives.
    """
    web_search = WebSearchTool(optional=True)
    seen: list[list[ModelMessage]] = []

    def record(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        seen.append(messages)
        if len(seen) == 1:
            return ModelResponse(parts=[ToolCallPart('unlock', {}, tool_call_id='c1')])
        return ModelResponse(parts=[TextPart('done')])

    async def admit_fallback_later(ctx: RunContext[Any], tool_defs: list[ToolDefinition]) -> list[ToolDefinition]:
        return [
            replace(tool_def, unless_native=web_search.unique_id) if tool_def.name == 'local_search' else tool_def
            for tool_def in tool_defs
            if tool_def.name != 'local_search' or ctx.run_step > 1
        ]

    model = FunctionModel(
        record, profile={'supports_inline_system_prompts': True, 'supported_native_tools': supported_native_tools}
    )
    agent = Agent(model, capabilities=[PrepareTools(admit_fallback_later), NativeTool(web_search)])
    agent.tool_plain(name='unlock')(lambda: 'unlocked')
    agent.tool_plain(name='local_search')(lambda: 'results')

    result = await agent.run('go')

    assert _delta_parts(result.all_messages()) == [ToolAvailabilityDeltaPart(tools_added=['local_search'])]
    assert [
        part.content
        for message in seen[1]
        if isinstance(message, ModelRequest)
        for part in message.parts
        if isinstance(part, SystemPromptPart)
    ] == announced


async def test_anthropic_search_hit_on_a_loaded_tool_leaves_it_in_the_cached_tools_section(allow_model_requests: None):
    """A native tool search can name a tool that was never deferred; the next run keeps declaring it as before.

    Only a tool an earlier delta named is a newcomer at a run's first request. Treating a search hit the same way
    would move a plainly declared tool to the deferred tail, and the tools cache breakpoint with it.

    Not a VCR test: it checks the exact `tools` order and `cache_control` placement of the outgoing request,
    which cassette matching would not catch.
    """
    client = MockAnthropic.create_mock(
        [completion_message([BetaTextBlock(text='again', type='text')], BetaUsage(input_tokens=1, output_tokens=1))]
    )
    model = AnthropicModel('claude-opus-5-5', provider=AnthropicProvider(anthropic_client=client))
    agent = Agent(model, model_settings=AnthropicModelSettings(anthropic_cache_tool_definitions=True))
    agent.tool_plain(name='first')(lambda: 'first ran')
    agent.tool_plain(name='rare', defer_loading=True)(lambda: 'rare ran')
    agent.tool_plain(name='last')(lambda: 'last ran')
    history: list[ModelMessage] = [
        ModelRequest(parts=[UserPromptPart('go')]),
        ModelResponse(
            parts=[
                NativeToolSearchCallPart(args={'queries': ['q']}, tool_call_id='s1', provider_name='anthropic'),
                NativeToolSearchReturnPart(
                    content={'discovered_tools': [{'name': 'last'}, {'name': 'rare'}]},
                    tool_call_id='s1',
                    provider_name='anthropic',
                ),
                TextPart('found them'),
            ],
            provider_name='anthropic',
        ),
    ]

    await agent.run('once more', message_history=history)

    (request,) = get_mock_chat_completion_kwargs(client)
    assert [
        (tool.get('name', tool.get('type')), bool(tool.get('defer_loading')), 'cache_control' in tool)
        for tool in request['tools']
    ] == snapshot(
        [('first', False, False), ('last', False, True), ('rare', True, False), ('tool_search_tool_bm25', False, False)]
    )


async def test_anthropic_reveal_an_unload_ended_leaves_the_tool_in_the_cached_tools_section(allow_model_requests: None):
    """A tool whose reveal a capability unload ended is declared in the next run as it was before the reveal.

    The unload withdrew the tool, so the reveal no longer counts as an announcement: when a later run declares the
    tool plainly again, it is not a newcomer, and the tools cache breakpoint stays where it was.

    Not a VCR test: it checks the exact `tools` order and `cache_control` placement of the outgoing request,
    which cassette matching would not catch.
    """
    client = MockAnthropic.create_mock(
        [completion_message([BetaTextBlock(text='again', type='text')], BetaUsage(input_tokens=1, output_tokens=1))]
    )
    model = AnthropicModel('claude-opus-5-5', provider=AnthropicProvider(anthropic_client=client))
    agent = Agent(model, model_settings=AnthropicModelSettings(anthropic_cache_tool_definitions=True))
    agent.tool_plain(name='first')(lambda: 'first ran')
    agent.tool_plain(name='refund_status')(lambda: 'refund ran')
    agent.tool_plain(name='last')(lambda: 'last ran')
    history: list[ModelMessage] = [
        ModelRequest(parts=[UserPromptPart('go')]),
        ModelResponse(parts=[TextPart('loading')]),
        ModelRequest(
            parts=[
                CapabilityLoadDeltaPart(loaded=['refunds'], tool_call_id='load'),
                ToolAvailabilityDeltaPart(tools_added=['refund_status'], tool_call_id='load'),
            ]
        ),
        ModelResponse(parts=[TextPart('loaded')]),
        ModelRequest(parts=[CapabilityLoadDeltaPart(unloaded=['refunds'])]),
        ModelResponse(parts=[TextPart('unloaded')]),
    ]

    result = await agent.run('once more', message_history=history)

    (request,) = get_mock_chat_completion_kwargs(client)
    assert [
        (tool.get('name', tool.get('type')), bool(tool.get('defer_loading')), 'cache_control' in tool)
        for tool in request['tools']
    ] == snapshot([('first', False, False), ('refund_status', False, False), ('last', False, True)])
    assert [
        part.tools_added
        for message in result.new_messages()
        if isinstance(message, ModelRequest)
        for part in message.parts
        if isinstance(part, ToolAvailabilityDeltaPart)
    ] == snapshot([])
