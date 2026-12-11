"""The wire-only `pydantic_ai_deferred_tools` placeholder on Anthropic.

A run with a deferred capability that may add tools declares a placeholder deferred tool from its first request, so a
deferred tool that first appears mid-run (a capability load, a tool added by a hook) lands behind it and leaves the
cached prefix of the earlier requests intact. The placeholder never reaches `ctx.tools` or history. It is sent next to
any deferred tool already declared, and left out only with a native tool-search tool, on a model without standalone
`defer_loading`, or when every other entry is deferred.
"""

from __future__ import annotations as _annotations

from dataclasses import dataclass

import pytest
from inline_snapshot import snapshot
from pydantic import JsonValue

from pydantic_ai import (
    Agent,
    ModelMessage,
    ModelMessagesTypeAdapter,
    ModelRequest,
    ModelResponse,
    RunContext,
    Tool,
    UserPromptPart,
)
from pydantic_ai.capabilities import AbstractCapability, Capability, ToolSearch
from pydantic_ai.exceptions import UserError
from pydantic_ai.models import ModelRequestParameters
from pydantic_ai.tools import ToolDefinition
from pydantic_ai.toolsets import AbstractToolset, AgentToolset, FunctionToolset

from ..conftest import RequestCapture, try_import
from .conftest import AnthropicModelFactory, json_objects

with try_import() as imports_successful:
    from anthropic.types.beta import BetaTextBlock, BetaUsage

    from pydantic_ai.models.anthropic import AnthropicModel, AnthropicModelSettings
    from pydantic_ai.providers.anthropic import AnthropicProvider

    from .test_anthropic import MockAnthropic, completion_message, get_mock_chat_completion_kwargs

pytestmark = pytest.mark.skipif(not imports_successful(), reason='anthropic not installed')

_DEFERRED_TOOLS_PLACEHOLDER: dict[str, JsonValue] = {
    'name': 'pydantic_ai_deferred_tools',
    'description': 'Placeholder that lets deferred tools be added later; never callable.',
    'input_schema': {'type': 'object', 'properties': {}},
    'defer_loading': True,
}


def _refunds_capability() -> Capability[None]:
    refunds = Capability[None](id='refunds', description='Refund policy tools.', defer_loading=True)

    @refunds.tool_plain
    def lookup_refund_policy(order_id: str) -> str:  # pragma: no cover
        return f'{order_id}: refund allowed'

    return refunds


def _tool_names(body: dict[str, JsonValue]) -> list[str]:
    return [str(tool.get('name', tool.get('type'))) for tool in json_objects(body['tools'])]


@pytest.mark.vcr()
async def test_anthropic_deferred_capability_run_declares_a_placeholder_deferred_tool_on_every_request(
    allow_model_requests: None, anthropic_model: AnthropicModelFactory, request_capture: RequestCapture
):
    """A run with a deferred capability declares the placeholder from its first request, before any load.

    The first deferred declaration adds a one-time preamble to the prompt on some models, so it has to be in the
    prefix before the first real deferred tool is revealed, not on the request where that happens. The placeholder is
    wire-only: the run's tools and history never hold it.
    """
    agent: Agent[None, str] = Agent(
        anthropic_model('claude-haiku-4-5', capture=True), deps_type=type(None), capabilities=[_refunds_capability()]
    )

    result = await agent.run('First load the refunds capability. Then reply with just "Done."')

    bodies = request_capture.bodies('/v1/messages')
    # The capability's toolset waits for the load, so its tool joins `tools` after the placeholder, which is there
    # from the first request.
    first_body, body_after_load = bodies
    assert _tool_names(first_body) == ['load_capability', 'pydantic_ai_deferred_tools']
    assert _tool_names(body_after_load) == ['load_capability', 'pydantic_ai_deferred_tools', 'lookup_refund_policy']
    for body in bodies:
        assert json_objects(body['tools'])[1] == _DEFERRED_TOOLS_PLACEHOLDER
    assert 'pydantic_ai_deferred_tools' not in ModelMessagesTypeAdapter.dump_json(result.all_messages()).decode()


@pytest.mark.vcr()
async def test_anthropic_deferred_capability_tool_added_mid_run_follows_the_placeholder(
    allow_model_requests: None, anthropic_model: AnthropicModelFactory, request_capture: RequestCapture
):
    """A deferred tool that first appears mid-run lands after a placeholder declared from the first request.

    No tool is deferred on request 1, so without the placeholder the later request would be the first to
    declare a deferred tool and, on `claude-sonnet-5-5`, add the one-time preamble, moving the cached prefix. Each
    request's tools must stay a prefix of the next one's, and the request that adds `late_notes_lookup` must read
    the whole prefix the first request wrote.
    """
    toolset = FunctionToolset[None]()
    notes = Capability[None](id='notes', description='Notes tools.', toolsets=[toolset], defer_loading=True)
    # Past the model's minimum cacheable prefix, so the instructions breakpoint caches the tools and system prompt.
    policy_notes = ' '.join(
        f'Policy note {i}: orders from region {i} are refundable within {10 + i} days of delivery.' for i in range(400)
    )
    agent: Agent[None, str] = Agent(
        anthropic_model('claude-sonnet-5-5', capture=True),
        deps_type=type(None),
        instructions=f'You keep notes. {policy_notes}',
        capabilities=[notes],
        model_settings=AnthropicModelSettings(anthropic_cache_instructions=True),
    )

    @agent.tool_plain
    def add_tool() -> str:
        def late_notes_lookup(topic: str) -> str:  # pragma: no cover
            return topic

        toolset.add_function(late_notes_lookup)
        return 'Added.'

    # The capability's toolset waits for the load, so `late_notes_lookup` joins `tools` only once `notes` is loaded.
    result = await agent.run('Call add_tool once, then load the notes capability, then reply with just "Done."')

    names = [_tool_names(body) for body in request_capture.bodies('/v1/messages')]
    assert len(names) >= 2
    assert names[0] == ['load_capability', 'add_tool', 'pydantic_ai_deferred_tools']
    for earlier, later in zip(names, names[1:]):
        assert later[: len(earlier)] == earlier
    assert names[-1] == ['load_capability', 'add_tool', 'pydantic_ai_deferred_tools', 'late_notes_lookup']
    last_tools = json_objects(request_capture.bodies('/v1/messages')[-1]['tools'])
    assert last_tools[3]['defer_loading'] is True
    usages = [
        (r.usage.cache_write_tokens, r.usage.cache_read_tokens)
        for r in result.all_messages()
        if isinstance(r, ModelResponse)
    ]
    # The first request wrote the prefix (or read it, when an earlier recording left it warm); the request that adds
    # `late_notes_lookup` reads all of it and writes nothing.
    first_cached = sum(usages[0])
    assert first_cached == snapshot(11828)
    assert usages[-1] == (0, first_cached)


@pytest.mark.vcr()
async def test_anthropic_placeholder_deferred_tool_is_declared_alike_in_a_later_run(
    allow_model_requests: None, anthropic_model: AnthropicModelFactory, request_capture: RequestCapture
):
    """A later run over a history that loaded the capability declares the same `tools` as the first run did after the load."""
    agent: Agent[None, str] = Agent(
        anthropic_model('claude-haiku-4-5', capture=True), deps_type=type(None), capabilities=[_refunds_capability()]
    )

    first = await agent.run('First load the refunds capability. Then reply with just "Done."')
    first_count = len(request_capture.bodies('/v1/messages'))
    await agent.run('Reply with just "Again."', message_history=first.all_messages())

    bodies = request_capture.bodies('/v1/messages')
    assert len(bodies) > first_count
    assert bodies[first_count]['tools'] == bodies[1]['tools']


@pytest.mark.vcr()
async def test_anthropic_placeholder_deferred_tool_is_not_an_agent_tool(
    allow_model_requests: None, anthropic_model: AnthropicModelFactory, request_capture: RequestCapture
):
    """The placeholder is not in `ctx.tools`: the model can't call it, and tools can't see it."""
    agent: Agent[None, str] = Agent(
        anthropic_model('claude-haiku-4-5', capture=True), deps_type=type(None), capabilities=[_refunds_capability()]
    )
    seen: list[str] = []

    @agent.tool
    def inspect_tools(ctx: RunContext[None]) -> str:
        seen.extend(ctx.tools)
        return 'ok'

    await agent.run('Call inspect_tools once, then reply with just "Done."')

    assert sorted(seen) == ['inspect_tools', 'load_capability']
    assert 'pydantic_ai_deferred_tools' in _tool_names(request_capture.body('/v1/messages'))


@pytest.mark.vcr()
async def test_anthropic_placeholder_deferred_tool_is_left_out_without_a_deferred_capability(
    allow_model_requests: None, anthropic_model: AnthropicModelFactory, request_capture: RequestCapture
):
    """A run without a deferred capability may never reveal a deferred tool mid-run, so it declares no placeholder."""
    agent: Agent[None, str] = Agent(anthropic_model('claude-haiku-4-5', capture=True), deps_type=type(None))

    @agent.tool_plain
    def lookup_refund_policy(order_id: str) -> str:  # pragma: no cover
        return f'{order_id}: refund allowed'

    await agent.run('Reply with just "Done."')

    assert _tool_names(request_capture.body('/v1/messages')) == ['lookup_refund_policy']


async def test_anthropic_placeholder_deferred_tool_is_left_out_with_only_instructions_deferred(
    allow_model_requests: None,
):
    """A deferred capability that only loads instructions can never reveal a deferred tool, so it declares no placeholder.

    Not a VCR test: what matters is the request the run builds, not the response.
    """
    mock_client = MockAnthropic.create_mock(
        completion_message([BetaTextBlock(text='Done.', type='text')], BetaUsage(input_tokens=1, output_tokens=1))
    )
    model = AnthropicModel('claude-haiku-4-5', provider=AnthropicProvider(anthropic_client=mock_client))
    style = Capability[None](
        id='style', description='House style.', instructions='Answer in British English.', defer_loading=True
    )
    agent: Agent[None, str] = Agent(model, deps_type=type(None), capabilities=[style])

    await agent.run('Reply with just "Done."')

    [request] = get_mock_chat_completion_kwargs(mock_client)
    assert [tool['name'] for tool in request['tools']] == ['load_capability']


@dataclass
class _ToolsetFunctionCapability(AbstractCapability[None]):
    def get_toolset(self) -> AgentToolset[None] | None:
        def toolset(ctx: RunContext[None]) -> AbstractToolset[None] | None:  # pragma: no cover
            # Never called: the capability is never loaded, and its toolsets are entered only once it is.
            return None

        return toolset


@dataclass
class _WrapperToolsetCapability(AbstractCapability[None]):
    def get_wrapper_toolset(self, toolset: AbstractToolset[None]) -> AbstractToolset[None] | None:
        return None


@pytest.mark.parametrize('capability_type', [_ToolsetFunctionCapability, _WrapperToolsetCapability])
async def test_anthropic_deferred_capability_that_may_add_tools_declares_the_placeholder(
    allow_model_requests: None, capability_type: type[_ToolsetFunctionCapability] | type[_WrapperToolsetCapability]
):
    """A deferred capability whose tools are only known once it runs counts as one that may add tools.

    Not a VCR test: what matters is the request the run builds, not the response.
    """
    mock_client = MockAnthropic.create_mock(
        completion_message([BetaTextBlock(text='Done.', type='text')], BetaUsage(input_tokens=1, output_tokens=1))
    )
    model = AnthropicModel('claude-haiku-4-5', provider=AnthropicProvider(anthropic_client=mock_client))
    capability = capability_type(id='dynamic', description='Dynamic tools.', defer_loading=True)
    agent: Agent[None, str] = Agent(model, deps_type=type(None), capabilities=[capability])

    await agent.run('Reply with just "Done."')

    [request] = get_mock_chat_completion_kwargs(mock_client)
    assert [tool['name'] for tool in request['tools']] == ['load_capability', 'pydantic_ai_deferred_tools']


@pytest.mark.vcr()
async def test_anthropic_placeholder_deferred_tool_is_left_out_with_native_tool_search(
    allow_model_requests: None, anthropic_model: AnthropicModelFactory, request_capture: RequestCapture
):
    """The tool-search corpus already declares deferred entries, so a native search surface gets no placeholder."""

    def searchable_tool(query: str) -> str:  # pragma: no cover
        return query

    agent: Agent[None, str] = Agent(
        anthropic_model('claude-haiku-4-5', capture=True),
        deps_type=type(None),
        tools=[Tool(searchable_tool, defer_loading=True)],
        capabilities=[_refunds_capability(), ToolSearch(strategy='regex')],
    )

    await agent.run('Reply with just "Done."')

    names = _tool_names(request_capture.body('/v1/messages'))
    assert 'tool_search_tool_regex' in names
    assert 'pydantic_ai_deferred_tools' not in names


@pytest.mark.parametrize('count_tokens', [False, True])
async def test_anthropic_placeholder_deferred_tool_is_left_out_on_a_model_without_standalone_deferral(
    allow_model_requests: None, count_tokens: bool
):
    """A model that can't take `defer_loading` withholds deferred tools instead, so it declares no placeholder.

    Not a VCR test: it needs a model without standalone deferral and hand-built `ModelRequestParameters`
    (including `count_tokens`), and no agent run on a recorded model reaches that combination.
    """
    mock_client = MockAnthropic.create_mock(
        completion_message([BetaTextBlock(text='unused', type='text')], BetaUsage(input_tokens=1, output_tokens=1))
    )
    model = AnthropicModel('claude-3-5-haiku-latest', provider=AnthropicProvider(anthropic_client=mock_client))
    assert model.tool_deferral_mode is None
    params = ModelRequestParameters(
        function_tools=[
            ToolDefinition(name='load_capability', parameters_json_schema={'type': 'object'}),
            ToolDefinition(name='lookup_refund_policy', parameters_json_schema={'type': 'object'}, defer_loading=True),
        ],
        tool_visibility={'lookup_refund_policy': 'deferred'},
        may_add_deferred_tools=True,
    )
    messages: list[ModelMessage] = [ModelRequest(parts=[UserPromptPart(content='Hi')])]

    if count_tokens:
        await model.count_tokens(messages, None, params)
    else:
        await model.request(messages, None, params)

    [request] = get_mock_chat_completion_kwargs(mock_client)
    assert [tool['name'] for tool in request['tools']] == ['load_capability']


async def test_anthropic_count_tokens_counts_the_placeholder_deferred_tool(allow_model_requests: None):
    """The count sends the placeholder the request does, so the counted prompt matches the real one.

    Not a VCR test: it compares `count_tokens` and `request` for the same hand-built `ModelRequestParameters`,
    a model-level call no agent run makes.
    """
    mock_client = MockAnthropic.create_mock(
        completion_message([BetaTextBlock(text='unused', type='text')], BetaUsage(input_tokens=1, output_tokens=1))
    )
    model = AnthropicModel('claude-sonnet-5-5', provider=AnthropicProvider(anthropic_client=mock_client))
    params = ModelRequestParameters(
        function_tools=[ToolDefinition(name='load_capability', parameters_json_schema={'type': 'object'})],
        may_add_deferred_tools=True,
    )
    messages: list[ModelMessage] = [ModelRequest(parts=[UserPromptPart(content='Hi')])]

    await model.count_tokens(messages, None, params)
    await model.request(messages, None, params)

    count, request = get_mock_chat_completion_kwargs(mock_client)
    assert count['tools'] == request['tools']
    assert count['tools'][-1] == _DEFERRED_TOOLS_PLACEHOLDER


@pytest.mark.parametrize('count_tokens', [False, True])
async def test_anthropic_placeholder_deferred_tool_does_not_satisfy_the_all_deferred_guard(
    allow_model_requests: None, count_tokens: bool
):
    """The placeholder is deferred, so it is left out where every other entry is, and the guard still raises.

    Unit test at the `ModelRequestParameters` level: `load_capability` is always visible in a run with a deferred
    capability, so a run can't reach this.
    """
    mock_client = MockAnthropic.create_mock(
        completion_message([BetaTextBlock(text='unused', type='text')], BetaUsage(input_tokens=1, output_tokens=1))
    )
    model = AnthropicModel('claude-sonnet-5-5', provider=AnthropicProvider(anthropic_client=mock_client))
    params = ModelRequestParameters(
        function_tools=[
            ToolDefinition(name='only_tool', parameters_json_schema={'type': 'object'}, defer_loading=True)
        ],
        tool_visibility={'only_tool': 'deferred'},
        may_add_deferred_tools=True,
    )
    messages: list[ModelMessage] = [ModelRequest(parts=[UserPromptPart(content='Hi')])]
    with pytest.raises(UserError, match=r'Make at least one tool visible'):
        if count_tokens:
            await model.count_tokens(messages, None, params)
        else:
            await model.request(messages, None, params)
    assert get_mock_chat_completion_kwargs(mock_client) == []


@pytest.mark.vcr()
async def test_anthropic_loading_a_deferred_capability_keeps_the_cached_prefix(
    allow_model_requests: None, anthropic_model: AnthropicModelFactory, request_capture: RequestCapture
):
    """The request after a capability load reads the whole prefix the first request wrote.

    Cache-behavior check across a capability load, kept for the load path itself (`load_capability` results and the
    `tool_addition` reveal). The capability's toolset is entered at the load, so its tool is absent from request 1,
    which declares only `load_capability` and the placeholder, and joins as a deferred entry in the requests after the
    load. `test_anthropic_deferred_capability_tool_added_mid_run_follows_the_placeholder` covers the placeholder on its
    own.
    """
    model = anthropic_model('claude-sonnet-5-5', capture=True)
    refunds = Capability[None](
        id='refunds',
        description='Refund policy tools. Load this capability before looking up refund policy.',
        defer_loading=True,
    )

    @refunds.tool_plain
    def lookup_refund_policy(order_id: str) -> str:
        return f'{order_id}: refund allowed'

    # Past the model's minimum cacheable prefix, so the instructions breakpoint caches the tools and system prompt.
    policy_notes = ' '.join(
        f'Policy note {i}: orders from region {i} are refundable within {10 + i} days of delivery.' for i in range(400)
    )
    agent: Agent[None, str] = Agent(
        model,
        deps_type=type(None),
        instructions=f'You handle refund questions. {policy_notes}',
        capabilities=[refunds],
        model_settings=AnthropicModelSettings(anthropic_cache_instructions=True),
    )
    result = await agent.run(
        'First load the refunds capability. Then call lookup_refund_policy for order-123. Return only the tool result.'
    )

    first_body, *later_bodies = request_capture.bodies('/v1/messages')
    assert [tool['name'] for tool in json_objects(first_body['tools'])] == [
        'load_capability',
        'pydantic_ai_deferred_tools',
    ]
    for body in later_bodies:
        assert [tool['name'] for tool in json_objects(body['tools'])] == [
            'load_capability',
            'pydantic_ai_deferred_tools',
            'lookup_refund_policy',
        ]
    usages = [
        (r.usage.cache_write_tokens, r.usage.cache_read_tokens)
        for r in result.all_messages()
        if isinstance(r, ModelResponse)
    ]
    assert usages == snapshot([(11799, 0), (0, 11799), (0, 11799)])
