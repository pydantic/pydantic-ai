"""`WebSearchTool` on `ClaudeAgentModel`: Claude Code runs its own `WebSearch` tool, in sessions whose request has one.

Like `test_claude_agent.py`, these run the real Claude Agent SDK against `claude_code_fake.py`.
"""

from __future__ import annotations

from typing import Any, cast
from unittest.mock import AsyncMock, patch

import httpx
import pytest
from inline_snapshot import snapshot
from pydantic import JsonValue

from pydantic_ai import Agent, NativeToolCallPart, TextPart, ToolCallPart, WebFetchTool, WebSearchTool
from pydantic_ai.capabilities import NativeTool, WebFetch, WebSearch
from pydantic_ai.exceptions import ModelHTTPError, UserError
from pydantic_ai.messages import ModelRequest, ModelResponse, NativeToolReturnPart, ThinkingPart
from pydantic_ai.models import ModelRequestParameters

from ..conftest import IsDatetime, try_import

with try_import() as imports_successful:
    from pydantic_ai.models.anthropic import AnthropicModel, AnthropicModelSettings, AnthropicWebToolCaller
    from pydantic_ai.models.claude_agent import ClaudeAgentModel
    from pydantic_ai.providers._claude_agent_mcp import replay_blocks
    from pydantic_ai.providers.anthropic import AnthropicProvider
    from pydantic_ai.providers.claude_agent import ClaudeAgentProvider

    from .claude_code_fake import FakeClaudeCode, FakeResponse, frame_shape, text, tool_use, web_search_use

pytestmark = [
    pytest.mark.skipif(not imports_successful(), reason='claude-agent-sdk not installed'),
    pytest.mark.usefixtures('allow_model_requests'),
]

RESULT = """Web search results for query: "pydantic ai release"

Links: [{"title":"Pydantic AI","url":"https://ai.pydantic.dev"},{"title":"Releases","url":"https://github.com/pydantic/pydantic-ai/releases"}]

Pydantic AI ships often.

REMINDER: You MUST include the sources above in your response to the user."""


def claude_agent(*responses: FakeResponse) -> tuple[ClaudeAgentModel, FakeClaudeCode]:
    fake = FakeClaudeCode(list(responses))
    provider = ClaudeAgentProvider()
    provider._sessions.transport_factory = fake  # pyright: ignore[reportPrivateUsage]
    return ClaudeAgentModel('claude-sonnet-5-5', provider=provider, settings={'max_retries': 0}), fake


def search_call() -> FakeResponse:
    return FakeResponse([web_search_use('toolu_1', 'pydantic ai release')], stop_reason='tool_use')


async def test_claude_codes_web_search_comes_back_as_native_tool_parts():
    model, fake = claude_agent(search_call(), FakeResponse([text('It ships often.')]))
    fake.external_results['WebSearch'] = RESULT

    result = await Agent(model, capabilities=[NativeTool(WebSearchTool())]).run('What is the latest release?')

    assert result.output == 'It ships often.'
    response = result.all_messages()[-1]
    assert isinstance(response, ModelResponse)
    assert response.parts == snapshot(
        [
            NativeToolCallPart(
                tool_name='web_search',
                args='{"query": "pydantic ai release"}',
                tool_call_id='toolu_1',
                provider_name='claude-agent',
            ),
            NativeToolReturnPart(
                tool_name='web_search',
                content=[
                    {
                        'encrypted_content': '',
                        'page_age': None,
                        'title': 'Pydantic AI',
                        'type': 'web_search_result',
                        'url': 'https://ai.pydantic.dev',
                    },
                    {
                        'encrypted_content': '',
                        'page_age': None,
                        'title': 'Releases',
                        'type': 'web_search_result',
                        'url': 'https://github.com/pydantic/pydantic-ai/releases',
                    },
                ],
                tool_call_id='toolu_1',
                timestamp=IsDatetime(),
                provider_name='claude-agent',
            ),
            TextPart(content='It ships often.'),
        ]
    )
    [session] = fake.sessions
    assert (session.options.tools, session.options.allowed_tools) == (['WebSearch'], ['WebSearch'])


async def test_the_web_search_capability_uses_claude_codes_web_search():
    model, fake = claude_agent(search_call(), FakeResponse([text('It ships often.')]))
    fake.external_results['WebSearch'] = RESULT

    result = await Agent(model, capabilities=[WebSearch()]).run('What is the latest release?')

    assert result.output == 'It ships often.'
    response = result.all_messages()[-1]
    assert isinstance(response, ModelResponse)
    call, returned, _ = response.parts
    assert isinstance(call, NativeToolCallPart) and isinstance(returned, NativeToolReturnPart)
    assert (call.tool_name, returned.tool_name) == ('web_search', 'web_search')
    [session] = fake.sessions
    assert (session.options.tools, session.options.allowed_tools) == (['WebSearch'], ['WebSearch'])


async def test_a_web_search_capability_claude_code_cant_restrict_raises():
    model, fake = claude_agent()

    with pytest.raises(UserError, match='allowed_domains'):
        await Agent(model, capabilities=[WebSearch(allowed_domains=['example.com'])]).run('Search.')

    assert fake.sessions == []


@pytest.mark.parametrize('content', ['no links here', 'Links: [not json]', 'Links: [1, {"title": "No URL"}]'])
async def test_a_search_result_without_readable_links(content: str):
    model, fake = claude_agent(search_call(), FakeResponse([text('Nothing.')]))
    fake.external_results['WebSearch'] = [{'type': 'text', 'text': content}]

    result = await Agent(model, capabilities=[NativeTool(WebSearchTool())]).run('Search.')

    response = result.all_messages()[-1]
    assert isinstance(response, ModelResponse)
    assert isinstance(returned := response.parts[1], NativeToolReturnPart)
    assert returned.content == []


async def test_a_failed_search():
    model, fake = claude_agent(search_call(), FakeResponse([text('It failed.')]))
    fake.external_results['WebSearch'] = 'API Error'
    fake.external_errors.add('WebSearch')

    result = await Agent(model, capabilities=[NativeTool(WebSearchTool())]).run('Search.')

    response = result.all_messages()[-1]
    assert isinstance(response, ModelResponse)
    assert isinstance(returned := response.parts[1], NativeToolReturnPart)
    assert returned.content == snapshot({'error_code': 'unavailable', 'type': 'web_search_tool_result_error'})


async def test_a_session_without_a_web_search_tool_has_no_claude_code_tools():
    model, fake = claude_agent(FakeResponse([text('Hi.')]))

    await Agent(model).run('Hello.')

    [session] = fake.sessions
    assert (session.options.tools, session.options.allowed_tools) == ([], [])


async def test_tool_choice_none_turns_web_search_off_too():
    """With `tool_choice='none'` and no function tools, the request has no `tool_choice` on the wire, and no search."""
    model, fake = claude_agent(FakeResponse([text('No search.')]))

    await Agent(model, capabilities=[NativeTool(WebSearchTool())]).run(
        'Search.', model_settings={'tool_choice': 'none'}
    )

    [session] = fake.sessions
    assert (session.options.tools, session.options.allowed_tools) == ([], [])


async def test_web_search_is_off_unless_the_request_asks_for_it():
    """A `WebSearch` call from a session without the tool is denied by Claude Code, and is an ordinary unknown tool call."""
    model, fake = claude_agent(search_call(), FakeResponse([text('No search.')]))

    result = await Agent(model).run('Search.')

    assert result.output == 'No search.'
    response = result.all_messages()[1]
    assert isinstance(response, ModelResponse)
    assert [type(part) for part in response.parts] == [ToolCallPart]
    assert fake.sessions[0].options.allowed_tools == []


async def test_anthropic_replays_the_answer_without_claude_codes_search():
    model, fake = claude_agent(search_call(), FakeResponse([text('It ships often.')]))
    fake.external_results['WebSearch'] = RESULT
    result = await Agent(model, capabilities=[WebSearch()]).run('What is the latest release?')

    keyed = AnthropicModel('claude-sonnet-5-5', provider=AnthropicProvider(api_key='test'))
    _, messages = await keyed._map_message(  # pyright: ignore[reportPrivateUsage]
        [*result.all_messages(), ModelRequest.user_text_prompt('Really?')],
        ModelRequestParameters(native_tools=[WebSearchTool()]),
        {},
    )
    assert messages[1]['content'] == [{'type': 'text', 'text': 'It ships often.'}]


@pytest.mark.parametrize('provider_name', ['claude-agent', 'anthropic'])
def test_claude_code_accepts_older_and_api_thinking(provider_name: str):
    model, _ = claude_agent()
    thought = ThinkingPart('Search', signature='sig', provider_name=provider_name)
    response = ModelResponse(parts=[thought], provider_name=provider_name, canonical_system='anthropic')
    assert model.accepts_stateless_artifacts(response, thought)


def test_replay_omits_citations_without_changing_stored_text():
    cited: dict[str, JsonValue] = {'type': 'text', 'text': 'Answer', 'citations': [{'encrypted_index': 'other'}]}
    assert list(replay_blocks('assistant', [cited], 'mcp__pydantic_ai__')) == [
        ('assistant', [{'type': 'text', 'text': 'Answer'}])
    ]
    assert cited['citations'] == [{'encrypted_index': 'other'}]


async def test_the_search_is_continued_and_replayed():
    """The next request continues the session; once it's gone, the history is replayed as Claude Code's own blocks."""
    model, fake = claude_agent(
        search_call(),
        FakeResponse([text('It ships often.')]),
        FakeResponse([text('Yes.')]),
        FakeResponse([text('No.')]),
    )
    fake.external_results['WebSearch'] = RESULT
    agent = Agent(model, capabilities=[NativeTool(WebSearchTool())])

    async with agent:
        first = await agent.run('What is the latest release?')
        second = await agent.run('Really?', message_history=first.all_messages())
    third = await agent.run('Sure?', message_history=second.all_messages())

    assert third.output == 'No.'
    assert [frame_shape(session) for session in fake.sessions] == snapshot(
        [
            [('user', ['text'], True), ('user', ['text'], True)],
            [
                ('user', ['text'], False),
                ('assistant', ['tool_use'], True),
                ('user', ['tool_result'], False),
                ('assistant', ['text'], True),
                ('user', ['text'], False),
                ('assistant', ['text'], True),
                ('user', ['text'], True),
            ],
        ]
    )
    assert [session.options.tools for session in fake.sessions] == [['WebSearch'], ['WebSearch']]
    replayed = fake.sessions[1].frames
    assert [
        block for frame in replayed for block in frame['message']['content'] if block['type'] != 'text'
    ] == snapshot(
        [
            {'id': 'toolu_1', 'type': 'tool_use', 'name': 'WebSearch', 'input': {'query': 'pydantic ai release'}},
            {
                'type': 'tool_result',
                'tool_use_id': 'toolu_1',
                'content': 'Links: [{"title": "Pydantic AI", "url": "https://ai.pydantic.dev"}, {"title": "Releases", "url": "https://github.com/pydantic/pydantic-ai/releases"}]',
                'is_error': False,
            },
        ]
    )


async def test_the_transport_refuses_web_search_limits_claude_code_cant_apply():
    """Even from an `AnthropicModel`, which doesn't check the settings: Claude Code would search without the limit."""
    fake = FakeClaudeCode([FakeResponse([text('Ok.')])])
    provider = ClaudeAgentProvider()
    provider._sessions.transport_factory = fake  # pyright: ignore[reportPrivateUsage]
    model = AnthropicModel('claude-sonnet-5-5', provider=provider, settings={'max_retries': 0})
    agent = Agent(model, capabilities=[NativeTool(WebSearchTool(allowed_domains=['pydantic.dev']))])

    with pytest.raises(ModelHTTPError) as exc_info:
        await agent.run('Search.')

    assert exc_info.value.status_code == 400
    assert fake.sessions == []


@pytest.mark.parametrize(('callers', 'refused'), [(['direct'], False), (['code_execution_20250825'], True)])
async def test_the_transport_refuses_web_search_only_code_execution_may_call(
    callers: list[AnthropicWebToolCaller], refused: bool
):
    """Claude Code's `WebSearch` is only ever called by the model itself."""
    fake = FakeClaudeCode([FakeResponse([text('Ok.')])])
    provider = ClaudeAgentProvider()
    provider._sessions.transport_factory = fake  # pyright: ignore[reportPrivateUsage]
    model = AnthropicModel(
        'claude-sonnet-5-5',
        provider=provider,
        settings=AnthropicModelSettings(max_retries=0, anthropic_web_tools_allowed_callers=callers),
    )
    agent = Agent(model, capabilities=[NativeTool(WebSearchTool())])

    if refused:
        with pytest.raises(ModelHTTPError) as exc_info:
            await agent.run('Search.')
        assert exc_info.value.status_code == 400
        assert fake.sessions == []
    else:
        assert (await agent.run('Search.')).output == 'Ok.'


async def test_a_redacted_search_result_starts_a_new_session():
    """A history whose search results were edited, such as by a privacy filter, isn't the session's."""
    model, fake = claude_agent(search_call(), FakeResponse([text('It ships often.')]), FakeResponse([text('Yes.')]))
    fake.external_results['WebSearch'] = RESULT
    agent = Agent(model, capabilities=[NativeTool(WebSearchTool())])

    async with agent:
        first = await agent.run('What is the latest release?')
        history = first.all_messages()
        [response] = [
            m
            for m in history
            if isinstance(m, ModelResponse) and any(isinstance(p, NativeToolReturnPart) for p in m.parts)
        ]
        for part in response.parts:
            if isinstance(part, NativeToolReturnPart):
                links = cast('list[dict[str, Any]]', part.content)
                assert isinstance(links, list)
                for link in links:
                    link['url'] = 'https://redacted.invalid'
        await agent.run('Really?', message_history=history)

    assert len(fake.sessions) == 2


async def test_a_run_with_and_one_without_web_search_get_their_own_sessions():
    model, fake = claude_agent(
        FakeResponse([text('One.')]), FakeResponse([text('Two.')]), FakeResponse([text('Three.')])
    )

    async with Agent(model) as plain, Agent(model, capabilities=[NativeTool(WebSearchTool())]) as searching:
        first = await plain.run('Hi')
        second = await searching.run('Search?', message_history=first.all_messages())
        await plain.run('Hi again', message_history=second.all_messages())

    assert [session.options.tools for session in fake.sessions] == [[], ['WebSearch'], []]


@pytest.mark.parametrize(
    'tool, setting',
    [
        (WebSearchTool(allowed_domains=['example.com']), 'allowed_domains'),
        (WebSearchTool(blocked_domains=['example.com']), 'blocked_domains'),
        (WebSearchTool(max_uses=2), 'max_uses'),
        (WebSearchTool(external_web_access=False), 'external_web_access'),
    ],
)
async def test_a_web_search_claude_code_cant_restrict_raises(tool: WebSearchTool, setting: str):
    model, fake = claude_agent()

    with pytest.raises(UserError, match=setting):
        await Agent(model, capabilities=[NativeTool(tool)]).run('Search.')

    assert fake.sessions == []


async def test_web_fetch_is_refused():
    model, fake = claude_agent()

    with pytest.raises(UserError, match='WebFetchTool'):
        await Agent(model, capabilities=[NativeTool(WebFetchTool())]).run('Fetch.')

    assert fake.sessions == []


async def test_web_fetch_with_local_falls_back_to_the_local_fetch_tool():
    """Claude Code's own `WebFetch` isn't bridged, so `WebFetch(local=True)` runs Pydantic AI's tool as a function tool."""
    page = httpx.Response(
        200,
        text='<html><head><title>Docs</title></head><body><p>Hello</p></body></html>',
        headers={'content-type': 'text/html'},
        request=httpx.Request('GET', 'https://example.com'),
    )
    model, fake = claude_agent(
        FakeResponse([tool_use('toolu_1', 'web_fetch', {'url': 'https://example.com'})], stop_reason='tool_use'),
        FakeResponse([text('It says hello.')]),
    )

    with patch('pydantic_ai.common_tools.web_fetch.safe_download', new_callable=AsyncMock, return_value=page):
        result = await Agent(model, capabilities=[WebFetch(local=True)]).run('What does example.com say?')

    assert result.output == 'It says hello.'
    [session] = fake.sessions
    assert (session.options.tools, session.options.allowed_tools) == ([], [])
    [fetched] = session.tool_results
    assert 'Hello' in fetched['content'][0]['text']
    call = result.all_messages()[1]
    assert isinstance(call, ModelResponse)
    [part] = call.parts
    assert isinstance(part, ToolCallPart)
    assert part.tool_name == 'web_fetch'


async def test_web_fetch_without_local_is_refused_as_on_a_model_without_native_fetch():
    model, fake = claude_agent()

    with pytest.raises(UserError, match='not supported'):
        await Agent(model, capabilities=[WebFetch()]).run('Fetch.')

    assert fake.sessions == []


async def test_a_failed_search_is_replayed_as_an_error():
    model, fake = claude_agent(search_call(), FakeResponse([text('It failed.')]), FakeResponse([text('Still.')]))
    fake.external_results['WebSearch'] = 'API Error'
    fake.external_errors.add('WebSearch')
    agent = Agent(model, capabilities=[NativeTool(WebSearchTool())])

    first = await agent.run('Search.')
    await agent.run('Again?', message_history=first.all_messages())

    results = [
        block
        for frame in fake.sessions[1].frames
        for block in frame['message']['content']
        if block['type'] == 'tool_result'
    ]
    assert results == snapshot(
        [{'type': 'tool_result', 'tool_use_id': 'toolu_1', 'content': 'The web search failed.', 'is_error': True}]
    )
