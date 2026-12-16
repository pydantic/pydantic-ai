"""`claude_agent_inherit_mcp_servers`: Claude Code brings the user's own MCP servers and runs their tools itself.

Like `test_claude_agent.py`, these run the real Claude Agent SDK against `claude_code_fake.py`, as Claude Code's traffic
is a subprocess's, not HTTP that a cassette could record.
"""

from __future__ import annotations

import asyncio
from dataclasses import replace

import pytest
from inline_snapshot import snapshot

from pydantic_ai import Agent, NativeToolCallPart, TextPart
from pydantic_ai.exceptions import ModelHTTPError, ModelRateLimitError
from pydantic_ai.messages import ModelResponse, NativeToolReturnPart

from ..conftest import IsDatetime, try_import

with try_import() as imports_successful:
    from pydantic_ai.models.claude_agent import ClaudeAgentModel, ClaudeAgentModelSettings
    from pydantic_ai.providers import _claude_agent_sessions
    from pydantic_ai.providers.claude_agent import ClaudeAgentProvider

    from .claude_code_fake import (
        NOTHING,
        FakeClaudeCode,
        FakeResponse,
        external_tool_use,
        frame_shape,
        restart,
        text,
        tool_use,
    )

pytestmark = [
    pytest.mark.skipif(not imports_successful(), reason='claude-agent-sdk not installed'),
    pytest.mark.usefixtures('allow_model_requests'),
]

SERVERS = ['claude.ai Docs', 'claude.ai Gmail']
# Literals, so the module imports without `claude-agent-sdk` and its tests are skipped.
ALL: ClaudeAgentModelSettings = {'claude_agent_inherit_mcp_servers': True}
DOCS: ClaudeAgentModelSettings = {'claude_agent_inherit_mcp_servers': ['claude.ai Docs']}


@pytest.fixture(autouse=True)
def no_status_wait(monkeypatch: pytest.MonkeyPatch) -> None:
    """Claude Code's servers load in a few seconds; the fake's load in a given number of status requests."""
    monkeypatch.setattr(_claude_agent_sessions, '_MCP_STATUS_POLL', 0)


def claude_agent(
    *responses: FakeResponse, mcp_servers: list[str] | None = None, pending_polls: int = 0
) -> tuple[ClaudeAgentModel, FakeClaudeCode]:
    servers = SERVERS if mcp_servers is None else mcp_servers
    fake = FakeClaudeCode(list(responses), mcp_servers=servers, pending_polls=pending_polls)
    provider = ClaudeAgentProvider()
    provider._sessions.transport_factory = fake  # pyright: ignore[reportPrivateUsage]
    return ClaudeAgentModel('claude-sonnet-5-5', provider=provider, settings={'max_retries': 0}), fake


def guide_call() -> FakeResponse:
    return FakeResponse(
        [external_tool_use('toolu_1', 'claude_ai_Docs', 'guide', {'items': ['index']})],
        stop_reason='tool_use',
        usage={'input_tokens': 10, 'output_tokens': 5},
    )


async def test_a_plan_limit_after_claude_codes_own_tool_call():
    """The API request after Claude Code's own call is rejected mid-response: it fails as a rate limit, not retried."""
    model, fake = claude_agent(
        guide_call(),
        FakeResponse(error='rate_limit', error_text="You've hit your limit", rate_limit_resets_at=4_000_000_000),
    )
    fake.external_results['guide'] = 'Docs are living documents.'

    with pytest.raises(ModelHTTPError, match="You've hit your limit") as exc_info:
        await Agent(model).run('What does the guide cover?', model_settings={**ALL, 'max_retries': 2})

    assert isinstance(exc_info.value, ModelRateLimitError)
    assert exc_info.value.status_code == 429
    assert len(fake.sessions) == 1


async def test_claude_codes_own_tool_calls_come_back_as_native_tool_parts():
    """Claude Code runs the call in the same turn, and the response holds the call, its result and the answer."""
    model, fake = claude_agent(
        guide_call(), FakeResponse([text('It covers docs.')], usage={'input_tokens': 20, 'output_tokens': 7})
    )
    fake.external_results['guide'] = 'Docs are living documents.'

    result = await Agent(model).run('What does the guide cover?', model_settings=ALL)

    response = result.all_messages()[-1]
    assert isinstance(response, ModelResponse)
    assert response.parts == snapshot(
        [
            NativeToolCallPart(
                tool_name='mcp_server:claude.ai Docs',
                args='{"action":"call_tool","tool_name":"guide","tool_args":{"items": ["index"]}}',
                tool_call_id='toolu_1',
                provider_name='claude-agent',
            ),
            NativeToolReturnPart(
                tool_name='mcp_server:claude.ai Docs',
                content={
                    'content': [{'citations': None, 'text': 'Docs are living documents.', 'type': 'text'}],
                    'is_error': False,
                },
                tool_call_id='toolu_1',
                timestamp=IsDatetime(),
                provider_name='claude-agent',
            ),
            TextPart(content='It covers docs.'),
        ]
    )
    assert (response.usage.input_tokens, response.usage.output_tokens) == (30, 12)
    [session] = fake.sessions
    assert (session.options.strict_mcp_config, session.options.disallowed_tools) == (False, [])


async def test_named_servers_alone_are_offered():
    """The other servers' tools are disallowed, and a call to one anyway is denied."""
    model, fake = claude_agent(
        FakeResponse([external_tool_use('toolu_1', 'claude_ai_Gmail', 'search', {})], stop_reason='tool_use'),
        FakeResponse([text('I have no access to your mail.')]),
    )

    result = await Agent(model).run('Search my mail.', model_settings=DOCS)

    assert fake.sessions[0].options.disallowed_tools == ['mcp__claude_ai_Gmail']
    response = result.all_messages()[-1]
    assert isinstance(response, ModelResponse)
    assert [part.part_kind for part in response.parts] == snapshot(['builtin-tool-call', 'builtin-tool-return', 'text'])
    assert isinstance(returned := response.parts[1], NativeToolReturnPart)
    assert returned.content == snapshot(
        {'content': [{'citations': None, 'text': 'Permission denied', 'type': 'text'}], 'is_error': True}
    )


async def test_a_result_with_no_content():
    model, fake = claude_agent(guide_call(), FakeResponse([text('Nothing there.')]))
    fake.external_results['guide'] = NOTHING

    result = await Agent(model).run('Guide?', model_settings=ALL)

    response = result.all_messages()[-1]
    assert isinstance(response, ModelResponse)
    assert isinstance(returned := response.parts[1], NativeToolReturnPart)
    assert returned.content == snapshot({'content': [], 'is_error': False})


async def test_a_server_claude_code_doesnt_have():
    model, fake = claude_agent()

    with pytest.raises(ModelHTTPError, match='no MCP server named') as exc_info:
        await Agent(model).run(
            'Hi', model_settings=ClaudeAgentModelSettings(claude_agent_inherit_mcp_servers=['Notion'])
        )

    assert exc_info.value.status_code == 400
    assert exc_info.value.body == snapshot(
        {
            'type': 'error',
            'error': {
                'type': 'invalid_request_error',
                'message': "Claude Code has no MCP server named 'Notion'; it has: 'claude.ai Docs', 'claude.ai Gmail'.",
            },
        }
    )
    assert fake.sessions == []


async def test_the_servers_are_found_once_after_they_load():
    model, fake = claude_agent(FakeResponse([text('One.')]), FakeResponse([text('Two.')]), pending_polls=2)
    agent = Agent(model, model_settings=DOCS)

    await agent.run('First.')
    await agent.run('Second.')

    assert len(fake.discoveries) == 1
    assert len(fake.sessions) == 2
    # The process that finds the servers logs its stderr too.
    assert fake.discoveries[0].options.stderr is not None
    # Each session waits for the servers it offers, not only Pydantic AI's own, which is there at once.
    assert [session.status_polls for session in fake.sessions] == [3, 3]


async def test_a_user_without_servers_doesnt_wait_for_them_again(monkeypatch: pytest.MonkeyPatch):
    """Finding no servers waits once; a session offers none, so it doesn't wait for any."""
    monkeypatch.setattr(_claude_agent_sessions, '_MCP_STATUS_WAIT', 0)
    model, fake = claude_agent(FakeResponse([text('One.')]), FakeResponse([text('Two.')]), mcp_servers=[])
    agent = Agent(model, model_settings=ALL)

    await agent.run('First.')
    await agent.run('Second.')

    assert len(fake.discoveries) == 1
    assert [session.status_polls for session in fake.sessions] == [0, 0]


async def test_concurrent_first_requests_find_the_servers_once():
    model, fake = claude_agent(FakeResponse([text('One.')]), FakeResponse([text('Two.')]), pending_polls=2)
    agent = Agent(model, model_settings=ALL)

    await asyncio.gather(agent.run('First.'), agent.run('Second.'))

    assert len(fake.discoveries) == 1
    assert len(fake.sessions) == 2


async def test_servers_that_never_finish_loading(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(_claude_agent_sessions, '_MCP_STATUS_WAIT', 0)
    model, fake = claude_agent(FakeResponse([text('One.')]), pending_polls=10**9)

    result = await Agent(model, model_settings=ALL).run('Hi')

    # The request goes ahead after the wait, with the servers that had loaded: none.
    assert result.output == 'One.'
    assert fake.sessions[0].options.disallowed_tools == []


async def test_native_tool_parts_continue_and_replay():
    """The next request continues the session; once it's gone, the history is replayed as Claude Code's own blocks."""
    model, fake = claude_agent(
        guide_call(),
        FakeResponse([text('It covers docs.')]),
        FakeResponse([text('Index.')]),
        FakeResponse([text('Docs.')]),
    )
    agent = Agent(model, model_settings=ALL)

    async with agent:
        first = await agent.run('What does the guide cover?')
        second = await agent.run('Which topic?', message_history=first.all_messages())
    restart(model)
    third = await agent.run('And my first question?', message_history=second.all_messages())

    assert third.output == 'Docs.'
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


async def test_a_call_beside_one_of_ours():
    """When the model also calls an agent tool, the response ends there, and Claude Code's result comes in the next."""
    model, fake = claude_agent(
        FakeResponse(
            [
                external_tool_use('toolu_1', 'claude_ai_Docs', 'guide', {}),
                tool_use('toolu_2', 'get_city', {}),
            ],
            stop_reason='tool_use',
        ),
        FakeResponse([text('Lisbon, and docs.')]),
        FakeResponse([text('Again.')]),
    )
    fake.external_results['guide'] = [{'type': 'text', 'text': 'Docs.'}, {'type': 'image', 'source': {}}]
    agent = Agent(model, model_settings=ALL)

    @agent.tool_plain
    def get_city() -> str:
        return 'Lisbon'

    result = await agent.run('Where, and what docs?')
    restart(model)
    again = await agent.run('Again.', message_history=result.all_messages())

    assert [
        [part.part_kind for part in message.parts]
        for message in result.all_messages()
        if isinstance(message, ModelResponse)
    ] == snapshot([['builtin-tool-call', 'tool-call'], ['builtin-tool-return', 'text']])
    assert again.output == 'Again.'
    returned = result.all_messages()[3]
    assert isinstance(returned, ModelResponse) and isinstance(returned.parts[0], NativeToolReturnPart)
    # Claude Code's own tool results reach the model as text; other content gets a note.
    assert returned.parts[0].content == snapshot(
        {
            'content': [
                {'citations': None, 'text': 'Docs.', 'type': 'text'},
                {'citations': None, 'text': '[image content]', 'type': 'text'},
            ],
            'is_error': False,
        }
    )
    assert frame_shape(fake.sessions[-1]) == snapshot(
        [
            ('user', ['text'], False),
            ('assistant', ['tool_use', 'tool_use'], True),
            ('user', ['tool_result'], False),
            ('user', ['tool_result'], False),
            ('assistant', ['text'], True),
            ('user', ['text'], True),
        ]
    )


async def test_a_result_claude_code_reports_while_the_next_call_is_streaming():
    """A result Claude Code reports while the API call that made it is still streaming comes after that call's blocks."""
    model, _ = claude_agent(
        FakeResponse(
            [
                external_tool_use('toolu_1', 'claude_ai_Slack', 'read_thread', {'thread': 'one'}),
                external_tool_use('toolu_2', 'claude_ai_Slack', 'read_thread', {'thread': 'two'}),
            ],
            stop_reason='tool_use',
            early_results=True,
        ),
        FakeResponse([text('Both read.')]),
    )
    agent = Agent(model, model_settings=ALL)

    result = await agent.run('Read both threads.')

    assert result.output == 'Both read.'
    response = result.all_messages()[1]
    assert isinstance(response, ModelResponse)
    assert [
        (part.part_kind, part.tool_call_id)
        for part in response.parts
        if isinstance(part, NativeToolCallPart | NativeToolReturnPart)
    ] == (
        snapshot(
            [
                ('builtin-tool-call', 'toolu_1'),
                ('builtin-tool-call', 'toolu_2'),
                ('builtin-tool-return', 'toolu_1'),
                ('builtin-tool-return', 'toolu_2'),
            ]
        )
    )
    calls = [part for part in response.parts if isinstance(part, NativeToolCallPart)]
    assert [call.args_as_dict()['tool_args'] for call in calls] == snapshot([{'thread': 'one'}, {'thread': 'two'}])


async def test_tool_choice_none_brings_no_servers_to_an_agent_without_tools():
    """With no tools to send, the request carries no `tool_choice` to say none: the servers stay off all the same."""
    model, fake = claude_agent(FakeResponse([text('One.')]))

    await Agent(model).run('Hi', model_settings={**ALL, 'tool_choice': 'none'})

    assert fake.discoveries == []
    [session] = fake.sessions
    assert (session.options.strict_mcp_config, session.options.disallowed_tools) == (True, [])


async def test_tool_choice_none_brings_no_servers():
    """A request that allows no tool call can't reach the user's own servers either, nor reuse a process that can."""
    model, fake = claude_agent(FakeResponse([text('One.')]), FakeResponse([text('Two.')]))
    agent = Agent(model)

    @agent.tool_plain
    def get_city() -> str:
        return 'Lisbon'  # pragma: no cover

    async with agent:
        first = await agent.run('Hi', model_settings=ALL)
        await agent.run('Again', message_history=first.all_messages(), model_settings={**ALL, 'tool_choice': 'none'})

    assert [session.options.strict_mcp_config for session in fake.sessions] == [False, True]
    assert fake.sessions[1].options.disallowed_tools == []


async def test_an_edited_tool_result_starts_a_new_process():
    """A history whose Claude Code tool result was redacted isn't continued by the process that saw the original."""
    model, fake = claude_agent(guide_call(), FakeResponse([text('It covers docs.')]), FakeResponse([text('Ok.')]))
    fake.external_results['guide'] = 'Secret notes.'
    agent = Agent(model, model_settings=ALL)

    async with agent:
        first = await agent.run('What does the guide cover?')
        history = first.all_messages()
        response = history[-1]
        returned = response.parts[1] if isinstance(response, ModelResponse) else None
        assert isinstance(response, ModelResponse) and isinstance(returned, NativeToolReturnPart)
        redacted = replace(returned, content={'content': [{'type': 'text', 'text': '[redacted]'}], 'is_error': False})
        history[-1] = replace(response, parts=[response.parts[0], redacted, *response.parts[2:]])
        await agent.run('Thanks.', message_history=history)

    assert len(fake.sessions) == 2
