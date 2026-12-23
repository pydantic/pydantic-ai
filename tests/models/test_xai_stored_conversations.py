"""xAI stored conversations: what `XaiModel` sends when continuing a stored response via `xai_previous_response_id`.

`MockXai` captures the `chat.create()` arguments as sent, so each test checks which messages follow the stored response
and whether the id is kept, using the `history_digest` recorded on the stored `ModelResponse`.

These are mock-client unit tests, not VCR tests: the xAI SDK uses gRPC for all calls, so they don't go through the
HTTP cassettes the other model tests use, and cassette matching wouldn't check the exact request body these tests pin.
"""

from __future__ import annotations as _annotations

from dataclasses import replace
from datetime import UTC, datetime

import pytest

from pydantic_ai import (
    Agent,
    CapabilityLoadDeltaPart,
    ModelMessage,
    ModelRequest,
    ModelResponse,
    TextPart,
    ToolAvailabilityDeltaPart,
    ToolReturnPart,
    UserPromptPart,
)
from pydantic_ai.models import ModelRequestParameters
from pydantic_ai.models._history_digest import continuation_digest, history_hasher

from .._inline_snapshot import snapshot
from ..conftest import try_import
from .mock_xai import MockXai, create_response, create_tool_call, get_grok_text_chunk, get_mock_chat_create_kwargs

with try_import() as imports_successful:
    from pydantic_ai.models.xai import XaiModel, XaiModelSettings
    from pydantic_ai.providers.xai import XaiProvider

pytestmark = pytest.mark.skipif(not imports_successful(), reason='xai_sdk not installed')

XAI_NON_REASONING_MODEL = 'grok-4-fast-non-reasoning'


async def test_xai_previous_response_id_sends_only_what_follows_the_stored_response(allow_model_requests: None):
    """The stored response holds the history it was created from and the instructions, so neither is sent again."""
    mock_client = MockXai.create_mock([create_response(content='first'), create_response(content='second')])
    m = XaiModel(XAI_NON_REASONING_MODEL, provider=XaiProvider(xai_client=mock_client))
    agent = Agent(m, instructions='Be brief.', model_settings=XaiModelSettings(xai_store_messages=True))

    first = await agent.run('hello')
    [*_, stored] = first.all_messages()
    assert isinstance(stored, ModelResponse) and stored.history_digest is not None
    await agent.run(
        'again',
        message_history=first.all_messages(),
        model_settings=XaiModelSettings(xai_previous_response_id='grok-123'),
    )

    second_kwargs = get_mock_chat_create_kwargs(mock_client)[1]
    assert second_kwargs['messages'] == snapshot([{'content': [{'text': 'again'}], 'role': 'ROLE_USER'}])
    assert second_kwargs['previous_response_id'] == 'grok-123'


async def test_xai_continues_after_a_tool_withdrawal(allow_model_requests: None):
    """A tool withdrawal renders the same on every request, so both follow-ups continue the stored response with
    only their new message instead of resending the history without the id."""
    mock_client = MockXai.create_mock(
        [create_response(content='first'), create_response(content='second'), create_response(content='third')]
    )
    m = XaiModel(XAI_NON_REASONING_MODEL, provider=XaiProvider(xai_client=mock_client))
    agent = Agent(m, instructions='Support policies.', model_settings=XaiModelSettings(xai_store_messages=True))
    history: list[ModelMessage] = [
        ModelRequest(
            timestamp=datetime(2026, 1, 1, tzinfo=UTC),
            parts=[UserPromptPart('First.'), ToolAvailabilityDeltaPart(tools_removed=['lookup'])],
        ),
        ModelResponse(parts=[TextPart('Hello.')]),
    ]

    settings_by_question = [
        XaiModelSettings(xai_store_messages=True),
        XaiModelSettings(xai_store_messages=True, xai_previous_response_id='grok-123'),
        XaiModelSettings(xai_store_messages=True, xai_previous_response_id='grok-123'),
    ]
    for question, settings in zip(('Has it shipped?', 'When?', 'Which carrier?'), settings_by_question, strict=True):
        result = await agent.run(question, message_history=history, model_settings=settings)
        history = result.all_messages()

    _, first_follow_up, second_follow_up = get_mock_chat_create_kwargs(mock_client)
    assert first_follow_up['previous_response_id'] == 'grok-123'
    assert first_follow_up['messages'] == snapshot([{'content': [{'text': 'When?'}], 'role': 'ROLE_USER'}])
    assert second_follow_up['previous_response_id'] == 'grok-123'
    assert second_follow_up['messages'] == snapshot([{'content': [{'text': 'Which carrier?'}], 'role': 'ROLE_USER'}])


async def test_xai_continues_after_a_capability_unload(allow_model_requests: None):
    """A capability unload renders the same on every request, so both follow-ups continue the stored response with
    only their new message instead of resending the history without the id."""
    mock_client = MockXai.create_mock(
        [create_response(content='first'), create_response(content='second'), create_response(content='third')]
    )
    m = XaiModel(XAI_NON_REASONING_MODEL, provider=XaiProvider(xai_client=mock_client))
    agent = Agent(m, instructions='Support policies.', model_settings=XaiModelSettings(xai_store_messages=True))
    history: list[ModelMessage] = [
        ModelRequest(
            timestamp=datetime(2026, 1, 1, tzinfo=UTC),
            parts=[UserPromptPart('First.'), CapabilityLoadDeltaPart(unloaded=['my-cap'], reloadable=True)],
        ),
        ModelResponse(parts=[TextPart('Hello.')]),
    ]

    settings_by_question = [
        XaiModelSettings(xai_store_messages=True),
        XaiModelSettings(xai_store_messages=True, xai_previous_response_id='grok-123'),
        XaiModelSettings(xai_store_messages=True, xai_previous_response_id='grok-123'),
    ]
    for question, settings in zip(('Has it shipped?', 'When?', 'Which carrier?'), settings_by_question, strict=True):
        result = await agent.run(question, message_history=history, model_settings=settings)
        history = result.all_messages()

    _, first_follow_up, second_follow_up = get_mock_chat_create_kwargs(mock_client)
    assert first_follow_up['previous_response_id'] == 'grok-123'
    assert first_follow_up['messages'] == snapshot([{'content': [{'text': 'When?'}], 'role': 'ROLE_USER'}])
    assert second_follow_up['previous_response_id'] == 'grok-123'
    assert second_follow_up['messages'] == snapshot([{'content': [{'text': 'Which carrier?'}], 'role': 'ROLE_USER'}])


@pytest.mark.parametrize('change', ['instructions', 'history'])
async def test_xai_previous_response_id_starts_over_after_a_change(allow_model_requests: None, change: str):
    """Changed instructions or an edited history mean the server's copy is stale: send everything, without the id."""
    mock_client = MockXai.create_mock([create_response(content='first'), create_response(content='second')])
    m = XaiModel(XAI_NON_REASONING_MODEL, provider=XaiProvider(xai_client=mock_client))
    settings = XaiModelSettings(xai_store_messages=True)
    first = await Agent(m, instructions='Be brief.', model_settings=settings).run('hello')
    history = first.all_messages()
    if change == 'history':
        request = history[0]
        assert isinstance(request, ModelRequest)
        history[0] = replace(request, parts=[UserPromptPart('hello, edited')])
    instructions = 'Be thorough.' if change == 'instructions' else 'Be brief.'

    await Agent(m, instructions=instructions, model_settings=settings).run(
        'again', message_history=history, model_settings=XaiModelSettings(xai_previous_response_id='grok-123')
    )

    second_kwargs = get_mock_chat_create_kwargs(mock_client)[1]
    assert 'previous_response_id' not in second_kwargs
    assert [message['role'] for message in second_kwargs['messages']] == snapshot(
        ['ROLE_SYSTEM', 'ROLE_USER', 'ROLE_ASSISTANT', 'ROLE_USER']
    )


async def test_xai_streamed_response_records_its_history_digest(allow_model_requests: None):
    """A streamed response stored on the server records its digest too, so a later request can continue from it."""
    stream = [get_grok_text_chunk('hi')]
    mock_client = MockXai.create_mock_stream([stream])
    m = XaiModel(XAI_NON_REASONING_MODEL, provider=XaiProvider(xai_client=mock_client))
    agent = Agent(m, instructions='Be brief.', model_settings=XaiModelSettings(xai_store_messages=True))

    async with agent.run_stream('hello') as result:
        await result.get_output()
    [*_, stored] = result.all_messages()
    assert isinstance(stored, ModelResponse) and stored.history_digest is not None


async def test_xai_streamed_snapshots_are_signed_only_once_the_stream_has_finished(allow_model_requests: None):
    """A partial snapshot already carries the response id, so it must not be signed for a client to keep."""
    stream = [get_grok_text_chunk('hel', finish_reason=''), get_grok_text_chunk('lo')]
    mock_client = MockXai.create_mock_stream([stream])
    m = XaiModel(XAI_NON_REASONING_MODEL, provider=XaiProvider(xai_client=mock_client))
    agent = Agent(m, instructions='Be brief.', model_settings=XaiModelSettings(xai_store_messages=True))

    async with agent.run_stream('hello') as result:
        digests = [response.history_digest async for response in result.stream_response(debounce_by=None)]

    assert digests[0] is None and digests[-1] is not None


@pytest.mark.parametrize('when', ['mid-stream', 'complete'])
async def test_xai_streamed_response_is_signed_over_what_the_provider_sent(allow_model_requests: None, when: str):
    """Editing a part of a snapshot can't change what a later snapshot of the same stream is signed over."""
    stream = [get_grok_text_chunk('hel', finish_reason=''), get_grok_text_chunk('lo')]
    m = XaiModel(XAI_NON_REASONING_MODEL, provider=XaiProvider(xai_client=MockXai.create_mock_stream([stream])))
    messages: list[ModelMessage] = [ModelRequest(parts=[UserPromptPart('hello')])]
    settings = XaiModelSettings(xai_store_messages=True)

    async with m.request_stream(messages, settings, ModelRequestParameters()) as response_stream:
        async for _ in response_stream:
            if when == 'mid-stream':
                part = response_stream.get().parts[0]
                assert isinstance(part, TextPart)
                part.content = 'redacted'
                break
        async for _ in response_stream:
            pass
        if when == 'complete':
            part = response_stream.get().parts[0]
            assert isinstance(part, TextPart)
            part.content = 'redacted'
        response = response_stream.get()

    expected = continuation_digest(history_hasher(messages, None), [TextPart('hello')], response.provider_response_id)
    assert response.history_digest == expected


async def test_xai_response_started_from_an_unverified_seed_id_is_not_signed(allow_model_requests: None):
    """An id of the application's own, with no stored response to verify, still continues; its response is unsigned.

    xAI holds the seed's history, which a digest of the local suffix wouldn't cover, so a later child can't pass a check
    and bring back turns nobody signed.
    """
    mock_client = MockXai.create_mock([create_response(content='from the seed')])
    m = XaiModel(XAI_NON_REASONING_MODEL, provider=XaiProvider(xai_client=mock_client))
    agent = Agent(m, instructions='Be brief.')

    result = await agent.run(
        'continue',
        model_settings=XaiModelSettings(xai_store_messages=True, xai_previous_response_id='seed-id'),
    )

    *_, response = result.all_messages()
    assert isinstance(response, ModelResponse) and response.history_digest is None
    assert get_mock_chat_create_kwargs(mock_client)[0]['previous_response_id'] == 'seed-id'


async def test_xai_seeded_conversation_keeps_continuing_from_the_seed_id(allow_model_requests: None):
    """The seed isn't in the history, so passing it again on a later turn sends the request as given."""
    mock_client = MockXai.create_mock([create_response(content='first'), create_response(content='second')])
    m = XaiModel(XAI_NON_REASONING_MODEL, provider=XaiProvider(xai_client=mock_client))
    agent = Agent(
        m,
        instructions='Be brief.',
        model_settings=XaiModelSettings(xai_store_messages=True, xai_previous_response_id='seed-id'),
    )

    first = await agent.run('continue')
    await agent.run('again', message_history=first.all_messages())

    second_kwargs = get_mock_chat_create_kwargs(mock_client)[1]
    assert second_kwargs['previous_response_id'] == 'seed-id'
    assert [message['role'] for message in second_kwargs['messages']] == [
        'ROLE_SYSTEM',
        'ROLE_USER',
        'ROLE_ASSISTANT',
        'ROLE_USER',
    ]


async def test_xai_seeded_conversation_starts_over_when_continuing_from_its_unsigned_response(
    allow_model_requests: None,
):
    """A seeded response is unsigned, so naming it on the next turn starts over and the seed's context is dropped."""
    mock_client = MockXai.create_mock([create_response(content='first'), create_response(content='second')])
    m = XaiModel(XAI_NON_REASONING_MODEL, provider=XaiProvider(xai_client=mock_client))
    agent = Agent(m, instructions='Be brief.', model_settings=XaiModelSettings(xai_store_messages=True))

    first = await agent.run('continue', model_settings=XaiModelSettings(xai_previous_response_id='seed-id'))
    *_, unsigned = first.all_messages()
    assert isinstance(unsigned, ModelResponse) and unsigned.history_digest is None
    assert unsigned.provider_response_id is not None
    await agent.run(
        'again',
        message_history=first.all_messages(),
        model_settings=XaiModelSettings(xai_previous_response_id=unsigned.provider_response_id),
    )

    second_kwargs = get_mock_chat_create_kwargs(mock_client)[1]
    assert 'previous_response_id' not in second_kwargs
    assert [message['role'] for message in second_kwargs['messages']] == [
        'ROLE_SYSTEM',
        'ROLE_USER',
        'ROLE_ASSISTANT',
        'ROLE_USER',
    ]


async def test_xai_response_is_signed_over_the_history_it_was_sent(
    allow_model_requests: None, monkeypatch: pytest.MonkeyPatch
):
    """Redacting the shared history while a request is pending can't change what its response is signed over."""
    mock_client = MockXai.create_mock([create_response(content='ok')])
    m = XaiModel(XAI_NON_REASONING_MODEL, provider=XaiProvider(xai_client=mock_client))
    sent_first = ModelRequest(parts=[UserPromptPart('earlier secret')])
    history: list[ModelMessage] = [sent_first, ModelResponse(parts=[TextPart('noted')])]
    original = XaiModel._create_chat  # pyright: ignore[reportPrivateUsage]

    async def create_chat(
        self: XaiModel,
        messages: list[ModelMessage],
        model_settings: XaiModelSettings,
        model_request_parameters: ModelRequestParameters,
    ) -> object:
        chat = await original(self, messages, model_settings, model_request_parameters)
        messages[0] = ModelRequest(parts=[UserPromptPart('redacted')])
        return chat

    monkeypatch.setattr(XaiModel, '_create_chat', create_chat)
    result = await Agent(m).run(
        'again', message_history=history, model_settings=XaiModelSettings(xai_store_messages=True)
    )

    *rest, response = result.all_messages()
    assert isinstance(response, ModelResponse)
    sent = [sent_first, *rest[1:]]
    expected = continuation_digest(history_hasher(sent, None), response.parts, response.provider_response_id)
    assert response.history_digest == expected


async def test_xai_previous_response_id_starts_over_without_a_stored_digest(allow_model_requests: None):
    """A response stored by an earlier release has no digest to check against: send everything, without the id."""
    mock_client = MockXai.create_mock([create_response(content='first'), create_response(content='second')])
    m = XaiModel(XAI_NON_REASONING_MODEL, provider=XaiProvider(xai_client=mock_client))
    agent = Agent(m, instructions='Be brief.', model_settings=XaiModelSettings(xai_store_messages=True))

    first = await agent.run('hello')
    *history, stored = first.all_messages()
    assert isinstance(stored, ModelResponse)
    await agent.run(
        'again',
        message_history=[*history, replace(stored, history_digest=None)],
        model_settings=XaiModelSettings(xai_previous_response_id='grok-123'),
    )

    second_kwargs = get_mock_chat_create_kwargs(mock_client)[1]
    assert 'previous_response_id' not in second_kwargs
    assert [message['role'] for message in second_kwargs['messages']] == snapshot(
        ['ROLE_SYSTEM', 'ROLE_USER', 'ROLE_ASSISTANT', 'ROLE_USER']
    )


async def test_xai_previous_response_id_starts_over_when_the_stored_digest_is_not_ascii(allow_model_requests: None):
    """A digest from client-held history that isn't ASCII just fails to match, rather than failing the request."""
    mock_client = MockXai.create_mock([create_response(content='first'), create_response(content='second')])
    m = XaiModel(XAI_NON_REASONING_MODEL, provider=XaiProvider(xai_client=mock_client))
    agent = Agent(m, instructions='Be brief.', model_settings=XaiModelSettings(xai_store_messages=True))

    first = await agent.run('hello')
    *history, stored = first.all_messages()
    assert isinstance(stored, ModelResponse)
    await agent.run(
        'again',
        message_history=[*history, replace(stored, history_digest='d\u00e9j\u00e0 vu')],
        model_settings=XaiModelSettings(xai_previous_response_id='grok-123'),
    )

    assert 'previous_response_id' not in get_mock_chat_create_kwargs(mock_client)[1]


@pytest.mark.parametrize('stream', [False, True])
async def test_xai_previous_response_id_starts_over_when_the_stored_responses_id_is_swapped(
    allow_model_requests: None, stream: bool
):
    """The digest binds the response's id, so a valid digest paired with another response's id doesn't continue."""
    if stream:
        mock_client = MockXai.create_mock_stream([[get_grok_text_chunk('first')], [get_grok_text_chunk('second')]])
    else:
        mock_client = MockXai.create_mock([create_response(content='first'), create_response(content='second')])
    m = XaiModel(XAI_NON_REASONING_MODEL, provider=XaiProvider(xai_client=mock_client))
    agent = Agent(m, instructions='Be brief.', model_settings=XaiModelSettings(xai_store_messages=True))
    settings = XaiModelSettings(xai_previous_response_id='grok-older')

    if stream:
        async with agent.run_stream('hello') as first:
            await first.get_output()
        history = first.all_messages()
    else:
        history = (await agent.run('hello')).all_messages()
    *rest, stored = history
    assert isinstance(stored, ModelResponse) and stored.provider_response_id == 'grok-123'
    history = [*rest, replace(stored, provider_response_id='grok-older')]

    if stream:
        async with agent.run_stream('again', message_history=history, model_settings=settings) as second:
            await second.get_output()
    else:
        await agent.run('again', message_history=history, model_settings=settings)

    second_kwargs = get_mock_chat_create_kwargs(mock_client)[1]
    assert 'previous_response_id' not in second_kwargs
    assert [message['role'] for message in second_kwargs['messages']] == snapshot(
        ['ROLE_SYSTEM', 'ROLE_USER', 'ROLE_ASSISTANT', 'ROLE_USER']
    )


async def test_xai_previous_response_id_orders_tool_results_by_the_stored_responses_calls(allow_model_requests: None):
    """The stored response isn't sent, but its tool calls still set the order the results that follow it go out in.

    `Model.prepare_messages` already puts tool results in call order, so this sends the continued request unprepared
    to check `XaiModel`'s own ordering.
    """
    calls = [create_tool_call('call_a', 'a', {}), create_tool_call('call_b', 'b', {})]
    mock_client = MockXai.create_mock([create_response(tool_calls=calls), create_response(content='done')])
    m = XaiModel(XAI_NON_REASONING_MODEL, provider=XaiProvider(xai_client=mock_client))
    params = ModelRequestParameters()
    history: list[ModelRequest | ModelResponse] = [ModelRequest(parts=[UserPromptPart('hello')])]
    stored = await m.request(m.prepare_messages(history, params), XaiModelSettings(xai_store_messages=True), params)
    assert stored.history_digest is not None
    results = ModelRequest(
        parts=[
            ToolReturnPart(tool_name='b', content='from b', tool_call_id='call_b'),
            ToolReturnPart(tool_name='a', content='from a', tool_call_id='call_a'),
        ]
    )

    await m.request(
        [*history, stored, results],
        XaiModelSettings(xai_store_messages=True, xai_previous_response_id='grok-123'),
        params,
    )

    second_kwargs = get_mock_chat_create_kwargs(mock_client)[1]
    assert second_kwargs['previous_response_id'] == 'grok-123'
    assert [message['tool_call_id'] for message in second_kwargs['messages']] == snapshot(['call_a', 'call_b'])


async def test_xai_previous_response_id_continues_with_the_same_history_digest_key(allow_model_requests: None):
    """A model with the same `history_digest_key` continues from the response it recorded."""
    mock_client = MockXai.create_mock([create_response(content='first'), create_response(content='second')])
    m = XaiModel(XAI_NON_REASONING_MODEL, provider=XaiProvider(xai_client=mock_client), history_digest_key=b'secret')
    settings = XaiModelSettings(xai_store_messages=True)

    first = await Agent(m, instructions='Be brief.', model_settings=settings).run('hello')
    [*_, stored] = first.all_messages()
    assert isinstance(stored, ModelResponse) and stored.history_digest is not None
    await Agent(m, instructions='Be brief.', model_settings=settings).run(
        'again',
        message_history=first.all_messages(),
        model_settings=XaiModelSettings(xai_previous_response_id='grok-123'),
    )

    second_kwargs = get_mock_chat_create_kwargs(mock_client)[1]
    assert second_kwargs['previous_response_id'] == 'grok-123'
    assert second_kwargs['messages'] == snapshot([{'content': [{'text': 'again'}], 'role': 'ROLE_USER'}])


@pytest.mark.parametrize(('recorded_with', 'continued_with'), [(None, b'secret'), (b'secret', None), (b'one', b'two')])
async def test_xai_previous_response_id_resends_a_response_recorded_with_another_history_digest_key(
    allow_model_requests: None, recorded_with: bytes | None, continued_with: bytes | None
):
    """A response recorded with another key, or none, isn't continued from: send everything, without the id."""
    mock_client = MockXai.create_mock([create_response(content='first'), create_response(content='second')])
    provider = XaiProvider(xai_client=mock_client)
    settings = XaiModelSettings(xai_store_messages=True)
    recording = XaiModel(XAI_NON_REASONING_MODEL, provider=provider, history_digest_key=recorded_with)
    first = await Agent(recording, instructions='Be brief.', model_settings=settings).run('hello')

    continuing = XaiModel(XAI_NON_REASONING_MODEL, provider=provider, history_digest_key=continued_with)
    await Agent(continuing, instructions='Be brief.', model_settings=settings).run(
        'again',
        message_history=first.all_messages(),
        model_settings=XaiModelSettings(xai_previous_response_id='grok-123'),
    )

    second_kwargs = get_mock_chat_create_kwargs(mock_client)[1]
    assert 'previous_response_id' not in second_kwargs
    assert [message['role'] for message in second_kwargs['messages']] == snapshot(
        ['ROLE_SYSTEM', 'ROLE_USER', 'ROLE_ASSISTANT', 'ROLE_USER']
    )
