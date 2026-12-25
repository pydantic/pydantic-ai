"""DeepSeek Flash hosted web tools on the Chat Completions API, through `DeepSeekChatModel`."""

from __future__ import annotations

import json
from dataclasses import replace
from typing import NotRequired, TypeVar

import httpx2
import pytest
from cassetter import Cassette
from inline_snapshot import snapshot
from pydantic import BaseModel, JsonValue
from typing_extensions import TypedDict

from pydantic_ai import Agent, ModelRequest, ModelResponse, Tool, ToolCallPartDelta, ToolOutput
from pydantic_ai._utils import is_str_dict
from pydantic_ai.capabilities import AbstractCapability, WebFetch, WebSearch
from pydantic_ai.direct import model_request
from pydantic_ai.exceptions import UserError
from pydantic_ai.messages import (
    ContentCitationAnchor,
    MarkerCitationAnchor,
    ModelMessage,
    ModelMessagesTypeAdapter,
    ModelResponsePart,
    NativeToolCallPart,
    NativeToolReturnPart,
    PartDeltaEvent,
    PartStartEvent,
    TextPart,
    ThinkingPart,
    ToolCallPart,
    WebCitationSource,
)
from pydantic_ai.models import Model, ModelRequestParameters
from pydantic_ai.native_tools import WebFetchTool, WebSearchTool
from pydantic_ai.tools import ToolDefinition

from ..conftest import RequestCapture, try_import

with try_import() as imports_successful:
    from pydantic_ai.models.deepseek import DeepSeekChatModel, DeepSeekResponsesModel
    from pydantic_ai.models.openai import OpenAIChatModel, OpenAIChatModelSettings
    from pydantic_ai.providers.deepseek import DeepSeekModelProfile, DeepSeekProvider
    from pydantic_ai.providers.openai import OpenAIProvider

pytestmark = pytest.mark.skipif(not imports_successful(), reason='OpenAI SDK required')

CHAT_PATH = '/chat/completions'

OutputT = TypeVar('OutputT')


class _RecordedStep(TypedDict):
    index: int
    reasoning_content: NotRequired[str]
    calls: list[dict[str, JsonValue]]


def _recorded_steps(vcr: Cassette) -> list[_RecordedStep]:
    """The `server_tool_calls` DeepSeek returned in the first recorded response, streamed or not."""
    content = vcr.interactions[0].response.body.content
    if isinstance(content, str):
        # The last chunk before `[DONE]` carries the complete steps.
        chunks = [line for line in content.splitlines() if line.startswith('data: {')]
        return json.loads(chunks[-1].removeprefix('data: '))['choices'][0]['delta']['server_tool_calls']
    return content['choices'][0]['message']['server_tool_calls']


async def _run(agent: Agent[None, OutputT], prompt: str, *, stream: bool) -> tuple[ModelResponse, list[ModelMessage]]:
    """The first response of a run, and the run's messages after a serialization round trip."""
    if stream:
        async with agent.run_stream(prompt) as streamed:
            await streamed.get_output()
        messages, history_json = streamed.all_messages(), streamed.all_messages_json()
    else:
        result = await agent.run(prompt)
        messages, history_json = result.all_messages(), result.all_messages_json()
    history = ModelMessagesTypeAdapter.validate_json(history_json)
    # Every part survives serialization. The response's untyped `provider_details` don't: their timestamp reloads as a
    # string.
    for before, after in zip(messages, history, strict=True):
        assert before.parts == after.parts
    return next(message for message in messages if isinstance(message, ModelResponse)), history


def _part_shapes(response: ModelResponse) -> list[tuple[str, str | None]]:
    return [
        (
            type(part).__name__,
            part.tool_name if isinstance(part, ToolCallPart | NativeToolCallPart | NativeToolReturnPart) else None,
        )
        for part in response.parts
    ]


def _assistant_and_tool_messages(body: dict[str, JsonValue]) -> list[JsonValue]:
    """The assistant and tool messages in `body`, which the responses in a history go out as."""
    messages = body['messages']
    assert isinstance(messages, list)
    return [m for m in messages if isinstance(m, dict) and m['role'] in ('assistant', 'tool')]


def _assistant_message(body: dict[str, JsonValue]) -> dict[str, JsonValue]:
    messages = body['messages']
    assert isinstance(messages, list)
    (assistant,) = [m for m in messages if isinstance(m, dict) and m['role'] == 'assistant']
    return assistant


@pytest.fixture
def chat_model(request_capture: RequestCapture, deepseek_api_key: str) -> DeepSeekChatModel:
    return DeepSeekChatModel(
        'deepseek-flash', provider=DeepSeekProvider(api_key=deepseek_api_key, http_client=request_capture.client)
    )


READ_PROMPT = 'Read https://httpbin.org/json using the URL reading tool. Reply only READY, without quoting the page.'
SLIDE_PROMPT = 'What is the exact title of the first slide in the slideshow from that JSON page?'


@pytest.mark.vcr
@pytest.mark.parametrize('stream', [False, True], ids=['non_streamed', 'streamed'])
async def test_web_fetch_signed_history(
    stream: bool,
    chat_model: DeepSeekChatModel,
    request_capture: RequestCapture,
    vcr: Cassette,
    allow_model_requests: None,
) -> None:
    """The signature of a page read survives a serialized history, and restores the page with the tools off.

    The answer to the second turn is only in the page, which the history holds as a signature alone.
    """
    agent = Agent(chat_model, capabilities=[WebFetch()], model_settings={'thinking': False})
    response, history = await _run(agent, READ_PROMPT, stream=stream)
    assert _part_shapes(response) == snapshot(
        [('NativeToolCallPart', 'web_fetch'), ('NativeToolReturnPart', 'web_fetch'), ('TextPart', None)]
    )
    assert 'wonderwidgets' not in (response.text or '').lower()
    (call,) = [part for part in response.parts if isinstance(part, NativeToolCallPart)]
    (returned,) = [part for part in response.parts if isinstance(part, NativeToolReturnPart)]
    assert call.tool_call_id == returned.tool_call_id
    assert call.args == snapshot({'type': 'read_link', 'url': 'https://httpbin.org/json'})
    assert returned.content == snapshot(
        {'status': 'completed', 'page': {'url': 'https://httpbin.org/json', 'title': '', 'published_at': None}}
    )
    (step,) = _recorded_steps(vcr)
    assert call.provider_details == {
        'deepseek_web_tool': {'kind': 'read_link', 'step': 0, 'signature': step['calls'][0]['signature']}
    }
    assert response.usage.details['tool_fetch'] == 1
    assert 'tool_search' not in response.usage.details

    # Client annotations on reloaded history must not become fields of the call sent back.
    for part in history[-1].parts:
        if isinstance(part, NativeToolCallPart):
            assert part.provider_details
            part.provider_details['deepseek_web_tool']['type'] = 'client_annotation'
        elif isinstance(part, NativeToolReturnPart):
            assert is_str_dict(part.content)
            part.content['client_note'] = 'local annotation'
    follow_up = await Agent(chat_model, model_settings={'thinking': False}).run(SLIDE_PROMPT, message_history=history)
    assert 'wake up to wonderwidgets' in follow_up.output.lower()
    first, second = request_capture.bodies(CHAT_PATH)
    assert first['tools'] == [{'type': 'deepseek_read_url'}]
    assert 'web_search_options' not in first
    assert 'tools' not in second
    assert _assistant_message(second)['server_tool_calls'] == [step]


@pytest.mark.vcr
@pytest.mark.parametrize('stream', [False, True], ids=['non_streamed', 'streamed'])
async def test_web_search_citations(
    stream: bool,
    chat_model: DeepSeekChatModel,
    request_capture: RequestCapture,
    vcr: Cassette,
    allow_model_requests: None,
) -> None:
    """A search with thinking off maps DeepSeek's citations, usage and sources, and goes back unchanged.

    DeepSeek's `url_citation` offsets span the claim the source supports, with no citation marker in it, so they map to
    a `ContentCitationAnchor`, not the `MarkerCitationAnchor` OpenAI's link offsets map to.
    """
    agent = Agent(chat_model, capabilities=[WebSearch()], model_settings={'thinking': False})
    prompt = 'Search for the title of RFC 9110 on rfc-editor.org. Answer in one short sentence with a citation.'
    response, history = await _run(agent, prompt, stream=stream)
    assert _part_shapes(response) == snapshot(
        [('NativeToolCallPart', 'web_search'), ('NativeToolReturnPart', 'web_search'), ('TextPart', None)]
    )
    # DeepSeek bills no search, so the count stays in the details and isn't billed as `web_searches`.
    assert response.usage.details['tool_search'] >= 1
    assert 'tool_fetch' not in response.usage.details
    assert not hasattr(response.usage, 'web_searches')
    (returned,) = [part for part in response.parts if isinstance(part, NativeToolReturnPart)]
    assert is_str_dict(returned.content)
    source_urls = [source['url'] for source in returned.content['sources']]
    (text,) = [part for part in response.parts if isinstance(part, TextPart)]
    assert text.citations
    for citation in text.citations:
        assert isinstance(citation.anchor, ContentCitationAnchor)
        assert 'HTTP Semantics' in text.content[citation.anchor.start : citation.anchor.end]
        (source,) = citation.sources
        assert isinstance(source, WebCitationSource)
        assert source.url in source_urls

    await Agent(chat_model, model_settings={'thinking': False}).run('What title did you find?', message_history=history)
    first, second = request_capture.bodies(CHAT_PATH)
    assert first['tools'] == [{'type': 'deepseek_web_search'}]
    assert _assistant_message(second)['server_tool_calls'] == _recorded_steps(vcr)


@pytest.mark.vcr
@pytest.mark.parametrize('stream', [False, True], ids=['non_streamed', 'streamed'])
async def test_web_search_thinking_history(
    stream: bool,
    chat_model: DeepSeekChatModel,
    request_capture: RequestCapture,
    vcr: Cassette,
    allow_model_requests: None,
) -> None:
    """With thinking on, each step's thinking goes back with that step, and only the last thinking with the message.

    DeepSeek streams the thinking of all steps without a separator, so the streamed parts match the non-streamed shape
    only when each call ends the thinking before it.
    """
    agent = Agent(chat_model, capabilities=[WebSearch()], model_settings={'thinking': True})
    prompt = (
        'Search the web for RFC 9110. After you have the results, open its rfc-editor.org page and find the publication '
        'date on it. Answer in one short sentence.'
    )
    response, history = await _run(agent, prompt, stream=stream)
    follow_up = await agent.run('Which RFC was that?', message_history=history)
    assert '9110' in follow_up.output
    steps = _recorded_steps(vcr)
    assert len(steps) > 1
    *step_thinking, last_thinking = [part.content for part in response.parts if isinstance(part, ThinkingPart)]
    assert step_thinking == [step.get('reasoning_content') for step in steps]
    calls = [part for part in response.parts if isinstance(part, NativeToolCallPart)]
    assert [part.tool_call_id for part in calls] == [call['id'] for step in steps for call in step['calls']]
    assert _part_shapes(response) == [
        *(
            shape
            for step in steps
            for shape in (
                ('ThinkingPart', None),
                *[('NativeToolCallPart', 'web_search')] * len(step['calls']),
                *[('NativeToolReturnPart', 'web_search')] * len(step['calls']),
            )
        ),
        ('ThinkingPart', None),
        ('TextPart', None),
    ]

    first, second = request_capture.bodies(CHAT_PATH)
    assert first['tools'] == [{'type': 'deepseek_web_search'}]
    assistant = _assistant_message(second)
    assert assistant['server_tool_calls'] == steps
    assert assistant['reasoning_content'] == last_thinking


class Slideshow(BaseModel):
    title: str


@pytest.mark.vcr
@pytest.mark.parametrize('stream', [False, True], ids=['non_streamed', 'streamed'])
async def test_web_fetch_with_output_tool(
    stream: bool,
    chat_model: DeepSeekChatModel,
    request_capture: RequestCapture,
    vcr: Cassette,
    allow_model_requests: None,
) -> None:
    """A page read and an output tool call in one response go back in one assistant message.

    DeepSeek rejects `strict` beside its web tools, so the output tool goes out without it.
    """
    agent = Agent(
        chat_model, output_type=ToolOutput(Slideshow), capabilities=[WebFetch()], model_settings={'thinking': False}
    )
    prompt = 'Read https://httpbin.org/json and give the title of the slideshow.'
    response, history = await _run(agent, prompt, stream=stream)
    assert _part_shapes(response) == snapshot(
        [('NativeToolCallPart', 'web_fetch'), ('NativeToolReturnPart', 'web_fetch'), ('ToolCallPart', 'final_result')]
    )
    follow_up = await Agent(chat_model, model_settings={'thinking': False}).run(SLIDE_PROMPT, message_history=history)
    assert 'wake up to wonderwidgets' in follow_up.output.lower()
    first, second = request_capture.bodies(CHAT_PATH)
    assert first['tool_choice'] == 'required'
    assert first['tools'] == snapshot(
        [
            {'type': 'deepseek_read_url'},
            {
                'type': 'function',
                'function': {
                    'name': 'final_result',
                    'description': 'The final response which ends this conversation',
                    'parameters': {
                        'properties': {'title': {'type': 'string'}},
                        'required': ['title'],
                        'type': 'object',
                        'additionalProperties': False,
                    },
                },
            },
        ]
    )
    assistant = _assistant_message(second)
    assert assistant['server_tool_calls'] == _recorded_steps(vcr)
    assert assistant['tool_calls']


@pytest.mark.vcr
@pytest.mark.parametrize('chat_first', [True, False], ids=['chat_to_responses', 'responses_to_chat'])
async def test_web_fetch_history_moves_between_apis(
    chat_first: bool, request_capture: RequestCapture, deepseek_api_key: str, allow_model_requests: None
) -> None:
    """A page read over one of DeepSeek's APIs is restored over the other.

    Chat Completions calls the action `read_link` and the Responses API `open_page`. Sent back to the Responses API as
    `read_link`, the request succeeds but the page is lost, so the follow-up would not know the slide.
    """
    provider = DeepSeekProvider(api_key=deepseek_api_key, http_client=request_capture.client)
    chat = DeepSeekChatModel('deepseek-flash', provider=provider)
    responses = DeepSeekResponsesModel('deepseek-flash', provider=provider)
    reader: Model = chat if chat_first else responses
    answerer: Model = responses if chat_first else chat
    _, history = await _run(
        Agent(reader, capabilities=[WebFetch()], model_settings={'thinking': False}), READ_PROMPT, stream=False
    )
    result = await Agent(answerer, model_settings={'thinking': False}).run(SLIDE_PROMPT, message_history=history)
    assert 'wake up to wonderwidgets' in result.output.lower()
    if chat_first:
        items = request_capture.body('/responses')['input']
        assert isinstance(items, list)
        (item,) = [item for item in items if isinstance(item, dict) and item.get('type') == 'web_search_call']
        assert item['action'] == snapshot({'type': 'open_page', 'url': 'https://httpbin.org/json'})
    else:
        steps = _assistant_message(request_capture.body(CHAT_PATH))['server_tool_calls']
        assert isinstance(steps, list)
        (step,) = steps
        assert is_str_dict(step)
        assert step['index'] == 0
        assert [(call['type'], call['kind'], call['action']) for call in step['calls']] == snapshot(
            [('deepseek_read_url', 'read_link', {'type': 'open_page', 'url': 'https://httpbin.org/json'})]
        )


READ_CALL: dict[str, JsonValue] = {
    'index': 0,
    'id': 'read_1',
    'type': 'deepseek_read_url',
    'kind': 'read_link',
    'action': {'type': 'read_link', 'url': 'https://example.com'},
}
PAGE: dict[str, JsonValue] = {'url': 'https://example.com', 'title': 'Example', 'published_at': None}
READ_DONE: dict[str, JsonValue] = {**READ_CALL, 'status': 'completed', 'page': PAGE, 'signature': 'signed-page'}
USAGE: dict[str, JsonValue] = {'prompt_tokens': 10, 'completion_tokens': 2, 'total_tokens': 12}


def _completion(message: dict[str, JsonValue], usage: dict[str, JsonValue] = USAGE) -> dict[str, JsonValue]:
    return {
        'id': 'chat_1',
        'object': 'chat.completion',
        'created': 1,
        'model': 'deepseek-flash',
        'choices': [{'index': 0, 'finish_reason': 'stop', 'message': {'role': 'assistant', **message}}],
        'usage': usage,
    }


def _stream(*choices: dict[str, JsonValue]) -> str:
    chunks: list[dict[str, JsonValue]] = [
        {
            'id': 'chat_1',
            'object': 'chat.completion.chunk',
            'created': 1,
            'model': 'deepseek-flash',
            'choices': [{'index': 0, 'delta': {}, 'finish_reason': None, **choice}],
        }
        for choice in choices
    ]
    return ''.join(f'data: {json.dumps(chunk)}\n\n' for chunk in chunks) + 'data: [DONE]\n\n'


def _mock_provider(request_capture: RequestCapture, *replies: dict[str, JsonValue] | str) -> DeepSeekProvider:
    """A provider that gets each reply in turn, a completion or a stream, and records its requests."""
    remaining = iter(replies)

    def reply(request: httpx2.Request) -> httpx2.Response:
        body = next(remaining)
        if isinstance(body, str):
            return httpx2.Response(200, text=body, headers={'content-type': 'text/event-stream'})
        return httpx2.Response(200, json=body)

    request_capture.client = httpx2.AsyncClient(
        transport=httpx2.MockTransport(reply),
        event_hooks={'request': list(request_capture.client.event_hooks['request'])},
    )
    return DeepSeekProvider(api_key='test', http_client=request_capture.client)


async def test_streamed_calls_the_last_chunk_completes(
    request_capture: RequestCapture, allow_model_requests: None
) -> None:
    """The last chunk supplies a call no event announced, a result no event reported, and each page's signature.

    Events DeepSeek hasn't documented and results of unannounced calls are skipped, as the last chunk repeats every call.
    The recorded streams announce and finish each call, so only a built stream can leave any of it out.
    """
    search: dict[str, JsonValue] = {
        'index': 1,
        'id': 'search_1',
        'type': 'deepseek_web_search',
        'kind': 'search',
        'action': {'type': 'search', 'queries': ['example']},
    }
    failed: dict[str, JsonValue] = {**search, 'status': 'failed', 'error': {'code': 'unavailable'}}
    late: dict[str, JsonValue] = {**READ_DONE, 'index': 2, 'id': 'read_2', 'signature': 'late-page'}
    completed: dict[str, JsonValue] = {'index': 0, 'id': 'read_1', 'status': 'completed', 'page': PAGE}
    provider = _mock_provider(
        request_capture,
        _stream(
            {'server_tool_event': {'type': 'step_reasoning_done', 'step': 0}},
            {'server_tool_event': {'type': 'call_started', 'step': 0, 'call': READ_CALL}},
            {'server_tool_event': {'type': 'call_started', 'step': 0, 'call': search}},
            {'server_tool_event': {'type': 'call_progress', 'step': 0}},
            {'server_tool_event': {'type': 'call_completed', 'step': 0, 'call': completed}},
            {'server_tool_event': {'type': 'call_completed', 'step': 0, 'call': {**completed, 'id': 'read_2'}}},
            {'delta': {'content': 'Found it.'}},
            {
                'delta': {'content': '', 'server_tool_calls': [{'index': 0, 'calls': [READ_DONE, failed, late]}]},
                'finish_reason': 'stop',
            },
        ),
    )
    model = DeepSeekChatModel('deepseek-flash', provider=provider)
    async with model.request_stream([ModelRequest.user_text_prompt('Look.')], None, ModelRequestParameters()) as stream:
        events = [event async for event in stream]
        response = stream.get()
    calls = {part.tool_call_id: part for part in response.parts if isinstance(part, NativeToolCallPart)}
    assert {call_id: (call.provider_details or {})['deepseek_web_tool'] for call_id, call in calls.items()} == snapshot(
        {
            'read_1': {'kind': 'read_link', 'step': 0, 'signature': 'signed-page'},
            'search_1': {'kind': 'search', 'step': 0},
            'read_2': {'kind': 'read_link', 'step': 0, 'signature': 'late-page'},
        }
    )
    results = {part.tool_call_id: part for part in response.parts if isinstance(part, NativeToolReturnPart)}
    assert {call_id: (part.tool_name, part.outcome, part.content) for call_id, part in results.items()} == snapshot(
        {
            'read_1': (
                'web_fetch',
                'success',
                {
                    'status': 'completed',
                    'page': {'url': 'https://example.com', 'title': 'Example', 'published_at': None},
                },
            ),
            'search_1': ('web_search', 'failed', {'status': 'failed', 'error': {'code': 'unavailable'}}),
            'read_2': (
                'web_fetch',
                'success',
                {
                    'status': 'completed',
                    'page': {'url': 'https://example.com', 'title': 'Example', 'published_at': None},
                },
            ),
        }
    )
    # The signature reaches the finished call as a delta without arguments, which UI streams send nothing for.
    assert [event.delta for event in events if isinstance(event, PartDeltaEvent)] == snapshot(
        [
            ToolCallPartDelta(
                tool_call_id='read_1',
                provider_details={'deepseek_web_tool': {'kind': 'read_link', 'step': 0, 'signature': 'signed-page'}},
            )
        ]
    )
    # Each part starts once: no event replaces a call or result that was already streamed.
    started = [event.part for event in events if isinstance(event, PartStartEvent)]
    assert [type(part).__name__ for part in started] == snapshot(
        [
            'NativeToolCallPart',
            'NativeToolCallPart',
            'NativeToolReturnPart',
            'TextPart',
            'NativeToolReturnPart',
            'NativeToolCallPart',
            'NativeToolReturnPart',
        ]
    )


SEARCH_CALL: dict[str, JsonValue] = {
    'index': 0,
    'id': 'search_1',
    'type': 'deepseek_web_search',
    'kind': 'search',
    'action': {'type': 'search', 'queries': ['example']},
}
READ_COMPLETED: dict[str, JsonValue] = {'index': 0, 'id': 'read_1', 'status': 'completed', 'page': PAGE}
HELD_TEXT: dict[str, JsonValue] = {'delta': {'content': '<thi'}}


def _last_chunk(call: dict[str, JsonValue]) -> dict[str, JsonValue]:
    return {'delta': {'content': '', 'server_tool_calls': [{'index': 0, 'calls': [call]}]}, 'finish_reason': 'stop'}


def _event(kind: str, call: dict[str, JsonValue]) -> dict[str, JsonValue]:
    return {'server_tool_event': {'type': kind, 'step': 0, 'call': call}}


@pytest.mark.parametrize(
    'choices,expected',
    [
        pytest.param(
            [HELD_TEXT, _event('call_started', READ_CALL), _last_chunk(READ_DONE)],
            ['TextPart', 'NativeToolCallPart', 'NativeToolReturnPart'],
            id='announced',
        ),
        pytest.param(
            [HELD_TEXT, _last_chunk(READ_DONE)],
            ['TextPart', 'NativeToolCallPart', 'NativeToolReturnPart'],
            id='last_chunk_only',
        ),
        pytest.param(
            [
                _event('call_started', READ_CALL),
                HELD_TEXT,
                _event('call_completed', READ_COMPLETED),
                _last_chunk(READ_DONE),
            ],
            ['NativeToolCallPart', 'TextPart', 'NativeToolReturnPart'],
            id='completed',
        ),
        pytest.param(
            [
                _event('call_started', SEARCH_CALL),
                HELD_TEXT,
                _last_chunk({**SEARCH_CALL, 'status': 'failed', 'error': {'code': 'unavailable'}}),
            ],
            ['NativeToolCallPart', 'TextPart', 'NativeToolReturnPart'],
            id='result_in_last_chunk',
        ),
    ],
)
async def test_streamed_text_held_as_a_tag_start_is_released_before_a_web_tool_call(
    choices: list[dict[str, JsonValue]],
    expected: list[str],
    request_capture: RequestCapture,
    allow_model_requests: None,
) -> None:
    """Text that may start a thinking tag is released as its own part before a web tool part, so the order of parts holds.

    Whether a held partial tag is released depends on when the stream ends the text, which a recording can't be made to do.
    """
    model = DeepSeekChatModel('deepseek-flash', provider=_mock_provider(request_capture, _stream(*choices)))
    async with model.request_stream([ModelRequest.user_text_prompt('Look.')], None, ModelRequestParameters()) as stream:
        events = [event async for event in stream]

    started = [event.part for event in events if isinstance(event, PartStartEvent)]
    assert [type(part).__name__ for part in started] == expected
    assert [part for part in started if isinstance(part, TextPart)] == [TextPart(content='<thi')]


async def test_failed_search_and_usage_counts(request_capture: RequestCapture, allow_model_requests: None) -> None:
    """A failed call maps to a failed result, and each non-zero web tool count lands in the usage details.

    No recording holds a failed call or an image search, so a mock transport reports them.
    """
    call: dict[str, JsonValue] = {
        'index': 0,
        'id': 'search_1',
        'type': 'deepseek_web_search',
        'kind': 'image_search',
        'action': {'type': 'search', 'queries': []},
        'status': 'failed',
        'error': {'code': 'unavailable'},
    }
    reply = _completion(
        {'content': 'Nothing found.', 'server_tool_calls': [{'index': 0, 'calls': [call]}]},
        {**USAGE, 'server_tool_use': {'tool_search': 1, 'tool_fetch': 0, 'tool_image_search': 2}},
    )
    model = DeepSeekChatModel('deepseek-flash', provider=_mock_provider(request_capture, reply))
    result = await Agent(model, capabilities=[WebSearch()]).run('Find a picture of a kiwi.')
    (returned,) = [part for part in result.response.parts if isinstance(part, NativeToolReturnPart)]
    assert returned.outcome == 'failed'
    assert returned.content == {'status': 'failed', 'error': {'code': 'unavailable'}}
    assert result.response.usage.details == {'tool_search': 1, 'tool_image_search': 2}
    assert not hasattr(result.response.usage, 'web_searches')


def _search_parts(
    call_id: str, *, step: int | None, content: object = None, details: object = None
) -> list[ModelResponsePart]:
    """A search call and its result, as Chat Completions stores them, or with `step=None` as the Responses API does."""
    stored = {'deepseek_web_tool': details if details is not None else {'kind': 'search', 'step': step}}
    return [
        NativeToolCallPart(
            'web_search',
            {'type': 'search', 'queries': [call_id]},
            call_id,
            provider_name='deepseek',
            provider_details=None if step is None else stored,
        ),
        NativeToolReturnPart(
            'web_search',
            content if content is not None else {'status': 'completed', 'sources': []},
            call_id,
            provider_name='deepseek',
            provider_details={'deepseek_web_tool': {'kind': 'search'}} if step is None else None,
        ),
    ]


def _thinking(content: str) -> ThinkingPart:
    return ThinkingPart(content, id='reasoning_content', provider_name='deepseek')


@pytest.mark.parametrize(
    ('parts', 'steps', 'reasoning_content'),
    [
        pytest.param(
            [
                *_search_parts('a', step=0),
                *_search_parts('b', step=0),
                *_search_parts('c', step=1),
                TextPart('Found it.'),
            ],
            [(0, None, ['a', 'b']), (1, None, ['c'])],
            None,
            id='chat-without-thinking',
        ),
        pytest.param(
            [
                _thinking('first'),
                *_search_parts('a', step=None),
                *_search_parts('b', step=None),
                _thinking('second'),
                *_search_parts('c', step=None),
                _thinking('last'),
                TextPart('Found it.'),
            ],
            [(0, 'first', ['a', 'b']), (1, 'second', ['c'])],
            'last',
            id='responses-with-thinking',
        ),
        pytest.param(
            _search_parts('a', step=0),
            [(0, None, ['a'])],
            None,
            id='calls-only',
        ),
        pytest.param(
            [_thinking('first'), *_search_parts('a', step=0), _thinking('last')],
            [(0, 'first', ['a'])],
            'last',
            id='cut-off-in-thinking',
        ),
    ],
)
async def test_history_steps(
    parts: list[ModelResponsePart],
    steps: list[tuple[int, str | None, list[str]]],
    reasoning_content: str | None,
    request_capture: RequestCapture,
    allow_model_requests: None,
) -> None:
    """Calls in history go back in the steps they were made in, each with the thinking before it.

    The Responses API has no steps, so thinking ends one there. The claim is about what the request carries for
    histories no recording holds, so a mock transport answers.
    """
    history: list[ModelMessage] = [
        ModelRequest.user_text_prompt('Search.'),
        ModelResponse(parts=parts, provider_name='deepseek'),
    ]
    model = DeepSeekChatModel(
        'deepseek-flash', provider=_mock_provider(request_capture, _completion({'content': 'ok'}))
    )
    await Agent(model).run('What did you find?', message_history=history)
    assistant = _assistant_message(request_capture.body(CHAT_PATH))
    sent = assistant['server_tool_calls']
    assert isinstance(sent, list)
    assert [
        (step['index'], step.get('reasoning_content'), [call['id'] for call in step['calls']])
        for step in sent
        if is_str_dict(step)
    ] == steps
    assert assistant.get('reasoning_content') == reasoning_content
    # DeepSeek rejects `null` content in a message that holds nothing but web tool calls.
    assert assistant['content'] == ('Found it.' if len(steps) > 1 else '')


@pytest.mark.parametrize(
    ('parts', 'expected'),
    [
        pytest.param(
            _search_parts('a', step=0, details='edited'),
            snapshot(
                [
                    {
                        'role': 'assistant',
                        'content': None,
                        'tool_calls': [
                            {
                                'id': 'a',
                                'type': 'function',
                                'function': {'name': 'web_search', 'arguments': '{"queries":["a"]}'},
                            }
                        ],
                        'reasoning_content': '',
                    },
                    {'role': 'tool', 'tool_call_id': 'a', 'content': '[]'},
                    {'role': 'assistant', 'content': 'Found it.'},
                ]
            ),
            id='invalid-details',
        ),
        pytest.param(
            _search_parts('a', step=0, content='edited'),
            snapshot(
                [
                    {
                        'role': 'assistant',
                        'content': None,
                        'tool_calls': [
                            {
                                'id': 'a',
                                'type': 'function',
                                'function': {'name': 'web_search', 'arguments': '{"queries":["a"]}'},
                            }
                        ],
                        'reasoning_content': '',
                    },
                    {'role': 'tool', 'tool_call_id': 'a', 'content': '"edited"'},
                    {'role': 'assistant', 'content': 'Found it.'},
                ]
            ),
            id='invalid-content',
        ),
        pytest.param(
            _search_parts('a', step=0, content={'status': 'edited'}),
            snapshot(
                [
                    {
                        'role': 'assistant',
                        'content': None,
                        'tool_calls': [
                            {
                                'id': 'a',
                                'type': 'function',
                                'function': {'name': 'web_search', 'arguments': '{"queries":["a"]}'},
                            }
                        ],
                        'reasoning_content': '',
                    },
                    {'role': 'tool', 'tool_call_id': 'a', 'content': '{"status":"edited"}'},
                    {'role': 'assistant', 'content': 'Found it.'},
                ]
            ),
            id='invalid-status',
        ),
        pytest.param(
            _search_parts('a', step=0)[:1],
            snapshot(
                [
                    {
                        'role': 'assistant',
                        'content': None,
                        'tool_calls': [
                            {
                                'id': 'a',
                                'type': 'function',
                                'function': {'name': 'web_search', 'arguments': '{"queries":["a"]}'},
                            }
                        ],
                        'reasoning_content': '',
                    },
                    {'role': 'tool', 'tool_call_id': 'a', 'content': 'No result was recorded.'},
                    {'role': 'assistant', 'content': 'Found it.'},
                ]
            ),
            id='no-result',
        ),
    ],
)
async def test_history_calls_it_cant_send_back_go_as_function_calls(
    parts: list[ModelResponsePart],
    expected: list[JsonValue],
    request_capture: RequestCapture,
    allow_model_requests: None,
) -> None:
    """A call with edited data or no result isn't sent back as a DeepSeek call, but as a function tool call.

    No recording holds an edited history, so a mock transport answers.
    """
    history: list[ModelMessage] = [
        ModelRequest.user_text_prompt('Search.'),
        ModelResponse(parts=[*parts, TextPart('Found it.')], provider_name='deepseek'),
    ]
    model = DeepSeekChatModel(
        'deepseek-flash', provider=_mock_provider(request_capture, _completion({'content': 'ok'}))
    )
    await Agent(model).run('What did you find?', message_history=history)
    assert _assistant_and_tool_messages(request_capture.body(CHAT_PATH)) == expected


async def test_history_calls_from_other_provider_go_as_function_calls(
    request_capture: RequestCapture, allow_model_requests: None
) -> None:
    """A web tool call another provider ran is sent back as a function tool call, not as a DeepSeek call.

    No recording holds a mixed-provider history, so a mock transport answers.
    """
    parts = [replace(part, provider_name='other') for part in _search_parts('a', step=0)]
    history: list[ModelMessage] = [
        ModelRequest.user_text_prompt('Search.'),
        ModelResponse(parts=[*parts, TextPart('Found it.')], provider_name='deepseek'),
    ]
    model = DeepSeekChatModel(
        'deepseek-flash', provider=_mock_provider(request_capture, _completion({'content': 'ok'}))
    )
    await Agent(model).run('What did you find?', message_history=history)
    assert _assistant_and_tool_messages(request_capture.body(CHAT_PATH)) == snapshot(
        [
            {
                'role': 'assistant',
                'content': None,
                'tool_calls': [
                    {
                        'id': 'a',
                        'type': 'function',
                        'function': {'name': 'web_search', 'arguments': '{"queries":["a"]}'},
                    }
                ],
                'reasoning_content': '',
            },
            {'role': 'tool', 'tool_call_id': 'a', 'content': '[]'},
            {'role': 'assistant', 'content': 'Found it.'},
        ]
    )


@pytest.mark.parametrize('stream', [False, True], ids=['non_streamed', 'streamed'])
@pytest.mark.parametrize(
    ('model_cls', 'model_name'),
    [(DeepSeekChatModel, 'deepseek-v4-pro'), (OpenAIChatModel, 'deepseek-flash')],
    ids=['flag-off', 'openai-chat-model'],
)
async def test_without_web_tools(
    model_cls: type[OpenAIChatModel],
    model_name: str,
    stream: bool,
    request_capture: RequestCapture,
    allow_model_requests: None,
) -> None:
    """`OpenAIChatModel`, and `DeepSeekChatModel` without the profile flag, don't send, map or replay the web tools.

    Neither sends a web tool call back, so both send it as a function tool call. DeepSeek returns no web tool call for
    a request without the tools, so a mock transport does.
    """
    steps: list[JsonValue] = [{'index': 0, 'calls': [READ_DONE]}]
    annotation: dict[str, JsonValue] = {
        'type': 'url_citation',
        'url_citation': {'url': 'https://example.com', 'title': 'Example', 'start_index': 0, 'end_index': 5},
    }
    message: dict[str, JsonValue] = {'content': 'Found it.', 'annotations': [annotation], 'server_tool_calls': steps}
    reply = _stream({'delta': message, 'finish_reason': 'stop'}) if stream else _completion(message)
    model = model_cls(model_name, provider=_mock_provider(request_capture, reply, _completion({'content': 'Bye.'})))
    for capability in (WebSearch(), WebFetch()):
        with pytest.raises(UserError, match='not supported'):
            await Agent(model, capabilities=[capability]).run('Look.')
    history: list[ModelMessage] = [
        ModelRequest.user_text_prompt('Search.'),
        ModelResponse(parts=[*_search_parts('a', step=0), TextPart('Found it.')], provider_name='deepseek'),
    ]
    agent = Agent(model)
    if stream:
        async with agent.run_stream('Look.', message_history=history) as streamed:
            await streamed.get_output()
        response = streamed.response
    else:
        response = (await agent.run('Look.', message_history=history)).response
    (text,) = response.parts
    assert isinstance(text, TextPart) and text.citations
    assert isinstance(text.citations[0].anchor, MarkerCitationAnchor)
    body = request_capture.body(CHAT_PATH)
    assert 'tools' not in body
    assert _assistant_and_tool_messages(body) == snapshot(
        [
            {
                'role': 'assistant',
                'content': None,
                'tool_calls': [
                    {
                        'id': 'a',
                        'type': 'function',
                        'function': {'name': 'web_search', 'arguments': '{"queries":["a"]}'},
                    }
                ],
                'reasoning_content': '',
            },
            {'role': 'tool', 'tool_call_id': 'a', 'content': '[]'},
            {'role': 'assistant', 'content': 'Found it.'},
        ]
    )


async def test_web_search_options_without_web_tools(
    request_capture: RequestCapture, allow_model_requests: None
) -> None:
    """A profile that opts another model into Chat Completions' own web search still gets `web_search_options`.

    DeepSeek's endpoint has no such model, so a mock transport answers.
    """
    model = DeepSeekChatModel(
        'custom',
        provider=_mock_provider(request_capture, _completion({'content': 'ok'})),
        profile=DeepSeekModelProfile(openai_chat_supports_web_search=True),
    )
    await Agent(model, capabilities=[WebSearch()]).run('Search.')
    body = request_capture.body(CHAT_PATH)
    assert body['web_search_options'] == {'search_context_size': 'medium'}
    assert 'tools' not in body


# The local tools are only declared: the mocked model answers without calling one.
def _search_example(query: str) -> str:
    """Search the web."""
    raise NotImplementedError


def _fetch_example(url: str) -> str:
    """Fetch a URL."""
    raise NotImplementedError


@pytest.mark.parametrize(
    'capability',
    [
        pytest.param(
            WebSearch(native=WebSearchTool(allowed_domains=['example.com']), local=_search_example),
            id='restricted-search',
        ),
        pytest.param(WebFetch(native=False, local=_fetch_example), id='fetch-native-off'),
    ],
)
async def test_web_tool_local_fallback(
    capability: AbstractCapability[object], request_capture: RequestCapture, allow_model_requests: None
) -> None:
    """A web tool DeepSeek's server can't run as asked is declared as the local function tool instead.

    The choice is made before the request goes out, so the test reads the captured request a mock transport answers.
    """
    model = DeepSeekChatModel(
        'deepseek-flash', provider=_mock_provider(request_capture, _completion({'content': 'ok'}))
    )
    await Agent(model, capabilities=[capability]).run('Look it up.')
    tools = request_capture.body(CHAT_PATH)['tools']
    assert isinstance(tools, list)
    assert [tool['type'] for tool in tools if isinstance(tool, dict)] == ['function']


@pytest.mark.parametrize('web_fetch', [True, False])
async def test_strict_dropped_beside_web_tools(
    web_fetch: bool, request_capture: RequestCapture, allow_model_requests: None
) -> None:
    """`strict` goes out on function tools, except beside the web tools, where DeepSeek rejects it.

    The claim is about what the request carries, so a mock transport answers.
    """

    def lookup(name: str) -> str:
        """Look up a name."""
        raise NotImplementedError

    model = DeepSeekChatModel(
        'deepseek-flash', provider=_mock_provider(request_capture, _completion({'content': 'ok'}))
    )
    await Agent(model, tools=[Tool(lookup, strict=True)], capabilities=[WebFetch()] if web_fetch else []).run('Hi.')
    tools = request_capture.body(CHAT_PATH)['tools']
    assert isinstance(tools, list)
    functions = [tool['function'] for tool in tools if isinstance(tool, dict) and tool['type'] == 'function']
    assert [is_str_dict(function) and function.get('strict') for function in functions] == [None if web_fetch else True]


@pytest.mark.parametrize('web_fetch', [True, False])
async def test_named_tool_choice_beside_web_tools(
    web_fetch: bool, request_capture: RequestCapture, allow_model_requests: None
) -> None:
    """A choice of one tool goes out by name, except beside the web tools, where DeepSeek rejects it.

    There, only that tool is declared and a call is required. DeepSeek's own rejection isn't recorded, so a mock transport
    answers and the test reads the request.
    """
    model = DeepSeekChatModel(
        'deepseek-flash', provider=_mock_provider(request_capture, _completion({'content': 'ok'}))
    )
    object_schema: dict[str, JsonValue] = {'type': 'object', 'properties': {}, 'additionalProperties': False}
    await model_request(
        model,
        [ModelRequest.user_text_prompt('Look.')],
        model_settings={'tool_choice': ['lookup'], 'thinking': False},
        model_request_parameters=ModelRequestParameters(
            function_tools=[
                ToolDefinition(name='lookup', parameters_json_schema=object_schema),
                ToolDefinition(name='other', parameters_json_schema=object_schema),
            ],
            native_tools=[WebFetchTool()] if web_fetch else [],
        ),
    )
    body = request_capture.body(CHAT_PATH)
    lookup, other = (
        {'type': 'function', 'function': {'name': name, 'description': '', 'parameters': object_schema}}
        for name in ('lookup', 'other')
    )
    if web_fetch:
        assert body['tools'] == [{'type': 'deepseek_read_url'}, lookup]
        assert body['tool_choice'] == 'required'
    else:
        assert body['tools'] == [lookup, other]
        assert body['tool_choice'] == {'type': 'function', 'function': {'name': 'lookup'}}


@pytest.mark.parametrize('stream', [False, True], ids=['non_streamed', 'streamed'])
async def test_unmapped_response_data(
    stream: bool, request_capture: RequestCapture, allow_model_requests: None
) -> None:
    """The mapped web tool fields aren't reported as data the mapping doesn't read.

    The response holds a field DeepSeek doesn't send, so a mock transport answers.
    """
    steps: list[JsonValue] = [{'index': 0, 'calls': [READ_DONE]}]
    message: dict[str, JsonValue] = {'content': 'Found it.', 'server_tool_calls': steps, 'vendor_field': 'kept'}
    started: dict[str, JsonValue] = {
        'server_tool_event': {'type': 'call_started', 'step': 0, 'call': READ_CALL},
    }
    reply = _stream(started, {'delta': message, 'finish_reason': 'stop'}) if stream else _completion(message)
    agent = Agent(
        DeepSeekChatModel('deepseek-flash', provider=_mock_provider(request_capture, reply)),
        model_settings=OpenAIChatModelSettings(openai_include_unmapped_response_data=True),
        capabilities=[WebFetch()],
    )
    if stream:
        async with agent.run_stream('Read https://example.com.') as streamed:
            await streamed.get_output()
        response = streamed.response
    else:
        response = (await agent.run('Read https://example.com.')).response
    unmapped: dict[str, JsonValue] = {'delta' if stream else 'message': {'vendor_field': 'kept'}}
    assert response.provider_details
    assert response.provider_details['unmapped'] == ({'chunks': [unmapped]} if stream else unmapped)


def test_web_tool_profile_scope() -> None:
    """Only `DeepSeekChatModel` with the profile flag supports DeepSeek's web tools, and a user's profile decides last.

    These are the profiles, which no request shows.
    """
    provider = DeepSeekProvider(api_key='test')
    flash = DeepSeekChatModel('deepseek-flash', provider=provider)
    custom = DeepSeekChatModel(
        'custom', provider=provider, profile=DeepSeekModelProfile(deepseek_supports_web_tools=True)
    )
    no_search = DeepSeekChatModel(
        'deepseek-flash',
        provider=provider,
        profile=DeepSeekModelProfile(supported_native_tools=frozenset({WebFetchTool})),
    )
    off = DeepSeekChatModel(
        'deepseek-flash', provider=provider, profile=DeepSeekModelProfile(deepseek_supports_web_tools=False)
    )
    assert WebFetchTool not in OpenAIChatModel.supported_native_tools()
    assert flash.profile.get('supported_native_tools') == {WebSearchTool, WebFetchTool}
    assert custom.profile.get('supported_native_tools') == {WebSearchTool, WebFetchTool}
    assert no_search.profile.get('supported_native_tools') == {WebFetchTool}
    assert off.profile.get('supported_native_tools') == frozenset()
    restricted = WebSearchTool(allowed_domains=['example.com'])
    assert flash.unsupported_native_tool_settings(restricted) == frozenset({'allowed_domains'})


async def test_history_to_another_provider(request_capture: RequestCapture, allow_model_requests: None) -> None:
    """A signed DeepSeek read in history goes to another provider as a function tool call, without its signature.

    The claim is about what the second request carries, so a mock transport stands in for both providers.
    """
    reply = _completion({'content': 'Found it.', 'server_tool_calls': [{'index': 0, 'calls': [READ_DONE]}]})
    provider = _mock_provider(request_capture, reply, _completion({'content': 'ok'}))
    result = await Agent(DeepSeekChatModel('deepseek-flash', provider=provider), capabilities=[WebFetch()]).run(
        'Read https://example.com.'
    )
    openai = OpenAIChatModel('gpt-5.4', provider=OpenAIProvider(api_key='test', http_client=request_capture.client))
    await Agent(openai).run('What did the page say?', message_history=result.all_messages())
    assert _assistant_and_tool_messages(request_capture.body('/v1/chat/completions')) == snapshot(
        [
            {
                'role': 'assistant',
                'content': None,
                'tool_calls': [
                    {
                        'id': 'read_1',
                        'type': 'function',
                        'function': {'name': 'web_fetch', 'arguments': '{"url":"https://example.com"}'},
                    }
                ],
            },
            {
                'role': 'tool',
                'tool_call_id': 'read_1',
                'content': '{"title":"Example","url":"https://example.com","status":"completed"}',
            },
            {'role': 'assistant', 'content': 'Found it.'},
        ]
    )
