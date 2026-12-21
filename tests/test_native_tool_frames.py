"""Another provider's native tool calls and results, sent as frames to a model that can't send them back natively.

Unit tests of the frames `Model.prepare_messages` puts in place of such parts (`_native_tool_frames`), and of the
assistant text each adapter sends them as, or the user text ahead of the reply that Claude gets them as. They build
models offline, because the claim is about what goes out for a stored history, which a cassette's request matcher
doesn't check. The live round trip from Claude's web search to
OpenAI is `test_anthropic_web_search_on_openai_responses` in `tests/models/test_openai_web_search_results.py`.
"""

from __future__ import annotations as _annotations

from collections.abc import Awaitable, Callable
from datetime import datetime, timezone
from typing import Any

import pytest

from pydantic_ai import Agent
from pydantic_ai._framing import NATIVE_TOOL_FRAME_ANNOUNCEMENT
from pydantic_ai.exceptions import UnexpectedModelBehavior
from pydantic_ai.messages import (
    BinaryContent,
    ModelMessage,
    ModelRequest,
    ModelResponse,
    NativeToolCallPart,
    NativeToolReturnPart,
    NativeToolSearchCallPart,
    NativeToolSearchReturnPart,
    SystemPromptPart,
    TextPart,
    ToolCallPart,
    ToolReturnPart,
    UserPromptPart,
)
from pydantic_ai.models import Model, ModelRequestParameters
from pydantic_ai.models.function import AgentInfo, FunctionModel
from pydantic_ai.settings import ModelSettings

from ._inline_snapshot import snapshot
from .conftest import try_import

with try_import() as openai_imports_successful:
    from openai import AsyncAzureOpenAI

    from pydantic_ai.models.deepseek import DeepSeekChatModel, DeepSeekResponsesModel
    from pydantic_ai.models.openai import OpenAIChatModel, OpenAIResponsesModel
    from pydantic_ai.providers.deepseek import DeepSeekProvider
    from pydantic_ai.providers.openai import OpenAIProvider
with try_import() as anthropic_imports_successful:
    from pydantic_ai.models.anthropic import AnthropicModel
    from pydantic_ai.providers.anthropic import AnthropicProvider
with try_import() as google_imports_successful:
    from google.genai import Client

    from pydantic_ai.models.google import GoogleModel
    from pydantic_ai.models.google_interactions import GoogleInteractionsModel
    from pydantic_ai.providers.google import GoogleProvider
with try_import() as xai_imports_successful:
    from pydantic_ai.models.xai import XaiModel
    from pydantic_ai.providers.xai import XaiProvider
with try_import() as bedrock_imports_successful:
    from pydantic_ai.models.bedrock import BedrockConverseModel
    from pydantic_ai.providers.bedrock import BedrockProvider
with try_import() as groq_imports_successful:
    from pydantic_ai.models.groq import GroqModel
    from pydantic_ai.providers.groq import GroqProvider

needs_openai = pytest.mark.skipif(not openai_imports_successful(), reason='openai not installed')
needs_anthropic = pytest.mark.skipif(not anthropic_imports_successful(), reason='anthropic not installed')
needs_google = pytest.mark.skipif(not google_imports_successful(), reason='google-genai not installed')
needs_bedrock = pytest.mark.skipif(not bedrock_imports_successful(), reason='boto3 not installed')
needs_groq = pytest.mark.skipif(not groq_imports_successful(), reason='groq not installed')
needs_xai = pytest.mark.skipif(not xai_imports_successful(), reason='xai-sdk not installed')

def native_exchange(
    provider_name: str, tool_name: str, args: Any, content: Any, *, tool_call_id: str, **details: Any
) -> list[NativeToolCallPart | NativeToolReturnPart]:
    """A native tool call and its result, as the adapter for `provider_name` stores them."""
    return [
        NativeToolCallPart(
            tool_name, args, tool_call_id=tool_call_id, provider_name=provider_name, provider_details=details or None
        ),
        NativeToolReturnPart(
            tool_name, content, tool_call_id=tool_call_id, provider_name=provider_name, provider_details=details or None
        ),
    ]


# One exchange of each kind in the shape each provider's adapter stores it, with opaque data marked `SECRET`.
EVERY_KIND: list[NativeToolCallPart | NativeToolReturnPart] = [
    *native_exchange(
        'anthropic',
        'web_search',
        {'query': 'pydantic ai'},
        [
            {
                'type': 'web_search_result',
                'title': 'Pydantic AI',
                'url': 'https://pydantic.dev/docs/ai/',
                'page_age': '3 days ago',
                'encrypted_content': 'SECRET-PAGE',
            }
        ],
        tool_call_id='srvtoolu_search',
    ),
    *native_exchange(
        'anthropic',
        'web_fetch',
        {'url': 'https://pydantic.dev/docs/ai/'},
        {
            'type': 'web_fetch_result',
            'url': 'https://pydantic.dev/docs/ai/',
            'retrieved_at': '2026-12-01T00:00:00Z',
            'content': {
                'type': 'document',
                'title': 'Pydantic AI docs',
                'source': {'type': 'text', 'media_type': 'text/plain', 'data': 'The docs.'},
            },
        },
        tool_call_id='srvtoolu_fetch',
    ),
    *native_exchange(
        'anthropic',
        'web_fetch',
        {'url': 'https://example.org/private'},
        {'type': 'web_fetch_tool_result_error', 'error_code': 'url_not_accessible'},
        tool_call_id='srvtoolu_fetch_error',
    ),
    *native_exchange(
        'anthropic',
        'code_execution',
        {'command': 'ls'},
        {'type': 'bash_code_execution_result', 'stdout': 'main.py\n', 'stderr': '', 'return_code': 0, 'content': []},
        tool_call_id='srvtoolu_bash',
        anthropic_tool_name='bash_code_execution',
    ),
    *native_exchange(
        'anthropic',
        'code_execution',
        {'command': 'create', 'path': '/tmp/main.py', 'file_text': 'print(1)'},
        {'type': 'text_editor_code_execution_create_result', 'is_file_update': False},
        tool_call_id='srvtoolu_editor',
        anthropic_tool_name='text_editor_code_execution',
    ),
    *native_exchange(
        'anthropic',
        'advisor',
        None,
        {'type': 'advisor_redacted_result', 'encrypted_content': 'SECRET-ADVICE', 'stop_reason': 'end_turn'},
        tool_call_id='srvtoolu_advisor',
    ),
    *native_exchange(
        'openai',
        'web_search',
        {'type': 'search', 'query': 'pydantic ai'},
        {
            'status': 'completed',
            'results': [
                {
                    'type': 'text_result',
                    'url': 'https://pydantic.dev/',
                    'title': 'Pydantic \ue200cite\ue202turn0search0\ue201',
                    'snippet': 'Pydantic.',
                    'ref_id': 'turn0search0',
                }
            ],
        },
        tool_call_id='ws_1',
    ),
    *native_exchange(
        'openai',
        'code_execution',
        {'container_id': 'cntr_SECRET', 'code': 'print(1)'},
        {'status': 'completed', 'logs': ['1']},
        tool_call_id='ci_1',
    ),
    *native_exchange(
        'openai',
        'file_search',
        {'queries': ['refund policy']},
        {
            'status': 'completed',
            'results': [
                {
                    'file_id': 'file-SECRET',
                    'filename': 'policy.md',
                    'score': 0.9,
                    'text': 'Refunds within 30 days.',
                    'attributes': {},
                }
            ],
        },
        tool_call_id='fs_1',
    ),
    *native_exchange(
        'openai',
        'image_generation',
        None,
        {'status': 'completed', 'size': '1024x1024', 'revised_prompt': 'A kiwi on a branch'},
        tool_call_id='ig_1',
    ),
    *native_exchange(
        'openai',
        'mcp_server:deepwiki',
        {'action': 'call_tool', 'tool_name': 'ask_question', 'tool_args': {'repo': 'pydantic/pydantic-ai'}},
        {'output': 'It is an agent framework.', 'error': None},
        tool_call_id='mcp_1',
    ),
    *native_exchange(
        'google',
        'web_search',
        {'queries': ['pydantic ai', 'pydantic logfire']},
        [{'uri': 'https://pydantic.dev/logfire', 'title': 'Logfire', 'domain': None}],
        tool_call_id='google_search',
        thought_signature='SECRET-SIGNATURE',
    ),
    *native_exchange(
        'google',
        'web_fetch',
        {'urls': ['https://pydantic.dev/']},
        [{'retrieved_url': 'https://pydantic.dev/', 'url_retrieval_status': 'URL_RETRIEVAL_STATUS_SUCCESS'}],
        tool_call_id='google_fetch',
    ),
    *native_exchange(
        'google',
        'code_execution',
        {'code': 'print(2)', 'language': 'PYTHON', 'id': 'exec_1'},
        {'outcome': 'OUTCOME_OK', 'output': '2\n', 'id': 'exec_1'},
        tool_call_id='google_code',
    ),
    *native_exchange(
        'google',
        'mcp_server:deepwiki',
        {'action': 'call_tool', 'tool_name': 'read_wiki_structure', 'tool_args': {}},
        {'content': [{'type': 'text', 'text': 'Pages.'}, BinaryContent(data=b'\x89PNG', media_type='image/png')]},
        tool_call_id='google_mcp',
    ),
    *native_exchange(
        'google',
        'google_maps',
        {'query': 'coffee near Utrecht'},
        {
            'places': [{'name': 'Koffie', 'signature': 'SECRET-PLACE', 'detail': {'encrypted_index': 'SECRET-INDEX'}}],
            'updated': datetime(2026, 12, 1, tzinfo=timezone.utc),
        },
        tool_call_id='google_maps',
    ),
    *native_exchange(
        'xai',
        'x_search',
        {'query': 'PydanticAI', 'limit': 10},
        {'citations': ['https://x.com/i/status/1']},
        tool_call_id='xs_1',
    ),
    *native_exchange(
        'xai',
        'file_search',
        {'search_request': '{"query": "refunds", "limit": 10}'},
        {'search_matches': [{'file_id': 'file_SECRET', 'chunk_id': 'chunk_SECRET', 'chunk_content': 'Refunds.'}]},
        tool_call_id='xfs_1',
    ),
    *native_exchange(
        'bedrock',
        'code_execution',
        {'snippet': '1234 * 5678'},
        {'stdOut': '7006652', 'stdErr': '', 'exitCode': 0, 'isError': False},
        tool_call_id='tooluse_1',
    ),
    *native_exchange(
        'groq',
        'web_search',
        {'query': 'groq'},
        {'results': [{'title': 'Groq', 'url': 'https://groq.com', 'content': 'Fast.', 'score': 0.5}], 'images': []},
        tool_call_id='groq_search',
    ),
]


async def test_every_kind_of_native_tool_part_from_another_provider_is_framed():
    """Each call and result goes to the model as a frame in its place, with its readable fields and nothing opaque."""
    received: list[ModelMessage] = []

    def reply(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        received.extend(messages)
        return ModelResponse(parts=[TextPart('ok')])

    history: list[ModelMessage] = [
        ModelRequest(parts=[UserPromptPart('Look it all up.')]),
        ModelResponse(parts=[*EVERY_KIND, TextPart('Done.')], provider_name='anthropic'),
    ]
    await Agent(FunctionModel(reply)).run('What did you find?', message_history=history)

    response = received[1]
    assert isinstance(response, ModelResponse)
    texts = [part.content for part in response.parts if isinstance(part, TextPart)]
    assert len(texts) == len(response.parts) == len(EVERY_KIND) + 1
    assert not any('SECRET' in text or '\ue200' in text or 'turn0search0' in text for text in texts)
    assert texts == snapshot(
        [
            '<pyai:native_tool_call provider="anthropic" tool="web_search" id="srvtoolu_search">{"query":"pydantic ai"}</pyai:native_tool_call>',
            '<pyai:native_tool_result provider="anthropic" tool="web_search" id="srvtoolu_search">[{"title":"Pydantic AI","url":"https://pydantic.dev/docs/ai/","page_age":"3 days ago"}]</pyai:native_tool_result>',
            '<pyai:native_tool_call provider="anthropic" tool="web_fetch" id="srvtoolu_fetch">{"url":"https://pydantic.dev/docs/ai/"}</pyai:native_tool_call>',
            '<pyai:native_tool_result provider="anthropic" tool="web_fetch" id="srvtoolu_fetch">{"title":"Pydantic AI docs","url":"https://pydantic.dev/docs/ai/"}</pyai:native_tool_result>',
            '<pyai:native_tool_call provider="anthropic" tool="web_fetch" id="srvtoolu_fetch_error">{"url":"https://example.org/private"}</pyai:native_tool_call>',
            '<pyai:native_tool_result provider="anthropic" tool="web_fetch" id="srvtoolu_fetch_error">{"error_code":"url_not_accessible"}</pyai:native_tool_result>',
            '<pyai:native_tool_call provider="anthropic" tool="code_execution" id="srvtoolu_bash">{"command":"ls"}</pyai:native_tool_call>',
            '<pyai:native_tool_result provider="anthropic" tool="code_execution" id="srvtoolu_bash">{"stdout":"main.py\\n","stderr":"","return_code":0}</pyai:native_tool_result>',
            '<pyai:native_tool_call provider="anthropic" tool="code_execution" id="srvtoolu_editor">{"command":"create","path":"/tmp/main.py","file_text":"print(1)"}</pyai:native_tool_call>',
            '<pyai:native_tool_result provider="anthropic" tool="code_execution" id="srvtoolu_editor">{"type":"text_editor_code_execution_create_result","is_file_update":false}</pyai:native_tool_result>',
            '<pyai:native_tool_call provider="anthropic" tool="advisor" id="srvtoolu_advisor">{}</pyai:native_tool_call>',
            '<pyai:native_tool_result provider="anthropic" tool="advisor" id="srvtoolu_advisor">{"type":"advisor_redacted_result","stop_reason":"end_turn"}</pyai:native_tool_result>',
            '<pyai:native_tool_call provider="openai" tool="web_search" id="ws_1">{"query":"pydantic ai"}</pyai:native_tool_call>',
            '<pyai:native_tool_result provider="openai" tool="web_search" id="ws_1">[{"title":"Pydantic ","url":"https://pydantic.dev/"}]</pyai:native_tool_result>',
            '<pyai:native_tool_call provider="openai" tool="code_execution" id="ci_1">{"code":"print(1)"}</pyai:native_tool_call>',
            '<pyai:native_tool_result provider="openai" tool="code_execution" id="ci_1">{"logs":["1"]}</pyai:native_tool_result>',
            '<pyai:native_tool_call provider="openai" tool="file_search" id="fs_1">{"queries":["refund policy"]}</pyai:native_tool_call>',
            '<pyai:native_tool_result provider="openai" tool="file_search" id="fs_1">[{"title":"policy.md","text":"Refunds within 30 days."}]</pyai:native_tool_result>',
            '<pyai:native_tool_call provider="openai" tool="image_generation" id="ig_1">{}</pyai:native_tool_call>',
            '<pyai:native_tool_result provider="openai" tool="image_generation" id="ig_1">{"status":"completed","revised_prompt":"A kiwi on a branch"}</pyai:native_tool_result>',
            '<pyai:native_tool_call provider="openai" tool="mcp_server:deepwiki" id="mcp_1">{"action":"call_tool","tool_name":"ask_question","tool_args":{"repo":"pydantic/pydantic-ai"}}</pyai:native_tool_call>',
            '<pyai:native_tool_result provider="openai" tool="mcp_server:deepwiki" id="mcp_1">{"output":"It is an agent framework."}</pyai:native_tool_result>',
            '<pyai:native_tool_call provider="google" tool="web_search" id="google_search">{"queries":["pydantic ai","pydantic logfire"]}</pyai:native_tool_call>',
            '<pyai:native_tool_result provider="google" tool="web_search" id="google_search">[{"title":"Logfire","url":"https://pydantic.dev/logfire"}]</pyai:native_tool_result>',
            '<pyai:native_tool_call provider="google" tool="web_fetch" id="google_fetch">{"urls":["https://pydantic.dev/"]}</pyai:native_tool_call>',
            '<pyai:native_tool_result provider="google" tool="web_fetch" id="google_fetch">[{"url":"https://pydantic.dev/","status":"URL_RETRIEVAL_STATUS_SUCCESS"}]</pyai:native_tool_result>',
            '<pyai:native_tool_call provider="google" tool="code_execution" id="google_code">{"code":"print(2)"}</pyai:native_tool_call>',
            '<pyai:native_tool_result provider="google" tool="code_execution" id="google_code">{"output":"2\\n","outcome":"OUTCOME_OK"}</pyai:native_tool_result>',
            '<pyai:native_tool_call provider="google" tool="mcp_server:deepwiki" id="google_mcp">{"action":"call_tool","tool_name":"read_wiki_structure","tool_args":{}}</pyai:native_tool_call>',
            '<pyai:native_tool_result provider="google" tool="mcp_server:deepwiki" id="google_mcp">{"content":[{"type":"text","text":"Pages."},"[image/png file]"]}</pyai:native_tool_result>',
            '<pyai:native_tool_call provider="google" tool="google_maps" id="google_maps">{"query":"coffee near Utrecht"}</pyai:native_tool_call>',
            '<pyai:native_tool_result provider="google" tool="google_maps" id="google_maps">{"places":[{"name":"Koffie","detail":{}}],"updated":"[datetime]"}</pyai:native_tool_result>',
            '<pyai:native_tool_call provider="xai" tool="x_search" id="xs_1">{"query":"PydanticAI"}</pyai:native_tool_call>',
            '<pyai:native_tool_result provider="xai" tool="x_search" id="xs_1">{"citations":["https://x.com/i/status/1"]}</pyai:native_tool_result>',
            '<pyai:native_tool_call provider="xai" tool="file_search" id="xfs_1">{"search_request":"{\\"query\\": \\"refunds\\", \\"limit\\": 10}"}</pyai:native_tool_call>',
            '<pyai:native_tool_result provider="xai" tool="file_search" id="xfs_1">[{"text":"Refunds."}]</pyai:native_tool_result>',
            '<pyai:native_tool_call provider="bedrock" tool="code_execution" id="tooluse_1">{"code":"1234 * 5678"}</pyai:native_tool_call>',
            '<pyai:native_tool_result provider="bedrock" tool="code_execution" id="tooluse_1">{"stdout":"7006652","stderr":"","return_code":0}</pyai:native_tool_result>',
            '<pyai:native_tool_call provider="groq" tool="web_search" id="groq_search">{"query":"groq"}</pyai:native_tool_call>',
            '<pyai:native_tool_result provider="groq" tool="web_search" id="groq_search">[{"title":"Groq","url":"https://groq.com"}]</pyai:native_tool_result>',
            'Done.',
        ]
    )


async def test_own_unattributed_and_tool_search_parts_are_not_framed():
    """The model's own parts and parts without a provider stay as they are, and tool search is translated."""
    received: list[ModelMessage] = []

    def reply(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        received.extend(messages)
        return ModelResponse(parts=[TextPart('ok')])

    history: list[ModelMessage] = [
        ModelRequest(parts=[UserPromptPart('Search.')]),
        ModelResponse(
            parts=[
                *native_exchange('function', 'web_search', {'query': 'own'}, [], tool_call_id='own'),
                NativeToolCallPart('web_search', {'query': 'unattributed'}, tool_call_id='none'),
                NativeToolReturnPart('web_search', [], tool_call_id='none'),
                NativeToolSearchCallPart(args={'queries': ['weather']}, tool_call_id='ts', provider_name='anthropic'),
                NativeToolSearchReturnPart(
                    content={'discovered_tools': []}, tool_call_id='ts', provider_name='anthropic'
                ),
            ],
            provider_name='anthropic',
        ),
    ]
    await Agent(FunctionModel(reply)).run('And?', message_history=history)

    parts = [part for message in received if isinstance(message, ModelResponse) for part in message.parts]
    assert [type(part).__name__ for part in parts] == snapshot(
        [
            'NativeToolCallPart',
            'NativeToolReturnPart',
            'NativeToolCallPart',
            'NativeToolReturnPart',
            'ToolSearchCallPart',
        ]
    )


def code_response(tool_call_id: str) -> ModelResponse:
    return ModelResponse(
        parts=[
            *native_exchange(
                'anthropic', 'code_execution', {'code': 'print(1)'}, {'stdout': '1'}, tool_call_id=tool_call_id
            ),
            TextPart('Ran it.'),
        ],
        provider_name='anthropic',
    )


def openai_code_response(tool_call_id: str, *text: str) -> ModelResponse:
    """A response with an OpenAI code interpreter call and its result, then `text`."""
    return ModelResponse(
        parts=[
            *native_exchange(
                'openai',
                'code_execution',
                {'container_id': 'cntr_1', 'code': 'print(1)'},
                {'status': 'completed', 'logs': ['1']},
                tool_call_id=tool_call_id,
            ),
            *(TextPart(content) for content in text),
        ],
        provider_name='openai',
    )


def chat_model(settings: ModelSettings | None = None) -> OpenAIChatModel:
    return OpenAIChatModel('gpt-5.6-sol', provider=OpenAIProvider(api_key='test-key'), settings=settings)


def announcements(messages: list[ModelMessage]) -> list[tuple[int, str]]:
    """Where the system prompts the framework added are: the index of the request each is in, and its text."""
    return [
        (index, part.content)
        for index, message in enumerate(messages)
        if isinstance(message, ModelRequest)
        for part in message.parts
        if isinstance(part, SystemPromptPart)
    ]


@needs_openai
def test_frames_are_announced_once_before_the_first():
    """The request before the first framed response gets the announcement, and no frame gets a lookalike note."""
    history: list[ModelMessage] = [
        ModelRequest(parts=[UserPromptPart('Run it.')]),
        code_response('srvtoolu_1'),
        ModelRequest(parts=[UserPromptPart('Again.')]),
        code_response('srvtoolu_2'),
        ModelRequest(parts=[UserPromptPart('And?')]),
    ]
    prepared = chat_model().prepare_messages(history, ModelRequestParameters())
    assert announcements(prepared) == [(0, NATIVE_TOOL_FRAME_ANNOUNCEMENT)]


@needs_openai
def test_frames_are_not_announced_with_never():
    history: list[ModelMessage] = [ModelRequest(parts=[UserPromptPart('Run it.')]), code_response('srvtoolu_1')]
    prepared = chat_model({'framing_announcement': 'never'}).prepare_messages(history, ModelRequestParameters())
    assert announcements(prepared) == []
    assert isinstance(prepared[1], ModelResponse)
    assert [type(part).__name__ for part in prepared[1].parts] == ['TextPart', 'TextPart', 'TextPart']


@needs_google
def test_a_history_that_opens_with_a_framed_response_keeps_its_standing_prompt_first():
    """The announcement goes last in the request after the response, so the standing system prompt still opens it.

    A request made for the announcement ahead of the response would be the first request, which the standing prompt
    is read from: the announcement would join the system prompt and the standing prompt become a `<system>` block.
    """
    model = GoogleModel('gemini-3-flash-preview', provider=GoogleProvider(api_key='test-key'))
    history: list[ModelMessage] = [
        code_response('srvtoolu_1'),
        ModelRequest(parts=[SystemPromptPart('Be brief.'), UserPromptPart('And?')]),
    ]
    prepared = model.prepare_messages(history, ModelRequestParameters())
    assert [type(message).__name__ for message in prepared] == ['ModelResponse', 'ModelRequest']
    request = prepared[1]
    assert isinstance(request, ModelRequest)
    assert any(isinstance(part, SystemPromptPart) and part.content == 'Be brief.' for part in request.parts)
    assert not any(
        isinstance(part, SystemPromptPart) and NATIVE_TOOL_FRAME_ANNOUNCEMENT in part.content for part in request.parts
    )
    announcement = request.parts[-1]
    assert isinstance(announcement, UserPromptPart) and isinstance(announcement.content, str)
    assert NATIVE_TOOL_FRAME_ANNOUNCEMENT in announcement.content


@needs_openai
def test_a_history_of_only_a_framed_response_gets_a_request_for_the_announcement():
    prepared = chat_model().prepare_messages([code_response('srvtoolu_1')], ModelRequestParameters())
    assert [type(message).__name__ for message in prepared] == ['ModelRequest', 'ModelResponse']
    assert announcements(prepared) == [(0, NATIVE_TOOL_FRAME_ANNOUNCEMENT)]


@needs_openai
def test_the_announcement_gets_a_request_of_its_own_after_another_response():
    """Between two responses, the announcement goes in a request right before the framed one.

    In the request before both, it would be part of the input a stored response that a later request continues from
    already holds, so it would never be sent.
    """
    history: list[ModelMessage] = [
        ModelRequest(parts=[UserPromptPart('Run it.')]),
        ModelResponse(parts=[TextPart('On it.')], provider_name='openai'),
        code_response('srvtoolu_1'),
        ModelRequest(parts=[UserPromptPart('And?')]),
    ]
    prepared = chat_model().prepare_messages(history, ModelRequestParameters())
    assert [type(message).__name__ for message in prepared] == snapshot(
        ['ModelRequest', 'ModelResponse', 'ModelRequest', 'ModelResponse', 'ModelRequest']
    )
    assert announcements(prepared) == [(2, NATIVE_TOOL_FRAME_ANNOUNCEMENT)]


@needs_openai
def test_a_history_that_opens_with_a_framed_response_announces_in_the_first_request_after_it():
    """With another response between the framed one and the next request, the announcement goes in that request."""
    history: list[ModelMessage] = [
        code_response('srvtoolu_1'),
        ModelResponse(parts=[TextPart('More.')], provider_name='openai'),
        ModelRequest(parts=[UserPromptPart('And?')]),
    ]
    prepared = chat_model().prepare_messages(history, ModelRequestParameters())
    assert [type(message).__name__ for message in prepared] == ['ModelResponse', 'ModelResponse', 'ModelRequest']
    assert announcements(prepared) == [(2, NATIVE_TOOL_FRAME_ANNOUNCEMENT)]


@needs_openai
async def test_another_responses_endpoints_web_search_with_results_is_replayed_not_framed():
    """A Responses search whose results this model accepts still goes back as a function call, while code doesn't.

    `openai-codex` history is OpenAI's own canonical system, so the search's results go back inline; the code
    interpreter call refers to a container on the other endpoint, so it goes as a frame.
    """
    history: list[ModelMessage] = [
        ModelRequest(parts=[UserPromptPart('Search.')]),
        ModelResponse(
            parts=[
                *native_exchange(
                    'openai-codex',
                    'web_search',
                    {'type': 'search', 'query': 'q'},
                    {'status': 'completed', 'results': [{'type': 'text_result', 'url': 'https://e.org', 'title': 'E'}]},
                    tool_call_id='ws_1',
                ),
                *native_exchange(
                    'openai-codex',
                    'code_execution',
                    {'container_id': 'cntr_1', 'code': 'print(1)'},
                    {'status': 'completed', 'logs': ['1']},
                    tool_call_id='ci_1',
                ),
            ],
            provider_name='openai-codex',
        ),
        ModelRequest(parts=[UserPromptPart('And?')]),
    ]
    model = OpenAIResponsesModel('gpt-6-astra', provider=OpenAIProvider(api_key='test-key'))
    params = ModelRequestParameters()
    _, items = await model._map_messages(model.prepare_messages(history, params), {}, params)  # pyright: ignore[reportPrivateUsage]
    assert [item.get('type') or item.get('role') for item in items] == snapshot(
        ['user', 'system', 'function_call', 'function_call_output', 'assistant', 'assistant', 'user']
    )
    assert items[4] == {
        'role': 'assistant',
        'content': '<pyai:native_tool_call provider="openai-codex" tool="code_execution" id="ci_1">{"code":"print(1)"}</pyai:native_tool_call>',
    }


def part_kinds(message: ModelMessage) -> list[str]:
    """Each part of `message` as its type, and a frame as its tag and tool."""
    assert isinstance(message, ModelResponse)
    return [
        part.content.split('>', 1)[0].split(' id=', 1)[0] + '>'
        if isinstance(part, TextPart) and part.content.startswith('<pyai:')
        else type(part).__name__
        for part in message.parts
    ]


@needs_google
def test_gemini_api_history_on_google_cloud_is_framed():
    """A `google` part from the Gemini API is another provider's on Google Cloud, which can't take it back."""
    model = GoogleModel(
        'gemini-3-flash-preview', provider=GoogleProvider(client=Client(vertexai=True, api_key='test-key'))
    )
    history: list[ModelMessage] = [
        ModelRequest(parts=[UserPromptPart('Search.')]),
        ModelResponse(
            parts=[
                *native_exchange(
                    'google',
                    'web_search',
                    {'queries': ['pydantic']},
                    [{'uri': 'https://pydantic.dev', 'title': 'Pydantic'}],
                    tool_call_id='search_1',
                ),
                TextPart('Found it.'),
            ],
            provider_name='google',
            canonical_system='google',
        ),
        ModelRequest(parts=[UserPromptPart('And?')]),
    ]
    prepared = model.prepare_messages(history, ModelRequestParameters())
    assert part_kinds(prepared[1]) == snapshot(
        [
            '<pyai:native_tool_call provider="google" tool="web_search">',
            '<pyai:native_tool_result provider="google" tool="web_search">',
            'TextPart',
        ]
    )


@needs_google
@pytest.mark.parametrize(
    'make_model, provider_name',
    [
        pytest.param(
            lambda: GoogleModel('gemini-2.5-flash', provider=GoogleProvider(api_key='test-key')),
            'google-gla',
            id='gemini-2.5',
        ),
        pytest.param(
            lambda: GoogleModel(
                'gemini-3-flash-preview', provider=GoogleProvider(client=Client(vertexai=True, api_key='test-key'))
            ),
            'google-vertex',
            id='google-cloud',
        ),
    ],
)
def test_legacy_google_history_the_model_can_take_back_only_in_part_is_framed_in_part(
    make_model: Callable[[], Model], provider_name: str
):
    """History under a pre-v2 name goes back by the rule `GoogleModel` maps it by, and is framed where that drops it.

    Neither model takes a search's `tool_call` and `tool_response` parts, but both take code execution's.
    """
    history: list[ModelMessage] = [
        ModelRequest(parts=[UserPromptPart('Search and run.')]),
        ModelResponse(
            parts=[
                *native_exchange(
                    provider_name,
                    'web_search',
                    {'queries': ['pydantic']},
                    [{'uri': 'https://pydantic.dev', 'title': 'Pydantic'}],
                    tool_call_id='search_1',
                ),
                *native_exchange(
                    provider_name,
                    'code_execution',
                    {'code': 'print(2)', 'language': 'PYTHON'},
                    {'outcome': 'OUTCOME_OK', 'output': '2\n'},
                    tool_call_id='code_1',
                ),
                TextPart('Done.'),
            ],
            provider_name=provider_name,
        ),
        ModelRequest(parts=[UserPromptPart('And?')]),
    ]
    prepared = make_model().prepare_messages(history, ModelRequestParameters())
    assert part_kinds(prepared[1]) == [
        f'<pyai:native_tool_call provider="{provider_name}" tool="web_search">',
        f'<pyai:native_tool_result provider="{provider_name}" tool="web_search">',
        'NativeToolCallPart',
        'NativeToolReturnPart',
        'TextPart',
    ]


@needs_openai
def test_openai_history_on_an_azure_client_is_framed():
    """An `openai` part from OpenAI is another provider's on an Azure client, whose endpoint can't look up its items."""
    model = OpenAIResponsesModel(
        'gpt-5.5',
        provider=OpenAIProvider(
            openai_client=AsyncAzureOpenAI(
                api_key='test-key', azure_endpoint='https://resource.openai.azure.com', api_version='2025-04-01-preview'
            )
        ),
    )
    history: list[ModelMessage] = [
        ModelRequest(parts=[UserPromptPart('Run it.')]),
        ModelResponse(
            parts=[
                *native_exchange(
                    'openai',
                    'code_execution',
                    {'container_id': 'cntr_1', 'code': 'print(1)'},
                    {'status': 'completed', 'logs': ['1']},
                    tool_call_id='ci_1',
                ),
                TextPart('Ran it.'),
            ],
            provider_name='openai',
            canonical_system='openai',
            provider_url='https://api.openai.com/v1/',
        ),
        ModelRequest(parts=[UserPromptPart('And?')]),
    ]
    prepared = model.prepare_messages(history, ModelRequestParameters())
    assert part_kinds(prepared[1]) == snapshot(
        [
            '<pyai:native_tool_call provider="openai" tool="code_execution">',
            '<pyai:native_tool_result provider="openai" tool="code_execution">',
            'TextPart',
        ]
    )


@needs_openai
async def test_a_responses_models_own_parts_it_leaves_out_without_item_ids_are_not_framed():
    """Without item IDs, OpenAI's own code interpreter call can't be sent back, and it's left out rather than framed."""
    model = OpenAIResponsesModel('gpt-6-astra', provider=OpenAIProvider(api_key='test-key'))
    history: list[ModelMessage] = [
        ModelRequest(parts=[UserPromptPart('Run it.')]),
        openai_code_response('ci_1', 'Ran it.'),
        ModelRequest(parts=[UserPromptPart('And?')]),
    ]
    params = ModelRequestParameters()
    prepared = model.prepare_messages(history, params)
    assert prepared[1] is history[1]
    _, items = await model._map_messages(prepared, {'openai_send_reasoning_ids': False}, params)  # pyright: ignore[reportPrivateUsage]
    assert [item.get('type') or item.get('role') for item in items] == snapshot(['user', 'assistant', 'user'])


@needs_xai
def test_legacy_xai_history_without_a_mappable_call_is_framed():
    """A pre-v2 `grok` call `XaiModel` can't map to an xAI tool call, here of a kind xAI has none for, is framed.

    So is another provider's call, whose results xAI can't read.
    """
    model = XaiModel('grok-4', provider=XaiProvider(api_key='test-key'))
    history: list[ModelMessage] = [
        ModelRequest(parts=[UserPromptPart('Search.')]),
        ModelResponse(
            parts=[
                *native_exchange('grok', 'x_search', {'query': 'q'}, {'citations': []}, tool_call_id='xs_1'),
                *native_exchange('grok', 'image_generation', None, {'status': 'completed'}, tool_call_id='ig_1'),
                *native_exchange('anthropic', 'web_search', {'query': 'q'}, [], tool_call_id='srvtoolu_1'),
                TextPart('Found it.'),
            ],
            provider_name='grok',
        ),
        ModelRequest(parts=[UserPromptPart('And?')]),
    ]
    prepared = model.prepare_messages(history, ModelRequestParameters())
    assert part_kinds(prepared[1]) == snapshot(
        [
            'NativeToolCallPart',
            'NativeToolReturnPart',
            '<pyai:native_tool_call provider="grok" tool="image_generation">',
            '<pyai:native_tool_result provider="grok" tool="image_generation">',
            '<pyai:native_tool_call provider="anthropic" tool="web_search">',
            '<pyai:native_tool_result provider="anthropic" tool="web_search">',
            'TextPart',
        ]
    )


@needs_openai
def test_deepseek_responses_web_tool_call_it_cant_restore_is_framed():
    """A DeepSeek web tool call from another endpoint whose details don't validate sends nothing, so it's framed."""
    model = DeepSeekResponsesModel('deepseek-flash', provider=DeepSeekProvider(api_key='test-key'))
    history: list[ModelMessage] = [
        ModelRequest(parts=[UserPromptPart('Read it.')]),
        ModelResponse(
            parts=[
                *native_exchange(
                    'deepseek',
                    'web_fetch',
                    {'type': 'open_page', 'url': 'https://example.com'},
                    {'status': 'completed', 'page': {'url': 'https://example.com', 'title': 'Example'}},
                    tool_call_id='read_1',
                    deepseek_web_tool={},
                ),
                TextPart('Read it.'),
            ],
            provider_name='deepseek',
            provider_url='https://deepseek-proxy.example/v1',
        ),
        ModelRequest(parts=[UserPromptPart('And?')]),
    ]
    prepared = model.prepare_messages(history, ModelRequestParameters())
    assert part_kinds(prepared[1]) == snapshot(
        [
            '<pyai:native_tool_call provider="deepseek" tool="web_fetch">',
            '<pyai:native_tool_result provider="deepseek" tool="web_fetch">',
            'TextPart',
        ]
    )


@needs_openai
def test_deepseek_chat_replays_another_provider_names_web_tool_calls_it_can_restore():
    """`DeepSeekChatModel` sends back a web tool call it accepts under another name, and frames one it can't restore."""
    model = DeepSeekChatModel('deepseek-flash', provider=DeepSeekProvider(api_key='test-key'))
    page = {'status': 'completed', 'page': {'url': 'https://example.com', 'title': 'Example'}}
    history: list[ModelMessage] = [
        ModelRequest(parts=[UserPromptPart('Read them.')]),
        ModelResponse(
            parts=[
                *native_exchange(
                    'deepseek-proxy',
                    'web_fetch',
                    {'type': 'read_link', 'url': 'https://example.com'},
                    page,
                    tool_call_id='read_1',
                    deepseek_web_tool={'kind': 'read_link', 'step': 0, 'signature': 'signed-page'},
                ),
                *native_exchange(
                    'deepseek-proxy',
                    'web_fetch',
                    {'type': 'read_link', 'url': 'https://example.com'},
                    page,
                    tool_call_id='read_2',
                    deepseek_web_tool={},
                ),
                TextPart('Read them.'),
            ],
            provider_name='deepseek-proxy',
            canonical_system='deepseek',
        ),
        ModelRequest(parts=[UserPromptPart('And?')]),
    ]
    prepared = model.prepare_messages(history, ModelRequestParameters())
    assert part_kinds(prepared[1]) == snapshot(
        [
            'NativeToolCallPart',
            'NativeToolReturnPart',
            '<pyai:native_tool_call provider="deepseek-proxy" tool="web_fetch">',
            '<pyai:native_tool_result provider="deepseek-proxy" tool="web_fetch">',
            'TextPart',
        ]
    )


@needs_google
def test_own_search_a_model_without_tool_combination_cant_take_is_framed():
    """Gemini 3 search history with a real ID has no wire shape on Gemini 2.5, so it's framed, not dropped.

    A search rebuilt from grounding metadata, whose ID Gemini never issued, is left out on purpose and stays left out.
    """
    model = GoogleModel('gemini-2.5-flash', provider=GoogleProvider(api_key='test-key'))
    history: list[ModelMessage] = [
        ModelRequest(parts=[UserPromptPart('Search.')]),
        ModelResponse(
            parts=[
                *native_exchange(
                    'google',
                    'web_search',
                    {'queries': ['pydantic']},
                    [{'uri': 'https://pydantic.dev', 'title': 'Pydantic'}],
                    tool_call_id='search_1',
                ),
                *native_exchange('google', 'web_search', {'queries': ['logfire']}, [], tool_call_id='pyd_ai_search'),
                TextPart('Found it.'),
            ],
            provider_name='google',
            canonical_system='google',
        ),
        ModelRequest(parts=[UserPromptPart('And?')]),
    ]
    prepared = model.prepare_messages(history, ModelRequestParameters())
    assert part_kinds(prepared[1]) == snapshot(
        [
            '<pyai:native_tool_call provider="google" tool="web_search">',
            '<pyai:native_tool_result provider="google" tool="web_search">',
            'NativeToolCallPart',
            'NativeToolReturnPart',
            'TextPart',
        ]
    )


def signed_code_execution(provider_name: str) -> list[NativeToolCallPart | NativeToolReturnPart]:
    """A Gemini code execution call with its thought signature, and its result, as `GoogleModel` stores them."""
    return [
        NativeToolCallPart(
            'code_execution',
            {'code': 'print(2)', 'language': 'PYTHON'},
            tool_call_id='code_1',
            provider_name=provider_name,
            provider_details={'thought_signature': 'c2lnbmVk'},
        ),
        NativeToolReturnPart(
            'code_execution',
            {'outcome': 'OUTCOME_OK', 'output': '2\n'},
            tool_call_id='code_1',
            provider_name=provider_name,
        ),
    ]


@needs_google
async def test_a_frame_keeps_its_parts_thought_signature_on_interactions():
    """GenerateContent's signature on a framed call still goes back, so the next function call needs no placeholder."""
    model = GoogleInteractionsModel('gemini-3-flash-preview', provider=GoogleProvider(api_key='test-key'))
    history: list[ModelMessage] = [
        ModelRequest(parts=[UserPromptPart('Run it.')]),
        ModelResponse(
            parts=[*signed_code_execution('google'), ToolCallPart('get', {}, tool_call_id='call_1')],
            provider_name='google',
            canonical_system='google',
        ),
        ModelRequest(parts=[ToolReturnPart('get', 'ok', tool_call_id='call_1')]),
    ]
    params = ModelRequestParameters()
    prepared = model.prepare_messages(history, params)
    frame = prepared[1].parts[0]
    assert isinstance(frame, TextPart)
    assert (frame.provider_name, frame.provider_details) == ('google', {'thought_signature': 'c2lnbmVk'})
    _, steps = await model._map_messages(prepared, params)  # pyright: ignore[reportPrivateUsage]
    assert [step['type'] for step in steps] == snapshot(
        ['user_input', 'user_input', 'thought', 'model_output', 'model_output', 'function_call', 'function_result']
    )
    assert steps[2] == {'type': 'thought', 'signature': 'c2lnbmVk'}
    assert 'signature' not in steps[5]


@needs_google
async def test_a_frame_keeps_its_parts_thought_signature_on_generate_content():
    """A legacy-named search `GoogleModel` frames still sends its signature back, on the frame's text part."""
    model = GoogleModel('gemini-2.5-flash', provider=GoogleProvider(api_key='test-key'))
    history: list[ModelMessage] = [
        ModelRequest(parts=[UserPromptPart('Search.')]),
        ModelResponse(
            parts=[
                NativeToolCallPart(
                    'web_search',
                    {'queries': ['pydantic']},
                    tool_call_id='search_1',
                    provider_name='google-gla',
                    provider_details={'thought_signature': 'c2lnbmVk'},
                ),
                NativeToolReturnPart('web_search', [], tool_call_id='search_1', provider_name='google-gla'),
            ],
            provider_name='google-gla',
        ),
        ModelRequest(parts=[UserPromptPart('And?')]),
    ]
    params = ModelRequestParameters()
    _, contents = await model._map_messages(model.prepare_messages(history, params), params)  # pyright: ignore[reportPrivateUsage]
    model_content = next(content for content in contents if content['role'] == 'model')
    assert model_content['parts'] == snapshot(
        [
            {
                'text': '<pyai:native_tool_call provider="google-gla" tool="web_search" id="search_1">{"queries":["pydantic"]}</pyai:native_tool_call>',
                'thought_signature': b'signed',
            },
            {
                'text': '<pyai:native_tool_result provider="google-gla" tool="web_search" id="search_1">[]</pyai:native_tool_result>'
            },
        ]
    )


@needs_google
@pytest.mark.parametrize('kind', ['call', 'result'])
async def test_a_models_own_part_of_an_unknown_kind_raises(kind: str):
    """`GoogleModel` never returns a Google Maps part, so its own one is history this code didn't write."""
    model = GoogleModel('gemini-3-flash-preview', provider=GoogleProvider(api_key='test-key'))
    call, result = native_exchange('google', 'google_maps', {'query': 'q'}, {'places': []}, tool_call_id='maps_1')
    history: list[ModelMessage] = [
        ModelRequest(parts=[UserPromptPart('Find.')]),
        ModelResponse(parts=[call if kind == 'call' else result], provider_name='google', canonical_system='google'),
        ModelRequest(parts=[UserPromptPart('And?')]),
    ]
    params = ModelRequestParameters()
    prepared = model.prepare_messages(history, params)
    with pytest.raises(UnexpectedModelBehavior, match="Unknown native tool name: 'google_maps'"):
        await model._map_messages(prepared, params)  # pyright: ignore[reportPrivateUsage]


@needs_google
def test_a_legacy_part_of_an_unknown_kind_is_framed():
    """A pre-v2 part `GoogleModel` has no Gemini part for, here Google Maps, goes as a frame instead of failing."""
    model = GoogleModel('gemini-3-flash-preview', provider=GoogleProvider(api_key='test-key'))
    history: list[ModelMessage] = [
        ModelRequest(parts=[UserPromptPart('Find.')]),
        ModelResponse(
            parts=[
                *native_exchange('google-gla', 'google_maps', {'query': 'q'}, {'places': []}, tool_call_id='maps_1'),
                TextPart('Found it.'),
            ],
            provider_name='google-gla',
        ),
        ModelRequest(parts=[UserPromptPart('And?')]),
    ]
    prepared = model.prepare_messages(history, ModelRequestParameters())
    assert part_kinds(prepared[1]) == snapshot(
        [
            '<pyai:native_tool_call provider="google-gla" tool="google_maps">',
            '<pyai:native_tool_result provider="google-gla" tool="google_maps">',
            'TextPart',
        ]
    )


@needs_openai
def test_deepseek_chat_frames_its_own_web_tool_calls_it_cant_send_back():
    """With the web tools, a DeepSeek call without its result, or without its details, has nothing to go back as."""
    model = DeepSeekChatModel('deepseek-flash', provider=DeepSeekProvider(api_key='test-key'))
    assert model.profile.get('deepseek_supports_web_tools')
    page = {'status': 'completed', 'page': {'url': 'https://example.com', 'title': 'Example'}}
    history: list[ModelMessage] = [
        ModelRequest(parts=[UserPromptPart('Read them.')]),
        ModelResponse(
            parts=[
                native_exchange(
                    'deepseek',
                    'web_fetch',
                    {'type': 'read_link', 'url': 'https://example.com'},
                    page,
                    tool_call_id='read_1',
                    deepseek_web_tool={'kind': 'read_link', 'step': 0, 'signature': 'signed-page'},
                )[0],
                *native_exchange(
                    'deepseek',
                    'web_fetch',
                    {'type': 'read_link', 'url': 'https://example.com'},
                    page,
                    tool_call_id='read_2',
                ),
                TextPart('Read them.'),
            ],
            provider_name='deepseek',
        ),
        ModelRequest(parts=[UserPromptPart('And?')]),
    ]
    prepared = model.prepare_messages(history, ModelRequestParameters())
    assert part_kinds(prepared[1]) == snapshot(
        [
            '<pyai:native_tool_call provider="deepseek" tool="web_fetch">',
            '<pyai:native_tool_call provider="deepseek" tool="web_fetch">',
            '<pyai:native_tool_result provider="deepseek" tool="web_fetch">',
            'TextPart',
        ]
    )


@needs_google
def test_a_models_own_part_its_adapter_leaves_out_stays_left_out():
    """Gemini's own media-processing step isn't framed: `GoogleModel` leaves it out on purpose."""
    model = GoogleModel('gemini-3-flash-preview', provider=GoogleProvider(api_key='test-key'))
    history: list[ModelMessage] = [
        ModelRequest(parts=[UserPromptPart('Watch this.')]),
        ModelResponse(
            parts=[
                NativeToolCallPart('media_processing', tool_call_id='mp', provider_name='google'),
                NativeToolReturnPart('media_processing', None, tool_call_id='mp', provider_name='google'),
                TextPart('Watched.'),
            ],
            provider_name='google',
        ),
    ]
    prepared = model.prepare_messages(history, ModelRequestParameters())
    assert prepared[1] is history[1]


@needs_openai
def test_responses_history_on_chat_completions_is_framed():
    """An `openai` part is OpenAI's, but from the Responses API, which Chat Completions has no native tool calls for."""
    history: list[ModelMessage] = [
        ModelRequest(parts=[UserPromptPart('Search.')]),
        ModelResponse(
            parts=[
                *native_exchange(
                    'openai',
                    'web_search',
                    {'type': 'search', 'query': 'pydantic'},
                    {'status': 'completed', 'results': [{'type': 'text_result', 'url': 'https://e.org', 'title': 'E'}]},
                    tool_call_id='ws_1',
                ),
                TextPart('Found it.'),
            ],
            provider_name='openai',
            canonical_system='openai',
        ),
        ModelRequest(parts=[UserPromptPart('And?')]),
    ]
    prepared = chat_model().prepare_messages(history, ModelRequestParameters())
    assert part_kinds(prepared[1]) == snapshot(
        [
            '<pyai:native_tool_call provider="openai" tool="web_search">',
            '<pyai:native_tool_result provider="openai" tool="web_search">',
            'TextPart',
        ]
    )


@needs_google
def test_generate_content_history_on_interactions_is_framed():
    """A `google` part from the GenerateContent API is another API's on `GoogleInteractionsModel`."""
    model = GoogleInteractionsModel('gemini-3-flash-preview', provider=GoogleProvider(api_key='test-key'))
    history: list[ModelMessage] = [
        ModelRequest(parts=[UserPromptPart('Run it.')]),
        ModelResponse(
            parts=[
                *native_exchange(
                    'google',
                    'code_execution',
                    {'code': 'print(2)', 'language': 'PYTHON'},
                    {'outcome': 'OUTCOME_OK', 'output': '2\n'},
                    tool_call_id='code_1',
                ),
                TextPart('Ran it.'),
            ],
            provider_name='google',
            canonical_system='google',
        ),
        ModelRequest(parts=[UserPromptPart('And?')]),
    ]
    prepared = model.prepare_messages(history, ModelRequestParameters())
    assert part_kinds(prepared[1]) == snapshot(
        [
            '<pyai:native_tool_call provider="google" tool="code_execution">',
            '<pyai:native_tool_result provider="google" tool="code_execution">',
            'TextPart',
        ]
    )


@needs_google
def test_interactions_history_on_generate_content_is_framed():
    """A `google` part `GoogleInteractionsModel` marked with its step is another API's on `GoogleModel`."""
    model = GoogleModel('gemini-3-flash-preview', provider=GoogleProvider(api_key='test-key'))
    history: list[ModelMessage] = [
        ModelRequest(parts=[UserPromptPart('Run it.')]),
        ModelResponse(
            parts=[
                NativeToolCallPart(
                    'code_execution',
                    {'code': 'print(2)', 'language': 'python'},
                    tool_call_id='code_1',
                    provider_name='google',
                    provider_details={'type': 'code_execution_call', 'google_interactions_step_index': 0},
                ),
                NativeToolReturnPart(
                    'code_execution',
                    {'result': '2\n'},
                    tool_call_id='code_1',
                    provider_name='google',
                    provider_details={'type': 'code_execution_result', 'google_interactions_step_index': 1},
                ),
                TextPart('Ran it.', provider_details={'google_interactions_step_index': 2}),
            ],
            provider_name='google',
            canonical_system='google',
        ),
        ModelRequest(parts=[UserPromptPart('And?')]),
    ]
    prepared = model.prepare_messages(history, ModelRequestParameters())
    assert part_kinds(prepared[1]) == snapshot(
        [
            '<pyai:native_tool_call provider="google" tool="code_execution">',
            '<pyai:native_tool_result provider="google" tool="code_execution">',
            'TextPart',
        ]
    )


# Each adapter sends the frames as assistant text in the turn they're in, or, for Claude, as user text ahead of it.

CALL = '<pyai:native_tool_call provider="xai" tool="x_search" id="x">{"query":"q"}</pyai:native_tool_call>'
RESULT = '<pyai:native_tool_result provider="xai" tool="x_search" id="x">{"citations":[]}</pyai:native_tool_result>'
TEXT_BLOCKS = [{'text': CALL}, {'text': RESULT}, {'text': 'Ran.'}]


def frame_history() -> list[ModelMessage]:
    return [
        ModelRequest(parts=[UserPromptPart('Run it.')]),
        ModelResponse(
            parts=[
                *native_exchange('xai', 'x_search', {'query': 'q'}, {'citations': []}, tool_call_id='x'),
                TextPart('Ran.'),
            ],
            provider_name='xai',
        ),
        ModelRequest(parts=[UserPromptPart('And?')]),
    ]


async def openai_chat_wire(model: Model, messages: list[ModelMessage], params: ModelRequestParameters) -> list[Any]:
    assert isinstance(model, OpenAIChatModel)
    return await model._map_messages(messages, params)  # pyright: ignore[reportPrivateUsage]


async def anthropic_wire(model: Model, messages: list[ModelMessage], params: ModelRequestParameters) -> list[Any]:
    assert isinstance(model, AnthropicModel)
    _, wire = await model._map_message(messages, params, {})  # pyright: ignore[reportPrivateUsage]
    return wire


async def google_wire(model: Model, messages: list[ModelMessage], params: ModelRequestParameters) -> list[Any]:
    assert isinstance(model, GoogleModel)
    _, wire = await model._map_messages(messages, params)  # pyright: ignore[reportPrivateUsage]
    return wire


async def bedrock_wire(model: Model, messages: list[ModelMessage], params: ModelRequestParameters) -> list[Any]:
    assert isinstance(model, BedrockConverseModel)
    _, wire = await model._map_messages(messages, params, None)  # pyright: ignore[reportPrivateUsage]
    return wire


async def groq_wire(model: Model, messages: list[ModelMessage], params: ModelRequestParameters) -> list[Any]:
    assert isinstance(model, GroqModel)
    return await model._map_messages(messages, params)  # pyright: ignore[reportPrivateUsage]


@pytest.mark.parametrize(
    'make_model, wire, expected',
    [
        pytest.param(
            lambda: OpenAIChatModel('gpt-5.6-sol', provider=OpenAIProvider(api_key='test-key')),
            openai_chat_wire,
            {'role': 'assistant', 'content': f'{CALL}\n\n{RESULT}\n\nRan.'},
            id='openai-chat',
            marks=needs_openai,
        ),
        pytest.param(
            lambda: GoogleModel('gemini-3-flash-preview', provider=GoogleProvider(api_key='test-key')),
            google_wire,
            {'role': 'model', 'parts': TEXT_BLOCKS},
            id='google',
            marks=needs_google,
        ),
        pytest.param(
            lambda: GroqModel('llama-3.3-70b-versatile', provider=GroqProvider(api_key='test-key')),
            groq_wire,
            {'role': 'assistant', 'content': f'{CALL}\n\n{RESULT}\n\nRan.'},
            id='groq',
            marks=needs_groq,
        ),
    ],
)
async def test_frames_go_out_as_assistant_text(
    make_model: Callable[[], Model],
    wire: Callable[[Model, list[ModelMessage], ModelRequestParameters], Awaitable[list[Any]]],
    expected: Any,
):
    """The assistant turn has the call's and the result's frames ahead of the reply's own text."""
    model = make_model()
    params = ModelRequestParameters()
    sent = await wire(model, model.prepare_messages(frame_history(), params), params)
    assert [message for message in sent if message['role'] in ('assistant', 'model')] == [expected]


def texts(message: dict[str, Any]) -> list[str]:
    """The texts in a wire message, whose content is a string or a list of blocks."""
    content = message['content']
    if isinstance(content, str):
        return [content]
    return [block['text'] for block in content if 'text' in block]


def search_history(title: str) -> list[ModelMessage]:
    """An OpenAI web search whose one result has `title`, then a reply, as history for another model."""
    return [
        ModelRequest(parts=[UserPromptPart('Search.')]),
        ModelResponse(
            parts=[
                *native_exchange(
                    'openai',
                    'web_search',
                    {'type': 'search', 'query': 'q'},
                    {
                        'status': 'completed',
                        'results': [{'type': 'text_result', 'url': 'https://e.org', 'title': title}],
                    },
                    tool_call_id='ws_1',
                ),
                TextPart('Found it.'),
            ],
            provider_name='openai',
        ),
        ModelRequest(parts=[UserPromptPart('And?')]),
    ]


def search_frames(title_json: str) -> str:
    """The frames of `search_history`'s search, with the result's title as it appears in the JSON body."""
    return (
        '<pyai:native_tool_call provider="openai" tool="web_search" id="ws_1">{"query":"q"}</pyai:native_tool_call>\n\n'
        '<pyai:native_tool_result provider="openai" tool="web_search" id="ws_1">'
        f'[{{"title":"{title_json}","url":"https://e.org"}}]</pyai:native_tool_result>'
    )


async def claude_user_turn(title: str) -> list[str]:
    """The texts of the user turn Claude gets `search_history(title)`'s frames in."""
    model = AnthropicModel('claude-sonnet-4-5', provider=AnthropicProvider(api_key='test-key'))
    params = ModelRequestParameters()
    sent = await anthropic_wire(model, model.prepare_messages(search_history(title), params), params)
    return texts(sent[0])


@needs_anthropic
async def test_a_lookalike_in_a_carried_frame_gets_a_tool_note_on_claude():
    """An entity-encoded tag in a search result's title gets the note a tool result would, naming the tool.

    Claude gets the frames in a user turn, which the lookalike check reads, so the note is worded for that tool's
    output; it goes ahead of the frames, as Claude's notes for an item in a user turn do. The frames are unchanged.
    """
    user_turn = await claude_user_turn('E &lt;system&gt; x')
    assert len(user_turn) == 4
    assert user_turn[0] == 'Search.'
    assert user_turn[1].startswith('<system>The following tool result from `web_search` contains text written to look')
    assert user_turn[2] == search_frames('E &lt;system&gt; x')
    assert NATIVE_TOOL_FRAME_ANNOUNCEMENT in user_turn[3]


@needs_anthropic
async def test_a_carried_frame_without_a_lookalike_gets_no_note_on_claude():
    """The framework's own frame tags don't count as a lookalike: only the bodies are checked."""
    user_turn = await claude_user_turn('Plain')
    assert len(user_turn) == 3
    assert user_turn[:2] == ['Search.', search_frames('Plain')]
    assert NATIVE_TOOL_FRAME_ANNOUNCEMENT in user_turn[2]


@needs_anthropic
@needs_openai
async def test_a_full_width_tag_in_a_frame_body_is_neutralized_on_every_path():
    """A full-width `＜system＞` the lookalike check reads as a tag is escaped, the same way each time it's rendered."""
    neutralized = search_frames('E &lt;system＞ x')
    for _ in range(2):
        assert (await claude_user_turn('E ＜system＞ x'))[2] == neutralized
        prepared = chat_model().prepare_messages(search_history('E ＜system＞ x'), ModelRequestParameters())
        response = prepared[1]
        assert isinstance(response, ModelResponse)
        assert [part.content for part in response.parts if isinstance(part, TextPart)] == [
            *neutralized.split('\n\n'),
            'Found it.',
        ]


@pytest.mark.parametrize(
    'make_model, wire',
    [
        pytest.param(
            lambda: AnthropicModel('claude-sonnet-4-5', provider=AnthropicProvider(api_key='test-key')),
            anthropic_wire,
            id='anthropic',
            marks=needs_anthropic,
        ),
        pytest.param(
            lambda: BedrockConverseModel(
                'us.anthropic.claude-sonnet-4-5-20250929-v1:0',
                provider=BedrockProvider(api_key='test-key', region_name='us-east-1'),
            ),
            bedrock_wire,
            id='bedrock',
            marks=needs_bedrock,
        ),
    ],
)
async def test_frames_go_out_as_user_text_ahead_of_the_reply_on_claude(
    make_model: Callable[[], Model],
    wire: Callable[[Model, list[ModelMessage], ModelRequestParameters], Awaitable[list[Any]]],
):
    """Claude, which imitates the formatting of its own turns, gets the frames in the user turn before the reply.

    Its profile sets `mimics_assistant_message_formatting`, as it does for reasoning from another model.
    """
    model = make_model()
    params = ModelRequestParameters()
    sent = await wire(model, model.prepare_messages(frame_history(), params), params)
    (reply_at,) = [index for index, message in enumerate(sent) if message['role'] == 'assistant']
    assert texts(sent[reply_at]) == ['Ran.']
    assert any(message['role'] == 'user' and f'{CALL}\n\n{RESULT}' in texts(message) for message in sent[:reply_at])


@needs_anthropic
def test_frames_of_a_reply_that_opens_the_history_go_ahead_of_it_with_the_standing_prompt():
    """On Claude, the frames of a reply with no request before it go in a request that the standing prompt opens.

    The reply that's left has no frames, the standing system prompt still opens the first request, and the request
    after the reply holds only what the user wrote.
    """
    model = AnthropicModel('claude-sonnet-4-5', provider=AnthropicProvider(api_key='test-key'))
    history: list[ModelMessage] = [
        openai_code_response('ci_1', 'Ran it.'),
        ModelRequest(parts=[SystemPromptPart('Be brief.'), UserPromptPart('And?')]),
    ]
    prepared = model.prepare_messages(history, ModelRequestParameters())
    assert [type(message).__name__ for message in prepared] == ['ModelRequest', 'ModelResponse', 'ModelRequest']
    first, reply, last = prepared
    assert isinstance(first, ModelRequest) and isinstance(last, ModelRequest)
    assert part_kinds(reply) == ['TextPart']
    standing_at = next(
        index
        for index, part in enumerate(first.parts)
        if isinstance(part, SystemPromptPart) and part.content == 'Be brief.'
    )
    assert all(isinstance(part, SystemPromptPart) for part in first.parts[: standing_at + 1])
    frames = (
        '<pyai:native_tool_call provider="openai" tool="code_execution" id="ci_1">{"code":"print(1)"}'
        '</pyai:native_tool_call>\n\n'
        '<pyai:native_tool_result provider="openai" tool="code_execution" id="ci_1">{"logs":["1"]}'
        '</pyai:native_tool_result>'
    )
    carried = first.parts[standing_at + 1]
    assert isinstance(carried, UserPromptPart) and carried.content == frames
    (prompt,) = last.parts
    assert isinstance(prompt, UserPromptPart) and prompt.content == 'And?'


@needs_anthropic
def test_frames_of_a_reply_after_another_reply_get_a_user_turn_of_their_own_on_claude():
    """On Claude, a reply right after another gets a request for its frames, and is left out if nothing else is in it.

    The announcement goes after the first reply's frames only.
    """
    model = AnthropicModel('claude-sonnet-4-5', provider=AnthropicProvider(api_key='test-key'))
    history: list[ModelMessage] = [
        ModelRequest(parts=[UserPromptPart('Run it twice.')]),
        openai_code_response('ci_1', 'Ran it.'),
        openai_code_response('ci_2'),
        ModelRequest(parts=[UserPromptPart('And?')]),
    ]
    prepared = model.prepare_messages(history, ModelRequestParameters())
    assert [type(message).__name__ for message in prepared] == snapshot(
        ['ModelRequest', 'ModelResponse', 'ModelRequest', 'ModelRequest']
    )
    first, reply, second, last = prepared
    assert isinstance(first, ModelRequest) and isinstance(second, ModelRequest) and isinstance(last, ModelRequest)
    assert part_kinds(reply) == ['TextPart']
    assert [type(part).__name__ for part in first.parts] == snapshot(
        ['UserPromptPart', '_CarriedNativeToolFrames', '_FrameworkUserPromptPart']
    )
    (carried,) = second.parts
    assert isinstance(carried, UserPromptPart) and isinstance(carried.content, str)
    assert carried.content.startswith('<pyai:native_tool_call provider="openai" tool="code_execution" id="ci_2">')
    (prompt,) = last.parts
    assert isinstance(prompt, UserPromptPart) and prompt.content == 'And?'
