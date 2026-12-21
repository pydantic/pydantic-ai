"""Another provider's native tool calls and results, sent as frames to a model that can't send them back natively.

Unit tests of the frames `Model.prepare_messages` puts in place of such parts (`_native_tool_frames`), and of the
assistant text each adapter sends them as. They build models offline, because the claim is about what goes out for a
stored history, which a cassette's request matcher doesn't check. The live round trip from Claude's web search to
OpenAI is `test_anthropic_web_search_on_openai_responses` in `tests/models/test_openai_web_search_results.py`.
"""

from __future__ import annotations as _annotations

from collections.abc import Awaitable, Callable
from datetime import datetime, timezone
from typing import Any

import pytest

from pydantic_ai import Agent
from pydantic_ai._framing import NATIVE_TOOL_FRAME_ANNOUNCEMENT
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
    UserPromptPart,
)
from pydantic_ai.models import Model, ModelRequestParameters
from pydantic_ai.models.function import AgentInfo, FunctionModel
from pydantic_ai.settings import ModelSettings

from ._inline_snapshot import snapshot
from .conftest import try_import

with try_import() as openai_imports_successful:
    from pydantic_ai.models.openai import OpenAIChatModel, OpenAIResponsesModel
    from pydantic_ai.providers.openai import OpenAIProvider
with try_import() as anthropic_imports_successful:
    from pydantic_ai.models.anthropic import AnthropicModel
    from pydantic_ai.providers.anthropic import AnthropicProvider
with try_import() as google_imports_successful:
    from pydantic_ai.models.google import GoogleModel
    from pydantic_ai.providers.google import GoogleProvider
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


@needs_openai
def test_a_history_that_opens_with_a_framed_response_gets_a_request_for_the_announcement():
    history: list[ModelMessage] = [code_response('srvtoolu_1'), ModelRequest(parts=[UserPromptPart('And?')])]
    prepared = chat_model().prepare_messages(history, ModelRequestParameters())
    assert [type(message).__name__ for message in prepared] == ['ModelRequest', 'ModelResponse', 'ModelRequest']
    assert announcements(prepared) == [(0, NATIVE_TOOL_FRAME_ANNOUNCEMENT)]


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


# Each adapter sends the frames as assistant text in the turn they're in.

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
            lambda: AnthropicModel('claude-sonnet-4-5', provider=AnthropicProvider(api_key='test-key')),
            anthropic_wire,
            {'role': 'assistant', 'content': [{**block, 'type': 'text'} for block in TEXT_BLOCKS]},
            id='anthropic',
            marks=needs_anthropic,
        ),
        pytest.param(
            lambda: GoogleModel('gemini-3-flash-preview', provider=GoogleProvider(api_key='test-key')),
            google_wire,
            {'role': 'model', 'parts': TEXT_BLOCKS},
            id='google',
            marks=needs_google,
        ),
        pytest.param(
            lambda: BedrockConverseModel(
                'us.anthropic.claude-sonnet-4-5-20250929-v1:0',
                provider=BedrockProvider(api_key='test-key', region_name='us-east-1'),
            ),
            bedrock_wire,
            {'role': 'assistant', 'content': TEXT_BLOCKS},
            id='bedrock',
            marks=needs_bedrock,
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
