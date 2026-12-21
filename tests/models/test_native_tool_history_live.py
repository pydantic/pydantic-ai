"""A web search one provider's model ran on its own servers, continued on another provider's model.

The target can't replay the source's native tool parts, so they go to it as calls to a function tool of the same name
and that tool's returns. Each test searches on the source, stores and loads the history, and continues it on the target
without tools, then checks that:

- the target's request carries the search as a function tool call and its return, under the plain tool name;
- the target's answer has a URL only the search result had;
- the target doesn't call the history tool itself.

On Anthropic and on Bedrock, a request that declares no tools also declares a stub for each history tool, with tool
choice `none` where the API takes it, as they reject tool calls in history otherwise.

Test for https://github.com/pydantic/pydantic-ai/issues/14793
"""

from __future__ import annotations as _annotations

from dataclasses import replace
from typing import Any

import pytest

from pydantic_ai import (
    Agent,
    ModelMessage,
    ModelResponse,
    NativeToolCallPart,
    NativeToolReturnPart,
    ToolCallPart,
)
from pydantic_ai._utils import is_list, is_str_dict
from pydantic_ai.agent import AgentRunResult
from pydantic_ai.capabilities import NativeTool
from pydantic_ai.messages import ModelMessagesTypeAdapter
from pydantic_ai.models import Model
from pydantic_ai.native_tools import WebSearchTool

from .._inline_snapshot import snapshot
from ..conftest import RequestCapture, try_import
from .conftest import capture_bedrock_request_bodies

with try_import() as openai_imports_successful:
    from pydantic_ai.models.openai import OpenAIChatModel, OpenAIResponsesModel, OpenAIResponsesModelSettings
    from pydantic_ai.providers.openai import OpenAIProvider
with try_import() as anthropic_imports_successful:
    from pydantic_ai.models.anthropic import AnthropicModel
    from pydantic_ai.providers.anthropic import AnthropicProvider
with try_import() as google_imports_successful:
    from pydantic_ai.models.google import GoogleModel
    from pydantic_ai.providers.google import GoogleProvider
with try_import() as mistral_imports_successful:
    from pydantic_ai.models.mistral import MistralModel
    from pydantic_ai.providers.mistral import MistralProvider
with try_import() as bedrock_imports_successful:
    from pydantic_ai.models.bedrock import BedrockConverseModel
    from pydantic_ai.providers.bedrock import BedrockProvider

pytestmark = pytest.mark.vcr

needs_openai = pytest.mark.skipif(not openai_imports_successful(), reason='openai not installed')
needs_anthropic = pytest.mark.skipif(not anthropic_imports_successful(), reason='anthropic not installed')
needs_google = pytest.mark.skipif(not google_imports_successful(), reason='google-genai not installed')
needs_mistral = pytest.mark.skipif(not mistral_imports_successful(), reason='mistralai not installed')
needs_bedrock = pytest.mark.skipif(not bedrock_imports_successful(), reason='boto3 not installed')

SEARCH_PROMPT = (
    'Search the web once for the Wikipedia article about Hallgrimskirkja. Reply with exactly the single word DONE.'
)
GEMINI_SEARCH_PROMPT = (
    'Search the web once for the Wikipedia article about Hallgrimskirkja, then say in one sentence when it was built.'
)
"""Gemini only sends the sources a search found with an answer grounded in them, which a bare DONE isn't."""
CONTINUE_PROMPT = (
    'Without searching, give the URL of one page the earlier web search found, copied exactly, and nothing else.'
)


async def searched_history(
    model: Model, web_search: WebSearchTool, prompt: str = SEARCH_PROMPT, **kwargs: Any
) -> list[ModelMessage]:
    """A web search on `model`, stored and loaded again, as the history a later run on another model continues."""
    result = await Agent(model, capabilities=[NativeTool(web_search)], **kwargs).run(prompt)
    history = result.all_messages()
    return ModelMessagesTypeAdapter.validate_json(ModelMessagesTypeAdapter.dump_json(history))


def with_fixed_tool_call_ids(history: list[ModelMessage]) -> list[ModelMessage]:
    """`history` with each native tool call ID numbered in order, the same on every replay.

    Gemini's grounding metadata has no ID, so the adapter makes one up each time it reads the recorded response.
    """
    ids: dict[str, str] = {}

    def fixed(part: Any) -> Any:
        if isinstance(part, NativeToolCallPart | NativeToolReturnPart):
            return replace(part, tool_call_id=ids.setdefault(part.tool_call_id, f'search_{len(ids) + 1}'))
        return part

    return [
        replace(message, parts=[fixed(part) for part in message.parts])
        if isinstance(message, ModelResponse)
        else message
        for message in history
    ]


def found_urls(history: list[ModelMessage]) -> list[str]:
    """The URLs in the web search results in `history`, which the target model only knows from those results."""
    urls: list[str] = []

    def collect(value: object) -> None:
        if is_str_dict(value):
            for key, item in value.items():
                if key in ('url', 'uri') and isinstance(item, str):
                    urls.append(item)
                else:
                    collect(item)
        elif is_list(value):
            for item in value:
                collect(item)

    for message in history:
        for part in message.parts:
            if isinstance(part, NativeToolReturnPart) and part.tool_name == WebSearchTool.kind:
                collect(part.content)
    return urls


def tool_calls(messages: list[ModelMessage]) -> list[str]:
    """The names of the function tools the model called in `messages`."""
    return [
        part.tool_name
        for message in messages
        if isinstance(message, ModelResponse)
        for part in message.parts
        if isinstance(part, ToolCallPart)
    ]


def converse_conversation_and_tools(body: dict[str, Any]) -> dict[str, Any]:
    """The messages and tool configuration of a Converse request, and Claude's tool choice when it's set."""
    keys = ('messages', 'toolConfig', 'additionalModelRequestFields')
    return {key: body[key] for key in keys if key in body}


async def continued(model: Model, history: list[ModelMessage]) -> AgentRunResult[str]:
    """`history` continued on `model`, without tools, checked for a found URL and no call to the history tool."""
    urls = found_urls(history)
    assert urls
    result = await Agent(model).run(CONTINUE_PROMPT, message_history=history)
    assert any(url in result.output for url in urls), result.output
    assert tool_calls(result.new_messages()) == []
    return result


def claude(anthropic_api_key: str, request_capture: RequestCapture) -> Model:
    return AnthropicModel(
        'claude-opus-5-5', provider=AnthropicProvider(api_key=anthropic_api_key, http_client=request_capture.client)
    )


def gpt(openai_api_key: str, request_capture: RequestCapture) -> Model:
    return OpenAIResponsesModel(
        'gpt-6.3-astra', provider=OpenAIProvider(api_key=openai_api_key, http_client=request_capture.client)
    )


async def claude_searched(anthropic_api_key: str, request_capture: RequestCapture) -> list[ModelMessage]:
    # Claude's search is the one that takes `max_uses`, which keeps the recording to one search.
    return await searched_history(claude(anthropic_api_key, request_capture), WebSearchTool(max_uses=1))


async def gemini_searched(gemini_api_key: str, request_capture: RequestCapture) -> list[ModelMessage]:
    history = await searched_history(gemini(gemini_api_key, request_capture), WebSearchTool(), GEMINI_SEARCH_PROMPT)
    return with_fixed_tool_call_ids(history)


async def gpt_searched(openai_api_key: str, request_capture: RequestCapture) -> list[ModelMessage]:
    # Without `openai_include_web_search_results`, the history keeps the search's query but not what it found.
    return await searched_history(
        gpt(openai_api_key, request_capture),
        WebSearchTool(),
        model_settings=OpenAIResponsesModelSettings(openai_include_web_search_results=True),
    )


def gemini(gemini_api_key: str, request_capture: RequestCapture) -> Model:
    return GoogleModel(
        'gemini-4-neon',
        provider=GoogleProvider(api_key=gemini_api_key, http_client=request_capture.http_client(timeout=120)),
    )


@needs_anthropic
@needs_openai
async def test_claude_web_search_continued_on_openai_responses(
    allow_model_requests: None, anthropic_api_key: str, openai_api_key: str, request_capture: RequestCapture
):
    history = await claude_searched(anthropic_api_key, request_capture)

    result = await continued(gpt(openai_api_key, request_capture), history)

    sent = request_capture.body('/v1/responses')
    assert {key: sent.get(key) for key in ('instructions', 'input', 'tools')} == snapshot()
    assert result.output == snapshot()


@needs_anthropic
@needs_openai
async def test_claude_web_search_continued_on_openai_chat(
    allow_model_requests: None, anthropic_api_key: str, openai_api_key: str, request_capture: RequestCapture
):
    history = await claude_searched(anthropic_api_key, request_capture)
    model = OpenAIChatModel(
        'gpt-6.3-astra', provider=OpenAIProvider(api_key=openai_api_key, http_client=request_capture.client)
    )

    result = await continued(model, history)

    sent = request_capture.body('/v1/chat/completions')
    assert {key: sent.get(key) for key in ('messages', 'tools')} == snapshot()
    assert result.output == snapshot()


@needs_anthropic
@needs_google
async def test_claude_web_search_continued_on_gemini(
    allow_model_requests: None, anthropic_api_key: str, gemini_api_key: str, request_capture: RequestCapture
):
    history = await claude_searched(anthropic_api_key, request_capture)

    result = await continued(gemini(gemini_api_key, request_capture), history)

    sent = request_capture.body(':generateContent')
    assert {key: sent.get(key) for key in ('systemInstruction', 'contents', 'tools')} == snapshot()
    assert result.output == snapshot()


@needs_google
@needs_anthropic
async def test_gemini_web_search_continued_on_claude_without_tools(
    allow_model_requests: None, gemini_api_key: str, anthropic_api_key: str, request_capture: RequestCapture
):
    """Claude takes the history tool's calls with a stub declared for it, and tool choice `none` stops it calling them.

    The Messages API rejects a `tool_use` block in history when the request declares no tools.
    """
    history = await gemini_searched(gemini_api_key, request_capture)

    result = await continued(claude(anthropic_api_key, request_capture), history)

    sent = request_capture.body('/v1/messages')
    assert {key: sent.get(key) for key in ('system', 'messages', 'tools', 'tool_choice')} == snapshot()
    assert result.output == snapshot()


@needs_google
@needs_bedrock
async def test_gemini_web_search_continued_on_claude_on_bedrock_without_tools(
    allow_model_requests: None, gemini_api_key: str, bedrock_provider: BedrockProvider, request_capture: RequestCapture
):
    """Converse takes the history tool's calls with a stub declared for it, and Claude's tool choice `none` as an
    additional model request field.
    """
    history = await gemini_searched(gemini_api_key, request_capture)
    model = BedrockConverseModel('global.anthropic.claude-opus-5-5', provider=bedrock_provider)

    with capture_bedrock_request_bodies(model) as bodies:
        result = await continued(model, history)

    assert converse_conversation_and_tools(bodies[0]) == snapshot()
    assert result.output == snapshot()


@needs_openai
@needs_mistral
async def test_openai_web_search_continued_on_mistral(
    allow_model_requests: None, openai_api_key: str, mistral_api_key: str, request_capture: RequestCapture
):
    """Mistral takes the call under an ID cut to the nine characters it allows, the same in the call and its result."""
    history = await gpt_searched(openai_api_key, request_capture)
    model = MistralModel(
        'mistral-large-latest', provider=MistralProvider(api_key=mistral_api_key, http_client=request_capture.client)
    )

    result = await continued(model, history)

    sent = request_capture.body('/v1/chat/completions')
    assert {key: sent.get(key) for key in ('messages', 'tools')} == snapshot()
    assert result.output == snapshot()


@needs_openai
@needs_bedrock
async def test_openai_web_search_continued_on_nova_on_bedrock_without_tools(
    allow_model_requests: None, openai_api_key: str, bedrock_provider: BedrockProvider, request_capture: RequestCapture
):
    """Converse takes the history tool's calls on Nova with a stub declared for it, and no tool choice."""
    history = await gpt_searched(openai_api_key, request_capture)
    model = BedrockConverseModel('global.amazon.nova-2-lite-v1:0', provider=bedrock_provider)

    with capture_bedrock_request_bodies(model) as bodies:
        result = await continued(model, history)

    assert converse_conversation_and_tools(bodies[0]) == snapshot()
    assert result.output == snapshot()
