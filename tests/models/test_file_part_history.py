"""A `FilePart` in history reaches adapters whose assistant turn cannot carry a file.

Regression tests for https://github.com/pydantic/pydantic-ai/issues/19146: every adapter
except Google's dropped a generated file from a `ModelResponse` when mapping history, and
OpenAI Chat, Mistral and Cohere dropped the whole assistant message when the file was its
only part. The outbound mapping is asserted directly, as in `tests/test_thinking_placement.py`,
so each adapter is pinned without a recording per shape.
"""

from __future__ import annotations as _annotations

from collections.abc import Awaitable, Callable

import pytest

from pydantic_ai.messages import (
    BinaryContent,
    FilePart,
    ModelMessage,
    ModelRequest,
    ModelResponse,
    NativeToolCallPart,
    NativeToolReturnPart,
    TextPart,
    UserPromptPart,
)
from pydantic_ai.models import ModelRequestParameters
from pydantic_ai.native_tools import ImageGenerationTool

from ..conftest import try_import

with try_import() as anthropic_available:
    from pydantic_ai.models.anthropic import AnthropicModel, AnthropicModelSettings
    from pydantic_ai.providers.anthropic import AnthropicProvider

with try_import() as bedrock_available:
    from pydantic_ai.models.bedrock import BedrockConverseModel
    from pydantic_ai.providers.bedrock import BedrockProvider

with try_import() as cohere_available:
    from pydantic_ai.models.cohere import CohereModel
    from pydantic_ai.providers.cohere import CohereProvider

with try_import() as groq_available:
    from pydantic_ai.models.groq import GroqModel
    from pydantic_ai.providers.groq import GroqProvider

with try_import() as huggingface_available:
    from pydantic_ai.models.huggingface import HuggingFaceModel
    from pydantic_ai.providers.huggingface import HuggingFaceProvider

with try_import() as mistral_available:
    from pydantic_ai.models.mistral import MistralModel
    from pydantic_ai.providers.mistral import MistralProvider

with try_import() as openai_available:
    from pydantic_ai.models.openai import OpenAIChatModel, OpenAIResponsesModel, OpenAIResponsesModelSettings
    from pydantic_ai.providers.openai import OpenAIProvider

with try_import() as xai_available:
    from pydantic_ai.models.xai import XaiModel
    from pydantic_ai.providers.xai import XaiProvider


_FILE = BinaryContent(data=b'\x89PNG1234', media_type='image/png')
_NOTE = (
    f'[Generated file {_FILE.identifier} (image/png, 8 bytes) '
    'was produced in this turn; its contents are not included here.]'
)


def _history(*, with_text: bool) -> list[ModelMessage]:
    parts = [TextPart('Here is your file.')] if with_text else []
    return [
        ModelRequest(parts=[UserPromptPart('Generate a file')]),
        ModelResponse(parts=[*parts, FilePart(content=_FILE)], provider_name='google'),
        ModelRequest(parts=[UserPromptPart('What was in that file?')]),
    ]


async def _anthropic_outbound(history: list[ModelMessage]) -> str:
    model = AnthropicModel('claude-sonnet-4-5', provider=AnthropicProvider(api_key='test'))
    _, messages = await model._map_message(  # pyright: ignore[reportPrivateUsage]
        history, ModelRequestParameters(), AnthropicModelSettings()
    )
    return repr(messages)


async def _bedrock_outbound(history: list[ModelMessage]) -> str:
    model = BedrockConverseModel(
        'us.anthropic.claude-sonnet-4-5-20250929-v1:0',
        provider=BedrockProvider(api_key='test', region_name='us-east-1'),
    )
    _, messages = await model._map_messages(history, ModelRequestParameters(), None)  # pyright: ignore[reportPrivateUsage]
    return repr(messages)


async def _cohere_outbound(history: list[ModelMessage]) -> str:
    model = CohereModel('command-a-03-2025', provider=CohereProvider(api_key='test'))
    return repr(model._map_messages(history, ModelRequestParameters()))  # pyright: ignore[reportPrivateUsage]


async def _groq_outbound(history: list[ModelMessage]) -> str:
    model = GroqModel('llama-3.3-70b-versatile', provider=GroqProvider(api_key='test'))
    return repr(await model._map_messages(history, ModelRequestParameters()))  # pyright: ignore[reportPrivateUsage]


async def _huggingface_outbound(history: list[ModelMessage]) -> str:
    model = HuggingFaceModel('meta-llama/Llama-3.1-8B-Instruct', provider=HuggingFaceProvider(api_key='test'))
    return repr(await model._map_messages(history, ModelRequestParameters()))  # pyright: ignore[reportPrivateUsage]


async def _mistral_outbound(history: list[ModelMessage]) -> str:
    model = MistralModel('mistral-large-latest', provider=MistralProvider(api_key='test'))
    return repr(await model._map_messages(history, ModelRequestParameters()))  # pyright: ignore[reportPrivateUsage]


async def _openai_chat_outbound(history: list[ModelMessage]) -> str:
    model = OpenAIChatModel('gpt-4o', provider=OpenAIProvider(api_key='test'))
    return repr(await model._map_messages(history, ModelRequestParameters()))  # pyright: ignore[reportPrivateUsage]


async def _openai_responses_outbound(history: list[ModelMessage]) -> str:
    model = OpenAIResponsesModel('gpt-4o', provider=OpenAIProvider(api_key='test'))
    _, items = await model._map_messages(  # pyright: ignore[reportPrivateUsage]
        history, OpenAIResponsesModelSettings(), ModelRequestParameters()
    )
    return repr(items)


async def _xai_outbound(history: list[ModelMessage]) -> str:
    model = XaiModel('grok-4-fast-reasoning', provider=XaiProvider(api_key='test'))
    messages = await model._map_messages(  # pyright: ignore[reportPrivateUsage]
        history, ModelRequestParameters(), continued=None, instruction_parts=None
    )
    return repr(messages)


_OUTBOUND: list[tuple[str, Callable[[list[ModelMessage]], Awaitable[str]], bool]] = [
    ('anthropic', _anthropic_outbound, anthropic_available()),
    ('bedrock', _bedrock_outbound, bedrock_available()),
    ('cohere', _cohere_outbound, cohere_available()),
    ('groq', _groq_outbound, groq_available()),
    ('huggingface', _huggingface_outbound, huggingface_available()),
    ('mistral', _mistral_outbound, mistral_available()),
    ('openai-chat', _openai_chat_outbound, openai_available()),
    ('openai-responses', _openai_responses_outbound, openai_available()),
    ('xai', _xai_outbound, xai_available()),
]


@pytest.mark.parametrize(
    'outbound',
    [
        pytest.param(fn, id=name, marks=pytest.mark.skipif(not available, reason=f'{name} not installed'))
        for name, fn, available in _OUTBOUND
    ],
)
@pytest.mark.parametrize('with_text', [True, False])
async def test_file_part_in_history_is_named_in_a_text_note(
    outbound: Callable[[list[ModelMessage]], Awaitable[str]], with_text: bool
):
    """The note reaches the next model whether or not the response also has text.

    The file-only shape is the one where OpenAI Chat, Mistral and Cohere used to drop the
    assistant message entirely.
    """
    assert _NOTE in await outbound(_history(with_text=with_text))


@pytest.mark.skipif(not openai_available(), reason='openai not installed')
@pytest.mark.parametrize('send_item_ids', [True, False])
async def test_openai_responses_own_generated_file_is_not_named_twice(send_item_ids: bool):
    """A file the native call item already carries by ID gets no note; without IDs it does."""
    history: list[ModelMessage] = [
        ModelRequest(parts=[UserPromptPart('Draw a cat')]),
        ModelResponse(
            parts=[
                NativeToolCallPart(tool_name=ImageGenerationTool.kind, tool_call_id='ig_1', provider_name='openai'),
                NativeToolReturnPart(
                    tool_name=ImageGenerationTool.kind,
                    tool_call_id='ig_1',
                    content={'status': 'completed'},
                    provider_name='openai',
                ),
                FilePart(content=_FILE, id='ig_1'),
            ],
            provider_name='openai',
        ),
        ModelRequest(parts=[UserPromptPart('Make it bigger')]),
    ]
    model = OpenAIResponsesModel('gpt-4o', provider=OpenAIProvider(api_key='test'))
    _, items = await model._map_messages(  # pyright: ignore[reportPrivateUsage]
        history,
        OpenAIResponsesModelSettings(openai_send_reasoning_ids=send_item_ids),
        ModelRequestParameters(),
    )
    assert (_NOTE in repr(items)) is not send_item_ids
