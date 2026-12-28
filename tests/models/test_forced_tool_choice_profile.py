"""`supports_forced_tool_choice=False` on the adapters that map a resolved tool choice straight to the wire.

These replace the SDK method instead of using a cassette: the claim is about the arguments the adapter passes, and no
model these providers serve turns the flag off by default, so there's no provider behavior to record.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Literal
from unittest.mock import AsyncMock

import pytest
from inline_snapshot import snapshot
from pydantic import BaseModel
from pydantic_core import to_jsonable_python

from pydantic_ai.exceptions import ModelFeatureUnsupportedError
from pydantic_ai.messages import ModelRequest
from pydantic_ai.models import Model, ModelRequestParameters
from pydantic_ai.profiles import ModelProfile
from pydantic_ai.settings import ModelSettings, ToolOrOutput
from pydantic_ai.tools import ToolDefinition, ToolDefinitionKind

from ..conftest import try_import

with try_import() as imports_successful:
    from pydantic_ai.models.cohere import CohereModel
    from pydantic_ai.models.google import GoogleModel
    from pydantic_ai.models.google_interactions import GoogleInteractionsModel
    from pydantic_ai.models.groq import GroqModel
    from pydantic_ai.models.huggingface import HuggingFaceModel
    from pydantic_ai.models.mistral import MistralModel
    from pydantic_ai.providers.cohere import CohereProvider
    from pydantic_ai.providers.google import GoogleProvider
    from pydantic_ai.providers.groq import GroqProvider
    from pydantic_ai.providers.huggingface import HuggingFaceProvider
    from pydantic_ai.providers.mistral import MistralProvider

pytestmark = pytest.mark.skipif(not imports_successful(), reason='provider SDKs not installed')


class _RequestSent(Exception):
    """Stops the request once the SDK method has its arguments."""


@dataclass(frozen=True)
class Adapter:
    id: str
    build: Callable[[ModelProfile, AsyncMock, pytest.MonkeyPatch], Model]


def _groq(profile: ModelProfile, send: AsyncMock, monkeypatch: pytest.MonkeyPatch) -> Model:
    model = GroqModel('llama-3.3-70b-versatile', provider=GroqProvider(api_key='unused'), profile=profile)
    monkeypatch.setattr(model.client.chat.completions, 'create', send)
    return model


def _huggingface(profile: ModelProfile, send: AsyncMock, monkeypatch: pytest.MonkeyPatch) -> Model:
    provider = HuggingFaceProvider(api_key='unused')
    model = HuggingFaceModel('meta-llama/Llama-3.3-70B-Instruct', provider=provider, profile=profile)
    # `chat.completions.create` is a read-only property returning `chat_completion`.
    monkeypatch.setattr(model.client, 'chat_completion', send)
    return model


def _mistral(profile: ModelProfile, send: AsyncMock, monkeypatch: pytest.MonkeyPatch) -> Model:
    model = MistralModel('mistral-large-latest', provider=MistralProvider(api_key='unused'), profile=profile)
    monkeypatch.setattr(model.client.chat, 'complete_async', send)
    return model


def _cohere(profile: ModelProfile, send: AsyncMock, monkeypatch: pytest.MonkeyPatch) -> Model:
    model = CohereModel('command-r7b-12-2024', provider=CohereProvider(api_key='unused'), profile=profile)
    monkeypatch.setattr(model.client, 'chat', send)
    return model


def _google(profile: ModelProfile, send: AsyncMock, monkeypatch: pytest.MonkeyPatch) -> Model:
    model = GoogleModel('gemini-3.5-flash', provider=GoogleProvider(api_key='unused'), profile=profile)
    monkeypatch.setattr(model.client.aio.models, 'generate_content', send)
    return model


def _google_interactions(profile: ModelProfile, send: AsyncMock, monkeypatch: pytest.MonkeyPatch) -> Model:
    model = GoogleInteractionsModel('gemini-3.5-flash', provider=GoogleProvider(api_key='unused'), profile=profile)
    monkeypatch.setattr(model.client.aio.interactions, 'create', send)
    return model


ADAPTERS = [
    Adapter('groq', _groq),
    Adapter('huggingface', _huggingface),
    Adapter('mistral', _mistral),
    Adapter('cohere', _cohere),
    Adapter('google', _google),
    Adapter('google-interactions', _google_interactions),
]


def _tool(name: str, kind: ToolDefinitionKind = 'function') -> ToolDefinition:
    return ToolDefinition(name=name, parameters_json_schema={'type': 'object', 'properties': {}}, kind=kind)


OUTPUT_TOOL_ONLY = ModelRequestParameters(
    output_mode='tool', output_tools=[_tool('final_result', 'output')], allow_text_output=False
)
FUNCTION_AND_OUTPUT_TOOLS = ModelRequestParameters(
    function_tools=[_tool('a'), _tool('b')],
    output_mode='tool',
    output_tools=[_tool('final_result', 'output')],
    allow_text_output=False,
)


class _Named(BaseModel):
    name: str


class _ChatTool(BaseModel):
    function: _Named


class _ChatRequest(BaseModel):
    """Groq, Hugging Face, Mistral and Cohere."""

    tool_choice: object
    tools: list[_ChatTool]


class _GoogleTool(BaseModel):
    function_declarations: list[_Named]


class _GoogleConfig(BaseModel):
    tool_config: dict[str, object]
    tools: list[_GoogleTool]


class _GoogleRequest(BaseModel):
    config: _GoogleConfig


class _InteractionsBody(BaseModel):
    generation_config: dict[str, object]
    tools: list[_Named]


class _InteractionsRequest(BaseModel):
    body: _InteractionsBody


class _Interactions(BaseModel):
    request: _InteractionsRequest


def _wire(adapter: str, kwargs: object) -> tuple[object, list[str]]:
    """The tool choice the SDK method was handed, and the names of the tools declared with it."""
    data = to_jsonable_python(kwargs, fallback=repr)
    if adapter == 'google':
        config = _GoogleRequest.model_validate(data).config
        return config.tool_config, [tool.name for group in config.tools for tool in group.function_declarations]
    if adapter == 'google-interactions':
        body = _Interactions.model_validate(data).request.body
        return body.generation_config['tool_choice'], [tool.name for tool in body.tools]
    request = _ChatRequest.model_validate(data)
    return request.tool_choice, [tool.function.name for tool in request.tools]


# Cohere has no 'auto' value: it leaves `tool_choice` out, which shows here as `'Ellipsis'`.
EXPECTED = snapshot(
    {
        'groq-output_tool-True': ('required', ['final_result']),
        'mistral-output_tool-True': ('any', ['final_result']),
        'cohere-output_tool-True': ('REQUIRED', ['final_result']),
        'google-output_tool-True': ({'function_calling_config': {'mode': 'ANY'}}, ['final_result']),
        'google-interactions-output_tool-True': ('any', ['final_result']),
        'groq-output_tool-False': ('auto', ['final_result']),
        'mistral-output_tool-False': ('auto', ['final_result']),
        'cohere-output_tool-False': ('Ellipsis', ['final_result']),
        'google-output_tool-False': ({'function_calling_config': {'mode': 'VALIDATED'}}, ['final_result']),
        'google-interactions-output_tool-False': ('validated', ['final_result']),
        'groq-tool_or_output-True': ('required', ['a', 'final_result']),
        'mistral-tool_or_output-True': ('any', ['a', 'final_result']),
        'cohere-tool_or_output-True': ('REQUIRED', ['a', 'final_result']),
        'google-tool_or_output-True': (
            {'function_calling_config': {'mode': 'ANY', 'allowed_function_names': ['a', 'final_result']}},
            ['a', 'b', 'final_result'],
        ),
        'google-interactions-tool_or_output-True': (
            {'allowed_tools': {'mode': 'any', 'tools': ['a', 'final_result']}},
            ['a', 'b', 'final_result'],
        ),
        'groq-tool_or_output-False': ('auto', ['a', 'final_result']),
        'mistral-tool_or_output-False': ('auto', ['a', 'final_result']),
        'cohere-tool_or_output-False': ('Ellipsis', ['a', 'final_result']),
        'google-tool_or_output-False': ({'function_calling_config': {'mode': 'VALIDATED'}}, ['a', 'final_result']),
        'google-interactions-tool_or_output-False': (
            {'allowed_tools': {'mode': 'validated', 'tools': ['a', 'final_result']}},
            ['a', 'b', 'final_result'],
        ),
        'huggingface-output_tool-True': ('required', ['final_result']),
        'huggingface-output_tool-False': ('auto', ['final_result']),
        'huggingface-tool_or_output-True': ('required', ['a', 'final_result']),
        'huggingface-tool_or_output-False': ('auto', ['a', 'final_result']),
        'groq-none-True': ({'type': 'function', 'function': {'name': 'final_result'}}, ['a', 'b', 'final_result']),
        'huggingface-none-True': ({'function': {'name': 'final_result'}}, ['a', 'b', 'final_result']),
        'mistral-none-True': ({'function': {'name': 'final_result'}, 'type': 'function'}, ['a', 'b', 'final_result']),
        'cohere-none-True': ('REQUIRED', ['final_result']),
        'google-none-True': (
            {'function_calling_config': {'mode': 'ANY', 'allowed_function_names': ['final_result']}},
            ['a', 'b', 'final_result'],
        ),
        'google-interactions-none-True': (
            {'allowed_tools': {'mode': 'any', 'tools': ['final_result']}},
            ['a', 'b', 'final_result'],
        ),
        'groq-none-False': ('auto', ['final_result']),
        'huggingface-none-False': ('auto', ['final_result']),
        'mistral-none-False': ('auto', ['final_result']),
        'cohere-none-False': ('Ellipsis', ['final_result']),
        'google-none-False': ({'function_calling_config': {'mode': 'VALIDATED'}}, ['final_result']),
        'google-interactions-none-False': (
            {'allowed_tools': {'mode': 'validated', 'tools': ['final_result']}},
            ['a', 'b', 'final_result'],
        ),
    }
)


async def _send(
    adapter: Adapter,
    monkeypatch: pytest.MonkeyPatch,
    settings: ModelSettings,
    params: ModelRequestParameters,
    *,
    supports_forcing: bool,
) -> object:
    send = AsyncMock(side_effect=_RequestSent)
    model = adapter.build(ModelProfile(supports_forced_tool_choice=supports_forcing), send, monkeypatch)
    with pytest.raises(_RequestSent):
        await model.request([ModelRequest.user_text_prompt('hi')], settings, params)
    send.assert_awaited_once()
    assert send.await_args is not None
    return send.await_args.kwargs


@pytest.mark.parametrize('adapter', ADAPTERS, ids=lambda adapter: adapter.id)
@pytest.mark.parametrize('supports_forcing', [True, False])
@pytest.mark.parametrize(
    'choice',
    ['output_tool', 'tool_or_output', 'none'],
    ids=['output_tool_forcing', 'tool_or_output_forcing', 'single_tool_forcing'],
)
async def test_resolved_forcing_follows_profile(
    allow_model_requests: None,
    monkeypatch: pytest.MonkeyPatch,
    adapter: Adapter,
    supports_forcing: bool,
    choice: Literal['output_tool', 'tool_or_output', 'none'],
):
    """A forced choice Pydantic AI resolved itself is sent unforced, still restricted to the chosen tools."""
    if choice == 'output_tool':
        settings, params = ModelSettings(), OUTPUT_TOOL_ONLY
    elif choice == 'none':
        # Disabling function tools leaves the one output tool, which is forced by name.
        settings, params = ModelSettings(tool_choice='none'), FUNCTION_AND_OUTPUT_TOOLS
    else:
        settings, params = ModelSettings(tool_choice=ToolOrOutput(function_tools=['a'])), FUNCTION_AND_OUTPUT_TOOLS

    kwargs = await _send(adapter, monkeypatch, settings, params, supports_forcing=supports_forcing)

    assert _wire(adapter.id, kwargs) == EXPECTED[f'{adapter.id}-{choice}-{supports_forcing}']


@pytest.mark.parametrize('adapter', ADAPTERS, ids=lambda adapter: adapter.id)
@pytest.mark.parametrize('tool_choice', ['required', ['a']], ids=['required', 'named'])
async def test_explicit_forcing_raises(
    allow_model_requests: None,
    monkeypatch: pytest.MonkeyPatch,
    adapter: Adapter,
    tool_choice: Literal['required'] | list[str],
):
    send = AsyncMock(side_effect=_RequestSent)
    model = adapter.build(ModelProfile(supports_forced_tool_choice=False), send, monkeypatch)
    params = ModelRequestParameters(function_tools=[_tool('a'), _tool('b')])

    with pytest.raises(ModelFeatureUnsupportedError, match='does not support forcing tool use'):
        await model.request([ModelRequest.user_text_prompt('hi')], ModelSettings(tool_choice=tool_choice), params)

    send.assert_not_awaited()
