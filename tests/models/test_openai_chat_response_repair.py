"""The hooks an `OpenAIChatModel` subclass overrides to repair a non-conforming response, and their deprecated names."""

from __future__ import annotations as _annotations

import json
from collections.abc import AsyncIterable
from typing import Any

import httpx2
import pytest

from pydantic_ai import Agent, ModelInvalidResponseError, UnexpectedModelBehavior
from pydantic_ai._warnings import PydanticAIDeprecationWarning

from ..conftest import try_import

with try_import() as imports_successful:
    from openai import AsyncOpenAI
    from openai.types import chat
    from openai.types.chat import ChatCompletionChunk

    from pydantic_ai.models.openai import LenientChatCompletion, OpenAIChatModel, OpenAIStreamedResponse
    from pydantic_ai.models.openrouter import OpenRouterModel
    from pydantic_ai.providers.openai import OpenAIProvider
    from pydantic_ai.providers.openrouter import OpenRouterProvider

pytestmark = pytest.mark.skipif(not imports_successful(), reason='openai not installed')

# A mock transport stands in for a cassette throughout: no provider returns these non-conforming responses on demand.


def _object_arguments_handler(request: httpx2.Request) -> httpx2.Response:
    """Answers with a tool call, then text: `function.arguments` is a JSON object, and a streamed text delta puts the text in `text` instead of `content`."""
    envelope: dict[str, Any] = {'id': 'chatcmpl-1', 'created': 0, 'model': 'test-model'}
    stream = bool(json.loads(request.content).get('stream'))
    if any(m['role'] == 'tool' for m in json.loads(request.content)['messages']):
        if not stream:
            message = {'role': 'assistant', 'content': 'Done!'}
            choice = {'index': 0, 'message': message, 'finish_reason': 'stop'}
            return httpx2.Response(200, json={**envelope, 'object': 'chat.completion', 'choices': [choice]})
        chunks: list[dict[str, Any]] = [
            {
                'choices': [
                    {
                        'index': 0,
                        'delta': {'role': 'assistant', 'text': 'Done!'},
                        'finish_reason': 'stop',
                    }
                ]
            }
        ]
    else:
        call = {'id': 'call_1', 'type': 'function', 'function': {'name': 'get_city', 'arguments': {'country': 'FR'}}}
        if not stream:
            message = {'role': 'assistant', 'content': None, 'tool_calls': [call]}
            choice = {'index': 0, 'message': message, 'finish_reason': 'tool_calls'}
            return httpx2.Response(200, json={**envelope, 'object': 'chat.completion', 'choices': [choice]})
        delta = {
            'role': 'assistant',
            'tool_calls': [{**call, 'function': {**call['function'], 'arguments': '{"country": "FR"}'}}],
        }
        chunks = [{'choices': [{'index': 0, 'delta': delta, 'finish_reason': 'tool_calls'}]}]
    events = [f'data: {json.dumps({**envelope, "object": "chat.completion.chunk", **c})}\n\n' for c in chunks]
    return httpx2.Response(
        200, content=''.join([*events, 'data: [DONE]\n\n']), headers={'content-type': 'text/event-stream'}
    )


def _repair_arguments(arguments: object) -> object:
    return json.dumps(arguments) if isinstance(arguments, dict) else arguments


class _RepairingModel(OpenAIChatModel):
    def validate_completion(self, response: chat.ChatCompletion) -> LenientChatCompletion:
        payload = response.model_dump(warnings=False)
        for choice in payload['choices']:
            for call in choice['message'].get('tool_calls') or []:
                call['function']['arguments'] = _repair_arguments(call['function']['arguments'])
        return LenientChatCompletion.model_validate(payload)


class _RepairingStreamedResponse(OpenAIStreamedResponse):
    async def validate_response(self) -> AsyncIterable[ChatCompletionChunk]:
        async for chunk in super().validate_response():
            for choice in chunk.choices:
                if isinstance(text := (choice.delta.model_extra or {}).get('text'), str):
                    choice.delta.content = text
            yield chunk


class _StreamRepairingModel(OpenAIChatModel):
    @property
    def streamed_response_cls(self) -> type[OpenAIStreamedResponse]:
        return _RepairingStreamedResponse


def _object_arguments_agent(model_cls: type[OpenAIChatModel]) -> tuple[Agent[None, str], list[dict[str, Any]]]:
    client = AsyncOpenAI(
        api_key='test',
        base_url='http://test/v1',
        http_client=httpx2.AsyncClient(transport=httpx2.MockTransport(_object_arguments_handler)),
    )
    agent = Agent(model_cls('test-model', provider=OpenAIProvider(openai_client=client)))
    received: list[dict[str, Any]] = []

    @agent.tool_plain
    def get_city(country: str) -> str:
        received.append({'country': country})
        return 'Paris'

    return agent, received


async def test_validate_completion_override_repairs_response(allow_model_requests: None) -> None:
    unrepaired, _ = _object_arguments_agent(OpenAIChatModel)
    with pytest.raises(ModelInvalidResponseError):
        await unrepaired.run('Which city?')

    agent, received = _object_arguments_agent(_RepairingModel)
    result = await agent.run('Which city?')
    assert result.output == 'Done!'
    assert received == [{'country': 'FR'}]


async def test_validate_response_override_repairs_stream(allow_model_requests: None) -> None:
    unrepaired, _ = _object_arguments_agent(OpenAIChatModel)
    with pytest.raises(UnexpectedModelBehavior):
        async with unrepaired.run_stream('Which city?') as stream:
            await stream.get_output()

    agent, received = _object_arguments_agent(_StreamRepairingModel)
    async with agent.run_stream('Which city?') as stream:
        assert await stream.get_output() == 'Done!'
    assert received == [{'country': 'FR'}]


async def test_private_hook_overrides_are_deprecated(allow_model_requests: None) -> None:
    with pytest.warns(
        PydanticAIDeprecationWarning, match='\\._validate_completion` is deprecated.*`validate_completion`'
    ):

        class OldCompletionModel(_RepairingModel):
            def _validate_completion(self, response: chat.ChatCompletion) -> LenientChatCompletion:  # pyright: ignore[reportIncompatibleMethodOverride]
                return super().validate_completion(response)

    with pytest.warns(PydanticAIDeprecationWarning, match='\\._validate_response` is deprecated.*`validate_response`'):

        class OldStreamedResponse(_RepairingStreamedResponse):
            async def _validate_response(self) -> AsyncIterable[ChatCompletionChunk]:  # pyright: ignore[reportIncompatibleMethodOverride]
                async for chunk in super().validate_response():  # pyright: ignore[reportArgumentType]
                    yield chunk

    with pytest.warns(
        PydanticAIDeprecationWarning, match='\\._streamed_response_cls` is deprecated.*`streamed_response_cls`'
    ):

        class OldStreamModel(_StreamRepairingModel):
            @property
            def _streamed_response_cls(self) -> type[OpenAIStreamedResponse]:  # pyright: ignore[reportIncompatibleMethodOverride]
                return OldStreamedResponse

    assert (await _object_arguments_agent(OldCompletionModel)[0].run('Which city?')).output == 'Done!'
    async with _object_arguments_agent(OldStreamModel)[0].run_stream('Which city?') as stream:
        assert await stream.get_output() == 'Done!'

    # An override of the public name wins over one of the deprecated name.
    with pytest.warns(PydanticAIDeprecationWarning):

        class BothModel(_RepairingModel):
            def _validate_completion(self, response: chat.ChatCompletion) -> LenientChatCompletion:  # pyright: ignore[reportIncompatibleMethodOverride]
                raise AssertionError('unreachable')  # pragma: no cover

            def validate_completion(self, response: chat.ChatCompletion) -> LenientChatCompletion:
                return super().validate_completion(response)

    assert (await _object_arguments_agent(BothModel)[0].run('Which city?')).output == 'Done!'


async def test_deprecated_hook_overrides_can_call_the_parent_by_the_old_name(allow_model_requests: None) -> None:
    """An override of an old name that wraps the parent's by that name reaches the parent's public hook."""
    with pytest.warns(PydanticAIDeprecationWarning) as warned:

        class OldWrappingModel(_RepairingModel):
            def _validate_completion(self, response: chat.ChatCompletion) -> LenientChatCompletion:  # pyright: ignore[reportIncompatibleMethodOverride]
                return super()._validate_completion(response)  # pyright: ignore[reportAttributeAccessIssue,reportUnknownMemberType,reportUnknownVariableType]

        class OldWrappingStreamedResponse(_RepairingStreamedResponse):
            async def _validate_response(self) -> AsyncIterable[ChatCompletionChunk]:  # pyright: ignore[reportIncompatibleMethodOverride]
                async for chunk in super()._validate_response():  # pyright: ignore[reportAttributeAccessIssue,reportUnknownMemberType,reportUnknownVariableType]
                    yield chunk  # pyright: ignore[reportUnknownArgumentType]

        class OldWrappingStreamModel(OpenAIChatModel):
            @property
            def _streamed_response_cls(self) -> type[OpenAIStreamedResponse]:  # pyright: ignore[reportIncompatibleMethodOverride]
                assert super()._streamed_response_cls is OpenAIStreamedResponse  # pyright: ignore[reportAttributeAccessIssue,reportUnknownMemberType]
                return OldWrappingStreamedResponse

    # The warning points at the `class` statement, not at the machinery that creates the class.
    assert {warning.filename for warning in warned} == {__file__}

    assert (await _object_arguments_agent(OldWrappingModel)[0].run('Which city?')).output == 'Done!'
    async with _object_arguments_agent(OldWrappingStreamModel)[0].run_stream('Which city?') as stream:
        assert await stream.get_output() == 'Done!'


async def test_deprecated_hook_override_on_a_built_in_subclass_reaches_its_hook(allow_model_requests: None) -> None:
    """An old-name override on a subclass of a built-in model wraps that model's own public hook, not the base's."""
    with pytest.warns(PydanticAIDeprecationWarning):

        class OldOpenRouterModel(OpenRouterModel):
            def _validate_completion(self, response: chat.ChatCompletion) -> LenientChatCompletion:  # pyright: ignore[reportIncompatibleMethodOverride]
                validated = super()._validate_completion(response)  # pyright: ignore[reportAttributeAccessIssue,reportUnknownMemberType,reportUnknownVariableType]
                assert validated is not None
                validated_types.append(type(validated).__name__)  # pyright: ignore[reportUnknownArgumentType]
                return validated  # pyright: ignore[reportUnknownVariableType]

    validated_types: list[str] = []
    message = {'role': 'assistant', 'content': 'Done!'}
    body = {
        'id': 'gen-1',
        'object': 'chat.completion',
        'provider': 'OpenAI',
        'created': 0,
        'model': 'test-model',
        'choices': [{'index': 0, 'message': message, 'finish_reason': 'stop'}],
    }
    client = AsyncOpenAI(
        api_key='test',
        base_url='http://test/v1',
        http_client=httpx2.AsyncClient(transport=httpx2.MockTransport(lambda _: httpx2.Response(200, json=body))),
    )
    model = OldOpenRouterModel('openai/gpt-5.2', provider=OpenRouterProvider(openai_client=client))
    result = await Agent(model).run('Hello')
    assert result.output == 'Done!'
    assert validated_types == ['_OpenRouterChatCompletion']
