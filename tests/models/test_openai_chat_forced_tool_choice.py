"""How `OpenAIChatModel` treats an OpenAI-compatible API that only accepts `tool_choice='auto'`, like Meta's Model API."""

from __future__ import annotations as _annotations

import json
from typing import Any

import httpx2
import pytest
from pydantic import BaseModel

from pydantic_ai import Agent, ModelFeatureUnsupportedError, ModelHTTPError, ToolOutput
from pydantic_ai.capabilities import ModelFallback
from pydantic_ai.models.test import TestModel

from ..conftest import try_import

with try_import() as imports_successful:
    from openai import AsyncOpenAI

    from pydantic_ai.models.openai import OpenAIChatModel
    from pydantic_ai.providers.openai import OpenAIProvider

pytestmark = pytest.mark.skipif(not imports_successful(), reason='openai not installed')


class Fruit(BaseModel):
    name: str


class AutoOnlyApi:
    """A mock Chat Completions API that rejects any forced `tool_choice` with Meta's message, and answers `'auto'`.

    It calls `get_weather` until the conversation has its result, then `final_result` (the output tool).
    """

    def __init__(self, rejection_message: str = 'only "auto" is supported for tool_choice') -> None:
        self.bodies: list[dict[str, Any]] = []
        self.rejection_message = rejection_message

    def handle(self, request: httpx2.Request) -> httpx2.Response:
        body = json.loads(request.content)
        self.bodies.append(body)
        if body.get('tool_choice') not in (None, 'auto', 'none'):
            error = {'message': self.rejection_message, 'type': 'invalid_request_error', 'code': None}
            return httpx2.Response(400, json={'error': error})
        if any(message['role'] == 'tool' for message in body['messages']):
            name, arguments = 'final_result', {'name': 'apple'}
        else:
            name, arguments = 'get_weather', {}
        function = {'name': name, 'arguments': json.dumps(arguments)}
        envelope = {'id': 'c', 'created': 0, 'model': 'm'}
        if not body.get('stream'):
            tool_call = {'id': 'call_1', 'type': 'function', 'function': function}
            message = {'role': 'assistant', 'content': None, 'tool_calls': [tool_call]}
            choice = {'index': 0, 'message': message, 'finish_reason': 'tool_calls'}
            return httpx2.Response(200, json={**envelope, 'object': 'chat.completion', 'choices': [choice]})
        tool_call = {'index': 0, 'id': 'call_1', 'type': 'function', 'function': function}
        chunks: list[dict[str, Any]] = [
            {'choices': [{'index': 0, 'delta': {'role': 'assistant', 'tool_calls': [tool_call]}}]},
            {'choices': [{'index': 0, 'delta': {}, 'finish_reason': 'tool_calls'}]},
        ]
        events = [f'data: {json.dumps({**envelope, "object": "chat.completion.chunk", **c})}\n\n' for c in chunks]
        return httpx2.Response(
            200, content=''.join([*events, 'data: [DONE]\n\n']), headers={'content-type': 'text/event-stream'}
        )

    def model(self) -> OpenAIChatModel:
        client = AsyncOpenAI(
            api_key='test',
            base_url='https://example.com/v1',
            http_client=httpx2.AsyncClient(transport=httpx2.MockTransport(self.handle)),
        )
        return OpenAIChatModel('llama-4', provider=OpenAIProvider(openai_client=client))

    @property
    def tool_choices(self) -> list[Any]:
        return [body.get('tool_choice') for body in self.bodies]


def _weather_agent(model: OpenAIChatModel, **kwargs: Any) -> Agent[None, Fruit]:
    agent = Agent(model, output_type=ToolOutput(Fruit), **kwargs)

    @agent.tool_plain
    def get_weather() -> str:
        return 'sunny'

    return agent


async def test_rejected_user_forced_tool_choice_is_feature_unsupported(allow_model_requests: None) -> None:
    """A 400 for a `tool_choice` the user forced is a `ModelFeatureUnsupportedError`, and the request isn't sent again."""
    api = AutoOnlyApi()
    agent = _weather_agent(api.model(), model_settings=lambda ctx: {'tool_choice': 'required'})

    with pytest.raises(ModelFeatureUnsupportedError) as exc_info:
        await agent.run('Weather?')

    assert exc_info.value.feature == 'tool_choice'
    assert isinstance(exc_info.value, ModelHTTPError)
    assert exc_info.value.status_code == 400
    assert api.tool_choices == ['required']


async def test_rejected_user_forced_tool_choice_falls_back(allow_model_requests: None) -> None:
    """`ModelFallback` moves on to the next model when the API rejects a `tool_choice` the user forced."""
    api = AutoOnlyApi()
    agent = _weather_agent(
        api.model(), model_settings=lambda ctx: {'tool_choice': 'required'}, capabilities=[ModelFallback(TestModel())]
    )

    result = await agent.run('Weather?')

    assert result.output == Fruit(name='a')
    # The primary model is asked again for each step of the run, and rejects the forcing each time.
    assert api.tool_choices == ['required', 'required']


@pytest.mark.parametrize('stream', [False, True], ids=['complete', 'stream'])
async def test_rejected_output_tool_forcing_is_sent_again_with_auto(allow_model_requests: None, stream: bool) -> None:
    """A 400 for the forcing Pydantic AI resolved itself is sent again with `'auto'`, and so are the run's later requests."""
    api = AutoOnlyApi()
    agent = _weather_agent(api.model())

    if stream:
        async with agent.run_stream('Weather?') as streamed:
            output = await streamed.get_output()
    else:
        output = (await agent.run('Weather?')).output

    assert output == Fruit(name='apple')
    # The forced first request is rejected and sent again; the second step of the run isn't forced to begin with.
    assert api.tool_choices == ['required', 'auto', 'auto']


async def test_rejected_unrelated_400_is_not_sent_again(allow_model_requests: None) -> None:
    """A 400 that doesn't name `tool_choice` stays a plain request rejection."""
    api = AutoOnlyApi(rejection_message='Invalid value for `temperature`')
    agent = _weather_agent(api.model())

    with pytest.raises(ModelHTTPError) as exc_info:
        await agent.run('Weather?')

    assert not isinstance(exc_info.value, ModelFeatureUnsupportedError)
    assert api.tool_choices == ['required']
