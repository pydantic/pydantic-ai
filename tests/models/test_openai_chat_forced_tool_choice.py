"""How `OpenAIChatModel` treats an OpenAI-compatible API that only accepts `tool_choice='auto'`, like Meta's Model API."""

from __future__ import annotations as _annotations

import json
import pickle
from typing import Any

import httpx2
import pytest
from inline_snapshot import snapshot
from pydantic import BaseModel

from pydantic_ai import (
    Agent,
    ModelFeatureUnsupportedError,
    ModelHTTPError,
    OutputRetriesExceeded,
    RunContext,
    ToolOutput,
)
from pydantic_ai.capabilities import ModelFallback
from pydantic_ai.exceptions import ModelContextWindowExceededError
from pydantic_ai.messages import ModelRequest, UserPromptPart
from pydantic_ai.models import ModelRequestParameters
from pydantic_ai.models.test import TestModel
from pydantic_ai.settings import ModelSettings, ToolOrOutput
from pydantic_ai.tools import ToolDefinition

from ..conftest import retrying_client, try_import

with try_import() as imports_successful:
    from openai import AsyncOpenAI
    from openai.types.chat import ChatCompletionToolChoiceOptionParam

    from pydantic_ai.models.openai import OpenAIChatModel, OpenAIResponsesModel
    from pydantic_ai.models.openai._chat_model import _forces_a_tool_call  # pyright: ignore[reportPrivateUsage]
    from pydantic_ai.profiles.openai import OpenAIModelProfile
    from pydantic_ai.providers.openai import OpenAIProvider

pytestmark = pytest.mark.skipif(not imports_successful(), reason='openai not installed')

with try_import() as tenacity_available:
    import tenacity  # noqa: F401  # pyright: ignore[reportUnusedImport]


class Fruit(BaseModel):
    name: str


class AutoOnlyApi:
    """A mock Chat Completions API that rejects any forced `tool_choice` with Meta's message, and answers `'auto'`.

    It stands in for a cassette because no provider we can record from rejects forcing on demand.

    It calls `get_weather` until the conversation has its result, then `final_result` (the output tool).
    """

    def __init__(
        self,
        rejection_message: str = 'only "auto" is supported for tool_choice',
        *,
        status_code: int = 400,
        accepts_allowed_tools_in_auto_mode: bool = False,
        param: str | None = None,
        fails_with_server_error_after_tool_result: bool = False,
    ) -> None:
        self.bodies: list[dict[str, Any]] = []
        self.rejection_message = rejection_message
        self.status_code = status_code
        self.accepts_allowed_tools_in_auto_mode = accepts_allowed_tools_in_auto_mode
        self.param = param
        self.fails_with_server_error_after_tool_result = fails_with_server_error_after_tool_result

    def _accepts(self, tool_choice: Any) -> bool:
        if tool_choice in (None, 'auto', 'none'):
            return True
        return self.accepts_allowed_tools_in_auto_mode and tool_choice['allowed_tools']['mode'] == 'auto'

    def handle(self, request: httpx2.Request) -> httpx2.Response:
        body = json.loads(request.content)
        self.bodies.append(body)
        if self.fails_with_server_error_after_tool_result and any(m['role'] == 'tool' for m in body['messages']):
            return httpx2.Response(500, json={'error': {'message': 'boom', 'type': 'server_error', 'code': None}})
        if not self._accepts(body.get('tool_choice')):
            error = {
                'message': self.rejection_message,
                'type': 'invalid_request_error',
                'param': self.param,
                'code': None,
            }
            return httpx2.Response(self.status_code, json={'error': error})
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

    def model(
        self, profile: OpenAIModelProfile | None = None, *, http_client: httpx2.AsyncClient | None = None
    ) -> OpenAIChatModel:
        client = AsyncOpenAI(
            api_key='test',
            base_url='https://example.com/v1',
            max_retries=0,
            http_client=http_client or httpx2.AsyncClient(transport=httpx2.MockTransport(self.handle)),
        )
        return OpenAIChatModel('llama-4', provider=OpenAIProvider(openai_client=client), profile=profile)

    @property
    def tool_choices(self) -> list[Any]:
        return [body.get('tool_choice') for body in self.bodies]


class TextToolCallsApi(AutoOnlyApi):
    """An `AutoOnlyApi` whose `'auto'` answer is a tool call written as text."""

    def handle(self, request: httpx2.Request) -> httpx2.Response:
        response = super().handle(request)
        if response.status_code != 200:
            return response
        content = '[{"name": "get_weather", "parameters": {}}]'
        choice = {'index': 0, 'message': {'role': 'assistant', 'content': content}, 'finish_reason': 'stop'}
        return httpx2.Response(
            200, json={'id': 'c', 'created': 0, 'model': 'm', 'object': 'chat.completion', 'choices': [choice]}
        )


def _force_a_tool_call(ctx: RunContext[None]) -> ModelSettings:
    return {'tool_choice': 'required'}


def _weather_agent(model: OpenAIChatModel, **kwargs: Any) -> Agent[None, Fruit]:
    agent = Agent(model, output_type=ToolOutput(Fruit), **kwargs)

    @agent.tool_plain
    def get_weather() -> str:
        return 'sunny'

    return agent


async def test_rejected_user_forced_tool_choice_is_feature_unsupported(allow_model_requests: None) -> None:
    """A 400 for a `tool_choice` the user forced is a `ModelFeatureUnsupportedError`, and the request isn't sent again."""
    api = AutoOnlyApi()
    agent = _weather_agent(api.model(), model_settings=_force_a_tool_call)

    with pytest.raises(ModelFeatureUnsupportedError) as exc_info:
        await agent.run('Weather?')

    assert exc_info.value.feature == 'tool_choice'
    assert isinstance(exc_info.value, ModelHTTPError)
    assert exc_info.value.status_code == 400
    assert api.tool_choices == ['required']
    # It survives pickling, as a durable engine stores it, with its feature.
    restored = pickle.loads(pickle.dumps(exc_info.value))
    assert isinstance(restored, ModelFeatureUnsupportedError) and isinstance(restored, ModelHTTPError)
    assert (restored.feature, restored.status_code, restored.body) == ('tool_choice', 400, exc_info.value.body)


async def test_a_remembered_downgrade_does_not_unforce_a_later_explicit_tool_choice(allow_model_requests: None) -> None:
    """Once the run has unforced its own forcing for this API, a step whose settings force explicitly is still forced.

    The first step's output-tool forcing is rejected and sent again as `'auto'`; the second step's settings force a
    tool call themselves, so it goes out forced and its rejection is the user's `ModelFeatureUnsupportedError`.
    """

    def force_from_the_second_step(ctx: RunContext[None]) -> ModelSettings:
        return {'tool_choice': 'required'} if ctx.run_step > 1 else {}

    api = AutoOnlyApi()
    agent = _weather_agent(api.model(), model_settings=force_from_the_second_step)

    with pytest.raises(ModelFeatureUnsupportedError) as exc_info:
        await agent.run('Weather?')

    assert exc_info.value.feature == 'tool_choice'
    assert api.tool_choices == ['required', 'auto', 'required']


async def test_rejected_user_forced_tool_choice_falls_back(allow_model_requests: None) -> None:
    """`ModelFallback` moves on to the next model when the API rejects a `tool_choice` the user forced."""
    api = AutoOnlyApi()
    agent = _weather_agent(api.model(), model_settings=_force_a_tool_call, capabilities=[ModelFallback(TestModel())])

    result = await agent.run('Weather?')

    assert result.output == Fruit(name='a')
    assert result.response.model_name == 'test'
    # `ModelFallback` starts each step of the run from the primary model, which rejects the forcing each time.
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
    # The forced first request is rejected and sent again with `'auto'`. The second step would force the output tool
    # again, as every step of a `ToolOutput` run does, but the run carries the downgrade forward, so it is sent as
    # `'auto'` too instead of being rejected a second time.
    assert api.tool_choices == ['required', 'auto', 'auto']


async def test_rejected_allowed_tools_forcing_is_sent_again_in_auto_mode(allow_model_requests: None) -> None:
    """An `allowed_tools` choice Pydantic AI forced for the output tool is sent again in `auto` mode, keeping its tools."""
    api = AutoOnlyApi(accepts_allowed_tools_in_auto_mode=True)
    model = api.model(OpenAIModelProfile(openai_chat_supports_allowed_tools=True))
    agent = _weather_agent(model, model_settings={'tool_choice': ToolOrOutput(function_tools=['get_weather'])})

    @agent.tool_plain
    def get_time() -> str:
        return 'noon'  # pragma: no cover

    result = await agent.run('Weather?')

    assert result.output == Fruit(name='apple')
    modes = [choice['allowed_tools']['mode'] for choice in api.tool_choices]
    tools = [
        sorted(tool['function']['name'] for tool in choice['allowed_tools']['tools']) for choice in api.tool_choices
    ]
    assert modes == ['required', 'auto', 'auto']
    assert tools == [['final_result', 'get_weather']] * 3


@pytest.mark.skipif(not tenacity_available(), reason='tenacity not installed')
async def test_rejected_forcing_through_a_retrying_transport_is_feature_unsupported(
    allow_model_requests: None,
) -> None:
    """A 400 a retrying transport gave up on, which `openai` lets through as a raw `httpx2.HTTPStatusError`, is classified too."""
    api = AutoOnlyApi()
    model = api.model(http_client=retrying_client(api.handle))
    params = ModelRequestParameters(
        output_mode='tool',
        allow_text_output=False,
        output_tools=[ToolDefinition(name='final_result', parameters_json_schema={'type': 'object'})],
    )

    with pytest.raises(ModelFeatureUnsupportedError) as exc_info:
        await model.request([ModelRequest(parts=[UserPromptPart('Weather?')])], {'max_retries': 0}, params)

    assert exc_info.value.feature == 'tool_choice'
    assert isinstance(exc_info.value.__cause__, httpx2.HTTPStatusError)
    assert api.tool_choices == ['required'] * 3


async def test_rejected_allowed_tools_forcing_is_sent_again_unforced_without_allowed_tools_support(
    allow_model_requests: None,
) -> None:
    """For a model that can't send `allowed_tools`, the retry sends `'auto'` with only the allowed tools."""
    api = AutoOnlyApi()
    model = api.model(OpenAIModelProfile(openai_chat_supports_allowed_tools=False))
    agent = _weather_agent(model, model_settings={'tool_choice': ToolOrOutput(function_tools=['get_weather'])})

    @agent.tool_plain
    def get_time() -> str:
        return 'noon'  # pragma: no cover

    result = await agent.run('Weather?')

    assert result.output == Fruit(name='apple')
    assert api.tool_choices == ['required', 'auto', 'auto']
    tool_names = [sorted(tool['function']['name'] for tool in body['tools']) for body in api.bodies]
    assert tool_names == [['final_result', 'get_weather']] * 3


async def test_rejected_unrelated_400_quoting_tool_choice_is_not_sent_again(allow_model_requests: None) -> None:
    """A 400 that only quotes the request's `tool_choice`, like a gateway policy rejection, stays a plain rejection."""
    api = AutoOnlyApi(rejection_message='Blocked by gateway policy 7 for request {"tool_choice": "required"}')
    agent = _weather_agent(api.model())

    with pytest.raises(ModelHTTPError) as exc_info:
        await agent.run('Weather?')

    assert not isinstance(exc_info.value, ModelFeatureUnsupportedError)
    assert api.tool_choices == ['required']


async def test_rejected_forcing_naming_tool_choice_as_the_param_is_sent_again(allow_model_requests: None) -> None:
    """A 400 whose `param` is `tool_choice` is a rejection of it, whatever its message says."""
    api = AutoOnlyApi(rejection_message='Invalid value', param='tool_choice')
    agent = _weather_agent(api.model())

    result = await agent.run('Weather?')

    assert result.output == Fruit(name='apple')
    assert api.tool_choices == ['required', 'auto', 'auto']


async def test_rejection_of_forcing_is_not_remembered_for_another_api_serving_the_same_model_id(
    allow_model_requests: None,
) -> None:
    """A Responses API fallback with the same model name as the Chat Completions model that rejected forcing is still forced."""
    chat_api = AutoOnlyApi(fails_with_server_error_after_tool_result=True)
    responses_tool_choices: list[Any] = []

    def responses_handler(request: httpx2.Request) -> httpx2.Response:
        responses_tool_choices.append(json.loads(request.content).get('tool_choice'))
        call = {
            'type': 'function_call',
            'id': 'fc_1',
            'call_id': 'call_2',
            'name': 'final_result',
            'arguments': json.dumps({'name': 'apple'}),
            'status': 'completed',
        }
        return httpx2.Response(
            200,
            json={
                'id': 'resp_1',
                'object': 'response',
                'created_at': 0,
                'model': 'llama-4',
                'status': 'completed',
                'output': [call],
                'parallel_tool_calls': True,
                'tool_choice': 'auto',
                'tools': [],
            },
        )

    responses_client = AsyncOpenAI(
        api_key='test',
        base_url='https://example.com/v1',
        http_client=httpx2.AsyncClient(transport=httpx2.MockTransport(responses_handler)),
    )
    responses_model = OpenAIResponsesModel('llama-4', provider=OpenAIProvider(openai_client=responses_client))
    agent = _weather_agent(chat_api.model(), capabilities=[ModelFallback(responses_model)])

    result = await agent.run('Weather?')

    assert result.output == Fruit(name='apple')
    assert chat_api.tool_choices == ['required', 'auto', 'auto']
    assert responses_tool_choices == ['required']


async def test_a_responses_api_rejecting_forcing_is_not_classified_or_sent_again(allow_model_requests: None) -> None:
    """Only `OpenAIChatModel` reads a 400 naming `tool_choice` as a rejected forcing; the Responses API keeps its error.

    Its rejection stays a plain `ModelHTTPError`, and the request isn't sent again with `'auto'`.
    """
    tool_choices: list[Any] = []

    def responses_handler(request: httpx2.Request) -> httpx2.Response:
        tool_choices.append(json.loads(request.content).get('tool_choice'))
        error = {'message': 'only "auto" is supported for tool_choice', 'type': 'invalid_request_error', 'code': None}
        return httpx2.Response(400, json={'error': error})

    client = AsyncOpenAI(
        api_key='test',
        base_url='https://example.com/v1',
        max_retries=0,
        http_client=httpx2.AsyncClient(transport=httpx2.MockTransport(responses_handler)),
    )
    agent = Agent(
        OpenAIResponsesModel('llama-4', provider=OpenAIProvider(openai_client=client)), output_type=ToolOutput(Fruit)
    )

    with pytest.raises(ModelHTTPError) as exc_info:
        await agent.run('Fruit?')

    assert not isinstance(exc_info.value, ModelFeatureUnsupportedError)
    assert exc_info.value.status_code == 400
    assert tool_choices == ['required']


async def test_rejected_unrelated_400_is_not_sent_again(allow_model_requests: None) -> None:
    """A 400 that doesn't name `tool_choice` stays a plain request rejection."""
    api = AutoOnlyApi(rejection_message='Invalid value for `temperature`')
    agent = _weather_agent(api.model())

    with pytest.raises(ModelHTTPError) as exc_info:
        await agent.run('Weather?')

    assert not isinstance(exc_info.value, ModelFeatureUnsupportedError)
    assert api.tool_choices == ['required']


async def test_rejected_context_window_400_naming_tool_choice_is_not_sent_again(allow_model_requests: None) -> None:
    """A context-window 400 keeps its own category even when its message also names `tool_choice`."""
    api = AutoOnlyApi(
        rejection_message="This model's maximum context length is 8 tokens; reduce the length of the messages and tool_choice"
    )
    agent = _weather_agent(api.model())

    with pytest.raises(ModelContextWindowExceededError) as exc_info:
        await agent.run('Weather?')

    assert not isinstance(exc_info.value, ModelFeatureUnsupportedError)
    assert api.tool_choices == ['required']


async def test_rejected_forced_tool_choice_with_a_422_is_not_sent_again(allow_model_requests: None) -> None:
    """Only a 400 rejecting forcing is classified as one: another status naming `tool_choice` keeps its own."""
    api = AutoOnlyApi(status_code=422)
    agent = _weather_agent(api.model())

    with pytest.raises(ModelHTTPError) as exc_info:
        await agent.run('Weather?')

    assert not isinstance(exc_info.value, ModelFeatureUnsupportedError)
    assert exc_info.value.status_code == 422
    assert api.tool_choices == ['required']


async def test_rejected_allowed_tools_choice_in_auto_mode_is_not_feature_unsupported(
    allow_model_requests: None,
) -> None:
    """A 400 naming `tool_choice` for an `allowed_tools` choice in `auto` mode, which forces no call, stays a rejection."""
    api = AutoOnlyApi()
    model = api.model(OpenAIModelProfile(openai_chat_supports_allowed_tools=True))
    agent = Agent(model, model_settings={'tool_choice': ToolOrOutput(function_tools=['get_weather'])})

    @agent.tool_plain
    def get_weather() -> str:
        return 'sunny'  # pragma: no cover

    @agent.tool_plain
    def get_time() -> str:
        return 'noon'  # pragma: no cover

    with pytest.raises(ModelHTTPError) as exc_info:
        await agent.run('Weather?')

    assert not isinstance(exc_info.value, ModelFeatureUnsupportedError)
    assert api.tool_choices == [
        {
            'type': 'allowed_tools',
            'allowed_tools': {'mode': 'auto', 'tools': [{'type': 'function', 'function': {'name': 'get_weather'}}]},
        }
    ]


def test_feature_unsupported_is_not_a_for_category_category() -> None:
    """`ModelHTTPError.for_category` has no `feature` to give a feature rejection, so it refuses the category.

    A unit test rather than a recorded one: `for_category` is a constructor, called without any provider exchange.
    """
    with pytest.raises(TypeError, match='ModelFeatureUnsupportedError is not an error category'):
        ModelHTTPError.for_category(
            ModelFeatureUnsupportedError,
            status_code=400,
            model_name='llama-4',
        )


@pytest.mark.parametrize(
    ('tool_choice', 'forces'),
    [
        pytest.param(None, False, id='unset'),
        pytest.param('auto', False, id='auto'),
        pytest.param('none', False, id='none'),
        pytest.param('required', True, id='required'),
        pytest.param({'type': 'function', 'function': {'name': 'get_weather'}}, True, id='named'),
        pytest.param(
            {'type': 'allowed_tools', 'allowed_tools': {'mode': 'auto', 'tools': []}}, False, id='allowed-auto'
        ),
        pytest.param(
            {'type': 'allowed_tools', 'allowed_tools': {'mode': 'required', 'tools': []}}, True, id='allowed-required'
        ),
    ],
)
def test_which_tool_choices_force_a_call(tool_choice: ChatCompletionToolChoiceOptionParam | None, forces: bool) -> None:
    """Only a `tool_choice` that requires a call is one an API rejecting forcing can be refusing.

    A unit test rather than a recorded one: this is a pure classifier with no provider exchange, and the mock API above
    can't make a run send the unset, `'none'` or named choices while forcing is rejected.
    """
    assert _forces_a_tool_call(tool_choice) is forces


async def test_output_retries_error_leaves_out_forced_tool_choice_once_the_run_stopped_forcing(
    allow_model_requests: None,
) -> None:
    """After the run resends its forced request as `'auto'`, the output retries error doesn't call it forced."""
    api = TextToolCallsApi()
    agent = _weather_agent(api.model(), retries={'output': 0})

    with pytest.raises(OutputRetriesExceeded) as exc_info:
        await agent.run('Weather?')

    assert api.tool_choices == ['required', 'auto']
    assert str(exc_info.value) == snapshot(
        "Exceeded maximum output retries (0). The model wrote tool calls as text, so the host may not parse this model's tool-call format."
    )
