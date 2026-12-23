"""Tests for the models Sarvam AI serves, recorded against `api.sarvam.ai`.

Each test pins facts `SarvamProvider.model_profile` encodes: the recordings show Sarvam accepting the request the
profile shapes, and `request_capture` shows the profile actually shaped it.
"""

from __future__ import annotations as _annotations

import pytest
from inline_snapshot import snapshot
from pydantic import BaseModel, JsonValue

from pydantic_ai import (
    Agent,
    AgentRunResultEvent,
    BinaryContent,
    Embedder,
    ModelAuthenticationError,
    ModelHTTPError,
    ModelSettings,
    NativeOutput,
    PromptedOutput,
    RunUsage,
    ToolOutput,
)
from pydantic_ai.messages import ModelResponse, ThinkingPart
from pydantic_ai.settings import ThinkingLevel

from ..conftest import RequestCapture, try_import

with try_import() as imports_successful:
    from pydantic_ai.embeddings.openai import OpenAIEmbeddingModel
    from pydantic_ai.models.openai import OpenAIChatModel
    from pydantic_ai.providers.sarvam import SarvamProvider

pytestmark = [
    pytest.mark.skipif(not imports_successful(), reason='openai not installed'),
    pytest.mark.vcr,
]

# Most of these models reason before they answer, so recordings need longer than httpx's 5 second default.
_TIMEOUT = 120

_REASONING_MODELS = ['deepseekv4.1-flash-1214', 'glm5.3', 'glm5.3-flash', 'qwen38-27b', 'sarvam-105b']


def _model(model_name: str, sarvam_api_key: str, request_capture: RequestCapture) -> OpenAIChatModel:
    provider = SarvamProvider(api_key=sarvam_api_key, http_client=request_capture.http_client(timeout=_TIMEOUT))
    return OpenAIChatModel(model_name, provider=provider)


def _thinks(response: ModelResponse) -> bool:
    return any(isinstance(part, ThinkingPart) and part.content for part in response.parts)


class Item(BaseModel):
    name: str
    quantity: int


class Order(BaseModel):
    item: Item


class Answer(BaseModel):
    answer: int


class Cheapest(BaseModel):
    fruit: str
    price: int


@pytest.mark.parametrize(
    'model_name',
    [
        'deepseekv4.1-flash-1017',
        'deepseekv4.1-flash-1017-interactive',
        'deepseekv4.1-flash-1214',
        'gemma4',
        'glm5.3',
        'glm5.3-flash',
        'qwen38-27b',
        'sarvam-105b',
        'sarvam-105b-conversations',
    ],
)
async def test_sarvam_streamed_tool_call(
    allow_model_requests: None, sarvam_api_key: str, request_capture: RequestCapture, model_name: str
):
    """Every model calls a tool in a streamed run, and its reasoning is sent back with the tool call.

    The tool takes a nested model, which Gemma and Qwen need inlined: behind a `$ref`, they write it as a string. GLM's
    is inlined too, as it is on every gateway.
    """
    agent = Agent(_model(model_name, sarvam_api_key, request_capture))
    quantities: list[int] = []

    @agent.tool_plain
    def save_order(item: Item, customer: str) -> str:
        """Save an order."""
        quantities.append(item.quantity)
        return 'Saved as order 81.'

    async with agent.run_stream_events('Save an order of 3 mangoes for Asha, then tell me the order number.') as events:
        *_, last_event = [event async for event in events]

    assert isinstance(last_event, AgentRunResultEvent)
    result = last_event.result
    assert '81' in result.output
    assert quantities == [3]

    first_request, second_request = request_capture.bodies('/chat/completions')
    inlined = model_name.startswith(('gemma4', 'glm5.3', 'qwen38'))
    assert ('$ref' not in str(first_request['tools'])) is inlined

    [call] = _assistant_messages(second_request)
    first_response = result.all_messages()[1]
    assert isinstance(first_response, ModelResponse)
    assert bool(call.get('tool_calls'))
    # Qwen streams its reasoning as `reasoning`, the others as `reasoning_content`. Each is sent back as it came.
    field = 'reasoning' if model_name == 'qwen38-27b' else 'reasoning_content'
    assert bool(call.get(field)) is _thinks(first_response)


def _assistant_messages(body: dict[str, JsonValue]) -> list[dict[str, JsonValue]]:
    messages = body['messages']
    assert isinstance(messages, list)
    return [message for message in messages if isinstance(message, dict) and message['role'] == 'assistant']


@pytest.mark.parametrize(
    ('model_name', 'thinking', 'effort', 'thinks'),
    [
        # GLM can't turn reasoning off, so it gets its lowest effort. `none` and `medium` are a 400.
        pytest.param('glm5.3', False, 'low', None, id='glm-off'),
        pytest.param('glm5.3', 'medium', 'high', True, id='glm-medium'),
        pytest.param('glm5.3-flash', 'max', 'max', True, id='glm-flash-max'),
        pytest.param('deepseekv4.1-flash-1214', False, 'none', False, id='deepseek-off'),
        pytest.param('deepseekv4.1-flash-1214', 'max', 'max', True, id='deepseek-max'),
        # Gemma only reasons when asked to.
        pytest.param('gemma4', None, None, False, id='gemma-default'),
        pytest.param('gemma4', 'high', 'high', True, id='gemma-high'),
        pytest.param('qwen38-27b', False, 'none', False, id='qwen-off'),
        pytest.param('qwen38-27b', 'high', 'high', True, id='qwen-high'),
        pytest.param('sarvam-105b', False, 'none', False, id='sarvam-off'),
        pytest.param('sarvam-105b', 'medium', 'medium', True, id='sarvam-medium'),
        pytest.param('sarvam-105b', 'max', 'high', True, id='sarvam-max'),
        # Never reasons, so the setting isn't sent.
        pytest.param('sarvam-105b-conversations', 'high', None, False, id='conversations-high'),
    ],
)
async def test_sarvam_thinking(
    allow_model_requests: None,
    sarvam_api_key: str,
    request_capture: RequestCapture,
    model_name: str,
    thinking: ThinkingLevel | None,
    effort: str | None,
    thinks: bool | None,
):
    """`thinking` is sent as an effort the model accepts. `thinks` is `None` where the model may or may not reason."""
    agent = Agent(_model(model_name, sarvam_api_key, request_capture))
    settings = ModelSettings() if thinking is None else ModelSettings(thinking=thinking)

    result = await agent.run('What is 17 * 23? Reply with just the number.', model_settings=settings)
    assert '391' in result.output
    assert request_capture.body('/chat/completions').get('reasoning_effort') == effort
    if thinks is not None:
        assert _thinks(result.response) is thinks


@pytest.mark.parametrize('model_name', ['qwen38-27b', 'sarvam-105b'])
async def test_sarvam_structured_output_keeps_reasoning(
    allow_model_requests: None, sarvam_api_key: str, request_capture: RequestCapture, model_name: str
):
    """A structured `output_type` is prompted for, with nothing in the request that stops the model from reasoning.

    With a `response_format` or a forced tool call, these models answer without reasoning, usually wrongly.
    """
    agent = Agent(_model(model_name, sarvam_api_key, request_capture), output_type=Answer)

    result = await agent.run(
        'I had 23 apples, used 20, bought 6 more, then doubled them and gave away 5. How many now?'
    )
    assert result.output == snapshot(Answer(answer=13))
    assert _thinks(result.response)
    assert sorted(request_capture.body('/chat/completions')) == snapshot(['messages', 'model', 'stream'])


@pytest.mark.parametrize('model_name', ['qwen38-27b', 'sarvam-105b'])
async def test_sarvam_tool_output_is_forced_only_without_thinking(
    allow_model_requests: None, sarvam_api_key: str, request_capture: RequestCapture, model_name: str
):
    """Tool Output offers the output tool with `tool_choice='auto'` while the model reasons, and forces it otherwise.

    These models reason by default, so a request without a `thinking` setting isn't forced either.
    """
    agent = Agent(_model(model_name, sarvam_api_key, request_capture), output_type=ToolOutput(Order))

    for settings in (ModelSettings(), ModelSettings(thinking='high'), ModelSettings(thinking=False)):
        result = await agent.run('Order 3 mangoes.', model_settings=settings)
        assert result.output.item.quantity == 3
    assert [body['tool_choice'] for body in request_capture.bodies('/chat/completions')] == ['auto', 'auto', 'required']


@pytest.mark.parametrize(
    ('model_name', 'tool_choice'),
    [
        ('deepseekv4.1-flash-1214', 'required'),
        ('glm5.3', 'required'),
        ('gemma4', 'auto'),
        ('sarvam-105b-conversations', 'auto'),
    ],
)
async def test_sarvam_structured_output_after_several_steps(
    allow_model_requests: None,
    sarvam_api_key: str,
    request_capture: RequestCapture,
    model_name: str,
    tool_choice: str,
):
    """The other models default to Tool Output, and get from function tools to the output tool.

    Forced to call a tool on every step, `gemma4` keeps calling function tools instead, and `sarvam-105b-conversations`
    sometimes does.
    """
    agent = Agent(_model(model_name, sarvam_api_key, request_capture), output_type=Cheapest)

    @agent.tool_plain
    def get_price(fruit: str) -> int:
        """Get the price of one fruit, by its singular lowercase name."""
        return {'mango': 80, 'banana': 6, 'kiwi': 35}[fruit]

    result = await agent.run('Look up the prices of mango, banana and kiwi. Which is the cheapest?')
    assert result.output == snapshot(Cheapest(fruit='banana', price=6))
    assert all(body['tool_choice'] == tool_choice for body in request_capture.bodies('/chat/completions'))


@pytest.mark.parametrize('model_name', [*_REASONING_MODELS, 'gemma4', 'sarvam-105b-conversations'])
async def test_sarvam_native_output(
    allow_model_requests: None, sarvam_api_key: str, request_capture: RequestCapture, model_name: str
):
    """Every family accepts a strict JSON schema and answers with JSON that matches it."""
    agent = Agent(_model(model_name, sarvam_api_key, request_capture), output_type=NativeOutput(Order))

    result = await agent.run('Order 3 mangoes.')
    assert isinstance(result.output, Order)
    response_format = request_capture.body('/chat/completions')['response_format']
    assert isinstance(response_format, dict)
    assert response_format['type'] == 'json_schema'
    json_schema = response_format['json_schema']
    assert isinstance(json_schema, dict)
    assert json_schema['strict'] is True


async def test_sarvam_prompted_output_uses_json_mode(
    allow_model_requests: None, sarvam_api_key: str, request_capture: RequestCapture
):
    """Prompted Output asks for a JSON object, except on the models where that would stop the reasoning."""
    agent = Agent(_model('gemma4', sarvam_api_key, request_capture), output_type=PromptedOutput(Order))

    result = await agent.run('Order 3 mangoes.')
    assert result.output.item.quantity == 3
    assert request_capture.body('/chat/completions')['response_format'] == {'type': 'json_object'}


@pytest.mark.parametrize('model_name', ['deepseekv4.1-flash-1214', 'gemma4', 'glm5.3-flash', 'qwen38-27b'])
async def test_sarvam_image_input(
    allow_model_requests: None,
    sarvam_api_key: str,
    request_capture: RequestCapture,
    image_content: BinaryContent,
    model_name: str,
):
    """Images are sent as base64 data URIs, the only form Sarvam accepts."""
    agent = Agent(_model(model_name, sarvam_api_key, request_capture))

    result = await agent.run(['Which fruit is this? Reply with one word.', image_content])
    assert 'kiwi' in result.output.lower()


async def test_sarvam_image_returned_to_text_only_model(
    allow_model_requests: None, sarvam_api_key: str, request_capture: RequestCapture, image_content: BinaryContent
):
    """`glm5.3` rejects images, so one a tool returns is replaced by a note instead of failing the request."""
    agent = Agent(_model('glm5.3', sarvam_api_key, request_capture))

    @agent.tool_plain
    def get_photo() -> BinaryContent:
        """Take a photo."""
        return image_content

    result = await agent.run('Call get_photo once, then reply with exactly: DONE')
    assert 'DONE' in result.output
    assert 'image_url' not in str(request_capture.bodies('/chat/completions')[-1])


async def test_sarvam_drops_logit_bias(
    allow_model_requests: None, sarvam_api_key: str, request_capture: RequestCapture
):
    """Sarvam answers `logit_bias` with a 400 on every model, so it isn't sent."""
    agent = Agent(_model('gemma4', sarvam_api_key, request_capture))

    result = await agent.run(
        'Reply with exactly: OK', model_settings=ModelSettings(logit_bias={'5': 1}, temperature=0.2)
    )
    assert result.output == snapshot('OK')
    assert sorted(request_capture.body('/chat/completions')) == snapshot(['messages', 'model', 'stream', 'temperature'])


async def test_sarvam_streamed_usage(allow_model_requests: None, sarvam_api_key: str, request_capture: RequestCapture):
    """A stream reports its usage, reasoning included, once."""
    agent = Agent(_model('sarvam-105b', sarvam_api_key, request_capture))

    async with agent.run_stream('Count from 1 to 5, separated by commas.') as result:
        chunks = [chunk async for chunk in result.stream_text(delta=True)]
    assert ''.join(chunks) == snapshot('1, 2, 3, 4, 5')
    assert result.usage == snapshot(
        RunUsage(
            details={'reasoning_tokens': 578},
            requests=1,
            output_reasoning_tokens=578,
            input_tokens=22,
            output_tokens=594,
        )
    )


async def test_sarvam_embeddings(allow_model_requests: None, sarvam_api_key: str, request_capture: RequestCapture):
    """The provider serves Sarvam's embedding model too, on the same base URL and key."""
    provider = SarvamProvider(api_key=sarvam_api_key, http_client=request_capture.http_client(timeout=_TIMEOUT))
    embedder = Embedder(OpenAIEmbeddingModel('embeddinggemma-2', provider=provider))

    result = await embedder.embed_query('task: search result | query: when do I get my money back?')
    assert request_capture.body('/embeddings')['model'] == 'embeddinggemma-2'
    assert len(result.embeddings[0]) == 768
    assert result.usage.input_tokens == snapshot(17)


async def test_sarvam_rejected_api_key(allow_model_requests: None, request_capture: RequestCapture):
    """Sarvam rejects a key with a 403, where most APIs use a 401."""
    agent = Agent(_model('sarvam-105b', 'not-a-key', request_capture))

    with pytest.raises(ModelAuthenticationError) as exc_info:
        await agent.run('Hello')
    assert isinstance(exc_info.value, ModelHTTPError)
    assert exc_info.value.status_code == 403
