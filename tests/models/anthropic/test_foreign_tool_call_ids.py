"""Tool call IDs from other providers that the Claude API rejects are sent as hashes of themselves.

The Claude API requires `tool_use.id`, and so `tool_result.tool_use_id`, to match `^[a-zA-Z0-9_-]+$`. Other
providers' IDs needn't: Gemini's, as an OpenAI-compatible gateway returns them, carry a base64 thought signature
with `+`, `/` and `=`. A history holding one failed every later request with `messages.1.content.0.tool_use.id:
String should match pattern '^[a-zA-Z0-9_-]+$'` (https://github.com/pydantic/pydantic-ai/issues/14062).
`AnthropicModel` turns on `restricts_tool_call_id_characters` for the plain `AsyncAnthropic` client, where they were verified to be rejected.
"""

from __future__ import annotations as _annotations

import re
from collections.abc import Awaitable, Callable
from datetime import timedelta

import pytest

from pydantic_ai import (
    Agent,
    ModelMessage,
    ModelRequest,
    ModelResponse,
    TextPart,
    ToolCallPart,
    ToolReturnPart,
    UserPromptPart,
)
from pydantic_ai.models import Model, ModelRequestParameters
from pydantic_ai.models.fallback import FallbackModel
from pydantic_ai.models.function import AgentInfo, FunctionModel
from pydantic_ai.models.instrumented import InstrumentedModel
from pydantic_ai.models.wrapper import WrapperModel
from pydantic_ai.profiles import ModelProfile

from ..._inline_snapshot import snapshot
from ...conftest import RequestCapture, try_import
from ..conftest import AnthropicModelFactory, content_blocks
from ..test_anthropic import MockAnthropic, completion_message, get_mock_chat_completion_kwargs

with try_import() as imports_successful:
    from anthropic import (
        AsyncAnthropic,
        AsyncAnthropicAWS,
        AsyncAnthropicBedrock,
        AsyncAnthropicBedrockMantle,
        AsyncAnthropicFoundry,
        AsyncAnthropicVertex,
    )
    from anthropic.types.beta import (
        BetaMessageDeltaUsage,
        BetaRawContentBlockDeltaEvent,
        BetaRawContentBlockStartEvent,
        BetaRawContentBlockStopEvent,
        BetaRawMessageDeltaEvent,
        BetaRawMessageStartEvent,
        BetaRawMessageStopEvent,
        BetaRawMessageStreamEvent,
        BetaTextBlock,
        BetaTextDelta,
        BetaUsage,
    )
    from anthropic.types.beta.beta_raw_message_delta_event import Delta

    from pydantic_ai.models.anthropic import AnthropicModel
    from pydantic_ai.providers.anthropic import AnthropicProvider
    from pydantic_ai.providers.gateway import gateway_provider

with try_import() as temporal_imports_successful:
    from pydantic_ai.durable_exec.temporal import _model as temporal_model_module
    from pydantic_ai.durable_exec.temporal._model import TemporalModel

pytestmark = pytest.mark.skipif(not imports_successful(), reason='anthropic not installed')

_GEMINI_GATEWAY_ID = 'call_5076186143709904954__thought__Eo0BCooB+fx/gA=='


@pytest.mark.vcr()
async def test_foreign_tool_call_ids_are_rewritten(
    allow_model_requests: None, anthropic_model: AnthropicModelFactory, request_capture: RequestCapture
):
    """A history with a Gemini ID from a gateway, an OpenAI ID and an Anthropic ID continues on Claude.

    The Gemini ID goes out as a hash on its call and its result, and the other two pass through unchanged. The
    rewrite is a function of the history, so a second request over the same history sends the same bytes, and the
    stored history keeps its original IDs.
    """
    agent = Agent(anthropic_model('claude-haiku-5-5', capture=True))

    @agent.tool_plain
    def get_weather(city: str) -> str:
        return f'Sunny in {city}.'  # pragma: no cover

    tool_call_ids = [_GEMINI_GATEWAY_ID, 'call_abc123def456ghi789jkl012', 'toolu_01A09q90qw90lq917835lq9']
    history: list[ModelMessage] = [
        ModelRequest(parts=[UserPromptPart(content='What is the weather in Paris, London and Berlin?')]),
        ModelResponse(
            parts=[
                ToolCallPart('get_weather', {'city': city}, tool_call_id=tool_call_id)
                for city, tool_call_id in zip(['Paris', 'London', 'Berlin'], tool_call_ids)
            ]
        ),
        ModelRequest(
            parts=[
                ToolReturnPart('get_weather', weather, tool_call_id=tool_call_id)
                for weather, tool_call_id in zip(['Sunny, 21C', 'Rainy, 12C', 'Cloudy, 15C'], tool_call_ids)
            ]
        ),
    ]

    prompt = 'Summarize the weather in those three cities in one sentence, without calling tools.'
    first = await agent.run(prompt, message_history=history)
    second = await agent.run(prompt, message_history=history)

    assert first.output and second.output
    first_body, _ = request_capture.bodies('/v1/messages')
    assert [block['id'] for block in content_blocks(first_body, 'tool_use')] == snapshot(
        ['4rEluBOH2YjWvwg4Mr5DPq3t', 'call_abc123def456ghi789jkl012', 'toolu_01A09q90qw90lq917835lq9']
    )
    assert [block['tool_use_id'] for block in content_blocks(first_body, 'tool_result')] == snapshot(
        ['4rEluBOH2YjWvwg4Mr5DPq3t', 'call_abc123def456ghi789jkl012', 'toolu_01A09q90qw90lq917835lq9']
    )
    assert request_capture.raw_bodies[0] == request_capture.raw_bodies[1]
    assert [part.tool_call_id for part in history[1].parts if isinstance(part, ToolCallPart)] == tool_call_ids


_GATEWAY_BASE_URL = 'https://gateway.example.com/proxy'


@pytest.mark.parametrize(
    'build,restricts',
    [
        pytest.param(
            lambda: AnthropicModel('claude-sonnet-5-5', provider=AnthropicProvider(api_key='x')), True, id='api'
        ),
        pytest.param(
            lambda: AnthropicModel(
                'claude-sonnet-5-5',
                provider=AnthropicProvider(
                    anthropic_client=AsyncAnthropicAWS(api_key='x', aws_region='us-east-1', workspace_id='w')
                ),
            ),
            False,
            id='claude-platform-on-aws',
        ),
        pytest.param(
            lambda: AnthropicModel(
                'claude-sonnet-5-5', provider=gateway_provider('anthropic', api_key='x', base_url=_GATEWAY_BASE_URL)
            ),
            True,
            id='gateway',
        ),
        pytest.param(
            lambda: AnthropicModel(
                'claude-sonnet-5-5',
                provider=AnthropicProvider(anthropic_client=AsyncAnthropicBedrock(api_key='x', aws_region='us-east-1')),
            ),
            False,
            id='bedrock',
        ),
        pytest.param(
            lambda: AnthropicModel(
                'claude-sonnet-5-5',
                provider=AnthropicProvider(
                    anthropic_client=AsyncAnthropicBedrockMantle(api_key='x', aws_region='us-east-1')
                ),
            ),
            False,
            id='mantle',
        ),
        pytest.param(
            lambda: AnthropicModel(
                'claude-sonnet-5-5',
                provider=AnthropicProvider(
                    anthropic_client=AsyncAnthropicVertex(project_id='p', region='us-east5', access_token='x')
                ),
            ),
            False,
            id='vertex',
        ),
        pytest.param(
            lambda: AnthropicModel(
                'claude-sonnet-5-5',
                provider=AnthropicProvider(
                    anthropic_client=AsyncAnthropicFoundry(api_key='x', base_url='https://example.com/anthropic')
                ),
            ),
            False,
            id='foundry',
        ),
        pytest.param(
            lambda: AnthropicModel(
                'claude-sonnet-5-5',
                provider=AnthropicProvider(anthropic_client=AsyncAnthropicBedrock(api_key='x', aws_region='us-east-1')),
                profile=ModelProfile(restricts_tool_call_id_characters=True),
            ),
            True,
            id='bedrock-profile-on',
        ),
    ],
)
def test_restricts_tool_call_id_characters_by_client(build: Callable[[], AnthropicModel], restricts: bool) -> None:
    """`restricts_tool_call_id_characters` is on only for the clients where such an ID fails the request.

    A unit test, not a VCR one: it only checks the resolved profile, and most of these clients' endpoints can't be
    recorded here.

    The Claude API's own client, which also serves the Pydantic AI Gateway, rejected the history of
    https://github.com/pydantic/pydantic-ai/issues/14062. Every other client, subclasses included, is unverified and
    keeps the IDs as stored unless the user's `profile=` opts in. Checked on the resolved profile:
    `test_foreign_tool_call_ids_are_rewritten` pins what the flag sends, and
    `test_prepare_messages_fits_tool_call_ids_to_restricted_characters` in `tests/models/test_model.py` which IDs it
    rewrites.
    """
    assert build().profile.get('restricts_tool_call_id_characters', False) is restricts


def test_restricts_tool_call_id_characters_provider_profile_wins() -> None:
    """A provider's own `model_profile()` value wins over the default `AnthropicModel` sets by client class.

    A unit test, not a VCR one: it checks profile resolution alone. `test_foreign_tool_call_ids_are_rewritten` pins
    what each flag value sends.
    """

    class KeepsToolCallIdsProvider(AnthropicProvider):
        @staticmethod
        def model_profile(model_name: str) -> ModelProfile | None:
            return {'restricts_tool_call_id_characters': False}

    model = AnthropicModel('claude-sonnet-5-5', provider=KeepsToolCallIdsProvider(api_key='x'))
    assert model.profile.get('restricts_tool_call_id_characters') is False


GEMINI_TOOL_CALL_ID = 'call_5076186143709904954__thought__Eo0BCooBAWkUfRNz+1fttZAYkE8BYwJhG1k/gPE091hCYqFxkg0A='
ANTHROPIC_TOOL_CALL_ID = 'toolu_01A09q90qw90lq917835lq9'
_REPLY = 'On its way.'


def _history(tool_call_id: str) -> list[ModelMessage]:
    return [
        ModelRequest(parts=[UserPromptPart(content='Is my bus late?')]),
        ModelResponse(
            parts=[ToolCallPart(tool_name='ride_status', args={'ride': 1}, tool_call_id=tool_call_id)],
            model_name='gemini-3.1-flash-lite',
        ),
        ModelRequest(
            parts=[ToolReturnPart(tool_name='ride_status', content={'status': 'late'}, tool_call_id=tool_call_id)]
        ),
        ModelResponse(parts=[TextPart(content='It is 5 minutes late.')], model_name='gemini-3.1-flash-lite'),
    ]


def _text_stream() -> list[BetaRawMessageStreamEvent]:
    message = completion_message([], BetaUsage(input_tokens=5, output_tokens=0))
    return [
        BetaRawMessageStartEvent(type='message_start', message=message),
        BetaRawContentBlockStartEvent(
            type='content_block_start', index=0, content_block=BetaTextBlock(text='', type='text')
        ),
        BetaRawContentBlockDeltaEvent(
            type='content_block_delta', index=0, delta=BetaTextDelta(type='text_delta', text=_REPLY)
        ),
        BetaRawContentBlockStopEvent(type='content_block_stop', index=0),
        BetaRawMessageDeltaEvent(
            type='message_delta',
            delta=Delta(stop_reason='end_turn'),
            usage=BetaMessageDeltaUsage(input_tokens=5, output_tokens=5),
        ),
        BetaRawMessageStopEvent(type='message_stop'),
    ]


async def _sent_tool_ids(history: list[ModelMessage], stream: bool) -> list[str]:
    if stream:
        mock_client = MockAnthropic.create_stream_mock(_text_stream())
    else:
        mock_client = MockAnthropic.create_mock(
            completion_message([BetaTextBlock(text=_REPLY, type='text')], BetaUsage(input_tokens=5, output_tokens=5))
        )
    # `MockAnthropic` isn't a plain `AsyncAnthropic`, so the profile is set as a user of another client would.
    model = AnthropicModel(
        'claude-haiku-5-5',
        provider=AnthropicProvider(anthropic_client=mock_client),
        profile={'restricts_tool_call_id_characters': True},
    )
    agent = Agent(model)

    @agent.tool_plain
    def ride_status(ride: int) -> dict[str, str]:
        raise NotImplementedError  # pragma: no cover

    if stream:
        async with agent.run_stream('And now?', message_history=history) as result:
            assert await result.get_output() == _REPLY
    else:
        assert (await agent.run('And now?', message_history=history)).output == _REPLY
    (kwargs,) = get_mock_chat_completion_kwargs(mock_client)
    return [
        block.get('id') or block['tool_use_id']
        for message in kwargs['messages']
        if isinstance(message['content'], list)
        for block in message['content']
        if block['type'] in ('tool_use', 'tool_result')
    ]


@pytest.mark.parametrize('stream', [False, True])
async def test_foreign_tool_call_id_is_hashed(allow_model_requests: None, stream: bool) -> None:
    """A unit test, not a VCR one: the streamed path needs a mocked event stream the recorded test doesn't cover."""
    history = _history(GEMINI_TOOL_CALL_ID)
    tool_use_id, tool_result_id = await _sent_tool_ids(history, stream)

    assert re.fullmatch(r'[a-zA-Z0-9_-]+', tool_use_id)
    assert tool_result_id == tool_use_id
    # The same history maps to the same request.
    assert await _sent_tool_ids(history, stream) == [tool_use_id, tool_use_id]
    # The history itself keeps the original ID.
    part = history[1].parts[0]
    assert isinstance(part, ToolCallPart)
    assert part.tool_call_id == GEMINI_TOOL_CALL_ID


@pytest.mark.parametrize('stream', [False, True])
async def test_valid_tool_call_id_is_sent_unchanged(allow_model_requests: None, stream: bool) -> None:
    """A unit test, not a VCR one: it covers a valid ID on the streamed and non-streamed paths without recordings."""
    sent = await _sent_tool_ids(_history(ANTHROPIC_TOOL_CALL_ID), stream)
    assert sent == [ANTHROPIC_TOOL_CALL_ID, ANTHROPIC_TOOL_CALL_ID]


def _never_called(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
    raise NotImplementedError  # pragma: no cover


def _suspended_history(pinned_model_id: str | None = None, *, provider_name: str = 'anthropic') -> list[ModelMessage]:
    """A history over a foreign ID that ends in a suspended response, as a `pause_turn` leaves it."""
    return [
        *_history(GEMINI_TOOL_CALL_ID)[:-1],
        ModelResponse(
            parts=[TextPart(content='Checking.')],
            state='suspended',
            provider_name=provider_name,
            metadata={'__pydantic_ai__': {'fallback_model_id': pinned_model_id}} if pinned_model_id else None,
        ),
    ]


def _claude(restricts: bool = True) -> tuple[AnthropicModel, AsyncAnthropic]:
    mock_client = MockAnthropic.create_mock(
        completion_message([BetaTextBlock(text=_REPLY, type='text')], BetaUsage(input_tokens=5, output_tokens=5))
    )
    model = AnthropicModel(
        'claude-haiku-5-5',
        provider=AnthropicProvider(anthropic_client=mock_client),
        profile=ModelProfile(restricts_tool_call_id_characters=restricts),
    )
    return model, mock_client


def _sent_ids(mock_client: AsyncAnthropic) -> list[str]:
    (kwargs,) = get_mock_chat_completion_kwargs(mock_client)
    return [
        block.get('id') or block['tool_use_id']
        for message in kwargs['messages']
        if isinstance(message['content'], list)
        for block in message['content']
        if block['type'] in ('tool_use', 'tool_result')
    ]


WRAPPERS: dict[str, Callable[[AnthropicModel], Model]] = {
    'bare': lambda model: model,
    'wrapper': WrapperModel,
    'instrumented': InstrumentedModel,
    'fallback': lambda model: FallbackModel(FunctionModel(_never_called, model_name='other'), model),
    'wrapper_of_fallback': lambda model: WrapperModel(
        FallbackModel(FunctionModel(_never_called, model_name='other'), model)
    ),
    'instrumented_of_wrapper_of_fallback': lambda model: InstrumentedModel(
        WrapperModel(FallbackModel(FunctionModel(_never_called, model_name='other'), model))
    ),
}


@pytest.mark.parametrize('wrap', WRAPPERS.values(), ids=WRAPPERS.keys())
async def test_foreign_tool_call_id_is_hashed_when_continuing_a_suspended_response(
    allow_model_requests: None, wrap: Callable[[AnthropicModel], Model]
) -> None:
    """A unit test, not a VCR one: a `pause_turn` continuation over a foreign ID needs a mocked client.

    A continuation of a suspended response skips `Model.prepare_messages` unless its history holds instruction
    state or capability parts, so `AnthropicModel` fits the IDs where it maps the history. It reads its own
    profile there, so whatever wraps it (a wrapper, `FallbackModel`, instrumentation) is never asked, and it
    sends the hashes the first request sent.
    """
    model, mock_client = _claude()
    await Agent(wrap(model)).run(None, message_history=_suspended_history(model.model_id))
    assert _sent_ids(mock_client) == await _sent_tool_ids(_history(GEMINI_TOOL_CALL_ID), stream=False)


@pytest.mark.parametrize('wrap', WRAPPERS.values(), ids=WRAPPERS.keys())
async def test_foreign_tool_call_id_is_sent_as_stored_when_continuing_without_the_flag(
    allow_model_requests: None, wrap: Callable[[AnthropicModel], Model]
) -> None:
    """A unit test, not a VCR one: the flag-off side of the continuation, where the history isn't rewritten."""
    model, mock_client = _claude(restricts=False)
    await Agent(wrap(model)).run(None, message_history=_suspended_history(model.model_id))
    assert _sent_ids(mock_client) == [GEMINI_TOOL_CALL_ID, GEMINI_TOOL_CALL_ID]


@pytest.mark.skipif(not temporal_imports_successful(), reason='temporalio not installed')
async def test_foreign_tool_call_id_is_hashed_when_continuing_under_temporal_using_model(
    allow_model_requests: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A unit test, not a VCR one: the agent's default model isn't Anthropic and `using_model()` picks the Claude one.

    The activity runs inline, so the workflow-side checks see the default model and the model call sees Claude.
    """
    model, mock_client = _claude()
    temporal_model = TemporalModel(
        FunctionModel(_never_called, model_name='default'),
        activity_name_prefix='test__foreign_ids',
        activity_config={'start_to_close_timeout': timedelta(seconds=60)},
        deps_type=type(None),
        models={'claude': model},
    )

    async def run_activity_inline(activity: Callable[..., Awaitable[ModelResponse]], args: list[object], **_: object):
        return await activity(*args)

    monkeypatch.setattr(temporal_model_module.workflow, 'in_workflow', lambda: True)
    monkeypatch.setattr(temporal_model_module, 'execute_activity', run_activity_inline)

    with temporal_model.using_model('claude'):
        await Agent(temporal_model).run(None, message_history=_suspended_history())
    assert _sent_ids(mock_client) == await _sent_tool_ids(_history(GEMINI_TOOL_CALL_ID), stream=False)


async def test_foreign_tool_call_id_is_hashed_in_a_direct_request(allow_model_requests: None) -> None:
    """A unit test, not a VCR one: `Model.request` is public and doesn't run `prepare_messages`."""
    model, mock_client = _claude()
    await model.request(_suspended_history()[:-1], None, ModelRequestParameters())
    assert _sent_ids(mock_client) == await _sent_tool_ids(_history(GEMINI_TOOL_CALL_ID), stream=False)


class _FailsWhenPrepared(FunctionModel):
    def prepare_messages(
        self, messages: list[ModelMessage], model_request_parameters: ModelRequestParameters | None = None
    ) -> list[ModelMessage]:
        raise AssertionError('prepare_messages ran')  # pragma: no cover


async def test_another_models_continuation_over_a_foreign_id_is_not_prepared() -> None:
    """A unit test, not a VCR one: a recording can't show `prepare_messages` not running, so the model raises if it does.

    A model without the flag resumes a suspended response over a foreign ID as it did before: unprepared.
    """
    model = _FailsWhenPrepared(lambda messages, info: ModelResponse(parts=[TextPart('done')]), model_name='other')
    result = await Agent(model).run(None, message_history=_suspended_history(provider_name='function'))
    assert result.output.endswith('done')
