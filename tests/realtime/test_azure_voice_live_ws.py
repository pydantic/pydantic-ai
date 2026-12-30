"""Cassette-backed end-to-end test for the Azure AI Voice Live realtime provider."""

from __future__ import annotations as _annotations

from pathlib import Path
from typing import Any

import anyio
import pytest
from inline_snapshot import snapshot

from pydantic_ai import Agent, RunUsage
from pydantic_ai.capabilities import Capability
from pydantic_ai.exceptions import UserError
from pydantic_ai.messages import (
    BinaryContent,
    FunctionToolCallEvent,
    FunctionToolResultEvent,
    ModelRequest,
    ModelResponse,
    PartDeltaEvent,
    SpeechPart,
    SpeechPartDelta,
    SpeechTimestamp,
    TextPart,
    ToolCallPart,
    ToolReturnPart,
    UserPromptPart,
)
from pydantic_ai.realtime import RealtimeModelProfile, RealtimeSessionErrorEvent, RealtimeTurnCompleteEvent
from pydantic_ai.toolsets import FunctionToolset
from tests._timeouts import READINESS_WAIT_TIMEOUT

from ..conftest import IsDatetime, IsStr, try_import
from .ws_cassettes import CassetteMessage, RealtimeCassette
from .ws_helpers import collapse_event_types, sent_frames_containing

with try_import() as imports_successful:
    from pydantic_ai.models import ModelRequestParameters
    from pydantic_ai.providers.azure import AzureProvider
    from pydantic_ai.realtime import WebRTCSession
    from pydantic_ai.realtime.azure import (
        AzureEndOfUtteranceDetection,
        AzureRealtimeModel,
        AzureRealtimeModelSettings,
        AzureSemanticVAD,
        SemanticVAD,
    )

pytestmark = [pytest.mark.skipif(not imports_successful(), reason='websockets not installed')]


async def test_text_output_modality_returns_text(
    azure_voice_live_ws_cassette: tuple[AzureProvider, RealtimeCassette],
) -> None:
    """`output_modality='text'` really produces text, which is why the profile reports it supported.

    Recorded against the live service rather than inferred from the session config: Gemini Live also
    *accepts* `modalities: ['text']` on the wire and then rejects the combination at session setup, so
    the plumbing mapping the setting through proves nothing on its own. Voice Live answers with text
    deltas and no audio, so `supports_text_output` stays `True` and `Agent.realtime`'s guard lets the
    session open.
    """
    provider, cassette = azure_voice_live_ws_cassette
    model = AzureRealtimeModel(
        'gpt-realtime',
        provider=provider,
        settings=AzureRealtimeModelSettings(azure_voice_live=True, output_modality='text'),
    )
    agent = Agent(instructions='Answer in two or three words.')

    events: list[Any] = []
    async with agent.realtime(model).session() as session:
        await session.send('Say a short greeting.')
        with anyio.fail_after(30):
            async for event in session:  # pragma: no branch - breaks on the recorded terminal event
                events.append(event)
                if isinstance(event, RealtimeTurnCompleteEvent):
                    break

    # Only `text` is requested, and the session opens rather than being rejected at setup.
    assert [frame['session']['modalities'] for frame in sent_frames_containing(cassette, 'two or three words')] == (
        snapshot([['text']])
    )
    assert [event for event in events if isinstance(event, RealtimeSessionErrorEvent)] == []

    messages = session.all_messages()
    response = messages[1]
    assert isinstance(response, ModelResponse)
    part = response.parts[0]
    # A `TextPart`, not a `SpeechPart` with a transcript: the model wrote rather than spoke.
    assert isinstance(part, TextPart)
    assert part.content == snapshot('Hello there!')


async def test_text_in_audio_out_turn(
    azure_voice_live_ws_cassette: tuple[AzureProvider, RealtimeCassette],
) -> None:
    """A text turn produces live audio/transcript events and standard message history."""
    provider, cassette = azure_voice_live_ws_cassette
    model = AzureRealtimeModel(
        'gpt-realtime', provider=provider, settings=AzureRealtimeModelSettings(azure_voice_live=True)
    )
    agent = Agent(instructions='Answer in two or three words.')

    events: list[Any] = []
    async with agent.realtime(model).session(audio_retention='output_audio') as session:
        await session.send('Say a short greeting.')
        with anyio.fail_after(30):
            async for event in session:  # pragma: no branch - breaks on the recorded terminal event
                events.append(event)
                if isinstance(event, RealtimeTurnCompleteEvent):
                    break

    assert sent_frames_containing(cassette, 'Answer in two or three words.') == snapshot(
        [
            {
                'type': 'session.update',
                'session': {
                    'instructions': 'Answer in two or three words.',
                    'modalities': ['text', 'audio'],
                    'input_audio_format': 'pcm16',
                    'output_audio_format': 'pcm16',
                    'input_audio_sampling_rate': 24000,
                    'turn_detection': {
                        'type': 'server_vad',
                        'create_response': True,
                        'interrupt_response': True,
                    },
                    'input_audio_transcription': {'model': 'whisper-1'},
                },
            }
        ]
    )

    assert collapse_event_types(events) == snapshot(
        ['PartStartEvent', 'PartDeltaEvent', 'PartEndEvent', 'RealtimeTurnCompleteEvent']
    )
    messages = session.all_messages()
    assert [type(message).__name__ for message in messages] == snapshot(['ModelRequest', 'ModelResponse'])
    assert messages[0] == ModelRequest(
        parts=[UserPromptPart(content='Say a short greeting.', timestamp=IsDatetime())],
        timestamp=IsDatetime(),
        conversation_id=IsStr(),
        run_id=IsStr(),
    )
    response = messages[1]
    assert isinstance(response, ModelResponse)
    assert response.model_name == 'gpt-realtime-global-standard'
    part = response.parts[0]
    assert isinstance(part, SpeechPart)
    assert part.speaker == 'assistant'
    assert part.transcript == snapshot('Hello there!')
    assert isinstance(part.audio, BinaryContent)
    assert part.audio.media_type == 'audio/wav'
    assert len(part.audio.data) > 0
    # `output_reasoning_tokens` is an extension attribute rather than a declared field, so a whole-object
    # `snapshot(RunUsage(...))` can't round-trip it — and `RunUsage` counts "absent" and "explicitly 0"
    # as different, so it can't just be left out. Snapshot the detail keys, state the counts here.
    assert session.usage == RunUsage(
        input_tokens=16,
        output_tokens=32,
        output_audio_tokens=23,
        output_reasoning_tokens=0,
        details=snapshot(
            {
                'input_text_tokens': 16,
                'input_image_tokens': 0,
                'output_text_tokens': 9,
                'audio_tokens': 23,
                'reasoning_tokens': 0,
            }
        ),
        requests=1,
    )


@pytest.mark.usefixtures('no_genai_prices_context_window')
async def test_audio_in_server_vad_turn(
    azure_voice_live_ws_cassette: tuple[AzureProvider, RealtimeCassette], assets_path: Path
) -> None:
    """A spoken user turn is segmented by server VAD and retained as transcribed history."""
    provider, _ = azure_voice_live_ws_cassette
    model = AzureRealtimeModel(
        'gpt-realtime', provider=provider, settings=AzureRealtimeModelSettings(azure_voice_live=True)
    )
    # `gpt-realtime` is served by both APIs, so it carries no `azure_realtime_apis` constraint;
    # `azure_voice_live=True` selected Voice Live here.
    assert model.profile == RealtimeModelProfile(
        supports_image_input=True,
        image_input_requires_response=False,
        supports_manual_turn_control=True,
        supports_interruption=True,
        supports_output_truncation=True,
        supports_session_seeding=True,
        supports_system_messages=True,
        supports_context_input=True,
        supports_seeding_images=True,
        supports_seeding_audio=True,
        supports_appending_voice_instructions=False,
        webrtc_attach_applies_instructions=True,
        context_reaches_tool_result_reply=True,
        # Voice Live negotiates WebRTC over its own control channel, not the GA signaling endpoints.
        supports_webrtc=False,
        # Inherited from the OpenAI realtime profile, which Azure delegates to wholesale: Voice Live
        # serves the same models, and they keep talking while a tool call is outstanding.
        async_tool_call_mode='always',
        supports_async_tool_calls=True,  # deprecated, derived from `async_tool_call_mode`
        # Voice Live's session config takes `modalities: ['text']`, so text output is supported.
        supports_text_output=True,
        supports_tool_return_schema=False,  # no native surface; opted-in schemas go into descriptions
        supports_tool_updates=True,
        emits_input_speech_events=True,
        output_speech_timestamp_granularity='word',
        synthesizes_turn_boundary=False,
        responses_are_requests=True,
        response_usage_covers_context=True,
        audio_input_sample_rate=24000,
        audio_output_sample_rate=24000,
        supports_thinking=False,
        supported_native_tools=frozenset(),
        context_window=None,
    )
    agent = Agent(instructions='Reply in a few words.')
    pcm = assets_path.joinpath('marcelo_24khz.pcm').read_bytes()

    events: list[Any] = []
    async with agent.realtime(model).session() as session:
        for start in range(0, len(pcm), 4800):
            await session.send_audio(pcm[start : start + 4800])
        with anyio.fail_after(45):
            async for event in session:  # pragma: no branch - breaks on the recorded terminal event
                events.append(event)
                if isinstance(event, RealtimeTurnCompleteEvent):
                    break

    messages = session.all_messages()
    assert [type(message).__name__ for message in messages] == snapshot(['ModelRequest', 'ModelResponse'])
    user_turn = messages[0]
    assert isinstance(user_turn, ModelRequest)
    user_part = user_turn.parts[0]
    assert isinstance(user_part, SpeechPart)
    assert user_part.speaker == 'user'
    assert user_part.transcript == snapshot('Cześć, nazywam się Marcelo.')
    reply = messages[1]
    assert isinstance(reply, ModelResponse)
    assert isinstance(reply.parts[0], SpeechPart)
    # See the note on the text-turn test: an extension attribute can't survive a whole-object snapshot.
    assert session.usage == RunUsage(
        input_tokens=44,
        output_tokens=93,
        input_audio_tokens=30,
        output_audio_tokens=66,
        output_reasoning_tokens=0,
        details=snapshot(
            {
                'input_text_tokens': 14,
                'input_image_tokens': 0,
                'output_text_tokens': 27,
                'audio_tokens': 66,
                'reasoning_tokens': 0,
            }
        ),
        requests=1,
    )


async def test_tool_call_round(
    azure_voice_live_ws_cassette: tuple[AzureProvider, RealtimeCassette],
) -> None:
    """A tool call is executed and its result is folded into standard message history."""
    provider, cassette = azure_voice_live_ws_cassette
    model = AzureRealtimeModel(
        'gpt-realtime',
        provider=provider,
        settings=AzureRealtimeModelSettings(azure_voice_live=True, output_modality='text', parallel_tool_calls=False),
    )
    agent = Agent(instructions='Use the get_weather tool for any weather question, then answer in one short sentence.')

    @agent.tool_plain
    def get_weather(city: str) -> str:
        """Look up the weather for a city."""
        return f'It is foggy and 12 degrees in {city}.'

    events: list[Any] = []
    async with agent.realtime(model).session() as session:
        await session.send('What is the weather in London?')
        with anyio.fail_after(30):
            async for event in session:  # pragma: no branch - breaks on the recorded terminal event
                events.append(event)
                if isinstance(event, RealtimeTurnCompleteEvent):
                    break

    assert sent_frames_containing(cassette, 'Look up the weather for a city.') == snapshot(
        [
            {
                'type': 'session.update',
                'session': {
                    'instructions': 'Use the get_weather tool for any weather question, then answer in one short sentence.',
                    'modalities': ['text'],
                    'input_audio_format': 'pcm16',
                    'output_audio_format': 'pcm16',
                    'input_audio_sampling_rate': 24000,
                    'turn_detection': {
                        'type': 'server_vad',
                        'create_response': True,
                        'interrupt_response': True,
                    },
                    'input_audio_transcription': {'model': 'whisper-1'},
                    'tools': [
                        {
                            'type': 'function',
                            'name': 'get_weather',
                            'parameters': {
                                'additionalProperties': False,
                                'properties': {'city': {'type': 'string'}},
                                'required': ['city'],
                                'type': 'object',
                            },
                            'description': 'Look up the weather for a city.',
                        }
                    ],
                    'parallel_tool_calls': False,
                },
            }
        ]
    )
    # The server applies it rather than dropping it.
    [updated] = [
        message.data
        for message in cassette.interactions
        if isinstance(message, CassetteMessage)
        and message.direction == 'received'
        and message.data.get('type') == 'session.updated'
    ]
    assert updated['session']['parallel_tool_calls'] is False
    call_events = [event for event in events if isinstance(event, FunctionToolCallEvent)]
    result_events = [event for event in events if isinstance(event, FunctionToolResultEvent)]
    assert len(call_events) == 1
    assert call_events[0].part.tool_name == 'get_weather'
    assert call_events[0].part.args_as_dict() == {'city': 'London'}
    assert len(result_events) == 1
    assert isinstance(result_events[0].part, ToolReturnPart)
    assert result_events[0].part.content == 'It is foggy and 12 degrees in London.'

    messages = session.all_messages()
    assert [type(message).__name__ for message in messages] == snapshot(
        ['ModelRequest', 'ModelResponse', 'ModelRequest', 'ModelResponse']
    )
    assert messages[0] == ModelRequest(
        parts=[UserPromptPart(content='What is the weather in London?', timestamp=IsDatetime())],
        timestamp=IsDatetime(),
        conversation_id=IsStr(),
        run_id=IsStr(),
    )
    tool_response = messages[1]
    assert isinstance(tool_response, ModelResponse)
    assert tool_response.parts == [ToolCallPart(tool_name='get_weather', args=IsStr(), tool_call_id=IsStr())]
    tool_return = messages[2]
    assert isinstance(tool_return, ModelRequest)
    assert tool_return.parts == [
        ToolReturnPart(
            tool_name='get_weather',
            content='It is foggy and 12 degrees in London.',
            tool_call_id=IsStr(),
            timestamp=IsDatetime(),
        )
    ]
    final = messages[3]
    assert isinstance(final, ModelResponse)
    final_part = final.parts[0]
    assert isinstance(final_part, TextPart)
    assert 'fog' in final_part.content.lower()
    assert session.usage.requests == 2


async def test_deferred_capability_tools_are_revealed_mid_session(
    azure_voice_live_ws_cassette: tuple[AzureProvider, RealtimeCassette],
) -> None:
    """Voice Live takes new tools mid-session, so loading a deferred capability gives the model its tools.

    The update carries only the tools: Voice Live's beta configuration has no `type` to send with them.
    """
    provider, cassette = azure_voice_live_ws_cassette
    model = AzureRealtimeModel(
        'gpt-realtime',
        provider=provider,
        settings=AzureRealtimeModelSettings(azure_voice_live=True, output_modality='text'),
    )
    assert model.profile.get('supports_tool_updates') is True
    forecasts = FunctionToolset[None]()

    @forecasts.tool_plain
    async def get_forecast(city: str) -> str:
        """Look up tomorrow's weather forecast for a city."""
        return f'It will be sunny and 24 degrees in {city} tomorrow.'

    agent: Agent[None, str] = Agent(
        deps_type=type(None),
        instructions='Answer in one short sentence. When the tool you need is in a capability, load it first.',
        capabilities=[
            Capability(id='weather', description='Weather forecasts.', toolsets=[forecasts], defer_loading=True)
        ],
    )
    results: list[ToolReturnPart] = []
    async with agent.realtime(model).session() as session:
        await session.send('What will the weather be in Paris tomorrow?')
        with anyio.fail_after(READINESS_WAIT_TIMEOUT):
            # Breaks on the recorded terminal event.
            async for event in session:  # pragma: no branch
                if isinstance(event, FunctionToolResultEvent):
                    results.append(event.part)
                elif isinstance(event, RealtimeTurnCompleteEvent) and len(results) == 2:
                    break

    assert [(part.tool_name, part.outcome) for part in results] == [
        ('load_capability', 'success'),
        ('get_forecast', 'success'),
    ]
    (update,) = [
        frame for frame in sent_frames_containing(cassette, 'get_forecast') if frame['type'] == 'session.update'
    ]
    assert list(update['session']) == ['tools']
    assert [tool['name'] for tool in update['session']['tools']] == ['load_capability', 'get_forecast']
    answer = session.all_messages()[-1].parts[-1]
    assert isinstance(answer, TextPart)
    assert 'sunny' in answer.content.lower()


async def test_message_history_seeding(
    azure_voice_live_ws_cassette: tuple[AzureProvider, RealtimeCassette],
) -> None:
    """Seeded prior turns are sent on the wire and retained ahead of the new turn."""
    provider, cassette = azure_voice_live_ws_cassette
    model = AzureRealtimeModel(
        'gpt-realtime',
        provider=provider,
        settings=AzureRealtimeModelSettings(azure_voice_live=True, output_modality='text'),
    )
    agent = Agent()
    history = [
        ModelRequest(parts=[UserPromptPart(content='My name is Alice and my favorite color is teal.')]),
        ModelResponse(parts=[TextPart(content='Nice to meet you, Alice!')]),
    ]

    events: list[Any] = []
    async with agent.realtime(model, message_history=history).session() as session:
        await session.send('What is my name and favorite color?')
        with anyio.fail_after(30):
            async for event in session:  # pragma: no branch - breaks on the recorded terminal event
                events.append(event)
                if isinstance(event, RealtimeTurnCompleteEvent):
                    break

    assert [event for event in events if isinstance(event, RealtimeSessionErrorEvent)] == []
    assert sent_frames_containing(cassette, 'My name is Alice') == snapshot(
        [
            {
                'type': 'conversation.item.create',
                'item': {
                    'type': 'message',
                    'role': 'user',
                    'content': [{'type': 'input_text', 'text': 'My name is Alice and my favorite color is teal.'}],
                },
            }
        ]
    )
    assert sent_frames_containing(cassette, 'Nice to meet you') == snapshot(
        [
            {
                'type': 'conversation.item.create',
                'item': {
                    'type': 'message',
                    'role': 'assistant',
                    'content': [{'type': 'output_text', 'text': 'Nice to meet you, Alice!'}],
                },
            }
        ]
    )
    messages = session.all_messages()
    assert messages[:2] == history
    reply = messages[-1]
    assert isinstance(reply, ModelResponse)
    reply_part = reply.parts[0]
    assert isinstance(reply_part, TextPart)
    content = reply_part.content.lower()
    assert 'alice' in content and 'teal' in content


async def test_cascade_reasoning_model_settings_are_adapted(
    azure_voice_live_ws_cassette: tuple[AzureProvider, RealtimeCassette],
) -> None:
    """Settings that behave differently on a reasoning cascade model are adapted, so the turn succeeds.

    Voice Live serves `gpt-5` behind Azure speech-to-text and text-to-speech. `thinking` is applied to
    the chat model as `reasoning_effort` and it reports its reasoning tokens; OpenAI's semantic VAD,
    which cascade models reject, is sent as Voice Live's `azure_semantic_vad`; and a temperature, which
    would fail every response while the model reasons, is dropped with a warning.
    """
    provider, cassette = azure_voice_live_ws_cassette
    model = AzureRealtimeModel(
        'gpt-5',
        provider=provider,
        settings=AzureRealtimeModelSettings(
            output_modality='text',
            thinking='high',
            openai_turn_detection=SemanticVAD(type='semantic_vad'),
            azure_voice_live_temperature=0.5,
        ),
    )
    agent = Agent(instructions='Answer in one short sentence.')

    events: list[Any] = []
    with pytest.warns(UserWarning, match='`azure_voice_live_temperature` is not supported while'):
        async with agent.realtime(model).session() as session:
            await session.send(
                'A bat and a ball cost 1.10 in total, and the bat costs 1.00 more than the ball. How much is the ball?'
            )
            with anyio.fail_after(60):
                async for event in session:  # pragma: no branch - breaks on the recorded terminal event
                    events.append(event)
                    if isinstance(event, RealtimeTurnCompleteEvent):
                        break

    [session_update] = sent_frames_containing(cassette, 'Answer in one short sentence.')
    assert session_update['session']['reasoning_effort'] == 'high'
    assert session_update['session']['turn_detection']['type'] == 'azure_semantic_vad'
    assert 'temperature' not in session_update['session']
    assert [event for event in events if isinstance(event, RealtimeSessionErrorEvent)] == []
    assert session.usage.details['reasoning_tokens'] == snapshot(256)
    response = session.all_messages()[-1]
    assert isinstance(response, ModelResponse)
    part = response.parts[0]
    assert isinstance(part, TextPart)
    assert part.content == snapshot('The ball costs 5 cents.')


async def test_openai_audio_settings_apply_on_voice_live(
    azure_voice_live_ws_cassette: tuple[AzureProvider, RealtimeCassette],
) -> None:
    """Semantic VAD, noise reduction, and temperature are applied, not dropped, on Voice Live."""
    provider, cassette = azure_voice_live_ws_cassette
    model = AzureRealtimeModel(
        'gpt-realtime',
        provider=provider,
        settings=AzureRealtimeModelSettings(
            azure_voice_live=True,
            output_modality='text',
            openai_turn_detection=SemanticVAD(type='semantic_vad', eagerness='high'),
            openai_input_noise_reduction='far_field',
            azure_voice_live_temperature=0.7,
        ),
    )
    agent = Agent(instructions='Answer in two or three words.')

    events: list[Any] = []
    async with agent.realtime(model).session() as session:
        await session.send('Say a short greeting.')
        with anyio.fail_after(30):
            async for event in session:  # pragma: no branch - breaks on the recorded terminal event
                events.append(event)
                if isinstance(event, RealtimeTurnCompleteEvent):
                    break

    assert [event for event in events if isinstance(event, RealtimeSessionErrorEvent)] == []
    # The server echoes each setting back as applied.
    [updated] = [
        message.data
        for message in cassette.interactions
        if isinstance(message, CassetteMessage)
        and message.direction == 'received'
        and message.data.get('type') == 'session.updated'
    ]
    applied = updated['session']
    assert applied['turn_detection']['type'] == 'semantic_vad'
    assert applied['turn_detection']['eagerness'] == 'high'
    assert applied['input_audio_noise_reduction'] == {'type': 'far_field'}
    assert applied['temperature'] == 0.7
    response = session.all_messages()[-1]
    assert isinstance(response, ModelResponse)
    assert isinstance(response.parts[0], TextPart)


async def test_cascade_model_speaks_with_azure_voice(
    azure_voice_live_ws_cassette: tuple[AzureProvider, RealtimeCassette],
) -> None:
    """A cascade model speaks with the Azure voice chosen by `azure_voice_live_voice`.

    Cascade models like `gpt-5` reject an OpenAI voice ("Only Azure voice is supported"), so before this
    setting their voice couldn't be chosen, and setting `openai_voice` failed the session at startup.
    """
    provider, cassette = azure_voice_live_ws_cassette
    model = AzureRealtimeModel(
        'gpt-5',
        provider=provider,
        settings=AzureRealtimeModelSettings(azure_voice_live_voice='en-US-AvaMultilingualNeural'),
    )
    agent = Agent(instructions='Answer in two or three words.')

    events: list[Any] = []
    async with agent.realtime(model).session() as session:
        await session.send('Say a short greeting.')
        with anyio.fail_after(30):
            async for event in session:  # pragma: no branch - breaks on the recorded terminal event
                events.append(event)
                if isinstance(event, RealtimeTurnCompleteEvent):
                    break

    [session_update] = sent_frames_containing(cassette, 'Answer in two or three words.')
    assert session_update['session']['voice'] == snapshot(
        {'type': 'azure-standard', 'name': 'en-US-AvaMultilingualNeural'}
    )
    assert [event for event in events if isinstance(event, RealtimeSessionErrorEvent)] == []
    # The server echoes the voice it will speak with.
    [updated] = [
        message.data
        for message in cassette.interactions
        if isinstance(message, CassetteMessage)
        and message.direction == 'received'
        and message.data.get('type') == 'session.updated'
    ]
    assert updated['session']['voice']['name'] == 'en-US-AvaMultilingualNeural'
    response = session.all_messages()[-1]
    assert isinstance(response, ModelResponse)
    part = response.parts[0]
    assert isinstance(part, SpeechPart)
    assert part.transcript == snapshot('Hello there!')


async def test_speech_timestamps_time_each_word(
    azure_voice_live_ws_cassette: tuple[AzureProvider, RealtimeCassette],
) -> None:
    """With `output_speech_timestamps`, Voice Live times each word of an Azure voice's speech.

    The words stream as they arrive, ahead of their audio, and the same list is recorded on the part.
    """
    provider, cassette = azure_voice_live_ws_cassette
    model = AzureRealtimeModel(
        'gpt-realtime',
        provider=provider,
        settings=AzureRealtimeModelSettings(
            azure_voice_live=True, azure_voice_live_voice='en-US-AvaNeural', output_speech_timestamps=True
        ),
    )
    agent = Agent(instructions='Answer in one short sentence.')

    streamed: list[SpeechTimestamp] = []
    async with agent.realtime(model).session() as session:
        await session.send('Say hello there, nice weather today.')
        with anyio.fail_after(30):
            async for event in session:  # pragma: no branch - breaks on the recorded terminal event
                if isinstance(event, PartDeltaEvent) and isinstance(event.delta, SpeechPartDelta):
                    streamed.extend(event.delta.timestamps or ())
                if isinstance(event, RealtimeTurnCompleteEvent):
                    break

    [session_update] = sent_frames_containing(cassette, 'Answer in one short sentence.')
    assert session_update['session']['output_audio_timestamp_types'] == ['word']
    response = session.all_messages()[-1]
    assert isinstance(response, ModelResponse)
    [part] = response.parts
    assert isinstance(part, SpeechPart)
    assert part.transcript == snapshot('Hello there, nice weather today!')
    assert part.timestamps == streamed
    assert part.timestamps == snapshot(
        [
            SpeechTimestamp(text='Hello', start_ms=50, duration_ms=400),
            SpeechTimestamp(text='there', start_ms=462, duration_ms=275),
            SpeechTimestamp(text=',', start_ms=837, duration_ms=62),
            SpeechTimestamp(text='nice', start_ms=912, duration_ms=237),
            SpeechTimestamp(text='weather', start_ms=1162, duration_ms=262),
            SpeechTimestamp(text='today', start_ms=1437, duration_ms=425),
            SpeechTimestamp(text='!', start_ms=1875, duration_ms=100),
        ]
    )


async def test_gpt_realtime_2_is_served_by_voice_live(
    azure_voice_live_ws_cassette: tuple[AzureProvider, RealtimeCassette],
) -> None:
    """`gpt-realtime-2` is served by both Azure APIs, so `azure_voice_live=True` reaches Voice Live.

    Recorded against the live Voice Live resource, which serves the model under its
    `-global-standard` deployment.
    """
    provider, _ = azure_voice_live_ws_cassette
    model = AzureRealtimeModel(
        'gpt-realtime-2',
        provider=provider,
        settings=AzureRealtimeModelSettings(azure_voice_live=True, output_modality='text'),
    )
    agent = Agent(instructions='Answer in two or three words.')

    events: list[Any] = []
    async with agent.realtime(model).session() as session:
        await session.send('Say a short greeting.')
        with anyio.fail_after(30):
            async for event in session:  # pragma: no branch - breaks on the recorded terminal event
                events.append(event)
                if isinstance(event, RealtimeTurnCompleteEvent):
                    break

    assert [event for event in events if isinstance(event, RealtimeSessionErrorEvent)] == []
    response = session.all_messages()[-1]
    assert isinstance(response, ModelResponse)
    assert response.model_name == snapshot('gpt-realtime-2-global-standard')
    part = response.parts[0]
    assert isinstance(part, TextPart)
    assert part.content == snapshot('Hello there!')


async def test_image_input(
    azure_voice_live_ws_cassette: tuple[AzureProvider, RealtimeCassette], assets_path: Path
) -> None:
    """An image reaches the model as an `input_image` content part and it answers about it."""
    provider, cassette = azure_voice_live_ws_cassette
    model = AzureRealtimeModel(
        'gpt-realtime',
        provider=provider,
        settings=AzureRealtimeModelSettings(azure_voice_live=True, output_modality='text'),
    )
    agent = Agent(instructions='Answer in a few words.')
    image = BinaryContent(data=assets_path.joinpath('kiwi.jpg').read_bytes(), media_type='image/jpeg')

    events: list[Any] = []
    async with agent.realtime(model).session() as session:
        await session.send(image)
        await session.send('What fruit is in the image?')
        with anyio.fail_after(30):
            async for event in session:  # pragma: no branch - breaks on the recorded terminal event
                events.append(event)
                if isinstance(event, RealtimeTurnCompleteEvent):
                    break

    assert [event for event in events if isinstance(event, RealtimeSessionErrorEvent)] == []
    [image_item] = sent_frames_containing(cassette, 'input_image')
    assert [part['type'] for part in image_item['item']['content']] == ['input_image']
    # The field Voice Live 2026-07-15 renamed from `url`.
    assert image_item['item']['content'][0]['image_url'].startswith('data:image/jpeg;base64,')
    response = session.all_messages()[-1]
    assert isinstance(response, ModelResponse)
    part = response.parts[0]
    assert isinstance(part, TextPart)
    assert 'kiwi' in part.content.lower()


@pytest.mark.usefixtures('no_genai_prices_context_window')
async def test_cascade_spoken_turn_with_azure_audio_processing(
    azure_voice_live_ws_cassette: tuple[AzureProvider, RealtimeCassette], assets_path: Path
) -> None:
    """A cascade model takes a spoken turn with Voice Live's semantic VAD, end-of-utterance detection, noise
    suppression, and echo cancellation, all applied by the server."""
    provider, cassette = azure_voice_live_ws_cassette
    model = AzureRealtimeModel(
        'gpt-4.1',
        provider=provider,
        settings=AzureRealtimeModelSettings(
            azure_voice_live_turn_detection=AzureSemanticVAD(
                type='azure_semantic_vad_multilingual',
                languages=['en', 'fr'],
                end_of_utterance_detection=AzureEndOfUtteranceDetection(
                    model='semantic_detection_v1_multilingual', timeout_ms=800
                ),
            ),
            # OpenAI's near-field suppression is for the native-audio models; a cascade gets Azure's own.
            openai_input_noise_reduction='near_field',
            azure_voice_live_echo_cancellation=True,
        ),
    )
    agent = Agent(instructions='Reply in a few words.')
    pcm = assets_path.joinpath('marcelo_24khz.pcm').read_bytes()

    events: list[Any] = []
    async with agent.realtime(model).session() as session:
        for start in range(0, len(pcm), 4800):
            await session.send_audio(pcm[start : start + 4800])
        with anyio.fail_after(45):
            async for event in session:  # pragma: no branch - breaks on the recorded terminal event
                events.append(event)
                if isinstance(event, RealtimeTurnCompleteEvent):
                    break

    assert [event for event in events if isinstance(event, RealtimeSessionErrorEvent)] == []
    [updated] = [
        message.data
        for message in cassette.interactions
        if isinstance(message, CassetteMessage)
        and message.direction == 'received'
        and message.data.get('type') == 'session.updated'
    ]
    applied = updated['session']
    assert applied['turn_detection']['type'] == 'azure_semantic_vad_multilingual'
    assert applied['turn_detection']['end_of_utterance_detection']['model'] == 'semantic_detection_v1_multilingual'
    assert applied['input_audio_noise_reduction'] == {'type': 'azure_deep_noise_suppression'}
    assert applied['input_audio_echo_cancellation']['type'] == 'server_echo_cancellation'
    messages = session.all_messages()
    user_turn = messages[0]
    assert isinstance(user_turn, ModelRequest)
    user_part = user_turn.parts[0]
    assert isinstance(user_part, SpeechPart)
    assert user_part.transcript == snapshot('Hello, my name is Marcelo.')
    reply = messages[-1]
    assert isinstance(reply, ModelResponse)
    assert isinstance(reply.parts[0], SpeechPart)


async def test_voice_live_rejects_webrtc_signaling() -> None:
    """Browser WebRTC signaling is not supported for Voice Live yet, so it raises rather than using the GA path.

    A unit test (no cassette): the guard fires before any network call. Voice Live negotiates WebRTC over
    its WebSocket control channel, unlike the GA `/realtime/client_secrets` + `/realtime/calls` flow this
    model inherits, so minting a GA secret for a Voice Live session would hit the wrong endpoint.
    """
    provider = AzureProvider(azure_endpoint='https://mock.openai.azure.com/openai/v1', api_key='mock-api-key')
    model = AzureRealtimeModel(
        'gpt-realtime', provider=provider, settings=AzureRealtimeModelSettings(azure_voice_live=True)
    )
    with pytest.raises(UserError, match='not yet supported for Azure AI Voice Live'):
        await model.create_client_secret()
    # `answer_webrtc_offer` mints through `create_client_secret`, so it is rejected too.
    with pytest.raises(UserError, match='not yet supported for Azure AI Voice Live'):
        await model.answer_webrtc_offer('v=0\r\n')
    # `connect_webrtc` (attaching a server sideband to an already-negotiated call) is the third signaling
    # entry point; it is guarded the same way so a Voice Live session can't be sidebanded onto the
    # inherited GA endpoint. The guard fires eagerly, before the call handle or messages are touched.
    webrtc_session = WebRTCSession('azure', session_id='call_mock')
    params = ModelRequestParameters()
    with pytest.raises(UserError, match='not yet supported for Azure AI Voice Live'):
        async with model.connect_webrtc(
            webrtc_session, messages=[], model_settings=None, model_request_parameters=params
        ):
            pass  # pragma: no cover — the guard raises on enter, before the body runs

    # The guard reads *merged* settings, so a per-call `azure_voice_live=True` is rejected on a GA-default
    # model too (not only when it's a model-level default).
    ga_model = AzureRealtimeModel('gpt-realtime', provider=provider)
    per_call = AzureRealtimeModelSettings(azure_voice_live=True)
    with pytest.raises(UserError, match='not yet supported for Azure AI Voice Live'):
        await ga_model.create_client_secret(model_settings=per_call)
    with pytest.raises(UserError, match='not yet supported for Azure AI Voice Live'):
        await ga_model.answer_webrtc_offer('v=0\r\n', model_settings=per_call)
    with pytest.raises(UserError, match='not yet supported for Azure AI Voice Live'):
        async with ga_model.connect_webrtc(
            webrtc_session, messages=[], model_settings=per_call, model_request_parameters=params
        ):
            pass  # pragma: no cover — the guard raises on enter, before the body runs

    # A Voice-Live-only model (e.g. `gpt-5`) auto-routes to Voice Live with no `azure_voice_live` setting
    # at all, so the guard must consult routing, not just the raw setting — otherwise these mint a GA
    # secret / attach a GA sideband for a Voice Live session.
    auto_model = AzureRealtimeModel('gpt-5', provider=provider)
    with pytest.raises(UserError, match='not yet supported for Azure AI Voice Live'):
        await auto_model.create_client_secret()
    with pytest.raises(UserError, match='not yet supported for Azure AI Voice Live'):
        await auto_model.answer_webrtc_offer('v=0\r\n')
    with pytest.raises(UserError, match='not yet supported for Azure AI Voice Live'):
        async with auto_model.connect_webrtc(
            webrtc_session, messages=[], model_settings=None, model_request_parameters=params
        ):
            pass  # pragma: no cover — the guard raises on enter, before the body runs
