"""Replay of a Responses reasoning item whose stream was cut off before the item was done."""

from __future__ import annotations as _annotations

from collections.abc import AsyncIterable
from typing import Literal, cast

import pytest

from pydantic_ai import (
    AgentStreamEvent,
    ModelResponse,
    PartDeltaEvent,
    RunContext,
    ThinkingPart,
    ThinkingPartDelta,
    capture_run_messages,
)
from pydantic_ai.agent import Agent
from pydantic_ai.messages import ModelResponsePart
from pydantic_ai.models import ModelRequestParameters

from .._inline_snapshot import snapshot
from ..conftest import RequestCapture, try_import
from .mock_openai import MockOpenAIResponses, get_mock_responses_kwargs, response_message

with try_import() as imports_successful:
    from openai.types.responses.response_output_message import Content, ResponseOutputMessage
    from openai.types.responses.response_output_text import ResponseOutputText

    from pydantic_ai.models.openai import OpenAIResponsesModel, OpenAIResponsesModelSettings
    from pydantic_ai.profiles.openai import OpenAIModelProfile
    from pydantic_ai.providers.openai import OpenAIProvider

pytestmark = pytest.mark.skipif(not imports_successful(), reason='openai not installed')


_UNSIGNED_REASONING: list[ModelResponsePart] = [ThinkingPart('Weighing', id='rs_1', provider_name='openai')]


async def _replayed_input(
    response: ModelResponse,
    model_settings: OpenAIResponsesModelSettings | None = None,
    profile: OpenAIModelProfile | None = None,
) -> object:
    """The input sent for a history that holds only `response`.

    Read from a mock client, as the cassette matchers don't compare bodies and the recorder reads a cut stream to its
    end, so OpenAI stores the recorded response and never answers a recorded request with the 404.
    """
    mock_client = MockOpenAIResponses.create_mock(
        response_message(
            [
                ResponseOutputMessage(
                    id='msg_123',
                    content=cast(list[Content], [ResponseOutputText(text='done', type='output_text', annotations=[])]),
                    role='assistant',
                    status='completed',
                    type='message',
                )
            ]
        )
    )
    model = OpenAIResponsesModel('gpt-5', provider=OpenAIProvider(openai_client=mock_client), profile=profile)
    await model.request([response], model_settings, ModelRequestParameters())
    return get_mock_responses_kwargs(mock_client)[0]['input']


@pytest.mark.parametrize('state', ['interrupted', 'incomplete'])
@pytest.mark.parametrize(
    'parts, expected_input',
    [
        pytest.param(
            _UNSIGNED_REASONING,
            snapshot(
                [
                    {
                        'role': 'assistant',
                        'content': """\
<think>
Weighing
</think>\
""",
                    }
                ]
            ),
            id='unsigned',
        ),
        pytest.param(
            [
                ThinkingPart('First summary', id='rs_1', provider_name='openai'),
                ThinkingPart('Second', id='rs_1', provider_name='openai'),
            ],
            snapshot(
                [
                    {
                        'role': 'assistant',
                        'content': """\
<think>
First summary
</think>\
""",
                    },
                    {
                        'role': 'assistant',
                        'content': """\
<think>
Second
</think>\
""",
                    },
                ]
            ),
            id='unsigned-multiple-summaries',
        ),
        pytest.param(
            [
                ThinkingPart('Done', id='rs_1', signature='enc', provider_name='openai'),
                ThinkingPart('Weighing', id='rs_2', provider_name='openai'),
            ],
            snapshot(
                [
                    {
                        'id': 'rs_1',
                        'summary': [{'text': 'Done', 'type': 'summary_text'}],
                        'encrypted_content': 'enc',
                        'type': 'reasoning',
                    },
                    {
                        'role': 'assistant',
                        'content': """\
<think>
Weighing
</think>\
""",
                    },
                ]
            ),
            id='unsigned-after-signed-item',
        ),
        pytest.param(
            [
                ThinkingPart('First summary', id='rs_1', signature='enc', provider_name='openai'),
                ThinkingPart('Second', id='rs_1', provider_name='openai'),
            ],
            snapshot(
                [
                    {
                        'id': 'rs_1',
                        'summary': [
                            {'text': 'First summary', 'type': 'summary_text'},
                            {'text': 'Second', 'type': 'summary_text'},
                        ],
                        'encrypted_content': 'enc',
                        'type': 'reasoning',
                    }
                ]
            ),
            id='signed-multiple-summaries',
        ),
        pytest.param(
            [ThinkingPart('', id='rs_1', provider_name='openai')],
            snapshot([{'role': 'user', 'content': ''}]),
            id='unsigned-empty',
        ),
        pytest.param(
            [
                ThinkingPart(
                    'Weighing', id='rs_1', provider_name='openai', provider_details={'raw_content': ['raw thinking']}
                )
            ],
            snapshot(
                [
                    {
                        'id': 'rs_1',
                        'summary': [{'text': 'Weighing', 'type': 'summary_text'}],
                        'encrypted_content': None,
                        'type': 'reasoning',
                        'content': [{'text': 'raw thinking', 'type': 'reasoning_text'}],
                    }
                ]
            ),
            id='unsigned-raw-content',
        ),
    ],
)
async def test_openai_responses_replays_cut_off_reasoning(
    allow_model_requests: None,
    parts: list[ModelResponsePart],
    expected_input: object,
    state: Literal['interrupted', 'incomplete'],
) -> None:
    """A reasoning item cut off before it was done has no encrypted content and no stored response, so it's sent as text."""
    response = ModelResponse(parts=parts, provider_name='openai', state=state)

    assert await _replayed_input(response) == expected_input


@pytest.mark.parametrize(
    'response, model_settings, profile, expected_input',
    [
        pytest.param(
            ModelResponse(parts=_UNSIGNED_REASONING, provider_name='openai'),
            None,
            None,
            snapshot(
                [
                    {
                        'id': 'rs_1',
                        'summary': [{'text': 'Weighing', 'type': 'summary_text'}],
                        'encrypted_content': None,
                        'type': 'reasoning',
                    }
                ]
            ),
            id='complete',
        ),
        pytest.param(
            ModelResponse(parts=_UNSIGNED_REASONING, provider_name='openai', state='interrupted', finish_reason='stop'),
            None,
            None,
            snapshot(
                [
                    {
                        'id': 'rs_1',
                        'summary': [{'text': 'Weighing', 'type': 'summary_text'}],
                        'encrypted_content': None,
                        'type': 'reasoning',
                    }
                ]
            ),
            id='interrupted-with-finish-reason',
        ),
        pytest.param(
            ModelResponse(
                parts=_UNSIGNED_REASONING, provider_name='openai', state='incomplete', finish_reason='length'
            ),
            None,
            None,
            snapshot(
                [
                    {
                        'id': 'rs_1',
                        'summary': [{'text': 'Weighing', 'type': 'summary_text'}],
                        'encrypted_content': None,
                        'type': 'reasoning',
                    }
                ]
            ),
            id='incomplete-with-finish-reason',
        ),
        pytest.param(
            ModelResponse(
                parts=_UNSIGNED_REASONING,
                provider_name='openai',
                state='incomplete',
                provider_details={'finish_reason': 'in_progress'},
            ),
            None,
            None,
            snapshot(
                [
                    {
                        'id': 'rs_1',
                        'summary': [{'text': 'Weighing', 'type': 'summary_text'}],
                        'encrypted_content': None,
                        'type': 'reasoning',
                    }
                ]
            ),
            id='incomplete-pending',
        ),
        pytest.param(
            ModelResponse(
                parts=_UNSIGNED_REASONING,
                provider_name='openai',
                state='interrupted',
                provider_details={'background': True},
            ),
            None,
            None,
            snapshot(
                [
                    {
                        'id': 'rs_1',
                        'summary': [{'text': 'Weighing', 'type': 'summary_text'}],
                        'encrypted_content': None,
                        'type': 'reasoning',
                    }
                ]
            ),
            id='background',
        ),
        pytest.param(
            ModelResponse(
                parts=_UNSIGNED_REASONING,
                provider_name='openai',
                state='interrupted',
                provider_details={'transport': 'websocket'},
            ),
            None,
            None,
            snapshot(
                [
                    {
                        'id': 'rs_1',
                        'summary': [{'text': 'Weighing', 'type': 'summary_text'}],
                        'encrypted_content': None,
                        'type': 'reasoning',
                    }
                ]
            ),
            id='websocket',
        ),
        pytest.param(
            ModelResponse(parts=_UNSIGNED_REASONING, provider_name='openai', state='interrupted'),
            {'openai_store': False},
            None,
            snapshot(
                [
                    {
                        'id': 'rs_1',
                        'summary': [{'text': 'Weighing', 'type': 'summary_text'}],
                        'encrypted_content': None,
                        'type': 'reasoning',
                    }
                ]
            ),
            id='store-disabled-by-setting',
        ),
        pytest.param(
            ModelResponse(parts=_UNSIGNED_REASONING, provider_name='openai', state='interrupted'),
            None,
            {'openai_responses_requires_store_false': True},
            snapshot(
                [
                    {
                        'id': 'rs_1',
                        'summary': [{'text': 'Weighing', 'type': 'summary_text'}],
                        'encrypted_content': None,
                        'type': 'reasoning',
                    }
                ]
            ),
            id='store-disabled-by-profile',
        ),
        pytest.param(
            ModelResponse(parts=_UNSIGNED_REASONING, provider_name='openai', state='interrupted'),
            None,
            {'openai_responses_rejects_cut_off_reasoning': False},
            snapshot(
                [
                    {
                        'id': 'rs_1',
                        'summary': [{'text': 'Weighing', 'type': 'summary_text'}],
                        'encrypted_content': None,
                        'type': 'reasoning',
                    }
                ]
            ),
            id='flag-off',
        ),
    ],
)
async def test_openai_responses_replays_unsigned_reasoning_item(
    allow_model_requests: None,
    response: ModelResponse,
    model_settings: OpenAIResponsesModelSettings | None,
    profile: OpenAIModelProfile | None,
    expected_input: object,
) -> None:
    """Unsigned reasoning is still sent as an item when the response isn't a stored one whose stream was cut off."""
    assert await _replayed_input(response, model_settings, profile) == expected_input


@pytest.mark.vcr
async def test_openai_responses_continues_after_cut_off_reasoning(
    allow_model_requests: None, openai_api_key: str, request_capture: RequestCapture
):
    """OpenAI accepts the history of a stream that was stopped partway through a reasoning summary.

    The recorder reads the stream to its end, so OpenAI stored the recorded response, and the recording can't show
    the 404 it answers with when it looks up the item of a response it never stored.
    """
    model = OpenAIResponsesModel(
        'gpt-5.6-luna',
        provider=OpenAIProvider(api_key=openai_api_key, http_client=request_capture.client),
        settings=OpenAIResponsesModelSettings(openai_reasoning_effort='high', openai_reasoning_summary='detailed'),
    )
    agent = Agent(model)

    async def stop_mid_summary(ctx: RunContext, events: AsyncIterable[AgentStreamEvent]) -> None:
        async for event in events:  # pragma: no branch
            if isinstance(event, PartDeltaEvent) and isinstance(event.delta, ThinkingPartDelta):
                raise RuntimeError('stopped')

    with capture_run_messages() as messages:
        with pytest.raises(RuntimeError, match='stopped'):
            async with agent.run_stream(
                'Which three South American capitals are closest to the equator?',
                event_stream_handler=stop_mid_summary,
            ):
                pass  # pragma: no cover

    cut_off = messages[-1]
    assert isinstance(cut_off, ModelResponse)
    assert cut_off.state == 'interrupted'
    assert cut_off.parts == snapshot(
        [
            ThinkingPart(
                content="""\
**Determining equatorial capitals**

I\
""",
                id='rs_05ad1dd39c3f0699006b0f5083788c87d296ed64955393a8ef',
                provider_name='openai',
            )
        ]
    )

    result = await agent.run('Please go on.', message_history=messages)

    assert result.output == snapshot("""\
Among **sovereign South American countries**, the three capitals closest to the Equator are:

1. **Quito, Ecuador** -- about **0.2° south**
2. **Paramaribo, Suriname** -- about **5.8° north**
3. **Georgetown, Guyana** -- about **6.8° north**

If **Cayenne, French Guiana** is included--though French Guiana is not an independent country--it ranks second at about **4.9° north**, ahead of Paramaribo and Georgetown.\
""")
    assert request_capture.body('/v1/responses', 1)['input'] == snapshot(
        [
            {'role': 'user', 'content': 'Which three South American capitals are closest to the equator?'},
            {
                'role': 'assistant',
                'content': """\
<think>
**Determining equatorial capitals**

I
</think>\
""",
            },
            {'role': 'user', 'content': 'Please go on.'},
        ]
    )
